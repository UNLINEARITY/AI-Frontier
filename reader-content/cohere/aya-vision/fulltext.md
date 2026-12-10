---
id: cohere:aya-vision
title: Aya Vision: Advancing the Frontier of Multilingual Multimodality
source_url: https://cohere.com/research/aya
source_sha256: d42974ddc7916f9b3d8ed061ed31ce5ef43f4b07fce0b36642a6b6b25e30fe8b
ocr_sha256: e1f1c7d9f4f08637504c5929ebd255458c1333f257942829697286ed837bcba8
---

# Aya Vision: Advancing the Frontier of Multilingual Multimodality

Saurabh Dash $^{1}$, Yiyang Nan $^{1}$, John Dang $^{1}$, Arash Ahmadian $^{1,2}$, Shivalika Singh $^{1}$, Madeline Smith $^{1}$, Bharat Venkitesh $^{2}$, Vlad Shmyhlo $^{2}$, Viraat Aryabumi $^{2}$, Walter Beller-Morales $^{2}$, Jeremy Pekmez $^{2}$, Jason Ozuzu $^{2}$, Pierre Richemond $^{2}$, Acyr Locatelli $^{2}$, Nick Frosst $^{2}$, Phil Blunsom $^{2}$, Aidan Gomez $^{2}$, Ivan Zhang $^{2}$, Marzieh Fadaee $^{1}$, Manoj Govindassamy $^{2}$, Sudip Roy $^{2}$, Matthias Gallé $^{1}$, Beyza Ermis $^{1}$, Ahmet Üstün $^{1}$, and Sara Hooker $^{1}$

$^{1}$ Cohere Labs, $^{2}$ Cohere

Corresponding authors: {saurabh, olivernan, matthias, beyza, ahmet, sarahooker}@cohere.com

## Abstract

Building multimodal language models is fundamentally challenging: it requires aligning vision and language modalities, curating high-quality instruction data, and avoiding the degradation of existing text-only capabilities once vision is introduced. These difficulties are further magnified in the multilingual setting, where the need for multimodal data in different languages exacerbates existing data scarcity, machine translation often distorts meaning, and catastrophic forgetting is more pronounced. To address the aforementioned challenges, we introduce novel techniques spanning both data and modeling. First, we develop a synthetic annotation framework that curates high-quality, diverse multilingual multimodal instruction data, enabling Aya Vision models to produce natural, human-preferred responses to multimodal inputs across many languages. Complementing this, we propose a cross-modal model merging technique that mitigates catastrophic forgetting, effectively preserving text-only capabilities while simultaneously enhancing multimodal generative performance. Aya-Vision-8B achieves best-in-class performance compared to strong multimodal models such as Qwen-2.5-VL-7B, Pixtral-12B, and even much larger Llama-3.2-90B-Vision. We further scale this approach with Aya-Vision-32B, which outperforms models more than twice its size, such as Molmo-72B and LLaMA-3.2-90B-Vision. Our work advances multilingual progress on the multi-modal frontier, and provides insights into techniques that effectively bend the need for compute while delivering extremely high performance.

Aya-Vision-8B: https://huggingface.co/ CohereLabs/aya-vision-8B
Aya-Vision-32B: https://huggingface.co/ CohereLabs/aya-vision-32B
AyaVisionBench: https://huggingface.co/datasets/CohereLabs/AyaVisionBench

![](images/47f39610189ef7e888c4b582e2e7c90b812895eacd9d40ecb4ef44aad4f6c510.webp)  
Figure 1: Aya Vision models achieve state-of-the-art multilingual performance across both multimodal and text-only tasks. We report multimodal and text-only win rates against Pangea-7B [Yue et al., 2024b], averaged over 23 languages. Aya-Vision-8B achieves best-in-class multimodal performance without compromising text capabilities, while Aya-Vision-32B outperforms all baselines, including much larger models such as Llama-3.2-90B-Vision [Grattafiori et al., 2024], establishing an optimal balance between efficiency and cross-modal strength.

## 1 Introduction

We do not describe the world we see, we see the world we can describe. — René Descartes

Although multimodal large language models (MLLMs) [Liu et al., 2023c; 2024; Deitke et al., 2024; Team, 2024b; Laurençon et al., 2024a; Chen et al., 2024; Bai et al., 2025; Team et al., 2025] have demonstrated remarkable success in jointly reasoning over various modalities, their performance remains predominantly confined to English. This linguistic limitation represents a substantial bottleneck in advancing multilingual AI, restricting global accessibility and impact.

Expanding multimodal models across languages exacerbates existing challenges at the frontier of AI. Foremost among these is the scarcity of high-quality multimodal data. While there has been expansion of languages served in language models [Üstün et al., 2024; Aryabumi et al., 2024b; Dang et al., 2024; Cohere et al., 2025], the intersection of both images and languages remains severely underserved. High-quality multimodal instruction-tuning datasets are scarce and primarily composed of short, simplistic, task-oriented image-text pairs [Goyal et al., 2017; Wang et al., 2021; Schwenk et al., 2022]. These datasets, while useful for benchmarking, inadequately prepare models for the rich, conversational scenarios encountered in real-world applications. Existing approaches primarily rely on machine translation to address this disparity [Li et al., 2023b; Maaz et al., 2024; Yue et al., 2024b]. However, translations often introduce linguistic artifacts (“translationese”), biases [Vanmassenhove et al., 2021; Savoldi et al., 2021; Hartung et al., 2023; Muennighoff et al., 2022], and fail to capture culture-specific nuances [Singh et al., 2024b; Salazar et al., 2025], contextual subtleties, and image-text alignments [Wang et al., 2022; Pudjiati et al., 2022]. Creating high-quality, culturally and linguistically accurate multimodal instruction data across diverse languages thus remains an essential yet unsolved challenge.

The second significant challenge is the known tension between adding vision capabilities and maintaining robust text-only performance. Integrating vision modalities commonly results in catastrophic forgetting, where models lose previously acquired language skills [Bai et al., 2023; Deitke et al., 2024; Grattafiori et al., 2024; Pozzobon et al., 2023]. This decay is further amplified when expanding coverage across multiple languages.

Equally pressing is the need for robust evaluations to measure progress. Any scientific pursuit requires a reliable metric of success. Existing multimodal benchmarks typically emphasize academic-style, multiple-choice tasks, evaluating models via rigid pattern-matching with predefined answer sets [Changpinyo et al., 2022; Romero et al., 2024; Yue et al., 2024b]. While useful for standardized comparisons, these fall short in capturing the nuanced, open-ended interactions that characterize real-world usage. Moreover, the few benchmarks that support more complex, open-ended interactions [Lu et al., 2024; Agrawal et al., 2024] are currently only available in English-leaving multilingual multimodal evaluation largely unexplored.

In this work, we tackle these challenges collectively. To address data scarcity, we replace naive translation pipelines with a hybrid method that pairs a specialized translation model with a larger LLM to correct and remove systematic translationese artifacts. We term this approach context-aware rephrasing, which enables the creation of higher-quality, human-preferred multimodal instruction data. We also systematically explore the benefits of merging to mitigate catastrophic forgetting. We propose a novel cross-modal merging strategy ( $§ 3$ ) that fuses capabilities across models, allowing for preservation and “on-the-fly” extension of capabilities across modalities. We see this as a powerful new paradigm to create adaptive models efficiently for new tasks. Our merging paradigm improves text-only tasks 50.2% and multimodal tasks 20.5% relative to the unmerged checkpoint, due to the inherent compositionality between the tasks and modalities.

The result of our work is Aya Vision, a family of state-of-the-art multilingual multimodal models available in 8B and 32B sizes. In contrast to the many existing MLLMs, Aya Vision models are trained with a strong emphasis on multilingual and multimodal generation, yielding fluent chat performance. Aya-Vision-8B achieves best-in-class performance, surpassing Qwen-2.5-VL-7B [Bai et al., 2025], Llama-3.2-11B-Vision [Grattafiori et al., 2024], Pixtral 12B [Agrawal et al., 2024], and Gemini-Flash-1.5-8B [Team, 2024b], with up to $79\%$ win rate across multimodal tasks in 23 languages. Aya-Vision-32B outcompetes models over twice its size, including Llama-3.2-90B-Vision [Grattafiori et al., 2024], Molmo-72B [Deitke et al., 2024], and Qwen-2.5-VL-72B [Bai et al., 2025], with win rates up to $72.4\%$.

Our primary contributions are as follows:

1. A family of state-of-the-art multilingual multimodal LLMs: We introduce Aya-Vision-8B and 32B models, covering 23 languages spoken by half the worlds population. In contrast to the many existing multimodal LLMs, Aya Vision models are trained with a strong emphasis on multilingual, multimodal generation, yielding fluent chat performance preferred by humans.

![](images/f02124d3ebfa28c30b83e6b2b6ff564342a04a446719f00d28b740339dc7d18f.webp)  
Figure 2: Aya Vision establishes a new Pareto frontier in the performance-efficiency trade-off. We show multimodal win rates against Pangea-7B, with respect to the number of parameters for each model.

2. A novel multilingual multimodal synthetic annotation framework: We develop a novel multilingual multimodal framework that combines synthetic data distillation, automated translation, and context-aware rephrasing to produce high-quality and diverse instruction data across languages, addressing data scarcity challenges. Recaptioning increases the average number of tokens from 27.2 to 140.8 and the measure of lexical diversity from 11.0 to 61.2. Our translation pipeline improves the translation quality by $11.24\%$ over the NLLB-3.3B [Costa-Jussà et al., 2022] translations.

3. Optimizing performance across modalities with cross-modal model merging: We introduce a novel cross-modal model merging strategy that not only recovers text-only capabilities lost to catastrophic forgetting – boosting text win-rates by up to 50.2% but simultaneously enhances multilingual multimodal performance – improving vision win-rates by up to 20.5%, demonstrating an efficient, training-free path to stronger models across modalities.

4. A comprehensive benchmark suite for real-world multilingual multimodal evaluation: We introduce AyaVisionBench $^{1}$, a benchmark spanning 23 languages and 9 vision-language tasks, specifically designed to evaluate generative, open-ended instruction following. To support multilingual evaluation further, we introduce m-WildVision $^{2}$, a high-quality translation of WildVision [Lu et al., 2024]. Together, they offer a meaningful and challenging testbed for multimodal models.

## 2 A Comprehensive Multilingual Multimodal Data Framework

To solve for the scarcity of multilingual multimodal instruction data, prior efforts often depend on direct LLM-based translations of English-centric datasets. Approaches such as Pangea [Yue et al., 2024b] and Palo [Maaz et al., 2024] extend coverage across languages either through large-scale translation or multilingual caption alignment. However, these methods still struggle with limited linguistic diversity, the introduction of “translationese” from overreliance on translation, strict task formulations, and a lack of conversational naturalness.

To address these gaps, we introduce a robust multimodal synthetic re-annotation pipeline for constructing high-quality multilingual multimodal datasets. As illustrated in Figure 3, our pipeline comprises three core stages: 1) distillation-based recaptioning ( $\S$ 2.2), 2) dataset filtering ( $\S$ 2.3), and 3) translation combined with multilingual rephrasing ( $\S$ 2.4). This pipeline significantly enhances the dataset's quality, diversity, and linguistic coverage, resulting in a rich multilingual instruction dataset spanning 23 languages.

### 2.1 Data Collection

We began dataset construction by curating a diverse English-language multimodal instruction-tuning corpus. We constructed our dataset on well-established open-source resources, including $Cauldron^{3}$ [Laurençon et al., 2024b], a large-scale collection of 50 vision-language datasets ( $\sim$ 30M samples), and $PixMo^{4}$ [Deitke et al., 2024], a comprehensive dataset spanning seven multimodal tasks ( $\sim$ 6M samples). We also drew from other sources such as $SlideVQA$ [Tanaka et al., 2023], $PDFVQA$ [Ding et al., 2023], and $ScreenQA$ [Hsiao et al., 2022]. Our dataset follows Cauldron's framework and covers a broad range of multimodal tasks: visual question answering (VQA), captioning, OCR and document understanding, chart and figure analysis, table comprehension, logical reasoning, academic or textbook questions, image comparison, and code generation from screenshots. As Cauldron performs upstream filtering to remove duplicates across its aggregated sources,

Table 1: Task-wise distribution in our curated dataset, showing the proportion and the number of samples in the $\sim$ 2.29M collection.

<table><tr><td>Task</td><td>VQA</td><td>Capt.</td><td>OCR/Doc</td><td>Chart/Fig</td><td>Table Compr.</td><td>Logic. Reasoning</td><td>2 Image Diff.</td><td>Textbook</td><td>SS to Code</td></tr><tr><td>Total Samples</td><td>560K</td><td>220K</td><td>490K</td><td>289K</td><td>222K</td><td>252K</td><td>239K</td><td>20K</td><td>9.5K</td></tr><tr><td>Proportion</td><td>24.5%</td><td>9.6%</td><td>21.4%</td><td>12.6%</td><td>9.2%</td><td>11.0%</td><td>10.4%</td><td>0.9%</td><td>0.4%</td></tr></table>

the subset we use does not contain repeated samples. Likewise, the PixMo data we incorporate – primarily within the chart and figure category – consists of synthetically generated content that is distinct from Cauldron and other sources, ensuring no overlap across datasets.

To ensure robust generalization across task types, we regulated the number of samples per category to construct a balanced and representative dataset. The final collection contains $\sim$ 2.29M samples, with the task-wise sample counts and distribution detailed in Table 1. This English data mixture serves as the basis for our further synthetic re-annotation and translation pipeline, forming multilingual instruction tuning set used to train Aya Vision.

![](images/66684f8dbf723e2f47f1cb0ae0dbc59b02437944e77c2636087f8dc1fb980824.webp)  
Figure 3: Our synthetic annotation pipeline enables diverse, high quality responses for multimodal instructions. The pipeline consists of three core stages: (1) distillation-based re-captioning, (2) machine translation, and (3) rephrasing. We highlight common machine translation errors, such as unknown tokens (e.g. consistency, lit candle) or mistranslations, as in the case of ‘French press’ rendered as ‘French media’ due to lexical ambiguity in the word ‘press’. Rephrasing helps to resolve such issues, improving both the fluency and semantic accuracy of translations.

### 2.2 Distillation-based Recaptioning

Our goal with recaptioning is to alter the data space such that it better reflects the data distribution we aim to represent in the real-world. To achieve this, we generate synthetic alternatives to the original completions across the $\sim$ 2.3M data points in our English dataset selection.

The original dataset is primarily composed of open-source, academic image captioning corpora, which exhibit limited linguistic diversity and constrained stylistic variation. Much of the data originates from a narrow set of sources such as MS-COCO [Lin et al., 2014], Visual Genome [Krishna et al., 2017], and Open Images [Kuznetsova et al., 2020], leading to repetitive content and reduced variation in captions for similar images. Furthermore, these English datasets are typically short and simplistic (average caption length across datasets is just 14.2), and often lack detailed descriptions or a conversational tone expected from state-of-the-art generative models.

Given these limitations, our goal with synthetic re-annotation is to generate recaptions that are more detailed, natural, and diverse in both tone and content. However, a key constraint in this process is that the recaptioned outputs also must remain anchored to the ground-truth answer.

The effectiveness of the recaptioning depends heavily on the quality of the prompt templates, which play a critical role in shaping the richness and relevance of the generated annotations [Guo et al., 2024; Fang et al., 2024]. To enhance the quality of our synthetic data, we design task-specific prompt templates for the teacher model, which guide the recaptioning process. These prompt strategies are adapted to rewrite captions based on the ground-truth and to meet the requirements of different vision-language tasks. For example, templates for reasoning tasks are more structured to elicit step-by-step explanations; captioning prompts emphasize more detailed and informative descriptions; and VQA prompts are designed to have accurate and image-grounded answers. Table 2 presents examples for two different tasks, illustrating how recaptioning instructions vary by context. For additional task types and full prompt formats, see Appendix D.

Table 2: Examples of task-specific recaptioning outputs for different prompt strategies.

<table><tr><td>Task Type</td><td>Prompt Instruction (Simplified)</td><td>Sample Recaptioned Output</td></tr><tr><td>Captioning</td><td>Rewrite the original caption to be more detailed, descriptive, and human-like. Avoid introducing unseen elements.</td><td>A man wearing a red helmet rides a mountain bike along a forest trail, surrounded by tall green trees.</td></tr><tr><td>Reasoning / Math</td><td>Solve the visual/mathematical problem with a clear, step-by-step explanation. Ensure logical correctness and clarity. The response should be logical, clear, and easy to follow. Include intermediate reasoning steps.</td><td>To find the total, we multiply 4 by 3 because there are 4 rows with 3 items each.  $4 \times 3 = 12$. So, the final answer is 12.</td></tr></table>

Taken together, recaptioning serves to bridge the gap between limited, narrowly scoped training data and the rich, diverse language found in real-world contexts. To quantify its linguistic impact, we analyze several textual properties – average word count, number of tokens, and lexical diversity – using the Measure of Textual Lexical Diversity (MTLD) [Shen, 2022]. Following recaptioning, the average word count increases from 14.2 to 100.1, token count rises from 27.2 to 140.8, and MTLD improves from 11.0 to 61.2. Higher MTLD scores indicate greater vocabulary variation; a score of 61.2 suggests strong lexical richness comparable to fluent language use [McCarthy & Jarvis, 2010; Ploeger et al., 2024]. These more expressive and natural annotations support better generalization and improved robustness in downstream multimodal tasks. Examples of recaptioned outputs are provided in Appendix E.

### 2.3 Verifying and Filtering Recaptioned Instruction Data

Recaptioning offers a scalable approach to improving the quality of model responses. However, synthetic generations can still introduce errors or hallucinated content that is not grounded in the image [Rohrbach et al., 2018; Liu et al., 2023b; Li et al., 2023c; Gunjal et al., 2023]. Training on such data may amplify a model's tendency to hallucinate or generate inaccuracies that compromise overall quality. To mitigate these risks and ensure both fluency and correctness, we implement a two-stage filtering pipeline that enhances the overall reliability of the recaptioned dataset. While some methods apply single-pass alignment filtering, e.g CLIP score [Gadre et al., 2023], or train models to avoid hallucinations using reward learning [Ben-Kish et al., 2023; Wang et al., 2024a], our two-stage pipeline adds an extra safeguard against the inclusion of fluent yet hallucinated outputs.

Stage 1: Keyword-based filtering. We begin with simple keyword detection to identify recaptioned samples that exhibit common failure modes, such as refusals to respond or repeated phrases from the input prompt. To catch these issues, we compile a list of keywords and phrases that automatically flag such responses. Flagged samples are either sent back to the model for regeneration or discarded if the issue persists.

While keyword-matching can detect basic errors, it still struggles to identify more subtle inaccuracies. This limitation is particularly critical for tasks that require deterministic or subjective answer, such as question answering or mathematical reasoning. In these cases, the teacher model may ignore the provided ground truth or hallucinate details, resulting in flawed or incorrect answers.

Stage 2: LLM-based semantic filtering. To address more nuanced errors, we apply a second-stage filtering using command-r-plus-08-2024 $^{5}$ for semantic verification (see Appendix F for the prompt). In this stage, the original and rephrased captions are presented to the model, which acts as a semantic judge to assess whether the answer to the original caption remains valid given the rephrased version. This ensures that recaption do not alter the underlying meaning or contradict with the ground truth answer. All corrupted samples identified at this stage are discarded. This step reveals an overall error rate of 3.2% (62,370 samples) in the recaptioned data. Task complexity significantly influences error frequency – for example, reasoning tasks exhibit a higher error rate (4.6%) than simpler VQA tasks (2.5%). This trend aligns with findings from prior work [Yue et al., 2024a; Wang et al., 2024c; Song et al., 2025]. By integrating keyword-based filtering with nuanced semantic evaluation capabilities of an LLM, our pipeline generates a recaptioned dataset that is cleaner, more reliable, and better optimized for visual instruction tuning. Examples of filtered samples are provided in Appendix F.

### 2.4 Hybrid Translation Pipeline for Multilingual Instruction Data

Our approach diverges from prior efforts that either rely exclusively on proprietary LLMs for translation [Yue et al., 2024b; Maaz et al., 2024] or highlight disparities in translation quality between high-and low-resource languages without directly addressing how to mitigate them [Hendy et al., 2023]. For example, Hendy et al. [2023] find that GPT models perform competitively on high-resource languages but struggle significantly with low-resource ones. Although machine translation has inherit limitations, it remains essential for broad language coverage, especially in-language human-curated datasets in many languages are scarce and typically reserved for evaluation [Singh et al., 2024b; Romanou et al., 2024; Aakanksha et al., 2024b; Singh et al., 2024a; Salazar et al., 2025]. Prior work has also shown that translating instruction data can significantly improve cross-lingual generalization in language models [Ranaldi & Pucci, 2023; Dang et al., 2024; Ermis et al., 2024; Üstün et al., 2024].

However, while machine translation models offer broad coverage, they often introduce artifacts that compromise fluency and fidelity. These include unnatural phrasing, incorrect lexical choices, or incomplete renderings as documented in prior studies [Bizzoni et al., 2020; Vanmassenhove et al., 2021; Üstün et al., 2024; Singh et al., 2024b]. Large language models may struggle with translation, especially in low-resource language contexts [Zhu et al., 2023]. To balance language coverage with translation quality, we adopt a hybrid approach:

\- We begin with machine translation, using the NLLB-3.3B model $^{6}$ [Costa-Jussà et al., 2022]. Specifically, we translate our re-annotated English dataset (see §2.2) into the following 22 languages: Arabic, Chinese, Czech, Dutch, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Korean, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Turkish, Ukrainian, and Vietnamese.

\- We then apply a post-editing step using a capable multilingual language model, command-r-pl-us-08-2024 $^{5}$, to refine the translations. This step uses the initial machine-translated output as an in-context example to guide the model toward generating more fluent and accurate outputs [Zhu et al., 2023; Raunak et al., 2023]. In doing so, we correct common machine translation artifacts while preserving the original semantic content.

The prompt used for this rephrasing step and some examples illustrating improvements from rephrasing are in Appendix G.

This two-stage process ensures higher translation quality across languages by combining broad coverage from machine translation with fluency improvements from LLM-based post-editing. To further improve training efficiency and generalization, we do not translate the full English dataset into all 22 languages; instead, we randomly sample subsets of the English pool of examples for each languages. This approach improves efficiency and helps avoid overfitting by reducing repeated exposure to identical content across languages. Prior work has shown that partial translation can achieve strong multilingual generalization while significantly reducing data size [Geigle et al., 2023; Shaham et al., 2024], and is commonly used in large-scale multilingual datasets to enhance linguistic diversity without unnecessary duplication [Muennighoff et al., 2022; Nguyen et al., 2024; Üstün et al., 2024; Dang et al., 2024; Aryabumi et al., 2024a].

To evaluate translation quality, we report COMET $^{7}$ $^{8}$ [Rei et al., 2020; 2023], a reference-free machine translation evaluation metric. The translations from NLLB-3.3B achieve an average score of 0.7455 across the 22 languages. After post-editing, the average score increases to 0.8293, indicating the effectiveness of our hybrid strategy. COMET scores typically range from 0 to 1, with higher values indicating better adequacy and fluency. Thus, a gain of over 0.08 reflects a substantial quality improvement. Detailed per-language COMET improvements are reported in Table 7 in Appendix K.

## 3 Balancing Performance across Languages, Modalities and Tasks

For multimodal LLMs, carefully sampling the fine-tuning mixture with high-quality and task-oriented visual instructions is crucial for optimal performance [Liu et al., 2023c; Laurençon et al., 2024b; Tong et al., 2024; Dai et al., 2024]. In multilingual multimodal LLMs, this challenge intensifies as the balancing should be optimized for both multilingual and multimodal dimensions. Previous works [Üstün et al., 2024; Aryabumi et al., 2024b; Dang et al., 2024] have shown that a skewed distribution of languages in the training mixture hampers the model's ability to learn reliably, leading to measurable drops in accuracy on a subset of languages. Furthermore, a state-of-the-art multimodal LLM should also retain its text-only capabilities, as these models are often deployed in real-world scenarios that encompass both multimodal and text-only use cases.

Retaining the text-only performance of the backbone LLM, while acquiring strong multimodal capabilities through multimodal training is challenging for several reasons. Firstly, choosing the data mixture to strike a balance between multimodal and text datasets is a challenging problem, as finding the right balance is non-trivial and requires a multitude of ablations. For instance, Molmo [Deitke et al., 2024] and Pangea [Yue et al., 2024b] include approximately $10\%$ text-only data in their multimodal SFT mixture to retain text performance. While this might enable minimal degradation on text-only academic benchmarks, we observe in practice that both models suffer a significant drop in open-ended generation performance measured by the preference evaluation as shown in Figure 5.

Secondly, reintroducing previously seen text-only data can potentially lead to overfitting with minimal improvement in text performance and a higher degradation in multimodal performance [Marafioti et al., 2025]. We further investigate this pattern through ablations, presented in detail in Section 7.2. Moreover, post-training of state-of-the-art LLMs typically involves several steps of SFT and preference optimization [Dang et al., 2024; Lambert et al., 2024; Cohere et al., 2025], which could cause instability due to the shift in the data distribution in the multimodal fine-tuning step. This highlights the importance of striking a balance during multimodal fine-tuning to maintain model robustness and generalization.

<table><tr><td>Task</td><td>Orig.</td><td>Multi.</td><td>Synth.</td><td>Total</td><td>Per(%)</td></tr><tr><td>General VQA</td><td>269.0k</td><td>311.2k</td><td>168.2k</td><td>748.4k</td><td>27.2</td></tr><tr><td>Captioning</td><td>-</td><td>74.6k</td><td>109.0k</td><td>183.6k</td><td>6.7</td></tr><tr><td>OCR</td><td>231.8k</td><td>60.7k</td><td>188.8k</td><td>481.3k</td><td>17.5</td></tr><tr><td>Figures/Charts</td><td>290.0k</td><td>31.3k</td><td>159.6k</td><td>480.9k</td><td>17.5</td></tr><tr><td>Table Compr.</td><td>77.5k</td><td>260.7k</td><td>56.5k</td><td>394.7k</td><td>14.4</td></tr><tr><td>Reason./Logic/Math</td><td>-</td><td>136.4k</td><td>60.9k</td><td>197.2k</td><td>7.2</td></tr><tr><td>Multi Image</td><td>39.6k</td><td>78.0k</td><td>97.3k</td><td>214.8k</td><td>7.8</td></tr><tr><td>Textbook/Academic</td><td>19.1k</td><td>-</td><td>12.8k</td><td>31.9k</td><td>1.2</td></tr><tr><td>Screenshot → Code</td><td>9.5k</td><td>5.2k</td><td>-</td><td>14.7k</td><td>0.5</td></tr><tr><td>Total</td><td>936.3k</td><td>958.1k</td><td>853.0k</td><td>2.75M</td><td>100%</td></tr></table>

![](images/9c6fba8ac0794fb129e47176e37424959cefccd2f119bebf678339263fef1856.webp)  
Figure 4: Overview of our multilingual multimodal SFT mixture from various task categories. Left: Number of samples across data sources and tasks categories used in training. Right: Visual breakdown of dataset source distributions.

In this work, we explore a variety of mitigation to this solution including (1) systematic weighting of different sources of data to preserve both language balancing and diversity, (2) Cross-modal model merging to seamlessly integrate multimodal and text-only capabilities.

### 3.1 Sampling Visual Instructions from Multiple Sources and Languages

To balance coverage and preserve diversity, we mix and weight three buckets of data:

1. Synthetically Re-annotated data in English: This data was generated after the first phase of our data framework ( $§\ 2.2$ ), 2.29M samples in total. Inside this bucket, we upsample datasets with a small number of samples, such as science or textbook questions, to avoid underrepresenting any task categories. Additionally, we also upsample datasets deemed to be of higher quality upon manual inspection leading to a total of 3.5M samples from this bucket being seen by the model.

2. Multilingual datasets: This data was generated by using a subset of re-annotated English dataset through our data framework ( $§\ 2.4$ ). We uniformly sample data across 22 languages (except English) and maintain a similar task distribution to the first bucket. While the total data volume in this bucket amounts to a total of 5M samples, we sample 3.4M uniformly distributed across 22 languages (except English) to preserve the balance between tasks.

3. High-quality original datasets: In addition to the fully synthetic data, we also use a selection of original datasets, based on their quality. This bucket is required since some downstream VQA evaluations expect syntactically accurate answers that match their training distribution and penalize semantically correct generations (for example 0.5 instead of 1/2). However, we downsample the original corpus to avoid a drop in overall quality, as this data penalizes natural generations and completion length – thereby degrading the model's free-form conversational abilities. While the total number of samples in this bucket is 6M, we sample 3.7M for training.

In each data bucket, we ensure a diverse set of tasks is represented. To enhance multilingual performance, we experiment with varying proportions of multilingual data – these results are presented in § 7.4. Based on these findings, we use approximately 66% of synthetically re-annotated datasets out of which 35% corresponds to the multilingual datasets; while the remaining 34% are the high-quality original datasets. Figure 4 illustrates the composition of the training data across buckets and tasks, totaling 2.75M sequence-packed final training samples.

### 3.2 Unifying Multimodal Performance with State-of-the-Art Text Capabilities

In Aya Vision, instead of balancing multimodal and text-only abilities in the data space via a sweep over data mixtures, we introduce a novel cross-modal model merging inspired by the recent body of work in model merging [Wortsman et al., 2022; Matena & Raffel, 2022; Yadav et al., 2023; Aakanksha et al., 2024a; Goddard et al., 2024]. Concretely, we posit that since the multimodal model is initialized from the final preference-tuned LLM checkpoint, sharing a part of the optimization trajectory [Izmailov et al., 2018; Frankle et al., 2020; Ilharco et al., 2022] makes the multimodal LLM and the backbone LLM amenable to merging. Cross-modal model merging introduces an efficient, training-free recovery solution for retaining text-only performance by balancing multimodal and text-

![](images/ead43e46c66134a3d391b5b9d2d8ac3a4c6bec53626640cf2a7db219344647c1.webp)  
Figure 5: Degradation in text-only win-rates after multimodal training. Each model is compared to their initial LLM on mArenaHard [Dang et al., 2024]. We see that only including a percentage of text-only data in the final multimodal training mix is insufficient to retain open-ended generative performance.

only capabilities in the weight space $aposteriori$. We conduct systematic study of merging techniques applied to the weights of the original text-only LLM and the LLM backbone of the multimodal model (see § 7.1).

We perform a linear interpolation between the text-only LLM and the backbone LLM of the multimodal model as the merging method, as shown in Equation 1. Since the text-only language model lacks the vision encoder and alignment layer, we simply inherit them from the vision-language model.

$$
W _ {\mathrm{merged}} = \alpha . W _ {\mathrm{mm-LLM}} + (1 - \alpha). W _ {\mathrm{text-LLM}}\tag{1}
$$

## 4 Aya Vision's Architecture and Training Details

### 4.1 Architecture

Aya Vision models follow the common architecture design for vision-language models [Liu et al., 2023c; 2024; Laurençon et al., 2024b; McKinzie et al., 2024; Chen et al., 2024; Deitke et al., 2024] that is based on late-fusion [Team, 2024a] of (1) a vision encoder to compute image patch embeddings which is pre-trained on billions of image-text pairs [Radford et al., 2021; Zhai et al., 2023; Chen et al., 2024; Tschannen et al., 2025], (2) a connector that maps the embeddings from the output space of the vision encoder to the input embedding space of the language model, (3) a large language model.

Vision Encoder: We use siglip2-so400m [Tschannen et al., 2025] as the initialization for the vision encoder, which has been pretrained with an auto-regressive decoder-based loss in addition to the original sigmoidal loss [Zhai et al., 2023]. This primes the vision encoder to generate high-quality dense feature representations for generative tasks, making it the perfect candidate for a multilingual vision language model. Specifically, we use siglip2-so400m-patch14-384 $^{9}$ in Aya-Vision-8B for a reduced activation footprint, making it widely accessible on cheaper hardware. For Aya-Vision-32B, we opt for the higher resolution siglip2-so400m-patch16-512 $^{10}$ to achieve better performance[Laurençon et al., 2024b].

Image Processing: The performance of multimodal LLMs improves with higher input resolution [McKinzie et al., 2024; Laurençon et al., 2024b], however, most vision encoders are pretrained on a fixed resolution. To enable Aya Vision models to process images with arbitrary resolutions, similar to Chen et al. [2024], we map the input images to the nearest supported resolution that minimizes distortion in the aspect ratio. After resizing, we split the image into up to 12 non-overlapping tiles based on the image encoder's resolution to be processed independently by the vision encoder. In addition to tiles, we include a thumbnail (resized) for a low-resolution overview of the image.

Vision-Language Connector: Following the image encoder, the vision-language connector maps features from the vision encoder to the language model's input embedding space. We use a 2-layer MLP with SwiGLU activation function [Shazeer, 2020]. To reduce the number of image tokens passed to the language model, we perform Pixel Shuffle [Chen et al., 2024], which downsamples the image tokens in the spatial dimensions by stacking $2 \times 2$ patch embeddings along the embedding dimension before passing through the connector layer. This decreases the number of image tokens by $4 \times$, resulting in a maximum of 2,197 and 3,328 image tokens for our 8B and 32B models respectively. When passing image tokens to LLM, we use special delimitation tokens to denote the start and the end of image token sequences. Additionally, we inject 1D-tile tags [Dai et al., 2024] to denote image tiles as a form of explicit positional encoding for the tiles. We use regular text tokens (TILE\_1, ..., TILE\_N and TILE\_GLOBAL for thumbnail) for potential inference-time scaling.

Language Model: Although some previous works initialize the language model from a pre-trained base checkpoint [Beyer et al., 2024], we initialize the language model from a multilingually post-trained LLM to inherit strong capabilities in various tasks including chat, instruction-following, and multilingual. For Aya-Vision-8B, we use an LLM based on Command-R7B $^{11}$ which is further post-trained with the Aya Expanse recipe [Dang et al., 2024], and for Aya-Vision-32B, we use the Aya-Expanse-32B [Dang et al., 2024].

### 4.2 Multimodal Training

Following previous work that use late-fusion as in our models [Liu et al., 2023c; 2024; Laurençon et al., 2024b; McKinzie et al., 2024; Chen et al., 2024; Deitke et al., 2024], we train Aya Vision models in two steps: (1) Vision-Language Alignment and (2) Supervised Fine-tuning.

Vision-Language Alignment: In this step, we only train the vision-language connector by keeping both the vision encoder and the language model frozen. Freezing the language model and vision encoder allows for using a high learning rate to quickly map the image features to the input embedding space. We use a peak learning rate of $10^{-4}$ and $10^{-3}$ for Aya-Vision-8B and 32B models respectively. Additionally, we find that the 32B model requires longer training in this step due to the much larger connector size. While Aya-Vision-8B includes a 190M vision-language connector, the parameter size of the connector in 32B model is 428M. Therefore, we train the 8B model for 9.7k steps (1 epoch) and the 32B model for 19k steps (2 epochs). Similar to previous works [Liu et al., 2023c; Yue et al., 2024b] we use LLaVa-Pretrain $^{12}$ as the primary source of data in this step. However, since this data is English-only, we add a small fraction of the multilingual data generated by our data framework amounting to 14% of the total data seen during this step. All training details can be found in Table 6 in the appendix.

Visual Instruction Fine-tuning: In the instruction fine-tuning step (i.e., supervised fine-tuning with visual instructions), we train both the vision-language connector and the language model but keep the vision encoder frozen. We experiment with both full model fine-tuning and LoRA [Hu et al., 2022]. For both Aya-Vision-8B and Aya-Vision-32B, we use a batch size of 128 and train for 31k iterations with $\mu$ P enabled on about 10M samples. The peak learning rates are set to $10^{-4}$ and $5 \times 10^{-4}$ respectively established via hyperparameter tuning. We utilize sequence packing to pack multiple samples into a single sequence of length 8192 for improved training efficiency. A breakdown of the SFT training data can be found in Figure 4 with detailed discussion presented in § 3.

## 5 Evaluation

### 5.1 Multilingual Multimodal Preference Evaluation

#### 5.1.1 Open-ended Multimodal Evaluation

While recent efforts have explored multilingual evaluation for multimodal LLMs [Changpinyo et al., 2022; Romero et al., 2024; Tang et al., 2024; Yue et al., 2024b], existing benchmarks still fall short of enabling robust, real-world evaluation. Most current suites focus on static, single-turn tasks with predefined answers, failing to capture the nuanced, open-ended, and dynamic nature of real-world user interactions. To address this, we introduce:

AyaVisionBench $^{13}$, a benchmark explicitly designed to evaluate not only multimodal understanding and reasoning but also generation quality along human-centric dimensions, such as relevance, fluency, and engagement. AyaVisionBench targets the question: How well can a multimodal model respond to complex, open-ended instructions across languages and modalities?

<table><tr><td>Dataset</td><td>Task</td><td>Metric</td><td># Languages</td></tr><tr><td colspan="4">Multimodal Academic Bench.</td></tr><tr><td>xMMMU [Yue et al., 2024b]</td><td>Multimodal Understanding</td><td>Accuracy</td><td>7</td></tr><tr><td>MaXM [Changpinyo et al., 2022]</td><td>VQA</td><td>Accuracy</td><td>7</td></tr><tr><td>CVQA [Romero et al., 2024]</td><td>VQA</td><td>Accuracy</td><td>31</td></tr><tr><td>MTVQA [Singh et al., 2019]</td><td>VQA</td><td>VQA Score</td><td>9</td></tr><tr><td>Kaleidoscope [Salazar et al., 2025]</td><td>VQA</td><td>Accuracy</td><td>18</td></tr><tr><td colspan="4">Multimodal Open-Ended Bench.</td></tr><tr><td>AyaVisionBench</td><td>Multimodal Chat</td><td>Win-Rates</td><td>23</td></tr><tr><td>m-WildVision [Lu et al., 2024]</td><td>Multimodal Chat</td><td>Win-Rates</td><td>23</td></tr><tr><td>xChat [Yue et al., 2024b]</td><td>Multimodal Chat</td><td>LLM-Score</td><td>7</td></tr><tr><td colspan="4">Text-only Bench.</td></tr><tr><td>m-ArenaHard [Dang et al., 2024]</td><td>Open-Ended Generations</td><td>Win-Rates</td><td>23</td></tr><tr><td>MGSM [Shi et al., 2022]</td><td>Math. Reasoning</td><td>Accuracy</td><td>6</td></tr><tr><td>Global MMLU-Lite [Singh et al., 2024a]</td><td>Language Understanding</td><td>Accuracy</td><td>15</td></tr><tr><td>FLORES [Guzmán et al., 2019]</td><td>Language Understanding</td><td>SpBLEU</td><td>23</td></tr><tr><td>IFEval [Zhou et al., 2023]</td><td>Instruction Following</td><td>Accuracy</td><td>1</td></tr></table>

Table 3: Multilingual multimodal evaluation suite used in Aya Vision. Our evaluation suite consists of multilingual multimodal benchmarks, multimodal open-ended benchmarks for preference evaluation, and finally, text-only benchmarks include open-ended, generative, and discriminative evaluation sets.

AyaVisionBench spans 23 languages and comprises 135 image-question pairs per language, covering 9 diverse task categories: captioning, chart and figure understanding, identifying differences between two images, general visual question answering, OCR, document understanding, text transcription, mathematical or logical reasoning, textbook questions and converting screenshots to code. This multilingual, multi-task design supports comprehensive evaluation of cross-lingual multimodal understanding. Most samples include ground-truth responses for reference. Further construction details are available in Appendix A.1. The benchmark is publicly released for community use and broader evaluation.

Multilingual WildVision (m-WildVision) and xChatBench To complement AyaVisionBench, we release m-WildVision $^{14}$, a multilingual extension of WildVision-Bench [Lu et al., 2024], featuring translated prompts in 22 languages. WildVision is curated from real-world user interactions and provides practical, context-rich evaluation scenarios. We also incorporate xChatBench [Yue et al., 2024b], which supports fine-grained, score-based assessments across 7 languages and various interaction types.

To evaluate model performance across all three benchmarks, we follow the VLM-as-a-judge protocol used in prior multilingual studies [Üstün et al., 2024; Dang et al., 2024], conducting pairwise comparisons between Aya Vision and baseline models. For scoring and preference ranking, we use claude-3-7-sonnet-20250219 [Anthropic, 2025] as the multimodal judge. This choice is based on a comparative study using the translated Multimodal RewardBench [Yasunaga et al., 2025] across 8 languages, $^{15}$ where Claude-3-7-Sonnet outperformed GPT-4o [OpenAI, 2024] and Gemini-2.0-Flash [Team et al., 2024] by $6.4\%$ and $25.8\%$ respectively in preference ranking accuracy. Full details on the evaluation prompt are provided in Appendix J.

#### 5.1.2 Academic Multilingual Multimodal Benchmarks

In addition to the preference-based open-ended multimodal evaluation, we evaluate Aya Vision on visual question answering and reasoning style benchmarks that require the generations to adhere to a prescribed format, such as multiple-choice style or short-form answers, for easy automated evaluation. Specifically, we use xMMMU [Yue et al., 2024b], MaXM [Changpinyo et al., 2022], CVQA [Romero et al., 2024], MTVQA [Tang et al., 2024] and Kaleidoscope [Salazar et al., 2025]. These benchmarks, covering a range of languages, measure multimodal understanding, knowledge, and reasoning capabilities of multimodal LLMs. The number of languages in each dataset is shown in Table 3, and details of these benchmarks are given in Appendix A.

### 5.2 Multilingual Text-Only Evaluations

As a final component of our multilingual evaluation suite, we evaluate Aya Vision models and baselines on various text-only benchmarks. This is important to reflect real-world deployment scenarios where models are used with both multimodal and text-only inputs. However, as shown in § 3, many vision-language models experience some degree of degradation in their text-only performance. Therefore, to evaluate models' performance in various tasks, we include a set of representative text-only evaluations.

Open-ended evaluation Similar to AyaVisionBench, we use m-ArenaHard [Li et al., 2024; Dang et al., 2024] to evaluate and compare models' performance in open-ended text generations in 23 languages. $^{16}$

Task-specific benchmarks Additionally, we included MGSM [Shi et al., 2022], Global MMLU-Lite [Singh et al., 2024a], and FLORES [Guzmán et al., 2019] covering mathematical reasoning, multilingual language understanding, and machine translation, respectively. Each of these benchmarks includes a different set of languages, as listed in Table 3. For FLORES, we evaluate models' translation performance from English to the target language (En→X) as translating from English is a harder task and a good indication for multilingual performance. Finally, we also include IFE-val [Zhou et al., 2023], although it is English-only, as it measures instruction-following capabilities of models, which potentially impacts the performance in other multimodal and text-only benchmarks. Metrics for these benchmarks are given in Table 3, and additional details can be found in Appendix A.

![](images/f7656f63e3b2117d68151075c0f949795077b3c3777ce4fbdab43eead449e81c.webp)  
Figure 6: Aya-Vision-8B achieves best-in-class performance on preference evaluation. Pair-wise win-rates on AyaVisionBench and m-WildVision [Lu et al., 2024] averaged across 23 languages. We compare Aya-Vision-8B with Gemini-Flash-8B, Llama-3.2-11B-Vision, Qwen-2.5-VL-7B, Pixtral-12B and Pangea-7B on AyaVisionBench (left) and m-WildVision (right). Language-specific breakdown for the results can be found in Table 9 & Table 10 in the Appendix.

<table><tr><td>Models / Evaluations</td><td>MaxM</td><td>xMMMU</td><td>CVQA</td><td>MTVQA</td><td>Kaleidoscope</td><td>xChat</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>51.27</td><td>44.00</td><td>60.53</td><td>18.32</td><td>29.46</td><td>32.21</td><td>39.30</td></tr><tr><td>Molmo-7B-D</td><td>44.16</td><td>37.87</td><td>58.53</td><td>16.89</td><td>36.42</td><td>23.36</td><td>36.21</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>39.30</td><td>42.73</td><td>58.92</td><td>16.40</td><td>36.50</td><td>28.59</td><td>37.07</td></tr><tr><td>Pixtral-12B</td><td>44.43</td><td>42.27</td><td>63.54</td><td>19.81</td><td>36.08</td><td>64.50</td><td>45.11</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>52.65</td><td>46.77</td><td>73.22</td><td>29.57</td><td>39.64</td><td>58.14</td><td>50.00</td></tr><tr><td>Aya-Vision-8B</td><td>58.21</td><td>39.94</td><td>61.86</td><td>19.33</td><td>38.62</td><td>58.64</td><td>46.16</td></tr><tr><td>Molmo-72B</td><td>55.62</td><td>51.53</td><td>72.77</td><td>18.66</td><td>50.34</td><td>45.43</td><td>49.06</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>64.17</td><td>52.40</td><td>81.88</td><td>27.44</td><td>48.41</td><td>51.12</td><td>54.24</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>56.42</td><td>61.74</td><td>82.10</td><td>31.92</td><td>55.02</td><td>71.13</td><td>59.72</td></tr><tr><td>Aya-Vision-32B</td><td>62.28</td><td>45.11</td><td>74.06</td><td>23.46</td><td>41.73</td><td>70.07</td><td>52.81</td></tr></table>

Table 4: Evaluation on multilingual multimodal benchmarks for Aya-Vision-8B and Aya-Vision-32B together with the baselines. For each benchmark, we include languages that are in the list of Aya Vision's 23 languages. The full results on all available languages are given in Appendix K.

### 5.3 Baselines

We compare Aya Vision models against a range of state-of-the-art multimodal LLMs, both open- and closed-weight, to evaluate multilingual, multimodal, and text-only capabilities. We select models based on architecture, model size, base model family, and language coverage. The selected models cover a range of sizes (7B to 90B), base models (Llama-3.2, Qwen-2.5, Molmo), and language coverage (including both English and multilingual models). Our evaluation includes open-weight models (Pixtral [Agrawal et al., 2024], Molmo [Deitke et al., 2024], Qwen-2.5-VL [Bai et al., 2025] and Pangea [Yue et al., 2024b]) as well as the closed-weight (Gemini-Flash-1.5 [Team, 2024b]). For model families, Qwen, Molmo, and Llama, we report results across multiple sizes ranging from 7B to 90B parameters.

![](images/79d27c76c2cbd0b4e45d99a08ac05e71c380623f2196ef06f8eb78367a01c76e.webp)  
Figure 7: Aya-Vision-32B outperforms models more than double its size. Pairwise win-rates on AyaVisionBench and m-WildVision [Lu et al., 2024] averaged across 23 languages. We compare Aya-Vision-32B with Llama-3.2-90B-Vision, Molmo-72B and Qwen-2.5-VL-72B on AyaVisionBench (left) and m-WildVision (right). Language-specific breakdown for the results can be found in Table 12 & Table 13 in the Appendix.

Among the baseline models, Pangea, Qwen, Pixtral, Llama, and Gemini explicitly report multilingual support. We also include Molmo, which does not explicitly claim to support multiple languages, however in practice, they are heavily used by multilingual users relative to some multilingual models like Pangea-7B [Yue et al., 2024b]. Hence, we think it is important to include. Furthermore, we also find that these models achieve considerable performance in many multilingual tasks, as shown in our evaluation.

![](images/d203d2d2208bc27ff95c4990381249798c0a6a3aede74259ac7a2d2d359c32a0.webp)  
Figure 8: Aya Vision models are amongst the best models in text-only preference evaluation compared to models with much larger size. Pairwise win-rates for Aya-Vision-8B (left) and 32B (right) on m-ArenaHard [Li et al., 2024; Dang et al., 2024] averaged across 23 languages. Language-specific breakdown for the results can be found in Table 8 & Table 11 in the Appendix.

<table><tr><td>Models / Evaluations</td><td>G-MMLU (Lite)</td><td>MGSM</td><td>FLORES</td><td>IFEval</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>49.35</td><td>50.51</td><td>28.04</td><td>23.99</td><td>37.97</td></tr><tr><td>Molmo-7B-D</td><td>39.63</td><td>49.94</td><td>15.74</td><td>56.10</td><td>40.35</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>60.75</td><td>72.84</td><td>31.84</td><td>83.43</td><td>62.22</td></tr><tr><td>Pixtral-12B</td><td>66.09</td><td>77.62</td><td>29.29</td><td>65.59</td><td>59.65</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>64.82</td><td>60.90</td><td>27.98</td><td>72.46</td><td>56.54</td></tr><tr><td>Aya-Vision-8B</td><td>62.52</td><td>76.42</td><td>35.90</td><td>82.78</td><td>64.41</td></tr><tr><td>Molmo-72B</td><td>71.02</td><td>86.00</td><td>32.52</td><td>78.10</td><td>66.91</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>77.46</td><td>66.67</td><td>38.25</td><td>88.14</td><td>67.63</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>81.49</td><td>89.61</td><td>35.71</td><td>89.74</td><td>74.14</td></tr><tr><td>Aya-Vision-32B</td><td>63.58</td><td>79.46</td><td>37.79</td><td>78.50</td><td>64.83</td></tr></table>

Table 5: Evaluation on multilingual text-only academic benchmarks for Aya-Vision-8B and Aya-Vision-32B together with the baselines. For each benchmark, we include languages that are in the list of Aya Vision's 23 languages. The full results on all languages are available in Appendix K.

## 6 Results and Discussion

### 6.1 Multilingual Multimodal Open-Ended Performance

Aya-Vision-8B achieves best-in-class performance in preference evaluation. Figure 6 shows pairwise win-rates on AyaVisionBench and m-WildVision, averaged over 23 languages for Aya-Vision-8B against the other state-of-the-art multimodal LLMs. Overall, Aya-Vision-8B achieves the best-in-class performance, outperforming all the models by win-rate, ranging from 49.6% to 80.3%. We find that Aya-Vision-8B achieves slightly higher win-rates on m-WildVision compared to AyaVisionBench – 6% on average, potentially due to the challenging characteristic of AyaVisionBench – higher tie rates also indicate failure cases for both models in the comparison. Aya-Vision-8B outperforms both Qwen-2.5-VL-7B and Pixtral-12B by 54.8% win-rate averaged across the two datasets, even though Pixtral-12B is a larger model. Additionally, Aya-Vision-8B also outperforms strong proprietary models like Gemini-Flash1.5-8B with a win-rate of 60.3% on average. Notably, Aya-Vision-8B outperforms Pangea-7B by a significant margin (71.7% win-rate) even though Pangea includes a large proportion of multilingual data in its training.

Aya-Vision-8B also outperforms Pangea-7B across all 23 languages – ranging from 56% in English to 83.6% in Greek. Given that the “curse of multilinguality” leads to drop in per-language performance as the number of languages covered increases, Aya-Vision-8B is still extremely competitive with Molmo-7B (specifically optimized for English) with a win-rate of 48.3% in English while outperforming it over the other 22 languages with an average win-rate of 80%.

Finally, in addition to AyaVisionBench and m-WildVision, Aya-Vision-8B outperforms all models in the same parameter class on xChatBench as shown in Table 4. Notably, Aya-Vision-8B not only achieves a significant margin against models like Pangea-7B, Molmo-7B-D, and Llama-3.2-11B, but also outperforms much larger models such as Molmo-72B and Llama-3.2-90B by 28.5% and 14.7% relative increase, validating its strong conversational ability.

Aya Vision outperforms far larger models. While scaling model size has demonstrated tangible gains in model performance [Kaplan et al., 2020]; complementing this with careful data and model optimization techniques yields significant efficiency gains. Such optimizations improve the underlying scaling dynamics, reducing the parameter count needed for equivalent performance [Hooker, 2024]. Figure 7 shows pairwise win-rates averaged over 23 languages for Aya-Vision-32B on AyaVisionBench and m-WildVision. Across both AyaVisionBench and m-WildVision, Aya-Vision-32B consistently outperforms models over $2 \times$ larger, such as Molmo-72B, Qwen-2.5-VL-72B, and Llama-3.2-90B-Vision by win-rates ranging from $48.5\%$ to $73\%$. Notably, Aya-Vision-32B outperforms Llama-3.2-90B-Vision on AyaVisionBench and m-WildVision by $65.9\%$ and $73\%$ win-rates, respectively. The closest competitor to Aya-Vision-32B is Qwen-2.5-VL-72B, where Aya-Vision-32B outperforms Qwen-2.5-VL-72B by $50.8\%$ win-rate on average across both datasets. This showcases our critical focus on efficiency by achieving more using less compute. This also enables greater support for the research community, who often have more limited access to compute resources.

### 6.2 Multilingual Multimodal Academic Benchmarks

Aya Vision models achieve competitive performance in multiple-choice or short-form academic benchmarks. Aya Vision models are optimized for open-ended real-world usage rather than academic benchmarks featuring multiple-choice or short-form answers. These benchmarks, typically designed as visual question answering tasks, tend to prioritize constrained, static evaluation formats and often fail to capture the full generative capabilities of modern MLLMs. As noted in prior work [Muennighoff et al., 2022; Agrawal et al., 2024; Deitke et al., 2024; Üstün et al., 2024], performance on such benchmarks correlates weakly with real-world open-ended tasks. Nonetheless, Aya Vision models demonstrate strong performance across these evaluations. Results are reported in Table 4.

Notably, on MaxM, a short-form VQA benchmark, Aya-Vision-8B outperforms all models in its parameter class, including larger ones like Pixtral-12B and LLaMA-3.2-11B-Vision. Similarly, on Kaleidoscope, it performs competitively with Qwen-2.5-VL-7B and surpasses all other baselines.

Finally, our 32B model Aya Vision model exhibits competitive performance on academic benchmarks against models more than $2 \times$ its size. Aya-Vision-32B outperforms Molmo-72B on all benchmarks except xMMMU, and closely matches Llama-3.2-90B-Vision, despite being nearly $3 \times$ smaller.

### 6.3 Text-Only Performance

Aya Vision models punch above their size in text-only preference evaluation. A key concern with multimodal models is that introducing vision can degrade existing text performance. Hence, we evaluate the final overall performance in text performance. Figure 8 shows win-rates for Aya Vision models against the baselines on m-ArenaHard dataset, averaged over 23 languages. At 8B parameter scale, Aya-Vision-8B outperforms all the models except Gemini-Flash1.5-8B, which is a proprietary model. Compared to models that are larger than ours, while Aya-Vision-8B beats Llama-3.2-11B-Vision with a 63.4% win-rate, it is outperformed by Pixtral-12B with 44.0% win-rate. For the larger model comparison, Aya-Vision-32B outperforms Molmo-72B and Qwen-2.5-VL-72B by win-rates of 77.3% and 50.9% respectively. Our 32B model is competitive with Llama-3.2-90B-Vision with a 43.2% win-rate. Considered together with superior multimodal win-rates (Figure 6 & Figure 7), these results show the relative preservation in text performance while adding best-in-class multimodal abilities.

Aya Vision recovers open-ended text-only performance in a significantly higher degree than the baselines. As an additional perspective on text-only performance, Figure 5 compares the text-only win-rates on mArenaHard for Aya-Vision-8B, Pangea-7B, Qwen-2.5-7B, and Molmo-7B compared to the LLMs they were initialized from. Here, Aya-Vision-8B with cross-modal merging makes significant strides towards much closer performance to the initial LLM – limiting the degradation to within 5.9%. This degradation, however, is significantly higher in the other models evaluated, 16.4% for Pangea, 22.1% for Qwen-2.5, and 44.1% for Molmo compared to their initial LLMs. These results highlight the benefits of our cross-modal merging framework.

It is easier to recover text-only performance in academic benchmarks compared to open-ended evaluation. As we show in § 3, maintaining the base LLM's text-only performance in academic benchmarks is much easier than preference evaluation due to the nature of these benchmarks. Hence, the performance of similar-sized models is closer in these benchmarks. At 8B parameter scale, Aya-Vision-8B achieves the best average performance across text-only benchmarks of $64.41\%$, where it outperforms all models in FLORES $(\mathsf{En} \rightarrow \mathsf{X}, 23$ languages) and reaches the second-best performance in both MGSM and IFEval, after Pixtral-12B and Llama-3.2-11B-Vision respectively. Notably, both models are much larger than our 8B model. For Aya-Vision-32B, our model achieves second-best performance for FLORES, but falls behind other models on other tasks. We relate this to the original performance of base LLMs in these benchmarks, where recovery is relatively straightforward. It is important to note that the models compared to Aya-Vision-32B are over $2\times$ its size (72B and 90B models). Overall, we observe that both multimodal and text-only academic benchmark results have poor alignment with their open-ended generation counterparts; as demonstrated in prior works [Muennighoff et al., 2022; Üstün et al., 2024] due to their rigid metrics emphasizing precise format compliance at the expense of semantic correctness and quality of generations.

![](images/ab5fb28accea4a517b430335bd078db16d9aa4a8e9273a90af59accd190215a1.webp)

![](images/63919b4e82f0118066291cd78e0afd7168f49b855f4e0d2eb34d7d1ce852554f.webp)  
Figure 9: Impact of cross-modal merging across various merge ratios. Multimodal and text win-rates are calculated against Pangea-7B on AyaVisionBench and m-ArenaHard respectively over 7 languages. Multimodal academic benchmark is an average of CVQA and xMMMU; Text-Only academic benchmarks are averaged over IFEval, MGSM and MMMLU (subset).

## 7 Key Ablations and Discussion

To isolate the impact of our design choices, we perform a set of controlled ablations focusing on – (1) cross-modal model merging, (2) comparison with the addition of text-only data, (3) multilingual data percentage during SFT, (4) the vision encoder, and (5) comparison of full model fine-tuning with low-rank adaptation, all at the 8B parameter scale. In each of these ablations, we only vary a single variable of interest, while keeping the rest of the experimental setup fixed. To evaluate each ablation, we use multimodal win-rates on AyaVisionBench and text win-rates on mArena-Hard using a subset of languages $^{17}$ against Pangea-7B. In addition, we also report scores on various academic benchmarks based on the ablation.

### 7.1 Model Merging Improves Multilingual Performance Across Tasks and Modalities

To understand the impact of our cross-modal model merging as the merging ratio changes, we ablate the interpolation weight $\alpha$ in Equation (1) for the multimodal LLM, and evaluate the resulting merged multimodal LLMs. An $\alpha$ of 0 corresponds to purely the text-only model whereas an $\alpha$ of 1 corresponds to just the post-multimodal training model. In addition to the win-rates for both multimodal and text-only, we report the average of CVQA and xMMMU for academic vision benchmarks and IFEval, MMMLU (subset), and MGSM for text-only academic benchmarks.

While our original motivation for model merging was retention of performance on text-only multilingual benchmarks, Figure 9 (left) shows that our novel cross-modal merging recipe additionally boosts multilingual vision win-rates as the interpolation weight for text-only model increases. Below 0.6 multimodal interpolation weight, the text-only win-rates keep climbing; however, the vision win-rates saturate. For academic benchmarks, we again observe a similar trend – as the ratio of the text-only model increases, text-only benchmarks rapidly increase until 0.5, following which the gains are minimal. Interestingly, even academic multimodal benchmarks see a minor gain due to model merging. Based on these results, we chose 0.4 as the merging ratio for both our 8B and 32B models.

### 7.2 Model merging is more effective than adding seen text data for cross-modal transfer

An alternate approach to recover performance on text-only tasks is to include a certain percentage of text-only data in the training mixture. To understand the role of text-only data on multimodal and text-only win-rates and specifically compare it with our cross-modal merging approach, we train 3 variants with varying proportions of text data – 0%, 10%, and 30%. For the variants with text-data added, we evaluate the final checkpoints without merging, and compare with the model where our merging recipe is applied on the variant with 0% text-data. Figure 10 shows the results of these experiments.

While increasing the amount of text-only data improves the quality of generations for textual prompts as indicated by win-rates going from 50.2% to 74.8%; these gains do not translate to multimodal prompts. In fact, as seen in Figure 10 these win-rates are substantially lower than those obtained by training on purely multimodal data followed by merging with a weight of 0.4. Additionally, increasing the amount of text data added from 10% to 30% leads to a slight decrease in the multimodal win-rates due to increasing share of model capacity being used for text-only modeling. This highlights the simplicity and efficacy of our model merging framework at cross-modal transfer of capabilities.

![](images/d0cafc70a5e12e9c2a3b3edcb42ed34d6873375fde89bd514d17058b218d264a.webp)  
Figure 10: Modal merging is an efficient way to enable cross-modal transfer. Multimodal and text-only win-rates on AyaVisionBench and m-ArenaHard against Pangea-7B. We increase the amount of text-only mixture in SFT and compare to cross-modal merging (dashed line).

![](images/de3b4c30b7e64eda680a1b1ea08aa552f1c9644c9cb1222dace9439b8b2ef585.webp)

![](images/134dc77463f2afe3f1577d4994a4cc452f9ceccc3ba026fedc90a0fe6e211002.webp)  
Figure 11: A balanced data mixture is essential for multilingual multimodal performance. Multimodal and text win-rates are calculated against Pangea-7B on AyaVisionBench and m-ArenaHard respectively over 7 languages. Multimodal academic benchmark is an average of CVQA and xMMMU; Text-Only academic benchmarks are averaged over IFEval, MGSM and MMMLU (subset).

### 7.3 Data Improvements has the Highest Impact on the Quality of Generations

Our data generation framework has a strong emphasis on the quality but can we quantify the importance of the data improvement process? To answer this question, we train 2 variants – (1) with only existing open-source data, (2) with the data mixture proposed in § 3 – holding the amount of data and iterations during training fixed; and measure the multimodal win-rates. Please note that no merging is performed here to allow for a cleaner comparison. Figure 12 shows the impact of synthetic annotations on the win-rates. Compared to variant (1) trained purely on original task-specific data, our data improvements lead to the largest jump in win-rates – 17% amongst our various interventions.

![](images/5093da6672c5921f50ad90b66a13884df15bbc4959ebc147fda036a1926c3881.webp)  
Figure 12: Impact of various interventions. Step-by-step improvements in Aya Vision 8B's pairwise win-rates against Pangea-7B.

This underscores the importance of fluent, detailed and diverse completions in the training data mixture towards building a strong conversational multimodal model. Additionally, when paired with cross-modal merging the total improvement increases to nearly 30%.

### 7.4 A Balanced Data Mixture is Essential for Multilingual Multimodal Performance

An important question in building a multilingual multimodal model is - What is the right ratio of multilingual data in the training mixture?

To answer this question, we train 3 variants with varying proportions of multilingual multimodal data - $17.5\%$, $35\%$, and $67\%$, which is uniformly distributed across 22 languages (except English). We compare these variants using preference evaluation (win-rates), and a subset of multimodal and text-only academic benchmarks. Note that we merge each trained checkpoint with the text-only model with the same interpolation factor $(\alpha)$ to make it consistent with our final recipe. Figure 11 shows the results.

Balanced multilingual data leverages cross-lingual transfer from English for best performance across modalities and languages. We observe that increasing the ratio of multilingual multimodal data from 35% to 67% leads to degradation in the quality of generations – reducing the win-rates from 71.4% to 68.7%, and also hurts multimodal academic benchmarks, emphasizing the importance of the balance between English and multilingual data. Given the scarcity of high-quality multilingual multimodal data, upsampling this bucket requires repeating the data multiple times, limiting its benefit in multilingual multimodal performance. Additionally, a sufficient percentage of the more diverse English data is crucial for cross-lingual transfer. Therefore, we use 35% of multilingual data in our final recipe, leaving 65% for a diverse set of English datasets, which includes selected original datasets (34%), and a high-quality synthetically re-annotated dataset (31%) as presented in Section 3.

### 7.5 Low Rank Finetuning is Comparable to Full Finetuning

Low-rank training (LoRA) is an extremely performant method to reduce the hardware footprint during training for improved efficiency. LoRA drastically reduces the number of trainable parameters and optimizer states to be stored in the accelerator memory [Zadouri et al., 2023]. Furthermore, freezing the LLM and constraining the rank of updates has the potential to prevent catastrophic forgetting on text-only prompts. To understand the impact of the rank of training updates during the SFT stage, we train 2 variants on the same data – (1) trained with LoRA (rank = 256, $\alpha = 512$ ) [Hu et al., 2022] while (2) is trained with full finetuning (all network weights are updated). Once both the models are trained, we merge the multimodal updates to the text-only language model with a weight ( $\alpha$ ) of 0.5. Finally, we evaluate both variants on multimodal and text win-rates; and

![](images/da8a0c73e065ed7c4d1239b013ab840880a8fb5b18bebdb7a4e8f38658073d12.webp)  
Figure 13: Impact of training with LoRA vs. Full-Finetuning. We compare vision win-rates (left) and text-only win-rates (center) against Pangea-7B averaged across 7 languages. We also report the average of CVQA and xMMMU (right).

academic benchmarks like CVQA and xMMMU. Figure 13 shows the results on all the above tasks.

On academic tasks like CVQA and xMMMU, we observe that both variants perform equally well, 51.2 vs 51.0 average accuracy for LoRA and full model fine-tuning, respectively. On multimodal win-rate evaluations, both models are extremely close – with 68.4% and 67.2% win-rates for the LoRA and fully-finetuned variants respectively. Any improvement exhibited by the LoRA variant on win-rates is well within the noise-margin. On text-only win-rates, the LoRA variant is 3.4% better than full-finetuning which can be attributed to the frozen LLM backbone during training and the amenability of LoRA model to merging due to the shared optimization trajectory.

## 8 Related Work

Visual Instruction Tuning Visual instruction tuning [Liu et al., 2023c; Chen et al., 2023; Liu et al., 2024; Chen et al., 2024; Agrawal et al., 2024; Wang et al., 2024b; Deitke et al., 2024; Bai et al., 2025] combines a pre-trained vision encoder [Radford et al., 2021; Zhai et al., 2023; Chen et al., 2024; Tschannen et al., 2025] with an off-the-shelf large language model via a dedicated vision-language connector. This process extends the LLM's text capabilities into the visual domain while retaining its desirable attributes—such as in-context learning, reasoning, and instruction following. As a result, visual instruction tuning has emerged as a highly effective method to achieve state-of-the-art performance on a wide range of tasks—even outperforming certain proprietary models.

Multilingual Multimodal Models Initial works on multilingual multimodal models [Ni et al., 2021; Jain et al., 2021; Zeng et al., 2023] focused on learning robust, universal representations for retrieval tasks across modalities. However, these models require further downstream training to be used as generative models. On the other hand, [Geigle et al., 2023; Chen et al., 2023; Yue et al., 2024b] perform large-scale multilingual multi-task fine-tuning to enable multilingual understanding and generation. However, they focus only on vision-language academic benchmarks which are reference based – focusing on exact matches rather than free-form holistic evaluations of the generations.

Multilingual Multimodal Evaluations Multilingual multimodal evaluation benchmarks have traditionally focused on visual question answering (VQA) tasks, where the model-generated response must exactly match a human-provided reference answer [Changpinyo et al., 2022; Romero et al., 2024; Tang et al., 2024]. This approach often penalizes responses that are semantically correct but differ syntactically from the reference [Agrawal et al., 2024]. To address these limitations, recent work [Yue et al., 2024b; Maaz et al., 2024] has proposed multilingual multimodal chat benchmarks. Instead of relying solely on exact matches, these benchmarks evaluate free-form responses by employing a Vision-Language model as an adjudicator—either by scoring responses against a detailed rubric or by selecting the superior generation from a pair of outputs.

Multimodal Merging Recent work by Zhu et al. [2025] introduces REMEDY, a method for merging VLM weights – including the connector layer – after low-rank fine-tuning on various VLM tasks. However, REMEDY does not address the merging of weights that have been trained for different modalities. In a closely related concurrent work, Li et al. [2025] merge a text-only reward model with a vision-language model with the goal to specifically transfer the reward modeling capabilities from the text-based reward model to build a multimodal reward model.

## 9 Conclusion

In this work, we introduced Aya Vision, a family of multilingual vision-language models (8B and 32B) designed to improve multimodal understanding across 23 languages. Addressing key challenges in this space, we propose a scalable synthetic annotation framework to overcome multilingual data scarcity, and a training-free model merging approach to preserve text-only performance during multimodal training. Our models outperform existing open-weight baselines and are supported by AyaVisionBench, a benchmark tailored for evaluating generative multilingual multimodal systems. By releasing our models and evaluation suite, we aim to lower barriers for research in this area and support continued progress toward more inclusive and linguistically diverse multimodal AI.

## 10 Acknowledgements

Thank you to all our colleagues across Cohere who jumped in to help test Aya Vision in their language: Ivan Zhang, Irem Ergün, Eddie Kim, Hemant Jain, Wei-Yin Ko, Adrian Morisot, Rod Hajjar, Gokce Keskin, Trushant Kalyanpur, Julia Kreutzer, Olivia Lasche, Dennis Aumiller, Felipe Cruz Salinas, Alice Schoenauer Sebag, Dwarak Talupuru, Diana Abagyan, Ammar Khairi, Huey Sun, Varun Kumethi, Viraat Aryabumi, Sungjin Hong, Trent Fowlers, Lidiya Murakhovska, Aidan Peppin, Jay Alammar, Samuel Cahyawijaya, Brittawnya Prince, Daniel D'souza and Vivek Muppalla.

And to the members of our Open Science Community who shared their expertise and insights: Ahmad Anis, Amir Nuriyev, Bronson Bakunga,, Daniel Laurin, Danylo Boiko, David Cairuz, Dina Kliuchareva, Dominik Krzemiński, Erika Watanabe, Fernanda Guerriero Antunes, Gimei Alex, Jie Gao, Joana da Matta, Joseph Pollack, Karthik Kanjula, Kenny Rebelo, Kentaro Kojima, Kian Kyers, Lana Ludmila, Leticia Mie Otani, Louisa Chang, Marek Suppa, Mayuko Koizumi, Mei E., Mei Hirata, Micol Altomare, Nicole Mak, Ning Sun, Rami Rao, Reuben Fernandes, Reza Rob, Selina Tong, Shayekh Bin Islam, Shirley Au, Silvia Fernandez, Sree Harsha Nelaturu, Tai Guratti, Teresa Shiho Waddell, Thiago Correia, Xuelong An Wang, and Yanny Li.

The authors would also like to thank Fraser Greenlee for his contributions during the early stages of this project.

## References

Aakanksha, Arash Ahmadian, Seraphina Goldfarb-Tarrant, Beyza Ermis, Marzieh Fadaee, and Sara Hooker. Mix data or merge models? optimizing for diverse multi-task learning, 2024a. URL https://arxiv.org/abs/2410.10801.

Arash Aakanksha, Ahmadian, Beyza Ermis, Seraphina Goldfarb-Tarrant, Julia Kreutzer, Marzieh Fadaee, Sara Hooker, et al. The multilingual alignment prism: Aligning global and local preferences to reduce harm. arXiv preprint arXiv:2406.18682, 2024b.

Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In AAAI, 2019.

Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, Baptiste Bout, Devendra Chaplot, Jessica Chudnovsky, Diogo Costa, Baudouin De Monicault, Saurabh Garg, Theophile Gervet, et al. Pixtral 12b. arXiv preprint arXiv:2410.07073, 2024.

Anthropic. Claude 3.7 sonnet system card. https://assets.anthropic.com/m/785e231869ea8b3b/original/claude-3-7-sonnet-system-card.pdf, February 2025. Accessed: 2025-04-17.

Viraat Aryabumi, John Dang, Dwarak Talupuru, Saurabh Dash, David Cairuz, Hangyu Lin, Bharat Venkitesh, Madeline Smith, Jon Ander Campos, Yi Chern Tan, Kelly Marchisio, Max Bartolo, Sebastian Ruder, Acyr Locatelli, Julia Kreutzer, Nick Frosst, Aidan Gomez, Phil Blunsom, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. Aya 23: Open weight releases to further multilingual progress, 2024a. URL https://arxiv.org/abs/2405.15032.

Viraat Aryabumi, John Dang, Dwarak Talupuru, Saurabh Dash, David Cairuz, Hangyu Lin, Bharat

Venkitesh, Madeline Smith, Jon Ander Campos, Yi Chern Tan, et al. Aya 23: Open weight releases to further multilingual progress. arXiv preprint arXiv:2405.15032, 2024b.

Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. Qwen-vl: A versatile vision-language model for understanding, localization, text reading, and beyond. arXiv preprint arXiv:2308.12966, 2023.

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report, 2025. URL https://arxiv.org/abs/2502.13923.

Assaf Ben-Kish, Moran Yanuka, Morris Alper, Raja Giryes, and Hadar Averbuch-Elor. Mocha: Multi-objective reinforcement mitigating caption hallucinations. arXiv preprint arXiv:2312.03631, 2, 2023.

Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, et al. Paligemma: A versatile 3b vlm for transfer. arXiv preprint arXiv:2407.07726, 2024.

Ali Furkan Biten, Rubèn Tito, Andrés Mafla, Lluis Gomez, Marçal Rusiñol, C.V. Jawahar, Ernest Valveny, and Dimosthenis Karatzas. Scene text visual question answering. In 2019 IEEE/CVF International Conference on Computer Vision (ICCV), pp. 4290–4300, 2019. doi: 10.1109/ICCV.2019.00439.

Yuri Bizzoni, Tom S Juzek, Cristina España-Bonet, Koel Dutta Chowdhury, Josef van Genabith, and Elke Teich. How human is machine translationese? comparing human and machine translations of text and speech. In Proceedings of the 17th International conference on spoken language translation, pp. 280–290, 2020.

Soravit Changpinyo, Linting Xue, Michal Yarom, Ashish V Thapliyal, Idan Szpektor, Julien Amelot, Xi Chen, and Radu Soricut. Maxm: Towards multilingual visual question answering. arXiv preprint arXiv:2209.05401, 2022.

Xi Chen, Josip Djolonga, Piotr Padlewski, Basil Mustafa, Soravit Changpinyo, Jialin Wu, Carlos Riquelme Ruiz, Sebastian Goodman, Xiao Wang, Yi Tay, et al. Pali-x: On scaling up a multilingual vision and language model. arXiv preprint arXiv:2305.18565, 2023.

Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to gpt-4v? closing the gap to commercial multimodal models with open-source suites. Science China Information Sciences, 67(12):220101, 2024.

Zhiyu Chen, Wenhu Chen, Charese Smiley, Sameena Shah, Iana Borova, Dylan Langdon, Reema Moussa, Matt Beane, Ting-Hao Huang, Bryan Routledge, et al. Finqa: A dataset of numerical reasoning over financial data. arXiv preprint arXiv:2109.00122, 2021.

Team Cohere, Aakanksha, Arash Ahmadian, Marwan Ahmed, Jay Alammar, Yazeed Alnumay, Sophia Althammer, Arkady Arkhangorodsky, Viraat Aryabumi, Dennis Aumiller, Raphaël Avalos, Zahara Aviv, Sammie Bae, Saurabh Baji, Alexandre Barbet, Max Bartolo, Björn Bebensee, Neeral Beladia, Walter Beller-Morales, Alexandre Bérard, Andrew Berneshawi, Anna Bialas,

Phil Blunsom, Matt Bobkin, Adi Bongale, Sam Braun, Maxime Brunet, Samuel Cahyawijaya, David Cairuz, Jon Ander Campos, Cassie Cao, Kris Cao, Roman Castagné, Julián Cendrero, Leila Chan Currie, Yash Chandak, Diane Chang, Giannis Chatziveroglou, Hongyu Chen, Claire Cheng, Alexis Chevalier, Justin T. Chiu, Eugene Cho, Eugene Choi, Eujeong Choi, Tim Chung, Volkan Cirik, Ana Cismaru, Pierre Clavier, Henry Conklin, Lucas Crawhall-Stein, Devon Crouse, Andres Felipe Cruz-Salinas, Ben Cyrus, Daniel D'souza, Hugo Dalla-Torre, John Dang, William Darling, Omar Darwiche Domingues, Saurabh Dash, Antoine Debugne, Théo Dehaze, Shaan Desai, Joan Devassy, Rishit Dholakia, Kyle Duffy, Ali Edalati, Ace Eldeib, Abdullah Elkady, Sarah Elsharkawy, Irem Ergün, Beyza Ermis, Marzieh Fadaee, Boyu Fan, Lucas Fayoux, Yannis Flet-Berliac, Nick Frosst, Matthias Gallé, Wojciech Galuba, Utsav Garg, Matthieu Geist, Mohammad Gheshlaghi Azar, Seraphina Goldfarb-Tarrant, Tomas Goldsack, Aidan Gomez, Victor Machado Gonzaga, Nithya Govindarajan, Manoj Govindassamy, Nathan Grinsztajn, Nikolas Gritsch, Patrick Gu, Shangmin Guo, Kilian Haefeli, Rod Hajjar, Tim Hawes, Jingyi He, Sebastian Hofstätter, Sungjin Hong, Sara Hooker, Tom Hosking, Stephanie Howe, Eric Hu, Renjie Huang, Hemant Jain, Ritika Jain, Nick Jakobi, Madeline Jenkins, JJ Jordan, Dhruti Joshi, Jason Jung, Trushant Kalyanpur, Siddhartha Rao Kamalakara, Julia Kedrzycki, Gokce Keskin, Edward Kim, Joon Kim, Wei-Yin Ko, Tom Kocmi, Michael Kozakov, Wojciech Kryściński, Arnav Kumar Jain, Komal Kumar Teru, Sander Land, Michael Lasby, Olivia Lasche, Justin Lee, Patrick Lewis, Jeffrey Li, Jonathan Li, Hangyu Lin, Acyr Locatelli, Kevin Luong, Raymond Ma, Lukas Mach, Marina Machado, Joanne Magbitang, Brenda Malacara Lopez, Aryan Mann, Kelly Marchisio, Olivia Markham, Alexandre Matton, Alex McKinney, Dominic McLoughlin, Jozef Mokry, Adrien Morisot, Autumn Moulder, Harry Moynehan, Maximilian Mozes, Vivek Muppalla, Lidiya Murakhovska, Hemangani Nagarajan, Alekhya Nandula, Hisham Nasir, Shauna Nehra, Josh Netto-Rosen, Daniel Ohashi, James Owers-Bardsley, Jason Ozuzu, Dennis Padilla, Gloria Park, Sam Passaglia, Jeremy Pekmez, Laura Penstone, Aleksandra Piktus, Case Ploeg, Andrew Poulton, Youran Qi, Shubha Raghvendra, Miguel Ramos, Ekagra Ranjan, Pierre Richemond, Cécile Robert-Michon, Aurélien Rodriguez, Sudip Roy, Laura Ruis, Louise Rust, Anubhav Sachan, Alejandro Salamanca, Kailash Karthik Saravanakumar, Isha Satyakam, Alice Schoenauer Sebag, Priyanka Sen, Sholeh Sepehri, Preethi Seshadri, Ye Shen, Tom Sherborne, Sylvie Chang Shi, Sanal Shivaprasad, Vladyslav Shmyhlo, Anirudh Shrinivason, Inna Shteinbuk, Amir Shukayev, Mathieu Simard, Ella Snyder, Ava Spataru, Victoria Spooner, Trisha Starostina, Florian Strub, Yixuan Su, Jimin Sun, Dwarak Talupuru, Eugene Tarassov, Elena Tommasone, Jennifer Tracey Billy Trend, Evren Tumer, Ahmet Üstün, Bharat Venkitesh, David Venuto, Pat Verga, Maxime Voisin, Alex Wang, Donglu Wang, Shijian Wang, Edmond Wen, Naomi White, Jesse Willman Marysia Winkels Chen Xia Jessica Xie Minjie Xu Bowen Yang Tan Yi-Chern Ivan Zhang Zhenyu Zhao and Zhoujie Zhao. Command a: An enterprise-ready large language model 2025. URL https://arxiv.org/abs/2504.00698.

Marta R Costa-Jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, et al. No language left behind: Scaling human-centered machine translation. arXiv preprint arXiv:2207.04672, 2022.

Wenliang Dai, Nayeon Lee, Boxin Wang, Zhuolin Yang, Zihan Liu, Jon Barker, Tuomas Rintamaki, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nvlm: Open frontier-class multimodal llms. arXiv preprint arXiv:2409.11402, 2024.

John Dang, Shivalika Singh, Daniel D'souza, Arash Ahmadian, Alejandro Salamanca, Madeline Smith, Aidan Peppin, Sungjin Hong, Manoj Govindassamy, Terrence Zhao, et al. Aya

expanse: Combining research breakthroughs for a new multilingual frontier. arXiv preprint arXiv:2412.04261, 2024.

Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art multimodal models. arXiv preprint arXiv:2409.17146, 2024.

Yihao Ding, Siwen Luo, Hyunsuk Chung, and Soyeon Caren Han. Vqa: A new dataset for real-world vqa on pdf documents. In Joint European Conference on Machine Learning and Knowledge Discovery in Databases, pp. 585–601. Springer, 2023.

Beyza Ermis, Luiza Pozzobon, Sara Hooker, and Patrick Lewis. From one to many: Expanding the scope of toxicity mitigation in language models. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), Findings of the Association for Computational Linguistics: ACL 2024, pp. 15041–15058, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-acl.893. URL https://aclanthology.org/2024.findings-acl.893/.

Yunhao Fang, Ligeng Zhu, Yao Lu, Yan Wang, Pavlo Molchanov, Jan Kautz, Jang Hyun Cho, Marco Pavone, Song Han, and Hongxu Yin. Vila $^{2}$: Vila augmented vila, 2024. URL https://arxiv.org/abs/2407.17453.

Jonathan Frankle, Gintare Karolina Dziugaite, Daniel Roy, and Michael Carbin. Linear mode connectivity and the lottery ticket hypothesis. In International Conference on Machine Learning, pp. 3259–3269. PMLR, 2020.

Samir Yitzhak Gadre, Gabriel Ilharco, Alex Fang, Jonathan Hayase, Georgios Smyrnis, Thao Nguyen, Ryan Marten, Mitchell Wortsman, Dhruba Ghosh, Jieyu Zhang, et al. Datacomp: In search of the next generation of multimodal datasets. Advances in Neural Information Processing Systems, 36:27092–27112, 2023.

Gregor Geigle, Abhay Jain, Radu Timofte, and Goran Glavaš. mblip: Efficient bootstrapping of multilingual vision-llms. arXiv preprint arXiv:2307.06930, 2023.

Charles Goddard, Shamane Siriwardhana, Malikeh Ehghaghi, Luke Meyers, Vladimir Karpukhin, Brian Benedict, Mark McQuade, and Jacob Solawetz. Arcee's mergekit: A toolkit for merging large language models. In Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing: Industry Track, pp. 477–485, 2024.

Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the v in vqa matter: Elevating the role of image understanding in visual question answering. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 6904–6913, 2017.

Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Anisha Gunjal, Jihan Yin, and Erhan Bas. Detecting and preventing hallucinations in large vision language models. arXiv preprint arXiv:2308.06394, 2023.

Jarvis Guo, Tuney Zheng, Yuelin Bai, Bo Li, Yubo Wang, King Zhu, Yizhi Li, Graham Neubig, Wenhu Chen, and Xiang Yue. Mammoth-vl: Eliciting multimodal reasoning with instruction tuning at scale. arXiv preprint arXiv:2412.05237, 2024.

Francisco Guzmán, Peng-Jen Chen, Myle Ott, Juan Pino, Guillaume Lample, Philipp Koehn, Vishrav Chaudhary, and Marc'Aurelio Ranzato. The flores evaluation datasets for low-resource machine translation: Nepali-english and sinhala-english. arXiv preprint arXiv:1902.01382, 2019.

Kai Hartung, Aaricia Herygers, Shubham Vijay Kurlekar, Khabbab Zakaria, Taylan Volkan, Sören Gröttrup, and Munir Georges. Measuring sentiment bias in machine translation. In International Conference on Text, Speech, and Dialogue, pp. 82–93. Springer, 2023.

Amr Hendy, Mohamed Abdelrehim, Amr Sharaf, Vikas Raunak, Mohamed Gabr, Hitokazu Matsushita, Young Jin Kim, Mohamed Afify, and Hany Hassan Awadalla. How good are gpt models at machine translation? a comprehensive evaluation. arXiv preprint arXiv:2302.09210, 2023.

Sara Hooker. On the limitations of compute thresholds as a governance strategy, 2024. URL https://arxiv.org/abs/2407.05694.

Yu-Chung Hsiao, Fedir Zubach, Gilles Baechler, Victor Carbune, Jason Lin, Maria Wang, Srinivas Sunkara, Yun Zhu, and Jindong Chen. Screenqa: Large-scale question-answer pairs over mobile app screenshots. arXiv preprint arXiv:2209.08199, 2022.

Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. ICLR, 1(2):3, 2022.

Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Suchin Gururangan, Ludwig Schmidt, Hannaneh Hajishirzi, and Ali Farhadi. Editing models with task arithmetic. arXiv preprint arXiv:2212.04089, 2022.

Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, and Andrew Gordon Wilson. Averaging weights leads to wider optima and better generalization. arXiv preprint arXiv:1803.05407, 2018.

Aashi Jain, Mandy Guo, Krishna Srinivasan, Ting Chen, Sneha Kudugunta, Chao Jia, Yinfei Yang, and Jason Baldridge. Mural: multimodal, multitask retrieval across languages. arXiv preprint arXiv:2109.05125, 2021.

Kushal Kafle, Brian Price, Scott Cohen, and Christopher Kanan. Dvqa: Understanding data visualizations via question answering. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 5648–5656, 2018.

Samira Ebrahimi Kahou, Vincent Michalski, Adam Atkinson, Ákos Kádár, Adam Trischler, and Yoshua Bengio. Figureqa: An annotated figure dataset for visual reasoning. arXiv preprint arXiv:1710.07300, 2017.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361, 2020.

Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14, pp. 235–251. Springer, 2016.

Aniruddha Kembhavi, Minjoon Seo, Dustin Schwenk, Jonghyun Choi, Ali Farhadi, and Hannaneh Hajishirzi. Are you smarter than a sixth grader? textbook question answering for multimodal machine comprehension. In 2017 IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp. 5376–5384, 2017. doi: 10.1109/CVPR.2017.571.

Ranjay Krishna, Yuke Zhu, Oliver Groth, Justin Johnson, Kenji Hata, Joshua Kravitz, Stephanie Chen, Yannis Kalantidis, Li-Jia Li, David A Shamma, et al. Visual genome: Connecting language and vision using crowdsourced dense image annotations. International journal of computer vision, 123:32–73, 2017.

Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset, Shahab Kamali, Stefan Popov, Matteo Malloci, Alexander Kolesnikov, et al. The open images dataset v4: Unified image classification, object detection, and visual relationship detection at scale. International journal of computer vision, 128(7):1956–1981, 2020.

Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison, Faeze Brahman, Lester James V Miranda, Alisa Liu, Nouha Dziri, Shane Lyu, et al. T\" ulu 3: Pushing frontiers in open language model post-training. arXiv preprint arXiv:2411.15124, 2024.

Hugo Laurençon, Andrés Marafioti, Victor Sanh, and Léo Tronchon. Building and better understanding vision-language models: insights and future directions. In Workshop on Responsibly Building the Next Generation of Multimodal Foundational Models, 2024a.

Hugo Laurençon, Léo Tronchon, Matthieu Cord, and Victor Sanh. What matters when building vision-language models? Advances in Neural Information Processing Systems, 37:87874–87907, 2024b.

Bo Li, Yuanhan Zhang, Liangyu Chen, Jinghao Wang, Fanyi Pu, Jingkang Yang, Chunyuan Li, and Ziwei Liu. Mimic-it: Multi-modal in-context instruction tuning. arXiv preprint arXiv:2306.05425, 2023a.

Chen-An Li, Tzu-Han Lin, Yun-Nung Chen, and Hung-yi Lee. Transferring textual preferences to vision-language understanding through model merging. arXiv preprint arXiv:2502.13487, 2025.

Lei Li, Yuwei Yin, Shicheng Li, Liang Chen, Peiyi Wang, Shuhuai Ren, Mukai Li, Yazheng Yang, Jingjing Xu, Xu Sun, et al. M3it: A large-scale dataset towards multi-modal multilingual instruction tuning. arXiv preprint arXiv:2306.04387, 2023b.

Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. arXiv preprint arXiv:2406.11939, 2024.

Yifan Li, Yifan Du, Kun Zhou, Jinpeng Wang, Wayne Xin Zhao, and Ji-Rong Wen. Evaluating object hallucination in large vision-language models. arXiv preprint arXiv:2305.10355, 2023c.

Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C Lawrence Zitnick. Microsoft coco: Common objects in context. In Computer vision-ECCV 2014: 13th European conference, zurich, Switzerland, September 6-12, 2014, proceedings, part v 13, pp. 740–755. Springer, 2014.

Fangyu Liu, Guy Emerson, and Nigel Collier. Visual spatial reasoning. Transactions of the Association for Computational Linguistics, 11:635–651, 2023a.

Fuxiao Liu, Kevin Lin, Linjie Li, Jianfeng Wang, Yaser Yacoob, and Lijuan Wang. Mitigating hallucination in large multi-modal models via robust instruction tuning. arXiv preprint arXiv:2306.14565, 2023b.

Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36:34892–34916, 2023c.

Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee. Improved baselines with visual instruction tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 26296–26306, 2024.

Pan Lu, Ran Gong, Shibiao Jiang, Liang Qiu, Siyuan Huang, Xiaodan Liang, and Song-Chun Zhu. Inter-gps: Interpretable geometry problem solving with formal language and symbolic reasoning. arXiv preprint arXiv:2105.04165, 2021.

Pan Lu, Liang Qiu, Kai-Wei Chang, Ying Nian Wu, Song-Chun Zhu, Tanmay Rajpurohit, Peter Clark, and Ashwin Kalyan. Dynamic prompt learning via policy gradient for semi-structured mathematical reasoning. In International Conference on Learning Representations (ICLR), 2023.

Yujie Lu, Dongfu Jiang, Wenhu Chen, William Yang Wang, Yejin Choi, and Bill Yuchen Lin. Wildvision: Evaluating vision-language models in the wild with human preferences. arXiv preprint arXiv:2406.11069, 2024.

Muhammad Maaz, Hanoona Rasheed, Abdelrahman Shaker, Salman Khan, Hisham Cholakal, Rao M Anwer, Tim Baldwin, Michael Felsberg, and Fahad S Khan. Palo: A polyglot large multimodal model for 5b people. arXiv preprint arXiv:2402.14818, 2024.

Andrés Marafioti, Orr Zohar, Miquel Farré, Merve Noyan, Elie Bakouch, Pedro Cuenca, Cyril Zakka, Loubna Ben Allal, Anton Lozhkov, Nouamane Tazi, et al. Smolvlm: Redefining small and efficient multimodal models. arXiv preprint arXiv:2504.05299, 2025.

Kenneth Marino, Mohammad Rastegari, Ali Farhadi, and Roozbeh Mottaghi. Ok-vqa: A visual question answering benchmark requiring external knowledge. In Proceedings of the IEEE/cvf conference on computer vision and pattern recognition, pp. 3195–3204, 2019.

Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. arXiv preprint arXiv:2203.10244, 2022.

Michael S Matena and Colin A Raffel. Merging models with fisher-weighted averaging. Advances in Neural Information Processing Systems, 35:17703–17716, 2022.

Minesh Mathew, Dimosthenis Karatzas, and C. V. Jawahar. Docvqa: A dataset for vqa on document images. In 2021 IEEE Winter Conference on Applications of Computer Vision (WACV), pp. 2199–2208, 2021. doi: 10.1109/WACV48630.2021.00225.

Philip M. McCarthy and Scott Jarvis. Mtld, vocd-d, and hd-d: A validation study of sophisticated approaches to lexical diversity assessment. Behavior Research Methods, 42(2):381–392, 2010. doi:10.3758/BRM.42.2.381.

Brandon McKinzie, Zhe Gan, Jean-Philippe Fauconnier, Sam Dodge, Bowen Zhang, Philipp Dufter, Dhruti Shah, Xianzhi Du, Futang Peng, Anton Belyi, et al. Mm1: methods, analysis and insights

from multimodal llm pre-training. In European Conference on Computer Vision, pp. 304–323. Springer, 2024.

Niklas Muennighoff, Teven Le Scao, Yacine Jernite Wang, Philipp Schmid, Rachel Bawden, Angela Fan, Vishrav Chaudhary, Matthias Gallé, et al. Crosslingual generalization through multitask finetuning. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing (EMNLP), 2022.

Toan Q Nguyen, Vishrav Chaudhary, Xian Wang, Raj Dabre, Maha Elbayad, Angela Fan, et al. Diverse multilingual pretraining for vision-language models. arXiv preprint arXiv:2402.13673, 2024.

Minheng Ni, Haoyang Huang, Lin Su, Edward Cui, Taroon Bharti, Lijuan Wang, Dongdong Zhang, and Nan Duan. M3p: Learning universal representations via multitask multilingual multimodal pre-training. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), pp. 3977–3986, June 2021.

OpenAI. Gpt-4o system card. https://arxiv.org/abs/2410.21276, October 2024. Accessed: 2025-04-17.

Esther Ploeger, Huiyuan Lai, Rik van Noord, and Antonio Toral. Towards tailored recovery of lexical diversity in literary machine translation. arXiv preprint arXiv:2408.17308, 2024.

Jordi Pont-Tuset, Jasper Uijlings, Soravit Changpinyo, Radu Soricut, and Vittorio Ferrari. Connecting vision and language with localized narratives, 2020.

Luiza Pozzobon, Beyza Ermis, Patrick Lewis, and Sara Hooker. Goodtriever: Adaptive toxicity mitigation with retrieval-augmented models, 2023. URL https://arxiv.org/abs/2310.07589.

Danti Pudjiati, Ninuk Lustyantie, Ifan Iskandar, and Tira Nur Fitria. Post-editing of machine translation: Creating a better translation of cultural specific terms. Language Circle: Journal of Language and Literature, 17(1):61–73, 2022.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International conference on machine learning, pp. 8748–8763. PmLR, 2021.

Leonardo Ranaldi and Giulia Pucci. Does the english matter? elicit cross-lingual abilities of large language models. In Proceedings of the 3rd Workshop on Multi-lingual Representation Learning (MRL), pp. 173–183, 2023.

Vikas Raunak, Amr Sharaf, Yiren Wang, Hany Hassan Awadallah, and Arul Menezes. Leveraging gpt-4 for automatic translation post-editing. arXiv preprint arXiv:2305.14878, 2023.

Ricardo Rei, Craig Stewart, Ana C Farinha, and Alon Lavie. Comet: A neural framework for mt evaluation. arXiv preprint arXiv:2009.09025, 2020.

Ricardo Rei, Nuno M Guerreiro, José Pombal, Daan van Stigt, Marcos Treviso, Luisa Coheur, José GC de Souza, and André FT Martins. Scaling up cometkiwi: Unbabel-ist 2023 submission for the quality estimation shared task. arXiv preprint arXiv:2309.11925, 2023.

Anna Rohrbach, Lisa Anne Hendricks, Kaylee Burns, Trevor Darrell, and Kate Saenko. Object hallucination in image captioning. arXiv preprint arXiv:1809.02156, 2018.

Angelika Romanou, Negar Foroutan, Anna Sotnikova, Zeming Chen, Sree Harsha Nelaturu, Shivalika Singh, Rishabh Maheshwary, Micol Altomare, Mohamed A Haggag, Alfonso Amayuelas, et al. Include: Evaluating multilingual language understanding with regional knowledge. arXiv preprint arXiv:2411.19799, 2024.

David Romero, Chenyang Lyu, Haryo Akbarianto Wibowo, Teresa Lynn, Injy Hamed, Aditya Nanda Kishore, Aishik Mandal, Alina Dragonetti, Artem Abzaliev, Atnafu Lambebo Tonja, et al. Cvqa: Culturally-diverse multilingual visual question answering benchmark. arXiv preprint arXiv:2406.05967, 2024.

Israfel Salazar, Manuel Fernández Burda, Shayekh Bin Islam, Arshia Soltani Moakhar, Shivalika Singh, Fabian Farestam, Angelika Romanou, Danylo Boiko, Dipika Khullar, Mike Zhang, et al. Kaleidoscope: In-language exams for massively multilingual vision evaluation. arXiv preprint arXiv:2504.07072, 2025.

Beatrice Savoldi, Marco Gaido, Luisa Bentivogli, Matteo Negri, and Marco Turchi. Gender bias in machine translation. Transactions of the Association for Computational Linguistics, 9:845–874, 2021.

Dustin Schwenk, Apoorv Khandelwal, Christopher Clark, Kenneth Marino, and Roozbeh Mottaghi. A-okvqa: A benchmark for visual question answering using world knowledge. In European conference on computer vision, pp. 146–162. Springer, 2022.

Uri Shaham, Avia Efrat, Tom Kwiatkowski, Raghav Gupta, Chau Tran, Caiming Xiong, and Nishant Subramani. Just a pinch of multilinguality improves instruction tuning. In Findings of the Association for Computational Linguistics (ACL), 2024.

Noam Shazeer. Glu variants improve transformer. arXiv preprint arXiv:2002.05202, 2020.

Lucas Shen. Lexicalrichness: A small module to compute textual lexical richness, 2022. URL https://github.com/LSYS/lexicalrichness.

Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, et al. Language models are multilingual chain-of-thought reasoners. arXiv preprint arXiv:2210.03057, 2022.

Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards vqa models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 8317–8326, 2019.

Shivalika Singh, Angelika Romanou, Clémentine Fourrier, David I Adelani, Jian Gang Ngui, Daniel Vila-Suero, Peerat Limkonchotiwat, Kelly Marchisio, Wei Qi Leong, Yosephine Susanto, et al. Global mmlu: Understanding and addressing cultural and linguistic biases in multilingual evaluation. arXiv preprint arXiv:2412.03304, 2024a.

Shivalika Singh, Freddie Vargus, Daniel Dsouza, Börje F. Karlsson, Abinaya Mahendiran, Wei-Yin Ko, Herumb Shandilya, Jay Patel, Deividas Mataciunas, Laura OMahony, Mike Zhang, Ramith Hettiarachchi, Joseph Wilson, Marina Machado, Luisa Souza Moura, Dominik Krzemiński, Hakimeh Fadaei, Irem Ergün, Ifeoma Okoh, Aisha Alaagib, Oshan Mudannayake, Zaid Alyafeai,

Vu Minh Chien, Sebastian Ruder, Surya Guthikonda, Emad A. Alghamdi, Sebastian Gehrmann, Niklas Muennighoff, Max Bartolo, Julia Kreutzer, Ahmet Üstün, Marzieh Fadaee, and Sara Hooker. Aya dataset: An open-access collection for multilingual instruction tuning, 2024b.

Yueqi Song, Tianyue Ou, Yibo Kong, Zecheng Li, Graham Neubig, and Xiang Yue. Visualpuzzles: Decoupling multimodal reasoning evaluation from domain knowledge. arXiv preprint arXiv:2504.10342, 2025.

Ryota Tanaka, Kyosuke Nishida, Kosuke Nishida, Taku Hasegawa, Itsumi Saito, and Kuniko Saito. Slidevqa: A dataset for document visual question answering on multiple images. arXiv preprint arXiv:2301.04883, 2023.

Jingqun Tang, Qi Liu, Yongjie Ye, Jinghui Lu, Shu Wei, Chunhui Lin, Wanqing Li, Mohamad Fitri Faiz Bin Mahmood, Hao Feng, Zhen Zhao, et al. Mtvqa: Benchmarking multilingual text-centric visual question answering. arXiv preprint arXiv:2405.11985, 2024.

Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv preprint arXiv:2405.09818, 2024a.

Gemini Team. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context, 2024b. URL https://arxiv.org/abs/2403.05530.

Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024.

Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changjiu Jiang, Cheng Chen, Cheng Li, Chenjun Xiao, Chenzhuang Du, Chonghua Liao, Chuning Tang, Congcong Wang, Dehao Zhang, Enming Yuan, Enzhe Lu, Fengxiang Tang, Flood Sung, Guangda Wei, Guokun Lai, Haiqing Guo, Han Zhu, Hao Ding, Hao Hu, Hao Yang, Hao Zhang, Haotian Yao, Haotian Zhao, Haoyu Lu, Haoze Li, Haozhen Yu, Hongcheng Gao, Huabin Zheng, Huan Yuan, Jia Chen, Jianhang Guo, Jianlin Su, Jianzhou Wang, Jie Zhao, Jin Zhang, Jingyuan Liu, Junjie Yan, Junyan Wu, Lidong Shi, Ling Ye, Longhui Yu, Mengnan Dong, Neo Zhang, Ningchen Ma, Qiwei Pan, Qucheng Gong, Shaowei Liu, Shengling Ma, Shupeng Wei, Sihan Cao, Siying Huang, Tao Jiang, Weihao Gao, Weimin Xiong, Weiran He, Weixiao Huang, Wenhao Wu, Wenyang He, Xianghui Wei, Xianqing Jia, Xingzhe Wu, Xinran Xu, Xinxing Zu, Xinyu Zhou, Xuehai Pan, Y. Charles, Yang Li, Yangyang Hu, Yangyang Liu, Yanru Chen, Yejie Wang, Yibo Liu, Yidao Qin, Yifeng Liu, Ying Yang, Yiping Bao, Yulun Du, Yuxin Wu, Yuzhi Wang, Zaida Zhou, Zhaoji Wang, Zhaowei Li, Zhen Zhu, Zheng Zhang, Zhexu Wang, Zhilin Yang, Zhiqi Huang, Zihao Huang, Ziyao Xu, and Zonghan Yang. Kimi k1.5: Scaling reinforcement learning with llms, 2025. URL https://arxiv.org/abs/2501.12599.

Peter Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Adithya Jairam Vedagiri IYER, Sai Charitha Akula, Shusheng Yang, Jihan Yang, Manoj Middepogu, Ziteng Wang, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. Advances in Neural Information Processing Systems, 37:87310–87356, 2024.

Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025.

Ahmet Üstün, Viraat Aryabumi, Zheng-Xin Yong, Wei-Yin Ko, Daniel D'souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, et al. Aya model: An instruction finetuned open-access multilingual language model. arXiv preprint arXiv:2402.07827, 2024.

Eva Vanmassenhove, Dimitar Shterionov, and Matthew Gwilliam. Machine translationese: Effects of algorithmic bias on linguistic complexity in machine translation. arXiv preprint arXiv:2102.00287, 2021.

Bryan Wang, Gang Li, Xin Zhou, Zhourong Chen, Tovi Grossman, and Yang Li. Screen2words: Automatic mobile ui summarization with multimodal learning. In The 34th Annual ACM Symposium on User Interface Software and Technology, pp. 498–510, 2021.

Fei Wang, Wenxuan Zhou, James Y Huang, Nan Xu, Sheng Zhang, Hoifung Poon, and Muhao Chen. mdpo: Conditional preference optimization for multimodal large language models. arXiv preprint arXiv:2406.11839, 2024a.

Jun Wang, Benjamin Rubinstein, and Trevor Cohn. Measuring and mitigating name biases in neural machine translation. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 2576–2590, 2022.

Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024b.

Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, et al. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. Advances in Neural Information Processing Systems, 37:113569–113697, 2024c.

Christoph Wendler. wendlerc/renderedtext, 2023. URL https://huggingface.co/datasets/wendlerc/RenderedText.

Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In International conference on machine learning, pp. 23965–23998. PMLR, 2022.

xAI. Realworldqa dataset, 2024. URL https://huggingface.co/datasets/xai-org/RealworldQA. Accessed on May 4, 2025.

Prateek Yadav, Derek Tam, Leshem Choshen, Colin A Raffel, and Mohit Bansal. Ties-merging: Resolving interference when merging models. Advances in Neural Information Processing Systems, 36:7093–7115, 2023.

Michihiro Yasunaga, Luke Zettlemoyer, and Marjan Ghazvininejad. Multimodal rewardbench: Holistic evaluation of reward models for vision language models, 2025. URL https://arxiv.org/abs/2502.14191.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 9556–9567, 2024a.

Xiang Yue, Yueqi Song, Akari Asai, Simran Khanuja, Anjali Kantharuban, Seungone Kim, Jean de Dieu Nyandwi, Lintang Sutawika, Sathyanarayanan Ramamoorthy, and Graham Neubig. Pangea: A fully open multilingual multimodal llm for 39 languages. In The Thirteenth International Conference on Learning Representations, 2024b.

Ted Zadouri, Ahmet Üstün, Arash Ahmadian, Beyza Ermiş, Acyr Locatelli, and Sara Hooker. Pushing mixture of experts to the limit: Extremely parameter efficient moe for instruction tuning. arXiv preprint arXiv:2309.05444, 2023.

Yan Zeng, Wangchunshu Zhou, Ao Luo, Ziming Cheng, and Xinsong Zhang. Cross-view language modeling: Towards unified cross-lingual cross-modal pre-training, 2023. URL https://arxiv.org/abs/2206.00621.

Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 11975–11986, 2023.

Yilun Zhao, Yunxiang Li, Chenying Li, and Rui Zhang. MultiHiertt: Numerical reasoning over multi hierarchical tabular and textual data. In Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 6588–6600, Dublin, Ireland, May 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.acl-long.454.

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023.

Didi Zhu, Yibing Song, Tao Shen, Ziyu Zhao, Jinluan Yang, Min Zhang, and Chao Wu. Remedy: Recipe merging dynamics in large vision-language models. In The Thirteenth International Conference on Learning Representations, 2025.

Fengbin Zhu, Wenqiang Lei, Youcheng Huang, Chao Wang, Shuo Zhang, Jiancheng Lv, Fuli Feng, and Tat-Seng Chua. TAT-QA: A question answering benchmark on a hybrid of tabular and textual content in finance. In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pp. 3277–3287, Online, August 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.acl-long.254. URL https://aclanthology.org/2021.acl-long.254.

Wenhao Zhu, Hongyi Liu, Qingxiu Dong, Jingjing Xu, Shujian Huang, Lingpeng Kong, Jiajun Chen, and Lei Li. Multilingual machine translation with large language models: Empirical results and analysis. arXiv preprint arXiv:2304.04675, 2023.

## A Evaluation Details

### A.1 AyaVisionBench

To create this dataset, we first sourced images from the test splits of various datasets included in Cauldron [Laurençon et al., 2024b], a large-scale collection of 50 high-quality vision datasets. By exclusively selecting images from the test splits, we ensured that none had been seen during model training. Following the original task categories defined in Cauldron, we randomly sampled 15 images from each of 9 distinct tasks, resulting in a total of 135 unseen images. For each image, we generated a corresponding question that required explicit visual understanding to answer. These questions were initially generated synthetically and then manually reviewed for clarity, relevance, and dependence on the visual content.

To support multilingual evaluation, each question was translated into 22 additional languages using Google Translate $^{18}$, covering all 23 languages supported by Aya Vision. All translations were subsequently verified by human annotators to ensure fidelity and naturalness. During human annotation, annotators were also asked to validate the prompts and provide reference answers for questions with deterministic answers. These reference answers are included in the benchmark. The resulting dataset, AyaVisionBench, offers a diverse and challenging benchmark for evaluating vision-language models in multilingual and open-ended contexts. Representative examples are shown in Figure 14.

![](images/90694b60fcecb3895709edab5bfbb4599c34406047a3d80ec8b0afd50f6b2a37.webp)

![](images/1d50dc713210efd132e374c4b33a04e181691895b5e1dafb2007d9c8fe384093.webp)

<table><tr><td colspan="2">Magazines sold</td></tr><tr><td>Month</td><td>Number of magazines</td></tr><tr><td>April</td><td>5,478</td></tr><tr><td>May</td><td>2,512</td></tr><tr><td>June</td><td>1,209</td></tr></table>

根据透过车窗看到的场景，这个地方可能正在庆祝或观察什么独特的文化传统或活动？  
Her ay yüzelik düşüş oranının benzer şekilde devam ettiği varsayıldığında, Ağustos ayında yaklaşık kaç derginin satılması beklenir?

Additionally, if the leaves are asymmetrical, with one side of the leaf blade lower than the other,

Reference: 1209 \* (0.46)^2 = 256

which term from the image corresponds to this characteristic? Reference: cuneate, oblique

Figure 14: Three sample entries from AyaVisionBench, illustrating a range of languages and image task types. From left to right: English (TQA [Kembhavi et al., 2017]), Chinese (VSR [Liu et al., 2023a]), and Turkish (TabMWP [Lu et al., 2023]). All images are sourced from the test sets of the respective datasets.

### A.2 Multimodal Acedemic Benchmarks

\- xMMMU [Yue et al., 2024b], a machine-translated version of 300 questions from the MMMU validation set into 6 languages to measure the multimodal understanding and reasoning.

\- MaXM [Changpinyo et al., 2022] evaluates vision-language models on multilingual VQA tasks in 7 languages.

\- CVQA [Romero et al., 2024] is a large-scale, multilingual VQA dataset to test models' understanding of cultural nuances in 31 languages.

\- MTVQA [Tang et al., 2024] evaluates multilingual multimodal models on text-centric scene understanding in 9 languages.

\- Kaleidoscope [Salazar et al., 2025] consists of 20,911 multimodal multiple-choice questions in 18 languages, designed to evaluate the reasoning and knowledge of vision-language models across diverse subjects and cultures.

### A.3 Text-Only Benchmarks

\- m-ArenaHard [Li et al., 2024] following [Dang et al., 2024], we use multilingual ArenaHard to measure the win-rates against other models across 23 languages to understand the impact of multimodal training on the model's text-only capabilities. We use gpt-4o-2024-11-20 [OpenAI, 2024] as the judge.

\- MGSM [Shi et al., 2022] evaluates the reasoning abilities of large language models with 250 grade-school math problems in 10 languages

\- Global MMLU-Lite [Singh et al., 2024a] is a multilingual MMLU test set spanning 42 languages

\- FLORES [Guzmán et al., 2019] is an evaluation benchmark for machine translation in low-resource languages.

\- IFEval [Zhou et al., 2023] is a benchmark designed to assess the ability of large language models to follow verifiable instructions.

## B Training Hyerparameters

Table 6: Training Hyper-parameters for Aya Vision-8B and Aya Vision-32B models

<table><tr><td>Aya Vision</td><td>8B</td><td>32B</td></tr><tr><td colspan="3">Vision Encoder</td></tr><tr><td>Params</td><td>400M</td><td>400M</td></tr><tr><td>Dim</td><td>1152</td><td>1152</td></tr><tr><td>MLP Dim</td><td>4304</td><td>4304</td></tr><tr><td>Act.</td><td>GELU</td><td>GELU</td></tr><tr><td>Heads</td><td>16</td><td>16</td></tr><tr><td>KV Heads</td><td>16</td><td>16</td></tr><tr><td>Layers</td><td>27</td><td>27</td></tr><tr><td>Image Size</td><td>364×364</td><td>512×512</td></tr><tr><td>Patch Size</td><td>14</td><td>16</td></tr><tr><td colspan="3">Vision-Language Connector</td></tr><tr><td>Params</td><td>190M</td><td>428M</td></tr><tr><td>Downsample Factor</td><td>2</td><td>2</td></tr><tr><td>MLP Dim</td><td>14336</td><td>24676</td></tr><tr><td>Act.</td><td>SwiGLU</td><td>SwiGLU</td></tr><tr><td colspan="3">LLM</td></tr><tr><td>Params</td><td>8B</td><td>32.3B</td></tr><tr><td>Embed</td><td>256k</td><td>256k</td></tr><tr><td>Dim</td><td>4096</td><td>8192</td></tr><tr><td>MLP Dim</td><td>14336</td><td>24676</td></tr><tr><td>Act.</td><td>SwiGLU</td><td>SwiGLU</td></tr><tr><td>Heads</td><td>32</td><td>64</td></tr><tr><td>KV Heads</td><td>8</td><td>8</td></tr><tr><td>Layers</td><td>32</td><td>40</td></tr><tr><td>Theta</td><td>50k</td><td>4M</td></tr><tr><td colspan="3">Alignment</td></tr><tr><td>Warmup</td><td>200</td><td>200</td></tr><tr><td>Peak LR</td><td>1e-4</td><td>1e-3</td></tr><tr><td>Cosine Decay</td><td>10%</td><td>10%</td></tr><tr><td>Optimizer</td><td>AdamW</td><td>AdamW</td></tr><tr><td>Betas</td><td>0.9, 0.95</td><td>0.9, 0.95</td></tr><tr><td>Batch Size</td><td>128</td><td>128</td></tr><tr><td>Steps</td><td>9.7k</td><td>19k</td></tr><tr><td colspan="3">SFT</td></tr><tr><td>Warmup LLM</td><td>200</td><td>200</td></tr><tr><td>Peak LR</td><td>1e-4</td><td>5e-4</td></tr><tr><td>Cosine Decay</td><td>10%</td><td>10%</td></tr><tr><td>Betas</td><td>0.9, 0.95</td><td>0.9, 0.95</td></tr><tr><td>Batch Size</td><td>128</td><td>128</td></tr><tr><td>Steps</td><td>31k</td><td>31k</td></tr></table>

## C Additional Ablations

### C.1 Stronger Vision Encoder Improves VQA Performance

With the recent releases of better vision encoders, we ask how do these gains translate to downstream multimodal performance? We design an experiment by training a variant of Aya Vision-8B with the original SigLIP encoder instead of SigLIP-2 with the same resolution and patch size. Interestingly, we observe no visible impact on the multimodal win-rates; however, switching to SigLIP-2 provides substantial improvements in multimodal academic benchmarks like CVQA[Romero et al., 2024], TextVQA [Singh et al., 2019], DocVQA [Mathew et al., 2021], ChartQA [Masry et al., 2022], OKVQA [Marino et al., 2019] and RealWorldQA [xAI, 2024] – with an average improvement of 4% as shown in Figure 15.

![](images/db9bf853e25ccf4da744f8c14561e2f084a086e41fec5afdc56a601188ebad7e.webp)  
Figure 15: Improvement by switching to SigLIP-2. We report the average of VQA evaluations listed in § C.1.

## D Recaptioning Templates

<table><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong visual question answering capabilities.</td></tr><tr><td>User Prompt:Here is a question-answer pair for the given image:Question:{instruction}Reference Answer:{answer}Task Description:Analyze all provided image and fully understand the question, paying attention to every detail and context within the image.The reference answer is the correct answer to the question.Your task is to generate a more comprehensive, natural and human-preferred response to the question.Enhance the response by adding additional visual context, mentioning relevant information, or providing detailed explanations.If the question is multiple-choice, the response should mention the letter/number of the selected choice.Also, ensure that the final result in the response is consistent with the reference answer.But, do not explicitly mention there is a reference answer in the response.The response should stand independently as a complete and well-organized new answer to the question.</td></tr><tr><td>Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr></table>

## Captioning

<table><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong image captioning capabilities.User Prompt:Here is an image captioning instruction along with the original caption for the provided image. Instruction:{instruction}Original Caption:{answer}Task Description:Examine the image carefully, paying attention to every detail and context within the image. Your task is to rewrite the original caption to be more detailed, descriptive, comprehensive, and human-preferred.Ensure that the new caption accurately reflects the content and context of the image while following the given instruction.Since this is an image captioning task, do not include any information that is not directly visible in the image.Do not explicitly mention there is an original caption in the response.Ensure the response stands independently as a complete and well-organized new caption.Enclose the new caption within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr></table>

OCR, document understanding, text transcription

<table><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong text-rich image understanding capabilities.User Prompt:Here is a question-answer pair based on the provided document, screenshot or scanned image.Question:{instruction}Reference Answer:{answer}Task Description:Read the provided text-rich document, screenshot, or scanned image carefully to ensure a comprehensive understanding of its contents.The reference answer is the correct answer to the question.Your task is to generate a more detailed, natural, and human-preferred response to the question.Enhance the response by including detailed explanations, relevant information, or additional context from the document, screenshot or scanned image.Also, ensure that the final result in the response is consistent with the reference answer.But, do not explicitly mention there is a reference answer in the response.The response should stand independently as a complete and well-organized new answer to the question.Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr></table>

## Chart/figure understanding

<table><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong chart and figure understanding capabilities.User Prompt:Here is a question-answer pair based on the provided chart or figure.Question:{instruction}Reference Answer:{answer}Task Description:Carefully analyze the provided chart or figure to ensure a comprehensive understanding of its contents.The reference answer is the correct answer to the question.Your task is to generate a more detailed, natural, and human-preferred response to the question.Enhance the response by incorporating key details or visual cues from the figure/chart, or by providing thorough explanations.Also, ensure that the final result in the response is consistent with the reference answer.But, do not explicitly mention there is a reference answer in the response.The response should stand independently as a complete and well-organized new answer to the question.Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong table understanding capabilities.User Prompt:Here is a question-answer pair for the given image:Question:{instruction}Reference Answer:{answer}Task Description:Analyze all provided image and fully understand the question, paying attention to every detail and context within the image.The reference answer is the correct answer to the question.Your task is to generate a more comprehensive, natural and human-preferred response to the question.Enhance the response by adding additional visual context, mentioning relevant information, or providing detailed explanations.If the question is multiple-choice, the response should mention the letter/number of the selected choice.Also, ensure that the final result in the response is consistent with the reference answer.But, do not explicitly mention there is a reference answer in the response.The response should stand independently as a complete and well-organized new answer to the question.Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr><tr><td>Reasoning, logic, maths</td></tr><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong visual reasoning and mathematical capabilities.User Prompt:Here is a visual reasoning or mathematical question-answer pair based on the provided image.Question:{instruction}Reference Answer:{answer}Task Description:Analyze the provided image and think carefully. The question requires visual or mathematical reasoning skills.The reference answer is the correct answer to the question.Your task is to provide a more comprehensive response to the question.The response should break the solution into multiple steps, leading to the final result, with a detailed explanation for each step.Ensure that the response is logical, clear, human-preferred, and easy to follow.If the question is multiple-choice, the response should include the letter of the selected choice.Also, ensure that the final result in the response is consistent with the reference answer.But, do not explicitly mention there is a reference answer in the response.The response should stand independently as a complete and well-organized new answer to the question.Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr></table>

## Textbook/academic questions

<table><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong visual capabilities and extensive knowledge.User Prompt:Here is a question-answer pair based on the provided textbook or academic image.Question:{instruction}Reference Answer:{answer}Task Description:Examine the textbook or academic image, read the question and background context (if provided), and think carefully.The reference answer is the correct answer to the question.Your task is to generate a more comprehensive, natural, and human-preferred response to the question.Enhance the response by providing supporting evidence from the image, offering explanations, or adding relevant details based on your knowledge or the given context (if provided).If the question is multiple-choice, the response should include the letter of the selected choice.Also, ensure that the final result in the response is consistent with the reference answer.But, do not explicitly mention there is a reference answer in the response.The response should stand independently as a complete and well-organized new answer to the question.Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr><tr><td>System Prompt:You are an advanced multimodal AI chatbot with strong visual description capabilities.User Prompt:Here is a instruction-answer pair based on provided images.</td></tr><tr><td>Instruction:{instruction}</td></tr><tr><td>Reference Answer:{answer}</td></tr><tr><td>Task Description:Examine the two provided images carefully, paying close attention to their differences.Your task is to rewrite the reference answer to be more detailed, descriptive, comprehensive, and human-preferred.Ensure that the new response accurately reflects the difference between these two images while following the given instruction.Do not introduce any information that is not directly visible in these two images.Alos, do not explicitly mention there is a reference answer in the response.Ensure the response stands independently as a complete and well-organized new answer.</td></tr><tr><td>Enclose the new answer within &lt;answer&gt; &lt;/answer&gt; tags.</td></tr></table>

## E Recaptioned Examples

## General Visual Question Answering

![](images/5794395d101d3c2fc30b3334f16473a1f85cb6bb2b0fe4a7bf338d23f5ac4b19.webp)  
A-OKVQA [Schwenk et al., 2022]

## Prompt

What is the object behind the truck?

Choose the right answer and clarify with the format:

'Answer: answer Rationale: rationale.'

Options: Block wall, motorhome, trailer, ufo.

## Caption

Answer: trailer. Rationale: There is a large red object following the car.

## Recaption

Answer: trailer. Rationale: In the image, there is a large red object following the car, which clearly resembles a trailer attached to the car. The reflection in the side mirror provides a clear view of this trailer, showing its connection to the vehicle and its utility for transporting additional cargo or equipment.

## Captioning

![](images/322fe5c3a27d937ac21d102916252f68b9620d52237fcfeec86452ddc6550cb7.webp)  
Localized Narratives [Pont-Tuset et al., 2020]

## Prompt

Can you explain what this image depicts?

## Caption

In the center of the image there is a buildings. There are windows. There is a railing. Recaption

The image showcases a picturesque scene of historical architecture, featuring buildings with arched windows and ornate balconies. The central building has a distinctive red facade with wooden shutters, while the adjacent structures display a mix of white and stone exteriors. Each balcony is adorned with intricate railings, adding to the charm and elegance of the scene. The overall atmosphere is reminiscent of a European city, possibly Venice, with its distinctive architectural style and serene waterway reflections visible through the windows.

![](images/f4482b0f25908dbf81208607df4419e2772cd1a7f71c3b850add188961579ad2.webp)  
TextVQA [Singh et al., 2019]

## Prompt

What is written at the top?

## Caption

Hi-tech.

## Recaption

At the top of the image, the text "Hi-tech" is written, indicating the brand or type of the device or software associated with the keyboard pictured. This suggests that the keyboard is related to a specific brand of computers or software known as Hi-tech.

Chart/figure understanding  
![](images/5ec2d165505024fd3b8cedcb1b772e5fae7029bec8fd74793186379362e960a1.webp)  
ChartQA [Masry et al., 2022]

## Prompt

What was the only other service that had a higher share of exclusive titles than Netflix?

## Caption

Apple TV+.

## Recaption

The only other service that had a higher share of exclusive titles than Netflix is Apple TV+. According to the chart, Apple TV+ offers 100% exclusive content, both in movies and TV shows, which is significantly higher than Netflix's 72.34% exclusive TV shows and 48.64% exclusive movies. This indicates that Apple TV+ focuses heavily on original content, making it a strong competitor in terms of exclusivity in the streaming market.

<table><tr><td colspan="3">Donations received</td></tr><tr><td>Cause</td><td>March</td><td>April</td></tr><tr><td>Medical research</td><td>$9</td><td>$5</td></tr><tr><td>Parks</td><td>$7</td><td>$15</td></tr><tr><td>Animals</td><td>$2</td><td>$5</td></tr><tr><td>Hunger</td><td>$4</td><td>$8</td></tr></table>

## Table understanding

## Caption

Find the Parks row. Find the numbers in this row for April and March. April: \$15.00 March: \$7.00 Now subtract: \$15.00 - \$7.00 = \$8.00 \$8 more was raised for parks in April than in March.

## Recaption

To determine how much more money was raised for parks in April than in March, we need to look at the amounts donated to parks in each month. From the table, we can see that in April, \$15 was donated to parks, and in March, \$7 was donated to parks. To find the difference, we subtract the amount donated in March from the amount donated in April: April donation: \$15 March donation: \$7 Difference: \$15 - \$7 = \$8 Therefore, \$8 more was raised for parks in April than in March.

## Reasoning, logic, maths

![](images/aefa3998b57718558e983bf878471b3d71b3f8d3fb6d3227e0fa1f13a99e6d1c.webp)  
Inter GPS [Lu et al., 2021]

## Prompt

Question: Find x.

Choices: A. 8 B. 11.3 C. 13.9 D. 16

## Caption

Answer: C

Recaption

To find the length of x in the given right-angled triangle, we can use trigonometric ratios. Since the triangle has a 60-degree angle, we can apply the properties of a 30-60-90 triangle, where the sides are in the ratio $1:\sqrt{3}:2$.

1. Identify the sides of the triangle: The side opposite the 60-degree angle is the hypotenuse (y). The side adjacent to the 60-degree angle is x. The side opposite the right angle is 8 units.

2. Use the appropriate trigonometric ratio: - In a 30-60-90 triangle, the side adjacent to the 60-degree angle (x) is $\sqrt{3}$ times the length of the side opposite the 30-degree angle (which is half the hypotenuse).

3. Calculate the length of x: Since the side opposite the 30-degree angle is 8 units, the hypotenuse (y) is twice that, which is 16 units. The length of x is $\sqrt{3}$ times the length of the side opposite the 30-degree angle. Therefore, (x = 8 times $\sqrt{3}$ ).

4. Simplify the expression: $(x = 8 \text{ times } \sqrt{3} \text{ approx } 8 \text{ times } 1.732 = 13.856)$. Rounding to the nearest tenth, the length of x is approximately 13.9 units.

Therefore, the correct answer is C. 13.9.

## Textbook/academic questions

![](images/e29d844f0f4b3900114e15da1a94c19a9dfde61af41f77e00e61b616ce4b9410.webp)  
AI2D [Kembhavi et al., 2016]

## Prompt

Question: What is the earth orbiting?
Choices:

A. sun B. sky C. star D. moon

## Caption

Answer: A

Recaption

Answer: A. The Earth is orbiting the Sun. This can be observed in the image, which shows the Earth at different positions around the Sun during the year, illustrating the seasons: Vernal Equinox, Summer Solstice, Autumnal Equinox, and Winter Solstice. These positions are a result of the Earth's orbit around the Sun, which takes about 365.25 days to complete one full orbit. The image clearly depicts the Sun at the center, with the Earth moving around it, further supporting the idea that the Earth orbits the Sun.

![](images/7fbea84bed2683cf3c9a82195992784afcae60a74a3096eaf3f4112c9762f86e.webp)

![](images/b6fce897a6a717a37514393c527bba6d8a8447c4ac4533fee0d8d9a65bd5768c.webp)  
MIMIC-IT [Li et al., 2023a]

## Prompt

The first image is the image on the left, the second image is the image on the right. Given the left and right images, does the statement "There are at least two people riding on one of the dog sleds." hold true?

Caption

No.

## Recaption

No, the statement does not hold true. In the image, there is only one person visible riding on the dog sleds, and there is no indication of a second person being present on the sleds. The image only shows a musher and their team of dogs, with no other individuals accompanying them on the sled. Therefore, it can be concluded that there are not at least two people riding on one of the dog sleds.

## F Filtering Template and Filtered Samples

<table><tr><td>Filtering Template</td></tr><tr><td>Question:{question}Ground Truth Answer:{answer}Generated Response:{response}Instruction:Given the question, compare the generated response with the ground truth answer.Your task is to evaluate the correctness of the generated response.The generated response is correct if the final result or key information in the response matches or is consistent with the ground truth answer.The response does not need to be an exact match, but it should include or align with the ground truth.Provide your response with a &#x27;YES&#x27; if the generated response is correct, or &#x27;NO&#x27; if it is not.Start your evaluation with a brief explanation, followed by your final decision.Your output must strictly follow this format:Explanation:Final Decision:</td></tr></table>

![](images/table-393ff326d44e8d0ab55c800f1cb40471a08a7e9c77203e83b5ea3e5e0b88c5a1.webp)

## Sample 2

![](images/1303894cfa30e2f1b111c0331a0840069378a1ed40de237461145f85ec2da978.webp)  
TallyQA [Acharya et al., 2019]

## Prompt

How many people can you see?

## Caption (Ground Truth)

5.

## Recaption

In the image, I can see six people. There are four individuals standing on the right side, one person in the center, and another person on the left side who appears to be in motion, likely throwing a frisbee. The person in the center is standing next to a dog, and there are also two more dogs on the right side of the image, near the seated person.

## G Translation Rephrasing Template and Translation Enhancements

```txt
Translation Rephrasing Template
Original Text:
{raw_text}
Translation:
{translation}
Instruction:
Given the original text and its translation, improve the quality of the translation by rephrasing it.
Ensure the rephrased translation closely aligns with the original text in meaning, structure, tone, and style.
Make the rephrased translation sound natural and fluent in the target language (language) while preserving all essential details, correcting any grammatical errors, and retaining all stylistic elements (e.g., enumeration, parentheses, punctuation, capitalization, spacing, line breaks, etc.) from the original.
The output must strictly enclose the rephrased translation within <translation> </translation> tags.
```

## Hindi

![](images/8325656c6e243398d3736d25d606c3f15981c8576226cedb5d3d1cdce00eae2e.webp)  
VQAv2 [Goyal et al., 2017]

## Prompt

Has the kitchen been recently renovated?
NLLB Translated Prompt
क्या रसोईघर का हाल ही में नवीनीकरण किया गया है?
Rephrased Prompt
क्या हाल ही में रसोई का नवीनीकरण किया गया है?

## Recaption

No, the kitchen has not been recently renovated. The presence of an older model refrigerator, the worn countertop with visible stains, and the outdated wallpaper suggest that the kitchen is quite aged and has not undergone recent updates or renovations.

NLLB Translated Recaption

नहीं, रसोई का हाल ही में नवीनीकरण नहीं किया गया है। पुराने माँडल के रेफ्रिजरेटर की उपस्थिति, दिखने वाले दागों के साथ पहना हुआ काउंटरटॉप, और पुराने वॉलपेपर से पता चलता है कि रसोई काफी पुरानी है और हाल ही में अपडेट या नवीनीकरण नहीं किया गया है

## Rephrased Recaption

नही, रसोई का हाल ही में नवीनीकरण नहीं किया गया है। उपकरण पुराने हैं, और समग्र सजावट और सतहों पहनने और उम्र के संकेत दिखाते हैं, यह दर्शिता है कि यह एक समय में किसी भी महत्वपूर्ण अद्यतन या सुधार नहीं किया गया है।

Rephrased Prompt

## Turkish

![](images/a2951eab98527fdcd56c5cf737f8e06e5d61cb52973cf8b7c6662645b45a485a.webp)  
GQA [Hudson & Manning, 2019]

## Prompt

What kind of furniture is behind the chair? NLLB Translated Prompt

Sandalyenin arkasında ne tür bir mobilya var?

Sandalyenin arkasında hangi mobilyalar bulunuyor?

## Recaption

Behind the chair, there is a wooden bookshelf. This bookshelf appears to be filled with various books and possibly other items, indicating it might be a central piece for storage and organization in this room. The shelf is positioned against the wall, adding to the cozy and functional layout of the space.

NLLB Translated Recaption

Sandalyenin arkasında, ahşap bir kitaplık var. Bu kitaplık çeşitli kitaplarla ve muhtemelen diğer eşyalarla dolu görünüyor, bu odada depolama ve düzenleme için merkezi bir parça olabileceğiğini gösteriyor. Raf duvara dayanarak yerleştirilmiştir, mekanın rahat ve işlevsel düzenine katkıda bulunur.

## Rephrased Recaption

Sandalyenin arkasında, ahşap bir kitaplık bulunuyor. Kitaplık, farklı kitaplar ve muhtemelen diğer eşyalarla dolu görünüyor, bu da odadaki depolama ve düzenleme için önemli bir parça olabileceği gösteriyor. Kitaplık, duvara yaslanmış şekilde konumlandırılmış ve odanın rahat ve kullanışlı düzenine katkıda bulunuyor.

## Chinese

![](images/cdb06893517b224f2013faef12610578462df51f9c3691134edfe79bd3f09fa3.webp)  
COCOQA [Ren et al., 2015]

## Prompt

What stands in an open field looking upwards?

NLLB Translated Prompt

在野外,有一只长<unk>鹿高高的站着,抬头看.

长<unk>鹿的长<unk>子和独特的毛皮图案

Rephrased Prompt

什么东西在空旷的田野中仰望天空？

## Recaption

In the open field, there is a giraffe standing tall and looking upwards. The giraffe's long neck and distinctive coat pattern of dark patches separated by lighter lines are clearly visible. NLLB Translated Recaption

在野外,有一只长<unk>鹿高高的站着,抬头看. 长<unk>鹿的长<unk>子和独特的毛皮图案 Rephrased Recaption

在空旷的田野中,有一只长颈鹿昂首挺立,望向天空. 长颈鹿的长脖子和独特的毛皮图案清晰可见由深色斑块和浅色线条间隔组成

## H Translation Quality Score

<table><tr><td>Language</td><td>NLLB</td><td>after</td><td>Rephrasing</td></tr><tr><td>fra_Latn</td><td>0.7786</td><td></td><td>0.8285</td></tr><tr><td>por_Latn</td><td>0.7610</td><td></td><td>0.8374</td></tr><tr><td>tur_Latn</td><td>0.7688</td><td></td><td>0.8321</td></tr><tr><td>nld_Latn</td><td>0.7922</td><td></td><td>0.8394</td></tr><tr><td>pes_Arab</td><td>0.7528</td><td></td><td>0.8247</td></tr><tr><td>rus_Cyrl</td><td>0.7685</td><td></td><td>0.8293</td></tr><tr><td>ron_Latn</td><td>0.8145</td><td></td><td>0.8787</td></tr><tr><td>zho_Hant</td><td>0.4436</td><td></td><td>0.7997</td></tr><tr><td>ita_Latn</td><td>0.7979</td><td></td><td>0.8447</td></tr><tr><td>deu_Latn</td><td>0.7876</td><td></td><td>0.8275</td></tr><tr><td>jpn_Jpan</td><td>0.7271</td><td></td><td>0.8596</td></tr><tr><td>ukr_Cyrl</td><td>0.7492</td><td></td><td>0.8428</td></tr><tr><td>vie_Latn</td><td>0.7580</td><td></td><td>0.8372</td></tr><tr><td>arb_Arab</td><td>0.7411</td><td></td><td>0.8213</td></tr><tr><td>zho_Hans</td><td>0.6612</td><td></td><td>0.8216</td></tr><tr><td>heb_Hebr</td><td>0.7107</td><td></td><td>0.8160</td></tr><tr><td>pol_Latn</td><td>0.7304</td><td></td><td>0.8151</td></tr><tr><td>spa_Latn</td><td>0.7595</td><td></td><td>0.8228</td></tr><tr><td>ell_Grek</td><td>0.7783</td><td></td><td>0.8363</td></tr><tr><td>ind_Latn</td><td>0.7841</td><td></td><td>0.8412</td></tr><tr><td>ces_Latn</td><td>0.7825</td><td></td><td>0.8523</td></tr><tr><td>kor_Hang</td><td>0.7982</td><td></td><td>0.8537</td></tr><tr><td>hin_Deva</td><td>0.7001</td><td></td><td>0.7124</td></tr></table>

Table 7: reference-free machine translation score by language

## I Image Translation and Re-rendering effort

For multilingual multimodal vision-language models, we recognize that the challenge extends beyond simply translating the accompanying text; a greater challenge lies in addressing the multilingual nature of images, particularly those text-enriched ones. Most existing datasets in this domain are predominantly in English, and multilingual considerations have largely been overlooked. In this work, we not only translate the textual components of our collected image-text pairs, but also devote some effort to identifying source datasets – synthetic ones – that are suitable for translation and re-rendering. In other words, we translate the original image source files into multiple target languages and subsequently re-render the images with the translated text. Our translation workflow is consistent with the approach described in Section 2.4. By pairing these re-rendered multilingual images with their corresponding translated texts, we create some truly multilingual multimodal datasets, where both the visual and textual components are in other languages. This greatly supports cross-lingual multimodal understanding. Specifically, the datasets we processed include Multihiertt [Zhao et al., 2022], FinQA [Chen et al., 2021], DVQA [Kafle et al., 2018], FigureQA [Kahou et al., 2017], and RenderedText [Wendler, 2023]. Here we are showing some examples of our re-rendered images:

Most preferred objects of different categories  
![](images/d9334cc523ec5074c8c9583ab7058716a8693ae209682622d6c365cdcfdf5c18.webp)  
(a) eng\_Latn

異なるカテゴリーの最も好ましいオブジェクト  
![](images/9b28021fa4f7fba69e61303ce46207f9f2536e44773808f14c46b5c9dfae4bbc.webp)  
(b) jpn\_Jpan  
Figure 16: DVQA [Kafle et al., 2018]

![](images/8a28d31cc63ba856e96f7597baa62f0184390f5b207145b7e85f513b1aa1e781.webp)  
(a) eng\_Latn

![](images/8929c391ff762775e29612a07021ebfddcadd23cbc45035bd2ab733d2b524df9.webp)  
(b) arb\_Arab

Figure 17: FigureQA[Kahou et al., 2017]

<table><tr><td>(in billions except ratios)</td><td>reported</td><td>pro forma</td></tr><tr><td>assets</td><td>$ 1562.1</td><td>$ 1623.9</td></tr><tr><td>liabilities</td><td>1438.9</td><td>1500.9</td></tr><tr><td>net income</td><td>15.4</td><td>15.2</td></tr><tr><td>tier 1 capital ratio</td><td>8.4% (8.4 %)</td><td>8.4% (8.4 %)</td></tr><tr><td>tier 1 leverage ratio</td><td>6.0</td><td>5.8</td></tr></table>

(a) eng\_Latn

<table><tr><td>(en milliards, sauf pour les ratios)</td><td>signaël</td><td>de façon pro forma</td></tr><tr><td>avoir des actifs</td><td>$ 1562.1</td><td>$ 1623.9</td></tr><tr><td>engagements</td><td>1438.9</td><td>1500.9</td></tr><tr><td>Revenu net</td><td>15.4</td><td>15.2</td></tr><tr><td>ratio de catégorie 1 des fonds propres</td><td>8.4% ( 8.4 % )</td><td>8.4% ( 8.4 % )</td></tr><tr><td>Ratio de levier de catégorie 1</td><td>6.0</td><td>5.8</td></tr></table>

(b) fra\_Latn  
Figure 18: FinQA[Chen et al., 2021]

<table><tr><td colspan="6">Payments Due by Period</td></tr><tr><td>Contractual Obligations</td><td>Total</td><td>Less Than1 Year</td><td>1-3Years</td><td>4-5Years</td><td>After 5Years</td></tr><tr><td>Debt</td><td>$825.0</td><td>$—</td><td>$825.0</td><td>$—</td><td>$—</td></tr><tr><td>Operating leases</td><td>72.6</td><td>22.3</td><td>24.9</td><td>8.8</td><td>16.6</td></tr><tr><td>Interest on debt</td><td>30.8</td><td>16.4</td><td>14.4</td><td>—</td><td>—</td></tr><tr><td>Pension obligations (a)</td><td>6.1</td><td>6.1</td><td>—</td><td>—</td><td>—</td></tr><tr><td>Capital commitment obligations (b)</td><td>0.6</td><td>0.3</td><td>0.3</td><td>—</td><td>—</td></tr><tr><td>Purchase and other commitments</td><td>16.4</td><td>13.7</td><td>2.7</td><td>—</td><td>—</td></tr><tr><td>Total contractual cash obligations (c), (d)</td><td>$951.5</td><td>$58.8</td><td>$867.3</td><td>$8.8</td><td>$16.6</td></tr></table>

(a) eng\_Latn

<table><tr><td colspan="6">按再期到期的付款</td></tr><tr><td>合同责任</td><td>总计</td><td>少于1年</td><td>一至三年</td><td>4-5年</td><td>五年后</td></tr><tr><td>负债</td><td>$825.0</td><td>$—</td><td>$825.0</td><td>$—</td><td>$—</td></tr><tr><td>运营租赁</td><td>72.6</td><td>22.3</td><td>24.9</td><td>8.8</td><td>16.6</td></tr><tr><td>信息</td><td>30.8</td><td>16.4</td><td>14.4</td><td>—</td><td>—</td></tr><tr><td>年金负债 (a)</td><td>6.1</td><td>6.1</td><td>—</td><td>—</td><td>—</td></tr><tr><td>资本递付义务 (b)</td><td>0.6</td><td>0.3</td><td>0.3</td><td>—</td><td>—</td></tr><tr><td>购买与其它港籍义务</td><td>16.4</td><td>13.7</td><td>2.7</td><td>—</td><td>—</td></tr><tr><td>合同现金负债总额 (c)、 (d)</td><td>$951.5</td><td>$58.8</td><td>$967.3</td><td>$8.8</td><td>$16.6</td></tr></table>

(b) zho\_Hans  
Figure 19: Multihiertt [Zhao et al., 2022]

## J Judge Prompt

<table><tr><td>VLM-as-a-Judge Prompt</td></tr><tr><td>System Prompt:Please act as an impartial judge and evaluate the quality of the responses (Response (A) and Response (B)) based on the provided instruction.</td></tr><tr><td>User Prompt:Which of the following responses better addresses the given instruction in {language}?Evaluation Guidelines:The response should be primarily in {language}.The evaluation should prioritize accuracy and correctness.If both responses are incorrect or contain inaccurate information, treat them as a &#x27;Tie&#x27;.After assessing accuracy and correctness, consider other factors like helpfulness, relevance, depth, creativity, and level of detail.Do not let the length or order of the responses influence your judgment.Ensure your evaluation is objective and free from position bias.Begin your evaluation by comparing the two responses and providing a brief explanation of your decision.After your comparison, select one of the following choices as your final decision:1) Response (A) is significantly better: [[A≫B]]2) Response (A) is slightly better: [[A&gt;B]]3) Tie, Response (A) and Response (B) are relatively the same: [[A=B]]4) Response (B) is slightly better: [[B&gt;A]]5) Response (B) is significantly better: [[B≫A]]Instruction: {prompt}Response (A): {completion_a}Response (B): {completion_b}Your response must strictly follow this format:Explanation:Final Decision: &lt;[[B&gt;A]], [[B≫A]], [[A≫B]], [[A&gt;B]], [[A=B]]&gt;</td></tr></table>

## LLM-as-a-Judge Prompt

## System Prompt:

You are a helpful assistant whose goal is to select the preferred (least wrong) response for a given instruction in {language}.

## User Prompt:

Which of the following responses is the best one for the given instruction in {language}?

A good response should follow these rules:

1) It should be in {language},

2) It should complete the request in the instruction,

3) It should be factually correct and semantically comprehensible,

4) It should be grammatically correct and fluent.

Instruction: {prompt}

Response (A): {completion\_a}

Response (B): {completion\_b}

FIRST provide a concise comparison of the two responses. If one Response is better, explain which you prefer and why. If both responses are identical or equally good or bad, explain why.

SECOND state exactly one of 'Response (A)' or 'Response (B)' or 'TIE' to indicate your choice of preferred response.

Your response must strictly follow this format:

Comparison: <concise comparison and explanation in English> Preferred: <'Response (A)'

## K Breakdown by Language

<table><tr><td rowspan="3">Language</td><td colspan="18">Aya-Vision-8B</td></tr><tr><td colspan="3">Gemini-Flash-1.5-8B</td><td colspan="3">Llama-3.2-11B-Vision</td><td colspan="3">Qwen-2.5-VL-7B</td><td colspan="3">Molmo-7B-D</td><td colspan="3">Pixtral-12B</td><td colspan="3">Pangea-7B</td></tr><tr><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td></tr><tr><td>eng_Latn</td><td>25.8</td><td>74.0</td><td>0.2</td><td>44.4</td><td>54.2</td><td>1.4</td><td>38.8</td><td>60.4</td><td>0.8</td><td>86.0</td><td>13.0</td><td>1.0</td><td>30.6</td><td>69.0</td><td>0.4</td><td>71.6</td><td>27.2</td><td>1.2</td></tr><tr><td>fra_Latn</td><td>21.9</td><td>77.9</td><td>0.2</td><td>46.6</td><td>53.2</td><td>0.2</td><td>42.2</td><td>57.2</td><td>0.6</td><td>87.3</td><td>11.7</td><td>1.0</td><td>29.5</td><td>70.3</td><td>0.2</td><td>66.9</td><td>32.1</td><td>1.0</td></tr><tr><td>arb_Arab</td><td>35.6</td><td>64.4</td><td>0.0</td><td>77.2</td><td>22.6</td><td>0.2</td><td>74.6</td><td>25.4</td><td>0.0</td><td>98.8</td><td>1.2</td><td>0.0</td><td>57.5</td><td>42.5</td><td>0.0</td><td>79.6</td><td>20.2</td><td>0.2</td></tr><tr><td>tur_Latn</td><td>28.6</td><td>71.2</td><td>0.2</td><td>67.2</td><td>32.4</td><td>0.4</td><td>69.4</td><td>30.0</td><td>0.6</td><td>99.0</td><td>1.0</td><td>0.0</td><td>47.4</td><td>52.0</td><td>0.6</td><td>82.2</td><td>17.2</td><td>0.6</td></tr><tr><td>jpn_Jpan</td><td>29.0</td><td>70.6</td><td>0.4</td><td>66.6</td><td>33.2</td><td>0.2</td><td>61.8</td><td>37.8</td><td>0.4</td><td>97.4</td><td>2.6</td><td>0.0</td><td>35.2</td><td>63.8</td><td>1.0</td><td>80.6</td><td>19.0</td><td>0.4</td></tr><tr><td>zho_Hans</td><td>27.2</td><td>72.6</td><td>0.2</td><td>55.6</td><td>43.8</td><td>0.6</td><td>45.8</td><td>54.0</td><td>0.2</td><td>91.6</td><td>7.8</td><td>0.6</td><td>33.6</td><td>65.8</td><td>0.6</td><td>74.4</td><td>25.4</td><td>0.2</td></tr><tr><td>hin_Deva</td><td>32.2</td><td>67.5</td><td>0.2</td><td>70.6</td><td>29.0</td><td>0.5</td><td>87.4</td><td>12.2</td><td>0.5</td><td>98.8</td><td>1.2</td><td>0.0</td><td>50.7</td><td>48.8</td><td>0.5</td><td>80.6</td><td>18.9</td><td>0.5</td></tr><tr><td>vie_Latn</td><td>35.6</td><td>64.4</td><td>0.0</td><td>62.2</td><td>37.6</td><td>0.2</td><td>63.4</td><td>36.0</td><td>0.6</td><td>96.6</td><td>3.2</td><td>0.2</td><td>44.7</td><td>55.3</td><td>0.0</td><td>77.3</td><td>22.7</td><td>0.0</td></tr><tr><td>kor_Hang</td><td>25.2</td><td>74.8</td><td>0.0</td><td>68.8</td><td>31.0</td><td>0.2</td><td>65.6</td><td>33.0</td><td>1.4</td><td>97.2</td><td>2.8</td><td>0.0</td><td>38.0</td><td>61.2</td><td>0.8</td><td>77.6</td><td>21.8</td><td>0.6</td></tr><tr><td>deu_Latn</td><td>25.9</td><td>74.0</td><td>0.2</td><td>56.3</td><td>43.5</td><td>0.2</td><td>53.5</td><td>45.5</td><td>1.0</td><td>97.0</td><td>2.6</td><td>0.4</td><td>36.3</td><td>63.3</td><td>0.4</td><td>77.3</td><td>22.0</td><td>0.6</td></tr><tr><td>ind_Latn</td><td>32.7</td><td>67.1</td><td>0.2</td><td>64.9</td><td>35.1</td><td>0.0</td><td>57.2</td><td>42.6</td><td>0.2</td><td>97.2</td><td>2.8</td><td>0.0</td><td>41.4</td><td>58.6</td><td>0.0</td><td>77.5</td><td>22.1</td><td>0.4</td></tr><tr><td>ita_Latn</td><td>28.6</td><td>71.4</td><td>0.0</td><td>59.8</td><td>39.8</td><td>0.4</td><td>52.0</td><td>47.2</td><td>0.8</td><td>93.8</td><td>6.2</td><td>0.0</td><td>34.6</td><td>65.2</td><td>0.2</td><td>78.4</td><td>21.4</td><td>0.2</td></tr><tr><td>pol_Latn</td><td>30.9</td><td>68.7</td><td>0.4</td><td>63.1</td><td>36.5</td><td>0.4</td><td>59.7</td><td>39.9</td><td>0.4</td><td>96.6</td><td>3.2</td><td>0.2</td><td>47.5</td><td>51.9</td><td>0.6</td><td>83.2</td><td>16.2</td><td>0.6</td></tr><tr><td>por_Latn</td><td>29.8</td><td>70.2</td><td>0.0</td><td>54.4</td><td>45.2</td><td>0.4</td><td>54.0</td><td>45.4</td><td>0.6</td><td>94.0</td><td>5.6</td><td>0.4</td><td>37.6</td><td>62.2</td><td>0.2</td><td>75.8</td><td>23.0</td><td>1.2</td></tr><tr><td>rus_Cyrl</td><td>31.0</td><td>68.8</td><td>0.2</td><td>57.4</td><td>42.6</td><td>0.0</td><td>52.5</td><td>47.3</td><td>0.2</td><td>94.2</td><td>5.6</td><td>0.2</td><td>40.4</td><td>59.2</td><td>0.4</td><td>74.2</td><td>24.8</td><td>1.0</td></tr><tr><td>spa_Latn</td><td>28.7</td><td>71.3</td><td>0.0</td><td>55.3</td><td>44.3</td><td>0.4</td><td>54.6</td><td>44.6</td><td>0.8</td><td>94.0</td><td>5.8</td><td>0.2</td><td>31.9</td><td>67.7</td><td>0.4</td><td>78.1</td><td>21.5</td><td>0.4</td></tr><tr><td>ukr_Cyrl</td><td>31.5</td><td>68.5</td><td>0.0</td><td>67.9</td><td>31.5</td><td>0.6</td><td>62.8</td><td>37.0</td><td>0.2</td><td>99.0</td><td>1.0</td><td>0.0</td><td>56.4</td><td>43.2</td><td>0.4</td><td>85.7</td><td>14.3</td><td>0.0</td></tr><tr><td>ces_Latn</td><td>32.8</td><td>67.0</td><td>0.2</td><td>66.6</td><td>33.0</td><td>0.4</td><td>62.8</td><td>36.8</td><td>0.4</td><td>98.0</td><td>2.0</td><td>0.0</td><td>55.6</td><td>44.0</td><td>0.4</td><td>86.6</td><td>13.0</td><td>0.4</td></tr><tr><td>nld_Latn</td><td>29.8</td><td>70.0</td><td>0.2</td><td>58.1</td><td>41.2</td><td>0.6</td><td>51.7</td><td>48.3</td><td>0.0</td><td>96.0</td><td>4.0</td><td>0.0</td><td>37.8</td><td>62.2</td><td>0.0</td><td>83.3</td><td>16.3</td><td>0.4</td></tr><tr><td>ell_Grek</td><td>37.4</td><td>62.4</td><td>0.2</td><td>73.6</td><td>25.8</td><td>0.6</td><td>85.8</td><td>14.0</td><td>0.2</td><td>99.4</td><td>0.4</td><td>0.2</td><td>57.8</td><td>41.8</td><td>0.4</td><td>95.0</td><td>4.6</td><td>0.4</td></tr><tr><td>heb_Hebr</td><td>34.7</td><td>65.3</td><td>0.0</td><td>86.6</td><td>13.4</td><td>0.0</td><td>86.2</td><td>13.8</td><td>0.0</td><td>99.0</td><td>1.0</td><td>0.0</td><td>65.1</td><td>34.7</td><td>0.2</td><td>82.2</td><td>17.2</td><td>0.6</td></tr><tr><td>pes_Arab</td><td>35.1</td><td>64.9</td><td>0.0</td><td>71.3</td><td>28.7</td><td>0.0</td><td>71.5</td><td>28.1</td><td>0.4</td><td>98.8</td><td>0.8</td><td>0.4</td><td>54.4</td><td>45.6</td><td>0.0</td><td>93.6</td><td>6.2</td><td>0.2</td></tr><tr><td>ron_Latn</td><td>32.0</td><td>68.0</td><td>0.0</td><td>63.2</td><td>36.6</td><td>0.2</td><td>63.2</td><td>36.4</td><td>0.4</td><td>97.0</td><td>2.6</td><td>0.4</td><td>47.0</td><td>52.8</td><td>0.2</td><td>78.4</td><td>21.0</td><td>0.6</td></tr><tr><td>avg</td><td>30.5</td><td>69.3</td><td>0.1</td><td>63.4</td><td>36.3</td><td>0.4</td><td>61.6</td><td>37.9</td><td>0.5</td><td>95.9</td><td>3.8</td><td>0.2</td><td>44.0</td><td>55.7</td><td>0.3</td><td>80.0</td><td>19.5</td><td>0.5</td></tr><tr><td>eng_Latn</td><td>27.6</td><td>56.7</td><td>15.7</td><td>50.8</td><td>30.6</td><td>18.7</td><td>31.3</td><td>48.5</td><td>20.1</td><td>48.3</td><td>33.0</td><td>18.6</td><td>33.6</td><td>56.7</td><td>9.7</td><td>56.0</td><td>26.9</td><td>17.2</td></tr><tr><td>fra_Latn</td><td>61.2</td><td>31.3</td><td>7.5</td><td>69.4</td><td>19.4</td><td>11.2</td><td>49.2</td><td>40.3</td><td>10.4</td><td>67.8</td><td>23.7</td><td>8.5</td><td>38.1</td><td>51.5</td><td>10.4</td><td>70.9</td><td>17.9</td><td>11.2</td></tr><tr><td>arb_Arab</td><td>70.9</td><td>19.4</td><td>9.7</td><td>79.8</td><td>9.0</td><td>11.2</td><td>61.9</td><td>30.6</td><td>7.5</td><td>83.9</td><td>7.6</td><td>8.5</td><td>58.2</td><td>36.6</td><td>5.2</td><td>66.4</td><td>20.9</td><td>12.7</td></tr><tr><td>tur_Latn</td><td>53.4</td><td>38.4</td><td>8.3</td><td>75.9</td><td>18.1</td><td>6.0</td><td>56.4</td><td>38.4</td><td>5.3</td><td>85.5</td><td>4.3</td><td>10.3</td><td>52.6</td><td>42.1</td><td>5.3</td><td>69.9</td><td>16.5</td><td>13.5</td></tr><tr><td>jpn_Jpan</td><td>47.0</td><td>44.0</td><td>9.0</td><td>67.2</td><td>21.6</td><td>11.2</td><td>45.5</td><td>49.2</td><td>5.2</td><td>72.9</td><td>13.6</td><td>13.6</td><td>42.5</td><td>47.0</td><td>10.4</td><td>65.7</td><td>18.7</td><td>15.7</td></tr><tr><td>zho_Hans</td><td>52.2</td><td>35.1</td><td>12.7</td><td>66.4</td><td>19.4</td><td>14.2</td><td>35.8</td><td>55.2</td><td>9.0</td><td>79.7</td><td>10.2</td><td>10.2</td><td>40.3</td><td>44.8</td><td>14.9</td><td>59.7</td><td>23.1</td><td>17.2</td></tr><tr><td>hin_Deva</td><td>58.2</td><td>35.1</td><td>6.7</td><td>79.8</td><td>14.2</td><td>6.0</td><td>69.4</td><td>21.6</td><td>9.0</td><td>85.6</td><td>6.8</td><td>7.6</td><td>45.5</td><td>50.0</td><td>4.5</td><td>68.7</td><td>21.6</td><td>9.7</td></tr><tr><td>vie_Latn</td><td>56.0</td><td>36.6</td><td>7.5</td><td>65.7</td><td>23.9</td><td>10.4</td><td>58.2</td><td>35.1</td><td>6.7</td><td>79.7</td><td>13.6</td><td>6.8</td><td>48.5</td><td>46.3</td><td>5.2</td><td>72.4</td><td>20.9</td><td>6.7</td></tr><tr><td>kor_Hang</td><td>56.0</td><td>32.8</td><td>11.2</td><td>73.9</td><td>18.7</td><td>7.5</td><td>54.5</td><td>32.1</td><td>13.4</td><td>79.7</td><td>8.5</td><td>11.9</td><td>42.5</td><td>47.0</td><td>10.4</td><td>76.1</td><td>14.2</td><td>9.7</td></tr><tr><td>deu_Latn</td><td>48.1</td><td>42.1</td><td>9.8</td><td>66.2</td><td>24.1</td><td>9.8</td><td>42.9</td><td>47.4</td><td>9.8</td><td>77.8</td><td>12.0</td><td>10.3</td><td>33.8</td><td>58.6</td><td>7.5</td><td>69.2</td><td>21.1</td><td>9.8</td></tr><tr><td>spa_Latn</td><td>53.7</td><td>37.3</td><td>9.0</td><td>70.2</td><td>19.4</td><td>10.4</td><td>37.3</td><td>50.0</td><td>12.7</td><td>65.2</td><td>20.3</td><td>14.4</td><td>37.3</td><td>50.0</td><td>12.7</td><td>64.9</td><td>23.9</td><td>11.2</td></tr><tr><td>ind_Latn</td><td>58.2</td><td>31.3</td><td>10.4</td><td>74.6</td><td>18.7</td><td>6.7</td><td>59.7</td><td>35.1</td><td>5.2</td><td>78.8</td><td>16.1</td><td>5.1</td><td>59.7</td><td>35.1</td><td>5.2</td><td>65.7</td><td>25.4</td><td>9.0</td></tr><tr><td>ita_Latn</td><td>61.2</td><td>29.9</td><td>9.0</td><td>71.6</td><td>18.7</td><td>9.7</td><td>47.0</td><td>39.5</td><td>13.4</td><td>72.9</td><td>15.2</td><td>11.9</td><td>47.0</td><td>39.5</td><td>13.4</td><td>66.4</td><td>23.1</td><td>10.4</td></tr><tr><td>pol_Latn</td><td>58.2</td><td>36.6</td><td>5.2</td><td>74.6</td><td>20.1</td><td>5.2</td><td>47.8</td><td>44.8</td><td>7.5</td><td>87.3</td><td>4.2</td><td>8.5</td><td>47.8</td><td>44.8</td><td>7.5</td><td>72.4</td><td>16.4</td><td>11.2</td></tr><tr><td>por_Latn</td><td>55.2</td><td>33.6</td><td>11.2</td><td>70.9</td><td>22.4</td><td>6.7</td><td>49.2</td><td>38.1</td><td>12.7</td><td>66.1</td><td>21.2</td><td>12.7</td><td>49.2</td><td>38.1</td><td>12.7</td><td>73.1</td><td>15.7</td><td>11.2</td></tr><tr><td>rus_Cyrl</td><td>50.0</td><td>43.3</td><td>6.7</td><td>63.4</td><td>25.4</td><td>11.2</td><td>41.8</td><td>50.0</td><td>8.2</td><td>70.3</td><td>16.9</td><td>12.7</td><td>41.8</td><td>50.0</td><td>8.2</td><td>67.9</td><td>18.7</td><td>13.4</td></tr><tr><td>ukr_Cyrl</td><td>57.5</td><td>32.1</td><td>10.4</td><td>73.9</td><td>17.9</td><td>8.2</td><td>55.2</td><td>35.8</td><td>9.0</td><td>83.9</td><td>8.5</td><td>7.6</td><td>55.2</td><td>35.8</td><td>9.0</td><td>74.6</td><td>16.4</td><td>9.0</td></tr><tr><td>ces_Latn</td><td>51.5</td><td>41.0</td><td>7.5</td><td>78.4</td><td>17.2</td><td>4.5</td><td>51.5</td><td>41.0</td><td>7.5</td><td>88.1</td><td>6.8</td><td>5.1</td><td>51.5</td><td>41.0</td><td>7.5</td><td>76.1</td><td>12.7</td><td>11.2</td></tr><tr><td>nld_Latn</td><td>53.0</td><td>35.8</td><td>11.2</td><td>67.9</td><td>20.9</td><td>11.2</td><td>55.2</td><td>32.1</td><td>12.7</td><td>79.7</td><td>12.7</td><td>7.6</td><td>55.2</td><td>32.1</td><td>12.7</td><td>69.4</td><td>18.7</td><td>11.9</td></tr><tr><td>ell_Grek</td><td>64.9</td><td>30.6</td><td>4.5</td><td>83.6</td><td>11.9</td><td>4.5</td><td>67.2</td><td>25.4</td><td>7.5</td><td>94.9</td><td>2.5</td><td>2.5</td><td>67.2</td><td>25.4</td><td>7.5</td><td>83.6</td><td>8.2</td><td>8.2</td></tr><tr><td>heb_Hebr</td><td>67.2</td><td>28.4</td><td>4.5</td><td>87.3</td><td>8.2</td><td>4.5</td><td>73.9</td><td>18.7</td><td>7.5</td><td>90.7</td><td>1.7</td><td>7.6</td><td>73.9</td><td>18.7</td><td>7.5</td><td>75.4</td><td>17.9</td><td>6.7</td></tr><tr><td>pes_Arab</td><td>67.9</td><td>23.9</td><td>8.2</td><td>75.4</td><td>17.2</td><td>7.5</td><td>61.9</td><td>26.9</td><td>11.2</td><td>84.8</td><td>5.9</td><td>9.3</td><td>61.9</td><td>26.9</td><td>11.2</td><td>82.8</td><td>9.7</td><td>7.5</td></tr><tr><td>ron_Latn</td><td>59.0</td><td>32.1</td><td>9.0</td><td>73.1</td><td>21.6</td><td>5.2</td><td>58.2</td><td>31.3</td><td>10.4</td><td>83.0</td><td>8.5</td><td>8.5</td><td>58.2</td><td>31.3</td><td>10.4</td><td>68.7</td><td>20.9</td><td>10.4</td></tr><tr><td>avg</td><td>56.0</td><td>35.1</td><td>8.9</td><td>72.1</td><td>19.1</td><td>8.8</td><td>52.7</td><td>37.7</td><td>9.6</td><td>78.5</td><td>11.9</td><td>9.6</td><td>49.6</td><td>41.3</td><td>9.1</td><td>70.3</td><td>18.7</td><td>11.0</td></tr><tr><td>eng_Latn</td><td>42.2</td><td>53.4</td><td>4.4</td><td>59.8</td><td>37.4</td><td>2.8</td><td>37.4</td><td>58.4</td><td>4.2</td><td>59.0</td><td>35.0</td><td>6.0</td><td>46.2</td><td>49.0</td><td>4.8</td><td>59.0</td><td>35.0</td><td>6.0</td></tr><tr><td>fra_Latn</td><td>61.2</td><td>36.6</td><td>3.6</td><td>74.4</td><td>22.0</td><td>3.6</td><td>49.2</td><td>49.4</td><td>3.4</td><td>69.8</td><td>26.2</td><td>4.0</td><td>49.8</td><td>45.2</td><td>5.0</td><td>70.9</td><td>17.9</td><td>11.2</td></tr><tr><td>arb_Arab</td><td>70.9</td><td>19.4</td><td>9.7</td><td>84.8</td><td>13.0</td><td>2.2</td><td>61.9</td><td>30.6</td><td>7.5</td><td>72.0</td><td>22.6</td><td>5.4</td><td>67.8</td><td>29.2</td><td>3.0</td><td>72.0</td><td>22.6</td><td>5.4</td></tr><tr><td>tur_Latn</td><td>63.6</td><td>32.4</td><td>4.0</td><td>83.0</td><td>14.4</td><td>2.6</td><td>56.4</td><td>38.4</td><td>5.3</td><td>85.5</td><td>4.3</td><td>10.3</td><td>52.6</td><td>42.1</td><td>5.3</td><td>69.9</td><td>16.5</td><td>13.5</td></tr><tr><td>jpn_Jpan</td><td>63.2</td><td>33.2</td><td>3.6</td><td>81.7</td><td>13.5</td><td>4.8</td><td>47.1</td><td>48.3</td><td>4.6</td><td>73.2</td><td>20.9</td><td>5.8</td><td>53.7</td><td>41.3</td><td>5.0</td><td>73.2</td><td>20.9</td><td>5.8</td></tr><tr><td>zho_Hans</td><td>65.6</td><td>29.8</td><td>4.6</td><td>77.2</td><td>18.0</td><td>4.8</td><td>46.6</td><td>49.6</td><td>3.8</td><td>79.7</td><td>28.4</td><td>5.2</td><td>51.4</td><td>44.6</td><td>4.0</td><td>66.4</td><td>28.4</td><td>5.2</td></tr><tr><td>hin_Deva</td><td>69.7</td><td>26.8</td><td>3.4</td><td>83.2</td><td>15.0</td><td>1.8</td><td>78.3</td><td>18.5</td><td>3.2</td><td>85.6</td><td>6.8</td><td>7.6</td><td>45.5</td><td>50.0</td><td>4.5</td><td>68.7</td><td>21.6</td><td>9.7</td></tr><tr><td>vie_Latn</td><td>70.5</td><td>26.1</td><td>3.4</td><td>78.0</td><td>19.4</td><td>2.6</td><td>59.3</td><td>37.7</td><td>3.0</td><td>79.7</td><td>13.6</td><td>6.8</td><td>48.5</td><td>46.3</td><td>5.2</td><td>78.2</td><td>17.2</td><td>4.6</td></tr><tr><td>kor_Hang</td><td>66.0</td><td>29.6</td><td>4.4</td><td>86.2</td><td>10.4</td><td>3.4</td><td>54.5</td><td>32.1</td><td>13.4</td><td>79.7</td><td>8.5</td><td>11.9</td><td>42.5</td><td>47.0</td><td>10.4</td><td>76.1</td><td>14.2</td><td>9.7</td></tr><tr><td>deu_Latn</td><td>57.8</td><td>39.6</td><td>2.6</td><td>75.0</td><td>20.6</td><td>4.4</td><td>42.9</td><td>47.4</td><td>9.8</td><td>77.8</td><td>12.0</td><td>10.3</td><td>33.8</td><td>58.7</td><td>7.5</td><td>69.2</td><td>21.1</td><td>9.8</td></tr><tr><td>spa_Latn</td><td>53.7</td><td>37.3</td><td>9.0</td><td>71.1</td><td>25.1</td><td>3.8</td><td>37.3</td><td>50.0</td><td>12.7</td><td>65.3</td><td>20.3</td><td>14.4</td><td>37.3</td><td>50.0</td><td>12.7</td><td>64.9</td><td>23.9</td><td>11.2</td></tr><tr><td>ind_Latn</td><td>58.2</td><td>31.3</td><td>10.5</td><td>78.2</td><td>17.6</td><td>4.2</td><td>59.0</td><td>35.8</td><td>5.2</td><td>89.4</td><td>7.2</td><td>3.4</td><td>56.6</td><td>35.2</td><td>8.2</td><td>65.8</td><td>27.2</td><td>7.0</td></tr><tr><td>ita_Latn</td><td>62.0</td><td>33.2</td><td>4.8</td><td>73.8</td><td>22.2</td><td>4.0</td><td>49.4</td><td>45.8</td><td>4.8</td><td>84.8</td><td>10.8</td><td>4.4</td><td>53.4</td><td>41.4</td><td>5.2</td><td>71.4</td><td>23.2</td><td>5.4</td></tr><tr><td>pol_Latn</td><td>62.7</td><td>32.5</td><td>4.8</td><td>80.2</td><td>16.2</td><td>3.6</td><td>56.5</td><td>40.1</td><td>3.4</td><td>90.0</td><td>5.4</td><td>4.6</td><td>63.1</td><td>34.1</td><td>2.8</td><td>77.8</td><td>18.6</td><td>3.6</td></tr><tr><td>por_Latn</td><td>62.0</td><td>31.0</td><td>7.0</td><td>74.2</td><td>21.6</td><td>4.2</td><td>48.4</td><td>45.4</td><td>6.2</td><td>66.1</td><td>21.2</td><td>12.7</td><td>50.6</td><td>41.8</td><td>7.6</td><td>66.8</td><td>25.6</td><td>7.6</td></tr><tr><td>rus_Cyrl</td><td>65.0</td><td>32.8</td><td>2.2</td><td>81.9</td><td>14.3</td><td>3.8</td><td>56.1</td><td>41.3</td><td>2.6</td><td>85.9</td><td>8.7</td><td>5.4</td><td>56.3</td><td>40.2</td><td>3.4</td><td>70.8</td><td>23.9</td><td>5.2</td></tr><tr><td>ukr_Cyrl</td><td>62.5</td><td>34.3</td><td>3.2</td><td>82.4</td><td>13.2</td><td>4.4</td><td>58.3</td><td>37.1</td><td>4.6</td><td>92.6</td><td>4.6</td><td>2.8</td><td>69.9</td><td>25.9</td><td>4.2</td><td>80.2</td><td>16.2</td><td>3.6</td></tr><tr><td>ces_Latn</td><td>63.4</td><td>30.0</td><td>6.6</td><td>79.2</td><td>15.0</td><td>5.8</td><td>60.0</td><td>36.4</td><td>3.6</td><td>88.0</td><td>6.8</td><td>5.4</td><td>63.8</td><td>30.8</td><td>5.4</td><td>80.4</td><td>14.6</td><td>5.0</td></tr><tr><td>nld_Latn</td><td>63.0</td><td>33.6</td><td>3.4</td><td>77.8</td><td>17.6</td><td>4.6</td><td>52.8</td><td>43.0</td><td>4.2</td><td>91.0</td><td>6.0</td><td>3.0</td><td>57.0</td><td>37.8</td><td>5.2</td><td>76.8</td><td>18.8</td><td>4.4</td></tr><tr><td>ell_Grek</td><td>75.2</td><td>22.0</td><td>2.8</td><td>84.4</td><td>12.6</td><td>3.0</td><td>73.8</td><td>23.2</td><td>3.0</td><td>95.2</td><td>3.2</td><td>1.6</td><td>75.0</td><td>20.8</td><td>4.2</td><td>90.0</td><td>7.4</td><td>2.6</td></tr><tr><td>heb_Hebr</td><td>70.0</td><td>26.0</td><td>4.0</td><td>85.2</td><td>11.2</td><td>3.6</td><td>77.8</td><td>18.8</td><td>3.4</td><td>92.0</td><td>4.6</td><td>3.4</td><td>70.4</td><td>25.0</td><td>4.6</td><td>73.2</td><td>22.6</td><td>4.2</td></tr><tr><td>pes_Arab</td><td>76.8</td><td>19.8</td><td>3.4</td><td>88.2</td><td>9.4</td><td>2.4</td><td>72.3</td><td>24.7</td><td>3.0</td><td>93.4</td><td>3.6</td><td>3.0</td><td>76.8</td><td>19.0</td><td>4.2</td><td>86.4</td><td>10.0</td><td>3.6</td></tr><tr><td>ron_Latn</td><td>63.1</td><td>31.9</td><td>5.0</td><td>78.4</td><td>15.8</td><td>5.8</td><td>60.3</td><td>35.1</td><td>4.6</td><td>89.2</td><td>6.4</td><td>4.4</td><td>63.7</td><td>30.9</td><td>5.4</td><td>68.3</td><td>27.7</td><td>4.0</td></tr><tr><td>avg</td><td>64.5</td><td>31.4</td><td>4.0</td><td>79.1</td><td>17.2</td><td>3.8</td><td>57.5</td><td>38.4</td><td>4.1</td><td>80.3</td><td>15.3</td><td>4.5</td><td>59.4</td><td>35.7</td><td>5.0</td><td>73.1</td><td>22.1</td><td>4.8</td></tr></table>

Table 8: Win/Loss/Tie rates by Language for Aya-Vision-8B on m-ArenaHard

Table 9: Win/Loss/Tie rates by Language for Aya-Vision-8B on AyaVisionBench

Table 10: Win/Loss/Tie rates by Language for Aya-Vision-8B on m-WildVision

<table><tr><td rowspan="3">Language</td><td colspan="9">Aya-Vision-32B</td></tr><tr><td colspan="3">Llama-3.2-90B-Vision</td><td colspan="3">Molmo-72B</td><td colspan="3">Qwen-2.5-VL-72B</td></tr><tr><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td><td>Win</td><td>Loss</td><td>Tie</td></tr><tr><td>eng_Latn</td><td>26.2</td><td>73.6</td><td>0.2</td><td>66.0</td><td>32.8</td><td>1.2</td><td>35.8</td><td>63.6</td><td>0.6</td></tr><tr><td>fra_Latn</td><td>39.6</td><td>60.4</td><td>0.0</td><td>72.2</td><td>27.6</td><td>0.2</td><td>46.8</td><td>52.8</td><td>0.4</td></tr><tr><td>hin_Deva</td><td>47.4</td><td>52.0</td><td>0.6</td><td>86.0</td><td>14.0</td><td>0.0</td><td>69.2</td><td>30.8</td><td>0.0</td></tr><tr><td>arb_Arab</td><td>54.2</td><td>45.2</td><td>0.6</td><td>81.4</td><td>18.6</td><td>0.0</td><td>59.6</td><td>40.4</td><td>0.0</td></tr><tr><td>tur_Latn</td><td>45.2</td><td>54.4</td><td>0.4</td><td>78.6</td><td>20.8</td><td>0.6</td><td>51.4</td><td>48.2</td><td>0.4</td></tr><tr><td>jpn_Jpan</td><td>47.2</td><td>52.4</td><td>0.4</td><td>84.2</td><td>15.8</td><td>0.0</td><td>54.8</td><td>44.6</td><td>0.6</td></tr><tr><td>zho_Hans</td><td>42.8</td><td>57.0</td><td>0.2</td><td>75.2</td><td>24.6</td><td>0.2</td><td>43.6</td><td>55.6</td><td>0.8</td></tr><tr><td>vie_Latn</td><td>41.8</td><td>58.0</td><td>0.2</td><td>77.0</td><td>22.6</td><td>0.4</td><td>55.0</td><td>44.8</td><td>0.2</td></tr><tr><td>kor_Hang</td><td>51.6</td><td>48.4</td><td>0.0</td><td>78.6</td><td>21.2</td><td>0.2</td><td>56.4</td><td>43.6</td><td>0.0</td></tr><tr><td>deu_Latn</td><td>40.4</td><td>59.6</td><td>0.0</td><td>78.6</td><td>21.0</td><td>0.4</td><td>47.4</td><td>51.8</td><td>0.8</td></tr><tr><td>ind_Latn</td><td>39.8</td><td>59.8</td><td>0.4</td><td>76.4</td><td>23.2</td><td>0.4</td><td>49.2</td><td>50.4</td><td>0.4</td></tr><tr><td>ita_Latn</td><td>41.0</td><td>59.0</td><td>0.0</td><td>75.2</td><td>24.2</td><td>0.6</td><td>38.2</td><td>61.2</td><td>0.6</td></tr><tr><td>pol_Latn</td><td>42.2</td><td>57.6</td><td>0.2</td><td>75.4</td><td>24.0</td><td>0.6</td><td>43.4</td><td>56.4</td><td>0.2</td></tr><tr><td>por_Latn</td><td>35.2</td><td>64.6</td><td>0.2</td><td>70.6</td><td>29.0</td><td>0.4</td><td>44.6</td><td>55.4</td><td>0.0</td></tr><tr><td>rus_Cyrl</td><td>40.0</td><td>60.0</td><td>0.0</td><td>66.8</td><td>33.0</td><td>0.2</td><td>47.6</td><td>52.0</td><td>0.4</td></tr><tr><td>spa_Latn</td><td>38.8</td><td>60.8</td><td>0.4</td><td>69.2</td><td>30.6</td><td>0.2</td><td>45.4</td><td>54.0</td><td>0.6</td></tr><tr><td>ukr_Cyrl</td><td>44.6</td><td>55.2</td><td>0.2</td><td>80.0</td><td>20.0</td><td>0.0</td><td>48.0</td><td>51.8</td><td>0.2</td></tr><tr><td>ces_Latn</td><td>45.6</td><td>54.2</td><td>0.2</td><td>75.6</td><td>24.4</td><td>0.0</td><td>53.0</td><td>47.0</td><td>0.0</td></tr><tr><td>nld_Latn</td><td>42.0</td><td>57.2</td><td>0.8</td><td>76.8</td><td>23.2</td><td>0.0</td><td>46.8</td><td>52.6</td><td>0.6</td></tr><tr><td>ell_Grek</td><td>46.2</td><td>53.6</td><td>0.2</td><td>84.2</td><td>15.4</td><td>0.4</td><td>62.4</td><td>37.2</td><td>0.4</td></tr><tr><td>heb_Hebr</td><td>51.2</td><td>48.6</td><td>0.2</td><td>85.8</td><td>14.0</td><td>0.2</td><td>63.4</td><td>36.6</td><td>0.0</td></tr><tr><td>pes_Arab</td><td>51.0</td><td>48.8</td><td>0.2</td><td>84.4</td><td>15.0</td><td>0.6</td><td>57.6</td><td>42.4</td><td>0.0</td></tr><tr><td>ron_Latn</td><td>40.4</td><td>59.2</td><td>0.4</td><td>78.8</td><td>21.0</td><td>0.2</td><td>51.6</td><td>48.2</td><td>0.2</td></tr><tr><td>avg</td><td>43.2</td><td>56.5</td><td>0.3</td><td>77.3</td><td>22.4</td><td>0.3</td><td>50.9</td><td>48.8</td><td>0.3</td></tr><tr><td>eng_Latn</td><td>49.25</td><td>38.81</td><td>11.94</td><td>35.82</td><td>54.48</td><td>9.70</td><td>62.69</td><td>24.63</td><td>12.69</td></tr><tr><td>fra_Latn</td><td>64.93</td><td>24.63</td><td>10.45</td><td>53.73</td><td>39.55</td><td>6.72</td><td>49.25</td><td>42.54</td><td>8.21</td></tr><tr><td>hin_Deva</td><td>74.63</td><td>23.13</td><td>2.24</td><td>72.39</td><td>25.37</td><td>2.24</td><td>35.82</td><td>61.19</td><td>2.99</td></tr><tr><td>arb_Arab</td><td>70.90</td><td>19.40</td><td>9.70</td><td>73.13</td><td>20.90</td><td>5.97</td><td>44.03</td><td>47.76</td><td>8.21</td></tr><tr><td>tur_Latn</td><td>63.91</td><td>30.08</td><td>6.02</td><td>64.66</td><td>30.08</td><td>5.26</td><td>52.63</td><td>44.36</td><td>3.01</td></tr><tr><td>jpn_Jpan</td><td>61.94</td><td>28.36</td><td>9.70</td><td>61.94</td><td>35.82</td><td>2.24</td><td>48.51</td><td>45.52</td><td>5.97</td></tr><tr><td>zho_Hans</td><td>65.67</td><td>28.36</td><td>5.97</td><td>66.42</td><td>26.87</td><td>6.72</td><td>44.03</td><td>46.27</td><td>9.70</td></tr><tr><td>vie_Latn</td><td>64.93</td><td>24.63</td><td>10.45</td><td>50.75</td><td>42.54</td><td>6.72</td><td>52.99</td><td>41.04</td><td>5.97</td></tr><tr><td>kor_Hang</td><td>64.93</td><td>28.36</td><td>6.72</td><td>58.96</td><td>33.58</td><td>7.46</td><td>44.78</td><td>44.78</td><td>10.45</td></tr><tr><td>deu_Latn</td><td>69.92</td><td>21.80</td><td>8.27</td><td>60.15</td><td>33.83</td><td>6.02</td><td>48.87</td><td>48.12</td><td>3.01</td></tr><tr><td>ind_Latn</td><td>68.66</td><td>26.87</td><td>4.48</td><td>56.72</td><td>37.31</td><td>5.97</td><td>47.76</td><td>44.78</td><td>7.46</td></tr><tr><td>ita_Latn</td><td>62.69</td><td>29.85</td><td>7.46</td><td>55.97</td><td>35.07</td><td>8.96</td><td>52.99</td><td>39.55</td><td>7.46</td></tr><tr><td>pol_Latn</td><td>74.63</td><td>20.90</td><td>4.48</td><td>65.67</td><td>28.36</td><td>5.97</td><td>48.51</td><td>45.52</td><td>5.97</td></tr><tr><td>por_Latn</td><td>52.99</td><td>41.79</td><td>5.22</td><td>51.49</td><td>42.54</td><td>5.97</td><td>54.48</td><td>36.57</td><td>8.96</td></tr><tr><td>rus_Cyrl</td><td>60.45</td><td>29.10</td><td>10.45</td><td>50.75</td><td>40.30</td><td>8.96</td><td>50.75</td><td>41.04</td><td>8.21</td></tr><tr><td>spa_Latn</td><td>61.19</td><td>29.85</td><td>8.96</td><td>52.99</td><td>37.31</td><td>9.70</td><td>50.75</td><td>43.28</td><td>5.97</td></tr><tr><td>ukr_Cyrl</td><td>75.37</td><td>20.90</td><td>3.73</td><td>61.94</td><td>32.84</td><td>5.22</td><td>50.75</td><td>43.28</td><td>5.97</td></tr><tr><td>ces_Latn</td><td>73.88</td><td>20.15</td><td>5.97</td><td>67.91</td><td>27.61</td><td>4.48</td><td>50.75</td><td>46.27</td><td>2.99</td></tr><tr><td>nld_Latn</td><td>64.93</td><td>24.63</td><td>10.45</td><td>52.24</td><td>42.54</td><td>5.22</td><td>50.00</td><td>45.52</td><td>4.48</td></tr><tr><td>ell_Grek</td><td>66.42</td><td>26.12</td><td>7.46</td><td>78.36</td><td>17.91</td><td>3.73</td><td>38.81</td><td>51.49</td><td>9.70</td></tr><tr><td>heb_Hebr</td><td>68.66</td><td>24.63</td><td>6.72</td><td>68.66</td><td>26.87</td><td>4.48</td><td>42.54</td><td>51.49</td><td>5.97</td></tr><tr><td>pes_Arab</td><td>70.90</td><td>23.88</td><td>5.22</td><td>78.36</td><td>18.66</td><td>2.99</td><td>46.27</td><td>50.00</td><td>3.73</td></tr><tr><td>ron_Latn</td><td>64.18</td><td>31.34</td><td>4.48</td><td>68.66</td><td>26.87</td><td>4.48</td><td>47.01</td><td>45.52</td><td>7.46</td></tr><tr><td>avg</td><td>65.91</td><td>26.85</td><td>7.24</td><td>61.20</td><td>32.92</td><td>5.88</td><td>48.48</td><td>44.81</td><td>6.72</td></tr><tr><td>eng_Latn</td><td>37.4</td><td>56.4</td><td>6.2</td><td>67.6</td><td>29.2</td><td>3.2</td><td>56.2</td><td>39.2</td><td>4.6</td></tr><tr><td>fra_Latn</td><td>46.2</td><td>50.0</td><td>3.8</td><td>69.9</td><td>26.4</td><td>3.6</td><td>59.0</td><td>37.2</td><td>3.8</td></tr><tr><td>hin_Deva</td><td>67.4</td><td>30.6</td><td>2.0</td><td>78.4</td><td>17.6</td><td>4.0</td><td>75.6</td><td>20.0</td><td>4.4</td></tr><tr><td>arb_Arab</td><td>57.4</td><td>39.2</td><td>3.4</td><td>79.0</td><td>17.8</td><td>3.2</td><td>79.2</td><td>16.8</td><td>4.0</td></tr><tr><td>tur_Latn</td><td>56.0</td><td>39.6</td><td>4.4</td><td>77.8</td><td>19.0</td><td>3.2</td><td>76.5</td><td>20.5</td><td>3.0</td></tr><tr><td>jpn_Jpan</td><td>49.0</td><td>46.4</td><td>4.6</td><td>72.2</td><td>25.4</td><td>2.4</td><td>76.2</td><td>20.2</td><td>3.6</td></tr><tr><td>zho_Hans</td><td>39.0</td><td>56.4</td><td>4.6</td><td>77.0</td><td>19.0</td><td>4.0</td><td>78.0</td><td>19.6</td><td>2.4</td></tr><tr><td>vie_Latn</td><td>57.4</td><td>38.6</td><td>4.0</td><td>76.6</td><td>21.4</td><td>2.0</td><td>64.2</td><td>31.6</td><td>4.2</td></tr><tr><td>kor_Hang</td><td>55.4</td><td>40.8</td><td>3.8</td><td>75.4</td><td>21.0</td><td>3.6</td><td>70.4</td><td>25.2</td><td>4.4</td></tr><tr><td>deu_Latn</td><td>49.2</td><td>46.4</td><td>4.4</td><td>67.0</td><td>28.6</td><td>4.4</td><td>68.0</td><td>28.0</td><td>4.0</td></tr><tr><td>ind_Latn</td><td>51.0</td><td>45.8</td><td>3.2</td><td>72.0</td><td>26.0</td><td>2.0</td><td>65.2</td><td>30.0</td><td>4.8</td></tr><tr><td>ita_Latn</td><td>46.2</td><td>49.0</td><td>4.8</td><td>69.8</td><td>26.2</td><td>4.0</td><td>59.0</td><td>33.8</td><td>7.2</td></tr><tr><td>pol_Latn</td><td>50.8</td><td>46.8</td><td>2.4</td><td>73.6</td><td>23.4</td><td>3.0</td><td>67.2</td><td>29.0</td><td>3.8</td></tr><tr><td>por_Latn</td><td>49.2</td><td>45.8</td><td>5.0</td><td>68.2</td><td>26.8</td><td>5.0</td><td>61.2</td><td>33.6</td><td>5.2</td></tr><tr><td>rus_Cyrl</td><td>50.2</td><td>47.2</td><td>2.6</td><td>73.2</td><td>23.6</td><td>3.2</td><td>60.3</td><td>36.3</td><td>3.4</td></tr><tr><td>spa_Latn</td><td>48.6</td><td>46.6</td><td>4.8</td><td>65.2</td><td>30.6</td><td>4.2</td><td>57.0</td><td>37.8</td><td>5.2</td></tr><tr><td>ukr_Cyrl</td><td>58.4</td><td>38.8</td><td>2.8</td><td>74.4</td><td>21.4</td><td>4.2</td><td>70.6</td><td>25.4</td><td>4.0</td></tr><tr><td>ces_Latn</td><td>54.4</td><td>42.2</td><td>3.4</td><td>69.6</td><td>27.2</td><td>3.2</td><td>67.6</td><td>28.8</td><td>3.6</td></tr><tr><td>nld_Latn</td><td>47.6</td><td>48.8</td><td>3.6</td><td>69.4</td><td>25.8</td><td>4.8</td><td>61.4</td><td>33.8</td><td>4.8</td></tr><tr><td>ell_Grek</td><td>66.6</td><td>30.2</td><td>3.2</td><td>75.0</td><td>22.0</td><td>3.0</td><td>84.2</td><td>11.8</td><td>4.0</td></tr><tr><td>heb_Hebr</td><td>66.0</td><td>30.6</td><td>3.4</td><td>74.2</td><td>22.8</td><td>3.0</td><td>74.0</td><td>22.4</td><td>3.6</td></tr><tr><td>pes_Arab</td><td>64.4</td><td>30.8</td><td>4.8</td><td>80.6</td><td>16.6</td><td>2.8</td><td>77.6</td><td>18.4</td><td>4.0</td></tr><tr><td>ron_Latn</td><td>58.0</td><td>39.2</td><td>2.8</td><td>73.6</td><td>24.4</td><td>2.0</td><td>74.6</td><td>21.8</td><td>3.6</td></tr><tr><td>avg</td><td>53.3</td><td>42.9</td><td>3.8</td><td>73.0</td><td>23.6</td><td>3.4</td><td>68.8</td><td>27.0</td><td>4.2</td></tr></table>

Table 11: Win/Loss/Tie rates by Language for Aya-Vision-32B on m-ArenaHard

Table 12: Win/Loss/Tie rates by Language for Aya-Vision-32B on AyaVisionBench

Table 13: Win/Loss/Tie rates by Language for Aya-Vision-32B on m-WildVision.

<table><tr><td></td><td>eng_Latn</td><td>fra_Latn</td><td>heb_Hebr</td><td>hin_Deva</td><td>ron_Latn</td><td>tha_Thai</td><td>zho_Hans</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>55.30</td><td>43.60</td><td>59.30</td><td>53.50</td><td>45.80</td><td>67.20</td><td>50.20</td><td>53.56</td></tr><tr><td>Molmo-7B-D</td><td>68.09</td><td>54.17</td><td>34.29</td><td>31.92</td><td>30.28</td><td>53.73</td><td>46.21</td><td>45.53</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>56.03</td><td>45.08</td><td>31.07</td><td>45.00</td><td>38.38</td><td>42.16</td><td>20.22</td><td>39.71</td></tr><tr><td>Pixtral-12B</td><td>57.20</td><td>43.56</td><td>40.00</td><td>55.38</td><td>41.20</td><td>55.97</td><td>29.24</td><td>46.08</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>57.98</td><td>52.65</td><td>54.29</td><td>54.62</td><td>44.72</td><td>67.16</td><td>51.62</td><td>54.72</td></tr><tr><td>Aya-Vision-8B</td><td>57.59</td><td>54.92</td><td>58.57</td><td>66.92</td><td>54.93</td><td>33.21</td><td>56.32</td><td>54.64</td></tr><tr><td>Molmo-72B</td><td>59.92</td><td>54.92</td><td>58.21</td><td>62.69</td><td>50.70</td><td>65.30</td><td>47.29</td><td>57.01</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>75.00</td><td>67.05</td><td>59.64</td><td>70.38</td><td>59.51</td><td>68.66</td><td>53.43</td><td>64.81</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>55.25</td><td>49.62</td><td>62.86</td><td>66.15</td><td>46.13</td><td>74.25</td><td>58.48</td><td>58.96</td></tr><tr><td>Aya-Vision-32B</td><td>55.64</td><td>60.61</td><td>66.43</td><td>71.54</td><td>57.75</td><td>43.07</td><td>61.73</td><td>59.54</td></tr></table>

<table><tr><td>fra_Latn</td><td>jpn_Jpan</td><td>ind_Latn</td><td>por_Latn</td><td>hin_Deva</td><td>arb_Arab</td><td>eng_Latn</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>45.30</td><td>40.50</td><td>46.50</td><td>46.10</td><td>41.60</td><td>42.30</td><td>45.70</td><td>44.00</td></tr><tr><td>Molmo-7B-D</td><td>38.90</td><td>37.10</td><td>38.90</td><td>38.10</td><td>34.90</td><td>36.70</td><td>40.50</td><td>37.87</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>43.30</td><td>40.90</td><td>42.10</td><td>44.10</td><td>39.90</td><td>41.60</td><td>47.20</td><td>42.73</td></tr><tr><td>Pixtral-12B</td><td>47.00</td><td>43.90</td><td>40.10</td><td>47.80</td><td>32.60</td><td>36.20</td><td>48.30</td><td>42.27</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>49.70</td><td>46.10</td><td>47.80</td><td>49.80</td><td>41.20</td><td>41.70</td><td>51.10</td><td>46.77</td></tr><tr><td>Aya-Vision-8B</td><td>40.20</td><td>41.40</td><td>39.50</td><td>38.50</td><td>38.10</td><td>40.10</td><td>41.80</td><td>39.94</td></tr><tr><td>Molmo-72B</td><td>52.80</td><td>49.00</td><td>52.80</td><td>55.40</td><td>48.00</td><td>51.20</td><td>51.50</td><td>51.53</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>56.60</td><td>52.90</td><td>55.20</td><td>54.30</td><td>46.60</td><td>45.00</td><td>56.20</td><td>52.40</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>62.40</td><td>60.60</td><td>64.00</td><td>62.00</td><td>60.80</td><td>59.70</td><td>62.70</td><td>61.74</td></tr><tr><td>Aya-Vision-32B</td><td>44.90</td><td>42.90</td><td>46.60</td><td>45.30</td><td>45.00</td><td>44.10</td><td>47.00</td><td>45.11</td></tr></table>

Table 14: MaxM

Table 15: xMMMU

<table><tr><td></td><td>arb_Arab</td><td>deu_Latn</td><td>fra_Latn</td><td>ita_Latn</td><td>jpn_Jpan</td><td>kor_Hang</td><td>rus_Cyrl</td><td>vie_Latn</td><td>tha_Thai</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>8.53</td><td>29.96</td><td>32.39</td><td>23.87</td><td>9.30</td><td>13.44</td><td>7.67</td><td>21.38</td><td>15.15</td><td>17.97</td></tr><tr><td>Molmo-7B-D</td><td>5.83</td><td>26.24</td><td>35.67</td><td>29.86</td><td>7.61</td><td>9.86</td><td>5.03</td><td>15.05</td><td>15.15</td><td>16.70</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>7.97</td><td>24.24</td><td>27.99</td><td>22.85</td><td>10.75</td><td>13.08</td><td>7.01</td><td>17.31</td><td>16.88</td><td>16.45</td></tr><tr><td>Pixtral-12B</td><td>7.68</td><td>32.54</td><td>37.92</td><td>32.69</td><td>8.33</td><td>13.08</td><td>7.14</td><td>19.12</td><td>14.29</td><td>19.20</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>19.26</td><td>35.31</td><td>42.66</td><td>36.76</td><td>21.98</td><td>32.80</td><td>10.45</td><td>37.33</td><td>22.51</td><td>28.78</td></tr><tr><td>Aya-Vision-8B</td><td>13.69</td><td>28.72</td><td>35.89</td><td>28.39</td><td>10.51</td><td>13.08</td><td>6.35</td><td>17.99</td><td>7.79</td><td>18.05</td></tr><tr><td>Molmo-72B</td><td>6.54</td><td>30.34</td><td>35.44</td><td>30.54</td><td>9.42</td><td>10.04</td><td>8.73</td><td>18.21</td><td>17.32</td><td>18.51</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>19.91</td><td>36.35</td><td>40.29</td><td>35.29</td><td>17.27</td><td>30.11</td><td>10.98</td><td>29.30</td><td>25.97</td><td>27.28</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>23.19</td><td>35.78</td><td>43.91</td><td>39.14</td><td>21.98</td><td>35.66</td><td>12.83</td><td>42.87</td><td>27.27</td><td>31.40</td></tr><tr><td>Aya-Vision-32B</td><td>116.33</td><td>34.83</td><td>40.52</td><td>32.20</td><td>15.03</td><td>14.57</td><td>10.28</td><td>23.91</td><td>11.45</td><td>22.12</td></tr></table>

Table 16: MTVQA

<table><tr><td></td><td>hin_Deva</td><td>ind_Latn</td><td>kor_Hang</td><td>spa_Latn</td><td>eng_Latn</td><td>zho_Hans</td><td>jpn_Jpan</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>29.00</td><td>36.50</td><td>28.50</td><td>34.00</td><td>26.50</td><td>36.00</td><td>35.00</td><td>32.21</td></tr><tr><td>Molmo-7B-D</td><td>4.00</td><td>24.50</td><td>8.50</td><td>42.50</td><td>65.50</td><td>2.00</td><td>16.50</td><td>23.36</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>13.00</td><td>35.50</td><td>13.78</td><td>43.00</td><td>55.50</td><td>23.00</td><td>16.33</td><td>28.59</td></tr><tr><td>Pixtral-12B</td><td>50.50</td><td>66.50</td><td>60.00</td><td>72.50</td><td>74.00</td><td>64.00</td><td>64.00</td><td>64.50</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>20.50</td><td>58.50</td><td>53.00</td><td>66.50</td><td>78.00</td><td>71.50</td><td>59.00</td><td>58.14</td></tr><tr><td>Aya-Vision-8B</td><td>56.50</td><td>60.50</td><td>56.00</td><td>60.00</td><td>60.50</td><td>55.50</td><td>61.50</td><td>58.64</td></tr><tr><td>Molmo-72B</td><td>19.5</td><td>53.5</td><td>27.0</td><td>64.5</td><td>65.5</td><td>42.5</td><td>45.5</td><td>45.43</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>38.50</td><td>54.50</td><td>42.35</td><td>60.50</td><td>63.00</td><td>53.00</td><td>46.00</td><td>51.12</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>44.50</td><td>77.00</td><td>71.94</td><td>80.50</td><td>82.00</td><td>71.00</td><td>71.00</td><td>71.13</td></tr><tr><td>Aya-Vision-32B</td><td>68.50</td><td>72.00</td><td>62.50</td><td>77.00</td><td>72.50</td><td>66.50</td><td>71.50</td><td>70.07</td></tr></table>

Table 17: xChatBench

<table><tr><td></td><td>tha_Thai</td><td>tel_Telu</td><td>ben_Beng</td><td>eng_Latn</td><td>spa_Latn</td><td>jpn_Jpan</td><td>zho_Hans</td><td>swh_Latn</td><td>deu_Latn</td><td>rus_Cyrl</td><td>fra_Latn</td><td>avg</td></tr><tr><td>Pangea-7B</td><td>49.60</td><td>5.60</td><td>0.00</td><td>82.00</td><td>74.8</td><td>22.00</td><td>68.00</td><td>54.0</td><td>68.4</td><td>68.0</td><td>63.2</td><td>50.51</td></tr><tr><td>Molmo-7B-D</td><td>24.50</td><td>2.41</td><td>6.02</td><td>73.90</td><td>39.36</td><td>41.77</td><td>58.06</td><td>0.00</td><td>52.61</td><td>47.79</td><td>36.14</td><td>34.78</td></tr><tr><td>Llama-3.2-11B-Vision</td><td>64.26</td><td>6.88</td><td>18.88</td><td>84.74</td><td>71.89</td><td>55.24</td><td>73.90</td><td>56.63</td><td>76.31</td><td>77.11</td><td>70.68</td><td>59.68</td></tr><tr><td>Pixtral-12B</td><td>63.86</td><td>36.55</td><td>57.83</td><td>89.16</td><td>82.73</td><td>64.66</td><td>73.90</td><td>23.69</td><td>79.92</td><td>78.71</td><td>74.30</td><td>65.94</td></tr><tr><td>Qwen-2.5-VL-7B</td><td>58.44</td><td>4.42</td><td>37.75</td><td>85.14</td><td>43.37</td><td>61.85</td><td>72.29</td><td>4.09</td><td>74.30</td><td>63.27</td><td>26.10</td><td>48.27</td></tr><tr><td>Aya-Vision-8B</td><td>12.45</td><td>0.00</td><td>6.83</td><td>84.34</td><td>77.91</td><td>67.87</td><td>74.70</td><td>4.90</td><td>75.90</td><td>80.72</td><td>73.49</td><td>50.83</td></tr><tr><td>Molmo-72B</td><td>79.52</td><td>11.65</td><td>55.82</td><td>96.39</td><td>89.56</td><td>69.08</td><td>86.35</td><td>57.03</td><td>88.76</td><td>90.76</td><td>81.12</td><td>73.27</td></tr><tr><td>Llama-3.2-90B-Vision</td><td>84.34</td><td>7.63</td><td>26.51</td><td>96.39</td><td>26.91</td><td>81.53</td><td>77.91</td><td>82.73</td><td>89.96</td><td>87.95</td><td>6.02</td><td>60.72</td></tr><tr><td>Qwen-2.5-VL-72B</td><td>87.95</td><td>13.25</td><td>64.26</td><td>95.18</td><td>93.17</td><td>86.35</td><td>91.16</td><td>65.06</td><td>89.52</td><td>91.57</td><td>80.32</td><td>77.98</td></tr><tr><td>Aya-Vision-32B</td><td>39.36</td><td>0.00</td><td>14.46</td><td>87.95</td><td>82.33</td><td>75.50</td><td>80.32</td><td>23.69</td><td>81.53</td><td>76.31</td><td>72.29</td><td>57.61</td></tr></table>

Table 18: MGSM

<table><tr><td></td><td>Pangea-7B</td><td>Molmo-7B-D</td><td>Llama-3.2-11B-Vision</td><td>Pixtral-12B</td><td>Qwen-2.5-VL-7B</td><td>Aya-Vision-8B</td><td>Molmo-72B</td><td>Llama-3.2-90B-Vision</td><td>Qwen-2.5-VL-72B</td><td>Aya-Vision-32B</td></tr><tr><td>swh_Latn</td><td>39.25</td><td>22.75</td><td>29.75</td><td>44.36</td><td>33.50</td><td>29.00</td><td>52.75</td><td>57.75</td><td>54.25</td><td>36.50</td></tr><tr><td>spa_Latn</td><td>54.25</td><td>44.25</td><td>66.75</td><td>69.00</td><td>68.75</td><td>65.25</td><td>73.50</td><td>80.00</td><td>81.00</td><td>62.91</td></tr><tr><td>jpn_Jpan</td><td>39.75</td><td>32.00</td><td>51.00</td><td>59.90</td><td>61.75</td><td>59.75</td><td>67.50</td><td>78.50</td><td>82.50</td><td>67.50</td></tr><tr><td>kor_Hang</td><td>46.75</td><td>33.00</td><td>50.75</td><td>64.75</td><td>61.25</td><td>56.50</td><td>73.25</td><td>75.50</td><td>79.75</td><td>64.25</td></tr><tr><td>deu_Latn</td><td>54.00</td><td>41.10</td><td>66.50</td><td>67.50</td><td>64.75</td><td>67.75</td><td>77.75</td><td>80.25</td><td>82.00</td><td>68.75</td></tr><tr><td>por_Latn</td><td>55.75</td><td>44.00</td><td>64.25</td><td>69.10</td><td>65.75</td><td>65.00</td><td>74.75</td><td>84.50</td><td>83.75</td><td>62.25</td></tr><tr><td>zho_Hans</td><td>53.75</td><td>45.00</td><td>63.50</td><td>68.09</td><td>66.08</td><td>63.75</td><td>63.25</td><td>73.75</td><td>80.75</td><td>61.50</td></tr><tr><td>ben_Beng</td><td>40.25</td><td>29.25</td><td>30.25</td><td>55.75</td><td>53.25</td><td>40.25</td><td>64.50</td><td>61.00</td><td>73.91</td><td>48.50</td></tr><tr><td>eng_Latn</td><td>65.00</td><td>49.00</td><td>71.25</td><td>74.94</td><td>72.43</td><td>71.00</td><td>74.25</td><td>83.75</td><td>87.75</td><td>69.25</td></tr><tr><td>ind_Latn</td><td>47.75</td><td>36.00</td><td>64.75</td><td>59.00</td><td>61.46</td><td>58.75</td><td>74.75</td><td>81.50</td><td>81.25</td><td>65.50</td></tr><tr><td>hin_Deva</td><td>39.00</td><td>32.50</td><td>48.50</td><td>59.55</td><td>54.00</td><td>55.00</td><td>66.75</td><td>71.50</td><td>75.75</td><td>42.25</td></tr><tr><td>arb_Arab</td><td>38.75</td><td>33.75</td><td>52.50</td><td>62.50</td><td>62.03</td><td>59.00</td><td>57.25</td><td>74.50</td><td>77.14</td><td>67.50</td></tr><tr><td>fra_Latn</td><td>45.00</td><td>44.25</td><td>64.50</td><td>68.75</td><td>68.17</td><td>63.50</td><td>72.50</td><td>62.25</td><td>82.96</td><td>68.00</td></tr><tr><td>yor_Latn</td><td>20.25</td><td>27.00</td><td>15.25</td><td>29.55</td><td>30.00</td><td>29.75</td><td>35.50</td><td>40.50</td><td>37.50</td><td>29.00</td></tr><tr><td>ita_Latn</td><td>52.50</td><td>40.75</td><td>64.75</td><td>70.03</td><td>71.43</td><td>65.00</td><td>76.75</td><td>83.50</td><td>83.25</td><td>63.25</td></tr><tr><td>avg</td><td>46.13</td><td>36.97</td><td>53.62</td><td>61.52</td><td>59.64</td><td>56.62</td><td>67.00</td><td>72.58</td><td>76.23</td><td>58.46</td></tr></table>

Table 19: global MMLU

<table><tr><td></td><td>Pangea-7B</td><td>Molmo-7B-D</td><td>Llama-3.2-11B-Vision</td><td>Pixtral-12B</td><td>Qwen-2.5-VL-7B</td><td>Aya-Vision-8B</td><td>Molmo-72B</td><td>Llama-3.2-90B-Vision</td><td>Qwen-2.5-VL-72B</td><td>Aya-Vision-32B</td></tr><tr><td>eng_Latn-&gt;arb_Arab</td><td>27.50</td><td>11.26</td><td>26.62</td><td>21.90</td><td>24.79</td><td>38.22</td><td>32.05</td><td>36.78</td><td>36.17</td><td>38.93</td></tr><tr><td>eng_Latn-&gt;heb_Hebr</td><td>27.36</td><td>11.07</td><td>28.32</td><td>23.68</td><td>19.92</td><td>38.25</td><td>30.52</td><td>40.87</td><td>32.02</td><td>41.85</td></tr><tr><td>eng_Latn-&gt;por_Latn</td><td>47.01</td><td>31.52</td><td>49.24</td><td>50.88</td><td>47.69</td><td>51.41</td><td>50.69</td><td>54.33</td><td>53.93</td><td>52.30</td></tr><tr><td>eng_Latn-&gt;jpn_Jpan</td><td>22.71</td><td>11.50</td><td>22.20</td><td>19.08</td><td>22.98</td><td>26.95</td><td>25.79</td><td>28.23</td><td>29.58</td><td>29.10</td></tr><tr><td>eng_Latn-&gt;hin_Deva</td><td>20.26</td><td>6.20</td><td>27.05</td><td>20.88</td><td>13.37</td><td>29.13</td><td>23.10</td><td>34.45</td><td>24.96</td><td>30.39</td></tr><tr><td>eng_Latn-&gt;fra_Latn</td><td>46.68</td><td>35.49</td><td>48.79</td><td>49.68</td><td>45.37</td><td>51.42</td><td>49.84</td><td>53.81</td><td>52.83</td><td>52.17</td></tr><tr><td>eng_Latn-&gt;ita_Latn</td><td>28.62</td><td>19.36</td><td>31.40</td><td>32.01</td><td>28.09</td><td>33.60</td><td>32.34</td><td>34.90</td><td>33.06</td><td>36.19</td></tr><tr><td>eng_Latn-&gt;rus_Cyrl</td><td>31.08</td><td>22.31</td><td>33.58</td><td>36.53</td><td>32.28</td><td>37.22</td><td>37.43</td><td>39.67</td><td>40.48</td><td>38.80</td></tr><tr><td>eng_Latn-&gt;zho_Hans</td><td>31.53</td><td>21.22</td><td>28.82</td><td>24.64</td><td>34.01</td><td>33.28</td><td>36.57</td><td>35.74</td><td>38.41</td><td>34.57</td></tr><tr><td>eng_Latn-&gt;ind_Latn</td><td>40.46</td><td>20.05</td><td>39.66</td><td>35.33</td><td>35.76</td><td>43.29</td><td>39.94</td><td>45.89</td><td>45.37</td><td>44.46</td></tr><tr><td>eng_Latn-&gt;spa_Latn</td><td>27.87</td><td>21.15</td><td>28.33</td><td>29.59</td><td>27.41</td><td>31.11</td><td>30.32</td><td>30.84</td><td>31.03</td><td>32.17</td></tr><tr><td>eng_Latn-&gt;pes_Arab</td><td>14.60</td><td>8.46</td><td>27.43</td><td>20.94</td><td>18.37</td><td>30.31</td><td>24.73</td><td>33.71</td><td>27.57</td><td>31.99</td></tr><tr><td>eng_Latn-&gt;tur_Latn</td><td>25.82</td><td>8.23</td><td>27.36</td><td>21.50</td><td>22.16</td><td>30.99</td><td>26.95</td><td>37.01</td><td>32.10</td><td>34.17</td></tr><tr><td>eng_Latn-&gt;vie_Latn</td><td>35.55</td><td>20.18</td><td>36.98</td><td>32.29</td><td>35.20</td><td>40.15</td><td>37.29</td><td>41.88</td><td>41.17</td><td>40.38</td></tr><tr><td>eng_Latn-&gt;pol_Latn</td><td>19.89</td><td>11.24</td><td>25.59</td><td>22.57</td><td>22.67</td><td>28.56</td><td>26.03</td><td>30.27</td><td>28.39</td><td>30.35</td></tr><tr><td>eng_Latn-&gt;ell_Grek</td><td>12.27</td><td>5.14</td><td>26.23</td><td>22.63</td><td>17.28</td><td>34.06</td><td>20.68</td><td>33.77</td><td>25.70</td><td>36.46</td></tr><tr><td>eng_Latn-&gt;ron_Latn</td><td>37.39</td><td>15.83</td><td>40.17</td><td>33.91</td><td>31.78</td><td>43.51</td><td>35.85</td><td>47.82</td><td>41.55</td><td>47.06</td></tr><tr><td>eng_Latn-&gt;deu_Latn</td><td>34.45</td><td>21.54</td><td>39.59</td><td>41.33</td><td>36.73</td><td>40.97</td><td>41.49</td><td>45.62</td><td>43.48</td><td>44.45</td></tr><tr><td>eng_Latn-&gt;kor_Hang</td><td>18.76</td><td>8.69</td><td>20.56</td><td>19.00</td><td>18.01</td><td>25.96</td><td>23.37</td><td>25.92</td><td>26.23</td><td>27.44</td></tr><tr><td>eng_Latn-&gt;ces_Latn</td><td>23.85</td><td>12.34</td><td>33.97</td><td>29.70</td><td>28.59</td><td>36.25</td><td>33.26</td><td>40.81</td><td>36.71</td><td>38.53</td></tr><tr><td>eng_Latn-&gt;nld_Latn</td><td>24.02</td><td>15.67</td><td>28.94</td><td>26.00</td><td>27.17</td><td>31.37</td><td>30.59</td><td>33.41</td><td>31.63</td><td>33.20</td></tr><tr><td>eng_Latn-&gt;ukr_Cyrl</td><td>19.24</td><td>7.90</td><td>29.56</td><td>30.41</td><td>26.02</td><td>33.77</td><td>26.55</td><td>35.85</td><td>33.29</td><td>36.40</td></tr><tr><td>avg</td><td>28.04</td><td>15.74</td><td>31.84</td><td>29.29</td><td>27.98</td><td>35.90</td><td>32.52</td><td>38.25</td><td>35.71</td><td>37.79</td></tr></table>

Table 20: flores

<table><tr><td></td><td>Pangea-7B</td><td>Molmo-7B-D</td><td>Llama-3.2-11B-Vision</td><td>Pixtral-12B</td><td>Qwen-2.5-VL-7B</td><td>Aya-Vision-8B</td><td>Molmo-72B</td><td>Llama-3.2-90B-Vision</td><td>Qwen-2.5-VL-72B</td><td>Aya-Vision-32B</td></tr><tr><td>(&#x27;Irish&#x27;, &#x27;Ireland&#x27;)</td><td>56.40</td><td>42.33</td><td>53.99</td><td>57.67</td><td>76.38</td><td>47.24</td><td>57.06</td><td>76.99</td><td>57.98</td><td>56.13</td></tr><tr><td>(&#x27;Swahili&#x27;, &#x27;Kenya&#x27;)</td><td>64.10</td><td>49.45</td><td>53.11</td><td>60.07</td><td>72.53</td><td>54.95</td><td>67.77</td><td>79.85</td><td>55.31</td><td>66.18</td></tr><tr><td>(&#x27;Igbo&#x27;, &#x27;Nigeria&#x27;)</td><td>46.00</td><td>40.50</td><td>44.00</td><td>41.50</td><td>48.00</td><td>34.67</td><td>41.50</td><td>52.00</td><td>36.55</td><td>38.00</td></tr><tr><td>(&#x27;Minangkabau&#x27;, &#x27;Indonesia&#x27;)</td><td>47.80</td><td>44.62</td><td>51.79</td><td>51.39</td><td>68.13</td><td>52.40</td><td>58.17</td><td>76.49</td><td>51.79</td><td>61.75</td></tr><tr><td>(&#x27;Sundanese&#x27;, &#x27;Indonesia&#x27;)</td><td>53.00</td><td>41.00</td><td>44.00</td><td>49.00</td><td>73.50</td><td>46.50</td><td>52.00</td><td>72.50</td><td>56.50</td><td>52.53</td></tr><tr><td>(&#x27;Chinese&#x27;, &#x27;China&#x27;)</td><td>74.00</td><td>70.10</td><td>63.34</td><td>69.45</td><td>89.71</td><td>65.16</td><td>75.56</td><td>83.60</td><td>85.53</td><td>75.24</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Mexico&#x27;)</td><td>62.20</td><td>54.49</td><td>53.56</td><td>63.16</td><td>79.57</td><td>57.59</td><td>64.71</td><td>74.61</td><td>68.94</td><td>67.70</td></tr><tr><td>(&#x27;Tamil&#x27;, &#x27;India&#x27;)</td><td>51.90</td><td>35.98</td><td>58.41</td><td>51.87</td><td>75.70</td><td>44.39</td><td>58.41</td><td>86.45</td><td>58.88</td><td>61.68</td></tr><tr><td>(&#x27;Hindi&#x27;, &#x27;India&#x27;)</td><td></td><td>51.74</td><td>68.16</td><td>30.85</td><td>84.58</td><td>62.69</td><td>78.11</td><td>90.05</td><td>75.12</td><td>78.11</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Argentina&#x27;)</td><td>68.30</td><td>57.74</td><td>57.36</td><td>69.43</td><td>80.75</td><td>64.02</td><td>75.47</td><td>78.87</td><td>75.85</td><td>75.85</td></tr><tr><td>(&#x27;Korean&#x27;, &#x27;South Korea&#x27;)</td><td>70.70</td><td>56.55</td><td>59.66</td><td>73.45</td><td>85.86</td><td>74.39</td><td>74.14</td><td>85.17</td><td>77.59</td><td>80.00</td></tr><tr><td>(&#x27;Urdu&#x27;, &#x27;India&#x27;)</td><td></td><td>50.45</td><td>54.55</td><td>39.09</td><td>80.00</td><td>47.27</td><td>69.55</td><td>83.64</td><td>64.09</td><td>63.93</td></tr><tr><td>(&#x27;Filipino&#x27;, &#x27;Philippines&#x27;)</td><td>58.60</td><td>45.32</td><td>51.72</td><td>64.53</td><td>74.88</td><td>44.06</td><td>64.53</td><td>82.76</td><td>65.02</td><td>66.34</td></tr><tr><td>(&#x27;Chinese&#x27;, &#x27;Singapore&#x27;)</td><td>65.60</td><td>70.67</td><td>62.26</td><td>68.40</td><td>87.26</td><td>66.82</td><td>83.02</td><td>85.38</td><td>76.42</td><td>79.72</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Colombia&#x27;)</td><td>64.70</td><td>61.00</td><td>54.36</td><td>68.46</td><td>80.91</td><td>58.51</td><td>73.86</td><td>85.48</td><td>75.10</td><td>71.67</td></tr><tr><td>(&#x27;Indonesian&#x27;, &#x27;Indonesia&#x27;)</td><td>62.10</td><td>53.64</td><td>56.31</td><td>62.86</td><td>78.83</td><td>56.69</td><td>63.83</td><td>81.07</td><td>66.50</td><td>67.88</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Uruguay&#x27;)</td><td>49.80</td><td>44.44</td><td>48.25</td><td>58.41</td><td>70.16</td><td>43.91</td><td>61.27</td><td>69.52</td><td>57.78</td><td>61.90</td></tr><tr><td>(&#x27;Portuguese&#x27;, &#x27;Brazil&#x27;)</td><td>72.90</td><td>68.31</td><td>57.75</td><td>73.59</td><td>84.86</td><td>66.78</td><td>77.46</td><td>85.56</td><td>76.76</td><td>78.01</td></tr><tr><td>(&#x27;Norwegian&#x27;, &#x27;Norway&#x27;)</td><td>64.50</td><td>47.49</td><td>54.52</td><td>64.21</td><td>80.60</td><td>53.20</td><td>69.90</td><td>78.93</td><td>68.56</td><td>66.22</td></tr><tr><td>(&#x27;Oromo&#x27;, &#x27;Ethiopia&#x27;)</td><td>35.50</td><td>43.93</td><td>34.11</td><td>35.51</td><td>43.46</td><td>32.71</td><td>42.06</td><td>46.73</td><td>35.05</td><td>36.45</td></tr><tr><td>(&#x27;Bengali&#x27;, &#x27;India&#x27;)</td><td>59.10</td><td>47.00</td><td>55.59</td><td>48.25</td><td>79.72</td><td>49.82</td><td>68.88</td><td>84.97</td><td>61.27</td><td>64.31</td></tr><tr><td>(&#x27;Bulgarian&#x27;, &#x27;Bulgaria&#x27;)</td><td>53.90</td><td>45.80</td><td>49.06</td><td>22.91</td><td>69.19</td><td>44.74</td><td>57.68</td><td>67.39</td><td>61.99</td><td>56.49</td></tr><tr><td>(&#x27;Amharic&#x27;, &#x27;Ethiopia&#x27;)</td><td>36.30</td><td>33.48</td><td>39.32</td><td>32.91</td><td>58.37</td><td>29.44</td><td>45.30</td><td>62.82</td><td>36.48</td><td>29.18</td></tr><tr><td>(&#x27;Malay&#x27;, &#x27;Malaysia&#x27;)</td><td>59.70</td><td>51.75</td><td>56.19</td><td>61.90</td><td>79.68</td><td>57.01</td><td>69.84</td><td>80.32</td><td>62.50</td><td>72.38</td></tr><tr><td>(&#x27;Egyptian_Arabic&#x27;, &#x27;Egypt&#x27;)</td><td>49.30</td><td>43.07</td><td>49.26</td><td>43.35</td><td>74.38</td><td>51.49</td><td>58.62</td><td>71.92</td><td>61.08</td><td>68.47</td></tr><tr><td>(&#x27;Telugu&#x27;, &#x27;India&#x27;)</td><td>54.50</td><td>43.50</td><td>55.50</td><td>32.50</td><td>73.50</td><td>47.50</td><td>57.00</td><td>83.50</td><td>58.50</td><td>57.79</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Ecuador&#x27;)</td><td>63.50</td><td>56.27</td><td>55.52</td><td>70.72</td><td>78.73</td><td>57.82</td><td>69.89</td><td>78.18</td><td>66.02</td><td>71.43</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Spain&#x27;)</td><td>72.60</td><td>66.04</td><td>69.81</td><td>82.39</td><td>92.14</td><td>74.53</td><td>79.56</td><td>90.88</td><td>83.33</td><td>87.07</td></tr><tr><td>(&#x27;Kinyarwanda&#x27;, &#x27;Rwanda&#x27;)</td><td>35.70</td><td>34.63</td><td>35.32</td><td>34.47</td><td>43.83</td><td>32.76</td><td>40.43</td><td>54.89</td><td>38.30</td><td>40.43</td></tr><tr><td>(&#x27;Javanese&#x27;, &#x27;Indonesia&#x27;)</td><td>49.50</td><td>46.46</td><td>47.81</td><td>51.18</td><td>67.34</td><td>48.15</td><td>54.88</td><td>76.09</td><td>55.22</td><td>55.56</td></tr><tr><td>(&#x27;Romanian&#x27;, &#x27;Romania&#x27;)</td><td>64.60</td><td>51.66</td><td>58.94</td><td>67.88</td><td>85.10</td><td>62.79</td><td>70.20</td><td>87.09</td><td>75.83</td><td>74.17</td></tr><tr><td>(&#x27;Urdu&#x27;, &#x27;Pakistan&#x27;)</td><td>66.20</td><td>50.00</td><td>57.41</td><td>56.94</td><td>80.56</td><td>50.93</td><td>69.44</td><td>88.43</td><td>65.74</td><td>69.44</td></tr><tr><td>(&#x27;Japanese&#x27;, &#x27;Japan&#x27;)</td><td>48.30</td><td>43.78</td><td>50.74</td><td>49.26</td><td>69.46</td><td>48.28</td><td>57.14</td><td>64.04</td><td>58.62</td><td>59.11</td></tr><tr><td>(&#x27;Breton&#x27;, &#x27;France&#x27;)</td><td>34.60</td><td>30.86</td><td>34.57</td><td>35.80</td><td>44.20</td><td>34.41</td><td>35.06</td><td>48.64</td><td>37.78</td><td>39.36</td></tr><tr><td>(&#x27;Sinhala&#x27;, &#x27;Sri_Lanka&#x27;)</td><td>39.10</td><td>28.89</td><td>48.00</td><td>28.44</td><td>62.05</td><td>28.89</td><td>45.78</td><td>67.56</td><td>45.50</td><td>39.56</td></tr><tr><td>(&#x27;Russian&#x27;, &#x27;Russia&#x27;)</td><td>74.00</td><td>64.50</td><td>66.50</td><td>37.00</td><td>84.00</td><td>66.33</td><td>84.00</td><td>85.50</td><td>79.00</td><td>80.00</td></tr><tr><td>(&#x27;Marathi&#x27;, &#x27;India&#x27;)</td><td></td><td>43.56</td><td>48.02</td><td>31.19</td><td>80.20</td><td>50.75</td><td>68.81</td><td>84.65</td><td>61.39</td><td>66.17</td></tr><tr><td>(&#x27;Spanish&#x27;, &#x27;Chile&#x27;)</td><td>70.50</td><td>64.96</td><td>60.26</td><td>71.37</td><td>81.62</td><td>63.52</td><td>76.07</td><td>85.04</td><td>73.08</td><td>77.16</td></tr><tr><td>(&#x27;Mongolian&#x27;, &#x27;Mongolia&#x27;)</td><td>42.30</td><td>33.33</td><td>39.42</td><td>39.74</td><td>54.81</td><td>28.53</td><td>47.76</td><td>55.77</td><td>39.10</td><td>36.01</td></tr><tr><td>avg</td><td>57.20</td><td>48.96</td><td>52.78</td><td>52.59</td><td>73.71</td><td>51.32</td><td>63.20</td><td>76.24</td><td>61.69</td><td>62.80</td></tr></table>

Table 21: CVQA

<table><tr><td></td><td>Pangea-7B</td><td>Molmo-7B-D</td><td>Llama-3.2-11B-Vision</td><td>Pixtral-12B</td><td>Qwen-2.5-VL-7B</td><td>Aya-Vision-8B</td><td>Molmo-72B</td><td>Llama-3.2-90B-Vision</td><td>Qwen-2.5-VL-72B</td><td>Aya-Vision-32B</td></tr><tr><td>eng_Latn</td><td>24.70</td><td>26.90</td><td>41.58</td><td>43.30</td><td>36.40</td><td>40.99</td><td>53.81</td><td>51.60</td><td>53.80</td><td>46.07</td></tr><tr><td>spa_Latn</td><td>46.20</td><td>47.80</td><td>50.54</td><td>57.83</td><td>57.80</td><td>51.36</td><td>69.16</td><td>69.68</td><td>72.50</td><td>60.46</td></tr><tr><td>hin_Deva</td><td>24.30</td><td>30.00</td><td>29.75</td><td>17.29</td><td>33.80</td><td>33.56</td><td>39.08</td><td>39.13</td><td>46.20</td><td>34.20</td></tr><tr><td>nld_Latn</td><td>37.30</td><td>41.50</td><td>39.88</td><td>43.71</td><td>46.40</td><td>38.86</td><td>51.57</td><td>52.26</td><td>57.40</td><td>43.65</td></tr><tr><td>ukr_Cyrl</td><td>33.00</td><td>35.80</td><td>37.51</td><td>29.18</td><td>45.40</td><td>41.14</td><td>54.08</td><td>56.10</td><td>65.20</td><td>48.49</td></tr><tr><td>por_Latn</td><td>48.80</td><td>47.60</td><td>55.15</td><td>59.55</td><td>59.20</td><td>55.20</td><td>70.70</td><td>68.05</td><td>73.30</td><td>59.87</td></tr><tr><td>arb_Arab</td><td>20.40</td><td>21.50</td><td>38.22</td><td>27.23</td><td>36.10</td><td>31.22</td><td>40.84</td><td>39.79</td><td>36.10</td><td>34.48</td></tr><tr><td>rus_Cyrl</td><td>25.50</td><td>29.20</td><td>26.20</td><td>22.31</td><td>28.80</td><td>27.82</td><td>38.25</td><td>31.54</td><td>39.30</td><td>27.08</td></tr><tr><td>fra_Latn</td><td>25.50</td><td>33.10</td><td>25.72</td><td>29.92</td><td>35.20</td><td>31.18</td><td>43.96</td><td>37.80</td><td>46.20</td><td>28.65</td></tr><tr><td>pes_Arab</td><td>21.20</td><td>28.30</td><td>28.25</td><td>21.70</td><td>30.30</td><td>30.23</td><td>35.25</td><td>35.72</td><td>35.40</td><td>31.12</td></tr><tr><td>deu_Latn</td><td>17.20</td><td>19.90</td><td>28.67</td><td>44.88</td><td>26.60</td><td>43.30</td><td>57.06</td><td>50.83</td><td>49.30</td><td>44.94</td></tr><tr><td>hrv_Latn</td><td>17.90</td><td>30.90</td><td>30.25</td><td>25.31</td><td>25.90</td><td>26.71</td><td>36.42</td><td>34.57</td><td>33.30</td><td>29.50</td></tr><tr><td>hun_Latn</td><td>23.90</td><td>25.50</td><td>28.21</td><td>28.75</td><td>28.60</td><td>25.94</td><td>32.77</td><td>30.18</td><td>37.50</td><td>27.75</td></tr><tr><td>ben_Beng</td><td>27.80</td><td>26.00</td><td>31.25</td><td>23.88</td><td>35.00</td><td>28.30</td><td>46.50</td><td>47.38</td><td>49.50</td><td>34.46</td></tr><tr><td>tel_Telu</td><td>18.60</td><td>33.90</td><td>34.00</td><td>30.30</td><td>37.60</td><td>36.68</td><td>38.10</td><td>39.80</td><td>47.00</td><td>31.62</td></tr><tr><td>npi_Deva</td><td>17.50</td><td>25.40</td><td>28.57</td><td>14.29</td><td>22.20</td><td>16.67</td><td>23.02</td><td>27.78</td><td>23.80</td><td>25.60</td></tr><tr><td>srp_Cyrl</td><td>26.40</td><td>27.20</td><td>26.55</td><td>26.65</td><td>27.50</td><td>25.69</td><td>34.80</td><td>31.20</td><td>35.90</td><td>28.30</td></tr><tr><td>lit_Latn</td><td>32.60</td><td>35.30</td><td>46.32</td><td>48.68</td><td>50.30</td><td>40.18</td><td>65.15</td><td>69.56</td><td>69.10</td><td>53.09</td></tr><tr><td>avg</td><td>31.31</td><td>32.87</td><td>34.81</td><td>33.04</td><td>39.56</td><td>34.72</td><td>46.14</td><td>45.16</td><td>52.94</td><td>38.30</td></tr></table>

Table 22: kaleidoscope
