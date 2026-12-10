---
id: google:translategemma-technical-report
title: TranslateGemma Technical Report
source_url: https://arxiv.org/abs/2601.09012
source_sha256: ef250166bd0b2249b43b4438aea93fa135e2d19a30c22d37e5a382d5d12e969b
ocr_sha256: e42b466f1abd66e57122d52165e91612a06d1a6236bea2ff1d96502be6f580f0
---

# TranslateGemma Technical Report

Google Translate Research Team

We present TranslateGemma, a suite of open machine translation models based on the Gemma 3 foundation models. To enhance the inherent multilingual capabilities of Gemma 3 for the translation task, we employ a two-stage fine-tuning process. First, supervised fine-tuning is performed using a rich mixture of high-quality large-scale synthetic parallel data generated via state-of-the-art models and human-translated parallel data. This is followed by a reinforcement learning phase, where we optimize translation quality using an ensemble of reward models, including MetricX-QE and AutoMQM, targeting translation quality. We demonstrate the effectiveness of TranslateGemma with human evaluation on the WMT25 test set across 10 language pairs and with automatic evaluation on the WMT24++ benchmark across 55 language pairs. Automatic metrics show consistent and substantial gains over the baseline Gemma 3 models across all sizes. Notably, smaller TranslateGemma models often achieve performance comparable to larger baseline models, offering improved efficiency. We also show that TranslateGemma models retain strong multimodal capabilities, with enhanced performance on the Vistra image translation benchmark. The release of the open TranslateGemma models aims to provide the research community with powerful and adaptable tools for machine translation.

## 1 Introduction

In an increasingly interconnected world, machine translation (MT) plays a pivotal role in bridging language barriers, facilitating global communication, and democratizing access to information. The development of large language models (LLMs) has significantly advanced the state-of-the-art in MT. However, progress is greatly benefitted by the availability of strong, open models that allow for transparency, reproducibility, and community-driven innovation.

To this end, we present TranslateGemma, an open variant of the Gemma 3 foundation model (Gemma Team, 2025), specifically enhanced for machine translation. While Gemma 3 is already a potent multilingual LLM, TranslateGemma has been further refined to deliver superior translation quality. This improvement is achieved through a two-stage process: Supervised Fine-tuning (SFT) on a diverse corpus of parallel data (Section 3) and Reinforcement Learning (RL) from human and model-based feedback (Section 4).

Our SFT approach leverages a blend of human-translated and synthetically-generated parallel texts, carefully curated to improve translation quality without compromising the model's general capabilities. The RL phase employs a combination of reward models designed to optimize translation quality. We demonstrate the efficacy of TranslateGemma on the WMT25 and WMT24++ datasets, showing substantial gains across 55 language pairs.

Furthermore, TranslateGemma retains the inherent multimodal capabilities of the original Gemma 3 model. Our experiments on the Vistra corpus (Salesky et al., 2024) indicate that the enhancements in text translation also positively impact image translation performance, showcasing the model's versatility. We believe the release of TranslateGemma will provide a valuable resource for researchers and practitioners in the field of machine translation.

## 2 Training data

We use two types of data for the training of the models, most of it shared between the SFT and RL phases.

### 2.1 Synthetic Gemini-Generated Translation Data

Our goal is to generate high-quality synthetic data for each language, as this has been shown to greatly improve translation quality (Finkelstein et al., 2024). As the source of monolingual data we use the MADLAD-400 corpus (Kudugunta et al., 2023).

We aim to produce up to 10K synthetic examples per language pair. In order to select the source sentences that potentially benefit more from the synthetic data generation, we first bucket the original segments by length. We then sample each bucket to obtain 1 million source segments for each language pair we wish to generate synthetic data for. We then run a preliminary filtering step across these source segments where we take 2 samples from Gemini 2.5 Flash, once using greedy decoding and once sampled with a temperature of 1.0 and compare their scores according to MetricX 24-QE (Juraska et al., 2024). We select the sources where the sample achieves the largest improvement over the greedy decoding. The intuition behind this source filtering approach is that we wish to select sources that will benefit the most from 128-sample QE decoding, so we use 2 samples as a low-cost approximation.

After this selection process, for each of the sources for each language pair we generate 128 samples from Gemini 2.5 Flash and then apply a MetricX 24-QE filter to select the best-performing examples. We generate translations of two distinct lengths this way: individual sentences and text blobs of up to 512 tokens. This way we aim to support both translations of individual segments as well as longer texts. For generating these translations we used the same prompt as we used for further training (see Section 5.2). In order to avoid formatting issues or erroneous translations, we apply an additional formatting filtering step, again based on Gemini 2.5 Flash. This methodology was applied for all language pairs that are covered by WMT24++ (Deutsch et al., 2025) plus an additional set of 30 language pairs that are specified in Appendix B.

### 2.2 Human-Generated Translation Data

To increase the diversity and script coverage of the data we also include data for additional lower-resource languages. For these languages, we opt to use human-generated parallel data instead.

This data comes from the SMOL (Caswell et al., 2025) and GATITOS (Jones et al., 2023) datasets. SMOL covers 123 languages and GATITOS covers 170.

### 2.3 Language distribution

The final proportion of languages for the SFT and RL phases can be found in Figure 1. For RL we used the same translation data as for SFT, except for GATITOS and SMOL that were used in SFT only. We provide the full list of languages that were included in training in Appendix C.

### 2.4 Generic Instruction-Following Data

Our SFT mixture also includes 30% generic instruction-following data from the original Gemma 3 mixture. The purpose of including this data is to prevent the model from overfitting to the translation task and to maintain generic instruction-following capabilities.

## 3 Supervised Fine-Tuning

For supervised fine-tuning (SFT), we begin with the released Gemma 3 27B, 12B and 4B checkpoints. We use parallel data including both human-generated texts as well as synthetic data generated by Gemini (Gemini Team, 2025), as described in Section 2. In addition we use generic instruction-following data. We use the Kauldron SFT tooling $^{1}$ to fine-tune the Gemma 3 checkpoints. For fine-tuning we use the AdaFactor optimizer (Shazeer and Stern, 2018) with a learning rate of 0.0001 and a batch size of 64, running for 200k steps. We update all model parameters, but freeze the embedding parameters, as preliminary experiments indicated this helped with translation performance for languages and scripts not covered in the SFT data mix.

## 4 Reinforcement Learning

We performed reinforcement learning on top of the SFT checkpoint, using an ensemble of metrics$^{1}$ as reward models, to further boost translation quality.

$^{1}$https://kauldron.readthedocs.io/en/latest/

![](images/6c4d93ae260ef40bf140e184ca4c95c23d93871034398ee030bc5541386c75e7.webp)  
(a) SFT data mixture.

![](images/d8e5f49b2613f78b7a2a79a874faf2530b73d72d8dd72dafffe3c7a00d63a2bc.webp)  
(b) RL data mixture.  
Figure 1 | Language distribution in the TranslateGemma data mixtures measured as model tokens.

We used the following metrics as reward models during RL:

\- MetricX-24-XXL-QE (Juraska et al., 2024), a learned, regression-based translation metric producing a floating point score between 0 (best) and 25 (worst), matching the standard Multidimensional Quality Metrics (MQM) score range (Freitag et al., 2021). MetricX scores were linearly rescaled, using 5.0 – score, when computing rewards, so that higher scores indicate better quality. Although MetricX can take source, reference, and hypothesis as input, we used it as a QE metric by passing in an empty reference.

\- Gemma-AutoMQM-QE, a finetuned AutoMQM model (Fernandes et al., 2023). This model was initialized from the Gemma 3-27B-IT checkpoint (Gemma Team, 2025), and was trained on MQM ratings data from WMT 2020 - WMT 2023 (Freitag et al., 2021; Lommel et al., 2014). Default MQM weights (Freitag et al., 2021) were used in computing (token-level) rewards from AutoMQM outputs. As with MetricX, it ignores the reference translation.

\- ChrF (Popović, 2015), a lexical overlap-based translation metric. This was the only reward model for which the (synthetic) references were used. ChrF scores were scaled by a factor of two to be on approximately the same scale as the other rewards.

\- Naturalness Autorater developed in-house, using the base RL policy model as a prompted LLM-as-a-Judge. As with AutoMQM, this Autorater elicited span-level annotations. This Autorater was instructed to penalize spans in the machine-translated text which did not sound like they were produced by a native speaker (conditioned on the naturalness errors in the output not stemming from an unnatural source input).

\- Generalist reward model covering many tasks, including reasoning, instruction following, and multilingual abilities, adapted from the general Gemma 3 post-training setup (Gemma Team, 2025).

We used RL algorithms extended to support token-level advantages, which were added to the advantages computed from sequence-level rewards. This allowed us to use fine-grained, span-level reward signals from AutoMQM and the Naturalness Autorater directly, for improved credit assignment and training efficiency in the spirit of Ramos et al. (2025). See Figure 2 for an illustration of how MetricX and AutoMQM rewards were (additively) combined during advantage computation. The combined advantages were then batch-normalized.

## 5 Automatic Evaluation

### 5.1 Text translation

We evaluate TranslateGemma using MetricX 24 (Juraska et al., 2024) and COMET22 (Rei et al.,

![](images/b06c9f29b3c67db8ee7d29d8ddd880718d7d95d469148dc43de67f8c440a4988.webp)  
Figure 2 | Illustration of how sequence-level and token-level rewards are additively combined during advantage computation in RL. Note that advantage is computed from sequence-level rewards as 'reward-to-go', meaning that rewards are broadcast uniformly to every token.

Table 1 | Automatic evaluation results using MetricX and COMET22 (C22) on WMT24 $^{++}$.

<table><tr><td>Size</td><td>System</td><td>MetricX↓</td><td>C22↑</td></tr><tr><td rowspan="2">27B</td><td>Gemma 3</td><td>4.04</td><td>83.1</td></tr><tr><td>TranslateGemma</td><td>3.09</td><td>84.4</td></tr><tr><td rowspan="2">12B</td><td>Gemma 3</td><td>4.86</td><td>81.6</td></tr><tr><td>TranslateGemma</td><td>3.60</td><td>83.5</td></tr><tr><td rowspan="2">4B</td><td>Gemma 3</td><td>6.97</td><td>77.2</td></tr><tr><td>TranslateGemma</td><td>5.32</td><td>80.1</td></tr></table>

2022). The TranslateGemma models consistently show improved translation quality compared to the baseline Gemma 3 models across all evaluated sizes and metrics, as detailed in Table 1.

For the 27B parameter model, the TranslateGemma version attains an average MetricX score of 3.09, a substantial reduction from the baseline Gemma 3's score of 4.04. This represents a relative decrease of approximately $23.5\%$, signaling a marked increase in translation fidelity. Similar trends are observed for the other model sizes. The 12B TranslateGemma model achieves a MetricX of 3.60, down from 4.86 for the base line (a 25.9% reduction), while the 4B TranslateGemma model scores 5.32, compared to 6.97 for the baseline (a 23.6% reduction).

COMET22 confirms the trend of improvements for the TranslateGemma model. In addition, this shows that improvements carry over to metrics not explicitly optimized for in the RL phase. For instance, the 12B TranslateGemma model shows a score of 83.5, up from 81.6. The 4B TranslateGemma model exhibits even larger increases, with COMET22 rising from 77.2 to 80.1.

The effect of model scale on performance is also apparent. As expected, larger models tend to produce better translations within both the baseline and TranslateGemma series. However, the enhancements brought by the TranslateGemma fine-tuning are such that smaller TranslateGemma models can achieve performance levels comparable to or even exceeding those of larger baseline models. Notably, the 12B TranslateGemma model surpasses the performance of the larger 27B baseline Gemma 3 model. Similarly, the 4B TranslateGemma model achieves comparable results to the 12B baseline Gemma 3 model. This efficiency gain allows for high-quality translation with reduced computational resources.

A more granular analysis of MetricX scores for each of the 55 language pairs, presented in Appendix A, reveals that the improvements of TranslateGemma are consistent across all 55 language pairs evaluated. Some example improvements for specific languages are

\- English to German: 1.63 down to 1.19,

\- English to Spanish: 2.54 down to 1.88,

\- English to Hebrew: 3.90 down to 2.72,

\- English to Swahili: 5.92 down to 4.45,

\- English to Lithuanian: 6.01 down to 4.39,

\- English to Estonian: 6.40 down to 4.61 and

\- English to Icelandic: 8.31 down to 5.69.

These examples highlight the model's improved ability to handle a diverse range of languages, both for high-resource languages (e.g. German, English) as well as low-resource ones (e.g. Icelandic, Swahili).

We also hypothesize that the 27B model, with its higher capacity, will have benefited more from the vast amount of languages seen during the SFT phase (detailed in Appendix C), although we do not have direct experimental confirmation of this.

### 5.2 Prompting the Model

The model has been trained using the prompt shown in Figure 3, which is also the prompt we used in our evaluations. We recommend using the same prompt for producing new translations. Tools for automatically wrapping the text with it are provided in the model repository.

### 5.3 Image Translation

We used the Vistra benchmark (Salesky et al., 2024) to assess whether the models retained their ability to translate text within images after our additional training steps. Note that no multimodal training data was used in the SFT or RL steps reported in this work. In order to simplify the evaluation protocol, we selected only images that, according to the reference, contained a single instance of text. This resulted in a set of 264 images. An example is shown in Figure 4. The input to the model was just the image together with a prompt asking it to translate the text in it. $^{2}$ In particular, we did not include any other information about the text, like its location in the image or a previous OCR pass.

$^{2}$The model release also includes an interface for image translation, similar to the one for text translation.

Table 2 | Automatic evaluation results using MetricX and COMET22 (C22) for image translation performance, on the Vistra corpus. The scores are the average of translating from English into German, Spanish, Russian and Chinese.

<table><tr><td>Size</td><td>System</td><td>MetricX↓</td><td>C22↑</td></tr><tr><td rowspan="2">27B</td><td>Gemma 3</td><td>2.03</td><td>76.1</td></tr><tr><td>TranslateGemma</td><td>1.58</td><td>77.7</td></tr><tr><td rowspan="2">12B</td><td>Gemma 3</td><td>2.33</td><td>74.9</td></tr><tr><td>TranslateGemma</td><td>2.08</td><td>72.8</td></tr><tr><td rowspan="2">4B</td><td>Gemma 3</td><td>2.60</td><td>69.1</td></tr><tr><td>TranslateGemma</td><td>2.58</td><td>70.7</td></tr></table>

The results, presented in Table 2, show that TranslateGemma retains the image processing capabilities of the base Gemma 3 models. The improvements in translation quality attained by TranslateGemma carry over for this task, with the exception of the 12B model measured in COMET22. We see MetricX score improvements of nearly 0.5 points in the case of the 27B model, or 0.25 for the 12B model.

The smaller 4B model obtains only small improvements when compared to the baseline, probably due to its limited capacity.

## 6 Human Evaluation

We conduct an additional human evaluation on a limited set of language directions to measure TranslateGemma's translation performance. We do so using MQM (Freitag et al., 2021; Lommel et al., 2014), a human evaluation framework where professional translators highlight error spans in translations, with document context, assigning a severity and category to each, with a score being automatically derived by counting the errors with a weighting scheme. We collected the annotations using the open-source Anthea tool. $^{3}$ We evaluate the models in 10 language pairs, from 3 distinct source languages:

<table><tr><td>You are a professional {source_lang} ({src_lang_code}) to {target_lang}({tgt_lang_code}) translator. Your goal is to accurately convey the meaning and nuances of the original {source_lang} text while adhering to {target_lang} grammar, vocabulary, and cultural sensitivities. Produce only the {target_lang} translation, without any additional explanations or commentary. Please translate the following {source_lang} text into {target_lang}: \n\n\n{text}</td></tr></table>

Figure 3 | Preferred prompt when using the model. source\_lang refers to the source language name, e.g. English, src\_lang\_code to the source language code, e.g. en-US, target\_lang to the target language, e.g. German, and tgt\_lang\_code to the target language code, i.e. de-DE.  
![](images/4ca427daef9a61c85099be07809e56f2951236200f81cb1e3d5a583205e6e7ea.webp)  
Figure 4 | Example of the pictures included in the Vistra benchmark.

\- English to German

\- English to Chinese (Simplified)

\- English to Italian

• English to Serbian (Cyrillic)

\- English to Korean

• English to Swahili (Kenyan)

\- English to Marathi

• Czech to Ukrainian

\- Czech to German

\- Japanese to English

We selected this set to have a mix of high- and low-resource languages, in addition to having different language families and writing systems. The source data is all taken from the WMT25 translation task, using the literary, news, and social domains. For all language pairs, we evaluated TranslateGemma 12B and 27B, as well as Gemma 3 27B.

To avoid issues with rater fatigue, each document in the dataset was truncated at paragraph boundaries to have no more than 12 source sentences, skipping documents with more than 12 sentences in the first paragraph. However, for the literary domain, where each document is an entire book chapter, documents were split into “chunks” of 1 or more paragraphs up to the 12-sentence limit, with each chunk being human-evaluated in isolation. Following Riley et al. (2024), we used a “pseudo-SxS” rater assignment, where all system outputs for a particular source document were evaluated by the same rater.

The results can be found in Table 3. For most language pairs, the human evaluation confirms the trend we see on the automatic metrics, with TranslateGemma clearly outperforming Gemma 3. There are two exceptions: when the target language is German, where both models are on par, and Japanese→English where TranslateGemma actually suffers a regression. Looking into the error categorization, we found that this is due to mistranslation of named entities, while other error categories did improve.

The improvements for TranslateGemma are especially relevant for low-resource language pairs. E.g. for English to Marathi we obtain an improvement of 1.6 points, or 1.0 for English to Swahili or

Table 3 | MQM results of the human evaluation for TranslateGemma and Gemma 3. Lower scores are better.

<table><tr><td rowspan="2">Language Pair</td><td colspan="2">TranslateGemma</td><td>Gemma 3</td></tr><tr><td>27B</td><td>12B</td><td>27B</td></tr><tr><td>English→Italian</td><td>1.8</td><td>2.0</td><td>2.5</td></tr><tr><td>English→German</td><td>2.3</td><td>3.2</td><td>2.2</td></tr><tr><td>English→Marathi</td><td>3.1</td><td>4.6</td><td>4.7</td></tr><tr><td>English→Korean</td><td>3.1</td><td>4.6</td><td>3.8</td></tr><tr><td>English→Swahili</td><td>4.2</td><td>5.2</td><td>5.2</td></tr><tr><td>Czech→Ukrainian</td><td>5.3</td><td>8.5</td><td>6.3</td></tr><tr><td>English→Chinese</td><td>6.3</td><td>8.4</td><td>7.4</td></tr><tr><td>English→Serbian</td><td>8.7</td><td>15.8</td><td>10.4</td></tr><tr><td>Czech→German</td><td>10.3</td><td>11.4</td><td>10.2</td></tr><tr><td>Japanese→English</td><td>13.4</td><td>15.7</td><td>11.6</td></tr></table>

Czech to Ukrainian. The human evaluation also confirms the performance difference between the 27B and 12B TranslateGemma models already demonstrated by the automatic metrics. That said, the 12B model still stays competitive with the bigger Gemma 3 model, especially for high-resource languages.

## 7 Conclusions

In this work, we introduced TranslateGemma, a series of open models based on Gemma 3, specifically enhanced for machine translation. Through a combination of supervised fine-tuning on diverse, high-quality parallel data—blending human and synthetic sources—and a novel reinforcement learning approach utilizing an ensemble of reward models, we have improved translation performance across a wide spectrum of languages and model sizes (4B, 12B, and 27B parameters).

Our automatic evaluations on the WMT24++ dataset, encompassing 55 language pairs, show consistent gains for TranslateGemma models over the baseline Gemma 3 models both in MetricX and COMET22. We observed a strong performance increase across various language types, including high-resource languages like German and Spanish, and lower-resource languages such as Icelandic or Swahili. A key finding is the enhanced efficiency of the TranslateGemma models, where smaller fine-tuned models often match or exceed the performance of larger baseline models, offering a better trade-off between quality and computational cost.

Furthermore, we have shown that TranslateGemma models retain the multimodal capabilities of the original Gemma 3. Experiments on the Vistra benchmark indicate that the improvements in text translation extend to the image translation task, particularly for the 12B and 27B models, without any specific multimodal fine-tuning.

The release of the TranslateGemma models contributes a valuable set of open-source tools for the machine translation community, fostering further research and application development. We believe these models will serve as a strong foundation for a variety of translation-related tasks and encourage their adoption and exploration.

## References

Isaac Caswell, Elizabeth Nielsen, Jiaming Luo, Colin Cherry, Geza Kovacs, Hadar Shemtov, Partha Talukdar, Dinesh Tewari, Baba Mamadi Diane, Djibrila Diane, Solo Farabado Cissé, Koulako Moussa Doumbouya, Edoardo Ferrante, Alessandro Guasoni, Christopher Homan, Mamadou K. Keita, Sudhamoy Deb-

Barma, Ali Kuzhuget, David Anugraha, Muhammad Ravi Shulthan Habibi, Sina Ahmadi, Anthony Munthali, Jonathan Mingfei Liu, and Jonathan Eng. 2025. SMOL: Professionally translated parallel data for 115 underrepresented languages. In Proceedings of the Tenth Conference on Machine Translation, pages 1103–1123, Suzhou, China. Association for Computational Linguistics.

Daniel Deutsch, Eleftheria Briakou, Isaac Rayburn Caswell, Mara Finkelstein, Rebecca Galor, Juraj Juraska, Geza Kovacs, Alison Lui, Ricardo Rei, Jason Riesa, Shruti Rijhwani, Parker Riley, Elizabeth Salesky, Firas Trabelsi, Stephanie Winkler, Biao Zhang, and Markus Freitag. 2025. WMT24++: Expanding the language coverage of WMT24 to 55 languages & dialects. In Findings of the Association for Computational Linguistics: ACL 2025, pages 12257–12284, Vienna, Austria. Association for Computational Linguistics.

Patrick Fernandes, Daniel Deutsch, Mara Finkelstein, Parker Riley, André Martins, Graham Neubig, Ankush Garg, Jonathan Clark, Markus Freitag, and Orhan Firat. 2023. The devil is in the errors: Leveraging large language models for fine-grained machine translation evaluation. In Proceedings of the Eighth Conference on Machine Translation, pages 1066–1083, Singapore. Association for Computational Linguistics.

Mara Finkelstein, David Vilar, and Markus Freitag. 2024. Introducing the NewsPaLM MBR and QE dataset: LLM-generated high-quality parallel data outperforms traditional web-crawled data. In Proceedings of the Ninth Conference on Machine Translation, pages 1355–1372, Miami, Florida, USA. Association for Computational Linguistics.

Markus Freitag, George Foster, David Grangier, Viresh Ratnakar, Qijun Tan, and Wolfgang Macherey. 2021. Experts, errors, and context: A large-scale study of human evaluation for machine translation. Transactions of the Association for Computational Linguistics, 9:1460–1474.

Gemini Team, Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen

Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. 2025. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities.

Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, Louis Rouillard, et al. 2025. Gemma 3 technical report.

Alexander Jones, Isaac Caswell, Orhan Firat, and Ishank Saxena. 2023. GATITOS: Using a new multilingual lexicon for low-resource machine translation. In Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pages 371–405, Singapore. Association for Computational Linguistics.

Juraj Juraska, Daniel Deutsch, Mara Finkelstein, and Markus Freitag. 2024. MetricX-24: The Google submission to the WMT 2024 metrics shared task. In Proceedings of the Ninth Conference on Machine Translation, pages 492–504, Miami, Florida, USA. Association for Computational Linguistics.

Sneha Kudugunta, Isaac Caswell, Biao Zhang, Xavier Garcia, Derrick Xin, Aditya Kusupati, Romi Stella, Ankur Bapna, and Orhan Firat. 2023. Madlad-400: A multilingual and document-level large audited dataset. Advances in Neural Information Processing Systems, 36:67284–67296.

Arle Richard Lommel, Aljoscha Burchardt, and Hans Uszkoreit. 2014. Multidimensional quality metrics (mqm): A framework for declaring and describing translation quality metrics. Tradumàtica: tecnologies de la traducció, (12):455–463.

Maja Popović. 2015. chrF: character n-gram F-score for automatic MT evaluation. In Proceedings of the Tenth Workshop on Statistical Machine Translation, pages 392–395, Lisbon, Portugal. Association for Computational Linguistics.

Miguel Moura Ramos, Tomás Almeida, Daniel Vareta, Filipe Azevedo, Sweta Agrawal, Patrick

Fernandes, and André F. T. Martins. 2025. Fine-grained reward optimization for machine translation using error severity mappings.

Ricardo Rei, José G. C. de Souza, Duarte Alves, Chrysoula Zerva, Ana C Farinha, Taisiya Glushkova, Alon Lavie, Luisa Coheur, and André F. T. Martins. 2022. COMET-22: Unbabel-IST 2022 submission for the metrics shared task. In Proceedings of the Seventh Conference on Machine Translation (WMT), pages 578–585, Abu Dhabi, United Arab Emirates (Hybrid). Association for Computational Linguistics.

Parker Riley, Daniel Deutsch, George Foster, Viresh Ratnakar, Ali Dabirmoghaddam, and Markus Freitag. 2024. Finding replicable human evaluations via stable ranking probability. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 4908–4919, Mexico City, Mexico. Association for Computational Linguistics.

Elizabeth Salesky, Philipp Koehn, and Matt Post. 2024. Benchmarking visually-situated translation of text in natural images. In Proceedings of the Ninth Conference on Machine Translation, pages 1167–1182, Miami, Florida, USA. Association for Computational Linguistics.

Noam Shazeer and Mitchell Stern. 2018. Adafactor: Adaptive learning rates with sublinear memory cost. In International Conference on Machine Learning, pages 4596–4604. PMLR.

## Contributions

## Core Contributors

Mara Finkelstein
Isaac Caswell
Tobias Domhan
Jan-Thorsten Peter
Juraj Juraska
Parker Riley
Daniel Deutsch
Geza Kovacs $^{*}$

$^{*}$Now at Anthropic.

## Lead

David Vilar
Markus Freitag

## Contributors

Cole Dilanni
Colin Cherry
Eleftheria Briakou
Elizabeth Nielsen
Jiaming Luo
Kat Black
Ryan Mullins
Sweta Agrawal
Wenda Xu

## Support

Erin Kats
Stephane Jaskiewicz

## A Automatic metrics per language

Table 4 | Comparison of performance of the TranslateGemma (GT) models with baseline Gemma models (G3) for each language pair in the WMT24++ set using MetricX.

<table><tr><td rowspan="2"></td><td colspan="3">TranslateGemma</td><td colspan="3">Gemma 3</td></tr><tr><td>27B</td><td>12B</td><td>4B</td><td>27B</td><td>12B</td><td>4B</td></tr><tr><td>en→ar_EG</td><td>2.54</td><td>2.78</td><td>3.57</td><td>3.32</td><td>3.70</td><td>4.60</td></tr><tr><td>en→ar_SA</td><td>2.42</td><td>2.66</td><td>3.43</td><td>3.19</td><td>3.64</td><td>4.49</td></tr><tr><td>en→bg_BG</td><td>2.80</td><td>3.25</td><td>4.30</td><td>3.90</td><td>4.47</td><td>5.81</td></tr><tr><td>en→bn_IN</td><td>1.88</td><td>2.12</td><td>2.92</td><td>2.56</td><td>2.87</td><td>3.86</td></tr><tr><td>en→ca_ES</td><td>3.18</td><td>3.58</td><td>5.20</td><td>4.07</td><td>4.89</td><td>6.97</td></tr><tr><td>en→cs_CZ</td><td>3.48</td><td>4.03</td><td>5.41</td><td>4.62</td><td>5.32</td><td>7.47</td></tr><tr><td>en→da_DK</td><td>2.11</td><td>2.45</td><td>3.25</td><td>3.00</td><td>3.36</td><td>4.40</td></tr><tr><td>en→de_DE</td><td>1.19</td><td>1.36</td><td>1.93</td><td>1.63</td><td>1.93</td><td>2.72</td></tr><tr><td>en→el_GR</td><td>2.57</td><td>3.34</td><td>4.66</td><td>3.73</td><td>4.34</td><td>6.31</td></tr><tr><td>en→es_MX</td><td>1.88</td><td>2.06</td><td>2.51</td><td>2.54</td><td>2.75</td><td>3.35</td></tr><tr><td>en→et_EE</td><td>4.61</td><td>6.15</td><td>11.03</td><td>6.40</td><td>8.89</td><td>14.78</td></tr><tr><td>en→fa_IR</td><td>1.99</td><td>2.28</td><td>3.34</td><td>2.98</td><td>3.41</td><td>4.77</td></tr><tr><td>en→fi_FI</td><td>3.19</td><td>3.77</td><td>5.68</td><td>4.19</td><td>5.11</td><td>7.54</td></tr><tr><td>en→fil_PH</td><td>2.98</td><td>3.17</td><td>4.20</td><td>3.62</td><td>4.03</td><td>5.22</td></tr><tr><td>en→fr_CA</td><td>2.21</td><td>2.37</td><td>2.92</td><td>2.78</td><td>2.97</td><td>3.76</td></tr><tr><td>en→fr_FR</td><td>2.19</td><td>2.44</td><td>2.97</td><td>2.78</td><td>3.01</td><td>3.90</td></tr><tr><td>en→gu_IN</td><td>4.69</td><td>4.93</td><td>6.32</td><td>5.27</td><td>5.79</td><td>7.67</td></tr><tr><td>en→he_IL</td><td>2.72</td><td>3.12</td><td>4.99</td><td>3.90</td><td>4.41</td><td>6.70</td></tr><tr><td>en→hi_IN</td><td>3.52</td><td>3.69</td><td>4.33</td><td>4.11</td><td>4.36</td><td>5.03</td></tr><tr><td>en→hr_HR</td><td>2.05</td><td>2.31</td><td>3.17</td><td>2.62</td><td>3.08</td><td>4.26</td></tr><tr><td>en→hu_HU</td><td>4.24</td><td>5.00</td><td>7.84</td><td>5.51</td><td>6.79</td><td>10.75</td></tr><tr><td>en→id_ID</td><td>2.07</td><td>2.17</td><td>2.63</td><td>2.72</td><td>2.84</td><td>3.27</td></tr><tr><td>en→is_IS</td><td>5.69</td><td>7.93</td><td>15.54</td><td>8.31</td><td>12.16</td><td>19.22</td></tr><tr><td>en→it_IT</td><td>1.88</td><td>2.17</td><td>2.64</td><td>2.60</td><td>2.84</td><td>3.60</td></tr><tr><td>en→ja_JP</td><td>3.53</td><td>3.82</td><td>4.44</td><td>4.11</td><td>4.30</td><td>5.09</td></tr><tr><td>en→kn_IN</td><td>4.18</td><td>4.78</td><td>7.11</td><td>5.09</td><td>6.82</td><td>10.48</td></tr><tr><td>en→ko_KR</td><td>2.81</td><td>2.97</td><td>3.93</td><td>3.43</td><td>3.79</td><td>4.72</td></tr><tr><td>en→lt_LT</td><td>4.39</td><td>5.41</td><td>9.58</td><td>6.01</td><td>7.71</td><td>13.39</td></tr><tr><td>en→lv_LV</td><td>5.69</td><td>7.22</td><td>12.12</td><td>7.55</td><td>9.90</td><td>15.75</td></tr><tr><td>en→ml_IN</td><td>3.64</td><td>4.30</td><td>7.33</td><td>4.77</td><td>6.84</td><td>11.89</td></tr><tr><td>en→mr_IN</td><td>3.17</td><td>3.47</td><td>4.30</td><td>4.11</td><td>4.60</td><td>5.64</td></tr><tr><td>en→nl_NL</td><td>1.67</td><td>2.01</td><td>2.84</td><td>2.48</td><td>2.82</td><td>3.87</td></tr><tr><td>en→no_NO</td><td>2.09</td><td>2.38</td><td>3.26</td><td>2.94</td><td>3.17</td><td>4.23</td></tr><tr><td>en→pa_IN</td><td>3.67</td><td>4.44</td><td>5.53</td><td>4.40</td><td>5.99</td><td>11.20</td></tr><tr><td>en→pl_PL</td><td>4.14</td><td>4.58</td><td>5.64</td><td>5.17</td><td>5.64</td><td>7.07</td></tr><tr><td>en→pt_BR</td><td>2.13</td><td>2.36</td><td>2.93</td><td>2.90</td><td>3.15</td><td>3.77</td></tr><tr><td>en→pt_PT</td><td>2.55</td><td>2.68</td><td>3.09</td><td>3.39</td><td>3.78</td><td>4.13</td></tr><tr><td>en→ro_RO</td><td>2.86</td><td>3.25</td><td>4.18</td><td>3.99</td><td>4.39</td><td>5.70</td></tr><tr><td>en→ru_RU</td><td>2.18</td><td>2.48</td><td>3.25</td><td>3.01</td><td>3.39</td><td>4.54</td></tr><tr><td>en→sk_SK</td><td>3.81</td><td>4.54</td><td>6.70</td><td>5.04</td><td>5.86</td><td>9.17</td></tr><tr><td>en→sl_SI</td><td>3.55</td><td>4.24</td><td>7.12</td><td>4.56</td><td>5.73</td><td>9.39</td></tr><tr><td>en→sr_RS</td><td>2.78</td><td>2.68</td><td>5.66</td><td>3.75</td><td>3.76</td><td>6.94</td></tr><tr><td>en→sv_SE</td><td>2.00</td><td>2.31</td><td>3.14</td><td>2.73</td><td>3.06</td><td>4.14</td></tr><tr><td>en→sw_KE</td><td>4.45</td><td>5.36</td><td>10.65</td><td>5.92</td><td>7.90</td><td>14.05</td></tr><tr><td>en→sw_TZ</td><td>4.30</td><td>5.25</td><td>10.30</td><td>5.73</td><td>7.85</td><td>13.89</td></tr><tr><td>en→ta_IN</td><td>2.87</td><td>2.98</td><td>3.90</td><td>3.53</td><td>3.83</td><td>5.04</td></tr><tr><td>en→te_IN</td><td>3.76</td><td>3.97</td><td>4.83</td><td>4.41</td><td>4.74</td><td>5.76</td></tr><tr><td>en→th_TH</td><td>2.33</td><td>2.66</td><td>3.49</td><td>2.96</td><td>3.19</td><td>4.14</td></tr><tr><td>en→tr_TR</td><td>4.18</td><td>4.64</td><td>6.17</td><td>5.32</td><td>6.02</td><td>8.03</td></tr><tr><td>en→uk_UA</td><td>2.98</td><td>3.29</td><td>4.16</td><td>3.79</td><td>4.28</td><td>5.40</td></tr><tr><td>en→ur_PK</td><td>3.12</td><td>3.59</td><td>5.67</td><td>3.86</td><td>4.86</td><td>7.80</td></tr><tr><td>en→vi_VN</td><td>1.97</td><td>2.20</td><td>2.87</td><td>2.56</td><td>2.88</td><td>3.62</td></tr><tr><td>en→zh_CN</td><td>1.86</td><td>2.07</td><td>2.66</td><td>2.47</td><td>2.61</td><td>3.27</td></tr><tr><td>en→zh_TW</td><td>2.04</td><td>2.21</td><td>2.77</td><td>2.63</td><td>2.80</td><td>3.62</td></tr><tr><td>en→zu_ZA</td><td>6.99</td><td>10.73</td><td>18.29</td><td>9.05</td><td>14.80</td><td>21.52</td></tr><tr><td></td><td>27B</td><td>12B</td><td>4B</td><td>27B</td><td>12B</td><td>4B</td></tr><tr><td></td><td colspan="3">TranslateGemma</td><td colspan="3">Gemma 3</td></tr></table>

## B Additional synthetic data languages

For the following languages we created synthetic data, in addition to the languages covered by WMT24++:

English-Armenian, English-Hawaiian, English-Western Frisian, English-Corsican, English-Hmong, English-Maltese, English-Tajik, English-Samoan, English-Macedonian, English-Mongolian, English-Galician, English-Albanian, English-Uzbek, English-Uyghur, English-Belarusian, English-Sinhala, English-Basque, English-Haitian Creole, English-Bosnian, English-Kyrgyz, English-Kazakh, English-Khmer, English-Scottish Gaelic, English-Lao, English-Irish, English-Luxembourgish, English-Burmese, English-Sundanese, English-Javanese, English-Malay.

## C Full list of languages for SFT

Table 5 shows the languages paired with English in both directions, Table 6 the languages paired with English as source language and Table 7 the languages pairs not involving English. Together these three tables give the full language coverage of the SFT data used for TranslateGemma.

Table 5 | Languages paired with English in both directions.

<table><tr><td>Abkhaz (ab)</td><td>Acehnese (ace)</td><td>Acholi (ach)</td><td>Afar (aa)</td></tr><tr><td>Afrikaans (af)</td><td>Ahirani (ahr)</td><td>Alur (alz)</td><td>Amharic (am)</td></tr><tr><td>Assamese (as)</td><td>Assyrian Neo-Aramaic (aii)</td><td>Avar (av)</td><td>Awadhi (awa)</td></tr><tr><td>Aymara (ay)</td><td>Badaga (bfq)</td><td>Bagheli (bfy)</td><td>Bagri (bgq)</td></tr><tr><td>Balinese (ban)</td><td>Baluchi (bal)</td><td>Bambara (bm)</td><td>Banjar (Arabic script) (bjn-Arab)</td></tr><tr><td>Banjar (bjn)</td><td>Baoulõõe9 (bci)</td><td>Bashkir (ba)</td><td>Batak Karo (btx)</td></tr><tr><td>Batak Simalungun (bts)</td><td>Batak Toba (bbc)</td><td>Bemba (Zambia) (bem)</td><td>Betawi (bew)</td></tr><tr><td>Bhojpuri (bho)</td><td>Bikol (bik)</td><td>Bodo (India) (brx)</td><td>Braj (bra)</td></tr><tr><td>Breton (br)</td><td>Buginese (bug)</td><td>Bundeli (bns)</td><td>Buryat (bua)</td></tr><tr><td>Cantonese (yue)</td><td>Chakma (Latin script) (ccp-Latn)</td><td>Chamorro (ch)</td><td>Chechen (ce)</td></tr><tr><td>Chhattisgarhi (hne)</td><td>Chichewa (ny)</td><td>Chinese (zh-CN)</td><td>Chittagonian (ctg)</td></tr><tr><td>Chuukese (chk)</td><td>Chuvash (cv)</td><td>Crimean Tatar (Cyrillic script) (crh)</td><td>Crimean Tatar (Latin script) (crh-Latn)</td></tr><tr><td>Dari (fa-AF)</td><td>Dhivehi (dv)</td><td>Dhundari (dhd)</td><td>Dinka (din)</td></tr><tr><td>Dogri (doi)</td><td>Dombe (dov)</td><td>Dutch (nl)</td><td>Dyula (dyu)</td></tr><tr><td>Dzongkha (dz)</td><td>East Circassian (kbd)</td><td>Eastern Huasteca Nahuatl (nhe)</td><td>Efik (efi)</td></tr><tr><td>Egyptian Arabic (arz)</td><td>Ewe (ee)</td><td>Faroese (fo)</td><td>Fijian (fj)</td></tr><tr><td>Fon (fon)</td><td>French (fr)</td><td>Friulian (fur)</td><td>Fulani (ff)</td></tr><tr><td>Ga (gaa)</td><td>Garo (Latin script) (grt-Latn)</td><td>German (de)</td><td>Goan Konkani (gom)</td></tr><tr><td>Guarani (gn)</td><td>Hakha Chin (cnh)</td><td>Hausa (ha)</td><td>Hiligaynon (hil)</td></tr><tr><td>Hindi (hi)</td><td>Ho (Warang Chiti script) (hoc-Wara)</td><td>Hunsrik (hrx)</td><td>Iban (iba)</td></tr><tr><td>Igbo (ig)</td><td>Ilocano (ilo)</td><td>Indonesian (id)</td><td>Inuktut (Syllabics) (iu)</td></tr><tr><td>Isoko (iso)</td><td>Italian (it)</td><td>Jamaican Patois (jam)</td><td>Japanese (ja)</td></tr><tr><td>Jingpo (kac)</td><td>K&#x27;iche&#x27; (quc)</td><td>Kalaallisut (kl)</td><td>Kangri (xnr)</td></tr><tr><td>Kanuri (kr)</td><td>Kapampangan (pam)</td><td>Karakalpak (kaa)</td><td>Kashmiri (Devanagari script) (ks-Deva)</td></tr><tr><td>Kashmiri (ks)</td><td>Kedah Malay (meo)</td><td>Khasi (kha)</td><td>Kiga (cgg)</td></tr><tr><td>Kikuyu (ki)</td><td>Kiluba (Luba-Katanga) (lu)</td><td>Kinyarwanda (rw)</td><td>Kituba (DRC) (ktu)</td></tr><tr><td>Kokborok (trp)</td><td>Komi (kv)</td><td>Kongo (kg)</td><td>Korean (ko)</td></tr><tr><td>Krio (kri)</td><td>Kumaoni (kfy)</td><td>Kurdish (Sorani) (ckb)</td><td>Kurukh (kru)</td></tr><tr><td>Lahnda Punjabi (Pakistan) (pa-Arab)</td><td>Latgalian (Itg)</td><td>Lepcha (lep)</td><td>Libyan Arabic (ayl)</td></tr><tr><td>Ligurian (lij)</td><td>Limbu (Limbu script) (lif-Limb)</td><td>Limburgish (li)</td><td>Lingala (ln)</td></tr><tr><td>Lombard (lmo)</td><td>Luganda (lg)</td><td>Luo (luo)</td><td>Madurese (mad)</td></tr><tr><td>Magahi (mag)</td><td>Maithili (mai)</td><td>Makassar (mak)</td><td>Malagasy (mg)</td></tr><tr><td>Malay (Jawi Script) (ms-Arab)</td><td>Mam (mam)</td><td>Mandeali (mjl)</td><td>Manx (gv)</td></tr><tr><td>Mapudungun (arn)</td><td>Marshallese (mh)</td><td>Marwadi (mwr)</td><td>Mauritian Creole (mfe)</td></tr><tr><td>Meadow Mari (chm)</td><td>Meiteilon (Manipuri) (mni-Mtei)</td><td>Mewari (mtr)</td><td>Minang (min)</td></tr><tr><td>Mizo (lus)</td><td>Modern Standard Arabic (ar)</td><td>Moorõõe9 (mos)</td><td>Morrocan Arabic (ar-MA)</td></tr><tr><td>Mundari (Devanagari script) (unr-Deva)</td><td>Nko (bm-Nkoo)</td><td>Navajo (nv)</td><td>Ndau (ndc-ZW)</td></tr><tr><td>Nepalbhasa (Newari) (new)</td><td>Nepali (ne)</td><td>Nigerian Pidgin (pcm)</td><td>Nimadi (noe)</td></tr><tr><td>North Levantine Arabic (apc)</td><td>North Ndebele (nd)</td><td>Northern Sami (se)</td><td>Nuer (nus)</td></tr><tr><td>Occitan (oc)</td><td>Oromo (om)</td><td>Ossetian (os)</td><td>Pangasinan (pag)</td></tr><tr><td>Papiamento (pap)</td><td>Polish (pl)</td><td>Q&#x27;eqchi&#x27; (kek)</td><td>Quechua (qu)</td></tr><tr><td>Rohingya (Latin script) (rhg-Latn)</td><td>Romani (rom)</td><td>Rundi (rn)</td><td>Russian (ru)</td></tr><tr><td>Sambalpuri (spv)</td><td>Sango (sg)</td><td>Sanskrit (sa)</td><td>Santali (Latin Script) (sat-Latn)</td></tr><tr><td>Saraiki (skr)</td><td>Sepedi (nso)</td><td>Sesotho (st)</td><td>Seychellois Creole (crs)</td></tr><tr><td>Shan (shn)</td><td>Sherpa (Tibetan script) (xsr-Tibt)</td><td>Shina (scl)</td><td>Shona (sn)</td></tr><tr><td>Sicilian (scn)</td><td>Silesian (szl)</td><td>Sindhi (Devanagari script) (sd-Deva)</td><td>Somali (so)</td></tr><tr><td>South Ndebele (nr)</td><td>Spanish (es)</td><td>Sudanese Arabic (Deprecated BCP) (apd)</td><td>Surgujia (sgj)</td></tr><tr><td>Surjapuri (sjp)</td><td>Susu (sus)</td><td>Swahili (sw)</td><td>Swati (ss)</td></tr><tr><td>Sylheti (syl)</td><td>Tahitian (ty)</td><td>Tamazight (Latin Script) (ber-Latn)</td><td>Tamazight (Tifinagh Script) (ber)</td></tr><tr><td>Tetum (tet)</td><td>Thai (th)</td><td>Tibetan (bo)</td><td>Tigrinya (ti)</td></tr><tr><td>Tiv (tiv)</td><td>Tok Pisin (tpi)</td><td>Tonga (Tonga Islands) (to)</td><td>Tsonga (ts)</td></tr><tr><td>Tswana (tn)</td><td>Tulu (tcy)</td><td>Tumbuka (tum)</td><td>Tunisian Arabic (aeb)</td></tr><tr><td>Turkish (tr)</td><td>Tuvan (tyv)</td><td>Twi (ak)</td><td>Udmurt (udm)</td></tr><tr><td>Venda (ve)</td><td>Venetian (vec)</td><td>Vietnamese (vi)</td><td>Wagdi (wbr)</td></tr><tr><td>Waray (Philippines) (war)</td><td>West Circassian (ady)</td><td>Wolof (wo)</td><td>Xhosa (xh)</td></tr><tr><td>Yakut (sah)</td><td>Yoruba (yo)</td><td>Yucatec Maya (yua)</td><td>Zapotec (zap)</td></tr></table>

Table 6 | Languages from English

<table><tr><td>Albanian (sq)</td><td>Arabic (Egypt) (ar-EG)</td><td>Armenian (hy)</td><td>Bangla (bn)</td><td>Basque (eu)</td></tr><tr><td>Belarusian (be)</td><td>Bosnian (bs)</td><td>Bulgarian (bg)</td><td>Burmese (my)</td><td>Catalan (ca)</td></tr><tr><td>Chinese (Taiwan) (zh-TW)</td><td>Corsican (co)</td><td>Croatian (hr)</td><td>Czech (cs)</td><td>Danish (da)</td></tr><tr><td>Estonian (et)</td><td>Filipino (fil)</td><td>Finnish (fi)</td><td>French (Canada) (fr-CA)</td><td>Galician (gl)</td></tr><tr><td>Greek (el)</td><td>Gujarati (gu)</td><td>Haitian Creole (ht)</td><td>Hawaiian (haw)</td><td>Hebrew (he)</td></tr><tr><td>Hmong (hmn)</td><td>Hungarian (hu)</td><td>Icelandic (is)</td><td>Inuktut (Latin) (iu-Latn)</td><td>Irish (ga)</td></tr><tr><td>Javanese (jv)</td><td>Kannada (kn)</td><td>Kazakh (kk)</td><td>Khmer (km)</td><td>Kyrgyz (ky)</td></tr><tr><td>Lao (lo)</td><td>Latvian (lv)</td><td>Lithuanian (lt)</td><td>Luxembourgish (lb)</td><td>Macedonian (mk)</td></tr><tr><td>Malay (ms)</td><td>Malayalam (ml)</td><td>Maltese (mt)</td><td>Marathi (mr)</td><td>Mongolian (mn)</td></tr><tr><td>Norwegian (no)</td><td>Persian (fa)</td><td>Portuguese (Brazil) (pt-BR)</td><td>Portuguese (Portugal) (pt-PT)</td><td>Punjabi (pa)</td></tr><tr><td>Romanian (ro)</td><td>Samoan (sm)</td><td>Santali (Ol Chiki script) (sat)</td><td>Scottish Gaelic (gd)</td><td>Serbian (Cyrillic) (sr-Cyrl)</td></tr><tr><td>Serbian (Latin) (sr-Latn)</td><td>Sinhala (si)</td><td>Slovak (sk)</td><td>Slovenian (sl)</td><td>Sundanese (su)</td></tr><tr><td>Swahili (Kenya) (sw-KE)</td><td>Swahili (Tanzania) (sw-TZ)</td><td>Swedish (sv)</td><td>Tajik (tg)</td><td>Tamil (ta)</td></tr><tr><td>Telugu (te)</td><td>Tshiluba (Luba-Lulua) (lua)</td><td>Ukrainian (uk)</td><td>Urdu (ur)</td><td>Uyghur (ug)</td></tr></table>

Table 7 | Non-English language pairs

<table><tr><td>Amharic (am)↔Arabic (ar)</td><td>Amharic (am)↔Mandarin Chinese (zh)</td><td>Arabic (ar)↔Swahili (sw)</td></tr><tr><td>Cantonese (yue)↔Mandarin Chinese (zh)</td><td>Cantonese (yue)↔Taiwanese Mandarin (zh-Hant)</td><td>Chinese (zh-CN)→Japanese (ja)</td></tr><tr><td>Czech (cs)→German (de)</td><td>Czech (cs)→Ukrainian (uk)</td><td>Mandarin Chinese (zh)↔Swahili (sw)</td></tr></table>
