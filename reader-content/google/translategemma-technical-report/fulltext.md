---
id: google:translategemma-technical-report
title: TranslateGemma Technical Report
source_url: https://arxiv.org/abs/2601.09012v3
source_sha256: ef250166bd0b2249b43b4438aea93fa135e2d19a30c22d37e5a382d5d12e969b
arxiv_id: 2601.09012
arxiv_version: v3
arxiv_eprint_sha256: db55ed1c8ed095dd7c77706af5093292d7df734c92997a2a8754afd37f240297
arxiv_main_tex: gemtrans.tex
---
# TranslateGemma Technical Report

Google Translate Research Team

# 1 Introduction

In an increasingly interconnected world, machine translation (MT) plays a pivotal role in bridging language barriers, facilitating global communication, and democratizing access to information. The development of large language models (LLMs) has significantly advanced the state-of-the-art in MT. However, progress is greatly benefitted by the availability of strong, open models that allow for transparency, reproducibility, and community-driven innovation.

To this end, we present TranslateGemma, an open variant of the Gemma 3 foundation model , specifically enhanced for machine translation. While Gemma 3 is already a potent multilingual LLM, TranslateGemma has been further refined to deliver superior translation quality. This improvement is achieved through a two-stage process: <span data-acronym-label="sft" data-acronym-form="singular+short">sft</span> on a diverse corpus of parallel data (Section 3) and <span data-acronym-label="rl" data-acronym-form="singular+short">rl</span> from human and model-based feedback (Section 4).

Our SFT approach leverages a blend of human-translated and synthetically-generated parallel texts, carefully curated to improve translation quality without compromising the model’s general capabilities. The RL phase employs a combination of reward models designed to optimize translation quality. We demonstrate the efficacy of TranslateGemma on the WMT25 and WMT24 datasets, showing substantial gains across 55 language pairs.

Furthermore, TranslateGemma retains the inherent multimodal capabilities of the original Gemma 3 model. Our experiments on the Vistra corpus \[16\] indicate that the enhancements in text translation also positively impact image translation performance, showcasing the model’s versatility. We believe the release of TranslateGemma will provide a valuable resource for researchers and practitioners in the field of machine translation.

# 2 Training data

We use two types of data for the training of the models, most of it shared between the <span data-acronym-label="sft" data-acronym-form="singular+short">sft</span> and <span data-acronym-label="rl" data-acronym-form="singular+short">rl</span> phases.

## 2.1 Synthetic Gemini-Generated Translation Data

Our goal is to generate high-quality synthetic data for each language, as this has been shown to greatly improve translation quality \[4\]. As the source of monolingual data we use the MADLAD-400 corpus \[10\].

We aim to produce up to 10K synthetic examples per language pair. In order to select the source sentences that potentially benefit more from the synthetic data generation, we first bucket the original segments by length. We then sample each bucket to obtain 1 million source segments for each language pair we wish to generate synthetic data for. We then run a preliminary filtering step across these source segments where we take 2 samples from Gemini 2.5 Flash, once using greedy decoding and once sampled with a temperature of $1.0$ and compare their scores according to MetricX 24-QE \[9\]. We select the sources where the sample achieves the largest improvement over the greedy decoding. The intuition behind this source filtering approach is that we wish to select sources that will benefit the most from 128-sample QE decoding, so we use 2 samples as a low-cost approximation.

After this selection process, for each of the sources for each language pair we generate 128 samples from Gemini 2.5 Flash and then apply a MetricX 24-QE filter to select the best-performing examples. We generate translations of two distinct lengths this way: individual sentences and text blobs of up to 512 tokens. This way we aim to support both translations of individual segments as well as longer texts. For generating these translations we used the same prompt as we used for further training (see Section 5.2). In order to avoid formatting issues or erroneous translations, we apply an additional formatting filtering step, again based on Gemini 2.5 Flash. This methodology was applied for all language pairs that are covered by WMT24 \[2\] plus an additional set of 30 language pairs that are specified in Appendix B.

## 2.2 Human-Generated Translation Data

To increase the diversity and script coverage of the data we also include data for additional lower-resource languages. For these languages, we opt to use human-generated parallel data instead. This data comes from the SMOL \[1\] and GATITOS \[8\] datasets. SMOL covers 123 languages and GATITOS covers 170.

## 2.3 Language distribution

![](images/de67894b9bcd7d1d8b827abe2d35bad269e50d4f266401ff877bb9c859a45ca7.webp)

Figure 1a: SFT data mixture.

![](images/2cf883eb6d5d2e055a74c1bae4cb783d915b9cccb72d4e686942d87d247fabce.webp)

Figure 1b: RL data mixture.

Figure 1: Language distribution in the TranslateGemma data mixtures measured as model tokens.

The final proportion of languages for the SFT and RL phases can be found in Figure 1. For <span data-acronym-label="rl" data-acronym-form="singular+short">rl</span> we used the same translation data as for SFT, except for GATITOS and SMOL that were used in SFT only. We provide the full list of languages that were included in training in Appendix C.

## 2.4 Generic Instruction-Following Data

Our SFT mixture also includes 30% generic instruction-following data from the original Gemma 3 mixture. The purpose of including this data is to prevent the model from overfitting to the translation task and to maintain generic instruction-following capabilities.

# 3 Supervised Fine-Tuning

For supervised fine-tuning (SFT), we begin with the released Gemma 3 27B, 12B and 4B checkpoints. We use parallel data including both human-generated texts as well as synthetic data generated by Gemini , as described in Section 2. In addition we use generic instruction-following data. We use the Kauldron SFT tooling[^1] to fine-tune the Gemma 3 checkpoints. For fine-tuning we use the AdaFactor optimizer \[17\] with a learning rate of 0.0001 and a batch size of 64, running for 200k steps. We update all model parameters, but freeze the embedding parameters, as preliminary experiments indicated this helped with translation performance for languages and scripts not covered in the SFT data mix.

# 4 Reinforcement Learning

We performed reinforcement learning on top of the SFT checkpoint, using an ensemble of metrics as reward models, to further boost translation quality.

We used the following metrics as reward models during RL:

- MetricX-24-XXL-QE \[9\], a learned, regression-based translation metric producing a floating point score between 0 (best) and 25 (worst), matching the standard <span data-acronym-label="mqm" data-acronym-form="singular+short">mqm</span> score range \[5\]. MetricX scores were linearly rescaled, using $5.0 - \texttt{score}$, when computing rewards, so that higher scores indicate better quality. Although MetricX can take source, reference, and hypothesis as input, we used it as a QE metric by passing in an empty reference.

- Gemma-AutoMQM-QE, a finetuned AutoMQM model \[3\]. This model was initialized from the Gemma 3-27B-IT checkpoint , and was trained on <span data-acronym-label="mqm" data-acronym-form="singular+short">mqm</span> ratings data from WMT 2020 - WMT 2023 \[11, 5\]. Default <span data-acronym-label="mqm" data-acronym-form="singular+short">mqm</span> weights \[5\] were used in computing (token-level) rewards from AutoMQM outputs. As with MetricX, it ignores the reference translation.

- ChrF \[12\], a lexical overlap-based translation metric. This was the only reward model for which the (synthetic) references were used. ChrF scores were scaled by a factor of two to be on approximately the same scale as the other rewards.

- Naturalness Autorater developed in-house, using the base RL policy model as a prompted LLM-as-a-Judge. As with AutoMQM, this Autorater elicited span-level annotations. This Autorater was instructed to penalize spans in the machine-translated text which did not sound like they were produced by a native speaker (conditioned on the naturalness errors in the output *not* stemming from an unnatural source input).

- Generalist reward model covering many tasks, including reasoning, instruction following, and multilingual abilities, adapted from the general Gemma 3 post-training setup .

![](images/3680d3bc827eaa94375361520a6842a542f3841ba4bc3cf29c8f7763806fc323.webp)

Figure 2: Illustration of how sequence-level and token-level rewards are additively combined during advantage computation in RL. Note that advantage is computed from sequence-level rewards as ‘reward-to-go’, meaning that rewards are broadcast uniformly to every token.

We used <span data-acronym-label="rl" data-acronym-form="singular+short">rl</span> algorithms extended to support token-level advantages, which were added to the advantages computed from sequence-level rewards. This allowed us to use fine-grained, span-level reward signals from AutoMQM and the Naturalness Autorater directly, for improved credit assignment and training efficiency in the spirit of \[13\]. See Figure 2 for an illustration of how MetricX and AutoMQM rewards were (additively) combined during advantage computation. The combined advantages were then batch-normalized.

# 5 Automatic Evaluation

## 5.1 Text translation

We evaluate TranslateGemma using MetricX 24 \[9\] and <span class="smallcaps">Comet22</span>\[14\]. The TranslateGemma models consistently show improved translation quality compared to the baseline Gemma 3 models across all evaluated sizes and metrics, as detailed in Table 1.

llR2R1H Size & System & & C22$\uparrow$ &\
27B & Gemma 3& 4.037 & 83.1 & 50.5\
& TranslateGemma& b3.087 & b84.4 & 49.5\
12B & Gemma 3& 4.863 & 81.6 & 47.7\
& TranslateGemma& b3.601 & b83.5 & 47.5\
4B & Gemma 3& 6.967 & 77.2 & 44.0\
& TranslateGemma& b5.323 & b80.1 & 43.5\

For the 27B parameter model, the TranslateGemma version attains an average MetricX score of 3.09, a substantial reduction from the baseline Gemma 3’s score of 4.04. This represents a relative decrease of approximately 23.5%, signaling a marked increase in translation fidelity. Similar trends are observed for the other model sizes. The 12B TranslateGemma model achieves a MetricX of 3.60, down from 4.86 for the baseline (a 25.9% reduction), while the 4B TranslateGemma model scores 5.32, compared to 6.97 for the baseline (a 23.6% reduction).

<span class="smallcaps">Comet22</span> confirms the trend of improvements for the TranslateGemma model. In addition, this shows that improvements carry over to metrics not explicitly optimized for in the RL phase. For instance, the 12B TranslateGemma model shows a score of 83.5, up from 81.6. The 4B TranslateGemma model exhibits even larger increases, with <span class="smallcaps">Comet22</span> rising from 77.2 to 80.1.

The effect of model scale on performance is also apparent. As expected, larger models tend to produce better translations within both the baseline and TranslateGemma series. However, the enhancements brought by the TranslateGemma fine-tuning are such that smaller TranslateGemma models can achieve performance levels comparable to or even exceeding those of larger baseline models. Notably, the 12B TranslateGemma model surpasses the performance of the larger 27B baseline Gemma 3 model. Similarly, the 4B TranslateGemma model achieves comparable results to the 12B baseline Gemma 3 model. This efficiency gain allows for high-quality translation with reduced computational resources.

A more granular analysis of MetricX scores for each of the 55 language pairs, presented in Appendix A, reveals that the improvements of TranslateGemma are consistent across all 55 language pairs evaluated. Some example improvements for specific languages are

- English to German: 1.63 down to 1.19,

- English to Spanish: 2.54 down to 1.88,

- English to Hebrew: 3.90 down to 2.72,

- English to Swahili: 5.92 down to 4.45,

- English to Lithuanian: 6.01 down to 4.39,

- English to Estonian: 6.40 down to 4.61 and

- English to Icelandic: 8.31 down to 5.69.

These examples highlight the model’s improved ability to handle a diverse range of languages, both for high-resource languages (e.g. German, English) as well as low-resource ones (e.g. Icelandic, Swahili).

We also hypothesize that the 27B model, with its higher capacity, will have benefited more from the vast amount of languages seen during the SFT phase (detailed in Appendix C), although we do not have direct experimental confirmation of this.

## 5.2 Prompting the Model

The model has been trained using the prompt shown in Figure 3, which is also the prompt we used in our evaluations. We recommend using the same prompt for producing new translations. Tools for automatically wrapping the text with it are provided in the model repository.

Figure 3: Preferred prompt when using the model. `source_lang` refers to the source language name, e.g. English, `src_lang_code` to the source language code, e.g. en-US, `target_lang` to the target language, e.g. German, and `tgt_lang_code` to the target language code, i.e. de-DE.

## 5.3 Image Translation

![](images/32879a7138a9b6fad4d8e0ef48916ae067f2413dd9dbc299ad184654cc8e2ac1.webp)

Figure 4: Example of the pictures included in the Vistra benchmark.

We used the Vistra benchmark \[16\] to assess whether the models retained their ability to translate text within images after our additional training steps. Note that no multimodal training data was used in the <span data-acronym-label="sft" data-acronym-form="singular+short">sft</span> or <span data-acronym-label="rl" data-acronym-form="singular+short">rl</span> steps reported in this work. In order to simplify the evaluation protocol, we selected only images that, according to the reference, contained a single instance of text. This resulted in a set of 264 images. An example is shown in Figure 4. The input to the model was just the image together with a prompt asking it to translate the text in it.[^2] In particular, we did not include any other information about the text, like its location in the image or a previous OCR pass.

The results, presented in Table 2, show that TranslateGemma retains the image processing capabilities of the base Gemma 3 models. The improvements in translation quality attained by TranslateGemma carry over for this task, with the exception of the 12B model measured in <span class="smallcaps">Comet22</span>. We see MetricX score improvements of nearly 0.5 points in the case of the 27B model, or 0.25 for the 12B model.

The smaller 4B model obtains only small improvements when compared to the baseline, probably due to its limited capacity.

llR2R1 Size & System & & C22$\uparrow$\
27B & Gemma 3& 2.025 & 76.075\
& TranslateGemma& b1.575 & b77.65\
12B & Gemma 3& 2.325 & b74.925\
& TranslateGemma& b2.075 & 72.775\
4B & Gemma 3& 2.600 & 69.125\
& TranslateGemma& b2.575 & b70.725\

# 6 Human Evaluation

We conduct an additional human evaluation on a limited set of language directions to measure TranslateGemma’s translation performance. We do so using MQM \[11, 5\], a human evaluation framework where professional translators highlight error spans in translations, with document context, assigning a severity and category to each, with a score being automatically derived by counting the errors with a weighting scheme. We collected the annotations using the open-source Anthea tool.[^3] We evaluate the models in 10 language pairs, from 3 distinct source languages:

- English to German

- English to Chinese (Simplified)

- English to Italian

- English to Serbian (Cyrillic)

- English to Korean

- English to Swahili (Kenyan)

- English to Marathi

- Czech to Ukrainian

- Czech to German

- Japanese to English

We selected this set to have a mix of high- and low-resource languages, in addition to having different language families and writing systems. The source data is all taken from the WMT25 translation task, using the literary, news, and social domains. For all language pairs, we evaluated TranslateGemma 12B and 27B, as well as Gemma 3 27B.

To avoid issues with rater fatigue, each document in the dataset was truncated at paragraph boundaries to have no more than 12 source sentences, skipping documents with more than 12 sentences in the first paragraph. However, for the literary domain, where each document is an entire book chapter, documents were split into “chunks” of 1 or more paragraphs up to the 12-sentence limit, with each chunk being human-evaluated in isolation. Following \[15\], we used a “pseudo-SxS” rater assignment, where all system outputs for a particular source document were evaluated by the same rater.

lR1R1R1 & TranslateGemma & Gemma 3\
Language Pair & 27B & 12B & 27B\
English$\to$Italian & b1.813 & 2.035 & 2.453\
English$\to$German & b2.252 & 3.177 & b2.158\
English$\to$Marathi & b3.082 & 4.647 & 4.657\
English$\to$Korean & b3.103 & 4.57 & 3.785\
English$\to$Swahili & b4.229 & 5.191 & 5.216\
Czech$\to$Ukrainian & b5.323 & 8.49 & 6.294\
English$\to$Chinese & b6.343 & 8.432 & 7.415\
English$\to$Serbian & b8.737 & 15.759 & 10.381\
Czech$\to$German & b10.311 & 11.371 & b10.240\
Japanese$\to$English & 13.391 & 15.739 & b11.565\

The results can be found in Table 3. For most language pairs, the human evaluation confirms the trend we see on the automatic metrics, with TranslateGemma clearly outperforming Gemma 3. There are two exceptions: when the target language is German, where both models are on par, and Japanese$\to$English where TranslateGemma actually suffers a regression. Looking into the error categorization, we found that this is due to mistranslation of named entities, while other error categories did improve.

The improvements for TranslateGemma are especially relevant for low-resource language pairs. E.g. for English to Marathi we obtain an improvement of 1.6 points, or 1.0 for English to Swahili or Czech to Ukrainian. The human evaluation also confirms the performance difference between the 27B and 12B TranslateGemma models already demonstrated by the automatic metrics. That said, the 12B model still stays competitive with the bigger Gemma 3 model, especially for high-resource languages.

# 7 Conclusions

In this work, we introduced TranslateGemma, a series of open models based on Gemma 3, specifically enhanced for machine translation. Through a combination of supervised fine-tuning on diverse, high-quality parallel data—blending human and synthetic sources—and a novel reinforcement learning approach utilizing an ensemble of reward models, we have improved translation performance across a wide spectrum of languages and model sizes (4B, 12B, and 27B parameters).

Our automatic evaluations on the WMT24 dataset, encompassing 55 language pairs, show consistent gains for TranslateGemma models over the baseline Gemma 3 models both in MetricX and <span class="smallcaps">Comet22</span>. We observed a strong performance increase across various language types, including high-resource languages like German and Spanish, and lower-resource languages such as Icelandic or Swahili. A key finding is the enhanced efficiency of the TranslateGemma models, where smaller fine-tuned models often match or exceed the performance of larger baseline models, offering a better trade-off between quality and computational cost.

Furthermore, we have shown that TranslateGemma models retain the multimodal capabilities of the original Gemma 3. Experiments on the Vistra benchmark indicate that the improvements in text translation extend to the image translation task, particularly for the 12B and 27B models, without any specific multimodal fine-tuning.

The release of the TranslateGemma models contributes a valuable set of open-source tools for the machine translation community, fostering further research and application development. We believe these models will serve as a strong foundation for a variety of translation-related tasks and encourage their adoption and exploration.

## References

[1] Isaac Caswell, Elizabeth Nielsen, Jiaming Luo, Colin Cherry, Geza Kovacs, Hadar Shemtov, Partha Talukdar, Dinesh Tewari, Baba Mamadi Diane, Djibrila Diane, Solo Farabado Cissé, Koulako Moussa Doumbouya, Edoardo Ferrante, Alessandro Guasoni, Christopher Homan, Mamadou K. Keita, Sudhamoy DebBarma, Ali Kuzhuget, David Anugraha, Muhammad Ravi Shulthan Habibi, Sina Ahmadi, Anthony Munthali, Jonathan Mingfei Liu, and Jonathan Eng. : Professionally translated parallel data for 115 under-represented languages. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz, editors, *Proceedings of the Tenth Conference on Machine Translation*, pages 1103–1123, Suzhou, China, November 2025. Association for Computational Linguistics.

[2] Daniel Deutsch, Eleftheria Briakou, Isaac Rayburn Caswell, Mara Finkelstein, Rebecca Galor, Juraj Juraska, Geza Kovacs, Alison Lui, Ricardo Rei, Jason Riesa, Shruti Rijhwani, Parker Riley, Elizabeth Salesky, Firas Trabelsi, Stephanie Winkler, Biao Zhang, and Markus Freitag. 24++: Expanding the language coverage of WMT24 to 55 languages & dialects. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar, editors, *Findings of the Association for Computational Linguistics: ACL 2025*, pages 12257–12284, Vienna, Austria, July 2025. Association for Computational Linguistics.

[3] Patrick Fernandes, Daniel Deutsch, Mara Finkelstein, Parker Riley, André Martins, Graham Neubig, Ankush Garg, Jonathan Clark, Markus Freitag, and Orhan Firat. The devil is in the errors: Leveraging large language models for fine-grained machine translation evaluation. In Philipp Koehn, Barry Haddow, Tom Kocmi, and Christof Monz, editors, *Proceedings of the Eighth Conference on Machine Translation*, pages 1066–1083, Singapore, December 2023. Association for Computational Linguistics.

[4] Mara Finkelstein, David Vilar, and Markus Freitag. Introducing the NewsPaLM MBR and QE dataset: LLM-generated high-quality parallel data outperforms traditional web-crawled data. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz, editors, *Proceedings of the Ninth Conference on Machine Translation*, pages 1355–1372, Miami, Florida, USA, November 2024. Association for Computational Linguistics.

[5] Markus Freitag, George Foster, David Grangier, Viresh Ratnakar, Qijun Tan, and Wolfgang Macherey. Experts, errors, and context: A large-scale study of human evaluation for machine translation. , 9:1460–1474, 2021.

[6] Gemini Team, Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities, 2025.

[7] Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, Louis Rouillard, et al. Gemma 3 technical report, 2025.

[8] Alexander Jones, Isaac Caswell, Orhan Firat, and Ishank Saxena. : Using a new multilingual lexicon for low-resource machine translation. In Houda Bouamor, Juan Pino, and Kalika Bali, editors, *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, pages 371–405, Singapore, December 2023. Association for Computational Linguistics.

[9] Juraj Juraska, Daniel Deutsch, Mara Finkelstein, and Markus Freitag. etricX-24: The Google submission to the WMT 2024 metrics shared task. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz, editors, *Proceedings of the Ninth Conference on Machine Translation*, pages 492–504, Miami, Florida, USA, November 2024. Association for Computational Linguistics.

[10] Sneha Kudugunta, Isaac Caswell, Biao Zhang, Xavier Garcia, Derrick Xin, Aditya Kusupati, Romi Stella, Ankur Bapna, and Orhan Firat. Madlad-400: A multilingual and document-level large audited dataset. , 36:67284–67296, 2023.

[11] Arle Richard Lommel, Aljoscha Burchardt, and Hans Uszkoreit. Multidimensional quality metrics (mqm): A framework for declaring and describing translation quality metrics. , (12):455–463, 12 2014.

[12] Maja Popović. chrF: character n-gram F-score for automatic MT evaluation. In Ondřej Bojar, Rajan Chatterjee, Christian Federmann, Barry Haddow, Chris Hokamp, Matthias Huck, Varvara Logacheva, and Pavel Pecina, editors, *Proceedings of the Tenth Workshop on Statistical Machine Translation*, pages 392–395, Lisbon, Portugal, September 2015. Association for Computational Linguistics.

[13] Miguel Moura Ramos, Tomás Almeida, Daniel Vareta, Filipe Azevedo, Sweta Agrawal, Patrick Fernandes, and André F. T. Martins. Fine-grained reward optimization for machine translation using error severity mappings, 2025.

[14] Ricardo Rei, José G. C. de Souza, Duarte Alves, Chrysoula Zerva, Ana C Farinha, Taisiya Glushkova, Alon Lavie, Luisa Coheur, and André F. T. Martins. -22: Unbabel-IST 2022 submission for the metrics shared task. In Philipp Koehn, Loïc Barrault, Ondřej Bojar, Fethi Bougares, Rajen Chatterjee, Marta R. Costa-jussà, Christian Federmann, Mark Fishel, Alexander Fraser, Markus Freitag, Yvette Graham, Roman Grundkiewicz, Paco Guzman, Barry Haddow, Matthias Huck, Antonio Jimeno Yepes, Tom Kocmi, André Martins, Makoto Morishita, Christof Monz, Masaaki Nagata, Toshiaki Nakazawa, Matteo Negri, Aurélie Névéol, Mariana Neves, Martin Popel, Marco Turchi, and Marcos Zampieri, editors, *Proceedings of the Seventh Conference on Machine Translation (WMT)*, pages 578–585, Abu Dhabi, United Arab Emirates (Hybrid), December 2022. Association for Computational Linguistics.

[15] Parker Riley, Daniel Deutsch, George Foster, Viresh Ratnakar, Ali Dabirmoghaddam, and Markus Freitag. Finding replicable human evaluations via stable ranking probability. In Kevin Duh, Helena Gomez, and Steven Bethard, editors, *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 4908–4919, Mexico City, Mexico, June 2024. Association for Computational Linguistics.

[16] Elizabeth Salesky, Philipp Koehn, and Matt Post. Benchmarking visually-situated translation of text in natural images. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz, editors, *Proceedings of the Ninth Conference on Machine Translation*, pages 1167–1182, Miami, Florida, USA, November 2024. Association for Computational Linguistics.

[17] Noam Shazeer and Mitchell Stern. Adafactor: Adaptive learning rates with sublinear memory cost. In *International Conference on Machine Learning*, pages 4596–4604. PMLR, 2018.

# Contributions

## Core Contributors

Mara Finkelstein\
Isaac Caswell\
Tobias Domhan\
Jan-Thorsten Peter\
Juraj Juraska\
Parker Riley\
Daniel Deutsch\
Geza Kovacs[^4]

## Lead

David Vilar\
Markus Freitag\

## Contributors

Cole Dilanni\
Colin Cherry\
Eleftheria Briakou\
Elizabeth Nielsen\
Jiaming Luo\
Kat Black\
Ryan Mullins\
Sweta Agrawal\
Wenda Xu\

## Support

Erin Kats\
Stephane Jaskiewicz\

# A Automatic metrics per language

l\<R2R2R2\>lR2R2R2 & TranslateGemma && Gemma 3\
(r)2-4 (l)6-8

& 27B & 12B & 4B && 27B & 12B & 4B\
en$\to$ar_EG & b2.5370621977529177 & 2.7770720842721253 & 3.5676041097225 && 3.316606601451834 & 3.700323820672929 & 4.601158393950512\
en$\to$ar_SA & b2.4158107047900557 & 2.6559382762294264 & 3.4293126687717934 && 3.1883499469297627 & 3.6368640494843323 & 4.488654488542427\
en$\to$bg_BG & b2.8037818035130235 & 3.2456590385971746 & 4.303872342555163 && 3.899498128303094 & 4.46557573126823 & 5.809210832269552\
en$\to$bn_IN & b1.8752948303551724 & 2.1194094368101406 & 2.9220185280622295 && 2.55877143209024 & 2.8679546708008274 & 3.8612988725459823\
en$\to$ca_ES & b3.1812426822880906 & 3.5813729065159956 & 5.204958483250811 && 4.066470370317499 & 4.88790615250667 & 6.967008726143589\
en$\to$cs_CZ & b3.4773197118658574 & 4.032290118001401 & 5.407030595947678 && 4.6157461864718545 & 5.322496845433489 & 7.46602177649426\
en$\to$da_DK & b2.1061878675362093 & 2.447218743075306 & 3.249719393718988 && 2.9950011487895 & 3.360654001698519 & 4.398244275913263\
en$\to$de_DE & b1.187378672066067 & 1.357838528737193 & 1.9308940334575406 && 1.6285497400560416 & 1.9259396474148767 & 2.7203017603276143\
en$\to$el_GR & b2.5697945914114824 & 3.340626237851878 & 4.661348156821138 && 3.7347624501135823 & 4.340276897403722 & 6.307627852990603\
en$\to$es_MX & b1.8793455279927003 & 2.062043429914047 & 2.507930046735176 && 2.5421277300571092 & 2.7527188378502614 & 3.3532861684487822\
en$\to$et_EE & b4.608786498654323 & 6.154765206947923 & 11.03340838458389 && 6.401561780204065 & 8.894743115548044 & 14.775356200585763\
en$\to$fa_IR & b1.9855019547472088 & 2.2812860004448643 & 3.3350272648773776 && 2.9777804242485826 & 3.4092215857313324 & 4.767534167327297\
en$\to$fi_FI & b3.1936586261610502 & 3.7687235592709234 & 5.682012208426992 && 4.188153235591017 & 5.111710836117466 & 7.539595539169386\
en$\to$fil_PH & b2.9801036385043216 & 3.173756803543074 & 4.200687277084216 && 3.6213657647216073 & 4.0311463823541995 & 5.221496600611135\
en$\to$fr_CA & b2.205120938589486 & 2.370165361549395 & 2.9197661560804895 && 2.7776952935382724 & 2.971507569712897 & 3.763458040061717\
en$\to$fr_FR & b2.188098971064513 & 2.4388154310019066 & 2.9707285227874913 && 2.7808851417774956 & 3.01437593055889 & 3.897174341014276\
en$\to$gu_IN & b4.691508191047857 & 4.927322026155889 & 6.320239021504919 && 5.266561445345482 & 5.793036990705877 & 7.670144467428327\
en$\to$he_IL & b2.723443709783411 & 3.123373076017015 & 4.993518272643754 && 3.9045755600585834 & 4.409905812144279 & 6.697869104752317\
en$\to$hi_IN & b3.519957955678304 & 3.6911589987265567 & 4.33102483668675 && 4.1084652017802 & 4.357652678154409 & 5.027182878755654\
en$\to$hr_HR & b2.0540544299253574 & 2.310591416945681 & 3.1706928837423525 && 2.6247876392832645 & 3.0841274432837964 & 4.259247298849126\
en$\to$hu_HU & b4.243895054298142 & 5.002860390736411 & 7.838922058884054 && 5.5053690348751845 & 6.7946859192724025 & 10.746268044256915\
en$\to$id_ID & b2.066535506758373 & 2.1706295251885117 & 2.628894549503457 && 2.721062975153715 & 2.8437153986247723 & 3.2688697188782196\
en$\to$is_IS & b5.692071659086893 & 7.931692516990006 & 15.535486124642194 && 8.311688385810703 & 12.164855916518718 & 19.220411907322706\
en$\to$it_IT & b1.8809301929625992 & 2.1725017773220316 & 2.636767715223444 && 2.5989383848694465 & 2.839879829576239 & 3.5985156890315313\
en$\to$ja_JP & b3.5256539835749816 & 3.8195096885164577 & 4.439829327367867 && 4.111428534938023 & 4.300316149089485 & 5.092945293880378\
en$\to$kn_IN & b4.177538754496102 & 4.776568905450404 & 7.109528550583248 && 5.089345000544563 & 6.819454180588946 & 10.480674909676114\
en$\to$ko_KR & b2.8082467780448495 & 2.973006175396343 & 3.9271360421863695 && 3.425766865008821 & 3.7945444100846846 & 4.720259842618058\
en$\to$lt_LT & b4.389305583434179 & 5.411937659567532 & 9.578815920775135 && 6.0062042052236695 & 7.708494075100559 & 13.388301802581797\
en$\to$lv_LV & b5.688316525278302 & 7.21626311975997 & 12.117916322957415 && 7.545019038479465 & 9.895983146014624 & 15.74692487414771\
en$\to$ml_IN & b3.635737387339274 & 4.304763685834284 & 7.331959735881537 && 4.774710508078957 & 6.83779238332063 & 11.891455817346772\
en$\to$mr_IN & b3.165677677684774 & 3.4711459280302126 & 4.303954512315491 && 4.108708912351479 & 4.604712904865543 & 5.635049456451088\
en$\to$nl_NL & b1.6671357286938777 & 2.0081522986467464 & 2.8413005969428924 && 2.480127318424638 & 2.8164583499000098 & 3.867121979268268\
en$\to$no_NO & b2.0922218549453344 & 2.384863123317094 & 3.2641832169805034 && 2.9442478233211054 & 3.1665611571981573 & 4.227412300141683\
en$\to$pa_IN & b3.6695158728398383 & 4.435136373993009 & 5.533614122308791 && 4.397866290745636 & 5.986173164658249 & 11.198660026087115\
en$\to$pl_PL & b4.142534780222922 & 4.577208422465871 & 5.641395201689253 && 5.17383848951819 & 5.637087704318886 & 7.070160703298947\
en$\to$pt_BR & b2.1299183102877577 & 2.3578260618805262 & 2.9282797130998612 && 2.8994847270126534 & 3.1546269779326392 & 3.7680617049656577\
en$\to$pt_PT & b2.5511756457349595 & 2.6798292272530184 & 3.093146863410948 && 3.3862105199310464 & 3.7833929967251607 & 4.132702370853319\
en$\to$ro_RO & b2.859971646157404 & 3.2545081137058633 & 4.182029311483105 && 3.987094971118495 & 4.393755515137067 & 5.6962282343767585\
en$\to$ru_RU & b2.177802265573215 & 2.475623920338694 & 3.2496083309330666 && 3.012024836191752 & 3.3864323958094853 & 4.5357533904840235\
en$\to$sk_SK & b3.8113769938548407 & 4.542497439185778 & 6.704042968774835 && 5.0429862250263495 & 5.858521793658535 & 9.168970291099201\
en$\to$sl_SI & b3.548324222234078 & 4.24371011077892 & 7.122489970806055 && 4.5637998469406735 & 5.7328429056253905 & 9.390213777474127\
en$\to$sr_RS & 2.775747888768092 & b2.680835775161783 & 5.657348768071582 && 3.7529252883667747 & 3.7613395702714723 & 6.939012289295594\
en$\to$sv_SE & b1.9959424791159108 & 2.3147735770694755 & 3.1395743387169204 && 2.7277266433889356 & 3.056036389475533 & 4.1355400068374975\
en$\to$sw_KE & b4.454249954906603 & 5.356020600348711 & 10.65162300922287 && 5.921220447154095 & 7.900122194023182 & 14.052979212844123\
en$\to$sw_TZ & b4.302276411497345 & 5.249774988709638 & 10.301707007813578 && 5.734664589880655 & 7.8469388047854105 & 13.894021087760727\
en$\to$ta_IN & b2.868447380885482 & 2.975050808272014 & 3.8958922981595 && 3.5330215007066728 & 3.829935298953205 & 5.038822444435209\
en$\to$te_IN & b3.7576216453065476 & 3.9697789137562114 & 4.826784877851606 && 4.405967515396575 & 4.740005689300597 & 5.759339067588249\
en$\to$th_TH & b2.3308502973988654 & 2.659346390484522 & 3.4879411618070058 && 2.960632913202668 & 3.190036203106865 & 4.144453081410999\
en$\to$tr_TR & b4.177851457102224 & 4.636800565756857 & 6.168749863716463 && 5.316019427947079 & 6.017267097812146 & 8.033997758089875\
en$\to$uk_UA & b2.975028878124431 & 3.2908606491206833 & 4.159592028971141 && 3.7938822128344327 & 4.2842621218257895 & 5.396240892556185\
en$\to$ur_PK & b3.118360965978354 & 3.5873852419666945 & 5.6680029816304645 && 3.8557222520622116 & 4.858048198372126 & 7.80107734904935\
en$\to$vi_VN & b1.9732366760106137 & 2.2011872163042425 & 2.86614572283191 && 2.564626371519019 & 2.878904571974029 & 3.61868765107356\
en$\to$zh_CN & b1.8624178896852148 & 2.0685804386584397 & 2.6608424159775796 && 2.4650289935525507 & 2.605480300926138 & 3.270112274622079\
en$\to$zh_TW & b2.0355376448307654 & 2.2119449015706776 & 2.7721922746083387 && 2.6322830101863173 & 2.8003329090677047 & 3.622934323840309\
en$\to$zu_ZA & b6.9899714082169035 & 10.728989951188366 & 18.292104465079806 && 9.04914885389929 & 14.802177208165327 & 21.521275435450175\
& 27B & 12B & 4B && 27B & 12B & 4B\
(r)2-4 (l)6-8 & TranslateGemma && Gemma 3\

# B Additional synthetic data languages

For the following languages we created synthetic data, in addition to the languages covered by WMT24:

English-Armenian, English-Hawaiian, English-Western Frisian, English-Corsican, English-Hmong, English-Maltese, English-Tajik, English-Samoan, English-Macedonian, English-Mongolian, English-Galician, English-Albanian, English-Uzbek, English-Uyghur, English-Belarusian, English-Sinhala, English-Basque, English-Haitian Creole, English-Bosnian, English-Kyrgyz, English-Kazakh, English-Khmer, English-Scottish Gaelic, English-Lao, English-Irish, English-Luxembourgish, English-Burmese, English-Sundanese, English-Javanese, English-Malay.

# C Full list of languages for SFT

Table 5 shows the languages paired with English in both directions, Table 6 the languages paired with English as source language and Table 7 the languages pairs not involving English. Together these three tables give the full language coverage of the SFT data used for TranslateGemma.

|  |  |  |  |
|:---|:---|:---|:---|
| Abkhaz (ab) | Acehnese (ace) | Acholi (ach) | Afar (aa) |
| Afrikaans (af) | Ahirani (ahr) | Alur (alz) | Amharic (am) |
| Assamese (as) | Assyrian Neo-Aramaic (aii) | Avar (av) | Awadhi (awa) |
| Aymara (ay) | Badaga (bfq) | Bagheli (bfy) | Bagri (bgq) |
| Balinese (ban) | Baluchi (bal) | Bambara (bm) | Banjar (Arabic script) (bjn-Arab) |
| Banjar (bjn) | Baoul0̆0e9 (bci) | Bashkir (ba) | Batak Karo (btx) |
| Batak Simalungun (bts) | Batak Toba (bbc) | Bemba (Zambia) (bem) | Betawi (bew) |
| Bhojpuri (bho) | Bikol (bik) | Bodo (India) (brx) | Braj (bra) |
| Breton (br) | Buginese (bug) | Bundeli (bns) | Buryat (bua) |
| Cantonese (yue) | Chakma (Latin script) (ccp-Latn) | Chamorro (ch) | Chechen (ce) |
| Chhattisgarhi (hne) | Chichewa (ny) | Chinese (zh-CN) | Chittagonian (ctg) |
| Chuukese (chk) | Chuvash (cv) | Crimean Tatar (Cyrillic script) (crh) | Crimean Tatar (Latin script) (crh-Latn) |
| Dari (fa-AF) | Dhivehi (dv) | Dhundari (dhd) | Dinka (din) |
| Dogri (doi) | Dombe (dov) | Dutch (nl) | Dyula (dyu) |
| Dzongkha (dz) | East Circassian (kbd) | Eastern Huasteca Nahuatl (nhe) | Efik (efi) |
| Egyptian Arabic (arz) | Ewe (ee) | Faroese (fo) | Fijian (fj) |
| Fon (fon) | French (fr) | Friulian (fur) | Fulani (ff) |
| Ga (gaa) | Garo (Latin script) (grt-Latn) | German (de) | Goan Konkani (gom) |
| Guarani (gn) | Hakha Chin (cnh) | Hausa (ha) | Hiligaynon (hil) |
| Hindi (hi) | Ho (Warang Chiti script) (hoc-Wara) | Hunsrik (hrx) | Iban (iba) |
| Igbo (ig) | Ilocano (ilo) | Indonesian (id) | Inuktut (Syllabics) (iu) |
| Isoko (iso) | Italian (it) | Jamaican Patois (jam) | Japanese (ja) |
| Jingpo (kac) | K’iche’ (quc) | Kalaallisut (kl) | Kangri (xnr) |
| Kanuri (kr) | Kapampangan (pam) | Karakalpak (kaa) | Kashmiri (Devanagari script) (ks-Deva) |
| Kashmiri (ks) | Kedah Malay (meo) | Khasi (kha) | Kiga (cgg) |
| Kikuyu (ki) | Kiluba (Luba-Katanga) (lu) | Kinyarwanda (rw) | Kituba (DRC) (ktu) |
| Kokborok (trp) | Komi (kv) | Kongo (kg) | Korean (ko) |
| Krio (kri) | Kumaoni (kfy) | Kurdish (Sorani) (ckb) | Kurukh (kru) |
| Lahnda Punjabi (Pakistan) (pa-Arab) | Latgalian (ltg) | Lepcha (lep) | Libyan Arabic (ayl) |
| Ligurian (lij) | Limbu (Limbu script) (lif-Limb) | Limburgish (li) | Lingala (ln) |
| Lombard (lmo) | Luganda (lg) | Luo (luo) | Madurese (mad) |
| Magahi (mag) | Maithili (mai) | Makassar (mak) | Malagasy (mg) |
| Malay (Jawi Script) (ms-Arab) | Mam (mam) | Mandeali (mjl) | Manx (gv) |
| Mapudungun (arn) | Marshallese (mh) | Marwadi (mwr) | Mauritian Creole (mfe) |
| Meadow Mari (chm) | Meiteilon (Manipuri) (mni-Mtei) | Mewari (mtr) | Minang (min) |
| Mizo (lus) | Modern Standard Arabic (ar) | Moor0̆0e9 (mos) | Morrocan Arabic (ar-MA) |
| Mundari (Devanagari script) (unr-Deva) | NKo (bm-Nkoo) | Navajo (nv) | Ndau (ndc-ZW) |
| Nepalbhasa (Newari) (new) | Nepali (ne) | Nigerian Pidgin (pcm) | Nimadi (noe) |
| North Levantine Arabic (apc) | North Ndebele (nd) | Northern Sami (se) | Nuer (nus) |
| Occitan (oc) | Oromo (om) | Ossetian (os) | Pangasinan (pag) |
| Papiamento (pap) | Polish (pl) | Q’eqchi’ (kek) | Quechua (qu) |
| Rohingya (Latin script) (rhg-Latn) | Romani (rom) | Rundi (rn) | Russian (ru) |
| Sambalpuri (spv) | Sango (sg) | Sanskrit (sa) | Santali (Latin Script) (sat-Latn) |
| Saraiki (skr) | Sepedi (nso) | Sesotho (st) | Seychellois Creole (crs) |
| Shan (shn) | Sherpa (Tibetan script) (xsr-Tibt) | Shina (scl) | Shona (sn) |
| Sicilian (scn) | Silesian (szl) | Sindhi (Devanagari script) (sd-Deva) | Somali (so) |
| South Ndebele (nr) | Spanish (es) | Sudanese Arabic (Deprecated BCP) (apd) | Surgujia (sgj) |
| Surjapuri (sjp) | Susu (sus) | Swahili (sw) | Swati (ss) |
| Sylheti (syl) | Tahitian (ty) | Tamazight (Latin Script) (ber-Latn) | Tamazight (Tifinagh Script) (ber) |
| Tetum (tet) | Thai (th) | Tibetan (bo) | Tigrinya (ti) |
| Tiv (tiv) | Tok Pisin (tpi) | Tonga (Tonga Islands) (to) | Tsonga (ts) |
| Tswana (tn) | Tulu (tcy) | Tumbuka (tum) | Tunisian Arabic (aeb) |
| Turkish (tr) | Tuvan (tyv) | Twi (ak) | Udmurt (udm) |
| Venda (ve) | Venetian (vec) | Vietnamese (vi) | Wagdi (wbr) |
| Waray (Philippines) (war) | West Circassian (ady) | Wolof (wo) | Xhosa (xh) |
| Yakut (sah) | Yoruba (yo) | Yucatec Maya (yua) | Zapotec (zap) |

|  |  |  |  |  |
|:---|:---|:---|:---|:---|
| Albanian (sq) | Arabic (Egypt) (ar-EG) | Armenian (hy) | Bangla (bn) | Basque (eu) |
| Belarusian (be) | Bosnian (bs) | Bulgarian (bg) | Burmese (my) | Catalan (ca) |
| Chinese (Taiwan) (zh-TW) | Corsican (co) | Croatian (hr) | Czech (cs) | Danish (da) |
| Estonian (et) | Filipino (fil) | Finnish (fi) | French (Canada) (fr-CA) | Galician (gl) |
| Greek (el) | Gujarati (gu) | Haitian Creole (ht) | Hawaiian (haw) | Hebrew (he) |
| Hmong (hmn) | Hungarian (hu) | Icelandic (is) | Inuktut (Latin) (iu-Latn) | Irish (ga) |
| Javanese (jv) | Kannada (kn) | Kazakh (kk) | Khmer (km) | Kyrgyz (ky) |
| Lao (lo) | Latvian (lv) | Lithuanian (lt) | Luxembourgish (lb) | Macedonian (mk) |
| Malay (ms) | Malayalam (ml) | Maltese (mt) | Marathi (mr) | Mongolian (mn) |
| Norwegian (no) | Persian (fa) | Portuguese (Brazil) (pt-BR) | Portuguese (Portugal) (pt-PT) | Punjabi (pa) |
| Romanian (ro) | Samoan (sm) | Santali (Ol Chiki script) (sat) | Scottish Gaelic (gd) | Serbian (Cyrillic) (sr-Cyrl) |
| Serbian (Latin) (sr-Latn) | Sinhala (si) | Slovak (sk) | Slovenian (sl) | Sundanese (su) |
| Swahili (Kenya) (sw-KE) | Swahili (Tanzania) (sw-TZ) | Swedish (sv) | Tajik (tg) | Tamil (ta) |
| Telugu (te) | Tshiluba (Luba-Lulua) (lua) | Ukrainian (uk) | Urdu (ur) | Uyghur (ug) |

|  |  |  |
|:---|:---|:---|
| Amharic (am)$\leftrightarrow$Arabic (ar) | Amharic (am)$\leftrightarrow$Mandarin Chinese (zh) | Arabic (ar)$\leftrightarrow$Swahili (sw) |
| Cantonese (yue)$\leftrightarrow$Mandarin Chinese (zh) | Cantonese (yue)$\leftrightarrow$Taiwanese Mandarin (zh-Hant) | Chinese (zh-CN)$\to$Japanese (ja) |
| Czech (cs)$\to$German (de) | Czech (cs)$\to$Ukrainian (uk) | Mandarin Chinese (zh)$\leftrightarrow$Swahili (sw) |

[^1]: <https://kauldron.readthedocs.io/en/latest/>

[^2]: The model release also includes an interface for image translation, similar to the one for text translation.

[^3]: <https://github.com/google-research/google-research/tree/master/anthea>

[^4]: Now at Anthropic.
