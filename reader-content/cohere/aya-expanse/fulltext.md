---
id: cohere:aya-expanse
title: Aya Expanse: Combining Research Breakthroughs for a New Multilingual Frontier
source_url: https://cohere.com/research/aya
source_sha256: 025412374597063029515663609630cc3363a073157c0051bba97dfc107e9d3c
ocr_sha256: a8ce3c6503b5236c412d7c7c514e6df36ac8775c61b9767f803ccc1708a33a98
---

# Aya Expanse: Combining Research Breakthroughs for a New Multilingual Frontier

John Dang $^{\diamond 1}$, Shivalika Singh $^{\diamond 1}$, Daniel D'souza $^{\diamond 1}$, Arash Ahmadian $^{\diamond 1}$, Alejandro Salamanca $^{1}$, Madeline Smith $^{1}$, Aidan Peppin $^{1}$, Sungjin Hong $^{2}$, Manoj Govindassamy $^{2}$, Terrence Zhao $^{2}$, Sandra Kublik $^{2}$, Meor Amer $^{2}$, Viraat Aryabumi $^{2}$, Jon Ander Campos $^{2}$, Yi-Chern Tan $^{2}$, Tom Kocmi $^{2}$, Florian Strub $^{2}$, Nathan Grinsztajn $^{2}$, Yannis Flet-Berliac $^{2}$, Acyr Locatelli $^{2}$, Hangyu Lin $^{2}$, Dwarak Talupuru $^{2}$, Bharat Venkitesh $^{2}$, David Cairuz $^{2}$, Bowen Yang $^{2}$, Tim Chung $^{2}$, Wei-Yin Ko $^{2}$, Sylvie Shang Shi $^{2}$, Amir Shukayev $^{2}$, Sammie Bae $^{2}$, Aleksandra Piktus $^{2}$, Roman Castagné $^{2}$, Felipe Cruz-Salinas $^{2}$, Eddie Kim $^{2}$, Lucas Crawhall-Stein $^{2}$, Adrien Morisot $^{2}$, Sudip Roy $^{2}$, Phil Blunsom $^{2}$, Ivan Zhang $^{2}$, Aidan Gomez $^{2}$, Nick Frosst $^{1,2}$, Marzieh Fadaee $^{\star 1}$, Beyza Ermis $^{\star 1}$, Ahmet Üstün $^{\star 1}$, and Sara Hooker $^{\star 1}$

$^{1}$ Cohere For AI, $^{2}$ Cohere

Corresponding authors: Ahmet Üstün <ahmet@cohere.com>, Sara Hooker <sarahooker@cohere.com>

$^{\diamond}$ First authors. $^{\star}$ Principal senior advisors.

Released as a preprint on December 6, 2024

## Abstract

We introduce the Aya Expanse model family, a new generation of 8B and 32B parameter multilingual language models, aiming to address the critical challenge of developing highly performant multilingual models that match or surpass the capabilities of monolingual models. By leveraging several years of research at Cohere For AI and Cohere, including advancements in data arbitrage, multilingual preference training, and model merging, Aya Expanse sets a new state-of-the-art in multilingual performance. Our evaluations on the Arena-Hard-Auto dataset, translated into 23 languages, demonstrate that Aya Expanse 8B and 32B outperform leading open-weight models in their respective parameter classes, including Gemma 2, Qwen 2.5, and Llama 3.1, achieving up to a 76.6% win-rate. Notably, Aya Expanse 32B outperforms Llama 3.1 70B, a model with twice as many parameters, achieving a 54.0% win-rate. In this short technical report, we present extended evaluation results for the Aya Expanse model family and release their open-weights, together with a new multilingual evaluation dataset m-ArenaHard.

Aya Expanse 8B: https://hf.co/CohereForAI/aya-expanse-8b  
Aya Expanse 32B: https://hf.co/CohereForAI/aya-expanse-32b

m-ArenaHard Dataset: https://hf.co/datasets/CohereForAI/m-ArenaHard

![](images/484a7c0f471ae873934ee650a05d24049aa777bc3d3262538820015f3dccd55e.webp)

![](images/ad0d68c030728d19fa85cf2739a01333bc5857566c724e3a48f3a51798be570e.webp)  
Figure 1: Pairwise win-rates on m-ArenaHard averaged across 23 languages: We compare Aya Expanse 8B (left) with Gemma 2 9B, Llama 3.1 8B, Ministral 8B and Qwen 2.5 7B. Aya Expanse 32B (right) is compared with Gemma 2 27B, Qwen 2.5 32B, Mixtral 8x22B, and Llama 3.1 70B. We used the instruction-tuned version of all models.

## 1 Introduction

We introduce the Aya Expanse, a family of multilingual instruction-tuned language models that support 23 languages, built upon the recent Cohere's Command series $^{1}$.

$^{1}$ https://cohere.com/blog/command-series-0824 Developed by Cohere For AI and Cohere, the Aya Expanse models are an open-weights release of both 8-billion and 32-billion parameters that address the significant challenge of developing high-performance multilingual models that can rival their monolingual counterparts.

Despite notable advancements in large language models [OpenAI, 2023; Team et al., 2023; Gemini Team et al., 2024; Dubey et al., 2024; Yang et al., 2024], there remains a stark gap in the performance of models across multiple languages. Models achieve superior performance on languages that they are trained on [Kunchukuttan et al., 2021], however, this leads to biases against languages unseen during training [Schwartz et al., 2022; Kotek et al., 2023; Khandelwal et al., 2023; Vashishtha et al., 2023; Khondaker et al., 2023], and critical safety and security flaws for all users [Yong et al., 2023; Nasr et al., 2023; Li et al., 2023; Lukas et al., 2023; Deng et al., 2023]. Furthermore, languages that the models are not optimized for, require more tokens due to poor tokenization, leading to higher latency and cost which limits the use of this technology even further [Held et al., 2023; Durmus et al., 2023; Nicholas & Bhatia, 2023; Ojo et al., 2023].

The Aya Expanse model family seeks to mitigate this gap through a suite of innovative methodologies, including multilingual data arbitrage [Odumakinde et al., 2024], multilingual preference optimization and safety tuning [Dang et al., 2024; Aakanksha et al., 2024a], and model merging [Aakanksha et al., 2024b]. In this work, we provide extended evaluations for our work closing the language gap through Aya Expanse. As the main evaluation dataset, we use the Arena-Hard-Auto dataset [Li et al., 2024] and translate it into 23 languages to enable extensive testing across varied linguistic contexts. In addition to multilingual preference evaluation on m-ArenaHard and Dolly [Singh et al., 2024b] datasets, we report a series of multilingual academic benchmarks following to Üstün et al. [2024] and Aryabumi et al. [2024].

In direct head-to-head win rate evaluations across 23 languages, Aya Expanse 8B and 32B models outperform the similar-sized leading open-weight models by up to 76.6% win-rates against Gemma 2 9B and 27B [Gemini Team et al., 2024], Qwen 2.5 7B and 32B [Qwen Team, 2024], Mistral models [8B, 8x22B; Mistral Team, 2024a;b], and Llama 3.1 8B and 70B [Dubey et al., 2024] – even though the Llama's largest variant includes over twice as many parameters than our 32B. Additionaly, in multilingual academic benchmarks, Aya Expanse models achieve a significant advancement compared to their predecessor Aya 23 models [Aryabumi et al., 2024] up to 16% increase in language understanding and 1.8x increase in mathematical reasoning, enabling competitive performance with the other open-weight models.

We release open-weights for Aya Expanse 8B and 32B together with m-ArenaHard, the translated Arena-Hard-Auto dataset. By making these resources available, we aim to accelerate progress in the field of multilingual AI and support the development of more inclusive language technologies.

## 2 Post-Training Recipe

Our post-training recipe for Aya Expanse leverages critical details from research papers we have released. We briefly describe these core drivers of performance below, and refer the reader to the original manuscripts for a more detailed understanding.

### 2.1 Synthetic Data Generation through Data Arbitrage

The use of synthetic data – data generated by an expert or “teacher” model to train another model – has become increasingly central to the development of LLMs, particularly as model training has exhausted current data sources. However, for multilingual data, especially with low-resource languages, there are few good examples of teacher models, creating an extra added challenge to leveraging synthetic data. Furthermore, recent research has suggested that an over-reliance on synthetic data leads to model collapse [Shumailov et al., 2024].

In our recent work [Odumakinde et al., 2024], we demonstrate that these limitations can be addressed through “data arbitrage” – strategically sampling from a pool of teacher models. This approach has important implications as it challenges the traditional reliance on a single-teacher model for generating synthetic data. Instead, data arbitrage leverages performance variations among a pool of models. Although this technique is applicable to any domain, it is particularly suited to the multilingual setting, where the absence of a universally effective teacher that excels across all languages presents significant challenges. In the creation of high-quality synthetic multilingual datasets, multilingual arbitrage proves valuable by utilizing a diverse pool of models to strategically sample different parts of the data distribution for improved multilingual generations.

We first train a model pool for groups of languages and employ an Arbiter to evaluate and select the optimal generation. The Arbiter here is an internal Reward Model to score the model generations. In Reward-Based Routing, for each prompt in a given language, we generate completions from all models in the pool and score them using the reward model. The completion with the highest score is chosen as the final completion for that prompt. As shown in Figure 3 (Section 5.1), Aya Expanse 8B model, even at the SFT stage trained with Multilingual Arbitrage, had over $9.1\%$ improvement in win-rate measured against Gemma 2 9B compared to the previous Aya 23 model [Aryabumi et al., 2024], demonstrating the effectiveness of this approach in leveraging diverse model strengths

across languages.

### 2.2 Iterative Multilingual Preference Training

Following supervised fine-tuning, alignment to human preferences is a key step for training today's state-of-the-art LLMs. Although heavily adopted, it is known that preference training is already challenging in a monolingual setting [Casper et al., 2023; Ahmadian et al., 2024]. Maximizing gains from preference training in a multilingual setting introduces even more challenges. The vast majority of existing preference datasets are exclusively English and the few existing multilingual preference datasets are often of low-quality. Moreover, modeling many diverse languages simultaneously is known to be a difficult optimization problem where naively optimizing for performance in some languages often leads to regressions in performance in other languages.

In several recent works [Dang et al., 2024; Aakanksha et al., 2024a] we explore extending preference training to a massively multilingual setting. In our recent work [Dang et al., 2024], we leverage a novel synthetic data generation technique to construct high-quality multilingual preference data pairs by contrasting in-language completions from a highly performant multilingual LLM with lower quality completions translated from English which were generated by a weaker model. This steers our model away from generating low-quality multilingual completions which often contain undesirable artifacts, such as those introduced by poor translation. We show that this method unlocks substantial gains in performance across all languages and often also results in gains for languages not included in the preference training data.

While Dang et al. [2024] also show that preference training with online data outperforms its offline variant, during training of Aya Expanse, we found that the combination of first preference-training with offline data followed by preference-training with online data to be better than either online or offline training alone. In the first preference training stage, we train on data curated by taking the highest and lowest reward responses from the Arbitrage stage as the chosen and rejected completions, which makes the first stage of DPO training offline.

After offline preference training, we run online iterative DPO, where we sample multiple online generations for each prompt from the model trained during the last iteration, rank these generations with an internal Reward Model, and then further train on these preference pairs. For both models, we repeat this process for 3 iterations as we found that going beyond 3 iterations led to minimal gains at the cost of additional re-tuning parameters like regularization coefficient ( $\beta$ ) and sometimes introduced reward hacking behavior. Overall, for Aya Expanse 8B, the combination of offline and online preference training on top of the model trained with arbitrage, led to 7.1% additional gains in win rate against Gemma 2 9B (Figure 3, Section 5.1).

### 2.3 Model Merging

A reappearing problem throughout any post-training (and pre-training) pipeline, whether it consists of a single stage such as SFT, or a more complex multi-stage optimization pipeline, such as our pipeline above, is choosing the right data mixtures for training. The intricacies of this process demand considerable effort in fine-tuning hyperparameters and data combinations. Merging multiple models is an alternative approach for enabling complex multi-tasking at a reduced aggregate computational cost. In Aya Expanse, we directly build on the findings of our recent research paper [Aakanksha et al., 2024b] and apply merging in both the Arbitrage phase, and at each iteration of preference training.

When training multiple separate models with the goal of merging, it is important to maximize diversity between checkpoints. However, this should be balanced with ensuring that each individual model within the pool achieves high performance. To balance these objectives, we maximize diversity between checkpoints by training models for different language families. This takes advantage of cross-lingual transfer which often provides significant performance benefits while ensuring that linguistic differences provide sufficient differentiation between checkpoints.

Naively, one could split-train a model for each language and then merge, but this does not achieve the same benefits we observe from cross-lingual transfer. To improve robustness in merging, we include some shared languages across each cluster (English, Spanish, and French). In the final recipe, we used multiple stages of merging runs trained on different clusters of data, and checkpoints within the same run.

In addition to weighted linear averaging, we experiment with multiple merging techniques, namely SLERP [Shoemake, 1985], TIES-merging [Yadav et al., 2023], and DARE-TIES [Yu et al., 2024]. However, we found weighted averaging to be the most consistent method. As a result, we use weighted averaging throughout the pipeline. Interestingly, we observed significantly larger gains from merging at the 32B scale compared to the 8B scale – up to 3x. This is in line with recent work suggesting merging to be more effective at scale [Yadav et al., 2024].

## 3 Model Architecture and Experimental Details

The Aya Expanse model family is based on the recent Cohere Command series $^{2}$ which are pre-trained using a data mixture that includes texts from 23 languages. These 23 languages are: Arabic, Chinese (simplified & traditional), Czech, Dutch, English, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Korean, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Turkish, Ukrainian and Vietnamese.

$^{2}$ https://cohere.com/blog/command-series-0824

Regarding the models used as the base for Aya Expanse, the 8B model is trained with a maximum context length of 8K, while the 32B model is trained with a maximum context length of 128K. Similar to previous Aya 23 models [Aryabumi et al., 2024], both 8B and 32B models use SwiGLU activation function [Shazeer, 2020], RoPE positional embeddings [Su et al., 2021] and grouped-query attention [Ainslie et al., 2023]. For the instruction fine-tuning, we format prompt-completion pairs by using the chat template that is described in Aryabumi et al. [2024] where roles (user, chatbot), and chat turns are demonstrated with special tokens.

## 4 Multilingual Evaluation

To measure the multilingual performance of Aya Expanse models and compare them to other models, we follow the comprehensive evaluation framework introduced by Üstün et al. [2024]. We follow the same methodology and implementation used by Aryabumi et al. [2024] and also include a new dataset, m-ArenaHard, to evaluate open-ended generation performance in addition to Dolly [Singh et al., 2024b]. Details of evaluation categories are as follows:

<table><tr><td>Task</td><td>Dataset</td><td></td><td>Metric</td><td>Languages</td></tr><tr><td colspan="5">DISCRIMINATIVE TASKS</td></tr><tr><td>Coreference Resolution</td><td>XWinograd [Muennighoff et al., 2023]</td><td>0-shot</td><td>Acc.</td><td>6</td></tr><tr><td rowspan="2">Sentence Completion</td><td>XCOPA [Ponti et al., 2020]</td><td>0-shot</td><td>Acc.</td><td>11</td></tr><tr><td>XStoryCloze [Lin et al., 2021]</td><td>0-shot</td><td>Acc.</td><td>10</td></tr><tr><td rowspan="2">Language Understanding</td><td>Global-MMLU [Singh et al., 2024a]</td><td>5-shot</td><td>Acc.</td><td>23</td></tr><tr><td>INCLUDE [Romanou et al., 2024]</td><td>0-shot</td><td>Acc.</td><td>44</td></tr><tr><td colspan="5">GENERATIVE TASKS</td></tr><tr><td>Translation</td><td>FLORES-200 [Goyal et al., 2021; NLLB-Team et al., 2022]</td><td>0-shot</td><td>chrF++, xCOMET</td><td>23</td></tr><tr><td>Mathematical Reasoning</td><td>MGSM [Shi et al., 2023]</td><td>5-shot</td><td>Acc.</td><td>7</td></tr><tr><td rowspan="2">Open-Ended Generation</td><td>Multilingual ArenaHard</td><td>0-shot</td><td>win-rate</td><td>23</td></tr><tr><td>Dolly Human-edited &amp; Machine-translated [Singh et al., 2024b]</td><td>0-shot</td><td>win-rate</td><td>23</td></tr></table>

Table 1: Comprehensive evaluation suite including 8 datasets, 6 task categories for up to 23 languages: Datasets considered for evaluation following [Üstün et al., 2024; Aryabumi et al., 2024]. Additionally, we included multilingual ArenaHard which is a translated version of the original Arena-Hard-Auto dataset [Li et al., 2024]. We limit the evaluation languages only to the ones that are included in 23 languages, except for XWinograd, XCOPA, XStoryCloze and INCLUDE where we use all the available languages.

1. Preference evaluation: We measure the open-ended generation capabilities of the models through preference evaluation using LLM-as-a-Judge following the previous work [Rafailov et al., 2023b; Dubois et al., 2023; Kim et al., 2023; Üstün et al., 2024]. In particular, Üstün et al. [2024] shows a high correlation between LLML-judge and human annotators for multilingual evaluation. As LLM-judge, we experimented with both GPT-4o-mini and GPT-4o. As GPT-4o-mini results significantly differ from GPT-4o where GPT-4o-mini as a judge was biased towards Aya Expanse, we opt for GPT-4o to report final results. $^{3}$.

$^{3}$ We used gpt-4o-2024-08-06 as our judge model. Details: https://platform.openai.com/docs/models/gpt-4o We compare models for all 23 languages that Aya Expanse covers using two different datasets:

(a) Multilingual ArenaHard: We translate the original 500 English LMARENA (formerly LMSYS) Arena-Hard-Auto prompts into the other 22 languages supported by Aya Expanse using Google Translate API $^{4}$.

$^{4}$ Google Translate API v3 docs: https://cloud.google.com/translate/docs/advanced/translating-text-v3 In contrast to the original Arena-Hard-Auto benchmark [Li et al., 2024] which measures win-rate against baseline completions from GPT-4-0314 with GPT-4-Turbo as a judge, we measure win-rates against the other models' generations directly using GPT-4o as a judge to get a more direct comparison with how well Aya Expanse performs across 23 languages with a newer, higher-quality judge model.

(b) Dolly Evaluation Sets: We use dolly-machine-translated test set [Singh et al., 2024b] which is a held-out test set of 200 instances from the Dolly-15k dataset [Conover et al., 2023] translated into 101 languages. This test set was curated by multiple annotators to avoid the inclusion of any culturally specific or geographic references, intending to minimize estimations of performance that require specific cultural or geographic knowledge. For 6 languages (French, Spanish, Serbian, Russian, Arabic, Hindi), we use dolly-human-edited test set [Singh et al., 2024b], which are improved versions of the dolly-machine-translated where automatic translations are post-edited by professional compensated human annotators to correct any possible translation issues.

We use the same prompt for eliciting GPT-4o preferences as specified by Üstün et al. [2024].

2. Discriminative tasks: Following Aryabumi et al. [2024], we evaluate on XWinograd [Muen-nighoff et al., 2023], XCOPA [Ponti et al., 2020], and XStoryCloze [Lin et al., 2021]. We use zero-shot evaluation. Note that these evaluation tasks are completely unseen and there is no dataset in the training mixture from the same task categories.

3. General purpose language understanding: We evaluate the general language understanding of Aya Expanse models using Global-MMLU [Singh et al., 2024a] in a 5-shot evaluation setting, ensuring the dataset is not seen during training. Global-MMLU is an improved version of the original MMLU dataset [Hendrycks et al., 2020], which consists of 13,062 questions across 57 tasks covering STEM, humanities, and social sciences. It expands evaluation coverage to 42 languages by translating the English dataset into 41 additional languages ranging from low- to high-resource. Initial translations were performed using Google Translate API and then refined through contributions from compensated professional and community annotators, ensuring high-quality translations and addressing cultural biases in the original dataset. For this evaluation, we focus on the 23 languages supported by the Aya Expanse models.

Additionally, to measure improvement from Aya 23 models [Aryabumi et al., 2024] to Aya Expanse, we use INCLUDE [Romanou et al., 2024] dataset that consists of 22,637 questions extracted from in-language local academic and professional exams in 44 languages.

4. Multilingual mathematical reasoning: We use Multilingual Grade School Math (MGSM) Benchmark [Shi et al., 2023] to evaluate multilingual mathematical reasoning. MGSM consists of 250 problems from the GSM8K benchmark [Cobbe et al., 2021], which are human-translated into 10 languages. We pick the subset of 7 MGSM languages (English, German, Spanish, French, Japanese, Russian, Chinese), which are covered by Aya Expanse models. We use questions with answers followed by CoT prompt (5-shot) in the same language (native\_cot) and strict-match score as the evaluation metric following Shi et al. [2023].

5. Machine Translation: We evaluate model performance in machine translation on FLORES-200 [NLLB-Team et al., 2022]. For FLORES, we use all 22 languages (X $\leftrightarrow$ English) based on the language coverage of Aya Expanse models. As the evaluation metrics, we report both chrF++ [Popović, 2017], and xCOMET-XL [Guerreiro et al., 2024] $^{5}$ scores as it is one of the best-performing metrics for the machine translation evaluation strongly outperforming chrF++ in assessing translation capabilities [Freitag et al., 2024].

$^{5}$ https://huggingface.co/Unbabel/XCOMET-XL

### 4.1 Model Comparisons

We benchmark Aya Expanse models against leading open-weight models in both 8B and 32B parameter classes. Additionally, for Aya Expanse 32B, we also compared it with Mixtral 8x22B and Llama 3.1 70B even though these models include many more parameters. We briefly describe these models below.

![](images/7513ec982750b9567f843c3ad4214af07c0a75ba141fceb34ef171fccc2b9d88.webp)

![](images/280af03c63cdc88b073ffcefb53d74264cb191261b09bba29f5aba6b75d5fb17.webp)  
Figure 2: Pairwise win-rates on Dolly evaluation set [Singh et al., 2024b] averaged across 23 languages: We compare Aya Expanse 8B (left) with Gemma 2 9B, Llama 3.1 8B, Ministral 8B and Qwen 2.5 7B. Aya Expanse 32B (right) is compared with Gemma 2 27B, Qwen 2.5 32B, Mixtral 8x22B and Llama 3.1 70B. We used the instruct fine-tuned (via SFT and RLHF) version of all models.

1. Aya 23 (8B and 35B) [Aryabumi et al., 2024]: 8B and 35B parameter variants of our previous generation Aya 23 models. These models are optimized for 23 languages same as Aya Expanse models through supervised instruction fine-tuning.

2. Llama-3.1-Instruct (8B and 70B) [Dubey et al., 2024]: 8B and 70B parameter variants from the Llama 3.1 model released in July 2024. These models have also undergone alignment via Direct Preference Optimization (DPO; [Rafailov et al., 2023a]) and officially support English, German, French, Italian, Portuguese, Hindi, Spanish, and Thai.

3. Gemma-2-IT (9B and 27B) [Gemini Team et al., 2024] 9B and 27B parameter variants from the Gemma 2 model released in June 2024. These models have undergone alignment via RLHF[Ouyang et al., 2022] in addition to the SFT stage. Although they officially do not claim multilingual capability, they are often strong contenders in the setting.

4. Ministral-8B-Instruct-2410 [Mistral Team, 2024a]: A multilingual 8B instruction fine-tuned model released in October 2024 by Mistral AI. They officially support English, French, German, Spanish, Italian, Portuguese, Chinese, Japanese, Russian and Korean.

5. Mixtral-8x22B-Instruct-v0.1 [Mistral Team, 2024b]: A sparse Mixture-of-Experts(MoE) model released in August 2024. This model includes a total of 141B parameter where 39B active parameters is used per token. It supports English, French, Italian, German, and Spanish.

6. Qwen-2.5-Instruct (7B and 32B) [Qwen Team, 2024]: 7B and 32B parameter variants from the Qwen 2.5 models released in September 2024. They have been instruction fine-tuned and support 29 languages including Chinese, English, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, and more.

![](images/4d697bfc6ad057396e2a3eea313031dd249e44945e2bf66448f604720aaadd64.webp)

![](images/e2f4e6f0ce230848b1144b1f13a7eb7558e7c5b1b35bcb7f0bc247106104f560.webp)  
Figure 3: Improvement with Aya Expanse models through Aya post-training recipe compared to their predecessor Aya 23 models: On the left, we show win-rates against Gemma 2 9B on m-ArenaHard for each post-training step of Aya Expanse 8B and compared with Aya 23 8B [Aryabumi et al., 2024]. On the right, we compare Aya Expanse models with the previous Aya 23 model on academic benchmarks, showing significant improvement, especially for MGSM, Global-MMLU, and INCLUDE.

## 5 Results

### 5.1 Pairwise Model Comparisons for Open-ended Generations

Figure 1 and Figure 2 show pairwise win rates averaged across 23 languages between Aya Expanse models and the strong open-weight models, on m-ArenaHard and Dolly evaluation sets respectively. Overall, both Aya Expanse 8B and 32B models outperform all of the other models compared in their parameter class on both datasets.

m-ArenaHard win rates. On m-ArenaHard (Figure 1) where prompts are selected from hard and diverse instructions for high separability between models [Li et al., 2024], Aya Expanse 8B outperforms other models up to 70.6% win rate (vs Llama-3.1 8B). Among the models compared, Qwen-2.5 7B and Gemma-2 9B are the most competitive models where Aya Expanse 8B outperforms them by 55.7% and 60.4% win rates respectively.

For the larger scale frontier models, Aya Expanse 32B achieves up to 76.6% win rate (vs Mixtral 8x22B) on m-ArenaHard. Compared to the most competitive models, Gemma-2 27B and Qwen-2.5 32B, Aya Expanse achieves 51.8% and 53.6% win rates respectively. Remarkably, Aya Expanse 32B demonstrates superior performance against Llama-3.1 70B, achieving a 54.0% win rate, even though Llama includes over twice as many parameters.

Dolly win rates. On Dolly evaluation set [Singh et al., 2024b], we find that both 8B and 32B Aya Expanse models perform much better than other models compared to m-ArenaHard, where our 8B model achieves up to 83.9% win rate (vs. Llama-3.1 8B) and 32B achieves up to 89.9% win rate (vs Mixtral 8x22B). We relate the difference in win rates between m-ArenaHard and Dolly to the lesser degree of difficulty for evaluation prompts and the use of instructions from the same distribution (Dolly training set) in our training.

Consistent improvement across languages. While Aya Expanse outperforms the other openweight models compared averaged across 23 languages, we find that Aya Expanse models also perform well individually in all 23 languages. As an example, in Figure 4, we show language-specific win-rates on m-ArenaHard for Aya Expanse 8B against Gemma 2 9B for selected 8 diverse languages. Aya Expanse 8B outperforms Gemma 2 9B across all languages, including English, showing that it is possible to improve performance for many languages more equitably without sacrificing performance on high-resource languages like English.

## Step-by-step improvement with unified post-training recipe.

As described in Section 2, our post-training recipe consists of multilingual data arbitrage for supervised fine-tuning, [Odumakinde et al., 2024], multilingual preference optimization [Dang et al., 2024], and model merging [Aakanksha et al., 2024b] in both SFT and each iteration of preference training. Figure 3 (left), we show the performance of Aya Expanse 8B on m-ArenaHard after each of these steps together with Aya 23 8B [May release; Aryabumi et al., 2024], compared to Gemma-2 9B as one of the most competitive model to ours.

![](images/967daf38e7f659899dd7612a88dbeabea26ea32b1086a9d63245ac8178e19d7d.webp)  
Figure 4: Language-specific win-rates on m-ArenaHard: Aya Expanse 8B performance against Gemma 2 9B for 8 diverse languages.

Aya Expanse 8B, even at the SFT stage, trained with multilingual arbitrage, had over 9.1% (48.2% vs 39.1%) improvement in win rate measured against Gemma 2 9B compared to the previous Aya 23 model, demonstrating the effectiveness of this approach. Model merging at this stage enables a further 5.1% improvement in win rate and finally, the combination of offline and online preference training leads to 7.1% additional gains in win rate against Gemma 2 9B. Overall, with our unified post-training recipe, Aya Expanse 8B achieves a 60.4% win rate against Gemma 2 9B where it shows a 20.3% increase compared to the previous Aya 23 model.

Difference between GPT-4o and GPT-4o-mini. We found that using GPT-4o-mini as a judge significantly biased win-rate results towards Aya Expanse by up to 10%. For instance, Aya Expanse 8B achieves a win rate 9.3% higher when using GPT-4o-mini as a judge against Gemma 29B, compared with GPT-4o as a judge. To avoid such biases, we report more conservative results where we use GPT-4o as a judge.

### 5.2 Multilingual Language Understanding

Discriminative benchmarks. Table 2 and 3 include aggregated results for discriminative benchmarks for 8B and 32B model scales. We report the average score across XCOPA [Ponti et al., 2020], XStoryCloze [Lin et al., 2021], and XWinoGrad [Muennighoff et al., 2023] where we compute 0-shot performance for all languages present for each dataset.

At the 8B parameter class, while Gemma 2 9B performs best with 73.5 accuracy, Aya Expanse

<table><tr><td></td><td>DISCRIMINATIVE(0-shot, Acc.)</td><td>GLOBAL-MMLU(5-shot, Acc.)</td><td>MGSM(5-shot, Acc.)</td><td>TRANSLATION (X↔E)(chrF++)</td><td>(xCOMET)</td></tr><tr><td>Aya-23-8B (May)</td><td>67.6</td><td>48.1</td><td>36.5</td><td>55.3</td><td>91.7</td></tr><tr><td>Llama-3.1-8B</td><td>69.7</td><td>54.5</td><td>63.0</td><td>53.7</td><td>88.4</td></tr><tr><td>Ministral-8B</td><td>70.8</td><td>52.3</td><td>55.1</td><td>41.6</td><td>86.3</td></tr><tr><td>Gemma-2-9B</td><td>73.5</td><td>62.6</td><td>59.6</td><td>57.0</td><td>91.8</td></tr><tr><td>Qwen-2.5-7B</td><td>68.9</td><td>62.8</td><td>55.1</td><td>42.8</td><td>71.9</td></tr><tr><td>Aya-Expanse-8B</td><td>70.3</td><td>53.7</td><td>67.0</td><td>57.2</td><td>93.2</td></tr></table>

Table 2: Academic multilingual benchmark results for 8-billion model class: Evaluation setup includes the discriminative language understanding tasks (XWinograd, XCOPA, XStoryCloze), multilingual MMLU, MGSM, and machine translation. We compare Aya Expanse with Aya 23 (May release), Llama 3.1, Ministral, Gemma 2, and Qwen 2.5. All the competitor models are instruct fine-tuned (via SFT and RLHF).

8B achieves an accuracy of 70.3, competitive with Ministral 8B and outperforming Llama 3.1 8B and Qwen 2.5 7B. Notably, Aya Expanse 8B shows a 2.7 accuracy increase compared to Aya 23 8B [Aryabumi et al., 2024]. At the larger parameter scale, Aya Expanse 32B achieves an accuracy of 72.6, very competitive with Qwen 2.5 32B (73.4 Acc.) and Gemma 2 27B (72.9 Acc.) which includes a similar number of parameters. Llama 3.1 70B has the highest performance in this evaluation category, potentially leveraging a larger parameter count. Similar to the 8B scale, Aya Expanse 32B achieves a 1.8 accuracy increase compared to the previous Aya 23 35B model.

Global-MMLU. We report overall performance across 23 languages using both culturally agnostic and culturally sensitive subsets following [Singh et al., 2024a]. Table 2 and 3 report results for the performance on 8B and 32B model scales.

At the 8B scale, Qwen 2.5 7B and Gemma 2 9B show the highest result with 62.8 and 62.6 5-shot accuracies. Aya Expanse 8B achieves 53.7 accuracy, competitive with Llama 3.1 (54.5 Acc.) and outperforming Ministral 8B and previously released Aya 23 8B models. At the larger scale, Qwen 2.5 32B and Llama 3.1 70B share the top performance with 75.0 accuracy. Aya Expanse 32B with 66.9 accuracy performs close to Gemma 2 27B (68.3 Acc.) and outperforms both Mixtral 8x22B and Aya 23 35B. Similar to the other discriminative benchmarks, Aya Expanse models significantly improve multilingual MMLU scores or previous Aya 23 models: 5.6 and 9.0 increase in 5-shot accuracy for the 8B and 32B models respectively.

INCLUDE. To compare Aya Expanse models with their predecessor Aya 23 models, we use the INCLUDE-base benchmark [Romanou et al., 2024] and use CoT prompting (0-shot) in the same language (native\_cot). We report accuracy. As shown in Figure 3 (right), Aya Expanse models show significant improvement over Aya 23 models. Concretely, Aya Expanse outperforms Aya 23 by 3.2 accuracy (37.2 vs 34.0) at 8B parameters and by 5.7 accuracy (51.4 vs 45.7) at 32B parameters scale.

<table><tr><td></td><td>DISCRIMINATIVE(0-shot, Acc.)</td><td>GLOBAL-MMLU(5-shot, Acc.)</td><td>MGSM(5-shot, Acc.)</td><td>TRANSLATION (X↔E)(chrF++)</td><td>(xCOMET)</td></tr><tr><td>Aya-23-35B (May)</td><td>70.8</td><td>57.9</td><td>53.7</td><td>57.8</td><td>93.1</td></tr><tr><td>Llama-3.1-70B</td><td>75.3</td><td>75.0</td><td>78.0</td><td>54.2</td><td>88.3</td></tr><tr><td>Mixtral-8x22B</td><td>71.9</td><td>63.1</td><td>68.1</td><td>50.8</td><td>83.2</td></tr><tr><td>Gemma-2-27B</td><td>73.4</td><td>68.3</td><td>61.5</td><td>57.0</td><td>92.0</td></tr><tr><td>Qwen-2.5-32B</td><td>72.9</td><td>75.0</td><td>59.7</td><td>45.9</td><td>76.2</td></tr><tr><td>Aya-Expanse-32B</td><td>72.6</td><td>66.9</td><td>73.4</td><td>58.8</td><td>93.5</td></tr></table>

Table 3: Academic multilingual benchmark results for 32-billion model class: Evaluation setup includes the discriminative language understandign tasks (XWinograd, XCOPA, XStoryCloze), multilingual MMLU, MGSM and machine translation. We compare Aya Expanse with Aya 23 (May release), Llama 3.1, Mixtral, Gemma 2 and Qwen 2.5. All the competitor models are instruct fine-tuned (via SFT and RLHF). Note that both Mixtral (141B total, 39B active) and Llama 3.1 (70B) includes over twice as many parameters than Aya Expanse models in this comparison.

### 5.3 Multilingual Mathematical Reasoning

Multilingual Grade School Math Benchmark (MGSM) is the academic benchmark that the Aya Expanse models achieve a large improvement compared to their predecessor Aya 23 models. As shown in Table 2 and 3, Aya Expanse 8B achieves over twice the accuracy compared to Aya 23 8B (36.6 vs 67.0) and Aya Expanse 32B shows 19.7 accuracy increase over Aya 23 35B. These significant improvements are the results of our improved post-training recipe.

Compared to the other models, the Aya Expanse model performs best in their parameter class in this task. Aya Expanse 8B with 67.0 accuracy outperforms all other models in the 8B parameter class. Similarly, Aya Expanse 32B with 73.4 accuracy outperforms Qwen 2.5 32B (59.7 Acc.) and Gemma 2 27B (61.5 Acc.). From the models compared, only Llama 3.1 70B performs better than Aya Expanse 32B (78.0 vs 73.4), however, it has over twice as many parameters.

### 5.4 Machine Translation

As the final category, we evaluate the machine translation performance of Aya Expanse models and the other models on FLORES [Goyal et al., 2022; NLLB-Team et al., 2022]. Table 2 and 3 report average chrF++ and xCOMET for 22 language pairs in both X→English and English→X directions. In this category, Aya Expanse models achieve the best performance in both 8B and 32B parameter classes.

At the 8B scale, Aya Expanse 8B outperforms the second-best model Gemma 2 9B by 0.2 chrF++ (57.2 vs 57.0) and 1.4 xCOMET score (93.2 vs 91.8) a strong improvement equivalent to an effect size of +2.9 BLEU, as shown by Kocmi et al. [2024]. Notably after these two models, Aya 23 8B still performs as the third-best model significantly outperforming Llama 3.1 8B, Qwen 2.5 7B, and Ministral 8B.

At the 32B parameter scale, Aya Expanse 32B shows the top performance with 58.8 chrF++ and

93.5 xCOMET scores while Aya 23 35B achieves the second-best performance (57.8 chrF++, 93.1 xCOMET). Gemma 2 27 follows these two models with competitive performance, however, the other models fall significantly behind, including the ones that have many more parameters such as Llama 3.1 70B and Mixtral 8x22B.

## 6 Conclusion

Although there have been significant advancements in language technologies recently, this progress remains primarily focused on English. To address this gap, we present the Aya Expanse model family, which is developed through a suite of innovative methodologies, including multilingual data arbitrage [Odumakinde et al., 2024] which strategically samples from a diverse pool of teacher models to generate high-quality synthetic multilingual datasets, multilingual preference optimization and safety tuning [Dang et al., 2024; Aakanksha et al., 2024a] which enhance model alignment with human preferences across languages, and model merging [Aakanksha et al., 2024b] that optimize performance by leveraging cross-lingual transfer and diversity among language families. These innovations have empowered us to create models that not only excel in multiple languages but also sustain competitive performance across a diverse array of tasks. Our evaluations show that Aya expanse models as a result of these technological innovations, establish a new frontier in multilingual performance. By making these model weights publicly available, we aim to contribute to future research and further this crucial mission.

## 7 Acknowledgements

We thank the Hugging Face team for helping us with our open-weights release including Omar Sanseviero, Pedro Cuenca, Vaibhav Srivastav, Lysandre Debut, Aritra Roy Gosthipaty.

Thanks to colleagues who have supported various aspects of this project: Aidan Peppin, Arielle Bailey, Sarah Elsharkawy, Julia Kreutzer, Kosta Starostin, Sitong Sun, Aakanksha, Seraphina Goldfarb-Tarrant, Kelly Marchisio, Walter Beller-Morales, Anubhav Sachan, Saurabh Dash, Sebastian Ruder, Manuel Nader, Bolaji Agunbiade, Marwan Ahmed, Morgan Normal, Jerald Aguilar, Josh Gartner, Kyle Lastovica, Wojciech Kryscinski, Johnny Nguyen, Kate Svetlakova, Adam Sinton, Ana Cismaru, Lisa Alazraki, Jay Alamar, Sandrine Vaillancourt, Isabelle Camp. We thank Cohere and Cohere For AI teams for support across multiple Aya releases. Finally, we thank Cohere For AI Community for testing the models throughout the model release.

## References

Aakanksha, Arash Ahmadian, Beyza Ermis, Seraphina Goldfarb-Tarrant, Julia Kreutzer, Marzieh Fadaee, Sara Hooker, et al. The multilingual alignment prism: Aligning global and local preferences to reduce harm. arXiv preprint arXiv:2406.18682, 2024a.

Aakanksha, Arash Ahmadian, Seraphina Goldfarb-Tarrant, Beyza Ermis, Marzieh Fadaee, and Sara Hooker. Mix data or merge models? optimizing for diverse multi-task learning, 2024b.

Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, and Sara Hooker. Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar

(eds.), Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 12248–12267, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.662. URL https://aclanthology.org/2024.acl-long.662.

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints, 2023.

Viraat Aryabumi, John Dang, Dwarak Talupuru, Saurabh Dash, David Cairuz, Hangyu Lin, Bharat Venkitesh, Madeline Smith, Jon Ander Campos, Yi Chern Tan, Kelly Marchisio, Max Bartolo, Sebastian Ruder, Acyr Locatelli, Julia Kreutzer, Nick Frosst, Aidan Gomez, Phil Blunsom, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. Aya 23: Open weight releases to further multilingual progress, 2024.

Stephen Casper, Xander Davies, Claudia Shi, Thomas Krendl Gilbert, Jérémy Scheurer, Javier Rando, Rachel Freedman, Tomasz Korbak, David Lindner, Pedro Freire, Tony Wang, Samuel Marks, Charbel-Raphaël Segerie, Micah Carroll, Andi Peng, Phillip Christoffersen, Mehul Damani, Stewart Slocum, Usman Anwar, Anand Siththaranjan, Max Nadeau, Eric J. Michaud, Jacob Pfau, Dmitrii Krasheninnikov, Xin Chen, Lauro Langosco, Peter Hase, Erdem Bıyık, Anca Dragan, David Krueger, Dorsa Sadigh, and Dylan Hadfield-Menell. Open problems and fundamental limitations of reinforcement learning from human feedback, 2023.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.

Mike Conover, Matt Hayes, Ankit Mathur, Jianwei Xie, Jun Wan, Sam Shah, Ali Ghodsi, Patrick Wendell, Matei Zaharia, and Reynold Xin. Free dolly: Introducing the world's first truly open instruction-tuned llm, 2023. URL https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm.

John Dang, Arash Ahmadian, Kelly Marchisio, Julia Kreutzer, Ahmet Üstün, and Sara Hooker. Rlhf can speak many languages: Unlocking multilingual preference optimization for llms, 2024.

Yue Deng, Wenxuan Zhang, Sinno Jialin Pan, and Lidong Bing. Multilingual jailbreak challenges in large language models. arXiv preprint arXiv:2310.06474, 2023.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Yann Dubois, Xuechen Li, Rohan Taori, Tianyi Zhang, Ishaan Gulrajani, Jimmy Ba, Carlos Guestrin, Percy Liang, and Tatsunori B Hashimoto. Alpacafarm: A simulation framework for methods that learn from human feedback. arXiv preprint arXiv:2305.14387, 2023.

Esin Durmus, Karina Nyugen, Thomas I. Liao, Nicholas Schiefer, Amanda Askell, Anton Bakhtin, Carol Chen, Zac Hatfield-Dodds, Danny Hernandez, Nicholas Joseph, Liane Lovitt, Sam McCandlish, Orowa Sikder, Alex Tamkin, Janel Thamkul, Jared Kaplan, Jack Clark, and Deep Ganguli. Towards measuring the representation of subjective global opinions in language models. arXiv, abs/2306.16388, 2023.

Markus Freitag, Nitika Mathur, Daniel Deutsch, Chi-Kiu Lo, Eleftherios Avramidis, Ricardo Rei, Brian Thompson, Frederic Blain, Tom Kocmi, Jiayi Wang, David Ifeoluwa Adelani, Marianna Buchicchio, Chrysoula Zerva, and Alon Lavie. Are LLMs breaking MT metrics? results of the WMT24 metrics shared task. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz (eds.), Proceedings of the Ninth Conference on Machine Translation, pp. 47–81, Miami, Florida, USA, November 2024. Association for Computational Linguistics. URL https://aclanthology.org/2024.wmt-1.2.

Gemma Gemini Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, Shreya Pathak, Laurent Sifre, Morgane Rivière, Mihir Sanjay Kale, Juliette Love, et al. Gemma: Open models based on gemini research and technology. arXiv preprint arXiv:2403.08295, 2024.

Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc'Aurelio Ranzato, Francisco Guzman, and Angela Fan. The flores-101 evaluation benchmark for low-resource and multilingual machine translation. arXiv, abs/2106.03193, 2021.

Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc'Aurelio Ranzato, Francisco Guzmán, and Angela Fan. The Flores-101 evaluation benchmark for low-resource and multilingual machine translation. Transactions of the Association for Computational Linguistics, 10:522–538, 2022. doi: 10.1162/tacl\_a\_00474. URL https://aclanthology.org/2022.tacl-1.30.

Nuno M Guerreiro, Ricardo Rei, Daan van Stigt, Luisa Coheur, Pierre Colombo, and André FT Martins. xcomet: Transparent machine translation evaluation through fine-grained error detection. Transactions of the Association for Computational Linguistics, 12:979–995, 2024.

William Held, Camille Harris, Michael Best, and Diyi Yang. A material lens on coloniality in nlp. arXiv, abs/2311.08391, 2023.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In International Conference on Learning Representations, 2020.

Khyati Khandelwal, Manuel Tonneau, Andrew M. Bean, Hannah Rose Kirk, and Scott A. Hale. Casteist but not racist? quantifying disparities in large language model bias between india and the west. ArXiv, abs/2309.08573, 2023. URL https://api.semanticscholar.org/CorpusID:262013517.

Md Tawkat Islam Khondaker, Abdul Waheed, El Moatez Billah Nagoudi, and Muhammad Abdul-Mageed. Gptaraeval: A comprehensive evaluation of chatgpt on arabic nlp. arXiv, abs/2305.14976, 2023.

Seungone Kim, Jamin Shin, Yejin Cho, Joel Jang, Shayne Longpre, Hwaran Lee, Sangdoo Yun, Seongjin Shin, Sungdong Kim, James Thorne, et al. Prometheus: Inducing fine-grained evaluation capability in language models. arXiv preprint arXiv:2310.08491, 2023.

Tom Kocmi, Vilém Zouhar, Christian Federmann, and Matt Post. Navigating the metrics maze: Reconciling score magnitudes and accuracies. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1999–2014, Bangkok, Thailand, August 2024. Association for

Computational Linguistics. doi: 10.18653/v1/2024.acl-long.110. URL https://aclanthology.org/2024.acl-long.110.

Hadas Kotek, Rikker Dockum, and David Q. Sun. Gender bias and stereotypes in large language models. Proceedings of The ACM Collective Intelligence Conference, 2023. URL https://api.semanticscholar.org/CorpusID:261276445.

Anoop Kunchukuttan, Siddharth Jain, and Rahul Kejriwal. A large-scale evaluation of neural machine transliteration for Indic languages. In Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume, pp. 3469–3475, Online, April 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.eacl-main.303. URL https://aclanthology.org/2021.eacl-main.303.

Haoran Li, Yulin Chen, Jinglong Luo, Yan Kang, Xiaojin Zhang, Qi Hu, Chunkit Chan, and Yangqiu Song. Privacy in large language models: Attacks, defenses and future directions. ArXiv, abs/2310.10383, 2023. URL https://api.semanticscholar.org/CorpusID:264145758.

Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. arXiv preprint arXiv:2406.11939, 2024.

Xi Victoria Lin, Todor Mihaylov, Mikel Artetxe, Tianlu Wang, Shuohui Chen, Daniel Simig, Myle Ott, Naman Goyal, Shruti Bhosale, Jingfei Du, Ramakanth Pasunuru, Sam Shleifer, Punit Singh Koura, Vishrav Chaudhary, Brian O'Horo, Jeff Wang, Luke Zettlemoyer, Zornitsa Kozareva, Mona Diab, Veselin Stoyanov, and Xian Li. Few-shot learning with multilingual language models. arXiv, abs/2112.10668, 2021.

Nils Lukas, A. Salem, Robert Sim, Shruti Tople, Lukas Wutschitz, and Santiago Zanella-B'eguelin. Analyzing leakage of personally identifiable information in language models. 2023 IEEE Symposium on Security and Privacy (SP), pp. 346–363, 2023. URL https://api.semanticscholar.org/CorpusID:256459554.

mistral team Mistral Team. Mistral.ai news: Ministraux, 2024a. URL https://mistral.ai/news/ministraux/.

mistral team Mistral Team. Mistral.ai news: Ministraux, 2024b. URL https://mistral.ai/news/mixtral-8x22b/.

Niklas Muennighoff, Thomas Wang, Lintang Sutawika, Adam Roberts, Stella Biderman, Teven Le Scao, M Saiful Bari, Sheng Shen, Zheng Xin Yong, Hailey Schoelkopf, Xiangru Tang, Dragomir Radev, Alham Fikri Aji, Khalid Almubarak, Samuel Albanie, Zaid Alyafeai, Albert Webson, Edward Raff, and Colin Raffel. Crosslingual generalization through multitask finetuning. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki (eds.), Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 15991–16111, Toronto, Canada, July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.acl-long.891. URL https://aclanthology.org/2023.acl-long.891.

Milad Nasr, Nicholas Carlini, Jonathan Hayase, Matthew Jagielski, A. Feder Cooper, Daphne Ippolito, Christopher A. Choquette-Choo, Eric Wallace, Florian Tramèr, and Katherine Lee. Scalable extraction of training data from (production) language models. arXiv, abs/2311.17035, 2023.

Gabriel Nicholas and Aliya Bhatia. Lost in translation: Large language models in non-english content analysis. arXiv, abs/2306.07377, 2023.

NLLB-Team, Marta R. Costa-jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, Anna Sun, Skyler Wang, Guillaume Wenzek, Al Youngblood, Bapi Akula, Loic Barrault, Gabriel Mejia Gonzalez, Prangthip Hansanti, John Hoffman, Semarley Jarrett, Kaushik Ram Sadagopan, Dirk Rowe, Shannon Spruit, Chau Tran, Pierre Andrews, Necip Fazil Ayan, Shruti Bhosale, Sergey Edunov, Angela Fan, Cynthia Gao, Vedanuj Goswami, Francisco Guzmán, Philipp Koehn, Alexandre Mourachko, Christophe Ropers, Safiyyah Saleem, Holger Schwenk, and Jeff Wang. No language left behind: Scaling human-centered machine translation. 2022.

Ayomide Odumakinde, Daniel D'souza, Pat Verga, Beyza Ermis, and Sara Hooker. Multilingual arbitrage: Optimizing data pools to accelerate multilingual progress, 2024. URL https://arxiv.org/abs/2408.14960.

Jessica Ojo, Kelechi Ogueji, Pontus Stenetorp, and David I. Adelani. How good are large language models on african languages? arXiv, abs/2311.07978, 2023.

OpenAI. Gpt-4 technical report. arXiv, abs/2303.08774, 2023.

Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. arXiv, abs/2203.02155, 2022.

Edoardo Maria Ponti, Goran Glavaš, Olga Majewska, Qianchu Liu, Ivan Vulić, and Anna Korhonen. Xcopa: A multilingual dataset for causal commonsense reasoning. pp. 2362–2376, November 2020. doi: 10.18653/v1/2020.emnlp-main.185. URL https://aclanthology.org/2020.emnlp-main.185.

Maja Popović. chrF++: words helping character n-grams. In Proceedings of the Second Conference on Machine Translation, pp. 612–618, Copenhagen, Denmark, September 2017. Association for Computational Linguistics. doi: 10.18653/v1/W17-4770. URL https://aclanthology.org/W17-4770.

qwen team Qwen Team. Qwen2.5: A party of foundation models, September 2024. URL https://qwenlm.github.io/blog/qwen2.5/.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. arXiv, abs/2305.18290, 2023a.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. arXiv preprint arXiv:2305.18290, 2023b.

Angelika Romanou, Negar Foroutan, Anna Sotnikova, Zeming Chen, Sree Harsha Nelaturu, Shivalika Singh, Rishabh Maheshwary, Micol Altomare, Mohamed A Haggag, Alfonso Amayuelas, et al. Include: Evaluating multilingual language understanding with regional knowledge. arXiv preprint arXiv:2411.19799, 2024.

Reva Schwartz, Apostol Vassilev, Kristen Greene, Lori Perine, Andrew Burt, Patrick Hall, et al. Towards a standard for identifying and managing bias in artificial intelligence. NIST special publication, 1270(10.6028), 2022.

Noam Shazeer. GLU variants improve transformer. CoRR, abs/2002.05202, 2020. URL https://arxiv.org/abs/2002.05202.

Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners. In The Eleventh International Conference on Learning Representations, 2023. URL https://openreview.net/forum?id=fR3wGCk-IXp.

Ken Shoemake. Animating rotation with quaternion curves. In Proceedings of the 12th Annual Conference on Computer Graphics and Interactive Techniques, SIGGRAPH '85, pp. 245–254, New York, NY, USA, 1985. Association for Computing Machinery. ISBN 0897911660. doi:10.1145/325334.325242. URL https://doi.org/10.1145/325334.325242.

Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Nicolas Papernot, Ross Anderson, and Yarin Gal. Ai models collapse when trained on recursively generated data. Nature, 631:755–759, July 2024. ISSN 0028-0836. doi: 10.1038/s41586-024-07566-y. This paper is dedicated to the memory of Professor Ross J. Anderson, our colleague and friend, who contributed much to this and other works we have produced over the years. We thank A. Thudi, D. Glukhov, P. Zaika, and D. Barak for useful discussions and feedback.

Shivalika Singh, Angelika Romanou, Clémentine Fourrier, David I. Adelani, Jian Gang Ngui, Daniel Vila-Suero, Peerat Limkonchotiwat, Kelly Marchisio, Wei Qi Leong, Yosephine Susanto, Raymond Ng, Shayne Longpre, Wei-Yin Ko, Madeline Smith, Antoine Bosselut, Alice Oh, Andre F. T. Martins, Leshem Choshen, Daphne Ippolito, Enzo Ferrante, Marzieh Fadaee, Beyza Ermis, and Sara Hooker. Global mmlu: Understanding and addressing cultural and linguistic biases in multilingual evaluation, 2024a. URL https://arxiv.org/abs/2412.03304.

Shivalika Singh, Freddie Vargus, Daniel Dsouza, Börje F. Karlsson, Abinaya Mahendiran, Wei-Yin Ko, Herumb Shandilya, Jay Patel, Deividas Mataciunas, Laura OMahony, Mike Zhang, Ramith Hettiarachchi, Joseph Wilson, Marina Machado, Luisa Souza Moura, Dominik Krzemiński, Hakimeh Fadaei, Irem Ergün, Ifeoma Okoh, Aisha Alaagib, Oshan Mudannayake, Zaid Alyafeai, Vu Minh Chien, Sebastian Ruder, Surya Guthikonda, Emad A. Alghamdi, Sebastian Gehrmann, Niklas Muennighoff, Max Bartolo, Julia Kreutzer, Ahmet Üstün, Marzieh Fadaee, and Sara Hooker. Aya dataset: An open-access collection for multilingual instruction tuning. arXiv preprint arXiv:2402.06619, 2024b.

Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. CoRR, abs/2104.09864, 2021. URL https://arxiv.org/abs/2104.09864.

Gemini Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805, 2023.

Aniket Vashishtha, Kabir Ahuja, and Sunayana Sitaram. On evaluating and mitigating gender biases in multilingual settings. arXiv, abs/2307.01503, 2023.

Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, and Mohit Bansal. Ties-merging: Resolving interference when merging models, 2023. URL https://arxiv.org/abs/2306.01708.

Prateek Yadav, Tu Vu, Jonathan Lai, Alexandra Chronopoulou, Manaal Faruqui, Mohit Bansal, and Tsendsuren Munkhdalai. What matters for model merging at scale?, 2024. URL https://arxiv.org/abs/2410.03617.

An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, et al. Qwen2 technical report. arXiv preprint arXiv:2407.10671, 2024.

Zheng-Xin Yong, Cristina Menghini, and Stephen H. Bach. Low-resource languages jailbreak GPT-4. arXiv, abs/2310.02446, 2023.

Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, and Yongbin Li. Language models are super mario: Absorbing abilities from homologous models as a free lunch, 2024. URL https://arxiv.org/abs/2311.03099.

Ahmet Üstün, Viraat Aryabumi, Zheng-Xin Yong, Wei-Yin Ko, Daniel D'souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, Freddie Vargus, Phil Blunsom, Shayne Longpre, Niklas Muennighoff, Marzieh Fadaee, Julia Kreutzer, and Sara Hooker. Aya model: An instruction finetuned open-access multilingual language model, 2024.
