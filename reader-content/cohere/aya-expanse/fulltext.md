---
id: cohere:aya-expanse
title: Aya Expanse: Combining Research Breakthroughs for a New Multilingual Frontier
source_url: https://arxiv.org/abs/2412.04261v1
source_sha256: 025412374597063029515663609630cc3363a073157c0051bba97dfc107e9d3c
arxiv_id: 2412.04261
arxiv_version: v1
arxiv_eprint_sha256: b4a4b621c63d909b147545e267655ded481db6fa683de904293709497128a960
arxiv_main_tex: main.tex
---
# Aya Expanse: Combining Research Breakthroughs for a New Multilingual Frontier

name=John Dang, affiliation=1,, name=Shivalika Singh, affiliation=1,, name=Daniel D’souza, affiliation=1,, name=Arash Ahmadian, affiliation=1,, name=Alejandro Salamanca, affiliation=1,, name=Madeline Smith, affiliation=1,, name=Aidan Peppin, affiliation=1,, name=Sungjin Hong, affiliation=2,, name=Manoj Govindassamy, affiliation=2,, name=Terrence Zhao, affiliation=2,, name=Sandra Kublik, affiliation=2,, name=Meor Amer, affiliation=2,, name=Viraat Aryabumi, affiliation=2,, name=Jon Ander Campos, affiliation=2,, name=Yi-Chern Tan, affiliation=2,, name=Tom Kocmi, affiliation=2,, name=Florian Strub, affiliation=2,, name=Nathan Grinsztajn, affiliation=2,, name=Yannis Flet-Berliac, affiliation=2,, name=Acyr Locatelli, affiliation=2,, name=Hangyu Lin, affiliation=2,, name=Dwarak Talupuru, affiliation=2,, name=Bharat Venkitesh, affiliation=2,, name=David Cairuz, affiliation=2,, name=Bowen Yang, affiliation=2,, name=Tim Chung, affiliation=2,, name=Wei-Yin Ko, affiliation=2,, name=Sylvie Shang Shi, affiliation=2,, name=Amir Shukayev, affiliation=2,, name=Sammie Bae, affiliation=2,, name=Aleksandra Piktus, affiliation=2,, name=Roman Castagné, affiliation=2,, name=Felipe Cruz-Salinas, affiliation=2,, name=Eddie Kim, affiliation=2,, name=Lucas Crawhall-Stein, affiliation=2,, name=Adrien Morisot, affiliation=2,, name=Sudip Roy, affiliation=2,, name=Phil Blunsom, affiliation=2,, name=Ivan Zhang, affiliation=2,, name=Aidan Gomez, affiliation=2,, name=Nick Frosst, affiliation=1,2,, name=Marzieh Fadaee<sup><span style="color: NavyBlue">$\bigstar$</span></sup>, affiliation=1,, name=Beyza Ermis<sup><span style="color: NavyBlue">$\bigstar$</span></sup>, affiliation=1,, name=Ahmet Üstün<sup><span style="color: NavyBlue">$\bigstar$</span></sup>, affiliation=1,, name=Sara Hooker<sup><span style="color: NavyBlue">$\bigstar$</span></sup>, affiliation=1,

2026-12-11

# 1 Introduction

We introduce the Aya Expanse, a family of multilingual instruction-tuned language models that support 23 languages, built upon the recent Cohere’s Command series[^1]. Developed by Cohere For AI and Cohere, the Aya Expanse models are an open-weights release of both 8-billion and 32-billion parameters that address the significant challenge of developing high-performance multilingual models that can rival their monolingual counterparts.

Despite notable advancements in large language models \[39, 55, 15, 11, 59\], there remains a stark gap in the performance of models across multiple languages. Models achieve superior performance on languages that they are trained on \[26\], however, this leads to biases against languages unseen during training \[47, 25, 21, 56, 22\], and critical safety and security flaws for all users \[60, 34, 27, 30, 10\]. Furthermore, languages that the models are not optimized for, require more tokens due to poor tokenization, leading to higher latency and cost which limits the use of this technology even further \[19, 13, 35, 38\].

The Aya Expanse model family seeks to mitigate this gap through a suite of innovative methodologies, including multilingual data arbitrage \[37\], multilingual preference optimization and safety tuning \[9, 1\], and model merging \[2\]. In this work, we provide extended evaluations for our work closing the language gap through Aya Expanse. As the main evaluation dataset, we use the Arena-Hard-Auto dataset \[28\] and translate it into 23 languages to enable extensive testing across varied linguistic contexts. In addition to multilingual preference evaluation on m-ArenaHard and Dolly \[53\] datasets, we report a series of multilingual academic benchmarks following to Üstün et al. \[62\] and Aryabumi et al. \[5\].

![](images/f627b96224b6131c272c833bab16b47b0d1eaac13e91f92a1c29fcf943d3d227.webp)

![](images/dfddfdc542178817d34ae2d80d7efa64738c05021b0a34ea2d738d30e4ebb2c5.webp)

Figure 1: **Pairwise win-rates on m-ArenaHard averaged across 23 languages**: We compare Aya Expanse 8B (left) with Gemma 2 9B, Llama 3.1 8B, Ministral 8B and Qwen 2.5 7B. Aya Expanse 32B (right) is compared with Gemma 2 27B, Qwen 2.5 32B, Mixtral 8x22B, and Llama 3.1 70B. We used the instruction-tuned version of all models.

In direct head-to-head win rate evaluations across 23 languages, Aya Expanse 8B and 32B models outperform the similar-sized leading open-weight models by up to 76.6% win-rates against Gemma 2 9B and 27B \[15\], Qwen 2.5 7B and 32B \[43\], Mistral models \[31, 32\], and Llama 3.1 8B and 70B \[11\] – even though the Llama’s largest variant includes over twice as many parameters than our 32B. Additionaly, in multilingual academic benchmarks, Aya Expanse models achieve a significant advancement compared to their predecessor Aya 23 models \[5\] up to 16% increase in language understanding and 1.8x increase in mathematical reasoning, enabling competitive performance with the other open-weight models.

We release open-weights for Aya Expanse 8B and 32B together with m-ArenaHard, the translated Arena-Hard-Auto dataset. By making these resources available, we aim to accelerate progress in the field of multilingual AI and support the development of more inclusive language technologies.

# 2 Post-Training Recipe

Our post-training recipe for Aya Expanse leverages critical details from research papers we have released. We briefly describe these core drivers of performance below, and refer the reader to the original manuscripts for a more detailed understanding.

## 2.1 Synthetic Data Generation through Data Arbitrage

The use of synthetic data – data generated by an expert or “teacher” model to train another model – has become increasingly central to the development of LLMs, particularly as model training has exhausted current data sources. However, for multilingual data, especially with low-resource languages, there are few good examples of teacher models, creating an extra added challenge to leveraging synthetic data. Furthermore, recent research has suggested that an over-reliance on synthetic data leads to model collapse \[51\].

In our recent work \[37\], we demonstrate that these limitations can be addressed through “data arbitrage” – strategically sampling from a pool of teacher models. This approach has important implications as it challenges the traditional reliance on a single-teacher model for generating synthetic data. Instead, data arbitrage leverages performance variations among a pool of models. Although this technique is applicable to any domain, it is particularly suited to the multilingual setting, where the absence of a universally effective teacher that excels across all languages presents significant challenges. In the creation of high-quality synthetic multilingual datasets, multilingual arbitrage proves valuable by utilizing a diverse pool of models to strategically sample different parts of the data distribution for improved multilingual generations.

We first train a model pool for groups of languages and employ an **Arbiter** to evaluate and select the optimal generation. The Arbiter here is an internal Reward Model to score the model generations. In Reward-Based Routing, for each prompt in a given language, we generate completions from all models in the pool and score them using the reward model. The completion with the highest score is chosen as the final completion for that prompt. As shown in Figure 3 (Section 5.1), Aya Expanse 8B model, even at the SFT stage trained with Multilingual Arbitrage, had over 9.1% improvement in win-rate measured against Gemma 2 9B compared to the previous Aya 23 model \[5\], demonstrating the effectiveness of this approach in leveraging diverse model strengths across languages.

## 2.2 Iterative Multilingual Preference Training

Following supervised fine-tuning, alignment to human preferences is a key step for training today’s state-of-the-art LLMs. Although heavily adopted, it is known that preference training is already challenging in a monolingual setting \[6, 3\]. Maximizing gains from preference training in a multilingual setting introduces even more challenges. The vast majority of existing preference datasets are exclusively English and the few existing multilingual preference datasets are often of low-quality. Moreover, modeling many diverse languages simultaneously is known to be a difficult optimization problem where naively optimizing for performance in some languages often leads to regressions in performance in other languages.

In several recent works \[9, 1\] we explore extending preference training to a massively multilingual setting. In our recent work \[9\], we leverage a novel synthetic data generation technique to construct high-quality multilingual preference data pairs by contrasting in-language completions from a highly performant multilingual LLM with lower quality completions translated from English which were generated by a weaker model. This steers our model away from generating low-quality multilingual completions which often contain undesirable artifacts, such as those introduced by poor translation. We show that this method unlocks substantial gains in performance across all languages and often also results in gains for languages not included in the preference training data.

While Dang et al. \[9\] also show that preference training with online data outperforms its offline variant, during training of Aya Expanse, we found that the combination of first preference-training with offline data followed by preference-training with online data to be better than either online or offline training alone. In the first preference training stage, we train on data curated by taking the highest and lowest reward responses from the Arbitrage stage as the chosen and rejected completions, which makes the first stage of DPO training *offline*.

After offline preference training, we run *online* iterative DPO, where we sample multiple online generations for each prompt from the model trained during the last iteration, rank these generations with an internal Reward Model, and then further train on these preference pairs. For both models, we repeat this process for 3 iterations as we found that going beyond 3 iterations led to minimal gains at the cost of additional re-tuning parameters like regularization coefficient ($\beta$) and sometimes introduced reward hacking behavior. Overall, for Aya Expanse 8B, the combination of offline and online preference training on top of the model trained with arbitrage, led to 7.1% additional gains in win rate against Gemma 2 9B (Figure 3, Section 5.1).

## 2.3 Model Merging

A reappearing problem throughout any post-training (and pre-training) pipeline, whether it consists of a single stage such as SFT, or a more complex multi-stage optimization pipeline, such as our pipeline above, is choosing the right data mixtures for training. The intricacies of this process demand considerable effort in fine-tuning hyperparameters and data combinations. Merging multiple models is an alternative approach for enabling complex multi-tasking at a reduced aggregate computational cost. In Aya Expanse, we directly build on the findings of our recent research paper \[2\] and apply merging in both the Arbitrage phase, and at each iteration of preference training.

When training multiple separate models with the goal of merging, it is important to maximize diversity between checkpoints. However, this should be balanced with ensuring that each individual model within the pool achieves high performance. To balance these objectives, we maximize diversity between checkpoints by training models for different language families. This takes advantage of cross-lingual transfer which often provides significant performance benefits while ensuring that linguistic differences provide sufficient differentiation between checkpoints.

Naively, one could split-train a model for each language and then merge, but this does not achieve the same benefits we observe from cross-lingual transfer. To improve robustness in merging, we include some shared languages across each cluster (English, Spanish, and French). In the final recipe, we used multiple stages of merging runs trained on different clusters of data, and checkpoints within the same run.

In addition to weighted linear averaging, we experiment with multiple merging techniques, namely SLERP \[50\], TIES-merging \[57\], and DARE-TIES \[61\]. However, we found weighted averaging to be the most consistent method. As a result, we use weighted averaging throughout the pipeline. Interestingly, we observed significantly larger gains from merging at the 32B scale compared to the 8B scale – up to 3x. This is in line with recent work suggesting merging to be more effective at scale \[58\].

# 3 Model Architecture and Experimental Details

The Aya Expanse model family is based on the recent Cohere Command series[^2] which are pre-trained using a data mixture that includes texts from 23 languages. These 23 languages are: *Arabic, Chinese (simplified & traditional), Czech, Dutch, English, French, German, Greek, Hebrew, Hindi, Indonesian, Italian, Japanese, Korean, Persian, Polish, Portuguese, Romanian, Russian, Spanish, Turkish, Ukrainian* and *Vietnamese*.

Regarding the models used as the base for Aya Expanse, the 8B model is trained with a maximum context length of 8K, while the 32B model is trained with a maximum context length of 128K. Similar to previous Aya 23 models \[5\], both 8B and 32B models use SwiGLU activation function \[48\], RoPE positional embeddings \[54\] and grouped-query attention \[4\]. For the instruction fine-tuning, we format prompt-completion pairs by using the chat template that is described in Aryabumi et al. \[5\] where roles (`user`, `chatbot`), and chat turns are demonstrated with special tokens.

# 4 Multilingual Evaluation

llccccc\>c\>c\>c\[colortbl-like\] Task & Dataset & c Metric & Languages\
<span class="smallcaps">**Discriminative Tasks**</span>\
Coreference Resolution & XWinograd \[33\] & 0-shot & Acc. & 6\
Sentence Completion & XCOPA \[41\] & 0-shot & Acc. & 11\
& XStoryCloze \[29\] & 0-shot & Acc. & 10\
Language Understanding & Global-MMLU \[52\] & 5-shot & Acc. & 23\
& INCLUDE \[46\] & 0-shot & Acc. & 44\
<span class="smallcaps">**Generative Tasks**</span>\
Translation & FLORES-200 \[16, 36\] & 0-shot & chrF`++`, xCOMET & 23\
Mathematical Reasoning & MGSM \[49\] & 5-shot & Acc. & 7\
Open-Ended Generation & Multilingual ArenaHard & 0-shot & win-rate & 23\
& Dolly Human-edited & Machine-translated \[53\] & 0-shot & win-rate & 23\

To measure the multilingual performance of Aya Expanse models and compare them to other models, we follow the comprehensive evaluation framework introduced by Üstün et al. \[62\]. We follow the same methodology and implementation used by Aryabumi et al. \[5\] and also include a new dataset, m-ArenaHard, to evaluate open-ended generation performance in addition to Dolly \[53\]. Details of evaluation categories are as follows:

1.  **Preference evaluation**: We measure the open-ended generation capabilities of the models through preference evaluation using LLM-as-a-Judge following the previous work \[45, 12, 23, 62\]. In particular, Üstün et al. \[62\] shows a high correlation between LLML-judge and human annotators for multilingual evaluation. As LLM-judge, we experimented with both GPT-4o-mini and GPT-4o. As GPT-4o-mini results significantly differ from GPT-4o where GPT-4o-mini as a judge was biased towards Aya Expanse, we opt for GPT-4o to report final results.[^3]. We compare models for all 23 languages that Aya Expanse covers using two different datasets:

    1.  **Multilingual ArenaHard**: We translate the original 500 English LMARENA (formerly LMSYS) Arena-Hard-Auto prompts into the other 22 languages supported by Aya Expanse using Google Translate API[^4]. In contrast to the original Arena-Hard-Auto benchmark \[28\] which measures win-rate against baseline completions from GPT-4-0314 with GPT-4-Turbo as a judge, we measure win-rates against the other models’ generations directly using GPT-4o as a judge to get a more direct comparison with how well Aya Expanse performs across 23 languages with a newer, higher-quality judge model.

    2.  **Dolly Evaluation Sets**: We use **dolly-machine-translated** test set \[53\] which is a held-out test set of 200 instances from the Dolly-15k dataset \[8\] translated into 101 languages. This test set was curated by multiple annotators to avoid the inclusion of any culturally specific or geographic references, intending to minimize estimations of performance that require specific cultural or geographic knowledge. For 6 languages (`French`, `Spanish`, `Serbian`, `Russian`, `Arabic`, `Hindi`), we use **dolly-human-edited** test set \[53\], which are improved versions of the **dolly-machine-translated** where automatic translations are post-edited by professional compensated human annotators to correct any possible translation issues.

    We use the same prompt for eliciting GPT-4o preferences as specified by Üstün et al. \[62\].

2.  **Discriminative tasks**: Following Aryabumi et al. \[5\], we evaluate on XWinograd \[33\], XCOPA \[41\], and XStoryCloze \[29\]. We use zero-shot evaluation. Note that these evaluation tasks are completely unseen and there is no dataset in the training mixture from the same task categories.

3.  **General purpose language understanding**: We evaluate the general language understanding of Aya Expanse models using Global-MMLU \[52\] in a 5-shot evaluation setting, ensuring the dataset is not seen during training. Global-MMLU is an improved version of the original MMLU dataset \[20\], which consists of 13,062 questions across 57 tasks covering STEM, humanities, and social sciences. It expands evaluation coverage to 42 languages by translating the English dataset into 41 additional languages ranging from low- to high-resource. Initial translations were performed using Google Translate API and then refined through contributions from compensated professional and community annotators, ensuring high-quality translations and addressing cultural biases in the original dataset. For this evaluation, we focus on the 23 languages supported by the Aya Expanse models.

    Additionally, to measure improvement from Aya 23 models \[5\] to Aya Expanse, we use INCLUDE \[46\] dataset that consists of 22,637 questions extracted from in-language local academic and professional exams in 44 languages.

4.  **Multilingual mathematical reasoning**: We use Multilingual Grade School Math (MGSM) Benchmark \[49\] to evaluate multilingual mathematical reasoning. MGSM consists of 250 problems from the GSM8K benchmark \[7\], which are human-translated into 10 languages. We pick the subset of 7 MGSM languages (English, German, Spanish, French, Japanese, Russian, Chinese), which are covered by Aya Expanse models. We use questions with answers followed by CoT prompt (`5-shot`) in the same language (`native_cot`) and `strict-match` score as the evaluation metric following Shi et al. \[49\].

5.  **Machine Translation**: We evaluate model performance in machine translation on FLORES-200 \[36\]. For FLORES, we use all 22 languages (X $\leftrightarrow$ English) based on the language coverage of Aya Expanse models. As the evaluation metrics, we report both chrF`++` \[42\], and xCOMET-XL \[18\][^5] scores as it is one of the best-performing metrics for the machine translation evaluation strongly outperforming chrF`++` in assessing translation capabilities \[14\].

![](images/ab94a31b09c1ee399e22999a05bef14c6300137c0a21e1d87ede36e6f25a71c1.webp)

![](images/9fe9de57ee5cc250f508f746e337bb76da2e3914988efda2dac3d6115cbf8e3f.webp)

Figure 2: **Pairwise win-rates on Dolly evaluation set [53] averaged across 23 languages**: We compare Aya Expanse 8B (left) with Gemma 2 9B, Llama 3.1 8B, Ministral 8B and Qwen 2.5 7B. Aya Expanse 32B (right) is compared with Gemma 2 27B, Qwen 2.5 32B, Mixtral 8x22B and Llama 3.1 70B. We used the instruct fine-tuned (via SFT and RLHF) version of all models.

## 4.1 Model Comparisons

We benchmark Aya Expanse models against leading open-weight models in both 8B and 32B parameter classes. Additionally, for Aya Expanse 32B, we also compared it with Mixtral 8x22B and Llama 3.1 70B even though these models include many more parameters. We briefly describe these models below.

1.  **Aya 23 (8B and 35B)** \[5\]: 8B and 35B parameter variants of our previous generation Aya 23 models. These models are optimized for 23 languages same as Aya Expanse models through supervised instruction fine-tuning.

2.  **Llama-3.1-Instruct (8B and 70B)** \[11\]: 8B and 70B parameter variants from the Llama 3.1 model released in July 2024. These models have also undergone alignment via Direct Preference Optimization (DPO; \[44\]) and officially support English, German, French, Italian, Portuguese, Hindi, Spanish, and Thai.

3.  **Gemma-2-IT (9B and 27B)** \[15\] 9B and 27B parameter variants from the Gemma 2 model released in June 2024. These models have undergone alignment via RLHF\[40\] in addition to the SFT stage. Although they officially do not claim multilingual capability, they are often strong contenders in the setting.

4.  **Ministral-8B-Instruct-2410** \[31\]: A multilingual 8B instruction fine-tuned model released in October 2024 by Mistral AI. They officially support English, French, German, Spanish, Italian, Portuguese, Chinese, Japanese, Russian and Korean.

5.  **Mixtral-8x22B-Instruct-v0.1** \[32\]: A sparse Mixture-of-Experts(MoE) model released in August 2024. This model includes a total of 141B parameter where 39B active parameters is used per token. It supports English, French, Italian, German, and Spanish.

6.  **Qwen-2.5-Instruct (7B and 32B)** \[43\]: 7B and 32B parameter variants from the Qwen 2.5 models released in September 2024. They have been instruction fine-tuned and support 29 languages including Chinese, English, French, Spanish, Portuguese, German, Italian, Russian, Japanese, Korean, Vietnamese, Thai, Arabic, and more.

![](images/a3f45c26a101ea8f2237b16595198bfd79957682ec77c35506077f343ff19e76.webp)

![](images/9b0ed699a89f560b8ed98a035d8570d5dbb55a99b3784055972d6e68cfb862b9.webp)

Figure 3: **Improvement with Aya Expanse models through Aya post-training recipe compared to their predecessor Aya 23 models**: On the left, we show win-rates against Gemma 2 9B on m-ArenaHard for each post-training step of Aya Expanse 8B and compared with Aya 23 8B [5]. On the right, we compare Aya Expanse models with the previous Aya 23 model on academic benchmarks, showing significant improvement, especially for MGSM, Global-MMLU, and INCLUDE.

# 5 Results

## 5.1 Pairwise Model Comparisons for Open-ended Generations

Figure 1 and Figure 2 show pairwise win rates averaged across 23 languages between Aya Expanse models and the strong open-weight models, on m-ArenaHard and Dolly evaluation sets respectively. Overall, both Aya Expanse 8B and 32B models outperform all of the other models compared in their parameter class on both datasets.

**m-ArenaHard win rates.** On m-ArenaHard (Figure 1) where prompts are selected from hard and diverse instructions for high separability between models \[28\], Aya Expanse 8B outperforms other models up to 70.6% win rate (vs Llama-3.1 8B). Among the models compared, Qwen-2.5 7B and Gemma-2 9B are the most competitive models where Aya Expanse 8B outperforms them by 55.7% and 60.4% win rates respectively.

For the larger scale frontier models, Aya Expanse 32B achieves up to 76.6% win rate (vs Mixtral 8x22B) on m-ArenaHard. Compared to the most competitive models, Gemma-2 27B and Qwen-2.5 32B, Aya Expanse achieves 51.8% and 53.6% win rates respectively. Remarkably, Aya Expanse 32B demonstrates superior performance against Llama-3.1 70B, achieving a 54.0% win rate, even though Llama includes over twice as many parameters.

**Dolly win rates.** On Dolly evaluation set \[53\], we find that both 8B and 32B Aya Expanse models perform much better than other models compared to m-ArenaHard, where our 8B model achieves up to 83.9% win rate (vs. Llama-3.1 8B) and 32B achieves up to 89.9% win rate (vs Mixtral 8x22B). We relate the difference in win rates between m-ArenaHard and Dolly to the lesser degree of difficulty for evaluation prompts and the use of instructions from the same distribution (Dolly training set) in our training.

R0.6 ![image](images/d8e3ac58a2d5d04167a049ba4f93566d8543f2491ec817f2558bce2fb117feb6.webp)

**Consistent improvement across languages.** While Aya Expanse outperforms the other open-weight models compared averaged across 23 languages, we find that Aya Expanse models also perform well individually in all 23 languages. As an example, in Figure 4, we show language-specific win-rates on m-ArenaHard for Aya Expanse 8B against Gemma 2 9B for selected 8 diverse languages. Aya Expanse 8B outperforms Gemma 2 9B across all languages, including English, showing that it is possible to improve performance for many languages more equitably without sacrificing performance on high-resource languages like English.

**Step-by-step improvement with unified post-training recipe.** As described in Section 2, our post-training recipe consists of multilingual data arbitrage for supervised fine-tuning, \[37\], multilingual preference optimization \[9\], and model merging \[2\] in both SFT and each iteration of preference training. Figure 3 (left), we show the performance of Aya Expanse 8B on m-ArenaHard after each of these steps together with Aya 23 8B \[5\], compared to Gemma-2 9B as one of the most competitive model to ours.

Aya Expanse 8B, even at the SFT stage, trained with multilingual arbitrage, had over 9.1% (48.2% vs 39.1%) improvement in win rate measured against Gemma 2 9B compared to the previous Aya 23 model, demonstrating the effectiveness of this approach. Model merging at this stage enables a further 5.1% improvement in win rate and finally, the combination of offline and online preference training leads to 7.1% additional gains in win rate against Gemma 2 9B. Overall, with our unified post-training recipe, Aya Expanse 8B achieves a 60.4% win rate against Gemma 2 9B where it shows a 20.3% increase compared to the previous Aya 23 model.

**Difference between GPT-4o and GPT-4o-mini.** We found that using GPT-4o-mini as a judge significantly biased win-rate results towards Aya Expanse by up to 10%. For instance, Aya Expanse 8B achieves a win rate 9.3% higher when using GPT-4o-mini as a judge against Gemma 2 9B, compared with GPT-4o as a judge. To avoid such biases, we report more conservative results where we use GPT-4o as a judge.

## 5.2 Multilingual Language Understanding

**Discriminative benchmarks.** Table 2 and 3 include aggregated results for discriminative benchmarks for 8B and 32B model scales. We report the average score across XCOPA \[41\], XStoryCloze \[29\], and XWinoGrad \[33\] where we compute 0-shot performance for all languages present for each dataset.

At the 8B parameter class, while Gemma 2 9B performs best with 73.5 accuracy, Aya Expanse 8B achieves an accuracy of 70.3, competitive with Ministral 8B and outperforming Llama 3.1 8B and Qwen 2.5 7B. Notably, Aya Expanse 8B shows a 2.7 accuracy increase compared to Aya 23 8B \[5\]. At the larger parameter scale, Aya Expanse 32B achieves an accuracy of 72.6, very competitive with Qwen 2.5 32B (73.4 Acc.) and Gemma 2 27B (72.9 Acc.) which includes a similar number of parameters. Llama 3.1 70B has the highest performance in this evaluation category, potentially leveraging a larger parameter count. Similar to the 8B scale, Aya Expanse 32B achieves a 1.8 accuracy increase compared to the previous Aya 23 35B model.

@lccccc@ & <span class="smallcaps">Discriminative</span> & <span class="smallcaps">Global-MMLU</span> & <span class="smallcaps">MGSM</span> & <span class="smallcaps">Translation (X$\leftrightarrow$E)</span>\
& (0-shot, Acc.) & (5-shot, Acc.) & (5-shot, Acc.) & (chrF`++`) & (xCOMET)\
Aya-23-8B (May) & 67.6 & 48.1 & 36.5 & 55.3 & 91.7\
Llama-3.1-8B & 69.7 & 54.5 & 63.0 & 53.7 & 88.4\
Ministral-8B & 70.8 & 52.3 & 55.1 & 41.6 & 86.3\
Gemma-2-9B & **73.5** & 62.6 & 59.6 & 57.0 & 91.8\
Qwen-2.5-7B & 68.9 & **62.8** & 55.1 & 42.8 & 71.9\
![image](images/9a3ad8575e3cc7c5b007312b77aabc2a2f1cf6d842ed76ebcddffc57bd72740f.webp)Aya-Expanse-8B & 70.3 & 53.7 & **67.0** & **57.2** & **93.2**\

**Global-MMLU.** We report overall performance across 23 languages using both culturally agnostic and culturally sensitive subsets following \[52\]. Table 2 and 3 report results for the performance on 8B and 32B model scales.

At the 8B scale, Qwen 2.5 7B and Gemma 2 9B show the highest result with 62.8 and 62.6 5-shot accuracies. Aya Expanse 8B achieves 53.7 accuracy, competitive with Llama 3.1 (54.5 Acc.) and outperforming Ministral 8B and previously released Aya 23 8B models. At the larger scale, Qwen 2.5 32B and Llama 3.1 70B share the top performance with 75.0 accuracy. Aya Expanse 32B with 66.9 accuracy performs close to Gemma 2 27B (68.3 Acc.) and outperforms both Mixtral 8x22B and Aya 23 35B. Similar to the other discriminative benchmarks, Aya Expanse models significantly improve multilingual MMLU scores or previous Aya 23 models: 5.6 and 9.0 increase in 5-shot accuracy for the 8B and 32B models respectively.

**INCLUDE.** To compare Aya Expanse models with their predecessor Aya 23 models, we use the INCLUDE-base benchmark \[46\] and use CoT prompting (`0-shot`) in the same language (`native_cot`). We report accuracy. As shown in Figure 3 (right), Aya Expanse models show significant improvement over Aya 23 models. Concretely, Aya Expanse outperforms Aya 23 by 3.2 accuracy (37.2 vs 34.0) at 8B parameters and by 5.7 accuracy (51.4 vs 45.7) at 32B parameters scale.

@lcccccc@ & <span class="smallcaps">Discriminative</span> & <span class="smallcaps">Global-MMLU</span> & <span class="smallcaps">MGSM</span> & <span class="smallcaps">Translation (X$\leftrightarrow$E)</span>\
& (0-shot, Acc.) & (5-shot, Acc.) & (5-shot, Acc.) & (chrF`++`) & (xCOMET)\
Aya-23-35B (May) & 70.8 & 57.9 & 53.7 & 57.8 & 93.1\
Llama-3.1-70B & **75.3** & **75.0** & **78.0** & 54.2 & 88.3\
Mixtral-8x22B & 71.9 & 63.1 & 68.1 & 50.8 & 83.2\
Gemma-2-27B & 73.4 & 68.3 & 61.5 & 57.0 & 92.0\
Qwen-2.5-32B & 72.9 & **75.0** & 59.7 & 45.9 & 76.2\
![image](images/9a3ad8575e3cc7c5b007312b77aabc2a2f1cf6d842ed76ebcddffc57bd72740f.webp)Aya-Expanse-32B & 72.6 & 66.9 & 73.4 & **58.8** & **93.5**\

## 5.3 Multilingual Mathematical Reasoning

Multilingual Grade School Math Benchmark (MGSM) is the academic benchmark that the Aya Expanse models achieve a large improvement compared to their predecessor Aya 23 models. As shown in Table 2 and 3, Aya Expanse 8B achieves over twice the accuracy compared to Aya 23 8B (36.6 vs 67.0) and Aya Expanse 32B shows 19.7 accuracy increase over Aya 23 35B. These significant improvements are the results of our improved post-training recipe.

Compared to the other models, the Aya Expanse model performs best in their parameter class in this task. Aya Expanse 8B with 67.0 accuracy outperforms all other models in the 8B parameter class. Similarly, Aya Expanse 32B with 73.4 accuracy outperforms Qwen 2.5 32B (59.7 Acc.) and Gemma 2 27B (61.5 Acc.). From the models compared, only Llama 3.1 70B performs better than Aya Expanse 32B (78.0 vs 73.4), however, it has over twice as many parameters.

## 5.4 Machine Translation

As the final category, we evaluate the machine translation performance of Aya Expanse models and the other models on FLORES \[17, 36\]. Table 2 and 3 report average chrF`++` and xCOMET for 22 language pairs in both X$\rightarrow$English and English$\rightarrow$X directions. In this category, Aya Expanse models achieve the best performance in both 8B and 32B parameter classes.

At the 8B scale, Aya Expanse 8B outperforms the second-best model Gemma 2 9B by 0.2 chrF`++` (57.2 vs 57.0) and 1.4 xCOMET score (93.2 vs 91.8) a strong improvement equivalent to an effect size of +2.9 BLEU, as shown by \[24\]. Notably after these two models, Aya 23 8B still performs as the third-best model significantly outperforming Llama 3.1 8B, Qwen 2.5 7B, and Ministral 8B.

At the 32B parameter scale, Aya Expanse 32B shows the top performance with 58.8 chrF`++` and 93.5 xCOMET scores while Aya 23 35B achieves the second-best performance (57.8 chrF`++`, 93.1 xCOMET). Gemma 2 27 follows these two models with competitive performance, however, the other models fall significantly behind, including the ones that have many more parameters such as Llama 3.1 70B and Mixtral 8x22B.

# 6 Conclusion

Although there have been significant advancements in language technologies recently, this progress remains primarily focused on English. To address this gap, we present the Aya Expanse model family, which is developed through a suite of innovative methodologies, including multilingual data arbitrage \[37\] which strategically samples from a diverse pool of teacher models to generate high-quality synthetic multilingual datasets, multilingual preference optimization and safety tuning \[9, 1\] which enhance model alignment with human preferences across languages, and model merging \[2\] that optimize performance by leveraging cross-lingual transfer and diversity among language families. These innovations have empowered us to create models that not only excel in multiple languages but also sustain competitive performance across a diverse array of tasks. Our evaluations show that Aya expanse models as a result of these technological innovations, establish a new frontier in multilingual performance. By making these model weights publicly available, we aim to contribute to future research and further this crucial mission.

# 7 Acknowledgements

We thank the Hugging Face team for helping us with our open-weights release including Omar Sanseviero, Pedro Cuenca, Vaibhav Srivastav, Lysandre Debut, Aritra Roy Gosthipaty.

Thanks to colleagues who have supported various aspects of this project: Aidan Peppin, Arielle Bailey, Sarah Elsharkawy, Julia Kreutzer, Kosta Starostin, Sitong Sun, Aakanksha, Seraphina Goldfarb-Tarrant, Kelly Marchisio, Walter Beller-Morales, Anubhav Sachan, Saurabh Dash, Sebastian Ruder, Manuel Nader, Bolaji Agunbiade, Marwan Ahmed, Morgan Normal, Jerald Aguilar, Josh Gartner, Kyle Lastovica, Wojciech Kryscinski, Johnny Nguyen, Kate Svetlakova, Adam Sinton, Ana Cismaru, Lisa Alazraki, Jay Alamar, Sandrine Vaillancourt, Isabelle Camp. We thank Cohere and Cohere For AI teams for support across multiple Aya releases. Finally, we thank Cohere For AI Community for testing the models throughout the model release.

## References

[1] Aakanksha, Arash Ahmadian, Beyza Ermis, Seraphina Goldfarb-Tarrant, Julia Kreutzer, Marzieh Fadaee, Sara Hooker, et al. The multilingual alignment prism: Aligning global and local preferences to reduce harm. *arXiv preprint arXiv:2406.18682*, 2024.

[2] Aakanksha, Arash Ahmadian, Seraphina Goldfarb-Tarrant, Beyza Ermis, Marzieh Fadaee, and Sara Hooker. Mix data or merge models? optimizing for diverse multi-task learning, 2024.

[3] Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, and Sara Hooker. Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 12248–12267, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.acl-long.662>.

[4] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints, 2023.

[5] Viraat Aryabumi, John Dang, Dwarak Talupuru, Saurabh Dash, David Cairuz, Hangyu Lin, Bharat Venkitesh, Madeline Smith, Jon Ander Campos, Yi Chern Tan, Kelly Marchisio, Max Bartolo, Sebastian Ruder, Acyr Locatelli, Julia Kreutzer, Nick Frosst, Aidan Gomez, Phil Blunsom, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. Aya 23: Open weight releases to further multilingual progress, 2024.

[6] Stephen Casper, Xander Davies, Claudia Shi, Thomas Krendl Gilbert, Jérémy Scheurer, Javier Rando, Rachel Freedman, Tomasz Korbak, David Lindner, Pedro Freire, Tony Wang, Samuel Marks, Charbel-Raphaël Segerie, Micah Carroll, Andi Peng, Phillip Christoffersen, Mehul Damani, Stewart Slocum, Usman Anwar, Anand Siththaranjan, Max Nadeau, Eric J. Michaud, Jacob Pfau, Dmitrii Krasheninnikov, Xin Chen, Lauro Langosco, Peter Hase, Erdem Bıyık, Anca Dragan, David Krueger, Dorsa Sadigh, and Dylan Hadfield-Menell. Open problems and fundamental limitations of reinforcement learning from human feedback, 2023.

[7] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

[8] Mike Conover, Matt Hayes, Ankit Mathur, Jianwei Xie, Jun Wan, Sam Shah, Ali Ghodsi, Patrick Wendell, Matei Zaharia, and Reynold Xin. Free dolly: Introducing the world’s first truly open instruction-tuned llm, 2023. URL <https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm>.

[9] John Dang, Arash Ahmadian, Kelly Marchisio, Julia Kreutzer, Ahmet Üstün, and Sara Hooker. Rlhf can speak many languages: Unlocking multilingual preference optimization for llms, 2024.

[10] Yue Deng, Wenxuan Zhang, Sinno Jialin Pan, and Lidong Bing. Multilingual jailbreak challenges in large language models. *arXiv preprint arXiv:2310.06474*, 2023.

[11] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. *arXiv preprint arXiv:2407.21783*, 2024.

[12] Yann Dubois, Xuechen Li, Rohan Taori, Tianyi Zhang, Ishaan Gulrajani, Jimmy Ba, Carlos Guestrin, Percy Liang, and Tatsunori B Hashimoto. Alpacafarm: A simulation framework for methods that learn from human feedback. *arXiv preprint arXiv:2305.14387*, 2023.

[13] Esin Durmus, Karina Nyugen, Thomas I. Liao, Nicholas Schiefer, Amanda Askell, Anton Bakhtin, Carol Chen, Zac Hatfield-Dodds, Danny Hernandez, Nicholas Joseph, Liane Lovitt, Sam McCandlish, Orowa Sikder, Alex Tamkin, Janel Thamkul, Jared Kaplan, Jack Clark, and Deep Ganguli. Towards measuring the representation of subjective global opinions in language models. *arXiv*, abs/2306.16388, 2023.

[14] Markus Freitag, Nitika Mathur, Daniel Deutsch, Chi-Kiu Lo, Eleftherios Avramidis, Ricardo Rei, Brian Thompson, Frederic Blain, Tom Kocmi, Jiayi Wang, David Ifeoluwa Adelani, Marianna Buchicchio, Chrysoula Zerva, and Alon Lavie. Are LLMs breaking MT metrics? results of the WMT24 metrics shared task. In Barry Haddow, Tom Kocmi, Philipp Koehn, and Christof Monz (eds.), *Proceedings of the Ninth Conference on Machine Translation*, pp. 47–81, Miami, Florida, USA, November 2024. Association for Computational Linguistics. URL <https://aclanthology.org/2024.wmt-1.2>.

[15] Gemma Gemini Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, Shreya Pathak, Laurent Sifre, Morgane Rivière, Mihir Sanjay Kale, Juliette Love, et al. Gemma: Open models based on gemini research and technology. *arXiv preprint arXiv:2403.08295*, 2024.

[16] Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc’Aurelio Ranzato, Francisco Guzman, and Angela Fan. The flores-101 evaluation benchmark for low-resource and multilingual machine translation. *arXiv*, abs/2106.03193, 2021.

[17] Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc’Aurelio Ranzato, Francisco Guzmán, and Angela Fan. The Flores-101 evaluation benchmark for low-resource and multilingual machine translation. *Transactions of the Association for Computational Linguistics*, 10: 522–538, 2022. . URL <https://aclanthology.org/2022.tacl-1.30>.

[18] Nuno M Guerreiro, Ricardo Rei, Daan van Stigt, Luisa Coheur, Pierre Colombo, and André FT Martins. xcomet: Transparent machine translation evaluation through fine-grained error detection. *Transactions of the Association for Computational Linguistics*, 12: 979–995, 2024.

[19] William Held, Camille Harris, Michael Best, and Diyi Yang. A material lens on coloniality in nlp. *arXiv*, abs/2311.08391, 2023.

[20] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2020.

[21] Khyati Khandelwal, Manuel Tonneau, Andrew M. Bean, Hannah Rose Kirk, and Scott A. Hale. Casteist but not racist? quantifying disparities in large language model bias between india and the west. *ArXiv*, abs/2309.08573, 2023. URL <https://api.semanticscholar.org/CorpusID:262013517>.

[22] Md Tawkat Islam Khondaker, Abdul Waheed, El Moatez Billah Nagoudi, and Muhammad Abdul-Mageed. Gptaraeval: A comprehensive evaluation of chatgpt on arabic nlp. *arXiv*, abs/2305.14976, 2023.

[23] Seungone Kim, Jamin Shin, Yejin Cho, Joel Jang, Shayne Longpre, Hwaran Lee, Sangdoo Yun, Seongjin Shin, Sungdong Kim, James Thorne, et al. Prometheus: Inducing fine-grained evaluation capability in language models. *arXiv preprint arXiv:2310.08491*, 2023.

[24] Tom Kocmi, Vilém Zouhar, Christian Federmann, and Matt Post. Navigating the metrics maze: Reconciling score magnitudes and accuracies. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 1999–2014, Bangkok, Thailand, August 2024. Association for Computational Linguistics. . URL <https://aclanthology.org/2024.acl-long.110>.

[25] Hadas Kotek, Rikker Dockum, and David Q. Sun. Gender bias and stereotypes in large language models. *Proceedings of The ACM Collective Intelligence Conference*, 2023. URL <https://api.semanticscholar.org/CorpusID:261276445>.

[26] Anoop Kunchukuttan, Siddharth Jain, and Rahul Kejriwal. A large-scale evaluation of neural machine transliteration for Indic languages. In *Proceedings of the 16th Conference of the European Chapter of the Association for Computational Linguistics: Main Volume*, pp. 3469–3475, Online, April 2021. Association for Computational Linguistics. . URL <https://aclanthology.org/2021.eacl-main.303>.

[27] Haoran Li, Yulin Chen, Jinglong Luo, Yan Kang, Xiaojin Zhang, Qi Hu, Chunkit Chan, and Yangqiu Song. Privacy in large language models: Attacks, defenses and future directions. *ArXiv*, abs/2310.10383, 2023. URL <https://api.semanticscholar.org/CorpusID:264145758>.

[28] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. *arXiv preprint arXiv:2406.11939*, 2024.

[29] Xi Victoria Lin, Todor Mihaylov, Mikel Artetxe, Tianlu Wang, Shuohui Chen, Daniel Simig, Myle Ott, Naman Goyal, Shruti Bhosale, Jingfei Du, Ramakanth Pasunuru, Sam Shleifer, Punit Singh Koura, Vishrav Chaudhary, Brian O’Horo, Jeff Wang, Luke Zettlemoyer, Zornitsa Kozareva, Mona Diab, Veselin Stoyanov, and Xian Li. Few-shot learning with multilingual language models. *arXiv*, abs/2112.10668, 2021.

[30] Nils Lukas, A. Salem, Robert Sim, Shruti Tople, Lukas Wutschitz, and Santiago Zanella-B’eguelin. Analyzing leakage of personally identifiable information in language models. *2023 IEEE Symposium on Security and Privacy (SP)*, pp. 346–363, 2023. URL <https://api.semanticscholar.org/CorpusID:256459554>.

[31] mistral team Mistral Team. news: Ministraux, 2024. URL <https://mistral.ai/news/ministraux/>.

[32] mistral team Mistral Team. news: Ministraux, 2024. URL <https://mistral.ai/news/mixtral-8x22b/>.

[33] Niklas Muennighoff, Thomas Wang, Lintang Sutawika, Adam Roberts, Stella Biderman, Teven Le Scao, M Saiful Bari, Sheng Shen, Zheng Xin Yong, Hailey Schoelkopf, Xiangru Tang, Dragomir Radev, Alham Fikri Aji, Khalid Almubarak, Samuel Albanie, Zaid Alyafeai, Albert Webson, Edward Raff, and Colin Raffel. Crosslingual generalization through multitask finetuning. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki (eds.), *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pp. 15991–16111, Toronto, Canada, July 2023. Association for Computational Linguistics. . URL <https://aclanthology.org/2023.acl-long.891>.

[34] Milad Nasr, Nicholas Carlini, Jonathan Hayase, Matthew Jagielski, A. Feder Cooper, Daphne Ippolito, Christopher A. Choquette-Choo, Eric Wallace, Florian Tramèr, and Katherine Lee. Scalable extraction of training data from (production) language models. *arXiv*, abs/2311.17035, 2023.

[35] Gabriel Nicholas and Aliya Bhatia. Lost in translation: Large language models in non-english content analysis. *arXiv*, abs/2306.07377, 2023.

[36] NLLB-Team, Marta R. Costa-jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, Anna Sun, Skyler Wang, Guillaume Wenzek, Al Youngblood, Bapi Akula, Loic Barrault, Gabriel Mejia Gonzalez, Prangthip Hansanti, John Hoffman, Semarley Jarrett, Kaushik Ram Sadagopan, Dirk Rowe, Shannon Spruit, Chau Tran, Pierre Andrews, Necip Fazil Ayan, Shruti Bhosale, Sergey Edunov, Angela Fan, Cynthia Gao, Vedanuj Goswami, Francisco Guzmán, Philipp Koehn, Alexandre Mourachko, Christophe Ropers, Safiyyah Saleem, Holger Schwenk, and Jeff Wang. No language left behind: Scaling human-centered machine translation. .

[37] Ayomide Odumakinde, Daniel D’souza, Pat Verga, Beyza Ermis, and Sara Hooker. Multilingual arbitrage: Optimizing data pools to accelerate multilingual progress, 2024. URL <https://arxiv.org/abs/2408.14960>.

[38] Jessica Ojo, Kelechi Ogueji, Pontus Stenetorp, and David I. Adelani. How good are large language models on african languages? *arXiv*, abs/2311.07978, 2023.

[39] OpenAI. Gpt-4 technical report. *arXiv*, abs/2303.08774, 2023.

[40] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. *arXiv*, abs/2203.02155, 2022.

[41] Edoardo Maria Ponti, Goran Glavaš, Olga Majewska, Qianchu Liu, Ivan Vulić, and Anna Korhonen. Xcopa: A multilingual dataset for causal commonsense reasoning. pp. 2362–2376, November 2020. . URL <https://aclanthology.org/2020.emnlp-main.185>.

[42] Maja Popović. chrF++: words helping character n-grams. In *Proceedings of the Second Conference on Machine Translation*, pp. 612–618, Copenhagen, Denmark, September 2017. Association for Computational Linguistics. . URL <https://aclanthology.org/W17-4770>.

[43] qwen team Qwen Team. Qwen2.5: A party of foundation models, September 2024. URL <https://qwenlm.github.io/blog/qwen2.5/>.

[44] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D. Manning, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. *arXiv*, abs/2305.18290, 2023.

[45] Rafael Rafailov, Archit Sharma, Eric Mitchell, Stefano Ermon, Christopher D Manning, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. *arXiv preprint arXiv:2305.18290*, 2023.

[46] Angelika Romanou, Negar Foroutan, Anna Sotnikova, Zeming Chen, Sree Harsha Nelaturu, Shivalika Singh, Rishabh Maheshwary, Micol Altomare, Mohamed A Haggag, Alfonso Amayuelas, et al. Include: Evaluating multilingual language understanding with regional knowledge. *arXiv preprint arXiv:2411.19799*, 2024.

[47] Reva Schwartz, Apostol Vassilev, Kristen Greene, Lori Perine, Andrew Burt, Patrick Hall, et al. Towards a standard for identifying and managing bias in artificial intelligence. *NIST special publication*, 1270 (10.6028), 2022.

[48] Noam Shazeer. variants improve transformer. *CoRR*, abs/2002.05202, 2020. URL <https://arxiv.org/abs/2002.05202>.

[49] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners. In *The Eleventh International Conference on Learning Representations*, 2023. URL <https://openreview.net/forum?id=fR3wGCk-IXp>.

[50] Ken Shoemake. Animating rotation with quaternion curves. In *Proceedings of the 12th Annual Conference on Computer Graphics and Interactive Techniques*, SIGGRAPH ’85, pp. 245–254, New York, NY, USA, 1985. Association for Computing Machinery. ISBN 0897911660. . URL <https://doi.org/10.1145/325334.325242>.

[51] Ilia Shumailov, Zakhar Shumaylov, Yiren Zhao, Nicolas Papernot, Ross Anderson, and Yarin Gal. Ai models collapse when trained on recursively generated data. *Nature*, 631: 755–759, July 2024. ISSN 0028-0836. . This paper is dedicated to the memory of Professor Ross J. Anderson, our colleague and friend, who contributed much to this and other works we have produced over the years. We thank A. Thudi, D. Glukhov, P. Zaika, and D. Barak for useful discussions and feedback.

[52] Shivalika Singh, Angelika Romanou, Clémentine Fourrier, David I. Adelani, Jian Gang Ngui, Daniel Vila-Suero, Peerat Limkonchotiwat, Kelly Marchisio, Wei Qi Leong, Yosephine Susanto, Raymond Ng, Shayne Longpre, Wei-Yin Ko, Madeline Smith, Antoine Bosselut, Alice Oh, Andre F. T. Martins, Leshem Choshen, Daphne Ippolito, Enzo Ferrante, Marzieh Fadaee, Beyza Ermis, and Sara Hooker. Global mmlu: Understanding and addressing cultural and linguistic biases in multilingual evaluation, 2024. URL <https://arxiv.org/abs/2412.03304>.

[53] Shivalika Singh, Freddie Vargus, Daniel Dsouza, Börje F. Karlsson, Abinaya Mahendiran, Wei-Yin Ko, Herumb Shandilya, Jay Patel, Deividas Mataciunas, Laura OMahony, Mike Zhang, Ramith Hettiarachchi, Joseph Wilson, Marina Machado, Luisa Souza Moura, Dominik Krzemiński, Hakimeh Fadaei, Irem Ergün, Ifeoma Okoh, Aisha Alaagib, Oshan Mudannayake, Zaid Alyafeai, Vu Minh Chien, Sebastian Ruder, Surya Guthikonda, Emad A. Alghamdi, Sebastian Gehrmann, Niklas Muennighoff, Max Bartolo, Julia Kreutzer, Ahmet Üstün, Marzieh Fadaee, and Sara Hooker. Aya dataset: An open-access collection for multilingual instruction tuning. *arXiv preprint arXiv:2402.06619*, 2024.

[54] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *CoRR*, abs/2104.09864, 2021. URL <https://arxiv.org/abs/2104.09864>.

[55] Gemini Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023.

[56] Aniket Vashishtha, Kabir Ahuja, and Sunayana Sitaram. On evaluating and mitigating gender biases in multilingual settings. *arXiv*, abs/2307.01503, 2023.

[57] Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, and Mohit Bansal. Ties-merging: Resolving interference when merging models, 2023. URL <https://arxiv.org/abs/2306.01708>.

[58] Prateek Yadav, Tu Vu, Jonathan Lai, Alexandra Chronopoulou, Manaal Faruqui, Mohit Bansal, and Tsendsuren Munkhdalai. What matters for model merging at scale?, 2024. URL <https://arxiv.org/abs/2410.03617>.

[59] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, et al. Qwen2 technical report. *arXiv preprint arXiv:2407.10671*, 2024.

[60] Zheng-Xin Yong, Cristina Menghini, and Stephen H. Bach. Low-resource languages jailbreak GPT-4. *arXiv*, abs/2310.02446, 2023.

[61] Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, and Yongbin Li. Language models are super mario: Absorbing abilities from homologous models as a free lunch, 2024. URL <https://arxiv.org/abs/2311.03099>.

[62] Ahmet Üstün, Viraat Aryabumi, Zheng-Xin Yong, Wei-Yin Ko, Daniel D’souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, Freddie Vargus, Phil Blunsom, Shayne Longpre, Niklas Muennighoff, Marzieh Fadaee, Julia Kreutzer, and Sara Hooker. Aya model: An instruction finetuned open-access multilingual language model, 2024.

[^1]: <https://cohere.com/blog/command-series-0824>

[^2]: <https://cohere.com/blog/command-series-0824>

[^3]: We used `gpt-4o-2024-08-06` as our judge model. Details: <https://platform.openai.com/docs/models/gpt-4o>

[^4]: Google Translate API v3 docs: <https://cloud.google.com/translate/docs/advanced/translating-text-v3>

[^5]: <https://huggingface.co/Unbabel/XCOMET-XL>
