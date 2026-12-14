---
id: qwen:qwen3-technical-report
title: Qwen3 Technical Report
source_url: https://arxiv.org/abs/2505.09388v1
source_sha256: 84a5e2b1fa04bb774bf12ae606d1e6d9dd2147ed2ebe78a4cfeb91ba380ffdd5
arxiv_id: 2505.09388
arxiv_version: v1
arxiv_eprint_sha256: 0596fb3c87cf79bce3dbc105b67c27c7cb1201549c8ccbf33494e4a65781d75f
arxiv_main_tex: colm2024_conference.tex
---
# Qwen3 Technical Report

**Qwen Team**

**Abstract**

In this work, we present Qwen3, the latest version of the Qwen model family. Qwen3 comprises a series of large language models (LLMs) designed to advance performance, efficiency, and multilingual capabilities. The Qwen3 series includes models of both dense and Mixture-of-Expert (MoE) architectures, with parameter scales ranging from 0.6 to 235 billion. A key innovation in Qwen3 is the integration of thinking mode (for complex, multi-step reasoning) and non-thinking mode (for rapid, context-driven responses) into a unified framework. This eliminates the need to switch between different models—–such as chat-optimized models (e.g., GPT-4o) and dedicated reasoning models (e.g., QwQ-32B)—–and enables dynamic mode switching based on user queries or chat templates. Meanwhile, Qwen3 introduces a thinking budget mechanism, allowing users to allocate computational resources adaptively during inference, thereby balancing latency and performance based on task complexity. Moreover, by leveraging the knowledge from the flagship models, we significantly reduce the computational resources required to build smaller-scale models, while ensuring their highly competitive performance. Empirical evaluations demonstrate that Qwen3 achieves state-of-the-art results across diverse benchmarks, including tasks in code generation, mathematical reasoning, agent tasks, etc., competitive against larger MoE models and proprietary models. Compared to its predecessor Qwen2.5, Qwen3 expands multilingual support from 29 to 119 languages and dialects, enhancing global accessibility through improved cross-lingual understanding and generation capabilities. To facilitate reproducibility and community-driven research and development, all Qwen3 models are publicly accessible under Apache 2.0.

# 1 Introduction

The pursuit of artificial general intelligence (AGI) or artificial super intelligence (ASI) has long been a goal for humanity. Recent advancements in large foundation models, e.g., GPT-4o \[41\], Claude 3.7 \[5\], Gemini 2.5 \[16\], DeepSeek-V3 \[36\], Llama-4 \[40\], and Qwen2.5 \[70\], have demonstrated significant progress toward this objective. These models are trained on vast datasets spanning trillions of tokens across diverse domains and tasks, effectively distilling human knowledge and capabilities into their parameters. Furthermore, recent developments in reasoning models, optimized through reinforcement learning, highlight the potential for foundation models to enhance inference-time scaling and achieve higher levels of intelligence, e.g., o3 \[44\], DeepSeek-R1 \[23\]. While most state-of-the-art models remain proprietary, the rapid growth of open-source communities has substantially reduced the performance gap between open-weight and closed-source models. Notably, an increasing number of top-tier models \[40, 36, 23, 70\] are now being released as open-source, fostering broader research and innovation in artificial intelligence.

In this work, we introduce Qwen3, the latest series in our foundation model family, Qwen. Qwen3 is a collection of open-weight large language models (LLMs) that achieve state-of-the-art performance across a wide variety of tasks and domains. We release both dense and Mixture-of-Experts (MoE) models, with the number of parameters ranging from 0.6 billion to 235 billion, to meet the needs of different downstream applications. Notably, the flagship model, Qwen3-235B-A22B, is an MoE model with a total of 235 billion parameters and 22 billion activated ones per token. This design ensures both high performance and efficient inference.

Qwen3 introduces several key advancements to enhance its functionality and usability. First, it integrates two distinct operating modes, thinking mode and non-thinking mode, into a single model. This allows users to switch between these modes without alternating between different models, e.g., switching from Qwen2.5 to QwQ \[49\]. This flexibility ensures that developers and users can adapt the model’s behavior to suit specific tasks efficiently. Additionally, Qwen3 incorporates thinking budgets, providing users with fine-grained control over the level of reasoning effort applied by the model during task execution. This capability is crucial to the optimization of computational resources and performance, tailoring the model’s thinking behavior to meet varying complexity in real-world applications. Furthermore, Qwen3 has been pre-trained on 36 trillion tokens covering up to 119 languages and dialects, effectively enhancing its multilingual capabilities. This broadened language support amplifies its potential for deployment in global use cases and international applications. These advancements together establish Qwen3 as a cutting-edge open-source large language model family, capable of effectively addressing complex tasks across various domains and languages.

The pre-training process for Qwen3 utilizes a large-scale dataset consisting of approximately 36 trillion tokens, curated to ensure linguistic and domain diversity. To efficiently expand the training data, we employ a multi-modal approach: Qwen2.5-VL \[8\] is finetuned to extract text from extensive PDF documents. We also generate synthetic data using domain-specific models: Qwen2.5-Math \[71\] for mathematical content and Qwen2.5-Coder \[29\] for code-related data. The pre-training process follows a three-stage strategy. In the first stage, the model is trained on about 30 trillion tokens to build a strong foundation of general knowledge. In the second stage, it is further trained on knowledge-intensive data to enhance reasoning abilities in areas like science, technology, engineering, and mathematics (STEM) and coding. Finally, in the third stage, the model is trained on long-context data to increase its maximum context length from 4,096 to 32,768 tokens.

To better align foundation models with human preferences and downstream applications, we employ a multi-stage post-training approach that empowers both thinking (reasoning) and non-thinking modes. In the first two stages, we focus on developing strong reasoning abilities through long chain-of-thought (CoT) cold-start finetuning and reinforcement learning focusing on mathematics and coding tasks. In the final two stages, we combine data with and without reasoning paths into a unified dataset for further fine-tuning, enabling the model to handle both types of input effectively, and we then apply general-domain reinforcement learning to improve performance across a wide range of downstream tasks. For smaller models, we use strong-to-weak distillation, leveraging both off-policy and on-policy knowledge transfer from larger models to enhance their capabilities. Distillation from advanced teacher models significantly outperforms reinforcement learning in performance and training efficiency.

We evaluate both pre-trained and post-trained versions of our models across a comprehensive set of benchmarks spanning multiple tasks and domains. Experimental results show that our base pre-trained models achieve state-of-the-art performance. The post-trained models, whether in thinking or non-thinking mode, perform competitively against leading proprietary models and large mixture-of-experts (MoE) models such as o1, o3-mini, and DeepSeek-V3. Notably, our models excel in coding, mathematics, and agent-related tasks. For example, the flagship model Qwen3-235B-A22B achieves 85.7 on AIME’24 and 81.5 on AIME’25 \[2\], 70.7 on LiveCodeBench v5 \[30\], 2,056 on CodeForces, and 70.8 on BFCL v3 \[68\]. In addition, other models in the Qwen3 series also show strong performance relative to their size. Furthermore, we observe that increasing the thinking budget for thinking tokens leads to a consistent improvement in the model’s performance across various tasks.

In the following sections, we describe the design of the model architecture, provide details on its training procedures, present the experimental results of pre-trained and post-trained models, and finally, conclude this technical report by summarizing the key findings and outlining potential directions for future research.

# 2 Architecture

The Qwen3 series includes 6 dense models, namely Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B, Qwen3-8B, Qwen3-14B, and Qwen3-32B, and 2 MoE models, Qwen3-30B-A3B and Qwen3-235B-A22B. The flagship model, Qwen3-235B-A22B, has a total of 235B parameters with 22B activated ones. Below, we elaborate on the architecture of the Qwen3 models.

The architecture of the Qwen3 dense models is similar to Qwen2.5 \[70\], including using Grouped Query Attention (GQA, \[3\]), SwiGLU \[15\], Rotary Positional Embeddings (RoPE, \[57\]), and RMSNorm \[31\] with pre-normalization. Besides, we remove QKV-bias used in Qwen2 \[69\] and introduce QK-Norm \[17\] to the attention mechanism to ensure stable training for Qwen3. Key information on model architecture is provided in Table 1.

The Qwen3 MoE models share the same fundamental architecture as the Qwen3 dense models. Key information on model architecture is provided in Table 2. We follow Qwen2.5-MoE \[70\] and implement fine-grained expert segmentation \[14\]. The Qwen3 MoE models have 128 total experts with 8 activated experts per token. Unlike Qwen2.5-MoE, the Qwen3-MoE design excludes shared experts. Furthermore, we adopt the global-batch load balancing loss \[47\] to encourage expert specialization. These architectural and training innovations have yielded substantial improvements in model performance across downstream tasks.

Qwen3 models utilize Qwen’s tokenizer \[7\], which implements byte-level byte-pair encoding (BBPE, \[10, 60, 53\]) with a vocabulary size of 151,669.

| Models     | Layers | Heads (Q / KV) | Tie Embedding | Context Length |
|:-----------|:------:|:--------------:|:-------------:|:--------------:|
| Qwen3-0.6B |   28   |     16 / 8     |      Yes      |      32K       |
| Qwen3-1.7B |   28   |     16 / 8     |      Yes      |      32K       |
| Qwen3-4B   |   36   |     32 / 8     |      Yes      |      128K      |
| Qwen3-8B   |   36   |     32 / 8     |      No       |      128K      |
| Qwen3-14B  |   40   |     40 / 8     |      No       |      128K      |
| Qwen3-32B  |   64   |     64 / 8     |      No       |      128K      |

Table 1: Model architecture of Qwen3 dense models.

| Models | Layers | Heads (Q / KV) | \# Experts (Total / Activated) | Context Length |
|:---|:--:|:--:|:--:|:--:|
| Qwen3-30B-A3B | 48 | 32 / 4 | 128 / 8 | 128K |
| Qwen3-235B-A22B | 94 | 64 / 4 | 128 / 8 | 128K |

Table 2: Model architecture of Qwen3 MoE models.

# 3 Pre-training

In this section, we describe the construction of our pretraining data, the details of our pretraining approach, and present experimental results from evaluating the base models on standard benchmarks.

## 3.1 Pre-training Data

Compared with Qwen2.5 \[70\], we have significantly expanded the scale and diversity of our training data. Specifically, we collected twice as many pre-training tokens—covering three times more languages. All Qwen3 models are trained on a large and diverse dataset consisting of **119 languages and dialects**, with a total of **36 trillion tokens**. This dataset includes high-quality content in various domains such as coding, STEM (Science, Technology, Engineering, and Mathematics), reasoning tasks, books, multilingual texts, and synthetic data.

To further expand the pre-training data corpus, we first employ the Qwen2.5-VL model \[8\] to perform text recognition on a large volume of PDF-like documents. The recognized text is then refined using the Qwen2.5 model \[70\], which helps improve its quality. Through this two-step process, we are able to obtain an additional set of high-quality text tokens, amounting to trillions in total. Besides, we employ Qwen2.5 \[70\], Qwen2.5-Math \[71\], and Qwen2.5-Coder \[29\] models to synthesize trillions of text tokens in different formats, including textbooks, question-answering, instructions, and code snippets, covering dozens of domains. Finally, we further expand the pre-training corpus by incorporating additional multilingual data and introducing more languages. Compared to the pre-training data used in Qwen2.5, the number of supported languages has been significantly increased from 29 to 119, enhancing the model’s linguistic coverage and cross-lingual capabilities.

We have developed a multilingual data annotation system designed to enhance both the quality and diversity of training data. This system has been applied to our large-scale pre-training datasets, annotating over 30 trillion tokens across multiple dimensions such as educational value, fields, domains, and safety. These detailed annotations support more effective data filtering and combination. Unlike previous studies \[66, 20, 38\] that optimize the data mixture at the data source or domain level, our method optimizes the data mixture at the instance-level through extensive ablation experiments on small proxy models with the fine-grained data labels.

## 3.2 Pre-training Stage

The Qwen3 models are pre-trained through a three-stage process:

1.  **General Stage (S1)**: At the first pre-training stage, all Qwen3 models are trained on over 30 trillion tokens using a sequence length of 4,096 tokens. At this stage, the models have been fully pre-trained on language proficiency and general world knowledge, with training data covering 119 languages and dialects.

2.  **Reasoning Stage (S2)**: To further improve the reasoning ability, we optimize the pre-training corpus of this stage by increasing the proportion of STEM, coding, reasoning, and synthetic data. The models are further pre-trained with about 5T higher-quality tokens at a sequence length of 4,096 tokens. We also accelerate the learning rate decay during this stage.

3.  **Long Context Stage**: In the final pre-training stage, we collect high-quality long context corpora to extend the context length of Qwen3 models. All models are pre-trained on hundreds of billions of tokens with a sequence length of 32,768 tokens. The long context corpus includes 75% of text between 16,384 to 32,768 tokens in length, and 25% of text between 4,096 to 16,384 in length. Following Qwen2.5 \[70\], we increase the base frequency of RoPE from 10,000 to 1,000,000 using the ABF technique \[67\]. Meanwhile, we introduce YARN \[46\] and Dual Chunk Attention (DCA, \[4\]) to achieve a four-fold increase in sequence length capacity during inference.

Similar to Qwen2.5 \[70\], we develop scaling laws for optimal hyper-parameters (e.g., learning rate scheduler, and batch size) predictions based on three pre-training stages mentioned above. Through extensive experiments, we systematically study the relationship between model architecture, training data, training stage, and optimal training hyper-parameters. Finally, we set the predicted optimal learning rate and batch size strategy for each dense or MoE model.

## 3.3 Pre-training Evaluation

We conduct comprehensive evaluations of the base language models of the Qwen3 series. The evaluation of base models mainly focuses on their performance in general knowledge, reasoning, mathematics, scientific knowledge, coding, and multilingual capabilities. The evaluation datasets for pre-trained base models include 15 benchmarks:

- **General Tasks**: MMLU \[25\] (5-shot), MMLU-Pro \[62\] (5-shot, CoT), MMLU-redux \[21\] (5-shot), BBH \[58\] (3-shot, CoT), SuperGPQA \[18\](5-shot, CoT).

- **Math & STEM Tasks**: GPQA \[51\] (5-shot, CoT), GSM8K \[13\] (4-shot, CoT), MATH \[26\] (4-shot, CoT).

- **Coding Tasks**: EvalPlus \[37\] (0-shot) (Average of HumanEval \[12\], MBPP \[6\], Humaneval+, MBPP+) \[37\], MultiPL-E \[11\] (0-shot) (Python, C++, JAVA, PHP, TypeScript, C#, Bash, JavaScript), MBPP-3shot \[6\], CRUX-O of CRUXEval (1-shot) \[22\].

- **Multilingual Tasks**: MGSM \[55\] (8-shot, CoT), MMMLU \[42\] (5-shot), INCLUDE \[52\] (5-shot).

For the base model baselines, we compare the Qwen3 series base models with the Qwen2.5 base models \[70\] and other leading open-source base models, including DeepSeek-V3 Base \[36\], Gemma-3 \[59\], Llama-3 \[19\], and Llama-4 \[40\] series base models, in terms of scale of parameters. All models are evaluated using the same evaluation pipeline and the widely-used evaluation settings to ensure fair comparison.

#### Summary of Evaluation Results

Based on the overall evaluation results, we highlight some key conclusions of Qwen3 base models.

1.  Compared with the previously open-source SOTA dense and MoE base models (such as DeepSeek-V3 Base, Llama-4-Maverick Base, and Qwen2.5-72B-Base), Qwen3-235B-A22B-Base outperforms these models in most tasks with significantly fewer total parameters or activated parameters.

2.  For the Qwen3 MoE base models, our experimental results indicate that: (a) Using the same pre-training data, Qwen3 MoE base models can achieve similar performance to Qwen3 dense base models with only **1/5** activated parameters. (b) Due to the improvements of the Qwen3 MoE architecture, the scale-up of the training tokens, and more advanced training strategies, the Qwen3 MoE base models can outperform the Qwen2.5 MoE base models with less than **1/2** activated parameters and fewer total parameters. (c) Even with **1/10** of the activated parameters of the Qwen2.5 dense base model, the Qwen3 MoE base model can achieve comparable performance, which brings us significant advantages in inference and training costs.

3.  The overall performance of the Qwen3 dense base models is comparable to the Qwen2.5 base models at higher parameter scales. For example, Qwen3-1.7B/4B/8B/14B/32B-Base achieve comparable performance to Qwen2.5-3B/7B/14B/32B/72B-Base, respectively. Especially in STEM, coding, and reasoning benchmarks, the performance of Qwen3 dense base models even surpasses Qwen2.5 base models at higher parameter scales.

The detailed results are as follows.

|  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
|  | **Qwen2.5-72B** | **Qwen2.5-Plus** | **Llama-4-Maverick** | **DeepSeek-V3** | **Qwen3-235B-A22B** |
|  | **Base** | **Base** | **Base** | **Base** | **Base** |
| Architecture | Dense | MoE | MoE | MoE | MoE |
| \# Total Params | 72B | 271B | 402B | 671B | 235B |
| \# Activated Params | 72B | 37B | 17B | 37B | 22B |
| *General Tasks* |  |  |  |  |  |
| MMLU | 86.06 | 85.02 | 85.16 | <u>87.19</u> | **87.81** |
| MMLU-Redux | 83.91 | 82.69 | 84.05 | <u>86.14</u> | **87.40** |
| MMLU-Pro | 58.07 | 63.52 | <u>63.91</u> | 59.84 | **68.18** |
| SuperGPQA | 36.20 | 37.18 | 40.85 | <u>41.53</u> | **44.06** |
| BBH | <u>86.30</u> | 85.60 | 83.62 | 86.22 | **88.87** |
| *Math & STEM Tasks* |  |  |  |  |  |
| GPQA | <u>45.88</u> | 41.92 | 43.94 | 41.92 | **47.47** |
| GSM8K | 91.50 | <u>91.89</u> | 87.72 | 87.57 | **94.39** |
| MATH | 62.12 | 62.78 | <u>63.32</u> | 62.62 | **71.84** |
| *Coding Tasks* |  |  |  |  |  |
| EvalPlus | 65.93 | 61.43 | <u>68.38</u> | 63.75 | **77.60** |
| MultiPL-E | 58.70 | 62.16 | 57.28 | <u>62.26</u> | **65.94** |
| MBPP | <u>76.00</u> | 74.60 | 75.40 | 74.20 | **81.40** |
| CRUX-O | 66.20 | 68.50 | <u>77.00</u> | 76.60 | **79.00** |
| *Multilingual Tasks* |  |  |  |  |  |
| MGSM | 82.40 | 82.21 | 79.69 | <u>82.68</u> | **83.53** |
| MMMLU | 84.40 | 83.49 | 83.09 | <u>85.88</u> | **86.70** |
| INCLUDE | 69.05 | 66.97 | <u>73.47</u> | **75.17** | 73.46 |

Table 3: **Comparison among Qwen3-235B-A22B-Base and other representative strong open-source baselines. The highest, the second-best scores are shown in **bold** and <u>underlined</u>, respectively.**

#### Qwen3-235B-A22B-Base

We compare Qwen3-235B-A22B-Base to our previous similar-sized MoE Qwen2.5-Plus-Base \[70\] and other leading open-source base models: Llama-4-Maverick \[40\], Qwen2.5-72B-Base \[70\], DeepSeek-V3 Base \[36\]. From the results in Table 3, the Qwen3-235B-A22B-Base model attains the highest performance scores across most of the evaluated benchmarks. We further compare Qwen3-235B-A22B-Base with other baselines separately for the detailed analysis.

1.  Compared with the recently open-source model Llama-4-Maverick-Base, which has about **twice** the number of parameters, Qwen3-235B-A22B-Base still performs better on most benchmarks.

2.  Compared with the previously state-of-the-art open-source model DeepSeek-V3-Base, Qwen3-235B-A22B-Base outperforms DeepSeek-V3-Base on 14 out of 15 evaluation benchmarks with only about **1/3** the total number of parameters and **2/3** activated parameters, demonstrating the powerful and cost-effectiveness of our models.

3.  Compared with our previous MoE Qwen2.5-Plus of similar size, Qwen3-235B-A22B-Base significantly outperforms it with fewer parameters and activated parameters, which shows the remarkable advantages of Qwen3 in pre-training data, training strategy, and model architecture.

4.  Compared with our previous flagship open-source dense model Qwen2.5-72B-Base, Qwen3-235B-A22B-Base surpasses the latter in all benchmarks and uses fewer than **1/3** of the activated parameters. Meanwhile, due to the advantage of the model architecture, the inference costs and training costs on each trillion tokens of Qwen3-235B-A22B-Base are much cheaper than those of Qwen2.5-72B-Base.

|  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
|  | **Qwen2.5-32B** | **Qwen2.5-72B** | **Gemma-3-27B** | **Llama-4-Scout** | **Qwen3-32B** |
|  | **Base** | **Base** | **Base** | **Base** | **Base** |
| Architecture | Dense | Dense | Dense | MoE | Dense |
| \# Total Params | 32B | 72B | 27B | 109B | 32B |
| \# Activated Params | 32B | 72B | 27B | 17B | 32B |
| *General Tasks* |  |  |  |  |  |
| MMLU | 83.32 | **86.06** | 78.69 | 78.27 | <u>83.61</u> |
| MMLU-Redux | 81.97 | **83.91** | 76.53 | 71.09 | <u>83.41</u> |
| MMLU-Pro | 55.10 | <u>58.07</u> | 52.88 | 56.13 | **65.54** |
| SuperGPQA | 33.55 | <u>36.20</u> | 29.87 | 26.51 | **39.78** |
| BBH | 84.48 | <u>86.30</u> | 79.95 | 82.40 | **87.38** |
| *Math & STEM Tasks* |  |  |  |  |  |
| GPQA | <u>47.97</u> | 45.88 | 26.26 | 40.40 | **49.49** |
| GSM8K | <u>92.87</u> | 91.50 | 81.20 | 85.37 | **93.40** |
| MATH | 57.70 | **62.12** | 51.78 | 51.66 | <u>61.62</u> |
| *Coding Tasks* |  |  |  |  |  |
| EvalPlus | <u>66.25</u> | 65.93 | 55.78 | 59.90 | **72.05** |
| MultiPL-E | 58.30 | <u>58.70</u> | 45.03 | 47.38 | **67.06** |
| MBPP | 73.60 | <u>76.00</u> | 68.40 | 68.60 | **78.20** |
| CRUX-O | <u>67.80</u> | 66.20 | 60.00 | 61.90 | **72.50** |
| *Multilingual Tasks* |  |  |  |  |  |
| MGSM | 78.12 | <u>82.40</u> | 73.74 | 79.93 | **83.06** |
| MMMLU | 82.40 | **84.40** | 77.62 | 74.83 | <u>83.83</u> |
| INCLUDE | 64.35 | **69.05** | <u>68.94</u> | 68.09 | 67.87 |

Table 4: **Comparison among Qwen3-32B-Base and other strong open-source baselines. The highest and second-best scores are shown in **bold** and <u>underlined</u>, respectively.**

|  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
|  | **Gemma-3-12B** | **Qwen2.5-14B** | **Qwen2.5-32B** | **Qwen2.5-Turbo** | **Qwen3-14B** | **Qwen3-30B-A3B** |
|  | **Base** | **Base** | **Base** | **Base** | **Base** | **Base** |
| Architecture | Dense | Dense | Dense | MoE | Dense | MoE |
| \# Total Params | 12B | 14B | 32B | 42B | 14B | 30B |
| \# Activated Params | 12B | 14B | 32B | 6B | 14B | 3B |
| *General Tasks* |  |  |  |  |  |  |
| MMLU | 73.87 | 79.66 | **83.32** | 79.50 | 81.05 | <u>81.38</u> |
| MMLU-Redux | 70.70 | 76.64 | **81.97** | 77.11 | 79.88 | <u>81.17</u> |
| MMLU-Pro | 44.91 | 51.16 | 55.10 | 55.60 | <u>61.03</u> | **61.49** |
| SuperGPQA | 24.61 | 30.68 | 33.55 | 31.19 | <u>34.27</u> | **35.72** |
| BBH | 74.28 | 78.18 | **84.48** | 76.10 | 81.07 | <u>81.54</u> |
| *Math & STEM Tasks* |  |  |  |  |  |  |
| GPQA | 31.31 | 32.83 | **47.97** | 41.41 | 39.90 | <u>43.94</u> |
| GSM8K | 78.01 | 90.22 | **92.87** | 88.32 | <u>92.49</u> | 91.81 |
| MATH | 44.43 | 55.64 | 57.70 | 55.60 | **62.02** | <u>59.04</u> |
| *Coding Tasks* |  |  |  |  |  |  |
| EvalPlus | 52.65 | 60.70 | 66.25 | 61.23 | **72.23** | <u>71.45</u> |
| MultiPL-E | 43.03 | 54.79 | 58.30 | 53.24 | <u>61.69</u> | **66.53** |
| MBPP | 60.60 | 69.00 | <u>73.60</u> | 67.60 | 73.40 | **74.40** |
| CRUX-O | 52.00 | 61.10 | <u>67.80</u> | 60.20 | **68.60** | 67.20 |
| *Multilingual Tasks* |  |  |  |  |  |  |
| MGSM | 64.35 | 74.68 | 78.12 | 70.45 | **79.20** | <u>79.11</u> |
| MMMLU | 72.50 | 78.34 | **82.40** | 79.76 | 79.69 | <u>81.46</u> |
| INCLUDE | 63.34 | 60.26 | 64.35 | 59.25 | <u>64.55</u> | **67.00** |

Table 5: **Comparison among Qwen3-14B-Base, Qwen3-30B-A3B-Base, and other strong open-source baselines. The highest and second-best scores are shown in **bold** and <u>underlined</u>, respectively.**

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
|  | **Llama-3-8B** | **Qwen2.5-7B** | **Qwen2.5-14B** | **Qwen3-8B** |
|  | **Base** | **Base** | **Base** | **Base** |
| Architecture | Dense | Dense | Dense | Dense |
| \# Total Params | 8B | 7B | 14B | 8B |
| \# Activated Params | 8B | 7B | 14B | 8B |
| *General Tasks* |  |  |  |  |
| MMLU | 66.60 | 74.16 | **79.66** | <u>76.89</u> |
| MMLU-Redux | 61.59 | 71.06 | **76.64** | <u>76.17</u> |
| MMLU-Pro | 35.36 | 45.00 | <u>51.16</u> | **56.73** |
| SuperGPQA | 20.54 | 26.34 | <u>30.68</u> | **31.64** |
| BBH | 57.70 | 70.40 | <u>78.18</u> | **78.40** |
| *Math & STEM Tasks* |  |  |  |  |
| GPQA | 25.80 | <u>36.36</u> | 32.83 | **44.44** |
| GSM8K | 55.30 | 85.36 | **90.22** | <u>89.84</u> |
| MATH | 20.50 | 49.80 | <u>55.64</u> | **60.80** |
| *Coding Tasks* |  |  |  |  |
| EvalPlus | 44.13 | <u>62.18</u> | 60.70 | **67.65** |
| MultiPL-E | 31.45 | 50.73 | <u>54.79</u> | **58.75** |
| MBPP | 48.40 | 63.40 | <u>69.00</u> | **69.80** |
| CRUX-O | 36.80 | 48.50 | <u>61.10</u> | **62.00** |
| *Multilingual Tasks* |  |  |  |  |
| MGSM | 38.92 | 63.60 | <u>74.68</u> | **76.02** |
| MMMLU | 59.65 | 71.34 | **78.34** | <u>75.72</u> |
| IINCLUDE | 44.94 | 53.98 | **60.26** | <u>59.40</u> |

Table 6: **Comparison among Qwen8B-Base and other strong open-source baselines. The highest and second-best scores are shown in **bold** and <u>underlined</u>, respectively.**

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
|  | **Gemma-3-4B** | **Qwen2.5-3B** | **Qwen2.5-7B** | **Qwen3-4B** |
|  | **Base** | **Base** | **Base** | **Base** |
| Architecture | Dense | Dense | Dense | Dense |
| \# Total Params | 4B | 3B | 7B | 4B |
| \# Activated Params | 4B | 3B | 7B | 4B |
| *General Tasks* |  |  |  |  |
| MMLU | 59.51 | 65.62 | **74.16** | <u>72.99</u> |
| MMLU-Redux | 56.91 | 63.68 | <u>71.06</u> | **72.79** |
| MMLU-Pro | 29.23 | 34.61 | <u>45.00</u> | **50.58** |
| SuperGPQA | 17.68 | 20.31 | <u>26.34</u> | **28.43** |
| BBH | 51.70 | 56.30 | <u>70.40</u> | **72.59** |
| *Math & STEM Tasks* |  |  |  |  |
| GPQA | 24.24 | 26.26 | <u>36.36</u> | **36.87** |
| GSM8K | 43.97 | 79.08 | <u>85.36</u> | **87.79** |
| MATH | 26.10 | 42.64 | <u>49.80</u> | **54.10** |
| *Coding Tasks* |  |  |  |  |
| EvalPlus | 43.23 | 46.28 | <u>62.18</u> | **63.53** |
| MultiPL-E | 28.06 | 39.65 | <u>50.73</u> | **53.13** |
| MBPP | 46.40 | 54.60 | <u>63.40</u> | **67.00** |
| CRUX-O | 34.00 | 36.50 | <u>48.50</u> | **55.00** |
| *Multilingual Tasks* |  |  |  |  |
| MGSM | 33.11 | 47.53 | <u>63.60</u> | **67.74** |
| MMMLU | 59.62 | 65.55 | <u>71.34</u> | **71.42** |
| INCLUDE | 49.06 | 45.90 | <u>53.98</u> | **56.29** |

Table 7: **Comparison among Qwen3-4B-Base and other strong open-source baselines. The highest and second-best scores are shown in **bold** and <u>underlined</u>, respectively.**

|  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
|  | **Qwen2.5-0.5B** | **Qwen3-0.6B** | **Gemma-3-1B** | **Qwen2.5-1.5B** | **Qwen3-1.7B** |
|  | **Base** | **Base** | **Base** | **Base** | **Base** |
| Architecture | Dense | Dense | Dense | Dense | Dense |
| \# Total Params | 0.5B | 0.6B | 1B | 1.5B | 1.7B |
| \# Activated Params | 0.5B | 0.6B | 1B | 1.5B | 1.7B |
| *General Tasks* |  |  |  |  |  |
| MMLU | 47.50 | 52.81 | 26.26 | <u>60.90</u> | **62.63** |
| MMLU-Redux | 45.10 | 51.26 | 25.99 | <u>58.46</u> | **61.66** |
| MMLU-Pro | 15.69 | 24.74 | 9.72 | <u>28.53</u> | **36.76** |
| SuperGPQA | 11.30 | 15.03 | 7.19 | <u>17.64</u> | **20.92** |
| BBH | 20.30 | 41.47 | 28.13 | <u>45.10</u> | **54.47** |
| *Math & STEM Tasks* |  |  |  |  |  |
| GPQA | 24.75 | <u>26.77</u> | 24.75 | 24.24 | **28.28** |
| GSM8K | 41.62 | 59.59 | 2.20 | <u>68.54</u> | **75.44** |
| MATH | 19.48 | 32.44 | 3.66 | <u>35.00</u> | **43.50** |
| *Coding Tasks* |  |  |  |  |  |
| EvalPlus | 31.85 | 36.23 | 8.98 | <u>44.80</u> | **52.70** |
| MultiPL-E | 18.70 | 24.58 | 5.15 | <u>33.10</u> | **42.71** |
| MBPP | 29.80 | 36.60 | 9.20 | <u>43.60</u> | **55.40** |
| CRUX-O | 12.10 | 27.00 | 3.80 | <u>29.60</u> | **36.40** |
| *Multilingual Tasks* |  |  |  |  |  |
| MGSM | 12.07 | 30.99 | 1.74 | <u>32.82</u> | **50.71** |
| MMMLU | 31.53 | 50.16 | 26.57 | <u>60.27</u> | **63.27** |
| INCLUDE | 24.74 | 34.26 | 25.62 | <u>39.55</u> | **45.57** |

Table 8: **Comparison among Qwen3-1.7B-Base, Qwen3-0.6B-Base, and other strong open-source baselines. The highest and second-best scores are shown in **bold** and <u>underlined</u>, respectively.**

#### Qwen3-32B-Base

Qwen3-32B-Base is our largest dense model among the Qwen3 series. We compare it to the baselines of similar sizes, including Gemma-3-27B \[59\] and Qwen2.5-32B \[70\]. In addition, we introduce two strong baselines: the recently open-source MoE model Llama-4-Scout, which has three times the parameters of Qwen3-32B-Base but half the activated parameters; and our previous flagship open-source dense model Qwen2.5-72B-Base, which has more than twice the number of parameters compared to Qwen3-32B-Base. The results are shown in Table 4, which support three key conclusions:

1.  Compared with the similar-sized models, Qwen3-32B-Base outperforms Qwen2.5-32B-Base and Gemma-3-27B Base on most benchmarks. Notably, Qwen3-32B-Base achieves 65.54 on MMLU-Pro and 39.78 on SuperGPQA, significantly outperforming its predecessor Qwen2.5-32B-Base. In addition, Qwen3-32B-Base achieves significantly higher encoding benchmark scores than all baseline models.

2.  Surprisingly, we find that Qwen3-32B-Base achieves competitive results compared to Qwen2.5-72B-Base. Although Qwen3-32B-Base has less than half the number of parameters of Qwen2.5-72B-Base, it outperforms Qwen2.5-72B-Base in 10 of the 15 evaluation benchmarks. On coding, mathematics, and reasoning benchmarks, Qwen3-32B-Base has remarkable advantages.

3.  Compared to Llama-4-Scout-Base, Qwen3-32B-Base significantly outperforms it on all 15 benchmarks, with only one-third of the number of parameters of Llama-4-Scout-Base, but twice the number of activated parameters.

#### Qwen3-14B-Base & Qwen3-30B-A3B-Base

The evaluation of the Qwen3-14B-Base and Qwen3-30B-A3B-Base is compared against baselines of similar sizes, including Gemma-3-12B Base, Qwen2.5-14B Base. Similarly, we also introduce two strong baselines: (1) Qwen2.5-Turbo \[70\], which has 42B parameters and 6B activated parameters. Note that its activated parameters are twice those of Qwen3-30B-A3B-Base. (2) Qwen2.5-32B-Base, which has 11 times the activated parameters of Qwen3-30B-A3B and more than twice that of Qwen3-14B. The results are shown in Table 5, where we can draw the following conclusions.

1.  Compared with the similar-sized models, Qwen3-14B-Base significantly performs better than Qwen2.5-14B-Base and Gemma-3-12B-Base on all 15 benchmarks.

2.  Similarly, Qwen3-14B-Base also achieves very competitive results compared to Qwen2.5-32B-Base with less than half of the parameters.

3.  With only 1/5 activated non-embedding parameters, Qwen3-30B-A3B significantly outperforms Qwen2.5-14B-Base on all tasks, and achieves comparable performance to Qwen3-14B-Base and Qwen2.5-32B-Base, which brings us significant advantages in inference and training costs.

#### Qwen3-8B / 4B / 1.7B / 0.6B-Base

For edge-side models, we take similar-sized Qwen2.5, Llama-3, and Gemma-3 base models as the baselines. The results can be seen in Table 6, Table 7, and Table 8. All Qwen3 8B / 4B / 1.7B / 0.6B-Base models continue to maintain strong performance across nearly all benchmarks. Notably, Qwen3-8B / 4B / 1.7B-Base models even outperform larger size Qwen2.5-14B / 7B / 3B Base models on over half of the benchmarks, especially on STEM-related and coding benchmarks, reflecting the significant improvement of the Qwen3 models.

# 4 Post-training

![](images/a97648dff3b87935e8ed7764904e0991fce356e0659ea2c404f4fca58d2c8c8b.webp)

Figure 1: Post-training pipeline of the Qwen3 series models.

The post-training pipeline of Qwen3 is strategically designed with two core objectives:

1.  **Thinking Control**: This involves the integration of two distinct modes, namely the “non-thinking” and “thinking” modes, providing users with the flexibility to choose whether the model should engage in reasoning or not, and to control the depth of thinking by specifying a token budget for the thinking process.

2.  **Strong-to-Weak Distillation**: This aims to streamline and optimize the post-training process for lightweight models. By leveraging the knowledge from large-scale models, we substantially reduce both the computational costs and the development efforts required for building smaller-scale models.

As illustrated in Figure 1, the flagship models in the Qwen3 series follow a sophisticated four-stage training process. The first two stages focus on developing the models’ “thinking” abilities. The next two stages aim to integrate strong “non-thinking” functionalities into the models.

Preliminary experiments suggest that directly distilling the output logits from teacher models into lightweight student models can effectively enhance their performance while maintaining fine-grained control over their reasoning processes. This approach eliminates the necessity of performing an exhaustive four-stage training process individually for every small-scale model. It leads to better immediate performance, as indicated by higher Pass@1 scores, and also improves the model’s ability of exploration, as reflected in improved Pass@64 results. In addition, it achieves these gains with much greater training efficiency, requiring only 1/10 of the GPU hours compared to the four-stage training method.

In the following sections, we present the four-stage training process and provide a detailed explanation of the Strong-to-Weak Distillation approach.

## 4.1 Long-CoT Cold Start

We begin by curating a comprehensive dataset that spans a wide range of categories, including math, code, logical reasoning, and general STEM problems. Each problem in the dataset is paired with verified reference answers or code-based test cases. This dataset serves as the foundation for the “cold start” phase of long Chain-of-Thought (long-CoT) training.

The dataset construction involves a rigorous two-phase filtering process: query filtering and response filtering. In the query filtering phase, we use Qwen2.5-72B-Instruct to identify and remove queries that are not easily verifiable. This includes queries containing multiple sub-questions or those asking for general text generation. Furthermore, we exclude queries that Qwen2.5-72B-Instruct can answer correctly without using CoT reasoning. This helps prevent the model from relying on superficial guessing and ensures that only complex problems requiring deeper reasoning are included. Additionally, we annotate each query’s domain using Qwen2.5-72B-Instruct to maintain balanced domain representation across the dataset.

After reserving a validation query set, we generate $N$ candidate responses for each remaining query using QwQ-32B \[50\]. When QwQ-32B consistently fails to generate correct solutions, human annotators manually assess the accuracy of the responses. For queries with positive Pass@$N$, further stringent filtering criteria are applied to remove responses that (1) yield incorrect final answers, (2) contain substantial repetition, (3) clearly indicate guesswork without adequate reasoning, (4) exhibit inconsistencies between the thinking and summary contents, (5) involve inappropriate language mixing or stylistic shifts, or (6) are suspected of being overly similar to potential validation set items. Subsequently, a carefully selected subset of the refined dataset is used for the initial cold-start training of the reasoning patterns. The objective at this stage is to instill foundational reasoning patterns in the model without overly emphasizing immediate reasoning performance. This approach ensures that the model’s potential is not limited, allowing for greater flexibility and improvement during the subsequent reinforcement learning (RL) phase. To achieve this objective effectively, it is preferable to minimize both the number of training samples and the training steps during this preparatory phase.

## 4.2 Reasoning RL

The query-verifier pairs used in the Reasoning RL stage must satisfy the following four criteria: (1) They were not used during the cold-start phase. (2) They are learnable for the cold-start model. (3) They are as challenging as possible. (4) They cover a broad range of sub-domains. We ultimately collect a total of 3,995 query-verifier pairs, and employed GRPO \[54\] to update the model parameters. We observe that using a large batch size and a high number of rollouts per query, along with off-policy training to improve sample efficiency, is beneficial to the training process. We have also addressed how to balance exploration and exploitation by controlling the model’s entropy to increase steadily or remain stable, which is crucial for maintaining stable training. As a result, we achieve consistent improvements in both training reward and validation performance over the course of a single RL run, without any manual intervention on hyperparameters. For instance, the AIME’24 score of the Qwen3-235B-A22B model increases from 70.1 to 85.1 over a total of 170 RL training steps.

## 4.3 Thinking Mode Fusion

The goal of the Thinking Mode Fusion stage is to integrate the “non-thinking” capabilities into the previously developed “thinking” model. This approach allows developers to manage and control reasoning behaviors, while also reducing the cost and complexity of deploying separate models for thinking and non-thinking tasks. To achieve this, we conduct continual supervised fine-tuning (SFT) on the Reasoning RL model and design a chat template to fuse the two modes. Moreover, we find that models capable of handling both modes proficiently perform consistently well under different thinking budgets.

#### Construction of SFT data.

The SFT dataset combines both the “thinking” and “non-thinking” data. To ensure that the performance of the Stage 2 model is not compromised by the additional SFT, the “thinking” data is generated via rejection sampling on Stage 1 queries using the Stage 2 model itself. The “non-thinking” data, on the other hand, is carefully curated to cover a diverse range of tasks, including coding, mathematics, instruction-following, multilingual tasks, creative writing, question answering, and role-playing. Additionally, we employ automatically generated checklists for assessing the response quality of “non-thinking” data. To enhance the performance on tasks with low-resource languages, we particularly increase the proportion of translation tasks.

#### Chat Template Design.

To better integrate the two modes and enable users to dynamically switch the model’s thinking process, we design chat templates for Qwen3, as shown in Table 9. Specifically, for samples in thinking mode and non-thinking mode, we introduce `/think` and `/no_think` flags in the user query or system message, respectively. This allows the model to follow the user’s input and select the appropriate thinking mode accordingly. For non-thinking mode samples, we retain an empty thinking block in the assistant’s response. This design ensures internal format consistency within the model and allows developers to prevent the model from engaging in thinking behavior by concatenating an empty think block in the chat template. By default, the model operates in thinking mode; therefore, we add some thinking mode training samples where the user queries do not include `/think` flags. For more complex multi-turn dialogs, we randomly insert multiple `/think` and `/no_think` flags into users’ queries, with the model response adhering to the last flag encountered.

#### Thinking Budget.

An additional advantage of Thinking Mode Fusion is that, once the model learns to respond in both non-thinking and thinking modes, it naturally develops the ability to handle intermediate cases—generating responses based on incomplete thinking. This capability lays the foundation for implementing budget control over the model’s thinking process. Specifically, when the length of the model’s thinking reaches a user-defined threshold, we manually halt the thinking process and insert the stop-thinking instruction: “`Considering the limited time by the user, I have to give the solution based on the thinking directly now.\n</think>.\n\n`”. After this instruction is inserted, the model proceeds to generate a final response based on its accumulated reasoning up to that point. It is worth noting that this ability is not explicitly trained but emerges naturally as a result of applying Thinking Mode Fusion.

<table>
<caption>Table 9: <strong>Examples of SFT data for thinking and non-thinking modes during the thinking mode fusion stage.</strong> For the thinking mode, the <code>/think</code> flag can be omitted since it represents the default behavior. This feature has been implemented in the chat template<a href="#fn1" class="footnote-ref" id="fnref1" role="doc-noteref"><sup>1</sup></a> supported by the Hugging Face’s tokenizer, where the thinking mode can be disabled using an additional parameter <code>enable_thinking=False</code>. </caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Thinking Mode</strong></th>
<th style="text-align: left;"><strong>Non-Thinking Mode</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><table>
<caption>Table 9: <strong>Examples of SFT data for thinking and non-thinking modes during the thinking mode fusion stage.</strong> For the thinking mode, the <code>/think</code> flag can be omitted since it represents the default behavior. This feature has been implemented in the chat template<a href="#fn2" class="footnote-ref" id="fnref2" role="doc-noteref"><sup>2</sup></a> supported by the Hugging Face’s tokenizer, where the thinking mode can be disabled using an additional parameter <code>enable_thinking=False</code>. </caption>
<tbody>
<tr>
<td style="text-align: left;"><code>&lt;|im_start|&gt;user</code></td>
</tr>
<tr>
<td style="text-align: left;"><span style="color: blue"><code>{query}</code></span><code> </code><span style="color: red"><code>/think</code></span><code>&lt;|im_end|&gt;</code></td>
</tr>
<tr>
<td style="text-align: left;"><code>&lt;|im_start|&gt;assistant</code></td>
</tr>
<tr>
<td style="text-align: left;"><code>&lt;think&gt;</code></td>
</tr>
<tr>
<td style="text-align: left;"><span style="color: red"><code>{thinking_content}</code></span></td>
</tr>
<tr>
<td style="text-align: left;"><code>&lt;/think&gt;</code></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><span style="color: blue"><code>{response}</code></span><code>&lt;|im_end|&gt;</code></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;"><table>
<caption>Table 9: <strong>Examples of SFT data for thinking and non-thinking modes during the thinking mode fusion stage.</strong> For the thinking mode, the <code>/think</code> flag can be omitted since it represents the default behavior. This feature has been implemented in the chat template<a href="#fn3" class="footnote-ref" id="fnref3" role="doc-noteref"><sup>3</sup></a> supported by the Hugging Face’s tokenizer, where the thinking mode can be disabled using an additional parameter <code>enable_thinking=False</code>. </caption>
<tbody>
<tr>
<td style="text-align: left;"><code>&lt;|im_start|&gt;user</code></td>
</tr>
<tr>
<td style="text-align: left;"><span style="color: blue"><code>{query}</code></span><code> </code><span style="color: red"><code>/no_think</code></span><code>&lt;|im_end|&gt;</code></td>
</tr>
<tr>
<td style="text-align: left;"><code>&lt;|im_start|&gt;assistant</code></td>
</tr>
<tr>
<td style="text-align: left;"><code>&lt;think&gt;</code></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><code>&lt;/think&gt;</code></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><span style="color: blue"><code>{response}</code></span><code>&lt;|im_end|&gt;</code></td>
</tr>
</tbody>
</table></td>
</tr>
</tbody>
</table>
<hr />
<ol>
<li id="fn1"><a href="https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json" class="uri">https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json</a>↩︎</li>
<li id="fn2"><a href="https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json" class="uri">https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json</a>↩︎</li>
<li id="fn3"><a href="https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json" class="uri">https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json</a>↩︎</li>
</ol>

## 4.4 General RL

The General RL stage aims to broadly enhance the models’ capabilities and stability across diverse scenarios. To facilitate this, we have established a sophisticated **reward system** covering **over 20 distinct tasks**, each with customized scoring criteria. These tasks specifically target enhancements in the following core capabilities:

- **Instruction Following**: This capability ensures that models accurately interpret and follow user instructions, including requirements related to content, format, length, and the use of structured output, delivering responses that align with user expectations.

- **Format Following**: In addition to explicit instructions, we expect the model to adhere to specific formatting conventions. For instance, it should respond appropriately to the `/think` and `/no_think` flags by switching between thinking and non-thinking modes, and consistently use designated tokens (e.g., `<think>` and `</think>`) to separate the thinking and response parts in the final output.

- **Preference Alignment**: For open-ended queries, preference alignment focuses on improving the model’s helpfulness, engagement, and style, ultimately delivering a more natural and satisfying user experience.

- **Agent Ability**: This involves training the model to correctly invoke tools via designated interfaces. During the RL rollout, the model is allowed to perform complete multi-turn interaction cycles with real environment execution feedback, thereby improving its performance and stability in long-horizon decision-making tasks.

- **Abilities for Specialized Scenarios**: In more specialized scenarios, we design tasks tailored to the specific context. For example, in Retrieval-Augmented Generation (RAG) tasks, we incorporate reward signals to guide the model toward generating accurate and contextually appropriate responses, thereby minimizing the risk of hallucination.

To provide feedback for the aforementioned tasks, we utilized three distinct types of rewards:

1.  **Rule-based Reward**: The rule-based reward has been widely used in the reasoning RL stage, and is also useful for general tasks such as instruction following \[32\] and format adherence. Well-designed rule-based rewards can assess the correctness of model outputs with high precision, preventing issues like reward hacking.

2.  **Model-based Reward with Reference Answer**: In this approach, we provide a reference answer for each query and prompt Qwen2.5-72B-Instruct to score the model’s response based on this reference. This method allows for more flexible handling of diverse tasks without requiring strict formatting, avoiding false negatives that can occur with purely rule-based rewards.

3.  **Model-based Reward without Reference Answer**: Leveraging human preference data, we train a reward model to assign scalar scores to model responses. This approach, which does not depend on a reference answer, can handle a broader range of queries while effectively enhancing the model’s engagement and helpfulness.

## 4.5 Strong-to-Weak Distillation

The Strong-to-Weak Distillation pipeline is specifically designed to optimize lightweight models, encompassing 5 dense models (Qwen3-0.6B, 1.7B, 4B, 8B, and 14B) and one MoE model (Qwen3-30B-A3B). This approach enhances model performance while effectively imparting robust mode-switching capabilities. The distillation process is divided into two primary phases:

1.  **Off-policy Distillation**: At this initial phase, we combine the outputs of teacher models generated with both `/think` and `/no_think` modes for response distillation. This helps lightweight student models develop basic reasoning skills and the ability to switch between different modes of thinking, laying a solid foundation for the next on-policy training phase.

2.  **On-policy Distillation**: In this phase, the student model generates on-policy sequences for fine-tuning. Specifically, prompts are sampled, and the student model produces responses in either `/think` or `/no_think` mode. The student model is then fine-tuned by aligning its logits with those of a teacher model (Qwen3-32B or Qwen3-235B-A22B) to minimize the KL divergence.

## 4.6 Post-training Evaluation

To comprehensively evaluate the quality of instruction-tuned models, we adopted automatic benchmarks to assess model performance under both thinking and non-thinking modes. These benchmarks are categorized into several dimensions:

- **General Tasks**: We utilize benchmarks including MMLU-Redux \[21\], GPQA-Diamond \[51\], C-Eval \[28\], and LiveBench (2024-11-25) \[63\]. For GPQA-Diamond, we sample 10 times for each query and report the averaged accuracy.

- **Alignment Tasks**: To evaluate how well the model aligns with human preferences, we employ a suite of specialized benchmarks. For instruction-following performance, we report the strict-prompt accuracy of IFEval \[73\]. To assess alignment with human preferences on general topics, we utilize Arena-Hard \[33\] and AlignBench v1.1 \[39\]. For writing tasks, we rely on Creative Writing V3 \[45\] and WritingBench \[64\] to evaluate the model’s proficiency and creativity.

- **Math & Text Reasoning**: For evaluating mathematical and logical reasoning skills, we employ high-level math benchmarks including MATH-500 \[34\], AIME’24 and AIME’25 \[2\], and text reasoning tasks including ZebraLogic \[35\] and AutoLogi \[74\]. For AIME problems, each year’s questions include Part I and Part II, totaling 30 questions. For each question, we sample 64 times and take the average accuracy as the final score.

- **Agent & Coding**: To test the model’s proficiency in coding and agent-based tasks, we use BFCL v3 \[68\], LiveCodeBench (v5, 2024.10-2025.02) \[30\], and Codeforces Ratings from CodeElo \[48\]. For BFCL, all Qwen3 models are evaluated using the FC format, and yarn was used to deploy the models to a context length of 64k for Multi-Turn evaluation. Some baselines are derived from the BFCL leaderboard, taking the higher scores between FC and Prompt formats. For models not reported on the leaderboard, the Prompt formats are evaluated. For LiveCodeBench, for the non-thinking mode, we use the officially recommended prompt, while for the thinking mode, we adjust the prompt template to allow the model to think more freely, by removing the restriction `You will not return anything except for the program`. To evaluate the performance gap between models and competitive programming experts, we use CodeForces to calculate Elo ratings. In our benchmark, each problem is solved by generating up to eight independent reasoning attempts.

- **Multilingual Tasks**: For multilingual capabilities, we evaluate four kinds of tasks: instruction following, knowledge, mathematics, and logical reasoning. Instruction following is assessed using Multi-IF \[24\], which focuses on 8 key languages. Knowledge assessment consisted of two types: regional knowledge evaluated through INCLUDE \[52\], covering 44 languages, and general knowledge assessed with MMMLU \[42\] across 14 languages, excluding the unoptimized Yoruba language; for these two benchmarks, we sample only 10% of the original data to improve evaluation efficiency. The mathematics task employ MT-AIME2024 \[56\], encompassing 55 languages, and PolyMath \[61\], which includes 18 languages. Logical reasoning is evaluated using MlogiQA, covering 10 languages, sourced from Zhang et al. \[72\].

<table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<thead>
<tr>
<th style="text-align: left;">Benchmark</th>
<th style="text-align: center;"># Langs</th>
<th style="text-align: left;">Languages</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">8</td>
<td style="text-align: left;"><table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<tbody>
<tr>
<td style="text-align: left;">en, es, fr, hi, it, pt, ru, zh</td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">44</td>
<td style="text-align: left;"><table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<tbody>
<tr>
<td style="text-align: left;">ar, az, be, bg, bn, de, el, es, et, eu, fa, fi, fr, he, hi, hr, hu, hy, id, it, ja, ka,</td>
</tr>
<tr>
<td style="text-align: left;">kk, ko, lt, mk, ml, ms, ne, nl, pl, pt, ru, sq, sr, ta, te, tl, tr, uk, ur, uz, vi, zh</td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">14</td>
<td style="text-align: left;"><table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<tbody>
<tr>
<td style="text-align: left;">ar, bn, de, en, es, fr, hi, id, it, ja, ko, pt, sw, zh</td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">55</td>
<td style="text-align: left;"><table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<tbody>
<tr>
<td style="text-align: left;">af, ar, bg, bn, ca, cs, cy, da, de, el, en, es, et, fa, fi, fr, gu, he, hi, hr, hu, id,</td>
</tr>
<tr>
<td style="text-align: left;">it, ja, kn, ko, lt, lv, mk, ml, mr, ne, nl, no, pa, pl, pt, ro, ru, sk, sl, so, sq, sv,</td>
</tr>
<tr>
<td style="text-align: left;">sw, ta, te, th, tl, tr, uk, ur, vi, zh-Hans, zh-Hant</td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">18</td>
<td style="text-align: left;"><table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<tbody>
<tr>
<td style="text-align: left;">ar, bn, de, en, es, fr, id, it, ja, ko, ms, pt, ru, sw, te, th, vi, zh</td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">10</td>
<td style="text-align: left;"><table>
<caption>Table 10: <strong>Multilingual benchmarks and the included languages.</strong> The languages are identified in IETF language tags.</caption>
<tbody>
<tr>
<td style="text-align: left;">ar, en, es, fr, ja, ko, pt, th, vi, zh</td>
</tr>
</tbody>
</table></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>OpenAI-o1</strong></th>
<th style="text-align: center;"><strong>DeepSeek-R1</strong></th>
<th style="text-align: center;"><table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Grok-3-Beta</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>(Think)</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Gemini2.5-Pro</strong></th>
<th style="text-align: center;"><strong>Qwen3-235B-A22B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">MoE</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">MoE</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">37B</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">22B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">671B</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">235B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">92.8</td>
<td style="text-align: center;"><u>92.9</u></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>93.7</strong></td>
<td style="text-align: center;">92.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">78.0</td>
<td style="text-align: center;">71.5</td>
<td style="text-align: center;"><u>80.2</u></td>
<td style="text-align: center;"><strong>84.0</strong></td>
<td style="text-align: center;">71.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;"><strong>91.8</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">82.9</td>
<td style="text-align: center;"><u>89.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">75.7</td>
<td style="text-align: center;">71.6</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>82.4</strong></td>
<td style="text-align: center;"><u>77.1</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;"><strong>92.6</strong></td>
<td style="text-align: center;">83.3</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><u>89.5</u></td>
<td style="text-align: center;">83.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">92.1</td>
<td style="text-align: center;">92.3</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>96.4</strong></td>
<td style="text-align: center;"><u>95.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">8.86</td>
<td style="text-align: center;">8.76</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>9.03</strong></td>
<td style="text-align: center;"><u>8.94</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">81.7</td>
<td style="text-align: center;"><u>85.5</u></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>86.0</strong></td>
<td style="text-align: center;">84.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">7.69</td>
<td style="text-align: center;">7.71</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>8.09</strong></td>
<td style="text-align: center;"><u>8.03</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">96.4</td>
<td style="text-align: center;">97.3</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><strong>98.8</strong></td>
<td style="text-align: center;"><u>98.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;">79.8</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;"><strong>92.0</strong></td>
<td style="text-align: center;"><u>85.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">79.2</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;"><u>81.5</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;"><u>81.0</u></td>
<td style="text-align: center;">78.7</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>87.4</strong></td>
<td style="text-align: center;">80.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">79.8</td>
<td style="text-align: center;"><u>86.1</u></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">85.4</td>
<td style="text-align: center;"><strong>89.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;"><u>67.8</u></td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;"><strong>70.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">63.9</td>
<td style="text-align: center;">64.3</td>
<td style="text-align: center;"><u>70.6</u></td>
<td style="text-align: center;">70.4</td>
<td style="text-align: center;"><strong>70.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;">1891 / 96.7%</td>
<td style="text-align: center;"><u>2029 / 98.1%</u></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">2001 / 97.9%</td>
<td style="text-align: center;"><strong>2056 / 98.2%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 11: <strong>Comparison among Qwen3-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>77.8</strong></td>
<td style="text-align: center;"><u>71.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;"><u>84.6</u></td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>85.1</strong></td>
<td style="text-align: center;">78.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;"><strong>88.4</strong></td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><u>86.9</u></td>
<td style="text-align: center;">84.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">67.4</td>
<td style="text-align: center;">73.5</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><u>76.9</u></td>
<td style="text-align: center;"><strong>80.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><u>52.2</u></td>
<td style="text-align: center;"><strong>54.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><u>75.6</u></td>
<td style="text-align: center;"><strong>77.1</strong></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-2024-11-20</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>DeepSeek-V3</strong></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-72B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>LLaMA-4</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Maverick</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-235B-A22B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">MoE</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">MoE</td>
<td style="text-align: center;">MoE</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">37B</td>
<td style="text-align: center;">72B</td>
<td style="text-align: center;">17B</td>
<td style="text-align: center;">22B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">671B</td>
<td style="text-align: center;">72B</td>
<td style="text-align: center;">402B</td>
<td style="text-align: center;">235B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;">86.8</td>
<td style="text-align: center;"><strong>91.8</strong></td>
<td style="text-align: center;"><u>89.2</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">46.0</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;"><strong>69.8</strong></td>
<td style="text-align: center;"><u>62.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;"><strong>86.5</strong></td>
<td style="text-align: center;">84.7</td>
<td style="text-align: center;">83.5</td>
<td style="text-align: center;"><u>86.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;"><u>60.5</u></td>
<td style="text-align: center;">51.4</td>
<td style="text-align: center;">59.5</td>
<td style="text-align: center;"><strong>62.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;"><u>86.5</u></td>
<td style="text-align: center;">86.1</td>
<td style="text-align: center;">84.1</td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;">83.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">85.3</td>
<td style="text-align: center;"><u>85.5</u></td>
<td style="text-align: center;">81.2</td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;"><strong>96.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">8.42</td>
<td style="text-align: center;"><u>8.64</u></td>
<td style="text-align: center;">7.89</td>
<td style="text-align: center;">7.97</td>
<td style="text-align: center;"><strong>8.91</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;"><strong>81.1</strong></td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;"><u>80.4</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;"><u>7.11</u></td>
<td style="text-align: center;">6.49</td>
<td style="text-align: center;">7.06</td>
<td style="text-align: center;">5.46</td>
<td style="text-align: center;"><strong>7.70</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">90.2</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;"><u>90.6</u></td>
<td style="text-align: center;"><strong>91.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">11.1</td>
<td style="text-align: center;"><u>39.2</u></td>
<td style="text-align: center;">18.9</td>
<td style="text-align: center;">38.5</td>
<td style="text-align: center;"><strong>40.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">7.6</td>
<td style="text-align: center;"><strong>28.8</strong></td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;">15.9</td>
<td style="text-align: center;"><u>24.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">27.4</td>
<td style="text-align: center;"><strong>42.1</strong></td>
<td style="text-align: center;">26.6</td>
<td style="text-align: center;"><u>40.0</u></td>
<td style="text-align: center;">37.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;"><u>76.1</u></td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;"><strong>83.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;"><strong>72.5</strong></td>
<td style="text-align: center;">57.6</td>
<td style="text-align: center;">63.4</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;"><u>68.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">32.7</td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;">30.7</td>
<td style="text-align: center;"><strong>37.2</strong></td>
<td style="text-align: center;"><u>35.3</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;">864 / 35.4%</td>
<td style="text-align: center;"><u>1134 / 54.1%</u></td>
<td style="text-align: center;">859 / 35.0%</td>
<td style="text-align: center;">712 / 24.3%</td>
<td style="text-align: center;"><strong>1387 / 75.7%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 12: <strong>Comparison among Qwen3-235B-A22B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">65.6</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;"><strong>75.5</strong></td>
<td style="text-align: center;"><u>70.2</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;"><u>78.8</u></td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;">75.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;"><u>81.1</u></td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;"><strong>82.5</strong></td>
<td style="text-align: center;">79.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">9.2</td>
<td style="text-align: center;">20.9</td>
<td style="text-align: center;">12.7</td>
<td style="text-align: center;"><u>27.0</u></td>
<td style="text-align: center;"><strong>32.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">13.7</td>
<td style="text-align: center;">20.4</td>
<td style="text-align: center;">16.9</td>
<td style="text-align: center;"><u>26.1</u></td>
<td style="text-align: center;"><strong>27.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">57.4</td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">59.3</td>
<td style="text-align: center;"><u>59.9</u></td>
<td style="text-align: center;"><strong>67.6</strong></td>
</tr>
</tbody>
</table>

For all Qwen3 models in the thinking mode, we utilize a sampling temperature of 0.6, a top-p value of 0.95, and a top-k value of 20. Additionally, for Creative Writing v3 and WritingBench, we apply a presence penalty of 1.5 to encourage the generation of more diverse content. For Qwen3 models in the non-thinking mode, we configure the sampling hyperparameters with temperature = 0.7, top-p = 0.8, top-k = 20, and presence penalty = 1.5. For both the thinking and non-thinking modes, we set the max output length to 32,768 tokens, except AIME’24 and AIME’25 where we extend this length to 38,912 tokens to provide sufficient thinking space.

#### Summary of Evaluation Results

From the evaluation results, we summarize several key conclusions of the finalized Qwen3 models as follows:

1.  Our flagship model, Qwen3-235B-A22B, demonstrates the state-of-the-art overall performance among open-source models in both the thinking and non-thinking modes, surpassing strong baselines such as DeepSeek-R1 and DeepSeek-V3. Qwen3-235B-A22B is also highly competitive to closed-source leading models, such as OpenAI-o1, Gemini2.5-Pro, and GPT-4o, showcasing its profound reasoning capabilities and comprehensive general abilities.

2.  Our flagship dense model, Qwen3-32B, outperforms our previous strongest reasoning model, QwQ-32B, in most of the benchmarks, and performs comparably to the closed-source OpenAI-o3-mini, indicating its compelling reasoning capabilities. Qwen3-32B is also remarkably performant in the non-thinking mode and surpasses our previous flagship non-reasoning dense model, Qwen2.5-72B-Instruct.

3.  Our lightweight models, including Qwen3-30B-A3B, Qwen3-14B, and other smaller dense ones, possess consistently superior performance to the open-source models with a close or larger amount of parameters, proving the success of our Strong-to-Weak Distillation approach.

The detailed results are as follows.

#### Qwen3-235B-A22B

For our flagship model Qwen3-235B-A22B, we compare it with the leading reasoning and non-reasoning models. For the thinking mode, we take OpenAI-o1 \[43\], DeepSeek-R1 \[23\], Grok-3-Beta (Think) \[65\], and Gemini2.5-Pro \[16\] as the reasoning baselines. For the non-thinking mode, we take GPT-4o-2024-11-20 \[41\], DeepSeek-V3 \[36\], Qwen2.5-72B-Instruct \[70\], and LLaMA-4-Maverick \[40\] as the non-reasoning baselines. We present the evaluation results in Table 11 and 12.

1.  From Table 11, with only 60% activated and 35% total parameters, Qwen3-235B-A22B (Thinking) outperforms DeepSeek-R1 on **17/23** the benchmarks, particularly on the reasoning-demanded tasks (e.g., mathematics, agent, and coding), demonstrating the state-of-the-art reasoning capabilities of Qwen3-235B-A22B among open-source models. Moreover, Qwen3-235B-A22B (Thinking) is also highly competitive to the closed-source OpenAI-o1, Grok-3-Beta (Think), and Gemini2.5-Pro, substantially narrowing the gap in the reasoning capabilities between open-source and close-source models.

2.  From Table 12, Qwen3-235B-A22B (Non-thinking) exceeds the other leading open-source models, including DeepSeek-V3, LLaMA-4-Maverick, and our previous flagship model Qwen2.5-72B-Instruct, and also surpasses the closed-source GPT-4o-2024-11-20 in **18/23** the benchmarks, indicating its inherent strong capabilities even when not enhanced with the deliberate thinking process.

#### Qwen3-32B

For our flagship dense model, Qwen3-32B, we take DeepSeek-R1-Distill-Llama-70B, OpenAI-o3-mini (medium), and our previous strongest reasoning model, QwQ-32B \[50\], as the baselines in the thinking mode. We also take GPT-4o-mini-2024-07-18, LLaMA-4-Scout, and our previous flagship model, Qwen2.5-72B-Instruct, as the baselines in the non-thinking mode. We present the evaluation results in Table 13 and 14.

1.  From Table 13, Qwen3-32B (Thinking) outperforms QwQ-32B on **17/23** the benchmarks, making it the new state-of-the-art reasoning model at the sweet size of 32B. Moreover, Qwen3-32B (Thinking) also competes with the closed-source OpenAI-o3-mini (medium) with better alignment and multilingual performance.

2.  From Table 14, Qwen3-32B (Non-thinking) exhibits superior performance to all the baselines on almost all the benchmarks. Particularly, Qwen3-32B (Non-thinking) performs on par with Qwen2.5-72B-Instruct on the general tasks with significant advantages on the alignment, multilingual, and reasoning-related tasks, again proving the fundamental improvements of Qwen3 over our previous Qwen2.5 series models.

<table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>DeepSeek-R1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Distill-Llama-70B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>QwQ-32B</strong></th>
<th style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>OpenAI-o3-mini</strong></td>
</tr>
<tr>
<td style="text-align: center;">(medium)</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-32B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">Dense</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">70B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">32B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">70B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">32B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">89.3</td>
<td style="text-align: center;"><u>90.0</u></td>
<td style="text-align: center;"><u>90.0</u></td>
<td style="text-align: center;"><strong>90.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">65.2</td>
<td style="text-align: center;">65.6</td>
<td style="text-align: center;"><strong>76.8</strong></td>
<td style="text-align: center;"><u>68.4</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">71.8</td>
<td style="text-align: center;"><strong>88.4</strong></td>
<td style="text-align: center;">75.1</td>
<td style="text-align: center;"><u>87.3</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;"><u>72.0</u></td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><strong>74.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;"><strong>91.5</strong></td>
<td style="text-align: center;"><u>85.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">60.6</td>
<td style="text-align: center;"><u>89.5</u></td>
<td style="text-align: center;">89.0</td>
<td style="text-align: center;"><strong>93.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">6.74</td>
<td style="text-align: center;"><u>8.70</u></td>
<td style="text-align: center;">8.38</td>
<td style="text-align: center;"><strong>8.72</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;"><strong>82.4</strong></td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;"><u>81.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">6.08</td>
<td style="text-align: center;"><u>7.86</u></td>
<td style="text-align: center;">7.52</td>
<td style="text-align: center;"><strong>7.90</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">94.5</td>
<td style="text-align: center;"><strong>98.0</strong></td>
<td style="text-align: center;"><strong>98.0</strong></td>
<td style="text-align: center;"><u>97.2</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;"><u>79.6</u></td>
<td style="text-align: center;"><strong>81.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;"><strong>74.8</strong></td>
<td style="text-align: center;"><u>72.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;"><strong>88.9</strong></td>
<td style="text-align: center;"><u>88.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">83.5</td>
<td style="text-align: center;"><strong>88.1</strong></td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;"><u>87.3</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;"><u>66.4</u></td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;"><strong>70.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;"><strong>66.3</strong></td>
<td style="text-align: center;"><u>65.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;">1633 / 91.4%</td>
<td style="text-align: center;"><u>1982 / 97.7%</u></td>
<td style="text-align: center;"><strong>2036 / 98.1%</strong></td>
<td style="text-align: center;">1977 / 97.7%</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 13: <strong>Comparison among Qwen3-32B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">57.6</td>
<td style="text-align: center;"><u>68.3</u></td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;"><strong>73.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;"><u>73.1</u></td>
<td style="text-align: center;"><strong>73.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;"><u>80.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">29.3</td>
<td style="text-align: center;">68.0</td>
<td style="text-align: center;"><u>73.9</u></td>
<td style="text-align: center;"><strong>75.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;"><u>45.9</u></td>
<td style="text-align: center;">38.6</td>
<td style="text-align: center;"><strong>47.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">60.3</td>
<td style="text-align: center;"><u>75.5</u></td>
<td style="text-align: center;">71.1</td>
<td style="text-align: center;"><strong>76.3</strong></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o-mini</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-2024-07-18</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>LLaMA-4</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Scout</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-72B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-32B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">MoE</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">17B</td>
<td style="text-align: center;">72B</td>
<td style="text-align: center;">32B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">109B</td>
<td style="text-align: center;">72B</td>
<td style="text-align: center;">32B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;"><u>86.3</u></td>
<td style="text-align: center;"><strong>86.8</strong></td>
<td style="text-align: center;">85.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;"><strong>57.2</strong></td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;"><u>54.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;"><strong>84.7</strong></td>
<td style="text-align: center;"><u>83.3</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;"><u>51.4</u></td>
<td style="text-align: center;"><strong>59.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;"><strong>84.7</strong></td>
<td style="text-align: center;"><u>84.1</u></td>
<td style="text-align: center;">83.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;">70.5</td>
<td style="text-align: center;"><u>81.2</u></td>
<td style="text-align: center;"><strong>92.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">7.81</td>
<td style="text-align: center;">7.49</td>
<td style="text-align: center;"><u>7.89</u></td>
<td style="text-align: center;"><strong>8.58</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;"><u>70.3</u></td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;"><strong>78.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">5.98</td>
<td style="text-align: center;">5.49</td>
<td style="text-align: center;"><u>7.06</u></td>
<td style="text-align: center;"><strong>7.54</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">82.6</td>
<td style="text-align: center;"><u>83.6</u></td>
<td style="text-align: center;"><strong>88.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">8.1</td>
<td style="text-align: center;"><u>28.6</u></td>
<td style="text-align: center;">18.9</td>
<td style="text-align: center;"><strong>31.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">8.8</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;"><u>15.0</u></td>
<td style="text-align: center;"><strong>20.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">20.1</td>
<td style="text-align: center;">24.2</td>
<td style="text-align: center;"><u>26.6</u></td>
<td style="text-align: center;"><strong>29.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">56.8</td>
<td style="text-align: center;"><u>66.1</u></td>
<td style="text-align: center;"><strong>78.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;"><strong>64.0</strong></td>
<td style="text-align: center;">45.4</td>
<td style="text-align: center;"><u>63.4</u></td>
<td style="text-align: center;">63.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">27.9</td>
<td style="text-align: center;">29.8</td>
<td style="text-align: center;"><u>30.7</u></td>
<td style="text-align: center;"><strong>31.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;"><u>1113 / 52.6%</u></td>
<td style="text-align: center;">981 / 43.7%</td>
<td style="text-align: center;">859 / 35.0%</td>
<td style="text-align: center;"><strong>1353 / 71.0%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-32B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;"><u>65.3</u></td>
<td style="text-align: center;"><strong>70.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">66.0</td>
<td style="text-align: center;"><strong>74.1</strong></td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;"><u>70.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">72.1</td>
<td style="text-align: center;"><strong>77.5</strong></td>
<td style="text-align: center;"><u>76.9</u></td>
<td style="text-align: center;">76.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">6.0</td>
<td style="text-align: center;"><u>19.1</u></td>
<td style="text-align: center;">12.7</td>
<td style="text-align: center;"><strong>24.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">12.0</td>
<td style="text-align: center;"><u>20.9</u></td>
<td style="text-align: center;">16.9</td>
<td style="text-align: center;"><strong>22.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">42.6</td>
<td style="text-align: center;">53.9</td>
<td style="text-align: center;"><u>59.3</u></td>
<td style="text-align: center;"><strong>62.9</strong></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>DeepSeek-R1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Distill-Qwen-32B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>QwQ-32B</strong></th>
<th style="text-align: center;"><strong>Qwen3-14B</strong></th>
<th style="text-align: center;"><strong>Qwen3-30B-A3B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">MoE</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">3B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">30B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">88.2</td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;">88.6</td>
<td style="text-align: center;"><u>89.5</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;"><u>65.6</u></td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;"><strong>65.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">82.2</td>
<td style="text-align: center;"><strong>88.4</strong></td>
<td style="text-align: center;">86.2</td>
<td style="text-align: center;"><u>86.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">45.6</td>
<td style="text-align: center;"><u>72.0</u></td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;"><strong>74.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;"><u>85.4</u></td>
<td style="text-align: center;"><strong>86.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">89.5</td>
<td style="text-align: center;"><strong>91.7</strong></td>
<td style="text-align: center;"><u>91.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">7.25</td>
<td style="text-align: center;"><strong>8.70</strong></td>
<td style="text-align: center;"><u>8.56</u></td>
<td style="text-align: center;"><strong>8.70</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;"><strong>82.4</strong></td>
<td style="text-align: center;"><u>80.3</u></td>
<td style="text-align: center;">79.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">6.13</td>
<td style="text-align: center;"><strong>7.86</strong></td>
<td style="text-align: center;"><u>7.80</u></td>
<td style="text-align: center;">7.70</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">94.3</td>
<td style="text-align: center;"><strong>98.0</strong></td>
<td style="text-align: center;"><u>96.8</u></td>
<td style="text-align: center;"><strong>98.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">72.6</td>
<td style="text-align: center;"><u>79.5</u></td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;"><strong>80.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;"><u>70.4</u></td>
<td style="text-align: center;"><strong>70.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;"><u>88.5</u></td>
<td style="text-align: center;"><strong>89.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">88.1</td>
<td style="text-align: center;"><strong>89.2</strong></td>
<td style="text-align: center;"><u>88.7</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">53.5</td>
<td style="text-align: center;">66.4</td>
<td style="text-align: center;"><strong>70.4</strong></td>
<td style="text-align: center;"><u>69.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;"><u>62.7</u></td>
<td style="text-align: center;"><strong>63.5</strong></td>
<td style="text-align: center;">62.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;">1691 / 93.4%</td>
<td style="text-align: center;"><strong>1982 / 97.7%</strong></td>
<td style="text-align: center;">1766 / 95.3%</td>
<td style="text-align: center;"><u>1974 / 97.7%</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">31.3</td>
<td style="text-align: center;">68.3</td>
<td style="text-align: center;"><strong>74.8</strong></td>
<td style="text-align: center;"><u>72.2</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">68.0</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;"><u>71.7</u></td>
<td style="text-align: center;"><strong>71.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;"><u>78.6</u></td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">78.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">44.6</td>
<td style="text-align: center;">68.0</td>
<td style="text-align: center;"><u>73.3</u></td>
<td style="text-align: center;"><strong>73.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;"><u>45.9</u></td>
<td style="text-align: center;">45.8</td>
<td style="text-align: center;"><strong>46.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;"><strong>75.5</strong></td>
<td style="text-align: center;"><u>71.1</u></td>
<td style="text-align: center;">70.1</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>Phi-4</strong></th>
<th style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemma-3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-27B-IT</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-32B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-14B</strong></th>
<th style="text-align: center;"><strong>Qwen3-30B-A3B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">MoE</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">27B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">3B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">27B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">30B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;"><strong>85.3</strong></td>
<td style="text-align: center;">82.6</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;">82.0</td>
<td style="text-align: center;"><u>84.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;"><strong>56.1</strong></td>
<td style="text-align: center;">42.4</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;"><u>54.8</u></td>
<td style="text-align: center;"><u>54.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">66.9</td>
<td style="text-align: center;">66.6</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;"><u>81.0</u></td>
<td style="text-align: center;"><strong>82.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">49.2</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;"><strong>59.6</strong></td>
<td style="text-align: center;"><u>59.4</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;"><strong>84.8</strong></td>
<td style="text-align: center;"><u>83.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;"><u>86.8</u></td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;"><strong>88.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">7.61</td>
<td style="text-align: center;">7.80</td>
<td style="text-align: center;">7.71</td>
<td style="text-align: center;"><u>8.52</u></td>
<td style="text-align: center;"><strong>8.55</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;"><strong>82.0</strong></td>
<td style="text-align: center;">54.6</td>
<td style="text-align: center;"><u>73.1</u></td>
<td style="text-align: center;">68.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">5.73</td>
<td style="text-align: center;"><u>7.22</u></td>
<td style="text-align: center;">5.90</td>
<td style="text-align: center;"><strong>7.24</strong></td>
<td style="text-align: center;"><u>7.22</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;">84.6</td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;"><u>89.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">22.9</td>
<td style="text-align: center;"><u>32.6</u></td>
<td style="text-align: center;">18.8</td>
<td style="text-align: center;">31.7</td>
<td style="text-align: center;"><strong>32.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">17.3</td>
<td style="text-align: center;"><strong>24.0</strong></td>
<td style="text-align: center;">12.8</td>
<td style="text-align: center;"><u>23.3</u></td>
<td style="text-align: center;">21.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">32.3</td>
<td style="text-align: center;">24.6</td>
<td style="text-align: center;">26.1</td>
<td style="text-align: center;"><u>33.0</u></td>
<td style="text-align: center;"><strong>33.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;"><strong>82.0</strong></td>
<td style="text-align: center;"><u>81.5</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">47.0</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;"><strong>62.8</strong></td>
<td style="text-align: center;"><u>61.5</u></td>
<td style="text-align: center;">58.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;">26.9</td>
<td style="text-align: center;">26.4</td>
<td style="text-align: center;"><u>29.0</u></td>
<td style="text-align: center;"><strong>29.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;"><strong>1280 / 65.3%</strong></td>
<td style="text-align: center;">1063 / 49.3%</td>
<td style="text-align: center;">903 / 38.2%</td>
<td style="text-align: center;">1200 / 58.6%</td>
<td style="text-align: center;"><u>1267 / 64.1%</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-30B-A3B / Qwen3-14B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">69.8</td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;"><strong>72.9</strong></td>
<td style="text-align: center;"><u>70.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;"><strong>71.4</strong></td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;"><u>67.8</u></td>
<td style="text-align: center;"><u>67.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;"><u>74.7</u></td>
<td style="text-align: center;"><strong>76.1</strong></td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;">72.6</td>
<td style="text-align: center;">73.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">13.1</td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">15.3</td>
<td style="text-align: center;"><u>23.2</u></td>
<td style="text-align: center;"><strong>24.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">17.4</td>
<td style="text-align: center;">20.3</td>
<td style="text-align: center;">18.3</td>
<td style="text-align: center;"><u>22.0</u></td>
<td style="text-align: center;"><strong>23.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;"><u>58.5</u></td>
<td style="text-align: center;">58.0</td>
<td style="text-align: center;"><strong>58.9</strong></td>
<td style="text-align: center;">53.3</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>DeepSeek-R1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Distill-Qwen-14B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>DeepSeek-R1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Distill-Qwen-32B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-4B</strong></th>
<th style="text-align: center;"><strong>Qwen3-8B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">4B</td>
<td style="text-align: center;">8B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">32B</td>
<td style="text-align: center;">4B</td>
<td style="text-align: center;">8B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">84.1</td>
<td style="text-align: center;"><strong>88.2</strong></td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;"><u>87.5</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;"><strong>62.1</strong></td>
<td style="text-align: center;">55.9</td>
<td style="text-align: center;"><u>62.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">78.1</td>
<td style="text-align: center;"><u>82.2</u></td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;"><strong>83.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;">45.6</td>
<td style="text-align: center;"><u>63.6</u></td>
<td style="text-align: center;"><strong>67.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">72.6</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;"><u>81.9</u></td>
<td style="text-align: center;"><strong>85.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;"><u>76.6</u></td>
<td style="text-align: center;"><strong>85.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">7.43</td>
<td style="text-align: center;">7.25</td>
<td style="text-align: center;"><u>8.30</u></td>
<td style="text-align: center;"><strong>8.46</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">54.2</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;"><u>61.1</u></td>
<td style="text-align: center;"><strong>75.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">6.03</td>
<td style="text-align: center;">6.13</td>
<td style="text-align: center;"><u>7.35</u></td>
<td style="text-align: center;"><strong>7.59</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">93.9</td>
<td style="text-align: center;">94.3</td>
<td style="text-align: center;"><u>97.0</u></td>
<td style="text-align: center;"><strong>97.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">72.6</td>
<td style="text-align: center;"><u>73.8</u></td>
<td style="text-align: center;"><strong>76.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">44.5</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;"><u>65.6</u></td>
<td style="text-align: center;"><strong>67.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;"><u>81.0</u></td>
<td style="text-align: center;"><strong>84.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">78.6</td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;"><u>87.9</u></td>
<td style="text-align: center;"><strong>89.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">53.5</td>
<td style="text-align: center;"><u>65.9</u></td>
<td style="text-align: center;"><strong>68.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;"><u>54.5</u></td>
<td style="text-align: center;">54.2</td>
<td style="text-align: center;"><strong>57.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;">1574 / 89.1%</td>
<td style="text-align: center;"><u>1691 / 93.4%</u></td>
<td style="text-align: center;">1671 / 92.8%</td>
<td style="text-align: center;"><strong>1785 / 95.6%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-8B / Qwen3-4B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">29.8</td>
<td style="text-align: center;">31.3</td>
<td style="text-align: center;"><u>66.3</u></td>
<td style="text-align: center;"><strong>71.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;"><strong>68.0</strong></td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;"><u>67.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;"><strong>78.6</strong></td>
<td style="text-align: center;">69.8</td>
<td style="text-align: center;"><u>74.4</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">44.6</td>
<td style="text-align: center;"><u>60.7</u></td>
<td style="text-align: center;"><strong>65.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">28.6</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;"><u>40.0</u></td>
<td style="text-align: center;"><strong>42.7</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;"><u>65.9</u></td>
<td style="text-align: center;"><strong>69.0</strong></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>LLaMA-3.1-8B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemma-3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-12B-IT</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-7B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-14B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-4B</strong></th>
<th style="text-align: center;"><strong>Qwen3-8B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">12B</td>
<td style="text-align: center;">7B</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">4B</td>
<td style="text-align: center;">8B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">12B</td>
<td style="text-align: center;">7B</td>
<td style="text-align: center;">14B</td>
<td style="text-align: center;">4B</td>
<td style="text-align: center;">8B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">61.7</td>
<td style="text-align: center;">77.8</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;"><u>79.5</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;">40.9</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;"><strong>45.5</strong></td>
<td style="text-align: center;"><u>41.7</u></td>
<td style="text-align: center;">39.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;">61.1</td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;"><strong>78.0</strong></td>
<td style="text-align: center;">72.2</td>
<td style="text-align: center;"><u>77.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">26.0</td>
<td style="text-align: center;">43.7</td>
<td style="text-align: center;">34.9</td>
<td style="text-align: center;">42.2</td>
<td style="text-align: center;"><u>48.4</u></td>
<td style="text-align: center;"><strong>53.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">80.2</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;"><u>81.2</u></td>
<td style="text-align: center;"><strong>83.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;"><strong>82.6</strong></td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;">68.3</td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;"><u>79.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">6.01</td>
<td style="text-align: center;">7.77</td>
<td style="text-align: center;">7.27</td>
<td style="text-align: center;">7.67</td>
<td style="text-align: center;"><u>8.10</u></td>
<td style="text-align: center;"><strong>8.38</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">52.8</td>
<td style="text-align: center;"><strong>79.9</strong></td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;"><u>64.5</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">4.57</td>
<td style="text-align: center;"><u>7.05</u></td>
<td style="text-align: center;">5.82</td>
<td style="text-align: center;">5.93</td>
<td style="text-align: center;">6.85</td>
<td style="text-align: center;"><strong>7.15</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;"><u>85.6</u></td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;">83.4</td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;"><strong>87.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">6.3</td>
<td style="text-align: center;">22.4</td>
<td style="text-align: center;">9.1</td>
<td style="text-align: center;">15.2</td>
<td style="text-align: center;"><u>25.0</u></td>
<td style="text-align: center;"><strong>29.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">2.7</td>
<td style="text-align: center;">18.8</td>
<td style="text-align: center;">12.1</td>
<td style="text-align: center;">13.6</td>
<td style="text-align: center;"><u>19.1</u></td>
<td style="text-align: center;"><strong>20.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">12.8</td>
<td style="text-align: center;">17.8</td>
<td style="text-align: center;">12.0</td>
<td style="text-align: center;">19.7</td>
<td style="text-align: center;"><strong>35.2</strong></td>
<td style="text-align: center;"><u>26.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">30.9</td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">57.4</td>
<td style="text-align: center;"><u>76.3</u></td>
<td style="text-align: center;"><strong>76.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;">55.8</td>
<td style="text-align: center;"><u>58.7</u></td>
<td style="text-align: center;">57.6</td>
<td style="text-align: center;"><strong>60.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;"><strong>25.7</strong></td>
<td style="text-align: center;">14.4</td>
<td style="text-align: center;">21.9</td>
<td style="text-align: center;">21.3</td>
<td style="text-align: center;"><u>22.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CodeForces</td>
<td style="text-align: center;">473 / 14.9%</td>
<td style="text-align: center;">462 / 14.7%</td>
<td style="text-align: center;">191 / 0.0%</td>
<td style="text-align: center;"><u>904 / 38.3%</u></td>
<td style="text-align: center;">842 / 33.7%</td>
<td style="text-align: center;"><strong>1110 / 52.4%</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-8B / Qwen3-4B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">52.1</td>
<td style="text-align: center;"><u>65.6</u></td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;"><strong>69.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;"><strong>65.3</strong></td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;"><u>63.5</u></td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">62.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">44.4</td>
<td style="text-align: center;"><u>70.0</u></td>
<td style="text-align: center;">61.4</td>
<td style="text-align: center;"><strong>70.3</strong></td>
<td style="text-align: center;">61.7</td>
<td style="text-align: center;">66.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">0.4</td>
<td style="text-align: center;"><strong>16.7</strong></td>
<td style="text-align: center;">5.5</td>
<td style="text-align: center;">8.5</td>
<td style="text-align: center;">13.9</td>
<td style="text-align: center;"><u>16.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">5.8</td>
<td style="text-align: center;"><u>17.6</u></td>
<td style="text-align: center;">11.9</td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;"><strong>18.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">41.9</td>
<td style="text-align: center;"><strong>54.5</strong></td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;">49.9</td>
<td style="text-align: center;"><u>51.4</u></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>DeepSeek-R1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Distill-Qwen-1.5B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>DeepSeek-R1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Distill-Llama-8B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-0.6B</strong></th>
<th style="text-align: center;"><strong>Qwen3-1.7B</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">1.7B</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">8B</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">1.7B</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">45.4</td>
<td style="text-align: center;"><u>66.4</u></td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;"><strong>73.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;"><strong>49.0</strong></td>
<td style="text-align: center;">27.9</td>
<td style="text-align: center;"><u>40.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">27.1</td>
<td style="text-align: center;"><u>50.4</u></td>
<td style="text-align: center;"><u>50.4</u></td>
<td style="text-align: center;"><strong>68.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">24.9</td>
<td style="text-align: center;"><u>40.6</u></td>
<td style="text-align: center;">30.3</td>
<td style="text-align: center;"><strong>51.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">39.9</td>
<td style="text-align: center;">59.0</td>
<td style="text-align: center;"><u>59.2</u></td>
<td style="text-align: center;"><strong>72.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">4.5</td>
<td style="text-align: center;"><u>17.6</u></td>
<td style="text-align: center;">8.5</td>
<td style="text-align: center;"><strong>43.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">5.00</td>
<td style="text-align: center;"><u>6.24</u></td>
<td style="text-align: center;">6.10</td>
<td style="text-align: center;"><strong>7.60</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;"><strong>51.1</strong></td>
<td style="text-align: center;">30.6</td>
<td style="text-align: center;"><u>48.0</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">4.03</td>
<td style="text-align: center;">5.42</td>
<td style="text-align: center;"><u>5.61</u></td>
<td style="text-align: center;"><strong>7.02</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;"><u>89.1</u></td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;"><strong>93.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">28.9</td>
<td style="text-align: center;"><strong>50.4</strong></td>
<td style="text-align: center;">10.7</td>
<td style="text-align: center;"><u>48.3</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;"><u>27.8</u></td>
<td style="text-align: center;">15.1</td>
<td style="text-align: center;"><strong>36.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">4.9</td>
<td style="text-align: center;"><u>37.1</u></td>
<td style="text-align: center;">30.3</td>
<td style="text-align: center;"><strong>63.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">19.1</td>
<td style="text-align: center;"><u>63.4</u></td>
<td style="text-align: center;">61.6</td>
<td style="text-align: center;"><strong>83.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">14.0</td>
<td style="text-align: center;">21.5</td>
<td style="text-align: center;"><u>46.4</u></td>
<td style="text-align: center;"><strong>56.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">13.2</td>
<td style="text-align: center;"><strong>42.5</strong></td>
<td style="text-align: center;">12.3</td>
<td style="text-align: center;"><u>33.2</u></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">27.0</td>
<td style="text-align: center;"><u>36.1</u></td>
<td style="text-align: center;"><strong>51.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">21.9</td>
<td style="text-align: center;">34.5</td>
<td style="text-align: center;"><u>35.9</u></td>
<td style="text-align: center;"><strong>51.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">27.3</td>
<td style="text-align: center;">40.1</td>
<td style="text-align: center;"><u>43.1</u></td>
<td style="text-align: center;"><strong>59.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">12.4</td>
<td style="text-align: center;"><u>13.2</u></td>
<td style="text-align: center;">7.8</td>
<td style="text-align: center;"><strong>36.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;"><u>14.5</u></td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">11.4</td>
<td style="text-align: center;"><strong>25.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">29.0</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;"><u>40.9</u></td>
<td style="text-align: center;"><strong>56.0</strong></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemma-3</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-1B-IT</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Phi-4-mini</strong></th>
<th style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-1.5B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Qwen3-0.6B</strong></th>
<th style="text-align: center;"><strong>Qwen3-1.7B</strong></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Architecture</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;">Dense</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Activated Params</td>
<td style="text-align: center;">1.0B</td>
<td style="text-align: center;">3.8B</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">3.1B</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">1.7B</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"># Total Params</td>
<td style="text-align: center;">1.0B</td>
<td style="text-align: center;">3.8B</td>
<td style="text-align: center;">1.5B</td>
<td style="text-align: center;">3.1B</td>
<td style="text-align: center;">0.6B</td>
<td style="text-align: center;">1.7B</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;"><strong>67.9</strong></td>
<td style="text-align: center;">50.7</td>
<td style="text-align: center;"><u>64.4</u></td>
<td style="text-align: center;">44.6</td>
<td style="text-align: center;"><u>64.4</u></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">19.2</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;"><u>29.8</u></td>
<td style="text-align: center;"><strong>30.3</strong></td>
<td style="text-align: center;">22.9</td>
<td style="text-align: center;">28.6</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">C-Eval</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;"><strong>68.2</strong></td>
<td style="text-align: center;">42.6</td>
<td style="text-align: center;"><u>61.0</u></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench</td>
<td style="text-align: center;">14.4</td>
<td style="text-align: center;"><u>25.3</u></td>
<td style="text-align: center;">18.0</td>
<td style="text-align: center;">23.8</td>
<td style="text-align: center;">21.8</td>
<td style="text-align: center;"><strong>35.6</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Alignment</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;"><strong>68.6</strong></td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">58.2</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;"><u>68.2</u></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">17.8</td>
<td style="text-align: center;"><u>32.8</u></td>
<td style="text-align: center;">9.0</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">6.5</td>
<td style="text-align: center;"><strong>36.9</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AlignBench v1.1</td>
<td style="text-align: center;">5.3</td>
<td style="text-align: center;">6.00</td>
<td style="text-align: center;">5.60</td>
<td style="text-align: center;"><u>6.49</u></td>
<td style="text-align: center;">5.60</td>
<td style="text-align: center;"><strong>7.20</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;"><strong>52.8</strong></td>
<td style="text-align: center;">10.3</td>
<td style="text-align: center;">31.5</td>
<td style="text-align: center;">42.8</td>
<td style="text-align: center;">28.4</td>
<td style="text-align: center;"><u>43.6</u></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">5.18</td>
<td style="text-align: center;">4.05</td>
<td style="text-align: center;">4.67</td>
<td style="text-align: center;"><u>5.55</u></td>
<td style="text-align: center;">5.13</td>
<td style="text-align: center;"><strong>6.54</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; Text</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MATH-500</td>
<td style="text-align: center;">46.4</td>
<td style="text-align: center;"><u>67.6</u></td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;">55.2</td>
<td style="text-align: center;"><strong>73.0</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">0.9</td>
<td style="text-align: center;"><u>8.1</u></td>
<td style="text-align: center;">0.9</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">3.4</td>
<td style="text-align: center;"><strong>13.4</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AIME’25</td>
<td style="text-align: center;">0.8</td>
<td style="text-align: center;"><u>5.3</u></td>
<td style="text-align: center;">0.4</td>
<td style="text-align: center;">4.2</td>
<td style="text-align: center;">2.6</td>
<td style="text-align: center;"><strong>9.8</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">1.9</td>
<td style="text-align: center;">2.7</td>
<td style="text-align: center;">3.4</td>
<td style="text-align: center;"><u>4.8</u></td>
<td style="text-align: center;">4.2</td>
<td style="text-align: center;"><strong>12.8</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">AutoLogi</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">28.8</td>
<td style="text-align: center;">22.5</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;"><u>37.4</u></td>
<td style="text-align: center;"><strong>59.8</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">16.3</td>
<td style="text-align: center;">31.3</td>
<td style="text-align: center;">47.8</td>
<td style="text-align: center;"><u>50.4</u></td>
<td style="text-align: center;">44.1</td>
<td style="text-align: center;"><strong>52.2</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">1.8</td>
<td style="text-align: center;"><u>10.4</u></td>
<td style="text-align: center;">5.3</td>
<td style="text-align: center;">9.2</td>
<td style="text-align: center;">3.6</td>
<td style="text-align: center;"><strong>11.6</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 20: <strong>Comparison among Qwen3-1.7B / Qwen3-0.6B (Non-thinking) and other non-reasoning baselines. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;"><u>40.5</u></td>
<td style="text-align: center;">20.2</td>
<td style="text-align: center;">32.3</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;"><strong>44.7</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;">32.7</td>
<td style="text-align: center;"><strong>43.8</strong></td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;"><strong>43.8</strong></td>
<td style="text-align: center;">34.4</td>
<td style="text-align: center;"><u>42.6</u></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMMLU</td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;"><u>51.4</u></td>
<td style="text-align: center;">40.4</td>
<td style="text-align: center;"><strong>51.8</strong></td>
<td style="text-align: center;">37.1</td>
<td style="text-align: center;">48.3</td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MT-AIME2024</td>
<td style="text-align: center;">0.2</td>
<td style="text-align: center;">0.9</td>
<td style="text-align: center;">0.7</td>
<td style="text-align: center;"><u>1.6</u></td>
<td style="text-align: center;">1.5</td>
<td style="text-align: center;"><strong>4.9</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMath</td>
<td style="text-align: center;">3.5</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">5.0</td>
<td style="text-align: center;"><u>7.3</u></td>
<td style="text-align: center;">4.6</td>
<td style="text-align: center;"><strong>10.3</strong></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MLogiQA</td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;"><u>40.9</u></td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;">37.3</td>
<td style="text-align: center;"><strong>41.1</strong></td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

#### Qwen3-30B-A3B & Qwen3-14B

For Qwen3-30B-A3B and Qwen3-14B, we compare them with DeepSeek-R1-Distill-Qwen-32B and QwQ-32B in the thinking mode, and Phi-4 \[1\], Gemma-3-27B-IT \[59\], and Qwen2.5-32B-Instruct in the non-thinking mode, respectively. We present the evaluation results in Table 15 and 16.

1.  From Table 15, Qwen3-30B-A3B and Qwen3-14B (Thinking) are both highly competitive to QwQ-32B, especially on the reasoning-related benchmarks. It is noteworthy that Qwen3-30B-A3B achieves comparable performance to QwQ-32B with a smaller model size and less than **1/10** activated parameters, demonstrating the effectiveness of our Strong-to-Weak Distillation approach in endowing lightweight models with profound reasoning capabilities.

2.  From Table 16, Qwen3-30B-A3B and Qwen3-14B (Non-thinking) surpass the non-reasoning baselines in most of the benchmarks. They exceed our previous Qwen2.5-32B-Instruct model with significantly fewer activated and total parameters, allowing for more efficient and cost-effective performance.

#### Qwen3-8B / 4B / 1.7B / 0.6B

For Qwen3-8B and Qwen3-4B, we compare them with DeepSeek-R1-Distill-Qwen-14B and DeepSeek-R1-Distill-Qwen-32B in the thinking mode, and LLaMA-3.1-8B-Instruct \[19\], Gemma-3-12B-IT \[59\], Qwen2.5-7B-Instruct, and Qwen2.5-14B-Instruct in the non-thinking mode, respectively. For Qwen3-1.7B and Qwen3-0.6B, we compare them with DeepSeek-R1-Distill-Qwen-1.5B and DeepSeek-R1-Distill-Llama-8B in the thinking mode, and Gemma-3-1B-IT, Phi-4-mini, Qwen2.5-1.5B-Instruct, and Qwen2.5-3B-Instruct in the non-thinking mode, respectively. We present the evaluation results of Qwen3-8B and Qwen3-4B in Table 17 and 18 and those of Qwen3-1.7B and Qwen3-0.6B in Table 19 and 20, respectively. Overall, these edge-side models exhibit impressive performance and outperform baselines even with more parameters, including our previous Qwen2.5 models, in either the thinking or the non-thinking mode. These results, once again, demonstrate the efficacy of our Strong-to-Weak Distillation approach, making it possible for us to build the lightweight Qwen3 models with remarkably reduced costs and efforts.

## 4.7 Discussion

#### The Effectiveness of Thinking Budget

To verify that Qwen3 can enhance its intelligence level by leveraging an increased thinking budget, we adjust the allocated thinking budget on four benchmarks across Mathematics, Coding, and STEM domains. The resulting scaling curves are presented in Figure 2, Qwen3 demonstrates scalable and smooth performance improvements correlated to the allocated thinking budget. Moreover, we observe that if we further extend the output length beyond 32K, the model’s performance is expected to improve further in the future. We leave this exploration as future work.

![](images/460dfb3727bfb94275d8488cabe88360132def63fe010bbbe3d1cd25e17f6c69.webp)

Figure 2: Performance of Qwen3-235B-A22B with respect to the thinking budget.

#### The Effectiveness and Efficiency of On-Policy Distillation

We evaluate the effectiveness and efficiency of on-policy distillation by comparing the performance and computational cost—measured in GPU hours—after undergoing distillation versus direct reinforcement learning, both starting from the same off-policy distilled 8B checkpoint. For simplicity, we focus solely on math and code-related queries in this comparison. The results, summarized in Table 21, show that distillation achieves significantly better performance than reinforcement learning while requiring approximately only $1/10$ of the GPU hours. Furthermore, distillation from teacher logits enables the student model to expand its exploration space and enhance its reasoning potential, as evidenced by the improved pass@64 scores on the AIME’24 and AIME’25 benchmarks after distillation, compared to the initial checkpoint. In contrast, reinforcement learning does not lead to any improvement in pass@64 scores. These observations highlight the advantages of leveraging a stronger teacher model in guiding student model learning.

<table>
<caption>Table 21: Comparison of reinforcement learning and on-policy distillation on Qwen3-8B. Numbers in parentheses indicate pass@64 scores.</caption>
<thead>
<tr>
<th style="text-align: left;">Method</th>
<th style="text-align: center;">AIME’24</th>
<th style="text-align: center;">AIME’25</th>
<th style="text-align: center;">MATH500</th>
<th style="text-align: center;"><table>
<caption>Table 21: Comparison of reinforcement learning and on-policy distillation on Qwen3-8B. Numbers in parentheses indicate pass@64 scores.</caption>
<tbody>
<tr>
<td style="text-align: center;">LiveCodeBench</td>
</tr>
<tr>
<td style="text-align: center;">v5</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 21: Comparison of reinforcement learning and on-policy distillation on Qwen3-8B. Numbers in parentheses indicate pass@64 scores.</caption>
<tbody>
<tr>
<td style="text-align: center;">MMLU</td>
</tr>
<tr>
<td style="text-align: center;">-Redux</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 21: Comparison of reinforcement learning and on-policy distillation on Qwen3-8B. Numbers in parentheses indicate pass@64 scores.</caption>
<tbody>
<tr>
<td style="text-align: center;">GPQA</td>
</tr>
<tr>
<td style="text-align: center;">-Diamond</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 21: Comparison of reinforcement learning and on-policy distillation on Qwen3-8B. Numbers in parentheses indicate pass@64 scores.</caption>
<tbody>
<tr>
<td style="text-align: center;">GPU</td>
</tr>
<tr>
<td style="text-align: center;">Hours</td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Off-policy Distillation</td>
<td style="text-align: center;">55.0 (90.0)</td>
<td style="text-align: center;">42.8 (83.3)</td>
<td style="text-align: center;">92.4</td>
<td style="text-align: center;">42.0</td>
<td style="text-align: center;">86.4</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">+ Reinforcement Learning</td>
<td style="text-align: center;">67.6 (90.0)</td>
<td style="text-align: center;">55.5 (83.3)</td>
<td style="text-align: center;">94.8</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">86.9</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">17,920</td>
</tr>
<tr>
<td style="text-align: left;">+ On-policy Distillation</td>
<td style="text-align: center;"><strong>74.4</strong> (<strong>93.3</strong>)</td>
<td style="text-align: center;"><strong>65.5</strong> (<strong>86.7</strong>)</td>
<td style="text-align: center;"><strong>97.0</strong></td>
<td style="text-align: center;"><strong>60.3</strong></td>
<td style="text-align: center;"><strong>88.3</strong></td>
<td style="text-align: center;"><strong>63.3</strong></td>
<td style="text-align: center;">1,800</td>
</tr>
</tbody>
</table>

#### The Effects of Thinking Mode Fusion and General RL

To evaluate the effectiveness of Thinking Mode Fusion and General Reinforcement Learning (RL) during the post-training, we conduct evaluations on various stages of the Qwen-32B model. In addition to the datasets mentioned earlier, we introduce several in-house benchmarks to monitor other capabilities. These benchmarks include:

- **CounterFactQA**: Contains counterfactual questions where the model needs to identify that the questions are not factual and avoid generating hallucinatory answers.

- **LengthCtrl**: Includes creative writing tasks with length requirements; the final score is based on the difference between the generated content length and the target length.

- **ThinkFollow**: Involves multi-turn dialogues with randomly inserted `/think` and `/no_think` flags to test whether the model can correctly switch thinking modes based on user queries.

- **ToolUse**: Evaluates the stability of the model in single-turn, multi-turn, and multi-step tool calling processes. The score includes accuracy in intent recognition, format accuracy, and parameter accuracy during the tool calling process.

<table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;">Stage 2</td>
</tr>
<tr>
<td style="text-align: center;">Reasoning RL</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;">Stage 3</td>
</tr>
<tr>
<td style="text-align: center;">Thinking Mode Fusion</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;">Stage 4</td>
</tr>
<tr>
<td style="text-align: center;">General RL</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><span>3-3</span>(lr)<span>4-5</span>(l)<span>6-7</span></td>
<td style="text-align: left;">Benchmark</td>
<td style="text-align: center;">Thinking</td>
<td style="text-align: center;">Thinking</td>
<td style="text-align: center;">Non-Thinking</td>
<td style="text-align: center;">Thinking</td>
<td style="text-align: center;">Non-Thinking</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: center;">68.6</td>
<td style="text-align: center;">70.9<span><span style="color: ForestGreen">+2.3</span></span></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">74.9<span><span style="color: ForestGreen">+4.0</span></span></td>
<td style="text-align: center;">59.8<span><span style="color: ForestGreen">+2.8</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard</td>
<td style="text-align: center;">86.8</td>
<td style="text-align: center;">89.4<span><span style="color: ForestGreen">+2.6</span></span></td>
<td style="text-align: center;">88.5</td>
<td style="text-align: center;">93.8<span><span style="color: ForestGreen">+4.4</span></span></td>
<td style="text-align: center;">92.8<span><span style="color: ForestGreen">+4.3</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CounterFactQA*</td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">61.3<span><span style="color: ForestGreen">+10.9</span></span></td>
<td style="text-align: center;">64.3</td>
<td style="text-align: center;">68.1<span><span style="color: ForestGreen">+6.8</span></span></td>
<td style="text-align: center;">66.4<span><span style="color: ForestGreen">+2.1</span></span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Instruction</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>&amp; Format</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Following</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval <span>strict prompt</span></td>
<td style="text-align: center;">73.0</td>
<td style="text-align: center;">78.4<span><span style="color: ForestGreen">+5.4</span></span></td>
<td style="text-align: center;">78.4</td>
<td style="text-align: center;">85.0<span><span style="color: ForestGreen">+6.6</span></span></td>
<td style="text-align: center;">83.2<span><span style="color: ForestGreen">+4.8</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Multi-IF</td>
<td style="text-align: center;">61.4</td>
<td style="text-align: center;">64.6<span><span style="color: ForestGreen">+3.2</span></span></td>
<td style="text-align: center;">65.2</td>
<td style="text-align: center;">73.0<span><span style="color: ForestGreen">+8.4</span></span></td>
<td style="text-align: center;">70.7<span><span style="color: ForestGreen">+5.5</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LengthCtrl*</td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;">70.6<span><span style="color: ForestGreen">+8.0</span></span></td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">73.5<span><span style="color: ForestGreen">+2.9</span></span></td>
<td style="text-align: center;">87.3<span><span style="color: ForestGreen">+2.4</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ThinkFollow*</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">88.7</td>
<td style="text-align: center;">98.9<span><span style="color: ForestGreen">+10.2</span></span></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Agent</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">BFCL v3</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">68.4<span><span style="color: OrangeRed">-0.6</span></span></td>
<td style="text-align: center;">61.5</td>
<td style="text-align: center;">70.3<span><span style="color: ForestGreen">+1.9</span></span></td>
<td style="text-align: center;">63.0<span><span style="color: ForestGreen">+1.5</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ToolUse*</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">70.4<span><span style="color: ForestGreen">+7.1</span></span></td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;">85.5<span><span style="color: ForestGreen">+15.1</span></span></td>
<td style="text-align: center;">86.5<span><span style="color: ForestGreen">+13.3</span></span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Knowledge &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>STEM</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;">91.0<span><span style="color: OrangeRed">-0.4</span></span></td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">90.9<span><span style="color: OrangeRed">-0.1</span></span></td>
<td style="text-align: center;">85.7<span><span style="color: OrangeRed">-1.0</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA-Diamond</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">69.0<span><span style="color: ForestGreen">+0.2</span></span></td>
<td style="text-align: center;">50.4</td>
<td style="text-align: center;">68.4<span><span style="color: OrangeRed">-0.6</span></span></td>
<td style="text-align: center;">54.6<span><span style="color: ForestGreen">+4.3</span></span></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 22: Performance of Qwen3-32B after Reasoning RL (Stage 2), Thinking Mode Fusion (Stage 3), and General RL (Stage 4). Benchmarks with * are in-house datasets.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp;</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">AIME’24</td>
<td style="text-align: center;">83.8</td>
<td style="text-align: center;">81.9<span><span style="color: OrangeRed">-1.9</span></span></td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;">81.4<span><span style="color: OrangeRed">-0.5</span></span></td>
<td style="text-align: center;">31.0<span><span style="color: ForestGreen">+2.5</span></span></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveCodeBench v5</td>
<td style="text-align: center;">68.4</td>
<td style="text-align: center;">67.2<span><span style="color: OrangeRed">-1.2</span></span></td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;">65.7<span><span style="color: OrangeRed">-1.5</span></span></td>
<td style="text-align: center;">31.3<span><span style="color: ForestGreen">+0.2</span></span></td>
</tr>
</tbody>
</table>

The results are shown in Table 22, where we can draw the following conclusions:

1.  Stage 3 integrates the non-thinking mode into the model, which already possesses thinking capabilities after the first two stages of training. The ThinkFollow benchmark score of 88.7 indicates that the model has developed an initial ability to switch between modes, though it still occasionally makes errors. Stage 3 also enhances the model’s general and instruction-following capabilities in thinking mode, with CounterFactQA improving by 10.9 points and LengthCtrl by 8.0 points.

2.  Stage 4 further strengthens the model’s general, instruction-following, and agent capabilities in both thinking and non-thinking modes. Notably, the ThinkFollow score improves to 98.9, ensuring accurate mode switching.

3.  For Knowledge, STEM, Math, and Coding tasks, Thinking Mode Fusion and General RL do not bring significant improvements. In contrast, for challenging tasks like AIME’24 and LiveCodeBench, the performance in thinking mode actually decreases after these two training stages. We conjecture this degradation is due to the model being trained on a broader range of general tasks, which may compromise its specialized capabilities in handling complex problems. During the development of Qwen3, we choose to accept this performance trade-off to enhance the model’s overall versatility.

# 5 Conclusion

In this technical report, we introduce Qwen3, the latest version of the Qwen series. Qwen3 features both thinking mode and non-thinking mode, allowing users to dynamically manage the number of tokens used for complex thinking tasks. The model was pre-trained on an extensive dataset containing 36 trillion tokens, enabling it to understand and generate text in 119 languages and dialects. Through a series of comprehensive evaluations, Qwen3 has shown strong performance across a range of standard benchmarks for both pre-trained and post-trained models, including tasks related to code generation, mathematics, reasoning, and agents.

In the near future, our research will focus on several key areas. We will continue to scale up pretraining by using data that is both higher in quality and more diverse in content. At the same time, we will work on improving model architecture and training methods for the purposes of effective compression, scaling to extremely long contexts, etc. In addition, we plan to increase computational resources for reinforcement learning, with a particular emphasis on agent-based RL systems that learn from environmental feedback. This will allow us to build agents capable of tackling complex tasks that require inference time scaling.

# 6 Authors

**Core Contributors:** An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, Zihan Qiu

**Contributors:** Bei Chen, Biao Sun, Bin Luo, Bin Zhang, Binghai Wang, Bowen Ping, Boyi Deng, Chang Si, Chaojie Yang, Chen Cheng, Chenfei Wu, Chengpeng Li, Chengyuan Li, Fan Hong, Guobin Zhao, Hang Zhang, Hangrui Hu, Hanyu Zhao, Hao Lin, Hao Xiang, Haoyan Huang, Hongkun Hao, Humen Zhong, Jialin Wang, Jiandong Jiang, Jianqiang Wan, Jianyuan Zeng, Jiawei Chen, Jie Zhang, Jin Xu, Jinkai Wang, Jinyang Zhang, Jinzheng He, Jun Tang, Kai Zhang, Ke Yi, Keming Lu, Keqin Chen, Langshi Chen, Le Jiang, Lei Zhang, Linjuan Wu, Man Yuan, Mingkun Yang, Minmin Sun, Mouxiang Chen, Na Ni, Nuo Chen, Peng Liu, Peng Wang, Peng Zhu, Pengcheng Zhang, Pengfei Wang, Qiaoyu Tang, Qing Fu, Qiuyue Wang, Rong Zhang, Rui Hu, Runji Lin, Shen Huang, Shuai Bai, Shutong Jiang, Sibo Song, Siqi Zhang, Song Chen, Tao He, Ting He, Tingfeng Hui, Wei Ding, Wei Liao, Wei Lin, Wei Zhang, Weijia Xu, Wenbin Ge, Wenmeng Zhou, Wenyuan Yu, Xianyan Jia, Xianzhong Shi, Xiaodong Deng, Xiaoming Huang, Xiaoyuan Li, Ximing Zhou, Xinyao Niu, Xipin Wei, Xuejing Liu, Yang Liu, Yang Yao, Yang Zhang, Yanpeng Li, Yantao Liu, Yidan Zhang, Yikai Zhu, Yiming Wang, Yiwen Hu, Yong Jiang, Yong Li, Yongan Yue, Yu Guan, Yuanzhi Zhu, Yunfei Chu, Yunlong Feng, Yuxin Zhou, Yuxuan Cai, Zeyao Ma, Zhaohai Li, Zheng Li, Zhengyang Tang, Zheren Fu, Zhi Li, Zhibo Yang, Zhifang Guo, Zhipeng Zhang, Zhiying Xu, Zhiyu Yin, Zhongshen Zeng, Zile Qiao, Ziye Meng, Zongmeng Zhang

# A Appendix

## A.1 Additional Evaluation Results

### A.1.1 Long-Context Ability

<table>
<caption>Table 23: <strong>Performance of Qwen3 Models on the RULER benchmark.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"><strong>Model</strong></th>
<th style="text-align: left;"><strong>RULER</strong></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><span>3-9</span></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"><strong>Avg.</strong></td>
<td style="text-align: left;"><strong>4K</strong></td>
<td style="text-align: left;"><strong>8K</strong></td>
<td style="text-align: left;"><strong>16K</strong></td>
<td style="text-align: left;"><strong>32K</strong></td>
<td style="text-align: left;"><strong>64K</strong></td>
<td style="text-align: left;"><strong>128K</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>Qwen2.5-7B-Instruct</span></td>
<td style="text-align: left;">85.4</td>
<td style="text-align: left;">96.7</td>
<td style="text-align: left;">95.1</td>
<td style="text-align: left;">93.7</td>
<td style="text-align: left;">89.4</td>
<td style="text-align: left;">82.3</td>
<td style="text-align: left;">55.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>Qwen2.5-14B-Instruct</span></td>
<td style="text-align: left;">91.4</td>
<td style="text-align: left;">97.7</td>
<td style="text-align: left;">96.8</td>
<td style="text-align: left;">95.9</td>
<td style="text-align: left;">93.4</td>
<td style="text-align: left;">86.7</td>
<td style="text-align: left;">78.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>Qwen2.5-32B-Instruct</span></td>
<td style="text-align: left;">92.9</td>
<td style="text-align: left;">96.9</td>
<td style="text-align: left;">97.1</td>
<td style="text-align: left;">95.5</td>
<td style="text-align: left;">95.5</td>
<td style="text-align: left;">90.3</td>
<td style="text-align: left;">82.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><span>Qwen2.5-72B-Instruct</span></td>
<td style="text-align: left;"><strong>95.1</strong></td>
<td style="text-align: left;"><strong>97.7</strong></td>
<td style="text-align: left;"><strong>97.2</strong></td>
<td style="text-align: left;"><strong>97.7</strong></td>
<td style="text-align: left;"><strong>96.5</strong></td>
<td style="text-align: left;">93.0</td>
<td style="text-align: left;">88.4</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 23: <strong>Performance of Qwen3 Models on the RULER benchmark.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: left;">85.2</td>
<td style="text-align: left;">95.1</td>
<td style="text-align: left;">93.6</td>
<td style="text-align: left;">91.0</td>
<td style="text-align: left;">87.8</td>
<td style="text-align: left;">77.8</td>
<td style="text-align: left;">66.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: left;">89.1</td>
<td style="text-align: left;">96.3</td>
<td style="text-align: left;">96.0</td>
<td style="text-align: left;">91.8</td>
<td style="text-align: left;">91.2</td>
<td style="text-align: left;">82.1</td>
<td style="text-align: left;">77.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: left;">94.6</td>
<td style="text-align: left;">98.0</td>
<td style="text-align: left;">97.8</td>
<td style="text-align: left;">96.4</td>
<td style="text-align: left;">96.1</td>
<td style="text-align: left;">94.0</td>
<td style="text-align: left;">85.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: left;">93.7</td>
<td style="text-align: left;">98.4</td>
<td style="text-align: left;">96.0</td>
<td style="text-align: left;">96.2</td>
<td style="text-align: left;">94.4</td>
<td style="text-align: left;">91.8</td>
<td style="text-align: left;">85.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: left;">91.6</td>
<td style="text-align: left;">96.5</td>
<td style="text-align: left;">97.0</td>
<td style="text-align: left;">95.3</td>
<td style="text-align: left;">92.4</td>
<td style="text-align: left;">89.1</td>
<td style="text-align: left;">79.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: left;">95.0</td>
<td style="text-align: left;"><strong>97.7</strong></td>
<td style="text-align: left;"><strong>97.2</strong></td>
<td style="text-align: left;">96.4</td>
<td style="text-align: left;">95.1</td>
<td style="text-align: left;"><strong>93.3</strong></td>
<td style="text-align: left;"><strong>90.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 23: <strong>Performance of Qwen3 Models on the RULER benchmark.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: left;">83.5</td>
<td style="text-align: left;">92.7</td>
<td style="text-align: left;">88.7</td>
<td style="text-align: left;">86.5</td>
<td style="text-align: left;">83.2</td>
<td style="text-align: left;">83.0</td>
<td style="text-align: left;">67.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: left;">84.4</td>
<td style="text-align: left;">94.7</td>
<td style="text-align: left;">94.4</td>
<td style="text-align: left;">86.1</td>
<td style="text-align: left;">80.8</td>
<td style="text-align: left;">78.3</td>
<td style="text-align: left;">72.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: left;">90.1</td>
<td style="text-align: left;">95.4</td>
<td style="text-align: left;">93.6</td>
<td style="text-align: left;">89.8</td>
<td style="text-align: left;">91.9</td>
<td style="text-align: left;">90.6</td>
<td style="text-align: left;">79.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: left;">91.0</td>
<td style="text-align: left;">94.7</td>
<td style="text-align: left;">93.7</td>
<td style="text-align: left;">91.6</td>
<td style="text-align: left;">92.5</td>
<td style="text-align: left;">90.0</td>
<td style="text-align: left;">83.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: left;">86.6</td>
<td style="text-align: left;">94.1</td>
<td style="text-align: left;">92.7</td>
<td style="text-align: left;">89.0</td>
<td style="text-align: left;">86.6</td>
<td style="text-align: left;">82.1</td>
<td style="text-align: left;">75.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: left;">92.2</td>
<td style="text-align: left;">95.1</td>
<td style="text-align: left;">94.8</td>
<td style="text-align: left;">93.0</td>
<td style="text-align: left;">92.3</td>
<td style="text-align: left;">92.0</td>
<td style="text-align: left;">86.0</td>
</tr>
</tbody>
</table>

For evaluating long-context processing capabilities, we report the results on the RULER benchmark \[27\] in Table 23. To enable length extrapolation, we utilize YARN \[46\] with a `scaling_factor=4`. In thinking mode, we set the thinking budget to 8192 tokens to mitigate overly verbose reasoning on the extremely long inputs.

The results show that:

1.  In non-thinking mode, Qwen3 outperforms Qwen2.5 models of a similar size in long-context processing tasks.

2.  In thinking mode, the model’s performance slightly degrades. We hypothesize that the thinking content does not provide significant benefits for these retrieval tasks, which do not rely on reasoning and may instead interfere with the retrieval process. We are committed to enhancing the long-context capability in the thinking mode in future versions.

### A.1.2 Multilingual Ability

Table 24-35 presents the detailed benchmark scores across various languages, including Spanish, French, Portuguese, Italian, Arabic, Japanese, Korean, Indonesian, Russian, Vietnamese, German, and Thai. The results of these tables demonstrate that the Qwen3 series models achieve competitive performance across all evaluated benchmarks, showcasing their strong multilingual capabilities.

To evaluate the performance of Qwen3 across a broader range of languages, we utilize Belebele \[9\], a benchmark for natural language understanding. We conduct evaluations on 80 supported languages from the benchmark, excluding 42 unoptimized languages, as shown in Table 36 (organized by language family). The performance comparison between Qwen3 and other baseline models on the Belebele benchmark is presented in Table 37. The results show that Qwen3 achieves comparable performance to similarly-sized Gemma models while outperforming Qwen2.5 significantly.

<table>
<caption>Table 24: <strong>Benchmark scores for language: Spanish (es)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">Multi-IF</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 24: <strong>Benchmark scores for language: Spanish (es)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><strong>80.1</strong></td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><strong>96.4</strong></td>
<td style="text-align: center;"><strong>88.7</strong></td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;"><u>54.4</u></td>
<td style="text-align: center;"><strong>79.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><u>75.0</u></td>
<td style="text-align: center;">81.8</td>
<td style="text-align: center;">84.5</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;">73.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;"><strong>76.2</strong></td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;"><u>86.7</u></td>
<td style="text-align: center;"><u>86.7</u></td>
<td style="text-align: center;"><strong>57.3</strong></td>
<td style="text-align: center;"><u>78.4</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">74.7</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;"><u>90.9</u></td>
<td style="text-align: center;">82.8</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">51.8</td>
<td style="text-align: center;">74.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">48.5</td>
<td style="text-align: center;">72.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>76.2</u></td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;">81.1</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;">72.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">74.1</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">79.2</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">43.7</td>
<td style="text-align: center;">69.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">69.1</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">75.7</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">65.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">64.5</td>
<td style="text-align: center;">46.7</td>
<td style="text-align: center;">30.2</td>
<td style="text-align: center;">54.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">39.2</td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;">35.4</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 24: <strong>Benchmark scores for language: Spanish (es)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;"><strong>89.1</strong></td>
<td style="text-align: center;"><u>80.6</u></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">15.5</td>
<td style="text-align: center;">52.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;"><u>73.5</u></td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;"><strong>89.1</strong></td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">22.4</td>
<td style="text-align: center;">58.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">18.8</td>
<td style="text-align: center;">54.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">71.7</td>
<td style="text-align: center;"><strong>66.2</strong></td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;"><strong>83.7</strong></td>
<td style="text-align: center;"><u>33.3</u></td>
<td style="text-align: center;"><strong>29.5</strong></td>
<td style="text-align: center;"><strong>61.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">72.1</td>
<td style="text-align: center;"><u>65.0</u></td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">24.7</td>
<td style="text-align: center;">58.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">72.1</td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;"><u>85.5</u></td>
<td style="text-align: center;">78.3</td>
<td style="text-align: center;"><u>33.3</u></td>
<td style="text-align: center;"><u>25.0</u></td>
<td style="text-align: center;">58.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><strong>76.2</strong></td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;"><strong>40.0</strong></td>
<td style="text-align: center;"><u>25.0</u></td>
<td style="text-align: center;"><u>60.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">73.7</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">21.3</td>
<td style="text-align: center;">52.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">65.8</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">68.3</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">17.3</td>
<td style="text-align: center;">45.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">43.8</td>
<td style="text-align: center;">50.9</td>
<td style="text-align: center;">54.3</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">11.6</td>
<td style="text-align: center;">36.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">35.5</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">5.8</td>
<td style="text-align: center;">27.5</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 25: <strong>Benchmark scores for language: French (fr)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">Multi-IF</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 25: <strong>Benchmark scores for language: French (fr)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><strong>80.5</strong></td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;"><strong>85.7</strong></td>
<td style="text-align: center;"><strong>88.3</strong></td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;"><u>52.8</u></td>
<td style="text-align: center;"><u>76.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;"><u>78.8</u></td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">49.4</td>
<td style="text-align: center;">73.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">77.3</td>
<td style="text-align: center;"><u>78.8</u></td>
<td style="text-align: center;"><strong>85.7</strong></td>
<td style="text-align: center;"><u>86.6</u></td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;"><strong>57.4</strong></td>
<td style="text-align: center;"><strong>78.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;"><strong>81.2</strong></td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;">82.1</td>
<td style="text-align: center;"><u>83.3</u></td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">74.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;"><u>83.3</u></td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">71.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>77.6</u></td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">44.2</td>
<td style="text-align: center;">70.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;"><strong>85.7</strong></td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">45.3</td>
<td style="text-align: center;">69.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;">64.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">28.7</td>
<td style="text-align: center;">52.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;">48.4</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">14.0</td>
<td style="text-align: center;">33.6</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 25: <strong>Benchmark scores for language: French (fr)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;"><u>85.7</u></td>
<td style="text-align: center;"><strong>81.8</strong></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">15.3</td>
<td style="text-align: center;">52.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">78.3</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">21.5</td>
<td style="text-align: center;">54.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">72.1</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">80.2</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">15.7</td>
<td style="text-align: center;">55.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;"><strong>65.0</strong></td>
<td style="text-align: center;"><strong>88.1</strong></td>
<td style="text-align: center;"><u>81.1</u></td>
<td style="text-align: center;"><strong>36.7</strong></td>
<td style="text-align: center;"><strong>28.1</strong></td>
<td style="text-align: center;"><strong>62.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><u>75.8</u></td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">57.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">75.6</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;"><u>27.3</u></td>
<td style="text-align: center;">54.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><strong>78.4</strong></td>
<td style="text-align: center;"><u>63.7</u></td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">75.1</td>
<td style="text-align: center;"><u>33.3</u></td>
<td style="text-align: center;">24.4</td>
<td style="text-align: center;"><u>58.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">71.7</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">21.4</td>
<td style="text-align: center;">51.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">67.6</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">19.2</td>
<td style="text-align: center;">46.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">43.8</td>
<td style="text-align: center;">64.3</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">11.6</td>
<td style="text-align: center;">37.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">4.6</td>
<td style="text-align: center;">26.1</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 26: <strong>Benchmark scores for language: Portuguese (pt)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">Multi-IF</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 26: <strong>Benchmark scores for language: Portuguese (pt)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><strong>80.5</strong></td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;"><strong>83.9</strong></td>
<td style="text-align: center;"><strong>88.9</strong></td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">52.2</td>
<td style="text-align: center;"><u>75.4</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">70.5</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><u>80.4</u></td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">48.7</td>
<td style="text-align: center;">72.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">73.6</td>
<td style="text-align: center;"><strong>78.8</strong></td>
<td style="text-align: center;">78.6</td>
<td style="text-align: center;"><u>86.2</u></td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;"><strong>58.3</strong></td>
<td style="text-align: center;"><strong>77.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">74.1</td>
<td style="text-align: center;"><u>76.2</u></td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;">82.6</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;"><u>52.4</u></td>
<td style="text-align: center;">73.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">76.1</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">71.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>77.3</u></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;"><u>83.3</u></td>
<td style="text-align: center;">46.7</td>
<td style="text-align: center;">72.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">78.6</td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;">44.8</td>
<td style="text-align: center;">66.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">70.6</td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">75.1</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">44.2</td>
<td style="text-align: center;">66.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;">46.7</td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">51.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">12.7</td>
<td style="text-align: center;">30.9</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 26: <strong>Benchmark scores for language: Portuguese (pt)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">66.8</td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;"><u>78.6</u></td>
<td style="text-align: center;">80.7</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;">51.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;"><u>72.9</u></td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">77.1</td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;">20.9</td>
<td style="text-align: center;">55.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;"><u>82.2</u></td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">11.3</td>
<td style="text-align: center;">52.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;"><strong>67.5</strong></td>
<td style="text-align: center;"><strong>82.1</strong></td>
<td style="text-align: center;"><strong>83.5</strong></td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;"><strong>28.3</strong></td>
<td style="text-align: center;"><strong>61.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">71.1</td>
<td style="text-align: center;"><u>61.3</u></td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">23.9</td>
<td style="text-align: center;"><u>56.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">72.3</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">77.8</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">24.0</td>
<td style="text-align: center;">52.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><strong>75.5</strong></td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">75.0</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;"><u>25.8</u></td>
<td style="text-align: center;">56.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">56.2</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">19.7</td>
<td style="text-align: center;">52.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;">47.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">39.3</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">12.8</td>
<td style="text-align: center;">32.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">5.7</td>
<td style="text-align: center;">27.2</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 27: <strong>Benchmark scores for language: Italian (it)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">Multi-IF</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 27: <strong>Benchmark scores for language: Italian (it)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;"><strong>100.0</strong></td>
<td style="text-align: center;"><strong>87.2</strong></td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;"><u>54.1</u></td>
<td style="text-align: center;"><strong>82.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;"><u>96.4</u></td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">49.3</td>
<td style="text-align: center;">75.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">73.7</td>
<td style="text-align: center;"><u>96.4</u></td>
<td style="text-align: center;"><u>85.7</u></td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><strong>57.4</strong></td>
<td style="text-align: center;"><u>78.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">76.6</td>
<td style="text-align: center;">90.9</td>
<td style="text-align: center;">81.6</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;">49.7</td>
<td style="text-align: center;">75.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">94.5</td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;">48.1</td>
<td style="text-align: center;">76.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>79.0</u></td>
<td style="text-align: center;">94.5</td>
<td style="text-align: center;">80.2</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">47.0</td>
<td style="text-align: center;">74.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">72.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">69.8</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;">74.4</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">44.5</td>
<td style="text-align: center;">69.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">54.6</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">29.6</td>
<td style="text-align: center;">55.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">37.8</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">45.9</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">29.8</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 27: <strong>Benchmark scores for language: Italian (it)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">67.6</td>
<td style="text-align: center;"><strong>98.2</strong></td>
<td style="text-align: center;"><u>80.7</u></td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">15.2</td>
<td style="text-align: center;">55.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;"><u>74.6</u></td>
<td style="text-align: center;">90.9</td>
<td style="text-align: center;">78.4</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">20.5</td>
<td style="text-align: center;">57.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;"><u>94.5</u></td>
<td style="text-align: center;"><u>80.7</u></td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">55.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">92.7</td>
<td style="text-align: center;"><strong>82.6</strong></td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;"><strong>28.6</strong></td>
<td style="text-align: center;"><strong>62.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">92.7</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">59.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">73.9</td>
<td style="text-align: center;">87.3</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;">24.8</td>
<td style="text-align: center;"><u>59.4</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><strong>75.8</strong></td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;">75.7</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;"><u>27.6</u></td>
<td style="text-align: center;">59.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">72.1</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">23.8</td>
<td style="text-align: center;">53.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">19.3</td>
<td style="text-align: center;">50.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">70.9</td>
<td style="text-align: center;">53.4</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">11.9</td>
<td style="text-align: center;">37.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">39.0</td>
<td style="text-align: center;">0.0</td>
<td style="text-align: center;">4.5</td>
<td style="text-align: center;">24.4</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 28: <strong>Benchmark scores for language: Arabic (ar)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 28: <strong>Benchmark scores for language: Arabic (ar)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><u>75.0</u></td>
<td style="text-align: center;"><strong>89.3</strong></td>
<td style="text-align: center;"><strong>87.8</strong></td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;"><u>52.6</u></td>
<td style="text-align: center;"><strong>76.3</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;"><u>75.0</u></td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">81.8</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;">69.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;"><u>83.6</u></td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;"><strong>53.7</strong></td>
<td style="text-align: center;"><u>73.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;"><u>73.2</u></td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;">47.0</td>
<td style="text-align: center;">70.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;"><u>83.3</u></td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">68.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;"><u>83.3</u></td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">69.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">74.4</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">44.9</td>
<td style="text-align: center;">65.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">55.4</td>
<td style="text-align: center;">67.7</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">41.2</td>
<td style="text-align: center;">58.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">44.6</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">25.8</td>
<td style="text-align: center;">43.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">11.7</td>
<td style="text-align: center;">28.3</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 28: <strong>Benchmark scores for language: Arabic (ar)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;"><strong>78.6</strong></td>
<td style="text-align: center;"><strong>80.9</strong></td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">12.9</td>
<td style="text-align: center;">47.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;"><u>56.2</u></td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">74.4</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;">48.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;"><u>56.2</u></td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">14.7</td>
<td style="text-align: center;">44.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>66.2</strong></td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;"><u>79.5</u></td>
<td style="text-align: center;"><strong>40.0</strong></td>
<td style="text-align: center;"><strong>28.2</strong></td>
<td style="text-align: center;"><strong>56.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;"><u>69.6</u></td>
<td style="text-align: center;">75.7</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;"><u>25.4</u></td>
<td style="text-align: center;"><u>49.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">64.3</td>
<td style="text-align: center;">71.6</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">22.6</td>
<td style="text-align: center;">47.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;">69.5</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">23.5</td>
<td style="text-align: center;">45.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">45.0</td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">39.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">15.3</td>
<td style="text-align: center;">36.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">31.2</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">9.4</td>
<td style="text-align: center;">25.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">39.3</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">0.0</td>
<td style="text-align: center;">3.8</td>
<td style="text-align: center;">23.7</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 29: <strong>Benchmark scores for language: Japanese (ja)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 29: <strong>Benchmark scores for language: Japanese (ja)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;"><u>83.8</u></td>
<td style="text-align: center;"><strong>83.3</strong></td>
<td style="text-align: center;"><strong>55.4</strong></td>
<td style="text-align: center;"><u>73.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;"><u>73.8</u></td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;">82.3</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">39.9</td>
<td style="text-align: center;">67.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>75.0</strong></td>
<td style="text-align: center;"><strong>94.1</strong></td>
<td style="text-align: center;"><strong>84.8</strong></td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;"><u>52.7</u></td>
<td style="text-align: center;"><strong>76.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><u>90.2</u></td>
<td style="text-align: center;">80.2</td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">73.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">88.2</td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">71.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">88.2</td>
<td style="text-align: center;">79.4</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">45.7</td>
<td style="text-align: center;">69.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">70.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">53.3</td>
<td style="text-align: center;">40.7</td>
<td style="text-align: center;">62.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;">51.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">45.1</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">14.5</td>
<td style="text-align: center;">33.5</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 29: <strong>Benchmark scores for language: Japanese (ja)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;"><u>92.2</u></td>
<td style="text-align: center;"><strong>81.9</strong></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">12.5</td>
<td style="text-align: center;">51.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;"><u>66.2</u></td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">17.3</td>
<td style="text-align: center;">53.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;"><strong>94.1</strong></td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">17.7</td>
<td style="text-align: center;">52.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>67.5</strong></td>
<td style="text-align: center;"><u>92.2</u></td>
<td style="text-align: center;"><u>80.9</u></td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;"><strong>26.9</strong></td>
<td style="text-align: center;"><strong>58.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;"><u>92.2</u></td>
<td style="text-align: center;">78.0</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">20.5</td>
<td style="text-align: center;"><u>53.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">51.2</td>
<td style="text-align: center;">82.4</td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;"><u>20.6</u></td>
<td style="text-align: center;">51.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">84.3</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;">19.8</td>
<td style="text-align: center;">53.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">82.4</td>
<td style="text-align: center;">69.9</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">18.5</td>
<td style="text-align: center;">47.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">46.2</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">15.1</td>
<td style="text-align: center;">43.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">68.6</td>
<td style="text-align: center;">46.3</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">11.6</td>
<td style="text-align: center;">34.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">37.3</td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;">23.9</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 30: <strong>Benchmark scores for language: Korean (ko)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 30: <strong>Benchmark scores for language: Korean (ko)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><u>75.0</u></td>
<td style="text-align: center;"><strong>88.0</strong></td>
<td style="text-align: center;"><strong>85.9</strong></td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;"><u>50.0</u></td>
<td style="text-align: center;"><strong>75.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;"><strong>76.2</strong></td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;">81.8</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">66.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><u>84.7</u></td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;"><strong>55.7</strong></td>
<td style="text-align: center;"><u>74.3</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">79.2</td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;">48.5</td>
<td style="text-align: center;">70.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;">78.6</td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">68.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">79.6</td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;">46.0</td>
<td style="text-align: center;">68.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;">74.7</td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">66.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">40.6</td>
<td style="text-align: center;">63.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">66.0</td>
<td style="text-align: center;">57.8</td>
<td style="text-align: center;">43.3</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;">49.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">11.8</td>
<td style="text-align: center;">30.5</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 30: <strong>Benchmark scores for language: Korean (ko)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;"><strong>63.7</strong></td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;"><strong>80.5</strong></td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">12.9</td>
<td style="text-align: center;">50.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;"><u>76.0</u></td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">18.3</td>
<td style="text-align: center;">49.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">58.8</td>
<td style="text-align: center;">68.0</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">17.7</td>
<td style="text-align: center;">45.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>63.7</strong></td>
<td style="text-align: center;"><u>76.0</u></td>
<td style="text-align: center;"><u>79.8</u></td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;"><strong>27.9</strong></td>
<td style="text-align: center;"><strong>56.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><u>60.0</u></td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;"><u>26.7</u></td>
<td style="text-align: center;"><u>21.2</u></td>
<td style="text-align: center;"><u>51.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">46.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">68.0</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">18.7</td>
<td style="text-align: center;">46.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;"><u>76.0</u></td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">16.3</td>
<td style="text-align: center;">46.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">46.2</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">59.9</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;">42.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">58.0</td>
<td style="text-align: center;">46.0</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">9.0</td>
<td style="text-align: center;">33.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;">0.0</td>
<td style="text-align: center;">5.5</td>
<td style="text-align: center;">26.9</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 31: <strong>Benchmark scores for language: Indonesian (id)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 31: <strong>Benchmark scores for language: Indonesian (id)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><u>86.3</u></td>
<td style="text-align: center;"><strong>83.3</strong></td>
<td style="text-align: center;"><u>51.3</u></td>
<td style="text-align: center;"><strong>75.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">76.4</td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">70.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><strong>87.2</strong></td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><strong>53.5</strong></td>
<td style="text-align: center;"><strong>75.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;">82.0</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">45.6</td>
<td style="text-align: center;">71.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;"><strong>81.8</strong></td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;">44.9</td>
<td style="text-align: center;"><u>71.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">79.6</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">45.3</td>
<td style="text-align: center;">68.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">43.8</td>
<td style="text-align: center;">66.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">70.9</td>
<td style="text-align: center;">72.3</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">41.2</td>
<td style="text-align: center;">62.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">63.6</td>
<td style="text-align: center;">61.2</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">26.8</td>
<td style="text-align: center;">47.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">12.6</td>
<td style="text-align: center;">26.4</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 31: <strong>Benchmark scores for language: Indonesian (id)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><u>81.1</u></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">14.7</td>
<td style="text-align: center;">46.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">76.4</td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">22.6</td>
<td style="text-align: center;">47.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">78.8</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;">45.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>81.8</strong></td>
<td style="text-align: center;"><strong>81.9</strong></td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;"><strong>27.5</strong></td>
<td style="text-align: center;"><strong>56.1</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><strong>81.8</strong></td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">24.3</td>
<td style="text-align: center;"><u>51.6</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">70.9</td>
<td style="text-align: center;">76.4</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;"><u>25.9</u></td>
<td style="text-align: center;">50.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">70.9</td>
<td style="text-align: center;">74.1</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">24.6</td>
<td style="text-align: center;">49.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">21.6</td>
<td style="text-align: center;">47.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">67.3</td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">19.0</td>
<td style="text-align: center;">41.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">29.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">52.7</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">5.1</td>
<td style="text-align: center;">25.3</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 32: <strong>Benchmark scores for language: Russian (ru)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">Multi-IF</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 32: <strong>Benchmark scores for language: Russian (ru)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><strong>68.1</strong></td>
<td style="text-align: center;"><strong>80.4</strong></td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><u>52.3</u></td>
<td style="text-align: center;"><u>67.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">61.2</td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">63.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;"><strong>80.4</strong></td>
<td style="text-align: center;"><strong>80.0</strong></td>
<td style="text-align: center;"><strong>53.1</strong></td>
<td style="text-align: center;"><strong>68.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">46.5</td>
<td style="text-align: center;">61.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">60.7</td>
<td style="text-align: center;"><u>76.8</u></td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">45.4</td>
<td style="text-align: center;">64.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>63.6</u></td>
<td style="text-align: center;"><strong>80.4</strong></td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">46.4</td>
<td style="text-align: center;">64.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;">58.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">52.8</td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;">53.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">37.8</td>
<td style="text-align: center;">46.4</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;">31.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">26.4</td>
<td style="text-align: center;">46.4</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">7.0</td>
<td style="text-align: center;">20.8</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 32: <strong>Benchmark scores for language: Russian (ru)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;"><strong>80.4</strong></td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">13.7</td>
<td style="text-align: center;">41.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">21.6</td>
<td style="text-align: center;">43.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">54.1</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">38.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;"><u>75.0</u></td>
<td style="text-align: center;"><strong>40.0</strong></td>
<td style="text-align: center;"><strong>26.1</strong></td>
<td style="text-align: center;"><strong>49.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">58.6</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;"><u>45.8</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">58.0</td>
<td style="text-align: center;">73.2</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">21.1</td>
<td style="text-align: center;">45.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><strong>60.3</strong></td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;"><u>24.2</u></td>
<td style="text-align: center;">45.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;"><u>59.3</u></td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;">40.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">58.9</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">17.8</td>
<td style="text-align: center;">34.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">13.2</td>
<td style="text-align: center;">23.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">25.5</td>
<td style="text-align: center;">46.4</td>
<td style="text-align: center;">0.0</td>
<td style="text-align: center;">5.8</td>
<td style="text-align: center;">19.4</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 33: <strong>Benchmark scores for language: Vietnamese (vi)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 33: <strong>Benchmark scores for language: Vietnamese (vi)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><u>72.5</u></td>
<td style="text-align: center;"><strong>89.1</strong></td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;"><u>52.1</u></td>
<td style="text-align: center;"><u>70.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">71.2</td>
<td style="text-align: center;">69.1</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">49.2</td>
<td style="text-align: center;">64.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>75.0</strong></td>
<td style="text-align: center;"><u>87.3</u></td>
<td style="text-align: center;"><strong>83.3</strong></td>
<td style="text-align: center;"><strong>55.1</strong></td>
<td style="text-align: center;"><strong>75.2</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">81.8</td>
<td style="text-align: center;"><strong>83.3</strong></td>
<td style="text-align: center;">44.0</td>
<td style="text-align: center;">69.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;"><u>76.7</u></td>
<td style="text-align: center;">46.1</td>
<td style="text-align: center;">67.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>72.5</u></td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">45.8</td>
<td style="text-align: center;">66.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">63.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">63.6</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">42.2</td>
<td style="text-align: center;">58.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">61.8</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">26.9</td>
<td style="text-align: center;">42.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">38.2</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">9.8</td>
<td style="text-align: center;">22.1</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 33: <strong>Benchmark scores for language: Vietnamese (vi)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;"><u>81.8</u></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">13.0</td>
<td style="text-align: center;">40.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;"><u>33.3</u></td>
<td style="text-align: center;">20.6</td>
<td style="text-align: center;">45.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">18.6</td>
<td style="text-align: center;">44.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>70.0</strong></td>
<td style="text-align: center;"><strong>83.6</strong></td>
<td style="text-align: center;"><strong>36.7</strong></td>
<td style="text-align: center;"><strong>27.1</strong></td>
<td style="text-align: center;"><strong>54.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;"><u>81.8</u></td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">21.8</td>
<td style="text-align: center;"><u>46.7</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;"><u>81.8</u></td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;"><u>24.7</u></td>
<td style="text-align: center;">44.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;"><u>63.7</u></td>
<td style="text-align: center;">67.3</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">21.6</td>
<td style="text-align: center;">43.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">19.1</td>
<td style="text-align: center;">38.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">19.0</td>
<td style="text-align: center;">38.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">36.2</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">10.9</td>
<td style="text-align: center;">27.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">3.9</td>
<td style="text-align: center;">18.4</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 34: <strong>Benchmark scores for language: German (de)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">INCLUDE</th>
<th style="text-align: center;">MMMLU</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 34: <strong>Benchmark scores for language: German (de)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;"><u>85.6</u></td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;"><u>53.8</u></td>
<td style="text-align: center;">69.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">83.8</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">51.0</td>
<td style="text-align: center;">67.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>71.4</strong></td>
<td style="text-align: center;"><strong>86.0</strong></td>
<td style="text-align: center;"><u>83.3</u></td>
<td style="text-align: center;"><strong>55.4</strong></td>
<td style="text-align: center;"><strong>74.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;">48.1</td>
<td style="text-align: center;"><u>70.2</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">68.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">80.9</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">48.1</td>
<td style="text-align: center;">64.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">78.1</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">63.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">43.1</td>
<td style="text-align: center;">61.9</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">63.4</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">26.8</td>
<td style="text-align: center;">47.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">47.6</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">13.7</td>
<td style="text-align: center;">32.1</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 34: <strong>Benchmark scores for language: German (de)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;"><u>80.4</u></td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">13.5</td>
<td style="text-align: center;">40.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">76.1</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">20.2</td>
<td style="text-align: center;">45.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">19.3</td>
<td style="text-align: center;">45.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>71.4</strong></td>
<td style="text-align: center;"><strong>81.7</strong></td>
<td style="text-align: center;"><strong>40.0</strong></td>
<td style="text-align: center;"><strong>25.9</strong></td>
<td style="text-align: center;"><strong>54.8</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">21.9</td>
<td style="text-align: center;">46.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;"><u>25.2</u></td>
<td style="text-align: center;">45.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">57.1</td>
<td style="text-align: center;">76.0</td>
<td style="text-align: center;"><u>30.0</u></td>
<td style="text-align: center;">24.5</td>
<td style="text-align: center;"><u>46.9</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">43.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;"><u>64.3</u></td>
<td style="text-align: center;">66.0</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">43.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">53.2</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">10.6</td>
<td style="text-align: center;">29.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">37.8</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">5.7</td>
<td style="text-align: center;">22.4</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 35: <strong>Benchmark scores for language: Thai (th)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;">Model</th>
<th style="text-align: center;">MLogiQA</th>
<th style="text-align: center;">MT-AIME24</th>
<th style="text-align: center;">PolyMath</th>
<th style="text-align: center;">Average</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 35: <strong>Benchmark scores for language: Thai (th)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Gemini2.5-Pro</td>
<td style="text-align: center;"><u>73.8</u></td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;"><u>50.7</u></td>
<td style="text-align: center;"><u>68.2</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;"><strong>75.0</strong></td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;">58.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><u>73.8</u></td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;"><strong>53.6</strong></td>
<td style="text-align: center;"><strong>71.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><u>73.8</u></td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">46.9</td>
<td style="text-align: center;">65.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">63.7</td>
<td style="text-align: center;"><u>80.0</u></td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;">63.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">44.4</td>
<td style="text-align: center;">62.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">68.8</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;">60.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;">53.1</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">35.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">11.4</td>
<td style="text-align: center;">19.5</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 35: <strong>Benchmark scores for language: Thai (th)</strong>. The highest and second-best scores are shown in <strong>bold</strong> and <u>underlined</u>, respectively.</caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Non-thinking</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Mode</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GPT-4o-2024-1120</td>
<td style="text-align: center;">52.5</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">11.9</td>
<td style="text-align: center;">24.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Gemma-3-27b-IT</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">16.7</td>
<td style="text-align: center;">19.0</td>
<td style="text-align: center;">28.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-72B-Instruct</td>
<td style="text-align: center;"><u>58.8</u></td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">17.4</td>
<td style="text-align: center;">27.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-235B-A22B</strong></td>
<td style="text-align: center;"><strong>61.3</strong></td>
<td style="text-align: center;"><u>23.3</u></td>
<td style="text-align: center;"><strong>27.6</strong></td>
<td style="text-align: center;"><strong>37.4</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-32B</strong></td>
<td style="text-align: center;"><strong>61.3</strong></td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">22.2</td>
<td style="text-align: center;">32.3</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-30B-A3B</strong></td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;"><strong>30.0</strong></td>
<td style="text-align: center;"><u>22.3</u></td>
<td style="text-align: center;"><u>34.1</u></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-14B</strong></td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;"><u>23.3</u></td>
<td style="text-align: center;">22.1</td>
<td style="text-align: center;">31.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-8B</strong></td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">17.2</td>
<td style="text-align: center;">23.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-4B</strong></td>
<td style="text-align: center;">43.8</td>
<td style="text-align: center;">13.3</td>
<td style="text-align: center;">16.1</td>
<td style="text-align: center;">24.4</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-1.7B</strong></td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">9.5</td>
<td style="text-align: center;">19.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Qwen3-0.6B</strong></td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">0.0</td>
<td style="text-align: center;">3.6</td>
<td style="text-align: center;">13.7</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 36: Language families and language codes supported by Qwen3 in Belebele Benchmark</caption>
<thead>
<tr>
<th style="text-align: left;">Language family</th>
<th style="text-align: center;"># Langs</th>
<th style="text-align: left;">Language code (ISO 639-3_ISO 15924)</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Indo-European</td>
<td style="text-align: center;">40</td>
<td style="text-align: left;"><table>
<caption>Table 36: Language families and language codes supported by Qwen3 in Belebele Benchmark</caption>
<tbody>
<tr>
<td style="text-align: left;">por_Latn, deu_Latn, tgk_Cyrl, ces_Latn, nob_Latn, dan_Latn, snd_Arab, spa_Latn,</td>
</tr>
<tr>
<td style="text-align: left;">isl_Latn, slv_Latn, eng_Latn, ory_Orya, hrv_Latn, ell_Grek, ukr_Cyrl, pan_Guru,</td>
</tr>
<tr>
<td style="text-align: left;">srp_Cyrl, npi_Deva, mkd_Cyrl, guj_Gujr, nld_Latn, swe_Latn, hin_Deva, rus_Cyrl,</td>
</tr>
<tr>
<td style="text-align: left;">asm_Beng, cat_Latn, als_Latn, sin_Sinh, urd_Arab, mar_Deva, lit_Latn, slk_Latn,</td>
</tr>
<tr>
<td style="text-align: left;">ita_Latn, pol_Latn, bul_Cyrl, afr_Latn, ron_Latn, fra_Latn, ben_Beng, hye_Armn</td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">Sino-Tibetan</td>
<td style="text-align: center;">3</td>
<td style="text-align: left;">zho_Hans, mya_Mymr, zho_Hant</td>
</tr>
<tr>
<td style="text-align: left;">Afro-Asiatic</td>
<td style="text-align: center;">8</td>
<td style="text-align: left;">heb_Hebr, apc_Arab, acm_Arab, ary_Arab, ars_Arab, arb_Arab, mlt_Latn, erz_Arab</td>
</tr>
<tr>
<td style="text-align: left;">Austronesian</td>
<td style="text-align: center;">7</td>
<td style="text-align: left;">ilo_Latn, ceb_Latn, tgl_Latn, sun_Latn, jav_Latn, war_Latn, ind_Latn</td>
</tr>
<tr>
<td style="text-align: left;">Dravidian</td>
<td style="text-align: center;">4</td>
<td style="text-align: left;">mal_Mlym, kan_Knda, tel_Telu, tam_Taml</td>
</tr>
<tr>
<td style="text-align: left;">Turkic</td>
<td style="text-align: center;">4</td>
<td style="text-align: left;">kaz_Cyrl, azj_Latn, tur_Latn, uzn_Latn</td>
</tr>
<tr>
<td style="text-align: left;">Tai-Kadai</td>
<td style="text-align: center;">2</td>
<td style="text-align: left;">tha_Thai, lao_Laoo</td>
</tr>
<tr>
<td style="text-align: left;">Uralic</td>
<td style="text-align: center;">3</td>
<td style="text-align: left;">fin_Latn, hun_Latn, est_Latn</td>
</tr>
<tr>
<td style="text-align: left;">Austroasiatic</td>
<td style="text-align: center;">2</td>
<td style="text-align: left;">vie_Latn, khm_Khmr</td>
</tr>
<tr>
<td style="text-align: left;">Other</td>
<td style="text-align: center;">7</td>
<td style="text-align: left;">eus_Latn, kor_Hang, hat_Latn, swh_Latn, kea_Latn, jpn_Jpan, kat_Geor</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 37: <strong>Comparison of Belebele Benchmark performance between Qwen3 and other baseline models.</strong> Scores are highlighted with the highest in <strong>bold</strong> and the second-best <u>underlined</u>.</caption>
<thead>
<tr>
<th style="text-align: left;">Model</th>
<th style="text-align: center;"><table>
<caption>Table 37: <strong>Comparison of Belebele Benchmark performance between Qwen3 and other baseline models.</strong> Scores are highlighted with the highest in <strong>bold</strong> and the second-best <u>underlined</u>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Indo-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>European</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 37: <strong>Comparison of Belebele Benchmark performance between Qwen3 and other baseline models.</strong> Scores are highlighted with the highest in <strong>bold</strong> and the second-best <u>underlined</u>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Sino-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Tibetan</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 37: <strong>Comparison of Belebele Benchmark performance between Qwen3 and other baseline models.</strong> Scores are highlighted with the highest in <strong>bold</strong> and the second-best <u>underlined</u>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Afro-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Asiatic</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Austronesian</strong></th>
<th style="text-align: center;"><strong>Dravidian</strong></th>
<th style="text-align: center;"><strong>Turkic</strong></th>
<th style="text-align: center;"><table>
<caption>Table 37: <strong>Comparison of Belebele Benchmark performance between Qwen3 and other baseline models.</strong> Scores are highlighted with the highest in <strong>bold</strong> and the second-best <u>underlined</u>.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Tai-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Kadai</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><strong>Uralic</strong></th>
<th style="text-align: center;"><strong>Austroasiatic</strong></th>
<th style="text-align: center;"><strong>Other</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Gemma-3-27B-IT</td>
<td style="text-align: center;"><span><u>8</u>9.2</span></td>
<td style="text-align: center;">86.3</td>
<td style="text-align: center;"><strong>85.9</strong></td>
<td style="text-align: center;"><span><u>8</u>4.1</span></td>
<td style="text-align: center;">83.5</td>
<td style="text-align: center;"><span><u>8</u>6.8</span></td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;"><span><u>9</u>1.0</span></td>
<td style="text-align: center;">86.5</td>
<td style="text-align: center;"><strong>87.0</strong></td>
</tr>
<tr>
<td style="text-align: left;">Qwen2.5-32B-Instruct</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;">82.3</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">70.6</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">74.5</td>
<td style="text-align: center;">87.0</td>
<td style="text-align: center;">79.0</td>
<td style="text-align: center;">72.6</td>
</tr>
<tr>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">86.1</td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;">69.3</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">77.0</td>
<td style="text-align: center;">88.0</td>
<td style="text-align: center;">83.0</td>
<td style="text-align: center;">74.0</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-32B (Thinking)</strong></td>
<td style="text-align: center;"><strong>90.7</strong></td>
<td style="text-align: center;"><strong>89.7</strong></td>
<td style="text-align: center;"><span><u>8</u>4.8</span></td>
<td style="text-align: center;"><strong>86.7</strong></td>
<td style="text-align: center;"><strong>84.5</strong></td>
<td style="text-align: center;"><strong>89.3</strong></td>
<td style="text-align: center;"><span><u>8</u>3.5</span></td>
<td style="text-align: center;"><strong>91.3</strong></td>
<td style="text-align: center;"><strong>88.0</strong></td>
<td style="text-align: center;"><span><u>8</u>3.1</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-32B (Non-thinking)</strong></td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;"><span><u>8</u>8.0</span></td>
<td style="text-align: center;">82.3</td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;"><span><u>8</u>4.0</span></td>
<td style="text-align: center;">85.0</td>
<td style="text-align: center;"><strong>85.0</strong></td>
<td style="text-align: center;">88.7</td>
<td style="text-align: center;"><strong>88.0</strong></td>
<td style="text-align: center;">81.3</td>
</tr>
<tr>
<td style="text-align: left;">Gemma-3-12B-IT</td>
<td style="text-align: center;">85.8</td>
<td style="text-align: center;"><span><u>8</u>3.3</span></td>
<td style="text-align: center;"><strong>83.4</strong></td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;"><span><u>7</u>9.0</span></td>
<td style="text-align: center;"><span><u>8</u>2.8</span></td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;"><span><u>8</u>9.0</span></td>
<td style="text-align: center;"><strong>83.0</strong></td>
<td style="text-align: center;"><span><u>8</u>1.6</span></td>
</tr>
<tr>
<td style="text-align: left;">Qwen2.5-14B-Instruct</td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">78.9</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">69.1</td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;">72.2</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;">77.9</td>
<td style="text-align: center;">70.4</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-14B (Thinking)</strong></td>
<td style="text-align: center;"><strong>88.6</strong></td>
<td style="text-align: center;"><strong>87.3</strong></td>
<td style="text-align: center;"><span><u>8</u>2.4</span></td>
<td style="text-align: center;"><strong>82.4</strong></td>
<td style="text-align: center;"><strong>81.0</strong></td>
<td style="text-align: center;"><strong>83.8</strong></td>
<td style="text-align: center;"><strong>83.5</strong></td>
<td style="text-align: center;"><strong>91.0</strong></td>
<td style="text-align: center;"><span><u>8</u>2.5</span></td>
<td style="text-align: center;"><strong>81.7</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-14B (Non-thinking)</strong></td>
<td style="text-align: center;"><span><u>8</u>7.4</span></td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">80.1</td>
<td style="text-align: center;"><span><u>8</u>0.7</span></td>
<td style="text-align: center;">78.0</td>
<td style="text-align: center;">81.8</td>
<td style="text-align: center;"><span><u>8</u>0.5</span></td>
<td style="text-align: center;">87.7</td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;">77.0</td>
</tr>
<tr>
<td style="text-align: left;">Gemma-3-4B-IT</td>
<td style="text-align: center;">71.8</td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;">63.5</td>
<td style="text-align: center;">61.7</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;"><span><u>6</u>4.0</span></td>
<td style="text-align: center;"><span><u>6</u>1.5</span></td>
<td style="text-align: center;">70.7</td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;"><span><u>6</u>2.6</span></td>
</tr>
<tr>
<td style="text-align: left;">Qwen2.5-3B-Instruct</td>
<td style="text-align: center;">58.0</td>
<td style="text-align: center;">62.3</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;">45.1</td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;">56.8</td>
<td style="text-align: center;">48.4</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-4B (Thinking)</strong></td>
<td style="text-align: center;"><strong>82.2</strong></td>
<td style="text-align: center;"><strong>77.7</strong></td>
<td style="text-align: center;"><strong>74.1</strong></td>
<td style="text-align: center;"><strong>73.0</strong></td>
<td style="text-align: center;"><strong>74.3</strong></td>
<td style="text-align: center;"><strong>76.3</strong></td>
<td style="text-align: center;"><strong>68.5</strong></td>
<td style="text-align: center;"><strong>83.0</strong></td>
<td style="text-align: center;"><strong>74.5</strong></td>
<td style="text-align: center;"><strong>67.9</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-4B (Non-thinking)</strong></td>
<td style="text-align: center;"><span><u>7</u>6.0</span></td>
<td style="text-align: center;"><span><u>7</u>7.0</span></td>
<td style="text-align: center;"><span><u>6</u>5.6</span></td>
<td style="text-align: center;"><span><u>6</u>5.6</span></td>
<td style="text-align: center;"><span><u>6</u>5.5</span></td>
<td style="text-align: center;"><span><u>6</u>4.0</span></td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;"><span><u>7</u>4.0</span></td>
<td style="text-align: center;"><span><u>7</u>4.0</span></td>
<td style="text-align: center;">61.0</td>
</tr>
<tr>
<td style="text-align: left;">Gemma-3-1B-IT</td>
<td style="text-align: center;">36.5</td>
<td style="text-align: center;">36.0</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;">29.1</td>
<td style="text-align: center;">28.8</td>
<td style="text-align: center;">27.3</td>
<td style="text-align: center;">28.0</td>
<td style="text-align: center;">32.7</td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;">30.9</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2.5-1.5B-Instruct</td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">43.0</td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;">28.6</td>
<td style="text-align: center;">29.7</td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">42.0</td>
<td style="text-align: center;">36.0</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-1.7B (Thinking)</strong></td>
<td style="text-align: center;"><strong>69.7</strong></td>
<td style="text-align: center;"><strong>66.0</strong></td>
<td style="text-align: center;"><strong>59.4</strong></td>
<td style="text-align: center;"><strong>58.6</strong></td>
<td style="text-align: center;"><strong>52.8</strong></td>
<td style="text-align: center;"><strong>57.8</strong></td>
<td style="text-align: center;"><strong>53.5</strong></td>
<td style="text-align: center;"><strong>70.3</strong></td>
<td style="text-align: center;"><strong>63.5</strong></td>
<td style="text-align: center;"><strong>53.4</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Qwen3-1.7B (Non-thinking)</strong></td>
<td style="text-align: center;"><span><u>5</u>8.8</span></td>
<td style="text-align: center;"><span><u>6</u>2.7</span></td>
<td style="text-align: center;"><span><u>5</u>0.8</span></td>
<td style="text-align: center;"><span><u>5</u>3.0</span></td>
<td style="text-align: center;"><span><u>4</u>3.3</span></td>
<td style="text-align: center;"><span><u>4</u>8.0</span></td>
<td style="text-align: center;"><span><u>4</u>6.0</span></td>
<td style="text-align: center;"><span><u>5</u>4.3</span></td>
<td style="text-align: center;"><span><u>5</u>4.0</span></td>
<td style="text-align: center;"><span><u>4</u>3.9</span></td>
</tr>
</tbody>
</table>

## References

[1] Marah Abdin, Jyoti Aneja, Harkirat Behl, Sébastien Bubeck, Ronen Eldan, Suriya Gunasekar, Michael Harrison, Russell J Hewett, Mojan Javaheripi, Piero Kauffmann, et al. Phi-4 technical report. *arXiv preprint arXiv:2412.08905*, 2024.

[2] AIME. problems and solutions, 2025. URL <https://artofproblemsolving.com/wiki/index.php/AIME_Problems_and_Solutions>.

[3] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. : Training generalized multi-query Transformer models from multi-head checkpoints. In *EMNLP*, pp. 4895–4901. Association for Computational Linguistics, 2023.

[4] Chenxin An, Fei Huang, Jun Zhang, Shansan Gong, Xipeng Qiu, Chang Zhou, and Lingpeng Kong. Training-free long-context scaling of large language models. *CoRR*, abs/2402.17463, 2024.

[5] Anthropic. Claude 3.7 Sonnet, 2025. URL <https://www.anthropic.com/news/claude-3-7-sonnet>.

[6] Jacob Austin, Augustus Odena, Maxwell I. Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie J. Cai, Michael Terry, Quoc V. Le, and Charles Sutton. Program synthesis with large language models. *CoRR*, abs/2108.07732, 2021.

[7] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, Binyuan Hui, Luo Ji, Mei Li, Junyang Lin, Runji Lin, Dayiheng Liu, Gao Liu, Chengqiang Lu, Keming Lu, Jianxin Ma, Rui Men, Xingzhang Ren, Xuancheng Ren, Chuanqi Tan, Sinan Tan, Jianhong Tu, Peng Wang, Shijie Wang, Wei Wang, Shengguang Wu, Benfeng Xu, Jin Xu, An Yang, Hao Yang, Jian Yang, Shusheng Yang, Yang Yao, Bowen Yu, Hongyi Yuan, Zheng Yuan, Jianwei Zhang, Xingxuan Zhang, Yichang Zhang, Zhenru Zhang, Chang Zhou, Jingren Zhou, Xiaohuan Zhou, and Tianhang Zhu. Qwen technical report. *CoRR*, abs/2309.16609, 2023.

[8] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. technical report. *arXiv preprint arXiv:2502.13923*, 2025.

[9] Lucas Bandarkar, Davis Liang, Benjamin Muller, Mikel Artetxe, Satya Narayan Shukla, Donald Husa, Naman Goyal, Abhinandan Krishnan, Luke Zettlemoyer, and Madian Khabsa. The Belebele benchmark: A parallel reading comprehension dataset in 122 language variants. *CoRR*, abs/2308.16884, 2023.

[10] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. In *NeurIPS*, 2020.

[11] Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q. Feldman, Arjun Guha, Michael Greenberg, and Abhinav Jangda. : A scalable and polyglot approach to benchmarking neural code generation. *IEEE Trans. Software Eng.*, 49 (7): 3675–3691, 2023.

[12] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Pondé de Oliveira Pinto, Jared Kaplan, Harrison Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Joshua Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code. *CoRR*, abs/2107.03374, 2021.

[13] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. *CoRR*, abs/2110.14168, 2021.

[14] Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, Xingkai Yu, Y. Wu, Zhenda Xie, Y. K. Li, Panpan Huang, Fuli Luo, Chong Ruan, Zhifang Sui, and Wenfeng Liang. : Towards ultimate expert specialization in mixture-of-experts language models. *CoRR*, abs/2401.06066, 2024.

[15] Yann N. Dauphin, Angela Fan, Michael Auli, and David Grangier. Language modeling with gated convolutional networks. In *ICML*, volume 70 of *Proceedings of Machine Learning Research*, pp. 933–941. PMLR, 2017.

[16] Google DeepMind. Gemini 2.5, 2025. URL <https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/>.

[17] Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Peter Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, Rodolphe Jenatton, Lucas Beyer, Michael Tschannen, Anurag Arnab, Xiao Wang, Carlos Riquelme Ruiz, Matthias Minderer, Joan Puigcerver, Utku Evci, Manoj Kumar, Sjoerd van Steenkiste, Gamaleldin Fathy Elsayed, Aravindh Mahendran, Fisher Yu, Avital Oliver, Fantine Huot, Jasmijn Bastings, Mark Collier, Alexey A. Gritsenko, Vighnesh Birodkar, Cristina Nader Vasconcelos, Yi Tay, Thomas Mensink, Alexander Kolesnikov, Filip Pavetic, Dustin Tran, Thomas Kipf, Mario Lucic, Xiaohua Zhai, Daniel Keysers, Jeremiah J. Harmsen, and Neil Houlsby. Scaling vision transformers to 22 billion parameters. In *ICML*, volume 202 of *Proceedings of Machine Learning Research*, pp. 7480–7512. PMLR, 2023.

[18] Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, King Zhu, Minghao Liu, Yiming Liang, Xiaolong Jin, Zhenlin Wei, et al. : Scaling LLM evaluation across 285 graduate disciplines. *arXiv preprint arXiv:2502.14739*, 2025.

[19] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, Arun Rao, Aston Zhang, Aurélien Rodriguez, Austen Gregerson, Ava Spataru, Baptiste Rozière, Bethany Biron, Binh Tang, Bobbie Chern, Charlotte Caucheteux, Chaya Nayak, Chloe Bi, Chris Marra, Chris McConnell, Christian Keller, Christophe Touret, Chunyang Wu, Corinne Wong, Cristian Canton Ferrer, Cyrus Nikolaidis, Damien Allonsius, Daniel Song, Danielle Pintz, Danny Livshits, David Esiobu, Dhruv Choudhary, Dhruv Mahajan, Diego Garcia-Olano, Diego Perino, Dieuwke Hupkes, Egor Lakomkin, Ehab AlBadawy, Elina Lobanova, Emily Dinan, Eric Michael Smith, Filip Radenovic, Frank Zhang, Gabriel Synnaeve, Gabrielle Lee, Georgia Lewis Anderson, Graeme Nail, Grégoire Mialon, Guan Pang, Guillem Cucurell, Hailey Nguyen, Hannah Korevaar, Hu Xu, Hugo Touvron, Iliyan Zarov, Imanol Arrieta Ibarra, Isabel M. Kloumann, Ishan Misra, Ivan Evtimov, Jade Copet, Jaewon Lee, Jan Geffert, Jana Vranes, Jason Park, Jay Mahadeokar, Jeet Shah, Jelmer van der Linde, Jennifer Billock, Jenny Hong, Jenya Lee, Jeremy Fu, Jianfeng Chi, Jianyu Huang, Jiawen Liu, Jie Wang, Jiecao Yu, Joanna Bitton, Joe Spisak, Jongsoo Park, Joseph Rocca, Joshua Johnstun, Joshua Saxe, Junteng Jia, Kalyan Vasuden Alwala, Kartikeya Upasani, Kate Plawiak, Ke Li, Kenneth Heafield, Kevin Stone, and et al. The Llama 3 herd of models. *CoRR*, abs/2407.21783, 2024.

[20] Simin Fan, Matteo Pagliardini, and Martin Jaggi. : Domain reweighting with generalization estimation. *arXiv preprint arXiv:2310.15393*, 2023.

[21] Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, Xiaotang Du, Mohammad Reza Ghasemi Madani, et al. Are we done with MMLU? *CoRR*, abs/2406.04127, 2024.

[22] Alex Gu, Baptiste Rozière, Hugh Leather, Armando Solar-Lezama, Gabriel Synnaeve, and Sida I. Wang. : A benchmark for code reasoning, understanding and execution. *arXiv preprint arXiv:2401.03065*, 2024.

[23] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. : Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

[24] Yun He, Di Jin, Chaoqi Wang, Chloe Bi, Karishma Mandyam, Hejia Zhang, Chen Zhu, Ning Li, Tengyu Xu, Hongjiang Lv, et al. : Benchmarking LLMs on multi-turn and multilingual instructions following. *arXiv preprint arXiv:2410.15553*, 2024.

[25] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *ICLR*. OpenReview.net, 2021.

[26] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In *NeurIPS Datasets and Benchmarks*, 2021.

[27] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. : What’s the real context size of your long-context language models? *CoRR*, abs/2404.06654, 2024.

[28] Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv, Yikai Zhang, Jiayi Lei, Yao Fu, Maosong Sun, and Junxian He. : A multi-level multi-discipline chinese evaluation suite for foundation models. In *NeurIPS*, 2023.

[29] Binyuan Hui, Jian Yang, Zeyu Cui, Jiaxi Yang, Dayiheng Liu, Lei Zhang, Tianyu Liu, Jiajun Zhang, Bowen Yu, Keming Lu, et al. technical report. *CoRR*, abs/2409.12186, 2024.

[30] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. : Holistic and contamination free evaluation of large language models for code. *CoRR*, abs/2403.07974, 2024.

[31] Zixuan Jiang, Jiaqi Gu, Hanqing Zhu, and David Z. Pan. and Pre-CRMSNorm Transformers: Equivalent and efficient pre-LN Transformers. *CoRR*, abs/2305.14858, 2023.

[32] Nathan Lambert, Jacob Morrison, Valentina Pyatkin, Shengyi Huang, Hamish Ivison, Faeze Brahman, Lester James V. Miranda, Alisa Liu, Nouha Dziri, Shane Lyu, Yuling Gu, Saumya Malik, Victoria Graf, Jena D. Hwang, Jiangjiang Yang, Ronan Le Bras, Oyvind Tafjord, Chris Wilhelm, Luca Soldaini, Noah A. Smith, Yizhong Wang, Pradeep Dasigi, and Hannaneh Hajishirzi. Tülu 3: Pushing frontiers in open language model post-training. *CoRR*, abs/2411.15124, 2024.

[33] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-Hard and BenchBuilder pipeline. *CoRR*, abs/2406.11939, 2024.

[34] Hunter Lightman, Vineet Kosaraju, Yura Burda, Harri Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. *CoRR*, abs/2305.20050, 2023.

[35] Bill Yuchen Lin, Ronan Le Bras, Kyle Richardson, Ashish Sabharwal, Radha Poovendran, Peter Clark, and Yejin Choi. : On the scaling limits of LLMs for logical reasoning. *CoRR*, abs/2502.01100, 2025.

[36] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. technical report. *arXiv preprint arXiv:2412.19437*, 2024.

[37] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by ChatGPT really correct? Rigorous evaluation of large language models for code generation. In *NeurIPS*, 2023.

[38] Qian Liu, Xiaosen Zheng, Niklas Muennighoff, Guangtao Zeng, Longxu Dou, Tianyu Pang, Jing Jiang, and Min Lin. : Data mixture as regression for language model pre-training. *arXiv preprint arXiv:2407.01492*, 2024.

[39] Xiao Liu, Xuanyu Lei, Shengyuan Wang, Yue Huang, Zhuoer Feng, Bosi Wen, Jiale Cheng, Pei Ke, Yifan Xu, Weng Lam Tam, Xiaohan Zhang, Lichao Sun, Hongning Wang, Jing Zhang, Minlie Huang, Yuxiao Dong, and Jie Tang. : Benchmarking Chinese alignment of large language models. *CoRR*, abs/2311.18743, 2023.

[40] Meta-AI. The Llama 4 herd: The beginning of a new era of natively multimodal AI innovation, 2025. URL <https://ai.meta.com/blog/llama-4-multimodal-intelligence/>.

[41] OpenAI. Hello GPT-4o, 2024. URL <https://openai.com/index/hello-gpt-4o/>.

[42] OpenAI. Multilingual massive multitask language understanding, 2024. URL <https://huggingface.co/datasets/openai/MMMLU>.

[43] OpenAI. Learning to reason with LLMs, 2024. URL <https://openai.com/index/learning-to-reason-with-llms/>.

[44] OpenAI. Introducing openai o3 and o4-mini, 2025. URL <https://openai.com/index/introducing-o3-and-o4-mini/>.

[45] Samuel J. Paech. Creative writing v3, 2024. URL <https://eqbench.com/creative_writing.html>.

[46] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, and Enrico Shippole. : Efficient context window extension of large language models. *CoRR*, abs/2309.00071, 2023.

[47] Zihan Qiu, Zeyu Huang, Bo Zheng, Kaiyue Wen, Zekun Wang, Rui Men, Ivan Titov, Dayiheng Liu, Jingren Zhou, and Junyang Lin. Demons in the detail: On implementing load balancing loss for training specialized mixture-of-expert models. *CoRR*, abs/2501.11873, 2025.

[48] Shanghaoran Quan, Jiaxi Yang, Bowen Yu, Bo Zheng, Dayiheng Liu, An Yang, Xuancheng Ren, Bofei Gao, Yibo Miao, Yunlong Feng, Zekun Wang, Jian Yang, Zeyu Cui, Yang Fan, Yichang Zhang, Binyuan Hui, and Junyang Lin. : Benchmarking competition-level code generation of LLMs with human-comparable Elo ratings. *CoRR*, abs/2501.01257, 2025.

[49] Qwen Team. : Reflect deeply on the boundaries of the unknown, November 2024. URL <https://qwenlm.github.io/blog/qwq-32b-preview/>.

[50] Qwen Team. : Embracing the power of reinforcement learning, March 2025. URL <https://qwenlm.github.io/blog/qwq-32b/>.

[51] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. : A graduate-level Google-proof Q&A benchmark. *CoRR*, abs/2311.12022, 2023.

[52] Angelika Romanou, Negar Foroutan, Anna Sotnikova, Zeming Chen, Sree Harsha Nelaturu, Shivalika Singh, Rishabh Maheshwary, Micol Altomare, Mohamed A. Haggag, Snegha A, Alfonso Amayuelas, Azril Hafizi Amirudin, Viraat Aryabumi, Danylo Boiko, Michael Chang, Jenny Chim, Gal Cohen, Aditya Kumar Dalmia, Abraham Diress, Sharad Duwal, Daniil Dzenhaliou, Daniel Fernando Erazo Florez, Fabian Farestam, Joseph Marvin Imperial, Shayekh Bin Islam, Perttu Isotalo, Maral Jabbarishiviari, Börje F. Karlsson, Eldar Khalilov, Christopher Klamm, Fajri Koto, Dominik Krzeminski, Gabriel Adriano de Melo, Syrielle Montariol, Yiyang Nan, Joel Niklaus, Jekaterina Novikova, Johan Samir Obando Ceron, Debjit Paul, Esther Ploeger, Jebish Purbey, Swati Rajwal, Selvan Sunitha Ravi, Sara Rydell, Roshan Santhosh, Drishti Sharma, Marjana Prifti Skenduli, Arshia Soltani Moakhar, Bardia Soltani Moakhar, Ran Tamir, Ayush Kumar Tarun, Azmine Toushik Wasi, Thenuka Ovin Weerasinghe, Serhan Yilmaz, Mike Zhang, Imanol Schlag, Marzieh Fadaee, Sara Hooker, and Antoine Bosselut. evaluating multilingual language understanding with regional knowledge. *CoRR*, abs/2411.19799, 2024.

[53] Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. In *ACL (1)*. The Association for Computer Linguistics, 2016.

[54] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. : Pushing the limits of mathematical reasoning in open language models. *CoRR*, abs/2402.03300, 2024.

[55] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners. In *ICLR*. OpenReview.net, 2023.

[56] Guijin Son, Jiwoo Hong, Hyunwoo Ko, and James Thorne. Linguistic generalizability of test-time scaling in mathematical reasoning. *CoRR*, abs/2502.17407, 2025.

[57] Jianlin Su, Murtadha H. M. Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced Transformer with rotary position embedding. *Neurocomputing*, 568: 127063, 2024.

[58] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. Challenging BIG-Bench tasks and whether chain-of-thought can solve them. In *ACL (Findings)*, pp. 13003–13051. Association for Computational Linguistics, 2023.

[59] Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, et al. Gemma 3 technical report. *arXiv preprint arXiv:2503.19786*, 2025.

[60] Changhan Wang, Kyunghyun Cho, and Jiatao Gu. Neural machine translation with byte-level subwords. In *AAAI*, pp. 9154–9160. AAAI Press, 2020.

[61] Yiming Wang, Pei Zhang, Jialong Tang, Haoran Wei, Baosong Yang, Rui Wang, Chenshu Sun, Feitong Sun, Jiran Zhang, Junxuan Wu, Qiqian Cang, Yichang Zhang, Fei Huang, Junyang Lin, Fei Huang, and Jingren Zhou. : Evaluating mathematical reasoning in multilingual contexts, 2025.

[62] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. : A more robust and challenging multi-task language understanding benchmark. *CoRR*, abs/2406.01574, 2024.

[63] Colin White, Samuel Dooley, Manley Roberts, Arka Pal, Benjamin Feuer, Siddhartha Jain, Ravid Shwartz-Ziv, Neel Jain, Khalid Saifullah, Siddartha Naidu, Chinmay Hegde, Yann LeCun, Tom Goldstein, Willie Neiswanger, and Micah Goldblum. : A challenging, contamination-free LLM benchmark. *CoRR*, abs/2406.19314, 2024.

[64] Yuning Wu, Jiahao Mei, Ming Yan, Chenliang Li, Shaopeng Lai, Yuran Ren, Zijia Wang, Ji Zhang, Mengyue Wu, Qin Jin, and Fei Huang. : A comprehensive benchmark for generative writing. *CoRR*, abs/2503.05244, 2025.

[65] xAI. Grok 3 beta — the age of reasoning agents, 2025. URL <https://x.ai/news/grok-3>.

[66] Sang Michael Xie, Hieu Pham, Xuanyi Dong, Nan Du, Hanxiao Liu, Yifeng Lu, Percy S Liang, Quoc V Le, Tengyu Ma, and Adams Wei Yu. Doremi: Optimizing data mixtures speeds up language model pretraining. *Advances in Neural Information Processing Systems*, 36: 69798–69818, 2023.

[67] Wenhan Xiong, Jingyu Liu, Igor Molybog, Hejia Zhang, Prajjwal Bhargava, Rui Hou, Louis Martin, Rashi Rungta, Karthik Abinav Sankararaman, Barlas Oguz, Madian Khabsa, Han Fang, Yashar Mehdad, Sharan Narang, Kshitiz Malik, Angela Fan, Shruti Bhosale, Sergey Edunov, Mike Lewis, Sinong Wang, and Hao Ma. Effective long-context scaling of foundation models. *CoRR*, abs/2309.16039, 2023.

[68] Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. Berkeley function calling leaderboard. <https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html>, 2024.

[69] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jialong Tang, Jialin Wang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Ma, Jianxin Yang, Jin Xu, Jingren Zhou, Jinze Bai, Jinzheng He, Junyang Lin, Kai Dang, Keming Lu, Keqin Chen, Kexin Yang, Mei Li, Mingfeng Xue, Na Ni, Pei Zhang, Peng Wang, Ru Peng, Rui Men, Ruize Gao, Runji Lin, Shijie Wang, Shuai Bai, Sinan Tan, Tianhang Zhu, Tianhao Li, Tianyu Liu, Wenbin Ge, Xiaodong Deng, Xiaohuan Zhou, Xingzhang Ren, Xinyu Zhang, Xipin Wei, Xuancheng Ren, Xuejing Liu, Yang Fan, Yang Yao, Yichang Zhang, Yu Wan, Yunfei Chu, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zhifang Guo, and Zhihao Fan. Qwen2 technical report. *CoRR*, abs/2407.10671, 2024.

[70] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

[71] An Yang, Beichen Zhang, Binyuan Hui, Bofei Gao, Bowen Yu, Chengpeng Li, Dayiheng Liu, Jianhong Tu, Jingren Zhou, Junyang Lin, et al. technical report: Toward mathematical expert model via self-improvement. *CoRR*, abs/2409.12122, 2024.

[72] Yidan Zhang, Boyi Deng, Yu Wan, Baosong Yang, Haoran Wei, Fei Huang, Bowen Yu, Junyang Lin, and Jingren Zhou. : A parallel multilingual multitask benchmark for consistent evaluation of LLMs. *CoRR*, abs/2411.09116, 2024.

[73] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. *CoRR*, abs/2311.07911, 2023.

[74] Qin Zhu, Fei Huang, Runyu Peng, Keming Lu, Bowen Yu, Qinyuan Cheng, Xipeng Qiu, Xuanjing Huang, and Junyang Lin. : Automated generation of logic puzzles for evaluating reasoning abilities of large language models. *CoRR*, abs/2502.16906, 2025.

[^1]: <https://huggingface.co/Qwen/Qwen3-32B/blob/main/tokenizer_config.json>
