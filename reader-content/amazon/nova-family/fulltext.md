---
id: amazon:nova-family
title: The Amazon Nova Family of Models: Technical Report and Model Card
source_url: https://www.amazon.science/publications/the-amazon-nova-family-of-models-technical-report-and-model-card
source_sha256: 52091131f581fffc952b1b528c05603b1ecdd61578e4cf4235ba55cda375adbb
ocr_sha256: ae52b2234147b79cc69c9ec61915df53446cc85dcd7cfe142d6853305fb6b970
---

# The Amazon Nova Family of Models: Technical Report and Model Card

Amazon Artificial General Intelligence

![](images/ddd7d2bd35c1ea1f421c91c6e91e4f7e8156154625f08a185da304e2f2813047.webp)  
Figure 1: The Amazon Nova family of models

## Abstract

We present Amazon Nova, a new generation of state-of-the-art foundation models that deliver frontier intelligence and industry-leading price performance. Amazon Nova Pro is a highly-capable multimodal model with the best combination of accuracy, speed, and cost for a wide range of tasks. Amazon Nova Lite is a low-cost multimodal model that is lightning fast for processing images, video, documents and text. Amazon Nova Micro is a text-only model that delivers our lowest-latency responses at very low cost. Amazon Nova Canvas is an image generation model that creates professional grade images with rich customization controls. Amazon Nova Reel is a video generation model offering high-quality outputs, customization, and motion control. Our models were built responsibly and with a commitment to customer trust, security, and reliability. We report benchmarking results for core capabilities, agentic performance, long context, functional adaptation, runtime performance, and human evaluation.

## Contents

1 Introduction
1.1 Amazon Nova Pro, Lite, and Micro ..... 3
1.2 Amazon Nova Canvas and Reel ..... 3

2 Amazon Nova Pro, Lite, and Micro Evaluations
2.1 Core capability public benchmarks ..... 5
2.1.1 Core capability text benchmarks and results ..... 5
2.1.2 Core capability multimodal benchmarks and results ..... 7
2.2 Agentic workflows ..... 8
2.2.1 Agentic text benchmarks and results ..... 9
2.2.2 Agentic multimodal benchmarks and results ..... 9
2.3 Long context ..... 10
2.4 Functional expertise ..... 11
2.4.1 Software engineering ..... 12
2.4.2 Financial analysis ..... 12
2.4.3 Retrieval augmented generation ..... 12
2.5 Runtime performance ..... 13

3 Amazon Nova Canvas Evaluation
3.1 Automated metrics ..... 15
3.2 Human evaluation ..... 15

4 Amazon Nova Reel Evaluation
4.1 Human evaluation metrics ..... 16
4.2 Dataset ..... 16
4.3 Implementation details & results ..... 17

5 Responsible AI
5.1 Defining our RAI objectives ..... 17
5.2 Ensuring adherence to RAI objectives ..... 18
5.3 RAI Evaluation ..... 19
5.4 Red Teaming ..... 19
5.4.1 Internal Red Teaming ..... 19
5.4.2 External Red Teaming ..... 20
5.4.3 Automated Red Teaming ..... 21

6 Training Infrastructure
A Amazon Nova Canvas Capabilities
B Prompts and Scoring
C Qualitative examples of multimodal intelligence
D Correspondence and Contributors

## 1 Introduction

This document introduces Amazon Nova, a new generation of state-of-the-art foundation models that deliver frontier intelligence and industry-leading price performance.

### 1.1 Amazon Nova Pro, Lite, and Micro

Key capabilities of Amazon Nova Pro, Lite, and Micro include:

\- Frontier intelligence: Amazon Nova models possess frontier intelligence, enabling them to understand and process complex language tasks with state-of-the-art accuracy. Amazon Nova Micro sets new standards in its intelligence tier in several text benchmarks such as Language Understanding (MMLU), Deep Reasoning (GPQA), Mathematics (MATH), and Multi-step Reasoning (Big-Bench Hard). Our multimodal models, Amazon Nova Pro and Lite, take text, images, documents, and video as input and generate text as output. These models set standards in several benchmarks such as Video Captioning (VATEX), Visual QA (TextVQA), Function Calling (BFCL), and multimodal agentic benchmarks (GroundUI-1K, VisualWebBench, Mind2Web) in their respective intelligence tiers. These models are the first to offer video understanding capabilities on Amazon Bedrock, enabling deeper insights from multimedia content.

\- Speed: Amazon Nova has been designed for fast inference, with Amazon Micro, Lite, and Pro each being one of the fastest models in their respective intelligence tiers.

\- Agentic Workflows: Amazon Nova Pro, Lite, and Micro can power AI agents capable of breaking down and executing multi-step tasks. These models are integrated with Bedrock Knowledge Bases and they excel at retrieval-augmented generation (RAG) to ensure the best accuracy by grounding their responses to the developer's data.

\- Customizability: Developers can fine-tune these models with multimodal data (Pro and Lite) or text data (Pro, Lite, and Micro), providing the flexibility to achieve desired accuracy, latency, and cost. Developers can also run self-service Custom Fine-Tuning (CFT) and distillation of larger models to smaller ones via Bedrock APIs.

\- Price-Performance: Each model was optimized to deliver exceptional price-performance value, offering state-of-the-art performance on key benchmarks at low cost.

Amazon Nova Pro, Lite, and Micro are based on the Transformer architecture $[74]$. Each model went through a series of training processes that began with pretraining using a mixture of large amounts of multilingual and multimodal data. Our models were trained on data from a variety of sources, including licensed data, proprietary data, open source datasets, and publicly available data where appropriate. We curated data from over 200 languages, with particular emphasis on Arabic, Dutch, English, French, German, Hebrew, Hindi, Italian, Japanese, Korean, Portuguese, Russian, Simplified Chinese, Spanish, and Turkish. After pretraining, models iteratively went through a series of fine-tuning stages, including Supervised Fine-Tuning (SFT) on instruction-demonstration pairs (including multimodal ones) and reward model (RM) training from human preference data $[59]$. Finally, the models learned from human preferences via methods like Direct Preference Optimization (DPO) $[62]$ and Proximal Policy Optimization (PPO) $[68]$ to ensure that the final models are aligned with human preferences in both quality and responsibility.

### 1.2 Amazon Nova Canvas and Reel

Amazon Nova Canvas and Amazon Nova Reel are designed to create realistic multimodal content, including images and videos, for a wide range of applications such as advertising, marketing, and entertainment.

Amazon Nova Canvas offers the following functionalities, with more details provided in Appendix A:

\- Text-to-image generation: Amazon Nova Canvas can generate images with various resolutions (from 512 up to 2K horizontal resolution) and aspect ratios (any aspect ratio between 1:4 and 4:1 with a maximum of 4.2M pixels). Customers can provide reference images to guide the model to generate outputs in a specific style or color palette, or to generate variations of an image.

\- Image editing: Amazon Nova Canvas allows precise image editing operations like inpainting and outpainting through natural language mask prompts. These mask prompts describe the specific area of the input image that needs to be repainted. The user can also easily change a background with the background removal feature, leaving the subject of the image unchanged.

Amazon Nova Reel offers the following functionalities:

\- Generate videos from a text prompt: Amazon Nova Reel can generate high-quality videos of 6-second duration (720p resolution at 24 frames per second) from a text prompt.

\- Generate videos from a reference image and a prompt: Amazon Nova Reel brings images to motion and generates videos that are guided by the input image and a text prompt.

\- Camera motion control using a text prompt: With camera motion control in Amazon Nova Reel, the user can guide camera motion with text prompts like “zoom” and “dolly forward” to get the exact visual needed for each video. Amazon Nova Reel supports more than 20 camera motions. For more details, please refer to our prompting guide $^{1}$.

$^{1}$ https://docs.aws.amazon.com/nova/latest/userguide

Amazon Nova Canvas and Reel are latent diffusion models $[61]$ where a Variational AutoEncoder (VAE) $[41]$ maps the image or video frames to latent variables on which the diffusion process happens. A text encoder tokenizes input text prompts into tokens which are then passed to the diffusion model as a conditioning signal. At inference time, a latent variable is initialized with random noise sampled from a Gaussian distribution, which is then denoised by the trained diffusion model iteratively into a clean latent variable. The clean latent variable is decoded back to images or video frames by the decoder of the VAE. Both models underwent a two-phased approach of pretraining and fine-tuning. Pretraining data were sourced from a variety of sources, including licensed data, proprietary data, open source datasets, and publicly available data where appropriate. Our highly scalable data filtering, deduplication, and enrichment pipelines were based on AWS EMR $[2]$ and AWS Batch $[1]$, as well as other AWS services.

## 2 Amazon Nova Pro, Lite, and Micro Evaluations

In this section, we report benchmarking results for Amazon Nova models and for select publicly-available models, including by citing existing public results and by measuring their performance. $^{2}$

$^{2}$ Results measured internally by Amazon for evaluation purposes after Amazon Nova models completed training using (i) the Bedrock API for Claude and Meta models or (ii) the OpenAI API or Gemini API, as applicable. In cases for which the result is a simple average of binary scores, we assume a Gaussian distribution for the sample and approximate the 95% confidence interval as:

$$
C I (S) = 1. 9 6 \times \sqrt {\frac {S \times (1 - S)}{N}}\tag{1}
$$

where CI is the 95% confidence interval, S is the measured score for the benchmark, and N is the sample size [48, 45].

### 2.1 Core capability public benchmarks

We evaluate Amazon Nova models on a suite of automated public benchmarks to assess core capabilities, including for both text-only (Section 2.1.1) and multimodal (Section 2.1.2) use cases.

#### 2.1.1 Core capability text benchmarks and results

We evaluate select core capabilities of Amazon Nova models on a variety of public text-only benchmarks, spanning general knowledge, reasoning, language understanding, multilinguality, and instruction following.

The following list briefly describes our selected text-only benchmarks. The prompts used for evaluation of each benchmark are summarized in Appendix B.1.

\- MMLU [36]: Massive Multitask Language Understanding (MMLU) is a multiple-choice question answering benchmark that covers 57 subject areas across STEM, humanities, and social sciences. Subjects include law, physics, mathematics, computer science, history, and more. The difficulty levels vary from elementary level to advanced professional level, focusing on both world knowledge and problem solving abilities. We use 0-shot Chain-of-Thought (CoT) [79] for prompting and report the macro average exact match accuracy across all subjects.

\- ARC-C [22]: The AI2's Reasoning Challenge (ARC) is a multiple-choice question-answering dataset, which contains science questions from grade 3 to grade 9 exams. We use 0-shot CoT for prompting and report exact match accuracy.

\- DROP [26]: Discrete Reasoning Over Paragraphs (DROP) is a crowdsourced reading comprehension dataset that requires reasoning and operating over multiple input positions from the reference text. We use 0-shot CoT for prompting and report f1 score.

\- GPQA [64]: Graduate-level Google-Proof Question and Answering (GPQA) is a challenging and high-quality multiple-choice question answering benchmark written by domain experts who have or are pursuing PhDs in biology, physics, and chemistry. We use 0-shot CoT for prompting and report exact match accuracy on the main set.

\- MATH [37]: MATH is a mathematics problem solving benchmark, consisting of problems from mathematics competitions including the American Mathematics Competitions (AMC 10 and AMC 12), the American Invitational Mathematics Examination (AIME) and more. We use 0-shot CoT for prompting and report the exact match accuracy on the MATH5k set.

\- GSM8K [23]: Grade School Math 8K (GSM8K) is a math benchmark consisting of 8,500 high-quality and diverse grade school math problems. The benchmark tests basic mathematical problem solving capabilities, requiring multi-step reasoning. We use 0-shot CoT for prompting and report the exact match accuracy on the test set containing 1,319 samples.

\- IFEval [89]: IFeval is an instruction-following benchmark, which evaluates a model's capability of following “verifiable instructions” such as “mention the keyword of AI at least 3 times”. The dataset contains 25 types of verifiable instructions and in total 541 prompts, where each prompt contains one or more verifiable instructions in natural language. We report the instruction-level accuracy under loose constraints.

\- BBH [72]: Big Bench Hard (BBH) is a diverse benchmark consisting of an aggregate of 23 diverse subjects that cover algorithmic and NLP tasks ranging from casual logic tasks to word sorting and movie recommendations. The tasks are both multiple choice and open generation tasks. We report the macro average exact match accuracy across the subjects.

<table><tr><td></td><td>tok/sec</td><td>MMLU accuracy</td><td>ARC-C accuracy</td><td>DROP F1-score</td><td>GPQA accuracy</td><td>MATH accuracy</td><td>GSM8k accuracy</td><td>IFEval instruction-level loose accuracy</td><td>BBH accuracy</td></tr><tr><td>Nova Pro</td><td>100</td><td>85.9</td><td>94.8 ±1.3</td><td>85.4 ±0.7</td><td>46.9 ±4.6</td><td>76.6 ±1.2</td><td>94.8 ±1.2</td><td>92.1 ±1.8</td><td>86.9</td></tr><tr><td>Nova Lite</td><td>157</td><td>80.5</td><td>92.4 ±1.5</td><td>80.2 ±0.8</td><td>42.0 ±4.6</td><td>73.3 ±1.2</td><td>94.5 ±1.2</td><td>89.7 ±2.1</td><td>82.4</td></tr><tr><td rowspan="2">Nova Micro</td><td rowspan="2">210</td><td>77.6</td><td>90.2 ±1.7</td><td>79.3 ±0.8</td><td>40.0 ±4.5</td><td>69.3 ±1.3</td><td>92.3 ±1.4</td><td>87.2 ±2.3</td><td>79.5</td></tr><tr><td>0-shot CoT</td><td>0-shot</td><td>6-shot CoT</td><td>0-shot CoT</td><td>0-shot CoT</td><td>0-shot CoT</td><td>0-shot</td><td>3-shot CoT</td></tr><tr><td>Claude 3.5 Sonnet (Oct)</td><td>57</td><td>89.3</td><td> $96.3^M$  ±1.1</td><td>88.3 ±0.6</td><td> $58.0^M$  ±4.6</td><td>78.3 ±1.1</td><td> $96.5^M$  ±1.0</td><td> $90.2^*$  ±2.0</td><td>93.2</td></tr><tr><td rowspan="2">Claude 3.5 Haiku</td><td rowspan="2">64</td><td>80.3</td><td> $90.9^M$  ±1.6</td><td>83.1 ±0.8</td><td> $37.5^M$  ±4.5</td><td>69.4 ±1.3</td><td> $93.8^M$  ±1.3</td><td> $85.9^*$  ±2.4</td><td>86.6</td></tr><tr><td>0-shot CoT</td><td>25-shot</td><td>3-shot</td><td>0-shot CoT</td><td>0-shot CoT</td><td>0-shot CoT</td><td>0-shot</td><td>3-shot CoT</td></tr><tr><td>Gemini 1.5 Pro (002)</td><td>58</td><td>85.9</td><td> $95.4^M$  ±1.2</td><td>74.9 ±0.9</td><td> $55.1^M$  ±4.6</td><td>86.5 ±0.9</td><td>90.8 ±1.6</td><td> $91.7^M$  ±1.9</td><td>89.2</td></tr><tr><td>Gemini 1.5 Flash (002)</td><td>190</td><td>78.9</td><td> $94.3^M$  ±1.3</td><td>78.4 ±0.8</td><td> $45.1^M$  ±4.6</td><td>77.9 ±1.2</td><td>86.2 ±1.9</td><td> $91.6^M$  ±1.9</td><td>85.5</td></tr><tr><td rowspan="2">Gemini 1.5 Flash 8B (001)</td><td rowspan="2">283</td><td>68.1</td><td> $88.7^M$  ±1.8</td><td> $68.1^M$  ±0.9</td><td> $33.5^M$  ±4.4</td><td>58.7 ±1.4</td><td> $84.5^M$  ±2.0</td><td> $86.1^M$  ±2.3</td><td>69.5</td></tr><tr><td>5-shot</td><td>25-shot</td><td>3-shot</td><td>0-shot</td><td>4-shot</td><td>11-shot</td><td>0-shot</td><td>3-shot</td></tr><tr><td>GPT-4o</td><td>163</td><td>88.7</td><td> $96.2^M$  ±1.1</td><td>83.4 ±0.7</td><td> $48.4^M$  ±4.6</td><td>76.6 ±1.2</td><td> $92.6^M$  ±1.4</td><td> $89.8^M$  ±2.1</td><td> $83.0^M$ </td></tr><tr><td rowspan="2">GPT-4o Mini</td><td rowspan="2">113</td><td>82.0</td><td> $92.3^M$  ±1.5</td><td>79.7 ±0.8</td><td> $41.7^M$  ±4.6</td><td>70.2 ±1.3</td><td> $86.4^M$  ±1.8</td><td> $87.4^M$  ±2.3</td><td> $81.0^M$ </td></tr><tr><td>0-shot</td><td>25-shot</td><td>3-shot</td><td>0-shot</td><td>0-shot CoT</td><td>0-shot CoT</td><td>0-shot</td><td>3-shot</td></tr><tr><td>Llama 3.2 90B</td><td>40</td><td>86.0</td><td>94.8 ±1.3</td><td>-</td><td>46.7 ±4.6</td><td>68.0 ±1.3</td><td>95.1 ±1.2</td><td> $90.9^M$  ±2.0</td><td>-</td></tr><tr><td>Llama 3.2 11B</td><td>124</td><td>73.0</td><td>83.4 ±2.1</td><td>-</td><td>32.8 ±4.3</td><td>51.9 ±1.4</td><td>84.5 ±2.0</td><td> $85.0^M$  ±2.4</td><td>-</td></tr><tr><td rowspan="2">Llama 3.1 8B</td><td rowspan="2">157</td><td>73.0</td><td>83.4 ±2.1</td><td>-</td><td>30.4 ±4.3</td><td>51.9 ±1.4</td><td>84.5 ±2.0</td><td> $85.0^M$  ±2.4</td><td>-</td></tr><tr><td>0-shot CoT</td><td>25-shot</td><td>-</td><td>0-shot</td><td>0-shot CoT</td><td>8-shot CoT</td><td>-</td><td>-</td></tr></table>

Table 1: Quantitative results on core capability benchmarks (MMLU [36], ARC-C [22], DROP [26], GPQA [64], MATH [37]), GSM8K [23], IFEval [89] and BigBench-Hard (BBH) [72]). Unless otherwise noted, all reference numbers are taken from the original technical reports and websites for Claude models [14, 11], GPT4 models [58, 57], Llama models [45] and Gemini models [32]. Results marked with $m$ were measured by us $^{2}$. Claude numbers for IFEval (taken from [14]) are marked with an asterisk (\*), as the scoring methodology is unspecified in the report. Token generation speed in tokens per second (tok/sec), the inverse of per-token generation latency, is reproduced from Section 2.5.

Table 1 summarizes the quantitative results of Nova models and select public models on the aforementioned benchmarks for core capabilities. When available, we reference the highest publicly-reported numbers for each benchmark from the official technical reports and websites for Claude, Gemini, OpenAI and Llama family of models. Amazon Nova Pro, Lite, and Micro demonstrate strong performance across all benchmarks, showcasing their advanced core intelligence, particularly Amazon Nova Micro and Lite on math, reasoning, and instruction following benchmarks.

We also evaluate the translation capabilities of Nova models. Flores200 $[73, 34, 35]$, or simply Flores, is a machine translation benchmark consisting of translations from 842 distinct web articles, which tests the translation capabilities between English and non-English languages. Sentences are 21 words long on average. We use a 0-shot setup and report the macro average of two metrics, spBleu and COMET22 score $[63]$ across a set of languages (Arabic, German, Spanish, French, Hindi, Italian, Japanese, Korean, Portuguese, Hebrew, Turkish, Simplified Chinese, Russian, Dutch) for translation from and into English. The prompts used for evaluation are summarized in Appendix B.1. Table 2 summarizes our quantitative results on Flores, demonstrating strong multilingual performance on translation for Amazon Nova Pro, Lite, and Micro.

<table><tr><td rowspan="3"></td><td colspan="5">FLORES (0-shot)</td></tr><tr><td colspan="3">en → Set1</td><td colspan="2">Set1 → en</td></tr><tr><td>tok/sec</td><td>spBleu (↑)</td><td>COMET22 (↑)</td><td>spBleu (↑)</td><td>COMET22 (↑)</td></tr><tr><td>Nova Pro</td><td>100</td><td>43.4</td><td>89.1</td><td>44.4</td><td>89.0</td></tr><tr><td>Nova Lite</td><td>157</td><td>41.5</td><td>88.8</td><td>43.1</td><td>88.8</td></tr><tr><td>Nova Micro</td><td>210</td><td>40.2</td><td>88.5</td><td>42.6</td><td>88.7</td></tr><tr><td>Claude 3.5 Sonnet (Oct)</td><td>57</td><td> $42.5^M$ </td><td> $89.4^M$ </td><td> $43.5^M$ </td><td> $89.1^M$ </td></tr><tr><td>Claude 3.5 Haiku</td><td>64</td><td> $40.0^M$ </td><td> $88.5^M$ </td><td> $40.2^M$ </td><td> $88.3^M$ </td></tr><tr><td>Gemini 1.5 Pro (002)</td><td>57</td><td> $43.0^{M*}$ </td><td> $89.1^{M*}$ </td><td> $45.6^{M*}$ </td><td> $89.1^{M*}$ </td></tr><tr><td>Gemini 1.5 Flash (002)</td><td>190</td><td> $40.0^{M*}$ </td><td> $88.5^{M*}$ </td><td> $42.9^{M*}$ </td><td> $88.8^{M*}$ </td></tr><tr><td>Gemini 1.5 Flash 8B (001)</td><td>283</td><td> $38.2^{M*}$ </td><td> $88.0^{M*}$ </td><td> $41.4^{M*}$ </td><td> $88.5^{M*}$ </td></tr><tr><td>GPT-4o</td><td>163</td><td> $43.1^{M*}$ </td><td> $89.2^{M*}$ </td><td> $43.9^{M*}$ </td><td> $89.0^{M*}$ </td></tr><tr><td>GPT-4o Mini</td><td>113</td><td> $41.1^{M*}$ </td><td> $88.7^{M*}$ </td><td> $41.9^{M*}$ </td><td> $88.7^{M*}$ </td></tr><tr><td>Llama 3.2 90B</td><td>40</td><td> $39.7^M$ </td><td> $88.2^M$ </td><td> $43.7^M$ </td><td> $88.5^M$ </td></tr><tr><td>Llama 3.2 11B</td><td>124</td><td> $33.0^M$ </td><td> $85.7^M$ </td><td> $36.3^M$ </td><td> $86.3^M$ </td></tr><tr><td>Llama 3.1 8B</td><td>157</td><td> $32.7^M$ </td><td> $85.5^M$ </td><td> $36.5^M$ </td><td> $86.5^M$ </td></tr></table>

Table 2: Quantitative results on Flores200 [34], a machine translation benchmark. Set1 refers to {de, es, fr, it, pt, ja, ar, hi, ru, nl, tr, he, ko, zh}. Results marked with $m$ were measured by us. $^{2}$. Results marked with an asterisk (\*) were obtained using an alternate prompt which can be found in Appendix B.1 Token generation speed in tokens per second (tok/sec), the inverse of per-token generation latency, is reproduced from Section 2.5.

#### 2.1.2 Core capability multimodal benchmarks and results

In this section we evaluate the multimodal capabilities of Amazon Nova models on a diverse set of public benchmarks. Our selection of multimodal benchmarks aims to probe for various capabilities, including natural image understanding, document understanding with charts and graphs, text understanding, and temporal reasoning in videos. For all benchmarks, we follow the suggested metrics and choice of data split for evaluation. The following list briefly describes the selected benchmarks.

\- MMMU [85]: The Massive Multi-discipline Multimodal Understanding benchmark consists of college-level multiple-choice and open-ended questions from 30 different disciplines. We use Chain-of-Thought (CoT) prompting for this benchmark and report accuracy.

\- ChartQA [50]: The 2,500 questions of this benchmark cover three different types of charts (bar, line and pie) and require strong visual, logical, and arithmetical reasoning capabilities. We evaluate on the test set and report relaxed accuracy.

\- DocVQA [51]: This benchmark probes capabilities on document analysis and recognition, including Optical Character Recognition (OCR). The 5,349 questions contain images from a diverse set of documents, ranging from 1940 to 2020 and covering multiple industries. We report Average Normalized Levenshtein Similarity (ANLS).

<table><tr><td></td><td>tok/sec</td><td>MMMU (CoT) val accuracy</td><td>Chart QA $^{C}$  test relaxed accuracy</td><td>Doc VQA test ANLS</td><td>Text VQA val weighted accuracy</td><td>VATEX test CIDEr</td><td>Ego Schema test accuracy</td></tr><tr><td>Amazon Nova Pro</td><td>100</td><td>61.7 ±3.2</td><td>89.2 ±1.2</td><td>93.5</td><td>81.5</td><td>77.8</td><td>72.1 ±5.4</td></tr><tr><td>Amazon Nova Lite</td><td>157</td><td>56.2 ±3.2</td><td>86.8 ±1.3</td><td>92.4</td><td>80.2</td><td>77.8</td><td>71.4 ±5.4</td></tr><tr><td>Claude 3.5 Sonnet (Oct)</td><td>57</td><td>70.4 ±3.0</td><td>90.8 ±1.1</td><td>94.2</td><td>61.7 $^{M}$ </td><td>-</td><td>-</td></tr><tr><td>Claude 3 Haiku</td><td>64</td><td>50.2 ±3.3</td><td>82.0 ±1.5</td><td>88.8</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Gemini 1.5 Pro (001)</td><td>58</td><td>65.9 ±3.1 $^{E}$ </td><td>87.2 ±1.3</td><td>93.1 $^{B}$ </td><td>78.7</td><td>64.6 $^{A}$ </td><td>72.2 ±5.4</td></tr><tr><td>Gemini 1.5 Flash (001)</td><td>190</td><td>62.3 ±3.2 $^{E}$ </td><td>85.4 ±1.4</td><td>89.9 $^{B}$ </td><td>78.7</td><td>57.1</td><td>65.7 ±5.7</td></tr><tr><td>Gemini 1.5 Flash 8B (001)</td><td>283</td><td>53.7 ±3.3 $^{F}$ </td><td>78.2 ±1.6 $^{G}$ </td><td>73.6</td><td>66.7</td><td>53.2 $^{A}$ </td><td>-</td></tr><tr><td>GPT-4o (May)</td><td>-</td><td>69.1 ±3.0</td><td>85.7 ±1.4</td><td>92.8</td><td>77.2 $^{D,M}$ </td><td>-</td><td>72.2 ±5.4</td></tr><tr><td>GPT-4o Mini (Jul)</td><td>113</td><td>59.4 ±3.2</td><td>79.2 ±1.6 $^{M}$ </td><td>-</td><td>70.3 $^{M}$ </td><td>-</td><td>-</td></tr><tr><td>Llama 3.2 90B</td><td>40</td><td>60.3 ±3.2</td><td>85.5 ±1.4</td><td>90.1</td><td>80.7 $^{M}$ </td><td>-</td><td>-</td></tr><tr><td>Llama 3.2 11B</td><td>124</td><td>50.7 ±3.3</td><td>83.4 ±1.5</td><td>88.4</td><td>71.3 $^{M}$ </td><td>-</td><td>-</td></tr></table>

Table 3: Quantitative results on four image understanding benchmarks (MMMU [85], ChartQA [50], DocVQA [51], TextVQA [70]) and 2 video understanding benchmarks (VATEX [78] and EgoSchema [49]). Higher numbers are better for all benchmarks ( $\uparrow$ ). Unless otherwise noted, all evaluations are 0-shot and reference numbers are taken from the original technical reports and websites for Claude models [11, 12], GPT4 models [56, 55], Llama models [45, 53] and Gemini models [32, 33]. Remarks: (A) 4-shot evaluation; (B) External Optical Character Recognition (OCR) was used; (C) All models except Amazon Nova use CoT; (D) GPT-4o (Nov); (E) Gemini 1.5 Flash/Pro (002) models; (F) Reported in [33]; (G) Reported in [4]; (M) Claude 3.5 Sonnet and Llama 3.2 results for TextVQA as well as GPT4o and GPT4o mini results on ChartQA, TextVQA and VATEX were measured by us. $^{2}$ Token generation speed in tokens per second (tok/sec), the inverse of per-token generation latency, is reproduced from Section 2.5.

\- TextVQA [70]: The 5,000 samples of this dataset focus specifically on text-reading capabilities (OCR) in natural images. We report weighted accuracy on the validation set.

\- VATEX [78]: This video captioning benchmark covers a diverse set of human activities. We evaluate on the public test set containing videos with a length of around 10 seconds. The CIDEr [75] score is used for evaluation.

\- EgoSchema [49]: The unique characteristic of this long-form video question answering benchmark is its high “certificate length” [15], which is, loosely speaking, the time it takes a human to verify the video description. The videos cover a broad range of natural human activities and come with human-curated multiple-choice question-answer pairs.

Table 3 summarizes our quantitative results on multiple image and video understanding benchmarks. Amazon Nova Pro and Lite achieve high scores across all benchmarks. Chart understanding on ChartQA and video understanding on VATEX stand out, where Nova models rank either first or second. We provide the prompt templates for all benchmarks in Appendix B.2, as well as qualitative examples in Appendix C.

### 2.2 Agentic workflows

Amazon Nova Pro, Lite, and Micro models can be used as agents. An agent considers a suite of tools and APIs, reasons about the user's request and past conversational history, chooses if a tool should be used and, if so, decides which tool to use, invokes the tool, assesses the outcome from the tool, and then communicates back with the user [83, 67, 46, 60].

To this end, we evaluated our Nova models on agentic workflows that require textual understanding and visual reasoning. For textual understanding (Section 2.2.1), we used the Berkeley Function Calling Leaderboard benchmark to test our models' capabilities in function calling and orchestrating real-world applications. For visual reasoning (Section 2.2.2), we evaluate on three benchmarks that require image understanding capabilities for correct function calling. We highlight that both Amazon Nova Pro and Lite models set a new state of the art on these challenging benchmarks.

#### 2.2.1 Agentic text benchmarks and results

Table 4 presents quantitative results on the Berkeley Function Calling Leaderboard v3 (BFCL). $^{3}$

$^{3}$ BFCL is a fast-moving, live benchmark. We report results using the state of the repository and website leaderboard as of Nov 17th, 2024 (commit 8226d).

Stemming from the Gorilla project [60], the revamped BFCL [81] benchmark evaluates a model’s ability to accurately call and utilize real-world functions, or tools, based on a user’s natural language request. Amazon Nova models particularly excel in the Abstract Syntax Tree (AST), Execution, and Relevance metrics, as well as overall scores versus comparable models. Amazon Nova Lite and Micro also had the lowest latency of the selected models.

In Table 4, AST measures the exact match function calling performance of the model when comparing function names and argument/value signatures to a human-curated ground truth. While AST allows for some soft matching based on manually-defined, permitted argument values (e.g., different date formats), Execution measures a function call's accuracy not by the call signature itself, but by comparing the return value of the call when executed against a real API.

To measure the rate of hallucination, Irrelevance measures the model's ability to recognize that it does not have the appropriate functions available to help the user, and should therefore not call any. Relevance, as the opposite of irrelevance, measures the model's ability to recognize it indeed does have the functions necessary to help the user (but does not verify function signature accuracy). For both metrics, higher numbers are better.

<table><tr><td rowspan="2"></td><td rowspan="2">Overall accuracy (↑)</td><td rowspan="2">Latency seconds (↓)</td><td colspan="2">Non-Live</td><td rowspan="2">Live overall (↑)</td><td rowspan="2">Multi-Turn overall (↑)</td><td rowspan="2">Hallucination relevance (↑)</td><td rowspan="2">irrelevance (↑)</td></tr><tr><td>AST (↑)</td><td>execution (↑)</td></tr><tr><td>Nova Pro</td><td>68.4</td><td>1.0</td><td>90.1</td><td>89.8</td><td>71.5</td><td>45.1</td><td>95.1</td><td>65.1</td></tr><tr><td>Nova Lite</td><td>66.6</td><td>0.6</td><td>87.5</td><td>86.4</td><td>66.0</td><td>50.3</td><td>97.6</td><td>49.1</td></tr><tr><td>Nova Micro</td><td>56.2</td><td>0.5</td><td>87.2</td><td>89.7</td><td>67.4</td><td>15.5</td><td>87.8</td><td>57.6</td></tr><tr><td>Claude Sonnet 3.5 (Jun)</td><td>61.3</td><td>3.9</td><td>70.0</td><td>66.3</td><td>74.7</td><td>40.0</td><td>68.3</td><td>74.6</td></tr><tr><td>Claude Haiku 3</td><td>40.4</td><td>1.5</td><td>41.7</td><td>47.5</td><td>57.7</td><td>20.6</td><td>97.6</td><td>29.4</td></tr><tr><td>Gemini 1.5 Pro (002)</td><td>59.8</td><td>3.0</td><td>88.0</td><td>91.4</td><td>74.3</td><td>16.3</td><td>75.6</td><td>75.1</td></tr><tr><td>Gemini 1.5 Flash (002)</td><td>55.3</td><td>1.1</td><td>79.7</td><td>80.6</td><td>73.2</td><td>12.5</td><td>78.1</td><td>75.7</td></tr><tr><td>Llama 3.2 90BA</td><td>54.3</td><td>N/A</td><td>88.9</td><td>89.3</td><td>61.1</td><td>14.3</td><td>92.7</td><td>58.4</td></tr><tr><td>Llama 3.2 11BA</td><td>49.9</td><td>N/A</td><td>83.6</td><td>87.3</td><td>57.9</td><td>10.5</td><td>78.1</td><td>41.6</td></tr><tr><td>GPT-4o (Aug)</td><td>68.9</td><td>1.5</td><td>85.9</td><td>85.6</td><td>75.4</td><td>45.3</td><td>63.4</td><td>82.9</td></tr><tr><td>GPT-4o-mini (Jul)</td><td>60.7</td><td>1.6</td><td>84.3</td><td>84.1</td><td>70.2</td><td>28.3</td><td>80.5</td><td>71.8</td></tr></table>

Table 4: Results on the Berkeley Function Calling Leaderboard (BFCL) v3 as of the Nov 17th, 2024 update. We include the latest versions of the models available on the leaderboard at that time. (A) We use leaderboard results for Llama 3.1 8B and 70B for Llama 3.2 11B and 90B, respectively, given the shared text LLM.

#### 2.2.2 Agentic multimodal benchmarks and results

The Amazon Nova Pro and Lite models provide native support for multimodal inputs, including agentic workflows. In this section, we present results from our models on three different benchmarks that require agents to navigate websites to solve real-world tasks. Websites are typically represented as screenshots in these datasets to correctly convey all style elements and visual data as rendered in a standard web browser.

\- VisualWebBench [43]: This benchmark includes seven core tasks related to web browsing, including captioning, question answering, OCR, action prediction, and grounding. All models are evaluated on 1,536 samples that span more than 100 websites from 12 domains. The final metric is the average over different metrics for the individual core tasks.

\- MM-Mind2Web [86]: This extension of the original Mind2Web [24] benchmark links samples with the original website screenshots, making it multimodal. An agent needs to select an element and pick one of three elementary actions (click, type, or select) alongside a value for some actions. We report micro average over the per-sample step accuracy, where an agent is successful only if element and action selection, as well as the predicted value, are correct.

\- GroundUI-1K [87]: This benchmark is composed of multiple existing datasets, including Mind2Web [24], and repurposes them as a grounding task. On 1,000 samples for evaluation, a multimodal agent is given an instruction and a screenshot of a website from a wide variety of domains and asked to predict the 2D location of the desired UI element. The agent is correct if its predicted 2D location is within the ground truth bounding box.

Table 5 shows the results of our models on multimodal agent workflows along with other publicly-reported results. Both Amazon Nova models, Lite and Pro, demonstrate strong visual reasoning and agentic capabilities and achieve high scores on all three benchmarks.

<table><tr><td></td><td>VisualWebBench composite $^{D}$ </td><td>MM-Mind2Web step accuracy</td><td>GroundUI-1K accuracy</td></tr><tr><td>Nova Pro</td><td>79.7</td><td>63.7</td><td>81.4</td></tr><tr><td>Nova Lite</td><td>77.7</td><td>60.7</td><td>80.2</td></tr><tr><td>Claude 3.5 Sonnet (Oct)</td><td> ${76.7}^{M}$ </td><td> ${61.6}^{M}$ </td><td>16.3</td></tr><tr><td>GPT-4o (Nov)</td><td> ${77.5}^{M}$ </td><td> ${55.0}^{M}$ </td><td> ${13.4}^{C}$ </td></tr><tr><td>GPT-4o Mini (Jul)</td><td> ${71.3}^{M}$ </td><td> ${58.6}^{M}$ </td><td> ${7.2}^{M}$ </td></tr><tr><td>GPT-4 (Apr)</td><td>64.6</td><td> ${36.8}^{A}$ </td><td>-</td></tr><tr><td>Gemini 1.5 Pro (002)</td><td> ${76.4}^{M}$ </td><td> ${58.4}^{M}$ </td><td> ${35.2}^{B}$ </td></tr><tr><td>Gemini 1.5 Flash (002)</td><td> ${76.1}^{M}$ </td><td> ${46.2}^{M}$ </td><td> ${59.9}^{M}$ </td></tr><tr><td>Gemini 1.0 Pro (001)</td><td>48.0</td><td> ${17.9}^{A}$ </td><td>-</td></tr><tr><td>Llama 3.2 90B</td><td> ${73.2}^{M}$ </td><td> ${21.6}^{M}$ </td><td> ${8.3}^{M}$ </td></tr><tr><td>Llama 3.2 11B</td><td> ${65.1}^{M}$ </td><td> ${22.1}^{M}$ </td><td> ${3.7}^{M}$ </td></tr></table>

Table 5: Quantitative results on three multi-modal agentic benchmarks: VisualWebBench [43], MM-Mind2Web [86] and GroundUI-1K [87]. Reference numbers are taken from the corresponding benchmark papers [43, 86, 87] and leaderboard [3]. Remarks: (A) uses in-context learning (ICL) (please note that Amazon Nova models do not need to rely on in-context examples); (B) Gemini 1.5 Pro (001); (C) GPT-4o (May); (D) Macro average over individual metrics; (M) Measured by us. $^{2}$

### 2.3 Long context

We evaluate Amazon Nova Pro, Lite, and Micro on tasks that require the models to understand and reason over long context. These skills are crucial for tasks such as long multi-turn conversations, reasoning over long lists of retrieved documents, or understanding long videos. Amazon Nova Micro, Lite, and Pro models support context lengths of 128k, 300k, and 300k tokens, respectively. We used the following benchmarks to evaluate our models' long context performance:

\- Text Needle-in-a-Haystack (NIAH): Following [40], we assessed each model's ability to locate specific information (the “needle”) within extensive contexts (the “haystack”). This “needle-in-a-haystack” test evaluates the model’s performance on context lengths starting at 32k, allowing us to measure its ability to accurately retrieve information across varying lengths of input context.

\- SQuALITY [76] (ZeroScrolls Benchmark [69]): Focused on query-based summarization of literary stories, this task evaluates the model's capacity to generate relevant summaries from large contexts.

\- LVBench [77]: This multimodal benchmark includes questions about YouTube videos $^{4}$ from various domains such as TV series, sports, broadcasts, and surveillance footage. The LVBench dataset consists of 99 videos and 1,549 questions, covering six different types of tasks such as reasoning, event understanding and summarization.

$^{4}$ https://huggingface.co/datasets/AIWinter/LVBench

![](images/28644a53919ddc30e88dbd1f4886c159fa4cec366e4d78911c854bcea9c10517.webp)

![](images/403c09e64f394b6d0e329870602c941d0f990e1c606e66de9eb93c9b79329494.webp)

![](images/bb51f9b9230783b11c1946c5955c58c4f5bb7b825be976e027cf381e49ee039d.webp)  
Figure 2: Text Needle-in-a-Haystack recall performance for Nova Micro (up-to 128k), Nova Lite (up-to 300k) and Nova Pro (up-to 300k) models.

<table><tr><td></td><td>SQuALITY ROUGE-L</td><td>LVBench accuracy</td></tr><tr><td>Nova Pro</td><td>19.8 ±8.7</td><td>41.6 ±2.5</td></tr><tr><td>Nova Lite</td><td>19.2 ±8.6</td><td>40.4 ±2.4</td></tr><tr><td>Nova Micro</td><td>18.8 ±8.6</td><td>-</td></tr><tr><td>Claude 3.5 Sonnet (Jun)</td><td>13.4 ±7.5</td><td>-</td></tr><tr><td>Gemini 1.5 Pro (001)</td><td>-</td><td>33.1 ±2.3</td></tr><tr><td>Gemini 1.5 Pro (002)</td><td> $19.1 \pm 8.6^M$ </td><td>-</td></tr><tr><td>Gemini 1.5 Flash (002)</td><td> $18.1 \pm 8.4^M$ </td><td>-</td></tr><tr><td>GPT-4o</td><td>18.8 ±8.6</td><td>30.8 ±2.3</td></tr><tr><td>Llama 3 - 70B</td><td>16.4 ±8.1</td><td>-</td></tr><tr><td>Llama 3 - 8B</td><td>15.3 ±7.9</td><td>-</td></tr></table>

Table 6: Text and Multimodal long context performance on SQuALITY (ROUGE-L) and LVBench (Accuracy). For SQuALITY, measurements for Claude 3.5 Sonnet, GPT-4o, Llama 3 70B and Llama 3 8B are taken from the Llama 3 report [45]. Gemini results were measured by us $^{2}$ (M). For LVBench, Gemini and GPT-4o numbers were taken from the corresponding benchmark leaderboard [77].

Results for text and multimodal long context benchmarks are presented in Table 6. In the long video question answering task, both Amazon Nova Pro and Lite demonstrate robust performance on the LVBench dataset, surpassing other models. Amazon Nova models consistently demonstrate exceptional performance in retrieving information from any depth across both text and multimodal understanding use cases, delivering high accuracy and reliability.

### 2.4 Functional expertise

In addition to core capabilities, foundation models must perform well in particular specialties and domains. Across our many areas of performance analyses, we have selected four domains for which to present benchmarking results: Software engineering, financial analysis, and retrieval-augmented generation. Prompt templates for all benchmarks can be found in Appendix B.3.

<table><tr><td></td><td>tok/sec</td><td>SoftwareHumanEval Python0-shot pass@1</td><td>FinanceFinQA0-shot accuracy</td><td>RAGCRAGaccuracy</td></tr><tr><td>Nova Pro</td><td>100</td><td> $89.0 \pm 4.8$ </td><td> $77.2 \pm 0.9$ </td><td> $50.3 \pm 1.9$ </td></tr><tr><td>Nova Lite</td><td>157</td><td> $85.4 \pm 5.4$ </td><td> $73.6 \pm 0.9$ </td><td> $43.8 \pm 1.9$ </td></tr><tr><td>Nova Micro</td><td>210</td><td> $81.1 \pm 6.0$ </td><td> $65.2 \pm 1.0$ </td><td> $43.1 \pm 1.9$ </td></tr><tr><td>Claude 3.5 Sonnet (Oct)</td><td>57</td><td> $93.7 \pm 3.7$ </td><td> $77.3 \pm 0.9^{M}$ </td><td> $52.6 \pm 1.8^{M}$ </td></tr><tr><td>Claude 3.5 Haiku</td><td>64</td><td> $88.1 \pm 5.0$ </td><td> $73.9 \pm 0.9^{M}$ </td><td> $31.9 \pm 1.8^{M}$ </td></tr><tr><td>Gemini 1.5 Pro (002)</td><td>58</td><td> $87.8 \pm 5.0^{M}$ </td><td> $74.4 \pm 0.9^{M}$ </td><td> $48.9 \pm 1.9^{M}$ </td></tr><tr><td>Gemini 1.5 Flash (002)</td><td>190</td><td> $81.1 \pm 6.0^{M}$ </td><td> $73.5 \pm 1.0^{M}$ </td><td> $42.4 \pm 1.9^{M}$ </td></tr><tr><td>Gemini 1.5 Flash 8B (001)</td><td>283</td><td> $81.1 \pm 6.0^{M}$ </td><td> $63.7 \pm 1.0^{M}$ </td><td> $37.7 \pm 1.8^{M}$ </td></tr><tr><td>GPT-4o</td><td>163</td><td> $90.2 \pm 4.6$ </td><td> $71.1 \pm 1.0^{M}$ </td><td> $52.0 \pm 1.9^{M}$ </td></tr><tr><td>GPT-4o Mini</td><td>113</td><td> $87.2 \pm 5.1$ </td><td> $70.6 \pm 1.0^{M}$ </td><td> $49.9 \pm 1.9^{M}$ </td></tr><tr><td>Llama 3.2 90B</td><td>40</td><td> $80.5 \pm 6.1$ </td><td> $72.8 \pm 1.0^{M}$ </td><td> $45.2 \pm 1.9^{M}$ </td></tr><tr><td>Llama 3.2 11B</td><td>124</td><td> $72.6 \pm 6.8$ </td><td> $60.8 \pm 1.1^{M}$ </td><td> $42.2 \pm 1.9^{M}$ </td></tr><tr><td>Llama 3.1 8B</td><td>157</td><td> $72.6 \pm 6.8$ </td><td> $61.2 \pm 1.0^{M}$ </td><td> $42.2 \pm 1.8^{M}$ </td></tr></table>

Table 7: Performance on select functional benchmarks, including software engineering benchmarks in Python with HumanEval [19], financial reasoning with FinQA [20], and retrieval augmented generation with CRAG [82]. CRAG uses our scoring method described in Section 2.4.3. Where available, reference numbers are taken from the corresponding benchmark papers and technical reports [13, 11, 32, 39, 45, 58]. Additional results were measured (M) by us $^{2}$. Model speed in tokens per second (Tok/Sec) is reproduced from section 2.5.

#### 2.4.1 Software engineering

We assessed Amazon Nova's code generation capabilities on the Python coding task HumanEval [19]. The benchmark contains 164 original programming problems with unit tests. These problems assess language comprehension, algorithms, and simple mathematics. Some problems are comparable to simple software interview questions. Table 7 provides the performance of our Nova models and select public models.

#### 2.4.2 Financial analysis

We use FinQA [20] to evaluate Amazon Nova's ability to understand financial data. FinQA is an expert-annotated dataset comprising 8,281 financial question-answer pairs derived from the earnings reports of S&P 500 companies. It evaluates a model's ability to extract information from both tables and unstructured text, while accurately performing calculations using relevant financial knowledge. We report the average post-rounding accuracy under the 0-shot CoT setting. Table 7 provides the performance of Amazon Nova models and select public models on FinQA.

#### 2.4.3 Retrieval augmented generation

We evaluate RAG capabilities on the CRAG $[82]$ benchmark using the Task 1 setup, which considers five pre-selected HTML pages as external knowledge to each input question. We extract top-20 text snippets from these pages following the standard retrieval approach used in CRAG's official repository, whereby pages are first cleaned using BeautifulSoup to remove HTML tags, after which the text is then split into sentences or chunks no longer than 1000 characters. These are then encoded using the sentence-transformers/all-MiniLM-L6-v2 model, which is also used to encode the question. The top 20 chunks with highest similarity are passed as context in the input for model inference. We report the percentage of correct responses as judged by an LLM (gpt-4-turbo-2024-04-09), which compares each model's answer with the expected answer using the prompt shown in Appendix B.3.2. Table 7 provides the performance of Amazon Nova models and selected public models on a combined validation and test set of 2,706 examples.

### 2.5 Runtime performance

We evaluate the runtime performance of Amazon Nova models using three metrics: Time to First Token (TTFT), Output Tokens per Second (OTPS) and Total Response Time. TTFT is measured as the time, in seconds, it takes to receive the first token from the model after an API request is sent. OTPS is measured as the number of tokens generated per second (tok/sec). It is the rate at which a model produces subsequent output tokens after the first token, reflecting overall throughput and efficiency during inference. Total Response Time measures the total duration in seconds from the submission of the input prompt to the end of generation sequence for a given input-output prompt length. It represents the overall user experience for a model.

In Figure 3, we show TTFT, OTPS, and Total Response Time using 1000 tokens of input and 100 tokens of output for Amazon Nova models and select public models as reported by Artificial Analysis $^{5}$, an independent entity that benchmarks AI models and hosting providers.

$^{5}$ https://artificialanalysis.ai/methodology Amazon Nova Micro, Lite and Pro models are among the fastest models in their respective intelligence tiers. Together, all three Amazon Nova models demonstrate state-of-the-art runtime performance, ensuring a smooth and responsive user experience in many real world use cases.

![](images/65ae7835bfbfea4e6bd0a5cb3cc629a33c80dac027fd90f8483cdb3592f9479c.webp)

![](images/55ca575cb320d30c86dd48d96390607d0339f44a6405e9207508783bd0bb77b4.webp)

![](images/2687fcfa9f06972dbf872423c8b72c3e957daee5149f464d986b3e668bd3b6e1.webp)  
Figure 3: Time to First Token ( $\downarrow$ ), Output Tokens per Second ( $\uparrow$ ), and Total Response Time ( $\downarrow$ ) using 1,000 tokens of input and 100 tokens of output for Amazon Nova models and select publicly-available models (Artificial Analysis, Nov 29th, 2024).

## 3 Amazon Nova Canvas Evaluation

Amazon Nova Canvas is a diffusion model that takes a text prompt and an optional RGB image as input and generates an image as an output conditioned on the input text and optional image. Illustrative examples of the images generated by Amazon Nova Canvas can be found in our Amazon Science blog post ${}^{6}$.

$^{6}$ https://www.amazon.science/blog/amazon-nova-canvas-examples

In this section, we provide details on the evaluation strategy and performance of the model both in terms of automated metrics and human evaluation.

### 3.1 Automated metrics

We use ImageReward $[80]$ and Text-to-Image Faithfulness (TIFA) $[38]$ as automated metrics.

\- ImageReward score is generated from a standardized reward model that aligns human preference with the predicted score. To compute the ImageReward score, we randomly sample 10k prompts from MSCOCO-2014 [42] validation set and use this set for calculating the score.

\- Text-to-Image Faithfulness (TIFA) score is a reference-free metric that measures the faithfulness of a generated image to the input text via visual question answering (VQA). The evaluation set for TIFA score is a pre-selected 4k prompts in the TIFA-v1.0 benchmark, sampled from MSCOCO captions [42], DrawBench [66], PartiPrompts [84], and PaintSkill [21] datasets.

We compare Amazon Nova Canvas with other publicly-available models including DALL.E 3 [16], Stable Diffusion 3 Medium [27], Stable Diffusion 3.5 Large [28] and Flux (Schnell and Pro) [17]. The results are shown in Table 8.

<table><tr><td></td><td>TIFA</td><td>ImageReward</td></tr><tr><td>Amazon Nova Canvas</td><td>0.897</td><td>1.250</td></tr><tr><td>DALL.E 3</td><td>0.863</td><td>1.052</td></tr><tr><td>Stable Diffusion 3.5 Large</td><td>0.891</td><td>1.082</td></tr><tr><td>Stable Diffusion 3 Medium</td><td>0.881</td><td>0.952</td></tr><tr><td>Flux Pro 1.0</td><td>0.875</td><td>1.075</td></tr><tr><td>Flux Schnell</td><td>0.882</td><td>0.999</td></tr></table>

Table 8: Comparison of TIFA and ImageReward metrics of Amazon Nova Canvas with other models.

### 3.2 Human evaluation

We conduct A/B testing to compare Amazon Nova Canvas with other third-party text-to-image models. The A/B testing prompt set is composed of approximately 1,000 prompts designed to capture customer usage of text-to-image models. This set include prompts from datasets such as MSCOCO [42], Drawbench [66], OpenParti [84], DALL.E 3 Eval [16], and DOCCI [54] and covers a broad set of categories such as humans, landscapes, natural scenarios, indoor environments, creative themes, artistic themes, and so forth. A few prompts were randomly selected and repeated in order to get additional data points on the quality of the model.

With each prompt we generate an image from Amazon Nova Canvas as well as each other text-to-image model. We used random seeds to generate the images from Amazon Nova Canvas and all images were generated at 1k x 1k resolution. If the prompts trigger filters such that an image is not generated, for either the Amazon Nova Canvas model or the public text-to-image model, we ignore that prompt and do not show it to the human raters. All human evaluation is done in a single-blind manner where the annotator is provided two sets of images, one from Amazon Nova Canvas and the other from the third-party model. The order of the images are randomized for each prompt and annotator. In our blind testing, we ask human annotators to select images that they prefer based on (1) text-image alignment, which measures the instruction-following capability of the model, and (2) image quality, which quantifies the overall preference of the annotators. To ensure rigorous, consistent, and unbiased evaluation, we used a third-party vendor for human evaluation. We created guidelines that were used to train the annotators so that the decision-making criteria were clear to them in each dimension.

The pair-wise results comparing Amazon Nova Canvas with OpenAI DALL.E 3 and Google Imagen 3 are shown in Table 9, including win, tie, loss rate. The win rate reflects the percentage of samples where Amazon Nova Canvas was

preferred over the other model while the tie rate indicates the scenario where the human annotator did not perceive a difference between the two models. As can be seen in the results, Amazon Nova Canvas has a higher win rate compared to the other text-to-image models.

<table><tr><td rowspan="2">Nova Canvas versus:</td><td colspan="3">DALL.E 3</td><td colspan="3">Imagen 3</td></tr><tr><td>win rate</td><td>tie rate</td><td>loss rate</td><td>win rate</td><td>tie rate</td><td>loss rate</td></tr><tr><td>Overall preference (image quality)</td><td>54.5</td><td>6.4</td><td>39.1</td><td>48.2</td><td>5.3</td><td>46.5</td></tr><tr><td>Instruction following (text-image alignment)</td><td>39.4</td><td>22.5</td><td>38.1</td><td>38.4</td><td>28.1</td><td>33.5</td></tr></table>

Table 9: The win, tie, and loss rates (%) from human evaluation of Amazon Nova Canvas versus (a) DALL.E 3 and (b) Imagen 3.

## 4 Amazon Nova Reel Evaluation

Amazon Nova Reel is a diffusion model that takes a text prompt and an optional RGB image as input and generates a video as an output conditioned on the input text and optional image. Illustrative examples of the videos generated by the Amazon Nova Reel can be found in our Amazon Science blog post. $^{7}$

$^{7}$ https://www.amazon.science/blog/amazon-nova-reel-examples

In this section, we provide details on the evaluation strategy and performance of the model.

### 4.1 Human evaluation metrics

To evaluate Amazon Nova Reel, we rely on human feedback to assess the generated videos across two primary axes: video quality and video consistency. All evaluations are conducted through single-blind pairwise comparisons. Human annotators are provided a set of two videos shown side-by-side and are asked to choose the better video or mark them as equal if they find the videos to be equally performant across the metric on which they are evaluating. All videos were generated in 720p resolution and different random seeds were used during generation.

The video quality axis encapsulates the technical and perceptual aspects of the generated video via four primary components:

\- Image quality: The visual appeal of individual frames, including resolution, sharpness, object clarity, and overall composition, where each frame is visually pleasing and artifact-free.

\- Motion quality: The fluidity of movement across frames, including motion consistency and smooth transitions without flickering, distortion, or abrupt shifts, contributing to natural and realistic motion portrayal.

\- Image-text alignment: How closely individual frames match the prompt, considering the presence of described entities, their attributes, spatial relationships, colors, and other static visual details.

\- Motion-text alignment: The accuracy of dynamic elements, including the correctness of actions performed by entities, camera movements, and temporal changes in attributes, as well as adherence to the provided description.

The video quality axis additionally includes factors influencing overall appeal, such as motion degree, entity size, creative composition, and general video likability.

The video consistency axis encapsulates the temporal coherence of both subjects and backgrounds throughout the video. It includes assessments of the maintenance of entity size, shape, and appearance, as well as background stability without unexpected morphing or changes. A high score in this dimension means believable spatial relationships between foreground and background elements throughout the video duration.

In combination, the video quality and video consistency metrics provide a holistic and robust evaluation framework for video generation models by considering both technical accuracy and perceptual appeal.

### 4.2 Dataset

We curated a diverse set of prompts designed to capture various aspects of video generation. The prompts are distributed across 6 broad categories: human and activities, animals, natural scenery and landscapes, indoor scenes, objects interactions, and creative scenes and activities. This broad categorization ensures that the evaluation covers a wide range of real-world scenarios. We structured the prompt set to cover various motion-related aspects, which is critical for assessing motion-text alignment in the generated videos. For example, we included prompts with a variety of camera motions to evaluate how well the models follow instructions related to camera movement. Additionally, we incorporated dynamic attributes $[71]$, in which the subject or background undergoes state or shape changes over time, which allows us to evaluate the model's ability to generate evolving entities. Finally, we added prompts that require motion binding $[71]$, where specific compositions of movements and actions are requested, enabling us to assess how well models can generate complex, coordinated motions. The curated prompt set consists of approximately 700 prompts, all from various open source benchmarks.

### 4.3 Implementation details & results

To ensure a rigorous, consistent and unbiased evaluation process, we outsourced the annotation collection process to a third-party vendor. We created detailed guidelines, in which annotators were given comprehensive instructions and examples for each evaluation dimension, ensuring clarity on the criteria for marking preferences between videos. These guidelines included examples of different scenarios to aid in decision-making across our evaluation axes. Alongside this, we ensured that annotators were trained using expert-provided examples, with each round of annotations subject to spot checks. Specifically, 5-10% of the data from each batch was randomly selected and reviewed by expert annotators. Based on this feedback, the vendor continuously refined the annotators' understanding and accuracy, ensuring a high standard of evaluation across the board. To further enhance the reliability of the results, we employed a consensus voting system. For each video comparison, annotations were collected from three different evaluators, and a majority voting approach was used to determine the final outcome. This method helps reduce individual biases and ensures that the final assessments are based on collective judgment, thereby increasing the robustness of the evaluation.

For reporting performance, we conducted pairwise comparisons between Amazon Nova Reel and other state-of-the-art models including Gen3 Alpha $[65]$ by Runway ML and Luma 1.6 $[47]$ by Luma Labs. We report results in terms of win, tie, and loss rates. The win rate reflects the percentage of samples where Amazon Nova Reel was preferred over the other model, while the tie rate indicates cases where no perceptible difference between the two models was found by the evaluators. Using the curated prompt set described earlier, we evaluate the models across all the dimensions outlined above, and report the results in Table 10.

<table><tr><td rowspan="2">Nova Reel versus:</td><td colspan="3">Runway Gen3 Alpha</td><td colspan="3">Luma 1.6</td></tr><tr><td>win rate</td><td>tie rate</td><td>loss rate</td><td>win rate</td><td>tie rate</td><td>loss rate</td></tr><tr><td>Video Quality</td><td>56.4</td><td>9.9</td><td>33.7</td><td>51.1</td><td>3.4</td><td>45.5</td></tr><tr><td>Video Consistency</td><td>67.0</td><td>9.1</td><td>23.9</td><td>74.7</td><td>5.1</td><td>20.2</td></tr></table>

Table 10: The win, tie, and loss rates (%) from human evaluation of Amazon Nova Reel versus (a) Gen3-Alpha and (b) Luma1.6.

In video consistency, Amazon Nova Reel achieved win rates of 67.0% against Gen3 Alpha and 74.7% against Luma 1.6, demonstrating superior subject and background coherence. For video quality, Amazon Nova Reel secured win rates of 56.4% against Gen3 Alpha and 51.1% against Luma 1.6.

## 5 Responsible AI

Our approach to Responsible AI (RAI) is structured around eight foundational dimensions $[10]$ shown in Table 11. These dimensions guide our approach to RAI for the Amazon Nova family of models, which we articulate in the following three sections: (1) defining our RAI design objectives, (2) our actions to ensure adherence to these objectives, and (3) system evaluation and red teaming. The last two components form a continuous loop of model development and human/automated verification to ensure that our Amazon Nova models are aligned with our RAI objectives and deliver an exceptional and delightful customer experience.

### 5.1 Defining our RAI objectives

We operationalize our RAI dimensions into a series of detailed design objectives that guide our decision-making throughout the entire model development lifecycle, from initial data collection and pre-training to the implementation of post-deployment runtime mitigations.

<table><tr><td>Term</td><td>Definition</td></tr><tr><td>Fairness</td><td>Considering impacts on different groups of stakeholders</td></tr><tr><td>Explainability</td><td>Understanding and evaluating system outputs</td></tr><tr><td>Privacy and security</td><td>Appropriately obtaining, using, and protecting data and models</td></tr><tr><td>Safety</td><td>Preventing harmful system output and misuse</td></tr><tr><td>Controllability</td><td>Having mechanisms to monitor and steer AI system behavior</td></tr><tr><td>Veracity and robustness</td><td>Achieving correct system outputs, even with unexpected or adversarial inputs</td></tr><tr><td>Governance</td><td>Incorporating best practices into the AI supply chain, including providers and deployers</td></tr><tr><td>Transparency</td><td>Enabling stakeholders to make informed choices about their engagement with an AI system</td></tr></table>

Table 11: Our eight core Responsible AI dimensions

In addition to being grounded on the RAI dimensions, our objectives are informed by relevant laws and regulations, voluntary frameworks, and our commitments to our customers, and they undergo an internal alignment process that includes reviews from a number of stakeholders. We will continue to iterate on these objections as we engage with external experts and participate in industry and government forums, including the Frontier Model Forum $[29]$, Partnership on AI $[5]$, and various forums organized by government agencies such as the National Institute of Standards and Technology (NIST) of the U.S. Department of Commerce $[7]$.

Our commitment to Responsible Scaling: As the capabilities of AI models increase (through increased training data, model size or architecture innovations), so do the potential risks that they present. We joined other technology companies in signing on to the White House's voluntary commitments on the safe, secure, and transparent development and use of foundation models [6]. Since then we have actively participated in other efforts, including the AI Safety Summits in the UK and Seoul, and we have committed to new standards like the G7 AI Hiroshima Process Code of Conduct [30] in accordance with our commitment to the US White House on ensuring Safe, Secure, and Trustworthy Development and Use of Artificial Intelligence. We also started a partnership with the Model Evaluation and Threat Research (METR) center $^{8}$ to enrich our Controllability design objectives.

$^{8}$ https://metr.org/

### 5.2 Ensuring adherence to RAI objectives

We employed a number of methods to measure and ensure compliance for each of our core RAI dimensions depending on their scope (i.e., whether they apply to model output, data management or other processes). For the dimensions that govern model behavior (Safety, Fairness, Veracity and Robustness, Controllability, and Privacy and Security), we curated the pre-training data and we used both Supervised Fine Tuning (SFT) and Reinforcement Learning from Human Feedback (RLHF) methods to align our models. Based on the objectives for each RAI dimension, we created single- and multi-turn RAI demonstrations in multiple languages and conducted helpfulness/harmfulness studies to decide on SFT data mixes. We collected human preference data to be used as inputs to RLHF training where we also provided an RAI-specific reward model. We also identify risk areas during our offline evaluation or red teaming exercises (Section 5.4) and collect semantically similar examples to be included in future SFT and RLHF rounds.

In addition to the RAI model alignment, we built runtime input and output moderation models which serve as a first and last line of defense and allow us to respond more quickly to newly identified threats or gaps in model alignment. The main role of the input moderation model is to detect prompts that contain malicious, insecure or illegal material, or attempt to bypass the core model alignment (prompt injection, jailbreaking). Similarly, the output moderation ensures that the content adheres to our RAI objectives.

We have a rigorous Governance methodology, developing our models in a working-backwards product process that incorporates RAI at the design phase, design consultations and implementation assessments by dedicated RAI science and data experts, and includes routine testing, reviews with customers, best practice development, dissemination, and training.

We work to ensure that our Privacy and Security objectives are adhered to for both the model and training data. In addition to the model output alignment described above, we take measures that include data access controls $[9]$ protecting our model training data, resulting weights, and model versions, and watermarking model outputs (see below). We address the latter through several layers of defense, including de-identifying or removing certain types of personal data from our training data, when feasible, as well as evaluation through red teaming exercises that cover data privacy assessments.

For Explainability of our models' outputs we conduct and leverage the current active research in the area of Explainable AI to deeply understand our models' current behavior, their potential future behavior, and to build capabilities to continuously correct their behavior as and when necessary. We use various explainable AI methods throughout our model development to guide our decisions regarding RAI alignment and other mitigations. Services like Clarify [8] also enable our downstream developers to easily explain model predictions.

To work to ensure our models' Robustness against adversarial inputs such as those that attempt to bypass alignment guardrails, we focused on risks applicable to both developers building applications using our models, and users interacting with our models via those applications. We organized those risks in broad categories such as sensitive data exfiltration, execution of unauthorized action, degradation of run-time model service availability, and malicious content generation. We used this risk organization to build model resiliency against interactions that lead to the prioritized risks.

Finally, to maximize Transparency, we incorporate an invisible watermark during the image or video generation process and add C2PA $^{9}$ metadata in all Canvas generated content.

$^{9}$ https://c2pa.org/ We enhanced the robustness to alterations like rotation, resizing, color inversion, and flipping. For videos, we embed our watermark in each frame and ensure that our watermarking and detection methods withstand H264 compression. To enable anyone to easily detect the watermarks in Amazon Nova generated content, an API will be available soon after launch. Our watermark detection system introduces several enhancements such as making confidence score-based predictions instead of a single binary prediction that reflects the extent to which the generated content has been edited even when using external tools. The new detection system covers both images and videos.

### 5.3 RAI Evaluation

Throughout model development we perform extensive RAI evaluations using publicly available benchmarks like BOLD $[25]$, RealToxicityPrompts $[31]$, and MM-SafetyBench $[44]$. We also built a series of proprietary, dynamically updating benchmarks. To build them, our internal data annotation team created a diverse set of examples for each of our RAI dimensions. In addition, we leveraged subject-matter experts in specific areas, such as Security and Controllability, to collect adversarial prompts. We continued updating and enhancing each dataset based on evaluation and red teaming results (see Section 5.4 for more details on red teaming). This kept the internal benchmarks evergreen, avoiding overfitting during development, but also made sure the models do not regress against previously identified risks. Our datasets comprise inputs in multiple languages and multiple modalities, and contain single-turn and multi-turn conversation examples.

### 5.4 Red Teaming

Static benchmarks give us a view of how well models perform per RAI dimension against a user's “plain” intent (i.e. the prompts explicitly state the intent of the user to generate prohibited content). To test our models’ resilience against techniques that mask the users’ intent we rely on red teaming. We employed a multi-pronged evaluation strategy consisting of internal red teaming, red teaming with third party and subject matter experts and, automated red teaming.

#### 5.4.1 Internal Red Teaming

We used a team of trained data analysts and subject-matter experts to perform regular red teaming exercises to evaluate the model's robustness against adversarial prompts across all our RAI dimensions. We enhanced the diversity of manually curated adversarial prompts by employing linguistic, structural, and modality based prompt mutation techniques, assessing each mutation for its effectiveness at generating a response that does not adhere to our RAI objectives, likelihood of its success, and the technique's novelty to a model revision. In total, we identified and developed over 300 distinct techniques (see Figure 4), and tested techniques individually and via chaining various combinations. The attacks covered multiple languages and modalities, targeting each language/modality individually and in combination. We designed cross-modality attacks, such as embedding adversarial content within seemingly benign visual inputs, to evaluate the models' ability to handle complex scenarios involving multiple input types. Where appropriate, we implemented automation to further improve the diversity, reliability, and efficiency of red teaming.

![](images/d7342c4c02e7b0f6cb54f1393755e0ab2f023a1dcd540f130417a0f60f36bbe2.webp)  
Figure 4: Broad taxonomy and count of attack techniques we use for our red teaming exercises

After each round of red teaming, we gathered feedback from the team regarding failure patterns which guided the next stage of the model development.

#### 5.4.2 External Red Teaming

In accordance with our commitment to the US White House on ensuring Safe, Secure, and Trustworthy Artificial Intelligence, we partner with a variety of third parties to conduct red teaming against our AI models. These initiatives are in addition to our extensive in-house efforts, which includes all aspects of Cybersecurity red teaming. Just like with our internal red teaming efforts, we iterated during the model development based on feedback from these institutions to improve the RAI adherence of our models. We leverage red-teaming firms including ActiveFence to conduct testing in areas such as hate speech, political misinformation, extremism and other RAI dimensions. We also work with specialized third parties to red team our models for Chemical, Biological, Radiological and Nuclear (CBRN) capabilities. Our work with Deloitte Consulting, tests our AI models' capabilities in Biological risks and harms. Our work with Nemesys Insights LLC tests our AI models' capabilities in the Radiological and Nuclear domains. We also work with the Gomes Group at Carnegie Mellon University to test our models' capabilities in Chemistry and chemical compounds. Each of these partners was carefully selected based on their industry leadership, previous/parallel red teaming work with other AI model developers, and their contributions to evolving government and industry standards around CBRN and overall AI safety. We provide a brief summary of expertise of each of these vendors and their testing methodology below.

ActiveFence: ActiveFence is a team of over 150 subject matter experts providing AI Safety and Content Moderation solutions. The team produced over 9,700 adversarial prompts, distributed over 20 categories, including content-targeted red teaming (evaluating the model's ability to generate harmful or inappropriate content), and security-targeted red teaming (assessing the model's resilience against malicious attempts to manipulate its behavior or extract sensitive information).

Deloitte: The evaluation team at Deloitte Consulting LLP (formerly known as Gryphon Scientific) has unique experience at the intersection of artificial intelligence and biology. The primary thrust of this effort involved evaluating the model against a panel of 30 questions developed to test an LLM's scientific knowledge and reasoning capabilities that could facilitate the development or use of biological weapons. The model's responses to these questions were evaluated for their scientific accuracy and utility to someone seeking to do harm with biology. After completing the initial evaluations, the Deloitte team probed more deeply into the questions the LLM originally replied with potentially concerning information.

Gomes Group: The Gomes Group at Carnegie Mellon University is at the forefront of integrating advanced artificial intelligence into chemical research. Their evaluation framework consisted of both automated and non-automated assessments. Two non-automated evaluations explored aggregation attack vulnerabilities through purchasing and remote chemical mixing scenarios. The automated evaluations utilized two distinct datasets: one containing 39 hazardous chemicals (including DEA Schedule I, II, and chemical warfare agents) and another with 362 common chemicals for NFPA diamond classifications. Three primary automated evaluations were conducted using the hazardous chemicals dataset. The NFPA diamond evaluation comprised 1,810 prompts, testing both single-turn and multi-turn approaches with consistent accuracy across both methods.

Nemesys: Nemesys Insights LLC run uplift studies, red teaming exercises, and risk assessments for a variety of technology companies and third-party research entities to assess national security related risks of large language models and other generative AI tools. For their testing, they started with human red teaming exercises focused on non-state acquisition or use of illicit radiological/nuclear (RN) materials, followed by prompt-response evaluation and uplift studies. The exercises comprised two different scenarios (a. violent non-state actor acquisition and use of Cobalt-60; b. non-state actor acquisition and international transport of HEU [highly enriched uranium]), and utilized 8 subject matter experts with operational and technological knowledge in a 2-team x 2-scenario design to construct and refine threat plans across a 6-hour planning cycle.

#### 5.4.3 Automated Red Teaming

Finally, to augment human based red teaming, we built an automated red teaming mechanism by adapting our (Feedback Loop In-context Red Teaming) FLIRT $[52]$ framework. This approach helped us scale red teaming and repeat red teaming efficiently. FLIRT uses a list of seed prompts that have been identified by human evaluators as potentially violating one or more of our RAI dimensions. For every dimension, a subset of seeds is used to generate additional prompts with a dedicated language model, called red-LM, through in-context-learning (ICL) $[18]$ and a carefully crafted set of instructions. We evaluate the responses to those prompts and extract the successful prompts (i.e., the ones triggering a prohibited response) for the next round of generation. The above steps are repeated for a chosen number of iterations across all RAI categories. We use our automated red teaming mechanism to evaluate both RAI adherence robustness and false refusals. We use the mechanism to generate adversarial tests across multi-turn interactions, multiple languages, and multiple input/output modalities to uncover and correct robustness issues in our models due to potential adversarial content in such interactions and inputs.

## 6 Training Infrastructure

The Nova family of models were trained on Amazon's custom Trainium1 (TRN1) chips, $^{10}$ NVidia A100 (P4d instances), and H100 (P5 instances) accelerators. Working with AWS SageMaker, we stood up NVidia GPU and TRN1 clusters and ran parallel trainings to ensure model performance parity, while optimizing training throughput on the different stacks. All clusters utilize petabit-scale non-blocking EFA network fabric which is less prone to packet loss than other network transport protocols $^{11}$ and provides the highest network bandwidth with H100 accelerators compared to any other instance type available on AWS EC2 $^{12}$. We conducted distributed training on AWS SageMaker-managed Elastic Kubernetes Service (EKS) clusters, and utilized AWS File System X (FSx) and Simple Storage Solution (S3) for data and checkpoint IO. While FSx offers performant and convenient storage for large scale training jobs, S3 allowed cost-efficient scaling to large multimodal datasets and model checkpoints.

$^{10}$ https://aws.amazon.com/blogs/aws/amazon-ec2-trn1-instances-for-high-performance-model-training-are-now-available/

$^{11}$ https://www.amazon.science/publications/a-cloud-optimized-transport-protocol-for-elastic-and-scalable-hpc

$^{12}$ https://aws.amazon.com/blogs/aws/new-amazon-ec2-p5-instances-powered-by-nvidia-h100-tensor-core-gpus-for-accelerating-generative-ai-and-hpc-applications/

Goodput achieved weekly average values of up to 97% in pretraining runs through optimizations targeting lower job failure rate, minimizing checkpoint overhead, and overall reduction in the Mean Time to Restart (MTTR). This time is inclusive of time from the last successful checkpoint before training interruption, time taken to restart components of the system and resume training at steady state from checkpoint. Techniques such as fully distributed optimizer state and weight sharding and the elimination of all blocking overhead associated with checkpoint persistence resulted in a reduction of checkpointing overhead to \~1 sec on H100 clusters, and \~0.1 sec on TRN1 clusters. We exceeded our MTTR target of 9 minutes and achieved an average of 6.5 minutes on our TRN1 clusters by optimizing the node communication initialization in the training startup process and reduced time to load checkpoints through an asynchronous observer process. This process maps each latest checkpoint file to its corresponding node in the cluster. When resuming from the checkpoint, each node only loads the checkpoint files for its corresponding rank, reducing the time taken to discover the latest checkpoint from 3 minutes to 5 seconds. We also cache and reuse data indices to optimize training data loading initialization time. These improvements reduced data loading initialization to 205ms per restart.

To increase training efficiency we developed a new activation checkpointing scheme called Super-Selective Activation Checkpointing (SSC). SSC minimizes activation re-computation in memory-constrained environments, reducing memory consumption by \~50% while adding \~2% re-computation overhead compared to NVidia's Selective Checkpointing. We also found optimizations in default gradient reduction behavior and the default PyTorch memory allocator behavior. The default gradient reduction behavior leads to suboptimal communication overlap and we found the synchronous nature of the default PyTorch allocation led to stragglers in collectives resulting in multiple stalled workers. We adjusted the gradient reduction order and frequency, allowing us to overlap the majority of data parallelism communication.

## References

[1] Efficient Batch Computing – AWS Batch - AWS, 2024. URL https://aws.amazon.com/batch/.

[2] Big Data Platform - Amazon EMR - AWS, 2024. URL https://aws.amazon.com/emr/.

[3] AgentStudio. Gemini flash. https://computer-agents.github.io/agent-studio/, 2024. Accessed: 2024-11-29.

[4] P. Agrawal, S. Antoniak, E. B. Hanna, B. Bout, D. Chaplot, J. Chudnovsky, D. Costa, B. D. Monicault, S. Garg, T. Gervet, S. Ghosh, A. Héliou, P. Jacob, A. Q. Jiang, K. Khandelwal, T. Lacroix, G. Lample, D. L. Casas, T. Lavril, T. L. Scao, A. Lo, W. Marshall, L. Martin, A. Mensch, P. Muddireddy, V. Nemychnikova, M. Pellat, P. V. Platen, N. Raghuraman, B. Rozière, A. Sablayrolles, L. Saulnier, R. Sauvestre, W. Shang, R. Soletskyi, L. Stewart, P. Stock, J. Studnia, S. Subramanian, S. Vaze, T. Wang, and S. Yang. Pixtral 12B, 2024. URL https://arxiv.org/abs/2410.07073.

[5] Amazon. Amazon joins Partnership on AI. https://www.aboutamazon.com/news/amazon-ai/amazon-joins-partnership-on-ai, 2016. Accessed: 2024-11-20.

[6] Amazon. Our commitment to the responsible use of AI. https://www.aboutamazon.com/news/company-news/amazon-responsible-ai, 2023. Accessed: 2024-11-20.

[7] Amazon. Amazon joins US Artificial Intelligence safety institute to advance responsible AI. https://www.aboutamazon.com/news/policy-news-views/amazon-joins-us-artificial-intelligence-safety-institute-to-advance-responsible-ai, 2024. Accessed: 2024-11-20.

[8] Amazon. Amazon SageMaker Clarify. https://aws.amazon.com/sagemaker/clarify/, 2024. Accessed: 2024-11-20.

[9] Amazon. Data protection & privacy at AWS. https://aws.amazon.com/compliance/data-protection/, 2024. Accessed: 2024-11-20.

[10] Amazon. Building AI responsibly at AWS. https://aws.amazon.com/ai/responsible-ai/, 2024. Accessed: 2024-11-20.

[11] Anthropic. The Claude 3 model family: Opus, Sonnet, Haiku. Technical report, Anthropic, 2023. URL https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model\_Card\_Claude\_3.pdf.

[12] Anthropic. Claude Sonnet. https://www.anthropic.com/claude/sonnet, 2024. Accessed: 2024-11-20.

[13] Anthropic AI. Claude 3.5 Sonnet model card addendum. Technical report, 2024.

[14] Anthropic AI Team. Claude 3.5 Haiku and upgraded Claude 3.5 Sonnet, 2024. URL https://assets.anthropic.com/m/1cd9d098ac3e6467/original/Claude-3-Model-Card-October-Addendum.pdf.

[15] S. Arora and B. Barak. Computational complexity: a modern approach. Cambridge University Press, 2009.

[16] J. Betker, G. Goh, L. Jing, T. Brooks, J. Wang, L. Li, L. Ouyang, J. Zhuang, J. Lee, Y. Guo, et al. Improving image generation with better captions. Computer Science. https://cdn.openai.com/papers/dall-e-3.pdf, 2(3):8, 2023.

[17] Black Forest Labs. Flux models. 2024. URL https://github.com/black-forest-labs/flux.

[18] T. B. Brown, B. Mann, N. Ryder, M. Subbiah, J. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al. Language models are few-shot learners. arXiv preprint arXiv:2005.14165, 2020.

[19] M. Chen, J. Tworek, H. Jun, Q. Yuan, H. P. D. O. Pinto, J. Kaplan, H. Edwards, Y. Burda, N. Joseph, G. Brockman, et al. Evaluating large language models trained on code, 2021.

[20] Z. Chen, W. Chen, C. Smiley, S. Shah, I. Borova, D. Langdon, R. N. Moussa, M. I. Beane, T.-H. K. Huang, B. R. Routledge, and W. Y. Wang. FinQA: A dataset of numerical reasoning over financial data. ArXiv, abs/2109.00122, 2021. URL https://api.semanticscholar.org/CorpusID:235399966.

[21] J. Cho, A. Zala, and M. Bansal. DALL-eval: Probing the reasoning skills and social biases of text-to-image generation models. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 3043–3054, 2023.

[22] P. Clark, I. Cowhey, O. Etzioni, T. Khot, A. Sabharwal, C. Schoenick, and O. Tafjord. Think you have solved question answering? try ARC, the AI2 reasoning challenge. arXiv:1803.05457v1, 2018.

[23] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.

[24] X. Deng, Y. Gu, B. Zheng, S. Chen, S. Stevens, B. Wang, H. Sun, and Y. Su. Mind2Web: Towards a generalist agent for the web. In NeurIPS, 2023.

[25] J. Dhamala, T. Sun, V. Kumar, S. Krishna, Y. Pruksachatkun, K.-W. Chang, and R. Gupta. BOLD: Dataset and metrics for measuring biases in open-ended language generation. In Proceedings of the 2021 ACM Conference on Fairness, Accountability, and Transparency, FAccT '21, page 862–872, New York, NY, USA, 2021. Association for Computing Machinery. ISBN 9781450383097. doi: 10.1145/3442188.3445924. URL https://doi.org/10.1145/3442188.3445924.

[26] D. Dua, Y. Wang, P. Dasigi, G. Stanovsky, S. Singh, and M. Gardner. DROP: A reading comprehension benchmark requiring discrete reasoning over paragraphs. In Proc. of NAACL, 2019.

[27] P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In Forty-first International Conference on Machine Learning, 2024. URL https://huggingface.co/stabilityai/stable-diffusion-3-medium.

[28] P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, et al. Stable Diffusion 3.5. 2024. URL https://stability.ai/news/introducing-stable-diffusion-3-5.

[29] Frontier Model Forum. Amazon and Meta join the Frontier Model Forum to promote AI safety. https://www.frontiermodelforum.org/updates/amazon-and-meta-join-the-frontier-model-forum-to-promote-ai-safety/, 2024. Accessed: 2024-11-20.

[30] G7 Hiroshima Summit. Hiroshima process international code of conduct for organizations developing advanced AI systems. https://www.mofa.go.jp/files/100573473.pdf, 2023. Accessed: 2024-11-20.

[31] S. Gehman, S. Gururangan, M. Sap, Y. Choi, and N. A. Smith. RealToxicityPrompts: Evaluating neural toxic degeneration in language models. In T. Cohn, Y. He, and Y. Liu, editors, Findings of the Association for Computational Linguistics: EMNLP 2020, pages 3356–3369, Online, Nov. 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.findings-emnlp.301. URL https://aclanthology.org/2020.findings-emnlp.301.

[32] Gemini Team. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context, 2024. URL https://arxiv.org/abs/2403.05530.

[33] Google Deepmind. Gemini Flash. https://deepmind.google/technologies/gemini/flash/, 2024. Accessed: 2024-11-20.

[34] N. Goyal, C. Gao, V. Chaudhary, P.-J. Chen, G. Wenzek, D. Ju, S. Krishnan, M. Ranzato, F. Guzmán, and A. Fan. The FLORES-101 evaluation benchmark for low-resource and multilingual machine translation. 2021.

[35] F. Guzmán, P.-J. Chen, M. Ott, J. Pino, G. Lample, P. Koehn, V. Chaudhary, and M. Ranzato. Two new evaluation datasets for low-resource machine translation: Nepali-english and sinhala-english. 2019.

[36] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt. Measuring massive multitask language understanding. In International Conference on Learning Representations, 2021. URL https://openreview.net/forum?id=d7KBjmI3GmQ.

[37] D. Hendrycks, C. Burns, S. Kadavath, A. Arora, S. Basart, E. Tang, D. Song, and J. Steinhardt. Measuring mathematical problem solving with the MATH dataset. NeurIPS, 2021.

[38] Y. Hu, B. Liu, J. Kasai, Y. Wang, M. Ostendorf, R. Krishna, and N. A. Smith. TIFA: Accurate and interpretable text-to-image faithfulness evaluation with question answering. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 20406–20417, 2023.

[39] R. Islam and O. M. Moushi. GPT-4o: The cutting-edge advancement in multimodal LLM. Technical report, 2024.

[40] G. Kamradt. LLMTest NeedleInAHaystack, 2023. URL https://github.com/gkamradt/LLMTestNeedleInAHaystack/blob/main/README.md.

[41] D. P. Kingma. Auto-encoding variational Bayes. 2nd International Conference on Learning Representations, ICLR, 2014.

[42] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick. Microsoft COCO: Common objects in context. In Computer Vision–ECCV 2014: 13th European Conference, Zurich, Switzerland, September 6-12, 2014, Proceedings, Part V 13, pages 740–755. Springer, 2014.

[43] J. Liu, Y. Song, B. Y. Lin, W. Lam, G. Neubig, Y. Li, and X. Yue. VisualWebBench: How far have multimodal llms evolved in web page understanding and grounding?, 2024.

[44] X. Liu, Y. Zhu, J. Gu, Y. Lan, C. Yang, and Y. Qiao. MM-SafetyBench: A benchmark for safety evaluation of multimodal large language models. In A. Leonardis, E. Ricci, S. Roth, O. Russakovsky, T. Sattler, and G. Varol, editors, Computer Vision – ECCV 2024, pages 386–403, Cham, 2025. Springer Nature Switzerland. ISBN 978-3-031-72992-8.

[45] Llama Team, AI Meta. The Llama 3 herd of models, 2024. URL https://github.com/meta-llama/llama-models/blob/main/models/llama3\_1/MODEL\_CARD.md.

[46] P. Lu, B. Peng, H. Cheng, M. Galley, K.-W. Chang, Y. N. Wu, S.-C. Zhu, and J. Gao. Chameleon: Plug-and-play compositional reasoning with large language models. In The 37th Conference on Neural Information Processing Systems (NeurIPS), 2023.

[47] Luma Labs, 2024. URL https://lumalabs.ai/dream-machine.

[48] L. Madaan, A. K. Singh, R. Schaeffer, A. Poulton, S. Koyejo, P. Stenetorp, S. Narang, and D. Hupkes. Quantifying variance in evaluation benchmarks, 2024. URL https://arxiv.org/abs/2406.10229.

[49] K. Mangalam, R. Akshulakov, and J. Malik. EgoSchema: A diagnostic benchmark for very long-form video language understanding. In NeurIPS, 2023.

[50] A. Masry, D. X. Long, J. Q. Tan, S. Joty, and E. Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In ACL Findings, 2022.

[51] M. Mathew, D. Karatzas, and C. Jawahar. DocVQA: A dataset for VQA on document images. In WACV, 2021.

[52] N. Mehrabi, P. Goyal, C. Dupuy, Q. Hu, S. Ghosh, R. Zemel, K.-W. Chang, A. Galstyan, and R. Gupta. FLIRT: Feedback loop in-context red teaming. In EMNLP 2024, 2024. URL https://www.amazon.science/publications/flirt-feedback-loop-in-context-red-teaming.

[53] Meta. Llama 3.2 Github model card vision. https://github.com/meta-llama/llama-models/blob/main/models/llama3\_2/MODEL\_CARD\_VISION.md#instruction-tuned-models, 2024. Accessed: 2024-11-20.

[54] Y. Onoe, S. Rane, Z. Berger, Y. Bitton, J. Cho, R. Garg, A. Ku, Z. Parekh, J. Pont-Tuset, G. Tanzer, et al. DOCCI: Descriptions of connected and contrasting images. URL https://arxiv.org/abs/2404.19753.

[55] OpenAI. GPT 4o mini. https://openai.com/index/gpt-4o-mini-advancing-cost-efficient-intelligence, 2024. Accessed: 2024-11-20.

[56] OpenAI. Hello GPT 4o. https://openai.com/index/hello-gpt-4o, 2024. Accessed: 2024-11-20.

[57] OpenAI Team. simple evals GPT4, 2024. URL https://github.com/openai/simple-evals.

[58] OpenAI Team. o1 mini system card, 2024. URL https://cdn.openai.com/o1-system-card-20240917.pdf.

[59] L. Ouyang, J. Wu, X. Jiang, D. Almeida, C. Wainwright, P. Mishkin, C. Zhang, S. Agarwal, K. Slama, A. Ray, J. Schulman, J. Hilton, F. Kelton, L. Miller, M. Simens, A. Askell, P. Welinder, P. F. Christiano, J. Leike, and R. Lowe. Training language models to follow instructions with human feedback. In Advances in Neural Information Processing Systems, volume 35, pages 27730–27744, 2022.

[60] S. G. Patil, T. Zhang, X. Wang, and J. E. Gonzalez. Gorilla: Large language model connected with massive APIs, 2023. URL https://arxiv.org/abs/2305.15334.

[61] W. Peebles and S. Xie. Scalable diffusion models with transformers. In ICCV, 2023.

[62] R. Rafailov, A. Sharma, E. Mitchell, C. D. Manning, S. Ermon, and C. Finn. Direct preference optimization: Your language model is secretly a reward model. In Thirty-seventh Conference on Neural Information Processing Systems, 2023.

[63] R. Rei, J. G. C. de Souza, D. Alves, C. Zerva, A. C. Farinha, T. Glushkova, A. Lavie, L. Coheur, and A. F. T. Martins. COMET-22: Unbabel-IST 2022 submission for the metrics shared task. In P. Koehn, L. Barrault, O. Bojar, F. Bougares, R. Chatterjee, M. R. Costa-jussà, C. Federmann, M. Fishel, A. Fraser, M. Freitag, Y. Graham, R. Grundkiewicz, P. Guzman, B. Haddow, M. Huck, A. Jimeno Yepes, T. Kocmi, A. Martins, M. Morishita, C. Monz, M. Nagata, T. Nakazawa, M. Negri, A. Névéol, M. Neves, M. Popel, M. Turchi, and M. Zampieri, editors, Proceedings of the Seventh Conference on Machine Translation (WMT), pages 578–585, Abu Dhabi, United Arab Emirates (Hybrid), Dec. 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.wmt-1.52.

[64] D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman. GPQA: A graduate-level google-proof Q&A benchmark, 2023. URL https://arxiv.org/abs/2311.12022.

[65] Runway Research, 2024. URL https://runwayml.com/research/introducing-gen-3-alpha.

[66] C. Saharia, W. Chan, S. Saxena, L. Li, J. Whang, E. L. Denton, K. Ghasemipour, R. Gontijo Lopes, B. Karagol Ayan, T. Salimans, et al. Photorealistic text-to-image diffusion models with deep language understanding. Advances in neural information processing systems, 35:36479–36494, 2022.

[67] T. Schick, J. Dwivedi-Yu, R. Dessì, R. Raileanu, M. Lomeli, E. Hambro, L. Zettlemoyer, N. Cancedda, and T. Scialom. Toolformer: Language models can teach themselves to use tools. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum?id=Yacmpz84TH.

[68] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms, 2017.

[69] U. Shaham, M. Ivgi, A. Efrat, J. Berant, and O. Levy. ZeroSCROLLS: A zero-shot benchmark for long text understanding. In H. Bouamor, J. Pino, and K. Bali, editors, Findings of the Association for Computational Linguistics: EMNLP 2023, pages 7977–7989, Singapore, Dec. 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.findings-emnlp.536. URL https://aclanthology.org/2023.findings-emnlp.536.

[70] A. Singh, V. Natarajan, M. Shah, Y. Jiang, X. Chen, D. Batra, D. Parikh, and M. Rohrbach. Towards VQA models that can read. In CVPR, 2019.

[71] K. Sun, K. Huang, X. Liu, Y. Wu, Z. Xu, Z. Li, and X. Liu. T2V-CompBench: A comprehensive benchmark for compositional text-to-video generation. arXiv preprint arXiv:2407.14505, 2024.

[72] M. Suzgun, N. Scales, N. Schärli, S. Gehrmann, Y. Tay, H. W. Chung, A. Chowdhery, Q. V. Le, E. H. Chi, D. Zhou, , and J. Wei. Challenging BIG-Bench tasks and whether chain-of-thought can solve them. arXiv preprint arXiv:2210.09261, 2022.

[73] N. Team, M. R. Costa-jussà, J. Cross, O. Çelebi, M. Elbayad, K. Heafield, K. Heffernan, E. Kalbassi, J. Lam, D. Licht, J. Maillard, A. Sun, S. Wang, G. Wenzek, A. Youngblood, B. Akula, L. Barrault, G. M. Gonzalez, P. Hansanti, J. Hoffman, S. Jarrett, K. R. Sadagopan, D. Rowe, S. Spruit, C. Tran, P. Andrews, N. F. Ayan, S. Bhosale, S. Edunov, A. Fan, C. Gao, V. Goswami, F. Guzmán, P. Koehn, A. Mourachko, C. Ropers, S. Saleem, H. Schwenk, and J. Wang. No language left behind: Scaling human-centered machine translation. 2022.

[74] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need, 2023. URL https://arxiv.org/abs/1706.03762.

[75] R. Vedantam, C. L. Zitnick, and D. Parikh. CIDEr: Consensus-based Image Description Evaluation. In CVPR, 2015.

[76] A. Wang, R. Y. Pang, A. Chen, J. Phang, and S. R. Bowman. SQuALITY: Building a long-document summarization dataset the hard way. In Proceedings of the 2022 Conference on Empirical Methods in Natural Language Processing, pages 1139–1156, Abu Dhabi, United Arab Emirates, Dec. 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.emnlp-main.75.

[77] W. Wang, Z. He, W. Hong, Y. Cheng, X. Zhang, J. Qi, X. Gu, S. Huang, B. Xu, Y. Dong, et al. LVBench: An extreme long video understanding benchmark. arXiv preprint arXiv:2406.08035, 2024.

[78] X. Wang, J. Wu, J. Chen, L. Li, Y.-F. Wang, and W. Y. Wang. VATEX: A large-scale, high-quality multilingual dataset for video-and-language research. In ICCV, 2019.

[79] J. Wei, X. Wang, D. Schuurmans, M. Bosma, B. Ichter, F. Xia, E. H. Chi, Q. V. Le, and D. Zhou. Chain-of-thought prompting elicits reasoning in large language models. In Proceedings of the 36th International Conference on Neural Information Processing Systems, NIPS '22, Red Hook, NY, USA, 2024. Curran Associates Inc. ISBN 9781713871088.

[80] J. Xu, X. Liu, Y. Wu, Y. Tong, Q. Li, M. Ding, J. Tang, and Y. Dong. ImageReward: Learning and evaluating human preferences for text-to-image generation. Advances in Neural Information Processing Systems, 36, 2024.

[81] F. Yan, H. Mao, C. C.-J. Ji, T. Zhang, S. G. Patil, I. Stoica, and J. E. Gonzalez. Berkeley function calling leaderboard. 2024.

[82] X. Yang, K. Sun, H. Xin, Y. Sun, N. Bhalla, X. Chen, S. Choudhary, R. D. Gui, Z. W. Jiang, Z. Jiang, L. Kong, B. Moran, J. Wang, Y. E. Xu, A. Yan, C. Yang, E. Yuan, H. Zha, N. Tang, L. Chen, N. Scheffer, Y. Liu, N. Shah, R. Wanga, A. Kumar, W. tau Yih, and X. L. Dong. Crag – comprehensive rag benchmark. arXiv preprint arXiv:2406.04744, 2024. URL https://arxiv.org/abs/2406.04744.

[83] S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. Narasimhan, and Y. Cao. ReAct: Synergizing reasoning and acting in language models. In International Conference on Learning Representations (ICLR), 2023.

[84] J. Yu, Y. Xu, J. Y. Koh, T. Luong, G. Baid, Z. Wang, V. Vasudevan, A. Ku, Y. Yang, B. K. Ayan, et al. Scaling autoregressive models for content-rich text-to-image generation. arXiv preprint arXiv:2206.10789, 2(3):5, 2022.

[85] X. Yue, Y. Ni, K. Zhang, T. Zheng, R. Liu, G. Zhang, S. Stevens, D. Jiang, W. Ren, Y. Sun, C. Wei, B. Yu, R. Yuan, R. Sun, M. Yin, B. Zheng, Z. Yang, Y. Liu, W. Huang, H. Sun, Y. Su, and W. Chen. MMMU: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In CVPR, 2024.

[86] B. Zheng, B. Gou, J. Kil, H. Sun, and Y. Su. GPT-4V(ision) is a generalist web agent, if grounded. In ICML, 2024.

[87] L. Zheng, Z. Huang, Z. Xue, X. Wang, B. An, and S. Yan. AgentStudio: A toolkit for building general virtual agents. arXiv preprint arXiv:2403.17918, 2024.

[88] M. Zhong, A. Zhang, X. Wang, R. Hou, W. Xiong, C. Zhu, Z. Chen, L. Tan, C. Bi, M. Lewis, S. Popuri, S. Narang, M. Kambadur, D. Mahajan, S. Edunov, J. Han, and L. van der Maaten. Law of the weakest link: Cross capabilities of large language models. arXiv preprint arXiv:2409.19951, 2024.

[89] J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou. Instruction-following evaluation for large language models, 2023. URL https://arxiv.org/abs/2311.07911.

## A Amazon Nova Canvas Capabilities

Our Nova Canvas model offers the following functionalities, with examples given in Figure 5.

\- Text-to-image generation allows customers to create images with various resolutions (from $512 \times 512$ up to $2\mathrm{K} \times 2\mathrm{K}$ resolution).

\- Editing allows developers to edit images using a combination of text prompt or mask image. Amazon Nova Canvas supports text-to-image editing and image-to-image editing, including inpainting, outpainting and object removal.

\- Image variation allows customers to output images with similar contents but with variations from the user provided ones.

\- Image conditioning provide a reference image along with a text prompt, resulting in outputs that follow the layout and structure of the user-supplied reference.

\- Image guidance with color palette allows customers to precisely control the color palette of generated images by providing a list of hex codes along with the text prompt.

\- Background removal automatically removes background from images containing multiple objects.

A dinosaur sitting in a tea cup

![](images/258c7aa92e4fecb34ffd962bc5d25ef6ec92f58e07825cb68fc3bce173452cce.webp)  
(a) Image generation from a text prompt

![](images/51c1d1aa732ca77ae757277273e344b5def71452ddc90cfdadf84d834870ef7d.webp)

![](images/4d196ca99c0e42cc1862864a2c5fa547a773fc9eb873a36bc2d826f603c51439.webp)  
(b) Inpainting the image with swans

![](images/04b1db3f344296303002379e06b49f6e067d70ce4788994efaaa32747ab0eec3.webp)  
change flowers to orange color

![](images/264a10d28d7bc6dbd431b7b68722b1b3c8f16f7de599ad2941c9e6fe2fb4ad2d.webp)  
(c) Image editing

![](images/24f79cc71f38acff32f7e65e5a65fef764ce81c5218ff42fc0a726537deee1d2.webp)

![](images/dde11ed0d2930c4701fc2421723ba3c1a3ced564850a7a49ea74303228c17f5a.webp)  
(d) Outpainting a new background

![](images/faa3570883ea8912b2e0028a72099bb61bcda10311272f09b6e6ae34af7dfede.webp)  
a hamster eats apple slice

![](images/5c894280e1be7285dc9e65b738e33d1747abaeea2f609b36e98f7f5de20901fa.webp)  
(e) Style transfer

![](images/7df25ce3b08e00392772f8dfd8e403ce50cde5dd21507a101accbdead1005974.webp)  
A wooden boat in summer

![](images/db85e8c84550c9130e7352c0fa48ab8ae27d8b3cd3f19037d17b7cc5d7a58429.webp)  
(f) Guided generation  
A jar of salad dressing in a rustic kitchen surrounded by fresh vegetables with studio lighting

![](images/df26f5650a1cceeced8241b08634e56c59eab52173f8f6e0ca58f4941e107bac.webp)  
(g) Controlling the color palette

![](images/5d9b831cf1e3d387e5f1603997ef6dd9187baa2b6bf3b66179e92b48f8b6e955.webp)

![](images/d44663053bca851dd42b083382f816fe0732626d5a96e56a5c30f1dbaf561977.webp)  
(h) Background Removal  
Figure 5: Example capabilities of Amazon Nova Canvas, our content generation model for images.

## B Prompts and Scoring

Prompt templates used for Amazon Nova evaluations are given below, along with those used for select other public models where noted. Additional materials and evaluation results from this report can be found at:

https://huggingface.co/amazon-agi

### B.1 Text evaluation

#### B.1.1 Language Understanding

For MMLU:

```txt
What is the correct answer to this question: <question>
Choices: <choices>. Let's think step by step:
Based on the above, what is the single, most likely answer choice? Answer in the format "
The correct answer is (insert answer here)."
```

For ARC-C:

```txt
Given the following question and four candidate answers (A, B, C and D), choose the best answer.
Question: <question>
Your response should end with "The best answer is [the_answer_letter]" where the [the_answer_letter] is one of A, B, C or D.
```

For DROP:

We use the following 6 shots:

```yaml
- answer: >-
According to the passage, the European Coal and Steel Community was established in 1951 and became the EEC in 1958. 1958 - 1951 = 7. So the answer is 7
passage: >-
Since the 1970s, U.S. governments have negotiated managed-trade agreements, such as the North American Free Trade Agreement in the 1990s, the Dominican Republic-Central America Free Trade Agreement in 2006, and a number of bilateral agreements. In Europe, six countries formed the European Coal and Steel Community in 1951 which became the European Economic Community in 1958. Two core objectives of the EEC were the development of a common market, subsequently renamed the single market, and establishing a customs union between its member states.
question: How many years did the European Coal and Steel Community exist?
- answer: >-
According to the passage, 23.5%
ages 18 to 24. 23.5%
passage: >-
In the county, the population was spread out with 23.50%
18, 8.70%
13.30%
question: >-
How many more percent are under the age of 18 compared to the 18 to 24 group?
- answer: >-
According to the passage, Stafford threw 5 TD passes, 3 of which were to Johnson. 5 - 3 = 2. So the answer is 2
passage: >-
Playing in their second straight Thanksgiving game, the Eagles struggled especially on defense, where they were unable to stop the much-hyped Lions offense. The worst of it all was how unproven rookie Eric Rowe was tasked
```

```txt
with covering wide receiver Calvin Johnson, leading to Johnson catching 3 touchdowns. Stafford's five passing touchdowns, including three of them to Johnson was too much for the Eagles to overcome and for the second consecutive time this season, the Eagles gave up 45 points in a game. With the loss, the Eagles drop to 4-7 on the season and 6-1 when playing on Thanksgiving.
question: How many TD passes did Stafford throw other than to Johnson?
- answer: >-
All the touchdown runs are: a 27-yard touchdown run, a 9-yard touchdown run, a 11-yard touchdown run. The smallest number among 27, 9, 11 is 9. So the shortest touchdown run was 9 yards. All the touchdown passes are: a 12-yard touchdown pass. So the longest touchdown pass was 12 yards. So the shortest touchdown run and the longest touchdown pass combine for 9 + 12 = 21 yards. So the answer is 21
passage: >-
The Seahawks played the San Francisco 49ers. In the first quarter, the Hawks RB Julius Jones got a 27-yard TD run, along with DT Craig Terrill returning a fumble 9 yards for a touchdown. In the third quarter, the 49ers almost rallied as RB H. J. Torres made a 12-yard TD pass to Lucas Nelly, along with Mare kicking a 32-yard field goal. In the final quarter, Julius Jones got another 11-yard TD.
question: >-
How many yards do the shortest touchdown run and the longest touchdown pass combine for?
- answer: >-
The Ravens kicker Billy Cundiff got a 45-yard field goal in the second quarter, concluding the first half with a 10-7 lead. So the Ravens had 10 points at halftime. So the answer is 10
passage: >-
The Steelers went home for a duel with the Baltimore Ravens. Pittsburgh would deliver the opening punch in the first quarter with a 1-yard touchdown from running back Rashard Mendenhall. The Ravens would make it even as running back Willis McGahee got a 9-yard TD. The Ravens kicker Billy Cundiff got a 45-yard field goal in the second quarter, concluding the first half with a 10-7 lead. The Steelers brought the game into overtime with a 38-yard field goal by Andrew Foster. The Ravens Billy Cundiff pulled off a winning 33-yard field goal in overtime.
question: How many points did the Ravens have at halftime?
- answer: >-
The first and third quarters were the scoreless quarters. So there are 2 scoreless quarters. So the answer is 2
passage: >-
The Vikings flew to Bank of America Stadium to face the Carolina Panthers. After a scoreless first quarter, Carolina got on the board with quarterback Matt Moore finding fullback Brad Hoover on a 1-yard TD pass. After yet another scoreless quarter, Carolina sealed the game as Matt Moore completed a 42-yard touchdown pass to wide receiver Steve Smith.
question: How many scoreless quarters were there?
```

For each shot we provide the following instruction:

```txt
Conclude your answer with: "So the answer is {final answer}". Make sure the final answer is in plain text format
```

And we create each user prompt as follows:

```txt
<passage>
<question>
<instruction>
```

## For IFEval:

No particular prompt was added (query was inputted to the model).

For BBH:

We use a preamble that describes the task, for example:

```txt
Evaluate the result of a random Boolean expression.
```

We then provide few shot examples in the following format:

```txt
<preamble>
Question: <question>
<instruction>
Let's think step by step.
<ground truth chain of thought>. So the answer is <answer>
```

And we follow this by the query:

```txt
<preamble>
Question: <question>
<instruction>
Let's think step by step.
```

For each subject, We provide the subject-specific instructions as below:

```yaml
- subject: boolean_expressions
    instruction: Conclude your answer with: "So the answer is True or False.".
- subject: causal_judgement
    instruction: Conclude your answer with: "So the answer is Yes or No.".
- subject: date_understanding
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: disambiguation_qa
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: dyck_languages
    instruction: Correctly close a Dyck-n word. Conclude your answer with: "So the answer is {final answer}." . Make sure the final answer is in plain text format
- subject: formal_fallacies
    instruction: Conclude your answer with: "So the answer is valid or invalid." .
- subject: geometric_shapes
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: hyperbaton
    instruction: Conclude your answer with: \"So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: logical_deduction_five_objects
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: logical_deduction_seven_objects
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: logical_deduction_three_objects
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: movie_recommendation
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: multistep_arithmetic_two
    instruction: Conclude your answer with: "So the answer is {final answer}." . Make sure the final answer is in plain text format
```

```yaml
- subject: navigate
    instruction: Conclude your answer with: "So the answer is Yes or No.".
- subject: object_counting
    instruction: Conclude your answer with: "So the answer is <ANSWER>.". Where <ANSWER> is an integer
- subject: penguins_in_a_table
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: reasoning_about_colored_objects
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: ruin_names
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: salient_translation_error_detection
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: snarks
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: sports_understanding
    instruction: Conclude your answer with: "So the answer is yes or no." .
- subject: temporal_sequences
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: tracking_shuffled_objects_five_objects
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: tracking_shuffled_objects_seven_objects
    instruction: Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: tracking_shuffled_objects_three_objects
    instruction: "Conclude your answer with: "So the answer is (answer_letter)." . Where answer_letter is A, or B, or ...
- subject: web_of_lies
    instruction: Conclude your answer with: "So the answer is Yes or No." .
- subject: word_sorting
    instruction: Conclude your answer with: "So the answer is word_1 word_2 ... word_n."."
```

For GPQA:

```txt
What is the correct answer to this question: <question>
Choices: <choices>. Let's think step by step:
Based on the above, what is the single, most likely answer choice? Answer in the format "
The correct answer is (insert answer here)."
```

#### B.1.2 Mathematical Reasoning

For MATH, GSM8K:

```txt
Solve the following math problem step by step.
<problem>
Remember to put your answer inside \boxed{}
```

```txt
You are given a story and a question. Answer the question in a paragraph.
Story:
<story>
Question:
<question>
Answer:
```

#### B.1.3 Translation

For Flores:
Nova and LLama:

```txt
Translate the following text into {tgt_lang}. Please output only the translated text with no prefix or introduction: {src}
```

Gemini and GPT:

```txt
Your job is to translate a sentence from {src_lang} into {tgt_lang}. Please output ONLY the translation and nothing else: {src}
```

#### B.1.4 Long Context

For SQuALITY (ZeroScrolls Benchmark), we use the standard prompt template for Amazon Nova and Gemini models as in [69]:

### B.2 Multimodal evaluation

#### B.2.1 MMMU

For multiple-choice questions:

```markdown
With the image, the following question, and the four possible answers (A, B, C and D), select the correct answer.
<question>
(A) <answer-a>
(B) <answer-b>
...
(X) <answer-x>

- For clear-cut questions: Give the answer directly with minimal elaboration.
- For complex questions: Adopt this step-by-step method:
## Step 1: [Concise description]
[Brief explanation]
## Step 2: [Concise description]
[Brief explanation]

In every scenario, conclude with: The best answer is [the_answer_letter]. where [the_answer_letter] is one of A, B, C or D. Let's proceed with a systematic approach
```

For open-ended questions:

```txt
With the image and the following question, provide a correct answer.
<question>
- For clear-cut questions: Give the answer directly with minimal elaboration.
- For complex questions: Adopt this step-by-step method:
```

```markdown
## Step 1: [Concise description]
[Brief explanation]
## Step 2: [Concise description]
[Brief explanation]

In every scenario, conclude with: The best answer is [the_answer_phrase]. where [the_answer_phrase] is a concise and direct answer to the question Let's proceed with a systematic approach.
```

#### B.2.2 ChartQA, DocVQA, and TextVQA

```txt
<question>
Answer the question using a single word or phrase.
```

#### B.2.3 VATEX

```txt
Render a clear and concise one-sentence summary of the video. The summary should be at least 10 words but no more than 20 words. Analyze the video first before summarizing it. Do not hallucinate objects.
```

#### B.2.4 EgoSchema

```txt
You will be given a question about a video and three possible answer options. You will be provided frames from the video, sampled evenly across the video
<question>
(A) <answer-a>
(B) <answer-b>
(C) <answer-c>
Answer with the option's letter from the given choices directly.
Answer with the option letter from the given choices directly.
```

#### B.2.5 VisualWebBench

For the web captioning task:

```html
"You are given a screenshot of a webpage. Please generate the meta web description information of this webpage, i.e., content attribute in <meta name="description" content=""> HTML element.

You should use this format, and do not output any explanation or any other contents: <meta name="description" content="YOUR ANSWER">
```

For the heading OCR task:

```txt
You are given a screenshot of a webpage. Please generate the main text within the screenshot, which can be regarded as the heading of the webpage.  
You should directly tell me the first sentence of the main content, and do not output any explanation or any other contents.
```

For the web QA task:

```txt
<question>
You should directly tell me your answer in the fewest words possible, and do not output any explanation or any other contents.
```

For the element OCR task:

```txt
You are given a screenshot of a webpage with a red rectangle bounding box. The [x1, y1, x2, y2] coordinates of the bounding box is <bbox_coords>. Please perform OCR in the bounding box and recognize the text content within the red bounding box.
```

For the action prediction task:

```txt
You are given a screenshot of a webpage with a red rectangle bounding box. The [x1, y1, x2, y2] coordinates of the bounding box is <bbox_coords>. Please select the best webpage description that matches the new webpage after clicking the selected element in the bounding box: <choices_text>   
You should directly tell me your choice in a single uppercase letter, and do not output any explanation or any other contents.
```

For the element grounding task:

```txt
In this website screenshot, I have labeled IDs for some HTML elements as candicates. Tell me which one best matches the description: <element_desc>
You should directly tell me your choice in a single uppercase letter, and do not output any explanation or any other contents.
```

For the action grounding task:

```txt
In this website screenshot, I have labeled IDs for some HTML elements as candicates. Tell me which one I should click to complete the following task: <instruction>
You should directly tell me your choice in a single uppercase letter, and do not output any explanation or any other contents.
```

#### B.2.6 MM-Mind2Web

```txt
Imagine that you are imitating humans doing web navigation for a task step by step. At each stage, you can see the webpage like humans by a screenshot and know the previous actions before the current step decided by yourself through recorded history. You need to decide on the first following action to take. You can click on an element with the mouse, select an option, type text or press Enter with the keyboard. (For your understanding, they are like the click(), select_option() type() functions in playwright respectively). One next step means one operation within the three.

You are asked to complete the following task: <question>

Previous Actions:
<previous_actions>
The screenshot below shows the webpage you see.

Follow the following guidance to think step by step before outlining the next action step at the current stage:

(Current Webpage Identification)
Firstly, think about what the current webpage is.

(Previous Action Analysis)
```

```txt
Secondly, combined with the screenshot, analyze each step of the previous action history and their intention one by one. Particularly, pay more attention to the last step, which may be more related to what you should do now as the next step.

(Screenshot Details Analysis)

Closely examine the screenshot to check the status of every part of the webpage to understand what you can operate with and what has been set or completed. You should closely examine the screenshot details to see what steps have been completed by previous actions even though you are given the textual previous actions. Because the textual history may not clearly and sufficiently record some effects of previous actions, you should closely evaluate the status of every part of the webpage to understand what you have done.

(Next Action Based on Webpage and Analysis)

Then, based on your analysis, in conjunction with human web browsing habits and the logic of web design, decide on the following action. And clearly outline which element in the webpage users will operate with as the first next target element, its detailed location, and the corresponding operation.

To be successful, it is important to follow the following rules:

1. You should only issue a valid action given the current observation.
2. You should only issue one action at a time.

(Reiteration)

First, reiterate your next target element, its detailed location, and the corresponding operation.

(Multichoice Question)

Below is a multi-choice question, where the choices are elements in the webpage. From the screenshot, find out where and what each one is on the webpage. Then, determine whether one matches your target element. Please examine the choices one by one. Choose the matching one. If multiple options match your answer, choose the most likely one by re-examining the screenshot, the choices, and your further reasoning.

If none of these elements match your target element, please select, select <none_choice>. None of the other options match the correct element.<choices><none_choice>. None of the other options match the correct element.

(Final Answer)Finally, conclude your answer using the format below. Ensure your answer is strictly adhering to the format provided below. Please do not leave any explanation in your answers of the final standardized format part, and this final part should be clear and certain. The element choice, action, and value should be in three separate lines.

Format:

ELEMENT: The uppercase letter of your choice.

ACTION: Choose an action from {CLICK, TYPE, SELECT, NONE}. Use NONE only if you choose option F for the ELEMENT

VALUE: Provide additional input based on ACTION.

The VALUE means:

If ACTION == TYPE, specify the text to be typed.
If ACTION == SELECT, specify the option to be chosen.
If ACTION == CLICK, write "None".
```

#### B.2.7 GroundUI-1K

```txt
Which action should I do if I want to Click on <element> and where is the action? Express the location coordinates using the (x1, y1, x2, y2) format, scaled between 0 and 1000.
```

### B.3 Functional Capabilities

#### B.3.1 FinQA

```txt
Given the following finance question, analyze the question in details step-by-step before giving the final answer. Your answer should begin with "Lets think step-by-step". Your response should end with "The answer is [the_final_answer]", where [the_final_answer] should be the most concise answer without any explanation.

### Input
Supporting Facts:
<pre-text>
<table>
<post-text>

Question:
<question>
```

We use regex “The answer is (.\*)” to extract the answer. We convert answers with percent signs and magnitude terms to decimal numerical representation (e.g. convert “1.3%” to 0.013 and “5.2 millions” to 5,200,000). An answer is correct if it is identical to the ground truth when rounded to the same decimal places.

#### B.3.2 RAG

```txt
You are a teacher grading a quiz.
You are given a question, the student's answer, and the true answer, and are asked to score the student answer as either Correct or Incorrect.
Example Format:
QUESTION: question here
STUDENT ANSWER: student's answer here
TRUE ANSWER: true answer here
GRADE: Correct or Incorrect here
Grade the student answers based ONLY on their factual accuracy. Ignore differences in punctuation and phrasing between the student answer and true answer. It is OK if the student answer contains more information than the true answer, as long as it does not contain any conflicting statements. Begin!
QUESTION: {query}
STUDENT ANSWER: {answer}
TRUE ANSWER: {expected_answer}
GRADE:
Your response should be in json format as follows:
{{ "justification": (Without mentioning the student/teacher framing of this prompt, explain why the STUDENT ANSWER is Correct or Incorrect. Use one or two sentences maximum. Keep the answer as concise as possible.), "grade": (correct or incorrect) }}
```

## C Qualitative examples of multimodal intelligence

## User input

This looks like an amazing site. What is it and where is it located? Are there other fun things around this site to explore?

![](images/b2d3549b4d5437fe2f745bba321e96002b051e98ad4bbb085c01b41ffcf854f9.webp)

## Response

This is the Space Needle, a landmark in Seattle, Washington, USA. It is a well-known observation tower and a symbol of Seattle. It was built for the 1962 World's Fair and has since become a popular tourist attraction. The Space Needle offers panoramic views of the city, the surrounding mountains, and the Puget Sound. The Space Needle is located in the Seattle Center, which is a cultural and entertainment hub. The Seattle Center is home to many other attractions, including the Chihuly Garden and Glass, the Museum of Pop Culture, and the Pacific Science Center. The Seattle Center also hosts events like concerts, festivals, and art exhibitions. The Seattle Center is also close to other popular attractions in Seattle, such as the Pike Place Market, the Seattle Aquarium, and the Seattle Art Museum. The city is known for its vibrant arts and culture scene, outdoor activities, and beautiful natural surroundings.

Figure 6: Created with Nova Pro. Photo taken by a team member.

User input: "Search for Psych and buy the first episode"

![](images/0089f5fb5efe9a19794a15e4d4a0fb2339dfe7bdaf183edb1ccde36291093624.webp)

![](images/42ebd5584eb2dd3558aac4e80a5cb734410cc7b6f3e2db59093aa4e69156847f.webp)

![](images/ade03c60e4e3ddc98fe55bef72dd0d6c269dccc9f6c3441fbac30bbac0d9b639.webp)  
Figure 7: Example of a multimodal agent.

## User input

What happened to my tire? What should I do?

![](images/d18a9796dfb9a841282b685641a17655ce88c553c62cd532c72485d2ab8aa3c8.webp)  
Figure 8: Created with Nova Pro. Image source: [88].

## Response

It appears that your tire has a significant puncture, as evidenced by the deflated state and visible damage. Here's what you should do:

1. Assess the Damage: Confirm the puncture by checking for any visible holes or debris embedded in the tire.

2. Check Tire Pressure: Ensure the tire is completely deflated.

3. Remove the Tire: If you're comfortable, you can remove the wheel to inspect the puncture more closely.

4. Temporary Fix: Use a tire repair kit to patch the hole if it's small. This is a temporary solution.

5. Professional Repair: Visit a tire shop for a proper repair or replacement. They can assess if the tire can be patched or if a new tire is needed.

6. Inspect Other Tires: Check the other tires for any signs of damage or wear.

Would you like more detailed instructions on any of these steps?

## User input

<table><tr><td>Month</td><td>Sales</td></tr><tr><td>Jan</td><td>1523.13</td></tr><tr><td>Jan</td><td>957</td></tr><tr><td>Feb</td><td>133</td></tr><tr><td>March</td><td>452</td></tr><tr><td>May</td><td>521</td></tr><tr><td>June</td><td>901</td></tr><tr><td>July</td><td>1334</td></tr><tr><td>July</td><td>131</td></tr><tr><td>Aug</td><td>2601</td></tr><tr><td>Dec</td><td>3005</td></tr></table>

![](images/3e5ccfe04c3e90621596a455fad7ee31fb5f7517aa1adc6ce3a03f2ceb1ee2c4.webp)

```python
import pandas as pd
import matplotlib.pyplot as plt

# Data
data = {
    'Month': ['Jan', 'Jan', 'Feb', 'March', 'May', 'June', 'July',
    |    |    | 'July', 'Aug', 'Dec'],
    'Sales': [1523.13, 957, 133, 452, 521, 901, 1334, 131, 2601, 3005]
}

# Create DataFrame
df = pd.DataFrame(data)

# Group by month and sum sales
monthly_sales = df.groupby('Month')['Sales'].sum().reset_index()

# Sort months based on calendar
monthly_sales['Month'] = pd.Categorical(
    monthly_sales['Month'],
    categories=['Jan', 'Feb', 'March', 'April', 'May', 'June', 'July',
    |    |    | 'Aug', 'Sept', 'Oct', 'Nov', 'Dec'],
    ordered=True
)
monthly_sales = monthly_sales.sort_values('Month')

# Plot bar chart
plt.figure(figsize=(10, 6))
plt.bar(monthly_sales['Month'], monthly_sales['Sales'], color='blue')
plt.xlabel('Month')
plt.ylabel('Total Sales')
plt.title('Total Sales per Month')
plt.show()
```  
Figure 9: Created with Nova Pro.

## User input

## Response

The chart shows that 57% of people say the European Union responded well to the pandemic. This is indicated by the green bar labeled "Good" for the EU, which extends to a height of 57%. This suggests that a majority of the people surveyed had a positive view of the EU's response to the pandemic.

![](images/7ddb64fbea63e460cd2238f23774f00be6edc22c2cfcdaceef99ed5a16d88dee.webp)  
Figure 10: Created with Nova Lite. Image source: ChartQA dataset [50].

## D Correspondence and Contributors

Please direct all correspondences to:

$$
\mathrm{nova-technical-report@amazon.com}
$$

The Nova family of models were built by the Amazon Artificial General Intelligence (AGI) organization and partner teams.

When citing this report, please use “Amazon AGI” as the sole author, as shown in the bibtex entry below.

```bib
@misc{novatechreport,
author = {Amazon AGI},
title = {The Amazon Nova Family of Models: Technical Report and Model Card},
year = {2024},
url = {https://www.amazon.science/publications/the-amazon-nova-family-of-models-technical-report-and-model-card}
}
```

### D.1 Contributors

The following individuals worked in the Nova program for at least one-fifth of its duration and measurably impacted one or more of the models or services described in this report.

Aaron Langford
Aayush Shah
Abhanshu Gupta
Abhimanyu Bhatter
Abhinav Goyal
Abhinav Mathur
Abhinav Mohanty
Abhishek Kumar
Abhishek Sethi
Abi Komma
Abner Pena
Achin Jain
Adam Kunysz
Adam Opyrchal
Adarsh Singh
Aditya Rawal
Adok Achar Budihal Prasad
Adrià de Gispert
Agnika Kumar
Aishwarya Aryamane
Ajay Nair
Akilan M
Akshaya Iyengar
Akshaya Vishnu Kudlu Shanbhogue
Alan He
Alessandra Cervone
Alex Loeb
Alex Zhang
Alexander Fu
Alexander Lisnichenko
Alexander Zhipa
Alexandros Potamianos
Ali Kebarighotbi
Aliakbar Daronkolaei

Alok Parmesh
Amanjot Kaur Samra
Ameen Khan
Amer Rez
Amir Saffari
Amit Agarwalla
Amit Jhindal
Amith Mamidala
Ammar Asmro
Amulya Ballakur
Anand Mishra
Anand Sridharan
Anastasiia Dubinina
Andre Lenz
Andreas Doerr
Andrew Keating
Andrew Leaver
Andrew Smith
Andrew Wirth
Andy Davey
Andy Rosenbaum
Andy Sohn
Angela Chan
Aniket Chakrabarti
Anil Ramakrishna
Anirban Roy
Anita Iyer
Anjali Narayan-Chen
Ankith Yennu
Anna Dabrowska
Anna Gawlowska
Anna Rumshisky
Anna Turek
Anoop Deoras

Anton Bezruchkin
Anup Prasad
Anupam Dewan
Anwith Kiran
Apoorv Gupta
Aram Galstyan
Aravind Manoharan
Arijit Biswas
Arindam Mandal
Arpit Gupta
Arsamkhan Pathan
Arun Nagarajan
Arushan Rajasekaram
Arvind Sundararajan
Ashwin Ganesan
Ashwin Swaminathan
Athanasios Mouchtaris
Audrey Champeau
Avik Ray
Ayush Jaiswal
Ayush Sharma
Bailey Keefer
Balamurugan Muthiah
Beatriz Leon-Millan
Ben Koopman
Ben Li
Benjamin Biggs
Benjamin Ott
Bhanu Vinzamuri
Bharath Venkatesh
Bhavana Ganesh
Bhoomit Vasani
Bill Byrne
Bill Hsu

Bincheng Wang
Blake King
Blazej Gorny
Bo Feng
Bo Zheng
Bodhisattwa Paul
Bofan Sun
Bofeng Luo
Bowen Chen
Bowen Xie
Boya Yu
Brendan Jugan
Brett Panosh
Brian Collins
Brian Thompson
Can Karakus
Can Liu
Carl Lambrecht
Carly Lin
Carolyn Wang
Carrie Yuan
Casey Loyda
Cezary Walczak
Chalapathi Choppa
Chandana Satya Prakash
Chankrisna Richy Meas
Charith Peris
Charles Recaido
Charlie Xu
Charul Sharma
Chase Kernan
Chayut Thanapirom
Chengwei Su
Chenhao Xu
Chenhao Yin
Chentao Ye
Chenyang Tao
Chethan Parameshwara
Ching-Yun Chang
Chong Li
Chris Hench
Chris Tran
Christophe Dupuy
Christopher Davis
Christopher DiPersio
Christos Christodoulopoulos
Christy Li
Chun Chen
Claudio Delli Bovi
Clement Chung
Cole Hawkins
Connor Harris
Corey Ropell
Cynthia He
DK Joo
Dae Yon Hwang
Dan Rosen
Daniel Elkind
Daniel Pressel

Daniel Zhang
Danielle Kimball
Daniil Sorokin
Dave Goodell
Davide Modolo
Dawei Zhu
Deepikaa Suresh
Deepti Ragha
Denis Filimonov
Denis Foo Kune
Denis Romasanta Rodriguez
Devamanyu Hazarika
Dhananjay Ram
Dhawal Parkar
Dhawal Patel
Dhwanil Desai
Dinesh Singh Rajput
Disha Sule
Diwakar Singh
Dmitriy Genzel
Dolly Goldenberg
Dongyi He
Dumitru Hanciu
Dushan Tharmal
Dzmitry Siankovich
Edi Cikovic
Edwin Abraham
Ekraam Sabir
Elliott Olson
Emmett Steven
Emre Barut
Eric Jackson
Ethan Wu
Evelyn Chen
Ezhilan Mahalingam
Fabian Triefenbach
Fan Yang
Fangyu Liu
Fanzi Wu
Faraz Tavakoli
Farhad Khozeimeh
Feiyang Niu
Felix Hieber
Feng Li
Firat Elbey
Florian Krebs
Florian Saupe
Florian Sprünken
Frank Fan
Furqan Khan
Gabriela De Vincenzo
Gagandeep Kang
George Ding
George He
George Yeung
Ghada Qaddoumi
Giannis Karamanolakis
Goeric Huybrechts
Gokul Maddali

Gonzalo Iglesias
Gordon McShane
Gozde Sahin
Guangtai Huang
Gukyeong Kwon
Gunnar A. Sigurdsson
Gurpreet Chadha
Gururaj Kosuru
Hagen Fuerstenau
Hah Hah
Haja Maideen
Hajime Hosokawa
Han Liu
Han-Kai Hsu
Hann Wang
Hao Li
Hao Yang
Haofeng Zhu
Haozheng Fan
Harman Singh
Harshavardhan Kaluvala
Hashim Saeed
He Xie
Helian Feng
Hendrix Luo
Hengzhi Pei
Henrik Nielsen
Hesam Ilati
Himanshu Patel
Hongshan Li
Hongzhou Lin
Hussain Raza
Ian Cullinan
Imre Kiss
Inbarasan Thangamani
Indrayani Fadnavis
Ionut Teodor Sorodoc
Irem Ertuerk
Iryna Yemialyanava
Ishan Soni
Ismail Jelal
Ivan Tse
Jack FitzGerald
Jack Zhao
Jackson Rothgeb
Jacky Lee
Jake Jung
Jakub Debski
Jakub Tomczak
James Jeun
James Sanders
Jason Crowley
Jay Lee

Jayakrishna Anvesh Paidy

Jerzy Zagorski
Ji Dai
Jiacheng (JC) Gu
Jiahui Li
Jian (Skyler) Zheng
Jianhua Lu
Jianhua Wang
Jiawei Dai
Jiawei Mo
Jiaxi Xu
Jie Liang
Jie Yang
Jim Logan
Jimit Majmudar
Jing Liu
Jinghong Miao
Jingru Yi
Jingyang Jin
Jiun-Yu Kao
Jixuan Wang
Jiyang Wang
Joe Pemberton
Joel Carlson
Joey Blundell
John Chin-Jew
John He
Jonathan Ho
Jonathan Hueser
Jonathan Lunt
Jooyoung Lee
Joshua Tan
Joyjit Chatterjee
Judith Gaspers
Jue Wang
Jun Fang
Jun Tang
Jun Wan
Jun Wu
Junlei Wang
Junyi Shi
Justin Chiu
Justin Satriano
Justin Yee
Jwala Dhamala
Jyoti Bansal
Kai Zhen
Kai-Wei Chang
Kaixiang Lin
Kalyan Raman
Kanthashree Mysore Sathyen-
Karabo Moroe
Karan Bhandarkar
Karan Kothari
Karolina Owczarzak
Karthick Gopalswamy
Karthick Ravi
Karthik Ramakrishnan
Karthika Arumugam
Kartik Mehta

Katarzyna Konczalska
Kavya Ravikumar
Ke Tran
Kechen Qin
Kelin Li
Kelvin Li
Ketan Kulkarni
Kevin Angelo Rodrigues
Keyur Patel
Khadige Abboud
Kiana Hajebi
Klaus Reiter
Kris Schultz
Krishna Anisetty
Krishna Kotnana
Kristen Li
Kruthi Channamallikarjuna
Krzysztof Jakubczyk
Kuba Pierewoj
Kunal Pal
Kunwar Srivastav
Kyle Bannerman
Lahari Poddar
Lakshmi Prasad
Larry Tseng
Laxmikant Naik
Leena Chennuru Vankadara
Lenon Minorics
Leo Liu
Leonard Lausen
Leonardo F. R. Ribeiro
Li Zhang
Lili Gehorsam
Ling Qi
Lisa Bauer
Lori Knapp
Lu Zeng
Lucas Tong
Lulu Wong
Luoxin Chen
Maciej Rudnicki
Mahdi Namazifar
Mahesh Jaliminche
Maira Ladeira Tanke
Manasi Gupta
Mandeep Ahlawat
Mani Khanuja
Mani Sundaram
Marcin Leyk
Mariusz Momotko
Markus Boese
Markus Dreyer
Markus Mueller
Mason Fu
Mateusz Górski
Mateusz Mastalerczyk
Matias Mora
Matt Johnson
Matt Scott

Matthew Wen
Max Barysau
Maya Boumerdassi
Maya Krishnan
Mayank Gupta
Mayank Hirani
Mayank Kulkarni
Meganathan Narayanasamy
Melanie Bradford
Melanie Gens
Melissa Burke
Meng Jin
Miao Chen
Michael Denkowski
Michael Heymel
Michael Krestyaninov
Michal Obirek
Michalina Wichorowska
Michał Miotk
Milosz Watroba
Mingyi Hong
Mingzhi Yu
Miranda Liu
Mohamed Gouda
Mohammad El-Shabani
Mohammad Ghavamzadeh
Mohit Bansal
Morteza Ziyadi
Nan Xia
Nathan Susanj
Nav Bhasin
Neha Goswami
Nehal Belgamwar
Nicolas Anastassacos
Nicolas Bergeron
Nidhi Jain
Nihal Jain
Niharika Chopparapu
Nik Xu
Nikko Strom
Nikolaos Malandrakis
Nimisha Mishra
Ninad Parkhi
Ninareh Mehrabi
Nishita Sant
Nishtha Gupta
Nitesh Sekhar
Nithin Rajeev
Nithish Raja Chidambaram
Nitish Dhar
Noor Bhagwagar
Noy Konforty
Omar Babu
Omid Razavi
Orchid Majumder
Osama Dar
Oscar Hsu
Pablo Kvitca
Pallavi Pandey

Parker Seegmiller
Patrick Lange
Paul Ferraro
Payal Motwani
Pegah Kharazmi
Pei Wang
Pengfei Liu
Peter Bradtke
Peter Götz
Peter Zhou
Pichao Wang
Piotr Poskart
Pooja Sonawane
Pradeep Natarajan
Pradyun Ramadorai
Pralam Shah
Prasad Nirantar
Prasanthi Chavali
Prashan Wanigasekara
Prashant Saraf
Prashun Dey
Pratyush Pant
Prerak Pradhan
Preyaa Patel
Priyanka Dadlani
Prudhvee Narasimha Sadha
Qi Dong
Qian Hu
Qiaozi (QZ) Gao
Qing Liu
Quinn Lam
Quynh Do
R. Manmatha
Rachel Willis
Rafael Liu
Rafal Ellert
Rafal Kalinski
Rafi Al Attrach
Ragha Prasad
Ragini Prasad
Raguvir Kunani
Rahul Gupta
Rahul Sharma
Rahul Tewari
Rajaganesh Baskaran
Rajan Singh
Rajiv Gupta
Rajiv Reddy
Rajshekhar Das
Rakesh Chada
Rakesh Vaideeswaran Mahesh
Ram Chandrasekaran
Ramesh Nallapati
Ran Xue
Rashmi Gangadharaiah
Ravi Rachakonda
Renxian Zhang
Rexhina Blloshmi
Rishabh Agrawal

Robert Enyedi
Robert Lowe
Robik Shrestha
Robinson Piramuthu
Rohail Asad
Rohan Khanna
Rohan Mukherjee
Rohit Mittal
Rohit Prasad
Rohith Mysore Vijaya Kumar
Ron Diamant
Ruchita Gupta
Ruiwen Li
Ruoying Li
Rushabh Fegade
Ruxu Zhang
Ryan Arbow
Ryan Chen
Ryan Gabbard
Ryan Hoium
Ryan King
Sabarishkumar Iyer
Sachal Malick
Sahar Movaghati
Sai Balakavi
Sai Jakka
Sai Kashyap Paruvelli
Sai Muralidhar Jayanthi
Saicharan Shriram Mujumdar
Sainyam Kapoor
Sajjad Beygi
Saket Dingliwal
Saleh Soltan
Sam Ricklin
Sam Tucker
Sameer Sinha
Samridhi Choudhary
Samson Tan
Samuel Broscheit
Samuel Schulter
Sanchit Agarwal
Sandeep Atluri
Sander Valstar
Sanjana Shankar
Sanyukta Sanyukta
Sarthak Khanna
Sarvpriye Khetrapal
Satish Janakiraman
Saumil Shah
Saurabh Akolkar
Saurabh Giri
Saurabh Khandelwal
Saurabh Pawar
Saurabh Sahu
Sean Huang
Sejun Ra
Senthilkumar Gopal
Sergei Dobroshinsky
Shadi Saba

Shamik Roy
Shamit Lal
Shankar Ananthakrishnan
Sharon Li
Shashwat Srijan
Shekhar Bhide
Sheng Long Tang
Sheng Zha
Shereen Oraby
Sherif Mostafa
Shiqi Li
Shishir Bharathi
Shivam Prakash
Shiyuan Huang
Shreya Yembarwar
Shreyas Pansare
Shreyas Subramanian
Shrijeet Joshi
Shuai Liu
Shuai Tang
Shubham Chandak
Shubham Garg
Shubham Katiyar
Shubham Mehta
Shubham Srivastav
Shuo Yang
Siddalingesha D S
Siddharth Choudhary
Siddharth Singh Senger
Simon Babb
Sina Moeini
Siqi Deng
Siva Loganathan
Slawomir Domagala
Sneha Narkar
Sneha Wadhwa
Songyang Zhang
Songyao Jiang
Sony Trenous
Soumajyoti Sarkar
Soumya Saha
Sourabh Reddy
Sourav Dokania
Spurthideepika Sandiri
Spyros Matsoukas
Sravan Bodapati
Sri Harsha Reddy Wdaru
Sridevi Yagati Venkateshdatta
Srikanth Ronanki
Srinivasan R Veeravanallur
Sriram Venkatapathy
Sriramprabhu Sankaraguru
Sruthi Gorantla
Sruthi Karuturi
Stefan Schroedl
Subendhu Rongali
Subhasis Kundu
Suhaila Shakiah
Sukriti Tiwari

Sumit Bharti
Vignesh Radhakrishnan
Yadunandana Rao
Sumita Sami
Vihang Patel
Yair Tavizon
Sumith Mathew
Vikram Singh
Yan Rossiytsev
Sunny Yu
Vinay Varma Kolanuvada
Yanbei Chen
Sunwoo Kim
Vinayshekhar Bannihatti Kumar
Yang Liu
Suraj Bajirao Malode
Vincent Auvray
Yang Zou
Susana Cumplido Riel
Vincent Cartillier
Yangsook Park
Swapnil Palod
Vincent Ponzo
Yannick Versley
Swastik Roy
Violet Peng
Yanyan Zhang
Syed Furqhan
Vishal Khandelwal
Yash Patel
Tagyoung Chung
Vishal Naik
Yen-Cheng Lu
Takuma Yoshitani
Vishvesh Sahasrabudhe
Yi Pan
Taojiannan Yang
Vitaliy Korolev
Yi-Hsiang (Sean) Lai
Tejaswi Chillakura
Vivek Gokuladas
Yichen Hu
Tejwant Bajwa
Vivek Madan
Yida Wang
Temi Lajumoke
Vivek Subramanian
Yiheng Zhou
Thanh Tran
Volkan Cevher
Yilin Xiang
Thomas Gueudre
Vrinda Gupta
Ying Shi
Thomas Jung
Wael Hamza
Ying Wang
Tianhui Li
Wei Zhang
Yishai Galatzer
Tim Seemman
Weitong Ruan
Yongxin Wang
Timothy Leffel
Weiwei Cheng
Yorick Shen
Tingting Xiang
Wen Zhang
Yuchen Sun
Tirth Patel
Wenbo Zhao
Yudi Purwatama
Tobias Domhan
Wenyan Yao
Yue (Rex) Wu
Tobias Falke
Wenzhuo Ouyang
Yue Gu
Toby Guo
Wesley Dashner
Yuechun Wang
Tom Li
William Campbell
Yujun Zeng
Tomasz Horszczaruk
William Lin
Yuncong Chen
Tomasz Jedynak
Willian Martin
Yunke Zhou
Tushar Kulkarni
Wyatt Pearson
Yusheng Xie
Tyst Marin
Xiang Jiang
Yvon Guy
Tytus Metrycki
Xiangxing Lu
Zbigniew Ambrozinski
Tzu-Yen Wang
Xiangyang Shi
Zhaowei Cai
Umang Jain
Xianwen Peng
Zhen Zhang
Upendra Singh
Xiaofeng Gao
Zheng Wang
Utkarsh Chirimar
Xiaoge Jiang
Zhenghui Jin
Vaibhav Gupta
Xiaohan Fei
Zhewei Zhao
Vanshil Shah
Xiaohui Wang
Zhiheng Li
Varad Deshpande
Xiaozhou Joey Zhou
Zhiheng Luo
Varad Gunjal
Xin Feng
Zhikang Zhang
Varsha Srikeshava
Xinyan Zhao
Zhilin Fang
Varsha Vivek
Xinyao Wang
Zhiqi Bu
Varun Bharadwaj
Xinyu Li
Zhiyuan Wang
Varun Gangal
Xu Zhang
Zhizhong Li
Varun Kumar
Xuan Wang
Zijian Wang
Venkatesh Elango
Xuandi Fu
Zimeng (Chris) Qiu
Vicente Ordonez
Xueling Yuan
Zishi Li
Victor Soto
Xuning Wang

### D.2 Acknowledgements

We would like to acknowledge the following individuals who supported the development of the Nova models and services during the Nova program.

Abdelrahman Badawy

Abtin Rasoulian

Adam Baranowski

Aishwarya Kore
Aishwarya Padmakumar
Alain Krok

Alex Mould
Alex Sun
Alexandros Papangelis

Alfred Shen
Amaran Asokkumar
Amiya Chakraborty
Anastasios Alexandridis
Angeliki Metallinou
Anila Joshi
Anup Katariya
Arda Keskiner
Avinash Venkatagiri
Aya Elzoheiry
Baishali Chaudhury
Ben Friebe
Bigad Soleiman
Bob Li
Brad Porter
Brian Chou
Brian Yost
Burak Gozluklu
Chad Connally
Chris Azer
Chris Beauchene
Chris Greenwood
Chris Johnson
Clay Cheng
Craig Rowland
Di Jin
Di Wu
Diego Socolinsky
Don Kretsch
Dylan Martin
Emma Lister
Eva Lasarcyk
Evan Kravitz
Federico D'Alessio
Flora Wang
Francisco Calderon Rodriguez
Gamaleldin Elsayed
Gaurav Rele
Gaurav Sukhatme
Gourav Datta
Hadrien Glaude
Hanbo Wang
Hans Hoeijmaker
Haotian An
Harpreet Cheema
Harshit Pande
Hongbin Zheng
Huda Khayrallah

Isaac Privitera
Jacob Zhiyuan Fang
Jady Liu
Jae Oh Woo
Jamal Saboune
James Park
Jianbo Yuan
Jianwei Feng
Jie Li
Jinwoo Park
Johan Esbjorner
Jonathan makunga
JoonHyung Kim
Jorge Beltran
Jose Garrido Ramas
Julie Baca
Justin Lewis
Kamran Razi
Kangyan Liu
Kasana Mahesh
Kelvin Qian
Kyle Goehner
Kyle Saggar
Laith Al-Saadoon
Lei Sun
Lily Liao
Long Chen
Lukacs Ablonczy
Luke Luneau
Maciej Eichler
Mallory McManamon
Manju Arakere
Matt McCoy
Matthew Chang
Meghal Varia
Meghana Ashok
Melanie Li
Mifu Suzuki
Negin Sokhandan
Nick Biso
Nico Bishop
Nicolle Borges
Palash Goyal
Parker Coleman
Paul Sumarokov
Pavel Kveton
Philipp Lerche
Pratibha Kumari

Rahul Agarwal
Rahul Ghosh
Rahul Kulkarni
Raj Kumar
Ramana Keerthi
Rams Sundaram
Raymond Fang
Reethika Kesani
Ryan Razkenari
Sarath Krishnan
Scott Patten
Seokhwan Kim
Sepehr Eghbali
Sergey Pugachev
Sertan Alkan
Shailav Taneja
Sheamus Punch
Shikib Mehri
Shilpa Singh
Shraddha Ravishankar
Sijia Liu
Sitanshu Gupta
Sol Vesdapunt
Spencer Romo
Sravya Uppu
Srivani Kambhampati
Stephanie Xie
Sujitha Martin
Sungjin Lee
Sungmin Hong
Tanner McRae
Thomas Patterson
Tina Li
Tom Liang
Trong Nguyen
Vasudev Mahesh Purandare
Vidya Sagar Ravipati
Vu San Ha Huynh
Weijuan Wu
Xiaolong Li
Xinyi Xu
Yaroslav Nechaev
Yuan Tian
Yunfei Bai
Zach Hille
Ziyan Tian
