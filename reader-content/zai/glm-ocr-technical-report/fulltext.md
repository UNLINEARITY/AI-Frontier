---
id: zai:glm-ocr-technical-report
title: GLM-OCR Technical Report
source_url: https://github.com/zai-org/GLM-OCR
source_sha256: 58198ceae993a1f6bd7e690d27fc111c3e8146a04db8bb1294a6f4acfcb38e63
ocr_sha256: 2ae6a7b21a3fa79a939dde5dc097117c55abd01f44b06004470234d5db6b8892
---

# GLM-OCR Technical Report

Shuaiqi Duan $^{*1}$ Yadong Xue $^{*1}$ Weihan Wang $^{*1}$ Zhe Su $^{1}$ Huan Liu $^{1}$ Sheng Yang $^{1}$ Guobing Gan $^{1}$ Guo Wang $^{1}$ Zihan Wang $^{1}$ Shengdong Yan $^{1}$ Dexin Jin $^{1}$ Yuxuan Zhang $^{1}$ Guohong Wen $^{1}$ Yanfeng Wang $^{1}$ Yutao Zhang $^{1}$ Xiaohan Zhang $^{1}$ Wenyi Hong $^{1}$ Yukuo Cen $^{1}$ Da Yin $^{1}$ Bin Chen $^{1}$ Wenmeng Yu $^{\dagger1}$ Xiaotao Gu $^{\dagger1}$ Jie Tang $^{2}$

$^{1}$ Zhipu AI $^{2}$ Tsinghua University
\*Equal contribution $^{\dagger}$ Project leader

Code: https://github.com/zai-org/GLM-OCR
Model: https://huggingface.co/zai-org/GLM-OCR
Demo: https://ocr.z.ai/

## ABSTRACT

GLM-OCR is an efficient 0.9B-parameter compact multimodal model designed for real-world document understanding. It combines a 0.4B-parameter CogViT visual encoder with a 0.5B-parameter GLM language decoder, achieving a strong balance between computational efficiency and recognition performance. To address the inefficiency of standard autoregressive decoding in deterministic OCR tasks, GLM-OCR introduces a Multi-Token Prediction (MTP) mechanism that predicts multiple tokens per step, significantly improving decoding throughput while keeping memory overhead low through shared parameters. At the system level, a two-stage pipeline is adopted: PP-DocLayout-V3 first performs layout analysis, followed by parallel region-level recognition. Extensive evaluations on public benchmarks and industrial scenarios show that GLM-OCR achieves competitive or state-of-the-art performance in document parsing, text and formula transcription, table structure recovery, and key information extraction. Its compact architecture and structured generation make it suitable for both resource-constrained edge deployment and large-scale production systems.

GLM-OCR Gemini-3 Pro dots.ocr MonkeyOCR-pro-1.2B Dolphin-1.5 PaddleOCR-VL-1.5 Qwen3-VL-235B-A22B MonkeyOCR-3B PP-StructureV3 MinerU2-pipeline PaddleOCR-VL Gemini-2.5 Pro Qwen2.5-VL-72B MinerU2-VLM MinerU2.5 MinerU2.5 MonkeyOCR-pro-3B Deepseek-OCR GPT-5.2

![](images/e8daefd3557a317ecbe78dd3ad2bcc283d6e6042c359ab3e4ab6e1c5dae1438a.webp)  
Figure 1: Performance of GLM-OCR on OmniDocBench v1.5.

1 Introduction 3
2 Methodology 4
2.1 Model Overview 4
2.2 Training Recipe 6
3 Evaluation 6
3.1 Public Benchmarks 7
3.2 In-House Benchmarks 7
4 Inference and Deployment 8
4.1 Local Deployment and SDK Integration 8
4.2 Model-as-a-Service (MaaS) API 9
4.3 Fine-Tuning Capabilities 9
5 Intended Use Cases 9
5.1 Overview 9
5.2 Document Parsing with GLM-OCR SDK 9
5.3 Lightweight OCR and Information Extraction with the Base Model 10
5.3.1 Text Recognition 10
5.3.2 Table Recognition 10
5.3.3 Formula Recognition 12
5.3.4 Key Information Extraction 12
5.4 Summary of Usage Paradigms 12
6 Limitations 13
6.1 Two-Stage Architectural Constraints 13
6.2 Data Coverage Limitations 13
6.3 Structured Output Variability 13
6.4 Key Information Extraction 14
7 Conclusion 14

## 1 INTRODUCTION

Document understanding is a core capability in modern information systems, supporting the extraction and structuring of knowledge from visually rich and layout-intensive documents such as financial reports, scientific articles, contracts, and invoices. Traditional OCR systems $[29; 12; 6]$ mainly focus on plain text transcription and rely on multi-stage pipelines with handcrafted rules for layout parsing and downstream information extraction. While effective for simple scenarios, these approaches often struggle with complex layouts, diverse document formats, and real-world production requirements.

Recent multimodal large language models (MLLMs) $[2; 31; 30]$ unify visual perception and language understanding within a single framework and significantly improve document understanding performance. However, their large model size and autoregressive decoding paradigm lead to high computational cost, slow inference, and substantial memory consumption, which makes large-scale deployment under high-concurrency or edge environments challenging.

In practical production systems, document intelligence solutions must simultaneously provide: (1) strong performance on complex content such as tables, formulas, code, and seals, (2) high-throughput and low-latency inference, and (3) flexible integration and domain adaptation. GLMOCR is developed to address these system-level requirements within a unified multimodal framework.

GLM-OCR is a lightweight multimodal OCR model for comprehensive document understanding. Built on the GLM-V encoder–decoder framework $[31]$, it combines a 0.4B-scale CogViT visual encoder trained in large-scale image-text data, a lightweight cross-modal connector and a 0.5B-scale GLM language decoder $[9]$. The entire model contains only 0.9B parameters, enabling high-throughput and low-latency inference while maintaining strong recognition performance.

Beyond architectural optimization, GLM-OCR also considers the mismatch between conventional autoregressive generation and the characteristics of OCR tasks. OCR is inherently a deterministic task with strong local dependencies and explicit structural supervision, where strictly autoregressive token-by-token decoding is inefficient. Therefore, we introduce Multi-Token Prediction (MTP) $[15]$ into both training and inference. MTP enables the simultaneous prediction of multiple tokens, substantially improving training efficiency and decoding throughput while preserving recognition accuracy, and is particularly advantageous for long structured outputs such as tables. To control the additional memory overhead introduced by MTP, we further adopt a parameter-sharing scheme across the draft models, which substantially reduces the additional GPU memory overhead $[35]$. In practice, GLM-OCR is trained to predict ten tokens per step and generates 5.2 tokens per decoding step on average at inference time, bringing approximately 50% throughput improvement.

At the system level, GLM-OCR adopts a two-stage pipeline consisting of layout analysis and parallel content recognition. The layout stage is powered by PP-DocLayout-V3 [7], which detects structured regions and enables parallel recognition across different document areas. This design improves both robustness and processing efficiency for complex real-world documents.

Results. Figure 2 shows that GLM-OCR achieves 94.6 on OmniDocBench v1.5 [24], ranking first among all evaluated models despite its compact 0.9B size. Besides, GLM-OCR delivers strong performance across text recognition, formula recognition, table parsing, and key information extraction, reaching 94.0 on OCRBench (Text) [17] and 96.5 on UniMERNet [32], and achieving 85.2 on PubTabNet [36] and 86.0 on TEDS $^{1}$. It also performs competitively on information extraction benchmarks such as Nanonets-KIE and Handwritten-Forms [18], with performance comparable to significantly larger general multimodal models.

In addition to public benchmarks, we evaluate GLM-OCR on six high-frequency real-world scenarios, including code document parsing, natural-scene table recognition, handwritten text recognition, multilingual OCR $^{2}$, seal recognition, and receipt KIE. GLM-OCR consistently delivers strong results across all settings, achieving 91.5 on real-world table recognition, 90.5 on seal recognition, and 94.5 on receipt KIE. These results indicate that GLM-OCR generalizes beyond curated benchmarks and remains effective under practical production conditions.

1 https://modelscope.cn/datasets/jockerK/TEDS_TEST

2 Chinese, English, French, Spanish, Russian, German, Japanese, and Korean

Deployment and Finetuning. GLM-OCR supports efficient inference with modern serving frameworks such as vLLM $[13]^{3}$, SGLang ${}^{4}$, and Ollama ${}^{5}$, enabling deployment in both large-scale and resource-constrained edge scenarios. It also provides full finetuning support through LLaMA-Factory ${}^{6}$, enabling rapid adaptation to domain-specific document understanding tasks ${}^{7}$.

3 https://github.com/vllm-project/vllm

4 https://github.com/sgl-project/sglang

5 https://github.com/ollama/ollama

6 https://github.com/hiyouga/LlamaFactory

7 Tutorial: https://github.com/zai-org/GLM-OCR/blob/main/examples/finetune/README.md

## 2 METHODOLOGY

In this section, we present the overall design of the GLM-OCR framework, including its architectural components, task formulation, and training strategy. We first introduce the core design motivations that guide our system, followed by a detailed description of the model architecture and task-specific pipelines. Finally, we elaborate on the multi-stage training recipe that progressively aligns visual and language representations, enhances structured generation ability, and optimizes task performance through supervised and reinforcement learning.

![](images/3139a9f684a2c9211beddff6cf15d563cc693ec310dcedfaf90fd39b2e2d08b7.webp)  
Figure 2: Overall architecture and workflow of the GLM-OCR framework. This system supports two primary tasks: Document Parsing (Task 1), which combines layout detection and region cropping to produce structured Markdown and JSON outputs; and Key Information Extraction (Task 2), which directly extracts structured JSON data based on input visual prompts.

### 2.1 MODEL OVERVIEW

To provide a comprehensive understanding of the GLM-OCR architecture, we first discuss the primary design rationale behind our approach, followed by a detailed description of the model structure and its execution across different tasks.

Motivation. Three fundamental observations and goals in document understanding inform our architectural design:

1. Integration of Layout Analysis in Document Parsing: In practice, we observe that small-scale models are highly susceptible to hallucinations and repetitive generation when processing documents with complex layouts. By explicitly introducing a layout analysis module prior to recognition, we decompose complex layout structures into multiple simpler sub-problems, significantly enhancing the overall performance and stability of the model. Furthermore, partitioning large, complex pages into smaller, independent regions allows for parallel recognition, which substantially improves inference efficiency.

2. Incorporation of Key Information Extraction (KIE): Document parsing and KIE can both be formulated as structured generation problems conditioned on visual inputs. While document parsing focuses on reconstructing the full structural representation of a document (e.g., Markdown or JSON), KIE aims to generate task-specific structured fields from the same visual source. From a modeling perspective, both tasks require: (i) robust visual-text alignment, (ii) structural reasoning over layout and semantic regions, and (iii) the ability to generate well-formed structured outputs.

Therefore, instead of treating them as isolated pipelines, we unify them under a shared generative framework. This design encourages the model to learn generalizable document-level representations while leveraging task-specific prompts to control output formats. Such a unified formulation improves parameter efficiency and promotes cross-task knowledge transfer without introducing additional architectural complexity.

3. Adoption of Multi-Token Prediction (MTP): Standard LLM decoding generates one token at a time, which can be computationally expensive and slow for long-form document generation. We employ Multi-token Prediction (MTP) to address two primary challenges:

\- Inference Speed: By predicting $k$ tokens simultaneously, we significantly reduce the total number of decoding steps.

\- Contextual Modeling: MTP encourages the model to plan further ahead. This is particularly beneficial in OCR tasks where structural tokens (e.g., table tags or Markdown syntax) exhibit strong local dependencies. Consequently, this approach yields fewer "broken" tags and produces more robust structured outputs.

Architecture. As illustrated in Figure 2, the system is centered around the GLM-OCR Core, which follows a vision-language generative paradigm. The core model consists of:

\- Vision Encoder (CogViT, 400M parameters): Responsible for extracting high-level visual representations from document images.

\- LLM Decoder (GLM, 500M parameters): An autoregressive language model that generates structured textual outputs conditioned on visual embeddings and textual prompts.

The visual features produced by the encoder are projected into the language embedding space and fed into the decoder as prefix tokens. During decoding, the model predicts structured outputs (e.g., Markdown or JSON) in an autoregressive manner.

To improve decoding efficiency and structural consistency, we introduce a Multi-Token Prediction (MTP) mechanism. In addition to the main prediction head, we attach k shared-parameter auxiliary heads that simultaneously predict the next k tokens. These heads share the same parameters but are trained to model different future offsets. During inference, this allows the model to generate multiple tokens per step, reducing latency while encouraging better local structural coherence.

The framework supports two primary tasks under a unified generative formulation:

**Task 1: Document Parsing.**

Given a document image, the pipeline first performs layout analysis using PPDocLayoutV3, which decomposes the document into semantically coherent regions (e.g., paragraphs, tables, formulas). Each region is independently processed by the GLM-OCR Core.

The generated regional outputs are subsequently aggregated by a Merge & Post Process module, which restores the reading order and produces structured outputs in Markdown and JSON formats. This modular design reduces hallucination risks, improves robustness to complex layouts, and enables parallel processing of document regions.

**Task 2: Key Information Extraction.**

For KIE, the full document image is directly fed into the GLM-OCR Core together with a task-specific textual prompt (e.g., instructing the model to extract invoice fields in JSON format). Unlike document parsing, this task does not rely on explicit layout cropping. Instead, the model learns to attend to relevant visual regions implicitly under prompt guidance.

Both tasks are thus unified as conditional structured generation problems, differing only in preprocessing strategy and prompt specification.

### 2.2 TRAINING RECIPE

The training process of GLM-OCR is divided into several distinct stages, systematically progressing from vision-language alignment to task-specific refinement and reinforcement learning. The detailed training recipe, including the data types, learning rates, and training scale for each phase, is summarized in Table 1.

Table 1: Training Recipe for GLM-OCR across different stages.

<table><tr><td>Stage</td><td>Phase</td><td>Data Types</td></tr><tr><td>Stage 1</td><td>Vision Encoder Training</td><td>Image-text pairs, Grounding / Retrieval data</td></tr><tr><td>Stage 2.1</td><td>Pretrain</td><td>Image-text pairs, Document parsing, Grounding, VQA</td></tr><tr><td>Stage 2.2</td><td>Pretrain with MTP</td><td>Document parsing, Grounding, VQA</td></tr><tr><td>Stage 3</td><td>SFT with MTP</td><td>Text / Formula / Table recognition, KIE</td></tr><tr><td>Stage 4</td><td>RL</td><td>Text / Formula / Table recognition, KIE</td></tr></table>

Stage 1: Vision Encoder Training. We first train the vision encoder using large-scale image-text and grounding data to establish strong visual representation capabilities. In this stage, the model is trained on a dataset scaled up to tens of billions of image-text pairs. The training incorporates a dual objective of MIM and CLIP tasks. Furthermore, we employ knowledge distillation from an in-house ViT with a larger parameter size to further enhance the encoder's feature extraction capability.

Stage 2: Vision-Language Pretraining. In Stage 2.1, we append GLM-0.5B to the Vision Transformer (ViT) and jointly pretrain the full model on image-text, document parsing, grounding, and VQA data to align multimodal representations. In Stage 2.2, we introduce the Multi-Token Prediction (MTP) objective to adapt the decoder for efficient structured generation.

Stage 3: Supervised Fine-Tuning (SFT). In this stage, we fine-tune the model on curated OCR datasets covering text recognition, formula transcription, table structure recovery, and key information extraction. The objective is to specialize the model for high-precision structured outputs under real-world document distributions. Multi-Token Prediction remains enabled to ensure consistency between training and inference. The data mixture is balanced to prevent overfitting to any single sub-task and to maintain cross-task generalization.

Stage 4: Reinforcement Learning (RL). The final stage applies GRPO [28] to improve structured output reliability and task-specific accuracy. Training samples are generated via rollout from the SFT model, evaluated automatically, and stratified by difficulty to construct a graded optimization set.

The reward function is task-aware and integrates both accuracy-based metrics and structural validation signals. The design is summarized in Table 2.

Table 2: Reward function design in Stage 4 RL training.

<table><tr><td>Task</td><td>Primary Accuracy Reward</td><td>Additional Constraints</td></tr><tr><td>Text RecognitionFormula RecognitionTable RecognitionKey Information Extraction (KIE)</td><td>Normalized Edit DistanceCDM scoreTEDS scoreField-level F1 score</td><td>Repetition penaltyStructural validity checkTag closure verification, structural parsingJSON parse validation, missing/duplicate field penalty</td></tr><tr><td colspan="3">Global Regularization: Repetition ratio penalty, malformed structure penalty</td></tr></table>

## 3 EVALUATION

In this section, we evaluate the performance of GLM-OCR against current state-of-the-art pipeline tools, general Vision-Language Models (VLMs), and specialized OCR VLMs. To provide a comprehensive assessment, the evaluation is divided into two parts: standard Public Benchmarks and custom In-House Benchmarks.

Table 3: Performance comparison of various OCR models. The results of Gemini-3-Pro and GPT-5.2-2025-12-11 are in gray as they are provided for reference only and excluded from the best-score ranking. The best results among the evaluated models are highlighted in bold.

<table><tr><td>Dataset</td><td>GLM-OCR</td><td>PaddleOCR -VL-1.5</td><td>Deepseek -OCR2</td><td>MinerU 2.5</td><td>dots.ocr</td><td>Gemini-3 -Pro</td><td>GPT-5.2 -2025-12-11</td></tr><tr><td colspan="8">Document Parsing</td></tr><tr><td>OmniDocBench v1.5</td><td>94.6</td><td>94.5</td><td>91.1</td><td>90.7</td><td>88.4</td><td>90.3</td><td>85.4</td></tr><tr><td>OCRBench (Text)</td><td>94.0</td><td>75.3</td><td>34.7</td><td>75.3</td><td>92.1</td><td>91.9</td><td>83.7</td></tr><tr><td>UniMERNet</td><td>96.5</td><td>96.1</td><td>85.8</td><td>96.4</td><td>90.0</td><td>96.4</td><td>90.5</td></tr><tr><td>PubTabNet</td><td>85.2</td><td>84.6</td><td>-</td><td>88.4</td><td>71.0</td><td>91.4</td><td>84.4</td></tr><tr><td>TEDS_TEST</td><td>86.0</td><td>83.3</td><td>-</td><td>85.4</td><td>62.4</td><td>81.8</td><td>67.6</td></tr><tr><td colspan="8">Key Information Extraction</td></tr><tr><td>Nanonets-KIE</td><td>93.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>95.2</td><td>87.5</td></tr><tr><td>Handwritten-KIE</td><td>86.1</td><td>-</td><td>-</td><td>-</td><td>-</td><td>94.5</td><td>78.2</td></tr></table>

### 3.1 PUBLIC BENCHMARKS

We first evaluate GLM-OCR on widely recognized public datasets encompassing Document Parsing and KIE tasks.

Overall Benchmark Performance. As shown in Table 3, GLM-OCR demonstrates superior performance across the majority of standard datasets. In Document Parsing, our model achieves the highest scores on OmniDocBench v1.5 (94.6), OCRBench Text (94.0), UniMERNet (96.5), and TEDS\_TEST (86.0). It remains highly competitive on PubTabNet (85.2), trailing only MinerU 2.5. Furthermore, GLM-OCR establishes a clear SOTA in KIE, outperforming all available open-source competitors on Nanonets-KIE (93.7) and Handwritten-KIE (86.1), and even narrowing the gap with closed-source giants like Gemini-3-Pro.

OmniDocBench v1.5 Analysis. To better understand the model's document parsing capabilities, we present a granular breakdown of the OmniDocBench v1.5 results in Table 4. This benchmark compares pipeline tools, general VLMs of varying sizes, and specialized VLMs.

Remarkably, despite possessing only 0.9B parameters, GLM-OCR achieves the highest Overall score (94.62), outperforming not only direct specialized competitors like PaddleOCR-VL-1.5 (94.50) and MinerU2.5 (90.67) but also massive general VLMs such as Qwen3-VL-235B (89.15) and Gemini-3 Pro (90.33).

A breakdown of sub-metrics indicates strong performance in table structure recovery. It achieves the absolute best scores in table recognition, scoring 93.96 on Table $_{TEDS}$ and 96.39 on Table $_{TEDS-S}$. While PaddleOCR-VL-1.5 slightly edges out GLM-OCR in Text $_{Edit}$ (0.035 vs 0.040) and Formula $_{CDM}$ (94.21 vs 93.90), GLM-OCR's exceptional table parsing capabilities secure its position as the top-performing model overall, proving that specialized, parameter-efficient architectures can rival or surpass scale-heavy models in complex document parsing.

### 3.2 IN-HOUSE BENCHMARKS

To assess the robustness of GLM-OCR in highly complex, real-world industrial scenarios, we conducted evaluations on a custom suite of in-house benchmarks. These tasks include Code Document parsing, Real-world Table extraction, Handwritten Text recognition, Multilingual Text processing, Seal Recognition, and Receipt KIE.

As detailed in Table 5, GLM-OCR achieves the highest score in five out of six evaluated categories among the compared open-weight models. Most notably, GLM-OCR demonstrates a notable margin in challenging, niche domains:

\- Seal Recognition: GLM-OCR achieves an exceptional score of 90.5, outperforming the next best open-weight model (dots.ocr at 63.0) by a massive margin and performing competitively with Gemini-3-Pro (91.3).

Table 4: Performance comparison with pipeline tools, general VLMs and specialized VLMs on OmniDocBench v1.5.

<table><tr><td>Model Type</td><td>Methods</td><td>Params</td><td>Overall↑</td><td>Text↓ Edit</td><td>Formula↑ CDM</td><td>Table↑ TEDS</td><td>Table↑ TEDS-S</td><td>Reading Order↓ Edit</td></tr><tr><td rowspan="3">Pipeline Tools</td><td>Marker-1.8.2 [25]</td><td>-</td><td>71.30</td><td>0.206</td><td>76.66</td><td>57.88</td><td>71.17</td><td>0.250</td></tr><tr><td>Mineru2-pipeline [23]</td><td>-</td><td>75.51</td><td>0.209</td><td>76.55</td><td>70.90</td><td>79.11</td><td>0.225</td></tr><tr><td>PP-StructureV3 [6]</td><td>-</td><td>86.73</td><td>0.073</td><td>85.79</td><td>81.68</td><td>89.48</td><td>0.073</td></tr><tr><td rowspan="8">General VLMs</td><td>GPT-4o [1]</td><td>-</td><td>75.02</td><td>0.217</td><td>79.70</td><td>67.07</td><td>76.09</td><td>0.148</td></tr><tr><td>InternVL3-76B [37]</td><td>76B</td><td>80.33</td><td>0.131</td><td>83.42</td><td>70.64</td><td>77.74</td><td>0.113</td></tr><tr><td>InternVL3.5-241B [33]</td><td>241B</td><td>82.67</td><td>0.142</td><td>87.23</td><td>75.00</td><td>81.28</td><td>0.125</td></tr><tr><td>GPT-5.2 [22]</td><td>-</td><td>85.50</td><td>0.123</td><td>86.11</td><td>82.66</td><td>87.35</td><td>0.099</td></tr><tr><td>Qwen2.5-VL-72B [3]</td><td>72B</td><td>87.02</td><td>0.094</td><td>88.27</td><td>82.15</td><td>86.22</td><td>0.102</td></tr><tr><td>Gemini-2.5 Pro [10]</td><td>-</td><td>88.03</td><td>0.075</td><td>85.82</td><td>85.71</td><td>90.29</td><td>0.097</td></tr><tr><td>Qwen3-VL [2]</td><td>235B</td><td>89.15</td><td>0.069</td><td>88.14</td><td>86.21</td><td>90.55</td><td>0.068</td></tr><tr><td>Gemini-3 Pro [11]</td><td>-</td><td>90.33</td><td>0.065</td><td>89.18</td><td>88.28</td><td>90.29</td><td>0.071</td></tr><tr><td rowspan="16">Specialized VLMs</td><td>Dolphin [8]</td><td>0.3B</td><td>74.67</td><td>0.125</td><td>67.85</td><td>68.70</td><td>77.77</td><td>0.124</td></tr><tr><td>OCRFlux-3B [4]</td><td>3B</td><td>74.82</td><td>0.193</td><td>68.03</td><td>75.75</td><td>80.23</td><td>0.202</td></tr><tr><td>Mistral OCR [20]</td><td>-</td><td>78.83</td><td>0.164</td><td>82.84</td><td>70.03</td><td>78.04</td><td>0.144</td></tr><tr><td>POINTS-Reader [16]</td><td>3B</td><td>80.98</td><td>0.134</td><td>79.20</td><td>77.13</td><td>81.66</td><td>0.145</td></tr><tr><td>olmOCR-7B [26]</td><td>7B</td><td>81.79</td><td>0.096</td><td>86.04</td><td>68.92</td><td>74.77</td><td>0.121</td></tr><tr><td>Dolphin-1.5 [8]</td><td>0.3B</td><td>83.21</td><td>0.092</td><td>80.78</td><td>78.06</td><td>84.10</td><td>0.080</td></tr><tr><td>MinerU2-VLM [23]</td><td>0.9B</td><td>85.56</td><td>0.078</td><td>80.95</td><td>83.54</td><td>87.66</td><td>0.086</td></tr><tr><td>Nanonets-OCR-s [19]</td><td>3B</td><td>85.59</td><td>0.093</td><td>85.90</td><td>80.14</td><td>85.57</td><td>0.108</td></tr><tr><td>MonkeyOCR-pro-1.2B [14]</td><td>1.9B</td><td>86.96</td><td>0.084</td><td>85.02</td><td>84.24</td><td>89.02</td><td>0.130</td></tr><tr><td>Deepseek-OCR [34]</td><td>3B</td><td>87.01</td><td>0.073</td><td>83.37</td><td>84.97</td><td>88.80</td><td>0.086</td></tr><tr><td>MonkeyOCR-3B [14]</td><td>3.7B</td><td>87.13</td><td>0.075</td><td>87.45</td><td>81.39</td><td>85.92</td><td>0.129</td></tr><tr><td>dots.ocr [27]</td><td>3B</td><td>88.41</td><td>0.048</td><td>83.22</td><td>86.78</td><td>90.62</td><td>0.053</td></tr><tr><td>MonkeyOCR-pro-3B [14]</td><td>3.7B</td><td>88.85</td><td>0.075</td><td>87.25</td><td>86.78</td><td>90.63</td><td>0.128</td></tr><tr><td>MinerU2.5 [21]</td><td>1.2B</td><td>90.67</td><td>0.047</td><td>88.46</td><td>88.22</td><td>92.38</td><td>0.044</td></tr><tr><td>PaddleOCR-VL [5]</td><td>0.9B</td><td>92.86</td><td>0.035</td><td>91.22</td><td>90.89</td><td>94.76</td><td>0.043</td></tr><tr><td>PaddleOCR-VL-1.5 [7]</td><td>0.9B</td><td>94.50</td><td>0.035</td><td>94.21</td><td>92.76</td><td>95.79</td><td>0.042</td></tr><tr><td></td><td>GLM-OCR</td><td>0.9B</td><td>94.62</td><td>0.040</td><td>93.90</td><td>93.96</td><td>96.39</td><td>0.044</td></tr></table>

Table 5: Performance comparison on custom real-world scenarios. The results of Gemini-3-Pro and GPT-5.2-2025-12-11 are in gray as they are provided for reference only and excluded from the best-score ranking. The best results among the evaluated models are highlighted in bold.

<table><tr><td>Task</td><td>GLM-OCR</td><td>PaddleOCR -VL-1.5</td><td>Deepseek -OCR2</td><td>MinerU 2.5</td><td>dots.ocr</td><td>Gemini-3 -Pro</td><td>GPT-5.2 -2025-12-11</td></tr><tr><td>Code Document</td><td>84.7</td><td>75.8</td><td>82.1</td><td>82.9</td><td>80.8</td><td>86.9</td><td>84.4</td></tr><tr><td>Real-world Table</td><td>91.5</td><td>86.1</td><td>-</td><td>70.8</td><td>81.8</td><td>90.6</td><td>86.7</td></tr><tr><td>Handwritten Text</td><td>87.0</td><td>87.4</td><td>73.8</td><td>54.2</td><td>71.7</td><td>90.0</td><td>78.0</td></tr><tr><td>Multilingual Text</td><td>69.3</td><td>54.8</td><td>56.1</td><td>27.8</td><td>65.1</td><td>86.2</td><td>70.1</td></tr><tr><td>Seal Recognition</td><td>90.5</td><td>42.2</td><td>40.4</td><td>-</td><td>63.0</td><td>91.3</td><td>58.8</td></tr><tr><td>Receipt KIE</td><td>94.5</td><td>-</td><td>-</td><td>-</td><td>-</td><td>97.3</td><td>83.5</td></tr></table>

\- Multilingual Text: The model excels in diverse linguistic contexts, scoring 69.3 compared to PaddleOCR-VL-1.5's 54.8.

\- Complex Formatting: It leads in Code Document parsing (84.7) and Real-world Table extraction (91.5), proving its utility in highly structured and noisy environments.

While PaddleOCR-VL-1.5 holds a marginal lead in Handwritten Text (87.4 vs. GLM-OCR's 87.0), GLM-OCR remains highly effective. Crucially, in practical application tasks like Receipt KIE, GLM-OCR (94.5) easily surpasses proprietary models like GPT-5.2 (83.5). These in-house results validate that GLM-OCR is not merely optimizing for academic datasets but is highly capable of generalizing to the noisy, variable conditions of real-world OCR deployments.

## 4 INFERENCE AND DEPLOYMENT

### 4.1 LOCAL DEPLOYMENT AND SDK INTEGRATION

With a compact parameter scale of 0.9B, GLM-OCR is highly optimized for localized inference and resource-constrained environments. The model supports efficient deployment across mainstream frameworks, including vLLM, SGLang, and Ollama. To facilitate seamless integration, a comprehensive SDK is provided for end-to-end document parsing workflows $^{8}$.

To assess operational efficiency, we conducted a comparative throughput analysis of various OCR pipelines. Under identical hardware configurations and testing conditions (single replica, single concurrency), we evaluated the parsing and Markdown-export speeds for both image and PDF inputs. As demonstrated in Table 6, GLM-OCR outperforms comparable methods, achieving a throughput of 1.86 pages/second for PDF documents and 0.67 images/second for standalone image files.

Table 6: Throughput comparison of different OCR models for Image and PDF inputs.

<table><tr><td>Model</td><td>Image Input (pages / s)</td><td>PDF Input (pages / s)</td></tr><tr><td>GLM-OCR</td><td>0.67</td><td>1.86</td></tr><tr><td>PaddleOCR-VL-1.5</td><td>0.39</td><td>1.22</td></tr><tr><td>Deepseek-OCR2</td><td>0.32</td><td>-</td></tr><tr><td>MinerU2.5</td><td>0.18</td><td>0.48</td></tr><tr><td>dots.ocr</td><td>0.10</td><td>-</td></tr></table>

### 4.2 MODEL-AS-A-SERVICE (MAAS) API

For cloud-based deployments, GLM-OCR is accessible via a MaaS API $^{9}$. The service employs a highly cost-effective, unified pricing model for both input and output tokens, set at 0.2 RMB per million tokens. Under this pricing structure, an expenditure of 1 RMB is sufficient to process approximately 2,000 A4-sized scanned images or 200 simple-layout PDFs (10 pages each). This represents a significant reduction in operational overhead, decreasing processing costs to approximately one-tenth of those associated with traditional OCR solutions.

### 4.3 FINE-TUNING CAPABILITIES

In scenarios where specific domain adaptation or enhanced task performance is required, GLM-OCR supports direct fine-tuning utilizing the LLaMA-Factory framework. Comprehensive tutorials and configuration guidelines for the fine-tuning process are available in the official repository: https://github.com/zai-org/GLM-OCR/blob/main/examples/finetune/README.md.

## 5 INTENDED USE CASES

### 5.1 OVERVIEW

GLM-OCR is designed to support both high-level document understanding workflows and lightweight optical character recognition (OCR) tasks. Depending on application requirements, users may (1) integrate the GLM-OCR SDK for complex document parsing pipelines, or (2) directly invoke the base model for focused recognition and structured information extraction tasks. This section describes the two primary usage paradigms and their representative application scenarios.

### 5.2 DOCUMENT PARSING WITH GLM-OCR SDK

The GLM-OCR SDK ${}^{10}$ provides a comprehensive interface for performing document parsing, including layout-aware parsing, multimodal recognition, and structured output generation. It is intended for enterprise-grade or production-level workflows where documents may contain heterogeneous content such as paragraphs, tables, mathematical expressions, and key-value pairs.

8 https://github.com/zai-org/GLM-OCR

9 https://docs.bigmodel.cn/cn/guide/models/vlm/glm-ocr

10 https://github.com/zai-org/GLM-OCR

![](images/002642209b8eefc1a2712b8df0cda3c1078efb59fc907b89e0c78fc5d1326a80.webp)  
Figure 3: Example of GLM-OCR SDK for complex document parsing.

The output is generated in a structured markdown format, preserving logical document hierarchy and structural relationships. The example demonstrates that the SDK supports end-to-end parsing of heterogeneous documents while maintaining structural fidelity and semantic coherence.

### 5.3 LIGHTWEIGHT OCR AND INFORMATION EXTRACTION WITH THE BASE MODEL

In addition to the SDK, GLM-OCR can be directly used as a standalone model for lightweight OCR and targeted extraction tasks. This mode is appropriate for scenarios requiring lower integration overhead, flexible prompting, or rapid prototyping.

All tasks in this mode are controlled via explicit prompt instructions. Below we describe four primary task categories.

#### 5.3.1 TEXT RECOGNITION

**Prompt:**

Text Recognition:

This mode is used for general printed or handwritten text transcription. The model outputs plain text corresponding to the visible textual content in the input image.

Example Scenario. Figure 4 illustrates a real-world text recognition scenario using a restaurant menu board containing multilingual content (e.g., Italian dish names and English phrases) and price annotations with special characters (e.g., the euro symbol). The input image exhibits typical challenges such as handwritten-style fonts, varying character sizes, non-uniform spacing, perspective distortion, and background clutter.

Despite these complexities, the model accurately transcribes the textual content while preserving the original line structure and semantic grouping. In particular, it correctly reconstructs line breaks, capitalization, punctuation, numerical values, and currency symbols (e.g., “5,10€”, “14,00”), demonstrating robustness to layout variations and moderate visual noise. This example highlights the model’s ability to perform reliable optical character recognition in unconstrained, real-world environments.

#### 5.3.2 TABLE RECOGNITION

**Prompt:**

Table Recognition:

![](images/3c3c2dfa716d14c381094cf8c6d4ff354fc09089259df20ef2df1502bae41e5a.webp)  
Figure 4: Example of GLM-OCR Text Recognition.

This task focuses on recovering the structural representation of tabular data. The output may be formatted as Markdown tables or structured text that preserves row and column alignment.

![](images/9afa7f819a4320052164fcbf77b7d208fabc8082f92ce348b893e001f2fdd19f.webp)  
Figure 5: Example of GLM-OCR Table Recognition.

Example Scenario. Figure 5 presents a clinical summary table containing hierarchical column headers, merged cells, percentage values, missing-value indicators, and statistical annotations (e.g., p-values). The input image exhibits typical document-analysis challenges, including low contrast, dense numerical content, multi-level header grouping, and complex row–column alignment.

GLM-OCR accurately reconstructs the logical table structure by identifying column groups (e.g., surgical vs. non-surgical cohorts), preserving header hierarchies, and correctly aligning numerical entries with their corresponding attributes. In addition to faithfully transcribing cell content, the model maintains structural consistency such as row ordering, column correspondence, and percentage-value pairing. This structured reconstruction enables direct conversion into machine-readable formats (e.g., CSV or spreadsheet tables), thereby facilitating downstream statistical analysis, data validation, and automated reporting workflows.

#### 5.3.3 FORMULA RECOGNITION

**Prompt:**

Formula Recognition:

This mode is intended for recognizing mathematical expressions and converting them into structured formats (e.g., LaTeX).

![](images/739e2305b3d83e5a46947f5bede1f4750eb9909c8e1c138f2cbf6bbabc3a4865.webp)  
Figure 6: Example of GLM-OCR Formula Recognition.

Example Scenario. Given an image containing inline and display equations from a scientific manuscript, the model transcribes the formulas into syntactically valid LaTeX expressions. The output preserves operators, superscripts, subscripts, and fraction structures, enabling direct reuse in academic or technical documentation.

As depicted in Figure 6, given an image containing dense mathematical equations, GLM-OCR accurately transcribes the visual content into syntactically valid LaTeX expressions. The model demonstrates high fidelity in parsing complex two-dimensional spatial layouts, successfully preserving intricate structural elements such as matrices, determinants, and multi-level subscripts. This precise reconstruction eliminates the need for manual correction, enabling direct and seamless reuse in academic and technical documentation.

#### 5.3.4 KEY INFORMATION EXTRACTION

For structured information extraction tasks, the prompt must explicitly specify a strict JSON schema. The model is expected to generate output that conforms to the provided format.

Example Scenario. In a representative example involving a dense customs declaration form, the model successfully extracts structured fields based on a detailed input prompt. It accurately populates complex, nested JSON entities—such as shipper details, unified social credit codes, and itemized goods information—directly from the visual layout. The output strictly adheres to the user-provided JSON schema, eliminating hallucinated keys and facilitating seamless integration into automated processing pipelines or structured databases.

### 5.4 SUMMARY OF USAGE PARADIGMS

The two usage modes address complementary needs:

\- GLM-OCR SDK is designed for comprehensive, layout-aware, multi-element document parsing in production environments.

![](images/7407f47c84bff117d49fa8c8ddb6397b8c09d7de8185f646f76431fadd7f6316.webp)  
Figure 7: Example of GLM-OCR Key Information Extraction.

\- Base model prompting enables lightweight, flexible OCR and targeted information extraction for modular or task-specific applications.

Together, these paradigms allow GLM-OCR to support a broad spectrum of document understanding workflows, ranging from rapid prototyping to enterprise-scale deployment.

## 6 LIMITATIONS

Although GLM-OCR demonstrates competitive performance across diverse benchmarks and practical scenarios, several limitations remain.

### 6.1 TWO-STAGE ARCHITECTURAL CONSTRAINTS

The current two-stage pipeline, consisting of layout analysis followed by region-level recognition, may introduce error propagation. In cases of inaccurate layout detection, downstream recognition performance may degrade. Additionally, complex layouts involving cross-page dependencies or irregular multi-column structures may lead to imperfect reading order reconstruction.

### 6.2 DATA COVERAGE LIMITATIONS

Model performance is influenced by the distribution and diversity of training data. Degradation may occur in scenarios involving:

\- Extremely low-resolution or heavily distorted documents,

• Highly complex mathematical expressions,

\- Dense or irregular tabular structures,

• Underrepresented languages in the training corpus.

### 6.3 STRUCTURED OUTPUT VARIABILITY

As a generative model, GLM-OCR may exhibit minor stochastic variation in formatting behaviors, particularly in line breaks and whitespace handling. Although reinforcement learning and structural supervision mitigate this effect, strict formatting guarantees cannot be fully ensured.

### 6.4 KEY INFORMATION EXTRACTION

While the model supports prompt-based KIE, extraction accuracy depends on prompt specification and schema clarity. In complex forms with implicit or ambiguous field boundaries, incomplete or redundant outputs may occur.

These limitations represent areas for continued research and system refinement.

## 7 CONCLUSION

This report introduces GLM-OCR as a practical solution for structured document understanding under real-world system constraints. Instead of relying on large model scaling, the design prioritizes controllable latency, memory efficiency, and structured output reliability. Through the combination of layout-aware preprocessing and multi-token decoding, the system improves throughput and stability while maintaining competitive recognition accuracy across diverse document types. The results indicate that careful alignment between model architecture, decoding strategy, and task structure can yield substantial efficiency gains without increasing parameter scale.

From an engineering perspective, GLM-OCR demonstrates that document intelligence systems benefit from modular pipelines, efficient generation mechanisms, and deployment-oriented optimization. The model supports local inference, cloud-based serving, and domain-specific fine-tuning, enabling integration into heterogeneous production environments. Future development will focus on improving robustness under extreme layout complexity, enhancing multilingual coverage, and strengthening structured output consistency to further reduce downstream integration costs.

## REFERENCES

[1] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

[2] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025.

[3] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

[4] chatdoc com. Ocrflux. https://github.com/chatdoc-com/OCRFlux, 2025. Accessed:2025-09-25.

[5] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, Yue Zhang, Yubo Zhang, Handong Zheng, Jing Zhang, Jun Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr-vl: Boosting multilingual document parsing via a 0.9b ultra-compact vision-language model, 2025. URL https://arxiv.org/abs/2510.14528.

[6] Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, Yue Zhang, Wenyu Lv, Kui Huang, Yichao Zhang, Jing Zhang, Jun Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr 3.0 technical report, 2025. URL https://arxiv.org/abs/2507.05595.

[7] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, Yue Zhang, Yubo Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr-vl-1.5: Towards a multi-task 0.9b vlm for robust in-the-wild document parsing, 2026. URL https://arxiv.org/abs/2601.21957.

[8] Hao Feng, Shu Wei, Xiang Fei, Wei Shi, Yingdong Han, Lei Liao, Jinghui Lu, Binghong Wu, Qi Liu, Chunhui Lin, et al. Dolphin: Document image parsing via heterogeneous anchor prompting. arXiv preprint arXiv:2505.14059, 2025.

[9] Team GLM, Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Diego Rojas, Guanyu Feng, Hanlin Zhao, Hanyu Lai, Hao Yu, Hongning Wang, Jiadai Sun, Jiajie Zhang, Jiale Cheng, Jiayi Gui, Jie Tang, Jing Zhang, Juanzi Li, Lei Zhao, Lindong Wu, Lucen Zhong, Mingdao Liu, Minlie Huang, Peng Zhang, Qinkai Zheng, Rui Lu, Shuaiqi Duan, Shudan Zhang, Shulin Cao, Shuxun Yang, Weng Lam Tam, Wenyi Zhao, Xiao Liu, Xiao Xia, Xiaohan Zhang, Xiaotao Gu, Xin Lv, Xinghan Liu, Xinyi Liu, Xinyue Yang, Xixuan Song, Xunkai Zhang, Yifan An, Yifan Xu, Yilin Niu, Yuantao Yang, Yueyan Li, Yushi Bai, Yuxiao Dong, Zehan Qi, Zhaoyu Wang, Zhen Yang, Zhengxiao Du, Zhenyu Hou, and Zihan Wang. Chatglm: A family of large language models from glm-130b to glm-4 all tools, 2024.

[10] Google DeepMind. Gemini 2.5. https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/, 2025.

[11] Google DeepMind. Gemini 3.0. https://blog.google/products-and-platforms/products/gemini/gemini-3-collection/, 2025.

[12] JaidedAI. Easyocr. https://github.com/JaidedAI/EasyOCR, 2020.

[13] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023.

[14] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Zidun Guo, Jiarui Zhang, Xinyu Wang, and Xiang Bai. Monkeyocr: Document parsing with a structure-recognition-relation triplet paradigm. arXiv preprint arXiv:2506.05218, 2025.

[15] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024.

[16] Yuan Liu, Zhongyin Zhao, Le Tian, Haicheng Wang, Xubing Ye, Yangxiu You, Zilin Yu, Chuhan Wu, Xiao Zhou, Yang Yu, et al. Points-reader: Distillation-free adaptation of vision-language models for document conversion. arXiv preprint arXiv:2509.01215, 2025.

[17] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. Science China Information Sciences, 67(12), December 2024. ISSN 1869-1919. doi: 10.1007/s11432-024-4235-6. URL http://dx.doi.org/10.1007/s11432-024-4235-6.

[18] Souvik Mandal, Nayancy Gupta, Ashish Talewar, Paras Ahuja, Prathamesh Juvatkar, and Gourinath Banda. Idpleaderboard: A unified leaderboard for intelligent document processing tasks. https://idp-leaderboard.org, 2025.

[19] Souvik Mandal, Ashish Talewar, Paras Ahuja, and Prathamesh Juvatkar. Nanonets-ocr-s: A model for transforming documents into structured markdown with intelligent content recognition and semantic tagging, 2025.

[20] Mistral AI Team. Mistral-ocr. https://mistral.ai/news/mistral-ocr?utm\_source=ai-bot.cn, 2025.

[21] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. Mineru2. 5: A decoupled vision-language model for efficient high-resolution document parsing. arXiv preprint arXiv:2509.22186, 2025.

[22] OpenAI. Gpt-5.2 system card, 2025. URL https://cdn.openai.com/pdf/3a4153c8-c748-4b71-8e31-aecbde944f8d/oai\_5\_2\_system-card.pdf.

[23] opendatalab. Mineru2.0-2505-0.9b. https://huggingface.co/opendatalab/MinerU2.0-2505-0.9B, 2025.

[24] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, Jin Shi, Fan Wu, Pei Chu, Minghao Liu, Zhenxiang Li, Chao Xu, Bo Zhang, Botian Shi, Zhongying Tu, and Conghui He. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations, 2024. URL https://arxiv.org/abs/2412.07626.

[25] Vik Paruchuri. Marker. https://github.com/datalab-to/marker, 2025. Accessed: 2025-09-25.

[26] Jake Poznanski, Jon Borchardt, Jason Dunkelberger, Regan Huff, Daniel Lin, Aman Rangapur, Christopher Wilhelm, Kyle Lo, and Luca Soldaini. olmocr: Unlocking trillions of tokens in pdfs with vision language models. arXiv preprint arXiv:2502.18443, 2025.

[27] rednote-hilab. dots.ocr: Multilingual document layout parsing in a single vision-language model, 2025.

[28] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

[29] Ray Smith. An overview of the tesseract ocr engine. In Ninth international conference on document analysis and recognition (ICDAR 2007), volume 2, pp. 629–633. IEEE, 2007.

[30] ByteDance Seed Team. Seed1.5-vl technical report. arXiv preprint arXiv:2505.07062, 2025.

[31] V Team, Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, Shuaiqi Duan, Weihan Wang, Yan Wang, Yean Cheng, Zehai He, Zhe Su, Zhen Yang, Ziyang Pan, Aohan Zeng, Baoxu Wang, Bin Chen, Boyan Shi, Changyu Pang, Chenhui Zhang, Da Yin, Fan Yang, Guoqing Chen, Jiazheng Xu, Jiale Zhu, Jiali Chen, Jing Chen, Jinhao Chen, Jinghao Lin, Jinjiang Wang, Junjie Chen, Leqi Lei, Letian Gong, Leyi Pan, Mingdao Liu, Mingde Xu, Mingzhi Zhang, Qinkai Zheng, Sheng Yang, Shi Zhong, Shiyu Huang, Shuyuan Zhao, Siyan Xue, Shangqin Tu, Shengbiao Meng, Tianshu Zhang, Tianwei Luo, Tianxiang Hao, Tianyu Tong, Wenkai Li, Wei Jia, Xiao Liu, Xiaohan Zhang, Xin Lyu, Xinyue Fan, Xuancheng Huang, Yanling Wang, Yadong Xue, Yanfeng Wang, Yanzi Wang, Yifan An, Yifan Du, Yiming Shi, Yiheng Huang, Yilin Niu, Yuan Wang, Yuanchang Yue, Yuchen Li, Yutao Zhang, Yuting Wang, Yu Wang, Yuxuan Zhang, Zhao Xue, Zhenyu Hou, Zhengxiao Du, Zihan Wang, Peng Zhang, Debing Liu, Bin Xu, Juanzi Li, Minlie Huang, Yuxiao Dong, and Jie Tang. Glm-4.5v and glm-4.1v-thinking: Towards versatile multimodal reasoning with scalable reinforcement learning, 2025. URL https://arxiv.org/abs/2507.01006.

[32] Bin Wang, Zhuangcheng Gu, Guang Liang, Chao Xu, Bo Zhang, Botian Shi, and Conghui He. Unimernet: A universal network for real-world mathematical expression recognition, 2024. URL https://arxiv.org/abs/2404.15254.

[33] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. arXiv preprint arXiv:2508.18265, 2025.

[34] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr: Contexts optical compression. arXiv preprint arXiv:2510.18234, 2025.

[35] Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du, Qinkai Zheng, Bin Chen, Da Yin, Chendi Ge, Chengxing Xie, Cunxiang Wang, et al. Glm-5: from vibe coding to agentic engineering. arXiv preprint arXiv:2602.15763, 2026.

[36] Xu Zhong, Elaheh Shafiei Bavani, and Antonio Jimeno Yepes. Image-based table recognition: data, model, and evaluation. arXiv preprint arXiv:1911.10683, 2019.

[37] Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. Internvl3: Exploring advanced training and test-time recipes for open-source multimodal models. arXiv preprint arXiv:2504.10479, 2025.
