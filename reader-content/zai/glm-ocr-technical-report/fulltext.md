---
id: zai:glm-ocr-technical-report
title: GLM-OCR Technical Report
source_url: https://arxiv.org/abs/2603.10910v2
source_sha256: 58198ceae993a1f6bd7e690d27fc111c3e8146a04db8bb1294a6f4acfcb38e63
arxiv_id: 2603.10910
arxiv_version: v2
arxiv_eprint_sha256: 4d1061c6a739c13cb18fcbb8094bb2ab49d46b159843e84d6d7a8c2c050c4992
arxiv_main_tex: main.tex
---
# GLM-OCR Technical Report

**Abstract**

GLM-OCR is an efficient 0.9B-parameter compact multimodal model designed for real-world document understanding. It combines a 0.4B-parameter CogViT visual encoder with a 0.5B-parameter GLM language decoder, achieving a strong balance between computational efficiency and recognition performance. To address the inefficiency of standard autoregressive decoding in deterministic OCR tasks, GLM-OCR introduces a Multi-Token Prediction (MTP) mechanism that predicts multiple tokens per step, significantly improving decoding throughput while keeping memory overhead low through shared parameters. At the system level, a two-stage pipeline is adopted: PP-DocLayout-V3 first performs layout analysis, followed by parallel region-level recognition. Extensive evaluations on public benchmarks and industrial scenarios show that GLM-OCR achieves competitive or state-of-the-art performance in document parsing, text and formula transcription, table structure recovery, and key information extraction. Its compact architecture and structured generation make it suitable for both resource-constrained edge deployment and large-scale production systems.

**GLM-OCR Technical Report**

Shuaiqi Duan$^{\star 1}$ Yadong Xue$^{\star 1}$ Weihan Wang$^{\star 1}$ Zhe Su$^1$ Huan Liu$^1$\
Sheng Yang$^1$ Guobing Gan$^1$ Guo Wang$^1$ Zihan Wang$^1$ Shengdong Yan$^1$\
Dexin Jin$^1$ Yuxuan Zhang$^1$ Guohong Wen$^1$ Yanfeng Wang$^1$ Yutao Zhang$^1$\
Xiaohan Zhang$^1$ Wenyi Hong$^1$ Yukuo Cen$^1$ Da Yin$^1$ Bin Chen$^1$\
Wenmeng Yu$^{\dag 1}$ Xiaotao Gu$^{\dag 1}$ Jie Tang$^2$

$^1$Zhipu AI $^2$Tsinghua University\
$^\star$Equal contribution $\quad$ $^\dag$Project leader

|  |  |
|:---|:---|
|  **Code:** | <https://github.com/zai-org/GLM-OCR> |
| ![](images/3ef4dae29090059f512257793f81b69881d937ab3b5f8985e46cf5e2e4e2242e.webp) **Model:** | <https://huggingface.co/zai-org/GLM-OCR> |
|  **Demo:** | <https://ocr.z.ai/> |

![](images/b1fcc2be2ef29b5efa662c26628991af597c0e42cc585a230fb7a1d2c07acb91.webp)

Figure 1: Performance of GLM-OCR on OmniDocBench v1.5.

# 1 Introduction

Document understanding is a core capability in modern information systems, supporting the extraction and structuring of knowledge from visually rich and layout-intensive documents such as financial reports, scientific articles, contracts, and invoices. Traditional OCR systems \[15, 1, 10\] mainly focus on plain text transcription and rely on multi-stage pipelines with handcrafted rules for layout parsing and downstream information extraction. While effective for simple scenarios, these approaches often struggle with complex layouts, diverse document formats, and real-world production requirements.

Recent multimodal large language models (MLLMs) \[14, 23, 32\] unify visual perception and language understanding within a single framework and significantly improve document understanding performance. However, their large model size and autoregressive decoding paradigm lead to high computational cost, slow inference, and substantial memory consumption, which makes large-scale deployment under high-concurrency or edge environments challenging.

In practical production systems, document intelligence solutions must simultaneously provide: (1) strong performance on complex content such as tables, formulas, code, and seals, (2) high-throughput and low-latency inference, and (3) flexible integration and domain adaptation. GLM-OCR is developed to address these system-level requirements within a unified multimodal framework.

**GLM-OCR** is a lightweight multimodal OCR model for comprehensive document understanding. Built on the GLM-V encoder–decoder framework \[23\], it combines a 0.4B-scale CogViT visual encoder trained in large-scale image–text data, a lightweight cross-modal connector and a 0.5B-scale GLM language decoder \[24\]. The entire model contains only 0.9B parameters, enabling high-throughput and low-latency inference while maintaining strong recognition performance.

Beyond architectural optimization, GLM-OCR also considers the mismatch between conventional autoregressive generation and the characteristics of OCR tasks. OCR is inherently a deterministic task with strong local dependencies and explicit structural supervision, where strictly autoregressive token-by-token decoding is inefficient. Therefore, we introduce Multi-Token Prediction (MTP) \[18\] into both training and inference. MTP enables the simultaneous prediction of multiple tokens, substantially improving training efficiency and decoding throughput while preserving recognition accuracy, and is particularly advantageous for long structured outputs such as tables. To control the additional memory overhead introduced by MTP, we further adopt a parameter-sharing scheme across the draft models, which substantially reduces the additional GPU memory overhead \[25\]. In practice, GLM-OCR is trained to predict ten tokens per step and generates 5.2 tokens per decoding step on average at inference time, bringing approximately 50% throughput improvement.

At the system level, GLM-OCR adopts a two-stage pipeline consisting of layout analysis and parallel content recognition. The layout stage is powered by PP-DocLayout-V3 \[12\], which detects structured regions and enables parallel recognition across different document areas. This design improves both robustness and processing efficiency for complex real-world documents.

**Results.** Figure 1 shows that GLM-OCR achieves 94.6 on OmniDocBench v1.5 \[9\], ranking first among all evaluated models despite its compact 0.9B size. Besides, GLM-OCR delivers strong performance across text recognition, formula recognition, table parsing, and key information extraction, reaching 94.0 on OCRBench (Text) \[7\] and 96.5 on UniMERNet \[16\], and achieving 85.2 on PubTabNet \[13\] and 86.0 on TEDS [^1]. It also performs competitively on information extraction benchmarks such as Nanonets-KIE and Handwritten-Forms \[3\], with performance comparable to significantly larger general multimodal models.

In addition to public benchmarks, we evaluate GLM-OCR on six high-frequency real-world scenarios, including code document parsing, natural-scene table recognition, handwritten text recognition, multilingual OCR [^2], seal recognition, and receipt KIE. GLM-OCR consistently delivers strong results across all settings, achieving 91.5 on real-world table recognition, 90.5 on seal recognition, and 94.5 on receipt KIE. These results indicate that GLM-OCR generalizes beyond curated benchmarks and remains effective under practical production conditions.

**Deployment and Finetuning.** GLM-OCR supports efficient inference with modern serving frameworks such as vLLM \[34\] [^3], SGLang [^4], and Ollama [^5], enabling deployment in both large-scale and resource-constrained edge scenarios. It also provides full finetuning support through LLaMA-Factory [^6], enabling rapid adaptation to domain-specific document understanding tasks [^7].

# 2 Methodology

In this section, we present the overall design of the GLM-OCR framework, including its architectural components, task formulation, and training strategy. We first introduce the core design motivations that guide our system, followed by a detailed description of the model architecture and task-specific pipelines. Finally, we elaborate on the multi-stage training recipe that progressively aligns visual and language representations, enhances structured generation ability, and optimizes task performance through supervised and reinforcement learning.

![](images/8c68a324bdc890559bf5c896eb4e5af0d40badc00fa70334938067ffd1a9416f.webp)

Figure 2: Overall architecture and workflow of the GLM-OCR framework. This system supports two primary tasks: Document Parsing (Task 1), which combines layout detection and region cropping to produce structured Markdown and JSON outputs; and Key Information Extraction (Task 2), which directly extracts structured JSON data based on input visual prompts.

## 2.1 Model Overview

To provide a comprehensive understanding of the GLM-OCR architecture, we first discuss the primary design rationale behind our approach, followed by a detailed description of the model structure and its execution across different tasks.

#### Motivation.

Three fundamental observations and goals in document understanding inform our architectural design:

**1. Integration of Layout Analysis in Document Parsing:** In practice, we observe that small-scale models are highly susceptible to hallucinations and repetitive generation when processing documents with complex layouts. By explicitly introducing a layout analysis module prior to recognition, we decompose complex layout structures into multiple simpler sub-problems, significantly enhancing the overall performance and stability of the model. Furthermore, partitioning large, complex pages into smaller, independent regions allows for parallel recognition, which substantially improves inference efficiency.

**2. Incorporation of Key Information Extraction (KIE):** Document parsing and KIE can both be formulated as structured generation problems conditioned on visual inputs. While document parsing focuses on reconstructing the full structural representation of a document (e.g., Markdown or JSON), KIE aims to generate task-specific structured fields from the same visual source. From a modeling perspective, both tasks require: (i) robust visual-text alignment, (ii) structural reasoning over layout and semantic regions, and (iii) the ability to generate well-formed structured outputs.

Therefore, instead of treating them as isolated pipelines, we unify them under a shared generative framework. This design encourages the model to learn generalizable document-level representations while leveraging task-specific prompts to control output formats. Such a unified formulation improves parameter efficiency and promotes cross-task knowledge transfer without introducing additional architectural complexity.

**3. Adoption of Multi-Token Prediction (MTP):** Standard LLM decoding generates one token at a time, which can be computationally expensive and slow for long-form document generation. We employ Multi-token Prediction (MTP) to address two primary challenges:

- *Inference Speed:* By predicting $k$ tokens simultaneously, we significantly reduce the total number of decoding steps.

- *Contextual Modeling:* MTP encourages the model to plan further ahead. This is particularly beneficial in OCR tasks where structural tokens (e.g., table tags or Markdown syntax) exhibit strong local dependencies. Consequently, this approach yields fewer "broken" tags and produces more robust structured outputs.

#### Architecture.

As illustrated in Figure 1, the system is centered around the GLM-OCR Core, which follows a vision-language generative paradigm. The core model consists of:

- **Vision Encoder (CogViT, 400M parameters):** Responsible for extracting high-level visual representations from document images.

- **LLM Decoder (GLM, 500M parameters):** An autoregressive language model that generates structured textual outputs conditioned on visual embeddings and textual prompts.

The visual features produced by the encoder are projected into the language embedding space and fed into the decoder as prefix tokens. During decoding, the model predicts structured outputs (e.g., Markdown or JSON) in an autoregressive manner.

To improve decoding efficiency and structural consistency, we introduce a Multi-Token Prediction (MTP) mechanism. In addition to the main prediction head, we attach $k$ shared-parameter auxiliary heads that simultaneously predict the next $k$ tokens. These heads share the same parameters but are trained to model different future offsets. During inference, this allows the model to generate multiple tokens per step, reducing latency while encouraging better local structural coherence.

The framework supports two primary tasks under a unified generative formulation:

**Task 1: Document Parsing.**

Given a document image, the pipeline first performs layout analysis using PPDocLayoutV3, which decomposes the document into semantically coherent regions (e.g., paragraphs, tables, formulas). Each region is independently processed by the GLM-OCR Core.

The generated regional outputs are subsequently aggregated by a Merge & Post Process module, which restores the reading order and produces structured outputs in Markdown and JSON formats. This modular design reduces hallucination risks, improves robustness to complex layouts, and enables parallel processing of document regions.

**Task 2: Key Information Extraction.**

For KIE, the full document image is directly fed into the GLM-OCR Core together with a task-specific textual prompt (e.g., instructing the model to extract invoice fields in JSON format). Unlike document parsing, this task does not rely on explicit layout cropping. Instead, the model learns to attend to relevant visual regions implicitly under prompt guidance.

Both tasks are thus unified as conditional structured generation problems, differing only in preprocessing strategy and prompt specification.

## 2.2 Training Recipe

The training process of GLM-OCR is divided into several distinct stages, systematically progressing from vision-language alignment to task-specific refinement and reinforcement learning. The detailed training recipe, including the data types, learning rates, and training scale for each phase, is summarized in Table 1.

| **Stage** | **Phase** | **Data Types** |
|:---|:---|:---|
| Stage 1 | Vision Encoder Training | Image-text pairs, Grounding / Retrieval data |
| Stage 2.1 | Pretrain | Image-text pairs, Document parsing, Grounding, VQA |
| Stage 2.2 | Pretrain with MTP | Document parsing, Grounding, VQA |
| Stage 3 | SFT with MTP | Text / Formula / Table recognition, KIE |
| Stage 4 | RL | Text / Formula / Table recognition, KIE |

Table 1: Training Recipe for GLM-OCR across different stages.

#### Stage 1: Vision Encoder Training.

We first train the vision encoder using large-scale image-text and grounding data to establish strong visual representation capabilities. In this stage, the model is trained on a dataset scaled up to tens of billions of image-text pairs. The training incorporates a dual objective of MIM and CLIP tasks. Furthermore, we employ knowledge distillation from an in-house ViT with a larger parameter size to further enhance the encoder’s feature extraction capability.

#### Stage 2: Vision-Language Pretraining.

In Stage 2.1, we append GLM-0.5B to the Vision Transformer (ViT) and jointly pretrain the full model on image-text, document parsing, grounding, and VQA data to align multimodal representations. In Stage 2.2, we introduce the Multi-Token Prediction (MTP) objective to adapt the decoder for efficient structured generation.

#### Stage 3: Supervised Fine-Tuning (SFT).

In this stage, we fine-tune the model on curated OCR datasets covering text recognition, formula transcription, table structure recovery, and key information extraction. The objective is to specialize the model for high-precision structured outputs under real-world document distributions. Multi-Token Prediction remains enabled to ensure consistency between training and inference. The data mixture is balanced to prevent overfitting to any single sub-task and to maintain cross-task generalization.

#### Stage 4: Reinforcement Learning (RL).

The final stage applies GRPO \[33\] to improve structured output reliability and task-specific accuracy. Training samples are generated via rollout from the SFT model, evaluated automatically, and stratified by difficulty to construct a graded optimization set.

The reward function is task-aware and integrates both accuracy-based metrics and structural validation signals. The design is summarized in Table 2.

| **Task** | **Primary Accuracy Reward** | **Additional Constraints** |
|:---|:---|:---|
| Text Recognition | Normalized Edit Distance | Repetition penalty |
| Formula Recognition | CDM score | Structural validity check |
| Table Recognition | TEDS score | Tag closure verification, structural parsing |
| Key Information Extraction (KIE) | Field-level F1 score | JSON parse validation, missing/duplicate field penalty |
| **Global Regularization:** Repetition ratio penalty, malformed structure penalty |  |  |

Table 2: Reward function design in Stage 4 RL training.

# 3 Evaluation

In this section, we evaluate the performance of GLM-OCR against current state-of-the-art pipeline tools, general Vision-Language Models (VLMs), and specialized OCR VLMs. To provide a comprehensive assessment, the evaluation is divided into two parts: standard Public Benchmarks and custom In-House Benchmarks.

## 3.1 Public Benchmarks

We first evaluate GLM-OCR on widely recognized public datasets encompassing Document Parsing and KIE tasks.

#### Overall Benchmark Performance.

As shown in Table 3, GLM-OCR demonstrates superior performance across the majority of standard datasets. In Document Parsing, our model achieves the highest scores on OmniDocBench v1.5 (94.6), OCRBench Text (94.0), UniMERNet (96.5), and TEDS_TEST (86.0). It remains highly competitive on PubTabNet (85.2), trailing only MinerU 2.5. Furthermore, GLM-OCR establishes a clear SOTA in KIE, outperforming all available open-source competitors on Nanonets-KIE (93.7) and Handwritten-KIE (86.1), and even narrowing the gap with closed-source giants like Gemini-3-Pro.

:

| **Dataset** | **GLM-OCR** | **PaddleOCR**, **-VL-1.5** | **Deepseek**, **-OCR2** | **MinerU**, **2.5** | **dots.ocr** | <span style="color: gray">**Gemini-3**</span>, <span style="color: gray">**-Pro**</span> | <span style="color: gray">**GPT-5.2**</span>, <span style="color: gray">**-2025-12-11**</span> |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| ***Document Parsing*** |  |  |  |  |  |  |  |
| OmniDocBench v1.5 | **94.6** | 94.5 | 91.1 | 90.7 | 88.4 | <span style="color: gray">90.3</span> | <span style="color: gray">85.4</span> |
| OCRBench (Text) | **94.0** | 75.3 | 34.7 | 75.3 | 92.1 | <span style="color: gray">91.9</span> | <span style="color: gray">83.7</span> |
| UniMERNet | **96.5** | 96.1 | 85.8 | 96.4 | 90.0 | <span style="color: gray">96.4</span> | <span style="color: gray">90.5</span> |
| PubTabNet | 85.2 | 84.6 | \- | **88.4** | 71.0 | <span style="color: gray">91.4</span> | <span style="color: gray">84.4</span> |
| TEDS_TEST | **86.0** | 83.3 | \- | 85.4 | 62.4 | <span style="color: gray">81.8</span> | <span style="color: gray">67.6</span> |
| ***Key Information Extraction*** |  |  |  |  |  |  |  |
| Nanonets-KIE | **93.7** | \- | \- | \- | \- | <span style="color: gray">95.2</span> | <span style="color: gray">87.5</span> |
| Handwritten-KIE | **86.1** | \- | \- | \- | \- | <span style="color: gray">94.5</span> | <span style="color: gray">78.2</span> |

#### OmniDocBench v1.5 Analysis.

To better understand the model’s document parsing capabilities, we present a granular breakdown of the OmniDocBench v1.5 results in Table 4. This benchmark compares pipeline tools, general VLMs of varying sizes, and specialized VLMs.

Remarkably, despite possessing only 0.9B parameters, GLM-OCR achieves the highest Overall score (94.62), outperforming not only direct specialized competitors like PaddleOCR-VL-1.5 (94.50) and MinerU2.5 (90.67) but also massive general VLMs such as Qwen3-VL-235B (89.15) and Gemini-3 Pro (90.33).

A breakdown of sub-metrics indicates strong performance in table structure recovery. It achieves the absolute best scores in table recognition, scoring 93.96 on Table$_{TEDS}$ and 96.39 on Table$_{TEDS-S}$. While PaddleOCR-VL-1.5 slightly edges out GLM-OCR in Text$_{Edit}$ (0.035 vs 0.040) and Formula$_{CDM}$ (94.21 vs 93.90), GLM-OCR’s exceptional table parsing capabilities secure its position as the top-performing model overall, proving that specialized, parameter-efficient architectures can rival or surpass scale-heavy models in complex document parsing.

| **Model Type** | **Methods** | **Params** | **Overall**$\uparrow$ | **Text**$\downarrow$ , **Edit** | **Formula**$\uparrow$ , **CDM** | **Table**$\uparrow$ , **TEDS** | **Table**$\uparrow$ , **TEDS-S** | **Reading Order**$\downarrow$ , **Edit** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Pipeline Tools | Marker-1.8.2 \[4\] | \- | 71.30 | 0.206 | 76.66 | 57.88 | 71.17 | 0.250 |
|  | Mineru2-pipeline \[5\] | \- | 75.51 | 0.209 | 76.55 | 70.90 | 79.11 | 0.225 |
|  | PP-StructureV3 \[10\] | \- | 86.73 | 0.073 | 85.79 | 81.68 | 89.48 | 0.073 |
| General VLMs | GPT-4o \[2\] | \- | 75.02 | 0.217 | 79.70 | 67.07 | 76.09 | 0.148 |
|  | InternVL3-76B \[37\] | 76B | 80.33 | 0.131 | 83.42 | 70.64 | 77.74 | 0.113 |
|  | InternVL3.5-241B \[35\] | 241B | 82.67 | 0.142 | 87.23 | 75.00 | 81.28 | 0.125 |
|  | GPT-5.2 \[26\] | \- | 85.50 | 0.123 | 86.11 | 82.66 | 87.35 | 0.099 |
|  | Qwen2.5-VL-72B \[17\] | 72B | 87.02 | 0.094 | 88.27 | 82.15 | 86.22 | 0.102 |
|  | Gemini-2.5 Pro \[21\] | \- | 88.03 | 0.075 | 85.82 | 85.71 | 90.29 | 0.097 |
|  | Qwen3-VL \[14\] | 235B | 89.15 | 0.069 | 88.14 | 86.21 | 90.55 | 0.068 |
|  | Gemini-3 Pro \[22\] | \- | 90.33 | 0.065 | 89.18 | 88.28 | 90.29 | 0.071 |
| Specialized VLMs | Dolphin \[20\] | 0.3B | 74.67 | 0.125 | 67.85 | 68.70 | 77.77 | 0.124 |
|  | OCRFlux-3B \[8\] | 3B | 74.82 | 0.193 | 68.03 | 75.75 | 80.23 | 0.202 |
|  | Mistral OCR \[29\] | \- | 78.83 | 0.164 | 82.84 | 70.03 | 78.04 | 0.144 |
|  | POINTS-Reader \[28\] | 3B | 80.98 | 0.134 | 79.20 | 77.13 | 81.66 | 0.145 |
|  | olmOCR-7B \[31\] | 7B | 81.79 | 0.096 | 86.04 | 68.92 | 74.77 | 0.121 |
|  | Dolphin-1.5 \[20\] | 0.3B | 83.21 | 0.092 | 80.78 | 78.06 | 84.10 | 0.080 |
|  | MinerU2-VLM \[5\] | 0.9B | 85.56 | 0.078 | 80.95 | 83.54 | 87.66 | 0.086 |
|  | Nanonets-OCR-s \[6\] | 3B | 85.59 | 0.093 | 85.90 | 80.14 | 85.57 | 0.108 |
|  | MonkeyOCR-pro-1.2B \[27\] | 1.9B | 86.96 | 0.084 | 85.02 | 84.24 | 89.02 | 0.130 |
|  | Deepseek-OCR \[36\] | 3B | 87.01 | 0.073 | 83.37 | 84.97 | 88.80 | 0.086 |
|  | MonkeyOCR-3B \[27\] | 3.7B | 87.13 | 0.075 | 87.45 | 81.39 | 85.92 | 0.129 |
|  | dots.ocr \[19\] | 3B | 88.41 | 0.048 | 83.22 | 86.78 | 90.62 | 0.053 |
|  | MonkeyOCR-pro-3B \[27\] | 3.7B | 88.85 | 0.075 | 87.25 | 86.78 | 90.63 | 0.128 |
|  | MinerU2.5 \[30\] | 1.2B | 90.67 | 0.047 | 88.46 | 88.22 | 92.38 | 0.044 |
|  | PaddleOCR-VL \[11\] | 0.9B | 92.86 | 0.035 | 91.22 | 90.89 | 94.76 | 0.043 |
|  | PaddleOCR-VL-1.5 \[12\] | 0.9B | 94.50 | **0.035** | **94.21** | 92.76 | 95.79 | **0.042** |
|  | **GLM-OCR** | 0.9B | **94.62** | 0.040 | 93.90 | **93.96** | **96.39** | 0.044 |

## 3.2 In-House Benchmarks

To assess the robustness of GLM-OCR in highly complex, real-world industrial scenarios, we conducted evaluations on a custom suite of in-house benchmarks. These tasks include Code Document parsing, Real-world Table extraction, Handwritten Text recognition, Multilingual Text processing, Seal Recognition, and Receipt KIE.

| **Task** | **GLM-OCR** | **PaddleOCR**, **-VL-1.5** | **Deepseek**, **-OCR2** | **MinerU**, **2.5** | **dots.ocr** | <span style="color: gray">**Gemini-3**</span>, <span style="color: gray">**-Pro**</span> | <span style="color: gray">**GPT-5.2**</span>, <span style="color: gray">**-2025-12-11**</span> |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Code Document | **84.7** | 75.8 | 82.1 | 82.9 | 80.8 | <span style="color: gray">86.9</span> | <span style="color: gray">84.4</span> |
| Real-world Table | **91.5** | 86.1 | \- | 70.8 | 81.8 | <span style="color: gray">90.6</span> | <span style="color: gray">86.7</span> |
| Handwritten Text | 87.0 | **87.4** | 73.8 | 54.2 | 71.7 | <span style="color: gray">90.0</span> | <span style="color: gray">78.0</span> |
| Multilingual Text | **69.3** | 54.8 | 56.1 | 27.8 | 65.1 | <span style="color: gray">86.2</span> | <span style="color: gray">70.1</span> |
| Seal Recognition | **90.5** | 42.2 | 40.4 | \- | 63.0 | <span style="color: gray">91.3</span> | <span style="color: gray">58.8</span> |
| Receipt KIE | **94.5** | \- | \- | \- | \- | <span style="color: gray">97.3</span> | <span style="color: gray">83.5</span> |

As detailed in Table 5, GLM-OCR achieves the highest score in five out of six evaluated categories among the compared open-weight models. Most notably, GLM-OCR demonstrates a notable margin in challenging, niche domains:

- **Seal Recognition:** GLM-OCR achieves an exceptional score of 90.5, outperforming the next best open-weight model (dots.ocr at 63.0) by a massive margin and performing competitively with Gemini-3-Pro (91.3).

- **Multilingual Text:** The model excels in diverse linguistic contexts, scoring 69.3 compared to PaddleOCR-VL-1.5’s 54.8.

- **Complex Formatting:** It leads in Code Document parsing (84.7) and Real-world Table extraction (91.5), proving its utility in highly structured and noisy environments.

While PaddleOCR-VL-1.5 holds a marginal lead in Handwritten Text (87.4 vs. GLM-OCR’s 87.0), GLM-OCR remains highly effective. Crucially, in practical application tasks like Receipt KIE, GLM-OCR (94.5) easily surpasses proprietary models like GPT-5.2 (83.5). These in-house results validate that GLM-OCR is not merely optimizing for academic datasets but is highly capable of generalizing to the noisy, variable conditions of real-world OCR deployments.

# 4 Inference and Deployment

## 4.1 Local Deployment and SDK Integration

With a compact parameter scale of 0.9B, GLM-OCR is highly optimized for localized inference and resource-constrained environments. The model supports efficient deployment across mainstream frameworks, including vLLM, SGLang, and Ollama. To facilitate seamless integration, a comprehensive SDK is provided for end-to-end document parsing workflows [^8].

To assess operational efficiency, we conducted a comparative throughput analysis of various OCR pipelines. Under identical hardware configurations and testing conditions (single replica, single concurrency), we evaluated the parsing and Markdown-export speeds for both image and PDF inputs. As demonstrated in Table 6, GLM-OCR outperforms comparable methods, achieving a throughput of 1.86 pages/second for PDF documents and 0.67 images/second for standalone image files.

|                  |                 |                 |
|:-----------------|:---------------:|:---------------:|
| **Model**        | **Image Input** |  **PDF Input**  |
|                  | **(pages / s)** | **(pages / s)** |
| GLM-OCR          |    **0.67**     |    **1.86**     |
| PaddleOCR-VL-1.5 |      0.39       |      1.22       |
| Deepseek-OCR2    |      0.32       |       $-$       |
| MinerU2.5        |      0.18       |      0.48       |
| dots.ocr         |      0.10       |       $-$       |

Table 6: Throughput comparison of different OCR models for Image and PDF inputs.

## 4.2 Model-as-a-Service (MaaS) API

For cloud-based deployments, GLM-OCR is accessible via a MaaS API  [^9]. The service employs a highly cost-effective, unified pricing model for both input and output tokens, set at 0.2 RMB per million tokens. Under this pricing structure, an expenditure of 1 RMB is sufficient to process approximately 2,000 A4-sized scanned images or 200 simple-layout PDFs (10 pages each). This represents a significant reduction in operational overhead, decreasing processing costs to approximately one-tenth of those associated with traditional OCR solutions.

## 4.3 Fine-Tuning Capabilities

In scenarios where specific domain adaptation or enhanced task performance is required, GLM-OCR supports direct fine-tuning utilizing the LLaMA-Factory framework. Comprehensive tutorials and configuration guidelines for the fine-tuning process are available in the official repository: <https://github.com/zai-org/GLM-OCR/blob/main/examples/finetune/README.md>.

# 5 Intended Use Cases

## 5.1 Overview

GLM-OCR is designed to support both high-level document understanding workflows and lightweight optical character recognition (OCR) tasks. Depending on application requirements, users may (1) integrate the GLM-OCR SDK for complex document parsing pipelines, or (2) directly invoke the base model for focused recognition and structured information extraction tasks. This section describes the two primary usage paradigms and their representative application scenarios.

## 5.2 Document Parsing with GLM-OCR SDK

The GLM-OCR SDK [^10] provides a comprehensive interface for performing document parsing, including layout-aware parsing, multimodal recognition, and structured output generation. It is intended for enterprise-grade or production-level workflows where documents may contain heterogeneous content such as paragraphs, tables, mathematical expressions, and key-value pairs.

![](images/7479bbb2166739a08a14ce9774320f6d46a04d2429338e0f96eabdd4d9ce7e73.webp)

Figure 3: Example of GLM-OCR SDK for complex document parsing.

The output is generated in a structured markdown format, preserving logical document hierarchy and structural relationships. The example demonstrates that the SDK supports end-to-end parsing of heterogeneous documents while maintaining structural fidelity and semantic coherence.

## 5.3 Lightweight OCR and Information Extraction with the Base Model

In addition to the SDK, GLM-OCR can be directly used as a standalone model for lightweight OCR and targeted extraction tasks. This mode is appropriate for scenarios requiring lower integration overhead, flexible prompting, or rapid prototyping.

All tasks in this mode are controlled via explicit prompt instructions. Below we describe four primary task categories.

### 5.3.1 Text Recognition

**Prompt:**

    Text Recognition:

This mode is used for general printed or handwritten text transcription. The model outputs plain text corresponding to the visible textual content in the input image.

#### Example Scenario.

![](images/eb5a7fd918da46939c36d734ce96a2de0b40af236c231611cc518f08f24bdc31.webp)

Figure 4: Example of GLM-OCR Text Recognition.

Figure 4 illustrates a real-world text recognition scenario using a restaurant menu board containing multilingual content (e.g., Italian dish names and English phrases) and price annotations with special characters (e.g., the euro symbol). The input image exhibits typical challenges such as handwritten-style fonts, varying character sizes, non-uniform spacing, perspective distortion, and background clutter.

Despite these complexities, the model accurately transcribes the textual content while preserving the original line structure and semantic grouping. In particular, it correctly reconstructs line breaks, capitalization, punctuation, numerical values, and currency symbols (e.g., “5,10€”, “14,00”), demonstrating robustness to layout variations and moderate visual noise. This example highlights the model’s ability to perform reliable optical character recognition in unconstrained, real-world environments.

### 5.3.2 Table Recognition

**Prompt:**

    Table Recognition:

This task focuses on recovering the structural representation of tabular data. The output may be formatted as Markdown tables or structured text that preserves row and column alignment.

#### Example Scenario.

![](images/d1205a7e03bae5a8b8b4dc615e5b0e87c3ab8c46fb02e18a0d26b4a3fcdbd942.webp)

Figure 5: Example of GLM-OCR Table Recognition.

Figure 5 presents a clinical summary table containing hierarchical column headers, merged cells, percentage values, missing-value indicators, and statistical annotations (e.g., p-values). The input image exhibits typical document-analysis challenges, including low contrast, dense numerical content, multi-level header grouping, and complex row–column alignment.

GLM-OCR accurately reconstructs the logical table structure by identifying column groups (e.g., surgical vs. non-surgical cohorts), preserving header hierarchies, and correctly aligning numerical entries with their corresponding attributes. In addition to faithfully transcribing cell content, the model maintains structural consistency such as row ordering, column correspondence, and percentage–value pairing. This structured reconstruction enables direct conversion into machine-readable formats (e.g., CSV or spreadsheet tables), thereby facilitating downstream statistical analysis, data validation, and automated reporting workflows.

### 5.3.3 Formula Recognition

**Prompt:**

    Formula Recognition:

This mode is intended for recognizing mathematical expressions and converting them into structured formats (e.g., LaTeX).

#### Example Scenario.

![](images/9bbe63ac8f0dd907ef47ca02eac47caaa5d70d33aecdf23262ba8bef714701f4.webp)

Figure 6: Example of GLM-OCR Formula Recognition.

Given an image containing inline and display equations from a scientific manuscript, the model transcribes the formulas into syntactically valid LaTeX expressions. The output preserves operators, superscripts, subscripts, and fraction structures, enabling direct reuse in academic or technical documentation.

As depicted in Figure 6, given an image containing dense mathematical equations, GLM-OCR accurately transcribes the visual content into syntactically valid LaTeX expressions. The model demonstrates high fidelity in parsing complex two-dimensional spatial layouts, successfully preserving intricate structural elements such as matrices, determinants, and multi-level subscripts. This precise reconstruction eliminates the need for manual correction, enabling direct and seamless reuse in academic and technical documentation.

### 5.3.4 Key Information Extraction

For structured information extraction tasks, the prompt must explicitly specify a strict JSON schema. The model is expected to generate output that conforms to the provided format.

#### Example Scenario.

![](images/f1b0d10aa38d4051d1220cd4ac84463e6885c45ab71820d2a50b48cd1dd01b1b.webp)

Figure 7: Example of GLM-OCR Key Information Extraction.

In a representative example involving a dense customs declaration form, the model successfully extracts structured fields based on a detailed input prompt. It accurately populates complex, nested JSON entities—such as shipper details, unified social credit codes, and itemized goods information—directly from the visual layout. The output strictly adheres to the user-provided JSON schema, eliminating hallucinated keys and facilitating seamless integration into automated processing pipelines or structured databases.

## 5.4 Summary of Usage Paradigms

The two usage modes address complementary needs:

- **GLM-OCR SDK** is designed for comprehensive, layout-aware, multi-element document parsing in production environments.

- **Base model prompting** enables lightweight, flexible OCR and targeted information extraction for modular or task-specific applications.

Together, these paradigms allow GLM-OCR to support a broad spectrum of document understanding workflows, ranging from rapid prototyping to enterprise-scale deployment.

# 6 Limitations

Although GLM-OCR demonstrates competitive performance across diverse benchmarks and practical scenarios, several limitations remain.

## 6.1 Two-Stage Architectural Constraints

The current two-stage pipeline, consisting of layout analysis followed by region-level recognition, may introduce error propagation. In cases of inaccurate layout detection, downstream recognition performance may degrade. Additionally, complex layouts involving cross-page dependencies or irregular multi-column structures may lead to imperfect reading order reconstruction.

## 6.2 Data Coverage Limitations

Model performance is influenced by the distribution and diversity of training data. Degradation may occur in scenarios involving:

- Extremely low-resolution or heavily distorted documents,

- Highly complex mathematical expressions,

- Dense or irregular tabular structures,

- Underrepresented languages in the training corpus.

## 6.3 Structured Output Variability

As a generative model, GLM-OCR may exhibit minor stochastic variation in formatting behaviors, particularly in line breaks and whitespace handling. Although reinforcement learning and structural supervision mitigate this effect, strict formatting guarantees cannot be fully ensured.

## 6.4 Key Information Extraction

While the model supports prompt-based KIE, extraction accuracy depends on prompt specification and schema clarity. In complex forms with implicit or ambiguous field boundaries, incomplete or redundant outputs may occur.

These limitations represent areas for continued research and system refinement.

# 7 Conclusion

This report introduces GLM-OCR as a practical solution for structured document understanding under real-world system constraints. Instead of relying on large model scaling, the design prioritizes controllable latency, memory efficiency, and structured output reliability. Through the combination of layout-aware preprocessing and multi-token decoding, the system improves throughput and stability while maintaining competitive recognition accuracy across diverse document types. The results indicate that careful alignment between model architecture, decoding strategy, and task structure can yield substantial efficiency gains without increasing parameter scale.

From an engineering perspective, GLM-OCR demonstrates that document intelligence systems benefit from modular pipelines, efficient generation mechanisms, and deployment-oriented optimization. The model supports local inference, cloud-based serving, and domain-specific fine-tuning, enabling integration into heterogeneous production environments. Future development will focus on improving robustness under extreme layout complexity, enhancing multilingual coverage, and strengthening structured output consistency to further reduce downstream integration costs.

## References

[1] JaidedAI. Easyocr. <https://github.com/JaidedAI/EasyOCR>, 2020.

[2] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. , 2023.

[3] Souvik Mandal, Nayancy Gupta, Ashish Talewar, Paras Ahuja, Prathamesh Juvatkar, and Gourinath Banda. Idpleaderboard: A unified leaderboard for intelligent document processing tasks. https://idp-leaderboard.org, 2025.

[4] Vik Paruchuri. Marker. <https://github.com/datalab-to/marker>, 2025. Accessed: 2025-09-25.

[5] opendatalab. Mineru2.0-2505-0.9b. <https://huggingface.co/opendatalab/MinerU2.0-2505-0.9B>, 2025.

[6] Souvik Mandal, Ashish Talewar, Paras Ahuja, and Prathamesh Juvatkar. Nanonets-ocr-s: A model for transforming documents into structured markdown with intelligent content recognition and semantic tagging, 2025.

[7] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12), December 2024.

[8] chatdoc com. Ocrflux. <https://github.com/chatdoc-com/OCRFlux>, 2025. Accessed:2025-09-25.

[9] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, Jin Shi, Fan Wu, Pei Chu, Minghao Liu, Zhenxiang Li, Chao Xu, Bo Zhang, Botian Shi, Zhongying Tu, and Conghui He. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations, 2024.

[10] Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, Yue Zhang, Wenyu Lv, Kui Huang, Yichao Zhang, Jing Zhang, Jun Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr 3.0 technical report, 2025.

[11] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, Yue Zhang, Yubo Zhang, Handong Zheng, Jing Zhang, Jun Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr-vl: Boosting multilingual document parsing via a 0.9b ultra-compact vision-language model, 2025.

[12] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, Yue Zhang, Yubo Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr-vl-1.5: Towards a multi-task 0.9b vlm for robust in-the-wild document parsing, 2026.

[13] Xu Zhong, Elaheh ShafieiBavani, and Antonio Jimeno Yepes. Image-based table recognition: data, model, and evaluation. , 2019.

[14] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report. , 2025.

[15] Ray Smith. An overview of the tesseract ocr engine. In *Ninth international conference on document analysis and recognition (ICDAR 2007)*, volume 2, pages 629–633. IEEE, 2007.

[16] Bin Wang, Zhuangcheng Gu, Guang Liang, Chao Xu, Bo Zhang, Botian Shi, and Conghui He. Unimernet: A universal network for real-world mathematical expression recognition, 2024.

[17] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. , 2025.

[18] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. , 2024.

[19] rednote-hilab. dots.ocr: Multilingual document layout parsing in a single vision-language model, 2025.

[20] Hao Feng, Shu Wei, Xiang Fei, Wei Shi, Yingdong Han, Lei Liao, Jinghui Lu, Binghong Wu, Qi Liu, Chunhui Lin, et al. Dolphin: Document image parsing via heterogeneous anchor prompting. , 2025.

[21] Google DeepMind. Gemini 2.5. <https://blog.google/technology/google-deepmind/gemini-model-thinking-updates-march-2025/>, 2025.

[22] Google DeepMind. Gemini 3.0. <https://blog.google/products-and-platforms/products/gemini/gemini-3-collection/>, 2025.

[23] V Team, Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, Shuaiqi Duan, Weihan Wang, Yan Wang, Yean Cheng, Zehai He, Zhe Su, Zhen Yang, Ziyang Pan, Aohan Zeng, Baoxu Wang, Bin Chen, Boyan Shi, Changyu Pang, Chenhui Zhang, Da Yin, Fan Yang, Guoqing Chen, Jiazheng Xu, Jiale Zhu, Jiali Chen, Jing Chen, Jinhao Chen, Jinghao Lin, Jinjiang Wang, Junjie Chen, Leqi Lei, Letian Gong, Leyi Pan, Mingdao Liu, Mingde Xu, Mingzhi Zhang, Qinkai Zheng, Sheng Yang, Shi Zhong, Shiyu Huang, Shuyuan Zhao, Siyan Xue, Shangqin Tu, Shengbiao Meng, Tianshu Zhang, Tianwei Luo, Tianxiang Hao, Tianyu Tong, Wenkai Li, Wei Jia, Xiao Liu, Xiaohan Zhang, Xin Lyu, Xinyue Fan, Xuancheng Huang, Yanling Wang, Yadong Xue, Yanfeng Wang, Yanzi Wang, Yifan An, Yifan Du, Yiming Shi, Yiheng Huang, Yilin Niu, Yuan Wang, Yuanchang Yue, Yuchen Li, Yutao Zhang, Yuting Wang, Yu Wang, Yuxuan Zhang, Zhao Xue, Zhenyu Hou, Zhengxiao Du, Zihan Wang, Peng Zhang, Debing Liu, Bin Xu, Juanzi Li, Minlie Huang, Yuxiao Dong, and Jie Tang. Glm-4.5v and glm-4.1v-thinking: Towards versatile multimodal reasoning with scalable reinforcement learning, 2025.

[24] Team GLM, Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Diego Rojas, Guanyu Feng, Hanlin Zhao, Hanyu Lai, Hao Yu, Hongning Wang, Jiadai Sun, Jiajie Zhang, Jiale Cheng, Jiayi Gui, Jie Tang, Jing Zhang, Juanzi Li, Lei Zhao, Lindong Wu, Lucen Zhong, Mingdao Liu, Minlie Huang, Peng Zhang, Qinkai Zheng, Rui Lu, Shuaiqi Duan, Shudan Zhang, Shulin Cao, Shuxun Yang, Weng Lam Tam, Wenyi Zhao, Xiao Liu, Xiao Xia, Xiaohan Zhang, Xiaotao Gu, Xin Lv, Xinghan Liu, Xinyi Liu, Xinyue Yang, Xixuan Song, Xunkai Zhang, Yifan An, Yifan Xu, Yilin Niu, Yuantao Yang, Yueyan Li, Yushi Bai, Yuxiao Dong, Zehan Qi, Zhaoyu Wang, Zhen Yang, Zhengxiao Du, Zhenyu Hou, and Zihan Wang. Chatglm: A family of large language models from glm-130b to glm-4 all tools, 2024.

[25] Aohan Zeng, Xin Lv, Zhenyu Hou, Zhengxiao Du, Qinkai Zheng, Bin Chen, Da Yin, Chendi Ge, Chengxing Xie, Cunxiang Wang, et al. Glm-5: from vibe coding to agentic engineering. , 2026.

[26] OpenAI. Gpt-5.2 system card, 2025.

[27] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Zidun Guo, Jiarui Zhang, Xinyu Wang, and Xiang Bai. Monkeyocr: Document parsing with a structure-recognition-relation triplet paradigm. , 2025.

[28] Yuan Liu, Zhongyin Zhao, Le Tian, Haicheng Wang, Xubing Ye, Yangxiu You, Zilin Yu, Chuhan Wu, Xiao Zhou, Yang Yu, et al. Points-reader: Distillation-free adaptation of vision-language models for document conversion. , 2025.

[29] Mistral AI Team. Mistral-ocr. <https://mistral.ai/news/mistral-ocr?utm_source=ai-bot.cn>, 2025.

[30] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. Mineru2. 5: A decoupled vision-language model for efficient high-resolution document parsing. , 2025.

[31] Jake Poznanski, Jon Borchardt, Jason Dunkelberger, Regan Huff, Daniel Lin, Aman Rangapur, Christopher Wilhelm, Kyle Lo, and Luca Soldaini. olmocr: Unlocking trillions of tokens in pdfs with vision language models. , 2025.

[32] ByteDance Seed Team. Seed1.5-vl technical report. , 2025.

[33] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. , 2024.

[34] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, 2023.

[35] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. , 2025.

[36] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr: Contexts optical compression. , 2025.

[37] Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. Internvl3: Exploring advanced training and test-time recipes for open-source multimodal models. , 2025.

[^1]: https://modelscope.cn/datasets/jockerK/TEDS_TEST

[^2]: Chinese, English, French, Spanish, Russian, German, Japanese, and Korean

[^3]: https://github.com/vllm-project/vllm

[^4]: https://github.com/sgl-project/sglang

[^5]: https://github.com/ollama/ollama

[^6]: https://github.com/hiyouga/LlamaFactory

[^7]: Tutorial: https://github.com/zai-org/GLM-OCR/blob/main/examples/finetune/README.md

[^8]: https://github.com/zai-org/GLM-OCR

[^9]: https://docs.bigmodel.cn/cn/guide/models/vlm/glm-ocr

[^10]: https://github.com/zai-org/GLM-OCR
