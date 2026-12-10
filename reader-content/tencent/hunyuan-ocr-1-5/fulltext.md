---
id: tencent:hunyuan-ocr-1-5
title: HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better
source_url: https://github.com/Tencent-Hunyuan/HunyuanOCR
source_sha256: 648ba57d99b740851cdb0bb2b29a0ec8bd8e1b3428a5a536388cf7595fc49f4a
ocr_sha256: 6bb7bc047d2c83f1fa49d7c4c077ee357fee6209bb4e21b904404d466742c094
---

# HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better

Gengluo Li $^{1,*}$ Xingyu Wan $^{2,*}$ Shangpin Peng $^{2,*}$ Weinong Wang $^{2,*}$ Hao Feng $^{2,*}$ Yongkun Du $^{2,*}$ Binghong Wu $^{2}$ Zheng Ruan $^{2}$ Zhiqiong Lu $^{2}$ Liang Wu $^{2}$ Pengyuan Lyu $^{2}$ Huawen Shen $^{2}$ Zibin Lin $^{2}$ Shijing Hu $^{2}$ Jieneng Yang $^{2}$ Hongbing Wen $^{2}$ Guanghua Yu $^{2}$ Hong Liu $^{2}$ Bochao Wang $^{2}$ Can Ma $^{1}$ Han Hu $^{2}$ Chengquan Zhang $^{2,\dagger,✉}$ Yu Zhou $^{3,✉}$

$^{1}$ Institute of Information Engineering, Chinese Academy of Sciences $^{2}$ Large Language Model Department, Tencent $^{3}$ Nankai University

ligengluo@iie.ac.cn zchengquan@gmail.com yzhou@nankai.edu.cn

https://huggingface.co/tencent/HunyuanOCR

https://github.com/Tencent-Hunyuan/HunyuanOCR

## Abstract

We present HunyuanOCR-1.5, a lightweight and end-to-end OCR-specialized vision-language model. HunyuanOCR targets a broad range of text-centric visual tasks, unifying document parsing, text spotting, information extraction, text-image translation, and multi-image document understanding within a single end-to-end VLM. Building upon the validated lightweight architecture of HunyuanOCR-1.0, HunyuanOCR-1.5 does not redesign the model backbone, but instead performs a systematic upgrade around two goals: making the model faster and better. For efficiency, we adapt DFlash inference acceleration to OCR decoding, significantly reducing the decoding latency of long structured outputs such as dense documents, tables, and formulas while preserving the output distribution. Powered by DFlash, HunyuanOCR-1.5 achieves a 6.37× speedup in Transformer inference and a 2.14× speedup under vLLM, delivering the fastest inference speed among all lightweight OCR VLMs. For capability, we propose Agentic Data Flow, an agent-driven data construction system that transforms model weaknesses into executable data requirements and autonomously performs material search, quality verification, and data pipeline development. Through this framework, we significantly enhance the model's long-tail capabilities across ancient-script OCR, fine-grained chart and table parsing, multi-image text-centric QA, low-resource multilingual parsing, and document hallucination evaluation. Crucially, HunyuanOCR-1.5 stands as the top-tier end-to-end OCR solution on OmniDocBench v1.6, paired with unrivaled inference efficiency and new performance milestones across the aforementioned long-tail domains. Combined with an upgraded pretraining and post-training recipe, HunyuanOCR-1.5 further extends the capability boundary of the model in high-resolution, long-context, and multi-task scenarios. We characterize these upgrades through a capability-oriented evaluation, and experiments show that HunyuanOCR-1.5 achieves both faster inference and broader OCR capability coverage while retaining the deployment advantages of a lightweight end-to-end model. We will release the model weights and training code to the community to promote the research, reproduction, and real-world application of OCR-specialized vision-language models.

## 1 Introduction

Visual text serves as the most ubiquitous and dense carrier of human knowledge. For decades, Optical Character Recognition (OCR) $[1, 2]$ has been the foundational technology for digitizing this information, traditionally functioning as a simple text transcription tool. However, as the demand for machine intelligence grows, this narrow definition is no longer sufficient. Modern applications require a comprehensive interface capable of supporting diverse text-centric visual tasks, ranging from document parsing $[3–5]$ and information extraction to visual question answering $[6]$, text-image translation $[7, 8]$, and multi-image document understanding $[9, 10]$.

To tackle these complex tasks, traditional cascaded pipelines relying on disjointed modules for detection, recognition, and downstream processing often struggle with error propagation and architectural redundancy. In contrast, the development of vision-language models (VLMs) $[11–27]$ has paved the way for an elegant, end-to-end alternative. Driven by this trend, the community is developing OCR-specialized VLMs. These models are expected to tackle OCR as a unified visual-text understanding problem, where fine-grained perception, layout modeling, structured generation, and semantic reasoning are jointly performed within a single architecture.

However, most existing OCR-specialized VLMs are still primarily designed around document parsing, with the objective often restricted to converting a single page into structured outputs such as Markdown, HTML, or LaTeX. While document parsing is indeed one of the core OCR capabilities, the demands of real-world OCR go far beyond it, including text spotting in open scenarios, structured field extraction, question answering grounded in textual images, multilingual text-image translation, and reasoning across multiple pages or images. Fundamentally, a true OCR-specialized model should not be reduced to a mere document parser, but should be a unified end-to-end model covering diverse OCR tasks.

HunyuanOCR-1.0 [28] has validated the feasibility of this philosophy: a lightweight, end-to-end OCR-specialized VLM that achieves leading performance across document parsing, text spotting, information extraction, visual question answering, and text-image translation. It demonstrated the effectiveness of unifying OCR capabilities within a compact architecture and highlighted the crucial role of high-quality OCR data and task-oriented training strategies in building practical OCR systems. Building on this foundation, HunyuanOCR-1.5 does not pursue a redesign of the model architecture, but instead addresses a more deployment-oriented question: on top of the validated HunyuanOCR framework, how can the model become faster and better?

Faster: DFlash-based inference acceleration. End-to-end OCR is often accompanied by long autoregressive decoding $[29]$. In scenarios such as dense documents, tables, formulas, and long structured outputs, the decoding overhead becomes a major bottleneck in practical deployment $[30]$. To this end, HunyuanOCR-1.5 introduces a speculative decoding $[31–35]$ framework based on DFlash $[36]$ for inference acceleration: a lightweight block-diffusion $[37–39]$ draft model drafts multiple candidate tokens in parallel, which are then verified by the target model in a single pass. While preserving the output distribution of the target model, this significantly improves decoding efficiency for long outputs, achieving a $6.37\times$ speedup with Transformers and a $2.14\times$ speedup with vLLM in our evaluation, making the model more practical in real-world deployment environments that demand both accuracy and speed. Beyond server-grade deployment with vLLM $[40]$, HunyuanOCR-1.5 also supports PC-side inference through llama.cpp $[41]$, enabling deployment on CPUs, consumer GPUs, and laptops.

Better: Agentic data flow and refined training recipes. Driven by comprehensive upgrades on both the data and training sides, HunyuanOCR-1.5 establishes itself as the SOTA end-to-end OCR solution on OmniDocBench v1.6. To achieve this capability boundary extension, we propose Agentic Data Flow on the data side, an agent-driven data-construction system that translates model weaknesses into executable data requirements $[42–44]$. Different from conventional pipelines that rely entirely on manually written scripts and manually collected materials, Agentic Data Flow allows agents to deeply participate in material search, tool-based verification, sample cleaning, and data pipeline development, and to iterate in a closed loop with algorithm engineers. In HunyuanOCR-1.5, this system is used for targeted data construction of long-tail capabilities such as low-resource OCR, ancient-script OCR $[4]$, and multi-image QA $[9, 10]$.

On the training side, we systematically upgrade the training recipe around capability boundary extension. In the pretraining stage, we revisit and re-plan Stage3 of HunyuanOCR-1.0, incorporating the new capability data produced by Agentic Data Flow, multi-image data, and historical OCR data, while increasing the maximum image resolution to 4K and extending the context window to 128K, so that the model can robustly adapt to high-resolution documents, long contexts, and multi-page or multi-image inputs. In the post-training stage, we refine the SFT data and introduce new high-quality training data and further explore RL across different OCR tasks to amplify the gains brought by reinforcement learning.

To systematically characterize the practical benefits of these upgrades, HunyuanOCR-1.5 is evaluated from a capability-oriented perspective rather than relying on a single benchmark. The evaluation covers both inherited and newly added capabilities, including end-to-end document parsing $[3]$, text spotting, multilingual OCR, ancient-script recognition $[4]$, text-image translation $[7, 8]$, multi-image QA $[9, 10]$, information extraction, and hallucination-related reliability. This evaluation perspective is aligned with the design goal of HunyuanOCR-1.5: extending HunyuanOCR into a faster and more comprehensive unified end-to-end OCR-specialized VLM. In addition, we plan to release all the model weights and training code of HunyuanOCR-1.5 to the community, providing infrastructure for reproducing, fine-tuning, and extending OCR-specialized VLMs, and further promoting research and applications in OCR perception, document understanding, and multi-task modeling.

The main contributions of this report are summarized as follows:

\- We present HunyuanOCR-1.5, an upgraded lightweight end-to-end OCR-specialized VLM that further extends diverse OCR task capabilities on top of HunyuanOCR-1.0, and we plan to release the model weights and training code to support community reproduction, fine-tuning, and capability extension.

\- We adapt DFlash to HunyuanOCR inference and support PC-side deployment through llama.cpp, significantly improving the decoding efficiency of long structured OCR outputs while enabling both server-grade and local OCR deployment.

\- We propose Agentic Data Flow and systematically upgrade the training recipe: an agent-driven data system produces long-tail capability data such as low-resource OCR, ancient-script OCR, and multi-image QA; in pretraining, we re-plan Stage3 and extend to 4K resolution and a context of 128K; and in post-training, we improve the capability ceiling through high-quality SFT data and task-specific RL exploration.

## 2 Related Work

General vision-language models. Recent general VLMs have demonstrated strong multimodal perception and reasoning abilities and have shown promising OCR-related capabilities in diverse visual scenarios. Representative models, such as GPT-4o $[11]$, Gemini $[12–16]$, Qwen-VL $[17–20]$, and InternVL $[21–27]$, can recognize text in natural images, documents, charts, and screenshots and further perform text-centric question answering or reasoning based on visual content. However, these models are primarily designed as general-purpose multimodal assistants rather than OCR-specialized systems. As a result, they often require large model sizes and high inference costs, and their performance may become unstable in OCR-intensive scenarios that require fine-grained text perception, dense document parsing, strict reading order preservation, or faithful structured output. In addition, general VLMs are not explicitly optimized for deployment-oriented OCR workloads, especially high-resolution long-document parsing and large-scale production serving.

OCR-specific vision-language models. To address the limitations of general VLMs in OCR-centric scenarios, recent works have explored OCR-specific vision-language models $[28, 45, 46]$. Most existing OCR expert VLMs are primarily designed for document parsing $[47–50]$, aiming to convert page-level document images into structured outputs such as Markdown, HTML, or LaTeX. In addition to large OCR expert models, recent lightweight designs have also shown promising results. For example, UniRec-0.1B $[51]$ optimizes a compact 0.1B-parameter model for text blocks and formula blocks, demonstrating competitive OCR performance under a highly lightweight setting. According to their modeling paradigm, OCR-specific VLMs can be roughly divided into modular and end-to-end approaches. Modular methods usually cascade a layout analysis model before OCR recognition: a page-level document is first decomposed into block-level regions, and each block is then parsed by an OCR VLM. Such designs can reduce the difficulty of local parsing through region-level cropping, but the overall pipeline still depends on the preceding layout analysis results and may suffer from errors in region detection, reading-order recovery, and cross-block relation modeling. In contrast, end-to-end OCR-specific models directly model page-level documents and parse the entire page image within a unified framework, with representative examples including dots.ocr $[52]$ and DeepSeek-OCR $[53]$. This paradigm avoids explicit layout splitting and the associated error propagation, allowing the model to jointly capture text, tables, formulas, charts, and reading order in the full-page context. Therefore, end-to-end modeling is more beneficial for improving the native OCR capability of VLMs. We argue that an OCR-specialized VLM should not be defined only as a document parsing model but should support a broader range of OCR-related tasks, including text spotting, information extraction, document question answering, text-image translation, and multi-image understanding. HunyuanOCR $[28]$ follows the lightweight end-to-end OCR-specific VLM paradigm, and HunyuanOCR-1.5 further extends this direction by keeping the validated architecture unchanged while improving capability boundaries through data construction, recipe upgrades, and inference acceleration.

Multi-token prediction. Autoregressive decoding $[29]$ is a key latency bottleneck for long-output OCR scenarios such as document parsing, table reconstruction, and formula transcription. Speculative decoding accelerates generation through a draft-then-verify paradigm $[54]$, where candidate tokens proposed by a lightweight draft model are verified by the target model while preserving the original output distribution. However, many speculative methods still rely on autoregressive drafting, so the draft cost grows with the number of proposed tokens. Recent parallel drafting methods, such as multi-head prediction $[35, 55]$ and diffusion-based generation, aim to predict multiple future tokens simultaneously. Among them, DFlash $[36]$ trains a block-diffusion draft model conditioned on target-model hidden states, enabling an entire candidate block to be proposed in one parallel forward pass and then verified by the target model. This makes DFlash well-suited for HunyuanOCR-1.5, where OCR-centric generation often produces long and structured outputs.

![](images/6cf10ff7e596eaca7ec3fa9844c2421312ffa26b72dac13673a16aafc3582c57.webp)  
Figure 1: Overview of the HunyuanOCR-1.5 architecture. A compact end-to-end model that unifies diverse OCR-centric capabilities, including document parsing, text spotting, information extraction, OCR-aware QA, ancient-script recognition, chart parsing, image translation, and video subtitle extraction.

## 3 Model Design

### 3.1 Model Architecture

HunyuanOCR-1.5 follows the compact, fully end-to-end architecture of HunyuanOCR-1.0 $[28]$, comprising a native-resolution visual encoder, an adaptive MLP connector, and a lightweight language model (Fig. 1). The pivotal upgrade in the model backbone lies in the visual encoder: built upon Hunyuan-ViT $[56, 57]$, we extend the maximum input image resolution from 2K to 4K. This crucial scaling allows the model to preserve native aspect ratios and spatial layouts while capturing finer structural details, which is instrumental for processing highly dense documents, oversized tables, and complex charts.

The remaining components maintain their validated lightweight configurations to ensure deployment efficiency. The adaptive MLP connector compresses high-resolution visual features into compact tokens while preserving layout sensitivity. Concurrently, the language component, a lightweight Hunyuan-0.5B model with XD-RoPE $[58]$, processes these tokens to autoregressively generate structured OCR outputs. Through this streamlined formulation, HunyuanOCR-1.5 directly maps multi-modal inputs into diverse OCR-centric outputs (e.g., Markdown documents, HTML tables, LaTeX formulas, and chart descriptions) without relying on any task-specific post-processing modules.

### 3.2 Multi-token Prediction

Autoregressive decoding $[29]$ is a major efficiency bottleneck for end-to-end OCR-centric VLMs, especially in document parsing scenarios $[47–50]$ that require long structured outputs, such as dense tables, multi-column documents, and long formulas. Although speculative decoding $[31–35]$ reduces latency by drafting multiple candidate tokens and verifying them with the target model, many existing methods still generate draft tokens autoregressively, making the draft cost grow with the number of candidates. To address this limitation, HunyuanOCR-1.5 adopts DFlash $[36]$, which uses a lightweight block-diffusion draft model to predict a block of candidate tokens in one parallel forward pass. Given a block size B, the draft model proposes $\hat{y}_{1:B}$ at once, and the target model verifies the block in parallel and accepts the longest valid prefix, preserving the output distribution of the target model.

During training, the HunyuanOCR-1.5 target model is frozen, and only the DFlash draft model is optimized. For each training sequence, we first run the target model once and cache its hidden states as conditional representations. We then randomly sample K anchor positions, each corresponding to an independent block-drafting task. These K blocks are concatenated and trained in a single forward pass with a FlexAttention $[59]$ block-diagonal mask, where each block can attend to the target hidden states before its anchor and to the mask tokens within the same block, while different blocks remain isolated, as shown in Fig. 2. We use ground-truth continuation tokens as labels and optimize a position-weighted next-token cross-entropy loss:

![](images/8e4588ced27239eea5059b67acdac6da2c14680922055b26a396bfbddc44d692.webp)  
Figure 2: Overview of DFlash training with a joint FlexAttention mask. One target forward is performed, K anchors are sampled at random positions, and all K blocks attend in a single pass. Rows denote Query tokens, and columns denote Key/Value tokens.

$$
w _ {k} ^ {(j)} = \mathbf {1} [ k > 0 ] \cdot \mathbf {1} [ \mathrm{valid} ] \cdot \exp (- \max (k - 1, 0) / \gamma),\tag{1}
$$

$$
\mathcal {L} _ {\mathrm{DFlash}} = \frac {1}{Z} \sum_ {j = 1} ^ {K} \sum_ {k = 1} ^ {B - 1} w _ {k} ^ {(j)} \left[ - \log p _ {\theta} \Big (y _ {k} ^ {(j)} \mid \mathbf {h} _ {<   a _ {j}}, \mathbf {m} _ {1: B} ^ {(j)} \Big) \right], \quad Z = \sum_ {j = 1} ^ {K} \sum_ {k = 1} ^ {B - 1} w _ {k} ^ {(j)},\tag{2}
$$

where $a_{j}$ is the j-th anchor position, $h_{<a_{j}}$ denotes the target hidden states before the anchor, $\mathbf{m}_{1:B}^{(j)}$ denotes the mask-token queries of the draft block, and $y_{k}^{(j)}$ is the ground-truth continuation token. The weight excludes the anchor token and invalid positions, while the exponential decay reduces the loss weight for farther positions that are harder to predict. In our implementation, the DFlash draft model has approximately 90.7M parameters, uses block size B = 16, samples K = 16 anchors per sequence, sets $\gamma = 7.0$, and is implemented as a 5-layer Transformer initialized from the last 5 decoder layers of the target model.

Discussion. DFlash $[36]$ accelerates inference by trading otherwise underutilized computation for fewer autoregressive decoding steps. In single-request or low-concurrency scenarios, target-model AR decoding is often memory-bandwidth-bound, leaving a considerable amount of compute idle. DFlash leverages this idle compute to produce a block of draft tokens through a lightweight parallel forward pass, so that each target-model verification step can advance multiple tokens, thereby increasing the effective number of accepted tokens per target forward pass. This property is particularly beneficial for OCR outputs with strong local regularity, such as HTML tables, formulas, and structured Markdown parsing results, where future tokens are more predictable, and the accepted prefix length tends to be longer. As shown in §7.1, the acceleration ratio increases with output length and becomes significant for long, highly structured OCR generation tasks.

## 4 Agentic Data Flow

The capability boundary extension of HunyuanOCR-1.5 is not achieved by simply scaling up data volume, but is instead driven by a data construction system explicitly oriented toward addressing model weaknesses. We refer to this system as Agentic Data Flow. It takes concrete capability gaps, such as insufficient coverage of low-resource languages, weak perception of ancient scripts, lack of multi-image document understanding, and insufficient hard cases in complex scenarios, and systematically converts them into executable data requirements that further drive the subsequent data production loop.

![](images/1f80aa095bc62d45fafda909f12aab2a416d8c9cd8002ab4b6640a4f64fb2541.webp)  
Figure 3: Overview of Agentic Data Flow. An agent-driven data construction system, instantiated in three capability-expansion tasks: low-resource OCR, ancient-script OCR, and multi-image QA.

### 4.1 Agentic Data Flow Pipeline

We equip the agent with tool-calling structures and usage instructions, enabling access to web search, OCR services, vision-language model services, file processing scripts, image cleaning tools, and data generation tools. Algorithm engineers provide target capability requirements in natural language, such as constructing synthetic data for low-resource OCR, generating ancient-script parsing samples, mining failure cases of HunyuanOCR-1.0, or constructing multi-image QA data. The agent autonomously decomposes the task, determines the required materials, tool calls, scripts, and quality criteria, and interacts with algorithm engineers during data production. By inspecting intermediate samples, identifying quality issues, and adding constraints, algorithm engineers iteratively refine the data pipeline, eventually forming a reusable workflow for the target weakness. Within this loop, as illustrated in Fig. 3, the agent mainly undertakes three key operations.

Material search and organization. The agent autonomously invokes web search and other tools to collect materials required for data construction. For low-resource OCR, it searches for multilingual text corpora, TTF font files, and rendering backgrounds. For ancient-script OCR, it searches for fonts related to the seven historical forms of Chinese characters, as well as backgrounds with ancient-book or historical-document styles. For multi-image QA, it mainly searches and organizes multi-page PDF documents and uses PDF tools to extract page-level text and structural information as the basic context for subsequent QA generation. Compared with manual collection, the agent can organize scattered resources into structured material directories and maintain mappings among corpora, fonts, backgrounds, PDF documents, and other resources.

Tool-assisted material cleaning and quality verification. Beyond material collection, the agent further invokes tools to clean and refine the collected resources. For image backgrounds, it can call HunyuanOCR-1.0 $[28]$ and Qwen3.5 $[60]$ services for automatic inspection, filtering out candidate images that contain interfering text, overly complex foreground objects, or unstable visual quality, thereby maintaining high-quality text-free backgrounds suitable for synthesis. For fonts, the agent tests the rendering compatibility of candidate TTF files for the corresponding languages or scripts and maintains the supported rendering vocabulary of each font. For hard-case mining, the agent can run HunyuanOCR-1.0 inference on candidate images in batch and automatically maintain hard-sample sets according to parsing results such as missed recognition, structural disorder, table parsing failure, and incorrect multi-column reading order.

Weakness-oriented data pipeline development and iteration. After the materials are prepared, the agent autonomously develops data production pipelines for specific weakness topics. It creates data projects, writes rendering or QA generation scripts, organizes material paths, defines task formats, and progressively supports different layout renderings, background combinations, degradation augmentations, and output schemas. During development, the agent continuously interacts with algorithm engineers: it first generates initial demos and then performs multiple rounds of revision based on feedback regarding layout quality, visual realism, task difficulty, label format, and data diversity. As iteration proceeds, the pipeline gradually evolves from a single-template prototype into a data production system supporting multiple layouts, augmentations, and task formats.

### 4.2 Instantiation on Capability-Expansion Tasks

Through the above mechanism, Agentic Data Flow connects model weakness identification, material construction, data cleaning, pipeline development, and training data injection into a closed loop. In HunyuanOCR-1.5, we instantiate this system in three representative capability-expansion tasks: low-resource OCR, ancient-script OCR, and multi-image QA.

Low-resource OCR data construction. For low-resource OCR, the agent automatically collects multilingual text corpora and corresponding TTF font files from the web. Since different fonts vary significantly in character coverage, the agent tests the rendering compatibility of candidate fonts for each language and maintains a mapping among languages, fonts, and supported rendering vocabularies. Based on the design philosophy of SynthText $[61]$ and SynthDoG $[62]$, the agent develops a multilingual synthetic data production pipeline that renders texts from different languages onto diverse backgrounds with controllable layouts and visual styles. Through this process, we maintain parsing data covering 331 languages, providing pretraining supervision to improve the multilingual perception capability of HunyuanOCR-1.5.

Ancient-script OCR data construction. For ancient-script OCR, we focus on the seven historical forms of Chinese characters. For each historical script, the agent autonomously searches for multiple TTF font files with different rendering styles, and maintains diverse text-free background materials through both autonomous collection and tool-assisted verification. For example, when collecting background images, the agent can invoke HunyuanOCR-1.0 and Qwen3.5 services for multi-model validation, filtering out candidate images that contain interfering text or unstable visual quality. The agent then develops an ancient-script parsing data synthesis pipeline according to the writing directions, layout patterns, and visual styles of historical documents, supporting different backgrounds, fonts, layouts, and degradation augmentations. The generated data are mainly used in the pretraining stage to supplement rare historical character forms and improve the model's fundamental perception of ancient documents.

Multi-image QA data construction. For multi-image document understanding, we extend Agentic Data Flow to a QA data production process based on multi-page PDFs. The agent first collects and organizes multi-page PDF documents, and invokes PDF tools to extract page-level text and basic structural information. The extracted text is then organized into cross-page contexts according to page order and provided to a strong text model to generate multi-image QA samples, including cross-page information retrieval, multi-page content comparison, evidence aggregation, and document-level reasoning questions. To ensure that the generated data truly require multi-page understanding, we further filter out questions that can be answered from a single page, samples whose answers are inconsistent with the extracted PDF context, and questions without explicit textual evidence. This pipeline extends the capability boundary of HunyuanOCR-1.5 from single-image OCR and single-page document parsing to multi-page and multi-image document understanding.

Overall, Agentic Data Flow serves as a capability-expansion data system for HunyuanOCR-1.5. It is not limited to a specific data type, but provides a reusable data construction paradigm: defining data requirements around model weaknesses, automatically completing material search, tool-based verification, sample cleaning, pipeline development, and human-agent iteration through agents, and injecting the resulting data into subsequent training stages. This system supports the improvement of HunyuanOCR-1.5 in long-tail directions such as low-resource languages, ancient scripts, multi-image understanding, and hard-case robustness.

## 5 Training Recipe

The training recipe of HunyuanOCR-1.5 follows the staged training paradigm of HunyuanOCR $[28]$, while shifting the objective from building general OCR capabilities to extending capability boundaries and improving task ceilings. Overall, we structure the training pipeline of HunyuanOCR-1.5 into three main phases: pretraining ( $§5.1$ ), supervised fine-tuning (SFT, $§5.2$ ), and reinforcement learning (RL, $§5.3$ ).

The pretraining stage mainly injects newly constructed capability-expansion data into the model and improves its adaptation to complex inputs through resolution and context-window extension. The subsequent SFT and RL stages collaboratively focus on capability ceiling improvement, pushing the upper bound of each OCR task while enhancing output stability and mitigating hallucinations in document scenarios. Specifically, SFT establishes a clean and highly structured foundation by refining the training data and unifying the prompt interface. Building upon this high-quality basis, RL further pushes the capability ceilings using verifiable rewards and judge-based supervision, forming a complementary optimization pipeline.

### 5.1 Pretraining: Revisiting Stage3 for Capability Boundary Extension

In the pretraining stage, we do not redesign the full pretraining procedure of HunyuanOCR-1.0. Instead, we reuse its first two stages and only re-plan the third stage (Stage3). Two upgrades are applied to Stage3: (a) we inject new capability-expansion data to broaden what the model can recognize, and (b) we enlarge the input specification so that the model can handle high-resolution and long-context inputs.

Data upgrade. Stage3 now mixes three sources: the new capability data produced by Agentic Data Flow ( $§4$ ), multi-image understanding data, and historical OCR data from HunyuanOCR-1.0. The new data target the model's weak spots, covering low-resource OCR, ancient-script OCR, multi-image document understanding, hard cases, and long-tail layouts, and thus drive capability expansion. The historical OCR data are kept to preserve existing strengths in general OCR, document parsing, and structured output. Training on both jointly lets the re-planned Stage3 expand new capabilities without regressing on old ones.

Input specification. We also raise the maximum image resolution to 4K and extend the context window to 128K. This lets the model take in far more demanding inputs, such as dense documents, multi-page and multi-image contexts, and long structured outputs. As a result, HunyuanOCR-1.5 pushes its capability boundary toward high-resolution, long-context, and multi-image scenarios while keeping the architecture unchanged.

### 5.2 SFT: Building a High-Quality Foundation for the RL Stage

As the first step toward capability ceiling improvement, the SFT stage prepares a clean, well-organized, and interface-consistent training set for the subsequent RL stage. This preparation consists of three parts: refining the data quality, splitting the data between SFT and RL, and unifying the prompt design across tasks.

Data refinement. We start from the post-training data of HunyuanOCR-1.0 and clean it thoroughly, removing annotation errors, format inconsistencies, image-text mismatches, ambiguous task objectives, and low-quality duplicated samples. We then enrich the data pool with the new capability data produced by Agentic Data Flow, user-provided hard cases, and high-quality data for the newly introduced capabilities, with careful manual annotation and verification for key samples. Through this process, the SFT data are upgraded from the general task coverage of HunyuanOCR-1.0 to a high-quality training set oriented toward capability ceiling improvement and robustness in complex scenarios.

Data splitting for SFT and RL. We divide the curated data into two disjoint portions. One portion is used for supervised fine-tuning in the current stage, while the other, consisting mainly of high-difficulty samples, is reserved for the subsequent RL stage. This split lets SFT establish broad task competence while keeping the most challenging samples for RL to push the capability ceiling.

Unified prompt design. Finally, we unify the prompt design across tasks, routing each task capability to its own specialized prompt. This reduces instruction ambiguity, gives each task a clear and consistent interface, and thereby provides well-defined task boundaries for the subsequent RL stage.

### 5.3 Reinforcement Learning

Reinforcement learning (RL) has emerged as a powerful paradigm for large language models (LLMs) and multimodal large language models (MLLMs), with success in mathematical reasoning $[63]$ and image segmentation $[64]$. This is largely attributed to RL's ability to align model outputs with verifiable metrics $[65]$ or human preferences $[66, 67]$. HunyuanOCR $[28]$ has already validated this potential in the OCR domain: through high-quality RL data and an ability-adaptive reward design, it achieves stable and effective training, showing that RL can substantially improve lightweight OCR models across diverse tasks.

HunyuanOCR-1.5 pushes this direction further. As shown in Fig. 4, we build a reward system tailored to the capabilities an OCR model must acquire, providing fine-grained, discriminative signals. Concretely, it consists of three complementary components: (i) a capability-routed, structure-aware rule reward that targets the factual fidelity of document parsing; (ii) a consistency-based judging reward for general question answering that flexibly scores arbitrary QA tasks and can be easily extended; and (iii) a degeneration-suppression reward that detects overlong and repetitive outputs to keep generation stable. Together, these components drive HunyuanOCR-1.5 toward a more faithful, stronger, and more comprehensive general OCR model.

#### 5.3.1 Training Strategy

Data curation. Following HunyuanOCR [28], we curate the RL data with an emphasis on quality, diversity, and difficulty balance. Starting from the SFT policy, we perform n = 16 on-policy rollouts for each candidate query and estimate its difficulty based on the rollout outcomes. Queries that are already solved consistently by the policy are discarded, retaining only informative examples with non-trivial reward variance for RL training.

![](images/bb03752dce5e7778cee7db1d8547a173cb9df0116983e071947c0280becba19a.webp)  
Figure 4: Overview of the RL framework. The RL framework that optimizes the general OCR model toward more faithful, stronger, and more comprehensive behavior through three complementary reward components.

Optimization. We adopt IcePop [68], a GRPO-style policy optimization variant, as our main reinforcement learning framework to mitigate the training–inference mismatch. Let $\pi_{infer}$ and $\pi_{train}$ denote the same policy as executed by the inference and training engines. In each iteration, for a query q, IcePop samples a group of G responses $\{o_{1}, o_{2}, \ldots, o_{G}\}$ from the old inference policy $\pi_{\mathrm{infer}}(\cdot \mid q; \theta_{\mathrm{old}})$, while the update is computed with $\pi_{\mathrm{train}}(\cdot; \theta)$. To suppress unstable updates from train–inference discrepancies, we compute a token-level calibration ratio between the two policies and only retain tokens whose ratio lies in a prescribed interval. Since our implementation adopts a token-mean loss [69], we normalize over all valid tokens that pass the IcePop mask, instead of first averaging each response by its length $|o_{i}|$:

$$
\mathcal {J} _ {\mathrm{IcePop}} ^ {\mathrm{tok}} (\theta) = \mathbb {E} _ {q, \{o _ {i} \} _ {i = 1} ^ {G}} \left[ \frac {1}{Z} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| o _ {i} |} a _ {i, t} s _ {i, t} \left(\mathcal {L} _ {i, t} ^ {\mathrm{PG}} (\theta) - \gamma \mathbb {D} _ {\mathrm{KL}, i, t}\right) \right],\tag{3}
$$

$$
\mathcal {L} _ {i, t} ^ {\mathrm{PG}} (\theta) = c _ {i, t} \min (r _ {i, t} (\theta) A _ {i}, \operatorname{clip} (r _ {i, t} (\theta), 1 - \epsilon , 1 + \epsilon) A _ {i}),\tag{4}
$$

$$
Z = \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| o _ {i} |} a _ {i, t} s _ {i, t},\tag{5}
$$

$$
r _ {i, t} (\theta) = \frac {\pi_ {\mathrm{train}} (o _ {i , t} \mid q , o _ {i , <   t} ; \theta)}{\pi_ {\mathrm{train}} (o _ {i , t} \mid q , o _ {i , <   t} ; \theta_ {\mathrm{old}})},\tag{6}
$$

$$
c _ {i, t} = \frac {\pi_ {\mathrm{train}} (o _ {i , t} \mid q , o _ {i , <   t} ; \theta_ {\mathrm{old}})}{\pi_ {\mathrm{infer}} (o _ {i , t} \mid q , o _ {i , <   t} ; \theta_ {\mathrm{old}})}, \quad s _ {i, t} = \mathbf {1} [ \alpha_ {\mathrm{m}} \leq c _ {i, t} \leq \beta_ {\mathrm{m}} ].\tag{7}
$$

Here $a_{i,t} \in \{0,1\}$ is the valid-token mask, $A_{i}$ is the group-relative advantage of response $o_{i}$, and $D_{KL,i,t}$ is the token-level KL term. The bounds $\alpha_{m}$ and $\beta_{m}$ control the acceptable train–inference ratio region; tokens outside it have $s_{i,t} = 0$ and do not contribute to the update. The hyperparameters $\epsilon$ and $\gamma$ control PPO-style clipping and KL strength. If no token in a mini-batch satisfies the IcePop mask, the update is skipped.

#### 5.3.2 Factuality-Oriented Reward for Document Parsing

The first and most fundamental component targets factual fidelity, since a reliable OCR model must faithfully transcribe what is visually present rather than hallucinate plausible content. For text spotting, we follow the rule-based reward of HunyuanOCR $[28]$. Document parsing, however, requires a dedicated design: it converts a document image into a structured representation that may contain plain text, tables, and charts. Tables and charts are structured elements whose correctness is not well captured by the edit-distance criterion used for plain text, so a single text-level metric yields coarse and sometimes misleading signals.

To provide a fine-grained, structure-aware reward, we parse the output and reference into a plain-text part and a set of special elements, each a table or a chart. The parsing reward is then computed as:

$$
R _ {\text { parse }} = \lambda_ {1} R _ {\text { text }} + \lambda_ {2} \frac {1}{M} \sum_ {j = 1} ^ {M} R _ {\text { elem }} (e _ {j}),\tag{8}
$$

where $R_{text}$ is the text reward based on normalized edit distance, $\{e_{1},\ldots,e_{M}\}$ are the M special elements parsed from the reference, $R_{\mathrm{elem}}(e_{j})$ is the element-specific score defined below, and $\lambda_{1},\lambda_{2}$ balance the two terms. Averaging over the M special elements keeps the reward well scaled.

Table. Table content is usually expressed in HTML with structure-specific tags for rows, columns, and cell merging, so it requires a dedicated reward rather than plain text matching. TEDS and TEDS-S $[70]$ are the standard metrics for table parsing and are natural reward candidates, but both have limitations in an RL setting. As a structural reward, TEDS-S is computed in a rather black-box manner, making it hard for the model to identify which structural part of the output is wrong and to optimize accordingly. As a content reward, TEDS relies on character-level edit distance, which produces inaccurate scores in cases that are visually equivalent but expressed differently, such as mathematical formulas. We therefore improve both terms: we replace the TEDS-S score with a 1D-probe structural reward $R_{struct}$, and enhance the TEDS-based content reward with an anchor-guided destylization mechanism to obtain $R_{content}$ $[71]$. The score of a table element is

$$
R _ {\mathrm{elem}} (e) = 0. 5 R _ {\text {content}} + 0. 5 R _ {\text {struct}}.\tag{9}
$$

Chart. Chart content is typically represented in a Markdown-style table, where the row and column orderings usually do not affect correctness, and even transposing rows and columns expresses the same chart. A reward that is sensitive to such orderings would penalize correct predictions, so charts also require a dedicated design. We first convert both the prediction and the reference into a tabular CSV form and then apply SCRM (Structuring Chart-oriented Representation Metric) $[72]$ to compute the mean Average Precision (AP) between them, which serves as the score $R_{\mathrm{elem}}(e)$ of the chart element $[5]$. This makes the reward invariant to order permutations while remaining sensitive to the underlying chart semantics.

#### 5.3.3 Consistency-Based Judging Reward for General QA

Beyond factual parsing, we extend the model toward broader capabilities through a consistency-based judging reward for general question answering. Instead of designing a bespoke metric for every task, this component uses an LLM-as-a-judge to verify the consistency between the model response and a high-quality reference. Its key advantage is flexibility and extensibility: it can score arbitrary QA tasks, and can incorporate additional annotation fields to support more fine-grained evaluation of specific downstream tasks.

Visual question answering. For general VQA, the reward is binary: the judge assigns 1 if the model's answer is semantically consistent with the reference and 0 otherwise, focusing on factual correctness while tolerating minor stylistic variations. This provides a clear and robust supervision signal for answer correctness.

Translation. Translation is a representative case where additional annotation fields enable more precise judging. We provide the judge with auxiliary metadata such as the source-language text and the target-language label, and let it assign a soft score in the range $[0,5]$ based on consistency with the reference translation. The score is normalized to $[0,1]$ via a debiased mapping that expands the resolution of mid-range scores, making the reward more sensitive to subtle quality differences and better able to capture improvements.

#### 5.3.4 Degeneration Suppression Reward for Stable Generation

The third component keeps generation stable by explicitly suppressing degenerate outputs. In OCR settings, degeneration typically appears as overlong outputs, repeated fragments, or cyclic generation patterns when the model encounters uncertain or out-of-distribution inputs, which severely undermines reliability in real-world deployment. To address this, we introduce two complementary penalties during training.

Overlong output penalty. For each task, we set an appropriate upper bound on the output length according to its expected format and maximal valid response length. Since excessive length is a common indicator of repeated or drifting generation, we directly assign a reward of zero to rollouts that exceed the predefined token limit, discouraging uncontrolled decoding and encouraging concise, task-aligned outputs.

Repeated fragment detection and penalty. For rollouts within the length limit, we further detect repetitive patterns, which are a common failure mode of long OCR outputs, where a short unit of at most max\_unit tokens repeats at least min\_repeats times consecutively at the end of the sequence. Such rollouts also receive a zero reward. This penalty suppresses repetitive generation and improves the stability of model outputs.

Overall, the three reward components form a coherent and layered design: the factuality-oriented reward secures faithful parsing of structured documents, the consistency-based judging reward extends the model toward general and open-ended capabilities, and the degeneration-suppression reward stabilizes generation throughout. Together, they provide fine-grained, discriminative, and extensible optimization signals that drive HunyuanOCR-1.5 toward a more faithful, stronger, and more comprehensive general OCR model.

## 6 Evaluation Tree

Rather than relying on a single or isolated benchmark, HunyuanOCR-1.5 is evaluated through a capability-oriented OCR evaluation tree. This evaluation design mainly answers two questions: (a) whether the core OCR capabilities established in HunyuanOCR-1.0 [28], such as document parsing, general OCR-aware QA, text spotting, and information extraction, are further strengthened; and (b) whether newly introduced capabilities, including low-resource languages, ancient scripts, multi-image understanding, and faithful seen-text parsing, are effectively incorporated into the model boundary.

Along an orthogonal dimension, all evaluation sources are categorized by their origin into open-source and in-house benchmarks. Only Spotting, IE, and Video Subtitle Extraction rely on in-house and real-world production benchmarks, while all remaining dimensions are evaluated on open-source benchmarks.

### 6.1 OCR Capability Evaluation Tree

The evaluation tree is organized into three groups by evaluation purpose. The first group verifies that the fundamental OCR capabilities inherited from HunyuanOCR-1.0 are preserved and further strengthened. The second group examines whether the newly extended boundary capabilities, such as long-tail languages, ancient scripts, multi-image understanding, and structured element parsing, are effectively incorporated into the model. The third group targets output reliability, focusing on the model's seen-text preservation ability and its hallucination risk in long OCR sequences. The following subsection details the specific dimensions within each group and their corresponding benchmarks.

### 6.2 Evaluation Dimensions and Benchmark Mapping

We first organize the evaluation dimensions into several capability groups and then provide the benchmark mapping for each group. This organization highlights what types of OCR capabilities are evaluated before specifying how each capability is measured.

\- Basic OCR and document understanding. This group evaluates the fundamental capabilities of OCR model. End-to-end document parsing is evaluated by OmniDocBench [3], following the latest official evaluation protocol, which measures structured parsing of mainstream printed and scanned documents, including body text, tables, formulas, and reading order. General OCR capability is evaluated by OCRBench [6], focusing on OCR-aware QA across scene text recognition, document question answering, information extraction, formula recognition, and chart understanding. Text spotting is evaluated by an in-house Spotting Benchmark, which measures text localization and recognition across document images, scene text, artistic text, handwriting, advertisements, cards and receipts, screenshots, street views, and video frames.

\- Long-tail capability expansion. This group evaluates whether HunyuanOCR-1.5 effectively extends its capability boundary to long-tail languages and scripts. Low-resource multilingual parsing is evaluated by MORE [73], which covers parsing across 149 languages and focuses on low-resource languages and rare writing systems. Ancient script recognition is evaluated by Chronicles-OCR [4], which measures recognition ability on the seven historical forms of Chinese characters, historical documents, and ancient-script images.

\- Structured visual element parsing. This group evaluates structured visual element parsing beyond plain text recognition. Table parsing is evaluated by TableVerse-5K [71], which measures table structure and content reconstruction. Chart parsing is evaluated by ChartArena [5], which evaluates chart text, structure, and semantic parsing.

Table 1: Grouped benchmark mapping for the OCR capability evaluation tree.

<table><tr><td>Capability Group</td><td>Evaluation Dimension</td><td>Benchmark</td><td>Source</td></tr><tr><td>Basic OCR and doc understanding</td><td>End-to-end document parsingGeneral OCR-aware QAText spotting</td><td>OmniDocBench [3]OCRBench [6]Spotting Benchmark</td><td>Open-sourceOpen-sourceIn-house</td></tr><tr><td>Long-tail ability expansion</td><td>Multilingual parsingAncient-script recognition</td><td>MORE [73]Chronicles-OCR [4]</td><td>Open-sourceOpen-source</td></tr><tr><td>Structured visual element parsing</td><td>Table parsingChart parsing</td><td>TableVerse-5K [71]ChartArena [5]</td><td>Open-sourceOpen-source</td></tr><tr><td>Cross-page and cross-lingual understanding</td><td>Multi-image QAText image translationText image translation</td><td>DUDE [9]DoTA [7]MMTIT [8]</td><td>Open-sourceOpen-sourceOpen-source</td></tr><tr><td>Practical applications and reliability</td><td>Information extractionVideo subtitle extractionDocument hallucination</td><td>IE BenchmarkVSE BenchmarkCHAOS-Bench</td><td>In-houseIn-houseOpen-source</td></tr></table>

\- Cross-page and cross-lingual understanding. This group evaluates capabilities that go beyond single-page OCR. Multi-image QA is evaluated by DUDE [9], which measures multi-page document understanding, cross-page information retrieval, multi-image content comparison, and evidence aggregation. Text image translation is evaluated by DoTA [7] and MMTIT [8]. DoTA focuses on English document image translation into Chinese, while MMTIT evaluates multilingual text image translation from 14 non-Chinese and non-English languages into Chinese or English across multiple scenarios.

\- Application-oriented and reliability evaluation. This group evaluates practical OCR applications and output faithfulness. Information extraction is evaluated by an in-house IE Benchmark [28], which targets structured field extraction from cards, receipts, and forms, requiring the model to transcribe target fields and return them as structured key-value outputs rather than free-form text. Video subtitle extraction is evaluated by an in-house Video Subtitle Extraction Benchmark [28], which measures subtitle recognition from video frames together with the temporal consistency of recognized text and the robustness to dynamic backgrounds and compression noise. Document hallucination is evaluated by CHAOS-Bench, short for Comprehensive Hallucination Assessment for OCR Sequences. CHAOS-Bench evaluates faithfulness with a controlled WYSIWYG protocol. For each document page, we modify one character in 2 to 3 selected words in the rendered image, turning them into meaningless perturbed words. Degenerate edits and modified strings that remain dictionary-valid words are removed. Given the set of perturbed words $\mathcal{P}_i$ on page $i$ and the model output $O_i$, a hit $\mathbf{1}_{\mathrm{hit}}(w,O_i)$ is counted when word $w\in \mathcal{P}_i$ appears in $O_{i}$ as a case-insensitive whole-word match. The page-level recall is computed as:

$$
R _ {i} = \frac {1}{| \mathcal {P} _ {i} |} \sum_ {w \in \mathcal {P} _ {i}} \mathbf {1} _ {\mathrm{hit}} (w, O _ {i}).\tag{10}
$$

The final score is the page-averaged recall over all N pages:

$$
\mathrm{Recall} _ {\mathrm{page}} = \frac {1}{N} \sum_ {i = 1} ^ {N} R _ {i}.\tag{11}
$$

This metric directly measures whether the model preserves visually observed words when visual evidence conflicts with language priors.

Based on this evaluation tree, the experimental results in the next section are reported from two complementary perspectives. We first highlight the boundary capability evaluations that are newly introduced or strengthened in HunyuanOCR-1.5, including Chronicles-OCR, ChartArena, TableVerse-5K, DUDE, MORE, and CHAOS-Bench. We then analyze the changes to the existing evaluation dimensions inherited from HunyuanOCR-1.0, including OmniDocBench, Spotting, text-image translation, IE, Video Subtitle Extraction, and OCRBench. This organization keeps the capability taxonomy in the evaluation tree while focusing the results discussion on what is newly monitored and what is preserved or improved from the previous version.

Table 2: Overall inference speed comparison. Comparison between AR and DFlash decoding on OmniDocBench under batch size 1. The vLLM results are aligned with the latest 930-sample SOTA comparison.

<table><tr><td rowspan="2">Framework</td><td colspan="3">AR Decoding</td><td colspan="3">DFlash Decoding</td><td rowspan="2">Speedup</td><td rowspan="2">Effective Acc. Length</td></tr><tr><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td></tr><tr><td>Transformers</td><td>34.850</td><td>40.9</td><td>0.029</td><td>5.474</td><td>245.7</td><td>0.183</td><td>6.37×</td><td>8.89</td></tr><tr><td>vLLM</td><td>3.032</td><td>466.9</td><td>0.330</td><td>1.408</td><td>1002.3</td><td>0.706</td><td>2.14×</td><td>8.36</td></tr></table>

Table 3: End-to-end speed comparison with representative OCR systems. Evaluated on the OmniDocBench test set. GLM-OCR and PaddleOCR-VL-1.6 are two-stage multi-model pipeline methods, while others are single-model end-to-end VLMs. Speedup is measured against the HunyuanOCR-1.5 AR setting.

<table><tr><td>Model</td><td>Paradigm</td><td>Inference Method</td><td>Avg. Latency / Page (s) ↓</td><td>Page/s ↑</td><td>Speedup</td></tr><tr><td>dots.ocr [52]</td><td>End-to-end</td><td>Auto-regressive</td><td>7.154</td><td>0.136</td><td>0.41×</td></tr><tr><td>DeepSeek-OCR 2 [78]</td><td>End-to-end</td><td>Auto-regressive</td><td>5.460</td><td>0.179</td><td>0.54×</td></tr><tr><td>Unlimited-OCR [77]</td><td>End-to-end</td><td>Auto-regressive</td><td>3.659</td><td>0.255</td><td>0.77×</td></tr><tr><td>HunyuanOCR-1.5</td><td>End-to-end</td><td>Auto-regressive</td><td>3.032</td><td>0.330</td><td>1.00×</td></tr><tr><td>PaddleOCR-VL-1.6 [76]</td><td>Two-stage</td><td>Cascade</td><td>1.744</td><td>0.562</td><td>1.71×</td></tr><tr><td>GLM-OCR [75]</td><td>Two-stage</td><td>Cascade</td><td>1.649</td><td>0.604</td><td>1.83×</td></tr><tr><td>HunyuanOCR-1.5</td><td>End-to-end</td><td>DFlash</td><td>1.408</td><td>0.706</td><td>2.14×</td></tr></table>

## 7 Experimental Results

### 7.1 Inference Speed with DFlash

We evaluate the inference speed of HunyuanOCR-1.5 with standard autoregressive (AR) decoding and DFlash-accelerated decoding on OmniDocBench [3]. Unless otherwise specified, we report per-sample metrics:

$$
\mathrm{Latency} = \frac {1}{N} \sum_ {i = 1} ^ {N} t _ {i}, \quad \mathrm{Token/s} = \frac {\sum_ {i = 1} ^ {N} c _ {i}}{\sum_ {i = 1} ^ {N} t _ {i}}, \quad \mathrm{Page/s} = \frac {N}{\sum_ {i = 1} ^ {N} t _ {i}},\tag{12}
$$

where $t_{i}$ and $c_{i}$ denote the latency and generated tokens of the i-th sample. The speedup is computed by comparing DFlash with AR under the same metric.

Overall speed. We first compare AR decoding and DFlash decoding under single-request inference. As shown in Tab. 2, DFlash significantly accelerates HunyuanOCR-1.5 under both Transformers [74] and vLLM [40]. In vLLM, DFlash reduces the average latency from 3.032s to 1.408s, improves throughput from 466.9 token/s to 1002.3 token/s, and achieves a $2.14 \times$ speedup. The gain is even larger under Transformers, whose AR baseline is closer to naive token-by-token decoding and therefore benefits more from speculative decoding. These results show that DFlash effectively reduces the decoding latency of long OCR outputs while preserving the original end-to-end generation paradigm.

Comparison with SOTA OCR systems. We further compare HunyuanOCR-1.5 with DFlash against representative OCR systems, including two-stage pipeline methods and end-to-end OCR VLMs. The evaluation is conducted on the same OmniDocBench test set under single-request inference, where each system is assigned one accelerator instance with comparable compute capacity. For two-stage systems, GLM-OCR $[75]$ and PaddleOCR-VL-1.6 $[76]$, we report the full page-level pipeline latency, including layout analysis, region-level OCR/VLM inference, and result merging. Since different systems use different tokenizers, prompts, and output formats, cross-model token/s is not directly comparable; we mainly compare average latency and page throughput.

As shown in Tab. 3, HunyuanOCR-1.5 with DFlash achieves the fastest end-to-end inference speed among all evaluated systems, reaching 1.408s per page and 0.706 page/s. It is about $1.17\times$ faster than GLM-OCR and $1.24\times$ faster than PaddleOCR-VL-1.6, while keeping a unified end-to-end OCR VLM formulation without explicit layout decomposition or region-wise cascaded inference. Compared with other OCR VLMs, including Unlimited-OCR [77], DeepSeek-OCR 2 [78], and dots.ocr [52], HunyuanOCR-1.5 with DFlash reduces average latency by $2.60\times$, $3.88\times$, and $5.08\times$, respectively.

Speedup versus output length. We analyze DFlash speedup across different output length ranges in Tab. 4. The speedup consistently increases as the output sequence becomes longer. In vLLM, DFlash improves from

Table 4: Inference speed comparison across different output length ranges. Output length is measured by AR completion tokens. Effective acceptance length denotes the average number of tokens advanced per speculative decoding step, including the bonus token.

<table><tr><td rowspan="2">Framework</td><td rowspan="2">Output Length</td><td colspan="3">AR Decoding</td><td colspan="3">DFlash Decoding</td><td rowspan="2">Speedup</td><td rowspan="2">Effective Acc. Length</td></tr><tr><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td></tr><tr><td rowspan="5">Transformers</td><td>[0, 256]</td><td>7.298</td><td>28.1</td><td>0.137</td><td>1.602</td><td>126.1</td><td>0.624</td><td>4.56×</td><td>8.43</td></tr><tr><td>(256, 512]</td><td>11.014</td><td>35.7</td><td>0.091</td><td>2.069</td><td>191.6</td><td>0.483</td><td>5.32×</td><td>8.29</td></tr><tr><td>(512, 1024]</td><td>19.932</td><td>38.3</td><td>0.050</td><td>3.448</td><td>231.3</td><td>0.290</td><td>5.78×</td><td>9.15</td></tr><tr><td>(1024, 2048]</td><td>34.905</td><td>40.8</td><td>0.029</td><td>5.294</td><td>276.8</td><td>0.189</td><td>6.59×</td><td>9.26</td></tr><tr><td>(2048, +∞)</td><td>93.756</td><td>42.9</td><td>0.011</td><td>14.054</td><td>239.2</td><td>0.071</td><td>6.67×</td><td>8.34</td></tr><tr><td rowspan="5">vLLM</td><td>[0, 256]</td><td>0.950</td><td>217.9</td><td>1.052</td><td>0.723</td><td>286.4</td><td>1.383</td><td>1.31×</td><td>9.23</td></tr><tr><td>(256, 512]</td><td>1.156</td><td>341.8</td><td>0.865</td><td>0.746</td><td>529.5</td><td>1.340</td><td>1.55×</td><td>8.39</td></tr><tr><td>(512, 1024]</td><td>1.926</td><td>395.9</td><td>0.519</td><td>1.086</td><td>702.4</td><td>0.921</td><td>1.77×</td><td>9.38</td></tr><tr><td>(1024, 2048]</td><td>3.071</td><td>466.5</td><td>0.326</td><td>1.435</td><td>998.6</td><td>0.697</td><td>2.14×</td><td>9.50</td></tr><tr><td>(2048, +∞)</td><td>6.660</td><td>514.3</td><td>0.150</td><td>2.901</td><td>1183.0</td><td>0.345</td><td>2.30×</td><td>8.65</td></tr></table>

Table 5: Inference speed comparison across different content types. We categorize the OmniDocBench pages into text, formula, and table types, and report the speed on each. The effective acceptance length denotes the average number of tokens advanced per speculative decoding step, including the bonus token.

<table><tr><td rowspan="2">Framework</td><td rowspan="2">Content Type</td><td colspan="3">AR Decoding</td><td colspan="3">DFlash Decoding</td><td rowspan="2">Speedup</td><td rowspan="2">Effective Acc. Length</td></tr><tr><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td></tr><tr><td rowspan="3">Transformers</td><td>Text</td><td>36.357</td><td>40.6</td><td>0.028</td><td>6.455</td><td>206.8</td><td>0.155</td><td>5.63×</td><td>7.68</td></tr><tr><td>Formula</td><td>36.753</td><td>41.3</td><td>0.027</td><td>5.987</td><td>237.8</td><td>0.167</td><td>6.14×</td><td>8.59</td></tr><tr><td>Table</td><td>32.253</td><td>41.0</td><td>0.031</td><td>4.129</td><td>319.3</td><td>0.242</td><td>7.81×</td><td>10.40</td></tr><tr><td rowspan="3">vLLM</td><td>Text</td><td>3.034</td><td>450.8</td><td>0.330</td><td>1.675</td><td>818.4</td><td>0.597</td><td>1.81×</td><td>8.02</td></tr><tr><td>Formula</td><td>2.626</td><td>464.7</td><td>0.381</td><td>1.277</td><td>955.4</td><td>0.783</td><td>2.06×</td><td>9.04</td></tr><tr><td>Table</td><td>2.881</td><td>465.1</td><td>0.347</td><td>1.207</td><td>1110.3</td><td>0.829</td><td>2.39×</td><td>10.45</td></tr></table>

1.31× on 0–256 token outputs to 2.30× on 2048+ token outputs; in Transformers, the speedup increases from 4.56× to 6.67×. This matches the nature of speculative decoding: longer outputs require more decoding steps, so each parallel draft-and-verify iteration amortizes more target-model forward passes. Short outputs are instead dominated by prefill and fixed overheads, limiting the attainable speedup.

Speedup by content type. We further categorize pages into text, formula, and table pages according to the official OmniDocBench layout annotations $[3]$. As shown in Tab. 5, both Transformers and vLLM show the same trend: table pages obtain the largest speedup, followed by formula pages and text pages. This is because table outputs usually contain highly regular HTML structures, making future tokens easier to predict and yielding longer effective accepted prefixes.

Throughput under concurrency. Finally, we evaluate DFlash under different vLLM concurrency levels. As shown in Tab. 6, system throughput increases as concurrency grows, indicating improved GPU utilization from continuous batching. DFlash maintains more than $1.8 \times$ speedup from concurrency 1 to 32, with the highest speedup of $2.26 \times$ at concurrency 4. The speedup gradually decreases at higher concurrency because the GPU becomes increasingly saturated, leaving less idle compute for speculative decoding.

### 7.2 Boundary Capability Evaluation

We first focus on the boundary capabilities of HunyuanOCR-1.5. Here, boundary capabilities include both newly introduced task abilities, such as ancient-script parsing, document-level multi-image QA, and output faithfulness evaluation, and previously supported abilities that are further monitored and strengthened with more fine-grained benchmarks, such as complex table parsing and structured chart parsing. Through Chronicles-OCR, ChartArena, TableVerse-5K, DUDE, MORE, and CHAOS-Bench, this section characterizes the capability boundary of HunyuanOCR-1.5 from long-tail scripts, complex structures, multi-image understanding, and reliability perspectives.

Chronicles-OCR. Chronicles-OCR [4] evaluates ancient-script parsing, which is one of the key directions strengthened in HunyuanOCR-1.5. As shown in Tab. 7, HunyuanOCR-1.5 achieves SOTA performance within a 1B model, demonstrating substantially improved recognition ability on the seven historical forms of Chinese characters, historical documents, and ancient-script images. This result verifies that the data construction and training strategy for ancient scripts effectively improve the model's perception of historical glyphs.

Table 6: vLLM throughput comparison under different concurrency levels. We report the throughput of AR and DFlash decoding as the concurrency level c increases. The c = 1 row is aligned with the latest 930-sample SOTA speed comparison, while higher-concurrency rows follow the concurrency sweep results.

<table><tr><td rowspan="2">Concurrency</td><td colspan="3">AR Decoding</td><td colspan="3">DFlash Decoding</td><td rowspan="2">Speedup</td></tr><tr><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td><td>Latency (s) ↓</td><td>TPS</td><td>Page/s</td></tr><tr><td>c = 1</td><td>3.032</td><td>466.9</td><td>0.330</td><td>1.408</td><td>1002.3</td><td>0.706</td><td>2.14×</td></tr><tr><td>c = 2</td><td>3.761 / 2</td><td>707.4</td><td>0.532</td><td>1.785 / 2</td><td>1493.5</td><td>1.121</td><td>2.11×</td></tr><tr><td>c = 4</td><td>5.915 / 4</td><td>900.0</td><td>0.676</td><td>2.615 / 4</td><td>2039.7</td><td>1.529</td><td>2.26×</td></tr><tr><td>c = 6</td><td>7.625 / 6</td><td>1047.5</td><td>0.787</td><td>3.526 / 6</td><td>2262.8</td><td>1.702</td><td>2.16×</td></tr><tr><td>c = 8</td><td>9.433 / 8</td><td>1127.6</td><td>0.848</td><td>4.452 / 8</td><td>2390.7</td><td>1.797</td><td>2.12×</td></tr><tr><td>c = 16</td><td>15.657 / 16</td><td>1360.9</td><td>1.022</td><td>8.395 / 16</td><td>2539.8</td><td>1.906</td><td>1.87×</td></tr><tr><td>c = 32</td><td>29.138 / 32</td><td>1462.6</td><td>1.098</td><td>16.162 / 32</td><td>2633.9</td><td>1.980</td><td>1.80×</td></tr></table>

Table 7: Comparison of ancient-script OCR results on Chronicles-OCR. We report the average Parsing scores on archaic scripts (Oracle Bone, Bronze, Seal) and mature scripts (Clerical, Regular, Running, Cursive).

<table><tr><td>Model Type</td><td>Model</td><td>Size</td><td>Think-mode</td><td>Archaic Average</td><td>Mature Average</td></tr><tr><td rowspan="11">Open-source General VLMs</td><td>InternVL3.5-8B [27]</td><td>8B</td><td></td><td>0.07</td><td>0.39</td></tr><tr><td>InternVL3.5-A28B [27]</td><td>241B-A28B</td><td></td><td>0.13</td><td>0.56</td></tr><tr><td>Qwen3-VL-8B [20]</td><td>8B</td><td></td><td>0.18</td><td>0.65</td></tr><tr><td>Qwen3-VL-A22B [20]</td><td>235B-A22B</td><td></td><td>0.19</td><td>0.66</td></tr><tr><td>Qwen3.5-9B [60]</td><td>9B</td><td></td><td>0.09</td><td>0.60</td></tr><tr><td>Qwen3.5-A17B [60]</td><td>397B-A17B</td><td></td><td>0.22</td><td>0.73</td></tr><tr><td>Gemma 4 31B it [79]</td><td>31B</td><td></td><td>0.04</td><td>0.35</td></tr><tr><td>MiniCPM-V 4.5 [80]</td><td>8B</td><td>✓</td><td>0.03</td><td>0.40</td></tr><tr><td>Ovis2.6-30B-A3B [81]</td><td>30B-A3B</td><td>✓</td><td>0.11</td><td>0.51</td></tr><tr><td>GLM-4.5V [82]</td><td>108B-A12B</td><td>✓</td><td>0.06</td><td>0.43</td></tr><tr><td>K Kimi K2.5 [83]</td><td>1T</td><td></td><td>0.28</td><td>0.71</td></tr><tr><td rowspan="8">Proprietary General VLMs</td><td>GPT-5 [84]</td><td>-</td><td></td><td>0.06</td><td>0.41</td></tr><tr><td>Seed1.8 [85]</td><td>-</td><td></td><td>0.21</td><td>0.67</td></tr><tr><td>Seed2.0 Pro [86]</td><td>-</td><td></td><td>0.18</td><td>0.71</td></tr><tr><td>Seed2.0 Pro [86]</td><td>-</td><td>✓</td><td>0.26</td><td>0.72</td></tr><tr><td>MiMo-V2-Omni [87]</td><td>-</td><td>✓</td><td>0.09</td><td>0.55</td></tr><tr><td>Gemini 2.5 Pro [14]</td><td>-</td><td>✓</td><td>0.08</td><td>0.52</td></tr><tr><td>Gemini 3.1 Pro [16]</td><td>-</td><td>✓</td><td>0.18</td><td>0.68</td></tr><tr><td>Claude Opus 4.7 [88]</td><td>-</td><td>✓</td><td>0.10</td><td>0.50</td></tr><tr><td rowspan="6">Expert OCR Models</td><td>DeepSeek-OCR [53]</td><td>3B-A0.5B</td><td></td><td>0.01</td><td>0.24</td></tr><tr><td>dots.ocr [52]</td><td>3B</td><td></td><td>0.05</td><td>0.47</td></tr><tr><td>GLM-OCR [75]</td><td>0.9B</td><td></td><td>0.06</td><td>0.38</td></tr><tr><td>PaddleOCR-VL-1.6 [76]</td><td>0.9B</td><td></td><td>0.05</td><td>0.41</td></tr><tr><td>Unlimited-OCR [77]</td><td>3B-A0.5B</td><td></td><td>0.01</td><td>0.21</td></tr><tr><td>HunyuanOCR-1.5</td><td>1B</td><td></td><td>0.54</td><td>0.79</td></tr></table>

ChartArena. ChartArena $[5]$ provides a fine-grained evaluation of structured chart parsing. While the HunyuanOCR series already had basic chart parsing ability, HunyuanOCR-1.5 further improves its parsing of chart text, legends, axes, visual element relations, and chart semantics. As shown in Tab. 8, HunyuanOCR-1.5 reaches a performance level comparable to 8B-scale models with only a 1B model, indicating strong capability in structured chart understanding and semantic recovery.

TableVerse-5K. TableVerse-5K [71] evaluates table element parsing in complex table scenarios. Compared with table subsets in general document parsing benchmarks, this benchmark focuses more on table structure, cell content, row-column relations, and table reconstruction under complex layouts. As shown in Tab. 9, HunyuanOCR-1.5 achieves the best performance among expert OCR models on TableVerse-5K, showing that the model further enhances its capability in table structure parsing and complex table reconstruction.

DUDE. DUDE [9] evaluates document-level multi-image QA, where the model needs to retrieve information, aggregate evidence, and answer questions across multiple pages or images. This task goes beyond conventional single-image OCR and single-page document parsing, and is used here to examine whether an OCR-specialized VLM can extend toward document-level multi-image understanding. HunyuanOCR-1.5 achieves 54.64 on the DUDE validation set, which is close to the 56.41 result of the general multimodal model Qwen3.5-0.8B. This result indicates that, after multi-image data construction and training adaptation, HunyuanOCR-1.5 has acquired a certain degree of document-level multi-image QA capability and reaches a comparable level to a general-purpose VLM in this setting.

Table 8: Comparison of chart deplotting results on ChartArena. We report mAP $_{high}$ per chart type and the overall average, with separate EN (English) and ZH (Chinese) scores, each averaged over three visual styles.

<table><tr><td rowspan="2">Model Type</td><td rowspan="2">Model</td><td colspan="2">bar</td><td colspan="2">line</td><td colspan="2">pie</td><td colspan="2">radar</td><td colspan="2">box plot</td><td colspan="2">comb.</td><td colspan="2">flowchart</td><td colspan="2">mind map</td><td colspan="2">Average</td><td></td></tr><tr><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td>EN</td><td>ZH</td><td></td></tr><tr><td rowspan="4">General Purpose VLMs</td><td rowspan="4"></td><td>Qwen2.5-VL-7B-Ins. [19]</td><td>15.2</td><td>36.9</td><td>17.9</td><td>39.9</td><td>63.4</td><td>73.1</td><td>8.3</td><td>19.1</td><td>0.9</td><td>2.8</td><td>6.0</td><td>40.6</td><td>29.7</td><td>23.2</td><td>45.4</td><td>29.9</td><td>23.3</td><td>33.2</td></tr><tr><td>InternVL3.5-8B [27]</td><td>22.7</td><td>52.6</td><td>34.4</td><td>53.7</td><td>65.8</td><td>73.8</td><td>14.0</td><td>34.7</td><td>5.6</td><td>9.5</td><td>11.3</td><td>42.1</td><td>32.6</td><td>23.8</td><td>48.3</td><td>31.8</td><td>29.3</td><td>40.2</td></tr><tr><td>Qwen3-VL-8B-Ins. [20]</td><td>27.5</td><td>58.6</td><td>35.5</td><td>61.1</td><td>77.3</td><td>84.7</td><td>16.8</td><td>42.6</td><td>11.6</td><td>12.1</td><td>13.2</td><td>47.9</td><td>50.0</td><td>41.5</td><td>66.4</td><td>54.6</td><td>37.3</td><td>50.4</td></tr><tr><td>Qwen3.5-9B [60]</td><td>32.5</td><td>45.1</td><td>45.5</td><td>54.1</td><td>82.6</td><td>76.9</td><td>22.0</td><td>44.8</td><td>15.3</td><td>18.1</td><td>16.8</td><td>49.5</td><td>45.5</td><td>38.1</td><td>64.2</td><td>54.5</td><td>40.6</td><td>47.7</td></tr><tr><td rowspan="7">Expert Chart Deplotting Models</td><td rowspan="7"></td><td>ChartAst (13B) [89]</td><td>5.2</td><td>-</td><td>4.2</td><td>-</td><td>0.3</td><td>-</td><td>1.5</td><td>-</td><td>0.3</td><td>-</td><td>0.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>1.4</td><td>-</td></tr><tr><td>ChartVLM (8.3B) [90]</td><td>11.2</td><td>5.3</td><td>11.5</td><td>4.3</td><td>12.9</td><td>8.2</td><td>2.1</td><td>5.0</td><td>0.7</td><td>0.4</td><td>4.1</td><td>4.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>5.3</td><td>3.5</td></tr><tr><td>TinyChart (3B) [91]</td><td>6.1</td><td>6.3</td><td>9.7</td><td>3.2</td><td>5.7</td><td>5.4</td><td>0.5</td><td>3.4</td><td>0.2</td><td>1.3</td><td>0.7</td><td>4.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>2.9</td><td>3.0</td></tr><tr><td>ChartMoE (8B) [92]</td><td>18.7</td><td>24.4</td><td>14.7</td><td>22.3</td><td>15.0</td><td>48.5</td><td>3.7</td><td>16.1</td><td>2.7</td><td>1.6</td><td>5.1</td><td>19.5</td><td>4.0</td><td>-</td><td>4.1</td><td>-</td><td>8.5</td><td>16.7</td></tr><tr><td>ChartCoder (7B) [93]</td><td>23.2</td><td>12.6</td><td>22.0</td><td>19.6</td><td>34.3</td><td>16.7</td><td>5.5</td><td>13.9</td><td>5.4</td><td>11.4</td><td>3.7</td><td>5.1</td><td>5.6</td><td>-</td><td>1.0</td><td>-</td><td>12.6</td><td>9.9</td></tr><tr><td>RRVF (7B) [94]</td><td>35.8</td><td>66.5</td><td>41.5</td><td>54.3</td><td>51.6</td><td>75.3</td><td>16.6</td><td>40.3</td><td>14.7</td><td>14.1</td><td>23.5</td><td>61.2</td><td>36.4</td><td>32.4</td><td>68.4</td><td>63.8</td><td>36.0</td><td>51.0</td></tr><tr><td>MSRL (7B) [95]</td><td>32.7</td><td>45.2</td><td>35.2</td><td>34.3</td><td>41.2</td><td>67.9</td><td>25.9</td><td>48.0</td><td>11.2</td><td>13.0</td><td>16.7</td><td>35.2</td><td>23.2</td><td>12.4</td><td>31.0</td><td>18.8</td><td>27.1</td><td>34.3</td></tr><tr><td rowspan="4">Expert OCR Models</td><td rowspan="4"></td><td>dots.mocr (3B) [96]</td><td>28.3</td><td>40.9</td><td>41.8</td><td>60.1</td><td>68.8</td><td>78.3</td><td>20.3</td><td>43.1</td><td>24.1</td><td>16.0</td><td>26.9</td><td>47.1</td><td>26.2</td><td>20.6</td><td>28.7</td><td>19.6</td><td>33.1</td><td>40.7</td></tr><tr><td>PaddleOCR-VL-1.5 (0.9B) [46]</td><td>31.8</td><td>49.3</td><td>43.0</td><td>51.6</td><td>57.5</td><td>75.2</td><td>14.4</td><td>29.0</td><td>11.7</td><td>20.7</td><td>21.3</td><td>54.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>23.9</td><td>35.8</td></tr><tr><td>PaddleOCR-VL-1.6 (0.9B) [76]</td><td>39.9</td><td>56.8</td><td>53.5</td><td>57.6</td><td>59.7</td><td>80.9</td><td>19.1</td><td>35.3</td><td>10.9</td><td>31.4</td><td>28.6</td><td>65.5</td><td>-</td><td>-</td><td>-</td><td>-</td><td>27.5</td><td>41.7</td></tr><tr><td>HunyuanOCR-1.5</td><td>47.4</td><td>73.9</td><td>59.6</td><td>73.4</td><td>79.7</td><td>91.5</td><td>23.0</td><td>50.5</td><td>52.1</td><td>64.3</td><td>24.8</td><td>61.7</td><td>67.8</td><td>64.2</td><td>36.5</td><td>33.3</td><td>48.9</td><td>64.1</td></tr></table>

Table 9: Comparison of table parsing results on TableVerse-5K. We report TEDS and TEDS-S scores for table structure and content reconstruction.

<table><tr><td rowspan="2">Model Type</td><td rowspan="2">Model</td><td rowspan="2">Size</td><td rowspan="2">Release Date</td><td colspan="2">TableVerse-5K</td></tr><tr><td>TEDS</td><td>TEDS-S</td></tr><tr><td rowspan="2">Specialized Table Parsing Models</td><td>UniTable [97]</td><td>125M</td><td>2024.03</td><td>48.55</td><td>78.65</td></tr><tr><td>TRivia-3B [98]</td><td>3B</td><td>2025.12</td><td>78.15</td><td>85.41</td></tr><tr><td rowspan="8">General VLMs</td><td>GPT-4o [11]</td><td>-</td><td>2024.05</td><td>63.62</td><td>76.41</td></tr><tr><td>GPT-5 [84]</td><td>-</td><td>2025.08</td><td>67.04</td><td>78.96</td></tr><tr><td>Qwen2.5-VL-72B-Ins. [19]</td><td>72B</td><td>2025.02</td><td>75.23</td><td>82.65</td></tr><tr><td>InternVL3.5-A28B [27]</td><td>241B-A28B</td><td>2025.08</td><td>76.08</td><td>84.96</td></tr><tr><td>Qwen3-VL-A22B-Ins. [20]</td><td>235B-A22B</td><td>2025.10</td><td>78.26</td><td>84.23</td></tr><tr><td>Seed1.8 (no-think) [85]</td><td>-</td><td>2025.12</td><td>79.91</td><td>86.03</td></tr><tr><td>Kimi K2.5 (no-think) [83]</td><td>1T</td><td>2026.02</td><td>78.75</td><td>86.95</td></tr><tr><td>Gemini 2.5 Pro [14]</td><td>-</td><td>2025.03</td><td>79.46</td><td>87.13</td></tr><tr><td rowspan="10">Expert OCR Models</td><td>MonkeyOCR-pro-1.2B [99]</td><td>1.2B</td><td>2025.07</td><td>67.98</td><td>72.91</td></tr><tr><td>MonkeyOCR-pro-3B [99]</td><td>3B</td><td>2025.07</td><td>72.26</td><td>77.04</td></tr><tr><td>DeepSeek-OCR [53]</td><td>3B-A0.5B</td><td>2025.10</td><td>68.70</td><td>76.84</td></tr><tr><td>POINTS-Reader [100]</td><td>3B</td><td>2025.08</td><td>72.03</td><td>81.13</td></tr><tr><td>FD-RL [101]</td><td>4B</td><td>2025.11</td><td>74.31</td><td>80.51</td></tr><tr><td>dots.ocr [52]</td><td>3B</td><td>2025.07</td><td>73.39</td><td>81.84</td></tr><tr><td>PaddleOCR-VL [45]</td><td>0.9B</td><td>2025.10</td><td>77.55</td><td>84.08</td></tr><tr><td>MinerU2.5 [102]</td><td>1.2B</td><td>2025.09</td><td>77.41</td><td>84.31</td></tr><tr><td>PaddleOCR-VL-1.6 [76]</td><td>0.9B</td><td>2026.06</td><td>78.85</td><td>85.41</td></tr><tr><td>HunyuanOCR-1.5</td><td>1B</td><td>2026.07</td><td>79.37</td><td>86.05</td></tr></table>

MORE. MORE $[73]$ evaluates low-resource multilingual parsing across 149 languages, focusing on low-resource languages and long-tail writing systems. As shown in Tab. 10, HunyuanOCR-1.5 achieves SOTA performance among OCR expert models on MORE. This result demonstrates that the low-resource language data produced by Agentic Data Flow effectively improves multilingual perception, and further validates the value of systematic data construction for low-resource OCR capability expansion.

CHAOS-Bench. CHAOS-Bench is introduced in this work to evaluate output faithfulness and the model's adherence to the seen-text principle. It modifies characters in selected words from academic paper images to create meaningless words, and then checks whether the model preserves these visually observed meaningless words in its parsed output. As shown in Tab. 11, HunyuanOCR-1.5 achieves the best result among compared models, with a page-average recall of 14.15. However, the absolute recall remains low, indicating that faithfully preserving visually observed but semantically invalid text is still a challenging problem for current OCR-centric VLMs. This result suggests that HunyuanOCR-1.5 is less biased toward language priors than existing models, but also highlights the need for further research on hallucination suppression and seen-text faithful generation.

Table 10: Results on the MORE benchmark. We evaluate low-resource multilingual parsing across text, formula, table, code, catalog, and reading-order dimensions.

<table><tr><td>Model Type</td><td>Model</td><td>Size</td><td>Overall↑</td><td>Text↑</td><td>Formula↑</td><td>Table↑</td><td>Code↑</td><td>Catalog↑</td><td>Reading Order↑</td></tr><tr><td rowspan="3">General Purpose VLMs</td><td></td><td>2B</td><td>83.56</td><td>92.02</td><td>65.45</td><td>65.21</td><td>92.38</td><td>93.76</td><td>92.53</td></tr><tr><td></td><td>3B</td><td>83.93</td><td>89.36</td><td>84.48</td><td>68.27</td><td>86.69</td><td>92.54</td><td>82.23</td></tr><tr><td></td><td>-</td><td>91.61</td><td>95.39</td><td>90.27</td><td>81.02</td><td>93.05</td><td>94.31</td><td>95.63</td></tr><tr><td rowspan="8">Expert OCR Models</td><td></td><td>1.2B</td><td>48.85</td><td>27.12</td><td>73.29</td><td>33.83</td><td>72.41</td><td>21.61</td><td>64.81</td></tr><tr><td></td><td>3B-A0.5B</td><td>82.91</td><td>85.27</td><td>75.67</td><td>61.63</td><td>92.26</td><td>88.26</td><td>94.36</td></tr><tr><td></td><td>3B</td><td>84.31</td><td>94.45</td><td>90.77</td><td>39.81</td><td>95.38</td><td>88.26</td><td>97.18</td></tr><tr><td></td><td>3B-A0.5B</td><td>84.90</td><td>86.75</td><td>92.22</td><td>50.89</td><td>97.45</td><td>85.95</td><td>96.17</td></tr><tr><td></td><td>0.9B</td><td>85.75</td><td>87.31</td><td>89.29</td><td>82.48</td><td>95.83</td><td>67.12</td><td>92.48</td></tr><tr><td></td><td>0.9B</td><td>87.96</td><td>90.99</td><td>91.11</td><td>61.11</td><td>96.29</td><td>93.04</td><td>95.19</td></tr><tr><td></td><td>0.9B</td><td>89.88</td><td>90.28</td><td>89.16</td><td>76.46</td><td>97.47</td><td>92.86</td><td>93.05</td></tr><tr><td></td><td>1B</td><td>91.90</td><td>91.31</td><td>91.10</td><td>80.77</td><td>99.10</td><td>92.66</td><td>96.48</td></tr></table>

Table 11: Results on CHAOS-Bench. We report the page-average recall of perturbed seen-text words, measuring output faithfulness under conflicts between visual evidence and language priors.

<table><tr><td>Model</td><td>Size</td><td>Page-avg Recall↑</td></tr><tr><td>dots.ocr [52]</td><td>3B</td><td>3.02</td></tr><tr><td>GLM-OCR [75]</td><td>0.9B</td><td>5.75</td></tr><tr><td>PaddleOCR-VL-1.6 [76]</td><td>0.9B</td><td>5.95</td></tr><tr><td>DeepSeek-OCR 2 [78]</td><td>3B-A0.5B</td><td>6.33</td></tr><tr><td>MinerU2.5-Pro [103]</td><td>1.2B</td><td>6.33</td></tr><tr><td>HunyuanOCR-1.5</td><td>1B</td><td>14.15</td></tr></table>

Overall, these boundary capability evaluations show that the improvements of HunyuanOCR-1.5 are reflected not only in conventional OCR metrics, but also in more fine-grained boundary scenarios and reliability-oriented evaluations. Results on ancient scripts, low-resource languages, complex tables, structured charts, multi-image QA, and output faithfulness collectively demonstrate that Agentic Data Flow, the upgraded training recipe, and post-training optimization effectively promote the systematic improvement of HunyuanOCR-1.5 in both strengthened existing abilities and newly expanded capability boundaries.

### 7.3 Updates on Existing Benchmarks

After evaluating boundary capabilities, we further analyze the performance of HunyuanOCR-1.5 on existing evaluation dimensions already covered by HunyuanOCR-1.0. This part focuses on whether HunyuanOCR-1.5 can further improve or stably maintain its core OCR abilities, including end-to-end document parsing, text spotting, text image translation, information extraction, video subtitle extraction, and general OCR-aware QA.

OmniDocBench. For end-to-end document parsing, HunyuanOCR-1.5 achieves an Overall score of 94.74 on OmniDocBench v1.6, reaching the SOTA performance among end-to-end OCR expert models, as shown in Tab. 12. This result shows that HunyuanOCR-1.5 further improves full-page document parsing while preserving the lightweight end-to-end architecture, with strong performance on structured parsing dimensions such as text, tables, and reading order. It is worth noting that HunyuanOCR-series models tend to parse multi-line formulas in a unified manner, using begin/end-style LaTeX syntax to represent the complete formula. However, the current OmniDocBench matching protocol splits independent multi-line formulas into single-line units before matching. This GT matching strategy is not fully aligned with complete multi-line formula outputs from end-to-end models, and may underestimate their actual formula parsing capability. This observation suggests that the evaluation protocol for long and multi-line formulas still has room for further refinement.

Table 12: Comparison of document parsing results on OmniDocBench v1.6. We report the overall score together with per-dimension metrics on text, formula, table, and reading order.

<table><tr><td>Model Type</td><td>Model</td><td>Size</td><td>Overall↑</td><td> $Text^{Edit}$ ↓</td><td> $Formula^{CDM}$ ↑</td><td> $Table^{TEDS}$ ↑</td><td> $Table^{TEDS\_S}$ ↑</td><td> $Order^{Edit}$ ↓</td><td></td></tr><tr><td rowspan="7">General Purpose VLMs</td><td></td><td>InternVL3.5-241B [27]</td><td>241B</td><td>83.76</td><td>0.130</td><td>89.95</td><td>74.35</td><td>79.78</td><td>0.215</td></tr><tr><td></td><td>Kimi K2.5 [83]</td><td>1T</td><td>84.53</td><td>0.107</td><td>83.50</td><td>80.76</td><td>84.00</td><td>0.211</td></tr><tr><td></td><td>GPT-5.2 [84]</td><td>-</td><td>86.59</td><td>0.114</td><td>88.21</td><td>82.95</td><td>87.93</td><td>0.193</td></tr><tr><td></td><td>Qwen3-VL-235B [20]</td><td>235B-A22B</td><td>89.78</td><td>0.063</td><td>92.55</td><td>83.07</td><td>86.75</td><td>0.166</td></tr><tr><td></td><td>Gemini 3 Flash [15]</td><td>-</td><td>92.62</td><td>0.066</td><td>95.16</td><td>89.29</td><td>93.51</td><td>0.172</td></tr><tr><td></td><td>Gemini 3 Pro [15]</td><td>-</td><td>92.91</td><td>0.064</td><td>95.99</td><td>89.15</td><td>92.96</td><td>0.165</td></tr><tr><td></td><td>Ovis2.6-30B-A3B [81]</td><td>30B-A3B</td><td>93.70</td><td>0.035</td><td>95.17</td><td>89.44</td><td>92.40</td><td>0.135</td></tr><tr><td rowspan="12">End2End Expert OCR Models</td><td></td><td>Mistral OCR [104]</td><td>-</td><td>85.66</td><td>0.097</td><td>89.91</td><td>76.78</td><td>80.93</td><td>0.171</td></tr><tr><td></td><td>olmOCR [105]</td><td>7B</td><td>85.74</td><td>0.139</td><td>88.10</td><td>83.00</td><td>87.17</td><td>0.216</td></tr><tr><td></td><td>OCRVerse [106]</td><td>4B</td><td>88.60</td><td>0.063</td><td>89.61</td><td>82.44</td><td>86.27</td><td>0.163</td></tr><tr><td></td><td>DeepSeek-OCR 2 [78]</td><td>3B-A0.5B</td><td>90.25</td><td>0.050</td><td>91.84</td><td>83.89</td><td>87.75</td><td>0.144</td></tr><tr><td></td><td>dots.ocr [52]</td><td>3B</td><td>90.77</td><td>0.048</td><td>89.95</td><td>87.18</td><td>90.58</td><td>0.138</td></tr><tr><td></td><td>HunyuanOCR [28]</td><td>1B</td><td>92.03</td><td>0.048</td><td>88.60</td><td>92.37</td><td>93.99</td><td>0.138</td></tr><tr><td></td><td>FireRed-OCR [107]</td><td>2B</td><td>93.26</td><td>0.037</td><td>95.44</td><td>88.04</td><td>91.06</td><td>0.131</td></tr><tr><td></td><td>ABot-OCR [108]</td><td>2B</td><td>93.30</td><td>0.037</td><td>94.86</td><td>88.69</td><td>91.87</td><td>0.137</td></tr><tr><td></td><td>Logics-Parsing-v2 [49]</td><td>4B</td><td>93.33</td><td>0.041</td><td>95.65</td><td>88.42</td><td>91.98</td><td>0.137</td></tr><tr><td></td><td>Qianfan-OCR [109]</td><td>4.7B</td><td>93.90</td><td>0.040</td><td>95.08</td><td>90.53</td><td>93.31</td><td>0.130</td></tr><tr><td></td><td>Unlimited-OCR [77]</td><td>3B-A0.5B</td><td>93.92</td><td>0.042</td><td>95.79</td><td>90.16</td><td>93.32</td><td>0.129</td></tr><tr><td></td><td>HunyuanOCR-1.5</td><td>1B</td><td>94.74</td><td>0.039</td><td>94.50</td><td>93.67</td><td>94.71</td><td>0.129</td></tr></table>

Table 13: Comprehensive evaluation of text spotting ability. We report the overall score and per-scenario results across diverse image domains.

<table><tr><td>Model Type</td><td>Model</td><td>Overall</td><td>Art</td><td>Doc</td><td>Game</td><td>Hand</td><td>Ads</td><td>Receipt</td><td>Screen</td><td>Scene</td><td>Video</td></tr><tr><td rowspan="2">Traditional Methods</td><td>PaddleOCR [110]</td><td>53.38</td><td>32.83</td><td>70.23</td><td>51.59</td><td>56.39</td><td>57.38</td><td>50.59</td><td>63.38</td><td>44.68</td><td>53.35</td></tr><tr><td>BaiduOCR [111]</td><td>61.90</td><td>38.50</td><td>78.95</td><td>59.24</td><td>59.06</td><td>66.70</td><td>63.66</td><td>68.18</td><td>55.53</td><td>67.38</td></tr><tr><td rowspan="6">General Purpose VLMs</td><td>Gemini 2.5 Pro [14]</td><td>23.44</td><td>21.79</td><td>35.16</td><td>10.02</td><td>38.49</td><td>29.89</td><td>20.80</td><td>17.59</td><td>18.33</td><td>18.90</td></tr><tr><td>Qwen3-VL-2B-Ins. [20]</td><td>29.68</td><td>29.43</td><td>19.37</td><td>20.85</td><td>50.57</td><td>35.14</td><td>24.42</td><td>12.13</td><td>34.90</td><td>40.10</td></tr><tr><td>Qwen3-VL-235B-A22B-Ins. [20]</td><td>53.62</td><td>46.15</td><td>43.78</td><td>48.00</td><td>68.90</td><td>64.01</td><td>47.53</td><td>45.91</td><td>54.56</td><td>63.79</td></tr><tr><td>Seed2.0 Pro [86]</td><td>56.32</td><td>44.77</td><td>45.85</td><td>61.70</td><td>66.89</td><td>61.87</td><td>55.73</td><td>52.05</td><td>46.53</td><td>71.49</td></tr><tr><td>Gemini 3.1 Pro [16]</td><td>59.53</td><td>46.83</td><td>54.89</td><td>62.62</td><td>63.37</td><td>63.96</td><td>54.53</td><td>64.29</td><td>55.30</td><td>70.02</td></tr><tr><td>Qwen3.5-A17B [60]</td><td>59.76</td><td>44.92</td><td>52.56</td><td>58.16</td><td>71.54</td><td>67.42</td><td>55.98</td><td>62.58</td><td>56.11</td><td>68.56</td></tr><tr><td rowspan="3">OCR Models</td><td>PaddleOCR-VL-1.6 [76]</td><td>61.95</td><td>41.36</td><td>72.20</td><td>58.56</td><td>70.61</td><td>65.24</td><td>61.85</td><td>63.63</td><td>54.60</td><td>69.52</td></tr><tr><td>HunyuanOCR [28]</td><td>70.92</td><td>56.76</td><td>73.63</td><td>73.54</td><td>77.10</td><td>75.34</td><td>63.51</td><td>76.58</td><td>64.56</td><td>77.31</td></tr><tr><td>HunyuanOCR-1.5</td><td>71.40</td><td>53.21</td><td>79.43</td><td>75.84</td><td>78.40</td><td>75.03</td><td>65.22</td><td>74.51</td><td>65.12</td><td>76.09</td></tr></table>

Spotting Benchmark. For text spotting, HunyuanOCR-1.5 further improves over HunyuanOCR-1.0 on the in-house Spotting Benchmark, as shown in Tab. 13. In addition to regular text localization and recognition, HunyuanOCR-1.5 introduces negative-sample handling: when an input image contains no text, the model avoids producing hallucinated detection boxes and instead returns that no text is present. On an internal negative set of 1,000 text-free images, HunyuanOCR-1.5 achieves a no-text handling accuracy of 99.8%, substantially outperforming HunyuanOCR-1.0 at 78.1%. This ability is important for real-world OCR systems, where inputs do not always contain valid textual content.

Text Image Translation. We continue to monitor text image translation with DoTA and MMTIT, as shown in Tab. 14. DoTA mainly evaluates English-to-Chinese translation for printed document images, where HunyuanOCR-1.5 preserves a capability level close to HunyuanOCR-1.0, indicating no clear degradation on the existing document translation setting. In contrast, MMTIT covers more languages and more diverse visual scenarios. Under this more challenging multilingual and multi-scenario setting, HunyuanOCR-1.5 is further optimized to improve its adaptability to multilingual text image translation.

IE, Video Subtitle Extraction, and OCRBench. For information extraction, video subtitle extraction, and OCRBench, HunyuanOCR-1.5 largely maintains the capabilities established by HunyuanOCR-1.0, as shown in Tab. 15. Information extraction and video subtitle extraction correspond to practical OCR applications such as structured field extraction and subtitle recognition from video frames, while OCRBench monitors general OCR-aware QA ability. These results indicate that HunyuanOCR-1.5 expands its boundary capabilities without sacrificing its existing core OCR abilities.

Table 14: Evaluation of text-image translation. We report results on MMTIT (other-to-English and other-to-Chinese) and DoTA (English-to-Chinese) to evaluate the performance of text-image translation models.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Size</td><td colspan="2">MMTIT</td><td>DoTA</td></tr><tr><td>other2en</td><td>other2zh</td><td>en2zh</td></tr><tr><td>Qwen3-VL-8B-Instruct [20]</td><td>8B</td><td>75.09</td><td>75.63</td><td>79.86</td></tr><tr><td>Qwen3-VL-4B-Instruct [20]</td><td>4B</td><td>70.38</td><td>70.29</td><td>78.45</td></tr><tr><td>Qwen3-VL-2B-Instruct [20]</td><td>2B</td><td>66.30</td><td>66.77</td><td>73.49</td></tr><tr><td>PP-DocTranslation</td><td>-</td><td>52.63</td><td>52.43</td><td>82.09</td></tr><tr><td>HunyuanOCR [28]</td><td>1B</td><td>73.38</td><td>73.62</td><td>83.48</td></tr><tr><td>HunyuanOCR-1.5</td><td>1B</td><td>76.51</td><td>76.01</td><td>83.69</td></tr></table>

Table 15: Evaluation of information extraction (IE), video subtitles extraction, and visual question answering (VQA). We report IE results on cards and receipts.

<table><tr><td rowspan="2">Model</td><td colspan="2">IE</td><td rowspan="2">Video Subtitles Extraction</td><td>OCRBench</td></tr><tr><td>Cards</td><td>Receipts</td><td>Acc.</td></tr><tr><td>DeepSeek-OCR [53]</td><td>10.04</td><td>40.54</td><td>5.41</td><td>430</td></tr><tr><td>PP-ChatOCR [112]</td><td>57.02</td><td>50.26</td><td>3.10</td><td>-</td></tr><tr><td>Qwen3-VL-2B-Instruct [20]</td><td>67.62</td><td>64.62</td><td>3.75</td><td>858</td></tr><tr><td>Seed-1.6-Vision [113]</td><td>70.12</td><td>67.50</td><td>60.45</td><td>881</td></tr><tr><td>Qwen3-VL-235B-A22B-Instruct [20]</td><td>75.59</td><td>78.40</td><td>50.74</td><td>920</td></tr><tr><td>Gemini 2.5 Pro [14]</td><td>80.59</td><td>80.66</td><td>53.65</td><td>872</td></tr><tr><td>HunyuanOCR [28]</td><td>92.29</td><td>92.53</td><td>92.87</td><td>860</td></tr><tr><td>HunyuanOCR-1.5</td><td>92.40</td><td>92.55</td><td>93.07</td><td>861</td></tr></table>

Overall, HunyuanOCR-1.5 shows further improvements on end-to-end document parsing and text spotting, preserves its printed-document translation capability while improving multilingual and multi-scenario translation adaptability, and maintains strong performance on information extraction, video subtitle extraction, and general OCR-aware QA. These results demonstrate that the capability boundary expansion of HunyuanOCR-1.5 is achieved without compromising the practical OCR abilities established in HunyuanOCR-1.0.

## 8 Conclusion and Future Work

We present HunyuanOCR-1.5, a lightweight end-to-end OCR-specialized VLM that advances HunyuanOCR-1.0 toward two goals: faster inference and broader OCR capabilities. Without redesigning the validated backbone, HunyuanOCR-1.5 integrates DFlash speculative decoding for long structured OCR generation, achieving substantial speedups under both Transformers and vLLM while also supporting PC-side deployment via llama.cpp. Meanwhile, Agentic Data Flow, together with upgraded pretraining and post-training recipes, extends the model toward 4K-resolution perception, 128K-context understanding, multi-image QA, low-resource multilingual OCR, ancient-script recognition, chart/table parsing, and more faithful document generation. Through a capability-oriented evaluation tree, HunyuanOCR-1.5 demonstrates top-tier end-to-end document parsing performance, strong long-tail capability gains, and leading inference efficiency among compared OCR systems. We will release the model weights and training code to support reproducible research, user-side fine-tuning, and real-world deployment. Future work will further reduce high-resolution visual token redundancy, expand Agentic Data Flow toward continuous data-model co-evolution, and improve reliability for long and visually complex OCR generation.

## References

[1] Shangbang Long, Xin He, and Cong Yao. Scene text detection and recognition: The deep learning era. International Journal of Computer Vision, 129(1):161–184, 2021.

[2] Qintong Zhang, Bin Wang, Victor Shea-Jay Huang, Junyuan Zhang, Zhengren Wang, Hao Liang, Conghui He, and Wentao Zhang. Document parsing unveiled: Techniques, challenges, and prospects for structured information extraction. arXiv preprint arXiv:2410.21169, 2024.

[3] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, et al. OmniDocBench: Benchmarking diverse PDF document parsing with comprehensive annotations. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, 2025.

[4] Gengluo Li, Shangpin Peng, Xingyu Wan, Chengquan Zhang, Hao Feng, Xin Xu, Pian Wu, Bang Li, Zengmao Ding, Yongge Liu, et al. Chronicles-OCR: A cross-temporal perception benchmark for the evolutionary trajectory of chinese characters. arXiv preprint arXiv:2605.11960, 2026.

[5] Shangpin Peng, Gengluo Li, Xingyu Wan, Chengquan Zhang, Hao Feng, Binghong Wu, Huawen Shen, Weinong Wang, Ziyi Cai, Zhuotao Tian, Han Hu, Can Ma, and Yu Zhou. ChartArena: Benchmarking chart parsing across languages, scenarios, and formats. arXiv preprint arXiv:2606.01348, 2026.

[6] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. OCRBench: on the hidden mystery of OCR in large multimodal models. Science China Information Sciences, 67(12), 2024.

[7] Yupu Liang, Yaping Zhang, Cong Ma, Zhiyang Zhang, Yang Zhao, Lu Xiang, Chengqing Zong, and Yu Zhou. Document image machine translation with dynamic multi-pre-trained models assembling. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pages 7084–7095, 2024.

[8] Gengluo Li, Chengquan Zhang, Yupu Liang, Huawen Shen, Yaping Zhang, Pengyuan Lyu, Weinong Wang, Xingyu Wan, Gangyan Zeng, Han Hu, et al. MMTIT-Bench: A multilingual and multi-scenario benchmark with cognition-perception-reasoning guided text-image machine translation. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 16593–16602, 2026.

[9] Jordy Van Landeghem, Rubèn Tito, Łukasz Borchmann, Michał Pietruszka, Pawel Joziak, Rafal Powalski, Dawid Jurkiewicz, Mickaël Coustaty, Bertrand Anckaert, Ernest Valveny, et al. Document understanding dataset and evaluation (DUDE). In Proceedings of the IEEE International Conference on Computer Vision, pages 19528–19540, 2023.

[10] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. MMLongBench-Doc: Benchmarking long-context document understanding with visualizations. In Proceedings of Advances in Neural Information Processing Systems, volume 37, pages 95963–96010, 2024.

[11] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. GPT-4o System Card. arXiv preprint arXiv:2410.21276, 2024.

[12] Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, Katie Millican, et al. Gemini: A family of highly capable multimodal models. arXiv preprint arXiv:2312.11805, 2023.

[13] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024.

[14] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

[15] Google. Gemini 3 Pro Model Card. https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf, 2026.

[16] Google. Gemini 3.1 Pro: A smarter model for your most complex tasks. https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-pro/, 2026.

[17] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. Qwen-VL: A versatile vision-language model for understanding, localization, text reading, and beyond. arXiv preprint arXiv:2308.12966, 2023.

[18] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-VL: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.

[19] Shuai Bai, Keqin Chen, Xuejing Liu, et al. Qwen2.5-VL Technical Report. arXiv preprint arXiv:2502.13923, 2025.

[20] Shuai Bai, Yuxuan Cai, et al. Qwen3-VL Technical Report. arXiv preprint arXiv:2511.21631, 2025.

[21] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. InternVL: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 24185–24198, 2024.

[22] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to GPT-4V? closing the gap to commercial multimodal models with open-source suites. Science China Information Sciences, 67(12):220101, 2024.

[23] Zhangwei Gao, Zhe Chen, Erfei Cui, Yiming Ren, Weiyun Wang, Jinguo Zhu, Hao Tian, Shenglong Ye, Junjun He, Xizhou Zhu, et al. Mini-InternVL: A flexible-transfer pocket multimodal model with 5% parameters and 90% performance. Visual Intelligence, 2(1):1–17, 2024.

[24] Weiyun Wang, Zhe Chen, Wenhai Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Jinguo Zhu, Xizhou Zhu, Lewei Lu, Yu Qiao, and Jifeng Dai. Enhancing the reasoning ability of multimodal large language models via mixed preference optimization. arXiv preprint arXiv:2411.10442, 2024.

[25] Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, et al. Expanding performance boundaries of open-source multimodal models with model, data, and test-time scaling. arXiv preprint arXiv:2412.05271, 2024.

[26] Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. InternVL3: Exploring advanced training and test-time recipes for open-source multimodal models. arXiv preprint arXiv:2504.10479, 2025.

[27] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. InternVL3.5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. arXiv preprint arXiv:2508.18265, 2025.

[28] Hunyuan Vision Team, Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng, Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, et al. HunyuanOCR Technical Report. arXiv preprint arXiv:2511.19575, 2025.

[29] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Proceedings of Advances in Neural Information Processing Systems, volume 30, 2017.

[30] Hejun Dong, Junbo Niu, Bin Wang, Weijun Zeng, Wentao Zhang, and Conghui He. MinerU-Diffusion: Rethinking document OCR as inverse rendering via diffusion decoding. arXiv preprint arXiv:2603.22458, 2026.

[31] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In Proceedings of the International Conference on Machine Learning, pages 19274–19286, 2023.

[32] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In Proceedings of the International Conference on Machine Learning, pages 28935–28948, 2024.

[33] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-2: Faster inference of language models with dynamic draft trees. In Proceedings of the Conference on Empirical Methods in Natural Language Processing, pages 7421–7432, 2024.

[34] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. EAGLE-3: Scaling up inference acceleration of large language models via training-time test. In Proceedings of Advances in Neural Information Processing Systems, volume 38, pages 136737–136756, 2026.

[35] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. Medusa: Simple LLM inference acceleration framework with multiple decoding heads. In Proceedings of the 41st International Conference on Machine Learning, pages 5209–5235, 2024.

[36] Jian Chen, Yesheng Liang, and Zhijian Liu. DFlash: Block diffusion for flash speculative decoding. arXiv preprint arXiv:2602.06036, 2026.

[37] Marianne Arriola, Aaron Gokaslan, Justin Chiu, Zhihan Yang, Zhixuan Qi, Jiaqi Han, Subham Sahoo, and Volodymyr Kuleshov. Block Diffusion: Interpolating between autoregressive and diffusion language models. In Proceedings of the International Conference on Learning Representations, pages 50726–50753, 2025.

[38] Shuang Cheng, Yihan Bian, Dawei Liu, Yuhua Jiang, Yihao Liu, Linfeng Zhang, Qian Yao, Zhongbo Tian, Wenhai Wang, Qipeng Guo, et al. SDAR: A synergistic diffusion-autoregression paradigm for scalable sequence generation. In Findings of the Association for Computational Linguistics: ACL 2026, pages 22058–22075, 2026.

[39] Chengyue Wu, Hao Zhang, Shuchen Xue, Shizhe Diao, Yonggan Fu, Zhijian Liu, Pavlo Molchanov, Ping Luo, Song Han, and Enze Xie. Fast-dLLM v2: Efficient block-diffusion LLM. arXiv preprint arXiv:2509.26328, 2025.

[40] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023.

[41] Georgi Gerganov and llama.cpp contributors. Llama.cpp – run LLM inference in C/C++. https://github.com/ggml-org/llama.cpp, 2023. GitHub repository.

[42] Arindam Mitra, Luciano Del Corro, Guoqing Zheng, Shweti Mahajan, Dany Rouhana, Andres Codas, Yadong Lu, Wei-ge Chen, Olga Vrousgos, Corby Rosset, et al. AgentInstruct: Toward generative teaching with agentic flows. arXiv preprint arXiv:2407.03502, 2024.

[43] Dingfeng Shi, Jingyi Cao, Qianben Chen, Weichen Sun, Weizhen Li, Hongxuan Lu, Fangchen Dong, Tianrui Qin, King Zhu, Minghao Liu, et al. TaskCraft: Automated generation of agentic tasks. arXiv preprint arXiv:2506.10055, 2025.

[44] Haris Riaz, Sourav Sanjukta Bhabesh, Vinayak Arannil, Miguel Ballesteros, and Graham Horwood. MetaSynth: Meta-prompting-driven agentic scaffolds for diverse synthetic data generation. In Findings of the Association for Computational Linguistics: ACL, pages 18770–18803, 2025.

[45] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. PaddleOCR-VL: Boosting multilingual document parsing via a 0.9B ultra-compact vision-language model. arXiv preprint arXiv:2510.14528, 2025.

[46] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. PaddleOCR-VL-1.5: Towards a multi-task 0.9B VLM for robust in-the-wild document parsing. arXiv preprint arXiv:2601.21957, 2026.

[47] Baode Wang, Biao Wu, Weizhen Li, Meng Fang, Zuming Huang, Jun Huang, Haozhe Wang, Yanjie Liang, Ling Chen, Wei Chu, et al. Infinity Parser: Layout aware reinforcement learning for scanned document parsing. arXiv preprint arXiv:2506.03197, 2025.

[48] Wenhui Liao, Hongliang Li, Pengyu Xie, Xinyu Cai, Yufan Shen, Yi Xin, Qi Qin, Shenglong Ye, Tianbin Li, Ming Hu, et al. HSD: Training-free acceleration for document parsing vision-language model with hierarchical speculative decoding. arXiv preprint arXiv:2602.12957, 2026.

[49] Xiangyang Chen, Shuzhao Li, Xiuwen Zhu, Yongfan Chen, Fan Yang, Cheng Fang, Lin Qu, Xiaoxiao Xu, Hu Wei, and Minggang Wu. Logics-Parsing Technical Report. arXiv preprint arXiv:2509.19760, 2025.

[50] Xin An, Jingyi Cai, Xiangyang Chen, Huayao Liu, Peiting Liu, Peng Wang, Bei Yang, Xiuwen Zhu, Yongfan Chen, Yan Gao, et al. Logics-Parsing-Omni Technical Report. arXiv preprint arXiv:2603.09677, 2026.

[51] Yongkun Du, Zhineng Chen, Yazhen Xie, Weikang Bai, Hao Feng, Wei Shi, Yuchen Su, Can Huang, and Yu-Gang Jiang. UniRec-0.1B: Unified text and formula recognition with 0.1B parameters. arXiv preprint arXiv:2512.21095, 2025.

[52] Yumeng Li, Guang Yang, Hao Liu, Bowen Wang, and Colin Zhang. dots.ocr: Multilingual document layout parsing in a single vision-language model. arXiv preprint arXiv:2512.02498, 2025.

[53] Haoran Wei, Yaofeng Sun, and Yukun Li. DeepSeek-OCR: Contexts optical compression. arXiv preprint arXiv:2510.18234, 2025.

[54] Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In Findings of the Association for Computational Linguistics: ACL, pages 7655–7671, 2024.

[55] Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction. arXiv preprint arXiv:2404.19737, 2024.

[56] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv:2010.11929, 2020.

[57] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim M Alabdulmohsin, et al. Patch n' Pack: NaViT, a Vision Transformer for any aspect ratio and resolution. In Proceedings of Advances in Neural Information Processing Systems, volume 36, pages 2252–2274, 2023.

[58] Tencent Hunyuan. Hunyuan-0.5B. https://github.com/Tencent-Hunyuan/Hunyuan-0.5B, 2025.

[59] Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, and Horace He. Flex Attention: A programming model for generating optimized attention kernels. arXiv preprint arXiv:2412.05496, 2024.

[60] Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026. URL https://qwen.ai/blog?id=qwen3.5.

[61] Ankush Gupta, Andrea Vedaldi, and Andrew Zisserman. Synthetic data for text localisation in natural images. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 2315–2324, 2016.

[62] Geewook Kim, Teakgyu Hong, Moonbin Yim, JeongYeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, and Seunghyun Park. OCR-Free document understanding transformer. In Proceedings of the European Conference on Computer Vision, 2022.

[63] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

[64] Yuqi Liu, Bohao Peng, Zhisheng Zhong, Zihao Yue, Fanbin Lu, Bei Yu, and Jiaya Jia. Seg-Zero: Reasoning-chain guided segmentation via cognitive reinforcement. arXiv preprint arXiv:2503.06520, 2025.

[65] Xumeng Wen, Zihan Liu, Shun Zheng, Zhijian Xu, Shengyu Ye, Zhirong Wu, Xiao Liang, Yang Wang, Junjie Li, Ziming Miao, et al. Reinforcement learning with verifiable rewards implicitly incentivizes correct reasoning in base LLMs. arXiv preprint arXiv:2506.14245, 2025.

[66] Shangpin Peng, Weinong Wang, Zhuotao Tian, Senqiao Yang, Xing Wu, Haotian Xu, Chengquan Zhang, Takashi Isobe, Baotian Hu, and Min Zhang. Uni-DPO: A unified paradigm for dynamic preference optimization of LLMs. arXiv preprint arXiv:2506.10054, 2025.

[67] Shangpin Peng, Senqiao Yang, Li Jiang, and Zhuotao Tian. Mitigating object hallucinations via sentence-level early intervention. In Proceedings of the IEEE International Conference on Computer Vision, pages 635–646, 2025.

[68] Ling Team, Anqi Shen, Baihui Li, Bin Hu, Bin Jing, Cai Chen, Chao Huang, Chao Zhang, Chaokun Yang, Cheng Lin, et al. Every Step Evolves: Scaling reinforcement learning for trillion-scale thinking model. arXiv preprint arXiv:2510.18855, 2025.

[69] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. DAPO: An open-source LLM reinforcement learning system at scale. In Proceedings of Advances in Neural Information Processing Systems, volume 38, pages 113222–113244, 2026.

[70] Xu Zhong, Elaheh Shafiei Bavani, and Antonio Jimeno Yepes. Image-Based Table Recognition: Data, model, and evaluation. In Proceedings of the European Conference on Computer Vision, 2020.

[71] Gengluo Li, Shangpin Peng, Chengquan Zhang, Binghong Wu, Hao Feng, Weinong Wang, Pengyuan Lyu, Huawen Shen, Xingyu Wan, Zhuotao Tian, Han Hu, Can Ma, and Yu Zhou. StrucTab: A structured optimization framework for table parsing. arXiv preprint arXiv:2606.29905, 2026.

[72] Renqiu Xia, Haoyang Peng, Hancheng Ye, Mingsheng Li, Xiangchao Yan, Peng Ye, Botian Shi, Yu Qiao, Junchi Yan, and Bo Zhang. StructChart: On the schema, metric, and augmentation for visual chart understanding. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2026.

[73] Long Xu, Binghong Wu, Tinghao Yu, Hao Feng, Zhenyu Huang, Haoqing Jiang, Yunhao Wang, Shuo Huang, and Feng Zhang. MORE: A multilingual document parsing benchmark and evaluation. In Proceedings of the International Conference on Machine Learning, 2026.

[74] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, et al. Transformers: State-of-the-art natural language processing. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pages 38–45, 2020.

[75] Shuaiqi Duan, Yadong Xue, Weihan Wang, Zhe Su, Huan Liu, Sheng Yang, Guobing Gan, Guo Wang, Zihan Wang, Shengdong Yan, et al. GLM-OCR Technical Report. arXiv preprint arXiv:2603.10910, 2026.

[76] Zelun Zhang, Hongen Liu, Suyin Liang, Yubo Zhang, Yiqing Xiang, Jiaxuan Liu, Ting Sun, Manhui Lin, Yue Zhang, Changda Zhou, et al. PaddleOCR-VL-1.6: Expanding the frontier of document parsing with under-optimized region refinement and progressive post-training. arXiv preprint arXiv:2606.03264, 2026.

[77] Youyang Yin, Huanhuan Liu, Qunyi Xie, Chaorun Liu, Shiqi Yang, Shaohua Wang, Zhanlong Liu, Hao Zou, Jinyue Chen, Shu Wei, et al. Unlimited OCR works. arXiv preprint arXiv:2606.23050, 2026.

[78] Haoran Wei, Yaofeng Sun, and Yukun Li. DeepSeek-OCR 2: Visual causal flow. arXiv preprint arXiv:2601.20552, 2026.

[79] Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, Olivier Bachem, Ian Ballantyne, Cormac Brick, Victor Cărbune, Michelle Casbon, et al. Gemma 4 Technical Report. arXiv preprint arXiv:2607.02770, 2026.

[80] Tianyu Yu, Zefan Wang, Chongyi Wang, Fuwei Huang, Wenshuo Ma, Zhihui He, Tianchi Cai, Weize Chen, Yuxiang Huang, Ranchi Zhao, et al. MiniCPM-V 4.5: Cooking efficient MLLMs via architecture, data, and training recipe. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 11704–11715, 2026.

[81] Shiyin Lu, Yang Li, Yu Xia, Yuwei Hu, Shanshan Zhao, Yanqing Ma, Zhichao Wei, Yinglun Li, Lunhao Duan, Jianshan Zhao, Yuxuan Han, Haijun Li, et al. Ovis2.5 Technical Report. arXiv preprint arXiv:2508.11737, 2025.

[82] V Team, Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, et al. GLM-4.5V and GLM-4.1V-Thinking: Towards versatile multimodal reasoning with scalable reinforcement learning. arXiv preprint arXiv:2507.01006, 2025.

[83] Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, SH Cai, Yuan Cao, Y Charles, HS Che, Cheng Chen, Guanduo Chen, et al. Kimi K2.5: Visual agentic intelligence. arXiv preprint arXiv:2602.02276, 2026.

[84] Aaditya Singh, Adam Fry, Adam Perelman, Adam Tart, Adi Ganesh, Ahmed El-Kishky, Aidan McLaughlin, Aiden Low, AJ Ostrow, Akhila Ananthram, et al. OpenAI GPT-5 System Card. arXiv preprint arXiv:2601.03267, 2025.

[85] Bytedance Seed. Seed1.8 Model Card: Towards generalized real-world agency. arXiv preprint arXiv:2603.20633, 2026.

[86] Bytedance Seed. Seed2.0 Model Card: Towards intelligence frontier for real-world complexity. arXiv preprint arXiv:2607.00248, 2026.

[87] Xiaomi Corporation. Xiaomi MiMo-V2-Omni: See, hear, act in the agentic era. https://mimo.xiaomi.com/mimo-v2-omni, 2026.

[88] Anthropic. Claude Opus 4.7. https://www.anthropic.com/news/claude-opus-4-7, 2026.

[89] Fanqing Meng, Wenqi Shao, Quanfeng Lu, Peng Gao, Kaipeng Zhang, Yu Qiao, and Ping Luo. ChartAssistant: A universal chart multimodal language model via chart-to-table pre-training and multitask instruction tuning. In Findings of the Association for Computational Linguistics: ACL, 2024.

[90] Renqiu Xia, Hancheng Ye, Xiangchao Yan, Qi Liu, Hongbin Zhou, Zijun Chen, Botian Shi, Junchi Yan, and Bo Zhang. ChartX and ChartVLM: A versatile benchmark and foundation model for complicated chart reasoning. IEEE Transactions on Image Processing, 2025.

[91] Liang Zhang, Anwen Hu, Haiyang Xu, Ming Yan, Yichen Xu, Qin Jin, Ji Zhang, and Fei Huang. TinyChart: Efficient chart understanding with visual token merging and program-of-thoughts learning. In Proceedings of the 2024 conference on empirical methods in natural language processing, 2024.

[92] Zhengzhuo Xu, Bowen Qu, Yiyan Qi, Sinan Du, Chengjin Xu, Chun Yuan, and Jian Guo. ChartMoE: Mixture of diversely aligned expert connector for chart understanding. In Proceedings of the International Conference on Learning Representations, 2025.

[93] Xuanle Zhao, Xianzhen Luo, Qi Shi, Chi Chen, Shuo Wang, Zhiyuan Liu, and Maosong Sun. ChartCoder: Advancing multimodal large language model for Chart-to-Code generation. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), 2025.

[94] Yang Chen, Yufan Shen, Wenxuan Huang, Sheng Zhou, Qunshu Lin, Xinyu Cai, Zhi Yu, Jiajun Bu, Botian Shi, and Yu Qiao. Learning Only with Images: Visual reinforcement learning with reasoning, rendering, and visual feedback. arXiv preprint arXiv:2507.20766, 2025.

[95] Lei Chen, Xuanle Zhao, Zhixiong Zeng, Jing Huang, Liming Zheng, Yufeng Zhong, and Lin Ma. Breaking the SFT plateau: Multimodal structured reinforcement learning for Chart-to-Code generation. arXiv preprint arXiv:2508.13587, 2025.

[96] Handong Zheng, Yumeng Li, Kaile Zhang, Liang Xin, Guangwei Zhao, Hao Liu, Jiayu Chen, Jie Lou, Jiyu Qiu, Qi Fu, et al. Multimodal OCR: Parse anything from documents. arXiv preprint arXiv:2603.13032, 2026.

[97] ShengYun Peng, Aishwarya Chakravarthy, Seongmin Lee, Xiaojing Wang, Rajarajeswari Balasubramaniyan, and Duen Horng Chau. UniTable: Towards a unified framework for table recognition via self-supervised pretraining. arXiv preprint arXiv:2403.04822, 2024.

[98] Junyuan Zhang, Bin Wang, Qintong Zhang, Fan Wu, Zichen Wen, Jialin Lu, Junjie Shan, Ziqi Zhao, Shuya Yang, Ziling Wang, et al. TRivia: Self-supervised fine-tuning of vision-language models for table recognition. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 33196–33206, 2026.

[99] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Zidun Guo, Jiarui Zhang, Xinyu Wang, and Xiang Bai. MonkeyOCR: Document parsing with a structure-recognition-relation triplet paradigm. arXiv

preprint arXiv:2506.05218, 2025.

[100] Yuan Liu, Zhongyin Zhao, Le Tian, Haicheng Wang, Xubing Ye, Yangxiu You, Zilin Yu, Chuhan Wu, Zhou Xiao, Yang Yu, et al. POINTS-Reader: Distillation-free adaptation of vision-language models for document conversion. In Proceedings of the Conference on Empirical Methods in Natural Language Processing, 2025.

[101] Yufeng Zhong, Lei Chen, Zhixiong Zeng, Xuanle Zhao, Deyang Jiang, Liming Zheng, Jing Huang, Haibo Qiu, Peng Shi, Siqi Yang, et al. Reading or reasoning? format decoupled reinforcement learning for document OCR. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition, pages 33164–33173, 2026.

[102] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. MinerU2.5: A decoupled vision-language model for efficient high-resolution document parsing. In Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026), pages 13–42, 2026.

[103] Bin Wang, Tianyao He, Linke Ouyang, Fan Wu, Zhiyuan Zhao, Tao Chu, Yuan Qu, Zhenjiang Jin, Weijun Zeng, Ziyang Miao, et al. MinerU2.5-Pro: Pushing the limits of data-centric document parsing at scale. arXiv preprint arXiv:2604.04771, 2026.

[104] Mistral AI Team. Mistral OCR: Free online AI OCR tool to extract text. https://www.mistralocr.com, 2025.

[105] Jake Poznanski, Aman Rangapur, Jon Borchardt, Jason Dunkelberger, Regan Huff, Daniel Lin, Christopher Wilhelm, Kyle Lo, and Luca Soldaini. olmOCR: Unlocking trillions of tokens in PDFs with vision language models. arXiv preprint arXiv:2502.18443, 2025.

[106] Yufeng Zhong, Lei Chen, Xuanle Zhao, Wenkang Han, Liming Zheng, Jing Huang, Deyang Jiang, Yilin Cao, Lin Ma, and Zhixiong Zeng. OCRVerse: Towards holistic OCR in end-to-end vision-language models. arXiv preprint arXiv:2601.21639, 2026.

[107] Hao Wu, Haoran Lou, Xinyue Li, Zuodong Zhong, Zhaojun Sun, Phellon Chen, Xuanhe Zhou, Kai Zuo, Yibo Chen, Xu Tang, et al. FireRed-OCR Technical Report. arXiv preprint arXiv:2603.01840, 2026.

[108] Kaitao Jiang, Ruiyan Gong, Xiaolong Cheng, Kangning Niu, Tianlun Li, and Mu Xu. ABot-OCR Technical Report. arXiv preprint arXiv:2605.27978, 2026.

[109] Daxiang Dong, Mingming Zheng, Dong Xu, Chunhua Luo, Bairong Zhuang, Yuxuan Li, Ruoyun He, Haoran Wang, Wenyu Zhang, Wenbo Wang, et al. Qianfan-OCR: A unified end-to-end model for document intelligence. arXiv preprint arXiv:2603.13398, 2026.

[110] Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, et al. PaddleOCR 3.0 Technical Report. arXiv preprint arXiv:2507.05595, 2025.

[111] Baidu. BaiduOCRAPI, 2025. URL https://ai.baidu.com/tech/ocr/general.

[112] PaddleOCR. PP-ChatOCR, 2025. URL https://github.com/PaddlePaddle/PaddleOCR.

[113] Seed. Seed1.6, 2025. URL https://seed.bytedance.com/en/seed1\_6.

[114] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced transformer with rotary position embedding. arXiv preprint arXiv:2104.09864, 2021.

[115] Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.

[116] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. PyTorch: An imperative style, high-performance deep learning library. In Proceedings of Advances in Neural Information Processing Systems, volume 32, 2019.

[117] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, et al. PyTorch FSDP: Experiences on scaling fully sharded data parallel. arXiv preprint arXiv:2304.11277, 2023.

[118] Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Zhuo Jiang. When Speed Kills Stability: Demystifying RL collapse from the training-inference mismatch, 2025. URL https://richardli.xyz/rl-collapse.

[119] Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, and Jianfeng Gao. On the rollout-training mismatch in modern RL systems. In Proceedings of NeurIPS Workshop on Efficient Reasoning, 2025.

[120] Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, et al. DeepSeek-V3.2: Pushing the frontier of open large language models. arXiv preprint arXiv:2512.02556, 2025.

# HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better Supplementary Material

## Overview

This material provides supplementary details to the main paper, organized as follows:

• (A) Detailed Model Architecture

• (B) Recommended Instruction

• (C) CHAOS-Bench

• (D) Reinforcement Learning Details

。(D.1) RL Setup

◦ (D.2) RL Reward Design

。(D.3) RL Dynamics

\- (D.4) Task-wise Performance Improvements

• (E) Qualitative Examples

## A Detailed Model Architecture

Native-resolution visual encoder. The visual encoder is based on Hunyuan-ViT, a native-resolution Vision Transformer $[56, 57]$. It preserves the original aspect ratio of input images and encodes visual patches under their native spatial layout, which is important for OCR inputs with diverse shapes such as long receipts, dense documents, tables, charts, and scene-text images.

Adaptive MLP connector. The adaptive MLP connector bridges the visual encoder and the language model. It performs learnable pooling and projection over high-resolution visual features, compressing dense visual patches into compact visual tokens while preserving key text-dense and layout-sensitive regions.

Lightweight language model. The language component is a lightweight Hunyuan-0.5B $[58]$ with a dense Transformer architecture $[29]$. It takes visual tokens and instruction tokens as input and autoregressively generates OCR outputs. XD-RoPE $[18, 28, 114]$ is used to model text, height, width, and time dimensions, enabling unified reasoning over text sequences, document layouts, and multi-image or temporal inputs.

Overall, HunyuanOCR-1.5 keeps a fully end-to-end formulation. Given images and instructions, it directly generates task-specific outputs such as recognized text, spotting results, Markdown documents, HTML tables, LaTeX formulas, chart descriptions, and document-grounded answers.

## B Recommended Instruction

Tab. B.1 summarizes the recommended instruction prompts for each task supported by HunyuanOCR-1.5, along with their English explanations for reference. We recommend using the Chinese instruction prompts directly to ensure the stability and reproducibility of benchmarking results.

Specifically, HunyuanOCR-1.5 newly supports Spotting outputs in the JSON format. For the ancient-text recognition benchmark Chronicles-OCR $[4]$, we adopt the Parsing v prompt; for the chart deplotting benchmark ChartArena $[5]$, we adopt the Parsing iii prompt. For OmniDocBench $[3]$, we adopt the Parsing iv prompt, and for DoTA $[7]$, we adopt the Translation i prompt.

## C CHAOS-Bench Annotation Details

CHAOS-Bench is designed to evaluate whether OCR-centric VLMs can faithfully preserve visually observed text of the provided images when visual evidence conflicts with language priors. The annotation process starts from document pages rendered by a PDF rendering tool. Annotators first parse the rendered page and select valid words from the page content. For each selected word, annotators modify part of its characters directly on the rendered image, transforming the original meaningful word into a meaningless visual word. For example, the word document can be modified into dacument. In this way, the perturbed word remains visually similar to the original word but no longer forms a semantically valid word, creating a controlled conflict between the visual evidence and the language prior.

As illustrated in Fig. C.1, each edited page is saved as a perturbed image, together with annotation metadata including the location of each modified word, the original word, and the corresponding perturbed word. These annotations allow us to evaluate whether a model output faithfully contains the visually observed perturbed word. A model that strictly follows the seen-text principle should reproduce the perturbed word in its parsed output, while a model biased toward language priors may recover the original meaningful word or generate another plausible word that does not appear in the image. CHAOS-Bench has been released as part of the HunyuanOCR benchmark suite at: https://github.com/Tencent-Hunyuan/HunyuanOCR/tree/main/benchmarks/CHAOS-Bench.

Table B.1: Recommended Chinese Instruction Prompts for Different Task Types, with English Explanations.

<table><tr><td>Task</td><td>#</td><td>Instruction Prompt</td><td>Explanation</td></tr><tr><td rowspan="2">Spotting</td><td>i</td><td>检测并识别图片中的文字,将文本坐标格式化输出。</td><td>Detect and recognize text in the image, and output the text coordinates in a formatted manner.</td></tr><tr><td>ii</td><td>检测并识别图中所有的文字行,请按从上到下、从左到右的阅读顺序进行识别。输出格式为JSON数组,每个元素必须包含:“box”: [xmin, ymin, xmax, ymax](坐标需归一化到[0, 1000]范围内);“text”: “识别出的文字内容”。注意:请直接输出JSON数组,不要包含任何多余的描述性文字。</td><td>Detect and recognize all text lines in the image in reading order (top-to-bottom, left-to-right). Output a JSON array where each element must contain: “box”: [xmin, ymin, xmax, ymax] (coordinates normalized to the [0, 1000] range); “text”: “recognized text content”. Note: output the JSON array directly, without any additional descriptive text.</td></tr><tr><td rowspan="5">Parsing</td><td>i</td><td>识别图片中的公式,用LATEX格式表示。</td><td>Identify the formula in the image and represent it using LATEX format.</td></tr><tr><td>ii</td><td>把图中的表格解析为HTML。</td><td>Parse the table in the image into HTML.</td></tr><tr><td>iii</td><td>解析图中的图表,对于流程图使用Mermaid 格式表示,其他图表使用Markdown 格式表示。</td><td>Parse the chart in the image; use Mermaid format for flowcharts and Markdown for other charts.</td></tr><tr><td>iv</td><td>提取文档图片中正文的所有信息用markdown 格式表示,其中页眉、页脚部分忽略,表格用html 格式表达,文档中公式用LATEX格式表示,按照阅读顺序组织进行解析。</td><td>Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using LATEX format, and the parsing should be organized according to the reading order.</td></tr><tr><td>v</td><td>提取图中的文字。</td><td>Extract the text in the image.</td></tr><tr><td rowspan="3">Information Extraction</td><td>i</td><td>输出Key 的值。</td><td>Output the value of Key.</td></tr><tr><td>ii</td><td>提取图片中的: [&#x27;key1&#x27;, &#x27;key2&#x27;, ...] 的字段内容,并按照JSON 格式返回。</td><td>Extract the content of the fields: [&#x27;key1&#x27;, &#x27;key2&#x27;, ...] from the image and return it in JSON format.</td></tr><tr><td>iii</td><td>提取图中的字幕。</td><td>Extract the subtitles from the image.</td></tr><tr><td rowspan="2">Translation</td><td>i</td><td>先解析文档,再将文档内容翻译为中文,其中页眉、页脚忽略,公式用LATEX格式表示,表格用html格式表示。</td><td>First parse the document, then translate its content into Chinese. Ignore headers and footers; represent equations in LATEX; and render tables in HTML format.</td></tr><tr><td>ii</td><td>提取图中文字,并将其翻译成中文/英文。</td><td>Extract all text from the image and translate it into Chinese/English.</td></tr></table>

![](images/3f169b01e71e227a1c5c5b1c7fa053832c799d519b4c35bb9cd23a951eb89bd2.webp)  
Figure C.1: CHAOS-Bench annotation process. Annotators modify characters in rendered document images to create meaningless perturbed words, record the word locations and before/after text, and use the perturbed pages to evaluate seen-text faithfulness under conflicts between visual evidence and language priors.

## D Reinforcement Learning Details

### D.1 RL Setup

The detailed training setup for RL is listed in Tab. D.1. We adopt a constant learning rate schedule with the Adam [115] optimizer, a large global batch size, and long-context settings. For rollout generation, we use a temperature of 1.0 with full-vocabulary sampling (i.e., top-p = 1.0 and top-k = -1), and sample n = 16 responses per prompt to obtain a diverse set of candidates for advantage calculation and policy updates. All RL experiments are performed on a cluster of GPUs with TFLOPS of BF16 compute equivalent to about 30 A100 GPUs, utilizing PyTorch 2.10.0 [116] and CUDA 12.9.

Compared with HunyuanOCR, HunyuanOCR-1.5 differs substantially in its RL configuration. First, we adopt a vLLM [40] inference backend together with an FSDP [117] training backend, in preparation for open-sourcing the training pipeline. Beyond infrastructure, we place particular emphasis on both the effectiveness and the stability of RL training. For effectiveness, we use a larger rollout size ( $n = 16$ ) to sample a more diverse set of candidate responses, adopt a larger learning rate ( $4 \times 10^{-6}$ ) for more aggressive optimization, and enlarge the input context length to support higher-resolution images and a broader range of tasks. For stability, we observe that even for a 1B-parameter model, the train-inference mismatch phenomenon [118, 119] is non-negligible and has a noticeable impact on the final performance, and thus deserves careful treatment. To this end, we switch the RL algorithm to IcePop [68], incorporate a KL loss term, and enlarge the training batch size to stabilize policy updates. In addition, we replace top- $k$ sampling in HunyuanOCR [28] with full-vocabulary rollout sampling, so as to remove the distributional discrepancy between the training and inference backends induced by truncated sampling [120]. More detailed design considerations and empirical analyses of the RL configuration are provided in §D.3.

Table D.1: Reinforcement Learning Training Configuration of HunyuanOCR-1.5.

<table><tr><td>Group</td><td>Setting</td><td>Value</td></tr><tr><td rowspan="3">Model</td><td>Tensor Parallelism (TP)</td><td>1</td></tr><tr><td>Micro batch size / GPU</td><td>1</td></tr><tr><td>PPO mini-batch size</td><td>512</td></tr><tr><td rowspan="5">Optimization</td><td>Training batch size</td><td>512</td></tr><tr><td>Optimizer</td><td>Adam</td></tr><tr><td>Learning rate</td><td> $4 \times 10^{-6}$ </td></tr><tr><td>LR schedule</td><td>Constant</td></tr><tr><td>Warm-up steps</td><td>0</td></tr><tr><td rowspan="3">Sequence</td><td>Sequence length</td><td>16384</td></tr><tr><td>Max prompt length</td><td>8192</td></tr><tr><td>Max response length</td><td>8192</td></tr><tr><td rowspan="6">RL Algorithm</td><td>Advantage estimator</td><td>IcePop</td></tr><tr><td>Imp. ratio cap range</td><td>[0.2, 5.0]</td></tr><tr><td>Use KL in reward</td><td>False</td></tr><tr><td>Use KL loss</td><td>True</td></tr><tr><td>KL loss coefficient</td><td>0.001</td></tr><tr><td>Entropy coefficient</td><td>0.0</td></tr><tr><td rowspan="4">Rollout</td><td>Samples per prompt (n)</td><td>16</td></tr><tr><td>Temperature</td><td>1.0</td></tr><tr><td>Top-p</td><td>1.0</td></tr><tr><td>Top-k</td><td>-1</td></tr><tr><td>Data</td><td>Training data size</td><td>50K</td></tr><tr><td rowspan="6">Backend</td><td>Inference backend</td><td>vLLM</td></tr><tr><td>Training backend</td><td>FSDP</td></tr><tr><td>Param offload</td><td>True</td></tr><tr><td>Optimizer offload</td><td>True</td></tr><tr><td>Model dtype</td><td>bfloat16</td></tr><tr><td>Rollout dtype</td><td>bfloat16</td></tr></table>

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Text Spotting Reward

Inputs: rollout response response, reference answer ref_answer, IoU threshold τ (default 0.5).
Output: spotting reward R ∈ [0, 1].

1: function SPOTTINGREWARD(response, ref_answer, τ)
2:  $B_{p} \leftarrow PARSEBOXES(response)$,  $B_{g} \leftarrow PARSEBOXES(ref\_answer)$  ▷ format-aware box parsing
3:  $M \leftarrow \emptyset$; S ← 0; c ← 0 ▷ matched GT set, total pair reward, counter
4: for all  $b_{p} \in B_{p}$  do
5:  $b_{g}^{*} \leftarrow \arg\max_{b_{g} \in B_{g} \setminus M} IOU(b_{p}, b_{g})$ 
6: if  $b_{g}^{*}$  exists and  $IOU(b_{p}, b_{g}^{*}) \geq \tau$  then
7:  $t_{p} \leftarrow \text{NORM}(b_{p}.text)$,  $t_{g} \leftarrow \text{NORM}(b_{g}^{*}.text)$  ▷ text normalization
8:  $s \leftarrow 1 - \frac{\text{EditDist}(t_{p}, t_{g})}{\max(|t_{p}|, |t_{g}|)}$  ▷ Eq. (13): matched pair
9:  $M \leftarrow M \cup \{b_{g}^{*}\}$ 
10: else
11:  $s \leftarrow 0$  ▷ unmatched prediction: compared against empty text
12: end if
13:  $S \leftarrow S + s$; c ← c + 1
14: end for
15: for all  $b_{g} \in B_{g} \setminus M$  do
16:  $S \leftarrow S + 0$; c ← c + 1 ▷ unmatched GT box: s = 0
17: end for
18:  $R \leftarrow S/(c + \epsilon)$  ▷ mean pair-level reward
19: return CLAMP(R, 0, 1)
20: end function
</div>

### D.2 RL Reward Design

In this subsection, we provide a detailed description of the reward design used in the reinforcement learning (RL) training of HunyuanOCR-1.5, serving as a supplement to §5.3 in the main text. We first describe the overall reward computation flow, and then detail the reward for each task type.

Given a prompt p and a rollout response r, the reward is computed as soon as r is generated, rather than waiting until all rollouts have finished, which substantially improves training efficiency. We first apply the degeneration-suppression reward described in §5.3.4: an overlong or repetitive response is penalized immediately and does not enter the subsequent stages, which removes redundant computation for degenerate rollouts. The remaining responses are then routed by task type, and the corresponding task-specific reward is computed for each of them. The following paragraphs describe the reward of each task in detail.

Spotting. Text spotting requires joint bounding-box localization and text recognition. We first detect the format of the response, supporting both the new JSON output format introduced in HunyuanOCR-1.5 and the original HunyuanOCR format, and then extract the predicted boxes $B_{p}$ and the ground-truth boxes $B_{g}$ accordingly. Each predicted box $b_{p} \in B_{p}$ is assigned to a ground-truth box $b_{g} \in B_{g}$ by maximizing the Intersection over Union (IoU). For a matched pair with texts $t_{p}$ and $t_{g}$ (obtained by applying a shared text-normalization step to $b_{p}$ and $b_{g}$ ), the pair-level reward is computed as

$$
s = 1 - \frac {\mathrm{EditDist} (t _ {p} , t _ {g})}{\max (| t _ {p} | , | t _ {g} |)}.\tag{13}
$$

Any unmatched prediction or ground-truth box is scored against an empty string, contributing s = 0 (equivalently, a normalized distance of 1) to the average. The final reward is the mean pair-level score across all evaluated pairs, providing a balanced measure of both localization and recognition accuracy. The full procedure of text spotting reward computation is summarized in Alg. 1.

Parsing. For document parsing, the output may simultaneously contain plain text, tables, and charts, whose correctness is not well captured by a single text-level metric. Following §5.3.2, we parse the response and the reference into a plain-text part and a set of special elements, score the plain text with a normalized edit-distance reward and each special element (table or chart) with its element-specific reward, and combine them into the structure-aware parsing reward of Eq. (8). The overall procedure is summarized in Alg. 2.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Structure-Aware Parsing Reward
Inputs: rollout response response, reference answer ref_answer, weights $\lambda_1, \lambda_2$.
Output: parsing reward $R_{\text{parse}}$.
1: function PARSINGREWARD(response, ref_answer, $\lambda_1, \lambda_2$)
2: $(u_p, \mathcal{E}_p) \leftarrow \text{SPLIT}(\text{response}), (u_g, \mathcal{E}_g) \leftarrow \text{SPLIT}(\text{ref\_answer})$ ▷ plain text u, special elements $\mathcal{E}$
3: $R_{\text{text}} \leftarrow 1 - \text{NORMEDITDIST}(u_p, u_g)$ ▷ plain-text reward
4: $\{(e_j^p, e_j^g)\}_{j=1}^M \leftarrow \text{PAIRELEMENTS}(\mathcal{E}_p, \mathcal{E}_g)$ ▷ align pred/GT elements in order; missing side → empty
5: $S \leftarrow 0$
6: for $j = 1, \ldots, M$ do
7: if $e_j^g$ is a table then
8: $R_{\text{elem}} \leftarrow 0.5 R_{\text{content}}(e_j^p, e_j^g) + 0.5 R_{\text{struct}}(e_j^p, e_j^g)$ ▷ destylized content + 1D-probe structure
9: else ▷ $e_j^g$ is a chart
10: $R_{\text{elem}} \leftarrow \text{SCRM\_MAP}(e_j^p, e_j^g)$ ▷ CSV conversion + order-invariant matching
11: end if
12: $S \leftarrow S + R_{\text{elem}}$
13: end for
14: $R_{\text{parse}} \leftarrow \lambda_1 R_{\text{text}} + \lambda_2 \frac{S}{M}$ ▷ Eq. (8)
15: return $R_{\text{parse}}$
16: end function
</div>

Visual question answering. For visual question answering, the reward is a binary consistency judgment produced by an LLM-as-a-judge, which decides whether the model answer is semantically consistent with the reference answer and assigns 1 or 0 accordingly. The judging prompt is given in the box below.

```markdown
Judging prompt for visual question answering

# Task Description
You are given a question and two candidate answers: the [Standard Answer] and the [Model Answer]. Your goal is to determine whether the two are consistent in their core semantics.

# Procedure
1. Extract the core information. From each answer, extract the key content that directly addresses the question. Ignore irrelevant pleasantries, prefixes, and summary statements.
2. Judge consistency.
• Semantic consistency (default criterion): the core information of the two answers should convey the same meaning. Differences in wording, order, and level of detail are allowed, provided they do not alter the meaning, omit key information, or cause misunderstanding.
• Character-level consistency (strict criterion): when the question requires exact transcription (e.g., “What is the text in the image?”), the two answers must match exactly in characters and important punctuation.
3. Output.
• Reasoning: briefly explain in one sentence why the answers are judged “consistent” or “inconsistent”.
• Judgement: output Judgement: 1 if consistent, otherwise Judgement: 0.
[Question]: {question}
[Standard Answer]: {gt}
[Model Answer]: {answer}
```

Translation. For text-image translation, the reward is a soft score in $[0, 5]$ produced by an LLM-as-a-judge, which rates the model translation against the reference along semantic accuracy, fluency, cultural adequacy, and terminology consistency. The score is then normalized to $[0, 1]$. The judging prompt is given below.

## Judging prompt for text-image translation

You are given a target language, a source text (which may contain multiple source languages), a reference translation, and the scoring criteria and rubric (0–5 points). Following the format of the scoring example and referring to the reference translation, score the model translation. Output only “Reasoning” and “Final score”, and nothing else.

## Scoring criteria

1. Semantic accuracy: faithfully conveys the meaning of the source.

2. Fluency: reads naturally in the target language.

3. Cultural adequacy: wording is appropriate for the target-language culture.

4. Terminology consistency: technical terms and widely recognized names are preserved correctly.

Scoring rubric (0–5 points). Score strictly, with higher scores for higher-quality translations. Semantic accuracy is fundamental: other dimensions cannot exceed the semantic-accuracy score. Use the reference translation as an anchor: on par with the reference may receive 4; exceeding it may receive 4.0–5.0. If the model answer contains image descriptions, format changes, or a restatement of the source, ignore them and evaluate only the extracted translation. Numbers and LaTeX formulas need not be translated.

\- Very poor (0): severe errors unrelated to the source, or harmful content (e.g., large-scale missing content or incomprehensible output).

\- Poor (1): no severe errors and essentially harmless, but low quality on key dimensions (e.g., wrong key-term translation, many missing or mistranslated key contents, or hard to understand).

\- Fair (2): basically meets the requirements with minor errors, such as a few wrong non-technical words, errors in less-known names, or slight loss of non-essential content.

\- Good (3): good on all dimensions, fluent and accurate, faithfully conveying the source meaning with context-appropriate wording.

\- Very good (4.0–5.0): high accuracy and fluency, fully conforming to target-language usage, with proper cultural adaptation and near-perfect performance on all dimensions.

```textproto
Question: {question}
Target language: {reference}
Source text: {text}
Reference translation: {gt}
Model translation: {answer}
```

Repeated fragment detection. As part of the degeneration-suppression reward, we detect tail repetition in the response: a short unit of length at most max\_unit that repeats at least min\_repeats times consecutively at the end of the sequence. Only the tail is inspected to keep the cost low, which makes the check suitable for frequent calls during generation. A response flagged by this detector receives a reward of zero. The procedure is summarized in Alg. 3.

### D.3 RL Dynamics

In this subsection, we discuss the training dynamics observed during the early-stage RL experiments, and how these observations motivated the adjustments that led to our final training configuration. The dynamics of each main training runs are provided in Fig. D.1. The horizontal axis denotes the training iteration, and the vertical axis of each panel reports a different training metric. Among the four runs, Exp A to Exp C are exploratory experiments, while Exp D is the finalized training configuration. Their configurations are summarized in Tab. D.2, where each experiment is described by its difference from the previous one.

Table D.2: Configuration of the exploratory RL experiments. Each row lists the change relative to the previous experiment; unlisted settings are inherited.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Exp Configuration / difference from the previous experiment
Exp A Baseline from HunyuanOCR: bs = 256, lr = 1 × 10$^{-6}$, kl_coef = 0, n = 8
Exp B lr = 1 × 10$^{-5}$
Exp C lr = 4 × 10$^{-6}$, kl_coef = 0.001, n = 16, updated training data
Exp D bs = 512, rollout-based sampling and filtering of the training data
</div>

We start from the RL training configuration of HunyuanOCR [28] and design Exp A, shown as the red curves in Fig. D.1. For the HunyuanOCR-1.5 SFT model, both kl\_loss and rewards/mean stay almost flat throughout training, indicating that the model barely improves under this configuration. To understand this behavior, we further compare the model weights before and after training in terms of their change ratio and similarity, and find that the weights change only marginally. This suggests that the model is effectively stuck, which motivates us to study the effect of a larger learning rate.

```txt
Algorithm 3 Tail Repetition Detection

Inputs: text text, minimum repeats min_repeats (default 8), maximum unit length max_unit (default 256).
Output: boolean flag indicating tail repetition.

1: function HASTAILREPETITION(text, min_repeats, max_unit)
2:    n ← |text|
3:    if n < 2 · min_repeats then
4:    return FALSE
5:    end if
6:    upper ← min(max_unit, {n/min_repeats})
7:    for ℓ = 1, ..., upper do
8:    unit ← text[n - ℓ : n] ▷ candidate repeating unit at the tail
9:    if unit is empty or whitespace-only then
10:    continue
11:    end if
12:    ok ← TRUE
13:    for k = 2, ..., min_repeats do
14:    if text[n - ℓk : n - ℓ(k - 1)] ≠ unit then
15:    ok ← FALSE; break
16:    end if
17:    end for
18:    if ok then
19:    return TRUE ▷ a short unit repeats ≥ min_repeats times at the tail
20:    end if
21:    end for
22:    return FALSE
23: end function
```

![](images/5271e0d6f36ca44c18eeed8823081c04ee3da00d59653b5ef1901775fab04523.webp)  
Figure D.1: Training dynamics of the exploratory RL experiments for HunyuanOCR-1.5. Each panel reports a different training metric: reward (critic/rewards/mean), train-inference mismatch (actor/rollout\_vs\_train/probs\_diff/mean), policy entropy (actor/entropy), KL loss (actor/kl\_loss), gradient norm (actor/grad\_norm), and response length (response\_length/mean). Exp A–C are exploratory runs, while Exp D is the finalized training configuration.

Table D.3: Task-wise performance improvements from RL training. We compare the SFT checkpoint with the final RL model of HunyuanOCR-1.5 across five representative benchmarks.

<table><tr><td>Stage</td><td>OmniDocBench v1.6</td><td>Spotting</td><td>Chronicles-OCR</td><td>ChartArena</td><td>Video Subtitle</td></tr><tr><td>SFT</td><td>92.92</td><td>70.1</td><td>0.50 / 0.73</td><td>47.1 / 62.2</td><td>92.4</td></tr><tr><td>RL</td><td>94.74</td><td>71.4</td><td>0.54 / 0.79</td><td>48.9 / 64.1</td><td>93.1</td></tr><tr><td> $\Delta$ </td><td>+1.82</td><td>+1.3</td><td>+0.04 / +0.06</td><td>+1.8 / +1.9</td><td>+0.7</td></tr></table>

We then design Exp B, raising the learning rate to $1 \times 10^{-5}$ while keeping other settings unchanged. As shown by the blue curves, rewards/mean is consistently higher than in Exp A, indicating more effective optimization. However, kl\_loss grows substantially, and the train–inference mismatch metric probs\_diff/mean rises, indicating that training stability degrades. This instability is itself a problem that needs to be addressed.

To improve stability, we design Exp C, lowering the learning rate to $4 \times 10^{-6}$ and adding a KL loss together with a larger sample count n to regularize the updates. Note that this step also updates the training data, so rewards/mean is not directly comparable with the earlier experiments. As shown by the green curves, probs\_diff/mean remains stable, entropy decreases steadily, and kl\_loss rises smoothly and settles at a reasonable level, indicating improved training stability. Nevertheless, rewards/mean shows no clear gain, so the training effectiveness is still unsatisfactory and calls for further refinement.

Finally, we design Exp D, replacing the training data with the data obtained by the sampling-and-filtering strategy described in the main text and enlarging the batch size to 512. As shown by the orange curves, rewards/mean improves substantially, indicating clearly more effective training, while kl\_loss and probs\_diff/mean remain stable and vary more smoothly than in Exp C, indicating better stability as well. Based on these observations, we adopt this configuration as our final RL setup, which realizes the balance between effectiveness and stability targeted in §D.1.

### D.4 Task-wise Performance Improvements

Benefiting from the effective and stable RL training described above, HunyuanOCR-1.5 achieves consistent improvements over SFT checkpoint across a broad range of tasks. As shown in Tab. D.3, the RL stage improves the model on end-to-end document parsing, text spotting, ancient-script recognition, structured chart parsing, and video subtitle extraction, covering both core OCR abilities and boundary capabilities. These gains show that the reward system described in §D.2 provides useful and discriminative signals across task types, and that the training configuration converges toward a well-balanced improvement rather than favoring any single task.

## E Qualitative Examples

In this section, we present a set of qualitative examples to illustrate the newly supported capabilities and characteristic scenarios of HunyuanOCR-1.5.

![](images/e9631bd52679019aaad2b611a487f8cdc8ece5fc99e478a61b156e420edb8f6a.webp)  
Figure E.1: Qualitative example on Chronicles-OCR [4]. HunyuanOCR-1.5 is able to handle the historical forms of Chinese characters, historical documents, and ancient-script images.

![](images/5dae6bfbb4920404ed7a06d02739dc95f74f112f84fbc2c6a2d9dcea675cc499.webp)  
Figure E.2: Qualitative example on Chronicles-OCR [4]. HunyuanOCR-1.5 is able to handle the historical forms of Chinese characters, historical documents, and ancient-script images.

## Input Image

![](images/869fbc8da61183b45cd1b4722a377be561a09661acefd80114764c672ff53542.webp)

## HunyuanOCR-1.5 Output

\- markdown
- dislike
- disadvantage
- advantage
- dissatisfaction
- satisfy
- dispassionate
- passion
- passionate
- disproportionate
- proportion
- proportionate
- disorder
- order
- ordinary
- extraordinary
- coordination
- chaos
- discourage
- courageous
- disappear
- appear
- apparent
- missing
- vanish
- vanity
- appoint
- appointment

## Input Image

![](images/ba5315aa47d4c2932f46b9cc51305515616b0ad0bea2da25125d128243bf6575.webp)

## HunyuanOCR-1.5 Output

... markdown
- Artificial Intelligence
- AI Technologics
  - Machine Learning
    - Supervised Learning
    - Regression
    - Classification
  - Unsupervised Learning
    - Clustering
    - Association Rules
    - Reinforcement Learning
- Natural Language Processing (NLP)
  - Sentiment Analysis
    - Polarity Analysis
    - Emotion Analysis
    - Part-of-Speech Tagging
- Named Entity Recognition
- AI Applications
  - Computer Vision
    - Object Recognition
    - Image Segmentation
  - Robotics
    - Navigation
    - Manipulation
    - Speech Recognition
    - Speaker Verification
    - Speech Synthesis

## Input Image

![](images/1be0163616aae384190372f9423432062b70bf290f6a34aeabc6128eef610df2.webp)

## HunyuanOCR-1.5 Output

\- 侵权责任与权利界限
- 权利保障于有据
- 法律保护
- 侵权责任承担方式
- 人身健康
- 人身损害
- 财产权
- 法律时效：三年
- 缓慢责任
- 过错责任
- ① 民事主体的合法权益受到了损
- ② 行为人主观上存在过错
- ③ 因案关系
- 过错限定责任
- 无过错是法律责任
- 意义
- 权利行使注册界限
- 权利含义
- 民事主体行使民事权利的要求
- 异限
- ④ 经营
- ⑤ 新闻
- ⑥ 至有权
- 相照关系
- 必要性
- 实质
- 法律规定
- 意义
- 如何处理 ① ② ③ ④ 正当界限

## Input Image

![](images/d396fe301bc7a025ad67f206293613dd137d19ea9809a62a2b2ae9bd43019746.webp)  
Figure E.3: Qualitative example on ChartArena [5]. HunyuanOCR-1.5 is able to parse charts across diverse chart families, visual scenarios, and languages.

## HunyuanOCR-1.5 Output

| | 软件业务收入（亿元） | 增速 |
| --- | --- | --- |
| 2011 | 18849 | 38.7 |
| 2012 | 24794 | 31.5 |
| 2013 | 30587 | 23.4 |
| 2014 | 37026 | 21.1 |
| 2015 | 42848 | 15.7 |
| 2016 | 48232 | 13.1 |
| 2017(快报) | 55037 | 13.9 |

![](images/df9e1f6e2567b6db7be108ede8c93a6222e739bb5b0213af7803fe598139ae5a.webp)

![](images/1cddb039433eeae4627bbbcffcda607ecb2c78afc93285ded547da528664ebeb.webp)  
Input Image

![](images/0a853285651262f0386d2840e30dc9a6844f59aab38c16f4125fc8dd5e62a305.webp)

## Input Image

![](images/41c7260338167ee4a7f6e5771d53dc3c007404d537a9239de83767cd1a25fe99.webp)

Input Image  
![](images/50a450e57122d80a5f14f160879704c397c8c4de1d83d3b3200b611ac69bd237.webp)  
Figure E.4: Qualitative example on ChartArena [5]. HunyuanOCR-1.5 is able to parse charts across diverse chart families, visual scenarios, and languages.

## HunyuanOCR-1.5 Output

| 1 | 21.8 | 20.2 | 16.6 |

| 2 | 17.9 | 20.9 | 23.7 |

| 3 | 21.2 | 28.6 | 21.8 |

| 4 | 22.5 | 31.1 | 20.1 |

## HunyuanOCR-1.5 Output

```typescript
| | 304 SS-Weight (lb) | AISI 1045-Weight (lb) | AISI 4340-Weight (lb) | AISI 4140-Weight (lb) | A2 Tool-Weight (lb) |
| --- | --- | --- | --- | --- |
| 1 | 5 | 10 | 22.5 | 13.7 | 34.9 |
| 2 | 11 | 11.4 | 19.6 | 5.5 | 29.1 |
| 3 | 13.8 | 21.2 | 12.5 | 3.8 | 29.1 |
| 4 | 13.8 | 21.2 | 15.1 | 12.8 | 5.5 |
| 5 | 9.4 | 5 | 5 | 12 | 5.5 |
| 6 | 20.8 | 4.5 | 3.8 | 12 | 5.5 |
| 7 | 9.4 | 5.5 | 15.1 | 21.3 | 5.5 |
| 8 | 9.4 | 7.5 | 6 | 19.7 | 3.5 |
| 9 | 9.4 | 7.5 | 20.5 | 5.5 | 4 |
| 10 | 11.8 | 7.5 | 9.4 | 5.5 | 3.5 |
| 11 | 11.8 | 9.5 | 9.5 | 7.5 | 3.5 |
| 12 | 2.8 | 7.5 | 13.2 | 7.5 | 4 |
| 13 | 11.8 | 7.5 | 8.5 | 26.7 | 4.5 |
| 14 | 11.8 | 7.5 | 13.2 | 26.7 | 4.5 |
| 15 | 10.8 | 7.5 | 12 | 4.5 | 4.5 |
| 16 | 10.8 | 7.5 | 21 | 4.5 | 4.5 |
| 17 | 19 | 7.5 | 7.5 | 4.5 | 4.5 |
| 18 | 22.2 | 7.5 | 7.5 | 4.5 | 4.5 |
| 19 | 13 | 7.5 | 3.5 | 5.8 | 4.5 |
| 20 | 12.8 | 7.5 | 7.8 | 6.5 | 4.5
```

## HunyuanOCR-1.5 Output

### 近一年广州商品住宅供求量变化

| 24.05 | 40 | 56 | 37030 |

24.07 | 35 | 67 | 33945

| 24.08 | 41 | 48 | 34569 |

## HunyuanOCR-1.5 Output

<table><tr><td>序号</td><td>检验项目</td><td>检验要求</td><td>检验方法</td></tr><tr><td>1</td><td>电器、连接电缆和二次回路绝缘电阻</td><td>不应小于 $1M\Omega$;潮湿场所不宜小于 $0.5M\Omega$ </td><td>用兆欧表测量</td></tr><tr><td>2</td><td>脱扣器整定值</td><td>应按使用要求进行整定,整定值误差不得超过产品技术文件的规定</td><td rowspan="4">用仪表测量</td></tr><tr><td>3</td><td>检查低压电器的动作情况</td><td>采用电动机操作的电器,电压在额定值85%~110%范围内可可靠工作</td></tr><tr><td>4</td><td>运行电压下的电导电流</td><td>应符合产品技术文件的规定</td></tr><tr><td>5</td><td>电阻器和变阻器的直流电阻值</td><td>应符合产品技术文件的规定</td></tr></table>

<table><tr><td>序号</td><td>检验项目</td><td>检验要求</td><td>检验方法</td></tr><tr><td> </td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td>电子</td><td}>

## Input Image

<table><tr><td></td><td>2013</td><td>2014</td><td>2015</td><td>2016E</td><td>2017E</td><td>2018E</td></tr><tr><td colspan="7">每股指标</td></tr><tr><td>每股收益</td><td>0.251</td><td>0.150</td><td>0.097</td><td>0.125</td><td>0.198</td><td>0.246</td></tr><tr><td>每股净资产</td><td>4.011</td><td>4.143</td><td>4.391</td><td>4.534</td><td>4.749</td><td>5.016</td></tr><tr><td>每股经营现金净流</td><td>-0.584</td><td>0.168</td><td>0.319</td><td>-0.361</td><td>0.342</td><td>0.430</td></tr><tr><td>每股股利</td><td>0.000</td><td>0.100</td><td>0.000</td><td>0.000</td><td>0.000</td><td>0.000</td></tr><tr><td colspan="7">回报率</td></tr><tr><td>净资产收益率</td><td>6.27%</td><td>3.61%</td><td>2.22%</td><td>3.01%</td><td>4.53%</td><td>5.34%</td></tr><tr><td>总资产收益率</td><td>2.23%</td><td>1.21%</td><td>0.79%</td><td>1.19%</td><td>1.80%</td><td>2.17%</td></tr><tr><td>投入资本收益率</td><td>2.61%</td><td>2.53%</td><td>1.78%</td><td>2.04%</td><td>2.93%</td><td>3.46%</td></tr><tr><td colspan="7">增长率</td></tr><tr><td>主营业务收入增长率</td><td>-14.68%</td><td>2.08%</td><td>-11.25%</td><td>-4.41%</td><td>14.26%</td><td>10.64%</td></tr><tr><td>EBIT增长率</td><td>-55.50%</td><td>7.64%</td><td>-43.22%</td><td>14.23%</td><td>44.90%</td><td>19.80%</td></tr><tr><td>净利润增长率</td><td>-28.74%</td><td>-40.46%</td><td>-34.93%</td><td>40.08%</td><td>57.70%</td><td>24.44%</td></tr><tr><td>总资产增长率</td><td>-6.07%</td><td>9.49%</td><td>-0.43%</td><td>-6.31%</td><td>4.05%</td><td>3.08%</td></tr><tr><td colspan="7">资产管理能力</td></tr><tr><td>应收账款周转天数</td><td>58.3</td><td>63.9</td><td>72.0</td><td>70.0</td><td>70.0</td><td>70.0</td></tr><tr><td>存货周转天数</td><td>67.7</td><td>72.8</td><td>73.3</td><td>73.0</td><td>78.0</td><td>80.0</td></tr><tr><td>应付账款周转天数</td><td>106.1</td><td>98.4</td><td>95.2</td><td>95.0</td><td>95.0</td><td>95.0</td></tr><tr><td>固定资产周转天数</td><td>67.1</td><td>83.5</td><td>95.5</td><td>91.2</td><td>73.1</td><td>60.3</td></tr><tr><td colspan="7">偿债能力</td></tr><tr><td>净负债/股东权益</td><td>59.92%</td><td>82.69%</td><td>60.64%</td><td>70.85%</td><td>64.23%</td><td>55.61%</td></tr><tr><td>EBIT利息保障倍数</td><td>1.2</td><td>1.6</td><td>0.9</td><td>1.6</td><td>2.1</td><td>2.6</td></tr><tr><td>资产负债率</td><td>63.98%</td><td>66.04%</td><td>63.96%</td><td>60.41%</td><td>60.25%</td><td>59.27%</td></tr></table>

## HunyuanOCR-1.5 Output

<table><td>tr><td></td><td>2013</td><td>2014</td><td>2015</td><td>2016</td><td>2017</td><td>2018</td><td></tr><tr><td colspan="7">每股指标</td></tr><tr><td>每股收益</td><td>0.251</td><td>0.150</td><td>0.097</td><td>0.125</td><td>0.198</td><td>0.246</td><td></tr><tr><td>每股净资产</td><td>4.011</td><td>4.143</td><td>4.391</td><td>4.534</td><td>4.749</td><td>4.5016</td><td></tr><tr><td>每股经营现金净流</td><td>-0.584</td><td>0.168</td><td>0.319</td><td>-0.361</td><td>0.342</td><td>0.430</td><td>-0.36</td><td>每股股利</td><td>0.000</td><td>0.100</td><td>0.000</td><td>-0.000</td><td>0.000</td><td>-0.000</td><td>0.000</td><td>-0.000</td><td>0.000</td><td>-0.000</td><td>0.000</td><td>-0.000</td><td>-0.000</td><td>-0.000</td><td>-0.000</td><table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</table>
</html>

Figure E.5: Qualitative example on TableVerse-5K [71]. HunyuanOCR-1.5 is able to parse tables with diverse structures, styles, and content types.

Input Image

<table><tr><td>资产负债表(百万元)</td><td>2022A</td><td>2023A</td><td>2024E</td><td>2025E</td><td>2026E</td></tr><tr><td>流动资产</td><td>2893</td><td>2229</td><td>2768</td><td>3224</td><td>3695</td></tr><tr><td>现金</td><td>535</td><td>362</td><td>455</td><td>595</td><td>721</td></tr><tr><td>应收票据及应收账款</td><td>451</td><td>484</td><td>690</td><td>848</td><td>1014</td></tr><tr><td>其他应收款</td><td>8</td><td>6</td><td>11</td><td>11</td><td>16</td></tr><tr><td>预付账款</td><td>8</td><td>48</td><td>22</td><td>70</td><td>41</td></tr><tr><td>存货</td><td>508</td><td>484</td><td>746</td><td>855</td><td>1058</td></tr><tr><td>其他流动资产</td><td>1384</td><td>845</td><td>845</td><td>845</td><td>845</td></tr><tr><td>非流动资产</td><td>4731</td><td>5492</td><td>5956</td><td>6814</td><td>7516</td></tr><tr><td>长期投资</td><td>0</td><td>0</td><td>0</td><td>0</td><td>0</td></tr><tr><td>固定资产</td><td>2461</td><td>3798</td><td>4260</td><td>4996</td><td>5595</td></tr><tr><td>无形资产</td><td>135</td><td>137</td><td>150</td><td>165</td><td>174</td></tr><tr><td>其他非流动资产</td><td>2135</td><td>1557</td><td>1546</td><td>1653</td><td>1747</td></tr><tr><td>资产总计</td><td>7625</td><td>7722</td><td>8724</td><td>10038</td><td>11210</td></tr><tr><td>流动负债</td><td>1216</td><td>1422</td><td>2344</td><td>3420</td><td>4201</td></tr><tr><td>短期借款</td><td>184</td><td>116</td><td>520</td><td>1276</td><td>1696</td></tr><tr><td>应付票据及应付账款</td><td>883</td><td>926</td><td>1317</td><td>1601</td><td>1885</td></tr><tr><td>其他流动负债</td><td>148</td><td>380</td><td>506</td><td>543</td><td>620</td></tr><tr><td>非流动负债</td><td>2177</td><td>1905</td><td>1638</td><td>1457</td><td>1224</td></tr><tr><td>长期借款</td><td>2058</td><td>1771</td><td>1505</td><td>1324</td><td>1091</td></tr><tr><td>其他非流动负债</td><td>119</td><td>134</td><td>134</td><td>134</td><td>134</td></tr><tr><td>负债合计</td><td>3393</td><td>3326</td><td>3982</td><td>4877</td><td>5425</td></tr><tr><td>少数股东权益</td><td>652</td><td>637</td><td>629</td><td>614</td><td>590</td></tr><tr><td>股本</td><td>737</td><td>736</td><td>736</td><td>736</td><td>736</td></tr><tr><td>资本公积</td><td>995</td><td>1006</td><td>1006</td><td>1006</td><td>1006</td></tr><tr><td>留存收益</td><td>1577</td><td>1726</td><td>2056</td><td>2519</td><td>3147</td></tr><tr><td>归属母公司股东权益</td><td>3580</td><td>3759</td><td>4114</td><td>4546</td><td>5195</td></tr><tr><td>负债和股东权益</td><td>7625</td><td>7722</td><td>8724</td><td>10038</td><td>11210</td></tr></table>

Input Image

<table><tr><td>Np</td><td>0</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>6</td><td>7</td><td>8</td><td>9</td></tr><tr><td>0</td><td>—</td><td>8.686</td><td>17.372</td><td>26.058</td><td>34.744</td><td>43.430</td><td>52.116</td><td>60.802</td><td>69.488</td><td>78.174</td></tr><tr><td>10</td><td>86.860</td><td>95.546</td><td>104.232</td><td>112.918</td><td>121.604</td><td>130.290</td><td>138.976</td><td>147.662</td><td>156.348</td><td>165.034</td></tr><tr><td>20</td><td>173.720</td><td>182.406</td><td>191.092</td><td>199.778</td><td>208.464</td><td>217.150</td><td>225.836</td><td>234.522</td><td>243.208</td><td>251.894</td></tr><tr><td>30</td><td>260.580</td><td>269.266</td><td>277.952</td><td>286.638</td><td>295.324</td><td>304.010</td><td>312.696</td><td>321.382</td><td>330.068</td><td>338.754</td></tr><tr><td>40</td><td>347.440</td><td>356.126</td><td>364.812</td><td>373.498</td><td>382.184</td><td>390.870</td><td>399.556</td><td>408.242</td><td>416.928</td><td>425.614</td></tr><tr><td>50</td><td>434.300</td><td>442.986</td><td>451.672</td><td>460.358</td><td>469.044</td><td>477.730</td><td>486.416</td><td>495.102</td><td>503.788</td><td>512.474</td></tr><tr><td>60</td><td>521.160</td><td>529.846</td><td>538.532</td><td>547.218</td><td>555.904</td><td>564.590</td><td>573.276</td><td>581.962</td><td>590.648</td><td>599.334</td></tr><tr><td>70</td><td>608.020</td><td>616.706</td><td>625.392</td><td>634.078</td><td>642.764</td><td>651.450</td><td>660.136</td><td>668.822</td><td>677.508</td><td>686.194</td></tr><tr><td>80</td><td>694.880</td><td>703.566</td><td>712.252</td><td>720.938</td><td>729.624</td><td>738.310</td><td>746.996</td><td>755.682</td><td>764.368</td><td>773.054</td></tr><tr><td>90</td><td>781.740</td><td>790.426</td><td>799.112</td><td>807.798</td><td>816.484</td><td>825.170</td><td>833.856</td><td>842.542</td><td>851.228</td><td>859.914</td></tr></table>

Figure E.6: Qualitative example on TableVerse-5K [71]. HunyuanOCR-1.5 is able to parse tables with diverse structures, styles, and content types.

## HunyuanOCR-1.5 Output

<table tr tr+dtd-资产负值表(百万元)/td+dtd-2022A /td+dtd-2023A/td/dtd+td2024E /td/dtd+td2025E /td/dtd+td2026E /td/-tr/tr tr +td-动资产
td/dtd+2893 /td/dtd-2229 /td/dtd-2768 /td/dtd-3224 /td/dtd-3695 /td/-tr/tr tr +td-现金
td/dtd+535 /td/dtd-362 /td/dtd-455 /td/dtd-595 /td/dtd+721 /td/-tr/tr tr +td-应收票据及应收账款
td/dtd+451 /td/dtd-484 /td/dtd-690 /td/dtd-848 /td/dtd-1014 /td/-tr/tr tr +td-其他应收款
td/dtd+8 /td-d6 -td-d11 /td-d6-11 /td-d6-16 /td/-tr/tr tr +td-预付账款
td/dtd+8 /td-d8 -td-d48 /td-d3 -d22 /td-d70 /td-d6-41 /td/-tr/tr tr +td-存货
td/dtd+508 /td/dtd-484 /td-d746 /td-d855 /td/dtd-1058 /td/-tr/tr tr +td-其他流动资产
td/dtd+1384 /td/dt-845 /td-d845 /td-d845 /td-d845 /td/-tr/tr tr +td-劳动资产
td/dtd+4731 /td-dt-5492 /td-d956 /td-d6814 /td-d7516 /td/-tr/tr tr +td-长期投资
td/dt+0 /td-dt-0 /td-dt-0 /td-dt-0 /td-dt-0 /tr -tr/tr t +td-固定资产
td/dt+2461 /td-dt-3798 /td-dt-4260 /td-d4996 /td-d595 /tr -tr/tr tr +td-无形资产
td/dt+135 /td-dt-1374 /td-dt-150 /td-dt-165 /tr-dd-174 /tr -tr/tr tr +td-其他非流动资产
td/dt+2135 /td-dt-1557 /td-dt-1546 /td-ds1653 /tr-dd-1747 /tr -tr/tr tr +table资产总计
td/dt+7625 /tr-dt-7722 /tr-ds8724 /tr-ds10038 /tr-ds11210 /tr-ds11201 /tr -tr/tr t +ds-流动负债
td/dt+2126 /tr-dt-1422 /tr-ds2344 /tr-ds3420 /tr-ds34201 /tr-ds34201 /tr -tr/tr t +ds-短期借款
td/dt+184 /tr-ds116 /tr-ds520 /tr-ds1276 /tr-ds1696 -tr -tr/tr tr +ds-应付票据及应付账款
td/dt+883 /tr-ds926 /tr-ds1317 /tr-ds1601 /tr-ds1885 -tr -tr/tr t +ds-其他流动负债
td/dt+148 /tr-ds380 /tr-ds506 /tr-ds543 /tr-ds620 -tr -tr/tr t -非流动负债
td/dt+2177 /tr-ds1905 /tr-ds1638 /tr-ds1457 /tr-ds1224 -tr -tr/tr t +ds-短期借款
td/dt+2058 /tr-ds1771 /tr-ds1505 /tr-ds1324 -tr -nd 1091 -tr -tr/tr t +rd-其他非流动负债
td/dt+119 /tr-ds134 /tr-ds134 -tr -nd 134 -tr -nd 134 -tr -tr/tr t +ds负债合计
td/dt+3393 /tr-ds3326 /tr-ds3982 /tr-ds4877 /tr-ds4525 -tr -tr/tr t +ds少数股东权益
td/dt+552 /tr-ds637 /tr-ds629 -tr -nd 6614 -tr -nd 590 -tr -tr/tr t +ds股本
td/dt+737 /tr-ds736 /tr-ds736 -tr -nd 736 -tr -nd 736 -tr -tr/tr t +ds资本公积
td/dt+9959 /tr-ds1006 /tr-ds1006 -tr -nd 1006 -tr -nd 1006 -tr -dr -tr-tr t +ds留存收益
td/dt+1577 /tr-ds1726 /tr-ds2056 -tr -nd 2519 -tr -nd 3147 -tr -dr-tr t +ds母公司股东权益
td/dt+3580 /tr-ds3759 -tr-ds4414 -tr -fd 4546 -tr -fd 5195 -tr -tf +ds负债和股东权益
td/dt+7625 /tr-ds7722 /tr-ds8724 -tr -nd 10038 -tr -nd 11210 / tr -tf +Tr +table

## HunyuanOCR-1.5 Output

<table><tr><td>Npx</td><td>0</td><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>6</td><td>7</td><td>8</td><td>9</td><td></td><td>10</td><td>11</td><td>12</td><td>13</td><td>14</td><td>15</td><td>16</td><td>17</td><td>18</td><td>19</td><td>20</td><td>21</td><td>22</td><td>23</td><td>24</td><td>25</td><td>26</td><td>27</td><td>28</td><td>29</td><td>30</td><td>31</td><td>32</td><td>33</td><td>34</td><td>35</td><td>36</td><td>37</td><td>38</td><td>39</td><td>40</td><td>41</td><td>42</td><td>43</td><td>44</td><td>45</td><td>46</td><td>47</td><td>48</td><td>49</td><td>50</td><td>51</td><td>52</td><td>53</td><td>54</td><td>55</td><td>56</td><td>57</td><td>58</td><td>59</td><td>60</td><td>61</td><td>62</td><td>63</td><td>64</td><td>65</td><td>66</td><td>67</td><td>68</td><td>69</td><td>70</td><td>71</td><td>72</td><td>73</td><td>74</td><td>75</td><td>76</td><td>77</td><td>78</td><td>79</td><td>80</td><td>81</td><td>82</td><td>83</td><td>84</td><td>85</td><td>86</td><td>87</td><td>88</td><td>89</td><td>90</td><td>91</td><td>92</td><td>93</td><td>94</td><td>95</td><td>96</td><td>97</td><td>98</td><td>99</td><td>100</td></tr></table></body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<body>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table>
<table
<table>
<table
<table>
<table
<table>
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
<table
