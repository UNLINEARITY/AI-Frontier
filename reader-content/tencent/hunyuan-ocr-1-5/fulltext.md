---
id: tencent:hunyuan-ocr-1-5
title: HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better
source_url: https://arxiv.org/abs/2607.04884v3
source_sha256: 648ba57d99b740851cdb0bb2b29a0ec8bd8e1b3428a5a536388cf7595fc49f4a
arxiv_id: 2607.04884
arxiv_version: v3
arxiv_eprint_sha256: d8d8f8e0824f5a2164ba5a5d5c2fde50265c5642d954cac0cb1746bc6a173835
arxiv_main_tex: main.tex
---
# HunyuanOCR-1.5: Making Lightweight OCR VLMs Faster and Better

**Gengluo Li**$^{1,\,$\ast$}$ **Xingyu Wan**$^{2,\,$\ast$}$ **Shangpin Peng**$^{2,\,$\ast$}$ **Weinong Wang**$^{2,\,$\ast$}$ **Hao Feng**$^{2,\,$\ast$}$\
**Yongkun Du**$^{2,\,$\ast$}$ **Binghong Wu**$^{2}$ **Zheng Ruan**$^{2}$ **Zhiqiong Lu**$^{2}$ **Liang Wu**$^{2}$ **Pengyuan Lyu**$^{2}$\
**Huawen Shen**$^{2}$ **Zibin Lin**$^{2}$ **Shijing Hu**$^{2}$ **Jieneng Yang**$^{2}$ **Hongbing Wen**$^{2}$ **Guanghua Yu**$^{2}$\
**Hong Liu**$^{2}$ **Bochao Wang**$^{2}$ **Can Ma**$^{1}$ **Han Hu**$^{2}$ **Chengquan Zhang**$^{2,\,\dagger,\,}$ **Yu Zhou**$^{3,\,}$\
$^{1}$Institute of Information Engineering, Chinese Academy of Sciences\
$^{2}$Large Language Model Department, Tencent $^{3}$Nankai University \
` ligengluo@iie.ac.cn zchengquan@gmail.com yzhou@nankai.edu.cn `

**Abstract**

We present HunyuanOCR-1.5, a lightweight and end-to-end OCR-specialized vision-language model. HunyuanOCR targets a broad range of text-centric visual tasks, unifying document parsing, text spotting, information extraction, text-image translation, and multi-image document understanding within a single end-to-end VLM. Building upon the validated lightweight architecture of HunyuanOCR-1.0, HunyuanOCR-1.5 does not redesign the model backbone, but instead performs a systematic upgrade around two goals: making the model faster and better. For efficiency, we adapt *DFlash* inference acceleration to OCR decoding, significantly reducing the decoding latency of long structured outputs such as dense documents, tables, and formulas while preserving the output distribution. Powered by *DFlash*, HunyuanOCR-1.5 achieves a **6.37$\times$** speedup in Transformer inference and a **2.14$\times$** speedup under vLLM, delivering the fastest inference speed among all lightweight OCR VLMs. For capability, we propose *Agentic Data Flow*, an agent-driven data construction system that transforms model weaknesses into executable data requirements and autonomously performs material search, quality verification, and data pipeline development. Through this framework, we significantly enhance the model’s long-tail capabilities across ancient-script OCR, fine-grained chart and table parsing, multi-image text-centric QA, low-resource multilingual parsing, and document hallucination evaluation. Crucially, HunyuanOCR-1.5 stands as **the top-tier end-to-end OCR solution** on OmniDocBench v1.6, paired with unrivaled inference efficiency and new performance milestones across the aforementioned long-tail domains. Combined with an upgraded pretraining and post-training recipe, HunyuanOCR-1.5 further extends the capability boundary of the model in high-resolution, long-context, and multi-task scenarios. We characterize these upgrades through a capability-oriented evaluation, and experiments show that HunyuanOCR-1.5 achieves both faster inference and broader OCR capability coverage while retaining the deployment advantages of a lightweight end-to-end model. We will release the model weights and training code to the community to promote the research, reproduction, and real-world application of OCR-specialized vision-language models.

|     |                                                 |
|:---:|:------------------------------------------------|
|     | <https://huggingface.co/tencent/HunyuanOCR>     |
|     | <https://github.com/Tencent-Hunyuan/HunyuanOCR> |

# 1 Introduction

Visual text serves as the most ubiquitous and dense carrier of human knowledge. For decades, Optical Character Recognition (OCR) \[116, 120\] has been the foundational technology for digitizing this information, traditionally functioning as a simple text transcription tool. However, as the demand for machine intelligence grows, this narrow definition is no longer sufficient. Modern applications require a comprehensive interface capable of supporting diverse text-centric visual tasks, ranging from document parsing \[69, 12, 7\] and information extraction to visual question answering \[67\], text-image translation \[15, 54\], and multi-image document understanding \[16, 53\].

To tackle these complex tasks, traditional cascaded pipelines relying on disjointed modules for detection, recognition, and downstream processing often struggle with error propagation and architectural redundancy. In contrast, the development of vision-language models (VLMs) \[32, 35, 34, 36, 38, 37, 83, 80, 79, 82, 49, 44, 63, 45, 46, 47, 48\] has paved the way for an elegant, end-to-end alternative. Driven by this trend, the community is developing OCR-specialized VLMs. These models are expected to tackle OCR as a unified visual-text understanding problem, where fine-grained perception, layout modeling, structured generation, and semantic reasoning are jointly performed within a single architecture.

However, most existing OCR-specialized VLMs are still primarily designed around document parsing, with the objective often restricted to converting a single page into structured outputs such as Markdown, HTML, or LaTeX. While document parsing is indeed one of the core OCR capabilities, the demands of real-world OCR go far beyond it, including text spotting in open scenarios, structured field extraction, question answering grounded in textual images, multilingual text-image translation, and reasoning across multiple pages or images. Fundamentally, a true OCR-specialized model should not be reduced to a mere document parser, but should be a unified end-to-end model covering diverse OCR tasks.

HunyuanOCR-1.0 \[41\] has validated the feasibility of this philosophy: a lightweight, end-to-end OCR-specialized VLM that achieves leading performance across document parsing, text spotting, information extraction, visual question answering, and text-image translation. It demonstrated the effectiveness of unifying OCR capabilities within a compact architecture and highlighted the crucial role of high-quality OCR data and task-oriented training strategies in building practical OCR systems. Building on this foundation, HunyuanOCR-1.5 does not pursue a redesign of the model architecture, but instead addresses a more deployment-oriented question: *on top of the validated HunyuanOCR framework, how can the model become faster and better*?

**Faster: DFlash-based inference acceleration.** End-to-end OCR is often accompanied by long autoregressive decoding \[4\]. In scenarios such as dense documents, tables, formulas, and long structured outputs, the decoding overhead becomes a major bottleneck in practical deployment \[61\]. To this end, HunyuanOCR-1.5 introduces a speculative decoding \[114, 22, 23, 24, 107\] framework based on DFlash \[108\] for inference acceleration: a lightweight block-diffusion \[6, 88, 27\] draft model drafts multiple candidate tokens in parallel, which are then verified by the target model in a single pass. While preserving the output distribution of the target model, this significantly improves decoding efficiency for long outputs, achieving a $6.37\times$ speedup with Transformers and a $2.14\times$ speedup with vLLM in our evaluation, making the model more practical in real-world deployment environments that demand both accuracy and speed. Beyond server-grade deployment with vLLM \[118\], HunyuanOCR-1.5 also supports PC-side inference through llama.cpp \[115\], enabling deployment on CPUs, consumer GPUs, and laptops.

**Better: Agentic data flow and refined training recipes.** Driven by comprehensive upgrades on both the data and training sides, HunyuanOCR-1.5 establishes itself as the **SOTA end-to-end OCR solution** on OmniDocBench v1.6. To achieve this capability boundary extension, we propose *Agentic Data Flow* on the data side, an agent-driven data-construction system that translates model weaknesses into executable data requirements \[3, 100, 57\]. Different from conventional pipelines that rely entirely on manually written scripts and manually collected materials, Agentic Data Flow allows agents to deeply participate in material search, tool-based verification, sample cleaning, and data pipeline development, and to iterate in a closed loop with algorithm engineers. In HunyuanOCR-1.5, this system is used for targeted data construction of long-tail capabilities such as low-resource OCR, ancient-script OCR \[12\], and multi-image QA \[16, 53\].

On the training side, we systematically upgrade the training recipe around capability boundary extension. In the pretraining stage, we revisit and re-plan Stage3 of HunyuanOCR-1.0, incorporating the new capability data produced by Agentic Data Flow, multi-image data, and historical OCR data, while increasing the maximum image resolution to 4K and extending the context window to 128K, so that the model can robustly adapt to high-resolution documents, long contexts, and multi-page or multi-image inputs. In the post-training stage, we refine the SFT data and introduce new high-quality training data and further explore RL across different OCR tasks to amplify the gains brought by reinforcement learning.

To systematically characterize the practical benefits of these upgrades, HunyuanOCR-1.5 is evaluated from a capability-oriented perspective rather than relying on a single benchmark. The evaluation covers both inherited and newly added capabilities, including end-to-end document parsing \[69\], text spotting, multilingual OCR, ancient-script recognition \[12\], text-image translation \[15, 54\], multi-image QA \[16, 53\], information extraction, and hallucination-related reliability. This evaluation perspective is aligned with the design goal of HunyuanOCR-1.5: extending HunyuanOCR into a faster and more comprehensive unified end-to-end OCR-specialized VLM. In addition, we plan to release all the model weights and training code of HunyuanOCR-1.5 to the community, providing infrastructure for reproducing, fine-tuning, and extending OCR-specialized VLMs, and further promoting research and applications in OCR perception, document understanding, and multi-task modeling.

The main contributions of this report are summarized as follows:

- We present **HunyuanOCR-1.5**, an upgraded lightweight end-to-end OCR-specialized VLM that further extends diverse OCR task capabilities on top of HunyuanOCR-1.0, and we plan to release the model weights and training code to support community reproduction, fine-tuning, and capability extension.

- We adapt **DFlash** to HunyuanOCR inference and support PC-side deployment through llama.cpp, significantly improving the decoding efficiency of long structured OCR outputs while enabling both server-grade and local OCR deployment.

- We propose **Agentic Data Flow** and systematically upgrade the training recipe: an agent-driven data system produces long-tail capability data such as low-resource OCR, ancient-script OCR, and multi-image QA; in pretraining, we re-plan Stage3 and extend to 4K resolution and a context of 128K; and in post-training, we improve the capability ceiling through high-quality SFT data and task-specific RL exploration.

# 2 Related Work

**General vision-language models.** Recent general VLMs have demonstrated strong multimodal perception and reasoning abilities and have shown promising OCR-related capabilities in diverse visual scenarios. Representative models, such as GPT-4o \[32\], Gemini \[35, 34, 36, 38, 37\], Qwen-VL \[83, 80, 79, 82\], and InternVL \[49, 44, 63, 45, 46, 47, 48\], can recognize text in natural images, documents, charts, and screenshots and further perform text-centric question answering or reasoning based on visual content. However, these models are primarily designed as general-purpose multimodal assistants rather than OCR-specialized systems. As a result, they often require large model sizes and high inference costs, and their performance may become unstable in OCR-intensive scenarios that require fine-grained text perception, dense document parsing, strict reading order preservation, or faithful structured output. In addition, general VLMs are not explicitly optimized for deployment-oriented OCR workloads, especially high-resolution long-document parsing and large-scale production serving.

**OCR-specific vision-language models.** To address the limitations of general VLMs in OCR-centric scenarios, recent works have explored OCR-specific vision-language models \[41, 76, 74\]. Most existing OCR expert VLMs are primarily designed for document parsing \[43, 40, 51, 52\], aiming to convert page-level document images into structured outputs such as Markdown, HTML, or LaTeX. In addition to large OCR expert models, recent lightweight designs have also shown promising results. For example, UniRec-0.1B \[111\] optimizes a compact 0.1B-parameter model for text blocks and formula blocks, demonstrating competitive OCR performance under a highly lightweight setting. According to their modeling paradigm, OCR-specific VLMs can be roughly divided into modular and end-to-end approaches. Modular methods usually cascade a layout analysis model before OCR recognition: a page-level document is first decomposed into block-level regions, and each block is then parsed by an OCR VLM. Such designs can reduce the difficulty of local parsing through region-level cropping, but the overall pipeline still depends on the preceding layout analysis results and may suffer from errors in region detection, reading-order recovery, and cross-block relation modeling. In contrast, end-to-end OCR-specific models directly model page-level documents and parse the entire page image within a unified framework, with representative examples including dots.ocr \[110\] and DeepSeek-OCR \[18\]. This paradigm avoids explicit layout splitting and the associated error propagation, allowing the model to jointly capture text, tables, formulas, charts, and reading order in the full-page context. Therefore, end-to-end modeling is more beneficial for improving the native OCR capability of VLMs. We argue that an OCR-specialized VLM should not be defined only as a document parsing model but should support a broader range of OCR-related tasks, including text spotting, information extraction, document question answering, text-image translation, and multi-image understanding. HunyuanOCR \[41\] follows the lightweight end-to-end OCR-specific VLM paradigm, and HunyuanOCR-1.5 further extends this direction by keeping the validated architecture unchanged while improving capability boundaries through data construction, recipe upgrades, and inference acceleration.

**Multi-token prediction.** Autoregressive decoding \[4\] is a key latency bottleneck for long-output OCR scenarios such as document parsing, table reconstruction, and formula transcription. Speculative decoding accelerates generation through a draft-then-verify paradigm \[94\], where candidate tokens proposed by a lightweight draft model are verified by the target model while preserving the original output distribution. However, many speculative methods still rely on autoregressive drafting, so the draft cost grows with the number of proposed tokens. Recent parallel drafting methods, such as multi-head prediction \[107, 112\] and diffusion-based generation, aim to predict multiple future tokens simultaneously. Among them, DFlash \[108\] trains a block-diffusion draft model conditioned on target-model hidden states, enabling an entire candidate block to be proposed in one parallel forward pass and then verified by the target model. This makes DFlash well-suited for HunyuanOCR-1.5, where OCR-centric generation often produces long and structured outputs.

# 3 Model Design

## 3.1 Model Architecture

HunyuanOCR-1.5 follows the compact, fully end-to-end architecture of HunyuanOCR-1.0 \[41\], comprising a native-resolution visual encoder, an adaptive MLP connector, and a lightweight language model (Fig. 1). The pivotal upgrade in the model backbone lies in the visual encoder: built upon Hunyuan-ViT \[106, 66\], we extend the maximum input image resolution from 2K to 4K. This crucial scaling allows the model to preserve native aspect ratios and spatial layouts while capturing finer structural details, which is instrumental for processing highly dense documents, oversized tables, and complex charts.

![](images/bd4a0b689331f306f96490b370591b9a608dbd1078a9822082497f44851aa1a1.webp)

Figure 1: **Overview of the HunyuanOCR-1.5 architecture.** A compact end-to-end model that unifies diverse OCR-centric capabilities, including document parsing, text spotting, information extraction, OCR-aware QA, ancient-script recognition, chart parsing, image translation, and video subtitle extraction.

The remaining components maintain their validated lightweight configurations to ensure deployment efficiency. The adaptive MLP connector compresses high-resolution visual features into compact tokens while preserving layout sensitivity. Concurrently, the language component, a lightweight Hunyuan-0.5B model with XD-RoPE \[113\], processes these tokens to autoregressively generate structured OCR outputs. Through this streamlined formulation, HunyuanOCR-1.5 directly maps multi-modal inputs into diverse OCR-centric outputs (e.g., Markdown documents, HTML tables, LaTeX formulas, and chart descriptions) without relying on any task-specific post-processing modules.

## 3.2 Multi-token Prediction

Autoregressive decoding \[4\] is a major efficiency bottleneck for end-to-end OCR-centric VLMs, especially in document parsing scenarios \[43, 40, 51, 52\] that require long structured outputs, such as dense tables, multi-column documents, and long formulas. Although speculative decoding \[114, 22, 23, 24, 107\] reduces latency by drafting multiple candidate tokens and verifying them with the target model, many existing methods still generate draft tokens autoregressively, making the draft cost grow with the number of candidates. To address this limitation, HunyuanOCR-1.5 adopts DFlash \[108\], which uses a lightweight block-diffusion draft model to predict a block of candidate tokens in one parallel forward pass. Given a block size $B$, the draft model proposes $\hat{\mathbf{y}}_{1:B}$ at once, and the target model verifies the block in parallel and accepts the longest valid prefix, preserving the output distribution of the target model.

During training, the HunyuanOCR-1.5 target model is frozen, and only the DFlash draft model is optimized. For each training sequence, we first run the target model once and cache its hidden states as conditional representations. We then randomly sample $K$ anchor positions, each corresponding to an independent block-drafting task. These $K$ blocks are concatenated and trained in a single forward pass with a FlexAttention \[29\] block-diagonal mask, where each block can attend to the target hidden states before its anchor and to the mask tokens within the same block, while different blocks remain isolated, as shown in Fig. 2. We use ground-truth continuation tokens as labels and optimize a position-weighted next-token cross-entropy loss:

$$\begin{equation}
    w^{(j)}_{k}
    =
    \mathbf{1}[k>0]\cdot\mathbf{1}[\mathrm{valid}]
    \cdot
    \exp\!\left(-\max(k-1,0)/\gamma\right),
\end{equation}$$

$$\begin{equation}
    \mathcal{L}_{\mathrm{DFlash}}
    =
    \frac{1}{Z}
    \sum_{j=1}^{K}
    \sum_{k=1}^{B-1}
    w^{(j)}_{k}
    \left[
        -\log p_{\theta}\!\left(
        y^{(j)}_{k} \mid \mathbf{h}_{<a_{j}},\, \mathbf{m}^{(j)}_{1:B}
        \right)
    \right],
    \quad
    Z = \sum_{j=1}^{K}\sum_{k=1}^{B-1} w^{(j)}_{k},
\end{equation}$$

where $a_j$ is the $j$-th anchor position, $\mathbf{h}_{<a_j}$ denotes the target hidden states before the anchor, $\mathbf{m}^{(j)}_{1:B}$ denotes the mask-token queries of the draft block, and $y^{(j)}_{k}$ is the ground-truth continuation token. The weight excludes the anchor token and invalid positions, while the exponential decay reduces the loss weight for farther positions that are harder to predict. In our implementation, the DFlash draft model has approximately 90.7M parameters, uses block size $B=16$, samples $K=16$ anchors per sequence, sets $\gamma=7.0$, and is implemented as a 5-layer Transformer initialized from the last 5 decoder layers of the target model.

![](images/fc478476df55b5a6ca9d01abb06a879adc7c69dbce369a8dc53dcb2deb4d4ec8.webp)

Figure 2: **Overview of DFlash training with a joint FlexAttention mask.** One target forward is performed, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> anchors are sampled at random positions, and all <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> blocks attend in a single pass. Rows denote Query tokens, and columns denote Key/Value tokens.

**Discussion.** DFlash \[108\] accelerates inference by trading otherwise underutilized computation for fewer autoregressive decoding steps. In single-request or low-concurrency scenarios, target-model AR decoding is often memory-bandwidth-bound, leaving a considerable amount of compute idle. DFlash leverages this idle compute to produce a block of draft tokens through a lightweight parallel forward pass, so that each target-model verification step can advance multiple tokens, thereby increasing the effective number of accepted tokens per target forward pass. This property is particularly beneficial for OCR outputs with strong local regularity, such as HTML tables, formulas, and structured Markdown parsing results, where future tokens are more predictable, and the accepted prefix length tends to be longer. As shown in Sec. 7.1, the acceleration ratio increases with output length and becomes significant for long, highly structured OCR generation tasks.

# 4 Agentic Data Flow

![](images/81d753680ac4fa42bf26472d016323c0039365cdf9de2661a471e71bec157dd8.webp)

Figure 3: **Overview of *Agentic Data Flow*.** An agent-driven data construction system, instantiated in three capability-expansion tasks: low-resource OCR, ancient-script OCR, and multi-image QA.

The capability boundary extension of HunyuanOCR-1.5 is not achieved by simply scaling up data volume, but is instead driven by a data construction system explicitly oriented toward addressing model weaknesses. We refer to this system as *Agentic Data Flow*. It takes concrete capability gaps, such as insufficient coverage of low-resource languages, weak perception of ancient scripts, lack of multi-image document understanding, and insufficient hard cases in complex scenarios, and systematically converts them into executable data requirements that further drive the subsequent data production loop.

## 4.1 Agentic Data Flow Pipeline

We equip the agent with tool-calling structures and usage instructions, enabling access to web search, OCR services, vision-language model services, file processing scripts, image cleaning tools, and data generation tools. Algorithm engineers provide target capability requirements in natural language, such as constructing synthetic data for low-resource OCR, generating ancient-script parsing samples, mining failure cases of HunyuanOCR-1.0, or constructing multi-image QA data. The agent autonomously decomposes the task, determines the required materials, tool calls, scripts, and quality criteria, and interacts with algorithm engineers during data production. By inspecting intermediate samples, identifying quality issues, and adding constraints, algorithm engineers iteratively refine the data pipeline, eventually forming a reusable workflow for the target weakness. Within this loop, as illustrated in Fig. 3, the agent mainly undertakes three key operations.

**Material search and organization.** The agent autonomously invokes web search and other tools to collect materials required for data construction. For low-resource OCR, it searches for multilingual text corpora, TTF font files, and rendering backgrounds. For ancient-script OCR, it searches for fonts related to the seven historical forms of Chinese characters, as well as backgrounds with ancient-book or historical-document styles. For multi-image QA, it mainly searches and organizes multi-page PDF documents and uses PDF tools to extract page-level text and structural information as the basic context for subsequent QA generation. Compared with manual collection, the agent can organize scattered resources into structured material directories and maintain mappings among corpora, fonts, backgrounds, PDF documents, and other resources.

**Tool-assisted material cleaning and quality verification.** Beyond material collection, the agent further invokes tools to clean and refine the collected resources. For image backgrounds, it can call HunyuanOCR-1.0 \[41\] and Qwen3.5 \[81\] services for automatic inspection, filtering out candidate images that contain interfering text, overly complex foreground objects, or unstable visual quality, thereby maintaining high-quality text-free backgrounds suitable for synthesis. For fonts, the agent tests the rendering compatibility of candidate TTF files for the corresponding languages or scripts and maintains the supported rendering vocabulary of each font. For hard-case mining, the agent can run HunyuanOCR-1.0 inference on candidate images in batch and automatically maintain hard-sample sets according to parsing results such as missed recognition, structural disorder, table parsing failure, and incorrect multi-column reading order.

**Weakness-oriented data pipeline development and iteration.** After the materials are prepared, the agent autonomously develops data production pipelines for specific weakness topics. It creates data projects, writes rendering or QA generation scripts, organizes material paths, defines task formats, and progressively supports different layout renderings, background combinations, degradation augmentations, and output schemas. During development, the agent continuously interacts with algorithm engineers: it first generates initial demos and then performs multiple rounds of revision based on feedback regarding layout quality, visual realism, task difficulty, label format, and data diversity. As iteration proceeds, the pipeline gradually evolves from a single-template prototype into a data production system supporting multiple layouts, augmentations, and task formats.

## 4.2 Instantiation on Capability-Expansion Tasks

Through the above mechanism, Agentic Data Flow connects model weakness identification, material construction, data cleaning, pipeline development, and training data injection into a closed loop. In HunyuanOCR-1.5, we instantiate this system in three representative capability-expansion tasks: low-resource OCR, ancient-script OCR, and multi-image QA.

**Low-resource OCR data construction.** For low-resource OCR, the agent automatically collects multilingual text corpora and corresponding TTF font files from the web. Since different fonts vary significantly in character coverage, the agent tests the rendering compatibility of candidate fonts for each language and maintains a mapping among languages, fonts, and supported rendering vocabularies. Based on the design philosophy of SynthText \[98\] and SynthDoG \[97\], the agent develops a multilingual synthetic data production pipeline that renders texts from different languages onto diverse backgrounds with controllable layouts and visual styles. Through this process, we maintain parsing data covering 331 languages, providing pretraining supervision to improve the multilingual perception capability of HunyuanOCR-1.5.

**Ancient-script OCR data construction.** For ancient-script OCR, we focus on the seven historical forms of Chinese characters. For each historical script, the agent autonomously searches for multiple TTF font files with different rendering styles, and maintains diverse text-free background materials through both autonomous collection and tool-assisted verification. For example, when collecting background images, the agent can invoke HunyuanOCR-1.0 and Qwen3.5 services for multi-model validation, filtering out candidate images that contain interfering text or unstable visual quality. The agent then develops an ancient-script parsing data synthesis pipeline according to the writing directions, layout patterns, and visual styles of historical documents, supporting different backgrounds, fonts, layouts, and degradation augmentations. The generated data are mainly used in the pretraining stage to supplement rare historical character forms and improve the model’s fundamental perception of ancient documents.

**Multi-image QA data construction.** For multi-image document understanding, we extend Agentic Data Flow to a QA data production process based on multi-page PDFs. The agent first collects and organizes multi-page PDF documents, and invokes PDF tools to extract page-level text and basic structural information. The extracted text is then organized into cross-page contexts according to page order and provided to a strong text model to generate multi-image QA samples, including cross-page information retrieval, multi-page content comparison, evidence aggregation, and document-level reasoning questions. To ensure that the generated data truly require multi-page understanding, we further filter out questions that can be answered from a single page, samples whose answers are inconsistent with the extracted PDF context, and questions without explicit textual evidence. This pipeline extends the capability boundary of HunyuanOCR-1.5 from single-image OCR and single-page document parsing to multi-page and multi-image document understanding.

Overall, Agentic Data Flow serves as a capability-expansion data system for HunyuanOCR-1.5. It is not limited to a specific data type, but provides a reusable data construction paradigm: defining data requirements around model weaknesses, automatically completing material search, tool-based verification, sample cleaning, pipeline development, and human-agent iteration through agents, and injecting the resulting data into subsequent training stages. This system supports the improvement of HunyuanOCR-1.5 in long-tail directions such as low-resource languages, ancient scripts, multi-image understanding, and hard-case robustness.

# 5 Training Recipe

The training recipe of HunyuanOCR-1.5 follows the staged training paradigm of HunyuanOCR \[41\], while shifting the objective from building general OCR capabilities to extending capability boundaries and improving task ceilings. Overall, we structure the training pipeline of HunyuanOCR-1.5 into three main phases: *pretraining* (Sec. 5.1), *supervised fine-tuning* (SFT, Sec. 5.2), and *reinforcement learning* (RL, Sec. 5.3).

The pretraining stage mainly injects newly constructed capability-expansion data into the model and improves its adaptation to complex inputs through resolution and context-window extension. The subsequent SFT and RL stages collaboratively focus on **capability ceiling improvement**, pushing the upper bound of each OCR task while enhancing output stability and mitigating hallucinations in document scenarios. Specifically, SFT establishes a clean and highly structured foundation by refining the training data and unifying the prompt interface. Building upon this high-quality basis, RL further pushes the capability ceilings using verifiable rewards and judge-based supervision, forming a complementary optimization pipeline.

## 5.1 Pretraining: Revisiting Stage3 for Capability Boundary Extension

In the pretraining stage, we do not redesign the full pretraining procedure of HunyuanOCR-1.0. Instead, we reuse its first two stages and only re-plan the third stage (Stage3). Two upgrades are applied to Stage3: (a) we inject new capability-expansion data to broaden what the model can recognize, and (b) we enlarge the input specification so that the model can handle high-resolution and long-context inputs.

**Data upgrade.** Stage3 now mixes three sources: the new capability data produced by *Agentic Data Flow* (Sec. 4), multi-image understanding data, and historical OCR data from HunyuanOCR-1.0. The new data target the model’s weak spots, covering low-resource OCR, ancient-script OCR, multi-image document understanding, hard cases, and long-tail layouts, and thus drive capability expansion. The historical OCR data are kept to preserve existing strengths in general OCR, document parsing, and structured output. Training on both jointly lets the re-planned Stage3 expand new capabilities without regressing on old ones.

**Input specification.** We also raise the maximum image resolution to 4K and extend the context window to 128K. This lets the model take in far more demanding inputs, such as dense documents, multi-page and multi-image contexts, and long structured outputs. As a result, HunyuanOCR-1.5 pushes its capability boundary toward high-resolution, long-context, and multi-image scenarios while keeping the architecture unchanged.

## 5.2 SFT: Building a High-Quality Foundation for the RL Stage

As the first step toward capability ceiling improvement, the SFT stage prepares a clean, well-organized, and interface-consistent training set for the subsequent RL stage. This preparation consists of three parts: refining the data quality, splitting the data between SFT and RL, and unifying the prompt design across tasks.

**Data refinement.** We start from the post-training data of HunyuanOCR-1.0 and clean it thoroughly, removing annotation errors, format inconsistencies, image-text mismatches, ambiguous task objectives, and low-quality duplicated samples. We then enrich the data pool with the new capability data produced by Agentic Data Flow, user-provided hard cases, and high-quality data for the newly introduced capabilities, with careful manual annotation and verification for key samples. Through this process, the SFT data are upgraded from the general task coverage of HunyuanOCR-1.0 to a high-quality training set oriented toward capability ceiling improvement and robustness in complex scenarios.

**Data splitting for SFT and RL.** We divide the curated data into two disjoint portions. One portion is used for supervised fine-tuning in the current stage, while the other, consisting mainly of high-difficulty samples, is reserved for the subsequent RL stage. This split lets SFT establish broad task competence while keeping the most challenging samples for RL to push the capability ceiling.

**Unified prompt design.** Finally, we unify the prompt design across tasks, routing each task capability to its own specialized prompt. This reduces instruction ambiguity, gives each task a clear and consistent interface, and thereby provides well-defined task boundaries for the subsequent RL stage.

## 5.3 Reinforcement Learning

![](images/9bdc1af7c65b2ad4d8fe71a16e9e2d1044a6e926be49911d03c68c471e9d5764.webp)

Figure 4: **Overview of the RL framework.** The RL framework that optimizes the general OCR model toward more faithful, stronger, and more comprehensive behavior through three complementary reward components.

Reinforcement learning (RL) has emerged as a powerful paradigm for large language models (LLMs) and multimodal large language models (MLLMs), with success in mathematical reasoning \[17\] and image segmentation \[93\]. This is largely attributed to RL’s ability to align model outputs with verifiable metrics \[119\] or human preferences \[104, 89\]. HunyuanOCR \[41\] has already validated this potential in the OCR domain: through high-quality RL data and an ability-adaptive reward design, it achieves stable and effective training, showing that RL can substantially improve lightweight OCR models across diverse tasks.

HunyuanOCR-1.5 pushes this direction further. As shown in Fig. 4, we build a reward system tailored to the capabilities an OCR model must acquire, providing fine-grained, discriminative signals. Concretely, it consists of three complementary components: (i) a *capability-routed, structure-aware rule reward* that targets the factual fidelity of document parsing; (ii) a *consistency-based judging reward* for general question answering that flexibly scores arbitrary QA tasks and can be easily extended; and (iii) a *degeneration-suppression reward* that detects overlong and repetitive outputs to keep generation stable. Together, these components drive HunyuanOCR-1.5 toward a more faithful, stronger, and more comprehensive general OCR model.

### 5.3.1 Training Strategy

**Data curation.** Following HunyuanOCR \[41\], we curate the RL data with an emphasis on quality, diversity, and difficulty balance. Starting from the SFT policy, we perform $n=16$ on-policy rollouts for each candidate query and estimate its difficulty based on the rollout outcomes. Queries that are already solved consistently by the policy are discarded, retaining only informative examples with non-trivial reward variance for RL training.

**Optimization.** We adopt IcePop \[42\], a GRPO-style policy optimization variant, as our main reinforcement learning framework to mitigate the training–inference mismatch. Let $\pi_{\mathrm{infer}}$ and $\pi_{\mathrm{train}}$ denote the same policy as executed by the inference and training engines. In each iteration, for a query $q$, IcePop samples a group of $G$ responses $\{o_1,o_2,\ldots,o_G\}$ from the old inference policy $\pi_{\mathrm{infer}}(\cdot\mid q;\theta_{\mathrm{old}})$, while the update is computed with $\pi_{\mathrm{train}}(\cdot;\theta)$. To suppress unstable updates from train–inference discrepancies, we compute a token-level calibration ratio between the two policies and only retain tokens whose ratio lies in a prescribed interval. Since our implementation adopts a token-mean loss \[14\], we normalize over all valid tokens that pass the IcePop mask, instead of first averaging each response by its length $|o_{i}|$:

$$\begin{align}
    \mathcal{J}_{\mathrm{IcePop}}^{\mathrm{tok}}(\theta)
     & =
    \mathbb{E}_{q,\{o_i\}_{i=1}^{G}}
    \left[
        \frac{1}{Z}
        \sum_{i=1}^{G}\sum_{t=1}^{|o_i|}
        a_{i,t}s_{i,t}
        \left(
        \mathcal{L}^{\mathrm{PG}}_{i,t}(\theta)
        - \gamma\,\mathbb{D}_{\mathrm{KL},i,t}
        \right)
        \right],

    \\[0.2em]
    \mathcal{L}^{\mathrm{PG}}_{i,t}(\theta)
     & =
    c_{i,t}
    \min\!\left(
    r_{i,t}(\theta) A_{i},
    \operatorname{clip}\!\left(r_{i,t}(\theta),1-\epsilon,1+\epsilon\right) A_i
    \right),

    \\[0.2em]
    Z
     & =
    \sum_{i=1}^{G}\sum_{t=1}^{|o_i|} a_{i,t}s_{i,t},

    \\[0.2em]
    r_{i,t}(\theta)
     & =
    \frac{
        \pi_{\mathrm{train}}(o_{i,t}\mid q,o_{i,<t};\theta)
    }{
        \pi_{\mathrm{train}}(o_{i,t}\mid q,o_{i,<t};\theta_{\mathrm{old}})
    },

    \\[0.2em]
    c_{i,t}
     & =
    \frac{
        \pi_{\mathrm{train}}(o_{i,t}\mid q,o_{i,<t};\theta_{\mathrm{old}})
    }{
        \pi_{\mathrm{infer}}(o_{i,t}\mid q,o_{i,<t};\theta_{\mathrm{old}})
    },
    \quad
    s_{i,t}=\mathbf{1}\!\left[\alpha_{\mathrm{m}}\le c_{i,t}\le\beta_{\mathrm{m}}\right].
\end{align}$$ Here $a_{i,t}\in\{0,1\}$ is the valid-token mask, $A_{i}$ is the group-relative advantage of response $o_{i}$, and $\mathbb{D}_{\mathrm{KL},i,t}$ is the token-level KL term. The bounds $\alpha_{\mathrm{m}}$ and $\beta_{\mathrm{m}}$ control the acceptable train–inference ratio region; tokens outside it have $s_{i,t}=0$ and do not contribute to the update. The hyperparameters $\epsilon$ and $\gamma$ control PPO-style clipping and KL strength. If no token in a mini-batch satisfies the IcePop mask, the update is skipped.

### 5.3.2 Factuality-Oriented Reward for Document Parsing

The first and most fundamental component targets factual fidelity, since a reliable OCR model must faithfully transcribe what is visually present rather than hallucinate plausible content. For text spotting, we follow the rule-based reward of HunyuanOCR \[41\]. Document parsing, however, requires a dedicated design: it converts a document image into a structured representation that may contain plain text, tables, and charts. Tables and charts are structured elements whose correctness is not well captured by the edit-distance criterion used for plain text, so a single text-level metric yields coarse and sometimes misleading signals.

To provide a fine-grained, structure-aware reward, we parse the output and reference into a plain-text part and a set of special elements, each a table or a chart. The parsing reward is then computed as:

$$\begin{equation}
    R_{\text{parse}}
    =
    \lambda_{1}\, R_{\text{text}}
    +
    \lambda_{2}\, \frac{1}{M}\sum_{j=1}^{M} R_{\text{elem}}(e_j)\,,
\end{equation}$$ where $R_{\text{text}}$ is the text reward based on normalized edit distance, $\{e_{1}, \dots, e_{M}\}$ are the $M$ special elements parsed from the reference, $R_{\text{elem}}(e_j)$ is the element-specific score defined below, and $\lambda_1,\lambda_2$ balance the two terms. Averaging over the $M$ special elements keeps the reward well scaled.

**Table.** Table content is usually expressed in HTML with structure-specific tags for rows, columns, and cell merging, so it requires a dedicated reward rather than plain text matching. TEDS and TEDS-S \[109\] are the standard metrics for table parsing and are natural reward candidates, but both have limitations in an RL setting. As a structural reward, TEDS-S is computed in a rather black-box manner, making it hard for the model to identify which structural part of the output is wrong and to optimize accordingly. As a content reward, TEDS relies on character-level edit distance, which produces inaccurate scores in cases that are visually equivalent but expressed differently, such as mathematical formulas. We therefore improve both terms: we replace the TEDS-S score with a 1D-probe structural reward $R_{\text{struct}}$, and enhance the TEDS-based content reward with an anchor-guided destylization mechanism to obtain $R_{\text{content}}$ \[95\]. The score of a table element is

$$\begin{equation}
    R_{\text{elem}}(e)
    =
    0.5\,R_{\text{content}} + 0.5\,R_{\text{struct}}\,.
\end{equation}$$ **Chart.** Chart content is typically represented in a Markdown-style table, where the row and column orderings usually do not affect correctness, and even transposing rows and columns expresses the same chart. A reward that is sensitive to such orderings would penalize correct predictions, so charts also require a dedicated design. We first convert both the prediction and the reference into a tabular CSV form and then apply SCRM (Structuring Chart-oriented Representation Metric) \[96\] to compute the mean Average Precision (AP) between them, which serves as the score $R_{\text{elem}}(e)$ of the chart element \[7\]. This makes the reward invariant to order permutations while remaining sensitive to the underlying chart semantics.

### 5.3.3 Consistency-Based Judging Reward for General QA

Beyond factual parsing, we extend the model toward broader capabilities through a consistency-based judging reward for general question answering. Instead of designing a bespoke metric for every task, this component uses an LLM-as-a-judge to verify the consistency between the model response and a high-quality reference. Its key advantage is flexibility and extensibility: it can score arbitrary QA tasks, and can incorporate additional annotation fields to support more fine-grained evaluation of specific downstream tasks.

**Visual question answering.** For general VQA, the reward is binary: the judge assigns $1$ if the model’s answer is semantically consistent with the reference and $0$ otherwise, focusing on factual correctness while tolerating minor stylistic variations. This provides a clear and robust supervision signal for answer correctness.

**Translation.** Translation is a representative case where additional annotation fields enable more precise judging. We provide the judge with auxiliary metadata such as the source-language text and the target-language label, and let it assign a soft score in the range $[0,5]$ based on consistency with the reference translation. The score is normalized to $[0,1]$ via a debiased mapping that expands the resolution of mid-range scores, making the reward more sensitive to subtle quality differences and better able to capture improvements.

### 5.3.4 Degeneration Suppression Reward for Stable Generation

The third component keeps generation stable by explicitly suppressing degenerate outputs. In OCR settings, degeneration typically appears as overlong outputs, repeated fragments, or cyclic generation patterns when the model encounters uncertain or out-of-distribution inputs, which severely undermines reliability in real-world deployment. To address this, we introduce two complementary penalties during training.

**Overlong output penalty.** For each task, we set an appropriate upper bound on the output length according to its expected format and maximal valid response length. Since excessive length is a common indicator of repeated or drifting generation, we directly assign a reward of zero to rollouts that exceed the predefined token limit, discouraging uncontrolled decoding and encouraging concise, task-aligned outputs.

**Repeated fragment detection and penalty.** For rollouts within the length limit, we further detect repetitive patterns, which are a common failure mode of long OCR outputs, where a short unit of at most *max_unit* tokens repeats at least *min_repeats* times consecutively at the end of the sequence. Such rollouts also receive a zero reward. This penalty suppresses repetitive generation and improves the stability of model outputs.

Overall, the three reward components form a coherent and layered design: the factuality-oriented reward secures faithful parsing of structured documents, the consistency-based judging reward extends the model toward general and open-ended capabilities, and the degeneration-suppression reward stabilizes generation throughout. Together, they provide fine-grained, discriminative, and extensible optimization signals that drive HunyuanOCR-1.5 toward a more faithful, stronger, and more comprehensive general OCR model.

# 6 Evaluation Tree

Rather than relying on a single or isolated benchmark, HunyuanOCR-1.5 is evaluated through a capability-oriented **OCR evaluation tree**. This evaluation design mainly answers two questions: (a) whether the core OCR capabilities established in HunyuanOCR-1.0 \[41\], such as document parsing, general OCR-aware QA, text spotting, and information extraction, are further strengthened; and (b) whether newly introduced capabilities, including low-resource languages, ancient scripts, multi-image understanding, and faithful seen-text parsing, are effectively incorporated into the model boundary.

Along an orthogonal dimension, all evaluation sources are categorized by their origin into **open-source** and **in-house** benchmarks. Only Spotting, IE, and Video Subtitle Extraction rely on in-house and real-world production benchmarks, while all remaining dimensions are evaluated on open-source benchmarks.

## 6.1 OCR Capability Evaluation Tree

The evaluation tree is organized into three groups by evaluation purpose. The first group verifies that the fundamental OCR capabilities inherited from HunyuanOCR-1.0 are preserved and further strengthened. The second group examines whether the newly extended boundary capabilities, such as long-tail languages, ancient scripts, multi-image understanding, and structured element parsing, are effectively incorporated into the model. The third group targets output reliability, focusing on the model’s seen-text preservation ability and its hallucination risk in long OCR sequences. The following subsection details the specific dimensions within each group and their corresponding benchmarks.

## 6.2 Evaluation Dimensions and Benchmark Mapping

We first organize the evaluation dimensions into several capability groups and then provide the benchmark mapping for each group. This organization highlights what types of OCR capabilities are evaluated before specifying how each capability is measured.

- **Basic OCR and document understanding.** This group evaluates the fundamental capabilities of OCR model. *End-to-end document parsing* is evaluated by OmniDocBench \[69\], following the latest official evaluation protocol, which measures structured parsing of mainstream printed and scanned documents, including body text, tables, formulas, and reading order. *General OCR capability* is evaluated by OCRBench \[67\], focusing on OCR-aware QA across scene text recognition, document question answering, information extraction, formula recognition, and chart understanding. *Text spotting* is evaluated by an in-house Spotting Benchmark, which measures text localization and recognition across document images, scene text, artistic text, handwriting, advertisements, cards and receipts, screenshots, street views, and video frames.

- **Long-tail capability expansion.** This group evaluates whether HunyuanOCR-1.5 effectively extends its capability boundary to long-tail languages and scripts. *Low-resource multilingual parsing* is evaluated by MORE \[55\], which covers parsing across 149 languages and focuses on low-resource languages and rare writing systems. *Ancient script recognition* is evaluated by Chronicles-OCR \[12\], which measures recognition ability on the seven historical forms of Chinese characters, historical documents, and ancient-script images.

- **Structured visual element parsing.** This group evaluates structured visual element parsing beyond plain text recognition. *Table parsing* is evaluated by TableVerse-5K \[95\], which measures table structure and content reconstruction. *Chart parsing* is evaluated by ChartArena \[7\], which evaluates chart text, structure, and semantic parsing.

- **Cross-page and cross-lingual understanding.** This group evaluates capabilities that go beyond single-page OCR. *Multi-image QA* is evaluated by DUDE \[16\], which measures multi-page document understanding, cross-page information retrieval, multi-image content comparison, and evidence aggregation. *Text image translation* is evaluated by DoTA \[15\] and MMTIT \[54\]. DoTA focuses on English document image translation into Chinese, while MMTIT evaluates multilingual text image translation from 14 non-Chinese and non-English languages into Chinese or English across multiple scenarios.

- **Application-oriented and reliability evaluation.** This group evaluates practical OCR applications and output faithfulness. *Information extraction* is evaluated by an in-house IE Benchmark \[41\], which targets structured field extraction from cards, receipts, and forms, requiring the model to transcribe target fields and return them as structured key-value outputs rather than free-form text. *Video subtitle extraction* is evaluated by an in-house Video Subtitle Extraction Benchmark \[41\], which measures subtitle recognition from video frames together with the temporal consistency of recognized text and the robustness to dynamic backgrounds and compression noise. *Document hallucination* is evaluated by **CHAOS-Bench**, short for **Comprehensive Hallucination Assessment for OCR Sequences**. CHAOS-Bench evaluates faithfulness with a controlled WYSIWYG protocol. For each document page, we modify one character in 2 to 3 selected words in the rendered image, turning them into meaningless perturbed words. Degenerate edits and modified strings that remain dictionary-valid words are removed. Given the set of perturbed words $\mathcal{P}_i$ on page $i$ and the model output $O_i$, a hit $\mathbf{1}_{\mathrm{hit}}(w,O_i)$ is counted when word $w \in \mathcal{P}_i$ appears in $O_i$ as a case-insensitive whole-word match. The page-level recall is computed as: $$\begin{equation}
                    R_{i} = \frac{1}{|\mathcal{P}_i|}\sum_{w\in\mathcal{P}_i}\mathbf{1}_{\mathrm{hit}}(w,O_i).
  \end{equation}$$ The final score is the page-averaged recall over all $N$ pages: $$\begin{equation}
                    \mathrm{Recall}_{\mathrm{page}} = \frac{1}{N}\sum_{i=1}^{N}R_i.
  \end{equation}$$ This metric directly measures whether the model preserves visually observed words when visual evidence conflicts with language priors.

Based on this evaluation tree, the experimental results in the next section are reported from two complementary perspectives. We first highlight the boundary capability evaluations that are newly introduced or strengthened in HunyuanOCR-1.5, including Chronicles-OCR, ChartArena, TableVerse-5K, DUDE, MORE, and CHAOS-Bench. We then analyze the changes to the existing evaluation dimensions inherited from HunyuanOCR-1.0, including OmniDocBench, Spotting, text-image translation, IE, Video Subtitle Extraction, and OCRBench. This organization keeps the capability taxonomy in the evaluation tree while focusing the results discussion on what is newly monitored and what is preserved or improved from the previous version.

| **Capability Group** | **Evaluation Dimension** | **Benchmark** | **Source** |
|:---|:---|:---|:---|
| Basic OCR and |  |  |  |
| doc understanding | End-to-end document parsing | OmniDocBench \[69\] | @argempty Open-source [ Open-source](https://github.com/opendatalab/OmniDocBench) |
|  | General OCR-aware QA | OCRBench \[67\] | @argempty Open-source [ Open-source](https://github.com/Yuliang-Liu/MultimodalOCR) |
|  | Text spotting | Spotting Benchmark | In-house |
| Long-tail ability expansion | Multilingual parsing | MORE \[55\] | @argempty Open-source [ Open-source](https://github.com/zimoqingfeng/MORE) |
|  | Ancient-script recognition | Chronicles-OCR \[12\] | @argempty Open-source [ Open-source](https://github.com/VirtualLUOUCAS/Chronicles-OCR) |
| Structured visual |  |  |  |
| element parsing | Table parsing | TableVerse-5K \[95\] | @argempty Open-source [ Open-source](https://github.com/VirtualLUOUCAS/StrucTab) |
|  | Chart parsing | ChartArena \[7\] | @argempty Open-source [ Open-source](https://github.com/pspdada/ChartArena) |
| Cross-page and |  |  |  |
| cross-lingual understanding | Multi-image QA | DUDE \[16\] | @argempty Open-source [ Open-source](https://github.com/duchallenge-team/dude) |
|  | Text image translation | DoTA \[15\] | @argempty Open-source [ Open-source](https://github.com/liangyupu/DIMTDA) |
|  | Text image translation | MMTIT \[54\] | @argempty Open-source [ Open-source](https://github.com/VirtualLUOUCAS/MMTIT_Bench) |
| Practical applications |  |  |  |
| and reliability | Information extraction | IE Benchmark | In-house |
|  | Video subtitle extraction | VSE Benchmark | In-house |
|  | Document hallucination | CHAOS-Bench | @argempty Open-source [ Open-source](https://github.com/Tencent-Hunyuan/HunyuanOCR/tree/main/benchmarks/CHAOS-Bench) |

# 7 Experimental Results

## 7.1 Inference Speed with DFlash

We evaluate the inference speed of HunyuanOCR-1.5 with standard autoregressive (AR) decoding and DFlash-accelerated decoding on OmniDocBench \[69\]. Unless otherwise specified, we report per-sample metrics: $$\begin{equation}
    \mathrm{Latency} = \frac{1}{N}\sum_{i=1}^{N} t_i\,,\quad
    \mathrm{Token/s} = \frac{\sum_{i=1}^{N} c_i}{\sum_{i=1}^{N} t_i}\,,\quad
    \mathrm{Page/s} = \frac{N}{\sum_{i=1}^{N} t_i}\,,
\end{equation}$$ where $t_{i}$ and $c_{i}$ denote the latency and generated tokens of the $i$-th sample. The speedup is computed by comparing DFlash with AR under the same metric.

**Overall speed.** We first compare AR decoding and DFlash decoding under single-request inference. As shown in Table 2, DFlash significantly accelerates HunyuanOCR-1.5 under both Transformers \[102\] and vLLM \[118\]. In vLLM, DFlash reduces the average latency from 3.032s to 1.408s, improves throughput from 466.9 token/s to 1002.3 token/s, and achieves a $2.14\times$ speedup. The gain is even larger under Transformers, whose AR baseline is closer to naive token-by-token decoding and therefore benefits more from speculative decoding. These results show that DFlash effectively reduces the decoding latency of long OCR outputs while preserving the original end-to-end generation paradigm.

lccc HHH cc \[-1.0mm\] **Framework** & **AR Decoding** & **DFlash Decoding** & \[-1.0mm\] **Speedup** & \[-1.0mm\] **Effective**\
**Acc. Length**\
(lr)2-4 (lr)5-7 & Latency (s) $\downarrow$ & TPS & Page/s & Latency (s) $\downarrow$ & TPS & Page/s & &\
Transformers & 34.850 & 40.9 & 0.029 & 5.474 & 245.7 & 0.183 & 6.37$\times$ & 8.89\
vLLM & 3.032 & 466.9 & 0.330 & 1.408 & 1002.3 & 0.706 & 2.14$\times$ & 8.36\

**Comparison with SOTA OCR systems.** We further compare HunyuanOCR-1.5 with DFlash against representative OCR systems, including two-stage pipeline methods and end-to-end OCR VLMs. The evaluation is conducted on the same OmniDocBench test set under single-request inference, where each system is assigned one accelerator instance with comparable compute capacity. For two-stage systems, GLM-OCR \[31\] and PaddleOCR-VL-1.6 \[75\], we report the full page-level pipeline latency, including layout analysis, region-level OCR/VLM inference, and result merging. Since different systems use different tokenizers, prompts, and output formats, cross-model token/s is not directly comparable; we mainly compare average latency and page throughput.

As shown in Table 3, HunyuanOCR-1.5 with DFlash achieves the fastest end-to-end inference speed among all evaluated systems, reaching 1.408s per page and 0.706 page/s. It is about $1.17\times$ faster than GLM-OCR and $1.24\times$ faster than PaddleOCR-VL-1.6, while keeping a unified end-to-end OCR VLM formulation without explicit layout decomposition or region-wise cascaded inference. Compared with other OCR VLMs, including Unlimited-OCR \[105\], DeepSeek-OCR 2 \[19\], and dots.ocr \[110\], HunyuanOCR-1.5 with DFlash reduces average latency by $2.60\times$, $3.88\times$, and $5.08\times$, respectively.

| **Model** | **Paradigm** | **Inference Method** | **Avg. Latency / Page (s)** $\downarrow$ | **Page/s** $\uparrow$ | **Speedup** |
|:---|:---|:---|:--:|:--:|:--:|
|  dots.ocr \[110\] | End-to-end | Auto-regressive | 7.154 | 0.136 | 0.41$\times$ |
|  DeepSeek-OCR 2 \[19\] | End-to-end | Auto-regressive | 5.460 | 0.179 | 0.54$\times$ |
|  Unlimited-OCR \[105\] | End-to-end | Auto-regressive | 3.659 | 0.255 | 0.77$\times$ |
|  HunyuanOCR-1.5 | End-to-end | Auto-regressive | 3.032 | 0.330 | 1.00$\times$ |
|  PaddleOCR-VL-1.6 \[75\] | Two-stage | Cascade | 1.744 | 0.562 | 1.71$\times$ |
|  GLM-OCR \[31\] | Two-stage | Cascade | 1.649 | 0.604 | 1.83$\times$ |
|  HunyuanOCR-1.5 | End-to-end | DFlash | **1.408** | **0.706** | **2.14$\times$** |

**Speedup versus output length.** We analyze DFlash speedup across different output length ranges in Table 4. The speedup consistently increases as the output sequence becomes longer. In vLLM, DFlash improves from $1.31\times$ on 0–256 token outputs to $2.30\times$ on 2048+ token outputs; in Transformers, the speedup increases from $4.56\times$ to $6.67\times$. This matches the nature of speculative decoding: longer outputs require more decoding steps, so each parallel draft-and-verify iteration amortizes more target-model forward passes. Short outputs are instead dominated by prefill and fixed overheads, limiting the attainable speedup.

ll ccc H H H cc \[-1.0mm\] **Framework** & \[-1.0mm\] **Output\
Length** & **AR Decoding** & **DFlash Decoding** & \[-1.0mm\] **Speedup** & \[-1.0mm\] **Effective\
Acc. Length**\
(lr)3-5 (lr)6-8 & & Latency (s) $\downarrow$ & TPS & Page/s & Latency (s) $\downarrow$ & TPS & Page/s & &\
Transformers & \[0, 256\] & 7.298 & 28.1 & 0.137 & 1.602 & 126.1 & 0.624 & 4.56$\times$ & 8.43\
& (256, 512\] & 11.014 & 35.7 & 0.091 & 2.069 & 191.6 & 0.483 & 5.32$\times$ & 8.29\
& (512, 1024\] & 19.932 & 38.3 & 0.050 & 3.448 & 231.3 & 0.290 & 5.78$\times$ & 9.15\
& (1024, 2048\] & 34.905 & 40.8 & 0.029 & 5.294 & 276.8 & 0.189 & 6.59$\times$ & 9.26\
& $(2048, +\infty)$ & 93.756 & 42.9 & 0.011 & 14.054 & 239.2 & 0.071 & 6.67$\times$ & 8.34\
vLLM & \[0, 256\] & 0.950 & 217.9 & 1.052 & 0.723 & 286.4 & 1.383 & 1.31$\times$ & 9.23\
& (256, 512\] & 1.156 & 341.8 & 0.865 & 0.746 & 529.5 & 1.340 & 1.55$\times$ & 8.39\
& (512, 1024\] & 1.926 & 395.9 & 0.519 & 1.086 & 702.4 & 0.921 & 1.77$\times$ & 9.38\
& (1024, 2048\] & 3.071 & 466.5 & 0.326 & 1.435 & 998.6 & 0.697 & 2.14$\times$ & 9.50\
& $(2048, +\infty)$ & 6.660 & 514.3 & 0.150 & 2.901 & 1183.0 & 0.345 & 2.30$\times$ & 8.65\

**Speedup by content type.** We further categorize pages into text, formula, and table pages according to the official OmniDocBench layout annotations \[69\]. As shown in Table 5, both Transformers and vLLM show the same trend: table pages obtain the largest speedup, followed by formula pages and text pages. This is because table outputs usually contain highly regular HTML structures, making future tokens easier to predict and yielding longer effective accepted prefixes.

ll ccc HHH cc \[-1.0mm\] **Framework** & \[-1.0mm\] **Content\
Type** & **AR Decoding** & **DFlash Decoding** & \[-1.0mm\] **Speedup** & \[-1.0mm\] **Effective\
Acc. Length**\
(lr)3-5 (lr)6-8 & & Latency (s) $\downarrow$ & TPS & Page/s & Latency (s) $\downarrow$ & TPS & Page/s & &\
Transformers & Text & 36.357 & 40.6 & 0.028 & 6.455 & 206.8 & 0.155 & 5.63$\times$ & 7.68\
& Formula & 36.753 & 41.3 & 0.027 & 5.987 & 237.8 & 0.167 & 6.14$\times$ & 8.59\
& Table & 32.253 & 41.0 & 0.031 & 4.129 & 319.3 & 0.242 & 7.81$\times$ & 10.40\
vLLM & Text & 3.034 & 450.8 & 0.330 & 1.675 & 818.4 & 0.597 & 1.81$\times$ & 8.02\
& Formula & 2.626 & 464.7 & 0.381 & 1.277 & 955.4 & 0.783 & 2.06$\times$ & 9.04\
& Table & 2.881 & 465.1 & 0.347 & 1.207 & 1110.3 & 0.829 & 2.39$\times$ & 10.45\

**Throughput under concurrency.** Finally, we evaluate DFlash under different vLLM concurrency levels. As shown in Table 6, system throughput increases as concurrency grows, indicating improved GPU utilization from continuous batching. DFlash maintains more than $1.8\times$ speedup from concurrency 1 to 32, with the highest speedup of $2.26\times$ at concurrency 4. The speedup gradually decreases at higher concurrency because the GPU becomes increasingly saturated, leaving less idle compute for speculative decoding.

l ccc HHH c \[-1.0mm\] **Concurrency** & **AR Decoding** & **DFlash Decoding** & \[-1.0mm\] **Speedup**\
(lr)2-4 (lr)5-7 & Latency (s) $\downarrow$ & TPS & Page/s & Latency (s) $\downarrow$ & TPS & Page/s &\
$c=1$ & 3.032 & 466.9 & 0.330 & 1.408 & 1002.3 & 0.706 & 2.14$\times$\
$c=2$ & 3.761 / 2 & 707.4 & 0.532 & 1.785 / 2 & 1493.5 & 1.121 & 2.11$\times$\
$c=4$ & 5.915 / 4 & 900.0 & 0.676 & 2.615 / 4 & 2039.7 & 1.529 & 2.26$\times$\
$c=6$ & 7.625 / 6 & 1047.5 & 0.787 & 3.526 / 6 & 2262.8 & 1.702 & 2.16$\times$\
$c=8$ & 9.433 / 8 & 1127.6 & 0.848 & 4.452 / 8 & 2390.7 & 1.797 & 2.12$\times$\
$c=16$ & 15.657 / 16 & 1360.9 & 1.022 & 8.395 / 16 & 2539.8 & 1.906 & 1.87$\times$\
$c=32$ & 29.138 / 32 & 1462.6 & 1.098 & 16.162 / 32 & 2633.9 & 1.980 & 1.80$\times$\

## 7.2 Boundary Capability Evaluation

We first focus on the boundary capabilities of HunyuanOCR-1.5. Here, boundary capabilities include both newly introduced task abilities, such as ancient-script parsing, document-level multi-image QA, and output faithfulness evaluation, and previously supported abilities that are further monitored and strengthened with more fine-grained benchmarks, such as complex table parsing and structured chart parsing. Through Chronicles-OCR, ChartArena, TableVerse-5K, DUDE, MORE, and CHAOS-Bench, this section characterizes the capability boundary of HunyuanOCR-1.5 from long-tail scripts, complex structures, multi-image understanding, and reliability perspectives.

cll ccc **Model Type** & **Model** & **Size** & **Think-mode** & **Archaic Average** & **Mature Average**\
\[-0.8em\] Open-source\
General\
VLMs &  InternVL3.5-8B \[48\] & 8B & & 0.07 & 0.39\
&  InternVL3.5-A28B \[48\] & 241B-A28B & & 0.13 & 0.56\
&  Qwen3-VL-8B \[82\] & 8B & & 0.18 & 0.65\
&  Qwen3-VL-A22B \[82\] & 235B-A22B & & 0.19 & 0.66\
&  Qwen3.5-9B \[81\] & 9B & & 0.09 & 0.60\
&  Qwen3.5-A17B \[81\] & 397B-A17B & & 0.22 & <u>0.73</u>\
&  Gemma 4 31B it \[39\] & 31B & & 0.04 & 0.35\
&  MiniCPM-V 4.5 \[62\] & 8B & & 0.03 & 0.40\
&  Ovis2.6-30B-A3B \[70\] & 30B-A3B & & 0.11 & 0.51\
&  GLM-4.5V \[30\] & 108B-A12B & & 0.06 & 0.43\
&  Kimi K2.5 \[50\] & 1T & & <u>0.28</u> & 0.71\
(lr)1-6 \[-0.6em\] Proprietary\
General\
VLMs &  GPT-5 \[33\] & - & & 0.06 & 0.41\
&  Seed1.8 \[91\] & - & & 0.21 & 0.67\
&  Seed2.0 Pro \[92\] & - & & 0.18 & 0.71\
&  Seed2.0 Pro \[92\] & - & & 0.26 & 0.72\
&  MiMo-V2-Omni \[58\] & - & & 0.09 & 0.55\
&  Gemini 2.5 Pro \[36\] & - & & 0.08 & 0.52\
&  Gemini 3.1 Pro \[37\] & - & & 0.18 & 0.68\
&  Claude Opus 4.7 \[13\] & - & & 0.10 & 0.50\
(lr)1-6 \[-0.6em\] Expert\
OCR\
Models &  DeepSeek-OCR \[18\] & 3B-A0.5B & & 0.01 & 0.24\
&  dots.ocr \[110\] & 3B & & 0.05 & 0.47\
&  GLM-OCR \[31\] & 0.9B & & 0.06 & 0.38\
&  PaddleOCR-VL-1.6 \[75\] & 0.9B & & 0.05 & 0.41\
&  Unlimited-OCR \[105\] & 3B-A0.5B & & 0.01 & 0.21\
&  **HunyuanOCR-1.5** & 1B & & **0.54** & **0.79**\

**Chronicles-OCR.** Chronicles-OCR \[12\] evaluates ancient-script parsing, which is one of the key directions strengthened in HunyuanOCR-1.5. As shown in Table 7, HunyuanOCR-1.5 achieves SOTA performance within a 1B model, demonstrating substantially improved recognition ability on the seven historical forms of Chinese characters, historical documents, and ancient-script images. This result verifies that the data construction and training strategy for ancient scripts effectively improve the model’s perception of historical glyphs.

cl cc cc cc cc cc cc cc cc cc \[-0.8mm\] **Model\
Type** & \[-0.8mm\] **Model** & **bar** & **line** & **pie** & **radar** & **box plot** & **comb.** & **flowchart** & **mind map** & **Average**\
(lr)3-4 (lr)5-6 (lr)7-8 (lr)9-10 (lr)11-12 (lr)13-14 (lr)15-16 (lr)17-18 (lr)19-20 & & EN & ZH & EN & ZH & EN & ZH & EN & ZH & EN & ZH & EN & ZH & EN & ZH & EN & ZH & EN & ZH\
\[-0.3mm\] General\
Purpose\
VLMs &  Qwen2.5-VL-7B-Ins. \[79\] & 15.2 & 36.9 & 17.9 & 39.9 & 63.4 & 73.1 & 8.3 & 19.1 & 0.9 & 2.8 & 6.0 & 40.6 & 29.7 & 23.2 & 45.4 & 29.9 & 23.3 & 33.2\
&  InternVL3.5-8B \[48\] & 22.7 & 52.6 & 34.4 & 53.7 & 65.8 & 73.8 & 14.0 & 34.7 & 5.6 & 9.5 & 11.3 & 42.1 & 32.6 & 23.8 & 48.3 & 31.8 & 29.3 & 40.2\
&  Qwen3-VL-8B-Ins. \[82\] & 27.5 & 58.6 & 35.5 & <u>61.1</u> & 77.3 & <u>84.7</u> & 16.8 & 42.6 & 11.6 & 12.1 & 13.2 & 47.9 & <u>50.0</u> & <u>41.5</u> & <u>66.4</u> & <u>54.6</u> & 37.3 & 50.4\
&  Qwen3.5-9B \[81\] & 32.5 & 45.1 & 45.5 & 54.1 & **82.6** & 76.9 & 22.0 & 44.8 & 15.3 & 18.1 & 16.8 & 49.5 & 45.5 & 38.1 & 64.2 & 54.5 & <u>40.6</u> & 47.7\
\[-2mm\] Expert\
Chart\
Deplotting\
Models &  ChartAst (13B) \[8\] & 5.2 & – & 4.2 & – & 0.3 & – & 1.5 & – & 0.3 & – & 0.0 & – & – & – & – & – & 1.4 & –\
&  ChartVLM (8.3B) \[11\] & 11.2 & 5.3 & 11.5 & 4.3 & 12.9 & 8.2 & 2.1 & 5.0 & 0.7 & 0.4 & 4.1 & 4.4 & – & – & – & – & 5.3 & 3.5\
&  TinyChart (3B) \[101\] & 6.1 & 6.3 & 9.7 & 3.2 & 5.7 & 5.4 & 0.5 & 3.4 & 0.2 & 1.3 & 0.7 & 4.2 & – & – & – & – & 2.9 & 3.0\
&  ChartMoE (8B) \[10\] & 18.7 & 24.4 & 14.7 & 22.3 & 15.0 & 48.5 & 3.7 & 16.1 & 2.7 & 1.6 & 5.1 & 19.5 & 4.0 & – & 4.1 & – & 8.5 & 16.7\
&  ChartCoder (7B) \[9\] & 23.2 & 12.6 & 22.0 & 19.6 & 34.3 & 16.7 & 5.5 & 13.9 & 5.4 & 11.4 & 3.7 & 5.1 & 5.6 & – & 1.0 & – & 12.6 & 9.9\
&  RRVF (7B) \[85\] & 35.8 & <u>66.5</u> & 41.5 & 54.3 & 51.6 & 75.3 & 16.6 & 40.3 & 14.7 & 14.1 & 23.5 & 61.2 & 36.4 & 32.4 & **68.4** & **63.8** & 36.0 & <u>51.0</u>\
&  MSRL (7B) \[56\] & 32.7 & 45.2 & 35.2 & 34.3 & 41.2 & 67.9 & **25.9** & <u>48.0</u> & 11.2 & 13.0 & 16.7 & 35.2 & 23.2 & 12.4 & 31.0 & 18.8 & 27.1 & 34.3\
\[-0.3mm\] Expert\
OCR\
Models &  dots.mocr (3B) \[21\] & 28.3 & 40.9 & 41.8 & 60.1 & 68.8 & 78.3 & 20.3 & 43.1 & <u>24.1</u> & 16.0 & <u>26.9</u> & 47.1 & 26.2 & 20.6 & 28.7 & 19.6 & 33.1 & 40.7\
&  PaddleOCR-VL-1.5 (0.9B) \[74\] & 31.8 & 49.3 & 43.0 & 51.6 & 57.5 & 75.2 & 14.4 & 29.0 & 11.7 & 20.7 & 21.3 & 54.0 & – & – & – & – & 23.9 & 35.8\
&  PaddleOCR-VL-1.6 (0.9B) \[75\] & <u>39.9</u> & 56.8 & <u>53.5</u> & 57.6 & 59.7 & 80.9 & 19.1 & 35.3 & 10.9 & <u>31.4</u> & **28.6** & **65.5** & – & – & – & – & 27.5 & 41.7\
&  **HunyuanOCR-1.5** & **47.4** & **73.9** & **59.6** & **73.4** & <u>79.7</u> & **91.5** & <u>23.0</u> & **50.5** & **52.1** & **64.3** & & <u>61.7</u> & **67.8** & **64.2** & & & **48.9** & **64.1**\

**ChartArena.** ChartArena \[7\] provides a fine-grained evaluation of structured chart parsing. While the HunyuanOCR series already had basic chart parsing ability, HunyuanOCR-1.5 further improves its parsing of chart text, legends, axes, visual element relations, and chart semantics. As shown in Table 8, HunyuanOCR-1.5 reaches a performance level comparable to 8B-scale models with only a 1B model, indicating strong capability in structured chart understanding and semantic recovery.

cll ccc \[-0.4mm\] **Model Type** & \[-0.4mm\] **Model** & \[-0.4mm\] **Size** & \[-0.4mm\] **Release Date** & **TableVerse-5K**\
(lr)5-6 & & & & TEDS & TEDS-S\
Specialized Table\
Parsing Models & UniTable \[103\] & 125M & 2024.03 & 48.55 & 78.65\
& TRivia-3B \[99\] & 3B & 2025.12 & **78.15** & **85.41**\
\[-0.8em\] General\
VLMs &  GPT-4o \[32\] & - & 2024.05 & 63.62 & 76.41\
&  GPT-5 \[33\] & - & 2025.08 & 67.04 & 78.96\
&  Qwen2.5-VL-72B-Ins. \[79\] & 72B & 2025.02 & 75.23 & 82.65\
&  InternVL3.5-A28B \[48\] & 241B-A28B & 2025.08 & 76.08 & 84.96\
&  Qwen3-VL-A22B-Ins. \[82\] & 235B-A22B & 2025.10 & 78.26 & 84.23\
&  Seed1.8 (no-think) \[91\] & - & 2025.12 & **79.91** & 86.03\
&  Kimi K2.5 (no-think) \[50\] & 1T & 2026.02 & 78.75 & <u>86.95</u>\
&  Gemini 2.5 Pro \[36\] & - & 2025.03 & <u>79.46</u> & **87.13**\
\[-1.0em\] Expert\
OCR\
Models &  MonkeyOCR-pro-1.2B \[65\] & 1.2B & 2025.07 & 67.98 & 72.91\
&  MonkeyOCR-pro-3B \[65\] & 3B & 2025.07 & 72.26 & 77.04\
&  DeepSeek-OCR \[18\] & 3B-A0.5B & 2025.10 & 68.70 & 76.84\
&  POINTS-Reader \[71\] & 3B & 2025.08 & 72.03 & 81.13\
&  FD-RL \[25\] & 4B & 2025.11 & 74.31 & 80.51\
&  dots.ocr \[110\] & 3B & 2025.07 & 73.39 & 81.84\
&  PaddleOCR-VL \[76\] & 0.9B & 2025.10 & 77.55 & 84.08\
&  MinerU2.5 \[59\] & 1.2B & 2025.09 & 77.41 & 84.31\
&  PaddleOCR-VL-1.6 \[75\] & 0.9B & 2026.06 & <u>78.85</u> & <u>85.41</u>\
&  **HunyuanOCR-1.5** & 1B & 2026.07 & **79.37** & **86.05**\

**TableVerse-5K.** TableVerse-5K \[95\] evaluates table element parsing in complex table scenarios. Compared with table subsets in general document parsing benchmarks, this benchmark focuses more on table structure, cell content, row-column relations, and table reconstruction under complex layouts. As shown in Table 9, HunyuanOCR-1.5 achieves the best performance among expert OCR models on TableVerse-5K, showing that the model further enhances its capability in table structure parsing and complex table reconstruction.

**DUDE.** DUDE \[16\] evaluates document-level multi-image QA, where the model needs to retrieve information, aggregate evidence, and answer questions across multiple pages or images. This task goes beyond conventional single-image OCR and single-page document parsing, and is used here to examine whether an OCR-specialized VLM can extend toward document-level multi-image understanding. HunyuanOCR-1.5 achieves 54.64 on the DUDE validation set, which is close to the 56.41 result of the general multimodal model Qwen3.5-0.8B. This result indicates that, after multi-image data construction and training adaptation, HunyuanOCR-1.5 has acquired a certain degree of document-level multi-image QA capability and reaches a comparable level to a general-purpose VLM in this setting.

cll ccccccc **Model\
Type** & **Model** & **Size** & **Overall$\uparrow$** & Text$\uparrow$ & Formula$\uparrow$ & Table$\uparrow$ & Code$\uparrow$ & Catalog$\uparrow$ & Reading\
Order$\uparrow$\
\[-0.6mm\] General\
Purpose\
VLMs &  Qwen3-VL \[82\] & 2B & 83.56 & 92.02 & 65.45 & 65.21 & 92.38 & 93.76 & 92.53\
&  Qwen2.5-VL \[79\] & 3B & 83.93 & 89.36 & 84.48 & 68.27 & 86.69 & 92.54 & 82.23\
&  Gemini 3 \[38\] & - & 91.61 & **95.39** & 90.27 & 81.02 & 93.05 & **94.31** & 95.63\
(lr)1-10 \[-2.0mm\] Expert\
OCR\
Models &  MinerU2.5 \[59\] & 1.2B & 48.85 & 27.12 & 73.29 & 33.83 & 72.41 & 21.61 & 64.81\
&  DeepSeek-OCR 2 \[19\] & 3B-A0.5B & 82.91 & 85.27 & 75.67 & 61.63 & 92.26 & 88.26 & 94.36\
&  dots.ocr \[110\] & 3B & 84.31 & 94.45 & 90.77 & 39.81 & 95.38 & 88.26 & **97.18**\
&  Unlimited-OCR \[105\] & 3B-A0.5B & 84.90 & 86.75 & **92.22** & 50.89 & 97.45 & 85.95 & 96.17\
&  GLM-OCR \[31\] & 0.9B & 85.75 & 87.31 & 89.29 & **82.48** & 95.83 & 67.12 & 92.48\
&  PaddleOCR-VL \[76\] & 0.9B & 87.96 & 90.99 & 91.11 & 61.11 & 96.29 & 93.04 & 95.19\
&  PaddleOCR-VL-1.6 \[75\] & 0.9B & 89.88 & 90.28 & 89.16 & 76.46 & 97.47 & 92.86 & 93.05\
&  **HunyuanOCR-1.5** & 1B & **91.90** & 91.31 & 91.10 & 80.77 & **99.10** & 92.66 & 96.48\

**MORE.** MORE \[55\] evaluates low-resource multilingual parsing across 149 languages, focusing on low-resource languages and long-tail writing systems. As shown in Table 10, HunyuanOCR-1.5 achieves SOTA performance among OCR expert models on MORE. This result demonstrates that the low-resource language data produced by Agentic Data Flow effectively improves multilingual perception, and further validates the value of systematic data construction for low-resource OCR capability expansion.

| **Model**                | **Size** | **Page-avg Recall$\uparrow$** |
|:-------------------------|:---------|:-----------------------------:|
|  dots.ocr \[110\]        | 3B       |             3.02              |
|  GLM-OCR \[31\]          | 0.9B     |             5.75              |
|  PaddleOCR-VL-1.6 \[75\] | 0.9B     |             5.95              |
|  DeepSeek-OCR 2 \[19\]   | 3B-A0.5B |          <u>6.33</u>          |
|  MinerU2.5-Pro \[60\]    | 1.2B     |          <u>6.33</u>          |
|  **HunyuanOCR-1.5**      | 1B       |           **14.15**           |

Table 11: **Results on CHAOS-Bench.** We report the page-average recall of perturbed seen-text words, measuring output faithfulness under conflicts between visual evidence and language priors.

**CHAOS-Bench.** CHAOS-Bench is introduced in this work to evaluate output faithfulness and the model’s adherence to the seen-text principle. It modifies characters in selected words from academic paper images to create meaningless words, and then checks whether the model preserves these visually observed meaningless words in its parsed output. As shown in Table 11, HunyuanOCR-1.5 achieves the best result among compared models, with a page-average recall of 14.15. However, the absolute recall remains low, indicating that faithfully preserving visually observed but semantically invalid text is still a challenging problem for current OCR-centric VLMs. This result suggests that HunyuanOCR-1.5 is less biased toward language priors than existing models, but also highlights the need for further research on hallucination suppression and seen-text faithful generation.

Overall, these boundary capability evaluations show that the improvements of HunyuanOCR-1.5 are reflected not only in conventional OCR metrics, but also in more fine-grained boundary scenarios and reliability-oriented evaluations. Results on ancient scripts, low-resource languages, complex tables, structured charts, multi-image QA, and output faithfulness collectively demonstrate that Agentic Data Flow, the upgraded training recipe, and post-training optimization effectively promote the systematic improvement of HunyuanOCR-1.5 in both strengthened existing abilities and newly expanded capability boundaries.

## 7.3 Updates on Existing Benchmarks

cll cccccc **Model\
Type** & **Model** & **Size** & **Overall$\uparrow$** & **Text<sup>Edit</sup>$\downarrow$** & **Formula<sup>CDM</sup>$\uparrow$** & **Table<sup>TEDS</sup>$\uparrow$** & **Table<sup>TEDS_S</sup>$\uparrow$** & **Order<sup>Edit</sup>$\downarrow$**\
\[-1.8mm\] General\
Purpose\
VLMs &  InternVL3.5-241B \[48\] & 241B & 83.76 & 0.130 & 89.95 & 74.35 & 79.78 & 0.215\
&  Kimi K2.5 \[50\] & 1T & 84.53 & 0.107 & 83.50 & 80.76 & 84.00 & 0.211\
&  GPT-5.2 \[33\] & - & 86.59 & 0.114 & 88.21 & 82.95 & 87.93 & 0.193\
&  Qwen3-VL-235B \[82\] & 235B-A22B & 89.78 & 0.063 & 92.55 & 83.07 & 86.75 & 0.166\
&  Gemini 3 Flash \[38\] & - & 92.62 & 0.066 & 95.16 & 89.29 & 93.51 & 0.172\
&  Gemini 3 Pro \[38\] & - & 92.91 & 0.064 & **95.99** & 89.15 & 92.96 & 0.165\
&  Ovis2.6-30B-A3B \[70\] & 30B-A3B & 93.70 & **0.035** & 95.17 & 89.44 & 92.40 & 0.135\
(lr)1-9 \[-2.8mm\] End2End\
Expert\
OCR\
Models &  Mistral OCR \[64\] & - & 85.66 & 0.097 & 89.91 & 76.78 & 80.93 & 0.171\
&  olmOCR \[117\] & 7B & 85.74 & 0.139 & 88.10 & 83.00 & 87.17 & 0.216\
&  OCRVerse \[68\] & 4B & 88.60 & 0.063 & 89.61 & 82.44 & 86.27 & 0.163\
&  DeepSeek-OCR 2 \[19\] & 3B-A0.5B & 90.25 & 0.050 & 91.84 & 83.89 & 87.75 & 0.144\
&  dots.ocr \[110\] & 3B & 90.77 & 0.048 & 89.95 & 87.18 & 90.58 & 0.138\
&  HunyuanOCR \[41\] & 1B & 92.03 & 0.048 & 88.60 & <u>92.37</u> & <u>93.99</u> & 0.138\
&  FireRed-OCR \[28\] & 2B & 93.26 & <u>0.037</u> & 95.44 & 88.04 & 91.06 & 0.131\
&  ABot-OCR \[1\] & 2B & 93.30 & <u>0.037</u> & 94.86 & 88.69 & 91.87 & 0.137\
&  Logics-Parsing-v2 \[51\] & 4B & 93.33 & 0.041 & 95.65 & 88.42 & 91.98 & 0.137\
&  Qianfan-OCR \[78\] & 4.7B & 93.90 & 0.040 & 95.08 & 90.53 & 93.31 & 0.130\
&  Unlimited-OCR \[105\] & 3B-A0.5B & <u>93.92</u> & 0.042 & <u>95.79</u> & 90.16 & 93.32 & **0.129**\
&  **HunyuanOCR-1.5** & 1B & **94.74** & 0.039 & 94.50 & **93.67** & **94.71** & **0.129**\

After evaluating boundary capabilities, we further analyze the performance of HunyuanOCR-1.5 on existing evaluation dimensions already covered by HunyuanOCR-1.0. This part focuses on whether HunyuanOCR-1.5 can further improve or stably maintain its core OCR abilities, including end-to-end document parsing, text spotting, text image translation, information extraction, video subtitle extraction, and general OCR-aware QA.

llcccccccccc **Model Type** & **Model** & **Overall** & Art & Doc & Game & Hand & Ads & Receipt & Screen & Scene & Video\
Traditional\
Methods &  PaddleOCR \[73\] & 53.38 & 32.83 & 70.23 & 51.59 & 56.39 & 57.38 & 50.59 & 63.38 & 44.68 & 53.35\
&  BaiduOCR \[5\] & 61.90 & 38.50 & <u>78.95</u> & 59.24 & 59.06 & 66.70 & <u>63.66</u> & 68.18 & 55.53 & 67.38\
\[-0.6mm\] General\
Purpose\
VLMs &  Gemini 2.5 Pro \[36\] & 23.44 & 21.79 & 35.16 & 10.02 & 38.49 & 29.89 & 20.80 & 17.59 & 18.33 & 18.90\
&  Qwen3-VL-2B-Ins. \[82\] & 29.68 & 29.43 & 19.37 & 20.85 & 50.57 & 35.14 & 24.42 & 12.13 & 34.90 & 40.10\
&  Qwen3-VL-235B-A22B-Ins. \[82\] & 53.62 & 46.15 & 43.78 & 48.00 & 68.90 & 64.01 & 47.53 & 45.91 & 54.56 & 63.79\
&  Seed2.0 Pro \[92\] & 56.32 & 44.77 & 45.85 & 61.70 & 66.89 & 61.87 & 55.73 & 52.05 & 46.53 & 71.49\
&  Gemini 3.1 Pro \[37\] & 59.53 & 46.83 & 54.89 & 62.62 & 63.37 & 63.96 & 54.53 & 64.29 & 55.30 & 70.02\
&  Qwen3.5-A17B \[81\] & 59.76 & 44.92 & 52.56 & 58.16 & 71.54 & 67.42 & 55.98 & 62.58 & 56.11 & 68.56\
\[-0.1mm\] OCR\
Models &  PaddleOCR-VL-1.6 \[75\] & 61.95 & 41.36 & 72.20 & 58.56 & 70.61 & 65.24 & 61.85 & 63.63 & 54.60 & 69.52\
&  HunyuanOCR \[41\] & <u>70.92</u> & **56.76** & 73.63 & <u>73.54</u> & <u>77.10</u> & **75.34** & 63.51 & **76.58** & <u>64.56</u> & **77.31**\
&  **HunyuanOCR-1.5** & **71.40** & <u>53.21</u> & **79.43** & **75.84** & **78.40** & <u>75.03</u> & **65.22** & <u>74.51</u> & **65.12** & <u>76.09</u>\

**OmniDocBench.** For end-to-end document parsing, HunyuanOCR-1.5 achieves an Overall score of 94.74 on OmniDocBench v1.6, reaching the SOTA performance among end-to-end OCR expert models, as shown in Table 12. This result shows that HunyuanOCR-1.5 further improves full-page document parsing while preserving the lightweight end-to-end architecture, with strong performance on structured parsing dimensions such as text, tables, and reading order. It is worth noting that HunyuanOCR-series models tend to parse multi-line formulas in a unified manner, using begin/end-style LaTeX syntax to represent the complete formula. However, the current OmniDocBench matching protocol splits independent multi-line formulas into single-line units before matching. This GT matching strategy is not fully aligned with complete multi-line formula outputs from end-to-end models, and may underestimate their actual formula parsing capability. This observation suggests that the evaluation protocol for long and multi-line formulas still has room for further refinement.

**Spotting Benchmark.** For text spotting, HunyuanOCR-1.5 further improves over HunyuanOCR-1.0 on the in-house Spotting Benchmark, as shown in Table 13. In addition to regular text localization and recognition, HunyuanOCR-1.5 introduces negative-sample handling: when an input image contains no text, the model avoids producing hallucinated detection boxes and instead returns that no text is present. On an internal negative set of 1,000 text-free images, HunyuanOCR-1.5 achieves a no-text handling accuracy of 99.8%, substantially outperforming HunyuanOCR-1.0 at 78.1%. This ability is important for real-world OCR systems, where inputs do not always contain valid textual content.

**Text Image Translation.** We continue to monitor text image translation with DoTA and MMTIT, as shown in Table 14. DoTA mainly evaluates English-to-Chinese translation for printed document images, where HunyuanOCR-1.5 preserves a capability level close to HunyuanOCR-1.0, indicating no clear degradation on the existing document translation setting. In contrast, MMTIT covers more languages and more diverse visual scenarios. Under this more challenging multilingual and multi-scenario setting, HunyuanOCR-1.5 is further optimized to improve its adaptability to multilingual text image translation.

lcccc \[-0.6mm\] **Model** & **IE** & \[-0.6mm\] **Video Subtitles\
Extraction** & **OCRBench**\
(lr)2-3 (lr)5-5 & Cards & Receipts & & Acc.\
 DeepSeek-OCR \[18\] & 10.04 & 40.54 & 5.41 & 430\
 PP-ChatOCR \[72\] & 57.02 & 50.26 & 3.10 & -\
 Qwen3-VL-2B-Instruct \[82\] & 67.62 & 64.62 & 3.75 & 858\
 Seed-1.6-Vision \[90\] & 70.12 & 67.50 & 60.45 & <u>881</u>\
 Qwen3-VL-235B-A22B-Instruct \[82\] & 75.59 & 78.40 & 50.74 & **920**\
 Gemini 2.5 Pro \[36\] & 80.59 & 80.66 & 53.65 & 872\
 HunyuanOCR \[41\] & <u>92.29</u> & <u>92.53</u> & <u>92.87</u> & 860\
 **HunyuanOCR-1.5** & **92.40** & **92.55** & **93.07** & 861\

**IE, Video Subtitle Extraction, and OCRBench.** For information extraction, video subtitle extraction, and OCRBench, HunyuanOCR-1.5 largely maintains the capabilities established by HunyuanOCR-1.0, as shown in Table 15. Information extraction and video subtitle extraction correspond to practical OCR applications such as structured field extraction and subtitle recognition from video frames, while OCRBench monitors general OCR-aware QA ability. These results indicate that HunyuanOCR-1.5 expands its boundary capabilities without sacrificing its existing core OCR abilities.

Overall, HunyuanOCR-1.5 shows further improvements on end-to-end document parsing and text spotting, preserves its printed-document translation capability while improving multilingual and multi-scenario translation adaptability, and maintains strong performance on information extraction, video subtitle extraction, and general OCR-aware QA. These results demonstrate that the capability boundary expansion of HunyuanOCR-1.5 is achieved without compromising the practical OCR abilities established in HunyuanOCR-1.0.

# 8 Conclusion and Future Work

We present HunyuanOCR-1.5, a lightweight end-to-end OCR-specialized VLM that advances HunyuanOCR-1.0 toward two goals: *faster* inference and *broader* OCR capabilities. Without redesigning the validated backbone, HunyuanOCR-1.5 integrates DFlash speculative decoding for long structured OCR generation, achieving substantial speedups under both Transformers and vLLM while also supporting PC-side deployment via llama.cpp. Meanwhile, Agentic Data Flow, together with upgraded pretraining and post-training recipes, extends the model toward 4K-resolution perception, 128K-context understanding, multi-image QA, low-resource multilingual OCR, ancient-script recognition, chart/table parsing, and more faithful document generation. Through a capability-oriented evaluation tree, HunyuanOCR-1.5 demonstrates top-tier end-to-end document parsing performance, strong long-tail capability gains, and leading inference efficiency among compared OCR systems. We will release the model weights and training code to support reproducible research, user-side fine-tuning, and real-world deployment. Future work will further reduce high-resolution visual token redundancy, expand Agentic Data Flow toward continuous data-model co-evolution, and improve reliability for long and visually complex OCR generation.

## References

[1] Kaitao Jiang, Ruiyan Gong, Xiaolong Cheng, Kangning Niu, Tianlun Li, and Mu Xu. . , 2026.

[2] Diederik P Kingma and Jimmy Ba. Adam: A method for stochastic optimization. , 2014.

[3] Arindam Mitra, Luciano Del Corro, Guoqing Zheng, Shweti Mahajan, Dany Rouhana, Andres Codas, Yadong Lu, Wei-ge Chen, Olga Vrousgos, Corby Rosset, et al. : Toward generative teaching with agentic flows. , 2024.

[4] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In *Proceedings of Advances in Neural Information Processing Systems*, volume 30, 2017.

[5] Baidu. , 2025.

[6] Marianne Arriola, Aaron Gokaslan, Justin Chiu, Zhihan Yang, Zhixuan Qi, Jiaqi Han, Subham Sahoo, and Volodymyr Kuleshov. : Interpolating between autoregressive and diffusion language models. In *Proceedings of the International Conference on Learning Representations*, pages 50726–50753, 2025.

[7] Shangpin Peng, Gengluo Li, Xingyu Wan, Chengquan Zhang, Hao Feng, Binghong Wu, Huawen Shen, Weinong Wang, Ziyi Cai, Zhuotao Tian, Han Hu, Can Ma, and Yu Zhou. : Benchmarking chart parsing across languages, scenarios, and formats. , 2026.

[8] Fanqing Meng, Wenqi Shao, Quanfeng Lu, Peng Gao, Kaipeng Zhang, Yu Qiao, and Ping Luo. : A universal chart multimodal language model via chart-to-table pre-training and multitask instruction tuning. In *Findings of the Association for Computational Linguistics: ACL*, 2024.

[9] Xuanle Zhao, Xianzhen Luo, Qi Shi, Chi Chen, Shuo Wang, Zhiyuan Liu, and Maosong Sun. : Advancing multimodal large language model for Chart-to-Code generation. In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, 2025.

[10] Zhengzhuo Xu, Bowen Qu, Yiyan Qi, Sinan Du, Chengjin Xu, Chun Yuan, and Jian Guo. : Mixture of diversely aligned expert connector for chart understanding. In *Proceedings of the International Conference on Learning Representations*, 2025.

[11] Renqiu Xia, Hancheng Ye, Xiangchao Yan, Qi Liu, Hongbin Zhou, Zijun Chen, Botian Shi, Junchi Yan, and Bo Zhang. and ChartVLM: A versatile benchmark and foundation model for complicated chart reasoning. , 2025.

[12] Gengluo Li, Shangpin Peng, Xingyu Wan, Chengquan Zhang, Hao Feng, Xin Xu, Pian Wu, Bang Li, Zengmao Ding, Yongge Liu, et al. : A cross-temporal perception benchmark for the evolutionary trajectory of chinese characters. , 2026.

[13] Anthropic. . <https://www.anthropic.com/news/claude-opus-4-7>, 2026.

[14] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. : An open-source LLM reinforcement learning system at scale. In *Proceedings of Advances in Neural Information Processing Systems*, volume 38, pages 113222–113244, 2026.

[15] Yupu Liang, Yaping Zhang, Cong Ma, Zhiyang Zhang, Yang Zhao, Lu Xiang, Chengqing Zong, and Yu Zhou. Document image machine translation with dynamic multi-pre-trained models assembling. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 7084–7095, 2024.

[16] Jordy Van Landeghem, Rubèn Tito, Łukasz Borchmann, Michał Pietruszka, Pawel Joziak, Rafal Powalski, Dawid Jurkiewicz, Mickaël Coustaty, Bertrand Anckaert, Ernest Valveny, et al. Document understanding dataset and evaluation (DUDE). In *Proceedings of the IEEE International Conference on Computer Vision*, pages 19528–19540, 2023.

[17] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. : Pushing the limits of mathematical reasoning in open language models. , 2024.

[18] Haoran Wei, Yaofeng Sun, and Yukun Li. : Contexts optical compression. , 2025.

[19] Haoran Wei, Yaofeng Sun, and Yukun Li. : Visual causal flow. , 2026.

[20] Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, Chaofan Lin, Chen Dong, et al. : Pushing the frontier of open large language models. , 2025.

[21] Handong Zheng, Yumeng Li, Kaile Zhang, Liang Xin, Guangwei Zhao, Hao Liu, Jiayu Chen, Jie Lou, Jiyu Qiu, Qi Fu, et al. Multimodal OCR: Parse anything from documents. , 2026.

[22] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. : Speculative sampling requires rethinking feature uncertainty. In *Proceedings of the International Conference on Machine Learning*, pages 28935–28948, 2024.

[23] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. : Faster inference of language models with dynamic draft trees. In *Proceedings of the Conference on Empirical Methods in Natural Language Processing*, pages 7421–7432, 2024.

[24] Yuhui Li, Fangyun Wei, Chao Zhang, and Hongyang Zhang. : Scaling up inference acceleration of large language models via training-time test. In *Proceedings of Advances in Neural Information Processing Systems*, volume 38, pages 136737–136756, 2026.

[25] Yufeng Zhong, Lei Chen, Zhixiong Zeng, Xuanle Zhao, Deyang Jiang, Liming Zheng, Jing Huang, Haibo Qiu, Peng Shi, Siqi Yang, et al. Reading or reasoning? format decoupled reinforcement learning for document OCR. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 33164–33173, 2026.

[26] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, et al. : Experiences on scaling fully sharded data parallel. , 2023.

[27] Chengyue Wu, Hao Zhang, Shuchen Xue, Shizhe Diao, Yonggan Fu, Zhijian Liu, Pavlo Molchanov, Ping Luo, Song Han, and Enze Xie. : Efficient block-diffusion LLM. , 2025.

[28] Hao Wu, Haoran Lou, Xinyue Li, Zuodong Zhong, Zhaojun Sun, Phellon Chen, Xuanhe Zhou, Kai Zuo, Yibo Chen, Xu Tang, et al. . , 2026.

[29] Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, and Horace He. : A programming model for generating optimized attention kernels. , 2024.

[30] V Team, Wenyi Hong, Wenmeng Yu, Xiaotao Gu, Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, et al. and GLM-4.1V-Thinking: Towards versatile multimodal reasoning with scalable reinforcement learning. , 2025.

[31] Shuaiqi Duan, Yadong Xue, Weihan Wang, Zhe Su, Huan Liu, Sheng Yang, Guobing Gan, Guo Wang, Zihan Wang, Shengdong Yan, et al. . , 2026.

[32] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. . , 2024.

[33] Aaditya Singh, Adam Fry, Adam Perelman, Adam Tart, Adi Ganesh, Ahmed El-Kishky, Aidan McLaughlin, Aiden Low, AJ Ostrow, Akhila Ananthram, et al. . , 2025.

[34] Gemini Team, Petko Georgiev, Ving Ian Lei, Ryan Burnell, Libin Bai, Anmol Gulati, Garrett Tanzer, Damien Vincent, Zhufeng Pan, Shibo Wang, et al. : Unlocking multimodal understanding across millions of tokens of context. , 2024.

[35] Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, Katie Millican, et al. Gemini: A family of highly capable multimodal models. , 2023.

[36] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. : Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[37] Google. : A smarter model for your most complex tasks. <https://blog.google/innovation-and-ai/models-and-research/gemini-models/gemini-3-1-pro/>, 2026.

[38] Google. . <https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf>, 2026.

[39] Gemma Team, Sherif El Abd, Vaibhav Aggarwal, Robin Algayres, Alek Andreev, Olivier Bachem, Ian Ballantyne, Cormac Brick, Victor Cărbune, Michelle Casbon, et al. . , 2026.

[40] Wenhui Liao, Hongliang Li, Pengyu Xie, Xinyu Cai, Yufan Shen, Yi Xin, Qi Qin, Shenglong Ye, Tianbin Li, Ming Hu, et al. : Training-free acceleration for document parsing vision-language model with hierarchical speculative decoding. , 2026.

[41] Hunyuan Vision Team, Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng, Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, et al. . , 2025.

[42] Ling Team, Anqi Shen, Baihui Li, Bin Hu, Bin Jing, Cai Chen, Chao Huang, Chao Zhang, Chaokun Yang, Cheng Lin, et al. : Scaling reinforcement learning for trillion-scale thinking model. , 2025.

[43] Baode Wang, Biao Wu, Weizhen Li, Meng Fang, Zuming Huang, Jun Huang, Haozhe Wang, Yanjie Liang, Ling Chen, Wei Chu, et al. : Layout aware reinforcement learning for scanned document parsing. , 2025.

[44] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to GPT-4V? closing the gap to commercial multimodal models with open-source suites. , 67(12):220101, 2024.

[45] Weiyun Wang, Zhe Chen, Wenhai Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Jinguo Zhu, Xizhou Zhu, Lewei Lu, Yu Qiao, and Jifeng Dai. Enhancing the reasoning ability of multimodal large language models via mixed preference optimization. , 2024.

[46] Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, et al. Expanding performance boundaries of open-source multimodal models with model, data, and test-time scaling. , 2024.

[47] Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. : Exploring advanced training and test-time recipes for open-source multimodal models. , 2025.

[48] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. : Advancing open-source multimodal models in versatility, reasoning, and efficiency. , 2025.

[49] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. : Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 24185–24198, 2024.

[50] Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, SH Cai, Yuan Cao, Y Charles, HS Che, Cheng Chen, Guanduo Chen, et al. : Visual agentic intelligence. , 2026.

[51] Xiangyang Chen, Shuzhao Li, Xiuwen Zhu, Yongfan Chen, Fan Yang, Cheng Fang, Lin Qu, Xiaoxiao Xu, Hu Wei, and Minggang Wu. Technical Report. , 2025.

[52] Xin An, Jingyi Cai, Xiangyang Chen, Huayao Liu, Peiting Liu, Peng Wang, Bei Yang, Xiuwen Zhu, Yongfan Chen, Yan Gao, et al. Technical Report. , 2026.

[53] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. : Benchmarking long-context document understanding with visualizations. In *Proceedings of Advances in Neural Information Processing Systems*, volume 37, pages 95963–96010, 2024.

[54] Gengluo Li, Chengquan Zhang, Yupu Liang, Huawen Shen, Yaping Zhang, Pengyuan Lyu, Weinong Wang, Xingyu Wan, Gangyan Zeng, Han Hu, et al. : A multilingual and multi-scenario benchmark with cognition-perception-reasoning guided text-image machine translation. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 16593–16602, 2026.

[55] Long Xu, Binghong Wu, Tinghao Yu, Hao Feng, Zhenyu Huang, Haoqing Jiang, Yunhao Wang, Shuo Huang, and Feng Zhang. : A multilingual document parsing benchmark and evaluation. In *Proceedings of the International Conference on Machine Learning*, 2026.

[56] Lei Chen, Xuanle Zhao, Zhixiong Zeng, Jing Huang, Liming Zheng, Yufeng Zhong, and Lin Ma. Breaking the SFT plateau: Multimodal structured reinforcement learning for Chart-to-Code generation. , 2025.

[57] Haris Riaz, Sourav Sanjukta Bhabesh, Vinayak Arannil, Miguel Ballesteros, and Graham Horwood. : Meta-prompting-driven agentic scaffolds for diverse synthetic data generation. In *Findings of the Association for Computational Linguistics: ACL*, pages 18770–18803, 2025.

[58] Xiaomi Corporation. : See, hear, act in the agentic era. <https://mimo.xiaomi.com/mimo-v2-omni>, 2026.

[59] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. : A decoupled vision-language model for efficient high-resolution document parsing. In *Proceedings of the 64th Annual Meeting of the Association for Computational Linguistics (ACL 2026)*, pages 13–42, 2026.

[60] Bin Wang, Tianyao He, Linke Ouyang, Fan Wu, Zhiyuan Zhao, Tao Chu, Yuan Qu, Zhenjiang Jin, Weijun Zeng, Ziyang Miao, et al. : Pushing the limits of data-centric document parsing at scale. , 2026.

[61] Hejun Dong, Junbo Niu, Bin Wang, Weijun Zeng, Wentao Zhang, and Conghui He. : Rethinking document OCR as inverse rendering via diffusion decoding. , 2026.

[62] Tianyu Yu, Zefan Wang, Chongyi Wang, Fuwei Huang, Wenshuo Ma, Zhihui He, Tianchi Cai, Weize Chen, Yuxiang Huang, Ranchi Zhao, et al. : Cooking efficient MLLMs via architecture, data, and training recipe. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 11704–11715, 2026.

[63] Zhangwei Gao, Zhe Chen, Erfei Cui, Yiming Ren, Weiyun Wang, Jinguo Zhu, Hao Tian, Shenglong Ye, Junjun He, Xizhou Zhu, et al. : A flexible-transfer pocket multimodal model with 5% parameters and 90% performance. , 2(1):1–17, 2024.

[64] Mistral AI Team. : Free online AI OCR tool to extract text. <https://www.mistralocr.com>, 2025.

[65] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Zidun Guo, Jiarui Zhang, Xinyu Wang, and Xiang Bai. : Document parsing with a structure-recognition-relation triplet paradigm. , 2025.

[66] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim M Alabdulmohsin, et al. : NaViT, a Vision Transformer for any aspect ratio and resolution. In *Proceedings of Advances in Neural Information Processing Systems*, volume 36, pages 2252–2274, 2023.

[67] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. : on the hidden mystery of OCR in large multimodal models. , 67(12), 2024.

[68] Yufeng Zhong, Lei Chen, Xuanle Zhao, Wenkang Han, Liming Zheng, Jing Huang, Deyang Jiang, Yilin Cao, Lin Ma, and Zhixiong Zeng. : Towards holistic OCR in end-to-end vision-language models. , 2026.

[69] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, et al. : Benchmarking diverse PDF document parsing with comprehensive annotations. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, 2025.

[70] Shiyin Lu, Yang Li, Yu Xia, Yuwei Hu, Shanshan Zhao, Yanqing Ma, Zhichao Wei, Yinglun Li, Lunhao Duan, Jianshan Zhao, Yuxuan Han, Haijun Li, et al. . , 2025.

[71] Yuan Liu, Zhongyin Zhao, Le Tian, Haicheng Wang, Xubing Ye, Yangxiu You, Zilin Yu, Chuhan Wu, Zhou Xiao, Yang Yu, et al. : Distillation-free adaptation of vision-language models for document conversion. In *Proceedings of the Conference on Empirical Methods in Natural Language Processing*, 2025.

[72] PaddleOCR. , 2025.

[73] Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, et al. . , 2025.

[74] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. : Towards a multi-task 0.9B VLM for robust in-the-wild document parsing. , 2026.

[75] Zelun Zhang, Hongen Liu, Suyin Liang, Yubo Zhang, Yiqing Xiang, Jiaxuan Liu, Ting Sun, Manhui Lin, Yue Zhang, Changda Zhou, et al. : Expanding the frontier of document parsing with under-optimized region refinement and progressive post-training. , 2026.

[76] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. : Boosting multilingual document parsing via a 0.9B ultra-compact vision-language model. , 2025.

[77] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. : An imperative style, high-performance deep learning library. In *Proceedings of Advances in Neural Information Processing Systems*, volume 32, 2019.

[78] Daxiang Dong, Mingming Zheng, Dong Xu, Chunhua Luo, Bairong Zhuang, Yuxuan Li, Ruoyun He, Haoran Wang, Wenyu Zhang, Wenbo Wang, et al. : A unified end-to-end model for document intelligence. , 2026.

[79] Shuai Bai, Keqin Chen, Xuejing Liu, et al. Technical Report. , 2025.

[80] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. : Enhancing vision-language model’s perception of the world at any resolution. , 2024.

[81] Qwen Team. : Towards native multimodal agents, February 2026.

[82] Shuai Bai, Yuxuan Cai, et al. Technical Report. , 2025.

[83] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. : A versatile vision-language model for understanding, localization, text reading, and beyond. , 2023.

[84] Jiacai Liu, Yingru Li, Yuqian Fu, Jiawei Wang, Qian Liu, and Zhuo Jiang. : Demystifying RL collapse from the training-inference mismatch, 2025.

[85] Yang Chen, Yufan Shen, Wenxuan Huang, Sheng Zhou, Qunshu Lin, Xinyu Cai, Zhi Yu, Jiajun Bu, Botian Shi, and Yu Qiao. : Visual reinforcement learning with reasoning, rendering, and visual feedback. , 2025.

[86] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. , 2021.

[87] Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, and Jianfeng Gao. On the rollout-training mismatch in modern RL systems. In *Proceedings of NeurIPS Workshop on Efficient Reasoning*, 2025.

[88] Shuang Cheng, Yihan Bian, Dawei Liu, Yuhua Jiang, Yihao Liu, Linfeng Zhang, Qian Yao, Zhongbo Tian, Wenhai Wang, Qipeng Guo, et al. : A synergistic diffusion-autoregression paradigm for scalable sequence generation. In *Findings of the Association for Computational Linguistics: ACL 2026*, pages 22058–22075, 2026.

[89] Shangpin Peng, Senqiao Yang, Li Jiang, and Zhuotao Tian. Mitigating object hallucinations via sentence-level early intervention. In *Proceedings of the IEEE International Conference on Computer Vision*, pages 635–646, 2025.

[90] Seed. Seed1.6, 2025.

[91] Bytedance Seed. : Towards generalized real-world agency. , 2026.

[92] Bytedance Seed. : Towards intelligence frontier for real-world complexity. , 2026.

[93] Yuqi Liu, Bohao Peng, Zhisheng Zhong, Zihao Yue, Fanbin Lu, Bei Yu, and Jiaya Jia. : Reasoning-chain guided segmentation via cognitive reinforcement. , 2025.

[94] Heming Xia, Zhe Yang, Qingxiu Dong, Peiyi Wang, Yongqi Li, Tao Ge, Tianyu Liu, Wenjie Li, and Zhifang Sui. Unlocking efficiency in large language model inference: A comprehensive survey of speculative decoding. In *Findings of the Association for Computational Linguistics: ACL*, pages 7655–7671, 2024.

[95] Gengluo Li, Shangpin Peng, Chengquan Zhang, Binghong Wu, Hao Feng, Weinong Wang, Pengyuan Lyu, Huawen Shen, Xingyu Wan, Zhuotao Tian, Han Hu, Can Ma, and Yu Zhou. : A structured optimization framework for table parsing. , 2026.

[96] Renqiu Xia, Haoyang Peng, Hancheng Ye, Mingsheng Li, Xiangchao Yan, Peng Ye, Botian Shi, Yu Qiao, Junchi Yan, and Bo Zhang. : On the schema, metric, and augmentation for visual chart understanding. , 2026.

[97] Geewook Kim, Teakgyu Hong, Moonbin Yim, JeongYeon Nam, Jinyoung Park, Jinyeong Yim, Wonseok Hwang, Sangdoo Yun, Dongyoon Han, and Seunghyun Park. document understanding transformer. In *Proceedings of the European Conference on Computer Vision*, 2022.

[98] Ankush Gupta, Andrea Vedaldi, and Andrew Zisserman. Synthetic data for text localisation in natural images. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 2315–2324, 2016.

[99] Junyuan Zhang, Bin Wang, Qintong Zhang, Fan Wu, Zichen Wen, Jialin Lu, Junjie Shan, Ziqi Zhao, Shuya Yang, Ziling Wang, et al. : Self-supervised fine-tuning of vision-language models for table recognition. In *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition*, pages 33196–33206, 2026.

[100] Dingfeng Shi, Jingyi Cao, Qianben Chen, Weichen Sun, Weizhen Li, Hongxuan Lu, Fangchen Dong, Tianrui Qin, King Zhu, Minghao Liu, et al. : Automated generation of agentic tasks. , 2025.

[101] Liang Zhang, Anwen Hu, Haiyang Xu, Ming Yan, Yichen Xu, Qin Jin, Ji Zhang, and Fei Huang. : Efficient chart understanding with visual token merging and program-of-thoughts learning. In *Proceedings of the 2024 conference on empirical methods in natural language processing*, 2024.

[102] Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, et al. Transformers: State-of-the-art natural language processing. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations*, pages 38–45, 2020.

[103] ShengYun Peng, Aishwarya Chakravarthy, Seongmin Lee, Xiaojing Wang, Rajarajeswari Balasubramaniyan, and Duen Horng Chau. : Towards a unified framework for table recognition via self-supervised pretraining. , 2024.

[104] Shangpin Peng, Weinong Wang, Zhuotao Tian, Senqiao Yang, Xing Wu, Haotian Xu, Chengquan Zhang, Takashi Isobe, Baotian Hu, and Min Zhang. : A unified paradigm for dynamic preference optimization of LLMs. , 2025.

[105] Youyang Yin, Huanhuan Liu, Qunyi Xie, Chaorun Liu, Shiqi Yang, Shaohua Wang, Zhanlong Liu, Hao Zou, Jinyue Chen, Shu Wei, et al. Unlimited OCR works. , 2026.

[106] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. , 2020.

[107] Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D Lee, Deming Chen, and Tri Dao. : Simple LLM inference acceleration framework with multiple decoding heads. In *Proceedings of the 41st International Conference on Machine Learning*, pages 5209–5235, 2024.

[108] Jian Chen, Yesheng Liang, and Zhijian Liu. : Block diffusion for flash speculative decoding. , 2026.

[109] Xu Zhong, Elaheh ShafieiBavani, and Antonio Jimeno Yepes. : Data, model, and evaluation. In *Proceedings of the European Conference on Computer Vision*, 2020.

[110] Yumeng Li, Guang Yang, Hao Liu, Bowen Wang, and Colin Zhang. dots.ocr: Multilingual document layout parsing in a single vision-language model. , 2025.

[111] Yongkun Du, Zhineng Chen, Yazhen Xie, Weikang Bai, Hao Feng, Wei Shi, Yuchen Su, Can Huang, and Yu-Gang Jiang. : Unified text and formula recognition with 0.1B parameters. , 2025.

[112] Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, and Gabriel Synnaeve. Better & faster large language models via multi-token prediction. , 2024.

[113] Tencent Hunyuan. . <https://github.com/Tencent-Hunyuan/Hunyuan-0.5B>, 2025.

[114] Yaniv Leviathan, Matan Kalman, and Yossi Matias. Fast inference from transformers via speculative decoding. In *Proceedings of the International Conference on Machine Learning*, pages 19274–19286, 2023.

[115] Georgi Gerganov and llama.cpp contributors. .cpp – run LLM inference in C/C++. <https://github.com/ggml-org/llama.cpp>, 2023. GitHub repository.

[116] Shangbang Long, Xin He, and Cong Yao. Scene text detection and recognition: The deep learning era. , 129(1):161–184, 2021.

[117] Jake Poznanski, Aman Rangapur, Jon Borchardt, Jason Dunkelberger, Regan Huff, Daniel Lin, Christopher Wilhelm, Kyle Lo, and Luca Soldaini. : Unlocking trillions of tokens in PDFs with vision language models. , 2025.

[118] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, 2023.

[119] Xumeng Wen, Zihan Liu, Shun Zheng, Zhijian Xu, Shengyu Ye, Zhirong Wu, Xiao Liang, Yang Wang, Junjie Li, Ziming Miao, et al. Reinforcement learning with verifiable rewards implicitly incentivizes correct reasoning in base LLMs. , 2025.

[120] Qintong Zhang, Bin Wang, Victor Shea-Jay Huang, Junyuan Zhang, Zhengren Wang, Hao Liang, Conghui He, and Wentao Zhang. Document parsing unveiled: Techniques, challenges, and prospects for structured information extraction. , 2024.

\
Supplementary Material\

# Overview

This material provides supplementary details to the main paper, organized as follows:

- \(A\) **Detailed Model Architecture**

- \(B\) **Recommended Instruction**

- \(C\) **CHAOS-Bench**

- \(D\) **Reinforcement Learning Details**

  - (D.1) RL Setup

  - (D.2) RL Reward Design

  - (D.3) RL Dynamics

  - (D.4) Task-wise Performance Improvements

- \(E\) **Qualitative Examples**

# A Detailed Model Architecture

**Native-resolution visual encoder.** The visual encoder is based on Hunyuan-ViT, a native-resolution Vision Transformer \[106, 66\]. It preserves the original aspect ratio of input images and encodes visual patches under their native spatial layout, which is important for OCR inputs with diverse shapes such as long receipts, dense documents, tables, charts, and scene-text images.

**Adaptive MLP connector.** The adaptive MLP connector bridges the visual encoder and the language model. It performs learnable pooling and projection over high-resolution visual features, compressing dense visual patches into compact visual tokens while preserving key text-dense and layout-sensitive regions.

**Lightweight language model.** The language component is a lightweight Hunyuan-0.5B \[113\] with a dense Transformer architecture \[4\]. It takes visual tokens and instruction tokens as input and autoregressively generates OCR outputs. XD-RoPE \[80, 41, 86\] is used to model text, height, width, and time dimensions, enabling unified reasoning over text sequences, document layouts, and multi-image or temporal inputs.

Overall, HunyuanOCR-1.5 keeps a fully end-to-end formulation. Given images and instructions, it directly generates task-specific outputs such as recognized text, spotting results, Markdown documents, HTML tables, LaTeX formulas, chart descriptions, and document-grounded answers.

# B Recommended Instruction

Table 16 summarizes the recommended instruction prompts for each task supported by HunyuanOCR-1.5, along with their English explanations for reference. We recommend using the Chinese instruction prompts directly to ensure the stability and reproducibility of benchmarking results.

Specifically, HunyuanOCR-1.5 newly supports Spotting outputs in the JSON format. For the ancient-text recognition benchmark Chronicles-OCR \[12\], we adopt the *Parsing v* prompt; for the chart deplotting benchmark ChartArena \[7\], we adopt the *Parsing iii* prompt. For OmniDocBench \[69\], we adopt the *Parsing iv* prompt, and for DoTA \[15\], we adopt the *Translation i* prompt.

C1.6cm C0.3cm L5.75cm L5.75cm **Task** & **\#** & **Instruction Prompt** & **Explanation**\
**Spotting** & *i* & 检测并识别图片中的文字，将文本坐标格式化输出。 & Detect and recognize text in the image, and output the text coordinates in a formatted manner.\
(lr)2-4 & *ii* & 检测并识别图中所有的文字行，请按从上到下、从左到右的阅读顺序进行识别。输出格式为 JSON 数组，每个元素必须包含：“box”: \[xmin, ymin, xmax, ymax\]（坐标需归一化到 \[0, 1000\] 范围内）；“text”: “识别出的文字内容”。注意：请直接输出 JSON 数组，不要包含任何多余的描述性文字。 & Detect and recognize all text lines in the image in reading order (top-to-bottom, left-to-right). Output a JSON array where each element must contain: “box”: \[xmin, ymin, xmax, ymax\] (coordinates normalized to the \[0, 1000\] range); “text”: “recognized text content”. Note: output the JSON array directly, without any additional descriptive text.\

**Parsing** & *i* & 识别图片中的公式，用 LaTeX格式表示。 & Identify the formula in the image and represent it using LaTeX format.\
(lr)2-4 & *ii* & 把图中的表格解析为 HTML。 & Parse the table in the image into HTML.\
(lr)2-4 & *iii* & 解析图中的图表，对于流程图使用 Mermaid 格式表示，其他图表使用 Markdown 格式表示。 & Parse the chart in the image; use Mermaid format for flowcharts and Markdown for other charts.\
(lr)2-4 & *iv* & 提取文档图片中正文的所有信息用 markdown 格式表示，其中页眉、页脚部分忽略，表格用 html 格式表达，文档中公式用 LaTeX格式表示，按照阅读顺序组织进行解析。 & Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using LaTeX format, and the parsing should be organized according to the reading order.\
(lr)2-4 & *v* & 提取图中的文字。 & Extract the text in the image.\

**Information\
Extraction** & *i* & 输出 $\mathrm{Key}$ 的值。 & Output the value of $\mathrm{Key}$.\
(lr)2-4 & *ii* & 提取图片中的: \[‘key1’,‘key2’, …\] 的字段内容，并按照 JSON 格式返回。 & Extract the content of the fields: \[‘key1’,‘key2’, …\] from the image and return it in JSON format.\
(lr)2-4 & *iii* & 提取图中的字幕。 & Extract the subtitles from the image.\
**Translation** & *i* & 先解析文档，再将文档内容翻译为中文，其中页眉、页脚忽略，公式用 LaTeX格式表示，表格用html格式表示。 & First parse the document, then translate its content into Chinese. Ignore headers and footers; represent equations in LaTeX; and render tables in HTML format.\
(lr)2-4 & *ii* & 提取图中文字，并将其翻译成中文/英文。 & Extract all text from the image and translate it into Chinese/English.\

# C CHAOS-Bench Annotation Details

CHAOS-Bench is designed to evaluate whether OCR-centric VLMs can faithfully preserve visually observed text of the provided images when visual evidence conflicts with language priors. The annotation process starts from document pages rendered by a PDF rendering tool. Annotators first parse the rendered page and select valid words from the page content. For each selected word, annotators modify part of its characters directly on the rendered image, transforming the original meaningful word into a meaningless visual word. For example, the word *document* can be modified into *dacument*. In this way, the perturbed word remains visually similar to the original word but no longer forms a semantically valid word, creating a controlled conflict between the visual evidence and the language prior.

![](images/f1b2eaa7b291062dfb38546b048aa0d8fca7eb1ec2756eff9eea419d13b1cd4e.webp)

Figure 5: **CHAOS-Bench annotation process.** Annotators modify characters in rendered document images to create meaningless perturbed words, record the word locations and before/after text, and use the perturbed pages to evaluate seen-text faithfulness under conflicts between visual evidence and language priors.

As illustrated in Fig. 5, each edited page is saved as a perturbed image, together with annotation metadata including the location of each modified word, the original word, and the corresponding perturbed word. These annotations allow us to evaluate whether a model output faithfully contains the visually observed perturbed word. A model that strictly follows the seen-text principle should reproduce the perturbed word in its parsed output, while a model biased toward language priors may recover the original meaningful word or generate another plausible word that does not appear in the image. CHAOS-Bench has been released as part of the HunyuanOCR benchmark suite at: <https://github.com/Tencent-Hunyuan/HunyuanOCR/tree/main/benchmarks/CHAOS-Bench>.

# D Reinforcement Learning Details

## D.1 RL Setup

The detailed training setup for RL is listed in Table 17. We adopt a constant learning rate schedule with the Adam \[2\] optimizer, a large global batch size, and long-context settings. For rollout generation, we use a temperature of $1.0$ with full-vocabulary sampling (i.e., top-$p = 1.0$ and top-$k = -1$), and sample $n = 16$ responses per prompt to obtain a diverse set of candidates for advantage calculation and policy updates. All RL experiments are performed on a cluster of GPUs with TFLOPS of BF16 compute equivalent to about 30 A100 GPUs, utilizing PyTorch 2.10.0 \[77\] and CUDA 12.9.

Compared with HunyuanOCR, HunyuanOCR-1.5 differs substantially in its RL configuration. First, we adopt a **vLLM** \[118\] inference backend together with an **FSDP** \[26\] training backend, in preparation for open-sourcing the training pipeline. Beyond infrastructure, we place particular emphasis on both the *effectiveness* and the *stability* of RL training. For *effectiveness*, we use a larger rollout size ($n=16$) to sample a more diverse set of candidate responses, adopt a larger learning rate ($4\times10^{-6}$) for more aggressive optimization, and enlarge the input context length to support higher-resolution images and a broader range of tasks. For *stability*, we observe that even for a 1B-parameter model, the train–inference mismatch phenomenon \[84, 87\] is non-negligible and has a noticeable impact on the final performance, and thus deserves careful treatment. To this end, we switch the RL algorithm to **IcePop** \[42\], incorporate a KL loss term, and enlarge the training batch size to stabilize policy updates. In addition, we replace top-$k$ sampling in HunyuanOCR \[41\] with **full-vocabulary rollout sampling**, so as to remove the distributional discrepancy between the training and inference backends induced by truncated sampling \[20\]. More detailed design considerations and empirical analyses of the RL configuration are provided in Sec. D.3.

|   **Group**    | **Setting**              | **Value**        |
|:--------------:|:-------------------------|:-----------------|
|    *Model*     | Tensor Parallelism (TP)  |                  |
|                | Micro batch size / GPU   |                  |
|                | PPO mini-batch size      |                  |
| *Optimization* | Training batch size      |                  |
|                | Optimizer                | Adam             |
|                | Learning rate            | $4\times10^{-6}$ |
|                | LR schedule              | Constant         |
|                | Warm-up steps            |                  |
|   *Sequence*   | Sequence length          |                  |
|                | Max prompt length        |                  |
|                | Max response length      |                  |
| *RL Algorithm* | Advantage estimator      | IcePop           |
|                | Imp. ratio cap range     | $[0.2,\, 5.0]$   |
|                | Use KL in reward         | False            |
|                | Use KL loss              | True             |
|                | KL loss coefficient      |                  |
|                | Entropy coefficient      |                  |
|   *Rollout*    | Samples per prompt ($n$) |                  |
|                | Temperature              |                  |
|                | Top-$p$                  |                  |
|                | Top-$k$                  | $-1$             |
|     *Data*     | Training data size       | 50K              |
|   *Backend*    | Inference backend        | vLLM             |
|                | Training backend         | FSDP             |
|                | Param offload            | True             |
|                | Optimizer offload        | True             |
|                | Model dtype              | bfloat16         |
|                | Rollout dtype            | bfloat16         |

Table 17: **Reinforcement Learning Training Configuration of HunyuanOCR-1.5.**

## D.2 RL Reward Design

In this subsection, we provide a detailed description of the reward design used in the reinforcement learning (RL) training of HunyuanOCR-1.5, serving as a supplement to Sec. 5.3 in the main text. We first describe the overall reward computation flow, and then detail the reward for each task type.

Given a prompt $p$ and a rollout response $r$, the reward is computed as soon as $r$ is generated, rather than waiting until all rollouts have finished, which substantially improves training efficiency. We first apply the degeneration-suppression reward described in Sec. 5.3.4: an overlong or repetitive response is penalized immediately and does not enter the subsequent stages, which removes redundant computation for degenerate rollouts. The remaining responses are then routed by task type, and the corresponding task-specific reward is computed for each of them. The following paragraphs describe the reward of each task in detail.

**Spotting.** Text spotting requires joint bounding-box localization and text recognition. We first detect the format of the response, supporting both the new JSON output format introduced in HunyuanOCR-1.5 and the original HunyuanOCR format, and then extract the predicted boxes $\mathcal{B}_{p}$ and the ground-truth boxes $\mathcal{B}_{g}$ accordingly. Each predicted box $b_p\in\mathcal{B}_{p}$ is assigned to a ground-truth box $b_g\in\mathcal{B}_{g}$ by maximizing the Intersection over Union (IoU). For a matched pair with texts $t_{p}$ and $t_{g}$ (obtained by applying a shared text-normalization step to $b_p$ and $b_g$), the pair-level reward is computed as

$$\begin{equation}
    s
    =
    1 - \frac{\mathrm{EditDist}(t_{p}, t_{g})}{\max\!\left(|t_{p}|,\, |t_{g}|\right)}\,.
\end{equation}$$ Any unmatched prediction or ground-truth box is scored against an empty string, contributing $s=0$ (equivalently, a normalized distance of $1$) to the average. The final reward is the mean pair-level score across all evaluated pairs, providing a balanced measure of both localization and recognition accuracy. The full procedure of text spotting reward computation is summarized in Algorithm 1.

**Inputs:** rollout response *response*, reference answer *ref_answer*, IoU threshold $\tau$ (default $0.5$). **Output:** spotting reward $R\in[0,1]$. $\mathcal{B}_{p}\leftarrow\textsc{ParseBoxes}(\textit{response})$,$\mathcal{B}_{g}\leftarrow\textsc{ParseBoxes}(\textit{ref\_answer})$ <span style="color: gray">$\triangleright$ format-aware box parsing</span> $\mathcal{M}\leftarrow\emptyset$;$S\leftarrow 0$;$c\leftarrow 0$ <span style="color: gray">$\triangleright$ matched GT set, total pair reward, counter</span> $b_{g}^{\ast}\leftarrow\arg\max_{b_{g}\in\mathcal{B}_{g}\setminus\mathcal{M}}\textsc{IoU}(b_{p},b_{g})$ $t_{p}\leftarrow\textsc{Norm}(b_{p}.\text{text})$,$t_{g}\leftarrow\textsc{Norm}(b_{g}^{\ast}.\text{text})$ <span style="color: gray">$\triangleright$ text normalization</span> $s\leftarrow 1-\dfrac{\mathrm{EditDist}(t_{p},t_{g})}{\max(|t_{p}|,\,|t_{g}|)}$ <span style="color: gray">$\triangleright$ Eq. 13: matched pair</span> $\mathcal{M}\leftarrow\mathcal{M}\cup\{b_{g}^{\ast}\}$ $s\leftarrow 0$ <span style="color: gray">$\triangleright$ unmatched prediction: compared against empty text</span> $S\leftarrow S+s$;$c\leftarrow c+1$ $S\leftarrow S+0$;$c\leftarrow c+1$ <span style="color: gray">$\triangleright$ unmatched GT box: $s=0$</span> $R\leftarrow S/(c+\epsilon)$ <span style="color: gray">$\triangleright$ mean pair-level reward</span> $\textsc{Clamp}(R,0,1)$

**Parsing.** For document parsing, the output may simultaneously contain plain text, tables, and charts, whose correctness is not well captured by a single text-level metric. Following Sec. 5.3.2, we parse the response and the reference into a plain-text part and a set of special elements, score the plain text with a normalized edit-distance reward and each special element (table or chart) with its element-specific reward, and combine them into the structure-aware parsing reward of Eq. 8. The overall procedure is summarized in Algorithm 2.

**Inputs:** rollout response *response*, reference answer *ref_answer*, weights $\lambda_{1},\lambda_{2}$. **Output:** parsing reward $R_{\text{parse}}$. $(u_{p},\mathcal{E}_{p})\leftarrow\textsc{Split}(\textit{response})$,$(u_{g},\mathcal{E}_{g})\leftarrow\textsc{Split}(\textit{ref\_answer})$ <span style="color: gray">$\triangleright$ plain text $u$, special elements $\mathcal{E}$</span> $R_{\text{text}}\leftarrow 1-\textsc{NormEditDist}(u_{p},u_{g})$ <span style="color: gray">$\triangleright$ plain-text reward</span> $\{(e_{j}^{p},e_{j}^{g})\}_{j=1}^{M}\leftarrow\textsc{PairElements}(\mathcal{E}_{p},\mathcal{E}_{g})$ <span style="color: gray">$\triangleright$ align pred/GT elements in order; missing side $\to$ empty</span> $S\leftarrow 0$ $R_{\text{elem}}\leftarrow 0.5\,R_{\text{content}}(e_{j}^{p},e_{j}^{g}) + 0.5\,R_{\text{struct}}(e_{j}^{p},e_{j}^{g})$ <span style="color: gray">$\triangleright$ destylized content + 1D-probe structure</span> <span style="color: gray">$\triangleright$ $e_{j}^{g}$ is a chart</span> $R_{\text{elem}}\leftarrow \textsc{SCRM\_mAP}(e_{j}^{p},e_{j}^{g})$ <span style="color: gray">$\triangleright$ CSV conversion + order-invariant matching</span> $S\leftarrow S + R_{\text{elem}}$ $R_{\text{parse}}\leftarrow \lambda_{1}\,R_{\text{text}} + \lambda_{2}\,\dfrac{S}{M}$ <span style="color: gray">$\triangleright$ Eq. 8</span> $R_{\text{parse}}$

**Visual question answering.** For visual question answering, the reward is a binary consistency judgment produced by an LLM-as-a-judge, which decides whether the model answer is semantically consistent with the reference answer and assigns $1$ or $0$ accordingly. The judging prompt is given in the box below.

**\# Task Description**\
You are given a question and two candidate answers: the `[Standard Answer]` and the `[Model Answer]`. Your goal is to determine whether the two are consistent in their core semantics.

**\# Procedure**

1.  **Extract the core information.** From each answer, extract the key content that directly addresses the question. Ignore irrelevant pleasantries, prefixes, and summary statements.

2.  **Judge consistency.**

    - *Semantic consistency (default criterion):* the core information of the two answers should convey the same meaning. Differences in wording, order, and level of detail are allowed, provided they do not alter the meaning, omit key information, or cause misunderstanding.

    - *Character-level consistency (strict criterion):* when the question requires exact transcription (e.g., “What is the text in the image?”), the two answers must match exactly in characters and important punctuation.

3.  **Output.**

    - *Reasoning:* briefly explain in one sentence why the answers are judged “consistent” or “inconsistent”.

    - *Judgement:* output `Judgement: 1` if consistent, otherwise `Judgement: 0`.

`[Question]`: {question}\
`[Standard Answer]`: {gt}\
`[Model Answer]`: {answer}\

**Translation.** For text-image translation, the reward is a soft score in $[0,5]$ produced by an LLM-as-a-judge, which rates the model translation against the reference along semantic accuracy, fluency, cultural adequacy, and terminology consistency. The score is then normalized to $[0,1]$. The judging prompt is given below.

You are given a **target language**, a **source text** (which may contain multiple source languages), a **reference translation**, and the **scoring criteria and rubric** (0–5 points). Following the format of the **scoring example** and referring to the reference translation, score the model translation. Output only “Reasoning” and “Final score”, and nothing else.

**Scoring criteria**

1.  **Semantic accuracy:** faithfully conveys the meaning of the source.

2.  **Fluency:** reads naturally in the target language.

3.  **Cultural adequacy:** wording is appropriate for the target-language culture.

4.  **Terminology consistency:** technical terms and widely recognized names are preserved correctly.

**Scoring rubric (0–5 points).** Score strictly, with higher scores for higher-quality translations. Semantic accuracy is fundamental: other dimensions cannot exceed the semantic-accuracy score. Use the reference translation as an anchor: on par with the reference may receive $4$; exceeding it may receive $4.0$–$5.0$. If the model answer contains image descriptions, format changes, or a restatement of the source, ignore them and evaluate only the extracted translation. Numbers and LaTeX formulas need not be translated.

- **Very poor (0):** severe errors unrelated to the source, or harmful content (e.g., large-scale missing content or incomprehensible output).

- **Poor (1):** no severe errors and essentially harmless, but low quality on key dimensions (e.g., wrong key-term translation, many missing or mistranslated key contents, or hard to understand).

- **Fair (2):** basically meets the requirements with minor errors, such as a few wrong non-technical words, errors in less-known names, or slight loss of non-essential content.

- **Good (3):** good on all dimensions, fluent and accurate, faithfully conveying the source meaning with context-appropriate wording.

- **Very good (4.0–5.0):** high accuracy and fluency, fully conforming to target-language usage, with proper cultural adaptation and near-perfect performance on all dimensions.

**Question**: {question}\
**Target language**: {reference}\
**Source text**: {text}\
**Reference translation**: {gt}\
**Model translation**: {answer}

**Repeated fragment detection.** As part of the degeneration-suppression reward, we detect tail repetition in the response: a short unit of length at most *max_unit* that repeats at least *min_repeats* times consecutively at the end of the sequence. Only the tail is inspected to keep the cost low, which makes the check suitable for frequent calls during generation. A response flagged by this detector receives a reward of zero. The procedure is summarized in Algorithm 3.

**Inputs:** text *text*, minimum repeats *min_repeats* (default $8$), maximum unit length *max_unit* (default $256$). **Output:** boolean flag indicating tail repetition. $n\leftarrow|\textit{text}|$ <span class="smallcaps">False</span> $\textit{upper}\leftarrow\min(\textit{max\_unit},\ \lfloor n/\textit{min\_repeats}\rfloor)$ $\textit{unit}\leftarrow\textit{text}[\,n-\ell:n\,]$ <span style="color: gray">$\triangleright$ candidate repeating unit at the tail</span> **continue** $\textit{ok}\leftarrow\textsc{True}$ $\textit{ok}\leftarrow\textsc{False}$;**break** <span class="smallcaps">True</span> <span style="color: gray">$\triangleright$ a short unit repeats $\ge\textit{min\_repeats}$ times at the tail</span> <span class="smallcaps">False</span>

## D.3 RL Dynamics

![](images/497bb0c7bfb3e43a2c5eb3e0ed57882504aa6ca6f93272a2ee807c63ac025184.webp)

Figure 6: **Training dynamics of the exploratory RL experiments for HunyuanOCR-1.5.** Each panel reports a different training metric: reward (`critic/rewards/mean`), train–inference mismatch (`actor/rollout_vs_train/probs_diff/mean`), policy entropy (`actor/entropy`), KL loss (`actor/kl_loss`), gradient norm (`actor/grad_norm`), and response length (`response_length/mean`). Exp A–C are exploratory runs, while Exp D is the finalized training configuration.

In this subsection, we discuss the training dynamics observed during the early-stage RL experiments, and how these observations motivated the adjustments that led to our final training configuration. The dynamics of each main training runs are provided in Fig. 6. The horizontal axis denotes the training iteration, and the vertical axis of each panel reports a different training metric. Among the four runs, Exp A to Exp C are exploratory experiments, while Exp D is the finalized training configuration. Their configurations are summarized in Table 18, where each experiment is described by its difference from the previous one.

| **Exp** | **Configuration / difference from the previous experiment** |
|:--:|:---|
| Exp A | Baseline from HunyuanOCR: $\text{bs}=256$, $\text{lr}=1\times10^{-6}$, $\text{kl\_coef}=0$, $n=8$ |
| Exp B | $\text{lr}=1\times10^{-5}$ |
| Exp C | $\text{lr}=4\times10^{-6}$, $\text{kl\_coef}=0.001$, $n=16$, updated training data |
| Exp D | $\text{bs}=512$, rollout-based sampling and filtering of the training data |

Table 18: **Configuration of the exploratory RL experiments.** Each row lists the change relative to the previous experiment; unlisted settings are inherited.

We start from the RL training configuration of HunyuanOCR \[41\] and design Exp A, shown as the red curves in Fig. 6. For the HunyuanOCR-1.5 SFT model, both `kl_loss` and `rewards/mean` stay almost flat throughout training, indicating that the model barely improves under this configuration. To understand this behavior, we further compare the model weights before and after training in terms of their change ratio and similarity, and find that the weights change only marginally. This suggests that the model is effectively stuck, which motivates us to study the effect of a larger learning rate.

We then design Exp B, raising the learning rate to $1\times10^{-5}$ while keeping other settings unchanged. As shown by the blue curves, `rewards/mean` is consistently higher than in Exp A, indicating more effective optimization. However, `kl_loss` grows substantially, and the train–inference mismatch metric `probs_diff/mean` rises, indicating that training stability degrades. This instability is itself a problem that needs to be addressed.

To improve stability, we design Exp C, lowering the learning rate to $4\times10^{-6}$ and adding a KL loss together with a larger sample count $n$ to regularize the updates. Note that this step also updates the training data, so `rewards/mean` is not directly comparable with the earlier experiments. As shown by the green curves, `probs_diff/mean` remains stable, `entropy` decreases steadily, and `kl_loss` rises smoothly and settles at a reasonable level, indicating improved training stability. Nevertheless, `rewards/mean` shows no clear gain, so the training effectiveness is still unsatisfactory and calls for further refinement.

Finally, we design Exp D, replacing the training data with the data obtained by the sampling-and-filtering strategy described in the main text and enlarging the batch size to $512$. As shown by the orange curves, `rewards/mean` improves substantially, indicating clearly more effective training, while `kl_loss` and `probs_diff/mean` remain stable and vary more smoothly than in Exp C, indicating better stability as well. Based on these observations, we adopt this configuration as our final RL setup, which realizes the balance between *effectiveness* and *stability* targeted in Sec. D.1.

## D.4 Task-wise Performance Improvements

Benefiting from the effective and stable RL training described above, HunyuanOCR-1.5 achieves consistent improvements over SFT checkpoint across a broad range of tasks. As shown in Table 19, the RL stage improves the model on end-to-end document parsing, text spotting, ancient-script recognition, structured chart parsing, and video subtitle extraction, covering both core OCR abilities and boundary capabilities. These gains show that the reward system described in Sec. D.2 provides useful and discriminative signals across task types, and that the training configuration converges toward a well-balanced improvement rather than favoring any single task.

| **Stage** | **OmniDocBench v1.6** | **Spotting** | **Chronicles-OCR** | **ChartArena** | **Video Subtitle** |
|:---|:--:|:--:|:--:|:--:|:--:|
| SFT | 92.92 | 70.1 | 0.50 / 0.73 | 47.1 / 62.2 | 92.4 |
| RL | 94.74 | 71.4 | 0.54 / 0.79 | 48.9 / 64.1 | 93.1 |
| $\Delta$ | +1.82 | +1.3 | +0.04 / +0.06 | +1.8 / +1.9 | +0.7 |

Table 19: **Task-wise performance improvements from RL training.** We compare the SFT checkpoint with the final RL model of HunyuanOCR-1.5 across five representative benchmarks.

# E Qualitative Examples

In this section, we present a set of qualitative examples to illustrate the newly supported capabilities and characteristic scenarios of HunyuanOCR-1.5.

![](images/61852ed6df43821c3d5edb0e218c644c2af06627e80c005cbcb083d2b21113c7.webp)

Figure 7: **Qualitative example on Chronicles-OCR [12].** HunyuanOCR-1.5 is able to handle the historical forms of Chinese characters, historical documents, and ancient-script images.

![](images/f97ab909fa9d3ddcb0b21988e2c27cdeda4bfded8fc91ad13c5bd4d9e5bede52.webp)

Figure 8: **Qualitative example on Chronicles-OCR [12].** HunyuanOCR-1.5 is able to handle the historical forms of Chinese characters, historical documents, and ancient-script images.

![](images/40a151192b03e6b6fadd26a870b5b702fc93125a6a00036f8005f44673b6fcf7.webp)

Figure 9: **Qualitative example on ChartArena [7].** HunyuanOCR-1.5 is able to parse charts across diverse chart families, visual scenarios, and languages.

![](images/34e0060e684ec28768c7ea3197670417cebcae0db4b8a7cf072dc04329963110.webp)

Figure 10: **Qualitative example on ChartArena [7].** HunyuanOCR-1.5 is able to parse charts across diverse chart families, visual scenarios, and languages.

![](images/e57b5390618841635df1d08feb67a7d980872b0b676c05a33af79fa914b35c1a.webp)

Figure 11: **Qualitative example on TableVerse-5K [95].** HunyuanOCR-1.5 is able to parse tables with diverse structures, styles, and content types.

![](images/d709ec181100db2b1c6b677652a5f95bfee92378da1ff8e547b696bac86e2a1b.webp)

Figure 12: **Qualitative example on TableVerse-5K [95].** HunyuanOCR-1.5 is able to parse tables with diverse structures, styles, and content types.
