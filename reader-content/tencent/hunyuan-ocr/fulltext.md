---
id: tencent:hunyuan-ocr
title: HunyuanOCR Technical Report
source_url: https://arxiv.org/abs/2511.19575v2
source_sha256: dd28a2955502cfcceae37f3102b9f24f1ec4493450e59c13afb38ee437ecb57d
arxiv_id: 2511.19575
arxiv_version: v2
arxiv_eprint_sha256: 9908ecc7c2cbf5bbf08f2ee728f120337c25b73fe1765dd0236446d587403e07
arxiv_main_tex: main.tex
---
# HunyuanOCR Technical Report

**Tencent Hunyuan Vision Team**

**Abstract**

This paper presents HunyuanOCR, a commercial-grade, open-source, and lightweight (1B parameters) Vision-Language Model (VLM) dedicated to OCR tasks. The architecture comprises a Native Vision Transformer (ViT) and a lightweight LLM connected via an MLP adapter. HunyuanOCR demonstrates superior performance, outperforming commercial APIs, traditional pipelines, and larger models (e.g., Qwen3-VL-4B). Specifically, it surpasses current public solutions in perception tasks (Text Spotting, Parsing) and excels in semantic tasks (IE, Text Image Translation), securing first place in the ICDAR 2025 DIMT Challenge (Small Model Track). Furthermore, it achieves state-of-the-art (SOTA) results on OCRBench among VLMs with fewer than 3B parameters.

HunyuanOCR achieves breakthroughs in three key aspects: 1) Unifying Versatility and Efficiency: We implement comprehensive support for core capabilities, including spotting, parsing, IE, VQA, and translation within a lightweight framework. This addresses the limitations of narrow “OCR expert models" and inefficient “General VLMs". 2) Streamlined End-to-End Architecture: Adopting a pure end-to-end paradigm eliminates dependencies on pre-processing modules (e.g., layout analysis). This fundamentally resolves error propagation common in traditional pipelines and simplifies system deployment. 3) Data-Driven and RL Strategies: We confirm the critical role of high-quality data and, for the first time in the industry, demonstrate that Reinforcement Learning (RL) strategies yield significant performance gains in OCR tasks.

HunyuanOCR is officially open-sourced on HuggingFace. We also provide a high-performance deployment solution based on vLLM, placing its production efficiency in the top tier. We hope this model will advance frontier research and provide a solid foundation for industrial applications.

|     |                                                 |
|:---:|:------------------------------------------------|
|     | <https://huggingface.co/tencent/HunyuanOCR>     |
|     | <https://github.com/Tencent-Hunyuan/HunyuanOCR> |

![](images/593f6a3c4e16991c9d58c51ab6c5aab53eb35400cc9831c4715f6b8377494be7.webp)

Figure 1: Performance comparison of HunyuanOCR and other SOTA models.

# 1 Introduction

Modern Optical Character Recognition (OCR) \[31, 40\] is a fundamental technology of artificial intelligence that continues to play an important role in promoting digitalization and industrial automation. Traditionally, OCR has mainly focused on extracting text from scanned document images and converting it into machine-readable data. In recent years, with the rapid development of deep learning and multimodal large language model technologies \[62, 6, 57, 29\], advanced OCR systems have broken through the limitations of scanned documents, now handling diverse layouts, casually captured images, and multilingual as well as handwritten text. Simultaneously, the scope of OCR tasks has expanded to include more challenging capabilities such as complex document parsing, end-to-end information extraction, text-centric visual question answering, and text image translation. Driven by technological innovation, the applications of intelligent OCR have permeated various aspects of industry and everyday life. For example, in office and educational settings \[3\], OCR enables functions such as literature translation and subject-specific tutoring. In the healthcare field \[54\], OCR facilitates the digital archiving of medical records and correlation analysis, supporting the provision of valuable treatment and health management advice to patients. Even more significantly, OCR systems fill a critical gap in acquiring high-quality corpora for Large Language Models, acting as an essential instrument for unlocking the content of specialized books and historical archives \[59\].

To address diverse application requirements, the industry has long adopted pipeline-based frameworks, including PaddleOCR \[12\], EasyOCR \[20\], and MMOCR \[21\]. These approaches construct a sequential processing pipeline by integrating multiple compact expert models, offering benefits such as high modularity and the capacity for task-specific optimization. As a result, they exhibit considerable flexibility in applications like text spotting, document parsing, and translation. Nevertheless, the cascaded structure of multiple models introduces inherent drawbacks, including error propagation and elevated development and maintenance overhead. Recently, with the progress in visual-language models (VLMs), a number of specialized open-source models for OCR and document parsing have been introduced, such as MonkeyOCR \[24\], Dots.OCR \[15\], MinerU2.5 \[36\], and PaddleOCR-VL \[13\]. These efforts aim to enhance parsing accuracy through large-scale modeling. However, due to the limited robustness of current open-source models in handling complex layouts and lengthy text sequences, many still depend on a preliminary layout analysis module \[50, 61\] to detect document elements, with the VLM subsequently parsing content within localized regions. While this hybrid design improves usability to some degree, it has yet to fully exploit the potential of VLMs for end-to-end joint inference and unified multi-task modeling.

This report introduces HunyuanOCR, a novel open-source multilingual VLM designed for OCR that delivers commercial-grade performance. Departing from conventional pipeline-based frameworks, HunyuanOCR adopts an end-to-end VLM architecture, establishing a unified foundation for multi-task learning that effectively overcomes long-standing challenges such as error propagation and high maintenance costs. As summarized in Table 1, our model demonstrates significant advantages across four key dimensions: 1) Comprehensive Capability Coverage: HunyuanOCR supports an extensive range of tasks beyond basic document parsing, including text spotting, end-to-end receipt information extraction, video subtitle recognition, text-centric visual question answering (VQA), as well as multilingual recognition and translation. By integrating these diverse capabilities into a unified modeling framework, it addresses complex and varied application needs, establishing itself as one of the most comprehensive OCR expert models in the open-source community. 2) High Inference Efficiency: Built upon the native Hunyuan VLM architecture, the model contains only 1B parameters while maintaining high computational efficiency. This compact design ensures low latency and makes it suitable for on-device deployment, meeting the practical requirements of resource-constrained environments. 3) Superior Performance: HunyuanOCR outperforms leading open-source alternatives on core benchmarks; for instance, it surpasses MinerU2.5 and PaddleOCR-VL on the OmniDocBench for document parsing. It also excels in specialized tasks—exceeding Qwen3-VL-4B \[4\] in text image translation and information extraction, and outperforming PaddleOCR 3.0 and certain commercial Cloud OCR APIs in text spotting tasks. 4) Enhanced Usability and Unified Modeling: The end-to-end VLM architecture enables unified task modeling within a single framework, allowing diverse OCR tasks to be accomplished through a single inference based on natural language instructions. This design eliminates the need for complex model cascading and post-processing, significantly lowering the technical barrier and offering a streamlined, user-friendly solution for diverse application scenarios.

The HunyuanOCR model adopts an efficient, compact architecture that connects a 0.4B-parameter native-resolution Vision Transformer (ViT) \[51\] to a 0.5B-parameter Hunyuan Large Language Model (LLM) \[19\] via a learnable pooling MLP adapter. The model is trained following the mainstream two-stage paradigm for VLMs. The first stage, pre-training, involves four steps: vision-language alignment, multi-modal pre-training, long-context pre-training, and application-oriented SFT. This stage utilizes a mixture of large-scale open-source data, synthetic element-level data, and high-quality, end-to-end application-oriented data (e.g., complex long-document parsing and text image translation), totaling approximately 200 million high-quality samples. The second stage, post-training, employs the online reinforcement learning algorithm GRPO with task-specific reward mechanisms, significantly improving the model’s accuracy and stability in challenging scenarios such as complex document parsing and text image translation.

This study demonstrates the substantial potential of the end-to-end VLM paradigm when applied to OCR-specific tasks. We attribute the success of HunyuanOCR to two principal insights. First, during pre-training, exposing the model to high-quality, application-aligned data proves critical for performance—especially in complex and long-text document parsing, as well as in text image translation tasks. Second, the design of targeted online reinforcement learning strategies, combined with an emphasis on data diversity and quality, leads to significant gains in OCR-specific VLMs. These improvements are most pronounced in challenging settings such as intricate layout understanding and knowledge-intensive tasks including visual question answering and image-based translation.

# 2 Related Work

The evolution of Optical Character Recognition (OCR) technology, traceable to the 1950s, has exhibited distinct developmental phases. In the initial stage (1950s–1980s), OCR systems were primarily based on template matching and feature engineering, focusing on basic text recognition in scanned documents. The 1990s witnessed a significant breakthrough with the maturation of machine learning theory, as statistical methods such as Hidden Markov Models (HMMs) \[16\] and Support Vector Machines (SVMs) \[11\] were widely adopted, substantially improving recognition accuracy. Entering the 21st century, rapid advances in deep learning catalyzed a paradigm shift in OCR: system architectures have progressively transitioned from traditional modular frameworks to the current paradigm of unified processing enabled by vision-language models.

## 2.1 Traditional OCR Systems

Traditional OCR systems typically employ a highly modularized pipeline architecture. Depending on the requirements of specific application scenarios, such systems often incorporate several core processing modules with distinct functionalities, primarily including, but not limited to: deep learning-based text detection, text recognition, document layout analysis, named entity recognition, and optional text translation modules. Over the past few decades, significant research efforts have been devoted to this direction. Through continuous innovation, numerous models have been developed \[62, 25, 26, 6, 48, 32, 23, 33, 22, 58\], substantially enhancing the accuracy and robustness of each functional module.

Nevertheless, conventional OCR systems still suffer from two fundamental limitations that require urgent resolution. First, at the architectural level, these solutions generally rely on cascading multiple independent functional modules, resulting in highly complex system structures. Taking a typical document parsing task as an example, a fully functional system typically requires integrating at least five key subsystems: a high-precision text detection module, a multilingual text recognition engine, a fine-grained layout analysis component, a specialized mathematical formula recognition module, and a structured table recognition unit. This modular stacking design not only increases deployment complexity and maintenance costs but also requires specialized personnel to perform coordinated tuning of each component. Second, during inference, the multi-stage cascaded processing flow leads to progressive error amplification through a “pipeline effect." Specifically, inaccuracies in text detection can degrade input quality for subsequent recognition modules, while layout analysis errors may cause incorrect ordering of text blocks. These early-stage inaccuracies ultimately compromise the accuracy and usability of the system’s final output. Consequently, traditional OCR systems often fail to meet practical requirements when handling complex scenarios such as documents with overlapping text or non-standard layouts.

## 2.2 Vision-Language Models

With the rapid advancement of deep learning, large language models (LLMs) \[14, 44, 8, 28, 41, 9\] have achieved remarkable breakthroughs in natural language processing (NLP). Subsequently, VLMs \[27, 2, 4, 9, 53\], which align information across multiple modalities, have demonstrated exceptional capabilities in cross-modal understanding and generation. These models typically employ unified neural network architectures, enabling efficient handling of complex cognitive tasks such as visual recognition, textual comprehension, and multimodal reasoning. The advantages of this paradigm are twofold. First, architecturally, the unified network design supports synergistic multi-task processing, allowing a single model to perform diverse tasks in an end-to-end manner. Second, by leveraging the inherent reasoning abilities of LLMs, this architecture achieves substantial performance gains, particularly in cognition-intensive applications.

### 2.2.1 General Vision-Language Models

Current mainstream general vision-language models, such as Gemini \[9\] and Qwen-VL \[4\], have demonstrated strong OCR capabilities. These models exhibit robust text perception, accurately recognizing both printed and handwritten text while effectively handling complex scenarios involving irregular layouts, low-resolution images, and multilingual content. However, their large parameter size introduces two notable limitations in practical applications. First, inference requires substantial GPU memory and computational resources. Second, they often fail to meet the stringent low-latency requirements of real-world business scenarios.

### 2.2.2 OCR-Specific Vision-Language Models

To address the aforementioned technical constraints, the development of lightweight, specialized vision-language models for OCR has emerged as a promising solution. Pioneering approaches such as Nougat \[7\] and StructText-V3 \[34\] attempted to achieve end-to-end processing for document parsing and information extraction within a unified model. Subsequent models including Dolphin \[17\], MonkeyOCR \[24\], Dots.OCR \[15\], MinerU2.5 \[36\], and PaddleOCR-VL \[13\] have drawn inspiration from traditional OCR pipelines. These methods typically first perform layout detection \[61, 50\] using a dedicated model or a repurposed vision-language model, followed by unified recognition of text blocks, formulas, and tables. While these approaches reduce system complexity and improve accuracy compared to traditional pipelines by leveraging the generalization capability of vision-language models, they remain susceptible to error propagation from the layout analysis stage and fail to fully exploit the benefits of end-to-end optimization.

In contrast, the proposed HunyuanOCR model demonstrates substantial advantages in both technical architecture and application effectiveness across three key dimensions:

1\) Fully end-to-end architecture: HunyuanOCR employs a purely end-to-end design that eliminates error accumulation from cascaded processing. This architecture maximizes the potential of end-to-end learning through a systematically optimized training paradigm. From an engineering perspective, the model completes entire workflows in a single inference pass, significantly improving operational efficiency in real-world applications.

2\) Comprehensive functional coverage: Leveraging the unified task-handling capability of vision-language models, HunyuanOCR supports not only basic document parsing and text spotting but also advanced functionalities, including information extraction, visual question answering, and cross-lingual translation. Notably, it provides extensive multilingual support for hundreds of global languages, making it one of the most functionally complete specialized OCR solutions available.

3\) Superior performance benchmarking: HunyuanOCR achieves exceptional performance, with key metrics significantly surpassing current state-of-the-art models and matching or exceeding the standards of leading commercial OCR APIs.

# 3 Model Design

![](images/1ed572f9a92c55d6c3cd97776eb42bb8eecfb2fb8f0f969f424ca3e267d6d304.webp)

Figure 2: The Architecture of HunyuanOCR: An end-to-end framework integrating Native Resolution Visual Encoder, Adaptive MLP Connector, and a Lightweight Language Model for diverse OCR tasks, including: spotting, parsing, information extraction, visual question answering, and text image translation.

HunyuanOCR features a collaborative architecture comprising three core modules: a Native Resolution Visual Encoder, an Adaptive MLP Connector, and a Lightweight Language Model.

**Native Resolution Visual Encoder (Hunyuan-ViT)** is built upon the SigLIP-v2-400M pre-trained model \[51\]. By incorporating a hybrid generative-discriminative joint training strategy, it significantly enhances the model’s ability to comprehend complex visual semantics. The encoder natively supports arbitrary input resolutions through an adaptive patching mechanism that preserves the original aspect ratio, making it particularly suitable for challenging scenarios involving extreme aspect ratios such as long-text documents. The image is divided into patches according to its native proportions, and all patches are processed by the Vision Transformer (ViT) with global attention. This design avoids image distortion and detail loss, leading to notable improvements in text recognition accuracy for difficult cases, including long text lines, extensive documents, and low-quality scans.

**Adaptive MLP Connector** acts as a bridge between the visual and linguistic domains, implementing a core learnable pooling operation. It employs spatial-dimension adaptive content compression to reduce the sequence length of tokens generated from the visual encoder’s high-resolution feature maps, effectively minimizing redundancy. During this process, the module preserves critical semantic information from key areas, such as text-dense regions, thereby achieving an efficient and precise projection of visual features into the input space of the language model.

**Lightweight Language Model** is based on the densely architected Hunyuan-0.5B model \[19\]. It incorporates XD-RoPE, which deconstructs the conventional RoPE \[49\] into four independent subspaces: text, height, width, and time. This design establishes a native alignment mechanism that bridges 1D text sequences, 2D page layouts, and 3D spatiotemporal information, enabling the model to handle both complex layout parsing (e.g., multi-column recognition) and cross-page document analysis with logical reasoning.

**End-to-End Optimization.** In contrast to other specialized vision-language OCR models, HunyuanOCR employs a fully end-to-end paradigm for both training and inference. By scaling high-quality, application-oriented data and leveraging reinforcement learning optimization, the system eliminates the need for post-processing and the associated error accumulation typical of pipeline-based architectures. It demonstrates superior robustness in challenging scenarios such as mixed-layout document understanding.

# 4 Data Construction

## 4.1 Task Design

Capitalizing on the architectural advantages of vision-language models, HunyuanOCR integrates various OCR tasks into a single, unified paradigm. This enables one model to address multiple high-frequency tasks across the OCR domain.

### 4.1.1 Spotting

As a fundamental OCR capability, text spotting requires precise localization and recognition of text within images. HunyuanOCR adopts a standardized instruction template for this task, using the fixed prompt: “Detect and recognize text in the image, and output the text coordinates in a formatted manner.” This instruction guides the model to output both line-level text content and corresponding coordinate information. To ensure machine-parsable responses, a structured output format is defined: `<ref>text</ref><quad>(x1,y1),(x2,y2)</quad>`. Here, text inside the `<ref>` and `</ref>` tags denotes the recognized content, and the coordinate sequence within `<quad>` and `</quad>` tags specifies the bounding box of the text region using its top-left and bottom-right vertices. All coordinates are normalized to the range \[0, 1000\] to maintain consistency across input images of varying resolutions.

### 4.1.2 Parsing

Document parsing constitutes a core OCR capability, whose strategic importance has been heightened by the rapid advancement of large language models (LLMs). It serves not only as a key preprocessing tool for building high-quality training datasets but also as an essential upstream component in retrieval-augmented generation (RAG) systems.

HunyuanOCR provides a comprehensive document parsing solution that supports both fine-grained element-level parsing and full end-to-end document parsing.

**Fine-Grained Element Parsing**: It supports the independent identification and extraction of specialized document elements, including mathematical formulas, chemical formulas, tables, and charts. HunyuanOCR employs standardized instruction templates to guide the parsing of different document elements:

- Formula Parsing: Using the prompt “Identify the formula in the image and represent it using LaTeX format." , the model returns the corresponding LaTeX codes of mathematical or chemical formulas.

- Table Parsing: Using the prompt “Parse the table in the image into HTML." , the model returns the HTML codes of the tables.

- Chart Parsing: Using the prompt “Parse the chart in the image, use Mermaid format for flowcharts and Markdown for other charts." , the model adaptively describes the chart using either Mermaid syntax or Markdown based on its type.

**End-to-End Document Parsing**: HunyuanOCR enables integrated, full-page parsing of documents containing multiple and complex element types. We use the prompt: “Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using LaTeX format, and the parsing should be organized according to the reading order.” This instruction guides the model to perform an integrated analysis of the document image, outputting all textual content in its natural reading sequence while intelligently converting any identified tables and formulas into HTML and LaTeX formats, respectively, and outputting the spatial positions of figures or charts in the image with corresponding titles. Additionally, we introduce a generalized prompt called “Extract the text in the image”. It is designed for diverse real-world scenarios and guides the model to read any image, such as posters, street views, product packaging, or UI screens, in natural reading order. Detected tables are converted into Markdown format and formulas into LaTeX, producing clean and structured output for broad downstream use.

### 4.1.3 IE & VQA

HunyuanOCR delivers comprehensive document understanding through robust IE and advanced VQA capabilities.

**IE**: As a core OCR function, IE precise perceptual localization and deep semantic association. HunyuanOCR provides robust structured extraction with strengths in two primary dimensions:

- **Domain Adaptability**: HunyuanOCR is designed for open-world extraction of arbitrary fields, exhibiting strong domain adaptability while being precisely optimized for over 30 common document types. These include 30 types of cards and receipts, the detailed categories are listed in Table 8.

- **Instruction-Driven Control**: HunyuanOCR allows granular control via natural language instructions. It supports both targeted single-field extraction (e.g., “Please output the value of $<\mathrm{Key}>$”) and parallel multi-field extraction into structured JSON based on user-provided key lists (e.g.,“Extract \[’key1’,’key2’,…\] and return in JSON format”), enabling seamless adaptation to diverse application scenarios.

- **Video Subtitle Extraction**: In response to the instruction “Extract the subtitles from the image," HunyuanOCR performs subtitle extraction from standard video screenshots, enabling robust handling of text across diverse resolutions, aspect ratios (landscape/portrait), and on-screen positions in both horizontal and vertical orientations.

**VQA**: HunyuanOCR demonstrates strong open-domain document QA performance, effectively processing open-ended queries about imaged text and generating accurate predictions. Its key capabilities include:

- **Multi-Format Input Support**: The model processes diverse inputs including cropped text lines, mathematical formulas, documents, charts, and street-view imagery for perception and understanding.

- **Advanced Reasoning**: Beyond basic recognition, it performs complex tasks such as spatial and attribute understanding, logical reasoning, and numerical computation based on visual and textual content.

### 4.1.4 Text Image Translation

HunyuanOCR incorporates a comprehensive end-to-end image-to-text translation module that supports over 14 source languages—including French, German, Japanese, Korean, and many other widely used or regionally important languages—translating them into either Chinese or English. In addition, the system enables direct bidirectional translation between Chinese and English, covering both general-purpose translation scenarios and document-centric translation tasks with complex layouts.

Beyond language coverage, HunyuanOCR is designed for multi-scenario robustness, handling both document-oriented inputs—such as scanned pages, structured layouts, tables, forms, and dense paragraphs—and general scenes containing natural images with embedded text, signage, posters, captions, and other visually diverse contexts. This allows the model to perform reliable translation under variations in layout complexity, image quality, lighting, distortion, and multilingual content distribution.

To fully activate the model’s translation capabilities across different use cases, we design two complementary prompting paradigms:

- **General-purpose Translation Prompt** “Extract all text from the image and translate it into Chinese/English.” This prompt targets general scene-text translation without assuming any document structure.

- **Document-oriented Translation Prompt** “First parse the document, then translate its content into Chinese. Ignore headers and footers; represent equations in LaTeX; and render tables in HTML format.” This prompt is tailored for English-to-Chinese document image translation requiring structured parsing.

## 4.2 Data Pipelines

To systematically enhance HunyuanOCR’s perceptual and comprehension capabilities across diverse scenarios, languages, and layouts, we constructed large-scale, high-quality training data aligned with the core tasks described above. Beyond aggregating public benchmarks, we collected extensive real-world data through web crawling and generated high-quality synthetic samples using proprietary synthesis tools. Via a complete data production and cleaning pipeline (Fig. 3), we built a corpus of over 200 million image-text pairs spanning nine major real-world scenarios—street views, documents, advertisements, handwritten text, screenshots, cards/certificates/invoices, game interfaces, video frames, and artistic typography—and covering more than 130 languages, forming a high-quality multimodal training resource.

![](images/4cc3ba5198e72b3cafca8c85731d6731720232b562408cd95ab73fdd6c81760d.webp)

Figure 3: Illustration of image data synthesis and data augmentation results for the HunyuanOCR data pipeline. (a) Multilingual synthetic data with right-to-left (RTL) reading order. (b) Long-document, paragraph-level synthesis with controllable line-level font, language, rotation, and RGB values. (c) Document image warping with realistic defects, including perspective distortion, blur, and local lighting variation. (d) Cross-task data reuse: from spotting data to automated QA generation. (e) Cross-task data reuse: from multilingual parsing data to real-world text translation.

### 4.2.1 Image data synthesis

Building upon the SynthDog framework, we have extended its capabilities to generate high-quality synthetic data for long-document parsing and translation tasks. The system supports paragraph-level rendering in over 130 languages and comprehensively handles bidirectional text layouts (LTR/RTL) as well as complex cursive scripts (Fig. 3(a)–(b)).

The proposed synthesis pipeline exhibits the following core characteristics. First, it enables fine-grained control over text attributes—such as font, color, and orientation—as well as image perturbations, including lighting and shadows, during the rendering process. Second, it accurately simulates complex typographical features, such as handwritten-style fonts and mixed-font typesetting. Furthermore, the system significantly enhances support for low-resource languages, effectively improving cross-lingual generalization in OCR and machine translation. Finally, through a unified architecture, it generates image-text aligned data suitable for a variety of tasks, including spotting, long-document parsing, and cross-lingual translation.

### 4.2.2 Image data augmentation

We employ an in-house Warping Synthesis Pipeline to simulate realistic imaging defects in photographed and natural-scene documents, thereby enhancing model robustness (Fig. 3(c)). The pipeline incorporates three key functions: geometric deformation via control-point manipulation to emulate folds, curves, and perspective distortions; imaging degradation with motion blur, Gaussian noise, and compression artifacts; and illumination perturbations that model global/local lighting variations, shadows, and reflections. This pipeline substantially improves the robustness of core OCR tasks, such as text spotting, document parsing, and visual question answering.

### 4.2.3 Question–Answer Pair Generation

We have developed an automated pipeline that integrates Hard Sample Retrieval, QA Generation, and Consistency Verification to produce high-quality VQA data while maximizing cross-task sample reuse. Based on a “single source, multiple uses" principle, the pipeline jointly manages spotting, parsing outputs, and VQA annotations for each image, enabling unified training across text spotting, document parsing, and text-centric VQA tasks.

**Hard Sample Retrieval**. We employ an automated image and label-based filtering strategy to identify challenging cases from large-scale datasets. Priority is given to samples with low clarity, complex tables or formulas, code snippets, and low-resource language text. This approach ensures that extensive training effectively enhances model performance on these challenging scenarios.

**Instructional QA Generation.** We designed unified instruction templates to automatically generate question-answer (QA) pairs for multiple types of tasks using a high-performance visual language model (VLM). For instance, the system can produce parsing tasks encompassing the recognition and conversion of elements such as code snippets, formulas, tables, and charts into structured formats, including Markdown, HTML, and JSON. Furthermore, by leveraging textual content, chart attributes, semantic information, and numerical data present in the image, the method generates diverse QA pairs covering information extraction, numerical computation, content summarization, and other reasoning tasks.

**Consistency Verification and Data Refinement.** We employ a multi-model cross-validation mechanism to evaluate the confidence of generated question-answer (QA) pairs. Data that pass the validation are directly incorporated into the training set to ensure quality, while a subset of the failing cases undergoes manual verification to supplement challenging samples that are difficult for the models to process, thereby enhancing the diversity and coverage of the dataset.

# 5 Training Recipe

## 5.1 Pre-Training

We employ a four-stage training strategy for HunyuanOCR pre-training, as outlined in Table 2. The process begins with Stage 1, which warms up the vision–language bridge. In Stage 2, all model parameters are unlocked for end-to-end multimodal learning. Stage 3 extends the context window to 32k tokens to support long-document parsing and understanding. Finally, Stage 4 conducts application-oriented tuning using standardized instructions and normalized outputs, establishing a solid foundation for subsequent reinforcement learning.

-  **Stage-1:** In the first stage, we train only the visual encoder (ViT) and a learnable MLP adapter while keeping the language model frozen, aligning visual features with the textual semantic space. The training corpus consists primarily of general image captioning data and synthetic OCR data focused on parsing and recognition tasks, supplemented with a small proportion of plain text ($\leq 10\%$) to preserve the core linguistic capabilities of the language model. This stage emphasizes text parsing and recognition to enhance the model’s perception and structured understanding of textual content in images. Training uses approximately 50B tokens, with the learning rate warmed up from $3\times10^{-4}$ to a peak value before decaying to $3\times10^{-5}$.

-  **Stage-2:** In the second stage, all model parameters are unfrozen for end-to-end vision-language joint learning, with a focus on enhancing the model’s capability for deep understanding and cognitive reasoning of structured content such as documents, tables, and charts. The training data mixture increases the proportion of synthetic samples covering multiple tasks, including text parsing, spotting, translation, and VQA, while retaining approximately ($\leq 10\%$) plain text to maintain instruction-following and linguistic generalization capabilities. The training utilizes approximately 300B tokens with a warmup-cosine learning rate schedule, decaying from $2\times10^{-4}$ to $5\times10^{-5}$.

-  **Stage-3:** In the third stage, we extend the model’s context window to 32K by incorporating long-context parsing tasks and lengthy plain text data. This stage uses approximately 80B tokens, decaying the learning rate from $8\times10^{-5}$ to $5\times10^{-6}$.

-  **Stage-4:** We conduct annealing training using carefully curated, human-annotated real-world data supplemented with a small proportion of high-quality synthetic samples, while maintaining a 32K context window to enhance perceptual robustness in complex scenarios. By employing unified instruction templates and standardized output formats across different tasks, we ensure consistency in response patterns throughout the training data. This design not only reduces the model’s learning difficulty but also facilitates the design of reward models in subsequent post-training stages. The training utilizes 24B tokens in this stage, with the learning rate linearly decaying from $2\times10^{-5}$ to $1\times10^{-6}$.

| **Stages** | **Stage-1** | **Stage-2** | **Stage-3** | **Stage-4** |
|:---|:---|:---|:---|:---|
| **Purpose** | Vision-Language Alignment | Multimodal Pre-traning | Long-context Pre-training | Application-oriented SFT |
| **Trainable Parts** | ViT & Adapter | All | All | All |
| **Learning Rate** | $3\mathrm{e}{-4} \rightarrow 3\mathrm{e}{-5}$ | $2\mathrm{e}{-4} \rightarrow 5\mathrm{e}{-5}$ | $8\mathrm{e}{-5} \rightarrow 5\mathrm{e}{-6}$ | $2\mathrm{e}{-5} \rightarrow 1\mathrm{e}{-6}$ |
| **Training Tokens** | 50B | 300B | 80B | 24B |
| **Sequence Length** | 8k | 8k | 32k | 32k |
| **Data Composition** | Pure Text, Synthetic Parsing and Recognition Data, General Image Caption Data | Pure Text, Synthetic Spotting, Parsing, Translation and VQA Data | Long Pure Text, Real-world Auto-annotated Data, Long Document Parsing Data, Information Extraction Data | Human-annotated Data, Hard-negative Data, Standardized Instruction Data. |

Table 2: Overview of the four-stage pre-training recipe for HunyuanOCR pre-training.

## 5.2 Reinforcement Learning (RL)

Reinforcement learning (RL) algorithms have emerged as a powerful paradigm, achieving remarkable success across various domains involving large language models (LLMs) and multimodal large language models (MLLMs). Notable applications include mathematical reasoning \[18\], image segmentation \[46\], and omni-multimodal LLMs \[43\]. This broad success is largely attributed to RL’s ability to align model outputs with verifiable metrics \[56\] or human preferences \[38, 47\].

While RL has traditionally been applied to large-scale reasoning models, we investigate its application to lightweight OCR models that prioritize efficient and accurate text understanding. Leveraging the structured nature and inherent verifiability of many OCR tasks, we adopt Reinforcement Learning with Verifiable Rewards (RLVR) for closed-form tasks such as text spotting and document parsing. For more open-ended tasks like translation and text-centric VQA, we design reward mechanisms based on an LLM-as-a-judge approach. By integrating RLVR and LLM-as-a-judge techniques, we demonstrate that even lightweight models can achieve significant performance improvements, opening new possibilities for edge and mobile applications.

### 5.2.1 Data Curation

Our data pipeline emphasizes **quality, diversity, and difficulty balance**. In terms of quality, we combine high-quality open-source and synthetic datasets, and filter them using LLM-based judging to ensure image–text alignment and the removal of tasks that are easily exploitable (e.g., multiple-choice). For diversity, we cover a broad range of OCR-related tasks mentioned above, and maintain sufficient exploration by discarding samples with low output diversity or zero reward variance. Finally, to balance task difficulty, we employ pass-rate filtering based on model samples, removing both trivial and unsolvable examples.

### 5.2.2 Reward Design

We adopt a **ability-adaptive reward design**, where each OCR-related task type has a tailored reward formulation that aligns with its output characteristics.

- **Spotting:** For text spotting tasks, which require joint text recognition and bounding box localization, the reward is computed as follows. Each predicted bounding box is first assigned to a ground-truth box by maximizing the Intersection over Union (IoU). The reward for each matched pair is then calculated as one minus the normalized edit distance between the predicted and ground-truth text strings. Any unmatched predictions or ground-truth boxes incur a penalty by contributing a reward of zero to the average. The final reward is the mean score across all evaluated pairs, providing a balanced measure of both localization and recognition accuracy.

- **Document Parsing:** Document Parsing aims to convert document images into structured formats containing textual content, mathematical formulas, and tables. The evaluation emphasizes both structural integrity and content accuracy. The reward is computed based on the normalized edit distance between the model’s output and the ground-truth reference.

- **VQA:** The reward is binary (1 or 0), based on whether the model’s answer semantically matches the reference. The scoring model evaluates only content completeness and factual correctness, tolerating minor stylistic differences while enforcing strict alignment on key content elements.

- **Translation:** We use a soft reward scheme where a scoring LLM compares the generated output against the reference and assigns a score in the range \[0, 5\]. This raw score is then debias-normalized to \[0, 1\]. Crucially, this normalization is designed to expand the reward granularity in the mid-range (2–4), enabling the model to better capture subtle improvements and differences in translation quality.

### 5.2.3 Training Strategy

We adopt the Group Relative Policy Optimization (GRPO) algorithm as our main reinforcement learning framework. In each training iteration, GRPO samples a group of responses (${o_1, o_2, \cdots, o_G}$) for a given query (q) from the old policy ($\pi_{\theta_{\text{old}}}$) and updates the current policy ($\pi_{\theta}$) by maximizing the objective:

$$\begin{equation}
    \begin{split}
        \mathcal{L}_{GRPO}(\theta) =  & \mathbb{E}_{[q \sim \mathcal{D}, \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)]} \\
        & \frac{1}{G}\sum_{i=1}^G \left[\min\left(\frac{\pi_\theta(o_i |q)}{\pi_{\theta_{\text{old}}}(o_i |q)} A_i, \text{clip} \left( \frac{\pi_\theta(o_i |q)}{\pi_{\theta_{\text{old}}}(o_i |q)}, 1 - \epsilon, 1 + \epsilon \right) A_i \right) - \beta \mathbb{D}_{KL}\left(\pi_{\theta} || \pi_{\text{ref}}\right)\right]
    \end{split}
\end{equation}$$ where $A_i$ represents the advantage computed from the group rewards, and $\mathbb{D}_{\text{KL}}$ is the KL-divergence term for regularization. The $\epsilon$ and $\beta$ control clipping and the strength of KL penalties, respectively.

To ensure stable and reliable training, we enforce length constraints and a strict format during reward computation. Specifically, any output that exceeds the maximum length is immediately assigned a reward of zero. Similarly, for structured tasks like spotting and document parsing, outputs that fail to follow the required schema are also directly penalized with zero reward. These constraints help the optimization process focus exclusively on valid, well-structured, and verifiable outputs, thereby guiding the model to learn accurate reasoning and formatting behavior under constrained conditions.

# 6 Evaluation

## 6.1 Spotting

To comprehensively evaluate the model’s text spotting performance across diverse scenarios, we constructed a benchmark comprising nine categories: artistic text, document images, game screenshots, handwritten text, advertisement scenes, card/certificate/invoice images, screen captures, street view text, and video frames. Each category contains 100 images, forming a 900-image evaluation set. Based on this benchmark, we compared HunyuanOCR with traditional pipeline-based open-source models, leading commercial APIs, and general Vision-Language Models (VLMs). The results shown in Table 3 demonstrate that our approach achieves the best overall performance.

Specifically, as an end-to-end VLM solution, HunyuanOCR significantly outperforms traditional pipeline-based methods. Furthermore, compared to general VLMs, our method achieves superior accuracy with substantially fewer parameters, demonstrating notable advantages in both computational efficiency and performance.

| **Model Type** | **Model** | **Overall** | **Art** | **Doc** | **Game** | **Hand** | **Ads** | **Receipt** | **Screen** | **Scene** | **Video** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Traditional methods** | PaddleOCR \[12\] | $53.38$ | $32.83$ | $70.23$ | $51.59$ | $56.39$ | $57.38$ | $50.59$ | $63.38$ | $44.68$ | $53.35$ |
|  | BaiduOCR \[5\] | $61.90$ | $38.5$ | **78.95** | $59.24$ | $59.06$ | $66.70$ | **63.66** | $68.18$ | $55.53$ | $67.38$ |
| **General VLMs** | Gemini-2.5-Pro \[9\] | $23.44$ | $21.79$ | $35.16$ | $10.02$ | $38.49$ | $29.89$ | $20.80$ | $17.59$ | $18.33$ | $18.90$ |
|  | Qwen3-VL-2B-Instruct \[42\] | $29.68$ | $29.43$ | $19.37$ | $20.85$ | $50.57$ | $35.14$ | $24.42$ | $12.13$ | $34.90$ | $40.10$ |
|  | Qwen3-VL-235B-A22B-Instruct \[42\] | $53.62$ | $46.15$ | $43.78$ | $48.00$ | $68.90$ | $64.01$ | $47.53$ | $45.91$ | $54.56$ | $63.79$ |
|  | Seed-1.6-Vision \[45\] | $59.23$ | $45.36$ | $55.04$ | $59.68$ | $67.46$ | $65.99$ | $55.68$ | $59.85$ | $53.66$ | $70.33$ |
| **OCR-Specific VLMs** | **HunyuanOCR** | **70.92** | **56.76** | 73.63 | **73.54** | **77.10** | **75.34** | 63.51 | **76.58** | **64.56** | **77.31** |

Table 3: Comprehensive evaluation of spotting ability on in-house benchmark.

## 6.2 Parsing

We systematically evaluated the model’s performance on document parsing using three benchmark datasets. First, we conducted experiments on OmniDocBench \[37\], a publicly available and comprehensive document parsing benchmark that includes a diverse set of digital and scanned documents covering formulas, tables, paragraphs, and various structural elements. Second, to further assess the model’s robustness in real-world captured scenarios, we created a Wild version of OmniDocBench[^1] by printing the original documents and re-capturing them under challenging conditions—such as manual folding, bending, and varying illumination—to simulate realistic distortions encountered in everyday document photography. Finally, we evaluated the model on DocML[^2], our internally curated multilingual parsing dataset designed to assess robustness across multiple languages and acquisition settings. DocML spans both digital/scanned and real-world captured documents across 14 high-frequency non-Chinese/English languages, including German, Spanish, Turkish, Vietnamese, Korean, Malay, Portuguese, Russian, French, Indonesian, Thai, Italian, and Japanese.

For both OmniDocBench and its Wild variant, we followed the official evaluation protocol described in \[37\] and report results for HunyuanOCR alongside other leading document parsing models. As shown in Table 4, HunyuanOCR achieves the highest overall performance on both the digital/scanned and real-world captured settings, demonstrating strong generalization across diverse document formats and acquisition conditions. Notably, despite its relatively compact 1B parameter size, HunyuanOCR outperforms larger specialized OCR or VLM-based parsing models. On DocML, we adopt an overall edit-distance–based score as the evaluation metric to comprehensively measure the accuracy and robustness of parsed outputs across multilingual settings. Under this metric, HunyuanOCR demonstrates excellent multilingual parsing performance, achieving state-of-the-art results across all 14 languages. These findings collectively show that HunyuanOCR delivers robust and accurate document parsing across multilingual, multi-scene, and real-world conditions.

## 6.3 IE & VQA

We systematically evaluate the model’s performance on information extraction and open-ended visual question answering tasks using three benchmark datasets. First, to assess the model’s capability on high-frequency card and document types, we constructed a test set comprising 768 samples across 30 common categories (Table 8), such as identification cards, passports, and invoices. Second, to evaluate text extraction performance in complex scenarios, we built a video subtitle dataset containing 1,000 samples covering diverse video contexts and subtitle styles. Additionally, the model was comprehensively evaluated on OCRBench \[30\], a publicly available benchmark that includes 1,000 test samples and spans multiple competencies, including scene text recognition, handwritten text and formula recognition, information extraction, and open-ended question answering on documents and charts.

We evaluated the first two benchmarks using exact-match accuracy under a unified prompting protocol for multi-field JSON outputs, while adopting the official standard evaluation protocol for OCRBench. HunyuanOCR was compared against leading SOTA VLMs, including Qwen3VL-235B-Instruct, Seed1.6-VL-Instruct, and Gemini-2.5-Pro, using identical prompts and post-processing procedures such as JSON format parsing. As summarized in Table 5, HunyuanOCR achieves the highest overall accuracy across all 30 document categories in card/receipts information extraction and subtitle extraction tasks, despite having only around 1B parameters, significantly outperforming considerably larger VLMs such as Qwen3VL-235B-Instruct, Seed1.6-VL, and Gemini-2.5-Pro. On OCRBench, HunyuanOCR also demonstrates substantially better performance than DeepseekOCR at a similar scale and comparable with the larger Qwen3VL-2B-Instruct model.

| **Model** | **Cards** | **Receipts** | **Video Subtitles** | **OCRBench** |
|:---|:--:|:--:|:--:|:--:|
| DeepSeek-OCR \[55\] | 10.04 | 40.54 | 5.41 | 430 |
| PP-ChatOCR \[39\] | 57.02 | 50.26 | 3.1 | \- |
| Qwen3-VL-2B-Instruct  | 67.62 | 64.62 | 3.75 | 858 |
| Seed-1.6-Vision \[45\] | 70.12 | 67.5 | 60.45 | 881 |
| Qwen3-VL-235B-A22B-Instruct  | 75.59 | 78.4 | 50.74 | **920** |
| Gemini-2.5-Pro  | 80.59 | 80.66 | 53.65 | 872 |
| **HunyuanOCR** | **92.29** | **92.53** | **92.87** | 860 |

Table 5: Evaluation of information extraction and visual question answering tasks.

## 6.4 Text Image Translation

We systematically evaluated the model’s text image translation capability using two benchmark datasets. For public benchmarking, we selected DoTA \[1\], a document translation dataset designed for complex and diverse English-layout document scenarios, and used it to assess the model’s English-to-Chinese translation performance under realistic document conditions. In addition, we constructed an in-house evaluation benchmark based on DocML, where each sample is annotated with both English and Chinese translations. This internal benchmark enables a comprehensive assessment of translation robustness across multiple languages and a broad range of document types, including both digital/scanned and real-world captured scenes.

To evaluate translation quality, we adopt the COMET \[10\] metric, a widely used neural-based evaluation standard for machine translation. As summarized in Table 6, HunyuanOCR surpasses VLMs with over 8B parameters on DoTA, demonstrating strong translation performance in complex document layouts despite its compact 1B scale. Furthermore, we achieved first place in the Track 2.2 OCR-free Small Model of the ICDAR 2025 Competition on End-to-End Document Image Machine Translation Towards Complex Layouts \[60\], validating the effectiveness and generality of our approach. On the DocML evaluation set, HunyuanOCR again outperforms several larger VLMs exceeding 4B parameters, highlighting its robust multilingual translation capability across diverse layouts, languages, and acquisition conditions. These findings collectively demonstrate that HunyuanOCR provides a highly efficient yet powerful solution for text image translation in both public benchmarks and real-world multilingual scenarios.

However, due to its relatively small language model, HunyuanOCR’s translation capability lags behind its strong text detection, recognition, and document parsing performance. For applications requiring higher translation accuracy, developers can cascade our multilingual parsing module with Hunyuan-MT-7B[^3] or await our upcoming general vision-language models to further boost overall translation quality.

# 7 Conclusion

In this paper, we present HunyuanOCR, an open-source expert vision-language model that unifies diverse OCR tasks within a lightweight, end-to-end architecture. Our work demonstrates that a compact model with only 1B parameters can achieve competitive performance against larger general-purpose VLMs and traditional pipeline systems, validating the effectiveness of our data-centric training strategy and targeted reinforcement learning approach. HunyuanOCR achieves state-of-the-art results in text spotting, document parsing, and information extraction, while significantly simplifying deployment pipelines. These advancements align with our original goal of balancing versatility with efficiency, as outlined in the abstract. Looking ahead, we will continue to optimize inference efficiency through token compression and architectural improvements, while expanding the model’s capability to handle higher-resolution and multi-page documents. Our long-term goal remains to adapt HunyuanOCR for edge-device deployment, further democratizing robust OCR intelligence for real-world applications.

# Contributors

- Project Sponsors: Jie Jiang, Linus

- Project Supervisor: Han Hu

- Project Leader: Chengquan Zhang

- Core Contributors: Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng

- Contributors: Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, Qi Yang, Qiming Peng, Bin Luo, Hower Yang, Xinsong Zhang, Jinnian Zhang, Houwen Peng, Hongming Yang, Senhao Xie, Longsha Zhou, Ge Pei, Binghong Wu, Rui Yan, Kan Wu, Jieneng Yang, Bochao Wang, Kai Liu, Jianchen Zhu

## References

[1] Yupu Liang, Yaping Zhang, Cong Ma, Zhiyang Zhang, Yang Zhao, Lu Xiang, Chengqing Zong, and Yu Zhou. Document image machine translation with dynamic multi-pre-trained models assembling. In *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 7084–7095, 2024.

[2] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. , 2023.

[3] Ibrahim Adeshola and Adeola Praise Adepoju. The opportunities and challenges of chatgpt in education. , 32(10):6159–6172, 2024.

[4] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. , 2025.

[5] Baidu. BaiduOCRAPI, 2025.

[6] Baoguang Shi, Xiang Bai, and Cong Yao. An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. , 39(11):2298–2304, 2017.

[7] Lukas Blecher, Guillem Cucurull, Thomas Scialom, and Robert Stojnic. Nougat: Neural optical understanding for academic documents. , 2023.

[8] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. , 33:1877–1901, 2020.

[9] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[10] Ricardo Rei, José G. C. de Souza, Duarte Alves, Chrysoula Zerva, Ana C Farinha, Taisiya Glushkova, Alon Lavie, Luisa Coheur, and André F. T. Martins. -22: Unbabel-IST 2022 submission for the metrics shared task. In Philipp Koehn, Loïc Barrault, Ondřej Bojar, Fethi Bougares, Rajen Chatterjee, Marta R. Costa-jussà, Christian Federmann, Mark Fishel, Alexander Fraser, Markus Freitag, Yvette Graham, Roman Grundkiewicz, Paco Guzman, Barry Haddow, Matthias Huck, Antonio Jimeno Yepes, Tom Kocmi, André Martins, Makoto Morishita, Christof Monz, Masaaki Nagata, Toshiaki Nakazawa, Matteo Negri, Aurélie Névéol, Mariana Neves, Martin Popel, Marco Turchi, and Marcos Zampieri, editors, *Proceedings of the Seventh Conference on Machine Translation (WMT)*, pages 578–585, Abu Dhabi, United Arab Emirates (Hybrid), December 2022. Association for Computational Linguistics.

[11] Corinna Cortes and Vladimir Vapnik. Support-vector networks. , 20(3):273–297, 1995.

[12] Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, et al. Paddleocr 3.0 technical report. , 2025.

[13] Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. Paddleocr-vl: Boosting multilingual document parsing via a 0.9 b ultra-compact vision-language model. , 2025.

[14] Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. In *Proceedings of the 2019 conference of the North American chapter of the association for computational linguistics: human language technologies, volume 1 (long and short papers)*, pages 4171–4186, 2019.

[15] dots. dots.ocr: Multilingual document layout parsing in a single vision-language model, 2024.

[16] Sean R Eddy. Hidden markov models. , 6(3):361–365, 1996.

[17] Hao Feng, Shu Wei, Xiang Fei, Wei Shi, Yingdong Han, Lei Liao, Jinghui Lu, Binghong Wu, Qi Liu, Chunhui Lin, et al. Dolphin: Document image parsing via heterogeneous anchor prompting. , 2025.

[18] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. , abs/2402.03300, 2024.

[19] Tencent. Hunyuan-0.5b, 2025.

[20] JaidedAI. Easyocr, 2020.

[21] Zhanghui Kuang, Hongbin Sun, Zhizhong Li, Xiaoyu Yue, Tsui Hin Lin, Jianyong Chen, Huaqiang Wei, Yiqin Zhu, Tong Gao, Wenwei Zhang, et al. Mmocr: a comprehensive toolbox for text detection, recognition and understanding. In *ACM Multimedia*, pages 3791–3794, 2021.

[22] Yulin Li, Yuxi Qian, Yuechen Yu, Xiameng Qin, Chengquan Zhang, Yan Liu, Kun Yao, Junyu Han, Jingtuo Liu, and Errui Ding. Structext: Structured text understanding with multi-modal transformers. In *Proceedings of the 29th ACM international conference on multimedia*, pages 1912–1920, 2021.

[23] Minghao Li, Tengchao Lv, Jingye Chen, Lei Cui, Yijuan Lu, Dinei Florencio, Cha Zhang, Zhoujun Li, and Furu Wei. Trocr: Transformer-based optical character recognition with pre-trained models. In *Proceedings of the AAAI conference on artificial intelligence*, volume 37, pages 13094–13102, 2023.

[24] Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Zidun Guo, Jiarui Zhang, Xinyu Wang, and Xiang Bai. Monkeyocr: Document parsing with a structure-recognition-relation triplet paradigm. , 2025.

[25] Minghui Liao, Baoguang Shi, Xiang Bai, Xinggang Wang, and Wenyu Liu. Textboxes: A fast text detector with a single deep neural network. In *Proceedings of the AAAI conference on artificial intelligence*, volume 31, 2017.

[26] Minghui Liao, Zhisheng Zou, Zhaoyi Wan, Cong Yao, and Xiang Bai. Real-time scene text detection with differentiable binarization and adaptive scale fusion. , 45(1):919–931, 2022.

[27] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. , 36:34892–34916, 2023.

[28] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. , 2024.

[29] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12), 2024.

[30] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12):220102, 2024.

[31] Shangbang Long, Xin He, and Cong Yao. Scene text detection and recognition: The deep learning era. , 129(1):161–184, 2021.

[32] Pengyuan Lyu, Minghui Liao, Cong Yao, Wenhao Wu, and Xiang Bai. Mask textspotter: An end-to-end trainable neural network for spotting text with arbitrary shapes. In *Proceedings of the European conference on computer vision (ECCV)*, pages 67–83, 2018.

[33] Pengyuan Lyu, Chengquan Zhang, Shanshan Liu, Meina Qiao, Yangliu Xu, Liang Wu, Kun Yao, Junyu Han, Errui Ding, and Jingdong Wang. Maskocr: Scene text recognition with masked vision-language pre-training. , 2024.

[34] Pengyuan Lyu, Yulin Li, Hao Zhou, Weihong Ma, Xingyu Wan, Qunyi Xie, Liang Wu, Chengquan Zhang, Kun Yao, Errui Ding, et al. Structextv3: An efficient vision-language model for text-rich image perception, comprehension, and beyond. , 2024.

[35] Mistral OCR: Free online ai ocr tool to extract text. <https://www.mistralocr.com/>, 2025. Accessed: 2025-07-30.

[36] Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. Mineru2. 5: A decoupled vision-language model for efficient high-resolution document parsing. , 2025.

[37] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, et al. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations, 2024.

[38] Shangpin Peng, Weinong Wang, Zhuotao Tian, Senqiao Yang, Xing Wu, Haotian Xu, Chengquan Zhang, Takashi Isobe, Baotian Hu, and Min Zhang. Omni-dpo: A dual-perspective paradigm for dynamic preference learning of llms. , 2025.

[39] PaddleOCR. Pp-chatocr, 2025.

[40] Qintong Zhang, Victor Shea-Jay Huang, Bin Wang, Junyuan Zhang, Zhengren Wang, Hao Liang, Shawn Wang, Matthieu Lin, Conghui He, and Wentao Zhang. Document parsing unveiled: Techniques, challenges, and prospects for structured information extraction. , abs/2410.21169, 2024.

[41] Qwen Team. Qwen3 technical report, 2025.

[42] Qwen. Qwen3-vl, 2025.

[43] Jiaxing Zhao, Xihan Wei, and Liefeng Bo. R1-omni: Explainable omni-multimodal emotion recognition with reinforcement learning. , 2025.

[44] Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. , 1(8):9, 2019.

[45] Seed. Seed1.6, 2025.

[46] Yuqi Liu, Bohao Peng, Zhisheng Zhong, Zihao Yue, Fanbin Lu, Bei Yu, and Jiaya Jia. Seg-zero: Reasoning-chain guided segmentation via cognitive reinforcement. , 2025.

[47] Shangpin Peng, Senqiao Yang, Li Jiang, and Zhuotao Tian. Mitigating object hallucinations via sentence-level early intervention. , 2025.

[48] Baoguang Shi, Mingkun Yang, Xinggang Wang, Pengyuan Lyu, Cong Yao, and Xiang Bai. Aster: An attentional scene text recognizer with flexible rectification. , 41(9):2035–2048, 2018.

[49] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[50] Ting Sun, Cheng Cui, Yuning Du, and Yi Liu. Pp-doclayout: A unified document layout detection model to accelerate large-scale data construction. , 2025.

[51] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. , 2025.

[52] Bin Wang, Chao Xu, Xiaomeng Zhao, Linke Ouyang, Fan Wu, Zhiyuan Zhao, Rui Xu, Kaiwen Liu, Yuan Qu, Fukai Shang, Bo Zhang, Liqun Wei, Zhihao Sui, Wei Li, Botian Shi, Yu Qiao, Dahua Lin, and Conghui He. Mineru: An open-source solution for precise document content extraction, 2024.

[53] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. , 2025.

[54] Shansong Wang, Mingzhe Hu, Qiang Li, Mojtaba Safari, and Xiaofeng Yang. Capabilities of gpt-5 on multimodal medical reasoning. , 2025.

[55] Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr: Contexts optical compression. , 2025.

[56] Xumeng Wen, Zihan Liu, Shun Zheng, Zhijian Xu, Shengyu Ye, Zhirong Wu, Xiao Liang, Yang Wang, Junjie Li, Ziming Miao, et al. Reinforcement learning with verifiable rewards implicitly incentivizes correct reasoning in base llms. , 2025.

[57] Shukang Yin, Chaoyou Fu, Sirui Zhao, Ke Li, Xing Sun, Tong Xu, and Enhong Chen. A survey on multimodal large language models. , 11(12):nwae403, 2024.

[58] Yuechen Yu, Yulin Li, Chengquan Zhang, Xiaoqiang Zhang, Zengyuan Guo, Xiameng Qin, Kun Yao, Junyu Han, Errui Ding, and Jingdong Wang. Structextv2: Masked visual-textual prediction for document image pre-training. In *The Eleventh International Conference on Learning Representations*.

[59] Qintong Zhang, Bin Wang, Victor Shea-Jay Huang, Junyuan Zhang, Zhengren Wang, Hao Liang, Conghui He, and Wentao Zhang. Document parsing unveiled: Techniques, challenges, and prospects for structured information extraction. , 2024.

[60] Yaping Zhang, Yupu Liang, Zhiyang Zhang, Zhiyuan Chen, Lu Xiang, Yang Zhao, Yu Zhou, and Chengqing Zong. Icdar 2025 competition on end-to-end document image machine translation towards complex layouts. In *International Conference on Document Analysis and Recognition*, pages 505–522. Springer, 2025.

[61] Zhiyuan Zhao, Hengrui Kang, Bin Wang, and Conghui He. Doclayout-yolo: Enhancing document layout analysis through diverse synthetic data and global-to-local adaptive perception. , 2024.

[62] Xinyu Zhou, Cong Yao, He Wen, Yuzhi Wang, Shuchang Zhou, Weiran He, and Jiajun Liang. an efficient and accurate scene text detector. In *CVPR*, pages 2642–2651. IEEE Computer Society, 2017.

**HunyuanOCR Technical Report**\
Supplementary Material\

This material provides supplementary details to the main paper, including the following sections:

- \(A\) **Recommended Instruction**

- \(B\) **Common Supported IE Categories**

- \(C\) **Reinforcement Learning Details**

  - (C.1) Training Configuration

  - (C.2) Training Dynamics

  - (C.3) Task-wise Performance Improvements

- \(D\) **Element-level Evaluation**

- \(E\) **Qualitative examples**

# A Recommended Instruction

Table 7 summarizes the recommended instructions for each task supported by HunyuanOCR, and provides a bilingual (Chinese–English) reference. We recommend using the Chinese instructions to ensure the stability and reproducibility of benchmarking results.

| **Task** | **Chinese** | **English** |
|:---|:---|:---|
| **Spotting** | 检测并识别图片中的文字，将文本坐标格式化输出。 | Detect and recognize text in the image, and output the text coordinates in a formatted manner. |
| **Parsing** | 识别图片中的公式，用 LaTeX格式表示。 | Identify the formula in the image and represent it using LaTeXformat. |
|  | 把图中的表格解析为 HTML。 | Parse the table in the image into HTML. |
|  | 解析图中的图表，对于流程图使用 Mermaid 格式表示，其他图表使用 Markdown 格式表示。 | Parse the chart in the image; use Mermaid format for flowcharts and Markdown for other charts. |
|  | 提取文档图片中正文的所有信息用 markdown 格式表示，其中页眉、页脚部分忽略，表格用 html 格式表达，文档中公式用 LaTeX格式表示，按照阅读顺序组织进行解析。 | Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using LaTeXformat, and the parsing should be organized according to the reading order. |
|  | 提取图中的文字。 | Extract the text in the image. |
| **Information , Extraction** | 输出 $\mathrm{Key}$ 的值。 | Output the value of $\mathrm{Key}$. |
|  | 提取图片中的: \[‘key1’,‘key2’, …\] 的字段内容，并按照 JSON 格式返回。 | Extract the content of the fields: \[‘key1’,‘key2’, …\] from the image and return it in JSON format. |
|  | 提取图片中的字幕。 | Extract the subtitles from the image. |
| **Translation** | 先解析文档，再将文档内容翻译为中文，其中页眉、页脚忽略，公式用 LaTeX格式表示，表格用html格式表示。 | First parse the document, then translate its content into Chinese. Ignore headers and footers; represent equations in LaTeX; and render tables in HTML format. |
|  | 提取图中文字，并将其翻译成中文/英文。 | Extract all text from the image and translate it into Chinese/English. |

Table 7: Bilingual (Chinese–English) Instructions Recommended for Different Task Types.

# B Common Supported IE Categories

Table 8 summarizes the common card and receipt types covered by the 30 IE tasks. The card side includes more than ten categories, such as ID cards, band cards, passports, social security cards, business licenses, driver’s licenses, vehicle licenses, etc.. The receipt side also spans over ten types, including shopping receipts, taxi receipts, VAT invoices, train tickets, bus tickets, itineraries, bank slips, etc..

| **Cards & Certificates**                | **Receipts**               |
|:----------------------------------------|:---------------------------|
| ID cards                                | Shopping receipts          |
| Bank cards                              | Taxi receipts              |
| Social security cards                   | Ferry tickets              |
| Passports                               | Train tickets              |
| Household registers                     | Bus tickets                |
| Mainland travel permits                 | Itineraries                |
| Business licenses                       | Express waybills           |
| Driver’s licenses                       | VAT invoices               |
| Public institution certificates         | Bank slips                 |
| Vehicle licenses                        | Medical inspection reports |
| Professional qualification certificates | Prescriptions              |
| Tax registration certificates           | Medical records            |
| Medical insurance vouchers              | Checks                     |
| Road transport certificates             | Ride-hailing itineraries   |
| Vehicle certificates of conformity      | Takeout orders             |

Table 8: Common document categories for IE tasks, grouped into Cards & Certificates and Receipts.

# C Reinforcement Learning Details

In this section, we provide additional details on the reinforcement learning (RL) stage of HunyuanOCR beyond the description in the main text Sec. 5.2. We first summarize the RL training configuration (Sec. C.1), then present the training dynamics (Sec. C.2), and finally analyze the performance improvements brought by RL training (Sec. C.3).

## C.1 Training Configuration

The detailed training setup for RL is listed in Table 9. We adopt a constant learning rate schedule with Adam optimizer, a large global batch size, and long-context settings to fully exploit the long-document understanding capability of HunyuanOCR. No explicit KL penalty is applied during RL, allowing the policy to adjust more freely under the guidance of task-specific rewards. For rollout generation, we use a low temperature of 0.85 and sample $N=8$ responses per prompt to obtain a diverse set of candidates for reward evaluation and policy updates.

## C.2 Training Dynamics

The training dynamics of the RL stage are visualized in Fig. 4, where we track two key statistics: the proportion of samples receiving reward 1 at each step, and the mean reward value. As training progresses, the mean reward increases steadily. This consistent upward trend indicates that the policy gradually learns to produce outputs that better satisfy the task-specific reward criteria, validating the effectiveness and stability of the RL process.

## C.3 Task-wise Performance Improvements

After RL training, we observe substantial gains across multiple OCR-related tasks.

**Spotting.** The spotting ability of HunyuanOCR improves significantly, especially on *Art* and *Screen* scenarios, where the scores increase by more than 2 points. We attribute these gains to the rule-based reward design for the spotting task, which can assess the discrepancy between the predicted outputs and ground-truth annotations at a fine-grained level. This encourages the model to simultaneously improve both the accuracy of the predicted bounding boxes and the correctness of the recognized text.

**Parsing.** For the parsing task, the score on OmniDocBench increases from 92.5 to 94.1 after RL training. This improvement further demonstrates the effectiveness of the rule-based reward design, which precisely measures content consistency between the model’s outputs and the reference text.

**Information Extraction, VQA, and Translation.** In addition, the information extraction (IE) task improves by about 2 points, the average score on OCRBench increased by 3.3, and the text image translation task also shows noticeable gains. These results indicate that the LLM-as-a-judge–based reward design can effectively guide the model to produce more faithful and semantically accurate outputs in higher-level understanding tasks.

**Discussion.** In summary, we attribute the effectiveness of RL in HunyuanOCR primarily to two factors:

- **High-quality training data.** Carefully curated and diverse RL training data provide a solid foundation for the model to learn robust behaviors across spotting, parsing, IE, and translation scenarios.

- **Fine-grained reward design.** Task-specific, fine-grained reward functions (both rule-based and LLM-as-a-judge–based) allow the model to receive precise feedback on multiple aspects of its outputs, leading to balanced improvements in recognition accuracy, structural parsing, and semantic understanding.

These elements work together to make the RL stage an effective complement to supervised training, yielding a more capable and reliable HunyuanOCR model.

| **Setting**              | **Value** |
|:-------------------------|:---------:|
| **Actor**                |           |
| Learning rate            |   8e-7    |
| Micro batch size per GPU |     1     |
| Optimizer                |   Adam    |
| Lr schedule              | Constant  |
| zero-stage               |     3     |
| Global batch size        |    512    |
| Max prompt length        |   6144    |
| Max response length      |   16384   |
| KL loss coefficient      |     0     |
| **Rollout**              |           |
| Temperature              |   0.85    |
| N                        |     8     |
| Top-p                    |   0.95    |
| Tok-k                    |    50     |

Table 9: Training setup for reinforcement learning.

![](images/3a476accba6cb0188792c5ece3821587054d4f1a47e7fb02105781b5c9d79ca8.webp)

Figure 4: Training dynamics of RL. We show the proportions of all-one rewards and the mean reward value, which increases steadily over the course of training.

# D Element-level Evaluation

To conduct a focused evaluation of formula recognition and table recognition, we apply targeted cropping to formula regions and table within the OmniDocBench1.5 benchmark. This preprocessing step isolates the relevant structural components, enabling a more precise assessment of the corresponding capabilities of HunyuanOCR.

For evaluating cropped formulas, we employ the prompt “识别图片中的公式，用 LaTeX格式表示。” Similarly, for assessing cropped table elements, we use the prompt “把图中的表格解析为 HTML。” The corresponding results are summarized in Table 10. Across both tasks, HunyuanOCR demonstrates strong capability in fine-grained element parsing. These findings suggest that, when high-precision recognition of specific sub-elements is required, users may leverage prompts tailored separately for formulas and tables to achieve optimal inference performance.

# E Qualitative examples

Figure 5: Robust Text Spotting Results of HunyuanOCR on Artistic Font.

Figure 6: Robust Text Spotting Results of HunyuanOCR on Dense Documents.

Figure 7: Robust Text Spotting Performance of HunyuanOCR in Complex Document Scenarios.

Figure 8: Robust Parsing Performance of HunyuanOCR in Complex Figure Scenarios.

Figure 9: Robust Parsing Performance of HunyuanOCR in Complex Table Scenarios.

Figure 10: Robust Parsing Performance of HunyuanOCR in Complex Table Scenarios.

![](images/c023ba8861fa940ec7c29618c2fd1ef2fbe68e817221b390d74c5f8d18e8642c.webp)

Figure 11: Robust Parsing Performance of HunyuanOCR in Wild-OmniDocBench.

![](images/b9f4f999b88c69aa9e1f1cacaf439b179dede97e17a5fd820a6cd5433a7a3776.webp)

Figure 12: Robust Parsing Performance of HunyuanOCR in Diverse Real-World Visual Scenarios.

![](images/e197a2d02aab80c16ca500ae021f6b4e0e5cb175cfa42ba7967954ce91bb28a2.webp)

Figure 13: Robust Parsing Performance of HunyuanOCR in DocML.

Figure 14: Robust Parsing Performance of HunyuanOCR in Flowchart Scenarios.

Figure 15: Robust Parsing Performance of HunyuanOCR in Chart Scenarios.

![](images/12916ef3caa66e9b770c7ad08245b0963ef7e66e7bfaf930971148a562b0be1d.webp)

Figure 16: Translation Performance of HunyuanOCR.

![](images/20b336c850e28d12f08d2d9f600ad5a080e68876eb4f92d5333b04bcafa440a0.webp)

Figure 17: Information Extraction (IE) Performance of HunyuanOCR on Receipts.

![](images/34d9f12d45d65441c037a5fb845a37631d78d53f74c2443a1c2ee74b58c853a9.webp)

Figure 18: Video Subtitle Extraction Performance of HunyuanOCR.

![](images/f77ead700a865831ec1b9f348b63e4da4d9cc09559c17205aaff325624e15c45.webp)

Figure 19: Document &amp; Chart Visual Question Answering (VQA) performance of HunyuanOCR.

[^1]: The Wild version of OmniDocBench will be publicly released in a future update.

[^2]: The DocML multilingual parsing dataset will also be open-sourced in a future release. We invite interested parties to reach out to us for access or evaluation prior to its public release.

[^3]: https://huggingface.co/tencent/Hunyuan-MT-7B
