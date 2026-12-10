---
id: tencent:hunyuan-ocr
title: HunyuanOCR Technical Report
source_url: https://github.com/Tencent-Hunyuan/HunyuanOCR
source_sha256: dd28a2955502cfcceae37f3102b9f24f1ec4493450e59c13afb38ee437ecb57d
ocr_sha256: a29ff13ee1ac9b56f61e2cbc878a74990069a1a1ade795e3808154f427b55ceb
---

## HunyuanOCR Technical Report

## Tencent Hunyuan Vision Team

https://huggingface.co/tencent/HunyuanOCR

https://github.com/Tencent-Hunyuan/HunyuanOCR

![](images/8ea1abbf240104f7dec0138a8c45d81b2b6c7b7f81fcd014c9100b8b336b9423.webp)

![](images/14ce2060048a7ab753ae06f3d9f803bc1f01a7f6a69d47efefde4751fa6f37c0.webp)

![](images/bd41993bd40ce2970a051eeca4a70095b8674dcdd7af98524553147f23f3342c.webp)

![](images/ebdf612dae268ca3f757b18cf09866b250a10d96e056fc25766d1c3ac7dff9a4.webp)  
Figure 1: Performance comparison of HunyuanOCR and other SOTA models.

## Abstract

This paper presents HunyuanOCR, a commercial-grade, open-source, and lightweight (1B parameters) Vision-Language Model (VLM) dedicated to OCR tasks. The architecture comprises a Native Vision Transformer (ViT) and a lightweight LLM connected via an MLP adapter. HunyuanOCR demonstrates superior performance, outperforming commercial APIs, traditional pipelines, and larger models (e.g., Qwen3-VL-4B). Specifically, it surpasses current public solutions in perception tasks (Text Spotting, Parsing) and excels in semantic tasks (IE, Text Image Translation), securing first place in the ICDAR 2025 DIMT Challenge (Small Model Track). Furthermore, it achieves state-of-the-art (SOTA) results on OCRBench among VLMs with fewer than 3B parameters.

HunyuanOCR achieves breakthroughs in three key aspects: 1) Unifying Versatility and Efficiency: We implement comprehensive support for core capabilities, including spotting, parsing, IE, VQA, and translation within a lightweight framework. This addresses the limitations of narrow “OCR expert models” and inefficient “General VLMs”. 2) Streamlined End-to-End Architecture: Adopting a pure end-to-end paradigm eliminates dependencies on pre-processing modules (e.g., layout analysis). This fundamentally resolves error propagation common in traditional pipelines and simplifies system deployment. 3) Data-Driven and RL Strategies: We confirm the critical role of high-quality data and, for the first time in the industry, demonstrate that Reinforcement Learning (RL) strategies yield significant performance gains in OCR tasks.

HunyuanOCR is officially open-sourced on HuggingFace. We also provide a high-performance deployment solution based on vLLM, placing its production efficiency in the top tier. We hope this model will advance frontier research and provide a solid foundation for industrial applications.

## 1 Introduction

Modern Optical Character Recognition (OCR) Long et al. (2021); Zhang et al. (2024a) is a fundamental technology of artificial intelligence that continues to play an important role in promoting digitalization and industrial automation. Traditionally, OCR has mainly focused on extracting text from scanned document images and converting it into machine-readable data. In recent years, with the rapid development of deep learning and multimodal large language model technologies Zhou et al. (2017); Shi et al. (2017); Yin et al. (2024); Liu et al. (2024b), advanced OCR systems have broken through the limitations of scanned documents, now handling diverse layouts, casually captured images, and multilingual as well as handwritten text. Simultaneously, the scope of OCR tasks has expanded to include more challenging capabilities such as complex document parsing, end-to-end information extraction, text-centric visual question answering, and text image translation. Driven by technological innovation, the applications of intelligent OCR have permeated various aspects of industry and everyday life. For example, in office and educational settings Adeshola & Adepoju (2024), OCR enables functions such as literature translation and subject-specific tutoring. In the healthcare field Wang et al. (2025a), OCR facilitates the digital archiving of medical records and correlation analysis, supporting the provision of valuable treatment and health management advice to patients. Even more significantly, OCR systems fill a critical gap in acquiring high-quality corpora for Large Language Models, acting as an essential instrument for unlocking the content of specialized books and historical archives Zhang et al. (2024b).

To address diverse application requirements, the industry has long adopted pipeline-based frameworks, including PaddleOCR Cui et al. (2025b), EasyOCR JaidedAI (2020), and MMOCR Kuang et al. (2021). These approaches construct a sequential processing pipeline by integrating multiple compact expert models, offering benefits such as high modularity and the capacity for task-specific optimization. As a result, they exhibit considerable flexibility in applications like text spotting, document parsing, and translation. Nevertheless, the cascaded structure of multiple models introduces inherent drawbacks, including error propagation and elevated development and maintenance overhead. Recently, with the progress in visual-language models (VLMs), a number of specialized open-source models for OCR and document parsing have been introduced, such as MonkeyOCR Li et al. (2025), Dots.OCR dots (2024), MinerU2.5 Niu et al. (2025), and PaddleOCR-VL Cui et al. (2025a). These efforts aim to enhance parsing accuracy through large-scale modeling. However, due to the limited robustness of current open-source models in handling complex layouts and lengthy text sequences, many still depend on a preliminary layout analysis module Sun et al. (2025); Zhao et al. (2024) to detect document elements, with the VLM subsequently parsing content within localized regions. While this hybrid design improves usability to some degree, it has yet to fully exploit the potential of VLMs for end-to-end joint inference and unified multi-task modeling.

This report introduces HunyuanOCR, a novel open-source multilingual VLM designed for OCR that delivers commercial-grade performance. Departing from conventional pipeline-based frameworks, HunyuanOCR adopts an end-to-end VLM architecture, establishing a unified foundation for multitask learning that effectively overcomes long-standing challenges such as error propagation and high maintenance costs. As summarized in Table 1, our model demonstrates significant advantages across four key dimensions: 1) Comprehensive Capability Coverage: HunyuanOCR supports an extensive range of tasks beyond basic document parsing, including text spotting, end-to-end receipt information extraction, video subtitle recognition, text-centric visual question answering (VQA), as well as multilingual recognition and translation. By integrating these diverse capabilities into a unified modeling framework, it addresses complex and varied application needs, establishing itself as one of the most comprehensive OCR expert models in the open-source community. 2) High Inference Efficiency: Built upon the native Hunyuan VLM architecture, the model contains only 1B parameters while maintaining high computational efficiency. This compact design ensures low latency and makes it suitable for on-device deployment, meeting the practical requirements of resource-constrained environments. 3) Superior Performance: HunyuanOCR outperforms leading open-source alternatives on core benchmarks; for instance, it surpasses MinerU2.5 and PaddleOCR-VL on the OmniDocBench for document parsing. It also excels in specialized tasks—exceeding Qwen3-VL-4B Bai et al. (2025) in text image translation and information extraction, and outperforming PaddleOCR 3.0 and certain commercial Cloud OCR APIs in text spotting tasks. 4) Enhanced Usability and Unified Modeling: The end-to-end VLM architecture enables unified task modeling within a single framework, allowing diverse OCR tasks to be accomplished through a single inference based on natural language instructions. This design eliminates the need for complex model cascading and post-processing, significantly lowering the technical barrier and offering a streamlined, user-friendly solution for diverse application scenarios.

Table 1: Performance comparison of different VLMs and OCR systems across multiple tasks. ✿ indicates Supported and High-Performing, ⏻ indicates Supported with Moderate Performance, and ☆ indicates Supported but Underperforming. Otherwise, it is Not Supported.

<table><tr><td rowspan="2">Model Type</td><td rowspan="2">Inference Type</td><td rowspan="2">Model Name</td><td rowspan="2">Deployment Cost</td><td colspan="5">Task</td></tr><tr><td>Spotting</td><td>Parsing</td><td>Text-VQA</td><td>IE</td><td>Translation</td></tr><tr><td rowspan="5">Casecade Pipeline</td><td rowspan="5">Multi-Step</td><td>PaddleOCR-V5</td><td>low</td><td></td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>BaiduOCR</td><td>low</td><td></td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Marker-1.8.2</td><td>low</td><td>-</td><td>☆</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PP-ChatOCR</td><td>medium</td><td>-</td><td>-</td><td>-</td><td>☆</td><td>-</td></tr><tr><td>PP-DocTranslation</td><td>high</td><td>-</td><td>-</td><td>-</td><td>-</td><td>☆</td></tr><tr><td rowspan="3">Specialized VLMs (Modular)</td><td rowspan="3">two-stage</td><td>MonkeyOCR-pro-3B</td><td>medium</td><td>-</td><td></td><td>-</td><td>-</td><td>-</td></tr><tr><td>MinerU2.5</td><td>low</td><td>-</td><td></td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaddleOCR-VL</td><td>low</td><td>-</td><td></td><td>-</td><td>-</td><td>-</td></tr><tr><td rowspan="3">General VLMs</td><td rowspan="3">One-Step</td><td>Gemini-2.5-Pro</td><td>high</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Seed-1.6-Vision</td><td>high</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>Qwen3-VL-235B-Instruct</td><td>high</td><td></td><td></td><td></td><td></td><td></td></tr><tr><td rowspan="4">Specialized VLMs (End2End)</td><td rowspan="4">One-Step</td><td>Mistral-OCR</td><td>medium</td><td>-</td><td></td><td>-</td><td>-</td><td>-</td></tr><tr><td>Deepseek-OCR</td><td>medium</td><td>-</td><td></td><td>☆</td><td>☆</td><td>-</td></tr><tr><td>dots.ocr</td><td>medium</td><td>-</td><td></td><td>-</td><td>-</td><td>-</td></tr><tr><td>HunyuanOCR</td><td>low</td><td></td><td></td><td></td><td></td><td></td></tr></table>

The HunyuanOCR model adopts an efficient, compact architecture that connects a 0.4B-parameter native-resolution Vision Transformer (ViT) Tschannen et al. (2025) to a 0.5B-parameter Hunyuan Large Language Model (LLM) Tencent (2025) via a learnable pooling MLP adapter. The model is trained following the mainstream two-stage paradigm for VLMs. The first stage, pre-training, involves four steps: vision-language alignment, multi-modal pre-training, long-context pre-training, and application-oriented SFT. This stage utilizes a mixture of large-scale open-source data, synthetic element-level data, and high-quality, end-to-end application-oriented data (e.g., complex long-document parsing and text image translation), totaling approximately 200 million high-quality samples. The second stage, post-training, employs the online reinforcement learning algorithm GRPO with task-specific reward mechanisms, significantly improving the model's accuracy and stability in challenging scenarios such as complex document parsing and text image translation.

This study demonstrates the substantial potential of the end-to-end VLM paradigm when applied to OCR-specific tasks. We attribute the success of HunyuanOCR to two principal insights. First, during pre-training, exposing the model to high-quality, application-aligned data proves critical for performance—especially in complex and long-text document parsing, as well as in text image translation tasks. Second, the design of targeted online reinforcement learning strategies, combined with an emphasis on data diversity and quality, leads to significant gains in OCR-specific VLMs. These improvements are most pronounced in challenging settings such as intricate layout understanding and knowledge-intensive tasks including visual question answering and image-based translation.

## 2 Related Work

The evolution of Optical Character Recognition (OCR) technology, traceable to the 1950s, has exhibited distinct developmental phases. In the initial stage (1950s–1980s), OCR systems were primarily based on template matching and feature engineering, focusing on basic text recognition in scanned documents. The 1990s witnessed a significant breakthrough with the maturation of machine learning theory, as statistical methods such as Hidden Markov Models (HMMs) Eddy (1996) and Support Vector Machines (SVMs) Cortes & Vapnik (1995) were widely adopted, substantially improving recognition accuracy. Entering the 21st century, rapid advances in deep learning catalyzed a paradigm shift in OCR: system architectures have progressively transitioned from traditional modular frameworks to the current paradigm of unified processing enabled by vision-language models.

### 2.1 Traditional OCR Systems

Traditional OCR systems typically employ a highly modularized pipeline architecture. Depending on the requirements of specific application scenarios, such systems often incorporate several core processing modules with distinct functionalities, primarily including, but not limited to: deep learning-based text detection, text recognition, document layout analysis, named entity recognition, and optional text translation modules. Over the past few decades, significant research efforts have been devoted to this direction. Through continuous innovation, numerous models have been developed Zhou et al. (2017); Liao et al. (2017; 2022); Shi et al. (2017; 2018); Lyu et al. (2018); Li et al. (2023); Lyu et al. (2024b); Li et al. (2021); Yu et al., substantially enhancing the accuracy and robustness of each functional module.

Nevertheless, conventional OCR systems still suffer from two fundamental limitations that require urgent resolution. First, at the architectural level, these solutions generally rely on cascading multiple independent functional modules, resulting in highly complex system structures. Taking a typical document parsing task as an example, a fully functional system typically requires integrating at least five key subsystems: a high-precision text detection module, a multilingual text recognition engine, a fine-grained layout analysis component, a specialized mathematical formula recognition module, and a structured table recognition unit. This modular stacking design not only increases deployment complexity and maintenance costs but also requires specialized personnel to perform coordinated tuning of each component. Second, during inference, the multi-stage cascaded processing flow leads to progressive error amplification through a “pipeline effect.” Specifically, inaccuracies in text detection can degrade input quality for subsequent recognition modules, while layout analysis errors may cause incorrect ordering of text blocks. These early-stage inaccuracies ultimately compromise the accuracy and usability of the system’s final output. Consequently, traditional OCR systems often fail to meet practical requirements when handling complex scenarios such as documents with overlapping text or non-standard layouts.

### 2.2 Vision-Language Models

With the rapid advancement of deep learning, large language models (LLMs) Devlin et al. (2019); Radford et al. (2019); Brown et al. (2020); Liu et al. (2024a); Team (2025); Comanici et al. (2025) have achieved remarkable breakthroughs in natural language processing (NLP). Subsequently, VLMs Liu et al. (2023); Achiam et al. (2023); Bai et al. (2025); Comanici et al. (2025); Wang et al. (2025b), which align information across multiple modalities, have demonstrated exceptional capabilities in cross-modal understanding and generation. These models typically employ unified neural network architectures, enabling efficient handling of complex cognitive tasks such as visual recognition, textual comprehension, and multimodal reasoning. The advantages of this paradigm are twofold. First, architecturally, the unified network design supports synergistic multi-task processing, allowing a single model to perform diverse tasks in an end-to-end manner. Second, by leveraging the inherent reasoning abilities of LLMs, this architecture achieves substantial performance gains, particularly in cognition-intensive applications.

#### 2.2.1 General Vision-Language Models

Current mainstream general vision-language models, such as Gemini Comanici et al. (2025) and Qwen-VL Bai et al. (2025), have demonstrated strong OCR capabilities. These models exhibit robust text perception, accurately recognizing both printed and handwritten text while effectively handling complex scenarios involving irregular layouts, low-resolution images, and multilingual content. However, their large parameter size introduces two notable limitations in practical applications. First, inference requires substantial GPU memory and computational resources. Second, they often fail to meet the stringent low-latency requirements of real-world business scenarios.

#### 2.2.2 OCR-Specific Vision-Language Models

To address the aforementioned technical constraints, the development of lightweight, specialized vision-language models for OCR has emerged as a promising solution. Pioneering approaches such as Nougat Blecher et al. (2023) and StructText-V3 Lyu et al. (2024a) attempted to achieve end-to-end processing for document parsing and information extraction within a unified model. Subsequent models including Dolphin Feng et al. (2025), MonkeyOCR Li et al. (2025), Dots.OCR dots (2024), MinerU2.5 Niu et al. (2025), and PaddleOCR-VL Cui et al. (2025a) have drawn inspiration from traditional OCR pipelines. These methods typically first perform layout detection Zhao et al. (2024); Sun et al. (2025) using a dedicated model or a repurposed vision-language model, followed by unified recognition of text blocks, formulas, and tables. While these approaches reduce system complexity and improve accuracy compared to traditional pipelines by leveraging the generalization capability of vision-language models, they remain susceptible to error propagation from the layout analysis stage and fail to fully exploit the benefits of end-to-end optimization.

In contrast, the proposed HunyuanOCR model demonstrates substantial advantages in both technical architecture and application effectiveness across three key dimensions:

1) Fully end-to-end architecture: HunyuanOCR employs a purely end-to-end design that eliminates error accumulation from cascaded processing. This architecture maximizes the potential of end-to-end learning through a systematically optimized training paradigm. From an engineering perspective, the model completes entire workflows in a single inference pass, significantly improving operational efficiency in real-world applications.

2) Comprehensive functional coverage: Leveraging the unified task-handling capability of vision-language models, HunyuanOCR supports not only basic document parsing and text spotting but also advanced functionalities, including information extraction, visual question answering, and cross-lingual translation. Notably, it provides extensive multilingual support for hundreds of global languages, making it one of the most functionally complete specialized OCR solutions available.

3) Superior performance benchmarking: HunyuanOCR achieves exceptional performance, with key metrics significantly surpassing current state-of-the-art models and matching or exceeding the standards of leading commercial OCR APIs.

## 3 Model Design

![](images/9706186eee1761b3237642f7d0eea7eefb1c8dca661071820b12a8bed4c13769.webp)  
Figure 2: The Architecture of HunyuanOCR: An end-to-end framework integrating Native Resolution Visual Encoder, Adaptive MLP Connector, and a Lightweight Language Model for diverse OCR tasks, including: spotting, parsing, information extraction, visual question answering, and text image translation.

HunyuanOCR features a collaborative architecture comprising three core modules: a Native Resolution Visual Encoder, an Adaptive MLP Connector, and a Lightweight Language Model.

Native Resolution Visual Encoder (Hunyuan-ViT) is built upon the SigLIP-v2-400M pre-trained model Tschannen et al. (2025). By incorporating a hybrid generative-discriminative joint training strategy, it significantly enhances the model's ability to comprehend complex visual semantics. The encoder natively supports arbitrary input resolutions through an adaptive patching mechanism that preserves the original aspect ratio, making it particularly suitable for challenging scenarios involving extreme aspect ratios such as long-text documents. The image is divided into patches according to its native proportions, and all patches are processed by the Vision Transformer (ViT) with global attention. This design avoids image distortion and detail loss, leading to notable improvements in text recognition accuracy for difficult cases, including long text lines, extensive documents, and low-quality scans.

Adaptive MLP Connector acts as a bridge between the visual and linguistic domains, implementing a core learnable pooling operation. It employs spatial-dimension adaptive content compression to reduce the sequence length of tokens generated from the visual encoder's high-resolution feature maps, effectively minimizing redundancy. During this process, the module preserves critical semantic information from key areas, such as text-dense regions, thereby achieving an efficient and precise projection of visual features into the input space of the language model.

Lightweight Language Model is based on the densely architected Hunyuan-0.5B model Tencent (2025). It incorporates XD-RoPE, which deconstructs the conventional RoPE Su et al. (2024) into four independent subspaces: text, height, width, and time. This design establishes a native alignment mechanism that bridges 1D text sequences, 2D page layouts, and 3D spatiotemporal information, enabling the model to handle both complex layout parsing (e.g., multi-column recognition) and cross-page document analysis with logical reasoning.

End-to-End Optimization. In contrast to other specialized vision-language OCR models, HunyuanOCR employs a fully end-to-end paradigm for both training and inference. By scaling high-quality, application-oriented data and leveraging reinforcement learning optimization, the system eliminates the need for post-processing and the associated error accumulation typical of pipeline-based architectures. It demonstrates superior robustness in challenging scenarios such as mixed-layout document understanding.

## 4 Data Construction

### 4.1 Task Design

Capitalizing on the architectural advantages of vision-language models, HunyuanOCR integrates various OCR tasks into a single, unified paradigm. This enables one model to address multiple high-frequency tasks across the OCR domain.

#### 4.1.1 Spotting

As a fundamental OCR capability, text spotting requires precise localization and recognition of text within images. HunyuanOCR adopts a standardized instruction template for this task, using the fixed prompt: "Detect and recognize text in the image, and output the text coordinates in a formatted manner." This instruction guides the model to output both line-level text content and corresponding coordinate information. To ensure machine-parsable responses, a structured output format is defined: <ref>text</ref><quad>(x1,y1), (x2,y2)</quad>. Here, text inside the <ref> and </ref> tags denotes the recognized content, and the coordinate sequence within <quad> and </quad> tags specifies the bounding box of the text region using its top-left and bottom-right vertices. All coordinates are normalized to the range [0, 1000] to maintain consistency across input images of varying resolutions.

#### 4.1.2 Parsing

Document parsing constitutes a core OCR capability, whose strategic importance has been heightened by the rapid advancement of large language models (LLMs). It serves not only as a key preprocessing tool for building high-quality training datasets but also as an essential upstream component in retrieval-augmented generation (RAG) systems.

HunyuanOCR provides a comprehensive document parsing solution that supports both fine-grained element-level parsing and full end-to-end document parsing.

Fine-Grained Element Parsing: It supports the independent identification and extraction of specialized document elements, including mathematical formulas, chemical formulas, tables, and charts. Hun-yuanOCR employs standardized instruction templates to guide the parsing of different document elements:

\- Formula Parsing: Using the prompt “Identify the formula in the image and represent it using LaTeX format.”, the model returns the corresponding LaTeX codes of mathematical or chemical formulas.

\- Table Parsing: Using the prompt “Parse the table in the image into HTML.”, the model returns the HTML codes of the tables.

\- Chart Parsing: Using the prompt "Parse the chart in the image, use Mermaid format for flowcharts and Markdown for other charts.", the model adaptively describes the chart using either Mermaid syntax or Markdown based on its type.

End-to-End Document Parsing: HunyuanOCR enables integrated, full-page parsing of documents containing multiple and complex element types. We use the prompt: "Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using LaTeX format, and the parsing should be organized according to the reading order." This instruction guides the model to perform an integrated analysis of the document image, outputting all textual content in its natural reading sequence while intelligently converting any identified tables and formulas into HTML and LaTeX formats, respectively, and outputting the spatial positions of figures or charts in the image with corresponding titles. Additionally, we introduce a generalized prompt called "Extract the text in the image". It is designed for diverse real-world scenarios and guides the model to read any image, such as posters, street views, product packaging, or UI screens, in natural reading order. Detected tables are converted into Markdown format and formulas into LaTeX, producing clean and structured output for broad downstream use.

#### 4.1.3 IE & VQA

HunyuanOCR delivers comprehensive document understanding through robust IE and advanced VQA capabilities.

IE: As a core OCR function, IE precise perceptual localization and deep semantic association. HunyuanOCR provides robust structured extraction with strengths in two primary dimensions:

\- Domain Adaptability: HunyuanOCR is designed for open-world extraction of arbitrary fields, exhibiting strong domain adaptability while being precisely optimized for over 30 common document types. These include 30 types of cards and receipts, the detailed categories are listed in Table 8.

\- Instruction-Driven Control: HunyuanOCR allows granular control via natural language instructions. It supports both targeted single-field extraction (e.g., “Please output the value of < Key >”) and parallel multi-field extraction into structured JSON based on user-provided key lists (e.g., “Extract ['key1', 'key2', ...] and return in JSON format"), enabling seamless adaptation to diverse application scenarios.

\- Video Subtitle Extraction: In response to the instruction “Extract the subtitles from the image,” HunyuanOCR performs subtitle extraction from standard video screenshots, enabling robust handling of text across diverse resolutions, aspect ratios (landscape/portrait), and on-screen positions in both horizontal and vertical orientations.

VQA: HunyuanOCR demonstrates strong open-domain document QA performance, effectively processing open-ended queries about imaged text and generating accurate predictions. Its key capabilities include:

\- Multi-Format Input Support: The model processes diverse inputs including cropped text lines, mathematical formulas, documents, charts, and street-view imagery for perception and understanding.

\- Advanced Reasoning: Beyond basic recognition, it performs complex tasks such as spatial and attribute understanding, logical reasoning, and numerical computation based on visual and textual content.

#### 4.1.4 Text Image Translation

HunyuanOCR incorporates a comprehensive end-to-end image-to-text translation module that supports over 14 source languages—including French, German, Japanese, Korean, and many other widely used or regionally important languages—translating them into either Chinese or English. In addition, the system enables direct bidirectional translation between Chinese and English, covering both general-purpose translation scenarios and document-centric translation tasks with complex layouts.

Beyond language coverage, HunyuanOCR is designed for multi-scenario robustness, handling both document-oriented inputs—such as scanned pages, structured layouts, tables, forms, and dense paragraphs—and general scenes containing natural images with embedded text, signage, posters, captions, and other visually diverse contexts. This allows the model to perform reliable translation under variations in layout complexity, image quality, lighting, distortion, and multilingual content distribution.

To fully activate the model's translation capabilities across different use cases, we design two complementary prompting paradigms:

\- General-purpose Translation Prompt "Extract all text from the image and translate it into Chinese/English." This prompt targets general scene-text translation without assuming any document structure.

\- Document-oriented Translation Prompt "First parse the document, then translate its content into Chinese. Ignore headers and footers; represent equations in LATEX; and render tables in HTML format."

![](images/ba516afc2693b05e905d91e0235c08e97f519d32ba93b4b39edf4ac237cfbaa8.webp)

![](images/4fb4f8bef1d66088559d25658775d55c88dee9de93c415808144a899ca3e8510.webp)  
(a)

![](images/5d4735a9bc08ef149b417069b257fecdaaefec4ac28b807aa938aca056a9d90c.webp)  
(b)

![](images/f199565a4f0af08c9a6e7dd1fdebf06b1b02a33c6e266f83d5a3c39639a7bbe4.webp)  
(c)  
Figure 3: Illustration of image data synthesis and data augmentation results for the HunyuanOCR data pipeline. (a) Multilingual synthetic data with right-to-left (RTL) reading order. (b) Long-document, paragraph-level synthesis with controllable line-level font, language, rotation, and RGB values. (c) Document image warping with realistic defects, including perspective distortion, blur, and local lighting variation. (d) Cross-task data reuse: from spotting data to automated QA generation. (e) Cross-task data reuse: from multilingual parsing data to real-world text translation.

![](images/84b78031a65dc01c4fa930a7d0e2e8d787ea84da1f049c001c91d4423c6f10f7.webp)

Q: What text does the red arrow point to? A: Overview (d)  
![](images/5897093d708934f2712193f8ffa6d2171f44b415353789cc73946823d38206fa.webp)  
(e)

[parsing]
登録 \n 商標 \n# 千壽
\n\n## 純米酒\n\n###
白拍子\n\nセンジュ
シラビョウシ

[translation]
Registered\nTrademark\n# Senju\n\n## Junmai
Sake\n\n###
Shirabyoshi\n\nSenju
Shirabyoshi

This prompt is tailored for English-to-Chinese document image translation requiring structured parsing.

### 4.2 Data Pipelines

To systematically enhance HunyuanOCR's perceptual and comprehension capabilities across diverse scenarios, languages, and layouts, we constructed large-scale, high-quality training data aligned with the core tasks described above. Beyond aggregating public benchmarks, we collected extensive real-world data through web crawling and generated high-quality synthetic samples using proprietary synthesis tools. Via a complete data production and cleaning pipeline (Fig. 3), we built a corpus of over 200 million image-text pairs spanning nine major real-world scenarios—street views, documents, advertisements, handwritten text, screenshots, cards/certificates/invoices, game interfaces, video frames, and artistic typography—and covering more than 130 languages, forming a high-quality multimodal training resource.

#### 4.2.1 Image data synthesis

Building upon the SynthDog framework, we have extended its capabilities to generate high-quality synthetic data for long-document parsing and translation tasks. The system supports paragraph-level rendering in over 130 languages and comprehensively handles bidirectional text layouts (LTR/RTL) as well as complex cursive scripts (Fig. 3(a)–(b)).

The proposed synthesis pipeline exhibits the following core characteristics. First, it enables fine-grained control over text attributes—such as font, color, and orientation—as well as image perturbations, including lighting and shadows, during the rendering process. Second, it accurately simulates complex typographical features, such as handwritten-style fonts and mixed-font typesetting. Furthermore, the system significantly enhances support for low-resource languages, effectively improving cross-lingual generalization in OCR and machine translation. Finally, through a unified architecture, it generates image-text aligned data suitable for a variety of tasks, including spotting, long-document parsing, and cross-lingual translation.

#### 4.2.2 Image data augmentation

We employ an in-house Warping Synthesis Pipeline to simulate realistic imaging defects in photographed and natural-scene documents, thereby enhancing model robustness (Fig. 3(c)). The pipeline incorporates three key functions: geometric deformation via control-point manipulation to emulate folds, curves, and perspective distortions; imaging degradation with motion blur, Gaussian noise, and compression artifacts; and illumination perturbations that model global/local lighting variations, shadows, and reflections. This pipeline substantially improves the robustness of core OCR tasks, such as text spotting, document parsing, and visual question answering.

#### 4.2.3 Question-Answer Pair Generation

We have developed an automated pipeline that integrates Hard Sample Retrieval, QA Generation, and Consistency Verification to produce high-quality VQA data while maximizing cross-task sample reuse. Based on a “single source, multiple uses” principle, the pipeline jointly manages spotting, parsing outputs, and VQA annotations for each image, enabling unified training across text spotting, document parsing, and text-centric VQA tasks.

Hard Sample Retrieval. We employ an automated image and label-based filtering strategy to identify challenging cases from large-scale datasets. Priority is given to samples with low clarity, complex tables or formulas, code snippets, and low-resource language text. This approach ensures that extensive training effectively enhances model performance on these challenging scenarios.

Instructional QA Generation. We designed unified instruction templates to automatically generate question-answer (QA) pairs for multiple types of tasks using a high-performance visual language model (VLM). For instance, the system can produce parsing tasks encompassing the recognition and conversion of elements such as code snippets, formulas, tables, and charts into structured formats, including Markdown, HTML, and JSON. Furthermore, by leveraging textual content, chart attributes, semantic information, and numerical data present in the image, the method generates diverse QA pairs covering information extraction, numerical computation, content summarization, and other reasoning tasks.

Consistency Verification and Data Refinement. We employ a multi-model cross-validation mechanism to evaluate the confidence of generated question-answer (QA) pairs. Data that pass the validation are directly incorporated into the training set to ensure quality, while a subset of the failing cases undergoes manual verification to supplement challenging samples that are difficult for the models to process, thereby enhancing the diversity and coverage of the dataset.

## 5 Training Recipe

### 5.1 Pre-Training

We employ a four-stage training strategy for HunyuanOCR pre-training, as outlined in Table 2. The process begins with Stage 1, which warms up the vision-language bridge. In Stage 2, all model parameters are unlocked for end-to-end multimodal learning. Stage 3 extends the context window to 32k tokens to support long-document parsing and understanding. Finally, Stage 4 conducts application-oriented tuning using standardized instructions and normalized outputs, establishing a solid foundation for subsequent reinforcement learning.

\- Stage-1: In the first stage, we train only the visual encoder (ViT) and a learnable MLP adapter while keeping the language model frozen, aligning visual features with the textual semantic space. The training corpus consists primarily of general image captioning data and synthetic OCR data focused on parsing and recognition tasks, supplemented with a small proportion of plain text ( $\leq 10\%$ ) to preserve the core linguistic capabilities of the language model. This stage emphasizes text parsing and recognition to enhance the model's perception and structured understanding of textual content in images. Training uses approximately 50B tokens, with the learning rate warmed up from $3 \times 10^{-4}$ to a peak value before decaying to $3 \times 10^{-5}$.

\- Stage-2: In the second stage, all model parameters are unfrozen for end-to-end vision-language joint learning, with a focus on enhancing the model's capability for deep understanding and cognitive reasoning of structured content such as documents, tables, and charts. The training data mixture increases the proportion of synthetic samples covering multiple tasks, including text parsing, spotting, translation, and VQA, while retaining approximately ( $\leq 10\%$ ) plain text to maintain instruction-following and linguistic generalization capabilities. The training utilizes approximately 300B tokens with a warmup-cosine learning rate schedule, decaying from $2 \times 10^{-4}$ to $5 \times 10^{-5}$.

\- Stage-3: In the third stage, we extend the model's context window to 32K by incorporating longcontext parsing tasks and lengthy plain text data. This stage uses approximately 80B tokens, decaying the learning rate from $8 \times 10^{-5}$ to $5 \times 10^{-6}$.

Table 2: Overview of the four-stage pre-training recipe for HunyuanOCR pre-training.

<table><tr><td>Stages</td><td>Stage-1</td><td>Stage-2</td><td>Stage-3</td><td>Stage-4</td></tr><tr><td>Purpose</td><td>Vision-Language Alignment</td><td>Multimodal Pre-traning</td><td>Long-context Pre-training</td><td>Application-oriented SFT</td></tr><tr><td>Trainable Parts</td><td>ViT &amp; Adapter</td><td>All</td><td>All</td><td>All</td></tr><tr><td>Learning Rate</td><td> $3e-4 \rightarrow 3e-5$ </td><td> $2e-4 \rightarrow 5e-5$ </td><td> $8e-5 \rightarrow 5e-6$ </td><td> $2e-5 \rightarrow 1e-6$ </td></tr><tr><td>Training Tokens</td><td>50B</td><td>300B</td><td>80B</td><td>24B</td></tr><tr><td>Sequence Length</td><td>8k</td><td>8k</td><td>32k</td><td>32k</td></tr><tr><td>Data Composition</td><td>Pure Text, Synthetic Parsing and Recognition Data, General Image Caption Data</td><td>Pure Text, Synthetic Spotting, Parsing, Translation and VQA Data</td><td>Long Pure Text, Real-world Auto-annotated Data, Long Document Parsing Data, Information Extraction Data</td><td>Human-annotated Data, Hard-negative Data, Standardized Instruction Data.</td></tr></table>

\- Stage-4: We conduct annealing training using carefully curated, human-annotated real-world data supplemented with a small proportion of high-quality synthetic samples, while maintaining a 32K context window to enhance perceptual robustness in complex scenarios. By employing unified instruction templates and standardized output formats across different tasks, we ensure consistency in response patterns throughout the training data. This design not only reduces the model's learning difficulty but also facilitates the design of reward models in subsequent post-training stages. The training utilizes 24B tokens in this stage, with the learning rate linearly decaying from $2 \times 10^{-5}$ to $1 \times 10^{-6}$.

### 5.2 Reinforcement Learning (RL)

Reinforcement learning (RL) algorithms have emerged as a powerful paradigm, achieving remarkable success across various domains involving large language models (LLMs) and multimodal large language models (MLLMs). Notable applications include mathematical reasoning Shao et al. (2024), image segmentation Liu et al. (2025), and omni-multimodal LLMs Zhao et al. (2025). This broad success is largely attributed to RL's ability to align model outputs with verifiable metrics Wen et al. (2025) or human preferences Peng et al. (2025a;b).

While RL has traditionally been applied to large-scale reasoning models, we investigate its application to lightweight OCR models that prioritize efficient and accurate text understanding. Leveraging the structured nature and inherent verifiability of many OCR tasks, we adopt Reinforcement Learning with Verifiable Rewards (RLVR) for closed-form tasks such as text spotting and document parsing. For more open-ended tasks like translation and text-centric VQA, we design reward mechanisms based on an LLM-as-a-judge approach. By integrating RLVR and LLM-as-a-judge techniques, we demonstrate that even lightweight models can achieve significant performance improvements, opening new possibilities for edge and mobile applications.

#### 5.2.1 Data Curation

Our data pipeline emphasizes quality, diversity, and difficulty balance. In terms of quality, we combine high-quality open-source and synthetic datasets, and filter them using LLM-based judging to ensure image-text alignment and the removal of tasks that are easily exploitable (e.g., multiple-choice). For diversity, we cover a broad range of OCR-related tasks mentioned above, and maintain sufficient exploration by discarding samples with low output diversity or zero reward variance. Finally, to balance task difficulty, we employ pass-rate filtering based on model samples, removing both trivial and unsolvable examples.

#### 5.2.2 Reward Design

We adopt a ability-adaptive reward design, where each OCR-related task type has a tailored reward formulation that aligns with its output characteristics.

\- Spotting: For text spotting tasks, which require joint text recognition and bounding box localization, the reward is computed as follows. Each predicted bounding box is first assigned to a ground-truth box by maximizing the Intersection over Union (IoU). The reward for each matched pair is then calculated as one minus the normalized edit distance between the predicted and ground-truth text strings. Any unmatched predictions or ground-truth boxes incur a penalty by contributing a reward of zero to the average. The final reward is the mean score across all evaluated pairs, providing a balanced measure of both localization and recognition accuracy.

\- Document Parsing: Document Parsing aims to convert document images into structured formats containing textual content, mathematical formulas, and tables. The evaluation emphasizes both structural integrity and content accuracy. The reward is computed based on the normalized edit distance between the model's output and the ground-truth reference.

\- VQA: The reward is binary (1 or 0), based on whether the model's answer semantically matches the reference. The scoring model evaluates only content completeness and factual correctness, tolerating minor stylistic differences while enforcing strict alignment on key content elements.

\- Translation: We use a soft reward scheme where a scoring LLM compares the generated output against the reference and assigns a score in the range $[0, 5]$. This raw score is then debias-normalized to $[0, 1]$. Crucially, this normalization is designed to expand the reward granularity in the mid-range (2–4), enabling the model to better capture subtle improvements and differences in translation quality.

#### 5.2.3 Training Strategy

We adopt the Group Relative Policy Optimization (GRPO) algorithm as our main reinforcement learning framework. In each training iteration, GRPO samples a group of responses $(o_{1}, o_{2}, \cdots, o_{G})$ for a given query (q) from the old policy $(\pi_{\theta_{\mathrm{old}}})$ and updates the current policy $(\pi_{\theta})$ by maximizing the objective:

$$
\begin{array}{l} \mathcal {L} _ {G R P O} (\theta) = \mathbb {E} _ {[ q \sim \mathcal {D}, \{o _ {i} \} _ {i = 1} ^ {G} \sim \pi_ {\theta_ {\mathrm{old}}} (\cdot | q) ]} \\ \frac {1}{G} \sum_ {i = 1} ^ {G} \left[ \min \left(\frac {\pi_ {\theta} (o _ {i} | q)}{\pi_ {\theta_ {\mathrm{old}}} (o _ {i} | q)} A _ {i}, \operatorname{clip} \left(\frac {\pi_ {\theta} (o _ {i} | q)}{\pi_ {\theta_ {\mathrm{old}}} (o _ {i} | q)}, 1 - \epsilon , 1 + \epsilon\right) A _ {i}\right) - \beta \mathbb {D} _ {K L} \left(\pi_ {\theta} | | \pi_ {\mathrm{ref}}\right) \right] \end{array}\tag{1}
$$

where $A_{i}$ represents the advantage computed from the group rewards, and $D_{KL}$ is the KL-divergence term for regularization. The $\epsilon$ and $\beta$ control clipping and the strength of KL penalties, respectively.

To ensure stable and reliable training, we enforce length constraints and a strict format during reward computation. Specifically, any output that exceeds the maximum length is immediately assigned a reward of zero. Similarly, for structured tasks like spotting and document parsing, outputs that fail to follow the required schema are also directly penalized with zero reward. These constraints help the optimization process focus exclusively on valid, well-structured, and verifiable outputs, thereby guiding the model to learn accurate reasoning and formatting behavior under constrained conditions.

## 6 Evaluation

### 6.1 Spotting

To comprehensively evaluate the model's text spotting performance across diverse scenarios, we constructed a benchmark comprising nine categories: artistic text, document images, game screenshots, handwritten text, advertisement scenes, card/certificate/invoice images, screen captures, street view text, and video frames. Each category contains 100 images, forming a 900-image evaluation set. Based on this benchmark, we compared HunyuanOCR with traditional pipeline-based open-source models, leading commercial APIs, and general Vision-Language Models (VLMs). The results shown in Table 3 demonstrate that our approach achieves the best overall performance.

Specifically, as an end-to-end VLM solution, HunyuanOCR significantly outperforms traditional pipeline-based methods. Furthermore, compared to general VLMs, our method achieves superior accuracy with substantially fewer parameters, demonstrating notable advantages in both computational efficiency and performance.

Table 3: Comprehensive evaluation of spotting ability on in-house benchmark.

<table><tr><td>Model Type</td><td>Model</td><td>Overall</td><td>Art</td><td>Doc</td><td>Game</td><td>Hand</td><td>Ads</td><td>Receipt</td><td>Screen</td><td>Scene</td><td>Video</td></tr><tr><td rowspan="2">Traditional methods</td><td>PaddleOCR Cui et al. (2025b)</td><td>53.38</td><td>32.83</td><td>70.23</td><td>51.59</td><td>56.39</td><td>57.38</td><td>50.59</td><td>63.38</td><td>44.68</td><td>53.35</td></tr><tr><td>BaiduOCR Baidu (2025)</td><td>61.90</td><td>38.5</td><td>78.95</td><td>59.24</td><td>59.06</td><td>66.70</td><td>63.66</td><td>68.18</td><td>55.53</td><td>67.38</td></tr><tr><td rowspan="4">General VLMs</td><td>Gemini-2.5-Pro Comanici et al. (2025)</td><td>23.44</td><td>21.79</td><td>35.16</td><td>10.02</td><td>38.49</td><td>29.89</td><td>20.80</td><td>17.59</td><td>18.33</td><td>18.90</td></tr><tr><td>Qwen3-VL-2B-Instruct Qwen (2025)</td><td>29.68</td><td>29.43</td><td>19.37</td><td>20.85</td><td>50.57</td><td>35.14</td><td>24.42</td><td>12.13</td><td>34.90</td><td>40.10</td></tr><tr><td>Qwen3-VL-235B-A22B-Instruct Qwen (2025)</td><td>53.62</td><td>46.15</td><td>43.78</td><td>48.00</td><td>68.90</td><td>64.01</td><td>47.53</td><td>45.91</td><td>54.56</td><td>63.79</td></tr><tr><td>Seed-1.6-Vision Seed (2025)</td><td>59.23</td><td>45.36</td><td>55.04</td><td>59.68</td><td>67.46</td><td>65.99</td><td>55.68</td><td>59.85</td><td>53.66</td><td>70.33</td></tr><tr><td>OCR-Specific VLMs</td><td>HunyuanOCR</td><td>70.92</td><td>56.76</td><td>73.63</td><td>73.54</td><td>77.10</td><td>75.34</td><td>63.51</td><td>76.58</td><td>64.56</td><td>77.31</td></tr></table>

Table 4: Parsing performance evaluated across multilingual settings and diverse document scenarios.

<table><tr><td rowspan="2">Model Type</td><td rowspan="2">Model</td><td rowspan="2">Size</td><td colspan="4">OmniDocBench</td><td colspan="4">Wild-OmniDocBench</td><td rowspan="2">DocML</td></tr><tr><td>overall↑</td><td>text↓</td><td>formula↑</td><td>table↑</td><td>overall↑</td><td>text↓</td><td>formula↑</td><td>table↑</td></tr><tr><td rowspan="2">General VLMs</td><td>Gemni-2.5-pro 2025</td><td>-</td><td>88.03</td><td>0.075</td><td>85.92</td><td>85.71</td><td>80.59</td><td>0.118</td><td>75.03</td><td>78.56</td><td>82.64</td></tr><tr><td>Qwen3-VL-235B 2025</td><td>235B</td><td>89.15</td><td>0.069</td><td>88.14</td><td>86.21</td><td>79.69</td><td>0.09</td><td>80.67</td><td>68.31</td><td>81.40</td></tr><tr><td rowspan="3">Specialized VLMs (Modular)</td><td>MonkeyOCR-pro 2025</td><td>3B</td><td>88.85</td><td>0.075</td><td>87.5</td><td>86.78</td><td>70.00</td><td>0.211</td><td>63.27</td><td>67.83</td><td>56.50</td></tr><tr><td>MinerU2.5 2025</td><td>1.2B</td><td>90.67</td><td>0.047</td><td>88.46</td><td>88.22</td><td>70.91</td><td>0.218</td><td>64.37</td><td>70.15</td><td>52.05</td></tr><tr><td>PaddleOCR-VL 2025a</td><td>0.9B</td><td>92.86</td><td>0.035</td><td>91.22</td><td>90.89</td><td>72.19</td><td>0.232</td><td>65.54</td><td>74.24</td><td>57.42</td></tr><tr><td rowspan="4">Specialized VLMs (End2End)</td><td>Mistral-OCR 2025</td><td>-</td><td>78.83</td><td>0.164</td><td>82.84</td><td>70.03</td><td>-</td><td>-</td><td>-</td><td>-</td><td>64.71</td></tr><tr><td>Deepseek-OCR 2025</td><td>3B</td><td>87.01</td><td>0.073</td><td>83.37</td><td>84.97</td><td>74.23</td><td>0.178</td><td>70.07</td><td>70.41</td><td>57.22</td></tr><tr><td>dots.ocr 2024</td><td>3B</td><td>88.41</td><td>0.048</td><td>83.22</td><td>86.78</td><td>78.01</td><td>0.121</td><td>74.23</td><td>71.89</td><td>77.50</td></tr><tr><td>HunyuanOCR</td><td>1B</td><td>94.10</td><td>0.042</td><td>94.73</td><td>91.81</td><td>85.21</td><td>0.081</td><td>82.09</td><td>81.64</td><td>91.03</td></tr></table>

### 6.2 Parsing

We systematically evaluated the model's performance on document parsing using three benchmark datasets. First, we conducted experiments on OmniDocBench Ouyang et al. (2024), a publicly available and comprehensive document parsing benchmark that includes a diverse set of digital and scanned documents covering formulas, tables, paragraphs, and various structural elements. Second, to further assess the model's robustness in real-world captured scenarios, we created a Wild version of OmniDocBench $^{1}$ by printing the original documents and re-capturing them under challenging conditions—such as manual folding, bending, and varying illumination—to simulate realistic distortions encountered in everyday document photography. Finally, we evaluated the model on DocML $^{2}$, our internally curated multilingual parsing dataset designed to assess robustness across multiple languages and acquisition settings. DocML spans both digital/scanned and real-world captured documents across 14 high-frequency non-Chinese/English languages, including German, Spanish, Turkish, Vietnamese, Korean, Malay, Portuguese, Russian, French, Indonesian, Thai, Italian, and Japanese.

$^{1}$ The Wild version of OmniDocBench will be publicly released in a future update.
$^{2}$ The DocML multilingual parsing dataset will also be open-sourced in a future release. We invite interested parties to reach out to us for access or evaluation prior to its public release.

For both OmniDocBench and its Wild variant, we followed the official evaluation protocol described in Ouyang et al. (2024) and report results for HunyuanOCR alongside other leading document parsing models. As shown in Table 4, HunyuanOCR achieves the highest overall performance on both the digital/scanned and real-world captured settings, demonstrating strong generalization across diverse document formats and acquisition conditions. Notably, despite its relatively compact 1B parameter size, HunyuanOCR outperforms larger specialized OCR or VLM-based parsing models. On DocML, we adopt an overall edit-distance-based score as the evaluation metric to comprehensively measure the accuracy and robustness of parsed outputs across multilingual settings. Under this metric, HunyuanOCR demonstrates excellent multilingual parsing performance, achieving state-of-the-art results across all 14 languages. These findings collectively show that HunyuanOCR delivers robust and accurate document parsing across multilingual, multi-scene, and real-world conditions.

### 6.3 IE & VQA

We systematically evaluate the model's performance on information extraction and open-ended visual question answering tasks using three benchmark datasets. First, to assess the model's capability on high-frequency card and document types, we constructed a test set comprising 768 samples across 30 common categories (Table 8), such as identification cards, passports, and invoices. Second, to evaluate text extraction performance in complex scenarios, we built a video subtitle dataset containing 1,000 samples covering diverse video contexts and subtitle styles. Additionally, the model was comprehensively evaluated on OCRBench Liu et al. (2024c), a publicly available benchmark that includes 1,000 test samples and spans multiple competencies, including scene text recognition, handwritten text and formula recognition, information extraction, and open-ended question answering on documents and charts.

We evaluated the first two benchmarks using exact-match accuracy under a unified prompting protocol for multi-field JSON outputs, while adopting the official standard evaluation protocol for OCRBench. HunyuanOCR was compared against leading SOTA VLMs, including Qwen3VL-235B-Instruct, Seed1.6-VL-Instruct, and Gemini-2.5-Pro, using identical prompts and post-processing procedures such as JSON format parsing. As summarized in Table 5, HunyuanOCR achieves the highest overall accuracy across all 30 document categories in card/receipts information extraction and subtitle extraction tasks, despite having only around 1B parameters, significantly outperforming considerably larger VLMs such as Qwen3VL-235B-Instruct, Seed1.6-VL, and Gemini-2.5-Pro. On OCRBench, HunyuanOCR also demonstrates substantially better performance than DeepseekOCR at a similar scale and comparable with the larger Qwen3VL-2B-Instruct model.

Table 5: Evaluation of information extraction and visual question answering tasks.

<table><tr><td>Model</td><td>Cards</td><td>Receipts</td><td>Video Subtitles</td><td>OCRBench</td></tr><tr><td>DeepSeek-OCR Wei et al. (2025)</td><td>10.04</td><td>40.54</td><td>5.41</td><td>430</td></tr><tr><td>PP-ChatOCR PaddleOCR (2025)</td><td>57.02</td><td>50.26</td><td>3.1</td><td>-</td></tr><tr><td>Qwen3-VL-2B-Instruct 2025</td><td>67.62</td><td>64.62</td><td>3.75</td><td>858</td></tr><tr><td>Seed-1.6-Vision Seed (2025)</td><td>70.12</td><td>67.5</td><td>60.45</td><td>881</td></tr><tr><td>Qwen3-VL-235B-A22B-Instruct 2025</td><td>75.59</td><td>78.4</td><td>50.74</td><td>920</td></tr><tr><td>Gemini-2.5-Pro 2025</td><td>80.59</td><td>80.66</td><td>53.65</td><td>872</td></tr><tr><td>HunyuanOCR</td><td>92.29</td><td>92.53</td><td>92.87</td><td>860</td></tr></table>

Table 6: Evaluation of photo translation. We additionally manually annotated DocML with high-quality English and Chinese reference translations to serve as ground-truth labels for evaluating text translation performance.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Size</td><td colspan="2">DocML</td><td>DoTA</td></tr><tr><td>other2en</td><td>other2zh</td><td>en2zh</td></tr><tr><td>Gemni-2.5-Flash Comanici et al. (2025)</td><td>-</td><td>79.26</td><td>80.06</td><td>85.60</td></tr><tr><td>Qwen3-VL-235B-Instruct Qwen (2025)</td><td>235B</td><td>73.67</td><td>77.20</td><td>80.01</td></tr><tr><td>Qwen3-VL-8B-Instruct Qwen (2025)</td><td>8B</td><td>75.09</td><td>75.63</td><td>79.86</td></tr><tr><td>Qwen3-VL-4B-Instruct Qwen (2025)</td><td>4B</td><td>70.38</td><td>70.29</td><td>78.45</td></tr><tr><td>Qwen3-VL-2B-Instruct Qwen (2025)</td><td>2B</td><td>66.30</td><td>66.77</td><td>73.49</td></tr><tr><td>PP-DocTranslation</td><td>-</td><td>52.63</td><td>52.43</td><td>82.09</td></tr><tr><td>HunyuanOCR</td><td>1B</td><td>73.38</td><td>73.62</td><td>83.48</td></tr></table>

### 6.4 Text Image Translation

We systematically evaluated the model's text image translation capability using two benchmark datasets. For public benchmarking, we selected DoTA Liang et al. (2024), a document translation dataset designed for complex and diverse English-layout document scenarios, and used it to assess the model's English-to-Chinese translation performance under realistic document conditions. In addition, we constructed an in-house evaluation benchmark based on DocML, where each sample is annotated with both English and Chinese translations. This internal benchmark enables a comprehensive assessment of translation robustness across multiple languages and a broad range of document types, including both digital/scanned and real-world captured scenes.

To evaluate translation quality, we adopt the COMET Rei et al. (2022) metric, a widely used neural-based evaluation standard for machine translation. As summarized in Table 6, HunyuanOCR surpasses VLMs with over 8B parameters on DoTA, demonstrating strong translation performance in complex document layouts despite its compact 1B scale. Furthermore, we achieved first place in the Track 2.2 OCR-free Small Model of the ICDAR 2025 Competition on End-to-End Document Image Machine Translation Towards Complex Layouts Zhang et al. (2025), validating the effectiveness and generality of our approach. On the DocML evaluation set, HunyuanOCR again outperforms several larger VLMs exceeding 4B parameters, highlighting its robust multilingual translation capability across diverse layouts, languages, and acquisition conditions. These findings collectively demonstrate that HunyuanOCR provides a highly efficient yet powerful solution for text image translation in both public benchmarks and real-world multilingual scenarios.

However, due to its relatively small language model, HunyuanOCR's translation capability lags behind its strong text detection, recognition, and document parsing performance. For applications requiring higher translation accuracy, developers can cascade our multilingual parsing module with Hunyuan-MT-7B $^{3}$ or await our upcoming general vision-language models to further boost overall translation quality.

$^{3}$ https://huggingface.co/tencent/Hunyuan-MT-7B

## 7 Conclusion

In this paper, we present HunyuanOCR, an open-source expert vision-language model that unifies diverse OCR tasks within a lightweight, end-to-end architecture. Our work demonstrates that a compact model with only 1B parameters can achieve competitive performance against larger general-purpose VLMs and traditional pipeline systems, validating the effectiveness of our data-centric training strategy and targeted reinforcement learning approach. HunyuanOCR achieves state-of-the-art results in text spotting, document parsing, and information extraction, while significantly simplifying deployment pipelines. These advancements align with our original goal of balancing versatility with efficiency, as outlined in the abstract. Looking ahead, we will continue to optimize inference efficiency through token compression and architectural improvements, while expanding the model's capability to handle higher-resolution and multi-page documents. Our long-term goal remains to adapt HunyuanOCR for edge-device deployment, further democratizing robust OCR intelligence for real-world applications.

## Contributors

• Project Sponsors: Jie Jiang, Linus

• Project Supervisor: Han Hu

• Project Leader: Chengquan Zhang

\- Core Contributors: Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng

\- Contributors: Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, Qi Yang, Qiming Peng, Bin Luo, Hower Yang, Xinsong Zhang, Jinnian Zhang, Houwen Peng, Hongming Yang, Senhao Xie, Longsha Zhou, Ge Pei, Binghong Wu, Rui Yan, Kan Wu, Jieneng Yang, Bochao Wang, Kai Liu, Jianchen Zhu

## References

Mistral OCR: Free online ai ocr tool to extract text. https://www.mistralocr.com/, 2025. Accessed: 2025-07-30.

Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

Ibrahim Adeshola and Adeola Praise Adepoju. The opportunities and challenges of chatgpt in education. Interactive Learning Environments, 32(10):6159–6172, 2024.

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

Baidu. BaiduOCRAPI, 2025. URL https://ai.baidu.com/tech/ocr/general.

Lukas Blecher, Guillem Cucurull, Thomas Scialom, and Robert Stojnic. Nougat: Neural optical understanding for academic documents. arXiv preprint arXiv:2308.13418, 2023.

Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. Advances in neural information processing systems, 33:1877–1901, 2020.

Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

Corinna Cortes and Vladimir Vapnik. Support-vector networks. Machine learning, 20(3):273–297, 1995.

Cheng Cui, Ting Sun, Suyin Liang, Tingquan Gao, Zelun Zhang, Jiaxuan Liu, Xueqing Wang, Changda Zhou, Hongen Liu, Manhui Lin, et al. Paddleocr-vl: Boosting multilingual document parsing via a 0.9 b ultra-compact vision-language model. arXiv preprint arXiv:2510.14528, 2025a.

Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, et al. Paddleocr 3.0 technical report. arXiv preprint arXiv:2507.05595, 2025b.

Jacob Devlin, Ming-Wei Chang, Kenton Lee, and Kristina Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. In Proceedings of the 2019 conference of the North American chapter of the association for computational linguistics: human language technologies, volume 1 (long and short papers), pp. 4171–4186, 2019.

dots. dots.ocr: Multilingual document layout parsing in a single vision-language model, 2024. URL https://github.com/rednote-hilab/dots.ocr.

Sean R Eddy. Hidden markov models. Current opinion in structural biology, 6(3):361–365, 1996.

Hao Feng, Shu Wei, Xiang Fei, Wei Shi, Yingdong Han, Lei Liao, Jinghui Lu, Binghong Wu, Qi Liu, Chunhui Lin, et al. Dolphin: Document image parsing via heterogeneous anchor prompting. arXiv preprint arXiv:2505.14059, 2025.

JaidedAI. Easyocr, 2020. URL https://github.com/JaidedAI/EasyOCR.

Zhanghui Kuang, Hongbin Sun, Zhizhong Li, Xiaoyu Yue, Tsui Hin Lin, Jianyong Chen, Huaqiang Wei, Yiqin Zhu, Tong Gao, Wenwei Zhang, et al. Mmocr: a comprehensive toolbox for text detection, recognition and understanding. In ACM Multimedia, pp. 3791–3794, 2021.

Minghao Li, Tengchao Lv, Jingye Chen, Lei Cui, Yijuan Lu, Dinei Florencio, Cha Zhang, Zhoujun Li, and Furu Wei. Trocr: Transformer-based optical character recognition with pre-trained models. In Proceedings of the AAAI conference on artificial intelligence, volume 37, pp. 13094–13102, 2023.

Yulin Li, Yuxi Qian, Yuechen Yu, Xiameng Qin, Chengquan Zhang, Yan Liu, Kun Yao, Junyu Han, Jingtuo Liu, and Errui Ding. Structext: Structured text understanding with multi-modal transformers. In Proceedings of the 29th ACM international conference on multimedia, pp. 1912–1920, 2021.

Zhang Li, Yuliang Liu, Qiang Liu, Zhiyin Ma, Ziyang Zhang, Shuo Zhang, Zidun Guo, Jiarui Zhang, Xinyu Wang, and Xiang Bai. Monkeyocr: Document parsing with a structure-recognition-relation triplet paradigm. arXiv preprint arXiv:2506.05218, 2025.

Yupu Liang, Yaping Zhang, Cong Ma, Zhiyang Zhang, Yang Zhao, Lu Xiang, Chengqing Zong, and Yu Zhou. Document image machine translation with dynamic multi-pre-trained models assembling. In Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pp. 7084–7095, 2024.

Minghui Liao, Baoguang Shi, Xiang Bai, Xinggang Wang, and Wenyu Liu. Textboxes: A fast text detector with a single deep neural network. In Proceedings of the AAAI conference on artificial intelligence, volume 31, 2017.

Minghui Liao, Zhisheng Zou, Zhaoyi Wan, Cong Yao, and Xiang Bai. Real-time scene text detection with differentiable binarization and adaptive scale fusion. IEEE transactions on pattern analysis and machine intelligence, 45(1):919–931, 2022.

Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024a.

Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. Advances in neural information processing systems, 36:34892–34916, 2023.

Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. Science China Information Sciences, 67(12), 2024b.

Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. Science China Information Sciences, 67(12):220102, 2024c.

Yuqi Liu, Bohao Peng, Zhisheng Zhong, Zihao Yue, Fanbin Lu, Bei Yu, and Jiaya Jia. Seg-zero: Reasoning-chain guided segmentation via cognitive reinforcement. arXiv preprint arXiv:2503.06520, 2025.

Shangbang Long, Xin He, and Cong Yao. Scene text detection and recognition: The deep learning era. International Journal of Computer Vision, 129(1):161–184, 2021.

Pengyuan Lyu, Minghui Liao, Cong Yao, Wenhao Wu, and Xiang Bai. Mask textspotter: An end-to-end trainable neural network for spotting text with arbitrary shapes. In Proceedings of the European conference on computer vision (ECCV), pp. 67–83, 2018.

Pengyuan Lyu, Yulin Li, Hao Zhou, Weihong Ma, Xingyu Wan, Qunyi Xie, Liang Wu, Chengquan Zhang, Kun Yao, Errui Ding, et al. Structextv3: An efficient vision-language model for text-rich image perception, comprehension, and beyond. arXiv preprint arXiv:2405.21013, 2024a.

Pengyuan Lyu, Chengquan Zhang, Shanshan Liu, Meina Qiao, Yangliu Xu, Liang Wu, Kun Yao, Junyu Han, Errui Ding, and Jingdong Wang. Maskocr: Scene text recognition with masked vision-language pre-training. Transactions on Machine Learning Research, 2024b.

Junbo Niu, Zheng Liu, Zhuangcheng Gu, Bin Wang, Linke Ouyang, Zhiyuan Zhao, Tao Chu, Tianyao He, Fan Wu, Qintong Zhang, et al. Mineru2. 5: A decoupled vision-language model for efficient high-resolution document parsing. arXiv preprint arXiv:2509.22186, 2025.

Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, et al. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations, 2024. URL https://arxiv.org/abs/2412.07626.

PaddleOCR. Pp-chatocr, 2025. URL https://github.com/PaddlePaddle/PaddleOCR.

Shangpin Peng, Weinong Wang, Zhuotao Tian, Senqiao Yang, Xing Wu, Haotian Xu, Chengquan Zhang, Takashi Isobe, Baotian Hu, and Min Zhang. Omni-dpo: A dual-perspective paradigm for dynamic preference learning of llms. arXiv preprint arXiv:2506.10054, 2025a.

Shangpin Peng, Senqiao Yang, Li Jiang, and Zhuotao Tian. Mitigating object hallucinations via sentence-level early intervention. arXiv preprint arXiv:2507.12455, 2025b.

Qwen. Qwen3-vl, 2025. URL https://github.com/QwenLM/Qwen3-VL.

Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. Language models are unsupervised multitask learners. OpenAI blog, 1(8):9, 2019.

Ricardo Rei, José G. C. de Souza, Duarte Alves, Chrysoula Zerva, Ana C Farinha, Taisiya Glushkova, Alon Lavie, Luisa Coheur, and André F. T. Martins. COMET-22: Unbabel-IST 2022 submission for the metrics shared task. In Philipp Koehn, Loïc Barrault, Ondřej Bojar, Fethi Bougares, Rajen Chatterjee, Marta R. Costa-jussà, Christian Federmann, Mark Fishel, Alexander Fraser, Markus Freitag, Yvette Graham, Roman Grundkiewicz, Paco Guzman, Barry Haddow, Matthias Huck, Antonio Jimeno Yepes, Tom Kocmi, André Martins, Makoto Morishita, Christof Monz, Masaaki Nagata, Toshiaki Nakazawa, Matteo Negri, Aurélie Névéol, Mariana Neves, Martin Popel, Marco Turchi, and Marcos Zampieri (eds.), Proceedings of the Seventh Conference on Machine Translation (WMT), pp. 578–585, Abu Dhabi, United Arab Emirates (Hybrid), December 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.wmt-1.52/.

Seed. Seed1.6, 2025. URL https://seed.bytedance.com/en/seed1\_6.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. CoRR, abs/2402.03300, 2024. doi: 10.48550/ARXIV.2402.03300. URL https://doi.org/10.48550/arXiv.2402.03300.

Baoguang Shi, Xiang Bai, and Cong Yao. An end-to-end trainable neural network for image-based sequence recognition and its application to scene text recognition. IEEE Trans. Pattern Anal. Mach. Intell., 39(11):2298–2304, 2017.

Baoguang Shi, Mingkun Yang, Xinggang Wang, Pengyuan Lyu, Cong Yao, and Xiang Bai. Aster: An attentional scene text recognizer with flexible rectification. IEEE transactions on pattern analysis and machine intelligence, 41(9):2035–2048, 2018.

Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024.

Ting Sun, Cheng Cui, Yuning Du, and Yi Liu. Pp-doclayout: A unified document layout detection model to accelerate large-scale data construction. arXiv preprint arXiv:2503.17213, 2025.

Qwen Team. Qwen3 technical report, 2025. URL https://arxiv.org/abs/2505.09388.

Tencent. Hunyuan-0.5b, 2025. URL https://github.com/Tencent-Hunyuan/Hunyuan-0.5B.

Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025.

Bin Wang, Chao Xu, Xiaomeng Zhao, Linke Ouyang, Fan Wu, Zhiyuan Zhao, Rui Xu, Kaiwen Liu, Yuan Qu, Fukai Shang, Bo Zhang, Liqun Wei, Zhihao Sui, Wei Li, Botian Shi, Yu Qiao, Dahua Lin, and Conghui He. Mineru: An open-source solution for precise document content extraction, 2024. URL https://arxiv.org/abs/2409.18839.

Shansong Wang, Mingzhe Hu, Qiang Li, Mojtaba Safari, and Xiaofeng Yang. Capabilities of gpt-5 on multimodal medical reasoning. arXiv preprint arXiv:2508.08224, 2025a.

Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. Internvl3. 5: Advancing open-source multimodal models in versatility, reasoning, and efficiency. arXiv preprint arXiv:2508.18265, 2025b.

Haoran Wei, Yaofeng Sun, and Yukun Li. Deepseek-ocr: Contexts optical compression. arXiv preprint arXiv:2510.18234, 2025.

Xumeng Wen, Zihan Liu, Shun Zheng, Zhijian Xu, Shengyu Ye, Zhirong Wu, Xiao Liang, Yang Wang, Junjie Li, Ziming Miao, et al. Reinforcement learning with verifiable rewards implicitly incentivizes correct reasoning in base llms. arXiv preprint arXiv:2506.14245, 2025.

Shukang Yin, Chaoyou Fu, Sirui Zhao, Ke Li, Xing Sun, Tong Xu, and Enhong Chen. A survey on multimodal large language models. National Science Review, 11(12):nwae403, 2024.

Yuechen Yu, Yulin Li, Chengquan Zhang, Xiaoqiang Zhang, Zengyuan Guo, Xiameng Qin, Kun Yao, Junyu Han, Errui Ding, and Jingdong Wang. Structextv2: Masked visual-textual prediction for document image pre-training. In The Eleventh International Conference on Learning Representations.

Qintong Zhang, Victor Shea-Jay Huang, Bin Wang, Junyuan Zhang, Zhengren Wang, Hao Liang, Shawn Wang, Matthieu Lin, Conghui He, and Wentao Zhang. Document parsing unveiled: Techniques, challenges, and prospects for structured information extraction. CoRR, abs/2410.21169, 2024a.

Qintong Zhang, Bin Wang, Victor Shea-Jay Huang, Junyuan Zhang, Zhengren Wang, Hao Liang, Conghui He, and Wentao Zhang. Document parsing unveiled: Techniques, challenges, and prospects for structured information extraction. arXiv preprint arXiv:2410.21169, 2024b.

Yaping Zhang, Yupu Liang, Zhiyang Zhang, Zhiyuan Chen, Lu Xiang, Yang Zhao, Yu Zhou, and Chengqing Zong. Icdar 2025 competition on end-to-end document image machine translation towards complex layouts. In International Conference on Document Analysis and Recognition, pp. 505–522. Springer, 2025.

Jiaxing Zhao, Xihan Wei, and Liefeng Bo. R1-omni: Explainable omni-multimodal emotion recognition with reinforcement learning. arXiv preprint arXiv:2503.05379, 2025.

Zhiyuan Zhao, Hengrui Kang, Bin Wang, and Conghui He. Doclayout-yolo: Enhancing document layout analysis through diverse synthetic data and global-to-local adaptive perception. arXiv preprint arXiv:2410.12628, 2024.

Xinyu Zhou, Cong Yao, He Wen, Yuzhi Wang, Shuchang Zhou, Weiran He, and Jiajun Liang. EAST: an efficient and accurate scene text detector. In CVPR, pp. 2642–2651. IEEE Computer Society, 2017.

# HunyuanOCR Technical Report

Supplementary Material

This material provides supplementary details to the main paper, including the following sections:

• (A) Recommended Instruction

• (B) Common Supported IE Categories

• (C) Reinforcement Learning Details

\- (C.1) Training Configuration

\- (C.2) Training Dynamics

\- (C.3) Task-wise Performance Improvements

• (D) Element-level Evaluation

• (E) Qualitative examples

## A Recommended Instruction

Table 7 summarizes the recommended instructions for each task supported by HunyuanOCR, and provides a bilingual (Chinese–English) reference. We recommend using the Chinese instructions to ensure the stability and reproducibility of benchmarking results.

Table 7: Bilingual (Chinese–English) Instructions Recommended for Different Task Types.

<table><tr><td>Task</td><td>Chinese</td><td>English</td></tr><tr><td>Spotting</td><td>检测并识别图片中的文字,将文本坐标格式化输出。</td><td>Detect and recognize text in the image, and output the text coordinates in a formatted manner.</td></tr><tr><td rowspan="5">Parsing</td><td>识别图片中的公式,用IATEX格式表示。</td><td>Identify the formula in the image and represent it using IATEXformat.</td></tr><tr><td>把图中的表格解析为HTML。</td><td>Parse the table in the image into HTML.</td></tr><tr><td>解析图中的图表,对于流程图使用Mermaid 格式表示,其他图表使用Markdown 格式表示。</td><td>Parse the chart in the image; use Mermaid format for flowcharts and Markdown for other charts.</td></tr><tr><td>提取文档图片中正文的所有信息用markdown 格式表示,其中页眉、页脚部分忽略,表格用html 格式表达,文档中公式用IATEX格式表示,按照阅读顺序组织进行解析。</td><td>Extract all information from the main body of the document image and represent it in markdown format, ignoring headers and footers. Tables should be expressed in HTML format, formulas in the document should be represented using IATEXformat, and the parsing should be organized according to the reading order.</td></tr><tr><td>提取图中的文字。</td><td>Extract the text in the image.</td></tr><tr><td rowspan="3">Information Extraction</td><td>输出Key 的值。</td><td>Output the value of Key.</td></tr><tr><td>提取图片中的:[&#x27;key1&#x27;,&#x27;key2&#x27;,...]的字段内容,并按照JSON 格式返回。</td><td>Extract the content of the fields: [&#x27;key1&#x27;,&#x27;key2&#x27;, ...] from the image and return it in JSON format.</td></tr><tr><td>提取图片中的字幕。</td><td>Extract the subtitles from the image.</td></tr><tr><td rowspan="2">Translation</td><td>先解析文档,再将文档内容翻译为中文,其中页眉、页脚忽略,公式用IATEX格式表示,表格用html格式表示。</td><td>First parse the document, then translate its content into Chinese. Ignore headers and footers; represent equations in IATEX; and render tables in HTML format.</td></tr><tr><td>提取图中文字,并将其翻译成中文/英文。</td><td>Extract all text from the image and translate it into Chinese/English.</td></tr></table>

## B Common Supported IE Categories

Table 8 summarizes the common card and receipt types covered by the 30 IE tasks. The card side includes more than ten categories, such as ID cards, band cards, passports, social security cards, business licenses, driver's licenses, vehicle licenses, etc.. The receipt side also spans over ten types, including shopping receipts, taxi receipts, VAT invoices, train tickets, bus tickets, itineraries, bank slips, etc..

Table 8: Common document categories for IE tasks, grouped into Cards & Certificates and Receipts.

<table><tr><td>Cards &amp; Certificates</td><td>Receipts</td></tr><tr><td>ID cards</td><td>Shopping receipts</td></tr><tr><td>Bank cards</td><td>Taxi receipts</td></tr><tr><td>Social security cards</td><td>Ferry tickets</td></tr><tr><td>Passports</td><td>Train tickets</td></tr><tr><td>Household registers</td><td>Bus tickets</td></tr><tr><td>Mainland travel permits</td><td>Itineraries</td></tr><tr><td>Business licenses</td><td>Express waybills</td></tr><tr><td>Driver&#x27;s licenses</td><td>VAT invoices</td></tr><tr><td>Public institution certificates</td><td>Bank slips</td></tr><tr><td>Vehicle licenses</td><td>Medical inspection reports</td></tr><tr><td>Professional qualification certificates</td><td>Prescriptions</td></tr><tr><td>Tax registration certificates</td><td>Medical records</td></tr><tr><td>Medical insurance vouchers</td><td>Checks</td></tr><tr><td>Road transport certificates</td><td>Ride-hailing itineraries</td></tr><tr><td>Vehicle certificates of conformity</td><td>Takeout orders</td></tr></table>

## C Reinforcement Learning Details

In this section, we provide additional details on the reinforcement learning (RL) stage of HunyuanOCR beyond the description in the main text Sec. 5.2. We first summarize the RL training configuration (Sec. C.1), then present the training dynamics (Sec. C.2), and finally analyze the performance improvements brought by RL training (Sec. C.3).

### C.1 Training Configuration

The detailed training setup for RL is listed in Tab. 9. We adopt a constant learning rate schedule with Adam optimizer, a large global batch size, and long-context settings to fully exploit the long-document understanding capability of HunyuanOCR. No explicit KL penalty is applied during RL, allowing the policy to adjust more freely under the guidance of task-specific rewards. For rollout generation, we use a low temperature of 0.85 and sample N = 8 responses per prompt to obtain a diverse set of candidates for reward evaluation and policy updates.

### C.2 Training Dynamics

The training dynamics of the RL stage are visualized in Fig. 4, where we track two key statistics: the proportion of samples receiving reward 1 at each step, and the mean reward value. As training progresses, the mean reward increases steadily. This consistent upward trend indicates that the policy gradually learns to produce outputs that better satisfy the task-specific reward criteria, validating the effectiveness and stability of the RL process.

### C.3 Task-wise Performance Improvements

After RL training, we observe substantial gains across multiple OCR-related tasks.

Spotting. The spotting ability of HunyuanOCR improves significantly, especially on Art and Screen scenarios, where the scores increase by more than 2 points. We attribute these gains to the rule-based reward design for the spotting task, which can assess the discrepancy between the predicted outputs and ground-truth annotations at a fine-grained level. This encourages the model to simultaneously improve both the accuracy of the predicted bounding boxes and the correctness of the recognized text.

Parsing. For the parsing task, the score on OmniDocBench increases from 92.5 to 94.1 after RL training. This improvement further demonstrates the effectiveness of the rule-based reward design, which precisely measures content consistency between the model's outputs and the reference text.

Table 9: Training setup for reinforcement learning.

<table><tr><td>Setting</td><td>Value</td></tr><tr><td colspan="2">Actor</td></tr><tr><td>Learning rate</td><td>8e-7</td></tr><tr><td>Micro batch size per GPU</td><td>1</td></tr><tr><td>Optimizer</td><td>Adam</td></tr><tr><td>Lr schedule</td><td>Constant</td></tr><tr><td>zero-stage</td><td>3</td></tr><tr><td>Global batch size</td><td>512</td></tr><tr><td>Max prompt length</td><td>6144</td></tr><tr><td>Max response length</td><td>16384</td></tr><tr><td>KL loss coefficient</td><td>0</td></tr><tr><td colspan="2">Rollout</td></tr><tr><td>Temperature</td><td>0.85</td></tr><tr><td>N</td><td>8</td></tr><tr><td>Top-p</td><td>0.95</td></tr><tr><td>Tok-k</td><td>50</td></tr></table>

![](images/ee357b1e7c532ffb475e4efbb434df37a96b5a3d08efb8ecf2a3cc05fd156799.webp)

![](images/5a1305fa0cf0a9f9686b5da909e25b18cbd18f0d3a407e3b06e12d8afbea778d.webp)  
Figure 4: Training dynamics of RL. We show the proportions of all-one rewards and the mean reward value, which increases steadily over the course of training.

Information Extraction, VQA, and Translation. In addition, the information extraction (IE) task improves by about 2 points, the average score on OCRBench increased by 3.3, and the text image translation task also shows noticeable gains. These results indicate that the LLM-as-a-judge-based reward design can effectively guide the model to produce more faithful and semantically accurate outputs in higher-level understanding tasks.

Discussion. In summary, we attribute the effectiveness of RL in HunyuanOCR primarily to two factors:

\- High-quality training data. Carefully curated and diverse RL training data provide a solid foundation for the model to learn robust behaviors across spotting, parsing, IE, and translation scenarios.

\- Fine-grained reward design. Task-specific, fine-grained reward functions (both rule-based and LLM-as-a-judge-based) allow the model to receive precise feedback on multiple aspects of its outputs, leading to balanced improvements in recognition accuracy, structural parsing, and semantic understanding.

These elements work together to make the RL stage an effective complement to supervised training, yielding a more capable and reliable HunyuanOCR model.

## D Element-level Evaluation

To conduct a focused evaluation of formula recognition and table recognition, we apply targeted cropping to formula regions and table within the OmniDocBench1.5 benchmark. This preprocessing step isolates the relevant structural components, enabling a more precise assessment of the corresponding capabilities of HunyuanOCR.

For evaluating cropped formulas, we employ the prompt “识别图片中的公式，用IATEX格式表示。” Similarly, for assessing cropped table elements, we use the prompt “把图中的表格解析为HTML。” The corresponding results are summarized in Table 10. Across both tasks, HunyuanOCR demonstrates strong capability in fine-grained element parsing. These findings suggest that, when high-precision recognition

Table 10: Comparison of OmniDocBench-Table-block and OmniDocBench-Formula-block Performance.

<table><tr><td rowspan="2">Model</td><td colspan="2">Table</td><td colspan="3">Formula</td></tr><tr><td>Overall TEDS↑</td><td>Structural TEDS↑</td><td>Overall CDM↑</td><td>EN CDM↑</td><td>ZH CDM↑</td></tr><tr><td>MinerU2-VLMWang et al. (2024)</td><td>0.9002</td><td>0.9369</td><td>0.8286</td><td>0.9616</td><td>0.6956</td></tr><tr><td>dots.ocr</td><td>0.8194</td><td>0.8442</td><td>0.4641</td><td>0.4868</td><td>0.4414</td></tr><tr><td>MinerU2.5</td><td>0.9005</td><td>0.9539</td><td>0.9187</td><td>0.9751</td><td>0.8623</td></tr><tr><td>PaddleOCR-VL</td><td>0.9195</td><td>0.9543</td><td>0.9453</td><td>0.9677</td><td>0.9228</td></tr><tr><td>HunyuanOCR</td><td>0.9574</td><td>0.9771</td><td>0.9695</td><td>0.9706</td><td>0.9645</td></tr></table>

of specific sub-elements is required, users may leverage prompts tailored separately for formulas and tables to achieve optimal inference performance.

## E Qualitative examples

![](images/8e634106574794a2ee51308101900cac368fef9621061d36446d8608bd4e1f50.webp)

Visualization of HunyuanOCR output  
![](images/2f53e1ed2592f915c04de23d483328b4680957a7efef39046d6d9589a7735549.webp)  
Prompt: 检测并识别图片中的文字，将文本坐标格式化输出。

HunyuanOCR: <ref>亲爱的</ref><quad>(22,160),(888,788)</quad>

Figure 5: Robust Text Spotting Results of HunyuanOCR on Artistic Font.

![](images/5a8da4134fa68a194f8e72fe3301ba1e3b486d097637761c147fad157ad381b7.webp)

## Visualization of HunyuanOCR output

![](images/8560f1e077eb852de94c752abcabda0a5c4b254db57284d1ee3dfc051e81961a.webp)

## Prompt: 检测并识别图片中的文字，将文本坐标格式化输出。

<ref>上海保利大剧院管理有限公司</ref><quad>(291,90)(729,139)</quad><ref>舞台幕布管理制度</ref><quad>(177,143)(319,171)</quad><ref>舞台木地板管理制度</ref><quad>(428,156)(599,183)</quad><ref>舞台临时配电柜管理制度</ref><quad>(688,165)(858,191)</quad><ref>一、剧院所有幕布均应进行防火处理。</ref><quad>(146,179)(298,198)</quad><ref>二、使用剧院大幕、边沿幕、二道幕、天幕，不要</ref><quad>(144,197)(346,220)</quad><ref>一、为进一步加强剧院舞台地板的管理，提供一个平整、完好的舞台</ref><quad>(384,192)(635,212)</quad><ref>地板和演出场地。特制定剧院舞台地板使用管理制度，请服从副</ref><quad>(401,207)(636,226)</quad><ref>一、使用舞台临时配电柜，应与剧院专职电工联系</ref><quad>(683,202)(862,218)</quad><ref>校址、拖地、堆积幕布。以免损坏幕布。</ref><quad>(162,217)(324,237)</quad><ref>院工作人员的管理，自觉遵守以下规定。</ref><quad>(401,222)(550,239)</quad><ref>并提供用电容量，经确认同意后方可接电操作。</ref><quad>(701,216)(864,233)</quad><ref>三、移动剧院幕布。经舞台机械主管人员的同意后</ref><quad>(142,236)(345,257)</quad><ref>二、操作人员须持有效低压电工操作证书，严格扶</ref><quad>(685,245)(863,262)</quad><ref>方可进行。</ref><quad>(160,256)(202,271)</quad><ref>后舞台指定区域，禁止将上述器材直接堆放在主舞台区域，进景</ref><quad>(402,253)(638,272)</quad><ref>行国家有关低压电操作规程，严禁非电工和不</ref><quad>(703,261)(865,277)</quad><ref>四、移动或拆除幕布时，要在剧院舞台机械人员的</ref><quad>(139,276)(344,296)</quad><ref>期间，主舞台区域将实行封闭管理，谢绝穿行。</ref><quad>(402,269)(576,286)</quad><ref>规范操作。</ref><quad>(705,276)(742,289)</quad><ref>四、接电完成后请不要合闸，待剧院专职电工检查</ref><quad>(688,291)(868,307)</quad><ref>正确指导方可可行。</ref><quad>(157,297)(247,312)</quad><ref>（1）请在侧舞台或后舞台进行拆箱、组景、取灯等操作。</ref><quad>(390,300)(593,317)</quad><ref>合格后，方可合闸通电。</ref><quad>(706,308)(792,322)</quad><ref>五、保持幕布与灯光距离大于50cm。必要时进行</ref><quad>(135,316)(339,336)</quad><ref>（2）搬运灯具箱、景片时，应拍离舞台地面后再移动，禁止在舞台地</ref><quad>(389,317)(639,335)</quad><ref>四、演出结束后，应派专人负责拉闸断电。经确认</ref><quad>(690,322)(871,338)</quad><ref>背杆等相应处理。</ref><quad>(154,337)(226,352)</quad></quadr>板上拖拉，避免由于搬运不当损坏舞台地板</ref><quad>(400,334)(569,349)</quad><ref>无误后方可离去。</ref><quad>(708,339)(770,351)</quad><ref>六、不要在幕布周围60cm范围内摆放烟机、干冰</ref><quad>(132,356)(337,376)</quad></quadr>（3）在舞台上搭装平台或放置置物时，应在与舞台面接触处加铺防护</ref><quad>(388,350)(641,367)</quadr>；（请将废弃的铁丝、钉子等硬物及时清理，以免划伤舞台地板</ref><quad>(399,366)(647,383)</quadr></quadr>；（机、雪花机、流动灯具等，以免损坏幕布。</ref><quad>(151,378)(327,396)</quadr></quadr>（4）舞台区域严禁使用大力胶、双面胶、透明胶等粘性较强的胶带。</ref><quad>(388,382)(637,400)</quadr></quadr>注意事项</ref></quadr>(741,388)(835,412)</quadr></quadr>七、幕布如有破损，尽快修复，避免范围扩大。</ref><quad>(128,398)(326,417)</quadr></quadr>严禁在舞台地板上钉钉子。</ref><quad>(399,400)(499,414)</quadr></quadr>八、幕布储藏时要做到防潮、防火、防尘、防尘</ref><quad>(126,419)(335,438)</quadr></quadr>（5）演出使用的灯具等应加垫石棉布、防火帆布或绝缘胶垫后再放置</ref><quad>(387,416)(643,433)</quadr></quadr>一、吊杆等舞台设备在上方运行时，下方禁止站人或走动。<ref><quad>(691,424)(889,439)</quadr></quadr>；舞台地板上使用，禁止直接放置在舞台地板上。</ref><quad>(399,433)(580,448)</quadr></quadr>以防发生意外。</ref><quad>(709,439)(760,451)</quadr></quadr>六、在舞台运输道具、景片等时应使用轮式运输工具，要求：运输工</ref><quad>(386,450)(645,466)</quadr></quadr>二、道具轻掌轻放，以免划伤舞台地板</ref><quad>(693,451)(830,467)</quadr></quadr>；具配置完好橡胶轮，轮宽≥ 2.5cm。重量< 150kg。否则应加做地</ref><quad>(398,467)(644,485)</quadr></quadr>三、如需使用剧院大型舞台设备时（乐池、升降台等）。</ref><quad>(693,468)(886,482)</quadr></quadr>；板防护，经剧院舞台技术人员确认后方可使用。</ref><quad>(398,484)(581,499)</quadr></quadr>；要做好相应安全措施并签订大型设备使用安全协议书。</ref><quad>(711,482)(896,496)</quadr></quadr>四、舞台铺设电缆时要使用过线板或将线缆铺设整齐固定。</ref><quad>(695,497)(897,511)</quadr></quadr></quadr>（7 铺地胶、地布、地毯前，应将所铺舞台区域打扫干净，将钉子）、</ref><quad>(386,501)(642,518)</quadr></quadr>以免搅拌演员或其他工作人员，如因需要在观众座够</ref><quad>(714,511)(896,525)</quadr></quadr></quadr>；演出单位外加临时灯具管理制度</ref><quad>(120,509)(331,533)</quadr></quadr>；铁丝等硬物清理出舞台区域，以免造成舞台地板或所铺物的损坏。</ref><quad>(397,519)(652,535)</quadr></quadr>设线路时，请靠边铺设整齐、固定。以免搅拌观众。</ref><quad>(713,526)(893,539)</quadr></quadr>并使用剧院指定胶布。</ref><quad>(397,537)(483,552)</quadr></quadr>五、舞台须安装大屏幕或大型设备时一定要固定牢固。以</ref><quad>(698,540)(898,554)</quadr></quadr>一、演出单位外加临时灯具设备技术指标要符合国</ref><quad>(115,555)(330,571)</quadr></quadr></quadr>（8）严禁在主舞台区域进行喷漆、上胶、上色等。如实确实需要，应在</ref><quad>(385,554)(649,570)</quadr></quadr></quadr>免伤人或带来财产损失。</ref><quad>(716,555)(800,568)</quadr></quadr>家的安全生产标准，并了解安装位置及数量。</ref><quad>(134,575)(326,592)</quadr></quadr>剧院指定的施工地点进行作业。</ref><quad>(396,572)(519,587)</quadr></quadr>六、舞台下方全是电气设备，请您勿将水等液体饮料带上</ref><quad>(699,570)(901,584)</quadr></quadr>二、外加临时灯具如要接入剧院灯光系统，应试亮</ref><quad>(111,597), (329,613)<quadr></quadr></quadr>（9）保持舞台清洁，请勿乱扔废弃物品。</ref><quad>(385,591)(537,606)</quadr></quadr>舞台，以防引发电气事故。</ref><quad>(718,586),(811,598)</quadr></quadr>七、如图方自带音响设备，请你提供一路信号给剧场化妆</ref><quad>(702,603), (904,614)</quadr></quadr>后方可接入本系统。灯具串功率不得超过剧院</ref><quad>(130,619), (329,635)</quadr></quadr>四、演出时：<ref><quad>(375,611), (427,625)</quadr></quadr>间使用，以免耽误演员上场</ref><quad>(720,616), (821,628)/quadr></quadr></quadr>标准（dkw），外加临时灯具总功率不得超过</ref><quad>(128,640), (329,658)</quadr></quadr></quadr>（1）切换场景时，应将影片、道具等抬舞舞台地面后再移动。严禁在</ref><quad>(383,627), (652,644)</quadr></quadr></q>
八、如图方需要外接电源，请团方技术人员将线缆铺设至</ref><quad>(703,631), (907,645)</quadr></quadr></quadr>剧院用电安全范围</ref><td></p>
</ref>

<reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</reference>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>
</page>

<reference>
<|content\_end|>

Figure 6: Robust Text Spotting Results of HunyuanOCR on Dense Documents.

![](images/ab1cfcd9008edf23299beca052dace7c909faddcf2b9d19ca48e008867e842c1.webp)  
Prompt: 检测并识别图片中的文字，将文本坐标格式化输出。  
HunyuanOCR: <ref>22:15</ref><quad>(165,20),(245,33)</quad><ref>HD</ref><quad>(716,19),(737,25)</quad><ref>HD</ref><quad>(770,19),(794,25)</quad><ref>41</ref><quad>(902,23),(926,31)</quad><ref>6</ref><quad>(862,29),(874,34)</quad><ref></ref><quad>(49,61),(72,79)</quad><ref>台湾文献史料丛刊一...Anna's Archive.pdf</ref><quad>(194,61),(925,81)</quad><ref>弁言</ref><quad>(837,281),(883,345)</quad><ref>本用「目」裁，自弘光帝即位至北狩一年期，有二百七十日日有事</ref><quad>(663,239),(694,785)</quad><ref>在「晚明史籍考」著，今珍藏抄本整理排印，一罕之。</ref><quad>(710,239),(743,725)</quad><ref>本「偏安排日事」，凡十四卷，不著撰人；按月排日南明弘光朝事。考此</ref><quad>(757,268),(791,785)</quad><ref>；且所多引用章奏原文，甚具史料值。其中於款北一事，他，亦所</ref><quad>(610,240),(647,785)</quad><ref>。南都陷後，著有。</ref><quad>(571,240),(600,438)</quad><ref>不抄本通病，往往「百出」，正；今就整理所，事如下；</ref><quad>(526,267),(555,769)</quad><ref>（一）卷二「（崇十七年）六月壬戌」日下末首端原有衍文「壬戌（此二字，</ref><quad>(476,275),(510,785)</quad><ref>原本所；添上方）」十六字，今已略去。此由抄粗疏之，姑不必深</ref><quad>(385,238),(415,785)</quad><ref>究。卷五「九月」末「吏部侍郎捷署部事」及卷六「十月癸未」日下「起原任吏</ref><quad>(378,238),(409,785)</quad><ref>科都安行、通政司若金俱都察院右都御史」「日」下分别附有按，</ref><quad>(339,238),(370,785)</quad><ref>明「原本」如何如何，有所移改（文繁不，各）；足所「原本」，</ref><quad>(288,238),(322,785)</quad><ref>多。因疑上述「原本」，非原本；而今所抄本，或已手抄之本</ref><quad>(237,238),(273,785)</quad><ref>（二）卷四「（崇十七年）八月癸酉」日下「吏部徐石麒政七款……」</ref><quad>(150,272),(188,778)</quad><ref>（卷七「十一月辛丑」日下一亦有，不）。</ref><quad>(198,243),(230,562)</quad><ref>偏安排日事</ref><quad>(100,301),(126,366)</quad><ref>目录</ref><quad>(100,923),(151,935)</quad><ref>打开方式</ref><quad>(323,923),(426,934)</quad><ref>转存</ref><quad>(598,923),(650,935)</quad><ref>删除</ref><quad>(848,923),(900,935)</quad>

Figure 7: Robust Text Spotting Performance of HunyuanOCR in Complex Document Scenarios.

![](images/b268b16a2e55218bc8e369d570a5ca63fdc4958e0b3ec36b7487a083722b59b4.webp)

![](images/bca8bc2665bd66f53c3c82c96e2f6441b70f81f66a377d78b803ec82e2bc0d3c.webp)  
Figure 8: Robust Parsing Performance of HunyuanOCR in Complex Figure Scenarios.

高一2407班下学期课表（2025年2月17日执行）

## Input image

![](images/edfcb5d9b42aa162bb2981225694132c3ee8fb4a0dd2f47c5156a87a56c4e2f3.webp)

Visualization of HunyuanOCR output 高一2407班下学期课表（2025年2月17日执行）

<table><tr><td>时间</td><td>节次</td><td>星期一</td><td>星期二</td><td>星期三</td><td>星期四</td><td>星期五</td><td>星期六</td><td>星期日</td></tr><tr><td>7:00</td><td colspan="7">到班</td><td rowspan="3">07:50 到班</td></tr><tr><td>07:00—07:20</td><td>晨读</td><td></td><td>英语</td><td>语文</td><td>英语</td><td>语文</td><td>语文</td></tr><tr><td>07:20—07:50</td><td>早自习</td><td>英语/升旗</td><td>语文</td><td>英语</td><td>语文</td><td>英语</td><td>英语</td></tr><tr><td>08:00—08:40</td><td>1</td><td>语文</td><td>英语</td><td>数学</td><td>英语</td><td>语文</td><td>英语</td><td rowspan="7">辅优</td></tr><tr><td>08:50—09:30</td><td>2</td><td>英语</td><td>数学</td><td>数学</td><td>英语</td><td>英语</td><td>英语</td></tr><tr><td>09:30—10:00</td><td colspan="7">大课间活动</td></tr><tr><td>10:00—10:40</td><td>3</td><td>物理</td><td>物理</td><td>语文</td><td>数学</td><td>数学</td><td>自习</td></tr><tr><td>10:40—10:50</td><td colspan="7">眼保健操</td></tr><tr><td>10:50—11:30</td><td>4</td><td>历史</td><td>语文</td><td>英语</td><td>语文</td><td>生物</td><td>语文</td></tr><tr><td>11:40—12:20</td><td>5</td><td>数学</td><td>语文</td><td>阅读</td><td>物理</td><td>物理</td><td>语文</td></tr><tr><td>12:20—13:05</td><td colspan="8">午餐+打扫卫生</td></tr><tr><td>13:05—13:20</td><td colspan="8">中/英文练字</td></tr><tr><td>13:20—14:00</td><td colspan="8">午休</td></tr><tr><td>14:10—14:50</td><td>6</td><td>生物</td><td>自习</td><td>化学</td><td>地理</td><td>体育</td><td>生物</td><td>化学</td></tr><tr><td>15:00—15:40</td><td>7</td><td>信息</td><td>生物</td><td>地理</td><td>美术</td><td>音乐</td><td>生物</td><td>化学</td></tr><tr><td>15:50—16:30</td><td>8</td><td>化学</td><td>化学</td><td>体育</td><td>历史</td><td>化学</td><td>数学</td><td>物理</td></tr><tr><td>16:40—17:20</td><td>9</td><td>心理单/校本双</td><td>听力</td><td>生物</td><td>劳动</td><td>听力</td><td>数学</td><td>物理</td></tr><tr><td>17:20—17:50</td><td colspan="6">晚餐</td><td rowspan="9">休息</td><td>晚餐</td></tr><tr><td>17:50—18:10</td><td colspan="6">活动+打扫卫生</td><td>活动</td></tr><tr><td>18:10—18:50</td><td colspan="6">晚提前</td><td>换座位</td></tr><tr><td>19:00—19:45</td><td>晚一</td><td>生物</td><td>物理</td><td>生物</td><td>物理</td><td>数学</td><td>班会</td></tr><tr><td>19:45—19:50</td><td colspan="6">眼保健操</td><td>眼保健操</td></tr><tr><td>20:00—20:45</td><td>晚二</td><td>数学</td><td>化学</td><td>数学</td><td>化学</td><td></td><td>自习</td></tr><tr><td>20:55—21:40</td><td>晚三</td><td></td><td>数学自习</td><td></td><td>数学自习</td><td></td><td></td></tr><tr><td>21:40—21:45</td><td colspan="6">放学</td><td></td></tr><tr><td>22:30</td><td colspan="6">熄灯睡觉</td><td></td></tr></table>

Prompt: 提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，表格用html格式表达，文档中公式用latex格式表示，按照阅读顺序组织进行解析。

HunyuanOCR: <table><caption>高一2407班下学期课表（2025年2月17日执行）</caption><td>时间</td><td>节次</td><td>星期一</td><td>星期二</td><td>星期三</td><td>星期四</td><td>星期五</td><td>星期六</td><td>星期日</td></tr><tr><td>7:00</td><td>td colspan="7">到班</td><td>rowspan="3">07:50 到班</td></tr><tr><td>07:00-07:20</td><td>td>晨读</td><td>td></td><td>英 语</td><td>语文</td><td>英语</td><td>语文</td><td>语文</td></tr><tr><td>07:20-07:50</td><td>td>早自习</td><td>英语/升旗</td><td>语文</td><td>英语</td><td>语文</td><td>英语</td></tr><tr><td>08:00-08:40</td><td>1</td><td>语 文</td><td>英 语</td><td>数 学</td><td>英 语</td><td>语文</td><td>英语</td></tr><tr><td>08:50-09:30</td><td>2</td><td>英语</td><td>数 学</td><td>数 英 语</td><td>英语</td></tr><tr><td>09:30-10:00</td><td>colspan="7">大课间活 动</td></tr><tr><td>10:00-10:40</td><td>3</td><td>物理</td><td>物 理</td><td>语文</td><td>数 学</td><td>数 学</td><td>自 习</td></tr><tr><td>10:40-10:50</td><td>colspan="7">眼 保 健 操</td></tr><tr><td>10:50-11:30</td><td>4</td><td>历史</td><td>语 文</td><td>英 语</td><td>语 文</td><td>生 物</td><td>语 文</td></tr><tr><td>11:40-12:20</td><td>5</td><td>数 学</td><td>语 文</td><td>阅 读</td><td>物 理</td><td>物 理</td><td>语文</td></tr><tr><td>12:20-13:05</td><td>12:20-13:05</td></tr><tr><td>13:05-13:20</td><td>6<sub>12:20-13:05</sub></tr><tr><td>13:20-13:05</sub></tr></table>
中/英文练字</td></tr><tr><tr><td>13:20-14:00</sub></tr><tr><d colspan="8">午休</td></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></table>
14:10-14:50</sub></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></tr></table>
6<sub>Td>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuppsilon>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsup�>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsup�>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}>\textsup�>\textsuperscript{6}>\textsuperscript{6}>\textsuperscript{6}<|txt\_contd\_src|>
8<sub>Td>\textsuperscript{6}>化学</sub><div>[d] 化学</sub><div>[d] 体育</sub><div>[d] 历史</sub><div>[d] 化学</sub><div>[d] 数 学</sub><div>[d] 物理</sub><div>[d] 16:40-17:20</sub><div>[d] 9<sub>Td>\textsuperscript{6}>心理单/校本双</sub><div>[d] 听力</sub><div>[d] 生物</sub><div>[d] 劳动</sub><div>[d] 听力</sub><div>[d] 数学</sub><div>[d] 物理</sub><div>[d] 17:20-17:50</sub><div>[d] colspan="6">晚 餐</sub><div>[d] rowspan="9">休 息</sub><div>[d] 晚餐</sub><div>[d] 17:50-18:10</sub><div>[d] 17:50-18:10</sub><div>[d] colspan="6">活动+打扫卫生</sub><div>[d] 活动</sub><div>[d] 18:10-18:50</sub><div>[d] colspan="6">晚 提 前</sub><div>[d]换 座 位</sub><div>[d] tr<sub>Td>\div[\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{T}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\frac{T}{\tau}\times\mathrm{t}<|txt\_contd\_src|>
8<sub>Td>\textsuperscript{6}>物理</sub><div>[d] 生 物 </td><div>[d] 物理 </td><div>[d] 数 学 </td><div>[d] 班会 </td></tr></tr></tr></tr></tr></tr></tr></tr></tr></table>
19:45-19:50/<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<du>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<ds>
<p

Figure 9: Robust Parsing Performance of HunyuanOCR in Complex Table Scenarios.

![](images/72b401460347d73b9a06961b5472f9d4fe8bf484c82b0189ba43180bf5a23b60.webp)

Visualization of HunyuanOCR output  
![](images/1856db8c8558514d593cf5fcf769b48cc73da1b3258548dd4d150bbf3df0a5d1.webp)

Prompt: 提取文档图片中正文的所有信息用markdown格式表示，其中页眉、页脚部分忽略，表格用html格式表达，文档中公式用latex格式表示，按照阅读顺序组织进行解析。  
![](images/50f21146bb620cc6f94f222a59e9f9e19f092edba712543da069e7d13cf5c85a.webp)  
Figure 10: Robust Parsing Performance of HunyuanOCR in Complex Table Scenarios.

![](images/d33ae409d1337021f67b33e9177e224a654db8fe7dc0b4b8f46623db04bb4358.webp)  
Figure 11: Robust Parsing Performance of HunyuanOCR in Wild-OmniDocBench.

Prompt: 提取图中的文字。
HunyuanOCR: 静观茶舍
JIN GUAN CHA SHE
茶

![](images/d3a0276101c1a6b1817ab209eafdce85f65205547ab16faf7d20bb0da37fc929.webp)

Prompt: 提取图中的文字。  
HunyuanOCR: 旗开得勝

Prompt: 提取图中的文字。
HunyuanOCR: 清江浦河庫道
東首天一堂製

Figure 12: Robust Parsing Performance of HunyuanOCR in Diverse Real-World Visual Scenarios.

Prompt: 提取图中的文字。
HunyuanOCR: # Le Guide de l'Ado Hypersensible
Les 4 secrets pour s'épanouir avec une sensibilité hors norme 11-17 ans
+52 exercices +150 Astuces

![](images/9a07ff0e7e390b07aba0b9bd1bce90dd25a2f2a09efea3637800a16ae7b471a3.webp)

415 Assistenti Amministrativi (posti elevati a 569)
AGENZIA DELLE DOGANE E DEI MONOPOLI

\- Diritto costituzionale e amministrativo
- Diritto tributario
- Diritto dell'UE
- Economia politica e Contabilità aziendale
- Fini istituzionali, compiti e ordinamento dell'ADM
- Normativa in materia di dogane, accise e giochi
- Informatica
- Lingua inglese
- Competenze trasversali

Prompt: 提取图中的文字。
HunyuanOCR:
Professioni & Concorsi
TEORIA e TEST
### Concorso per
## 415 Assistenti Amministrativi (posti elevati a 569)
## AGENZIA DELLE DOGANE E DEI MONOPOLI
Manuale e quesiti per la prova scritta unica
Aggiornato alla Legge di bilancio 2025
Diritto costituzionale e amministrativo
Diritto tributario
Diritto dell'UE
Economia politica e Contabilità aziendale
Fini istituzionali, compiti e ordinamento dell'ADM
Normativa in materia di dogane, accise e giochi
Informatica
Lingua inglese
Competenze trasversali
ESTENSIONI ONLINE
Contenuti extra
Software di simulazione
EdiSES edizioni

HunyuanOCR: EN ESTA CASA VIVIÓ DE 1933 A 1969 EL JURISTA JOSÉ CASTÁN TOBEÑAS Y EN ELLA ESCRIBIÓ VARIOSES DE SUS LIBROS DE DERECHO CIVIL
Ayuntamiento de Madrid
1993
Blog Conmemorativos en Madrid @ Juan Alcor
http://conmemorativosenmadrid.blogspot.com.es/

Figure 13: Robust Parsing Performance of HunyuanOCR in DocML.

![](images/b62c78c379af3f8e803b059498508f7e5eebf530a4e911348b54acc0c05e8105.webp)  
Figure 14: Robust Parsing Performance of HunyuanOCR in Flowchart Scenarios.

![](images/e955a414414b675e4272459f02d1f37a9dc655fd642cc75a513fb6f275176202.webp)

<table><tr><td></td><td>常住人口签约数(人)</td><td>常住人口签约率(%)</td></tr><tr><td>2017</td><td>589530863</td><td>43.2</td></tr><tr><td>2018</td><td>596401340</td><td>43.35</td></tr><tr><td>2019</td><td>592031696</td><td>42.81</td></tr><tr><td>2020</td><td>622435854</td><td>44.69</td></tr><tr><td>2021</td><td>663501119</td><td>47.34</td></tr><tr><td>2022</td><td>711716293</td><td>50.51</td></tr><tr><td>2023</td><td>796773939</td><td>56.52</td></tr><tr><td>2024</td><td>859952675</td><td>61.02</td></tr></table>

Prompt: 解析图中的图表，对于流程图使用Mermaid 格式表示，其他图表使用Markdown 格式表示。

![](images/7d1efcc12910e9b6e4ae0a4289de2df10011c223f2d7c609c3df414301c3414f.webp)

<table><tr><td></td><td>最小值</td><td>Q1</td><td>中位数</td><td>Q3</td><td>最大值</td></tr><tr><td>语文</td><td>61</td><td>67</td><td>75</td><td>88</td><td>100</td></tr><tr><td>英语</td><td>69</td><td>78</td><td>85</td><td>95</td><td>99</td></tr><tr><td>数学</td><td>63</td><td>66</td><td>71</td><td>77</td><td>100</td></tr><tr><td>历史</td><td>62</td><td>70</td><td>85</td><td>90</td><td>96</td></tr><tr><td>地理</td><td>66</td><td>76</td><td>80</td><td>91</td><td>100</td></tr></table>

Figure 15: Robust Parsing Performance of HunyuanOCR in Chart Scenarios.

![](images/d046990d8d26bffd5bee827c5642dbfee1f2367885ef2288972f88ce5a20fe80.webp)

Prompt: 将图中文字翻译为中文。
HunyuanOCR: 经济与商业印度尼西亚

Prompt: 先解析文档，再将文档内容翻译为中文，其中页眉、页脚忽略，公式用latex格式表示，表格用html格式表示。

CEA - 巴黎-萨克雷大学，“相互作用、动力学和激光”实验室，CE Saclay, F-91191 Gif-sur-Yvette, 法国

![](images/3bec693b1c1d682d0ed1b69e9daa095a467e7e09335a80068d03d46da5fe7a7d.webp)  
Figure 16: Translation Performance of HunyuanOCR.

<table><tr><td>检验结果</td><td>基本信息</td></tr><tr><td colspan="2">检验日期:2022.3.20最终结果以医院纸质报告为准</td></tr><tr><td>乙酰氨基葡萄糖苷酶</td><td>结果:阳性(+)正常范围:阴性</td></tr><tr><td>β葡萄糖醛酸酶</td><td>结果:阴性正常范围:阴性</td></tr><tr><td>唾液酸苷酶</td><td>结果:阴性正常范围:阴性</td></tr><tr><td>白细胞酯酶</td><td>结果:阳性(+)正常范围:阴性</td></tr><tr><td>过氧化氢</td><td>结果:阳性(+)正常范围:阴性</td></tr><tr><td>PH值</td><td>结果:4.60正常范围:3.8--4.5</td></tr><tr><td>乳酸杆菌</td><td>结果:少正常范围:大量</td></tr><tr><td>白细胞(清洁度)</td><td>结果:15~20/HP(III度)正常范围:≤15/HP</td></tr><tr><td>BV</td><td>结果:阴性正常范围:阴性</td></tr><tr><td>AV</td><td>结果:阴性正常范围:阴性</td></tr><tr><td>念珠菌(酶法)</td><td>结果:+正常范围:阴性</td></tr><tr><td>滴虫(酶法)</td><td>结果:阴性正常范围:阴性</td></tr></table>

![](images/2a491120b21c759d055d49373639b840d9a22bfab66a7022ae3aec7b4162001c.webp)

![](images/d1e0ad0df0d8272894f3bb9be2c2adde7acec7da4065b92f66f9d1b69b058f97.webp)  
Figure 17: Information Extraction (IE) Performance of HunyuanOCR on Receipts.

![](images/367648cefd6c9087be846990d1f87c5b6aaa806baa8971274c6d80291be41cc6.webp)  
Prompt: 提取图中的字幕。
HunyuanOCR: 对不起我是诺曼.斯佩尔曼
Sorry, I'm Norm. Spellman.

![](images/a715ae0c3259837267e15d0b3adbcff9a083d8e4f59d6da96b8f17eb87649f30.webp)  
Prompt: 提取图中的字幕。
HunyuanOCR: 知道一点近况也不奇怪

![](images/ae404b563d71f4f20d0ab6da41b6ad4e16517b90dc34f6c391aafbb1d89424cd.webp)  
Prompt: 提取图中的字幕。
HunyuanOCR: 它不是一个名词
它是一个动词  
Figure 18: Video Subtitle Extraction Performance of HunyuanOCR.

Prompt: What is the highest life expectancy at birth of male?

![](images/23153985880de6d092744c4792acd2e9bf0868bc6b38291728fe624f4fde2de1.webp)  
Prompt: What is the factory name?
HunyuanOCR: Fort Morgan

![](images/a6808c11191fd1a4da79b77c3d11741db9bd97cc68595b4a5d90dc0c45c14d15.webp)

![](images/da65b9bce2fd18f2fa6224564bc6f4d6cdde4b2e73ea04a6daa259a56b072f5f.webp)  
Prompt: What platform did Samsung have the largest market share in 2018?
HunyuanOCR: Tizen.  
Figure 19: Document & Chart Visual Question Answering (VQA) performance of HunyuanOCR.
