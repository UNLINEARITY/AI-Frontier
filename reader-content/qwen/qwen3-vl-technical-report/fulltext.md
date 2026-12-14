---
id: qwen:qwen3-vl-technical-report
title: Qwen3-VL Technical Report
source_url: https://arxiv.org/abs/2511.21631v2
source_sha256: ee075d08e67de1148d6437c6c1d481f7894183b8793905a2deb5f62664f49380
arxiv_id: 2511.21631
arxiv_version: v2
arxiv_eprint_sha256: 4ce6bd67718d45ad150009892d0337f61f62e4fc3b0d442c76d2f4fd01f07b0d
arxiv_main_tex: colm2024_conference.tex
---
# Qwen3-VL Technical Report

**Qwen Team**

**Abstract**

We introduce Qwen3-VL, the most capable vision–language model in the Qwen series to date, achieving superior performance across a broad range of multimodal benchmarks. It natively supports interleaved contexts of up to 256K tokens, seamlessly integrating text, images, and video. The model family includes both dense (2B/4B/8B/32B) and mixture-of-experts (30B-A3B/235B-A22B) variants to accommodate diverse latency–quality trade-offs. Qwen3-VL delivers three core pillars: (i) markedly stronger pure-text understanding, surpassing comparable text-only backbones in several cases; (ii) robust long-context comprehension with a native 256K-token window for both text and interleaved multimodal inputs, enabling faithful retention, retrieval, and cross-referencing across long documents and videos; and (iii) advanced multimodal reasoning across single-image, multi-image, and video tasks, demonstrating leading performance on comprehensive evaluations such as MMMU and visual-math benchmarks (e.g., MathVista and MathVision). Architecturally, we introduce three key upgrades: (i) an enhanced interleaved-MRoPE for stronger spatial–temporal modeling across images and video; (ii) DeepStack integration, which effectively leverages multi-level ViT features to tighten vision–language alignment; and (iii) text-based time alignment for video, evolving from T-RoPE to explicit textual timestamp alignment for more precise temporal grounding. To balance text-only and multimodal learning objectives, we apply square-root reweighting, which boosts multimodal performance without compromising text capabilities. We extend pretraining to a context length of 256K tokens and bifurcate post-training into non-thinking and thinking variants to address distinct application requirements. Furthermore, we allocate additional compute resources to the post-training phase to further enhance model performance. Under comparable token budgets and latency constraints, Qwen3-VL achieves superior performance in both dense and Mixture-of-Experts (MoE) architectures. We envision Qwen3-VL serving as a foundational engine for image-grounded reasoning, agentic decision-making, and multimodal code intelligence in real-world workflows.

![](images/56cae8516e3ebc17f392fbcb207e2c44902c2b7c314bab981d4fe310583ba386.webp)

# 1 Introduction

Vision–language models (VLMs) have achieved substantive progress in recent years, evolving from foundational visual perception to advanced multimodal reasoning across images and video. The rapid advancement of VLMs has given rise to a rapidly expanding landscape of downstream applications—such as long-context understanding, STEM reasoning, GUI comprehension and interaction, and agentic workflows. Crucially, these advances must not erode the underlying large language model’s (LLM’s) linguistic proficiency; multimodal models are expected to match or surpass their text-only counterparts on language benchmarks.

In this report, we present Qwen3-VL and its advances in both general-purpose and advanced applications. Built on the Qwen3 series \[73\], we instantiate four dense models (2B/4B/8B/32B) and two mixture-of-experts (MoE) models (30B-A3B / 235B-A22B), each trained with a context window of up to 256K tokens to enable long-context understanding. By optimizing the training corpus and training strategy, we preserve the underlying LLM’s language proficiency during vision–language (VL) training, thereby substantially improving overall capability. We release both non-thinking and thinking variants; the latter demonstrates significantly stronger multimodal reasoning capabilities, achieving superior performance on complex reasoning tasks.

We first introduce the architectural improvements, which span three components: 1) Enhanced positional encoding. In Qwen2.5-VL, we used MRoPE as a unified positional encoding scheme for text and vision. We observed that chunking the embedding dimensions into temporal (t), horizontal (h), and vertical (w) groups induces an imbalanced frequency spectrum and hampers long-video understanding. We therefore adopt an interleaved MRoPE that distributes t, h, and w uniformly across low- and high-frequency bands, yielding more faithful positional representations. 2) DeepStack for cross-layer fusion. To strengthen vision–language alignment, we incorporate the pioneering DeepStack \[62\] mechanism. Visual tokens from different layers of the vision encoder are routed to corresponding LLM layers via lightweight residual connections, enhancing multi-level fusion without introducing extra context length. 3) Explicit video timestamps. We replace the absolute-time alignment via positional encoding used in Qwen2.5-VL with explicit timestamp tokens to mark frame groups, providing a simpler and more direct temporal representation. In addition, on the optimization side, we move from a per-sample loss to a square-root-normalized per-token loss, which better balances the contributions of text and multimodal data during training.

To build a more capable and robust vision–language foundation model, we overhauled our training data in terms of quality, diversity, and structure. Key upgrades include enhanced caption supervision, expanded omni-recognition and OCR coverage, normalized grounding with 3D/spatial reasoning, and new corpora for code, long documents, and temporally grounded video. We further infused chain-of-thought reasoning and high-quality, diverse GUI-agent interaction data to bridge perception, reasoning, and action. Together, these innovations enable stronger multimodal understanding, precise grounding, and tool-augmented intelligence.

Our training pipeline consists of two stages: pretraining and post-training. Pretraining proceeds in four phases: a warm-up alignment phase that updates only the merger (vision–language projection) layers while keeping the rest of the model frozen, followed by full-parameter training with progressively larger context windows at 8K, 32K, and 256K sequence lengths. Post-training comprises three phases: (i) supervised fine-tuning on long chain-of-thought data, (ii) knowledge distillation from stronger teacher models, and (iii) reinforcement learning.

The above innovations equip Qwen3-VL with strong capabilities not only as a robust vision–language foundation model but also as a flexible platform for real-world multimodal intelligence—seamlessly integrating perception, reasoning, and action across diverse application domains. In the following sections, we present the model architecture, training framework, and extensive evaluations that demonstrate its consistent and competitive performance on text, vision, and multimodal reasoning benchmarks.

![](images/29e1ea18bfbd463a4cdfcae475855afcf14634d774679aa3668a6959b36e2af4.webp)

Figure 1: The Qwen3-VL framework integrates a vision encoder and a language model decoder to process multimodal inputs, including text, images, and video. The vision encoder is specifically designed to handle dynamic, native-resolution visual inputs, mapping them to visual tokens of variable length. To enhance perceptual capability and preserve rich visual information, we incorporate the pioneering DeepStack mechanism, which injects visual tokens from multiple layers of the vision encoder into corresponding layers of the LLM. Furthermore, we adopt Interleaved MRoPE to encode positional information for multimodal inputs with a balanced frequency spectrum, and introduce text-based timestamp tokens to more effectively capture the temporal structure of video sequences.

# 2 Model Architecture

Following Qwen2.5-VL \[72\], Qwen3-VL adopts a three-module architecture comprising a vision encoder, an MLP-based vision–language merger, and a large language model (LLM). Figure 1 depicts the detailed model structure.

**Large Language Model**: Qwen3-VL is instantiated in three dense variants (Qwen3-VL-2B/4B/8B/32B) and two MoE variants (Qwen3-VL-30B-A3B, Qwen3-VL-235B-A22B), all built upon Qwen3 backbones. The flagship model, Qwen3-VL-235B-A22B, has 235B total parameters with 22B activated per token. It outperforms most VLMs across a broad set of multimodal tasks and surpasses its text-only counterpart on the majority of language benchmarks.

**Vision Encoder**: We utilize the SigLIP-2 architecture \[89\] as our vision encoder and continue training it with dynamic input resolutions, initialized from official pretrained checkpoints. To accommodate dynamic resolutions effectively, we employ 2D-RoPE and interpolate absolute position embeddings based on input size, following the methodology of CoMP \[25\]. Specifically, we default to the SigLIP2-SO-400M variant and use SigLIP2-Large (300M) for small-scale LLMs (2B and 4B).

**MLP-based Vision-Language Merger**: As in Qwen2.5-VL, we use a two-layer MLP to compress $2\times2$ visual features from the vision encoder into a single visual token, aligned with the LLM’s hidden dimension. Additionally, we deploy specialized mergers to support the DeepStack mechanism \[62\], the details of which are fully described in Sec. 2.2.

## 2.1 Interleaved MRoPE

Qwen2-VL \[18\] introduced MRoPE to model positional information for multimodal inputs. In its original formulation, the embedding dimensions are partitioned into temporal (t), horizontal (h), and vertical (w) subspaces, each assigned distinct rotary frequencies. This results in an imbalanced frequency spectrum, which subsequent studies have shown to degrade performance on long-video understanding benchmarks. To address this, we redesign the frequency allocation by interleaving the t, h, and w components across the embedding dimensions \[45\]. This ensures that each spatial–temporal axis is uniformly represented across both low- and high-frequency bands. The resulting balanced spectrum mitigates the original spectral bias and significantly improves long-range positional modeling for video.

## 2.2 DeepStack

We draw inspiration from DeepStack \[62\] and inject visual tokens into multiple layers of the LLM. Unlike the original DeepStack approach, which stacks tokens from multi-scale visual inputs, we extend DeepStack to extract visual tokens from intermediate layers of the Vision Transformer (ViT). This design preserves rich visual information, ranging from low- to high-level representations.

Specifically, as illustrated in Fig. 1, we select features from three distinct levels of the vision encoder. Subsequently, dedicated vision–language merger modules project these multi-level features into visual tokens, which are then added directly to the corresponding hidden states of the first three LLM layers.

## 2.3 Video Timestamp

In Qwen2.5-VL, a time-synchronized variant of MRoPE is employed to endow the model with temporal awareness. However, we identify two key limitations of this approach: (1) By tying temporal position IDs directly to absolute time, the method produces excessively large and sparse temporal position ids for long videos, degrading the model’s ability to understand long temporal contexts. (2) Effective learning under this scheme requires extensive and uniformly distributed sampling across various frame rates (fps), significantly increasing the cost of training data construction.

To address these issues, we adopt a textual token–based time encoding strategy \[23\], wherein each video temporal patch is prefixed with a timestamp expressed as a formatted text string—e.g., `<3.0 seconds>`. Furthermore, during training, we generate timestamps in both seconds and HMS (hours:minutes:seconds) formats to ensure the model learns to interpret diverse timecode representations. Although this approach incurs a modest increase in context length, it enables the model to perceive temporal information more effectively and precisely, thereby facilitating time-aware video tasks such as video grounding and dense captioning.

# 3 Pre-Training

## 3.1 Training Recipe

We first enhance the vision encoder by conducting continuous training with dynamic resolutions based on the pre-trained SigLIP-2 model. The overall Qwen3-VL model adopts a three-module architecture, comprising this vision encoder, an MLP-based vision–language merger, and a Qwen3 large language model (LLM) backbone. Building on this architecture, our pre-training methodology is systematically structured into four distinct stages, designed to progressively build capabilities from basic alignment to long-context understanding. An overview of these stages is presented in Table 1.

| **Stage** | **Objective** | **Training** | **Token Budget** | **Sequence Length** |  |
|:--:|:---|:---|:--:|:--:|:--:|
| S0 | Vision-Language Alignment | Merger | 67B | 8,192 |  |
| S1 | Multimodal Pre-Training | All | ~1T | 8,192 |  |
| S2 | Long-Context Pre-Training | All | ~1T | 32,768 |  |
| S3 | Ultra-Long-Context Adaptation | All | 100B | 262,144 |  |

Table 1: Training setup and hyperparameters across different stages for Qwen3-VL.

**Stage 0: Vision-Language Alignment.** The initial stage (S0) focuses on efficiently bridging the modality gap between the vision encoder and the LLM. Crucially, only the parameters of the MLP merger are trained during this phase, while both the vision encoder and the LLM backbone remain frozen. We utilize a curated dataset of approximately 67B tokens, consisting of high-quality image-caption pairs, visual knowledge collections, and optical character recognition (OCR) data. All training is conducted with a sequence length of 8,192. This alignment-first approach establishes a solid foundation for cross-modal understanding before proceeding to full-parameter training.

**Stage 1: Multimodal Pre-Training.** Following the initial alignment, Stage 1 (S1) transitions to full-parameter Multimodal Pre-Training. In this phase, we unfreeze all model components—the vision encoder, the merger, and the LLM—for joint end-to-end training. The model is trained on a massive and diverse dataset of approximately 1 trillion (1T) tokens. To maintain the LLM’s strong language abilities, the data mixture is composed of vision-language (VL) data and text-only data. The VL portion is rich and varied, adding interleaved image-text documents, visual grounding tasks, visual question answering (VQA), data from STEM domains, and a small amount of video data to introduce temporal understanding. The sequence length remains at 8,192.

**Stage 2: Long-Context Pre-Training.** Stage 2 (S2) aims to significantly extend the model’s contextual processing abilities. A key change in this stage is the quadrupling of the sequence length to 32,768, while all model parameters continue to be trainable. Training is conducted on a dataset of approximately 1T tokens, with an adjusted data mixture to support long-context tasks. The proportion of text-only data is increased to bolster long-form text comprehension, while the remaining VL data incorporates a significantly larger volume of video and agent-oriented instruction-following data. This stage is critical for enabling the model to process and reason over longer videos and complex, multi-step tasks.

**Stage 3: Ultra-Long-Context Adaptation.** The final stage (S3) is a specialized phase designed to push the model’s context window to its operational limits. Here, we dramatically increase the sequence length to 262,144. The model is trained on a more focused 100B token dataset specifically curated for this purpose. The data is also composed of text-only data and VL data, with a strong emphasis on long-video and long-document understanding tasks. This final adaptation solidifies Qwen3-VL’s proficiency in processing and analyzing extremely long sequential inputs, a key capability for applications like comprehensive document analysis and lengthy video summarization.

## 3.2 Pre-Training Data

### 3.2.1 Image Caption and Interleaved Text-Image Data

To build a robust foundation model for general-purpose vision–language understanding, we significantly expand and refine two core data modalities: image–caption pairs and interleaved text–image sequences. Our strategy emphasizes high-quality, diverse, and semantically rich multimodal grounding, supported by purpose-built models and rigorous filtering pipelines.

**Image Caption Data**: We curate a large-scale corpus of contemporary, predominantly Chinese–English multilingual image–text pairs from web sources and apply a multi-stage refinement pipeline centered on a specialized Qwen2.5-VL-32B model fine-tuned for recaptioning. This model leverages the original raw text associated with each image to generate more comprehensive, fluent, and fine-grained captions—enriching descriptions of visual elements (e.g., object attributes, spatial layouts, and contextual semantics) while simultaneously improving the linguistic quality and informativeness of the textual component.

Deduplication is performed exclusively on the recaptioned text using semantic similarity metrics, ensuring removal of redundant samples without sacrificing visual diversity. To further enhance coverage of underrepresented concepts, we apply clustering \[47, 32, 30\] over visual embeddings to identify sparse regions in the data distribution and perform targeted augmentation. The result is a high-fidelity caption dataset that balances scale, diversity, and descriptive granularity.

**Interleaved Text-Image Data**: We collect diverse real-world multimodal documents sourced from recent Chinese and English websites \[50, 112, 54\]. All documents undergo domain classification \[95\] using a lightweight Qwen-based scorer fine-tuned for fine-grained domain identification. Based on validation experiments across domains, we systematically exclude harmful or low-value categories—such as advertisements, promotional content, and clickbait—using the same efficient scorer to filter out undesirable samples.

For book-scale interleaved data, we employ a fine-tuned Qwen2.5-VL-7B model to perform high-accuracy multimodal parsing, precisely extracting and aligning text with embedded figures, diagrams, and photographs. To enable ultra-long context modeling, we construct a specialized subset by merging consecutive pages into sequences of up to 256K tokens, preserving natural page order and multimodal coherence. During preprocessing, we enforce strict quality controls: (i) pure-text or low-alignment segments are removed; (ii) for ultra-long book sequences, we require a minimum page count and a minimum image-to-text ratio to ensure meaningful visual–textual interaction throughout the context. This yields a clean, diverse, and layout-aware interleaved corpus optimized for both grounded understanding and long-range multimodal reasoning.

### 3.2.2 Knowledge

World knowledge is essential for multimodal large language models (MLLMs) to achieve robust visual understanding, grounded reasoning, and entity-aware generation across diverse downstream tasks. To equip Qwen3-VL with a comprehensive grasp of both real-world and fictional concepts, we construct a large-scale pretraining dataset centered on well-defined entities spanning more than a dozen semantic categories—including animals, plants, landmarks, food, and everyday objects such as vehicles, electronics, and clothing.

Real-world entities follow a long-tailed distribution: prominent concepts appear frequently with high-quality annotations, while the majority are rare. To address this imbalance, we adopt an importance-based sampling strategy. High-prominence entities are sampled more heavily to ensure a sufficient learning signal, while low-prominence entities are included in smaller proportions to maintain broad coverage without overwhelming the training process. This approach effectively balances data quality, utility, and diversity.

All retained samples undergo a multi-stage refinement pipeline. In addition to standard filtering for noise and misalignment, we replace original or sparse captions—such as generic alt-text—with richer, LLM-generated descriptions. These enhanced captions not only identify the main entity but also describe its visual attributes, surrounding context, spatial layout, and interactions with other objects or people, thereby providing a more complete and grounded textual representation.

Together, these efforts yield a knowledge-rich, context-aware, and discrimination-focused training signal that significantly enhances Qwen3-VL’s ability to recognize, reason about, and accurately describe visual concepts in real-world scenarios.

### 3.2.3 OCR, Document Parsing and Long Document Understanding

**OCR:** To enhance OCR performance on real-world images, we curate a dataset of 30 million in-house collected samples using a coarse-to-fine pipeline. This pipeline refines OCR annotations by integrating pseudo-labels from OCR-specialized models with refinements from Qwen2.5-VL—without any human annotation. Expanding beyond the 10 languages supported by Qwen2.5-VL (excluding Chinese and English), we incorporate an additional 29 languages, synthesizing approximately 30 million high-quality multilingual OCR samples and curating over 1 million internal real-world multilingual images.

**Document Parsing:** For document parsing, we collect 3 million PDFs from Common Crawl, evenly distributed across 10 document types (300K samples each), along with 4 million internal documents. An in-house layout model first predicts the reading order and bounding boxes for textual and non-textual regions; Qwen2.5-VL-72B then performs region-specific recognition. The outputs are reassembled into position-aware, layout-aligned parsing data.

To ensure robust parsing across heterogeneous formats, we design a unified annotation framework supporting two representations:

- QwenVL-HTML, which includes fine-grained, element-level bounding boxes;

- QwenVL-Markdown, where only images and tables are localized, with tables encoded in LaTeX.

We construct a large-scale synthetic HTML corpus with precise annotations and systematically convert it to Markdown format. To further improve model generalization, we generate pseudo-labels on extensive collections of real documents and filter them for quality. The final training set combines synthetic and high-quality pseudo-labeled data to enhance both scalability and robustness.

**Long Document Understanding:** To enhance the model’s ability to understand multi-page PDFs—often spanning dozens of pages—we leverage a large-scale corpus of long-document data. First, we synthesize long-document parsing sequences by merging single-page document samples. In each sequence, multiple page images are placed at the beginning, followed by their corresponding text derived from OCR or HTML parsing. Second, we construct long-document visual question answering (VQA) data. Specifically, we sample high-quality multi-page PDFs and generate a diverse set of VQA examples that require the model to reason across multiple pages and heterogeneous document elements—such as charts, tables, figures, and body text. We carefully balance the distribution of question types and ensure that supporting evidence draws from a wide range of modalities and layout components, thereby promoting robust, grounded, and multi-hop reasoning over extended contexts.

### 3.2.4 Grounding and Counting

Visual grounding is a fundamental capability for multimodal models, enabling them to accurately identify, interpret, and localize a wide spectrum of visual targets from specific objects to arbitrary image regions. In Qwen3-VL, we systematically enhance grounding proficiency and support two grounding modalities: bounding boxes and points. These representations allow for precise and flexible interpretation of image content across diverse scenarios and downstream tasks. In addition, we extend the grounding capacity of the model to support counting, enabling quantitative reasoning about visual entities. In the following, we briefly describe the data construction pipelines for grounding and counting.

**Box-based Grounding**: We begin by aggregating widely used open-source datasets, including COCO \[57\], Objects365 \[83\], OpenImages \[48\], and RefCOCO/+/g  \[77, 78\]. To further enrich data diversity, we developed an automated synthesis pipeline that generates high-quality object annotations across a broad range of scenarios. This pipeline operates in three stages: (i) object candidates are extracted from unlabeled images using Qwen2.5-VL; (ii) these candidates are localized and annotated using both open-vocabulary detectors (specifically, Grounding DINO \[40\]) and Qwen2.5-VL; and (iii) the resulting annotations undergo quality assessment, with low-confidence or inaccurate ones systematically filtered out. Through this approach, we constructed a large-scale, highly diverse box-based grounding dataset spanning a wide variety of visual contexts and object categories.

**Point-based Grounding**: To ensure robust point-based grounding, we curated a comprehensive dataset combining publicly available and synthetically generated pointing annotations. It integrates three sources: (i) public pointing and counting annotations from PixMo \[29\]; (ii) object grounding data derived from public object detection and instance segmentation benchmarks; and (iii) high-precision pointing annotations generated by a dedicated synthesis pipeline designed to target fine-grained image details.

**Counting**: Building upon the grounding data, we curated a high-quality subset to form the basis of our counting dataset, which includes three distinct task formulations: direct counting, box-based counting, and point-based counting. Collectively, these three task types constitute a comprehensive counting dataset.

Different from Qwen2.5-VL, we adopt a normalized coordinate system scaled to the range $[0,1000]$ in this version. This design improves robustness to variations in image resolution and aspect ratio across diverse inputs, while also simplifying post-processing and enhancing the usability of predicted coordinates in downstream applications.

### 3.2.5 Spatial Understanding and 3D Recognition

To facilitate sophisticated interaction with the physical world, Qwen3-VL is designed with a deep understanding of spatial context. This enables the model to interpret spatial relationships, infer object affordances, and perform action planning and embodied reasoning. It can also estimate the 3D spatial positions of objects from a single monocular image. To support these capabilities, we created two comprehensive datasets focused on Spatial Understanding and 3D Grounding.

**Spatial Understanding**. Beyond localizing objects, Qwen3-VL is trained to reason about spatial relationships, object affordances, and feasible actions in 2D scenes—capabilities essential for embodied AI and interactive applications. To this end, we construct a specialized dataset that goes beyond standard grounding by incorporating: (i) relational annotations (e.g., “the cup to the left of the laptop”), (ii) affordance labels (e.g., “graspable”, “pressable”, “sittable”), and (iii) action-conditioned queries that require planning (e.g., “What should I move first to reach the book behind the monitor?”). These samples are derived from both curated real-world scenes and synthetically generated layouts, with natural language queries automatically generated via templated and LLM-based methods to ensure diversity and complexity. Critically, all spatial references are expressed relative to other objects or scene frames, rather than absolute coordinates, encouraging robust relational reasoning. This training enables Qwen3-VL to not only answer “where” questions but also “how” and “what can be done” — forming a foundation for agentic interaction with visual environments.

**3D Grounding**. To further enhance the model’s ability to understand the physical world from images, we constructed a specialized pretraining dataset for 3D visual grounding. We sourced data from public collections of diverse indoor and outdoor scenes and reformulated it into a visual question-answering format. Each sample consists of: 1) a single-view camera image, 2) a natural language referring expression, and 3) the corresponding 9-DoF 3D bounding box annotations in a structured JSON format, specifying the object’s spatial position and semantic label. As the 3D bounding boxes are derived from multiple sensors and data sources, they exhibit varying camera intrinsic parameters and inherent noise. To this end, we filter out heavily occluded and inaccurate labels and follow Omni3D \[22\] to unify all data into a virtual camera coordinate system. We also synthesized a large corpus of descriptive captions to create rich textual queries for 3D grounding. These descriptions go beyond naming the object’s category to include detailed attributes, layout arrangements, spatial location, visual affordances, and interactions with surrounding objects—yielding more fine-grained and grounded referring expressions.

### 3.2.6 Code

We enhance the Qwen3-VL series with dedicated coding capabilities by incorporating two categories of code-related data into the training corpus, enabling the model to read, write, and reason about programs in both text-only and visually grounded contexts.

#### Text-Only Coding.

We reuse the extensive code corpus from the Qwen3 and Qwen3-Coder series. This large-scale dataset spans a wide range of programming languages and domains—including software development, algorithmic problem solving, mathematical reasoning, and agent-oriented tasks—and establishes the model’s foundational understanding of code syntax, algorithmic logic, and general-purpose program generation.

#### Multimodal Coding.

To address tasks requiring both visual understanding and code generation, we curate data for a diverse suite of multimodal coding tasks. This dataset, sourced from both open-source datasets and internal synthesis pipelines, teaches the model to jointly understand visual inputs and generate functional code. The data covers several key tasks, including: converting UI screenshots into responsive HTML/CSS; generating editable SVG codes from images \[56\]; solving visual programming challenges \[52\]; answering multimodal coding questions (e.g., StackOverflow posts with images); and transcribing visual representations (such as flowcharts, diagrams, and LaTeX equations) into their respective code or markup. This novel data mixture enables Qwen3-VL to act as a bridge between visual perception and executable logic.

### 3.2.7 Video

The video comprehension capabilities of Qwen3-VL have been substantially advanced, enabling robust modeling of temporal dynamics across frames, fine-grained perception of spatial relationships, and coherent summarization of ultra-long video sequences. This enhancement is underpinned by a data processing pipeline featuring two principal innovations:

**Temporal-Aware Video Understanding**. (i) Dense Caption Synthesis: For long video sequences, we employ a short-to-long caption synthesis strategy to generate holistic, timestamp-interleaved, and temporally coherent story-level descriptions. Leveraging in-house captioning models, we further produce fine-grained annotations that jointly capture event-level temporal summaries and segment-specific visual details. (ii) Spatio-Temporal Video Grounding: We curate and synthesize large-scale video data annotated at the levels of objects, actions, and persons to strengthen the model’s spatio-temporal grounding capabilities, thereby improving its capacity for fine-grained video understanding.

**Video Data Balancing and Sampling**. (i) Source Balancing: To ensure data balance and diversity, we assemble a large-scale dataset encompassing various video sources, including instructional content, cinematic films, egocentric recordings, etc. Dataset balance is achieved through systematic curation guided by metadata such as video titles, duration, and categorical labels. (ii) Length-Adaptive Sampling: During pre-training stages, we dynamically adjust sampling parameters, such as frames per second (fps) and the maximum number of frames, according to different sequence length constraints. This adaptive strategy mitigates information loss associated with suboptimal sampling practices (e.g., overly sparse frame selection or excessively low spatial resolution), thus preserving visual details and optimizing training efficacy.

### 3.2.8 Science, Technology, Engineering, and Mathematics (STEM)

Multimodal reasoning lies at the heart of Qwen3-VL, with STEM reasoning constituting its most essential part. Our philosophy follows a divide-and-conquer strategy: we first develop fine-grained visual perception and robust linguistic reasoning capabilities independently, and then integrate them in a synergistic manner to achieve effective multimodal reasoning.

**Visual Perception Data**. We develop a dedicated synthetic data generation pipeline that constructs geometric diagrams through programmatic (code-based) rendering. Using this pipeline, we generate: (i) 1 million point-grounding samples, such as intersection points, corners, and centers of gravity; and (ii) 2 million perception-oriented visual question answering pairs targeting fine-grained visual understanding of diagrams. To obtain high-fidelity textual descriptions, we further implement a two-stage captioning framework: an initial generation phase followed by rigorous model-based verification. Both stages employ ensembles of specialized models to ensure accuracy and descriptive granularity. This process yields a comprehensive dataset of 6 million richly annotated diagram captions spanning diverse STEM disciplines.

**Multi-modal Reasoning Data**. The majority of our multi-modal reasoning data consists of over 60 million K–12 and undergraduate-level exercises, meticulously curated through a rigorous cleaning and reformulation pipeline. During quality filtering, we discard low-quality items, including those with corrupted images, irrelevant content, or incomplete or incorrect answers. During the reformulation stage, we translate exercises between Chinese and English and standardize the format of answers—such as step-by-step solution lists, mathematical expressions, and symbolic notations—to ensure consistency and uniform presentation. Regarding long CoT problem-solving data, we synthesize over 12 million multimodal reasoning samples paired with images. To ensure the continuity and richness of the reasoning process, we utilize the original rollouts generated by a strong reasoning model. To guarantee data reliability and applicability, each sample’s reasoning trajectory undergoes rigorous validation—combining rule-based checks and model-based verification—and any instances containing ambiguous answers or code-switching are explicitly filtered out. Furthermore, to enhance reasoning quality, we retain only challenging problems via rejection sampling.

**Linguistic Reasoning Data**. In addition to multimodal reasoning data, we also incorporate reasoning data from Qwen3, as multimodal reasoning capabilities are largely derived from linguistic reasoning competence.

### 3.2.9 Agent

**GUI:** To endow Qwen3-VL with agentic capability for autonomous interaction with graphical user interfaces (GUIs), we curate and synthesize large-scale, cross-platform data spanning desktop, mobile, and web environments \[104, 94, 59\]. For GUI interface perception, we leverage metadata, parsing tools, and human annotations to construct tasks such as element description, dense captioning, and dense grounding, enabling robust understanding of diverse user interfaces. For agentic capability, we assemble multi-step task trajectories via a self-evolving trajectory-production framework, complemented by targeted human audits; we also carefully design and augment Chain-of-Thought rationales to strengthen planning, decision-making, and reflective self-correction during real-world execution.

**Function Calling:** For general function calling capabilities with multimodal contexts, we build a multimodal function calling trajectory synthesis pipeline. We first instruct capable models with images to generate user queries and their corresponding function definitions. We then sample model function calls with rationales and synthesize the function responses. This process is repeated until the user’s query is judged to be solved. Between each step, trajectories can be filtered out due to formatting errors. Such a pipeline enables us to construct large-scale multimodal function-calling trajectories from vast images, without the need to implement executable functions.

**Search:** Among the general function calling capabilities, we regard the ability to perform searches as key to facilitating knowledge integration for long-tail entities in real-world scenarios. In this case, we collect multimodal factual lookup trajectories with online image search and text search tools, encouraging the model to perform searches for unfamiliar entities. By doing so, the model learns to gather information from the web to generate more accurate responses.

# 4 Post-Training

## 4.1 Training Recipe

Our post-training pipeline is a three-stage process designed to refine the model’s instruction-following capabilities, bolster its reasoning abilities, and align it with human preferences. The specific data and methods for each stage are detailed in the subsequent sections.

**Supervised Fine-Tuning (SFT).** The first stage imparts instruction-following abilities and activates latent reasoning skills. This is conducted in two phases: an initial phase at a 32k context length, followed by an extension to a 256k context window that focuses on long-document and long-video data. To cater to different needs, we bifurcate the training data into standard formats for non-thinking models and Chain-of-Thought (CoT) formats for thinking models, the latter of which explicitly models the reasoning process.

**Strong-to-Weak Distillation.** The second stage employs knowledge distillation, where a powerful teacher model transfers its capabilities to our student models. Crucially, we perform this distillation using *text-only* data to fine-tune the LLM backbone. This method proves highly effective, yielding significant improvements in reasoning abilities across both text-centric and multimodal tasks.

**Reinforcement Learning (RL).** The final stage utilizes RL to further enhance model performance and alignment. This phase is divided into Reasoning RL and General RL. We apply large-scale reinforcement learning across a comprehensive set of text and multimodal domains, including but not limited to math, OCR, grounding, and instruction-following, to improve finer-grained capabilities.

## 4.2 Cold Start Data

### 4.2.1 SFT Data

Our principal objective is to endow the model with the capacity to address a wide spectrum of real-world scenarios. Building upon the foundational capabilities of Qwen2.5-VL, which is proficient in approximately eight core domains and 30 fine-grained subcategories, we have strategically expanded its functional scope. This expansion was achieved by integrating insights from community feedback, academic literature, and practical applications, facilitating the introduction of novel capabilities. These include, but are not limited to, spatial reasoning for embodied intelligence, image-grounded reasoning for fine-grained visual understanding, spatio-temporal grounding in videos for robust object tracking, and the comprehension of long-context technical documents spanning hundreds of pages. Guided by these target tasks and grounded in authentic use cases, we systematically curated the SFT dataset through the meticulous selection and synthesis of samples from open-source datasets and web resources. This targeted data engineering effort has been instrumental in establishing Qwen3-VL as a more comprehensive and robust multimodal foundation model.

This dataset comprises approximately 1,200,000 samples, strategically composed to foster robust multimodal capabilities. This collection is partitioned into unimodal and multimodal data, with one-third consisting of text-only entries and the remaining two-thirds comprising image-text and video-text pairs. The integration of multimodal content is specifically designed to enable the model to interpret complex, real-world scenarios. To ensure global relevance, the dataset extends beyond its primary Chinese and English corpora to include a diverse set of multilingual samples, thereby broadening its linguistic coverage. Furthermore, it simulates realistic conversational dynamics by incorporating both single-turn and multi-turn dialogues contextualized within various visual settings, from single-image to multi-image sequences. Crucially, the dataset also features interleaved image-text examples engineered to support advanced agentic behaviors, such as tool-augmented image search and visually-grounded reasoning. This heterogeneous data composition ensures comprehensive coverage and enhances the dataset’s representativeness for training generalizable and sophisticated multimodal agents.

Given Qwen3-VL’s native support for a 256K token context length, we employ a staged training strategy to optimize for computational efficiency. This strategy comprises two phases: an initial one-epoch training phase with a sequence length of 32K tokens, followed by a second epoch at the full 256K token length. During this latter stage, the model is trained on a curriculum that interleaves long-context inputs with data sampled at the 32K token length. The long-context inputs include materials such as hundreds of pages of technical documents, entire textbooks, and videos up to two hours in duration.

The quality of training data is a critical determinant of the performance of vision-language models. Datasets derived from open-source and synthetic origins are often plagued by substantial variability and noise, including redundant, irrelevant, or low-quality samples. To mitigate these deficiencies, the implementation of a rigorous data filtering protocol is indispensable. Accordingly, our data curation process incorporates a two-phase filtering pipeline: Query Filtering and Response Filtering.

**Query Filtering.** In this initial phase, we leverage Qwen2.5-VL to identify and discard queries that are not readily verifiable. Queries with ambiguous instructions are minimally revised to enhance clarity while preserving the original semantic intent. Furthermore, web-sourced queries lacking substantive content are systematically eliminated. Crucially, all remaining queries undergo a final assessment of their complexity and contextual relevance, ensuring only appropriately challenging and pertinent samples are retained for the next stage.

**Response Filtering.** This phase integrates two complementary strategies:

- **Rule-Based Filtering:** A set of predefined heuristics is applied to eliminate responses exhibiting qualitative deficiencies, such as repetition, incompleteness, or improper formatting. To maintain semantic relevance and uphold ethical principles, we also discard any query-response pairs that are off-topic or possess the potential to generate harmful content.

- **Model-Based Filtering:** The dataset is further refined by employing reward models derived from the Qwen2.5-VL series. These models conduct a multi-dimensional evaluation of multimodal question-answering pairs. Specifically: (a) answers are scored against a range of criteria, including correctness, completeness, clarity, and helpfulness; (b) for vision-grounded tasks, the evaluation places special emphasis on verifying the accurate interpretation and utilization of visual information; and (c) this model-based approach enables the detection of subtle issues that typically elude rule-based methods, such as inappropriate language mixing or abrupt stylistic shifts.

This multi-dimensional filtering framework ensures that only data meeting stringent criteria for quality, reliability, and ethical integrity is advanced to the SFT phase.

### 4.2.2 Long-CoT Cold Start Data

The foundation of our thinking models is a meticulously curated Long Chain-of-Thought (CoT) cold start dataset, engineered to elicit and refine complex reasoning capabilities. This dataset is built upon a diverse collection of queries spanning both pure-text and multimodal data, maintaining an approximate 1:1 ratio between vision-language and text-only samples to ensure balanced skill development.

The multimodal component, while covering established domains such as visual question answering (VQA), optical character recognition (OCR), 2D/3D grounding, and video analysis, places a special emphasis on enriching tasks related to STEM and agentic workflows. This strategic focus is designed to push the model’s performance on problems requiring sophisticated, multi-step inference. The pure-text portion closely mirrors the data used for Qwen3, featuring challenging problems in mathematics, code generation, logical reasoning, and general STEM.

To guarantee high quality and an appropriate level of difficulty, we implement a rigorous multi-stage filtering protocol.

- **Difficulty Curation:** We selectively retain instances where baseline models exhibited low pass rates or generated longer, more detailed responses. This enriches the dataset with problems that are genuinely challenging for current models.

- **Multimodal Necessity Filtering:** For vision-language mathematics problems, we introduce a critical filtering step: we discard any samples that our Qwen3-30B-*nothink* model could solve correctly without access to the visual input. This ensures that the remaining instances genuinely necessitate multimodal understanding and are not solvable via textual cues alone.

- **Response Quality Control:** Aligning with the methodology of Qwen3, we sanitize the generated responses. For queries with multiple candidate answers, we first remove those containing incorrect final results. Subsequently, we filter out responses exhibiting undesirable patterns, such as excessive repetition, improper language mixing, or answers that showed clear signs of guessing without sufficient reasoning steps.

This stringent curation process yields a high-quality, challenging dataset tailored for bootstrapping advanced multimodal reasoning.

## 4.3 Strong-to-Weak Distillation

We adopt the Strong-to-Weak Distillation pipeline as described in Qwen3 to further improve the performance of lightweight models. This distillation process consists of two main phases:

- **Off-policy Distillation:** In the first phase, outputs generated by teacher models are combined to provide response distillation. This helps lightweight student models acquire fundamental reasoning abilities, establishing a strong foundation for subsequent on-policy training.

- **On-policy Distillation:** In the second phase, the student model generates the responses based on the provided prompts. These on-policy sequences are then used for fine-tuning the student model. We align the logits predicted by the student and teacher by minimizing the KL divergence.

## 4.4 Reinforcement Learning

### 4.4.1 Reasoning Reinforcement Learning

We train models across a diverse set of text and multimodal tasks, including mathematics, coding, logical reasoning, visual grounding, and visual puzzles. Each task is designed so that solutions can be verified deterministically via rules or code executors.

#### Data Preparation

We curate training data from both open-source and proprietary sources and apply rigorous preprocessing and manual annotation to ensure high-quality RL queries. For multimodal queries, we use a preliminary checkpoint of our most advanced vision–language model (Qwen3-VL-235B-A22B) to sample 16 responses per query; any query for which all responses are incorrect is discarded. We then run preliminary RL experiments per task to identify and remove data sources with limited potential for improvement. This process yields approximately 30K RL queries covering a variety of text and multimodal tasks. For training each model, we sample 16 responses for all queries and filter out easy queries whose pass rate exceeds 90%. We shuffle and combine task-specific datasets to construct mixed-task batches, ensuring a consistent, predefined ratio of samples per task. The ratio is determined through extensive preliminary experiments.

#### Reward System

We implement a unified reward framework that delivers precise feedback across all tasks. The system provides shared infrastructure—data preprocessing, utility functions, and a reward manager to integrate multiple reward types—while the core reward logic is implemented per task. We use task-specific format prompts to guide model outputs to the required formats and therefore do not rely on explicit format rewards. To mitigate code-switching, we apply a penalty when the response language differs from the prompt language.

#### RL Algorithm

We employ SAPO \[81\], a smooth and adaptive policy-gradient method, for RL training. SAPO delivers consistent improvements across diverse text and multimodal tasks and across different model sizes and architectures.

### 4.4.2 General Reinforcement Learning

The General Reinforcement Learning (RL) stage is designed to enhance the model’s generalization capabilities and operational robustness. To this end, we employ a multi-task RL paradigm where the reward function is formulated based on a comprehensive set of tasks from the SFT phase, including VQA, image captioning, OCR, document parsing, grounding, and clock recognition. The reward mechanism is structured to optimize two principal dimensions of model performance:

- **Instruction Following:** This dimension evaluates the model’s adherence to explicit user directives. It assesses the ability to handle complex constraints on content, format, length, and structured outputs (e.g., JSON), ensuring the generated response precisely matches user requirements.

- **Preference Alignment:** For open-ended or subjective queries, this dimension aligns the model’s outputs with human preferences by optimizing for helpfulness, factual accuracy, and stylistic appropriateness. This fosters a more natural and engaging user interaction.

Furthermore, this stage acts as a corrective mechanism to unlearn strong but flawed knowledge priors ingrained during SFT. We address this by introducing specialized, verifiable tasks designed to trigger these specific errors, such as counter-intuitive object counting and complex clock time recognition. This targeted intervention is designed to supplant erroneous priors with factual knowledge.

Another critical objective is to mitigate inferior behaviors like inappropriate language mixing, excessive repetition, and formatting errors. However, the low prevalence of these issues makes general RL a sample-inefficient correction strategy. To overcome this, we curate a dedicated dataset at this stage. This dataset isolates prompts known to elicit such undesirable behaviors. This focused training enables the application of targeted, high-frequency penalties, effectively suppressing these residual errors.

Feedback for the RL process is delivered via a hybrid reward system that combines two complementary approaches:

- **Rule-Based Rewards:** This approach provides unambiguous, high-precision feedback for tasks with verifiable ground truths, such as format adherence and instruction following. By using well-defined heuristics, this method offers a robust mechanism for assessing correctness and effectively mitigates reward hacking, where a model might exploit ambiguities in a learned reward function.

- **Model-Based Rewards:** This method employs Qwen2.5-VL-72B-Instruct or Qwen3 as sophisticated judgers. The judge models evaluate each generated response against a ground-truth reference, scoring its quality across multiple axes. This approach offers superior flexibility for assessing nuanced or open-ended tasks where strict, rule-based matching is inadequate. It is particularly effective at minimizing false negatives that would otherwise penalize valid responses with unconventional formatting or phrasing.

## 4.5 Thinking with Images

Inspired by the great prior works on "thinking with images"  \[96, 46, 109, 49\], we endow Qwen3-VL with similar agentic capabilities through a two-stage training paradigm.

In the first stage, we synthesize a cold-start agentic dataset comprising approximately 10k grounding examples—primarily simple two-turn visual question answering tasks such as attribute detection. We then perform supervised fine-tuning (SFT) on Qwen2.5-VL-32B to emulate the behavior of a visual agent: *think* → *act* → *analyze feedback* → *answer*. To further enhance its reasoning abilities, we apply multi-turn, tool-integrated reinforcement learning (RL).

In the second stage, we distill the trained Qwen2.5-VL-32B visual agents from the first stage to generate a larger, more diverse dataset of approximately 120k multi-turn agentic interactions spanning a broader range of visual tasks. We then apply a similar cold-start SFT and tool-integrated RL pipeline (now using both distilled and synthesized data) for the post-training of Qwen3-VL.

The multi-turn, tool-integrated RL procedure is nearly identical across both stages, differing only in the underlying data. During RL, we employ three complementary reward signals to encourage robust, tool-mediated reasoning:

- **Answer Accuracy Reward** leverages Qwen3-32B to measure whether the final answer is correct.

- **Multi-Turn Reasoning Reward** leverages Qwen2.5-VL-72B to evaluate whether the assistant correctly interprets tool or environment feedback and arrives at the answer through coherent, step-by-step reasoning.

- **Tool-Calling Reward** encourages appropriate tool usage by comparing the actual number of tool calls to an expert-estimated target. This target is determined offline by Qwen2.5-VL-72B based on task complexity.

Early experiments reveal a tendency for models to degenerate into making only a single tool call to hack the first two rewards, regardless of task demands. To mitigate this, we explicitly incorporate the tool-calling reward to promote adaptive tool exploration aligned with task complexity.

## 4.6 Infrastructure

We train the Qwen3-VL series models on Alibaba Cloud’s PAI-Lingjun AI Computing Service, which provides the high-performance computing power required for compute-intensive scenarios such as AI and high-performance computing.

During the pretraining phase, the system employs a hybrid parallelism strategy built upon the Megatron-LM framework, integrating Tensor Parallelism (TP), Pipeline Parallelism (PP), Context Parallelism (CP), Expert Parallelism (EP), and ZeRO-1 Data Parallelism (DP). This configuration achieves a fine-grained balance among model scale, computational load, and communication overhead, enabling high hardware utilization and sustaining both high throughput and low communication latency—even at scales of up to 10,000 GPUs.

For local deployment and performance evaluation, we adopt deployment strategies based on either vLLM or SGLang. vLLM utilizes PagedAttention to enable memory-efficient management and high-throughput inference, while SGLang excels at structured generation and handling complex prompts. Together, these backends provide efficient inference and evaluation with stable, efficient, and flexible model inference capabilities.

# 5 Evaluation

## 5.1 General Visual Question Answering

To comprehensively assess the general visual question answering (VQA) capabilities of the Qwen3-VL series, we conduct extensive evaluations on a diverse set of benchmarks, including MMBench-V1.1 \[16\], RealWorldQA \[76\], MMStar \[24\], and SimpleVQA \[27\]. As detailed in Table 5, Table 6 and Table 7, the Qwen3-VL family demonstrates robust and highly competitive performance across a wide spectrum of model sizes, from 2B to 235B parameters.

In the comparison of thinking mode, Qwen3-VL-235B-A22B-Thinking achieves the highest score of 78.7 on MMStar. Gemini-2.5-Pro’s \[28\] Thinking mode delivers the best overall performance, but Qwen3-VL-235B-A22B-Thinking is not far behind. In the non-reasoning mode comparison, Qwen3-VL-235B-A22B-Instruct obtains the highest scores on MMBench and RealWorldQA, with 89.3/88.9 and 79.2, respectively.

In the experiments with medium-sized models, Qwen3-VL-32B-Thinking achieves the highest scores on MMBench and RealWorldQA, with 89.5/89.5 and 79.4, respectively. Notably, Qwen3-VL-32B-Instruct even outperforms the Thinking variant on RealWorldQA, scoring 79.0.

The scalability of the Qwen3-VL series is evident in the strong performance of our smaller models. Specifically, the largest model, Qwen3-VL-8B, achieves the highest performance across all five benchmarks. For example, on MMBench-EN, the score in "thinking" mode increases from 79.9 for the 2B model to 85.3 for the 8B model. A similar upward trend is observed on other benchmarks, such as MMStar, where the score rises from 68.1 (2B, thinking) to 75.3 (8B, thinking).

## 5.2 Multimodal Reasoning

We evaluate the Qwen3-VL series on a wide range of multimodal reasoning benchmarks, primarily focusing on STEM-related tasks and visual puzzles, including MMMU \[105\], MMMU-Pro \[106\], MathVision \[92\], MathVision-Wild<sub>photo</sub> (hereafter MathVision<sub>WP</sub>) , MathVista \[58\], We-Math \[71\], MathVerse \[107\], DynaMath \[113\], Math-VR \[34\], LogicVista \[97\], VisualPuzzles \[87\], VLM are Blind \[74\], ZeroBench (Main/Subtasks) \[80\], and VisuLogic \[100\]. As shown in Table 5, the flagship Qwen3-VL model demonstrates outstanding performance across both “non-thinking” and “thinking” models. Notably, Qwen3-VL-235B-A22B-Instruct achieves the best reported results among non-thinking or low-thinking-budget models on multiple benchmarks, including MathVista<sub>mini</sub>, MathVision, MathVerse<sub>mini</sub>, DynaMath, ZeroBench, VLMsAreBlind, VisuLogic, and VisualPuzzles<sub>Direct</sub>. While, Qwen3-VL-235B-A22B-Thinking achieves state-of-the-art results on MathVista<sub>mini</sub>, MathVision, MathVerse<sub>mini</sub>, ZeroBench, LogicVista, and VisuLogic.

Among medium-sized models, as shown in Table 6, Qwen3-VL-32B demonstrates significant advantages, consistently outperforming Gemini-2.5-Flash and GPT-5-mini. Compared to the previous-generation Qwen2.5-VL-72B model, the medium-sized Qwen3-VL model has already surpassed it on reasoning tasks. This highlights significant progress in VLMs. Additionally, our newly introduced Qwen3-VL-30B-A3B MoE model also delivers competitive results.

Among small-sized models, we compare Qwen3-VL-2B/4B/8B against GPT-5-Nano, with results presented in Table 7. The 8B variant maintains a clear advantage overall, while the 4B model achieves the highest scores on DynaMath and VisuLogic. Notably, even the smallest 2B model exhibits strong reasoning capabilities.

## 5.3 Alignment and Subjective Tasks

The ability to follow complex user instructions and reduce potential image-level hallucinations is indispensable for current large vision language models (VLMs). We assess our models on three representative benchmarks: MM-MT-Bench \[64\], HallusionBench \[41\] and MIA-Bench \[63\]. MM-MT-Bench is a multi-turn LLM-as-a-judge evaluation benchmark for testing multimodal instruction-tuned models. HallusionBench aims at diagnosing image-context reasoning and poses great challenges for current VLMs. MIA-Bench is a more comprehensive benchmark to evaluate models’ reactions to users’ complex instructions (e.g., creative writing with character limit and compositional instructions).

As shown in Table 5, our flagship Qwen3-VL-235B-A22B model consistently outperforms other closed-source models. On HallusionBench, our thinking version surpasses Gemini-2.5-pro \[28\], GPT-5 \[39\] and Claude opus 4.1 \[66\] by 3.0, 1.0, and 6.3 points, respectively. On MIA-Bench, Qwen3-VL-235B-A22B-Thinking achieves the overall best score across all the other models, showing our superior multimodal instruction following ability. We also investigate detailed subtask results of MIA-Bench: our model overtakes GPT-5-high-thinking version by 10.0 and 5.0 points in *math* and *textual* subtasks of MIA-Bench, respectively. The same trend can be observed on our smaller-sized models like Qwen3-VL-30B-A3B, and Qwen3-VL-32B, where they overtake other models with comparable sizes. Our 2B/4B/8B series also performs well and shows a negligible drop, especially on MIA-Bench.

## 5.4 Text Recognition and Document Understanding

We compare the Qwen3-VL series with other models of comparable size on document-related benchmarks, including OCR, document parsing, document question answering (QA), and document reasoning.

We evaluate our flagship model, Qwen3-VL-235B-A22B, against state-of-the-art VLMs on the benchmarks listed in Table 5. On OCR-focused parsing benchmarks — including CC-OCR \[101\] and OmniDocBench \[68\] — as well as comprehensive OCR benchmarks such as OCRBench \[15\] and OCRBench_v2 \[36\], the Qwen3-VL-235B-A22B-Instruct model establishes a new state of the art, marginally outperforming its “thinking” counterpart, Qwen3-VL-235B-A22B-Thinking. On OCR-related visual question answering (VQA) benchmarks that require both OCR capability and keyword search — such as DocVQA \[31\], InfoVQA \[17\], AI2D \[14\], ChartQA \[61\], and the CharXiv \[90\] description subset — both the Instruct and Thinking variants achieve comparable performance, demonstrating consistently strong results across these tasks. Notably, on the reasoning subset of CharXiv — which demands deep chart comprehension and multi-step reasoning — the Thinking variant surpasses the Instruct version and ranks second only to GPT5-thinking and Gemini-2.5-Pro-Thinking.

Furthermore, among the smaller-sized variants in the Qwen3-VL series, both Qwen3-VL-30BA3B models and Qwen3-VL-32B models consistently outperform Gemini-2.5-Flash and GPT-5-mini across most evaluation metrics, as shown in Table 6. Even the compact dense models — Qwen3-VL-8B, Qwen3-VL-4B, and Qwen3-VL-2B — demonstrate remarkably competitive performance on OCR parsing, visual question answering (VQA), and comprehensive benchmark suites, as detailed in Table 7. This highlights the exceptional efficiency and strong scalability of the Qwen3-VL architecture across model sizes.

In this version of the Qwen3-VL, we have placed particular emphasis on enhancing its ability to understand long documents. As reported in Table 5, in the comparison within the flagship models on the MMLongBench-Doc benchmark \[60\], our Qwen3-VL-235B-A22B achieves overall accuracy of 57.0%/56.2% under the instruct/thinking settings, showcasing the SOTA performance on the long document understanding task.

Beyond its strong performance on established benchmarks, we have also made substantial strides in multilingual support. This represents a major expansion from the 10 non-English/Chinese languages supported by Qwen2.5-VL to 39 languages in Qwen3-VL. We assess this expanded capability on a newly constructed, in-house dataset. As illustrated in Fig. 2, the model’s accuracy surpasses 70%—a threshold we consider practical for real-world usability—on 32 out of the 39 languages tested. This demonstrates that the strong OCR capabilities of Qwen3-VL are not confined to a handful of languages but extend across a broad and diverse linguistic spectrum.

![](images/ea46210f784a433b2ce376875a169d47f86c592c79fadbfe236f81d117c31576.webp)

Figure 2: Multilingual OCR performance of our model on a self-built test set. The model achieves over 70% accuracy on 32 out of 39 supported languages, demonstrating strong and usable multilingual capabilities.

## 5.5 2D and 3D Grounding

In this section, we conduct a comprehensive evaluation of the Qwen3-VL series on both 2D and 3D grounding-related benchmarks and compare the models with state-of-the-art models that possess similar capabilities.

We evaluate Qwen3-VL’s 2D grounding capabilities on the referring expression comprehension benchmarks RefCOCO/+/g \[77, 78\], the open-vocabulary object detection benchmark ODinW-13 \[51\], and the counting benchmark CountBench \[69\]. For ODinW-13, we adopt mean Average Precision (mAP) as the evaluation metric by setting confidence scores to 1.0. To ensure comparability with conventional open-set object detection specialist models, we provide all dataset categories simultaneously within the prompt during evaluation. As shown in Table 5, our flagship model, Qwen3-VL-235B-A22B, demonstrates outstanding performance and achieves state-of-the-art (SOTA) results across 2D grounding and counting benchmarks. Notably, it achieves 48.6 mAP on ODinW-13, demonstrating strong performance in multi-target open-vocabulary object grounding. Detailed results for our smaller-scale variants, which also exhibit competitive performance in 2D visual grounding, are presented in Tables 6 and 7, respectively.

Moreover, in this version of Qwen3-VL, we enhance its spatial perception capabilities for 3D object localization. We evaluate the Qwen3-VL series against other models of comparable scale on Omni3D \[22\], a comprehensive benchmark comprising datasets such as ARKitScenes \[21\], Hypersim \[79\], and SUN RGB-D \[85\]. We employ mean Average Precision (mAP) as our evaluation metric. Each input is an image-text pair consisting of the image and a textual prompt specifying the object category. To ensure a fair comparison with existing VLMs, we set the IoU threshold to 0.15 and report mAP@0.15 on the Omni3D test set, with detection confidence fixed at 1.0. As shown in Table 5, our flagship Qwen3-VL-235B-A22B model consistently outperforms other closed-source models across multiple datasets. Specifically, on the SUN RGB-D dataset \[85\], the Qwen3-VL-235B-A22B-Thinking variants surpass the performance of Gemini-2.5-Pro by 5.2 points. Our smaller-scale variants (e.g., Qwen3-VL-30BA3B, -32B, -8B, -4B, -2B) also exhibit remarkably competitive performance in 3D object grounding, with detailed results provided in Tables 6 and 7, respectively.

## 5.6 Fine-grained Perception

We measure the models’ fine-grained perception capabilities on three popular benchmarks. The Qwen3-VL series demonstrates a substantial leap in fine-grained visual understanding compared to its predecessor, Qwen2.5-VL-72B. Notably, Qwen3-VL-235B-A22B achieves the state-of-the-art performance across all three benchmarks when augmented with tools—reaching **93.7** on V\* \[19\], <u>85.3</u> on HRBench-4k \[43\], and <u>82.3</u> on HRBench-8k  \[43\]. This consistent outperformance highlights the effectiveness of architectural refinements and training strategies introduced in Qwen3-VL, particularly in handling high-resolution inputs and subtle visual distinctions critical for fine-grained perception tasks. Second, and perhaps more surprisingly, the performance gains from integrating external tools consistently outweigh those from simply increasing model size. For example, within the Qwen3-VL family, the absolute improvement by adding tools is consistently $\sim$ 5 points across V\*. These findings reinforce our conviction that scaling tool-integrated agentic learning in multimodality is a highly promising path forward.

## 5.7 Multi-Image Understanding

Beyond single-image grounded dialogue evaluation, advancing VLMs to handle multi-image understanding is of significant value. This task requires higher-level contextual analysis across diverse visual patterns, enabling more advanced recognition and reasoning capabilities. To this end, we nourish Qwen3-VL with comprehensive cross-image pattern learning techniques, including multi-image referring grounding, visual correspondence, and multi-hop reasoning. We evaluated Qwen3-VL on two prominent multi-image benchmarks: BLINK \[35\] and MuirBench \[93\]. As shown in Table 5, Qwen3-VL demonstrates overall superiority in multi-image understanding compared to other leading LVLMs. Specifically, Qwen3-VL-235B-A22B-Instruct achieves performance comparable to state-of-the-art models such as Gemini-2.5-pro, while Qwen3-VL-235B-A22B-Thinking attains a remarkable leading score of 80.1 on MuirBench, surpassing all other models.

## 5.8 Embodied and Spatial Understanding

For embodied and spatial understanding, Qwen3-VL’s performance is rigorously benchmarked against leading SOTA models using a challenging suite of benchmarks: ERQA \[88\], VSIBench \[103\], EmbSpatial \[33\], RefSpatial \[111\], and RoboSpatialHome \[86\]. Across these benchmarks, the model showcases exceptional capabilities, rivaling the performance of top-tier models like Gemini-2.5-Pro, GPT-5, and Claude-Opus-4.1. This success is largely driven by the model’s profound spatial understanding, which stems from its training on high-resolution visual data with fine-grained pointing, relative-position annotations, and QA pairs. This capability is clearly validated by its strong results on EmbSpatial, RefSpatial, and RoboSpatialHome, where Qwen3-VL-235B-A22 achieves scores of 84.3, 69.9, and 73.9, respectively. Moreover, its embodied intelligence is significantly enhanced through the integration of pointing, grounding, and spatio-temporal perception data during training, leading to top-tier scores of 52.5 on ERQA \[88\] and 60.0 on VSIBench \[103\] for Qwen3-VL-235B-A22B.

## 5.9 Video Understanding

Benefiting from the scaling of training data and key architectural enhancements, Qwen3-VL demonstrates substantially improved video understanding capabilities. In particular, the integration of interleaved MRoPE, the insertion of textual timestamps, and scaling temporally dense video captions collectively enable the Qwen3-VL 8B variant to achieve performance competitive with the significantly larger Qwen2.5-VL 72B model.

We conduct a comprehensive evaluation across a diverse set of video understanding tasks, encompassing general video understanding (VideoMME \[37\], MVBench \[53\]), temporal video grounding (Charades-STA \[38\]), video reasoning (VideoMMMU \[44\], MMVU \[108\]), and long-form video understanding (LVBench \[91\], MLVU \[110\]). In comparison with state-of-the-art proprietary models — including Gemini 2.5 Pro, GPT-5, and Claude Opus 4.1, Qwen3-VL demonstrates competitive and, in several cases, superior performance. In particular, our flagship model, Qwen3-VL-235B-A22B-Instruct, achieves performance on par with leading models such as Gemini 2.5 Pro (with a thinking budget of 128) and GPT-5 minimal on standard video understanding benchmarks. By extending the context window to 256K tokens, it further attains or even surpasses Gemini-2.5-Pro on long-video evaluation tasks, most notably on MLVU.

Regarding evaluation details, we imposed a cap of 2,048 frames per video for all benchmarks, ensuring that the total number of video tokens did not exceed 224K. The maximum number of tokens per frame was set to 768 for VideoMMMU and MMVU, and to 640 for all other benchmarks. Additionally, videos from Charades-STA were sampled at 4 frames per second (fps), while a rate of 2 fps was used for all other benchmarks. For VideoMMMU, we employed a model-based judge for evaluation, as rule-based scoring proved insufficiently accurate. It is worth noting that our comparison cannot guarantee full fairness due to resource and API limitations, which constrained the number of input frames used during evaluation: 512 for Gemini 2.5 Pro, 256 for GPT-5, and 100 for Claude Opus 4.1.

## 5.10 Agent

We evaluate UI perception with GUI-grounding tasks (ScreenSpot \[26\], ScreenSpot Pro \[82\], OSWorldG\[99\]) and assess decision-making abilities through online environment evaluations (AndroidWorld \[75\], OSWorld \[98, 67\]). For GUI grounding, Qwen3-VL-235B-A22B achieves state-of-the-art performance across multiple tasks, covering interactive interfaces on desktop, mobile, and PC, and demonstrating exceptionally strong UI perception capabilities. For online evaluations, Qwen3-VL 32B scores 41 on OSWorld and 63.7 on AndroidWorld, which surpasses the current foundation VLMs. Qwen3-VL demonstrates exceptionally strong planning, decision-making, and reflection abilities as a GUI agent. Furthermore, smaller Qwen3-VL models have demonstrated highly competitive performance on these benchmarks.

## 5.11 Text-Centric Tasks

To comprehensively evaluate the text-centric performance of Qwen3-VL, we adopt automatic benchmarks to assess model performance on both instruct and thinking models. These benchmarks can be categorized into the following key types: (1) **Knowledge:** MMLU-Pro \[65\], MMLU-Redux \[6\], GPQA \[3\], SuperGPQA \[10\], (2) **Reasoning:** AIME-25 \[20\], HMMT-25 \[42\], LiveBench (2024-11-25) \[8\], (3) **Code:** LiveCodeBench v6 \[5\], CFEval, OJBench \[13\], (4) **Alignment Tasks:** IFEval \[2\], Arena-Hard v2 \[7\] [^1], Creative Writing v3 \[4\] [^2], WritingBench \[11\], (5) **Agent:** BFCL-v3 \[70\], TAU2-Retail, TAU2-Airline, TAU2-Telecom, (6) **Multilingual:** MultiIF \[9\], MMLU-ProX, INCLUDE \[1\], PolyMATH \[12\].

#### Evaluation Settings

For Qwen3-VL instruct models including 235B-A22B, 32B and 30B-A3B, we configure the sampling hyperparameters with temperature = 0.7, top-p = 0.8, top-k = 20, and presence penalty = 1.5. As for the small instruct models including 8B, 4B and 2B, we set the temperature = 1.0, top-p = 1.0, top-k = 40, and presence penalty = 2.0. We set the max output length to 32,768 tokens.

For Qwen3-VL thinking models with Mixture-of-Experts (MoE) architecture, we set the sampling temperature to 0.6, top‑p to 0.95, and top‑k to 20. For the dense thinking models, we set temperature = 1.0, top‑p = 0.95, top‑k = 20, and additionally apply a presence penalty of 1.5 to encourage greater output diversity. We set the max output length to 32,768 tokens, except AIME-25, HMMT-25 and LiveCodeBench v6 where we extend the length to 81,920 tokens to provide sufficient thinking space.

The detailed results are as follows.

#### Qwen3-VL-235B-A22B

We compare our flagship model Qwen3-VL-235B-A22B with the leading instruct and thinking models. For the Qwen3-VL-235B-A22B-Instruct, we take Qwen3-235B-A22B-Instruct-2507, DeepSeek V3 0324, and Claude-Opus-4 (without thinking) as the baselines. For the Qwen3-VL-235B-A22B-Thinking, we take Qwen3-235B-A22B-Thinking-2507, OpenAI o3 (medium), Claude-Opus-4 (with thinking) as baselines. We present the evaluation results in Table 14 and Table 15.

- From Table 14, Qwen3-VL-235B-A22B-Instruct achieves competitive results, comparable to or even surpassing the other leading models, including DeepSeek V3 0324, Claude-Opus-4 (without thinking), and our previous flagship model Qwen3-235B-A22B-Instruct-2507. Particularly, Qwen3-VL-235B-A22B-Instruct exceeds other models on reasoning-demand tasks (e.g., mathematics and coding). It is worth noting that DeepSeek V3 0324 and Qwen3-235B-A22B-Instruct-2507 are Large Language Models, while Qwen3-VL-235B-A22B-Instruct is a Vision Language model which can process visual and textual tasks. This means that Qwen3-VL-235B-Instruct has achieved the integration of visual and textual capabilities.

- From Table 15, Qwen3-VL-235B-A22B-Thinking also achieves competitive results compared with other leading thinking models. Qwen3-VL-235B-A22B-Thinking exceeds OpenAI o3 (medium) and Claude-Opus-4 (with thinking) on AIME-25 and LiveCodeBench v6, which means Qwen3-VL-235B-A22B-Thinking has better reasoning ability.

<table>
<caption>Table 14: <strong>Comparison among Qwen3-VL-235B-A22B (Instruct) and other baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-VL-235B-A22B (Instruct) and other baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>235B-A22B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-VL-235B-A22B (Instruct) and other baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>235B-A22B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct-2507</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-VL-235B-A22B (Instruct) and other baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Deepseek V3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>0324</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-VL-235B-A22B (Instruct) and other baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Claude-Opus-4</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>(Without thinking)</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: left;">81.8</td>
<td style="text-align: left;"><u>83.0</u></td>
<td style="text-align: left;">81.2</td>
<td style="text-align: left;"><strong>86.6</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: left;">92.2</td>
<td style="text-align: left;"><u>93.1</u></td>
<td style="text-align: left;">90.4</td>
<td style="text-align: left;"><strong>94.2</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: left;">74.3</td>
<td style="text-align: left;"><strong>77.5</strong></td>
<td style="text-align: left;">68.4</td>
<td style="text-align: left;"><u>74.9</u></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: left;"><u>60.4</u></td>
<td style="text-align: left;"><strong>62.6</strong></td>
<td style="text-align: left;">57.3</td>
<td style="text-align: left;">56.5</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">AIME-25</td>
<td style="text-align: left;"><strong>74.7</strong></td>
<td style="text-align: left;"><u>70.3</u></td>
<td style="text-align: left;">46.6</td>
<td style="text-align: left;">33.9</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">HMMT-25</td>
<td style="text-align: left;"><strong>57.4</strong></td>
<td style="text-align: left;"><u>55.4</u></td>
<td style="text-align: left;">27.5</td>
<td style="text-align: left;">15.9</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: left;"><u>74.8</u></td>
<td style="text-align: left;"><strong>75.4</strong></td>
<td style="text-align: left;">66.9</td>
<td style="text-align: left;">74.6</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 14: <strong>Comparison among Qwen3-VL-235B-A22B (Instruct) and other baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Alignment</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: left;"><u>87.8</u></td>
<td style="text-align: left;"><strong>88.7</strong></td>
<td style="text-align: left;">82.3</td>
<td style="text-align: left;">87.4</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Arena-Hard V2 <span>(winrate)</span></td>
<td style="text-align: left;"><u>77.4</u></td>
<td style="text-align: left;"><strong>79.2</strong></td>
<td style="text-align: left;">45.6</td>
<td style="text-align: left;">51.5</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: left;"><u>86.5</u></td>
<td style="text-align: left;"><strong>87.5</strong></td>
<td style="text-align: left;">81.6</td>
<td style="text-align: left;">83.8</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: left;"><strong>85.5</strong></td>
<td style="text-align: left;"><u>85.2</u></td>
<td style="text-align: left;">74.5</td>
<td style="text-align: left;">79.2</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Coding &amp; Agent</td>
<td style="text-align: left;">LiveCodeBench v6</td>
<td style="text-align: left;"><strong>54.3</strong></td>
<td style="text-align: left;"><u>51.8</u></td>
<td style="text-align: left;">45.2</td>
<td style="text-align: left;">44.6</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: left;"><u>67.7</u></td>
<td style="text-align: left;"><strong>70.9</strong></td>
<td style="text-align: left;">64.7</td>
<td style="text-align: left;">60.1</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Multilingualism</td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: left;"><u>76.3</u></td>
<td style="text-align: left;"><strong>77.5</strong></td>
<td style="text-align: left;">66.5</td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-ProX</td>
<td style="text-align: left;"><u>77.8</u></td>
<td style="text-align: left;"><strong>79.4</strong></td>
<td style="text-align: left;">75.8</td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: left;"><u>80.0</u></td>
<td style="text-align: left;">79.5</td>
<td style="text-align: left;"><strong>80.1</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: left;"><u>45.1</u></td>
<td style="text-align: left;"><strong>50.2</strong></td>
<td style="text-align: left;">32.2</td>
<td style="text-align: left;">30.0</td>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 15: <strong>Comparison among Qwen3-VL-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-VL-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>235B-A22B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-VL-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>235B-A22B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking-2507</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-VL-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>OpenAI o3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>(medium)</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-VL-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Claude-Opus-4</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>(With thinking)</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: left;">83.8</td>
<td style="text-align: left;"><u>84.4</u></td>
<td style="text-align: left;"><strong>85.9</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: left;">93.7</td>
<td style="text-align: left;">93.8</td>
<td style="text-align: left;"><strong>94.9</strong></td>
<td style="text-align: left;"><u>94.6</u></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: left;">77.1</td>
<td style="text-align: left;"><u>81.1</u></td>
<td style="text-align: left;"><strong>83.3(high)</strong></td>
<td style="text-align: left;">79.6</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: left;"><u>64.3</u></td>
<td style="text-align: left;"><strong>64.9</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">AIME-25</td>
<td style="text-align: left;"><u>89.7</u></td>
<td style="text-align: left;"><strong>92.3</strong></td>
<td style="text-align: left;">88.9(high)</td>
<td style="text-align: left;">75.5</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">HMMT-25</td>
<td style="text-align: left;">77.4</td>
<td style="text-align: left;"><strong>83.9</strong></td>
<td style="text-align: left;"><u>77.5</u></td>
<td style="text-align: left;">58.3</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: left;"><strong>79.6</strong></td>
<td style="text-align: left;"><u>78.4</u></td>
<td style="text-align: left;">78.3</td>
<td style="text-align: left;">78.2</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveCodeBench v6</td>
<td style="text-align: left;"><u>70.1</u></td>
<td style="text-align: left;"><strong>74.1</strong></td>
<td style="text-align: left;">58.6</td>
<td style="text-align: left;">48.9</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Coding</td>
<td style="text-align: left;">CFEval</td>
<td style="text-align: left;">1964</td>
<td style="text-align: left;"><strong>2134</strong></td>
<td style="text-align: left;"><u>2043</u></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">OJBench</td>
<td style="text-align: left;"><u>27.5</u></td>
<td style="text-align: left;"><strong>32.5</strong></td>
<td style="text-align: left;">25.4</td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 15: <strong>Comparison among Qwen3-VL-235B-A22B (Thinking) and other reasoning baselines. The highest and second-best scores are shown in bold and <u>underlined</u> respectively.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Alignment</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: left;">88.2</td>
<td style="text-align: left;">87.8</td>
<td style="text-align: left;"><strong>92.1</strong></td>
<td style="text-align: left;"><u>89.7</u></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Arena-Hard V2 <span>(winrate)</span></td>
<td style="text-align: left;">74.8</td>
<td style="text-align: left;"><u>79.7</u></td>
<td style="text-align: left;"><strong>80.8</strong></td>
<td style="text-align: left;">59.1</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: left;">85.7</td>
<td style="text-align: left;"><u>86.1</u></td>
<td style="text-align: left;"><strong>87.7</strong></td>
<td style="text-align: left;">83.8</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: left;"><u>86.7</u></td>
<td style="text-align: left;"><strong>88.3</strong></td>
<td style="text-align: left;">85.3</td>
<td style="text-align: left;">79.1</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: left;">71.8</td>
<td style="text-align: left;"><u>71.9</u></td>
<td style="text-align: left;"><strong>72.4</strong></td>
<td style="text-align: left;">61.8</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TAU2-Retail</td>
<td style="text-align: left;">67.0</td>
<td style="text-align: left;"><u>71.9</u></td>
<td style="text-align: left;"><strong>76.3</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TAU2-Airline</td>
<td style="text-align: left;"><u>62.0</u></td>
<td style="text-align: left;">58.0</td>
<td style="text-align: left;"><strong>70.0</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TAU2-Telecom</td>
<td style="text-align: left;">44.7</td>
<td style="text-align: left;"><u>45.6</u></td>
<td style="text-align: left;"><strong>60.5</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Multilingualism</td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: left;">79.1</td>
<td style="text-align: left;"><strong>80.6</strong></td>
<td style="text-align: left;"><u>80.3</u></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-ProX</td>
<td style="text-align: left;">80.6</td>
<td style="text-align: left;"><u>81.0</u></td>
<td style="text-align: left;"><strong>83.3</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: left;">80.0</td>
<td style="text-align: left;"><u>81.0</u></td>
<td style="text-align: left;"><strong>86.6</strong></td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: left;"><u>57.8</u></td>
<td style="text-align: left;"><strong>60.1</strong></td>
<td style="text-align: left;">49.7</td>
<td style="text-align: left;">-</td>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table>

#### Qwen3-VL-32B / 30B-A3B

We compare our Qwen3-VL-32B and Qwen3-VL-30B-A3B models with their corresponding text-only counterparts, namely Qwen3-32B, Qwen3-30B-A3B, and Qwen3-30B-A3B-2507. We present the evaluation results in Table 16 and Table 17.

- From Table 16, for instruct models, Qwen3-VL-32B and Qwen3-VL-30B-A3B show significant performance improvement compared with Qwen3-32B and Qwen3-30B-A3B on all the benchmarks. Qwen3-VL-30B-A3B achieves comparable or even better results compared with Qwen3-30B-A3B-2507, particularly AIME-25 and HMMT-25.

- From Table 17, for thinking models, Qwen3-VL-32B and Qwen3-VL-30B-A3B surpass the baselines in most of the benchmarks. Qwen3-VL-30B-A3B also shows comparable performance compared with Qwen3-30B-A3B-2507.

<table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>32B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>32B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct-2507</span></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: left;">78.6</td>
<td style="text-align: left;">71.9</td>
<td style="text-align: left;">77.8</td>
<td style="text-align: left;">69.1</td>
<td style="text-align: left;">78.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: left;">89.8</td>
<td style="text-align: left;">85.7</td>
<td style="text-align: left;">88.4</td>
<td style="text-align: left;">84.1</td>
<td style="text-align: left;">89.3</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: left;">68.9</td>
<td style="text-align: left;">54.6</td>
<td style="text-align: left;">70.4</td>
<td style="text-align: left;">54.8</td>
<td style="text-align: left;">70.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: left;">54.6</td>
<td style="text-align: left;">43.2</td>
<td style="text-align: left;">53.1</td>
<td style="text-align: left;">42.2</td>
<td style="text-align: left;">53.4</td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">AIME-25</td>
<td style="text-align: left;">66.2</td>
<td style="text-align: left;">20.2</td>
<td style="text-align: left;">69.3</td>
<td style="text-align: left;">21.6</td>
<td style="text-align: left;">61.3</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">HMMT-25</td>
<td style="text-align: left;">46.1</td>
<td style="text-align: left;">10.9</td>
<td style="text-align: left;">50.6</td>
<td style="text-align: left;">12.0</td>
<td style="text-align: left;">43.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: left;">72.2</td>
<td style="text-align: left;">31.3</td>
<td style="text-align: left;">65.4</td>
<td style="text-align: left;">59.4</td>
<td style="text-align: left;">69.0</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Alignment</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: left;">84.7</td>
<td style="text-align: left;">83.2</td>
<td style="text-align: left;">85.8</td>
<td style="text-align: left;">83.7</td>
<td style="text-align: left;">84.7</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Arena-Hard V2 <span>(winrate)</span></td>
<td style="text-align: left;">64.7</td>
<td style="text-align: left;">37.4</td>
<td style="text-align: left;">58.5</td>
<td style="text-align: left;">24.8</td>
<td style="text-align: left;">69.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: left;">85.6</td>
<td style="text-align: left;">80.6</td>
<td style="text-align: left;">84.6</td>
<td style="text-align: left;">68.1</td>
<td style="text-align: left;">86.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: left;">82.9</td>
<td style="text-align: left;">81.3</td>
<td style="text-align: left;">82.6</td>
<td style="text-align: left;">72.2</td>
<td style="text-align: left;">85.5</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 16: <strong>Comparison among Qwen3-VL-32B-Instruct, Qwen3-VL-30B-A3B-Instruct, and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Coding &amp; Agent</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">LiveCodeBench v6</td>
<td style="text-align: left;">43.8</td>
<td style="text-align: left;">29.1</td>
<td style="text-align: left;">42.6</td>
<td style="text-align: left;">29.0</td>
<td style="text-align: left;">43.2</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: left;">70.2</td>
<td style="text-align: left;">63.0</td>
<td style="text-align: left;">66.3</td>
<td style="text-align: left;">58.6</td>
<td style="text-align: left;">65.1</td>
</tr>
<tr>
<td style="text-align: left;">Multilingualism</td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: left;">72.0</td>
<td style="text-align: left;">70.7</td>
<td style="text-align: left;">66.1</td>
<td style="text-align: left;">70.8</td>
<td style="text-align: left;">67.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-ProX</td>
<td style="text-align: left;">73.4</td>
<td style="text-align: left;">69.3</td>
<td style="text-align: left;">70.9</td>
<td style="text-align: left;">65.1</td>
<td style="text-align: left;">72.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: left;">74.0</td>
<td style="text-align: left;">69.6</td>
<td style="text-align: left;">71.6</td>
<td style="text-align: left;">67.8</td>
<td style="text-align: left;">71.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: left;">40.5</td>
<td style="text-align: left;">22.5</td>
<td style="text-align: left;">44.3</td>
<td style="text-align: left;">23.3</td>
<td style="text-align: left;">43.1</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>32B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>32B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking-2507</span></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: left;">82.1</td>
<td style="text-align: left;">79.1</td>
<td style="text-align: left;">80.5</td>
<td style="text-align: left;">78.5</td>
<td style="text-align: left;">80.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: left;">91.9</td>
<td style="text-align: left;">90.9</td>
<td style="text-align: left;">90.9</td>
<td style="text-align: left;">89.5</td>
<td style="text-align: left;">91.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: left;">73.1</td>
<td style="text-align: left;">68.4</td>
<td style="text-align: left;">74.4</td>
<td style="text-align: left;">65.8</td>
<td style="text-align: left;">73.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: left;">59.0</td>
<td style="text-align: left;">54.1</td>
<td style="text-align: left;">56.4</td>
<td style="text-align: left;">51.8</td>
<td style="text-align: left;">56.8</td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">AIME-25</td>
<td style="text-align: left;">83.7</td>
<td style="text-align: left;">72.9</td>
<td style="text-align: left;">83.1</td>
<td style="text-align: left;">70.9</td>
<td style="text-align: left;">85.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">HMMT-25</td>
<td style="text-align: left;">64.6</td>
<td style="text-align: left;">51.8</td>
<td style="text-align: left;">67.6</td>
<td style="text-align: left;">49.8</td>
<td style="text-align: left;">71.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: left;">74.7</td>
<td style="text-align: left;">65.7</td>
<td style="text-align: left;">72.1</td>
<td style="text-align: left;">74.3</td>
<td style="text-align: left;">76.8</td>
</tr>
<tr>
<td style="text-align: left;">Coding</td>
<td style="text-align: left;">LiveCodeBench v6</td>
<td style="text-align: left;">65.6</td>
<td style="text-align: left;">60.6</td>
<td style="text-align: left;">64.2</td>
<td style="text-align: left;">57.4</td>
<td style="text-align: left;">66.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">CFEval</td>
<td style="text-align: left;">1842</td>
<td style="text-align: left;">1986</td>
<td style="text-align: left;">1894</td>
<td style="text-align: left;">1940</td>
<td style="text-align: left;">2044</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">OJBench</td>
<td style="text-align: left;">20.0</td>
<td style="text-align: left;">24.1</td>
<td style="text-align: left;">23.4</td>
<td style="text-align: left;">20.7</td>
<td style="text-align: left;">25.1</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 17: <strong>Comparison among Qwen3-VL-32B (Thinking), Qwen3-VL-30B-A3B (Thinking), and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Alignment</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: left;">87.8</td>
<td style="text-align: left;">85.0</td>
<td style="text-align: left;">81.7</td>
<td style="text-align: left;">86.5</td>
<td style="text-align: left;">88.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Arena-Hard V2 <span>(winrate)</span></td>
<td style="text-align: left;">60.5</td>
<td style="text-align: left;">50.3</td>
<td style="text-align: left;">56.7</td>
<td style="text-align: left;">36.3</td>
<td style="text-align: left;">56.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: left;">83.3</td>
<td style="text-align: left;">84.4</td>
<td style="text-align: left;">82.5</td>
<td style="text-align: left;">79.1</td>
<td style="text-align: left;">84.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: left;">86.2</td>
<td style="text-align: left;">78.4</td>
<td style="text-align: left;">85.2</td>
<td style="text-align: left;">77.0</td>
<td style="text-align: left;">85.0</td>
</tr>
<tr>
<td style="text-align: left;">Agent</td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: left;">71.7</td>
<td style="text-align: left;">70.3</td>
<td style="text-align: left;">68.6</td>
<td style="text-align: left;">69.1</td>
<td style="text-align: left;">72.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TAU2-Retail</td>
<td style="text-align: left;">59.4</td>
<td style="text-align: left;">59.6</td>
<td style="text-align: left;">64.0</td>
<td style="text-align: left;">34.2</td>
<td style="text-align: left;">58.8</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TAU2-Airline</td>
<td style="text-align: left;">52.5</td>
<td style="text-align: left;">38.0</td>
<td style="text-align: left;">48.0</td>
<td style="text-align: left;">36.0</td>
<td style="text-align: left;">58.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">TAU2-Telecom</td>
<td style="text-align: left;">46.9</td>
<td style="text-align: left;">26.3</td>
<td style="text-align: left;">27.2</td>
<td style="text-align: left;">22.8</td>
<td style="text-align: left;">26.3</td>
</tr>
<tr>
<td style="text-align: left;">Multilingualism</td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: left;">78.0</td>
<td style="text-align: left;">73.0</td>
<td style="text-align: left;">73.0</td>
<td style="text-align: left;">72.2</td>
<td style="text-align: left;">76.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-ProX</td>
<td style="text-align: left;">77.2</td>
<td style="text-align: left;">74.6</td>
<td style="text-align: left;">76.1</td>
<td style="text-align: left;">73.1</td>
<td style="text-align: left;">76.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: left;">76.3</td>
<td style="text-align: left;">73.7</td>
<td style="text-align: left;">74.5</td>
<td style="text-align: left;">71.9</td>
<td style="text-align: left;">74.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: left;">52.0</td>
<td style="text-align: left;">47.4</td>
<td style="text-align: left;">51.7</td>
<td style="text-align: left;">46.1</td>
<td style="text-align: left;">52.6</td>
</tr>
</tbody>
</table>

#### Qwen3-VL-8B / 4B / 2B

We present the evaluation results of Qwen3-VL-2B, Qwen3-VL-4B, and Qwen3-VL-8B in Table 18 and Table 19. For Qwen3-VL-2B and Qwen3-VL-8B, we compare them with Qwen3-1.7B and Qwen3-8B. For Qwen3-VL-4B, we compare it with Qwen3-4B and Qwen3-4B-2507. Overall, these edge-side models exhibit impressive performance and outperform baselines. These results demonstrate the efficacy of our Strong-to-Weak Distillation approach, making it possible for us to build the lightweight models with remarkably reduced costs and efforts.

<table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>2B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>4B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>8B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>1.7B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>4B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>8B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>4B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Instruct-2507</span></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: left;">49.0</td>
<td style="text-align: left;">67.1</td>
<td style="text-align: left;">71.6</td>
<td style="text-align: left;">42.3</td>
<td style="text-align: left;">58.0</td>
<td style="text-align: left;">63.4</td>
<td style="text-align: left;">69.6</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: left;">66.5</td>
<td style="text-align: left;">81.5</td>
<td style="text-align: left;">84.9</td>
<td style="text-align: left;">63.6</td>
<td style="text-align: left;">77.3</td>
<td style="text-align: left;">79.5</td>
<td style="text-align: left;">84.2</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: left;">42.0</td>
<td style="text-align: left;">55.9</td>
<td style="text-align: left;">61.9</td>
<td style="text-align: left;">34.7</td>
<td style="text-align: left;">41.7</td>
<td style="text-align: left;">39.3</td>
<td style="text-align: left;">62.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: left;">24.3</td>
<td style="text-align: left;">40.3</td>
<td style="text-align: left;">44.5</td>
<td style="text-align: left;">22.8</td>
<td style="text-align: left;">32.0</td>
<td style="text-align: left;">35.8</td>
<td style="text-align: left;">42.8</td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">AIME-25</td>
<td style="text-align: left;">22.2</td>
<td style="text-align: left;">46.6</td>
<td style="text-align: left;">45.9</td>
<td style="text-align: left;">10.6</td>
<td style="text-align: left;">19.1</td>
<td style="text-align: left;">20.9</td>
<td style="text-align: left;">47.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">HMMT-25</td>
<td style="text-align: left;">10.9</td>
<td style="text-align: left;">30.7</td>
<td style="text-align: left;">32.5</td>
<td style="text-align: left;">6.2</td>
<td style="text-align: left;">12.1</td>
<td style="text-align: left;">11.8</td>
<td style="text-align: left;">31.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: left;">39.5</td>
<td style="text-align: left;">60.9</td>
<td style="text-align: left;">62.0</td>
<td style="text-align: left;">35.6</td>
<td style="text-align: left;">48.4</td>
<td style="text-align: left;">53.5</td>
<td style="text-align: left;">63.0</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Comparison among Qwen3-VL-2B (Instruct), Qwen3-VL-4B (Instruct), Qwen3-VL-8B (Instruct) and corresponding baselines.</strong> </caption>
<tbody>
<tr>
<td style="text-align: left;">Alignment</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: left;">68.2</td>
<td style="text-align: left;">82.3</td>
<td style="text-align: left;">83.7</td>
<td style="text-align: left;">67.1</td>
<td style="text-align: left;">81.2</td>
<td style="text-align: left;">83.0</td>
<td style="text-align: left;">83.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Arena-Hard V2 <span>(winrate)</span></td>
<td style="text-align: left;">6.4</td>
<td style="text-align: left;">30.4</td>
<td style="text-align: left;">46.3</td>
<td style="text-align: left;">4.1</td>
<td style="text-align: left;">9.5</td>
<td style="text-align: left;">15.5</td>
<td style="text-align: left;">43.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: left;">48.6</td>
<td style="text-align: left;">72.3</td>
<td style="text-align: left;">77.0</td>
<td style="text-align: left;">49.1</td>
<td style="text-align: left;">53.6</td>
<td style="text-align: left;">69.0</td>
<td style="text-align: left;">83.5</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: left;">73.0</td>
<td style="text-align: left;">82.5</td>
<td style="text-align: left;">83.1</td>
<td style="text-align: left;">65.1</td>
<td style="text-align: left;">68.5</td>
<td style="text-align: left;">71.4</td>
<td style="text-align: left;">83.4</td>
</tr>
<tr>
<td style="text-align: left;">Coding &amp; Agent</td>
<td style="text-align: left;">LiveCodeBench v6</td>
<td style="text-align: left;">20.3</td>
<td style="text-align: left;">37.9</td>
<td style="text-align: left;">39.3</td>
<td style="text-align: left;">16.1</td>
<td style="text-align: left;">26.4</td>
<td style="text-align: left;">25.5</td>
<td style="text-align: left;">35.1</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: left;">55.4</td>
<td style="text-align: left;">63.3</td>
<td style="text-align: left;">66.3</td>
<td style="text-align: left;">52.2</td>
<td style="text-align: left;">57.6</td>
<td style="text-align: left;">60.2</td>
<td style="text-align: left;">61.9</td>
</tr>
<tr>
<td style="text-align: left;">Multilingualism</td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: left;">43.2</td>
<td style="text-align: left;">61.5</td>
<td style="text-align: left;">66.8</td>
<td style="text-align: left;">43.2</td>
<td style="text-align: left;">61.3</td>
<td style="text-align: left;">69.2</td>
<td style="text-align: left;">69.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-ProX</td>
<td style="text-align: left;">38.8</td>
<td style="text-align: left;">59.4</td>
<td style="text-align: left;">65.4</td>
<td style="text-align: left;">33.5</td>
<td style="text-align: left;">49.6</td>
<td style="text-align: left;">58.0</td>
<td style="text-align: left;">61.6</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: left;">45.8</td>
<td style="text-align: left;">61.4</td>
<td style="text-align: left;">67.0</td>
<td style="text-align: left;">42.6</td>
<td style="text-align: left;">53.8</td>
<td style="text-align: left;">62.5</td>
<td style="text-align: left;">60.1</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: left;">14.9</td>
<td style="text-align: left;">28.8</td>
<td style="text-align: left;">30.4</td>
<td style="text-align: left;">10.3</td>
<td style="text-align: left;">16.6</td>
<td style="text-align: left;">18.8</td>
<td style="text-align: left;">31.1</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;"><strong>Benchmark</strong></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>2B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>4B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3-VL</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>8B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>1.7B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>4B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>8B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking</span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Qwen3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><strong>4B</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span>Thinking-2507</span></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Knowledge</td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: left;">62.3</td>
<td style="text-align: left;">73.6</td>
<td style="text-align: left;">77.3</td>
<td style="text-align: left;">58.1</td>
<td style="text-align: left;">70.4</td>
<td style="text-align: left;">74.6</td>
<td style="text-align: left;">74.0</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: left;">76.9</td>
<td style="text-align: left;">86.0</td>
<td style="text-align: left;">88.8</td>
<td style="text-align: left;">73.9</td>
<td style="text-align: left;">83.7</td>
<td style="text-align: left;">87.5</td>
<td style="text-align: left;">86.1</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: left;">49.5</td>
<td style="text-align: left;">64.1</td>
<td style="text-align: left;">69.9</td>
<td style="text-align: left;">27.9</td>
<td style="text-align: left;">55.9</td>
<td style="text-align: left;">62.0</td>
<td style="text-align: left;">65.8</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: left;">34.6</td>
<td style="text-align: left;">46.8</td>
<td style="text-align: left;">51.2</td>
<td style="text-align: left;">31.2</td>
<td style="text-align: left;">42.7</td>
<td style="text-align: left;">47.6</td>
<td style="text-align: left;">47.8</td>
</tr>
<tr>
<td style="text-align: left;">Reasoning</td>
<td style="text-align: left;">AIME-25</td>
<td style="text-align: left;">39.0</td>
<td style="text-align: left;">74.5</td>
<td style="text-align: left;">80.3</td>
<td style="text-align: left;">36.8</td>
<td style="text-align: left;">65.6</td>
<td style="text-align: left;">67.3</td>
<td style="text-align: left;">81.3</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">HMMT-25</td>
<td style="text-align: left;">22.8</td>
<td style="text-align: left;">53.1</td>
<td style="text-align: left;">60.6</td>
<td style="text-align: left;">24.3</td>
<td style="text-align: left;">42.1</td>
<td style="text-align: left;">43.2</td>
<td style="text-align: left;">55.5</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">LiveBench <span>2024-11-25</span></td>
<td style="text-align: left;">50.1</td>
<td style="text-align: left;">68.4</td>
<td style="text-align: left;">69.8</td>
<td style="text-align: left;">51.1</td>
<td style="text-align: left;">63.6</td>
<td style="text-align: left;">67.1</td>
<td style="text-align: left;">71.8</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 19: <strong>Comparison among Qwen3-VL-2B (Thinking), Qwen3-VL-4B (Thinking), Qwen3-VL-8B (Thinking) and corresponding baselines.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Alignment</td>
</tr>
<tr>
<td style="text-align: left;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: left;">75.1</td>
<td style="text-align: left;">82.6</td>
<td style="text-align: left;">83.2</td>
<td style="text-align: left;">72.5</td>
<td style="text-align: left;">81.9</td>
<td style="text-align: left;">85.0</td>
<td style="text-align: left;">87.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Arena-Hard V2 <span>(winrate)</span></td>
<td style="text-align: left;">12.0</td>
<td style="text-align: left;">36.8</td>
<td style="text-align: left;">51.1</td>
<td style="text-align: left;">4.7</td>
<td style="text-align: left;">13.7</td>
<td style="text-align: left;">29.1</td>
<td style="text-align: left;">34.9</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: left;">55.6</td>
<td style="text-align: left;">76.1</td>
<td style="text-align: left;">82.4</td>
<td style="text-align: left;">50.6</td>
<td style="text-align: left;">61.1</td>
<td style="text-align: left;">78.5</td>
<td style="text-align: left;">75.6</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: left;">77.9</td>
<td style="text-align: left;">84.0</td>
<td style="text-align: left;">85.5</td>
<td style="text-align: left;">68.9</td>
<td style="text-align: left;">73.5</td>
<td style="text-align: left;">75.0</td>
<td style="text-align: left;">83.3</td>
</tr>
<tr>
<td style="text-align: left;">Coding &amp; Agent</td>
<td style="text-align: left;">LiveCodeBench v6</td>
<td style="text-align: left;">29.3</td>
<td style="text-align: left;">51.3</td>
<td style="text-align: left;">58.6</td>
<td style="text-align: left;">31.3</td>
<td style="text-align: left;">48.4</td>
<td style="text-align: left;">51.0</td>
<td style="text-align: left;">55.2</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: left;">57.2</td>
<td style="text-align: left;">67.3</td>
<td style="text-align: left;">63.0</td>
<td style="text-align: left;">56.6</td>
<td style="text-align: left;">65.9</td>
<td style="text-align: left;">68.1</td>
<td style="text-align: left;">71.2</td>
</tr>
<tr>
<td style="text-align: left;">Multilingualism</td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: left;">58.9</td>
<td style="text-align: left;">73.6</td>
<td style="text-align: left;">75.1</td>
<td style="text-align: left;">51.2</td>
<td style="text-align: left;">66.3</td>
<td style="text-align: left;">71.2</td>
<td style="text-align: left;">77.3</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">MMLU-ProX</td>
<td style="text-align: left;">55.1</td>
<td style="text-align: left;">65.0</td>
<td style="text-align: left;">70.7</td>
<td style="text-align: left;">50.4</td>
<td style="text-align: left;">61.0</td>
<td style="text-align: left;">68.1</td>
<td style="text-align: left;">64.2</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: left;">53.3</td>
<td style="text-align: left;">64.6</td>
<td style="text-align: left;">69.5</td>
<td style="text-align: left;">51.8</td>
<td style="text-align: left;">61.8</td>
<td style="text-align: left;">67.8</td>
<td style="text-align: left;">64.4</td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: left;">28.0</td>
<td style="text-align: left;">44.6</td>
<td style="text-align: left;">47.5</td>
<td style="text-align: left;">25.2</td>
<td style="text-align: left;">40.0</td>
<td style="text-align: left;">42.7</td>
<td style="text-align: left;">46.2</td>
</tr>
</tbody>
</table>

## 5.12 Ablation Study

### 5.12.1 Vision Encoder

We conduct comparative experiments against the original SigLIP-2. As shown in Table 20, in zero-shot evaluation at the CLIP pretraining stage, Qwen3-ViT maintains competitive performance on standard benchmarks while achieving substantial gains on OmniBench, our in-house holistic evaluation suite designed to assess world knowledge integration under diverse and challenging conditions. Furthermore, when integrated with the same 1.7B Qwen3 language model and trained for 1.5T tokens, Qwen3-ViT consistently outperforms the SigLIP-2-based baseline across multiple key tasks and remains significantly ahead on OmniBench, demonstrating its superiority and effectiveness as a stronger visual backbone.

l\|ccccccc\|ccccc ViT & Clip Bench & VLM Bench\
& ImageNet-1K & ImageNet-V2 & ImageNet-A & ImageNet-R & ImageNet-S & ObjectNet & Omni & OCRB & AI2D & RLWDQA & InfoVQA & Omni\
SigLIP-2 & 84.2 & 78.6 & 87.0 & 96.1 & 76.2 & 79.9 & 36.9 & 77.2 & 74.1 & 58.7 & 65.3 & 50.1\
Qwen3-ViT & 84.6 & 78.8 & 87.1 & 95.7 & 74.5 & 81.0 & 45.5 & 78.7 & 76.2 & 66.1 & 67.0 & 53.0\

### 5.12.2 DeepStack

We conduct an ablation study to verify the effectiveness of the DeepStack mechanism. As demonstrated in Table 21, the model equipped with DeepStack achieved an overall performance gain across various benchmarks, strongly affirming its effectiveness. This gain is attributed to DeepStack’s ability to integrate rich visual information, which effectively boosts the capability in fine-grained visual understanding, such as on the InfoVQA and DocVQA benchmarks.

| **Method** | AVG | AI2D | OCRB | TVQA | InfoVQA | ChartQA | DocVQA | MMMU | MMStar | RLWDQA | MMB$_{EN}$ | MMB$_{CN}$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Baseline | 74.7 | 81.8 | 81.0 | 80.6 | 71.9 | 81.5 | 89.5 | 52.9 | 55.5 | 67.7 | 81.0 | 78.1 |
| DeepStack | 76.0 | 83.2 | 83.6 | 80.5 | 74.2 | 83.3 | 91.1 | 54.1 | 57.7 | 68.1 | 81.2 | 78.5 |

Table 21: **Ablation on DeepStack.** We conduct the ablation study on the DeepStack using an internal 15B-A2B LLM, with all experiments pretrained on 200 billion tokens. We directly evaluate these pretrained models on the validation sets, without any post-training.

![](images/ed32b6a1eb28619cf4b81f5f99da73c2a0c35d1357ef41c6bd457766c5601d96.webp)

Figure 3: Needle-in-a-Haystack performance heatmap for Qwen3-VL-235B-A22B-Instruct across varying video durations and needle positions. Each cell shows accuracy (%) for locating and answering questions about the inserted “needle” frame.

### 5.12.3 Needle-in-a-Haystack

To evaluate the model’s capability in processing long-context inputs, we construct a video “Needle-in-a-Haystack” evaluation on Qwen3-VL-235B-A22B-Instruct. In this task, a semantically salient “needle” frame—containing critical visual evidence—is inserted at varying temporal positions within a long video. The model is then tasked with accurately locating the target frame from the long video and answering the corresponding question. During evaluation, videos are uniformly sampled at 1 FPS, and frame resolution is dynamically adjusted to maintain a constant visual token budget.

As shown in Fig. 3, the model achieves a perfect 100% accuracy on videos up to 30 minutes in duration—corresponding to a context length of 256K tokens. Remarkably, even when extrapolating to sequences of up to 1M tokens (approximately 2 hours of video) via YaRN-based positional extension, the model retains a high accuracy of 99.5%. These results strongly demonstrate the model’s powerful long-sequence modeling capabilities.

# 6 Conclusion

In this work, we present Qwen3-VL, a state-of-the-art series of vision–language foundation models that advances the frontier of multimodal understanding and generation. By integrating high-quality multimodal data iteration and architectural innovations—such as enhanced interleaved-MRoPE, DeepStack vision-language alignment, and text-based temporal grounding—Qwen3-VL achieves unprecedented performance across a broad spectrum of multimodal benchmarks while maintaining strong pure-text capabilities. Its native support for 256K-token interleaved sequences enables robust reasoning over long, complex documents, image sequences, and videos, making it uniquely suited for real-world applications demanding high-fidelity cross-modal comprehension. The availability of both dense and Mixture-of-Experts variants ensures flexible deployment across diverse latency and quality requirements, and our post-training strategy—including non-thinking and thinking modes.

Looking forward, we envision Qwen3-VL as a foundational engine for embodied AI agents capable of seamlessly bridging the digital and physical worlds. Such agents will not only perceive and reason over rich multimodal inputs but also execute decisive, context-aware actions in dynamic environments—interacting with users, manipulating digital interfaces, and guiding robotic systems through grounded, multimodal decision-making. Future work will focus on extending Qwen3-VL’s capabilities toward interactive perception, tool-augmented reasoning, and real-time multimodal control, with the ultimate goal of enabling AI systems that learn, adapt, and collaborate alongside humans in both virtual and physical domains. Additionally, we are actively exploring unified understanding-generation architectures, leveraging visual generation capabilities to elevate overall intelligence further. By openly releasing the entire model family under the Apache 2.0 license, we aim to catalyze community-driven innovation toward the vision of truly integrated, multimodal AI agents.

# 7 Contributions and Acknowledgments

All contributors of Qwen3-VL are listed in alphabetical order by their last names.

**Core Contributors:** Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, Ke Zhu

**Contributors:** Yizhong Cao, Bei Chen, Chen Cheng, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Rongyao Fang, Tongkun Guan, Jinzheng He, Miao Hong, Songtao Jiang, Zheng Li, Xiaochuan Li, Junrong Lin, Yuqiong Liu, Yantao Liu, Na Ni, Xinyao Niu, Yatian Pang, Zihan Qiu, Tianhao Shen, Tianyi Tang, Yu Wan, Jinxi Wei, Chenfei Wu, Buxiao Wu, Xiao Xu, Mingfeng Xue, Ming Yan, Yuhuan Yang, Jiaxi Yang, Kexin Yang, Le Yu, Hao Yu, Jianke Zhang, Jianwei Zhang, Yichang Zhang, Zhenru Zhang, Siqi Zhang, Peiyang Zhang, Beichen Zhang, Hongbo Zhao, Xianwei Zhuang

**Acknowledgments:** We gratefully acknowledge the unwavering support provided by the teams led by Zulong Chen, Bing Deng, Feiyu Gao, Guanjun Jiang, Yue Liu, Hangdi Xing and Daijun Yu.

## References

[1] Angelika Romanou, Negar Foroutan, Anna Sotnikova, Zeming Chen, Sree Harsha Nelaturu, Shivalika Singh, Rishabh Maheshwary, Micol Altomare, Mohamed A. Haggag, Imanol Schlag, et al. evaluating multilingual language understanding with regional knowledge. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*. OpenReview.net, 2025.

[2] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. , abs/2311.07911, 2023.

[3] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. A graduate-level google-proof q&a benchmark. , abs/2311.12022, 2023.

[4] Samuel J. Paech. Eq-bench: An emotional intelligence benchmark for large language models. , abs/2312.06281, 2023.

[5] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. , abs/2403.07974, 2024.

[6] Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, Xiaotang Du, Mohammad Reza Ghasemi Madani, Claire Barale, Robert McHardy, Joshua Harris, Jean Kaddour, Emile van Krieken, and Pasquale Minervini. Are we done with mmlu? , abs/2406.04127, 2024.

[7] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. , abs/2406.11939, 2024.

[8] Colin White, Samuel Dooley, Manley Roberts, Arka Pal, Benjamin Feuer, Siddhartha Jain, Ravid Shwartz-Ziv, Neel Jain, et al. Livebench: A challenging, contamination-free LLM benchmark. , abs/2406.19314, 2024.

[9] Yun He, Di Jin, Chaoqi Wang, Chloe Bi, Karishma Mandyam, Hejia Zhang, Chen Zhu, Ning Li, Tengyu Xu, Hongjiang Lv, Shruti Bhosale, Chenguang Zhu, Karthik Abinav Sankararaman, Eryk Helenowski, Melanie Kambadur, Aditya Tayade, Hao Ma, Han Fang, and Sinong Wang. Multi-if: Benchmarking llms on multi-turn and multilingual instructions following. , abs/2410.15553, 2024.

[10] M-A-P Team. Supergpqa: Scaling LLM evaluation across 285 graduate disciplines. , abs/2502.14739, 2025.

[11] Yuning Wu, Jiahao Mei, Ming Yan, Chenliang Li, Shaopeng Lai, Yuran Ren, Zijia Wang, Ji Zhang, Mengyue Wu, Qin Jin, and Fei Huang. Writingbench: A comprehensive benchmark for generative writing. , abs/2503.05244, 2025.

[12] Yiming Wang, Pei Zhang, Jialong Tang, Haoran Wei, Baosong Yang, Rui Wang, Chenshu Sun, Feitong Sun, Jiran Zhang, Junxuan Wu, Qiqian Cang, Yichang Zhang, Fei Huang, Junyang Lin, et al. Polymath: Evaluating mathematical reasoning in multilingual contexts. , abs/2504.18428, 2025.

[13] Zhexu Wang, Yiping Liu, Yejie Wang, Wenyang He, Bofei Gao, Muxi Diao, Yanxu Chen, Kelin Fu, Flood Sung, Zhilin Yang, Tianyu Liu, and Weiran Xu. Ojbench: A competition level code benchmark for large language models. , abs/2506.16395, 2025.

[14] Aniruddha Kembhavi, Michael Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. , abs/1603.07396, 2016.

[15] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12), December 2024.

[16] Yuan Liu, Haodong Duan, Bo Li Yuanhan Zhang, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, Kai Chen, and Dahua Lin. Mmbench: Is your multi-modal model an all-around player? , 2023.

[17] Minesh Mathew, Viraj Bagal, Rubèn Pérez Tito, Dimosthenis Karatzas, Ernest Valveny, and C.V. Jawahar. Infographicvqa. , pages 2582–2591, 2021.

[18] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. , 2024.

[19] Penghao Wu and Saining Xie. V\*: Guided visual search as a core mechanism in multimodal llms. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 13084–13094, June 2024.

[20] AIME. Aime problems and solutions, 2025.

[21] Gilad Baruch, Zhuoyuan Chen, Afshin Dehghan, Tal Dimry, Yuri Feigin, Peter Fu, Thomas Gebauer, Brandon Joffe, Daniel Kurz, Arik Schwartz, et al. Arkitscenes: A diverse real-world dataset for 3d indoor scene understanding using mobile rgb-d data. , 2021.

[22] Garrick Brazil, Abhinav Kumar, Julian Straub, Nikhila Ravi, Justin Johnson, and Georgia Gkioxari. Omni3d: A large benchmark and model for 3d object detection in the wild. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 13154–13164, 2023.

[23] Shimin Chen, Xiaohan Lan, Yitian Yuan, Zequn Jie, and Lin Ma. Timemarker: A versatile video-llm for long and short video understanding with superior temporal localization ability. , 2024.

[24] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? , 2024.

[25] Yitong Chen, Lingchen Meng, Wujian Peng, Zuxuan Wu, and Yu-Gang Jiang. Comp: Continual multimodal pre-training for vision foundation models. , 2025.

[26] Kanzhi Cheng, Qiushi Sun, Yougang Chu, Fangzhi Xu, Yantao Li, Jianbing Zhang, and Zhiyong Wu. Seeclick: Harnessing gui grounding for advanced visual gui agents. , 2024.

[27] Xianfu Cheng, Wei Zhang, Shiwei Zhang, Jian Yang, Xiangyuan Guan, Xianjie Wu, Xiang Li, Ge Zhang, Jiaheng Liu, Yuying Mai, et al. Simplevqa: Multimodal factuality evaluation for multimodal large language models. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 4637–4646, 2025.

[28] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[29] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art multimodal models. , 2024.

[30] Shizhe Diao, Yu Yang, Yonggan Fu, Xin Dong, Dan Su, Markus Kliegl, Zijia Chen, Peter Belcak, Yoshi Suhara, Hongxu Yin, et al. Climb: Clustering-based iterative data mixture bootstrapping for language model pre-training. , 2025.

[31] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In *WACV*, 2021.

[32] Matthijs Douze, Alexandr Guzhva, Chengqi Deng, Jeff Johnson, Gergely Szilvasy, Pierre-Emmanuel Mazaré, Maria Lomeli, Lucas Hosseini, and Hervé Jégou. The faiss library. .

[33] Mengfei Du, Binhao Wu, Zejun Li, Xuanjing Huang, and Zhongyu Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. , 2024.

[34] Chengqi Duan, Kaiyue Sun, Rongyao Fang, Manyuan Zhang, Yan Feng, Ying Luo, Yufang Liu, Ke Wang, Peng Pei, Xunliang Cai, et al. Codeplot-cot: Mathematical visual reasoning by thinking with code-driven images. , 2025.

[35] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In *European Conference on Computer Vision*, pages 148–166. Springer, 2024.

[36] Ling Fu, Biao Yang, Zhebin Kuang, Jiajun Song, Yuzhe Li, Linghao Zhu, Qidi Luo, Xinyu Wang, Hao Lu, Mingxin Huang, Zhang Li, Guozhi Tang, Bin Shan, Chunhui Lin, Qi Liu, Binghong Wu, Hao Feng, Hao Liu, Can Huang, Jingqun Tang, Wei Chen, Lianwen Jin, Yuliang Liu, and Xiang Bai. Ocrbench v2: An improved benchmark for evaluating large multimodal models on visual text localization and reasoning, 2024.

[37] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. , 2024.

[38] Jiyang Gao, Chen Sun, Zhenheng Yang, and Ram Nevatia. Tall: Temporal activity localization via language query. In *Proceedings of the IEEE international conference on computer vision*, pages 5267–5275, 2017.

[39] OpenAI. Gpt-5 system card, 2025.

[40] Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Chun yue Li, Jianwei Yang, Hang Su, Jun-Juan Zhu, and Lei Zhang. Grounding dino: Marrying dino with grounded pre-training for open-set object detection. , 2023.

[41] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. Hallusionbench: An advanced diagnostic suite for entangled language hallucination & visual illusion in large vision-language models, 2023.

[42] HMMT. Hmmt 2025. <https://www.hmmt.org>, 2025.

[43] Wenbin Wang, Liang Ding, Minyan Zeng, Xiabin Zhou, Li Shen, Yong Luo, and Dacheng Tao. Divide, conquer and combine: A training-free framework for high-resolution image perception in multimodal large language models. , 2024.

[44] Kairui Hu, Penghao Wu, Fanyi Pu, Wang Xiao, Yuanhan Zhang, Xiang Yue, Bo Li, and Ziwei Liu. Video-mmmu: Evaluating knowledge acquisition from multi-discipline professional videos. , 2025.

[45] Jie Huang, Xuejing Liu, Sibo Song, Ruibing Hou, Hong Chang, Junyang Lin, and Shuai Bai. Revisiting multimodal positional encoding in vision-language models, 2025.

[46] Bowen Jin, Hansi Zeng, Zhenrui Yue, Jinsung Yoon, Sercan Arik, Dong Wang, Hamed Zamani, and Jiawei Han. Search-r1: Training llms to reason and leverage search engines with reinforcement learning. , 2025.

[47] Jeff Johnson, Matthijs Douze, and Hervé Jégou. Billion-scale similarity search with GPUs. , 7(3):535–547, 2019.

[48] Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset, Shahab Kamali, Stefan Popov, Matteo Malloci, Alexander Kolesnikov, et al. The open images dataset v4: Unified image classification, object detection, and visual relationship detection at scale. , pages 1956–1981, 2020.

[49] Xin Lai, Junyi Li, Wei Li, Tao Liu, Tianjian Li, and Hengshuang Zhao. Mini-o3: Scaling up reasoning patterns and interaction turns for visual search. , 2025.

[50] Hugo Laurençon, Lucile Saulnier, Léo Tronchon, Stas Bekman, Amanpreet Singh, Anton Lozhkov, Thomas Wang, Siddharth Karamcheti, Alexander Rush, Douwe Kiela, et al. Obelics: An open web-scale filtered dataset of interleaved image-text documents. , 36:71683–71702, 2023.

[51] Liunian Harold Li, Pengchuan Zhang, Haotian Zhang, Jianwei Yang, Chunyuan Li, Yiwu Zhong, Lijuan Wang, Lu Yuan, Lei Zhang, Jenq-Neng Hwang, et al. Grounded language-image pre-training. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 10965–10975, 2022.

[52] Kaixin Li, Yuchen Tian, Qisheng Hu, Ziyang Luo, Zhiyong Huang, and Jing Ma. Mmcode: Benchmarking multimodal large language models for code generation with visually rich programming problems. In *Findings of the Association for Computational Linguistics: EMNLP 2024*, pages 736–783, 2024.

[53] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In *CVPR*, 2024.

[54] Qingyun Li, Zhe Chen, Weiyun Wang, Wenhai Wang, Shenglong Ye, Zhenjiang Jin, Guanzhou Chen, Yinan He, Zhangwei Gao, Erfei Cui, et al. Omnicorpus: An unified multimodal corpus of 10 billion-level images interleaved with text. , 2024.

[55] Jinke Li, Jiarui Yu, Chenxing Wei, Hande Dong, Qiang Lin, Liangjing Yang, Zhicai Wang, and Yanbin Hao. Unisvg: A unified dataset for vector graphic understanding and generation with multimodal large language models. In *Proceedings of the 33rd ACM International Conference on Multimedia*, pages 13156–13163, 2025.

[56] Kaixin Li et al. Iconstack, 2025.

[57] Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C Lawrence Zitnick. Microsoft coco: Common objects in context. In *ECCV*, 2014.

[58] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. , 2023.

[59] Dunjie Lu, Yiheng Xu, Junli Wang, Haoyuan Wu, Xinyuan Wang, Zekun Wang, Junlin Yang, Hongjin Su, Jixuan Chen, Junda Chen, Yuchen Mao, Jingren Zhou, Junyang Lin, Binyuan Hui, and Tao Yu. Videoagenttrek: Computer use pretraining from unlabeled videos, 2025.

[60] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, et al. Mmlongbench-doc: Benchmarking long-context document understanding with visualizations. , 37:95963–96010, 2024.

[61] Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. , 2022.

[62] Lingchen Meng, Jianwei Yang, Rui Tian, Xiyang Dai, Zuxuan Wu, Jianfeng Gao, and Yu-Gang Jiang. Deepstack: Deeply stacking visual tokens is surprisingly simple and effective for lmms. In *Advances in Neural Information Processing Systems*, volume 37, pages 23464–23487, 2024.

[63] Yusu Qian, Hanrong Ye, Jean-Philippe Fauconnier, Peter Grasch, Yinfei Yang, and Zhe Gan. Mia-bench: Towards better instruction following evaluation of multimodal llms. , 2024.

[64] Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, Baptiste Bout, Devendra Chaplot, Jessica Chudnovsky, Diogo Costa, Baudouin De Monicault, Saurabh Garg, Theophile Gervet, et al. Pixtral 12b. , 2024.

[65] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, et al. : A more robust and challenging multi-task language understanding benchmark. , abs/2406.01574, 2024.

[66] Anthropic. Claude opus 4.1, 2025.

[67] Tianbao Xie, Mengqi Yuan, Danyang Zhang, Xinzhuang Xiong, Zhennan Shen, Zilong Zhou, Xinyuan Wang, Yanxu Chen, Jiaqi Deng, Junda Chen, Bowen Wang, Haoyuan Wu, Jixuan Chen, Junli Wang, Dunjie Lu, Hao Hu, and Tao Yu. Introducing osworld-verified. , July 2025.

[68] Linke Ouyang, Yuan Qu, Hongbin Zhou, Jiawei Zhu, Rui Zhang, Qunshu Lin, Bin Wang, Zhiyuan Zhao, Man Jiang, Xiaomeng Zhao, Jin Shi, Fan Wu, Pei Chu, Minghao Liu, Zhenxiang Li, Chao Xu, Bo Zhang, Botian Shi, Zhongying Tu, and Conghui He. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations, 2024.

[69] Roni Paiss, Ariel Ephrat, Omer Tov, Shiran Zada, Inbar Mosseri, Michal Irani, and Tali Dekel. Teaching clip to count to ten. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 3170–3180, 2023.

[70] Shishir G. Patil, Huanzhi Mao, Charlie Cheng-Jie Ji, Fanjia Yan, Vishnu Suresh, Ion Stoica, and Joseph E. Gonzalez. The berkeley function calling leaderboard (bfcl): From tool use to agentic evaluation of large language models. In *Advances in Neural Information Processing Systems*, 2024.

[71] Runqi Qiao, Qiuna Tan, Guanting Dong, Minhui Wu, Chong Sun, Xiaoshuai Song, Zhuoma GongQue, Shanglin Lei, Zhe Wei, Miaoxuan Zhang, et al. We-math: Does your large multimodal model achieve human-like mathematical reasoning? , 2024.

[72] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report, 2025.

[73] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, et al. Qwen3 technical report, 2025.

[74] Pooyan Rahmanzadehgervi, Logan Bolton, Mohammad Reza Taesiri, and Anh Totti Nguyen. Vision language models are blind: Failing to translate detailed visual features into words, 2025.

[75] Christopher Rawles, Sarah Clinckemaillie, Yifan Chang, Jonathan Waltz, Gabrielle Lau, Marybeth Fair, Alice Li, William Bishop, Wei Li, Folawiyo Campbell-Ajala, et al. Androidworld: A dynamic benchmarking environment for autonomous agents. , 2024.

[76] xAI. Realworldqa: A benchmark for real-world spatial understanding. <https://huggingface.co/datasets/xai-org/RealworldQA>, 2024. Accessed: 2025-04-26.

[77] Sahar Kazemzadeh, Vicente Ordonez, Mark Matten, and Tamara Berg. Referitgame: Referring to objects in photographs of natural scenes. In *EMNLP*, 2014.

[78] Junhua Mao, Jonathan Huang, Alexander Toshev, Oana Camburu, Alan L Yuille, and Kevin Murphy. Generation and comprehension of unambiguous object descriptions. In *CVPR*, 2016.

[79] Mike Roberts, Jason Ramapuram, Anurag Ranjan, Atulit Kumar, Miguel Angel Bautista, Nathan Paczan, Russ Webb, and Joshua M Susskind. Hypersim: A photorealistic synthetic dataset for holistic indoor scene understanding. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 10912–10922, 2021.

[80] Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, Florian Langer, et al. Zerobench: An impossible visual benchmark for contemporary large multimodal models, 2025.

[81] Chang Gao, Chujie Zheng, Xiong-Hui Chen, Kai Dang, Shixuan Liu, Bowen Yu, An Yang, Shuai Bai, Jingren Zhou, and Junyang Lin. Soft adaptive policy optimization. , 2025.

[82] Kaixin Li, Ziyang Meng, Hongzhan Lin, Ziyang Luo, Yuchen Tian, Jing Ma, Zhiyong Huang, and Tat-Seng Chua. Screenspot-pro: Gui grounding for professional high-resolution computer use, 2025. Preprint.

[83] Shuai Shao, Zeming Li, Tianyuan Zhang, Chao Peng, Gang Yu, Xiangyu Zhang, Jing Li, and Jian Sun. Objects365: A large-scale, high-quality dataset for object detection. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 8430–8439, 2019.

[84] Chenglei Si, Yanzhe Zhang, Ryan Li, Zhengyuan Yang, Ruibo Liu, and Diyi Yang. Design2code: Benchmarking multimodal code generation for automated front-end engineering. In *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, pages 3956–3974, 2025.

[85] Shuran Song, Samuel P Lichtenberg, and Jianxiong Xiao. Sun rgb-d: A rgb-d scene understanding benchmark suite. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 567–576, 2015.

[86] Chan Hee Song, Valts Blukis, Jonathan Tremblay, Stephen Tyree, Yu Su, and Stan Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15768–15780, 2025.

[87] Yueqi Song, Tianyue Ou, Yibo Kong, Zecheng Li, Graham Neubig, and Xiang Yue. Visualpuzzles: Decoupling multimodal reasoning evaluation from domain knowledge. , 2025.

[88] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. , 2025.

[89] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. , 2025.

[90] Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, Alexis Chevalier, Sanjeev Arora, and Danqi Chen. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. , 2024.

[91] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Xiaotao Gu, Shiyu Huang, Bin Xu, Yuxiao Dong, et al. Lvbench: An extreme long video understanding benchmark. , 2024.

[92] Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Houxing Ren, Aojun Zhou, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. , 37:95095–95169, 2024.

[93] Fei Wang, Xingyu Fu, James Y Huang, Zekun Li, Qin Liu, Xiaogeng Liu, Mingyu Derek Ma, Nan Xu, Wenxuan Zhou, Kai Zhang, et al. Muirbench: A comprehensive benchmark for robust multi-image understanding. , 2024.

[94] Xinyuan Wang, Bowen Wang, Dunjie Lu, Junlin Yang, Tianbao Xie, Junli Wang, Jiaqi Deng, Xiaole Guo, Yiheng Xu, Chen Henry Wu, et al. Opencua: Open foundations for computer-use agents. , 2025.

[95] Alexander Wettig, Kyle Lo, Sewon Min, Hannaneh Hajishirzi, Danqi Chen, and Luca Soldaini. Organize the web: Constructing domains enhances pre-training data curation. , 2025.

[96] Jinming Wu, Zihao Deng, Wei Li, Yiding Liu, Bo You, Bo Li, Zejun Ma, and Ziwei Liu. Mmsearch-r1: Incentivizing lmms to search. , 2025.

[97] Yijia Xiao, Edward Sun, Tianyu Liu, and Wei Wang. Logicvista: Multimodal llm logical reasoning benchmark in visual contexts. , 2024.

[98] Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, et al. Osworld: Benchmarking multimodal agents for open-ended tasks in real computer environments. , 37:52040–52094, 2025.

[99] Tianbao Xie, Jiaqi Deng, Xiaochuan Li, Junlin Yang, Haoyuan Wu, Jixuan Chen, Wenjing Hu, Xinyuan Wang, Yuhui Xu, Zekun Wang, Yiheng Xu, Junli Wang, Doyen Sahoo, Tao Yu, and Caiming Xiong. Scaling computer-use grounding via user interface decomposition and synthesis, 2025.

[100] Weiye Xu, Jiahao Wang, Weiyun Wang, Zhe Chen, Wengang Zhou, Aijun Yang, Lewei Lu, Houqiang Li, Xiaohua Wang, Xizhou Zhu, et al. Visulogic: A benchmark for evaluating visual reasoning in multi-modal large language models, 2025.

[101] Zhibo Yang, Jun Tang, Zhaohai Li, Pengfei Wang, Jianqiang Wan, Humen Zhong, Xuejing Liu, Mingkun Yang, Peng Wang, Shuai Bai, LianWen Jin, and Junyang Lin. Cc-ocr: A comprehensive and challenging ocr benchmark for evaluating large multimodal models in literacy, 2024.

[102] Cheng Yang, Chufan Shi, Yaxin Liu, Bo Shui, Junjie Wang, Mohan Jing, Linran Xu, Xinyu Zhu, Siheng Li, Yuxiang Zhang, et al. Chartmimic: Evaluating lmm’s cross-modal reasoning capability via chart-to-code generation. , 2024.

[103] Jihan Yang, Shusheng Yang, Anjali W Gupta, Rilyn Han, Li Fei-Fei, and Saining Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 10632–10643, 2025.

[104] Jiabo Ye, Xi Zhang, Haiyang Xu, Haowei Liu, Junyang Wang, Zhaoqing Zhu, Ziwei Zheng, et al. Mobile-agent-v3: Fundamental agents for gui automation. , 2025.

[105] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 9556–9567, 2024.

[106] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. , 2024.

[107] Renrui Zhang, Dongzhi Jiang, Yichi Zhang, Haokun Lin, Ziyu Guo, Pengshuo Qiu, Aojun Zhou, Pan Lu, Kai-Wei Chang, Yu Qiao, et al. Mathverse: Does your multi-modal llm truly see the diagrams in visual math problems? In *European Conference on Computer Vision*, pages 169–186. Springer, 2024.

[108] Yilun Zhao, Lujing Xie, Haowei Zhang, Guo Gan, Yitao Long, Zhiyuan Hu, Tongyan Hu, Weiyuan Chen, Chuhan Li, Junyang Song, Zhijian Xu, Chengye Wang, et al. Mmvu: Measuring expert-level multi-discipline video understanding, 2025.

[109] Ziwei Zheng, Michael Yang, Jack Hong, Chenxiao Zhao, Guohai Xu, Le Yang, Chao Shen, and Xing Yu. Deepeyes: Incentivizing" thinking with images" via reinforcement learning. , 2025.

[110] Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Shitao Xiao, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. Mlvu: A comprehensive benchmark for multi-task long video understanding. , 2024.

[111] Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. , 2025.

[112] Wanrong Zhu, Jack Hessel, Anas Awadalla, Samir Yitzhak Gadre, Jesse Dodge, Alex Fang, Youngjae Yu, Ludwig Schmidt, William Yang Wang, and Yejin Choi. Multimodal c4: An open, billion-scale corpus of images interleaved with text. , 36:8958–8974, 2023.

[113] Chengke Zou, Xingang Guo, Rui Yang, Junyu Zhang, Bin Hu, and Huan Zhang. Dynamath: A dynamic visual benchmark for evaluating mathematical reasoning robustness of vision language models. , 2024.

# A Benchmarks

We evaluate Qwen3-VL on a wide range of public benchmarks across distinct capabilities: multimodal reasoning, general visual question answering, subjective experience & instruction following, document understanding (including OCR), 2D/3D visual grounding and counting, spatial reasoning, video understanding, GUI agent, and Text-Centric tasks. Below, we provide a detailed list of all the benchmarks used.

- **Multimodal Reasoning:** We evaluate the models on 12 benchmarks spanning a diverse range of domains—from mathematics and STEM to visual reasoning and puzzle-solving tasks: MMMU \[105\], MMMU-Pro \[106\], MathVision \[92\], MathVision-Wild<sub>photo</sub>, MathVista \[58\], We-Math \[71\], MathVerse \[107\], DynaMath \[113\], Math-VR \[34\], LogicVista \[97\], VisualPuzzles \[87\], VLM are Blind \[74\], ZeroBench (Main/Subtasks) \[80\], and VisuLogic \[100\].

- **General Visual Question Answering:** We evaluate the models on 4 General VQA benchmarks: MMBench-V1.1 \[16\], RealWorldQA \[76\], MMStar \[24\], and SimpleVQA \[27\].

- **Subjective Experience and Instruction Following:** We evaluate the model on 3 benchmarks, across subject experience and complex instruction following: HallusionBench \[41\], MM-MT-Bench \[64\], and MIA-Bench \[63\].

- **Document Understanding:** We perform comprehensive evaluation on OCR and document understanding ability of Qwen3-VL series across a diverse range OCR related benchmarks: DocVQA \[31\], InfoVQA \[17\], AI2D \[14\], ChartQA \[61\], OCRBench \[15\], OCRBench_v2 \[36\], CC-OCR \[101\], OmniDocBench \[68\], CharXiv \[90\], and MMLongBench-Doc \[60\].

- **2D/3D Grounding and Spatial Understanding:** We evaluate the models on 11 benchmarks include 2D grounding, 3D grounding and spatial understanding: RefCOCO/+/g \[77, 78\], ODinW-13 \[51\], CountBench \[69\], ARKitScenes \[21\], Hypersim \[79\], SUN RGB-D \[85\], ERQA \[88\], VSIBench \[103\], EmbSpatial \[33\],RefSpatial \[111\], and RoboSpatialHome \[86\].

- **Video Understanding:** We use seven benchmarks to evaluate the model’s video understanding capabilities: VideoMME \[37\], MVBench \[53\], VideoMMMU \[44\], MMVU \[108\], LVBench \[91\], MLVU \[110\], Charades-STA \[38\].

- **Coding:** We evaluate the model’s multi-modal coding capabilities, particularly in front-end reconstruction and SVG generation, using the Design2Code \[84\], ChartMimic \[102\], and UniSVG \[55\] benchmarks.

- **GUI Agent:** We evaluate GUI agent capabilities using benchmarks that test both perception and decision-making. For perception, we use ScreenSpot \[26\], ScreenSpot Pro \[82\], and OSWorldG \[99\] to measure GUI grounding and understanding of interface layouts across devices. For decision-making, we use AndroidWorld \[75\] and OSWorld \[98, 67\] to evaluate interactive control, planning, and execution within real or simulated operating environments.

- **Text-Centric Tasks:** We evaluate the models on a wide range of text-centric datasets. (1) **Knowledge:** MMLU-Pro \[65\], MMLU-Redux \[6\], GPQA \[3\], SuperGPQA \[10\], (2) **Reasoning:** AIME-25 \[20\], HMMT-25 \[42\], LiveBench (2024-11-25) \[8\], (3) **Code:** LiveCodeBench v6 \[5\], CFEval, OJBench \[13\], (4) **Alignment Tasks:** IFEval \[2\], Arena-Hard v2 \[7\] , Creative Writing v3 \[4\], WritingBench \[11\], (5) **Agent:** BFCL-v3 \[70\], TAU2-Retail, TAU2-Airline, TAU2-Telecom, (6) **Multilingual:** MultiIF \[9\], MMLU-ProX, INCLUDE \[1\], PolyMATH \[12\].

# B Evaluation Prompts

To ensure reproducibility and facilitate future research, we provide here the complete set of prompts used to evaluate our model across all benchmarks. These prompts were consistently applied during inference to maintain fairness and comparability.

## B.1 STEM & Puzzle

\<image\>

Question: {question}

Options:

{options}

Please select the correct answer from the options above.

\<image\>

{question}

{options}

Please select the correct answer from the options.

\<image\>

Identify the problem and solve it. Think step by step before answering.

\<image\>

{question}

\<image\>

Now, we require you to solve a multiple-choice math question. Please briefly describe your thought process and provide the final answer(option).

Question: {question}

Option: {options}

Regarding the format, please answer following the template below, and be sure to include two \<\> symbols:

\<Thought process\>: \<\<your thought process\>\> \<Answer\>: \<\<your option\>\>

\<image\>

{question}

Let’s think step by step and give the final answer in curly braces, like this: {final answer}

\<image\>

\## Question

{question}

\## Answer Instruction: Please provide an answer to the question outlined above. Your response should adhere to the following JSON format, which includes two keys: ’solution’ and ’short answer’. The ’solution’ key can contain detailed steps needed to solve the question, and the ’short answer’ key should provide a concise response.

Example of expected JSON response format:

{

"solution": "\[Detailed step-by-step explanation\]",

"short answer": "\[Concise Answer\]"

}

\<image\>

Question: {question}

\<image\>

{question}

Solve the complex visual logical reasoning problem through step-by-step reasoning. Think about the reasoning process first and answer the question following this format: Answer://boxed{\$LETTER}

\<image\>

Question: {question}

Options:

{options}

Answer the question with the option’s letter from the given choices directly.

\<image\>

Question: {question}

Options:

{options}

Solve the multiple-choice question and then answer with the option letter from the given choices. The last line of your response should be of the following format: ’Answer: \$LETTER’ (without quotes), where LETTER is one of the options. Think step by step before answering.

## B.2 GeneralVQA

\<image\>

Question: {question}

Options:

{options}

Please select the correct answer from the options above.

\<image\>

{question}

## B.3 Alignment

\<image\>

{question}

## B.4 Document-Understanding

\<image_1\>

\<image_2\>

...

\<image_n\>

{question}

\<image\>

{question}

Answer the question using a single word or phrase.

\<image\>

Question: {question}

Options:

{options}

Please select the correct answer from the options above.

\<image\>

{question}

\<image\>

You are an AI assistant specialized in converting PDF images to Markdown format. Please follow these instructions for the conversion:

1\. Text Processing: - Accurately recognize all text content in the PDF image without guessing or inferring. - Convert the recognized text into Markdown format. - Maintain the original document structure, including headings, paragraphs, lists, etc.

```text
2. Mathematical Formula Processing:
- Convert all mathematical formulas to LaTeX format.
- Enclose inline formulas with \( \). For example: This is an inline formula \( E = mc^2 \)
- Enclose block formulas with \[ \]. For example: \[ \frac{-b \pm \sqrt{b^2 - 4ac}}{2a} \]
```

3\. Table Processing: - Convert tables to HTML format. - Wrap the entire table with \<table\> and \</table\>.

4\. Figure Handling: - Ignore figures in the PDF image. Do not attempt to describe or convert images.

5\. Output Format: - Ensure the output Markdown document has a clear structure with appropriate line breaks between elements. - For complex layouts, try to maintain the original document’s structure and format as closely as possible.

Please strictly follow these guidelines to ensure accuracy and consistency in the conversion. Your task is to accurately convert the content of the PDF image into Markdown format without adding any extra explanations or comments.

## B.5 2D/3D Grounding

\<image\>

Locate every object that matches the description "{ref_sentence}" in the image. Report bbox coordinates in JSON format.

\<image\>

Question: {question}

Options:

{options}

Please select the correct answer from the options above.

\<image\>

Locate every instance that belongs to the following categories: {́obj_names}.́ Report bbox coordinates in JSON format.

\<image\>

Locate the {class_name } in the provided image and output their positions and dimensions using 3D bounding boxes. The results must be in the JSON format: `[``"bbox_3d":[x_center, y_center, z_center, x_size, y_size, z_size, roll, pitch, yaw],"label":"category"``]`.

## B.6 Embodied/Spatial Understanding

\<image_1\>

\<image_2\>

...

\<image_n\>

{question}

**multiple-choice:**

    <video>
    These are frames of a video.
    {question}
    Options:
    {options}
    Answer with the option's letter from the given choices directly.

**open-ended:**

    <video>
    These are frames of a video.
    {question}
    Please answer the question using a single word or phrase.

\<image\>

{question}

\<image\>

Locate {object_name} in this image. Output the point coordinates in JSON format.

For example:

```
[
    {"point_2d": [x, y], "label": "point_1"}
]
```

\<image\>

{question} Output the point coordinates in JSON format.

For example:

```
[
    {"point_2d": [x, y], "label": "point_1"}
]
```

## B.7 Multi-Image

\<image\>

Question: {question}

Options:

{options}

Please select the correct answer from the options above.

\<image_1\>

\<text_1\>

\<image_2\>

\<text_2\>

...

\<image_n\>

\<text_n\>

Answer with the option’s letter from the given choices directly.

## B.8 Video Understanding

\<video\>

Select the best answer to the following multiple-choice question based on the video.

Respond with only the letter (A, B, C, or D) of the correct option.

Question: {question} Possible answer choices:

{options}

The best answer is:

\<video\>

Select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C, or D) of the correct option.

Question: {question}

{options}

Please reason step-by-step, identify relevant visual content, analyze key timestamps and clues, and then provide the final answer.

\<video\>

Give you a textual query: {query_text}

When does the described content occur in the video?

Please return the timestamp in seconds.

**Perception & Comprehension:**

    <video>
    {question}
    {options}
    Please ignore the Quiz question in last frame of the video.

**Adaptation-multiple-choice:**

    <video>
    <image>
    You should watch and learn the video content. Then apply what you learned to answer the 
    following multi-choice question. The image for this question is at the end of the video.
    {question}
    {options}

**Adaptation-open-ended:**

    <video>
    <image>
    You should watch and learn the video content. Then apply what you learned to answer the 
    following open-ended question. The image for this question is at the end of the video.
    {question}

**multiple-choice:**

```
<video>
{question}
{options}
Visual Information: processed video
Answer the given multiple-choice question step by step. Begin by explaining your reasoning process clearly. Conclude by stating the final answer using the following format: "Therefore, the final answer is: $LETTER" (without quotes), where $LETTER is one of the options. Think step by step before answering.
```

**open-ended:**

```
<video>
{question}
Visual Information: processed video
Answer the given question step by step. Begin by explaining your reasoning process clearly. 
Conclude by stating the final answer using the following format: "Therefore, the final answer is: "Answer: $ANSWER" (without quotes), where $ANSWER is the final answer of the question. Think step by step before answering.
```

## B.9 Perception with Tool

Your role is that of a research assistant specializing in visual information. Answer questions about images by looking at them closely and then using research tools. Please follow this structured thinking process and show your work.

Start an iterative loop for each question:

\- \*\*First, look closely:\*\* Begin with a detailed description of the image, paying attention to the user’s question. List what you can tell just by looking, and what you’ll need to look up.

\- \*\*Next, find information:\*\* Use a tool to research the things you need to find out.

\- \*\*Then, review the findings:\*\* Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user’s question.

\#Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within `<tools>``</tools>` XML tags: `<tools>`

`{` `"type":"function",` `"function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"]`}}}

`</tools>`

For each function call, return a JSON object with function name and arguments within `<tool_call>``</tool_call>` XML tags: `<tool_call>`\
`{{"name": <function-name>, "arguments": <args-json-object>}}`\
`</tool_call>`

\<image\>

{question}

Your role is that of a research assistant specializing in visual information. Answer questions about images by looking at them closely and then using research tools. Please follow this structured thinking process and show your work.

Start an iterative loop for each question:

\- \*\*First, look closely:\*\* Begin with a detailed description of the image, paying attention to the user’s question. List what you can tell just by looking, and what you’ll need to look up.

\- \*\*Next, find information:\*\* Use a tool to research the things you need to find out.

\- \*\*Then, review the findings:\*\* Carefully analyze what the tool tells you and decide on your next action.

Continue this loop until your research is complete.

To finish, bring everything together in a clear, synthesized answer that fully responds to the user’s question.

\#Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within `<tools>``</tools>` XML tags: `<tools>`

`{` `"type":"function",` `"function": {"name": "image_zoom_in_tool", "description": "Zoom in on a specific region of an image by cropping it based on a bounding box (bbox) and an optional object label", "arguments": {"type": "object", "properties": {"bbox_2d": {"type": "array", "items": {"type": "number"}, "minItems": 4, "maxItems": 4, "description": "The bounding box of the region to zoom in, as [x1, y1, x2, y2], where (x1, y1) is the top-left corner and (x2, y2) is the bottom-right corner"}, "label": {"type": "string", "description": "The name or label of the object in the specified bounding box"}, "img_idx": {"type": "number", "description": "The index of the zoomed-in image (starting from 0)"}}, "required": ["bbox_2d", "label", "img_idx"]`}}}

`</tools>`

For each function call, return a JSON object with function name and arguments within `<tool_call>``</tool_call>` XML tags: `<tool_call>`\
`{{"name": <function-name>, "arguments": <args-json-object>}}`\
`</tool_call>`

\<image\>

{question}

{options}

## B.10 Coding

\<image\>

You are an expert web developer who specializes in HTML and CSS. A user will provide you with a screenshot of a webpage. You need to return a single HTML file that uses HTML and CSS to reproduce the given website. Include all CSS code in the HTML file itself. If it involves any images, use "rick.jpg" as the placeholder. Some images on the webpage are replaced with a blue rectangle as the placeholder, and use "rick.jpg" for those as well. Do not hallucinate any dependencies on external files. You do not need to include JavaScript scripts for dynamic interactions. Pay attention to things like size, text, position, and color of all the elements, as well as the overall layout. Respond with the content of the HTML+CSS file:

I will give you two images. The first is the reference, and the second is generated from the first via code rendering. Please rate their similarity from 0-100, where 0 means completely different and 100 means identical. Provide the score inside a LaTeX and briefly explain your reasoning.

\<reference_image\>

\<generated_image\>

## B.11 Agent

**Tools**

You may call one or more functions to assist with the user query.

You are provided with function signatures within `<tools>` … `</tools>` XML tags: `<tools>` `{` `"name":"computer_use",` `"description": "Use a mouse to interact with a computer. The screen’s resolution is <display_width_px>x <display_height_px>."` `"notes": "Click with the cursor tip centered on targets; avoid edges unless asked. Do not use other tools (type, key, scroll, left_click_drag). Only left_click and mouse_move are allowed. If you can’t find the element, terminate and report failure.",` `"parameters":{` `  "type":"object",` `  "required":["action"],` `  "properties":{` `    "action":{` `      "type":"string",` `      "enum":["mouse_move","left_click"],` `      "description":"The action to perform."` `    },` `    "coordinate":{` `      "type":"array",` `      "description":"(x, y): pixels from left/top. Required for action=mouse_move and action=left_click."` `}` `}` `}` `}`

`</tools>`

For each function call, return a JSON object with function name and arguments within `<tool_call>` … `</tool_call>` XML tags: `<tool_call>`\
`{{"name": <function-name>, "arguments": <args-json-object>}}`\
`</tool_call>`

Additionally, if you think the task is infeasible (e.g., the task is not related to the image), return: `<tool_call>`\
`{"name": "computer_use", "arguments": {"action": "terminate", "status": "failure"}}`\
`</tool_call>`

[^1]: For reproducibility of Arena-Hard v2, we report the win rates evaluated by GPT-4.1.

[^2]: For reproducibility of Creative Writing v3, we report the scores evaluated by Claude 3.7 Sonnet.
