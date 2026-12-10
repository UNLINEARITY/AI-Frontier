---
id: zai:glm-4-5v-and-glm-4-1v-thinking-towards-versatile-multimodal-reasoning-with-scalable-reinforcement-learning
title: GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning
source_url: https://arxiv.org/abs/2507.01006v6
source_sha256: afc06e894942ccbaba446c4f72e7f1d12794149d343c79dc67e2b78281a80732
arxiv_id: 2507.01006
arxiv_version: v6
arxiv_eprint_sha256: 187a3399bae3bea63bdaacc2fae470133a436c4348963c33f49a932abe57f924
arxiv_main_tex: 0_main.tex
---
# GLM-4.5V and GLM-4.1V-Thinking: Towards Versatile Multimodal Reasoning with Scalable Reinforcement Learning

GLM-V Team  \
\
Zhipu AI  &  Tsinghua University\
\
(For the complete list of authors, please refer to the Contribution section)

**Abstract**

We present GLM-4.1V-Thinking, GLM-4.5V, and GLM-4.6V, a family of vision-language models (VLMs) designed to advance general-purpose multimodal understanding and reasoning. In this report, we share our key findings in the development of the reasoning-centric training framework. We first develop a capable vision foundation model with significant potential through large-scale pre-training, which arguably sets the upper bound for the final performance. We then propose **R**einforcement **L**earning with **C**urriculum **S**ampling (**<span class="smallcaps">RLCS</span>**) to unlock the full potential of the model, leading to comprehensive capability enhancement across a diverse range of tasks, including STEM problem solving, video understanding, content recognition, coding, grounding, GUI-based agents, and long document interpretation. In a comprehensive evaluation across 42 public benchmarks, GLM-4.5V achieves state-of-the-art performance on nearly all tasks among open-source models of similar size, and demonstrates competitive or even superior results compared to closed-source models such as Gemini-2.5-Flash on challenging tasks including Coding and GUI Agents. Meanwhile, the smaller GLM-4.1V-9B-Thinking remains highly competitive—achieving superior results to the much larger Qwen2.5‑VL‑72B on 29 benchmarks. We open-source both GLM-4.1V-9B-Thinking and GLM-4.5V. We further introduce the GLM-4.6V series, open-source multimodal models with native tool use and a 128K context window. A brief overview is available at <https://z.ai/blog/glm-4.6v>. Code, models and more information are released at <https://github.com/zai-org/GLM-V>.

![](images/820f185491e412949aa21ffdf9a981d4f2a816534195b053601603eab7488735.webp)

Figure 1: (A) GLM-4.5V achieves efficient scaling based on its compact predecessor, GLM-4.1V-9B-Thinking, and compares favorably with Gemini-2.5-Flash, according to benchmark assessments. Table 2 presents full performance comparison. (B) Reinforcement learning substantially boosts the model’s performance, with gains of up to +10.6% when experimented with GLM-4.5V.

# 1 Introduction

Vision-language models (VLMs) have become a crucial cornerstone of modern intelligent systems, enabling the perception and understanding of visual information beyond text. Over the past decade, as the intelligence level of models has advanced dramatically \[20, 18, 27, 7\], the complexity of corresponding multimodal intelligence tasks has increased accordingly. From solving scientific problems \[67, 37, 38\] to developing autonomous agents \[26, 62, 49\], the demands on VLMs have far surpassed simple visual content perception \[4\], with an increasing emphasis on advanced reasoning abilities. Recently, numerous studies have shown that long-form reasoning \[1\] and scalable reinforcement learning \[47\] can significantly enhance the ability of large language models (LLMs) to solve complex problems \[30, 23\]. Several previous works have attempted to enhance the reasoning capabilities of VLMs using similar paradigms \[12, 39\], but they mainly focus on specific domains. The open-source community currently also lacks a multimodal reasoning model that consistently outperforms traditional non-thinking models of comparable parameter scale across a broad range of scenarios and tasks.

In this report, we share our key findings in the development of GLM-4.1V-Thinking, GLM-4.5V and GLM-4.6V, a family of VLMs designed to advance general-purpose multimodal reasoning. *Our training framework is structured around a unified objective: to comprehensively enhance the model’s reasoning capabilities through scalable reinforcement learning.* For pre-training, we curate a broad and diverse corpus of knowledge-intensive multimodal data to equip the model with strong foundational capabilities, including (a) massive image-text pairs with accurate factual knowledge; (b) a self-curated academic corpus with interleaved image and text; (c) annotated documents and diagrams, instructional videos, and grounding data spanning both natural and synthetic images. This foundation model serves as a high-potential multimodal reasoning base for subsequent reinforcement learning. In the supervised fine-tuning phase, we construct carefully designed, domain-specific datasets that teach the model to perform effective reasoning with a standardized format across a wide range of tasks. Finally, we introduce **R**einforcement **L**earning with **C**urriculum **S**ampling (**RLCS**) to drive large-scale, cross-domain reasoning capabilities. RLCS is a multi-domain reinforcement learning framework that combines curriculum learning with difficulty-aware sampling to improve training efficiency by selecting tasks and samples suited to the model’s current competence. Our reinforcement learning process enhances training effectiveness and stability, and systematically improves the model’s reasoning abilities through interaction and feedback across diverse domains.

To advance research in this field, we open-source GLM-4.1V-9B-Thinking (9 billion parameters) GLM-4.5V (106B-A12B: 106 billion total parameters, 12 billion activated parameters), as well as their updated versions, GLM-4.6V-Flash (9B) and GLM-4.6V (106B-A12B), both of which achieve state-of-the-art performance among models of comparable size. In a comprehensive evaluation across 42 public benchmarks, GLM-4.5V achieves state-of-the-art performance on nearly all tasks, consistently outperforming strong open-source models such as Step-3 (321B-A38B) and Qwen-2.5-VL-72B, and achieves comparable or even superior performance on 22 benchmarks relative to the closed-source Gemini-2.5-Flash. Notably, GLM-4.5V advances the state-of-the-art for open-source VLMs of comparable size by roughly 10% or more across a wide range of tasks, including general VQA (MMStar, GeoBench), STEM (MMMU Pro, MathVerse, WeMath), chart understanding (ChartQAPro, ChartMuseum), long document understanding (MMLongBench-Doc), visual grounding (TreeBench, Ref-L4-test), spatial reasoning (ERQA), GUI agents (OSWorld, AndroidWorld, WebVoyagerSom, WebQuest), VLM coding (Design2Code, Flame-React-Eval), and video understanding (VideoMMMU, LVBench, MotionBench). GLM-4.1V-9B-Thinking also demonstrates competitive or superior performance compared to much larger models such as Qwen2.5-VL-72B on 29 benchmarks. We further open-source the pre-trained base model, GLM-4.1V-9B-Base, to provide a strong foundation for all researchers to develop and extend their own models.

We summarize our key findings from the development process below and provide more detailed explanations in the following sections.

- **Multi-domain reinforcement learning demonstrates robust cross-domain generalization and mutual facilitation.** Training on one domain boosts performance in others, and joint training across domains yields even greater improvements in each. (See Section 6.3)

- **Dynamically selecting the most informative rollout problems is essential for both efficiency and performance.** Therefore, we propose strategies including Reinforcement Learning with Curriculum Sampling (RLCS) and dynamic sampling expansion via ratio-based Exponential Moving Average (EMA). (See Section 5.3)

- **A robust and precise reward system is critical for multi-domain RL.** When training a unified VLM across diverse skills, even a slight weakness in the reward signal for one capability can collapse the entire process. (See Section 5.2)

 \
In summary, our contributions are as follows:

- We present GLM-4.1V-Thinking, GLM-4.5V and GLM-4.6V, a family of VLMs developed to advance general-purpose multimodal reasoning. Notably, GLM-4.5V and GLM-4.6V natively supports both “thinking” and “non-thinking” modes, enabling flexible trade-offs between performance and efficiency. We introduce the model design and the reasoning-centric training framework, along with key insights and challenges encountered during the development process.

- We open-source GLM-4.1V-9B-Thinking, GLM-4.1V-9B-Base, GLM-4.5V, GLM-4.6V and other useful components such as domain-specific reward systems, to facilitate further research in this area. Code, models and more information are released at <https://github.com/zai-org/GLM-V>.

- Comprehensive experiments demonstrate the superiority of the proposed models: GLM-4.5V and GLM-4.1V-9B-Thinking achieve state-of-the-art performance among models of comparable size, with GLM-4.1V-9B-Thinking even surpassing much larger models on several benchmarks. Furthermore, GLM-4.5V matches or outperforms Gemini-2.5-Flash across multiple tasks.

# 2 Overview and Architecture

Figure 2 shows the shared architecture of GLM-V series (GLM-4.1V-Thinking, GLM-4.5V, and GLM-4.6V), composed of three core components: a vision encoder, an MLP adapter, and a large language model (LLM) as the decoder. We employ AIMv2-Huge \[14\] as the initialization of the vision encoder. For the LLM component, we use GLM-4-9B-0414 \[19\] for the GLM-4.1V-Thinking and GLM-4.6V-Flash model, and GLM-4.5-Air \[19\] for the GLM-4.5V and GLM-4.6V model. Within the vision encoder, we adopt a strategy similar to Qwen2-VL \[57\], replacing the original 2D convolutions with 3D convolutions. This enables temporal downsampling by a factor of two for video inputs, thereby improving model efficiency. For single-image inputs, the image is duplicated to maintain consistency.

![](images/a1439a3446c9dfa2b2a6dd561af2d7fceaeb73d2857dfccb58fd88c90367fb59.webp)

Figure 2: **The shared architecture of GLM-4.1V-Thinking, GLM-4.5V and GLM-4.6V.** The proposed model consists of three components: (1) a ViT Encoder to process and encode images and videos, (2) an MLP Projector to align visual features to textual tokens, (3) a Large Language Model as a Language Decoder to process multimodal tokens and yield token completions. Our model can perceive images and videos as their native resolutions and aspect ratios. For video inputs, additional time index tokens are inserted behind each frame to enhance the model’s temporal understanding capability.

To enable our underlying Vision Transformer (ViT) to support arbitrary image resolutions and aspect ratios, we introduce two adaptations. First, we integrate 2D-RoPE \[50\] into the ViT’s self-attention layers, enabling the model to effectively process images with extreme aspect ratios (over 200:1) or high resolutions (beyond 4K). Second, to preserve the foundational capabilities of the pre-trained ViT, we retain its original learnable absolute position embeddings. During training, these embeddings are dynamically adapted to variable-resolution inputs via bicubic interpolation. Specifically, for an input image divided into a grid of $H_p \times W_p$ patches, the integer coordinates $\mathbf{g}=(w, h)$ of each patch are first normalized to a continuous grid $\mathbf{g}_{\text{norm}}$ spanning $[-1, 1]$: $$\begin{equation}
\mathbf{g}_{\text{norm}} = (w_{\text{norm}}, h_{\text{norm}}) = 2 \cdot \left( \frac{w + 0.5}{W_p}, \frac{h + 0.5}{H_p} \right) - 1
\end{equation}$$ These normalized coordinates are then used to sample from the original position embedding table $P_{\text{orig}}$ using a bicubic interpolation function $\mathcal{I}_{\text{bicubic}}$ to generate the final adapted embedding $P_{\text{adapted}}$ for that patch: $$\begin{equation}
P_{\text{adapted}}(\mathbf{g}) = \mathcal{I}_{\text{bicubic}}(P_{\text{orig}}, \mathbf{g}_{\text{norm}})
\end{equation}$$ To further enhance spatial awareness on the language side, we extend RoPE to 3D-RoPE in the LLM. This extension provides superior spatial understanding for multimodal contexts, while preserving the original model’s text-related capabilities.

After addressing spatial adaptation, we turn to temporal modeling in video inputs. For videos, we insert a time index token after each frame token, where the time index is implemented by encoding each frame’s timestamp as a string. Unlike multi-image inputs, video frames form a temporally coherent sequence. This design explicitly informs the model of the real-world timestamps and temporal distances between frames, thereby boosting its temporal understanding and grounding capabilities.

# 3 Pre-training

![](images/e0672f6249f3a3da4e2d8912828f4b246034f548062c816ec998b053f9e35549.webp)

Figure 3: Comparison of pass@k performance on a subset of MathVista consisting of non-multiple-choice questions.

To develop a more powerful visual language foundation model, we incorporate a diverse range of datasets, including extensive academic corpora and knowledge-rich, interleaved image-text data, while also training the model on pure text data to preserve its language capabilities. To assess the effectiveness of our pre-training, we plot the pass@k metric on the non-multiple choice subset of MathVista. As shown in Figure 3, GLM-4.1V-9B-Base achieves significantly better results on the pass@k metric compared with the state-of-the-art pre-trained base model of similar scale. This superior base performance arguably sets the upper bound for the final results after reinforcement learning (RL). In the following sections, we first describe the construction of pre-training data and then detail the training procedure.

## 3.1 Pre-training Data

**Image caption data.** High-quality image-text captions are crucial for imbuing visual-language models with world knowledge and enhancing their generalization capabilities. To this end, we construct a large-scale, high-quality caption dataset through a meticulous curation pipeline. The process begins with the aggregation of an initial pool of over 10 billion image-text pairs from diverse sources, including public datasets like LAION\[46\], DataComp \[17\], DFN\[13\], and Wukong \[21\], supplemented by data from web search engines. To ensure data integrity, we implement a multi-stage refinement process:

1.  **Heuristic-based filtering**: We first apply a series of rule-based filters to discard overtly low-quality samples. These rules include minimum image resolution, solid color detection, caption length constraints, and image-level deduplication.

2.  **Relevance filtering**: To enforce semantic consistency between modalities, we employ a pre-trained CLIP model to calculate image-text similarity, retaining only pairs with a CLIP-Score above a threshold of 0.3.

3.  **Concept-balanced resampling**: To mitigate the inherent long-tail distribution of concepts in web-scale data, we adopt a resampling strategy inspired by MetaCLIP \[63\]. Using a comprehensive vocabulary rich in visual concepts and proper nouns, we re-weight the filtered data to enhance conceptual coverage and balance.

4.  **Factual-centered recaptioning**: Furthermore, to improve the descriptive quality and information density of the captions, we iteratively train a factual-centered recaptioning model. As shown in Figure 4, this model is designed to denoise and enrich the original captions, generating new, more precise, and detailed descriptions while preserving the factual accuracy of the source text.

Finally, we merge the curated original data with the recaptioned data at a predetermined ratio, yielding a final dataset that balances broad world knowledge with rich descriptive depth.

![](images/9e4eaa55eada68543f509c907ee4d9bb42e12d2b30476646a9b92ce8f99e0199.webp)

Figure 4: **Examples of recaption model results.** The recaptioning process eliminates noise and hallucinated content from the original data, while fully retaining factual knowledge.

**Interleaved image-text data.** Rich interleaved image-text vision-language data can be found in corpora such as web pages and books. On the one hand, its volume is immense, far exceeding that of existing image-caption datasets which rely primarily on alt-text. On the other hand, it encodes rich information beyond simple image descriptions, including complex logical relationships between text and images, and covering a broad spectrum of domain knowledge. However, such data is often extremely noisy: many samples lack genuine image-text alignment, and the distribution of information density is highly skewed (a large fraction of the corpus is uninformative). As a result, prior work seldom leverages these resources at scale to boost vision-language capabilities, typically only using small amounts to help models adapt to multi-image, interleaved-text layouts. To address this issue, we design and implement specialized processing pipelines tailored to each data source, successfully extracting a large volume of high-quality interleaved image-text data and substantially enhancing the model’s foundational image-text understanding and reasoning abilities. The specific pipelines are as follows:

1.  **Web data processing pipeline**: Our pipeline for web data begins with the aggregation of raw content from large-scale open-source datasets, including MINT \[6\], MMC4 \[73\], and OmniCorpus \[36\]. This initial pool undergoes a multi-stage cleaning and filtering process. First, we discard images that are semantically irrelevant to the surrounding article context using a CLIP-Score threshold. We then remove common noise elements like advertisements and QR codes, which are typically located at the end of articles, using a combination of heuristic rules and a purpose-built image classifier for enhanced precision. Furthermore, we exclude samples characterized by a high density of images but sparse textual content, such as online photo albums. To actively enrich the dataset with high-information-value content, we iteratively train a “high-knowledge-density” image classifier. This model is engineered to identify and prioritize images of significant informational value, such as academic charts, scientific illustrations, engineering schematics, instructional diagrams, and maps.

2.  **Academic book processing pipeline**: As another core data source, we collect over 100 million digitized books. To ensure content relevance and quality, we first filter this collection to select books pertaining to key domains, including science, technology, engineering, and mathematics (STEM). Subsequently, we employ a PDF parsing tool to perform a deep parsing of these PDF documents, enabling the extraction of high-quality interleaved image-and-text content.

**OCR data.** To bolster the model’s OCR capabilities, we construct a large-scale pre-training dataset comprising 220 million images. This dataset is meticulously composed of three distinct components, each designed to address a specific aspect of text recognition:

1.  **Synthetic document images**: We render text from language pre-training corpora using varied fonts, sizes, colors, and orientations. These rendered texts are then composited onto diverse image backgrounds sourced from the LAION dataset, producing synthetic images that cover a broad spectrum of practical application scenarios.

2.  **Natural scene text images**: We utilize the Paddle-OCR toolkit to process a vast collection of natural images, automatically extracting textual content and their corresponding bounding boxes. The resulting data is subsequently filtered to retain only images containing at least one valid OCR detection, thereby enriching the dataset with authentic, real-world text instances.

3.  **Academic documents**: We adopt a processing methodology inspired by Nougat \[8\]. A large corpus of papers is sourced from arXiv, where the LaTeX source code is first normalized and converted to HTML format using the LaTeXML tool. The HTML is then parsed and transformed into a lightweight markup language. Finally, this content is segmented according to the original PDF page breaks and rasterized, creating a high-quality dataset of paired PDF page renderings and their corresponding structured source markup.

**Grounding data.** To endow the model with precise visual localization capabilities, we construct a hybrid grounding dataset spanning two primary domains: natural images and graphical user interfaces (GUIs).

1.  **Natural image grounding**: In the domain of natural images, we utilize LAION-115M \[34\] as a foundational dataset. Leveraging the GLIPv2 \[70\] model, we parse the caption of each image and automatically predict the corresponding bounding boxes for every noun phrase. To ensure the quality and richness of the grounding data, we apply a filter to retain only those samples containing at least two valid bounding boxes. This pipeline results in a final dataset of 40 million high-quality grounding annotations for natural images.

2.  **GUI grounding**: For the GUI domain, we construct a novel, large-scale dataset from scratch. We begin by extracting URLs from a recent CommonCrawl snapshot and capturing corresponding webpage screenshots via automated tools. Going beyond static captures, we employ the Playwright framework to deeply interact with webpages. This enables us to compile and parse all visible DOM elements along with their precisely rendered bounding boxes on the page. In general, to enhance the model’s interactive and comprehension abilities within GUI environments, we generate over 140 million question-answer pairs for Referring Expression Generation and Comprehension tasks specific to GUIs.

**Video data.** To support advanced video understanding, we construct a large-scale, high-quality video-text dataset. We curate a diverse corpus from academic, web, and proprietary sources. To address the hallucinations and omissions common in standard captions, we develop a pipeline with fine-grained human annotation to accurately capture complex actions and in-scene text. Furthermore, to encode deeper visual narratives, we annotate key cinematic elements such as camera motion and shot composition using a human-in-the-loop workflow.

To ensure data purity, we implement a rigorous filtering protocol. We begin with integrity checks to remove corrupted or invalid files. Subsequently, we employ a multimodal, embedding-based deduplication strategy, discarding pairs where both video and text embeddings show high similarity to another entry. This process effectively eliminates semantic redundancy, resulting in a clean and efficient training corpus.

**Instruction tuning data.** To enhance model versatility and generalization, we diversify high-quality instruction tuning data. Three targeted strategies are implemented:

1.  **Task coverage and taxonomy**: We design a fine-grained taxonomy to optimize data sampling for expanded world knowledge coverage. This taxonomy allows us to organize prompts according to their semantic structure and task objective, enabling category-specific preprocessing and balanced sampling strategies.

2.  **Complex scenario augmentation**: To address gaps in existing open-source datasets (e.g., GUI interactions, long-document comprehension), we integrate synthetically generated data with rigorous structural constraints. These methods help us expand the dataset in diverse areas and improve its overall complexity.

3.  **Data contamination check**: To prevent data leakage from public evaluation benchmarks, we conduct both manual and automated reviews of all open-source datasets.

The resulting 50 million samples include general visual perception and understanding, multimodal reasoning (e.g., STEM problem-solving), document-intensive contexts, GUI agent operations, and UI coding. It provides comprehensive coverage for the full-scenario reinforcement learning pipeline.

## 3.3 Training Recipe

Our model’s training is conducted in two sequential stages: multimodal pre-training and long-context continual training.

**Multimodal pre-training.** The initial stage aims to build a strong foundation of general multimodal capabilities. We design specific parallelism strategies for different models. For GLM-4.1V-Thinking and GLM-4.6V-Flash, we set the tensor parallel size to 2. For GLM-4.5V and GLM-4.6V, we set the expert parallel size to 8 and the pipeline parallel size to 4. To ensure balanced expert utilization, we employ a loss-free routing scheme, setting the router bias update rate to 1e-3 and applying an auxiliary sequence-level balance loss with a coefficient of 1e-4. The training utilizes a sequence length of 8,192 and a global batch size of 1,536 for a total of 120,000 steps. The dataset for this stage consists of a carefully curated mixture of all data modalities described in Section 3.1, with the exception of video. To maximize computational efficiency, we employ a data packing strategy where multiple variable-length samples are concatenated into single sequences approaching the maximum length.

**Long-context continual training.** Following pre-training, we perform a continual training stage to extend the model’s capabilities to high-resolution imagery, video, and extended contexts. We augment the training data with video inputs and long-sequence interleaved data exceeding 8k tokens. To accommodate these longer inputs, we increase the sequence length to 32,768 and enhance our parallelism strategy by setting the context parallel size to 4 in addition to the base parallel configuration. This stage is run for an additional 10,000 steps, while maintaining the global batch size of 1,536. Furthermore, we extend the context window of GLM-4.6V to 131,072 tokens. This stage is conducted for an additional 2,000 steps with a global batch size of 128, ensuring robust performance across longer sequence lengths.

# 4 Supervised Fine-Tuning

The supervised fine-tuning (SFT) stage functions as a bridge that connects pre-training to reinforcement learning, transforming a base vision-language model (VLM) into one capable of long chain-of-thought (CoT) inference. Our long-CoT corpus is carefully curated to enhance reasoning style and human alignment, spanning both verifiable domains (e.g., STEM problems) and non-verifiable tasks (e.g., instruction following, open-ended writing). Unlike prior workflows \[54, 27, 24\] that apply SFT to short CoT data, we deliberately omit this step: rather than injecting new knowledge, we view SFT’s role as aligning the model’s existing vision-language understanding with a more effective thinking and response style. This alignment primes the model for a stronger cold start, enabling more efficient and stable reinforcement learning in the next phase.

## 4.1 Supervised Fine-Tuning Data

To facilitate subsequent reinforcement learning, we curate a high-quality dataset of long CoT reasoning examples. This dataset is designed to train models to produce coherent, multi-step solutions in a standardized format, thereby underpinning stable and scalable RL training.

**Data composition.** Our reasoning dataset spans a wide spectrum of domains, with a primary focus on verifiable tasks whose outcomes can be rigorously assessed and refined via reinforcement learning. We also include non-verifiable tasks, such as open-ended visual question answering, to broaden and strengthen the model’s general reasoning capabilities across diverse contexts. The dataset is primarily composed of data in Chinese and English, with a small proportion in other languages. We employ our pre-trained model to filter out instances that are either too easy or excessively hard, maintaining a moderate overall difficulty level suitable for training.

**Response formatting.** Each response follows a standardized structure:

`<think> {think_content} </think> <answer> {answer_content} </answer>`

The `<think>` part captures the model’s reasoning process, including strategies such as reflection, backtracking, retrying, and verification. The `<answer>` part presents a concise, complete and logically sound solution. For verifiable tasks with a specific final answer, the final result in the `<answer>` part is required to be wrapped with `<|begin_of_box|>` and `<|end_of_box|>`, and only one boxed span is acceptable. This annotation facilitates more accurate answer extraction during the RL phase. Note that we include `<think>`, `</think>`, `<answer>`, `</answer>`, `<|begin_of_box|>`, `<|end_of_box|>` to the tokenizer’s vocabulary as special tokens to facilitate easier and accurate online parsing. Note that in the responses of GLM-4.5V the special tokens `<answer>` and `</answer>` are eliminated.

**Tool use formatting.** To facilitate reliable function calling and external API interaction, GLM-4.6V adheres to a rigorous structured output protocol for tool invocation:

`<tool_call> {function_name} <arg_key> {arg-key­1} </arg_key> <arg_value> {arg-value-1} </arg_value> ... </tool_call>`

The tool definitions and tool calling protocols are explicitly defined within the *system prompt*, which provides the exhaustive function signatures that define the model’s operational capabilities. Unlike the internal control tokens used for response formatting, the tool-using protocol utilizes an explicit XML schema to structure its external actions. During the inference phase, the model generates a `<tool_call>` block where each parameter is decomposed into discrete `<arg_key>` and `<arg_value>` pairs. This tag-based serialization provides clear semantic boundaries for the parser, effectively mitigating structural hallucinations and ensuring that complex arguments remain contextually grounded. This standardized formatting allows the system to deterministically map natural language intents to executable API calls without requiring specialized tokenizer modifications for every parameter key.

**Response curation.** The quality of the cold-start dataset is critical to the stability of RL training. In practice, we find that poorly constructed data can lead to training instability or even collapse. To mitigate this, we implement a rigorous data cleaning pipeline. This process enforces strict adherence to formatting conventions (e.g., correct usage of `<think>` and `<answer>` tags) and removes examples with inconsistent or noisy reasoning styles. Also, we filter out responses containing mixed-language phrasing or redundant thought patterns.

**Iterative data enhancement.** To improve the quality and challenge level of the cold-start dataset, we incorporate high-quality and informative examples sampled from RL checkpoints back into the cold-start dataset. This iterative enhancement helps expose the model to more useful reasoning patterns discovered during RL, which in turn provide a stronger foundation for subsequent rounds of RL training.

## 4.2 Training Recipe

We perform full-parameter fine-tuning with a sequence length of 32,768 tokens (131,072 tokens for GLM-4.6V) and a global batch size of 32. The training corpus includes the long-form reasoning data described in §4.1, spanning multiple domains. In addition to multimodal data, we also incorporate high-quality text-only long-form examples covering math problem solving, multi-turn conversation, agent planning, and instruction following. These examples help preserve the model’s core language understanding and general reasoning abilities throughout multimodal fine-tuning.

Interestingly, we observe that even when cold-start training uses noisy reasoning data, which contain formatting inconsistencies or repetitive patterns, subsequent RL remains effective. This suggests that imperfect reasoning traces can still provide useful guidance. Nonetheless, models initialized with clean and consistent data show more stable RL convergence and achieve higher overall performance.

Different from GLM-4.1V-Thinking, which is a pure thinking model, GLM-4.5V and GLM-4.6V support both the thinking and non-thinking modes, and one can flexibly switch between these two modes according to specific scenarios and requirements. In the SFT stage, we train GLM-4.5V and GLM-4.6V by mixing the thinking and non-thinking data (normal CoT). Concretely, to enable non-thinking mode, we explicitly append a special token `/nothink` to the user prompt, and train the model to generate empty thinking content when this token is present. We found that directly using the content from the `<answer>` part in the thinking examples yields better results than constructing a separately curated subset for the non‑thinking mode.

# 5 Reinforcement Learning: What Is Challenging and What Works

After the supervised fine-tuning phase, we primarily rely on reinforcement learning (RL) to enhance the model’s performance. We employ a combination of Reinforcement Learning with Verifiable Rewards (RLVR) and Reinforcement Learning with Human Feedback (RLHF) to conduct large-scale RL across all multimodal domains and capabilities, including STEM problem solving (such as mathematics, physics, chemistry), grounding, optical character recognition (OCR), video understanding, GUI agents, chart and document understanding, logical reasoning, and instruction following.

Our RL framework comprises the following components:

- **Data preparation**: Define sub-tasks in each multimodal domain that are suitable for verifiable rewards (for RLVR) or model-based rewards (for RLHF) as supervision signals, and curate large volumes of high-quality data with appropriate difficulty levels and broad coverage.

- **Reward system**: Precise rewards are the key to RLVR’s effectiveness. When scaling RL across all multimodal domains, it becomes challenging yet critical to assign accurate rewards to as many tasks as possible within each subdomain. We design a multi-domain, unified reward system that shares common evaluation logic while enabling targeted optimization of robust verifiers for each subdomain.

- **Training**: Building on our solid foundation of data and reward system, we meticulously refine our RL training recipes toward improved effectiveness, efficiency and stability. We propose and incorporate improvements including Reinforcement Learning with Curriculum Sampling (RLCS), dynamic sampling expansion with ratio EMA, larger batch size, discarding KL and entropy loss, etc.

- **Infrastructure**: To efficiently utilize compute resources for large-scale RL training, we develop an in-house high-performance, stable RL infrastructure. It flexibly supports diverse training configurations across multimodal domains (e.g., custom verifiers, data sampling ratios) and incorporates comprehensive optimizations in sampling, training, and beyond.

We find that challenges arise at every layer—from data preparation and reward system to training and infrastructure. Failure in any single dimension can lead to a severe degradation in the efficiency of the RL stage or even its collapse. In this section, we first outline the core workflow of each component, and then share the challenges we encounter during our exploration as well as the best practices we discover.

## 5.1 Data Preparation

The objective of data preparation is to select or synthesize as much verifiable data as possible in each subdomain that can be efficiently improved through RL. To this end, we carry out the following stages in sequence.

**Task identification.** We first define a set of candidate tasks for verification in each multimodal subdomain. For example, while video captioning is open-ended and difficult to evaluate strictly, temporal grounding lends itself to clear correctness judgments.

**Data curation.** We then filter or generate question-answer pairs from these tasks that a verifier can assess with high precision. This process includes converting multiple-choice questions with unique answers into the fill-in-the-blank format to eliminate noise from random guessing during RL.

**Quality validation and offline difficulty grading.** Next, we carry out thorough correctness checks and run passk evaluations using multiple existing or prior RL models, combining these results with human difficulty labels to achieve fine-grained difficulty grading.

**Pilot RL experiments.** Finally, we perform preliminary RL experiments in each subdomain to confirm the data’s quality and the model’s potential for performance gains.

## 5.2 Reward System

We establish a reward system compatible with both RLVR, and RLHF and tailor it for every multimodal domain. For RLVR tasks, the system first extracts the segment containing the final answer from the rollout outputs, then compares this key answer against the reference answer to determine correctness, and finally returns a reward value in binary (0/1) or continuous form. For RLHF tasks, it directly takes the answer segment of the output and scores it using the reward model.

As its core, reinforcement learning is an optimization process driven by the feedback from the reward system. Therefore, it’s critical to enhance the accuracy and robustness of the reward system. The possibility of assigning precise rewards is also one of the key reasons why RLVR is currently delivering outstanding results. To achieve multimodal reinforcement learning across all domains, we employ a meticulously crafted reward system to supervise every facet of the model’s abilities—visual perception (OCR, grounding), comprehension (document, chart and video understanding), reasoning (academic and logical problem solving), and agent behavior—thereby necessitating the development of a comprehensive, precise, and robust reward system.

Although some studies report that even random or imperfect feedback can sometimes yield benefits by steering models toward effective output patterns \[48\], we discover that *when training a unified VLM across diverse skills, any weakness in the reward signal for a single capability can derail the entire training*. As Figure 5 illustrates, even if the STEM subdomain is provided with high-quality reward, a flaw in the reward for the multi-image QA task led to model collapse across all domains. This highlights that stable, effective RL demands finely tuned, hack-resistant verifiers in every domain—any weak verifier can destabilize and collapse the entire training.

![](images/4753bcf17c697571046815dce67fb3b97b2cc57cefb9cc94622245148eda3663.webp)

Figure 5: Training reward curves (top) and evaluation metrics (bottom) when low-quality verifiers exist in some multimodal sub-domains. The STEM verifier is finely tuned, but the other-single-image and other-multi-image verifiers are not, causing: (a) Reward noise@other-single-image: The model tweaks outputs to drive rewards up without improving actual accuracy. (b) Reward hacking@other-multi-image: The model learns shortcuts that repeatedly fool the verifier, inflating rewards. After step 150, STEM reward growth stalls, the overall multimodal benchmark declines, and STEM-related benchmarks (MMMU, MathVista, AI2D) drop sharply.

We highlight several challenges and difficulties we identified in reward model design during our experiments below, and present our corresponding optimizations and solutions.

**The extraction of the final answer in RLVR.** For RLVR, we first extract the final answer from the model’s response and then conduct a correctness comparison. There are generally two extraction methods: rule-based extraction according to box markers and extraction via LLMs. The latter is more flexible, which doesn’t force the model to emit explicit box markers around the key answer, avoiding cumbersome format tuning and preserving the original user-friendly response format. We find that for simple academic questions (where the answer is usually a single number) or single-category tasks (where the answer follows a fixed-range format), it’s straightforward to design prompts that enable an LLM to extract the answer precisely. However, in our multimodal, open-domain RL setting, the diversity of questions and answers increases dramatically, making extraction significantly more complex with numerous corner cases. LLM-based extraction is often proved to be inaccurate, causing errors in the subsequent correctness judgment. Moreover, in some cases, the “answer” segment would loop or become excessively long, which is difficult or out-of-distribution for LLMs to extract the final answer, further undermining model-based extraction accuracy. To address these issues, *we require the model during RLVR to explicitly mark the final answer with box tokens, and compare only the boxed content against the reference answer.*

It is worth noting that many prior works use the `\boxed{}` label to denote final answers. However, when reference answers become complex (for example, the results of GUI agent tasks are expressed as complex function calls), `\boxed{}` can be ambiguous and difficult to parse automatically. Therefore, we introduced special tokens into the vocabulary and instead mark answer spans as: $\texttt{<|begin\_of\_box|>\{FINAL\_ANSWER\}<|end\_of\_box|>}$.

**Avoid reward hacking.** A coarse or incomplete reward design can lead the model to discover shortcuts for boosting its reward rather than truly improving its task performance. For example, in pilot experiments, we find that after more than 500 training iterations, an imprudently designed verifier could be hacked as follows: for a counting problem, the model would answer “a correct number between 0 and 10”, and for a relativity question about speed, it would answer “a velocity very close to the speed of light” – responses that successfully fool some LLM-based reward models and get high reward.

**Domain-specific reward system.** The optimal verifier varies between multimodal subdomains and is tightly coupled to the task—for instance, “43” and “43.0” are equivalent in a math problem but not in an OCR context. To deliver more accurate rewards across all domains, we develop a domain-specific reward system with the following features:

- Shared verification functions: Common checks—such as format validation, boxed content extraction, and exact matching—are implemented as reusable functions to streamline development.

- Domain-specific modules: Each domain has its own submodule supporting complex verification logic, including branching workflows, functional evaluations, and model-based judgments driven by custom judge prompts and hyperparameters.

- Unit testing: To validate the reward system in each domain, we recommend defining unit tests that target that domain’s output distribution and iteratively refining the reward logic based on test results.

For example, in chart QA, numeric answers are verified against a relative tolerance threshold; for textual answers, we first check for an exact match and, if none is found, fall back to an LLM-based semantic equivalence assessment. We summarize some of our domain-specific verifiers below, and open-source this reward system in our GitHub repository to support further academic research.

| Category | Domain | Rule | Model | Binary | Reward design details |
|:---|:---|:--:|:--:|:--:|:---|
| STEM | Math | $\checkmark$ | $\checkmark$ | $\checkmark$ | Numeric: numeric matching via Sympy with tolerance; Others: exact matching or LLM judge. |
|  | Physics | $\checkmark$ | $\checkmark$ | $\checkmark$ | If physical units present, use LLM judgment; otherwise, similar to Math. |
|  | Chemistry | $\checkmark$ | $\checkmark$ | $\checkmark$ | If chemical units present, use LLM judgment; otherwise, similar to Math. |
|  |  |  |  |  |  |
| Chart & OCR | Long Document |  | $\checkmark$ | $\checkmark$ | Semantic matching via LLM. |
|  | Chart | $\checkmark$ | $\checkmark$ | $\checkmark$ | Numeric: similar to Math (except Year); Textual: exact match or LLM judge. |
|  | OCR | $\checkmark$ |  |  | Using edit distance, reward $=1-\dfrac{d_{\rm edit}({\rm ans},{\rm gt})}{\max(|{\rm ans}|,|{\rm gt}|)}$. |
|  | VQA | $\checkmark$ | $\checkmark$ | $\checkmark$ | Try exact matching with Sympy first. If that fails, then fall back to model judgment. |
|  | GeoGuess | $\checkmark$ | $\checkmark$ |  | Semantic matching via LLM. |
| Visual Grounding | Grounding | $\checkmark$ |  |  | Reward = \#boxes with IoU \> $\tau$ divided by total boxes. |
| Spatial Rec & Reasoning | Spatial |  | $\checkmark$ | $\checkmark$ | Try exact matching with Sympy first. If that fails, then fall back to model judgment. |
| GUI Agents | GUI Agent | $\checkmark$ | $\checkmark$ |  | Action prediction: action+IoU; Grounding: IoU; QA: exact or semantic matching. |
| Video | Video | $\checkmark$ | $\checkmark$ | $\checkmark$ | Exact matching, or semantic matching via LLM judge. |

Table 1: Domain-specific reward design in the reward system of GLM-V.

Beyond the domain-specific content checking above, we also build a format-and-style-checking reward system using both rule-based and model-based judgments. In **format checking**, any response to non-verifiable data whose `<answer>` content contains the special markers $\texttt{<|begin\_of\_box|> <|end\_of\_box|>}$ is penalized with a minimal reward. For **style checking**, we similarly assign a low reward if the `<think>` content or `<answer>` content includes extensive mixed Chinese and English segments or large blocks of repetitive text. In addition, a text-based reward model evaluates the `<answer>` content for instruction compliance and fluency, encouraging outputs that adhere closely to the prompt while remaining coherent and logically rigorous.

## 5.3 Reinforcement Learning with Curriculum Sampling (RLCS)

During RL training, we blend data from each multimodal domain in predetermined proportions, verify every domain using the reward system described in Sec. 5.2, and optimize with GRPO \[47\] objective. To ensure that GLM-V models reach their full potential for each multimodal subdomain, we first run pilot experiments on each subdomain to evaluate its training difficulty, performance-improvement potential and the required training tokens in the corresponding dataset. These insights guide the allocation of training data proportions in the RL process.

One challenge is that, as RL training progresses, the model’s effective learning efficiency inevitably declines as its capabilities improve: many examples become too trivial to drive further learning. For instance, in GRPO, a rollout batch in which all samples are answered correctly yields no useful gradient. In our pilot experiment, over half of all prompts achieve accuracy over 90% after just 200 training steps. Meanwhile, rollout efficiency remains the primary bottleneck: the bulk of training time is consumed by rollouts. Consequently, it is essential to select the most informative, appropriately challenging problems for rollout.

To maximize learning efficiency, we propose **R**einforcement **L**earning with **C**urriculum **S**ampling (**RLCS**), which applies the insight of curriculum learning to online sampling. We employ an adaptive curriculum that continuously adjusts the difficulty of training samples to match the model’s evolving capabilities, ensuring each update is maximally informative. To achieve this, we evaluate sample difficulty both offline and online. Before training, we assess the inherent difficulty of every sample by running pass@k evaluations across the full dataset with several established vision-language models (or earlier RL checkpoints) and merging those quantitative scores with expert human difficulty annotations. This process yields a set of fine-grained difficulty labels that partition our data into multiple tiers, from very easy through very hard. During training, we perform online difficulty grading. For each generated rollout, we record the pass@k outcome, map it to its corresponding difficulty tier, and merge these results with our offline labels. This online difficulty distribution also offers valuable insights into the model’s current performance.

By leveraging these difficulty labels alongside the model’s subcategory performance, we continuously re-weight the sampling ratios of different difficulty categories at the granularity of training iterations. The core idea is to down-sample examples that are too trivial, as well as those that currently prove too challenging, and boost exposure to the mid-range difficulties where the model gains the most. Empirically, we observe that RLCS significantly accelerates model improvement and consistently leads to performance gains.

Besides, we make particular efforts to improve the effectiveness, efficiency, and stability of RLCS. Here, we share as comprehensively as possible the lessons learned, insights gained, and methods developed in optimizing the training process.

### 5.3.1 Improving Effectiveness

To improve the performance upper bound of multimodal reinforcement learning, we propose and incorporate the following enhancements:

- **Larger batch size.** When mixing multi-domain multimodal data during training, a relatively large batch size is recommended to achieve a higher performance ceiling in the long run.

- **Dynamic sampling expansion via ratio EMA.** In GRPO, when both entropy and KL losses are removed, a rollout batch composed entirely of correct or entirely of incorrect samples provides no useful gradient. In other words, the all-correct/incorrect prompts reduce the usable batch size. As the proportion of these all-correct or all-incorrect batches grows or fluctuates, the effective batch size can vary wildly, degrading training stability. To address this, we perform rollouts with an intentional oversampling factor `expansion_ratio`, and then select the subset of samples whose difficulty is most balanced (i.e., with the numbers of correct and incorrect responses as close as possible). Concretely, for each rollout, we compute the expansion ratio as $\texttt{expansion\_ratio} = 1/(1 - \texttt{not\_valid\_sample\_rate})$, where $\texttt{not\_valid\_sample\_rate}$ denotes the fraction of samples that are all-correct or all-incorrect in the last iteration. We then maintain an exponential moving average, $\texttt{expansion\_ratio\_ema}$, of this ratio and use it as the oversampling coefficient in the next iteration. Compared to \[66\], this method predetermines the total number of rollout samples, facilitating parallel sampling and balanced rollout allocation, which aligns more closely with the underlying large-scale RL infrastructure for greater efficiency.

- **Force answering.** When the thinking process becomes excessively long, it may be truncated by the rollout length limit. Because the model then fails to produce an answer, it is typically assigned a reward of zero. However, such lengthy reasoning isn’t necessarily incorrect — for difficult questions, the generated part of an overlong thinking path can be perfectly valid. Truncating in this way not only wastes rollout budget but also injects noise into training. To address this, we enforce a forced truncation by inserting a `</think>` token , which prompts the model to emit a final answer and allows us to award a fair reward for its reasoning \[64\]. We found that this method encourages the model to learn how to provide an appropriate answer after any amount of thinking, *facilitating dynamic control of the thinking budget at test time.*

- **Discard KL loss.** Compared to text-only models, vision-language models usually experience a faster increase in KL divergence during reinforcement learning. However, when we apply a KL loss to explicitly suppress this increase, the model’s capabilities are noticeably constrained. Therefore, we remove the KL loss.

- **Clip-higher.** In multimodal RL, similar to \[66\], increasing the upper clipping bound of the importance sampling ratio also proved useful for improving both off-policy performance and preventing excessive entropy collapse.

We also share our observations and insights gained from large-scale cross-domain reinforcement learning. We believe that these insights can help improve the RL effectiveness in the future.

- **The peak performance in the RL phase does not perfectly correlate with a cold-start SFT model’s performance.** For instance, in one of our experiments, increasing cold-start training from 1,000 to 2,000 steps boosts the post-cold-start performance by about two points on average. However, after RL, both checkpoints converge to nearly the same performance. In other words, a higher score after cold-start does not guarantee greater RL potential; with proper training, RL can elevate base models of equal inherent potential to the same peak.

- **Domain interference in RL is less pronounced than in SFT.** Performance on under- or untrained domains that are orthogonal to the RL training domain can be preserved quite well. Moreover, cross-domain generalization, where improvements in one domain transfer to others, is frequently observed.

### 5.3.2 Improving Stability

To enhance training robustness and prevent collapse during RL, we identified several key factors that significantly impact stability throughout the training pipeline:

- The quality of cold-start SFT data has a critical impact on training stability. Therefore, it is strongly recommended to maintain the cold-start data quality above a certain threshold. For example, if the cold-start data contains a large amount of meaningless thinking paths, the resulting model exhibits severe instability during RL training or even leads to training collapse.

- We found that incorporating an entropy loss to promote diversity could cause the model to produce garbled output, which eventually leads to training collapse, so we removed the entropy loss.

- During rollouts, using $\text{top-p}=1$ instead of a smaller value produces more stable RL training. Although some prior works advocate lowering top-p (e.g. to 0.9) to reduce variance and stabilize rollouts, we observe that this actually increases the risk of garbling over time. In contrast, setting top-p to 1 eliminates the garbled outputs that tend to appear in later iterations. We hypothesize that $\text{top-p}=1$ ensures full vocabulary coverage, preventing the under-learning of rare tokens and thus maintaining clean output. While this choice does introduce more randomness during sampling, it ultimately enhances both stability and performance in the RL phase.

- We compared per-sample (averaging tokens’ loss within each sample, then averaging across samples) and per-token (averaging all tokens’ loss within a batch, then averaging across batches) loss computation methods and observed no significant difference in mean reward, but per-sample loss computation yielded more stable training.

- Although format-based rewards during RL can help nudge outputs toward the correct structure, we strongly recommend that the model fully learn the required output format during the cold-start phase rather than depending on RL. In our experience, if the format errors frequently occur, the mixture of format and correctness reward may destabilize training.

## 5.4 Infrastructure

To maximize RL training efficiency and performance, we extensively optimize our RL infrastructure, focusing on the following components:

- **Load balancing of sequence lengths across DP ranks.** Since the rollout length of each sample is unknown beforehand, some ranks may be assigned many extremely long sequences (e.g., video or long-document prompts, or difficult problems with long responses). Without balancing total sequence length across DP (Data Parallel) ranks, the slowest rank dictates the overall training speed. To address this, after rollout and before assigning training samples to each DP rank, we balance both sequence length and compute load across ranks so that forward-backward passes per rank remain within a tight range, thereby maximizing throughput.

- **Intra-rank training with sequence packing and gradient accumulation.** Because sample lengths vary unpredictably in RL, we cannot know in advance how many forward passes each DP rank will perform. We solve this by combining sequence packing with gradient accumulation: each optimization step comprises multiple micro-steps of forward and backward passes, where each micro-step packs several samples into a fixed-length sequence of length $\text{context\_length}=32\mathrm{K}$, padding unused positions. During training, we weight and average micro-step gradients by sample count, which is mathematically equivalent to computing gradients over the entire rollout batch at once.

- **Sample packing and reorganization within DP ranks.** Building on the previous strategy, training is decoupled from the number of samples per forward-backward pass. We therefore apply an efficient sample re-packing heuristic to complete all samples in as few micro-steps as possible. In practice, this optimization halves our forward-backward time.

- **Dynamic sampling expansion via ratio EMA.** To oversample and then select moderately difficult examples, we propose and implement dynamic sampling expansion via ratio EMA algorithm, which is detailed in Sec. 5.3.1. Our approach precomputes the required sample count for parallel rollout, greatly improving efficiency.

# 6 Evaluation

| **Task** | **Benchmark** | **GLM-4.1V** | **GLM-4.5V** | **GLM-4.6V** | **Step-3** | **Qwen2.5-VL** | **Kimi-VL-2506** | **Gemma-3** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Size |  | 9B | 106B (A12B) | 106B (A12B) | 321B (A38B) | 72B | 16B (A3B) | 27B |
| Mode |  | thinking | thinking | thinking | thinking | non-thinking | thinking | non-thinking |
| General VQA | MMBench V1.1 | 85.8 | 88.2 | **88.8** | \* |  |  | \* |
|  | MMBench V1.1 (CN) | 84.7 | **88.3** | 88.2 | \* | \* | \* | \* |
|  | MMStar | 72.9 | 75.3 | **75.9** | \* |  |  | \* |
|  | BLINK (Val) | 65.1 | 65.3 | **65.5** | \* | \* | \* | \* |
|  | MUIRBENCH | 74.7 | 75.3 | **77.1** | \* | \* | \* | \* |
|  | HallusionBench | 63.2 | **65.4** | 62.3 |  | \* | \* | \* |
|  | ZeroBench (sub) | 19.2 | 23.4 | **25.8** |  | \* | \* | \* |
|  | GeoBench$^{1}$ | 76.0 | **79.7** | \- | \* | \* | \* | \* |
| STEM | MMMU (Val) | 68.0 | 75.4 | **76.0** |  |  |  | \* |
|  | MMMU Pro | 57.1 | 65.2 | **66.0** |  |  |  | \* |
|  | MathVista | 80.7 | 84.6 | **85.2** | \* |  |  | \* |
|  | MathVision | 54.4 | **65.6** | 63.5 |  |  | \* | \* |
|  | MathVerse | 68.4 | 72.1 | **75.4** | \* | \* | \* | \* |
|  | DynaMath | 42.5 | 53.9 | **54.5** |  | \* | \* | \* |
|  | LogicVista | 60.4 | **62.4** | 62.1 | \* | \* | \* | \* |
|  | AI2D | 87.9 | 88.1 | **88.8** | \* | \* | \* | \* |
|  | WeMath | 63.8 | **68.8** | 65.9 |  | \* | \* | \* |
|  | MMLongBench-Doc | 42.4 | 44.7 | **54.9** | \* | \* |  | \* |
|  | OCRBench | 84.2 | **86.5** | **86.5** | \* | \* |  | \* |
|  | ChartQAPro | 59.5 | 64.0 | **65.5** | \* | \* | \* | \* |
|  | ChartMuseum | 48.8 | 55.3 | **58.4** | \* | \* | \* | \* |
| Visual Grounding | RefCOCO-avg (val) | 85.3 | **91.3** | 88.6 | \* |  | \* | \* |
|  | TreeBench | 37.5 | 50.1 | **51.4** | \* |  | \* | \* |
|  | Ref-L4-test | 86.8 | **89.5** | 88.9 | \* | \* | \* | \* |
|  | OmniSpatial | 47.7 | 51.0 | **52.0** | \* |  | \* | \* |
|  | CV-Bench | 85.0 | 87.3 | **87.6** | \* | \* | \* | \* |
|  | ERQA | 45.8 | **50.0** | 47.8 | \* | \* | \* | \* |
|  | All-Angles Bench | 52.7 | **56.9** | 56.2 | \* | \* | \* | \* |
| GUI Agents | OSWorld$^{2}$ | 14.9 | 35.8 | **37.2** | \- |  |  | \* |
|  | AndroidWorld | 41.7 | **57.0** | **57.0** | \- |  | \- | \* |
|  | WebVoyager$^{2}$ | 69.0 | **84.4** | 81.0 | \- | \* | \- | \* |
|  | Webquest-SingleQA | 72.1 | 76.9 | **79.5** | \* | \* | \* | \* |
|  | Webquest-MultiQA | 54.7 | **60.6** | 59.0 | \* | \* | \* | \* |
| Coding | Design2Code | 64.7 | **82.2** | 88.6 | \* | \* | \* | \* |
|  | Flame-React-Eval | 72.5 | 82.5 | **86.3** | \* | \* | \* | \* |
| Video Understanding | VideoMME (w/o sub) | 68.2 | 74.6 | **74.8** | \- |  |  | \* |
|  | VideoMME (w/sub) | 73.6 | 80.7 | **81.8** | \- |  |  | \* |
|  | MMVU | 59.4 | **68.7** | 68.4 | \- |  |  | \* |
|  | VideoMMMU | 61.0 | 72.4 | **74.7** | \- |  |  | \* |
|  | LVBench | 44.0 | 53.8 | **59.5** | \- |  | \* | \* |
|  | MotionBench | 59.0 | 62.4 | **63.6** | \- | \* | \* | \* |
|  | MVBench | 68.4 | 73.0 | **74.9** | \- |  | \* | \* |

We adopted the evaluation method of GeoBench and normalized the scores into a percentage-based scale.

Tested with a 100-step budget.

In this section, we present the evaluation details and results of GLM-4.5V (including both thinking and non-thinking modes) and GLM-4.1V-Thinking (Appendix C). For completeness, we also report the results of the updated model, GLM-4.6V, in  Table 2. In §6.1, we show the comprehensive evaluation setting and the full quantitative comparison results are listed in §6.2.

## 6.1 Evaluation Setting

#### Benchmarks.

To comprehensively assess the capabilities of our models, we conduct evaluations across 42 public benchmarks, covering eight distinct categories: **General VQA**, **STEM**, **OCR & Document**, **Visual Grounding**, **Spatial Reasoning**, **GUI Agents**, **Coding**, and **Video Understanding**. The following benchmarks are used for evaluation:

- **General VQA**: MMBench-V1.1 \[5\], MMStar \[10\], BLINK(val) \[15\], MUIRBENCH \[56\], ZeroBench(val) \[45\], HallusionBench \[22\], GeoBench \[3\];

- **STEM**: MMMU(val) \[67\], MMMU Pro \[68\], MathVista \[37\], MathVision \[41\], MathVerse \[71\], DynaMath \[75\], LogicVista \[61\], WeMath \[42\], AI2D \[32\];

- **OCR, Chart & Document**: OCRBench \[4\], ChartQAPro \[40\], ChartMuseum \[9\], MMLongBench-Doc \[38\];

- **Visual Grounding**: RefCOCO-avg (val) \[44\], TreeBench \[60\], Ref-L4 \[11\];

- **GUI Agents**: OSWorld \[62\], Android World \[43\], WebVoyager Some \[25\], Webquest-QA \[58\];

- **Coding**: Design2Code \[49\], Flame-React-Eval \[2\];

- **Spatial Reco & Reasoning**: OminiSpatial \[31\], CV-Bench \[53\], ERQA \[51\], All-Angles Bench \[65\];

- **Video Understanding**: VideoMME \[16\], MMVU \[72\], VideoMMMU \[29\], LVBench \[55\], MotionBench \[28\], MVBench \[35\];

#### Setting.

We mostly use vLLM [^1] as the backend for model inference. For faster and more stable inference, we use SGLang [^2] for video inference. The maximum output length for each model response is set to 8,192 tokens. For visual input configuration, we set the maximum expected length for image inputs to 6,144 tokens, and 48,000 tokens for video benchmarks. The predicted answer is extracted as the string enclosed within special boxed tokens (`<|begin_of_box|>`...`<|end_of_box|>`), which we define as the model’s final output. For benchmarks that require answer extraction or scoring by a language model, we consistently use GPT-4o (2024-11-20) \[20\] for this purpose. To ensure fairness, all models—including GLM-4.1V-9B-Thinking and its open-source counterparts—are evaluated using the same toolchain, policies, and prompt templates. For each model, we enforce a minimum successful request rate of 95% on every benchmark. Samples that fail due to generation errors or API issues are excluded from scoring, ensuring that final metrics reflect only valid outputs.

#### Evaluation protocol and instructions.

We detail the evaluation protocols for VLM coding, GUI agents, and grounding in Section B, as these tasks may involve domain-specific formats, instructions, and evaluation protocols.

## 6.2 Comparison to Other Advanced MLLMs

We compare GLM-4.5V and GLM-4.1V-9B-Thinking against a wide range of open-source state-of-the-art MLLMs, including Step-3 \[59\], Qwen-VL series \[7\], Kimi-VL \[33\] and Gemma-3 \[52\]. As shown in Table 2, GLM-4.5V establishes a new state-of-the-art among open-source models across all benchmarks, demonstrating consistent superiority in performance across a wide spectrum of multimodal tasks.

In the domain of **General VQA**, GLM-4.5V-Thinking surpasses all competing open-source models of comparable size on diverse benchmarks, covering both single-image and multi-image settings. This underscores the model’s strong general-purpose visual reasoning capabilities and its adeptness in both factual and inferential question answering across varying visual contexts.

Within the **STEM** category, our model achieves the highest performance on challenging science and engineering benchmarks such as MMMU (Val), MMMU Pro, and AI2D. These results indicate a particularly strong capacity for structured and domain-specific reasoning. On mathematics-centric tasks such as MathVista and WeMath, GLM-4.5V-Thinking also outperforms other baselines, demonstrating advanced capability in symbolic and arithmetic reasoning.

In the domain of **OCR & Document**, GLM-4.5V-Thinking sets new state-of-the-art scores on both ChartQAPro and ChartMuseum, demonstrating strong capabilities in structured data extraction from plots and charts. On OCRBench, it performs competitively, slightly behind our **non-thinking** version and Kimi-VL, indicating solid but improvable text recognition in natural images. Moreover, GLM-4.5V-Thinking outperforms all other models on MMLongBench-Doc, revealing a strong capacity for reasoning over extended sequences, maintaining cross-page coherence, and handling complex document layouts.

GLM-4.5V-Thinking also establishes new state-of-the-art results in emerging tasks involving **GUI Agents** and multimodal **Coding**. Its significant margin over competitors in these areas highlights its strong cross-modal reasoning ability and semantic alignment between visual interfaces and code representations.

In the area of **Video Understanding** and **Spatial Reasoning**, GLM-4.5V-Thinking demonstrates robust performance, leading on benchmarks such as VideoMME, MMVU, and OminiSpatial. These results emphasize its advanced spatio-temporal reasoning abilities, crucial for interpreting dynamic and multi-frame visual content. Meanwhile, for **Visual Grounding**, the model delivers solid results on RefCOCO, outperforming other competitors.

Remarkably, despite the relatively compact size, GLM-4.1V-9B-Thinking demonstrates superior performance to the much larger Qwen2.5-VL-72B model on 29 out of 42 benchmarks, including particularly challenging tasks such as MMStar, MUIRBENCH, MMMU Pro, and ChartMuseum. This illustrates the superior efficiency and capability of our model, making it a compelling choice for real-world deployment where computational resources are constrained. These findings emphasize that our model offers an excellent trade-off between performance and efficiency, making it a practical and powerful solution for real-world deployment under resource constraints.

## 6.3 Investigating Cross-Domain Generalization in Reinforcement Learning

While multi-domain RL successfully improves the overall performance, there is one remaining question: In the course of RL, is it possible for the various multimodal domains to generalize to and reinforce one another, or will they instead antagonize and interfere with each other? To explore this question, we conduct experiments on GLM-4.1V-9B-Thinking. We selected four representative domains: STEM, OCR & Chart, Grounding, and GUI agents. While each domain relies on a common toolkit of visual perception, reasoning, they stress different abilities. For example, Grounding demands fine-grained pixel-level perception; OCR & Chart emphasizes text recognition and the interpretation of abstract figures; STEM tasks center on complex visual reasoning; and GUI agents require a blend of UI understanding, real-world knowledge, and dynamic decision-making.

All experiments are conducted based on the SFT-stage checkpoint of GLM-4.1V-9B-Thinking. We compare 5 groups of RL training data: (1) STEM, (2) OCR & Chart, (3) Grounding, (4) GUI Agent, and (5) Mix-all which mixes all four data groups above with the RL training ratio of GLM-4.1V-9B-Thinking. We adopt the mix-all setup as our reference for training data volume: for each standalone RL experiment on a given sub-domain, the number of samples processed is exactly the same as the number that sub-domain sees in the mix-all experiment. After training, we evaluate models on 5 categories of benchmarks, each category contains multiple benchmarks: (1) STEM, (2) OCR & Chart, (3) Grounding, (4) GUI Agent, and (5) General image VQA that does not have a corresponding training set. The results are shown in Figure 6, where the numbers represent the improvement of the average group score compared to the initial SFT checkpoint. The results demonstrate robust cross-domain generalization and mutual facilitation in most domains:

- **Training on one domain boosts performance in others.** For example, reinforcement learning on STEM data not only improves STEM-specific skills but also enhances performance on visual grounding, GUI-agent interaction, and general VQA tasks. Similarly, training on OCR & Chart data yields gains in STEM, GUI-agent, and general VQA benchmarks. This cross-domain effect reveals that shared underlying capabilities such as visual understanding, text recognition, and reasoning can be co-activated and refined through a single-domain RL signal. Intriguingly, RL applied exclusively to GUI-agent tasks produces improvements across all evaluated domains, indicating that GUI-agent challenges intrinsically require a comprehensive mix of text recognition, visual grounding, and logical reasoning that transfers broadly.

- **Joint training across domains yields even greater improvements in each.** This synergy likely underpins GLM-4.1V-9B-Thinking’s extraordinary performance. Among all configurations, the “mix-all” setting where the model is trained simultaneously on every domain delivers clear gains over any single-domain RL in three out of five areas (STEM, OCR & Chart, and general VQA). Notably, however, mixed-domain training does not improve grounding or GUI-agent performance, suggesting that these domains may require more targeted or specialized multi-domain strategies and warrant further exploration.

Interestingly, the cross-domain RL results also reveal how closely related these tasks are. For example, training on GUI-agent data markedly improves grounding performance and vice versa, highlighting their shared reliance on visual grounding capabilities. Likewise, OCR & Chart and GUI-agent tasks boost each other’s performance, reflecting their common demand for accurate text recognition.

![](images/a5b03d0b829c92e08c549f8856b349ceba8b5bcb9d515b93bb2a28d7acf20449.webp)

Figure 6: Cross-domain generalization in reinforcement learning. We evaluate the SFT-stage models across five RL data settings: STEM, OCR &amp; Chart, grounding, GUI agent, and a combined “Mix-all”. Each model is tested on five benchmark suites corresponding to these domains. The values in the grid show the average performance improvement per domain (negative values indicate a decline), and the cell colors are normalized within each domain.

# 7 Discussion: Limitations and Future Work

GLM-4.1V-Thinking, GLM-4.5V, and GLM-4.6V represent our firm steps in pursuit of general-purpose multimodal reasoning. Developed under a reasoning-centric training framework that unifies pre-training, supervised fine-tuning, and reinforcement learning around a shared objective, the models successfully learn to reason across visual, textual, mathematical, scientific, and agentic domains. The resulting 9B-parameter dense model and 106B-A12B-parameter MoE model achieve strong performance across diverse benchmarks, achieving SOTA performance among models of comparable size. We open-source GLM-4.1V-Thinking, GLM-4.5V and GLM-4.6V to facilitate further research in the direction of multimodal reasoning.

Despite notable progresses have been made, several limitations remain. First, although RL enhances task completion rates, it does not consistently improve reasoning quality. In certain instances, the model produces correct answers but relies on incorrect reasoning steps. This issue arises because current reward models typically evaluate final outcomes without verifying intermediate reasoning steps. Consequently, flawed or even hallucinated reasoning chains may inadvertently be reinforced if they lead to correct answers. This emphasizes the importance of designing reward mechanisms that can effectively evaluate the reasoning process, not just the outcome.

Second, RL training can exhibit instability. Early experiments demonstrated that minor changes in the setup could lead to substantial variations in reasoning depth or output style. Although advancements in later versions, such as improved reward design and enhanced cold-start data, have led to more stable training, the remaining sensitivity indicates deeper challenges in large-scale RL optimization. Further modifications in RL are needed to improve consistency and robustness.

Third, despite the strong performance the models across diverse tasks, they might still struggle in complex scenarios. For example, images involving clutters, occluded objects, or ambiguous visual details could cause perceptual errors that undermine the reasoning capability of the models. Under these conditions, the models may resort to guesswork or generic assumptions rather than engaging in grounded inference. This suggests that improvements in perception and reasoning must progress simultaneously, as these components are intricately interconnected.

Looking ahead, a key direction is to improve how we supervise and evaluate model reasoning. Future reward models should assess not only final answers but also intermediate reasoning steps, actively detecting hallucinations and flagging logical inconsistencies. Additionally, for tasks with subjective evaluations, it is crucial to explore strategies to prevent reward hacking, a necessary step toward achieving general-purpose intelligence.

We are also interested in the potential benefits of multimodal training for text-only reasoning tasks. For instance, understanding whether visual reasoning tasks, such as interpreting code in images, can enhance the performance of text-only coding tasks is a promising research direction. Exploring how vision and language modalities mutually reinforce each other may lead to significant advances in general reasoning capabilities.

Finally, as model capabilities improve, evaluation frameworks must evolve correspondingly. Many current benchmarks are reaching saturation or fail to effectively identify critical errors, such as hallucination in reasoning chains. Future benchmarks should be both more challenging and diagnostic, designed to explicitly detect more failure modes such as shortcut reasoning or hallucination. We hope GLM-4.1V-Thinking, GLM-4.5V and and GLM-4.6V can inspire new standards and approaches for evaluating and improving general-purpose multimodal reasoning.

# 8 Contribution

The contributors’ names are sorted in alphabetical order of the first name.

Guo Wang, Guobing Gan, Haomiao Tang, Jiale Cheng, Ji Qi, Junhui Ji, Lihang Pan, Shuaiqi Duan, Weihan Wang, Yan Wang, Yean Cheng, Zehai He, Zhe Su, Zhen Yang, Ziyang Pan

Aohan Zeng, Baoxu Wang, Bin Chen, Boyan Shi, Changyu Pang, Chenhui Zhang, Da Yin, Fan Yang, Guoqing Chen, Haochen Li, Jiale Zhu, Jiali Chen, Jiaxing Xu, Jiazheng Xu, Jing Chen, Jinghao Lin, Jinhao Chen, Jinjiang Wang, Junjie Chen, Leqi Lei, Letian Gong, Leyi Pan, Mingdao Liu, Mingde Xu, Mingzhi Zhang, Qinkai Zheng, Ruiliang Lyu, Shangqin Tu, Sheng Yang, Shengbiao Meng, Shi Zhong, Shiyu Huang, Shuyuan Zhao, Siyan Xue, Tianshu Zhang, Tianwei Luo, Tianxiang Hao, Tianyu Tong, Wei Jia, Wenkai Li, Xiao Liu, Xiaohan Zhang, Xin Lyu, Xinyu Zhang, Xinyue Fan, Xuancheng Huang, Yadong Xue, Yanfeng Wang, Yanling Wang, Yanzi Wang, Yifan An, Yifan Du, Yiheng Huang, Yilin Niu, Yiming Shi, Yu Wang, Yuan Wang, Yuanchang Yue, Yuchen Li, Yusen Liu, Yutao Zhang, Yuting Wang, Yuxuan Zhang, Zhao Xue, Zhengxiao Du, Zhenyu Hou, Zihan Wang

Wenyi Hong, Wenmeng Yu, Xiaotao Gu

Peng Zhang, Debing Liu, Bin Xu, Juanzi Li, Minlie Huang, Yuxiao Dong, Jie Tang

10

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, and Denny Zhou. Chain-of-thought prompting elicits reasoning in large language models. In Sanmi Koyejo, S. Mohamed, A. Agarwal, Danielle Belgrave, K. Cho, and A. Oh, editors, *Proc. of Neural Information Processing Systems*, 2022.

Flame-code-vlm. <https://github.com/Flame-Code-VLM/Flame-Code-VLM>.

Geobench. <https://github.com/ccmdi/geobench>.

Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12), December 2024.

Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, Kai Chen, and Dahua Lin. Mmbench: Is your multi-modal model an all-around player? , 2023.

Anas Awadalla, Le Xue, Oscar Lo, Manli Shu, Hannah Lee, Etash Guha, Sheng Shen, Mohamed Awadalla, Silvio Savarese, Caiming Xiong, et al. Mint-1t: Scaling open-source multimodal data by 10x: A multimodal dataset with one trillion tokens. , 37:36805–36828, 2024.

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. , 2025.

Lukas Blecher, Guillem Cucurull, Thomas Scialom, and Robert Stojnic. Nougat: Neural optical understanding for academic documents. , 2023.

Liyan Tang, Grace Kim, Xinyu Zhao, Thom Lake, Wenxuan Ding, Fangcong Yin, Prasann Singhal, Manya Wadhwa, Zeyu Leo Liu, Zayne Sprague, et al. Chartmuseum: Testing visual reasoning capabilities of large vision-language models. , 2025.

Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? , 2024.

Jierun Chen, Fangyun Wei, Jinjing Zhao, Sizhe Song, Bohuai Wu, Zhuoxuan Peng, S-H Gary Chan, and Hongyang Zhang. Revisiting referring expression comprehension evaluation in the era of large multimodal models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 513–524, 2025.

Core Team, Zihao Yue, Zhenru Lin, Yifan Song, Weikun Wang, Shuhuai Ren, Shuhao Gu, Shicheng Li, Peidian Li, Liang Zhao, Lei Li, Kainan Bao, Hao Tian, Hailin Zhang, Gang Wang, Dawei Zhu, Cici, Chenhong He, Bowen Ye, Bowen Shen, Zihan Zhang, Zihan Jiang, Zhixian Zheng, Zhichao Song, Zhenbo Luo, Yue Yu, Yudong Wang, Yuanyuan Tian, Yu Tu, Yihan Yan, Yi Huang, Xu Wang, Xinzhe Xu, Xingchen Song, Xing Zhang, Xing Yong, Xin Zhang, Xiangwei Deng, Wenyu Yang, Wenhan Ma, Weiwei Lv, Weiji Zhuang, Wei Liu, Sirui Deng, Shuo Liu, Shimao Chen, Shihua Yu, Shaohui Liu, Shande Wang, Rui Ma, Qiantong Wang, Peng Wang, Nuo Chen, Menghang Zhu, Kangyang Zhou, Kang Zhou, Kai Fang, Jun Shi, Jinhao Dong, Jiebao Xiao, Jiaming Xu, Huaqiu Liu, Hongshen Xu, Heng Qu, Haochen Zhao, Hanglong Lv, Guoan Wang, Duo Zhang, Dong Zhang, Di Zhang, Chong Ma, Chang Liu, Can Cai, and Bingquan Xia. Mimo-vl technical report, 2025.

Alex Fang, Albin Madappally Jose, Amit Jain, Ludwig Schmidt, Alexander Toshev, and Vaishaal Shankar. Data filtering networks. , 2023.

Enrico Fini, Mustafa Shukor, Xiujun Li, Philipp Dufter, Michal Klein, David Haldimann, Sai Aitharaju, Victor G Turrisi da Costa, Louis Béthune, Zhe Gan, et al. Multimodal autoregressive pre-training of large vision encoders. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 9641–9654, 2025.

Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. , 2024.

Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. , 2024.

Samir Yitzhak Gadre, Gabriel Ilharco, Alex Fang, Jonathan Hayase, Georgios Smyrnis, Thao Nguyen, Ryan Marten, Mitchell Wortsman, Dhruba Ghosh, Jieyu Zhang, et al. Datacomp: In search of the next generation of multimodal datasets. , 36:27092–27112, 2023.

Gemini Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M. Dai, Anja Hauth, Katie Millican, David Silver, Slav Petrov, Melvin Johnson, Ioannis Antonoglou, Julian Schrittwieser, Amelia Glaese, Jilin Chen, Emily Pitler, Timothy Lillicrap, Angeliki Lazaridou, Orhan Firat, James Molloy, Michael Isard, Paul R. Barham, Tom Hennigan, Benjamin Lee, Fabio Viola, Malcolm Reynolds, Yuanzhong Xu, Ryan Doherty, Eli Collins, Clemens Meyer, Eliza Rutherford, Erica Moreira, Kareem Ayoub, Megha Goel, George Tucker, Enrique Piqueras, Maxim Krikun, Iain Barr, Nikolay Savinov, Ivo Danihelka, Becca Roelofs, Anaïs White, Anders Andreassen, Tamara von Glehn, Lakshman Yagati, Mehran Kazemi, Lucas Gonzalez, Misha Khalman, Jakub Sygnowski, Alexandre Frechette, Charlotte Smith, Laura Culp, Lev Proleev, Yi Luan, Xi Chen, James Lottes, Nathan Schucher, Federico Lebron, Alban Rrustemi, Natalie Clay, Phil Crone, Tomas Kocisky, Jeffrey Zhao, Bartek Perz, Dian Yu, Heidi Howard, Adam Bloniarz, Jack W. Rae, Han Lu, Laurent Sifre, Marcello Maggioni, Fred Alcober, Dan Garrette, Megan Barnes, Shantanu Thakoor, Jacob Austin, Gabriel Barth-Maron, William Wong, Rishabh Joshi, Rahma Chaabouni, Deeni Fatiha, Arun Ahuja, Ruibo Liu, Yunxuan Li, Sarah Cogan, Jeremy Chen, Chao Jia, Chenjie Gu, Qiao Zhang, Jordan Grimstad, Ale Jakse Hartman, Martin Chadwick, Gaurav Singh Tomar, Xavier Garcia, Evan Senter, Emanuel Taropa, Thanumalayan Sankaranarayana Pillai, Jacob Devlin, Michael Laskin, Diego de Las Casas, Dasha Valter, Connie Tao, Lorenzo Blanco, Adrià Puigdomènech Badia, David Reitter, Mianna Chen, Jenny Brennan, Clara Rivera, Sergey Brin, Shariq Iqbal, Gabriela Surita, Jane Labanowski, Abhi Rao, Stephanie Winkler, Emilio Parisotto, Yiming Gu, Kate Olszewska, Yujing Zhang, Ravi Addanki, Antoine Miech, Annie Louis, Laurent El Shafey, Denis Teplyashin, Geoff Brown, Elliot Catt, Nithya Attaluri, Jan Balaguer, Jackie Xiang, Pidong Wang, Zoe Ashwood, Anton Briukhov, Albert Webson, Sanjay Ganapathy, Smit Sanghavi, Ajay Kannan, Ming-Wei Chang, Axel Stjerngren, Josip Djolonga, Yuting Sun, Ankur Bapna, Matthew Aitchison, Pedram Pejman, Henryk Michalewski, Tianhe Yu, Cindy Wang, Juliette Love, Junwhan Ahn, Dawn Bloxwich, Kehang Han, Peter Humphreys, Thibault Sellam, James Bradbury, Varun Godbole, Sina Samangooei, Bogdan Damoc, Alex Kaskasoli, Sébastien M. R. Arnold, Vijay Vasudevan, Shubham Agrawal, Jason Riesa, Dmitry Lepikhin, Richard Tanburn, Srivatsan Srinivasan, Hyeontaek Lim, Sarah Hodkinson, Pranav Shyam, Johan Ferret, Steven Hand, Ankush Garg, Tom Le Paine, Jian Li, Yujia Li, Minh Giang, Alexander Neitz, Zaheer Abbas, Sarah York, Machel Reid, Elizabeth Cole, Aakanksha Chowdhery, Dipanjan Das, Dominika Rogozińska, Vitaly Nikolaev, Pablo Sprechmann, Zachary Nado, Lukas Zilka, Flavien Prost, Luheng He, Marianne Monteiro, Gaurav Mishra, Chris Welty, Josh Newlan, Dawei Jia, Miltiadis Allamanis, Clara Huiyi Hu, Raoul de Liedekerke, Justin Gilmer, Carl Saroufim, Shruti Rijhwani, Shaobo Hou, Disha Shrivastava, Anirudh Baddepudi, Alex Goldin, Adnan Ozturel, Albin Cassirer, Yunhan Xu, Daniel Sohn, Devendra Sachan, Reinald Kim Amplayo, Craig Swanson, Dessie Petrova, Shashi Narayan, Arthur Guez, Siddhartha Brahma, Jessica Landon, Miteyan Patel, Ruizhe Zhao, Kevin Villela, Luyu Wang, Wenhao Jia, Matthew Rahtz, Mai Giménez, Legg Yeung, Hanzhao Lin, James Keeling, Petko Georgiev, Diana Mincu, Boxi Wu, Salem Haykal, Rachel Saputro, Kiran Vodrahalli, James Qin, Zeynep Cankara, Abhanshu Sharma, Nick Fernando, Will Hawkins, Behnam Neyshabur, Solomon Kim, Adrian Hutter, Priyanka Agrawal, Alex Castro-Ros, George van den Driessche, Tao Wang, Fan Yang, Shuo yiin Chang, Paul Komarek, Ross McIlroy, Mario Lučić, Guodong Zhang, Wael Farhan, Michael Sharman, Paul Natsev, Paul Michel, Yong Cheng, Yamini Bansal, Siyuan Qiao, Kris Cao, Siamak Shakeri, Christina Butterfield, Justin Chung, Paul Kishan Rubenstein, Shivani Agrawal, Arthur Mensch, Kedar Soparkar, Karel Lenc, Timothy Chung, Aedan Pope, Loren Maggiore, Jackie Kay, Priya Jhakra, Shibo Wang, Joshua Maynez, Mary Phuong, Taylor Tobin, Andrea Tacchetti, Maja Trebacz, Kevin Robinson, Yash Katariya, Sebastian Riedel, Paige Bailey, Kefan Xiao, Nimesh Ghelani, Lora Aroyo, Ambrose Slone, Neil Houlsby, Xuehan Xiong, Zhen Yang, Elena Gribovskaya, Jonas Adler, Mateo Wirth, Lisa Lee, Music Li, Thais Kagohara, Jay Pavagadhi, Sophie Bridgers, Anna Bortsova, Sanjay Ghemawat, Zafarali Ahmed, Tianqi Liu, Richard Powell, Vijay Bolina, Mariko Iinuma, Polina Zablotskaia, James Besley, Da-Woon Chung, Timothy Dozat, Ramona Comanescu, Xiance Si, Jeremy Greer, Guolong Su, Martin Polacek, Raphaël Lopez Kaufman, Simon Tokumine, Hexiang Hu, Elena Buchatskaya, Yingjie Miao, Mohamed Elhawaty, Aditya Siddhant, Nenad Tomasev, Jinwei Xing, Christina Greer, Helen Miller, Shereen Ashraf, Aurko Roy, Zizhao Zhang, Ada Ma, Angelos Filos, Milos Besta, Rory Blevins, Ted Klimenko, Chih-Kuan Yeh, Soravit Changpinyo, Jiaqi Mu, Oscar Chang, Mantas Pajarskas, Carrie Muir, Vered Cohen, Charline Le Lan, Krishna Haridasan, Amit Marathe, Steven Hansen, Sholto Douglas, Rajkumar Samuel, Mingqiu Wang, Sophia Austin, Chang Lan, Jiepu Jiang, Justin Chiu, Jaime Alonso Lorenzo, Lars Lowe Sjösund, Sébastien Cevey, Zach Gleicher, Thi Avrahami, Anudhyan Boral, Hansa Srinivasan, Vittorio Selo, Rhys May, Konstantinos Aisopos, Léonard Hussenot, Livio Baldini Soares, Kate Baumli, Michael B. Chang, Adrià Recasens, Ben Caine, Alexander Pritzel, Filip Pavetic, Fabio Pardo, Anita Gergely, Justin Frye, Vinay Ramasesh, Dan Horgan, Kartikeya Badola, Nora Kassner, Subhrajit Roy, Ethan Dyer, Víctor Campos, Alex Tomala, Yunhao Tang, Dalia El Badawy, Elspeth White, Basil Mustafa, Oran Lang, Abhishek Jindal, Sharad Vikram, Zhitao Gong, Sergi Caelles, Ross Hemsley, Gregory Thornton, Fangxiaoyu Feng, Wojciech Stokowiec, Ce Zheng, Phoebe Thacker, Çağlar Ünlü, Zhishuai Zhang, Mohammad Saleh, James Svensson, Max Bileschi, Piyush Patil, Ankesh Anand, Roman Ring, Katerina Tsihlas, Arpi Vezer, Marco Selvi, Toby Shevlane, Mikel Rodriguez, Tom Kwiatkowski, Samira Daruki, Keran Rong, Allan Dafoe, Nicholas FitzGerald, Keren Gu-Lemberg, Mina Khan, Lisa Anne Hendricks, Marie Pellat, Vladimir Feinberg, James Cobon-Kerr, Tara Sainath, Maribeth Rauh, Sayed Hadi Hashemi, Richard Ives, Yana Hasson, YaGuang Li, Eric Noland, Yuan Cao, Nathan Byrd, Le Hou, Qingze Wang, Thibault Sottiaux, Michela Paganini, Jean-Baptiste Lespiau, Alexandre Moufarek, Samer Hassan, Kaushik Shivakumar, Joost van Amersfoort, Amol Mandhane, Pratik Joshi, Anirudh Goyal, Matthew Tung, Andrew Brock, Hannah Sheahan, Vedant Misra, Cheng Li, Nemanja Rakićević, Mostafa Dehghani, Fangyu Liu, Sid Mittal, Junhyuk Oh, Seb Noury, Eren Sezener, Fantine Huot, Matthew Lamm, Nicola De Cao, Charlie Chen, Gamaleldin Elsayed, Ed Chi, Mahdis Mahdieh, Ian Tenney, Nan Hua, Ivan Petrychenko, Patrick Kane, Dylan Scandinaro, Rishub Jain, Jonathan Uesato, Romina Datta, Adam Sadovsky, Oskar Bunyan, Dominik Rabiej, Shimu Wu, John Zhang, Gautam Vasudevan, Edouard Leurent, Mahmoud Alnahlawi, Ionut Georgescu, Nan Wei, Ivy Zheng, Betty Chan, Pam G Rabinovitch, Piotr Stanczyk, Ye Zhang, David Steiner, Subhajit Naskar, Michael Azzam, Matthew Johnson, Adam Paszke, Chung-Cheng Chiu, Jaume Sanchez Elias, Afroz Mohiuddin, Faizan Muhammad, Jin Miao, Andrew Lee, Nino Vieillard, Sahitya Potluri, Jane Park, Elnaz Davoodi, Jiageng Zhang, Jeff Stanway, Drew Garmon, Abhijit Karmarkar, Zhe Dong, Jong Lee, Aviral Kumar, Luowei Zhou, Jonathan Evens, William Isaac, Zhe Chen, Johnson Jia, Anselm Levskaya, Zhenkai Zhu, Chris Gorgolewski, Peter Grabowski, Yu Mao, Alberto Magni, Kaisheng Yao, Javier Snaider, Norman Casagrande, Paul Suganthan, Evan Palmer, Geoffrey Irving, Edward Loper, Manaal Faruqui, Isha Arkatkar, Nanxin Chen, Izhak Shafran, Michael Fink, Alfonso Castaño, Irene Giannoumis, Wooyeol Kim, Mikołaj Rybiński, Ashwin Sreevatsa, Jennifer Prendki, David Soergel, Adrian Goedeckemeyer, Willi Gierke, Mohsen Jafari, Meenu Gaba, Jeremy Wiesner, Diana Gage Wright, Yawen Wei, Harsha Vashisht, Yana Kulizhskaya, Jay Hoover, Maigo Le, Lu Li, Chimezie Iwuanyanwu, Lu Liu, Kevin Ramirez, Andrey Khorlin, Albert Cui, Tian LIN, Marin Georgiev, Marcus Wu, Ricardo Aguilar, Keith Pallo, Abhishek Chakladar, Alena Repina, Xihui Wu, Tom van der Weide, Priya Ponnapalli, Caroline Kaplan, Jiri Simsa, Shuangfeng Li, Olivier Dousse, Fan Yang, Jeff Piper, Nathan Ie, Minnie Lui, Rama Pasumarthi, Nathan Lintz, Anitha Vijayakumar, Lam Nguyen Thiet, Daniel Andor, Pedro Valenzuela, Cosmin Paduraru, Daiyi Peng, Katherine Lee, Shuyuan Zhang, Somer Greene, Duc Dung Nguyen, Paula Kurylowicz, Sarmishta Velury, Sebastian Krause, Cassidy Hardin, Lucas Dixon, Lili Janzer, Kiam Choo, Ziqiang Feng, Biao Zhang, Achintya Singhal, Tejasi Latkar, Mingyang Zhang, Quoc Le, Elena Allica Abellan, Dayou Du, Dan McKinnon, Natasha Antropova, Tolga Bolukbasi, Orgad Keller, David Reid, Daniel Finchelstein, Maria Abi Raad, Remi Crocker, Peter Hawkins, Robert Dadashi, Colin Gaffney, Sid Lall, Ken Franko, Egor Filonov, Anna Bulanova, Rémi Leblond, Vikas Yadav, Shirley Chung, Harry Askham, Luis C. Cobo, Kelvin Xu, Felix Fischer, Jun Xu, Christina Sorokin, Chris Alberti, Chu-Cheng Lin, Colin Evans, Hao Zhou, Alek Dimitriev, Hannah Forbes, Dylan Banarse, Zora Tung, Jeremiah Liu, Mark Omernick, Colton Bishop, Chintu Kumar, Rachel Sterneck, Ryan Foley, Rohan Jain, Swaroop Mishra, Jiawei Xia, Taylor Bos, Geoffrey Cideron, Ehsan Amid, Francesco Piccinno, Xingyu Wang, Praseem Banzal, Petru Gurita, Hila Noga, Premal Shah, Daniel J. Mankowitz, Alex Polozov, Nate Kushman, Victoria Krakovna, Sasha Brown, MohammadHossein Bateni, Dennis Duan, Vlad Firoiu, Meghana Thotakuri, Tom Natan, Anhad Mohananey, Matthieu Geist, Sidharth Mudgal, Sertan Girgin, Hui Li, Jiayu Ye, Ofir Roval, Reiko Tojo, Michael Kwong, James Lee-Thorp, Christopher Yew, Quan Yuan, Sumit Bagri, Danila Sinopalnikov, Sabela Ramos, John Mellor, Abhishek Sharma, Aliaksei Severyn, Jonathan Lai, Kathy Wu, Heng-Tze Cheng, David Miller, Nicolas Sonnerat, Denis Vnukov, Rory Greig, Jennifer Beattie, Emily Caveness, Libin Bai, Julian Eisenschlos, Alex Korchemniy, Tomy Tsai, Mimi Jasarevic, Weize Kong, Phuong Dao, Zeyu Zheng, Frederick Liu, Fan Yang, Rui Zhu, Mark Geller, Tian Huey Teh, Jason Sanmiya, Evgeny Gladchenko, Nejc Trdin, Andrei Sozanschi, Daniel Toyama, Evan Rosen, Sasan Tavakkol, Linting Xue, Chen Elkind, Oliver Woodman, John Carpenter, George Papamakarios, Rupert Kemp, Sushant Kafle, Tanya Grunina, Rishika Sinha, Alice Talbert, Abhimanyu Goyal, Diane Wu, Denese Owusu-Afriyie, Cosmo Du, Chloe Thornton, Jordi Pont-Tuset, Pradyumna Narayana, Jing Li, Sabaer Fatehi, John Wieting, Omar Ajmeri, Benigno Uria, Tao Zhu, Yeongil Ko, Laura Knight, Amélie Héliou, Ning Niu, Shane Gu, Chenxi Pang, Dustin Tran, Yeqing Li, Nir Levine, Ariel Stolovich, Norbert Kalb, Rebeca Santamaria-Fernandez, Sonam Goenka, Wenny Yustalim, Robin Strudel, Ali Elqursh, Balaji Lakshminarayanan, Charlie Deck, Shyam Upadhyay, Hyo Lee, Mike Dusenberry, Zonglin Li, Xuezhi Wang, Kyle Levin, Raphael Hoffmann, Dan Holtmann-Rice, Olivier Bachem, Summer Yue, Sho Arora, Eric Malmi, Daniil Mirylenka, Qijun Tan, Christy Koh, Soheil Hassas Yeganeh, Siim Põder, Steven Zheng, Francesco Pongetti, Mukarram Tariq, Yanhua Sun, Lucian Ionita, Mojtaba Seyedhosseini, Pouya Tafti, Ragha Kotikalapudi, Zhiyu Liu, Anmol Gulati, Jasmine Liu, Xinyu Ye, Bart Chrzaszcz, Lily Wang, Nikhil Sethi, Tianrun Li, Ben Brown, Shreya Singh, Wei Fan, Aaron Parisi, Joe Stanton, Chenkai Kuang, Vinod Koverkathu, Christopher A. Choquette-Choo, Yunjie Li, TJ Lu, Abe Ittycheriah, Prakash Shroff, Pei Sun, Mani Varadarajan, Sanaz Bahargam, Rob Willoughby, David Gaddy, Ishita Dasgupta, Guillaume Desjardins, Marco Cornero, Brona Robenek, Bhavishya Mittal, Ben Albrecht, Ashish Shenoy, Fedor Moiseev, Henrik Jacobsson, Alireza Ghaffarkhah, Morgane Rivière, Alanna Walton, Clément Crepy, Alicia Parrish, Yuan Liu, Zongwei Zhou, Clement Farabet, Carey Radebaugh, Praveen Srinivasan, Claudia van der Salm, Andreas Fidjeland, Salvatore Scellato, Eri Latorre-Chimoto, Hanna Klimczak-Plucińska, David Bridson, Dario de Cesare, Tom Hudson, Piermaria Mendolicchio, Lexi Walker, Alex Morris, Ivo Penchev, Matthew Mauger, Alexey Guseynov, Alison Reid, Seth Odoom, Lucia Loher, Victor Cotruta, Madhavi Yenugula, Dominik Grewe, Anastasia Petrushkina, Tom Duerig, Antonio Sanchez, Steve Yadlowsky, Amy Shen, Amir Globerson, Adam Kurzrok, Lynette Webb, Sahil Dua, Dong Li, Preethi Lahoti, Surya Bhupatiraju, Dan Hurt, Haroon Qureshi, Ananth Agarwal, Tomer Shani, Matan Eyal, Anuj Khare, Shreyas Rammohan Belle, Lei Wang, Chetan Tekur, Mihir Sanjay Kale, Jinliang Wei, Ruoxin Sang, Brennan Saeta, Tyler Liechty, Yi Sun, Yao Zhao, Stephan Lee, Pandu Nayak, Doug Fritz, Manish Reddy Vuyyuru, John Aslanides, Nidhi Vyas, Martin Wicke, Xiao Ma, Taylan Bilal, Evgenii Eltyshev, Daniel Balle, Nina Martin, Hardie Cate, James Manyika, Keyvan Amiri, Yelin Kim, Xi Xiong, Kai Kang, Florian Luisier, Nilesh Tripuraneni, David Madras, Mandy Guo, Austin Waters, Oliver Wang, Joshua Ainslie, Jason Baldridge, Han Zhang, Garima Pruthi, Jakob Bauer, Feng Yang, Riham Mansour, Jason Gelman, Yang Xu, George Polovets, Ji Liu, Honglong Cai, Warren Chen, XiangHai Sheng, Emily Xue, Sherjil Ozair, Adams Yu, Christof Angermueller, Xiaowei Li, Weiren Wang, Julia Wiesinger, Emmanouil Koukoumidis, Yuan Tian, Anand Iyer, Madhu Gurumurthy, Mark Goldenson, Parashar Shah, MK Blake, Hongkun Yu, Anthony Urbanowicz, Jennimaria Palomaki, Chrisantha Fernando, Kevin Brooks, Ken Durden, Harsh Mehta, Nikola Momchev, Elahe Rahimtoroghi, Maria Georgaki, Amit Raul, Sebastian Ruder, Morgan Redshaw, Jinhyuk Lee, Komal Jalan, Dinghua Li, Ginger Perng, Blake Hechtman, Parker Schuh, Milad Nasr, Mia Chen, Kieran Milan, Vladimir Mikulik, Trevor Strohman, Juliana Franco, Tim Green, Demis Hassabis, Koray Kavukcuoglu, Jeffrey Dean, and Oriol Vinyals. Gemini: A family of highly capable multimodal models, 2023.

Team GLM, Aohan Zeng, Bin Xu, Bowen Wang, Chenhui Zhang, Da Yin, Diego Rojas, Guanyu Feng, Hanlin Zhao, Hanyu Lai, et al. Chatglm: A family of large language models from glm-130b to glm-4 all tools. , 2024.

OpenAI. Gpt-4o. .

Jiaxi Gu, Xiaojun Meng, Guansong Lu, Lu Hou, Niu Minzhe, Xiaodan Liang, Lewei Yao, Runhui Huang, Wei Zhang, Xin Jiang, et al. Wukong: A 100 million large-scale chinese cross-modal pre-training benchmark. , 35:26418–26431, 2022.

Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, et al. Hallusionbench: an advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14375–14385, 2024.

Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. , 2025.

Dong Guo, Faming Wu, Feida Zhu, Fuxing Leng, Guang Shi, Haobin Chen, Haoqi Fan, Jian Wang, Jianyu Jiang, Jiawei Wang, et al. Seed1. 5-vl technical report. , 2025.

Hongliang He, Wenlin Yao, Kaixin Ma, Wenhao Yu, Yong Dai, Hongming Zhang, Zhenzhong Lan, and Dong Yu. Webvoyager: Building an end-to-end web agent with large multimodal models. , 2024.

Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxiao Dong, Ming Ding, et al. Cogagent: A visual language model for gui agents. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14281–14290, 2024.

Wenyi Hong, Weihan Wang, Ming Ding, Wenmeng Yu, Qingsong Lv, Yan Wang, Yean Cheng, Shiyu Huang, Junhui Ji, Zhao Xue, et al. Cogvlm2: Visual language models for image and video understanding. , 2024.

Wenyi Hong\*, Yean Cheng\*, Zhuoyi Yang\*, Weihan Wang, Lefan Wang, Xiaotao Gu, Shiyu Huang, Yuxiao Dong, and Jie Tang. Motionbench: Benchmarking and improving fine-grained video motion understanding for vision language models, 2024.

Kairui Hu, Penghao Wu, Fanyi Pu, Wang Xiao, Yuanhan Zhang, Xiang Yue, Bo Li, and Ziwei Liu. Video-mmmu: Evaluating knowledge acquisition from multi-discipline professional videos. .

Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. Openai o1 system card. , 2024.

Mengdi Jia, Zekun Qi, Shaochen Zhang, Wenyao Zhang, Xinqiang Yu, Jiawei He, He Wang, and Li Yi. Omnispatial: Towards comprehensive spatial reasoning benchmark for vision language models. , 2025.

Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14*, pages 235–251. Springer, 2016.

Kimi Team, Angang Du, Bohong Yin, Bowei Xing, Bowen Qu, Bowen Wang, Cheng Chen, Chenlin Zhang, Chenzhuang Du, Chu Wei, Congcong Wang, Dehao Zhang, Dikang Du, Dongliang Wang, Enming Yuan, Enzhe Lu, Fang Li, Flood Sung, Guangda Wei, Guokun Lai, Han Zhu, Hao Ding, Hao Hu, Hao Yang, Hao Zhang, Haoning Wu, Haotian Yao, Haoyu Lu, Heng Wang, Hongcheng Gao, Huabin Zheng, Jiaming Li, Jianlin Su, Jianzhou Wang, Jiaqi Deng, Jiezhong Qiu, Jin Xie, Jinhong Wang, Jingyuan Liu, Junjie Yan, Kun Ouyang, Liang Chen, Lin Sui, Longhui Yu, Mengfan Dong, Mengnan Dong, Nuo Xu, Pengyu Cheng, Qizheng Gu, Runjie Zhou, Shaowei Liu, Sihan Cao, Tao Yu, Tianhui Song, Tongtong Bai, Wei Song, Weiran He, Weixiao Huang, Weixin Xu, Xiaokun Yuan, Xingcheng Yao, Xingzhe Wu, Xinhao Li, Xinxing Zu, Xinyu Zhou, Xinyuan Wang, Y. Charles, Yan Zhong, Yang Li, Yangyang Hu, Yanru Chen, Yejie Wang, Yibo Liu, Yibo Miao, Yidao Qin, Yimin Chen, Yiping Bao, Yiqin Wang, Yongsheng Kang, Yuanxin Liu, Yuhao Dong, Yulun Du, Yuxin Wu, Yuzhi Wang, Yuzi Yan, Zaida Zhou, Zhaowei Li, Zhejun Jiang, Zheng Zhang, Zhilin Yang, Zhiqi Huang, Zihao Huang, Zijia Zhao, Ziwei Chen, and Zongyu Lin. Kimi-vl technical report, 2025.

Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In *International conference on machine learning*, pages 19730–19742. PMLR, 2023.

Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, Limin Wang, and Yu Qiao. : A comprehensive multi-modal video understanding benchmark, 2023.

Qingyun Li, Zhe Chen, Weiyun Wang, Wenhai Wang, Shenglong Ye, Zhenjiang Jin, Guanzhou Chen, Yinan He, Zhangwei Gao, Erfei Cui, et al. Omnicorpus: A unified multimodal corpus of 10 billion-level images interleaved with text. , 2024.

Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. , 2023.

Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, Pan Zhang, Liangming Pan, Yu-Gang Jiang, Jiaqi Wang, Yixin Cao, and Aixin Sun. Mmlongbench-doc: Benchmarking long-context document understanding with visualizations, 2024.

Yan Ma, Linge Du, Xuyang Shen, Shaoxiang Chen, Pengfei Li, Qibing Ren, Lizhuang Ma, Yuchao Dai, Pengfei Liu, and Junjie Yan. One rl to see them all: Visual triple unified reinforcement learning, 2025.

Ahmed Masry, Mohammed Saidul Islam, Mahir Ahmed, Aayush Bajaj, Firoz Kabir, Aaryaman Kartha, Md Tahmid Rahman Laskar, Mizanur Rahman, Shadikur Rahman, Mehrad Shahmohammadi, Megh Thakkar, Md Rizwan Parvez, Enamul Hoque, and Shafiq Joty. Chartqapro: A more diverse and challenging benchmark for chart question answering, 2025.

Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. , 2024.

Runqi Qiao, Qiuna Tan, Guanting Dong, Minhui Wu, Chong Sun, Xiaoshuai Song, Zhuoma GongQue, Shanglin Lei, Zhe Wei, Miaoxuan Zhang, et al. We-math: Does your large multimodal model achieve human-like mathematical reasoning? , 2024.

Christopher Rawles, Sarah Clinckemaillie, Yifan Chang, Jonathan Waltz, Gabrielle Lau, Marybeth Fair, Alice Li, William Bishop, Wei Li, Folawiyo Campbell-Ajala, et al. Androidworld: A dynamic benchmarking environment for autonomous agents. , 2024.

Sahar Kazemzadeh, Vicente Ordonez, Mark Matten, and Tamara Berg. Referitgame: Referring to objects in photographs of natural scenes. In *Proceedings of the 2014 conference on empirical methods in natural language processing (EMNLP)*, pages 787–798, 2014.

Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, Florian Langer, Vyas Raina, et al. Zerobench: An impossible visual benchmark for contemporary large multimodal models. , 2025.

Christoph Schuhmann, Romain Beaumont, Richard Vencu, Cade Gordon, Ross Wightman, Mehdi Cherti, Theo Coombes, Aarush Katta, Clayton Mullis, Mitchell Wortsman, et al. Laion-5b: An open large-scale dataset for training next generation image-text models. , 35:25278–25294, 2022.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. , 2024.

Rulin Shao, Shuyue Stella Li, Rui Xin, Scott Geng, Yiping Wang, Sewoong Oh, Simon Shaolei Du, Nathan Lambert, Sewon Min, Ranjay Krishna, et al. Spurious rewards: Rethinking training signals in rlvr. , 2025.

Chenglei Si, Yanzhe Zhang, Zhengyuan Yang, Ruibo Liu, and Diyi Yang. Design2code: How far are we from automating front-end engineering?, 2024. , 3163, 2024.

Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 2021.

Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. , 2025.

Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, et al. Gemma 3 technical report. , 2025.

Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Austin Wang, Rob Fergus, Yann LeCun, and Saining Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal llms, 2024.

Weihan Wang, Qingsong Lv, Wenmeng Yu, Wenyi Hong, Ji Qi, Yan Wang, Junhui Ji, Zhuoyi Yang, Lei Zhao, Xixuan Song, et al. Cogvlm: Visual expert for pretrained language models. , 2023.

Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, et al. Lvbench: An extreme long video understanding benchmark. , 2024.

Fei Wang, Xingyu Fu, James Y Huang, Zekun Li, Qin Liu, Xiaogeng Liu, Mingyu Derek Ma, Nan Xu, Wenxuan Zhou, Kai Zhang, et al. Muirbench: A comprehensive benchmark for robust multi-image understanding. , 2024.

Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, et al. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. , 2024.

Maria Wang, Srinivas Sunkara, Gilles Baechler, Jason Lin, Yun Zhu, Fedir Zubach, Lei Shu, and Jindong Chen. Webquest: A benchmark for multimodal qa on web page sequences, 2024.

Bin Wang, Bojun Wang, Changyi Wan, Guanzhe Huang, Hanpeng Hu, Haonan Jia, Hao Nie, Mingliang Li, Nuo Chen, Siyu Chen, et al. Step-3 is large yet affordable: Model-system co-design for cost-effective decoding. , 2025.

Haochen Wang, Xiangtai Li, Zilong Huang, Anran Wang, Jiacong Wang, Tao Zhang, Jiani Zheng, Sule Bai, Zijian Kang, Jiashi Feng, et al. Traceable evidence enhanced visual grounded reasoning: Evaluation and methodology. , 2025.

Yijia Xiao, Edward Sun, Tianyu Liu, and Wei Wang. Logicvista: Multimodal llm logical reasoning benchmark in visual contexts, 2024.

Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Jing Hua Toh, Zhoujun Cheng, Dongchan Shin, Fangyu Lei, et al. Osworld: Benchmarking multimodal agents for open-ended tasks in real computer environments. , 37:52040–52094, 2025.

Hu Xu, Saining Xie, Xiaoqing Ellen Tan, Po-Yao Huang, Russell Howes, Vasu Sharma, Shang-Wen Li, Gargi Ghosh, Luke Zettlemoyer, and Christoph Feichtenhofer. Demystifying clip data. , 2023.

Yuhui Xu, Hanze Dong, Lei Wang, Doyen Sahoo, Junnan Li, and Caiming Xiong. Scalable chain of thoughts via elastic reasoning. , 2025.

Chun-Hsiao Yeh, Chenyu Wang, Shengbang Tong, Ta-Ying Cheng, Ruoyu Wang, Tianzhe Chu, Yuexiang Zhai, Yubei Chen, Shenghua Gao, and Yi Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. , 2025.

Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. Dapo: An open-source llm reinforcement learning system at scale. , 2025.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In *Proc. of Computer Vision and Pattern Recognition*, 2024.

Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, Yu Su, Wenhu Chen, and Graham Neubig. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. , 2024.

Sukmin Yun, Haokun Lin, Rusiru Thushara, Mohammad Qazim Bhat, Yongxin Wang, Zutao Jiang, Mingkai Deng, Jinhong Wang, Tianhua Tao, Junbo Li, et al. Web2code: A large-scale webpage-to-code dataset and evaluation framework for multimodal llms. , 2024.

Haotian Zhang, Pengchuan Zhang, Xiaowei Hu, Yen-Chun Chen, Liunian Li, Xiyang Dai, Lijuan Wang, Lu Yuan, Jenq-Neng Hwang, and Jianfeng Gao. Glipv2: Unifying localization and vision-language understanding. , 35:36067–36080, 2022.

Renrui Zhang, Dongzhi Jiang, Yichi Zhang, Haokun Lin, Ziyu Guo, Pengshuo Qiu, Aojun Zhou, Pan Lu, Kai-Wei Chang, Yu Qiao, et al. Mathverse: Does your multi-modal llm truly see the diagrams in visual math problems? In *European Conference on Computer Vision*, pages 169–186. Springer, 2024.

Yilun Zhao, Lujing Xie, Haowei Zhang, Guo Gan, Yitao Long, Zhiyuan Hu, Tongyan Hu, Weiyuan Chen, Chuhan Li, Junyang Song, Zhijian Xu, Chengye Wang, Weifeng Pan, Ziyao Shangguan, Xiangru Tang, Zhenwen Liang, Yixin Liu, Chen Zhao, and Arman Cohan. Mmvu: Measuring expert-level multi-discipline video understanding, 2025.

Wanrong Zhu, Jack Hessel, Anas Awadalla, Samir Yitzhak Gadre, Jesse Dodge, Alex Fang, Youngjae Yu, Ludwig Schmidt, William Yang Wang, and Yejin Choi. Multimodal c4: An open, billion-scale corpus of images interleaved with text. , 36:8958–8974, 2023.

Jinguo Zhu, Weiyun Wang, Zhe Chen, Zhaoyang Liu, Shenglong Ye, Lixin Gu, Hao Tian, Yuchen Duan, Weijie Su, Jie Shao, et al. Internvl3: Exploring advanced training and test-time recipes for open-source multimodal models. , 2025.

Chengke Zou, Xingang Guo, Rui Yang, Junyu Zhang, Bin Hu, and Huan Zhang. Dynamath: A dynamic visual benchmark for evaluating mathematical reasoning robustness of vision language models. , 2024.

# A Qualitative Examples

In this section, we demonstrate the capabilities and advantages of our model through various qualitative examples.

## A.1 UI Code Generation

![](images/5feb26a7e894b1268fc2f39b78d980994e809d71b28f8c3ec05e61fc3b7c078d.webp)

![](images/c067ba35ae5bff8c6cb223bcac7a85f37c429416e7fc5fe0fd0f8f8a6b738d4f.webp)

</div></td>
</tr>
<tr>
<td style="text-align: left;"><p><strong>Prompt:</strong> Please develop a similar-looking UI and provide the complete React component code. <strong>Model Response:</strong> <code>&lt;think&gt;</code>...<code>&lt;/think&gt;</code><code>&lt;answer&gt;</code></p>

![](images/b92f05fb319503dffd8d3dd336e3cd1cfa5317e50b5d15ee5353c98ba9e8e199.webp)

<p><code>&lt;/answer&gt;</code></p></td>
</tr>
</tbody>
</table>
<figcaption>Figure 7: A case showing the ability of generating the front-end code from a UI snapshot.</figcaption>
</figure>

## A.2 Video Description

![](images/f696aed617794a41c5c08c8fa3d538db39620fef316d51c97db041e397d68bc6.webp)

Figure 8: A case showing the ability of giving detailed and precise description for a video.

## A.3 Video Description (in Chinese)

![](images/f696aed617794a41c5c08c8fa3d538db39620fef316d51c97db041e397d68bc6.webp)

Figure 9: A case showing the ability of giving detailed and precise description for a video.

## A.4 Video QA

![](images/2333805eb299af4c9ef30b2ae2f3af70fc30b2d41e3fa9447c82e6b98e524cef.webp)

Figure 10: A case showing the ability of answering a question related to a video using perception, knowledge and reasoning.

## A.5 GUI Agent

![](images/6ec659d3db20e43cd6b95676070bcdd620242a3fa2ee63df19dda8e88cea0940.webp)

Figure 11: A case showing the ability of GUI recognition and operation.

## A.6 Chart QA

![](images/df09bfc82c220334891e04119309470f3a01bc21aa768c1bf81b97db3ae88bfc.webp)

Figure 12: A case showing the ability of chart understanding and question answering.

## A.7 Geolocation

![](images/542a9d0d8808ca0aa9422c5f881ca4faca81b02c6cf4dfb384b2db717cebf883.webp)

Figure 13: A case showing the ability of inferring the geographic position from a picture.

## A.8 OCR + Coding

![](images/51a88c84259807d8d74254ce81cc2616752a0f28d53e144c8cd9c9e69635c81f.webp)

Figure 14: A case showing the integrated ability of code recognition, debugging and correction.

## A.9 Chemistry Problem Solving

![](images/93703297b9e63e9de337d27cf8302155abcdbb8f01fde27b58a90f5d56828816.webp)

Figure 15: A case showing the ability of solving Chemistry problem.

## A.10 Math Problem Solving

![](images/a3ee183422d4aeb142df81da878cbed8ef54433d153f4c20e964c1e258c339d6.webp)

Figure 16: A case showing the ability of solving complex Math problem.

## A.11 Long Document Understanding

![](images/c56fe7d1a7b9347671b99fd234a26786f8ea4e1452b76133338091a629df8c2c.webp)

Figure 17: A case showing the ability of deeply interpreting a long document.

## A.12 Spatial Reasoning

![](images/5e528cf0a25665097899b788065035607ebec4a6be9a3284e821b80771d1a0b9.webp)

Figure 18: A case showing the ability of complex spatial reasoning.

## A.13 Visual Grounding

![](images/d9670139d5378564f31671fd5bdc9810b4d3e2c1a99d15e6d8030b42ec0b624e.webp)

![](images/414f9de2da1ad1547c0071cd47e5c3cfbcc9c10981fe577fc930f8fb2eed7d17.webp)

</div></td>
</tr>
<tr>
<td style="text-align: left;"><span><strong>Prompt:</strong> Tell me the position of the couple in the picture. The short-haired guy is wearing a pink top and blue shorts, and the girl is in a cyan dress. Answer in [x1,y1,x2,y2] format. <strong>Model Response:</strong> <code>&lt;think&gt;</code> The image contains multiple people. We need to find the specific couple where the short - haired guy is wearing a pink top and blue shorts, and the girl is in a cyan dress. First, we scan through all the individuals in the image to identify the person matching the description of the short-haired guy with a pink top and blue shorts. Once we locate him, we then look for the girl in a cyan dress near him. After identifying both of them precisely within the image, we determine their bounding box coordinates in the [x1,y1,x2,y2] format by measuring the left - most (x1), top - most (y1), right - most (x2), and bottom - most (y2) points of their combined area or individual areas if they are separate but clearly associated as a couple.<code>&lt;/think&gt;</code><code>&lt;answer&gt;</code> The position of the couple in the picture, where the short-haired guy is wearing a pink top and blue shorts, and the girl is in a cyan dress, is [835,626,931,883]. <code>&lt;/answer&gt;</code> </span></td>
</tr>
</tbody>
</table>
<figcaption>Figure 19: A case showing the ability of visual grounding.</figcaption>
</figure>

## A.14 Tool Using

![](images/098e1c148175250ef23d55b6e39dc750328f139eda23c865665c81afd8db897a.webp)

![](images/94a33b581ca34b1a870e1b3254b4e3453b146390d731fbe8e11142740cfd606c.webp)

![](images/82e66e2af5c0627996a94a4d46c243d4facdc0b9bd8b6441b2be69200909769f.webp)

</div></td>
</tr>
<tr>
<td style="text-align: left;"><p><strong>System Prompt:</strong></p>
<p># Tools</p>
<p>You may call one or more functions to assist with the user query.</p>
<p>You are provided with function signatures within &lt;tools&gt;&lt;/tools&gt; XML tags: &lt;tools&gt;{"name": "crop", "description": "Crop an image from an image url using the provided crop box and return the cropped image url.", "parameters": {"type": "object", "properties": {"img_url": {"type": "string", "description": "The image url of the target image."}, "box": {"type": "string", "description": "Crop box coordinates in thousandths. - Format: [x1, y1, x2, y2], each in 0-999."}}, "required": ["img_url", "box"]}}&lt;/tools&gt;</p>
<p>For each function call, output the function name and arguments within the following XML format: &lt;tool_call&gt;{function-name} &lt;arg_key&gt;{arg-key-1}&lt;/arg_key&gt; &lt;arg_value&gt;{arg-value-1}&lt;/arg_value&gt; &lt;arg_key&gt;{arg-key-2}&lt;/arg_key&gt; &lt;arg_value&gt;{arg-value-2}&lt;/arg_value&gt; ... &lt;/tool_call&gt;</p>
<p><strong>Prompt:</strong></p>
<p>金牌虾-虾仁玉米水饺的价格是多少？</p>
<p>&lt;url&gt;img_url_1&lt;/url&gt;</p>
<p><strong>Model Response:</strong> <code>&lt;think&gt;</code></p>
<p>用户现在需要找到金牌虾-虾仁玉米水饺的价格。首先看图片里的冷冻柜区域，可能需要放大查看商品标签。先调用crop工具，裁剪冷冻柜部分，特别是右边的冷冻柜，看是否有该商品的价格。先确定区域，冷冻柜在右侧，大概x1=700, y1=300, x2=999, y2=999？不对，看图片，冷冻柜是右侧的玻璃柜，所以先裁剪这个区域。然后看商品上的价格标签。所以先调用crop工具，box设为[700, 300, 999, 999]？或者更准确的，看图片中冷冻柜的位置，可能需要调整。再仔细看，图片右侧的冷冻柜，所以box可以是[630, 280, 999, 999]，这样能包含冷冻柜的商品。然后检查是否有金牌虾-虾仁玉米水饺的价格。所以先调用crop工具，裁剪该区域。</p>
<p><code>&lt;/think&gt;</code> </p>
<p>我将调用crop工具，裁剪图片中可能包含“金牌虾-虾仁玉米水饺”价格的区域（冷冻柜区域）以便进一步观察。</p>
<p>&lt;tool_call&gt;crop&lt;arg_key&gt;img_url&lt;/arg_key&gt;&lt;arg_value&gt;img_url_1&lt;/arg_value&gt;&lt;arg_key&gt;box&lt;/arg_key&gt;&lt;arg_value&gt;[630, 280, 999, 999]&lt;/arg_value&gt;&lt;/tool_call&gt;</p>
<p><strong>Observation:</strong></p>
<p>&lt;Observation_Image_1&gt; &lt;url&gt;img_url_2&lt;/url&gt;</p>
<p><strong>Model Response:</strong> <code>&lt;think&gt;</code></p>
<p>现在看裁剪后的图片，右侧冷冻柜里有“金牌虾 虾仁玉米水饺”的商品，需要找到对应的价格标签。看图片中该商品的价格，在商品下方或旁边的标签。观察图片，右侧冷冻柜中，金牌虾虾仁玉米水饺的价格标签显示为40.50元？或者再仔细看，可能需要放大该商品区域。所以再调用crop工具，裁剪右侧冷冻柜中金牌虾虾仁玉米水饺的具体区域，比如box为[720, 300, 990, 580]，这样能更清楚看到价格。</p>
<p><code>&lt;/think&gt;</code> </p>
<p>我将调用crop工具，进一步裁剪图片中“金牌虾-虾仁玉米水饺”所在的具体区域，以便清晰查看其价格。</p>
<p>&lt;tool_call&gt;crop&lt;arg_key&gt;img_url&lt;/arg_key&gt;&lt;arg_value&gt;img_url_1&lt;/arg_value&gt;&lt;arg_key&gt;box&lt;/arg_key&gt;&lt;arg_value&gt;[720, 300, 990, 580]&lt;/arg_value&gt;&lt;/tool_call&gt;</p>
<p><strong>Observation:</strong></p>
<p>&lt;Observation_Image_2&gt; &lt;url&gt;img_url_3&lt;/url&gt;</p>
<p><strong>Model Response:</strong> <code>&lt;think&gt;</code></p>
<p>现在看裁剪后的图片，右侧冷冻柜中“金牌虾 虾仁玉米水饺”的价格标签显示为40.50元。需要确认这个价格是否正确。从图片中可以看到，该商品下方的价格标签是40.50，所以可以确定价格是40.50元。</p>
<p><code>&lt;/think&gt;</code> </p>
<p>40.50元</p></td>
</tr>
</tbody>
</table>
<figcaption>Figure 20: A case showing the ability of tool using and visual reasoning.</figcaption>
</figure>

# B Evaluation Protocols and Instructions

## B.1 Evaluation Protocol of VLM Coding

To assess the HTML code generation capabilities of GLM-4.1V-Thinking and GLM-4.5V, we follow the “direct” evaluation setting described in Design2Code \[49\], omitting both text augmentation and self-revision steps. In contrast to \[49\], we employ `GPT-o4-mini` as the visual judge to compare each rendered HTML output against the corresponding UI reference screenshot. This choice is motivated by our empirical observation that `GPT-o4-mini` consistently produces similarity judgments that are more accurate and more closely aligned with human preferences than those obtained from CLIP, particularly in the presence of complex UI layouts. The scoring prompt provided to `GPT-o4-mini` is as follows:

    I will give you two images. The first is the reference, and the second is 
    generated from the first via code rendering. Please rate their similarity 
    from 0–100, where 0 means completely different and 100 means identical. 
    Provide the score inside a LaTeX \boxed{} and briefly explain your reasoning.

We take 80 as the score threshold for a faithful UI2Code reproduction and *report accuracy as the proportion of test cases meeting this criterion (score $\geq 80$)*. This choice is based on our observation that rendering differences in resolution, fonts, and other factors make a perfect score of $100$ impractical — almost all results would be judged “inconsistent,” distorting the evaluation. Human raters focus on overall layout, colors, and elements rather than pixel-level differences, and in our manual evaluation, cases with VLM-assigned scores $\geq 80$ were generally considered visually and functionally consistent with the reference.

## B.2 GUI Agent Instructions

To achieve optimal performance and reproduce the results presented in the paper when utilizing GLM-4.1V-Thinking or GLM-4.5V as a GUI Agent on mobile phones and computers, it is essential to follow the specific prompts and settings outlined in <https://github.com/zai-org/GLM-V/blob/main/examples/gui-agent/glm-41v/agent.md> (for GLM-4.1V-Thinking) or <https://github.com/zai-org/GLM-V/blob/main/examples/gui-agent/glm-45v/agent.md> (for GLM-4.5V).

## B.3 Visual Grounding Instructions

To reliably trigger the grounding behavior of GLM-4.5V or GLM-4.1V-Thinking and reproduce the evolution results reported in the paper, we suggest using prompts similar to the format shown below.:

- Help me to locate \<expr\> in the image and give me its bounding boxes.

- Please pinpoint the bounding box \[\[x1,y1,x2,y2\], …\] in the image as per the given description. \<expr\>

In the prompts, \<expr\> is the description of the target object, and the bracket style may vary (\[\], (), \<\>, {}, etc.). Each output bounding box will be a quadruple $[x_1,y_1,x_2,y_2]$ composed of the coordinates of the top-left and bottom-right corners, where each value is normalized by the image width (for x) or height (for y) and scaled by 1000.

# C Experimental Results of GLM-4.1V-9B-Thinking

The comparison of GLM-4.1V-9B-Thinking with baselines under 10B parameters is provided in Table 3. GLM-4.1V-9B-Thinking sets a new state-of-the-art across 23 out of 28 benchmarks among models under 10B parameters, including MiMo-VL \[12\], Kimi-VL \[33\], InternVL3 \[74\], and Qwen-VL series \[7\].

| **Task** | **Benchmark** | **GLM-4.1V , -9B-Thinking** | **Qwen2.5-VL , 7B** | **InternVL3 , 9B** | **Kimi-VL , A3B-Thinking** | **MiMo-VL , 7B-RL** | **Qwen2.5-VL , 72B** | **GPT-4o, 2024-11-20** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| General VQA | MMBench-V1.1-EN | **85.8** |  |  | \* | \* | <span style="color: demphcolor">88.0</span> | <span style="color: demphcolor">84.4\*</span> |
|  | MMBench-V1.1-CN | **84.7** | \* | \* | \* | \* | <span style="color: demphcolor">86.7\*</span> | <span style="color: demphcolor">83.2\*</span> |
|  | MMStar | **72.9** |  |  | \* | \* | <span style="color: demphcolor">70.8</span> | <span style="color: demphcolor">66.2\*</span> |
|  | BLINK | **65.1** | \* |  | \* |  | <span style="color: demphcolor">58.0\*</span> | <span style="color: demphcolor">66.4\*</span> |
|  | MUIRBENCH | **74.7** | \* |  | \* | \* | <span style="color: demphcolor">62.9\*</span> | <span style="color: demphcolor">69.7\*</span> |
| STEM | MMMU | **68.0** |  |  |  |  | <span style="color: demphcolor">70.2</span> | <span style="color: demphcolor">69.1\*</span> |
|  | MMMU-Pro | **57.1** |  | \* | \* | \* | <span style="color: demphcolor">51.1</span> | <span style="color: demphcolor">54.6\*</span> |
|  | VideoMMMU | **61.0** |  | \- | \- |  | <span style="color: demphcolor">60.2</span> | <span style="color: demphcolor">61.2\*</span> |
|  | AI2D | **87.9** | \* |  | \* |  | <span style="color: demphcolor">87.6\*</span> | <span style="color: demphcolor">84.8\*</span> |
|  | MathVista | 80.7 |  |  |  | **81.5** | <span style="color: demphcolor">74.8</span> | <span style="color: demphcolor">64.0\*</span> |
|  | WeMath | 63.8 | \* |  | \* | **66.3** | <span style="color: demphcolor">46.0\*</span> | <span style="color: demphcolor">44.4\*</span> |
| OCR & Chart | ChartQAPro | **59.5** | \* | \* | \* | \* | <span style="color: demphcolor">46.7\*</span> | <span style="color: demphcolor">49.4\*</span> |
|  | ChartMuseum | **48.8** | \* | \* | \* | \* | <span style="color: demphcolor">39.6\*</span> | <span style="color: demphcolor">42.7\*</span> |
|  | OCRBench | 84.2 | \* | **87.7** | \* |  | <span style="color: demphcolor">85.1\*</span> | <span style="color: demphcolor">81.1\*</span> |
| Long Document | MMLongBench-Doc | **42.4** | \* | \* |  | \* | <span style="color: demphcolor">35.2\*</span> | <span style="color: demphcolor">41.0\*</span> |
| Visual Grounding | RefCOCO-avg (val) | 87.4 | $^{\dagger}$ |  | \- | **89.6** | <span style="color: demphcolor">90.2$^{\dagger}$</span> | \- |
| GUI Agents | OSWorld | **14.9** | \* | \* |  | \* | <span style="color: demphcolor">8.8</span> | <span style="color: demphcolor">5.0$^{\dagger}$</span> |
|  | AndroidWorld | **41.7** | $^{\dagger1}$ | \* | \- | \* | <span style="color: demphcolor">35.0</span> | <span style="color: demphcolor">34.5$^{\dagger 2}$</span> |
|  | WebVoyageSom | **69.0** | \* | \* | \* | \* | <span style="color: demphcolor">40.4\*</span> | <span style="color: demphcolor">59.4\*</span> |
|  | Webquest-SingleQA | **72.1** | \* | \* | \* | \* | <span style="color: demphcolor">60.5\*</span> | <span style="color: demphcolor">57.0\*</span> |
|  | Webquest-MultiQA | **54.7** | \* | \* | \* | \* | <span style="color: demphcolor">52.1\*</span> | <span style="color: demphcolor">52.8</span> |
| Coding | Design2Code | **64.7** | \* | \* | \* | \* | <span style="color: demphcolor">41.9\*</span> | <span style="color: demphcolor">35.3\*</span> |
|  | Flame-React-Eval | **72.5** | \* | \* | \* | \* | <span style="color: demphcolor">46.3\*</span> | <span style="color: demphcolor">75.0\*</span> |
| Video Understanding | VideoMME (w/o) | **68.2** |  |  |  |  | <span style="color: demphcolor">73.3</span> | <span style="color: demphcolor">71.9</span> |
|  | VideoMME (w/) | **73.6** |  |  |  | \* | <span style="color: demphcolor">79.1</span> | <span style="color: demphcolor">77.2</span> |
|  | MMVU | **59.4** |  | \- | \- | \* | <span style="color: demphcolor">62.9</span> | <span style="color: demphcolor">61.4\*</span> |
|  | LVBench | 45.1 | **45.3** | \- | \- | \* | <span style="color: demphcolor">47.3</span> | <span style="color: demphcolor">48.9</span> |
|  | MotionBench | **59.0** | \- | \- | \- | \* | \- | <span style="color: demphcolor">58.0\*</span> |

Tested with a predefined set of marks (SoM).

Tested with the input of screenshot and accessibility tree.

[^1]: https://github.com/vllm-project/vllm

[^2]: https://github.com/sgl-project/sglang
