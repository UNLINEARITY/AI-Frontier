---
id: deepseek:deepseek-vl2-mixture-of-experts-vision-language-models-for-advanced-multimodal-understanding
title: DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding
source_url: https://github.com/deepseek-ai/DeepSeek-VL2
source_sha256: cff2bd0ad1656769d7447f0e3cf3a1885902333894f123bdac27fce05c97459e
ocr_sha256: 2c4e4010e840a913345b9e0990ec4f3a2beae4c45520379a47c982a7d36396e7
---

# DeepSeek-VL2: Mixture-of-Experts Vision-Language Models for Advanced Multimodal Understanding

Zhiyu Wu\*, Xiaokang Chen\*, Zizheng Pan\*, Xingchao Liu\*, Wen Liu\*,†, Damai Dai, Huazuo Gao, Yiyang Ma, Chengyue Wu, Bingxuan Wang, Zhenda Xie, Yu Wu, Kai Hu, Jiawei Wang, Yaofeng Sun, Yukun Li, Yishi Piao, Kang Guan, Aixin Liu, Xin Xie, Yuxiang You, Kai Dong, Xingkai Yu, Haowei Zhang, Liang Zhao, Yisong Wang, Chong Ruan‡

DeepSeek-AI

## Abstract

We present DeepSeek-VL2, an advanced series of large Mixture-of-Experts (MoE) Vision-Language Models that significantly improves upon its predecessor, DeepSeek-VL, through two key major upgrades. For the vision component, we incorporate a dynamic tiling vision encoding strategy designed for processing high-resolution images with different aspect ratios. For the language component, we leverage DeepSeekMoE models with the Multi-head Latent Attention mechanism, which compresses Key-Value cache into latent vectors, to enable efficient inference and high throughput. Trained on an improved vision-language dataset, DeepSeek-VL2 demonstrates superior capabilities across various tasks, including but not limited to visual question answering, optical character recognition, document/table/chart understanding, and visual grounding. Our model series is composed of three variants: DeepSeek-VL2-Tiny, DeepSeek-VL2-Small and DeepSeek-VL2, with 1.0B, 2.8B and 4.5B activated parameters respectively. DeepSeek-VL2 achieves competitive or state-of-the-art performance with similar or fewer activated parameters compared to existing open-source dense and MoE-based models. Codes and pre-trained models are publicly accessible at https://github.com/deepseek-ai/DeepSeek-VL2.

![](images/d4cee98c7e4ec4935c2f935e34264d8c5db7253c90f7d18c02add8109486aff5.webp)  
Figure 1 | Average performance vs. activated parameters among different open-source models. We average the accuracy of MMBench v1.1, MMStar, MMMU (Val), MathVista (TestMini), AI2D (Test), and OCRBench. The scores of OCRBench are divided by 10 to scale them to [0, 100].

∗: Core contributors. †: Project lead. ‡: Corresponding author.

## Contents

1 Introduction 3   
2 Model Architecture 4   
3 Data Construction 6   
3.1 Vision-Language Alignment Data . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6   
3.2 Vision-Language Pretraining Data . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6   
3.3 Supervised Fine-tuning Data. 8   
4 Training Methodology 9   
4.1 Training Pipelines. 9   
4.2 Hyperparameters and Infrastructures. 10   
5 Evaluation 11   
5.1 Multimodal Performance. 11   
5.2 Qualitative Study. 12   
6 Conclusion 20

## 1 Introduction

Large Vision-Language Models (VLMs) have emerged as a transformative force in artificial intelligence $[15, 54, 59, 63, 83, 88, 94]$, extending the remarkable capabilities of Large Language Models (LLMs) to seamlessly process both visual and textual information. This advancement has dramatically expanded the potential for AI systems to tackle complex real-world applications that require multimodal understanding.

In this technical report, we present DeepSeek-VL2, a new series of open-source Vision-Language Models that leverages the Mixture-of-Experts (MoE) architecture to achieve substantial improvements in both performance and efficiency compared to its predecessor, DeepSeek-VL $[59]$. Our advancements center around three key aspects: (1) a dynamic, high-resolution vision encoding strategy that enhances visual understanding, (2) an optimized language model architecture that significantly improves both training and inference efficiency, and (3) a refined vision-language data construction pipeline that not only boosts overall performance but also extends model capabilities to new areas such as precise visual grounding.

For the vision component, we introduce a dynamic tiling vision encoding strategy that efficiently processes high-resolution images of varying aspect ratios. This approach improves over DeepSeek-VL's hybrid vision encoder, which extracted features from images at two fixed resolutions (384 × 384 and 1024 × 1024). Our approach avoids the limitations of the old fixed-size encoder and excels in tasks requiring ultra-high resolution, including visual grounding, document/table/chart analysis, and detailed feature extraction, while maintaining a manageable number of visual tokens. Drawing inspiration from established slicing-tile methods, our system dynamically segments high-resolution inputs into local tiles, processes each tile through a shared vision transformer, and seamlessly integrates the extracted features within the language model. This design preserves the advantages of vision transformers with local attention, enabling rich feature extraction without the quadratic computational scaling typically associated with increasing image resolutions.

For the language component, we leverage DeepSeek language models $[20, 53]$, featuring the Multi-head Latent Attention (MLA) mechanism. MLA significantly reduces computational cost by compressing the Key-Value (KV) cache into a latent vector, resulting in faster inference and increased throughput capacity. We further enhance efficiency through the DeepSeekMoE framework $[20, 86]$, which employs sparse computation techniques. Our model series adopt three MoE variants, 3B, 16B, and 27B. These LLMs have 0.57B, 2.4B, and 4.1B activated parameters respectively.

We also greatly enhance our vision-language training data in terms of quality, quantity, and diversity. This comprehensive dataset enables better generalization and performance across a broad spectrum of tasks, including Visual Question Answering (VQA), Optical Character Recognition (OCR), document/table/chart understanding, visual reasoning, and general chatbot applications. The improved training data has also enabled new abilities such as visual grounding and Graphical User Interface (GUI) perception.

In summary, DeepSeek-VL2 marks a substantial leap forward in large-scale Mixture-of-Experts Vision-Language modeling. Through a new visual processing strategy and an optimized language model, we develop a series of models that balances performance with efficiency. By open-sourcing the pre-trained models, we aim to accelerate progress in the field and promote collaborative research advancement.

![](images/8e4dea302e301c04b72450c29b700d3f597f4347b95915020577be46529bd6c2.webp)  
Figure 2 | Overview of DeepSeek-VL2. The overall structure is a llava-style architecture, which includes a vision encoder, a VL adaptor, and a MoE-based LLM.

## 2 Model Architecture

DeepSeek-VL2 consists of three core modules: (1) a vision encoder, (2) a vision-language adaptor, and (3) a Mixture-of-Experts language model. Building upon the decoder-only LLaVA-style $[54]$ architecture of its predecessor, DeepSeek-VL2 introduces two major advancements: a dynamic tiling strategy and a DeepSeekMOE $[20, 86]$ language model featuring Multi-head Latent Attention $[53]$. These innovations enable more efficient processing of both high-resolution visual inputs and text data.

Dynamic Tiling Strategy. The original DeepSeek-VL employed a hybrid vision encoder combining SigLIP $[106]$ for coarse-grained feature extraction at $384 \times 384$ resolution and SAM-B $[35]$ for fine-grained feature extraction at $1024 \times 1024$ resolution. While this fusion approach generated rich visual representations suitable for various vision-language tasks, it was limited by the fixed $1024 \times 1024$ resolution constraint. This limitation is particularly challenging for processing images with larger resolutions and extreme aspect ratios, such as those found in InfographicVQA $[67]$, dense OCR, and detailed visual grounding tasks.

Inspired by recent advances in VLMs [16, 21, 55], we implement a dynamic tiling strategy by splitting a high-resolution image into tiles. This approach enables the efficient processing of different high-resolution images with varying aspect ratios using a single SigLIP-SO400M-384 vision encoder [106]. The pre-trained SigLIP operates at a base resolution of $384 \times 384$. To accommodate different aspect ratios, we define a set of candidate resolutions: $C_R = \{(m \cdot 384, n \cdot 384) \mid m \in \mathbb{N}, n \in \mathbb{N}, 1 \leq m, n, mn \leq 9\}$, where $m : n$ represents the aspect ratio. For an input image of size $(H, W)$, we calculate the padding area required for resizing $^1$ it to each candidate resolution in $C_R$. We select the resolution $(m_i \cdot 384, n_i \cdot 384)$ that minimizes the padding area.

1 We first resize the original image until its long side matches the target resolution, then pad the other dimension while maintaining the original aspect ratio. The resized image is then divided into $m_i \times n_i$ local tiles of $384 \times 384$ pixels, plus one global thumbnail tile. The SigLIP-SO400M-384 vision encoder processes all $(1 + m_i \times n_i)$ tiles, yielding $27 \times 27 = 729$ visual embeddings of 1152 dimensions per tile. For computational efficiency and context length management, we disable the dynamic tiling strategy when processing multiple ( $>2$ ) images.

![](images/24651363b3ac2790a3b0bded0904da0cd754cc62482f4c9a5640f3284869c97f.webp)  
Figure 3 | Illustration of dynamic tiling strategy in DeepSeek-VL2. By dividing images into multiple tiles, DeepSeek-VL2 achieves stronger fine-grained understanding capabilities compared to DeepSeek-VL.

Table 1 | Architectural configuration for DeepSeek-VL2. We list the hyperparameters of the architecture along with the details related to the mixture-of-expert training.

<table><tr><td></td><td>DeepSeek-VL2-Tiny</td><td>DeepSeek-VL2-Small</td><td>DeepSeek-VL2</td></tr><tr><td>Vocabulary size</td><td>129,280</td><td>102,400</td><td>129,280</td></tr><tr><td>Embedding size</td><td>1,280</td><td>2,048</td><td>2,560</td></tr><tr><td>#Attention heads</td><td>10</td><td>16</td><td>32</td></tr><tr><td>#Layers</td><td>12</td><td>27</td><td>30</td></tr><tr><td>Attention</td><td>Multi-Head Attention</td><td>MLA (rank=512)</td><td>MLA (rank=512)</td></tr><tr><td>#Routed experts</td><td>64</td><td>64</td><td>72</td></tr><tr><td>#Shared experts</td><td>2</td><td>2</td><td>2</td></tr><tr><td>Top-K for expert selection</td><td>6</td><td>6</td><td>6</td></tr><tr><td>Routing function</td><td>Softmax</td><td>Softmax</td><td>Sigmoid</td></tr><tr><td>Expert correction bias</td><td>×</td><td>×</td><td>√</td></tr></table>

Vision-Language Adaptor. Following visual tile processing, we implement a $2 \times 2$ pixel shuffle operation to compress each tile's visual tokens from $27 \times 27$ to $14 \times 14 = 196$ tokens. We then introduce three special tokens when processing the $(1 + m_{i} \times n_{i})$ tiles. For the global thumbnail tile $(14 \times 14)$, we add 14 <tile\_newline> tokens to the end of each row, resulting in a total number of $14 \times 15 = 210$ tokens. For the $m_{i} \times n_{i}$ local tiles, which are arranged in a 2D grid of shape $(m_{i} \cdot 14, n_{i} \cdot 14)$, we append $m_{i} \cdot 14 <tile_newline>$ tokens at the end of the final column to indicate the end of a row of all the local tiles. Additionally, a <view\_separator> token is inserted between the global thumbnail tile and the local tiles. The complete visual sequence contains $210 + 1 + m_{i} \cdot 14 \times (n_{i} \cdot 14 + 1)$ visual tokens, which are subsequently projected into the language model's embedding space using a two-layer multilayer perceptron (MLP). A visual illustration of our dynamic tiling strategy is shown in Figure 3.

DeepSeekMoE LLM. Our language model is based on DeepSeekMoE $[20, 86]$, which incorporates the Multi-head Latent Attention mechanism $[53]$. MLA enhances inference efficiency by compressing the Key-Value cache into a latent vector, enabling increased throughput capacity. The model also incorporates a MoE architecture $[20]$ allowing for efficient inference through sparse computation. During MoE training, we introduce a global bias term $[86]$ for each expert to cost-effectively improve load balancing between experts. DeepSeek-VL2 comes in three variants with the following model sizes: 1.0B, 2.8B and 4.5B. Complete architectural specifications can be found in Table 1.

## 3 Data Construction

We build a comprehensive Vision-Language dataset from diverse sources for DeepSeek-VL2. The training process is structured into three distinct stages: (1) VL alignment, (2) VL pretraining, and (3) supervised fine-tuning (SFT). In the following parts, we provide descriptions of the data used in each stage.

### 3.1 Vision-Language Alignment Data

The alignment stage focuses on training the MLP connector to bridge the pretrained visual encoder and the LLM. For this initial warmup phase, we utilize ShareGPT4V $[12]$, a dataset containing approximately 1.2M caption and conversation samples.

### 3.2 Vision-Language Pretraining Data

Following DeepSeek-VL $[59]$, our pretraining data combines vision-language (VL) and text-only data to maintain a balance between VL capabilities and text-only performance. For DeepSeek-VL2, we maintain a ratio of around 70% VL data to 30% text-only data, with the latter sourced directly from our base LLM pretraining corpus. In the following, we categorize the VL data into several groups and describe their details.

Interleaved image-text data. Our data collection begins with several open-sourced datasets, including WIT [79], WikiHow [38], and 30% random samples from OBELICS [41]. This specific mixing ratio was determined through preliminary experiments with DeepSeek-VL2-Tiny. To enhance multilingual capabilities, we supplemented the predominantly English datasets with Chinese content extracted from Wanjuan [29]. Additionally, we developed an in-house collection to expand coverage of general real-world knowledge.

Image captioning data. Image captions represent fundamental data in VLM training, providing direct alignment between visual and textual information. We initially leveraged diverse open-source datasets $[8, 25, 28, 36, 37, 39, 40, 48, 50, 51, 73, 78, 80, 82]$. However, our preliminary analysis revealed severe quality variations across these datasets, ranging from dense, accurate captions generated by advanced VLMs to problematic cases with brief descriptions, mismatched text pairs, or obvious hallucinations. To address these quality inconsistencies, we developed a comprehensive image captioning pipeline that considers: (1) OCR hints, (2) meta information (e.g., location, camera settings), and (3) relevant original captions as prompts. Using an in-house captioner, we recaption the images following prompting strategies similar to PixelProse $[78]$, employing varied instructions to guide the VLM's caption generation.

Despite the overall improvement in caption quality, we observed repetition issues in the large-scale annotation pipelines. To mitigate this, we implemented a quality control pipeline using DeepSeek Chat $[53]$ to score all captions simply based on their writing quality. In practice, this approach is both efficient and effective in filtering out low-quality captions.

Optical character recognition data. To develop OCR capabilities, we used open-source datasets including LaTeX OCR $[7]$ and 12M RenderedText $[93]$. We combined these datasets with an extensive in-house OCR dataset covering diverse document types. Currently, our in-house dataset mainly focuses on English and Chinese character recognition. We plan to expand to other languages in our future work.

Visual question-answering (QA) data. In our early exploration, we found general QA data clearly benefits model pretraining. Consequently, we developed a comprehensive visual QA dataset consisting of the following categories:

\- General VQA. We inherit the general VQA data from DeepSeek-VL. For more details, please refer to [59].

\- Table, chart and document understanding. We adopt PubTabNet [112], FinTabNet [111] and Docmatix [42] to enhance document comprehension capabilities.

\- Web-to-code and plot-to-Python generation. We leverage Websight [44] for webpage-to-code abilities and Python plots obtained from public Jupyter notebooks, following DeepSeek-VL. We enhance this dataset by replicating a portion of Websight using DeepSeek V2.5. We also exploit Python plot codes generated by DeepSeek V2.5 to mitigate the noises in the plot-to-code data.

\- QA with visual prompt. We follow [9] to construct visual prompt understanding data by overlaying various visual indicators (arrows, boxes, circles, and scribbles) onto images from [9, 89, 90]. We then created QA pairs focusing on objects highlighted by these visual prompts.

Visual grounding data. We construct our visual grounding dataset from [71, 75]. For each image's object detection annotations, we structure the data as follows:

\- Prompt: Locate $<|\text{ref}|><\text{query}><|/\text{ref}|>$ in the given image.

\- Response: $<|\text{ref}|><\text{query}><|/\text{ref}|><|\text{det}|>[[x1, y1, x2, y2],...]<|/\text{det}|>$

during training, the question prompts are randomly sampled from a candidate pool during training. <|ref|>, <|/ref|>, <|det|>, <|/det|> are special tokens. <query> is a placeholder for either the category name (e.g., "car") or description of the object (e.g., "the leftmost person"). [[x1, y1, x2, y2], ...] is a list of bounding boxes, where each bounding box corresponds to an object's position. The coordinates x1, y1 and x2, y2 specify the top-left and bottom-right corners respectively, normalized to values between 0 and 999 according to the resolution of the image. We also construct negative samples where queried objects are intentionally absent from the images to enhance the robustness of the model.

Grounded conversation data. We derived our grounded conversation dataset from [71], structured in the following format:

\- Prompt: $<|grounding|>$ Can you describe the content of the image?

\- Response: Two $<|\text{ref}|>$ dogs $<|/\text{ref}|><|\text{det}|>[[x1, y1, x2, y2], \ldots] <|\text{det}|>$ are running on the grass.

As in other visual grounding data, $<|grounding|>,<|ref|>,<|/ref|>,<|det|>,<|/det|>$ are special tokens and x1, y1, x2, y2 is subject to the same normalization scheme.

### 3.3 Supervised Fine-tuning Data

Our SFT data combines a diverse collection of open-sourced datasets with high-quality in-house QA pairs. Below, we detail our efforts to enhance the quality of our SFT dataset.

General visual question-answering. While public visual QA datasets are diverse $[9, 10, 27, 31, 43, 47, 74]$, they often suffer from three main limitations: (1) short responses, (2) poor OCR quality, and (3) hallucinated content. To address these issues, we regenerate responses by jointly considering the original questions, images, and OCR information. Our experiments demonstrate that this approach produces more comprehensive and accurate results. During development, we observed that an early version of DeepSeek-VL2, particularly the Tiny variant, occasionally inserted English words inappropriately in Chinese responses. This issue was not present in our larger models, suggesting it stemmed from limited model capacity and an imbalance between English and Chinese data in the visual-language pretraining stage. To address this limitation in our smaller model, we developed an in-house Chinese QA dataset with diverse image descriptions and single/multi-round conversations. This dataset helps to mitigate the language mixing issue. Furthermore, we created an extra in-house dataset to complement real-world and cultural visual knowledge, including anime, memes, cuisine and art.

OCR and document understanding. Thanks to our advanced image captioning pipeline, DeepSeek-VL2 already demonstrates superior OCR capabilities compared to other state-of-the-art VLMs. Therefore, rather than further enhancing OCR performance during the SFT stage, we focused on cleaning existing open-source datasets $[24, 31, 43, 66, 67, 77, 92, 104]$ by removing samples with poor OCR quality. For document understanding, we curated a diverse subset of document pages from our in-house data. We then generate multi-round conversational QA pairs specific to document comprehension. Early results indicate that this approach improves document-based interactions.

Table and chart understanding. We enhanced table-based QA data by regenerating responses for all public datasets $[14, 49]$ based on their original questions except Cauldron $[43]$, which already exhibits high quality. Similar to our OCR capabilities developed during VL pretraining, our model demonstrated strong performance in chart understanding without requiring additional efforts.

Reasoning, logic, and mathematics. We enhance public reasoning-focused datasets $[17, 43, 61, 76, 102, 109]$ with more detailed reasoning processes and standardize response formats which puts the final answer at the end of the response. We observe that detailed responses are less effective when training smaller VLMs. In our exploration, DeepSeek-VL2-Tiny shows better performance with more concise responses.

Textbook and academic questions. We build an internal dataset focused on textbooks from our document collection. This dataset primarily emphasizes college-level contents across multiple academic disciplines.

Web-to-code and plot-to-Python generation. We expand our in-house dataset for web code and Python plot code beyond what was used during pretraining. For open-source datasets, we improve their quality by regenerating their answers.

Visual grounding. We develop our visual grounding dataset using data from $[2, 23, 64, 85, 101, 110]$. To boost model capabilities, we translate query phrases into Chinese and create additional negative samples. We also add in-context visual grounding data, where the task involves locating objects of the same category across multiple images, given a reference object highlighted by a rectangle or ellipse in a reference image. The data format follows this structure:

\- Prompt: <|grounding|>The first image shows <object>.Please identify the object of the same category in the second image.

\- Response: $<|\text{ref}|><\text{description}><|/\text{ref}|><|\text{det}|>[[x1, y1, x2, y2]]<|/\text{det}|>$

In this format, $<|grounding|>,<|ref|>,<|/ref|>,<|det|>,<|/det|>$ are special tokens. The <object> placeholder represents phrases like "an object within the red bounding box" while <description> is the model's description of the detected object (e.g., "cat").

Grounded conversation. We construct our grounded conversation data using [62, 72] to further enhance the model's capabilities established during the pretraining phase.

Text-Only datasets. To maintain the language ability of the model, we also use text-only instruction-tuning datasets $[4, 6, 18, 19, 68, 70, 84, 91, 98]$ during the SFT stage.

## 4 Training Methodology

### 4.1 Training Pipelines

DeepSeek-VL2 is trained through a three-stage pipeline: (1) an initial stage where we train the vision encoder and vision-language adaptor MLP while keeping the language model fixed, using image-text paired data detailed in Section 3.1, (2) a pretraining stage where we conduct vision-language pre-training using the data described in Section 3.2, and (3) a fine-tuning stage where we perform supervised fine-tuning with the data outlined in Section 3.3. In both the pretraining and fine-tuning stages, all model parameters, including the vision encoder, vision-language adaptor, and language model, are unlocked and trained simultaneously. Throughout all stages, we emphasize visual understanding capabilities and compute the next token prediction loss exclusively on the text tokens.

Vision-Language Alignment. Building upon pre-trained language models (DeepSeekMoE 3B/16B/27B), our primary objective is to establish robust connections between visual features and language features. This alignment enables the pre-trained language model to effectively handle visual inputs. Unlike previous approaches $[54, 59]$, which maintain fixed pretrained vision encoders and language models, we adapt the fixed-resolution vision encoder to accommodate dynamic high-resolution images. In this stage, we optimize both the vision encoder and vision-language adaptor while keeping the language model frozen.

Vision-Language Pre-training. After establishing the vision-language alignment in the embedding space, we dedicate the majority of our computational resources to vision-language pre-training. This stage focuses on developing comprehensive joint vision-language knowledge across diverse tasks. We unfreeze all parameters, including the vision encoder, vision-language adaptor MLP, and DeepSeekMoE LLM, to enable full model optimization. Using approximately 800B image-text tokens (Section 3.2), this stage significantly enhances the model's multimodal understanding capabilities while maintaining most of its language capabilities.

Table 2 | Hyperparameters for training DeepSeek-VL2. The Step LR Scheduler divides the learning rate by $\sqrt{10}$ at 50% and 75% of the total training steps.

<table><tr><td></td><td colspan="3">DeepSeek-VL2-Tiny</td><td colspan="3">DeepSeek-VL2-Small</td><td colspan="3">DeepSeek-VL2</td></tr><tr><td>Total parameters (LLM)</td><td colspan="3">3B</td><td colspan="3">16B</td><td colspan="3">27B</td></tr><tr><td>Activated parameters (LLM)</td><td colspan="3">0.57B</td><td colspan="3">2.4B</td><td colspan="3">4.1B</td></tr><tr><td>Vision Encoder</td><td colspan="3">SigLIP-SO400M</td><td colspan="3">SigLIP-SO400M</td><td colspan="3">SigLIP-SO400M</td></tr><tr><td>Hyperparameters</td><td>Stage 1</td><td>Stage 2</td><td>Stage 3</td><td>Stage 1</td><td>Stage 2</td><td>Stage 3</td><td>Stage 1</td><td>Stage 2</td><td>Stage 3</td></tr><tr><td>Learning rate</td><td> $5.4 \times 10^{-4}$ </td><td> $5.4 \times 10^{-4}$ </td><td> $3.0 \times 10^{-5}$ </td><td> $4.2 \times 10^{-4}$ </td><td> $4.2 \times 10^{-4}$ </td><td> $1.4 \times 10^{-5}$ </td><td> $4.5 \times 10^{-4}$ </td><td> $4.5 \times 10^{-4}$ </td><td> $2 \times 10^{-5}$ </td></tr><tr><td>Visual Encoder LR multiplier</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td></tr><tr><td>Fix language model</td><td>✓</td><td>×</td><td>×</td><td>✓</td><td>×</td><td>×</td><td>✓</td><td>×</td><td>×</td></tr><tr><td>LR scheduler</td><td>Cosine</td><td>Step</td><td>Constant</td><td>Cosine</td><td>Step</td><td>Constant</td><td>Cosine</td><td>Step</td><td>Constant</td></tr><tr><td>Weight decay</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td><td>0.1</td></tr><tr><td>Gradient clip</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td></tr><tr><td>Optimizer</td><td colspan="3">AdamW( $\beta_1 = 0.9, \beta_2 = 0.95$ )</td><td colspan="3">AdamW( $\beta_1 = 0.9, \beta_2 = 0.95$ )</td><td colspan="3">AdamW( $\beta_1 = 0.9, \beta_2 = 0.95$ )</td></tr><tr><td>BF16 optimizer</td><td>×</td><td>×</td><td>×</td><td>×</td><td>×</td><td>×</td><td>✓</td><td>✓</td><td>✓</td></tr><tr><td>Aux loss weight</td><td>0.001</td><td>0.001</td><td>0.001</td><td>0.001</td><td>0.001</td><td>0.001</td><td>0.0001</td><td>0.0001</td><td>0.0001</td></tr><tr><td>Expert bias correction step</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>0</td><td>0.001</td><td>0</td></tr><tr><td>Training tokens</td><td>2.0B</td><td>798.5B</td><td>19.5B</td><td>2.0B</td><td>808.9B</td><td>20.0B</td><td>2.0B</td><td>796.5B</td><td>19.5B</td></tr><tr><td>Batch size</td><td>256</td><td>2304</td><td>64</td><td>256</td><td>2304</td><td>64</td><td>256</td><td>3360</td><td>64</td></tr><tr><td>Sequence length</td><td>4096</td><td>4096</td><td>4096</td><td>4096</td><td>4096</td><td>4096</td><td>4096</td><td>4096</td><td>4096</td></tr><tr><td>Sequence packing</td><td>×</td><td>✓</td><td>✓</td><td>×</td><td>✓</td><td>✓</td><td>×</td><td>✓</td><td>✓</td></tr><tr><td>Pipeline parallelism</td><td>×</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td><td>✓</td></tr></table>

Supervised Fine-Tuning. In the final stage, we enhance the pre-trained model's instruction-following and conversational capabilities through supervised fine-tuning. Using our in-house vision-language SFT data, we optimize all parameters while supervising only the answers and special tokens, masking both system and user prompts. To strengthen dialogue comprehension, we combine multimodal data with the pure text dialogue data from DeepSeek-V2 [53]. This approach ensures robust performance across diverse vision-language tasks, including dense image captioning, general VQA, OCR, table/chart/document/figure understanding, visual-to-code, visual reasoning, visual grounding, and language understanding, etc..

### 4.2 Hyperparameters and Infrastructures

Detailed hyperparameters for DeepSeek-VL2 training are listed in Table 2. We conducted our training and evaluation using HAI-LLM [30], an efficient and lightweight platform designed for large models. A significant challenge in our pipeline parallel strategy arose from the vision encoder's unique computational characteristics compared to LLM blocks. As the first component in the model pipeline, the vision encoder requires careful load balancing across GPUs to prevent pipeline bubbles and optimize GPU utilization. To address this, we implemented fine-grained layer division of the vision encoder within our pipeline parallel strategy. Moreover, we perform image tile load balancing across different data parallel ranks during the forward and backward processes to alleviate the imbalance in the number of image tiles caused by the dynamic resolution strategy. Our training process also incorporates tensor parallelism and expert parallelism approaches to achieve the highest efficiency. Since some data batches have only text data while others include image data, we introduce two different pipeline strategies for different kinds of data and switch between these two strategies on demand. The training of DeepSeek-VL2 was completed in 7/10/14 days using a cluster of 16/33/42 nodes, with each node equipped with 8 NVIDIA A100 GPUs.

Table 3 | Comparison with state-of-the-art models on OCR-related multimodal benchmarks. $\dagger$: activated parameters of MoE model.

<table><tr><td>Model</td><td>#Params (LLM)</td><td>#Params (VE)</td><td>#Params (Activated)</td><td>DocVQA (test)</td><td>ChartQA (test)</td><td>InfoVQA (test)</td><td>TextVQA (val)</td><td>OCRBench</td></tr><tr><td colspan="9">Closed Model</td></tr><tr><td>GPT-4V [69]</td><td>-</td><td>-</td><td>-</td><td>87.2</td><td>78.1</td><td>75.1</td><td>78.0</td><td>645</td></tr><tr><td>GPT-4o [32]</td><td>-</td><td>-</td><td>-</td><td>92.8</td><td>85.7</td><td>79.2</td><td>77.4</td><td>736</td></tr><tr><td>Claude 3.5 Sonnet [5]</td><td>-</td><td>-</td><td>-</td><td>95.2</td><td>90.8</td><td>74.1</td><td>74.1</td><td>788</td></tr><tr><td>Gemini-1.5-Pro [81]</td><td>-</td><td>-</td><td>-</td><td>93.1</td><td>87.2</td><td>80.1</td><td>78.7</td><td>754</td></tr><tr><td colspan="9">Open-source Model (0.5B - 3B)</td></tr><tr><td>LLaVA-OV 0.5B [45]</td><td>0.5B</td><td>0.4B</td><td>0.9B</td><td>70.0</td><td>61.4</td><td>41.8</td><td>-</td><td>-</td></tr><tr><td>InternVL2-1B [16]</td><td>-</td><td>-</td><td>0.9B</td><td>81.7</td><td>72.9</td><td>50.9</td><td>70.5</td><td>754</td></tr><tr><td>MM 1.5-1B [107]</td><td>-</td><td>-</td><td>1B</td><td>81.0</td><td>67.2</td><td>50.5</td><td>72.5</td><td>605</td></tr><tr><td>DeepSeek-VL2-Tiny</td><td> $0.6B^†$ </td><td>0.4B</td><td> $1.0B^†$ </td><td>88.9</td><td>81.0</td><td>66.1</td><td>80.7</td><td>809</td></tr><tr><td>MolmoE-1B [22]</td><td> $1.2B^†$ </td><td>0.3B</td><td> $1.5B^†$ </td><td>77.7</td><td>78.0</td><td>53.9</td><td>78.8</td><td></td></tr><tr><td>MiniCPM-V 2.0 [99]</td><td>2.4B</td><td>0.4B</td><td>2.8B</td><td>71.9</td><td>-</td><td>-</td><td>74.1</td><td>605</td></tr><tr><td>InternVL2-2B [16]</td><td>1.9B</td><td>0.3B</td><td>2.2B</td><td>86.9</td><td>76.2</td><td>58.9</td><td>73.4</td><td>784</td></tr><tr><td>Qwen2-VL-2B [88]</td><td>1.5B</td><td>0.7B</td><td>2.2B</td><td>90.1</td><td>73.5</td><td>65.5</td><td>79.7</td><td>794</td></tr><tr><td>MM 1.5-3B [107]</td><td>-</td><td>-</td><td>3B</td><td>87.7</td><td>74.2</td><td>58.5</td><td>76.5</td><td>657</td></tr><tr><td>DeepSeek-VL2-Small</td><td> $2.4B^†$ </td><td>0.4B</td><td> $2.8B^†$ </td><td>92.3</td><td>84.5</td><td>75.8</td><td>83.4</td><td>834</td></tr><tr><td colspan="9">Open-source Model (4B - 13B)</td></tr><tr><td>Phi-3.5-Vision [1]</td><td>3.8B</td><td>0.3B</td><td>4.1B</td><td>69.3</td><td>81.8</td><td>36.6</td><td>72.0</td><td>599</td></tr><tr><td>InternVL2-4B [16]</td><td>3.8B</td><td>0.3B</td><td>4.1B</td><td>89.2</td><td>81.5</td><td>67.0</td><td>74.4</td><td>788</td></tr><tr><td>Aria-MoE [46]</td><td> $3.9B^†$ </td><td>0.4B</td><td> $4.3B^†$ </td><td>92.6</td><td>86.4</td><td>-</td><td>81.1</td><td>-</td></tr><tr><td>MM 1.5-7B [107]</td><td>-</td><td>-</td><td>7B</td><td>88.1</td><td>78.6</td><td>59.5</td><td>76.5</td><td>635</td></tr><tr><td>LLaVA-OV 7B [45]</td><td>7.6B</td><td>0.4B</td><td>8.0B</td><td>87.5</td><td>80.0</td><td>68.8</td><td>-</td><td>-</td></tr><tr><td>Molmo-7B-O [22]</td><td>7.3B</td><td>0.3B</td><td>7.6B</td><td>-</td><td>80.4</td><td>70.0</td><td>80.4</td><td>-</td></tr><tr><td>MiniCPM-V2.6 [99]</td><td>7.6B</td><td>0.4B</td><td>8.0B</td><td>90.8</td><td>82.4</td><td>-</td><td>80.1</td><td>852 (CoT)</td></tr><tr><td>InternVL2-8B [16]</td><td>7.7B</td><td>0.3B</td><td>8.0B</td><td>91.6</td><td>83.3</td><td>74.8</td><td>77.4</td><td>794</td></tr><tr><td>Qwen2-VL-7B [88]</td><td>7.6B</td><td>0.7B</td><td>8.3B</td><td>94.5</td><td>83.0</td><td>76.5</td><td>84.3</td><td>845</td></tr><tr><td>Pixtral-12B [3]</td><td>12.0B</td><td>0.4B</td><td>12.4B</td><td>90.7</td><td>81.8 (CoT)</td><td>50.8</td><td>75.7</td><td></td></tr><tr><td>DeepSeek-VL 7B [59]</td><td>6.9B</td><td>0.4B</td><td>7.3B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>456</td></tr><tr><td>DeepSeek-VL2</td><td> $4.1B^†$ </td><td>0.4B</td><td> $4.5B^†$ </td><td>93.3</td><td>86.0</td><td>78.1</td><td>84.2</td><td>811</td></tr></table>

## 5 Evaluation

### 5.1 Multimodal Performance

Benchmarks We perform a holistic evaluation of DeepSeek-VL2 across a collection of commonly used benchmarks, including DocVQA [66], ChartQA [65], InfoVQA $^{2}$ [67], TextVQA [77], RealWorldQA [95], OCRBench [57], AI2D [34], MMMU [105], MMStar [13], MathVista [60], MME [26], MMBench, MMBench-V1.1 [58] and MMT-Bench [100]. These benchmarks span diverse tasks from document understanding and chart interpretation to real-world problem solving, enabling comprehensive evaluation of our model's capabilities. To evaluate the grounding capability of our models, we test DeepSeek-VL2 on the RefCOCO, RefCOCO+ and RefCOCOg benchmarks [33, 64].

2 Given that InfoVQA contains images with extreme aspect ratios and excessively large images, we enlarge the candidate resolutions as $C_R = \{(m \cdot 384, n \cdot 384) \mid m \in \mathbb{N}, n \in \mathbb{N}, 1 \leq m, n, mn \leq 18\}$ when evaluating.

Table 4 | Comparison with state-of-the-art models on general QA and math-related multimodal benchmarks. $\dagger$: activated parameters of MoE model. $*$: evaluated in a different setting.

<table><tr><td>Model</td><td>#Params (Activated)</td><td>MMStar</td><td>AI2D (test)</td><td>MMMU (val)</td><td>MME</td><td>MMBench (sum)</td><td>MMBench (en test)</td><td>MMBench-V1.1 (cn test)</td><td>MMT-Bench</td><td>RealWorldQA</td><td>MathVista (testmini)</td></tr><tr><td colspan="12">Closed Model</td></tr><tr><td>GPT-4V [69]</td><td>-</td><td>56.0</td><td>89.4</td><td>63.1</td><td>1,927</td><td>81</td><td>80.2</td><td>80</td><td>64.3</td><td>61.4</td><td>58.1</td></tr><tr><td>GPT-4o [32]</td><td>-</td><td>63.9</td><td>94.2</td><td>69.1</td><td>2,329</td><td>83.4</td><td>82.1</td><td>82.2</td><td>65.5</td><td>75.4</td><td>63.8</td></tr><tr><td>Claude 3.5 Sonnet [5]</td><td>-</td><td>62.2</td><td>94.7</td><td>68.3</td><td>1,920</td><td>79.7</td><td>80.7</td><td>78.5</td><td>-</td><td>60.1</td><td>67.7</td></tr><tr><td>Gemini-1.5-Pro [81]</td><td>-</td><td>-</td><td>94.4</td><td>62.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>64.5</td><td>70.4</td><td>63.9</td></tr><tr><td colspan="12">Open-source Model (0.5B - 3B)</td></tr><tr><td>LLaVA-OV 0.5B [45]</td><td>0.9B</td><td>37.7</td><td>57.1</td><td>31.4</td><td>1,478</td><td>61.6</td><td>55.5</td><td>59.6</td><td>-</td><td>55.6</td><td>34.8</td></tr><tr><td>InternVL2-1B [16]</td><td>0.9B</td><td>45.7</td><td>64.1</td><td>35.4</td><td>1,794</td><td>65.4</td><td>60.7</td><td>61.6</td><td>49.5</td><td>50.3</td><td>37.7</td></tr><tr><td>MM 1.5-1B [107]</td><td>1B</td><td>-</td><td>59.3</td><td>35.8</td><td>1,611</td><td>-</td><td>-</td><td>-</td><td>-</td><td>53.3</td><td>37.2</td></tr><tr><td>DeepSeek-VL2-Tiny</td><td> $1.0B^†$ </td><td>45.9</td><td>71.6</td><td>40.7</td><td>1,915</td><td>73.3</td><td>69.2</td><td>68.3</td><td>53.2</td><td>64.2</td><td>53.6</td></tr><tr><td>MolmoE-1B [22]</td><td> $1.5B^†$ </td><td>-</td><td>86.4*</td><td>34.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>60.4</td><td>34</td></tr><tr><td>MiniCPM-V 2.0 [99]</td><td>2.8B</td><td>-</td><td>-</td><td>38.2</td><td>1,809</td><td>69.6</td><td>68.1</td><td>-</td><td>-</td><td>-</td><td>38.7</td></tr><tr><td>InternVL2-2B [16]</td><td>2.2B</td><td>49.8</td><td>74.1</td><td>36.3</td><td>1,877</td><td>73.2</td><td>70.9</td><td>69.6</td><td>50.4</td><td>57.3</td><td>46.3</td></tr><tr><td>Qwen2-VL-2B [88]</td><td>2.2B</td><td>48</td><td>74.4</td><td>41.1</td><td>1,872</td><td>74.9</td><td>73.5</td><td>72.2</td><td>54.5</td><td>62.9</td><td>47.8</td></tr><tr><td>MM 1.5-3B [107]</td><td>3B</td><td>-</td><td>65.7</td><td>37.1</td><td>1,798</td><td>-</td><td>-</td><td>-</td><td>-</td><td>56.9</td><td>44.4</td></tr><tr><td>DeepSeek-VL2-Small</td><td> $2.8B^†$ </td><td>57.0</td><td>80.0</td><td>48.0</td><td>2,123</td><td>82.3</td><td>80.3</td><td>79.3</td><td>62.9</td><td>65.4</td><td>60.7</td></tr><tr><td colspan="12">Open-source Model (4B - 13B)</td></tr><tr><td>Phi-3.5-Vision [1]</td><td>4.1B</td><td>47.5</td><td>78.1</td><td>43</td><td>-</td><td>76</td><td>66.1</td><td>72.1</td><td>53.6</td><td>53.6</td><td>43.9</td></tr><tr><td>InternVL2-4B [16]</td><td>4.1B</td><td>54.3</td><td>78.9</td><td>47.9</td><td>2,060</td><td>78.6</td><td>73.9</td><td>75.8</td><td>55.7</td><td>60.7</td><td>58.6</td></tr><tr><td>Aria-MoE [46]</td><td> $4.3B^†$ </td><td>-</td><td>-</td><td>54.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>66.1</td></tr><tr><td>MM 1.5-7B [107]</td><td>7B</td><td>-</td><td>72.2</td><td>41.8</td><td>1,861</td><td>-</td><td>-</td><td>-</td><td>-</td><td>62.5</td><td>47.6</td></tr><tr><td>LLaVA-OV 7B [45]</td><td>8.0B</td><td>-</td><td>81.4</td><td>48.8</td><td>1,998</td><td>80.8</td><td>-</td><td>-</td><td>-</td><td>66.3</td><td>63.2</td></tr><tr><td>Molmo-7B-O [22]</td><td> $7.6B^†$ </td><td>-</td><td>90.7*</td><td>39.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>67.5</td><td>44.5</td></tr><tr><td>MiniCPM-V2.6 [99]</td><td>8.0B</td><td>57.5</td><td>82.1</td><td>49.8 (CoT)</td><td>2,348 (CoT)</td><td>81.5</td><td>79.3</td><td>78.0</td><td>60.8</td><td>65.0</td><td>60.6</td></tr><tr><td>InternVL2-8B [16]</td><td>8.0B</td><td>61.5</td><td>83.8</td><td>51.8</td><td>2,210</td><td>81.7</td><td>81.2</td><td>79.4</td><td>60.0</td><td>64.4</td><td>58.3</td></tr><tr><td>Qwen2-VL-7B [88]</td><td>8.3B</td><td>60.7</td><td>83</td><td>54.1</td><td>2,327</td><td>83</td><td>80.5</td><td>80.7</td><td>63.7</td><td>70.1</td><td>58.2</td></tr><tr><td>Pixtral-12B [3]</td><td>12.4B</td><td>-</td><td>-</td><td>52.5 (CoT)</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>65.4</td><td>58 (CoT)</td></tr><tr><td>DeepSeek-VL 7B [59]</td><td>7.3B</td><td>-</td><td>-</td><td>36.6</td><td>-</td><td>73.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>DeepSeek-VL2</td><td> $4.5B^†$ </td><td>61.3</td><td>81.4</td><td>51.1</td><td>2,253</td><td>83.1</td><td>79.6</td><td>79.2</td><td>63.6</td><td>68.4</td><td>62.8</td></tr></table>

Comparison with the state-of-the-arts On the multimodal understanding benchmarks, we compare DeepSeek-VL2 with state-of-the-art models, including LLaVA-OV [45], InternVL2 [15], DeepSeek-VL [59], Qwen2-VL [88], Phi-3.5-Vision [1], Molmo [22], Pixtral [3], MM1.5 [107] and Aria-MoE [46]. The results are reported in Table 3 and 4. Benefited from our MoE architecture, DeepSeek-VL2 achieves similar or better performance with fewer activated parameters. On the grounding benchmarks, we compare DeepSeek-VL2 with Groudning DINO [56], UNINEXT [52], ONE-PEACE [87], mPLUG-2 [97], Florence-2 [96], InternVL2 [16], Shikra [11], TextHawk2 [103], Ferret-v2 [108], MM1.5 [107] and Qwen2 [88]. Our models outperforms the other VLMs at similar scales.

### 5.2 Qualitative Study

In this section, we demonstrate different capabilities of DeepSeek-VL2, ranging from general question answering to visual storytelling and visual grounding.

General visual question answering. Benefited from our new VL pretraining dataset and diverse SFT data. DeepSeek-VL2 demonstrated significantly improved ability on general visual question answering, as shown in Figure 4. Overall, this model excels at dense image description and it is able to recognize common landmarks, general visual knowledge, and rich-texts in both English and Chinese. It also performs favorably on chart understanding with accurate attributes recognition. Furthermore, we show the improved meme understanding of DeepSeek-VL2 in Figure 5, where it can describe the correct context and explain the humor with meaningful cultural background.

![](images/a7f32daf33eed6f47864c6eebe9b0c47bc76cb984c4c1d9d99e4e01df4219942.webp)  
Figure 4 | General question answering capability of DeepSeek-VL2. Our model has multifaceted capabilities, including recognition of landmarks, image-based poetry composition, answering questions about general knowledge, understanding charts, recognizing text, and more.

![](images/f1045f67d0ce6da7be157a5527cd7d64714711ee71659091d09e3713b8ca93b9.webp)  
Figure 5 | Meme understanding capability of DeepSeek-VL2. Our model can understand the humor in memes and provide explanations.

![](images/241b320abc3b92afeb3b435f604bab25be88b6f24af29f25bdce130bd381a649.webp)  
Figure 6 | Multi-image conversation capability of DeepSeek-VL2. Our model can understand the relationships between multiple images and do some reasoning based on them.

![](images/ece893a554e93f552ed78a229172375f62d76dbf053d222a2ec3cc8e50d3851b.webp)  
Figure 7 | Visual storytelling capability of DeepSeek-VL2. Our model can accept multiple images as input and narrate a story in either Chinese or English based on the images.

Table 5 | Comparison with state-of-the-art models on visual grounding benchmarks. Our models of different sizes have all achieved the best results among MLLMs with similar sizes.

<table><tr><td rowspan="2">Model</td><td colspan="3">RefCOCO</td><td colspan="3">RefCOCO+</td><td colspan="2">RefCOCOg</td></tr><tr><td>val</td><td>testA</td><td>testB</td><td>val</td><td>testA</td><td>testB</td><td>val</td><td>test</td></tr><tr><td colspan="9">Vision Model</td></tr><tr><td>Grounding DINO-Tiny [56]</td><td>89.2</td><td>91.9</td><td>86.0</td><td>81.1</td><td>87.4</td><td>74.7</td><td>85.2</td><td>84.9</td></tr><tr><td>Grounding DINO-Largey [56]</td><td>90.6</td><td>93.2</td><td>88.2</td><td>82.8</td><td>89.0</td><td>75.9</td><td>86.1</td><td>87.0</td></tr><tr><td>UNINEXT-H [52]</td><td>92.6</td><td>94.3</td><td>91.5</td><td>85.2</td><td>89.6</td><td>79.8</td><td>88.7</td><td>89.4</td></tr><tr><td colspan="9">VLM + Task-Specific Fine-Tuning</td></tr><tr><td>ONE-PEACE [87]</td><td>92.6</td><td>94.2</td><td>89.3</td><td>88.8</td><td>92.2</td><td>83.2</td><td>89.2</td><td>89.3</td></tr><tr><td>mPLUG-2 [97]</td><td>90.1</td><td>92.8</td><td>86.1</td><td>-</td><td>-</td><td>86.1</td><td>84.7</td><td>85.1</td></tr><tr><td>Florence-2-B [96]</td><td>92.6</td><td>94.8</td><td>91.5</td><td>86.8</td><td>91.7</td><td>82.2</td><td>89.8</td><td>82.2</td></tr><tr><td>Florence-2-L [96]</td><td>93.4</td><td>95.3</td><td>92.0</td><td>88.3</td><td>92.9</td><td>83.6</td><td>91.2</td><td>91.7</td></tr><tr><td colspan="9">Open-source VLM (0.5B - 3B)</td></tr><tr><td>InternVL2-1B [16]</td><td>83.6</td><td>88.7</td><td>79.8</td><td>76.0</td><td>83.6</td><td>67.7</td><td>80.2</td><td>79.9</td></tr><tr><td>DeepSeek-VL2-Tiny</td><td>84.7</td><td>87.8</td><td>78.4</td><td>75.9</td><td>83.9</td><td>67.4</td><td>73.8</td><td>83.9</td></tr><tr><td>InternVL2-2B [16]</td><td>82.3</td><td>88.2</td><td>75.9</td><td>73.5</td><td>82.8</td><td>63.3</td><td>77.6</td><td>78.3</td></tr><tr><td>DeepSeek-VL2-Small</td><td>93.9</td><td>95.3</td><td>91.3</td><td>89.4</td><td>92.9</td><td>84.8</td><td>92.6</td><td>92.6</td></tr><tr><td colspan="9">Open-source VLM (4B - 9B)</td></tr><tr><td>Shikra-7B [11]</td><td>87.0</td><td>90.6</td><td>80.2</td><td>81.6</td><td>87.4</td><td>72.1</td><td>82.3</td><td>82.2</td></tr><tr><td>TextHawk2-7B [103]</td><td>91.9</td><td>93.0</td><td>87.6</td><td>86.2</td><td>90.0</td><td>80.4</td><td>88.2</td><td>88.1</td></tr><tr><td>Ferret-v2-7B [108]</td><td>92.8</td><td>94.7</td><td>88.7</td><td>87.4</td><td>92.8</td><td>79.3</td><td>89.4</td><td>89.3</td></tr><tr><td>InternVL2-8B [16]</td><td>87.1</td><td>91.1</td><td>80.7</td><td>79.8</td><td>87.9</td><td>71.4</td><td>82.7</td><td>82.7</td></tr><tr><td>MM1.5-7B [107]</td><td>-</td><td>92.5</td><td>86.7</td><td>-</td><td>88.7</td><td>77.8</td><td>-</td><td>87.1</td></tr><tr><td>Qwen2-VL-7B [88]</td><td>91.7</td><td>93.6</td><td>87.3</td><td>85.8</td><td>90.5</td><td>79.5</td><td>87.3</td><td>87.8</td></tr><tr><td>DeepSeek-VL2</td><td>95.1</td><td>96.7</td><td>92.7</td><td>91.2</td><td>94.9</td><td>87.4</td><td>92.8</td><td>92.9</td></tr></table>

Multi-image conversation. DeepSeek-VL2 demonstrated improved ability on multi-image conversation, as shown in Figure 6. Our model can analyze the associations and differences among multiple images, while also enabling simple reasoning by integrating the content of several images. For example, it can think about how to prepare a dish based on images of certain ingredients.

Visual storytelling. In Figure 7, we show DeepSeek-VL2 is able to write a creative story given a few images. The story writing is backed by its strong general visual capabilities such as landmark recognition and OCR, as highlight in green texts. In addition, since the story writing ability is originally from the text-only DeepSeek Chat model, which is already aligned with good safety, we do not observe significant harmful and NSFW output from DeepSeek-VL2 during our internal testing. However, it is worth noting that creative storytelling in real-world scenarios demands more diverse genres (e.g., horror, comedy, action) and varied plot types (e.g., happy or tragic endings), which may inherently conflict with the safety requirements in LLM/VLM research. We aim to explore solutions to broaden the scope of storytelling while considering these challenges.

Visual grounding. Visual grounding is a new ability we bring to DeepSeek-VL2. In Figure 8, we show the general grounding ability of DeepSeek-VL2. Interestingly, although the majority of images in our training set come from natural scenes, and the referring expressions are object category names or specific descriptions of objects, we find that the model is capable of generalizing to other scenarios (such as memes and animes), and has the ability to recognize certain celebrities and abstract concepts. Furthermore, we show DeepSeek-VL2 has in-context visual grounding ability in Figure 10. Given the first image, where an object is referred by the

## Natural Scenes

![](images/8a550cc892930ec8e9f15a65875c072cb4dd68056bf99dbf8747b9a9b32dc12b.webp)  
<|ref|>Suricata suricatta</|ref|>

![](images/df18fee91eb8806c9272ba656ffe8b3b4cabeb7bfe3b913e30482589ebc2124e.webp)  
Locate the <|ref|>space needle</|ref|> in the given image.

![](images/3210fd450ebe17221118dbf23b2475e4fbb0cc8768b91a717d7bd1ade4a83dd4.webp)  
<|ref|>The giraffe at the back.<|ref|>

![](images/8f9ab1b0c6cd40b937492ccaeaa8f8a79c30ac9e38c4b0bad64a798ba8caedb2.webp)  
Find all the $<|\mathrm{ref}|$ >Watermelon slices</ref>

![](images/2af2fe47c42f931986dd8ff05c7c5a6476eefba395d148977c9a572150a56a36.webp)  
Identify <|ref|>Albert Einstein<|ref|> in this picture.

![](images/cbc83012b736710be8eebdd3139c31828bf87e10b80036d3d68dc50726099823.webp)  
Identify all objects in the image and output them in bounding boxes.

## Web UI/Screenshot

![](images/e536dc156d1498dcb3e7eb590333b6d951e3fe0c103e1c9df27b17b7e4a8b8ea.webp)  
<|ref|>Action Games</|ref|>

![](images/4f7ce518b39f2f5af389e3bd669d4e7a9b9e611d44c2de7ca42adfaf9f13054d.webp)  
Pinpoint <|ref|>Notifications<|/ref|> in the image with its coordinates.  
deepseek  
Hi, I'm DeepSeek.  
How can I help you today?

![](images/072357291bf9f293a7cda3cfefd7049ddb30e1c7f1885f194ed575e48d440493.webp)  
AI-generated, for reference only  
Find <|ref|>The DeepThink button<|ref|>.

## Meme/Anime

![](images/75a8771aaa364db62e41d86b418c9f4a733343f66cbf9d965089301e330496d0.webp)  
找到<|ref|>淡定姐<|ref|>。

![](images/3bceffdfb097c3ab6ad58fa1506766474ab798733115bc06e73feb67a2fabe6c.webp)  
<|ref|>The loneliest man</|ref|>

![](images/69b75d2c6f33bb37145a3f13095720f818c5ef421927c94cc60c63d474ed43fe.webp)  
<|ref|>孙悟空</|ref|>

![](images/8a187a53fb1fed15e5ddd63e2c99d38792c357df5e0bead030f1cd259999598d.webp)  
找到所有的<|ref|>葫芦娃</|ref|>。

Figure 8 | Visual grounding ability of DeepSeek-VL2. Our model can locate objects based on their category names, descriptions, or some abstract concepts.

![](images/cc60ff2448d86f0510e6c8d369862425760d3089e0a97803254475289310407a.webp)  
Figure 9 | Grounded conversation with DeepSeek-VL2. Our model can perform reasoning on images while identifying the locations of relevant objects, thereby enabling the possibility of interacting with the real world.

![](images/eb8f123b5ff103e623337f61062be206a0d5922948e1588c0cb55a2d64a00751.webp)  
Figure 10 | In-context visual grounding with DeepSeek-VL2. Given one image, either with or without visual prompts, DeepSeek-VL2 is able to find relevant objects in another image.

visual prompt, the model is able to locate the object of the same category in the second image. We also observe that the model has exhibited emergent abilities. Given an image and textual descriptions, the model can combine the information from the image and the text to identify the corresponding object in a second image. Examples are listed in the second and the third rows in Figure 10.

Grounding conversation. With the special token $<|grounding|>$, DeepSeek-VL2 can unleash its ability of grounded conversation, where it can refer to the key objects with accurate locations in its response, as demonstrated in Figure 9. This enables the model to interact better with the real world, thereby creating opportunities to play a greater role in fields such as embodied AI and computer/phone agents.

## 6 Conclusion

In this technical report, we introduce DeepSeek-VL2, an enhanced version of MoE-based Vision-Language Models, available in scales of 3B, 16B, and 27B parameters in total, with corresponding activated parameters of 1.0B, 2.8B, and 4.5B. This configuration facilitates efficient computational consumption during both training and inference stages. Notably, our 3B, 16B and 27B models can be deployed on a single GPU with 10 GB, 40GB and 80GB memory respectively. We employ a dynamic tiling vision encoding strategy to efficiently process high-resolution images with various aspect ratios. By making codes and pre-trained models publicly available, we aim to stimulate further advancements and applications at the intersection of vision and language.

Limitations and Future Work While DeepSeek-VL2 demonstrates strong capabilities across various tasks, there are several areas for future improvements. Currently, DeepSeek-VL2's context window only allows for a few images per chat session. We plan to extend the context window in our next version to enable richer multi-image interactions. Moreover, like other current VLMs, the model occasionally faces challenges with blurry images or unseen objects, presenting opportunities for improved robustness in future versions. Finally, while DeepSeek-VL2 excels in visual perception and recognition tasks, we aim to strengthen its reasoning capabilities. These identified areas guide our ongoing research directions as we continue to advance the model's capabilities.

## References

[1] M. Abdin, J. Aneja, H. Awadalla, A. Awadallah, A. A. Awan, N. Bach, A. Bahree, A. Bakhtiari, J. Bao, H. Behl, et al. Phi-3 technical report: A highly capable language model locally on your phone. arXiv preprint arXiv:2404.14219, 2024.

[2] agentsea. Wave-ui 25k. https://huggingface.co/datasets/agentsea/wave-ui-25k, 2024.

[3] P. Agrawal, S. Antoniak, E. B. Hanna, B. Bout, D. Chaplot, J. Chudnovsky, D. Costa, B. De Monicault, S. Garg, T. Gervet, et al. Pixtral 12b. arXiv preprint arXiv:2410.07073, 2024.

[4] A. Amini, S. Gabriel, P. Lin, R. Koncel-Kedziorski, Y. Choi, and H. Hajishirzi. Mathqa: Towards interpretable math word problem solving with operation-based formalisms. arXiv preprint arXiv:1905.13319, 2019.

[5] Anthropic. Claude 3.5 sonnet. https://www.anthropic.com/news/claude-3-5-sonnet, 2024.

[6] Y. Bai, X. Du, Y. Liang, Y. Jin, Z. Liu, J. Zhou, T. Zheng, X. Zhang, N. Ma, Z. Wang, et al. Coig-cqia: Quality is all you need for chinese instruction fine-tuning. arXiv preprint arXiv:2403.18058, 2024.

[7] L. Blecher. Latex-ocr — a tool to convert images of latex equations into latex code. https://github.com/lukas-blecher/LaTeX-OCR, 2023. Accessed: 2023-10-17.

[8] O. B. Bohan and H. Face. Megalith 10m dataset. https://huggingface.co/datasets/madebyollin/megalith-10m, 2024.

[9] M. Cai, H. Liu, S. K. Mustikovela, G. P. Meyer, Y. Chai, D. Park, and Y. J. Lee. Vip-llava: Making large multimodal models understand arbitrary visual prompts. In CVPR, pages 12914–12923. IEEE, 2024.

[10] G. H. Chen, S. Chen, R. Zhang, J. Chen, X. Wu, Z. Zhang, Z. Chen, J. Li, X. Wan, and B. Wang. Allava: Harnessing gpt4v-synthesized data for a lite vision-language model. arXiv preprint arXiv:2402.11684, 2024.

[11] K. Chen, Z. Zhang, W. Zeng, R. Zhang, F. Zhu, and R. Zhao. Shikra: Unleashing multimodal llm's referential dialogue magic. arXiv preprint arXiv:2306.15195, 2023.

[12] L. Chen, J. Li, X. Dong, P. Zhang, C. He, J. Wang, F. Zhao, and D. Lin. Sharegpt4v: Improving large multi-modal models with better captions. ECCV, 2023.

[13] L. Chen, J. Li, X. Dong, P. Zhang, Y. Zang, Z. Chen, H. Duan, J. Wang, Y. Qiao, D. Lin, et al. Are we on the right way for evaluating large vision-language models? arXiv preprint arXiv:2403.20330, 2024.

[14] W. Chen, H. Wang, J. Chen, Y. Zhang, H. Wang, S. Li, X. Zhou, and W. Y. Wang. Tabfact: A large-scale dataset for table-based fact verification. In International Conference on Learning Representations.

[15] Z. Chen, J. Wu, W. Wang, W. Su, G. Chen, S. Xing, M. Zhong, Q. Zhang, X. Zhu, L. Lu, B. Li, P. Luo, T. Lu, Y. Qiao, and J. Dai. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. arXiv preprint arXiv:2312.14238, 2023.

[16] Z. Chen, W. Wang, H. Tian, S. Ye, Z. Gao, E. Cui, W. Tong, K. Hu, J. Luo, Z. Ma, et al. Internvl2: Better than the best—expanding performance boundaries of open-source multimodal models with the progressive scaling strategy, 2024.

[17] A. Cherian, K.-C. Peng, S. Lohit, K. Smith, and J. B. Tenenbaum. Are deep neural networks smarter than second graders? arXiv preprint arXiv:2212.09993, 2022.

[18] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, C. Hesse, and J. Schulman. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021.

[19] M. Conover, M. Hayes, A. Mathur, J. Xie, J. Wan, S. Shah, A. Ghodsi, P. Wendell, M. Zaharia, and R. Xin. Free dolly: Introducing the world's first truly open instruction-tuned llm, 2023. URL https://www.databricks.com/blog/2023/04/12/dolly-first-open-commercially-viable-instruction-tuned-llm.

[20] D. Dai, C. Deng, C. Zhao, R. Xu, H. Gao, D. Chen, J. Li, W. Zeng, X. Yu, Y. Wu, et al. Deepseekmoe: Towards ultimate expert specialization in mixture-of-experts language models. arXiv preprint arXiv:2401.06066, 2024.

[21] W. Dai, N. Lee, B. Wang, Z. Yang, Z. Liu, J. Barker, T. Rintamaki, M. Shoeybi, B. Catanzaro, and W. Ping. Nvlm: Open frontier-class multimodal llms. arXiv preprint, 2024.

[22] M. Deitke, C. Clark, S. Lee, R. Tripathi, Y. Yang, J. S. Park, M. Salehi, N. Muennighoff, K. Lo, L. Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art multimodal models. arXiv preprint arXiv:2409.17146, 2024.

[23] X. Deng, Y. Gu, B. Zheng, S. Chen, S. Stevens, B. Wang, H. Sun, and Y. Su. Mind2web: Towards a generalist agent for the web. Advances in Neural Information Processing Systems, 36, 2024.

[24] M. Diem, S. Fiel, F. Kleber, R. Sablatnig, J. M. Saavedra, D. Contreras, J. M. Barrios, and L. S. Oliveira. Icfhr 2014 competition on handwritten digit string recognition in challenging datasets (hdsrc 2014). In 2014 14th International Conference on Frontiers in Handwriting Recognition, pages 779–784. IEEE, 2014.

[25] B. Egan, A. Redden, XWAVE, and SilentAntagonist. Dalle3 1 Million+ High Quality Captions, May 2024. URL https://huggingface.co/datasets/ProGamerGov/synthetic-dataset-1m-dalle3-high-quality-captions.

[26] C. Fu, P. Chen, Y. Shen, Y. Qin, M. Zhang, X. Lin, J. Yang, X. Zheng, K. Li, X. Sun, Y. Wu, and R. Ji. Mme: A comprehensive evaluation benchmark for multimodal large language models, 2024. URL https://arxiv.org/abs/2306.13394.

[27] Y. Goyal, T. Khot, D. Summers-Stay, D. Batra, and D. Parikh. Making the V in VQA matter: Elevating the role of image understanding in Visual Question Answering. In Conference on Computer Vision and Pattern Recognition (CVPR), 2017.

[28] J. Gu, X. Meng, G. Lu, L. Hou, N. Minzhe, X. Liang, L. Yao, R. Huang, W. Zhang, X. Jiang, C. Xu, and H. Xu. Wukong: A 100 million large-scale chinese cross-modal pre-training benchmark. In NeurIPS, 2022.

[29] C. He, Z. Jin, C. Xu, J. Qiu, B. Wang, W. Li, H. Yan, J. Wang, and D. Lin. Wanjuan: A comprehensive multimodal dataset for advancing english and chinese large models. arXiv preprint arXiv:2308.10755, 2023.

[30] High-flyer. HAI-LLM: Efficient and lightweight training tool for large models, 2023. URL https://www.high-flyer.cn/en/blog/hai-llm.

[31] D. A. Hudson and C. D. Manning. Gqa: A new dataset for real-world visual reasoning and compositional question answering. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 6700–6709, 2019.

[32] A. Hurst, A. Lerer, A. P. Goucher, A. Perelman, A. Ramesh, A. Clark, A. Ostrow, A. Weli-hinda, A. Hayes, A. Radford, et al. Gpt-4v(ision) system card. 2023.

[33] S. Kazemzadeh, V. Ordonez, M. Matten, and T. Berg. Referitgame: Referring to objects in photographs of natural scenes. In Proceedings of the 2014 conference on empirical methods in natural language processing (EMNLP), pages 787–798, 2014.

[34] A. Kembhavi, M. Salvato, E. Kolve, M. Seo, H. Hajishirzi, and A. Farhadi. A diagram is worth a dozen images. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14, pages 235–251. Springer, 2016.

[35] A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, et al. Segment anything. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4015–4026, 2023.

[36] A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, et al. Segment anything. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4015–4026, 2023.

[37] Y. Kirstain, A. Polyak, U. Singer, S. Matiana, J. Penna, and O. Levy. Pick-a-pic: An open dataset of user preferences for text-to-image generation. In NeurIPS, 2023.

[38] M. Koupaee and W. Y. Wang. Wikihow: A large scale text summarization dataset. arXiv preprint arXiv:1810.09305, 2018.

[39] A. Kuznetsova, H. Rom, N. Alldrin, J. Uijlings, I. Krasin, J. Pont-Tuset, S. Kamali, S. Popov, M. Malloci, A. Kolesnikov, T. Duerig, and V. Ferrari. The open images dataset v4: Unified image classification, object detection, and visual relationship detection at scale. IJCV, 2020.

[40] LAION. Laion-aesthetics, 2023. URL https://laion.ai/blog/laion-aesthetics. Accessed: 2023-10-27.

[41] H. Laurençon, L. Saulnier, L. Tronchon, S. Bekman, A. Singh, A. Lozhkov, T. Wang, S. Karamcheti, A. M. Rush, D. Kiela, M. Cord, and V. Sanh. OBELICS: an open web-scale filtered dataset of interleaved image-text documents. In NeurIPS, 2023.

[42] H. Laurençon, A. Marafioti, V. Sanh, and L. Tronchon. Building and better understanding vision-language models: insights and future directions., 2024.

[43] H. Laurençon, L. Tronchon, M. Cord, and V. Sanh. What matters when building vision-language models?, 2024.

[44] H. Laurençon, L. Tronchon, and V. Sanh. Unlocking the conversion of web screenshots into html code with the websight dataset, 2024.

[45] B. Li, Y. Zhang, D. Guo, R. Zhang, F. Li, H. Zhang, K. Zhang, P. Zhang, Y. Li, Z. Liu, et al. Llava-onevision: Easy visual task transfer. arXiv preprint arXiv:2408.03326, 2024.

[46] D. Li, Y. Liu, H. Wu, Y. Wang, Z. Shen, B. Qu, X. Niu, G. Wang, B. Chen, and J. Li. Aria: An open multimodal native mixture-of-experts model. arXiv preprint arXiv:2410.05993, 2024.

[47] F. Li, R. Zhang, H. Zhang, Y. Zhang, B. Li, W. Li, Z. Ma, and C. Li. Llava-next-interleave: Tackling multi-image, video, and 3d in large multimodal models. arXiv preprint arXiv:2407.07895, 2024.

[48] L. Li, Y. Wang, R. Xu, P. Wang, X. Feng, L. Kong, and Q. Liu. Multimodal ArXiv: A dataset for improving scientific comprehension of large vision-language models. In ACL, 2024.

[49] L. Li, Y. Wang, R. Xu, P. Wang, X. Feng, L. Kong, and Q. Liu. Multimodal arxiv: A dataset for improving scientific comprehension of large vision-language models. arXiv preprint arXiv:2403.00231, 2024.

[50] X. Li, F. Zhang, H. Diao, Y. Wang, X. Wang, and L.-Y. Duan. Densefusion-1m: Merging vision experts for comprehensive multimodal perception. arXiv preprint arXiv:2407.08303, 2024.

[51] Z. Li, X. Yang, K. Choi, W. Zhu, R. Hsieh, H. Kim, J. H. Lim, S. Ji, B. Lee, X. Yan, et al. Mmsci: A dataset for graduate-level multi-discipline multimodal scientific understanding. arXiv preprint arXiv:2407.04903, 2024.

[52] F. Lin, J. Yuan, S. Wu, F. Wang, and Z. Wang. Uninext: Exploring a unified architecture for vision recognition. In Proceedings of the 31st ACM International Conference on Multimedia, pages 3200–3208, 2023.

[53] A. Liu, B. Feng, B. Wang, B. Wang, B. Liu, C. Zhao, C. Dengr, C. Ruan, D. Dai, D. Guo, et al. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. arXiv preprint arXiv:2405.04434, 2024.

[54] H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. Advances in neural information processing systems, 36, 2023.

[55] H. Liu, C. Li, Y. Li, B. Li, Y. Zhang, S. Shen, and Y. J. Lee. Llava-next: Improved reasoning, ocr, and world knowledge, January 2024. URL https://llava-vl.github.io/blog/2024-01-30-llava-next/.

[56] S. Liu, Z. Zeng, T. Ren, F. Li, H. Zhang, J. Yang, Q. Jiang, C. Li, J. Yang, H. Su, et al. Grounding dino: Marrying dino with grounded pre-training for open-set object detection. In European Conference on Computer Vision, pages 38–55. Springer, 2025.

[57] Y. Liu, Z. Li, B. Yang, C. Li, X. Yin, C.-l. Liu, L. Jin, and X. Bai. On the hidden mystery of ocr in large multimodal models. arXiv preprint arXiv:2305.07895, 2023.

[58] Y. Liu, H. Duan, Y. Zhang, B. Li, S. Zhang, W. Zhao, Y. Yuan, J. Wang, C. He, Z. Liu, et al. Mmbench: Is your multi-modal model an all-around player? In European Conference on Computer Vision, pages 216–233. Springer, 2025.

[59] H. Lu, W. Liu, B. Zhang, B. Wang, K. Dong, B. Liu, J. Sun, T. Ren, Z. Li, H. Yang, et al. Deepseek-vl: towards real-world vision-language understanding. arXiv preprint arXiv:2403.05525, 2024.

[60] P. Lu, H. Bansal, T. Xia, J. Liu, C. Li, H. Hajishirzi, H. Cheng, K.-W. Chang, M. Galley, and J. Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In The Twelfth International Conference on Learning Representations.

[61] P. Lu, L. Qiu, J. Chen, T. Xia, Y. Zhao, W. Zhang, Z. Yu, X. Liang, and S.-C. Zhu. Iconqa: A new benchmark for abstract diagram understanding and visual language reasoning. arXiv preprint arXiv:2110.13214, 2021.

[62] C. Ma, Y. Jiang, J. Wu, Z. Yuan, and X. Qi. Groma: Localized visual tokenization for grounding multimodal large language models. In European Conference on Computer Vision, pages 417–435. Springer, 2025.

[63] Y. Ma, X. Liu, X. Chen, W. Liu, C. Wu, Z. Wu, Z. Pan, Z. Xie, H. Zhang, L. Zhao, et al. Janusflow: Harmonizing autoregression and rectified flow for unified multimodal understanding and generation. arXiv preprint arXiv:2411.07975, 2024.

[64] J. Mao, J. Huang, A. Toshev, O. Camburu, A. L. Yuille, and K. Murphy. Generation and comprehension of unambiguous object descriptions. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 11–20, 2016.

[65] A. Masry, D. X. Long, J. Q. Tan, S. Joty, and E. Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. arXiv preprint arXiv:2203.10244, 2022.

[66] M. Mathew, D. Karatzas, and C. Jawahar. Docvqa: A dataset for vqa on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2200–2209, 2021.

[67] M. Mathew, V. Bagal, R. Tito, D. Karatzas, E. Valveny, and C. Jawahar. Infographicvqa. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pages 1697–1706, 2022.

[68] A. Mitra, H. Khanpour, C. Rosset, and A. Awadallah. Orca-math: Unlocking the potential of slms in grade school math, 2024.

[69] OpenAI. Gpt-4v(ision) system card. https://openai.com/research/gpt-4v-system-card, 2023.

[70] B. Peng, C. Li, P. He, M. Galley, and J. Gao. Instruction tuning with gpt-4. arXiv preprint arXiv:2304.03277, 2023.

[71] Z. Peng, W. Wang, L. Dong, Y. Hao, S. Huang, S. Ma, and F. Wei. Kosmos-2: Grounding multimodal large language models to the world. arXiv preprint arXiv:2306.14824, 2023.

[72] B. A. Plummer, L. Wang, C. M. Cervantes, J. C. Caicedo, J. Hockenmaier, and S. Lazebnik. Flickr30k entities: Collecting region-to-phrase correspondences for richer image-to-sentence models. In Proceedings of the IEEE international conference on computer vision, pages 2641–2649, 2015.

[73] B. Saleh and A. Elgammal. Large-scale classification of fine-art paintings: Learning the right metric on the right feature. arXiv preprint arXiv:1505.00855, 2015.

[74] S. Shah, A. Mishra, N. Yadati, and P. P. Talukdar. Kvqa: Knowledge-aware visual question answering. In Proceedings of the AAAI conference on artificial intelligence, volume 33, pages 8876–8884, 2019.

[75] S. Shao, Z. Li, T. Zhang, C. Peng, G. Yu, X. Zhang, J. Li, and J. Sun. Objects365: A large-scale, high-quality dataset for object detection. In Proceedings of the IEEE/CVF international conference on computer vision, pages 8430–8439, 2019.

[76] W. Shi, Z. Hu, Y. Bin, J. Liu, Y. Yang, S.-K. Ng, L. Bing, and R. K.-W. Lee. Math-llava: Bootstrapping mathematical reasoning for multimodal large language models. arXiv preprint arXiv:2406.17294, 2024.

[77] A. Singh, V. Natarajan, M. Shah, Y. Jiang, X. Chen, D. Batra, D. Parikh, and M. Rohrbach. Towards vqa models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 8317–8326, 2019.

[78] V. Singla, K. Yue, S. Paul, R. Shirkavand, M. Jayawardhana, A. Ganjdanesh, H. Huang, A. Bhatele, G. Somepalli, and T. Goldstein. From pixels to prose: A large dataset of dense image captions. CoRR, abs/2406.10328, 2024.

[79] K. Srinivasan, K. Raman, J. Chen, M. Bendersky, and M. Najork. Wit: Wikipedia-based image text dataset for multimodal multilingual machine learning. In SIGIR, page 2443–2449, 2021.

[80] K. Sun, J. Pan, Y. Ge, H. Li, H. Duan, X. Wu, R. Zhang, A. Zhou, Z. Qin, Y. Wang, J. Dai, Y. Qiao, L. Wang, and H. Li. Journeydb: A benchmark for generative image understanding. In NeurIPS, 2023.

[81] G. Team, P. Georgiev, V. I. Lei, R. Burnell, L. Bai, A. Gulati, G. Tanzer, D. Vincent, Z. Pan, S. Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024.

[82] B. Thomee, D. A. Shamma, G. Friedland, B. Elizalde, K. Ni, D. Poland, D. Borth, and L.-J. Li. Yfcc100m: The new data in multimedia research. Communications of the ACM, 59(2):64–73, 2016.

[83] S. Tong, E. L. Brown II, P. Wu, S. Woo, A. J. IYER, S. C. Akula, S. Yang, J. Yang, M. Middepogu, Z. Wang, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. In The Thirty-eighth Annual Conference on Neural Information Processing Systems.

[84] S. Toshniwal, W. Du, I. Moshkov, B. Kisacanin, A. Ayrapetyan, and I. Gitman. Openmathinstruct-2: Accelerating ai for math with massive open-source instruction data. arXiv preprint arXiv:2410.01560, 2024.

[85] J. Wang, P. Zhang, T. Chu, Y. Cao, Y. Zhou, T. Wu, B. Wang, C. He, and D. Lin. V3det: Vast vocabulary visual detection dataset. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 19844–19854, 2023.

[86] L. Wang, H. Gao, C. Zhao, X. Sun, and D. Dai. Auxiliary-loss-free load balancing strategy for mixture-of-experts. CoRR, abs/2408.15664, 2024. doi: 10.48550/ARXIV.2408.15664. URL https://doi.org/10.48550/arXiv.2408.15664.

[87] P. Wang, S. Wang, J. Lin, S. Bai, X. Zhou, J. Zhou, X. Wang, and C. Zhou. One-peace: Exploring one general representation model toward unlimited modalities. arXiv preprint arXiv:2305.11172, 2023.

[88] P. Wang, S. Bai, S. Tan, S. Wang, Z. Fan, J. Bai, K. Chen, X. Liu, J. Wang, W. Ge, et al. Qwen2-vl: Enhancing vision-language model's perception of the world at any resolution. arXiv preprint arXiv:2409.12191, 2024.

[89] W. Wang, M. Shi, Q. Li, W. Wang, Z. Huang, L. Xing, Z. Chen, H. Li, X. Zhu, Z. Cao, et al. The all-seeing project: Towards panoptic visual recognition and understanding of the open world. arXiv preprint arXiv:2308.01907, 2023.

[90] W. Wang, Y. Ren, H. Luo, T. Li, C. Yan, Z. Chen, W. Wang, Q. Li, L. Lu, X. Zhu, et al. The all-seeing project v2: Towards general relation comprehension of the open world. In European Conference on Computer Vision, pages 471–490. Springer, 2025.

[91] Y. Wei, Z. Wang, J. Liu, Y. Ding, and L. Zhang. Magicoder: Empowering code generation with OSS-instruct. In Proceedings of the 41st International Conference on Machine Learning, volume 235 of Proceedings of Machine Learning Research, pages 52632–52657. PMLR, 21–27 Jul 2024. URL https://proceedings.mlr.press/v235/wei24h.html.

[92] C. Wendler. wendlerc/renderedtext.

[93] C. Wendler. Renderedtext dataset. https://huggingface.co/datasets/wendlerc/RenderedText, 2023. Accessed: 2023-10-17.

[94] C. Wu, X. Chen, Z. Wu, Y. Ma, X. Liu, Z. Pan, W. Liu, Z. Xie, X. Yu, C. Ruan, et al. Janus: Decoupling visual encoding for unified multimodal understanding and generation. arXiv preprint arXiv:2410.13848, 2024.

[95] xAI. Grok-1.5 vision preview. 2024.

[96] B. Xiao, H. Wu, W. Xu, X. Dai, H. Hu, Y. Lu, M. Zeng, C. Liu, and L. Yuan. Florence-2: Advancing a unified representation for a variety of vision tasks. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 4818–4829, 2024.

[97] H. Xu, Q. Ye, M. Yan, Y. Shi, J. Ye, Y. Xu, C. Li, B. Bi, Q. Qian, W. Wang, et al. mplug-2: A modularized multi-modal foundation model across text, image and video. In International Conference on Machine Learning, pages 38728–38748. PMLR, 2023.

[98] Z. Xu, F. Jiang, L. Niu, Y. Deng, R. Poovendran, Y. Choi, and B. Y. Lin. Magpie: Alignment data synthesis from scratch by prompting aligned llms with nothing. arXiv preprint arXiv:2406.08464, 2024.

[99] Y. Yao, T. Yu, A. Zhang, C. Wang, J. Cui, H. Zhu, T. Cai, H. Li, W. Zhao, Z. He, et al. Minicpm-v: A gpt-4v level mllm on your phone. arXiv preprint arXiv:2408.01800, 2024.

[100] K. Ying, F. Meng, J. Wang, Z. Li, H. Lin, Y. Yang, H. Zhang, W. Zhang, Y. Lin, S. Liu, et al. Mmt-bench: A comprehensive multimodal benchmark for evaluating large vision-language models towards multitask agi. In Forty-first International Conference on Machine Learning.

[101] L. Yu, P. Poirson, S. Yang, A. C. Berg, and T. L. Berg. Modeling context in referring expressions. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11-14, 2016, Proceedings, Part II 14, pages 69–85. Springer, 2016.

[102] L. Yu, W. Jiang, H. Shi, J. Yu, Z. Liu, Y. Zhang, J. T. Kwok, Z. Li, A. Weller, and W. Liu. Metamath: Bootstrap your own mathematical questions for large language models. arXiv preprint arXiv:2309.12284, 2023.

[103] Y.-Q. Yu, M. Liao, J. Zhang, and J. Wu. Texthawk2: A large vision-language model excels in bilingual ocr and grounding with 16x fewer tokens. arXiv preprint arXiv:2410.05261, 2024.

[104] Y. Yuan, X. Liu, W. Dikubab, H. Liu, Z. Ji, Z. Wu, and X. Bai. Syntax-aware network for handwritten mathematical expression recognition. arXiv preprint arXiv:2203.01601, 2022.

[105] X. Yue, Y. Ni, K. Zhang, T. Zheng, R. Liu, G. Zhang, S. Stevens, D. Jiang, W. Ren, Y. Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 9556–9567, 2024.

[106] X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer. Sigmoid loss for language image pretraining. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11975–11986, 2023.

[107] H. Zhang, M. Gao, Z. Gan, P. Dufter, N. Wenzel, F. Huang, D. Shah, X. Du, B. Zhang, Y. Li, et al. Mm1.5: Methods, analysis & insights from multimodal llm fine-tuning. arXiv preprint arXiv:2409.20566, 2024.

[108] H. Zhang, H. You, P. Dufter, B. Zhang, C. Chen, H.-Y. Chen, T.-J. Fu, W. Y. Wang, S.-F. Chang, Z. Gan, et al. Ferret-v2: An improved baseline for referring and grounding with large language models. arXiv preprint arXiv:2404.07973, 2024.

[109] R. Zhang, X. Wei, D. Jiang, Y. Zhang, Z. Guo, C. Tong, J. Liu, A. Zhou, B. Wei, S. Zhang, P. Gao, and H. Li. Mavis: Mathematical visual instruction tuning, 2024. URL https://arxiv.org/abs/2407.08739.

[110] B. Zheng, B. Gou, J. Kil, H. Sun, and Y. Su. Gpt-4v(ision) is a generalist web agent, if grounded. 2024. URL https://openreview.net/forum?id=piecKJ2D1B.

[111] X. Zheng, D. Burdick, L. Popa, P. Zhong, and N. X. R. Wang. Global table extractor (gte): A framework for joint table identification and cell structure recognition using visual context. Winter Conference for Applications in Computer Vision (WACV), 2021.

[112] X. Zhong, E. Shafiei Bavani, and A. Jimeno-Yepes. Image-based table recognition: Data, model, and evaluation. In ECCV, volume 12366, pages 564–580, 2020.
