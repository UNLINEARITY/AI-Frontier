---
id: zai:cogvlm2-visual-language-models-for-image-and-video-understanding
title: CogVLM2: Visual Language Models for Image and Video Understanding
source_url: https://github.com/zai-org/CogVLM2
source_sha256: 0ca5395ee49e0985ff3f792bc92d49319eb95b69dc9bb952c906f604e1223207
ocr_sha256: dfd2b2b8a221c5717a4d276536803a404fd57e51b79914c958d51459b673d330
---

# CogVLM2: Visual Language Models for Image and Video Understanding

Wenyi Hong Weihan Wang Ming Ding Wenmeng Yu Qingsong Lv Yan Wang
Yean Cheng Shiyu Huang Junhui Ji Zhao Xue Lei Zhao Zhuoyi Yang Xiaotao Gu Xiaohan Zhang Guanyu Feng Da Yin Zihan Wang Ji Qi Xixuan Song Peng Zhang Debing Liu Bin Xu Juanzi Li Yuxiao Dong Jie Tang $^{1}$ Zhipu AI $^{2}$ Tsinghua University

Core contributors: Wenyi, Weihan, Ming, Wenmeng, Qingsong, Yan, Yean, Shiyu and Junhui.

ZHIPU·AI

## Abstract

Beginning with VisualGLM and CogVLM, we are continuously exploring VLMs in pursuit of enhanced vision-language fusion, efficient higher-resolution architecture, and broader modalities and applications. Here we propose the CogVLM2 family, a new generation of visual language models for image and video understanding including CogVLM2, CogVLM2-Video and GLM-4V. As an image understanding model, CogVLM2 inherits the visual expert architecture with improved training recipes in both pre-training and post-training stages, supporting input resolution up to $1344 \times 1344$ pixels. As a video understanding model, CogVLM2-Video integrates multi-frame input with timestamps and proposes automated temporal grounding data construction. Notably, CogVLM2 family has achieved state-of-the-art results on benchmarks like MMBench, MM-Vet, TextVQA, MVBench and VCG-Bench. All models are open-sourced in https://github.com/THUDM/CogVLM2 and https://github.com/THUDM/GLM-4, contributing to the advancement of the field.

![](images/6400f8671435d7b64b0fa0f441b005efb0069d0806e9a3e5c5821590a6c3f269.webp)  
Figure 1: Overview of CogVLM family.

## 1 Introduction

In recent years, large language models (LLMs) have demonstrated increasingly powerful language comprehension and generation capabilities, and are gradually helpful to our daily life. Despite their extensive knowledge and strong capability, LLMs are limited to accepting only text-based input, which significantly restricts their range of applications and prevents them from acquiring broader knowledge from the vast amounts of visual data available. Therefore, how to equip LLMs with the capability of perceiving the world visually, i.e. to develop visual language models (VLMs) has become a popular research topic.

Since April 2023, CogVLM Team are actively engaged in the research of visual language models. As shown in Figure 1, we have successively open-sourced a family of visual language models covering a wide range of modalities and capabilities including image understanding, video understanding, visual grounding, GUI (Graphical User Interfaces) agent, etc.

As our initial effort in developing a visual language model, VisualGLM is the first open-source multi-modal dialog language model that supports both Chinese and English. The model is built on an architecture similar to BLIP-2 [33] and is trained based on the ChatGLM-6B.

While VLMs are all built upon powerful LLMs, we have observed that VLMs typically employ shallow alignment techniques to connect image features with the LLM, which hinders deep integration and understanding between visual and linguistic modalities. To overcome this, we proposed CogVLM $[78]$ and its grounding version CogVLM-grounding. CogVLM features the design of visual experts, which enables a deep fusion of vision language features without sacrificing natural language performance.

To explore VLM's application in the domain of GUI agents, we proposed CogAgent [20] based on CogVLM's robust visual understanding capabilities. We propose a high-resolution cross-module to efficiently enhance the image resolution processed by the model to $1120 \times 1120$ pixels, thereby improving its text recognition and GUI comprehension abilities.

To further boost the visual understanding capability, we proposed the CogVLM2 (CogVLM2-LLaMA3-8B) model based on LLaMA3-8B and the GLM-4V-9B model based on GLM-4-9B. Both CogVLM2 and GLM-4V share nearly the same enhanced training recipe, while the only difference is that CogVLM2 adopts visual expert to preserve language capability while GLM-4V uses text-image co-training. CogVLM2 has surpassed many latest closed-source models in natural image understanding and OCR capabilities, achieving top scores on various benchmarks including MMBench [45], VCR [92], MM-Vet [86], TextVQA [72], DocVQA [61], and ChartQA [58]. GLM-4V-9B complemented CogVLM2's performance, excelling in OCRbench with the highest score among all models. It also showed strong results in MMStar [11], AI2D [26] and MMMU [88], often outperforming other open-source models. These results demonstrate the versatility and effectiveness of both models across a wide range of visual understanding tasks.

To extend CogVLM family's modality to video, recently we proposed CogVLM2-Video. We propose an automated temporal grounding data construction method based on visual models, and introduce multi-frame video images and timestamps as encoder inputs. CogVLM2-Video not only achieves state-of-the-art performance on public video understanding benchmarks but also excels in video captioning and temporal grounding, providing a powerful tool for subsequent tasks such as video generation and video summarization.

In summary, the research and advancements of the CogVLM model family focus on, but are not limited to, the following aspects:

\- Enhanced vision-language fusion. Vision-language fusion is a critical topic in VLM training. In VisualGLM (2023.5), we utilize Qformer as the only trainable parameters to align the image and language spacer. To achieve deeper vision-language alignment without compromising language performance, we designed the Visual Expert architecture and employed it in CogVLM and CogVLM2 (2023.10). Aiming to develop natively multimodal models and promote further multimodal integration, we are actively exploring mixed vision-language training of text and image data such as in GLM-4V-9B (2024.6).

\- Higher input resolution with efficient architecture. While there is a widespread demand for high-resolution image understanding such as fine-grained image recognition and document understanding, it often results in prohibitive memory and computational costs. To overcome this, we proposed efficient high-resolution cross-module in the design of CogAgent (2023.12), increasing the input resolution of general-domain VLM to $1120 \times 1120$ for the first time. We further investigated post-downsample, i.e. downsample the output feature of image encoder, in the training of CogVLM2, GLM-4V and CogVLM2-Video (2024.5), and found that a $2 \times 2$ post-downsample with convolutional operator results in almost no noticeable performance degradation, allowing the image sequences to be further shortened.

\- Broader modalities and applications. Since our research on CogVLM, we have progressively being aware of the powerful visual comprehension capabilities of VLM. Therefore, we are dedicated to extending its applications and modalities further, such as visual grounding in CogVLM-grounding (2023.10), GUI agent in CogAgent (2023.12) and video understanding (2024.7).

It is noteworthy that we have open-sourced all the aforementioned VLM models to the research community. We hope that our efforts can provide a foundation and offer insights to ongoing research and development in the field of VLM.

## 2 The CogVLM2 Family

The CogVLM family of models comprises four key components: a Vision Transformer (ViT [3]) encoder, an adapter, a language model, and an optional visual expert module. Table 1 provides a comparison of different model architectures within the CogVLM series. Figure 2 shows the overall architecture of all CogVLM2 models including CogVLM2, CogVLM2-Video and GLM-4V.

The ViT encoder transforms discrete raw image inputs into continuous image features rich in semantic content. We employ the state-of-the-art EVA-CLIP [74] model as our image encoder, which demonstrates robust performance across various language model sizes and architectural designs.

The adapter serves as a bridge between visual and linguistic features. While existing approaches like BLIP-2 $[33]$ and Qwen-VL $[5]$ utilize Q-former for feature alignment, and models such as LLaVA $[43]$ and PaLI $[13]$ implement a linear layer for this purpose, both methods have limitations. Q-former significantly reduces image sequence length but introduces lossy transformation, sacrificing image details and spatial information. Conversely, LLaVA's linear mapping, though simple and effective, suffers from computational inefficiency due to extended image sequences and the limited expressive capacity of a single linear layer.

To address these challenges, our adapter incorporates a $2 \times 2$ convolutional layer followed by a SwiGLU [71] module. This design reduces the sequence length output by the ViT to one-quarter of its original size through the convolutional layer. Subsequently, the SwiGLU module aligns these features with linguistic representations, achieving a near-lossless transformation that preserves critical image information while enhancing computational efficiency.

CogVLM2 Similar to the first generation of CogVLM, CogVLM2 features the architecture of visual expert in both the attention and FFN module. This architectural innovation facilitates a deep fusion of visual and linguistic features while preserving the model's inherent language capabilities. For a comprehensive analysis of this implementation, readers are referred to the CogVLM study $[78]$. Different from the first generation model, CogVLM2 further adopts $2 \times 2$ downsampling module to increase input resolution while preserving efficiency, and using LLaMA3-8B as the LLM backbone. Besides, we continuously enhance the pre-training as well as post-training data from both diversity and quality aspects, which is detailed in Sec 3.1 and Sec 4.1.

CogVLM2-Video Currently, the mainstream approach in video understanding involves using image encoders to extract frames from videos, encoding them, and then designing encoding compression modules (e.g., temporal pooling [53; 81] or Q-Former modules [90; 35]) to compress the video encoding information before inputting it into a large language model (LLM) for joint understanding with textual inputs. Although this method effectively compresses video information, it causes the model to lose temporal awareness, preventing it from accurately associating video frames with precise timestamps. Consequently, the model lacks the capability for temporal localization, timestamp detection, and summarizing key moments. Additionally, video understanding models trained with existing temporal grounding annotated data are limited by the data's scope and the fixed format of question-answering [79; 51; 67; 39], resulting in a lack of open-domain question-answering and processing capabilities. To address these issues, we propose CogVLM2-Video, an extended video model based on the CogVLM2 image understanding model. This model not only achieves state-of-the-art performance in open-domain question-answering but also perceives timestamp information within videos, enabling temporal localization and related question-answering. Specifically, we extract frames from the input video segments and annotate them with timestamp information, allowing the subsequent language model to accurately know the exact time each frame corresponds to in the original video.

Table 1: Comparison of different model architectures. CA denotes cross attention.

<table><tr><td>Model</td><td>Parameters</td><td>Image Encoder</td><td>LLM Backbone</td><td>Adapter</td><td>Visual Expert</td></tr><tr><td>VisualGLM</td><td>7B</td><td>EVA-CLIP-G</td><td>ChatGLM-6B</td><td>Q-former</td><td>✕</td></tr><tr><td>CogVLM</td><td>17B</td><td>EVA-CLIP-E</td><td>Vicuna-1.5-7B</td><td>SwiGLU</td><td>✕</td></tr><tr><td>CogAgent</td><td>18B</td><td>EVA-CLIP-L/E</td><td>Vicuna-1.5-7B</td><td>CA + SwiGLU</td><td>✕</td></tr><tr><td>CogVLM2</td><td>19B</td><td>EVA-CLIP-E</td><td>LLaMA3-8B</td><td>Conv + SwiGLU</td><td>✕</td></tr><tr><td>GLM-4V-9B</td><td>13B</td><td>EVA-CLIP-E</td><td>GLM4-9B</td><td>Conv + SwiGLU</td><td>✕</td></tr><tr><td>CogVLM2-Video</td><td>12B</td><td>EVA-CLIP-E</td><td>LLaMA3-8B</td><td>Conv + SwiGLU</td><td>✕</td></tr></table>

GLM-4V With the similar training recipe and model architecture as CogVLM2, we further propose GLM-4V, a 13-billion-parameter bilingual visual language model to explore the image understanding capabilities in both English and Chinese. GLM-4V-9B is pre-trained based on GLM-4-9B [17], a recently released open-sourced pre-trained bilingual language model by Zhipu AI. GLM-4V's architecture is similar to CogVLM2, and accommodates input images with a resolution of $1120 \times 1120$ pixels. The input images are first patchified and processed by a 4B-parameter ViT (EVA-E), downsampled by $2 \times 2$, then concatenated with language embeddings and fed into the language decoder. We chose a large-scale ViT because we found it critical to the performance of Chinese character recognition. To reduce deployment and computation costs, we preserved the model's language knowledge by image-language co-training instead of utilizing vision experts. However, we observed that the loss of language and image understanding exhibited a competitive relationship, inevitably leading to a slight degradation in the performance of language tasks. Additionally, we present GLM-4V-Plus models, pre-trained for both image and video understanding tasks using the same training recipe. GLM-4V-Plus achieved state-of-the-art performance on a series of image and video understanding benchmarks. Please refer to Table 4 and Table 5 for more details.

## 3 Pre-training

Pre-training is a foundational phase in the training of VLMs, designed to enhance the model's fundamental ability to understand complex multimodal data. This section provides a comprehensive overview of the methodologies and datasets employed in the pre-training of the CogVLM family. We first discuss our techniques for data processing and generation, including iterative refinement and synthetic data generation, then elaborate on the progressive construction of our pre-training datasets. Furthermore, we explore various pre-training settings that balance the integration of visual and language modalities to achieve optimal model performance across a diverse array of tasks.

### 3.1 Pre-training Data

The aim of visual language pre-training is to endow models with the capability to comprehend visual input and align with language space based on large-scale image-text pairs. While there are several open-source large-scale image-text pair datasets, such as LAION [68] and DataComp [15], they generally contain significant noise and obtaining high-quality image-text pairs is challenging. Additionally, these datasets focus on coarse-grained natural language descriptions of real images, resulting in limited distribution. To address this, we employs two main techniques to obtain and process the pre-training dataset:

Iterative Refinement. While large-scale image-text datasets provide with massive visual language knowledge, they are often noisy or weakly related. Therefore, we use iterative refinement to enhance the data quality. To begin with, the initial model is trained on publicly available datasets, and then used to re-annotate a new batch of data. The annotations generated by the model undergo meticulous manual correction to ensure their accuracy. The corrected data is subsequently used to iteratively refine and enhance future versions of the model. This iterative process fosters continuous improvement in the quality of the training data and, consequently, the model's performance.

![](images/06960fc06d996a294b3d65ee4091802f0e6a63aa5e6c69df1998feb38a6b2742.webp)  
Figure 2: The architecture of the CogVLM Family. Taking a high resolution image or the extracted frames from a given video, CogVLM models embed visual information with a pre-trained ViT Encoder and an Adapter. The embedded visual features are sent to a Visual Language Decoder. CogVLM2-Video is capable of answering image-related and video-related queries.

Synthetic Data Generation. The large-scale image-text datasets often focus on coarse-grained natural language descriptions of real images, resulting in limited distribution. For example, they commonly lack data for Chinese text recognition and GUI image understanding. To endow models with a more diverse range of fundamental visual capabilities, we create part of the datasets by synthesizing data according to specific rules or utilizing advanced tools to generate high-quality image-text pairs.

Utilizing these two techniques, the construction of pre-training data for CogVLM family is progressive and incremental. Here we presents the datasets and their usage in chronological order:

LAION-2B and COYO-700M [9] are two extensive, publicly available datasets comprising numerous images paired with corresponding captions. These datasets form the foundational base for the pre-training stages of all models in CogVLM family, offering a diverse collection of image-text pairs essential for effective model training.

LAION-40M-grounding is an in-house grounding dataset developed using LAION-400M [69] and GLIPv2 [91]. This specialized dataset is designed to enhance the model's grounding capabilities, making it particularly suitable for use in models such as CogVLM-grounding and CogAgent, which require precise and accurate grounding annotations.

The Digital World Grounding Dataset consists of 7 million English and 5 million Chinese entries. This dataset is created by crawling web pages with a web browser, capturing screenshots along with all visible DOM elements and their corresponding rendered boxes using Playwright $^{1}$. This comprehensive approach allows for the creation of REC (Referring Expression Comprehension) and REG (Referring Expression Generation) question-answer pairs, significantly enhancing the model's ability to understand and generate natural language descriptions for visual elements.

$^{1}$ https://playwright.dev

The Synthetic OCR Dataset is another vital component of the pre-training data. This dataset includes 120 million English and 150 million Chinese entries, focusing on four specific OCR scenarios: (1) fully generated OCR images with source text printed on the images using Python; (2) real-world images with extracted text obtained using PaddleOCR [32]; (3) academic papers with extracted LaTeX code by Nougat [8]; and (4) HTML or LaTeX code of tables and formulae rendered to images using various tools. This extensive dataset is utilized in models such as CogAgent, CogVLM2, and GLM-4V to enhance their OCR capabilities.

Finally, CLAY-1B is an in-house recaption dataset built upon LAION-2B and COYO-700M. This dataset is developed with the aid of a fine-tuned CogVLM model specifically designed to generate long, detailed captions for images. The Chinese captions in this dataset are translated by a fine-tuned ChatGLM. CLAY-1B is used in models like CogVLM2 and GLM-4V to improve their captioning abilities.

### 3.2 Pre-training Settings

With a pre-trained language model as a starting point, the primary objective during visual language pre-training is to incorporate the image modality into the model while minimizing potential decline in its language abilities. To achieve this, three main visual-language training methodologies are explored:

The first approach involves progressively enabling more trainable parameters as pre-training stages advance. For instance, in the initial stage of CogAgent, only the cross-attention layers are trained. As training progresses, additional parameters, such as those of the Vision Transformer (ViT) or other vision experts, are gradually made trainable. This staged approach ensures that the model can seamlessly integrate the image modality without compromising its pre-existing language capabilities.

The second approach involves training all parameters simultaneously but utilizing both language pre-training data and visual-language pre-training data. This method, particularly adopted in GLM-4V training, ensures that the model is exposed to a balanced mix of data types, thereby maintaining its language abilities while effectively incorporating visual information.

The third approach entails gradually increasing the input image resolution as training progresses. By starting with lower resolution images and progressively enhancing the resolution, the model can adapt to handling higher-quality visual information over time. This gradual increase in resolution allows the model to capture and comprehend the finer details in images, thereby enhancing its overall visual comprehension capabilities.

These pre-training settings are meticulously designed to optimize the integration of visual and language modalities, ensuring that the resulting models can perform effectively across a broad spectrum of tasks involving both text and images.

## 4 Post-training

### 4.1 Post-training Data

Image Post-Training Datasets. Our image post-training datasets is composed of a collection of open-sourced visual question-answering (VQA) datasets and annotated alignment data.

The whole collection of VQA datasets are listed in Table 2. Experimental results show that incorporating more and broader VQA data can continuously and effectively enhance the model's performance. Consequently, in comparison to CogVLM [78], we added more VQA datasets in CogVLM2 and GLM-4V. During our experiments, we observed that add VQA data with concise responses (such as VQAv2 [4]) could detract from the model's conversational performance. To deal with it, we prefixed concise answers with "Short Answer" to distinguish VQA-type concise responses from dialogue-type responses, thereby reducing interference between the two.

Moreover, we meticulously annotated approximately 300K alignment corpora. Based on the characteristics of the images and instructions, these corpora are categorized into different categories for proportional control during training. Additionally, we annotated 50K preference alignment corpora to steer the model towards generating outputs that align with human preferences.

Table 2: VQA datasets used in image understanding models. The "Type" column signifies the format of the answers provided. "0" corresponds to concise responses, such as multiple-choice, Y/N, etc. "1" denotes comprehensive answers that incorporate a chain of thought processes.

<table><tr><td>Categories</td><td>Datasets</td><td>Type</td><td>CogVLM</td><td>CogVLM2</td><td>GLM4V-9B</td></tr><tr><td rowspan="6">General QA</td><td>OKVQA [55]</td><td>0</td><td>√</td><td>√</td><td>√</td></tr><tr><td>STVQA [7]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>VGQA [30]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>VQAV2 [4]</td><td>0</td><td>√</td><td>√</td><td>√</td></tr><tr><td>A-OKVQA [70]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td>TQA [28]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td rowspan="5">OCR</td><td>IAM [56]</td><td>1</td><td></td><td></td><td>√</td></tr><tr><td>DocVQA [62]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>OCRVQA [64]</td><td>0</td><td>√</td><td>√</td><td>√</td></tr><tr><td>TextVQA [73]</td><td>0</td><td>√</td><td>√</td><td>√</td></tr><tr><td>Rendered_text $^{2}$ </td><td>0</td><td></td><td></td><td>√</td></tr><tr><td rowspan="8">Math &amp; Science</td><td>GeoMetry3K [47]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>Geo170K [16]</td><td>1</td><td></td><td>√</td><td>√</td></tr><tr><td>GeoQA [10]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>Geomverse [25]</td><td>1</td><td></td><td></td><td>√</td></tr><tr><td>Raven [89]</td><td>1</td><td></td><td></td><td>√</td></tr><tr><td>InterGPS [47]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td>Ai2D [26]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td>ScienceQA [48]</td><td>1</td><td>√</td><td>√</td><td>√</td></tr><tr><td rowspan="7">Chart Analysis</td><td>ChartQA [57]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>FigureVQA [24]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>InfoVQA [60]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>DVQA [22]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>ArxivQA [37]</td><td>1</td><td></td><td>√</td><td>√</td></tr><tr><td>TabMWP [49]</td><td>1</td><td></td><td></td><td>√</td></tr><tr><td>VQARAD [31]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td rowspan="6">Other</td><td>VSR [40]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td>TDIUC [23]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>TallyQA [1]</td><td>0</td><td></td><td>√</td><td>√</td></tr><tr><td>IconQA [50]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td>VisText [75]</td><td>0</td><td></td><td></td><td>√</td></tr><tr><td>Diagram_image_to_text $^{3}$ </td><td>1</td><td></td><td></td><td>√</td></tr></table>

Table 3: Datasets used in video understanding models.

<table><tr><td>Categories</td><td>Datasets</td></tr><tr><td rowspan="2">Video Caption</td><td>In-house Detailed Caption Dataset</td></tr><tr><td>VideoChat [34], VideoChatGPT [53], NExT-QA [80]</td></tr><tr><td rowspan="3">Video QA</td><td>CLEVRER [84], Kinetics-710 [36], SthSthV2 [18]</td></tr><tr><td>Ego4D [19], TGIF-QA [21], WebVidQA [82]</td></tr><tr><td>In-house VideoQA Dataset</td></tr><tr><td>Temporal Grounding</td><td>TQA Dataset</td></tr></table>

![](images/3a9aa556ab4d87614a3e02019901250728b47d89255aea4993a48bd8db921512.webp)  
Figure 3: The pipeline for temporal grounding data generation. In this pipeline, we first extract frames from the video and then use CogVLM2 for image captioning. Next, we use GPT-4o to evaluate the series of image captions for each video, identifying videos with significant scene content changes and filtering out those with minor scene content changes. Finally, using a few-shot approach, GPT-4o generates time-related question-answer pairs based on the image captions. More details can be found in Appendix A.

Video TQA Dataset. The training of video understanding models using existing temporal grounding annotation data is limited by the scope of the data and the fixed format of question and answer pairs $[79; 51; 67; 39]$, lacking the capability for open-domain question answering and processing. Compared to the plain text data used to train LLMs and the image understanding data used to train VLMs, the annotation cost for high-quality video question answering and temporal grounding data is extremely high. Manual annotation alone cannot meet the demands of large-scale training. To prepare temporal grounding data suitable for large-scale training, we developed a fully automated video question-answering data generation process as shown in Figure 3. We leverage the latest image understanding models to extract frame-level understanding from video data, and then use GPT-4o $[65]$ for data filtering and generation. Through this automated data processing workflow and large-scale training, CogVLM2-Video not only excels on public benchmarks but also possesses the temporal question-answering capability that most previous video models lacked. Through this pipeline, we ultimately generated 30k Temporal Grounding Question and Answer (TQA) data points. More details for generating the TQA dataset can be found in Appendix A.

### 4.2 Post-training Settings

Image Supervised Fine-tuning. In CogVLM2 and GLM-4V, we employed a two-stage SFT training approach. In the first stage, we utilized all VQA training datasets and the 300K alignment corpora to enhance the model's foundational capabilities, addressing the limitations of pre-training on image captioning tasks. In the second stage, we selected a subset of VQA datasets and the 50K preference alignment data to optimize the model's output style, closely aligning with human preferences.

In the first stage, the model underwent 3000 iterations with a learning rate of 1e-5 and a global batch size of 2340. Subsequently, in the second stage, we reduced the global batch size to 1150 for 750 steps. We performed the image SFT process by fine-tuning all parameters. To enhance and ensure the stability of the training, we activated the visual encoder's parameters and adjusted its learning rate to be one-tenth of that used for the remaining training parameters.

Video Supervised Fine-tuning. Starting from a pre-trained $224 \times 224$ variant of CogVLM2 image understanding model, CogVLM2-Video takes 24 frames as input and extract visual information sequentially. We add an additional convolution layer with $2 \times 2$ kernel at the end of the ViT model to further compress the video features. The training process consists of two stages: instruction tuning and temporal grounding tuning. All the parameters are trainable throughout these two stages. In the instruction tuning stage, in-house detailed caption data and public available question-answering data are utilized to improving the general video understanding capability of the model, with a learning rate of 4e - 6. We mainly used the instruction data provided in VideoChat2, without the simple caption datasets. We also collected an in-house video QA dataset for better temporal understanding. A total of 330k video samples are utilized in the instruction tuning. In the temporal grounding tuning stage, CogVLM2-Video is trained on the TQA Dataset with a learning rate of 1e - 6. The complete training process takes around 8 hours with a cluster of 8 nodes of NVIDIA A100 machines. For different application senarios, we release two models: "cogvlm2-video-llama3-base" and "cogvlm2-video-llama3-chat". "cogvlm2-video-llama3-base" is the model trained with datasets in stage one, excelling the existing video understanding benchmarks; "cogvlm2-video-llama3-chat" is the model further fine-tuned on the TQA Dataset, which has the temporal grounding capability. Please refer to Table 3 for detailed video instruction corpus.

## 5 Evaluation

Here we evaluate our CogVLM2 family, including CogVLM2, CogVLM2-Video, GLM-4V-9B. Following the training recipe of GLM-4V-9B and CogVLM2-Video, we further pre-trained GLM-4V-Plus, powerful internal visual language models capable of image and video understanding which are available at Zhipu MaaS platform $^{4}$. Our comprehensive evaluation of the CogVLM2 family spans a wide range of image and video understanding tasks, demonstrating its capabilities across diverse visual domains.

![](images/df4ef318002ff5b62ec9fa77ce3475df5274a3093ba25a69feecaa6afd03d7f5.webp)  
(a) Evaluation results on image tasks

![](images/fdf553f9c6b8fc3952bd8a9e0e84c4eb663ea080f0cff990ee0e3356d1e621d0.webp)  
(b) Evaluation results on video tasks.  
Figure 4: Performance visualization of CogVLM2 family with radar charts.

### 5.1 Evaluation of Image Tasks

We evaluate our models on multiple image tasks alongside widely used large visual language models, including both proprietary and open-source variants, as detailed in Table 4. To comprehensively assess the performance of our models, we select the following tasks: (1) OCR comprehension: TextVQA [72], DocVQA [63], OCRbench [46], VCR [92]); (2) Chart and diagram understanding: ChartQA [59], AI2D [27]; (3) Subject-specific question answering: MMMU [88]; (4) General question answering: MMVet [87], MMBench [45], MMStar [11] and MME [85]. Compared to open-source models of similar parameter scales, CogVLM2 and GLM-4V-9B achieve state-of-the-art performance on most tasks, and even surpass models of much larger scale such as Mini-Gemini 34B, LLaVA-NeXT-110B and proprietary models such as QwenVL-Plus, Claude3-Opus, Gemini 1.5 Pro, GPT-4v-20231106 on multiple benchmarks.

### 5.2 Evaluation of Video Tasks

CogVLM2-Video achieves state-of-the-art performance on multiple video question-answering tasks. Table 5 shows the performance of CogVLM2-Video on the MVBench [35], VideoChatGPT-Bench [54] and LVBench [77]. Where MV-\* refers to the MVBench, VCG-\* refers to the VideoChatGPT-Bench. More details on MVBench can be found in Appendix C.

## 6 Conclusion

The CogVLM Family represents a significant advancement in the integration of visual and language modalities, addressing limitations of traditional LLMs that are restricted to text-based inputs. Here we propose and open-source the CogVLM2 family. By introducing models capable of understanding and generating content from both images and videos, the CogVLM series expands the potential applications of LLMs in various domains, including document analysis, GUI comprehension, and temporal video grounding. The architectural innovations, such as the Visual Expert and high-resolution cross-modules, enable a seamless fusion of visual and linguistic features, enhancing the models' performance without compromising their language capabilities. Furthermore, the efficient use of high-resolution inputs and sophisticated data generation techniques ensures that the models are well-equipped to handle complex visual-language tasks. Future research could explore even broader modalities and improved alignment techniques to further enhance the capabilities of VLMs. Overall, the CogVLM Family sets a new benchmark for open-source VLMs, providing powerful tools for both academic research and practical applications.

Table 4: Image understanding performance comparison on popular benchmarks. The best results are bolded, and the second highest results are underlined.

<table><tr><td>Model</td><td>MMBench</td><td>MMStar</td><td>MMVet</td><td>MMMU</td><td>MME</td><td>ChartQA</td><td>AI2D</td><td>TextVQA</td><td>DocVQA</td><td>VCR</td><td>OCRbench</td></tr><tr><td colspan="12">Proprietary models</td></tr><tr><td>Step-1V</td><td>80.7</td><td>50.0</td><td>63.3</td><td>49.9</td><td>-</td><td>57.7</td><td>79.2</td><td>71.6</td><td>-</td><td>-</td><td>625</td></tr><tr><td>Qwen-VL-Max[6]</td><td>77.6</td><td>49.5</td><td>61.8</td><td>52.0</td><td>2281</td><td>79.8</td><td>75.7</td><td>79.5</td><td>93.1</td><td>76.8</td><td>684</td></tr><tr><td>Claude3.5-Sonnet</td><td>79.7</td><td>62.2</td><td>66</td><td>65.9</td><td>1920</td><td>-</td><td>80.2</td><td>-</td><td>-</td><td>63.9</td><td>788</td></tr><tr><td>Gemini 1.5 Pro[66]</td><td>73.9</td><td>59.1</td><td>64.0</td><td>60.6</td><td>2110</td><td>81.3</td><td>79.1</td><td>78.7</td><td>86.5</td><td>62.7</td><td>754</td></tr><tr><td>GPT-4v-20231106[2]</td><td>77.0</td><td>49.7</td><td>56.8</td><td>53.8</td><td>1771</td><td>-</td><td>75.9</td><td>-</td><td>-</td><td>52.0</td><td>516</td></tr><tr><td>GPT-4o-20240513</td><td>83.4</td><td>63.9</td><td>69.1</td><td>69.2</td><td>2310</td><td>85.7</td><td>84.6</td><td>-</td><td>92.8</td><td>91.6</td><td>736</td></tr><tr><td colspan="12">Open-source models</td></tr><tr><td>CogVLM1.1[78]</td><td>65.8</td><td>39.9</td><td>52.0</td><td>37.3</td><td>1737</td><td>68.3</td><td>63.3</td><td>69.7</td><td>-</td><td>-</td><td>590</td></tr><tr><td>Cambrian-34B[76]</td><td>80.4</td><td>54.2</td><td>53.2</td><td>50.4</td><td>2050</td><td>73.7</td><td>79.5</td><td>72.1</td><td>75.5</td><td>79.7</td><td>591</td></tr><tr><td>LLaVA-V1.5-13B[41]</td><td>69.2</td><td>34.3</td><td>36.3</td><td>37.0</td><td>1781</td><td>18.2</td><td>61.1</td><td>48.9</td><td>-</td><td>-</td><td>337</td></tr><tr><td>Mini-Gemini[38]</td><td>80.6</td><td>-</td><td>59.3</td><td>48.0</td><td>-</td><td>-</td><td>-</td><td>74.1</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MiniCPM-Llama3-V2.5[83]</td><td>77.6</td><td>51.8</td><td>52.8</td><td>45.8</td><td>2025</td><td>-</td><td>78.4</td><td>76.6</td><td>84.8</td><td>31.8</td><td>725</td></tr><tr><td>InternVL2-26B[14]</td><td>83.4</td><td>61.0</td><td>60.0</td><td>50.7</td><td>2259</td><td>84.9</td><td>84.5</td><td>82.5</td><td>92.9</td><td>74.5</td><td>825</td></tr><tr><td>LLaVA-Next-Yi-34B[42]</td><td>81.1</td><td>51.6</td><td>50.7</td><td>48.8</td><td>2006</td><td>67.6</td><td>78.9</td><td>69.3</td><td>-</td><td>-</td><td>574</td></tr><tr><td colspan="12">Ours</td></tr><tr><td>CogVLM2-LLaMA3</td><td>80.5</td><td>50.5</td><td>60.4</td><td>44.3</td><td>1870</td><td>81.0</td><td>73.4</td><td>84.2</td><td>92.3</td><td>83.3</td><td>756</td></tr><tr><td>GLM-4V-9B</td><td>81.1</td><td>58.7</td><td>58.0</td><td>47.2</td><td>2164</td><td>71.1</td><td>81.1</td><td>83.0</td><td>81.0</td><td>43.7</td><td>786</td></tr><tr><td>GLM-4V-Plus</td><td>84.6</td><td>62.9</td><td>71.1</td><td>53.0</td><td>2275</td><td>83.1</td><td>83.9</td><td>86.6</td><td>92.3</td><td>-</td><td>833</td></tr></table>

Table 5: Video understanding performance comparison on MVBench [35], VideoChatGPT-Bench [54] and LVBench [77]. The best results are bolded, and the second highest results are underlined.

<table><tr><td>Model</td><td>MV-AVG</td><td>MV-Action</td><td>MV-Object</td><td>MV-Cognition</td><td>VCG-AVG</td><td>VCG-CI</td><td>VCG-DO</td><td>VCG-CU</td><td>VCG-TU</td><td>VCG-CO</td><td>LVBench</td></tr><tr><td>IG-VLM GPT4V [29]</td><td>43.7</td><td>62.2</td><td>35.7</td><td>33.7</td><td>3.17</td><td>3.40</td><td>2.80</td><td>3.61</td><td>2.89</td><td>3.13</td><td>-</td></tr><tr><td>ST-LLM [44]</td><td>54.9</td><td>61.2</td><td>64.2</td><td>44.8</td><td>3.15</td><td>3.23</td><td>3.05</td><td>3.74</td><td>2.93</td><td>2.81</td><td>-</td></tr><tr><td>ShareGPT4Video [12]</td><td>51.2</td><td>52.6</td><td>56.5</td><td>39.7</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>VideoGPT+ [52]</td><td>58.7</td><td>65.4</td><td>65.7</td><td>44.5</td><td>3.28</td><td>3.27</td><td>3.18</td><td>3.74</td><td>2.83</td><td>3.39</td><td>-</td></tr><tr><td>VideoChat2_HD_mistral [35]</td><td>62.3</td><td>63.4</td><td>53.5</td><td>51.0</td><td>3.10</td><td>3.40</td><td>2.91</td><td>3.72</td><td>2.65</td><td>2.84</td><td>-</td></tr><tr><td>PLLaVA-34B [81]</td><td>58.1</td><td>65.7</td><td>57.5</td><td>54.0</td><td>3.32</td><td>3.60</td><td>3.20</td><td>3.90</td><td>2.67</td><td>3.25</td><td>26.1</td></tr><tr><td>GPT-4o-2024-05-13 [65]</td><td>47.8</td><td>56.7</td><td>50.5</td><td>43.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>34.7</td></tr><tr><td>Gemini 1.5 Pro [66]</td><td>52.6</td><td>58.5</td><td>57.0</td><td>45.8</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>33.1</td></tr><tr><td>CogVLM2-Video (ours)</td><td>62.3</td><td>70.6</td><td>68.3</td><td>49.3</td><td>3.41</td><td>3.49</td><td>3.46</td><td>3.87</td><td>2.98</td><td>3.23</td><td>28.1</td></tr><tr><td>GLM-4V-Plus (ours)</td><td>71.2</td><td>72.0</td><td>71.0</td><td>57.3</td><td>3.51</td><td>3.57</td><td>3.55</td><td>3.95</td><td>2.92</td><td>3.55</td><td>38.3</td></tr></table>

## References

[1] M. Acharya, K. Kafle, and C. Kanan. Tallyqa: Answering complex counting questions. In Proc. of Association for the Advancement of Artificial Intelligence, 2019.

[2] J. Achiam, S. Adler, S. Agarwal, L. Ahmad, I. Akkaya, F. L. Aleman, D. Almeida, J. Altenschmidt, S. Altman, S. Anadkat, et al. Gpt-4 technical report. arXiv preprint arXiv:2303.08774, 2023.

[3] D. Alexey. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv: 2010.11929, 2020.

[4] S. Antol, A. Agrawal, J. Lu, M. Mitchell, D. Batra, C. L. Zitnick, and D. Parikh. Vqa: Visual question answering. In Proc. of International Conference on Computer Vision, pages 2425–2433, 2015.

[5] J. Bai, S. Bai, S. Yang, S. Wang, S. Tan, P. Wang, J. Lin, C. Zhou, and J. Zhou. Qwen-vl: A frontier large vision-language model with versatile abilities. arXiv preprint arXiv:2308.12966, 2023.

[6] J. Bai, S. Bai, S. Yang, S. Wang, S. Tan, P. Wang, J. Lin, C. Zhou, and J. Zhou. Qwen-vl: A versatile vision-language model for understanding, localization, text reading, and beyond. arXiv preprint arXiv:2308.12966, 2023.

[7] A. F. Biten, R. Tito, A. Mafla, L. Gomez, M. Rusiñol, C. Jawahar, E. Valveny, and D. Karatzas. Scene text visual question answering. In Proc. of International Conference on Computer Vision, pages 4290–4300, 2019.

[8] L. Blecher, G. Cucurull, T. Scialom, and R. Stojnic. Nougat: Neural optical understanding for academic documents. arXiv preprint arXiv:2308.13418, 2023.

[9] M. Byeon, B. Park, H. Kim, S. Lee, W. Baek, and S. Kim. Coyo-700m: Image-text pair dataset. https://github.com/kakaobrain/coyo-dataset, 2022.

[10] J. Chen, J. Tang, J. Qin, X. Liang, L. Liu, E. P. Xing, and L. Lin. Geoqa: A geometric question answering benchmark towards multimodal numerical reasoning, 2022.

[11] L. Chen, J. Li, X. Dong, P. Zhang, Y. Zang, Z. Chen, H. Duan, J. Wang, Y. Qiao, D. Lin, et al. Are we on the right way for evaluating large vision-language models? arXiv preprint arXiv:2403.20330, 2024.

[12] L. Chen, X. Wei, J. Li, X. Dong, P. Zhang, Y. Zang, Z. Chen, H. Duan, B. Lin, Z. Tang, L. Yuan, Y. Qiao, D. Lin, F. Zhao, and J. Wang. Sharegpt4video: Improving video understanding and generation with better captions. arXiv preprint arXiv:2406.04325, 2024.

[13] X. Chen, X. Wang, S. Changpinyo, A. Piergiovanni, P. Padlewski, D. Salz, S. Goodman, A. Grycner, B. Mustafa, L. Beyer, et al. Pali: A jointly-scaled multilingual language-image model. arXiv preprint arXiv:2209.06794, 2022.

[14] Z. Chen, J. Wu, W. Wang, W. Su, G. Chen, S. Xing, M. Zhong, Q. Zhang, X. Zhu, L. Lu, B. Li, P. Luo, T. Lu, Y. Qiao, and J. Dai. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. arXiv preprint arXiv:2312.14238, 2023.

[15] S. Y. Gadre, G. Ilharco, A. Fang, J. Hayase, G. Smyrnis, T. Nguyen, R. Marten, M. Wortsman, D. Ghosh, J. Zhang, et al. Datacomp: In search of the next generation of multimodal datasets. Advances in Neural Information Processing Systems, 36, 2024.

[16] J. Gao, R. Pi, J. Zhang, J. Ye, W. Zhong, Y. Wang, L. Hong, J. Han, H. Xu, Z. Li, et al. G-llava: Solving geometric problem with multi-modal large language model. arXiv preprint arXiv:2312.11370, 2023.

[17] T. GLM, A. Zeng, B. Xu, B. Wang, C. Zhang, D. Yin, D. Rojas, G. Feng, H. Zhao, H. Lai, et al. Chatglm: A family of large language models from glm-130b to glm-4 all tools. arXiv preprint arXiv:2406.12793, 2024.

[18] R. Goyal, S. E. Kahou, V. Michalski, J. Materzynska, S. Westphal, H. Kim, V. Haenel, I. Fründ, P. Yianilos, M. Mueller-Freitag, F. Hoppe, C. Thurau, I. Bax, and R. Memisevic. The “something something” video database for learning and evaluating visual common sense. In Proc. of International Conference on Computer Vision, 2017.

[19] K. Grauman, A. Westbury, E. Byrne, Z. Chavis, A. Furnari, R. Girdhar, J. Hamburger, H. Jiang, M. Liu, X. Liu, M. Martin, T. Nagarajan, I. Radosavovic, S. K. Ramakrishnan, F. Ryan, J. Sharma, M. Wray, M. Xu, E. Z. Xu, C. Zhao, S. Bansal, D. Batra, V. Cartillier, S. Crane, T. Do, M. Doulaty, A. Erapalli, C. Feichtenhofer, A. Fragomeni, Q. Fu, C. Fuegen, A. Gebreselasie, C. González, J. M. Hillis, X. Huang, Y. Huang, W. Jia, W. Khoo, J. Kolár, S. Kottur, A. Kumar, F. Landini, C. Li, Y. Li, Z. Li, K. Mangalam, R. Modhugu, J. Munro, T. Murrell, T. Nishiyasu, W. Price, P. R. Puentes, M. Ramazanova, L. Sari, K. K. Somasundaram, A. Southerland, Y. Sugano, R. Tao, M. Vo, Y. Wang, X. Wu, T. Yagi, Y. Zhu, P. Arbeláez, D. J. Crandall, D. Damen, G. M. Farinella, B. Ghanem, V. K. Ithapu, C. V. Jawahar, H. Joo, K. Kitani, H. Li, R. A. Newcombe, A. Oliva, H. S. Park, J. M. Rehg, Y. Sato, J. Shi, M. Z. Shou, A. Torralba, L. Torresani, M. Yan, and J. Malik. Ego4d: Around the world in 3,000 hours of egocentric video. In Proc. of Computer Vision and Pattern Recognition, 2022.

[20] W. Hong, W. Wang, Q. Lv, J. Xu, W. Yu, J. Ji, Y. Wang, Z. Wang, Y. Dong, M. Ding, et al. Cogagent: A visual language model for gui agents. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14281–14290, 2024.

[21] Y. Jang, Y. Song, Y. Yu, Y. Kim, and G. Kim. Tgif-qa: Toward spatio-temporal reasoning in visual question answering. In Proc. of Computer Vision and Pattern Recognition, 2017.

[22] K. Kafle, S. Cohen, B. Price, and C. Kanan. Dvqa: Understanding data visualizations via question answering. In Proc. of Computer Vision and Pattern Recognition, 2018.

[23] K. Kafle and C. Kanan. An analysis of visual question answering algorithms. In Proceedings of the IEEE international conference on computer vision, pages 1965–1973, 2017.

[24] S. E. Kahou, V. Michalski, A. Atkinson, A. Kadar, A. Trischler, and Y. Bengio. Figureqa: An annotated figure dataset for visual reasoning, 2018.

[25] M. Kazemi, H. Alvari, A. Anand, J. Wu, X. Chen, and R. Soricut. Geomverse: A systematic evaluation of large models for geometric reasoning. arXiv preprint arXiv:2312.12241, 2023.

[26] A. Kembhavi, M. Salvato, E. Kolve, M. Seo, H. Hajishirzi, and A. Farhadi. A diagram is worth a dozen images, 2016.

[27] A. Kembhavi, M. Salvato, E. Kolve, M. Seo, H. Hajishirzi, and A. Farhadi. A diagram is worth a dozen images. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11–14, 2016, Proceedings, Part IV 14, pages 235–251. Springer, 2016.

[28] A. Kembhavi, M. Seo, D. Schwenk, J. Choi, A. Farhadi, and H. Hajishirzi. Are you smarter than a sixth grader? textbook question answering for multimodal machine comprehension. In Proc. of Computer Vision and Pattern Recognition, pages 5376–5384, 2017.

[29] W. Kim, C. Choi, W. Lee, and W. Rhee. An image grid can be worth a video: Zero-shot video question answering using a vlm, 2024.

[30] R. Krishna, Y. Zhu, O. Groth, J. Johnson, K. Hata, J. Kravitz, S. Chen, Y. Kalantidis, L.-J. Li, D. A. Shamma, et al. Visual genome: Connecting language and vision using crowdsourced dense image annotations. International journal of computer vision, 123:32–73, 2017.

[31] J. J. Lau, S. Gayen, A. Ben Abacha, and D. Demner-Fushman. A dataset of clinically generated visual questions and answers about radiology images. Scientific data, 5(1):1–10, 2018.

[32] C. Li, W. Liu, R. Guo, X. Yin, K. Jiang, Y. Du, Y. Du, L. Zhu, B. Lai, X. Hu, et al. Ppocrv3: More attempts for the improvement of ultra lightweight ocr system. arXiv preprint arXiv:2206.03001, 2022.

[33] J. Li, D. Li, S. Savarese, and S. Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In International conference on machine learning, pages 19730–19742. PMLR, 2023.

[34] K. Li, Y. He, Y. Wang, Y. Li, W. Wang, P. Luo, Y. Wang, L. Wang, and Y. Qiao. Videochat: Chat-centric video understanding. ArXiv, abs/2305.06355, 2023.

[35] K. Li, Y. Wang, Y. He, Y. Li, Y. Wang, Y. Liu, Z. Wang, J. Xu, G. Chen, P. Luo, L. Wang, and Y. Qiao. MVBench: A comprehensive multi-modal video understanding benchmark, 2023.

[36] K. Li, Y. Wang, Y. He, Y. Li, Y. Wang, L. Wang, and Y. Qiao. Uniformerv2: Spatiotemporal learning by arming image vits with video uniformer. ArXiv, abs/2211.09552, 2022.

[37] L. Li, Y. Wang, R. Xu, P. Wang, X. Feng, L. Kong, and Q. Liu. Multimodal arxiv: A dataset for improving scientific comprehension of large vision-language models, 2024.

[38] Y. Li, Y. Zhang, C. Wang, Z. Zhong, Y. Chen, R. Chu, S. Liu, and J. Jia. Mini-gemini: Mining the potential of multi-modality vision language models. arXiv preprint arXiv:2403.18814, 2024.

[39] K. Q. Lin, P. Zhang, J. Chen, S. Pramanick, D. Gao, A. J. Wang, R. Yan, and M. Z. Shou. Univtg: Towards unified video-language temporal grounding. In Proc. of International Conference on Computer Vision, 2023.

[40] F. Liu, G. Emerson, and N. Collier. Visual spatial reasoning. Proc. of IEEE International Conference on Automatic Face and Gesture Recognition, 11, 2023.

[41] H. Liu, C. Li, Y. Li, and Y. J. Lee. Improved baselines with visual instruction tuning, 2024.

[42] H. Liu, C. Li, Y. Li, B. Li, Y. Zhang, S. Shen, and Y. J. Lee. Llava-next: Improved reasoning, ocr, and world knowledge, January 2024.

[43] H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. Proc. of Neural Information Processing Systems, 36, 2024.

[44] R. Liu, C. Li, H. Tang, Y. Ge, Y. Shan, and G. Li. St-llm: Large language models are effective temporal learners. https://arxiv.org/abs/2404.00308, 2023.

[45] Y. Liu, H. Duan, Y. Zhang, B. Li, S. Zhang, W. Zhao, Y. Yuan, J. Wang, C. He, Z. Liu, K. Chen, and D. Lin. Mmbench: Is your multi-modal model an all-around player? arXiv:2307.06281, 2023.

[46] Y. Liu, Z. Li, B. Yang, C. Li, X. Yin, C. lin Liu, L. Jin, and X. Bai. On the hidden mystery of ocr in large multimodal models, 2024.

[47] P. Lu, R. Gong, S. Jiang, L. Qiu, S. Huang, X. Liang, and S.-C. Zhu. Inter-gps: Interpretable geometry problem solving with formal language and symbolic reasoning. In The Joint Conference of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (ACL-IJCNLP 2021), 2021.

[48] P. Lu, S. Mishra, T. Xia, L. Qiu, K.-W. Chang, S.-C. Zhu, O. Tafjord, P. Clark, and A. Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. Proc. of Neural Information Processing Systems, 35:2507–2521, 2022.

[49] P. Lu, L. Qiu, K.-W. Chang, Y. N. Wu, S.-C. Zhu, T. Rajpurohit, P. Clark, and A. Kalyan. Dynamic prompt learning via policy gradient for semi-structured mathematical reasoning. In Proc. of International Conference on Learning Representations, 2023.

[50] P. Lu, L. Qiu, J. Chen, T. Xia, Y. Zhao, W. Zhang, Z. Yu, X. Liang, and S.-C. Zhu. Iconqa: A new benchmark for abstract diagram understanding and visual language reasoning. In The 35th Conference on Neural Information Processing Systems (NeurIPS) Track on Datasets and Benchmarks, 2021.

[51] D. Luo, J. Huang, S. Gong, H. Jin, and Y. Liu. Towards generalisable video moment retrieval: Visual-dynamic injection to image-text pre-training. In Proc. of Computer Vision and Pattern Recognition, 2023.

[52] M. Maaz, H. Rasheed, S. Khan, and F. Khan. Videogpt+: Integrating image and video encoders for enhanced video understanding, 2024.

[53] M. Maaz, H. Rasheed, S. Khan, and F. S. Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In Proc. of IEEE International Conference on Automatic Face and Gesture Recognition, 2024.

[54] M. Maaz, H. Rasheed, S. Khan, and F. S. Khan. Video-chatgpt: Towards detailed video understanding via large vision and language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (ACL 2024), 2024.

[55] K. Marino, M. Rastegari, A. Farhadi, and R. Mottaghi. Ok-vqa: A visual question answering benchmark requiring external knowledge. In Proc. of Computer Vision and Pattern Recognition, pages 3195–3204, 2019.

[56] U.-V. Marti and H. Bunke. The iam-database: An english sentence database for offline handwriting recognition. International Journal on Document Analysis and Recognition, 5:39–46, 112002.

[57] A. Masry, D. Long, J. Q. Tan, S. Joty, and E. Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In Proc. of IEEE International Conference on Automatic Face and Gesture Recognition, pages 2263–2279, Dublin, Ireland, May 2022. Association for Computational Linguistics.

[58] A. Masry, D. X. Long, J. Q. Tan, S. Joty, and E. Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. arXiv preprint arXiv:2203.10244, 2022.

[59] A. Masry, D. X. Long, J. Q. Tan, S. Joty, and E. Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning, 2022.

[60] M. Mathew, V. Bagal, R. Tito, D. Karatzas, E. Valveny, and C. V. Jawahar. Infographicvqa. In Proc. of IEEE Winter Conference on Applications of Computer Vision, pages 2582–2591, 2022.

[61] M. Mathew, D. Karatzas, and C. Jawahar. Docvqa: A dataset for vqa on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2200–2209, 2021.

[62] M. Mathew, D. Karatzas, and C. V. Jawahar. Docvqa: A dataset for vqa on document images. In Proc. of IEEE Winter Conference on Applications of Computer Vision, pages 2199–2208, 2021.

[63] M. Mathew, D. Karatzas, and C. V. Jawahar. Docvqa: A dataset for vqa on document images, 2021.

[64] A. Mishra, S. Shekhar, A. K. Singh, and A. Chakraborty. Ocr-vqa: Visual question answering by reading text in images. In 2019 international conference on document analysis and recognition (ICDAR), pages 947–952. IEEE, 2019.

[65] OpenAI. Gpt-4o. 2024.

[66] M. Reid, N. Savinov, D. Teplyashin, D. Lepikhin, T. Lillicrap, J.-b. Alayrac, R. Soricut, A. Lazaridou, O. Firat, J. Schrittwieser, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. arXiv preprint arXiv:2403.05530, 2024.

[67] S. Ren, L. Yao, S. Li, X. Sun, and L. Hou. Timechat: A time-sensitive multimodal large language model for long video understanding. arXiv preprint arXiv:2312.02051, 2023.

[68] C. Schuhmann, R. Beaumont, R. Vencu, C. Gordon, R. Wightman, M. Cherti, T. Coombes, A. Katta, C. Mullis, M. Wortsman, et al. Laion-5b: An open large-scale dataset for training next generation image-text models. Advances in Neural Information Processing Systems, 35:25278–25294, 2022.

[69] C. Schuhmann, R. Vencu, R. Beaumont, R. Kaczmarczyk, C. Mullis, A. Katta, T. Coombes, J. Jitsev, and A. Komatsuzaki. Laion-400m: Open dataset of clip-filtered 400 million image-text pairs. arXiv preprint arXiv:2111.02114, 2021.

[70] D. Schwenk, A. Khandelwal, C. Clark, K. Marino, and R. Mottaghi. A-okvqa: A benchmark for visual question answering using world knowledge. In Proc. of European Conference on Computer Vision, page 146–162, 2022.

[71] N. Shazeer. Glu variants improve transformer, 2020.

[72] A. Singh, V. Natarajan, M. Shah, Y. Jiang, X. Chen, D. Batra, D. Parikh, and M. Rohrbach. Towards vqa models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 8317–8326, 2019.

[73] A. Singh, V. Natarajan, M. Shah, Y. Jiang, X. Chen, D. Batra, D. Parikh, and M. Rohrbach. Towards vqa models that can read. In Proc. of Computer Vision and Pattern Recognition, pages 8317–8326, 2019.

[74] Q. Sun, Y. Fang, L. Wu, X. Wang, and Y. Cao. Eva-clip: Improved training techniques for clip at scale. arXiv preprint arXiv:2303.15389, 2023.

[75] B. J. Tang, A. Boggust, and A. Satyanarayan. VisText: A Benchmark for Semantically Rich Chart Captioning. In Proc. of IEEE International Conference on Automatic Face and Gesture Recognition, 2023.

[76] S. Tong, E. Brown, P. Wu, S. Woo, M. Middepogu, S. C. Akula, J. Yang, S. Yang, A. Iyer, X. Pan, A. Wang, R. Fergus, Y. LeCun, and S. Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal llms, 2024.

[77] W. Wang, Z. He, W. Hong, Y. Cheng, X. Zhang, J. Qi, S. Huang, B. Xu, Y. Dong, M. Ding, et al. Lvbench: An extreme long video understanding benchmark. arXiv preprint arXiv:2406.08035, 2024.

[78] W. Wang, Q. Lv, W. Yu, W. Hong, J. Qi, Y. Wang, J. Ji, Z. Yang, L. Zhao, X. Song, et al. Cogvlm: Visual expert for pretrained language models. arXiv preprint arXiv:2311.03079, 2023.

[79] Z. Wang, L. Wang, T. Wu, T. Li, and G. Wu. Negative sample matters: A renaissance of metric learning for temporal grounding. In Proc. of Association for the Advancement of Artificial Intelligence, 2022.

[80] J. Xiao, X. Shang, A. Yao, and T. seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proc. of Computer Vision and Pattern Recognition, 2021.

[81] L. Xu, Y. Zhao, D. Zhou, Z. Lin, S. K. Ng, and J. Feng. PLLaVA: Parameter-free LLaVA extension from images to videos for video dense captioning, 2024.

[82] A. Yang, A. Miech, J. Sivic, I. Laptev, and C. Schmid. Just ask: Learning to answer questions from millions of narrated videos. In Proc. of International Conference on Computer Vision, 2021.

[83] Y. Yao, T. Yu, A. Zhang, C. Wang, J. Cui, H. Zhu, T. Cai, H. Li, W. Zhao, Z. He, et al. Minicpm-v: A gpt-4v level mllm on your phone. arXiv preprint arXiv:2408.01800, 2024.

[84] K. Yi, C. Gan, Y. Li, P. Kohli, J. Wu, A. Torralba, and J. B. Tenenbaum. Clevrer: Collision events for video representation and reasoning. In Proc. of International Conference on Learning Representations, 2020.

[85] S. Yin, C. Fu, S. Zhao, K. Li, X. Sun, T. Xu, and E. Chen. A survey on multimodal large language models. arXiv preprint arXiv:2306.13549, 2023.

[86] W. Yu, Z. Yang, L. Li, J. Wang, K. Lin, Z. Liu, X. Wang, and L. Wang. Mm-vet: Evaluating large multimodal models for integrated capabilities. arXiv preprint arXiv:2308.02490, 2023.

[87] W. Yu, Z. Yang, L. Li, J. Wang, K. Lin, Z. Liu, X. Wang, and L. Wang. Mm-vet: Evaluating large multimodal models for integrated capabilities. In Proc. of International Conference on Machine Learning, 2024.

[88] X. Yue, Y. Ni, K. Zhang, T. Zheng, R. Liu, G. Zhang, S. Stevens, D. Jiang, W. Ren, Y. Sun, C. Wei, B. Yu, R. Yuan, R. Sun, M. Yin, B. Zheng, Z. Yang, Y. Liu, W. Huang, H. Sun, Y. Su, and W. Chen. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In Proc. of Computer Vision and Pattern Recognition, 2024.

[89] C. Zhang, F. Gao, B. Jia, Y. Zhu, and S.-C. Zhu. Raven: A dataset for relational and analogical visual reasoning. In Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

[90] H. Zhang, X. Li, and L. Bing. Video-llama: An instruction-tuned audio-visual language model for video understanding. arXiv preprint arXiv:2306.02858, 2023.

[91] H. Zhang, P. Zhang, X. Hu, Y.-C. Chen, L. Li, X. Dai, L. Wang, L. Yuan, J.-N. Hwang, and J. Gao. Glipv2: Unifying localization and vision-language understanding. Proc. of Neural Information Processing Systems, 35:36067–36080, 2022.

[92] T. Zhang, S. Wang, L. Li, G. Zhang, P. Taslakian, S. Rajeswar, J. Fu, B. Liu, and Y. Bengio. Vcr: Visual caption restoration. arXiv preprint arXiv:2406.06462, 2024.

## A Details for Generating TQA Dataset

In the generation pipeline, we first extract frames from the video and then use CogVLM2 for image captioning. The prompt for the image caption is shown below:

## Prompt for Image Caption

Give out the detailed description of this image.

Next, we use GPT-4o to evaluate the series of image captions for each video, identifying videos with significant scene content changes and filtering out those with minor scene content changes. The prompt for the scene filter is shown below:

## Prompt for Scene Filter

We extracted several frames from this video and described each frame using an image caption model, stored in the dictionary variable 'image\_captions: Dict[str:str]'. In 'image\_captions', the key is the second at which the image appears in the video, and the value is a detailed description of the image at that moment. Our image captions may contain hallucinations and errors. If you find any information that seems incorrect, please ignore the erroneous information.
image\_captions={images\_caption}

Please determine whether there are significant scene changes in each second of the video based on the frame descriptions. If there are significant changes, output \"Yes\"; otherwise, output \"No\". For example, if the description continuously mentions a pool scene or a kitchen scene, then return \"No\". If the description first mentions an indoor scene and then a beach scene, then return \"Yes\". Output your final answers directly. Do not give out your reason.

Finally, using a few-shot approach, GPT-4o generates time-related question-answer pairs based on the image captions. The prompt for question-answer generation is shown below:

## Prompt for Question-Answer Generation

We extracted several frames from this video and described each frame using an image caption model, stored in the dictionary variable 'image\_captions: Dict[str:str]'. In 'image\_captions', the key is the second at which the image appears in the video, and the value is a detailed description of the image at that moment. You will play two roles: a human asking a question related to the biggest change in the video and an intelligent chatbot designed for video understanding.Your question and answer should be based on the information provided by 'image\_captions'.\n" "image\_captions={images\_caption}\nPlease generate the response in the form of a Python dictionary string with keys \"Human\" for question and \"Bot\" for answer. Each corresponding value should be the question and answer text respectively. For example, your response should look like this: {\"Human\": \"Your question here...\", \"Bot\": \"Your answer here...\"}. Do not mention variables like 'image\_captions' in your response. Always generate the question and the answer as if you are directly looking at the video.The questions you generate should focus on the biggest scene change. Do not generate questions that can be easily answered from a single image. Here are some examples of what we expect:\nExample 1: {\"Human\": \"At what second does the girl appear?\", \"Bot\": \"The girl appears at the 3rd second in the video.\\"}\nExample 2: {\"Human\": \"When does the video switch

\- 厨房：位于右侧，面积为7.6平方米。

```txt
from the swimming pool to the grass?", "Bot": "At the 3rd second."}\nExample 3: {\"Human\": \"When does a significant scene change occur in the video? ", "Bot\": \"At the 10th second, the scene changes from the playground to the classroom."\nIf you think it is not possible to generate such questions and answers from the given image captions, output \"None\" directly. Keep your answers concise and accurate and generate only one question and answer pair.
```

## B Qualitative Examples

This section will demonstrate the capabilities of CogVLM2 in various scenarios. Figures 5, 6, 7, 8,9 Show the perception and understanding ability of CogVLM2, while Figures 10, 11, 12, 12,13 exhibit Reasoning and Analysis.

### B.1 Perception and Understanding

![](images/20304a4fad0d016f0286f5349154eb4f2ce2ec3aaac6084faa2b18b862c07ee6.webp)

- 卫生间A：位于客厅旁边，面积为4.5平方米。

- 卧室A：位于左侧，面积为18.0平方米。

- 阳台A：位于右侧，面积为7.0平方米。

![](images/f8116b094e7b0fcc25ce2fcdf46bd40871a689dccb5f655b586bb0c06354df26.webp)

## CogVLM2:

这是一幅展示了十二生肖的图片。图片上方有“十二生肖”四个大字，下方则是具体的十二生肖图案，每个生肖都由一个独特的图形表示。这些图形与常见的生肖符号相似，但又有所不同，可能是对传统生肖的现代艺术诠释。从左到右、从上到下，十二生肖依次为：鼠、牛、虎、兔、龙、蛇、马、羊、猴、鸡、狗、猪。

Prompt:

Describe the image

![](images/a8cd8c7187aabb5b1c7465b38549175c4d812572fc4a4c7f9c98ed98fcf2761c.webp)  
Figure 7: Image Case 3

## CogVLM2:

The image displays three distinct logos arranged in a row. From left to right, the logos are:

1. The first logo is for BMW. It features a blue and white circular design with a black border. The blue and white colors are arranged in a quadrant pattern, with the blue sections forming a cross in the center. The BMW logo is a recognizable symbol for the German automobile manufacturer.

2. The second logo is for Infiniti, a luxury vehicle division of Nissan. It consists of a stylized letter "Q" enclosed within a circular shape. The letter is split into two parts, with the top half pointing upwards and the bottom half pointing downwards, creating a unique and modern design.

3. The third logo is for Maserati, an Italian luxury car manufacturer. It depicts a trident, which is a symbol of the Roman god Neptune, with the trident's prongs pointing upwards. The trident is set against a black background, and the overall design is sleek and elegant, embodying the luxury and heritage of the Maserati brand.

## Information Extraction

## Prompt:

Please read the text in this image and return the information in the following JSON format (note xxx is placeholder, if the information is not available in the image, put "N/A" instead). {"Surname": xxx, "Given Name": xxx, "USCIS #": xxx, "Category": xxx, "Country of Birth": xxx, "Date of Birth": xxx, "SEX": xxx, "Card Expires": xxx, "Resident Since": xxx}

![](images/2a4791964bc9c35c8a908fb8f46d25f6280d844d44426002db7f86f532bbc3e5.webp)  
Figure 8: Image Case 4  
CogVLM2:  
{"Surname": "STEVENS", "Given Name": "ICHIKA", "USCIS #": "000-000-000", "Cate-

gory": "IR1", "Country of Birth": "Japan", "Date of Birth": "18 AUG 1988", "SEX": "F", "Card Expires": "07/04/2027", "Resident Since": "07/05/2017"}

## Landmark Recognition

Prompt: Describe the landmark in the image.

![](images/06f669280a2036ba5cb3b2d262aa6936432b9b2859eec9cd2d8ddb6b5cb95ae5.webp)  
Figure 9: Image Case 5

CogVLM2:

This image shows the Kinkaku-ji Temple, also known as the Golden Pavilion, located in Kyoto, Japan. The temple is a three-story Buddhist temple that is covered in gold leaf and sits on a pond, creating a stunning reflection on the water. The surrounding landscape is filled with trees and rocks, creating a peaceful and serene atmosphere. It is a popular tourist attraction and a designated National Special Historic Site.

### B.2 Reasoning and Analysis

## Image Analysis

Prompt:

请详细分析这张图片及其含义。

![](images/d660ce9b0e4381e72760e76cabdf7bfc9c562ab990c00261745d39fcce6e3730.webp)  
Figure 10: Image Case 6

## CogVLM2:

这张图片展示了一个关于SOTA模型的投票场景。首先，有人提出“Who wants a SOTA model?”，然后大多数人都举手表示愿意。然而，接下来的问题是“Who wants to spend 80% of their time reviewing/cleaning/filtering their data?”，只有少数人举手。图片的含义在于，虽然大多数人可能渴望使用最新的技术和模型，但他们可能不愿意投入大量的时间和精力来维护和准备数据，这可能是因为数据准备工作的复杂性和耗时性。

<table><tr><td>Image Analysis and World Knowledge</td></tr><tr><td>Prompt:哪个瓜最熟?给出理由</td></tr></table>

![](images/12e43fabf9d218e23cdf698a108d7914ac594f27862bd7c33ab590f8431745aa.webp)  
Figure 11: Image Case 7

## CogVLM2:

根据图片，标号为9的瓜看起来最熟。它的底部有黄色，表皮上有明显的黑色斑点，这通常是成熟的迹象。

## Image Analysis and World Knowledge

Prompt:

Compare the average kinetic energies of the particles in each sample. The diagrams below show two pure samples of gas in identical closed, rigid containers. Each colored ball represents one gas particle. Both samples have the same number of particles. Which sample has the higher temperature? Sample A or sample B?

![](images/0732828c1103f4409b862c05b34e67a7d6678b8bd1a7f29924df947ee6adf2d0.webp)  
Figure 12: Image Case 8

## CogVLM2:

To determine the temperature of a gas sample, we can use the formula for kinetic energy (KE), which is given by $KE = 0.5 \times m \times v^{2}$, where m is the mass of the particle and v is its speed. Since both samples have particles with the same mass, the temperature will be determined by the average speed of the particles. Sample A has an average particle speed of 600 m/s, while Sample B has an average particle speed of 540 m/s. Therefore, Sample A has a higher average particle speed and, consequently, a higher average kinetic energy and temperature.

## Figure Analysis and Table generation

## Prompt:

The data point that stands out is the United States' landfilled plastic waste, which is $73\%$. This is significantly higher than the other countries and regions shown. This implies that the United States is not doing as much to recycle or incinerate its plastic waste as other countries and regions.

Share of plastic waste that is recycled, landfilled, incinerated and mismanaged, 2019

Mismanaged plastic waste includes materials burned in open pits, dumped into seas or open waters, or disposed of in unsanitary landfills and dumpsites.

![](images/3161c3f72be19dcd7db3b45296c3f792f3c1f57d3fa552e94ca1f8551412d3eb.webp)  
United States

![](images/b5a8f1c434ef3b160eb137ac463ff14b996d6b02777b370db351ed6afd016138.webp)

![](images/d99547a1b170131e5ab809d413144d6be4c20dac317fcff514d02d5d76962f4f.webp)  
Asia (excl. China and India)  
Data source: OECD (2023)

![](images/727f29097495123c59c68afbecc7311e2299d3f098fd70d74f9b2d398797d48d.webp)  
OurWorldInData.org/plastic-pollution | CC BY  
Note: Regional aggregates were calculated by Our World in Data and are based on those specified by the OECD $^{1}$.

1. OECD regions: The definitions of regions, as stipulated by the OECD, are: - Other OECD America: Chile, Colombia, Costa Rica, Mexico - OECD EU countries : Austria, Belgium, Czech Republic, Denmark, Estonia, Finland, France, Germany, Greece, Hungary, Ireland, Italy, Latvia, Lithuania, Luxembourg, Netherlands, Poland, Portugal, Slovak Republic, Slovenia, Spain, Sweden - OECD Non-EU countries: Iceland, Israel, Norway, Switzerland, Turkey, United Kingdom - OECD Oceania: Australia, New Zealand - OECD Asia: Japan, Korea - Latin America: Non-OECD Latin American and Caribbean countries - Other EU: Bulgaria, Croatia, Cyprus, Malta, Romania - Other Eurasia: Non-OECD European and Caspian countries, including Russian Federation - Middle East & North Africa: Algeria, Bahrain, Egypt, Iraq, Islamic Rep. of Iran, Kuwait, Lebanon, Libya, Morocco, Oman, Qatar, Saudi Arabia, Tunisia, United Arab Emirates, Syrian Arab Rep., Western Sahara, Yemen - Other Africa: Sub-Saharan Africa - China: People's Republic of China, Hong Kong (China) - Other non-OECD Asia: Other non-OECD Asian and Pacific countries

## Figure 13: Image Case 9

## CogVLM2:

One notable data point is the United States' high percentage of landfilled plastic waste at $73\%$. This stands out as it is significantly higher than other regions, implying that the US has a substantial portion of its plastic waste that is not recycled, incinerated, or managed in other ways. Here's a markdown table for all the data shown:

| Region | Landfilled | Mismanaged | Incinerated | Recycled |

| World | 49% | 22% | 19% | 9% |

| United States | 73% | 4% | 19% | 4% |

| Europe | 44% | 6% | 38% | 12% |

| Asia (excl. China and India) | 39% | 34% | 19% | 8% |

<table><tr><td>Meme Understanding</td></tr><tr><td>Prompt:Can you explain this meme?</td></tr></table>

![](images/f06c9bcda06f793189abd4074f65db4fd6b8993bedc7c2d3e187343267c002f6.webp)  
Figure 14: Image Case 10

## CogVLM2:

Certainly! This meme is a humorous representation of the discrepancy between the ideal gaming experience and the limitations of one's hardware. The top panel shows a character excitedly reaching out to a balloon labeled 'Game at 300 FPS', symbolizing the desire to play a high frame rate game. The balloon is just out of reach, indicating that the character's current monitor, labeled '75 Hz Monitor', can't support such a high frame rate. The bottom panel shows the same character, now with sweat on their face, trying to reach the balloon with the help of another character labeled '75 Hz Monitor'. This character is depicted as being larger and more imposing, suggesting that even with their assistance, the challenge remains too great. The meme humorously highlights the frustration gamers feel when they want to enjoy high frame rate games but are limited by their monitor's refresh rate.

### B.3 Video Understanding

## Video Description

Prompt: Describe this video in detail.

![](images/4b5d70e2848f0ae17cd33649466a1791db4674e55a8fd33f1240d65c31de130a.webp)  
Figure 15: Video Case 1

## CogVLM2-Video:

The video features a large, colorful tiger sculpture made of various materials such as feathers and fabric. The sculpture is seen in different poses on an urban street lined with buildings featuring Asian signage. Throughout the video, people are present, some walking by and other standing near the sculptures or shops. At one point, there's a shower of pink petals that adds to the festive atmosphere. The scene captures a blend of traditional artistry and modern city life, creating a dynamic visual experience.

## Video Temporal Grounding

## Prompt:

What is the highlight of this video? At what second does it happen?

![](images/e145cbad4e1d7d38eff80361b00ef1775b095ca0660a9dac008ebe15b9d07f2e.webp)  
Figure 16: Video Case 2  
CogVLM2-Video:  
The highlight of the video is when the player in the green jersey makes a basket. It happens at the 4th second.

## C MVBench Results

We show the detailed results on MVBench as below:

Table 6: Video understanding performance comparison on MVBench [35]. Best results are bolded.

<table><tr><td>Model</td><td>AVG</td><td>AA</td><td>AC</td><td>AL</td><td>AP</td><td>AS</td><td>CO</td><td>CI</td><td>EN</td><td>ER</td><td>FA</td><td>FP</td><td>MA</td><td>MC</td><td>MD</td><td>OE</td><td>OI</td><td>OS</td><td>ST</td><td>SC</td><td>UA</td></tr><tr><td>IG-VLM GPT4V [29]</td><td>43.7</td><td>72.0</td><td>39.0</td><td>40.5</td><td>63.5</td><td>55.5</td><td>52.0</td><td>11.0</td><td>31.0</td><td>59.0</td><td>46.5</td><td>47.5</td><td>22.5</td><td>12.0</td><td>12.0</td><td>18.5</td><td>59.0</td><td>29.5</td><td>83.5</td><td>45.0</td><td>73.5</td></tr><tr><td>ST-LLM [44]</td><td>54.9</td><td>84.0</td><td>36.5</td><td>31.0</td><td>53.5</td><td>66.0</td><td>46.5</td><td>58.5</td><td>34.5</td><td>41.5</td><td>44.0</td><td>44.5</td><td>78.5</td><td>56.5</td><td>42.5</td><td>80.5</td><td>73.5</td><td>38.5</td><td>86.5</td><td>43.0</td><td>58.5</td></tr><tr><td>ShareGPT4Video [12]</td><td>51.2</td><td>79.5</td><td>35.5</td><td>41.5</td><td>39.5</td><td>49.5</td><td>46.5</td><td>51.5</td><td>28.5</td><td>39.0</td><td>40.0</td><td>25.5</td><td>75.0</td><td>62.5</td><td>50.5</td><td>82.5</td><td>54.5</td><td>32.5</td><td>84.5</td><td>51.0</td><td>54.5</td></tr><tr><td>VideoGPT+ [52]</td><td>58.7</td><td>83.0</td><td>39.5</td><td>34.0</td><td>60.0</td><td>69.0</td><td>50.0</td><td>60.0</td><td>29.5</td><td>44.0</td><td>48.5</td><td>53.0</td><td>90.5</td><td>71.0</td><td>44.0</td><td>85.5</td><td>75.5</td><td>36.0</td><td>89.5</td><td>45.0</td><td>66.5</td></tr><tr><td>VideoChat2_HD_mistral [35]</td><td>62.3</td><td>79.5</td><td>60.0</td><td>87.5</td><td>50.0</td><td>68.5</td><td>93.5</td><td>71.5</td><td>36.5</td><td>45.0</td><td>49.5</td><td>87.0</td><td>40.0</td><td>76.0</td><td>92.0</td><td>53.0</td><td>62.0</td><td>45.5</td><td>36.0</td><td>44.0</td><td>69.5</td></tr><tr><td>PLLaVA-34B [81]</td><td>58.1</td><td>82.0</td><td>40.5</td><td>49.5</td><td>53.0</td><td>67.5</td><td>66.5</td><td>59.0</td><td>39.5</td><td>63.5</td><td>47.0</td><td>50.0</td><td>70.0</td><td>43.0</td><td>37.5</td><td>68.5</td><td>67.5</td><td>36.5</td><td>91.0</td><td>51.5</td><td>79.0</td></tr><tr><td>GPT-4o-2024-05-13 [65]</td><td>47.8</td><td>71.5</td><td>35.0</td><td>38.5</td><td>42.5</td><td>51.5</td><td>46.0</td><td>36.5</td><td>32.0</td><td>60.5</td><td>47.0</td><td>51.0</td><td>42.0</td><td>30.5</td><td>17.0</td><td>54.5</td><td>60.0</td><td>37.0</td><td>85.0</td><td>47.5</td><td>71.0</td></tr><tr><td>Gemini 1.5 Pro [66]</td><td>52.6</td><td>55.0</td><td>32.0</td><td>50.0</td><td>56.0</td><td>66.0</td><td>51.0</td><td>46.5</td><td>29.0</td><td>62.0</td><td>41.5</td><td>59.0</td><td>56.5</td><td>41.5</td><td>34.5</td><td>57.0</td><td>73.0</td><td>41.0</td><td>84.0</td><td>44.0</td><td>74.0</td></tr><tr><td>CogVLM2-Video (ours)</td><td>62.3</td><td>85.5</td><td>41.5</td><td>31.5</td><td>65.5</td><td>79.5</td><td>58.5</td><td>77.0</td><td>28.5</td><td>42.5</td><td>54.0</td><td>57.0</td><td>91.5</td><td>73.0</td><td>48.0</td><td>91.0</td><td>78.0</td><td>36.0</td><td>91.5</td><td>47.0</td><td>68.5</td></tr><tr><td>GLM-4V-Plus (ours)</td><td>71.2</td><td>94.0</td><td>71.0</td><td>70.0</td><td>66.0</td><td>79.5</td><td>76.5</td><td>82.0</td><td>36.0</td><td>54.0</td><td>48.5</td><td>53.5</td><td>97.5</td><td>86.5</td><td>55.5</td><td>95.5</td><td>80.0</td><td>37.5</td><td>91.0</td><td>77.5</td><td>72.0</td></tr></table>
