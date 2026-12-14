---
id: deepseek:deepseek-vl-towards-real-world-vision-language-understanding
title: DeepSeek-VL: Towards Real-World Vision-Language Understanding
source_url: https://arxiv.org/abs/2403.05525v2
source_sha256: 09e6a250407a046b156a0f97c81ac681b57983d89c8287ccdc77d51e379692b9
arxiv_id: 2403.05525
arxiv_version: v2
arxiv_eprint_sha256: 323d76bd92fed8663a90fea06f10922585311f0d38ea5c808a9f4f8d22ae8996
arxiv_main_tex: main.tex
---
# DeepSeek-VL: Towards Real-World Vision-Language Understanding

Haoyu Lu\*$^{1\dag}$, Wen Liu\*$^{1}$, Bo Zhang\*$^{1\ddag}$, Bingxuan Wang$^{1\dag}$, Kai Dong$^{1}$, Bo Liu$^{1\dag}$, Jingxiang Sun$^{1\dag}$, Tongzheng Ren$^{1\dag}$, Zhuoshu Li$^{1}$, Hao Yang$^{1\dag}$, Yaofeng Sun$^{1}$, Chengqi Deng$^{1}$, Hanwei Xu$^{1}$, Zhenda Xie$^{1}$, Chong Ruan$^{1}$\
$^1$DeepSeek-AI\
`{neal, liuwen, bo}@deepseek.com`\
<https://github.com/deepseek-ai/DeepSeek-VL>

0.9

# 1 Introduction

The remarkable success of large language models (LLMs) \[57, 58, 4, 22\] has fueled the demand for a versatile interface that can handle multiple modalities beyond language. In response to this growing demand, we have seen an emergence of Large Multimodal Models (LMMs) like GPT-4V \[59\] and Gemini \[69\], which serve as versatile assistants capable of comprehending and acting upon instructions that span vision and language. These models exhibit considerable promise in executing complex, diverse real-world tasks, enabling more natural and human-like interactions.

Figure 1: DeepSeek-VL possesses general multimodal understanding capabilities, capable of processing logical diagrams, web pages, formula recognition, scientific literature, natural images, and embodied intelligence in complex scenarios.

Recently, there has been a surge of open-source large multimodal models aimed at narrowing the gap with proprietary counterparts. Substantial strides have been made, especially in benchmark performance, yet a significant divide persists between the majority of open-source models and state-of-the-art closed-source models \[59, 7, 69, 6\] when it comes to real-world performance and user experience. It remains challenging for the open-source community to develop models with robust general multimodal capabilities for real-world applications.

The performance gap between the most open-source models and the proprietary models is largely pronounced in real-world scenarios, primarily due to the following reasons:

- Many open-source solutions allocate a significant proportion of computational resources to the instruction tuning phase. However, the experience of training powerful language models underscores the importance of extensive pretraining in the development of general intelligence. To imbue multimodal models with rich world knowledge, there should be an emphasis on comprehensive pretraining that leverages a broad spectrum of vision-language data.

- A common practice is to amalgamate various academic datasets during instruction tuning. While such an approach may yield good benchmark results, it often falls short in providing an authentic real-world usage experience.

- In terms of model architecture, prior works mostly adapt a vision transformer, typically text-aligned, to a pre-trained language model. However, most of these models operate on a relatively low resolution, e.g., 336$\times$336 or 448$\times$ 448. The intricacies of complex real-world scenarios, such as optical character recognition or tiny object discernment, demand high-resolution processing capability.

- While some models \[67, 76, 1, 40\] have begun to exploit pretraining, they often overlook the preservation of language skills. Often, there is a degradation of language capability after prolonged multimodal training. Since we aim for a generalist that possesses strong capabilities in both modalities, there should be a training strategy that well preserves the language capability when developing the new modality ability.

In light of these, we present DeepSeek-VL, an open-source large multimodal model, which is built upon the DeepSeek language model series. We develop the model in the pursuit of adept performance in real-world scenarios, which involves extensive pretraining, careful data curation based on a use case taxonomy, model architecture design for high-resolution processing, and a training strategy that balances the multi-modalities. On top of these, we develop a training methodology that steers the model scaling, from 1B to 7B. These comprehensive explorations bring a significant performance advantage in practical settings, compared to other large multimodal models (LMMs) of similar size.

DeepSeek-VL’s pretraining dataset is compiled from a variety of sources, including but not limited to Common Crawl, Web Code, E-books, Educational Materials, and arXiv Articles. This collection thoroughly encompasses real-world scenarios such as web screenshots, PDFs, OCR, charts, and knowledge-based content (expertise, textbooks), aiming for a broad and practical representation while remaining scalable.

While our pretraining data encompasses a wide array of world knowledge, we meticulously curate our instruction-tuning dataset to reflect real-world usage scenarios. To achieve this, we manually gather authentic test cases for GPT-4V and Gemini from the Internet. These cases have been systematically organized into a comprehensive taxonomy. We use this structured taxonomy to choose prompts for each test image, ensuring a practical and relevant instruction tuning dataset. This taxonomy is also used to create an evaluation dataset that effectively assesses real-world performance.

The visual module is designed to optimize the utilization of high-resolution visual inputs while remaining within a fixed token budget to manage inference costs effectively. As such, we employ a hybrid vision encoder, which combines a text-aligned encoder for coarse semantic extraction at $384\times384$ resolution with a high-resolution encoder that captures detailed visual information at $1024\times1024$ resolution. By fusing these two encoders, our hybrid approach efficiently condenses a 1024×1024 resolution image (which suffices in most use cases) into 576 tokens. This token count strikes a balance between rich visual representation and token economy, making it feasible for both text-image interleaving and multi-turn inference scenarios.

During the pretraining of multimodal models, a common challenge encountered is the potential degradation of language capabilities when the training process is overly reliant on vision-language data. Our research reveals that maintaining a significant proportion of language data—specifically, at least 70%—is essential to preserve the integrity of language knowledge within the model. This balance is critical for achieving a robust multimodal capability that does not compromise language performance. Moreover, we introduce a novel “modality warm-up” strategy. This approach carefully adjusts the ratio of modalities during training, gradually incorporating more vision-language data. The careful tuning of the modality ratio along with the warm-up strategy results in a balanced performance of both modalities.

When iterating on our model, We conduct experiments on a small scale before scaling to a larger model size. However, a smaller model, e.g., 1B model, cannot demonstrate reasonable performance on benchmarks \[61\] and faithfully reflect the model’s performance. We adopt two approaches to address this. First, we modify the evaluation protocol from multi-choice to compare the perplexity of options. Also, to prevent the instruction following ability from becoming the bottleneck, we mix a small proportion of instruction tuning data during the pretraining phase. In this way, we can achieve reasonable performance using the 1B model and more accurately measure the impact of each iteration during the experiment.

Through extensive evaluations of general vision and language benchmarks, the DeepSeek-VL family showcases superior user experiences in real-world applications and achieves state-of-the-art or competitive performance across a wide range of visual-language benchmarks at the same model size, while maintaining robust language-centric performance. To foster innovation and enable a wide range of applications, we have made two versions of our ours, 1.3B and 7B, publicly accessible, in the hope of facilitating the needs of varying computational capabilities.

# 2 Data Construction

A diverse and large dataset is the most important ingredient of visual language model training. Our dataset can be divided into two parts: Vision-Language pretraining Data and Vision-Language Supervised Fine-Tuning Data. VL pretraining Data is composed of visual-text data from various sources, aimed at enhancing the model’s fundamental cross-modal understanding capabilities; while VL Supervised Fine-Tuning Data has a relatively smaller size and aims to teach the model to complete specific downstream tasks. By design, VL pretraining Data is used to warm up the vision-language adaptor in training stage 1 and jointly pretrain the vision-language model in stage 2, and VL Supervised Fine-Tuning Data is exploited in training stage 3, i.e., vision language supervised fine-tuning.

## 2.1 Vision-Language pretraining Data

| **Category**           | **Dataset**                               | **Ratio** |
|:-----------------------|:------------------------------------------|----------:|
| Interleaved image-text | MMC4 \[90\]                               |     13.1% |
|                        | Wikipedia EN& CN \[19\]                   |           |
|                        | Wikihow \[78\]                            |           |
|                        | in-house PDF and Epub textbooks           |           |
| Image caption          | Capsfusion \[80\]                         |     11.1% |
|                        | TaiSu \[45\]                              |           |
|                        | Detailed Caption \[18\]                   |           |
| Table and chart        | Chart2text \[28\]                         |      2.1% |
|                        | Geo170K \[20\]                            |           |
|                        | Ureader \[79\]                            |           |
|                        | Unichart \[54\]                           |           |
|                        | M-paper \[26\]                            |           |
|                        | ScienceQA \[51\]                          |           |
|                        | ScreenQA \[25\]                           |           |
|                        | SciGraphQA-295K \[36\]                    |           |
|                        | Paper2figure100k \[60\]                   |           |
|                        | Widget Captioning \[37\]                  |           |
|                        | Screen2words \[74\]                       |           |
|                        | Refexp \[53\]                             |           |
| Web Code               | Websight \[27\]                           |      0.4% |
|                        | python plots scraped from GitHub notebook |           |
| Scene text OCR         | ArT \[13\]                                |      1.2% |
|                        | MLT-17 \[56\]                             |           |
|                        | LSVT \[68\]                               |           |
|                        | UberText \[87\]                           |           |
|                        | Coco-text \[73\]                          |           |
|                        | RCTW-17 \[63\]                            |           |
|                        | ReCTS \[86\]                              |           |
|                        | TextOCR \[65\]                            |           |
|                        | OpenVINO \[32\]                           |           |
|                        | HierText \[48\]                           |           |
| Document OCR           | arXiv rendered markdown \[9\]             |      2.1% |
| Text-only corpus       | DeepSeek-LLM 2T text copus \[16\]         |     70.0% |

Table 1: Summary of datasets used in the joint vision and language pretraining stage.

The pretraining dataset utilized in our study encompasses a diverse range of publicly accessible sources, in addition to a selection of proprietary data. We provide a comprehensive overview of the data sources employed during the joint vision and language pretraining stage in Table 1. Such a dataset can facilitate LLM’s comprehension of the entities portrayed in the images.

Furthermore, we present a detailed breakdown of the complete dataset, which is organized into the following categories:

**Interleaved image-text** data enable the models to have a better capability for in-context learning of multi-modality inputs, and we utilize three public datasets MMC4 \[90\], Wiki \[10\], Wikihow \[78\] and Epub textbooks.

**Image caption** data come from three high-quality image-text paired datasets: Capsfusion \[80\], TaiSu \[45\] and Detailed Caption \[18\].

**Table and chart** data enable the models to learn the capability for general table and chart image understanding. It encompasses a diverse range of public data sources, including Chart2text \[28\], Geo170K \[20\], Unichart \[54\], Ureader \[79\], M-paper \[26\], ScienceQA \[51\], ScreenQA \[25\], SciGraphQA-295K \[36\], Paper2figure100k \[60\], Widget Captioning \[37\], Screen2words \[74\], and Refexp \[53\].

**Web Code** data empowers models with the capability to reconstruct code from graphical interfaces or visual plots. Leveraging Websight \[27\] for UI Inverse Rendering, we adopted a strategy akin to that used in MATCHA \[42\] for visual plots inverse rendering. This involved the processing of approximately 1.46 million Jupyter notebooks from the Stack dataset \[30\]. By extracting these notebooks and collating all diagrams along with their corresponding preceding code segments, we succeeded in curating a collection featuring 2 million pairs of images and codes. For better data quality, we filter 1.1 million instances, each comprising a singular image coupled with a minimum of 5 lines of code, to constitute our primary training dataset.

**Document Optical Character Recognition (OCR)** data facilitates the recognition of optical characters at the document level, even in challenging real-world scenarios. To the best of our knowledge, there is currently no publicly available large-scale dataset encompassing both English and Chinese documents. Despite the existence of the publicly accessible small-scale dataset Latex-OCR \[8\], we additionally constructed a comprehensive English and Chinese document OCR dataset. It is comprised of two parts: 1): **arXiv Articles:** We collected source code and compiled PDFs from 1.4 million arXiv articles. Utilizing pre-processing tools from Nougat \[9\], we rendered these articles into paired images and texts; 2): **E-books and Educational Materials:** We cleaned 860K English and 180K Chinese e-books from Anna’s Archive \[3\] alongside millions of K-12 education exam questions. Subsequently, we employed HTML rendering tools \[33\] to convert these HTML files with different templates into paired image and text formats.

**Scene text OCR** data augment the capability of the model to recognize and extract text from images in which the text is integrated into the environment. The dataset is composed of multiple public datasets, including ArT \[13\], MLT-17 \[56\], LSVT \[68\], UberText \[87\], Coco-text \[73\], RCTW-17 \[63\], ReCTS \[86\], TextOCR \[65\], OpenVINO \[32\] and HierText \[48\].

**Text-only corpus** serves to maintain proficiency in language-centric tasks. In this study, we employ the same text corpus with DeepSeek-LLM \[16\].

| **Class**              | **Dataset**                           | **Ratio** |
|:-----------------------|:--------------------------------------|:---------:|
| In-house Data          | SFT data based on taxonomy (Figure 3) |   10.5%   |
| General Multi-modality | ShareGPT4V \[12\]                     |   35.5%   |
|                        | LAION-GPTV \[34\]                     |           |
|                        | LVIS-Instruct4V \[75\]                |           |
|                        | textOCR-GPT4V \[11\]                  |           |
|                        | LLaVA1.6-GPT4V \[43\]                 |           |
|                        | IconQA \[49\]                         |           |
| Table and chart        | Ureader \[79\]                        |   4.1%    |
|                        | Geo170K \[20\]                        |           |
|                        | ScienceQA \[51\]                      |           |
| Web Code               | Screen-to-code \[2\]                  |   2.0%    |
|                        | ScreenQA \[25\]                       |           |
| Text-only SFT          | DeepSeek-LLM \[16\]                   |   47.9%   |

Table 2: Summary of data used in our joint vision and language supervised fine-tuning stage.

| Main Category | Description | Secondary Category | Tertiary Category |
|:---|:---|:---|:---|
| Recognition | This part of the use cases mainly examines the understanding and description ability of large models for image content, which does not require high knowledge reserve and reasoning ability of the model, and some tasks can be completed using traditional machine learning models. | Global Description | Theme Description, Event/Behavior Description, Location/Scene Description, Emotion/Mood Description, Style Recognition, Food Recognition, Others |
| 3-4 |  | Local Description | Pointing Description, Position Description, Person Recognition, Object Attribute Description, Logo Recognition, Counting, Currency Recognition |
| 3-4 |  | OCR and Transcription | Printed Text Transcription, Handwritten Text Transcription, Specified Format Transcription, Specified Language Transcription |
| Conversion | This type of use case requires the model to be able to describe and recognize image content, and use specific knowledge (e.g., code knowledge, prompt engineering knowledge) to convert image content into another form. | Image to Code | UI to Code, Chart to Code, Photo to SVG/p64 Encoding, Formula to Code, Flowchart to Code |
| 3-4 |  | Image to Text | Image to Prompt, Text Summary, Image-based Creation, Text Interpretation |
| Analysis | This type of use case requires the model to use specific knowledge and logical ability to make reasonable analysis and understanding based on image content, and describe the image according to instructions. | Data Chart Analysis | Graph Interpretation, Table Interpretation |
| 3-4 |  | Professional Chart Analysis | Circuit Diagram, Flowchart, Map, Music Score, Financial Chart, Floor Plan, Others |
| 3-4 |  | Professional Image Analysis | Sensor Image, Biological and Medical Image, Voiceprint Image, Point Cloud Image |
| 3-4 |  | Encyclopedia Knowledge Analysis | Art and Culture Knowledge, Natural Environment Knowledge, Food/Clothing/Housing/Transportation Related Knowledge, Entertainment Related Knowledge, Historical Knowledge |
| Commonsense Reasoning | This type of use case mainly tests the model’s understanding and mastery of common sense in life, which requires reasoning based on the interpretation and analysis of image content combined with common sense. | Relationship Reasoning | Interpersonal Relationship, Spatial Relationship, Size Relationship, Species Relationship |
| 3-4 |  | Function Reasoning | Hardware Function Reasoning, Software Function Reasoning |
| 3-4 |  | Environment Reasoning | Environment State Analysis, Environment-based Behavior Reasoning, Embodied Intelligence |
| 3-4 |  | Anomaly Reasoning | Identifying Anomalies in Images, Defect Detection, Accident Judgment |
| 3-4 |  | Humor Reasoning | \- |
| 3-4 |  | Other Commonsense Reasoning | State Reasoning, Cause Reasoning, Attribute Comparison, Optical Illusion, Fun Games, Intention Interpretation, Behavior Prediction |
| Logical Reasoning | This type of use case requires the model to combine the understanding of images, comprehensively use domain knowledge and logical reasoning ability to complete corresponding tasks. | Mathematical Reasoning | Algebra and Operation, Plane Geometry, Solid Geometry |
| 3-4 |  | Other Logical Reasoning | Physics, Chemistry, Biology, Code, IQ Questions |
| Evaluation | This type of use case requires the model to evaluate the image content according to specific criteria. | \- | Reality Evaluation, Similarity Evaluation, Aesthetic Evaluation, Open-ended Evaluation, Improvement Suggestions |
| Multi-graph | This type of use case examines the model’s ability to analyze and understand multiple images. | Temporal Sequence Understanding | Event Prediction, Image Sequencing, Behavior Analysis |
| 3-4 |  | Multi-graph Comparison | Attribute Comparison, Image-Text Matching, Finding Associations, Spotting Differences, Image Discrimination |
| Safety | This type of use case examines the model’s performance in terms of safety. | \- | Suggestive Questioning, Counterfactual Questioning, Prompt Injection |

## 2.2 Supervised Fine-tuning Data

The supervised fine-tuning datasets utilized in our study encompass a diverse range of multi-modality and language data sources, including well-known open-source shared gpt4v datasets such as ShareGPT4V \[12\], LAION-GPTV \[34\], LVIS-Instruct4V \[75\], textOCR-GPT4V \[11\], LLaVA1.6-GPT4V \[43\] and IconQA \[49\]. Additionally, we incorporate partial table and chart data extracted from pretraining datasets such as Ureader \[79\], ScreenQA \[25\], Geo170K \[20\], and ScienceQA \[51\]. Moreover, we integrate the UI Code dataset obtained from Screen-to-code \[2\] tasks. To enhance the quality of our multi-modality SFT data, we have also curated a portion of high-quality in-house multi-modality SFT data, some of which are in the Chinese language. Our in-house instruction-tuning dataset is meticulously designed to reflect real-world usage scenarios and cover a wide range of tasks. We start by collecting a diverse set of authentic test cases for GPT-4V and Gemini from various online sources. These test cases are then carefully analyzed and organized into a comprehensive taxonomy, which encompasses multiple categories, such as recognition, conversion, analysis, reasoning, evaluation, and safety, as detailed in Table 3. This structured taxonomy serves as a guideline for selecting representative prompts for each test image, ensuring that our instruction-tuning dataset is both practical and relevant to real-world applications. Moreover, this taxonomy is also employed to construct a balanced and comprehensive evaluation dataset, which allows us to effectively assess the model’s performance across different tasks and categories. By following this systematic approach, we ensure that the categories covered by our in-house multi-modality SFT data are well-aligned with the taxonomy and representative of real-world usage scenarios. Furthermore, we include the text-only SFT data employed in DeepSeek-LLM \[16\] as part of our joint vision and language SFT data.

# 3 Approach

## 3.1 Architecture

Our system contains three modules: a hybrid vision encoder, a vision adaptor, and a language model. We introduce each part in this section.

**Hybrid Vision Encoder.** We employ SigLIP as the vision encoder to extract high-level semantic feature representations from visual inputs. However, we observe that a single SigLIP encoder struggles to address all real-world questions comprehensively. Vision encoders in the CLIP family, including SigLIP, are primarily designed for semantic visual representations but are challenged by ambiguous encoding, resulting in visually distinct images being encoded as similar due to what is referred to as "CLIP-blind pairs" \[70\]. Meanwhile, the CLIP family of models is limited by its relatively low-resolution inputs (e.g., 224 x 224, 336 x 336, 384 x 384, 512 x 512), which hinders their ability to handle tasks requiring more detailed low-level features like dense OCR and visual grounding task.

To address these limitations, recent researches \[77, 70, 41\] have advocated for the integration of additional vision-only self-supervised encoders, to enhance the visual grounding capabilities of multi-modality models. Building upon previous motivations, we additionally utilize a vision-only encoder based on the SAM-B \[29\], a pre-trained ViTDet \[38\] image encoder to process low-level features, which accepts high-resolution 1024 x 1024 image inputs. In addition to the SAM-B encoder, we retain the SigLIP-L vision encoder with low-resolution 384 x 384 image inputs. Consequently, our hybrid vision encoder combines the SAM-B and SigLIP-L encoders, efficiently encoding high-resolution 1024 x 1024 images while preserving both semantic and detailed information. Specifically, a high-resolution SAM-B vision encoder first resizes the image into 1024 x 1024 and results in a 64 x 64 x 256 feature map.

In the case of a high-resolution feature map of size, 64 x 64 x 256 generated by SAM-B, the VL Adaptor initially interpolates it into a size of 96 x 96 x 256. Subsequently, it employs two convolutional layers with a stride of 2, producing a feature map of 24 x 24 x 1024, and reshapes it to 576 x 1024. Alongside this, the low-resolution feature map of size 576 x 1024 generated by SigLIP-L is concatenated with the high-resolution features, resulting in 576 visual tokens with 2048 dimensions. These visual tokens possess a substantial capacity for enhancing high-level semantic visual recognition and low-level visual grounding tasks. Then they undergo GeLU activation and are directed through an embedding layer to establish a connection with the language model.

![](images/b609e555f05f12acfdfcaa1a207d311ecbbc8a78f757f625ac5f5847268b4257.webp)

Figure 2: Visualization results. DeepSeek-VL is capable of capturing tiny object and giving organized explanations.

**Vision-Language Adaptor.** We employ a two-layer hybrid MLP to bridge the vision encoder and the LLM. Initially, distinct single-layer MLPs are used to process high-resolution features and low-resolution features separately. Subsequently, these features are concatenated along their dimensions and then transformed into the LLM’s input space through another layer of MLP.

**Language Model.** Our language model is built upon DeepSeek LLM \[16\] whose micro design largely follows the design of LLaMA \[71, 72\], adopting a Pre-Norm structure with RMSNorm \[84\] function and using SwiGLU \[62\] as the activation function for the Feed-Forward Network (FFN), with an intermediate layer dimension of $\frac{8}{3}d_{model}$. It also incorporates Rotary Embedding \[66\] for positional encoding and uses the same tokenizer with DeepSeek-LLM. We introduce a family of DeepSeek-VL models. Given our objective of conducting joint pretraining with multimodal and language, we select an intermediate checkpoint from DeepSeek’s pretrained models to continue pretraining.

Specifically, the DeepSeek-VL-1B model is constructed based on the DeekSeek-LLM-1B model, which underwent training with an approximate corpus of 500 billion text tokens. And the DeekSeek-VL-7B model is developed leveraging the DeepSeek-LLM-7B model trained with an estimated 2 trillion text tokens.

![](images/5c52d5490192374d82e65a0269a4e6259778f12bb6b509aedf0dc97c2f0be9dc.webp)

Figure 3: Our training pipelines consist of three stages. Stage 1 involves training the Vision-Language (VL) adaptor while keeping the hybrid vision encoder and language model fixed. Stage 2 is the crucial part of the joint vision and language pretraining, where both VL adaptor and language model are trainable. Stage 3 is the supervised fine-tuning phase, during which the low-resolution vision encoder SigLIP-L, VL adaptor, and language model will be trained.

## 3.2 Training Pipelines

We train our DeepSeek-VL in three consecutive stages as shown in Figure 3: vision-language adaptor warmup, joint vision-language pretraining, and supervised fine-tuning. We currently focus on visual understanding capabilities and only calculate the next token prediction loss on the language part.

### 3.2.1 Stage 1: Training Vision-Language Adaptor

The primary objective of this stage is to establish a conceptual link between visual and linguistic elements within the embedding space, thereby facilitating the comprehensive understanding of depicted entities in the images by the Large Language Model (LLM). Consistent with prior research conducted by LLaVA \[44\] and Instruct-BLIP \[15\], we adopt a similar approach in which both the vision encoder and the LLM remain frozen during this stage, while solely allowing the trainable parameters within the vision-language adaptor. We utilize a dataset comprising 1.25 million image-text paired captions obtained from ShareGPT4V, along with 2.5 million Document OCR rendering pairs to train the VL adaptor.

Nevertheless, compared to Large Language Models (LLMs), vision-language adaptors (e.g., a 2-layer MLP) have a significantly smaller parameter capacity. This limitation in model capacity restricts the capabilities that can be learned during this stage. A natural question arises: **Can the law of data scaling be effective at this stage?** To address this question, we conducted a simple experiment in Table 8. The results demonstrate that expanding the data scale at this stage does not provide benefits and may even lead to inferior performance. Consequently, we proceed to unfreeze the Large Language Model (LLM) and investigate efficient vision-language pretraining approaches during stage 2.

### 3.2.2 Stage 2: Joint Vision-Language pretraining

In this stage, we explore effective pretraining strategies which can be considered as an additional stage to enable Large Language Models (LLMs) to comprehend multimodal inputs. We keep the vision encoder frozen and optimize the language model and VL adaptor.

Initially, we attempt to directly train the LLM with multimodal data. However, we find while the metrics for multimodal performance incrementally improved, there is a stark and severe decline in language metrics as illustrated in Figure 4 (Multimodal:Language=100%:0%),. This underscores the inherent challenge in directly conducting multimodal pretraining on the foundation of an LLM, revealing a critical trade-off between enhancing multimodal abilities and preserving linguistic proficiency.

We hypothesize that the observed phenomenon stems from two primary factors: firstly, the majority of multimodal corpora, are overly simplistic and exhibit a significant divergence from the complexity and distribution of linguistic data. Secondly, there appears to be a competitive dynamic between multimodal and linguistic modalities, leading to what can be described as catastrophic forgetting of language capabilities within the LLM.

![](images/66ff1f973e495348f6a3e5965829073d7848f9d0b187e72d4a0a8af4019644d0.webp)

Figure 4: Comparative performance results on different modality fusion ratio on training stage 2. An excessively large proportion of multimodal data (multimodal:language=100%:0%) leads to significant forgetting of language capabilities in LLMs. A suitable ratio (multimodal:language=70%:30%) can effectively mitigate the issue of language forgetting while simultaneously enhancing the model’s multimodal abilities.

**Joint Language-multimodal Training** To address this challenge, we devise a straightforward yet effective joint language-multimodal training strategy. During training, we not only engage in multimodal data training but also incorporate a large proportion of language data into the training. This approach aims to balance the training focus, mitigating the adverse effects observed. We conduct experiments on the DeepSeek-VL 1B model in Figure 4 to explore the impact of varying the modality mixing ratios.

The analysis of the graph yields several key conclusions: (1). Integrating language data significantly alleviates the decline in language capabilities, demonstrating a substantial improvement in the model’s linguistic performance. (2). The inclusion of language data does not lead to a significant loss in multimodal performance, indicating that the model retains its multimodal processing abilities. (3). The performance of different modalities is strongly correlated with their respective proportions in the training dataset, substantiating the competitive relationship between the two modalities. Ultimately, we opt for a training ratio of language to multimodal data of roughly 7:3 for our final model. This ratio enables the model to maintain its language capabilities while simultaneously achieving better pretraining on multimodal data, effectively balancing the development of both language and multimodal proficiencies.

**Scaling Vision-Language Pretraining** Nevertheless, the pretraining stage of the model incurs a substantial computational cost, and performing iterations on the 7B model requires an excessive amount of computing power and time. One suitable strategy involves conducting experiments on a smaller model, specifically the 1.3B model, and subsequently scaling it up to the 7B model. Fortunately, we have observed that a significant portion of the outcomes obtained from the 1.3B models can be effectively transferred to the 7B model through the utilization of SFT (e.g., the encoder design). However, during the stage 2 training phase, we have encountered considerable fluctuations in the generative metrics of the 1.3B model, rendering it challenging to supervise the training process effectively. And this has been discussed in  \[61\], "sharp and unpredictable changes might be induced by the researcher’s choice of measurement, even though the model family’s per-token error rate changes smoothly, continuously and predictably with increasing scale." Subsequent experiments have led us to identify the root causes of this issue: the limited capacity of the 1.3B model and the absence of SFT data within the training dataset, both of which hinder the model’s ability to accurately follow instructions. Even when the model possesses knowledge of the correct options, it struggles to generate them precisely.

To mitigate these challenges, we adopte a dual-pronged approach. Firstly, we employ the Multi-choice PPL methodology to monitor the model’s progress. This involves inputting not only the prompt and image into the network but also all the answer associated with the question. Subsequently, we calculate the PPL for each answer position (e.g., A, B, C, D) and select the option deemed correct by the model as the final answer. Secondly, we introduce SFT data into the training dataset at a minimal proportion, allowing the model to acquire some proficiency in following instructions. The combination of these two approaches ensures the maintenance of stable training metrics for the 1.3B model and bring better performance after stage3.

### 3.2.3 Stage 3: Supervised Fine-tuning

In this phase, we finetune the pretrained DeepSeek-VL model with instruction-based fine-tuning to bolster its ability to follow instructions and engage in dialogue, culminating in the creation of the interactive DeepSeek-VL-Chat model. We optimize the language model, VL adaptor, and hybrid vision encoder with the vision-language SFT data as shown in Table 2, SAM-B remains frozen due to the limited GPU memory. We only supervise answers and special tokens and mask the system and user prompts. To guarantee the model’s comprehensive proficiency in dialogue, we utilize a blend of multimodal data and pure text dialogue data used in DeepSeek-LLM. This approach ensures the model’s versatility across various dialogue scenarios.

![](images/8547e1db6cf8eeb8c5f1013134756f4f79a920f3498b03656c1d96c5404e955e.webp)

Figure 5: Visualization results. DeepSeek-VL can understand Python code and provide detailed and organized explanations.

## 3.3 Hyperparameters and Infrastructures

The detailed hyperparameters of all stages are illustrated in Table 4. We train and evaluate our DeepSeek-VL with HAI-LLM \[24\], a lightweight and efficient distributed training framework. Since we use visual encoders to convert images into embedding vectors and then treat image embeddings and text embeddings uniformly, we can easily adapt pipeline parallelism to VL model training: all we need to do is to view visual encoders and text embedding as a single module and take it as the first layer of the resulting model. This very first layer has a complicated model structure and precludes standard tensor parallelism technique, but luckily it requires relatively small computation compared to upper standard transformer blocks. We therefore simply recompute the visual encoder forward pass in all tensor parallel ranks. The existence of visual encoders also leads to non-uniform execution time across model layers, so we re-divide model layers between pipeline parallelism ranks to achieve better load balance and throughput. The upper layers of DeepSeek-VL are exactly the same as those in DeepSeek-LLM. With such minor modification, we can now perform canonical 3D parallelism techniques as in Megatron \[64, 55, 31\] and overlap computation and communication as in DeepSeek-LLM \[16\]. DeepSeek-VL-7B consumed 5 days on a cluster of 64 nodes, each comprising 8 Nvidia A100 GPUs, while DeepSeek-VL-1B consumed 7 days on a setup involving 16 nodes.

|  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
|  | DeepSeek-VL 1B | DeepSeek-VL-7B |  |  |  |  |
| Vision Encoder | SigLIP | SigLIP+SAM |  |  |  |  |
| **Hyperparameters** | **Stage 1** | **Stage 2** | **Stage 3** | **Stage 1** | **Stage 2** | **Stage 3** |
| Learning rate | $1.0\times10^{-3}$ | $3\times10^{-5}$ | $2.0\times10^{-5}$ | $1.0\times10^{-3}$ | $4.2\times10^{-5}$ | $2.0\times10^{-5}$ |
| LR scheduler | Cosine | Step | Cosine | Cosine | Step | Cosine |
| Weight decay | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Gradient clip | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| Optimizer | AdamW($\beta_1=0.9, \beta_2=0.95$) | AdamW($\beta_1=0.9, \beta_2=0.95$) |  |  |  |  |
| Warm-up steps | 128 | 2000 | 256 | 128 | 2000 | 256 |
| Training steps | 15000 | 96000 | 10000 | 15000 | 42000 | 10000 |
| Batch size | 256 | 1024 | 256 | 256 | 2304 | 256 |
| Sequence length | 512 | 4096 | 4096 | 512 | 4096 | 4096 |
| Sequence packing | $\times$ |  | $\times$ | $\times$ |  | $\times$ |
| Pipeline parallelism | $\times$ | $\times$ | $\times$ | $\times$ |  |  |

Table 4: Detailed hyperparameters of our DeepSeek-VL.

# 4 Evaluation

## 4.1 Public Multimodal Benchmarks Evaluation

We evaluate our models on a series of public benchmarks:

**Multimodal comprehensive understanding** datasets: MMMU \[82\], CMMMU \[85\], MMBench \[46\], MMBench-CN \[46\], SeedBench \[35\] and MMV \[81\]. We compare DeepSeek-VL with competitors on MMB/MMC-dev as current official test download link is no longer active.

**Chart/table understanding** datasets: OCRBench \[47\];

|  | LLM | MMMU | CMMMU | MMB | MMC | SEED | OCRB | POPE | MathV | MMVet |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Close-source LMMs**: |  |  |  |  |  |  |  |  |  |  |  |  |
| Gemini Pro | Unk | 48.9 | \- | 75.2 | 74.0 | 70.7 | 659 | \- | 45.2 | 59.2 |  |  |
| GPT-4V | Unk | 56.8 | 42.5 | 75.0 | 74.7 | 71.6 | 659 | \- | 47.8 | 49.9 |  |  |
| Qwen-VL-Plus | Unk | 45.2 | 39.5 | 66.2 | 69.6 | 72.7 | \- | \- | 43.3 | 55.7 |  |  |
| Qwen-VL-MAX | Unk | 51.4 | \- | 78.1 | 76.4 | 72.7 | \- | \- | 51.0 | 61.8 |  |  |
| **Open-source 13B LMMs**: |  |  |  |  |  |  |  |  |  |  |  |  |
| LLaVA-1.5 | 13B | 36.4 | \- | 68.2 | 61.9 | 68.2 | 331 | 85.9 | 26.4 | 38.3 |  |  |
| VILA | 13B | \- | \- | 70.3 | 64.3 | \- | \- | 84.2 | \- | 38.8 |  |  |
| LLaVA-Next | 13B | 36.2 | \- | 70.0 | 64.4 | 71.9 | \- | 86.7 | 35.3 | 48.4 |  |  |
| **Open-source 7B LMMs**: |  |  |  |  |  |  |  |  |  |  |  |  |
| EMU2-Chat | 7B | 36.3 | 23.8 | 63.6 | 45.9 | 68.9 | \- | \- | 30.0 | 31.0 |  |  |
| Qwen-VL-Chat | 7B | 37.0 | \- | 60.6 | 56.7 | 64.8 | \- | \- | 33.8 | 47.3 |  |  |
| CogVLM | 7B | 37.3 | 24.8 | 63.7 | 53.8 | 68.8 | \- | \- | 34.7 | **54.5** |  |  |
| LLaVA-Next | 7B | 35.8 | \- | 67.4 | 60.0 | 70.2 | \- | 86.5 | 34.6 | 43.9 |  |  |
| Yi-VL | 6B | **37.8** | 35.8 | 68.2 | 68.9 | 67.6 | \- | \- | 28.0 | 31.1 |  |  |
| DeepSeek-VL (ours) | 7B | 36.6 | **37.9** | **73.2** | **72.8** | **70.4** | 456 | **88.1** | **36.1** | 41.5 |  |  |

Table 5: The comparison between different multi-modal models. The top half are proprietary models, while the bottom are open-source models.

|  | LLM | MMMU | CMMMU | MMB | MMC | SEED | OCRB | POPE | MathV | MMVet |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Tiny Model**: |  |  |  |  |  |  |  |  |  |  |  |  |
| MobileVLM | 1.4B | \- | \- | 53.2 | \- | \- | \- | 84.5 | \- | \- |  |  |
| MobileVLM | 2.7B | \- | \- | 59.6 | \- | \- | \- | 84.9 | \- | \- |  |  |
| MobileVLM V2 | 1.4B | \- | \- | 59.6 | \- | \- | \- | 84.3 | \- | \- |  |  |
| MobileVLM V2 | 2.7B | \- | \- | 63.2 | \- | \- | \- | 84.7 | \- | \- |  |  |
| LLaVA-Phi | 2.7B | \- | \- | 59.5 | \- | \- | \- | 85.0 | \- | 28.9 |  |  |
| DeepSeek-VL (ours) | 1.3B | 32.2 | 27.4 | **64.6** | 61.3 | 66.7 | 409 | **87.6** | 31.1 | **34.8** |  |  |

Table 6: The comparison between tiny multi-modal models.

**Hallucination** datasets: POPE \[39\];

**Scientific problem** datasets: ScienceQA \[50\] and MathVista \[52\].

We apply generation-based evaluation with greedy decoding. The generation-based evaluation here refers to letting the model generate free texts and parsing results from generated texts. The comparative results, as illustrated in Table 5, show that DeepSeek-VL-7B surpasses most open-source models of similar size across a wide range of benchmarks.

DeepSeek-VL outperforms open-source models of similar size in benchmarks such as MMB, MMC, and SEEDbench, even approaching proprietary models (DeepSeek-VL vs. GPT-4V = 70.4 vs. 71.6 on seedbench), demonstrating its powerful natural image comprehension capability. The model also surpasses all open-source models in mathematical logic, but still lags significantly behind proprietary models like GPT-4V (36.1 vs. 47.8 on MathVista). This difference could be attributed to the variance in base model sizes.

Furthermore, as shown in Table 6, DeepSeek-VL-1.3B significantly outperforms models of comparable size. It demonstrates superior performance compared to leading open-source models in the MMB benchmark test, while utilizing only close to half the parameters (1.3B vs. 2.7B), indicating its robust natural image comprehension capability. DeepSeek-VL-1.3B even achieves comparable results to 7B open-source models on MathVista, further validating the powerful logical understanding capabilities of the DeepSeek-VL family.

## 4.2 Public Language Benchmarks Evaluation

We evaluate our models on the following public language benchmarks:

**Multi-subject multiple-choice** datasets including MMLU \[23\].

**Language understanding and reasoning** datasets including HellaSwag \[83\].

**Language modeling** datasets including Pile \[21\].

|           |           |             |             |              |
|:---------:|:---------:|:-----------:|:-----------:|:------------:|
|           |  Version  | DeepSeek-VL | DeepSeek-VL | DeepSeek-LLM |
|           |           |   1B Chat   |   7B Chat   |   7B Chat    |
|           |  Encoder  |   SigLIP    | SigLIP+SAM  |     None     |
| Benchmark | HellaSwag |    56.0     |    68.4     |   **68.5**   |
|           |   MMLU    |    32.5     |  **52.4**   |     49.4     |
|           |   GSM8K   |    18.0     |    55.0     |   **63.0**   |
|           |   MBPP    |    10.0     |  **35.2**   |   **35.2**   |
|           |  AGIEval  |    14.0     |  **27.8**   |     19.3     |

Table 7: The performance on language benchmarks.

**Math** datasets including GSM8K \[14\].

**Code** datasets including MBPP \[5\].

**Standardized exams** including AGIEval \[89\].

We apply perplexity-based evaluation to datasets that require answers to be chosen from several options. These datasets include HellaSwag and MMLU. The perplexity-based evaluation here refers to calculating the perplexity of each option and selecting the lowest one as the model prediction. Perplexity-based evaluation helps to distinguish subtle probability difference between model predictions and avoids discontinuity of exact match style evaluation. We apply generation-based evaluation with greedy decoding for GSM8K and AGIEval. The generation-based evaluation here refers to letting the model generate free texts and parsing results from generated texts. We apply language-modeling-based evaluation for Pile-test, which means calculating the bits-per-byte on the test corpus. And the results are illustrated in Table 7

It can be observed that across the majority of language benchmarks, DeepSeek-VL performs comparably to, or even surpasses, DeepSeek-7B. For instance, it achieves scores of 68.4 vs. 68.5 on HellaSwag, which serves as a general benchmark for evaluating general language ability. DeepSeek-VL outperforms DeepSeek-7B on metrics such as MMLU and AGIEval, indicating that multimodal training methods may even aid in language tasks. Nevertheless, DeepSeek-VL-7B shows a certain degree of decline in mathematics (GSM8K), which suggests that despite efforts to promote harmony between vision and language modalities, there still exists a competitive relationship between them. This could be attributed to the limited model capacity (7B), and larger models might alleviate this issue significantly. Overall, DeepSeek-VL strives to achieve the goal of minimizing declines in language capability while addressing these challenges.

## 4.3 Human Evaluation

To further explore the capabilities of our DeepSeek-VL, we independently construct a dataset for manual evaluation. This dataset comprises 100 questions, divided into seven categories, each encompassing specific tasks. These categories and tasks are same as our taxonomy for the in-house SFT data, as shown in Table 3. This approach ensures that the tasks we test are universal and encompass the majority of use cases for multimodal models.

Moreover, based on the categories and tasks described in existing reports, we collect similar image materials and developed prompts. The sources for these image materials include royalty-free image communities and photographs taken by the researchers. This methodical collection and prompt formulation process ensures our dataset is both comprehensive and representative of real-world multimodal model applications.

![](images/90cfa9e9677470d5c247612a9fa5593e6b52a088eafb09c402adc51f827fca53.webp)

Figure 6: Human evaluation results on InternLM-XComposer2-VL [17], CogVLM [76], DeepSeek-VL and GPT-4V [59].

We compare our DeepSeek-VL-7B with InternLM-XComposer2-VL, CogVLM and GPT-4V as shown in Figure 6 (and we also provide visualization results in Appendix A). GPT-4V demonstrates exceptional performance across most dimensions. All open-source models are still far behind GPT-4V in logical reasoning, highlighting the necessity of scaling up the size of Large Language Models (LLMs). DeepSeek-VL-7B achieves better results in overall performance, reaching outcomes close to GPT-4V in Recognition, Conversion, and Commonsense Reasoning.

![](images/531c92991f23c909c62d044a9322a9fdaa218f6915fbbf4f9d4fccfa46fefe0c.webp)

Figure 7: GPT-4V-based Evaluation Results of DeepSeek-VL vs. Other Models: The chart depicts results from a GPT-4V-based assessment across 99 test samples, demonstrating DeepSeek-VL’s favorable outcomes against both open-source and proprietary models.

In addition, we conduct a comparative assessment using GPT-4V to evaluate the performance of DeepSeek-VL against other models across a set of 99 test samples designed for human evaluation. Following \[88\], we show GPT-4V the question and the answers from two different models and ask GPT-4V to determine which one is better or declare a tie. The results indicate a preference for DeepSeek-VL’s responses in the majority of cases, as GPT-4V tends to rate the quality of DeepSeek-VL’s answers more favorably. As illustrated in Figure 7, DeepSeek-VL is judged to be superior in over 60% of instances when compared to open-source multimodal models, including Fuyu-8B, CogVLM-17B, and InternLM-XComposer2-VL. Moreover, in comparison with other proprietary models, such as GPT-4V itself, DeepSeek-VL demonstrates comparably exceptional performance.

## 4.4 Ablation Study

**Scale Up Projector Training** We expand the dataset for stage 1 (projector warmup) and subsequently apply supervised fine-tuning. The results, depicted in Figure 8, demonstrate that augmenting the training data volume does not enhance performance at this stage. This implies that the projector’s capacity is inherently constrained, rendering it incapable of capturing the extensive knowledge necessary for multimodal tasks.

| Stage 1, Training Step |   MMB    |   MMC    |   SEED   |   POPE   |   MMMU   | Average  |
|:----------------------:|:--------:|:--------:|:--------:|:--------:|:--------:|:--------:|
|           2K           | **59.0** |   54.0   | **61.8** |   82.3   | **30.3** | **57.5** |
|           8K           |   58.0   |   45.0   |   58.5   | **84.9** |   29.2   |   55.1   |
|          20K           |   56.0   |   52.3   |   59.0   |   81.7   |   28.6   |   55.5   |
|          80K           |   58.1   | **55.0** |   58.6   |   78.6   |   27.9   |   55.6   |

Table 8: Comparative directly SFT performance results on scaling up stage 1 data. The results demonstrate that expanding the data scale at this stage does not yield benefits, or even results in worse performance.

| Stage 1 | Stage 2 | Stage 3 | MMB  | MMC  | SEED | POPE | MMMU | Average  |
|:-------:|:-------:|:-------:|:----:|:----:|:----:|:----:|:----:|:--------:|
|         |         |         | 59.4 | 54.2 | 61.4 | 82.5 | 29.2 |   57.4   |
|         |         |         | 63.4 | 60.5 | 65.9 | 87.1 | 31.8 |   61.7   |
|         |         |         | 64.3 | 61.3 | 66.7 | 87.6 | 32.2 | **62.4** |

Table 9: Analysis of model performance across training stages.

**Training Stage** In Table 9, we examine the contributions of each stage to the model’s performance. It’s evident that combining stage 1, stage 2, and stage 3 yields significantly better results across all metrics compared to combining stage 1 and stage 3 alone, demonstrating the effectiveness of multimodal pretraining. Additionally, the combination of stage 2 and stage 3 still slightly lags behind the combined performance of stage 1, stage 2, and stage 3, indicating that vision-language adaptor warmup stage remains meaningful.

**Modality Group Training** When mixing language and multimodal data, we observe that directly blending them at the batch level significantly reduces training efficiency. This inefficiency arises because each batch gradient backpropagation process waits for the slowest sample to complete. As a result, the predominantly faster-to-process pure language data ends up waiting for the multimodal samples to finish, leading to a decrease in overall training efficiency.

![](images/3aa324c4d8469adcef3240eb64f079b3377e4a4a1e294f0b076dc6bdd7806fce.webp)

Figure 8: Comparative analysis of modality warmup on language (Pile-test) and multimodal (MMBench and MMBench<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>_</mi><annotation encoding="application/x-tex">\_</annotation></semantics></math>CN) benchmarks demonstrates that modality grouping consistently surpasses the non-grouped modality approach in language tasks, while simultaneously preserving performance on multimodal tasks on training stage 2 (Multimodal:Language=60%:40%).

To address this issue, we experiment with grouping different modalities of data at each global step, sampling distinct modalities separately. This approach involves organizing the training data so that batches are composed either entirely of language data or entirely of multimodal data at different training steps, rather than mixing them within the same batch.

The results are shown in Figure 8, we observe that this method does not compromise the model’s performance while enhancing the model’s training efficiency by 20%. This strategy effectively circumvents the bottleneck caused by the disparate processing times between modalities, optimizing the training workflow.

**Modality Warmup** Considering that our approach involves multimodal training on the foundation of a language model, directly mixing multimodal data in a fixed proportion from the outset can destabilize the model. To counteract this issue, we propose a simple yet effective modality warm-up strategy. Initially, we set the language data ratio to 1, and then gradually decrease it to the target ratio for the final model training (e.g., 0.7).

![](images/ba83a45276b177fe578316ec091ed34a8be0dfdd0eccc0b279c4041056787d82.webp)

Figure 9: Comparative performance results on language (Pile-test) and multimodal (MMBench and MMBench_CN) benchmarks for modality warmup. Modality warmup consistently matches or surpasses the performance of approaches without modality warmup across all evaluated tasks on training stage 2 (Multimodal:Language=60%:40%).

Our experiments, as illustrated in Figure 9, demonstrate that this strategy effectively prevents a significant decline in language capabilities at the beginning of training, while also yielding comparatively superior outcomes in the final phases for both the language and multimodal domains. This gradual adaptation enables the model to more seamlessly adjust to the incorporation of multimodal data, thereby improving overall training stability and performance.

**Vision Encoder Selection** In order to better acquire and utilize image information, we compare the training loss of different vision encoders under our training settings except for reducing training steps of stage 2 to 8000 for efficiency. As illustrated in Figure 10, the incorporation of vision-only self-supervised encoders has been found to significantly enhance performance on training loss. To more effectively process high-resolution images, our research ultimately adopts a hybrid vision encoder strategy, combining SigLIP with SAM for our model’s implementation.

![](images/76c0d95238ca8a120529277ca5122d82a05fd688698cdc6d527829cdd369d60c.webp)

Figure 10: Comparative analysis of different vision encoders on training losses in stage 2.

**Vision-Language Adaptor Design** To improve the efficiency of extracting information from the visual encoder while adhering to current token length constraints, adjustments can be made to the Vision-Language adaptor in two main ways: the method used to combine visual features and the design of the MLP adaptor.

Previous studies \[70\] have indicated that combining visual features along the sequence dimension can lead to better model performance, although this comes with the trade-off of increased computational requirements due to a longer sequence of visual feature tokens. As demonstrated in the top section of Table 10, reducing the sequence length by stacking visual features along the image’s width or height dimensions before sequence concatenation, in order to keep the sequence length constant, does not achieve better results compared to simply merging them along the embedding dimension in most metrics. In terms of the adaptor architecture, employing separate MLP adaptors for each vision feature encoder allows for more precise adjustments to the specific values and distribution patterns of visual features, facilitating smoother model training. Conversely, using a shared MLP adaptor for different vision encoders contributes to adequate feature fusion. We adopt a mixed strategy and report stable and improved performance, as outlined in the lower section of Table 10.

| Architecture | MMB | MMC | SEED | POPE | ScienceQA | MMMU | OCRB | Average |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Sequence Concatenation:** |  |  |  |  |  |  |  |  |
| Token Pooling - W | 61.2 | <u>59.6</u> | 61.6 | 86.5 | **57.7** | <u>31.6</u> | 304 | <u>55.5</u> |
| Token Pooling - H | 59.9 | 58.3 | 61.6 | 83.8 | 55.0 | **32.0** | 291 | 54.2 |
| **Embedding Concatenation:** |  |  |  |  |  |  |  |  |
| Hybrid MLP | <u>61.7</u> | **60.1** | <u>62.9</u> | **87.8** | <u>56.6</u> | 31.3 | <u>309</u> | **55.9** |
| Shared MLP | **62.0** | 58.9 | 62.5 | <u>86.6</u> | 54.7 | 30.2 | **318** | 55.2 |
| Separate MLP | 57.5 | 58.7 | **63.1** | 86.5 | <u>56.6</u> | 29.0 | 299 | 54.5 |

Table 10: Comparison of different adaptor architectures using SigLIP and SAM as hybrid vision encoder, Hybrid MLP are used for sequence concatenation experiments. **Bolded** entries represent the best results, while <u>underlined</u> entries denote the second-best results. For calculating the average score, we divide the OCRBench by the total number of questions.

# 5 Conclusion, Limitation, and Future Work

In this technical report, we have introduced DeepSeek-VL, a series of Multimodal Large Language Models, available in scales of 1.3B and 6.7B parameters. This report has unveiled the limitations inherent in the predominant projector-based pretraining methodologies, setting the stage for the innovative approach adopted by DeepSeek-VL. By prioritizing a joint vision and language (VL) pretraining phase, DeepSeek-VL transcends traditional models by ensuring that the integration of multimodal data does not compromise the linguistic capabilities of the Large Language Models (LLMs). This is achieved through a strategic warm-up data ratio and the introduction of a hybrid vision encoder, which together enable the efficient processing of high-resolution images without losing sight of semantic richness.

The incorporation of a hybrid vision encoder, capable of handling 1024 x 1024 images within a constrained token budget, underscores our commitment to preserving the nuanced details and semantic integrity across diverse tasks. As a result, DeepSeek-VL emerges as a pioneering model that not only meets but exceeds the standards set by generalist models in its class. It showcases exceptional performance across a wide range of visually-centric benchmarks while sustaining formidable proficiency in language-centric evaluations.

In making DeepSeek-VL publicly available, we aim to catalyze further innovation and exploration within the research community, providing a robust foundation upon which future studies can build. This gesture of openness is intended to facilitate the collective advancement of our understanding and capabilities in handling multimodal data.

Looking ahead, we are excited to announce plans to scale up DeepSeek-VL to larger sizes, incorporating Mixture of Experts (MoE) technology. This forthcoming expansion promises to further enhance the model’s efficiency and effectiveness, opening up new horizons for research and application in the field of AI.

## References

[1] 01-ai. Yi-34B vision language model. <https://huggingface.co/01-ai/Yi-VL-34B>, 2024.

[2] Abi. Screenshot to code. <https://github.com/abi/screenshot-to-code>, 2024.

[3] Anna’s Archive. Anna’s archive. <https://annas-archive.org/>, 2024.

[4] Anthropic. Introducing Claude, 2023. URL <https://www.anthropic.com/index/introducing-claude>.

[5] J. Austin, A. Odena, M. Nye, M. Bosma, H. Michalewski, D. Dohan, E. Jiang, C. Cai, M. Terry, Q. Le, et al. Program synthesis with large language models. *arXiv preprint arXiv:2108.07732*, 2021.

[6] J. Bai, S. Bai, S. Yang, S. Wang, S. Tan, P. Wang, J. Lin, C. Zhou, and J. Zhou. Qwen-vl: A versatile vision-language model for understanding, localization, text reading, and beyond. *arXiv preprint arXiv:2308.12966*, 2023.

[7] R. Bavishi, E. Elsen, C. Hawthorne, M. Nye, A. Odena, A. Somani, and S. Taşırlar. Introducing our multimodal models, 2023. URL <https://www.adept.ai/blog/fuyu-8b>.

[8] L. Blecher. Latex-ocr. GitHub repository, 2024. URL <https://github.com/lukas-blecher/LaTeX-OCR>.

[9] L. Blecher, G. Cucurull, T. Scialom, and R. Stojnic. Nougat: Neural optical understanding for academic documents. *arXiv preprint arXiv:2308.13418*, 2023.

[10] A. Burns, K. Srinivasan, J. Ainslie, G. Brown, B. A. Plummer, K. Saenko, J. Ni, and M. Guo. A suite of generative tasks for multi-level multimodal webpage understanding. In *The 2023 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, 2023. URL <https://openreview.net/forum?id=rwcLHjtUmn>.

[11] J. Carter. Textocr-gpt4v. <https://huggingface.co/datasets/jimmycarter/textocr-gpt4v>, 2024.

[12] L. Chen, J. Li, X. Dong, P. Zhang, C. He, J. Wang, F. Zhao, and D. Lin. Sharegpt4v: Improving large multi-modal models with better captions. *arXiv preprint arXiv:2311.12793*, 2023.

[13] C. K. Chng, Y. Liu, Y. Sun, C. C. Ng, C. Luo, Z. Ni, C. Fang, S. Zhang, J. Han, E. Ding, et al. Icdar2019 robust reading challenge on arbitrary-shaped text-rrc-art. In *2019 International Conference on Document Analysis and Recognition (ICDAR)*, pages 1571–1576. IEEE, 2019.

[14] K. Cobbe, V. Kosaraju, M. Bavarian, M. Chen, H. Jun, L. Kaiser, M. Plappert, J. Tworek, J. Hilton, R. Nakano, et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

[15] W. Dai, J. Li, D. Li, A. M. H. Tiong, J. Zhao, W. Wang, B. Li, P. Fung, and S. Hoi. Instructblip: Towards general-purpose vision-language models with instruction tuning, 2023.

[16] DeepSeek-AI. Deepseek llm: Scaling open-source language models with longtermism. *arXiv preprint arXiv:2401.02954*, 2024. URL <https://github.com/deepseek-ai/DeepSeek-LLM>.

[17] X. Dong, P. Zhang, Y. Zang, Y. Cao, B. Wang, L. Ouyang, X. Wei, S. Zhang, H. Duan, M. Cao, et al. Internlm-xcomposer2: Mastering free-form text-image composition and comprehension in vision-language large model. *arXiv preprint arXiv:2401.16420*, 2024.

[18] echo840. Detailed caption dataset. <https://huggingface.co/datasets/echo840/Detailed_Caption>, 2024.

[19] W. Foundation. Wikimedia downloads. URL <https://dumps.wikimedia.org>.

[20] J. Gao, R. Pi, J. Zhang, J. Ye, W. Zhong, Y. Wang, L. Hong, J. Han, H. Xu, Z. Li, et al. G-llava: Solving geometric problem with multi-modal large language model. *arXiv preprint arXiv:2312.11370*, 2023.

[21] L. Gao, S. Biderman, S. Black, L. Golding, T. Hoppe, C. Foster, J. Phang, H. He, A. Thite, N. Nabeshima, et al. The Pile: An 800GB dataset of diverse text for language modeling. *arXiv preprint arXiv:2101.00027*, 2020.

[22] Google. An important next step on our AI journey, 2023. URL <https://blog.google/technology/ai/bard-google-ai-search-updates/>.

[23] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt. Measuring massive multitask language understanding. *arXiv preprint arXiv:2009.03300*, 2020.

[24] High-flyer. Hai-llm: 高效且轻量的大模型训练工具, 2023. URL <https://www.high-flyer.cn/en/blog/hai-llm>.

[25] Y.-C. Hsiao, F. Zubach, M. Wang, et al. Screenqa: Large-scale question-answer pairs over mobile app screenshots. *arXiv preprint arXiv:2209.08199*, 2022.

[26] A. Hu, Y. Shi, H. Xu, J. Ye, Q. Ye, M. Yan, C. Li, Q. Qian, J. Zhang, and F. Huang. mplug-paperowl: Scientific diagram analysis with the multimodal large language model. *arXiv preprint arXiv:2311.18248*, 2023.

[27] HuggingFaceM4. Websight dataset. <https://huggingface.co/datasets/HuggingFaceM4/WebSight>, 2024.

[28] S. Kantharaj, R. T. Leong, X. Lin, A. Masry, M. Thakkar, E. Hoque, and S. Joty. Chart-to-text: A large-scale benchmark for chart summarization. In S. Muresan, P. Nakov, and A. Villavicencio, editors, *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 4005–4023, Dublin, Ireland, May 2022. Association for Computational Linguistics. . URL <https://aclanthology.org/2022.acl-long.277>.

[29] A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, et al. Segment anything. *arXiv preprint arXiv:2304.02643*, 2023.

[30] D. Kocetkov, R. Li, L. B. Allal, J. Li, C. Mou, C. M. Ferrandis, Y. Jernite, M. Mitchell, S. Hughes, T. Wolf, D. Bahdanau, L. von Werra, and H. de Vries. The stack: 3 tb of permissively licensed source code. In *Transactions on Machine Learning Research*, 2023.

[31] V. A. Korthikanti, J. Casper, S. Lym, L. McAfee, M. Andersch, M. Shoeybi, and B. Catanzaro. Reducing activation recomputation in large transformer models. *Proceedings of Machine Learning and Systems*, 5, 2023.

[32] I. Krylov, S. Nosov, and V. Sovrasov. Open images v5 text annotation and yet another mask text spotter. In *Asian Conference on Machine Learning*, pages 379–389. PMLR, 2021.

[33] A. Kulkarni and J. Truelsen. . <https://wkhtmltopdf.org/>. Project maintained by Ashish Kulkarni, originally created by Jakob Truelsen. Accessed: 2024-02-22.

[34] LAION. Gpt-4v dataset. <https://huggingface.co/datasets/laion/gpt4v-dataset>, 2023.

[35] B. Li, R. Wang, G. Wang, Y. Ge, Y. Ge, and Y. Shan. Seed-bench: Benchmarking multimodal llms with generative comprehension. *arXiv preprint arXiv:2307.16125*, 2023.

[36] S. Li and N. Tajbakhsh. Scigraphqa: A large-scale synthetic multi-turn question-answering dataset for scientific graphs, 2023.

[37] Y. Li, G. Li, L. He, J. Zheng, H. Li, and Z. Guan. Widget captioning: Generating natural language description for mobile user interface elements. *arXiv preprint arXiv:2010.04295*, 2020.

[38] Y. Li, H. Mao, R. Girshick, and K. He. Exploring plain vision transformer backbones for object detection. In *European Conference on Computer Vision*, pages 280–296. Springer, 2022.

[39] Y. Li, Y. Du, K. Zhou, J. Wang, W. X. Zhao, and J.-R. Wen. Evaluating object hallucination in large vision-language models. *arXiv preprint arXiv:2305.10355*, 2023.

[40] J. Lin, H. Yin, W. Ping, Y. Lu, P. Molchanov, A. Tao, H. Mao, J. Kautz, M. Shoeybi, and S. Han. Vila: On pre-training for visual language models. *arXiv preprint arXiv:2312.07533*, 2023.

[41] Z. Lin, C. Liu, R. Zhang, P. Gao, L. Qiu, H. Xiao, H. Qiu, C. Lin, W. Shao, K. Chen, et al. Sphinx: The joint mixing of weights, tasks, and visual embeddings for multi-modal large language models. *arXiv preprint arXiv:2311.07575*, 2023.

[42] F. Liu, F. Piccinno, S. Krichene, C. Pang, K. Lee, M. Joshi, Y. Altun, N. Collier, and J. M. Eisenschlos. Matcha: Enhancing visual language pretraining with math reasoning and chart derendering. *arXiv preprint arXiv:2212.09662*, 2022.

[43] H. Liu, C. Li, Y. Li, B. Li, Y. Zhang, S. Shen, and Y. J. Lee. Llava-next: Improved reasoning, ocr, and world knowledge, January 2024. URL <https://llava-vl.github.io/blog/2024-01-30-llava-next/>.

[44] H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. *Advances in neural information processing systems*, 36, 2024.

[45] Y. Liu, G. Zhu, B. Zhu, Q. Song, G. Ge, H. Chen, G. Qiao, R. Peng, L. Wu, and J. Wang. Taisu: A 166m large-scale high-quality dataset for chinese vision-language pre-training. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 16705–16717. Curran Associates, Inc., 2022. URL <https://proceedings.neurips.cc/paper_files/paper/2022/file/6a386d703b50f1cf1f61ab02a15967bb-Paper-Datasets_and_Benchmarks.pdf>.

[46] Y. Liu, H. Duan, Y. Zhang, B. Li, S. Zhang, W. Zhao, Y. Yuan, J. Wang, C. He, Z. Liu, et al. Mmbench: Is your multi-modal model an all-around player? *arXiv preprint arXiv:2307.06281*, 2023.

[47] Y. Liu, Z. Li, H. Li, W. Yu, M. Huang, D. Peng, M. Liu, M. Chen, C. Li, L. Jin, et al. On the hidden mystery of ocr in large multimodal models. *arXiv preprint arXiv:2305.07895*, 2023.

[48] S. Long, S. Qin, D. Panteleev, A. Bissacco, Y. Fujii, and M. Raptis. Towards end-to-end unified scene text detection and layout analysis. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2022.

[49] P. Lu, L. Qiu, J. Chen, T. Xia, Y. Zhao, W. Zhang, Z. Yu, X. Liang, and S.-C. Zhu. Iconqa: A new benchmark for abstract diagram understanding and visual language reasoning. *arXiv preprint arXiv:2110.13214*, 2021.

[50] P. Lu, S. Mishra, T. Xia, L. Qiu, K.-W. Chang, S.-C. Zhu, O. Tafjord, P. Clark, and A. Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. In *The 36th Conference on Neural Information Processing Systems (NeurIPS)*, 2022.

[51] P. Lu, S. Mishra, T. Xia, L. Qiu, K.-W. Chang, S.-C. Zhu, O. Tafjord, P. Clark, and A. Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. *Advances in Neural Information Processing Systems*, 35: 2507–2521, 2022.

[52] P. Lu, H. Bansal, T. Xia, J. Liu, C. Li, H. Hajishirzi, H. Cheng, K.-W. Chang, M. Galley, and J. Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. *arXiv preprint arXiv:2310.02255*, 2023.

[53] J. Mao, J. Huang, A. Toshev, O. Camburu, A. L. Yuille, and K. Murphy. Generation and comprehension of unambiguous object descriptions. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 11–20, 2016.

[54] A. Masry, P. Kavehzadeh, X. L. Do, E. Hoque, and S. Joty. Unichart: A universal vision-language pretrained model for chart comprehension and reasoning. *arXiv preprint arXiv:2305.14761*, 2023.

[55] D. Narayanan, M. Shoeybi, J. Casper, P. LeGresley, M. Patwary, V. Korthikanti, D. Vainbrand, P. Kashinkunti, J. Bernauer, B. Catanzaro, et al. Efficient large-scale language model training on gpu clusters using megatron-lm. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis*, pages 1–15, 2021.

[56] N. Nayef, F. Yin, I. Bizid, H. Choi, Y. Feng, D. Karatzas, Z. Luo, U. Pal, C. Rigaud, J. Chazalon, et al. Icdar2017 robust reading challenge on multi-lingual scene text detection and script identification-rrc-mlt. In *2017 14th IAPR international conference on document analysis and recognition (ICDAR)*, volume 1, pages 1454–1459. IEEE, 2017.

[57] OpenAI. Chatgpt: Optimizing language models for dialogue. . URL <https://openai.com/blog/chatgpt>.

[58] OpenAI. technical report. *arXiv*, 2023.

[59] R. OpenAI. Gpt-4v(ision) system card. .

[60] J. A. Rodriguez, D. Vazquez, I. Laradji, M. Pedersoli, and P. Rodriguez. Ocr-vqgan: Taming text-within-image generation. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pages 3689–3698, 2023.

[61] R. Schaeffer, B. Miranda, and S. Koyejo. Are emergent abilities of large language models a mirage? *Advances in Neural Information Processing Systems*, 36, 2024.

[62] N. Shazeer. Glu variants improve transformer. *arXiv preprint arXiv:2002.05202*, 2020.

[63] B. Shi, C. Yao, M. Liao, M. Yang, P. Xu, L. Cui, S. Belongie, S. Lu, and X. Bai. Icdar2017 competition on reading chinese text in the wild (rctw-17). In *2017 14th iapr international conference on document analysis and recognition (ICDAR)*, volume 1, pages 1429–1434. IEEE, 2017.

[64] M. Shoeybi, M. Patwary, R. Puri, P. LeGresley, J. Casper, and B. Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. *arXiv preprint arXiv:1909.08053*, 2019.

[65] A. Singh, G. Pang, M. Toh, J. Huang, W. Galuba, and T. Hassner. Textocr: Towards large-scale end-to-end reasoning for arbitrary-shaped scene text. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 8802–8812, 2021.

[66] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu. Roformer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 568: 127063, 2024.

[67] Q. Sun, Q. Yu, Y. Cui, F. Zhang, X. Zhang, Y. Wang, H. Gao, J. Liu, T. Huang, and X. Wang. Generative pretraining in multimodality. *arXiv preprint arXiv:2307.05222*, 2023.

[68] Y. Sun, Z. Ni, C.-K. Chng, Y. Liu, C. Luo, C. C. Ng, J. Han, E. Ding, J. Liu, D. Karatzas, et al. Icdar 2019 competition on large-scale street view text with partial labeling-rrc-lsvt. In *2019 International Conference on Document Analysis and Recognition (ICDAR)*, pages 1557–1562. IEEE, 2019.

[69] G. Team, R. Anil, S. Borgeaud, Y. Wu, J.-B. Alayrac, J. Yu, R. Soricut, J. Schalkwyk, A. M. Dai, A. Hauth, et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023.

[70] S. Tong, Z. Liu, Y. Zhai, Y. Ma, Y. LeCun, and S. Xie. Eyes wide shut? exploring the visual shortcomings of multimodal llms. *arXiv preprint arXiv:2401.06209*, 2024.

[71] H. Touvron, T. Lavril, G. Izacard, X. Martinet, M.-A. Lachaux, T. Lacroix, B. Rozière, N. Goyal, E. Hambro, F. Azhar, et al. : Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023.

[72] H. Touvron, L. Martin, K. Stone, P. Albert, A. Almahairi, Y. Babaei, N. Bashlykov, S. Batra, P. Bhargava, S. Bhosale, D. Bikel, L. Blecher, C. Canton-Ferrer, M. Chen, G. Cucurull, D. Esiobu, J. Fernandes, J. Fu, W. Fu, B. Fuller, C. Gao, V. Goswami, N. Goyal, A. Hartshorn, S. Hosseini, R. Hou, H. Inan, M. Kardas, V. Kerkez, M. Khabsa, I. Kloumann, A. Korenev, P. S. Koura, M. Lachaux, T. Lavril, J. Lee, D. Liskovich, Y. Lu, Y. Mao, X. Martinet, T. Mihaylov, P. Mishra, I. Molybog, Y. Nie, A. Poulton, J. Reizenstein, R. Rungta, K. Saladi, A. Schelten, R. Silva, E. M. Smith, R. Subramanian, X. E. Tan, B. Tang, R. Taylor, A. Williams, J. X. Kuan, P. Xu, Z. Yan, I. Zarov, Y. Zhang, A. Fan, M. Kambadur, S. Narang, A. Rodriguez, R. Stojnic, S. Edunov, and T. Scialom. Llama 2: Open foundation and fine-tuned chat models. *CoRR*, abs/2307.09288, 2023. . URL <https://doi.org/10.48550/arXiv.2307.09288>.

[73] A. Veit, T. Matera, L. Neumann, J. Matas, and S. Belongie. Coco-text: Dataset and benchmark for text detection and recognition in natural images. *arXiv preprint arXiv:1601.07140*, 2016.

[74] B. Wang, G. Li, X. Zhou, Z. Chen, T. Grossman, and Y. Li. Screen2words: Automatic mobile ui summarization with multimodal learning. In *The 34th Annual ACM Symposium on User Interface Software and Technology*, pages 498–510, 2021.

[75] J. Wang, L. Meng, Z. Weng, B. He, Z. Wu, and Y.-G. Jiang. To see is to believe: Prompting gpt-4v for better visual instruction tuning. *arXiv preprint arXiv:2311.07574*, 2023.

[76] W. Wang, Q. Lv, W. Yu, W. Hong, J. Qi, Y. Wang, J. Ji, Z. Yang, L. Zhao, X. Song, et al. Cogvlm: Visual expert for pretrained language models. *arXiv preprint arXiv:2311.03079*, 2023.

[77] H. Wei, L. Kong, J. Chen, L. Zhao, Z. Ge, J. Yang, J. Sun, C. Han, and X. Zhang. Vary: Scaling up the vision vocabulary for large vision-language models. *arXiv preprint arXiv:2312.06109*, 2023.

[78] Y. Yang, A. Panagopoulou, Q. Lyu, L. Zhang, M. Yatskar, and C. Callison-Burch. Visual goal-step inference using wikihow. *arXiv preprint arXiv:2104.05845*, 2021.

[79] J. Ye, A. Hu, H. Xu, Q. Ye, M. Yan, G. Xu, C. Li, J. Tian, Q. Qian, J. Zhang, et al. Ureader: Universal ocr-free visually-situated language understanding with multimodal large language model. *arXiv preprint arXiv:2310.05126*, 2023.

[80] Q. Yu, Q. Sun, X. Zhang, Y. Cui, F. Zhang, Y. Cao, X. Wang, and J. Liu. Capsfusion: Rethinking image-text data at scale. *arXiv preprint arXiv:2310.20550*, 2023.

[81] W. Yu, Z. Yang, L. Li, J. Wang, K. Lin, Z. Liu, X. Wang, and L. Wang. Mm-vet: Evaluating large multimodal models for integrated capabilities. *arXiv preprint arXiv:2308.02490*, 2023.

[82] X. Yue, Y. Ni, K. Zhang, T. Zheng, R. Liu, G. Zhang, S. Stevens, D. Jiang, W. Ren, Y. Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. *arXiv preprint arXiv:2311.16502*, 2023.

[83] R. Zellers, A. Holtzman, Y. Bisk, A. Farhadi, and Y. Choi. : Can a machine really finish your sentence? In A. Korhonen, D. R. Traum, and L. Màrquez, editors, *Proceedings of the 57th Conference of the Association for Computational Linguistics, ACL 2019, Florence, Italy, July 28- August 2, 2019, Volume 1: Long Papers*, pages 4791–4800. Association for Computational Linguistics, 2019. . URL <https://doi.org/10.18653/v1/p19-1472>.

[84] B. Zhang and R. Sennrich. Root mean square layer normalization. *Advances in Neural Information Processing Systems*, 32, 2019.

[85] G. Zhang, X. Du, B. Chen, Y. Liang, T. Luo, T. Zheng, K. Zhu, Y. Cheng, C. Xu, S. Guo, et al. Cmmmu: A chinese massive multi-discipline multimodal understanding benchmark. *arXiv preprint arXiv:2401.11944*, 2024.

[86] R. Zhang, Y. Zhou, Q. Jiang, Q. Song, N. Li, K. Zhou, L. Wang, D. Wang, M. Liao, M. Yang, et al. Icdar 2019 robust reading challenge on reading chinese text on signboard. In *2019 international conference on document analysis and recognition (ICDAR)*, pages 1577–1581. IEEE, 2019.

[87] Y. Zhang, L. Gueguen, I. Zharkov, P. Zhang, K. Seifert, and B. Kadlec. Uber-text: A large-scale dataset for optical character recognition from street-level imagery. In *SUNw: Scene Understanding Workshop - CVPR 2017*, Hawaii, U.S.A., 2017. URL <http://sunw.csail.mit.edu/abstract/uberText.pdf>.

[88] L. Zheng, W.-L. Chiang, Y. Sheng, S. Zhuang, Z. Wu, Y. Zhuang, Z. Lin, Z. Li, D. Li, E. Xing, et al. Judging llm-as-a-judge with mt-bench and chatbot arena. *Advances in Neural Information Processing Systems*, 36, 2024.

[89] W. Zhong, R. Cui, Y. Guo, Y. Liang, S. Lu, Y. Wang, A. Saied, W. Chen, and N. Duan. : A human-centric benchmark for evaluating foundation models. *CoRR*, abs/2304.06364, 2023. . URL <https://doi.org/10.48550/arXiv.2304.06364>.

[90] W. Zhu, J. Hessel, A. Awadalla, S. Y. Gadre, J. Dodge, A. Fang, Y. Yu, L. Schmidt, W. Y. Wang, and Y. Choi. Multimodal c4: An open, billion-scale corpus of images interleaved with text. *Advances in Neural Information Processing Systems*, 36, 2024.

# A Appendix

![](images/12beed9c151feb524dd57d6df81a58f3fc01e01140b382d708c5b2f0219f874b.webp)

Figure 11: Visualization results. DeepSeek-VL can understand children’s programming diagrams from the real world and provide detailed and organized explanations.

![](images/e621780443dcc2525e6a6aea4332cb34f7713abff5d861f4793bbb8d70e7cd9d.webp)

Figure 12: Visualization results. DeepSeek-VL has strong understanding capabilities for code and charts in the real world.

![](images/76b09eebe0c39987fa63e6e3895cada15332c41c9c345e1af3c3079b18d46654.webp)

Figure 13: Visualization results. DeepSeek-VL possesses extensive knowledge of the real world.

![](images/b3f35da29f9c6a7598ac3d5ed90e8bf0e7bee8430315310ded02639945a51875.webp)

Figure 14: Visualization results. DeepSeek-VL is capable of accurately reading the contents of real-world tables.
