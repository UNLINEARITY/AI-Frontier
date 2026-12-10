---
id: google:pali-technical-report
title: PaLI: A Jointly-Scaled Multilingual Language-Image Model
source_url: https://arxiv.org/abs/2209.06794
source_sha256: 1dcbf47c44eb2f1852bdeb23a696c7d38ff1f7fdf283c4fae2f754abd20fa1db
ocr_sha256: 1a51c1657a4c764a04cf0c9192e86c109defc7377a872419d5591063129aaaba
---

# PALI: A JOINTLY-SCALED MULTILINGUAL LANGUAGE-IMAGE MODEL

Xi Chen, Xiao Wang, Soravit Changpinyo, AJ Piergiovanni, Piotr Padlewski Daniel Salz, Sebastian Goodman, Adam Grycner, Basil Mustafa, Lucas Beyer Alexander Kolesnikov, Joan Puigcerver, Nan Ding, Keran Rong, Hassan Akbari Gaurav Mishra, Linting Xue, Ashish Thapliyal, James Bradbury, Weicheng Kuo Mojtaba Seyedhosseini, Chao Jia, Burcu Karagol Ayan, Carlos Riquelme Andreas Steiner, Anelia Angelova, Xiaohua Zhai, Neil Houlsby, Radu Soricut Google Research\*

## ABSTRACT

Effective scaling and a flexible task interface enable large language models to excel at many tasks. We present PaLI (Pathways Language and Image model), a model that extends this approach to the joint modeling of language and vision. PaLI generates text based on visual and textual inputs, and with this interface performs many vision, language, and multimodal tasks, in many languages. To train PaLI, we make use of large pre-trained encoder-decoder language models and Vision Transformers (ViTs). This allows us to capitalize on their existing capabilities and leverage the substantial cost of training them. We find that joint scaling of the vision and language components is important. Since existing Transformers for language are much larger than their vision counterparts, we train a large, 4-billion parameter ViT (ViT-e) to quantify the benefits from even larger-capacity vision models. To train PaLI, we create a large multilingual mix of pre-training tasks, based on a new image-text training set containing 10B images and texts in over 100 languages. PaLI achieves state-of-the-art in multiple vision and language tasks (such as captioning, visual question-answering, scene-text understanding), while retaining a simple, modular, and scalable design.

## 1 INTRODUCTION

Increasing neural network capacity has been a successful trend in the modeling of language and vision tasks. On the language side, models such as T5 (Raffel et al., 2020), GPT-3 (Brown et al., 2020), Megatron-Turing (Shoeybi et al., 2019), GLaM (Du et al., 2022), Chinchilla (Hoffmann et al., 2022), and PaLM (Chowdhery et al., 2022) have shown significant advantages from training large Transformers on large amounts text data. On the vision side, CNNs (Mahajan et al., 2018; Huang et al., 2019; Kolesnikov et al., 2020), Vision Transformers (Dosovitskiy et al., 2021), and other models (Tolstikhin et al., 2021; Riquelme et al., 2021) have seen similar benefits from scale (Zhai et al., 2022a), albeit to a lesser extent than in language. Language-and-vision modeling has followed a similar trend, e.g., SimVLM (Wang et al., 2021), Florence (Yuan et al., 2021), CoCa (Yu et al., 2022), GIT (Wang et al., 2022a), BEiT-3 (Wang et al., 2022c), and Flamingo (Alayrac et al., 2022).

We introduce PaLI, a model that performs image-only, language-only, and image+language tasks across many languages, using a single “image-and-text to text” interface. A key characteristic of PaLI is a more balanced parameter share between the language and vision components, with more capacity to the vision backbone yielding large gains in performance. Another key ingredient to PaLI is the reuse of large unimodal backbones for language and vision modeling, in order to transfer existing capabilities and reduce training cost. On the language side, we reuse the 13B-parameter model mT5-XXL (Xue et al., 2021), which already packages language understanding and generation capabilities. We show that these capabilities are maintained and extended into a multimodal setting. On the vision side, in addition to reusing the 2B-parameter ViT-G model (Zhai et al., 2022a), we train a 4B-parameter model, which we call ViT-e (“enormous”). ViT-e achieves good performance on image-only tasks, such as 90.9% ImageNet fine-tuning, and 84.9% on ObjectNet (Barbu et al., 2019).

We find benefits from jointly scaling both the vision and the language components, with vision providing a better return on investment (accuracy improvement per parameter/FLOP). As a result, the capacity of our largest PaLI model, PaLI-17B, is distributed relatively equitably between the two modalities, with the ViT-e component accounting for about 25% of the total parameter count. This is not always the case for prior work in large-capacity vision and language modeling (Wang et al., 2022a; Alayrac et al., 2022), due to the prior scale mismatch between vision and language backbones. We enable knowledge-sharing between multiple image and/or language tasks by casting them into a generalized VQA-like task. We frame all tasks using an “image+query to answer” modeling interface, in which both the query and answer are expressed as text tokens. This allows PaLI to capitalize on transfer learning across tasks, and enhance language-and-image understanding capabilities in a wide range of vision and language problems: image captioning, visual question-answering, scene-text understanding, and others (Figure 1).

To train PaLI-17B, we build a new high-volume image-and-language dataset WebLI, which consists of 10 billion images and tens of billions of image-text pairs. Importantly, the WebLI dataset contains text in over 100 languages. By training the model to perform multimodal tasks in many languages, we greatly increase the task diversity, and test the model's ability to effectively scale both across tasks and across languages. As a reference for future usage, we provide a data card to report information about the WebLI and its construction.

PaLI-17B achieves state-of-the-art (SOTA) results on multiple benchmarks, outperforming some strong models. Specifically, PaLI outperforms recent and concurrent models on the long-standing COCO Captioning benchmark (Chen et al., 2015), with 149.1 CIDEr score on the Karpathy split (Karpathy & Fei-Fei, 2015). PaLI also achieves a new SOTA of 84.3% on VQAv2 (Goyal et al., 2017) while using an open-vocabulary text generative setting that is similar to Flamingo (Alayrac et al., 2022). This result outperforms even models evaluated in a fixed-vocabulary classification setting, e.g. CoCa (Yu et al., 2022), SimVLM (Wang et al., 2021), BEiT-3 (Wang et al., 2022c). Last but not least, our work provides a scaling roadmap for future multimodal models. Our results support the conclusion that scaling the components of each modality yields better performance compared to more skewed alternatives. Model scaling is also important for language-image understanding in multiple languages. In summary, our contributions are the following:

\- We design a simple, modularized and scalable sequence-to-sequence learning architecture that can be efficiently trained by reusing existing Transformer-based unimodal checkpoints.

\- We perform joint scaling on both the language and vision components for a wide range of parameters, and show no saturation of performance on both components for the largest model size we consider, PaLI-17B. More importantly, we show that multimodal performance greatly benefits from scaling the vision component beyond the previous-largest ViT, which provides a scaling roadmap for future vision & language models.

\- We empirically validate that a mixture-of-objectives benefits the performance of large vision & language models.

\- We scale up pre-training data to include over 100 languages, and train a large-capacity multilingual multimodal model. We show that a properly-scaled model can handle well a large number of languages, while still achieving SOTA performance on English-only tasks.

## 2 RELATED WORK

Pre-trained models have proven effective in both vision (Dosovitskiy et al., 2021; Zhai et al., 2022a) and language (Raffel et al., 2020; Brown et al., 2020) tasks. Image-text pre-training has also become the default approach to tackle V&L tasks (Tan & Bansal, 2019; Chen et al., 2020; Zhang et al., 2021; Cho et al., 2021; Hu et al., 2022). While benefiting from the text representation and generation capabilities of the Transformer architecture, some of these vision-language models rely on external systems (such as Fast(er) R-CNN (Ren et al., 2015)) to provide detected object names and the related precomputed dense features. Such reliance limited the capability to scale up the model and performance. With the introduction of Vision Transformers (Dosovitskiy et al., 2021), vision and language modalities can be jointly modeled by transformers in a more scalable fashion (Yuan et al., 2021; Yu et al., 2022; Wang et al., 2022a; Alayrac et al., 2022).

One approach for image-text pre-training is contrastive learning (Radford et al., 2021; Jia et al., 2021). Zhai et al. (2022b) show that with a pre-trained and locked vision model, one needs to train only a paired text encoder model to get good language embeddings. Yuan et al. (2021) extend contrastively pre-trained models to more downstream tasks with task-specific adaptations. Beside image and language, MERLOT (Zellers et al., 2021) has found success in video understanding and reasoning through video-language pretraining. Another approach is to train vision-language models to generate text autoregressively (Donahue et al., 2015; Vinyals et al., 2015). This approach has the advantage of a unified formulation of vision-language tasks as a text generation problem (Cho et al., 2021; Wang et al., 2022b; Piergiovanni et al., 2022b). In Cho et al. (2021), the vision-language model is trained to recover masked text. SimVLM (Wang et al., 2021) propose an image-language pre-training approach leveraging a prefix language modeling objective. The unified framework OFA (Wang et al., 2022b) extends the generation capability to include text to image generation. Concurrent with our work, Unified-IO (Lu et al., 2022) further scaled up the number of objectives and tasks and demonstrated decent performance across the board through only multi-task pre-training without task-specific fine-tuning.

Recent works explore joint vision and language modeling with increased model capacity. CoCa (Yu et al., 2022) pre-trains a 2.1B image-text encoder-decoder model jointly with contrastive loss and generative loss. GIT (Wang et al., 2022a) trains a model consisting of a single image encoder and a text decoder with a captioning (generative) loss, where the image encoder is pre-trained with contrastive loss. In their latest version, GIT2, the model size is scaled up to 5.1B, with the majority of parameters on the vision side (4.8B). BEiT-3 (Wang et al., 2022c) presents an architecture with vision, language, and vision-language experts, operating with a shared multi-head self-attention followed by a switch for “expert” modules, resulting in a 1.9B model trained from scratch on a variety of public image, text and image-text datasets. Flamingo (Alayrac et al., 2022) is built upon a 70B language model (Hoffmann et al., 2022) as a decoder-only model whose majority of parameters are frozen in order to preserve language-generation capabilities, along with a 435M vision encoder.

Vision-language pre-training also benefits from automatically mined and filtered large-scale datasets such as Conceptual Captions (CC3M) and CC12M (Sharma et al., 2018; Changpinyo et al., 2021), with 3 and 12 million image-text pairs, respectively. With more relaxed filtering, LEMON (Hu et al., 2022) collected a larger dataset with 200M examples, which is further expanded to 800M examples in GIT (Wang et al., 2022a). For better scaling the model, larger, noisier datasets such as the ALIGN dataset (1.8B) (Jia et al., 2021) have been constructed, which has benefited SimVLM (Wang et al., 2021) and CoCa (Yu et al., 2022). While these image-text datasets have fueled the foundational V&L models with state-of-the-art performance, they are English-only, and there has been limited attempts to create datasets not English-centric and unlock the multilingual capability of these models.

## 3 THE PALI MODEL

### 3.1 ARCHITECTURE

With PaLI, we aim to perform both unimodal (language, vision) and multimodal (language and vision) tasks. Typically, many of these tasks are best handled by different models. For instance, image classification, and many formulations of VQA, require predicting elements from a fixed set, while language-only tasks and image captioning require open-vocabulary text generation. Similar to the recent work OFA (Wang et al., 2022b) and a concurrent work (Lu et al., 2022), we resolve this by using a sufficiently general interface for all tasks considered: the model accepts as input an image and text string, and generates text as output. The same interface is used both during pre-training and fine-tuning. Since all tasks are performed with the same model, i.e. we have no tasks-specific parameters or “heads”, we use text-based prompts to indicate to the model which task to perform.

Figure 1 shows a high-level schematic of the model architecture. At its core, PaLI has a text encoder-decoder Transformer (Vaswani et al., 2017). To include vision as input, the text encoder is fed with a sequence of visual “tokens”: output patch features of a Vision Transformer which takes as input an image. No pooling is applied to the output of the Vision Transformer before passing the visual tokens to the encoder-decoder model via cross-attention. We reuse previously trained unimodal checkpoints.

![](images/9c834e0ba390e625b81e72cab505d61a8c30372c2af3f992b595d0ec63177a6e.webp)  
Figure 1: The PaLI main architecture is simple and scalable. It uses an encoder-decoder Transformer model, with a large-capacity ViT component for image processing.

For the text encoder-decoder, we reuse pre-trained mT5 (Xue et al., 2021) models, while for the image encoder, we reuse large vanilla ViT models (Dosovitskiy et al., 2021; Zhai et al., 2022a).

The visual component We introduce and train the largest vanilla ViT architecture to date, named ViT-e. ViT-e has the same architecture and uses the same training recipe as the 1.8B parameter ViT-G model (Zhai et al., 2022a), while scaling to 4B parameters. The only other difference is that we apply learning rate cool-down twice, once with and once without inception crop augmentation, and average (“soup”) the weights of the two models as in Wortsman et al. (2022). While the scaling laws have been studied in both the vision domain and the language domain, scaling behaviour is less explored in combined vision and language models. Scaling up vision backbones leads to saturating gains on classification tasks such as ImageNet (Zhai et al., 2022a). We further confirm this, observing that ViT-e is only marginally better than ViT-G on ImageNet (Table 17). However, we observe substantial performance improvements from ViT-e on vision-language tasks in PaLI (Section 4). For example, ViT-e yields almost three additional CIDEr points over ViT-G on the COCO captioning task. This hints towards future headroom for vision-language tasks with even larger ViT backbones.

The language component We adopt the mT5 (Xue et al., 2021) backbone as our language component. We experiment using the pre-trained mT5-Large (1B parameters) and mT5-XXL (13B parameters), from which we initialize the language encoder-decoder of PaLI. We train on a mix of many tasks, including pure language understanding tasks (Section A.2). This helps avoid catastrophic forgetting of the mT5's language understanding and generation abilities. As a result, PaLI-17B continues to achieve similar levels of language-understanding accuracy on both the English benchmarks (Wang et al., 2019a) and across languages measured by the XTREME benchmark (Hu et al., 2020) (Section 4).

The overall model Three model sizes are considered (Table 7): 1) PaLI-3B, where the language component is initialized from mT5-Large (Xue et al., 2021) (1B parameters), and the vision component is ViT-G (Zhai et al., 2022a) (1.8B parameters). 2) PaLI-15B, where the language component is initialized from mT5-XXL (Xue et al., 2021) (13B parameters), and the vision component is ViT-G (1.8B parameters). 3) PaLI-17B, where the language model is initialized from mT5-XXL, and the vision component is the newly-trained ViT-e model (4B parameters).

### 3.2 DATA

WebLI Dataset Scaling studies for deep learning show that larger models require larger datasets to train effectively (Hoffmann et al., 2022; Kaplan et al., 2020; Zhai et al., 2022a). To unlock the potential of multilingual image-language pre-training, we introduce WebLI, a multilingual image-language dataset built from images and texts available on the public web. WebLI scales up the image language data collection from English-only datasets to 109 languages, which enables us to pre-train PaLI multilingually, and perform downstream tasks across many languages. The data collection process is similar to those reported in (Jia et al., 2021; Zhai et al., 2022b). Due to the abundance of multilingual content on the internet, the collection process for the WebLI dataset can be scaled to cover 10 billion images and 12 billion alt-texts. In addition to annotation with web text, we use publicly available automatic service to extract OCR annotations on all images, resulting in 29 billion image-OCR pairs. To balance quality and retain scale, we filter the dataset to the highest quality subset retaining only the top 10% scoring of the original WebLI image-text pairs (about 1B examples), which we use to train PaLI. Examples and statistics for the WebLI corpus and a complete datasheet (Pushkarna et al., 2022) are shown in Appendix B (Figure 4) and G.

Training mixture To accommodate diverse tasks in the image-language space, we train PaLI using a mixture of eight pre-training tasks. This mixture is designed to span a range of general capabilities useful for downstream tasks. Span corruption on text-only data uses the same technique described by Xue et al. (2021) on text-only examples. Split-captioning on WebLI alt-text data is inspired by the pre-training objective of Wang et al. (2021), and works by splitting each alt-text string randomly into two parts, $\langle cap_{1}\rangle$ and $\langle cap_{2}\rangle$, used for input and target, respectively. Captioning on CC3M-35L with the alt-text string in language $\langle lang\rangle$ as the target, based on the Conceptual Captions (Sharma et al., 2018) training data and machine translated alt-texts. OCR on WebLI OCR-text data uses the concatenation of the annotated OCR texts in language $\langle lang\rangle$ (Kil et al., 2022) produced by publicly available automatic service for the input image. English and Cross-Lingual VQA is VQ²A-CC3M (Changpinyo et al., 2022a), translated in the same way as CC3M-35L. Note that we use English answers in all instances here, as the English-native answers for VQA are often short and too prone to errors to perform out-of-context automatic translation. English and Cross-Lingual visual question generation (VQG) is also based on native and translated VQ²A-CC3M-35L VQA triplets. Similarly, we use only English answers here. English-only Object-Aware (OA) VQA is based on VQA triplets derived from automatically-produced, non-exhaustive object labels, inspired by Piergiovanni et al. (2022a). The QA pairs include listing all the objects in the image and whether a subset of objects are in the image. To create these examples, we require object-level annotations, for which we use Open Images (Kuznetsova et al., 2020). Object detection is a generative object-detection task inspired by Chen et al. (2021; 2022).

We specify each task using a training data source and a template-based prompt, and train the model using a language-model–style teacher forcing (Goodfellow et al., 2016) with a standard softmax cross-entropy loss. The coefficients for the training mixture are empirically determined, with 1.6B total examples in the mixture (Appendix A.2). The whole mixture is slightly smaller and designed to be cleaner than the datasets used in SimVLM (1.8B), CoCa (1.8B), and Flamingo (2.3B). However, unlike the aforementioned datasets, examples in our 1.6B dataset follow a long-tailed distribution over the 100+ languages covered. To prevent leakage between the pre-training examples and the downstream benchmarks. WebLI has undergone near de-duplication (Jia et al., 2021) of the images against the train, validation, and test splits of 68 common vision/vision-language datasets. For other datasets in the mixture, we performed the same de-duplication against all the downstream tasks.

### 3.3 MODEL TRAINING

All PaLI variants are trained for one epoch over the entire pre-training dataset (1.6B) with $224 \times 224$ image resolution. Only the parameters of the language component are updated, the vision component is frozen, which is beneficial (Sec. 4.6). For the largest model, PaLI-17B, we perform an additional high-res ( $588 \times 588$ ) phase similar to previous works (Radford et al., 2021; Yuan et al., 2021; Yu et al., 2022). This phase is only for 10k steps, covering 10M examples in total, with all the parameters of PaLI updated. More details for training PaLI and the ViT-e backbone are in Appendix A.1.

## 4 EXPERIMENTS

We fine-tune and evaluate PaLI-3B and PaLI-15B checkpoints at $490 \times 490$ resolutions. For PaLI-17B, unless otherwise stated, the checkpoint produced by the two-phase pre-training is fine-tuned and evaluated at $588 \times 588$ resolution. For all the benchmarks, cross-entropy loss is used for fine-tuning.

### 4.1 IMAGE CAPTIONING

We fine-tune on COCO Captions (Chen et al., 2015) on the widely adopted Karpathy split (Karpathy & Fei-Fei, 2015). PaLI outperforms the latest SOTA trained with cross-entropy loss (Wang et al., 2022c), and establishes a new high of CIDEr score (Vedantam et al., 2015) at 149.1 (Table 1) for models without CIDEr-optimization. NoCaps (Agrawal et al., 2019) is an evaluation benchmark for image captioning that has similar style to COCO, but targets many more visual concepts than those included in the COCO. We follow previous works by evaluating NoCaps using a model fine-tuned on COCO. PaLI-17B achieves a 124.4 CIDEr score on test, comparable to the recent result of 124.8 from GIT2 (Wang et al., 2022a). GIT2 achieves 124.2, 125.5, 122.3 on in-domain, near-domain, and out-of-domain splits of the NoCaps test set, respectively. PaLI-17B achieves 121.1,

124.4 and 126.7, respectively. This suggests that for PaLI-17B, the domain transfer from COCO to NoCaps is slightly sub-optimal compared with models pre-trained with English only. Nevertheless, PaLI-17B outperforms all prior models on recognizing and describing long-tail objects outside of COCO's domain. TextCaps (Sidorov et al., 2020) focuses on captioning for images containing text. VizWiz-Cap (Gurari et al., 2020) contains images taken by people who are blind, which also involves scene-text understanding. We fine-tune on TextCaps and VizWiz-Cap using OCR strings generated by publicly available automatic service, similar to the protocol used in (Yang et al., 2021). Further details, including results evaluating PaLI-17B without OCR as input, are provided in Appendix C.5.

Table 1: CIDEr results for image captioning over the English benchmarks COCO Captions (Karpathy split), NoCaps, TextCaps, and VizWiz-Cap.

<table><tr><td rowspan="2">Model</td><td>COCO</td><td colspan="2">NoCaps</td><td colspan="2">TextCaps</td><td colspan="2">VizWiz-Cap</td></tr><tr><td>Karpathy-test</td><td>val</td><td>test</td><td>val</td><td>test</td><td>test-dev</td><td>test-std</td></tr><tr><td>LEMON (0.7B)</td><td>139.1</td><td>117.3</td><td>114.3</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>SimVLM</td><td>143.3</td><td>112.2</td><td>110.3</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CoCa (2.1B)</td><td>143.6</td><td>122.4</td><td>120.6</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>GIT (0.7B)</td><td>144.8</td><td>125.5</td><td>123.4</td><td>143.7</td><td>138.2</td><td>113.1</td><td>114.4</td></tr><tr><td>GIT2 (5.1B)</td><td>145.0</td><td>126.9</td><td>124.8</td><td>148.6</td><td>145.0</td><td>119.4</td><td>120.8</td></tr><tr><td>OFA (0.9B)</td><td>145.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Flamingo (80B)</td><td>138.1</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>BEiT-3 (1.9B)</td><td>147.6</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaLI-3B</td><td>145.4</td><td>121.1</td><td>-</td><td>143.6</td><td>-</td><td>117.2</td><td>-</td></tr><tr><td>PaLI-15B</td><td>146.2</td><td>121.2</td><td>-</td><td>150.1</td><td>-</td><td>121.7</td><td>-</td></tr><tr><td>PaLI-17B</td><td>149.1</td><td>127.0</td><td>124.4</td><td>160.0</td><td>160.4</td><td>123.0</td><td>124.7</td></tr></table>

Multilingual captioning on Crossmodal-3600 Following Thapliyal et al. (2022), we fine-tune PaLI models on COCO-35L, which is COCO captions translated into 35 languages similar to CC3M-35L, before evaluating on Crossmodal-3600. We used the checkpoints pre-trained at $224 \times 224$ resolution and fine-tuned on COCO-35L at the same resolution. We normalize the unicode, tokenize, and remove all punctuation before calculating CIDEr scores. For languages without word boundaries such as Chinese, Japanese, Korean and Thai, a neural model is used for segmenting the text. To illustrate the range of improvements over a variety of language families with different scripts and different resources, we use seven languages in Table 2 to show their exact CIDEr scores, in addition to the 35-language average score. PaLI outperforms previous SOTA by large margins. Note that due to different linguistic structures, the variance of CIDEr scores across different languages does not indicate lower quality of prediction on certain languages. In Appendix C.2, we back-translate the non-English predictions to English, and demonstrated that the capability of PaLI on both English and other languages is rather consistent.

Table 2: CIDEr scores on image captioning for the Crossmodal-3600 benchmark for seven diverse languages (English, French, Hindi, Hebrew, Romanian, Thai, and Chinese), as well as the average of the 35 languages covered by the benchmark.

<table><tr><td>Model</td><td>en</td><td>fr</td><td>hi</td><td>iw</td><td>ro</td><td>th</td><td>zh</td><td>35-lang avg.</td></tr><tr><td>Thapliyal et al. (2022) (0.8B)</td><td>57.6</td><td>40.9</td><td>20.6</td><td>16.1</td><td>13.9</td><td>35.5</td><td>19.8</td><td>28.9</td></tr><tr><td>PaLI-3B</td><td>92.8</td><td>68.6</td><td>30.3</td><td>39.2</td><td>30.3</td><td>65.9</td><td>32.2</td><td>47.0</td></tr><tr><td>PaLI-17B</td><td>98.1</td><td>75.5</td><td>31.3</td><td>46.8</td><td>35.8</td><td>72.1</td><td>36.5</td><td>53.6</td></tr></table>

### 4.2 VISUAL QUESTION ANSWERING

All the VQA fine-tuning experiments in this paper are performed in the open-vocabulary setting using the 250k mT5 (Xue et al., 2021) vocabulary (Table 3). Most prior works, e.g. SimVLM (Wang et al., 2021), CoCa (Yu et al., 2022) and BEiT-3 (Wang et al., 2022c), use the VQA-as-classification setting, where the best answer among a predefined set (usually of size 3k) needs to be selected. Note that the VQA-as-open-generation setting is challenging because: (1) The generated text is directly compared to the desired answer and only an exact match is counted as accurate. (2) The PaLI vocabulary covers 100+ languages and is significantly larger than both those used in the classification setting, and those used by previous single-language open-generation models (Alayrac et al., 2022; Wang et al., 2022a).

Table 3: VQA Accuracy results on VQAv2, OKVQA, TextVQA, VizWiz-QA, and ANLS result on ST-VQA. PaLI models are evaluated in the open-vocabulary generation setting, and still outperform previous models that use closed-vocabulary classification (SimVLM, CoCa, BEiT-3, OFA). The result on OKVQA by Flamingo (with “\*”) is obtained in a 32-shot learning setup. Mia (Qiao et al., 2021) (with “†”) is the winning model of TextVQA Challenge 2021, based on fine-tuning T5-XL (Raffel et al., 2020). Numbers shown in gray are from models using closed-vocabulary classification.

<table><tr><td rowspan="2">Method</td><td colspan="2">VQAv2</td><td>OKVQA</td><td colspan="2">TextVQA</td><td colspan="2">VizWiz-QA</td><td colspan="2">ST-VQA</td></tr><tr><td>test-dev</td><td>test-std</td><td>val</td><td>val</td><td>test</td><td>test-dev</td><td>test</td><td>val</td><td>test</td></tr><tr><td>SimVLM</td><td>80.03</td><td>80.34</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CoCa (2.1B)</td><td>82.3</td><td>82.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>GIT (0.7B)</td><td>78.56</td><td>78.81</td><td>-</td><td>59.93</td><td>59.75</td><td>68.0</td><td>67.5</td><td>69.1</td><td>69.6</td></tr><tr><td>GIT2 (5.1B)</td><td>81.74</td><td>81.92</td><td>-</td><td>68.38</td><td>67.27</td><td>70.97</td><td>70.1</td><td>75.1</td><td>75.8</td></tr><tr><td>OFA (0.9B)</td><td>82.0</td><td>82.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Flamingo (80B)</td><td>82.0</td><td>82.1</td><td>57.8*</td><td>57.1</td><td>54.1</td><td>65.7</td><td>65.4</td><td>-</td><td>-</td></tr><tr><td>BEiT-3 (1.9B)</td><td>84.2</td><td>84.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>KAT</td><td>-</td><td>-</td><td>54.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Mia</td><td>-</td><td>-</td><td>-</td><td>-</td><td> $73.67^†$ </td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaLI-3B</td><td>81.4</td><td>-</td><td>52.4</td><td>60.12</td><td>-</td><td>67.5</td><td>-</td><td>67.5</td><td>69.7</td></tr><tr><td>PaLI-15B</td><td>82.9</td><td>-</td><td>56.5</td><td>65.49</td><td>-</td><td>71.1</td><td>-</td><td>73.2</td><td>76.5</td></tr><tr><td>PaLI-17B</td><td>84.3</td><td>84.3</td><td>64.5</td><td>71.81</td><td>73.06</td><td>74.4</td><td>73.3</td><td>77.1</td><td>79.9</td></tr></table>

On VQAv2, PaLI achieves 84.3 accuracy on VQAv2, and outperforms previous SOTA as follows: (1) By +2.2 accuracy points on the open-vocabulary generation setting, compared to Flamingo (Alayrac et al., 2022). (2) By +0.3 accuracy points when compared against the best result on the closed-vocabulary classification setting, BEiT-3 (Wang et al., 2022c). OKVQA requires external knowledge to answer its questions, that is, knowledge not directly present in the image input, and instead needs to be indirectly inferred by the model. PaLI-17B achieves 64.5 accuracy, pushing SOTA for the pretrain-finetune setup higher by 10.1 accuracy points, compared to KAT (Gui et al., 2021) at 54.4 accuracy. The best result for the 32-shot learning setup is from Flamingo (Alayrac et al., 2022) at 57.8 accuracy. The results from Flamingo and PaLI-17B suggest that leveraging external knowledge does not necessarily require specific training, and instead can be achieved with generic large-capacity models trained on large amounts of data. TextVQA (Singh et al., 2019), VizWiz-QA (Gurari et al., 2018) and ST-VQA (Biten et al., 2019) require the ability to perform question answering in the presence of text in the input image. We fine-tune using OCR strings generated by publicly available automatic service, similar to the protocol in TAP (Yang et al., 2021) and Mia (Qiao et al., 2021). Evaluation on TextVQA and VizWiz-QA without OCR as input is provided in Appendix C.5.

Cross-lingual and Multilingual VQA on xGQA and MaXM Both xGQA (Pfeiffer et al., 2022) and MaXM (Changpinyo et al., 2022b) are test-only VQA benchmarks that require multilingual understanding of visual questions. The setting in xGQA is cross-lingual (English-answers only), whereas for MaXM it is multilingual (answer in the same language as the question). We evaluate PaLI-17B pre-trained at 224 image resolution and fine-tuned on the native and translated VQAv2 (Goyal et al., 2017) (the Karpathy train split) in the 13 languages covered by xGQA and MaXM (VQAv2-13L) at 378 resolution. Table 4 shows significant gains on both benchmarks across all languages.

Table 4: Cross-lingual VQA results on xGQA (Pfeiffer et al., 2022) (left) and multilingual VQA results on MaXM (Changpinyo et al., 2022b) (right). All models are fine-tuned on translated VQAv2 in 13 languages. Exact-match accuracy is reported. Referenced MPT results are from (Changpinyo et al., 2022b)

<table><tr><td rowspan="2">Model</td><td colspan="8">xGQA</td><td colspan="7">MaXM</td></tr><tr><td>en</td><td>bn</td><td>de</td><td>id</td><td>ko</td><td>pt</td><td>ru</td><td>zh</td><td>en</td><td>fr</td><td>hi</td><td>iw</td><td>ro</td><td>th</td><td>zh</td></tr><tr><td>MPT</td><td>41.5</td><td>38.6</td><td>40.5</td><td>39.5</td><td>38.7</td><td>39.8</td><td>39.5</td><td>39.5</td><td>36.6</td><td>36.2</td><td>55.1</td><td>40.6</td><td>42.3</td><td>50.0</td><td>30.3</td></tr><tr><td>PaLI-17B</td><td>54.2</td><td>50.0</td><td>52.2</td><td>50.6</td><td>50.4</td><td>51.3</td><td>50.3</td><td>50.6</td><td>56.4</td><td>46.4</td><td>67.3</td><td>60.0</td><td>57.4</td><td>65.6</td><td>46.9</td></tr></table>

### 4.3 LANGUAGE-UNDERSTANDING CAPABILITIES

Since PaLI is pre-trained with a diverse mixture of multimodal tasks with image and text data, it raises the question on whether it would “forget” its language modeling capability, and therefore exhibit inferior performance on language-understanding tasks compared to its unimodal starting checkpoint (mT5-XXL in the case of PaLI-17B). Therefore, we compare mT5-XXL and PaLI-17B on a range of language understanding benchmarks, including the English-only SuperGLUE benchmark (Wang et al., 2019a), as well as three multilingual benchmarks from the XTREME (Hu et al., 2020): XNLI (Conneau et al., 2018), which is a textual entailment task covering 14 languages, XQuAD (Artetxe et al., 2020) and TyDiQA-GoldP (Clark et al., 2020), which are both question-answering tasks covering 10 and 11 languages, respectively. For the three XTREME benchmarks, we evaluate in the zero-shot (ZS) transfer setting, whereas for SuperGLUE the models are fine-tuned (FT). Table 11 in Appendix C.1 summarizes the results. Despite the pre-training mixture heavily favoring the V&L tasks, PaLI-17B is able to maintain a high-level of language-understanding capabilities for English, and it is on-par with the state-of-the-art mT5-XXL checkpoint on the XTREME benchmarks.

![](images/499413b752d75291284a5e395f95ea7c7c32f7ed0fc34f8e1e8d0baa074498a2.webp)  
Figure 2: PaLI scaling for a number of tasks. We report CIDEr scores for captioning tasks, and accuracy scores for VQA tasks. Both scaling the language side (from 1B to 13B parameters) and the vision side of the model (from 2B to 4B parameters) yield improvements across all tasks. The results represented by solid bars are from the standard $224 \times 224$ resolution pre-training. The empty orange bars correspond to PaLI-17B checkpoints with the high resolution pre-training phase.

### 4.4 ZERO-SHOT IMAGE CLASSIFICATION

We evaluate the PaLI checkpoints (without high-res phase) at $224 \times 224$ resolution on ImageNet and ImageNet OOD evaluation sets: ImageNet (Deng et al., 2009), ImageNet-R (Hendrycks et al., 2021a), ImageNet-A (Hendrycks et al., 2021b), ImageNet-Sketch (Wang et al., 2019b), ImageNet-v2 (Recht et al., 2019) and ObjectNet (Barbu et al., 2019). We use the same interface as for all other tasks. Instead of training a classifier on top of PaLI, we condition on the image and use PaLI's decoder to score strings corresponding to each class directly. (See Appendix C.8 for details) The top-1 accuracies are presented in Table 5, where it clearly shows that PaLI-17B is significantly better than smaller variants. We are not aware of any previous work for large scale zero-shot evaluation on ImageNet with a generative model. However, PaLI with a zero-shot setting outperforms the 1-shot learning result from Flamingo (Alayrac et al., 2022).

Table 5: Top 1 accuracy results of 0-shot image classification on ImageNet, ImageNet-R, ImageNet-A, ImageNet-Sketch, Imagenet-v2, and ObjectNet. Top-5 results are in the Appendix (Table 22).

<table><tr><td>Model (ImageNet data)</td><td>INet</td><td>INet-R</td><td>INet-A</td><td>INet-Sketch</td><td>INet-v2</td><td>ObjNet</td></tr><tr><td>Flamingo-80B (1-shot)</td><td>71.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Flamingo-80B (5-shot)</td><td>77.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaLI-3B (0-shot)</td><td>70.06</td><td>80.15</td><td>37.92</td><td>61.11</td><td>62.55</td><td>38.87</td></tr><tr><td>PaLI-15B (0-shot)</td><td>70.27</td><td>81.21</td><td>41.16</td><td>61.03</td><td>62.81</td><td>39.51</td></tr><tr><td>PaLI-17B (0-shot)</td><td>72.11</td><td>81.97</td><td>44.70</td><td>63.83</td><td>64.46</td><td>42.62</td></tr></table>

### 4.5 MODEL SCALING

Due to the modular architecture, the image and language components of PaLI can be scaled independently. We demonstrate that jointly scaling the capacity of both components leads to performance improvements. Figure 2 quantifies this improvement across seven V&L benchmarks where we have also evaluated the PaLI-17B checkpoint without the high resolution pre-training phase for fair comparison. These improvements are noticeable both when scaling the language-model capacity (from L to XXL), and the vision-model capacity (from ViT-G to ViT-e). Figure 2 also shows that scaling the visual component is important: when scaling from a ViT-G to a ViT-e model, although the overall model size is increased by only about 13% (+2B parameters), the average performance improvement over all seven benchmarks (additional +3.2) is larger than the one obtained with much larger increases in the capacity of the language model (+3.1) which takes more parameters (+12B). The high-resolution pre-training phase at $588 \times 588$ resolution brings an additional +2.0 points, which also indicates the potential of scaling up the vision component of the model. This observation also resonates with the significant improvement from PaLI-15B to 17B on generative ImageNet zero-shot classification (Table 5). Table 12 shows the results of a 5B version of PaLI with mT5-L and ViT-e on two benchmarks, which also resonates with the finding of the benefit of joint scaling. For context, in prior work, V&L scaling is usually conducted at lower model capacity: for instance, CoCa (Yu et al., 2022) scales up to 2.1B parameters, or scaling is done primarily via the language-modeling backbone, e.g. Flamingo (Alayrac et al., 2022) scales the text backbone to 80B but the image backbone remains at 435M. Finally, on the Crossmodal-3600 benchmark, we show that scale has a large impact on multilingual performance as well (Figure 5 in the Appendix).

### 4.6 ABLATION STUDIES

We examine the composition of the task mixture and demonstrate the effectiveness of our multiple-objective mixture design. To this end, we pre-train a PaLI-3B model with 200M data coverage for each setting, before fine-tuning on a combination of English and multilingual V&L tasks (Table 6). Aside from the four tasks from our main evaluation for PaLI, we also add a VQAv2-based VQG benchmark (Akula et al., 2021). The relative weight of each components remains the same as the full mixture (Table 9). As a first observation, the split-cap objective on WebLI appears to be the most critical, across all benchmarks. Second, the object-related components also boost performance on all benchmarks. Third, the captioning objective on CC3M-35L helps on COCO; on XM-3600, its positive contribution for non-EN languages and the slight degradation for English is a reflection of CC3M-35L having a much higher non-EN example ratio (34/35) compared to WebLI alt-text (60% English, Figure 4). Fourth, adding VQA helps TextVQA; in addition, the VQG objective improves the model's VQG capability without impacting the performance on other benchmarks. Last but not least, the OCR objective positively impacts OCR-related tasks such as TextVQA, at a slight negative impact on captioning performance. We also note that VQAv2, due to its large training set size, is much less sensitive to the change in pre-training mixture. In addition, we perform ablations to quantify the positive impact of initializing from uni-modal checkpoints, as opposed to from-scratch training (Table 14); the minor accuracy improvement from freezing the ViT backbone during pre-training (Table 15); the effect of pretraining with non-English WebLI examples on multi-(cross-)lingual performance (Table 16).

Table 6: Mixture of objectives (PaLI-3B). TextVQA is fine-tuned with $490 \times 490$ resolution, while all other benchmarks are fine-tuned with $224 \times 224$. Results for VQAv2 are on the Karpathy validation set. XM-3600 denotes Crossmodal-3600, and “6L” is the average of the six non-English languages in Table 2. The order in which the components are ablated follows the presented order in Sec. 3.2, and "object-related" refers to the object-aware QA and generative object detection components together. TextVQA is fine-tuned without detected OCR string to better showcase the model’s OCR capability

<table><tr><td>Component</td><td>COCO</td><td>TextVQA</td><td>VQAv2</td><td>XM-3600 (EN / 6L)</td><td>VQG (ZS / FT)</td></tr><tr><td>Full mixture</td><td>141.4</td><td>41.6</td><td>76.0</td><td>93.8 / 42.5</td><td>96.7 / 194.0</td></tr><tr><td>w/o split-cap</td><td>140.4 (-1.0)</td><td>38.8 (-2.8)</td><td>75.5 (-0.5)</td><td>87.5 (-6.3) / 41.5 (-1.0)</td><td>86.3 (-10.4) / 190.5 (-3.5)</td></tr><tr><td>w/o captioning</td><td>140.5 (-0.9)</td><td>41.2 (-0.4)</td><td>75.9 (-0.1)</td><td>94.9 (+1.1) / 39.9 (-2.6)</td><td>101.3 (+4.6) / 193.3 (-0.7)</td></tr><tr><td>w/o OCR</td><td>142.3 (+0.9)</td><td>39.9 (-1.7)</td><td>75.9 (-0.1)</td><td>95.4 (+1.6) / 43.6 (+1.1)</td><td>92.5 (-4.2) / 193.7 (-0.3)</td></tr><tr><td>w/o VQA</td><td>140.9 (-0.5)</td><td>40.0 (-1.6)</td><td>75.9 (-0.1)</td><td>93.9 (+0.1) / 42.7 (+0.2)</td><td>94.1 (-2.6) / 193.2 (-0.8)</td></tr><tr><td>w/o VQG</td><td>141.4 (+0.0)</td><td>41.3 (-0.3)</td><td>75.8 (-0.2)</td><td>95.1 (+1.3) / 42.0 (-0.5)</td><td>17.9 (-78.8) / 188.2 (-5.8)</td></tr><tr><td>w/o object-related</td><td>140.9 (-0.5)</td><td>40.2 (-1.4)</td><td>75.4 (-0.6)</td><td>90.9 (-2.9) / 41.8 (-0.7)</td><td>81.7 (-15.0) / 189.1 (-4.9)</td></tr></table>

## ETHICS STATEMENT AND BROADER IMPACTS

Large models may have broader societal impact. While such models have demonstrated strong performance on public benchmarks, they might contain unknown biases or stereotypes, or propagate inaccurate or otherwise distorted information. While we have made efforts to measure some of these issues, such models need to be re-assessed carefully before being used for specific purposes. The dataset used for pre-training is automatically harvested, and filtering of the data is automatic. That process may leave undesirable images or text annotations, descriptions or concepts to be incorporated into the model. We have also attempted to train the model to operate in more than 100 languages, which we believe is an important step forward for image-language models. However, languages have various levels of data presence and coverage, so the language-generated text varies in quality depending on the language, and might contain inaccurate or undesirable outputs.

## REPRODUCIBILITY STATEMENTS

Our model is based on open sourced components - ViT and mT5 (Dosovitskiy et al., 2021; Xue et al., 2021). Model architecture details for each component is in Section 3.1. The configuration of ViT-e when scaling is provided in Table 7 and Section A.1. We have provided training and fine-tuning details in Section 3.3 and in Section A in the Appendix. Data and model cards are also provided in the Appendix.

## ACKNOWLEDGEMENTS

We would like to thank Erica Moreira, Victor Gomes, Tom Small, Sarah Laszlo, Kathy Meier-Hellstern, Susanna Ricco, Emily Denton, Bo Pang, Wei Li, Jihyung Kil, Tomer Levinboim, Julien Amelot, Zhenhai Zhu, Xiangning Chen, Liang Chen, Filip Pavetic, Daniel Keysers, Matthias Minderer, Josip Djolonga, Ibrahim Alabdulmohsin, Mostafa Dehghani, Yi Tay, Rich Lee, Austin Tarango, Elizabeth Adkison, James Cockerille, Eric Ni, Anna Davies, Maysam Moussalem, Jeremiah Harmsen, Claire Cui, Slav Petrov, Tania Bedrax-Weiss, Joelle Barral, Tom Duerig, Paul Natsev, Fernando Pereira, Jeff Dean, and Zoubin Ghahramani for helpful discussions, feedback, and support.

## REFERENCES

Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In Proceedings of the AAAI conference on artificial intelligence, volume 33, pp. 8076–8084, 2019.

Harsh Agrawal, Karan Desai, Yufei Wang, Xinlei Chen, Rishabh Jain, Mark Johnson, Dhruv Batra, Devi Parikh, Stefan Lee, and Peter Anderson. nocaps: Novel object captioning at scale. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 8948–8957, 2019.

Arjun Akula, Soravit Changpinyo, Boqing Gong, Piyush Sharma, Song-Chun Zhu, and Radu Soricut. Crossvqa: Scalably generating benchmarks for systematically testing vqa generalization. In Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, pp. 2148–2166, 2021.

Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. arXiv preprint arXiv:2204.14198, 2022.

Mikel Artetxe, Sebastian Ruder, and Dani Yogatama. On the cross-lingual transferability of monolingual representations. In Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics, pp. 4623–4637, 2020.

Andrei Barbu, David Mayo, Julian Alverio, William Luo, Christopher Wang, Dan Gutfreund, Joshua Tenenbaum, and Boris Katz. ObjectNet: a large-scale bias-controlled dataset for pushing the limits of object recognition models. In Proceedings of the 33rd International Conference on Neural Information Processing Systems, pp. 9453–9463, 2019.

Lucas Beyer, Olivier J Hénaff, Alexander Kolesnikov, Xiaohua Zhai, and Aäron van den Oord. Are we done with ImageNet? arXiv preprint arXiv:2006.07159, 2020.

Lucas Beyer, Xiaohua Zhai, and Alexander Kolesnikov. Big Vision. https://github.com/google-research/big\_vision, 2022.

Ali Furkan Biten, Rubèn Tito, Andrés Mafla, Lluis Gomez, Marçal Rusiñol, C.V. Jawahar, Ernest Valveny, and Dimosthenis Karatzas. Scene text visual question answering. In 2019 IEEE/CVF International Conference on Computer Vision (ICCV), pp. 4290–4300, 2019. doi: 10.1109/ICCV.2019.00439.

James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. JAX: composable transformations of Python+NumPy programs, 2018. URL http://github.com/google/jax.

Tom B Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. In Proceedings of the 34th International Conference on Neural Information Processing Systems, pp. 1877–1901, 2020.

Soravit Changpinyo, Piyush Sharma, Nan Ding, and Radu Soricut. Conceptual 12m: Pushing web-scale image-text pre-training to recognize long-tail visual concepts. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 3558–3568, 2021.

Soravit Changpinyo, Doron Kukliansky, Idan Szpektor, Xi Chen, Nan Ding, and Radu Soricut. All you may need for VQA are image captions. In Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, pp. 1947–1963, Jul 2022a.

Soravit Changpinyo, Linting Xue, Idan Szpektor, Ashish V. Thapliyal, Julien Amelot, Michal Yarom, Xi Chen, and Radu Soricut. MaXM: Towards multilingual visual question answering. arXiv preprint arXiv:2209.05401, 2022b.

Ting Chen, Saurabh Saxena, Lala Li, David J Fleet, and Geoffrey Hinton. Pix2seq: A language modeling framework for object detection. arXiv preprint arXiv:2109.10852, 2021.

Ting Chen, Saurabh Saxena, Lala Li, Tsung-Yi Lin, David J Fleet, and Geoffrey Hinton. A unified sequence interface for vision tasks. arXiv preprint arXiv:2206.07669, 2022.

Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam, Saurabh Gupta, Piotr Dollár, and C. Lawrence Zitnick. Microsoft COCO Captions: Data collection and evaluation server. arXiv preprint arXiv:1504.00325, 2015.

Yen-Chun Chen, Linjie Li, Licheng Yu, Ahmed El Kholy, Faisal Ahmed, Zhe Gan, Yu Cheng, and Jingjing Liu. Uniter: Universal image-text representation learning. In European conference on computer vision, pp. 104–120, 2020.

Jaemin Cho, Jie Lei, Hao Tan, and Mohit Bansal. Unifying vision-and-language tasks via text generation. In International Conference on Machine Learning, pp. 1931–1942, 2021.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways. arXiv preprint arXiv:2204.02311, 2022.

Jonathan H Clark, Eunsol Choi, Michael Collins, Dan Garrette, Tom Kwiatkowski, Vitaly Nikolaev, and Jennimaria Palomaki. TyDi QA: A benchmark for information-seeking question answering in typologically diverse languages. Transactions of the Association for Computational Linguistics, 8:454–470, 2020.

Alexis Conneau, Ruty Rinott, Guillaume Lample, Adina Williams, Samuel Bowman, Holger Schwenk, and Veselin Stoyanov. XNLI: Evaluating cross-lingual sentence representations. In Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pp. 2475–2485, 2018.

Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. ImageNet: A large-scale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pp. 248–255, 2009.

Jeffrey Donahue, Lisa Anne Hendricks, Sergio Guadarrama, Marcus Rohrbach, Subhashini Venugopalan, Kate Saenko, and Trevor Darrell. Long-term recurrent convolutional networks for visual recognition and description. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 2625–2634, 2015.

Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In 9th International Conference on Learning Representations, ICLR 2021,, 2021.

Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, et al. GLaM: Efficient scaling of language models with mixture-of-experts. In International Conference on Machine Learning, pp. 5547–5569, 2022.

Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daumé Iii, and Kate Crawford. Datasheets for datasets. Communications of the ACM, 64(12):86–92, 2021.

Ian Goodfellow, Yoshua Bengio, and Aaron Courville. Deep Learning. MIT Press, 2016. http://www.deeplearningbook.org.

Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the V in VQA matter: Elevating the role of image understanding in visual question answering. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 6904–6913, 2017.

Liangke Gui, Borui Wang, Qiuyuan Huang, Alex Hauptmann, Yonatan Bisk, and Jianfeng Gao. KAT: A knowledge augmented transformer for vision-and-language. arXiv preprint arXiv:2112.08614, 2021.

Danna Gurari, Qing Li, Abigale J Stangl, Anhong Guo, Chi Lin, Kristen Grauman, Jiebo Luo, and Jeffrey P Bigham. VizWiz grand challenge: Answering visual questions from blind people. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 3608–3617, 2018.

Danna Gurari, Yinan Zhao, Meng Zhang, and Nilavra Bhattacharya. Captioning images taken by people who are blind. In European Conference on Computer Vision, pp. 417–434. Springer, 2020.

Jonathan Heek, Anselm Levskaya, Avital Oliver, Marvin Ritter, Bertrand Rondepierre, Andreas Steiner, and Marc van Zee. Flax: A neural network library and ecosystem for JAX, 2020. URL http://github.com/google/flax.

Dan Hendrycks, Steven Basart, Norman Mu, Saurav Kadavath, Frank Wang, Evan Dorundo, Rahul Desai, Tyler Zhu, Samyak Parajuli, Mike Guo, et al. The many faces of robustness: A critical analysis of out-of-distribution generalization. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 8340–8349, 2021a.

Dan Hendrycks, Kevin Zhao, Steven Basart, Jacob Steinhardt, and Dawn Song. Natural adversarial examples. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 15262–15271, 2021b.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. arXiv preprint arXiv:2203.15556, 2022.

Junjie Hu, Sebastian Ruder, Aditya Siddhant, Graham Neubig, Orhan Firat, and Melvin Johnson. XTREME: A massively multilingual multi-task benchmark for evaluating cross-lingual generalisation. In International Conference on Machine Learning, pp. 4411–4421, 2020.

Xiaowei Hu, Zhe Gan, Jianfeng Wang, Zhengyuan Yang, Zicheng Liu, Yumao Lu, and Lijuan Wang. Scaling up vision-language pre-training for image captioning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 17980–17989, 2022.

Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Mia Xu Chen, Dehao Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V Le, Yonghui Wu, et al. GPipe: efficient training of giant neural networks using pipeline parallelism. In Proceedings of the 33rd International Conference on Neural Information Processing Systems, pp. 103–112, 2019.

Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In International Conference on Machine Learning, pp. 4904–4916, 2021.

Norman P Jouppi, Doe Hyun Yoon, George Kurian, Sheng Li, Nishant Patil, James Laudon, Cliff Young, and David Patterson. A domain-specific supercomputer for training deep neural networks. Communications of the ACM, 63(7):67–78, 2020.

Da-Cheng Juan, Chun-Ta Lu, Zhen Li, Futang Peng, Aleksei Timofeev, Yi-Ting Chen, Yaxi Gao, Tom Duerig, Andrew Tomkins, and Sujith Ravi. Graph-rise: Graph-regularized image semantic embedding. arXiv preprint arXiv:1902.10814, 2019.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. arXiv preprint arXiv:2001.08361, 2020.

Andrej Karpathy and Li Fei-Fei. Deep visual-semantic alignments for generating image descriptions. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 3128–3137, 2015.

Jihyung Kil, Soravit Changpinyo, Xi Chen, Hexiang Hu, Sebastian Goodman, Wei-Lun Chao, and Radu Soricut. PreSTU: Pre-training for scene-text understanding. arXiv preprint arXiv:2209.05534, 2022.

Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Joan Puigcerver, Jessica Yung, Sylvain Gelly, and Neil Houlsby. Big Transfer (BiT): General visual representation learning. Lecture Notes in Computer Science, pp. 491–507, 2020. ISSN 1611-3349.

Ranjay Krishna, Yuke Zhu, Oliver Groth, Justin Johnson, Kenji Hata, Joshua Kravitz, Stephanie Chen, Yannis Kalantidis, Li-Jia Li, David A Shamma, et al. Visual Genome: Connecting language and vision using crowdsourced dense image annotations. International journal of computer vision, 123(1):32–73, 2017.

Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset, Shahab Kamali, Stefan Popov, Matteo Malloci, Alexander Kolesnikov, et al. The Open Images dataset v4. International Journal of Computer Vision, 128(7):1956–1981, 2020.

Jiasen Lu, Christopher Clark, Rowan Zellers, Roozbeh Mottaghi, and Aniruddha Kembhavi. Unified io: A unified model for vision, language, and multi-modal tasks. arXiv preprint arXiv:2206.08916, 2022.

Dhruv Mahajan, Ross Girshick, Vignesh Ramanathan, Kaiming He, Manohar Paluri, Yixuan Li, Ashwin Bharambe, and Laurens Van Der Maaten. Exploring the limits of weakly supervised pretraining. In Proceedings of the European conference on computer vision (ECCV), pp. 181–196, 2018.

Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In Proceedings of the conference on fairness, accountability, and transparency, pp. 220–229, 2019.

Jonas Pfeiffer, Gregor Geigle, Aishwarya Kamath, Jan-Martin Steitz, Stefan Roth, Ivan Vulić, and Iryna Gurevych. xGQA: Cross-lingual visual question answering. In Findings of the Association for Computational Linguistics: ACL 2022, pp. 2497–2511, 2022.

Hieu Pham, Zihang Dai, Golnaz Ghiasi, Hanxiao Liu, Adams Wei Yu, Minh-Thang Luong, Mingxing Tan, and Quoc V Le. Combined scaling for zero-shot transfer learning. arXiv preprint arXiv:2111.10050, 2021.

AJ Piergiovanni, Weicheng Kuo, and Anelia Angelova. Pre-training image-language transformers for open-vocabulary tasks. In T4V: Transformers for Vision Workshop, Conference on Computer Vision and Pattern Recognition, 2022a.

AJ Piergiovanni, Wei Li, Weicheng Kuo, Mohammad Saffar, Fred Bertsch, and Anelia Angelova. Answer-Me: Multi-task learning for generalization to many question-answering tasks. arXiv preprint arXiv:2205.00949, 2022b.

Mahima Pushkarna, Andrew Zaldivar, and Oddur Kjartansson. Data Cards: Purposeful and transparent dataset documentation for responsible AI. In FAccT '22: 2022 ACM Conference on Fairness, Accountability, and Transparency, pp. 1776–1826, 2022.

Yixuan Qiao, Hao Chen, Jun Wang, Yihao Chen, Xianbin Ye, Ziliang Li, Xianbiao Qi, Peng Gao, and Guotong Xie. Winner team Mia at TextVQA challenge 2021: Vision-and-language representation learning with pre-trained sequence-to-sequence model. arXiv preprint arXiv:2106.15332, 2021.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International Conference on Machine Learning, pp. 8748–8763, 2021.

Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. Journal of Machine Learning Research, 21(140):1–67, 2020.

Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt, and Vaishaal Shankar. Do ImageNet classifiers generalize to ImageNet? In International Conference on Machine Learning, pp. 5389–5400, 2019.

Shaoqing Ren, Kaiming He, Ross Girshick, and Jian Sun. Faster R-CNN: Towards real-time object detection with region proposal networks. Advances in neural information processing systems, 28, 2015.

Carlos Riquelme, Joan Puigcerver, Basil Mustafa, Maxim Neumann, Rodolphe Jenatton, André Susano Pinto, Daniel Keysers, and Neil Houlsby. Scaling vision with sparse mixture of experts. Advances in Neural Information Processing Systems, 34:8583–8595, 2021.

Adam Roberts, Hyung Won Chung, Anselm Levskaya, Gaurav Mishra, James Bradbury, Daniel Andor, Sharan Narang, Brian Lester, Colin Gaffney, Afroz Mohiuddin, et al. Scaling up models and data with t5x and seqio. arXiv preprint arXiv:2203.17189, 2022.

Candice Schumann, Susanna Ricco, Utsav Prabhu, Vittorio Ferrari, and Caroline Pantofaru. A step toward more inclusive people annotations for fairness. In Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society, AIES '21, pp. 916–925, 2021. ISBN 9781450384735.

Shuai Shao, Zeming Li, Tianyuan Zhang, Chao Peng, Gang Yu, Xiangyu Zhang, Jing Li, and Jian Sun. Objects365: A large-scale, high-quality dataset for object detection. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 8430–8439, 2019.

Piyush Sharma, Nan Ding, Sebastian Goodman, and Radu Soricut. Conceptual Captions: A cleaned, hypernymed, image alt-text dataset for automatic image captioning. In Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics, pp. 2556–2565, 2018.

Noam Shazeer and Mitchell Stern. Adafactor: Adaptive learning rates with sublinear memory cost. In International Conference on Machine Learning, pp. 4596–4604, 2018.

Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-LM: Training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053, 2019.

Oleksii Sidorov, Ronghang Hu, Marcus Rohrbach, and Amanpreet Singh. TextCaps: a dataset for image captioning with reading comprehension. In European conference on computer vision, pp. 742–758, 2020.

Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards VQA models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 8317–8326, 2019.

Hao Tan and Mohit Bansal. LXMERT: Learning cross-modality encoder representations from transformers. arXiv preprint arXiv:1908.07490, 2019.

Ashish V. Thapliyal, Jordi Pont-Tuset, Xi Chen, and Radu Soricut. Crossmodal-3600: A massively multilingual multimodal evaluation dataset. arXiv preprint arXiv:2205.12522, 2022.

Ilya O Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Thomas Unterthiner, Jessica Yung, Andreas Steiner, Daniel Keysers, Jakob Uszkoreit, et al. MLP-Mixer: An all-MLP architecture for vision. Advances in Neural Information Processing Systems, 34:24261–24272, 2021.

Hugo Touvron, Andrea Vedaldi, Matthijs Douze, and Herve Jegou. Fixing the train-test resolution discrepancy. In Proceedings of the 33rd International Conference on Neural Information Processing Systems, pp. 8252–8262, 2019.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In Proceedings of the 31st International Conference on Neural Information Processing Systems, pp. 6000–6010, 2017.

Ramakrishna Vedantam, C Lawrence Zitnick, and Devi Parikh. CIDEr: Consensus-based image description evaluation. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 4566–4575, 2015.

Oriol Vinyals, Alexander Toshev, Samy Bengio, and Dumitru Erhan. Show and tell: A neural image caption generator. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 3156–3164, 2015.

Alex Wang, Yada Pruksachatkun, Nikita Nangia, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, and Samuel R Bowman. SuperGLUE: a stickier benchmark for general-purpose language understanding systems. In Proceedings of the 33rd International Conference on Neural Information Processing Systems, pp. 3266–3280, 2019a.

Haohan Wang, Songwei Ge, Zachary Lipton, and Eric P Xing. Learning robust global representations by penalizing local predictive power. In Advances in Neural Information Processing Systems, pp. 10506–10518, 2019b.

Jianfeng Wang, Zhengyuan Yang, Xiaowei Hu, Linjie Li, Kevin Lin, Zhe Gan, Zicheng Liu, Ce Liu, and Lijuan Wang. GIT: A generative image-to-text transformer for vision and language. arXiv preprint arXiv:2205.14100, 2022a.

Peng Wang, An Yang, Rui Men, Junyang Lin, Shuai Bai, Zhikang Li, Jianxin Ma, Chang Zhou, Jingren Zhou, and Hongxia Yang. Unifying architectures, tasks, and modalities through a simple sequence-to-sequence learning framework. arXiv preprint arXiv:2202.03052, 2022b.

Wenhui Wang, Hangbo Bao, Li Dong, Johan Bjorck, Zhiliang Peng, Qiang Liu, Kriti Aggarwal, Owais Khan Mohammed, Saksham Singhal, Subhojit Som, et al. Image as a foreign language: BEiT pretraining for all vision and vision-language tasks. arXiv preprint arXiv:2208.10442, 2022c.

Zirui Wang, Jiahui Yu, Adams Wei Yu, Zihang Dai, Yulia Tsvetkov, and Yuan Cao. SimVLM: Simple visual language model pretraining with weak supervision. arXiv preprint arXiv:2108.10904, 2021.

Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In International Conference on Machine Learning, pp. 23965–23998, 2022.

Linting Xue, Noah Constant, Adam Roberts, Mihir Kale, Rami Al-Rfou, Aditya Siddhant, Aditya Barua, and Colin Raffel. mT5: A massively multilingual pre-trained text-to-text transformer. In Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, pp. 483–498, Jun 2021.

Linting Xue, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts, and Colin Raffel. ByT5: Towards a token-free future with pre-trained byte-to-byte models. Transactions of the Association for Computational Linguistics, 10:291–306, 2022.

Zhengyuan Yang, Yijuan Lu, Jianfeng Wang, Xi Yin, Dinei Florencio, Lijuan Wang, Cha Zhang, Lei Zhang, and Jiebo Luo. TAP: Text-aware pre-training for Text-VQA and Text-Caption. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 8751–8761, 2021.

Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. CoCa: Contrastive captioners are image-text foundation models. arXiv preprint arXiv:2205.01917, 2022.

Lu Yuan, Dongdong Chen, Yi-Ling Chen, Noel Codella, Xiyang Dai, Jianfeng Gao, Houdong Hu, Xuedong Huang, Boxin Li, Chunyuan Li, et al. Florence: A new foundation model for computer vision. arXiv preprint arXiv:2111.11432, 2021.

Rowan Zellers, Ximing Lu, Jack Hessel, Youngjae Yu, Jae Sung Park, Jize Cao, Ali Farhadi, and Yejin Choi. Merlot: Multimodal neural script knowledge models. Advances in Neural Information Processing Systems, 34:23634–23651, 2021.

Xiaohua Zhai, Joan Puigcerver, Alexander Kolesnikov, Pierre Ruysen, Carlos Riquelme, Mario Lucic, Josip Djolonga, Andre Susano Pinto, Maxim Neumann, Alexey Dosovitskiy, et al. A large-scale study of representation learning with the visual task adaptation benchmark. arXiv preprint arXiv:1910.04867, 2019.

Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 12104–12113, 2022a.

Xiaohua Zhai, Xiao Wang, Basil Mustafa, Andreas Steiner, Daniel Keysers, Alexander Kolesnikov, and Lucas Beyer. LiT: Zero-shot transfer with locked-image text tuning. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 18123–18133, 2022b.

Pengchuan Zhang, Xiujun Li, Xiaowei Hu, Jianwei Yang, Lei Zhang, Lijuan Wang, Yejin Choi, and Jianfeng Gao. VinVL: Revisiting visual representations in vision-language models. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 5579–5588, 2021.

## A PALI MODEL ADDITIONAL INFORMATION

### A.1 PALI MODEL DETAILS

Figure 3 visualizes some examples of PaLI on several tasks, such as image captioning, visual question answering, OCR-oriented captioning and question answering. Examples in multiple languages are shown as well.

Below, we show more specifics about the PaLI model and its components.

Model variants Table 7 lists the main PaLI models used where the largest is PaLI-17B of 17B parameters.

<table><tr><td>Model</td><td>Components</td><td>Image Encoder</td><td>Multimodal Encoder-Decoder</td><td>Total</td></tr><tr><td>PaLI-3B</td><td>ViT-G, mT5-L</td><td>1.8B</td><td>1.2B</td><td>3.0B</td></tr><tr><td>PaLI-15B</td><td>ViT-G, mT5-XXL</td><td>1.8B</td><td>13B</td><td>14.8B</td></tr><tr><td>PaLI-17B</td><td>ViT-e, mT5-XXL</td><td>3.9B</td><td>13B</td><td>16.9B</td></tr></table>

Table 7: The size in terms of number of parameters for the trained PaLI model versions.

ViT-e Backbone We show ViT-e's configuration in Table 8 alongside ViT-g and ViT-G for reference. Width, depth and MLP dimensions are all further scaled up in ViT-e, resulting in a model with 4B parameters. The model training setup is copied from the ViT-G model (Zhai et al., 2022a), on the JFT-3B dataset (Zhai et al., 2022a), with 16, 384 batch size, $224 \times 224$ resolution. We train the model for 1M steps using 0.0008 initial learning rate, with an inverse square-root learning rate decay, and a linear cool-down to zero for the final 100k steps. The only additional technique added is model souping (Wortsman et al., 2022): we run the 900K to 1M cool-down twice, once with inception cropping and once with resizing only. Thus, the final ViT-e model consists of the average weights of these two cool-downs. ViT-e is pretrained using the big\_vision codebase (Beyer et al., 2022).

<table><tr><td rowspan="2">Name</td><td rowspan="2">Width</td><td rowspan="2">Depth</td><td rowspan="2">MLP</td><td rowspan="2">Heads</td><td rowspan="2">Params (M)</td><td colspan="2">GFLOPs</td></tr><tr><td> $224^2$ </td><td> $384^2$ </td></tr><tr><td>g/14</td><td>1408</td><td>40</td><td>6144</td><td>16</td><td>1011</td><td>533.1</td><td>1596.4</td></tr><tr><td>G/14</td><td>1664</td><td>48</td><td>8192</td><td>16</td><td>1843</td><td>965.3</td><td>2859.9</td></tr><tr><td>e/14</td><td>1792</td><td>56</td><td>15360</td><td>16</td><td>3926</td><td>1980</td><td>5777</td></tr></table>

Table 8: ViT-e architecture details.

The overall model The overall PaLI models are implemented in JAX/Flax (Bradbury et al., 2018) using the open-source T5X (Roberts et al., 2022) and Flaxformer (Heek et al., 2020) frameworks. For the learning rate, we use a 1k-step linear warmup, followed by inverse square-root decay. For PaLI-3B, we use a peak learning rate of 1e-2. For larger models, PaLI-15B and PaLI-17B, we use a peak learning rate of 5e-3. We use the Adafactor (Shazeer & Stern, 2018) optimizer with $\beta_{1} = 0$ and second-moment exponential decay set to 0.8.

The largest model, PaLI-17B, is pretrained using 1,024 GCP-TPUv4 chips for 7 days. It uses a four-way model partitioning (Roberts et al., 2022) and a batch size of 4,096. This is slightly less TPU resources than used to train other large vision and language models on TPUs. SimVLM used 2,048 GCP-TPUv3 for 5 days (Wang et al., 2021), while CoCa used 2,048 GCP-TPUv4 chips for 5 days (Yu et al., 2022). Flamingo used 1,536 GCP-TPUv4 chips for 15 days (Alayrac et al., 2022).

During training, the model passes over 1.6B images, one epoch over the entire pretraining dataset. The image resolution for this pass is $224 \times 224$. During training, only the parameters of the language component are updated and the vision component is frozen, which provides a boost in performance (Sec. 4.6).

Continuation of pretraining at higher image resolution For the largest model, PaLI-17B, we perform a further high-resolution $(588 \times 588)$ pre-finetuning for the multilingual tasks. When scaling

![](images/e3178a2b217ec972a5f080b5ded6144845fba1bd99ebfdfe9024ba7a02118a44.webp)  
Input: Generate the alt\_text in EN
Output: A cellar filled with barrels of wine

![](images/7934e3f46eb6c3bc27e13717469774603d056df5055f5d9272df6ff476cffd2e.webp)  
Input: Generate the alt\_text in EN
Output: a clock on a building that says 'lyvania' on it

![](images/918a163855c7eb7acc6622759dd897d24e2308afbec4439bb866177835ab3f00.webp)  
Input: Generate the alt\_text in EN
Output: Two helicopters are flying in the sky and one has a yellow stripe on the tail

![](images/eefa253c641e902c46c395d62cad25906e0f90025dddc348ab4e9dd347fbad4e.webp)  
Input: Generate the alt\_text in FR
Output: Un arbre debout dans un champ avec un ciel violet
(A tree standing in a field with a purple sky)

![](images/443c963c4dc5a665916d6a62579fa74521fa525828730d851e637bfd9f4780b1.webp)  
Input: Generate the alt\_text in TH
Output: ลาสีเทาเดินไปตามถนน  
(A gray donkey walks down the street)

![](images/e05c9185cbe38ef599a4f30ff23eac696d9a1f9574055473ddec941855ef99f2.webp)  
Input: Generate the alt\_text in ZH
Output: 一辆电动汽车停在充电桩上。  
(An electric car parking on a charging station)

![](images/91055cd73ba0e53d6e491d475ca3132b06d0e236e862250c15098498703d5d40.webp)  
Input: Answer in EN: what time is it according to this radio
Output: 1254

![](images/a7390025c560d85ca4287666f6f0b315c8bf31bcaaaafadf8d90acf1885f732f.webp)  
Input: Answer in EN: what website is on the wall in back  
Output: arsenaldirect.com

![](images/c016b9c7800db99595407e0ff87108cbdd33e4f3276bb8dcbf36b69e27971474.webp)  
Input: Answer in EN: what is the brand of this watch
Output: seiko

Figure 3: PaLI addresses a variety of vision and language tasks across many languages, for example, image captioning, visual question answering, scene-text understanding, etc. Images from the publicly-available TextVQA (Singh et al., 2019) and TextCaps (Sidorov et al., 2020) datasets are shown, together with PaLI inputs and outputs.

up image resolution, the patch size is kept the same, and the number of patches are increased with higher resolution. We perform a 2D bilinear upsampling of the positional embedding to match the increased number of patches. This second stage of training is only for 10k steps at batch size 1024 (10M examples in total) and is performed on a subset of the full training mix. We simplify the mixture of data in this stage to focus on VQA, captioning and OCR capabilities, by including only the OCR, CC3M-35L and $\mathrm{VQ}^2\mathrm{A}$ in the training mixture and making them equally weighted. In this high-resolution finetuning phase, all of the parameters of PaLI are updated. This high resolution phase was performed using 512 GCP-TPUv4 chips for an additional 3 days.

### A.2 THE PRETRAINING TASK MIXTURE

Below are detailed descriptions of each component of our task mixture.

\- Span corruption on text-only data uses the same technique described by Xue et al. (2021), corrupting 15% of the tokens from a given text-only example and using “sentinels” of the form $\langle extra\_id\_k\rangle$ for each corrupted span; the text-only examples are using a sample of 100M of text-only examples.

\- Split-captioning (SplitCap) on WebLI alt-text data is inspired by the pretraining objective of Wang et al. (2021), and works by splitting each alt-text string randomly into two parts, $\langle \mathrm{cap}_1\rangle$ and $\langle \mathrm{cap}_2\rangle$. It uses the prompt "Generate the alt\_text in $\langle \mathrm{lang}\rangle$ at $\langle \mathrm{pos}\rangle$: $\langle \mathrm{cap}_1\rangle$ $\langle \mathrm{extra\_id\_0}\rangle$ (where $\langle \mathrm{lang}\rangle$ is the language code of the alt-text string, and $\langle \mathrm{pos}\rangle$ is the number of words in $\langle \mathrm{cap}_1\rangle$ ), with $\langle \mathrm{cap}_2\rangle$ as the target.

\- Captioning (Cap) on CC3M-35L on native and translated alt-text data using the prompt "Generate the alt\_text in $\langle$ lang $\rangle$ at 0: $\langle$ extra\_id\_0 $\rangle$ ", with the alt-text string in language $\langle$ lang $\rangle$ as the target. CC3M-35L is Conceptual Captions (Sharma et al., 2018) training data, translated into an additional 34 languages (the same as the non-English ones covered by Crossmodal-3600 (Thapliyal et al., 2022), except for Cusco-Quechua), for a total of 100M examples.

\- OCR on WebLI OCR-text data using the prompt "Generate the ocr\_text in <lang>: <extra\_id\_0>", with <OCR\_text> as the target, where <OCR\_text> is the concatenation of the annotated OCR texts in language <lang> (Kil et al., 2022) produced by the publicly available automatic service for the input image.

\- English and Cross-Lingual VQA on native and translated VQ²A-CC3M-35L-100M VQA triplets using, for a given <image, [question], [answer] VQA triple, the prompt: "Answer in EN: [question] <extra\_id\_0>", with [answer] for the target. VQ²A-CC3M-35L-100M is a 100M random subset of VQ²A-CC3M (Changpinyo et al., 2022a), translated into the same additional 34 languages as mentioned above. Note that we use English answers in all instances here, as the English-native answers for VQA are often short and too prone to errors to perform out-of-context automatic translation.

\- English and Cross-Lingual visual question generation (VQG) on native and translated VQ²A-CC3M-35L-100M VQA triplets using, for a given <image, [question], [answer] VQA triple, the prompt: "Generate a question in <lang> for [answer]: <extra\_id\_0>", with [question] in language <lang> as the target. Similarly, we use only English answers here.

\- English-only Object-Aware (OA) VQA is based on VQA triplets derived from automatically-produced, non-exhaustive object labels, inspired by Piergiovanni et al. (2022a). We automatically generate 4 different prompt types, based on the available object labels, as follows. (1) Prompt: "Answer in EN: List the objects present: $\langle$ extra\_id\_0 $\rangle$ ", with the target: $\langle$ object $_{1}\rangle$, ..., $\langle$ object $_{N}\rangle$. (2) Prompt: "Answer in EN: Is $\langle$ object $_{k}\rangle$ in the image? $\langle$ extra\_id\_0 $\rangle$ ", with the target "Yes" or "No". (3) Prompt: "Answer in EN: Is $\langle$ object $_{1}\rangle$, ..., $\langle$ object $_{N}\rangle$ in the image? $\langle$ extra\_id\_0 $\rangle$ ", with the target "Yes" or "No". (4) Prompt: "Answer in EN: Which of $\langle$ object $_{1}\rangle$, ..., $\langle$ object $_{N}\rangle$ are in the image? $\langle$ extra\_id\_0 $\rangle$ ", with the target made of the list of object labels present. To create these examples, we require object-level annotations, for which we use Open Images (Kuznetsova et al., 2020), from which we create 50M examples.

\- Object detection is a generative object-detection task inspired by Chen et al. (2021; 2022). The target sequence describes bounding-box coordinates and object labels, e.g. "10 20 90 100 cat 20 30 100 100 dog". The coordinates are in the $y_{min}$ $x_{min}$ $y_{max}$ $x_{max}$ order, and range between 0 and 999. Unlike Chen et al. (2021), the prompt used contains a set of positive and negative class labels, i.e. object classes that are present and not present in the image (e.g. "detect cat and dog and leopard"). The prompt is prefixed with the word "detect". For the datasets that do not have negative class labels explicitly defined, we randomly sample non-positive class labels. Since WebLI does not contain bounding box annotations, we train on a mixture of public datasets, totalling 16M images: Open Images (Kuznetsova et al., 2020), Visual Genome (Krishna et al., 2017), and Object365 (Shao et al., 2019). The datasets are de-duplicated against evaluation tasks. These examples are included to increase object awareness capabilities of the model.

Dataset mixing ratio for pretraining Table 9 provides the data mixing ratio for pretraining all PaLI variants.

<table><tr><td></td><td>Text-only</td><td>WebLI alt-text</td><td>OCR</td><td>CC3M-35L</td><td>VQA</td><td>VQG</td><td>OA</td><td>Detection</td><td>Total</td></tr><tr><td>Amount (M)</td><td>100</td><td>1000</td><td>100</td><td>100</td><td>100</td><td>100</td><td>50</td><td>16</td><td>1566</td></tr></table>

Table 9: Mixing ratio of each task for pretraining

### A.3 FINE-TUNING DETAILS

Hyperparameters for finetuning the V&L tasks We performed limited hyperparameter search for finetuning. The train steps is mostly selected based on dataset size. The batch size is selected among $\{128, 256, 512\}$, and the initial learning rate among $\{1e-5, 3e-5, 1e-4\}$. The optimizer setting for finetuning is the same as the setting for pretraining. Note that we did not perform the hyperparameter sweep over all possible combinations. Table 10 summarizes the hyperparameters corresponding to the main results.

<table><tr><td>Hyper-parameter</td><td>COCO &amp; NoCaps</td><td>TextCaps</td><td>VizWiz-Cap</td><td>VQAv2</td><td>TextVQA</td><td>VizWiz-QA</td><td>OKVQA</td><td>ST-VQA</td></tr><tr><td>Dropout</td><td></td><td></td><td></td><td rowspan="2" colspan="5">0.1 linear decay to zero</td></tr><tr><td>LR decay schedule</td><td></td><td></td><td></td></tr><tr><td>Train</td><td>20k</td><td>10k</td><td>5k</td><td>20k</td><td>5k</td><td>5k</td><td>5k</td><td>5k</td></tr><tr><td>Batch size</td><td></td><td></td><td></td><td>256</td><td></td><td></td><td></td><td></td></tr><tr><td>Initial (peak) LR</td><td>3e-5</td><td>1e-4</td><td>1e-4</td><td>1e-4</td><td>1e-4</td><td>1e-4</td><td>3e-5</td><td>1e-4</td></tr></table>

Table 10: Hyper-parameters used in fine-tuning experiments.

Setup for zero-shot image classification For each image, each class is scored using the prompt "Generate alt\_text in EN at 2: Photo of <extra\_id\_0>", scoring against all 1,000 classes with a target "<en\_class\_name>", where "<en\_class\_name>" stands for a classification label in English, such as "goldfish", "great white shark", etc.

## B WEBLI DATASET DETAILS

The WebLI dataset covers about 10 billion images and 12 billion alt-texts in 109 languages. We further apply a publicly available automatic service to extract OCR annotations on all images, producing additional 29 billion image-OCR pairs. Examples and statistics for the WebLI corpus are shown in Figure 4.

Due to the scale of WebLI, to mitigate train-to-test leakage, we perform near de-duplication of the images against the train, validation, and test splits of 68 common vision/vision-language datasets. Eliminating these images from the WebLI dataset does not result in any significant shrinkage (0.36%), and avoids any potential “leakage” of examples from the pretraining setup to the downstream evaluation tasks.

To improve the data quality in terms of image-text alignment, we score image and alt-text pairs based on their cross-modal similarity. This score is measured with cosine similarity between embedding representations from each modality, computed as follows. The image embeddings are trained with a graph-based, semi-supervised representation learning approach, as described in Juan et al. (2019). Then, the text embeddings are learned using the frozen image embeddings, based on a contrastive approach using a Transformer encoder for the text, which forces both modality representations to the same embedding space.

We tune a threshold on the image and alt-text pairs' score, and retain only the top 10% best scoring of the original WebLI image-text pairs (about 1B examples), which we use to train PaLI.

English  
![](images/0d45b3928891d623f3e081ec1a47d2e981f32ee4554ccb07f48eabed328fca2a.webp)  
French  
Alt-text "free stock photo of matrix and sidekick"
OCR "card", "telecom", "5624"

![](images/222804f2a9585c7af52004fa13ab5dba706bd07fc53b849eb54e1faee715617d.webp)  
"carte joyeux noël anges et étoiles"
"joyeux noël"

Thai  
![](images/f6feef2765a2be87ad37bd72727d07325cec695fd2d24680785c8ed106a294de.webp)  
"ทานตะวันเป็นดอกไม้ที่ห้น
หน้าเข้าหาดวงอาทิตย์"
n/a  
"太行山脉长治太行山大峡谷林州河北平原长城"
n/a

![](images/c45faeea70019b22a61ceab0fb93b57d5fe9222758f6fa9bb33c009230ac0fac.webp)

![](images/ba98b26825637e76ca449e9c1e62d8de0aa4d53e55e9aef9cc1f5c5d18b0aaf8.webp)

![](images/1ca8e448651cd38f0b95f47acc7603861f4017016f2ad4159fd6a152ae6b065a.webp)  
Figure 4: The WebLI dataset. Top: Sampled images $^{1}$ associated with multilingual alt-text (available) and OCR (computed using publicly available API). Bottom left/middle: Statistics of recognized languages from alt-text/OCR. Bottom right: Image-text pair counts, compared against other large-scale vision-language datasets.

## C ADDITIONAL EXPERIMENTAL RESULTS

### C.1 LANGUAGE-ONLY EVALUATION

In Table 11, we evaluate the performance of PaLI on a range of language understanding benchmarks, in order to verify that the language-only capabilities of the model have been preserved. More specifically we compare mT5-XXL and PaLI-17B, evaluating on the English-only SuperGLUE benchmark (Wang et al., 2019a), and on three multilingual benchmarks from the XTREME (Hu et al., 2020): XNLI (Conneau et al., 2018), which is a textual entailment task covering 14 languages, XQuAD (Artetxe et al., 2020) and TyDiQA-GoldP (Clark et al., 2020), which are both question-answering tasks covering 10 and 11 languages, respectively.

<table><tr><td>Model Method</td><td>SuperGLUE FT</td><td>XNLI ZS</td><td>XQuAD ZS</td><td>TyDiQA-GoldP ZS</td></tr><tr><td>Metric</td><td>Avg. Score</td><td>Accuracy</td><td>F1/EM</td><td>F1/EM</td></tr><tr><td>mT5-XXL (Xue et al., 2021)</td><td>89.2</td><td>85.0</td><td>82.5 / 66.8</td><td>80.8 / 65.9</td></tr><tr><td>mT5-XXL (our setting)</td><td>89.3</td><td>84.5</td><td>82.6 / 66.6</td><td>81.6 / 66.3</td></tr><tr><td>PaLI-17B</td><td>88.2</td><td>84.9</td><td>81.8 / 66.0</td><td>81.2 / 66.5</td></tr></table>

Table 11: Results on SuperGLUE and three XTREME tasks. The first row is the result reported by mT5 (Xue et al., 2021) and ByT5 (Xue et al., 2022) paper. The second row is our repetition using the publicly available mT5-XXL checkpoint, which is also the starting point for PaLI-17B. The third row results are using the trained PaLI-17B model.

### C.2 ADDITIONAL SCALING RESULTS

Figure 5 shows that the model scaling impacts significantly the performance for multiple languages. We can see that PaLI-17B improves substantially over PaLI-3B across languages. We also include a plot where for a subset of 600 examples, we back-translate the predictions from six languages, including French, Hindi, Hebrew, Romanian, Thai and Chinese to English and compute the CIDEr score against English references for a better comparison to the English quality. The result shows that the captioning quality across languages is fairly consistent.

![](images/5baa71943f9dc2b0191affce5d8eaf733ef90b271fdfcf26f2a0d2664de31058.webp)

Translating non-English predictions back to English on 600 example subset
■ baseline (Thapliyal et al) ■ PaLI-3B ■ PaLI-17B  
![](images/aa458e85d72c9ba570d15160456d080b1dcf8198294c5e882943beee92857b1b.webp)  
Figure 5: PaLI Scaling performance across multiple languages (See Table 2), using the Crossmodal-3600 benchmark. Larger scale models are important for better performance in these languages, especially low resource ones. (Top) CIDEr scores computed using predictions in each language. (Bottom) For the six languages French, Hindi, Hebrew, Romanian, Thai and Chinese, we sample a 600-example subset and back-translate the non-English predictions to English, and computed the CIDEr score vs. the same English references.

We also trained a 5B PaLI model consisting of mT5-Large and ViT-e for additional datapoints. We evaluated this 5B model on two representative captioning and VQA benchmarks, COCO-Cap and OKVQA, and the results are shown in Table 12. We note that the training mixture and hyperparameters of this PaLI-5B checkpoint are slightly different from other PaLI sizes, but the results are still indicative and supportive of our conclusions regarding the value of joint scaling.

On COCO, the improvement from PaLI-3B to 5B (+2.1 CIDEr points) is slightly smaller than the improvement from PaLI-15B to 17B (+2.8). On OKVQA, it is likely that the benefit of having ViT-e cannot be exploited by the mT5-Large enc-dec as much as that by the mT5-XXL on VQA tasks, which require stronger language-understanding capabilities than Image Captioning tasks. In general, it is clear that scaling ViT still has much better return on investment (see the last column in Table 12), even for PaLI-5B where the ViT model is much larger than the encoder-decoder backbone. Note that we computed RoI as “improvement per 1B parameter”, using COCO and OKVQA numbers as performance indicators.

<table><tr><td>Model</td><td>Component</td><td>COCO-Cap @490 res</td><td>OKVQA @490 res</td><td>Improvement per 1B more params</td></tr><tr><td>PaLI-3B</td><td>mT5-Large &amp; ViT-G</td><td>145.4</td><td>52.4</td><td>-</td></tr><tr><td>PaLI-5B</td><td>mT5-Large &amp; ViT-e</td><td>147.5</td><td>53.8</td><td>+0.9 per 1B more ViT params (vs PaLI-3B)</td></tr><tr><td>PaLI-15B</td><td>mT5-XXL &amp; ViT-G</td><td>146.2</td><td>56.5</td><td>+0.2 per 1B more mT5 params (vs PaLI-3B)</td></tr><tr><td>PaLI-17B</td><td>mT5-XXL &amp; ViT-e</td><td>149.0</td><td>62.4</td><td>+2.2 per 1B more ViT params (vs PaLI-15B) +0.4 per 1B more mT5 params (vs PaLI-5B)</td></tr></table>

Table 12: Result on a 5B version of PaLI consisting of mT5-Large and ViT-e. Results on COCO-Cap and OKVQA with $490 \times 490$ are shown together with other sizes.

<table><tr><td>Model</td><td>TallyQA simple</td><td>TallyQA complex</td><td>Weighted average</td></tr><tr><td>PaLI-700M</td><td>66.9</td><td>55.6</td><td>62.4</td></tr><tr><td>PaLI-3B</td><td>72.0</td><td>56.7</td><td>65.9</td></tr><tr><td>PaLI-17B</td><td>76.2</td><td>65.5</td><td>71.9</td></tr></table>

Table 13: Result of 700M, 3B and 17B versions of PaLI on TallyQA (Acharya et al., 2019).

### C.3 ADDITIONAL ABLATIONS

Table 14 shows that initializing from unimodal checkpoint plays a critical role in PaLI's quality. Table 15 shows that freezing ViT during pretraining leads to an improvement in downstream finetuning on COCO.

Table 16 shows the effect of the non-English part of WebLI data. The table shows two sets of comparison for the pretraining data. 1) Using only the English subset of WebLI vs using only the whole WebLI. 2) Taking out the non-EN part of WebLI from the full mix vs using the full mix. This set of comparison results is performed with a 1.5B version of PaLI model, consisting of mT5-Large and ViT-L (with 300M parameters). This model has a similar parameter ratio (20% for ViT) compared with PaLI-17B (23%). Each model is pretrained to cover 200M of the data. All downstream benchmarks are fine-tuned and evaluated at $224 \times 224$ image resolution. The six non-En languages (6L) for XM-3600 are fr, hi, iw, ro, th and zh, and "7L" for xGQA are en, bn, de, id, ko, pt, ru, zh, both are the same as those included in Table 2 and Table 4. The takeaways are as follows:

\- (comparison 1, row #1 vs row #2) With only the English portion of WebLI, the model's multilingual captioning capability remains very low (as measured on XM-3600), even with further finetuning on COCO-35L. There is also a clear drop in cross-lingual VQA performance on xGQA.

\- (comparison 2, row #3 vs row #4) Taking away the multilingual part of WebLI from the full mixture, which still contains other translated multilingual/cross-lingual datasets (CC3M-35L, VQ2A-CC3M-35L, VQG-CC3M-35L), still has a significant impact on XM-3600 performance. On xGQA, because of the cross-lingual training source VQ2A-CC3M-35L, the impact of removing non-EN WebLI data is reduced but still apparent. With the non-EN WebLI data in the full mix, xGQA performance improves by +0.4 overall and is better than or equal to with only the WebLI-EN in every language.

\- Last but definitely not least, there is an interesting result: when training with all the languages of WebLI, the model is performing better on (English) COCO captions, compared to training with English-only WebLI (about +2 CIDEr points). This suggests that 1) the multilingual WebLI may contain extra images with richer objects and their descriptions compared with the English-only subset 2) the model may be able to exploit the shared linguistic structure across languages, benefiting from transfer learning across languages.

<table><tr><td>Model</td><td>Initialization</td><td>COCO (Karp. test)</td><td>XM-3600</td><td>TextVQA</td></tr><tr><td rowspan="2">PaLI-3B</td><td>From mT5-Large and ViT-G</td><td>141.4</td><td>93.8 (EN) / 42.5 (6L)</td><td>41.6</td></tr><tr><td>From scratch</td><td>72.8</td><td>22.1 (EN) / 10.1 (6L)</td><td>12.8</td></tr></table>

Table 14: Comparison between PaLI's initializing from existing unimodal checkpoints and initializing the parameter from scratch. The setup is the same as the main ablation result Table 6.

<table><tr><td>Model</td><td>ViT during finetuning</td><td>ViT during pretraining</td><td>COCO (Karp. test)</td></tr><tr><td rowspan="2">PaLI-3B</td><td rowspan="2">Fine-tuned</td><td>Frozen</td><td>139.3</td></tr><tr><td>Fine-tuned</td><td>138.8</td></tr><tr><td rowspan="2">PaLI-15B</td><td rowspan="2">Fine-tuned</td><td>Frozen</td><td>141.4</td></tr><tr><td>Fine-tuned</td><td>140.1</td></tr></table>

Table 15: Comparison of performance on COCO for Frozen versus fine-tuned ViT during a short period of pretraining. In this comparison, finetuning of COCO is performed at resolution $224 \times 224$.

### C.4 EVALUATION OF PALI'S VISUAL COMPONENT: VIT-E

Table 17 compares the ViT-e architecture with the smaller ViT-G and ViT-g architectures on vision only and vision-language tasks. The results suggest that V&L tasks could benefit more from scaling up the vision backbone, even on the high end. In Table 18, we fine-tune the pretrained ViT-e model on the ImageNet dataset, and then report the evaluation scores on several out-of-distribution test variants: ImageNet-v2, ObjectNet, and Real (Beyer et al., 2020). We follow the finetuning protocol of Zhai et al. (2022a), but use a $560 \times 560$ resolution. We evaluate the fine-tuned model at $644 \times 644$ (Touvron et al., 2019) (chosen according to a held-out $2\%$ of the training set), results are reported in Table 18. ViT-e achieves $90.9\%$ top-1 accuracy on ImageNet and shows clear benefits on the OOD benchmarks.

Since ViT-e is new and has not been evaluated in the prior work, we evaluate its standalone performance. For this, we perform supervised fine-tuning on standard classification tasks. Additionally, we perform LiT transfer (Zhai et al., 2022b) to evaluate the frozen representation quality in a zero-shot setup.

We follow LiT (Zhai et al., 2022b) to add zero-shot transfer capabilities to the (frozen) ViT-e model, the visual component of PaLI. More specifically, we tune a text encoder, when the ViT image encoder is frozen. We use the English subset of the WebLI dataset for the text encoder training, since all evaluation tasks in Table 19 are in English. These results highlight that going from ViT-g to ViT-e provides consistently better results. Notably, LiT with ViT-e achieves 84.9% zero-shot accuracy on the challenging out-of-distribution ObjectNet test set, setting the new state-of-the-art. The VTAB-Natural benchmark (Zhai et al., 2019) consists of seven diverse natural image datasets, for which LiT also benefits from ViT-e over ViT-g. Detailed results on each VTAB-Natural task are in Appendix C.6.

We also test multilingual performance using WebLI in this setting. We further perform LiT transfer using the same multilingual WebLI dataset as used to train PaLI, and use Crossmodal-3600 to evaluate the cross-lingual image-text retrieval performance. Figure 6 shows that LiT ViT-e pretrained on the English subset substantially outperforms the same model pretrained on the multilingual dataset. The same observation applies to a few languages that are similar to English, e.g. Spanish (es), French (fr), Italian (it). However, the multilingual model performs much better on most other languages, especially those with a non-latin script such as Chinese (zh), Japanese (ja), Korean (ko), and Hebrew (iw). On average (avg), the multilingual LiT ViT-e outperforms the English-only model by a large margin. More results could be found in Table 23. These results highlight the importance of having good multilingual benchmarks to measure the benefits of training models on diverse datasets such as WebLI.

### C.5 RESULTS ON TEXTCAPS, TEXTVQA AND VIZWIZ-QA WITHOUT DETECTED OCR AS INPUT

In the main text, we presented results on TextCaps, TextVQA, VizWiz-Cap, VizWiz-QA and ST-VQA with detected OCR strings as input. Following Kil et al. (2022), we order the OCR items based on their locations in the image, from top left to bottom right. We only include the OCR strings themselves, without the OCR-item locations provided by the API. GIT2 (Wang et al., 2022a) has demonstrated strong performance without the OCR input, while PaLI-17B shows the superiority of leveraging a specialized OCR system for a better recipe to solve these tasks.

<table><tr><td>Pretraining Data</td><td>XM-3600 (FT on COCO-35L)</td><td>COCO-Cap</td><td>xGQA (FT on VQAv2-13L)</td></tr><tr><td>only WebLI-en</td><td>86.0 (en) / 8.2 (6L)</td><td>132.2</td><td>40.6 (en) / 34.0 (7L)</td></tr><tr><td>only WebLI</td><td>87.2 (en) / 30.0 (6L)</td><td>134.3</td><td>42.8 (en) / 38.6 (7L)</td></tr><tr><td>WebLI-en &amp; rest of PaLI mix</td><td>91.2 (en) / 39.0 (6L)</td><td>135.3</td><td>44.9 (en) / 40.9 (7L)</td></tr><tr><td>Full PaLI mix</td><td>92.2 (en) / 41.9 (6L)</td><td>135.4</td><td>45.1 (en) / 41.3 (7L)</td></tr></table>

Table 16: Ablation studies on the effect of including the multilingual examples of WebLI on multi-cross-lingual benchmarks XM-3600 and xGQA. We also included the English benchmark COCO-Captions in the comparison. This set of comparison results is performed with a 1.5B version of PaLI model, consisting of mT5-Large and ViT-L (with 300M parameters).

<table><tr><td></td><td>INet-10</td><td>INet-25</td><td>COCO</td><td>VQAv2</td></tr><tr><td>ViT-g</td><td>84.5</td><td>85.4</td><td>-</td><td>-</td></tr><tr><td>ViT-G</td><td>84.9</td><td>85.6</td><td>146.2</td><td>82.9</td></tr><tr><td>ViT-e</td><td>85.2</td><td>85.8</td><td>149</td><td>83.4</td></tr></table>

Table 17: Impact of scaling ViT. For vision-only tasks, we report 10-shot and 25-shot accuracy on ImageNet. For vision-language tasks, ViT models are paired with the mT5-XXL model in PaLI and we report captioning (COCO) and VQA (VQAv2). For direct comparison, results with ViT-e on COCO and VQAv2 do not include the high resolution phase of pretraining.

<table><tr><td>Model</td><td>INet</td><td>INet-v2</td><td>ObjNet</td><td>Real</td></tr><tr><td>ViT-G</td><td>90.5</td><td>83.3</td><td>70.5</td><td>90.8</td></tr><tr><td>CoCa</td><td>91.0</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ViT-e</td><td>90.9</td><td>84.3</td><td>72.0</td><td>91.1</td></tr></table>

Table 18: ViT-e on ImageNet and OOD test sets.

Table 20 shows the results on TextCaps, TextVQA and VizWiz-QA without the detected OCR strings as input. PaLI slightly suffers without OCR input, while its performance remains close to the first version of GIT. This result may suggest that the significantly larger vocab of PaLI adds further difficulty to OCR string generation.

However, for VizWiz-QA, PaLI establishes SOTA performance without OCR input.

### C.6 DETAILED VTAB RESULTS

For the VTAB benchmark (Zhai et al., 2019), we follow the methodology outlined in (Zhai et al., 2022b). PaLI sets a new state-of-the-art zero-shot performance for the “natural” subset (see Table 21).

### C.7 Top 5 ACCURACY ON ZERO-SHOT IMAGENET DATASETS

Table 22 shows the Top 5 Accuracy results on Zero-shot evaluation on ImageNet Datasets.

### C.8 MORE ZERO-SHOT IMAGE-TEXT RETRIEVAL RESULTS ON CROSSMODAL-3600

Table 23 shows more zero-shot image-text retrieval results on Crossmodal-3600.

## D MODEL FAIRNESS, BIASES, AND OTHER POTENTIAL ISSUES

Models trained on web data are at risk of being biased or unfair due to biases in that data. A first step towards addressing those risks is being transparent about their existence, and then measuring them.

<table><tr><td>Model</td><td>INet</td><td>INet-v2</td><td>INet-R</td><td>INet-A</td><td>ObjNet</td><td>ReaL</td><td>VTAB-N</td></tr><tr><td>CLIP (Radford et al., 2021)</td><td>76.2</td><td>70.1</td><td>88.9</td><td>77.2</td><td>72.3</td><td>-</td><td>73.9</td></tr><tr><td>ALIGN (Jia et al., 2021)</td><td>76.4</td><td>70.1</td><td>92.2</td><td>75.8</td><td>72.2</td><td>-</td><td>-</td></tr><tr><td>BASIC (Pham et al., 2021)</td><td>85.7</td><td>80.6</td><td>95.7</td><td>85.6</td><td>78.9</td><td>-</td><td>-</td></tr><tr><td>CoCa (Yu et al., 2022)</td><td>86.3</td><td>80.7</td><td>96.5</td><td>90.2</td><td>82.7</td><td>-</td><td>-</td></tr><tr><td>LiT ViT-g (Zhai et al., 2022b)</td><td>85.2</td><td>79.8</td><td>94.9</td><td>81.8</td><td>82.5</td><td>88.6</td><td>74.7</td></tr><tr><td>LiT ViT-e (ours)</td><td>85.4</td><td>80.6</td><td>96.1</td><td>88.0</td><td>84.9</td><td>88.4</td><td>76.9</td></tr></table>

Table 19: Zero-shot transfer results of ViT-e on ImageNet, OOD test sets and VTAB-Natural datasets.

![](images/0ff484a4c88320f8835658fbc19e7eb6409fad8124458a8e294e882901ef6880.webp)

![](images/963b2e8f6112642acecc4f019ca7c677d0ab6562cf47a2a7640d6d4082121a18.webp)  
Figure 6: Zero-shot image-text retrieval results on all 36 languages of Crossmodal-3600. Top: image-to-text retrieval accuracy; bottom: text-to-image retrieval accuracy.

<table><tr><td rowspan="2">Method</td><td rowspan="2">OCR input?</td><td>TextCaps</td><td>TextVQA</td><td colspan="2">VizWiz-QA</td></tr><tr><td>test</td><td>test</td><td>test-dev</td><td>test-std</td></tr><tr><td>TAP (Yang et al., 2021)</td><td>Yes</td><td>103.2</td><td>53.97</td><td>-</td><td>-</td></tr><tr><td>GIT</td><td>No</td><td>138.2</td><td>59.75</td><td>68.0</td><td>67.5</td></tr><tr><td>GIT2</td><td>No</td><td>145.0</td><td>67.27</td><td>71.0</td><td>70.1</td></tr><tr><td>PaLI</td><td>No</td><td>135.4</td><td>58.80</td><td>71.6</td><td>70.7</td></tr><tr><td>PaLI</td><td>Yes</td><td>160.4</td><td>73.06</td><td>74.4</td><td>73.3</td></tr></table>

Table 20: Results on TextCaps, TextVQA and VizWiz-QA with and without detected OCR as input for PaLI

<table><tr><td></td><td>Caltech101</td><td>CIFAR-100</td><td>DTD</td><td>Flowers102</td><td>Pets</td><td>Sun397</td><td>SVHN</td><td>Mean</td></tr><tr><td>CLIP</td><td>92.8</td><td>77.5</td><td>55.7</td><td>78.3</td><td>93.5</td><td>68.4</td><td>51.0</td><td>73.9</td></tr><tr><td>LiT ViT-g</td><td>79.2</td><td>83.6</td><td>66.6</td><td>92.3</td><td>97.7</td><td>76.0</td><td>27.5</td><td>74.7</td></tr><tr><td>LiT ViT-e</td><td>79.8</td><td>90.4</td><td>68.8</td><td>91.2</td><td>98.1</td><td>76.3</td><td>33.8</td><td>76.9</td></tr></table>

Table 21: Accuracies for zero-shot evaluation of different VTAB “natural” tasks, and the average over these tasks. Note that CLIP is using OCR for the SVHN task (as opposed to LiT and PaLI, which do not use OCR).

To this end, we add a data card (Pushkarna et al., 2022) for WebLI and model card (Mitchell et al., 2019) for PaLI in Appendix G and F.

To understand the demographic properties of the data, we sample 112,782 (0.001% of the full data set, randomly sampled due to the limitations of the labeling tool, described next) examples and analyze both images and texts of the sampled data with the Know Your Data (KYD) tool. We use KYD to analyze the perceived gender presentation of image subjects (Schumann et al., 2021) along with gender expressed through pronouns in text. In the sampled images, 54% of people appear feminine presenting with 46% masculine presenting. In the sampled text, female pronouns (e.g., she, her) are used 30% of the time, male pronouns (e.g., he, him) 38% of the time, and they or them (either singular or plural) 31% of the time. We also analyze the perceived age of individuals appearing in the sampled images, resulting in the distribution displayed in Figure 7.

<table><tr><td>Model</td><td>INet</td><td>INet-R</td><td>INet-A</td><td>INet-sketch</td><td>INet-v2</td><td>ObjNet</td></tr><tr><td>PaLI-3B</td><td>84.31</td><td>90.05</td><td>55.04</td><td>76.47</td><td>78.49</td><td>53.71</td></tr><tr><td>PaLI-15B</td><td>84.78</td><td>90.91</td><td>59.00</td><td>76.81</td><td>79.54</td><td>55.29</td></tr><tr><td>PaLI-17B</td><td>86.18</td><td>91.51</td><td>62.72</td><td>79.30</td><td>80.71</td><td>58.35</td></tr></table>

Table 22: Top 5 accuracy results of Zero-shot image classification on ImageNet (Deng et al., 2009), ImageNet-R (Hendrycks et al., 2021a), ImageNet-A (Hendrycks et al., 2021b), ImageNet-Sketch (Wang et al., 2019b), ImageNet-v2 (Recht et al., 2019) and ObjectNet (Barbu et al., 2019).

<table><tr><td rowspan="2">Language</td><td colspan="3">Image-to-text</td><td colspan="3">Text-to-image</td></tr><tr><td>LiT ViT-g</td><td>LiT ViT-e</td><td>LiT ViT-e (multilingual)</td><td>LiT ViT-g</td><td>LiT ViT-e</td><td>LiT ViT-e (multilingual)</td></tr><tr><td>ar</td><td>5.28</td><td>26.58</td><td>39.69</td><td>2.80</td><td>18.46</td><td>32.60</td></tr><tr><td>bn</td><td>0.00</td><td>0.11</td><td>5.67</td><td>0.00</td><td>0.06</td><td>3.31</td></tr><tr><td>cs</td><td>18.19</td><td>39.25</td><td>44.03</td><td>11.24</td><td>27.35</td><td>35.24</td></tr><tr><td>da</td><td>26.44</td><td>48.92</td><td>50.75</td><td>14.07</td><td>34.43</td><td>38.48</td></tr><tr><td>de</td><td>37.83</td><td>58.42</td><td>58.53</td><td>23.61</td><td>43.25</td><td>46.50</td></tr><tr><td>el</td><td>1.56</td><td>13.47</td><td>29.03</td><td>0.39</td><td>5.46</td><td>20.92</td></tr><tr><td>en</td><td>51.22</td><td>51.78</td><td>42.11</td><td>46.24</td><td>47.07</td><td>40.63</td></tr><tr><td>es</td><td>41.81</td><td>57.50</td><td>55.22</td><td>30.29</td><td>47.71</td><td>46.55</td></tr><tr><td>fa</td><td>3.78</td><td>18.39</td><td>44.50</td><td>1.57</td><td>10.74</td><td>35.58</td></tr><tr><td>fi</td><td>14.14</td><td>29.42</td><td>32.64</td><td>6.59</td><td>16.91</td><td>21.80</td></tr><tr><td>fil</td><td>10.94</td><td>16.39</td><td>15.53</td><td>4.18</td><td>8.66</td><td>10.04</td></tr><tr><td>fr</td><td>38.28</td><td>57.06</td><td>52.61</td><td>28.02</td><td>45.20</td><td>43.47</td></tr><tr><td>hi</td><td>0.47</td><td>7.33</td><td>13.14</td><td>0.08</td><td>2.90</td><td>7.42</td></tr><tr><td>hr</td><td>15.86</td><td>34.47</td><td>38.31</td><td>8.80</td><td>22.72</td><td>29.55</td></tr><tr><td>hu</td><td>15.11</td><td>31.17</td><td>44.67</td><td>8.45</td><td>20.52</td><td>35.49</td></tr><tr><td>id</td><td>24.11</td><td>43.72</td><td>46.33</td><td>12.99</td><td>32.08</td><td>36.75</td></tr><tr><td>it</td><td>39.69</td><td>57.47</td><td>54.53</td><td>27.07</td><td>46.79</td><td>44.76</td></tr><tr><td>iw</td><td>1.75</td><td>9.11</td><td>38.67</td><td>0.86</td><td>3.99</td><td>29.39</td></tr><tr><td>ja</td><td>3.61</td><td>11.67</td><td>35.47</td><td>1.20</td><td>4.91</td><td>27.24</td></tr><tr><td>ko</td><td>1.78</td><td>6.00</td><td>36.11</td><td>0.35</td><td>3.14</td><td>25.95</td></tr><tr><td>mi</td><td>0.58</td><td>0.92</td><td>0.33</td><td>0.19</td><td>0.30</td><td>0.22</td></tr><tr><td>nl</td><td>37.47</td><td>51.67</td><td>52.14</td><td>27.26</td><td>44.08</td><td>43.79</td></tr><tr><td>no</td><td>26.53</td><td>49.69</td><td>49.17</td><td>14.61</td><td>35.59</td><td>37.35</td></tr><tr><td>pl</td><td>19.67</td><td>42.03</td><td>51.42</td><td>12.00</td><td>31.13</td><td>43.72</td></tr><tr><td>pt</td><td>33.92</td><td>50.81</td><td>49.19</td><td>23.58</td><td>42.97</td><td>42.73</td></tr><tr><td>quz</td><td>5.08</td><td>6.83</td><td>4.31</td><td>1.85</td><td>1.89</td><td>1.90</td></tr><tr><td>ro</td><td>17.94</td><td>30.08</td><td>37.75</td><td>10.15</td><td>20.06</td><td>28.82</td></tr><tr><td>ru</td><td>12.00</td><td>26.22</td><td>50.64</td><td>5.76</td><td>17.19</td><td>41.11</td></tr><tr><td>sv</td><td>25.50</td><td>51.00</td><td>53.22</td><td>15.11</td><td>38.80</td><td>40.66</td></tr><tr><td>sw</td><td>4.47</td><td>7.75</td><td>6.42</td><td>1.58</td><td>4.17</td><td>3.41</td></tr><tr><td>te</td><td>0.06</td><td>0.03</td><td>1.92</td><td>0.03</td><td>0.03</td><td>1.42</td></tr><tr><td>th</td><td>1.89</td><td>7.22</td><td>22.00</td><td>0.79</td><td>3.71</td><td>16.06</td></tr><tr><td>tr</td><td>10.72</td><td>31.28</td><td>39.50</td><td>4.73</td><td>20.42</td><td>31.47</td></tr><tr><td>uk</td><td>7.67</td><td>19.94</td><td>39.53</td><td>3.38</td><td>10.40</td><td>30.81</td></tr><tr><td>vi</td><td>3.08</td><td>11.44</td><td>27.08</td><td>0.98</td><td>6.22</td><td>21.28</td></tr><tr><td>zh</td><td>4.53</td><td>11.11</td><td>33.61</td><td>1.67</td><td>5.60</td><td>28.24</td></tr><tr><td>avg</td><td>15.64</td><td>28.23</td><td>35.99</td><td>9.79</td><td>20.14</td><td>28.46</td></tr></table>

Table 23: Image-to-text and text-to-image zero-shot retrieval results on all 36 languages of Crossmodal-3600. Models are trained following LiT (Zhai et al., 2022b) method with diverse visual backbones (ViT-g or ViT-e) and datasets (English or multilingual).

We consider all the effort above a first step, and know that it will be important to continue to measure and mitigate bias as we apply our model to new tasks. Deeper analysis will include the study of the model's recognition capabilities and potential biases observed towards specific attributes, e.g. related to gender, age, etc. and how scaling affects these observations.

![](images/5aeb7e38a78c9a929372dce879a859f8808ccc1c3096b5939d57ecf97ba7fb8c.webp)  
Figure 7: The distribution of ages recognized from the sampled images of WebLI.

## E LIMITATIONS

Despite good performance, our model has a number of limitations. For example, the model might not describe very thoroughly a complex scene with many objects because most of the source data does not have complex annotations. We have tried to mitigate this with the object-aware and localization aware queries, added to the data.

We also noticed that some of the multilingual capabilities are lost when fine-tuned on English-only data, which is consistent with other model fine-tuning behavior. Ideally these models should be fine-tuned on a mix of multiple datasets including multilingual ones.

There are limitations related to the evaluation procedures of the benchmarks. Since we are evaluating in the open-vocabulary generative setting, for example in VQA, the model might generate a correct response which is a synonym or a paraphrase of the target response and does not match the target exactly. In these cases the answer is counted as incorrect. Fixed-vocabulary approaches do not suffer from these issues, but are limited in generalization beyond the answers of a specific dataset. Further, in terms of evaluation, some benchmarks might need more comprehensive strategies to avoid evaluations with Western-centric bias. Multilingual models and benchmarks are a first step in that direction.

## F PALI MODEL CARD

Following Mitchell et al. (2019), we present the PaLI model card in Table 24.

<table><tr><td colspan="2">Model Summary</td></tr><tr><td>Model Architecture</td><td>PaLI is a multimodal sequence-to-sequence Transformer (Vaswani et al., 2017) model derived from the T5 (Raffel et al., 2020) encoder-decoder architecture. It takes text tokens and ViT (Dosovitskiy et al., 2021) dense image embeddings as inputs to an encoder and autoregressively predicts discrete text tokens with a decoder.</td></tr><tr><td>Input(s)</td><td>A pair of image and text.</td></tr><tr><td>Output(s)</td><td>Generated text.</td></tr><tr><td colspan="2">Usage</td></tr><tr><td>Application</td><td>The model is for research prototype and the current version is not available for the public.</td></tr><tr><td>Known Caveats</td><td>No.</td></tr><tr><td colspan="2">System Type</td></tr><tr><td>System Description</td><td>This is a standalone model.</td></tr><tr><td>Upstream Dependencies</td><td>No.</td></tr><tr><td>Downstream Dependencies</td><td>No.</td></tr><tr><td colspan="2">Implementation Frameworks</td></tr><tr><td>Hardware &amp; Software</td><td>Hardware: TPU v4 (Jouppi et al., 2020).Software: T5X (Roberts et al., 2022), JAX (Bradbury et al., 2018), Flaxformer (Heek et al., 2020)Details are reported in Section A.1.</td></tr><tr><td>Compute Requirements</td><td>Reported in Section A.1.</td></tr><tr><td colspan="2">Model Characteristics</td></tr><tr><td>Model Initialization</td><td>The model is initialized from pre-trained language (mT5) (Xue et al., 2021) and Vision Transformer (ViT) (Zhai et al., 2022a; Dosovitskiy et al., 2021) checkpoints.</td></tr><tr><td>Model Status</td><td>This is a static model trained on an offline dataset.</td></tr><tr><td>Model Stats</td><td>The largest PaLI model has 17B parameters, which consists of a 13B parameter mT5-XXL model and a 4B parameter ViT-e model. We have also trained 3B and 15B parameter models.</td></tr><tr><td colspan="2">Data Overview</td></tr><tr><td>Training dataset</td><td>The model is pre-trained on the following mixture of datasets: WebLI (Table 25), CC3M-35L (Sharma et al., 2018), VQ $^{2}$ A-CC3M-35L (Changpinyo et al., 2022a), Open Images (Kuznetsova et al., 2020), Visual Genome (Krishna et al., 2017) and Object365 (Shao et al., 2019). Details are reported in Section A.2.</td></tr><tr><td>Evaluation and Fine-tuning Dataset</td><td>• Vision + language tasks- Image captioning (English): COCO (Chen et al., 2015), NoCaps (Agrawal et al., 2019), TextCaps (Sidorov et al., 2020)- Image captioning (multilingual): Crossmodal-3600 (Thapliyal et al., 2022)- Visual question answering (English): VQAv2 (Goyal et al., 2017), OKVQA (Gui et al., 2021), TextVQA (Singh et al., 2019), VizWiz-QA (Gurari et al., 2018)- Visual question answering (multilingual): xGQA (Pfeiffer et al., 2022), MaXM (Chang-pinyo et al., 2022b)• Vision-only tasks- Image classification (fine-tuning): ImageNet (Deng et al., 2009), ImageNet-V2 (Recht et al., 2019), ObjectNet (Barbu et al., 2019), Real (Beyer et al., 2020)- Image classification (zero-shot): ImageNet (Deng et al., 2009), ImageNet-V2 (Recht et al., 2019), ImageNet-R (Hendrycks et al., 2021a), ImageNet-A (Hendrycks et al., 2021b), ImageNet-Sketch (Wang et al., 2019b), Object-Net (Barbu et al., 2019), Real (Beyer et al., 2020), VTAB (Zhai et al., 2019)• Language-only tasks- Natural language inference (English): Super-GLUE (Wang et al., 2019a)- Natural language inference (multilingual): XNLI (Conneau et al., 2018)- Question Answering (multilingual): XQuAD (Artetxe et al., 2020), TyDiQA (Clark et al., 2020)</td></tr></table>

Table 24: PaLI model card.

<table><tr><td colspan="2">Evaluation Results</td></tr><tr><td>Evaluation Results</td><td>Reported in Section 4.</td></tr><tr><td colspan="2">Model Usage &amp; Limitations</td></tr><tr><td>Sensitive Use</td><td>The model is capable of open-ended text generations. This model should not be used for any of the unacceptable language model use cases, e.g., generation of toxic speech.</td></tr><tr><td>Known Limitations</td><td>Reported in Section E.</td></tr><tr><td>Ethical Considerations &amp; Risks</td><td>Reported in Section D.</td></tr></table>

## G WEBLI DATASHEET

Following Gebru et al. (2021), we present the WebLI datasheet in Table 25.

<table><tr><td colspan="2">Motivation</td></tr><tr><td>For what purpose was the dataset created? Who created the dataset? Who funded the creation of the dataset?</td><td>The dataset was created to support vision-language research, such as the large-scale pre-training for image understanding, image captioning, visual question answering, object detection etc.</td></tr><tr><td>Any other comments?</td><td>No user data is included in the data source. Personally identifiable and privileged data are filtered out during the dataset construction.</td></tr><tr><td colspan="2">Composition</td></tr><tr><td>What do the instances that comprise the dataset represent (e.g., documents, photos, people, countries)?</td><td>Each instance is presented as an image and associated texts (alt-text, page title and OCR) collected from the web.</td></tr><tr><td>How many instances are there in total (of each type, if appropriate)?</td><td>There are 9,624,017,440 instances in total (about 260 TB in size).</td></tr><tr><td>Does the dataset contain all possible instances or is it a sample (not necessarily random) of instances from a larger set?</td><td>The dataset is built from the public web pages. It is not a complete set but rather a subset of the publicly available image-text pairs.</td></tr><tr><td>What data does each instance consist of?</td><td>Each instance consists of 20+ features. Most features are from public web pages; a few are from publicly available automatic services. The primary features are image pixels and the associated texts, including alt-text, page title and OCR. Other features include rich image and page meta information (e.g. URL, MIME type) and filter signals (attached to alt-text only).</td></tr><tr><td>Is there a label or target associated with each instance?</td><td>No.</td></tr><tr><td>Is any information missing from individual instances?</td><td>No.</td></tr><tr><td>Are relationships between individual instances made explicit?</td><td>There are no relationships between individual instances.</td></tr><tr><td>Are there recommended data splits?</td><td>There is only one split containing all the instances of the dataset.</td></tr><tr><td>Are there any errors, sources of noise, or redundancies in the dataset?</td><td>The dataset is built from the web and only applied a few filters. The data is noisy and redundant images or texts may exist.</td></tr><tr><td>Is the dataset self-contained, or does it link to or otherwise rely on external resources?</td><td>The dataset is self-contained.</td></tr><tr><td>Does the dataset contain data that might be considered confidential?</td><td>No.</td></tr><tr><td>Does the dataset contain data that, if viewed directly, might be offensive, insulting, threatening, or might otherwise cause anxiety?</td><td>The dataset likely contains data that might be considered offensive, insulting or threatening as the data is collected from the web. We use algorithmic methods and classifiers to remove sensitive / personal identifiable information (PII) / pornographic images.</td></tr><tr><td colspan="2">Collection Process</td></tr><tr><td>How was the data associated with each instance acquired?</td><td>Images, alt-text and meta information are from the public web. Text language identification and OCR annotation are done via publicly available automatic services.</td></tr><tr><td>What mechanisms or procedures were used to collect the data?</td><td>The data was collected using a variety of pipelines, software programs and publicly available automatic services to extract and filter images and texts.</td></tr><tr><td>If the dataset is a sample from a larger set, what was the sampling strategy?</td><td>The dataset is built from a subset of public web pages.</td></tr><tr><td>Over what timeframe was the data collected?</td><td>2021-2022</td></tr><tr><td>Were any ethical review processes conducted?</td><td>No.</td></tr><tr><td colspan="2">Preprocessing, cleaning, and labeling</td></tr><tr><td>Was any preprocessing, cleaning, or labeling of the data done (e.g., discretization or bucketing, tokenization, part-of-speech tagging, SIFT feature extraction, removal of instances, processing of missing values)?</td><td>The dataset is not annotated. Images which are identified as having adult content are excluded. Empty texts and texts (alt-text, page title and OCR) which are identified as PII are excluded. Images identified as having adult content, with improper shape, or with too many paired-texts are excluded.</td></tr><tr><td>Is the software used to preprocess, clean, or label the instances available?</td><td>No.</td></tr><tr><td colspan="2">Uses</td></tr><tr><td>Has the dataset been used for any tasks already?</td><td>Yes, we use the dataset for pre-training PaLI models.</td></tr><tr><td>Is there a repository that links to any or all papers or systems that use the dataset?</td><td>No.</td></tr><tr><td>What (other) tasks could the dataset be used for?</td><td>Vision-only tasks (image classification, object detection etc.), language-only tasks (question answering, natural language inference etc.) and vision+Language tasks (image captioning, visual question answering, image-text retrieval etc.).</td></tr><tr><td>Is there anything about the composition of the dataset or the way it was collected and preprocessed/cleaned/labeled that might impact future uses?</td><td>The dataset is in a stable version and will be refreshed in the future to follow data policies.</td></tr><tr><td>Are there tasks for which the dataset should not be used?</td><td>The dataset should not be used for training any of the unacceptable vision, language or vision-language model use cases, e.g., generation of toxic captions or inappropriate images.</td></tr><tr><td colspan="2">Distribution</td></tr><tr><td>Will the dataset be distributed to third parties outside of the entity (e.g., company, institution, organization) on behalf of which the dataset was created?</td><td>No.</td></tr></table>

Table 25: WebLI datasheet.
