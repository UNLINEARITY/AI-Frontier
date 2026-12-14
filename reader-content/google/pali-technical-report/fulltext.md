---
id: google:pali-technical-report
title: PaLI: A Jointly-Scaled Multilingual Language-Image Model
source_url: https://arxiv.org/abs/2209.06794v4
source_sha256: 1dcbf47c44eb2f1852bdeb23a696c7d38ff1f7fdf283c4fae2f754abd20fa1db
arxiv_id: 2209.06794
arxiv_version: v4
arxiv_eprint_sha256: 6c575d112711c8830607ae24667712e2fc84fdf2d789b1eeacbeac56ea3b6c8d
arxiv_main_tex: main.tex
---
# PaLI: A Jointly-Scaled Multilingual Language-Image Model

\
**Xi Chen,Xiao Wang,Soravit Changpinyo,AJ Piergiovanni,Piotr Padlewski**\
**Daniel Salz, Sebastian Goodman, Adam Grycner,Basil Mustafa,Lucas Beyer**\
**Alexander Kolesnikov,Joan Puigcerver, Nan Ding,Keran Rong, Hassan Akbari**\
**Gaurav Mishra,Linting Xue,Ashish Thapliyal,James Bradbury,Weicheng Kuo**\
**Mojtaba Seyedhosseini,Chao Jia,Burcu Karagol Ayan,Carlos Riquelme**\
**Andreas Steiner,Anelia Angelova,Xiaohua Zhai,Neil Houlsby,Radu Soricut**\
Google Research\

September 2022

**Abstract**

Effective scaling and a flexible task interface enable large language models to excel at many tasks. We present **PaLI** (**Pa**thways **L**anguage and **I**mage model), a model that extends this approach to the joint modeling of language and vision. PaLI generates text based on visual and textual inputs, and with this interface performs many vision, language, and multimodal tasks, in many languages. To train PaLI, we make use of large pre-trained encoder-decoder language models and Vision Transformers (ViTs). This allows us to capitalize on their existing capabilities and leverage the substantial cost of training them. We find that joint scaling of the vision and language components is important. Since existing Transformers for language are much larger than their vision counterparts, we train a large, 4-billion parameter ViT (ViT-e) to quantify the benefits from even larger-capacity vision models. To train PaLI, we create a large multilingual mix of pre-training tasks, based on a new image-text training set containing 10B images and texts in over 100 languages. PaLI achieves state-of-the-art in multiple vision and language tasks (such as captioning, visual question-answering, scene-text understanding), while retaining a simple, modular, and scalable design.

# 1 Introduction

Increasing neural network capacity has been a successful trend in the modeling of language and vision tasks. On the language side, models such as T5 \[59\], GPT-3 \[11\], Megatron-Turing \[68\], GLaM \[26\], Chinchilla \[36\], and PaLM \[20\] have shown significant advantages from training large Transformers on large amounts text data. On the vision side, CNNs \[50, 39, 46\], Vision Transformers \[25\], and other models \[73, 62\] have seen similar benefits from scale \[92\], albeit to a lesser extent than in language. Language-and-vision modeling has followed a similar trend, e.g., SimVLM \[83\], Florence \[89\], CoCa \[88\], GIT \[80\], BEiT-3 \[82\], and Flamingo \[4\].

We introduce PaLI, a model that performs image-only, language-only, and image+language tasks across many languages, using a single “image-and-text to text” interface. A key characteristic of PaLI is a more balanced parameter share between the language and vision components, with more capacity to the vision backbone yielding large gains in performance. Another key ingredient to PaLI is the reuse of large unimodal backbones for language and vision modeling, in order to transfer existing capabilities and reduce training cost. On the language side, we reuse the 13B-parameter model mT5-XXL \[85\], which already packages language understanding and generation capabilities. We show that these capabilities are maintained and extended into a multimodal setting. On the vision side, in addition to reusing the 2B-parameter ViT-G model \[92\], we train a 4B-parameter model, which we call ViT-e (“enormous”). ViT-e achieves good performance on image-only tasks, such as 90.9% ImageNet fine-tuning, and 84.9% on ObjectNet \[6\].

We find benefits from jointly scaling both the vision and the language components, with vision providing a better return on investment (accuracy improvement per parameter/FLOP). As a result, the capacity of our largest PaLI model, PaLI-17B, is distributed relatively equitably between the two modalities, with the ViT-e component accounting for about 25% of the total parameter count. This is not always the case for prior work in large-capacity vision and language modeling \[80, 4\], due to the prior scale mismatch between vision and language backbones. We enable knowledge-sharing between multiple image and/or language tasks by casting them into a generalized VQA-like task. We frame all tasks using an “image+query to answer” modeling interface, in which both the query and answer are expressed as text tokens. This allows PaLI to capitalize on transfer learning across tasks, and enhance language-and-image understanding capabilities in a wide range of vision and language problems: image captioning, visual question-answering, scene-text understanding, and others (Figure 3.1).

To train PaLI-17B, we build a new high-volume image-and-language dataset WebLI, which consists of 10 billion images and tens of billions of image-text pairs. Importantly, the WebLI dataset contains text in over 100 languages. By training the model to perform multimodal tasks in many languages, we greatly increase the task diversity, and test the model’s ability to effectively scale both across tasks and across languages. As a reference for future usage, we provide a data card to report information about the WebLI and its construction.

PaLI-17B achieves state-of-the-art (SOTA) results on multiple benchmarks, outperforming some strong models. Specifically, PaLI outperforms recent and concurrent models on the long-standing COCO Captioning benchmark \[17\], with **149.1** CIDEr score on the Karpathy split \[44\]. PaLI also achieves a new SOTA of **84.3%** on VQAv2 \[29\] while using an open-vocabulary text generative setting that is similar to Flamingo \[4\]. This result outperforms even models evaluated in a fixed-vocabulary classification setting, e.g. CoCa \[88\], SimVLM \[83\], BEiT-3 \[82\]. Last but not least, our work provides a scaling roadmap for future multimodal models. Our results support the conclusion that scaling the components of each modality yields better performance compared to more skewed alternatives. Model scaling is also important for language-image understanding in multiple languages. In summary, our contributions are the following:

- We design a simple, modularized and scalable sequence-to-sequence learning architecture that can be efficiently trained by reusing existing Transformer-based unimodal checkpoints.

- We perform joint scaling on both the language and vision components for a wide range of parameters, and show no saturation of performance on both components for the largest model size we consider, PaLI-17B. More importantly, we show that multimodal performance greatly benefits from scaling the vision component beyond the previous-largest ViT, which provides a scaling roadmap for future vision & language models.

- We empirically validate that a mixture-of-objectives benefits the performance of large vision & language models.

- We scale up pre-training data to include over 100 languages, and train a large-capacity multilingual multimodal model. We show that a properly-scaled model can handle well a large number of languages, while still achieving SOTA performance on English-only tasks.

# 2 Related Work

Pre-trained models have proven effective in both vision \[25, 92\] and language \[59, 11\] tasks. Image-text pre-training has also become the default approach to tackle V&L tasks \[71, 18, 94, 19, 38\]. While benefiting from the text representation and generation capabilities of the Transformer architecture, some of these vision-language models rely on external systems (such as Fast(er) R-CNN \[61\]) to provide detected object names and the related precomputed dense features. Such reliance limited the capability to scale up the model and performance. With the introduction of Vision Transformers \[25\], vision and language modalities can be jointly modeled by transformers in a more scalable fashion \[89, 88, 80, 4\].

One approach for image-text pre-training is contrastive learning  \[58, 40\].  Zhai et al. \[93\] show that with a pre-trained and locked vision model, one needs to train only a paired text encoder model to get good language embeddings. Yuan et al. \[89\] extend contrastively pre-trained models to more downstream tasks with task-specific adaptations. Beside image and language, MERLOT \[90\] has found success in video understanding and reasoning through video-language pretraining. Another approach is to train vision-language models to generate text autoregressively \[24, 77\]. This approach has the advantage of a unified formulation of vision-language tasks as a text generation problem \[19, 81, 55\]. In \[19\], the vision-language model is trained to recover masked text. SimVLM \[83\] propose an image-language pre-training approach leveraging a prefix language modeling objective. The unified framework OFA \[81\] extends the generation capability to include text to image generation. Concurrent with our work, Unified-IO \[49\] further scaled up the number of objectives and tasks and demonstrated decent performance across the board through only multi-task pre-training without task-specific fine-tuning.

Recent works explore joint vision and language modeling with increased model capacity. CoCa \[88\] pre-trains a 2.1B image-text encoder-decoder model jointly with contrastive loss and generative loss. GIT \[80\] trains a model consisting of a single image encoder and a text decoder with a captioning (generative) loss, where the image encoder is pre-trained with contrastive loss. In their latest version, GIT2, the model size is scaled up to 5.1B, with the majority of parameters on the vision side (4.8B). BEiT-3 \[82\] presents an architecture with vision, language, and vision-language experts, operating with a shared multi-head self-attention followed by a switch for “expert” modules, resulting in a 1.9B model trained from scratch on a variety of public image, text and image-text datasets. Flamingo \[4\] is built upon a 70B language model \[36\] as a decoder-only model whose majority of parameters are frozen in order to preserve language-generation capabilities, along with a 435M vision encoder.

Vision-language pre-training also benefits from automatically mined and filtered large-scale datasets such as Conceptual Captions (CC3M) and CC12M \[66, 12\], with 3 and 12 million image-text pairs, respectively. With more relaxed filtering, LEMON \[38\] collected a larger dataset with 200M examples, which is further expanded to 800M examples in GIT \[80\]. For better scaling the model, larger, noisier datasets such as the ALIGN dataset (1.8B) \[40\] have been constructed, which has benefited SimVLM \[83\] and CoCa \[88\]. While these image-text datasets have fueled the foundational V&L models with state-of-the-art performance, they are English-only, and there has been limited attempts to create datasets not English-centric and unlock the multilingual capability of these models.

# 3 The PaLI Model

## 3.1 Architecture

With PaLI, we aim to perform both unimodal (language, vision) and multimodal (language and vision) tasks. Typically, many of these tasks are best handled by different models. For instance, image classification, and many formulations of VQA, require predicting elements from a fixed set, while language-only tasks and image captioning require open-vocabulary text generation. Similar to the recent work OFA \[81\] and a concurrent work \[49\], we resolve this by using a sufficiently general interface for all tasks considered: the model accepts as input an image and text string, and generates text as output. The same interface is used both during pre-training and fine-tuning. Since all tasks are performed with the same model, i.e. we have no tasks-specific parameters or “heads”, we use text-based prompts to indicate to the model which task to perform.

![](images/d9bb34ffb07bad5648bf83d41f6d90777d6b60e815442b812ddf78c78e553341.webp)

Figure 1: The PaLI main architecture is simple and scalable. It uses an encoder-decoder Transformer model, with a large-capacity ViT component for image processing.

Figure 3.1 shows a high-level schematic of the model architecture. At its core, PaLI has a text encoder-decoder Transformer \[75\]. To include vision as input, the text encoder is fed with a sequence of visual “tokens”: output patch features of a Vision Transformer which takes as input an image. No pooling is applied to the output of the Vision Transformer before passing the visual tokens to the encoder-decoder model via cross-attention. We reuse previously trained unimodal checkpoints. For the text encoder-decoder, we reuse pre-trained mT5 \[85\] models, while for the image encoder, we reuse large vanilla ViT models \[25, 92\].

**The visual component**  We introduce and train the largest vanilla ViT architecture to date, named **ViT-e**. ViT-e has the same architecture and uses the same training recipe as the 1.8B parameter ViT-G model \[92\], while scaling to 4B parameters. The only other difference is that we apply learning rate cool-down twice, once with and once without inception crop augmentation, and average (“soup”) the weights of the two models as in Wortsman et al. \[84\]. While the scaling laws have been studied in both the vision domain and the language domain, scaling behaviour is less explored in combined vision and language models. Scaling up vision backbones leads to saturating gains on classification tasks such as ImageNet \[92\]. We further confirm this, observing that ViT-e is only marginally better than ViT-G on ImageNet (Table 17). However, we observe substantial performance improvements from ViT-e on vision-language tasks in PaLI(Section 4). For example, ViT-e yields almost three additional CIDEr points over ViT-G on the COCO captioning task. This hints towards future headroom for vision-language tasks with even larger ViT backbones.

#### The language component

We adopt the mT5 \[85\] backbone as our language component. We experiment using the pre-trained mT5-Large (1B parameters) and mT5-XXL (13B parameters), from which we initialize the language encoder-decoder of PaLI. We train on a mix of many tasks, including pure language understanding tasks (Section A.2). This helps avoid catastrophic forgetting of the mT5’s language understanding and generation abilities. As a result, PaLI-17B continues to achieve similar levels of language-understanding accuracy on both the English benchmarks \[78\] and across languages measured by the XTREME benchmark \[37\] (Section 4).

#### The overall model

Three model sizes are considered (Table 7): 1) PaLI-3B, where the language component is initialized from mT5-Large \[85\] (1B parameters), and the vision component is ViT-G \[92\] (1.8B parameters). 2) PaLI-15B, where the language component is initialized from mT5-XXL \[85\] (13B parameters), and the vision component is ViT-G (1.8B parameters). 3) PaLI-17B, where the language model is initialized from mT5-XXL, and the vision component is the newly-trained ViT-e model (4B parameters).

## 3.2 Data

#### WebLI Dataset

Scaling studies for deep learning show that larger models require larger datasets to train effectively \[36, 43, 92\]. To unlock the potential of multilingual image-language pre-training, we introduce WebLI, a multilingual image-language dataset built from images and texts available on the public web. WebLI scales up the image language data collection from English-only datasets to 109 languages, which enables us to pre-train PaLI multilingually, and perform downstream tasks across many languages. The data collection process is similar to those reported in \[40, 93\]. Due to the abundance of multilingual content on the internet, the collection process for the WebLI dataset can be scaled to cover 10 billion images and 12 billion alt-texts. In addition to annotation with web text, we use publicly available automatic service to extract OCR annotations on all images, resulting in 29 billion image-OCR pairs. To balance quality and retain scale, we filter the dataset to the highest quality subset retaining only the top 10% scoring of the original WebLI image-text pairs (about 1B examples), which we use to train PaLI. Examples and statistics for the WebLI corpus and a complete datasheet \[56\] are shown in Appendix B (Figure 4) and G.

#### Training mixture

To accommodate diverse tasks in the image-language space, we train PaLI using a mixture of eight pre-training tasks. This mixture is designed to span a range of general capabilities useful for downstream tasks. **Span corruption on text-only data** uses the same technique described by Xue et al. \[85\] on text-only examples. **Split-captioning on WebLI alt-text data** is inspired by the pre-training objective of Wang et al. \[83\], and works by splitting each alt-text string randomly into two parts, $\langle\mathrm{cap_1}\rangle$ and $\langle\mathrm{cap_2}\rangle$, used for input and target, respectively. **Captioning on CC3M-35L** with the alt-text string in language $\langle\mathrm{lang}\rangle$ as the target, based on the Conceptual Captions \[66\] training data and machine translated alt-texts. **OCR on WebLI OCR-text data** uses the concatenation of the annotated OCR texts in language $\langle\mathrm{lang}\rangle$ \[45\] produced by publicly available automatic service for the input image. **English and Cross-Lingual VQA** is $\mathrm{VQ}^{2}\!\mathrm{A}$-CC3M \[13\], translated in the same way as CC3M-35L. Note that we use English answers in all instances here, as the English-native answers for VQA are often short and too prone to errors to perform out-of-context automatic translation. **English and Cross-Lingual visual question generation (VQG)** is also based on native and translated $\mathrm{VQ}^{2}\!\mathrm{A}$-CC3M-35L VQA triplets. Similarly, we use only English answers here. **English-only Object-Aware (OA) VQA** is based on VQA triplets derived from automatically-produced, non-exhaustive object labels, inspired by Piergiovanni et al. \[54\]. The QA pairs include listing all the objects in the image and whether a subset of objects are in the image. To create these examples, we require object-level annotations, for which we use Open Images \[48\]. **Object detection** is a generative object-detection task inspired by Chen et al. et al. \[15, 16\].

We specify each task using a training data source and a template-based prompt, and train the model using a language-model–style teacher forcing \[28\] with a standard softmax cross-entropy loss. The coefficients for the training mixture are empirically determined, with 1.6B total examples in the mixture (Appendix A.2). The whole mixture is slightly smaller and designed to be cleaner than the datasets used in SimVLM (1.8B), CoCa (1.8B), and Flamingo (2.3B). However, unlike the aforementioned datasets, examples in our 1.6B dataset follow a long-tailed distribution over the 100+ languages covered. To prevent leakage between the pre-training examples and the downstream benchmarks. WebLI has undergone near de-duplication \[40\] of the images against the train, validation, and test splits of 68 common vision/vision-language datasets. For other datasets in the mixture, we performed the same de-duplication against all the downstream tasks.

## 3.3 Model Training

All PaLI variants are trained for one epoch over the entire pre-training dataset (1.6B) with 224$\times$224 image resolution. Only the parameters of the language component are updated, the vision component is frozen, which is beneficial (Sec. 4.6). For the largest model, PaLI-17B, we perform an additional high-res (588$\times$588) phase similar to previous works \[58, 89, 88\]. This phase is only for 10k steps, covering 10M examples in total, with all the parameters of PaLI updated. More details for training PaLI and the ViT-e backbone are in Appendix A.1.

# 4 Experiments

We fine-tune and evaluate PaLI-3B and PaLI-15B checkpoints at 490$\times$490 resolutions. For PaLI-17B, unless otherwise stated, the checkpoint produced by the two-phase pre-training is fine-tuned and evaluated at 588$\times$588 resolution. For all the benchmarks, cross-entropy loss is used for fine-tuning.

## 4.1 Image Captioning

We fine-tune on **COCO Captions** \[17\] on the widely adopted Karpathy split \[44\]. PaLI outperforms the latest SOTA trained with cross-entropy loss \[82\], and establishes a new high of CIDEr score \[76\] at 149.1 (Table 1) for models without CIDEr-optimization. **NoCaps** \[2\] is an evaluation benchmark for image captioning that has similar style to COCO, but targets many more visual concepts than those included in the COCO. We follow previous works by evaluating NoCaps using a model fine-tuned on COCO. PaLI-17B achieves a 124.4 CIDEr score on test, comparable to the recent result of 124.8 from GIT2 \[80\]. GIT2 achieves 124.2, 125.5, 122.3 on in-domain, near-domain, and out-of-domain splits of the NoCaps test set, respectively. PaLI-17B achieves 121.1, 124.4 and 126.7, respectively. This suggests that for PaLI-17B, the domain transfer from COCO to NoCaps is slightly sub-optimal compared with models pre-trained with English only. Nevertheless, PaLI-17B outperforms all prior models on recognizing and describing long-tail objects outside of COCO’s domain. **TextCaps** \[69\] focuses on captioning for images containing text. **VizWiz-Cap** \[32\] contains images taken by people who are blind, which also involves scene-text understanding. We fine-tune on TextCaps and VizWiz-Cap using OCR strings generated by publicly available automatic service, similar to the protocol used in \[87\]. Further details, including results evaluating PaLI-17B without OCR as input, are provided in Appendix C.5.

|  | COCO |  | NoCaps |  | TextCaps |  | VizWiz-Cap |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 Model | Karpathy-test |  | val | test |  | val | test |  | test-dev | test-std |  |
| LEMON (0.7B) | 139.1 |  | 117.3 | 114.3 |  | \- | \- |  | \- | \- |  |
| SimVLM | 143.3 |  | 112.2 | 110.3 |  | \- | \- |  | \- | \- |  |
| CoCa (2.1B) | 143.6 |  | 122.4 | 120.6 |  | \- | \- |  | \- | \- |  |
| GIT (0.7B) | 144.8 |  | 125.5 | 123.4 |  | 143.7 | 138.2 |  | 113.1 | 114.4 |  |
| GIT2 (5.1B) | 145.0 |  | **126.9** | **124.8** |  | 148.6 | 145.0 |  | 119.4 | 120.8 |  |
| OFA (0.9B) | 145.3 |  | \- | \- |  | \- | \- |  | \- | \- |  |
| Flamingo (80B) | 138.1 |  | \- | \- |  | \- | \- |  | \- | \- |  |
| BEiT-3 (1.9B) | 147.6 |  | \- | \- |  | \- | \- |  | \- | \- |  |
| PaLI-3B | 145.4 |  | 121.1 | \- |  | 143.6 | \- |  | 117.2 | \- |  |
| PaLI-15B | 146.2 |  | 121.2 | \- |  | 150.1 | \- |  | 121.7 | \- |  |
| PaLI-17B | **149.1** |  | **127.0** | **124.4** |  | **160.0** | **160.4** |  | **123.0** | **124.7** |  |

#### Multilingual captioning on Crossmodal-3600

Following Thapliyal et al. \[72\], we fine-tune PaLI models on COCO-35L, which is COCO captions translated into 35 languages similar to CC3M-35L, before evaluating on Crossmodal-3600. We used the checkpoints pre-trained at 224$\times$224 resolution and fine-tuned on COCO-35L at the same resolution. We normalize the unicode, tokenize, and remove all punctuation before calculating CIDEr scores. For languages without word boundaries such as Chinese, Japanese, Korean and Thai, a neural model is used for segmenting the text. To illustrate the range of improvements over a variety of language families with different scripts and different resources, we use seven languages in Table 2 to show their exact CIDEr scores, in addition to the 35-language average score. PaLI outperforms previous SOTA by large margins. Note that due to different linguistic structures, the variance of CIDEr scores across different languages does not indicate lower quality of prediction on certain languages. In Appendix C.2, we back-translate the non-English predictions to English, and demonstrated that the capability of PaLI on both English and other languages is rather consistent.

| Model |  | en | fr | hi | iw | ro | th | zh | 35-lang avg. |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Thapliyal et al. \[72\] (0.8B) |  | 57.6 | 40.9 | 20.6 | 16.1 | 13.9 | 35.5 | 19.8 | 28.9 |
| PaLI-3B |  | 92.8 | 68.6 | 30.3 | 39.2 | 30.3 | 65.9 | 32.2 | 47.0 |
| PaLI-17B |  | **98.1** | **75.5** | **31.3** | **46.8** | **35.8** | **72.1** | **36.5** | **53.6** |

## 4.2 Visual Question Answering

All the VQA fine-tuning experiments in this paper are performed in the open-vocabulary setting using the 250k mT5 \[85\] vocabulary (Table 3). Most prior works, e.g. SimVLM \[83\], CoCa \[88\] and BEiT-3 \[82\], use the VQA-as-classification setting, where the best answer among a predefined set (usually of size 3k) needs to be selected. Note that the VQA-as-open-generation setting is challenging because: (1) The generated text is directly compared to the desired answer and only an exact match is counted as accurate. (2) The PaLI vocabulary covers 100+ languages and is significantly larger than both those used in the classification setting, and those used by previous single-language open-generation models \[4, 80\].

|  | VQAv2 |  | OKVQA |  | TextVQA |  | VizWiz-QA |  | ST-VQA |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 Method | test-dev | test-std |  | val |  | val | test |  | test-dev | test |  | val | test |
| SimVLM | <span style="color: gray">80.03</span> | <span style="color: gray">80.34</span> |  | \- |  | \- | \- |  | \- | \- |  | \- | \- |
| CoCa (2.1B) | <span style="color: gray">82.3</span> | <span style="color: gray">82.3</span> |  | \- |  | \- | \- |  | \- | \- |  | \- | \- |
| GIT (0.7B) | 78.56 | 78.81 |  | \- |  | 59.93 | 59.75 |  | 68.0 | 67.5 |  | 69.1 | 69.6 |
| GIT2 (5.1B) | 81.74 | 81.92 |  | \- |  | 68.38 | 67.27 |  | 70.97 | 70.1 |  | 75.1 | 75.8 |
| OFA (0.9B) | <span style="color: gray">82.0</span> | <span style="color: gray">82.0</span> |  | \- |  | \- | \- |  | \- | \- |  | \- | \- |
| Flamingo (80B) | 82.0 | 82.1 |  | 57.8$^*$ |  | 57.1 | 54.1 |  | 65.7 | 65.4 |  | \- | \- |
| BEiT-3 (1.9B) | <span style="color: gray">84.2</span> | <span style="color: gray">84.0</span> |  | \- |  | \- | \- |  | \- | \- |  | \- | \- |
| KAT | \- | \- |  | 54.4 |  | \- | \- |  | \- | \- |  | \- | \- |
| Mia | \- | \- |  | \- |  | \- | **<span style="color: gray">73.67</span>**$^\dagger$ |  | \- | \- |  | \- | \- |
| PaLI-3B | 81.4 | \- |  | 52.4 |  | 60.12 | \- |  | 67.5 | \- |  | 67.5 | 69.7 |
| PaLI-15B | 82.9 | \- |  | 56.5 |  | 65.49 | \- |  | 71.1 | \- |  | 73.2 | 76.5 |
| PaLI-17B | **84.3** | **84.3** |  | **64.5** |  | **71.81** | 73.06 |  | **74.4** | **73.3** |  | **77.1** | **79.9** |

On **VQAv2**, PaLI achieves 84.3 accuracy on VQAv2, and outperforms previous SOTA as follows: (1) By +2.2 accuracy points on the open-vocabulary generation setting, compared to Flamingo \[4\]. (2) By +0.3 accuracy points when compared against the best result on the closed-vocabulary classification setting, BEiT-3 \[82\]. **OKVQA** requires external knowledge to answer its questions, that is, knowledge not directly present in the image input, and instead needs to be indirectly inferred by the model. PaLI-17B achieves 64.5 accuracy, pushing SOTA for the pretrain-finetune setup higher by 10.1 accuracy points, compared to KAT \[30\] at 54.4 accuracy. The best result for the 32-shot learning setup is from Flamingo \[4\] at 57.8 accuracy. The results from Flamingo and PaLI-17B suggest that leveraging external knowledge does not necessarily require specific training, and instead can be achieved with generic large-capacity models trained on large amounts of data. **TextVQA** \[70\], **VizWiz-QA** \[31\] and **ST-VQA** \[9\] require the ability to perform question answering in the presence of text in the input image. We fine-tune using OCR strings generated by publicly available automatic service, similar to the protocol in TAP \[87\] and Mia \[57\]. Evaluation on TextVQA and VizWiz-QA without OCR as input is provided in Appendix C.5.

**Cross-lingual and Multilingual VQA on xGQA and MaXM** Both xGQA \[52\] and MaXM \[14\] are test-only VQA benchmarks that require multilingual understanding of visual questions. The setting in xGQA is cross-lingual (English-answers only), whereas for MaXM it is multilingual (answer in the same language as the question). We evaluate PaLI-17B pre-trained at 224 image resolution and fine-tuned on the native and translated VQAv2 \[29\] (the Karpathy train split) in the 13 languages covered by xGQA and MaXM (VQAv2-13L) at 378 resolution. Table 4 shows significant gains on both benchmarks across all languages.

|  | xGQA |  | MaXM |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-9 Model | en | bn | de | id | ko | pt | ru | zh |  | en | fr | hi | iw | ro | th | zh |
| MPT | 41.5 | 38.6 | 40.5 | 39.5 | 38.7 | 39.8 | 39.5 | 39.5 |  | 36.6 | 36.2 | 55.1 | 40.6 | 42.3 | 50.0 | 30.3 |
| PaLI-17B | **54.2** | **50.0** | **52.2** | **50.6** | **50.4** | **51.3** | **50.3** | **50.6** |  | **56.4** | **46.4** | **67.3** | **60.0** | **57.4** | **65.6** | **46.9** |
|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |

## 4.3 Language-understanding Capabilities

Since PaLI is pre-trained with a diverse mixture of multimodal tasks with image and text data, it raises the question on whether it would “forget” its language modeling capability, and therefore exhibit inferior performance on language-understanding tasks compared to its unimodal starting checkpoint (mT5-XXL in the case of PaLI-17B). Therefore, we compare mT5-XXL and PaLI-17B on a range of language understanding benchmarks, including the English-only SuperGLUE benchmark \[78\], as well as three multilingual benchmarks from the XTREME \[37\]: XNLI \[22\], which is a textual entailment task covering 14 languages, XQuAD \[5\] and TyDiQA-GoldP \[21\], which are both question-answering tasks covering 10 and 11 languages, respectively. For the three XTREME benchmarks, we evaluate in the zero-shot (ZS) transfer setting, whereas for SuperGLUE the models are fine-tuned (FT). Table 11 in Appendix C.1 summarizes the results. Despite the pre-training mixture heavily favoring the V&L tasks, PaLI-17B is able to maintain a high-level of language-understanding capabilities for English, and it is on-par with the state-of-the-art mT5-XXL checkpoint on the XTREME benchmarks.

## 4.4 Zero-shot Image Classification

We evaluate the PaLI checkpoints (without high-res phase) at 224$\times$224 resolution on ImageNet and ImageNet OOD evaluation sets: ImageNet \[23\], ImageNet-R \[34\], ImageNet-A \[35\], ImageNet-Sketch \[79\], ImageNet-v2 \[60\] and ObjectNet \[6\]. We use the same interface as for all other tasks. Instead of training a classifier on top of PaLI, we condition on the image and use PaLI’s decoder to score strings corresponding to each class directly. (See Appendix C.8 for details) The top-1 accuracies are presented in Table 5, where it clearly shows that PaLI-17B is significantly better than smaller variants. We are not aware of any previous work for large scale zero-shot evaluation on ImageNet with a generative model. However, PaLI with a zero-shot setting outperforms the 1-shot learning result from Flamingo \[4\].

| Model (ImageNet data) | INet | INet-R | INet-A | INet-Sketch | INet-v2 | ObjNet |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Flamingo-80B (**1-shot)** | 71.9 | \- | \- | \- | \- | \- |  |
| Flamingo-80B (**5-shot)** | 77.3 | \- | \- | \- | \- | \- |  |
| PaLI-3B (**0-shot)** | 70.06 | 80.15 | 37.92 | 61.11 | 62.55 | 38.87 |  |
| PaLI-15B (**0-shot)** | 70.27 | 81.21 | 41.16 | 61.03 | 62.81 | 39.51 |  |
| PaLI-17B (**0-shot)** | **72.11** | **81.97** | **44.70** | **63.83** | **64.46** | **42.62** |  |

![](images/bf25f717d38a5d7f5bb5f15f6ecbc44e9a08c5eff1af496c7e607338d27d89b3.webp)

Figure 2: PaLI scaling for a number of tasks. We report CIDEr scores for captioning tasks, and accuracy scores for VQA tasks. Both scaling the language side (from 1B to 13B parameters) and the vision side of the model (from 2B to 4B parameters) yield improvements across all tasks. The results represented by solid bars are from the standard 224<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math>224 resolution pre-training. The empty orange bars correspond to PaLI-17B checkpoints with the high resolution pre-training phase.

## 4.5 Model Scaling

Due to the modular architecture, the image and language components of PaLI can be scaled independently. We demonstrate that jointly scaling the capacity of both components leads to performance improvements. Figure 2 quantifies this improvement across seven V&L benchmarks where we have also evaluated the PaLI-17B checkpoint without the high resolution pre-training phase for fair comparison. These improvements are noticeable both when scaling the language-model capacity (from L to XXL), and the vision-model capacity (from ViT-G to ViT-e). Figure 2 also shows that scaling the visual component is important: when scaling from a ViT-G to a ViT-e model, although the overall model size is increased by only about 13% (+2B parameters), the average performance improvement over all seven benchmarks (additional +3.2) is larger than the one obtained with much larger increases in the capacity of the language model (+3.1) which takes more parameters (+12B). The high-resolution pre-training phase at 588$\times$588 resolution brings an additional +2.0 points, which also indicates the potential of scaling up the vision component of the model. This observation also resonates with the significant improvement from PaLI-15B to 17B on generative ImageNet zero-shot classification (Table 5). Table 12 shows the results of a 5B version of PaLI with mT5-L and ViT-e on two benchmarks, which also resonates with the finding of the benefit of joint scaling. For context, in prior work, V&L scaling is usually conducted at lower model capacity: for instance, CoCa \[88\] scales up to 2.1B parameters, or scaling is done primarily via the language-modeling backbone, e.g. Flamingo \[4\] scales the text backbone to 80B but the image backbone remains at 435M. Finally, on the Crossmodal-3600 benchmark, we show that scale has a large impact on multilingual performance as well (Figure 5 in the Appendix).

## 4.6 Ablation studies

We examine the composition of the task mixture and demonstrate the effectiveness of our multiple-objective mixture design. To this end, we pre-train a PaLI-3B model with 200M data coverage for each setting, before fine-tuning on a combination of English and multilingual V&L tasks (Table 6). Aside from the four tasks from our main evaluation for PaLI, we also add a VQAv2-based VQG benchmark \[3\]. The relative weight of each components remains the same as the full mixture (Table 9). As a first observation, the split-cap objective on WebLI appears to be the most critical, across all benchmarks. Second, the object-related components also boost performance on all benchmarks. Third, the captioning objective on CC3M-35L helps on COCO; on XM-3600, its positive contribution for non-EN languages and the slight degradation for English is a reflection of CC3M-35L having a much higher non-EN example ratio (34/35) compared to WebLI alt-text (60% English, Figure 4). Fourth, adding VQA helps TextVQA; in addition, the VQG objective improves the model’s VQG capability without impacting the performance on other benchmarks. Last but not least, the OCR objective positively impacts OCR-related tasks such as TextVQA, at a slight negative impact on captioning performance. We also note that VQAv2, due to its large training set size, is much less sensitive to the change in pre-training mixture. In addition, we perform ablations to quantify the positive impact of initializing from uni-modal checkpoints, as opposed to from-scratch training (Table 14); the minor accuracy improvement from freezing the ViT backbone during pre-training (Table 15); the effect of pretraining with non-English WebLI examples on multi-(cross-)lingual performance (Table 16).

| Component | COCO | TextVQA | VQAv2 | XM-3600 (EN / 6L) | VQG (ZS / FT) |
|:--:|:--:|:--:|:--:|:--:|:--:|
| Full mixture | 141.4 | 41.6 | 76.0 | 93.8 / 42.5 | 96.7 / 194.0 |
| *w/o* split-cap | 140.4 <span style="color: red">(-1.0)</span> | 38.8 <span style="color: red">(-2.8)</span> | 75.5 <span style="color: red">(-0.5)</span> | 87.5 <span style="color: red">(-6.3)</span> / 41.5 <span style="color: red">(-1.0)</span> | 86.3 <span style="color: red">(-10.4)</span> / 190.5 <span style="color: red">(-3.5)</span> |
| *w/o* captioning | 140.5 <span style="color: red">(-0.9)</span> | 41.2 <span style="color: red">(-0.4)</span> | 75.9 <span style="color: red">(-0.1)</span> | 94.9 <span style="color: teal">(+1.1)</span> / 39.9 <span style="color: red">(-2.6)</span> | 101.3 <span style="color: teal">(+4.6)</span> / 193.3 <span style="color: red">(-0.7)</span> |
| *w/o* OCR | 142.3 <span style="color: teal">(+0.9)</span> | 39.9 <span style="color: red">(-1.7)</span> | 75.9 <span style="color: red">(-0.1)</span> | 95.4 <span style="color: teal">(+1.6)</span> / 43.6 <span style="color: teal">(+1.1)</span> | 92.5 <span style="color: red">(-4.2)</span> / 193.7 <span style="color: red">(-0.3)</span> |
| *w/o* VQA | 140.9 <span style="color: red">(-0.5)</span> | 40.0 <span style="color: red">(-1.6)</span> | 75.9 <span style="color: red">(-0.1)</span> | 93.9 <span style="color: teal">(+0.1)</span> / 42.7 <span style="color: teal">(+0.2)</span> | 94.1 <span style="color: red">(-2.6)</span> / 193.2 <span style="color: red">(-0.8)</span> |
| *w/o* VQG | 141.4 | 41.3 <span style="color: red">(-0.3)</span> | 75.8 <span style="color: red">(-0.2)</span> | 95.1 <span style="color: teal">(+1.3)</span> / 42.0 <span style="color: red">(-0.5)</span> | 17.9 <span style="color: red">(-78.8)</span> / 188.2 <span style="color: red">(-5.8)</span> |
| *w/o* object-related | 140.9 <span style="color: red">(-0.5)</span> | 40.2 <span style="color: red">(-1.4)</span> | 75.4 <span style="color: red">(-0.6)</span> | 90.9 <span style="color: red">(-2.9)</span> / 41.8 <span style="color: red">(-0.7)</span> | 81.7 <span style="color: red">(-15.0)</span> / 189.1 <span style="color: red">(-4.9)</span> |

# Ethics statement and broader impacts

Large models may have broader societal impact. While such models have demonstrated strong performance on public benchmarks, they might contain unknown biases or stereotypes, or propagate inaccurate or otherwise distorted information. While we have made efforts to measure some of these issues, such models need to be re-assessed carefully before being used for specific purposes. The dataset used for pre-training is automatically harvested, and filtering of the data is automatic. That process may leave undesirable images or text annotations, descriptions or concepts to be incorporated into the model. We have also attempted to train the model to operate in more than 100 languages, which we believe is an important step forward for image-language models. However, languages have various levels of data presence and coverage, so the language-generated text varies in quality depending on the language, and might contain inaccurate or undesirable outputs.

# Reproducibility statements

Our model is based on open sourced components - ViT and mT5 \[25, 85\]. Model architecture details for each component is in Section 3.1. The configuration of ViT-e when scaling is provided in Table 7 and Section A.1. We have provided training and fine-tuning details in Section 3.3 and in Section A in the Appendix. Data and model cards are also provided in the Appendix.

# Acknowledgements

We would like to thank Erica Moreira, Victor Gomes, Tom Small, Sarah Laszlo, Kathy Meier-Hellstern, Susanna Ricco, Emily Denton, Bo Pang, Wei Li, Jihyung Kil, Tomer Levinboim, Julien Amelot, Zhenhai Zhu, Xiangning Chen, Liang Chen, Filip Pavetic, Daniel Keysers, Matthias Minderer, Josip Djolonga, Ibrahim Alabdulmohsin, Mostafa Dehghani, Yi Tay, Rich Lee, Austin Tarango, Elizabeth Adkison, James Cockerille, Eric Ni, Anna Davies, Maysam Moussalem, Jeremiah Harmsen, Claire Cui, Slav Petrov, Tania Bedrax-Weiss, Joelle Barral, Tom Duerig, Paul Natsev, Fernando Pereira, Jeff Dean, and Zoubin Ghahramani for helpful discussions, feedback, and support.

## References

[1] Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In *Proceedings of the AAAI conference on artificial intelligence*, volume 33, pp. 8076–8084, 2019.

[2] Harsh Agrawal, Karan Desai, Yufei Wang, Xinlei Chen, Rishabh Jain, Mark Johnson, Dhruv Batra, Devi Parikh, Stefan Lee, and Peter Anderson. $\texttt{nocaps}$: Novel object captioning at scale. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pp. 8948–8957, 2019.

[3] Arjun Akula, Soravit Changpinyo, Boqing Gong, Piyush Sharma, Song-Chun Zhu, and Radu Soricut. Crossvqa: Scalably generating benchmarks for systematically testing vqa generalization. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing*, pp. 2148–2166, 2021.

[4] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. *arXiv preprint arXiv:2204.14198*, 2022.

[5] Mikel Artetxe, Sebastian Ruder, and Dani Yogatama. On the cross-lingual transferability of monolingual representations. In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics*, pp. 4623–4637, 2020.

[6] Andrei Barbu, David Mayo, Julian Alverio, William Luo, Christopher Wang, Dan Gutfreund, Joshua Tenenbaum, and Boris Katz. : a large-scale bias-controlled dataset for pushing the limits of object recognition models. In *Proceedings of the 33rd International Conference on Neural Information Processing Systems*, pp. 9453–9463, 2019.

[7] Lucas Beyer, Olivier J Hénaff, Alexander Kolesnikov, Xiaohua Zhai, and Aäron van den Oord. Are we done with ImageNet? *arXiv preprint arXiv:2006.07159*, 2020.

[8] Lucas Beyer, Xiaohua Zhai, and Alexander Kolesnikov. . <https://github.com/google-research/big_vision>, 2022.

[9] Ali Furkan Biten, Rubèn Tito, Andrés Mafla, Lluis Gomez, Marçal Rusiñol, C.V. Jawahar, Ernest Valveny, and Dimosthenis Karatzas. Scene text visual question answering. In *2019 IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 4290–4300, 2019. .

[10] James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. : composable transformations of Python+NumPy programs, 2018. URL <http://github.com/google/jax>.

[11] Tom B Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. In *Proceedings of the 34th International Conference on Neural Information Processing Systems*, pp. 1877–1901, 2020.

[12] Soravit Changpinyo, Piyush Sharma, Nan Ding, and Radu Soricut. Conceptual 12m: Pushing web-scale image-text pre-training to recognize long-tail visual concepts. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 3558–3568, 2021.

[13] Soravit Changpinyo, Doron Kukliansky, Idan Szpektor, Xi Chen, Nan Ding, and Radu Soricut. All you may need for VQA are image captions. In *Proceedings of the 2022 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pp. 1947–1963, Jul 2022.

[14] Soravit Changpinyo, Linting Xue, Idan Szpektor, Ashish V. Thapliyal, Julien Amelot, Michal Yarom, Xi Chen, and Radu Soricut. : Towards multilingual visual question answering. *arXiv preprint arXiv:2209.05401*, 2022.

[15] Ting Chen, Saurabh Saxena, Lala Li, David J Fleet, and Geoffrey Hinton. Pix2seq: A language modeling framework for object detection. *arXiv preprint arXiv:2109.10852*, 2021.

[16] Ting Chen, Saurabh Saxena, Lala Li, Tsung-Yi Lin, David J Fleet, and Geoffrey Hinton. A unified sequence interface for vision tasks. *arXiv preprint arXiv:2206.07669*, 2022.

[17] Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam, Saurabh Gupta, Piotr Dollár, and C. Lawrence Zitnick. Microsoft COCO Captions: Data collection and evaluation server. *arXiv preprint arXiv:1504.00325*, 2015.

[18] Yen-Chun Chen, Linjie Li, Licheng Yu, Ahmed El Kholy, Faisal Ahmed, Zhe Gan, Yu Cheng, and Jingjing Liu. Uniter: Universal image-text representation learning. In *European conference on computer vision*, pp. 104–120, 2020.

[19] Jaemin Cho, Jie Lei, Hao Tan, and Mohit Bansal. Unifying vision-and-language tasks via text generation. In *International Conference on Machine Learning*, pp. 1931–1942, 2021.

[20] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*, 2022.

[21] Jonathan H Clark, Eunsol Choi, Michael Collins, Dan Garrette, Tom Kwiatkowski, Vitaly Nikolaev, and Jennimaria Palomaki. TyDi QA: A benchmark for information-seeking question answering in typologically diverse languages. *Transactions of the Association for Computational Linguistics*, 8: 454–470, 2020.

[22] Alexis Conneau, Ruty Rinott, Guillaume Lample, Adina Williams, Samuel Bowman, Holger Schwenk, and Veselin Stoyanov. : Evaluating cross-lingual sentence representations. In *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, pp. 2475–2485, 2018.

[23] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. : A large-scale hierarchical image database. In *2009 IEEE conference on computer vision and pattern recognition*, pp. 248–255, 2009.

[24] Jeffrey Donahue, Lisa Anne Hendricks, Sergio Guadarrama, Marcus Rohrbach, Subhashini Venugopalan, Kate Saenko, and Trevor Darrell. Long-term recurrent convolutional networks for visual recognition and description. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 2625–2634, 2015.

[25] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In *9th International Conference on Learning Representations, ICLR 2021,*, 2021.

[26] Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, Adams Wei Yu, Orhan Firat, et al. : Efficient scaling of language models with mixture-of-experts. In *International Conference on Machine Learning*, pp. 5547–5569, 2022.

[27] Timnit Gebru, Jamie Morgenstern, Briana Vecchione, Jennifer Wortman Vaughan, Hanna Wallach, Hal Daumé Iii, and Kate Crawford. Datasheets for datasets. *Communications of the ACM*, 64 (12): 86–92, 2021.

[28] Ian Goodfellow, Yoshua Bengio, and Aaron Courville. *Deep Learning*. MIT Press, 2016. <http://www.deeplearningbook.org>.

[29] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the V in VQA matter: Elevating the role of image understanding in visual question answering. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 6904–6913, 2017.

[30] Liangke Gui, Borui Wang, Qiuyuan Huang, Alex Hauptmann, Yonatan Bisk, and Jianfeng Gao. : A knowledge augmented transformer for vision-and-language. *arXiv preprint arXiv:2112.08614*, 2021.

[31] Danna Gurari, Qing Li, Abigale J Stangl, Anhong Guo, Chi Lin, Kristen Grauman, Jiebo Luo, and Jeffrey P Bigham. grand challenge: Answering visual questions from blind people. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 3608–3617, 2018.

[32] Danna Gurari, Yinan Zhao, Meng Zhang, and Nilavra Bhattacharya. Captioning images taken by people who are blind. In *European Conference on Computer Vision*, pp. 417–434. Springer, 2020.

[33] Jonathan Heek, Anselm Levskaya, Avital Oliver, Marvin Ritter, Bertrand Rondepierre, Andreas Steiner, and Marc van Zee. lax: A neural network library and ecosystem for JAX, 2020. URL <http://github.com/google/flax>.

[34] Dan Hendrycks, Steven Basart, Norman Mu, Saurav Kadavath, Frank Wang, Evan Dorundo, Rahul Desai, Tyler Zhu, Samyak Parajuli, Mike Guo, et al. The many faces of robustness: A critical analysis of out-of-distribution generalization. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pp. 8340–8349, 2021.

[35] Dan Hendrycks, Kevin Zhao, Steven Basart, Jacob Steinhardt, and Dawn Song. Natural adversarial examples. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 15262–15271, 2021.

[36] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. *arXiv preprint arXiv:2203.15556*, 2022.

[37] Junjie Hu, Sebastian Ruder, Aditya Siddhant, Graham Neubig, Orhan Firat, and Melvin Johnson. : A massively multilingual multi-task benchmark for evaluating cross-lingual generalisation. In *International Conference on Machine Learning*, pp. 4411–4421, 2020.

[38] Xiaowei Hu, Zhe Gan, Jianfeng Wang, Zhengyuan Yang, Zicheng Liu, Yumao Lu, and Lijuan Wang. Scaling up vision-language pre-training for image captioning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 17980–17989, 2022.

[39] Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Mia Xu Chen, Dehao Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V Le, Yonghui Wu, et al. : efficient training of giant neural networks using pipeline parallelism. In *Proceedings of the 33rd International Conference on Neural Information Processing Systems*, pp. 103–112, 2019.

[40] Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In *International Conference on Machine Learning*, pp. 4904–4916, 2021.

[41] Norman P Jouppi, Doe Hyun Yoon, George Kurian, Sheng Li, Nishant Patil, James Laudon, Cliff Young, and David Patterson. A domain-specific supercomputer for training deep neural networks. *Communications of the ACM*, 63 (7): 67–78, 2020.

[42] Da-Cheng Juan, Chun-Ta Lu, Zhen Li, Futang Peng, Aleksei Timofeev, Yi-Ting Chen, Yaxi Gao, Tom Duerig, Andrew Tomkins, and Sujith Ravi. Graph-rise: Graph-regularized image semantic embedding. *arXiv preprint arXiv:1902.10814*, 2019.

[43] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*, 2020.

[44] Andrej Karpathy and Li Fei-Fei. Deep visual-semantic alignments for generating image descriptions. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 3128–3137, 2015.

[45] Jihyung Kil, Soravit Changpinyo, Xi Chen, Hexiang Hu, Sebastian Goodman, Wei-Lun Chao, and Radu Soricut. : Pre-training for scene-text understanding. *arXiv preprint arXiv:2209.05534*, 2022.

[46] Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Joan Puigcerver, Jessica Yung, Sylvain Gelly, and Neil Houlsby. : General visual representation learning. *Lecture Notes in Computer Science*, pp. 491–507, 2020. ISSN 1611-3349.

[47] Ranjay Krishna, Yuke Zhu, Oliver Groth, Justin Johnson, Kenji Hata, Joshua Kravitz, Stephanie Chen, Yannis Kalantidis, Li-Jia Li, David A Shamma, et al. : Connecting language and vision using crowdsourced dense image annotations. *International journal of computer vision*, 123 (1): 32–73, 2017.

[48] Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset, Shahab Kamali, Stefan Popov, Matteo Malloci, Alexander Kolesnikov, et al. The Open Images dataset v4. *International Journal of Computer Vision*, 128 (7): 1956–1981, 2020.

[49] Jiasen Lu, Christopher Clark, Rowan Zellers, Roozbeh Mottaghi, and Aniruddha Kembhavi. Unified-io: A unified model for vision, language, and multi-modal tasks. *arXiv preprint arXiv:2206.08916*, 2022.

[50] Dhruv Mahajan, Ross Girshick, Vignesh Ramanathan, Kaiming He, Manohar Paluri, Yixuan Li, Ashwin Bharambe, and Laurens Van Der Maaten. Exploring the limits of weakly supervised pretraining. In *Proceedings of the European conference on computer vision (ECCV)*, pp. 181–196, 2018.

[51] Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In *Proceedings of the conference on fairness, accountability, and transparency*, pp. 220–229, 2019.

[52] Jonas Pfeiffer, Gregor Geigle, Aishwarya Kamath, Jan-Martin Steitz, Stefan Roth, Ivan Vulić, and Iryna Gurevych. xGQA: Cross-lingual visual question answering. In *Findings of the Association for Computational Linguistics: ACL 2022*, pp. 2497–2511, 2022.

[53] Hieu Pham, Zihang Dai, Golnaz Ghiasi, Hanxiao Liu, Adams Wei Yu, Minh-Thang Luong, Mingxing Tan, and Quoc V Le. Combined scaling for zero-shot transfer learning. *arXiv preprint arXiv:2111.10050*, 2021.

[54] AJ Piergiovanni, Weicheng Kuo, and Anelia Angelova. Pre-training image-language transformers for open-vocabulary tasks. In *T4V: Transformers for Vision Workshop, Conference on Computer Vision and Pattern Recognition*, 2022.

[55] AJ Piergiovanni, Wei Li, Weicheng Kuo, Mohammad Saffar, Fred Bertsch, and Anelia Angelova. : Multi-task learning for generalization to many question-answering tasks. *arXiv preprint arXiv:2205.00949*, 2022.

[56] Mahima Pushkarna, Andrew Zaldivar, and Oddur Kjartansson. : Purposeful and transparent dataset documentation for responsible AI. In *FAccT ’22: 2022 ACM Conference on Fairness, Accountability, and Transparency*, pp. 1776–1826, 2022.

[57] Yixuan Qiao, Hao Chen, Jun Wang, Yihao Chen, Xianbin Ye, Ziliang Li, Xianbiao Qi, Peng Gao, and Guotong Xie. Winner team Mia at TextVQA challenge 2021: Vision-and-language representation learning with pre-trained sequence-to-sequence model. *arXiv preprint arXiv:2106.15332*, 2021.

[58] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International Conference on Machine Learning*, pp. 8748–8763, 2021.

[59] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21 (140): 1–67, 2020.

[60] Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt, and Vaishaal Shankar. Do ImageNet classifiers generalize to ImageNet? In *International Conference on Machine Learning*, pp. 5389–5400, 2019.

[61] Shaoqing Ren, Kaiming He, Ross Girshick, and Jian Sun. : Towards real-time object detection with region proposal networks. *Advances in neural information processing systems*, 28, 2015.

[62] Carlos Riquelme, Joan Puigcerver, Basil Mustafa, Maxim Neumann, Rodolphe Jenatton, André Susano Pinto, Daniel Keysers, and Neil Houlsby. Scaling vision with sparse mixture of experts. *Advances in Neural Information Processing Systems*, 34: 8583–8595, 2021.

[63] Adam Roberts, Hyung Won Chung, Anselm Levskaya, Gaurav Mishra, James Bradbury, Daniel Andor, Sharan Narang, Brian Lester, Colin Gaffney, Afroz Mohiuddin, et al. Scaling up models and data with $\texttt {t5x}$ and $\texttt {seqio}$. *arXiv preprint arXiv:2203.17189*, 2022.

[64] Candice Schumann, Susanna Ricco, Utsav Prabhu, Vittorio Ferrari, and Caroline Pantofaru. A step toward more inclusive people annotations for fairness. In *Proceedings of the 2021 AAAI/ACM Conference on AI, Ethics, and Society*, AIES ’21, pp. 916–925, 2021. ISBN 9781450384735.

[65] Shuai Shao, Zeming Li, Tianyuan Zhang, Chao Peng, Gang Yu, Xiangyu Zhang, Jing Li, and Jian Sun. Objects365: A large-scale, high-quality dataset for object detection. In *Proceedings of the IEEE/CVF international conference on computer vision*, pp. 8430–8439, 2019.

[66] Piyush Sharma, Nan Ding, Sebastian Goodman, and Radu Soricut. . In *Proceedings of the 56th Annual Meeting of the Association for Computational Linguistics*, pp. 2556–2565, 2018.

[67] Noam Shazeer and Mitchell Stern. Adafactor: Adaptive learning rates with sublinear memory cost. In *International Conference on Machine Learning*, pp. 4596–4604, 2018.

[68] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-LM: Training multi-billion parameter language models using model parallelism. *arXiv preprint arXiv:1909.08053*, 2019.

[69] Oleksii Sidorov, Ronghang Hu, Marcus Rohrbach, and Amanpreet Singh. TextCaps: a dataset for image captioning with reading comprehension. In *European conference on computer vision*, pp. 742–758, 2020.

[70] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards VQA models that can read. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pp. 8317–8326, 2019.

[71] Hao Tan and Mohit Bansal. : Learning cross-modality encoder representations from transformers. *arXiv preprint arXiv:1908.07490*, 2019.

[72] Ashish V. Thapliyal, Jordi Pont-Tuset, Xi Chen, and Radu Soricut. Crossmodal-3600: A massively multilingual multimodal evaluation dataset. *arXiv preprint arXiv:2205.12522*, 2022.

[73] Ilya O Tolstikhin, Neil Houlsby, Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Thomas Unterthiner, Jessica Yung, Andreas Steiner, Daniel Keysers, Jakob Uszkoreit, et al. : An all-MLP architecture for vision. *Advances in Neural Information Processing Systems*, 34: 24261–24272, 2021.

[74] Hugo Touvron, Andrea Vedaldi, Matthijs Douze, and Herve Jegou. Fixing the train-test resolution discrepancy. In *Proceedings of the 33rd International Conference on Neural Information Processing Systems*, pp. 8252–8262, 2019.

[75] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In *Proceedings of the 31st International Conference on Neural Information Processing Systems*, pp. 6000–6010, 2017.

[76] Ramakrishna Vedantam, C Lawrence Zitnick, and Devi Parikh. : Consensus-based image description evaluation. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 4566–4575, 2015.

[77] Oriol Vinyals, Alexander Toshev, Samy Bengio, and Dumitru Erhan. Show and tell: A neural image caption generator. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 3156–3164, 2015.

[78] Alex Wang, Yada Pruksachatkun, Nikita Nangia, Amanpreet Singh, Julian Michael, Felix Hill, Omer Levy, and Samuel R Bowman. : a stickier benchmark for general-purpose language understanding systems. In *Proceedings of the 33rd International Conference on Neural Information Processing Systems*, pp. 3266–3280, 2019.

[79] Haohan Wang, Songwei Ge, Zachary Lipton, and Eric P Xing. Learning robust global representations by penalizing local predictive power. In *Advances in Neural Information Processing Systems*, pp. 10506–10518, 2019.

[80] Jianfeng Wang, Zhengyuan Yang, Xiaowei Hu, Linjie Li, Kevin Lin, Zhe Gan, Zicheng Liu, Ce Liu, and Lijuan Wang. : A generative image-to-text transformer for vision and language. *arXiv preprint arXiv:2205.14100*, 2022.

[81] Peng Wang, An Yang, Rui Men, Junyang Lin, Shuai Bai, Zhikang Li, Jianxin Ma, Chang Zhou, Jingren Zhou, and Hongxia Yang. Unifying architectures, tasks, and modalities through a simple sequence-to-sequence learning framework. *arXiv preprint arXiv:2202.03052*, 2022.

[82] Wenhui Wang, Hangbo Bao, Li Dong, Johan Bjorck, Zhiliang Peng, Qiang Liu, Kriti Aggarwal, Owais Khan Mohammed, Saksham Singhal, Subhojit Som, et al. Image as a foreign language: BEiT pretraining for all vision and vision-language tasks. *arXiv preprint arXiv:2208.10442*, 2022.

[83] Zirui Wang, Jiahui Yu, Adams Wei Yu, Zihang Dai, Yulia Tsvetkov, and Yuan Cao. : Simple visual language model pretraining with weak supervision. *arXiv preprint arXiv:2108.10904*, 2021.

[84] Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In *International Conference on Machine Learning*, pp. 23965–23998, 2022.

[85] Linting Xue, Noah Constant, Adam Roberts, Mihir Kale, Rami Al-Rfou, Aditya Siddhant, Aditya Barua, and Colin Raffel. mT5: A massively multilingual pre-trained text-to-text transformer. In *Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies*, pp. 483–498, Jun 2021.

[86] Linting Xue, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts, and Colin Raffel. : Towards a token-free future with pre-trained byte-to-byte models. *Transactions of the Association for Computational Linguistics*, 10: 291–306, 2022.

[87] Zhengyuan Yang, Yijuan Lu, Jianfeng Wang, Xi Yin, Dinei Florencio, Lijuan Wang, Cha Zhang, Lei Zhang, and Jiebo Luo. : Text-aware pre-training for Text-VQA and Text-Caption. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pp. 8751–8761, 2021.

[88] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. : Contrastive captioners are image-text foundation models. *arXiv preprint arXiv:2205.01917*, 2022.

[89] Lu Yuan, Dongdong Chen, Yi-Ling Chen, Noel Codella, Xiyang Dai, Jianfeng Gao, Houdong Hu, Xuedong Huang, Boxin Li, Chunyuan Li, et al. Florence: A new foundation model for computer vision. *arXiv preprint arXiv:2111.11432*, 2021.

[90] Rowan Zellers, Ximing Lu, Jack Hessel, Youngjae Yu, Jae Sung Park, Jize Cao, Ali Farhadi, and Yejin Choi. Merlot: Multimodal neural script knowledge models. *Advances in Neural Information Processing Systems*, 34: 23634–23651, 2021.

[91] Xiaohua Zhai, Joan Puigcerver, Alexander Kolesnikov, Pierre Ruyssen, Carlos Riquelme, Mario Lucic, Josip Djolonga, Andre Susano Pinto, Maxim Neumann, Alexey Dosovitskiy, et al. A large-scale study of representation learning with the visual task adaptation benchmark. *arXiv preprint arXiv:1910.04867*, 2019.

[92] Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 12104–12113, 2022.

[93] Xiaohua Zhai, Xiao Wang, Basil Mustafa, Andreas Steiner, Daniel Keysers, Alexander Kolesnikov, and Lucas Beyer. : Zero-shot transfer with locked-image text tuning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 18123–18133, 2022.

[94] Pengchuan Zhang, Xiujun Li, Xiaowei Hu, Jianwei Yang, Lei Zhang, Lijuan Wang, Yejin Choi, and Jianfeng Gao. : Revisiting visual representations in vision-language models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 5579–5588, 2021.

# A PaLI model additional information

## A.1 PaLI model details

Figure 3 visualizes some examples of PaLI on several tasks, such as image captioning, visual question answering, OCR-oriented captioning and question answering. Examples in multiple languages are shown as well.

Below, we show more specifics about the PaLI model and its components.

#### Model variants

Table 7 lists the main PaLI models used where the largest is PaLI-17B of 17B parameters.

| Model    | Components     | Image Encoder | Multimodal Encoder-Decoder | Total |
|:---------|:---------------|:-------------:|:--------------------------:|:-----:|
| PaLI-3B  | ViT-G, mT5-L   |     1.8B      |            1.2B            | 3.0B  |
| PaLI-15B | ViT-G, mT5-XXL |     1.8B      |            13B             | 14.8B |
| PaLI-17B | ViT-e, mT5-XXL |     3.9B      |            13B             | 16.9B |

![](images/18182112cd9babd7451931b73803965c4a8fa6d065d511787e59b22169f871cd.webp)

Figure 3: PaLI addresses a variety of vision and language tasks across many languages, for example, image captioning, visual question answering, scene-text understanding, etc. Images from the publicly-available TextVQA [70] and TextCaps [69] datasets are shown, together with PaLI inputs and outputs.

#### ViT-e Backbone

We show ViT-e’s configuration in Table 8 alongside ViT-g and ViT-G for reference. Width, depth and MLP dimensions are all further scaled up in ViT-e, resulting in a model with 4B parameters. The model training setup is copied from the ViT-G model \[92\], on the JFT-3B dataset \[92\], with $16,384$ batch size, 224$\times$224 resolution. We train the model for 1M steps using 0.0008 initial learning rate, with an inverse square-root learning rate decay, and a linear cool-down to zero for the final 100k steps. The only additional technique added is model souping \[84\]: we run the 900K to 1M cool-down twice, once with inception cropping and once with resizing only. Thus, the final ViT-e model consists of the average weights of these two cool-downs. ViT-e is pretrained using the `big_vision` codebase \[8\].

| **Name** | **Width** | **Depth** | **MLP** | **Heads** | **Params (M)** | **GFLOPs** |        |
|:---------|:---------:|:---------:|:-------:|:---------:|:--------------:|:----------:|:------:|
| 7-8      |           |           |         |           |                |            |        |
| 1-8 g/14 |   1408    |    40     |  6144   |    16     |      1011      |   533.1    | 1596.4 |
| G/14     |   1664    |    48     |  8192   |    16     |      1843      |   965.3    | 2859.9 |
| e/14     |   1792    |    56     |  15360  |    16     |      3926      |    1980    |  5777  |

#### The overall model

The overall PaLI models are implemented in `JAX/Flax` \[10\] using the open-source `T5X` \[63\] and `Flaxformer` \[33\] frameworks. For the learning rate, we use a 1k-step linear warmup, followed by inverse square-root decay. For PaLI-3B, we use a peak learning rate of 1e-2. For larger models, PaLI-15B and PaLI-17B, we use a peak learning rate of 5e-3. We use the Adafactor \[67\] optimizer with $\beta_1=0$ and second-moment exponential decay set to 0.8.

The largest model, PaLI-17B, is pretrained using 1,024 GCP-TPUv4 chips for 7 days. It uses a four-way model partitioning \[63\] and a batch size of 4,096. This is slightly less TPU resources than used to train other large vision and language models on TPUs. SimVLM used 2,048 GCP-TPUv3 for 5 days \[83\], while CoCa used 2,048 GCP-TPUv4 chips for 5 days \[88\]. Flamingo used 1,536 GCP-TPUv4 chips for 15 days \[4\].

During training, the model passes over 1.6B images, one epoch over the entire pretraining dataset. The image resolution for this pass is 224$\times$224. During training, only the parameters of the language component are updated and the vision component is frozen, which provides a boost in performance (Sec. 4.6).

**Continuation of pretraining at higher image resolution** For the largest model, PaLI-17B, we perform a further high-resolution (588$\times$588) pre-finetuning for the multilingual tasks. When scaling up image resolution, the patch size is kept the same, and the number of patches are increased with higher resolution. We perform a 2D bilinear upsampling of the positional embedding to match the increased number of patches. This second stage of training is only for 10k steps at batch size 1024 (10M examples in total) and is performed on a subset of the full training mix. We simplify the mixture of data in this stage to focus on VQA, captioning and OCR capabilities, by including only the OCR, CC3M-35L and $\mathrm{VQ}^{2}\!\mathrm{A}$ in the training mixture and making them equally weighted. In this high-resolution finetuning phase, all of the parameters of PaLI are updated. This high resolution phase was performed using 512 GCP-TPUv4 chips for an additional 3 days.

## A.2 The Pretraining Task Mixture

Below are detailed descriptions of each component of our task mixture.

- **Span corruption on text-only data** uses the same technique described by Xue et al. \[85\], corrupting 15% of the tokens from a given text-only example and using “sentinels” of the form $\langle\mathrm{extra\_id}\_k\rangle$ for each corrupted span; the text-only examples are using a sample of 100M of text-only examples.

- **Split-captioning (SplitCap) on WebLI alt-text data** is inspired by the pretraining objective of Wang et al. \[83\], and works by splitting each alt-text string randomly into two parts, $\langle\mathrm{cap_1}\rangle$ and $\langle\mathrm{cap_2}\rangle$. It uses the prompt "*Generate the alt_text in $\langle\mathrm{lang}\rangle$ at $\langle\mathrm{pos}\rangle$: $\langle\mathrm{cap_1}\rangle$$\langle\mathrm{extra\_id\_0}\rangle$*" (where $\langle\mathrm{lang}\rangle$ is the language code of the alt-text string, and $\langle\mathrm{pos}\rangle$ is the number of words in $\langle\mathrm{cap_1}\rangle$), with $\langle\mathrm{cap_2}\rangle$ as the target.

- **Captioning (Cap) on CC3M-35L on native and translated alt-text data** using the prompt "*Generate the alt_text in $\langle\mathrm{lang}\rangle$ at 0: $\langle\mathrm{extra\_id\_0}\rangle$*", with the alt-text string in language $\langle\mathrm{lang}\rangle$ as the target. CC3M-35L is Conceptual Captions \[66\] training data, translated into an additional 34 languages (the same as the non-English ones covered by Crossmodal-3600 \[72\], except for Cusco-Quechua), for a total of 100M examples.

- **OCR on WebLI OCR-text data** using the prompt "*Generate the ocr_text in $\langle\mathrm{lang}\rangle$: $\langle\mathrm{extra\_id\_0}\rangle$*", with $\langle\mathrm{OCR\_text}\rangle$ as the target, where $\langle\mathrm{OCR\_text}\rangle$ is the concatenation of the annotated OCR texts in language $\langle\mathrm{lang}\rangle$ \[45\] produced by the publicly available automatic service for the input image.

- **English and Cross-Lingual VQA on native and translated $\mathrm{VQ}^{2}\!\mathrm{A}$-CC3M-35L-100M VQA triplets** using, for a given $\langle image, [question], [answer]\rangle$ VQA triple, the prompt: "*Answer in EN: \[question\] $\langle\mathrm{extra\_id\_0}\rangle$*", with $[answer]$ for the target. $\mathrm{VQ}^{2}\!\mathrm{A}$-CC3M-35L-100M is a 100M random subset of $\mathrm{VQ}^{2}\!\mathrm{A}$-CC3M \[13\], translated into the same additional 34 languages as mentioned above. Note that we use English answers in all instances here, as the English-native answers for VQA are often short and too prone to errors to perform out-of-context automatic translation.

- **English and Cross-Lingual visual question generation (VQG) on native and translated $\mathrm{VQ}^{2}\!\mathrm{A}$-CC3M-35L-100M VQA triplets** using, for a given $\langle image, [question], [answer]\rangle$ VQA triple, the prompt: "*Generate a question in $\langle\mathrm{lang}\rangle$ for \[answer\]: $\langle\mathrm{extra\_id\_0}\rangle$*", with $[question]$ in language $\langle\mathrm{lang}\rangle$ as the target. Similarly, we use only English answers here.

- **English-only Object-Aware (OA) VQA** is based on VQA triplets derived from automatically-produced, non-exhaustive object labels, inspired by Piergiovanni et al. \[54\]. We automatically generate 4 different prompt types, based on the available object labels, as follows. (1) Prompt: "*Answer in EN: List the objects present: $\langle\mathrm{extra\_id\_0}\rangle$*", with the target: $\langle\mathrm{object_1}\rangle$, …, $\langle\mathrm{object_N}\rangle$. (2) Prompt: "*Answer in EN: Is $\langle\mathrm{object_k}\rangle$ in the image? $\langle\mathrm{extra\_id\_0}\rangle$*", with the target “Yes” or “No”. (3) Prompt: "*Answer in EN: Is $\langle\mathrm{object_1}\rangle$, …, $\langle\mathrm{object_N}\rangle$ in the image? $\langle\mathrm{extra\_id\_0}\rangle$*", with the target “Yes” or “No”. (4) Prompt: "*Answer in EN: Which of $\langle\mathrm{object_1}\rangle$, …, $\langle\mathrm{object_N}\rangle$ are in the image? $\langle\mathrm{extra\_id\_0}\rangle$*", with the target made of the list of object labels present. To create these examples, we require object-level annotations, for which we use Open Images \[48\], from which we create 50M examples.

- **Object detection** is a generative object-detection task inspired by Chen et al. et al. \[15, 16\]. The target sequence describes bounding-box coordinates and object labels, e.g. "*10 20 90 100 cat 20 30 100 100 dog*". The coordinates are in the *y<sub>min</sub> x<sub>min</sub> y<sub>max</sub> x<sub>max</sub>* order, and range between 0 and 999. Unlike Chen et al. \[15\], the prompt used contains a set of positive and negative class labels, i.e. object classes that are present and not present in the image (e.g. "*detect cat and dog and leopard*"). The prompt is prefixed with the word "*detect*". For the datasets that do not have negative class labels explicitly defined, we randomly sample non-positive class labels. Since WebLI does not contain bounding box annotations, we train on a mixture of public datasets, totalling 16M images: Open Images \[48\], Visual Genome \[47\], and Object365 \[65\]. The datasets are de-duplicated against evaluation tasks. These examples are included to increase object awareness capabilities of the model.

**Dataset mixing ratio for pretraining** Table 9 provides the data mixing ratio for pretraining all PaLI variants.

|            | Text-only | WebLI alt-text | OCR | CC3M-35L | VQA | VQG | OA  | Detection | Total |
|:-----------|:---------:|:--------------:|:---:|:--------:|:---:|:---:|:---:|:---------:|:-----:|
| Amount (M) |    100    |      1000      | 100 |   100    | 100 | 100 | 50  |    16     | 1566  |

## A.3 Fine-Tuning details

**Hyperparameters for finetuning the V&L tasks** We performed limited hyperparameter search for finetuning. The train steps is mostly selected based on dataset size. The batch size is selected among {128, 256, 512}, and the initial learning rate among {1e-5, 3e-5, 1e-4}. The optimizer setting for finetuning is the same as the setting for pretraining. Note that we did not perform the hyperparameter sweep over all possible combinations. Table 10 summarizes the hyperparameters corresponding to the main results.

| Hyper-parameter | COCO & NoCaps | TextCaps | VizWiz-Cap | VQAv2 | TextVQA | VizWiz-QA | OKVQA | ST-VQA |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Dropout | 0.1 |  |  |  |  |  |  |  |
| LR decay schedule | linear decay to zero |  |  |  |  |  |  |  |
| Train | 20k | 10k | 5k | 20k | 5k | 5k | 5k | 5k |
| Batch size | 256 |  |  |  |  |  |  |  |
| Initial (peak) LR | 3e-5 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 1e-4 | 3e-5 | 1e-4 |

**Setup for zero-shot image classification** For each image, each class is scored using the prompt "*Generate alt_text in EN at 2: Photo of $\langle\mathrm{extra\_id\_0}\rangle$*", scoring against all 1,000 classes with a target "*$\langle$en_class_name$\rangle$*", where "*$\langle$en_class_name$\rangle$*" stands for a classification label in English, such as *"goldfish"*, *"great white shark"*, etc.

# B WebLI Dataset Details

The WebLI dataset covers about 10 billion images and 12 billion alt-texts in 109 languages. We further apply a publicly available automatic service to extract OCR annotations on all images, producing additional 29 billion image-OCR pairs. Examples and statistics for the WebLI corpus are shown in Figure 4.

Due to the scale of WebLI, to mitigate train-to-test leakage, we perform near de-duplication of the images against the train, validation, and test splits of 68 common vision/vision-language datasets. Eliminating these images from the WebLI dataset does not result in any significant shrinkage (0.36%), and avoids any potential “leakage” of examples from the pretraining setup to the downstream evaluation tasks.

To improve the data quality in terms of image-text alignment, we score image and alt-text pairs based on their cross-modal similarity. This score is measured with cosine similarity between embedding representations from each modality, computed as follows. The image embeddings are trained with a graph-based, semi-supervised representation learning approach, as described in Juan et al. \[42\]. Then, the text embeddings are learned using the frozen image embeddings, based on a contrastive approach using a Transformer encoder for the text, which forces both modality representations to the same embedding space.

We tune a threshold on the image and alt-text pairs’ score, and retain only the top 10% best scoring of the original WebLI image-text pairs (about 1B examples), which we use to train PaLI.

![](images/ce0b73cf9611ee253047e4213e6771e479833e6050efd717601f7160b3d0fb50.webp)

Figure 4: The WebLI dataset. Top: Sampled images[<sup>1</sup>](#fn1) associated with multilingual alt-text (available) and OCR (computed using publicly available API ). Bottom left/middle: Statistics of recognized languages from alt-text/OCR. Bottom right: Image-text pair counts, compared against other large-scale vision-language datasets.

<hr />
<ol>
<li id="fn1">The second image is by jopradier (<a href="https://www.geneanet.org/cartes-postales/view/6573969">original</a>), used under the <a href="https://www.creativecommons.org/licenses/by-nc-sa/2.0/fr/deed.en">CC BY-NC-SA 2.0 license</a>. Remaining images are also used with permissions.↩︎</li>
</ol>

# C Additional experimental results

## C.1 Language-only evaluation

In Table  11, we evaluate te performance of PaLI on a range of language understanding benchmarks, in order to verify that the language-only capabilities of the model have been preserved. More specifically we compare mT5-XXL and PaLI-17B, evaluating on the English-only SuperGLUE benchmark \[78\], and on three multilingual benchmarks from the XTREME \[37\]: XNLI \[22\], which is a textual entailment task covering 14 languages, XQuAD \[5\] and TyDiQA-GoldP \[21\], which are both question-answering tasks covering 10 and 11 languages, respectively.

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
| Model | SuperGLUE | XNLI | XQuAD | TyDiQA-GoldP |
| Method | FT | ZS | ZS | ZS |
| Metric | Avg. Score | Accuracy | F1/EM | F1/EM |
| mT5-$\mathrm{XXL}$ \[85\] | 89.2 | 85.0 | 82.5 / 66.8 | 80.8 / 65.9 |
| mT5-$\mathrm{XXL}$ (our setting) | 89.3 | 84.5 | 82.6 / 66.6 | 81.6 / 66.3 |
| PaLI-17B | 88.2 | 84.9 | 81.8 / 66.0 | 81.2 / 66.5 |

## C.2 Additional scaling results

Figure 5 shows that the model scaling impacts significantly the performance for multiple languages. We can see that PaLI-17B improves substantially over PaLI-3B across languages. We also include a plot where for a subset of 600 examples, we back-translate the predictions from six languages, including French, Hindi, Hebrew, Romanian, Thai and Chinese to English and compute the CIDEr score against English references for a better comparison to the English quality. The result shows that the captioning quality across languages is fairly consistent.

![](images/13653bb1f841bec0bf18bc9b63c8927178fc59f6d7e9a893dcbe70fe9bbe0169.webp)

Figure 5: PaLI Scaling performance across multiple languages (See Table 2), using the Crossmodal-3600 benchmark. Larger scale models are important for better performance in these languages, especially low resource ones. (Top) CIDEr scores computed using predictions in each language. (Bottom) For the six languages French, Hindi, Hebrew, Romanian, Thai and Chinese, we sample a 600-example subset and back-translate the non-English predictions to English, and computed the CIDEr score vs. the same English references.

We also trained a 5B PaLI model consisting of mT5-Large and ViT-e for additional datapoints. We evaluated this 5B model on two representative captioning and VQA benchmarks, COCO-Cap and OKVQA, and the results are shown in Table 12. We note that the training mixture and hyperparameters of this PaLI-5B checkpoint are slightly different from other PaLI sizes, but the results are still indicative and supportive of our conclusions regarding the value of joint scaling.

On COCO, the improvement from PaLI-3B to 5B (+2.1 CIDEr points) is slightly smaller than the improvement from PaLI-15B to 17B (+2.8). On OKVQA, it is likely that the benefit of having ViT-e cannot be exploited by the mT5-Large enc-dec as much as that by the mT5-XXL on VQA tasks, which require stronger language-understanding capabilities than Image Captioning tasks. In general, it is clear that scaling ViT still has much better return on investment (see the last column in Table 12), even for PaLI-5B where the ViT model is much larger than the encoder-decoder backbone. Note that we computed RoI as “improvement per 1B parameter”, using COCO and OKVQA numbers as performance indicators.

|          |                   |          |          |                                 |
|:---------|:-----------------:|:--------:|:--------:|:-------------------------------:|
| Model    |     Component     | COCO-Cap |  OKVQA   |         Improvement per         |
|          |                   | @490 res | @490 res |         1B more params          |
| PaLI-3B  | mT5-Large & ViT-G |  145.4   |   52.4   |               \-                |
| PaLI-5B  | mT5-Large & ViT-e |  147.5   |   53.8   | +0.9 per 1B more **ViT** params |
|          |                   |          |          |          (vs PaLI-3B)           |
| PaLI-15B |  mT5-XXL & ViT-G  |  146.2   |   56.5   | +0.2 per 1B more **mT5** params |
|          |                   |          |          |          (vs PaLI-3B)           |
| PaLI-17B |  mT5-XXL & ViT-e  |  149.0   |   62.4   | +2.2 per 1B more **ViT** params |
|          |                   |          |          |          (vs PaLI-15B)          |
|          |                   |          |          | +0.4 per 1B more **mT5** params |
|          |                   |          |          |          (vs PaLI-5B)           |

| Model     | TallyQA simple | TallyQA complex | Weighted average |
|:----------|:--------------:|:---------------:|:----------------:|
| PaLI-700M |      66.9      |      55.6       |       62.4       |
| PaLI-3B   |      72.0      |      56.7       |       65.9       |
| PaLI-17B  |      76.2      |      65.5       |       71.9       |

## C.3 Additional ablations

Table 14 shows that initializing from unimodal checkpoint plays a critical role in PaLI’s quality. Table 15 shows that freezing ViT during pretraining leads to an improvement in downstream finetuning on COCO.

Table 16 shows the effect of the non-English part of WebLI data. The table shows two sets of comparison for the pretraining data. 1) Using only the English subset of WebLI vs using only the whole WebLI. 2) Taking out the non-EN part of WebLI from the full mix vs using the full mix. This set of comparison results is performed with a 1.5B version of PaLI model, consisting of mT5-Large and ViT-L (with 300M parameters). This model has a similar parameter ratio (20% for ViT) compared with PaLI-17B (23%). Each model is pretrained to cover 200M of the data. All downstream benchmarks are fine-tuned and evaluated at 224$\times$224 image resolution. The six non-En languages (6L) for XM-3600 are fr, hi, iw, ro, th and zh, and "7L" for xGQA are en, bn, de, id, ko, pt, ru, zh, both are the same as those included in Table 2 and Table 4. The takeaways are as follows:

- (comparison 1, row \#1 vs row \#2) With only the English portion of WebLI, the model’s multilingual captioning capability remains very low (as measured on XM-3600), even with further finetuning on COCO-35L. There is also a clear drop in cross-lingual VQA performance on xGQA.

- (comparison 2, row \#3 vs row \#4) Taking away the multilingual part of WebLI from the full mixture, which still contains other translated multilingual/cross-lingual datasets (CC3M-35L, VQ2A-CC3M-35L, VQG-CC3M-35L), still has a significant impact on XM-3600 performance. On xGQA, because of the cross-lingual training source VQ2A-CC3M-35L, the impact of removing non-EN WebLI data is reduced but still apparent. With the non-EN WebLI data in the full mix, xGQA performance improves by +0.4 overall and is better than or equal to with only the WebLI-EN in every language.

- Last but definitely not least, there is an interesting result: when training with all the languages of WebLI, the model is performing better on (English) COCO captions, compared to training with English-only WebLI (about +2 CIDEr points). This suggests that 1) the multilingual WebLI may contain extra images with richer objects and their descriptions compared with the English-only subset 2) the model may be able to exploit the shared linguistic structure across languages, benefiting from transfer learning across languages.

| Model | Initialization | COCO (Karp. test) | XM-3600 | TextVQA |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| PaLI-3B | From mT5-Large and ViT-G | 141.4 | 93.8 (EN) / 42.5 (6L) | 41.6 |  |
|  | From scratch | 72.8 | 22.1 (EN) / 10.1 (6L) | 12.8 |  |

| Model    | ViT during finetuning | ViT during pretraining | COCO (Karp. test) |
|:---------|:---------------------:|:----------------------:|:-----------------:|
| PaLI-3B  |      Fine-tuned       |         Frozen         |       139.3       |
|          |                       |       Fine-tuned       |       138.8       |
| PaLI-15B |      Fine-tuned       |         Frozen         |       141.4       |
|          |                       |       Fine-tuned       |       140.1       |

| Pretraining Data | XM-3600 (FT on COCO-35L) | COCO-Cap | xGQA (FT on VQAv2-13L) |
|:---|:--:|:--:|:--:|
| only WebLI-en | 86.0 (en) / 8.2 (6L) | 132.2 | 40.6 (en) / 34.0 (7L) |
| only WebLI | 87.2 (en) / 30.0 (6L) | 134.3 | 42.8 (en) / 38.6 (7L) |
| WebLI-en & rest of PaLI mix | 91.2 (en) / 39.0 (6L) | 135.3 | 44.9 (en) / 40.9 (7L) |
| Full PaLI mix | 92.2 (en) / 41.9 (6L) | 135.4 | 45.1 (en) / 41.3 (7L) |

## C.4 Evaluation of PaLI’s Visual Component: ViT-e

Table 17 compares the ViT-e architecture with the smaller ViT-G and ViT-g architectures on vision only and vision-language tasks. The results suggest that V&L tasks could benefit more from scaling up the vision backbone, even on the high end. In Table 18, we fine-tune the pretrained ViT-e model on the ImageNet dataset, and then report the evaluation scores on several out-of-distribution test variants: ImageNet-v2, ObjectNet, and ReaL \[7\]. We follow the finetuning protocol of Zhai et al. \[92\], but use a $560\times560$ resolution. We evaluate the fine-tuned model at $644\times644$ \[74\] (chosen according to a held-out 2% of the training set), results are reported in Table 18. ViT-e achieves 90.9% top-1 accuracy on ImageNet and shows clear benefits on the OOD benchmarks.

|       | INet-10 | INet-25 | COCO  | VQAv2 |
|:------|:-------:|:-------:|:-----:|:-----:|
| ViT-g |  84.5   |  85.4   |  \-   |  \-   |
| ViT-G |  84.9   |  85.6   | 146.2 | 82.9  |
| ViT-e |  85.2   |  85.8   |  149  | 83.4  |

Since ViT-e is new and has not been evaluated in the prior work, we evaluate its standalone performance. For this, we perform supervised fine-tuning on standard classification tasks. Additionally, we perform LiT transfer \[93\] to evaluate the frozen representation quality in a zero-shot setup.

We follow LiT \[93\] to add zero-shot transfer capabilities to the (frozen) ViT-e model, the visual component of PaLI. More specifically, we tune a text encoder, when the ViT image encoder is frozen. We use the English subset of the WebLI dataset for the text encoder training, since all evaluation tasks in Table 19 are in English.

| Model | INet | INet-v2 | ObjNet | ReaL |
|:------|:----:|:-------:|:------:|:----:|
| ViT-G | 90.5 |  83.3   |  70.5  | 90.8 |
| CoCa  | 91.0 |   \-    |   \-   |  \-  |
| ViT-e | 90.9 |  84.3   |  72.0  | 91.1 |

These results highlight that going from ViT-g to ViT-e provides consistently better results. Notably, LiT with ViT-e achieves 84.9% zero-shot accuracy on the challenging out-of-distribution ObjectNet test set, setting the new state-of-the-art. The VTAB-Natural benchmark \[91\] consists of seven diverse natural image datasets, for which LiT also benefits from ViT-e over ViT-g. Detailed results on each VTAB-Natural task are in Appendix C.6.

We also test multilingual performance using WebLI in this setting. We further perform LiT transfer using the same multilingual WebLI dataset as used to train PaLI, and use Crossmodal-3600 to evaluate the cross-lingual image-text retrieval performance. Figure 6 shows that LiT ViT-e pretrained on the English subset substantially outperforms the same model pretrained on the multilingual dataset. The same observation applies to a few languages that are similar to English, e.g. Spanish (es), French (fr), Italian (it). However, the multilingual model performs much better on most other languages, especially those with a non-latin script such as Chinese (zh), Japanese (ja), Korean (ko), and Hebrew (iw). On average (avg), the multilingual LiT ViT-e outperforms the English-only model by a large margin. More results could be found in Table 23. These results highlight the importance of having good multilingual benchmarks to measure the benefits of training models on diverse datasets such as WebLI.

| Model            | INet | INet-v2 | INet-R | INet-A | ObjNet | ReaL | VTAB-N |
|:-----------------|:----:|:-------:|:------:|:------:|:------:|:----:|:------:|
| CLIP \[58\]      | 76.2 |  70.1   |  88.9  |  77.2  |  72.3  |  \-  |  73.9  |
| ALIGN \[40\]     | 76.4 |  70.1   |  92.2  |  75.8  |  72.2  |  \-  |   \-   |
| BASIC \[53\]     | 85.7 |  80.6   |  95.7  |  85.6  |  78.9  |  \-  |   \-   |
| CoCa \[88\]      | 86.3 |  80.7   |  96.5  |  90.2  |  82.7  |  \-  |   \-   |
| LiT ViT-g \[93\] | 85.2 |  79.8   |  94.9  |  81.8  |  82.5  | 88.6 |  74.7  |
| LiT ViT-e (ours) | 85.4 |  80.6   |  96.1  |  88.0  |  84.9  | 88.4 |  76.9  |

![](images/48c3c10989ce14fcf8f03c1977c919a4b0c271b9a1c46f8d1e1c609dc2a656c0.webp)

Figure 6: Zero-shot image-text retrieval results on all 36 languages of Crossmodal-3600. Top: image-to-text retrieval accuracy; bottom: text-to-image retrieval accuracy.

## C.5 Results on TextCaps, TextVQA and VizWiz-QA without Detected OCR as Input

In the main text, we presented results on TextCaps, TextVQA, VizWiz-Cap, VizWiz-QA and ST-VQA with detected OCR strings as input. Following Kil et al. \[45\], we order the OCR items based on their locations in the image, from top left to bottom right. We only include the OCR strings themselves, without the OCR-item locations provided by the API. GIT2 \[80\] has demonstrated strong performance without the OCR input, while PaLI-17B shows the superiority of levaraging a specialized OCR system for a better recipe to solve these tasks.

Table 20 shows the results on TextCaps, TextVQA and VizWiz-QA without the detected OCR strings as input. PaLI slightly suffers without OCR input, while its performance remains close to the first version of GIT. This result may suggest that the significantly larger vocab of PaLI adds further difficulty to OCR string generation.

However, for VizWiz-QA, PaLI establishes SOTA performance without OCR input.

|            |            | TextCaps |     | TextVQA |     | VizWiz-QA |          |     |
|:-----------|:----------:|:--------:|:---:|:-------:|:---:|:---------:|:--------:|:---:|
| 3-3 Method | OCR input? |   test   |     |  test   |     | test-dev  | test-std |     |
| TAP \[87\] |    Yes     |  103.2   |     |  53.97  |     |    \-     |    \-    |     |
| GIT        |     No     |  138.2   |     |  59.75  |     |   68.0    |   67.5   |     |
| GIT2       |     No     |  145.0   |     |  67.27  |     |   71.0    |   70.1   |     |
| PaLI       |     No     |  135.4   |     |  58.80  |     |   71.6    |   70.7   |     |
| PaLI       |    Yes     |  160.4   |     |  73.06  |     |   74.4    |   73.3   |     |

## C.6 Detailed VTAB Results

For the VTAB benchmark \[91\], we follow the methodology outlined in \[93\]. PaLI sets a new state-of-the-art zero-shot performance for the “natural” subset (see Table 21).

|  | Caltech101 | CIFAR-100 | DTD | Flowers102 | Pets | Sun397 | SVHN | Mean |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| CLIP | **92.8** | 77.5 | 55.7 | 78.3 | 93.5 | 68.4 | **51.0** | 73.9 |
| LiT *ViT-g* | 79.2 | 83.6 | 66.6 | **92.3** | 97.7 | 76.0 | 27.5 | 74.7 |
| LiT *ViT-e* | 79.8 | **90.4** | **68.8** | 91.2 | **98.1** | **76.3** | 33.8 | **76.9** |

## C.7 Top 5 Accuracy on Zero-shot ImageNet Datasets

Table 22 shows the Top 5 Accuracy results on Zero-shot evaluation on ImageNet Datasets.

| Model | INet |  | INet-R |  | INet-A |  | INet-sketch |  | INet-v2 | ObjNet |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| PaLI-3B | 84.31 |  | 90.05 |  | 55.04 |  | 76.47 |  | 78.49 | 53.71 |  |  |  |  |
| PaLI-15B | 84.78 |  | 90.91 |  | 59.00 |  | 76.81 |  | 79.54 | 55.29 |  |  |  |  |
| PaLI-17B | 86.18 |  | 91.51 |  | 62.72 |  | 79.30 |  | 80.71 | 58.35 |  |  |  |  |

## C.8 More Zero-shot Image-text Retrieval Results on Crossmodal-3600

| Language | Image-to-text | Text-to-image |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|
| 2-4 | LiT ViT-g | LiT ViT-e | LiT ViT-e (multilingual) | LiT ViT-g | LiT ViT-e | LiT ViT-e (multilingual) |
| ar | 5.28 | 26.58 | 39.69 | 2.80 | 18.46 | 32.60 |
| bn | 0.00 | 0.11 | 5.67 | 0.00 | 0.06 | 3.31 |
| cs | 18.19 | 39.25 | 44.03 | 11.24 | 27.35 | 35.24 |
| da | 26.44 | 48.92 | 50.75 | 14.07 | 34.43 | 38.48 |
| de | 37.83 | 58.42 | 58.53 | 23.61 | 43.25 | 46.50 |
| el | 1.56 | 13.47 | 29.03 | 0.39 | 5.46 | 20.92 |
| en | 51.22 | 51.78 | 42.11 | 46.24 | 47.07 | 40.63 |
| es | 41.81 | 57.50 | 55.22 | 30.29 | 47.71 | 46.55 |
| fa | 3.78 | 18.39 | 44.50 | 1.57 | 10.74 | 35.58 |
| fi | 14.14 | 29.42 | 32.64 | 6.59 | 16.91 | 21.80 |
| fil | 10.94 | 16.39 | 15.53 | 4.18 | 8.66 | 10.04 |
| fr | 38.28 | 57.06 | 52.61 | 28.02 | 45.20 | 43.47 |
| hi | 0.47 | 7.33 | 13.14 | 0.08 | 2.90 | 7.42 |
| hr | 15.86 | 34.47 | 38.31 | 8.80 | 22.72 | 29.55 |
| hu | 15.11 | 31.17 | 44.67 | 8.45 | 20.52 | 35.49 |
| id | 24.11 | 43.72 | 46.33 | 12.99 | 32.08 | 36.75 |
| it | 39.69 | 57.47 | 54.53 | 27.07 | 46.79 | 44.76 |
| iw | 1.75 | 9.11 | 38.67 | 0.86 | 3.99 | 29.39 |
| ja | 3.61 | 11.67 | 35.47 | 1.20 | 4.91 | 27.24 |
| ko | 1.78 | 6.00 | 36.11 | 0.35 | 3.14 | 25.95 |
| mi | 0.58 | 0.92 | 0.33 | 0.19 | 0.30 | 0.22 |
| nl | 37.47 | 51.67 | 52.14 | 27.26 | 44.08 | 43.79 |
| no | 26.53 | 49.69 | 49.17 | 14.61 | 35.59 | 37.35 |
| pl | 19.67 | 42.03 | 51.42 | 12.00 | 31.13 | 43.72 |
| pt | 33.92 | 50.81 | 49.19 | 23.58 | 42.97 | 42.73 |
| quz | 5.08 | 6.83 | 4.31 | 1.85 | 1.89 | 1.90 |
| ro | 17.94 | 30.08 | 37.75 | 10.15 | 20.06 | 28.82 |
| ru | 12.00 | 26.22 | 50.64 | 5.76 | 17.19 | 41.11 |
| sv | 25.50 | 51.00 | 53.22 | 15.11 | 38.80 | 40.66 |
| sw | 4.47 | 7.75 | 6.42 | 1.58 | 4.17 | 3.41 |
| te | 0.06 | 0.03 | 1.92 | 0.03 | 0.03 | 1.42 |
| th | 1.89 | 7.22 | 22.00 | 0.79 | 3.71 | 16.06 |
| tr | 10.72 | 31.28 | 39.50 | 4.73 | 20.42 | 31.47 |
| uk | 7.67 | 19.94 | 39.53 | 3.38 | 10.40 | 30.81 |
| vi | 3.08 | 11.44 | 27.08 | 0.98 | 6.22 | 21.28 |
| zh | 4.53 | 11.11 | 33.61 | 1.67 | 5.60 | 28.24 |
| avg | 15.64 | 28.23 | 35.99 | 9.79 | 20.14 | 28.46 |

Table 23 shows more zero-shot image-text retrieval results on Crossmodal-3600.

# D Model Fairness, Biases, and Other Potential Issues

Models trained on web data are at risk of being biased or unfair due to biases in that data. A first step towards addressing those risks is being transparent about their existence, and then measuring them. To this end, we add a data card \[56\] for WebLI and model card \[51\] for PaLI in Appendix G and F.

To understand the demographic properties of the data, we sample 112,782 (0.001% of the full data set, randomly sampled due to the limitations of the labeling tool, described next) examples and analyze both images and texts of the sampled data with the [Know Your Data](https://knowyourdata.withgoogle.com/) (KYD) tool. We use KYD to analyze the perceived gender presentation of image subjects \[64\] along with gender expressed through pronouns in text. In the sampled images, 54% of people appear feminine presenting with 46% masculine presenting. In the sampled text, female pronouns (e.g., she, her) are used 30% of the time, male pronouns (e.g., he, him) 38% of the time, and they or them (either singular or plural) 31% of the time. We also analyze the perceived age of individuals appearing in the sampled images, resulting in the distribution displayed in Figure 7.

We consider all the effort above a first step, and know that it will be important to continue to measure and mitigate bias as we apply our model to new tasks. Deeper analysis will include the study of the model’s recognition capabilities and potential biases observed towards specific attributes, e.g. related to gender, age, etc. and how scaling affects these observations.

![](images/96f7aebec3ee2c8201734daba1231991dacd942b4e1efb1c37e3b53422032640.webp)

Figure 7: The distribution of ages recognized from the sampled images of WebLI.

# E Limitations

Despite good performance, our model has a number of limitations. For example, the model might not describe very thoroughly a complex scene with many objects because most of the source data does not have complex annotations. We have tried to mitigate this with the object-aware and localization aware queries, added to the data.

We also noticed that some of the multilingual capabilities are lost when fine-tuned on English-only data, which is consistent with other model fine-tuning behavior. Ideally these models should be fine-tuned on a mix of multiple datasets including multilingual ones.

There are limitations related to the evaluation procedures of the benchmarks. Since we are evaluating in the open-vocabulary generative setting, for example in VQA, the model might generate a correct response which is a synonym or a paraphrase of the target response and does not match the target exactly. In these cases the answer is counted as incorrect. Fixed-vocabulary approaches do not suffer from these issues, but are limited in generalization beyond the answers of a specific dataset. Further, in terms of evaluation, some benchmarks might need more comprehensive strategies to avoid evaluations with Western-centric bias. Multilingual models and benchmarks are a first step in that direction.

# F PaLI Model Card

Following \[51\], we present the PaLI model card in Table F.

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>Model Summary</strong></th>
<th style="text-align: left;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Model Architecture</td>
<td style="text-align: left;">PaLI is a multimodal sequence-to-sequence Transformer [75] model derived from the T5 [59] encoder-decoder architecture. It takes text tokens and ViT [25] dense image embeddings as inputs to an encoder and autoregressively predicts discrete text tokens with a decoder.</td>
</tr>
<tr>
<td style="text-align: left;">Input(s)</td>
<td style="text-align: left;">A pair of image and text.</td>
</tr>
<tr>
<td style="text-align: left;">Output(s)</td>
<td style="text-align: left;">Generated text.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Usage</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Application</td>
<td style="text-align: left;">The model is for research prototype and the current version is not available for the public.</td>
</tr>
<tr>
<td style="text-align: left;">Known Caveats</td>
<td style="text-align: left;">No.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>System Type</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">System Description</td>
<td style="text-align: left;">This is a standalone model.</td>
</tr>
<tr>
<td style="text-align: left;">Upstream Dependencies</td>
<td style="text-align: left;">No.</td>
</tr>
<tr>
<td style="text-align: left;">Downstream Dependencies</td>
<td style="text-align: left;">No.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Implementation Frameworks</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Hardware &amp; Software</td>
<td style="text-align: left;">Hardware: TPU v4 [41]. Software: T5X [63], JAX [10], Flaxformer [33] Details are reported in Section A.1.</td>
</tr>
<tr>
<td style="text-align: left;">Compute Requirements</td>
<td style="text-align: left;">Reported in Section A.1.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Model Characteristics</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Model Initialization</td>
<td style="text-align: left;">The model is initialized from pre-trained language (mT5) [85] and Vision Transformer (ViT) [92, 25] checkpoints.</td>
</tr>
<tr>
<td style="text-align: left;">Model Status</td>
<td style="text-align: left;">This is a static model trained on an offline dataset.</td>
</tr>
<tr>
<td style="text-align: left;">Model Stats</td>
<td style="text-align: left;">The largest PaLI model has 17B parameters, which consists of a 13B parameter mT5-XXL model and a 4B parameter ViT-e model. We have also trained 3B and 15B parameter models.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Data Overview</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Training dataset</td>
<td style="text-align: left;">The model is pre-trained on the following mixture of datasets: WebLI (Table G), CC3M-35L [66], VQ<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mn>2</mn></msup><annotation encoding="application/x-tex">^2</annotation></semantics></math>A-CC3M-35L [13], Open Images [48], Visual Genome [47] and Object365 [65]. Details are reported in Section A.2.</td>
</tr>
<tr>
<td style="text-align: left;">Evaluation and Fine-tuning Dataset</td>
<td style="text-align: left;"><ul>
<li><p><strong>Vision + language tasks</strong></p>
<ul>
<li><p><strong>Image captioning (English)</strong>: COCO [17], NoCaps [2], TextCaps [69]</p></li>
<li><p><strong>Image captioning (multilingual)</strong>: Crossmodal-3600 [72]</p></li>
<li><p><strong>Visual question answering (English)</strong>: VQAv2 [29], OKVQA [30], TextVQA [70], VizWiz-QA [31]</p></li>
<li><p><strong>Visual question answering (multilingual)</strong>: xGQA [52], MaXM [14]</p></li>
</ul></li>
<li><p><strong>Vision-only tasks</strong></p>
<ul>
<li><p><strong>Image classification (fine-tuning)</strong>: ImageNet [23], ImageNet-V2 [60], ObjectNet [6], ReaL [7]</p></li>
<li><p><strong>Image classification (zero-shot)</strong>: ImageNet [23], ImageNet-V2 [60], ImageNet-R [34], ImageNet-A [35], ImageNet-Sketch [79], ObjectNet [6], ReaL [7], VTAB [91]</p></li>
</ul></li>
<li><p><strong>Language-only tasks</strong></p>
<ul>
<li><p><strong>Natural language inference (English)</strong>: SuperGLUE [78]</p></li>
<li><p>Natural language inference (multilingual): XNLI [22]</p></li>
<li><p><strong>Question Answering (multilingual)</strong>: XQuAD [5], TyDiQA [21]</p></li>
</ul></li>
</ul></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Evaluation Results</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Evaluation Results</td>
<td style="text-align: left;">Reported in Section 4.</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Model Usage &amp; Limitations</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Sensitive Use</td>
<td style="text-align: left;">The model is capable of open-ended text generations. This model should not be used for any of the unacceptable language model use cases, e.g., generation of toxic speech.</td>
</tr>
<tr>
<td style="text-align: left;">Known Limitations</td>
<td style="text-align: left;">Reported in Section E.</td>
</tr>
<tr>
<td style="text-align: left;">Ethical Considerations &amp; Risks</td>
<td style="text-align: left;">Reported in Section D.</td>
</tr>
<tr>
<td style="text-align: left;">Figure 8: PaLI model card.</td>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table>

# G WebLI Datasheet

Following \[27\], we present the WebLI datasheet in Table G.

| **Motivation** |  |
|:---|:---|
| For what purpose was the dataset created? Who created the dataset? Who funded the creation of the dataset? | The dataset was created to support vision-language research, such as the large-scale pre-training for image understanding, image captioning, visual question answering, object detection etc. |
| Any other comments? | No user data is included in the data source. Personally identifiable and privileged data are filtered out during the dataset construction. |
| **Composition** |  |
| What do the instances that comprise the dataset represent (e.g., documents, photos, people, countries)? | Each instance is presented as an image and associated texts (alt-text, page title and OCR) collected from the web. |
| How many instances are there in total (of each type, if appropriate)? | There are 9,624,017,440 instances in total (about 260 TB in size). |
| Does the dataset contain all possible instances or is it a sample (not necessarily random) of instances from a larger set? | The dataset is built from the public web pages. It is not a complete set but rather a subset of the publicly available image-text pairs. |
| What data does each instance consist of? | Each instance consists of 20+ features. Most features are from public web pages; a few are from publicly available automatic services. The primary features are image pixels and the associated texts, including alt-text, page title and OCR. Other features include rich image and page meta information (e.g. URL, MIME type) and filter signals (attached to alt-text only). |
| Is there a label or target associated with each instance? | No. |
| Is any information missing from individual instances? | No. |
| Are relationships between individual instances made explicit? | There are no relationships between individual instances. |
| Are there recommended data splits? | There is only one split containing all the instances of the dataset. |
| Are there any errors, sources of noise, or redundancies in the dataset? | The dataset is built from the web and only applied a few filters. The data is noisy and redundant images or texts may exist. |
| Is the dataset self-contained, or does it link to or otherwise rely on external resources? | The dataset is self-contained. |
| Does the dataset contain data that might be considered confidential? | No. |
| Does the dataset contain data that, if viewed directly, might be offensive, insulting, threatening, or might otherwise cause anxiety? | The dataset likely contains data that might be considered offensive, insulting or threatening as the data is collected from the web. We use algorithmic methods and classifiers to remove sensitive / personal identifiable information (PII) / pornographic images. |
| **Collection Process** |  |
| How was the data associated with each instance acquired? | Images, alt-text and meta information are from the public web. Text language identification and OCR annotation are done via publicly available automatic services. |
| What mechanisms or procedures were used to collect the data? | The data was collected using a variety of pipelines, software programs and publicly available automatic services to extract and filter images and texts. |
| If the dataset is a sample from a larger set, what was the sampling strategy? | The dataset is built from a subset of public web pages. |
| Over what timeframe was the data collected? | 2021-2022 |
| Were any ethical review processes conducted? | No. |
| **Preprocessing, cleaning, and labeling** |  |
| Was any preprocessing, cleaning, or labeling of the data done (e.g., discretization or bucketing, tokenization, part-of-speech tagging, SIFT feature extraction, removal of instances, processing of missing values)? | The dataset is not annotated. Images which are identified as having adult content are excluded. Empty texts and texts (alt-text, page title and OCR) which are identified as PII are excluded. Images identified as having adult content, with improper shape, or with too many paired-texts are excluded. |
| Is the software used to preprocess, clean, or label the instances available? | No. |
| **Uses** |  |
| Has the dataset been used for any tasks already? | Yes, we use the dataset for pre-training PaLI models. |
| Is there a repository that links to any or all papers or systems that use the dataset? | No. |
| What (other) tasks could the dataset be used for? | Vision-only tasks (image classification, object detection etc.), language-only tasks (question answering, natural language inference etc.) and vision+Language tasks (image captioning, visual question answering, image-text retrieval etc.). |
| Is there anything about the composition of the dataset or the way it was collected and preprocessed/cleaned/labeled that might impact future uses? | The dataset is in a stable version and will be refreshed in the future to follow data policies. |
| Are there tasks for which the dataset should not be used? | The dataset should not be used for training any of the unacceptable vision, language or vision-language model use cases, e.g., generation of toxic captions or inappropriate images. |
| **Distribution** |  |
| Will the dataset be distributed to third parties outside of the entity (e.g., company, institution, organization) on behalf of which the dataset was created? | No. |
| Figure 9: WebLI datasheet. |  |
