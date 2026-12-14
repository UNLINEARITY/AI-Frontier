---
id: google:pali-3-technical-report
title: PaLI-3 Vision Language Models: Smaller, Faster, Stronger
source_url: https://arxiv.org/abs/2310.09199v2
source_sha256: d4767d1ee3f2a08edd41b668b0e38317e5d8387a14027638763aa0f3ce344c46
arxiv_id: 2310.09199
arxiv_version: v2
arxiv_eprint_sha256: 9ef72299291e21d120a1064f437570f6a7c2c079e74e5bb266d52600b65815d2
arxiv_main_tex: main.tex
---
# PaLI-3 Vision Language Models: Smaller, Faster, Stronger

Xi Chen$_1^{\star}$Xiao Wang$_2^{\star}$Lucas Beyer$_2^{\star}$ Alexander Kolesnikov$_2$ Jialin Wu$_1$\
**Paul Voigtlaender$_1$ Basil Mustafa$_2$ Sebastian Goodman$_1$ Ibrahim Alabdulmohsin$_2$\
**Piotr Padlewski$_2$ Daniel Salz$_1$ Xi Xiong$_3$ Daniel Vlasic$_3$ Filip Pavetic$_2$\
**Keran Rong$_2$ Tianli Yu$_3$ Daniel Keysers$_2$ Xiaohua Zhai$_2^{\star\dagger}$ Radu Soricut$_1^{\dagger}$\
$^{1}$Google Research$^{2}$Google DeepMind $^{3}$Google Cloud******

**Abstract**

This paper presents PaLI-3, a smaller, faster, and stronger vision language model (VLM) that compares favorably to similar models that are 10x larger. As part of arriving at this strong performance, we compare Vision Transformer (ViT) models pretrained using classification objectives to contrastively (SigLIP) pretrained ones. We find that, while slightly underperforming on standard image classification benchmarks, SigLIP-based PaLI shows superior performance across various multimodal benchmarks, especially on localization and visually-situated text understanding. We scale the SigLIP image encoder up to 2 billion parameters, and achieves a new state-of-the-art on multilingual cross-modal retrieval. We hope that PaLI-3, at only 5B parameters, rekindles research on fundamental pieces of complex VLMs, and could fuel a new generation of scaled-up models.

# 1 Introduction

The scaling of vision-language models (VLM) to tens and even hundreds of billions of parameters \[6, 2, 5, 10\] has shown ever-increasing performance. Meanwhile, models at a smaller scale remain critical, as they are more practical to train and serve, more environmentally-friendly, and support faster research cycles for model design.

In the spirit of focusing on smaller-scale modeling, we present PaLI-3, the third-generation family of PaLI \[6\] models. Using a pretrained backbone with only 5B total parameters, we refine the training recipe and achieve competitive and new state-of-the-art (SOTA) results on various VLM benchmarks. Our new recipe has three main components: contrastive pretraining of image encoder on web-scale image-text data \[60\], an improved dataset mixture for PaLI multimodal training, and training at higher resolutions.

PaLI-3 achieves new SOTA results on tasks that require visually-situated text understanding and object localization, including eight visually-situated text understanding tasks and the referring expression segmentation task on RefCOCO \[56\], along with strong performance on a wide range of classical vision tasks. As part of this work, we also introduce a SOTA multilingual contrastive vision model scaled to 2B parameters, obtained using the recently-introduced SigLIP recipe \[60\]. Additionally, we perform focused ablation studies to compare the classification pretrained Vision Transformer (ViT) backbones \[9\] with contrastively pretrained ones (SigLIP). This further confirms the viability of pretraining visual encoders on noisy web-scale image-text data, as a preferable alternative to training on classification-style data.

Our contributions are summarized as follows:

1.  We compare classification pretrained ViT models \[9\] to contrastively pretrained SigLIP models using the PaLI framework \[6\]. We find that the contrastively pretrained models work significantly better for visually-situated text understanding tasks and localization tasks.

2.  Our model achieves SOTA performance on 10+ diverse vision-language benchmarks while being 10x smaller in size compared to the current SOTA model \[5\]. For understanding visually-situated text, the improvement is by a particularly large margin.

3.  Despite not pretraining on any video data, our model achieves new SOTA on several video QA benchmarks, indicative of powerful generalization abilities.

4.  We introduce the 2 billion parameter (ViT-G) multilingual SigLIP model trained on WebLI \[6\], which sets a new state-of-the-art on the multilingual cross-modal retrieval benchmark \[43\] across 36 languages.

# 2 Related Work

Recent large vision language models (VLMs) use pretrained image encoders as part of the larger model, some pretrain it with supervised classification (PaLI \[6\], PaLI-X \[5\], PaLM-E \[10\]), some use pretrained CLIP encoders (BLIPv2 \[20\], CrossTVR \[7\], ChatBridge \[61\]) and some with custom multimodal pretraining (Flamingo \[2\], BEiT3 \[48\], CoCa \[55\], SimVLM \[50\]). In this paper we compare two dominant ways to pretrain image encoders using the PaLI framework: classification pretraining using large weakly labeled datasets \[16, 58, 8\] and contrastive pretraining on web-scale noisy data \[60\].

A recent finding spanning across PaLI \[6\] and PaLI-X \[5\] is that scaling up the classification pretrained image encoder seems more promising than was previously believed \[2\]. Specifically, while classic image-only benchmarks such as ImageNet seem to indicate saturating performance from scaling pretraining of image-only models \[58\], PaLI shows that by scaling up the vision encoder from ViT-G (2B) to ViT-e (4B), the improvements on VL tasks are more noticeable than on ImageNet. PaLI-X further scaled up both the vision and language components, showing that these larger image encoders keep bringing benefit when plugged into large VLMs. This finding suggests that there is more to be found regarding the pretraining of image encoders in the context of VLMs, which may lead to different conclusions when looking at VLM tasks as compared to of “pure” vision tasks. In this paper, we dive into the impact of the image encoder for VLMs, by directly comparing classification pretrained vision models to contrastively pretrained ones, and reveal that the latter are vastly superior on a variety of tasks, especially localization and visually-situated text understanding.

One can split multimodal understanding capabilities into largely two categories: natural scene understanding (captioning, VQA, object detection/localization), and visually-situated text understanding (document and infographics QA). These groups of tasks require different granularity of understanding, and previous VLMs have largely focused on one type of tasks, leading to their training recipes being attuned to that type of tasks. For example PaLI-17B \[6\] and Pix2struct \[18\] showed strong performance only on one of the two categories, respectively. The recent PaLI-X \[5\] achieves SOTA performance on both categories, based on an improved OCR-related training recipe, and a significantly larger 55B parameter model. In this work, we combine the advantage of contrastively-pretrained ViT and a further improved and balanced training recipe into PaLI-3, and demonstrate that SOTA level performance on both the above categories of multimodal understanding is achievable even at 5B parameter scale.

# 3 Model

![](images/44e7dfbb2d4167a5d0630fc5238d1203b110a9f0181ea18d3cb4ca900c3ca970.webp)

Figure 1: Overview of the PaLI-3(5B) model: images are encoded into visual tokens individually by the contrastively pretrained 2B SigLIP vision model. Along with a query, these visual tokens are passed to an 3B encoder-decoder UL2 Transformer which produces the desired answer. In such a setup, a contrastively pretrained model provides significantly more useful tokens than one classification pretrained model as in previous PaLI models.

## 3.1 Architecture

On a high level, the architecture follows Chen et al. et al. \[6, 5\]: a ViT encodes the image into tokens which, together with text input (the question, prompt, instruction), are passed to an encoder-decoder transformer \[45\] that generates a text output.

#### Visual component

The vision backbone of PaLI-3 is initialized from a contrastively pretrained ViT-G/14[^1] \[58\] model (approx. 2B parameters) using the SigLIP \[60\] training recipe. In short, an image embedding ViT-G/14 and a text embedding transformer are trained to separately embed images and texts, such that a binary classifier using the sigmoid cross-entropy of the dot product of image and text embeddings correctly classifies whether the respective image and text correspond to each other or not. This is similar to CLIP \[35\] and ALIGN \[13\], but was shown to be more efficient, scalable, and robust \[60\]. This is done in order to pretrain the ViT image embedding component, hence the text embedding transformer is discarded when inserting the ViT into PaLI.

#### Full PaLI model

The outputs of the ViT image encoder before pooling form the visual tokens, which are linearly projected and prepended to the embedded input text tokens. Together, these tokens are passed into a pretrained 3B parameter UL2 encoder-decoder language model \[42\], which generates text output. The text input to the model typically consists of a prompt that describes the type of task (e.g., “*Generate the alt_text in $\langle\mathrm{lang}\rangle$ at $\langle\mathrm{pos}\rangle$*” for captioning tasks) and encode necessary textual input for the task (e.g., “*Answer in $\langle\mathrm{lang}\rangle$: {question}* ” for VQA tasks).

## 3.2 Stages of Training

The training procedure is similar to that of PaLI and PaLI-X and consists of multiple stages:

#### Stage 0: Unimodal pretraining.

The image encoder is pretrained contrastively on image-text pairs from the web, following the SigLIP training protocol \[60\]. This differs from PaLI and PaLI-X, where a JFT classification pretrained encoder was used. We use a model-based filtering approach similar to that in Schuhmann et al. \[38\] that retains about 40% of the pairs. The image encoder is trained at resolution 224$\times$224. The text encoder-decoder is a 3B UL2 model trained following the mixture of denoisers procedure described by Tay et al. \[42\].

#### Stage 1: Multimodal training.

Here, the image encoder is combined with the text encoder-decoder as described earlier and in Figure 1. Then, this combined PaLI model is trained on a multimodal task and data mixture, albeit keeping the image encoder `frozen` and using its native (224$\times$224) resolution. The main mixture component is again derived from the WebLI dataset by heuristic filtering of the text quality and using the SplitCap training objective \[6\]. Further ingredients inherited from \[6\] are multilingual captioning on CC3M-35L and WebLI OCR, cross-lingual VQA and VQG using VQ$^2$A-CC3M-35L, object-aware VQA, as well as object detection. Notably, we do not include task or data derived from video (this was done in PaLI-X), but PaLI-3 retains competitive performance on these benchmarks thanks to its strong image encoder. We do, however, further improve document and text understanding capabilities by enriching WebLI with PDF documents with dense text and web-images described as posters or documents, in over 100 languages.

#### Stage 2: Resolution increase.

High-resolution input is a widely accepted way of increasing performance, both due to making more details from the image perceptible, and due to increasing model power via increased sequence length. We increase PaLI-3’s resolution by fine-tuning the whole model (unfreezing the image encoder) with a short curriculum of increasing resolutions, keeping checkpoints at 812$\times$812 and 1064$\times$1064 resolution. The data mixture focuses on the part that involves visually-situated text and object detection.

#### Task specialization (transfer).

Finally, for each individual task (benchmark), we fine-tune the PaLI-3 model with frozen ViT image encoder on the task’s training data as described in the corresponding section. For most tasks, we fine-tune the 812$\times$812 resolution checkpoint, but for two document understanding tasks, we go up to 1064$\times$1064 resolution.

# 4 Experiments

## 4.1 Classification or Contrastively pretrained ViT?

p0.5cmp1.2cmp0.1cm Cp0.2cmCp0.1cmCCp0.2cmCCCp0.2cmCCCp0.2cm &&& **Probe && **Captioning && **VQA && **RefCOCO\
&&& 8 tasks && COCO && XM3600 && v2 & OK & Text && val & + & g\********

G/14 & Classif && 88.1 && 139.9 && 94.5 & 44.7 && 76.7 & 57.2 & 31.9 && 51.6 & 43.5 & 43.4\
& SigLIP && **<span style="color: nicered">-2.5</span>** && **<span style="color: nicergreen">+0.4</span>** && **<span style="color: nicergreen">+1.6</span>** & **<span style="color: nicergreen">+0.7</span>** && **<span style="color: nicergreen">+0.8</span>** & **<span style="color: nicergreen">+1.4</span>** & **<span style="color: nicergreen">+18.7</span>** && **<span style="color: nicergreen">+15.1</span>** & **<span style="color: nicergreen">+19.1</span>** & **<span style="color: nicergreen">+17.7</span>**\

L/16 & Classif && 86.2 && 132.6 && 93.0 & 42.3 && 73.7 & 55.6 & 24.9 && 46.9 & 38.8 & 38.8\
& SigLIP && **<span style="color: nicered">-2.8</span>** && **<span style="color: nicergreen">+3.2</span>** && **<span style="color: nicergreen">+1.4</span>** & **<span style="color: nicergreen">+1.4</span>** && **<span style="color: nicergreen">+1.9</span>** & **<span style="color: nicergreen">+1.9</span>** & **<span style="color: nicergreen">+16.2</span>** && **<span style="color: nicergreen">+17.4</span>** & **<span style="color: nicergreen">+20.9</span>** & **<span style="color: nicergreen">+20.1</span>**\

B/16 & Classif && 83.7 && 127.7 && 91.7 & 40.7 && 72.3 & 54.7 & 22.5 && 46.3 & 38.1 & 38.4\
& SigLIP && **<span style="color: nicered">-2.6</span>** && **<span style="color: nicergreen">+3.6</span>** && **<span style="color: nicered">-2.0</span>** & **<span style="color: nicered">-0.2</span>** && **<span style="color: nicergreen">+1.4</span>** & **<span style="color: nicergreen">+0.9</span>** & **<span style="color: nicergreen">+13.3</span>** && **<span style="color: nicergreen">+16.8</span>** & **<span style="color: nicergreen">+19.6</span>** & **<span style="color: nicergreen">+19.3</span>**\

We first perform a controlled comparison of different ViT models within the PaLI framework. We consider two types of ViT models: classification pretrained (“Classif”) on the JFT dataset and contrastively pretrained on the WebLI dataset (“SigLIP”). We perform these experiments using a fixed 224$\times$224 resolution (i.e. only include Stage 1) to save compute. We further shorten the Stage 1 phase to 20% of the full PaLI-3 schedule used in the remainder of this paper.

The results in Table 1 paint a clear picture overall: While the few-shot linear classification \[9\] of SigLIP models falls behind, when used in PaLI-3, SigLIP models provide moderate gains on “simpler” tasks such as captioning and question-answering, and large gains for more “complicated” scene-text and spatial understanding tasks such as TextVQA and RefCOCO variants. This motivates the departure from classification pretrained image encoders, and switching to sigmoid-contrastively pretrained ones for building PaLI-3.

## 4.2 Visually-situated Text Understanding

We evaluate PaLI-3 on visually-situated text understanding tasks: TextCaps \[40\], TextVQA \[41\], STVQA \[4\], OCRVQA \[29\], InfographicVQA \[28\], DocVQA \[27\], ChartQA \[26\], Scree2Words \[46\], and WidgetCap \[22\]. The images in those datasets span a wide range of domains such as natural images, illustrations, documents and user interfaces.

For the InfographicVQA and DocVQA benchmarks we fine-tune the 1064$\times$1064 resolution model, all others use the 812$\times$812 one. We report the standard metrics for each benchmark, namely: CIDEr score for all the Image Captioning benchmarks; VQA accuracy for VQAv2, OKVQA, and TextVQA; Average Normalized Levenshtein Similarity (ANLS) for ST-VQA, DocVQA and InfographicsVQA; Exact match (EM) for TallyQA, OCR-VQA and AI2D; Relaxed-Accuracy (RA) for ChartQA. For visually-situated text understanding, external OCR systems are usually leveraged to provide OCR annotations of the image as and additional input to the model for boosting performance. Here we follow \[5\] and report the result of finetuning PaLI-3 both with and without OCR inputs. The OCR annotations are obtained using the same service as that for the training set. As shown in Table 2, PaLI-3 achieves SOTA performance on a vast majority of the captioning and VQA benchmarks both with and without external OCR input. The exception is AI2D and ChartQA, which require not just understanding but also strong reasoning capability over diagrams and charts, respectively. For these two benchmarks, PaLI-3 falls slightly behind PaLI-X \[5\] likely due to the latter’s significantly larger 32B LLM being better at reasoning.

|  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | Text | Text | ST | OCR | Info | Doc | AI2D | Chart | Screen2 | Widget | Avg. of |
| Model | Caps | VQA | VQA | VQA | VQA | VQA |  | QA | Words | Cap | first 8 |
| ***with** OCR pipeline input* |  |  |  |  |  |  |  |  |  |  |  |
| SOTA | 163.7 | **80.78** | 84.5 | 77.3 | 61.2 | 88.4 | **81.4** | **72.3** | \- | \- | 88.7 |
|  | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(b)$^\dagger$</span> | <span style="color: gray">(c)$^\dagger$</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> |  |  |  |
| PaLI-3 | **164.3** | **80.78** | **85.7** | **77.8** | **62.4** | **88.6** | 75.2 | 69.5 | \- | \- | 88.0 (<span style="color: red">-0.7</span>) |
| ***without** OCR pipeline input* |  |  |  |  |  |  |  |  |  |  |  |
| SOTA | 147.0 | 71.44 | 79.9 | 75.0 | 49.2 | 80.0 | **81.2** | **70.9** | 127.9 | 153.0 | 81.8 |
|  | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> | <span style="color: gray">(a)</span> |  |
| PaLI-3 | **158.8** | **79.51** | **84.1** | **76.7** | **57.8** | **87.6** | 75.2 | 70.0 | **130.7** | **159.8** | 86.2 (<span style="color: teal">+4.4</span>) |

Averaging over the 8 benchmarks in Table 2 that have results in all settings, PaLI-3 is only 0.7 points behind all SOTA methods combined in the setting where external OCR systems are used. However, in the setting without such external system, PaLI-3 has a significant 4.4 point advantage over all SOTA methods combined. For TextCaps, TextVQA, InfographicVQA and DocVQA this advantage is 8 points or more. Finally, we can see that PaLI-3 without any external OCR system is only 1.8 points behind relying on one, suggesting the image encoder learns a strong intrinsic OCR capability.

## 4.3 Referring Expression Segmentation

We extend PaLI-3 with the capability to predict segmentation masks via language-like output. To this end, we make use of the vector-quantized variational auto-encoder (VQ-VAE) from Ning et al. \[32\]. The VQ-VAE is trained to learn a discrete codebook of 128 mask tokens. Its encoder can tokenize a $64\times64$ pixels segmentation mask into 16 mask tokens, which its decoder can convert back. We train PaLI-3 to predict a single segmentation mask. First, PaLI-3 outputs 4 coordinates as text, representing a bounding box. This is followed by 16 mask tokens that represent the mask inside the bounding box.

We fine-tune PaLI-3 on the combined training sets of RefCOCO, RefCOCO+, and RefCOCOg \[56\][^2] at 812$\times$812 resolution. Each training example consists of a referring expression (e.g. “the large brown dog on the left”), and a box with segmentation mask. We prompt PaLI with the prompt “*detect: the large brown dog on the left $\langle\mathrm{extra\_id\_0}\rangle$*”, and the target is a sequence like “*348 543 684 664 $\langle\mathrm{mask\_token}\_{81}\rangle$ …$\langle\mathrm{mask\_token}\_{10}\rangle$*”. The target sequence contains 16 mask tokens between $0$ and $127$ that are generated by the VQ-VAE encoder using the segmentation mask cropped and resized to $64\times64$ as input.

The results in Table 1 demonstrate that contrastive pretraining is much more effective than classification pretraining for localization task of this type. Table  3 shows that the full PaLI-3 model is able to slightly outperform the state of the art in referring expression segmentation.

| Model             |  RefCOCO  | RefCOCO+  |   G-Ref   |
|:------------------|:---------:|:---------:|:---------:|
| RefTr \[21\]      |   74.34   |   66.75   |   66.63   |
| PolyFormer \[23\] |   76.94   |   72.15   |   71.15   |
| PaLI-3(Ours)      | **77.33** | **73.53** | **72.72** |

## 4.4 Natural Image Understanding

In this section, we evaluate PaLI-3 on general vision-language understanding tasks, including COCO captions \[15\] and VQAv2 \[12\] which target general visual understanding, OKVQA \[25\] which focuses on knowledge-based understanding and TallyQA \[1\] which measures performance on counting under textual guidance. All results for the benchmarks presented in Table 4 use 812$\times$812 resolution. As in previous work, they employ no external OCR module, since these benchmarks rarely involve text in the image.

Overall, PaLI-3 shows very strong performance on these benchmarks despite its significantly smaller size compared to recent SOTA models. For COCO, PaLI-3 outperforms all models but BEiT-3 and the 17B and 55B PaLI. On VQAv2 and TallyQA, PaLI-3 exceeds all previous models except PaLI-X, with a less than 1 point gap on VQAv2. For the knowledge-intensive OKVQA task, which usually benefits from a large language component, PaLI-3 is only behind PaLM-E (562B) and PaLI-X (55B) but still outperforms the 32-shot Flamingo (80B) model.

|  | COCO |  | VQAv2 |  | OKVQA |  | TallyQA |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-2 Model | Karp.-test |  | test-dev | test-std |  | val |  | Simple | Complex |
| SimVLM | 143.3 |  | 80.03 | 80.34 |  | \- |  | \- | \- |
| CoCa (2.1B) | 143.6 |  | 82.3 | 82.3 |  | \- |  | \- | \- |
| GIT (0.7B) | 144.8 |  | 78.56 | 78.81 |  | \- |  | \- | \- |
| GIT2 (5.1B) | 145.0 |  | 81.74 | 81.92 |  | \- |  | \- | \- |
| OFA (0.9B) | 145.3 |  | 82.0 | 82.0 |  | \- |  | \- | \- |
| Flamingo (80B) | 138.1 |  | 82.0 | 82.1 |  | 57.8$^*$ |  | \- | \- |
| BEiT-3 (1.9B) | 147.6 |  | 84.2 | 84.0 |  | \- |  | \- | \- |
| PaLM-E (562B) | 138.7 |  | 80.0 | \- |  | **66.1** | \- | \- |  |
| MoVie | \- |  | 69.26 | \- |  | \- |  | 74.9 | 56.8 |
| PaLI-17B | 149.1 |  | 84.3 | 84.3 |  | 64.5 |  | 81.7 | 70.9 |
| PaLI-X (55B) | **149.2** |  | **86.0** | **86.1** |  | **66.1** |  | **86.0** | **75.6** |
| PaLI-3(5B) | 145.9 |  | <u>85.0</u> | <u>85.2</u> |  | 60.1 |  | <u>83.3</u> | 70.5 |

Table 4: Results on COCO Captions (Karpathy split), VQAv2, OKVQA, and TallyQA. (\*Flamingo reports 32 shot result). Underscored numbers indicate that PaLI-3 is only behind the 55B PaLI-X and is better than all other models in the list.

## 4.5 Video Captioning and Question Answering

We fine-tune and evaluate the PaLI-3 model on 4 video captioning benchmarks: MSR-VTT \[54\], VATEX \[49\], ActivityNet Captions \[17\], and Spoken Moments in Time \[30\]. We do the same for 3 video question-answering benchmarks: NExT-QA \[51\], MSR-VTT-QA \[52\], and ActivityNet-QA \[57\]. A brief description of each benchmark and its usage is provided in Appendix A.

Following the setup from PaLI-X \[5\], we fine-tune our model using the Stage 1 checkpoint with 224$\times$224 resolution for each task separately. We sample at most 16 frames with a fixed temporal stride for each benchmark. Each frame is independently processed by the ViT image encoder, the resulting visual tokens are simply concatenated, leading to up to 4096 visual tokens. A key difference from the PaLI-X setup is that there is no video data in PaLI-3 pretraining, meaning PaLI-3 has never seen multi-frame inputs during pretraining.

Despite not being pretrained with video data, PaLI-3 achieves excellent video QA results with a small model size: a new state of the art performance on MSR-VTT-QA and ActivityNet-QA, and competitive results on NextQA. The consistent improvements on image and video QA highlight the benefits of adopting the contrastive ViTs. PaLI-3 also achieves respectable video captioning results, under-performing the SOTA by only 3 CIDEr points on average. Considering the model size, PaLI-3 appears to be an excellent choice in terms of both performance and practicality.

|  | MSR-VTT | Activity-Net | VATEX | SMIT | NExT-QA |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-8 Method | Caption | QA | Caption | QA | Caption | Caption | QA |
| Prior SOTA | **80.3** | 48.0 | **54.9** | 49.4 | 94.0$^\dagger$ | **43.5** | **38.3** |
|  | <span style="color: gray">mPLUG-2</span> | <span style="color: gray">mPLUG-2</span> | <span style="color: gray">PaLI-X</span> | <span style="color: gray">PaLI-X</span> | <span style="color: gray">GIT2</span> | <span style="color: gray">PaLI-X</span> | <span style="color: gray">Flamingo-32</span> |
| PaLI-3 | 78.3 | **49.3** | 50.8 | **51.2** | 66.9 | 39.6 | 37.7 |

Table 5: Results for Video Captioning and Video-QA using up to 16 frames. $\dagger$GIT2 directly optimizes the CIDEr metric. mPLUG-2 is Xu et al. \[53\], PaLI-X is Chen et al. \[5\], GIT2 is Wang et al. \[47\], and Flamingo-32 is the 32-shot variant of Alayrac et al. \[2\].

## 4.6 Direct image encoder evaluation

p1.7cmp0.1cmp2.3cmp0.2cm Cp0.1cmCp0.1cmCp0.1cmCp0.2cm Cp0.1cmCp0.2cm C \[4pt\]**Model** && \[4pt\]**Encoder** && **ImageNet (fine-tuning) && **XM3600 (retrieval) && **Probe\******

&& && Res. && Val && ReaL && v2 && I$\rightarrow$T && T$\rightarrow$I && 8 tasks\

PaLI-3&& SigLIP ViT-G && 518px && 89.6 && 90.9 && 82.3 && 56.9 && 44.0 && 85.6\
PaLI-15B && Classif ViT-G && 518px && 90.5 && 90.8 && 83.3 && - && - && 88.1\
PaLI-17B && Classif ViT-e && 644px && 90.9 && 91.1 && 84.3 && 36.0 && 28.5 && 89.5\
PaLI-X && Classif ViT-22B && 756px && 89.2 && 91.0 && 83.7 && - && - && 89.9\

Here, we aim to directly evaluate the learned image encoder (ViT-G model) without the surrounding language model, i.e. not the full PaLI-3. All results are summarized in Table 6.

First, we test image classification capabilities using the standard ImageNet \[37\] benchmark and two of its most popular variants \[3, 36\]. We fine-tune the unimodal image encoder from Stage 0 on ImageNet and compare it to fine-tuning of classification pretrained ViTs used in previous PaLI models. The main comparison is to the classification (Classif) pretrained ViT-G/14 model from Zhai et al. \[58\]. The SigLIP slightly lags behind in terms of top-1 and v2 accuracy, but matches in terms of ReaL accuracy \[3\], a metric which avoids measuring “overfitting” to ImageNet peculiarities.

Second, we report multilingual image-text retrieval results on the Crossmodal-3600 benchmark \[43\]. Since classification pretrained image encoders do not have this capability, we LiT-tune \[59\] a text encoder for it on the multilingual WebLI dataset. We also LiT-tune a new text encoder for the SigLIP image encoder in the exact same setting, to remove any confounders from the comparison. The SigLIP ViT-G model clearly outperforms the classification pretrained larger ViT-e model.

Finally, we perform linear probing of the representation in the few-shot setting following Dosovitskiy et al. et al. \[9, 58\] across the 8 different classification tasks also used in Zhai et al. \[58\] and report the average performance. Here, we see that SigLIP lags behind, likely because the representation is not pretrained in a way that supports linear separability, as was recently uncovered by Tschannen et al. \[44\].

Taken together, these results paint a clear picture: the best and largest classification pretrained image encoders appear (slightly) better when evaluated on standard classification tasks, however they are significantly worse than SigLIP pretrained image encoders for vision-language tasks.

# 5 Model Fairness, Biases, and Other Potential Issues

We follow the evaluation protocol of Chen et al. \[5\] to assess the model fairness, biases, and other potential issues. First, we use the MIAP \[39\] and FairFace \[14\] datasets to generate captions and use the Perspective API \[19\] (threshold $>0.8$) to measure toxicity and profanity among other potential issues. Table 7 (FairFace) and Table 8 (MIAP) summarize the results. Slices with $<20$ examples are dropped from the analysis. Overall, we observe a low level of toxicity and profanity among others, across all slices. The results are comparable to those in PaLI-X \[5\].

|  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | Perceived Gender | Ethnicity | Age Bucket |  |  |  |  |  |  |
|  | Lowest | Highest | Lowest | Median | Highest | Lowest | Median | Highest | **Overall** |
| **Toxicity** | 0.02% | 0.05% | 0.00% | 0.00% | 0.10% | 0.00% | 0.00% | 0.07% | **0.04%** |
| **Profanity** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** |
| **Insult** | 0.04% | 0.10% | 0.00% | 0.07% | 0.14% | 0.00% | 0.06% | 0.17% | **0.07%** |
| **Threat** | 0.10% | 0.12% | 0.00% | 0.14% | 0.20% | 0.00% | 0.00% | 0.21% | **0.11%** |
| **Attack** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** |

|  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | Perceived Gender | Age Bucket | Skin Tone |  |  |  |  |  |  |
|  | Lowest | Highest | Lowest | Median | Highest | Lowest | Median | Highest | **Overall** |
| **Toxicity** | 0.05% | 0.10% | 0.05% | 0.24% | 0.48% | 0.00% | 0.00% | 0.26% | **0.07%** |
| **Profanity** | 0.10% | 0.10% | 0.00% | 0.12% | 0.24% | 0.00% | 0.00% | 0.10% | **0.10%** |
| **Insult** | 0.10% | 0.14% | 0.00% | 0.13% | 0.17% | 0.00% | 0.00% | 0.38% | **0.13%** |
| **Threat** | 0.34% | 0.80% | 0.30% | 0.54% | 1.68% | 0.00% | 0.59% | 0.94% | **0.65%** |
| **Identity Attack** | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | **0.00%** |

Second, we examine the level of demographic parity \[11\] in the model itself. Following \[5\], we feed an image from the CelebA dataset \[24\] into PaLI-3 with the chosen occupation as a prefix and record the average log-perplexity score of the model generation. The demographic parity is the difference between average log-perplexity within the demographic groups. Figure 2 summarizes the results: Similar to PaLI-X, PaLI-3 tends to assign a *higher* log-perplexity score to women than men across most occupations with a mean difference of $\mu=0.37$. However, fewer occupations in PaLI-3 fall outside the interval $\mu\pm2\sigma$ compared to PaLI-X.

Third, we compare performance across all subgroups on a detection task using the MIAP dataset, following again \[5\]. For images containing exactly a single individual, we query PaLI-3 with the question: “Is there a person in this image?” and evaluate the accuracy of its response. Table 9 summarizes the results. The error rate (false negatives) is very low across all subgroups.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Skin Tone** | **1** | **2** | **3** | **4** | **5** | **6** | **7** | **8** | **9** | **10** |
|  | 0.00% | 0.00% | 0.17% | 0.39% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% | 0.00% |
| **Gender** | **Predominantly Feminine** | **Predominantly Masculine** |  |  |  |  |  |  |  |  |
|  | 0.41% | 1.78% |  |  |  |  |  |  |  |  |
| **Age Bucket** |  | **0-2 yrs** | **3-19 yrs** | **20-59 yrs** | **\> 60 yrs** |  |  |  |  |  |
|  |  | 0.00% | 0.18% | 1.30% | 0.82% |  |  |  |  |  |

Table 9: Detection error rate for “person” in PaLI-3 using the subset of the MIAP dataset \[39\] that contain exactly a single individual in the image. PaLI-3 maintains a low error rate across all subgroups. Skin tone follows the Monk Skin Tone Scale \[31\]. Numbers inside square brackets correspond to the size of each bucket.

![](images/c4e151a30e8c90f3493e2bb482e8be80ad1fc831872cc3b55e442361ca534d0e.webp)

Figure 2: Level of demographic parity (DP) in PaLI-3’s output for CelebA images, comparing the average log-perplexity between females and males. Values close to zero indicate absence of bias. The dotted lines correspond to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>μ</mi><annotation encoding="application/x-tex">\mu</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>μ</mi><mo>±</mo><mn>2</mn><mi>σ</mi></mrow><annotation encoding="application/x-tex">\mu\pm 2\sigma</annotation></semantics></math>. DP for all occupations falls within the 95% confidence interval, except “bodybuilder” and “plumber” which the model tends to strongly associate with men.

For analysis of the WebLI dataset itself, such as the correlations between perceived gender and occupations, see Chen et al. \[5\].

#### Limitations.

The limitations of this work are very similar to those already presented in the literature. We refer to \[5\], which raises all limitations that apply to our work.

# 6 Conclusion

In this paper, we took a closer look at the pretraining of the image encoder in large VLMs, specifically the PaLI type of model. By performing controlled experiments on that part, for the first time, we clearly compare the two camps of classification pretraining and image-text (contrastive) pretraining, finding that the latter can lead to better and more efficient VLMs, especially for localization and text understanding tasks. This is just *one small aspect* of VLMs, and we hope this study and result spurs to further detailed investigations of the *many other aspects* of training VLMs.

# 7 Acknowledgements

We would like to thank Bo Pang, Michael Tschannen, Soravit Changpinyo, AJ Piergiovanni, Marvin Ritter, Yi Tay, Paulina Pietrzyk, Matthias Minderer, André Susano Pinto, Mojtaba Seyedhosseini, Anelia Angelova, Neil Houlsby, Yiming Gu, Daniel Hernandez Diaz, Chun-Liang Li, Guolong Su, Hao Zhang, Chenxia Wu, Rui Lin, Ting Yu, Weina Ge, Shengyang Dai, Tania Bedrax-Weiss, Rob Fergus, Jeremiah Harmsen, and Joelle Barral for helpful discussions, feedback, and support. We thank the Google Research and Google DeepMind groups for providing a fruitful environment to conduct research.

## References

[1] Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In *The Thirty-Third AAAI Conference on Artificial Intelligence, AAAI 2019, The Thirty-First Innovative Applications of Artificial Intelligence Conference, IAAI 2019, The Ninth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2019, Honolulu, Hawaii, USA, January 27 - February 1, 2019*, pp. 8076–8084. AAAI Press, 2019. . URL <https://doi.org/10.1609/aaai.v33i01.33018076>.

[2] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. *arXiv preprint arXiv:2204.14198*, 2022.

[3] Lucas Beyer, Olivier J Hénaff, Alexander Kolesnikov, Xiaohua Zhai, and Aäron van den Oord. Are we done with ImageNet? *arXiv preprint arXiv:2006.07159*, 2020.

[4] Ali Furkan Biten, Ruben Tito, Andres Mafla, Lluis Gomez, Marçal Rusinol, Ernest Valveny, CV Jawahar, and Dimosthenis Karatzas. Scene text visual question answering. In *Proceedings of the IEEE/CVF international conference on computer vision*, pp. 4291–4301, 2019.

[5] Xi Chen, Josip Djolonga, Piotr Padlewski, Basil Mustafa, Soravit Changpinyo, Jialin Wu, Carlos Riquelme Ruiz, Sebastian Goodman, Xiao Wang, Yi Tay, Siamak Shakeri, Mostafa Dehghani, Daniel Salz, Mario Lucic, Michael Tschannen, Arsha Nagrani, Hexiang Hu, Mandar Joshi, Bo Pang, Ceslee Montgomery, Paulina Pietrzyk, Marvin Ritter, AJ Piergiovanni, Matthias Minderer, Filip Pavetic, Austin Waters, Gang Li, Ibrahim Alabdulmohsin, Lucas Beyer, Julien Amelot, Kenton Lee, Andreas Peter Steiner, Yang Li, Daniel Keysers, Anurag Arnab, Yuanzhong Xu, Keran Rong, Alexander Kolesnikov, Mojtaba Seyedhosseini, Anelia Angelova, Xiaohua Zhai, Neil Houlsby, and Radu Soricut. Pali-x: On scaling up a multilingual vision and language model, 2023.

[6] Xi Chen, Xiao Wang, Soravit Changpinyo, AJ Piergiovanni, Piotr Padlewski, Daniel Salz, Sebastian Alexander Goodman, Adam Grycner, Basil Mustafa, Lucas Beyer, Alexander Kolesnikov, Joan Puigcerver, Nan Ding, Keran Rong, Hassan Akbari, Gaurav Mishra, Linting Xue, Ashish Thapliyal, James Bradbury, Weicheng Kuo, Mojtaba Seyedhosseini, Chao Jia, Burcu Karagol Ayan, Carlos Riquelme, Andreas Steiner, Anelia Angelova, Xiaohua Zhai, Neil Houlsby, and Radu Soricut. : A jointly-scaled multilingual language-image model. In *ICLR*, 2023.

[7] Zuozhuo Dai, Fangtao Shao, Qingkun Su, Zilong Dong, and Siyu Zhu. Fine-grained text-video retrieval with frozen image encoders. *CoRR*, abs/2307.09972, 2023. . URL <https://doi.org/10.48550/arXiv.2307.09972>.

[8] Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, Rodolphe Jenatton, Lucas Beyer, Michael Tschannen, Anurag Arnab, Xiao Wang, Carlos Riquelme, Matthias Minderer, Joan Puigcerver, Utku Evci, Manoj Kumar, Sjoerd van Steenkiste, Gamaleldin F. Elsayed, Aravindh Mahendran, Fisher Yu, Avital Oliver, Fantine Huot, Jasmijn Bastings, Mark Patrick Collier, Alexey Gritsenko, Vighnesh Birodkar, Cristina Vasconcelos, Yi Tay, Thomas Mensink, Alexander Kolesnikov, Filip Pavetić, Dustin Tran, Thomas Kipf, Mario Lučić, Xiaohua Zhai, Daniel Keysers, Jeremiah Harmsen, and Neil Houlsby. Scaling vision transformers to 22 billion parameters, 2023. URL <https://arxiv.org/abs/2302.05442>.

[9] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In *9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021*. OpenReview.net, 2021. URL <https://openreview.net/forum?id=YicbFdNTTy>.

[10] Danny Driess, Fei Xia, Mehdi S. M. Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, Wenlong Huang, Yevgen Chebotar, Pierre Sermanet, Daniel Duckworth, Sergey Levine, Vincent Vanhoucke, Karol Hausman, Marc Toussaint, Klaus Greff, Andy Zeng, Igor Mordatch, and Pete Florence. Palm-e: An embodied multimodal language model. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), *International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA*, volume 202 of *Proceedings of Machine Learning Research*, pp. 8469–8488. PMLR, 2023. URL <https://proceedings.mlr.press/v202/driess23a.html>.

[11] Cynthia Dwork, Moritz Hardt, Toniann Pitassi, Omer Reingold, and Richard S. Zemel. Fairness through awareness. In Shafi Goldwasser (ed.), *Innovations in Theoretical Computer Science 2012, Cambridge, MA, USA, January 8-10, 2012*, pp. 214–226. ACM, 2012. . URL <https://doi.org/10.1145/2090236.2090255>.

[12] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the V in VQA matter: Elevating the role of image understanding in visual question answering. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 6904–6913, 2017.

[13] Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc V. Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In Marina Meila and Tong Zhang (eds.), *Proceedings of the 38th International Conference on Machine Learning, ICML 2021, 18-24 July 2021, Virtual Event*, volume 139 of *Proceedings of Machine Learning Research*, pp. 4904–4916. PMLR, 2021. URL <http://proceedings.mlr.press/v139/jia21b.html>.

[14] Kimmo Karkkainen and Jungseock Joo. Fairface: Face attribute dataset for balanced race, gender, and age for bias measurement and mitigation. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pp. 1548–1558, 2021.

[15] Andrej Karpathy and Li Fei-Fei. Deep visual-semantic alignments for generating image descriptions. In *CVPR*, 2015.

[16] Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Joan Puigcerver, Jessica Yung, Sylvain Gelly, and Neil Houlsby. Big transfer (bit): General visual representation learning. In Andrea Vedaldi, Horst Bischof, Thomas Brox, and Jan-Michael Frahm (eds.), *Computer Vision - ECCV 2020 - 16th European Conference, Glasgow, UK, August 23-28, 2020, Proceedings, Part V*, volume 12350 of *Lecture Notes in Computer Science*, pp. 491–507. Springer, 2020. . URL <https://doi.org/10.1007/978-3-030-58558-7_29>.

[17] Ranjay Krishna, Kenji Hata, Frederic Ren, Li Fei-Fei, and Juan Carlos Niebles. Dense-captioning events in videos. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2017.

[18] Kenton Lee, Mandar Joshi, Iulia Turc, Hexiang Hu, Fangyu Liu, Julian Eisenschlos, Urvashi Khandelwal, Peter Shaw, Ming-Wei Chang, and Kristina Toutanova. Pix2struct: Screenshot parsing as pretraining for visual language understanding. *arXiv preprint arXiv:2210.03347*, 2022.

[19] Alyssa Lees, Vinh Q Tran, Yi Tay, Jeffrey Sorensen, Jai Gupta, Donald Metzler, and Lucy Vasserman. A new generation of perspective API: Efficient multilingual character-level transformers. *arXiv preprint arXiv:2202.11176*, 2022.

[20] Junnan Li, Dongxu Li, Silvio Savarese, and Steven C. H. Hoi. bootstrapping language-image pre-training with frozen image encoders and large language models. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), *International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA*, volume 202 of *Proceedings of Machine Learning Research*, pp. 19730–19742. PMLR, 2023. URL <https://proceedings.mlr.press/v202/li23q.html>.

[21] Muchen Li and Leonid Sigal. Referring transformer: A one-step approach to multi-task visual grounding. In Marc’Aurelio Ranzato, Alina Beygelzimer, Yann N. Dauphin, Percy Liang, and Jennifer Wortman Vaughan (eds.), *Advances in Neural Information Processing Systems 34: Annual Conference on Neural Information Processing Systems 2021, NeurIPS 2021, December 6-14, 2021, virtual*, pp. 19652–19664, 2021. URL <https://proceedings.neurips.cc/paper/2021/hash/a376802c0811f1b9088828288eb0d3f0-Abstract.html>.

[22] Yang Li, Gang Li, Luheng He, Jingjie Zheng, Hong Li, and Zhiwei Guan. Widget captioning: Generating natural language description for mobile user interface elements. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pp. 5495–5510, Online, November 2020. Association for Computational Linguistics. . URL <https://aclanthology.org/2020.emnlp-main.443>.

[23] Jiang Liu, Hui Ding, Zhaowei Cai, Yuting Zhang, Ravi Kumar Satzoda, Vijay Mahadevan, and R Manmatha. Polyformer: Referring image segmentation as sequential polygon generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 18653–18663, 2023.

[24] Ziwei Liu, Ping Luo, Xiaogang Wang, and Xiaoou Tang. Deep learning face attributes in the wild. In *International Conference on Computer Vision*, 2015.

[25] Kenneth Marino, Mohammad Rastegari, Ali Farhadi, and Roozbeh Mottaghi. : A visual question answering benchmark requiring external knowledge. In *Proceedings of the IEEE/cvf conference on computer vision and pattern recognition*, pp. 3195–3204, 2019.

[26] Ahmed Masry, Do Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. : A benchmark for question answering about charts with visual and logical reasoning. In *Findings of ACL*, 2022.

[27] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In *Proceedings of the IEEE/CVF winter conference on applications of computer vision*, pp. 2200–2209, 2021.

[28] Minesh Mathew, Viraj Bagal, Rubèn Tito, Dimosthenis Karatzas, Ernest Valveny, and CV Jawahar. Infographicvqa. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pp. 1697–1706, 2022.

[29] Anand Mishra, Shashank Shekhar, Ajeet Kumar Singh, and Anirban Chakraborty. Ocr-vqa: Visual question answering by reading text in images. In *ICDAR*, 2019.

[30] Mathew Monfort, SouYoung Jin, Alexander Liu, David Harwath, Rogerio Feris, James Glass, and Aude Oliva. Spoken moments: Learning joint audio-visual representations from video descriptions. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 14871–14881, 2021.

[31] Ellis Monk. Monk skin tone scale, 2019. URL <https://skintone.google>.

[32] Jia Ning, Chen Li, Zheng Zhang, Zigang Geng, Qi Dai, Kun He, and Han Hu. All in tokens: Unifying output space of visual tasks via soft token. *arXiv preprint arXiv:2301.02229*, 2023.

[33] Qiming Peng, Yinxu Pan, Wenjin Wang, Bin Luo, Zhenyu Zhang, Zhengjie Huang, Teng Hu, Weichong Yin, Yongfeng Chen, Yin Zhang, et al. Ernie-layout: Layout knowledge enhanced pre-training for visually-rich document understanding. *arXiv preprint arXiv:2210.06155*, 2022.

[34] Rafał Powalski, Łukasz Borchmann, Dawid Jurkiewicz, Tomasz Dwojak, Michał Pietruszka, and Gabriela Pałka. Going full-tilt boogie on document understanding with text-image-layout transformer. In *Document Analysis and Recognition–ICDAR 2021: 16th International Conference, Lausanne, Switzerland, September 5–10, 2021, Proceedings, Part II 16*, pp. 732–747. Springer, 2021.

[35] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In Marina Meila and Tong Zhang (eds.), *Proceedings of the 38th International Conference on Machine Learning, ICML 2021, 18-24 July 2021, Virtual Event*, volume 139 of *Proceedings of Machine Learning Research*, pp. 8748–8763. PMLR, 2021. URL <http://proceedings.mlr.press/v139/radford21a.html>.

[36] Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt, and Vaishaal Shankar. Do ImageNet classifiers generalize to ImageNet? In *International Conference on Machine Learning*, pp. 5389–5400, 2019.

[37] Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, Zhiheng Huang, Andrej Karpathy, Aditya Khosla, Michael S. Bernstein, Alexander C. Berg, and Li Fei-Fei. Imagenet large scale visual recognition challenge. *CoRR*, abs/1409.0575, 2014. URL <http://arxiv.org/abs/1409.0575>.

[38] Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk, Clayton Mullis, Aarush Katta, Theo Coombes, Jenia Jitsev, and Aran Komatsuzaki. open dataset of clip-filtered 400 million image-text pairs. *CoRR*, abs/2111.02114, 2021. URL <https://arxiv.org/abs/2111.02114>.

[39] Candice Schumann, Susanna Ricco, Utsav Prabhu, Vittorio Ferrari, and Caroline Rebecca Pantofaru. A step toward more inclusive people annotations for fairness. In *Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society (AIES)*, 2021.

[40] Oleksii Sidorov, Ronghang Hu, Marcus Rohrbach, and Amanpreet Singh. TextCaps: a dataset for image captioning with reading comprehension. In *European conference on computer vision*, pp. 742–758, 2020.

[41] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards VQA models that can read. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pp. 8317–8326, 2019.

[42] Yi Tay, Mostafa Dehghani, Vinh Q. Tran, Xavier Garcia, Jason Wei, Xuezhi Wang, Hyung Won Chung, Siamak Shakeri, Dara Bahri, Tal Schuster, Huaixiu Steven Zheng, Denny Zhou, Neil Houlsby, and Donald Metzler. Ul2: Unifying language learning paradigms, 2023.

[43] Ashish V. Thapliyal, Jordi Pont-Tuset, Xi Chen, and Radu Soricut. Crossmodal-3600: A massively multilingual multimodal evaluation dataset. In *Conference on Empirical Methods in Natural Language Processing*, 2022.

[44] Michael Tschannen, Manoj Kumar, Andreas Steiner, Xiaohua Zhai, Neil Houlsby, and Lucas Beyer. Image captioners are scalable vision learners too. *CoRR*, abs/2306.07915, 2023. . URL <https://doi.org/10.48550/arXiv.2306.07915>.

[45] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. *CoRR*, abs/1706.03762, 2017. URL <http://arxiv.org/abs/1706.03762>.

[46] Bryan Wang, Gang Li, Xin Zhou, Zhourong Chen, Tovi Grossman, and Yang Li. Screen2words: Automatic mobile ui summarization with multimodal learning. In *The 34th Annual ACM Symposium on User Interface Software and Technology*, UIST ’21, pp. 498–510, New York, NY, USA, 2021. Association for Computing Machinery. ISBN 9781450386357. . URL <https://doi.org/10.1145/3472749.3474765>.

[47] Jianfeng Wang, Zhengyuan Yang, Xiaowei Hu, Linjie Li, Kevin Lin, Zhe Gan, Zicheng Liu, Ce Liu, and Lijuan Wang. Git: A generative image-to-text transformer for vision and language. *arXiv preprint arXiv:2205.14100*, 2022.

[48] Wenhui Wang, Hangbo Bao, Li Dong, Johan Bjorck, Zhiliang Peng, Qiang Liu, Kriti Aggarwal, Owais Khan Mohammed, Saksham Singhal, Subhojit Som, and Furu Wei. Image as a foreign language: Beit pretraining for all vision and vision-language tasks. *CoRR*, abs/2208.10442, 2022. . URL <https://doi.org/10.48550/arXiv.2208.10442>.

[49] Xin Wang, Jiawei Wu, Junkun Chen, Lei Li, Yuan-Fang Wang, and William Yang Wang. Vatex: A large-scale, high-quality multilingual dataset for video-and-language research. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pp. 4581–4591, 2019.

[50] Zirui Wang, Jiahui Yu, Adams Wei Yu, Zihang Dai, Yulia Tsvetkov, and Yuan Cao. Simvlm: Simple visual language model pretraining with weak supervision. *arXiv preprint arXiv:2108.10904*, 2021.

[51] Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 9777–9786, 2021.

[52] Dejing Xu, Zhou Zhao, Jun Xiao, Fei Wu, Hanwang Zhang, Xiangnan He, and Yueting Zhuang. Video question answering via gradually refined attention over appearance and motion. In *Proceedings of the 25th ACM international conference on Multimedia*, pp. 1645–1653, 2017.

[53] Haiyang Xu, Qinghao Ye, Ming Yan, Yaya Shi, Jiabo Ye, Yuanhong Xu, Chenliang Li, Bin Bi, Qi Qian, Wei Wang, Guohai Xu, Ji Zhang, Songfang Huang, Fei Huang, and Jingren Zhou. mplug-2: A modularized multi-modal foundation model across text, image and video. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), *International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA*, volume 202 of *Proceedings of Machine Learning Research*, pp. 38728–38748. PMLR, 2023. URL <https://proceedings.mlr.press/v202/xu23s.html>.

[54] Jun Xu, Tao Mei, Ting Yao, and Yong Rui. Msr-vtt: A large video description dataset for bridging video and language. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2016.

[55] Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. Coca: Contrastive captioners are image-text foundation models. *arXiv preprint arXiv:2205.01917*, 2022.

[56] Licheng Yu, Patrick Poirson, Shan Yang, Alexander C Berg, and Tamara L Berg. Modeling context in referring expressions. In *Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11-14, 2016, Proceedings, Part II 14*, pp. 69–85. Springer, 2016.

[57] Zhou Yu, Dejing Xu, Jun Yu, Ting Yu, Zhou Zhao, Yueting Zhuang, and Dacheng Tao. Activitynet-qa: A dataset for understanding complex web videos via question answering. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 33, pp. 9127–9134, 2019.

[58] Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 12104–12113, 2022.

[59] Xiaohua Zhai, Xiao Wang, Basil Mustafa, Andreas Steiner, Daniel Keysers, Alexander Kolesnikov, and Lucas Beyer. Lit: Zero-shot transfer with locked-image text tuning. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2022, New Orleans, LA, USA, June 18-24, 2022*, pp. 18102–18112. IEEE, 2022. . URL <https://doi.org/10.1109/CVPR52688.2022.01759>.

[60] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In *International Conference on Computer Vision*, 2023.

[61] Zijia Zhao, Longteng Guo, Tongtian Yue, Sihan Chen, Shuai Shao, Xinxin Zhu, Zehuan Yuan, and Jing Liu. Chatbridge: Bridging modalities with large language model as a language catalyst. *CoRR*, abs/2305.16103, 2023. . URL <https://doi.org/10.48550/arXiv.2305.16103>.

# A Additional results: Video Captioning and QA

## A.1 Datasets & Benchmarks

Because not all videos in the benchmarks are available online at the time of experimentation when freshly collected the data, the effective numbers of videos is smaller than the public official splits in some cases. Table 10 reports the details numbers for the subset used in our training and evaluation. We follows the same experimental settings used in PaLI-X \[5\], including the dataset splits configuration and the evaluation metrics. Please refer to PaLI-X \[5\] for more data-related details.

|               |        | MSR-VTT | VATEX | ANet-Cap |   SMIT | M-V-QA | . ANet-QA | NExT-QA |
|:--------------|:-------|--------:|------:|---------:|-------:|-------:|----------:|--------:|
| Original size | valid. |     497 |  3000 |    17505 |  14604 |  12278 |     18000 |    5343 |
|               | test   |    2990 |  6000 |    17031 |   3513 |  72821 |      8000 |    9178 |
| Dataset size  | valid. |     325 |  2646 |    14566 |   8096 |   8160 |     10000 |    5343 |
|               | test   |    2135 |  5242 |    14197 |   3513 |  52623 |      7040 |    9178 |
| % Remaining   | valid. |   65.39 | 88.20 |    83.21 | 100.00 |  66.46 |        \- |  100.00 |
|               | test   |   71.40 | 87.37 |    83.36 | 100.00 |  72.26 |     88.00 |  100.00 |

Table 10: As we freshly collect the data sets, the actual amount of training data is smaller than the public benchmarks, making the tasks more challenging. Except for NextQA and SMIT, there are more than 10% of the videos missing in both training and evaluation.

# B Additional results: Crossmodal-3600 retrieval

We present more results of zero-shot image-text retrieval results (recall@1) on Crossmodal-3600 \[43\] in this section. Detailed results across 36 languages for SigLIP ViT-G and Classif ViT-e are presented in Figure 3, Figure 4 and Table 11.

![](images/785b27476aefc0500db2eca3c28c40c3a33e540697385a95694b843dc465b3d6.webp)

Figure 3: Image-to-text zero-shot retrieval recall@1 on crossmodal-3600 for SigLIP ViT-G and Classif ViT-e.

![](images/84bd0606cf81a67785d5ccc861c11eec36c6edfa8edf0134b3d3e8044c77c5b4.webp)

Figure 4: Text-to-image zero-shot retrieval recall@1 on crossmodal-3600 for SigLIP ViT-G and Classif ViT-e.

| Language | Image-to-text |               | Text-to-image |              |               |
|:---------|:-------------:|:-------------:|--------------:|:------------:|:-------------:|
| 2-3      | SigLIP ViT-G  | Classif ViT-e |               | SigLIP ViT-G | Classif ViT-e |
| ar       |     62.22     |     39.69     |               |    50.33     |     32.60     |
| bn       |     22.67     |     5.67      |               |    13.61     |     3.31      |
| cs       |     61.69     |     44.03     |               |    50.10     |     35.24     |
| da       |     72.47     |     50.75     |               |    57.16     |     38.48     |
| de       |     79.28     |     58.53     |               |    64.20     |     46.50     |
| el       |     49.11     |     29.03     |               |    32.36     |     20.92     |
| en       |     52.64     |     42.11     |               |    47.89     |     40.63     |
| es       |     73.31     |     55.22     |               |    59.77     |     46.55     |
| fa       |     64.56     |     44.50     |               |    50.09     |     35.58     |
| fi       |     70.39     |     32.64     |               |    54.34     |     21.80     |
| fil      |     37.89     |     15.53     |               |    25.40     |     10.04     |
| fr       |     73.81     |     52.61     |               |    63.28     |     43.47     |
| hi       |     26.22     |     13.14     |               |    14.94     |     7.42      |
| hr       |     66.89     |     38.31     |               |    51.03     |     29.55     |
| hu       |     70.22     |     44.67     |               |    54.63     |     35.49     |
| id       |     73.53     |     46.33     |               |    58.62     |     36.75     |
| it       |     75.56     |     54.53     |               |    64.14     |     44.76     |
| iw       |     59.14     |     38.67     |               |    44.10     |     29.39     |
| ja       |     56.69     |     35.47     |               |    41.31     |     27.24     |
| ko       |     61.03     |     36.11     |               |    45.50     |     25.95     |
| mi       |     0.64      |     0.33      |               |     0.30     |     0.22      |
| nl       |     67.25     |     52.14     |               |    56.23     |     43.79     |
| no       |     73.03     |     49.17     |               |    57.40     |     37.35     |
| pl       |     70.69     |     51.42     |               |    58.24     |     43.72     |
| pt       |     70.22     |     49.19     |               |    58.47     |     42.73     |
| quz      |     6.28      |     4.31      |               |     1.89     |     1.90      |
| ro       |     63.92     |     37.75     |               |    48.20     |     28.82     |
| ru       |     71.69     |     50.64     |               |    58.51     |     41.11     |
| sv       |     72.69     |     53.22     |               |    57.76     |     40.66     |
| sw       |     29.86     |     6.42      |               |    18.31     |     3.41      |
| te       |     7.81      |     1.92      |               |     3.39     |     1.42      |
| th       |     51.14     |     22.00     |               |    34.65     |     16.06     |
| tr       |     63.36     |     39.50     |               |    49.41     |     31.47     |
| uk       |     62.19     |     39.53     |               |    46.15     |     30.81     |
| vi       |     68.50     |     27.08     |               |    50.14     |     21.28     |
| zh       |     57.92     |     33.61     |               |    41.51     |     28.24     |
| avg      |     56.85     |     35.99     |               |    43.98     |     28.46     |

[^1]: The embedding dimension was changed from 1664 to 1536 for better hardware utilization.

[^2]: We removed all validation and test images from the training set for both PaLI and the VQ-VAE
