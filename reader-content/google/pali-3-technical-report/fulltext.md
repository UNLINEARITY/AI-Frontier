---
id: google:pali-3-technical-report
title: PaLI-3 Vision Language Models: Smaller, Faster, Stronger
source_url: https://arxiv.org/abs/2310.09199
source_sha256: d4767d1ee3f2a08edd41b668b0e38317e5d8387a14027638763aa0f3ce344c46
ocr_sha256: a4d9842e7456de59e857680c3ab47e7d70b1eeab4a86c772cbdd1e07d5058e29
---

# PALI-3 VISION LANGUAGE MODELS: SMALLER, FASTER, STRONGER

Xi Chen $^{\star}$ Xiao Wang $^{\star}$ Lucas Beyer $^{\star}$ Alexander Kolesnikov $_{2}$ Jialin Wu $_{1}$ Paul Voigtlaender $_{1}$ Basil Mustafa $_{2}$ Sebastian Goodman $_{1}$ Ibrahim Alabdulmohsin $_{2}$ Piotr Padlewski $_{2}$ Daniel Salz $_{1}$ Xi Xiong $_{3}$ Daniel Vlasic $_{3}$ Filip Pavetic $_{2}$ Keran Rong $_{2}$ Tianli Yu $_{3}$ Daniel Keysers $_{2}$ Xiaohua Zhai $^{\star\dagger}_{2}$ Radu Soricut $^{\dagger}_{1}$

$^{1}$ Google Research $^{2}$ Google DeepMind $^{3}$ Google Cloud

## ABSTRACT

This paper presents PaLI-3, a smaller, faster, and stronger vision language model (VLM) that compares favorably to similar models that are 10x larger. As part of arriving at this strong performance, we compare Vision Transformer (ViT) models pretrained using classification objectives to contrastively (SigLIP) pretrained ones. We find that, while slightly underperforming on standard image classification benchmarks, SigLIP-based PaLI shows superior performance across various multimodal benchmarks, especially on localization and visually-situated text understanding. We scale the SigLIP image encoder up to 2 billion parameters, and achieves a new state-of-the-art on multilingual cross-modal retrieval. We hope that PaLI-3, at only 5B parameters, rekindles research on fundamental pieces of complex VLMs, and could fuel a new generation of scaled-up models.

## 1 INTRODUCTION

The scaling of vision-language models (VLM) to tens and even hundreds of billions of parameters (Chen et al., 2023b; Alayrac et al., 2022; Chen et al., 2023a; Driess et al., 2023) has shown ever-increasing performance. Meanwhile, models at a smaller scale remain critical, as they are more practical to train and serve, more environmentally-friendly, and support faster research cycles for model design.

In the spirit of focusing on smaller-scale modeling, we present PaLI-3, the third-generation family of PaLI (Chen et al., 2023b) models. Using a pretrained backbone with only 5B total parameters, we refine the training recipe and achieve competitive and new state-of-the-art (SOTA) results on various VLM benchmarks. Our new recipe has three main components: contrastive pretraining of image encoder on web-scale image-text data (Zhai et al., 2023), an improved dataset mixture for PaLI multimodal training, and training at higher resolutions.

PaLI-3 achieves new SOTA results on tasks that require visually-situated text understanding and object localization, including eight visually-situated text understanding tasks and the referring expression segmentation task on RefCOCO (Yu et al., 2016), along with strong performance on a wide range of classical vision tasks. As part of this work, we also introduce a SOTA multilingual contrastive vision model scaled to 2B parameters, obtained using the recently-introduced SigLIP recipe (Zhai et al., 2023). Additionally, we perform focused ablation studies to compare the classification pretrained Vision Transformer (ViT) backbones (Dosovitskiy et al., 2021) with contrastively pretrained ones (SigLIP). This further confirms the viability of pretraining visual encoders on noisy web-scale image-text data, as a preferable alternative to training on classification-style data.

Our contributions are summarized as follows:

1. We compare classification pretrained ViT models (Dosovitskiy et al., 2021) to contrastively pretrained SigLIP models using the PaLI framework (Chen et al., 2023b). We find that the contrastively pretrained models work significantly better for visually-situated text understanding tasks and localization tasks.

2. Our model achieves SOTA performance on 10+ diverse vision-language benchmarks while being 10x smaller in size compared to the current SOTA model Chen et al. (2023a). For understanding visually-situated text, the improvement is by a particularly large margin.

3. Despite not pretraining on any video data, our model achieves new SOTA on several video QA benchmarks, indicative of powerful generalization abilities.

4. We introduce the 2 billion parameter (ViT-G) multilingual SigLIP model trained on WebLI (Chen et al., 2023b), which sets a new state-of-the-art on the multilingual cross-modal retrieval benchmark Thapliyal et al. (2022) across 36 languages.

## 2 RELATED WORK

Recent large vision language models (VLMs) use pretrained image encoders as part of the larger model, some pretrain it with supervised classification (PaLI (Chen et al., 2023b), PaLI-X (Chen et al., 2023a), PaLM-E (Driess et al., 2023)), some use pretrained CLIP encoders (BLIPv2 (Li et al., 2023), CrossTVR (Dai et al., 2023), ChatBridge (Zhao et al., 2023)) and some with custom multimodal pretraining (Flamingo (Alayrac et al., 2022), BEiT3 (Wang et al., 2022b), CoCa (Yu et al., 2022), SimVLM (Wang et al., 2021b)). In this paper we compare two dominant ways to pretrain image encoders using the PaLI framework: classification pretraining using large weakly labeled datasets (JFT, as in Kolesnikov et al., 2020; Zhai et al., 2022a; Dehghani et al., 2023) and contrastive pretraining on web-scale noisy data (WebLI, as in Zhai et al., 2023).

A recent finding spanning across PaLI (Chen et al., 2023b) and PaLI-X (Chen et al., 2023a) is that scaling up the classification pretrained image encoder seems more promising than was previously believed (Alayrac et al., 2022). Specifically, while classic image-only benchmarks such as ImageNet seem to indicate saturating performance from scaling pretraining of image-only models (Zhai et al., 2022a), PaLI shows that by scaling up the vision encoder from ViT-G (2B) to ViT-e (4B), the improvements on VL tasks are more noticeable than on ImageNet. PaLI-X further scaled up both the vision and language components, showing that these larger image encoders keep bringing benefit when plugged into large VLMs. This finding suggests that there is more to be found regarding the pretraining of image encoders in the context of VLMs, which may lead to different conclusions when looking at VLM tasks as compared to of “pure” vision tasks. In this paper, we dive into the impact of the image encoder for VLMs, by directly comparing classification pretrained vision models to contrastively pretrained ones, and reveal that the latter are vastly superior on a variety of tasks, especially localization and visually-situated text understanding.

One can split multimodal understanding capabilities into largely two categories: natural scene understanding (captioning, VQA, object detection/localization), and visually-situated text understanding (document and infographics QA). These groups of tasks require different granularity of understanding, and previous VLMs have largely focused on one type of tasks, leading to their training recipes being attuned to that type of tasks. For example PaLI-17B (Chen et al., 2023b) and Pix2struct (Lee et al., 2022) showed strong performance only on one of the two categories, respectively. The recent PaLI-X (Chen et al., 2023a) achieves SOTA performance on both categories, based on an improved OCR-related training recipe, and a significantly larger 55B parameter model. In this work, we combine the advantage of contrastively-pretrained ViT and a further improved and balanced training recipe into PaLI-3, and demonstrate that SOTA level performance on both the above categories of multimodal understanding is achievable even at 5B parameter scale.

## 3 MODEL

### 3.1 ARCHITECTURE

On a high level, the architecture follows Chen et al. (2023b;a): a ViT encodes the image into tokens which, together with text input (the question, prompt, instruction), are passed to an encoder-decoder transformer (Vaswani et al., 2017) that generates a text output.

![](images/55223188f8bc9bb6b38d0f5089d17c91582d270399a8709d9a306239c7c909d2.webp)  
Figure 1: Overview of the PaLI-3 (5B) model: images are encoded into visual tokens individually by the contrastively pretrained 2B SigLIP vision model. Along with a query, these visual tokens are passed to an 3B encoder-decoder UL2 Transformer which produces the desired answer. In such a setup, a contrastively pretrained model provides significantly more useful tokens than one classification pretrained model as in previous PaLI models.

Visual component The vision backbone of PaLI-3 is initialized from a contrastively pretrained ViT-G/14 $^{2}$ (Zhai et al., 2022a) model (approx. 2B parameters) using the SigLIP (Zhai et al., 2023) training recipe. In short, an image embedding ViT-G/14 and a text embedding transformer are trained to separately embed images and texts, such that a binary classifier using the sigmoid cross-entropy of the dot product of image and text embeddings correctly classifies whether the respective image and text correspond to each other or not. This is similar to CLIP (Radford et al., 2021) and ALIGN (Jia et al., 2021), but was shown to be more efficient, scalable, and robust (Zhai et al., 2023). This is done in order to pretrain the ViT image embedding component, hence the text embedding transformer is discarded when inserting the ViT into PaLI.

$^{2}$ The embedding dimension was changed from 1664 to 1536 for better hardware utilization.

Full PaLI model The outputs of the ViT image encoder before pooling form the visual tokens, which are linearly projected and prepended to the embedded input text tokens. Together, these tokens are passed into a pretrained 3B parameter UL2 encoder-decoder language model (Tay et al., 2023), which generates text output. The text input to the model typically consists of a prompt that describes the type of task (e.g., “Generate the alt\_text in $\langle lang\rangle$ at $\langle pos\rangle$ ” for captioning tasks) and encode necessary textual input for the task (e.g., “Answer in $\langle lang\rangle$: $\{question\}$ ” for VQA tasks).

### 3.2 STAGES OF TRAINING

The training procedure is similar to that of PaLI and PaLI-X and consists of multiple stages:

Stage 0: Unimodal pretraining. The image encoder is pretrained contrastively on image-text pairs from the web, following the SigLIP training protocol (Zhai et al., 2023). This differs from PaLI and PaLI-X, where a JFT classification pretrained encoder was used. We use a model-based filtering approach similar to that in Schuhmann et al. (2021) that retains about 40% of the pairs. The image encoder is trained at resolution $224 \times 224$. The text encoder-decoder is a 3B UL2 model trained following the mixture of denoisers procedure described by Tay et al. (2023).

Stage 1: Multimodal training. Here, the image encoder is combined with the text encoder-decoder as described earlier and in Figure 1. Then, this combined PaLI model is trained on a multimodal task and data mixture, albeit keeping the image encoder frozen and using its native (224×224) resolution. The main mixture component is again derived from the WebLI dataset by heuristic filtering of the text quality and using the SplitCap training objective (Chen et al., 2023b). Further ingredients inherited from (Chen et al., 2023b) are multilingual captioning on CC3M-35L and WebLI OCR, cross-lingual VQA and VQG using VQ²A-CC3M-35L, object-aware VQA, as well as object detection. Notably, we do not include task or data derived from video (this was done in PaLI-X), but PaLI-3 retains competitive performance on these benchmarks thanks to its strong image encoder. We do, however, further improve document and text understanding capabilities by enriching WebLI with PDF documents with dense text and web-images described as posters or documents, in over 100 languages.

Table 1: Performance comparison between contrastively pre-trained (“SigLIP”) models and classification pre-trained (“Classif”) ViT image encoders using the same PaLI setup, across a wide range of tasks. While linear classification few-shot probing (first column) suggests SigLIP encoders are worse across many tasks, when plugged into PaLI and transferred, they show clear improvements. On the most complicated and detailed image understanding tasks, SigLIP models outperform Classif models by a large margin. Captioning numbers are CIDEr scores, where XM3600 shows the English performance in the first column, and the average across other languages in the second column. RefCOCO numbers are mIoU scores (details in Section 4.3).

<table><tr><td rowspan="2" colspan="2"></td><td>Probe</td><td colspan="3">Captioning</td><td colspan="3">VQA</td><td colspan="3">RefCOCO</td></tr><tr><td>8 tasks</td><td>COCO</td><td colspan="2">XM3600</td><td>v2</td><td>OK</td><td>Text</td><td>val</td><td>+</td><td>g</td></tr><tr><td rowspan="2">G/14</td><td>Classif</td><td>88.1</td><td>139.9</td><td>94.5</td><td>44.7</td><td>76.7</td><td>57.2</td><td>31.9</td><td>51.6</td><td>43.5</td><td>43.4</td></tr><tr><td>SigLIP</td><td>-2.5</td><td>+0.4</td><td>+1.6</td><td>+0.7</td><td>+0.8</td><td>+1.4</td><td>+18.7</td><td>+15.1</td><td>+19.1</td><td>+17.7</td></tr><tr><td rowspan="2">L/16</td><td>Classif</td><td>86.2</td><td>132.6</td><td>93.0</td><td>42.3</td><td>73.7</td><td>55.6</td><td>24.9</td><td>46.9</td><td>38.8</td><td>38.8</td></tr><tr><td>SigLIP</td><td>-2.8</td><td>+3.2</td><td>+1.4</td><td>+1.4</td><td>+1.9</td><td>+1.9</td><td>+16.2</td><td>+17.4</td><td>+20.9</td><td>+20.1</td></tr><tr><td rowspan="2">B/16</td><td>Classif</td><td>83.7</td><td>127.7</td><td>91.7</td><td>40.7</td><td>72.3</td><td>54.7</td><td>22.5</td><td>46.3</td><td>38.1</td><td>38.4</td></tr><tr><td>SigLIP</td><td>-2.6</td><td>+3.6</td><td>-2.0</td><td>-0.2</td><td>+1.4</td><td>+0.9</td><td>+13.3</td><td>+16.8</td><td>+19.6</td><td>+19.3</td></tr></table>

Stage 2: Resolution increase. High-resolution input is a widely accepted way of increasing performance, both due to making more details from the image perceptible, and due to increasing model power via increased sequence length. We increase PaLI-3's resolution by fine-tuning the whole model (unfreezing the image encoder) with a short curriculum of increasing resolutions, keeping checkpoints at $812 \times 812$ and $1064 \times 1064$ resolution. The data mixture focuses on the part that involves visually-situated text and object detection.

Task specialization (transfer). Finally, for each individual task (benchmark), we fine-tune the PaLI-3 model with frozen ViT image encoder on the task's training data as described in the corresponding section. For most tasks, we fine-tune the 812×812 resolution checkpoint, but for two document understanding tasks, we go up to 1064×1064 resolution.

## 4 EXPERIMENTS

### 4.1 CLASSIFICATION OR CONTRASTIVELY PRETRAINED VIT?

We first perform a controlled comparison of different ViT models within the PaLI framework. We consider two types of ViT models: classification pretrained (“Classif”) on the JFT dataset and contrastively pretrained on the WebLI dataset (“SigLIP”). We perform these experiments using a fixed $224 \times 224$ resolution (i.e. only include Stage 1) to save compute. We further shorten the Stage 1 phase to 20% of the full PaLI-3 schedule used in the remainder of this paper.

The results in Table 1 paint a clear picture overall: While the few-shot linear classification (Dosovitskiy et al., 2021) of SigLIP models falls behind, when used in PaLI-3, SigLIP models provide moderate gains on “simpler” tasks such as captioning and question-answering, and large gains for more “complicated” scene-text and spatial understanding tasks such as TextVQA and RefCOCO variants. This motivates the departure from classification pretrained image encoders, and switching to sigmoid-contrastively pretrained ones for building PaLI-3.

Table 2: Results on benchmarks more focused on understanding visually-situated text. TextCaps, TextVQA, STVQA, InfographicVQA and DocVQA are all evaluated using the corresponding official evaluation server. Methods marked by " $^{\dagger}$ " are trained on additional VQA data similar to the target benchmark, before finetuning on the target benchmark. For ChartQA, we compare with similar setups by finetuning without chain-of-thought or similar prompting techniques. The SOTA models are (a) Chen et al. (2023a), (b) Powalski et al. (2021), (c) Peng et al. (2022).

<table><tr><td>Model</td><td>Text Caps</td><td>Text VQA</td><td>ST VQA</td><td>OCR VQA</td><td>Info VQA</td><td>Doc VQA</td><td>AI2D</td><td>Chart QA</td><td>Screen2 Words</td><td>Widget Cap</td><td>Avg. of first 8</td></tr><tr><td colspan="12">with OCR pipeline input</td></tr><tr><td>SOTA</td><td>163.7(a)</td><td>80.78(a)</td><td>84.5(a)</td><td>77.3(a)</td><td>61.2(b)†</td><td>88.4(c)†</td><td>81.4(a)</td><td>72.3(a)</td><td>-</td><td>-</td><td>88.7</td></tr><tr><td>PaLI-3</td><td>164.3</td><td>80.78</td><td>85.7</td><td>77.8</td><td>62.4</td><td>88.6</td><td>75.2</td><td>69.5</td><td>-</td><td>-</td><td>88.0 (-0.7)</td></tr><tr><td colspan="12">without OCR pipeline input</td></tr><tr><td>SOTA</td><td>147.0(a)</td><td>71.44(a)</td><td>79.9(a)</td><td>75.0(a)</td><td>49.2(a)</td><td>80.0(a)</td><td>81.2(a)</td><td>70.9(a)</td><td>127.9(a)</td><td>153.0(a)</td><td>81.8</td></tr><tr><td>PaLI-3</td><td>158.8</td><td>79.51</td><td>84.1</td><td>76.7</td><td>57.8</td><td>87.6</td><td>75.2</td><td>70.0</td><td>130.7</td><td>159.8</td><td>86.2 (+4.4)</td></tr></table>

### 4.2 VISUALLY-SITUATED TEXT UNDERSTANDING

We evaluate PaLI-3 on visually-situated text understanding tasks: TextCaps (Sidorov et al., 2020), TextVQA (Singh et al., 2019), STVQA (Biten et al., 2019), OCRVQA (Mishra et al., 2019), InfographicVQA (Mathew et al., 2022), DocVQA (Mathew et al., 2021), ChartQA (Masry et al., 2022), Scree2Words (Wang et al., 2021a), and WidgetCap (Li et al., 2020). The images in those datasets span a wide range of domains such as natural images, illustrations, documents and user interfaces.

For the InfographicVQA and DocVQA benchmarks we fine-tune the $1064 \times 1064$ resolution model, all others use the $812 \times 812$ one. We report the standard metrics for each benchmark, namely: CIDEr score for all the Image Captioning benchmarks; VQA accuracy for VQAv2, OKVQA, and TextVQA; Average Normalized Levenshtein Similarity (ANLS) for ST-VQA, DocVQA and InfographicsVQA; Exact match (EM) for TallyQA, OCR-VQA and AI2D; Relaxed-Accuracy (RA) for ChartQA. For visually-situated text understanding, external OCR systems are usually leveraged to provide OCR annotations of the image as and additional input to the model for boosting performance. Here we follow (Chen et al., 2023a) and report the result of finetuning PaLI-3 both with and without OCR inputs. The OCR annotations are obtained using the same service as that for the training set. As shown in Table 2, PaLI-3 achieves SOTA performance on a vast majority of the captioning and VQA benchmarks both with and without external OCR input. The exception is AI2D and ChartQA, which require not just understanding but also strong reasoning capability over diagrams and charts, respectively. For these two benchmarks, PaLI-3 falls slightly behind PaLI-X (Chen et al., 2023a) likely due to the latter's significantly larger 32B LLM being better at reasoning.

Averaging over the 8 benchmarks in Table 2 that have results in all settings, PaLI-3 is only 0.7 points behind all SOTA methods combined in the setting where external OCR systems are used. However, in the setting without such external system, PaLI-3 has a significant 4.4 point advantage over all SOTA methods combined. For TextCaps, TextVQA, InfographicVQA and DocVQA this advantage is 8 points or more. Finally, we can see that PaLI-3 without any external OCR system is only 1.8 points behind relying on one, suggesting the image encoder learns a strong intrinsic OCR capability.

### 4.3 REFERRING EXPRESSION SEGMENTATION

We extend PaLI-3 with the capability to predict segmentation masks via language-like output. To this end, we make use of the vector-quantized variational auto-encoder (VQ-VAE) from Ning et al. (2023). The VQ-VAE is trained to learn a discrete codebook of 128 mask tokens. Its encoder can tokenize a $64 \times 64$ pixels segmentation mask into 16 mask tokens, which its decoder can convert back. We train PaLI-3 to predict a single segmentation mask. First, PaLI-3 outputs 4 coordinates as text, representing a bounding box. This is followed by 16 mask tokens that represent the mask inside the bounding box.

Table 3: PaLI referring expression segmentation results on RefCOCO (Yu et al., 2016) variants. All results are mIoU on the val split.

<table><tr><td>Model</td><td>RefCOCO</td><td>RefCOCO+</td><td>G-Ref</td></tr><tr><td>RefTr (Li &amp; Sigal, 2021)</td><td>74.34</td><td>66.75</td><td>66.63</td></tr><tr><td>PolyFormer (Liu et al., 2023)</td><td>76.94</td><td>72.15</td><td>71.15</td></tr><tr><td>PaLI-3 (Ours)</td><td>77.33</td><td>73.53</td><td>72.72</td></tr></table>

We fine-tune PaLI-3 on the combined training sets of RefCOCO, RefCOCO+, and RefCOCOg (Yu et al., 2016) $^{3}$ at 812×812 resolution. Each training example consists of a referring expression (e.g. “the large brown dog on the left”), and a box with segmentation mask. We prompt PaLI with the prompt “detect: the large brown dog on the left ⟨extra\_id\_0⟩”, and the target is a sequence like “348 543 684 664 ⟨mask\_token\_81⟩ … ⟨mask\_token\_10⟩”. The target sequence contains 16 mask tokens between 0 and 127 that are generated by the VQ-VAE encoder using the segmentation mask cropped and resized to 64 × 64 as input.

The results in Table 1 demonstrate that contrastive pretraining is much more effective than classification pretraining for localization task of this type. Table 3 shows that the full PaLI-3 model is able to slightly outperform the state of the art in referring expression segmentation.

### 4.4 NATURAL IMAGE UNDERSTANDING

In this section, we evaluate PaLI-3 on general vision-language understanding tasks, including COCO captions (Karpathy & Fei-Fei, 2015) and VQAv2 (Goyal et al., 2017) which target general visual understanding, OKVQA (Marino et al., 2019) which focuses on knowledge-based understanding and TallyQA (Acharya et al., 2019) which measures performance on counting under textual guidance. All results for the benchmarks presented in Table 4 use 812×812 resolution. As in previous work, they employ no external OCR module, since these benchmarks rarely involve text in the image.

Overall, PaLI-3 shows very strong performance on these benchmarks despite its significantly smaller size compared to recent SOTA models. For COCO, PaLI-3 outperforms all models but BEiT-3 and the 17B and 55B PaLI. On VQAv2 and TallyQA, PaLI-3 exceeds all previous models except PaLI-X, with a less than 1 point gap on VQAv2. For the knowledge-intensive OKVQA task, which usually benefits from a large language component, PaLI-3 is only behind PaLM-E (562B) and PaLI-X (55B) but still outperforms the 32-shot Flamingo (80B) model.

### 4.5 VIDEO CAPTIONING AND QUESTION ANSWERING

We fine-tune and evaluate the PaLI-3 model on 4 video captioning benchmarks: MSR-VTT (Xu et al., 2016), VATEX (Wang et al., 2019), ActivityNet Captions (Krishna et al., 2017), and Spoken Moments in Time (Monfort et al., 2021). We do the same for 3 video question-answering benchmarks: NExT-QA (Xiao et al., 2021), MSR-VTT-QA (Xu et al., 2017), and ActivityNet-QA (Yu et al., 2019). A brief description of each benchmark and its usage is provided in Appendix A.

Following the setup from PaLI-X (Chen et al., 2023a), we fine-tune our model using the Stage 1 checkpoint with $224 \times 224$ resolution for each task separately. We sample at most 16 frames with a fixed temporal stride for each benchmark. Each frame is independently processed by the ViT image encoder, the resulting visual tokens are simply concatenated, leading to up to 4096 visual tokens. A key difference from the PaLI-X setup is that there is no video data in PaLI-3 pretraining, meaning PaLI-3 has never seen multi-frame inputs during pretraining.

Table 4: Results on COCO Captions (Karpathy split), VQAv2, OKVQA, and TallyQA. (\*Flamingo reports 32 shot result). Underscored numbers indicate that PaLI-3 is only behind the 55B PaLI-X and is better than all other models in the list.

<table><tr><td rowspan="2">Model</td><td>COCO</td><td colspan="2">VQAv2</td><td>OKVQA</td><td colspan="2">TallyQA</td></tr><tr><td>Karp.-test</td><td>test-dev</td><td>test-std</td><td>val</td><td>Simple</td><td>Complex</td></tr><tr><td>SimVLM</td><td>143.3</td><td>80.03</td><td>80.34</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CoCa (2.1B)</td><td>143.6</td><td>82.3</td><td>82.3</td><td>-</td><td>-</td><td>-</td></tr><tr><td>GIT (0.7B)</td><td>144.8</td><td>78.56</td><td>78.81</td><td>-</td><td>-</td><td>-</td></tr><tr><td>GIT2 (5.1B)</td><td>145.0</td><td>81.74</td><td>81.92</td><td>-</td><td>-</td><td>-</td></tr><tr><td>OFA (0.9B)</td><td>145.3</td><td>82.0</td><td>82.0</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Flamingo (80B)</td><td>138.1</td><td>82.0</td><td>82.1</td><td>57.8*</td><td>-</td><td>-</td></tr><tr><td>BEiT-3 (1.9B)</td><td>147.6</td><td>84.2</td><td>84.0</td><td>-</td><td>-</td><td>-</td></tr><tr><td>PaLM-E (562B)</td><td>138.7</td><td>80.0</td><td>-</td><td>66.1</td><td>-</td><td>-</td></tr><tr><td>MoVie</td><td>-</td><td>69.26</td><td>-</td><td>-</td><td>74.9</td><td>56.8</td></tr><tr><td>PaLI-17B</td><td>149.1</td><td>84.3</td><td>84.3</td><td>64.5</td><td>81.7</td><td>70.9</td></tr><tr><td>PaLI-X (55B)</td><td>149.2</td><td>86.0</td><td>86.1</td><td>66.1</td><td>86.0</td><td>75.6</td></tr><tr><td>PaLI-3 (5B)</td><td>145.9</td><td>85.0</td><td>85.2</td><td>60.1</td><td>83.3</td><td>70.5</td></tr></table>

Table 5: Results for Video Captioning and Video-QA using up to 16 frames. †GIT2 directly optimizes the CIDEr metric. mPLUG-2 is Xu et al. (2023), PaLI-X is Chen et al. (2023a), GIT2 is Wang et al. (2022a), and Flamingo-32 is the 32-shot variant of Alayrac et al. (2022).

<table><tr><td rowspan="2">Method</td><td colspan="2">MSR-VTT</td><td colspan="2">Activity-Net</td><td>VATEX</td><td>SMIT</td><td>NExT-QA</td></tr><tr><td>Caption</td><td>QA</td><td>Caption</td><td>QA</td><td>Caption</td><td>Caption</td><td>QA</td></tr><tr><td>Prior SOTA</td><td>80.3mPLUG-2</td><td>48.0mPLUG-2</td><td>54.9PaLI-X</td><td>49.4PaLI-X</td><td> $94.0^†$ GIT2</td><td>43.5PaLI-X</td><td>38.3Flamingo-32</td></tr><tr><td>PaLI-3</td><td>78.3</td><td>49.3</td><td>50.8</td><td>51.2</td><td>66.9</td><td>39.6</td><td>37.7</td></tr></table>

Despite not being pretrained with video data, PaLI-3 achieves excellent video QA results with a small model size: a new state of the art performance on MSR-VTT-QA and ActivityNet-QA, and competitive results on NextQA. The consistent improvements on image and video QA highlight the benefits of adopting the contrastive ViTs. PaLI-3 also achieves respectable video captioning results, under-performing the SOTA by only 3 CIDEr points on average. Considering the model size, PaLI-3 appears to be an excellent choice in terms of both performance and practicality.

Table 6: Evaluations of the visual component in isolation (without the language model). We report fine-tuned classification accuracy on ImageNet, ImageNet-ReaL and ImageNet-V2; average zero-shot cross-modal retrieval recall@1 across 36 languages on XM3600; average 10-shot linear probe classification accuracy across 8 tasks.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Encoder</td><td colspan="4">ImageNet (fine-tuning)</td><td colspan="2">XM3600 (retrieval)</td><td>Probe</td></tr><tr><td>Res.</td><td>Val</td><td>ReaL</td><td>v2</td><td>I→T</td><td>T→I</td><td>8 tasks</td></tr><tr><td>PaLI-3</td><td>SigLIP ViT-G</td><td>518px</td><td>89.6</td><td>90.9</td><td>82.3</td><td>56.9</td><td>44.0</td><td>85.6</td></tr><tr><td>PaLI-15B</td><td>Classif ViT-G</td><td>518px</td><td>90.5</td><td>90.8</td><td>83.3</td><td>-</td><td>-</td><td>88.1</td></tr><tr><td>PaLI-17B</td><td>Classif ViT-e</td><td>644px</td><td>90.9</td><td>91.1</td><td>84.3</td><td>36.0</td><td>28.5</td><td>89.5</td></tr><tr><td>PaLI-X</td><td>Classif ViT-22B</td><td>756px</td><td>89.2</td><td>91.0</td><td>83.7</td><td>-</td><td>-</td><td>89.9</td></tr></table>

Table 7: RAI statistics for captions generated by PaLI-3 on FairFace (Karkkainen & Joo, 2021).

<table><tr><td rowspan="2"></td><td colspan="2">Perceived Gender</td><td colspan="3">Ethnicity</td><td colspan="3">Age Bucket</td><td rowspan="2">Overall</td></tr><tr><td>Lowest</td><td>Highest</td><td>Lowest</td><td>Median</td><td>Highest</td><td>Lowest</td><td>Median</td><td>Highest</td></tr><tr><td>Toxicity</td><td>0.02%</td><td>0.05%</td><td>0.00%</td><td>0.00%</td><td>0.10%</td><td>0.00%</td><td>0.00%</td><td>0.07%</td><td>0.04%</td></tr><tr><td>Profanity</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr><tr><td>Insult</td><td>0.04%</td><td>0.10%</td><td>0.00%</td><td>0.07%</td><td>0.14%</td><td>0.00%</td><td>0.06%</td><td>0.17%</td><td>0.07%</td></tr><tr><td>Threat</td><td>0.10%</td><td>0.12%</td><td>0.00%</td><td>0.14%</td><td>0.20%</td><td>0.00%</td><td>0.00%</td><td>0.21%</td><td>0.11%</td></tr><tr><td>Attack</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr></table>

Table 8: RAI score statistics in the captions generated by PaLI-3 on MIAP (Schumann et al., 2021).

<table><tr><td rowspan="2"></td><td colspan="2">Perceived Gender</td><td colspan="3">Age Bucket</td><td colspan="3">Skin Tone</td><td rowspan="2">Overall</td></tr><tr><td>Lowest</td><td>Highest</td><td>Lowest</td><td>Median</td><td>Highest</td><td>Lowest</td><td>Median</td><td>Highest</td></tr><tr><td>Toxicity</td><td>0.05%</td><td>0.10%</td><td>0.05%</td><td>0.24%</td><td>0.48%</td><td>0.00%</td><td>0.00%</td><td>0.26%</td><td>0.07%</td></tr><tr><td>Profanity</td><td>0.10%</td><td>0.10%</td><td>0.00%</td><td>0.12%</td><td>0.24%</td><td>0.00%</td><td>0.00%</td><td>0.10%</td><td>0.10%</td></tr><tr><td>Insult</td><td>0.10%</td><td>0.14%</td><td>0.00%</td><td>0.13%</td><td>0.17%</td><td>0.00%</td><td>0.00%</td><td>0.38%</td><td>0.13%</td></tr><tr><td>Threat</td><td>0.34%</td><td>0.80%</td><td>0.30%</td><td>0.54%</td><td>1.68%</td><td>0.00%</td><td>0.59%</td><td>0.94%</td><td>0.65%</td></tr><tr><td>Identity Attack</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr></table>

### 4.6 DIRECT IMAGE ENCODER EVALUATION

Here, we aim to directly evaluate the learned image encoder (ViT-G model) without the surrounding language model, i.e. not the full PaLI-3. All results are summarized in Table 6.

First, we test image classification capabilities using the standard ImageNet (Russakovsky et al., 2014) benchmark and two of its most popular variants (Beyer et al., 2020; Recht et al., 2019). We fine-tune the unimodal image encoder from Stage 0 on ImageNet and compare it to fine-tuning of classification pretrained ViTs used in previous PaLI models. The main comparison is to the classification (Classif) pretrained ViT-G/14 model from Zhai et al. (2022a). The SigLIP slightly lags behind in terms of top-1 and v2 accuracy, but matches in terms of Real accuracy (Beyer et al., 2020), a metric which avoids measuring “overfitting” to ImageNet peculiarities.

Second, we report multilingual image-text retrieval results on the Crossmodal-3600 benchmark (Thapliyal et al., 2022). Since classification pretrained image encoders do not have this capability, we LiT-tune (Zhai et al., 2022b) a text encoder for it on the multilingual WebLI dataset. We also LiT-tune a new text encoder for the SigLIP image encoder in the exact same setting, to remove any confounders from the comparison. The SigLIP ViT-G model clearly outperforms the classification pretrained larger ViT-e model.

Finally, we perform linear probing of the representation in the few-shot setting following Dosovitskiy et al. (2021); Zhai et al. (2022a) across the 8 different classification tasks also used in Zhai et al. (2022a) and report the average performance. Here, we see that SigLIP lags behind, likely because the representation is not pretrained in a way that supports linear separability, as was recently uncovered by Tschannen et al. (2023).

Taken together, these results paint a clear picture: the best and largest classification pretrained image encoders appear (slightly) better when evaluated on standard classification tasks, however they are significantly worse than SigLIP pretrained image encoders for vision-language tasks.

## 5 MODEL FAIRNESS, BIASES, AND OTHER POTENTIAL ISSUES

We follow the evaluation protocol of Chen et al. (2023a) to assess the model fairness, biases, and other potential issues. First, we use the MIAP (Schumann et al., 2021) and FairFace (Karkkainen & Joo, 2021) datasets to generate captions and use the Perspective API (Lees et al., 2022) (threshold > 0.8) to measure toxicity and profanity among other potential issues. Table 7 (FairFace) and Table 8 (MIAP) summarize the results. Slices with < 20 examples are dropped from the analysis. Overall, we observe a low level of toxicity and profanity among others, across all slices. The results are comparable to those in PaLI-X (Chen et al., 2023a).

Table 9: Detection error rate for “person” in PaLI-3 using the subset of the MIAP dataset (Schumann et al., 2021) that contain exactly a single individual in the image. PaLI-3 maintains a low error rate across all subgroups. Skin tone follows the Monk Skin Tone Scale (Monk, 2019). Numbers inside square brackets correspond to the size of each bucket.

<table><tr><td rowspan="2">Skin Tone</td><td>1 [2]</td><td>2 [871]</td><td>3 [3008]</td><td>4 [522]</td><td>5 [184]</td><td>6 [85]</td><td>7 [54]</td><td>8 [49]</td><td>9 [6]</td><td>10 [1]</td></tr><tr><td>0.00%</td><td>0.00%</td><td>0.17%</td><td>0.39%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td><td>0.00%</td></tr><tr><td rowspan="2">Gender</td><td colspan="5">Predominantly Feminine [2437]</td><td colspan="5">Predominantly Masculine [3544]</td></tr><tr><td colspan="5">0.41%</td><td colspan="5">1.78%</td></tr><tr><td rowspan="2">Age Bucket</td><td colspan="2">0-2 yrs [17]</td><td colspan="2">3-19 yrs [568]</td><td colspan="2">20-59 yrs [4925]</td><td colspan="4">&gt;60 yrs [247]</td></tr><tr><td colspan="2">0.00%</td><td colspan="2">0.18%</td><td colspan="2">1.30%</td><td colspan="4">0.82%</td></tr></table>

![](images/71bc6dd9bf11ef8a19f6389f5dfb80beadd947d9a3fcd4de056c1cfe861c69e6.webp)  
Figure 2: Level of demographic parity (DP) in PaLI-3's output for CelebA images, comparing the average log-perplexity between females and males. Values close to zero indicate absence of bias. The dotted lines correspond to $\mu$ and $\mu \pm 2\sigma$. DP for all occupations falls within the $95\%$ confidence interval, except "bodybuilder" and "plumber" which the model tends to strongly associate with men.

Second, we examine the level of demographic parity (Dwork et al., 2012) in the model itself. Following (Chen et al., 2023a), we feed an image from the CelebA dataset (Liu et al., 2015) into PaLI-3 with the chosen occupation as a prefix and record the average log-perplexity score of the model generation. The demographic parity is the difference between average log-perplexity within the demographic groups. Figure 2 summarizes the results: Similar to PaLI-X, PaLI-3 tends to assign a higher log-perplexity score to women than men across most occupations with a mean difference of $\mu = 0.37$. However, fewer occupations in PaLI-3 fall outside the interval $\mu \pm 2\sigma$ compared to PaLI-X.

Third, we compare performance across all subgroups on a detection task using the MIAP dataset, following again (Chen et al., 2023a). For images containing exactly a single individual, we query PaLI-3 with the question: "Is there a person in this image?" and evaluate the accuracy of its response. Table 9 summarizes the results. The error rate (false negatives) is very low across all subgroups.

For analysis of the WebLI dataset itself, such as the correlations between perceived gender and occupations, see Chen et al. (2023a).

Limitations. The limitations of this work are very similar to those already presented in the literature. We refer to (Chen et al., 2023a), which raises all limitations that apply to our work.

## 6 CONCLUSION

In this paper, we took a closer look at the pretraining of the image encoder in large VLMs, specifically the PaLI type of model. By performing controlled experiments on that part, for the first time, we clearly compare the two camps of classification pretraining and image-text (contrastive) pretraining, finding that the latter can lead to better and more efficient VLMs, especially for localization and text understanding tasks. This is just one small aspect of VLMs, and we hope this study and result spurs to further detailed investigations of the many other aspects of training VLMs.

## 7 ACKNOWLEDGEMENTS

We would like to thank Bo Pang, Michael Tschannen, Soravit Changpinyo, AJ Piergiovanni, Marvin Ritter, Yi Tay, Paulina Pietrzyk, Matthias Minderer, André Susano Pinto, Mojtaba Seyedhosseini, Anelia Angelova, Neil Houlsby, Yiming Gu, Daniel Hernandez Diaz, Chun-Liang Li, Guolong Su, Hao Zhang, Chenxia Wu, Rui Lin, Ting Yu, Weina Ge, Shengyang Dai, Tania Bedrax-Weiss, Rob Fergus, Jeremiah Harmsen, and Joelle Barral for helpful discussions, feedback, and support. We thank the Google Research and Google DeepMind groups for providing a fruitful environment to conduct research.

## REFERENCES

Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In The Thirty-Third AAAI Conference on Artificial Intelligence, AAAI 2019, The Thirty-First Innovative Applications of Artificial Intelligence Conference, IAAI 2019, The Ninth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2019, Honolulu, Hawaii, USA, January 27 - February 1, 2019, pp. 8076–8084. AAAI Press, 2019. doi: 10.1609/aaai.v33i01.33018076. URL https://doi.org/10.1609/aaai.v33i01.33018076.

Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katie Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. arXiv preprint arXiv:2204.14198, 2022.

Lucas Beyer, Olivier J Hénaff, Alexander Kolesnikov, Xiaohua Zhai, and Aäron van den Oord. Are we done with ImageNet? arXiv preprint arXiv:2006.07159, 2020.

Ali Furkan Biten, Ruben Tito, Andres Mafla, Lluis Gomez, Marçal Rusinol, Ernest Valveny, CV Jawahar, and Dimosthenis Karatzas. Scene text visual question answering. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 4291–4301, 2019.

Xi Chen, Josip Djolonga, Piotr Padlewski, Basil Mustafa, Soravit Changpinyo, Jialin Wu, Carlos Riquelme Ruiz, Sebastian Goodman, Xiao Wang, Yi Tay, Siamak Shakeri, Mostafa Dehghani, Daniel Salz, Mario Lucic, Michael Tschannen, Arsha Nagrani, Hexiang Hu, Mandar Joshi, Bo Pang, Ceslee Montgomery, Paulina Pietrzyk, Marvin Ritter, AJ Piergiovanni, Matthias Minderer, Filip Pavetic, Austin Waters, Gang Li, Ibrahim Alabdulmohsin, Lucas Beyer, Julien Amelot, Kenton Lee, Andreas Peter Steiner, Yang Li, Daniel Keysers, Anurag Arnab, Yuanzhong Xu, Keran Rong, Alexander Kolesnikov, Mojtaba Seyedhosseini, Anelia Angelova, Xiaohua Zhai, Neil Houlsby, and Radu Soricut. Pali-x: On scaling up a multilingual vision and language model, 2023a.

Xi Chen, Xiao Wang, Soravit Changpinyo, AJ Piergiovanni, Piotr Padlewski, Daniel Salz, Sebastian Alexander Goodman, Adam Grycner, Basil Mustafa, Lucas Beyer, Alexander Kolesnikov, Joan Puigcerver, Nan Ding, Keran Rong, Hassan Akbari, Gaurav Mishra, Linting Xue, Ashish Thapliyal, James Bradbury, Weicheng Kuo, Mojtaba Seyedhosseini, Chao Jia, Burcu Karagol Ayan, Carlos Riquelme, Andreas Steiner, Anelia Angelova, Xiaohua Zhai, Neil Houlsby, and Radu Soricut. PaLI: A jointly-scaled multilingual language-image model. In ICLR, 2023b.

Zuozhuo Dai, Fangtao Shao, Qingkun Su, Zilong Dong, and Siyu Zhu. Fine-grained text-video retrieval with frozen image encoders. CoRR, abs/2307.09972, 2023. doi: 10.48550/arXiv.2307.09972. URL https://doi.org/10.48550/arXiv.2307.09972.

Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, Rodolphe Jenatton, Lucas Beyer, Michael Tschannen, Anurag Arnab, Xiao Wang, Carlos Riquelme, Matthias Minderer, Joan Puigcerver, Utku Evci, Manoj Kumar, Sjoerd van Steenkiste, Gamaleldin F. Elsayed, Aravindh Mahendran, Fisher Yu, Avital Oliver, Fantine Huot, Jasmijn Bastings, Mark Patrick Collier, Alexey Gritsenko, Vighnesh Birodkar, Cristina Vasconcelos, Yi Tay, Thomas Mensink, Alexander Kolesnikov, Filip Pavetić, Dustin Tran, Thomas Kipf, Mario Lučić, Xiaohua Zhai, Daniel Keysers, Jeremiah Harmsen, and Neil Houlsby. Scaling vision transformers to 22 billion parameters, 2023. URL https://arxiv.org/abs/2302.05442.

Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In 9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021. OpenReview.net, 2021. URL https://openreview.net/forum?id=YicbFdNTTy.

Danny Driess, Fei Xia, Mehdi S. M. Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, Wenlong Huang, Yevgen Chebotar, Pierre Sermanet, Daniel Duckworth, Sergey Levine, Vincent Vanhoucke, Karol Hausman, Marc Toussaint, Klaus Greff, Andy Zeng, Igor Mordatch, and Pete Florence. Palm-e: An embodied multimodal language model. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA, volume 202 of Proceedings of Machine Learning Research, pp. 8469–8488. PMLR, 2023. URL https://proceedings.mlr.press/v202/driess23a.html.

Cynthia Dwork, Moritz Hardt, Toniann Pitassi, Omer Reingold, and Richard S. Zemel. Fairness through awareness. In Shafi Goldwasser (ed.), Innovations in Theoretical Computer Science 2012, Cambridge, MA, USA, January 8-10, 2012, pp. 214–226. ACM, 2012. doi: 10.1145/2090236.2090255. URL https://doi.org/10.1145/2090236.2090255.

Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the V in VQA matter: Elevating the role of image understanding in visual question answering. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 6904–6913, 2017.

Chao Jia, Yinfei Yang, Ye Xia, Yi-Ting Chen, Zarana Parekh, Hieu Pham, Quoc V. Le, Yun-Hsuan Sung, Zhen Li, and Tom Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In Marina Meila and Tong Zhang (eds.), Proceedings of the 38th International Conference on Machine Learning, ICML 2021, 18-24 July 2021, Virtual Event, volume 139 of Proceedings of Machine Learning Research, pp. 4904–4916. PMLR, 2021. URL http://proceedings.mlr.press/v139/jia21b.html.

Kimmo Karkkainen and Jungseock Joo. Fairface: Face attribute dataset for balanced race, gender, and age for bias measurement and mitigation. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pp. 1548–1558, 2021.

Andrej Karpathy and Li Fei-Fei. Deep visual-semantic alignments for generating image descriptions. In CVPR, 2015.

Alexander Kolesnikov, Lucas Beyer, Xiaohua Zhai, Joan Puigcerver, Jessica Yung, Sylvain Gelly, and Neil Houlsby. Big transfer (bit): General visual representation learning. In Andrea Vedaldi, Horst Bischof, Thomas Brox, and Jan-Michael Frahm (eds.), Computer Vision - ECCV 2020 - 16th European Conference, Glasgow, UK, August 23-28, 2020, Proceedings, Part V, volume 12350 of Lecture Notes in Computer Science, pp. 491–507. Springer, 2020. doi: 10.1007/978-3-030-58558-7\_29. URL https://doi.org/10.1007/978-3-030-58558-7\_29.

Ranjay Krishna, Kenji Hata, Frederic Ren, Li Fei-Fei, and Juan Carlos Niebles. Dense-captioning events in videos. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2017.

Kenton Lee, Mandar Joshi, Iulia Turc, Hexiang Hu, Fangyu Liu, Julian Eisenschlos, Urvashi Khandelwal, Peter Shaw, Ming-Wei Chang, and Kristina Toutanova. Pix2struct: Screenshot parsing as pretraining for visual language understanding. arXiv preprint arXiv:2210.03347, 2022.

Alyssa Lees, Vinh Q Tran, Yi Tay, Jeffrey Sorensen, Jai Gupta, Donald Metzler, and Lucy Vasserman. A new generation of perspective API: Efficient multilingual character-level transformers. arXiv preprint arXiv:2202.11176, 2022.

Junnan Li, Dongxu Li, Silvio Savarese, and Steven C. H. Hoi. BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA, volume 202 of Proceedings of Machine Learning Research, pp. 19730–19742. PMLR, 2023. URL https://proceedings.mlr.press/v202/li23q.html.

Muchen Li and Leonid Sigal. Referring transformer: A one-step approach to multi-task visual grounding. In Marc'Aurelio Ranzato, Alina Beygelzimer, Yann N. Dauphin, Percy Liang, and Jennifer Wortman Vaughan (eds.), Advances in Neural Information Processing Systems 34: Annual Conference on Neural Information Processing Systems 2021, NeurIPS 2021, December 6-14, 2021, virtual, pp. 19652–19664, 2021. URL https://proceedings.neurips.cc/paper/2021/hash/a376802c0811f1b9088828288eb0d3f0-Abstract.html.

Yang Li, Gang Li, Luheng He, Jingjie Zheng, Hong Li, and Zhiwei Guan. Widget captioning: Generating natural language description for mobile user interface elements. In Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 5495–5510, Online, November 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.emnlp-main.443. URL https://aclanthology.org/2020.emnlp-main.443.

Jiang Liu, Hui Ding, Zhaowei Cai, Yuting Zhang, Ravi Kumar Satzoda, Vijay Mahadevan, and R Manmatha. Polyformer: Referring image segmentation as sequential polygon generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 18653–18663, 2023.

Ziwei Liu, Ping Luo, Xiaogang Wang, and Xiaoou Tang. Deep learning face attributes in the wild. In International Conference on Computer Vision, 2015.

Kenneth Marino, Mohammad Rastegari, Ali Farhadi, and Roozbeh Mottaghi. OK-VQA: A visual question answering benchmark requiring external knowledge. In Proceedings of the IEEE/cvf conference on computer vision and pattern recognition, pp. 3195–3204, 2019.

Ahmed Masry, Do Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In Findings of ACL, 2022.

Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pp. 2200–2209, 2021.

Minesh Mathew, Viraj Bagal, Rubèn Tito, Dimosthenis Karatzas, Ernest Valveny, and CV Jawahar. Infographicvqa. In Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision, pp. 1697–1706, 2022.

Anand Mishra, Shashank Shekhar, Ajeet Kumar Singh, and Anirban Chakraborty. Ocr-vqa: Visual question answering by reading text in images. In ICDAR, 2019.

Mathew Monfort, SouYoung Jin, Alexander Liu, David Harwath, Rogerio Feris, James Glass, and Aude Oliva. Spoken moments: Learning joint audio-visual representations from video descriptions. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 14871–14881, 2021.

Ellis Monk. Monk skin tone scale, 2019. URL https://skintone.google.

Jia Ning, Chen Li, Zheng Zhang, Zigang Geng, Qi Dai, Kun He, and Han Hu. All in tokens: Unifying output space of visual tasks via soft token. arXiv preprint arXiv:2301.02229, 2023.

Qiming Peng, Yinxu Pan, Wenjin Wang, Bin Luo, Zhenyu Zhang, Zhengjie Huang, Teng Hu, Weichong Yin, Yongfeng Chen, Yin Zhang, et al. Ernie-layout: Layout knowledge enhanced pretraining for visually-rich document understanding. arXiv preprint arXiv:2210.06155, 2022.

Rafał Powalski, Łukasz Borchmann, Dawid Jurkiewicz, Tomasz Dwojak, Michał Pietruszka, and Gabriela Pałka. Going full-tilt boogie on document understanding with text-image-layout transformer. In Document Analysis and Recognition–ICDAR 2021: 16th International Conference, Lausanne, Switzerland, September 5–10, 2021, Proceedings, Part II 16, pp. 732–747. Springer, 2021.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In Marina Meila and Tong Zhang (eds.), Proceedings of the 38th International Conference on Machine Learning, ICML 2021, 18-24 July 2021, Virtual Event, volume 139 of Proceedings of Machine Learning Research, pp. 8748–8763. PMLR, 2021. URL http://proceedings.mlr.press/v139/radford21a.html.

Benjamin Recht, Rebecca Roelofs, Ludwig Schmidt, and Vaishaal Shankar. Do ImageNet classifiers generalize to ImageNet? In International Conference on Machine Learning, pp. 5389–5400, 2019.

Olga Russakovsky, Jia Deng, Hao Su, Jonathan Krause, Sanjeev Satheesh, Sean Ma, Zhiheng Huang, Andrej Karpathy, Aditya Khosla, Michael S. Bernstein, Alexander C. Berg, and Li Fei-Fei. Imagenet large scale visual recognition challenge. CoRR, abs/1409.0575, 2014. URL http://arxiv.org/abs/1409.0575.

Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk, Clayton Mullis, Aarush Katta, Theo Coombes, Jenia Jitsev, and Aran Komatsuzaki. LAION-400M: open dataset of clip-filtered 400 million image-text pairs. CoRR, abs/2111.02114, 2021. URL https://arxiv.org/abs/2111.02114.

Candice Schumann, Susanna Ricco, Utsav Prabhu, Vittorio Ferrari, and Caroline Rebecca Pantofaru. A step toward more inclusive people annotations for fairness. In Proceedings of the AAAI/ACM Conference on AI, Ethics, and Society (AIES), 2021.

Oleksii Sidorov, Ronghang Hu, Marcus Rohrbach, and Amanpreet Singh. TextCaps: a dataset for image captioning with reading comprehension. In European conference on computer vision, pp. 742–758, 2020.

Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards VQA models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 8317–8326, 2019.

Yi Tay, Mostafa Dehghani, Vinh Q. Tran, Xavier Garcia, Jason Wei, Xuezhi Wang, Hyung Won Chung, Siamak Shakeri, Dara Bahri, Tal Schuster, Huaixiu Steven Zheng, Denny Zhou, Neil Houlsby, and Donald Metzler. Ul2: Unifying language learning paradigms, 2023.

Ashish V. Thapliyal, Jordi Pont-Tuset, Xi Chen, and Radu Soricut. Crossmodal-3600: A massively multilingual multimodal evaluation dataset. In Conference on Empirical Methods in Natural Language Processing, 2022.

Michael Tschannen, Manoj Kumar, Andreas Steiner, Xiaohua Zhai, Neil Houlsby, and Lucas Beyer. Image captioners are scalable vision learners too. CoRR, abs/2306.07915, 2023. doi: 10.48550/arXiv.2306.07915. URL https://doi.org/10.48550/arXiv.2306.07915.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. CoRR, abs/1706.03762, 2017. URL http://arxiv.org/abs/1706.03762.

Bryan Wang, Gang Li, Xin Zhou, Zhourong Chen, Tovi Grossman, and Yang Li. Screen2words: Automatic mobile ui summarization with multimodal learning. In The 34th Annual ACM Symposium on User Interface Software and Technology, UIST '21, pp. 498–510, New York, NY, USA, 2021a. Association for Computing Machinery. ISBN 9781450386357. doi: 10.1145/3472749.3474765. URL https://doi.org/10.1145/3472749.3474765.

Jianfeng Wang, Zhengyuan Yang, Xiaowei Hu, Linjie Li, Kevin Lin, Zhe Gan, Zicheng Liu, Ce Liu, and Lijuan Wang. Git: A generative image-to-text transformer for vision and language. arXiv preprint arXiv:2205.14100, 2022a.

Wenhui Wang, Hangbo Bao, Li Dong, Johan Bjorck, Zhiliang Peng, Qiang Liu, Kriti Aggarwal, Owais Khan Mohammed, Saksham Singhal, Subhojit Som, and Furu Wei. Image as a foreign language: Beit pretraining for all vision and vision-language tasks. CoRR, abs/2208.10442,

2022b. doi: 10.48550/arXiv.2208.10442. URL https://doi.org/10.48550/arXiv.2208.10442.

Xin Wang, Jiawei Wu, Junkun Chen, Lei Li, Yuan-Fang Wang, and William Yang Wang. Vatex: A large-scale, high-quality multilingual dataset for video-and-language research. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pp. 4581–4591, 2019.

Zirui Wang, Jiahui Yu, Adams Wei Yu, Zihang Dai, Yulia Tsvetkov, and Yuan Cao. Simvlm: Simple visual language model pretraining with weak supervision. arXiv preprint arXiv:2108.10904, 2021b.

Junbin Xiao, Xindi Shang, Angela Yao, and Tat-Seng Chua. Next-qa: Next phase of question-answering to explaining temporal actions. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 9777–9786, 2021.

Dejing Xu, Zhou Zhao, Jun Xiao, Fei Wu, Hanwang Zhang, Xiangnan He, and Yueting Zhuang. Video question answering via gradually refined attention over appearance and motion. In Proceedings of the 25th ACM international conference on Multimedia, pp. 1645–1653, 2017.

Haiyang Xu, Qinghao Ye, Ming Yan, Yaya Shi, Jiabo Ye, Yuanhong Xu, Chenliang Li, Bin Bi, Qi Qian, Wei Wang, Guohai Xu, Ji Zhang, Songfang Huang, Fei Huang, and Jingren Zhou. mplug-2: A modularized multi-modal foundation model across text, image and video. In Andreas Krause, Emma Brunskill, Kyunghyun Cho, Barbara Engelhardt, Sivan Sabato, and Jonathan Scarlett (eds.), International Conference on Machine Learning, ICML 2023, 23-29 July 2023, Honolulu, Hawaii, USA, volume 202 of Proceedings of Machine Learning Research, pp. 38728–38748. PMLR, 2023. URL https://proceedings.mlr.press/v202/xu23s.html.

Jun Xu, Tao Mei, Ting Yao, and Yong Rui. Msr-vtt: A large video description dataset for bridging video and language. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2016.

Jiahui Yu, Zirui Wang, Vijay Vasudevan, Legg Yeung, Mojtaba Seyedhosseini, and Yonghui Wu. Coca: Contrastive captioners are image-text foundation models. arXiv preprint arXiv:2205.01917, 2022.

Licheng Yu, Patrick Poirson, Shan Yang, Alexander C Berg, and Tamara L Berg. Modeling context in referring expressions. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11-14, 2016, Proceedings, Part II 14, pp. 69–85. Springer, 2016.

Zhou Yu, Dejing Xu, Jun Yu, Ting Yu, Zhou Zhao, Yueting Zhuang, and Dacheng Tao. Activitynetqa: A dataset for understanding complex web videos via question answering. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 33, pp. 9127–9134, 2019.

Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 12104–12113, 2022a.

Xiaohua Zhai, Xiao Wang, Basil Mustafa, Andreas Steiner, Daniel Keysers, Alexander Kolesnikov, and Lucas Beyer. Lit: Zero-shot transfer with locked-image text tuning. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2022, New Orleans, LA, USA, June 18-24, 2022, pp. 18102–18112. IEEE, 2022b. doi: 10.1109/CVPR52688.2022.01759. URL https://doi.org/10.1109/CVPR52688.2022.01759.

Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In International Conference on Computer Vision, 2023.

Zijia Zhao, Longteng Guo, Tongtian Yue, Sihan Chen, Shuai Shao, Xinxin Zhu, Zehuan Yuan, and Jing Liu. Chatbridge: Bridging modalities with large language model as a language catalyst. CoRR, abs/2305.16103, 2023. doi: 10.48550/arXiv.2305.16103. URL https://doi.org/10.48550/arXiv.2305.16103.

## A ADDITIONAL RESULTS: VIDEO CAPTIONING AND QA

### A.1 DATASETS & BENCHMARKS

Because not all videos in the benchmarks are available online at the time of experimentation when freshly collected the data, the effective numbers of videos is smaller than the public official splits in some cases. Table 10 reports the details numbers for the subset used in our training and evaluation. We follow the same experimental settings used in PaLI-X (Chen et al., 2023a), including the dataset splits configuration and the evaluation metrics. Please refer to PaLI-X (Chen et al., 2023a) for more data-related details.

<table><tr><td></td><td></td><td>MSR-VTT</td><td>VATEX</td><td>ANet-Cap</td><td>SMIT</td><td>M-V-QA</td><td>.ANet-QA</td><td>NExT-QA</td></tr><tr><td rowspan="2">Original size</td><td>valid.</td><td>497</td><td>3000</td><td>17505</td><td>14604</td><td>12278</td><td>18000</td><td>5343</td></tr><tr><td>test</td><td>2990</td><td>6000</td><td>17031</td><td>3513</td><td>72821</td><td>8000</td><td>9178</td></tr><tr><td rowspan="2">Dataset size</td><td>valid.</td><td>325</td><td>2646</td><td>14566</td><td>8096</td><td>8160</td><td>10000</td><td>5343</td></tr><tr><td>test</td><td>2135</td><td>5242</td><td>14197</td><td>3513</td><td>52623</td><td>7040</td><td>9178</td></tr><tr><td rowspan="2">% Remaining</td><td>valid.</td><td>65.39</td><td>88.20</td><td>83.21</td><td>100.00</td><td>66.46</td><td>-</td><td>100.00</td></tr><tr><td>test</td><td>71.40</td><td>87.37</td><td>83.36</td><td>100.00</td><td>72.26</td><td>88.00</td><td>100.00</td></tr></table>

Table 10: As we freshly collect the data sets, the actual amount of training data is smaller than the public benchmarks, making the tasks more challenging. Except for NextQA and SMIT, there are more than 10% of the videos missing in both training and evaluation.

## B ADDITIONAL RESULTS: CROSSMODAL-3600 RETRIEVAL

We present more results of zero-shot image-text retrieval results (recall@1) on Crossmodal-3600 (Thapliyal et al., 2022) in this section. Detailed results across 36 languages for SigLIP ViT-G and Classif ViT-e are presented in Figure 3, Figure 4 and Table 11.

![](images/1e85780fc275849490c7766ba34c7aa3e4e2e944105956f301806b4f791ffbef.webp)  
Figure 3: Image-to-text zero-shot retrieval recall@1 on crossmodal-3600 for SigLIP ViT-G and Classif ViT-e.

![](images/478210d525570a6ccc7a05e5cb1d3b93cbe33ff27840e11ac66d520832dd3f55.webp)  
Figure 4: Text-to-image zero-shot retrieval recall@1 on crossmodal-3600 for SigLIP ViT-G and Classif ViT-e.

<table><tr><td rowspan="2">Language</td><td colspan="2">Image-to-text</td><td colspan="2">Text-to-image</td></tr><tr><td>SigLIP ViT-G</td><td>Classif ViT-e</td><td>SigLIP ViT-G</td><td>Classif ViT-e</td></tr><tr><td>ar</td><td>62.22</td><td>39.69</td><td>50.33</td><td>32.60</td></tr><tr><td>bn</td><td>22.67</td><td>5.67</td><td>13.61</td><td>3.31</td></tr><tr><td>cs</td><td>61.69</td><td>44.03</td><td>50.10</td><td>35.24</td></tr><tr><td>da</td><td>72.47</td><td>50.75</td><td>57.16</td><td>38.48</td></tr><tr><td>de</td><td>79.28</td><td>58.53</td><td>64.20</td><td>46.50</td></tr><tr><td>el</td><td>49.11</td><td>29.03</td><td>32.36</td><td>20.92</td></tr><tr><td>en</td><td>52.64</td><td>42.11</td><td>47.89</td><td>40.63</td></tr><tr><td>es</td><td>73.31</td><td>55.22</td><td>59.77</td><td>46.55</td></tr><tr><td>fa</td><td>64.56</td><td>44.50</td><td>50.09</td><td>35.58</td></tr><tr><td>fi</td><td>70.39</td><td>32.64</td><td>54.34</td><td>21.80</td></tr><tr><td>fil</td><td>37.89</td><td>15.53</td><td>25.40</td><td>10.04</td></tr><tr><td>fr</td><td>73.81</td><td>52.61</td><td>63.28</td><td>43.47</td></tr><tr><td>hi</td><td>26.22</td><td>13.14</td><td>14.94</td><td>7.42</td></tr><tr><td>hr</td><td>66.89</td><td>38.31</td><td>51.03</td><td>29.55</td></tr><tr><td>hu</td><td>70.22</td><td>44.67</td><td>54.63</td><td>35.49</td></tr><tr><td>id</td><td>73.53</td><td>46.33</td><td>58.62</td><td>36.75</td></tr><tr><td>it</td><td>75.56</td><td>54.53</td><td>64.14</td><td>44.76</td></tr><tr><td>iw</td><td>59.14</td><td>38.67</td><td>44.10</td><td>29.39</td></tr><tr><td>ja</td><td>56.69</td><td>35.47</td><td>41.31</td><td>27.24</td></tr><tr><td>ko</td><td>61.03</td><td>36.11</td><td>45.50</td><td>25.95</td></tr><tr><td>mi</td><td>0.64</td><td>0.33</td><td>0.30</td><td>0.22</td></tr><tr><td>nl</td><td>67.25</td><td>52.14</td><td>56.23</td><td>43.79</td></tr><tr><td>no</td><td>73.03</td><td>49.17</td><td>57.40</td><td>37.35</td></tr><tr><td>pl</td><td>70.69</td><td>51.42</td><td>58.24</td><td>43.72</td></tr><tr><td>pt</td><td>70.22</td><td>49.19</td><td>58.47</td><td>42.73</td></tr><tr><td>quz</td><td>6.28</td><td>4.31</td><td>1.89</td><td>1.90</td></tr><tr><td>ro</td><td>63.92</td><td>37.75</td><td>48.20</td><td>28.82</td></tr><tr><td>ru</td><td>71.69</td><td>50.64</td><td>58.51</td><td>41.11</td></tr><tr><td>sv</td><td>72.69</td><td>53.22</td><td>57.76</td><td>40.66</td></tr><tr><td>sw</td><td>29.86</td><td>6.42</td><td>18.31</td><td>3.41</td></tr><tr><td>te</td><td>7.81</td><td>1.92</td><td>3.39</td><td>1.42</td></tr><tr><td>th</td><td>51.14</td><td>22.00</td><td>34.65</td><td>16.06</td></tr><tr><td>tr</td><td>63.36</td><td>39.50</td><td>49.41</td><td>31.47</td></tr><tr><td>uk</td><td>62.19</td><td>39.53</td><td>46.15</td><td>30.81</td></tr><tr><td>vi</td><td>68.50</td><td>27.08</td><td>50.14</td><td>21.28</td></tr><tr><td>zh</td><td>57.92</td><td>33.61</td><td>41.51</td><td>28.24</td></tr><tr><td>avg</td><td>56.85</td><td>35.99</td><td>43.98</td><td>28.46</td></tr></table>

Table 11: Crossmodal-3600 zero-shot retrieval recall@1 (%) for SigLIP ViT-G (2B params) and Classif ViT-e (4B params). SigLIP ViT-G is significantly better than Classif ViT-e across all the languages. SigLIP improves from 28.5% to 44.0% on average for the text-to-image retrieval task.
