---
id: stepfun:nextstep-1
title: NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale
source_url: https://arxiv.org/abs/2508.10711v2
source_sha256: e0d69908d368a15322b9a062b735fa93183396466c3bb0d9c6347a41fd5869ab
arxiv_id: 2508.10711
arxiv_version: v2
arxiv_eprint_sha256: 2f5d3ce28a95849e3c75713a88b6c3f8404a58d80096f5195dbcd2c1e6893d2d
arxiv_main_tex: main.tex
---
# NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale

**NextStep-Team, StepFun**\
 **Homepage**: <https://stepfun.ai/research/en/nextstep1>\
 **Github**: <https://github.com/stepfun-ai/NextStep-1>\
 **Huggingface**: [NextStep-1 Collections](https://huggingface.co/collections/stepfun-ai/nextstep-1-689d80238a01322b93b8a3dc)

# 1 Introduction

![](images/0932e901baf87adb59f776b018ad6f326e8c87f66b89913a69ee968be45b09ed.webp)

Figure 1: Overview of in high-fidelity image generation, diverse image editing, and complex free-form manipulation.

The remarkable success of autoregressive models in large language models \[58, 59, 5, 52\] has motivated their extension to text-to-image generation. By unifying multimodal inputs into a single sequence, autoregressive image generation models \[96, 67, 68, 81, 20, 69, 11\] offer a scalable and flexible approach to text-to-image generation that naturally accommodates diverse conditioning signals.

However, most existing autoregressive approaches for text-to-image generation \[68, 81, 66, 11, 73, 17\] either rely on heavy diffusion models or adopt vector quantization (VQ) \[104, 18, 97\] to tokenize images into discrete visual tokens, which encounter limitations including exposure bias \[27\] and suboptimal image tokenization \[38\]. While recent efforts with continuous latent representations \[38, 20, 69, 75, 74\] have shown promise, a significant performance gap persists between autoregressive models and state-of-the-art diffusion methods \[56, 19, 32\], particularly in image quality and consistency.

In this paper, we introduce , a simple yet effective autoregressive model built on the next-token prediction paradigm that achieves state-of-the-art performance in text-to-image generation tasks. Comprehensive evaluations confirm its competitive performance across a suite of challenging benchmarks. Specifically, demonstrates exceptional compositional and linguistic understanding, achieving **0.54** on WISE \[50\], **0.67** on the advanced prompts of GenAI-Bench \[40\], **85.28** on DPG-Bench \[29\], and **0.417** on the English prompts of OneIG-Bench \[7\]. These results demonstrate its capabilities across diverse scenarios, from short and long prompts to tasks requiring world knowledge. Beyond generation, the versatility of is validated by its strong performance on instruction-based image editing, , achieving competitive scores of **6.58** for English prompts on GEdit-Bench \[43\] and **3.71** on ImgEdit-Bench \[95\]. We showcase the qualitatve performance in Figure 1.

is a 14-billion-parameter autoregressive model composed of a Transformer backbone, a standard language modeling head for discrete text tokens, a lightweight flow matching head for continuous image tokens, and an image tokenizer. The flow matching head is a 157-million-parameter, MLP-based model trained with a flow matching objective, following the approach of \[38\]. In autoregressive modeling, high-dimensional latent spaces are critical for achieving high image quality but often induce training instability and divergence. Our image tokenizer addresses this trade-off by enhancing the robustness of continuous image tokens and promoting a well-dispersed, normalized latent space, thereby ensuring stable convergence even at higher dimensionalities (e.g., 16 channels). Empirical results confirm that this design is essential for stable and effective training with 16-channel latents.

# 2 Framework

![](images/0f19bce89bae66a161c9de0416321e3cd5b0baba560a6092388914b2937cd9e5.webp)

Figure 2: Overview of  Framework.  employs a causal transformer to process tokenized text and image tokens. During training, Flow Matching Head predicts the continuous flow from a noise sample to the next target image patch, conditioned on the output hidden state. At inference, this allows for generating images by iteratively guiding noise to create the next patch.

## 2.1 Unified Multi-model Generation with Continuous Visual Tokens

extends the well-established autoregressive language modeling paradigm to image generation through a simple and intuitive architecture, as illustrated in Figure 2. To unify multimodal inputs into a single sequence, the images will be tokenized to **continuous image tokens** by the image tokenizer and combined with discrete text tokens. Supposing $x = \{x_{0}, x_{1}, ..., x_{n}\}$ is the multimodel token sequence, where $x_i$ is either a discrete text token or a continuous visual token, the autoregressive objective under the unified sequence is formalized as: $$\begin{equation}
p(x) = \prod_{i=1}^{n} p(x_i \mid x_{<i}).
\end{equation}$$ The unified multi-modal generation task proceeds by sampling the next token $x_{i}$ from the conditional distribution $p(x_i \mid x_{<i})$ modeled by a network. Discrete text tokens are sampled via a language modeling head, while continuous image tokens are sampled by a flow-matching head.

Our training objective consists of two distinct losses: a standard cross-entropy loss for discrete text tokens, and a flow matching loss \[42\] for continuous image tokens. Specifically, the flow matching loss is the mean squared error between the predicted and target velocity vectors that map a noised patch to its corresponding clean patch. The model is trained end-to-end by optimizing a weighted sum of these two losses: $$\begin{equation}
\mathcal{L}_{\text{total}} = \lambda_\text{text}\mathcal{L}_{\text{text}} + \lambda_\text{visual} \mathcal{L}_{\text{visual}}
\end{equation}$$ where $\mathcal{L}_{\text{text}}$ and $\mathcal{L}_{\text{visual}}$ denote the loss for text and image tokens respectively, which are balanced by the hyperparameters $\lambda_\text{text}$ and $\lambda_\text{visual}$.

## 2.2 Model Architecture

#### Image Tokenizer.

Our image tokenizer is fine-tuned from flux VAE \[32\] with only reconstruction and perceptual losses. The tokenizer first encodes an image into 16-channel latents $z$, applying an 8$\times$ spatial downsampling factor. To stabilize and normalize the latent space, we apply channel-wise normalization, standardizing each channel to zero mean and unit variance. Furthermore, to enhance the robustness of the image tokenizer and encourage a more uniform latent distribution, we introduce a stochastic perturbation to the normalized latents. This technique is adapted from $\sigma$-VAE \[69\], where it was employed to prevent variance collapse. $$\begin{equation}
\tilde{z}=\text{Normlization}(z)+\alpha \cdot \varepsilon, \quad \text{where}~ \alpha \sim \mathcal{U}[0,~\gamma] ~\text{and}~ \varepsilon\sim \mathcal{N}(0,~I)
\end{equation}$$ where $\varepsilon$ is standard Gaussian noise, and its magnitude is scaled by a random factor $\alpha$ sampled uniformly from \[0, $\gamma$\]. The $\gamma$ is a hyperparameter controlling the maximum noise intensity.

The latents from the image tokenizer are pixel-shuffled into a more compact sequence. This is achieved by applying a space-to-depth transformation with a 2$\times$2 kernel, which flattens 2$\times$2 spatial latents into the channel dimension. For example, this converts the latents of a 256$\times$256 image into a 16$\times$16 grid of 64-channel tokens. This grid is then flattened into a 1D sequence of 256 tokens to serve as input for the following Causal Transformer.

#### Causal Transformer.

We initialize our model from the decoder-only Qwen2.5-14B \[92\], leveraging its strong language understanding and reasoning capabilities for text-to-image generation. We organize the multimodal input sequence in the following format: $${\text{\{text\} <image\_area>h*w <boi> \{image\} <eoi>}}...$$ where $\text{\{text\}}$ denotes discrete text tokens, and $\text{\{image\}}$ represents continuous image tokens. and are special tokens marking the beginning-of-image and end-of-image. $\text{<image\_area>h*w}$ represents the metadata about the spatial dimensions of the 2D image tokens.

Then the output hidden states from LLM are passed to two lightweight heads for modality-specific loss:

- **Language Modeling Head.** We compute Cross-Entropy loss for hidden states of texts.

- **Patch-wise Flow Matching Head.** Following  \[38\], we use each patch-wise image hidden states as condition, denoise target patch at timesteps t, and compute the patch-wise flow-matching loss \[41\] with a 157M, 12-layer, and 1536 hidden-dimensions MLP.

For positional information, we use the standard 1D RoPE \[65\]. Despite the availability of more complex 2D or multimodal RoPE alternatives \[1, 80\], we found that the simple 1D formulation remains highly effective for mixed text-image sequences, and thus retain it for simplicity and efficiency.

# 3 Data

To comprehensively equip our model with broad and versatile capabilities, we construct a diverse training corpus composed of four primary data categories: a text-only corpus, image-text pair data, image-to-image data, and interleaved data. Each category is curated to serve a distinct role in fostering different aspects of the model’s generative abilities.

## 3.1 Text-only Corpus

To preserve the extensive language capabilities inherent in the large language model (LLM), we incorporate **400B text-only tokens** sampled from Step-3 \[77\] during training.

## 3.2 Image-Text Pair Data

Data consisting of image-text pairs forms the foundation of the model’s text-to-image generation capabilities. We developed a comprehensive pipeline to curate a high-quality, large-scale dataset from a diverse set of initial sources.

1.  Data Sourcing: We collected a large-scale dataset from diverse sources, including web data, multi-task VQA data, and text-rich documents.

2.  Quality-Based Filtering: We then applied a rigorous filtering process, evaluating each image on aesthetic quality, watermark presence, clarity, OCR detection, and text-image semantic alignment.

3.  Re-captioning: After deduplicating the filtered images, we used the Step-1o-turbo [^1] to generate rich and detailed captions for each image in both English and Chinese.

This multi-stage pipeline yields a final dataset of **550M high-quality image-text pairs**, providing a foundation for training a model with both strong aesthetic sense and broad world knowledge.

## 3.3 Instruction-Guided Image-to-Image Data

To enable a wide range of practical applications, we curated a high-quality dataset for instruction-guided image-to-image tasks, such as visual perception \[30\], controllable image generation \[102\], image restoration \[33\], general image editing \[55\], and more.

For visual perception and controllable image generation tasks, we synthesized 1M samples by applying the annotator of ControlNet \[102\] to a part of our high-quality image-text pair data. For image restoration and general image editing, we collected 3.5M samples, comprising data from GPT-Image-Edit \[82\], Step1X-Edit \[43\], and a proprietary in-house dataset. Following Step1X-Edit \[43\], all editing data were subjected to a rigorous VLM-based filtering pipeline that assessed both image-pair quality, rationality, consistency, and instruction alignment, resulting in about **1M high-quality instruction-guided image-to-image data** for training.

## 3.4 Interleaved data

Interleaved data seamlessly integrates text and images, offering rich and nuanced sequential associations between modalities. Specifically, our knowledge-rich interleaved dataset is primarily composed of four distinct categories: general video-interleaved data, tutorials, character-centric scenes, and multi-view data.

To endow our model with extensive world knowledge, we first constructed a large-scale, 80M-sample video-interleaved dataset. This was achieved through a meticulous curation pipeline, inspired by Step-Video \[47\], which encompasses frame extraction, deduplication, and captioning. Furthermore, following the methodology of mmtextbook \[103\], we collected and processed tutorial videos by leveraging ASR and OCR tools. This component specifically targets text-rich real-world scenes, enhancing the model’s textual understanding and generation in context. A key contribution, detailed in Figure 3, is our character-centric dataset, **NextStep-Video-Interleave-5M**. For this dataset, we extracted video frames centered around specific characters and generated rich, storytelling-style captions akin to \[51\], thereby significantly improving the model’s capacity for multi-turn interaction. Finally, to bolster geometric reasoning, we curated multiview data from two open-source datasets, MV-ImageNet-v2 \[28\] and Objaverse-XL \[14\], which enhances the model’s ability to maintain multiview consistency.

![](images/6fe1b355fa466ebaf00ac3b6fa0bfa93db1c3c4db6ab4ebde82722eff5f8e3e1.webp)

Figure 3: Data processing of character-centric data.

# 4 Training Recipe

## 4.1 Training Image Tokenizer

Our image tokenizer is initialized from the Flux.1-dev VAE \[32\], selected for its strong reconstruction performance. We fine-tune this model on the image-text dataset detailed in Section 3.2 to adapt it to our specific data distribution. For optimization, we employ the AdamW optimizer \[44\] with $(\beta_1= 0.9, \beta_2 = 0.95, \varepsilon=1 \times 10^{-8})$ for its convergence stability. The model is trained for 50K steps with a total batch size of 512, using a constant learning rate of $1 \times 10^{-5}$ preceded by a linear warm-up of 1000 steps.

|  | **Pre-Training** | **Post-Training** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-6 | **Stage1** | **Stage2** | **Annealing** | **SFT** | **DPO** |
| **Hyperparameters** |  |  |  |  |  |
| Learning Rate (Min, Max) | $1 \times 10^{-4}$ | $1 \times 10^{-5}$ | (0, $1 \times 10^{-5}$) | (0, $1 \times 10^{-5}$) | $2 \times 10^{-6}$ |
| LR Scheduler | Constant | Constant | Cosine | Cosine | Constant |
| Weight Decay | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| Loss Weight (CE : MSE) | (0.01 : 1) | (0.01 : 1) | (0.01 : 1) | (0.01 : 1) | \- |
| Training Steps | 200K | 100K | 20K | 10K | 300 |
| Warm-up Steps | 5K | 5K | 0 | 500 | 200 |
| Sequence Length per Rank | 16K | 16K | 16K | 8K | \- |
| Image Area (Min, Max) | 256$\times$256 | (256$\times$256, 512$\times$512) | (256$\times$256, 512$\times$512) | (256$\times$256, 512$\times$512) | (256$\times$256, 512$\times$512) |
| Image Tokens (Min, Max) | 256 | (256, 1024) | (256, 1024) | (256, 1024) | (256, 1024) |
| Training Tokens | 1.23T | 0.61T | 40B | 5B | \- |
| **Data Ratio** |  |  |  |  |  |
| Text-only Corpus | 0.2 | 0.2 | 0.2 | 0 | \- |
| Image-Text Pair Data | 0.6 | 0.6 | 0.6 | 0.9 | \- |
| Image-to-Image Data | 0.0 | 0.0 | 0.1 | 0.1 | \- |
| Interleaved Data | 0.2 | 0.2 | 0.1 | 0 | \- |

Table 1: Training recipe of .

## 4.2 Pre-Training

The specific hyperparameters and data ratios for our pre-training are detailed in Table 1. Specifically, the pre-training follows a three-stage curriculum designed to progressively refine the model’s capabilities. Throughout these stages, all model parameters are trained end-to-end except for the pre-trained image tokenizer.

#### Stage1.

In this initial stage, the model learns a foundational understanding of image structure and composition. For computational efficiency, all images are resized and randomly cropped to a fixed 256$\times$256 resolution. The training curriculum is composed of a diverse data mixture: 20% text-only corpora, 60% image-text pairs, and 20% interleaved data. This stage consumed approximately 1.23T tokens.

#### Stage2.

We implement a dynamic resolution strategy to train the model on a range of higher resolutions, targeting 256$\times$256 and 512$\times$512 base areas. This strategy utilizes different aspect ratio buckets for computational efficiency. In this stage, we enrich the data mixture with more text-rich and video-interleaved data, leveraging the model’s enhanced capacity to process fine details at these resolutions.

#### Annealing.

In the final stage of pre-training, we perform an annealing phase to sharpen the model’s capabilities on a highly curated dataset. This is achieved by training the model for one epoch on a high-quality subset of 20M samples, which were selected from Section 3.2 by applying stricter filtering thresholds for aesthetic score, image clarity, semantic similarity, watermark, and so on. This annealing step significantly improves the model’s final output, enhancing overall image structure, composition, texture, and aesthetic appeal.

## 4.3 Post-Training

Following pre-training on a broad corpus to establish a generalist model, post-training serves to align the model’s output with human preferences and downstream tasks. We achieve this alignment via a two-stage process: Supervised Fine-Tuning (SFT) followed by Direct Preference Optimization (DPO) \[60\]. The hyperparameters for each stage are in Table 1.

#### Supervised Fine-Tuning (SFT).

The SFT stage enhances the model’s instruction-following capabilities and aligns its outputs with human preferences. The SFT dataset, comprising a total of 5M samples, is organized into three components: 1) a corpus of human-selected image-text pairs with high semantic consistency and visual appeal, augmented by images from other generative models to improve the model’s handling of complex and imaginative prompts through distillation; 2) Chain-of-Thought (CoT) data \[83, 15\], improving text-to-image generation by incorporating a language-based reasoning step before the final image is created; 3) high-quality instruction-guided image-to-image data from Section 3.3 to strengthen the model’s image editing capabilities.

#### Direct Policy Optimization (DPO).

To align our model with human preferences, we employ Direct Policy Optimization (DPO)  \[61\], a method inspired by Diffusion-DPO  \[76\]. To this end, we construct two distinct types of preference datasets from a curated set of approximately 20,000 diverse prompts.

1.  Standard DPO Dataset: For each prompt $c$, we directly use the SFT model to generate 16 candidate images. These images is then scored by ImageReward \[91\] to form a preference pair $(y^{w}, y^{l})$, where the winning image $y^{w}$ is randomly sampled from the top 4 candidates, while the losing image $y^{l}$ is randomly sampled from the remaining 12.

2.  Self-CoT DPO Dataset: To enhance the model’s reasoning capabilities, we introduce an explicit reasoning step. For each prompt $c$, we first prompt our model to generate a detailed textual CoT, which is then extended to the original prompt. Using this CoT-enhanced prompt, we follow the identical pipeline as above to form a preference pair $(y^{w}, y^{l})$.

| **Method** | **    GenEval$\uparrow$    ** | **GenAI-Bench$\uparrow$** | **    DPG-Bench$\uparrow$    ** |  |
|:---|:--:|:--:|:--:|:--:|
| 3-4 |  | **      Basic      ** | **  Advanced  ** |  |
| ***Proprietary*** |  |  |  |  |
| DALL-E 3 \[3\] | 0.67 | *0.90* | 0.70 | 83.50 |
| Seedream 3.0 \[22\] | 0.84 | \- | \- | *88.27* |
| GPT4o \[53\] | 0.84 | \- | \- | 85.15 |
| ***Diffusion*** |  |  |  |  |
| Stable Diffusion 1.5 \[62\] | 0.43 | \- | \- | \- |
| Stable Diffusion XL \[56\] | 0.55 | 0.83 | 0.63 | 74.65 |
| Stable Diffusion 3 Medium \[19\] | 0.74 | 0.88 | 0.65 | 84.08 |
| Stable Diffusion 3.5 Large \[19\] | 0.71 | 0.88 | 0.66 | 83.38 |
| PixArt-Alpha \[9\] | 0.48 | \- | \- | 71.11 |
| Flux.1-dev \[32\] | 0.66 | 0.86 | 0.65 | 83.79 |
| Transfusion \[105\] | 0.63 | \- | \- | \- |
| CogView4 \[100\] | 0.73 | \- | \- | 85.13 |
| Lumina-Image 2.0 \[57\] | 0.73 | \- | \- | *87.20* |
| HiDream-I1-Full \[6\] | 0.83 | **0.91** | 0.66 | 85.89 |
| Mogao \[39\] | **0.89** | \- | 0.68 | 84.33 |
| BAGEL \[15\] | 0.82/*0.88*$^\dag$ | 0.89/0.86$^\dag$ | 0.69/**0.75**$^\dag$ | 85.07 |
| Show-o2-7B \[90\] | 0.76 | \- | \- | 86.14 |
| OmniGen2 \[85\] | 0.80/0.86\* | \- | \- | 83.57 |
| Qwen-Image \[84\] | 0.87 | \- | \- | **88.32** |
| ***AutoRegressive*** |  |  |  |  |
| SEED-X \[23\] | 0.49 | 0.86 | 0.70 | \- |
| Show-o \[89\] | 0.53 | 0.70 | 0.60 | \- |
| VILA-U \[86\] | \- | 0.76 | 0.64 | \- |
| Emu3 \[81\] | 0.54/0.65\* | 0.78 | 0.60 | 80.60 |
| SimpleAR \[79\] | 0.63 | \- | \- | 81.97 |
| Fluid \[20\] | 0.69 | \- | \- | \- |
| Infinity \[27\] | 0.79 | \- | \- | 86.60 |
| Janus-Pro-7B \[11\] | 0.80 | 0.86 | 0.66 | 84.19 |
| Token-Shuffle \[48\] | 0.62 | 0.78 | 0.67 | \- |
|  | 0.63/0.73$^\dag$ | 0.88/*0.90*$^\dag$ | 0.67/*0.74*$^\dag$ | 85.28 |

Table 2: Comparison of image-text alignment on GenEval \[25\], GenAI-Bench \[40\], and DPG-Bench \[29\]. \* result is with rewriting. $\dag$ result is with Self-CoT.

| **Method** | **Alignment** | **Text** | **Reasoning** | **Style** | **Diversity** | **Overall$\uparrow$** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| ***Proprietary*** |  |  |  |  |  |  |
| Imagen3 \[2\] | 0.843 | 0.343 | 0.313 | 0.359 | 0.188 | 0.409 |
| Recraft V3 \[71\] | 0.810 | 0.795 | 0.323 | 0.378 | 0.205 | 0.502 |
| Kolors 2.0 \[70\] | 0.820 | 0.427 | 0.262 | 0.360 | 0.300 | 0.434 |
| Seedream 3.0 \[22\] | 0.818 | *0.865* | 0.275 | 0.413 | 0.277 | 0.530 |
| Imagen4 \[13\] | *0.857* | 0.805 | *0.338* | 0.377 | 0.199 | 0.515 |
| GPT-4o \[53\] | 0.851 | 0.857 | **0.345** | **0.462** | 0.151 | *0.533* |
| ***Diffusion*** |  |  |  |  |  |  |
| Stable Diffusion 1.5 \[62\] | 0.565 | 0.010 | 0.207 | 0.383 | **0.429** | 0.319 |
| Stable Diffusion XL \[56\] | 0.688 | 0.029 | 0.237 | 0.332 | 0.296 | 0.316 |
| Stable Diffusion 3.5 Large \[64\] | 0.809 | 0.629 | 0.294 | 0.353 | 0.225 | 0.462 |
| Flux.1-dev \[32\] | 0.786 | 0.523 | 0.253 | 0.368 | 0.238 | 0.434 |
| CogView4 \[100\] | 0.786 | 0.641 | 0.246 | 0.353 | 0.205 | 0.446 |
| SANA-1.5 1.6B (PAG) \[88\] | 0.762 | 0.054 | 0.209 | 0.387 | 0.222 | 0.327 |
| SANA-1.5 4.8B (PAG) \[88\] | 0.765 | 0.069 | 0.217 | 0.401 | 0.216 | 0.334 |
| Lumina-Image 2.0 \[57\] | 0.819 | 0.106 | 0.270 | 0.354 | 0.216 | 0.353 |
| HiDream-I1-Full \[6\] | 0.829 | 0.707 | 0.317 | 0.347 | 0.186 | 0.477 |
| BLIP3-o \[10\] | 0.711 | 0.013 | 0.223 | 0.361 | 0.229 | 0.307 |
| BAGEL \[15\] | 0.769 | 0.244 | 0.173 | 0.367 | 0.251 | 0.361 |
| Show-o2-1.5B \[90\] | 0.798 | 0.002 | 0.219 | 0.317 | 0.186 | 0.304 |
| Show-o2-7B \[90\] | 0.817 | 0.002 | 0.226 | 0.317 | 0.177 | 0.308 |
| OmniGen2 \[85\] | 0.804 | 0.680 | 0.271 | 0.377 | 0.242 | 0.475 |
| Qwen-Image \[84\] | **0.882** | **0.891** | 0.306 | *0.418* | 0.197 | **0.539** |
| ***AutoRegressive*** |  |  |  |  |  |  |
| Emu3 \[81\] | 0.737 | 0.010 | 0.193 | 0.361 | 0.251 | 0.311 |
| Janus-Pro \[11\] | 0.553 | 0.001 | 0.139 | 0.276 | *0.365* | 0.267 |
|  | 0.826 | 0.507 | 0.224 | 0.332 | 0.199 | 0.417 |

Table 3: Comparison on OneIG-Bench \[7\] in English prompts.

# 5 Model Performance

## 5.1 Performance of Text-to-Image Generation

We comprehensively evaluate the text-to-image (T2I) generation performance of on several representative benchmarks, each targeting different aspects of image generation, including visual-textual alignment and world knowledge.

#### Image–Text Alignment.

As shown in Table 2, we assess ’s prompt-following ability across three key benchmarks. On GenEval \[25\], scores **0.63** (**0.73** with Self-CoT), demonstrating robust counting, grounding, and spatial alignment. Its strong compositional abilities are further validated on GenAI-Bench \[36\], where it achieves **0.88** on basic prompts and **0.67** on advanced prompts (**0.9** and **0.74** with Self-CoT). These results demonstrate as a great autoregressive image generation model, with performance competitive with some diffusion models such as Stable Diffusion 3.5 Large \[64\] and BAGEL \[15\]. Finally, when evaluated on DPG-Bench \[29\] for long-context, multi-object scenes, achieves **85.28**, confirming its reliable compositional fidelity under complex prompts.

To perform a fine-grained analysis, we evaluated our model on OneIG-Bench \[7\] with English prompts. This benchmark assesses performance across areas such as alignment, text rendering, reasoning and stylistic control. As shown in Table 3, achieves an overall score of **0.417**. This result significantly outperforms its autoregressive peers, such as Emu3 \[81\] (**0.311**) and Janus-Pro \[11\] (**0.267**).

#### World Knowledge.

To evaluate ’s ability to integrate world knowledge into image generation, we use the WISE benchmark \[50\], which emphasizes factual grounding and semantic understanding. As shown in Table 4, achieves the best performance among autoregressive models with an overall score of **0.54** (**0.67** with Self-CoT), also exceeding most diffusion models. Notably, under the prompt rewrite protocol, its score increases to **0.79** (**0.83** with Self-CoT). Collectively, these results demonstrate ’s robust knowledge-aware semantic alignment and cross-domain reasoning capabilities.

| **Model** | **Cultural** | **Time** | **Space** | **Biology** | **Physics** | **Chemistry** | **Overall$\uparrow$** | **Overall (Rewrite)$\uparrow$** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| ***Proprietary*** |  |  |  |  |  |  |  |  |
| GPT-4o \[53\] | **0.81** | **0.71** | **0.89** | **0.83** | **0.79** | **0.74** | **0.80** | \- |
| ***Diffusion*** |  |  |  |  |  |  |  |  |
| Stable Diffusion 1.5 \[62\] | 0.34 | 0.35 | 0.32 | 0.28 | 0.29 | 0.21 | 0.32 | 0.50 |
| Stable Diffusion XL \[56\] | 0.43 | 0.48 | 0.47 | 0.44 | 0.45 | 0.27 | 0.43 | 0.65 |
| Stable Diffusion 3.5 Large \[64\] | 0.44 | 0.50 | 0.58 | 0.44 | 0.52 | 0.31 | 0.46 | 0.72 |
| PixArt-Alpha \[9\] | 0.45 | 0.50 | 0.48 | 0.49 | 0.56 | 0.34 | 0.47 | 0.63 |
| Playground v2.5 \[37\] | 0.49 | 0.58 | 0.55 | 0.43 | 0.48 | 0.33 | 0.49 | 0.71 |
| Flux.1-dev \[32\] | 0.48 | 0.58 | 0.62 | 0.42 | 0.51 | 0.35 | 0.50 | 0.73 |
| MetaQuery-XL \[54\] | 0.56 | 0.55 | 0.62 | 0.49 | 0.63 | 0.41 | 0.55 | \- |
| BAGEL \[15\] | 0.44/*0.76*$^\dag$ | 0.55/*0.69*$^\dag$ | 0.68/0.75$^\dag$ | 0.44/*0.65*$^\dag$ | 0.60/*0.75*$^\dag$ | 0.39/*0.58*$^\dag$ | 0.52/*0.70*$^\dag$ | 0.71/0.77$^\dag$ |
| Qwen-Image \[84\] | 0.62 | 0.63 | *0.77* | 0.57 | *0.75* | 0.40 | 0.62 | \- |
| ***AutoRegressive*** |  |  |  |  |  |  |  |  |
| Show-o-512 \[89\] | 0.28 | 0.40 | 0.48 | 0.30 | 0.46 | 0.30 | 0.35 | 0.64 |
| VILA-U \[86\] | 0.26 | 0.33 | 0.37 | 0.35 | 0.39 | 0.23 | 0.31 | \- |
| Emu3 \[81\] | 0.34 | 0.45 | 0.48 | 0.41 | 0.45 | 0.27 | 0.39 | 0.63 |
| Janus-Pro-7B \[11\] | 0.30 | 0.37 | 0.49 | 0.36 | 0.42 | 0.26 | 0.35 | 0.71 |
|  | 0.51/0.70$^\dag$  | 0.54/0.65$^\dag$  | 0.61/0.69$^\dag$  | 0.52/0.63$^\dag$  | 0.63/0.73$^\dag$  | 0.48/0.52$^\dag$  | 0.54/0.67$^\dag$  | *0.79*/**0.83**$^\dag$  |

Table 4: Comparison of world knowledge reasoning on WISE \[50\]. $\dag$ result is with Self-CoT.

| **Model** | **GEdit-Bench-EN (Full Set)$\uparrow$** | **GEdit-Bench-CN (Full Set)$\uparrow$** | **ImgEdit-Bench$\uparrow$** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-7 | **G_SC** | **G_PQ** | **G_O** | **G_SC** | **G_PQ** | **G_O** |  |
| ***Proprietary*** |  |  |  |  |  |  |  |
| Gemini 2.0 \[24\] | 6.87 | 7.44 | 6.51 | 5.26 | 7.60 | 5.14 | \- |
| Doubao \[63\] | 7.22 | 7.89 | 6.98 | 7.17 | *7.79* | 6.84 | \- |
| GPT-4o \[53\] | **7.74** | **8.13** | **7.49** | *7.52* | **8.02** | **7.30** | **4.20** |
| Flux.1-Kontext-pro \[34\] | 7.02 | *7.60* | 6.56 | 1.11 | 7.36 | 1.23 | \- |
| ***Open-source*** |  |  |  |  |  |  |  |
| Instruct-Pix2Pix \[4\] | 3.30 | 6.19 | 3.22 | \- | \- | \- | 1.88 |
| MagicBrush \[101\] | 4.52 | 6.37 | 4.19 | \- | \- | \- | 1.83 |
| AnyEdit \[98\] | 3.05 | 5.88 | 2.85 | \- | \- | \- | 2.45 |
| OmniGen \[87\] | 5.88 | 5.87 | 5.01 | \- | \- | \- | 2.96 |
| OmniGen2 \[85\] | 7.16 | 6.77 | 6.41 | \- | \- | \- | 3.44 |
| Step1X-Edit v1.0 \[43\] | 7.13 | 7.00 | 6.44 | 7.30 | 7.14 | 6.66 | 3.06 |
| Step1X-Edit v1.1 \[43\] | *7.66* | 7.35 | 6.97 | **7.65** | 7.40 | *6.98* | \- |
| BAGEL \[15\] | 7.36 | 6.83 | 6.52 | 7.34 | 6.85 | 6.50 | 3.42 |
| Flux.1-Kontext-dev \[34\] | \- | \- | 6.26 | \- | \- | \- | 3.71 |
| GPT-Image-Edit \[82\] | \- | \- | *7.24* | \- | \- | \- | *3.80* |
|  | 7.15 | 7.01 | 6.58 | 6.88 | 7.02 | 6.40 | 3.71 |

Table 5: Comparison of image editing performance on GEdit-Bench (Full Set) \[43\] and ImgEdit-Bench \[95\]. G_SC, G_PQ, and G_O refer to the metrics evaluated by GPT-4.1 \[52\]. Performance is evaluated based on the with 1:1 aspect ratio.

## 5.2 Performance of Image Editing

#### Quantitative Results on Editing Benchmarks.

We developed by finetuning on 1M high-quality edit-only data in Section 3.3, demonstrates competitive performance against advanced diffusion-based models. As shown in Table 5, achieves scores of **6.58** on GEdit-Bench-EN \[43\] and **3.71** on ImgEdit-Bench \[95\], indicating its strong practical editing capabilities.

# 6 Discussions

## 6.1 What Governs Image Generation: the AR Transformer or the FM Head? 

![](images/c641b1a35ae60bab1e239846e560db4d51a195ac32ae8fd2c0805296f3303f79.webp)

Figure 4: Images generated under different flow-matching heads.

A key architectural distinction of our framework is its direct, autoregressive modeling of continuous image tokens using a flow matching objective. Prevailing autoregressive models for image generation  \[67, 68, 17, 105, 10\] typically rely on heavy diffusion models for an entire image: an autoregressive model first produces a semantic embedding, which is then used to condition a diffusion model that generates an entire image in a single denoising process. In contrast, our model autoregressively generates the image patch-by-patch \[31, 8, 21\], modeling the distribution of each patch with a significantly more lightweight flow matching model. We argue that this establishes our framework under the pure autoregressive paradigm with next-token prediction (NTP) modeling, rather than a diffusion model merely orchestrated by a Transformer.

A key finding from our experiments is the model’s surprising insensitivity to the size of its flow-matching head. We ablated this on three heads with different sizes (small, base, and large). For each experiment, we re-initialized and trained only the head for 10k steps. Despite the significant variation in model size, all three heads produced remarkably similar results (Figure 4, Figure 4). This insensitivity to the head’s size strongly suggests that the transformer backbone performs the core generative modeling of the conditional distribution $p(x_i \mid x_{<i})$. The flow-matching head, akin to the LM head in language models, primarily acts as a lightweight sampler that translates the transformer’s contextual prediction into a continuous token. Consequently, the essential generative logic resides within the transformer’s autoregressive NTP process.

![](images/d8aa1f70c86c02ec2da80860e6ea80ade4430e02cb838324b2f5331cfcd72435.webp)

Figure 5: Evolution of per-token mean and variance over sampling steps under two CFG settings. At CFG = 1.5, the mean and variance stay close to 0 and 1, respectively, indicating stability. At CFG = 3.0, they drift significantly, causing image quality degradation. With normalization, the distributions of output latents remain stable across all CFG settings.

## 6.2 Tokenizer is the Key to Image Generation

#### Mitigating Instability under Strong Classifier-Free Guidance.

A known failure mode in VAE-based autoregressive models is the emergence of visual artifacts, such as gray patches, particularly under strong classifier-free guidance scales \[20\]. While prior work hypothesized this instability stemmed from discontinuities in 1D positional embeddings, our analysis reveals that the root cause lies in the amplification of token-level distributional shifts under high guidance scales.

At inference time, CFG is introduced to enhance conditional fidelity. The guided prediction $\tilde{v}$ is computed via an interpolation: $$\begin{equation}
\tilde{v}(x|y) = (1-w)\ \cdot v_\theta(x | \varnothing) + w \cdot v_\theta(x|y)
\end{equation}$$ where $v_\theta(x | \varnothing)$ and $v_\theta(x|y)$ are the unconditional and conditional predictions, and $w$ is guidance scale. In diffusion models, inference with a high guidance scale is stable because latent variables are typically normalized, ensuring that conditional and unconditional predictions maintain a **consistent scale**. However, in token-level autoregressive models, global normalization of the entire latent tensor does not enforce per-token statistical consistency. Consequently, small discrepancies between conditional and unconditional predictions are magnified by a large guidance scale, leading to a significant drift in the statistics of generated tokens over the sequence.

We empirically demonstrate this phenomenon in Figure 5. At a moderate guidance scale of 1.5, the per-token mean and variance remain stable throughout the generation process. In contrast, at a high guidance scale of 3.0, both statistics diverge significantly for later tokens, a distributional shift that corresponds directly to the appearance of visual artifacts. Our tokenizer design, which incorporates channel-wise normalization (see Equation 3), directly addresses this issue by enforcing per-token statistical stability. This simple but critical design choice mitigates the instability, enabling the use of strong guidance without degrading image quality.

#### A Regularized Latent Space is Critical for Generation

![](images/ce336e4228d80f9ea0cf5e5e8f8ebe9c5086ab3a448f4bdc8f37307a31738c9b.webp)

Figure 6: Impact of Noise Perturbation on Image Tokenizer Performance. The top panel displays quantitative metrics (rFID<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>, PSNR<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>, and SSIM<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) versus noise intensity. The bottom panel presents qualitative reconstruction examples at noise standard deviations of 0.2 and 0.5.

![](images/a1fcdb616a2a3c96998f9bec6991617dbddd38f6e28be43c215db4baa3f524a6.webp)

Figure 7: Latent distributions in 16 channels for three VAE variants: Flux.1-dev, NextStep-1 w/o noise, and NextStep-1. Blue bars show empirical histograms; red lines indicate the standard normal distribution. NextStep-1 VAE aligns best with the normal distribution, reflecting a dispersed latent distribution.

A key finding of our work is a counterintuitive inverse correlation between the generation loss and the final synthesis quality of the autoregressive model. Specifically, applying higher noise intensity ($\gamma$ in Equation 3) during tokenizer training increases generation loss but paradoxically improves the quality of the generated images. For instance, uses a tokenizer trained at $\gamma=0.5$, which incurred the highest generation loss yet produced the highest-fidelity images. Conversely, tokenizers trained for low generation loss caused the autoregressive model to yield outputs resembling pure noise.

We attribute this phenomenon to noise regularization, cultivating a well-conditioned latent space. This process enhances two key properties: the tokenizer decoder’s robustness to latent perturbations (Figure 6) and a more dispersed latent distribution (Figure 7), a property prior work has also found beneficial for generation \[93, 94, 69\]. While it remains unclear whether robustness or dispersion plays a critical role, these results underscore the practical benefits of noise-based regularization and highlight promising directions for future analysis.

#### Reconstruction Quality is the Upper Bound of Generation Quality.

| **Tokenizer** | **Latent Shape** | **PSNR $\uparrow$** | **SSIM $\uparrow$** |
|:---|:--:|:--:|:--:|
| ***Discrete Tokenizer*** |  |  |  |
| SBER-MoVQGAN (270M) \[104\] | 32x32 | 27.04 | 0.74 |
| LlamaGen \[66\] | 32x32 | 24.44 | 0.77 |
| VAR \[72\] | 680 | 22.12 | 0.62 |
| TiTok-S-128 \[99\] | 128 | 17.52 | 0.44 |
| Sefltok \[78\] | 1024 | 26.30 | 0.81 |
| ***Continuous Tokenizer*** |  |  |  |
| Stable Diffusion 1.5 \[62\] | 32x32x4 | 25.18 | 0.73 |
| Stable Diffusion XL \[56\] | 32x32x4 | 26.22 | 0.77 |
| Stable Diffusion 3 Medium \[19\] | 32x32x16 | 30.00 | 0.88 |
| Flux.1-dev \[32\] | 32x32x16 | **31.64** | **0.91** |
|  | 32x32x16 | *30.60* | *0.89* |

Table 8: Comparison of reconstruction performance on ImageNet-1K 256$\times$256 \[16\].

The reconstruction fidelity of the image tokenizer fundamentally determines the upper bound for the quality of the final generated image, particularly for fine details and textures. This principle has been validated in numerous recent studies \[19, 32, 12\], leading to a trend in the diffusion paradigm of building generative models on top of VAEs with exceptional reconstruction performance (e.g., PSNR \> 30). In contrast, VQ-based autoregressive models have historically struggled to surpass this threshold, as shown in Table 8. While a trade-off between reconstruction and generation quality is often debated \[94\], our work successfully applies autoregressive models to high-fidelity continuous VAEs, bridging this gap.

## 6.3 Limitations and Challenges

#### Artifacts.

While successfully demonstrates that autoregressive models can operate on high-dimensional continuous latent spaces, achieving generation quality comparable to diffusion models, this approach also introduces unique stability challenges. We observed the emergence of several distinct generative artifacts when transitioning from a VAE with a lower-dimensional latent space (e.g., spatial downsample factor is 8 and number of latent channels is 4) to one with a higher-dimensional space (e.g., spatial downsample factor is 8 and number of latent channels is 16). While the former configuration produced stable outputs, the latter occasionally exhibited failure modes, as illustrated in Figure 8.

While the underlying causes remain an open question, we identify several plausible contributing factors: (1) **Local noise or block-shaped artifacts** emerging in the later stages of generation may arise from numerical instabilities; (2) **Global noise across the image** may reflect under-convergence, implying that additional training could mitigate the issue; and (3) **Subtle grid-like artifacts** could reveal limitations of the 1D positional encoding in capturing 2D spatial relationships.

![](images/ba81923fa33f888f5e76a2ff2dbb6fdea73f68a69500a40ef9407b9d9f44c612.webp)

Figure 8: Failure cases for high-dimensional continuous tokens.

#### Inference Latency of Sequential Decoding.

A theoretical analysis of per-token latency on an H100 GPU (983 TFLOPS, 3.36 TB/s bandwidth) with a batch size of 1, as detailed in Table 9, decomposes the contributions of individual components. The results show that the dominant bottleneck lies in the serial decoding of the LLM, while the multi-step sampling in the flow-matching head also constitutes a substantial portion of the per-token generation cost. These observations suggest two promising directions for accelerating inference. First, the efficiency of the flow matching head could be improved by reducing its parameter count, applying distillation to achieve few-step generation \[49\], or using more advanced few-step samplers \[45, 46\]. Second, the autoregressive backbone could be accelerated by adapting recent advances from the LLM field, such as speculative decoding \[35\] or multi-token prediction \[26\], to the domain of image token generation.

| **Sequence Length** | **Last-token Latency (ms)** | **Accumulated Latency (s)** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-6 | **LLM Decoder** | **LM Head** | **FM Head** | **Total** | **w/o FM Head** |
| 256 | 7.20 | 0.40 | 3.40 | 2.82 | 1.95 |
| 1024 | 7.23 | 0.40 | 3.40 | 11.31 | 7.83 |
| 4096 | 7.39 | 0.40 | 3.40 | 45.77 | 31.86 |

Table 9: Inference latency breakdown at 983 TFLOP/s compute and 3.36 TB/s memory bandwidth.

#### Challenges in High-Resolution Training.

Our framework faces two primary challenges in scaling to high-resolution image generation, particularly when compared to diffusion models, which benefit from well-established techniques \[19, 9\] in this domain. First, the strictly sequential nature of autoregressive generation requires substantially more training steps to converge at higher resolutions. In contrast, diffusion models refine the entire image in parallel at each iteration, enabling more direct exploitation of 2D spatial inductive biases. Second, techniques recently developed for high-resolution diffusion models, such as timestep shift, are difficult to adapt to our setting. This limitation arises because the Flow Matching Head acts primarily as a lightweight sampler, while the transformer backbone performs the core generative modeling; thus, modifications to the sampling process have only a marginal impact on the final output. Designing high-resolution generation strategies specifically for patch-wise autoregressive models remains an important direction for future research.

#### Challenges in SFT.

SFT in our autoregressive framework poses unique challenges compared to diffusion models. **We observe that fine-tuning on small, high-quality datasets exhibits unstable dynamics.** In contrast to diffusion models, which can often adapt to a target distribution and maintain stable and general image generation with only a few thousand samples, our SFT process yields substantial improvements only when trained on datasets at the million-sample scale. With smaller datasets, the model remains in a precarious equilibrium; it either improves marginally with negligible impact or abruptly overfits to the target distribution. Consequently, identifying an intermediate checkpoint that achieves alignment with the target distribution while preserving general generative capability remains a significant challenge.

# Contributors and Acknowledgments

We designate researchers as those who are involved in the development of , while contributors refer to those who provide support in areas such as data, systems, platforms, early version work, or part-time contributions. $^\star$ indicates core executors, and $\dagger$ indicates the project leader. Authors are listed alphabetically by first name.

#### Researchers:

Chunrui Han$^\star$, Guopeng Li$^\star$, Jingwei Wu$^\star$, Quan Sun$^\star\dagger$, Yan Cai$^\star$, Yuang Peng$^\star$, Zheng Ge$^\star\dagger$, Deyu Zhou, Haomiao Tang, Hongyu Zhou, Kenkun Liu

#### Contributors:

Ailin Huang, Bin Wang, Changxin Miao, Deshan Sun, En Yu, Fukun Yin, Gang Yu, Hao Nie, Haoran Lv, Hanpeng Hu, Jia Wang, Jian Zhou, Jianjian Sun, Kaijun Tan, Kang An, Kangheng Lin, Liang Zhao, Mei Chen, Peng Xing, Rui Wang, Shiyu Liu, Shutao Xia, Tianhao You, Wei Ji, Xianfang Zeng, Xin Han, Xuelin Zhang, Yana Wei, Yanming Xu, Yimin Jiang, Yingming Wang, Yu Zhou, Yucheng Han, Ziyang Meng

#### Sponsors:

Binxing Jiao, Daxin Jiang, Xiangyu Zhang, Yibo Zhu

#### Acknowledgments:

We would like to sincerely thank Tianhong Li and Yonglong Tian for their insightful discussions.

## References

[1] S. Bai, K. Chen, X. Liu, J. Wang, W. Ge, S. Song, K. Dang, P. Wang, S. Wang, J. Tang, H. Zhong, Y. Zhu, M. Yang, Z. Li, J. Wan, P. Wang, W. Ding, Z. Fu, Y. Xu, J. Ye, X. Zhang, T. Xie, Z. Cheng, H. Zhang, Z. Yang, H. Xu, and J. Lin. Qwen2.5-vl technical report. *arXiv preprint arXiv:2502.13923*, 2025.

[2] J. Baldridge, J. Bauer, M. Bhutani, N. Brichtova, A. Bunner, L. Castrejon, K. Chan, Y. Chen, S. Dieleman, Y. Du, et al. Imagen 3. *arXiv preprint arXiv:2408.07009*, 2024.

[3] J. Betker, G. Goh, L. Jing, T. Brooks, J. Wang, L. Li, L. Ouyang, J. Zhuang, J. Lee, Y. Guo, et al. Improving image generation with better captions. *OpenAI blog*, 2023.

[4] T. Brooks, A. Holynski, and A. A. Efros. Instructpix2pix: Learning to follow image editing instructions. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023.

[5] T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al. Language models are few-shot learners. *Advances in neural information processing systems (NeurIPS)*, 2020.

[6] Q. Cai, J. Chen, Y. Chen, Y. Li, F. Long, Y. Pan, Z. Qiu, Y. Zhang, F. Gao, P. Xu, et al. Hidream-i1: A high-efficient image generative foundation model with sparse diffusion transformer. *arXiv preprint arXiv:2505.22705*, 2025.

[7] J. Chang, Y. Fang, P. Xing, S. Wu, W. Cheng, R. Wang, X. Zeng, G. Yu, and H.-B. Chen. Oneig-bench: Omni-dimensional nuanced evaluation for image generation. *arXiv preprint arXiv:2506.07977*, 2025.

[8] B. Chen, D. Martı́ Monsó, Y. Du, M. Simchowitz, R. Tedrake, and V. Sitzmann. Diffusion forcing: Next-token prediction meets full-sequence diffusion. *Advances in neural information processing systems (NeurIPS)*, 2024.

[9] J. Chen, C. Ge, E. Xie, Y. Wu, L. Yao, X. Ren, Z. Wang, P. Luo, H. Lu, and Z. Li. Pixart-sigma: Weak-to-strong training of diffusion transformer for 4k text-to-image generation. In *European Conference on Computer Vision (ECCV)*, 2024.

[10] J. Chen, Z. Xu, X. Pan, Y. Hu, C. Qin, T. Goldstein, L. Huang, T. Zhou, S. Xie, S. Savarese, et al. Blip3-o: A family of fully open unified multimodal models-architecture, training and dataset. *arXiv preprint arXiv:2505.09568*, 2025.

[11] X. Chen, C. Wu, Z. Wu, Y. Ma, X. Liu, Z. Pan, W. Liu, Z. Xie, X. Yu, C. Ruan, and P. Luo. Janus-pro: Unified multimodal understanding and generation with data and model scaling. *arXiv preprint arXiv:2501.17811*, 2025.

[12] X. Dai, J. Hou, C.-Y. Ma, S. Tsai, J. Wang, R. Wang, P. Zhang, S. Vandenhende, X. Wang, A. Dubey, et al. Emu: Enhancing image generation models using photogenic needles in a haystack. *arXiv preprint arXiv:2309.15807*, 2023.

[13] G. deepmind Imagen4 team. Imagen4, 2025. URL <https://storage.googleapis.com/deepmind-media/Model-Cards/Imagen-4-Model-Card.pdf>.

[14] M. Deitke, R. Liu, M. Wallingford, H. Ngo, O. Michel, A. Kusupati, A. Fan, C. Laforte, V. Voleti, S. Y. Gadre, et al. Objaverse-xl: A universe of 10m+ 3d objects. *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[15] C. Deng, D. Zhu, K. Li, C. Gou, F. Li, Z. Wang, S. Zhong, W. Yu, X. Nie, Z. Song, et al. Emerging properties in unified multimodal pretraining. *arXiv preprint arXiv:2505.14683*, 2025.

[16] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei. Imagenet: A large-scale hierarchical image database. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2009.

[17] R. Dong, C. Han, Y. Peng, Z. Qi, Z. Ge, J. Yang, L. Zhao, J. Sun, H. Zhou, H. Wei, et al. Dreamllm: Synergistic multimodal comprehension and creation. In *International Conference on Learning Representations (ICLR)*, 2024.

[18] S. M. A. Eslami, S. Liu, A. v. d. Oord, O. Vinyals, M. J. Wainwright, and I. Sutskever. Taming transformers for high-resolution image synthesis. In *International Conference on Machine Learning (ICML)*, 2021.

[19] P. Esser, S. Kulal, A. Blattmann, R. Entezari, J. Müller, H. Saini, Y. Levi, D. Lorenz, A. Sauer, F. Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In *International Conference on Machine Learning (ICML)*, 2024.

[20] L. Fan, T. Li, S. Qin, Y. Li, C. Sun, M. Rubinstein, D. Sun, K. He, and Y. Tian. Fluid: Scaling autoregressive text-to-image generative models with continuous tokens. *arXiv preprint arXiv:2410.13863*, 2024.

[21] L. Fan, L. Tang, S. Qin, T. Li, X. Yang, S. Qiao, A. Steiner, C. Sun, Y. Li, T. Zhu, et al. Unified autoregressive visual generation and understanding with continuous tokens. *arXiv preprint arXiv:2503.13436*, 2025.

[22] Y. Gao, L. Gong, Q. Guo, X. Hou, Z. Lai, F. Li, L. Li, X. Lian, C. Liao, L. Liu, et al. Seedream 3.0 technical report. *arXiv preprint arXiv:2504.11346*, 2025.

[23] Y. Ge, S. Zhao, J. Zhu, Y. Ge, K. Yi, L. Song, C. Li, X. Ding, and Y. Shan. Seed-x: Multimodal models with unified multi-granularity comprehension and generation. *arXiv preprint arxiv:2404.14396*, 2024.

[24] G. Gemini2. Experiment with gemini 2.0 flash native image generation, 2025. URL <https://developers.googleblog.com/en/experiment-with-gemini-20-flash-native-image-generation>.

[25] D. Ghosh, H. Hajishirzi, and L. Schmidt. Geneval: An object-focused framework for evaluating text-to-image alignment. In *Advances in neural information processing systems (NeurIPS)*, 2023.

[26] F. Gloeckle, B. Y. Idrissi, B. Rozière, D. Lopez-Paz, and G. Synnaeve. Better & faster large language models via multi-token prediction. *arXiv preprint arXiv:2404.19737*, 2024.

[27] J. Han, J. Liu, Y. Jiang, B. Yan, Y. Zhang, Z. Yuan, B. Peng, and X. Liu. Infinity: Scaling bitwise autoregressive modeling for high-resolution image synthesis. In *Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)*, 2025.

[28] X. Han, Y. Wu, L. Shi, H. Liu, H. Liao, L. Qiu, W. Yuan, X. Gu, Z. Dong, and S. Cui. Mvimgnet2. 0: A larger-scale dataset of multi-view images. *arXiv preprint arXiv:2412.01430*, 2024.

[29] X. Hu, R. Wang, Y. Fang, B. Fu, P. Cheng, and G. Yu. Ella: Equip diffusion models with llm for enhanced semantic alignment. *arXiv preprint arXiv:2403.05135*, 2024.

[30] A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, P. Dollár, and R. B. Girshick. Segment Anything. In *IEEE International Conference on Computer Vision (ICCV)*, 2023.

[31] S. Kou, J. Jin, Z. Liu, C. Liu, Y. Ma, J. Jia, Q. Chen, P. Jiang, and Z. Deng. Orthus: Autoregressive interleaved image-text generation with modality-specific heads. *arXiv preprint arXiv:2412.00127*, 2024.

[32] B. F. Labs. Flux, 2024. URL <https://github.com/black-forest-labs/flux>.

[33] B. F. Labs. Flux.1-fill-dev, 2025. URL <https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev>.

[34] B. F. Labs, S. Batifol, A. Blattmann, F. Boesel, S. Consul, C. Diagne, T. Dockhorn, J. English, Z. English, P. Esser, et al. Flux. 1 kontext: Flow matching for in-context image generation and editing in latent space. *arXiv preprint arXiv:2506.15742*, 2025.

[35] Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In *International Conference on Machine Learning*, pages 19274–19286. PMLR, 2023.

[36] B. Li, Z. Lin, D. Pathak, J. Li, Y. Fei, K. Wu, X. Xia, P. Zhang, G. Neubig, and D. Ramanan. Evaluating and improving compositional text-to-visual generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[37] D. Li, A. Kamko, E. Akhgari, A. Sabet, L. Xu, and S. Doshi. Playground v2. 5: Three insights towards enhancing aesthetic quality in text-to-image generation. *arXiv preprint arXiv:2402.17245*, 2024.

[38] T. Li, Y. Tian, H. Li, M. Deng, and K. He. Autoregressive image generation without vector quantization. In *Advances in neural information processing systems (NeurIPS)*, 2024.

[39] C. Liao, L. Liu, X. Wang, Z. Luo, X. Zhang, W. Zhao, J. Wu, L. Li, Z. Tian, and W. Huang. Mogao: An omni foundation model for interleaved multi-modal generation. *arXiv preprint arXiv:2505.05472*, 2025.

[40] Z. Lin, D. Pathak, B. Li, J. Li, X. Xia, G. Neubig, P. Zhang, and D. Ramanan. Evaluating text-to-visual generation with image-to-text generation. *arXiv preprint arXiv:2404.01291*, 2024.

[41] Y. Lipman, R. T. Chen, H. Ben-Hamu, M. Nickel, and M. Le. Flow matching for generative modeling. In *International Conference on Machine Learning (ICLR)*, 2023.

[42] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le. Flow matching for generative modeling. *arXiv preprint arXiv:2210.02747*, 2023.

[43] S. Liu, Y. Han, P. Xing, F. Yin, R. Wang, W. Cheng, J. Liao, Y. Wang, H. Fu, C. Han, et al. Step1x-edit: A practical framework for general image editing. *arXiv preprint arXiv:2504.17761*, 2025.

[44] I. Loshchilov and F. Hutter. Decoupled weight decay regularization. *arXiv preprint arXiv:1711.05101*, 2019.

[45] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu. Dpm-solver: A fast ode solver for diffusion probabilistic model sampling in around 10 steps. *Advances in neural information processing systems*, 35: 5775–5787, 2022.

[46] C. Lu, Y. Zhou, F. Bao, J. Chen, C. Li, and J. Zhu. Dpm-solver++: Fast solver for guided sampling of diffusion probabilistic models. *Machine Intelligence Research*, pages 1–22, 2025.

[47] G. Ma, H. Huang, K. Yan, L. Chen, N. Duan, S. Yin, C. Wan, R. Ming, X. Song, X. Chen, Y. Zhou, D. Sun, D. Zhou, J. Zhou, K. Tan, K. An, M. Chen, W. Ji, Q. Wu, W. Sun, X. Han, Y. Wei, Z. Ge, A. Li, B. Wang, B. Huang, B. Wang, B. Li, C. Miao, C. Xu, C. Wu, C. Yu, D. Shi, D. Hu, E. Liu, G. Yu, G. Yang, G. Huang, G. Yan, H. Feng, H. Nie, H. Jia, H. Hu, H. Chen, H. Yan, H. Wang, H. Guo, H. Xiong, H. Xiong, J. Gong, J. Wu, J. Wu, J. Wu, J. Yang, J. Liu, J. Li, J. Zhang, J. Guo, J. Lin, K. Li, L. Liu, L. Xia, L. Zhao, L. Tan, L. Huang, L. Shi, M. Li, M. Li, M. Cheng, N. Wang, Q. Chen, Q. He, Q. Liang, Q. Sun, R. Sun, R. Wang, S. Pang, S. Yang, S. Liu, S. Liu, S. Gao, T. Cao, T. Wang, W. Ming, W. He, X. Zhao, X. Zhang, X. Zeng, X. Liu, X. Yang, Y. Dai, Y. Yu, Y. Li, Y. Deng, Y. Wang, Y. Wang, Y. Lu, Y. Chen, Y. Luo, Y. Luo, Y. Yin, Y. Feng, Y. Yang, Z. Tang, Z. Zhang, Z. Yang, B. Jiao, J. Chen, J. Li, S. Zhou, X. Zhang, X. Zhang, Y. Zhu, H.-Y. Shum, and D. Jiang. Step-video-t2v technical report: The practice, challenges, and future of video foundation model, 2025. URL <https://arxiv.org/abs/2502.10248>.

[48] X. Ma, P. Sun, H. Ma, H. Tang, C.-Y. Ma, J. Wang, K. Li, X. Dai, Y. Shi, X. Ju, et al. Token-shuffle: Towards high-resolution image generation with autoregressive models. *arXiv preprint arXiv:2504.17789*, 2025.

[49] C. Meng, R. Rombach, R. Gao, D. Kingma, S. Ermon, J. Ho, and T. Salimans. On distillation of guided diffusion models. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 14297–14306, 2023.

[50] Y. Niu, M. Ning, M. Zheng, B. Lin, P. Jin, J. Liao, K. Ning, B. Zhu, and L. Yuan. Wise: A world knowledge-informed semantic evaluation for text-to-image generation. *arXiv preprint arXiv:2503.07265*, 2025.

[51] D. A. Oliveira and D. M. de Matos. Storyreasoning dataset: Using chain-of-thought for scene understanding and grounded story generation. *arXiv preprint arXiv:2505.10292*, 2025.

[52] OpenAI. Introducing gpt-4.1 in the api. *OpenAI Blog*, 2025. URL <https://openai.com/index/gpt-4-1>.

[53] OpenAI. Introducing 4o image generation, 2025. URL <https://openai.com/index/introducing-4o-image-generation>.

[54] X. Pan, S. N. Shukla, A. Singh, Z. Zhao, S. K. Mishra, J. Wang, Z. Xu, J. Chen, K. Li, F. Juefei-Xu, J. Hou, and S. Xie. Transfer between modalities with metaqueries. *arXiv preprint arXiv:2504.06256*, 2025.

[55] Y. Peng, Y. Cui, H. Tang, Z. Qi, R. Dong, J. Bai, C. Han, Z. Ge, X. Zhang, and S.-T. Xia. Dreambench++: A human-aligned benchmark for personalized image generation. *arXiv preprint arXiv:2406.16855*, 2024.

[56] D. Podell, Z. English, K. Lacey, A. Blattmann, T. Dockhorn, J. Müller, J. Penna, and R. Rombach. Sdxl: Improving latent diffusion models for high-resolution image synthesis. In *International Conference on Learning Representations (ICLR)*, 2024.

[57] Q. Qin, L. Zhuo, Y. Xin, R. Du, Z. Li, B. Fu, Y. Lu, J. Yuan, X. Li, D. Liu, et al. Lumina-image 2.0: A unified and efficient image generative framework. *arXiv preprint arXiv:2503.21758*, 2025.

[58] A. Radford, K. Narasimhan, T. Salimans, I. Sutskever, et al. Improving language understanding by generative pre-training. *San Francisco, CA, USA*, 2018.

[59] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever, et al. Language models are unsupervised multitask learners. *OpenAI blog*, 2019.

[60] R. Rafailov, A. Sharma, E. Mitchell, C. D. Manning, S. Ermon, and C. Finn. Direct preference optimization: Your language model is secretly a reward model. *Advances in neural information processing systems (NeurIPS)*, 2023.

[61] R. Rafailov, A. Sharma, E. Mitchell, S. Ermon, C. D. Manning, and C. Finn. Direct preference optimization: Your language model is secretly a reward model. *arXiv preprint arXiv:2305.18290*, 2024.

[62] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022.

[63] Y. Shi, P. Wang, and W. Huang. Seededit: Align image re-generation to image editing. *arXiv preprint arXiv:2411.06686*, 2024.

[64] Stability-AI. stable-diffusion-3.5-large, 2024. URL <https://github.com/Stability-AI/sd3.5>.

[65] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu. Roformer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 2024.

[66] P. Sun, Y. Jiang, S. Chen, S. Zhang, B. Peng, P. Luo, and Z. Yuan. Autoregressive model beats diffusion: Llama for scalable image generation. *arXiv preprint arXiv:2406.06525*, 2024.

[67] Q. Sun, Q. Yu, Y. Cui, F. Zhang, X. Zhang, Y. Wang, H. Gao, J. Liu, T. Huang, and X. Wang. Emu: Generative pretraining in multimodality. In *International Conference on Learning Representations (ICLR)*, 2023.

[68] Q. Sun, Y. Cui, X. Zhang, F. Zhang, Q. Yu, Y. Wang, Y. Rao, J. Liu, T. Huang, and X. Wang. Generative multimodal models are in-context learners. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[69] Y. Sun, H. Bao, W. Wang, Z. Peng, L. Dong, S. Huang, J. Wang, and F. Wei. Multimodal latent language modeling with next-token diffusion. *arXiv preprint arXiv:2412.08635*, 2024.

[70] K. K. team. Kolors2.0, 2025. URL <https://app.klingai.com/cn>.

[71] R. team. Recraft v3, 2024. URL <https://www.recraft.ai/blog/recraft-introduces-a-revolutionary-ai-model-that-thinks-in-design-language>.

[72] K. Tian, Y. Jiang, Z. Yuan, B. Peng, and L. Wang. Visual autoregressive modeling: Scalable image generation via next-scale prediction. *Advances in neural information processing systems (NeurIPS)*, 2024.

[73] S. Tong, D. Fan, J. Zhu, Y. Xiong, X. Chen, K. Sinha, M. Rabbat, Y. LeCun, S. Xie, and Z. Liu. Metamorph: Multimodal understanding and generation via instruction tuning. *arXiv preprint arXiv:2412.14164*, 2024.

[74] M. Tschannen, A. S. Pinto, and A. Kolesnikov. Jetformer: An autoregressive generative model of raw images and text. *arXiv preprint arXiv:2411.19722*, 2024.

[75] M. Tschannen, C. Eastwood, and F. Mentzer. Givt: Generative infinite-vocabulary transformers. In *European Conference on Computer Vision (ECCV)*, 2025.

[76] B. Wallace, M. Dang, R. Rafailov, L. Zhou, A. Lou, S. Purushwalkam, S. Ermon, C. Xiong, S. Joty, and N. Naik. Diffusion model alignment using direct preference optimization. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[77] B. Wang, B. Wang, C. Wan, G. Huang, H. Hu, H. Jia, H. Nie, M. Li, N. Chen, S. Chen, et al. Step-3 is large yet affordable: Model-system co-design for cost-effective decoding. *arXiv preprint arXiv:2507.19427*, 2025.

[78] B. Wang, Z. Yue, F. Zhang, S. Chen, L. Bi, J. Zhang, X. Song, K. Y. Chan, J. Pan, W. Wu, et al. Selftok: Discrete visual tokens of autoregression, by diffusion, and for reasoning. *arXiv preprint arXiv:2505.07538*, 2025.

[79] J. Wang, Z. Tian, X. Wang, X. Zhang, W. Huang, Z. Wu, and Y.-G. Jiang. Simplear: Pushing the frontier of autoregressive visual generation through pretraining, sft, and rl. *arXiv preprint arXiv:2504.11455*, 2025.

[80] P. Wang, S. Bai, S. Tan, S. Wang, Z. Fan, J. Bai, K. Chen, X. Liu, J. Wang, W. Ge, Y. Fan, K. Dang, M. Du, X. Ren, R. Men, D. Liu, C. Zhou, J. Zhou, and J. Lin. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. *arXiv preprint arXiv:2409.12191*, 2024.

[81] X. Wang, X. Zhang, Z. Luo, Q. Sun, Y. Cui, J. Wang, F. Zhang, Y. Wang, Z. Li, Q. Yu, et al. Emu3: Next-token prediction is all you need. *arXiv preprint arxiv:2409.18869*, 2024.

[82] Y. Wang, S. Yang, B. Zhao, L. Zhang, Q. Liu, Y. Zhou, and C. Xie. Gpt-image-edit-1.5 m: A million-scale, gpt-generated image dataset. *arXiv preprint arXiv:2507.21033*, 2025.

[83] J. Wei, X. Wang, D. Schuurmans, M. Bosma, F. Xia, E. Chi, Q. V. Le, D. Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. *Advances in neural information processing systems (NeurIPS)*, 2022.

[84] C. Wu, J. Li, J. Zhou, J. Lin, K. Gao, K. Yan, S.-m. Yin, S. Bai, X. Xu, Y. Chen, et al. Qwen-image technical report. *arXiv preprint arXiv:2508.02324*, 2025.

[85] C. Wu, P. Zheng, R. Yan, S. Xiao, X. Luo, Y. Wang, W. Li, X. Jiang, Y. Liu, J. Zhou, et al. Omnigen2: Exploration to advanced multimodal generation. *arXiv preprint arXiv:2506.18871*, 2025.

[86] Y. Wu, Z. Zhang, J. Chen, H. Tang, D. Li, Y. Fang, L. Zhu, E. Xie, H. Yin, L. Yi, et al. Vila-u: a unified foundation model integrating visual understanding and generation. *arXiv preprint arXiv:2409.04429*, 2024.

[87] S. Xiao, Y. Wang, J. Zhou, H. Yuan, X. Xing, R. Yan, C. Li, S. Wang, T. Huang, and Z. Liu. Omnigen: Unified image generation. *arXiv preprint arXiv:2409.11340*, 2024.

[88] E. Xie, J. Chen, Y. Zhao, J. Yu, L. Zhu, C. Wu, Y. Lin, Z. Zhang, M. Li, J. Chen, et al. Sana 1.5: Efficient scaling of training-time and inference-time compute in linear diffusion transformer. *arXiv preprint arXiv:2501.18427*, 2025.

[89] J. Xie, W. Mao, Z. Bai, D. J. Zhang, W. Wang, K. Q. Lin, Y. Gu, Z. Chen, Z. Yang, and M. Z. Shou. Show-o: One single transformer to unify multimodal understanding and generation. *arXiv preprint arxiv:2408.12528*, 2024.

[90] J. Xie, Z. Yang, and M. Z. Shou. Show-o2: Improved native unified multimodal models. *arXiv preprint arXiv:2506.15564*, 2025.

[91] J. Xu, X. Liu, Y. Wu, Y. Tong, Q. Li, M. Ding, J. Tang, and Y. Dong. Imagereward: Learning and evaluating human preferences for text-to-image generation. *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[92] A. Yang, B. Yang, B. Zhang, B. Hui, B. Zheng, B. Yu, C. Li, D. Liu, F. Huang, H. Wei, H. Lin, J. Yang, J. Tu, J. Zhang, J. Yang, J. Yang, J. Zhou, J. Lin, K. Dang, K. Lu, K. Bao, K. Yang, L. Yu, M. Li, M. Xue, P. Zhang, Q. Zhu, R. Men, R. Lin, T. Li, T. Xia, X. Ren, X. Ren, Y. Fan, Y. Su, Y. Zhang, Y. Wan, Y. Liu, Z. Cui, Z. Zhang, and Z. Qiu. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

[93] J. Yang, T. Li, L. Fan, Y. Tian, and Y. Wang. Latent denoising makes good visual tokenizers. *arXiv preprint arXiv:2507.15856*, 2025.

[94] J. Yao, B. Yang, and X. Wang. Reconstruction vs. generation: Taming optimization dilemma in latent diffusion models. In *Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)*, 2025.

[95] Y. Ye, X. He, Z. Li, B. Lin, S. Yuan, Z. Yan, B. Hou, and L. Yuan. Imgedit: A unified image editing dataset and benchmark. *arXiv preprint arXiv:2505.20275*, 2025.

[96] J. Yu, Y. Xu, J. Y. Koh, T. Luong, G. Baid, Z. Wang, V. Vasudevan, A. Ku, Y. Yang, B. K. Ayan, B. Hutchinson, W. Han, Z. Parekh, X. Li, H. Zhang, J. Baldridge, and Y. Wu. Scaling autoregressive models for content-rich text-to-image generation. In *TMLR*, 2022.

[97] L. Yu, J. Lezama, N. B. Gundavarapu, L. Versari, K. Sohn, D. Minnen, Y. Cheng, V. Birodkar, A. Gupta, X. Gu, et al. Language model beats diffusion–tokenizer is key to visual generation. *arXiv preprint arXiv:2310.05737*, 2023.

[98] Q. Yu, W. Chow, Z. Yue, K. Pan, Y. Wu, X. Wan, J. Li, S. Tang, H. Zhang, and Y. Zhuang. Anyedit: Mastering unified high-quality image editing for any idea. *arXiv preprint arXiv:2411.15738*, 2024.

[99] Q. Yu, M. Weber, X. Deng, X. Shen, D. Cremers, and L.-C. Chen. An image is worth 32 tokens for reconstruction and generation. *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[100] T. Z.ai. Cogview4, 2025. URL <https://github.com/THUDM/CogView4>.

[101] K. Zhang, L. Mo, W. Chen, H. Sun, and Y. Su. Magicbrush: A manually annotated dataset for instruction-guided image editing. In *Advances in neural information processing systems (NeurIPS)*, 2023.

[102] L. Zhang, A. Rao, and M. Agrawala. Adding conditional control to text-to-image diffusion models. In *Proceedings of the IEEE/CVF international conference on computer vision (ICCV)*, 2023.

[103] W. Zhang, H. Zhang, X. Li, J. Sun, Y. Shen, W. Lu, D. Zhao, Y. Zhuang, and L. Bing. years in class: A multimodal textbook for vision-language pretraining. *arXiv preprint arXiv:2501.00958*, 2025.

[104] C. Zheng, T.-L. Vuong, J. Cai, and D. Phung. Movq: Modulating quantized vectors for high-fidelity image generation. *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

[105] C. Zhou, L. Yu, A. Babu, K. Tirumala, M. Yasunaga, L. Shamis, J. Kahn, X. Ma, L. Zettlemoyer, and O. Levy. Transfusion: Predict the next token and diffuse images with one multi-modal model. *International Conference on Learning Representations (ICLR)*, 2025.

[^1]: <https://platform.stepfun.com/docs/llm/vision>
