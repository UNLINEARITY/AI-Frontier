---
id: qwen:qwen-image-2-0
title: Qwen-Image-2.0 Technical Report
source_url: https://arxiv.org/abs/2605.10730v1
source_sha256: bd8d717994f6aafe8d566046f3712b3c2176c4d6667a19838cf7b084bd66aca6
arxiv_id: 2605.10730
arxiv_version: v1
arxiv_eprint_sha256: e6d9738b9df930db6ebb9544e0816ae78c3717d1cb616d98f14a745bf10a8221
arxiv_main_tex: colm2024_conference.tex
---
# Qwen-Image-2.0 Technical Report

**Qwen Team**

**Abstract**

We present **Qwen-Image-2.0**, an omni-capable image generation foundation model that unifies high-fidelity image generation and precise image editing within a single integrated framework. While current image generation foundation models excel at high-quality aesthetic generation and text rendering, they still face significant challenges in practical creative workflows, including ultra-long text rendering, complex multilingual typography, high-resolution photorealism, robust instruction following, and efficient deployment. These limitations are particularly pronounced in text-rich and compositionally complex scenarios, where visual fidelity must be jointly maintained with semantic accuracy, typographic correctness, and layout coherence. More fundamentally, few existing systems can deliver all these capabilities for both image generation and image editing simultaneously within a single unified model without pipeline switching. To address these challenges, Qwen-Image-2.0 couples Qwen3-VL as the condition encoder with a Multimodal Diffusion Transformer for joint condition-target modeling, supported by comprehensive data curation and a customized multi-stage training pipeline. This design enables the model to leverage strong multimodal understanding while preserving the generative flexibility required for diverse creation and editing tasks. Specifically, Qwen-Image-2.0 enables ultra-long text rendering with instructions of up to 1K tokens, allowing direct generation of professional text-rich visual content such as slides, posters, infographics, and comics. It also substantially improves multilingual text rendering across diverse languages, with higher character fidelity and support for more complex and visually appealing typography. Beyond text-centric scenarios, the model advances high-resolution photorealistic image generation, producing richer local details, more realistic textures and materials, and more coherent lighting and shading. In addition, Qwen-Image-2.0 yields more stable quality across diverse artistic styles and follows complex prompts more faithfully, reducing concept omission, compositional failure, and hallucinated content. Extensive human evaluations show that Qwen-Image-2.0 delivers substantial improvements over previous Qwen-Image series models in both image generation and editing, demonstrating clear advances in overall visual quality, editing capability, and practical usability. We believe Qwen-Image-2.0 marks a meaningful step toward more general, reliable, and practical image generation foundation models, laying the groundwork for a unified generative backbone across contemporary visual creation, editing, and multimodal downstream applications.

Figure 1: Qwen-Image-2.0 shows significant improvements across core dimensions, including photorealism and portrait generation, in LMArena (accessed April 22, 2026).

Figure 2: Photo-realistic image generation showcase with Qwen-Image-2.0.

Figure 3: Complex text rendering showcase with Qwen-Image-2.0.

Figure 4: Image editing showcase with Qwen-Image-2.0.

# 1 Introduction

Image generation has progressed substantially, driven by the rapid advances in the research of multimodal foundation models \[13, 5, 9\]. Diffusion and flow-based generative models \[24, 42, 33, 32\], Transformer-based visual generation architectures \[51, 23, 15, 27, 58, 11\], and their advanced variants \[39, 12, 16, 37\] that combine the generative capacity of diffusion processes with the scalability of Transformer backbones have collectively established a powerful foundation for high-fidelity visual synthesis. The field has evolved from early latent diffusion models \[42, 40\] through diffusion Transformers \[16, 18, 17, 30, 31\], and more recent frameworks \[54, 50, 3, 26, 1, 10\] have adopted vision-language foundation models as conditional encoders, whose stronger semantic grounding and multimodal world knowledge enable more precise instruction following and text-image alignment. Meanwhile, commercial systems \[19, 21, 46, 45, 22, 38\] have further pushed the frontier of generation quality and user experience. Together, these efforts have advanced the field to a point where high-fidelity image synthesis, visual text rendering, and instruction-based editing are becoming increasingly viable for real-world deployment.

Despite these progress, several bottlenecks persist when these models are deployed in real-world creative workflows. First, Ultra-long text rendering remains fragile: as the number of rendered characters grows, current models exhibit escalating glyph distortion, character omission, and layout collapse, limiting their utility for text-dense applications such as slides, infographics, and posters. Second, multilingual typography is underdeveloped; most systems are trained predominantly on English or Chinese glyphs and struggle to produce accurate characters, consistent spacing, or correct reading order for other scripts. At higher resolutions, photorealistic generation also deteriorates—models often introduce repeated textures, incoherent lighting, and loss of fine-grained detail at 2K resolution and above, even when they can nominally produce large-canvas outputs. For complex instruction following, prompts involving multiple entities, spatial constraints, or compositional logic frequently lead to concept omission or visual hallucination, revealing gaps in semantic understanding. Moreover, the computational cost of current architectures poses a significant efficiency bottleneck that constrains deployment in latency-sensitive and resource-limited settings.

Beyond these individual limitations, a more fundamental challenge lies in unifying these capabilities within a single model. Existing systems typically excel along one axis—producing either photorealistic imagery or accurate text rendering, supporting either text-to-image generation or image editing, but rarely deliver all capabilities simultaneously without resorting to separate pipelines or incurring notable quality trade-offs. Bridging deep multimodal understanding with high-fidelity generation for unifying text-to-image generation and image editing under a single, efficient architecture remains an open problem.

To address these challenges, we present **Qwen-Image-2.0**, an image generation foundation model that unifies text-to-image generation and image editing within a single framework. Qwen-Image-2.0 is grounded in a comprehensive data infrastructure built around a fine-grained captioning framework tailored to different task types and image characteristics. A multi-stage, multi-resolution data pipeline progressively incorporates filtered corpora, editing pairs, synthetic data, and curated high-resolution samples, while an automated data flywheel leverages evaluation signals and user feedback to identify failure modes and drive iterative refinement.

Architecturally, the model couples a Qwen3-VL encoder \[9\] with a Multimodal Diffusion Transformer (MMDiT, \[16\]) backbone. To enable native high-resolution generation, we introduce a high-compression Variational Autoencoder (VAE, \[28\]) with a 16$\times$ spatial downsampling ratio, incorporating residual autoencoding, enlarged latent channels, and a semantic alignment loss to balance compression efficiency, reconstruction fidelity, and latent diffusability. The MMDiT jointly models text and image tokens with MSRoPE \[54\] for cross-modal positional encoding, while using RMSNorm QK normalization, bias-free modulation, and SwiGLU activations to stabilize joint text-image training.

To bring these components together, we adopt a progressive multi-stage training recipe spanning large-scale pretraining, continual pretraining, supervised fine-tuning, and Reinforcement Learning from Human Feedback (RLHF). A resolution curriculum gradually scales from lower to higher resolutions, stabilizing optimization while improving detail fidelity and high-resolution coherence. For preference alignment, the RLHF stage uses task-specific reward models for aesthetics, text-image alignment, portrait quality, instruction following, and visual consistency, then optimizes the generation policy with a diffusion RL framework built on Group Relative Policy Optimization (GRPO, \[35, 60\]).

Together, these design choices yield a model that addresses the aforementioned bottlenecks in a unified architecture. The main contributions of Qwen-Image-2.0 are summarized as follows:

- **Professional-grade text rendering with long-context support.** Qwen-Image-2.0 supports prompts of up to 1K tokens and can directly produce text-dense visual outputs such as slides, posters, and infographics, with substantially improved glyph fidelity over prior systems.

- **Broad multilingual rendering.** The model can handle a wide range of languages, with higher character accuracy and support for more beautiful and complex typography.

- **High-resolution photorealistic generation.** With native 2K-resolution support, Qwen-Image-2.0 produces finer texture detail, more coherent lighting, and more realistic materials across portraits, natural scenes, and architectural imagery.

- **Robust artistic expression across styles.** The model maintains robust quality under diverse aesthetic settings, effectively reducing quality fluctuation across artistic styles.

- **More precise instruction following.** Qwen-Image-2.0 demonstrates stronger semantic understanding for complex and composition-heavy prompts.

- **Unified generation and editing.** A single model supports both text-to-image generation and instruction-based image editing under a unified architecture and training paradigm.

- **Improved inference efficiency.** Through joint optimization of architecture and training strategy, Qwen-Image-2.0 achieves faster inference while preserving visual quality, making it well suited for interactive creative workflows.

# 2 Data

## 2.1 Data Collection

![](images/449718bfe090ef8d09516a9fc1392f87e978adb228932461c4ad5252a48b2a22.webp)

Figure 5: Qwen-Image-2.0 data distribution across image categories.

We build a large-scale and diverse data pipeline to support unified training for both text-to-image generation and instruction-based image editing. Our data construction is guided by three principles: broad domain coverage, strong instruction quality, and reliable source-target consistency.

For Text-to-Image (T2I) generation, we collect image–text pairs spanning realistic photography, graphic design, artistic content, and synthetic imagery. The realistic subset covers common visual domains, including portraits, landscapes, objects, and other common visual domains, while preserving long-tail concepts and diverse scene compositions. Beyond natural images, we incorporate style-rich and layout-sensitive content, such as slides, posters, and rendered assets, to improve controllability over aesthetics, composition, and visual intent.

For image editing (TI2I), we curate and composite instruction-conditioned data in both single-image and multi-image settings. The single-image subset includes attribute modification, background replacement, style transfer, text editing, restoration, and structure-aware manipulation. The multi-image subset focuses on reference-based generation and editing, subject consistency, style transfer across images, and compositional merging. This coverage enables the model to learn a broad range of edit behaviors, from simple appearance changes to more complex transformations requiring semantic and spatial reasoning.

## 2.2 Data Annotation

To achieve comprehensive and detailed image descriptions across diverse and complex scenarios, we construct a fine-grained captioning framework tailored to different task types and image characteristics. Specifically, we design dedicated captioning schemes for General captions, Text captions, Knowledge captions, and Structured captions.

#### General captions

General captions are designed for images of arbitrary resolution and complexity, aiming to provide comprehensive and detailed natural language descriptions of visual content. This type covers not only the main objects, scene context, and spatial relationships in the image, but also textual content and its semantics whenever present. In addition, this type supports multilingual generation and varying caption lengths.

#### Text captions

For images containing dense text or abstract symbols, we develop multiple prompting templates to specifically caption complex text-centric visual materials, such as presentation slides, comics, posters, educational materials, etc. Compared with general captions, this type place greater emphasis on accurately extracting dense textual content, layout structure, visual symbols, and their semantic relations. As a result, this type is better suited for scenarios involving text-rich, structurally complex, and semantically organized images.

#### Knowledge captions

Knowledge captions enrich the caption by injecting image-related background information, contextual cues, or auxiliary conditions in the form of conditions. This purpose is to enhance the model’s ability to capture image semantics together with relevant world knowledge. Unlike captions that focus only on explicitly visible content, this type incorporates supplementary information associated with the image, helping the model build richer semantic connections and world knowledge.

#### Structured captions

For images with complex relationships and numerous elements, such as relation graphs, flowcharts, and diagrams, natural language descriptions alone are often insufficient to fully and clearly represent the objects and their interactions. To address this issue, we adopt structured captions to explicitly model entities, attributes, and relations in the image. This type enables more accurate characterization of complex visual structures and facilitates the learning of hierarchical relations, topological dependencies, and semantic interactions among visual elements.

## 2.3 Multi-Stage Training Data Strategy

![](images/f7953db66c215e7f4a13d716d9bded2c1260280191ccd16e79b15c74f1db6245.webp)

Figure 6: Overview of the Qwen-Image-2.0 data pipeline.

To ensure high-quality and well-curated training data throughout the iterative development of our visual generation model. Based on Qwen-Image \[54\], we designed a multi-stage filtering pipeline consisting of six sequential stages, as illustrated in Figure 6. These filtering stages are applied progressively throughout the training process, with data distributions continuously refined over time.

#### Stage 1: 256P T2I pre-training

In the first stage, the raw T2I data undergoes a comprehensive set of eight sequential filters to establish a clean foundation for training. Since this stage targets training data at a 256$\times$ 256 resolution, we first apply a **Broken Files Filter** to remove corrupted or unreadable samples, followed by a **Resolution Filter** to discard images that cannot satisfy the required 256×256 resolution standard. A **Deduplication Filter** is then applied to eliminate redundant samples. Subsequently, a **NSFW Filter** removes inappropriate content, and a **Rotation Filter** corrects or discards images with improper orientations. An **Entropy Filter** is used to filter out images with abnormally low or high information content, and a **CLIP Filter** ensures strong image-text alignment by removing pairs with low similarity scores. Finally, a **Token Length Filter** removes samples whose text descriptions exceed the acceptable token length range.

#### Stage 2: 256P T2I & TI2I pre-training

Building upon the filtered 256p T2I data from Stage 1, Stage 2 introduces Edit Data to support text-guided image editing tasks. The filtered T2I data and TI2I data are combined and used directly for Stage 2 training. At this stage, all training is conducted at 256p resolution, enabling the model to learn both text-to-image generation and text-guided image editing under a unified low-resolution pre-training setting.

#### Stage 3: 512P T2I & TI2I pre-training

Stage 3 scales the training resolution from 256p to 512p. In addition to the data carried over from Stage 2, Synthetic Data is introduced to enrich the training distribution and improve data diversity at the higher 512p resolution. The combined dataset, consisting of filtered T2I data, Edit Data, and Synthetic Data, is then used for Stage 3 training, allowing the model to further improve its generation and editing capabilities at 512p.

#### Stage 4: 512P/1024P T2I & TI2I pre-training

Stage 4 further extends pre-training to a mixed-resolution setting covering both 512p and 1024p data. To support training at 1024p resolution, additional filtering steps are applied to ensure that the selected samples are suitable for high-resolution learning. Specifically, a **Resolution Filter** is used to retain images with sufficient spatial resolution, an **Image Quality Filter** removes low-fidelity images, an **Image Aesthetic Filter** selects visually appealing samples, and a **Compression Quality Filter** discards heavily compressed or artifact-laden images. The resulting high-quality 512p/1024p dataset is used for Stage 4 training.

#### Stage 5: Multi-Resolution T2I & TI2I pre-training

Stage 5 expands the training regime to a broader multi-resolution setting, covering 512p, 1024p, and 2048p resolutions. To support the newly introduced 2048p training data, a dedicated **Resolution Filter** is applied to select images that satisfy the stricter 2048p resolution requirement. This stage enables the model to learn from data across multiple scales and further strengthens its ability to generate and edit high-resolution images.

#### Stage 6: Supervised fine-tuning

The final stage performs supervised fine-tuning (SFT) to better align the model with high-quality human preferences. Unlike the preceding pre-training stages, which progressively expand the resolution range from 256p to 2048p, Stage 6 focuses on refining the data distribution and sample quality across the target high-resolution settings. A **Distribution Filter** is applied to remove low-quality or imbalanced samples by reusing the filtering operators from previous stages with stricter thresholds. The refined data is then used for SFT, producing the final fine-tuned model optimized for high-resolution, high-fidelity visual generation and editing.

## 2.4 Closed-loop Data Flywheel System

![](images/185dbaf054dd00222f327baf8361d21d35d1c4e7ee9b70de3890ef4a5500fbd3.webp)

Figure 7: An error-attribution-driven closed-loop data flywheel for multi-track targeted optimization.

To continuously optimize the image generation and editing models and achieve iterative capability enhancement, we design and introduce a highly automated **Data Flywheel System**. As illustrated in Figure 7, this system comprises a closed loop consisting of three core stages:

- **Stage 1: Multi-source signal collection.** The flywheel begins with a comprehensive assessment of the model’s current capabilities and failure modes. The system automatically collects feedback signals through standardized model evaluation, targeted bad-case mining, and user feedback from diverse sources, including both real-world online interactions and internally self-evaluated cases generated during the training process. Together, these signals establish a robust data foundation for subsequent model optimization.

- **Stage 2: Case routing & targeted optimization.** The collected failure cases are not processed in a uniform manner. Instead, they are automatically routed to three distinct optimization tracks according to an error attribution mechanism:

  - **RL track.** For alignment or policy-related issues caused by insufficient reinforcement learning, the system assigns the corresponding cases to the RL track and addresses them through automated reward policy adjustment.

  - **Pre-training track.** If a failure is attributed to missing knowledge, *i.e.*, the model has not been sufficiently exposed to similar data during pre-training, the case is routed to the pre-training-oriented data compensation track. In this track, the system automatically invokes a vector retrieval engine with two objectives: first, to diagnose whether the failure is caused by the scarcity of specific data categories; and second, to retrieve and generalize diverse text prompts for image generation, as well as comprehensive instruction-image pairs for image editing, including editing prompts and their corresponding base images. Through automated data augmentation and the only manual intervention in the pipeline, namely necessary human review & filtering, a curated dataset is constructed to bridge the identified knowledge gap.

  - **Prompt engineering track.** When the model already possesses the required capability but fails due to inaccurate instruction understanding or suboptimal prompt formulation, the case is assigned to the prompt engineering track, where the system automatically refines the input through an optimized prompt enhancer.

- **Stage 3: Model update & closed loop.** After aggregating the strategies, new datasets, and parameter updates from the above tracks, the system automatically initiates the next training round. The resulting checkpoint is then fed back to Stage 1 for evaluation and deployment. This iterative process of “failure discovery, targeted remediation, and model update” forms a self-reinforcing optimization loop.

In summary, this data flywheel system provides a highly automated closed-loop framework for continuous model evolution. By limiting manual intervention to critical data filtering, it substantially reduces engineering overhead while preserving data reliability. Moreover, its error attribution mechanism enables targeted and resource-efficient optimization, while the vector retrieval engine continuously enriches the diversity of training data, thereby improving the model’s generalization ability and robustness in complex generation and editing scenarios.

# 3 Architecture

![](images/31176f00ae699cd12ce0ed2e28fb5c7831f593ed7f5260eed7629cc3e28031ba.webp)

Figure 8: Overview of the Qwen-Image-2.0 architecture. The model adopts a MMDiT architecture, with input representations provided by a frozen Qwen3-VL and a VAE encoder. It uses RMSNorm [59] for QK-Norm, while all other normalization layers use LayerNorm. The unified stream, comprising both text and image modalities, employs the joint positional calculation with MSRoPE encoding introduced in Qwen-Image [54]. SwiGLU is adopted as the non-linear activation function in the MLP layers to improve expressivity and enhance training stability.

As shown in Figure 8, the Qwen-Image-2.0 architecture comprises three core, tightly coupled functional components that work in concert to enable high-fidelity, controllable, and efficient T2I generation. The first is a Multimodal Large Language Model (**MLLM**), instantiated as Qwen3-VL \[9\] in our implementation, which serves as the condition encoder and extracts semantic features from user inputs. The second is a **VAE**, which encodes images into latent representations and decodes generated latents back into the image space. The third is a **MMDiT**, which performs the core denoising process in the latent space conditioned on the multimodal representations.

## 3.1 Variational AutoEncoder

High-compression VAEs are crucial for native high-resolution image synthesis, as they substantially reduce diffusion training costs by projecting images into compact latent representations. Whereas existing open-source VAEs \[52, 29, 54\] typically adopt an 8$\times$ compression ratio, we employ a 16$\times$ ratio to further accelerate DiT training.

However, high-compression VAEs inevitably confront a three-way trade-off among compression ratio, reconstruction fidelity, and diffusability (*i.e.*, the ease with which the latent space can be modeled by diffusion). On the one hand, aggressive compression introduces severe information bottlenecks, thereby compromising reconstruction quality. On the other hand, preserving information by increasing the number of latent channels yields high-dimensional latent manifolds that are difficult to diffuse, resulting in slower convergence and degraded generation quality.

To mitigate the reconstruction bottleneck, we adopt a residual autoencoder architecture \[2\], which incorporates non-parametric shortcut connections to better preserve fine-grained spatial details. In addition, we increase the latent dimensionality to 64 channels. This $f16c64$ configuration preserves the same total channel bottleneck as the standard $f8c16$ baseline, enabling high-fidelity reconstruction under a higher compression ratio. To further improve reconstruction quality in text-dense scenarios, we train the model on a large-scale internal corpus of text-rich images. The corpus includes real-world documents (*e.g.*, PDFs, presentation slides, and posters) as well as synthetic paragraphs, covering both alphabetic scripts such as English and logographic scripts such as Chinese.

To enhance latent-space diffusability, we follow VA-VAE \[6\] and introduce a semantic alignment loss in addition to conventional reconstruction objectives. Specifically, we align the learned latent space with semantic representations over a broad image collection spanning diverse domains, aspect ratios, and resolutions. The VAE is optimized with reconstruction, perceptual, and semantic alignment losses. During optimization, we make two key observations. First, dynamic semantic alignment is highly effective: imposing strong semantic alignment constraints in early training is essential for establishing a diffusable latent space, while gradually relaxing this constraint later enables a better balance between reconstruction fidelity and diffusability. Second, adversarial loss is largely redundant in large-scale VAE training, consistent with recent findings \[54\]. We therefore remove the adversarial objective to improve training stability.

#### VAE reconstruction performance

We quantitatively compare Qwen-Image-2.0-VAE with state-of-the-art image tokenizers using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM) as reconstruction metrics. Following prior work, we evaluate general-domain reconstruction on the ImageNet-1k \[14\] validation set at 256$\times$256 resolution. To assess fidelity on small and dense text, we further report results on an in-house text-rich corpus \[54\] comprising diverse text sources and languages. As shown in Table 1, Qwen-Image 2.0-VAE achieves state-of-the-art performance across all metrics under a 16$\times$ compression ratio.

| **Model** | **Setting** | **\# Params (M)** | **Imagenet_256x256** | **Text_256x256** |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4 (lr)5-6 (lr)7-8 |  | Enc | Dec | PSNR | SSIM | PSNR | SSIM |
| SD-3.5 \[16\] | f8c16 | 34 | 50 | 31.22 | 0.8839 | 29.93 | 0.9658 |
| Cosmos-CI8x8 \[7\] | f8c16 | 31 | 46 | 32.23 | 0.9010 | 30.62 | 0.9664 |
| Wan2.1 \[52\] | f8c16 | 54 | 73 | 31.29 | 0.8870 | 26.77 | 0.9386 |
| HunyuanVideo \[29\] | f8c16 | 100 | 146 | 33.21 | 0.9143 | 32.83 | 0.9773 |
| FLUX.1-dev \[18\] | f8c16 | 34 | 50 | 32.84 | 0.9155 | 32.65 | 0.9792 |
| **Qwen-Image** \[54\] | f8c16 | 54 | 73 | **33.42** | **0.9159** | **36.63** | **0.9839** |
| HunyuanImage-3.0 \[1\] | f16c32 | 389 | 871 | 31.08 | 0.8655 | 29.23 | 0.9521 |
| Wan2.2 \[52\] | f16c48 | 150 | 555 | 31.30 | 0.8784 | 28.19 | 0.9508 |
| Stepvideo-T2V \[4\] | f16c64 | 110 | 389 | 31.54 | 0.8973 | 29.62 | 0.9641 |
| **Qwen-Image-2.0** | f16c64 | 79 | 259 | **33.42** | **0.9225** | **32.81** | **0.9795** |

Table 1: Quantitative evaluation results of VAEs under different settings.

## 3.2 Multi-modal Diffusion Transformer

Figure 8 illustrates the overall architecture of Qwen-Image-2.0, a unified framework for T2I and TI2I generation that naturally supports interleaved multi-image inputs. To jointly and efficiently model textual and visual modalities, it adopts a MMDiT \[16\] architecture, where text and image tokens are processed within a shared transformer backbone.

Specifically, given visual inputs $\bm{x}$ and textual inputs $\bm{y}$, Qwen3-VL \[9\] first encodes them into modality-aware representations $\bm{h}_{\bm{x}}$ and $\bm{h}_{\bm{y}}$, respectively. The visual representation $\bm{h}_{\bm{x}}$ is then replaced by the latent representation extracted by the variational autoencoder, denoted as $\mathcal{E}_{\bm{x}}$. The resulting multimodal sequence is constructed by concatenation: $$\begin{equation}
    \bm{h} = \mathrm{Concat}\left(\mathcal{E}_{\bm{x}}, h_{\bm{y}}\right),
\end{equation}$$ which is subsequently fed into the Qwen-Image-2.0 block. To encode positional information across both textual and visual tokens in a unified manner, we employ MSRoPE \[54\] within the attention module. For the modulation module, we remove the bias term and adopt a purely multiplicative modulation formulation: $$\begin{equation}
    \bm{h}^{\prime} = \alpha \bm{h},
\end{equation}$$ instead of the conventional affine form $\bm{h}^{\prime} = \alpha \bm{h} + \beta$, where $\alpha$ and $\beta$ denote scalar modulation parameters.

In practice, we observe that joint text-image training may induce excessively large activation magnitudes, leading to premature neuron saturation in the model \[49\]. To alleviate this issue, we introduce a SwiGLU module into the Multilayer Perceptron (MLP) layers. Given a latent representation $\bm{x}$, the SwiGLU transformation is formulated as $$\begin{equation}
    \bm{h} = \Phi_{1}\left(\bm{x}\right) \otimes \sigma\left(\Phi_{2}\left(\bm{x}\right)\right),
\end{equation}$$ where $\Phi_{1}(\cdot)$ and $\Phi_{2}(\cdot)$ denote linear projection functions, $\sigma(\cdot)$ is the SiLU activation function, and $\otimes$ represents element-wise multiplication.

## 3.3 Prompt Enhancer

For complex image generation tasks, such as infographics, posters, typographic layouts, multi-panel storyboards, and data visualizations, generation quality depends on both the model’s visual synthesis capacity and the prompt’s specification of layout, object relations, visual hierarchy, and compositional intent. However, real-world user prompts vary substantially in granularity and explicitness, creating a key bottleneck for high-complexity visual creation. To this end, we introduce the Prompt Enhancer (PE), a rewriting module that converts user queries of varying specificity into structured, detail-rich prompts, enabling the downstream generator to better capture the intended visual design across diverse tasks.

#### Data Construction

We construct prompt-enhancement data via a reverse-engineering pipeline that atomically degrades fine-grained annotations into diverse, colloquial user prompts, while recording inverse reasoning traces as training supervision. Given a detailed image annotation $P_{\mathrm{fine}}$, we first use an LLM to classify it into one of four image generation categories: General, Portrait, Text, and Complex Text. This task-aware classification ensures that the subsequent degradation process is semantically grounded and adapted to the characteristics of each prompt type. Based on the predicted category, we sample a set of applicable degradation strategies $\mathcal{S}$ from a predefined strategy pool.

To approximate the long-tail distribution of real-world user inputs, we introduce stochasticity into the degradation process. Specifically, a subset of strategies is sampled from $\mathcal{S}$ according to predefined probability distributions. These strategies include stylistic simplification, colloquialization, and removal or underspecification of visual details such as lighting, texture, layout, and background. Applying them to $P_{\mathrm{fine}}$ produces a degraded prompt $P_{\mathrm{short}}$. By adjusting the sampling proportions, the pipeline generates training examples with varying difficulty, ambiguity, and information density.

This construction naturally yields an inverse reasoning chain, *i.e.*, a Chain-of-thought (CoT) for prompt enhancement. Since each degradation operation $s \in \mathcal{S}$ removes or obscures information from the original annotation, its reverse defines a principled trajectory for prompt recovery and enrichment. The resulting triplet $(P_{\mathrm{short}}, \mathrm{CoT}, P_{\mathrm{fine}})$ allows the model to learn both the enhanced prompt and the underlying intent-expansion process, such as inferring lighting, material, spatial, and stylistic cues from the remaining attributes. This reverse-engineering pipeline is used for T2I generation tasks. For image editing, where the input image already provides rich visual context, we instead use an MLLM to summarize long-form annotations into concise editing prompts, avoiding unnecessary stochastic degradation.

#### PE Training

The PE module is initialized from Qwen3.5-9B \[41\] and trained as a unified prompt enhancement model for both image generation and image editing. The training process consists of two consecutive stages: SFT followed by RL. This two-stage design first equips the model with stable rewriting behavior from curated supervision, and then further aligns the rewritten prompts with downstream image generation quality.

During SFT, the model is trained on the constructed dataset with the standard next-token prediction objective, learning prompt enhancement capabilities for intent preservation, scene enrichment, and compositional organization across both generation and editing scenarios. While generation prompts require richer visual elaboration, editing prompts demand faithful instruction preservation and sensitivity to the existing visual context. Since SFT relies on static textual references and cannot directly optimize downstream image quality, we further introduce an RL stage based on GRPO \[47\]. The PE model generates candidate enhanced prompts, which are fed into a frozen image generator, and is optimized with rewards combining MLLM-based visual consistency, MLLM-based aesthetic quality, and rule-based textual constraints. This end-to-end training encourages rewrites that better align with user intent while improving the visual outcomes of the generated images.

By combining supervised rewriting objectives with generation-aware reinforcement learning, the PE module is grounded in both textual supervision and downstream visual feedback. As a result, it produces enhanced prompts that are more faithful, expressive, and effective for image generation and editing. As illustrated in Figure 9, the PE module consistently improves generation quality, prompt following, and reasoning performance.

![](images/772a838f1b1e8c18dd2f20f2646cb5c684affe3b485167118a1bc07331803baa.webp)

Figure 9: Qualitative comparison of T2I results using the original captions and prompt-enhanced captions.

# 4 Training

## 4.1 Multistage Training

During training, we employ a multistage training strategy comprising three phases: pre-training, continual pre-training, and supervised fine-tuning. Across these stages, we progressively adjust the image resolution, data filtering criteria, and data composition, enabling the model to evolve from learning fundamental semantic representations to modeling fine-grained visual details. The detailed configurations are summarized in Table. 2.

| **Configuration** | **Pre-training** | **Continual Pre-training** | **Supervised Fine-tuning** |
|:---|:--:|:--:|:--:|
| **Training Process** |  |  |  |
| Steps (K) | 700 | 250 | 10 |
| Resolution | 256/512 | 512/1024/2048 | 512/1024/2048 |
| Batch Size (K) | 32/16 | 16/8/4 | 16/8/4 |
| **Data Distribution** |  |  |  |
| Type | T2I/TI2I | T2I/TI2I | T2I/TI2I |
| Ratio | 0.9/0.1 | 0.7/0.3 | 0.7/0.3 |
| **Hyperparameters** |  |  |  |
| Optimizer | Adam | Adam | Adam |
| Weight Decay | 0.001 | 0.001 | 0.001 |
| Grad. Norm Clip | 1.0 | 1.0 | 1.0 |
| Uncond. Dropout | 0.1 | 0.1 | 0.1 |
| Learning Rate | $1\times10^{-4}$ | $2\times10^{-5}$ | $1\times10^{-5}$ |

#### Pre-training

In the pre-training stage, the model primarily learns basic semantic representations. We train the model for 700K steps at relatively low resolutions to improve data throughput. The training data consists of a 9:1 mixture of T2I and TI2I data. The learning rate is set to $1\times10^{-4}$, allowing the model to learn robust and general-purpose visual representations from large-scale image-text data.

#### Continual pre-training

In the continual pre-training stage, the model further improves generation quality and adapts to higher-resolution inputs. The model is trained for 250K steps, while the image resolution is gradually increased to 512–2048 to better capture fine-grained visual details. The data distribution is adjusted to a 7:3 mixture of T2I and TI2I data, strengthening image editing capabilities while maintaining strong text-to-image generation performance. The learning rate is reduced to $2\times10^{-5}$ to ensure stable optimization during this stage.

#### Supervised fine-tuning

In the supervised fine-tuning stage, we focus on improving the aesthetic quality of generated images. The model is trained for approximately 10K steps. To enhance fine-grained visual details while preserving the model’s world knowledge, the learning rate is further reduced to $1\times10^{-5}$. For the training data, we sample from diverse data categories and apply strict filtering together with manual curation to ensure high aesthetic quality.

Figure 10: Qualitative comparison between Qwen-Image-2.0-Base and Qwen-Image-2.0-RL across various T2I and TI2I scenarios. Qwen-Image-2.0-RL further improves the visual quality of Qwen-Image-2.0-Base in diverse scenarios, including portraits, landscapes, posters, and natural scenes.

## 4.2 Reinforcement Learning with Human Feedback

To align Qwen-Image 2.0 more closely with human preferences and to enhance generation quality across both T2I and TI2I tasks, we develop an RLHF pipeline that refines the base diffusion model through multi-dimensional reward signals and a sample-efficient optimization algorithm. This procedure yields consistent improvements in perceptual quality and task-specific controllability.

#### Reward modeling

We construct task-specific composite reward models from distinct human preference annotation datasets, with each model targeting a particular evaluation dimension:

- **Aesthetic reward (for T2I).** Assesses the intrinsic visual quality of generated images, emphasizing compositional balance, realistic illumination, texture fidelity, and overall artistic coherence.

- **Image-text alignment reward (for T2I).** Measures semantic correspondence between the generated image and the input prompt, explicitly penalizing outputs that omit, misinterpret, or contradict user-specified requirements.

- **Portrait reward (for T2I).** Provides a specialized optimization signal for human-subject generation, improving anatomical plausibility, facial proportion accuracy, identity-preserving facial details, and fine-grained skin and hair texture realism.

- **Instruction-following reward (for TI2I).** Evaluates whether user-specified modifications are accurately executed, covering editing operations such as object replacement and style transfer.

- **Visual consistency reward (for TI2I).** Preserves the identity and structural integrity of unmodified regions by enforcing strict consistency in geometric layout, spatial topology, and semantic features between the source and edited images.

All reward models are calibrated to operate on comparable scales, and their weights are dynamically adjusted throughout training to avoid over-optimization toward any single dimension.

#### Training

We optimize the base diffusion model using an adapted GRPO framework \[35, 53, 60\]. A key design consideration in diffusion-based reinforcement learning is whether Classifier-free Guidance (CFG, \[25\]) should be employed during rollout sampling and policy optimization. Existing studies adopt divergent strategies: some methods apply CFG in both rollout and training stages \[35, 53\], whereas others omit it entirely \[60\]. In our RLHF pipeline, we adopt a hybrid strategy: CFG is used during rollout sampling to generate high-quality candidates for reward evaluation, while the unconditional branch is excluded from the policy optimization objective. This design preserves the visual fidelity and structural coherence of sampled images, thereby providing more reliable reward signals, while substantially reducing the computational overhead associated with optimizing the unconditional model. The resulting RL-aligned model is denoted as **Qwen-Image-2.0-RL**. In practice, we further refine the optimization process by dynamically adjusting the prompt distribution across tasks and calibrating the relative weights of individual reward models, leading to improved final visual quality.

#### Results

Qualitative evaluations indicate that the proposed RLHF pipeline produces consistent gains across both T2I generation and image editing tasks. For T2I generation, Qwen-Image-2.0-RL demonstrates notable improvements in texture fidelity and overall image realism. In image editing scenarios, Qwen-Image-2.0-RL likewise enhances texture quality and visual consistency. Figure 10 presents side-by-side comparisons of T2I and editing outputs before and after RL alignment, illustrating the resulting improvements in visual refinement.

## 4.3 Few-step Distillation

We aim to distill our multi-step model into a few-step variant that is more efficient, while preserving visual quality and prompt-following ability. However, due to the architectural complexity of large multimodal models, such distillation remains highly challenging, especially when the goal is to retain the model’s full capabilities across diverse scenarios, such as portrait generation, landscape synthesis, and text rendering, under an extremely limited number of function evaluations (NFEs).

Recent advances in diffusion distillation have explored a broad spectrum of techniques, including trajectory-based optimization \[48, 36, 20\] and distribution-level matching \[43, 44, 34, 55\]. However, most existing studies are confined to class-conditional settings, predominantly on ImageNet \[14\], leaving their efficacy in broader and more practically relevant scenarios, including T2I generation and image editing, largely underexplored. Among advanced diffusion distillation paradigms, we employ Distribution Matching Distillation (DMD; \[57, 56\]), motivated by its strong empirical stability and consistent effectiveness on heterogeneous visual generative architectures (*e.g.*, Stable Diffusion, \[42\]), as well as its demonstrated versatility in diverse generation scenarios.

Concretely, given a conditional few-step student generator $G_{\bm{\theta}}$ parameterized by $\bm{\theta}$, an initial Gaussian noise vector $\bm{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$, and a condition $\bm c\sim p(\bm c)$, we denote the corresponding clean-state prediction as $\bm{x}_{\bm{\theta}} = G_{\bm{\theta}}(\bm{\epsilon}, \bm c).$ Here, $G_{\bm{\theta}}$ is used broadly: $\bm{x}_{\bm{\theta}}$ may be the final clean sample obtained after the full few-step student trajectory, or a clean state directly predicted from an intermediate student state conditioned on $\bm c$. The gradient of the DMD objective $\ell_{\text{DMD}}(\bm{\theta})$ with respect to the student parameters $\bm{\theta}$ is then given by $$\begin{equation}
\nabla_{\bm \theta} \ell_{\text{DMD}}(\bm\theta)
=
\mathbb{E}_{\bm c\sim p(\bm c),\,
\bm{\epsilon}\sim\mathcal{N}(\mathbf{0}, \mathbf{I}),\,
\bm{\xi}\sim\mathcal{N}(\mathbf{0}, \mathbf{I}),\,
t\sim p(t)}
\Big[
\big(
\bm s_{\text{fake}}(\bm{x}_t, t, \bm c)
-
\bm s_{\text{real}}(\bm{x}_t, t, \bm c)
\big)
\nabla_{\bm\theta} \bm{x}_{\bm{\theta}}
\Big],
\end{equation}$$ where $\bm{\xi}$ denotes an independent Gaussian noise vector, $t\in[0,1]$ is the diffusion time sampled from a prescribed distribution $p(t)$ (*e.g.*, a logit-normal distribution), and $\bm{x}_t$ is obtained by linearly interpolating between the conditionally generated clean sample $\bm{x}_{\bm{\theta}}$ and the noise vector $\bm{\xi}$: $$\begin{equation}
\bm{x}_t=(1-t)\bm{x}_{\bm{\theta}}+t\bm{\xi}.
\end{equation}$$ Here, $$\bm s_{\text{fake}}(\bm{x}_t, t, \bm c)
=
\nabla_{\bm{x}_t}\log p_{\text{fake}, t}(\bm{x}_t \mid \bm c)$$ denotes the conditional score function associated with the student-induced distribution at noise level $t$; in practice, this score is estimated by an auxiliary fake score model trained on conditionally generated student samples using a flow-matching objective. Meanwhile, $$\bm s_{\text{real}}(\bm{x}_t, t, \bm c)
=
\nabla_{\bm{x}_t}\log p_{\text{real}, t}(\bm{x}_t \mid \bm c)$$ denotes the conditional target score provided by the pretrained teacher diffusion model at the same noise level.

![](images/9f330dddd1082b8f410199ca470705d2ea84c9bf9a76420b61040b187bbdd5e7.webp)

Figure 11: Qualitative comparison between the multi-step teacher and the few-step distilled student. The top row shows images generated by Qwen-Image-2.0-RL with 40 sampling steps, while the bottom row shows images generated by Qwen-Image-2.0-Distillation with only 4 NFEs. Across diverse prompts, including portraits, landscapes, and natural scenes, the 4-NFE student preserves visual quality, semantic alignment, and compositional coherence comparable to the 40-step teacher, while reducing inference cost.

#### Results

Starting from Qwen-Image-2.0-Base as the multi-step teacher, we apply the above distillation procedure to obtain **Qwen-Image-2.0-Distillation** as the few-step student optimized for efficient inference. As shown in Figure 11, the distilled $4$-NFE student produces results visually comparable to the $40$-step teacher across diverse prompts and visual domains. It preserves detailed appearance, coherent composition, and faithful semantic alignment, while substantially reducing the number of function evaluations. These comparisons show that our DMD-based distillation effectively compresses the sampling trajectory while maintaining perceptual quality and prompt-following capability.

# 5 Benchmark and Qualitative Evaluation

## 5.1 LMArena Benchmark Evaluation

To assess the image generation capability of Qwen-Image-2.0, we evaluate it on LMArena \[8\], a leading benchmark grounded in real-world user preferences. On the T2I leaderboard, users anonymously compare images produced by different models from the same prompt, without knowing the identity of the generation model. This blind evaluation protocol promotes fairness, while the ELO-based ranking system offers a preference-oriented measure of model performance.

As shown in Figure 12, Qwen-Image-2.0 achieves strong performance on this widely recognized image generation benchmark, ranking \#9 globally and \#1 among Chinese models. In direct comparison with leading international models, Qwen-Image-2.0 reaches the top tier with an ELO score of 1168 and outperforms Nano Banana. As shown in Figure 1, Qwen-Image-2.0 delivers substantial improvements over previous Qwen-Image series models in both image generation and editing, demonstrating clear advances in overall visual quality, editing capability, and practical usability.

Figure 12: Results from LMArena (accessed April 22, 2026).

## 5.2 Qualitative Results on Text-to-image Generation

We qualitatively evaluate Qwen-Image-2.0 on T2I generation, covering text rendering (Figure 13), portrait generation (Figures 14 and 15), multilingual text rendering (Figure 18), and slide generation (Figure 19).

![](images/ac3eb9f35f5d3bd765d25d8e4790e50265ea2249f82143cd9755d802c7b0de20.webp)

Figure 13: Qualitative comparison of text rendering results.

![](images/e478c581c45a2a869b4ce21d8ec3be763c70196be8dd2a8c05be90073bf1b48c.webp)

Figure 14: Qualitative comparison of portrait generation results.

![](images/cf68613ed80587ffa4dcd0e7917adcbc133b4ef422bf66327618dcad7081025c.webp)

Figure 15: Qualitative comparison of portrait generation results.

#### Text rendering

Figure 13 presents a qualitative comparison of Chinese text rendering across different models. In the first example, GPT-Image-2 renders the characters at an excessively small scale and introduces frequent character-level errors; NanoBanana Pro fails to reproduce the complete prompt sequence, erroneously duplicating certain segments while also introducing multiple typos; Qwen-Image-2512 exhibits inconsistent font sizing and numerous miswritten characters; Wan2.7 Pro disregards the specified textual prompt entirely, generating a substantial amount of unrelated content instead; and Seedream 5.0 Lite produces undersized, poorly legible text that is further compromised by frequent character inaccuracies. In contrast, only Qwen-Image-2.0 successfully fulfills the text-rendering objective with negligible errors, while ensuring that the generated typographic style is harmoniously integrated with the overall visual composition. In the second example, GPT-Image-2 produces largely illegible gibberish on the vertical posters and small details despite rendering the main headers; NanoBanana Pro hallucinates incoherent text on the left poster; Qwen-Image-2512 generates unreadable character on the side posters; Wan2.7 Pro correctly renders the shop signboards but fails to spatially bind the rider’s back text, instead outputting the phrase as a detached subtitle-style overlay at the bottom right rather than integrating it onto the rider’s garment, thereby disrupting the scene’s physical realism; and Seedream 5.0 Lite renders the main signs but introduces erroneous and disjointed characters on the vertical banners. Remarkably, Qwen-Image-2.0 uniquely preserves character-level accuracy, correct spatial binding for all text elements, and a coherent, physically grounded scene composition.

#### Portrait generation

Figure 14 presents a qualitative comparison of portrait generation across different models. In the first example, GPT-Image-2 renders the background stone wall with an overly smooth and artificial texture, lacking the rustic irregularity and material realism expected of a traditional interior; Qwen-Image-2512 and Wan2.7 Pro misinterpret the occlusion instruction by literally rendering the text as “SERVE(D)”; Seedream 5.0 Lite omits the word “DAILY” entirely and produces the garbled time “12-8M”; and NanoBanana Pro, although capturing the main headers, renders the signboard as a flat and unnatural overlay that lacks physical integration with the window frame. In contrast, Qwen-Image-2.0 is the only model that simultaneously achieves high-fidelity text rendering on the signboard while preserving a photorealistic atmosphere through accurate material textures and natural lighting consistency. In the second example, NanoBanana Pro hallucinates large and incorrect numbers (“1680”) directly on the train body, violating the textual constraints specified in the prompt; Qwen-Image-2512 fails to apply the required extreme motion blur to the signboard, leaving text unnaturally distorted; Wan2.7 Pro mistakenly renders Chinese on the train; and Seedream 5.0 Lite not only produces overly smooth hair and skin textures, but also renders the numeral “1” perfectly legible and thereby disrupting the physical realism. By comparison, Qwen-Image-2.0 can successfully generate strong horizontal motion blur on the train and correctly position the American flag decal, while preserving the warm artificial lighting and intimate emotional focus on the couple.

## 5.3 Qualitative Results on Image Editing

For TI2I editing, we evaluate Qwen-Image-2.0 on complex Chinese text rendering and identity preservation across single-image and multi-image editing tasks, with examples shown in Figures 16 and 17.

#### Complex text rendering

Figure 16 presents a qualitative comparison of complex Chinese text rendering across different models. In the first example, Qwen-Image-Edit-2511 and NanoBanana Pro render the characters at an excessively small scale, thereby disrupting the visual balance with the landscape; Wan2.7 Pro erroneously duplicates the poem by rendering two separate copies within the same image; and Seedream 5.0 Lite exhibits a character-level error, miswriting one character in the opening line of the poem. In contrast, only Qwen-Image-2.0 produces a layout consistent with the traditional ti-hua-shi (poem-on-painting) aesthetic, featuring an appropriate font scale, vertical right-to-left orientation, and harmonious placement within the negative space of the sky, while simultaneously preserving character-level accuracy. In the second example, which contains a longer 40-character poem with multiple rare and structurally complex characters, the baseline models exhibit clear failures: NanoBanana Pro reorders the couplets, disrupting the canonical line sequence of the poem; Seedream 5.0 Lite fragments the poem into disjoint columns that break the original reading order; and Qwen-Image-Edit-2511 produces text that is barely legible at the rendered scale. Remarkably, Qwen-Image-2.0 is the only model that simultaneously preserves character-level accuracy, the canonical line order, and a coherent vertical composition.

#### Identity preservation

Figure 17 provides a qualitative comparison of identity preservation across models on both single-image and multi-image editing tasks. In the first example, the edit requires placing a carrot and a tissue in front of the cat from the first image while transferring the hat from the second image onto its head. The baseline models exhibit evident failures: Qwen-Image-Edit-2511 changes the cat’s fur color and pattern; Wan2.7 Pro modifies the cat’s original posture; Seedream 5.0 Lite incorrectly places the carrot and tissue behind the cat; and NanoBanana Pro renders the inserted objects with insufficient realism. In contrast, only Qwen-Image-2.0 preserves the cat’s identity while accurately satisfying the editing instructions. In the second example, the task is to generate a realistic Swiss outdoor scene in which a Colombian painter paints the figure from the input image. The baseline models again fail in different ways: Qwen-Image-Edit-2511 omits the subject being painted; Wan2.7 Pro changes the painter’s ethnicity and produces a female figure that no longer resembles the input; Seedream 5.0 Lite places the easel inconsistently; and NanoBanana Pro renders the subject with substantially different facial features and posture. By comparison, Qwen-Image-2.0 uniquely preserves the subject’s facial identity, sunglasses, and distinctive cardigan pattern while correctly composing the multi-element scene, demonstrating strong capability for precise object-level editing without compromising visual consistency.

![](images/f2efd97e41f49c9d6512c5d82f19a1083827dc444237cb1e977c509b657216de.webp)

Figure 16: Qualitative comparison of complex Chinese text rendering in an image editing task. Qwen-Image-2.0 demonstrates superior accuracy and aesthetic quality, and is the only model capable of rendering classical Chinese poetry both accurately and aesthetically.

![](images/4ec822a229a1a7d2a3a12aef6bcd9f5f8f06c0aab0cf6d1e1dc5e9bd5a893cad.webp)

Figure 17: Qualitative comparison of identity preservation. In both single-image and multi-image editing tasks, Qwen-Image closely follows user instructions while maintaining fine-grained object details, including facial expressions, posture, and overall appearance. These results highlight its strong capability for precise object-level editing without sacrificing visual consistency.

![](images/876b6b3bb9f79020489ee56b8100b0c6e7b273550c8d5e5af3c83e76f8833a06.webp)

Figure 18: Visualization of multilingual rendering by Qwen-Image-2.0.

![](images/3fa20e0bb9782c12790756c37f262ff2fd6977acf2271691c5da7fee0372671b.webp)

Figure 19: Visualization of slide generation by Qwen-Image-2.0.

# 6 Conclusion

In this work, we present **Qwen-Image-2.0**, a versatile image generation foundation model that supports both T2I generation and instruction-based image editing within a single framework. By combining a strong multimodal encoder, an efficient MMDiT backbone, and a high-compression VAE, Qwen-Image-2.0 addresses several key challenges in real-world image generation, including long-text rendering, multilingual typography, high-resolution photorealism, complex instruction following, and inference efficiency. We hope Qwen-Image-2.0 provides a strong foundation for future research and practical deployment of general-purpose image generation systems.

# 7 Authors

**Core Contributors[^1]:** Bing Zhao, Chenfei Wu, Deqing Li, Hao Meng, Jiahao Li, Jie Zhang, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kuan Cao, Kun Yan, Liang Peng, Lihan Jiang, Niantong Li, Ningyuan Tang, Shengming Yin, Tianhe Wu, Xiao Xu, Xiaoyue Chen, Xihua Wang, Yan Shu, Yanran Zhang, Yi Wang, Yilei Chen, Ying Ba, Yixian Xu, Yujia Wu, Yuxiang Chen, Zecheng Tang, Zekai Zhang, Zhendong Wang, Zihao Liu, Zikai Zhou

**Contributors[^2]:** An Yang, Chen Cheng, Chenxu Lv, Dayiheng Liu, Fan Zhou, Hantian Xiong, Hongzhu Shi, Hu Wei, Huihong Zhao, Ivy Liu, Jianwei Zhang, Jiawei Zhang, Kai Chen, Kang He, Levon Xue, Lin Qu, Linhan Tang, Luwen Feng, Minggang Wu, Minmin Sun, Na Ni, Rui Men, Shuai Bai, Sishou Zheng, Tao Lan, Tianqi Zhang, Tingkun Wen, Wei Wang, Weixu Qiao, Weiyi Lu, Wenmeng Zhou, Xiaodong Deng, Xiaoxiao Xu, Xinlei Fang, Xionghui Chen, Yanan Wang, Yang Fan, Yichang Zhang, Yixuan Xu, Yu Wu, Zhiyuan Ma, Zhizhi Cai

## References

[1] Siyu Cao, Hangting Chen, Peng Chen, Yiji Cheng, Yutao Cui, Xinchi Deng, Ying Dong, Kipper Gong, Tianpeng Gu, Xiusen Gu, et al. Hunyuanimage 3.0 technical report. , 2025.

[2] Junyu Chen, Han Cai, Junsong Chen, Enze Xie, Shang Yang, Haotian Tang, Muyang Li, and Song Han. Deep compression autoencoder for efficient high-resolution diffusion models. In *International Conference on Learning Representations*, volume 2025, pages 96539–96560, 2025.

[3] JD Joy Future Academy. . <https://github.com/jd-opensource/JoyAI-Image>, 2026.

[4] Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, et al. Step-video-t2v technical report: The practice, challenges, and future of video foundation model. , 2025.

[5] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. , 2025.

[6] Jingfeng Yao, Bin Yang, and Xinggang Wang. Reconstruction vs. generation: Taming optimization dilemma in latent diffusion models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15703–15712, 2025.

[7] Niket Agarwal, Arslan Ali, Maciej Bala, Yogesh Balaji, Erik Barker, Tiffany Cai, Prithvijit Chattopadhyay, Yongxin Chen, Yin Cui, Yifan Ding, et al. Cosmos world foundation model platform for physical ai. , 2025.

[8] Arena AI. Arena ai leaderboard, 2025.

[9] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. , 2025.

[10] Huanqia Cai, Sihan Cao, Ruoyi Du, Peng Gao, Steven Hoi, Zhaohui Hou, Shijie Huang, Dengyang Jiang, Xin Jin, Liangchen Li, et al. Z-image: An efficient image generation foundation model with single-stream diffusion transformer. , 2025.

[11] Huiwen Chang, Han Zhang, Lu Jiang, Ce Liu, and William T Freeman. Maskgit: Masked generative image transformer. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 11315–11325, 2022.

[12] Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, and Zhenguo Li. Pixart-alpha: Fast training of diffusion transformer for photorealistic text-to-image synthesis. In *International conference on learning representations*, volume 2024, pages 57611–57640, 2024.

[13] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pages 8748–8763, 2021.

[14] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image database. In *2009 IEEE conference on computer vision and pattern recognition*, pages 248–255. Ieee, 2009.

[15] Quan Sun, Qiying Yu, Yufeng Cui, Fan Zhang, Xiaosong Zhang, Yueze Wang, Hongcheng Gao, Jingjing Liu, Tiejun Huang, and Xinlong Wang. Emu: Generative pretraining in multimodality. In *International conference on learning representations*, volume 2024, pages 12352–12380, 2024.

[16] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In *Forty-first international conference on machine learning*, 2024.

[17] Black Forest Labs. . <https://bfl.ai/blog/flux-2>, 2025.

[18] BlackForest. Flux. <https://github.com/black-forest-labs/flux>, 2024.

[19] Yu Gao, Lixue Gong, Qiushan Guo, Xiaoxia Hou, Zhichao Lai, Fanshi Li, Liang Li, Xiaochen Lian, Chao Liao, Liyang Liu, et al. Seedream 3.0 technical report. , 2025.

[20] Zhengyang Geng, Mingyang Deng, Xingjian Bai, J Zico Kolter, and Kaiming He. Mean flows for one-step generative modeling. , 2025.

[21] Lixue Gong, Xiaoxia Hou, Fanshi Li, Liang Li, Xiaochen Lian, Fei Liu, Liyang Liu, Wei Liu, Wei Lu, Yichun Shi, et al. Seedream 2.0: A native chinese-english bilingual image generation foundation model. , 2025.

[22] OpenAI. . <https://developers.openai.com/api/docs/models/gpt-image-1.5>, 2025.

[23] Jian Han, Jinlai Liu, Yi Jiang, Bin Yan, Yuqi Zhang, Zehuan Yuan, Bingyue Peng, and Xiaobing Liu. Infinity: Scaling bitwise autoregressive modeling for high-resolution image synthesis. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15733–15744, 2025.

[24] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. , 33:6840–6851, 2020.

[25] Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. , 2022.

[26] Tencent HY. . <https://github.com/Tencent-Hunyuan/HunyuanImage-2.1>, 2025.

[27] Mark Chen, Alec Radford, Rewon Child, Jeffrey Wu, Heewoo Jun, David Luan, and Ilya Sutskever. Generative pretraining from pixels. In *International conference on machine learning*, pages 1691–1703. PMLR, 2020.

[28] Diederik P Kingma and Max Welling. Auto-encoding variational bayes. , 2013.

[29] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, et al. Hunyuanvideo: A systematic framework for large video generative models. , 2024.

[30] Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, et al. Flux. 1 kontext: Flow matching for in-context image generation and editing in latent space. , 2025.

[31] Zhimin Li, Jianwei Zhang, Qin Lin, Jiangfeng Xiong, Yanxin Long, Xinchi Deng, Yingfang Zhang, Xingchao Liu, Minbin Huang, Zedong Xiao, et al. Hunyuan-dit: A powerful multi-resolution diffusion transformer with fine-grained chinese understanding. , 2024.

[32] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. , 2022.

[33] Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. , 2022.

[34] Dongyang Liu, Peng Gao, David Liu, Ruoyi Du, Zhen Li, Qilong Wu, Xin Jin, Sihan Cao, Shifeng Zhang, Hongsheng Li, et al. Decoupled DMD: CFG augmentation as the spear, distribution matching as the shield. , 2025.

[35] Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Wanli Ouyang. Flow-grpo: Training flow matching models via online rl. , 38:40783–40818, 2026.

[36] Cheng Lu and Yang Song. Simplifying, stabilizing and scaling continuous-time consistency models. , 2024.

[37] Nanye Ma, Mark Goldstein, Michael S Albergo, Nicholas M Boffi, Eric Vanden-Eijnden, and Saining Xie. Sit: Exploring flow and diffusion-based generative models with scalable interpolant transformers. In *European Conference on Computer Vision*, pages 23–40. Springer, 2024.

[38] Google. . <https://blog.google/innovation-and-ai/products/nano-banana-pro/>, 2025.

[39] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 4195–4205, 2023.

[40] Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. Sdxl: Improving latent diffusion models for high-resolution image synthesis. In *International Conference on Learning Representations*, volume 2024, pages 1862–1874, 2024.

[41] Qwen Team. Qwen3.5: Accelerating productivity with native multimodal agents, February 2026.

[42] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 10684–10695, 2022.

[43] Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin Rombach. Adversarial diffusion distillation. In *European Conference on Computer Vision*, pages 87–103, 2024.

[44] Axel Sauer, Frederic Boesel, Tim Dockhorn, Andreas Blattmann, Patrick Esser, and Robin Rombach. Fast high-resolution image synthesis with latent adversarial diffusion distillation. In *ACM SIGGRAPH Conference*, pages 1–11, 2024.

[45] ByteDance Seed. . <https://seed.bytedance.com/en/seedream5_0_lite>, 2025.

[46] Team Seedream, Yunpeng Chen, Yu Gao, Lixue Gong, Meng Guo, Qiushan Guo, Zhiyao Guo, Xiaoxia Hou, Weilin Huang, Yixuan Huang, et al. Seedream 4.0: Toward next-generation multimodal image generation. , 2025.

[47] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. , 2024.

[48] Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models. In *International Conference on Machine Learning*, 2023.

[49] Mingjie Sun, Xinlei Chen, J Zico Kolter, and Zhuang Liu. Massive activations in large language models. In *First Conference on Language Modeling*, 2024.

[50] Meituan LongCat Team, Hanghang Ma, Haoxian Tan, Jiale Huang, Junqiang Wu, Jun-Yan He, Lishuai Gao, Songlin Xiao, Xiaoming Wei, Xiaoqi Ma, et al. Longcat-image technical report. , 2025.

[51] Keyu Tian, Yi Jiang, Zehuan Yuan, Bingyue Peng, and Liwei Wang. Visual autoregressive modeling: Scalable image generation via next-scale prediction. , 37:84839–84865, 2024.

[52] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models. , 2025.

[53] Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, et al. Grpo-guard: Mitigating implicit over-optimization in flow matching via regulated clipping. , 2025.

[54] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. , 2025.

[55] Tianhe Wu, Ruibin Li, Lei Zhang, and Kede Ma. Diversity-preserved distribution matching distillation for fast visual synthesis. , 2026.

[56] Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and Bill Freeman. Improved distribution matching distillation for fast image synthesis. In *Advances in Neural Information Processing Systems*, pages 47455–47487, 2024.

[57] Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Fredo Durand, William T Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 6613–6623, 2024.

[58] Jiahui Yu, Yuanzhong Xu, Jing Yu Koh, Thang Luong, Gunjan Baid, Zirui Wang, Vijay Vasudevan, Alexander Ku, Yinfei Yang, Burcu Karagol Ayan, et al. Scaling autoregressive models for content-rich text-to-image generation. , 2(3):5, 2022.

[59] Biao Zhang and Rico Sennrich. Root mean square layer normalization. , 32, 2019.

[60] Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, and Ming-Yu Liu. Diffusionnft: Online diffusion reinforcement with forward process. , 2025.

[^1]: Alphabetical order.

[^2]: Alphabetical order.
