---
id: qwen:qwen-image-2-0
title: Qwen-Image-2.0 Technical Report
source_url: https://arxiv.org/abs/2605.10730
source_sha256: bd8d717994f6aafe8d566046f3712b3c2176c4d6667a19838cf7b084bd66aca6
ocr_sha256: 2cc1224d208cc309797cf30120a713d9bd89ec66ff9bfc57f89674a70a8a86bd
---

# Qwen-Image-2.0 Technical Report

Qwen Team

## Abstract

We present Qwen-Image-2.0, an omni-capable image generation foundation model that unifies high-fidelity image generation and precise image editing within a single integrated framework. While current image generation foundation models excel at high-quality aesthetic generation and text rendering, they still face significant challenges in practical creative workflows, including ultra-long text rendering, complex multilingual typography, high-resolution photorealism, robust instruction following, and efficient deployment. These limitations are particularly pronounced in text-rich and compositionally complex scenarios, where visual fidelity must be jointly maintained with semantic accuracy, typographic correctness, and layout coherence. More fundamentally, few existing systems can deliver all these capabilities for both image generation and image editing simultaneously within a single unified model without pipeline switching. To address these challenges, Qwen-Image-2.0 couples Qwen3-VL as the condition encoder with a Multimodal Diffusion Transformer for joint condition-target modeling, supported by comprehensive data curation and a customized multi-stage training pipeline. This design enables the model to leverage strong multimodal understanding while preserving the generative flexibility required for diverse creation and editing tasks. Specifically, Qwen-Image-2.0 enables ultra-long text rendering with instructions of up to 1K tokens, allowing direct generation of professional text-rich visual content such as slides, posters, infographics, and comics. It also substantially improves multilingual text rendering across diverse languages, with higher character fidelity and support for more complex and visually appealing typography. Beyond text-centric scenarios, the model advances high-resolution photorealistic image generation, producing richer local details, more realistic textures and materials, and more coherent lighting and shading. In addition, Qwen-Image-2.0 yields more stable quality across diverse artistic styles and follows complex prompts more faithfully, reducing concept omission, compositional failure, and hallucinated content. Extensive human evaluations show that Qwen-Image-2.0 delivers substantial improvements over previous Qwen-Image series models in both image generation and editing, demonstrating clear advances in overall visual quality, editing capability, and practical usability. We believe Qwen-Image-2.0 marks a meaningful step toward more general, reliable, and practical image generation foundation models, laying the groundwork for a unified generative backbone across contemporary visual creation, editing, and multimodal downstream applications.

![](images/fee731487081e9bc63aa41bb172fcb0661fb67c44c4a9ee04e2f8504a0dac0ed.webp)  
Figure 1: Qwen-Image-2.0 shows significant improvements across core dimensions, including photorealism and portrait generation, in LMArena (accessed April 22, 2026).

![](images/147b988810a7ed36a6a31bf2c4363527494dbbb9362211ebbf6ca201ded39247.webp)  
Figure 2: Photo-realistic image generation showcase with Qwen-Image-2.0.

![](images/80155b178b4f3b71b71c871a3eae96623b17c6509dee2d00989ed160783d0ff9.webp)  
Figure 3: Complex text rendering showcase with Qwen-Image-2.0.

![](images/b8075c9ce96a9bf367a25c6122c8f6c3e47bee19eb04e0e32d96f2b3474465b4.webp)  
Figure 4: Image editing showcase with Qwen-Image-2.0.

## 1 Introduction

Image generation has progressed substantially, driven by the rapid advances in the research of multimodal foundation models (Radford et al., 2021; Bai et al., 2025b;a). Diffusion and flow-based generative models (Ho et al., 2020; Rombach et al., 2022; Liu et al., 2022; Lipman et al., 2022), Transformer-based visual generation architectures (Tian et al., 2024; Han et al., 2025; Sun et al., 2024b; Chen et al., 2020; Yu et al., 2022; Chang et al., 2022), and their advanced variants (Peebles &Xie, 2023; Chen et al., 2024; Esser et al., 2024; Ma et al., 2024) that combine the generative capacity of diffusion processes with the scalability of Transformer backbones have collectively established a powerful foundation for high-fidelity visual synthesis. The field has evolved from early latent diffusion models (Rombach et al., 2022; Podell et al., 2024) through diffusion Transformers (Esser et al., 2024; BlackForest, 2024; Labs, 2025; Labs et al., 2025; Li et al., 2024), and more recent frameworks (Wu et al., 2025; Team et al., 2025; Joy Future Academy, 2026; HY, 2025; Cao et al., 2025; Cai et al., 2025) have adopted vision-language foundation models as conditional encoders, whose stronger semantic grounding and multimodal world knowledge enable more precise instruction following and text-image alignment. Meanwhile, commercial systems (Gao et al., 2025; Gong et al., 2025; Seedream et al., 2025; Seed, 2025; OpenAI, 2025; Google, 2025) have further pushed the frontier of generation quality and user experience. Together, these efforts have advanced the field to a point where high-fidelity image synthesis, visual text rendering, and instruction-based editing are becoming increasingly viable for real-world deployment.

Despite these progress, several bottlenecks persist when these models are deployed in real-world creative workflows. First, Ultra-long text rendering remains fragile: as the number of rendered characters grows, current models exhibit escalating glyph distortion, character omission, and layout collapse, limiting their utility for text-dense applications such as slides, infographics, and posters. Second, multilingual typography is underdeveloped; most systems are trained predominantly on English or Chinese glyphs and struggle to produce accurate characters, consistent spacing, or correct reading order for other scripts. At higher resolutions, photorealistic generation also deteriorates—models often introduce repeated textures, incoherent lighting, and loss of fine-grained detail at 2K resolution and above, even when they can nominally produce large-canvas outputs. For complex instruction following, prompts involving multiple entities, spatial constraints, or compositional logic frequently lead to concept omission or visual hallucination, revealing gaps in semantic understanding. Moreover, the computational cost of current architectures poses a significant efficiency bottleneck that constrains deployment in latency-sensitive and resource-limited settings.

Beyond these individual limitations, a more fundamental challenge lies in unifying these capabilities within a single model. Existing systems typically excel along one axis—producing either photorealistic imagery or accurate text rendering, supporting either text-to-image generation or image editing, but rarely deliver all capabilities simultaneously without resorting to separate pipelines or incurring notable quality trade-offs. Bridging deep multimodal understanding with high-fidelity generation for unifying text-to-image generation and image editing under a single, efficient architecture remains an open problem.

To address these challenges, we present Qwen-Image-2.0, an image generation foundation model that unifies text-to-image generation and image editing within a single framework. Qwen-Image-2.0 is grounded in a comprehensive data infrastructure built around a fine-grained captioning framework tailored to different task types and image characteristics. A multi-stage, multi-resolution data pipeline progressively incorporates filtered corpora, editing pairs, synthetic data, and curated high-resolution samples, while an automated data flywheel leverages evaluation signals and user feedback to identify failure modes and drive iterative refinement.

Architecturally, the model couples a Qwen3-VL encoder (Bai et al., 2025a) with a Multimodal Diffusion Transformer (MMDiT, Esser et al. 2024) backbone. To enable native high-resolution generation, we introduce a high-compression Variational Autoencoder (VAE, Kingma &Welling 2013) with a 16× spatial downsampling ratio, incorporating residual autoencoding, enlarged latent channels, and a semantic alignment loss to balance compression efficiency, reconstruction fidelity, and latent diffusability. The MMDiT jointly models text and image tokens with MSRoPE (Wu et al., 2025) for cross-modal positional encoding, while using RMSNorm QK normalization, bias-free modulation, and SwiGLU activations to stabilize joint text-image training.

To bring these components together, we adopt a progressive multi-stage training recipe spanning large-scale pretraining, continual pretraining, supervised fine-tuning, and Reinforcement Learning from Human Feedback (RLHF). A resolution curriculum gradually scales from lower to higher resolutions, stabilizing optimization while improving detail fidelity and high-resolution coherence. For preference alignment, the RLHF stage uses task-specific reward models for aesthetics, text-image alignment, portrait quality, instruction following, and visual consistency, then optimizes the generation policy with a diffusion RL framework built on Group Relative Policy Optimization (GRPO, Liu et al. 2026; Zheng et al. 2025).

Together, these design choices yield a model that addresses the aforementioned bottlenecks in a unified architecture. The main contributions of Qwen-Image-2.0 are summarized as follows:

\- Professional-grade text rendering with long-context support. Qwen-Image-2.0 supports prompts of up to 1K tokens and can directly produce text-dense visual outputs such as slides, posters, and infographics, with substantially improved glyph fidelity over prior systems.

\- Broad multilingual rendering. The model can handle a wide range of languages, with higher character accuracy and support for more beautiful and complex typography.

\- High-resolution photorealistic generation. With native 2K-resolution support, Qwen-Image-2.0 produces finer texture detail, more coherent lighting, and more realistic materials across portraits, natural scenes, and architectural imagery.

\- Robust artistic expression across styles. The model maintains robust quality under diverse aesthetic settings, effectively reducing quality fluctuation across artistic styles.

\- More precise instruction following. Qwen-Image-2.0 demonstrates stronger semantic understanding for complex and composition-heavy prompts.

\- Unified generation and editing. A single model supports both text-to-image generation and instruction-based image editing under a unified architecture and training paradigm.

\- Improved inference efficiency. Through joint optimization of architecture and training strategy, Qwen-Image-2.0 achieves faster inference while preserving visual quality, making it well suited for interactive creative workflows.

## 2 Data

### 2.1 Data Collection

![](images/e6b49028f613d967be26ac6e8becf87af547c32234d3e634f6d0ff68a252a5d4.webp)  
Figure 5: Qwen-Image-2.0 data distribution across image categories.

We build a large-scale and diverse data pipeline to support unified training for both text-to-image generation and instruction-based image editing. Our data construction is guided by three principles: broad domain coverage, strong instruction quality, and reliable source-target consistency.

For Text-to-Image (T2I) generation, we collect image-text pairs spanning realistic photography, graphic design, artistic content, and synthetic imagery. The realistic subset covers common visual domains, including portraits, landscapes, objects, and other common visual domains, while preserving long-tail concepts and diverse scene compositions. Beyond natural images, we incorporate style-rich and layout-sensitive content, such as slides, posters, and rendered assets, to improve controllability over aesthetics, composition, and visual intent.

For image editing (TI2I), we curate and composite instruction-conditioned data in both single-image and multi-image settings. The single-image subset includes attribute modification, background replacement, style transfer, text editing, restoration, and structure-aware manipulation. The multi-image subset focuses on reference-based generation and editing, subject consistency, style transfer across images, and compositional merging. This coverage enables the model to learn a broad range of edit behaviors, from simple appearance changes to more complex transformations requiring semantic and spatial reasoning.

### 2.2 Data Annotation

To achieve comprehensive and detailed image descriptions across diverse and complex scenarios, we construct a fine-grained captioning framework tailored to different task types and image characteristics. Specifically, we design dedicated captioning schemes for General captions, Text captions, Knowledge captions, and Structured captions.

General captions General captions are designed for images of arbitrary resolution and complexity, aiming to provide comprehensive and detailed natural language descriptions of visual content. This type covers not only the main objects, scene context, and spatial relationships in the image, but also textual content and its semantics whenever present. In addition, this type supports multilingual generation and varying caption lengths.

Text captions For images containing dense text or abstract symbols, we develop multiple prompting templates to specifically caption complex text-centric visual materials, such as presentation slides, comics, posters, educational materials, etc. Compared with general captions, this type place greater emphasis on accurately extracting dense textual content, layout structure, visual symbols, and their semantic relations. As a result, this type is better suited for scenarios involving text-rich, structurally complex, and semantically organized images.

Knowledge captions Knowledge captions enrich the caption by injecting image-related background information, contextual cues, or auxiliary conditions in the form of conditions. This purpose is to enhance the model's ability to capture image semantics together with relevant world knowledge. Unlike captions that focus only on explicitly visible content, this type incorporates supplementary information associated with the image, helping the model build richer semantic connections and world knowledge.

Structured captions For images with complex relationships and numerous elements, such as relation graphs, flowcharts, and diagrams, natural language descriptions alone are often insufficient to fully and clearly represent the objects and their interactions. To address this issue, we adopt structured captions to explicitly model entities, attributes, and relations in the image. This type enables more accurate characterization of complex visual structures and facilitates the learning of hierarchical relations, topological dependencies, and semantic interactions among visual elements.

### 2.3 Multi-Stage Training Data Strategy

To ensure high-quality and well-curated training data throughout the iterative development of our visual generation model. Based on Qwen-Image (Wu et al., 2025), we designed a multi-stage filtering pipeline consisting of six sequential stages, as illustrated in Figure 6. These filtering stages are applied progressively throughout the training process, with data distributions continuously refined over time.

Stage 1: 256P T2I pre-training In the first stage, the raw T2I data undergoes a comprehensive set of eight sequential filters to establish a clean foundation for training. Since this stage targets training data at a $256 \times 256$ resolution, we first apply a Broken Files Filter to remove corrupted or unreadable samples, followed by a Resolution Filter to discard images that cannot satisfy the required $256 \times 256$ resolution standard. A Deduplication Filter is then applied to eliminate redundant samples. Subsequently, a NSFW Filter removes inappropriate content, and a Rotation Filter corrects or discards images with improper orientations. An Entropy Filter is used to filter out images with abnormally low or high information content, and a CLIP Filter ensures strong image-text alignment by removing pairs with low similarity scores. Finally, a Token Length Filter removes samples whose text descriptions exceed the acceptable token length range.

![](images/0570b4cafda4c56fa75e43b03612d16cee707223d865f8b6b2ccbd6352f115cf.webp)  
Figure 6: Overview of the Qwen-Image-2.0 data pipeline.

Stage 2: 256P T2I & TI2I pre-training Building upon the filtered 256p T2I data from Stage 1, Stage 2 introduces Edit Data to support text-guided image editing tasks. The filtered T2I data and TI2I data are combined and used directly for Stage 2 training. At this stage, all training is conducted at 256p resolution, enabling the model to learn both text-to-image generation and text-guided image editing under a unified low-resolution pre-training setting.

Stage 3: 512P T2I & TI2I pre-training Stage 3 scales the training resolution from 256p to 512p. In addition to the data carried over from Stage 2, Synthetic Data is introduced to enrich the training distribution and improve data diversity at the higher 512p resolution. The combined dataset, consisting of filtered T2I data, Edit Data, and Synthetic Data, is then used for Stage 3 training, allowing the model to further improve its generation and editing capabilities at 512p.

Stage 4: 512P/1024P T2I & TI2I pre-training Stage 4 further extends pre-training to a mixed-resolution setting covering both 512p and 1024p data. To support training at 1024p resolution, additional filtering steps are applied to ensure that the selected samples are suitable for high-resolution learning. Specifically, a Resolution Filter is used to retain images with sufficient spatial resolution, an Image Quality Filter removes low-fidelity images, an Image Aesthetic Filter selects visually appealing samples, and a Compression Quality Filter discards heavily compressed or artifact-laden images. The resulting high-quality 512p/1024p dataset is used for Stage 4 training.

Stage 5: Multi-Resolution T2I & TI2I pre-training Stage 5 expands the training regime to a broader multi-resolution setting, covering 512p, 1024p, and 2048p resolutions. To support the newly introduced 2048p training data, a dedicated Resolution Filter is applied to select images that satisfy the stricter 2048p resolution requirement. This stage enables the model to learn from data across multiple scales and further strengthens its ability to generate and edit high-resolution images.

Stage 6: Supervised fine-tuning The final stage performs supervised fine-tuning (SFT) to better align the model with high-quality human preferences. Unlike the preceding pre-training stages, which progressively expand the resolution range from 256p to 2048p, Stage 6 focuses on refining the data distribution and sample quality across the target high-resolution settings. A Distribution Filter is applied to remove low-quality or imbalanced samples by reusing the filtering operators from previous stages with stricter thresholds. The refined data is then used for SFT, producing the final fine-tuned model optimized for high-resolution, high-fidelity visual generation and editing.

### 2.4 Closed-loop Data Flywheel System

To continuously optimize the image generation and editing models and achieve iterative capability enhancement, we design and introduce a highly automated Data Flywheel System. As illustrated in Figure 7, this system comprises a closed loop consisting of three core stages:

![](images/5bf5f73ed74047445032ddfefdfd059a030a818a817be958c5c07184962bbab8.webp)  
Figure 7: An error-attribution-driven closed-loop data flywheel for multi-track targeted optimization.

\- Stage 1: Multi-source signal collection. The flywheel begins with a comprehensive assessment of the model's current capabilities and failure modes. The system automatically collects feedback signals through standardized model evaluation, targeted bad-case mining, and user feedback from diverse sources, including both real-world online interactions and internally self-evaluated cases generated during the training process. Together, these signals establish a robust data foundation for subsequent model optimization.

\- Stage 2: Case routing & targeted optimization. The collected failure cases are not processed in a uniform manner. Instead, they are automatically routed to three distinct optimization tracks according to an error attribution mechanism:

\- RL track. For alignment or policy-related issues caused by insufficient reinforcement learning, the system assigns the corresponding cases to the RL track and addresses them through automated reward policy adjustment.

\- Pre-training track. If a failure is attributed to missing knowledge, i.e., the model has not been sufficiently exposed to similar data during pre-training, the case is routed to the pre-training-oriented data compensation track. In this track, the system automatically invokes a vector retrieval engine with two objectives: first, to diagnose whether the failure is caused by the scarcity of specific data categories; and second, to retrieve and generalize diverse text prompts for image generation, as well as comprehensive instruction-image pairs for image editing, including editing prompts and their corresponding base images. Through automated data augmentation and the only manual intervention in the pipeline, namely necessary human review & filtering, a curated dataset is constructed to bridge the identified knowledge gap.

\- Prompt engineering track. When the model already possesses the required capability but fails due to inaccurate instruction understanding or suboptimal prompt formulation, the case is assigned to the prompt engineering track, where the system automatically refines the input through an optimized prompt enhancer.

\- Stage 3: Model update & closed loop. After aggregating the strategies, new datasets, and parameter updates from the above tracks, the system automatically initiates the next training round. The resulting checkpoint is then fed back to Stage 1 for evaluation and deployment. This iterative process of “failure discovery, targeted remediation, and model update” forms a self-reinforcing optimization loop.

In summary, this data flywheel system provides a highly automated closed-loop framework for continuous model evolution. By limiting manual intervention to critical data filtering, it substantially reduces engineering overhead while preserving data reliability. Moreover, its error attribution mechanism enables targeted and resource-efficient optimization, while the vector retrieval engine continuously enriches the diversity of training data, thereby improving the model's generalization ability and robustness in complex generation and editing scenarios.

## 3 Architecture

![](images/573a0bf9af382b987e9917815635dc562c650f4635a91524a3319b718b96a9bd.webp)  
Figure 8: Overview of the Qwen-Image-2.0 architecture. The model adopts a MMDiT architecture, with input representations provided by a frozen Qwen3-VL and a VAE encoder. It uses RMSNorm (Zhang &Sennrich, 2019) for QK-Norm, while all other normalization layers use LayerNorm. The unified stream, comprising both text and image modalities, employs the joint positional calculation with MSRoPE encoding introduced in Qwen-Image (Wu et al., 2025). SwiGLU is adopted as the non-linear activation function in the MLP layers to improve expressivity and enhance training stability.

As shown in Figure 8, the Qwen-Image-2.0 architecture comprises three core, tightly coupled functional components that work in concert to enable high-fidelity, controllable, and efficient T2I generation. The first is a Multimodal Large Language Model (MLLM), instantiated as Qwen3-VL (Bai et al., 2025a) in our implementation, which serves as the condition encoder and extracts semantic features from user inputs. The second is a VAE, which encodes images into latent representations and decodes generated latents back into the image space. The third is a MMDiT, which performs the core denoising process in the latent space conditioned on the multimodal representations.

### 3.1 Variational AutoEncoder

High-compression VAEs are crucial for native high-resolution image synthesis, as they substantially reduce diffusion training costs by projecting images into compact latent representations. Whereas existing open-source VAEs (Wan et al., 2025; Kong et al., 2024; Wu et al., 2025) typically adopt an 8× compression ratio, we employ a 16× ratio to further accelerate DiT training.

However, high-compression VAEs inevitably confront a three-way trade-off among compression ratio, reconstruction fidelity, and diffusability (i.e., the ease with which the latent space can be modeled by diffusion). On the one hand, aggressive compression introduces severe information bottlenecks, thereby compromising reconstruction quality. On the other hand, preserving information by increasing the number of latent channels yields high-dimensional latent manifolds that are difficult to diffuse, resulting in slower convergence and degraded generation quality.

To mitigate the reconstruction bottleneck, we adopt a residual autoencoder architecture (Chen et al., 2025), which incorporates non-parametric shortcut connections to better preserve fine-grained spatial details. In addition, we increase the latent dimensionality to 64 channels. This f16c64 configuration preserves the same total channel bottleneck as the standard f8c16 baseline, enabling high-fidelity reconstruction under a higher compression ratio. To further improve reconstruction quality in text-dense scenarios, we train the model on a large-scale internal corpus of text-rich images. The corpus includes real-world documents (e.g., PDFs, presentation slides, and posters) as well as synthetic paragraphs, covering both alphabetic scripts such as English and logographic scripts such as Chinese.

Table 1: Quantitative evaluation results of VAEs under different settings.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Setting</td><td colspan="2"># Params (M)</td><td colspan="2">Imagenet_256x256</td><td colspan="2">Text_256x256</td></tr><tr><td>Enc</td><td>Dec</td><td>PSNR</td><td>SSIM</td><td>PSNR</td><td>SSIM</td></tr><tr><td>SD-3.5 (Esser et al., 2024)</td><td>f8c16</td><td>34</td><td>50</td><td>31.22</td><td>0.8839</td><td>29.93</td><td>0.9658</td></tr><tr><td>Cosmos-CI8x8 (Agarwal et al., 2025)</td><td>f8c16</td><td>31</td><td>46</td><td>32.23</td><td>0.9010</td><td>30.62</td><td>0.9664</td></tr><tr><td>Wan2.1 (Wan et al., 2025)</td><td>f8c16</td><td>54</td><td>73</td><td>31.29</td><td>0.8870</td><td>26.77</td><td>0.9386</td></tr><tr><td>HunyuanVideo (Kong et al., 2024)</td><td>f8c16</td><td>100</td><td>146</td><td>33.21</td><td>0.9143</td><td>32.83</td><td>0.9773</td></tr><tr><td>FLUX.1-dev (BlackForest, 2024)</td><td>f8c16</td><td>34</td><td>50</td><td>32.84</td><td>0.9155</td><td>32.65</td><td>0.9792</td></tr><tr><td>Qwen-Image (Wu et al., 2025)</td><td>f8c16</td><td>54</td><td>73</td><td>33.42</td><td>0.9159</td><td>36.63</td><td>0.9839</td></tr><tr><td>HunyuanImage-3.0 (Cao et al., 2025)</td><td>f16c32</td><td>389</td><td>871</td><td>31.08</td><td>0.8655</td><td>29.23</td><td>0.9521</td></tr><tr><td>Wan2.2 (Wan et al., 2025)</td><td>f16c48</td><td>150</td><td>555</td><td>31.30</td><td>0.8784</td><td>28.19</td><td>0.9508</td></tr><tr><td>Stepvideo-T2V (Ma et al., 2025)</td><td>f16c64</td><td>110</td><td>389</td><td>31.54</td><td>0.8973</td><td>29.62</td><td>0.9641</td></tr><tr><td>Qwen-Image-2.0</td><td>f16c64</td><td>79</td><td>259</td><td>33.42</td><td>0.9225</td><td>32.81</td><td>0.9795</td></tr></table>

To enhance latent-space diffusability, we follow VA-VAE (Yao et al., 2025) and introduce a semantic alignment loss in addition to conventional reconstruction objectives. Specifically, we align the learned latent space with semantic representations over a broad image collection spanning diverse domains, aspect ratios, and resolutions. The VAE is optimized with reconstruction, perceptual, and semantic alignment losses. During optimization, we make two key observations. First, dynamic semantic alignment is highly effective: imposing strong semantic alignment constraints in early training is essential for establishing a diffusable latent space, while gradually relaxing this constraint later enables a better balance between reconstruction fidelity and diffusability. Second, adversarial loss is largely redundant in large-scale VAE training, consistent with recent findings (Wu et al., 2025). We therefore remove the adversarial objective to improve training stability.

VAE reconstruction performance We quantitatively compare Qwen-Image-2.0-VAE with state-of-the-art image tokenizers using Peak Signal-to-Noise Ratio (PSNR) and Structural Similarity Index Measure (SSIM) as reconstruction metrics. Following prior work, we evaluate general-domain reconstruction on the ImageNet-1k (Deng et al., 2009) validation set at $256 \times 256$ resolution. To assess fidelity on small and dense text, we further report results on an in-house text-rich corpus (Wu et al., 2025) comprising diverse text sources and languages. As shown in Table 1, Qwen-Image 2.0-VAE achieves state-of-the-art performance across all metrics under a $16 \times$ compression ratio.

### 3.2 Multi-modal Diffusion Transformer

Figure 8 illustrates the overall architecture of Qwen-Image-2.0, a unified framework for T2I and TI2I generation that naturally supports interleaved multi-image inputs. To jointly and efficiently model textual and visual modalities, it adopts a MMDiT (Esser et al., 2024) architecture, where text and image tokens are processed within a shared transformer backbone.

Specifically, given visual inputs x and textual inputs y, Qwen3-VL (Bai et al., 2025a) first encodes them into modality-aware representations $h_{x}$ and $h_{y}$, respectively. The visual representation $h_{x}$ is then replaced by the latent representation extracted by the variational autoencoder, denoted as $E_{x}$. The resulting multimodal sequence is constructed by concatenation:

$$
\boldsymbol {h} = \operatorname{Concat} \left(\mathcal {E} _ {x}, h _ {y}\right),\tag{1}
$$

which is subsequently fed into the Qwen-Image-2.0 block. To encode positional information across both textual and visual tokens in a unified manner, we employ MSRoPE (Wu et al., 2025) within the attention module. For the modulation module, we remove the bias term and adopt a purely multiplicative modulation formulation:

$$
\boldsymbol {h} ^ {\prime} = \alpha \boldsymbol {h},\tag{2}
$$

instead of the conventional affine form $h' = \alpha h + \beta$, where $\alpha$ and $\beta$ denote scalar modulation parameters.

In practice, we observe that joint text-image training may induce excessively large activation magnitudes, leading to premature neuron saturation in the model (Sun et al., 2024a). To alleviate this issue, we introduce a SwiGLU module into the Multilayer Perceptron (MLP) layers. Given a latent representation x, the SwiGLU transformation is formulated as

$$
\boldsymbol {h} = \Phi_ {1} (\boldsymbol {x}) \otimes \sigma (\Phi_ {2} (\boldsymbol {x})),\tag{3}
$$

where $\Phi_{1}(\cdot)$ and $\Phi_{2}(\cdot)$ denote linear projection functions, $\sigma(\cdot)$ is the SiLU activation function, and $\otimes$ represents element-wise multiplication.

### 3.3 Prompt Enhancer

For complex image generation tasks, such as infographics, posters, typographic layouts, multi-panel storyboards, and data visualizations, generation quality depends on both the model's visual synthesis capacity and the prompt's specification of layout, object relations, visual hierarchy, and compositional intent. However, real-world user prompts vary substantially in granularity and explicitness, creating a key bottleneck for high-complexity visual creation. To this end, we introduce the Prompt Enhancer (PE), a rewriting module that converts user queries of varying specificity into structured, detail-rich prompts, enabling the downstream generator to better capture the intended visual design across diverse tasks.

Data Construction We construct prompt-enhancement data via a reverse-engineering pipeline that atomically degrades fine-grained annotations into diverse, colloquial user prompts, while recording inverse reasoning traces as training supervision. Given a detailed image annotation $P_{fine}$, we first use an LLM to classify it into one of four image generation categories: General, Portrait, Text, and Complex Text. This task-aware classification ensures that the subsequent degradation process is semantically grounded and adapted to the characteristics of each prompt type. Based on the predicted category, we sample a set of applicable degradation strategies S from a predefined strategy pool.

To approximate the long-tail distribution of real-world user inputs, we introduce stochasticity into the degradation process. Specifically, a subset of strategies is sampled from S according to predefined probability distributions. These strategies include stylistic simplification, colloquialization, and removal or underspecification of visual details such as lighting, texture, layout, and background. Applying them to $P_{fine}$ produces a degraded prompt $P_{short}$. By adjusting the sampling proportions, the pipeline generates training examples with varying difficulty, ambiguity, and information density.

This construction naturally yields an inverse reasoning chain, i.e., a Chain-of-thought (CoT) for prompt enhancement. Since each degradation operation $s \in S$ removes or obscures information from the original annotation, its reverse defines a principled trajectory for prompt recovery and enrichment. The resulting triplet ( $P_{short}$, CoT, $P_{fine}$ ) allows the model to learn both the enhanced prompt and the underlying intent-expansion process, such as inferring lighting, material, spatial, and stylistic cues from the remaining attributes. This reverse-engineering pipeline is used for T2I generation tasks. For image editing, where the input image already provides rich visual context, we instead use an MLLM to summarize long-form annotations into concise editing prompts, avoiding unnecessary stochastic degradation.

PE Training The PE module is initialized from Qwen3.5-9B (Team, 2026) and trained as a unified prompt enhancement model for both image generation and image editing. The training process consists of two consecutive stages: SFT followed by RL. This two-stage design first equips the model with stable rewriting behavior from curated supervision, and then further aligns the rewritten prompts with downstream image generation quality.

During SFT, the model is trained on the constructed dataset with the standard next-token prediction objective, learning prompt enhancement capabilities for intent preservation, scene enrichment, and compositional organization across both generation and editing scenarios. While generation prompts require richer visual elaboration, editing prompts demand faithful instruction preservation and sensitivity to the existing visual context. Since SFT relies on static textual references and cannot directly optimize downstream image quality, we further introduce an RL stage based on GRPO (Shao et al., 2024). The PE model generates candidate enhanced prompts, which are fed into a frozen image generator, and is optimized with rewards combining MLLM-based visual consistency, MLLM-based aesthetic quality, and rule-based textual constraints. This end-to-end training encourages rewrites that better align with user intent while improving the visual outcomes of the generated images.

By combining supervised rewriting objectives with generation-aware reinforcement learning, the PE module is grounded in both textual supervision and downstream visual feedback. As a result, it produces enhanced prompts that are more faithful, expressive, and effective for image generation and editing. As illustrated in Figure 9, the PE module consistently improves generation quality, prompt following, and reasoning performance.

![](images/7315d323be91254514b0f02bb23933acd354d92bfd9d365cf66ed1f632d89f4a.webp)  
Figure 9: Qualitative comparison of T2I results using the original captions and prompt-enhanced captions.

## 4 Training

### 4.1 Multistage Training

During training, we employ a multistage training strategy comprising three phases: pre-training, continual pre-training, and supervised fine-tuning. Across these stages, we progressively adjust the image resolution, data filtering criteria, and data composition, enabling the model to evolve from learning fundamental semantic representations to modeling fine-grained visual details. The detailed configurations are summarized in Table. 2.

Table 2: Training configurations, data distribution, and hyperparameters used in our experiments.

<table><tr><td>Configuration</td><td>Pre-training</td><td>Continual Pre-training</td><td>Supervised Fine-tuning</td></tr><tr><td colspan="4">Training Process</td></tr><tr><td>Steps (K)</td><td>700</td><td>250</td><td>10</td></tr><tr><td>Resolution</td><td>256/512</td><td>512/1024/2048</td><td>512/1024/2048</td></tr><tr><td>Batch Size (K)</td><td>32/16</td><td>16/8/4</td><td>16/8/4</td></tr><tr><td colspan="4">Data Distribution</td></tr><tr><td>Type</td><td>T2I/TI2I</td><td>T2I/TI2I</td><td>T2I/TI2I</td></tr><tr><td>Ratio</td><td>0.9/0.1</td><td>0.7/0.3</td><td>0.7/0.3</td></tr><tr><td colspan="4">Hyperparameters</td></tr><tr><td>Optimizer</td><td>Adam</td><td>Adam</td><td>Adam</td></tr><tr><td>Weight Decay</td><td>0.001</td><td>0.001</td><td>0.001</td></tr><tr><td>Grad. Norm Clip</td><td>1.0</td><td>1.0</td><td>1.0</td></tr><tr><td>Uncond. Dropout</td><td>0.1</td><td>0.1</td><td>0.1</td></tr><tr><td>Learning Rate</td><td> $1 \times 10^{-4}$ </td><td> $2 \times 10^{-5}$ </td><td> $1 \times 10^{-5}$ </td></tr></table>

Pre-training In the pre-training stage, the model primarily learns basic semantic representations. We train the model for 700K steps at relatively low resolutions to improve data throughput. The training data consists of a 9:1 mixture of T2I and TI2I data. The learning rate is set to $1 \times 10^{-4}$, allowing the model to learn robust and general-purpose visual representations from large-scale image-text data.

Continual pre-training In the continual pre-training stage, the model further improves generation quality and adapts to higher-resolution inputs. The model is trained for 250K steps, while the image resolution is gradually increased to 512–2048 to better capture fine-grained visual details. The data distribution is adjusted to a 7:3 mixture of T2I and TI2I data, strengthening image editing capabilities while maintaining strong text-to-image generation performance. The learning rate is reduced to $2 \times 10^{-5}$ to ensure stable optimization during this stage.

Supervised fine-tuning In the supervised fine-tuning stage, we focus on improving the aesthetic quality of generated images. The model is trained for approximately 10K steps. To enhance fine-grained visual details while preserving the model's world knowledge, the learning rate is further reduced to $1 \times 10^{-5}$. For the training data, we sample from diverse data categories and apply strict filtering together with manual curation to ensure high aesthetic quality.

### 4.2 Reinforcement Learning with Human Feedback

To align Qwen-Image 2.0 more closely with human preferences and to enhance generation quality across both T2I and TI2I tasks, we develop an RLHF pipeline that refines the base diffusion model through multi-dimensional reward signals and a sample-efficient optimization algorithm. This procedure yields consistent improvements in perceptual quality and task-specific controllability.

Reward modeling We construct task-specific composite reward models from distinct human preference annotation datasets, with each model targeting a particular evaluation dimension:

\- Aesthetic reward (for T2I). Assesses the intrinsic visual quality of generated images, emphasizing compositional balance, realistic illumination, texture fidelity, and overall artistic coherence.

Qwen-Image-2.0-Base  
![](images/bd300bb7a8a0f0b81fbbd46b1de9e5b280128384438794af7b7ceb3d19fb00b2.webp)

Qwen-Image-2.0-RL  
![](images/4711e08a646dd0f4e7240d51c426cb4877893a88c899b429f88a5670d9e5b242.webp)

Qwen-Image-2.0-Base  
![](images/1b0ac9dd674457e42bb2158ccf2a4852813d0ed5d652543c7773b6d0ea038c82.webp)

Qwen-Image-2.0-RL  
![](images/6e9b2df37cf875a410a2f41a60ade466f42c5de5ed6a98338560c98d25bd1964.webp)

![](images/9ff6c3e94b012d4af8c5efcd3765e896686f993f705e1fcbce9feefbab037ce5.webp)

![](images/9f9d57bda7dbceeac24c1408067a9efbccc0f061e4f6f4ee5dbb48858949819d.webp)

![](images/cce1d383ed125e49fd78bbd264f215a858711bc058a0d618a32f5d87f2c4f62e.webp)

![](images/448bccb98788222c4fbcdf7125657504b1b7eb1c95c68edf285c63e2709d7df7.webp)

![](images/07882edf9e7a6c3c55bed311f779eeeb6687bf1afc880ec6cd62945fad42a5ec.webp)

![](images/3e7663f92ffad8800b5065b1dbec31fdd7169646adbaaf29c35e506c92db0fc4.webp)

![](images/5ed0f4cf756fe23d3cb421764e5fab236cc5640629fd68a12c644cc5633b6d32.webp)

![](images/6970aa61659a404c6ea8f0d54829cebf807f0fea13919a8237d623bd38433800.webp)

![](images/c50490c9e6a971991f47ad0fd02f8504ad3c71980939f9d9f7a4b2fd7bbdae13.webp)  
Input Image

![](images/13b56c6b4d859a6cb495d14a12ae55d558a37b63c17a0061d9d1ff134731594c.webp)  
Input Text

![](images/4ec949f6d874c01159d5f8dc0f3ee7966bdad729802929f362c655197ac807f7.webp)

![](images/ef0ebb8692fd03b56aad84358877129703291b0511f7714fec3c73685a8c1572.webp)

![](images/f9a4c68808a624a0b561d547a0da59f01b9d6fb66276e7bd8006f6c380ae11a2.webp)  
这张图表是一幅名画，将其转化为一个\*\*<<艺术茶具美学>>\*\*的商业中文广告海报。最终图画成果应包括：

概念标题：受该画作启发的\*\*<<茶具套装系列>>\*主题名称：

艺术溯源：这幅名画的形象展示或局部取景；

概念故事：解释绘画的意境如何影响\*\*<<茶饮仪式感与桌面美学>>\*（例如色彩的流动或图形的禅意）；

工艺与触感：陶艺勒画、材纹纹理及触感参考；

产品清单：主要\*\*<<器皿绘图>>\*（茶杯、茶壶、茶托）的粘贴图所示；

生活方式呈现：符合该作品美学的\*\*<<产品场景氛围图>>\*（如茶具在特定光影下的使用状态）；

视觉设计元素：其他\*\*<<平面视觉设计>>\*图（调色板、风格注释、从画作中提取的装饰图案）。以\*\*<<简洁，专业，富有艺术感>>\*的布局呈现所有内容，适合高端艺术生活方式品牌的海报展示。

Qwen-Image-2.0-Base

![](images/e6a66cff5bca9b5cef803b086d205096370d47e80dd721cc78c9bd2bf6b4dde3.webp)

Qwen-Image-2.0-RL

![](images/27efa8d13c66c0645f7b48ff1f3464dc9be0ad18ff8cca28cf8921549b10587d.webp)  
#002B96 #2ESA9C #FFD700 #8B4513 #FSFSF5 × 现代器型 × 东方茶道精神

![](images/f0137ee22c22c02a4ea84398ec003828740423c97d12ca138e7d796db9f2ff8c.webp)  
Enhance the image clarity by applying super-resolution and deblurring techniques, preserving the original orange flower structure, green stem details, and black background while removing pixelation and noise.

![](images/a7d10f88752664121e2750a3e5a4dd94d70bcb4f8f3888bb898f5965d261b271.webp)

![](images/c63a409eefd76c7568c327eeb40afffb2ad3bd188e788f69a78485e3194c462e.webp)

![](images/d05e7cffe5d55b7fc6417a5730bb14c5de28acaff36504e96d1d8c3049e5c888.webp)

![](images/396451f1469dc4fca8464f81fbd76e63c43ba128a1051744753910096985759c.webp)

![](images/51ab3b2321e48639dbce5ef52164944d2d033750dc4aef72b4230d3fbf6040fb.webp)

![](images/00a0f74d94c9fd46884746d89a7a02d8d28a8129c72f852b380fc2e67af66a82.webp)  
Figure 10: Qualitative comparison between Qwen-Image-2.0-Base and Qwen-Image-2.0-RL across various T2I and TI2I scenarios. Qwen-Image-2.0-RL further improves the visual quality of Qwen-Image-2.0-Base in diverse scenarios, including portraits, landscapes, posters, and natural scenes.

\- Image-text alignment reward (for T2I). Measures semantic correspondence between the generated image and the input prompt, explicitly penalizing outputs that omit, misinterpret, or contradict user-specified requirements.

\- Portrait reward (for T2I). Provides a specialized optimization signal for human-subject generation, improving anatomical plausibility, facial proportion accuracy, identity-preserving facial details, and fine-grained skin and hair texture realism.

\- Instruction-following reward (for TI2I). Evaluates whether user-specified modifications are accurately executed, covering editing operations such as object replacement and style transfer.

\- Visual consistency reward (for TI2I). Preserves the identity and structural integrity of unmodified regions by enforcing strict consistency in geometric layout, spatial topology, and semantic features between the source and edited images.

All reward models are calibrated to operate on comparable scales, and their weights are dynamically adjusted throughout training to avoid over-optimization toward any single dimension.

Training We optimize the base diffusion model using an adapted GRPO framework (Liu et al., 2026; Wang et al., 2025; Zheng et al., 2025). A key design consideration in diffusion-based reinforcement learning is whether Classifier-free Guidance (CFG, Ho & Salimans 2022) should be employed during rollout sampling and policy optimization. Existing studies adopt divergent strategies: some methods apply CFG in both rollout and training stages (Liu et al., 2026; Wang et al., 2025), whereas others omit it entirely (Zheng et al., 2025). In our RLHF pipeline, we adopt a hybrid strategy: CFG is used during rollout sampling to generate high-quality candidates for reward evaluation, while the unconditional branch is excluded from the policy optimization objective. This design preserves the visual fidelity and structural coherence of sampled images, thereby providing more reliable reward signals, while substantially reducing the computational overhead associated with optimizing the unconditional model. The resulting RL-aligned model is denoted as Qwen-Image-2.0-RL. In practice, we further refine the optimization process by dynamically adjusting the prompt distribution across tasks and calibrating the relative weights of individual reward models, leading to improved final visual quality.

Results Qualitative evaluations indicate that the proposed RLHF pipeline produces consistent gains across both T2I generation and image editing tasks. For T2I generation, Qwen-Image-2.0-RL demonstrates notable improvements in texture fidelity and overall image realism. In image editing scenarios, Qwen-Image-2.0-RL likewise enhances texture quality and visual consistency. Figure 10 presents side-by-side comparisons of T2I and editing outputs before and after RL alignment, illustrating the resulting improvements in visual refinement.

### 4.3 Few-step Distillation

We aim to distill our multi-step model into a few-step variant that is more efficient, while preserving visual quality and prompt-following ability. However, due to the architectural complexity of large multimodal models, such distillation remains highly challenging, especially when the goal is to retain the model's full capabilities across diverse scenarios, such as portrait generation, landscape synthesis, and text rendering, under an extremely limited number of function evaluations (NFEs).

Recent advances in diffusion distillation have explored a broad spectrum of techniques, including trajectory-based optimization (Song et al., 2023; Lu & Song, 2024; Geng et al., 2025) and distribution-level matching (Sauer et al., 2024b;a; Liu et al., 2025; Wu et al., 2026). However, most existing studies are confined to class-conditional settings, predominantly on ImageNet (Deng et al., 2009), leaving their efficacy in broader and more practically relevant scenarios, including T2I generation and image editing, largely underexplored. Among advanced diffusion distillation paradigms, we employ Distribution Matching Distillation (DMD; Yin et al. 2024b;a), motivated by its strong empirical stability and consistent effectiveness on heterogeneous visual generative architectures (e.g., Stable Diffusion, Rombach et al. 2022), as well as its demonstrated versatility in diverse generation scenarios.

Concretely, given a conditional few-step student generator $G_{\theta}$ parameterized by $\theta$, an initial Gaussian noise vector $\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$, and a condition $c \sim p(c)$, we denote the corresponding clean-state prediction as $x_{\theta} = G_{\theta}(\epsilon, c)$. Here, $G_{\theta}$ is used broadly: $x_{\theta}$ may be the final clean sample obtained after the full few-step student trajectory, or a clean state directly predicted from an intermediate student state conditioned on c. The gradient of the DMD objective $\ell_{\mathrm{DMD}}(\theta)$ with respect to the student parameters $\theta$ is then given by

$$
\nabla_ {\pmb {\theta}} \ell_ {\mathrm{DMD}} (\pmb {\theta}) = \mathbb {E} _ {\pmb {c} \sim p (\pmb {c}), \epsilon \sim \mathcal {N} (\mathbf {0}, \mathbf {I}), \xi \sim \mathcal {N} (\mathbf {0}, \mathbf {I}), t \sim p (t)} \Big [ \big (\boldsymbol {s} _ {\mathrm{fake}} (\boldsymbol {x} _ {t}, t, \pmb {c}) - \boldsymbol {s} _ {\mathrm{real}} (\boldsymbol {x} _ {t}, t, \pmb {c}) \big) \nabla_ {\pmb {\theta}} \boldsymbol {x} _ {\pmb {\theta}} \Big ],\tag{4}
$$

![](images/0c02b94d112c2e17fb43b882e18ec048377d114d7b1db572f5239daaf93902a7.webp)  
Figure 11: Qualitative comparison between the multi-step teacher and the few-step distilled student. The top row shows images generated by Qwen-Image-2.0-RL with 40 sampling steps, while the bottom row shows images generated by Qwen-Image-2.0-Distillation with only 4 NFEs. Across diverse prompts, including portraits, landscapes, and natural scenes, the 4-NFE student preserves visual quality, semantic alignment, and compositional coherence comparable to the 40-step teacher, while reducing inference cost.

where $\xi$ denotes an independent Gaussian noise vector, $t \in [0,1]$ is the diffusion time sampled from a prescribed distribution $p(t)$ (e.g., a logit-normal distribution), and $x_{t}$ is obtained by linearly interpolating between the conditionally generated clean sample $x_{\theta}$ and the noise vector $\xi$:

$$
\boldsymbol {x} _ {t} = (1 - t) \boldsymbol {x} _ {\theta} + t \boldsymbol {\xi}.\tag{5}
$$

Here, $s_{\mathrm{fake}}(x_{t},t,c)=\nabla_{x_{t}}\log p_{\mathrm{fake},t}(x_{t}\mid c)$ denotes the conditional score function associated with the student-induced distribution at noise level t; in practice, this score is estimated by an auxiliary fake score model trained on conditionally generated student samples using a flow-matching objective. Meanwhile, $s_{\mathrm{real}}(x_{t},t,c)=\nabla_{x_{t}}\log p_{\mathrm{real},t}(x_{t}\mid c)$ denotes the conditional target score provided by the pretrained teacher diffusion model at the same noise level.

Results Starting from Qwen-Image-2.0-Base as the multi-step teacher, we apply the above distillation procedure to obtain Qwen-Image-2.0-Distillation as the few-step student optimized for efficient inference. As shown in Figure 11, the distilled 4-NFE student produces results visually comparable to the 40-step teacher across diverse prompts and visual domains. It preserves detailed appearance, coherent composition, and faithful semantic alignment, while substantially reducing the number of function evaluations. These comparisons show that our DMD-based distillation effectively compresses the sampling trajectory while maintaining perceptual quality and prompt-following capability.

## 5 Benchmark and Qualitative Evaluation

### 5.1 LMArena Benchmark Evaluation

To assess the image generation capability of Qwen-Image-2.0, we evaluate it on LMArena (Arena AI, 2025), a leading benchmark grounded in real-world user preferences. On the T2I leaderboard, users anonymously compare images produced by different models from the same prompt, without knowing the identity of the generation model. This blind evaluation protocol promotes fairness, while the ELO-based ranking system offers a preference-oriented measure of model performance.

As shown in Figure 12, Qwen-Image-2.0 achieves strong performance on this widely recognized image generation benchmark, ranking #9 globally and #1 among Chinese models. In direct comparison with leading international models, Qwen-Image-2.0 reaches the top tier with an ELO score of 1168 and outperforms Nano Banana. As shown in Figure 1, Qwen-Image-2.0 delivers substantial improvements over previous Qwen-Image series models in both image generation and editing, demonstrating clear advances in overall visual quality, editing capability, and practical usability.

<table><tr><td>Rank</td><td>Model</td><td>Score ↓</td><td>Votes</td></tr><tr><td>1</td><td>gpt-image-2 (medium)OpenAI·Proprietary</td><td>1507 ±9 Ⓧ Preliminary</td><td>15,391</td></tr><tr><td>2</td><td>gemini-3.1-flash-image-preview (nano-banana-2) [web-search]Google·Proprietary</td><td>1271 ±5</td><td>55,988</td></tr><tr><td>3</td><td>gemini-3-pro-image-preview-2k (nano-banana-pro)Google·Proprietary</td><td>1244 ±4</td><td>94,356</td></tr><tr><td>4</td><td>gpt-image-1.5-high-fidelityOpenAI·Proprietary</td><td>1242 ±4</td><td>99,255</td></tr><tr><td>5</td><td>gemini-3-pro-image-preview (nano-banana-pro)Google·Proprietary</td><td>1232 ±5</td><td>82,657</td></tr><tr><td>6</td><td>mai-image-2Microsoft AI·Proprietary</td><td>1183 ±5</td><td>33,666</td></tr><tr><td>7</td><td>reve-v1.5Reve·Proprietary</td><td>1177 ±6</td><td>7,807</td></tr><tr><td>8</td><td>grok-imagine-imagexAI·Proprietary</td><td>1170 ±4</td><td>133,627</td></tr><tr><td>9</td><td>qwen-image-2.0-pro-2026-04-22Alibaba·Proprietary</td><td>1168 ±8</td><td>5,122</td></tr><tr><td>10</td><td>flux-2-maxBlack Forest Labs·Proprietary</td><td>1166 ±4</td><td>97,415</td></tr><tr><td>11</td><td>grok-imagine-image-proxAI·Proprietary</td><td>1158 ±4</td><td>81,749</td></tr><tr><td>12</td><td>flux-2-proBlack Forest Labs·Proprietary</td><td>1157 ±3</td><td>132,390</td></tr><tr><td>13</td><td>flux-2-flexBlack Forest Labs·Proprietary</td><td>1156 ±4</td><td>128,862</td></tr><tr><td>14</td><td>gemini-2.5-flash-image-preview (nano-banana)Google·Proprietary</td><td>1152 ±3</td><td>757,256</td></tr><tr><td>15</td><td>hunyuan-image-3.0Tencent·tencent-hunyuan-community</td><td>1151 ±3</td><td>172,985</td></tr></table>

Figure 12: Results from LMArena (accessed April 22, 2026).

### 5.2 Qualitative Results on Text-to-image Generation

We qualitatively evaluate Qwen-Image-2.0 on T2I generation, covering text rendering (Figure 13), portrait generation (Figures 14 and 15), multilingual text rendering (Figure 18), and slide generation (Figure 19).

Text rendering Figure 13 presents a qualitative comparison of Chinese text rendering across different models. In the first example, GPT-Image-2 renders the characters at an excessively small scale and introduces frequent character-level errors; NanoBanana Pro fails to reproduce the complete prompt sequence, erroneously duplicating certain segments while also introducing multiple typos; Qwen-Image-2512 exhibits inconsistent font sizing and numerous miswritten characters; Wan2.7 Pro disregards the specified textual prompt entirely, generating a substantial amount of unrelated content instead; and Seedream 5.0 Lite produces undersized, poorly legible text that is further compromised by frequent character inaccuracies. In contrast, only Qwen-Image-2.0 successfully fulfills the text-rendering objective with negligible errors, while ensuring that the generated typographic style is harmoniously integrated with the overall visual composition. In the second example, GPT-Image-2 produces largely illegible gibberish on the vertical posters and small details despite rendering the main headers; NanoBanana Pro hallucinates incoherent text on the left poster; Qwen-Image-2512 generates unreadable character on the side posters; Wan2.7 Pro correctly renders the shop signboards but fails to spatially bind the rider's back text, instead outputting the phrase as a detached subtitle-style overlay at the bottom right rather than integrating it onto the rider's garment, thereby disrupting the scene's physical realism; and Seedream 5.0 Lite renders the main signs but introduces erroneous and disjointed characters on the vertical banners. Remarkably, Qwen-Image-2.0 uniquely preserves character-level accuracy, correct spatial binding for all text elements, and a coherent, physically grounded scene composition.

Portrait generation Figure 14 presents a qualitative comparison of portrait generation across different models. In the first example, GPT-Image-2 renders the background stone wall with an overly smooth and artificial texture, lacking the rustic irregularity and material realism expected of a traditional interior; Qwen-Image-2512 and Wan2.7 Pro misinterpret the occlusion instruction by literally rendering the text as "SERVE(D)"; Seedream 5.0 Lite omits the word "DAILY" entirely and produces the garbled time "12-8M"; and NanoBanana Pro, although capturing the main headers, renders the signboard as a flat and unnatural overlay that lacks physical integration with the window frame. In contrast, Qwen-Image-2.0 is the only model that simultaneously achieves high-fidelity text rendering on the signboard while preserving a photorealistic atmosphere through accurate material textures and natural lighting consistency. In the second example, NanoBanana Pro hallucinates large and incorrect numbers ("1680") directly on the train body, violating the textual constraints specified in the prompt; Qwen-Image-2512 fails to apply the required extreme motion blur to the signboard, leaving text unnaturally distorted; Wan2.7 Pro mistakenly renders Chinese on the train; and Seedream 5.0 Lite not only produces overly smooth hair and skin textures, but also renders the numeral "1" perfectly legible and thereby disrupting the physical realism. By comparison, Qwen-Image-2.0 can successfully generate strong horizontal motion blur on the train and correctly position the American flag decal, while preserving the warm artificial lighting and intimate emotional focus on the couple.

### 5.3 Qualitative Results on Image Editing

For TI2I editing, we evaluate Qwen-Image-2.0 on complex Chinese text rendering and identity preservation across single-image and multi-image editing tasks, with examples shown in Figures 16 and 17.

Complex text rendering Figure 16 presents a qualitative comparison of complex Chinese text rendering across different models. In the first example, Qwen-Image-Edit-2511 and NanoBanana Pro render the characters at an excessively small scale, thereby disrupting the visual balance with the landscape; Wan2.7 Pro erroneously duplicates the poem by rendering two separate copies within the same image; and Seedream 5.0 Lite exhibits a character-level error, miswriting one character in the opening line of the poem. In contrast, only Qwen-Image-2.0 produces a layout consistent with the traditional ti-hua-shi (poem-on-painting) aesthetic, featuring an appropriate font scale, vertical right-to-left orientation, and harmonious placement within the negative space of the sky, while simultaneously preserving character-level accuracy. In the second example, which contains a longer 40-character poem with multiple rare and structurally complex characters, the baseline models exhibit clear failures: NanoBanana Pro reorders the couplets, disrupting the canonical line sequence of the poem; Seedream 5.0 Lite fragments the poem into disjoint columns that break the original reading order; and Qwen-Image-Edit-2511 produces text that is barely legible at the rendered scale. Remarkably, Qwen-Image-2.0 is the only model that simultaneously preserves character-level accuracy, the canonical line order, and a coherent vertical composition.

Identity preservation Figure 17 provides a qualitative comparison of identity preservation across models on both single-image and multi-image editing tasks. In the first example, the edit requires placing a carrot and a tissue in front of the cat from the first image while transferring the hat from the second image onto its head. The baseline models exhibit evident failures: Qwen-Image-Edit-2511 changes the cat's fur color and pattern; Wan2.7 Pro modifies the cat's original posture; Seedream 5.0 Lite incorrectly places the carrot and tissue behind the cat; and NanoBanana Pro renders the inserted objects with insufficient realism. In contrast, only Qwen-Image-2.0 preserves the cat's identity while accurately satisfying the editing instructions. In the second example, the task is to generate a realistic Swiss outdoor scene in which a Colombian painter paints the figure from the input image. The baseline models again fail in different ways: Qwen-Image-Edit-2511 omits the subject being painted; Wan2.7 Pro changes the painter's ethnicity and produces a female figure that no longer resembles the input; Seedream 5.0 Lite places the easel inconsistently; and NanoBanana Pro renders the subject with substantially different facial features and posture. By comparison, Qwen-Image-2.0 uniquely preserves the subject's facial identity, sunglasses, and distinctive cardigan pattern while correctly composing the multi-element scene, demonstrating strong capability for precise object-level editing without compromising visual consistency.

一幅水墨设色长卷风格中国画。画面中央偏右绘一位魏晋风度的文人雅士，身着宽袖素色交领袍服，头戴小冠，跽坐于兰亭水畔青石之上，左手轻抚膝前古琴，右侧远景为会稽山阴连绵青黛山峦，山间隐现曲径与飞檐亭角；近景溪水蜿蜒，留白处氤氲水气。画面自上而下、自右向左用王羲之小楷写着“永和九年，岁在癸丑，暮春之初，会于会稽山阴之兰亭，修禊事也。群贤毕至，少长咸集。此地有崇山峻岭，茂林修竹，又有清流激湍，映带左右，引以为流觞曲水，列坐其次。虽无丝竹管弦之盛，一觞一咏，亦足以畅叙幽情。是日也，天朗气清，惠风和畅。仰观宇宙之大，俯察品类之盛，所以游目骋怀，足以极视听之娱，信可乐也。夫人之相与，俯仰一世。或取诸怀抱，悟言一室之内；或因寄所托，放浪形骸之外。虽趣舍万殊，静躁不同，当其欣于所遇，暂得于己，快然自足，不知老之将至。及其所之既倦，情随事迁，感慨系之矣。向之所欣，俯仰之间，已为陈迩，犹不能不以之兴怀，况修短随化，终期于尽！古人云，死生亦大矣。岂不痛哉！每览昔人兴感之由，若合一契，未尝不临文嗟悼，不能喻之于怀。固知一死生为虚诞，齐彭殇为妄作。后之视今，亦犹今之视昔，悲夫！故列叙时人，录其所述，虽世殊事异，所以兴怀，其致一也。后之览者，亦将有感于斯文。”

GPT-Image-2  
![](images/5606059071db1f605bd79978f08aa0fe12ec618d262d3456f2f93054b3fd3930.webp)

修禊事也
永和九年，岁在癸丑，柔柔把范说踏少会于会稽山
附山不僚与来至梵出端中其以傳童様，某枝幸富
東春對直徒說說筆成丹景無棣消东活為之昨深
寫望兄執車奉福山相殺先上落春法神邊事其興
沫顏讀事與，有告持上安回之和典作

Wan2.7 Pro  
NanoBanana Pro  
![](images/2862470c6052f1b5bdae9b47ea3e3492e0110b96ef7b34f00dd16531185bdd8a.webp)  
Seedream 5.0 Lite

Qwen-Image-2512  
![](images/c480c8810d1de2e2aff237109136d385a14e46f960c84d6feb4b0f232cc41dde.webp)  
Qwen-Image-2.0

![](images/d1ddbd39cf4d31f0387060f46b083d840a7f7d6514de9ece680518b90827f706.webp)

![](images/c83e9b519d038ecd397c601c0b80a9e69281ff68589a6c2dbcdddb96eb99a11a.webp)

![](images/5766bd8215e05c4b896435d6cd6ff573242c101de04e8bd3a7fe77dc8b50fc49.webp)

冬日北京的都市街景，青灰瓦顶、朱红色外墙的两间相邻中式商铺比肩而立，檐下悬挂印有剪纸马的暖光灯笼，在阴天漫射光中投下柔和光晕，映照湿润鹅卵石路面泛起细腻反光。左侧为书法店：靛蓝色老旧的牌匾上以遒劲行书刻着"文字渲染"。店门口的玻璃上挂着一幅字，自上而下，用田英章硬笔写着"专业幻灯片\n 中英文海报\n 高级信息图”，落款印章为'1k token'朱砂印。店内的墙上，可以模糊的辨认有三幅竖排的书法作品，第一幅写着"阿里巴巴"，第二幅写着"通义千问"，第三福写着"图像生成"。一位白发苍苍的老人背对着镜头观赏。右侧为花店，牌匾上以鲜花做成文字"真实质感"；店内多层花架陈列红玫瑰、粉洋牡丹和绿植，门上贴了一个圆形花边标识，标识上写着"2k resolution"，门口摆放了一个彩色霓虹灯，上面写着"细腻刻画 人物 自然 建筑"。两家店中间堆放了一个雪人，举了一老式小黑板，上面用粉笔字写着"Qwen-Image-2.0 正式发布"。街道左侧，年轻情侣依偎在一起，女孩是瘦脸，身穿米白色羊绒大衣，肉色光腿神器。女孩举着心形透明气球，气球印有白色的字："生图编辑\n二合一"。里面有一个毛茸茸的卡皮巴拉玩偶。男孩身着剪裁合体的深灰色呢子外套，内搭浅色高领毛衣。街道右侧，一个后背上写着"更小模型，更快速度"骑手疾驰而过。整条街光影交织、动静相宜。

GPT-Image-2  
NanoBanana Pro  
Qwen-Image-2512  
![](images/2313c80a373c7edb6086da1074473ac4c70b1cb248d13c1ad651e27121afa7d4.webp)  
Figure 13: Qualitative comparison of text rendering results.

这张照片捕捉了在一个温馨的室内环境中（似乎是一家传统的英国酒吧或乡村餐厅），一对老年夫妇正在隔着木桌愉快交谈的真实生活瞬间。画面采用平视视角，融合了从左侧窗户透入的自然光和右侧台灯散发的暖黄色人造光，营造出一种舒适、亲昵的氛围。按照从左到右、从后到前的顺序观察：画面的左后方是一扇带有白色窗框和多个矩形格栅的窗户。紧贴窗户放置着一块黑底白字的营业告示牌，大部分文字清晰可见，小部分被男士的头部遮挡。上面依次印有醒目的大字“FOOD”，接着是“SERVED”（D被遮挡）、“DAILY”和时间“12-8PM”。在下方较小的字体写着“LUNCH & DINNER”（R被遮挡）和“& BREAKFAST”。在窗户右侧，悬挂着一面带有绿叶和暗红色碎花图案的浅色窗帘，窗帘被一根粗壮的麻花状绳索系带束起。画面的中景是两位相对而坐的老人。左侧是一位肤色白皙的老年男士，他头部微秃，两侧留有灰白色的短发，鼻梁上架着一副深色细框的椭圆形眼镜。他内搭白色圆领T恤，外穿一件深海蓝色的四分之一拉链针织毛衣。他正转头看向右侧的女士，脸上洋溢着灿烂而真诚的笑容。右侧坐着一位同样肤色白皙的老年女士，留着一头短而卷曲的银白色头发。她身穿一件浅灰色的长袖毛衣，毛衣的胸前和肩部点缀着许多闪亮的亮片装饰。她佩戴着小巧的耳钉和一条纤细的金色项链。她的右手自然地搭在桌面上，左手捏着高脚杯的杯柄，正侧过头温柔地注视着男士，面带慈般的微笑。在女士身后的背景的一面由不规则的浅棕色和灰褐色粗糙石块砌成的质朴石墙。墙上悬挂着几幅镶有黑色画框的装饰画：左上角是一幅黑白风景照片；右上角边缘仅露出画框的一角；右下方的一幅画中清晰地印有大写字母“WOODS”以及类似葡萄园的风景图案。在画框的右下方，放置着一盏复古台灯，台灯具有黄铜色的金属雕花底座，顶部是有红白相间垂直条纹的百褶圆锥形灯罩，散发出温暖的黄色光芒。在画面的前景，即两人面前的水平横向拼接木纹餐桌上：左侧边缘隐约可见一个黑色的物体（可能是帽子或衣物的一角）；男士的前方放置着一个高挑的透明直筒玻璃啤酒杯，杯中液体已基本饮尽，杯壁和底部残留着白色的啤酒泡沫，杯子底部垫着一个方形的纸质杯垫；女士的手中端着一杯装有浅黄色白葡萄酒的透明高脚杯，杯子下方同样垫着一个方形纸质杯垫；在女士手臂右侧的木桌面上，还平放着一副折叠起来的深色方框老花眼镜。

GPT-Image-2  
![](images/adce09d46558087a2c9691976eb2a61cb5f6e0787fec8ea49ffd18b771765802.webp)

NanoBanana Pro  
![](images/eeebd7a59aa39be7c1c276174569cdfa16eee4dc6b1c04425d584dec2c4af88a.webp)  
Wan2.7 Pro

Qwen-Image-2512  
![](images/c800659a4e7fc7aa476e0452c967a26361408408027c3a19b332c1e9e8ca86cc.webp)

![](images/2dbe67a85fc97d60510813faba30b545a4911408cd8ce3d0d96f315b09ca4962.webp)

Seedream 5.0 Lite  
![](images/3b04985a00486881f71af308ff031c2aea7cac65dad04df17095610a87899a20.webp)

Qwen-Image-2.0  
![](images/c45be2205bd4916a21545620b3a25e1f217c8be9390337e9cd3b18f9e2a91671.webp)  
画面呈现的是地铁站台上的一对老年夫妇深情相拥的半身特写。这对夫妇位于画面的视觉中心位置，处于静止状态，与背景中高速驶过的地铁列车产生强烈的动静对比。画面偏左侧是一位老年白人女性。她留着红棕色的微卷短发，侧脸紧紧贴在男士的胸前，双眼微闭，嘴角带着安详、幸福的淡淡微笑。她的左耳可见戴着一颗小巧的银色耳钉。她身穿一件深棕色的厚实冬季棉服，内搭浅色带领衬衫。她的右臂环抱着男士的背部，手背上有着岁月留下的皱纹。画面偏右侧是一位老年白人男性。他头戴一顶灰褐色的平顶报童帽，身穿深蓝黑色的横纹绗缝轻薄羽绒服，内穿浅色系扣衬衫。他面带慈祥的微笑，面部皮肤布满皱纹，头部微低，脸颊与女士的头部轻轻相贴。他的左手搂着女士的肩膀后侧。在两位老人的胸前位置，男士的右手正握着一束白色的雏菊，花瓣洁白，花蕊呈黄色，带有绿色的长楼。他们的身后是一辆正在快速行驶的地铁列车，银灰色的金属车身占据了画面中上部的大部分背景。由于列车的快速移动，车窗和车身上的反光形成了明显的水平方向运动模糊（Motion Blur）效果。透过右侧模糊的车窗，可以隐约看到车厢内部有乘客的身影。在列车车身的右上方，贴有一面美国国旗的贴花标志（包含红白条纹与蓝色星区）。在国旗贴花正上方的一个黑色矩形指示牌内，包含模糊的白色字符，其中依稀可辨认出[地铁车厢外部右侧黑底指示牌]“1”(车厢标识/路线指示)，其余字符因极度的运动模糊而无法读取。画面的最底部边缘，可以看到地铁站台边缘特有的黄色盲道纹理，表面布满凸起的圆点。整体光线呈现出地下车站特有的温暖而略带暗沉的人造光质感。摄影采用了中心构图和抓拍的手法，通过背景的模糊和前景人物的清晰定格，营造出一种跨越时间流逝的浪漫、温馨且感人的情感氛围。

GPT-Image-2  
NanoBanana Pro  
![](images/7351cdf22849f6109c7c38a095400371ac93207361adae53f703024072c2bf68.webp)  
Qwen-Image-2512  
Figure 14: Qualitative comparison of portrait generation results.

Input Prompt

这是一幅写实风格的夜间街景摄影作品，主要聚焦于一家明亮的便利店门外的四个年轻人。画面整体色调呈现便利店内部冷白光与街道暖橘色路灯的冷暖对比，地面湿润，有明显的积水反光，营造出一种夏夜雨后闲散的市井氛围。在画面左上角及顶部，是便利店的店面招牌，招牌带有标志性的蓝绿配色边缘、右侧侧面灯箱上清晰可见蓝色的“便利店”字样。便利店采用大面积透明玻璃橱窗，内部灯火通明，透过玻璃可以看见货架上整齐排列的各种饮料和零食。门框上方贴有一块底蓝白字的门牌，上面写着数字“110”。一扇玻璃门向外敞开，门上贴着一张带有清凉水花图案的夏日促销海报，海报正中央印着蓝色大字“冰爽一夏F”。在便利店门外的左侧，摆放着两个黑色的大号垃圾桶，垃圾桶前方和旁边放置着把西包的塑料背椅。四名年轻的亚洲男性正在此处休息交谈。最左侧的男子坐在白椅子上，侧身朝向画面右侧。他留着黑色短发，戴着黑框眼镜，身穿纯色黑短袖T恤和卡其色短裤，脚穿黑色运动鞋。他双手抱胸，姿态放松，正注视着另外几人。他的椅子脚边地面上放着一瓶透明的矿泉水。坐在他右侧另一把白椅子上的男子，身穿黑色短袖T恤、黑色长裤和黑白相间的运动鞋。他身体前倾，双手握着一瓶透明的矿泉水瓶，视线同样投向右侧站立的人。站在中间偏右的男子正低头专注地看着双手握着的智能手机。他留着稍长的黑发，戴着眼睛，身穿红色短袖T恤、T恤左胸处竖排印着黑色的“武当山”字样，下身穿宽松的米色休闲裤和厚底白色运动鞋。他的左手除了拿着手机，还顺便夹着一瓶橙色的饮料。最右侧站立的男子正面对着坐着的两人。他留着黑色短发，身穿黑白相间的格子长袖衬衫、内搭深色衣服、下穿宽松的蓝色牛仔裤和黑白运动鞋。他的左手拿着一瓶橙黄色的饮料，右手提着一个透明塑料袋，袋子里几乎装着几根香蕉。画面的下半部分是铺着方形地砖的人行道。地面因潮湿而大面积反光，倒映着人物和灯光。靠近路缘石的地方散落着一些杂物，包括一个半空的橙黄色饮料瓶。画面的右侧背景延伸至街道，路边种满高大的树木，在暖橙色路灯的照射下呈现暗金色调。人行道边缘停放着一排蓝色的共享单车。远处隐约可见停放的汽车和路灯，进一步丰富了城市夜晚的街头生活气息。

GPT-Image-2  
![](images/e955f8521bbd49fccb9842b4a7125b49abcd40100d7c4248372d3e7366c543b4.webp)

NanoBanana Pro  
![](images/d7b6b5796c127ed2caecf07530f3b424c8a91e3506d24000367b47e2dadab9cd.webp)

Qwen-Image-2512  
![](images/9f876ad8d9e41b92aebf2444ad25fb7a26ac5c69526fd60438e4fd0c41033438.webp)

Wan2.7 Pro  
![](images/d1ae021341f4ae259a41364be80aeacec76bcad5f753820414248aca776829df.webp)

Seedream 5.0 Lite  
![](images/51424e3764c061c9170dd4fc16bd1bd2bf2650d34d953db19128900d4f095597.webp)

Qwen-Image-2.0  
![](images/9b1fd650174ac90f6adbd714c6c75988fda7a7b454e3068d304d55aa3049bfe6.webp)  
这是一张在家庭厨房拍摄的室内生活纪实照片。画面主体是一位正在炒菜的亚洲中年女性，位于画面中央偏左。她肤色偏黄，黑色长发在脑后随意地搅成一个发髻，用黑色发圈固定。她身穿一件浅色短袖寸恤，衣服上布满粉色和绿色的碎花图案。外面系着一条深棕色的挂脖围裙，围裙的胸前边缘和腹部口袋边缘拼接了黑白细格纹面料。在围裙的腰部位置，印有金色的圆形Logo（形似建筑或字母组合）以及文字，从上至下分别为中文字体“中国建设银行”（品牌名称）、稍小的英文字体“China Construction...”（英文名称，因衣物褶皱略显不全）以及行书风格的中文字体“在您身边”（宣传语）。女子的身体微微前倾，视线专注地看着右下方的炒锅。她的双手正握着一把黑色的长柄锅铲，在燃气灶上的黑色中式铁锅里翻炒食物。锅内装满了正在烹饪的菜肴，主要由绿色的线椒段和褐色的肉丝组成。厨房的环境充满了浓厚的生活气息。右上方安装着一台不锈钢与黑色相间的抽油烟机。背景墙面铺贴着白色的方形瓷砖，瓷砖缝隙中可见长期使用的痕迹。墙面上固定着一排木质刀架，上面插放着多把黑色刀柄的菜刀，刀架下方的挂钩上悬挂着金属汤勺、漏勺、剪刀等厨具，以及一个透明塑料袋和个人挂在稍高处的编织小篮子。灶台右侧的台面上拥挤地摆放着各种调料瓶，包括红盖、黄盖的酱油瓶、油瓶等，旁边还有一个沾有食物残渣的白色瓷盘。画面左侧是水槽区域，灰白色的斑点台面上放着一瓶绿色的洗洁桶，瓶方可见红底白字的“立白”（品牌名称）字样。水槽内堆放着几个待洗的碗碟。水槽方是灰绿色的橱柜门，带有银色的竖向拉手。左侧背景是一扇带有铝合金边框的磨砂玻璃推拉门。画面右下角的前景处，放置着一个装满淡黄色细丝状蔬菜（疑似包菜丝或土豆丝）的透明塑料袋。整张照片采用平视视角，光线主要来自室内的顶灯，色调偏暖，色彩真实自然，没有经过明显的滤镜处理，生动地捕捉了日常家庭烹饪的真实瞬间。

Input Prompt

GPT-Image-2  
![](images/fc2e903fe2c58e7a32789351f879f8948c8848d0823658075d651a7cbbdee2c4.webp)

NanoBanana Pro  
![](images/38b9c2165af5a61220bceb1fc50c78c17567430f4d0f66cb747439cf9bf97b86.webp)

Qwen-Image-2512  
![](images/93d21bbe16878a8fc9a0904b32a0c62677dea93c89828948cc6d3d04c2a70a77.webp)

Wan2.7 Pro  
![](images/8c0638097ac09880a8dc356059c5b741ce00eeeafab5f8c22075fcc92629d571.webp)

Seedream 5.0 Lite  
![](images/30fa31a98c39fd051d458acdd81eded6e5acc39e196b8162c5e43166ab80c8df.webp)

Qwen-Image-2.0  
![](images/03fcc67bbac48a02b0b6635e07496da8258b31fd65f506fc02eaf00624a5732f.webp)  
A photorealistic vertical 9:16 smartphone screenshot of a TikTok-style short video app. SCENE: Inside a subway carriage under bright cool-white fluorescent lighting. Center: a young East Asian man sitting, looking down at his phone. Fair skin, thick fluffy black wavy hair with a middle part, delicate features, high nose bridge, calm focused expression. Wearing a black zip-up casual jacket with thin white stripe accents on shoulders and sleeves, white crew-neck tee underneath, dark blue vintage-wash jeans, silver ring pendant necklace, white wireless earbud in left ear. Holding a dark-cased smartphone. Large black nylon/canvas backpack with creased texture rests on his lap. Left: young East Asian woman in a light beige baseball cap, light blue medical mask, pale yellow-white long-sleeve collared shirt, long straight black hair, leaning slightly forward looking down. Right edge: standing passenger in a gray long-sleeve shirt gripping a vertical brushed-silver metal handrail. Dark subway window behind the man shows a faint reflection of a person wearing glasses. Seats feature bright green and white streamlined plastic edges. Medium shot, sharp focus on the male subject, subtle background bokeh, candid urban commute aesthetic. UI OVERLAYS (Exact TikTok layout): Top status bar: "23:17" (left), signal/Wi-Fi/battery "95%" (right). Top nav bar: "Local | Shenzhen | Following | Shop | For You" (white sans-serif), magnifying glass search icon (far right). Top-left: red red-packet/gift icon. Top-right: gray "x" close button. Right vertical interaction bar: black circular avatar (wearing glasses) with red "+" below, white heart icon + "83K", white comment bubble + "5210", white bookmark star + "12K", white curved share arrow + "27K", bottom spinning vinyl music disc. Bottom-left info area: "@SubwayEncounter", gray "Photo" badge, "Shenzhen Line 1 #", "#ShenzhenSubway #HandsomeGuy #Line1", "2024-11-21 16:24 IP: Guangdong" (gray small text), scrolling music bar with green "Listen on App >" badge + "Love You So - The King Khan Show". Bottom navigation bar: "Home", "Friends", "+" inside a white rounded rectangle, "Inbox" with red notification badge "99", "Profile". High-resolution UI mockup style, realistic screen spacing and interface proportions.

Input Prompt  
GPT-Image-2  
![](images/dfb10a0f6a295ddd7bf32f9925a682ac45cf2ecccf812a6227c660ef3241a7d3.webp)

NanoBanana Pro  
![](images/18cb07d6be1ab614205408e59e815a6631da87270b80e8b8f61f0a65535ab77e.webp)

Qwen-Image-2512  
![](images/ffeabce7db612f8092710d3f6a3a8a32cb3b9848b0fb9608897b3007dfefbf29.webp)

Figure 15: Qualitative comparison of portrait generation results.  
Wan2.7 Pro  
![](images/32093dae5bc0f35de4c40a126c2487c940aa49d1c4bd6926d6ded5947f53426d.webp)

Seedream 5.0 Lite  
![](images/eebca72a04954b22a420a894783f1c5f6555ef9e13c1a931cf8eb95c9f607168.webp)

Qwen-Image-2.0  
![](images/41c7f0cf4d699fce62d2e577ba1a65ca3d4246f052681cafdcaead85fbb3e130.webp)

Input Prompt

Add the following poem to the image: “日照香炉生紫烟，遥看瀑布挂前川。飞流直下三千尺，疑是银河落九天。”

![](images/62fea245cca711b836af459257d594f87310373027916ebe8c9a7d0252561ead.webp)  
Add the following poem to the image:
“单车欲问边，属国过居延。征蓬出汉塞，归雁入胡天。大漠孤烟直，长河落曰圆。萧关逢候骑，都护在燕然。”

![](images/9420ffcf46caaf4d2cca4705d005ab78c189737daa5627085f6797dd11107d21.webp)  
Figure 16: Qualitative comparison of complex Chinese text rendering in an image editing task. Qwen-Image-2.0 demonstrates superior accuracy and aesthetic quality, and is the only model capable of rendering classical Chinese poetry both accurately and aesthetically.

Input Prompt

Add a carrot and a tissue in front of the cat in the first picture, with the carrot on the left and the tissue on the right. Then put the hat from the second picture on the cat's head, keeping the cat's expression and posture unchanged.

Input Image  
Qwen-Image-Edit-2511 Wan2.7 Pro Seedream 5.0 Lite NanoBanana Pro Qwen-Image-2.0  
![](images/8c61f5bf579ac8e176b8d76826c7f7d6a5642187dde31fac8042c86f3d4003e0.webp)  
Input Prompt  
Create a realistic Swiss outdoor scene where a Colombian painter is painting a figure in the image. The painter sits at his easel, while the figure in the image sits opposite him being painted. The environment should be vibrant, natural, and sunny—such as a riverbank or a lively outdoor setting. The overall style must be completely realistic.

Input Image  
![](images/05d294a42aac24ab4f5dfd88b8a25bce1a6d0cf91785907ab664972f99bd048c.webp)

Qwen-Image-Edit-2511  
![](images/c3837e4827aad5e26afeea2bb09951bc2223794c18152b178e0923f9ee0ad4c8.webp)

Wan2.7 Pro  
![](images/9768307348af617bac77cb0061c7cf2cdb88bbc7f2dea9e67fb693ac68888374.webp)

Seedream 5.0 Lite  
![](images/9d9fa3886b6933c65ae3ef598c71a1c998629910acb4eba2f6fc9360a47cfee2.webp)

NanoBanana Pro  
![](images/1d4e73e75822a57d432a36693f84f3b4921d2706a6287f533564ae770ae54d6a.webp)

Qwen-Image-2.0  
![](images/bb7b8d723eb6fd02afa9fc8b8812e0a9c77803c8da50763f7aec2e78fc67dacf.webp)  
Figure 17: Qualitative comparison of identity preservation. In both single-image and multi-image editing tasks, Qwen-Image closely follows user instructions while maintaining fine-grained object details, including facial expressions, posture, and overall appearance. These results highlight its strong capability for precise object-level editing without sacrificing visual consistency.

![](images/9b1e5813701ad88d605070ac00192c11b44fdcbc551cabeaad024730ef4989b7.webp)  
Figure 18: Visualization of multilingual rendering by Qwen-Image-2.0.

When the Sun Sets, The Wild Wakes Up

A family-friendly journey into Mandai's magical nocturnal world

![](images/a399df46d395bc42f606ab3ed5f365aa99636e66e92942128195f8c415c5aadd.webp)  
Mandai Wildlife Reserve

Evening shifts reveal wild life

Soft lighting mimics natural moonlight

Family twilight walks turn curiosity into lasting conservation.

![](images/4f82f96ae26c6ff8c48dc1971fa881f86cc40c2ff2289b195100e4abde82cf32.webp)  
Schedule flip reveals nocturnal life

Soft Light Awakens Wildlife

Bounce warm light upward

Harsh spotlights cause stress. Upward fixtures reflect light through leaves, creating a soft canopy glow.

![](images/e0568b2cf4d4a7546b33829c2bb2bbe84dada657ba8c6c9a8185ad82e1a41e1c.webp)  
Direct Glare  
Canopy Bounce

Safe paths guide night walks

Lighting mimics gentle moonlight

Moonlight-style lights keep habitats calm while revealing subtle behaviors.

Four paths create safe access

![](images/a7d79bf46d3bcde4f740167300ffd98709238b06d0f2978dc8060bd241b2cabb.webp)  
4 themed trails

Gentle Lights Honor Rhythms

Focus Light Downward Amber filters and baffles block glare.

Build Quiet Respect
Quiet viewing fosters lasting stewardship.

Preserve Natural Habits
Species hunt and glide undisturbed.
Rhythms Uninterrupted

![](images/98085f6f981cddeb47cf38108285dc9d9cec5b0dbbe340ca6cac2ceae28867c9.webp)

![](images/fd696dc4573d49a63adb80e31ecfb51bde36012af980123d07a05ce92cdd5718.webp)  
Tiered seating and barriers maintain a fifteen-meter buffer, keeping wildlife calm.

Nature Meets Safety Up Close

Respectful viewing zones

Keepers trigger natural foraging Scent trails and puzzle feeders mimic wild foraging, safely engaging kids.

![](images/db3185e116e66984b70ce9669d6efea7e0dbc060c1c1563cf9f515cc56d83841.webp)  
Fifteen-meter safe distance

![](images/f0fa3b8c6abb98f66c90a96fae6cf16fbc2e44bd35bbfda1ce1d4449b3ccb24a.webp)

Stories shape family bonds

Folklore bridges generations Guided soundscapes and reverse lighting spark curiosity while protecting wildlife rhythms.

![](images/9e206ab32099315329df93299d86c28360cb6195735b2e94322210ee89250cb6.webp)

Evening meals slow the pace

Shared tables let families reflect on discoveries, turning excitement into lasting bonds.

![](images/0c50a2a1deba96cff18dbf23f4b1117481d31d1ecada4873b64a0a7a659b594b.webp)  
Breeding coaxes species back Teams track eggs in nurseries. Animals follow care pathways Diets and monitoring guide release.  
Health Check → Custom Nutrition → Enrichment Play → Soft Release

Breeding saves night species.

Restoration rebuilds habitats Canopy recovery boosts wild success.

![](images/c5ee0576597e0088c1b399497469ac7b825a8e47d6eda7717df5769a7e673be1.webp)

![](images/27168d766274499ea9cafbfbef3e164aef340265c955732561047d16423a9451.webp)

Smart prep ensures comfort.

Arrive early to catch twilight.

Arrive forty minutes early. Pathways illuminate safely as dusk falls. Arrive before 19:00

Layer up for quiet trails.

Wear three breathable fabrics. Rubber soles cut noise, protecting habitats.

![](images/5f5ccaf3e8c792734443a0c077011ffcc2029f0ede55b2fa63e690678a78181b.webp)

Night visits spark respect

Gentle lighting shifts curiosity to awe Families spot quiet birds. Each moment teaches patience.

![](images/4a2f154b32a2562c613d8dfeff5e9c0c797c19a2d17601a041768c938d71091d.webp)  
![](images/54512447943752853f3203defba3c639d278672a9e4c8ecefc75672cd21d4057.webp)  
Park programs inspire global action
Simple choices reduce light pollution. Wonder becomes advocacy.

Figure 19: Visualization of slide generation by Qwen-Image-2.0.

## 6 Conclusion

In this work, we present Qwen-Image-2.0, a versatile image generation foundation model that supports both T2I generation and instruction-based image editing within a single framework. By combining a strong multimodal encoder, an efficient MMDiT backbone, and a high-compression VAE, Qwen-Image-2.0 addresses several key challenges in real-world image generation, including long-text rendering, multilingual typography, high-resolution photorealism, complex instruction following, and inference efficiency. We hope Qwen-Image-2.0 provides a strong foundation for future research and practical deployment of general-purpose image generation systems.

## 7 Authors

Core Contributors $^{1}$: Bing Zhao, Chenfei Wu, Deqing Li, Hao Meng, Jiahao Li, Jie Zhang, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kuan Cao, Kun Yan, Liang Peng, Lihan Jiang, Niantong Li, Ningyuan Tang, Shengming Yin, Tianhe Wu, Xiao Xu, Xiaoyue Chen, Xihua Wang, Yan Shu, Yanran Zhang, Yi Wang, Yilei Chen, Ying Ba, Yixian Xu, Yujia Wu, Yuxiang Chen, Zecheng Tang, Zekai Zhang, Zhendong Wang, Zihao Liu, Zikai Zhou

Contributors $^{2}$: An Yang, Chen Cheng, Chenxu Lv, Dayiheng Liu, Fan Zhou, Hantian Xiong, Hongzhu Shi, Hu Wei, Huihong Zhao, Ivy Liu, Jianwei Zhang, Jiawei Zhang, Kai Chen, Kang He, Levon Xue, Lin Qu, Linhan Tang, Luwen Feng, Minggang Wu, Minmin Sun, Na Ni, Rui Men, Shuai Bai, Sishou Zheng, Tao Lan, Tianqi Zhang, Tingkun Wen, Wei Wang, Weixu Qiao, Weiyi Lu, Wenmeng Zhou, Xiaodong Deng, Xiaoxiao Xu, Xinlei Fang, Xionghui Chen, Yanan Wang, Yang Fan, Yichang Zhang, Yixuan Xu, Yu Wu, Zhiyuan Ma, Zhizhi Cai

## References

Niket Agarwal, Arslan Ali, Maciej Bala, Yogesh Balaji, Erik Barker, Tiffany Cai, Prithvijit Chattopadhyay, Yongxin Chen, Yin Cui, Yifan Ding, et al. Cosmos world foundation model platform for physical ai. arXiv preprint arXiv:2501.03575, 2025.

Arena AI. Arena ai leaderboard, 2025. URL https://arena.ai/leaderboard.

Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025a.

Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025b.

BlackForest. Flux. https://github.com/black-forest-labs/flux, 2024.

Huanqia Cai, Sihan Cao, Ruoyi Du, Peng Gao, Steven Hoi, Zhaohui Hou, Shijie Huang, Dengyang Jiang, Xin Jin, Liangchen Li, et al. Z-image: An efficient image generation foundation model with single-stream diffusion transformer. arXiv preprint arXiv:2511.22699, 2025.

Siyu Cao, Hangting Chen, Peng Chen, Yiji Cheng, Yutao Cui, Xinchi Deng, Ying Dong, Kipper Gong, Tianpeng Gu, Xiusen Gu, et al. Hunyuanimage 3.0 technical report. arXiv preprint arXiv:2509.23951, 2025.

Huiwen Chang, Han Zhang, Lu Jiang, Ce Liu, and William T Freeman. Maskgit: Masked generative image transformer. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 11315–11325, 2022.

Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, and Zhenguo Li. Pixart-alpha: Fast training of diffusion transformer for photorealistic text-to-image synthesis. In International conference on learning representations, volume 2024, pp. 57611–57640, 2024.

Junyu Chen, Han Cai, Junsong Chen, Enze Xie, Shang Yang, Haotian Tang, Muyang Li, and Song Han. Deep compression autoencoder for efficient high-resolution diffusion models. In International Conference on Learning Representations, volume 2025, pp. 96539–96560, 2025.

Mark Chen, Alec Radford, Rewon Child, Jeffrey Wu, Heewoo Jun, David Luan, and Ilya Sutskever. Generative pretraining from pixels. In International conference on machine learning, pp. 1691–1703. PMLR, 2020.

Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. Imagenet: A large-scale hierarchical image database. In 2009 IEEE conference on computer vision and pattern recognition, pp. 248–255. Ieee, 2009.

Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In Forty-first international conference on machine learning, 2024.

Yu Gao, Lixue Gong, Qiushan Guo, Xiaoxia Hou, Zhichao Lai, Fanshi Li, Liang Li, Xiaochen Lian, Chao Liao, Liyang Liu, et al. Seedream 3.0 technical report. arXiv preprint arXiv:2504.11346, 2025.

Zhengyang Geng, Mingyang Deng, Xingjian Bai, J Zico Kolter, and Kaiming He. Mean flows for one-step generative modeling. arXiv preprint arXiv:2505.13447, 2025.

Lixue Gong, Xiaoxia Hou, Fanshi Li, Liang Li, Xiaochen Lian, Fei Liu, Liyang Liu, Wei Liu, Wei Lu, Yichun Shi, et al. Seedream 2.0: A native chinese-english bilingual image generation foundation model. arXiv preprint arXiv:2503.07703, 2025.

Google. Nano Banana Pro. https://blog.google/innovation-and-ai/products/nano-banana-pro/, 2025.

Jian Han, Jinlai Liu, Yi Jiang, Bin Yan, Yuqi Zhang, Zehuan Yuan, Bingyue Peng, and Xiaobing Liu. Infinity: Scaling bitwise autoregressive modeling for high-resolution image synthesis. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 15733–15744, 2025.

Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. arXiv preprint arXiv:2207.12598, 2022.

Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. Advances in neural information processing systems, 33:6840–6851, 2020.

Tencent HY. HunyuanImage-2.1. https://github.com/Tencent-Hunyuan/HunyuanImage-2.1, 2025.

JD Joy Future Academy. JoyAI-Image: Awakening Spatial Intelligence in Unified Multimodal Understanding and Generation. https://github.com/jd-opensource/JoyAI-Image, 2026.

Diederik P Kingma and Max Welling. Auto-encoding variational bayes. arXiv preprint arXiv:1312.6114, 2013.

Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, et al. Hunyuanvideo: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603, 2024.

Black Forest Labs. FLUX.2: Frontier Visual Intelligence. https://bfl.ai/blog/flux-2, 2025.

Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, et al. Flux. 1 kontext: Flow matching for in-context image generation and editing in latent space. arXiv preprint arXiv:2506.15742, 2025.

Zhimin Li, Jianwei Zhang, Qin Lin, Jiangfeng Xiong, Yanxin Long, Xinchi Deng, Yingfang Zhang, Xingchao Liu, Minbin Huang, Zedong Xiao, et al. Hunyuan-dit: A powerful multi-resolution diffusion transformer with fine-grained chinese understanding. arXiv preprint arXiv:2405.08748, 2024.

Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022.

Dongyang Liu, Peng Gao, David Liu, Ruoyi Du, Zhen Li, Qilong Wu, Xin Jin, Sihan Cao, Shifeng Zhang, Hongsheng Li, et al. Decoupled DMD: CFG augmentation as the spear, distribution matching as the shield. arXiv preprint arXiv:2511.22677, 2025.

Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Wanli Ouyang. Flow-grpo: Training flow matching models via online rl. Advances in neural information processing systems, 38:40783–40818, 2026.

Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. arXiv preprint arXiv:2209.03003, 2022.

Cheng Lu and Yang Song. Simplifying, stabilizing and scaling continuous-time consistency models. arXiv preprint arXiv:2410.11081, 2024.

Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, et al. Step-video-t2v technical report: The practice, challenges, and future of video foundation model. arXiv preprint arXiv:2502.10248, 2025.

Nanye Ma, Mark Goldstein, Michael S Albergo, Nicholas M Boffi, Eric Vanden-Eijnden, and Saining Xie. Sit: Exploring flow and diffusion-based generative models with scalable interpolant transformers. In European Conference on Computer Vision, pp. 23–40. Springer, 2024.

OpenAI. GPT Image 1.5. https://developers.openai.com/api/docs/models/gpt-image-1.5, 2025.

William Peebles and Saining Xie. Scalable diffusion models with transformers. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 4195–4205, 2023.

Dustin Podell, Zion English, Kyle Lacey, Andreas Blattmann, Tim Dockhorn, Jonas Müller, Joe Penna, and Robin Rombach. Sdxl: Improving latent diffusion models for high-resolution image synthesis. In International Conference on Learning Representations, volume 2024, pp. 1862–1874, 2024.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International conference on machine learning, pp. 8748–8763, 2021.

Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 10684–10695, 2022.

Axel Sauer, Frederic Boesel, Tim Dockhorn, Andreas Blattmann, Patrick Esser, and Robin Rombach. Fast high-resolution image synthesis with latent adversarial diffusion distillation. In ACM SIGGRAPH Conference, pp. 1–11, 2024a.

Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin Rombach. Adversarial diffusion distillation. In European Conference on Computer Vision, pp. 87–103, 2024b.

ByteDance Seed. Seedream 5.0 Lite. https://seed.bytedance.com/en/seedream5_0_lite, 2025.

Team Seedream, Yunpeng Chen, Yu Gao, Lixue Gong, Meng Guo, Qiushan Guo, Zhiyao Guo, Xiaoxia Hou, Weilin Huang, Yixuan Huang, et al. Seedream 4.0: Toward next-generation multimodal image generation. arXiv preprint arXiv:2509.20427, 2025.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Yang Song, Prafulla Dhariwal, Mark Chen, and Ilya Sutskever. Consistency models. In International Conference on Machine Learning, 2023.

Mingjie Sun, Xinlei Chen, J Zico Kolter, and Zhuang Liu. Massive activations in large language models. In First Conference on Language Modeling, 2024a.

Quan Sun, Qiying Yu, Yufeng Cui, Fan Zhang, Xiaosong Zhang, Yueze Wang, Hongcheng Gao, Jingjing Liu, Tiejun Huang, and Xinlong Wang. Emu: Generative pretraining in multimodality. In International conference on learning representations, volume 2024, pp. 12352–12380, 2024b.

Meituan LongCat Team, Hanghang Ma, Haoxian Tan, Jiale Huang, Junqiang Wu, Jun-Yan He, Lishuai Gao, Songlin Xiao, Xiaoming Wei, Xiaoqi Ma, et al. Longcat-image technical report. arXiv preprint arXiv:2512.07584, 2025.

Qwen Team. Qwen3.5: Accelerating productivity with native multimodal agents, February 2026. URL https://qwen.ai/blog?id=qwen3.5.

Keyu Tian, Yi Jiang, Zehuan Yuan, Bingyue Peng, and Liwei Wang. Visual autoregressive modeling: Scalable image generation via next-scale prediction. Advances in neural information processing systems, 37:84839–84865, 2024.

Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.

Jing Wang, Jiajun Liang, Jie Liu, Henglin Liu, Gongye Liu, Jun Zheng, Wanyuan Pang, Ao Ma, Zhenyu Xie, Xintao Wang, et al. Grpo-guard: Mitigating implicit over-optimization in flow matching via regulated clipping. arXiv preprint arXiv:2510.22319, 2025.

Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. arXiv preprint arXiv:2508.02324, 2025.

Tianhe Wu, Ruibin Li, Lei Zhang, and Kede Ma. Diversity-preserved distribution matching distillation for fast visual synthesis. arXiv preprint arXiv:2602.03139, 2026.

Jingfeng Yao, Bin Yang, and Xinggang Wang. Reconstruction vs. generation: Taming optimization dilemma in latent diffusion models. In Proceedings of the Computer Vision and Pattern Recognition Conference, pp. 15703–15712, 2025.

Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and Bill Freeman. Improved distribution matching distillation for fast image synthesis. In Advances in Neural Information Processing Systems, pp. 47455–47487, 2024a.

Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Fredo Durand, William T Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 6613–6623, 2024b.

Jiahui Yu, Yuanzhong Xu, Jing Yu Koh, Thang Luong, Gunjan Baid, Zirui Wang, Vijay Vasudevan, Alexander Ku, Yinfei Yang, Burcu Karagol Ayan, et al. Scaling autoregressive models for content-rich text-to-image generation. arXiv preprint arXiv:2206.10789, 2(3):5, 2022.

Biao Zhang and Rico Sennrich. Root mean square layer normalization. Advances in neural information processing systems, 32, 2019.

Kaiwen Zheng, Huayu Chen, Haotian Ye, Haoxiang Wang, Qinsheng Zhang, Kai Jiang, Hang Su, Stefano Ermon, Jun Zhu, and Ming-Yu Liu. Diffusionnft: Online diffusion reinforcement with forward process. arXiv preprint arXiv:2509.16117, 2025.
