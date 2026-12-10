---
id: qwen:wan-animate-2
title: Wan-Animate-2: Pushing the Application Boundaries of Character Animation
source_url: https://arxiv.org/abs/2608.06009
source_sha256: 06c720cab1411a4fafad791e7ce13132e7e3be70b56067e76dd807d6a2561a4b
ocr_sha256: 5bfd447902b9ba461e71b44b4fec3eec9e6b0a58f0bb8a5e959fd71554e8dc8b
---

# Wan-Animate-2: Pushing the Application Boundaries of Character Animation

Guangyuan Wang $^{*}$, Li Hu $^{*,\dagger}$, Dechao Meng $^{*}$, Zhongyi Zhang $^{*}$, Peng Zhang $^{*}$, Xindi Zhang $^{*}$, Mingyang Huang, Ruoshi Zhang, Ke Sun, Zhe Zhang, Xingjun Wang, Gang Cheng, Hai Xu, Bang Zhang $^{\ddagger}$

Tongyi Lab, Alibaba Group

\*Core Contribution, †Project Lead, ‡Sponsor

Character image animation remains a foundational yet challenging task in computer vision. Existing approaches can be broadly categorized into three paradigms: methods based on explicit motion representations suffer from extraction errors and identity drift; methods based on implicit motion features lose fine-grained dynamics through compression; and in-context learning approaches avoid intermediate representations but incur prohibitive computational costs. Furthermore, all current systems are designed for offline synthesis, unable to meet the real-time requirements of interactive applications such as digital avatars and live-streaming hosts. To address these limitations, we present Wan-Animate-2, an end-to-end character animation framework that directly consumes the driving video within a redesigned Diffusion Transformer. Our architecture achieves superior motion fidelity and identity preservation by eliminating intermediate motion extractors entirely. We further introduce text-driven viewpoint control that decouples the output camera perspective from the driving video—a capability rarely supported by prior character animation methods that rely on explicit motion representations. Beyond generation quality, we present Wan-Animate-2-Lite, an efficient variant that reduces inference latency to real-time thresholds through a three-stage training paradigm: teacher forcing pretraining with error buffer mechanism, and Self-Forcing distillation with chunk-wise backpropagation. This enables streaming character animation for interactive applications, opening new deployment scenarios that were previously infeasible. Qualitative evaluations and user studies demonstrate that Wan-Animate-2 achieves high-fidelity animation results across diverse characters and motion patterns. To foster further research and community development, we will release the Wan-Animate-2-Base model weights to the public. Project page: https://humanaigc.github.io/wan-animate-2/

## 1 Introduction

Character image animation aims to transfer the spatiotemporal motion features from a driving video to a reference image containing a specific subject to generate an animated video. This technology shows broad application potential in film production, digital avatar creation, and animation production. Its core objective is to accurately model the motion dynamics in the driving sequence and seamlessly transfer them to a new character, thereby achieving precise motion control while faithfully preserving the visual appearance of the image. Meanwhile, leading closed-source video generation platforms now increasingly incorporate character animation as a built-in capability, while the open-source community has yet to produce systems of comparable quality, widening the gap between proprietary and publicly available solutions. Recognizing character animation as a fundamental and widely demanded video generation task, we aim to advance this direction in the open-source domain.

With the recent adoption of large-scale Diffusion Transformers (DiTs) Peebles and Xie (2023) as generative backbones, effectively capturing the underlying motion dynamics of a reference video and injecting them into the generative process remains a significant challenge; current character animation frameworks can be broadly categorized into three distinct paradigms: (a) methods based on explicit motion representations Chang et al. (2023); Hu et al. (2023); Zhang et al. (2024); Ma et al. (2023); Xu et al. (2023b); Wang et al. (2023); Zhu et al.

(2024); Karras et al. (2023); Yoon et al. (2025); Kim et al. (2024); Wang et al. (2024a); Tan et al. (2024), (b) methods based on implicit motion features Wang et al. (2024b); Siarohin et al. (2019); Song et al. (2025); Ding et al. (2025); Wang et al. (2022), and (c) methods based on in-context learning Luo et al. (2026); Yan et al. (2026). Each paradigm addresses motion injection differently, yet each introduces distinct limitations in representation fidelity, generalizability, or computational cost.

The first two paradigms share a common reliance on intermediate motion representations extracted from the driving video. Explicit-motion methods Zhu et al. (2024); Hu et al. (2023); Zhang et al. (2024) employ auxiliary networks to derive 2D skeletons Yang et al. (2023); Cao et al. (2017); Xu et al. (2022, 2023a) or 3D SMPL parameters Loper et al. (2023); Pavlakos et al. (2019), which are then fused with the denoising features via convolutional encoders. While spatial alignment between the motion cues and the reference video provides a natural structural prior, this pipeline is vulnerable to extraction errors and prone to identity drift during cross-identity transfer, particularly when significant appearance or body-shape discrepancies exist between the source and the driver. Implicit-motion methods Wang et al. (2022, 2024b); Song et al. (2025) circumvent explicit cues by compressing the driving video into a learned latent space through a dedicated encoder, improving generalization at the cost of information loss: the compression bottleneck discards fine-grained dynamics essential for subtle expressions, intricate hand movements, and complex non-rigid motions.

In contrast, in-context learning (ICL) approaches Luo et al. (2026); Yan et al. (2026) bypass intermediate representations entirely, conditioning generation on the raw driving video through self-attention between tokenized reference sequences and denoising latents. By operating directly on the pixel-level motion signal, ICL methods avoid both the extraction errors of explicit approaches and the information loss of implicit ones, achieving strong representational capacity. However, this comes at a steep computational price: full-sequence self-attention over all reference and target tokens incurs quadratic complexity, severely limiting scalability and rendering inference impractical for long sequences or high-resolution outputs.

Our key insight is that the reference video itself, when processed natively within the DiT, already constitutes a robust and information-complete motion prior—no intermediate representation is needed. Building on this, we propose Wan-Animate-2-Base, an end-to-end framework that directly consumes the patchified latents of the reference video within the DiT architecture, complemented by a series of architectural refinements. (1) Dual-Branch Design. Rather than concatenating all tokens into a single sequence for full self-attention, we employ a dual-branch DiT in which the reference branch operates independently with dedicated timestep and prompt inputs, propagating its key and value features to the latent branch. This preserves structural independence while ensuring efficient condition injection and reducing computational complexity. (2) Time-Align RoPE. To resolve the positional encoding ambiguity between heterogeneous branches, we synchronize positional embeddings by performing frame-wise token concatenation before applying rotary position encoding, ensuring coherent spatio-temporal alignment across branches regardless of resolution discrepancies. (3) Sparse-Ref Attention. Exploiting the inherent temporal correspondence between reference and target sequences, we restrict each latent token to attend only to its temporally aligned reference counterpart, substantially reducing attention costs while preserving high-fidelity motion guidance. Beyond motion transfer, we further address an orthogonal limitation in prior paradigms based on explicit or implicit motion representations: the rigid coupling between the output camera viewpoint and the driving video. To decouple these, we introduce an optional Viewpoint LoRA that maps discretized azimuth and elevation angles into a text-controlled space via low-rank adaptation of the cross-attention layers, enabling flexible camera manipulation through simple text prompts without requiring explicit camera parameters.

While Wan-Animate-2 substantially advances generation quality through its architectural design, the aforementioned methods—spanning explicit, implicit, and ICL-based paradigms—share a fundamental limitation: they are all designed for offline video synthesis. Multi-step diffusion sampling, while effective for quality, requires tens of denoising iterations, resulting in per-frame latencies far exceeding real-time thresholds. This poses a critical barrier for the most impactful applications of character animation, such as interactive digital avatars, live-streaming hosts, and real-time virtual environments, where low-latency, streaming video generation is a prerequisite rather than a convenience. The gap between offline generation quality and online deployment feasibility thus constitutes an orthogonal yet equally pressing challenge.

To bridge this gap, we further present Wan-Animate-2-Lite, a lightweight variant that achieves significant inference acceleration through a principled three-stage training paradigm: (1) Teacher Forcing Pretraining, which reformulates the diffusion model into a causal generator, enabling chunk-wise autoregressive synthesis; (2) Error Buffer Training, which injects realistic prediction residuals into the training context to mitigate the exposure bias between teacher-forced training and autoregressive inference; and (3) Self-Forcing Distillation Huang et al. (2026), which compresses the multi-step denoising process into fewer iterations. To make this tractable at the 14B-parameter scale, we design a chunk-wise backpropagation strategy that decouples the forward rollout from gradient computation, reducing peak memory from sequence-proportional to chunk-proportional while preserving the theoretical guarantees of Distribution Matching Distillation Yin et al. (2024b).

Together, Wan-animate-2 pushes the application boundaries of character animation in three complementary directions: higher-fidelity generation through a redesigned end-to-end architecture, flexible viewpoint control as a new capability, and a real-time streaming variant that unlocks interactive deployment scenarios. To facilitate further research and practical applications, we will release the Wan-animate-2-Base model to the public. Our key contributions are summarized as follows:

\- We propose an end-to-end character animation framework that eliminates reliance on auxiliary motion extractors by directly consuming the driving video within a redesigned Diffusion Transformer, achieving superior motion fidelity and identity preservation across diverse characters and motion patterns.

\- We introduce text-driven viewpoint control that decouples the output camera perspective from the driving video, enabling flexible camera manipulation via simple text prompts—a capability rarely supported by prior character animation methods that rely on explicit motion representations.

\- We present Wan-Animate-2-Lite, an efficient variant that reduces inference latency to real-time thresholds through a principled three-stage training paradigm, enabling streaming character animation for interactive applications such as digital avatars and live-streaming hosts.

## 2 Data

The quality and diversity of training data are fundamental to building a robust character animation framework. We construct two complementary datasets tailored to distinct training objectives: (i) a large-scale collection of paired video data synthesized by Wan-Animate models, which serves as the primary training corpus for both the Wan-Animate-2-Base architecture and the Wan-Animate-2-Lite acceleration variant; and (ii) a high-fidelity synthetic multi-view dataset rendered via Unreal Engine, which provides ground-truth viewpoint variations used exclusively to train our text-driven Viewpoint LoRA. This separation allows us to optimize each component independently while maintaining data quality through rigorous filtering protocols. We detail the construction and curation of each dataset below.

### 2.1 Paired Video Data

Training the Wan-animate-2-Base model requires strictly aligned video pairs in which different characters exhibit identical motion dynamics and facial expressions. Acquiring such paired data from real-world sources is inherently challenging, as natural videos rarely contain the controlled variations needed for supervised learning. To address this bottleneck, we establish an automated synthesis pipeline built upon Wan-animate that generates high-quality paired video data at scale.

Data Synthesis Pipeline. Our pipeline begins with a curated collection of reference videos covering diverse character types and motion patterns. For each training sample, we generate a reference image using one of two complementary strategies: (1) extracting the initial frame from collected reference videos and editing both background and character elements using Qwen-Image-Edit Wu et al. (2025) to produce high-quality reference images; or (2) generating diverse character assets—including humans and anthropomorphic cartoon animals—using Qwen-Image Wu et al. (2025) and Z-Image Cai et al. (2025), spanning various shot scales (full-body, half-body, and close-ups) and aspect ratios. We then randomly pair selected reference videos with generated reference images and synthesize new video clips using Wan-animate, creating the aligned video pairs needed for training.

Quality Filtering. To ensure training data quality, we implement a rigorous multi-dimensional filtering pipeline that evaluates each synthesized sample across three key dimensions: (1) Overall video quality, which removes samples with artifacts, blur, or low visual fidelity; (2) Motion characteristics, including amplitude and smoothness metrics that filter out static or jittery motions; and (3) Subject consistency, which measures the degree to which the target character maintains identity throughout the generated sequence. Only samples meeting stringent thresholds across all criteria are retained for training.

### 2.2 Synthetic Multi-View Data

While paired video data enables learning of motion transfer capabilities, training the Viewpoint LoRA requires explicit supervision of camera viewpoint variations—something that is difficult to obtain from real-world videos. We utilize Unreal Engine Epic Games to construct a synthetic multi-view dataset with precise camera control.

Rendering Protocol. We discretize the camera viewpoint space into 12 azimuthal orientations and 4 elevation angles, yielding 48 distinct viewpoints. For each action sequence and scene configuration, we randomly sample combinations from this discrete viewpoint space to synthesize multi-view renderings. This provides ground-truth supervision for learning viewpoint-controlled generation across the full range of camera positions.

Text-Based Annotation. Rather than encoding camera parameters as numerical values (e.g., rotation matrices or Euler angles), we adopt a simplified text-based annotation scheme. Each rendered frame is labeled with descriptive spatial regions such as “right 60-degree view” or “top angle”. This design choice aligns with our Viewpoint LoRA’s text-driven interface and offers two key advantages: (1) it eliminates the burden on users to provide standardized camera parameters, and (2) it enables intuitive viewpoint control through natural language prompts during inference.

## 3 Wan-animate-2-Base

### 3.1 Overview

A fundamental challenge in character image animation lies in effectively integrating motion dynamics from a reference video into the generative process without relying on error-prone intermediate representations or incurring prohibitive computational costs. Wan-Animate-2 addresses this by reformulating animation as a direct video-conditioned generation task within a Diffusion Transformer (DiT). Our architecture consists of four key components: a Dual-Branch DiT that decouples reference and latent streams for efficient condition injection; a Time-Align RoPE that ensures precise spatio-temporal alignment across branches; a Sparse-Ref Attention that exploits temporal correspondence to reduce computational overhead; and an optional Viewpoint LoRA that enables text-driven camera control. The overall pipeline is illustrated in Figure 1.

### 3.2 Dual-Branch DiT Architecture

In-context learning (ICL) leverages the capacity of self-attention mechanisms to propagate structural priors from input sequences to target latent representations. Building on this, we propose a memory-efficient conditioning strategy that integrates motion priors into the latent space while avoiding the prohibitive computational overhead of full-sequence self-attention. Specifically, we employ a shared query-key-value (QKV) projection layer to derive projections for both the noisy latent and reference latent streams, supplemented by a time-align Rotary Positional Embedding (RoPE). As shown in Figure 1, we adopt a decoupled attention strategy: while both branches share the same projection parameters, the latent branch operates at the diffusion timestep t, whereas the reference branch is anchored to t = 0 to ensure a clean, noise-free motion prior. We concatenate the key and value tensors from the reference branch with those of the latent branch but execute the Sparse-Ref attention and self-attention independently across these two streams. Subsequently, these streams are processed through separate cross-attention blocks conditioned on distinct text prompts.

This design achieves two primary objectives: first, it mitigates the quadratic complexity of global self-attention while ensuring the conditional branch remains shielded from the noise-induced interference of the denoising process, thereby preserving high-fidelity guidance; second, by fixing the reference branch at t = 0, we effectively anchor the generative process to a clean latent manifold, reinforcing robust temporal alignment across all denoising stages. To facilitate stable learning, we restrict the training process for these attention modules to only the shared QKV projection layers, keeping the core transformer weights frozen.

![](images/7fc021e9a78508a43eb0492cab2fe63429b573f7b536391d2a76c1d2b723beba.webp)

![](images/ac60c2bb78be49eee0b01d1f9df06c181c7142bd57cbee0d7c89c3ce98ccc0f2.webp)

![](images/e2b1d640fe0d1b87f2ec3382c2b5ab69da3e39c6492e4ae8bc59057cb84277ff.webp)  
Figure 1 Overview of our framework. Our method conditions video generation on a reference image and a reference video through a dual-branch DiT architecture. To effectively fuse static appearance and dynamic motion cues, we introduce Time-Align RoPE for temporal alignment between denoising video tokens and reference tokens, and Sparse-Ref Attention to selectively attend to informative reference features.

### 3.3 Time-Align RoPE

Having established the dual-branch architecture, we next address the positional encoding challenge introduced by the reference branch. Rotary Positional Embeddings (RoPE) are critical for encoding relative spatiotemporal dependencies within attention mechanisms. In our architecture, the introduction of a reference branch alongside the denoising latent branch necessitates a dedicated positional strategy. Simply applying identical RoPE configurations to both branches introduces ambiguity that can destabilize training. To resolve this, we introduce Time-Align RoPE, a specialized encoding scheme designed to explicitly synchronize the latent and reference branches.

As illustrated in Figure 1, we implement this by prepending reference video tokens to the denoised video sequence, forming a unified temporal manifold. Given that both sequences share an identical temporal duration, we perform frame-wise token concatenation prior to applying the RoPE transformation. To accommodate resolution discrepancies between the reference and target outputs, the spatial offset of the RoPE is dynamically computed: specifically, if the reference and target have spatial dimensions $(H_{r}, W_{r})$ and $(H_{t}, W_{t})$, the reference tokens are assigned a spatial offset of $H_{t} \times W_{t}$ so that their positional indices do not overlap with those of the target tokens. This construction ensures consistent positional indexing across variable resolutions, allowing the DiT to maintain precise spatiotemporal correspondence between the reference motion and the evolving target frames.

### 3.4 Sparse Reference Attention

While the dual-branch architecture reduces the overall attention scope, full cross-branch interaction between all reference and latent tokens still incurs substantial overhead. To further optimize computational throughput, we introduce the Sparse-Ref Attention mechanism. In standard in-context learning, full-sequence attention across concatenated reference and latent tokens has complexity $\mathcal{O}((N_{r}+N_{l})^{2})$, where $N_{r}$ and $N_{l}$ denote the number of reference and latent tokens respectively. To mitigate this, we employ a temporally-constrained attention mask during the interaction between the latent and reference branches. Specifically, we restrict each query token in the latent branch to attend only to its temporally corresponding key and value tokens from the reference branch, while maintaining full self-attention within the latent stream. This design is predicated on the inherent frame-wise alignment between the reference and target sequences in character animation. By pruning non-essential cross-sequence interactions, our Sparse-Ref attention reduces the cross-branch attention complexity from $\mathcal{O}(N_{r}\times N_{l})$ to $\mathcal{O}(N_{l})$, significantly lowering computational and memory overhead while preserving high-fidelity motion guidance through targeted, frame-aligned feature interaction.

### 3.5 Viewpoint LoRA

Beyond motion transfer, existing character animation frameworks suffer from a rigid coupling between camera viewpoints and motion dynamics, effectively tethering the output viewpoint to the driving video. To decouple these elements, we formulate viewpoint adjustment as a text-conditioned task and integrate a lightweight Low-Rank Adaptation (LoRA) Hu et al. (2022) into the cross-attention layers of the DiT. We define a discrete viewpoint space comprising 12 azimuthal orientations and 4 elevation angles, and augment the training prompts with textual descriptions of these camera states (e.g., “right 60-degree view”, “top angle”). The LoRA modules are applied exclusively to the cross-attention projection matrices, leaving the base model weights unchanged. This text-based formulation maps viewpoint control into the semantic space of the diffusion model, enabling flexible camera manipulation through natural language prompts without requiring users to specify explicit camera parameters.

## 4 Wan-animate-2-Lite

### 4.1 Overview

While Wan-animate-2-Base achieves high-fidelity character animation through its multi-step diffusion process, the iterative denoising procedure inherently demands substantial computational resources, limiting its applicability in latency-sensitive scenarios. To address this, we introduce Wan-animate-2-Lite, a lightweight variant designed to significantly reduce inference cost while preserving generation quality. The corresponding inference pipeline, which leverages a causal formulation to synthesize video sequences in an autoregressive, chunk-by-chunk manner, is illustrated in Figure 2. Our approach is grounded in a three-stage training paradigm: (1) Teacher Forcing Pretraining, which reformulates the diffusion model into a causal generation framework by conditioning on previously generated latents; (2) Error Buffer Training, which injects realistic prediction residuals into the training context to mitigate the exposure bias between teacher-forced training and autoregressive inference; and (3) Self-Forcing Distillation, which distills multi-step denoising into fewer steps through a novel chunk-wise backpropagation strategy tailored for large-scale models.

### 4.2 Teacher Forcing Pretraining

The first stage of Wan-Animate-2-Lite reformulates the standard diffusion model into a causal generation framework that enables sequential, chunk-wise video synthesis. In conventional diffusion-based video generation, the model denoises the entire latent sequence simultaneously, requiring all frames to be processed in a single forward pass. This global denoising paradigm precludes streaming generation and imposes prohibitive memory requirements for long sequences.

To overcome this limitation, we adopt a teacher forcing strategy that transforms the model into an autoregressive generator operating over temporal chunks. Specifically, during training, we partition the video latent sequence into non-overlapping temporal chunks. For each chunk, we concatenate the corresponding clean latents from preceding chunks with the noisy latents of the current chunk along the temporal dimension. A causal attention mask is then applied to enforce an autoregressive dependency structure: noisy latents within the current chunk are permitted to attend to all preceding clean latents and to each other, while clean context tokens are masked from attending to future noisy tokens. This design effectively simulates the inference regime, where the model sequentially generates video chunks conditioned on its own prior outputs.

By anchoring the conditioning context to ground-truth clean latents during this stage, teacher forcing provides

![](images/80d4ea20d5bcf651a8988db630954db23e598e20ae198679594a7199814988ec.webp)  
Figure 2 Autoregressive inference pipeline of Wan-Animate-2-Lite. Leveraging a Causal Diffusion Transformer (Causal DiT), the framework processes character animations in a chunk-wise manner. During inference, the input driving stream is partitioned into temporal segments of 8 frames. The generated latents of the preceding chunk, along with the static reference image and noise, are fed into the Causal DiT to autoregressively synthesize each successive chunk, ensuring seamless temporal continuity across the output stream.

a stable training signal that enables the model to learn the causal generation pattern.

Error Buffer Mechanism. A critical discrepancy persists between training and inference: during training, the model conditions on ground-truth clean latents, whereas at inference time, it must condition on its own imperfect predictions. This exposure bias leads to error accumulation across chunks, progressively degrading generation quality over extended sequences. To bridge this train-inference gap, we incorporate an error buffer mechanism Chen et al. (2026); Li et al. (2025) directly into the teacher forcing pretraining process. Concretely, at each training step, we first execute a forward pass for the current chunk and compute the residual between the model's one-step prediction and the ground-truth latent. This residual is recorded as the error buffer, representing the characteristic prediction error of the model. In subsequent training iterations, we corrupt the clean context latents by adding the recorded error buffer before feeding them as conditioning input. The error buffer is maintained as a running estimate that captures the distribution of prediction errors across the training set. By exposing the model to realistic, imperfect conditioning signals during teacher forcing, we enable it to develop robustness against cascading errors without requiring full autoregressive rollouts, thereby maintaining computational efficiency while substantially improving temporal consistency in long-sequence generation.

### 4.3 Self-Forcing Distillation

The final stage of Wan-Animate-2-Lite distills the multi-step denoising process into fewer sampling steps to further accelerate inference. We adopt the Self-Forcing paradigm Huang et al. (2026), which leverages the model's own generation trajectory as a training signal for step reduction. However, directly applying Self-Forcing to large-scale models (e.g., 14B parameters) presents a fundamental memory challenge: the algorithm requires full autoregressive rollouts through the model to compute distribution matching scores, making naive gradient-based optimization infeasible.

To enable Self-Forcing training at the 14B scale, we propose a chunk-wise backpropagation strategy that decouples the forward rollout from the gradient computation. Our approach proceeds in two phases:

Phase 1: Autoregressive Rollout and Score Computation. We first perform a complete autoregressive inference pass through the student model without gradient tracking. We randomly sample a number of denoising steps T and, for each temporal chunk, execute T denoising steps with the student model. Upon completion, we record two quantities per chunk: the noisy input at the final denoising step and the student's predicted clean output after all T steps. We then add noise to all recorded outputs and feed the entire noisy sequence into the pre-trained real and fake score models. Both score models execute full bidirectional attention over the entire sequence and produce per-chunk distributional scores following the Distribution Matching Distillation (DMD) framework Yin et al. (2024b,a), all in a single batch pass without gradient tracking.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Chunk-wise Gradient Update for Self-Forcing Distillation
Require: Student model $\theta_s$, real score model $\phi^{\text{real}}$, fake score model $\phi^{\text{fake}}$, number of chunks $N$
Ensure: Updated student model parameters $\theta_s$
1: // Phase 1: Autoregressive Rollout (no gradient)
2: Randomly sample number of denoising steps $T$
3: for each chunk $i = 1, \ldots, N$ do
4: Initialize $z_i^{(T)}$ from noise schedule
5: for each denoising step $t = T, T - 1, \ldots, 1$ do
6: $z_i^{(t-1)} \leftarrow \theta_s(z_i^{(t)})$ ▷ Student forward, no gradient
7: end for
8: Record $\hat{z}_i \leftarrow z_i^{(1)}$ ▷ Noisy input to the last step
9: Record $\hat{y}_i \leftarrow z_i^{(0)}$ ▷ Final denoised output
10: end for
11: // Score Computation (bidirectional, all chunks at once)
12: Add noise to all $\{\hat{y}_i\}_{i=1}^N$ to obtain $\{\tilde{y}_i\}_{i=1}^N$
13: $\{s_i^{\text{real}}\}_{i=1}^N \leftarrow \phi^{\text{real}}(\{\tilde{y}_i\}_{i=1}^N)$ ▷ Full-sequence bidirectional pass, no gradient
14: $\{s_i^{\text{fake}}\}_{i=1}^N \leftarrow \phi^{\text{fake}}(\{\tilde{y}_i\}_{i=1}^N)$ ▷ Full-sequence bidirectional pass, no gradient
15: // Phase 2: Chunk-wise Gradient Accumulation
16: Initialize accumulated gradient $g \leftarrow 0$
17: for each chunk $i = 1, \ldots, N$ do
18: Feed $\hat{z}_i$ into student model $\theta_s$ with gradient tracking
19: Compute DMD loss: $\mathcal{L}_i \leftarrow \text{DMD}(\theta_s(\hat{z}_i), s_i^{\text{real}}, s_i^{\text{fake}})$
20: Backpropagate $\nabla_{\theta_s}\mathcal{L}_i$ and accumulate: $g \leftarrow g + \nabla_{\theta_s}\mathcal{L}_i$
21: Detach computational graph ▷ Sever gradient flow between chunks
22: end for
23: Update $\theta_s \leftarrow \theta_s - \eta \cdot g$ ▷ Single parameter update after all chunks
</div>

Phase 2: Chunk-wise Gradient Accumulation. With the pre-computed real and fake scores, we re-feed the recorded noisy inputs into the student model chunk by chunk, this time with gradient tracking enabled. For each chunk, we compute the DMD loss using the corresponding pre-computed scores, backpropagate, and accumulate the gradients. Crucially, we strictly sever the computational graph between consecutive chunks, ensuring that gradients do not flow across chunk boundaries. After all chunks have been processed, a single parameter update is applied using the accumulated gradients (Algorithm 1). This design reduces the peak memory footprint from being proportional to the full sequence length to being proportional to a single chunk, thereby enabling Self-Forcing training on the 14B-parameter model with practical hardware constraints.

This chunk-wise strategy preserves the theoretical guarantees of DMD-based distillation—since the scores are computed from complete, untruncated rollouts—while making the gradient computation tractable through temporal decomposition. The resulting distilled model achieves comparable generation quality to the full multi-step teacher while requiring significantly fewer denoising iterations at inference time.

## 5 Results

### 5.1 Qualitative Results

This section presents qualitative evaluations of Wan-Animate-2 across diverse and challenging character animation scenarios. As shown in Figure 3, our framework robustly handles cross-identity transfer between subjects with drastically different body shapes and appearances, including humans, cartoon characters, robots, and animals. In particular, the results demonstrate faithful preservation of fine-grained dynamics such as subtle facial expressions, intricate hand movements, and complex non-rigid motions, while maintaining consistent character identity throughout the generated sequences.

Reference Image

Animation Result

![](images/10f440595545c533d06a3feca936970dce5011bf2f2f44ae63b6745e47f5caf9.webp)  
Figure 3 Animation results of Wan-Animate-2. Our approach enables accurate cross-identity animation by faithfully transferring motion from the reference video to targets with drastically different body shapes and appearances, including humans, cartoon characters, robots, and animals.

![](images/59ac3cf7ca4daec1e3a258d09b250f2624e5c01805811a31d39b1802224eaead.webp)  
Figure 4 Text-guided viewpoint control results generated by Wan-Animate-2. Our method not only animates the character according to the reference video, but also enables control of the camera viewpoint through text prompts, producing consistent animations from diverse views such as left/right side views, top views, and eye-level front views.

### 5.2 Viewpoint Control

In this section, we evaluate the performance of our Viewpoint LoRA regarding camera viewpoint control. We randomly selected several viewpoint descriptions to include in our prompts and tested them on real-world in-the-wild reference images and videos, with results shown in Figure 4. The experimental results demonstrate that our Viewpoint LoRA effectively decouples camera position from character motion dynamics. Furthermore, it maintains high consistency in the surrounding environment even when the camera viewpoint is significantly altered, confirming the robust spatial control enabled by our approach.

### 5.3 Comparison with State-of-the-Art

We present a qualitative comparison of our animation method with state-of-the-art methods, namely WanAnimate Cheng et al. (2025), Dreamina ByteDance, and Kling-MotionControl KuaiShou. The comparative results are presented in Figure 5. Our method achieves automatic retargeting, animating the reference image according to its actual size, and effectively replicates highly complex facial expressions and hand movements. In contrast, competing methods struggle with expression fidelity, detailed hand articulation, and body shape misalignment.

### 5.4 User Study

To evaluate the performance of Wan-Animate-2, we conducted a blind user study comparing our framework against current open-source methods and prominent commercial solutions, including Wan-Animate Cheng et al. (2025), Dreamina ByteDance, and Kling-MotionControl KuaiShou. Participants assessed the generated video sequences across five specific dimensions: visual quality, dynamic naturalness, identity preservation, motion accuracy, and facial expression accuracy, alongside an overall quality assessment.

The results, as illustrated in Figure 6, demonstrate that Wan-Animate-2 consistently outperforms Wan-Animate across all metrics, with over 70% of pairwise comparisons favoring our method in overall quality. Notably, Wan-Animate-2 also surpasses Dreamina, a leading proprietary commercial platform, with participants preferring our results in the majority of comparisons. When compared against Kling-MotionControl, another prominent closed-source solution, Wan-Animate-2 achieves comparable performance, as most participants rated the generated videos to be of equivalent quality. It is worth emphasizing that both Dreamina and Kling-MotionControl are built upon larger, closed-source video generation foundation models, whereas Wan-Animate-2 is developed entirely on top of an open-source base model. The fact that an open-source system can match or even exceed the quality of these proprietary platforms underscores the effectiveness of our architectural design and training methodology, and demonstrates the viability of open-source approaches for high-fidelity character animation.

<table><tr><td></td><td>25.9%</td><td>48.0%</td><td>26.1%</td></tr><tr><td></td><td>27.4%</td><td>43.0%</td><td>29.6%</td></tr><tr><td></td><td>23.8%</td><td>51.4%</td><td>24.8%</td></tr><tr><td></td><td>28.5%</td><td>43.9%</td><td>27.6%</td></tr><tr><td></td><td>23.8%</td><td>50.0%</td><td>26.2%</td></tr><tr><td></td><td>25.6%</td><td>50.6%</td><td>23.8%</td></tr></table>

![](images/a31ca9c6c8ea30fff9571a33f0c015e01572f11463bc169c91b1d8a9a83b8672.webp)  
Figure 5 Qualitative comparison of cross-identity character image animation. Our method successfully animates the target character while preserving its original shape, whereas other approaches exhibit noticeable artifacts or unintended distortions.

![](images/4ac21304d62d06195d4b4ca55b58a9226edeeea0c5f3f6cd78fdbb5d9208972e.webp)  
Figure 6 The visualization of our user study results demonstrates that Wan-Animate-2, built entirely on an open-source base model, significantly outperforms existing open-source methods and surpasses or matches commercial closed-source platforms (Dreamina and Kling-MotionControl) that leverage larger proprietary foundation models.

![](images/7abf76ec558bcb0c86079860d1294d44c51d95c29011c47d5b7669635eaa7878.webp)  
Reference  
Real-time results

Figure 7 Streaming inference results of Wan-animate-2-Lite. The top row shows a dancing scenario and the bottom row shows an expression scenario, demonstrating stable, high-fidelity generation over extended sequences without error accumulation.

### 5.5 Real-Time Inference

To evaluate the real-time inference capability of Wan-Animate-2-Lite, we deploy the system on a 4-GPU cluster with a pipeline-parallel architecture. Specifically, we allocate the four GPUs as follows: one GPU handles VAE encoding of the input reference image and conditioning signals; two GPUs collaboratively execute the 3-step DiT denoising process using Sequence Parallelism, distributing the temporal dimension across devices to minimize per-GPU memory pressure; and the remaining GPU performs VAE decoding to produce the final pixel-space video frames. This pipelined design enables continuous, overlapping execution across stages, maximizing hardware utilization.

At a resolution of $400 \times 720$, the system achieves a throughput of 24 frames per second (fps), surpassing the real-time threshold and enabling smooth, interactive animation generation. As shown in Figure 7, Wan-Animate-2-Lite produces visually consistent results across diverse scenarios, including dancing and expression. Notably, thanks to the error buffer mechanism introduced during teacher forcing pretraining, Wan-Animate-2-Lite sustains autoregressive chunk-wise generation over extended sequences without observable error accumulation or quality degradation, making it suitable for applications requiring continuous video synthesis such as live streaming avatars and interactive virtual environments.

## 6 Conclusion

This report presents Wan-Animate-2, an end-to-end character animation framework that pushes the application boundaries of character animation in three complementary directions. First, we propose a redesigned Diffusion Transformer architecture that directly consumes driving videos without intermediate motion extractors, achieving superior motion fidelity and identity preservation through decoupled dual-branch attention, time-aligned positional encoding, and sparse reference attention. Second, we introduce text-driven viewpoint control that decouples the output camera perspective from the driving video, enabling flexible camera manipulation via natural language prompts—a capability rarely supported by prior character animation methods that rely on explicit motion representations. Third, we present Wan-Animate-2-Lite, an efficient variant that reduces inference latency to real-time thresholds through a three-stage training paradigm (teacher forcing, error buffer, and self-forcing distillation), unlocking interactive deployment scenarios such as digital avatars and live-streaming hosts. Together, these contributions transform character animation from an offline, single-viewpoint generation task into a real-time, viewpoint-controllable, and high-fidelity interactive capability, broadening its applicability to digital humans, virtual production, and live entertainment.

## References

ByteDance. Dreamina. https://dreaminai.org/.

Huanqia Cai, Sihan Cao, Ruoyi Du, Peng Gao, Steven Hoi, Zhaohui Hou, Shijie Huang, Dengyang Jiang, Xin Jin, Liangchen Li, et al. Z-image: An efficient image generation foundation model with single-stream diffusion transformer. arXiv preprint arXiv:2511.22699, 2025.

Zhe Cao, Tomas Simon, Shih-En Wei, and Yaser Sheikh. Realtime multi-person 2d pose estimation using part affinity fields. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 7291–7299, 2017.

Di Chang, Yichun Shi, Quankai Gao, Jessica Fu, Hongyi Xu, Guoxian Song, Qing Yan, Xiao Yang, and Mohammad Soleymani. Magicdance: Realistic human dance video generation with motions & facial expressions transfer. arXiv preprint arXiv:2311.12052, 2023.

Yukang Chen, Luozhou Wang, Wei Huang, Shuai Yang, Bohan Zhang, Yicheng Xiao, Ruihang Chu, Weian Mao, Qixin Hu, Shaoteng Liu, Yuyang Zhao, Huizi Mao, Ying-Cong Chen, Enze Xie, Xiaojuan Qi, and Song Han. Longlive2.0: An nvfp4 parallel infrastructure for long video generation. arXiv preprint arXiv: 2605.18739, 2026.

Gang Cheng, Xin Gao, Li Hu, Siqi Hu, Mingyang Huang, Chaonan Ji, Ju Li, Dechao Meng, Jinwei Qi, Penchong Qiao, Zhen Shen, Yafei Song, Ke Sun, Linrui Tian, Feng Wang, Guangyuan Wang, Qi Wang, Zhongjian Wang, Jiayu Xiao, Sheng Xu, Bang Zhang, Peng Zhang, Xindi Zhang, Zhe Zhang, Jingren Zhou, and Lian Zhuo. Wan-animate: Unified character animation and replacement with holistic replication, 2025. https://arxiv.org/abs/2509.14055.

Yanbo Ding, Xirui Hu, Zhizhi Guo, Chi Zhang, and Yali Wang. Mtvcrafter: 4d motion tokenization for open-world human image animation. arXiv preprint arXiv:2505.10238, 3, 2025.

Epic Games. Unreal engine. https://www.unrealengine.com/.

Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Liang Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. Iclr, 1(2):3, 2022.

Li Hu, Xin Gao, Peng Zhang, Ke Sun, Bang Zhang, and Liefeng Bo. Animate anyone: Consistent and controllable image-to-video synthesis for character animation. arXiv preprint arXiv:2311.17117, 2023.

Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. Self forcing: Bridging the train-test gap in autoregressive video diffusion. Advances in Neural Information Processing Systems, 38:167283–167308, 2026.

Johanna Karras, Aleksander Holynski, Ting-Chun Wang, and Ira Kemelmacher-Shlizerman. Dreampose: Fashion image-to-video synthesis via stable diffusion, 2023. https://arxiv.org/abs/2304.06025.

Jeongho Kim, Min-Jung Kim, Junsoo Lee, and Jaegul Choo. Tcan: Animating human images with temporally consistent pose guidance using diffusion models, 2024. https://arxiv.org/abs/2407.09012.

KuaiShou. Kling. https://kling.ai/.

Wuyang Li, Wentao Pan, Po-Chien Luan, Yang Gao, and Alexandre Alahi. Stable video infinity: Infinite-length video generation with error recycling. arXiv preprint arXiv:2510.09212, 2025.

Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, and Michael J Black. Smpl: A skinned multi-person linear model. In Seminal Graphics Papers: Pushing the Boundaries, Volume 2, pages 851–866. 2023.

Mingshuang Luo, Shuang Liang, Zhengkun Rong, Yuxuan Luo, Tianshu Hu, Ruibing Hou, Hong Chang, Yong Li, Yuan Zhang, and Mingyuan Gao. Dreamactor-m2: Universal character image animation via spatiotemporal in-context learning. arXiv preprint arXiv:2601.21716, 2026.

Yue Ma, Yingqing He, Xiaodong Cun, Xintao Wang, Ying Shan, Xiu Li, and Qifeng Chen. Follow your pose: Pose-guided text-to-video generation using pose-free videos. arXiv preprint arXiv:2304.01186, 2023.

Georgios Pavlakos, Vasileios Choutas, Nima Ghorbani, Timo Bolkart, Ahmed AA Osman, Dimitrios Tzionas, and Michael J Black. Expressive body capture: 3d hands, face, and body from a single image. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 10975–10985, 2019.

William Peebles and Saining Xie. Scalable diffusion models with transformers. In Proceedings of the IEEE/CVF international conference on computer vision, pages 4195-4205, 2023.

Aliaksandr Siarohin, Stéphane Lathuilière, Sergey Tulyakov, Elisa Ricci, and Nicu Sebe. First order motion model for image animation. In Conference on Neural Information Processing Systems (NeurIPS), December 2019.

Guoxian Song, Hongyi Xu, Xiaochen Zhao, You Xie, Tianpei Gu, Zenan Li, Chenxu Zhang, and Linjie Luo. X-unimotion: Animating human images with expressive, unified and identity-agnostic motion latents. In Proceedings of the SIGGRAPH Asia 2025 Conference Papers, pages 1–11, 2025.

Shuai Tan, Biao Gong, Xiang Wang, Shiwei Zhang, Dandan Zheng, Ruobing Zheng, Kecheng Zheng, Jingdong Chen, and Ming Yang. Animate-x: Universal character image animation with enhanced motion representation, 2024. https://arxiv.org/abs/2410.10306.

Tan Wang, Linjie Li, Kevin Lin, Yuanhao Zhai, Chung-Ching Lin, Zhengyuan Yang, Hanwang Zhang, Zicheng Liu, and Lijuan Wang. Disco: Disentangled control for realistic human dance generation. arXiv preprint arXiv:2307.00040, 2023.

Xiang Wang, Shiwei Zhang, Changxin Gao, Jiayu Wang, Xiaoqiang Zhou, Yingya Zhang, Luxin Yan, and Nong Sang. Unianimate: Taming unified video diffusion models for consistent human image animation. arXiv preprint arXiv:2406.01188, 2024a.

Yaohui Wang, Di Yang, Francois Bremond, and Antitza Dantcheva. Latent image animator: Learning to animate images via latent space navigation. In International Conference on Learning Representations, 2022.

Yaohui Wang, Di Yang, Francois Bremond, and Antitza Dantcheva. Lia: Latent image animator. IEEE Transactions on Pattern Analysis and Machine Intelligence, 46(12):10829–10844, 2024b.

Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. arXiv preprint arXiv:2508.02324, 2025.

Yufei Xu, Jing Zhang, Qiming Zhang, and Dacheng Tao. Vitpose: Simple vision transformer baselines for human pose estimation. Advances in neural information processing systems, 35:38571–38584, 2022.

Yufei Xu, Jing Zhang, Qiming Zhang, and Dacheng Tao. Vitpose++: Vision transformer for generic body pose estimation. IEEE Transactions on Pattern Analysis and Machine Intelligence, 46(2):1212–1230, 2023a.

Zhongcong Xu, Jianfeng Zhang, Jun Hao Liew, Hanshu Yan, Jia-Wei Liu, Chenxu Zhang, Jiashi Feng, and Mike Zheng Shou. Magicanimate: Temporally consistent human image animation using diffusion model. In arXiv, 2023b.

Wenhao Yan, Fengjia Guo, Zhuoyi Yang, and Jie Tang. Scail-2: Unifying controlled character animation with end-to-end in-context conditioning, 2026. https://arxiv.org/abs/2606.10804.

Zhendong Yang, Ailing Zeng, Chun Yuan, and Yu Li. Effective whole-body pose estimation with two-stages distillation. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 4210-4220, 2023.

Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and William T Freeman. Improved distribution matching distillation for fast image synthesis. Adv. Neural Inform. Process. Syst., 37:47455–47487, 2024a.

Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Fredo Durand, William T Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In IEEE Conf. Comput. Vis. Pattern Recog., pages 6613–6623, 2024b.

Sunjae Yoon, Gwanhyeong Koo, Younghwan Lee, and Chang D. Yoo. Tpc: Test-time procrustes calibration for diffusion-based human image animation, 2025. https://arxiv.org/abs/2410.24037.

Yuang Zhang, Jiaxi Gu, Li-Wen Wang, Han Wang, Junqi Cheng, Yuefeng Zhu, and Fangyuan Zou. Mimicmotion: High-quality human motion video generation with confidence-aware pose guidance. arXiv preprint arXiv:2406.19680, 2024.

Shenhao Zhu, Junming Leo Chen, Zuozhuo Dai, Yinghui Xu, Xun Cao, Yao Yao, Hao Zhu, and Siyu Zhu. Champ: Controllable and consistent human image animation with 3d parametric guidance. In European Conference on Computer Vision (ECCV), 2024.
