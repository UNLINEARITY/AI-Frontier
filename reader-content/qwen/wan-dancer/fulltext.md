---
id: qwen:wan-dancer
title: Wan-Dancer: A Hierarchical Framework for Minute-scale Coherent Music-to-Dance Generation
source_url: https://arxiv.org/abs/2607.09581v3
source_sha256: a51cd9dc25954a0add0d82ce6f01c4154bf6b689db4654fe6fd963f142dc6ca5
arxiv_id: 2607.09581
arxiv_version: v3
arxiv_eprint_sha256: 8cb9e4140d23ad9d5422682fd4412f701150717769219ba14daf4cfd4f797237
arxiv_main_tex: main.tex
---
# Wan-Dancer: A Hierarchical Framework for Minute-scale Coherent Music-to-Dance Generation

Mingyang Huang, Peng Zhang, Li Hu, Guangyuan Wang, Ruoshi Zhang, Yi Lu, Gang Cheng, Bang Zhang

**Abstract**

Generating long-duration, high-definition, and rhythmically synchronized dance videos directly from music remains a significant challenge, primarily due to the temporal constraints of current diffusion models, which typically fail beyond 20 seconds. Existing approaches, whether they rely on intermediate 3D skeletons or on end-to-end video synthesis, suffer from temporal drift, identity inconsistency, and repetitive motion patterns when extended to longer horizons. To address these limitations, we propose a novel hierarchical framework for minute-scale coherent music-to-dance generation. Our method decouples the process into global keyframe planning and local temporal refinement, leveraging full-track musical context to ensure long-range coherence. Key innovations include dynamic frame rate adaptation via time-mapped RoPE embeddings for precise alignment, an optical-flow-based loss function to enhance motion continuity, and motion-speed control to preserve high-fidelity details during rapid movements. Extensive experiments demonstrate that our framework surpasses the conventional duration barrier, generating stable, 720p/30fps videos exceeding one minute with superior temporal stability. Furthermore, the model exhibits robust versatility across five distinct dance genres, conditioned on both audio and textual prompts, establishing a new state-of-the-art in coherent, long-form dance video synthesis.

**[Project](https://humanaigc.github.io/wan-dancer-project/)** \| [GitHub](https://github.com/Wan-Video/Wan-Dancer) \| [MS Space](https://modelscope.ai/studios/Wan-AI/Wan-Dancer) \| [MS Model](https://www.modelscope.cn/models/Wan-AI/Wan-Dancer-14B) \| [HF](https://huggingface.co/Wan-AI/Wan-Dancer-14B) \| [Paper](https://arxiv.org/abs/2607.09581)

# 1 Introduction

Recent advances in diffusion-based video generation have significantly elevated the visual fidelity and motion realism of short-form content. However, current state-of-the-art models, such as Wan \[29\], HunyuanVideo \[33\], and Seedance \[23\], remain fundamentally constrained to temporal windows of 5-15 seconds. This limitation stems from the quadratic computational complexity of self-attention mechanisms over long sequences and the inherent difficulty in maintaining long-range temporal coherence without catastrophic forgetting. While existing systems attempt to extend generation duration through segment-wise stitching or sliding-window denoising strategies, these approaches frequently introduce visible artifacts, including temporal drift \[35, 7\], scene inconsistency, and progressive identity degradation as the video length increases.

Within the specific domain of music-to-dance generation, research has predominantly evolved along two distinct paradigms, each facing significant limitations. The first, known as the *music-to-motion* pipeline, involves predicting 3D skeletal trajectories from audio inputs followed by a separate rendering stage \[27, 16, 15, 25, 11, 19, 31, 30, 18\]. While this decoupled approach offers explicit control over pose dynamics, it is inherently constrained by the brevity of generated clips (typically under 20 seconds) and often suffers from rendering artifacts and insufficient motion richness. Conversely, the second paradigm employs *end-to-end* methods \[36, 31\] that inherit the temporal constraints of general video diffusion systems. These approaches struggle to generate coherent long sequences, frequently exhibiting identity flickering, degraded spatial resolution, and repetitive motion patterns due to an inadequate modeling of long-horizon rhythmic structures.

Addressing this core objective requires establishing a robust mapping between the auditory modality and the visual modality, demanding models that can capture fine-grained cross-modal correlations—aligning rhythm, tempo, and emotional cues with complex spatiotemporal kinematic patterns—while preserving high-fidelity visual details. Although early approaches were hindered by scalability issues and poor synchronization over extended sequences \[27, 16, 15, 25, 11, 19, 31, 30, 18, 36\], recent innovations have begun to overcome these bottlenecks through novel architectural designs. For instance, X-Dancer \[3\] leverages 2D pose tokens within a unified transformer-diffusion framework to enhance expressive synthesis without the errors associated with 3D estimation, while MusicInfuser \[9\] pioneers the adaptation of text-to-video backbones with specialized music-video cross-attention modules, marking a critical step toward end-to-end music-to-dance generation. Consequently, the synthesis of *long-duration, high-resolution, and temporally coherent* dance videos that remain strictly synchronized with complex musical compositions remains a significant open challenge.

To address the challenges of temporal discontinuity, low-resolution, and limited duration in existing music-to-dance generation, we propose a hierarchical framework that decouples global motion planning from local refinement. By leveraging global musical context to guide long-term rhythm, our approach effectively eliminates jitter and ensures coherent choreography over extended sequences. By implementing dynamic frame rate adaptation, we generate keyframe sequences that align with various music durations. To improve visual fidelity during rapid movements, we use an optical flow-based loss function combined with motion-speed control, allowing stable minute-scale synthesis at 720p/30fps across five dance genres.

Our specific contributions are summarized as follows:

- **Hierarchical Global-to-Local Generation:** A novel decoupled architecture that uses global musical context for long-term rhythm planning and local refinement for detail, effectively eliminating temporal discontinuities and repetitive artifacts.

- **Dynamic Frame Rate Adaptation:** A mechanism that maps RoPE embeddings to absolute time, enabling the dynamic generation of keyframe sequences adapted to arbitrary music durations for precise temporal alignment.

- **Efficient Choreography Customization:** A LoRA-based fine-tuning strategy that allows users to replicate specific dance routines with only a few example videos, avoiding extensive retraining or large datasets.

# 2 Related Works

Music-driven dance generation has evolved into a sophisticated domain within multimodal AI, primarily following two paradigms: a two-stage approach generating 3D skeletons for subsequent rendering, and an end-to-end approach synthesizing pixel-level videos directly from audio. The former prioritizes motion controllability, while the latter emphasizes visual fidelity and pipeline simplicity.

## 2.1 Two-Stage Paradigm: 3D Pose Generation and Rendering.

This framework decouples motion synthesis from appearance rendering, enabling precise alignment between musical features and kinematic dynamics.

### 2.1.1 3D Skeleton Sequence Generation.

Research initially focused on mapping audio to 3D joint rotations using Transformers or VAEs. For solo dance, seminal works include EDGE \[27\] and LODGE \[16\], which leverage motion priors and hierarchical latents for diversity and coherence. Bailando \[25\] employs reinforcement learning to ensure physical plausibility, while Beat-It \[11\] and POPDG \[19\] refine beat synchronization and stylistic consistency. Extending to group scenarios, AIOZ-GDANCE \[14\] models inter-dancer spatial interactions, and Duolando \[24\] utilizes dual-stream architectures to coordinate individual dynamics with collective formations.

### 2.1.2 Integrated Rendering Pipelines.

Recent studies integrate motion synthesis with neural renderers to produce complete videos. Video Motion Graphs \[18\] pioneered clip retrieval for smooth transitions. X-Dancer \[3\] combines high-fidelity motion generation with photorealistic neural rendering, while ChoreoMuse \[30\] introduces style transfer capabilities during rendering.

## 2.2 End-to-End Paradigm: Direct Video Generation.

Leveraging large-scale video diffusion models, this paradigm generates dance videos directly from music, bypassing explicit 3D intermediates to enhance textural realism.

### 2.2.1 Foundational Video Generation Technologies.

Direct synthesis relies on advancements in general and audio-driven video generation. Models like Wan \[29\], Hunyuan \[33\], and Seedance \[23\] demonstrate strong capabilities in coherent, high-resolution synthesis from text or dance-specific data. KlingAvatar 2.0 \[26\] and Wan-S2V \[7\] excel in maintaining character identity. To address long-term consistency, FramePack \[35\] and TempoMaster \[20\] introduce advanced temporal attention mechanisms. Furthermore, OmniHuman1.5 \[13\], VideoJAM \[2\], and STG \[12\] focus on anatomical correctness and spatiotemporal optimization to reduce flickering and enhance structural integrity.

### 2.2.2 Direct Music-to-Dance Methods.

Building on these foundations, specialized methods directly map music to video. MusicInfuser \[9\] integrates audio embeddings deeply into the diffusion process for intrinsic rhythm alignment. MVAA \[36\] utilizes multi-view audio attention to synchronize complex rhythmic patterns with camera and dancer movements. Dance Any Beat \[31\] emphasizes zero-shot generalization across unseen genres. While these approaches offer streamlined pipelines ideal for creative applications, they currently face challenges in long-term and high-resolution dance video generation.

# 3 Method

![](images/154961d624fc6e65001afaafea220f1df1d800ec0c117608685ee090ca5ecc2e.webp)

Figure 1: Training Pipeline. Our training strategy focuses on optimizing the Diffusion Transformer (DiT) blocks and the Music Encoder. Both the global keyframe generation and local temporal refinement stages adhere to a unified training pipeline. The primary distinction lies in the input video, keyframe mask, prompt, and the target frame rates (fps) specific to each stage’s temporal granularity.

## 3.1 Model Architecture

Our proposed framework, depicted in Fig. 1, is built upon the foundational architecture of Wan-I2V \[29\], which serves as the backbone for our music-to-dance generation pipeline.

Our model employs a unified training framework that seamlessly integrates both global and local learning objectives within the same network. To achieve this unification, we construct the input tensor by concatenating a keyframe mask with the video latents encoded by the VAE encoder \[29\]. This mask serves as a dynamic control signal to distinguish between the two training phases:

#### Global Phase.

To simulate long-term dependency modeling, the keyframe mask is initialized with all zeros except for the first frame, which is set to one. This configuration forces the model to infer the entire sequence’s structural evolution based solely on the initial condition.

#### Local Phase.

To train the model on fine-grained interpolation and short-term dynamics, the keyframe mask indices are randomly selected from the sequence and set to one, while all other positions remain zero. This stochastic masking strategy compels the network to learn robust motion synthesis conditioned on sparse, arbitrary temporal anchors rather than just the starting frame.\
This flexible masking mechanism allows the union training pipeline to effectively learn both holistic choreographic planning and detailed frame-to-frame continuity.

To enhance temporal adaptability, we implement a dynamic frame rate injection mechanism inspired by recent advancements in large-scale vision-language models \[1\]. Specifically, we integrate absolute time identifiers directly into the Rotary Positional Embedding (RoPE) \[8\] module, enabling the model to precisely contextualize frames regardless of variable sampling rates.

Regarding multimodal conditioning, we employ a dedicated lightweight music encoder \[15\] to extract latent acoustic features from the input music. These encoded musical representations are then seamlessly injected into the Diffusion Transformer (DiT) blocks by the Music block \[7\], facilitating robust audio-visual alignment and ensuring that the generated motion dynamics remain strictly synchronized with the rhythmic and structural nuances of the accompanying soundtrack.

## 3.2 Training Objective

Our framework integrates three distinct modalities: music, text prompts, and keyframes. Building upon the training pipeline established by Wan-I2V \[29\], we adopt a Rectified Flow (RF) formulation \[5\] to model the generative process.

Given video latents $x_1$, Gaussian noise $x_0 \sim \mathcal{N}(0, I)$, and a timestep $t \in [0,1]$ sampled from a logit-normal distribution, we construct an intermediate latent $x_t$ via linear interpolation:

$$\begin{equation}
  x_t = t x_1 + (1 - t) x_0.
\end{equation}$$

The corresponding ground truth velocity field $v_t$ is defined as the derivative of the trajectory:

$$\begin{equation}
  v_t = \frac{dx_t}{dt} = x_1 - x_0.
\end{equation}$$

The model is optimized to predict this velocity vector. Consequently, our objective function is formulated as the Mean Squared Error (MSE) between the predicted velocity and the ground truth:

$$\begin{equation}
  \mathcal{L} = \mathbb{E}_{x_0, x_1, c_{ref}, c_{txt}, f_m, t} \| (u(x_t, c_{ref}, c_{txt}, f_m, t; \theta) \odot w_{optical\_flow}  - v_t)\|^2,
\end{equation}$$

where:

- $c_{ref}$ denotes the visual conditioning features extracted from the reference image using CLIP \[22\].

- $c_{txt}$ represents the textual embedding sequence (512 tokens) encoded by umT5 \[4\].

- $f_m$ signifies the acoustic features derived from the input music via our training music encoder.

- $\theta$ corresponds to the learnable parameters of the network;

- $u(\cdot)$ is the model’s predicted velocity output conditioned on the latent state, multimodal inputs, and timestep.

- $\odot$ denotes the element-wise multiplication.

- $w_{optical\_flow}$ represents the optical flow latents encoded by the VAE \[29\] encoder corresponding to the input video.

This formulation ensures that the model effectively learns to map the joint multimodal context to a coherent temporal evolution of video latents.

# 4 Experiments

## 4.1 Implementation Details

### 4.1.1 Dataset.

To facilitate high-resolution dance video generation, we curated a proprietary dataset of approximately 200 hours of high-quality video (minimum resolution of 720p at 30 fps), intentionally excluding datasets like AIST \[28\] and Finedance \[17\] due to their limitations in duration, resolution, and lack of raw high-definition video for synthesis tasks. Our dataset includes five dance genres—Chinese Classical, K-Pop, Latin, Tap, and Street dance—ensuring a nearly uniform temporal distribution to mitigate class imbalance.

For training, we employed a data segmentation strategy, dividing raw videos into 5-second clips with a 50% overlap, enhancing short-term motion dynamics analysis. We also processed audio tracks using the Librosa library \[21\] for efficient feature extraction. To improve motion fidelity, we generated optical flow masks with SEA-RAFT \[32\], integrating them into the loss function to guide accurate motion synthesis.

Additionally, we stratified the dataset based on kinematic velocity derived from the keypoints \[34\], categorizing motions into slow, medium, and high tiers (10% slow, 80% medium, 10% high) to encourage learning of realistic movement patterns while focusing on medium-speed motions, characteristic of fluid human dance.

### 4.1.2 Model Training Details.

We implement a two-stage training protocol to enhance computational efficiency and output fidelity.

#### Low-Resolution Pre-training.

In the initial phase, we pre-train the global and local components using videos resized to $320 \times 544$ pixels based on Wan-I2V \[29\], fitting within a single NVIDIA A100 (80GB) GPU’s memory constraints. This low-resolution model is trained on 128 A100 GPUs for 20,000 steps at a learning rate of $1 \times 10^{-5}$. The focus is on aligning human dance kinematics with musical rhythms before tackling high-frequency details, with optical flow loss applied only during local model training.

#### High-Resolution Fine-tuning.

Next, we fine-tune the pretrained weights using native 720p video data. To manage the memory overhead, we utilize USP \[6\] with a Ulysses degree and sequence parallelism degree of 8. This stage runs on 128 A100 GPUs for 4,000 steps, maintaining a learning rate of $1 \times 10^{-5}$. The result is a generative framework capable of producing high-fidelity, synchronized 720p dance videos.

#### Customize dancing via LoRA.

We also introduce a lightweight adaptation mechanism for mimicking different dance styles based on 16 reference videos with identical choreography. Using Low-Rank Adaptation (LoRA) \[10\] with a rank of 32, we restrict training to 800 steps at a learning rate of $1 \times 10^{-4}$ to develop a specialized mimicry model quickly without losing the base model’s capabilities.

### 4.1.3 Model Inference Details.

![](images/193cadfb86fc5b22b805bd5d3118e9bc6338afb8f7f3be51acf236c873dde5d4.webp)

Figure 2: Inference Pipeline. Initially, the global stage synthesizes a sparse keyframe global video that captures the overall motion structure and rhythmic alignment. Subsequently, this global output serves as a structural guidance condition for the local stage, which interpolates and refines the sequence to generate the final high-frame-rate, dense video with enhanced temporal coherence and visual detail.

As illustrated in Fig. 2, our inference pipeline operates through a hierarchical Global-to-Local strategy.

#### Global Keyframe Generation.

The input music, text prompt, random noise, dynamic FPS, reference image, and mask are encoded into the Global Diffusion Transformer (DiT). After 50 denoising iterations, we generate a sparse global keyframe video comprising 38 frames, capturing the overall choreographic structure and temporal coherence.

#### Temporal Segmentation and Preparation.

The 38 keyframes are evenly distributed across the video duration and segment the full sequence into clips of 149 frames centered around each keyframe. Simultaneously, the audio is sliced into corresponding 5-second segments.

#### Local Frame Generation.

Each segment’s sliced music, keyframes, keyframe masks, text prompt, reference mask, and new noise are input into the Local DiT. After another 50 iterations, high-fidelity intermediate frames are produced, preserving the global keyframes, with this process running in parallel across segments for efficiency.

#### Final Assembly.

All generated local video clips are concatenated in order, resulting in a coherent dance video that balances detailed motion with global structural consistency.

## 4.2 Experimental Results

### 4.2.1 Minute-scale Music-to-Dance Generation.

![](images/75ff58318c972028f434176e8d0305dae9f3f5faaab27740db91509dc569ef58.webp)

Figure 3: Minute-scale Video Generation. Our framework enables the synthesis of dance videos exceeding one minute in duration across diverse genres. The first row features Chinese Classical dance with fluid movements, the second showcases the energetic rhythms of Latin dance, and the third reflects the unique elements of K-Pop dance.

Our framework leverages a global-to-local architecture to synthesize minute-scale dance videos based on input music. As shown in Fig. 3, it maintains high fidelity and spatial resolution for sequences up to 160 seconds while preserving identity across durations; generated subjects closely match the reference images in fine details like clothing textures.

Additionally, the model adheres precisely to semantic prompts for dance genres. The visual results demonstrate accurate representation of choreographic styles, which highlights the model’s ability to align high-level textual instructions with specific motion patterns.

By leveraging a hierarchical global-to-local architecture, we achieve high-definition output while effectively mitigating the error accumulation and temporal drift, and maintaining the dance style.

### 4.2.2 Customized Dance Generation.

Our framework not only synthesizes dance videos based on input music but also generates specific choreographic motions using Low-Rank Adaptation (LoRA) \[10\]. As shown in Fig. 4, this method aligns generated sequences with human-curated motion templates. For instance, it successfully reproduces the unique kinematic characteristics of the "Spaghetti" dance, demonstrating LoRA’s effectiveness in fine-tuning motion control.

![](images/48f0b2220d175f7008196b03a0ab6e26eb198b0c514e7bebafeeea6dc2863fd4.webp)

Figure 4: Customized Choreography. Leveraging Low-Rank Adaptation (LoRA), our framework enables the efficient fine-tuning of generative models to mimic specific human choreographies.

## 4.3 Evaluations and Comparisons

### 4.3.1 Quantitative Evaluation.

In the music-to-dance generation field, much of the literature, including EDGE \[27\], LODGE++\[15\], focuses on synthesizing intermediate 3D representations rather than final video outputs. Therefore, our comparison is limited to end-to-end frameworks that directly synthesize videos, specifically X-Dancer \[3\] and MusicInfuser \[9\].

We followed the evaluation protocol from MusicInfuser \[9\], which measures performance in three key areas: Dance Quality, Video Quality, and Prompt Alignment.

#### Dance Quality.

As detailed in Table 1, our method demonstrates superior performance over prior art across all key metrics, including style alignment, beat synchronization, body representation fidelity, movement realism, and choreography complexity.

#### Video Quality.

In terms of visual fidelity, our approach consistently outperforms baseline methods, achieving higher scores in imaging quality, aesthetic appeal, and temporal consistency. See more details in Table 1.

#### Prompt Alignment.

Since X-Dancer \[3\] lacks native support for textual prompt conditioning, this specific metric was evaluated solely against MusicInfuser \[9\]. Our results indicate a marked improvement in style capture, creative interpretation, and overall user satisfaction, underscoring the enhanced controllability of our framework. The details are illustrated in Table 1.

|  |  |  |  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Modality** | **Style** | **Beat** | **Body** | **Movement** | **Choreography** | **Average** |
|  |  | **Alignment** | **Alignment** | **Representation** | **Realism** | **Complexity** |  |
| MusicInfuser \[9\] | A+T | 7.43 | 7.26 | 4.76 | 6.89 | 4.80 | 6.23 |
| X-Dancer \[3\] | A+I | 6.55 | 6.78 | 6.23 | 6.11 | 4.63 | 6.06 |
| Wan-Dancer(Ours) | A+T+I | **8.33** | **8.73** | **9.01** | **9.23** | **6.98** | **8.46** |

Table 1: Prompt alignment metrics comparing different models.

|  |  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Modality** | **Imaging** | **Aesthetic** | **Overall** | **Average** |
|  |  | **Quality** | **Quality** | **Consistency** |  |
| MusicInfuser \[9\] | A+T | 5.03 | 4.74 | 5.88 | 5.22 |
| X-Dancer \[3\] | A+I | 5.23 | 6.05 | 7.48 | 6.23 |
| Wan-Dancer(Ours) | A+T+I | **6.84** | **7.91** | **7.63** | **7.46** |

Table 1: Prompt alignment metrics comparing different models.

|  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Style** | **Creative** | **Overall** | **Average** |
|  | **Capture** | **Interpretation** | **Satisfaction** |  |
| MusicInfuser \[9\] | 5.03 | 7.48 | 7.33 | 6.61 |
| Wan-Dancer(Ours) | **9.14** | **8.73** | **9.21** | **9.03** |

Table 1: Prompt alignment metrics comparing different models.

### 4.3.2 Qualitative Comparisons.

![](images/264202acec60d0f24390b335e623a94a51a1d1cd00e8b5bba28bfd3e657a9170.webp)

Figure 5a: Comparison with X-Dancer [3]. Our approach yields markedly sharper reconstructions of complex anatomical regions, particularly hands and facial features, which often suffer from blurring or distortion in X-Dancer.

![](images/d71eb8844ef63c8da8c64726e7baa07b79745d2ba88fd4c2bb974a09e8f1bdd9.webp)

Figure 5b: Comparison with MusicInfuser [9]. Unlike MusicInfuser, which is limited to short temporal windows, our framework generates minute-long dance videos with sustained coherence. It also delivers higher spatial resolution, with sharper facial and hand details where baselines often blur, and achieves stronger semantic alignment, ensuring motions strictly follow the text prompts while staying rhythmically synchronized with the audio.

Figure 5: Comparison with X-Dancer [3] and MusicInfuser [9].

We conducted a comprehensive qualitative evaluation comparing our framework against two SOTA baselines: X-Dancer \[3\] and MusicInfuser \[9\].

In comparison with X-Dancer \[3\] (Fig. 5), our method excels in visual fidelity, controllability, and temporal coherence. X-Dancer often shows structural artifacts in facial and hand features, while our approach maintains anatomical integrity. Without textual conditioning, X-Dancer’s style generation is limited, whereas our framework effectively synthesizes five dance genres based on specific prompts. Additionally, X-Dancer relies on short, disjointed clips, causing noticeable temporal discontinuities, while our model utilizes global music representations for seamless long-term coherence.

When compared to MusicInfuser \[9\] (Fig. 5), our method stands out in temporal scalability and spatial resolution. MusicInfuser can only generate short 5-second segments and often provides blurred or indistinct details. In contrast, our method captures intricate details with exceptional clarity and aligns movements accurately with specified dance styles, while MusicInfuser struggles with stylistic consistency, resulting in generic outputs.

### 4.3.3 Ablation Studies.

![](images/a1f5af4898ff43a770c5869d0fb7256eee8b722ef97cdfb1b804f9d599d8aca2.webp)

Figure 6a: Long-Duration Comparison. The top row displays a naive baseline with 5-second segments generated sequentially, leading to discontinuities and errors. In contrast, the bottom row shows our hierarchical method, which improves temporal stability and consistency, eliminating drift and artifacts.

![](images/e6b128576adb104249e1bc9e6cc3bfbf5cdd7464cc93872358da2be76e94afec.webp)

Figure 6b: Ablation on Optical Flow Loss Weight: The top row displays results from a model without optical flow loss weight, leading to motion blur and detail loss during rapid movements. In contrast, the bottom row from our model with optical flow loss shows sharper textures and better structure, particularly in dynamic areas like the hands, minimizing smearing artifacts and enhancing clarity.

Figure 6: Comparisons for long-duration comparison and optical flow loss weight.

To rigorously evaluate the efficacy of our proposed architecture, we conducted a comprehensive ablation study isolating the contributions of four critical components: long-term temporal coherence mechanisms, optical flow loss weighting, dynamic frame rate injection, and motion speed stratification.

#### Long-Term Temporal Coherence.

Our global-to-local strategy enhances minute-scale video synthesis by using holistic musical context to guide temporal evolution. Relying solely on local processing fails to maintain choreographic continuity over longer durations, leading to disjointed segments and significant semantic drift due to error accumulation. As shown in Fig. 6, naive clip concatenation leads to drastic deviations in subject appearance. In contrast, our framework demonstrates that strong long-term modeling is essential for coherent extended dance performances, preserving motion fluidity and consistent identity.

#### Optical Flow Loss Weighting.

Integrating optical flow constraints from SEA-RAFT \[32\] greatly improves spatial consistency and edge fidelity. Fig. 6 shows that excluding this weighted loss results in blurred boundaries and structural distortions during rapid motion. These findings emphasize the necessity of motion guidance in the objective function to retain anatomical integrity during dynamic dance maneuvers.

#### Dynamic Frame Rate Injection.

This module adjusts the frame rate according to the music sequence’s total duration, integrating this into the Rotary Positional Embedding (RoPE) mechanism \[8\]. As illustrated in Fig. 7, this adaptive strategy modulates the temporal density between frames, allowing for a range from high (15 fps) to low (3 fps) sampling. This flexibility is vital for generating an optimal number of frames during Local Keyframe Generation, aligning temporal resolution with musical context to maintain fluidity and consistency.

#### Motion Speed Stratification.

By categorizing training samples into slow, medium, and high-velocity tiers, we prioritized learning naturalistic medium-speed dynamics. Our framework allows precise control over motion dynamics during inference through textual prompts. Fig. 7 shows that medium-speed generation strikes the best balance between choreographic rhythm and visual fidelity, while slow or fast sequences are prone to artifacts and inconsistencies. This skewed training data distribution supports superior model convergence and robustness for naturalistic dance movements.

Collectively, these results validate that each component plays a distinct and synergistic role in achieving high-fidelity, temporally consistent, and stylistically accurate dance video generation.

![](images/d8ca386e5649455ac28186f299b8d6eaa17cf1142cefd1a640e46dcdd3ed9261.webp)

Figure 7a: Dynamic Frame Rate Adaptation: The rows show generation results at 15, 7.5, and 3 fps. As the frame rate decreases, temporal sampling becomes sparser, leading to greater kinematic disparities between frames.

![](images/2e28015e922fa028a4bce83057075ff4bbb02d7dab0229588054811a88bf01ba.webp)

Figure 7b: The rows illustrate generation results at slow, medium, and high motion speeds. The slow setting misaligns with the musical tempo, while the high-speed setting creates visual artifacts due to complexity. The medium speed strikes an optimal balance.

Figure 7: Comparisons for dynamic frame rate adaptation and motion speed.

### 4.3.4 Diversity.

To evaluate the generative diversity of our framework, we conducted an empirical analysis in three phases: (1) fixing a reference image while varying the input music; (2) maintaining the same music while changing the reference image; and (3) keeping both constant while varying the noise seed. As shown in Fig. 8, our model effectively synthesizes coherent dance videos with distinct motion patterns across all scenarios. These results highlight the framework’s ability to decouple and recombine multimodal inputs, achieving high variability in choreographic output while maintaining temporal consistency and visual fidelity.

![](images/5830578c17443cb8c3f684b9ae9f12f9ce81db96e7dee8fcfa2561b0607bc2b3.webp)

Figure 8a: The same reference image with different music. The top and bottom videos use different pieces of music.

![](images/d2a3be058e5a64b82557465e549ace5423a6098c682e2915248ea4c61e96eabd.webp)

Figure 8b: The same music with different reference images. The top and bottom videos use different images.

![](images/80e8f4cf0b66c36996f974ccbe6ba72af0499df6860474afbab62ba594856baf.webp)

Figure 8c: The same music and reference image are used, but different seeds generate videos in the top and bottom rows.

Figure 8: We assess the generative diversity of our method through controlled experiments by varying the reference image, music input, and random seed..

# 5 Conclusion

In conclusion, we have tackled the challenge of generating long-duration, high-definition, rhythmically synchronized dance videos by overcoming limitations in current diffusion models. Our novel hierarchical framework decouples global keyframe planning from local temporal refinement, eliminating issues like temporal drift and identity degradation that impact existing 3D-based and end-to-end approaches. Key innovations, such as dynamic frame rate adaptation, an optical flow-based loss function, and precise motion-speed control, ensure long-range coherence and detail preservation during rapid movements. Our experiments demonstrate a breakthrough beyond the 20-second limit, producing stable 720p/30fps videos exceeding one minute while showcasing versatility across five dance genres conditioned on audio and text. This work sets a new state-of-the-art in coherent, long-form music-to-dance synthesis.

### 5.0.1 Limitations and Future Work:

Three key areas need further exploration:

- Identity Consistency: We plan to integrate face-embedding constraints to maintain facial consistency across long sequences.

- Semantic Alignment: Future efforts will employ multimodal semantic encoders to enhance contextual expressiveness in the generated dances.

- Multi-Dancer Scenarios: We aim to extend our architecture to model inter-dancer interactions for synchronized group choreography.

### 5.0.2 Ethics Statement:

Our research focuses on advancing human image animation techniques and disavows malicious uses, like deceptive deepfakes. All synthesized outputs will be clearly labeled as artificially generated.

## References

[1] Bai, S., Chen, K., Liu, X., Wang, J., Ge, W., Song, S., Dang, K., Wang, P., Wang, S., Tang, J., Zhong, H., Zhu, Y., Yang, M., Li, Z., Wan, J., Wang, P., Ding, W., Fu, Z., Xu, Y., Ye, J., Zhang, X., Xie, T., Cheng, Z., Zhang, H., Yang, Z., Xu, H., Lin, J.: Qwen2.5-vl technical report (2025), <https://arxiv.org/abs/2502.13923>

[2] Chefer, H., Singer, U., Zohar, A., Kirstain, Y., Polyak, A., Taigman, Y., Wolf, L., Sheynin, S.: Videojam: Joint appearance-motion representations for enhanced motion generation in video models. arXiv preprint arXiv:2502.02492 (2025)

[3] Chen, Z., Xu, H., Song, G., Xie, Y., Zhang, C., Chen, X., Wang, C., Chang, D., Luo, L.: X-dancer: Expressive music to human dance video generation. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 10602–10611 (2025)

[4] Chung, H.W., Constant, N., Garcia, X., Roberts, A., Tay, Y., Narang, S., Firat, O.: Unimax: Fairer and more effective language sampling for large-scale multilingual pretraining. arXiv preprint arXiv:2304.09151 (2023)

[5] Esser, P., Kulal, S., Blattmann, A., Entezari, R., Müller, J., Saini, H., Levi, Y., Lorenz, D., Sauer, A., Boesel, F., et al.: Scaling rectified flow transformers for high-resolution image synthesis. In: Forty-first international conference on machine learning (2024)

[6] Fang, J., Zhao, S.: Usp: A unified sequence parallelism approach for long context generative ai. arXiv preprint arXiv:2405.07719 (2024)

[7] Gao, X., Hu, L., Hu, S., Huang, M., Ji, C., Meng, D., Qi, J., Qiao, P., Shen, Z., Song, Y., et al.: Wan-s2v: Audio-driven cinematic video generation. arXiv preprint arXiv:2508.18621 (2025)

[8] Heo, B., Park, S., Han, D., Yun, S.: Rotary position embedding for vision transformer. In: European Conference on Computer Vision. pp. 289–305. Springer (2024)

[9] Hong, S., Kemelmacher-Shlizerman, I., Curless, B., Seitz, S.M.: Musicinfuser: Making video diffusion listen and dance. arXiv preprint arXiv:2503.14505 (2025)

[10] Hu, E.J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., Chen, W., et al.: Lora: Low-rank adaptation of large language models. Iclr **1**(2),  3 (2022)

[11] Huang, Z., Xu, X., Xu, C., Zhang, H., Zheng, C., Qin, J., He, S.: Beat-it: Beat-synchronized multi-condition 3d dance generation. In: European conference on computer vision. pp. 273–290. Springer (2024)

[12] Hyung, J., Kim, K., Hong, S., Kim, M.J., Choo, J.: Spatiotemporal skip guidance for enhanced video diffusion sampling. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 11006–11015 (2025)

[13] Jiang, J., Zeng, W., Zheng, Z., Yang, J., Liang, C., Liao, W., Liang, H., Zhang, Y., Gao, M.: Omnihuman-1.5: Instilling an active mind in avatars via cognitive simulation. arXiv preprint arXiv:2508.19209 (2025)

[14] Le, N., Pham, T., Do, T., Tjiputra, E., Tran, Q.D., Nguyen, A.: Music-driven group choreography. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 8673–8682 (2023)

[15] Li, R., Zhang, H., Zhang, Y., Zhang, Y., Zhang, Y., Guo, J., Zhang, Y., Li, X., Liu, Y.: Lodge++: High-quality and long dance generation with vivid choreography patterns. arXiv preprint arXiv:2410.20389 (2024)

[16] Li, R., Zhang, Y., Zhang, Y., Zhang, H., Guo, J., Zhang, Y., Liu, Y., Li, X.: Lodge: A coarse to fine diffusion network for long dance generation guided by the characteristic dance primitives. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 1524–1534 (2024)

[17] Li, R., Zhao, J., Zhang, Y., Su, M., Ren, Z., Zhang, H., Tang, Y., Li, X.: Finedance: A fine-grained choreography dataset for 3d full body dance generation. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 10234–10243 (2023)

[18] Liu, H., Xu, Z., Hong, F.T., Huang, H.P., Zhou, Y., Zhou, Y.: Video motion graphs. In: Proceedings of the IEEE/CVF International Conference on Computer Vision. pp. 13730–13740 (2025)

[19] Luo, Z., Ren, M., Hu, X., Huang, Y., Yao, L.: Popdg: Popular 3d dance generation with popdanceset. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 26984–26993 (2024)

[20] Ma, Y., Liu, C., Wang, J., Liu, J., Huang, H., Wu, Z., Zhang, C., Li, X.: Tempomaster: Efficient long video generation via next-frame-rate prediction. arXiv preprint arXiv:2511.12578 (2025)

[21] McFee, B., Raffel, C., Liang, D., Ellis, D.P., McVicar, M., Battenberg, E., Nieto, O., et al.: librosa: Audio and music signal analysis in python. SciPy **2015**(18-24),  7 (2015)

[22] Radford, A., Kim, J.W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, J., et al.: Learning transferable visual models from natural language supervision. In: International conference on machine learning. pp. 8748–8763. PmLR (2021)

[23] Seedance, T., Chen, H., Chen, S., Chen, X., Chen, Y., Chen, Y., Chen, Z., Cheng, F., Cheng, T., Cheng, X., et al.: Seedance 1.5 pro: A native audio-visual joint generation foundation model. arXiv preprint arXiv:2512.13507 (2025)

[24] Siyao, L., Gu, T., Yang, Z., Lin, Z., Liu, Z., Ding, H., Yang, L., Loy, C.C.: Duolando: Follower gpt with off-policy reinforcement learning for dance accompaniment. arXiv preprint arXiv:2403.18811 (2024)

[25] Siyao, L., Yu, W., Gu, T., Lin, C., Wang, Q., Qian, C., Loy, C.C., Liu, Z.: Bailando: 3d dance generation by actor-critic gpt with choreographic memory. In: Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition. pp. 11050–11059 (2022)

[26] Team, K., Chen, J., Ding, Y., Fang, Z., Gai, K., Gao, Y., He, K., Hua, J., Jiang, B., Lao, M., et al.: Klingavatar 2.0 technical report. arXiv preprint arXiv:2512.13313 (2025)

[27] Tseng, J., Castellon, R., Liu, K.: Edge: Editable dance generation from music. In: Proceedings of the IEEE/CVF conference on computer vision and pattern recognition. pp. 448–458 (2023)

[28] Tsuchida, S., Fukayama, S., Hamasaki, M., Goto, M.: Aist dance video database: Multi-genre, multi-dancer, and multi-camera database for dance information processing. In: ISMIR. vol. 1, p. 6 (2019)

[29] Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.W., Chen, D., Yu, F., Zhao, H., Yang, J., et al.: Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314 (2025)

[30] Wang, X., Wang, H., Cai, W.: Choreomuse: Robust music-to-dance video generation with style transfer and beat-adherent motion. In: Proceedings of the 33rd ACM International Conference on Multimedia. pp. 7912–7921 (2025)

[31] Wang, X., Wang, H., Liu, D., Cai, W.: Dance any beat: Blending beats with visuals in dance video generation. In: 2025 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV). pp. 5136–5146. IEEE (2025)

[32] Wang, Y., Lipson, L., Deng, J.: Sea-raft: Simple, efficient, accurate raft for optical flow. In: European Conference on Computer Vision. pp. 36–54. Springer (2024)

[33] Wu, B., Zou, C., Li, C., Huang, D., Yang, F., Tan, H., Peng, J., Wu, J., Xiong, J., Jiang, J., et al.: Hunyuanvideo 1.5 technical report. arXiv preprint arXiv:2511.18870 (2025)

[34] Xu, Y., Zhang, J., Zhang, Q., Tao, D.: Vitpose: Simple vision transformer baselines for human pose estimation. Advances in neural information processing systems **35**, 38571–38584 (2022)

[35] Zhang, L., Cai, S., Li, M., Wetzstein, G., Agrawala, M.: Frame context packing and drift prevention in next-frame-prediction video diffusion models. arXiv preprint arXiv:2504.12626 (2025)

[36] Zhang, X., Gong, D., Duan, Z., van den Hengel, A., Liu, L.: Let your video listen to your music!–beat-aligned, content-preserving video editing with arbitrary music. In: Proceedings of the 33rd ACM International Conference on Multimedia. pp. 12140–12149 (2025)
