---
id: tencent:worldplay-technical-report
title: WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling
source_url: https://arxiv.org/abs/2512.14614v2
source_sha256: 5051aab9b54f14963a6fc8bfda6038fe5a25867dc6efa16e811e2e690bdfbde6
arxiv_id: 2512.14614
arxiv_version: v2
arxiv_eprint_sha256: b092a1fcc8c1be1f3552e0f4706dc89c22c31c46da642efd13bb346a06e0177c
arxiv_main_tex: example_paper.tex
---
# WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling

**Abstract**

<span style="color: black">This paper presents WorldPlay, a streaming video diffusion model that enables real-time, interactive world modeling with long-term geometric consistency, resolving the trade-off between speed and memory that limits current methods. WorldPlay draws power from three key <span style="color: black">ingredients</span>. 1) We use a Dual Action Representation to enable robust action control in response to the user’s keyboard and mouse inputs. 2) To enforce long-term consistency, our Reconstituted Context Memory dynamically rebuilds context from past frames and uses temporal reframing to keep geometrically important but long-past frames accessible, effectively alleviating memory attenuation. 3) We also propose Context Forcing, a novel distillation method designed for memory-aware model. Aligning memory context between the teacher and student preserves the student’s capacity to use long-range information, enabling real-time speeds while preventing error drift. Taken together, WorldPlay generates long-horizon streaming 720p video at 24 FPS with superior consistency, comparing favorably with existing techniques and showing strong generalization across diverse scenes. <span style="color: black">Project page and online demo can be found: <https://3d-models.hunyuan.tencent.com/world/> and <https://3d.hunyuan.tencent.com/sceneTo3D>.</span></span>

![](images/2eca13cb59c7fbd3c8875224ee678f5e305b2c0d42f2b189d28d84fcf09560c7.webp)

Figure 1: **WorldPlay is a real-time, interactive world model that achieves long-term geometric consistency.** It responds to user navigation commands in a streaming fashion, while maintaining scenes remain coherent when revisiting *(shown in red boxes)*. Our model shows remarkable generalization across diverse scenes, including **(a)** real world, **(b)** stylized world, and **(c)** third-person agent control. Furthermore, it supports **(d)** 3D scene generation via reconstruction and **(e)** dynamic world events triggered by text-based manipulation.

# 1 Introduction

<span style="color: black">World models are driving a pivotal shift in computational intelligence, moving beyond language-centric tasks towards visual and spatial reasoning. By simulating dynamic 3D environments, these models empower agents to perceive and interact with complex surroundings, opening up new possibilities for embodied robotics and game development.</span>

<span style="color: black">At the forefront of world modeling is real-time interactive video generation, which aims at autoregressively predicting future video frames (or *chunks*) to deliver instant visual feedback in response to every user’s keyboard command. Despite significant progress, a fundamental challenge persists: *how to simultaneously achieve real-time generation (speed) and long-term geometric consistency (memory)* in interactive world modeling. One class of methods \[56, 57, 23\] prioritizes speed with distillation but neglects memory, resulting in inconsistency where scenes change upon revisit. The other class preserves consistency with explicit \[43, 59\] or implicit \[79, 89, 12\] memory, but complex memory makes distillation non-trivial (Sec. 3.4). As summarized in Table 1, the simultaneous achievement of both low latency and high consistency remains an open problem.</span>

<span style="color: black">To tackle this challenge, we develop **WorldPlay**, a *real-time and long-term consistent world model for general scenes*. We consider this problem as a next chunk (16 frames) prediction task for generating streaming videos conditioned on actions from users. Building upon autoregressive diffusion models, WorldPlay draws power from the model’s three key ingredients below. </span>

<span style="color: black">The first is **Dual Action Representation** for control over agent and camera movement. Previous works \[56, 57, 23\] typically rely on discrete keyboard inputs (e.g. , W, A, S, D) as action signals, which afford plausible, scale-adaptive movement but suffer from ambiguity for memory retrieval that requires revisiting exact locations. Conversely, continuous camera poses ($R, T$) provide spatial locations but cause training instability due to scene scale variance in training data. To combine the best of both worlds, we convert action signals into continuous camera poses and discrete keys, achieving robust control and accurate location caching.</span>

<span style="color: black">The second key design is **Reconstituted Context Memory** for maintaining long-term geometric consistency. We actively reconstitute the memory through a two-stage process, moving beyond simple retrieval \[89, 79\]. It first dynamically rebuilds a context set by querying past frames based on spatial and temporal proximity. To overcome the long-range decay (the fading influence of distant tokens in Transformers \[66\]), we propose *temporal reframing* to rewrite positional embeddings of these retrieved frames. This operation effectively “pulls" geometrically important but long-past memories closer in time, forcing the model to treat them as recent. This process keeps the influence of relevant long-range information preserved, enabling robust free extrapolation with strong geometric consistency.</span>

<span style="color: black">The final key ingredient is **Context Forcing**, a novel distillation method designed for memory-aware models to enable real-time generation. Existing distillation methods \[10, 28, 84\] fail to keep long-term memory as there is a fundamental distribution mismatch: training a memory-aware autoregressive student to mimic a memory-less bidirectional teacher. Even when augmenting teacher with memory, mismatched memory context will cause distribution diverge. We solve this by aligning the memory context for teacher and student during distillation. This alignment facilitates effective distribution matching, enabling real-time speed without eroding the memory while alleviating error accumulation over long sequences.</span>

<span style="color: black">Taken together, WorldPlay achieves real-time, interactive video generation at 24 FPS (720p) while maintaining long-term geometric consistency under streaming user control. The model is built on a large-scale, curated dataset of 320K real and synthetic videos with a custom rendering and processing platform. As shown in Fig. 1, WorldPlay shows superior generation quality and remarkable generalization across diverse scenes including first- and third-person real and stylized worlds, and supports applications ranging from 3D reconstruction and promptable events. </span>

|  | **Yume** \[53\] | **Matrix-Game 2.0** \[23\] | **GameGenX** \[9\] | **GameCraft** \[41\] | **WorldMem** \[79\] | **VMem** \[43\] | **WorldPlay** |
|:---|:---|:---|:---|:---|:---|:---|:---|
| Resolution | $544$p | $360$p | $720$p | $720$p | $360$p | $576$p | $720$p |
| Action Space | Text | Dis. | Dis. | Con. | Dis. | Con. | Con. + Dis. |
| Real-time |  |  |  |  |  |  |  |
| Long-term Consistency |  |  |  |  |  |  |  |
| Long-Horizon |  |  |  |  |  |  |  |
| Domain | General | General | General | General | Minecraft | Static Scene | General |

# 2 Related Work

**Video Generation.** Diffusion models \[25, 48, 65\] have emerged as the state-of-the-art approach in video generative modeling. \[11, 20, 81\] adopt the latent diffusion model (LDM) \[60\] to learn video distribution in the latent space, achieving efficient video generation. Recently, autoregressive video generation models \[10, 24, 33\] theoretically enable one to generate unlimited length videos, laying the foundation for world models. With the advancement of powerful architectures \[58\] and sophisticated data pipelines,  \[71, 72, 35, 21, 17, 37\], which are trained on web-scale datasets, have demonstrated emergent zero-shot capabilities to perceive, model, and manipulate the visual world \[75\], making it feasible to simulate the physical world.

**Interactive and Consistent World Models.** World models aim to predict future states based on current and past states. Studies such as \[4, 7, 70, 90, 68, 22, 74, 55, 36, 39, 6, 67, 53, 54, 77, 69\] adopt discrete, continuous action signals or text instructions to enable agents to navigate and interact with virtual environments. \[83\] proposes a training-free framework for instruction-controllable video generation. Subsequent works that aim to achieve geometric consistency can be categorized into two types: explicit 3D reconstruction and implicit conditioning. \[43, 92, 59, 8, 88, 91, 49\] ensure spatial consistency by explicitly reconstructing 3D representations and rendering condition frames from these representations. However, they heavily rely on reconstruction quality, making it challenging to maintain long-term consistency. Recent work \[31\] constructs 3D world models explicitly, without relying on video generation models. Although achieving promising 3D generation results, they can not be performed in real-time. In contrast, \[79, 89\] achieve implicit conditioning by leveraging field-of-view (FOV) to retrieve relevant context from historical frames. Concurrent work \[26\] achieves interactive generation with fixed-length consistency through context compression \[94\]. However, developing a real-time world model with long-horizon geometric consistency remains unsolved.

**Distillation.** For video diffusion models, existing approaches typically employ distillation \[61, 19, 16, 40, 93\] to achieve few-step inference, achieving faster generation. \[63, 62, 32, 46, 44, 45\] adopt adversarial training strategies to enable few-step inference, however, they often suffer from training instability and mode collapse. \[85, 84, 52, 64\] utilize Variational Score Distillation \[73\] to achieve outstanding few-step generation performance <span style="color: black">in various tasks</span>. In addition, CausVid \[86\] proposes distilling a causal student model from a bidirectional teacher diffusion model to achieve real-time autoregressive generation. Furthermore, Self-Forcing \[28\] mitigates exposure bias by refining the rollout strategy of CausVid. Our method proposes context forcing to preserve both the interactivity and geometric consistency while achieving real-time generation.

# 3 Method

![](images/8db33e6b132838ceaa3400fd701b53db9410a6dde192452ffa93487fbbbd3f06.webp)

Figure 2: <span>**Method overview.** Given a single image or text prompt to describe a world, **WorldPlay** performs a next chunk (16 video frames) prediction task to generate future videos conditioned on action from users. For the generation of each chunk, we dynamically reconstitute context memory from past chunks to enforce long-term temporal and geometric consistency.</span>

Our goal is to construct a geometry-consistent and real-time interactive world model $N_{\theta}(x_{t}|O_{t-1}, A_{t-1}, a_{t}, c)$ parameterized by $\theta$, which can generate next chunk $x_{t}$ (a chunk is a few frames) based on past observations $O_{t-1}=\{x_{t-1}, ...,x_{0}\}$, action sequences $A_{t-1}=\{a_{t-1},...,a_{0}\}$, and current action $a_{t}$. Here, $c$ is a text prompt or image that describes the world. For simplicity of notation, we omit $A, a, c$ in following sections. We first introduce the relevant preliminaries in Sec. 3.1. In Sec. 3.2, we discuss the action representation for control. Sec. 3.3 describes our reconstituted context memory to ensure long-term geometric consistency, followed by Sec. 3.4 covering our context forcing, which mitigates exposure bias and enables few-step generation while maintaining long-term consistency. Finally, Sec. 3.5 details additional optimizations for real-time streaming generation. The pipeline is shown in Fig. 2.

## 3.1 Preliminaries

**Full-sequence Video Diffusion Model.** Current video diffusion models \[37, 72\] typically consist of a causal 3D VAE \[34\] and a Diffusion Transformer (DiT) \[58\], where each DiT block is composed of 3D self-attention, cross-attention, and feedforward network (FFN). The diffusion timestep is processed by positional embedding (PE) and a Multi-Layer Perceptron (MLP) to modulate the DiT blocks. The model is trained using flow matching \[48\]. Specifically, given a video latent $z_{0}$ encoded by the 3D VAE, a random noise $z_{1}\sim \mathcal{N}(0,I)$, and a diffusion timestep $k\in[0,1]$, an intermediate latent $z_{k}$ is obtained through linear interpolation. The model is trained to predict the velocity $v_{k}=z_{0}-z_{1}$, $$\begin{equation}
     \mathcal{L}_{\text{FM}}(\theta) 
     =\mathbb{E}_{k, z_{0}, z_{1}} \Big\|N_{\theta}(z_k,k) - v_{k} \Big\|^2.
\end{equation}$$

![](images/b4a41948d87163a1d42164ab0c7590fae5322b8b80eea7a63de26dc09c8f7ddf.webp)

Figure 3: <span>Detailed architecture of our autoregressive diffusion transformer. The discrete key is incorporated with time embedding, while the continuous camera pose is injected into causal self-attention through PRoPE [39].</span>

**Chunk-wise Autoregressive Generation.** However, the full-sequence video diffusion model is a non-causal architecture, which limits its ability for infinite-length interactive generation. Inspired by Diffusion Forcing \[10\], we finetune it into a chunk-wise autoregressive video generation model. Specifically, for video latent $z_{0} \in \mathbb{R}^{C\times T\times H\times W}$, we divide it into $\frac{T}{4}$ chunks $\{z_{0}^{i}\in \mathbb{R}^{C\times 4\times H\times W}|i=0,...,\frac{T}{4}-1\}$, and thus each chunk (4 latents) can be decoded into 16 frames. During training, we add different noise levels $k_{i}$ for each chunk and modify the full-sequence self-attention to block causal attention. The training loss is similar to Eq. 1.

## 3.2 Dual Action Representation for Control

Existing methods use keyboard and mouse inputs as action signals and inject the action control via MLP \[56, 79\] or attention blocks \[23, 89\]. This enables the model to learn physically plausible movements across scenes with diverse scales (e.g. very large and small scenes). However, they struggle to provide precise previous locations for spatial memory retrieval. In contrast, camera poses (rotation matrix and translation vector) provide accurate spatial locations that facilitate precise control and memory retrieval, but training only with camera poses faces challenges in training stability due to the scale variance in the training data. To address this, we propose a dual action representation that combines the best of both worlds as shown in Fig. 3. This design not only caches spatial locations for our memory module in Sec. 3.3, but also enables robust and precise control. Specifically, we employ PE and a zero-initialized MLP to encode discrete keys and incorporate it into the timestep embedding, which is then used to modulate the DiT blocks. For continuous camera pose, we leverage relative positional encoding, i.e. , PRoPE \[39\], which offers greater generalizability than commonly used raymaps, to inject complete camera frustums into self-attention blocks. The original self-attention computation is as follows, $$\begin{equation}
     Attn_{1}=Attn(R^\top \odot Q, R^{-1} \odot K, V),
\end{equation}$$ where $R$ represents the 3D rotary PE (RoPE) \[66\] for video latents. To encode frustum relationships between cameras, we utilize an additional attention, $$\begin{equation}
    \begin{split}
     Attn_{2}= & D^{proj} \odot Attn((D^{proj})^\top \odot Q, \\
     &(D^{proj})^{-1} \odot K, (D^{proj})^{-1} \odot V),
    \end{split}
\end{equation}$$ here, <span style="color: black">$D^{proj}=\begin{bmatrix} K & \mathbf{0}\\ \mathbf{0} & 1 \end{bmatrix} T^{cw}$ is derived from the camera’s intrinsic $K$ and extrinsic parameters $T^{cw}$</span>, as described in \[39\]. The result of each self-attention block is $Attn_{1} + zero\_init(Attn_{2})$.

## 3.3 Reconstituted Context Memory for Consistency

![](images/5a6f4f228d5092dacf0cc39696aa0da53cc03a6c6c2fab3343ce6a2ac475233e.webp)

Figure 4a: Full context

![](images/846eb4a7c5048064ecca58be3fe49c5ce407aaaa3939e49ab3ea394aa52748a6.webp)

Figure 4b: Absolute indices

![](images/6f349ab31d30d5610ded64322953d5189d2714efac5d64e4bf3c08af04d3a2a9.webp)

Figure 4c: Relative indices

Figure 4: **Memory mechanism comparisons**. The red and blue blocks represent the memory and current chunk, respectively. The number in each block represents the temporal index in RoPE. For simplicity of illustration, each chunk only contains one frame.

<span style="color: black">Maintaining long-term geometric consistency requires recalling past frames, ensuring content remains unchanged when revisiting to a previous location. However, naively using all past frames as context (Fig. 4) is computationally intractable and redundant for long sequences. To address this, we rebuild a memory context $C_{t}$ from past chunks $O_{t-1}$ for each new chunk $x_t$. Our approach advances beyond prior work \[79, 89, 12\] by combining both short-term temporal cues and long-range spatial references: 1) A temporal memory ($C_{t}^{T}$) comprises $L$ most recent chunks $\{x_{t-L}, ..., x_{t-1}\}$ to ensure short-term motion smoothness. 2) A spatial memory ($C_{t}^{S}$) samples from non-adjacent past frames to prevent geometric drift over long sequences, where $C_{t}^{S} \subseteq O_{t-1}-C_{t}^{T}$. This sampling is guided by geometric relevance scores that incorporate both FOV overlap and camera distance. </span>

<span style="color: black">Once memory context is rebuilt, the challenge shifts to applying them to enforce consistency. Effectively using retrieved context requires overcoming a fundamental flaw in positional encodings. With standard RoPE (Fig.4), the distance between the current chunk and past memory grows unbounded over time. This growing relative distance can eventually exceed the trained interpolation range in RoPE, causing extrapolation artifacts \[66\]. More critically, the growing perceived distance to these long-past spatial memory would weaken their influence on the current prediction. To resolve this, we propose Temporal Reframing (Fig.4). We discard the absolute temporal indices, and dynamically re-assign new positional encodings to all context frames, establishing a fixed, small relative distance to the current, irrespective of their actual temporal gap. This operation effectively “pulls" important past frames closer in time, ensuring their sustained influence and enabling robust extrapolation for long-term consistency. </span>

## 3.4 Context Forcing

Autoregressive models often suffer from error accumulation during long video generation, leading to degraded visual quality over time \[28, 86\]. Moreover, the multi-step denoising of diffusion models is too slow for real-time interaction. <span style="color: black">Recent methods \[28, 82, 50, 13\] address these challenges by distilling a powerful bidirectional teacher diffusion model into a fast, few-step autoregressive student. These techniques force the student’s output distribution $p_{\theta}(x_{0:t})$ to align with the teacher’s, thereby improving generation quality by employing a distribution matching loss \[84\]:</span> $$\begin{equation}
     \nabla_{\theta} \mathcal{L}_{DMD}=\mathbb{E}_{k}(\nabla_{\theta}\text{KL}(p_{\theta}(x_{0:t})||p_{data}(x_{0:t}))),
\end{equation}$$ where the gradient of the reverse KL can be approximated by the score difference derived from teacher model.

![](images/f5da3dc50d2fe52e80b012bda3da9f25dc0a1cb80cd3383ea28a32b732594698.webp)

Figure 5: **Context forcing** is a novel distillation method that employs memory-augmented self-rollout and memory-augmented bidirectional video diffusion to preserve long-term consistency, enable real-time interaction, and mitigate error accumulation.

|  | **Short-term** ($61$ ) | **Long-term** ($\geq 250$ ) |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-7(lr)8-12 | **Real-time** | **PSNR** $\uparrow$ | **SSIM** $\uparrow$ | **LPIPS** $\downarrow$ | $R_{\text{dist}}$ $\downarrow$ | $T_{\text{dist}}$ $\downarrow$ | **PSNR** $\uparrow$ | **SSIM** $\uparrow$ | **LPIPS** $\downarrow$ | $R_{\text{dist}}$ $\downarrow$ | $T_{\text{dist}}$ $\downarrow$ |
| CameraCtrl \[22\] |  | 17.93 | 0.569 | 0.298 | 0.037 | 0.341 | 10.09 | 0.241 | 0.549 | 0.733 | 1.117 |
| SEVA \[96\] |  | 19.84 | 0.598 | 0.313 | 0.047 | 0.223 | 10.51 | 0.301 | 0.517 | 0.721 | 1.893 |
| ViewCrafter \[88\] |  | 19.91 | 0.617 | 0.327 | 0.029 | 0.543 | 9.32 | 0.277 | 0.661 | 1.573 | 3.051 |
| Gen3C \[59\] |  | 21.68 | 0.635 | 0.278 | **0.024** | 0.477 | 15.37 | 0.431 | 0.483 | 0.357 | 0.979 |
| VMem \[74\] |  | 19.97 | 0.587 | 0.316 | 0.048 | 0.219 | 12.77 | 0.335 | 0.542 | 0.748 | 1.547 |
| Matrix-Game-2.0 \[23\] |  | 17.26 | 0.505 | 0.383 | 0.287 | 0.843 | 9.57 | 0.205 | 0.631 | 2.125 | 2.742 |
| GameCraft \[41\] |  | 21.05 | 0.639 | 0.341 | 0.151 | 0.617 | 10.09 | 0.287 | 0.614 | 2.497 | 3.291 |
| Ours (w/o Context Forcing) |  | 21.27 | 0.669 | 0.261 | 0.033 | 0.157 | 16.27 | 0.425 | 0.495 | 0.611 | 0.991 |
| Ours (full) |  | **21.92** | **0.702** | **0.247** | 0.031 | **0.121** | **18.94** | **0.585** | **0.371** | **0.332** | **0.797** |

<span style="color: black">However, these methods are incompatible with memory-aware models due to a critical distribution mismatch. Standard teacher diffusion models are trained on short clips and are inherently memory-less. Even if a teacher is augmented with memory, its bidirectional nature inevitably differs from the student’s causal, autoregressive process. This means that without a meticulously designed memory context to mitigate this gap, the difference in memory context will make their conditional distributions $p(x|C)$ misaligned, which in turn causes distribution matching to fail.</span>

<span style="color: black">We thus propose context forcing as shown in Fig. 5, which alleviates the memory context misalignment between teacher and student for distillation. For the student model, we self-rollout 4 chunks conditioned on the memory context $p_{\theta}(x_{j:j+3}|x_{0:j-1})=\prod \limits_{i=j}^{j+3} p_{\theta}(x_{i}|C_{i})$.</span> <span style="color: black">To construct our teacher model $V_{\beta}$, we augment a standard bidirectional diffusion model with memory, and structure its context by masking $x_{j:j+3}$ from student’s memory context, </span> $$\begin{equation}
     p_{data}(x_{j:j+3}|x_{0:j-1})=p_{\beta}(x_{j:j+3}|C_{j:j+3}-x_{j:j+3}),
\end{equation}$$ where $C_{j:j+3}$ denotes all context memory chunks corresponding to student’s self-rollout $x_{j:j+3}$. By aligning the memory context with the student model, we enforce the distributions represented by the teacher to be as close as possible to the student model, which enables more effectively distribution matching. Moreover, this avoids training $V_{\beta}$ on long videos and redundant context, facilitating the learning of long-term visual distribution. Additionally, we introduce a progressive distillation strategy that incrementally increases the number of self-rollout latents. This facilitates distillation across varying sequence lengths, thereby enhancing long-horizon video generation. Through context forcing, we preserve long-term consistency in real-time generation with 4-denoising steps, and mitigate error accumulation.

![](images/bed0064621c4e21c143da064bc87707e9fed81524d0a9f0a1ac39e2ab83d6706.webp)

Figure 6: **Qualitative comparisons with existing methods.** WorldPlay achieves the state-of-the-art long-term consistency (*shown in red boxes*) and visual quality across diverse scenes, including both first- and third-person real and stylized worlds.

## 3.5 Streaming Generation with Real-Time Latency

<span style="color: black">We augment context forcing with a suite of optimizations to minimize latency, unlocking an interactive streaming experience at 24 FPS and 720p resolution on 8×H800 GPUs.</span>

**Mixed Parallelism Method for DiT and VAE.** Unlike the conventional parallelism method that replicates the entire model or adapting sequence parallelism on the temporal dimension, our parallelism method combines sequence parallelism \[38\] and attention parallelism, which partitions the tokens of each chunk across devices. This design ensures that the computational workload is distributed evenly, substantially reducing per-chunk inference time while maintaining generation quality.

**Streaming Deployment and Progressive Decoding.** To minimize time-to-first-frame and enable seamless interaction, we adopt a streaming deployment architecture using NVIDIA Triton Inference Framework and implement a progressive VAE decoding strategy that decodes and streams frames in smaller batches, allowing users to observe generated content while subsequent frames are still being processed. This streaming pipeline ensures smooth, low-latency interaction even under varying computational loads.

**Quantization and Efficient Attention.** Furthermore, we employ a comprehensive suite of quantization strategies. Specifically, we adopt Sage Attention \[95\], float quantization, and matrix multiplication quantization to improve the inference performance. Additionally, we use KV-cache mechanisms for attention modules to eliminate redundant computations during autoregressive generation.

# 4 Experiments

**Implementation Details.** WorldPlay is trained on a comprehensive dataset comprising approximately 320K high-quality video samples derived from both real-world footage and synthetic environments. Details regarding the dataset processing pipeline and the training/inference are provided in Appendix B and Appendix A, respectively.

**Evaluation Protocol.** <span style="color: black">Our test set comprises 600 cases sourced from DL3DV, game videos, and AI-generated images spanning a range of styles.</span> For the short-term setting, we utilize the camera trajectories from the test videos as the input pose. The generated frames are directly compared against the ground truth to assess visual quality and action precision. For the long-term setting, we test the long-horizon generation ability and long-term consistency using various custom cycle camera trajectories designed to enforce revisiting. Each model generates frames along a customize trajectory and then returns along the same path, metrics are evaluated on the return path by comparing the generated frame to the corresponding frame generated during the initial pass. We employ LPIPS, PSNR, and SSIM to measure visual quality and $R_{\text{dist}}$ and $T_{\text{dist}}$ to quantify action precision.

<span style="color: black"> Specifically, we use the ground truth poses as the input for each model to generate videos. Then, we utilize ViPE to estimate the camera pose of the generated videos. Following the previous works \[22, 88\], we compute the relative poses of the ground truth and generated camera poses by setting the extrinsic matrix of first frame as an identity matrix and normalize the translation scale using the furthest frame. The rotation distance $R_{\text{dis}}$ is calculated by comparing the predicted rotation matrices $R_{gen}$ and ground truth rotation matrices $R_{gt}$: $$\begin{align}
R_{\text{dis}} = \arccos \left( \frac{\text{tr}(\mathbf{R}_{\text{gen}} \mathbf{R}_{\text{gt}}^{\top}) - 1}{2} \right),
\end{align}$$ where $\text{tr}(\cdot)$ denotes the trace of the matrix. The translation distance $T_{dis}$ is computed between the predicted $\mathbf{t}_{\text{gen}}$ and ground truth translation vectors $\mathbf{t}_{\text{gt}}$: $$\begin{align}
T_{\text{dis}} = \| \mathbf{t}_{\text{gt}} - \mathbf{t}_{\text{gen}} \|^2_2.
\end{align}$$ </span>

**Baselines.** We conduct comprehensive comparisons against various baselines, which mainly fall into two categories: 1) *Action-controlled diffusion models without memory*: CameraCtrl \[22\], SEVA \[96\], ViewCrafter \[88\], Matrix-Game 2.0 \[23\] and GameCraft \[41\]; 2) *Action-controlled diffusion models with memory*: Gen3C \[59\] and VMem \[43\]. More evaluation results can be found in Appendix.

## 4.1 Main Result

**Quantitative Results.** As shown in Table 2, in the short-term regime, our approach achieves superior visual fidelity and maintains competitive control accuracy. Although methods leveraging explicit 3D representations (i.e. ViewCrafter \[88\], Gen3C \[59\]) realize more accurate rotation, they suffer from issues such as the inaccurate depth estimation and inconsistent scale when performing translations. For more challenging long-term scenarios, where action accuracy generally degrades, our method remains more stable and achieves the best performance. Regarding long-term geometric consistency, Matrix-Game-2.0 \[23\] and GameCraft \[41\] exhibit poor performance due to the lack of memory mechanism. Although VMem \[43\] and Gen3C \[59\] employ explicit 3D cache to maintain consistency, they are constrained by depth accuracy and alignment, making it difficult to achieve robust long-term consistency. Benefiting from Reconstituted Context Memory, we achieve improved long-term consistency. Moreover, through context forcing, we further prevent error accumulation, resulting in better visual quality and action accuracy. <span style="color: black">To rigorously evaluate the long-horizon 3D structural consistency of our model, we incorporate a more advanced metric, MEt3R \[5\], which explicitly models the multi-view correspondence by leveraging pre-trained 3D geometric priors (e.g., DUSt3R \[2\]). We evaluate the generated long-horizon videos by pairing frames from the initial trajectory with the corresponding frames in the revisiting trajectory, which are then fed into the MEt3R model to quantify their 3D structural alignment. As shown in Table. 3, it clearly demonstrates the superiority of our approach in maintaining precise 3D consistency.</span>

To further validate the efficiency of our optimization strategies proposed in Sec. 3.5, we conduct experiments on inference speed as detailed in Table 4, demonstrating that the tailored parallelization and quantization applied to DiT and VAE significantly boost the inference throughput of our model. Crucially, WorldPlay concurrently achieves the requisite real-time interactivity for immersive simulation.

| **Method**             | **MEt3R Score ($\downarrow$)** |
|:-----------------------|:------------------------------:|
| Gen3C \[59\]           |             0.187              |
| Matrix-Game-2.0 \[23\] |             0.367              |
| GameCraft \[41\]       |             0.305              |
| **Ours (full)**        |           **0.133**            |

Table 3: **Quantitative Comparison of 3D Structural Consistency** using MEt3R \[5\].

| **DiT P&Q** | **VAE P&Q** | **Streaming Decoding** | **FPS** | **Improvement** |
|:-----------:|:-----------:|:----------------------:|:-------:|:---------------:|
|             |             |                        |  2.80   |        —        |
|             |             |                        |  3.80   |  $1.35\times$   |
|             |             |                        |  16.0   |  $5.71\times$   |
|             |             |                        |  24.0   |  $8.57\times$   |

Table 4: **Quantitative evaluation of inference acceleration strategies.** "P" and "Q" denote Parallelism and Quantization, respectively.

| **Action** | **PSNR$\uparrow$** | **SSIM$\uparrow$** | **LPIPS$\downarrow$** | $R_{\text{dist}}$ $\downarrow$ | $T_{\text{dist}}$ $\downarrow$ |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Discrete | 21.47 | 0.661 | 0.248 | 0.103 | 0.615 |  |
| Continuous | 21.93 | 0.665 | 0.231 | 0.038 | 0.287 |  |
| Full | **22.09** | **0.687** | **0.219** | **0.028** | **0.113** |  |

Table 5: **Ablation for action representation.**

**Qualitative Results.** We provide qualitative comparisons with baselines in Fig. 6. The explicit 3D cache used in Gen3C \[59\] is highly sensitive to the quality of intermediate output and limited by the accuracy of depth estimation. Conversely, our reconstituted context memory guarantees long-term consistency with more robust implicit prior, achieving superior generalizability. Matrix-Game-2.0 \[23\] and GameCraft \[41\] fail to support free exploration due to the lack of memory. Furthermore, they do not generalize well to third-person scenarios, making it difficult to control agents and limiting their applicability. In contrast, WorldPlay successfully extends its efficacy to these scenarios and maintains high visual fidelity and long-term geometric consistency.

## 4.2 Ablation

**Action Representation.** Table 5 validates the effectiveness of the proposed dual-action representation. When using only discrete keys as action signals, the model struggles to achieve fine-grained control, such as the distance of movement or the degree of rotation, resulting in poor performance on $R_{\text{dist}}$ and $T_{\text{dist}}$ metrics. Using continuous camera poses yields better results but converges more difficult due to scale variance. By employing the dual-action representation, we achieve the best overall control performance.

|  | **PSNR$\uparrow$** | **SSIM$\uparrow$** | **LPIPS$\downarrow$** | $R_{\text{dist}}$ $\downarrow$ | $T_{\text{dist}}$ $\downarrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|
| RoPE | 14.03 | 0.358 | 0.534 | 0.805 | 1.341 |
| Reframed RoPE | **16.27** | **0.425** | **0.495** | **0.611** | **0.991** |

Table 6: **Ablation for positional encoding design in memory.** The results are evaluated on the long-term test data.

![](images/90e36c15d24f65079174052f518f59be5599c649df64dcecb9a561bf0e36ea51.webp)

Figure 7: **RoPE design comparisons. Upper:** Our reframed RoPE avoids exceeding the the positional range in standard RoPE, alleviating error accumulation. **Bottom:** By maintaining a small relative distance to long-range spatial memory, it achieves better long-term consistency.

**RoPE Design.** Table. 6 presents the quantitative results of different RoPE designs within the memory mechanism <span style="color: black">as detailed in Sec. 3.3</span>, showing that reframed rope outperforms naive counterparts, especially on visual metrics. As illustrated in the upper part of Fig. 7, RoPE is more prone to error accumulation. It also increases the distance between memory and predicted chunk due to absolute temporal indices, resulting in weaker geometric consistency, as shown in the lower part of Fig. 7.

![](images/652b8af0081183fc9970e440dafcae00f83cd6f3ace333f34db0a82163b87c0b.webp)

Figure 8: **Ablation for context forcing.** **a)** When the teacher and student have misaligned context, it leads to distillation failure, resulting in collapsed outputs. **b)** Leveraging memory-less teacher introduces a distribution mismatching. **c)** Self-rollout historical context can introduce artifacts. Zoom in for details.

![](images/75f9f1531afefd62c29d84600843fee7077cfc7aa3f209941e36798e33a531c2.webp)

Figure 9: **3D reconstruction results.** We first utilize our model to autoregressively generate videos. The videos are then processed by a 3D reconstruction model to produce the final point clouds.

**Context Forcing.** To verify the importance of memory alignment, we train the teacher model following \[89\], where the memory is selected at latent level rather than at chunk level. Although this may reduce the number of memory context in the teacher model, it also introduce misaligned context between the teacher and student model, leading to collapsed results as shown in Fig. 8a. Moreover, utilizing a memory-less bidirectional model as the teacher induces a distribution mismatch, which hinders long-horizon video generation and significantly compromises long-term consistency, as illustrated in Fig. 8b. Additionally, for the past chunks $x_{0:j-1}$, we attempt to self-rollout historical chunks as context following \[82\]. However, this may cause the bidirectional diffusion model to provide inaccurate score estimation, as it is trained using clean chunks as memory. Consequently, this discrepancy introduces artifacts as illustrated in Fig. 8c. We obtain historical chunks by sampling from real videos, which yields superior results as shown in Fig. 8d.

## 4.3 Application

**3D Reconstruction.** Benefiting from the long-term geometric consistency, we can integrate a feed-forward 3D reconstruction model \[51\] to produce high-quality point clouds <span style="color: black">from the generated videos</span>, as presented in Fig. 1 (d) and Fig. 9.

![](images/f02bcbf696fdcc324f8c1e43e87afe2b77954f45dec5090b7acee6177490e35e.webp)

Figure 10: **Promptable event.** Our method supports text-based manipulation during streaming.

**Promptable Event.** <span style="color: black">Beyond navigation control, WorldPlay supports text-based interaction to trigger dynamic world events <span style="color: black">(i.e. , environmental transitions and object appearances)</span>. As shown in Fig. 10 and Fig. 1 (e), users can prompt at any time to responsively alter the ongoing stream.</span>

# 5 Conclusion

<span style="color: black">WorldPlay is a powerful world model with real-time interaction and long-term geometric consistency. It empowers users to customize unique worlds from a single image or text prompt. While focused on navigation control, its architecture has shown potential for richer interaction like dynamic, text-triggered events. By providing a systematic framework for control, memory, and distillation, WorldPlay marks a critical step toward creating consistent and interactive virtual worlds. </span>

<span style="color: black"> **Limitations.** While WorldPlay demonstrates strong performance, several avenues remain open for exploration and improvement. First, our model can generawting videos of approximately 30 seconds, efficiently scaling this framework to longer durations, such as minutes or hours \[13, 14\], remains a significant challenge. Second, although distillation is utilized to mitigate error accumulation, fundamentally averting this phenomenon during the training of autoregressive diffusion models remains a critical open challenge. Moreover, expanding the action types to a broader set with multi-agent interaction and complex physical dynamics is another promising direction. Finally, retrieval mechanisms based on the FOV may fail to accurately identify memory context when faced with significant occlusions \[89\]. </span>

# Acknowledgement

This work was supported by the Hong Kong Research Grants Council under the Areas of Excellence scheme grant AoE/E-601/22-R and NSFC/RGC Collaborative Research Scheme grant CRS$\_$HKUST603/22.

# Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

[1] Joseph Redmon, Santosh Divvala, Ross Girshick, and Ali Farhadi. You only look once: Unified, real-time object detection. In *CVPR*, pages 779–788, 2016.

[2] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, and Jerome Revaud. : Geometric 3D vision made easy. In *CVPR*, pages 20697–20709, 2024.

[3] Yuan Zhou, Qiuyue Wang, Yuxuan Cai, and Huan Yang. Allegro: Open the black box of commercial-level video generation model. , 2024.

[4] Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos J Storkey, Tim Pearce, and François Fleuret. Diffusion for world modeling: Visual details matter in Atari. In *Advances in Neural Information Processing Systems*, volume 37, pages 58757–58791, 2024.

[5] Mohammad Asim, Christopher Wewer, Thomas Wimmer, Bernt Schiele, and Jan Eric Lenssen. : Measuring multi-view consistency in generated images. In *CVPR*, pages 6034–6044, 2025.

[6] Sherwin Bahmani, Ivan Skorokhodov, Guocheng Qian, Aliaksandr Siarohin, Willi Menapace, Andrea Tagliasacchi, David B Lindell, and Sergey Tulyakov. : Analyzing and improving 3D camera control in video diffusion transformers. In *CVPR*, pages 22875–22889, 2025.

[7] Amir Bar, Gaoyue Zhou, Danny Tran, Trevor Darrell, and Yann LeCun. Navigation world models. In *CVPR*, pages 15791–15801, 2025.

[8] Chenjie Cao, Jingkai Zhou, Shikai Li, Jingyun Liang, Chaohui Yu, Fan Wang, Xiangyang Xue, and Yanwei Fu. : Unifying precisely 3D-enhanced camera and human motion controls for video generation. In *ACM SIGGRAPH Asia*, 2025.

[9] Haoxuan Che, Xuanhua He, Quande Liu, Cheng Jin, and Hao Chen. : Interactive open-world game video generation. In *ICLR*, 2025.

[10] Boyuan Chen, Diego Martı́ Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, and Vincent Sitzmann. : Next-token prediction meets full-sequence diffusion. In *Advances in Neural Information Processing Systems*, volume 37, pages 24081–24125, 2024.

[11] Haoxin Chen, Yong Zhang, Xiaodong Cun, Menghan Xia, Xintao Wang, Chao Weng, and Ying Shan. : Overcoming data limitations for high-quality video diffusion models. In *CVPR*, pages 7310–7320, 2024.

[12] Taiye Chen, Xun Hu, Zihan Ding, and Chi Jin. Learning world models for interactive video generation. In *Advances in Neural Information Processing Systems*, volume 38, pages 154456–154483, 2025.

[13] Justin Cui, Jie Wu, Ming Li, Tao Yang, Xiaojie Li, Rui Wang, Andrew Bai, Yuanhao Ban, and Cho-Jui Hsieh. : Towards minute-scale high-quality video generation. In *ICLR*, 2026.

[14] Justin Cui, Jie Wu, Ming Li, Tao Yang, Xiaojie Li, Rui Wang, Andrew Bai, Yuanhao Ban, and Cho-Jui Hsieh. : Longer than longer, scaling video generation to hour. , 2026.

[15] Haoyi Duan, Hong-Xing Yu, Sirui Chen, Li Fei-Fei, and Jiajun Wu. : A unified evaluation benchmark for world generation. In *ICCV*, pages 27713–27724, 2025.

[16] Kevin Frans, Danijar Hafner, Sergey Levine, and Pieter Abbeel. One step diffusion via shortcut models. In *ICLR*, 2025.

[17] Yu Gao, Haoyuan Guo, Tuyen Hoang, Weilin Huang, Lu Jiang, Fangyuan Kong, Huixia Li, Jiashi Li, Liang Li, Xiaojie Li, et al. Seedance 1.0: Exploring the boundaries of video generation models. , 2025.

[18] Runway. Introducing GEN-3 alpha: A new frontier for video gneration. .

[19] Zhengyang Geng, Mingyang Deng, Xingjian Bai, Zico Kolter, and Kaiming He. Mean flows for one-step generative modeling. In *Advances in Neural Information Processing Systems*, volume 38, pages 75460–75482, 2025.

[20] Yuwei Guo, Ceyuan Yang, Anyi Rao, Zhengyang Liang, Yaohui Wang, Yu Qiao, Maneesh Agrawala, Dahua Lin, and Bo Dai. : Animate your personalized text-to-image diffusion models without specific tuning. In *ICLR*, 2024.

[21] Minimax. Hailuo video model, 2024. <https://hailuoai.video>.

[22] Hao He, Yinghao Xu, Yuwei Guo, Gordon Wetzstein, Bo Dai, Hongsheng Li, and Ceyuan Yang. : Enabling camera control for text-to-video generation. In *ICLR*, 2025.

[23] Xianglong He, Chunli Peng, Zexiang Liu, Boyang Wang, Yifan Zhang, Qi Cui, Fei Kang, Biao Jiang, Mengyin An, Yangyang Ren, et al. 2.0: An open-source, real-time, and streaming interactive world model. , 2025.

[24] Roberto Henschel, Levon Khachatryan, Hayk Poghosyan, Daniil Hayrapetyan, Vahram Tadevosyan, Zhangyang Wang, Shant Navasardyan, and Humphrey Shi. : Consistent, dynamic, and extendable long video generation from text. In *CVPR*, pages 2568–2577, 2025.

[25] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. In *Advances in Neural Information Processing Systems*, volume 33, pages 6840–6851, 2020.

[26] Yicong Hong, Yiqun Mei, Chongjian Ge, Yiran Xu, Yang Zhou, Sai Bi, Yannick Hold-Geoffroy, Mike Roberts, Matthew Fisher, Eli Shechtman, et al. : Interactive video world model with long-horizon memory. , 2025.

[27] Ziqi Huang, Yinan He, Jiashuo Yu, Fan Zhang, Chenyang Si, Yuming Jiang, Yuanhan Zhang, Tianxing Wu, Qingyang Jin, Nattapol Chanpaisit, et al. : Comprehensive benchmark suite for video generative models. In *CVPR*, pages 21807–21818, 2024.

[28] Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. : Bridging the train-test gap in autoregressive video diffusion. In *Advances in Neural Information Processing Systems*, volume 38, pages 167283–167308, 2025.

[29] Jiahui Huang, Qunjie Zhou, Hesam Rabeti, Aleksandr Korovko, Huan Ling, Xuanchi Ren, Tianchang Shen, Jun Gao, Dmitry Slepichev, Chen-Hsuan Lin, et al. : Video pose engine for 3D geometric perception. , 2025.

[30] Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu, Zhenwei Wang, Junta Wu, Jie Jiang, Hui Li, Rynson Lau, Wangmeng Zuo, et al. Voyager: Long-range and world-consistent video diffusion for explorable 3D scene generation. , 44(6):1–15, 2025.

[31] Team HunyuanWorld. : Generating immersive, explorable, and interactive 3D worlds from words or pixels. , 2025.

[32] Minguk Kang, Richard Zhang, Connelly Barnes, Sylvain Paris, Suha Kwak, Jaesik Park, Eli Shechtman, Jun-Yan Zhu, and Taesung Park. Distilling diffusion models into conditional gans. In *ECCV*, pages 428–447. Springer, 2024.

[33] Jihwan Kim, Junoh Kang, Jinyoung Choi, and Bohyung Han. : Generating infinite videos from text without training. In *Advances in Neural Information Processing Systems*, volume 37, pages 89834–89868, 2024.

[34] Diederik P Kingma and Max Welling. Auto-encoding variational bayes. , 2013.

[35] Kuaishou. Kling video model, 2024. <https://klingai.com/global/>.

[36] Xin Kong, Shikun Liu, Xiaoyang Lyu, Marwan Taher, Xiaojuan Qi, and Andrew J Davison. : A generative model for scalable view synthesis. In *CVPR*, pages 9503–9513, 2024.

[37] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, et al. : A systematic framework for large video generative models. , 2024.

[38] Shenggui Li, Fuzhao Xue, Chaitanya Baranwal, Yongbin Li, and Yang You. Sequence parallelism: Long sequence training from system perspective. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki, editors, *Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 2391–2404, Toronto, Canada, July 2023. Association for Computational Linguistics.

[39] Ruilong Li, Brent Yi, Junchen Liu, Hang Gao, Yi Ma, and Angjoo Kanazawa. Cameras as relative positional encoding. In *Advances in Neural Information Processing Systems*, volume 38, pages 15984–16009, 2025.

[40] Xinyang Li, Tengfei Wang, Zixiao Gu, Shengchuan Zhang, Chunchao Guo, and Liujuan Cao. : High-quality 3D scene generation within seconds. In *ICLR*, 2026.

[41] Jiaqi Li, Junshu Tang, Zhiyong Xu, Longhuang Wu, Yuan Zhou, Shuai Shao, Tianbao Yu, Zhiguo Cao, and Qinglin Lu. : High-dynamic interactive game video generation with hybrid history condition. , 2025.

[42] Zhen Li, Chuanhao Li, Xiaofeng Mao, Shaoheng Lin, Ming Li, Shitian Zhao, Zhaopan Xu, Xinyue Li, Yukang Feng, Jianwen Sun, et al. Sekai: A video dataset towards world exploration. In *Advances in Neural Information Processing Systems*, volume 38, 2025.

[43] Runjia Li, Philip Torr, Andrea Vedaldi, and Tomas Jakab. : Consistent interactive video scene generation with surfel-indexed view memory. In *ICCV*, 2025.

[44] Shanchuan Lin, Anran Wang, and Xiao Yang. : Progressive adversarial diffusion distillation. , 2024.

[45] Shanchuan Lin, Ceyuan Yang, Hao He, Jianwen Jiang, Yuxi Ren, Xin Xia, Yang Zhao, Xuefeng Xiao, and Lu Jiang. Autoregressive adversarial post-training for real-time interactive video generation. In *Advances in Neural Information Processing Systems*, volume 38, pages 41061–41086, 2025.

[46] Shanchuan Lin, Xin Xia, Yuxi Ren, Ceyuan Yang, Xuefeng Xiao, and Lu Jiang. Diffusion adversarial post-training for one-step video generation. In *ICML*, 2025.

[47] Lu Ling, Yichen Sheng, Zhi Tu, Wentian Zhao, Cheng Xin, Kun Wan, Lantao Yu, Qianyu Guo, Zixun Yu, Yawen Lu, et al. : A large-scale scene dataset for deep learning-based 3D vision. In *CVPR*, pages 22160–22169, 2024.

[48] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. In *ICLR*, 2023.

[49] Fangfu Liu, Wenqiang Sun, Hanyang Wang, Yikai Wang, Haowen Sun, Junliang Ye, Jun Zhang, and Yueqi Duan. : Reconstruct any scene from sparse views with video diffusion model. , 2026.

[50] Kunhao Liu, Wenbo Hu, Jiale Xu, Ying Shan, and Shijian Lu. : Autoregressive long video diffusion in real time. In *ICLR*, 2026.

[51] Yifan Liu, Zhiyuan Min, Zhenwei Wang, Junta Wu, Tengfei Wang, Yixuan Yuan, Yawei Luo, and Chunchao Guo. : Universal 3D world reconstruction with any-prior prompting. , 2025.

[52] Yanzuo Lu, Yuxi Ren, Xin Xia, Shanchuan Lin, Xing Wang, Xuefeng Xiao, Andy J Ma, Xiaohua Xie, and Jian-Huang Lai. Adversarial distribution matching for diffusion distillation towards efficient image and video synthesis. In *ICCV*, pages 16818–16829, 2025.

[53] Xiaofeng Mao, Shaoheng Lin, Zhen Li, Chuanhao Li, Wenshuo Peng, Tong He, Jiangmiao Pang, Mingmin Chi, Yu Qiao, and Kaipeng Zhang. : An interactive world generation model. , 2025.

[54] Xiaofeng Mao, Zhen Li, Chuanhao Li, Xiaojie Xu, Kaining Ying, Tong He, Jiangmiao Pang, Yu Qiao, and Kaipeng Zhang. : A text-controlled interactive world generation model. , 2025.

[55] Takeru Miyato, Bernhard Jaeger, Max Welling, and Andreas Geiger. : A geometry-aware attention mechanism for multi-view transformers. In *ICLR*, 2024.

[56] Etched Decart. Oasis: A universe in a transformer. <https://oasis-model.github.io/>, 2024.

[57] Jack Parker-Holder, Philip Ball, Jake Bruce, Vibhavari Dasagi, Kristian Holsheimer, Christos Kaplanis, Alexandre Moufarek, Guy Scully, et al. Genie 2: A large-scale foundation world model. .

[58] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *ICCV*, pages 4195–4205, 2023.

[59] Xuanchi Ren, Tianchang Shen, Jiahui Huang, Huan Ling, Yifan Lu, Merlin Nimier-David, Thomas Müller, Alexander Keller, Sanja Fidler, and Jun Gao. : 3D-informed world-consistent video generation with precise camera control. In *CVPR*, pages 6121–6132, 2025.

[60] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In *CVPR*, pages 10684–10695, 2022.

[61] Tim Salimans and Jonathan Ho. Progressive distillation for fast sampling of diffusion models. In *ICLR*, 2022.

[62] Axel Sauer, Dominik Lorenz, Andreas Blattmann, and Robin Rombach. Adversarial diffusion distillation. In *ECCV*, pages 87–103. Springer, 2024.

[63] Axel Sauer, Frederic Boesel, Tim Dockhorn, Andreas Blattmann, Patrick Esser, and Robin Rombach. Fast high-resolution image synthesis with latent adversarial diffusion distillation. In *ACM SIGGRAPH Asia*, pages 1–11, 2024.

[64] Joonghyuk Shin, Zhengqi Li, Richard Zhang, Jun-Yan Zhu, Jaesik Park, Eli Shechtman, and Xun Huang. : Real-time video generation with interactive motion controls. In *ICLR*, 2026.

[65] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In *ICLR*, 2021.

[66] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. , 568, 2024.

[67] Wenqiang Sun, Shuo Chen, Fangfu Liu, Zilong Chen, Yueqi Duan, Jun Zhang, and Yikai Wang. : Create any 3D and 4D scenes from a single image with controllable video diffusion. In *ICCV*, 2025.

[68] Wenqiang Sun, Fangyun Wei, Jinjing Zhao, Xi Chen, Zilong Chen, Hongyang Zhang, Jun Zhang, and Yan Lu. From virtual games to real-world play. , 2025.

[69] Junshu Tang, Jiacheng Liu, Jiaqi Li, Longhuang Wu, Haoyu Yang, Penghao Zhao, Siruis Gong, Xiang Yuan, Shuai Shao, and Qinglin Lu. : Instruction-following interactive game world model. , 2025.

[70] Dani Valevski, Yaniv Leviathan, Moab Arar, and Shlomi Fruchter. Diffusion models are real-time game engines. In *ICLR*, 2025.

[71] Google Deepmind. Veo3 video model, 2025. <https://deepmind.google/models/veo/>.

[72] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models. , 2025.

[73] Zhengyi Wang, Cheng Lu, Yikai Wang, Fan Bao, Chongxuan Li, Hang Su, and Jun Zhu. : High-fidelity and diverse text-to-3D generation with variational score distillation. In *Advances in Neural Information Processing Systems*, volume 36, pages 8406–8441, 2023.

[74] Zhouxia Wang, Ziyang Yuan, Xintao Wang, Yaowei Li, Tianshui Chen, Menghan Xia, Ping Luo, and Ying Shan. : A unified and flexible motion controller for video generation. In *ACM SIGGRAPH*, pages 1–11, 2024.

[75] Thaddäus Wiedemer, Yuxuan Li, Paul Vicol, Shixiang Shane Gu, Nick Matarese, Kevin Swersky, Been Kim, Priyank Jaini, and Robert Geirhos. Video models are zero-shot learners and reasoners. , 2025.

[76] Jay Zhangjie Wu, Yuxuan Zhang, Haithem Turki, Xuanchi Ren, Jun Gao, Mike Zheng Shou, Sanja Fidler, Zan Gojcic, and Huan Ling. : Improving 3D reconstructions with single-step diffusion models. In *CVPR*, pages 26024–26035, 2025.

[77] Jiannan Xiang, Yi Gu, Zihan Liu, Zeyu Feng, Qiyue Gao, Yiyan Hu, Benhao Huang, Guangyi Liu, Yichi Yang, Kun Zhou, et al. : A world model for general, interactable, and long-horizon world simulation. , 2025.

[78] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient streaming language models with attention sinks. In *ICLR*, 2024.

[79] Zeqi Xiao, Yushi Lan, Yifan Zhou, Wenqi Ouyang, Shuai Yang, Yanhong Zeng, and Xingang Pan. : Long-term consistent world simulation with memory. In *Advances in Neural Information Processing Systems*, volume 38, pages 49632–49652, 2026.

[80] Jiaqi Xu, Xinyi Zou, Kunzhe Huang, Yunkuo Chen, Bo Liu, MengLi Cheng, Xing Shi, and Jun Huang. : A high-performance long video generation method based on transformer architecture. In *ACM MM*, 2025.

[81] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, et al. : Text-to-video diffusion models with an expert transformer. In *ICLR*, 2024.

[82] Shuai Yang, Wei Huang, Ruihang Chu, Yicheng Xiao, Yuyang Zhao, Xianbang Wang, Muyang Li, Enze Xie, Yingcong Chen, Yao Lu, et al. : Real-time interactive long video generation. In *ICLR*, 2026.

[83] Hidir Yesiltepe, Tuna Han Salih Meral, Adil Kaan Akan, Kaan Oktay, and Pinar Yanardag. : Action-controllable infinite video generation emerges from autoregressive self-rollout. In *CVPR*, 2026.

[84] Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and Bill Freeman. Improved distribution matching distillation for fast image synthesis. In *Advances in Neural Information Processing Systems*, volume 37, pages 47455–47487, 2024.

[85] Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Fredo Durand, William T Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In *CVPR*, pages 6613–6623, 2024.

[86] Tianwei Yin, Qiang Zhang, Richard Zhang, William T Freeman, Fredo Durand, Eli Shechtman, and Xun Huang. From slow bidirectional to fast autoregressive video diffusion models. In *CVPR*, pages 22963–22974, 2025.

[87] Hong-Xing Yu, Haoyi Duan, Junhwa Hur, Kyle Sargent, Michael Rubinstein, William T Freeman, Forrester Cole, Deqing Sun, Noah Snavely, Jiajun Wu, et al. : Going from anywhere to everywhere. In *CVPR*, pages 6658–6667, 2024.

[88] Wangbo Yu, Jinbo Xing, Li Yuan, Wenbo Hu, Xiaoyu Li, Zhipeng Huang, Xiangjun Gao, Tien-Tsin Wong, Ying Shan, and Yonghong Tian. : Taming video diffusion models for high-fidelity novel view synthesis. , 2025.

[89] Jiwen Yu, Jianhong Bai, Yiran Qin, Quande Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Xihui Liu. Context as Memory: Scene-consistent interactive long video generation with memory retrieval. In *ACM SIGGRAPH Asia*, 2025.

[90] Jiwen Yu, Yiran Qin, Xintao Wang, Pengfei Wan, Di Zhang, and Xihui Liu. : Creating new games with generative interactive videos. In *ICCV*, 2025.

[91] Mark YU, Wenbo Hu, Jinbo Xing, and Ying Shan. : Redirecting camera trajectory for monocular videos via diffusion models. In *ICCV*, 2025.

[92] Hong-Xing Yu, Haoyi Duan, Charles Herrmann, William T Freeman, and Jiajun Wu. : Interactive 3D scene generation from a single image. In *CVPR*, pages 5916–5926, 2025.

[93] Haiyu Zhang, Xinyuan Chen, Yaohui Wang, Xihui Liu, Yunhong Wang, and Yu Qiao. : Accelerating video diffusion model with synthetic dataset. , 2025.

[94] Lvmin Zhang, Shengqu Cai, Muyang Li, Gordon Wetzstein, and Maneesh Agrawala. Frame context packing and drift prevention in next-frame-prediction video diffusion models. In *Advances in Neural Information Processing Systems*, volume 38, pages 30546–30566, 2025.

[95] Jintao Zhang, Jia Wei, Pengle Zhang, Jun Zhu, and Jianfei Chen. : Accurate 8-bit attention for plug-and-play inference acceleration. In *ICLR*, 2025.

[96] Jensen Zhou, Hang Gao, Vikram Voleti, Aaryaman Vasishta, Chun-Han Yao, Mark Boss, Philip Torr, Christian Rupprecht, and Varun Jampani. : Generative view synthesis with diffusion models. In *ICCV*, pages 12405–12414, 2025.

# A Training and Inference Details

We adopt the pretrained DiT-based video diffusion models \[72, 37\] as the backbone. For the chunk-wise autoregressive diffusion transformer, we group 4 latents into a chunk. For the memory context, we set the temporal memory length to 3 chunks and the spatial memory length to 1 chunk. Moreover, inspired by \[82, 50, 78\], we observe that preserving the first chunk as attention sink enhances long-term consistency and further mitigates error accumulation. For the bidirectional teacher model $V_{\beta}$, we also adopt the dual-action representation and construct the memory context as described in Sec. 3.4. The training consists of three stages.

**Stage One: Action Control.** In the first stage, we focus on injecting action control into the pretrained model. We employ the dual action representation to the pretrained model and train the bidirectional action model for 30K iterations. Then, we replace the 3D self-attention with block causal attention and train for an additional 30K iterations as our AR action model. We find that this enables the AR action model to converge more easily. In this stage, the model is trained on 61 frames (4 chunks) using the Adam optimizer with a learning rate of $1e-5$ and a batch size of 64.

**Stage Two: Memory.** In the second stage, we train the bidirectional action model and the AR action model with context memory as described in Sec.3.3 and Sec.3.4, respectively. <span style="color: black">For the bidirectional action model, the generation sequence consists of 4 chunks $x_{j:j+3}$ (16 latents, 61 frames). We utilize $C_{j:j+3} - x_{j:j+3}$ as a variable-length memory context for the teacher. Following the Flow Matching framework, we apply noise from $[0, 1]$ to $x_{j:j+3}$, while the memory context $C_{j:j+3} - x_{j:j+3}$ undergoes uniform noise sampling from $[0, 0.2]$ to enable robust conditioning. Crucially, the training loss are computed strictly on the generation sequence. In stage two, both the bidirectional and AR models are trained on sequences of up to 160 latents (637 frames).</span> Other settings remain the same as in the first stage.

**Stage Three: Context Forcing.** In the final stage, we use the bidirectional model as the teacher and the AR model as the student for distillation. To stabilize the distillation process, we employ a progressive training strategy that gradually increases the maximum length of the generated latents. For the student model, the learning rate is set to $1e-6$, while for the bidirectional model, which is used to compute the fake score, the learning rate is set to $2e-7$. The models are trained for 2K iteration with a batch size of 64. All other hyperparameters follow \[28\]. For the details of context forcing, see Algorithm 1.

Finally, our AR model can produce multiple chunks in a streaming fashion with KV cache as shown in Algorithm 2. When the user provides only camera poses, we first compute the relative translations and rotations between consecutive poses, and then apply a thresholding mechanism to identify and convert them into discrete actions. Conversely, when only discrete actions are available, we use the predefined relative translations and rotations associated with each action to convert them into camera poses.

Algorithm 2: Inference with KV Cache

p0.25 \>p0.3\> p0.3 \>p0.1 \> p0.1 **Category** & **Data Source** & **Annotation (discrete, continuous)** & **\# Clips** & **Ratios**\
Real-World Dynamics & Sekai \[42\] & (, ) & 40K & 12.5%\
Real-World 3D Scene & DL3DV \[47\] & (, ) & 60K & 18.75%\
Synthetic 3D Scene & UE Rendering & (, ) & 50K & 15.625%\
Simulation Dynamics & Game Video Recordings & (, ) & 170K & 53.125%\

![](images/d5737163ed343c1c5609ff0067131476acad744c10716ec8efc7ccbb403bee9c.webp)

Figure 11: **Camera trajectories included in our collected dataset.**

# B Dataset

Table 7 provides a comprehensive breakdown of our dataset. We deliberately curate a diverse and high-quality collection, encompassing data from the simulation engine and real world, as well as static and dynamic environments, to guarantee the strong generalization of our model.

For Real-World Dynamics, we employ the Sekai dataset \[42\]. However, the original videos often suffer from scene clutter and high dynamics. To address these issues, we implement a rigorous filtering pipeline. Specifically, we apply a state-of-the-art object detection model (YOLO \[1\]) to identify the presence of crowds and vehicles. By setting an empirical threshold, we filter out clips with high densities of moving objects, thereby ensuring annotation accuracy and stable training.

Regarding the Real-World 3D Scene data (DL3DV \[47\]), the original videos lack diversity in camera movement speed and trajectory complexity. To overcome this, we implement a sophisticated processing workflow: 3D Scene Reconstruction $\rightarrow$ Customized Trajectory Rendering $\rightarrow$ Visual Quality Filtering $\rightarrow$ Video Repair Post-processing (using Difix3D+ \[76\]). This procedure yields additional 60K high-quality real video clips featuring balanced movement speed. During the customized trajectory rendering stage, we deliberately design diverse revisit trajectories to facilitate the learning of long-term geometric consistency. The discrete actions and continuous camera poses in these rendered data are highly accurate, which helps the model learn well-structured action patterns.

For Synthetic 3D Scene (UE Rendering) data, we collect hundreds of UE scenes and obtain 50K video clips by rendering complex, customized trajectories. For Simulation Dynamics (Game Video Recordings), we establish a dedicated game recording platform and invite players to record 170K video clips from 1st/3rd-person AAA games.

We segment the original long videos into 30 to 40 seconds clips and employ a vision-language model to produce descriptive text annotations for every clip. Subsequently, we leverage VIPE \[29\] to generate high-quality camera poses for clips without camera annotations. However, given the long duration and high scene diversity of our dataset, we observe that pose estimation could be inaccurate, i.e. , pose collapse. Therefore, we filter out videos whose adjacent frames exhibit erratic camera positions or rotation angles. <span style="color: black">Specifically, we utilize the Peak-to-Median Ratio (PMR, the ratio of the maximum inter-frame motion to the median) of inter-frame motions as a detection metric. We subsample the predicted poses every four frames and compute the relative transformations to approximate the camera’s instantaneous velocity. By evaluating the PMR, we can robustly identify impulsive pose jumps. Clips exhibiting a PMR above a conservative threshold (set to 5.0 in our experiments) are classified as unacceptable and are discarded.</span> Finally, for clips lacking discrete action annotations, we derive them from the continuous camera poses: we project the rotation and translation components onto the $x, y, z$ axes and apply a threshold to map these continuous values into corresponding discrete action states.

Fig. 11 illustrates the camera trajectories. Our dataset contains complex and diverse trajectories, including a large number of revisit trajectories, which enables our model to learn precise action control and long-term geometric consistency.

# C Additional Experimental Results

![](images/66097d51806cc8044b2737ab618b5a36fbc744ba687c92e28d7f2813f1983daf.webp)

Figure 12: **More qualitative results.**

![](images/3375698e16f3c1bab6e0d1ecd0b225bd9c799d529f5d39ab1fcc50470665327d.webp)

Figure 13: **More visualization results.**

![](images/06c07e6120ed4e52dd144b17b1c1c18a684adbf123a467aaf4b39b26b5e142ec.webp)

Figure 14: **Long video generation.**

## C.1 More Qualitative Results

Fig. 12 illustrates the results of WorldPlay under various actions and virtual environments. As shown in the first three rows, we can interact with complex composite actions, e.g. , various combinations of movements. Moreover, WorldPlay can follow intricate trajectories, such as complex rotations and alternating sequences of rotations and movements as demonstrated in the middle six rows. This enhanced control capability is enabled by our dual action representation, which allows for more precise and reliable action guidance. Furthermore, WorldPlay exhibits strong generalization, enabling it to control different types of agents, e.g. , human or animals, to roam within the scenes as shown <span style="color: black">in the last two rows in Fig. 12 and the last two cases in Fig. 13</span>. For more intuitive perspectives, please refer to the supplementary videos.

## C.2 Long Video Generation

r0.5 ![](images/07e6d8fc7f043b10fcf11bb780c71447bf2b6cd90146695c14ad0923aaeb1838.webp)

Fig. 14 presents long video generation results from WorldPlay, we maintain long-term consistency, e.g. , frame 1 and frame 252 in the top two examples, and preserve high visual quality throughout the entire sequence. Moreover, our context memory ensures that the generation time for each chunk remains constant and does not increase as the video length grows, enabling real-time interactivity and enhancing the user’s immersive experience. <span style="color: black">Furthermore, the first three rows of Fig. 13 illustrate the generated results spanning 637 frames.</span>

## C.3 Comparison of Models under Context Forcing

![](images/9c58adb250e35035127544a4561d4c7a2f75de649592d80677440642f9a0c942.webp)

Figure 16: Visualization of different models under context forcing.

We provide a comprehensive comparison of different models under context forcing in Table 8 and Fig. 16. The teacher model exhibits better control capability and visual quality due to the bidirectional nature, which provides reliable guidance during distillation. However, this limits its real-time interactivity. Through context forcing, we mitigate error accumulation while maintaining and even surpassing long-term consistency of the student model, yielding improved overall performance. In addition, context forcing reduces the student model’s inference steps, enabling real-time interaction.

|  | **NFE** | **PSNR$\uparrow$** | **SSIM$\uparrow$** | **LPIPS$\downarrow$** | $R_{\text{dist}}$ $\downarrow$ | $T_{\text{dist}}$ $\downarrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Student (AR) | 100 | 16.27 | 0.425 | 0.495 | 0.611 | 0.991 |
| Teacher (Bidirectional) | 100 | **19.31** | **0.599** | 0.383 | **0.209** | **0.717** |
| Final (Distilled) | 4 | 18.94 | 0.585 | **0.371** | 0.332 | 0.797 |

Table 8: **Left: comparison of Models under Context Forcing.** The results are evaluated on the long-term test data. Student (AR) denotes the AR model before distillation, Teacher (bidirectional) refers to the memory-augmented bidirectional video diffusion model, and Final (distilled) represents the AR model after distillation. NFE denotes the number of function evaluations. **Right: ablation for memory size.** Spa. and Tem. denote the number of chunks in spatial memory and temporal memory, respectively.

| **Spa.** | **Tem.** | **PSNR$\uparrow$** | **SSIM$\uparrow$** | **LPIPS$\downarrow$** | $R_{\text{dist}}$ $\downarrow$ | $T_{\text{dist}}$ $\downarrow$ |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3 | 1 | **16.41** | 0.418 | 0.502 | 0.634 | 1.054 |
| 1 | 3 | 16.27 | **0.425** | **0.495** | **0.611** | **0.991** |

Table 8: **Left: comparison of Models under Context Forcing.** The results are evaluated on the long-term test data. Student (AR) denotes the AR model before distillation, Teacher (bidirectional) refers to the memory-augmented bidirectional video diffusion model, and Final (distilled) represents the AR model after distillation. NFE denotes the number of function evaluations. **Right: ablation for memory size.** Spa. and Tem. denote the number of chunks in spatial memory and temporal memory, respectively.

## C.4 Ablation for Memory Size

Table 8 evaluates the effect of different memory sizes. Using a larger spatial memory size leads to slightly better PSNR metric, while a larger temporal memory size better preserves the pretrained model’s temporal continuity, resulting in better overall performance. Moreover, a larger spatial memory size may significantly increase the teacher model’s memory size, as the spatial memory of adjacent chunks may completely differ, while their temporal memory overlaps. This not only increases the difficulty of training the teacher model but also poses challenges for distillation.

![](images/be93fdc4e150381a758c4270d7254e4f0844399e205f6168ccd98f43df075c5d.webp)

Figure 17: Visualization of promptable event and video continuation.

## C.5 Evaluation on VBench

We evaluate our model on VBench \[27\] across diverse metrics. For each baseline, we provide the same image and action to generate long-horizon videos. The results presented in Fig. 15 demonstrate the superior performance of WorldPlay. Notably, our method achieves outstanding results in key aspects such as consistency, motion smoothness, and scene generalizability.

## C.6 Evaluation on WorldScore

We conduct a comprehensive evaluation using the WorldScore \[15\] benchmark, which consists of 2,000 diverse test cases encompassing various styles and scenarios for the static setting. Each case requires generating content based on an input image, a text prompt, and a specific camera trajectory. To assess the effectiveness of our model, we compare it against several state-of-the-art 3D and video generation baselines. Following the evaluation protocol established by Voyager \[30\], we focus on metrics that reflect controllability and generation quality across novel views. As demonstrated in Table 9, our method achieves the highest average score among all compared models, highlighting our model’s superior performance in both precise controllability and high-fidelity generation quality.

|  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Method** | WorldScore , Average | Camera , Control | Object , Control | Content , Alignment | 3D , Consistency | Photometric , Consistency | Style , Consistency | Subjective , Quality |
| WonderJourney \[87\] | 63.75 | 84.60 | 37.10 | 35.54 | 80.60 | 79.03 | 62.82 | <u>66.56</u> |
| WonderWorld \[92\] | <u>72.69</u> | **<u>92.98</u>** | 51.76 | **<u>71.25</u>** | **<u>86.87</u>** | 85.56 | 70.57 | 49.81 |
| EasyAnimate \[80\] | 52.85 | 26.72 | 54.50 | 50.76 | 67.29 | 47.35 | 73.05 | 50.31 |
| Allegro \[3\] | 55.31 | 24.84 | 57.47 | 51.48 | 70.50 | 69.89 | 65.60 | 47.41 |
| Gen-3 \[18\] | 60.71 | 29.47 | <u>62.92</u> | 50.49 | 68.31 | <u>87.09</u> | 62.82 | 63.85 |
| CogVideoX-I2V \[81\] | 62.15 | 38.27 | 40.07 | 36.73 | <u>86.21</u> | **88.12** | <u>83.22</u> | 62.44 |
| Voyager \[30\] | **77.62** | <u>85.95</u> | **66.92** | **68.92** | 81.56 | 85.99 | **84.89** | **71.09** |
| **Ours** | **<u>79.74</u>** | **88.76** | **<u>69.05</u>** | <u>66.51</u> | **86.43** | **<u>89.07</u>** | **<u>85.17</u>** | **<u>73.16</u>** |

# D User Study

We conduct a comprehensive user study across multiple dimensions, including visual quality, control accuracy, and long-term consistency. In our setup, users are presented with two videos, generated from the same initial image and action inputs, and asked to select their preference based on the specified criteria. To ensure the robustness of our evaluation, we select 300 cases from diverse benchmarks such as VBench \[27\] and WorldScore \[15\], and 300 customized trajectories. The final results are then evaluated by a panel of 30 assessors. As shown in Fig. 18, compared to other baselines, our distilled model achieves superior generation quality across all aforementioned evaluation metrics, clearly demonstrating our model’s capability for both real-time interaction and long-term consistency.

r0.5 ![](images/0e95b0862e29bd14f80bdbcf6e7cb62d873fb481d18b987a9d0860455ee3f845.webp)

# E Additional Applications

## E.1 Promptable Event

Due to the autoregressive nature of WorldPlay, we can modify the text prompt at any time to control the subsequent generated content. Specifically, inspired by LongLive \[82\], we employ a KV-recache technique to refresh the cached key–value states whenever the text prompt is modified. This effectively erases residual information from the previous prompt while preserving the motion and visual cues necessary to maintain temporal continuity. As shown in the upper part of Fig. 17, we can change the weather and trigger a fire eruption, or introduce new objects and characters. Through promptable event, we can generate various complex and uncommon scenarios, which can benefit agent learning by enabling agents to handle these unexpected situations.

## E.2 Video Continuation

As shown at the bottom of Fig. 17, WorldPlay can generate follow-up content that remains highly consistent with a given initial video clip in terms of motion, appearance, and lighting. This enables stable video continuation, effectively extending the original video while preserving spatial-temporal consistency and content coherence, which opens up new possibilities in creative video generation and virtual environment construction.
