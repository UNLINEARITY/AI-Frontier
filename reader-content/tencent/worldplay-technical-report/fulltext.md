---
id: tencent:worldplay-technical-report
title: WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling
source_url: https://arxiv.org/abs/2512.14614
source_sha256: 5051aab9b54f14963a6fc8bfda6038fe5a25867dc6efa16e811e2e690bdfbde6
ocr_sha256: ac81b683a80b03a444ac04147c2fee261bf8acceab34fbcd8fda0f138d6b5e64
---

# WorldPlay: Towards Long-Term Geometric Consistency for Real-Time Interactive World Modeling

Wenqiang Sun $^{*13}$ Haiyu Zhang $^{*23}$ Haoyuan Wang $^{*3}$ Junta Wu $^{3}$ Zehan Wang $^{3}$ Zhenwei Wang $^{3}$ Yunhong Wang $^{2}$ Jun Zhang $^{1}$ Tengfei Wang $^{3}$ Chunchao Guo $^{3}$

![](images/535ed17bb76d189752fd289e24e4dc893260c27a5cb87c089fb732824b7aa40c.webp)  
Figure 1. WorldPlay is a real-time, interactive world model that achieves long-term geometric consistency. It responds to user navigation commands in a streaming fashion, while maintaining scenes remain coherent when revisiting (shown in red boxes). Our model shows remarkable generalization across diverse scenes, including (a) real world, (b) stylized world, and (c) third-person agent control. Furthermore, it supports (d) 3D scene generation via reconstruction and (e) dynamic world events triggered by text-based manipulation.

## Abstract

This paper presents WorldPlay, a streaming video diffusion model that enables real-time, interactive world modeling with long-term geometric consistency, resolving the trade-off between speed and memory that limits current methods. WorldPlay draws power from three key ingredients. 1) We use a Dual Action Representation to enable robust action control in response to the user's keyboard and mouse inputs. 2) To enforce long-term consistency, our Reconstituted Context Memory dynamically rebuilds context from past frames and uses temporal reframing to keep geometrically important but long-past frames accessible, effectively alleviating memory attenuation. 3) We also propose Context Forcing, a novel distillation method designed for memory-aware model. Aligning memory context between the teacher and student preserves the student's capacity to use long-range information, enabling real-time speeds while

$^{*}$ Equal contribution $^{1}$ Hong Kong University of Science and Technology $^{2}$ Beihang University $^{3}$ Tencent Hunyuan. Correspondence to: Jun Zhang <eejzhang@ust.hk>, Tengfei Wang <tengfeiwang12@gmail.com>, Chuncaho Guo <chunchaoguo@gmail.com>.

preventing error drift. Taken together, WorldPlay generates long-horizon streaming 720p video at 24 FPS with superior consistency, comparing favorably with existing techniques and showing strong generalization across diverse scenes. Project page and online demo can be found: https://3d-models.hunyuan.tencent.com/world/ and https://3d.hunyuan.tencent.com/sceneTo3D.

## 1 Introduction

World models are driving a pivotal shift in computational intelligence, moving beyond language-centric tasks towards visual and spatial reasoning. By simulating dynamic 3D environments, these models empower agents to perceive and interact with complex surroundings, opening up new possibilities for embodied robotics and game development.

At the forefront of world modeling is real-time interactive video generation, which aims at autoregressively predicting future video frames (or chunks) to deliver instant visual feedback in response to every user's keyboard command. Despite significant progress, a fundamental challenge persists: how to simultaneously achieve real-time generation (speed) and long-term geometric consistency (memory) in interactive world modeling. One class of methods (Decart, 2024; Parker-Holder et al., 2024; He et al., 2025b) prioritizes speed with distillation but neglects memory, resulting in inconsistency where scenes change upon revisit. The other class preserves consistency with explicit (Li et al., 2025b; Ren et al., 2025) or implicit (Xiao et al., 2026; Yu et al., 2025b; Chen et al., 2025) memory, but complex memory makes distillation non-trivial (Sec. 3.4). As summarized in Table 1, the simultaneous achievement of both low latency and high consistency remains an open problem.

To tackle this challenge, we develop WorldPlay, a real-time and long-term consistent world model for general scenes. We consider this problem as a next chunk (16 frames) prediction task for generating streaming videos conditioned on actions from users. Building upon autoregressive diffusion models, WorldPlay draws power from the model's three key ingredients below.

The first is Dual Action Representation for control over agent and camera movement. Previous works (Decart, 2024; Parker-Holder et al., 2024; He et al., 2025b) typically rely on discrete keyboard inputs (e.g., W, A, S, D) as action signals, which afford plausible, scale-adaptive movement but suffer from ambiguity for memory retrieval that requires revisiting exact locations. Conversely, continuous camera poses $(R, T)$ provide spatial locations but cause training instability due to scene scale variance in training data. To combine the best of both worlds, we convert action signals into continuous camera poses and discrete keys, achieving robust control and accurate location caching.

The second key design is Reconstituted Context Memory for maintaining long-term geometric consistency. We actively reconstitute the memory through a two-stage process, moving beyond simple retrieval (Yu et al., 2025b; Xiao et al., 2026). It first dynamically rebuilds a context set by querying past frames based on spatial and temporal proximity. To overcome the long-range decay (the fading influence of distant tokens in Transformers (Su et al., 2024)), we propose temporal reframing to rewrite positional embeddings of these retrieved frames. This operation effectively “pulls” geometrically important but long-past memories closer in time, forcing the model to treat them as recent. This process keeps the influence of relevant long-range information preserved, enabling robust free extrapolation with strong geometric consistency.

The final key ingredient is Context Forcing, a novel distillation method designed for memory-aware models to enable real-time generation. Existing distillation methods (Chen et al., 2024a; Huang et al., 2025c; Yin et al., 2024a) fail to keep long-term memory as there is a fundamental distribution mismatch: training a memory-aware autoregressive student to mimic a memory-less bidirectional teacher. Even when augmenting teacher with memory, mismatched memory context will cause distribution diverge. We solve this by aligning the memory context for teacher and student during distillation. This alignment facilitates effective distribution matching, enabling real-time speed without eroding the memory while alleviating error accumulation over long sequences.

Taken together, WorldPlay achieves real-time, interactive video generation at 24 FPS (720p) while maintaining long-term geometric consistency under streaming user control. The model is built on a large-scale, curated dataset of 320K real and synthetic videos with a custom rendering and processing platform. As shown in Fig. 1, WorldPlay shows superior generation quality and remarkable generalization across diverse scenes including first- and third-person real and stylized worlds, and supports applications ranging from 3D reconstruction and promptable events.

## 2 Related Work

Video Generation. Diffusion models (Ho et al., 2020; Lipman et al., 2023; Song et al., 2021) have emerged as the state-of-the-art approach in video generative modeling. (Chen et al., 2024b; Guo et al., 2024; Yang et al., 2024) adopt the latent diffusion model (LDM) (Rombach et al., 2022) to learn video distribution in the latent space, achieving efficient video generation. Recently, autoregressive video generation models (Chen et al., 2024a; Henschel et al., 2025; Kim et al., 2024) theoretically enable one to generate unlimited length videos, laying the foundation for world models. With the advancement of powerful architectures (Peebles & Xie, 2023) and sophisticated data pipelines, (Deepmind, 2025; Wan et al., 2025; Kuaishou, 2024; Minimax, 2024; Gao et al., 2025; Kong et al., 2024a), which are trained on web-scale datasets, have demonstrated emergent zero-shot capabilities to perceive, model, and manipulate the visual world (Wiedemer et al., 2025), making it feasible to simulate the physical world.

Table 1. Comparison with recent interactive world models. WorldPlay distinguishes itself as a general-domain model that simultaneously achieves long-horizon video generation, flexible action control, real-time interactivity, and long-term geometric consistency. 'Con.' and 'Dis.' represent continue and discrete action, respectively.

<table><tr><td></td><td>Yume (Mao et al., 2025b)</td><td>Matrix-Game 2.0 (He et al., 2025b)</td><td>GameGenX (Che et al., 2025)</td><td>GameCraft (Li et al., 2025a)</td><td>WorldMem (Xiao et al., 2026)</td><td>VMem (Li et al., 2025b)</td><td>WorldPlay</td></tr><tr><td>Resolution</td><td>544p</td><td>360p</td><td>720p</td><td>720p</td><td>360p</td><td>576p</td><td>720p</td></tr><tr><td>Action Space</td><td>Text</td><td>Dis.</td><td>Dis.</td><td>Con.</td><td>Dis.</td><td>Con.</td><td>Con. + Dis.</td></tr><tr><td>Real-time</td><td>√</td><td>√</td><td>✗</td><td>✗</td><td>✗</td><td>✗</td><td>√</td></tr><tr><td>Long-term Consistency</td><td>✗</td><td>✗</td><td>✗</td><td>✗</td><td>√</td><td>√</td><td>√</td></tr><tr><td>Long-Horizon</td><td>✗</td><td>√</td><td>√</td><td>√</td><td>✗</td><td>✗</td><td>√</td></tr><tr><td>Domain</td><td>General</td><td>General</td><td>General</td><td>General</td><td>Minecraft</td><td>Static Scene</td><td>General</td></tr></table>

Interactive and Consistent World Models. World models aim to predict future states based on current and past states. Studies such as (Alonso et al., 2024; Bar et al., 2025; Valevski et al., 2025; Yu et al., 2025c; Sun et al., 2025b; He et al., 2025a; Wang et al., 2024b; Miyato et al., 2024; Kong et al., 2024b; Li et al., 2025c; Bahmani et al., 2025; Sun et al., 2025a; Mao et al., 2025b;a; Xiang et al., 2025; Tang et al., 2025) adopt discrete, continuous action signals or text instructions to enable agents to navigate and interact with virtual environments. (Yesiltepe et al., 2026) proposes a training-free framework for instruction-controllable video generation. Subsequent works that aim to achieve geometric consistency can be categorized into two types: explicit 3D reconstruction and implicit conditioning. (Li et al., 2025b; Yu et al., 2025a; Ren et al., 2025; Cao et al., 2025; Yu et al., 2025; YU et al., 2025; Liu et al., 2026a) ensure spatial consistency by explicitly reconstructing 3D representations and rendering condition frames from these representations. However, they heavily rely on reconstruction quality, making it challenging to maintain long-term consistency. Recent work (HunyuanWorld, 2025) constructs 3D world models explicitly, without relying on video generation models. Although achieving promising 3D generation results, they cannot be performed in real-time. In contrast, (Xiao et al., 2026; Yu et al., 2025b) achieve implicit conditioning by leveraging field-of-view (FOV) to retrieve relevant context from historical frames. Concurrent work (Hong et al., 2025) achieves interactive generation with fixed-length consistency through context compression (Zhang et al., 2025c). However, developing a real-time world model with long-horizon geometric consistency remains unsolved.

Distillation. For video diffusion models, existing approaches typically employ distillation (Salimans & Ho, 2022; Geng et al., 2025; Frans et al., 2025; Li et al., 2026; Zhang et al., 2025a) to achieve few-step inference, achieving faster generation. (Sauer et al., 2024a;b; Kang et al., 2024; Lin et al., 2025a; 2024; 2025b) adopt adversarial training strategies to enable few-step inference, however, they often suffer from training instability and mode collapse. (Yin et al., 2024b;a; Lu et al., 2025; Shin et al., 2026) utilize Variational Score Distillation (Wang et al., 2023) to achieve outstanding few-step generation performance in various tasks. In addition, CausVid (Yin et al., 2025) proposes distilling a causal student model from a bidirectional teacher diffusion model to achieve real-time autoregressive generation. Furthermore, Self-Forcing (Huang et al., 2025c) mitigates exposure bias by refining the rollout strategy of CausVid. Our method proposes context forcing to preserve both the interactivity and geometric consistency while achieving real-time generation.

## 3 Method

Our goal is to construct a geometry-consistent and real-time interactive world model $N_{\theta}(x_{t}|O_{t-1}, A_{t-1}, a_{t}, c)$ parameterized by $\theta$, which can generate next chunk $x_{t}$ (a chunk is a few frames) based on past observations $O_{t-1} = \{x_{t-1}, ..., x_{0}\}$, action sequences $A_{t-1} = \{a_{t-1}, ..., a_{0}\}$, and current action $a_{t}$. Here, c is a text prompt or image that describes the world. For simplicity of notation, we omit A, a, c in following sections. We first introduce the relevant preliminaries in Sec. 3.1. In Sec. 3.2, we discuss the action representation for control. Sec. 3.3 describes our reconstituted context memory to ensure long-term geometric consistency, followed by Sec. 3.4 covering our context forcing, which mitigates exposure bias and enables few-step generation while maintaining long-term consistency. Finally, Sec. 3.5 details additional optimizations for real-time streaming generation. The pipeline is shown in Fig. 2.

### 3.1 Preliminaries

Full-sequence Video Diffusion Model. Current video diffusion models (Kong et al., 2024a; Wan et al., 2025) typically consist of a causal 3D VAE (Kingma & Welling, 2013) and a Diffusion Transformer (DiT) (Peebles & Xie, 2023), where each DiT block is composed of 3D self-attention, cross-attention, and feedforward network (FFN). The diffusion timestep is processed by positional embedding (PE) and a Multi-Layer Perceptron (MLP) to modulate the DiT blocks. The model is trained using flow matching (Lipman et al., 2023). Specifically, given a video latent $z_0$ encoded by the 3D VAE, a random noise $z_1 \sim \mathcal{N}(0, I)$, and a diffusion timestep $k \in [0, 1]$, an intermediate latent $z_k$ is obtained through linear interpolation. The model is trained to predict the velocity $v_k = z_0 - z_1$,

![](images/5a361d7e4648455d525cf94a7ae39d8bae3d86be3af2c054c95710e05324d572.webp)  
Figure 2. Method overview. Given a single image or text prompt to describe a world, WorldPlay performs a next chunk (16 video frames) prediction task to generate future videos conditioned on action from users. For the generation of each chunk, we dynamically reconstitute context memory from past chunks to enforce long-term temporal and geometric consistency.

![](images/d47f928f7ee5ad00c18be960cb684f689c1c01a602b2adf4974106a17551d5aa.webp)  
Figure 3. Detailed architecture of our autoregressive diffusion transformer. The discrete key is incorporated with time embedding, while the continuous camera pose is injected into causal self-attention through PRoPE (Li et al., 2025c).

$$
\mathcal {L} _ {\mathrm{FM}} (\theta) = \mathbb {E} _ {k, z _ {0}, z _ {1}} \left\| N _ {\theta} (z _ {k}, k) - v _ {k} \right\| ^ {2}.\tag{1}
$$

Chunk-wise Autoregressive Generation. However, the full-sequence video diffusion model is a non-causal architecture, which limits its ability for infinite-length interactive generation. Inspired by Diffusion Forcing (Chen et al., 2024a), we finetune it into a chunk-wise autoregressive video generation model. Specifically, for video latent $z_0 \in \mathbb{R}^{C \times T \times H \times W}$, we divide it into $\frac{T}{4}$ chunks $\{z_0^i \in \mathbb{R}^{C \times 4 \times H \times W} | i = 0, ..., \frac{T}{4} - 1\}$, and thus each chunk (4 latents) can be decoded into 16 frames. During training, we add different noise levels $k_i$ for each chunk and modify the full-sequence self-attention to block causal attention. The training loss is similar to Eq. 1.

### 3.2 Dual Action Representation for Control

Existing methods use keyboard and mouse inputs as action signals and inject the action control via MLP (Decart, 2024; Xiao et al., 2026) or attention blocks (He et al., 2025b; Yu et al., 2025b). This enables the model to learn physically plausible movements across scenes with diverse scales (e.g. very large and small scenes). However, they struggle to provide precise previous locations for spatial memory retrieval. In contrast, camera poses (rotation matrix and translation vector) provide accurate spatial locations that facilitate precise control and memory retrieval, but training only with camera poses faces challenges in training stability due to the scale variance in the training data. To address this, we propose a dual action representation that combines the best of both worlds as shown in Fig. 3. This design not only caches spatial locations for our memory module in Sec. 3.3, but also enables robust and precise control. Specifically, we employ PE and a zero-initialized MLP to encode discrete keys and incorporate it into the timestep embedding, which is then used to modulate the DiT blocks. For continuous camera pose, we leverage relative positional encoding, i.e., PRoPE (Li et al., 2025c), which offers greater generalizability than commonly used raymaps, to inject complete camera frustums into self-attention blocks. The original self-attention computation is as follows,

![](images/f294ed48059b2b0c3fe6425ca1d6cd7943f8c13eb09db7ebabb83d14892903a8.webp)  
(a) Full context (b) Absolute indices (c) Relative indices Figure 4. Memory mechanism comparisons. The red and blue blocks represent the memory and current chunk, respectively. The number in each block represents the temporal index in RoPE. For simplicity of illustration, each chunk only contains one frame.

$$
A t t n _ {1} = A t t n (R ^ {\top} \odot Q, R ^ {- 1} \odot K, V),\tag{2}
$$

where R represents the 3D rotary PE (RoPE) (Su et al., 2024) for video latents. To encode frustum relationships between cameras, we utilize an additional attention,

$$
\begin{array}{c} A t t n _ {2} = D ^ {p r o j} \odot A t t n ((D ^ {p r o j}) ^ {\top} \odot Q, \\ (D ^ {p r o j}) ^ {- 1} \odot K, (D ^ {p r o j}) ^ {- 1} \odot V), \end{array}\tag{3}
$$

here, $D^{proj} = \begin{bmatrix} K & 0 \\ 0 & 1 \end{bmatrix} T^{cw}$ is derived from the camera's intrinsic K and extrinsic parameters $T^{cw}$, as described in (Li et al., 2025c). The result of each self-attention block is $Attn_{1} + zero\_init(Attn_{2})$.

### 3.3 Reconstituted Context Memory for Consistency

Maintaining long-term geometric consistency requires recalling past frames, ensuring content remains unchanged when revisiting to a previous location. However, naively using all past frames as context (Fig. 4a) is computationally intractable and redundant for long sequences. To address this, we rebuild a memory context $C_t$ from past chunks $O_{t-1}$ for each new chunk $x_t$. Our approach advances beyond prior work (Xiao et al., 2026; Yu et al., 2025b; Chen et al., 2025) by combining both short-term temporal cues and long-range spatial references: 1) A temporal memory ( $C_t^T$ ) comprises $L$ most recent chunks $\{x_{t-L}, ..., x_{t-1}\}$ to ensure short-term motion smoothness. 2) A spatial memory ( $C_t^S$ ) samples from non-adjacent past frames to prevent geometric drift over long sequences, where $C_t^S \subseteq O_{t-1} - C_t^T$. This sampling is guided by geometric relevance scores that incorporate both FOV overlap and camera distance.

Once memory context is rebuilt, the challenge shifts to applying them to enforce consistency. Effectively using retrieved context requires overcoming a fundamental flaw in positional encodings. With standard RoPE (Fig.4b), the distance between the current chunk and past memory grows unbounded over time. This growing relative distance can eventually exceed the trained interpolation range in RoPE, causing extrapolation artifacts (Su et al., 2024). More critically, the growing perceived distance to these long-past spatial memory would weaken their influence on the current prediction. To resolve this, we propose Temporal Reframing (Fig.4c). We discard the absolute temporal indices, and dynamically re-assign new positional encodings to all context frames, establishing a fixed, small relative distance to the current, irrespective of their actual temporal gap. This operation effectively “pulls” important past frames closer in time, ensuring their sustained influence and enabling robust extrapolation for long-term consistency.

![](images/50d700f1be0d13067fd5e0ba086466be4118b0be1bef51f357e5401351e0e84f.webp)  
Figure 5. Context forcing is a novel distillation method that employs memory-augmented self-rollout and memory-augmented bidirectional video diffusion to preserve long-term consistency, enable real-time interaction, and mitigate error accumulation.

### 3.4 Context Forcing

Autoregressive models often suffer from error accumulation during long video generation, leading to degraded visual quality over time (Huang et al., 2025c; Yin et al., 2025). Moreover, the multi-step denoising of diffusion models is too slow for real-time interaction. Recent methods (Huang et al., 2025c; Yang et al., 2026; Liu et al., 2026b; Cui et al., 2026a) address these challenges by distilling a powerful bidirectional teacher diffusion model into a fast, few-step autoregressive student. These techniques force the student's output distribution $p_{\theta}(x_{0:t})$ to align with the teacher's, thereby improving generation quality by employing a distribution matching loss (Yin et al., 2024a):

$$
\nabla_ {\theta} \mathcal {L} _ {D M D} = \mathbb {E} _ {k} (\nabla_ {\theta} \mathrm{KL} (p _ {\theta} (x _ {0: t}) | | p _ {d a t a} (x _ {0: t}))),\tag{4}
$$

where the gradient of the reverse KL can be approximated by the score difference derived from teacher model.

However, these methods are incompatible with memory-aware models due to a critical distribution mismatch. Standard teacher diffusion models are trained on short clips and are inherently memory-less. Even if a teacher is augmented with memory, its bidirectional nature inevitably differs from the student's causal, autoregressive process. This means that without a meticulously designed memory context to mitigate this gap, the difference in memory context will make their conditional distributions $p(x|C)$ misaligned, which in turn causes distribution matching to fail.

Table 2. Quantitative comparisons. We compare against both methods without memory, i.e., CameraCtrl (He et al., 2025a), SEVA (Zhou et al., 2025), ViewCrafter (Yu et al., 2025), Matrix-Game-2.0 (He et al., 2025b), and GameCraft (Li et al., 2025a), and methods with memory, i.e., Gen3C (Ren et al., 2025), VMem (Li et al., 2025b). Our method achieves superior results, particularly in long-term settings, which more clearly demonstrate the long-term consistency.

<table><tr><td rowspan="2"></td><td rowspan="2">Real-time</td><td colspan="5">Short-term (61 frames)</td><td colspan="5">Long-term (≥ 250 frames)</td></tr><tr><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td> $R_{\text{dist}} \downarrow$ </td><td> $T_{\text{dist}} \downarrow$ </td><td>PSNR ↑</td><td>SSIM ↑</td><td>LPIPS ↓</td><td> $R_{\text{dist}} \downarrow$ </td><td> $T_{\text{dist}} \downarrow$ </td></tr><tr><td>CameraCtrl (He et al., 2025a)</td><td>✘</td><td>17.93</td><td>0.569</td><td>0.298</td><td>0.037</td><td>0.341</td><td>10.09</td><td>0.241</td><td>0.549</td><td>0.733</td><td>1.117</td></tr><tr><td>SEVA (Zhou et al., 2025)</td><td>✘</td><td>19.84</td><td>0.598</td><td>0.313</td><td>0.047</td><td>0.223</td><td>10.51</td><td>0.301</td><td>0.517</td><td>0.721</td><td>1.893</td></tr><tr><td>ViewCrafter (Yu et al., 2025)</td><td>✘</td><td>19.91</td><td>0.617</td><td>0.327</td><td>0.029</td><td>0.543</td><td>9.32</td><td>0.277</td><td>0.661</td><td>1.573</td><td>3.051</td></tr><tr><td>Gen3C (Ren et al., 2025)</td><td>✘</td><td>21.68</td><td>0.635</td><td>0.278</td><td>0.024</td><td>0.477</td><td>15.37</td><td>0.431</td><td>0.483</td><td>0.357</td><td>0.979</td></tr><tr><td>VMem (Wang et al., 2024b)</td><td>✘</td><td>19.97</td><td>0.587</td><td>0.316</td><td>0.048</td><td>0.219</td><td>12.77</td><td>0.335</td><td>0.542</td><td>0.748</td><td>1.547</td></tr><tr><td>Matrix-Game-2.0 (He et al., 2025b)</td><td>✓</td><td>17.26</td><td>0.505</td><td>0.383</td><td>0.287</td><td>0.843</td><td>9.57</td><td>0.205</td><td>0.631</td><td>2.125</td><td>2.742</td></tr><tr><td>GameCraft (Li et al., 2025a)</td><td>✘</td><td>21.05</td><td>0.639</td><td>0.341</td><td>0.151</td><td>0.617</td><td>10.09</td><td>0.287</td><td>0.614</td><td>2.497</td><td>3.291</td></tr><tr><td>Ours (w/o Context Forcing)</td><td>✘</td><td>21.27</td><td>0.669</td><td>0.261</td><td>0.033</td><td>0.157</td><td>16.27</td><td>0.425</td><td>0.495</td><td>0.611</td><td>0.991</td></tr><tr><td>Ours (full)</td><td>✓</td><td>21.92</td><td>0.702</td><td>0.247</td><td>0.031</td><td>0.121</td><td>18.94</td><td>0.585</td><td>0.371</td><td>0.332</td><td>0.797</td></tr></table>

We thus propose context forcing as shown in Fig. 5, which alleviates the memory context misalignment between teacher and student for distillation. For the student model, we self-rollout 4 chunks conditioned on the memory context $p_{\theta}(x_{j:j + 3}|x_{0:j - 1}) = \prod_{i = j}^{j + 3}p_{\theta}(x_i|C_i)$. To construct our teacher model $V_{\beta}$, we augment a standard bidirectional diffusion model with memory, and structure its context by masking $x_{j:j + 3}$ from student's memory context,

$$
p _ {d a t a} (x _ {j: j + 3} | x _ {0: j - 1}) = p _ {\beta} (x _ {j: j + 3} | C _ {j: j + 3} - x _ {j: j + 3}),\tag{5}
$$

where $C_{j:j+3}$ denotes all context memory chunks corresponding to student's self-rollout $x_{j:j+3}$. By aligning the memory context with the student model, we enforce the distributions represented by the teacher to be as close as possible to the student model, which enables more effectively distribution matching. Moreover, this avoids training $V_{\beta}$ on long videos and redundant context, facilitating the learning of long-term visual distribution. Additionally, we introduce a progressive distillation strategy that incrementally increases the number of self-rollout latents. This facilitates distillation across varying sequence lengths, thereby enhancing long-horizon video generation. Through context forcing, we preserve long-term consistency in real-time generation with 4-denoising steps, and mitigate error accumulation.

### 3.5 Streaming Generation with Real-Time Latency

We augment context forcing with a suite of optimizations to minimize latency, unlocking an interactive streaming experience at 24 FPS and 720p resolution on 8×H800 GPUs.

Mixed Parallelism Method for DiT and VAE. Unlike the conventional parallelism method that replicates the entire model or adapting sequence parallelism on the temporal dimension, our parallelism method combines sequence parallelism (Li et al., 2023) and attention parallelism, which partitions the tokens of each chunk across devices. This design ensures that the computational workload is distributed evenly, substantially reducing per-chunk inference time while maintaining generation quality.

Streaming Deployment and Progressive Decoding. To minimize time-to-first-frame and enable seamless interaction, we adopt a streaming deployment architecture using NVIDIA Triton Inference Framework and implement a progressive VAE decoding strategy that decodes and streams frames in smaller batches, allowing users to observe generated content while subsequent frames are still being processed. This streaming pipeline ensures smooth, low-latency interaction even under varying computational loads.

Quantization and Efficient Attention. Furthermore, we employ a comprehensive suite of quantization strategies. Specifically, we adopt Sage Attention (Zhang et al., 2025b), float quantization, and matrix multiplication quantization to improve the inference performance. Additionally, we use KV-cache mechanisms for attention modules to eliminate redundant computations during autoregressive generation.

## 4 Experiments

Implementation Details. WorldPlay is trained on a comprehensive dataset comprising approximately 320K high-quality video samples derived from both real-world footage and synthetic environments. Details regarding the dataset processing pipeline and the training/inference are provided in Appendix B and Appendix A, respectively.

Evaluation Protocol. Our test set comprises 600 cases sourced from DL3DV, game videos, and AI-generated images spanning a range of styles. For the short-term setting, we utilize the camera trajectories from the test videos as the input pose. The generated frames are directly compared against the ground truth to assess visual quality and action precision. For the long-term setting, we test the long-horizon generation ability and long-term consistency using various custom cycle camera trajectories designed to enforce revisiting. Each model generates frames along a customize trajectory and then returns along the same path, metrics are evaluated on the return path by comparing the generated frame to the corresponding frame generated during the initial pass. We employ LPIPS, PSNR, and SSIM to measure visual quality and $R_{dist}$ and $T_{dist}$ to quantify action precision.

![](images/8091c52da6b78a0619d1143215384b492757c07af875dc5685b8f9527b26cdbd.webp)  
Figure 6. Qualitative comparisons with existing methods. WorldPlay achieves the state-of-the-art long-term consistency (shown in red boxes) and visual quality across diverse scenes, including both first- and third-person real and stylized worlds.

Specifically, we use the ground truth poses as the input for each model to generate videos. Then, we utilize ViPE to estimate the camera pose of the generated videos. Following the previous works (He et al., 2025a; Yu et al., 2025), we compute the relative poses of the ground truth and generated camera poses by setting the extrinsic matrix of first frame as an identity matrix and normalize the translation scale using the furthest frame. The rotation distance $R_{dis}$ is calculated by comparing the predicted rotation matrices $R_{gen}$ and ground truth rotation matrices $R_{gt}$:

$$
R _ {\mathrm{dis}} = \arccos \left(\frac {\operatorname{tr} (\mathbf {R} _ {\text {gen}} \mathbf {R} _ {\mathrm{gt}} ^ {\top}) - 1}{2}\right),\tag{6}
$$

where $\operatorname{tr}(\cdot)$ denotes the trace of the matrix. The translation distance $T_{dis}$ is computed between the predicted $t_{gen}$ and ground truth translation vectors $t_{gt}$:

$$
T _ {\mathrm{dis}} = \left\| \mathbf {t} _ {\mathrm{gt}} - \mathbf {t} _ {\mathrm{gen}} \right\| _ {2} ^ {2}.\tag{7}
$$

Baselines. We conduct comprehensive comparisons against various baselines, which mainly fall into two categories: 1) Action-controlled diffusion models without memory: CameraCtrl (He et al., 2025a), SEVA (Zhou et al., 2025), ViewCrafter (Yu et al., 2025), Matrix-Game 2.0 (He et al., 2025b) and GameCraft (Li et al., 2025a); 2) Action-controlled diffusion models with memory: Gen3C (Ren et al., 2025) and VMem (Li et al., 2025b). More evaluation results can be found in Appendix.

### 4.1 Main Result

Quantitative Results. As shown in Table 2, in the short-term regime, our approach achieves superior visual fidelity and maintains competitive control accuracy. Although methods leveraging explicit 3D representations (i.e.ViewCrafter (Yu et al., 2025), Gen3C (Ren et al., 2025)) realize more accurate rotation, they suffer from issues such as the inaccurate depth estimation and inconsistent scale when performing translations. For more challenging long-term scenarios, where action accuracy generally degrades, our method remains more stable and achieves the best performance. Regarding long-term geometric consistency, Matrix-Game-2.0 (He et al., 2025b) and GameCraft (Li et al., 2025a) exhibit poor performance due to the lack of memory mechanism. Although VMem (Li et al., 2025b) and Gen3C (Ren et al., 2025) employ explicit 3D cache to maintain consistency, they are constrained by depth accuracy and alignment, making it difficult to achieve robust long-term consistency. Benefiting from Reconstituted Context Memory, we achieve improved long-term consistency. Moreover, through context forcing, we further prevent error accumulation, resulting in better visual quality and action accuracy. To rigorously evaluate the long-horizon 3D structural consistency of our model, we incorporate a more advanced metric, MEt3R (Asim et al., 2025), which explicitly models the multi-view correspondence by leveraging pre-trained 3D geometric priors (e.g., DUSt3R (Wang et al., 2024a)). We evaluate the generated long-horizon videos by pairing frames from the initial trajectory with the corresponding frames in the revisiting trajectory, which are then fed into the MEt3R model to quantify their 3D structural alignment. As shown in Table. 3, it clearly demonstrates the superiority of our approach in maintaining precise 3D consistency.

Table 3. Quantitative Comparison of 3D Structural Consistency using MEt3R (Asim et al., 2025).

<table><tr><td>Method</td><td>MEt3R Score (↓)</td></tr><tr><td>Gen3C (Ren et al., 2025)</td><td>0.187</td></tr><tr><td>Matrix-Game-2.0 (He et al., 2025b)</td><td>0.367</td></tr><tr><td>GameCraft (Li et al., 2025a)</td><td>0.305</td></tr><tr><td>Ours (full)</td><td>0.133</td></tr></table>

Table 4. Quantitative evaluation of inference acceleration strategies. "P" and "Q" denote Parallelism and Quantization, respectively.

<table><tr><td>DiT P&amp;Q</td><td>VAE P&amp;Q</td><td>Streaming Decoding</td><td>FPS</td><td>Improvement</td></tr><tr><td></td><td></td><td></td><td>2.80</td><td>—</td></tr><tr><td>√</td><td></td><td></td><td>3.80</td><td>1.35×</td></tr><tr><td>√</td><td>√</td><td></td><td>16.0</td><td>5.71×</td></tr><tr><td>√</td><td>√</td><td>√</td><td>24.0</td><td>8.57×</td></tr></table>

To further validate the efficiency of our optimization strategies proposed in Sec. 3.5, we conduct experiments on inference speed as detailed in Table 4, demonstrating that the tailored parallelization and quantization applied to DiT and VAE significantly boost the inference throughput of our model. Crucially, WorldPlay concurrently achieves the requisite real-time interactivity for immersive simulation.

Qualitative Results. We provide qualitative comparisons with baselines in Fig. 6. The explicit 3D cache used in Gen3C (Ren et al., 2025) is highly sensitive to the quality of intermediate output and limited by the accuracy of depth estimation. Conversely, our reconstituted context memory guarantees long-term consistency with more robust implicit prior, achieving superior generalizability. Matrix-Game-2.0 (He et al., 2025b) and GameCraft (Li et al., 2025a) fail to support free exploration due to the lack of memory. Furthermore, they do not generalize well to third-person scenarios, making it difficult to control agents and limiting their applicability. In contrast, WorldPlay successfully extends its efficacy to these scenarios and maintains high visual fidelity and long-term geometric consistency.

Table 5. Ablation for action representation.

<table><tr><td>Action</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td> $R_{\text{dist}}$  ↓</td><td> $T_{\text{dist}}$  ↓</td></tr><tr><td>Discrete</td><td>21.47</td><td>0.661</td><td>0.248</td><td>0.103</td><td>0.615</td></tr><tr><td>Continuous</td><td>21.93</td><td>0.665</td><td>0.231</td><td>0.038</td><td>0.287</td></tr><tr><td>Full</td><td>22.09</td><td>0.687</td><td>0.219</td><td>0.028</td><td>0.113</td></tr></table>

Table 6. Ablation for positional encoding design in memory. The results are evaluated on the long-term test data.

<table><tr><td></td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td> $R_{\text{dist}}$  ↓</td><td> $T_{\text{dist}}$  ↓</td></tr><tr><td>RoPE</td><td>14.03</td><td>0.358</td><td>0.534</td><td>0.805</td><td>1.341</td></tr><tr><td>Reframed RoPE</td><td>16.27</td><td>0.425</td><td>0.495</td><td>0.611</td><td>0.991</td></tr></table>

### 4.2 Ablation

Action Representation. Table 5 validates the effectiveness of the proposed dual-action representation. When using only discrete keys as action signals, the model struggles to achieve fine-grained control, such as the distance of movement or the degree of rotation, resulting in poor performance on $R_{dist}$ and $T_{dist}$ metrics. Using continuous camera poses yields better results but converges more difficult due to scale variance. By employing the dual-action representation, we achieve the best overall control performance.

RoPE Design. Table. 6 presents the quantitative results of different RoPE designs within the memory mechanism as detailed in Sec. 3.3, showing that reframed rope outperforms naive counterparts, especially on visual metrics. As illustrated in the upper part of Fig. 7, RoPE is more prone to error accumulation. It also increases the distance between memory and predicted chunk due to absolute temporal indices, resulting in weaker geometric consistency, as shown in the lower part of Fig. 7.

Context Forcing. To verify the importance of memory alignment, we train the teacher model following (Yu et al., 2025b), where the memory is selected at latent level rather than at chunk level. Although this may reduce the number of memory context in the teacher model, it also introduce misaligned context between the teacher and student model, leading to collapsed results as shown in Fig. 8a. Moreover, utilizing a memory-less bidirectional model as the teacher induces a distribution mismatch, which hinders long-horizon video generation and significantly compromises long-term consistency, as illustrated in Fig. 8b. Additionally, for the past chunks $x_{0:j-1}$, we attempt to self-rollout historical chunks as context following (Yang et al., 2026). However, this may cause the bidirectional diffusion model to provide inaccurate score estimation, as it is trained using clean chunks as memory. Consequently, this discrepancy introduces artifacts as illustrated in Fig. 8c. We obtain historical chunks by sampling from real videos, which yields superior results as shown in Fig. 8d.

![](images/80ab563634aa77671cd9ed003397972d397a2e5207e2e730af45db4303b78cd9.webp)  
Figure 7. RoPE design comparisons. Upper: Our reframed RoPE avoids exceeding the positional range in standard RoPE, alleviating error accumulation. Bottom: By maintaining a small relative distance to long-range spatial memory, it achieves better long-term consistency.

![](images/7a4fec978b7b7b21168b6eae304dc1c53ae4e0c98ebc44f673c14fd7a901a0b2.webp)  
Figure 8. Ablation for context forcing. a) When the teacher and student have misaligned context, it leads to distillation failure, resulting in collapsed outputs. b) Leveraging memory-less teacher introduces a distribution mismatching. c) Self-rollout historical context can introduce artifacts. Zoom in for details.

### 4.3 Application

3D Reconstruction. Benefiting from the long-term geometric consistency, we can integrate a feed-forward 3D reconstruction model (Liu et al., 2025) to produce high-quality point clouds from the generated videos, as presented in Fig. 1 (d) and Fig. 9.

Promptable Event. Beyond navigation control, WorldPlay supports text-based interaction to trigger dynamic world events (i.e., environmental transitions and object appearances). As shown in Fig. 10 and Fig. 1 (e), users can prompt at any time to responsively alter the ongoing stream.

![](images/934264c6c9f04c5d39a74a484005498d1d433014bb52699916ff2df41447b9fa.webp)  
Figure 9. 3D reconstruction results. We first utilize our model to autoregressively generate videos. The videos are then processed by a 3D reconstruction model to produce the final point clouds.

![](images/2214831eca3f8bb2ed5fc7f4ab8b424de487bc3f37f9b1f94a9a3c555b3f12bb.webp)  
Figure 10. Promptable event. Our method supports text-based manipulation during streaming.

## 5 Conclusion

WorldPlay is a powerful world model with real-time interaction and long-term geometric consistency. It empowers users to customize unique worlds from a single image or text prompt. While focused on navigation control, its architecture has shown potential for richer interaction like dynamic, text-triggered events. By providing a systematic framework for control, memory, and distillation, WorldPlay marks a critical step toward creating consistent and interactive virtual worlds.

Limitations. While WorldPlay demonstrates strong performance, several avenues remain open for exploration and improvement. First, our model can generating videos of approximately 30 seconds, efficiently scaling this framework to longer durations, such as minutes or hours (Cui et al., 2026a;b), remains a significant challenge. Second, although distillation is utilized to mitigate error accumulation, fundamentally averting this phenomenon during the training of autoregressive diffusion models remains a critical open challenge. Moreover, expanding the action types to a broader set with multi-agent interaction and complex physical dynamics is another promising direction. Finally, retrieval mechanisms based on the FOV may fail to accurately identify memory context when faced with significant occlusions (Yu et al., 2025b).

## Acknowledgement

This work was supported by the Hong Kong Research Grants Council under the Areas of Excellence scheme grant AoE/E-601/22-R and NSFC/RGC Collaborative Research Scheme grant CRS\_HKUST603/22.

## Impact Statement

This paper presents work whose goal is to advance the field of Machine Learning. There are many potential societal consequences of our work, none which we feel must be specifically highlighted here.

## References

Alonso, E., Jelley, A., Micheli, V., Kanervisto, A., Storkey, A. J., Pearce, T., and Fleuret, F. Diffusion for world modeling: Visual details matter in Atari. In Advances in Neural Information Processing Systems, volume 37, pp. 58757–58791, 2024. 3

Asim, M., Wewer, C., Wimmer, T., Schiele, B., and Lenssen, J. E. MEt3R: Measuring multi-view consistency in generated images. In CVPR, pp. 6034–6044, 2025. 8

Bahmani, S., Skorokhodov, I., Qian, G., Siarohin, A., Menapace, W., Tagliasacchi, A., Lindell, D. B., and Tulyakov, S. AC3D: Analyzing and improving 3D camera control in video diffusion transformers. In CVPR, pp. 22875–22889, 2025. 3

Bar, A., Zhou, G., Tran, D., Darrell, T., and LeCun, Y. Navigation world models. In CVPR, pp. 15791–15801, 2025. 3

Cao, C., Zhou, J., Li, S., Liang, J., Yu, C., Wang, F., Xue, X., and Fu, Y. Uni3C: Unifying precisely 3D-enhanced camera and human motion controls for video generation. In ACM SIGGRAPH Asia, 2025. 3

Che, H., He, X., Liu, Q., Jin, C., and Chen, H. GameGen-X: Interactive open-world game video generation. In ICLR, 2025. 3

Chen, B., Martí Monsó, D., Du, Y., Simchowitz, M., Tedrake, R., and Sitzmann, V. Diffusion Forcing: Next-token prediction meets full-sequence diffusion. In Advances in Neural Information Processing Systems, volume 37, pp. 24081–24125, 2024a. 2, 4

Chen, H., Zhang, Y., Cun, X., Xia, M., Wang, X., Weng, C., and Shan, Y. VideoCrafter2: Overcoming data limitations for high-quality video diffusion models. In CVPR, pp. 7310–7320, 2024b. 2

Chen, T., Hu, X., Ding, Z., and Jin, C. Learning world models for interactive video generation. In Advances in

Neural Information Processing Systems, volume 38, pp. 154456–154483, 2025. 2, 5

Cui, J., Wu, J., Li, M., Yang, T., Li, X., Wang, R., Bai, A., Ban, Y., and Hsieh, C.-J. Self-Forcing++: Towards minute-scale high-quality video generation. In ICLR, 2026a. 5, 9

Cui, J., Wu, J., Li, M., Yang, T., Li, X., Wang, R., Bai, A., Ban, Y., and Hsieh, C.-J. LoL: Longer than longer, scaling video generation to hour. arXiv preprint arXiv:2601.16914, 2026b. 9

Decart, E. Oasis: A universe in a transformer. https://oasis-model.github.io/, 2024. 2, 4

Deepmind, G. Veo3 video model, 2025. https://deep mind.google/models/veo/.3

Duan, H., Yu, H.-X., Chen, S., Fei-Fei, L., and Wu, J. World-Score: A unified evaluation benchmark for world generation. In ICCV, pp. 27713–27724, 2025. 22

Frans, K., Hafner, D., Levine, S., and Abbeel, P. One step diffusion via shortcut models. In ICLR, 2025. 3

Gao, Y., Guo, H., Hoang, T., Huang, W., Jiang, L., Kong, F., Li, H., Li, J., Li, L., Li, X., et al. Seedance 1.0: Exploring the boundaries of video generation models. arXiv preprint arXiv:2506.09113, 2025. 3

Geng, Z., Deng, M., Bai, X., Kolter, Z., and He, K. Mean flows for one-step generative modeling. In Advances in Neural Information Processing Systems, volume 38, pp. 75460–75482, 2025. 3

Guo, Y., Yang, C., Rao, A., Liang, Z., Wang, Y., Qiao, Y., Agrawala, M., Lin, D., and Dai, B. AnimateDiff: Animate your personalized text-to-image diffusion models without specific tuning. In ICLR, 2024. 2

He, H., Xu, Y., Guo, Y., Wetzstein, G., Dai, B., Li, H., and Yang, C. CameraCtrl: Enabling camera control for text-to-video generation. In ICLR, 2025a. 3, 6, 7

He, X., Peng, C., Liu, Z., Wang, B., Zhang, Y., Cui, Q., Kang, F., Jiang, B., An, M., Ren, Y., et al. Matrix-Game 2.0: An open-source, real-time, and streaming interactive world model. arXiv preprint arXiv:2508.13009, 2025b.2, 3, 4, 6, 7, 8

Henschel, R., Khachatryan, L., Poghosyan, H., Hayrapetyan, D., Tadevosyan, V., Wang, Z., Navasardyan, S., and Shi, H. StreamingT2V: Consistent, dynamic, and extendable long video generation from text. In CVPR, pp. 2568–2577, 2025. 2

Ho, J., Jain, A., and Abbeel, P. Denoising diffusion probabilistic models. In Advances in Neural Information Processing Systems, volume 33, pp. 6840–6851, 2020. 2

Hong, Y., Mei, Y., Ge, C., Xu, Y., Zhou, Y., Bi, S., Hold-Geoffroy, Y., Roberts, M., Fisher, M., Shechtman, E., et al. RELIC: Interactive video world model with long-horizon memory. arXiv preprint arXiv:2512.04040, 2025.3

Huang, J., Zhou, Q., Rabeti, H., Korovko, A., Ling, H., Ren, X., Shen, T., Gao, J., Slepichev, D., Lin, C.-H., et al. VIPE: Video pose engine for 3D geometric perception. arXiv preprint arXiv:2508.10934, 2025a. 16

Huang, T., Zheng, W., Wang, T., Liu, Y., Wang, Z., Wu, J., Jiang, J., Li, H., Lau, R., Zuo, W., et al. Voyager: Long-range and world-consistent video diffusion for explorable 3D scene generation. ACM TOG, 44(6):1–15, 2025b. 22

Huang, X., Li, Z., He, G., Zhou, M., and Shechtman, E. Self Forcing: Bridging the train-test gap in autoregressive video diffusion. In Advances in Neural Information Processing Systems, volume 38, pp. 167283–167308, 2025c. 2, 3, 5, 15

Huang, Z., He, Y., Yu, J., Zhang, F., Si, C., Jiang, Y., Zhang, Y., Wu, T., Jin, Q., Chanpaisit, N., et al. VBench: Comprehensive benchmark suite for video generative models. In CVPR, pp. 21807–21818, 2024. 22

HunyuanWorld, T. HunyuanWorld 1.0: Generating immersive, explorable, and interactive 3D worlds from words or pixels. arXiv preprint arXiv:2507.21809, 2025. 3

Kang, M., Zhang, R., Barnes, C., Paris, S., Kwak, S., Park, J., Shechtman, E., Zhu, J.-Y., and Park, T. Distilling diffusion models into conditional gans. In ECCV, pp. 428–447. Springer, 2024. 3

Kim, J., Kang, J., Choi, J., and Han, B. FIFO-Diffusion: Generating infinite videos from text without training. In Advances in Neural Information Processing Systems, volume 37, pp. 89834–89868, 2024. 2

Kingma, D. P. and Welling, M. Auto-encoding variational bayes. arXiv preprint arXiv:1312.6114, 2013. 4

Kong, W., Tian, Q., Zhang, Z., Min, R., Dai, Z., Zhou, J., Xiong, J., Li, X., Wu, B., Zhang, J., et al. Hunyuan Video: A systematic framework for large video generative models. arXiv preprint arXiv:2412.03603, 2024a. 3, 15

Kong, X., Liu, S., Lyu, X., Taher, M., Qi, X., and Davison, A. J. EscherNet: A generative model for scalable view synthesis. In CVPR, pp. 9503–9513, 2024b. 3

Kuaishou. Kling video model, 2024. https://klinga.i.com/global/.3

Li, J., Tang, J., Xu, Z., Wu, L., Zhou, Y., Shao, S., Yu, T., Cao, Z., and Lu, Q. Hunyuan-GameCraft: High-dynamic interactive game video generation with hybrid history condition. arXiv preprint arXiv:2506.17201, 2025a. 3, 6, 7, 8

Li, R., Torr, P., Vedaldi, A., and Jakab, T. VMem: Consistent interactive video scene generation with surfel-indexed view memory. In ICCV, 2025b. 2, 3, 6, 7, 8

Li, R., Yi, B., Liu, J., Gao, H., Ma, Y., and Kanazawa, A. Cameras as relative positional encoding. In Advances in Neural Information Processing Systems, volume 38, pp. 15984–16009, 2025c. 3, 4, 5

Li, S., Xue, F., Baranwal, C., Li, Y., and You, Y. Sequence parallelism: Long sequence training from system perspective. In Rogers, A., Boyd-Graber, J., and Okazaki, N. (eds.), Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 2391–2404, Toronto, Canada, July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.acl-long.134. URL https://aclanthology.org/2023.acl-long.134/.6

Li, X., Wang, T., Gu, Z., Zhang, S., Guo, C., and Cao, L. FlashWorld: High-quality 3D scene generation within seconds. In ICLR, 2026. 3

Li, Z., Li, C., Mao, X., Lin, S., Li, M., Zhao, S., Xu, Z., Li, X., Feng, Y., Sun, J., et al. Sekai: A video dataset towards world exploration. In Advances in Neural Information Processing Systems, volume 38, 2025d. 16

Lin, S., Wang, A., and Yang, X. SDXL-Lightning: Progressive adversarial diffusion distillation. arXiv preprint arXiv:2402.13929, 2024. 3

Lin, S., Xia, X., Ren, Y., Yang, C., Xiao, X., and Jiang, L. Diffusion adversarial post-training for one-step video generation. In ICML, 2025a. 3

Lin, S., Yang, C., He, H., Jiang, J., Ren, Y., Xia, X., Zhao, Y., Xiao, X., and Jiang, L. Autoregressive adversarial post-training for real-time interactive video generation. In Advances in Neural Information Processing Systems, volume 38, pp. 41061–41086, 2025b. 3

Ling, L., Sheng, Y., Tu, Z., Zhao, W., Xin, C., Wan, K., Yu, L., Guo, Q., Yu, Z., Lu, Y., et al. DL3DV-10K: A large-scale scene dataset for deep learning-based 3D vision. In CVPR, pp. 22160–22169, 2024. 16

Lipman, Y., Chen, R. T., Ben-Hamu, H., Nickel, M., and Le, M. Flow matching for generative modeling. In ICLR, 2023. 2, 4

Liu, F., Sun, W., Wang, H., Wang, Y., Sun, H., Ye, J., Zhang, J., and Duan, Y. ReconX: Reconstruct any scene from sparse views with video diffusion model. IEEE Transactions on Image Processing, 2026a. 3

Liu, K., Hu, W., Xu, J., Shan, Y., and Lu, S. Rolling Forcing: Autoregressive long video diffusion in real time. In ICLR, 2026b. 5, 15

Liu, Y., Min, Z., Wang, Z., Wu, J., Wang, T., Yuan, Y., Luo, Y., and Guo, C. WorldMirror: Universal 3D world reconstruction with any-prior prompting. arXiv preprint arXiv:2510.10726, 2025. 9

Lu, Y., Ren, Y., Xia, X., Lin, S., Wang, X., Xiao, X., Ma, A. J., Xie, X., and Lai, J.-H. Adversarial distribution matching for diffusion distillation towards efficient image and video synthesis. In ICCV, pp. 16818–16829, 2025. 3

Mao, X., Li, Z., Li, C., Xu, X., Ying, K., He, T., Pang, J., Qiao, Y., and Zhang, K. YUME-1.5: A text-controlled interactive world generation model. arXiv preprint arXiv:2512.22096, 2025a. 3

Mao, X., Lin, S., Li, Z., Li, C., Peng, W., He, T., Pang, J., Chi, M., Qiao, Y., and Zhang, K. YUME: An interactive world generation model. arXiv preprint arXiv:2507.17744, 2025b. 3

Minimax. Hailuo video model, 2024. https://hailuo.ai.video.3

Miyato, T., Jaeger, B., Welling, M., and Geiger, A. GTA: A geometry-aware attention mechanism for multi-view transformers. In ICLR, 2024. 3

Parker-Holder, J., Ball, P., Bruce, J., Dasagi, V., Holsheimer, K., Kaplanis, C., Moufarek, A., Scully, G., et al. Genie 2: A large-scale foundation world model. 2024. URL https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/.2

Peebles, W. and Xie, S. Scalable diffusion models with transformers. In ICCV, pp. 4195–4205, 2023. 3, 4

Redmon, J., Divvala, S., Girshick, R., and Farhadi, A. You only look once: Unified, real-time object detection. In CVPR, pp. 779–788, 2016. 16

Ren, X., Shen, T., Huang, J., Ling, H., Lu, Y., Nimier-David, M., Müller, T., Keller, A., Fidler, S., and Gao, J. Gen3C: 3D-informed world-consistent video generation with precise camera control. In CVPR, pp. 6121–6132, 2025. 2, 3, 6, 7, 8

Rombach, R., Blattmann, A., Lorenz, D., Esser, P., and Ommer, B. High-resolution image synthesis with latent diffusion models. In CVPR, pp. 10684–10695, 2022. 2

Runway. Introducing GEN-3 alpha: A new frontier for video generation. 2024. URL https://runwayml.com/research/introducing-gen-3-alpha.22

Salimans, T. and Ho, J. Progressive distillation for fast sampling of diffusion models. In ICLR, 2022. 3

Sauer, A., Boesel, F., Dockhorn, T., Blattmann, A., Esser, P., and Rombach, R. Fast high-resolution image synthesis with latent adversarial diffusion distillation. In ACM SIGGRAPH Asia, pp. 1–11, 2024a. 3

Sauer, A., Lorenz, D., Blattmann, A., and Rombach, R. Adversarial diffusion distillation. In ECCV, pp. 87–103. Springer, 2024b. 3

Shin, J., Li, Z., Zhang, R., Zhu, J.-Y., Park, J., Shechtman, E., and Huang, X. MotionStream: Real-time video generation with interactive motion controls. In ICLR, 2026. 3

Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S., and Poole, B. Score-based generative modeling through stochastic differential equations. In ICLR, 2021. 2

Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., and Liu, Y. RoFormer: Enhanced transformer with rotary position embedding. Neurocomputing, 568, 2024. 2, 5

Sun, W., Chen, S., Liu, F., Chen, Z., Duan, Y., Zhang, J., and Wang, Y. DimensionX: Create any 3D and 4D scenes from a single image with controllable video diffusion. In ICCV, 2025a. 3

Sun, W., Wei, F., Zhao, J., Chen, X., Chen, Z., Zhang, H., Zhang, J., and Lu, Y. From virtual games to real-world play. arXiv preprint arXiv:2506.18901, 2025b. 3

Tang, J., Liu, J., Li, J., Wu, L., Yang, H., Zhao, P., Gong, S., Yuan, X., Shao, S., and Lu, Q. Hunyuan-GameCraft-2: Instruction-following interactive game world model. arXiv preprint arXiv:2511.23429, 2025. 3

Valevski, D., Leviathan, Y., Arar, M., and Fruchter, S. Diffusion models are real-time game engines. In ICLR, 2025. 3

Wan, T., Wang, A., Ai, B., Wen, B., Mao, C., Xie, C.-W., Chen, D., Yu, F., Zhao, H., Yang, J., et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025. 3, 15

Wang, S., Leroy, V., Cabon, Y., Chidlovskii, B., and Revaud, J. DUSt3R: Geometric 3D vision made easy. In CVPR, pp. 20697–20709, 2024a. 8

Wang, Z., Lu, C., Wang, Y., Bao, F., Li, C., Su, H., and Zhu, J. ProlificDreamer: High-fidelity and diverse text-to-3D generation with variational score distillation. In Advances in Neural Information Processing Systems, volume 36, pp. 8406–8441, 2023. 3

Wang, Z., Yuan, Z., Wang, X., Li, Y., Chen, T., Xia, M., Luo, P., and Shan, Y. MotionCtrl: A unified and flexible motion controller for video generation. In ACM SIGGRAPH, pp. 1–11, 2024b. 3, 6

Wiedemer, T., Li, Y., Vicol, P., Gu, S. S., Matarese, N., Swersky, K., Kim, B., Jaini, P., and Geirhos, R. Video models are zero-shot learners and reasoners. arXiv preprint arXiv:2509.20328, 2025. 3

Wu, J. Z., Zhang, Y., Turki, H., Ren, X., Gao, J., Shou, M. Z., Fidler, S., Gojcic, Z., and Ling, H. Difix3D+: Improving 3D reconstructions with single-step diffusion models. In CVPR, pp. 26024–26035, 2025. 16

Xiang, J., Gu, Y., Liu, Z., Feng, Z., Gao, Q., Hu, Y., Huang, B., Liu, G., Yang, Y., Zhou, K., et al. PAN: A world model for general, interactable, and long-horizon world simulation. arXiv preprint arXiv:2511.09057, 2025. 3

Xiao, G., Tian, Y., Chen, B., Han, S., and Lewis, M. Efficient streaming language models with attention sinks. In ICLR, 2024. 15

Xiao, Z., Lan, Y., Zhou, Y., Ouyang, W., Yang, S., Zeng, Y., and Pan, X. WorldMem: Long-term consistent world simulation with memory. In Advances in Neural Information Processing Systems, volume 38, pp. 49632–49652, 2026. 2, 3, 4, 5

Xu, J., Zou, X., Huang, K., Chen, Y., Liu, B., Cheng, M., Shi, X., and Huang, J. EasyAnimate: A high-performance long video generation method based on transformer architecture. In ACM MM, 2025. 22

Yang, S., Huang, W., Chu, R., Xiao, Y., Zhao, Y., Wang, X., Li, M., Xie, E., Chen, Y., Lu, Y., et al. LongLive: Real-time interactive long video generation. In ICLR, 2026. 5, 9, 15, 22

Yang, Z., Teng, J., Zheng, W., Ding, M., Huang, S., Xu, J., Yang, Y., Hong, W., Zhang, X., Feng, G., et al. CogVideoX: Text-to-video diffusion models with an expert transformer. In ICLR, 2024. 2, 22

Yesiltepe, H., Meral, T. H. S., Akan, A. K., Oktay, K., and Yanardag, P. Infinity-RoPE: Action-controllable infinite video generation emerges from autoregressive self-rollout. In CVPR, 2026. 3

Yin, T., Gharbi, M., Park, T., Zhang, R., Shechtman, E., Durand, F., and Freeman, B. Improved distribution matching distillation for fast image synthesis. In Advances in Neural Information Processing Systems, volume 37, pp. 47455–47487, 2024a. 2, 3, 5

Yin, T., Gharbi, M., Zhang, R., Shechtman, E., Durand, F., Freeman, W. T., and Park, T. One-step diffusion with distribution matching distillation. In CVPR, pp. 6613–6623, 2024b. 3

Yin, T., Zhang, Q., Zhang, R., Freeman, W. T., Durand, F., Shechtman, E., and Huang, X. From slow bidirectional to fast autoregressive video diffusion models. In CVPR, pp. 22963–22974, 2025. 3, 5

Yu, H.-X., Duan, H., Hur, J., Sargent, K., Rubinstein, M., Freeman, W. T., Cole, F., Sun, D., Snavely, N., Wu, J., et al. WonderJourney: Going from anywhere to everywhere. In CVPR, pp. 6658–6667, 2024. 22

Yu, H.-X., Duan, H., Herrmann, C., Freeman, W. T., and Wu, J. WonderWorld: Interactive 3D scene generation from a single image. In CVPR, pp. 5916–5926, 2025a. 3, 22

Yu, J., Bai, J., Qin, Y., Liu, Q., Wang, X., Wan, P., Zhang, D., and Liu, X. Context as Memory: Scene-consistent interactive long video generation with memory retrieval. In ACM SIGGRAPH Asia, 2025b. 2, 3, 4, 5, 8, 9

Yu, J., Qin, Y., Wang, X., Wan, P., Zhang, D., and Liu, X. GameFactory: Creating new games with generative interactive videos. In ICCV, 2025c. 3

YU, M., Hu, W., Xing, J., and Shan, Y. TrajectoryCrafter: Redirecting camera trajectory for monocular videos via diffusion models. In ICCV, 2025. 3

Yu, W., Xing, J., Yuan, L., Hu, W., Li, X., Huang, Z., Gao, X., Wong, T.-T., Shan, Y., and Tian, Y. ViewCrafter: Taming video diffusion models for high-fidelity novel view synthesis. IEEE Transactions on Pattern Analysis and Machine Intelligence, 2025. 3, 6, 7

Zhang, H., Chen, X., Wang, Y., Liu, X., Wang, Y., and Qiao, Y. AccVideo: Accelerating video diffusion model with synthetic dataset. arXiv preprint arXiv:2503.19462, 2025a. 3

Zhang, J., Wei, J., Zhang, P., Zhu, J., and Chen, J. SageAttention: Accurate 8-bit attention for plug-and-play inference acceleration. In ICLR, 2025b. 6

Zhang, L., Cai, S., Li, M., Wetzstein, G., and Agrawala, M. Frame context packing and drift prevention in next-frame-prediction video diffusion models. In Advances in Neural Information Processing Systems, volume 38, pp. 30546–30566, 2025c. 3

Zhou, J., Gao, H., Voleti, V., Vasishta, A., Yao, C.-H., Boss, M., Torr, P., Rupprecht, C., and Jampani, V. Stable Virtual Camera: Generative view synthesis with diffusion models. In ICCV, pp. 12405–12414, 2025. 6, 7

Zhou, Y., Wang, Q., Cai, Y., and Yang, H. Allegro: Open the black box of commercial-level video generation model. arXiv preprint arXiv:2410.15458, 2024. 22

## A Training and Inference Details

We adopt the pretrained DiT-based video diffusion models (Wan et al., 2025; Kong et al., 2024a) as the backbone. For the chunk-wise autoregressive diffusion transformer, we group 4 latents into a chunk. For the memory context, we set the temporal memory length to 3 chunks and the spatial memory length to 1 chunk. Moreover, inspired by (Yang et al., 2026; Liu et al., 2026b; Xiao et al., 2024), we observe that preserving the first chunk as attention sink enhances long-term consistency and further mitigates error accumulation. For the bidirectional teacher model $V_{\beta}$, we also adopt the dual-action representation and construct the memory context as described in Sec. 3.4. The training consists of three stages.

Stage One: Action Control. In the first stage, we focus on injecting action control into the pretrained model. We employ the dual action representation to the pretrained model and train the bidirectional action model for 30K iterations. Then, we replace the 3D self-attention with block causal attention and train for an additional 30K iterations as our AR action model. We find that this enables the AR action model to converge more easily. In this stage, the model is trained on 61 frames (4 chunks) using the Adam optimizer with a learning rate of $1e - 5$ and a batch size of 64.

Stage Two: Memory. In the second stage, we train the bidirectional action model and the AR action model with context memory as described in Sec.3.3 and Sec.3.4, respectively. For the bidirectional action model, the generation sequence consists of 4 chunks $x_{j:j+3}$ (16 latents, 61 frames). We utilize $C_{j:j+3} - x_{j:j+3}$ as a variable-length memory context for the teacher. Following the Flow Matching framework, we apply noise from [0, 1] to $x_{j:j+3}$, while the memory context $C_{j:j+3} - x_{j:j+3}$ undergoes uniform noise sampling from [0, 0.2] to enable robust conditioning. Crucially, the training loss are computed strictly on the generation sequence. In stage two, both the bidirectional and AR models are trained on sequences of up to 160 latents (637 frames). Other settings remain the same as in the first stage.

Stage Three: Context Forcing. In the final stage, we use the bidirectional model as the teacher and the AR model as the student for distillation. To stabilize the distillation process, we employ a progressive training strategy that gradually increases the maximum length of the generated latents. For the student model, the learning rate is set to 1e-6, while for the bidirectional model, which is used to compute the fake score, the learning rate is set to 2e-7. The models are trained for 2K iteration with a batch size of 64. All other hyperparameters follow (Huang et al., 2025c). For the details of context forcing, see Algorithm 1.

Finally, our AR model can produce multiple chunks in a streaming fashion with KV cache as shown in Algorithm 2. When the user provides only camera poses, we first compute the relative translations and rotations between consecutive poses, and then apply a thresholding mechanism to identify and convert them into discrete actions. Conversely, when only discrete actions are available, we use the predefined relative translations and rotations associated with each action to convert them into camera poses.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Context Forcing Training
Require: Number of denoising timesteps d and chunks n = 4
Require: Dataset D (encoded by 3D VAE)
Require: AR diffusion model  $N_{\theta}$ 
Require: Bidirectional diffusion model  $V_{\beta}^{fake}$  and  $V^{real}$ 
1: loop
2: Progressively increase maximum chunk length m
3: Sample chunk length  $j \sim \text{Uniform}(0, 1, \ldots, m)$ 
4: Sample context  $x_{0:j-1} \sim D$ 
5: for  $i = j, \ldots, j + n - 1$  do
6: Initialize  $x_{i}^{init} \sim \mathcal{N}(0, I)$ 
7: Reconstitute context memory  $C_{i} \subseteq \{x_{0}, \ldots, x_{i-1}\}$ 
8: Sample  $s \sim \text{Uniform}(1, 2, \ldots, d)$ 
9: Self-rollout  $x_{i}$  using  $N_{\theta}$  with  $C_{i}$  and s denoising steps
10: end for
11: Align context memory  $C^{tea} \leftarrow C_{j:j+n-1} - x_{j:j+n-1}$ 
12: Sample diffusion timestep  $k \sim [0, 1]$ 
13:  $\hat{x}_{j:j+n-1} \leftarrow AddNoise(x_{j:j+n-1}, k)$ 
14: Fake score  $S^{fake} \leftarrow V_{\beta}^{fake}(\hat{x}_{j:j+n-1}, C^{tea}, k)$ 
15: Real score  $S^{fake} \leftarrow V^{real}(\hat{x}_{j:j+n-1}, C^{tea}, k)$ 
16: Update  $\theta$  via distribution matching loss
17: Update  $\beta$  via flow matching loss (Huang et al., 2025c)
18: end loop
</div>

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 2 Inference with KV Cache

Require: Number of inference chunks  $n_{c}$ 

Require: Denoise timesteps  $\{k_{1},\ldots,k_{d}\}$ 

Require: Number of inference chunks  $n_{c}$ 

Require: AR diffusion model  $N_{\theta}$  (returns KV embeddings via  $N_{\theta}^{KV}$ )

1: Initialize model output  $X_{\theta} \leftarrow []$ 

2: Initialize KV cache KV  $\leftarrow []$ 

3: for  $i = 0, \ldots, n_{c} - 1$  do

4: Initialize  $x_{i} \sim \mathcal{N}(0, I)$ 

5: Reconstitute context memory  $C_{i} \subseteq \{x_{0}, \ldots, x_{i-1}\}$ 

6: for  $s = d, \ldots, 1$  do

7: if s = d and i &gt; 1 then

8: Reset KV  $\leftarrow N_{\theta}^{\mathrm{KV}}(C_{i}, 0)$ 

9: end if

10: Denoise  $x_{i} \leftarrow N_{\theta}(x_{i}, \mathrm{KV}, k_{s})$ 

11: end for

12: Add output  $X_{\theta}.append(x_{i})$ 

13: end for

14: return  $X_{\theta}$
</div>

Table 7. Data organization. The table details the four categories of data, their sources, the availability of action annotations (discrete and continuous), the number of clips, and their corresponding ratio in the final dataset.

<table><tr><td>Category</td><td>Data Source</td><td>Annotation (discrete, continuous)</td><td># Clips</td><td>Ratios</td></tr><tr><td>Real-World Dynamics</td><td>Sekai (Li et al., 2025d)</td><td>(X,X)</td><td>40K</td><td>12.5%</td></tr><tr><td>Real-World 3D Scene</td><td>DL3DV (Ling et al., 2024)</td><td>(√,√)</td><td>60K</td><td>18.75%</td></tr><tr><td>Synthetic 3D Scene</td><td>UE Rendering</td><td>(X,√)</td><td>50K</td><td>15.625%</td></tr><tr><td>Simulation Dynamics</td><td>Game Video Recordings</td><td>(√,X)</td><td>170K</td><td>53.125%</td></tr></table>

![](images/a4064c24813cdbd1b2e76525debe6793238e41fbcabb605183e1abab0b681a39.webp)  
Figure 11. Camera trajectories included in our collected dataset.

## B Dataset

Table 7 provides a comprehensive breakdown of our dataset. We deliberately curate a diverse and high-quality collection, encompassing data from the simulation engine and real world, as well as static and dynamic environments, to guarantee the strong generalization of our model.

For Real-World Dynamics, we employ the Sekai dataset (Li et al., 2025d). However, the original videos often suffer from scene clutter and high dynamics. To address these issues, we implement a rigorous filtering pipeline. Specifically, we apply a state-of-the-art object detection model (YOLO (Redmon et al., 2016)) to identify the presence of crowds and vehicles. By setting an empirical threshold, we filter out clips with high densities of moving objects, thereby ensuring annotation accuracy and stable training.

Regarding the Real-World 3D Scene data (DL3DV (Ling et al., 2024)), the original videos lack diversity in camera movement speed and trajectory complexity. To overcome this, we implement a sophisticated processing workflow: 3D Scene Reconstruction → Customized Trajectory Rendering → Visual Quality Filtering → Video Repair Post-processing (using Difix3D+ (Wu et al., 2025)). This procedure yields additional 60K high-quality real video clips featuring balanced movement speed. During the customized trajectory rendering stage, we deliberately design diverse revisit trajectories to facilitate the learning of long-term geometric consistency. The discrete actions and continuous camera poses in these rendered data are highly accurate, which helps the model learn well-structured action patterns.

For Synthetic 3D Scene (UE Rendering) data, we collect hundreds of UE scenes and obtain 50K video clips by rendering complex, customized trajectories. For Simulation Dynamics (Game Video Recordings), we establish a dedicated game recording platform and invite players to record 170K video clips from 1st/3rd-person AAA games.

We segment the original long videos into 30 to 40 seconds clips and employ a vision-language model to produce descriptive text annotations for every clip. Subsequently, we leverage VIPE (Huang et al., 2025a) to generate high-quality camera poses for clips without camera annotations. However, given the long duration and high scene diversity of our dataset, we observe that pose estimation could be inaccurate, i.e., pose collapse. Therefore, we filter out videos whose adjacent frames exhibit erratic camera positions or rotation angles. Specifically, we utilize the Peak-to-Median Ratio (PMR, the ratio of the maximum inter-frame motion to the median) of inter-frame motions as a detection metric. We subsample the predicted poses every four frames and compute the relative transformations to approximate the camera's instantaneous velocity. By evaluating the PMR, we can robustly identify impulsive pose jumps. Clips exhibiting a PMR above a conservative threshold (set to 5.0 in our experiments) are classified as unacceptable and are discarded. Finally, for clips lacking discrete action annotations, we derive them from the continuous camera poses: we project the rotation and translation components onto the x, y, z axes and apply a threshold to map these continuous values into corresponding discrete action states.

Table 8. Left: comparison of Models under Context Forcing. The results are evaluated on the long-term test data. Student (AR) denotes the AR model before distillation, Teacher (bidirectional) refers to the memory-augmented bidirectional video diffusion model, and Final (distilled) represents the AR model after distillation. NFE denotes the number of function evaluations. Right: ablation for memory size. Spa. and Tem. denote the number of chunks in spatial memory and temporal memory, respectively.

<table><tr><td></td><td>NFE</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td> $R_{\text{dist}}$  ↓</td><td> $T_{\text{dist}}$  ↓</td></tr><tr><td>Student (AR)</td><td>100</td><td>16.27</td><td>0.425</td><td>0.495</td><td>0.611</td><td>0.991</td></tr><tr><td>Teacher (Bidirectional)</td><td>100</td><td>19.31</td><td>0.599</td><td>0.383</td><td>0.209</td><td>0.717</td></tr><tr><td>Final (Distilled)</td><td>4</td><td>18.94</td><td>0.585</td><td>0.371</td><td>0.332</td><td>0.797</td></tr></table>

<table><tr><td>Spa.</td><td>Tem.</td><td>PSNR↑</td><td>SSIM↑</td><td>LPIPS↓</td><td> $R_{\text{dist}}$  ↓</td><td> $T_{\text{dist}}$  ↓</td></tr><tr><td>3</td><td>1</td><td>16.41</td><td>0.418</td><td>0.502</td><td>0.634</td><td>1.054</td></tr><tr><td>1</td><td>3</td><td>16.27</td><td>0.425</td><td>0.495</td><td>0.611</td><td>0.991</td></tr></table>

Fig. 11 illustrates the camera trajectories. Our dataset contains complex and diverse trajectories, including a large number of revisit trajectories, which enables our model to learn precise action control and long-term geometric consistency.

## C Additional Experimental Results

### C.1 More Qualitative Results

Fig. 12 illustrates the results of WorldPlay under various actions and virtual environments. As shown in the first three rows, we can interact with complex composite actions, e.g., various combinations of movements. Moreover, WorldPlay can follow intricate trajectories, such as complex rotations and alternating sequences of rotations and movements as demonstrated in the middle six rows. This enhanced control capability is enabled by our dual action representation, which allows for more precise and reliable action guidance. Furthermore, WorldPlay exhibits strong generalization, enabling it to control different types of agents, e.g., human or animals, to roam within the scenes as shown in the last two rows in Fig. 12 and the last two cases in Fig. 13. For more intuitive perspectives, please refer to the supplementary videos.

### C.2 Long Video Generation

Fig. 14 presents long video generation results from WorldPlay, we maintain long-term consistency, e.g., frame 1 and frame 252 in the top two examples, and preserve high visual quality throughout the entire sequence. Moreover, our context memory ensures that the generation time for each chunk remains constant and does not increase as the video length grows, enabling real-time interactivity and enhancing the user's immersive experience. Furthermore, the first three rows of Fig. 13 illustrate the generated results spanning 637 frames.

### C.3 Comparison of Models under Context Forcing

We provide a comprehensive comparison of different models under context forcing in Table 8 and Fig. 16. The teacher model exhibits better control capability and visual quality due to the bidirectional nature, which provides

![](images/f1ff5bd291d5c823f4f93bddd149e9087df336ce9c7bcc02326f19c72ecab194.webp)  
Figure 15. VBench evaluation.

reliable guidance during distillation. However, this limits its real-time interactivity. Through context forcing, we mitigate error accumulation while maintaining and even surpassing long-term consistency of the student model, yielding improved overall performance. In addition, context forcing reduces the student model's inference steps, enabling real-time interaction.

### C.4 Ablation for Memory Size

Table 8 evaluates the effect of different memory sizes. Using a larger spatial memory size leads to slightly better PSNR metric, while a larger temporal memory size better preserves the pretrained model's temporal continuity, resulting in better overall performance. Moreover, a larger spatial memory size may significantly increase the teacher model's memory size, as the spatial memory of adjacent chunks may completely differ, while their temporal memory overlaps. This not only increases the difficulty of training the teacher model but also poses challenges for distillation.

![](images/6c709a380815d72c779d14c4ee8203a2e4be842589424e758fe0bd6f4ff87003.webp)  
Figure 12. More qualitative results.

![](images/1500612e5af552c05e29a03ff6e8ad6ca7a1f6938b1c75e1af5d6ae15fcd2955.webp)  
Figure 13. More visualization results.

![](images/a5321e148f6850a92da35e6374dad3e11a497d920d9adcf56fe9dbd5266b8fb3.webp)  
Figure 14. Long video generation.

![](images/d12b924f1bc98d67692f1a09dcac268410b5d6cbb909924a6faa857fd4e3e864.webp)  
Figure 16. Visualization of different models under context forcing.

![](images/411bc44f420726ea671fcbe58780fe5b947d830add45851f75d574dc44216548.webp)

Video Continuation  
![](images/fd671999b5a33bb08d9477d624c8d00aae8f8af7ee543ab7b361caa09c121244.webp)  
Figure 17. Visualization of promptable event and video continuation.

Table 9. Quantitative comparison on the WorldScore. Bold and underline presents the 1st, Bold indicates the 2nd, and underline means the 3rd.

<table><tr><td>Method</td><td>WorldScore Average</td><td>Camera Control</td><td>Object Control</td><td>Content Alignment</td><td>3D Consistency</td><td>Photometric Consistency</td><td>Style Consistency</td><td>Subjective Quality</td></tr><tr><td>WonderJourney (Yu et al., 2024)</td><td>63.75</td><td>84.60</td><td>37.10</td><td>35.54</td><td>80.60</td><td>79.03</td><td>62.82</td><td>66.56</td></tr><tr><td>WonderWorld (Yu et al., 2025a)</td><td>72.69</td><td>92.98</td><td>51.76</td><td>71.25</td><td>86.87</td><td>85.56</td><td>70.57</td><td>49.81</td></tr><tr><td>EasyAnimate (Xu et al., 2025)</td><td>52.85</td><td>26.72</td><td>54.50</td><td>50.76</td><td>67.29</td><td>47.35</td><td>73.05</td><td>50.31</td></tr><tr><td>Allegro (Zhou et al., 2024)</td><td>55.31</td><td>24.84</td><td>57.47</td><td>51.48</td><td>70.50</td><td>69.89</td><td>65.60</td><td>47.41</td></tr><tr><td>Gen-3 (Runway, 2024)</td><td>60.71</td><td>29.47</td><td>62.92</td><td>50.49</td><td>68.31</td><td>87.09</td><td>62.82</td><td>63.85</td></tr><tr><td>CogVideoX-I2V (Yang et al., 2024)</td><td>62.15</td><td>38.27</td><td>40.07</td><td>36.73</td><td>86.21</td><td>88.12</td><td>83.22</td><td>62.44</td></tr><tr><td>Voyager (Huang et al., 2025b)</td><td>77.62</td><td>85.95</td><td>66.92</td><td>68.92</td><td>81.56</td><td>85.99</td><td>84.89</td><td>71.09</td></tr><tr><td>Ours</td><td>79.74</td><td>88.76</td><td>69.05</td><td>66.51</td><td>86.43</td><td>89.07</td><td>85.17</td><td>73.16</td></tr></table>

### C.5 Evaluation on VBench

We evaluate our model on VBench (Huang et al., 2024) across diverse metrics. For each baseline, we provide the same image and action to generate long-horizon videos. The results presented in Fig. 15 demonstrate the superior performance of WorldPlay. Notably, our method achieves outstanding results in key aspects such as consistency, motion smoothness, and scene generalizability.

### C.6 Evaluation on WorldScore

We conduct a comprehensive evaluation using the WorldScore (Duan et al., 2025) benchmark, which consists of 2,000 diverse test cases encompassing various styles and scenarios for the static setting. Each case requires generating content based on an input image, a text prompt, and a specific camera trajectory. To assess the effectiveness of our model, we compare it against several state-of-the-art 3D and video generation baselines. Following the evaluation protocol established by Voyager (Huang et al., 2025b), we focus on metrics that reflect controllability and generation quality across novel views. As demonstrated in Table 9, our method achieves the highest average score among all compared models, highlighting our model's superior performance in both precise controllability and high-fidelity generation quality.

## D User Study

We conduct a comprehensive user study across multiple dimensions, including visual quality, control accuracy, and long-term consistency. In our setup, users are presented with two videos, generated from the same initial image and action inputs, and asked to select their preference based on the specified criteria. To ensure the robustness of our evaluation, we select 300 cases from diverse benchmarks such as VBench (Huang et al., 2024) and WorldScore (Duan et al., 2025), and 300 customized trajectories. The final results are then evaluated by a panel of 30 assessors. As shown in Fig. 18, compared to other baselines, our distilled model achieves superior generation quality across all aforementioned evaluation metrics, clearly demonstrating our model's capability for both real-time interaction and long-term consistency.

## E Additional Applications

### E.1 Promptable Event

Due to the autoregressive nature of WorldPlay, we can modify the text prompt at any time to control the subsequent generated content. Specifically, inspired by LongLive (Yang et al., 2026), we employ a KV-recache technique to refresh the cached key-value states whenever the text prompt is modified. This effectively erases residual information from the previous prompt while preserving the motion and visual cues necessary to maintain temporal continuity. As shown in the upper part of Fig. 17, we can change the weather and trigger a fire eruption, or introduce new objects and characters. Through promptable event, we can generate various complex and uncommon scenarios, which can benefit agent learning by enabling agents to handle these unexpected situations.

![](images/7d83e955dace9cb90673f51e7956b363e61ad8131fa66c39f670e7a36db4402d.webp)  
Figure 18. Human evaluation.

### E.2 Video Continuation

As shown at the bottom of Fig. 17, WorldPlay can generate follow-up content that remains highly consistent with a given initial video clip in terms of motion, appearance, and lighting. This enables stable video continuation, effectively extending the original video while preserving spatial-temporal consistency and content coherence, which opens up new possibilities in creative video generation and virtual environment construction.
