---
id: agibot:ge-sim-2-0
title: GE-Sim 2.0: A Roadmap Towards Comprehensive Closed-loop Video World Simulators for Robotic Manipulation
source_url: https://arxiv.org/abs/2605.27491v1
source_sha256: af875445ebe487962e308bbff5e76e19fdcfc57620a50ec6ec9070989cbfe641
arxiv_id: 2605.27491
arxiv_version: v1
arxiv_eprint_sha256: 79772029cad3a37d2ba5e1e141d7ffc123d097e05c01eaa8aa37087429877df0
arxiv_main_tex: arxiv.tex
---
# GE-Sim 2.0: A Roadmap Towards Comprehensive Closed-loop Video World Simulators for Robotic Manipulation

Boxiang Qiu$^{1,2,*}$ Liliang Chen$^{1,*,\dagger}$ Yue Liao$^{3}$ Nan Wang$^{1}$ Lintao Wang$^{1}$\
Jiayi Luo$^{1,2}$ Wenzhi Zhao$^{1,4}$ Shengcong Chen$^{1}$ Di Chen$^{1}$ Ye Li$^{4}$\
Chen Gao$^{2,3}$ Shuicheng Yan$^{3,\diamond}$ Si Liu$^{2,\diamond}$ Maoqing Yao$^{1,\diamond}$ Guanghui Ren$^{1,\dagger,\diamond}$ \
$^{1}$ AgiBot $^{2}$ BUAA $^{3}$ LV-NUS Lab $^{4}$ TJU\
<https://ge-sim-v2.github.io/>

**Abstract**

We introduce **GE-Sim 2.0 (Genie Envisioner World Simulator 2.0)**, a closed-loop video world simulator for robotic manipulation. Building on the action-conditioned video generation framework of Genie Envisioner, GE-Sim 2.0 is re-trained on thousands of hours of real-world robot data spanning teleoperation, contact-rich interaction, and on-robot policy deployment, substantially improving action-following fidelity and trajectory coverage. On top of this foundation, three new modules close the loop from video simulation to policy learning: a *state expert* that decodes proprioceptive state from video latents to support next-chunk prediction by downstream policy models; a *world judge* that scores generated rollouts against task instructions, yielding machine-verifiable success signals and rewards in place of manual inspection; and an *acceleration framework* that delivers a 25-frame rollout in 2.3 seconds on a single H100, with up to $4\times$ frame skipping at inference for long-horizon evaluation. GE-Sim 2.0 tops the public WorldArena leaderboard at only 2B parameters, outperforming both dedicated robotic world models and closed-source general video generators, and policies trained against its rollouts and rewards translate into measurable real-world gains, establishing GE-Sim 2.0 as a practical platform for scalable evaluation and closed-loop learning of manipulation policies.

![](images/9c102b677f73f02b531d77493444976c1101131f576ba209d805a4ad6f5b6fd2.webp)

Figure 1: **Overview of GE-Sim 2.0.** GE-Sim 2.0 is a closed-loop video world simulator for robotic manipulation, trained on millions of real-world episodes spanning teleoperation, on-robot policy deployment, and rich object interaction. Given long-horizon multi-view history frames and an action trajectory embedded from end-effector calibration, the model generates action-conditioned multi-view rollouts of the robot executing the specified behavior *(top)*. Two complementary modules close the loop on top of visual simulation *(bottom)*: a **proprioceptive state expert** decodes dual-arm joint angles and gripper states from video latents, supplying downstream policy models with the state information needed for next-chunk prediction; and a VLM-based **world judge** scores generated rollouts against the task instruction.

# 1 Introduction

Robot learning is entering a scaling era. Larger models, internet-scale demonstrations, and increasingly capable vision-language-action (VLA) policies \[13, 14, 17, 40, 36, 12, 24, 27, 19, 20\] are pushing manipulation beyond rigid-body pick-and-place toward long-horizon, contact-rich, and deformable-object tasks. Yet as policies scale, *evaluation* has become the bottleneck: real-robot benchmarking is slow and hard to reproduce, while existing robotic benchmarks and simulators \[25, 31, 30, 37, 7, 11, 4, 5\] still struggle with contact dynamics, deformable objects, fine-grained visual appearance, and even the robot’s own actuation, where effects such as harmonic-drive compliance are routinely abstracted away. The gap between what we can train and what we can reliably evaluate keeps widening.

Recent progress in generative video modeling \[8, 10, 3, 2, 33\] offers a different path. Trained on web-scale video, modern generators can synthesize photorealistic footage across a wide diversity of scenes, objects, and interactions that handcrafted simulators cannot easily reproduce. This motivates a new paradigm, a *neural world simulator* for manipulation: given an initial observation and an action trajectory from a policy, human, or teleoperation, the model rolls out a video of the robot executing that behavior in a learned visual world. By replacing hand-built physics and rendering with a data-driven generative process, such a simulator promises to cover the long tail of real-world appearances and interactions that classical engines miss, opening a path toward both scalable evaluation and closed-loop policy learning, including reinforcement learning, of modern manipulation policies.

A growing line of work \[23, 38, 26, 29, 22, 41, 32, 18\] has begun to explore video-based world simulators for manipulation, including our own GE-Sim \[29\]. These efforts share a common recipe: re-purpose a pretrained *text-image-to-video* (TI2V) generator into an *action-image-to-video* simulator by replacing the text condition with an action condition, and most technical effort to date has focused on *how* to inject this action signal so that the generated video faithfully follows a given trajectory. While such systems already produce visually plausible action-conditioned rollouts, their fidelity on deformable objects and on out-of-distribution or failure trajectories remains limited. More fundamentally, even a perfectly photorealistic action-following video does not, by itself, constitute a simulator that a policy can close the loop on. Three gaps stand out: (i) existing simulators predict only future visual states, leaving unmodeled the proprioceptive state that modern policy models require, with commanded actions used as a noisy proxy that drifts from the arm’s actual motion; (ii) they render rollouts but do not score them, withholding the verifiable signals required for scalable evaluation and reward-driven learning; and (iii) their rendering throughput is far below what chunk-wise, parallel rollout across many tasks and seeds demands. Together, these three gaps mark the path from today’s action-conditioned video models toward what we call a **closed-loop world simulator** for manipulation.

To close these gaps, we introduce **GE-Sim 2.0** (Genie Envisioner World Simulator 2.0), illustrated in Figure 1. GE-Sim 2.0 retains the action-conditioned video generation backbone of GE-Sim \[29\], and is re-trained on thousands of hours of real-world robot data, combining large-scale teleoperation episodes, contact-rich arm-object interaction sequences, and rollouts collected during policy deployment on physical robots. Conditioned on long-horizon multi-view history frames and an action trajectory, the model rolls out action-following multi-view videos of the robot executing the specified behavior. This data scale and diversity substantially improve action-following accuracy, the visual fidelity of object deformation and contact, and the coverage of diverse trajectories across successful executions, failure cases, and varied tasks and scenes. On top of this strengthened foundation, we introduce three modules that directly address the three gaps identified above. First, a **state expert** decodes proprioceptive state, namely dual-arm joint angles and gripper states, from video latents, providing downstream policy models with faithful state alongside visual observations for next-chunk prediction. Second, a VLM-based **world judge** scores generated rollouts against task instructions, turning simulator output into machine-verifiable success signals and rewards for both policy evaluation and reward-driven learning. Third, an **acceleration framework** improves rollout throughput without sacrificing fidelity, making chunk-wise, large-scale rollout tractable. Together, these components advance GE-Sim 2.0 from a visual simulator into a closed-loop, machine-verifiable platform for scalable manipulation policy training and evaluation.

We validate GE-Sim 2.0 along the design axes outlined above. As a foundation video simulator, it tops the public WorldArena leaderboard \[35\] at only 2B parameters, outperforming dedicated robotic world models such as Ctrl-World \[22\], DreamDojo \[18\], GigaWorld \[21\], and ABot \[15\], alongside closed-source general video generators including Sora \[33\] and Veo \[16\]. At a finer granularity, per-task replay metrics (PSNR, SSIM, LPIPS, FID, FVD) across six representative manipulation tasks show that this advantage holds case by case, and closed-loop evaluation shows that policy outcomes inside the simulator agree with the real robot at both the aggregate and per-episode level. The state expert recovers proprioceptive state with high fidelity and improves downstream next-chunk prediction, while the world judge yields reward signals closely aligned with human judgment. Driven by the acceleration framework, GE-Sim 2.0 generates a 25-frame rollout in 2.3 seconds on a single H100, and a random-stride training scheme enables up to $4\times$ frame skipping at inference, extending the simulated horizon without measurable loss in evaluation consistency. Crucially, policies trained against GE-Sim 2.0’s rollouts and rewards translate into measurable real-world gains, lifting it from a passive video generator into an active driver of policy learning.

# 2 Preliminaries

GE-Sim 2.0 builds on the Genie Envisioner platform \[29\], in particular its world foundation model *GE-Base* and its action-conditioned simulator *GE-Sim*. We briefly review both here to fix notation; readers familiar with Genie Envisioner may skip this section.

## 2.1 GE-Base: Multi-View Video World Foundation Model

GE-Base formulates robotic world modeling as a multi-view text-and-image-to-video generation problem. Given a language instruction $q$ and an initial multi-view observation, the model autoregressively predicts future video chunks that capture how the scene evolves under the instruction.

*Autoregressive chunk-wise generation.* Let $\mathcal{V} = \{h, l, r\}$ denote the set of onboard cameras (head, left wrist, right wrist), and let $x_t^{i}$ denote the frame from view $i \in \mathcal{V}$ at time $t$. At autoregressive step $t$, the world model $\mathcal{W}$ predicts the next chunk of $N$ multi-view frames $\mathbf{x}^{t}_{1:N}$ conditioned on the initial observation $\mathbf{x}_0$, a long-term *sparse memory* $\mathbf{m}_{0:t-1}$, and the encoded instruction $\mathcal{T}(q)$: $$\begin{equation}
\mathbf{x}^{t}_{1:N} \;=\; 
\mathcal{W}\!\left(\mathbf{x}_0,\, \mathbf{m}_{0:t-1},\, \mathcal{T}(q)\right),
\end{equation}$$ where $\mathbf{m}_{0:t-1}$ is constructed by sparsely sampling keyframes from previously generated chunks $\{\mathbf{x}^{k}_{1:N}\}_{k=0}^{t-1}$, and $\mathcal{T}(\cdot)$ is a frozen T5 text encoder. This sparse memory mechanism extends the temporal context of the model far beyond the current chunk while keeping the input length tractable.

*Multi-view encoding.* Each per-view input is processed independently by a shared video encoder $\mathcal{E}$, producing initial and memory tokens $v_0^{i} = \mathcal{E}(x_0^{i})$ and $v_m^{i} = \mathcal{E}(m_{0:t-1}^{i})$. Each token is enriched with a 3D rotary positional embedding and a learnable view embedding $e^{i}_{\text{view}}$: $$\begin{equation}
\tilde{v}^{i} \;=\; \mathrm{RoPE}(t, h, w) + v^{i} + e^{i}_{\text{view}}.
\end{equation}$$ Together with a view-specific noise map $z^{i}$, the per-view input sequence is $u^{i} = \big[\tilde{v}_0^{i} \,\|\, \tilde{v}_m^{i} \,\|\, z^{i}\big]$. Tokens from all views are concatenated and processed by a video diffusion transformer (DiT). To enforce cross-view consistency, a subset of DiT blocks performs *cross-view attention* over the merged multi-view sequence, while the remaining blocks treat views independently for efficiency.

*Backbone and training.* We instantiate $\mathcal{W}$ with the Cosmos-Predict2-2B-Video2World DiT \[32\], which provides strong visual priors for high-fidelity simulation. Training follows a latent flow-matching objective: given the VAE latent $l$ of the target chunk and a noisy latent $\tilde{l} = (1 - \sigma_\tau)\,l + \sigma_\tau\,\epsilon$ with $\epsilon \sim \mathcal{N}(0, I)$, $\mathcal{W}$ predicts the denoising velocity $v_\theta$, supervised on future frames via a conditioning mask $M$: $$\begin{equation}
\mathcal{L}_{\text{video}} \;=\; w(\tau)\,
\big\| \big(v_\theta - (\epsilon - l)\big) \odot (1 - M) \big\|_2^2.
\end{equation}$$

## 2.2 Genie Envisioner World Simulator (GE-Sim)

GE-Sim repurposes GE-Base from a text-and-image-to-video generator into an *action-conditioned* video simulator: instead of being driven by a language instruction, generation is driven by a low-level robot action trajectory, so that the synthesized video faithfully reflects how the robot would execute that trajectory in the scene.

*Action representation.* For a dual-arm system, each control step is encoded as a 14-dimensional vector formed by concatenating the 7-D end-effector states of both arms: $$\begin{equation}
a_i \;=\; \big[\,\underbrace{x_i, y_i, z_i, r_i, p_i, y_i, o_i}_{\text{left arm}},\;
\underbrace{x_i, y_i, z_i, r_i, p_i, y_i, o_i}_{\text{right arm}}\,\big] \in \mathbb{R}^{14},
\end{equation}$$ where $(x, y, z)$ is the end-effector position, $(r, p, y)$ its roll-pitch-yaw orientation, and $o$ the gripper openness. Over a $K$-step horizon, the full trajectory is denoted $\mathbf{A} = [a_1, \ldots, a_K] \in \mathbb{R}^{K \times 14}$.

*Spatial action conditioning.* Bridging the low-level control signal $\mathbf{A}$ and the high-dimensional latent space of $\mathcal{W}$ requires a spatially-aligned conditioning signal that specifies both *where* the end effector should appear in the image plane and *from which viewpoint* each frame is observed. GE-Sim therefore couples a Pose2Image rendering with an explicit camera raymap, both of which live in the pixel grid of the target view.

**Pose image.** At each step $i$, the position $(x_i, y_i, z_i)$ is projected into pixel coordinates via the calibrated camera intrinsics and extrinsics, the orientation axes are projected as directional unit vectors, and the gripper openness is rendered on a unit circle whose shading reflects $o_i$. Distinct color encodings differentiate the two arms. This yields a *pose image* $P_i \in \mathbb{R}^{3 \times H \times W}$ that is spatially aligned with the scene.

**Camera raymap.** To make the multi-view camera geometry explicit, we additionally construct a per-pixel *raymap* $R_i \in \mathbb{R}^{6 \times H \times W}$ from the intrinsics $K$ and the camera-to-world extrinsics $T_i$. For each pixel $(u, v)$, we form the ray origin $\mathbf{o}_i \in \mathbb{R}^3$ (the camera center in world coordinates) and the unit-norm view direction $\mathbf{d}_i \in \mathbb{R}^3$ obtained by back-projecting $(u, v)$ through $K$ and rotating by the camera-to-world rotation in $T_i$. Stacking $\mathbf{o}_i$ and $\mathbf{d}_i$ along the channel dimension gives a 6-channel raymap that exposes the camera pose at every pixel, so the simulator does not have to infer viewpoint geometry from appearance alone.

**Latent fusion.** Both $P_i$ and $R_i$ are bilinearly downsampled to the latent spatial resolution and concatenated with the noisy video latent $\tilde{z}_i$ along the channel dimension, so the simulator consumes a single fused input $$\begin{equation}
v_i \;=\; \big[\,\tilde{z}_i \,\Vert\, \mathrm{down}(P_i) \,\Vert\, \mathrm{down}(R_i)\,\big].
\end{equation}$$ This channel-wise fusion preserves spatial alignment between the action condition, the camera geometry, and the latent video tokens at every layer of the DiT backbone.

*From TI2V to action-conditioned simulation.* With this conditioning mechanism in place, the role of the language condition $\mathcal{T}(q)$ in Eq. (1) is replaced by the action trajectory $\mathbf{A}$, while the multi-view, autoregressive, sparse-memory backbone of GE-Base is kept intact. The simulator thus predicts $$\begin{equation}
\mathbf{x}^{t}_{1:N} \;=\; 
\mathcal{S}\!\left(\mathbf{x}_0,\, \mathbf{m}_{0:t-1},\, \mathbf{A}^{t}\right),
\end{equation}$$ where $\mathbf{A}^{t}$ is the action sub-trajectory aligned with chunk $t$, and $\mathcal{S}$ denotes the action-conditioned simulator obtained by replacing $\mathcal{T}(q)$ with the hierarchical action conditioning described above. This formulation forms the foundation on which GE-Sim 2.0 is built.

# 3 Genie Envisioner World Simulator 2.0

In this section, we introduce **GE-Sim 2.0**, a comprehensive upgrade of GE-Sim. GE-Sim 2.0 advances a “view-only” video world simulator into a closed-loop world simulator that interacts precisely with a policy model and provides feedback on the interaction.

## 3.1 Overview

As shown in Figure 2, at each autoregressive step, GE-Sim 2.0 takes as input an initial observation $\mathbf{x}_0$, a sparse memory $\mathbf{m}$, and an action sequence $\mathbf{A}^t$. In the canonical deployment scenario $\mathbf{A}^t$ is produced by a policy model under evaluation, but the simulator is agnostic to the source and equally accepts actions from teleoperation logs, motion planners, or hand-authored trajectories. Following the Pose2Image formulation in Section 2.2, every action is rendered into a visually aligned EE pose map using the camera intrinsics and extrinsics, so that the position, orientation, and openness of each gripper are explicitly encoded as pixel-level conditions. This single action representation is shared across all components of GE-Sim 2.0.

GE-Sim 2.0 is organized as two parallel experts that share the same conditioning. The **vision expert** is an action-conditioned diffusion transformer that follows the chunk-wise autoregressive and sparse-memory framework of Section 2.1 and generates a future video chunk $\hat{\mathbf{x}}^t$, predicting what the robot would observe under the given action sequence and serving as the visual backbone of the simulator. The **proprioceptive state expert** runs in parallel with the vision expert and predicts the corresponding joint-space state sequence $\hat{\mathbf{s}}^t$ by consuming the intermediate features of the vision expert as visual context, recovering the proprioceptive observation that a real robot would return. When the policy and GE-Sim 2.0 are coupled into a closed-loop system, the two expert outputs $(\hat{\mathbf{x}}^t, \hat{\mathbf{s}}^t)$ are fed back to the policy as the input for its next chunk of action prediction, extending the simulator from pure visual rendering to a source of the full observation required for policy interaction, and forming an interaction loop consistent with the real robot.

On top of this loop, we attach a **world judge**, a vision-language reward model that scores the rollout generated by the world simulator frame by frame and outputs a machine-verifiable success signal $\hat{r}^t$. This signal serves both as an automated referee for policy evaluation and as sparse feedback for downstream reward-driven learning such as filtered BC and RL, giving GE-Sim 2.0 a built-in critic capability.

GE-Sim 2.0 is built in stages. We first train the vision expert on thousands of hours of real-world robot data (Section 3.2). We then freeze the vision expert and train the proprioceptive state expert so that it decodes joint-space state from the visual context of the vision expert (Section 3.3). The world judge is trained independently as an external module (Section 3.4). After the main training, we apply a distillation-based post-training acceleration to the world simulator (Section 3.5), compressing multi-step diffusion into few-step inference. The following four sections describe these components in turn.

![](images/de41c296e77cd1d15b1911b221a3a1c488125e0f87dd39be74d0b11d12874da0.webp)

Figure 2: **Vision expert and proprioceptive state expert overview.** The vision expert processes historical frames and action conditions to generate future visual states, which are then consumed by the proprioceptive state expert to predict the joint angles and gripper openness of both arms.

## 3.2 Action-Conditioned Video Generation

The vision expert of GE-Sim 2.0 is an action-conditioned multi-view diffusion model and serves as the visual backbone of the simulator. It inherits the chunk-wise autoregressive generation, sparse memory, and multi-view diffusion transformer of GE-Base described in Section 2.1. On this basis, to turn the vision expert into a high-fidelity simulator suitable for closed-loop policy interaction, we describe its conditioning interface, action representation, and training.

**Conditioning interface.** The vision expert operates in the latent space of a video VAE, and all of its conditions enter the network through channel-wise concatenation. At each autoregressive step, the network input is $$\begin{equation}
\mathbf{z}_{\text{cond}} = \big[\, \mathbf{z}_{\text{noisy}};\ \mathbf{R}_{\text{ray}};\ \mathbf{M}_{\text{pose}};\ \mathbf{m}_{\text{cond}} \,\big],
\end{equation}$$ where $\mathbf{z}_{\text{noisy}}$ is the 16-channel noisy video latent, $\mathbf{R}_{\text{ray}}$ is a 6-channel per-pixel ray map, $\mathbf{M}_{\text{pose}}$ is a 3-channel EE pose map, and $\mathbf{m}_{\text{cond}}$ is a 1-channel binary mask distinguishing memory frames from frames to be predicted. The ray map and the EE pose map jointly form the action representation introduced next. All visual inputs are normalized from $[0,1]$ to $[-1,1]$ before encoding, and both conditioning maps follow the same $[-1,1]$ convention, so that video and conditioning channels are numerically aligned and diffusion training is not destabilized by scale mismatch.

**Action representation.** GE-Sim 2.0 conveys the dual-arm action to the vision expert through two visually aligned channels, the ray map $\mathbf{R}_{\text{ray}}$ and the EE pose map $\mathbf{M}_{\text{pose}}$. Together they encode *what the camera sees of the action*: the ray map captures how the viewpoint moves with the robot, while the EE pose map captures how the end effectors move within that view. Decoupling the two factors is essential in our setup, because the head and wrist cameras are themselves mounted on the moving robot and the wrist views in particular shift substantially with the arm.

*Ray map.* For each pixel, we build a ray in the world frame from the per-frame camera intrinsics and extrinsics, represented jointly by its origin and unit direction (six channels in total). As the cameras move with the robot, the ray map changes accordingly and gives the vision expert an explicit camera-geometry prior, allowing it to separate appearance changes caused by viewpoint motion from those caused by object motion in the scene. This is especially important for the wrist cameras, where the end effector is nearly static relative to the camera and the ray map carries most of the kinematic signal of the arm.

*EE pose map.* Following the Pose2Image formulation of GE-Sim in Section 2.2, we render the future end-effector trajectory of both arms into the image space of each camera view, producing a 3-channel EE pose map spatially aligned with the scene. For each timestep and each view, the rendering proceeds in three steps. *(i) Pose projection.* We express the gripper pose of each arm as a $4\times 4$ transformation in the world frame, transform it into the camera frame through a fixed wrist-to-EE correction, and project the EE origin together with one keypoint along each of the three coordinate axes onto the image plane, obtaining the pixel coordinates of the EE position and its orientation. *(ii) Depth-aware rendering.* On the canvas, we draw a filled circle at the EE origin whose radius decreases monotonically with the distance from the camera to the EE, $$\begin{equation}
r = \mathrm{clamp}\!\left(1 - \frac{\|\mathbf{x}_{\text{EE}} - \mathbf{x}_{\text{cam}}\| - d_{\min}}{d_{\max} - d_{\min}},\ 0,\ 1\right)\cdot r_{\max},
\end{equation}$$ so that the closer the EE is to the camera, the larger the circle. The EE orientation is drawn as colored segments connecting the origin to the three projected axis keypoints, with the left and right arms using distinct color schemes. *(iii) Gripper-openness encoding.* The fill color of the circle encodes the gripper openness through a continuous colormap: as the gripper goes from closed to open, the color goes from dark to light, with left and right arms using different color families. This jointly encodes the gripper state, which is binary in nature yet carries a continuous degree, in a single, continuous, and stable channel. The same renderer is used at training and inference time to keep the two input distributions aligned. The EE pose map serves as the unified pose-level action condition shared by the vision expert, the proprioceptive state expert, and the world judge.

**Training.** We train the vision expert on thousands of hours of real-world robot data. The training data spans teleoperation recordings, on-robot policy deployment rollouts, and a large number of object-interaction trajectories, and covers both successful and failed trajectories, improving the model’s ability to simulate diverse actions and complex interactions. Training follows the flow-matching objective $\mathcal{L}_{\text{video}}$ of GE-Base in Section 2.1, with the loss computed only on frames to be predicted while memory frames are masked out by $\mathbf{m}_{\text{cond}}$. During closed-loop inference, the vision expert rolls out chunk by chunk and the memory frames of each chunk are sparsely sampled from previously generated content. Since these memory frames come from the vision expert’s own generations, they inevitably contain generation artifacts and accumulated errors from continuous rollout, and are therefore not drawn from the same distribution as the clean memory frames used during training. To mitigate this distribution shift, we introduce a randomized error-simulation mechanism for memory frames during training, approximating the error patterns of self-generated memory frames through pre-encoding perturbation, local degradation, and multi-view synchronized appearance variation.

## 3.3 Proprioceptive State Expert

Closed-loop interaction requires not only future visual observations but also the robot’s *proprioceptive state*, which is one of the key inputs that modern policy models rely on for next-chunk action prediction. The vision expert generates only future video and does not directly expose the proprioceptive state of the arms in the rendered frames. To fill this gap, we introduce the **proprioceptive state expert**, a lightweight transformer branch that runs in parallel with the vision expert and predicts the proprioceptive state sequence over the corresponding time interval from the visual context produced by the vision expert.

**Proprioceptive state representation.** The proprioceptive state expert represents and regresses the proprioceptive state in joint space. The proprioceptive state at each frame is a 16-dimensional vector formed by concatenating the joint angles and gripper openness of both arms, $$\begin{equation}
\mathbf{s}_t = \big[\, \boldsymbol{\theta}^{L}_t,\ g^{L}_t,\ \boldsymbol{\theta}^{R}_t,\ g^{R}_t \,\big] \in \mathbb{R}^{16},
\end{equation}$$ where $\boldsymbol{\theta}^{L}_t, \boldsymbol{\theta}^{R}_t \in \mathbb{R}^{7}$ are the seven joint angles of the left and right arms, and $g^{L}_t, g^{R}_t$ are the corresponding gripper openness values. The gripper openness is linearly normalized to $[0,1]$, consistent with the gripper coordinate convention used by the EE pose map in Section 3.2. Besides the current interval to be predicted, which spans $T_{\text{fut}}$ future frames, the input sequence of the proprioceptive state expert also contains the proprioceptive state of $n_{\text{prev}}$ history frames together with the aligned history and future actions, giving $2 n_{\text{prev}} + 2 T_{\text{fut}}$ tokens in total, of which only the future proprioceptive state tokens are noised. This joint-space proprioceptive state complements the visual prediction, and together they form the full observation required for downstream closed-loop policy interaction.

**Visual context from the vision expert.** The visual information that the proprioceptive state expert needs for predicting the proprioceptive state comes from the vision expert, but the proprioceptive state expert is not aligned with the vision expert layer by layer. The vision expert first runs a complete forward pass through all of its $L$ transformer blocks, and we aggregate the output $\mathbf{h}^{\text{video}}_l$ of each layer into a *single fused visual feature* through a set of learnable scalar weights $\alpha_l$ (initialized to one), followed by a single LayerNorm, $$\begin{equation}
\mathbf{H}_{\text{fuse}} = \mathrm{LayerNorm}\!\left( \sum_{l=1}^{L} \alpha_l\, \mathbf{h}^{\text{video}}_l \right), \qquad \alpha_l \in \mathbb{R}.
\end{equation}$$ All $L$ blocks of the proprioceptive state expert share the same $\mathbf{H}_{\text{fuse}}$ as the key and value of their cross-attention. Under the multi-view setting, $\mathbf{H}_{\text{fuse}}$ is rearranged into $\mathbf{H}_{\text{fuse}} \in \mathbb{R}^{B \times (V L_{\text{tok}}) \times d}$, concatenating the tokens of all $V$ camera views along the sequence dimension, so that the proprioceptive state expert attends to the visual features of all views at once.

**Architecture.** The proprioceptive state expert is a stack of $L$ lightweight transformer blocks whose hidden dimension is much smaller than that of the vision expert. Each block consists of three parts: a self-attention under rotary positional embedding along the proprioceptive state time axis, a cross-attention to the vision-expert visual feature $\mathbf{H}_{\text{fuse}}$, and a feed-forward layer; the diffusion timestep is injected through AdaLN-single, whose scale-shift parameters use the same diffusion timestep as the vision expert. The proprioceptive state sequence is first projected into the hidden space of the proprioceptive state expert by a linear layer and then projected back to the $d_s$-dimensional state space by another linear layer at the end, where $d_s$ denotes the dimension of the proprioceptive state representation.

**Training and loss.** The proprioceptive state expert is trained on top of a frozen vision expert: we use the trained vision expert as the provider of visual context and update only the proprioceptive state expert. Training adopts the same flow-matching objective as the vision expert, applied to the proprioceptive state sequence. Given a clean proprioceptive state sequence $\mathbf{s}_0$ and noise $\boldsymbol{\epsilon}$, we construct a noised sequence $\mathbf{s}_\tau$, and the proprioceptive state expert $v_\phi$ predicts the denoising velocity, with the loss computed only on the future proprioceptive state, $$\begin{equation}
\mathcal{L}_{\text{proprio state}} = \mathbb{E}_{\mathbf{s}_0,\boldsymbol{\epsilon},\tau}\big\| v_\phi(\mathbf{s}_\tau, \tau, \mathbf{H}_{\text{fuse}}) - (\boldsymbol{\epsilon} - \mathbf{s}_0) \big\|_2^2.
\end{equation}$$

**History-state augmentation.** The core input of the proprioceptive state expert is the history proprioceptive state, the history actions, and the future actions, and only the future proprioceptive state is noised. In real data, however, the history proprioceptive state is almost always a noise-free exact reading, whereas during closed-loop inference part of the history proprioceptive state comes from the proprioceptive state expert’s own prediction at the previous chunk and carries error. Without intervention, the proprioceptive state expert would overly rely on a “perfect history” and be insufficiently robust under the closed loop. We therefore apply two targeted perturbations to the history segment during training: temporal index perturbation, which simulates short-range misalignment between the policy and the vision expert, and history-trajectory resampling, which mimics slight temporal stretching or compression under asynchronous closed-loop execution. Detailed perturbation probabilities and parameter settings are provided in the appendix. $$\begin{equation}
\mathbf{s}_{\text{hist}} \leftarrow \mathrm{Upsample}\big(\mathrm{Downsample}(\mathbf{s}_{\text{hist}},\, n_{\text{prev}}-1),\, n_{\text{prev}}\big),
\end{equation}$$ which is equivalent to injecting a low-pass distortion that preserves the long-term trend while removing single-frame high-frequency detail, simulating the case where the history is fed back by the network rather than taken from ground truth.

## 3.4 World Judge

A central goal of GE-Sim 2.0 is to support large-scale policy evaluation. The world simulator generates rollouts but does not judge how good a rollout is. To make the simulator truly serve evaluation and reward-driven learning, we need a component that turns generated results into machine-verifiable signals. To this end, we introduce the **world judge**, a vision-language reward model that scores the rollout generated by GE-Sim 2.0 frame by frame during closed-loop inference and outputs a task-completion success signal. The design of the world judge builds on Robometer \[28\], a general-purpose vision-language reward model; we adapt its formulation to our closed-loop setting and train a single success objective on real-robot data.

**Backbone and per-frame representation.** The world judge uses a vision-language model as its backbone. We freeze its vision encoder and train only the language model and the downstream prediction head. Each frame of the rollout is fed in individually as a separate image, without averaging over the time axis, so as to preserve per-frame discriminative granularity. After each frame image, we append a dedicated per-frame token and take the hidden state of this token as the representation $\mathbf{f}_i$ of that frame. A rollout of length $T$ is thus encoded into a set of per-frame representations $\{\mathbf{f}_i\}_{i=1}^{T}$. The textual condition of the world judge is not the full task instruction but the sub-task caption matched to the current chunk, so that the judgment is conditioned on the specific sub-task that the chunk is expected to accomplish.

**Success head and supervision.** While Robometer is trained with a dual progress-and-preference objective, our world judge deliberately focuses on a single per-frame success prediction. This design is motivated by two considerations. First, a sparse success signal is sufficient for closed-loop evaluation and downstream reinforcement learning, and has been widely adopted as the primary metric or reward signal in robotic manipulation benchmarks and offline RL settings \[1, 6\]. Second, progress supervision is substantially less reliable in our setting. In real robot data collection, trajectories often contain conscious or unconscious error recovery behaviors, such as detours, retries, and temporary regressions before eventual success. Under such non-monotonic executions, a scalar progress label becomes noisy and may no longer correspond to the true task completion process. We therefore discard progress prediction and formulate world judging as a class-balanced per-frame binary success classification problem.

The world judge attaches a success head, a lightweight MLP, on top of each per-frame representation, producing a success logit $\hat{s}_i = \mathrm{head}(\mathbf{f}_i)$ for that frame. The supervision comes from the manual success annotation of each trajectory: every trajectory is associated with a success frame $i_{\text{succ}}$, where that frame and all frames after it are labeled as success and the frames before it as failure; for a trajectory that fails entirely or has no success annotation, all frames are labeled $0$, $$\begin{equation}
y_i = \mathbb{1}\big[\, i \ge i_{\text{succ}} \,\big].
\end{equation}$$ Since the success and failure frames within a trajectory are highly imbalanced, we adopt a class-balanced binary cross-entropy as the training objective. Within each batch, we count the numbers of positive and negative frames $N_+$ and $N_-$, and weight the minority class by the inverse of its frequency so that the two classes contribute comparably to the loss, $$\begin{equation}
\mathcal{L}_{\text{judge}} = \frac{\sum_i m_i\, w_i\, \mathrm{BCE}\big(\sigma(\hat{s}_i),\, y_i\big)}{\sum_i m_i\, w_i},
\end{equation}$$ where $w_i$ is the class-balancing weight described above and $m_i$ is a valid-frame mask.

**Closed-loop integration with the world model.** Once trained, the world judge is integrated into the closed loop as a reward signal. During a closed-loop rollout, the chunk-wise actions output by the policy model are rendered through the unified action map and drive the world model to generate chunk by chunk; the video and proprioceptive state generated by the world model are returned to the policy model for its subsequent prediction, while the world judge outputs a success signal for the generated frames, yielding a success curve over the rollout. This curve serves both as an automated decision for policy evaluation and as dense feedback for reward-driven learning, turning policy assessment from reliance on manual inspection into a machine-verifiable process.

![](images/a5222451342b5ba73912763aa21cd85d7caf97467000e20e96fa49fb490258d6.webp)

Figure 3: **World Judge.** The World Judge scores generated rollout frames against task instructions, providing ongoing and success signals for closed-loop policy evaluation. Vision Encoder processes frames, Text Encoder encodes instructions, and the outputs are combined for per-frame success assessment.

## 3.5 Acceleration

Scalable policy evaluation requires rolling out trajectories chunk by chunk and in parallel across many tasks, and the multi-step diffusion inference of the world model becomes the throughput bottleneck in this setting. We accelerate it from two directions: reducing the number of denoising steps required per generation through step distillation, and letting a single generation cover a longer time span through random-stride training.

**Step distillation.** We distill the multi-step diffusion world model into a few-step student using the distribution-matching framework of DMD2 \[39\]. The distillation involves a frozen teacher, which is the world model from the main training stage, a few-step student to be distilled, and a trainable fake-score critic that estimates the score of the student’s output distribution. At each step, the student generates a sample, which is re-noised and denoised by the teacher and the critic to yield two estimates $x_0^{\text{teacher}}$ and $x_0^{\text{fake}}$; their difference forms the distribution-matching gradient that drives the student, $$\begin{equation}
\nabla_{\!\text{DMD}} = \frac{x_0^{\text{fake}} - 
x_0^{\text{teacher}}}{\big\| x_0^{\text{student}} - x_0^{\text{teacher}} 
\big\|},
\end{equation}$$ where the denominator normalizes the gradient magnitude per sample. The student and the critic are optimized alternately so that the critic keeps tracking the current student’s output distribution. To fit the action-conditioned, memory-based setting of GE-Sim 2.0, the teacher, student, and critic all receive the same action map condition, and the memory frames are kept as clean ground-truth latents throughout; the student’s number of denoising steps is randomized during training so that it supports a flexible one- to few-step configuration at inference. We provide the remaining details in the appendix.

**Temporal acceleration via random-stride training.** The other direction of acceleration comes from the time span. During world-model training, we sample the frames of each chunk with a random temporal stride. This exposes the model to trajectories of different temporal densities at training time, so that at inference it can perform frame skipping, covering up to four times the time span with the same number of frames. For the evaluation of long-horizon tasks, this significantly reduces the number of autoregressive chunks needed to cover a given task segment, with no noticeable loss in spatial-temporal consistency.

Combining the two directions, the world model of GE-Sim 2.0 generates a 100-frame rollout in about 2.3 seconds on a single H100 with only four inference steps, reaching a throughput suitable for large-scale parallel evaluation.

![](images/5e0491d2b3bb6d5de23a45520856323aeb50a51652c9e4944b362e4020612fbe.webp)

Figure 4: **Qualitative comparison on the *Pull out plug* task.** We compare ground truth (*GT*), GE-Sim 2.0 (*ours*), Ctrl-World, and DreamDojo on an episode where the robot is required to unplug a desk lamp. GE-Sim 2.0 successfully follows the action, removes the plug, and correctly renders the lamp turning off. By contrast, Ctrl-World and DreamDojo both show action-following failures and neither reproduces the lamp-off state after unplugging.

![](images/53297789c7e9daa7497c6cad9d1e1d3f2426fe47462efc3fe3949e58775bd2ed.webp)

Figure 5: **Qualitative comparison on the *Pour water* task.** We compare ground truth (*GT*), GE-Sim 2.0 (*ours*), and Ctrl-World on an episode where the robot is required to pick up a kettle and pour water into a cup. Each frame contains a top view, with the left view at the lower left and the right view at the lower right. GE-Sim 2.0 successfully follows the action, lifts the kettle, and correctly renders the water-pouring process. By contrast, Ctrl-World shows action-following failures and does not faithfully reproduce the target water-pouring behavior.

|  | IRASim | 1XWM | GE-Sim 1.0 | Ctrl-World | DreamDojo | Interactive WM | ABot-PhysWorld | WorldScape | MotuBrain | **GE-Sim 2.0** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Long-horizon | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> |
| Multi-view | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> |
| Proprioceptive State | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> |
| Pseudo Real-Time | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> |
| Reward | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> |
| Open-source | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> | <span style="color: red"></span> | <span style="color: forestgreen"></span> | <span style="color: forestgreen"></span> |

Table 1: **Comparison of robotic world simulators.** GE-Sim 2.0 supports long-horizon multi-view simulation with proprioceptive state prediction, pseudo real-time rollout, generalization, and reward estimation.

# 4 Experiments

Our experiments are structured to test the central claim of GE-Sim 2.0: that an action-conditioned video model can serve as a *closed-loop* simulator for manipulation policies, not merely a high-quality video generator. Concretely, we ask five questions. **Q1 (Visual fidelity).** Does GE-Sim 2.0 generate manipulation videos of higher quality than prior robotic world models, both on the broad WorldArena benchmark and on fine-grained per-task replay metrics (§4.1) **Q2 (Closed-loop faithfulness).** When a policy model runs against GE-Sim 2.0 rather than the real robot, do the simulated outcomes agree with what happens in the physical world (§4.2)? **Q3 (Verifiable rewards).** Does the world judge produce success signals that are accurate enough to replace human inspection (§4.3). **Q4 (Policy improvement).** Can the world model and its reward signals be used to generate filtered training data that improves the downstream policy (§4.4). **Q5 (Component contribution).** How do the proprioceptive state expert and the specialized reward model affect closed-loop simulation and reward prediction, respectively (§4.5)?

**Tasks.** We evaluate on six long-horizon dual-arm manipulation tasks chosen to span the failure modes that have historically been hardest for video world models: liquid handling (*Pour water*), deformable-object manipulation (*Fold towels*), fine-force interactions (*Pull out plug*), open-flame ignition (*Borrow flame*), language-grounded selection (*Command grasp & release*), and surface contact under appearance variation (*Clean mirror stains*).Together, these tasks stress action-following accuracy, contact and deformation rendering, and the ability to faithfully reproduce both policy successes and failures.

**Baselines.** For video quality, we compare against Ctrl-World \[22\] and DreamDojo \[18\], two leading open robotic world models that release their model weights and inference code, enabling evaluation under matched action conditions. We additionally place GE-Sim 2.0 on the WorldArena leaderboard \[35\], which includes recent robotic world models such as GigaWorld \[21\], ABot \[15\] in both text-driven and action-driven variants, and MotuBrain \[9\], as well as closed-source general video generators including Sora \[33\] and Veo \[16\]. For the world judge, we compare our specialist reward model against a strong general-purpose multimodal LLM, Qwen3.5-122B \[34\], a 122B-parameter mixture-of-experts vision-language model, prompted to classify task success from video.

**Evaluation protocol.** For each task we curate 20 evaluation episodes of a $\pi_{0.5}$ \[24\] policy on the real robot. We use two complementary evaluation modes. **Replay** fixes the action trajectory recorded on the real robot and feeds it into the world model, then measures per-frame and distributional similarity between the simulated and real video; this isolates rendering quality from policy behavior. **Closed-loop** evaluation reruns the same policy through GE-Sim 2.0 in chunk-wise rollout: the policy generates actions from simulated observations at every step rather than receiving pre-recorded ones, and we report the agreement between simulated and real outcomes; this measures whether the simulator faithfully tracks policy decisions rather than just replaying a fixed sequence. Reward evaluation reports binary classification accuracy (*acc*: whether the model correctly identifies task success) and the frame-index distance between the model’s predicted success frame and the human-annotated reference (*dist*), both on world-model rollouts (*WM*) and on ground-truth videos (*GT*).

## 4.1 Video Simulation Quality

![](images/f326556685459524cffada3b0d013101a6c6fdc1b22be5293087c79a1c06dd33.webp)

Figure 6: Temporal replay quality across different time ranges. We divide each replay video into five consecutive 10-second temporal segments and evaluate PSNR separately for each segment. These results indicate that our method maintain more faithful visual replay over long-horizon rollouts, with a smaller degradation as time progresses.

**WorldArena leaderboard.** Despite using only a 2B-parameter backbone, GE-Sim 2.0 attains the top overall score on the public WorldArena leaderboard, outperforming both dedicated robotic world models (Ctrl-World, DreamDojo, GigaWorld, ABot in its text and action variants) and substantially larger closed-source general video generators including Sora and Veo. This suggests that domain-specific training on diverse, action-grounded robot data is more important for manipulation simulation than raw model scale alone.

**Per-task replay metrics.** Table 2 reports replay quality averaged over the six tasks, separately for the head camera and for the joint multi-view configuration. GE-Sim 2.0 dominates across all five metrics in both views. On the head view, it improves PSNR by $+3.96$ dB over Ctrl-World and $+5.67$ dB over DreamDojo, halves FID (32.3 vs. 62.7), and reduces FVD by more than a factor of two (481 vs. 1084). On the considerably harder multi-view setting, where temporal coherence must hold simultaneously across head, left-wrist, and right-wrist cameras, the improvement is even more pronounced: $-31.9$ FID and $-2.5\times$ FVD relative to Ctrl-World, while DreamDojo did not produce comparable multi-view outputs. The same ranking holds task by task: GE-Sim 2.0 is the best simulator on every individual task across all five metrics. The consistent improvement across benchmarks and all task subsets indicates that the quality gains are broad-based rather than artefact-specific.

**Long-horizon temporal robustness.** We further compare GE-Sim 2.0 against Ctrl-World and DreamDojo on visual stability over long-horizon rollouts. The aggregate replay metrics above average over the full 50-second rollout and can mask whether visual quality remains stable as the number of autoregressive chunks grows. To probe this, we divide each replay video into five consecutive 10-second segments and report PSNR per segment (Figure 6). The two views tell the same story. On the head view, GE-Sim 2.0 decays from $24.84$ to $21.08$ dB, a swing of under $4$ dB across the full rollout, while Ctrl-World and DreamDojo drop sharply after the first segment and end at $16.16$ and $15.44$ dB, nearly $5$ dB below ours. On the harder multi-view setting, GE-Sim 2.0 stays above $19.4$ dB throughout, whereas Ctrl-World falls to the $15$ dB range by the second segment and continues to decline. The shape of the curves matters as much as the absolute gap: GE-Sim 2.0 flattens after the first segment while the baselines keep degrading, so the advantage widens as rollouts get longer. This long-horizon stability is precisely what a simulator needs for closed-loop evaluation, and we attribute it to the large-scale real-robot retraining, the memory-frame augmentation, and the random-stride training of §3.5.

|  | Head View | Multi-View |  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-6(lr)7-11 Method | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | FID$\downarrow$ | FVD$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | FID$\downarrow$ | FVD$\downarrow$ |
| Ctrl-World \[22\] | 19.09 | 0.786 | 0.296 | 62.70 | 1083.7 | 16.65 | 0.735 | 0.407 | 56.85 | 1527.5 |
| DreamDojo \[18\] | 17.38 | 0.728 | 0.353 | 79.82 | 1155.0 | — | — | — | — | — |
| GE-Sim 2.0 (ours) | **23.05** | **0.846** | **0.145** | **32.28** | **481.3** | **20.80** | **0.796** | **0.217** | **24.92** | **613.5** |

Table 2: **Replay visual quality** averaged over six manipulation tasks. GE-Sim 2.0 outperforms both robotic world model baselines on all five metrics, in both single-view and multi-view settings. Best in **bold**; “—” denotes no comparable multi-view output.

![](images/235eb0e5c043eb130f8020ad0c8203ef30101d1c05ac9d3374d90733d255788d.webp)

Figure 7: **WorldArena leaderboard.** GE-Sim 2.0 achieves the top overall score on the WorldArena benchmark, outperforming prior robotic world models and closed-source general video generators.

## 4.2 Closed-Loop Policy Consistency

Replay fidelity does not by itself imply that a world model can serve as a policy simulator. In closed-loop use, small errors in visual state, proprioceptive state, or contact evolution can change the policy’s subsequent actions and lead to different task outcomes. We therefore run the same $\pi_{0.5}$ policy inside each world model and compare the resulting simulated outcomes with physical-robot outcomes under matched task settings.

**Task-level success-rate alignment.** Figure 8 compares the real-robot success rate with the success rate measured inside each world model across the six tasks. Each marker denotes one task, and the diagonal indicates perfect agreement. GE-Sim 2.0 with state conditioning shows the closest task-level alignment: its fitted trend has a slope close to one with a small negative offset, suggesting that it better preserves the relative task difficulty observed on the real robot. In contrast, removing state conditioning weakens this correspondence, yielding a shallower trend and a positive offset. Ctrl-World shows the largest mismatch, with a similarly shallow slope but a negative offset, indicating a tendency to underestimate policy success across tasks.

This result shows that state-aware simulation improves aggregate closed-loop calibration. The remaining gaps are most visible on contact-sensitive tasks such as *Pull out plug* and *Command grasp & release*, where small errors in grasp state, contact timing, or object interaction can alter the downstream policy rollout. Thus, task-level success alignment provides a coarse but important measure of whether the simulator preserves real-world policy performance trends.

![](images/b6770f08244e60bf0cab770783882eab6dbbbb38504df0a3bbd0065de167ea99.webp)

Figure 8: **World-model success-rate alignment with real-robot outcomes.** We compare the task success rates measured in the real world and those predicted by different world models under closed-loop policy rollouts. Each marker denotes one manipulation task, while different dashed lines correspond to Ctrl-World, our model without state conditioning, and our full model with state conditioning. The gray dashed line indicates perfect agreement (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>y</mi><mo>=</mo><mi>x</mi></mrow><annotation encoding="application/x-tex">y=x</annotation></semantics></math>) between world-model and real-world success rates. Compared with Ctrl-World, our models show stronger alignment with real-world policy performance, and state conditioning further improves the consistency between simulated and physical outcomes.

**Episode-level outcome agreement.** Task-level success rates can still hide case-level mismatches: two simulators may have similar marginal success rates while predicting success on different initial conditions. We therefore additionally evaluate closed-loop agreement as an episode-level binary prediction problem, where a simulated success or failure is compared with the corresponding physical-robot outcome.

Figure 10 reports the per-task confusion matrices for the three world models, and summarizes accuracy, precision, and recall. Accuracy measures the fraction of matched simulated and real outcomes, precision measures how often simulated successes are real successes, and recall measures how many real successes are recovered by the simulator. GE-Sim 2.0 with state conditioning obtains the best average accuracy and recall: accuracy improves from $0.63$ for Ctrl-World and $0.74$ without state conditioning to $0.81$, while recall improves from $0.25$ and $0.67$ to $0.82$. The large recall gain indicates that the state-conditioned simulator is substantially better at preserving episodes where the real policy succeeds, rather than only matching the marginal success frequency.

The task-wise confusion matrices reveal both strengths and limitations. GE-Sim 2.0 recovers more true-positive outcomes on tasks such as *Fold towels*, *Borrow flame*, and *Clean mirror stains*, but false positives and false negatives remain on contact-rich tasks. These errors suggest that fine-grained contact state and long-horizon state accumulation are still challenging. Overall, the task-level and episode-level results together support GE-Sim 2.0 as a more faithful closed-loop evaluation environment than the compared baselines.

## 4.3 World Judge: Reward Quality

Beyond rendering rollouts, GE-Sim 2.0 must also *score* them: closed-loop policy evaluation and reward-driven learning require machine-verifiable success signals. We evaluate our world judge against a strong general VLM baseline, Qwen3.5-122B, on two complementary inputs: simulated rollouts (*WM*), which is the operating mode used at policy-evaluation time, and ground-truth videos (*GT*), which probes upper-bound reward accuracy without simulator-induced artifacts. Both models receive the same per-frame multi-image input for a fair comparison.

Table 3 summarizes the results. On WM rollouts, our world judge reaches $79\%$ accuracy versus $60\%$ for Qwen ($+19$ pp), and reduces event distance from $57.8$ to $28.2$ frames. The advantage carries over to GT videos: $87\%$ versus $58\%$ ($+29$ pp), with event distance reduced from $64.7$ to $15.7$ frames. The accuracy ranking holds on five of the six tasks; the only exception is *Command grasp & release*, a task dominated by discrete object-grasping events that a general VLM is comparatively well suited to recognize. Qwen further fails outright to estimate success frames on *Clean mirror stains*, a task whose success criterion involves subtle appearance changes rather than discrete object events. The remaining gaps on *Pour water* and *Borrow flame* point to the difficulty of detecting small-scale visual signals such as liquid level and flame transfer, which remains an open challenge for task-aware reward models. The gap between WM-mode and GT-mode accuracy ($\sim8$ pp) reflects the share of error attributable to simulator artifacts rather than inherent task ambiguity, and is small enough that reward signals from GE-Sim 2.0 remain reliable for policy assessment.

|  | Ours | Qwen3.5-122B-A10B |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5(lr)6-9 | WM | GT | WM | GT |  |  |  |  |
| Task | acc$\uparrow$ | dist$\downarrow$ | acc$\uparrow$ | dist$\downarrow$ | acc$\uparrow$ | dist$\downarrow$ | acc$\uparrow$ | dist$\downarrow$ |
| Borrow flame | **.96** | **37.0** | **.95** | **24.4** | .71 | 96.5 | .70 | 115.3 |
| Clean mirror stains | **.82** | **9.3** | **.90** | **12.4** | .50 | — | .50 | — |
| Command grasp & release | .72 | **7.8** | .80 | **4.0** | **.81** | 38.7 | **.85** | 43.4 |
| Fold towels | **.65** | **13.0** | **.60** | **9.5** | .63 | 38.0 | .50 | 30.5 |
| Pour water | **.90** | 61.4 | **1.00** | 26.2 | .55 | **22.0** | .35 | **13.0** |
| Pull out plug | **.80** | **24.2** | **.95** | **7.5** | .55 | 34.0 | .60 | 17.0 |
| **Average** | **.79** | **28.2** | **.87** | **15.7** | .60 | 57.8 | .58 | 64.7 |

Table 3: **World judge quality**: success-classification accuracy (*acc*) and event distance in frames (*dist*) on world-model rollouts (*WM*) and ground-truth videos (*GT*). Our world judge reports consensus predictions; Qwen produces a single per-video prediction. “—” denotes that the model failed to identify a success frame. Our world judge outperforms the general VLM baseline by a large margin on most tasks.

![](images/b28eb82d4fbede1bf0deaaa9f546c1c3af5db0f1dfc82a3507fbfd7698991d20.webp)

Figure 9: **Policy improvement with WM-filtered behavior cloning.** success rates of the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0.5</mn></msub><annotation encoding="application/x-tex">\pi_{0.5}</annotation></semantics></math> policy before and after augmenting the original training data with filtered synthetic trajectories generated by GE-Sim 2.0. For each task, we run the policy inside the world model, score the generated rollouts with our reward model, retain high-reward trajectories, and mix them with the original behavior cloning data for policy training. WM-filtered BC consistently improves policy success rates across all evaluated contact-rich manipulation tasks.

## 4.4 WM-Based Filtered Behavior Cloning

Beyond evaluation, GE-Sim 2.0 can also be used as a data-generation engine for policy improvement. As a proof of concept, we run $\pi_{0.5}$ inside GE-Sim 2.0, score the generated rollouts with the world judge, retain trajectories whose reward exceeds a per-task threshold, and mix the retained trajectories with the original behavior-cloning data. Due to the cost of physical-robot evaluation, we evaluate this procedure on three representative tasks covering liquid handling, deformable-object manipulation, and fine-force interaction.

Figure 9 reports real-robot success rates before and after adding the filtered world-model data. WM-filtered BC improves success from $0.40$ to $0.55$ on *Pour water*, from $0.40$ to $0.50$ on *Fold towels*, and from $0.45$ to $0.65$ on *Pull out plug*. The average success rate increases from $0.417$ to $0.567$, corresponding to an absolute gain of $0.150$. These results indicate that GE-Sim 2.0 can produce synthetic rollouts that are useful not only for evaluation, but also for improving downstream policy learning after reward-based filtering.

![](images/493bf8eba56c23cc96868007b1b6be32d7c1a93d686fa847e3244030167286b8.webp)

Figure 10: Confusion matrices evaluating the agreement between closed-loop world-model simulations and physical-robot outcomes for binary task success/failure. Compared with Ctrl-World, our model achieves higher true-positive rates, suggesting better preservation of real-world task success patterns, especially in contact-rich scenarios.

## 4.5 Ablation Studies

We isolate the contribution of two key components of GE-Sim 2.0. The proprioceptive state expert is evaluated through closed-loop sim-to-real agreement, while the specialist world judge is evaluated through reward-prediction accuracy and event localization.

**Proprioceptive state expert.** We evaluate the impact of the proprioceptive state expert by comparing closed-loop world-model rollouts with and without it against real robot outcomes, using binary task success/failure. As shown in Figure 10, removing the state expert reduces the average episode-level accuracy from $0.81$ to $0.74$ and recall from $0.82$ to $0.67$, while precision remains largely unchanged. The confusion matrices highlight that including the state expert substantially improves the model’s ability to correctly recover true-positive outcomes, particularly for contact-rich tasks such as *Fold towels* and *Pull out plug*.

The gains are most pronounced on tasks that require accurate state tracking across multiple action chunks, such as *Fold towels*, *Borrow flame*, and *Clean mirror stains*. These tasks involve fine-grained arm motion, contact maintenance, or long-horizon accumulation, where the robot’s actual joint state can deviate from the commanded action due to compliance and contact forces. Feeding back the decoded proprioceptive state helps prevent this drift from compounding during autoregressive rollout.

A small reversal appears on *Command grasp & release*, where the model without state conditioning obtains slightly higher accuracy, suggesting that this task is less dependent on precise joint-state recovery and more dominated by coarse visual progress. Overall, the ablation confirms that the proprioceptive state expert improves closed-loop consistency by providing policy-relevant state feedback beyond action-conditioned video prediction alone.

**Specialist vs. general-purpose reward model.** Replacing our world judge with the Qwen3.5-122B VLM (Table 3) reduces WM-mode accuracy by $19$ pp and increases event distance by $30$ frames, with similar gaps on GT videos. Qwen further fails to identify a success frame on *Clean mirror stains*, indicating that prompting a general VLM is not a robust substitute for a task-aware specialist judge. Together, these results justify the small specialist reward head as a core component of the closed-loop simulator.

# 5 Conclusion

We presented GE-Sim 2.0, a step from a “view-only” video world simulator toward an omni world simulator for robotic manipulation. On top of the action-conditioned video generation framework of Genie Envisioner, retrained on thousands of hours of real-robot data, three coordinated components close the loop: a proprioceptive state expert that decodes joint-space state from the video latents, a world judge that turns rollouts into machine-verifiable success signals, and a DMD-based acceleration framework that compresses multi-step diffusion into few-step inference. Together, they integrate visual simulation, proprioceptive state prediction, and reward assessment into a single efficient framework. On six long-horizon dual-arm tasks, GE-Sim 2.0 leads on both the WorldArena leaderboard and multi-view replay metrics, its closed-loop success rates agree with the real robot within 1 pp, the world judge clearly outperforms a strong general VLM, and filtered behavior cloning on its rollouts and rewards yields a 15 pp average gain on the real-robot policy. These results advance the video world simulator from a forward predictor into a closed-loop platform with built-in evaluation, offering a usable starting point for scalable evaluation and closed-loop learning of manipulation policies.

# 6 Looking Forward

GE-Sim 2.0 explores one viable instantiation of an omni world simulator, defining the components such a system should include and demonstrating competitive simulation on robotic manipulation. Moving toward a world simulator for general embodied AI leaves several directions open.

**Data and model scaling.**Our current focus is on methodology, and the foundation model is trained on dual-arm teleoperation and on-robot replay from a fixed embodiment. A general embodied world simulator will require extending to large-scale cross-embodiment, ego-view, and UMI-style data alongside broader manipulation video, with a systematic study of data- and model-scaling behavior. Pushing the foundation backbone is a core bottleneck on the path to general embodied simulation.

**From an external judge to a unified model.**The current world judge is an external module that suffices for task-success assessment. A longer-term form is to unify state decoding and success judgment into a single world model whose forward pass jointly produces future frames, proprioceptive state, and task-completion signals, removing the separate reward network and letting reward signals inherit the priors learned by the world model at scale.

**From offline filtered BC to online closed-loop learning.**Our experiments show that the rollouts and rewards of GE-Sim 2.0 can already improve a real-robot policy through filtered behavior cloning. A natural continuation is online policy learning and reinforcement learning inside the simulator, advancing the system from an evaluator and data filter into an environment for policy training. The closed-loop and ablation studies here are conducted with a single VLA policy family; validating GE-Sim 2.0 across a broader range of policies is a useful next step.

# 7 Acknowledgements

We thank Aogeliqiang Niyazi, Wei Xu, Wenhao Wang, Ruofei Niu, Jingyuan Wang, Xiongfeng Cai, Haoyu Cao, Cheng Jing, Pengfei Zhou, Donglin Yang, Liyan Zhang, Xiaoyun Hu, Feng Han, Chuankang Li, Sukai Wang, Yuxiang Yan, Jia Zeng, Yuehan Niu, Xuan Hu, and Jing Wu for their valuable support and contributions to this project.

## References

[1] Marcin Andrychowicz, Dwight Crow, Alex Ray, Jonas Schneider, Rachel Fong, Peter Welinder, Bob McGrew, Joshua Tobin, P. Abbeel, and Wojciech Zaremba. Hindsight experience replay. In *Neural Information Processing Systems*, 2017.

[2] Omer Bar-Tal, Hila Chefer, Omer Tov, Charles Herrmann, Roni Paiss, Shiran Zada, Ariel Ephrat, Junhwa Hur, Yuanzhen Li, Tomer Michaeli, Oliver Wang, Deqing Sun, Tali Dekel, and Inbar Mosseri. Lumiere: A space-time diffusion model for video generation. , 2024.

[3] A. Blattmann, Robin Rombach, Huan Ling, Tim Dockhorn, Seung Wook Kim, Sanja Fidler, and Karsten Kreis. Align your latents: High-resolution video synthesis with latent diffusion models. , pages 22563–22575, 2023.

[4] Jiayuan Gu, Fanbo Xiang, Xuanlin Li, Z. Ling, Xiqiang Liu, Tongzhou Mu, Yihe Tang, Stone Tao, Xinyue Wei, Yuan Yao, Xiao Yuan, Pengwei Xie, Zhiao Huang, Rui Chen, and Hao Su. Maniskill2: A unified benchmark for generalizable manipulation skills. , abs/2302.04659, 2023.

[5] Xingyu Lin, Yufei Wang, Jake Olkin, and David Held. Softgym: Benchmarking deep reinforcement learning for deformable object manipulation. , abs/2011.07215, 2020.

[6] Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. Vla-rl: Towards masterful and general robotic manipulation with scalable reinforcement learning. , abs/2505.18719, 2025.

[7] Viktor Makoviychuk, Lukasz Wawrzyniak, Yunrong Guo, Michelle Lu, Kier Storey, Miles Macklin, David Hoeller, N. Rudin, Arthur Allshire, Ankur Handa, and Gavriel State. Isaac gym: High performance gpu-based physics simulation for robot learning. , abs/2108.10470, 2021.

[8] Uriel Singer, Adam Polyak, Thomas Hayes, Xiaoyue Yin, Jie An, Songyang Zhang, Qiyuan Hu, Harry Yang, Oron Ashual, Oran Gafni, Devi Parikh, Sonal Gupta, and Yaniv Taigman. Make-a-video: Text-to-video generation without text-video data. , abs/2209.14792, 2022.

[9] MotuBrain Team, Chendong Xiang, Fan Bao, Haitian Liu, Hengkai Tan, Hongzhe Bi, James Li, Jiabao Liu, Jin-Li Pang, Kiro Jing, Louis Liu, Mengchen Cai, Rongxu Cui, Ruowen Zhao, Runqing Wang, Shuhe Huang, Yao Feng, Yinze Rong, Zeyuan Wang, and Jun-Yan Zhu. Motubrain: An advanced world action model for robot control. .

[10] Ruben Villegas, Mohammad Babaeizadeh, Pieter-Jan Kindermans, Hernan Moraldo, Han Zhang, Mohammad Taghi Saffar, Santiago Castro, Julius Kunze, and D. Erhan. Phenaki: Variable length video generation from open domain textual description. , abs/2210.02399, 2022.

[11] Fanbo Xiang, Yuzhe Qin, Kaichun Mo, Yikuan Xia, Bernie Hao Zhu, Fangchen Liu, Minghua Liu, Hanxiao Jiang, Yifu Yuan, He Wang, Li Yi, Angel X. Chang, Leonidas J. Guibas, and Hao Su. Sapien: A simulated part-based interactive environment. , pages 11094–11104, 2020.

[12] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. $\pi_0$: A vision-language-action flow model for general robot control. , 2024.

[13] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. Rt-1: Robotics transformer for real-world control at scale. , 2022.

[14] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control, 2023. , 1:2, 2024.

[15] Yuzhi Chen et al. Abot-physworld: Interactive world foundation model for robotic manipulation with physics alignment. , 2026. AMAP CV Lab.

[16] Google DeepMind. Veo 3: A text-to-video generation system. Technical report, Google DeepMind, 2025.

[17] Danny Driess, Fei Xia, Mehdi SM Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, et al. Palm-e: An embodied multimodal language model. , 2023.

[18] Shenyuan Gao, William Liang, Kaiyuan Zheng, Ayaan Malik, Seonghyeon Ye, Sihyun Yu, Wei-Cheng Tseng, Yuzhu Dong, Kaichun Mo, Chen-Hsuan Lin, Qianli Ma, Seungjun Nah, Loic Magne, Jiannan Xiang, Yuqi Xie, Ruijie Zheng, Dantong Niu, You Liang Tan, K. R. Zentner, George Kurian, Suneel Indupuru, Pooya Jannaty, Jinwei Gu, Jun Zhang, Jitendra Malik, Pieter Abbeel, Ming-Yu Liu, Yuke Zhu, Joel Jang, and Linxi Fan. Dreamdojo: A generalist robot world model from large-scale human videos. , 2026.

[19] Generalist AI Team. Gen-0: Embodied foundation models that scale with physical interaction. <https://generalistai.com/blog/nov-04-2025-GEN-0>, November 2025. Blog post.

[20] Generalist AI Team. Gen-1: Scaling embodied foundation models to mastery. <https://generalistai.com/blog/apr-02-2026-GEN-1>, April 2026. Blog post.

[21] GigaWorld Team, Angen Ye, Boyuan Wang, Chaojun Ni, Guan Huang, Guosheng Zhao, Haoyun Li, Jiagang Zhu, Kerui Li, Mengyuan Xu, et al. Gigaworld-0: World models as data engine to empower embodied ai. , 2025.

[22] Yanjiang Guo, Lucy Xiaoyang Shi, Jianyu Chen, and Chelsea Finn. Ctrl-world: A controllable generative world model for robot manipulation. , 2025.

[23] D HO, J MONAS, JT REN, and C YU. 1x world model: evaluating bits, not atoms, 2025.

[24] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. $\pi_{0.5}$: a vision-language-action model with open-world generalization. , 2025.

[25] Stephen James, Zicong Ma, David Rovick Arrojo, and Andrew J Davison. Rlbench: The robot learning benchmark & learning environment. , 5(2):3019–3026, 2020.

[26] Yuxin Jiang, Shengcong Chen, Siyuan Huang, Liliang Chen, Pengfei Zhou, Yue Liao, Xindong He, Chiming Liu, Hongsheng Li, Maoqing Yao, and Guanghui Ren. Enerverse-ac: Envisioning embodied environments with action condition. , 2025.

[27] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. Openvla: An open-source vision-language-action model. , 2024.

[28] Anthony Liang, Yigit Korkmaz, Jiahui Zhang, Minyoung Hwang, Abrar Anwar, Sidhant Kaushik, Aditya Shah, Alex S. Huang, Luke Zettlemoyer, Dieter Fox, Yu Xiang, Anqi Li, Andreea Bobu, Abhishek Gupta, Stephen Tu, Erdem Bıyık, and Jesse Zhang. Robometer: Scaling general-purpose robotic reward models via trajectory comparisons. In *Robotics: Science and Systems (RSS)*, 2026.

[29] Yue Liao, Pengfei Zhou, Siyuan Huang, Donglin Yang, Shengcong Chen, Yuxin Jiang, Yue Hu, Jingbin Cai, Si Liu, Jianlan Luo, Liliang Chen, Shuicheng Yan, Maoqing Yao, and Guanghui Ren. Genie envisioner: A unified world foundation platform for robotic manipulation. , 2025.

[30] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. Libero: Benchmarking knowledge transfer for lifelong robot learning. , 36:44776–44791, 2023.

[31] Oier Mees, Lukas Hermann, Erick Rosete-Beas, and Wolfram Burgard. Calvin: A benchmark for language-conditioned policy learning for long-horizon robot manipulation tasks. , 7(3):7327–7334, 2022.

[32] NVIDIA, Niket Agarwal, Arslan Ali, Maciej Bala, et al. Cosmos world foundation model platform for physical ai. , 2025.

[33] OpenAI, Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Li Jing, David Schnurr, Joe Taylor, Troy Luhman, Eric Luhman, Clarence Ng, Ricky Wang, and Aditya Ramesh. Video generation models as world simulators. <https://openai.com/research/video-generation-models-as-world-simulators>, 2024.

[34] Qwen Team. Qwen3.5: Accelerating productivity with native multimodal agents, February 2026.

[35] Yu Shang, Zhuohang Li, Yiding Ma, Weikang Su, Xin Jin, Ziyou Wang, Lei Jin, Xin Zhang, Yinzhou Tang, Haisheng Su, Chen Gao, Wei Wu, Xihui Liu, Dhruv Shah, Zhaoxiang Zhang, Zhibo Chen, Jun Zhu, Yonghong Tian, Tat-Seng Chua, Wenwu Zhu, and Yong Li. Worldarena: A unified benchmark for evaluating perception and functional utility of embodied world models. , 2026.

[36] Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, et al. Octo: An open-source generalist robot policy. , 2024.

[37] Emanuel Todorov, Tom Erez, and Yuval Tassa. Mujoco: A physics engine for model-based control. In *2012 IEEE/RSJ international conference on intelligent robots and systems*, pages 5026–5033. IEEE, 2012.

[38] Yixuan Wang, Rhythm Syed, Fangyu Wu, Mengchao Zhang, Aykut Onol, Jose Barreiros, Hooshang Nayyeri, Tony Dear, Huan Zhang, and Yunzhu Li. Interactive world simulator for robot policy training and evaluation. , 2026.

[39] Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Fredo Durand, and William T Freeman. Improved distribution matching distillation for fast image synthesis. , 37:47455–47487, 2024.

[40] Y Zhu et al. Vima: General robot manipulation with multimodal prompts. In *International Conference on Learning Representations (ICLR)*, 2023.

[41] Fangqi Zhu, Hongtao Wu, Song Guo, Yuxiao Liu, Chilam Cheang, and Tao Kong. Irasim: Learning interactive real-robot action simulators. , 2024.

# 8 Appendix

## 8.1 Memory-Frame Augmentation Details

This section provides the augmentation settings referenced in Section 3.2. At inference, memory frames come from the model’s own rollouts and drift away from the clean memory frames seen during training. We apply three types of perturbations to memory-frame latents at training time, all gated by an outer activation probability of $0.8$. *Progressive noise mixing* mixes Gaussian noise into the memory latents along the time axis, with a per-frame activation probability of $0.5$ and a per-frame perturbation scale of $\sigma_{\text{mem}} = 0.2$; a separate first-frame perturbation is activated with probability $0.2$ at scale $\sigma_{\text{first}} = 0.5$. *Local Gaussian blur* is applied with probability $0.5$, using a kernel size drawn from $[1, 5]$ and $\sigma$ drawn from $[0.1, 1.3]$, restricted to a connected-component mask covering roughly $20\%$ of the frame. *Multi-view-synchronized color jitter* is applied with probability $0.3$, sharing the same jitter across all camera views to keep lighting and color statistics consistent across head and wrist views.

## 8.2 Proprioceptive State Expert Details

**History-state augmentation.** The two perturbations referenced in Section 3.3 are applied independently, each with probability $0.5$. The *delta-index shift* shifts the entire history delta index by an integer $\Delta \sim \mathrm{Uniform}\{-3, \ldots, -1, 1, \ldots, 3\}$ and clips it to the valid range, simulating a one- to three-frame temporal misalignment between the policy and the simulator. The *temporal resampling* downsamples the history segment from $n_{\text{prev}}$ to $n_{\text{prev}} - 1$ frames and linearly interpolates it back to $n_{\text{prev}}$, acting as a low-pass distortion that preserves the long-term trend while removing single-frame detail. Both perturbations are disabled at validation time.

## 8.3 DMD2 Acceleration Details

This section provides the implementation details referenced in Section 3.5. The teacher is the vision expert from the main training stage and is frozen throughout. The student and the fake-score critic are both initialized from the teacher. The student targets 4 inference steps, with the actual number of denoising steps randomized between 1 and 4 during training so that one- to few-step inference is supported.

We update the student once every 5 steps and the critic on the remaining four, with a single-step warmup before the first student update. The critic loss is weighted by $1/\sigma^2$. The student is trained with the fixed sigma schedule $[1.0, 0.9375, 0.8333, 0.625]$, concentrated near full noise. During generator updates we shift the sigma distribution toward medium-to-high noise (shift = 3) to avoid wasted near-zero-noise batches; during critic updates we shift it further toward $\sigma \approx 1$ (shift = 5). The student is optimized with AdamW ($\beta_2 = 0.999$), weight decay $0.01$, and 100 warmup steps; the critic uses a smaller learning rate of $2 \times 10^{-6}$ with $\beta_1 = 0$, $\beta_2 = 0.999$, and weight decay $0.01$. No auxiliary flow-matching loss is added to the student.

## 8.4 Additional Qualitative Results

We provide additional qualitative comparisons across all six manipulation tasks. Figures 8.4, 8.4, 8.4, 8.4, and 8.4 show multi-view rollouts (head together with the left and right wrist cameras) comparing GE-Sim 2.0 against Ctrl-World on Command grasp & release, Clean mirror stains, Borrow flame, Fold towels, and Pull out plug. Figures 8.4, 8.4, 8.4, and 8.4 show head-view comparisons on Pour water, Command grasp & release, Borrow flame, and Clean mirror, the four tasks where DreamDojo also produces a comparable single-view output.

![](images/f482eda3f4f1fb4c50a40c2f0d1aab62bd11fcb7a087b896ae39366a5b88b408.webp)

Figure 11: Command grasp & release (Multi-View).

![](images/a2ea5ec56979c7ec7ca30e108e5a460149fea32484cdeb7764dd7daf706e0eff.webp)

Figure 12: Clean mirror stains (Multi-View).

![](images/d96595e383a38e543452195183a54d59dfed6e1f4e498e666e37b88b27fcf7c4.webp)

Figure 13: Borrow flame (Multi-View).

![](images/fbdfca7f2b11199f76df931d7ea21283c3bedd97b518c7623a9bde54d161c8d9.webp)

Figure 14: Fold towels (Multi-View).

![](images/2e2f35897174520f92615c062ab6bac3246d199c897740ab49196af6602740af.webp)

Figure 15: Pull out plug (Multi-View).

![](images/6786fb905549ca0def38c1e568f2b94ca8c737c27a0d374ab4b2dab057abc1b7.webp)

Figure 16: Pour water (Head-View).

![](images/1a52550fc1d65cab4759065369fc49b821c40ae28ea0889ceba712c869fe008a.webp)

Figure 17: Command grasp & release (Head-View).

![](images/d9594d94e00a9c076aae1cc2d4a5cf987250b8d6ba65a79c012a5acb7284cf8b.webp)

Figure 18: Borrow flame (Head-View).

![](images/0d805d132fb70851d69e473438537e749929ee3671cf1de5dc38a9a160c75f9c.webp)

Figure 19: Clean mirror (Head-View).

![](images/12a0937b145a42152d0346a5f1da51fdd0350bee6e902ee7c832cedc2ce1eff5.webp)

Figure 20: More results - GE-Sim 2.0.

![](images/2fbf44ee29426dd688a846c46e1fa5d27cbccc82e3e10b139411f5acb1037883.webp)

Figure 21: More results - GE-Sim 2.0.
