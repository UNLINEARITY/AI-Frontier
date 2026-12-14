---
id: qwen:qwen-vla-unifying-vision-language-action-modeling-across-tasks-environments-and-robot-embodiments
title: Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments
source_url: https://arxiv.org/abs/2605.30280v2
source_sha256: f6aabca8b80fab2605050749cc2e2c4c02d888c11dce6729310f030072a82b0d
arxiv_id: 2605.30280
arxiv_version: v2
arxiv_eprint_sha256: 41e1119018df854bf2aa74ea136506b6f9758ddedcb43f92dc002d3c74f6316e
arxiv_main_tex: colm2024_conference.tex
---
# Qwen-VLA: Unifying Vision-Language-Action Modeling across Tasks, Environments, and Robot Embodiments

**Qwen Team**

**Abstract**

Embodied intelligence is often studied through specialized models, each designed for a single scenario or task, such as manipulation and navigation, leading to fragmented capabilities and limited generalization across diverse tasks, environments, and robot embodiments. In this work, we investigate whether these heterogeneous embodied decision-making problems can be unified within a single vision-language-action model. We present Qwen-VLA, a unified embodied foundation model that extends Qwen’s vision-language modeling stack from perception, understanding and reasoning to continuous action and trajectory generation through a DiT-based action decoder. Our approach adopts a large-scale joint pretraining recipe over diverse data sources, including robotics manipulation trajectories, human egocentric demonstrations, synthetic simulation data, vision-and-language navigation data, trajectory-centric supervision, and auxiliary vision-language data. To support multiple robot platforms within a shared model, we introduce embodiment-aware prompt conditioning, where robot-specific textual descriptions are prepended to specify the current embodiment and control convention. We further cast manipulation, navigation, and trajectory prediction into a unified action-and-trajectory prediction framework, enabling transferable visual grounding, spatial reasoning, and continuous action generation across robot morphologies, task families, and environments. Experiments on manipulation, navigation, and trajectory-centric benchmarks show that Qwen-VLA supports embodied control across task families and robot embodiments, with consistent multi-task performance and out-of-distribution generalization across variations in scene layout, background, lighting, object configuration, and robot embodiment. As a unified generalist policy, Qwen-VLA-Instruct simultaneously achieves 97.9% on LIBERO, 73.7% on Simpler-WidowX, 86.1/87.2% on RoboTwin-Easy/Hard, 69.0% OSR on R2R, and 59.6% SR on RxR, while further attaining 76.9% average OOD success in real-world ALOHA experiments and 26.6% zero-shot success rate on DOMINO dynamic manipulation.

![](images/030186836c2d615a329753c1125d08185b53d4c5d689ecef8f128421e52a72bc.webp)

Figure 1: Overview of Qwen-VLA, a unified embodied model trained on mixed manipulation, navigation, and vision-language understanding data to generate both robot actions and textual responses.

# 1 Introduction

Embodied intelligence \[98, 62\] aims to build agents that can perceive the physical world, understand natural-language instructions, reason over spatial and temporal context, and execute actions to accomplish goals. Recent progress in vision-language models (VLMs) \[2, 68, 80, 8, 69\] has substantially improved open-world visual understanding and language grounding, while diffusion- or flow-based policies \[10, 11, 36\] have shown strong potential for modeling continuous, high-dimensional robot actions. However, most existing embodied systems \[61, 54, 88\] remain specialized to a narrow task family, robot embodiment, or evaluation setting. Manipulation models \[36\] are often trained for tabletop or dexterous control, and navigation models \[92, 93, 16\] are designed around waypoint or action prediction in indoor environments. This fragmentation limits transfer across tasks, environments, and embodiments, and makes it difficult to scale embodied learning in the same way as general-purpose vision-language pretraining.

A central challenge is that embodied decision-making problems appear heterogeneous on the surface. Robot manipulation may require predicting end-effector poses \[10, 95, 94\], joint positions \[29, 61\], gripper states, or dexterous-hand configurations \[54\]; navigation may require predicting waypoints or discrete movement decisions \[60, 82, 84\]; egocentric human demonstrations may provide wrist and hand trajectories rather than robot control signals. These tasks also differ in observation format, control frequency, prediction horizon, action dimensionality, and evaluation protocol. Nevertheless, they share a common computational structure: an embodied agent must condition on visual observations, language instructions, and embodiment-specific constraints, then predict future actions or trajectories that are physically and semantically aligned with the task. This observation motivates a unified formulation for embodied modeling. We leverage this insight to design a joint pretraining framework that absorbs manipulation, navigation, egocentric human demonstrations, and vision-language reasoning into a single vision-language-action model. The resulting model generalizes across embodiments and task settings.

In this work, we present **Qwen-VLA**, a unified vision-language-action model for heterogeneous embodied decision-making. Qwen-VLA is built upon Qwen3.5-4B, a natively multimodal backbone from Qwen families that has demonstrated state-of-the-art performance across a wide range of vision-language benchmarks. The backbone brings strong fine-grained visual perception, robust referential grounding, multilingual instruction following, and structured reasoning capabilities, which are critical for embodied tasks that require interpreting spatial relations, identifying referred objects, and following complex multi-step instructions. On top of the backbone, we attach a DiT-based flow-matching action decoder that specializes in fine-grained continuous action generation. Instead of designing separate output heads or task-specific architectures for different embodiments, Qwen-VLA represents manipulation actions, navigation waypoints, and human egocentric motions in a shared action-and-trajectory prediction space. This design allows a single model to absorb supervision from diverse embodied datasets while preserving a unified inference interface.

A key component of Qwen-VLA is large-scale joint pretraining over diverse embodied and vision-language data. Our pretraining mixture includes robot manipulation trajectories, human egocentric demonstrations, synthetic simulation trajectories, vision-and-language navigation data, spatial grounding data, autonomous-driving VQA, fine-grained embodied action captions, and general vision-language data. This mixture is designed to cover both low-level motor priors and high-level semantic reasoning. Robot trajectories provide direct action supervision, egocentric human data supplies scalable real-world manipulation priors, navigation data introduces long-horizon instruction following and exploration, synthetic simulation improves controllability and out-of-distribution coverage, and vision-language data, i.e., selectively sampled for embodied-relevant capabilities such as spatial reasoning, referential grounding, and instruction following, preserves and strengthens the backbone’s perception and reasoning foundations for downstream embodied tasks.

To enable cross-embodiment learning, we introduce **embodiment-aware prompt conditioning**. Each training example is prepended with a textual description of the current embodiment, including the robot platform, arm configuration, control convention, control frequency, and prediction horizon. The prompt serves as the sole interface through which the model is informed of embodiment-specific control semantics. Combined with a unified action representation, this allows the same action decoder to handle different control modes, action dimensions, and temporal horizons without changing model architecture. As a result, Qwen-VLA can learn shared visual grounding and spatial reasoning capabilities across heterogeneous embodiments while still respecting platform-specific action conventions.

Training such a model is non-trivial because the VLM backbone and action decoder enter optimization in asymmetric states: the backbone already possesses general-purpose vision-language representations from large-scale pretraining, while the DiT action decoder is randomly initialized. Naively launching multimodal joint training from this point can waste computation on vision-independent decoder learning and destabilize the pretrained representations. We therefore adopt a staged training recipe grounded in a compression view of action learning. A language instruction such as “pick up the red cup” together with an embodiment prompt compactly encodes the task intent in a handful of tokens, yet the corresponding action trajectory may span hundreds of high-dimensional joint-position values. Bridging this dimensionality gap is a structured decompression problem, and our first training stage, i.e., **text-to-action DiT pretraining (T2A)**, teaches the decoder to serve as a language-conditioned action decompressor before any visual input is introduced. Once this compressed action prior is in place, continued pretraining grounds it in visual observations, supervised fine-tuning specializes it for downstream tasks, and reinforcement learning optimizes closed-loop task success. This recipe separates action-prior compression, visual grounding, task specialization, and success-driven refinement into distinct stages.

We evaluate Qwen-VLA across multiple embodied settings, including robot manipulation, vision-and-language navigation, out-of-distribution generalization, and cross-embodiment transfer. The evaluation is designed not only to measure in-domain task success, but also to test whether a unified model can generalize under changes in object layout, lighting, background, language instruction, sensor noise, and robot embodiment. Empirically, our results show that large-scale joint pretraining over heterogeneous embodied data yields strong multi-task performance and improves robustness beyond narrow specialist training. These findings support the view that manipulation, navigation, and trajectory-centric embodied tasks can be treated as different manifestations of a shared action-and-trajectory prediction problem.

Our contributions are summarized as follows:

- We introduce **Qwen-VLA**, a unified vision-language-action model that formulates manipulation, navigation, and egocentric action modeling within a shared action-and-trajectory space. Built on the Qwen3.5-4B vision-language backbone with a DiT-based flow-matching policy head, Qwen-VLA supports embodied control across multiple robot platforms and task families.

- We construct a large-scale joint pretraining mixture over heterogeneous data sources, including manipulation trajectories from multiple robots, egocentric human demonstrations, synthetic simulation, navigation, and curated vision-language data. We further propose embodiment-aware prompt conditioning that unifies diverse robot platforms, control conventions, and prediction horizons in one model without separate per-embodiment policies.

- We design a progressive training recipe that includes action pretraining, multimodal continued pretraining, supervised fine-tuning, and reinforcement learning to build a strong policy model that bridges the gap between discrete vision-language tokens and continuous action trajectories, improving both training stability and downstream transfer.

- We evaluate Qwen-VLA across manipulation, navigation, out-of-distribution robustness, and cross-embodiment generalization benchmarks. The results show that co-training and progressive learning improve multi-task performance under scene, object, lighting, and embodiment shifts.

# 2 Unified Embodied Model

## 2.1 Problem Formulation

We study a broad family of embodied decision-making tasks, including robot manipulation, vision-and-language navigation, trajectory prediction, and human egocentric action modeling. We propose to address these tasks within a unified embodied model, motivated by their shared computational structure: despite differences in output format and evaluation protocol, all tasks require an agent to ground language in visual observations, reason over spatial and temporal context, and predict future actions or trajectories.

We formulate all tasks in a unified conditional prediction framework. At time step $t$, the model receives a visual context $o_{t}$, a language instruction $x$, an embodiment description $e$, and an optional task identifier $z$. Here, $o_{t}$ may consist of one or multiple image frames, video observations, or history windows; $x$ specifies the task instruction; $e$ is a textual prompt describing the current robot platform and control convention; and $z$ identifies the task family when needed. The model is trained to predict a target sequence $y_{t:t+H-1}$ over a prediction horizon $H$: $$p_\theta(y_{t:t+H-1} \mid o_{t}, x, e, z).$$

The target sequence $y_{t:t+H-1}$ is task-dependent but represented in a unified action-and-trajectory space. For manipulation tasks, it corresponds to future robot actions like end-effector positions; for navigation tasks, it represents navigation decisions or waypoints; for trajectory-centric tasks such as autonomous driving or motion forecasting, it denotes the precise future spatial trajectory of the agent or surrounding entities in continuous coordinate space; and for egocentric embodied data, it captures human body or hand motion trajectories represented in structured pose spaces such as MANO \[1\] or skeletal joint sequences. This unified formulation enables joint optimization across heterogeneous embodied datasets within a single model, facilitating transferable visual grounding, spatial reasoning, and action generation across task families. The formulation is also extensible along both the input and output axes: on the input side, augmenting the conditioning context $o_{t}$ with episodic memory or persistent state would enable long-horizon planning and failure recovery; on the output side, co-predicting future visual states alongside actions would unify action generation with world modeling, allowing the agent to anticipate the consequences of its actions.

## 2.2 Model Architecture

Our model comprises a vision-language backbone for high-level understanding and reasoning and a flow-matching action expert for fine-grained action generation.

#### Vision-language backbone.

We adopt Qwen3.5 \[69\] as the backbone. Qwen3.5 is a natively multimodal model trained with early vision-language fusion: visual tokens produced by a ViT with spatial merging are interleaved directly into the text token stream, enabling unified processing of images, videos, and language within a single transformer. Its hybrid attention design combines gated linear attention in the majority of layers with grouped-query softmax attention at regular intervals, allowing efficient encoding of long multimodal sequences while retaining full-precision global reasoning where needed.

#### Action expert.

We attach a single-stream DiT-style \[26\] flow matching policy as an action expert for predicting precise actions across both robot and human embodied data \[38, 17, 6, 10\]. The action expert concatenates VLM hidden states with a noisy action chunk into one sequence and processes them through joint self-attention with AdaLN timestep conditioning \[63\] and multi-section RoPE aligned with the backbone. This decoupled design lets the action expert specialize in fine-grained action generation and naturally handle the multimodality and high-frequency dynamics of embodied action distributions, while preserving the backbone’s pretrained capabilities. The expert is trained with a flow-matching objective \[51\] and produces action sequences via a few Euler integration steps at inference, enabling low-latency real-time control. In total, our action expert contains approximately 1.15B parameters: 16 DiT blocks account for the bulk (70.8M each, 1.13B combined), with the remaining parameters distributed among action projection MLPs that map between the raw action dimension and the DiT latent space (4.9M), a linear layer that transforms VLM hidden states to the DiT channel dimension (3.9M), timestep embedding (2.8M), and output AdaLN modulation (4.7M).

## 2.3 Embodiment-aware Prompt Conditioning

To support multiple robot embodiments within one shared model, we prepend a robot-specific textual prompt to each training example that describes the current platform, arm configuration, and control convention. The prompt follows the template:

> `The robot is {robot_tag} with {single arm / dual arms}[, waist][, and mobile base]. The control frequency is {FPS} Hz. Please predict the next {chunk_size} control actions to execute the following task: {ori_instruction}.`

The robot tag and optional modifiers (*waist*, *mobile base*) are set per embodiment; `FPS` and `chunk_size` reflect the dataset’s original control frequency and prediction horizon. Table 2 in Sec. 3.2 summarises the representative robot platforms covered by our pretraining corpus together with their arm configurations and action types.

## 2.4 Unified Action and Trajectory Representation

We unify the tensor interface and masking scheme, but do not force all embodiments into a single physical action semantic space. Each dataset preserves its native control convention, specified through the embodiment prompt and dataset-specific normalization. Concretely, each training sample contributes a target tensor $\mathbf{Y} \in \mathbb{R}^{H \times K}$, where $H$ is a fixed prediction horizon and $K$ is a fixed channel dimension shared across all control modes.

#### Control signal types.

We cover two families of continuous control signals. *Manipulation* signals include delta end-effector position ($\Delta x, \Delta y, \Delta z$), end-effector rotation expressed as Euler angles or quaternions, absolute joint positions, gripper aperture, and dexterous-hand joint angles. *Navigation trajectory* signals follow the VLN convention and are represented as $(\Delta x, \Delta y, \Delta\theta)$ per waypoint, encoding relative displacement and heading change in the ground plane. Despite their different physical semantics, both families are sequences of real-valued vectors predicted over a horizon, and are therefore treated identically by the action expert.

#### Channel layout.

A given control mode uses $c \leq K$ channels. These $c$ task-relevant values are placed in the *leading* $c$ dimensions of $\mathbf{Y}$, and the remaining $K - c$ dimensions are zero-padded. A per-channel binary mask $\mathbf{M} \in \{0,1\}^{H \times K}$ records which channels carry valid signals: $M_{h,k} = 1$ if and only if channel $k < c$ and time step $h$ falls within the task’s chunk length $H_{\text{task}} \leq H$. This scheme requires no embodiment-specific output heads; a single set of DiT parameters handles all control modes, with the mask preventing padded entries from influencing the gradient.

#### Task-aware conditioning.

Each training sample is prefixed with the embodiment-aware prompt described in Sec. 2.3, which specifies the robot platform, arm configuration, control frequency, and prediction horizon. For VLN samples the prompt analogously states the navigation convention and waypoint horizon. These prompt tokens are processed by the VLM backbone and their hidden states are concatenated with the noisy action chunk as input to the DiT, so the action expert is always conditioned on the precise control specification of the current sample without any architectural changes.

## 2.5 Training Objectives

We train the entire model end-to-end with a weighted sum of two objectives that cover continuous action generation and vision-language understanding.

#### Flow-matching action loss.

For all samples with continuous control targets (manipulation, VLN trajectory waypoints, and human egocentric data after action alignment), we supervise the action expert with a conditional flow-matching objective \[51\]. Given a clean target $\mathbf{Y}_0 \in \mathbb{R}^{H \times K}$ and noise $\mathbf{Y}_1 \sim \mathcal{N}(0, \mathbf{I})$, we form the linear interpolant $\mathbf{Y}_\tau = (1-\tau)\mathbf{Y}_0 + \tau \mathbf{Y}_1$ with $\tau \in [0,1]$, and train the expert $v_\theta$ to predict the conditional velocity field.

To avoid the gradient being dominated by padding, we apply a *per-channel, per-step* loss with two levels of averaging. For a sample whose control mode activates $c$ channels and $H_{\text{task}}$ time steps, let $\mathbf{M} \in \{0,1\}^{H \times K}$ be the validity mask defined in Sec. 2.4. We first compute the mean squared error for each active channel $k < c$: $$\begin{equation}
\ell_k = \frac{
    \displaystyle\sum_{h=1}^{H} M_{h,k}
    \left\| \bigl(v_\theta(\mathbf{Y}_\tau, \tau \mid o_{1:t}, x, e, z) - (\mathbf{Y}_1 - \mathbf{Y}_0)\bigr)_{h,k} \right\|_2^2
}{
    \displaystyle\sum_{h=1}^{H} M_{h,k}
},
\end{equation}$$ and then average uniformly over the $c$ active channels: $$\begin{equation}
\mathcal{L}_{\text{act}} = \mathbb{E}_{\tau,\mathbf{Y}_0,\mathbf{Y}_1} \left[ \frac{1}{c} \sum_{k=0}^{c-1} \ell_k \right].
\end{equation}$$ This two-level averaging ensures that each control dimension contributes equally to the gradient regardless of how many channels a given embodiment uses, and that padded positions are fully excluded. At inference, action chunks are produced by a few Euler integration steps from $\tau=1$ to $\tau=0$.

#### Vision-language loss.

To preserve and strengthen the multimodal capabilities of the backbone, we keep a standard next-token prediction loss on auxiliary vision-language data, fine-grained embodied action captions, autonomous driving VQA, and general VL pretraining corpora: $$\begin{equation}
\mathcal{L}_{\text{vl}} = - \sum_{i} \log p_\theta(w_i \mid w_{<i}, o_{1:t}),
\end{equation}$$ where $w_i$ are text tokens. This objective stabilizes language grounding under heavy embodied co-training and prevents catastrophic forgetting of perception and reasoning skills.

#### Joint objective.

The overall training loss is a weighted combination $$\begin{equation}
\mathcal{L} = \lambda_{\text{act}} \mathcal{L}_{\text{act}} + \lambda_{\text{vl}} \mathcal{L}_{\text{vl}},
\end{equation}$$ where the weights $\lambda_{\text{act}}, \lambda_{\text{vl}}$ are tuned to balance the gradient magnitudes of the two objectives. Within each mini-batch we mix samples from all task families according to a fixed sampling ratio, so that every optimization step jointly updates the backbone and the action expert with manipulation, VLN trajectory, and vision-language signals.

# 3 Large-Scale Joint Pretraining

## 3.1 Training Recipe

![](images/db182551a64cd15708a5f2ce2abb0f7931014b77f3726b0ca230cd8f06b17c87.webp)

Figure 2: Training recipe of Qwen-VLA. Stage I (T2A) trains the DiT action decoder to reconstruct actions from text alone, building a structured action prior without visual input. Stage II (CPT) unfreezes both modules to ground this prior in visual observations. Stage III (SFT) branches into multi-task and real-robot tracks, and Stage IV (RL) optimizes closed-loop task success via environment rewards.

A usable VLA model requires co-training a cognitive backbone and a motor decoder, a division of labor analogous to the complementary roles of the cerebrum and cerebellum in biological motor control. In practice, however, these two modules enter training in deeply asymmetric states: the VLM backbone is already strongly pretrained, while the DiT action decoder is randomly initialized. Naive joint training from this starting point is inefficient and unstable. The decoder has to learn several things at once: the shape of the action distribution, how to condition on language and embodiment, the flow-matching dynamics of its own parameterization, and how to ground actions in vision. At the same time, every step pays the cost of encoding images. Meanwhile, noisy gradients from a fresh decoder may perturb the pretrained backbone before the decoder has learned useful action structure.

Our staged recipe is motivated by a *compression* perspective on action learning. Raw action trajectories are dense, high-frequency, and embodiment-dependent: a single manipulation episode may contain thousands of joint-position values spread across dozens of degrees of freedom. Yet the underlying task intent is compactly captured by a language instruction (“pick up the red cup”) and an embodiment prompt specifying the robot platform and control convention. This description fits in a handful of tokens. There exists a vast dimensionality gap between this compressed task description and the full action signal; bridging it is a structured *decompression* problem.

We cast T2A as learning this decompression map. By withholding images and training the DiT solely on language-conditioned action prediction, we force the decoder to acquire a structured prior over the action space that is indexed entirely by language. This is more than a warm-start: the decoder learns how different linguistic descriptions select different regions of the action distribution, how embodiment prompts modulate the same task intent into platform-specific motor programs, and the temporal coherence and compositionality of full action trajectories at the sequence level, using only the compressed description. With this language-indexed action prior in place, subsequent multimodal training can focus its capacity on grounding the prior in concrete visual observations rather than learning action generation from scratch.

Based on this principle, we adopt a four-stage training recipe on top of a pretrained Qwen3.5 VLM backbone: (I) **text-to-action DiT pretraining (T2A)**, (II) **continued pretraining (CPT)**, (III) **supervised fine-tuning (SFT)** in two parallel branches, and (IV) **reinforcement learning (RL)**. Each stage is defined by the gap it closes in the one before it.

#### Stage I: Text-to-action DiT pretraining (T2A).

We freeze the VLM and train only the DiT, conditioning it on text and the embodiment prompt $e$ (Sec. 2.3), but deliberately withholding images. The decoder thus operates as a pure language-to-action decompressor: it must reconstruct high-dimensional action distributions from the compact linguistic encoding alone, without any visual shortcut. In doing so, T2A installs a structured action prior in which language selects the region of action space, the embodiment prompt specifies the platform-specific motor parameterisation, and the flow-matching dynamics govern the generative process before any image is introduced.

#### Stage II: Continued pretraining (CPT).

With the decoder warm-started, CPT focuses its multimodal capacity on exactly the problem that T2A could not address: grounding actions in visual observations and adapting the backbone to embodied perception. We unfreeze both modules and train on the heterogeneous mixture of Sec. 3.2, which deliberately combines simulation and real-robot trajectories so that the resulting checkpoint has seen both domains. This property is important for the post-training stages described below: SFT and RL can specialise toward either domain.

#### Stage III: Supervised fine-tuning (SFT).

While CPT provides broad cross-embodiment and cross-task coverage, downstream deployment benefits from aligning the model with curated, high-quality demonstrations drawn from the target task distribution. We branch SFT into two parallel tracks from the CPT checkpoint. The first track performs multi-task SFT that jointly fine-tunes the model on heterogeneous tasks, including visual question answering, spatial grounding, manipulation, and navigation, under embodiment-balanced and task-balanced sampling. The second track fine-tunes from the CPT checkpoint on in-house teleoperation data for real-world robot deployment, testing whether CPT’s cross-domain priors transfer to physical hardware.

#### Stage IV: Reinforcement learning (RL).

SFT optimises a likelihood over demonstrations; what ultimately matters is closed-loop task success, a property of executed trajectories that no imitation objective can directly optimise. Starting from the multi-task SFT checkpoint, RL fine-tunes the policy with sparse binary success rewards collected exclusively in a single simulation environment (SimplerEnv), producing the final model Qwen-VLA-Instruct. This deliberately narrow RL setup tests whether task-success improvements obtained in one simulated environment can transfer to other out-of-distribution environments.

## 3.2 Pretraining Data

The quality and diversity of the pretraining corpus directly determine how well the cognitive backbone and motor decoder co-adapt across embodiments and task families. We construct a large and heterogeneous pretraining mixture to equip the model with broad embodied perception, spatial reasoning, and action generation capabilities. The mixture spans five data families: robot manipulation trajectories, human egocentric demonstrations, synthetic simulation data, navigation and trajectory-centric data, and auxiliary vision-language data. Table 1 summarizes the composition and sampling weights of each source.

| **Data Source**                          | **Proportion (%)** |
|:-----------------------------------------|:------------------:|
| Robot Manipulation Trajectories          |        74.2        |
| Human Egocentric Trajectories            |        6.0         |
| Navigation Trajectories                  |        7.5         |
| Synthetic Simulation Trajectories (ours) |        3.7         |
| General Vision-Language Data             |        3.4         |
| Spatial Grounding (2D)                   |        2.5         |
| Autonomous Driving VQA                   |        2.4         |
| Fine-Grained Embodied Action Caption     |        0.2         |
| **Total**                                |     **100.0**      |

Table 1: Pretraining data mixture composition.

### 3.2.1 Robotics Manipulation Trajectories

Real and simulated robot manipulation trajectories form the core of our pretraining corpus, accounting for approximately 74.2% of the total pretraining mixture. The data spans tabletop manipulation, mobile manipulation, bimanual tasks, and dexterous hand control across a diverse set of robot embodiments.

#### Public datasets.

To improve data scale, diversity, and cross-embodiment generalization, we train on a broad mixture of publicly available real-robot datasets, including RobotSet \[5\], Galaxea \[30\], AgiBot World \[7\], RoboCOIN \[70\], RoboMIND V1/V2 \[72, 73\], RDT-1B \[3\], DROID \[24\], BridgeData V2 \[12\], RH20T \[4\], RT-1 \[75\], and BC-Z \[9\]. These datasets cover diverse robotic settings, including tabletop manipulation, mobile manipulation, bimanual manipulation, dexterous hand control, and in-the-wild task execution, amounting to over 10,000 hours of interaction data across heterogeneous embodiments and task scenarios. This large-scale mixture provides complementary supervision over robot morphologies, camera viewpoints, object categories, backgrounds, language instructions, and action distributions, thereby reducing overfitting to any single embodiment or environment and improving robustness under distribution shifts.

In addition to real-robot data, we include simulation-based manipulation trajectories from InternData-A1 \[37\] and GR00T-X-Embodiment-Sim \[61\], which are generated through motion planning in diverse virtual environments. These simulated trajectories augment scene and object diversity, especially for long-tail object configurations and task layouts. Before training, all real and simulated datasets are curated and converted into a unified observation-action format while preserving their original task semantics, enabling scalable training over heterogeneous robot experience.

#### Proprietary datasets.

We supplement with over 1,000 hours of in-house collected real-robot trajectories covering a variety of manipulation tasks and robot platforms, together contributing approximately 20% of the total pretraining mixture. In addition, we generate over 8M synthetic simulation trajectories using our scalable simulation pipeline illustrated in Sec. 3.2.3, contributing a further 3.7% of the mixture and substantially expanding the diversity of scenes, objects, and task configurations beyond what real-robot teleoperation alone can cover.

#### Embodiment-aware prompt conditioning.

As described in Sec. 2.3, each training example is prepended with a robot-specific prompt specifying the current platform, arm configuration, and control convention. Table 2 lists the representative embodiments in our pretraining corpus with their arm configurations and action types.

| **Robot**    | **Arms**      | **Action type**                |     |
|:-------------|:--------------|:-------------------------------|:----|
| WidowX       | Single        | $\Delta$EEF + G                |     |
| Google Robot | Single        | $\Delta$EEF + G                |     |
| Franka Panda | Single / Dual | $\Delta$EEF + G; Abs Joint + G |     |
| ARX5         | Dual          | $\Delta$EEF + G                |     |
| Fourier GR-1 | Dual          | $\Delta$EEF + G                |     |
| Mobile ALOHA | Dual          | $\Delta$EEF + G; Abs Joint + G |     |
| AgiBot A2-D  | Dual          | Abs Joint + G; Abs Joint + DH  |     |
| Galaxea R1   | Dual          | Abs Joint + G                  |     |
| AIRBOT MMK2  | Dual          | Abs Joint + DH                 |     |
| TienKung     | Dual          | Abs Joint + G; Abs Joint + DH  |     |
| Real Human   | Dual          | $\Delta$EEF (from MANO)        |     |

Table 2: Representative robot embodiments in the pretraining corpus. “EEF” = end-effector pose; “Joint” = joint angles; “$\Delta$” = delta (relative) commands; “Abs” = absolute commands; “G” = gripper; “DH” = dexterous hand.

#### Action representation.

Different datasets adopt different action conventions: some provide absolute end-effector poses in Cartesian space \[86\], others provide delta end-effector commands, and others use absolute or relative joint-space control signals. We preserve each dataset’s original action format rather than converting to a shared representation, relying on embodiment-aware prompt conditioning to inform the model of the current control convention.

All action dimensions are normalized per dataset using quantile statistics. For each action dimension $d$ in dataset $k$, we compute the 1st and 99th percentiles $q^k_{01}$ and $q^k_{99}$ over all trajectories and apply a linear mapping: $$\begin{equation}
    \tilde{a}_d = 2 \cdot \frac{a_d - q^k_{01}}{q^k_{99} - q^k_{01}} - 1,
\end{equation}$$ clipping the result to $[-1, 1]$. This per-dataset quantile normalization removes scale differences across embodiments and action spaces while preserving relative motion structure within each source.

#### Language instructions.

Language instructions are sourced from a combination of original dataset annotations and model-generated captions provided alongside the data. All instructions undergo a quality filtering and consistency checking pipeline: trajectories whose language annotations are inconsistent with the observed motion are discarded, ensuring reliable language–action alignment across diverse sources. Beyond action-labelled data, we incorporate fine-grained embodied video–caption pairs (described in Sec. 3.2.5) as auxiliary vision-language supervision. This dense language signal bridges the gap between coarse task labels and rich semantic descriptions of robot behaviour, enabling the model to generalise to a broader range of natural-language instructions at inference time.

#### Camera view representation.

Many robot datasets provide observations from multiple camera viewpoints simultaneously, e.g. a head-mounted ego-centric camera alongside one or two wrist-mounted cameras. To make the view provenance explicit to the model, we wrap each image in the token stream with a pair of view-specific boundary tokens:

`<|`*tag*`_start|>` image `<|`*tag*`_end|>`

where *tag* identifies the camera source, e.g. `ego`, `cam_left_wrist`, or `cam_right_wrist`. The explicit view labels allow the VLM backbone to form view-aware representations and let the action expert attend selectively to each viewpoint when producing actions, without requiring any architectural changes or additional input channels.

#### Data cleaning.

We apply a multi-stage filtering pipeline to remove trajectories with corrupted or missing frames, near-zero-variance action sequences indicative of static recordings, and episodes with anomalous lengths. For datasets without explicit action labels, pseudo-actions are recovered via finite differences on proprioceptive state sequences.

### 3.2.2 Egocentric Human Data

Compared with teleoperated robot trajectories, egocentric human demonstrations offer a more abundant and scalable source of real-world manipulation experience. Humans interact with diverse objects in open-world environments every day, naturally producing dexterous manipulation behaviours that span a much broader range of scenes, objects, and task semantics than robot teleoperation. Recent studies demonstrate that training on large-scale egocentric human videos endows vision-language-action models with richer manipulation priors and improves generalization to downstream robot tasks \[41, 54, 48, 55, 96, 34\]. Motivated by these findings, we incorporate a diverse collection of egocentric human manipulation datasets (6.0% of the total pretraining mixture) to provide the model with broad manipulation priors that complement the robot trajectory data.

#### Data sources.

Our egocentric corpus is drawn from four publicly available datasets, each contributing complementary coverage in terms of task diversity, scene variety, and annotation granularity. **(1)** We adopt the Ego4D \[31\] and EPIC-KITCHENS \[22\] subsets processed by VITRA \[48\], which applies an automated pipeline to segment egocentric human videos into atomic manipulation trajectories and generate fine-grained language annotations, together with framewise 3D hand and camera motion trajectories. **(2)** EgoDex \[33\] is a large-scale dexterous manipulation dataset captured with Apple Vision Pro, comprising 829 hours of egocentric video with paired 3D hand and finger tracking across 194 diverse tabletop tasks. **(3)** EgoVerse \[66\] is a collaborative egocentric demonstration platform spanning over 1,300 hours across 1,965 tasks and 240 scenes, with standardized formats and manipulation-relevant annotations. **(4)** Xperience \[74\] is a large-scale egocentric multimodal dataset providing synchronized first-person recordings with depth, hand and body motion capture, and hierarchical language annotations.

#### Action representation.

The model receives an egocentric image at an arbitrary time step together with a language instruction and predicts an action chunk comprising future bimanual wrist motion and hand articulation over a fixed prediction horizon. For each hand, the wrist motion is represented as the SE(3) transformation of the wrist coordinate frame at a future time step relative to the initial frame. During training, this relative action is represented with a translation vector and an axis-angle rotation, yielding 6 wrist action dimensions per hand. To represent hand articulation compactly, we perform principal component analysis (PCA) on the 45-dimensional axis-angle joint pose of the hand across all human datasets and retain the weights of the first 10 principal components. These low-dimensional coefficients, dubbed *eigengrasps* \[19, 91\], capture the dominant modes of human hand-pose variation while discarding per-joint redundancy. The model predicts relative wrist actions and 10 eigengrasp coefficients per hand, yielding a total of 32 action dimensions per time step for egocentric human data.

### 3.2.3 Synthetic Simulation Data

To improve the coverage, controllability, and robustness of embodied supervision, we construct a large-scale synthetic simulation data pipeline with two complementary components: (1) *vision-language-action data*, where the model predicts actions from both task instructions and image observations, and (2) *language-action data*, where the model predicts actions from language alone. These two sources of supervision play different but synergistic roles. The text-only component encourages the model to acquire high-level task abstractions and language-action regularities without depending on visual appearance, while the vision-conditioned component grounds those abstractions in realistic perceptual observations, scene variations, and embodied interaction dynamics. We developed our pipeline based on IsaacLab \[57\] for our simulation environment and cuRobo \[79\] for collision-avoidance motion planning.

#### Vision-language-action data.

For the vision-conditioned synthetic data, we use an internal early version of <span class="smallcaps">RoboInF</span> \[71\] to generate standard VLA-style supervision, where the model receives a language instruction and image observations as input and predicts robot actions as output. <span class="smallcaps">RoboInF</span> constructs manipulation scenes, generates scene-conditioned tasks, synthesizes executable success checks, produces robot motion programs through simulator feedback, and rolls out successful trajectories under domain randomization. Since the full technical details of the pipeline are provided in our <span class="smallcaps">RoboInF</span> blog post, we only summarize the dataset composition and diversity here.

In this release, we focus on the random-placement scene generation setting for simplicity. We construct 20 tabletop scenes, each augmented with 10 different object initial-pose configurations, resulting in 200 base scene configurations. These scenes contain diverse everyday objects arranged in physically valid tabletop layouts, providing varied visual and spatial contexts for manipulation.

On top of these scenes, we generate 450 manipulation tasks spanning both short- and long-horizon behaviors. Short-horizon tasks typically involve a small number of primitive manipulation steps, such as *“Place the two green staplers side by side”*. Long-horizon tasks require multiple sequential interactions or more compositional reasoning, such as *“Group the drinks together and leave the cleaning sponge by itself”*, where the robot needs to manipulate several objects in sequence. As illustrated in Figure 3, this task mixture exposes the model to both atomic manipulation skills and higher-level instruction-following patterns over extended temporal horizons.

![](images/882991c8c8cc5d5ccecade1ab413aaba087211a63ee4eef5797efee6bfa608e9.webp)

Figure 3: Examples of data generated through <span class="smallcaps">RoboInF</span>. The top row shows a short-horizon task, *“Place the two green staplers side by side,”* which consists of a compact sequence of reaching, grasping, transporting, and placing. The bottom row shows a long-horizon task, *“Group the drinks together and leave the cleaning sponge by itself,”* which requires multiple object manipulations and can be decomposed into subtask segments such as picking and placing each drink.

For each task, we generate 300 successful trajectories with different environment and execution augmentations. During rollout, we randomize visual, geometric, and control-related factors, including lighting, camera poses, backgrounds, table textures, robot initial states, object initial poses, and controller dynamics such as stiffness and damping. For visual randomization, we sample from a large pool of approximately 3K backgrounds and 1K table textures. For other factors, such as camera pose, robot state, lighting, and controller parameters, we define reasonable ranges manually and sample variations within those ranges. These augmentations are designed to improve robustness to distribution shifts in appearance, viewpoint, layout, and low-level execution dynamics.

A useful property of this generated data is that the trajectories are produced from motion-planning programs that are naturally decomposed into intermediate stages. We therefore additionally segment each full trajectory into several subtask trajectories, as shown in Figure 3. This provides supervision at multiple temporal granularities: full trajectories teach the model to follow high-level instructions over longer horizons, while subtask trajectories expose the model to shorter atomic behaviors and intermediate goals. We expect this mixture to help the model better connect high-level language instructions with the lower-level action segments needed to complete them.

Overall, the vision-conditioned synthetic data contains 359,848 full successful trajectories including subtask segments. The resulting dataset provides a large-scale source of diverse, controllable, and automatically verified VLA supervision, complementing real-world demonstrations and improving the model’s generalization across task types, visual conditions, and execution variations.

#### Language-action data.

We additionally construct a text-only action dataset as a complementary source of supervision. The goal of this component is to expose the model to a broad space of manipulation intents and action patterns before introducing visual observations, thereby encouraging generalization in the language-action joint space. Concretely, we brainstorm a diverse set of atomic and compositional manipulation tasks that can be executed by the robot in simulation, and generate corresponding trajectories using robot-state-centric pipelines without image inputs. This data primarily serves as a form of semantic and behavioral pretraining, helping the model capture common task structures such as moving, grouping, separating, aligning, rotating, stacking, and reordering objects from language instructions alone.

Specifically, we define six task template families that span the core single-arm manipulation primitives: pick-and-place, linear pushing, linear pulling, rotation with repositioning, rotation toward a viewpoint direction, and positional swapping of two objects. Each template encodes a canonical motion structure while randomizing the spatial parameters and natural language description across instances. Instructions are procedurally composed from template-specific vocabularies of verbs, prepositions, object names, and spatial references to produce varied descriptions of the same underlying behavior (e.g., “Place the apple into the container,” “Move the sponge toward the target location”). This design provides precise control over task coverage and difficulty while remaining simple enough to scale to millions of trajectories.

To ensure broad coverage of embodiment-specific kinematics and workspace geometry, we instantiate all six task templates across six single-arm robot configurations (Franka Panda, UR10e, UR5e, Kinova Gen3, TM12, and xArm7) spanning different degrees of freedom, arm morphologies, and reachable workspaces. For each robot–task pair, we generate approximately 200k trajectories, yielding roughly 7.2M trajectories and over 14,000 hours of simulated robot trajectory data in total. Trajectory synthesis proceeds without physics simulation or scene rendering: for each instance, we sample end-effector goal poses within the robot’s reachable workspace bounds, randomizing positions, orientations, and inter-pose distances, and compute collision-free joint-space paths using a GPU-accelerated batch motion planner. The generation pipeline is parallelized across multiple GPUs, with each worker independently sampling target configurations, planning motions, and writing successful trajectories. Only kinematically valid trajectories for which the planner produces feasible, collision-free solutions across all required motion segments are retained.

Each trajectory records joint positions, joint velocities, end-effector poses (position and orientation), and gripper states at 50 Hz, providing a rich and flexible supervision signal that can support a variety of action representations and control modes during training.

During training, this dataset serves as the primary corpus for Stage I T2A pretraining (Sec. 3.1), where the DiT action decoder is initialized on language–action correspondences before visual grounding is introduced. By exposing the decoder to a large and diverse set of language–action pairs without visual conditioning, this component pre-empts visual shortcuts and establishes a strong action prior that transfers to and complements the downstream vision-conditioned training stages.

### 3.2.4 Navigation data.

We incorporate Navigation data (7.5%), which stands out for its long-horizon trajectories coupled with rich visual information. The mobile robot is assumed to have 3 degrees of freedom: translation in the plane and rotation about the vertical axis (heading angle). Navigation data comprises navigation videos (sampled at 2 FPS), instructions, and trajectory information, jointly equipping the model with mobile capabilities such as instruction following, object searching, and target tracking.

#### Instruction following.

Instruction-following navigation data (4.3%) covers a diverse range of navigation horizons and instruction granularities. In these episodes, the mobile robot must execute commands that intermix motion primitives (e.g., move forward, turn right/left, stop) with textual landmarks. This data encourages the model to align navigation history with the given instruction and predict the subsequent trajectory.

#### Object searching.

Object-searching data (2.3%) derives from navigation histories where the robot seeks a text-described object within large-scale indoor environments. The robot is challenged to remember previously navigated areas while exploring efficiently to locate the target. Such episodes foster the model’s long-horizon exploration and identification capabilities.

#### Target tracking.

Target-tracking data (1.0%) consists of episodes in which the robot follows a moving target (e.g., a described person) through indoor spaces, maintaining a safe following distance and keeping the target in view. The resulting trajectories blend reactive motion adjustments with longer-horizon path decisions triggered by turns or occlusions.

### 3.2.5 Vision-language data.

We further incorporate auxiliary vision-language supervision (8.5% combined) to strengthen semantic grounding, fine-grained instruction following, and general visual reasoning.

#### Fine-grained embodied action caption.

Most existing robot datasets provide only coarse task-level labels (e.g., “pick up the ceramic bowl”), which are insufficient for precise action prediction: the same label may correspond to vastly different execution strategies (e.g., grasping from the left vs. the right, rotating clockwise vs. counter-clockwise), creating ambiguity during policy learning. Drawing inspiration from fine-grained text control in video generation, we construct dense action descriptions that tightly couple language to each individual episode. To build a diverse yet manageable annotation set, we draw episodes from major open-source manipulation datasets across all task categories and apply a clustering-based selection strategy: episodes within each task are grouped by their action information, and representative ones are sampled to ensure broad coverage. Each selected episode is annotated along 13 dimensions: action primitive, actor identity, object recognition and disambiguation, contact region, source and target location, trajectory and orientation, gripper state, and body motion. We use a two-stage pipeline for annotation. In the first stage, a vision-language model (Qwen3.6-plus) watches the video and extracts a coarse action sequence along with the manipulated object. In the second stage, the video is densely sampled into frames to preserve subtle motion details; the model then re-watches these frames conditioned on the first-stage output and produces fine-grained, step-by-step descriptions enriched with contact points, spatial relationships, and motion trajectories. For multi-view datasets, an additional refinement pass incorporates wrist- or side-camera footage to correct details only visible from close-up or alternative perspectives. All generated captions are finally reviewed and corrected by human annotators. This pipeline yields approximately 48,000 fine-grained video–caption pairs (0.2% of the pretraining mixture). Table 3 contrasts a coarse label with our fine-grained caption for the same episode.

| **Coarse label** | “Pick up, rotate, and place the ceramic bowl.” |
|:---|:---|
| **Fine-grained** | *Step 1:* Pick up the ceramic bowl from the right far edge. *Step 2:* Rotate the bowl clockwise for two full circles. *Step 3:* Place the bowl at the center of the table. |

Table 3: Coarse task label vs. fine-grained action caption for the same episode.

Building on the annotated data, we further fine-tune a dedicated VLM for embodied action captioning. We also design a companion evaluation benchmark consisting of QA pairs derived from the ground-truth annotations together with a scoring rubric for assessing caption quality.

#### Autonomous driving VQA.

We incorporate autonomous-driving visual question-answering data (2.4%) as a complementary source of visually grounded, decision-oriented supervision. This mixture focuses on four transferable capabilities: (1) *Temporal scene understanding*: driving scenes evolve under ego-motion, dynamic agents, and changing hazards. We include LingoQA \[56\], DriveAction \[32\], and MMAU \[27\] to strengthen event understanding and future-state prediction. (2) *Surround-view spatial reasoning*: multi-camera observations provide wide-field geometric context. We include Impromptu-VLA \[18\], nuScenes-QA \[67\], nuScenes-MQA \[35\], MapLM \[13\], and WaymoQA \[90\] to improve viewpoint-robust localization and spatial-relation understanding across diverse vehicles, sensors, and road layouts. (3) *Language-grounded localization*: embodied agents must bind language to objects, regions, and spatial relations before acting. We include CODA-LM \[14\], Talk2Car \[23\], DrivingVQA \[21\], DriveLM \[77\], W3DA \[97\], and GRAID \[25\] for object-level grounding and region-aware question answering. (4) *Planning-aware reasoning*: safe decision making requires linking perception to route, lane, and trajectory constraints. We include Bench2Drive-VL \[39\], DriveGPT4 \[87\], OmniDrive \[81\], Senna \[40\], NAVSIM-RecogDrive \[47\], and NAVSIM-Traj to provide supervision for maneuver selection and future trajectory prediction. Prior to pretraining, all data sources undergo standardization into a unified conversational format. We convert multiple-choice annotations into free-form QA supervision and normalize bounding boxes to a 1000-scale coordinate system. Additionally, multi-frame samples receive frame tags to maintain temporal order, while surround-view samples are assigned view tags to explicitly denote camera identity. Collectively, these structured sources offer transferable supervision for object-centric grounding, temporal state estimation, intent prediction, and goal-conditioned decision-making. This comprehensively complements the manipulation and navigation data utilized in our embodied pretraining.

#### Spatial grounding.

We include 2D bounding box grounding data (2.5%) to reinforce object-level spatial understanding. Accurate spatial grounding is a prerequisite for language-conditioned manipulation, where the model must localize task-relevant objects from instruction-specified descriptions.

#### General vision-language data.

To preserve robust visual perception and language grounding during embodied VLA pretraining, we supplement the primary action-centric dataset with a curated mixture of general vision-language data (3.4% of total tokens). This auxiliary mixture explicitly comprises: (1) captioning data for image–text alignment; (2) knowledge-oriented VQA and visual reasoning for world knowledge retention; (3) OCR and text-grounding samples for fine-grained textual perception; (4) interleaved instruction-following data for stable cross-modal alignment; and (5) common grounding tasks (e.g., referring expression, spatial relation prediction) for object-level language grounding. Critically, to better support embodied reasoning, we strategically up-weight video-centric, spatial-relation, and 3D-aware supervision within this mixture. Collectively, these general vision-language objectives mitigate catastrophic forgetting, retain foundational world-knowledge priors, and enhance robustness in language-conditioned embodied perception.

# 4 Post-Training

The large-scale pretraining of T2A and CPT produces **Qwen-VLA-Base**, a generalist vision-language-action model that exhibits broad cross-task and cross-embodiment generalization. Although this broad coverage equips the model with versatile knowledge, it does not yet yield the precision needed for reliable closed-loop control on specific downstream tasks. To bridge this gap, we introduce a two-stage post-training procedure that specializes base model for accurate task execution:

1.  A multi-task *supervised fine-tuning* (SFT) stage that jointly fine-tunes both the VLM backbone and the action expert on heterogeneous tasks, including visual question answering, spatial grounding, manipulation, and navigation, under embodiment-balanced and task-balanced sampling.

2.  A *reinforcement learning* (RL) stage, initialized from the SFT checkpoint, that further refines the policy by optimizing directly against task-success-driven rewards obtained from on-policy rollouts in simulation, producing the final model **Qwen-VLA-Instruct**.

Across both stages, we use cosine-decayed learning rates with separate group-wise schedules for the vision-language backbone and the action decoder, along with gradient clipping consistent with pretraining. The specific data and methods for each stage are detailed in the subsequent sections.

## 4.1 Multi-Task Supervised Fine-Tuning

#### Data.

The SFT data mixture comprises three categories: general vision-language samples, vision-language navigation episodes, and robotic manipulation demonstrations. First, we curate a set of vision-language samples—covering visual question answering, spatial grounding, and action captioning—to maintain the backbone’s visual understanding throughout fine-tuning. Second, we collect robotic manipulation demonstrations from simulation, including trajectories across a diverse set of platforms spanning single-arm, dual-arm, and humanoid robots, all using a prediction horizon of 16 action steps per chunk \[20\]. Following the same embodiment-aware prompt design used in pretraining (Section 2.3), every training sample is prefixed with a textual prompt that specifies the robot platform, arm configuration, control frequency, and prediction horizon. Third, we collect vision-language navigation episodes from continuous control environments, covering varied indoor scenes and instruction styles. We retain only successfully completed episodes, with a prediction horizon of 8 waypoints per chunk.

#### Objective.

The SFT stage jointly optimizes two losses: next-token prediction on vision-language tokens and flow matching on action tokens. The loss weights are set to $0.1$ for vision-language next-token prediction and $1.0$ for both manipulation and navigation action prediction, ensuring that the model retains its language and visual understanding while focusing gradient capacity on action generation.

## 4.2 Reinforcement Learning

Likelihood-based SFT optimizes a surrogate that measures how well the policy *imitates* demonstrations, but the quantity that ultimately matters in embodied control is closed-loop *task success*: whether the executed trajectory achieves the goal. These two objectives can diverge: a policy may assign high likelihood to plausible actions yet fail when its own outputs shift the state distribution away from the demonstration support. The RL stage closes this gap by directly optimizing a task-success-driven reward on trajectories rolled out by the policy itself, producing the final model. We implement this stage using the RLinf framework \[89\].

#### Policy optimization objective.

We adopt Proximal Policy Optimization (PPO) \[65\] with Generalized Advantage Estimation (GAE) \[76\] as the RL algorithm. Let $\pi_\theta$ denote the current policy and $\pi_{\theta_\text{old}}$ the policy that generated the rollout batch. The clipped surrogate objective is $$\begin{equation}

\mathcal{L}^\text{actor}(\theta) = -\,\mathbb{E}_{t}\Big[\min\!\Big(
    r_t(\theta)\,\hat{A}_t,\;
    \text{clip}\!\big(r_t(\theta),\,1{-}\epsilon,\,1{+}\epsilon\big)\,\hat{A}_t
\Big)\Big],
\end{equation}$$ where $r_t(\theta) = \pi_\theta(a_t \mid s_t)\,/\,\pi_{\theta_\text{old}}(a_t \mid s_t)$ is the importance ratio, with $s_t = (o_t, x, e)$ the current state (visual observation, task instruction, and embodiment prompt following Sec. 2.3) and $a_t$ the predicted action chunk of horizon $H$, $\hat{A}_t$ is the GAE advantage estimate with discount $\gamma{=}0.99$ and trace-decay $\lambda{=}0.95$, and $\epsilon{=}0.2$ is the clipping threshold applied symmetrically. The total loss combines the policy surrogate with a value-function regression term: $$\begin{equation}

\mathcal{L}(\theta) = \mathcal{L}^\text{actor}(\theta) + c_v\,\mathcal{L}^\text{value}(\theta),
\end{equation}$$ where $\mathcal{L}^\text{value}$ is a loss on value predictions and $c_v{=}1$. We perform four optimization epochs per rollout batch.

#### Value estimation.

Rather than training a separate critic network, we attach a lightweight value head directly to the vision-language backbone. The value head mean-pools all VLM hidden states and maps them to a scalar value estimate through a linear projection. We apply stop-gradient on the VLM hidden states before they enter the value head, so that value-function gradients do not propagate back through the pretrained backbone. The value head is trained with a clipped MSE loss and a separate learning rate ($10^{-4}$, approximately $20\times$ the actor learning rate of $5{\times}10^{-6}$), allowing it to converge rapidly while the policy updates remain conservative.

#### Log-probability estimation under flow matching.

A key challenge in applying PPO to our flow-matching action decoder is computing the log-probability $\log\pi_\theta(a_t \mid s_t)$ required for the importance ratio $r_t(\theta)$. Unlike autoregressive token-based policies where log-probabilities are directly available from the softmax output, flow-matching models define an implicit density through a learned velocity field and iterative denoising. We convert the deterministic probability-flow ODE into a corresponding SDE by injecting controlled noise at each Euler denoising step \[78\], so that each transition becomes an explicit Gaussian whose log-probability can be computed analytically without numerical ODE integration. During rollout we store the intermediate denoising states; at the PPO update we re-evaluate the velocity field under the current parameters and recompute the Gaussian log-probability, yielding the importance ratio at negligible additional cost. By default we randomly select a single denoising step per rollout for the log-probability estimate, requiring only one extra DiT forward pass during recomputation. Both log-probabilities and advantages are computed at the *action-chunk* level: each chunk of $H{=}16$ action steps receives a single scalar reward and a single advantage estimate, matching the temporal granularity of the flow-matching decoder’s output.

#### Reward design.

We use a sparse binary reward from the simulator: $R{=}1$ if the task goal is achieved at episode end and $R{=}0$ otherwise. Credit assignment across action chunks is handled by GAE (Eq. 6), which propagates the episode-level signal back through the value baseline. No learned reward model is used; all signals come from the simulator’s ground-truth task-completion semantics.

#### Rollout infrastructure.

On-policy rollouts are collected in simulation environments that mirror the downstream evaluation benchmarks. We adopt a decoupled client-server architecture in which a remote benchmark server hosts the simulation environments and the training process communicates with it via a network interface. This separation allows the simulation workload to scale independently of the GPU-intensive policy optimization. We instantiate $N{=}128$ parallel environment instances distributed across multiple manipulation task suites with non-uniform allocation proportional to task difficulty. Each training iteration collects $8$ rollout epochs of $128$ environment steps each, yielding $N \times \lfloor 128/H \rfloor \times 8 = 128 \times 8 \times 8 = 8{,}192$ transition chunks per iteration (where $H{=}16$ is the action chunk length). During rollout, actions are sampled from the policy with temperature $\tau{=}1.0$; at evaluation time, we reduce the temperature to $\tau{=}0.6$ to sharpen the action distribution. The embodiment prompts used during rollout are identical to those in SFT, ensuring that the RL stage does not reintroduce a distribution shift in the prompt conditioning.

#### Out-of-domain generalization.

Because the embodiment prompt is the sole platform-specific interface, the RL-refined policy transfers to out-of-domain environments, tasks, and embodiments without an additional adaptation head or domain-specific fine-tuning. At deployment, we simply replace the embodiment prompt with the textual description of the physical robot platform, including its arm configuration, control frequency, and action space, while keeping the VLM backbone and DiT action decoder unchanged. This zero-shot generalization is enabled by two properties of our training recipe: (1) the CPT stage has already exposed the model to both simulated and real-world visual distributions (Sec. 3.1), so the backbone’s visual representations are not specific to the simulation renderer; and (2) the RL stage optimizes task-success metrics that are invariant to the visual domain, encouraging the policy to rely on semantically meaningful visual features rather than renderer-specific textures. We quantify the cumulative effect of each post-training stage in Sec. 5.2.3.

# 5 Experiments

We conduct extensive experiments to evaluate the performance of Qwen-VLA in both simulation and real-world settings, covering two core embodied AI domains: robotic manipulation and visual navigation. We evaluate two model variants throughout: **Qwen-VLA-Base**, trained with large-scale pretraining on diverse embodied data, and **Qwen-VLA-Instruct**, further fine-tuned with instruction-following data collected across diverse simulated environments and tasks, capable of executing fine-grained manipulation and navigation with greater precision and reliability in one unified model.

## 5.1 Main Results

### 5.1.1 Manipulation Results in Simulation

To comprehensively evaluate the manipulation capabilities of Qwen-VLA, we benchmark on four simulation environments covering single-arm and dual-arm settings: LIBERO \[52\], Simpler \[46\], RoboCasa-GR1 Tabletop Tasks \[59\], and RoboTwin 2.0 \[58\].

- **LIBERO** is a single-arm tabletop benchmark comprising diverse tasks across four splits: Libero-Spatial, Libero-Object, Libero-Goal, and Libero-Long.

- **Simpler-WidowX** is a real-to-sim evaluation suite using the WidowX robot arm.

- **RoboCasa-GR1** is a bimanual humanoid benchmark with 24 atomic kitchen tasks.

- **RoboTwin 2.0** is a dual-arm benchmark with 50 bimanual tasks divided into Easy and Hard difficulty tiers.

Together, these benchmarks test a wide range of manipulation skills from tabletop pick-and-place to long-horizon bimanual kitchen tasks. For all benchmarks, we set the action chunk length $H=16$ and report the average success rate following the standard evaluation protocol in StarVLA \[20\].

|  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| **Method** | **Type** | **Benchmark** |  |  |  |  |
|  |  | **LIBERO** | **RoboCasa-GR1** | **Simpler-WidowX** | **RoboTwin-Easy** | **RoboTwin-Hard** |
| $\pi_0$ \[10\] | **Specialist** | 94.4 | – | – | 65.9 | 58.4 |
| StarVLA-OFT \[20\] |  | 96.6 | 48.8 | <u>64.6</u> | 50.4 | – |
| GR00T N1.6 \[61\] |  | 97.2 | 49.9 | 63.2 | 47.6 | – |
| $\pi_{0.5}$ \[11\] |  | 97.6 | 37.0 | 46.9 | 82.7 | 76.8 |
| ABot-M0 \[88\] |  | **98.6** | **58.3** | – | <u>86.0</u> | <u>85.0</u> |
| Being-H0.5 \[55\] |  | 97.6 | 53.3 | – | – | – |
| **Qwen-VLA-Base** | **Generalist** | 90.8 | 40.4 | 64.3 | 64.3 | 66.4 |
| **Qwen-VLA-Instruct** |  | <u>97.9</u> | <u>56.7</u> | **73.7** | **86.1** | **87.2** |

Table 4: **Robot manipulation results across benchmarks: specialists vs. a single generalist.** Specialist models are fine-tuned separately on each benchmark, whereas our generalist (Qwen-VLA) is trained once on all embodiments jointly and evaluated across all platforms without per-benchmark adaptation. **Bold**: best; <u>underline</u>: second best.

Table 4 compares our generalist model against state-of-the-art specialist policies. Specialist models are fine-tuned separately on each benchmark and remain embodiment-specific, while our single generalist is trained jointly on diverse, large-scale data spanning multiple scenes and embodiments, enabling deployment across all four platforms through embodiment-aware prompting alone.

#### A single generalist outperforms most specialists.

Despite being an all-in-one model, Qwen-VLA-Instruct surpasses the majority of specialist baselines. On LIBERO, it achieves 97.9%, on par with the best specialists. On RoboCasa-GR1, it reaches 56.7%, outperforming $\pi_{0.5}$ (37.0%), GR00T N1.6 (49.9%), and Being-H0.5 (53.3%). On Simpler-WidowX, it attains 73.7%, surpassing specialist baselines including StarVLA-OFT (64.6%). On RoboTwin-Easy/Hard, it scores 86.1%/87.2%, **exceeding** the previous best specialist ABot-M0 (86.0%/85.0%). These results confirm that joint multi-embodiment training does not sacrifice task-specific performance; in several benchmarks, the generalist even outperforms dedicated models.

#### Pretraining provides a strong foundation, and instruction tuning yields substantial gains.

Qwen-VLA-Base already achieves reasonable performance (e.g., 90.8% on LIBERO, 64.3% on Simpler-WidowX), indicating that large-scale pretraining learns transferable manipulation primitives across embodiments. With instruction tuning, Qwen-VLA-Instruct improves consistently across all benchmarks (+7.1% on LIBERO, +16.3% on RoboCasa-GR1, +9.4% on Simpler-WidowX, +21.8% on RoboTwin-Easy, +20.8% on RoboTwin-Hard), confirming that a modest amount of task-specific alignment is sufficient to convert general pretrained representations into precise, deployable policies.

### 5.1.2 Manipulation Results in the Real World

We collect the real-world dataset on ALOHA, a representative bimanual robot embodiment. The platform consists of two 6-DoF robotic arms equipped with parallel-jaw grippers, forming a bimanual manipulation system. It is instrumented with three RGB cameras, including two wrist-mounted cameras and one first-person-view camera. Unlike Qwen-VLA-Instruct, which is fine-tuned on simulated environments, we further validate Qwen-VLA on real-world tasks by fine-tuning on demonstrations collected through ALOHA across multiple tasks. We prepare two variants sharing the same architecture: ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ trained from scratch, and ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ fine-tuned from Qwen-VLA-Base, to evaluate the transferability of large-scale embodied pretraining to real-world settings.

![](images/379afc38dc4973d01e99e60c0f9426c0a9602c20a77b735585162f52a76b5643.webp)

Figure 4: Overview of real-world evaluation tasks on the ALOHA bimanual platform.

We evaluate the model on a diverse set of real-world manipulation tasks, covering both in-domain and out-of-distribution (OOD) scenarios. The in-domain evaluation contains six task categories: pick and place, table cleaning, bowl stacking, bowl picking and object placement, towel folding, fine-grained manipulation. The OOD evaluation further tests generalization to unseen colors, instances, positions, background, language instructions.

#### In-domain tasks.

The in-domain evaluation covers six task categories of increasing complexity:

- **Task 1: Pick and Place.** The robot picks up basic objects, including a block and a pen, and places them at specified target locations.

- **Task 2: Table Cleaning.** The robot cleans up objects from the table and places them into a target container.

- **Task 3: Bowl Stacking.** The robot stacks bowls in the color order specified by the language instruction.

- **Task 4: Bowl Pick & Place.** The robot picks up a bowl and places target objects into it according to the language instruction.

- **Task 5: Towel Folding.** The robot folds a towel on the table, testing its ability to manipulate deformable objects.

- **Task 6: Fine-grained Manipulation.** This category includes several precise manipulation tasks, such as opening a drawer to place an object inside and then closing it, inserting an object into a slot, and stacking two blocks.

#### OOD tasks.

The OOD evaluation includes five settings that assess different types of generalization:

- **Color Generalization.** This setting evaluates color generalization on Task 1 and Task 4, where the robot needs to handle unseen color specifications, such as picking up a bowl with a specified color (unseen) and placing an object into it, or putting a pen with a specified color (unseen) into the target container.

- **Instance Generalization.** This setting evaluates instance generalization on Task 1 and Task 2, where the robot encounters novel objects, such as grapes (unseen) and a lemon (unseen) during table cleaning, or a red block (unseen) during object placement.

- **Position Generalization.** This setting evaluates position generalization on Task 3 and Task 4, where bowls and target objects appear at spatial configurations (unseen).

- **Background Generalization.** This setting evaluates background and lighting generalization on Task 2 and Task 3, including lighting conditions (unseen) for bowl stacking and a green background (unseen) for table cleaning.

- **Instruction Generalization.** This setting evaluates instruction generalization on Task 3 and Task 6, where the robot is required to execute different actions according to the given language instruction. Examples include stacking bowls in a specified order (unseen) or stacking blocks according to color relations, e.g., placing the green block (unseen) on the purple block (unseen).

| Model | Short-horizon Tasks | Long-horizon Tasks | Avg. |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-7 | Pick and Place | Table Cleaning | Bowl Stacking | Bowl Pick & Place | Towel Folding | Fine-grained Manipulation |  |
| GR00T N1.6 \[61\] | 30.8 | 38.5 | 53.8 | 19.2 | 19.2 | 10.3 | 28.6 |
| $\pi_{0.5}$ \[11\] | 73.1 | 84.6 | 88.5 | 69.2 | **80.8** | 33.3 | 71.6 |
| ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ | 30.8 | 53.8 | 61.5 | 64.1 | 50.0 | 30.8 | 48.5 |
| ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ | **96.2** | **92.3** | **98.7** | **87.2** | 65.4 | **61.5** | **83.6** |

Table 5: **In-domain performance across short-horizon and long-horizon task categories.** ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ and ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ share the same Qwen-VLA model architecture; the former is trained from scratch, and the latter is fine-tuned from Qwen-VLA-Base.

| Model | Color | Instance | Position | Background | Instruction | Avg. |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| GR00T N1.6 \[61\] | 46.2 | 38.5 | 3.8 | 19.2 | 19.2 | 25.4 |
| $\pi_{0.5}$ \[11\] | 57.7 | 61.5 | 19.2 | 26.9 | 42.3 | 41.5 |
| ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ | 42.3 | 30.8 | 34.6 | 30.8 | 42.3 | 36.2 |
| ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ | **88.5** | **76.9** | **53.8** | **80.8** | **84.6** | **76.9** |

Table 6: **OOD performance across generalization categories.** ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ and ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ share the same Qwen-VLA model architecture; the former is trained from scratch, and the latter is fine-tuned from pretrained Qwen-VLA-Base.

#### Results on in-domain tasks.

Table 5 summarises in-domain results. ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ achieves the best average success rate of 83.6%, outperforming strong baselines including GR00T N1.6 \[61\] and $\pi_{0.5}$ \[11\] on most task categories. The benefit of large-scale pretraining is evident from the comparison with ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$: fine-tuning from Qwen-VLA-Base raises the average success rate from 48.5% to 83.6%, with particularly large gains on Pick and Place, Table Cleaning, Bowl Stacking, Bowl Pick & Place, and Fine-grained Manipulation. These results confirm that pretraining provides a strong foundation for real-world manipulation that transfers effectively across diverse in-domain tasks.

#### Results on OOD tasks.

Table 6 reports the OOD generalization performance. ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ consistently achieves the best results across all five generalization settings, including color, instance, position, background, and instruction generalization. Its average OOD success rate reaches 76.9%, substantially outperforming $\pi_{0.5}$ \[11\] by 35.4 percentage points and ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ by 40.7 percentage points. The improvement is particularly significant under background and instruction generalization, where ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ achieves 80.8% and 84.6%, respectively. These results suggest that pretraining not only improves in-domain performance but also provides stronger robustness to unseen visual conditions, object instances, positions, and instruction variations.

#### Overall analysis.

Overall, the results demonstrate that pretraining plays a critical role in real-world manipulation learning. While ${\text{Qwen-VLA-aloha}}_{\text{w/o pretrain}}$ and ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ share the same architecture, training from scratch leads to much lower performance, especially under OOD settings. This comparison indicates that the performance gain does not simply come from model architecture, but mainly from the pretrained Qwen-VLA-Base model. Moreover, the strong OOD performance of ${\text{Qwen-VLA-aloha}}_{\text{w/ pretrain}}$ shows that pretrained vision-language-action representations can effectively support generalization across both visual variations and instruction variations.

### 5.1.3 Navigation Results

We evaluate the navigation capabilities of Qwen-VLA on the vision-and-language navigation in continuous environments (VLN-CE \[44, 45\]). Specifically, we test Qwen-VLA Base and Instruct versions on the Val-Unseen split of the R2R and RxR benchmarks, and compare them with the open-source baselines. We use the default setting of VLN-CE and, in particular, implement a `sliding-window` waypoint action compatible with the predicted trajectory of Qwen-VLA.

|  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Method** | **R2R Val-Unseen** | **RxR Val-Unseen** |  |  |  |  |  |  |
|  | NE$\downarrow$ | OS$\uparrow$ | SR$\uparrow$ | SPL$\uparrow$ | NE$\downarrow$ | SR$\uparrow$ | SPL$\uparrow$ | nDTW$\uparrow$ |
| NaVid \[92\] | 5.7 | 49.2 | 41.9 | 36.5 | **5.7** | 45.7 | 38.2 | – |
| Uni-NaVid \[93\] | 5.6 | 53.3 | 47.0 | 42.7 | 6.2 | 48.7 | 40.9 | – |
| NaVILA \[16\] | 5.2 | 62.5 | 54.0 | 49.0 | 6.8 | 49.3 | 44.0 | <u>58.8</u> |
| StreamVLN \[84\] | **5.0** | <u>64.2</u> | <u>56.9</u> | **51.9** | 6.2 | 52.9 | <u>46.0</u> | **61.9** |
| **Qwen-VLA-Base** | 5.2 | 61.7 | 53.8 | 49.4 | 6.4 | <u>55.1</u> | 45.8 | 56.2 |
| **Qwen-VLA-Instruct** | <u>5.1</u> | **69.0** | **57.5** | <u>51.2</u> | <u>5.8</u> | **59.6** | **47.8** | 57.1 |

Table 7: **Comparison with open-source baselines on VLN-CE.** We compare the Qwen-VLA Base and Instruct versions with widely regarded open-source baselines on the Val-Unseen split of the R2R and RxR benchmarks. **Bold**: best; <u>underline</u>: second best.

As shown in Table 7, Qwen-VLA-Instruct achieves the best performance on most metrics across both R2R and RxR benchmarks. On R2R Val-Unseen, it attains the highest Oracle Success rate (69.0) and Success Rate (57.5), surpassing StreamVLN by 4.8 and 0.6 points respectively, while maintaining competitive SPL. On the more challenging RxR Val-Unseen split, Qwen-VLA-Instruct leads in both SR (59.6) and SPL (47.8), outperforming all baselines by a notable margin. Joint training on VLA and VLN data maintains reasonable performance on both benchmarks.

### 5.1.4 Out-of-Distribution Evaluation on Static Manipulation

To test whether pre-training priors generalise beyond the fine-tuning distribution, we construct a controlled OOD benchmark where fine-tuning covers only simple pick-and-place yet evaluation demands unseen task types. We develop SimplerEnv-OOD, a suite of 6 out-of-distribution tasks spanning 3 tabletop scenes built upon the SimplerEnv framework with a WidowX robotic arm. All models are fine-tuned solely on the Bridge training split, which contains only simple pick-and-place demonstrations with fixed object pairings. None of the OOD task instructions, spatial relations, or manipulation primitives appear in the training data. The six tasks are:

- **MoveAway:** Move the spoon farther from the cloth such that the final distance exceeds the initial distance. This tests *positional generalization* through distance-increasing placement.

- **MoveRight:** Move the spoon to the right side of the cloth. This tests *positional generalization* through directional placement with orthogonal-axis constraints.

- **PlaceNear:** Move the carrot to a position adjacent to but not on top of the plate. This tests *positional generalization* through proximity-based placement.

- **PlaceRight:** Place the spoon onto the right half region of the cloth. This tests *positional generalization* with region-constrained placement, requiring the policy to interpret a sub-region specifier (“right half”) and achieve both correct target contact and spatial precision within the designated area.

- **PutFront:** Place the carrot in front of the plate. This tests *positional generalization* along the front/back directional axis.

- **StackYellow:** Pick up the yellow block and stack it on the green block. The training data only contains stacking green on yellow; this reversed order tests *visual generalization* by requiring color-based reasoning and generalization to novel object-color bindings not seen during training.

As shown in Table 8, Qwen-VLA-Instruct achieves the highest average success rate of **32.0%**, substantially outperforming $\pi_{0.5}$ (12.6%) across most tasks. The advantage is strongest on positional generalization: $\pi_{0.5}$ fails completely on MoveRight and PlaceNear, while Qwen-VLA-Instruct reaches 33.3% and 39.6%, respectively. Consistent gains also appear on MoveAway (43.8% vs. 26.1%) and PlaceRight (47.9% vs. 32.1%), indicating stronger generalization to unseen spatial instructions. On StackYellow (22.9% vs. 4.2%), where the training data only contains stacking green on yellow but the task requires the reversed order, Qwen-VLA-Instruct demonstrates stronger generalization to novel color-object bindings.

|  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Method** | **OOD Task** | **Avg.** |  |  |  |  |  |
|  | MoveAway | MoveRight | PlaceNear | PlaceRight | PutFront | StackYellow |  |
| $\pi_{0.5}$ \[11\] | 26.1 | 0.0 | 0.0 | 32.1 | **13.0** | 4.2 | 12.6 |
| **Qwen-VLA-Base** | <u>31.3</u> | <u>31.6</u> | <u>16.7</u> | <u>47.1</u> | <u>6.3</u> | <u>18.8</u> | <u>25.3</u> |
| **Qwen-VLA-Instruct** | **43.8** | **33.3** | **39.6** | **47.9** | 4.2 | **22.9** | **32.0** |

Table 8: **OOD generalization results on SimplerEnv-OOD.** **Bold**: best; <u>underline</u>: second best.

### 5.1.5 Out-of-Distribution Evaluation on Dynamic Manipulation

Deploying robots in complex environments requires mastering dynamic manipulation and necessitating adaptation to independent object motion \[50\]. To systematically evaluate this critical capability, the recently introduced DOMINO benchmark \[28\] pioneers a comprehensive evaluation paradigm. It innovatively introduces a hierarchical motion design and a continuous Manipulation Score to capture execution quality under unpredictable constraints. These unique features make DOMINO an exceptional stress test for determining whether a vision-language-action model possesses generalizable spatial-to-kinematic mapping capabilities rather than merely executing memorized static routines. We evaluated Qwen-VLA in a zero-shot setting across all 35 DOMINO suites and report the Success Rate (SR) alongside the Manipulation Score (MS).

As shown in Table 9, Qwen-VLA establishes the best overall performance on the DOMINO benchmark. Qwen-VLA-Instruct achieves the highest SR (26.6%) and MS (39.5). In the zero-shot category, our model demonstrates a substantial advantage over standard vision-language-action architectures by surpassing both OpenVLA-OFT \[43\] and $\pi_{0.5}$ \[11\] by over 19 percentage points in SR. Furthermore, it edges out the representative WAM-style method LingBot-VA \[49\] while demonstrating stronger continuous execution quality under moving-object dynamics. Crucially, Qwen-VLA outperforms the entire suite of baselines explicitly fine-tuned for dynamic manipulation. For example, the advanced method PUMA \[28\] relies on DOMINO-specific fine-tuning and temporal motion inputs to maintain dynamic awareness. Despite lacking these tailored adaptations and relying solely on current-frame observations, Qwen-VLA-Instruct surpasses PUMA by 9.4 percentage points in SR and 4.5 points in MS. Our model achieves these impressive gains at inference using only current-frame observations, without any dynamic-manipulation fine-tuning. This result highlights the advantage of our unified action-and-trajectory pretraining strategy in learning transferable spatial-to-kinematic priors.

We attribute this out-of-distribution generalization to the combination of decisive action generation and broad embodied pretraining. The flow-matching action decoder produces coherent action chunks. This mechanism reduces hesitation and helps the policy act precisely within narrow temporal windows. Additionally, large-scale joint pretraining across manipulation, navigation, trajectory prediction, and vision-language data provides transferable priors over visual grounding, spatial reasoning, and continuous control. These robust priors enable Qwen-VLA to generalize effectively to moving-object manipulation despite the complete absence of dynamic training data.

| **Method** | **SR (%)$\uparrow$** | **MS$\uparrow$** |
|:---|:--:|:--:|
| *Fine-tuned on dynamic manipulation data* |  |  |
| OpenVLA \[42\] | 1.5 | 6.1 |
| RDT-1B \[53\] | 5.3 | 17.7 |
| $\pi_0$ \[10\] | 8.2 | 24.0 |
| $\pi_{0.5}$ \[11\] | 9.6 | 26.2 |
| InternVLA-M1 \[15\] | 5.4 | 27.6 |
| VLA-Adapter \[83\] | 4.4 | 24.3 |
| $\pi_0$-FAST \[64\] | 3.5 | 20.9 |
| OpenVLA-OFT \[43\] | 9.1 | 24.1 |
| StarVLA-OFT \[20\] | 10.9 | 30.5 |
| PUMA \[28\] | 17.2 | 35.0 |
| *Zero-shot to dynamic manipulation* |  |  |
| OpenVLA-OFT \[43\] | 6.7 | 20.0 |
| $\pi_{0.5}$ \[11\] | 7.5 | 20.4 |
| LingBot-VLA w/ depth \[85\] | 11.8 | 26.7 |
| LingBot-VA \[49\] | <u>24.1</u> | 36.1 |
| **Qwen-VLA-Base** | 21.1 | <u>37.4</u> |
| **Qwen-VLA-Instruct** | **26.6** | **39.5** |

Table 9: **Comparison with state-of-the-art methods on DOMINO.** **Bold**: best; <u>underline</u>: second best.

### 5.1.6 Out-of-Distribution Generalization in Real World

![](images/4bd4ff780c7c939520ad4738d411a611d3de560ef37aa04cf277b333e3da49dc.webp)

Figure 5: **Qualitative out-of-distribution generalization of Qwen-VLA-Base on the ALOHA dual-arm robot.** **Top-left:** color-conditioned grasping of green, blue, red, and yellow balls. **Top-right:** upper two panels show grasping of novel objects (green broccoli, toy duck); lower two panels show a compositional “clean up the table” task with sequential pick-and-place into a bin (blue umbrella, toy duck, bottled yogurt). **Bottom-left:** interaction with completely unseen objects (sunglasses, plush doll, toy duck). **Bottom-right:** atomic action transfer through uncapping a pen and placing the cap, robust to unseen yellow backgrounds.

To qualitatively examine continual pre-training, we evaluate **Qwen-VLA-Base** on the ALOHA dual-arm robot under four out-of-distribution settings: color grounding, novel object manipulation, unseen object recognition, and background robustness. Representative rollouts are shown in Fig. 5.

#### Color grounding (top-left).

We test whether Qwen-VLA-Base can discriminate between visually similar objects that differ only in color. Across four trials the robot is prompted with “grasp {color} ball” for green, blue, red, and yellow, respectively. In all cases the model correctly identifies the target color and produces accurate reaching-and-grasping trajectories, indicating color-conditioned semantic grounding after continual pre-training.

#### Novel object grasping and compositional clean-up (top-right).

We next test whether the model can *zero-shot* grasp objects never seen in manipulation pretraining data. The top two panels show successful grasping prompted by “grasp {object}” for a green broccoli and a toy duck, both absent from the manipulation training set. The model successfully localizes and grasps the broccoli; for the toy duck, it correctly identifies the object and reaches toward it, though the irregular shape prevents a stable grasp. The bottom two panels further demonstrate a compositional task prompted by “clean up the table,” where the robot sequentially picks up a blue umbrella, a toy duck, and a bottled yogurt and places them into a bin. All three are everyday objects absent from the manipulation set. Qwen-VLA-Base clears all objects in sequence, showing zero-shot visual recognition of novel objects and re-planning after each pick-and-place cycle. This behavior is consistent with the mixed VL–VLA–VLN training setup: visual-language data exposes the model to a broader object vocabulary, which can transfer to manipulation even without in-domain demonstrations.

#### Unseen object interaction (bottom-left).

We further probe zero-shot generalization by issuing “approach {object}” instructions for object categories entirely absent from pretraining: sunglasses, a plush doll, and a toy duck. Notably, the “approach” action itself is almost never present in our manipulation data, yet the model correctly interprets the instruction and navigates the end-effector toward each target object. For the toy duck, the model even succeeds in grasping it by the head. For sunglasses, the model accurately localizes the object and approaches it, though the thin and flat geometry prevents a stable grasp. This reflects the physical boundary of shape generalization rather than a failure in visual recognition or instruction following. This result suggests instruction-following transfer from mixed VL–VLA–VLN continual pre-training: the model can follow novel action verbs and recognize unseen objects using linguistic and visual coverage from the general-purpose pre-training data.

#### Background robustness (bottom-right).

Finally, we probe robustness to visual domain shift. Qwen-VLA-Base successfully uncaps a pen and places the cap on the table, which is a dexterous two-stage action requiring precise force control. While this task may have been encountered during pre-training, the yellow background used here was never seen during training. Despite this unseen visual context, the policy completes the task without any degradation. This invariance to background perturbation is consistent with the visual diversity of the general-purpose VL understanding data used during continual pre-training. Exposure to natural images with varied scenes, lighting, and backgrounds may encourage the visual encoder to focus on task-relevant objects rather than spurious background cues.

## 5.2 Ablation Studies

### 5.2.1 Text-to-Action Pretraining Ablations

As established in Sec. 3.1, T2A trains the decoder to reconstruct action distributions from language and embodiment prompts alone, building a structured action prior before visual grounding begins. We now ablate five design choices that shape this prior: data composition, sequence prediction mode, visual input, flow-matching timestep distribution, and training duration. All ablations share the same downstream training recipe; results are task-success rate (%) after SFT from the T2A checkpoint on Simpler-WidowX.

#### Data composition.

T2A acquires action priors from language alone, so its data composition directly shapes what the decoder learns. We consider two sources. *Syn* (language-only synthetic trajectories from our simulation pipeline) is cheap to scale and broad in task coverage, but its trajectories are kinematically idealised. *Real* (real-robot teleoperation data, vision dropped) captures authentic physical dynamics but is expensive to collect and narrower in task scope.

![](images/0d5fbcf058226b260b9cb366eeb88500a9ecfa7ae8ea0e04a8288ac7440ee820.webp)

Figure 6: T2A pretraining ablations. **(a) Data composition and prediction mode.** SFT success rate (%) vs. synthetic data ratio in the T2A corpus. The dashed line marks the baseline without T2A (60.9%). Full-sequence prediction with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>∼</mo><annotation encoding="application/x-tex">\sim</annotation></semantics></math>20% synthetic + 80% real data achieves the best result (71.1%, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math>10.2 pp over no T2A). Chunk prediction consistently underperforms full-sequence (e.g. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math>4.9 pp at 10% synthetic), and including image tokens during T2A further hurts chunk-mode performance (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>−</mi><annotation encoding="application/x-tex">-</annotation></semantics></math>2.9 pp), confirming that images should be fully suppressed at T2A. **(b) Flow-matching timestep distribution.** The combination of Sigmoid-Normal <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mo stretchy="false" form="prefix">(</mo><mi>τ</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">p(\tau)</annotation></semantics></math> at T2A and Beta <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>p</mi><mo stretchy="false" form="prefix">(</mo><mi>τ</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">p(\tau)</annotation></semantics></math> at SFT achieves the highest success rate (71.1%); reversing the choice at either stage degrades performance. **(c) T2A training duration.** Performance peaks at 2<span>,</span>000 steps (71.1%) and plateaus through 10<span>,</span>000 steps; 40<span>,</span>000 steps causes a slight drop due to overfitting to the T2A corpus.

As shown in Fig. 6(a), purely real T2A data yields 51.0%, while purely synthetic data reaches 64.1%—better, but still suboptimal. Mixing $\sim$20% synthetic with 80% real achieves the best result (**71.1%**), a $+$10.2 pp gain over the no-T2A baseline (60.9%). Syn broadens the coverage of language–action correspondences that the decoder can learn, while Real anchors the prior in physically plausible dynamics.

#### Sequence prediction mode: full-length vs. chunk.

Full-sequence prediction supervises the entire trajectory in one forward pass, exposing the decoder to long-horizon temporal structure and natural start/termination patterns. Chunk prediction instead splits each trajectory into fixed-length windows and trains the decoder to produce only the next window from a task instruction, which truncates long-horizon dependencies and creates positional ambiguity at chunk boundaries.

Fig. 6(a) shows that full-sequence prediction consistently outperforms chunk prediction across data mixes. At 10% synthetic data, the gap is $+$4.9 pp (65.4% vs. 60.4%); at 0% synthetic (real-only) the gap is $+$2.9 pp (51.0% vs. 48.2%). Full trajectories let the decoder learn how language maps to complete action sequences, including trajectory-level coherence and compositionality, whereas chunks provide only local fragments that leave this mapping incomplete. Importantly, the action representation is identical between T2A and downstream stages: actions are encoded as delta end-effector displacements relative to the first frame of each chunk, and the embodiment prompt specifies the robot platform, normalisation convention, and prediction horizon, allowing the decoder to handle heterogeneous embodiments within the same T2A objective.

#### Visual input during T2A.

T2A is deliberately a *vision-free* stage. Including image observations would raise per-step cost by roughly an order of magnitude and, more importantly, would let the decoder shortcut through visual cues instead of learning to ground actions in language.

Fig. 6(a) confirms this: at 10% synthetic data, chunk prediction with images scores 57.6%, while the same setting without images reaches 60.4%—a $-$2.9 pp penalty for including vision. When images are present, the decoder can rely on visual correlations rather than building a reliable language–action mapping, diluting exactly the prior that T2A is designed to establish. Image tokens should be fully suppressed during T2A; visual grounding is deferred to CPT, by which time the decoder already possesses a well-formed action prior.

#### Flow-matching timestep distribution.

Flow-matching policies condition on a scalar timestep $\tau \in [0,1]$ that interpolates between the clean target ($\tau{=}0$) and pure noise ($\tau{=}1$). The sampling distribution $p(\tau)$ determines which noise levels receive the most gradient signal during training. The standard practice is to use a *Beta* distribution, which concentrates density toward the clean end; we follow this convention at the CPT and SFT stages. However, since T2A operates without visual conditioning, the decoder has no backbone features to guide denoising, and we hypothesise that shifting gradient toward intermediate timesteps—where the signal-to-noise ratio is most informative for learning the language–action mapping—may be more effective. We therefore compare Beta against *Sigmoid-Normal*, which peaks at intermediate noise levels (Fig. 6(b)).

As shown in Fig. 6(b), Sigmoid-Normal $p(\tau)$ at T2A combined with Beta $p(\tau)$ at SFT achieves the highest success rate (**71.1%**). Swapping to Beta at T2A drops performance to 65.4% ($-$5.7 pp), while using Sigmoid-Normal at SFT instead of Beta yields 62.8% ($-$8.3 pp). The worst combination—Beta at both stages—reaches only 59.4%. Without visual conditioning to guide denoising, intermediate timesteps carry the most learning signal for the language–action prior; once the VLM backbone supplies rich conditioning at CPT/SFT, a Beta-shaped $p(\tau)$ that spreads gradient more uniformly becomes more sample-efficient. We therefore use Sigmoid-Normal at T2A and Beta at CPT/SFT throughout our final pipeline.

#### T2A training duration.

Longer T2A training lets the decoder more fully explore the action distribution, but excessive training on a fixed T2A corpus risks overfitting to its idiosyncrasies and reducing the plasticity available to CPT. We sweep T2A duration over a wide range to locate the sweet spot.

As shown in Fig. 6(c), performance peaks at 2,000 steps (**71.1%**) and remains comparable at 4,000 steps (67.5%) and 10,000 steps (67.2%). At 40,000 steps we observe a notable degradation to 60.4%. The rapid convergence is expected: the language–action mapping that T2A learns is structurally lower-dimensional than the full vision–language–action space, so a modest number of steps suffices to capture it; prolonged training begins to memorise specific trajectory instances rather than refining the structural prior. We adopt **2,000 T2A steps** as the default in our final pipeline, offering a favourable cost–quality tradeoff.

### 5.2.2 Multi-Embodiment Co-training

We study two design axes that are critical for multi-embodiment co-training: the role of vision-language data during action learning and the projection policy for heterogeneous action spaces.

#### Impact of vision-language data on action learning.

Although vision-language supervision operates in discrete token space while action prediction targets continuous trajectories, the two objectives share a common perceptual and linguistic backbone. A natural question is whether retaining VL data during embodied fine-tuning helps or hurts action quality. We compare three configurations in Fig. 7: **(a)** *Action-only*: the backbone is fine-tuned exclusively on embodied trajectories with no VL supervision; **(b)** *Action + VL data*: a fraction of VL data (VQA, captioning, spatial grounding) is mixed into the training corpus.

![](images/606b591fcbb66456fdfc3409e955cae77bb91a39abc67e30bd82ca3064c7a8aa.webp)

Figure 7: Vision-language co-training ablations. **(a) Impact of VL data on action learning.** Task-average success rate (%) across four benchmarks for VLA-Only (action data only) vs. VL+VLA (action + vision-language data co-training). On simpler benchmarks (Libero, Simpler-WidowX) the two configurations perform comparably, confirming that VL co-training introduces no interference. On benchmarks that demand fine-grained object recognition and compositional instruction parsing, VL+VLA yields clear gains: +4.9 pp on RoboCasa-GR1 (51.1% <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> 56.0%) and +4.6 pp on RoboTwin-2.0 (81.8% <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> 86.4%). **(b) Transferability of pretrained DiT.** SFT success rate (%) on RoboCasa-GR1 vs. training steps (k) when pairing the original Qwen3.5 VLM backbone with a DiT decoder initialised from scratch vs. a pretrained DiT. The pretrained DiT converges faster and reaches a higher peak.

As shown in Fig. 7 (a), mixing VL data into training yields clear benefits on manipulation benchmarks. On Libero and Simpler-WidowX, VLA-Only and VL+VLA achieve nearly identical success rates. On RoboCasa-GR1, which requires whole-body control in cluttered kitchen scenes with diverse objects and spatial configurations, VL+VLA improves over VLA-Only by **+4.9%** absolute (51.1% $\to$ 56.0%). Moreover, we attach the pretrained DiT to a fresh Qwen3.5-4B VLM and compare against a from-scratch baseline where the DiT is randomly initialised. As shown in Fig. 7 (b), the pretrained DiT consistently outperforms the from-scratch baseline throughout training, converging faster in early stages and reaching a higher peak success.

#### Projection design for heterogeneous embodiments.

Different robot platforms have different action dimensionalities and semantics (e.g. 7-DoF arm vs. 29-DoF whole-body). To learn a shared representation space across heterogeneous action formats, the projection between the DiT latent space and per-embodiment action vectors must reconcile this mismatch. To this end, we compare three representative designs.

*Multi-MLP.* Each embodiment owns a private encoder MLP that maps its native action dimension to the DiT hidden size, and a private decoder MLP that maps back. Let $d_i$ denote the action dimensionality of embodiment $i$, $h$ the DiT hidden size, and $N$ the number of embodiments. Each embodiment owns a private encoder $f_i^{\mathrm{enc}}\!: \mathbb{R}^{d_i}\!\to\!\mathbb{R}^{h}$ and decoder $f_i^{\mathrm{dec}}\!: \mathbb{R}^{h}\!\to\!\mathbb{R}^{d_i}$, totalling **$2h\!\sum_{i=1}^{N}\!d_i$** parameters.

*Concatenation.* Actions from all $N$ embodiments are concatenated into a single vector of dimensionality $D = \sum_{i=1}^{N} d_i$; each embodiment occupies a dedicated, non-overlapping segment. A shared encoder $f^{\mathrm{enc}}\!: \mathbb{R}^{D}\!\to\!\mathbb{R}^{h}$ and decoder $f^{\mathrm{dec}}\!: \mathbb{R}^{h}\!\to\!\mathbb{R}^{D}$ process the full vector (**$2h\!\sum_{i=1}^{N}\!d_i$** parameters), and each embodiment retrieves its predictions from the corresponding segment.

*Zero-Padding.* A single shared MLP encodes all embodiments; shorter action vectors are right-padded with zeros to $d_{\max} = \max_i\, d_i$ before encoding. A shared encoder $f^{\mathrm{enc}}\!: \mathbb{R}^{d_{\max}}\!\to\!\mathbb{R}^{h}$ and decoder $f^{\mathrm{dec}}\!: \mathbb{R}^{h}\!\to\!\mathbb{R}^{d_{\max}}$ process the padded vector (**$2h\,d_{\max}$** parameters); each embodiment reads only its $d_i$-dimensional prefix. Since $d_{\max} \leq \sum_i d_i$, *Zero-Padding* uses fewer projection parameters than both *Multi-MLP* and *Concatenation*.

|  | Single-Embodiment Training | Multi-Embodiment Co-training |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-6 | Bridge Only | Robocasa Only | Multi-MLP | Concat. | Zero-Pad |
| Bridge | 62.8 | — | **63.3** | 63.0 | 63.0 |
| Robocasa | — | 53.4 | 52.1 | 52.8 | **53.2** |

Table 10: **Projection design ablation.** Results are task-average success rates (%). All co-training variants share the same training recipe.

As shown in Table 10, all co-training projection designs achieve performance comparable to the single-embodiment baselines on both benchmarks (Bridge single-train 62.8% vs. co-train $\sim$63%; Robocasa single-train 53.4% vs. co-train 52–53%), confirming that multi-embodiment co-training introduces no significant penalty relative to training on each dataset independently. Among the three designs, performance differences are marginal ($<$1.2% absolute on both benchmarks), indicating that the choice of projection architecture has limited impact on task success once a shared latent space is established. However, Zero-Padding is architecturally the lightest: it requires only $2h\,d_{\max}$ projection parameters compared with $2h\sum_i d_i$ for Multi-MLP and Concatenation. We therefore adopt **Zero-Padding** as the default projection design.

### 5.2.3 Effect of RL Post-Training

We study whether RL on top of SFT provides additional gains, and whether those gains transfer to benchmarks not seen during RL training. To isolate the contribution of each post-training stage, we evaluate three checkpoints along the training pipeline: the CPT base model (**Qwen-VLA-Base**), the model after multi-task SFT (**+SFT**), and the model after RL refinement (**+RL**, i.e., Qwen-VLA-Instruct). RL rollouts are collected exclusively in SimplerEnv with sparse binary success rewards; no other benchmark data is used during the RL stage.

| **Stage** | **In-Distribution** | **OOD-static** | **OOD-dynamic (DOMINO)** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-6 (lr)7-7 (lr)8-9 | Simpler | RoboCasa | RoboTwin-E | RoboTwin-H | LIBERO | SimplerOOD | SR | MS |
| CPT | 64.3 | 40.4 | 64.3 | 66.4 | 90.8 | 25.3 | 21.1 | 37.4 |
| \+ SFT | 70.8 | 56.0 | 86.3 | 87.1 | 97.8 | 31.6 | 25.7 | 39.1 |
| \+ RL | **73.7** | **56.7** | 86.1 | **87.2** | **97.9** | **32.0** | **26.6** | **39.5** |

Table 11: **Cumulative effect of post-training stages.** Each row adds one stage on top of the previous checkpoint. RL rollouts are collected only in SimplerEnv. All numbers are success rates (%) except the DOMINO Manipulation Score (MS).

As shown in Table 11, each post-training stage provides complementary gains. SFT delivers large improvements across all benchmarks by specializing the general-purpose CPT representations to downstream task distributions. RL then provides a further uplift on top of SFT, with the largest gain on SimplerEnv (+2.9 pp, from 70.8% to 73.7%), the environment in which RL rollouts are collected. This confirms that directly optimizing closed-loop task success captures policy improvements that the imitation objective alone cannot.

More importantly, the RL gains are not confined to the training environment. On benchmarks that are *not* part of the RL rollout distribution, performance is preserved or mildly improved: RoboCasa increases by 0.7 pp, RoboTwin-Hard by 0.1 pp, LIBERO by 0.1 pp, and the OOD evaluation on SimplerEnv-OOD by 0.4 pp. RoboTwin-Easy exhibits negligible changes ($<$0.6 pp), confirming that RL does not cause catastrophic forgetting on held-out tasks. On the DOMINO dynamic manipulation benchmark, which tests zero-shot generalization to moving objects, both SR (25.7% $\to$ 26.6%) and MS (39.1 $\to$ 39.5) improve despite the complete absence of dynamic manipulation data during RL training. These results indicate that task-success optimization in simulation preserves performance with mild positive transfer: the policy learns to execute more decisively and recover from compounding errors, benefits that generalize across evaluation settings.

### 5.2.4 State Conditioning

Many robot learning methods condition the policy on explicit proprioceptive state (e.g., joint angles) in addition to visual observations, under the assumption that knowing the current robot configuration helps predict the next action. However, proprioceptive inputs also introduce embodiment-specific dependencies that may hinder cross-embodiment generalization, since different platforms have different joint spaces and kinematic structures. We examine whether explicit state conditioning benefits action learning in Qwen-VLA and, if so, where in the architecture the state should be injected. We compare three strategies on RoboTwin-2.0:

- **No State.** The model receives only visual observations and the language instruction. No proprioceptive information is provided to either the VLM backbone or the DiT action decoder.

- **State in VLM Prompt.** Joint angles are discretized into 256 bins per dimension and serialized into the language prompt, e.g., `"state: [34, 128, 67, 200, 55, 12, 88] pick up the bowl"`. The VLM processes state tokens together with images and the instruction; the DiT receives no additional state input.

- **State in DiT.** Joint angles are passed as continuous-valued vectors directly to the DiT action decoder as an additional conditioning input, bypassing the VLM entirely.

| Conditioning        | RoboTwin-Easy | RoboTwin-Hard |
|:--------------------|:-------------:|:-------------:|
| No State            |     88.7      |     87.4      |
| State in VLM Prompt |     89.3      |     88.7      |
| State in DiT        |     89.4      |     88.3      |

Table 12: State conditioning ablation on RoboTwin-2.0 (success rates, %).

As shown in Table 12, incorporating proprioceptive state yields only marginal gains regardless of the injection strategy: at most +0.7 pp on Easy and +1.3 pp on Hard relative to the vision-only baseline. The two injection strategies perform comparably ($\leq$0.4 pp difference), suggesting that neither the VLM’s semantic processing nor the DiT’s continuous conditioning offers a clear advantage for encoding joint-angle information. We attribute the limited impact of state conditioning to two factors. First, the multi-view visual observations already provide sufficient information about the robot’s current configuration, especially for tasks where the end-effector is visible in at least one camera view. Second, the flow-matching action decoder predicts relative action displacements rather than absolute poses, reducing the need for an explicit current-state reference. Given the limited benefits and the additional complexity of maintaining embodiment-specific state interfaces across diverse platforms, we opt not to include state conditioning in our default framework, keeping the embodiment-aware text prompt as the sole platform-specific input.

# 6 Conclusion

We presented **Qwen-VLA**, a unified vision-language-action model that extends the Qwen vision-language backbone from perception and reasoning to embodied action generation. By formulating manipulation, navigation, egocentric action modeling, and trajectory prediction within a shared action-and-trajectory prediction framework, Qwen-VLA enables a single model to learn from heterogeneous embodied data across tasks, environments, and robot embodiments. Through embodiment-aware prompt conditioning, a DiT-based flow-matching action decoder, large-scale joint pretraining, and SFT/RL post-training, Qwen-VLA achieves strong generalist performance while retaining flexibility across different control conventions. Our results suggest that language-grounded VLA models provide a practical path toward embodied intelligence by aligning multimodal perception, instruction understanding, embodiment constraints, and executable actions. Compared with visual prediction-centric world models, Qwen-VLA emphasizes grounding multimodal understanding into actions that can be executed by embodied agents. Together, these results indicate that VLA models can serve as an actionable interface between multimodal foundation models and embodied agents, bridging high-level language reasoning with low-level physical control.

# 7 Limitations and Future Work

Despite its generalist capabilities, Qwen-VLA still has several limitations. First, embodied action data remains far smaller and less diverse than vision-language pretraining data, limiting robustness to long-tail objects, environments, embodiments, and contact-rich interactions. Second, joint training across vision-language understanding, navigation, and action generation introduces optimization trade-offs. While action-oriented training improves policy learning, it can modestly regress some pure vision-language and navigation evaluations, suggesting the need for better objective balancing, data curricula, and modular specialization. Third, current evaluations are still largely short-horizon and benchmark-driven, leaving long-duration, failure-prone real-world deployment as an open challenge.

These limitations motivate several future directions. Scaling real-world interaction data through autonomous collection, simulation, and sim-to-real transfer will be critical for improving robustness. Large-scale human video, from both egocentric and third-person views, can provide physical priors and temporal abstractions beyond robot demonstrations. Future models should incorporate long-horizon planning, episodic memory, and world modeling, enabling agents to track state, decompose tasks, recover from failures, and anticipate action consequences. Finally, richer physical feedback such as force, tactile, and proprioceptive signals, combined with large-scale reinforcement learning in simulation and the real world, may further bridge the gap between language-grounded embodied understanding and reliable control.

# 8 Contributions and Acknowledgments

## Core Contributors

@LLLLL@ Qiuyue Wang$^{*}$ & Mingsheng Li$^{*}$ & Jian Guan$^{*}$ & Jinhui Ye & Sicheng Xie\
Yitao Liu & Junhao Chen & Zhixuan Liang & Jie Zhang & Xintong Hu\
Xuhong Huang & Pei Lin & Junyang Lin & Dayiheng Liu & Shuai Bai$^{\dagger}$\
Jingren Zhou & & & &\

## Contributors

@LLLLL@ Jiazhao Zhang & Haoqi Yuan & Gengze Zhou & Hang Yin & Ye Wang\
Yiyang Huang & Zixing Lei & Wujian Peng & Delin Chen & Yingming Zheng\
Jingyang Fan & Xianwei Zhuang & Xin Zhou & Haoyang Li & Anzhe Chen\
Tong Zhang & Xuejing Liu & Yuchong Sun & Ruizhe Chen & Zhaohai Li\
Chenxu Lü & Zhibo Yang & Tao Yu & Xionghui Chen &\

## Acknowledgements

We thank Jun Huang, Jianlou Si, Chao Wang, and Nana Jiang for their strong support on simulation environments and reinforcement learning.

$^{*}$Equal contribution. $^{\dagger}$Corresponding author.

## References

[1] Javier Romero, Dimitrios Tzionas, and Michael J Black. Embodied hands: modeling and capturing hands and bodies together. , 36(6):1–17, 2017.

[2] Peng Wang, Shuai Bai, Sinan Tan, Shijie Wang, Zhihao Fan, Jinze Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Yang Fan, Kai Dang, Mengfei Du, Xuancheng Ren, Rui Men, Dayiheng Liu, Chang Zhou, Jingren Zhou, and Junyang Lin. Qwen2-vl: Enhancing vision-language model’s perception of the world at any resolution. , 2024.

[3] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. Rdt-1b: a diffusion foundation model for bimanual manipulation, 2025.

[4] Hao-Shu Fang, Hongjie Fang, Zhenyu Tang, Jirong Liu, Chenxi Wang, Junbo Wang, Haoyi Zhu, and Cewu Lu. Rh20t: A comprehensive robotic dataset for learning diverse skills in one-shot, 2023.

[5] Homanga Bharadhwaj, Jay Vakil, Mohit Sharma, Abhinav Gupta, Shubham Tulsiani, and Vikash Kumar. Roboagent: Generalization and efficiency in robot manipulation via semantic augmentations and action chunking, 2023.

[6] Zhixuan Liang, Yao Mu, Mingyu Ding, Fei Ni, Masayoshi Tomizuka, and Ping Luo. Adaptdiffuser: diffusion models as adaptive self-evolving planners. In *Proceedings of the 40th International Conference on Machine Learning*, pages 20725–20745, 2023.

[7] AgiBot-World-Contributors, Qingwen Bu, Jisong Cai, Li Chen, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems, 2025.

[8] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. , 2025.

[9] Eric Jang, Alex Irpan, Mohi Khansari, Daniel Kappler, Frederik Ebert, Corey Lynch, Sergey Levine, and Chelsea Finn. Bc-z: Zero-shot task generalization with robotic imitation learning, 2022.

[10] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. $\pi_0$: A vision-language-action flow model for general robot control. , 2024.

[11] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. $\pi$0.5: A vision-language-action flow model for general robot control. Technical report, Physical Intelligence, 2025.

[12] Homer Walke, Kevin Black, Abraham Lee, Moo Jin Kim, Max Du, Chongyi Zheng, Tony Zhao, Philippe Hansen-Estruch, Quan Vuong, Andre He, Vivek Myers, Kuan Fang, Chelsea Finn, and Sergey Levine. Bridgedata v2: A dataset for robot learning at scale, 2024.

[13] Xu Cao, Tong Zhou, Yunsheng Ma, Wenqian Ye, Can Cui, Kun Tang, Zhipeng Cao, Kaizhao Liang, Ziran Wang, James M Rehg, et al. Maplm: A real-world large-scale vision-language benchmark for map and traffic scene understanding. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 21819–21830, 2024.

[14] Kai Chen, Yanze Li, Wenhua Zhang, Yanxin Liu, Pengxiang Li, Ruiyuan Gao, Lanqing Hong, Meng Tian, Xinhai Zhao, Zhenguo Li, et al. Automated evaluation of large vision-language models on self-driving corner cases. In *IEEE/CVF Winter Conference on Applications of Computer Vision*, pages 7817–7826, 2025.

[15] Xinyi Chen, Yilun Chen, Yanwei Fu, Ning Gao, Jiaya Jia, Weiyang Jin, Hao Li, Yao Mu, Jiangmiao Pang, Yu Qiao, et al. Internvla-m1: A spatially guided vision-language-action framework for generalist robot policy. , 2025.

[16] An-Chieh Cheng, Yandong Ji, Zhaojing Yang, Xueyan Zou, Jan Kautz, Erdem Biyik, Hongxu Yin, Sifei Liu, and Xiaolong Wang. : Legged robot vision-language-action model for navigation. In *Robotics: Science and Systems (RSS)*, 2025.

[17] Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. In *Robotics: Science and Systems (RSS)*, 2023.

[18] Haohan Chi, Huan-ang Gao, Ziming Liu, Jianing Liu, Chenyu Liu, Jinwei Li, Kaisen Yang, Yangcheng Yu, Zeda Wang, Wenyi Li, et al. Impromptu vla: Open weights and open data for driving vision-language-action models. In *Annual Conference on Neural Information Processing Systems Datasets and Benchmarks Track*, 2025.

[19] Matei Ciocarlie, Corey Goldfeder, and Peter Allen. Dexterous grasping via eigengrasps: A low-dimensional approach to a high-complexity problem. In *Robotics: Science and systems manipulation workshop-sensing and adapting to the real world*, 2007.

[20] StarVLA Community. Starvla: A lego-like codebase for vision-language-action model developing. , 2026.

[21] Charles Corbiere, Simon Roburin, Syrielle Montariol, Antoine Bosselut, and Alexandre Alahi. Retrieval-based interleaved visual chain-of-thought in real-world driving scenarios. , 2025.

[22] Dima Damen, Hazel Doughty, Giovanni Maria Farinella, Sanja Fidler, Antonino Furnari, Evangelos Kazakos, Davide Moltisanti, Jonathan Munro, Toby Perrett, Will Price, and Michael Wray. Rescaling egocentric vision: Collection, pipeline and challenges for epic-kitchens-100. , 130:33–55, 2022.

[23] Thierry Deruyttere, Simon Vandenhende, Dusan Grujicic, Luc Van Gool, and Marie Francine Moens. Talk2car: Taking control of your self-driving car. In *Proceedings of the conference on empirical methods in natural language processing*, pages 2088–2098, 2019.

[24] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. : A large-scale in-the-wild robot manipulation dataset, 2024.

[25] Karim Elmaaroufi, Liheng Lai, Justin Svegliato, Yutong Bai, Sanjit A Seshia, and Matei Zaharia. Graid: Enhancing spatial reasoning of vlms through high-fidelity data generation. , 2025.

[26] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, Kyle Lacey, Alex Goodwin, Yannik Marek, and Robin Rombach. Scaling rectified flow transformers for high-resolution image synthesis. In *Proceedings of the 41st International Conference on Machine Learning (ICML)*, pages 12606–12633, 2024.

[27] Jianwu Fang, Lei-lei Li, Junfei Zhou, Junbin Xiao, Hongkai Yu, Chen Lv, Jianru Xue, and Tat-Seng Chua. Abductive ego-view accident video understanding for safe driving perception. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 22030–22040, 2024.

[28] Heng Fang, Shangru Li, Shuhan Wang, Xuanyang Xi, Dingkang Liang, and Xiang Bai. Towards generalizable robotic manipulation in dynamic environments. , 2026.

[29] Zipeng Fu, Tony Z Zhao, and Chelsea Finn. Mobile aloha: Learning bimanual mobile manipulation with low-cost whole-body teleoperation. , 2024.

[30] Tao Jiang, Tianyuan Yuan, Yicheng Liu, Chenhao Lu, et al. Galaxea open-world dataset and G0 dual-system VLA model, 2025.

[31] Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, et al. Ego4d: Around the world in 3,000 hours of egocentric video. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 18995–19012, 2022.

[32] Yuhan Hao, Zhengning Li, Lei Sun, Weilong Wang, Naixin Yi, Sheng Song, Caihong Qin, Mofan Zhou, Yifei Zhan, and Xianpeng Lang. Driveaction: A benchmark for exploring human-like driving decisions in vla models. , 2025.

[33] Ryan Hoque, Peide Huang, David J. Yoon, Mouli Sivapurapu, and Jian Zhang. Egodex: Learning dexterous manipulation from large-scale egocentric video. In *International Conference on Learning Representations (ICLR)*, 2026.

[34] Xintong Hu, Xuhong Huang, Jinyu Zhang, Yutong Yao, Yuchong Sun, Qiuyue Wang, Mingsheng Li, Sicheng Xie, Yitao Liu, Junhao Chen, Yixuan Chen, Yingming Zheng, Shuai Bai, and Tao Yu. Finevla: Fine-grained instruction alignment for steerable vision-language-action policies, 2026.

[35] Yuichi Inoue, Yuki Yada, Kotaro Tanahashi, and Yu Yamaguchi. Nuscenes-mqa: Integrated evaluation of captions and qa for autonomous driving datasets using markup annotations. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pages 930–938, 2024.

[36] Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, George Bokinsky, Shihao Cao, Thomas Charbonnier, et al. $\pi_{0.7}$: a steerable generalist robotic foundation model with emergent capabilities. , 2026.

[37] Yang Tian, Yuyin Yang, Yiman Xie, Zetao Cai, Xu Shi, Ning Gao, Hangxu Liu, Xuekun Jiang, Zherui Qiu, Feng Yuan, Yaping Li, Ping Wang, Junhao Cai, Jia Zeng, Hao Dong, and Jiangmiao Pang. Interndata-a1: Pioneering high-fidelity synthetic data for pre-training generalist policy, 2025.

[38] Michael Janner, Yilun Du, Joshua Tenenbaum, and Sergey Levine. Planning with diffusion for flexible behavior synthesis. In *International Conference on Machine Learning*, pages 9902–9915. PMLR, 2022.

[39] Xiaosong Jia, Yuqian Shao, Zhenjie Yang, Qifeng Li, Zhiyuan Zhang, and Junchi Yan. Bench2drive-vl: Benchmarks for closed-loop autonomous driving with vision-language models. , 2026.

[40] Bo Jiang, Shaoyu Chen, Bencheng Liao, Xingyu Zhang, Wei Yin, Qian Zhang, Chang Huang, Wenyu Liu, and Xinggang Wang. Senna: Bridging large vision-language models and end-to-end autonomous driving. , 2024.

[41] Simar Kareer, Dhruv Patel, Ryan Punamiya, Pranay Mathur, Shuo Cheng, Chen Wang, Judy Hoffman, and Danfei Xu. Egomimic: Scaling imitation learning via egocentric video. In *2025 IEEE International Conference on Robotics and Automation (ICRA)*, pages 13226–13233. IEEE, 2025.

[42] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P Foster, Pannag R Sanketi, Quan Vuong, et al. Openvla: An open-source vision-language-action model. In *8th Annual Conference on Robot Learning*, 2024.

[43] Moo Jin Kim, Chelsea Finn, and Percy Liang. Fine-tuning vision-language-action models: Optimizing speed and success. , 2025.

[44] Jacob Krantz, Erik Wijmans, Arjun Majundar, Dhruv Batra, and Stefan Lee. Beyond the nav-graph: Vision and language navigation in continuous environments. In *European Conference on Computer Vision (ECCV)*, 2020.

[45] Alexander Ku, Peter Anderson, Roma Patel, Eugene Ie, and Jason Baldridge. Room-across-room: Multilingual vision-and-language navigation with dense spatiotemporal grounding. In *Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP)*, pages 4392–4412, 2020.

[46] Xuanlin Li, Kyle Hsu, Jiayuan Gu, Karl Pertsch, Oier Mees, Homer Rich Walke, Chuyuan Fu, Ishikaa Lunawat, Isabel Sieh, Sean Kirmani, Sergey Levine, Jiajun Wu, Chelsea Finn, Hao Su, Quan Vuong, and Ted Xiao. Evaluating real-world robot manipulation policies in simulation. , 2024.

[47] Yongkang Li, Kaixin Xiong, Xiangyu Guo, Fang Li, Sixu Yan, Gangwei Xu, Lijun Zhou, Long Chen, Haiyang Sun, Bing Wang, et al. Recogdrive: A reinforced cognitive framework for end-to-end autonomous driving. In *International Conference on Learning Representations*, 2026.

[48] Qixiu Li, Yu Deng, Yaobo Liang, Lin Luo, Lei Zhou, Chengtang Yao, Lingqi Zeng, Zhiyuan Feng, Huizhi Liang, Sicheng Xu, Yizhong Zhang, Xi Chen, Hao Chen, Lily Sun, Dong Chen, Jiaolong Yang, and Baining Guo. Scalable vision-language-action model pretraining for robotic manipulation with real-life human activity videos. In *IEEE International Conference on Robotics and Automation (ICRA)*, 2026.

[49] Lin Li, Qihang Zhang, Yiming Luo, Shuai Yang, Ruilin Wang, Fei Han, Mingrui Yu, Zelin Gao, Nan Xue, Xing Zhu, et al. Causal world modeling for robot control. , 2026.

[50] Dingkang Liang, Cheng Zhang, Xiaopeng Xu, Jianzhong Ju, Zhenbo Luo, and Xiang Bai. Cook and clean together: Teaching embodied agents for parallel task execution. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 40, pages 18415–18424, 2026.

[51] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. In *The Eleventh International Conference on Learning Representations (ICLR)*, 2023.

[52] Bo Liu, Yifeng Zhu, Chongkai Gao, Yifeng Feng, Qiang Liu, Yuke Zhu, and Peter Stone. : Benchmarking knowledge transfer for lifelong robot learning. , 2023.

[53] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. Rdt-1b: a diffusion foundation model for bimanual manipulation. In *International Conference on Learning Representations*, 2025.

[54] Hao Luo, Yicheng Feng, Wanpeng Zhang, Sipeng Zheng, Ye Wang, Haoqi Yuan, Jiazheng Liu, Chaoyi Xu, Qin Jin, and Zongqing Lu. Being-h0: Vision-language-action pretraining from large-scale human videos. , 2025.

[55] Hao Luo, Ye Wang, Wanpeng Zhang, Sipeng Zheng, Ziheng Xi, Chaoyi Xu, Haiweng Xu, Haoqi Yuan, Chi Zhang, Yiqing Wang, Yicheng Feng, and Zongqing Lu. Being-h0.5: Scaling human-centric robot learning for cross-embodiment generalization. , 2026.

[56] Ana-Maria Marcu, Long Chen, Jan Hünermann, Alice Karnsund, Benoit Hanotte, Prajwal Chidananda, Saurabh Nair, Vijay Badrinarayanan, Alex Kendall, Jamie Shotton, et al. Lingoqa: Visual question answering for autonomous driving. In *European Conference on Computer Vision*, pages 252–269, 2024.

[57] Mayank Mittal, Pascal Roth, James Tigue, Antoine Richard, Octi Zhang, Peter Du, Antonio Serrano-Muñoz, Xinjie Yao, René Zurbrügg, Nikita Rudin, Lukasz Wawrzyniak, Milad Rakhsha, Alain Denzler, Eric Heiden, Ales Borovicka, Ossama Ahmed, Iretiayo Akinola, Abrar Anwar, Mark T. Carlson, Ji Yuan Feng, Animesh Garg, Renato Gasoto, Lionel Gulich, Yijie Guo, M. Gussert, Alex Hansen, Mihir Kulkarni, Chenran Li, Wei Liu, Viktor Makoviychuk, Grzegorz Malczyk, Hammad Mazhar, Masoud Moghani, Adithyavairavan Murali, Michael Noseworthy, Alexander Poddubny, Nathan Ratliff, Welf Rehberg, Clemens Schwarke, Ritvik Singh, James Latham Smith, Bingjie Tang, Ruchik Thaker, Matthew Trepte, Karl Van Wyk, Fangzhou Yu, Alex Millane, Vikram Ramasamy, Remo Steiner, Sangeeta Subramanian, Clemens Volk, CY Chen, Neel Jawale, Ashwin Varghese Kuruttukulam, Michael A. Lin, Ajay Mandlekar, Karsten Patzwaldt, John Welsh, Huihua Zhao, Fatima Anes, Jean-Francois Lafleche, Nicolas Moënne-Loccoz, Soowan Park, Rob Stepinski, Dirk Van Gelder, Chris Amevor, Jan Carius, Jumyung Chang, Anka He Chen, Pablo de Heras Ciechomski, Gilles Daviet, Mohammad Mohajerani, Julia von Muralt, Viktor Reutskyy, Michael Sauter, Simon Schirm, Eric L. Shi, Pierre Terdiman, Kenny Vilella, Tobias Widmer, Gordon Yeoman, Tiffany Chen, Sergey Grizan, Cathy Li, Lotus Li, Connor Smith, Rafael Wiltz, Kostas Alexis, Yan Chang, David Chu, Linxi "Jim" Fan, Farbod Farshidian, Ankur Handa, Spencer Huang, Marco Hutter, Yashraj Narang, Soha Pouya, Shiwei Sheng, Yuke Zhu, Miles Macklin, Adam Moravanszky, Philipp Reist, Yunrong Guo, David Hoeller, and Gavriel State. Isaac lab: A gpu-accelerated simulation framework for multi-modal robot learning. , 2025.

[58] Yao Mu, Tianxing Chen, Shijia Peng, Zanxin Chen, Zeyu Gao, Yude Zou, Lunkai Lin, Zhiqiang Xie, and Ping Luo. Robotwin: Dual-arm robot benchmark with generative digital twins (early version). In *European Conference on Computer Vision*, pages 264–273. Springer, 2024.

[59] Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar, and Yuke Zhu. : Large-scale simulation of everyday tasks for generalist robots. In *Robotics: Science and Systems (RSS)*, 2024.

[60] Jiazhao Zhang, Anqi Li, Yunpeng Qi, Minghan Li, Jiahang Liu, Shaoan Wang, Haoran Liu, Gengze Zhou, Yuze Wu, Xingxing Li, Yuxin Fan, Wenjun Li, Zhibo Chen, Fei Gao, Qi Wu, Zhizheng Zhang, and He Wang. Embodied navigation foundation model, 2025.

[61] NVIDIA, :, Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi "Jim" Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, Joel Jang, Zhenyu Jiang, Jan Kautz, Kaushil Kundalia, Lawrence Lao, Zhiqi Li, Zongyu Lin, Kevin Lin, Guilin Liu, Edith Llontop, Loic Magne, Ajay Mandlekar, Avnish Narayan, Soroush Nasiriany, Scott Reed, You Liang Tan, Guanzhi Wang, Zu Wang, Jing Wang, Qi Wang, Jiannan Xiang, Yuqi Xie, Yinzhen Xu, Zhenjia Xu, Seonghyeon Ye, Zhiding Yu, Ao Zhang, Hao Zhang, Yizhou Zhao, Ruijie Zheng, and Yuke Zhu. Gr00t n1: An open foundation model for generalist humanoid robots, 2025.

[62] Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration 0. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, 2024.

[63] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 4195–4205, 2023.

[64] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. Fast: Efficient action tokenization for vision-language-action models. , 2025.

[65] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. , abs/1707.06347, 2017.

[66] Ryan Punamiya, Simar Kareer, Zeyi Liu, Josh Citron, Ri-Zhao Qiu, Xiongyi Cai, Alexey Gavryushin, Jiaqi Chen, Davide Liconti, Lawrence Y. Zhu, et al. Egoverse: An egocentric human dataset for robot learning from around the world. , 2026.

[67] Tianwen Qian, Jingjing Chen, Linhai Zhuo, Yang Jiao, and Yu-Gang Jiang. Nuscenes-qa: A multi-modal visual question answering benchmark for autonomous driving scenario. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 38, pages 4542–4550, 2024.

[68] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report, 2025.

[69] Qwen Team. Qwen3.5: Accelerating productivity with native multimodal agents, February 2026.

[70] Shihan Wu, Xuecheng Liu, Shaoxuan Xie, Pengwei Wang, et al. : An open-sourced bimanual robotic data collection for integrated manipulation, 2025.

[71] XLANG Lab. Introducing roboinf: A scalable data engine for generalist robot manipulation. <https://xlang.ai/blog/roboinf>, May 2026. Blog post.

[72] Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, Shichao Fan, Xinhua Wang, Fei Liao, Zhen Zhao, Guangyu Li, Zhao Jin, Lecheng Wang, Jilei Mao, Ning Liu, Pei Ren, Qiang Zhang, Yaoxu Lyu, Mengzhen Liu, He Jingyang, Yulin Luo, Zeyu Gao, Chenxuan Li, Chenyang Gu, Yankai Fu, Di Wu, Xingyu Wang, Sixiang Chen, Zhenyu Wang, Pengju An, Siyuan Qian, Shanghang Zhang, and Jian Tang. : Benchmark on multi-embodiment intelligence normative data for robot manipulation. In *Robotics: Science and Systems XXI*, RSS2025. Robotics: Science and Systems Foundation, June 2025.

[73] Chengkai Hou, Kun Wu, Jiaming Liu, Zhengping Che, et al. 2.0: A multimodal, bimanual mobile manipulation dataset for generalizable embodied intelligence, 2025.

[74] Ropedia. Xperience-10m: A large-scale egocentric multimodal dataset of human experience. <https://huggingface.co/datasets/ropedia-ai/xperience-10m>, 2026.

[75] Anthony Brohan, Yevgen Chebotar, Chelsea Finn, Karol Hausman, Alexander Herzog, Daniel Ho, Julian Ibarz, Alex Irpan, Eric Jang, Ryan Julian, et al. : Robotics transformer for real-world control at scale, 2022.

[76] John Schulman, Philipp Moritz, Sergey Levine, Michael Jordan, and Pieter Abbeel. High-dimensional continuous control using generalized advantage estimation. , 2015.

[77] Chonghao Sima, Katrin Renz, Kashyap Chitta, Li Chen, Hanxue Zhang, Chengen Xie, Jens Beißwenger, Ping Luo, Andreas Geiger, and Hongyang Li. Drivelm: Driving with graph visual question answering. In *European conference on computer vision*, pages 256–274, 2024.

[78] Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In *International Conference on Learning Representations*, 2021.

[79] Balakumar Sundaralingam, Siva Kumar Sastry Hari, Adam Fishman, Caelan Garrett, Karl Van Wyk, Valts Blukis, Alexander Millane, Helen Oleynikova, Ankur Handa, Fabio Ramos, Nathan Ratliff, and Dieter Fox. curobo: Parallelized collision-free minimum-jerk robot motion generation, 2023.

[80] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. , 2025.

[81] Shihao Wang, Zhiding Yu, Xiaohui Jiang, Shiyi Lan, Min Shi, Nadine Chang, Jan Kautz, Ying Li, and Jose M Alvarez. Omnidrive: A holistic vision-language dataset for autonomous driving with counterfactual reasoning. In *Proceedings of the computer vision and pattern recognition conference*, pages 22442–22452, 2025.

[82] Shaoan Wang, Jiazhao Zhang, Minghan Li, Jiahang Liu, Anqi Li, Kui Wu, Fangwei Zhong, Junzhi Yu, Zhizheng Zhang, and He Wang. : Embodied visual tracking in the wild. , 2025.

[83] Yihao Wang, Pengxiang Ding, Lingxiao Li, Can Cui, Zirui Ge, Xinyang Tong, Wenxuan Song, Han Zhao, Wei Zhao, Pengxu Hou, et al. Vla-adapter: An effective paradigm for tiny-scale vision-language-action model. In *Proceedings of the AAAI conference on artificial intelligence*, volume 40, pages 18638–18646, 2026.

[84] Meng Wei, Chenyang Wan, Xiqian Yu, Tai Wang, Yuqiang Yang, Xiaohan Mao, Chenming Zhu, Wenzhe Cai, Hanqing Wang, Yilun Chen, et al. Streamvln: Streaming vision-and-language navigation via slowfast context modeling. , 2025.

[85] Wei Wu, Fan Lu, Yunnan Wang, Shuai Yang, Shi Liu, Fangjing Wang, Shuailei Ma, He Sun, Yong Wang, Zhenqi Qiu, Houlong Xiong, Ziyu Wang, Shuai Zhou, Yiyu Ren, Kejia Zhang, Hui Yu, Jingmei Zhao, Qian Zhu, Ran Cheng, Yong-Lu Li, Yongtao Huang, Xing Zhu, Yujun Shen, and Kecheng Zheng. A pragmatic vla foundation model. , 2026.

[86] Sicheng Xie, Lingchen Meng, Zijie Diao, Haidong Cao, Zhiying Du, Shuyuan Tu, Jiaqi Leng, Qiuyue Wang, Mingsheng Li, Shuai Bai, Zuxuan Wu, and Yu-Gang Jiang. Unify robot actions in camera frame, 2026.

[87] Zhenhua Xu, Yujia Zhang, Enze Xie, Zhen Zhao, Yong Guo, Kwan-Yee K Wong, Zhenguo Li, and Hengshuang Zhao. Drivegpt4: Interpretable end-to-end autonomous driving via large language model. , 9(10):8186–8193, 2024.

[88] Yandan Yang, Shuang Zeng, Tong Lin, Xinyuan Chang, Dekang Qi, Junjin Xiao, Haoyun Liu, Ronghan Chen, Yuzhi Chen, Dongjie Huo, Feng Xiong, Xing Wei, Zhiheng Ma, and Mu Xu. : Vla foundation model for robotic manipulation with action manifold learning. , 2026.

[89] Chao Yu, Yuanqing Wang, Zhen Guo, Hao Lin, Si Xu, Hongzhi Zang, Quanlu Zhang, Yongji Wu, Chunyang Zhu, Junhao Hu, et al. Rlinf: Flexible and efficient large-scale reinforcement learning via macro-to-micro flow transformation. , 2025.

[90] Seungjun Yu, Seonho Lee, Namho Kim, Jaeyo Shin, Junsung Park, Wonjeong Ryu, Raehyuk Jung, and Hyunjung Shim. Waymoqa: A multi-view visual question answering dataset for safety-critical reasoning in autonomous driving. , 2025.

[91] Haoqi Yuan, Bohan Zhou, Yuhui Fu, and Zongqing Lu. Cross-embodiment dexterous grasping with reinforcement learning. In *International Conference on Learning Representations (ICLR)*, 2025.

[92] Jiazhao Zhang, Kunyu Wang, Rongtao Xu, Gengze Zhou, Yicong Hong, Xiaomeng Fang, Qi Wu, Zhizheng Zhang, and He Wang. Navid: Video-based vlm plans the next step for vision-and-language navigation. , 2024.

[93] Jiazhao Zhang, Kunyu Wang, Shaoan Wang, Minghan Li, Haoran Liu, Songlin Wei, Zhongyuan Wang, Zhizheng Zhang, and He Wang. : A video-based vision-language-action model for unifying embodied navigation tasks. , 2025.

[94] Jianke Zhang, Xiaoyu Chen, Qiuyue Wang, Mingsheng Li, Yanjiang Guo, Yucheng Hu, Jiajun Zhang, Shuai Bai, Junyang Lin, and Jianyu Chen. Vlm4vla: Revisiting vision-language-models in vision-language-action models. , 2026.

[95] Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, et al. X-vla: Soft-prompted transformer as scalable cross-embodiment vision-language-action model. , 2025.

[96] Ruijie Zheng, Dantong Niu, Yuqi Xie, Jing Wang, Mengda Xu, Yunfan Jiang, Fernando Castañeda, Fengyuan Hu, You Liang Tan, Letian Fu, Trevor Darrell, Furong Huang, Yuke Zhu, Danfei Xu, and Linxi Fan. Egoscale: Scaling dexterous manipulation with diverse egocentric human data. , 2026.

[97] Yuchen Zhou, Jiayu Tang, Xiaoyan Xiao, Yueyao Lin, Linkai Liu, Zipeng Guo, Hao Fei, Xiaobo Xia, and Chao Gou. Where, what, why: Towards explainable driver attention prediction. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 2675–2685, 2025.

[98] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. In *Conference on Robot Learning*, 2023.
