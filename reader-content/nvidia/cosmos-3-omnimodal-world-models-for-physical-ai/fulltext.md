---
id: nvidia:cosmos-3-omnimodal-world-models-for-physical-ai
title: Cosmos 3: Omnimodal World Models for Physical AI
source_url: https://arxiv.org/abs/2606.02800v4
source_sha256: d8f554d76b37d8c2ba504c628d7814176d7b0383c6c3bfa9f8389decda228d6e
arxiv_id: 2606.02800
arxiv_version: v4
arxiv_eprint_sha256: 82c45404b1d7cbae269d8360d9e209de06841186f588ccb9c8bde615e3fc8073
arxiv_main_tex: main.tex
---
# Cosmos 3: Omnimodal World Models for Physical AI

NVIDIA[^1]

|  |  |
|:---|:---|
| Cosmos | [github.com/nvidia/cosmos](https://github.com/nvidia/cosmos) |
| Cosmos-Framework | [github.com/nvidia/cosmos-framework](https://github.com/nvidia/cosmos-framework) |

|  |  |
|:---|:---|
| Cosmos3-Super | [huggingface.co/nvidia/Cosmos3-Super](https://huggingface.co/nvidia/Cosmos3-Super) |
| Cosmos3-Nano | [huggingface.co/nvidia/Cosmos3-Nano](https://huggingface.co/nvidia/Cosmos3-Nano) |
| Cosmos3-Super-Text2Image | [huggingface.co/nvidia/Cosmos3-Super-Text2Image](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image) |
| Cosmos3-Super-Image2Video | [huggingface.co/nvidia/Cosmos3-Super-Image2Video](https://huggingface.co/nvidia/Cosmos3-Super-Image2Video) |
| Cosmos3-Nano-Policy-DROID | [huggingface.co/nvidia/Cosmos3-Nano-Policy-DROID](https://huggingface.co/nvidia/Cosmos3-Nano-Policy-DROID) |

|  |  |
|:---|:---|
| SDG-PhyxSim | [huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes) |
| SDG-RobotSim | [huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Embodied-Robot-Scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Embodied-Robot-Scenes) |
| SDG-DriveSim | [huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Autonomous-Driving-Scenarios](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Autonomous-Driving-Scenarios) |
| SDG-SynHuman | [huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Digital-Human-Scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Digital-Human-Scenes) |
| SDG-Warehouse | [huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes) |

|  |  |
|:---|:---|
| Cosmos-HUE | [huggingface.co/datasets/nvidia/Cosmos-HumanEval-v1](https://huggingface.co/datasets/nvidia/Cosmos-HumanEval-v1) |

# 1 Introduction

Physical AI agents perceive, reason, and take actions to interact with the real world. However, training such agents directly in the real world is slow, expensive, and could be dangerous. To overcome these bottlenecks, we must construct a training facility to enable safe and scalable learning in simulated worlds, where Physical AI agents acquire two fundamentally coupled capabilities: *understanding* and *generation*. Understanding allows an agent to infer latent representations, semantics, and dynamics from partial observations, and generation empowers the agent to predict and simulate plausible futures, anticipating how the world evolves and how the agent should take actions in response. Prior work has largely treated these two pillars in isolation, leading to separate discriminative models for perception and reasoning, such as Vision-Language Models (VLMs); generative models for world simulation, such as Video Generation Models and Forward Dynamics Models; and action-prediction models, such as Vision-Language-Action Models (VLAs) and World-Action Models (WAMs).

We argue that this paradigm separation is fundamentally limiting: understanding requires reasoning about the future evolution of the world and the consequences of actions, while generation relies on a compact, structured representation of the world and agent behaviors. Unifying them into a single scalable framework is therefore essential for Physical AI. Consider a general home robot instructed to clean a dining table after dinner. Under the current paradigm, the robot must stitch together a disjointed suite of models: a VLM to locate dishware and generate an executable plan, a VLA or WAM to generate action sequences, and a Forward Dynamics Model or “World Model” to simulate and evaluate future states. This fragmented architecture is suboptimal and computationally wasteful. Can we instead design a single, unified model that natively addresses all essential capabilities for Physical AI agents?

We introduce Cosmos 3, a family of omnimodal world models that jointly model language, image, video, audio, and action for both understanding and generation. Serving as a general-purpose backbone for Physical AI, Cosmos 3 unifies a wide array of distinct model classes into a single framework (Fig. 1). Depending on the input-output configuration, Cosmos 3 seamlessly transitions between multiple operational modes: it can operate as a vision-language model for multimodal understanding and reasoning; a text-to-image generator, a video generator for text-to-video synthesis, image animation (image-to-video), future prediction (video-to-video), or synchronous audio-video generation; a world-action model for joint action prediction and environmental simulation. By unifying perception, simulation, and execution without architectural modifications, Cosmos 3 eliminates the need for fragmented, task-specific pipelines, enabling scalable learning through shared representations and joint multi-task supervision.

![](images/1dd5f1cb4cb0cc27e480e927f7e94bf6dc80aa9568dc8172f446139a2cc91964.webp)

Figure 1: **Cosmos 3 serves as a general-purpose backbone for Physical AI.** By jointly modeling language, image, video, audio, and action for both understanding and generation, Cosmos 3 unifies a wide range of model classes within a single network architecture, including vision-language models, image generation models, audio-visual generation models, policy or world-action models, forward dynamics models, and inverse dynamics models.

Scaling training data and environments for Physical AI agents remains a persistent bottleneck. Cosmos 3 offers a strong starting point to address this challenge in three ways: (i) synthetic data generation, (ii) task-specific specialization, and (iii) training environment (Fig. 2). In the near term, Cosmos 3 synthesizes high-fidelity, diverse visual data to enhance training for Physical AI agents. We demonstrate how we can post-train Cosmos 3 into a better synthetic data generator in Sec. 4.2.3 and Sec. 4.2.4. Since agents perceive and interact with environments through diverse embodiments and tasks, Cosmos 3 supports task- and embodiment-specific specialization on top of a shared model. As a powerful mid-training model for Physical AI, Cosmos 3 establishes a better starting point by modeling general world dynamics and action priors while remaining highly amenable to downstream adaptation. In practice, the model can be post-trained on target data for distinct applications without architectural modifications, enabling data-driven specialization that retains a common world representation thanks to its omnimodal design. Sec. 4.2.5 describes how we post-train Cosmos 3 into a highly capable world-action model on DROID. In the long term, Cosmos 3 is positioned to generate high-quality, complex training environments for Physical AI agents. To accelerate open research and deployment in Physical AI, we release our code, model checkpoints, curated synthetic datasets, and an evaluation benchmark under the OpenMDW-1.1 License at [github.com/nvidia/cosmos](https://github.com/nvidia/cosmos) and [huggingface.co/collections/nvidia/cosmos3](https://huggingface.co/collections/nvidia/cosmos3) .

![](images/24e0ba92fbfab68f6dc75299a8d052dd1a1c74b3c14e82b79279e4f6a254b1ea.webp)

Figure 2: **Cosmos 3 offers a strong starting point for training Physical AI agents.** Cosmos 3 can be post-trained on target data for distinct applications without architectural modifications. In this paper, we demonstrate how we post-train Cosmos 3 for better synthetic data generation (Sec. 4.2.3 and Sec. 4.2.4) and better robot policy (Sec. 4.2.5). In the future, we expect Cosmos 3 to play an essential role in generating high-quality, complex environments for training Physical AI agents.

|  | **Reasoning** | **Generation** |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | **General** | **Robotics** | **Smart infra.** | **Driving** | **Text2Image** | **Text2Video** | **Image2Video** | **Audio** | **FD: Robot** | **Policy: Robot** |
| **Cosmos3-Super** | <u>73.7</u> | <u>57.8</u> | **62.6** | **79.3** | **91.36$^{\ast}$** | **80.0** | **82.8** | 7.31 | **26.0$^{\ast}$** | \- |
| **Cosmos3-Nano** | 69.6 | 55.1 | <u>61.0</u> | <u>76.0</u> | 84.61 | <u>79.4</u> | <u>82.7</u> | <u>7.34</u> | <u>25.5$^{\ast}$</u> | **39.7$^{\ast}$** |
| Gemini 3.1 Pro$^\dagger$ | **77.5** | **58.2** | 58.6 | 47.2 |  |  |  |  |  |  |
| Qwen3-VL-32B | 72.8 | 52.6 | 56.1 | 40.7 |  |  |  |  |  |  |
| Qwen3-VL-8B | 68.9 | 48.5 | 52.7 | 46.4 |  |  |  |  |  |  |
| Gemma-4-31B | 69.8 | 51.0 | 51.3 | 36.6 |  |  |  |  |  |  |
| Gemma-4-E4B | 53.1 | 39.3 | 29.4 | 26.0 |  |  |  |  |  |  |
| Gemini 3 Pro Image$^\dagger$ |  |  |  |  | <u>90.85</u> |  |  |  |  |  |
| Qwen-Image-2512 |  |  |  |  | 84.25 |  |  |  |  |  |
| Veo-3.1$^\dagger$ |  |  |  |  |  | 79.1 | 82.6 | **7.45** |  |  |
| Wan2.2-A14B |  |  |  |  |  | 78.0 | 81.3 |  |  |  |
| Ctrl-World |  |  |  |  |  |  |  |  | 23.0 |  |
| $\pi_{0.5}$ |  |  |  |  |  |  |  |  |  | <u>28.1</u> |

Table 1: **Cosmos 3 results overview.** Cosmos 3 consistently outperforms specialized open-source baselines across all capabilities. Detailed results can be found in Sec. 6. In the table, $^\ast$ denotes post-trained Cosmos 3 variants; $^\dagger$ denotes closed models; gray-colored cells in each row indicate the model does not possess the corresponding capabilities.

We evaluate Cosmos 3 and its post-trained variants on a wide range of benchmarks, covering essential understanding and generation capabilities for Physical AI. Table 1 provides a summary of our benchmark results, detailed in Sec. 6. As shown in the table, Cosmos 3 establishes a new state-of-the-art across most capabilities, being highly competitive or outperforming specialized models.

The technical details of Cosmos 3 are organized as follows. Sec. 2 introduces the model architecture, including encoders for all modalities, the arrangement of multimodal tokens to enable different generation modes, the Mixture-of-Transformers (MoT) backbone, multimodal position embedding, and model variants. Sec. 3 outlines the training data for the reasoner and generator training. Sec. 4 details the training recipes for reasoner and generator. Sec. 5 describes infrastructure, including data, training, serving, and evaluation. Sec. 6 presents our experimental results. Sec. 7 discusses related work and Sec. 8 concludes the paper.

# 2 Model Architecture

Cosmos 3 is capable of processing multimodal inputs and generating multimodal outputs. Beyond language, vision (image and video), and audio, Cosmos 3 treats action as a core modality, introducing a dedicated class of action tokens. These action tokens bridge the physical world with language-based reasoning and video-based world modeling, linking directly to physically grounded control signals for real-world interaction. Cosmos 3 integrates modality-specific encoders to project different modalities into a unified representation space, which is then processed by a Mixture-of-Transformers (MoT) backbone. During inference, language tokens are generated via next-token prediction, while other modalities are generated through iterative denoising.

## 2.1 Encoders

Given an input sequence of language, vision, audio, and action, the first step is to embed them into a unified representation space using modality-specific encoders. To enable the shared transformer parameters and positional embeddings to distinguish between different modalities, we add a learnable, modality-specific embedding vector to each non-language modality before feeding it into the MoT backbone.

### 2.1.1 Image and Video

We adopt two separate encoders for visual input. For visual understanding, we use a ViT encoder pre-trained with vision-language alignment. For visual generation, we use the video VAE encoder from Wan2.2-TI2V-5B \[292\]. The ViT encoder has a $16\times16$ patch size, followed by a two-layer MLP that merges $2\times2$ tokens and projects them into the latent space of the transformer. Following Qwen3-VL \[235\], we also aggregate visual features from ViT via DeepStack \[189\] and insert text–based video timestamps interleaved with video frames \[45\]. The VAE compresses the input video temporally by $4\times$ and spatially by $32\times32$, implemented as $16\times16$ spatial compression followed by a $2\times2$ patch merge. We use a linear layer to project each VAE token into the transformer’s hidden dimension before feeding the latents into the MoT backbone. The ViT encoder for understanding is jointly trained with the backbone, while the VAE encoder for generation is kept frozen during training.

### 2.1.2 Audio

For audio generation, we adopt the audio VAE architecture from \[149\]. The raw stereo audio sampled at 48 kHz is encoded with a hop size of 1920 samples, resulting in 25 tokens per second of audio. The audio VAE is frozen during training. As with the other non-text modalities, audio tokens are projected into the transformer’s hidden dimension using a linear layer before entering the MoT backbone.

### 2.1.3 Action

We support action modeling across diverse embodiments, including autonomous vehicles, camera motion, robots, and egocentric human motion (head and hands). Since each domain exposes its own native control space—such as joint trajectories, steering commands, body poses, or camera transformations—we map them into a unified action interface that enables consistent multimodal reasoning, generation, and policy learning across domains.

**Action representations.** We use actions to denote causal variables that induce changes in the world state. Given consecutive video tokens, an action token $a_{t}$ represents the transition from the previous state $v_{t{-}1}$ to the current state $v_{t}$. Each embodiment source is transformed into a compact representation that captures a shared underlying geometric structure across different action domains, as illustrated in Fig. 3. At a high level, actions can include up to three components: ego poses for the agent’s main observation frame, effector poses for the agent’s effectors, and grasp states for the manipulation state. To avoid embodiment-specific controller details such as Proportional–Integral–Derivative (PID) parameters or low-level actuation interfaces, ego and effector poses are represented as pseudo-actions derived from state differences. For consecutive $\mathrm{SE}(3)$ poses $\mathbf{T}_{t-1}$ and $\mathbf{T}_t$, we represent motion as the relative transform $\Delta \mathbf{T}_t = \mathbf{T}_{t-1}^{-1}\mathbf{T}_t$. We use the 6D representation following \[351\] and the OpenCV convention for rotations where the z-axis is along the fingers/grippers and x-axis is to the right. Grasp states, however, are treated differently: rather than representing temporal differences, they directly encode the current manipulation state at time t.

For cameras and autonomous vehicles, actions are represented by ego poses only, without any effector poses or grasp states. For egocentric data, we use head-camera pose deltas as ego poses, wrist-pose deltas as effector poses, and fingertip positions in each wrist frame as grasp states \[328\]. For robotic data, we use head-camera pose deltas as ego poses, end-effector flange-pose deltas as effector poses \[182\], and continuous gripper open/close values as grasp states.

![](images/17e0a477c051f816d27d80ffba3395f55ded81dd92bc19a3c1c14c167ac10679.webp)

Figure 3: **Unified action representation.** We map heterogeneous embodiment controls into compact action vectors built from shared geometric components. Ego and effector motions are encoded as relative-pose pseudo-actions using 3D translation and 6D rotation (an over-parameterized rotation representation by Zhou [351], as the degree of freedom of rotation is 3), while grasp states directly encode the current manipulation state, such as fingertip positions for hands or gripper open/close values for robots. Domain-aware input and output projections handle heterogeneous action-vector lengths while preserving the shared semantic space.

**Action tokenization.** Our action representation maps diverse embodiments into a shared latent action space while preserving embodiment-specific structure and semantics. We therefore use domain-aware input and output projection layers with separate weight matrices for each embodiment domain \[350\], while sharing the MoT backbone. For an input $\mathbf{x} \in \mathbb{R}^{d_{\text{in}}^{(k)}}$, such as an egocentric action vector concatenating the head-pose delta, left and right wrist-pose deltas, and fingertip coordinates, and domain identifier $k \in \{1, \ldots, K\}$, the input projection is: $$\begin{equation}
    \mathbf{z} = \mathbf{W}_{\mathrm{in}}^{(k)} \mathbf{x} + \mathbf{b}_{\mathrm{in}}^{(k)}
\end{equation}$$

where $\mathbf{z} \in \mathbb{R}^{d_{\text{model}}}$ is the latent action token, $\mathbf{x}$ denotes the normalized action vector, and $\mathbf{W}_{\mathrm{in}}^{(k)} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{in}}^{(k)}}$ and $\mathbf{b}_{\mathrm{in}}^{(k)} \in \mathbb{R}^{d_{\text{model}}}$ are the domain-specific input projection matrix and bias.

To decode the tokens back to the original action space, we use a domain-specific output projection: $$\begin{equation}
    \mathbf{x} = \mathbf{W}_{\mathrm{out}}^{(k)} \mathbf{z} + \mathbf{b}_{\mathrm{out}}^{(k)}
\end{equation}$$ where $\mathbf{W}_{\mathrm{out}}^{(k)} \in \mathbb{R}^{d_{\text{in}}^{(k)} \times d_{\text{model}}}$ and $\mathbf{b}_{\mathrm{out}}^{(k)} \in \mathbb{R}^{d_{\text{in}}^{(k)}}$ are the domain-specific output projection matrix and bias. All projection parameters are initialized from scratch and optimized jointly with the MoT backbone. We convert the predicted 6D rotation back to a $3\times3$ $\mathrm{SO}(3)$ rotation matrix using singular value decomposition (SVD).

## 2.2 Token Arrangement and Generation Mode

Cosmos 3 is a unified model that supports various modalities and tasks. Different tasks can be formulated as interleaved multimodal sequences, each consisting of a series of segments from different modalities. Given a task, all segments are first encoded into embeddings using the modality-specific encoders described above. Once embedded, tokens from different modalities are packed using a unified format that applies across all tasks, which we describe next.

### 2.2.1 Token Arrangement

The input token sequence consists of two subsequences: an autoregressive (AR) subsequence followed by a diffusion (DM) subsequence.

The **AR subsequence** is responsible for reasoning and understanding. It contains language tokens as well as video and image tokens embedded by the ViT encoder. All AR tokens are routed to a dedicated set of parameters in the transformer decoder layers.

The **diffusion subsequence** follows the AR subsequence and contains video and image tokens from the VAE encoder, as well as audio and action tokens. During generation, the model iteratively denoises the noisy diffusion tokens to produce the corresponding clean tokens. Diffusion tokens are routed to a separate parameter set from that used by AR tokens, while still interacting with AR tokens through joint attention in each of the transformer decoder layers.

For any given task, we apply the same format to arrange these tokens: (1) autoregressive tokens are placed before diffusion tokens; (2) within the diffusion subsequence, for each modality, clean conditioning tokens are placed before noisy diffusion tokens; and (3) within both the conditioning and diffusion subsequence, tokens are ordered by vision, audio, and action modality. By using this unified format, Cosmos 3 can support various generation tasks, which we detail below.

### 2.2.2 Generation Mode

Cosmos 3 supports different modalities: language, vision, audio, and action. We denote clean vision, audio, and action tokens as $v$, $s$, and $a$, respectively, and their noisy counterparts with tildes: $\tilde{v}$, $\tilde{s}$, and $\tilde{a}$. Given these modalities, the supported generation modes are listed as follows:

- **Language.** For language generation, the input contains only the autoregressive subsequence, and the generation-specific diffusion parameters are not activated. Image and video inputs, if present, are embedded by the ViT encoder and placed in the autoregressive subsequence. In this setting, Cosmos 3 operates like a standard VLM.

- **Text-to-Image.** In this mode, the autoregressive subsequence contains the language tokens, while the diffusion subsequence contains the noisy target image tokens embedded by the VAE encoder. The entire sequence of tokens becomes: $$\begin{equation}
      \mathbf{S}_{\mathrm{T2I}} = [\mathbf{S}_{\mathrm{AR}},\; \tilde{v}_{1}],
  \end{equation}$$ where $\mathbf{S}_{\mathrm{AR}}\triangleq [l_{1},\ldots,l_{n}, \langle\text{EOS}\rangle, \langle\text{BOG}\rangle]$ is the AR prefix shared by all modes below ($l_{1},\ldots,l_{n}$ are the language tokens; $\langle\text{EOS}\rangle$ and $\langle\text{BOG}\rangle$ are the end-of-sentence and begin-of-generation special tokens), and $\tilde{v}_{1}$ is the noisy image token.

- **Text-to-Video (+Audio).** This mode is similar to Text-to-Image, but the diffusion subsequence contains the noisy target video tokens instead. When audio is (optionally) generated jointly, noisy audio tokens are appended after the noisy vision tokens. In summary, the packed sequence becomes: $$\begin{equation}
      \mathbf{S}_{\mathrm{T2V+Audio}} = [\mathbf{S}_{\mathrm{AR}},\; \tilde{v}_{1:N},\; \tilde{s}],
  \end{equation}$$ where $N$ is the number of latent video frames.

- **Image-to-Video/Video-to-Video (+Audio).** This mode introduces an initial conditioning image or a number of initial video frames, and the model generates the complete continuation conditioned on them and the text prompt. In the diffusion subsequence, the clean conditioning image or video tokens are followed by the noisy target video tokens:

  $$\begin{equation}
      \mathbf{S}_{\mathrm{V2V}} = [\mathbf{S}_{\mathrm{AR}},\; v_{1:P},\; \tilde{v}_{P+1:N}],
  \end{equation}$$ where $P$ is the number of conditioning latent frames. When $P=1$, the task becomes Image-to-Video, while $P>1$ corresponds to Video-to-Video. When audio is also generated, the audio tokens are appended similarly to the Text-to-Video case.

- **Video transfer.** In this task, the input consists of a control video (e.g. , edge, or depth) together with a text description, and the model generates the corresponding RGB video. The token layout is similar to that of Video-to-Video, with the control-video tokens used as conditioning tokens and the RGB video tokens used as noisy target tokens:

  $$\begin{equation}
      \mathbf{S}_{\mathrm{Transfer}} = [\mathbf{S}_{\mathrm{AR}},\; v^{\mathrm{ctrl}}_{1:N},\; \tilde{v}_{1:N}],
  \end{equation}$$ where $v^{\mathrm{ctrl}}_{1:N}$ are the clean VAE-encoded tokens of the control video.

- **Action.** Cosmos 3 supports three generation modes for action—forward dynamics, inverse dynamics, and joint video-action prediction (policy). For a trajectory with consecutive video tokens, each action token $a_{t}$ represents the transition from $v_{t{-}1}$ to $v_{t}$. Forward dynamics predicts future visual states conditioned on observed context and clean action tokens, while inverse dynamics infers the action tokens that explain an observed visual transition. In policy mode, the model jointly predicts action and video tokens, enabling it to generate both the intervention and its expected visual consequence under the same sequence model. The conditional directions are summarized in Fig. 4.

![](images/18945b45e55bcf4cf22c069c56f09a113280cb8c8c706d2f7d88b374629887c6.webp)

Figure 4: **Action sequence configurations.** For a video-action data sample, Cosmos 3 constructs different training modes by varying which tokens are clean and which are noisy. The diagram shows a local temporal window in which action tokens lie between adjacent video tokens: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mi>t</mi></msub><annotation encoding="application/x-tex">a_{t}</annotation></semantics></math> connects <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mrow><mi>t</mi><mo>−</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">v_{t{-}1}</annotation></semantics></math> to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mi>t</mi></msub><annotation encoding="application/x-tex">v_{t}</annotation></semantics></math>, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">a_{t{+}1}</annotation></semantics></math> connects <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mi>t</mi></msub><annotation encoding="application/x-tex">v_{t}</annotation></semantics></math> to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">v_{t{+}1}</annotation></semantics></math>. Forward dynamics mode denoises vision tokens conditioned on clean action tokens; inverse dynamics mode denoises action tokens conditioned on clean vision tokens; and video-action (policy) mode denoises both vision and action tokens. Language and special tokens are omitted for compactness.

## 2.3 Mixture-of-Transformers (MoT) Architecture

Cosmos 3 adopts a **Mixture-of-Transformers (MoT)** architecture that processes a unified sequence of tokens from different modalities. At the layer level, each transformer decoder layer contains two sets of parameters: one for reasoning tasks, which processes tokens from the AR subsequence (reasoner), and one for generation tasks, which processes tokens from the diffusion subsequence (generator). Although Cosmos 3 shares similarities with unified generation models such as \[64\] in its decoder-layer structure, it differs in its training strategy, positional embeddings, and overall capabilities.

![](images/deeceb807d303a7a77a6c54d6a6c380c323a5a024a7bb0e7cf55e95e59734bea.webp)

Figure 5: **Mixture-of-Transformers (MoT) architecture of Cosmos 3.** **Left:** a single transformer operates on one token sequence comprising the autoregressive (<span style="color: blue!65!black">**AR**</span>) and diffusion (<span style="color: orange!75!black">**DM**</span>) subsequences: AR carries discrete text tokens and, optionally, ViT-encoded vision tokens, ending with `&lt;EOS&gt;` and a begin-of-generation token `&lt;BOG&gt;`, while DM carries continuous tokens from their respective encoders, noise-perturbed during training. Here we visualize all input tokens as noisy for simplicity; for generation modes such as image-to-video or video transfer, clean conditioning tokens precede the noisy targets within DM; see Sec. 2.2.2. Within each transformer block, AR tokens and DM tokens are processed by independent LayerNorms and MLPs (all co-initialized from a pre-trained VLM) and meet only at a shared self-attention operator. Let <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝑸</mi><annotation encoding="application/x-tex">\mathbf{Q}</annotation></semantics></math>, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝑲</mi><annotation encoding="application/x-tex">\mathbf{K}</annotation></semantics></math>, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝑽</mi><annotation encoding="application/x-tex">\mathbf{V}</annotation></semantics></math> be query, key, and value vectors in attention, where the subscript indicates which tower it is in. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝑸</mi><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi></mrow></msub><annotation encoding="application/x-tex">\mathbf{Q}_{\mathrm{AR}}</annotation></semantics></math> attends causally over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi mathvariant="bold-italic">𝑲</mi><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi></mrow></msub><mo>,</mo><msub><mi mathvariant="bold-italic">𝑽</mi><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi></mrow></msub></mrow><annotation encoding="application/x-tex">\mathbf{K}_{\mathrm{AR}}, \mathbf{V}_{\mathrm{AR}}</annotation></semantics></math> only, while <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi mathvariant="bold-italic">𝑸</mi><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">M</mi></mrow></msub><annotation encoding="application/x-tex">\mathbf{Q}_{\mathrm{DM}}</annotation></semantics></math> attends bidirectionally over the concatenated <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">[</mo><msub><mi mathvariant="bold-italic">𝑲</mi><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi></mrow></msub><mo>;</mo><msub><mi mathvariant="bold-italic">𝑲</mi><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">M</mi></mrow></msub><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">[\mathbf{K}_{\mathrm{AR}};\mathbf{K}_{\mathrm{DM}}]</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">[</mo><msub><mi mathvariant="bold-italic">𝑽</mi><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">R</mi></mrow></msub><mo>;</mo><msub><mi mathvariant="bold-italic">𝑽</mi><mrow><mi mathvariant="normal">D</mi><mi mathvariant="normal">M</mi></mrow></msub><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">[\mathbf{V}_{\mathrm{AR}};\mathbf{V}_{\mathrm{DM}}]</annotation></semantics></math>. In this way, diffusion is conditioned on the AR context, while AR remains autoregressively self-contained. Outputs are next-token predictions for Reasoner and denoised tokens for Generator (trained in practice with a flow-matching objective predicting velocity; we show the clean target here for clarity). **Right:** the attention mask, causal for AR and full for diffusion.

### 2.3.1 Dual-Tower Layer Structure

A standard transformer decoder layer consists of a self-attention operation, a feed-forward network, and some normalization layers. Instead of processing all token types with the same parameters, the MoT design uses two pathways, as shown in Fig. 5. Each pathway is a standard transformer layer with its own parameters, including layer normalization modules, attention projection matrices, and feed-forward networks. The two pathways are both initialized from the weights of a pre-trained Vision-Language Model (VLM), allowing Cosmos 3 to inherit strong language and visual reasoning capabilities while learning to generate high-fidelity videos. During both training and inference, the AR subsequence at the front is routed to the reasoner tower, while the diffusion subsequence at the back is routed to the generator tower.

### 2.3.2 Dual-Stream Joint Attention

Although the two towers use independent parameters, tokens from the diffusion subsequence interact with the AR subsequence through a dual-stream joint attention operation. Here we denote the query, key, and value vectors of the AR and diffusion subsequences as $\mathbf{Q}_\text{AR}$, $\mathbf{K}_\text{AR}$, $\mathbf{V}_\text{AR}$, $\mathbf{Q}_\text{DM}$, $\mathbf{K}_\text{DM}$, and $\mathbf{V}_\text{DM}$, respectively.

**Autoregressive subsequence attention.** Tokens in the AR subsequence attend only to tokens within the AR subsequence using *causal self-attention*; that is, each token can attend only to preceding tokens in the same sequence. This is fully consistent with the autoregressive property inherited from the VLM backbone, allowing the model to preserve the text-generation capability of the pre-trained VLM: $$\begin{equation}
    \mathbf{O}_\text{AR} = \operatorname{Attn}_\text{causal}\!\bigl(
        \mathbf{Q}_\text{AR},\; \mathbf{K}_\text{AR},\; \mathbf{V}_\text{AR}
    \bigr).
\end{equation}$$

**Diffusion subsequence attention.** Tokens in the DM subsequence use *full bidirectional attention*, with the union of AR and DM tokens serving as the keys and values. This allows each diffusion token to freely attend to the text prompts from the autoregressive subsequence, as well as to all other conditional and diffusion tokens in the sequence, thereby maintaining temporal and spatial consistency: $$\begin{equation}
    \mathbf{O}_\text{DM} = \operatorname{Attn}_\text{full}\!\bigl(
        \mathbf{Q}_\text{DM},\;
        [\mathbf{K}_\text{AR};\,\mathbf{K}_\text{DM}],\;
        [\mathbf{V}_\text{AR};\,\mathbf{V}_\text{DM}]
    \bigr),
\end{equation}$$ where $[\cdot \,; \cdot]$ denotes concatenation along the sequence dimension. We note that AR tokens are never updated based on DM tokens, preserving the causal integrity of the conditioning pathway.

## 2.4 Multimodal Position Embedding

Position embeddings inject temporal and spatial structure into the attention mechanism, encouraging tokens to attend more strongly to semantically and geometrically relevant tokens, often nearby in space or time. Since Cosmos 3 jointly models language, vision, audio, and action tokens within a unified attention framework, designing a position-embedding scheme that generalizes consistently across modalities is inherently challenging. Inspired by 3D Multimodal RoPE (MRoPE) \[20\], we design a 3D MRoPE with absolute temporal indexing to align video, audio, and action tokens along the same physical temporal axis. The original 3D MRoPE divides the hidden dimension of each attention head into temporal, height, and width components, where the temporal component records only the discrete token index. This design is sufficient for image and video understanding tasks, but it is inadequate for our setting, where video, audio, and action tokens may be generated simultaneously at different frame or sampling rates. In this case, tokens from different modalities must be aligned to an absolute physical temporal axis. We first introduce the base formulation, which follows the original 3D MRoPE design, and then describe our extensions and modifications, especially our absolute temporal modulation, which aligns the absolute temporal axis.

### 2.4.1 Position Index Allocation

**Autoregressive tokens.** For backward compatibility with language generation and image/video understanding models, position indices for all language tokens and ViT-encoded media tokens in the AR subsequence follow the original 3D MRoPE design. For language tokens, $t = h = w$ is set to the same monotonically increasing value, reducing 3D MRoPE to standard 1D RoPE behavior. For tokens from the ViT encoder, $t$ is shared by all tokens from the same frame, while the $h$ and $w$ indices vary independently according to the spatial location of each token. The allocation of the position index in the autoregressive subsequence is identical to the 3D MRoPE design in Qwen3-VL \[20\].

![](images/02725a69a92ef6bafbcc0562dc40fad8b8ba294e0e4ecd1d290dbbcc7b506bfc.webp)

Figure 6: **Illustrative coordinate assignment under 3D MRoPE.** **Left:** A packed token sequence containing language, video (two frames, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mo>×</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">2\times2</annotation></semantics></math> spatial grid each), audio, and action tokens. Each token receives a <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mi>t</mi><mo>,</mo><mi>h</mi><mo>,</mo><mi>w</mi><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(t, h, w)</annotation></semantics></math> triplet. Language tokens use <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>=</mo><mi>h</mi><mo>=</mo><mi>w</mi></mrow><annotation encoding="application/x-tex">t=h=w</annotation></semantics></math>; video tokens vary on all three axes; action and audio tokens use temporal coordinates only (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>h</mi><mo>=</mo><mi>w</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">h=w=0</annotation></semantics></math>). A modality offset <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> separates the text and vision temporal ranges. **Right:** FPS modulation maps frame indices to scaled temporal positions so that equal real-world durations occupy equal position ranges at 16, 24, and 30 FPS, where 24 FPS is our base frame-per-second.

**Diffusion tokens.** As illustrated in Fig. 6, video tokens vary across all three axes: $t$ advances with the temporal latent frame index, while $h$ and $w$ tile over the spatial grid $(0 \ldots H{-}1,\; 0 \ldots W{-}1)$ independently per frame. Image tokens are treated as single-frame videos and vary only in $(h, w)$. Both spatial and temporal indices are reset to zero at the start of each vision segment, so the model treats $t$, $h$, and $w$ as absolute within-video coordinates rather than positions in the global sequence. For example, in the video transfer task where the user provides a text prompt together with controlled video frames such as depth maps, both the clean control-video tokens and the noisy generated-video tokens start from the temporal offset of the last token in the autoregressive subsequence. All **audio tokens** and **action tokens** only carry temporal coordinates. The spatial indices are set to zero ($h = w = 0$). For audio tokens, the temporal index advances with each audio hop; for action tokens, the temporal index advances with each sampling step.

**Autoregressive and diffusion token margin.** In practice, we find that directly letting the diffusion tokens start from the temporal offset of the last autoregressive token leads to over-saturation and checkerboard artifacts in the initial video frames. This effect is especially pronounced in larger variants of Cosmos 3, such as the Super model. We hypothesize that this occurs because the last language token and the vision tokens from the first frame occupy adjacent temporal positions, resulting in nearly identical temporal embeddings. To address this issue, inspired by \[40\], we insert a fixed temporal gap between the autoregressive and diffusion subsequences, uniformly shifting the temporal indices of all the subsequent vision, audio, and action tokens. This creates a buffer in positional space that provides a clearer text-to-vision transition signal without requiring architectural changes or additional learnable embeddings. In all of our models, we set the gap to be $15000$.

### 2.4.2 Absolute Temporal Modulation

A single unit step along the temporal dimension may correspond to different physical time intervals across modalities or data sources. For example, when encoding videos at 60 FPS and 24 FPS, respectively, a temporal-index increment for 24-FPS video tokens corresponds to a physical time interval that is 2.5 times longer than that of 60-FPS video tokens. Similar discrepancies also arise for action and audio tokens, where different data sources may use different sampling rates. FPS modulation is designed to align tokens with different temporal resolutions onto a shared physical temporal axis by modulating the effective size of each temporal increment.

We first define the temporal steps per second (TPS) to characterize the physical temporal resolution. For video tokens, TPS is given by the video frame rate divided by the temporal compression factor, which is 4 in our case due to the video VAE encoder. For audio tokens, TPS is computed as $\mathrm{TPS}_{\mathrm{audio}} = \frac{48000}{1920} \approx 25$ (48 kHz, 1920 hop size). For action tokens, TPS is exactly the sampling frequency of the action data.

We then associate a unit length along the temporal dimension with a base TPS, denoted as $\mathrm{TPS}_{\mathrm{base}}$. For tokens in a given diffusion subsequence, we compute their corresponding TPS. When the temporal index needs to be increased by one unit step, the temporal increment $\delta t$ with the modulation is computed as $$\begin{equation}
    \delta t = \frac{\mathrm{TPS}_{\mathrm{base}}}{\mathrm{TPS}}.
\end{equation}$$ Since video constitutes the majority of our training data, and 24 FPS is the most common frame rate in our setting, we set $\mathrm{TPS}_{\mathrm{base}} = \frac{24}{4} = 6$ where $4$ is our video tokenizer’s temporal compression ratio.

## 2.5 Model Variants

Cosmos 3 is trained at three model scales: **Edge**, **Nano**, and **Super**, spanning a wide range of computational budgets from on-device deployment to large datacenter inference. **Edge** is a 4B-parameter model built upon a dense 2B-parameter transformer, **Nano** is a 16B-parameter model built upon a dense 8B-parameter transformer, and **Super** is a 64B-parameter model built upon a dense 32B-parameter transformer. All variants are initialized from pre-trained vision-language models (VLMs) and adopt the Mixture-of-Transformers (MoT) architecture described above. Table 2 summarizes the key architectural hyperparameters for each variant. Cosmos3-Nano and Cosmos3-Super models are released in this paper. Cosmos3-Edge model will be included in a later release.

**Cosmos3-Edge** uses the design of a 2B dense transformer of $28$ layers, $2048$ hidden size, $16$ attention heads, $8$ key-value heads, a head dimension of $128$, and $9216$ FFN dimension. We train the LLM from scratch using the Megatron codebase. The design of the LLM largely follows the Qwen3-1.7B architecture, with two notable differences: it removes QK normalization and uses ReLU-squared as the FFN activation, which is paired with the Edge FFN dimension reported in Table 2.

**Cosmos3-Nano** adapts the Qwen3-VL 8B \[235\] architecture, with $36$ layers in the LLM, a hidden size of $4096$, $32$ attention heads, 8 key-value heads, a head dimension of $128$, and a FFN dimension of $12{,}288$.

**Cosmos3-Super** adapts the Qwen3-VL 32B \[235\] architecture, with $64$ layers in the LLM, a hidden size of $5120$, $64$ attention heads, $8$ key-value heads, a head dimension of $128$, and a FFN dimension of $25{,}600$.

| **Variant** | **LLM Layers** | **Hidden Dim** | **Attn Heads** | **KV Heads** | **Head Dim** | **FFN Dim** |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Cosmos3-Edge | 28 | 2,048 | 16 | 8 | 128 | 9,216 |  |
| Cosmos3-Nano | 36 | 4,096 | 32 | 8 | 128 | 12,288 |  |
| Cosmos3-Super | 64 | 5,120 | 64 | 8 | 128 | 25,600 |  |

Table 2: **Cosmos 3 MoT model variants.** All models share the dual-tower MoT architecture. “LLM Layers” refers to the number of transformer decoder layers; each layer carries independent parameter sets for the reasoner and generator towers. **Edge** uses a dense 2B parameter transformer trained from scratch, while **Nano** and **Super** are initialized from pre-trained Qwen3-VL weights.

# 3 Data

Training Cosmos 3 requires data for two complementary objectives: the Reasoner pathway learns to understand and reason about the world, while the Generator pathway learns to synthesize and simulate it, or act within it. Although both pathways share the same transformer and token representations, they rely on different types of training data. The Reasoner is trained on paired vision-language data, such as image-text and video-text pairs, to support tasks including question answering, spatial grounding, temporal reasoning, and action understanding. In contrast, the Generator is trained on large-scale multimodal corpora of images, videos, audio, and actions using reconstruction-based objectives rather than explicit annotations.

As a result, the two pathways follow different but complementary training curricula. Both adopt a multi-stage training strategy in which the data composition evolves over time. The Reasoner begins with broad vision-language pre-training and is later specialized through supervised fine-tuning on Physical AI tasks spanning robotics, autonomous driving, and spatial intelligence. This staged curriculum first establishes strong general capabilities before progressively introducing more specialized domain knowledge. The Generator begins with large-scale image, video, and audio pre-training, then progressively incorporates additional modalities such as actions, control-conditioned transfer, and targeted synthetic data to improve specific capabilities.

## 3.1 Reasoner Data

Our reasoner data curriculum contains approximately $24.2$M samples: $22.0$M for pre-training and $2.2$M for supervised fine-tuning from domain-specific Physical AI datasets and synthetically generated data. Table 3 summarizes the data modalities used in both stages. The pre-training stage is dominated by image–text and text-only data, providing broad general visual understanding. In contrast, the supervised fine-tuning stage shifts toward Physical AI specialization, with video–text samples comprising 50% of the mixture to strengthen spatiotemporal understanding and capabilities in robotics, smart infrastructure, and autonomous vehicle domains. Figure 7 summarizes this mixture by capability category for the two stages.

![](images/4541a7f7719bfb2b0a01270eec33a3f09d6750f7ce6ce0814f5c85689947b866.webp)

Figure 7: **Cosmos 3 Reasoner data composition by capability category.** We summarize the curated data mixture used to train Cosmos 3 Reasoner across the pre-training and supervised fine-tuning stages. The mixture contains 22.0M pre-training samples and 2.2M supervised fine-tuning samples spanning image–text, video–text, and text-only categories, with each ring showing the relative contribution of major capability streams such as OCR, visual question answering, reasoning, captioning, grounding, and instruction tuning.

| **Modality** | **Pre-training** | **Supervised Fine Tuning** |
|:-------------|-----------------:|---------------------------:|
| Image-text   |       18,814,952 |                  1,051,513 |
| Video-text   |        1,016,299 |                  1,079,200 |
| Text only    |        2,170,762 |                     40,960 |
| Total        |       22,002,013 |                  2,171,673 |

Table 3: **Cosmos 3 Reasoner data curriculum by modality and training stage.** Table values represent the number of media samples (image or video) for Image-text and Video-text rows and the number of conversations for the text-only row.

### 3.1.1 Pre-Training

We build our pre-training data mixture with 19.7M samples sub-selected from the Nemotron Nano 2 data collection \[203\] and 2.3M additional samples curated to enhance math, video, spatial grounding, and instruction-following capabilities. See Table 3 for details. The datasets we source are fed through a two-stage data curation pipeline consisting of semantic deduplication followed by AI-judge quality filtering before inclusion in the final training mixture.

**Semantic deduplication.** The first stage removes multimodal near-duplicates at the conversation level, where a conversation denotes the complete training example: an image or video paired with its instruction-response text, or a text-only instruction-response sample when no media is present. For each conversation, we compute a joint embedding that combines the media representation, when available, with the associated instruction-response text representation. Image-text and text-only conversations are embedded using Qwen3-VL-Embedding-8B \[236\], while video-text conversations are embedded using the Perception Encoder PE-Core-G14-448 \[32\]. The resulting concatenated embedding representation jointly captures visual and linguistic semantics, enabling the pipeline to distinguish visually similar samples with different task intents from truly redundant supervision.

To scale duplicate detection to production-scale datasets, we use clustering. Image-text, video-text and text-only samples are first partitioned using K-means clustering. Near-duplicate groups are then identified within each cluster using cosine similarity in the conversation-embedding space. Samples with similarity above a high threshold of $0.95$ are removed. This hierarchical design makes large-scale duplicate detection tractable while preserving sensitivity to redundancy in both visual content and task semantics.

**AI-judge quality filtering.** The second stage applies an AI judge to assess annotation quality on the deduplicated corpus. We use Gemma-4 as the vision-language judge \[97\], specifically the Gemma-4-31B-it model \[96\]. The judge is prompted as a training-data auditor and assigns rubric-based integer scores from $1$ to $5$ across three primary quality dimensions:

- *Faithfulness:* whether all response claims are grounded in the provided image, video, or textual context.

- *Completeness:* whether the response fully addresses the instruction without important omissions.

- *Correctness:* whether the response is factually, logically, and task-level accurate.

Faithfulness is particularly important for Cosmos 3 because unsupported visual claims can teach the model to hallucinate physical states, object attributes, or temporal events. Meanwhile, Completeness filters under-specified or partial responses, while Correctness removes supervision whose final answer or reasoning is inconsistent with the input. In addition to scalar scores, the judge also produces short evidence-based rationales, enabling targeted spot checks and auditing of the filtering behavior.

**Threshold-based dataset construction.** We construct multiple judge-filtered dataset variants from the same deduplicated base corpus using a minimum-threshold rule over the three quality dimensions. A sample is retained only if its Completeness, Correctness, and Faithfulness scores all meet or exceed a specified threshold. In other words, every retained example must simultaneously satisfy the minimum quality requirement across all three dimensions.

This filtering strategy is intentionally stricter than averaging the scores. Samples with a severe failure mode in any single dimension are removed even if they score highly on the remaining criteria. For example, a response that is highly detailed and logically correct but contains unsupported visual claims will still be filtered out due to low Faithfulness. In practice, we use conservative thresholding to eliminate clearly low-quality supervision while minimizing excessive distribution shift across capability domains.

Multimodal deduplication removes $4.23\%$ of the data as near-duplicate supervision. The AI-judge score distribution reveals that quality failures are not uniform across dimensions. We also analyze retention by capability category to ensure that quality filtering improves the corpus without unintentionally collapsing the skill distribution. At stricter thresholds, pruning becomes strongly category-selective: for example, referring-expression grounding is removed most aggressively, while image captioning and visual question answering also decline substantially, as the threshold increases from $2$ to $5$. Here, the threshold denotes the minimum acceptable AI-judge score on each quality dimension: a sample is retained only if its Completeness, Correctness, and Faithfulness scores are all above the threshold. OCR data is comparatively robust with a threshold of $2$ but drops materially at $5$. These trends motivate using the lowest non-trivial judge threshold, i.e. , $2$ for the primary mixture: it filters clear annotation failures while preserving the original coverage of reasoning, grounding, OCR, captioning, and VQA capabilities, thereby creating an optimal quality–quantity trade-off on the pre-training dataset. However, in the SFT stage, we use a threshold of $5$ to retain only the highest-confidence supervision examples, where annotation precision and response reliability are more critical than broad coverage. The AI-judge filter retains $78\%$ and $46\%$ of data at a threshold of $2$ and $5$, respectively.

The final pre-training mixture contains approximately 22M samples spanning OCR, grounding, question answering, reasoning, captioning, and instruction-following data, as shown in Table 3. Regarding the composition, OCR is the largest component, contributing $9.44$M samples ($42.9\%$), followed by 2D grounding with $3.62$M samples ($16.5\%$), visual QA with $2.48$M samples ($11.3\%$), and image reasoning with $1.66$M samples ($7.5\%$). The remaining mixture provides broad multimodal coverage through text QA ($1.35$M, $6.1\%$), image captioning ($1.30$M, $5.9\%$), video QA ($0.99$M, $4.5\%$), text instruction data ($0.82$M, $3.7\%$), visual instruction data ($0.34$M, $1.5\%$), and small amounts of video captioning and video reasoning data ($0.01$M each). This composition emphasizes strong image-text alignment, reading, and spatial grounding while retaining a lightweight video component that prepares the model for later supervised fine-tuning on temporal and video-reasoning tasks.

### 3.1.2 Supervised Fine-Tuning

In the supervised fine-tuning stage, we enhance the general spatial and temporal understanding capabilities and focus on curating data for the following three domains: autonomous vehicle, robotics, and smart infrastructure. In total, we train with 2.2M samples in this stage.

**General spatial understanding.** We enhance general spatial understanding through 2D and 3D grounding, augmented with both real and simulation data.

*2D and 3D grounding.* 2D grounding supports Physical AI tasks that require localization (objects, regions, parts, and landmarks), pointing, counting, and multi-image correspondences. We curate samples spanning detection, referring expressions, OCR/layout, visual-prompted description and VQA, pointing, trajectories, counting, and dense grounding. Boxes and points are normalized and converted into a unified JSON format. We curate 2D grounding data from synthetic and existing data, with a majority coming from LocateAnything \[301\] data, and we sample a high-quality subset from them. For 3D grounding data, we convert 3D scanned scenes into instruction-following training samples with camera-relative 3D boxes. Each object is annotated with label, center, dimensions, and orientation after canonicalization and intrinsic normalization \[33\]. Instead of chaining 2D grounding and 3D inference \[104, 184\], we directly supervise the final structured boxes.

*Real-world spatial understanding and grounding.* We combine several complementary QA types. Image-referring QA task requires pointing to a target object or to empty free space as normalized image coordinates given a natural-language expression \[355\]. Robotics spatial QA requires predicting placement points in free space and answers binary relative-position and reachability questions across ego-, world-, and object-centric reference frames \[262\]. We further include posed-scene multi-image QA, video-frame spatial QA, and multiple-choice questions that predict the relation between two objects from a fixed set (e.g. , left of, behind, on/above), including perspective-substituted viewpoints \[168\]. Together, these cover object references, free space, cross-view correspondence, camera motion, size, distance, direction, routes, counting, and room-scale reasoning.

*Simulator-grounded embodied spatial reasoning.* We bridge visual spatial QA and embodied action by deriving labels from executable simulator state. Answers are computed from cameras, object poses/boxes, depth, masks, visibility, and feasible regions, then checked by programmatic and VLM critics. The curriculum spans metric geometry, spatial frame, physical semantics, actionable grounding, viewpoint dynamics, and embodied composition, with multiple-choice question, numerical, point, box, binary, and text outputs.

**General temporal understanding.** We augment temporal capabilities along three axes: temporal event understanding, physical plausibility judgment, and structured spatiotemporal scene upsampling.

*Temporal event understanding.* We strengthen temporal and motion understanding with three complementary supervised data sources. First, human annotators create dense temporal captions: egocentric videos of everyday indoor tasks are labeled with atomic human-action descriptions and start/end timestamps, with actions averaging 1.8 seconds and 14.2 words. In addition, a broader video corpus of 55K videos (2.6K hours) provides 743K event triplets $(t_{\text{start}}, t_{\text{end}}, \text{caption})$ for event enumeration and query-conditioned localization. Second, to increase question diversity, we curate training data with the FoundationMotion pipeline \[88\], producing ten four-way multiple-choice questions per clip that probe action identity, temporal evolution, and fine-grained motion differences. Finally, we annotate camera motion patterns such as panning and zooming so the model can learn ego-camera movement.

*Physical plausibility judgment.* We strengthen Cosmos 3 Reasoner’s ability to judge physical plausibility in generated videos with two complementary supervised sources. First, we incorporate annotations from the Cosmos human evaluation described in Appendix F, which contains 13.5K human-graded $(\text{video}, \text{question}, \text{answer})$ tuples from 1K generated videos, covering visual integrity, temporal stability, geometry, anatomy, motion plausibility, and physical commonsense with categorical Yes/No/Unclear answers. Second, we adopt VideoPhy-2 \[23\], providing 3.4K action-centric videos spanning $200$ actions, each rated from $1$–$5$ for adherence to physical laws; its annotations cover conservation laws, gravity, collision dynamics, temporal causality, and spatial constraints, and are converted into supervised QA pairs where the model predicts a physics-adherence score.

*Structured spatiotemporal scene upsampling.* We curate paired data of under-specified user inputs and densely-structured captions. The input may be a text prompt, an image, or both, and the target is the paired structured-caption annotation described in Section 3.2.1. The Upsampler capability recovers spatial, temporal, and visual details that are implicit in the input, such as subject attributes, scene layout, camera framing, object interactions, and plausible future motion. To make the model robust to different request formats, we synthesize various instruction variants, with one variant being the canonical form, sampled more often, and by crossing different input-prompt lengths (e.g. , how detailed a description should be; brief, detailed, etc. ) with several prompting styles (e.g. , how the description should detail the scene; request, declarative, etc. ). The resulting supervision encourages the model to follow compact, direct, and stylized user requests and generate detailed scene descriptions while preserving the same structured output contract. Section 6.3.2 describes using the capability for Cosmos 3 image/video generation.

**Autonomous vehicle (AV).** We incorporate AV datasets spanning human-labeled and auto-labeled chain-of-thought reasoning, temporal event understanding, and 3D vehicle grounding.

*Action CoT.* Human-labeled CoT data from internal driving logs contains more than 10K videos with explicit driving decisions, covering weather, lighting, road conditions, traffic rules, ego-vehicle behaviors, critical objects, and causal links between scene elements and ego behavior. To scale this signal, we auto-label about 1.1M additional decision-rich videos from internal logs. For each video, we identify the meta-action transition keyframe as the decision moment and use state-of-the-art VLMs, raw video, ego trajectory, dynamic states, and meta actions to produce structured decisions, critical components, and concise reasoning traces.

*Temporal event localization.* We derive temporal event localization data from Nexar dashcam footage \[66\], with more than 24K videos covering collisions, near-collisions, hard braking, harsh acceleration, and sharp cornering. Clips are sampled at 6 FPS and capped at 300 seconds. We augment human-/auto-labeled data with dense captions of the scene, agents, interactions, ego behavior, and spatiotemporal context.

*3D vehicle grounding.* We train metric 3D vehicle grounding from the MADS dataset \[241\], which provides synchronized multi-camera sequences, world-scenario-map 3D annotations, camera intrinsics/extrinsics, and ego poses. We sample frames at ${\sim}1$ FPS and create open-vocabulary detection and referring-grounding QA, asking the model to enumerate vehicles or localize instances by relative position, lane, motion state, or distance. Answers are camera-frame 3D boxes parameterized by position, size, roll, pitch, yaw, and category label, filtered to visible, lightly occluded objects within $100$ m across diverse regions, lighting, and weather.

**Robotics and embodied AI.** We curate data for action CoT in robot manipulation, embodied reasoning, and healthcare robotic surgery understanding.

*Robot action Chain-of-Thought.* Action-CoT teaches Cosmos 3 Reasoner to turn a high-level embodied instruction and current frame into a 2D image-plane motion plan for robot end-effector control. Instead of free-form rationales, it structures reasoning through task-relevant locations, grounding points, move reasoning, and 2D waypoints, moving from perception to action in a compact, inspectable trace. The trace identifies manipulated objects, context objects, affordance points, and collision-free regions, localizes them as coordinates, and resolves the plan into pixel-space end-effector waypoints. Data is built with a modular pipeline because grounding, localization, and manipulation planning require different skills: Qwen3-VL-72B-Instruct \[20\] generates grounding rationales and move reasoning, Molmo-7B \[63\] localizes referring expressions, and motion-plan targets come from MolmoAct \[150\] or tracked DROID \[134\] episodes.

*Embodied reasoning.* We strengthen Cosmos for embodied reasoning with temporal localization, task planning, and robotics embodied QA data. For robot manipulation, we target the MimicGen \[185\] bottleneck of segmenting demonstrations into object-centric subtasks with precise timestamp boundaries, using 60 held-out videos for zero-shot evaluation and a supervised fine-tuning set of 3.6K Omniverse-rerendered videos across six tasks, with timestamps derived from object trajectories and joint kinematics and manually verified. For long-horizon planning, we curate 83K BEHAVIOR-1K \[152\] samples that map a scene frame and candidate action list to the ground-truth action. We also add ERQA robotics QA from EO-Data-1.5M \[77\], covering task planning, affordances, failure detection, physical commonsense, localization, referring, relations, and trajectory prediction.

*Healthcare robotic surgery understanding.* We curate a robotic-assisted surgery VQA dataset with 398K multi-turn conversations over 2.2M images. The data is collected from exocentric operating-room cameras, an egocentric robotic detail camera, and console displays inspired by ORQA \[216\]. Most samples combine multiple viewpoints and include tracker metadata (tool states, 3D translations, Euler rotations) and robot metadata (surgical phase and step) as contextual hints. The tasks cover tool recognition, localization, yes/no classification, scene graphs, monitor-text transcription, personnel counting, distance/time estimation, action labeling, and surgical-step recognition.

**Smart infrastructure.** We curate three complementary smart-infrastructure data sources, covering warehouse spatial intelligence, dense pedestrian localization, and traffic and anomaly reasoning.

*Warehouse spatial intelligence.* We use PhysicalAI-Spatial-Intelligence-Warehouse \[270\], a synthetic Omniverse corpus spanning 44 warehouse scene collections and 40 camera views. From 93K RGB–D images and 873K QA pairs, we subsample 80K balanced examples covering object counting, metric distance, grounding, and binary spatial relations over pallets, boxes, forklifts, shelves, and operator zones.

*Dense pedestrian localization.* We curate annotations with 208K images from 44 scenes and 5.6M manually labeled person boxes. All person bounding boxes are manually labeled by human annotators, and personally identifiable information is redacted via blurring prior to annotation and release to ensure subject anonymity.

*Traffic and anomaly reasoning.* We combine synthetic ITS collision supervision, real traffic-event reasoning, and surveillance anomaly verification. CARLA \[1\] clips train binary collision prediction between marked vehicle pairs in unprotected-left-turn and T-bone scenarios, with Cosmos-Transfer2.5 \[55\] augmentation yielding 3.4K labeled pair queries. TAR \[205\] contributes 3,6K traffic-camera videos (26 hours) and 44K annotations spanning QA, temporal reasoning, causal linkage, scene description, and summarization, with hierarchical CoT auto-labels cross-checked against human annotations. To broaden anomaly coverage beyond traffic, we also curate 1K internal surveillance clips for binary tailgating verification.

## 3.2 Generator Data

Our Generator training follows a progressive multi-stage curriculum that introduces new modalities incrementally over the course of training, starting with images, videos, and audio during pre-training, and later incorporating actions and interleaved multimodal content during mid-training. Cosmos 3 is positioned as a good starting point for various Physical AI applications. To show its capabilities, we take the mid-trained checkpoints Cosmos3-Nano and Cosmos3-Super and post-train them to produce domain experts using specialized post-training datasets, including Cosmos3-Super-Text2Image, Cosmos3-Super-Image2Video, and Cosmos3-Nano-Policy-DROID. These models share the same architecture as their corresponding mid-trained models. Fig. 8 summarizes the Generator training curriculum across modalities and stages.

![](images/12b4a4a1a2450f139fa740db197e1d52e987263e5cf5450218b751773d4572ba.webp)

Figure 8: **Generator data curriculum.** Each row is a training mode; each column is a training stage. Colored cells show the number of training samples used at that stage; gray cells (—) indicate the mode is not active. The video row covers text-to-video, image-to-video, and video-to-video continuation; V2V uses clean conditioning-video prefixes and noisy future-video targets. Action and video transfer data are first introduced during mid-training. Mid-training yields the base **Cosmos3-Nano** and **Cosmos3-Super** models (shown between the Mid-training and Post-training columns), which then enter post-training. Post-training is conducted independently for each modality, yielding the specialized models listed on the right: **Cosmos3-Super-Text2Image**, **Cosmos3-Super-Image2Video**, and **Cosmos3-Nano-Policy-DROID**. We note that these specialized models share the exact same architecture with their corresponding mid-train models.

### 3.2.1 Image and Video

Image and video data curation follows a set of carefully designed processing, annotation, and filtering pipelines: (1) collecting raw data and performing pre-processing; (2) computing embeddings and conducting deduplication; (3) categorizing samples and applying basic filtering; (4) annotating data; and (5) grouping samples into training-ready shards based on their resolution and duration. To improve generation quality for Physical AI scenarios and other challenging cases, we introduce synthetic data into the visual-generation data mixture. We organize the resulting data into pre-training data and higher-quality mid-training and post-training data.

**Pre-training.** In the pre-training stage, we use $767$M images and $347.7$M video clips processed from $7.8$B raw images and $3$B raw source videos. In the resulting corpus, $720$p and $480$p are the dominant resolutions for both images and videos. Specifically, $720$p accounts for $26.8\%$ of images and $36.4\%$ of videos, while $480$p accounts for $26.0\%$ of images and $30.8\%$ of videos. In addition, $25.2\%$ of images and $12.2\%$ of videos are at 1080p resolution or higher. The most common aspect ratio is 16:9, accounting for $52.0\%$ of images and $97.3\%$ of videos. For images, the second most common aspect ratio is 1:1, accounting for $25.2\%$ of the retained image corpus. The raw data is processed and filtered using the pipeline described below:

- *Raw data collection and processing.* We collect billions of raw images and videos from diverse data sources, recording the raw media content together with associated metadata such as raw captions and descriptions. For videos, we additionally apply scene-change detection using TransNetV2 \[265\] to segment long videos into temporally consistent clips. We then use `ffmpeg cropdetect` to detect and remove black borders, and re-encode all video clips into a canonical format to standardize storage and ensure playback integrity.

- *Embedding and deduplication.* Raw data contains a large amount of repeated image and video content, and its concept distribution is often highly imbalanced. To remove duplicate content and establish a foundation for concept balancing and evaluation, we embed the media content into vectors. For images, we use Qwen3-VL-Embedding-8B \[236\]; for videos, we use nvidia/Cosmos-Embed1-448p \[202\]. We sample $147$M images and $400$M video clips from the full data corpus and independently run cuML KMeans with $20,000$ clusters for each data type \[58, 140\]. We then assign each image or video clip to its nearest cluster and perform near-duplicate removal within each cluster based on cosine similarity scores.

- *Categorization and basic filtering.* We use a small suite of in-house VLM models for semantic tagging and quality filtering. Both image and video data are classified into $47$ hierarchical categories, including General and Physical AI domains. For image filtering, a dedicated model annotates attributes such as collage and produces aesthetic and photorealism scores. Images are retained only if their aesthetic score exceeds a predefined threshold. Images tagged as collage, watermark, white background, or NSFW are discarded. For synthetic images not intended for text rendering, we additionally filter them based on their photorealism score, retaining only those above a specified threshold. For video filtering, we use three continuous quality scores—DOVER aesthetic quality \[67\], DOVER technical quality, and VTSS training suitability \[141\], each on a 0–9 scale—together with approximately $100$ binary artifact tags. Major artifacts (split-screen layouts, rotated videos, static videos) lead to rejection, while minor artifacts (text overlays, motion blur, compression noise) are flagged but retained in the pre-training data.

**Mid-training.** The mid-training stage aims to improve generation quality using carefully selected high-quality data and to equip the model with additional capabilities, including both domain-specific capabilities, such as Physical AI, and new tasks, such as video transfer. The data is drawn from three sources: (1) high-quality images and videos; (2) synthetic images and videos; and (3) video-transfer data.

- *High-quality images and videos.* We select data using stricter filtering rules and sample data more heavily from hard-case concepts to mitigate the long-tailed distribution. For real images, samples must satisfy per-aspect-ratio resolution thresholds and a strict DOVER aesthetic-score cutoff. We also include synthetic and text-rendering subsets. Synthetic images, curated through careful rejection sampling, broaden coverage of uncommon visual concepts and object compositions, while text-rendering images address the underrepresentation of legible in-image text. The resulting mid-training image mixture has effective proportions of $60\%$ real images, $36\%$ synthetic images, and $4\%$ text-rendering images. For video, we similarly apply stricter resolution and aesthetic filtering to select clips from the pre-training pool, which constitute $46.0\%$ of the mid-training video mixture. We then incorporate additional high-quality, domain-specific clips from robotics, autonomous driving, human activity, and egocentric human-object interaction sequences, targeting embodied-AI and manipulation scenarios; these clips constitute another $43.9\%$ of the mixture. To further improve robustness on difficult and corner-case concepts, such as human motion, high-speed complex motion, and fine-grained manipulation, we collect additional capability-oriented data focused on these hard cases, which accounts for the remaining $10.1\%$ of mid-training videos.

- *Synthetic data.* Although our pre-training corpus is highly diverse, its concept distribution remains long-tailed. As a result, the model receives comparatively limited exposure to rare but important Physical AI domains and scenarios, such as robotics, autonomous driving, and warehouse environments. In these settings, the model often struggles to understand scene dynamics, physical interactions, and long-horizon behavior. To address these limitations, we construct a large-scale synthetic data corpus with the following subsets: 1) Physical-Interaction-Scenes *(SDG-PhyxSim)* focusing on rigid-body collisions, articulated object dynamics, deformable materials, fluid dynamics, and optical effects; 2) Embodied-Robot-Scenes *(SDG-RobotSim)* for manipulation and locomotion sequences across 6–8 robot embodiments and diverse task categories; 3) Autonomous-Driving-Scenarios *(SDG-DriveSim)* covering both routine and corner-case traffic scenarios; 4) Digital-Human-Scenes *(SDG-SynHuman)* designed to improve modeling of human dynamics, camera-motion priors, and multi-character interactions; and 5) Warehouse-Operation-Scenes *(SDG-Warehouse)* for warehouse safety containing human-forklift interaction scenarios. Refer to Appendix C for more details on the construction of the synthetic data and analysis. We release all SDG datasets to support the community.

- *Video transfer data.* Transfer data equips the Generator with control-conditioned generation capabilities. Given a spatial control signal, such as an edge map, blurred frame, depth map, segmentation map, or world-scenario map, together with a text description, the model is trained to generate an RGB video. We select $3$M videos from the pre-training video pools, focusing on high-quality videos and physical-AI domains such as robotics and autonomous driving. For edge and blur control, we compute the control signals on the fly during training using Canny edge detection, Gaussian blur, and bilateral filtering with randomly sampled parameters. For depth and segmentation control, we pre-compute the control signals using Video Depth Anything \[49\] and SAMv2 \[237\], respectively. For world-scenario-map control, we use the MADS dataset collected by Cosmos-Drive-Dreams \[241\]. MADS contains $1.1$M samples, each with seven synchronized camera views: front-wide, front-tele, cross-left, cross-right, rear-left, rear-right, and rear-tele. The videos are recorded at $30$ FPS and accompanied by per-camera world-scenario-map control inputs that encode lane lines, road boundaries, traffic lights, and dynamic 3D bounding boxes for vehicles and pedestrians. The dataset covers 14 geographic regions, including the United States, Germany, Japan, and the United Kingdom, across 25 country-duration partitions.

**Post-training.** We construct post-training datasets for training domain-specialized Cosmos 3 models, such as Cosmos3-Super-Text2Image and Cosmos3-Super-Image2Video.

The post-training image corpus is a compact, carefully curated set drawn from three sources: synthetic images, text-rendering images, and high-quality real images. General web-scale pre-training data is excluded entirely in favor of high-fidelity content that directly targets generation quality and capability gaps.

The post-training video corpus is assembled from two components. The first is a subsampled subset of the pre-training video corpus. This subset serve as a regularizer, preventing the model from overfitting to the narrower post-training distribution while preserving the broader visual knowledge acquired during pre-training. The second and primary component is a compact set of supervised fine-tuning (SFT) videos, curated specifically to close generation-quality gaps identified through systematic evaluation. The SFT video set consists of three sub-sources. The first is synthetic videos, which cover diverse visual concepts, motion types, and scene compositions that are difficult to source from real-world footage. The second is human-curated real SFT videos, selected and annotated by human curators to provide a direct quality signal for generation fidelity across key visual domains. The third is retrieved real videos from the pre-training corpus, selected via embedding similarity to ensure coverage of common failure cases.

**Structured caption annotation.** Caption quality is a critical factor in generation quality. A high-quality caption should faithfully describe the entities, attributes, relationships, and overall scene content in an image or video. For videos, captions should further capture temporal dynamics, including object motion, human actions, physical changes, interactions, and camera movement. To improve caption quality, we conducted multiple design iterations and adopted a structured JSON annotation format instead of dense free-form natural-language captions for all our data across all training stages. Our experiments show that free-form captions are often precise but incomplete: they tend to describe visible content accurately, yet omit important details in complex scenes. In contrast, a rich predefined structure encourages systematic coverage of objects, attributes, relationships, and scene-level information, improving recall while maintaining high precision.

Our structured format captures a broad set of visual attributes, including subjects, background, lighting, aesthetics, and cinematography. For videos, we additionally introduce fields for temporal dynamics, ranging from physical transformations and object interactions to complex human motion. We fine-tuned two Qwen3-VL-8B models on structured annotation data to serve as our in-house captioners for images and videos, respectively. Refer to Appendix A for more details on our captioning models and full structured caption schema.

To quantitatively and rigorously evaluate annotation quality, we designed a specialized caption-quality benchmark for both images and videos. This benchmark focuses on hard-to-caption examples, emphasizing domains such as Physical AI, where accurate descriptions of objects, spatial relationships, actions, and temporal dynamics are critical. For each model-generated caption, we compute precision and recall at the assertion level using two distinct approaches. Precision is evaluated directly against the source media to penalize hallucinations: a VLM decomposes the generated caption into atomic claims and verifies whether each claim is visually supported by the image or video itself. Recall, on the other hand, measures comprehensiveness and relies on human-curated ground truth. To enable a reliable and traceable recall evaluation, we decompose the visual content of videos or images into a list of atomic assertions covering entities, attributes, relationships, events, and other relevant details. An LLM then cross-references the generated caption against this ground-truth assertion list to determine which key details were successfully captured. This protocol allows us to evaluate not only the factual accuracy of the captions, but also whether they contain the critical visual information required to train high-quality generative models. On this benchmark, our structured annotation approach significantly improved recall while maintaining high precision.

### 3.2.2 Audio

Audio-video paired data teaches the Generator not only what sound should be present, but also when that sound should occur relative to visible events. Raw web video audio is challenging for this purpose: narration and voiceover often describe the video without being caused by it, while manually added background music (BGM) can mask the physical sounds produced by on-screen events. We therefore use audio differently across training stages. Pre-training preserves broad acoustic coverage, while mid-training constructs higher-precision audio-video pairs through an explicit selection policy for speech and non-speech audio.

**Pre-training.** The audio pre-training corpus is derived entirely from the pre-training video pool. In total, 138.9M pre-training clips contain usable audio tracks, covering a broad mixture of diegetic and non-diegetic speech, voiceover, BGM, ambient sound, music, and physical events. Of these clips, 62.5M are shorter than 30 seconds; for this subset, we use Qwen3-Omni-Captioner \[321\] to generate synthetic audio descriptions. This stage favors scale and diversity, exposing the model to the long-tailed distribution of real video audio before applying stricter curation in mid-training.

**Mid-training.** The mid-training audio pool is filtered from the pre-training audio-video corpus to improve causal audio-visual alignment. The final pool contains 18.8M clips: 12.8M non-speech clips for environmental and physical sound generation, and 6M speech-synchronized clips for visually grounded speech generation. The curation pipeline is organized around a simple principle: keep speech only when it is synchronized with a visible face, remove off-screen speech from non-speech examples, and remove non-instrumental BGM when it would dominate the target audio.

- *Source separation.* For every candidate clip, SAM-Audio \[256\] separates the original audio into a speech stem and a remaining stem. The speech stem is used to identify visually grounded speech, while the remaining stem provides a vocal-suppressed candidate for non-speech audio generation.

- *Lip-sync scoring.* SyncNet \[51\] is run on the speech stem and original video to produce `has_face` and `lip_sync_confidence`. We define `speech_synced` as `has_face` $=$ `True` and `lip_sync_confidence` $\geq 3.0$ (as shown in LatentSync \[154\]).

- *Audio event detection.* FireRedASR2S \[322\] runs on the original audio to estimate `speech_ratio`, the fraction of time labeled as speech or singing, and `music_ratio`, the fraction labeled as music. We define `high_music` as `music_ratio` $\geq 0.1$.

- *Instrument detection.* For all `high_music` clips, including speech-synchronized ones, Qwen3-VL \[235\] predicts `is_music_instrument`. This protects instrument-performance videos whose music is part of the visible event rather than removable BGM.

- *Speech branch.* Clips satisfying `speech_synced` form the speech mid-training pool. We keep the original audio unless the clip is `high_music` and `is_music_instrument` is `False`; in that case, SAM-Audio removes music from the original waveform. This edited path is retained only if a second FireRedASR2S pass on the candidate audio reports `speech_ratio` $\geq 0.05$ and `music_ratio` $= 0$, and only if the candidate is not near-silent according to `max_abs` $\geq 0.007$, `p50_db` $\geq -80$, and `active_ratio` $\geq 0.2$. This preserves lip-synchronized speech while suppressing non-instrumental BGM.

- *Non-speech branch.* Clips not assigned to the speech-synchronized branch are curated for non-speech audio-visual generation. We first choose a base waveform: if `speech_ratio` $\geq 0.05$, we use the SAM-Audio remaining stem to remove vocals; otherwise, we keep the original audio to preserve physical sounds. If the clip is `high_music` and `is_music_instrument` is `False`, SAM-Audio music removal is applied to the chosen base waveform. Candidates derived from the remaining stem must pass a second FireRedASR2S check with `speech_ratio` $< 0.05$; their `music_ratio` must be $= 0$ when music removal was applied, and $< 0.1$ otherwise. Candidates derived from the original waveform with music removal must have `music_ratio` $= 0$. Processed candidates must also pass the same non-silence thresholds used for the speech branch.

- *Caption annotation.* Captions are tied to the final waveform used for training. If the selected waveform is the original audio, we retain the original audio description. If source separation or music removal changes the waveform, we re-caption the final candidate audio so that the text does not describe removed speech or accompaniment. For the speech-synchronized pool, we transcribe each selected speech track with Qwen3-ASR \[257\], then use GPT-OSS-120B \[6\] to merge the transcript with the audio description. The resulting caption specifies both spoken content and non-linguistic acoustic context while remaining faithful to the audio paired with the video.

### 3.2.3 Action

Actions provide the causal variables that connect observed world states across time. While video-only training teaches the generator to extrapolate likely motion, it does not expose the model to controllable interventions: the same initial observation may evolve differently under different robot commands, camera trajectories, vehicle routes, or human hand motions. We therefore introduce paired text-video-action data during mid-training so that Cosmos 3 can learn both directions of the world-action relationship: predicting future observations conditioned on actions, inferring the actions that explain an observed trajectory, and jointly generating actions and future video.

**Data statistics.** We focus action mid-training on four physical-AI pillars: egocentric motion, robotics, autonomous vehicles, and camera motion. The final curated data contains $8.4$M episodes and $61.3$K hours across these pillars, as summarized in Fig. 9.

![](images/e0c15244e59fd08d4f51e30d0ad28128b09b53cce67b336155fb62b40617cc8a.webp)

Figure 9: **Action data distribution.** Hours are aggregated over the four main action-data pillars in the final curated action mid-training set, which contains $8.4$M episodes and $61.3$K hours.

| **Embodiment** | **Data source** | **Tasks** | **Episodes** | **Hours** |
|:---|:---|:--:|:--:|:--:|
| AgiBot | \[37\] | 338 | 239.4K | 4.37K |
| Franka Panda | \[312\]; \[134\] | 67.5K | 76.3K | 442 |
| Google Robot | \[34\] | 599 | 87.2K | 351 |
| WidowX-250 | \[291\] | 21.8K | 50.4K | 100.1 |
| UMI | \[164\]; \[111\]; \[171\]; \[50\]; \[176\]; \[311\] | 43 | 38.3K | 67 |
| UR | \[312\] | 114 | 25.0K | 35 |
| Total | -- | 90.4K | 516.7K | 5.36K |

Table 4: **Robotics data breakdown.** Grouped by robot embodiment.

- *Egocentric motion.* Egocentric motion data contributes $41.3$K hours ($67.4\%$), making it the largest component. It comprises $1.7$M episodes from a proprietary dataset of bimanual hand manipulation captured with a head-mounted RGB camera. Each frame is annotated with the synchronized head-camera pose and, for each hand, a 21-keypoint 3D pose \[358, 259\] that provides per-joint position and orientation in the camera coordinate frame, enabling the model to jointly learn egocentric ego-motion and fine-grained dexterous hand motion.

- *Autonomous vehicle.* Autonomous vehicle data contributes $10.0$K hours ($16.3\%$), derived from high-quality, in-house driving logs collected using the NVIDIA Hyperion platform. The dataset is constructed by mining a large-scale corpus to match a target distribution spanning diverse driving scenarios. The selected scenarios cover a broad range of conditions, including diverse weather, lighting, and road conditions, as well as varied longitudinal and lateral maneuvers, rather than being limited to predominantly near-straight cruising. To align with other domains, we transform driving trajectories from the vehicle coordinate frame to the front-wide camera coordinate frame.

- *Robotics.* Robotics data contributes $5.4$K hours ($8.7\%$), aggregated from open-source datasets. The subset contains $90.4$K tasks and $516.7$K episodes, as broken down by embodiment and source in Table 4. To avoid embodiment-specific controller details such as PID parameters or low-level actuation interfaces, we use pseudo-actions derived from state differences. We curate data from both successful and failed episodes so the model observes not only intended completions but also off-nominal action effects.

- *Camera motion.* Camera motion data contributes $4.6$K hours ($7.5\%$), mined from our pre-training video dataset. We convert these videos into action trajectories by estimating camera poses with ViPE \[128\] and DepthAnything3 \[165\]. To ensure data quality, we rigorously filter the dataset to remove clips with unreliable pose estimation, such as those exhibiting excessive jitter or abnormal camera intrinsics. All camera poses are kept in metric scale and converted to the unified action coordinate convention. This curation process yields a dataset of $1.9$M clips.

**Data processing pipeline.** We convert each source using the unified action tokenization described in Sec. 2.1.3. To balance action magnitudes across embodiments after this conversion, we compute per-dimension normalizers from the training data and scale action channels to a comparable range of roughly $[-1,1]$. For data with multiple synchronized viewpoints, we concatenate the views into a canvas and store the camera layout in metadata, as shown in Fig. 30. Rather than filtering out idle operations, we retain them and record the idle-step count in metadata, allowing downstream sampling to explicitly balance active and inactive segments.

# 4 Training

We train Cosmos 3 in two main phases. First, the Reasoner is pre-trained on large-scale image–text and video–text corpora, and subsequently fine-tuned on a curated Physical AI mixture, producing a strong multimodal backbone for visual understanding and reasoning. Because the Reasoner and Generator share the same transformer block architecture, the trained Reasoner weights are then used to initialize the Generator, transferring semantic and world knowledge into a model capable of synthesizing pixels, audio, and actions. The Generator is trained using a progressive multi-stage curriculum. It begins with large-scale image, video, and audio pre-training, followed by mid-training that gradually introduces action and transfer data. Finally, the model is post-trained on smaller, carefully curated Physical AI datasets to improve downstream behavior, physical consistency, and action fidelity.

## 4.1 Reasoner Training

The Cosmos 3 Reasoner is trained in two stages: large-scale multimodal pre-training followed by supervised fine-tuning on curated Physical AI tasks. During pre-training, the model learns general multimodal representations from large-scale image–text and video–text corpora. Supervised fine-tuning then specializes the model for Physical AI domains, including robotics, autonomous driving, and smart infrastructure applications, while preserving the broad capabilities acquired during pre-training.

### 4.1.1 Pre-Training

Reasoner pre-training starts from a language model and a ViT encoder connected through a multimodal projector. For initialization, we experiment with both our internally pre-trained models described in Appendix D and open-source Qwen3-VL models, using ours for the Edge model, Qwen3-VL-8B for the Nano model, and Qwen3-VL-32B for the Super model. Unlike previous approaches that perform a separate alignment stage by training only the projector while freezing the remaining VLM parameters \[20\], we found such staged alignment to be unnecessary and instead train all components jointly from the start of pre-training.

The model is trained using a next-token prediction objective over the large-scale multimodal corpus described in Sec. 3.1.1. We train for two epochs over the full pre-training mixture using a no-replacement sampler that uniformly concatenates all datasets. Because many Physical AI applications require efficient reasoning and low-latency inference, we restrict training to sequences of at most $16$k tokens, with per-sample limits of $2048$ image tokens and $8192$ video tokens.

Following prior work \[20, 300\], we apply square-root normalized per-token loss weighting to balance the contributions of short and long sequences. We found that this normalization strategy significantly improved downstream benchmark scores and overall training stability.

Optimization uses AdamW with a peak learning rate of $5{\times}10^{-5}$ for the language model and projector, and $5{\times}10^{-6}$ for the ViT. All learning rates follow a cosine decay schedule to $0.1{\times}$ of the peak value after a $10\%$ linear warm-up phase. We use Adam coefficients $(\beta_1, \beta_2) = (0.9, 0.999)$. Training additionally uses weight decay of $0.05$ and gradient clipping with a global norm threshold of $1.0$.

### 4.1.2 Supervised Fine-Tuning

To adapt the model to downstream Physical AI tasks, we perform supervised fine-tuning on a curated high-quality multimodal mixture. Unlike pre-training, where datasets are sampled uniformly across epochs, supervised fine-tuning uses an importance-aware sampling strategy in which each dataset is assigned a fixed sampling budget based on its importance, quality, and scale. This allows optimization to focus on high-value downstream tasks while still maintaining diversity across domains and capabilities.

To prevent downstream specialization from degrading the model’s general reasoning and visual understanding capabilities, we additionally mix in a filtered high-quality subset of pre-training data using a fixed 1:4 pre-training-to-SFT sampling-budget ratio. Retaining a small pre-training stream improves robustness, preserves instruction-following behavior, and maintains strong general-domain capabilities on several benchmarks. We also include a lightweight instruction-following dataset (800K samples) within the supervised fine-tuning mixture to further stabilize conversational and instruction-following capabilities during task adaptation.

Training is performed for 8200 iterations with a global batch size of 512. We use the AdamW optimizer with a peak learning rate of $1{\times}10^{-5}$ for the language model and projector, and $1{\times}10^{-6}$ for the ViT. All learning rates follow a cosine decay schedule to $0.1{\times}$ of the peak value after $1000$ steps of linear warm-up. We use Adam coefficients $(\beta_1, \beta_2) = (0.9, 0.95)$. We use weight decay of $0.1$ and gradient clipping with a global norm threshold of $1.0$.

## 4.2 Generator Training

The Cosmos 3 Generator is trained using a progressive multimodal curriculum designed to jointly model visual, auditory, and action-conditioned world dynamics across diverse resolutions, durations, and conditioning modalities. The training recipe emphasizes scalability, high-fidelity generation, and efficient long-context learning. During pre-training, the model learns general generative priors from large-scale data spanning images, videos, and audio. Subsequent training stages progressively introduce richer multimodal supervision, including actions and transfer sequences, enabling the model to learn temporally coherent world evolution and physically grounded interactions.

**Training objective.** The Cosmos 3 generator is optimized under a rectified flow matching objective across all modalities. For a target latent from any modality, we construct a noisy latent via the straight-line interpolation $x_\sigma = \sigma \cdot \epsilon + (1 - \sigma) \cdot x_0$, where $x_0$ is the clean target, $\epsilon \sim \mathcal{N}(0, I)$, and $\sigma \in [0, 1]$ is the noise level. A single denoiser $v_\theta(x_\sigma, \sigma, c)$ is trained to predict the constant velocity $v^* = \epsilon - x_0$ via masked mean-squared error, where conditioning tokens (e.g. , clean conditional frames in image-to-video tasks) are gated out of the loss. We apply per-modality time sampling, drawing noise level $\sigma$ independently for each modality (images, videos, audio, and action). Following Waver \[305\], we use logit-normal noise distribution for image, audio, and action batches and mode sampling for video batches. We found that using mode sampling yields better generation quality. We further map $t$ through a rectified-flow shift reparameterization $\sigma = s \cdot \bar{t} / (1 + (s-1) \cdot \bar{t})$ with $\bar{t} = 1 - t$, where $s \geq 1$ biases the marginal toward higher noise.

### 4.2.1 Pre-Training

During the pre-training stage, we jointly train the model to generate images, videos, and audio across diverse resolutions and generation tasks. To support this, we employ a multi-resolution training strategy and optimize the model jointly over multiple generation tasks, including Text-to-Image, Text-to-(Video+Audio), Image-to-(Video+Audio), and Video-to-(Video+Audio).

**Multi-resolution training.** Rather than committing to a single output resolution, we train simultaneously across three resolution tiers (256p, 480p, 720p), five aspect ratios and variable number of frames, as shown in Table 5. This exposes the model to high-fidelity content while encouraging resolution-agnostic representations. The training data is partitioned accordingly: the 256p stream draws from the full dataset (all native resolutions are eligible), the 480p stream is restricted to source material with native resolution at or above 480p, and the 720p stream uses only content at or above 720p, preserving sharpness and fine detail at the highest tier. Each resolution tier imposes a different maximum frame budget: up to 400 frames at 256p and 480p, and 300 frames at 720p. We restrict 720p to 300 frames due to the sequence length constraints. Training batches are composed across the four tiers using a 1:1:2:1 ratio for image-only, video-256p, video-480p, and video-720p samples, respectively. We find that this distribution provides a strong balance between high-fidelity learning and sample diversity, enabling the model to observe more training examples while still emphasizing higher-resolution content. We use resolution-adaptive shift values: $s=1$ at 256p, $s=3$ at 480p, and $s=5$ at 720p.

|  | **Video** | **Dimensions (w, h) by aspect ratio for images/videos** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Resolution** | **FPS** | **\# frames** | **16:9** | **4:3** | **1:1** | **3:4** | **9:16** |
| 256p | 10–30 | 5–400 | (320, 192) | (320, 256) | (256, 256) | (256, 320) | (192, 320) |
| 480p | 10–30 | 5–400 | (832, 480) | (736, 544) | (640, 640) | (544, 736) | (480, 832) |
| 720p | 10–30 | 5–300 | (1280, 720) | (1104, 832) | (960, 960) | (832, 1104) | (720, 1280) |

Table 5: **Image/Video Model Specifications.** Supported configurations for image and video modalities. Each row shows the FPS range, frame counts (video only), and image/video dimensions (w, h) for the five supported aspect ratios at each resolution.

To prevent gratuitous recompilation overhead while supporting variable sequence lengths, we use token packing with a fixed budget of 74,000 tokens per sequence. Sequences at various resolutions are packed together to fill each batch, maximizing GPU utilization without padding (depicted in Fig. 10).

![](images/0002d0a81318ec57c7421b9f6a7c23772d1eebbc1f0e2feb22751216f90c8a74.webp)

Figure 10: **Left:** **Multi-resolution training and sequence packing.** The three resolution tiers (256p, 480p, 720p) differ in their maximum frame budget, eligible source material, and rectified-flow noise-shift value; variable-length sequences from different tiers are packed together to fill a fixed 74,000-token context window, maximizing GPU utilization without padding. **Right:** **Data mixture used in generator pre-training.** We use joint image-video training, with videos sampled <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>80</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">80\%</annotation></semantics></math> of the time and images the remaining <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>20</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">20\%</annotation></semantics></math>. Within each split, we train at multiple resolutions: 256p, 480p, and 720p. For video batches, we additionally sample uniformly among three conditioning modes—text-to-video, image-to-video, and video-to-video. The exact data mixture is shown in the right panel.

**Training modes.** For a latent video tensor of shape $C\times T\times H \times W$, let $T_{\textrm{cond}}$ denote the number of conditional latent frames and $T_{\textrm{noised}}$ the number of noisy latent frames ($T = T_{\textrm{cond}} + T_{\textrm{noised}}$). During training, no noise is applied to the first $T_{\textrm{cond}}$ frames, which serve as conditional inputs; only the remaining $T_{\textrm{noised}}$ frames are noised, and the model learns to denoise them. Different choices of $T_{\textrm{cond}}$ and $T_{\textrm{noised}}$ yield different training modes. We use four generation modes—Text-to-Image, Text-to-Video, Image-to-Video, and Video-to-Video—distinguished solely by the number of conditioning visual frames prepended to each sample, with sampling ratios of $20\%$, $56\%$, $16\%$, and $8\%$, respectively. All modes use the structured JSON caption format described in Sec. 3.2.

- *Text-to-Image (T2I).* Images are treated as a special case of videos with the temporal dimension restricted to $T=1$. In this mode, images are drawn randomly from all three resolution tiers and aspect ratios, then sequence-packed before being sent to the model. Since an image sample yields far fewer tokens than a video, a typical sequence contains many more samples than its video counterpart.

- *Text-to-Video (T2V).* In text-to-video training, $T_{\textrm{cond}}=0$. The model learns to denoise the entire video conditioned solely on text. Alongside the caption, the model receives duration, FPS, and timestamp metadata as additional fields in the JSON caption, enabling it to generate videos of specified length and temporal extent.

- *Image-to-Video (I2V).* For single-frame conditioning ($T_{\textrm{cond}}=1$), the first latent frame is held clean while subsequent frames are noised. The model learns to generate future frames consistent with both the initial frame and the caption.

- *Video-to-Video (V2V).* For multi-frame conditioning ($T_{\textrm{cond}}=2$), the model is conditioned on the first five frames of a video (equivalently, the first two latent frames) and learns to predict future frames consistent with both the conditioning frames and the input prompt.

**FPS modulation.** We train the model with varying FPS values, so the physical temporal spacing between tokens differs across samples: a clip sampled at 30 FPS packs frames more densely in real time than the same number of tokens sampled at 16 FPS. To reflect this, we modulate the temporal axis of 3D MRoPE position encodings by assigning temporal coordinates in proportion to real-world time rather than token index (see Sec. 2), with a base rate of 24 FPS. Duration and FPS are also appended to the text prompt, allowing the model to be conditioned on specific temporal characteristics at inference time.

**Optimization.** Only the generation-specific parameters are updated during the generator pre-training. The reasoner tower remains frozen, preserving the language and visual understanding capabilities. We use FusedAdamW with learning rate $10^{-4}$, $(\beta_1, \beta_2) = (0.9, 0.99)$, weight decay $0.05$, and gradient clipping at norm 1.0. The learning rate schedule follows a linear decay with warmup, from the peak lr to a floor of $0.30\times$ over $n$ iterations. To enable classifier-free guidance, we use a text-dropout rate of $10\%$ across all modalities.

**Tokens trained.** In the pre-training stage, Cosmos3-Nano was trained on $31.05$T tokens using $1024$ NVIDIA GB200 GPUs, while Cosmos3-Super was trained on $17.86$T tokens using $2048$ NVIDIA GB200 GPUs.

### 4.2.2 Mid-Training

Mid-training bridges the gap between broad pre-training and downstream deployment. At this point, the Generator has already learned general image, video, and audio generation from large-scale data, but the target Physical AI applications require stronger coverage of rare dynamics, embodied scenes, control interfaces, and high-quality visual domains. We therefore continue training from the pre-trained checkpoint with a curated mixture that both preserves the original visual generation modes and introduces new sources of supervision. The stage has two complementary objectives: *domain specialization*, which increases exposure to high-value Physical AI domains, and *multimodal integration*, which extends the model from visual and audio generation to action- and control-conditioned world modeling.

**Domain specialization.** While retaining its general knowledge, the model is exposed to highly curated specialized datasets to improve quality and reliability in application-critical Physical AI scenarios. For images, we use a 15.6M-sample mid-training pool that emphasizes high-quality real imagery while adding synthetic and text-rendering data to broaden concept coverage and preserve legible text generation. For videos, we incorporate 74.7M curated clips spanning robotics, autonomous driving, human activity, physics, and synthetic simulation data. These sources target failure modes that are underrepresented in generic web-scale pre-training, such as long-horizon interactions, fine-grained human and robot motion, physical object dynamics, and safety-critical driving or warehouse scenarios. By mixing these domain-focused datasets with the existing image and video training modes, mid-training improves Physical AI relevance without discarding the broad visual priors learned during pre-training, as described in Sec. 3.2.1.

**Multimodal integration.** Mid-training expands the Generator from image, video, and audio generation into a unified Physical AI model that can also consume and synthesize action and control signals. We keep the same clean-prefix/noisy-target formulation used in pre-training for T2I, T2V, I2V, and V2V, so existing visual capabilities remain active while new modality-specific tokens are introduced in the diffusion subsequence. This lets action, audio, control, and video tokens share the same temporal coordinate system and two-way attention pattern described in Sec. 2. In addition to the pre-training modes, we add two additional families of multimodal supervision: action and video transfer.

- *Action.* We introduce paired text-video-action training data using the unified action representation in Sec. 2.1.3. The model is trained not only to predict future video conditioned on actions, but also to infer actions from observed trajectories and to jointly generate actions and visual futures. This teaches the Generator a causal interface between controllable interventions and world evolution.

- *Video transfer.* We add control-conditioned transfer data in which clean control signals are provided as inputs and the model denoises the corresponding target image or video. The control signals include edge, blur, depth, and segmentation maps from high-quality video corpora, as well as world-scenario maps for driving scenes. This exposes the model to spatially grounded constraints while retaining text conditioning and visual generation quality.

The mixing ratios of different modalities are shown in Table 6.

| **Training stream** | **Modes / Conditioning**                     | **Share** |
|:--------------------|:---------------------------------------------|:---------:|
| Image               | T2I                                          |    10%    |
| Video               | T2V, I2V, V2V                                |    32%    |
| Video + Audio       | T2(V+Audio), I2(V+Audio), V2(V+Audio)        |    8%     |
| Action              | Forward dynamics, inverse dynamics, policy   |    25%    |
| General Transfer    | Edge, blur, depth, and segmentation controls |    20%    |
| Driving Transfer    | World-scenario-map controls                  |    5%     |

Table 6: **Generator mid-training data mixture.** After pre-training is done, we introduce new modalities (action and transfer) in the mid-training stage with the data ratios listed below.

**Multi-resolution training.** Similar to pre-training, mid-training uses multi-resolution across 256p, 480p, and 720p within a fixed 74K context window. To better handle dynamics and reduce temporal and high-resolution artifacts, we increase rectified-flow shift values to $3$, $5$, and $10$ for 256p, 480p, and 720p, respectively.

**Training objective.** Similar to pre-training, we use the rectified flow objective for all modalities. For action, we inherit the vision noise schedule. The total loss in mid-training is the sum of per-modality velocity MSEs weighted by modality-specific loss scales, with action losses scaled by $10\times$ to compensate for the smaller per-element MSE of normalized action vectors.

**Optimization.** Similar to pre-training, we use FusedAdamW with learning rate $10^{-4}$, weight decay $0.05$, gradient clipping at norm 1.0, and loss scale 10. The learning rate follows a LambdaLinear schedule with start factor $0.4$ and cycle length $100{,}000$.

**Tokens trained.** In the mid-training stage, Cosmos3-Nano model was trained on $2.4$T tokens using $1024$ NVIDIA GB200 GPUs, while Cosmos3-Super model was trained on $1.9$T tokens using $2048$ NVIDIA GB200 GPUs.

### 4.2.3 Text-to-Image Post-Training

To demonstrate the omnimodal capability of Cosmos3-Super, we further specialize the model into a text-to-image checkpoint, Cosmos3-Super-Text2Image. Our goal is to transfer the model’s physically grounded world understanding to high-quality image generation, aiming for strong open-source T2I results while improving physical plausibility and scene-level alignment.

We perform text-to-image specialization using a two-stage SFT, following the common text-to-image foundation-model training paradigm that emphasizes semantic enhancement before preference-oriented refinement.

- *Stage 1: broad T2I specialization.* We fine-tune the model for 20k training steps on the curated high-quality SFT dataset. The training mixture is sampled with a controlled ratio of $45\%$ general real image data, $40\%$ synthetic image data, and $15\%$ text-rendering-only data, balancing visual fidelity, caption alignment, and language retention. We use a base learning rate of $1\times10^{-4}$, 2k warmup iterations, and a linear learning-rate decay schedule, while keeping all other hyperparameters consistent with the Cosmos 3 mid-training stage.

- *Stage 2: high-quality refinement.* We perform a final 2k-step SFT pass using $470$k carefully curated ultra-high-quality image–caption pairs. This stage further improves visual aesthetics, prompt-following, text-rendering quality, and alignment with human preferences.

- *Resolution and context length.* For both stages, we use a fixed context window of 70k tokens and train only on images with a resolution higher than 720p.

Overall, Cosmos3-Super-Text2Image delivers strong text-to-image results across both semantic alignment and English text-rendering benchmarks. On UniGenBench, it achieves the best overall score among the evaluated models, reaching $91.36$ on the full benchmark (see Table 11). With an agentic workflow, the model ranked top-1 among open-weight models on the Artificial Analysis Text-to-Image leaderboard (Sec. 6.2.1). These results suggest that downstream T2I modality adaptation from Cosmos 3 is highly effective: it improves scene-level prompt alignment while preserving the model’s physically grounded generation capability.

### 4.2.4 Image-to-Video Post-Training

Image-to-Video capability is fundamentally important for comprehensive visual understanding. It probes the model’s understanding of physical laws, object permanence, and intricate scene geometry, while also serving as a critical predictive mechanism for embodied AI and robot planning, where simulating plausible future frames yields an effective world model \[307, 47\]. While Cosmos 3 is inherently designed to handle a diverse array of tasks natively, we utilize SFT to explicitly showcase and specialize its potential in the I2V domain. To demonstrate these capabilities, we employ the following procedure:

- *Data and training mixture.* We fine-tune the model using filtered pre-training data that have been refined for a more balanced topic diversity, augmented via an agentic workflow that identifies model weak spots to retrieve targeted examples from the pre-training set. This is combined with 1,000 high-quality manually curated videos and a dataset of approximately 20k synthetic video clips spanning diverse topics (accounting for roughly 6% of the total tokens). While all video sequences are trained exclusively using the I2V formulation, our training mixture also incorporates 20% T2I image tokens to preserve the model’s semantic alignment.

- *Resolution and duration.* We specialize the model for temporal generation at a targeted resolution of 480p and targeted duration of 189 frames, corresponding to roughly 8 seconds at 24fps. This configuration balances inference speed with temporal context, enabling fast, physically plausible video generation over a meaningful time horizon.

- *Training schedule.* The I2V post-training stage runs for a duration of 10k iterations at a learning rate of $1\times10^{-5}$. The model processes roughly 50B tokens over the course of SFT.

Through post-training, Cosmos3-Super-Image2Video achieves leading quality in image-to-video generation. In particular, the model ranked top-1 among open-weight models on the Artificial Analysis Image-to-Video leaderboard (Sec. 6.2.2). For details on the usage of this model, please refer to Sec. 6.3.1.

### 4.2.5 Robot Policy Post-Training

We conduct robot policy post-training to investigate whether our Cosmos 3 omnimodal world models can be extended into powerful robot policy models. Mid-training enables Cosmos 3 to model multimodal sequences, including language, visual observations, and actions, and to generate actions jointly with videos. We further customize it for robot policy learning by incorporating proprioceptive signals, reducing inference latency, and adapting the model to produce executable actions for closed-loop control.

As a pilot study, we use the DROID robot platform and dataset \[134\] due to its popularity and broad community adoption. The DROID platform uses a Franka Panda 7-DoF manipulator with a Robotiq 2F-85 parallel-jaw gripper to perform tabletop manipulation tasks in diverse real-world environments. The DROID dataset comprises 76k trajectories, 350 hours of interaction data, 86 tasks, and 564 scenes, providing substantial scale and broad task diversity for real-world robot policy learning. We ingest DROID at a high resolution of 360$\times$640, apply community-provided idle-frame filtering and failure-demonstration removal, and use random image augmentation during training.

We post-train Cosmos3-Nano-Policy-DROID by resuming from our mid-trained Cosmos3-Nano model, with a freshly initialized action encoder, action-decoding MLP, and action embedding tokens. We apply a 5$\times$ learning-rate multiplier to the action-related parameters to facilitate faster adaptation. The policy input consists of the current proprioceptive robot state and a three-view visual observation. Specifically, the wrist-view image, with a raw resolution of 360$\times$640, is placed above two external-view images, each with a raw resolution of 180$\times$320, which are concatenated side by side on the bottom left and bottom right. The resulting canvas is 540$\times$640. The policy is trained to predict 32 future absolute joint-position actions, along with auxiliary RGB video frames as additional outputs, operating at 15Hz. We use the official DROID short task instructions as the prompts during this post-training study. We use a learning rate of $2 \times 10^{-4}$ with other hyperparameters following the mid-training setup.

At inference time, we sample the model using 4 diffusion steps with a shifted noise schedule of 5. We also apply classifier-free guidance with CFG parallelism at a guidance scale of 3, and skip video-latent decoding to further reduce inference overhead. Together, these optimizations provide a significant inference speedup, enabling policy server deployment on 2 NVIDIA RTX Pro 6000 GPUs. The downstream joint-position controller is implemented using Franky \[3\] and executes the predicted 32 actions at 15Hz.

Overall, Cosmos3-Nano-Policy-DROID achieves strong results in robotic policy tasks. As detailed in Sec. 6.2.5, it ranked first on RoboLab \[332\], RoboArena \[13\], and MolmoSpaces \[136\] at the time of our leaderboard submissions, demonstrating the effectiveness of Cosmos3 as a foundation model backbone for robot policy learning.

# 5 Infrastructure

In this section, we describe the integrated infrastructure stack designed to support the end-to-end lifecycle of Cosmos 3. As illustrated in Fig. 11, the platform unified 4 core pillars:

- *Data engineering.* Ingests raw multimodal data and transforms it into curated datasets in the WebDataset format, optimized for scalable, distributed training.

- *Large-scale training.* Maximizes NVIDIA GPU cluster utilization through highly efficient parallelization strategies, optimized data loading, rapid checkpointing, and collective communication primitives.

- *Model serving.* Enables efficient, low-latency deployment and inference execution across both generative and reasoning workloads.

- *Benchmarking & validation.* Provides a unified evaluation framework to assess model capabilities across diverse tasks, enabling automated regression tracking and systematic model comparison.

![](images/d8b929c65ac1b33fa9e92347abef7e25cdca179e4ce82a70485dfe81459cec74.webp)

Figure 11: **Overview of the Cosmos 3 infrastructure stack.** The platform spans four pillars. *Data Infrastructure* ingests raw multimodal streams and curates them into WebDataset-format training shards. *Training Infrastructure* consumes those shards on NVIDIA GPU clusters with efficient parallelization, data loading, and checkpointing. The resulting checkpoints feed two parallel paths (separated by the dashed divider): *Serving Infrastructure* deploys them for low-latency generation and reasoning inference, while *Benchmark Infrastructure* evaluates the same checkpoints against standardized benchmark datasets to track regressions and enable systematic validation.

## 5.1 Data Infrastructure

The Cosmos 3 training corpus is drawn from tens of billions of image and video candidates spanning diverse modalities, domains, and tasks. Operating at this scale demands a data infrastructure that can simultaneously (1) transform raw multimodal data into training-ready samples through large-scale distributed processing, (2) support embedding-based retrieval, clustering, and deduplication, and (3) enable interactive dataset visualization, inspection, and debugging. To meet these requirements, we developed **SILA** (Scalable Infrastructure for Large-scale data processing and Annotation), a scalable multimodal data infrastructure platform that consolidates storage, metadata management, distributed processing, semantic retrieval, and dataset visualization into a single extensible framework for large-scale data curation and management.

SILA is built around a clean separation between pipeline logic and infrastructure mechanics. Researchers declare typed processing stages—specifying the columns each stage consumes and the outputs it produces—while the platform transparently handles dataset sharding, distributed execution, fault tolerance, checkpointing, metadata updates, and asset registration. This abstraction makes it straightforward to incorporate new data sources, foundation models, and processing stages, including filtering, captioning, embedding generation, scoring, and tagging, without requiring researchers to develop distributed-systems expertise. The result is a platform that lets curation evolve at the pace of research: new signals can be added, recomputed, or replaced incrementally as models, quality criteria, and training recipes change.

### 5.1.1 Large-Scale Data Processing

Multimodal data curation is an iterative enrichment process rather than a single offline preprocessing pass. Raw text, image, and video samples are repeatedly transformed, filtered, annotated, and reprocessed as models, quality criteria, labels, and training recipes evolve. Scaling this workflow is challenging because the pipeline is both low-yield and highly iterative: only a small fraction of raw candidates ultimately survive into training, meaning that inefficient scans, copies, or model inference are disproportionately spent on samples that are later discarded. At the same time, stages such as ingestion, splitting and transcoding, embedding generation, deduplication, filtering, taxonomy tagging, captioning, and sharding repeatedly operate over the same samples. Supporting this workflow therefore requires efficient mechanisms for repeated transformations and incremental recomputation across billions of multimodal samples.

These challenges become even more pronounced under distributed execution. Curation workloads must run continuously on shared clusters with fragmented and dynamically changing GPU availability rather than assuming a single monolithic allocation. The infrastructure must coordinate many distributed workers, avoid duplicate computation, recover from failures, manage heterogeneous CPU- and GPU-bound stages, and continue processing unfinished work as resources become available. To support this execution model, SILA combines a unified data layer with fragment-level coordination and fault recovery, staged distributed execution, node-local model serving, opportunistic cluster utilization, and agent-friendly operational interfaces.

**Unified data layer.** SILA organizes data curation as a unified columnar Lance dataset \[217\], where each row represents a data sample and each typed column represents a curation signal such as a caption, tag, quality score, or annotation. This replaces the legacy table-per-pipeline architecture used in earlier infrastructure, Cosmos-Predict 1.0 \[57\] and 2.5 \[55\], where each pipeline wrote to its own Postgres table and outputs were later synchronized into Databricks through Change Data Capture (CDC). As the number of pipelines and metadata fields grew, the table-per-pipeline design required increasingly complex joins across large tables to reconstruct the state of a single sample. These joins became expensive at scale and made even simple operational queries difficult to express without detailed knowledge of join keys, table relationships, and pipeline-specific schemas. In contrast, SILA incrementally enriches the same logical sample by appending new typed columns to a shared Lance table. This unified representation naturally matches multimodal curation workloads, where most stages augment existing samples with additional metadata rather than creating new entities. By co-locating dataset contents, metadata, and processing state, the system can efficiently support large-scale scans, point lookups, incremental recomputation, and discovery of unfinished work directly from Lance fragment metadata without expensive startup joins.

**Fragment-level coordination and fault recovery.** Curation at this scale runs at high concurrency: many distributed workers within a single job, and many independent jobs in parallel, read from and write to the same continuously evolving Lance dataset. Without explicit coordination, workers must rely on expensive startup queries, randomized sampling, or post-hoc filtering of already processed samples to avoid overlap. These approaches delay job startup, permit duplicate work, and complicate recovery when long-running jobs are preempted or interrupted. SILA instead coordinates distributed curation directly at the Lance-fragment level. Workers discover unfinished fragments from Lance metadata and acquire time-limited leases before processing them, while the Lance dataset itself remains the source of truth for completion state. Lease ownership is maintained through periodic heartbeats; when heartbeats stop, the lease expires and another worker can reclaim the fragment, enabling automatic recovery from failures, preemption, or endpoint crashes without manual cleanup. Because a single fragment may contain many samples and require hours of model inference, SILA further partitions claimed fragments into smaller processing segments, writes completed segments as durable checkpoints, and atomically commits the full fragment back into the Lance through a single metadata update once all segments finish. This decouples the recovery unit from the visibility unit: interrupted jobs resume from completed segments while downstream readers observe only fully committed fragment outputs.

**Staged Ray execution.** Curation pipelines combine heterogeneous operations with very different resource profiles, including data loading, decoding, model inference, postprocessing, writing, and committing. If these operations are executed through a single undifferentiated control loop, fast upstream stages can accumulate intermediate outputs while slower inference or commit stages become bottlenecks. SILA instead executes each claimed fragment through a staged Ray pipeline engine \[194\]. Framework-managed stages handle loading, writing, and committing, while user-defined preprocess, compute, and postprocess stages execute in separate Ray actor pools with independently configured worker counts and resource requirements. Backpressure limits in-flight work across stage boundaries, preventing fast I/O-heavy stages from overwhelming slower downstream stages and forcing Ray object-store spill to disk.

**Node-local model endpoints.** Foundation-model curation workloads often require serving large captioning, embedding, tagging, or scoring models while many pipeline workers concurrently process data. Centralized inference services can become bottlenecks at scale, while requiring one large contiguous GPU allocation reduces the ability to exploit fragmented cluster availability. SILA instead launches node-local model-serving endpoints using systems such as vLLM \[286\] and passes local endpoint information directly to stage workers. Workers then invoke node-local services for inference, allowing model-heavy curation stages to scale across available nodes while decoupling data-parallel pipeline execution from model-serving placement.

**Opportunistic cluster utilization.** Large-scale curation must run continuously alongside training workloads on shared clusters, where GPU availability is often fragmented and dynamically changing. Instead of requiring one large monolithic allocation, SILA decomposes curation into fine-grained distributed jobs that can execute incrementally as resources become available. The system supports execution backends such as DGX Cloud Lepton \[204\] and Slurm \[131\], allowing pipelines to opportunistically utilize idle or partially available GPU capacity. This improves cluster utilization and enables continuous data processing without requiring large contiguous GPU reservations.

**Agentic job orchestration.** As AI agents become increasingly capable at tool use and long-horizon execution, SILA exposes large-scale curation workflows through agent-friendly operational interfaces, including reusable skills, command-line interfaces (CLIs), and structured job metadata. Long-running orchestration agents periodically monitor curation jobs, inspect logs and execution metadata, relaunch failed stages, and coordinate operational recovery automatically. Through this continuous monitoring loop, the agents can track pipeline progress, identify stalled or unhealthy workers, verify dataset coverage, trigger incremental recomputation when new models or filtering criteria are introduced, and notify engineers about failures, recoveries, and execution status as distributed jobs evolve over time.

Together, these design choices substantially improved the efficiency of large-scale curation. By eliminating expensive startup table joins and replacing randomized work selection with fragment-level discovery and coordination, SILA reduced job startup latency from 30–60 minutes to roughly 5 minutes, depending on the stage and model configuration. Combined with staged execution, checkpointing, and improved cluster utilization, the new infrastructure achieved a $10\times$ throughput increase over the previous architecture. In peak production windows, individual SILA stages processed billions of row-level annotations per day, reducing large captioning and curation campaigns from month-scale operations to week-scale iteration cycles.

Beyond improving scalability and throughput, SILA also simplifies pipeline development by hiding much of the operational complexity behind a dataset-centric interface. Pipeline authors specify only the input columns they consume and the output fields they produce, while the framework handles schema registration, column creation, fragment discovery, work coordination, checkpointing, and committing results back to the shared dataset. As a result, adding new captioning, scoring, tagging, or filtering stages no longer requires creating new storage tables, writing synchronization logic, or manually coordinating distributed workers. Researchers can instead iterate by incrementally adding new typed columns, reusing previously computed outputs, and recomputing only samples whose required fields are missing.

### 5.1.2 Embedding Storage and Semantic Retrieval

Semantic retrieval workloads require both vector similarity search and metadata-aware filtering over billions of multimodal data. In the previous architecture, storing high-dimensional embeddings directly in SQL tables significantly inflated table size, increasing I/O overhead for joins, scans, and operational queries. As a result, embeddings were exported into a separate vector database, while metadata used for pre-filtering, post-filtering, and result interpretation remained in relational storage. However, embeddings, metadata, and filtering criteria evolve continuously during curation, requiring frequent synchronization and migration between two systems whenever new embedding models, metadata fields, or search filters are introduced.

SILA instead stores embeddings directly alongside sample metadata in Lance, allowing LanceDB to build vector indexes over the primary dataset rather than requiring a separate vector database \[146\]. Because embeddings are stored in Lance data files rather than inline relational rows, large embedding payloads do not inflate metadata tables or slow operational queries. By co-locating embeddings, metadata, and vector indexes within the same storage layer, SILA supports semantic retrieval, clustering, and deduplication directly over the curated dataset while keeping search results consistent with the latest curation state.

In production, SILA performs semantic retrieval, clustering, and deduplication over a 4096-dimensional embedding column covering tens of billions of rows using LanceDB IVF_PQ indexes with cosine similarity. The deployed Approximate Nearest Neighbor (ANN) configuration uses 64K IVF partitions together with PQ-compressed embeddings to support billion-scale retrieval workloads efficiently. Because the vector indexes are built directly over the primary Lance datasets, semantic retrieval operates over the same storage layer that maintains the latest curation metadata and filtering state. This allows metadata-aware filtering, nearest-neighbor retrieval, and downstream dataset analysis to remain synchronized with continuously evolving embeddings, annotations, and curation outputs without requiring synchronization between separate vector and metadata systems.

### 5.1.3 Dataset Visualization, Inspection, and Debugging

At production scale, data curation must be observable as well as scalable: researchers need to understand pipeline coverage, track how curation outputs evolve over time, and diagnose why individual samples pass or fail quality criteria. SILA therefore treats visualization, inspection, and debugging as first-class components of the data infrastructure. Its tools operate directly over Lance tables, connecting aggregate pipeline progress, representative development subsets, sample-level inspection, and downstream analytical views within the same shared curation substrate.

- *Development and pipeline validation.* SILA provides utilities for constructing small development Lance tables from production datasets while preserving the schema and representative operational characteristics of the full corpus. Because these development tables closely mirror production data, the same pipelines can run unchanged in both environments, allowing researchers to validate correctness and execution behavior before launching large-scale production jobs.

- *Dataset inspection and progress analysis.* To support large-scale curation monitoring, SILA exposes both aggregate progress analyzers and interactive inspection tools directly over Lance tables. Fragment-level metadata is used to estimate per-column coverage and pipeline completion without requiring full table scans, while interactive viewers allow researchers to sample rows, render media, and inspect the associated captions, scores, annotations, and schema metadata. Because Lance supports efficient random row-level access, these inspection workflows can operate directly over the primary curation tables, avoiding the expensive scans and limited row-level retrieval patterns common in traditional Parquet-based data lakes. This allows researchers to move quickly from pipeline-level progress monitoring to sample-level debugging within the same dataset.

- *Analytical querying integration.* For large analytical workloads, SILA supports Online Analytical Processing (OLAP) queries used for large-scale aggregation, reporting, and dashboarding over the curated corpus. These queries are simpler to express because SILA stores each sample and its curation signals in a wide Lance table: captions, tags, scores, embeddings, filtering decisions, and processing state can be selected and filtered from one logical dataset rather than reconstructed through joins across pipeline-specific tables. After selecting the relevant columns and cohorts, analytical backends can compute the required aggregations for coverage reports, quality dashboards, dataset audits, and training-set analysis. SILA keeps the Lance table as the source of truth for curation state, media, metadata, embeddings, vector indexes, and row-level inspection, while treating downstream analytical execution as a deployment choice. In practice, SILA can scan the authoritative Lance tables to materialize query-ready snapshots or projections, including Parquet files \[219\], and execute OLAP workloads using the available compute backend, such as Databricks, Spark clusters \[340\], or Slurm-backed batch jobs.

Across processing, retrieval, and inspection, SILA closes the loop on the three objectives that define the Cosmos 3 data infrastructure: transforming raw multimodal corpora into training-ready samples, organizing them for semantic retrieval and deduplication, and keeping them inspectable throughout the curation lifecycle. By unifying assets, curation signals, embeddings, vector indexes, and execution state within a single Lance-backed substrate, SILA turns data curation from a sequence of one-off preprocessing jobs into a continuously evolving production workflow. New models and quality criteria can be applied incrementally, distributed enrichment stages can recover and scale across shared heterogeneous clusters, and researchers can move seamlessly from corpus-level progress monitoring to sample-level debugging. This integrated workflow enables the Cosmos 3 training corpus to scale to tens of billions of multimodal candidates while remaining searchable, auditable, and continuously improvable.

## 5.2 Training Infrastructure

Cosmos 3 leverages a custom infrastructure platform engineered for scaling multimodal foundation-model training. This unified stack coordinates the end-to-end lifecycle for the Reasoner and Generator training. This lifecycle spans raw multimodal sample ingestion, training computation, and persistent checkpointing, and is structured around the stages described below.

- *Data loader.* The data loader ingests multimodal samples—images, videos, action, audio, text—at arbitrary native resolutions and aspect ratios. It applies on-the-fly augmentation (e.g. , resizing, spatial cropping, color jitter, and temporal video sub-sampling), tokenizes text conditions, and packs variable-length samples into batches. To hide I/O and pre-processing latency, the loader runs asynchronously in parallel worker processes and prefetches batches onto the device via a pinned-memory staging buffer.

- *Distributed training.* Training is parallelized using a combination of Hybrid Sharded Data Parallelism (HSDP) and Context Parallelism (CP). This approach enables scaling to large model sizes and extended input sequence lengths. HSDP shards optimizer states, gradients, and model parameters within each replica group while replicating across groups. CP shards the sequence dimension across devices to handle massive context windows that would otherwise overflow a single GPU’s memory capacity. These two strategies compose orthogonally and are dynamically configured per experiment to optimize for the target model size, sequence length, and cluster topology.

- *Training loop.* Orchestrated in the style of TorchTitan \[275\], the training loop executes standard forward, backward, optimization, and learning-rate-scheduling cycles. It natively supports various optimizers (e.g. , AdamW and fused variants), schedulers (e.g. , cosine with warmup, constant with warmup), and loss functions (cross-entropy loss for Reasoner text and EDM loss for Generator). Also incorporating on-the-fly variational encoders (e.g. , the Wan2.2 VAE), the pipeline operates end-to-end on raw multimodal inputs. This design eliminates offline latent-extraction phases and ensures that augmentation, encoding, and training remain in lockstep across runs.

- *Checkpoint saving.* Checkpoints are recorded at a configurable cadence and use an asynchronous, off-critical-path persistence mechanism to prevent disk and network I/O from stalling the training loop. Model parameters, optimizer states, and RNG/data-loader state are snapshotted on-device, handed off to a background writer, and serialized to remote storage while training continues uninterrupted.

Both Reasoner and Generator are trained with this unified framework, sharing a common trainer, parallelization architecture, optimizers, learning rate schedulers, tokenizers, data loaders, and monitoring utilities.

### 5.2.1 Data Loader

The data loader bridges persistent storage and the training loop: it ingests raw multimodal training data, applies on-the-fly augmentation, and forms the batches consumed by each training step. In Cosmos 3, the data loader is required to satisfy three concurrent requirements:

- *Pipeline saturation.* It must stream batches asynchronously to prevent the training loop from stalling or blocking on data I/O.

- *Distributed load balancing.* It must emit balanced batches across distributed ranks to minimize cross-rank synchronization stalls and maximize aggregate GPU utilization.

- *Distribution fidelity.* It must guarantee that the long-run modality and resolution mixtures strictly adhere to the configured target distribution.

In conventional LLM training, all three requirements have well-established remedies.

- *Pipeline saturation.* This is achieved by tuning the worker count, prefetch depth, and using pinned-memory staging buffers to overlap host-to-device transfers with compute.

- *Load balancing.* This becomes trivial because every sample contributes a fixed number of tokens. Maintaining identical per-rank sample counts guarantees uniform per-rank compute and activation-memory profiles across ranks.

However, Cosmos 3 invalidates this recipe along all three axes. Since its joint training corpus spans highly heterogeneous modalities, the per-sample token counts vary by over two orders of magnitude, making token volume the primary driver of compute and memory costs. For example, a single 720p two-second video clip produces more tokens than dozens of short text captions combined. Under this asymmetric workload, allocating equal per-rank sample counts introduces critical systemic inefficiencies: it incurs (a) substantial padding waste due to fixed batch shapes; (b) severe workload imbalance across ranks when modality assignments differ; and (c) at scale NCCL collective timeouts caused by extreme step-time variance.

To address these challenges, the Cosmos 3 data loader is built around four coordinated mechanisms: (i) *token-budgeted packed sequences*, which bound each rank’s per-step workload by a token budget rather than a fixed sample count; (ii) a *joint data loader*, which multiplexes per-stream loaders into a single unified training batch; (iii) *rank-synchronous stream selection*, which uses a globally seeded selector to keep all ranks aligned on the same data stream at every step; and (iv) *look-ahead packing*, which raises the average utilization of the token budget $T_{\max}$.

**Token-budgeted packed sequences.** Rather than fixing the per-step sample count, each rank’s workload is bounded by a strict token budget $T_{\max}$. The loader greedily concatenates samples into a single packed sequence—each contributing exactly as many tokens as its serialized form requires, with no padding inserted between samples—until appending the next candidate would exceed $T_{\max}$. By eliminating cross-sample padding, this design bounds the per-step compute cost as a direct and predictable function of $T_{\max}$, isolating the hardware from execution variance induced by a fluctuating modality mix. As a defensive secondary constraint, the per-step sample count is also capped at $N_{\max}$.

**Joint data loader.** Each modality, dataset, or finer-grained data stream is encapsulated in its own loader with a private prefetch buffer that hides storage latency. A *joint data loader* (illustrated in Fig. 12) multiplexes across these per-stream loaders to assemble a single unified training batch per step, while fully preserving per-stream buffering, prefetching, and observability.

![](images/173624c59f92604e93d72f24b1ff2bb502fd11f6834169a98c476f3caff73050.webp)

Figure 12: **Overview of the Joint Data-Loader.** Stream-specific data-loaders feed local per-stream buffers on each rank. At each global iteration, a rank-synchronous selector chooses the same stream <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>k</mi><mi>i</mi></msub><annotation encoding="application/x-tex">k_i</annotation></semantics></math> across distributed ranks. Each rank then greedily packs samples from its selected local buffer into <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>B</mi><mi>i</mi><mrow><mo stretchy="false" form="prefix">(</mo><mi>ρ</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><annotation encoding="application/x-tex">B_i^{(\rho)}</annotation></semantics></math> under token and sample-count budgets, using bounded look-ahead to reduce unused token capacity.

**Rank-synchronous stream selection.** Foundation-model training typically draws from datasets containing both images and videos at multiple spatial resolutions. Per-sample token counts differ by orders of magnitude across these streams. For example, video samples often carry over $100\times$ more tokens than images, and 720p videos over $10\times$ more than 256p videos. Allowing each rank to choose its stream independently would induce severe workload imbalance under FSDP, with widely divergent attention FLOPs (due to its quadratic complexity) across ranks within a single step. We mitigate this by selecting the active stream via a globally seeded selector keyed on the iteration index, ensuring that all ranks process samples drawn from the same modality and resolution bucket at every step. This eliminates cross-rank variance in compute time and activation memory, while the deterministic, seed-derived selection sequence is bit-exactly reproducible across checkpoints and restarts. Rank-synchronous stream selection improves end-to-end training throughput by $54\%$ over the unsynchronized baseline.

**Look-ahead packing.**

Given the stream $k_i$ selected for iteration $i$, the Joint Data-Loader constructs the local batch greedily, appending samples from the head of the stream’s buffer until the next candidate would exceed the token budget $\mathbb{T}_{\max}$. Pure greedy packing, however, can leave a non-trivial fraction of the budget unused whenever the next candidate is large enough to overflow but smaller candidates remain available deeper in the buffer—residual capacity that is functionally equivalent to padding and directly proportional to lost throughput. We address this with a bounded look-ahead policy. When a candidate sample exceeds the *total* token budget $\mathbb{T}_{\max}$, the sample is unpackable under the current configuration and is dropped (with a logged warning). When a candidate merely exceeds the *remaining* budget but the batch is already non-empty, the candidate is moved temporarily into a *look-aside buffer*, and the loader continues scanning further into the stream buffer for a smaller sample that fits the residual capacity.

The mechanism is illustrated in Fig. 13. In the example, samples $a_1$ and $a_2$ fit into the current batch; $a_3$ exceeds the remaining budget and is diverted to the look-aside buffer; the loader then continues scanning and packs subsequent smaller samples such as $a_4$ and $a_6$. At the end of the iteration, all samples remaining in the look-aside buffer are restored to the head of the stream buffer in their original arrival order, so that look-ahead reduces padding without permanently reordering the stream. To bound the cost of pathological cases—e.g., a stream temporarily dominated by oversized samples—the number of consecutive look-ahead attempts per iteration is capped by a configurable per-stream limit. In production, we use a cap of ten; beyond this value, we observe negligible additional reduction in unused capacity, while the size of the look-aside buffer (and its memory footprint) continues to grow. Overall, look-ahead packing increases the effective sequence length by $8\%$ over the baseline, yielding a corresponding improvement in training throughput.

blue violet orange orange!60!brown teal!70!green!70!yellow!50!gray c3OceanBlue!18 c3OceanBlue!60!black c3Blue!12 c3Blue!45!black c3Sage!25 c3Sage!60!black c3Violet!22 c3Violet!60!black c3Orange!12 c3Orange!78!black c3Orange!4!white c3Rust!70!black gray!16 black!70 c3Orange!55!yellow c3Sage!50!yellow c3OceanBlue!55!c3Sage c3Blue!65!c3Violet c3Rust!82!gray!97 c3Gold!78!gray!95 c3Olive!85!gray!97 c3Sage!92!gray!97 c3Teal!82!gray!95 c3OceanBlue!80!gray!95 c3Indigo!50!gray!92 c3Berry!85!gray!95 c3Cocoa!90!gray!97

Figure 13: **Look-ahead packing in the JointDataLoader.** The loader greedily scans samples from the selected stream and packs those that fit within the remaining token budget into the current mini-batch (Mint). Samples that exceed the budget are temporarily set aside in a lookaside buffer (Rose), allowing later smaller samples to fill the remaining capacity. At the end of the iteration, skipped samples are returned to the head of the stream buffer in their original arrival order, reducing padding while preserving stream order across iterations.

**Cold-start handling.** Several of our data streams incur substantial first-batch latency, dominated by worker-process spawning, filesystem metadata caching for newly opened shards, and stream-specific deserialization warm-up. If this latency were paid at the first training step, it would race against the NCCL collective on that step, with a high probability of triggering a watchdog timeout on the slowest rank—particularly at scale, where the maximum over ranks is the relevant statistic. To eliminate this failure mode, the Joint Data-Loader performs an explicit pre-warm stage during construction: it fetches one batch from every stream so that worker pools, file handles, and deserialization caches are fully primed, and then issues a distributed barrier before returning control to the training loop. This guarantees that every rank has paid the cold-start cost before the first forward pass and that the first iteration runs against fully warmed streams.

**Observability and integration.** At every iteration, the Joint Data-Loader emits a structured record of packing statistics to a training-side monitoring callback, which aggregates the per-rank records across the distributed group and logs the result to Weights & Biases. The reported metrics include the empirical per-stream sampling ratio (compared against the configured target mixture), the number of samples packed per iteration, per-stream buffer occupancy and wait time, the look-ahead saturation rate, and per-iteration token-budget utilization. These metrics expose the failure modes most likely to degrade large-scale training without crashing it so that such issues are surfaced in the training dashboard within minutes of onset rather than discovered later from model behavior.

### 5.2.2 Attention Implementation

As discussed in Sec. 2.3.1, the Mixture-of-Transformers architecture in Cosmos 3 imposes two distinct attention requirements that must coexist within a single forward pass: the Reasoner pathway employs causal attention over the Reasoner tokens only, while the Generator pathway employs bidirectional attention over the concatenation of the Reasoner and the Generator tokens, so that each Generator token can condition on the full context. Naively expressing these heterogeneous masking patterns with general-purpose operators such as FlexAttention produces correct results but underutilizes the hardware: the masking structure is opaque to the kernel, and padding-equivalent work is performed inside otherwise-skipped attention blocks. This degrades tensor-core utilization and inflates memory-bandwidth pressure.

To address this, we co-designed a custom two-way flat attention mechanism that exposes the cross-pathway masking structure directly to a high-performance variable-length attention kernel. Fig. 14 illustrates the design. The computation is decomposed into two separate kernel invocations. The first handles the Reasoner pathway and is a standard variable-length scaled dot-product attention (SDPA) \[231\] call with a causal mask, operating only on the Reasoner queries, keys, and values. The second handles the Generator pathway and requires the Reasoner and Generator key/value streams to be visible to each Generator query within the same sample, but strictly separated across samples in a packed batch. We achieve this by flattening and interleaving the two token streams at the sample granularity in the order $$[R_0, G_0, R_1, G_1, \ldots, R_n, G_n]$$ where $R_i$ and $G_i$ denote the Reasoner and Generator key/value tokens of sample $i$, respectively. Each Generator query attends bidirectionally over its own sample’s $[R_i, G_i]$ block. This formulation expresses the full cross-pathway attention with two variable-length kernel launches per layer, supports both causal and bidirectional masking within one packed representation, eliminates the padding overhead inherent to fixed-length implementations, and yields $22\%$ improvement in end-to-end training throughput compared to a FlexAttention-based baseline for the Cosmos3-Nano model.

![](images/6c63fecda0b4909db861e01889fb461639ab359a4181d92bbf30b01eb66fa447.webp)

Figure 14: **Two-way flat attention.** Each pathway is implemented as a single variable-length SDPA call. **(a)** The Reasoner pathway uses a standard causal `varlen` call on the packed Reasoner tokens, producing a block-diagonal causal mask. **(b)** The Generator pathway packs Generator queries separately from the interleaved key/value stream <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">[</mo><msub><mi>R</mi><mn>0</mn></msub><mo>,</mo><msub><mi>G</mi><mn>0</mn></msub><mo>,</mo><msub><mi>R</mi><mn>1</mn></msub><mo>,</mo><msub><mi>G</mi><mn>1</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>R</mi><mi>n</mi></msub><mo>,</mo><msub><mi>G</mi><mi>n</mi></msub><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">[R_0, G_0, R_1, G_1, \ldots, R_n, G_n]</annotation></semantics></math>. The resulting mask is block-diagonal but rectangular within each block, so that each Generator query attends bidirectionally over its own sample’s <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">[</mo><msub><mi>R</mi><mi>i</mi></msub><mo>,</mo><msub><mi>G</mi><mi>i</mi></msub><mo stretchy="false" form="postfix">]</mo></mrow><annotation encoding="application/x-tex">[R_i, G_i]</annotation></semantics></math> context without crossing sample boundaries. The example uses three packed samples with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">(</mo><mo stretchy="false" form="prefix">|</mo><msub><mi>R</mi><mi>i</mi></msub><mo stretchy="false" form="prefix">|</mo><mo>,</mo><mo stretchy="false" form="prefix">|</mo><msub><mi>G</mi><mi>i</mi></msub><mo stretchy="false" form="prefix">|</mo><mo stretchy="false" form="postfix">)</mo><mo>=</mo><mo stretchy="false" form="prefix">(</mo><mn>3</mn><mo>,</mo><mn>2</mn><mo stretchy="false" form="postfix">)</mo><mo>,</mo><mspace width="0.167em"></mspace><mo stretchy="false" form="prefix">(</mo><mn>2</mn><mo>,</mo><mn>3</mn><mo stretchy="false" form="postfix">)</mo><mo>,</mo><mspace width="0.167em"></mspace><mo stretchy="false" form="prefix">(</mo><mn>4</mn><mo>,</mo><mn>1</mn><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">(|R_i|, |G_i|) = (3, 2),\,(2, 3),\,(4, 1)</annotation></semantics></math>.

The variable-length attention backend is selected per platform to match the most performant and numerically validated implementation available on the target hardware. On Hopper-class GPUs (H100, H200), we use FlashAttention-3 \[81\], which exploits the WGMMA instructions and TMA-based asynchronous data movement of the Hopper architecture to deliver near-peak attention throughput. On Blackwell-class GPUs (GB200), we use NATTEN \[199\], whose variable-length kernels are built on the CUTLASS template library and are specifically tuned for the fifth-generation tensor cores and updated memory hierarchy of Blackwell (SM100/SM103). Both backends are accessed through a common dispatch interface, so the choice of kernel is transparent to the rest of the training stack and can be revisited as new backends mature.

### 5.2.3 Distributed Training

Cosmos 3 Reasoner and Generator are trained separately with a distributed-training stack that combines Hybrid Sharded Data Parallelism (HSDP) with Context Parallelism (CP). HSDP shards model parameters, gradients, and optimizer states within each replica group while replicating across groups, which trades a modest amount of intra-group communication for the memory headroom required to train multi-billion-parameter models on commodity per-GPU memory budgets. CP, in contrast, addresses a different bottleneck: per-sequence activation memory, which scales linearly with context length and would otherwise force a hard upper bound on the trainable sequence size. The two strategies compose orthogonally, and the (HSDP-degree, CP-degree) configuration is chosen per experiment to fit the target model size, sequence length, and cluster topology.

**Context parallelism via the Ulysses scheme.**

For CP, we adopt the Ulysses scheme \[62\], which partitions the input sequence along the token dimension across CP-rank devices outside of attention and employs two all-to-all collectives per attention layer to transition between sharding axes. The first collective redistributes the Q/K/V activations from the sequence dimension to the attention-head dimension, so that each rank holds the complete sequence for a disjoint subset of heads and can execute attention locally without further cross-rank communication; the second collective restores the original sequence-sharded layout on the attention output.

The scheme integrates cleanly with sequence packing (described in Sec. 5.2.1) and the two-way attention mechanism. The flattening and interleaving of the Reasoner and Generator key/value streams for the bidirectional attention operation is deferred until after the head-axis redistribution, at which point each rank already holds the full sequence for its assigned heads and can perform the concatenation locally. The same variable-length attention kernels are therefore reused unchanged inside CP, with no need for CP-specific kernel variants. The maximum CP degree supported by this implementation is bounded by the number of query heads in the model—32 for Cosmos3-Nano and 64 for Cosmos3-Super—which we find to be a non-restrictive limit in practice given the context lengths and per-GPU memory budgets targeted by Cosmos 3.

**Why not ring attention?**

We considered implementing CP via ring attention as an alternative, but found it substantially less attractive in our setting. Ring attention would require materializing a single packed sequence containing the interleaved Reasoner and Generator tokens before sharding it across CP ranks, in order to expose a contiguous K/V stream to the ring schedule. This precludes the independent sharding of the two pathways that Ulysses naturally permits, and complicates the construction of the per-sample bidirectional/causal masks under the rotating ring schedule. Combined with the favorable bandwidth profile of all-to-all on NVLink-connected nodes, these factors led us to adopt Ulysses as the CP strategy for Cosmos 3.

### 5.2.4 Selective Activation Checkpointing

Computing the backward pass of a transformer requires the intermediate activations produced during the forward pass to be available, but materializing all of them simultaneously in GPU memory is prohibitive at the model sizes and context lengths targeted by Cosmos 3. The standard mitigation is activation checkpointing \[248\]: the forward pass stores only a sparse set of “anchor” activations and discards the rest, and the discarded tensors are recomputed during the backward pass by re-running the corresponding forward subgraph from the nearest saved anchor. The default policy stores only the inputs of each transformer block and recomputes everything inside the block on demand; this minimizes activation memory but introduces an additional forward pass during backward, inflating per-step FLOPs by roughly $33\%$ and reducing end-to-end training throughput accordingly.

To reduce this recomputation overhead while staying within the activation-memory budget, we apply Selective Activation Checkpointing (SAC), in which a curated subset of intermediate tensors is additionally retained in memory rather than recomputed. The selection is guided by a simple cost-benefit heuristic: rank candidate operations by their FLOPs-to-memory ratio—i.e., the recomputation cost saved per byte of activation memory committed—and materialize those with the highest ratio first, until the activation-memory budget is exhausted. For Cosmos 3, attention outputs are by far the dominant beneficiary of this policy. Attention recomputation is expensive because its cost scales quadratically with sequence length, yet the attention output tensor itself is comparatively small (linear in sequence length and hidden size), making it the operation with the highest FLOPs-to-memory ratio. Users can additionally configure custom save sets through regular-expression patterns over operation names, which we use to retain a small number of secondary tensors when the residual activation-memory headroom permits.

In our measurements, applying SAC with attention outputs materialized yields a $13\%$ improvement in end-to-end training throughput for Cosmos3-Nano at a per-batch token budget of $74{,}000$ tokens, with no change in numerical results.

### 5.2.5 Torch Compile for Transformer Blocks

We apply `torch.compile` with `fullgraph=True` and `dynamic=True` across the training graph. The `fullgraph` mode eliminates CPU overheads and enables operator fusion, while `dynamic=True` handles the variable sequence lengths arising from mixed-modality batches—where, for example, Generator pathway tokens are substantially longer than those of image batches across iterations. Torch compile improves training throughput by $41\%$ for Cosmos3-Nano Generator training.

### 5.2.6 Video Tokenizer

Cosmos 3 training requires decoded video frames to be tokenized on-the-fly into latent representations by a video VAE: Wan2.2 \[293\] in our configurations. In the initial implementation, we observed that the tokenizer occupied a disproportionate fraction of each training step—dominating the forward pass for the smaller Cosmos3-Edge and Cosmos3-Nano models. In such models, the transformer compute is small enough that the VAE is not amortized by the rest of the step. Because the tokenizer sits on the critical path between the data loader and the training loop, any latency it introduces directly degrades training throughput. We therefore implemented a series of targeted optimizations that, together, reduce the tokenizer’s wall-clock contribution significantly.

**Chunked encoding.**

The Wan2.2 causal tokenizer encodes a 1-frame “prime” chunk followed by groups of 4 pixel frames per latent chunk; the default per-call granularity is one latent chunk (i.e. , 4 frames after the prime). This default leaves the GPU substantially under-utilized for the spatial resolutions used in training, because each kernel launch operates on too little work to saturate the tensor cores. We instead invoke the encoder on a configurable number of pixel frames per call, trading additional activation memory for higher arithmetic intensity per launch. The optimal chunk size is resolution-dependent. At higher spatial resolutions, each frame already consumes substantial memory, so fewer frames per call are admissible before triggering OOMs, whereas at lower resolutions, much larger chunks are feasible and beneficial. We empirically determined the following operating points on our training hardware: 68 frames for 256p, 24 frames for 480p, and 12 frames for 720p. These configurations push the encoder onto the compute-bound side of the roofline curve while staying well under per-GPU memory budgets, yielding the bulk of the per-step speedup.

**Ahead-of-time compilation.**

blue violet orange orange!60!brown teal!70!green!70!yellow!50!gray c3OceanBlue!18 c3OceanBlue!60!black c3Blue!12 c3Blue!45!black c3Sage!25 c3Sage!60!black c3Violet!22 c3Violet!60!black c3Orange!12 c3Orange!78!black c3Orange!4!white c3Rust!70!black gray!16 black!70 c3Orange!55!yellow c3Sage!50!yellow c3OceanBlue!55!c3Sage c3Blue!65!c3Violet c3Rust!82!gray!97 c3Gold!78!gray!95 c3Olive!85!gray!97 c3Sage!92!gray!97 c3Teal!82!gray!95 c3OceanBlue!80!gray!95 c3Indigo!50!gray!92 c3Berry!85!gray!95 c3Cocoa!90!gray!97

![](images/2a4fabd3398941dee5f8dec3cd10fcb65c89422c4f07a0aa10b78f518e027f75.webp)

Figure 15: **Sharded AOT compilation of the Wan2.2 tokenizer.** The <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>45</mn><annotation encoding="application/x-tex">45</annotation></semantics></math> static-shape graphs arising from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="prefix">{</mo><mn>3</mn><mrow><mspace width="0.333em"></mspace><mtext mathvariant="normal"> resolutions</mtext></mrow><mo stretchy="false" form="postfix">}</mo><mo>×</mo><mo stretchy="false" form="prefix">{</mo><mn>5</mn><mrow><mspace width="0.333em"></mspace><mtext mathvariant="normal"> aspect ratios</mtext></mrow><mo stretchy="false" form="postfix">}</mo><mo>×</mo><mo stretchy="false" form="prefix">{</mo><mn>3</mn><mrow><mspace width="0.333em"></mspace><mtext mathvariant="normal"> tokenizer call modes</mtext></mrow><mo stretchy="false" form="postfix">}</mo></mrow><annotation encoding="application/x-tex">\{3\text{ resolutions}\} \times \{5\text{ aspect ratios}\} \times \{3\text{ tokenizer call modes}\}</annotation></semantics></math> are partitioned across ranks; each rank performs compilation on its assigned graph(s), writes the compiled artifact to a shared filesystem, and loads the full set of artifacts before training begins. Warm-up time drops from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mspace width="-0.167em"></mspace><mn>15</mn></mrow><annotation encoding="application/x-tex">\sim\!15</annotation></semantics></math> min (serial) to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>&lt;</mo><mspace width="-0.167em"></mspace><mn>1</mn></mrow><annotation encoding="application/x-tex">&lt;\!1</annotation></semantics></math> min (sharded).

On top of chunked encoding, we use `torch.compile` on the tokenizer, which delivers an additional $52\%$ reduction in encode latency by fusing pointwise operations and selecting optimized kernel schedules for the encoder’s convolution and attention blocks. Maximizing throughput requires static input shapes, so the encoder is compiled separately for each shape it may be invoked with. Cosmos 3 training spans three spatial resolutions ($256\text{p}$, $480\text{p}$, $720\text{p}$) and five aspect ratios per resolution. Within each (resolution, aspect-ratio) combination, the causal tokenizer is called in two modes: prime-chunk encoding and chunked encoding with cache sizes of $1$ and $2$. This yields $3 \times 5 \times 3 = 45$ distinct graphs that must be compiled before training can begin. Compiling all $45$ graphs serially on every rank inflated trainer startup by roughly $15$ minutes.

To eliminate this overhead, we shard the compilation across data-parallel ranks using AOTInductor \[230\] as shown in Fig. 15, which performs ahead-of-time compilation and serializes the resulting kernels and host code to disk. With at least $45$ ranks (which is satisfied by all of our training configurations), each rank compiles exactly one graph; the compiled artifacts are written to a shared filesystem, after which every rank loads the full set of $45$ graphs from disk. This reduces the warm-up overhead to under one minute. To accommodate videos with arbitrary frame counts under static-shape compilation, each input clip is right-padded to the next multiple of the configured encode-chunk size prior to encoding, and the resulting latent tensor is cropped along the temporal axis to the exact expected sequence length before being consumed by the model.

**Specialization to known frame counts.**

For datasets in which the per-clip frame count is fixed and known a priori—for example, robot action datasets, where every episode contributes a clip of identical length—we specialize the compilation to the exact tensor shapes that arise at runtime, bypassing the padding-and-crop fallback used in the general case. This eliminates the padded-tail compute, removes the corresponding latent-cropping step, and yields a small but consistent additional throughput improvement on such datasets.

### 5.2.7 Checkpointing

To eliminate save-induced stalls, checkpointing is fully overlapped with training. Following Torchtitan \[275\], checkpoint writes are routed through a dedicated Gloo process group rather than the NCCL communicator carrying training collectives, isolating I/O traffic from GPU-side communication. This asynchronous design hides the highly variable object-store write latencies and removes nearly all save-time overhead, at the cost of a modest increase in host memory. Table 7 quantifies the resulting benefit: relative to synchronous checkpointing at a 30-minute interval, asynchronous checkpointing reduces end-to-end training time by $4\%$ for Cosmos3-Nano and $9\%$ for Cosmos3-Super.

| **Model** | **Checkpoint Save Time (s)** | **Speedup over Synchronous** |  |  |
|:---|---:|:--:|---:|:--:|
|  | **Mean** | **Min** | **Max** |  |
| **Cosmos3-Nano** | 72 | 43 | 250 | $4\%$ |
| **Cosmos3-Super** | 167 | 40 | 736 | $9\%$ |

Table 7: **Benefits of asynchronous checkpointing.** Compared with synchronous checkpointing at a 30-minute interval, asynchronous checkpointing reduces end-to-end training time by $4\%$ and $9\%$ for **Cosmos3-Nano** and **Cosmos3-Super**, respectively. The larger savings on **Cosmos3-Super** reflect its longer checkpoint save times.

**Asynchronous save mechanism.** At construction time, the checkpointer launches a long-lived child process using the `spawn` start method and communicates with it through multiprocessing queues. The child process joins a Gloo process group and performs CPU-side reductions needed to construct the save plan, leaving GPUs available for training. It then blocks on an inbound queue until it receives either a checkpoint save request or a termination sentinel.

**Save plan memorization.** To further reduce overheads, checkpoint save plans are computed during the first checkpoint saving operation, and reused for subsequent saves. This is possible because the save plan is a deterministic function of the state-dict topology. Reusing the plan avoids repeated metadata communication across ranks and reduces checkpointing overhead by approximately **60%**, further decreasing the likelihood that asynchronous checkpointing becomes a training bottleneck.

**Optimizing for object storage.** During checkpoint saving, each rank writes its local shard of the state dictionary to object storage. Replicated tensors, which may be present on multiple ranks, are deduplicated before writing. In the default round-robin assignment, replicated tensors may be written by different ranks, requiring each rank to read all checkpoint files during loading in order to recover the replicated state. This introduces significant overhead because full files must be loaded even when only a subset of their contents is required. To reduce this overhead, we set `dedup_to_lowest_rank = True`, which stores replicated tensors only on the lowest-numbered rank in the corresponding submesh, typically rank 0. During loading, each rank then reads only its own shard and the rank-0 shard. This substantially reduces checkpoint load time, particularly for optimizer state dictionaries, which contain many small replicated tensors.

**Random state restoration.** The trainer restores random number generator (RNG) state in a rank-aware manner. Since RNG state is keyed by rank, a resumed job first checks the checkpoint metadata for the key corresponding to its own rank and requests that state only if it is present. This preserves compatibility with older checkpoints that predate the rank-keyed RNG format. If the rank-specific key is absent, the rank retains its current RNG state.

### 5.2.8 Throughput Summary

Table 8 reports steady-state, per-GPU training throughput for the Cosmos 3 dense configurations measured on NVIDIA GB200 systems. Although Cosmos 3 supports multiple training modes across heterogeneous modalities and tasks, these measurements were obtained using a joint text-to-image and text-to-video training configuration to enable a standardized throughput comparison. Fig. 10 illustrates the pre-training data mixture used. Cosmos3-Nano was benchmarked using 1024 NVIDIA GB200 GPUs, while Cosmos3-Super was benchmarked using 2048 NVIDIA GB200 GPUs.

The Nano model achieves the highest raw token throughput, processing 507 iterations per hour and reaching 4.56M image tokens and 16.23M video tokens per GPU-hour. In contrast, the larger Super model performs substantially more computation per iteration, reducing its iteration rate to 185 iterations per hour and its throughput to 1.66M image tokens and 5.91M video tokens per GPU-hour.

Despite its lower token throughput, Cosmos3-Super achieves higher arithmetic utilization, increasing per-GPU throughput from 520 to 673 TFLOPS and improving MFU from 0.23 to 0.30. This reflects the expected trade-off between model scale and training throughput: Cosmos3-Nano is optimized for maximizing token processing throughput, whereas Cosmos3-Super more effectively saturates GPU compute resources through increased model capacity and computation per token.

| **Model** | **Iter (s)** | **TFLOPS** | **MFU** | **Iter/hr** | **Img Tok/hr/GPU (M)** | **Vid Tok/hr/GPU (M)** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| **Cosmos3-Nano** | 7.1 | 520 | 0.23 | 507 | 4.56 | 16.23 |
| **Cosmos3-Super** | 19.5 | 673 | 0.30 | 185 | 1.66 | 5.91 |

Table 8: **Steady-state training throughput for Cosmos 3 dense model configurations.** TFLOPS and MFU are reported per GPU. Image and video token throughput are reported separately in millions of tokens per GPU-hour. The experiments were conducted with NVIDIA GB200 GPUs, where the Nano and Super runs took 2048 and 4096 GPUs, respectively.

## 5.3 Serving Infrastructure

Cosmos 3 is integrated with multiple production-grade serving frameworks to support a broad range of deployment scenarios. Reasoner is supported by TensorRT-LLM \[276\] and vLLM \[286\], both of which provide highly optimized autoregressive decoding through paged KV-cache management, continuous batching, and fused attention kernels. Generator inference is supported by vLLM-Omni (multimodal extension of vLLM for diffusion-based generation) \[287\], which provides complementary trade-offs between peak throughput and multi-tenant scheduling efficiency. In addition to these production backends, we provide a reference implementation in native PyTorch that prioritizes readability and modifiability, serving as both a faithful specification of the inference algorithm and a starting point for downstream adaptation, research extensions, and integration into custom application pipelines.

### 5.3.1 Plain PyTorch

The plain PyTorch serving path executes the model and the surrounding inference procedure directly in eager-mode PyTorch—without dependence on specialized serving runtimes—and is designed to mirror the training-time computation as faithfully as possible. This path is responsible for the complete end-to-end inference workflow, comprising the stages described below:

- *Input preparation.* Parses the text prompt, loads any image, video, or action conditioning, constructs the modality-specific conditioning dictionaries consumed by the model, and assembles the corresponding input tensors and metadata.

- *Autoregressive loop.* In the Cosmos 3 Reasoner, output tokens are produced autoregressively, with each step conditioned on the previously generated tokens and on the cached key/value states of the conditioning context.

- *Diffusion loop.* In the Cosmos 3 Generator, the PyTorch path constructs the timestep schedule, invokes the denoiser at each step, applies classifier-free guidance (CFG), updates the latent state according to the sampler, and manages the request-level control flow around the denoising process.

- *Decoding and post-processing.* Once denoising completes, the resulting latent representation is decoded into the target modality—text, image, video, audio, or action—post-processed as required, and returned to the caller through the serving interface.

Because the native PyTorch backend preserves the model’s original PyTorch structure, it serves as the primary target for landing new model features, sampler modifications, KV-cache and activation-cache policies, and debugging instrumentation. New capabilities are validated in this backend first and only subsequently ported to the production runtimes (TensorRT-LLM and vLLM), ensuring that the reference implementation remains the authoritative specification of the inference algorithm. The PyTorch backend exposes the following features and optimizations.

**Torch compile with CUDA graphs.**

Since the PyTorch native inference path keeps request orchestration and sampling logic in Python, a major serving bottleneck is host-side kernel launch overhead during repeated denoising steps. We therefore optimize the PyTorch path using torch.compile and CUDA graph replay. CUDA graph optimization is implemented at transformer-layer granularity, capturing repeated transformer block executions. Each block is compiled with torch.compile in `reduce-overhead` mode, which allows PyTorch Inductor to lower the block and use CUDA graph replay when the block is invoked with compatible tensor shapes and memory layouts. The outer inference loop remains in ordinary PyTorch, i.e. , prompt handling, timestep scheduling, sampler updates, CFG orchestration, decoding are not part of the captured graph. The graph contains the numerically heavy and frequently repeated per-layer computation, while dynamic serving logic remains outside the graph. The benefit of CUDA graphs is most visible for T2I-style generation, where shorter generation workloads and smaller kernels make CPU launch overhead a larger fraction of end-to-end latency. CUDA Graphs on T2I generation yielded 30% to 60% speedups on different hardware backends.

**Distributed inference.**

We employ context parallelism (CP) at inference time to support generations exceeding per-GPU memory capacity constraints. We retain the Ulysses scheme \[62\] used during training, ensuring consistency between the two regimes. Beyond enabling long-context inference, CP also serves as a latency-reduction mechanism by distributing the forward pass across multiple GPUs; this benefit is realized even in regimes where a single device’s memory is sufficient to hold the full context, making CP a general-purpose tool for accelerating inference.

In addition to context parallelism, we exploit classifier-free guidance (CFG) parallelism to further reduce end-to-end inference latency. Diffusion sampling with CFG requires, at every denoising step, two forward passes through the model—one conditioned on the input prompt and one unconditional—whose noise predictions are linearly combined to produce the guided update. Because the conditional and unconditional passes operate on independent inputs and only need to synchronize once per step to form the guided prediction, they are an ideal target for parallelization across two GPUs. In practice, we dispatch the conditional and unconditional batches concurrently, and perform a single lightweight point-to-point exchange to combine the two predictions before advancing the sampler. This nearly halves the per-step latency, and composes cleanly with context parallelism to deliver multiplicative latency reductions on multi-GPU nodes.

**Reasoner tower caching.**

For tasks such as text-to-image (T2I), text-to-video (T2V), image-to-video (I2V), and video-to-video (V2V) generation, the conditioning inputs to the Reasoner tower—text prompts and, where applicable, conditioning images or videos—are fixed for the duration of the sampling trajectory. As a result, the Reasoner’s outputs are invariant across diffusion steps and depend only on the conditioning, not on the current noise level or partially denoised sample. We exploit this property by computing the Reasoner forward pass once at the start of inference and caching its outputs for reuse across all subsequent denoising steps. Because the cached activations are mathematically identical to those that would be recomputed at each step, this optimization yields a substantial reduction in per-step latency without any impact on generation quality.

**Batching.**

Inference throughput can be further improved by batching multiple samples into a single forward pass, amortizing per-step overheads (kernel launches, weight reads, and collective communication) across a larger volume of useful work. Our inference batcher reuses the variable-length sequence-packing mechanism developed for training: rather than padding shorter sequences to a common length—which wastes both compute and memory on padding tokens—it concatenates samples of heterogeneous shapes into a single packed tensor and supplies the corresponding cumulative sequence-length metadata to attention and other shape-sensitive operators. The user specifies one of two budgeting modes: a total token budget (the maximum number of tokens allowed within a batch) or a fixed sample count. Given the chosen budget, the batcher greedily packs incoming samples until the budget is exhausted while respecting any per-device memory constraints. This design improves GPU utilization in throughput-oriented deployments such as offline corpus generation and large-scale evaluation, but provides no benefit in latency-bound settings (e.g. , robotics workloads) where a single sample must be processed in isolation; in those regimes, the batcher is configured with a sample count of one and effectively disabled.

Table 9 reports the inference throughput obtained by request batching on the text-to-video (T2V) task with 189-frame outputs. At 256p, batching yields throughput gains of $8\%$ to $55\%$. The benefits diminish at 480p, where each sample already provides sufficient work to saturate the GPU and leaves limited headroom for additional parallelism. At 720p, the $74{,}000$ context window admits only $B{=}1$, precluding any batching speedup.

| **HW Backend** | **Cosmos3-Nano** | **Cosmos3-Super** |             |             |
|:---------------|:----------------:|:-----------------:|:-----------:|:-----------:|
|  |   **T2V-256**    |    **T2V-480**    | **T2V-256** | **T2V-480** |
| H100 80GB      |      $8\%$       |       $2\%$       |   $55\%$    |    $5\%$    |
| GB200          |      $40\%$      |       $2\%$       |    $9\%$    |    $1\%$    |

Table 9: **Inference speedup from batching**. The **Cosmos3-Nano** and **Cosmos3-Super** are evaluated on the text-to-video (T2V) task with 189-frame outputs. We report results at 256p and 480p, using maximum admissible batch sizes of $B=6$ and $B=3$, respectively, under the 74k-token context limit. 720p is omitted, as it admits only $B=1$ within the same budget.

**Generation with prompt upsampling.**

Inference additionally supports a prompt-upsampling mode (see more details in Sec. 6.3.2) in which a short, free-form user prompt is expanded by the Reasoner into a richer, structured JSON description of the desired output (covering, for example, scene composition, subject attributes, camera and motion specifications, lighting, and style). The upsampled description is generated autoregressively by the Reasoner and is then supplied to the Generator as an additional conditioning input, alongside any image, video, or action conditioning provided by the user, to synthesize the final output. This pipeline serves two purposes: it offloads the burden of detailed prompt engineering from the end user to the model itself, consistently improving downstream generation quality, and it exercises the full omnimodal end-to-end across both Reasoner and Generator pathways within a single inference invocation—demonstrating that two pathways can be composed seamlessly to produce high-fidelity multimodal outputs from a minimal user specification.

**Throughput vs serving considerations.**

Inference workloads generally optimize for one of two competing objectives: throughput or latency. Batch inference, in which a large set of outputs is generated for a fixed corpus of inputs, is typically optimized for throughput, since end-to-end wall-clock time and aggregate cost are the metrics of interest. In contrast, latency-sensitive applications such as robotics—where actions must be produced from a specific starting context with tight per-step deadlines—prioritize responsiveness, and the relevant metric is time-to-first-token (or time-to-first-action) and per-step latency. The optimizations described above target these regimes differentially: distributed inference (context parallelism and CFG parallelism) primarily reduces latency by parallelizing a single request across multiple devices, whereas batching primarily improves throughput by amortizing per-step overheads across multiple concurrent requests. The remaining optimizations—torch compile, and reasoner-output caching—benefit both regimes simultaneously.

### 5.3.2 Inference Frameworks for Reasoner: vLLM and TensorRT-LLM

Because the Nano and Super Reasoners are built on the Qwen3-VL \[235\] backbone, their integration into vLLM and TensorRT-LLM reuses the upstream Qwen3-VL support already present in both frameworks. This allows us to inherit, out of the box, the optimized attention kernels, paged KV-cache management, continuous batching, and multimodal input handling that the two backends already provided for the Qwen3-VL family, requiring only minimal configuration changes to bind the Cosmos 3 model weights and tokenizer to the existing execution paths.

The Edge Reasoner, in contrast, is built on a custom Nemotron backbone \[200\], which is not natively supported in vLLM. We therefore implemented a dedicated integration that follows the vLLM model-contributor conventions. This integration is structured to be upstreamable, easing future maintenance and enabling community contributions.

### 5.3.3 Inference Frameworks for Generator: vLLM-Omni

Cosmos 3 Generator is integrated into vLLM-Omni to leverage its optimized serving stack for diffusion-based multimodal generation. The integration implements Cosmos 3 Generator as a first-class vLLM-Omni model and supports the full set of Generator modalities, including image, video, audio, and action-conditioned generation. It follows the model-contributor conventions and coding style of the vLLM-Omni framework, making the implementation compatible with the framework’s existing scheduling, distributed execution, memory-reduction, and quantization features.

This integration is particularly important for Generator serving because diffusion-based generation requires many repeated transformer evaluations over large image, video, or multimodal token sequences. The vLLM-Omni backend therefore focuses on reducing per-step latency, lowering peak memory usage, and improving throughput while preserving generation quality. The Cosmos 3 Generator integration supports the following vLLM-Omni features:

- *Cache-DiT.* A training-free acceleration method that reuses cached transformer-block outputs across adjacent denoising steps, allowing redundant computation to be skipped with negligible impact on generation quality.

- *Ulysses context parallelism.* A context-parallel execution scheme that shards long image and video token sequences across multiple GPUs and uses all-to-all attention communication to reduce per-device memory usage and improve latency.

- *CFG-Parallel.* A parallelization strategy for classifier-free guidance that dispatches the conditional and unconditional forward passes to separate GPU ranks. The two predictions are synchronized once per denoising step to form the guided update, reducing the latency of CFG-based sampling.

- *HSDP.* A memory-efficient distributed inference mode that shards transformer weights across GPUs using FSDP2 and gathers parameters on demand during the forward pass, reducing peak GPU memory requirements for large Generator models.

- *CPU offload.* A layer-wise offloading mechanism that moves model parameters between CPU and GPU memory during inference, trading additional data-transfer overhead for substantially lower peak GPU memory usage.

- *VAE-Patch-Parallel.* A parallel VAE execution mode that partitions latent or pixel tensors into spatial tiles and encodes or decodes them across multiple ranks, reducing both per-device memory consumption and VAE latency.

- *Quantization.* A dynamic FP8 quantization path that lowers the precision of dominant compute operations to reduce inference latency and peak GPU memory usage while maintaining acceptable generation quality.

Together, these features allow Cosmos 3 Generator to scale from memory-constrained single-GPU deployments to high-throughput multi-GPU serving. Cache-DiT and quantization reduce the cost of repeated denoising computation, context parallelism and CFG-Parallel improve latency by distributing a single request across GPUs, and HSDP, CPU offload, and VAE-Patch-Parallel reduce memory pressure for large-resolution or long-duration generation tasks. Figure 16 summarizes Cosmos3 serving performance by comparing single-GPU runs on different hardware backends as well as comparing multi-GPU runs on B200s. The evaluation is done for PyTorch-OSS and vLLM-Omni frameworks.

![](images/c9b18a42999460fbc0c83d2030c653a300f31878457d3fa78313a03227501795.webp)

Figure 16: **Cosmos 3 serving performance.** (a) Cosmos3-Nano 720p T2V 1-GPU latency on H100 NVL and B200, to observe performance on different hardware backends. (b) Cosmos3-Nano 720p T2I 1-GPU latency on H100 NVL and B200, to observe performance on different hardware backends. (c) 720p T2V latency scaling on B200 from 1 to 8 GPUs for Cosmos3-Nano and Cosmos3-Super. Lower is better throughout.

## 5.4 Benchmark Infrastructure

The Cosmos benchmark system manages evaluation jobs for Cosmos models and stores both generated artifacts and evaluation results. An orchestration layer schedules generation, scoring, and endpoint evaluation jobs on Lepton or Slurm clusters and tracks the execution status of each stage. For every run, the system records metadata including the model checkpoint, code version, selected benchmarks, generation settings, benchmark-specific parameters, and associated datasets. Together, these records establish full traceability between each reported score and the exact model weights, inputs, parameter configurations, and evaluation code used to produce it.

The system supports the heterogeneous benchmark suite described in Sec. 6 without requiring all benchmarks to share a common implementation. Benchmarks evaluate generated video, audio, action trajectories, and text responses from reasoner models across a diverse set of criteria, including visual fidelity, audio quality, audio-visual synchronization, prompt and control adherence, action or trajectory accuracy, task completion, physical plausibility, and reasoning correctness. Evaluators include integrations with open-source libraries and public benchmark suites, as well as custom evaluators developed specifically for Cosmos. Scoring methods span reference-based error metrics, perceptual and temporal consistency measures, audio-video alignment metrics, VLM-based judges, human annotations, and exact-match or numeric-answer evaluation.

For Generator evaluation, benchmarking is separated into generation and scoring stages. Generation jobs execute models using either the PyTorch inference pipeline or one of the serving frameworks described in Sec. 5.3, and write generated outputs to object storage. Scoring jobs subsequently consume these stored artifacts, compute per-sample and aggregate metrics, and record results together with run metadata. This decoupled design allows outputs to be rescored with new metrics or evaluators without rerunning generation.

For Reasoner evaluation, we use the VLMEvalKit \[71\] framework together with vLLM. These jobs send prompts and multimodal inputs to deployed model endpoints, process model responses, and record benchmark scores and associated metadata.

Evaluation scores and run metadata are stored in a relational database, while generated artifacts are stored in object storage. Human-evaluation annotations are stored together with the evaluated artifacts and question sets, and aggregate human-evaluation results are tracked alongside automated metrics. A benchmark portal provides access to these records through dashboards, leaderboards, example-level inspection tools, and model-to-model or checkpoint-to-checkpoint comparisons.

# 6 Results

We evaluate Cosmos 3 across a broad spectrum of understanding and generation tasks that are central to Physical AI. Unlike prior systems that focus on a single modality or capability, Cosmos 3 is designed as a unified omnimodal world model that jointly supports reasoning, perception, simulation, and action generation. Our evaluation therefore spans both the Reasoner and Generator components, covering multimodal understanding, spatial and temporal reasoning, image and video generation, audio-visual generation, transfer generation, forward and inverse dynamics, and robot policy learning. Across these diverse benchmarks, Cosmos 3 consistently demonstrates strong results relative to both specialized open-source models and leading proprietary systems, highlighting the benefits of a unified world-model architecture for Physical AI. The following sections present detailed results for the Reasoner and Generator, together with analyses of their capabilities across robotics, autonomous driving, smart infrastructure, and general multimodal domains.

## 6.1 Reasoner Evaluation

|  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:--:|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | **Benchmark** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **Super** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 32B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 32B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 31B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| Pro$^\dagger$ |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **Nano** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 8B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 8B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E4B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 8B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 7B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| **Edge** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 2B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 2B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| E2B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| 2B |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|  | MMBench-Dev | 87.4 | <u>87.8</u> | 86.3 | 86.7 | **93.2** | 85.1 | <u>85.3</u> | 82.2 | 66.2 | **85.5** | 81.4 | 76.6 | <u>77.2</u> | 73.6 | 60.2 | **81.9** |
|  | RealWorldQA | 79.2 | <u>80.3</u> | 76.1 | 71.8 | **81.8** | 72.2 | **73.2** | 68.2 | 61.0 | <u>72.5</u> | 72.0 | **73.3** | <u>67.3</u> | 61.4 | 57.1 | 65.9 |
|  | CVBench | 88.0 | 86.8 | <u>88.1</u> | 84.1 | **88.6** | 86.5 | 85.2 | 85.6 | 68.1 | <u>87.5</u> | **87.8** | <u>84.9</u> | 78.7 | 78.7 | 56.1 | **85.7** |
|  | VideoPhy2 | **47.4** | 36.8 | <u>43.3</u> | 33.1 | 28.7 | **45.6** | 28.2 | <u>37.1</u> | 13.8 | 10.5 | 20.8 | **40.3** | 7.9 | <u>12.8</u> | 8.4 | 7.3 |
|  | CausalVQA | 77.0 | <u>81.0</u> | 74.5 | 76.5 | **92.0** | 70.0 | **72.0** | <u>71.5</u> | 38.0 | 68.5 | 63.0 | 37.0 | **57.0** | <u>53.5</u> | 29.5 | 51.0 |
|  | MVPBench | **70.3** | 58.6 | <u>62.2</u> | 27.0 | 59.4 | **66.9** | 51.6 | <u>54.2</u> | 32.8 | 50.1 | 43.3 | **53.3** | 43.6 | 43.7 | 31.9 | <u>44.9</u> |
|  | CountBenchQA | 89.1 | <u>93.6</u> | 87.5 | 79.1 | **95.3** | 84.8 | <u>89.5</u> | 79.9 | 55.4 | **90.5** | 84.6 | **89.9** | <u>87.5</u> | 79.7 | 56.9 | 86.0 |
|  | AI2D | 87.8 | 88.2 | 87.5 | <u>88.9</u> | **93.8** | <u>85.0</u> | 84.8 | 83.6 | 78.2 | **85.7** | 83.2 | 75.4 | <u>76.7</u> | 75.4 | 73.0 | **79.8** |
|  | DocVQA | 90.4 | **96.0** | 95.1 | 89.6 | <u>95.8</u> | 94.2 | **95.6** | 94.3 | 78.1 | <u>95.4</u> | 93.9 | 86.8 | **92.8** | 89.9 | 73.4 | <u>91.8</u> |
|  | InfoVQA | 82.4 | **87.6** | <u>85.1</u> | 66.5 | 85.0 | 81.8 | <u>83.4</u> | 79.8 | 46.1 | 81.8 | **84.2** | 60.1 | **71.7** | 65.0 | 37.8 | <u>70.5</u> |
|  | OCRBench-v2 | **66.7** | <u>65.9</u> | 57.4 | 61.8 | 64.5 | <u>60.1</u> | **64.1** | 56.6 | 42.4 | 58.6 | 41.2 | 43.7 | **54.2** | <u>50.1</u> | 37.8 | 41.0 |
|  | LogicVista | 55.9 | 47.9 | 46.1 | <u>57.0</u> | **81.9** | **43.2** | <u>41.8</u> | 37.4 | 31.5 | 40.3 | 39.6 | 34.7 | **39.4** | 34.0 | 29.5 | <u>34.9</u> |
|  | MMMU-Pro | 48.1 | 49.0 | 45.6 | <u>70.6</u> | **76.7** | 41.1 | 41.1 | 38.6 | **46.9** | <u>42.0</u> | 37.3 | 26.4 | <u>32.3</u> | 26.9 | **39.9** | 30.3 |
|  | MVBench | **74.5** | 72.6 | 72.5 | 64.4 | <u>72.8</u> | **73.2** | 69.1 | <u>70.1</u> | 48.9 | 69.5 | 56.1 | 58.2 | 60.3 | <u>60.5</u> | 41.2 | **64.7** |
|  | BlinkSpatial | 88.8 | 88.1 | 87.4 | <u>90.9</u> | **92.3** | 81.8 | **87.4** | <u>83.9</u> | 76.9 | 76.9 | 83.2 | 72.0 | <u>77.6</u> | 75.5 | 62.9 | **79.7** |
|  | BlinkDepth | **91.9** | 82.3 | 85.5 | <u>87.1</u> | 79.8 | **92.7** | 87.1 | 87.9 | 77.4 | <u>91.1</u> | 81.5 | 79.8 | 74.2 | <u>83.1</u> | 70.2 | **87.9** |
|  | RefCOCO | <u>89.5</u> | **90.6** | 70.7 | 81.8 | 84.3 | <u>84.3</u> | **87.3** | 81.1 | 71.5 | 75.9 | 74.3 | 80.1 | **84.5** | <u>80.8</u> | 66.3 | 71.2 |
|  | HallusionBench | 49.0 | 52.8 | 50.8 | <u>57.8</u> | **64.2** | 45.3 | **50.5** | 42.0 | 42.0 | <u>45.7</u> | 40.2 | 40.7 | <u>42.6</u> | 28.6 | 36.0 | **45.0** |
|  | IFBench | 37.0 | 37.0 | 28.2 | **52.3** | <u>42.5</u> | 28.5 | <u>32.0</u> | 26.0 | **34.2** | 22.8 | 25.8 | <u>20.8</u> | 20.0 | 19.8 | **29.0** | 17.8 |
|  | **General Avg.** | <u>73.7</u> | 72.8 | 70.0 | 69.8 | **77.5** | **69.6** | <u>68.9</u> | 66.3 | 53.1 | 65.8 | 62.8 | 59.7 | **60.3** | 57.5 | 47.2 | <u>59.9</u> |
|  | Cosmos-ER | <u>74.1</u> | 61.3 | **74.9** | 54.3 | 61.1 | <u>69.7</u> | 56.9 | **71.2** | 44.3 | 54.9 | 55.6 | <u>56.6</u> | 48.9 | **59.0** | 38.0 | 48.0 |
|  | Cosmos-CS | <u>66.4</u> | 63.4 | 65.2 | 61.1 | **69.5** | **63.9** | 58.4 | <u>63.1</u> | 43.2 | 54.1 | 53.8 | <u>51.5</u> | 49.7 | **54.8** | 35.3 | 49.0 |
|  | RefSpatial | <u>57.0</u> | 52.7 | 48.0 | 46.6 | **70.0** | **53.1** | <u>47.6</u> | 41.1 | 24.6 | 46.6 | 41.3 | **48.4** | 27.1 | 30.7 | 16.2 | <u>39.0</u> |
|  | VSI-Bench | **60.9** | <u>59.5</u> | 58.0 | 47.6 | 47.5 | 54.9 | <u>55.1</u> | 52.0 | 28.4 | **63.0** | 46.7 | <u>59.2</u> | 49.8 | 45.0 | 27.3 | **62.5** |
|  | SparBench | **54.9** | 48.0 | 42.9 | 46.6 | <u>51.5</u> | **54.8** | 40.1 | 38.0 | 28.5 | <u>49.5</u> | 41.2 | **52.8** | 34.5 | 35.5 | 30.6 | <u>47.8</u> |
|  | RynnBrain-Area | 53.0 | 53.1 | 50.4 | <u>58.7</u> | **65.4** | <u>52.0</u> | 33.2 | 43.4 | 35.7 | **56.6** | 47.1 | <u>39.1</u> | 24.4 | 31.9 | 31.2 | **58.1** |
|  | RynnBrain-Spatial | 34.5 | 16.8 | **42.2** | 32.4 | <u>36.8</u> | 26.1 | <u>37.5</u> | 35.5 | 33.9 | **59.0** | 37.2 | 22.6 | 29.7 | <u>33.9</u> | 19.7 | **55.7** |
|  | RynnBrain-Trajectory | <u>69.3</u> | 61.6 | 64.6 | 64.4 | **71.3** | **67.9** | 54.8 | <u>64.4</u> | 63.5 | 61.1 | 61.1 | 58.7 | 54.7 | **61.1** | <u>60.9</u> | 53.5 |
|  | RynnBrain-Affordance | 84.6 | 84.2 | <u>86.8</u> | **87.8** | <u>86.8</u> | 85.1 | 82.6 | 84.6 | 84.4 | <u>85.3</u> | **85.7** | 77.6 | 70.5 | <u>80.0</u> | 77.0 | **90.4** |
|  | RynnBrain-Object | 48.3 | **57.0** | 44.9 | 47.2 | <u>51.5</u> | 39.8 | <u>49.2</u> | 42.0 | 35.2 | **71.6** | 33.5 | 24.0 | <u>41.2</u> | 30.1 | 26.7 | **70.7** |
|  | RynnBrain-Grounding | 74.4 | <u>77.0</u> | 76.7 | 72.4 | **82.8** | <u>72.9</u> | 68.8 | 72.5 | 59.3 | **74.2** | 57.8 | <u>51.6</u> | 33.1 | **54.3** | 31.1 | 45.5 |
|  | MMSIBench | **41.8** | 33.0 | 31.4 | 32.3 | <u>40.8</u> | 36.2 | 26.3 | 29.5 | <u>37.6</u> | **38.4** | 30.1 | 32.3 | 28.5 | 28.9 | **33.7** | <u>33.2</u> |
|  | MMSIVideoBench | 26.1 | <u>33.8</u> | 29.6 | 33.6 | **38.6** | 27.2 | 28.8 | 29.4 | **39.4** | 28.2 | <u>30.0</u> | 24.9 | <u>25.5</u> | 23.9 | **32.5** | 24.5 |
|  | HealthSurgiBench | <u>44.5</u> | 24.4 | **53.9** | 19.1 | 24.6 | **56.1** | 23.0 | <u>46.9</u> | 20.7 | 23.3 | 24.0 | **62.1** | 26.0 | <u>31.3</u> | 17.3 | 18.3 |
|  | ERQA | <u>51.2</u> | 46.5 | 42.8 | 47.8 | **65.2** | **46.0** | 44.0 | <u>44.2</u> | 30.2 | 43.0 | 42.0 | **42.0** | 37.8 | 37.2 | 32.5 | <u>38.8</u> |
|  | RoboSpatialHome | **70.0** | <u>65.1</u> | 64.3 | 63.0 | <u>65.1</u> | <u>66.3</u> | 64.8 | 64.5 | 42.0 | **71.4** | 66.1 | **63.4** | 44.6 | 52.0 | 36.3 | <u>62.9</u> |
|  | Where2Place | **71.0** | 56.0 | 59.0 | 52.0 | <u>61.0</u> | **64.0** | 53.0 | 50.0 | 17.0 | 11.0 | <u>58.0</u> | **55.0** | 32.0 | <u>33.0</u> | 15.0 | 11.0 |
|  | **Robotics Avg.** | <u>57.8</u> | 52.6 | 55.0 | 51.0 | **58.2** | **55.1** | 48.5 | 51.3 | 39.3 | <u>52.4</u> | 47.7 | **48.3** | 38.7 | 42.5 | 33.0 | <u>47.6</u> |
|  | VANTAGE-2DGrounding | **76.2** | <u>72.4</u> | 45.7 | 45.1 | 46.9 | **75.6** | <u>73.3</u> | 66.9 | 10.1 | 67.6 | 59.4 | 49.8 | **65.1** | <u>56.3</u> | 5.5 | 49.2 |
|  | VANTAGE-Astro2D | **81.5** | 76.8 | 22.6 | 68.7 | <u>77.7</u> | <u>78.3</u> | 69.2 | **81.1** | 58.8 | 10.5 | 57.8 | **76.7** | 56.6 | <u>72.5</u> | 48.4 | 0.0 |
|  | VANTAGE-2DPointing | 72.9 | 75.6 | 74.0 | <u>76.8</u> | **85.6** | **74.8** | 68.6 | <u>68.7</u> | 43.4 | 64.9 | 55.0 | **63.0** | 53.1 | 59.7 | 31.7 | <u>60.3</u> |
|  | VANTAGE-DVC | 29.5 | 29.4 | <u>30.1</u> | 29.6 | **30.2** | <u>31.4</u> | 29.6 | **32.5** | 14.3 | 28.4 | 2.2 | <u>20.9</u> | 0.8 | **28.5** | 9.3 | 0.0 |
|  | VANTAGE-EventVerif | <u>71.3</u> | 60.0 | **73.6** | 55.2 | 67.5 | **68.9** | 59.4 | <u>64.1</u> | 40.6 | 58.9 | 58.0 | **64.8** | 44.7 | <u>55.3</u> | 27.6 | 41.6 |
|  | VANTAGE-SOT | <u>62.2</u> | 44.2 | 33.1 | 54.7 | **72.7** | **59.2** | 33.1 | <u>37.7</u> | 16.0 | 4.8 | 9.2 | 18.7 | **29.8** | <u>26.7</u> | 11.5 | 4.8 |
|  | VANTAGE-Temporal | **51.9** | 46.8 | <u>50.5</u> | 33.0 | 41.7 | **48.0** | 43.3 | <u>47.3</u> | 16.9 | 20.1 | 5.9 | **39.1** | 35.2 | <u>39.0</u> | 9.0 | 25.9 |
|  | VANTAGE-VQA | 69.5 | **71.3** | 70.3 | 67.0 | <u>71.2</u> | **69.0** | 66.4 | <u>68.0</u> | 51.5 | 65.4 | 67.5 | <u>64.4</u> | 63.9 | **64.7** | 46.2 | 62.9 |
|  | TARBench | **48.4** | 28.1 | <u>36.6</u> | 31.9 | 33.6 | **43.6** | 31.5 | 34.1 | 12.8 | <u>34.8</u> | 32.6 | <u>34.1</u> | 32.7 | 26.6 | 8.5 | **34.2** |
|  | **Smart Infra. Avg.** | **62.6** | 56.1 | 48.5 | 51.3 | <u>58.6</u> | **61.0** | 52.7 | <u>55.6</u> | 29.4 | 39.5 | 38.6 | **47.9** | 42.4 | <u>47.7</u> | 22.0 | 31.0 |
|  | LingoQA | **76.8** | 66.4 | 70.0 | 57.2 | <u>71.2</u> | <u>71.4</u> | 68.4 | **71.6** | 24.2 | 60.4 | 70.4 | <u>58.4</u> | **59.2** | 58.2 | 19.0 | 50.2 |
|  | AVSpecialCollision | **79.3** | 37.3 | <u>77.3</u> | 32.3 | 54.0 | **79.0** | 34.0 | <u>74.0</u> | 33.3 | 33.7 | 37.3 | <u>66.7</u> | 36.3 | **74.3** | 33.7 | 33.3 |
|  | AVSpecialStopBehavior | **81.6** | 18.4 | <u>69.4</u> | 20.4 | 16.3 | **77.5** | 36.7 | <u>59.2</u> | 20.4 | 36.7 | 42.9 | **53.1** | 32.6 | 34.7 | 20.4 | <u>36.7</u> |
|  | **Driving Avg.** | **79.3** | 40.7 | <u>72.2</u> | 36.6 | 47.2 | **76.0** | 46.4 | <u>68.3</u> | 26.0 | 43.6 | 50.2 | **59.4** | 42.7 | <u>55.7</u> | 24.4 | 40.1 |

Table 10: **Reasoner benchmark results** for Cosmos 3 variants and comparison models across general multimodal understanding, robotics, smart-infrastructure, and autonomous-driving benchmarks. Rows report individual benchmarks or group averages, and columns report model scores. Within each separated model block, best and second-best scores per row are shown in **bold** and <u>underlined</u>. $^\dagger$ denotes a closed model.

Cosmos 3 Reasoner is evaluated on a total of **48** benchmarks. The results are aggregated into four categories: general, robotics, smart infrastructure, and driving. Table 10 reports results for the Edge, Nano, and Super models and their comparisons to existing open-source and closed-source models. The numbers are evaluated using VLMEvalKit \[71\], which is integrated into our benchmark infrastructure.

**General.** We select 19 benchmarks, listed below, to assess the model’s general capabilities.

- *Broad visual question answering and multimodal understanding* is measured by MMBench_DEV \[172\], RealWorldQA \[314\], and AI2D \[133\], which test whether the model can interpret natural images, diagrams, and real-world scenes while answering diverse semantic and compositional questions.

- *Spatial, grounding, and quantitative reasoning.* is evaluated by CVBench \[273\], BlinkSpatial, BlinkDepth \[85\], RefCOCO \[336\], and CountBenchQA \[218\], covering 2D/3D spatial relations, depth perception, referring-expression localization, and object counting.

- *Text-rich visual understanding* is covered by DocVQA \[187\], InfoVQA \[188\], and OCRBench-v2 \[86\], which require reading and reasoning over documents, infographics, scene text, and structured visual layouts.

- *Video, physical, and causal reasoning* is assessed by MVBench \[155\], VideoPhy2 \[23\], MVPBench \[144\], and CausalVQA \[83\], testing temporal event understanding, physical plausibility, and cause–effect reasoning across frames.

- *Advanced reasoning, robustness, and instruction following* is measured by LogicVista \[316\], MMMU_Pro \[339\], HallusionBench \[107\], and IFBench \[229\], which probe visual logic, expert-level multimodal problem solving, hallucination resistance, and adherence to user instructions.

Together, these benchmarks provide a broad view of model’s general reasoning ability across perception, localization, text recognition, temporal understanding, and reliable instruction-conditioned response generation.

**Robotics.** We group 17 robotics and embodied reasoning benchmarks into several capability families.

- *Embodied commonsense and task reasoning* is measured by Embodied Reasoning, CommonSense in Cosmos Reason \[17\], ERQA \[93\], and Where2Place \[337\], which test whether the model can reason about object affordances, feasible actions, placement decisions, and physical commonsense in embodied environments.

- *Spatial grounding and scene geometry* is evaluated by RefSpatial \[355\], VSI-Bench \[327\], SparBench \[347\], and RoboSpatialHome\[262\], covering referring-expression grounding, metric and relational spatial understanding, indoor layout reasoning, free-space awareness, and robot-relevant localization.

- *Robotics-oriented perception and action understanding* is captured by RynnBrain \[60\] and ERQA \[93\], which probe manipulation-relevant perception, action feasibility, trajectory reasoning, and object-centric decision making over real robot episodes. And MMSIVideoBench \[166\] requires reasoning across multiple views or frames to infer object correspondences, spatial relations, temporal changes, and scene-level structure. We curate HealthSurgiBench, an in-house benchmark for operating-room understanding with 23 question types. It combines rule-based scoring for structured outputs such as counts, tools, roles, boxes, coordinates, time/distance estimates, ordered lists, scene graphs, and monitor text, with a local Qwen3-4B judge for six free-form answer types. The final score uses the applicable evaluator for each sample and then reports the unweighted mean across all samples.

Together, these benchmarks evaluate whether the model can move beyond static visual recognition toward embodied reasoning: understanding where objects are, how they relate, what actions are possible, and how spatial evidence evolves across views and time.

**Smart infrastructure.** We evaluate on **VANTAGE-Bench** \[206\] and **Traffic Anomaly Reasoning (TAR)** \[205\], covering warehouse logistics, transportation, and smart-infrastructure fixed-camera settings. VANTAGE-Bench measures semantic, spatial, temporal, and spatiotemporal understanding through event verification, VQA, referring, pointing, localization, temporal localization, dense captioning, and VLM-native single-object tracking, with $3{,}346$ assets and $35{,}027$ expert annotations, including synthetic anomaly footage. TAR, the AI City Challenge 2026 Track 3 suite, evaluates anomaly verification, temporal localization, scene description, causality, summarization, and out-of-domain generalization with heterogeneous QA, temporal IoU, and text-generation metrics.

**Driving.** We evaluate the driving capabilities with **LingoQA** \[186\] and two in-house benchmarks for safety-critical driving event classification. **AVSpecialCollisionBench** measures whether the model correctly classifies each video into one of three event categories: collision, near collision, or no collision. The benchmark contains 100 videos per category and the per-category accuracy is computed. Finally, the mean accuracy across the three categories is reported as the final score. **AVSpecialStopBehaviorBench** evaluates stop-sign behavior classification across five categories: full stop, rolling stop, no stop, not relevant, and false sign. This benchmark contains 10 videos per category, and its final score is the mean of the five per-category accuracies.

Cosmos 3 is competitive with open-source models on general benchmarks, while still trailing Gemini 3.1 Pro \[94\]. Compared with Cosmos-Reason2, Cosmos 3 shows stronger general capabilities, benefiting from the additional 20% pre-training data that increases data diversity. In the robotics, smart infrastructure, and driving domains, Cosmos 3 outperforms both open-source and closed-source models including RynnBrain \[60\], Mimo-Embodied \[119\], and Gemma-4 \[97\], with the exception of a small gap to Gemini 3.1 Pro in robotics. Overall, Cosmos 3 demonstrates strong domain-specific reasoning across robotics, smart infrastructure, and autonomous driving, supporting a broad range of Physical AI applications.

## 6.2 Generator Evaluation

The Generator component of Cosmos 3 is evaluated across a diverse set of tasks that collectively measure its ability to simulate and generate multimodal worlds for Physical AI. Unlike conventional generative models that focus on a single modality, Cosmos 3 jointly models images, videos, audio, and actions within a unified framework, enabling evaluation across image generation, video generation, audio-visual generation, transfer generation, forward and inverse dynamics, and robot policy learning. We further evaluate specialized post-trained variants, including Cosmos3-Super-Text2Image, Cosmos3-Super-Image2Video, and Cosmos3-Nano-Policy-DROID, to assess the effectiveness of downstream adaptation from a shared omnimodal foundation model. Our benchmark suite combines automated metrics, human evaluation, domain-specific Physical AI benchmarks, and real-world robotics evaluations, covering critical capabilities such as prompt following, physical plausibility, temporal consistency, audio-video synchronization, controllability, action prediction, and task completion.

### 6.2.1 Image Generation Evaluation

We evaluate Cosmos 3 image generation as single-frame visual generation, focusing on four complementary axes: broad semantic prompt following, exact scene-text rendering, human-preference alignment, and visual aesthetics. UniGenBench is the primary prompt-following metric because it exposes failures at the testpoint level. We enhance UniGenBench by adding a Physical-AI subset. CVTG isolates a frequent failure mode of image generators—misspelled, omitted, blurred, or duplicated scene text—through OCR-based GNED and PNED scores. HPSv3 and LAION aesthetic complement those targeted checks by measuring overall human preference and visual appeal, giving a more actionable view of T2I quality than any single aggregate score. For all benchmarks, we use Claude-Opus-4.7 as a prompt rewriter to convert evaluation text prompts into a structured format described in Sec. 6.3.1 and Sec. 6.3.2, ensuring they match the training prompt style preferred by the generator. The instructions template can be found in Appendix B.2. We generate and compare all models at 1024x1024 resolution. For open-source models, we follow the recommended hyper-parameters and negative prompts provided in their documentation. Qualitative examples can also be found in Fig. 17.

![](images/48efdeacbf9824941fff4348c5780a87fa760ebd3fa1b22d87fa9b51fba72120.webp)

Figure 17: **Example images generated by Cosmos3-Super-Text2Image.** Our model generates images that are both physically plausible and photorealistic, exhibiting coherent object geometry, consistent object environment interactions, etc. . All images are generated from single-shot upsampled JSON prompts using shift=3.0, guidance=4.0, and 50 diffusion steps, as also described in Table 23. These results highlight the model’s potential as an effective real-world image simulator for robotics, autonomous driving, and other scenarios where adherence to physical laws is essential.

**UniGenBench.** UniGenBench \[302\] is a unified semantic evaluation benchmark for text-to-image generation. It comprises 600 prompts spanning 5 main themes and 20 subthemes, each assessed across 10 primary and 27 sub-evaluation criteria using an MLLM-as-Judge framework. To better assess the capabilities of Cosmos 3 in Physical AI scenarios, we augment the benchmark with 570 additional prompts (UniGenBench-Phys) targeting photorealistic physical-world scenes. These prompts cover six physical-world sub-domains: (a) robotics and industrial, (b) physical signage and text, (c) autonomous driving, (d) construction sites, (e) fluid dynamics, and (f) medical/clinical. Gemini 3.1 Pro evaluates each generated image against each testpoint with binary pass/fail decisions; the primary score is mean testpoint accuracy, reported for the full 1,170-prompt (i.e. "All") with additional breakdowns over original and physics subsets (i.e. "Orig" and "Phys").

**CVTG.** CVTG \[70\] (Complex Visual Text Generation) evaluates a model’s ability to accurately render text in visually complex scenes. This capability is particularly important for real-world environments, where signage, labels, and instructional text must be legible and correctly spelled. Generated images are first processed by an OCR system to extract visible text regions, and the predicted strings are then matched to the target strings using Hungarian matching based on normalized edit distance (i.e. NED).

We evaluate on two prompt sets: (a) *CVTG-500L*, an English-focused subset of 500 prompts randomly sampled from CVTG-2K while preserving comparable coverage of the number of text regions. We further upsample each short prompt into a long, dense description to better reflect the requirements of modern world-model generation. (b) *CVTG-102ch*, a Chinese-focused set of 102 prompts designed to evaluate accurate Chinese character rendering. These prompts are drawn from both common and physically grounded domains, including public spaces, outdoor and scenic environments, digital displays, and other real-world settings.

**HPSv3.** HPSv3 \[183\] evaluates prompt-aware text-to-image quality with a learned human-preference reward model. It is built on HPDv3, a preference dataset spanning both synthetic and real images across a wide range of quality levels. HPSv3 adopts a VLM-based architecture trained with an uncertainty-aware ranking loss, producing a prompt-aware score that reflects human judgments of semantic alignment, realism, and aesthetic quality. We directly apply HPSv3 on Cosmos 3 results to obtain this complementary human-preference metric.

**Aesthetic V2.** Aesthetic V2 \[145\] measures prompt-independent visual appeal using the LAION aesthetic predictor. The predictor estimates how much people would like an image on a 1–10 scale, using a lightweight model trained on top of CLIP image embeddings. Unlike HPSv3, this score does not condition on the input prompt and therefore does not directly measure instruction following or semantic alignment. We use it as a standalone image-quality signal to capture general visual attractiveness and composition quality.

|  |  | **UniGenBench** | **CVTG-500L** | **CVTG-102ch** | **Image-Level Metrics** |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Type** | **All** ($\uparrow$) | **Orig** ($\uparrow$) | **Phys** ($\uparrow$) | **GNED** ($\uparrow$) | **PNED** ($\uparrow$) | **GNED** ($\uparrow$) | **PNED** ($\uparrow$) | **Aesv2** ($\uparrow$) | **HPSv3** ($\uparrow$) |
| **Cosmos3-Super-Text2Image** | Open-source | **91.36** | **93.34** | **89.54** | **80.88** | <u>89.08</u> | 32.02 | 41.22 | <u>5.91</u> | 11.60 |
| **Cosmos3-Super** | Open-source | 87.33 | 85.21 | 89.64 | 66.77 | 70.97 | 8.48 | 16.31 | 5.76 | 9.49 |
| **Cosmos3-Nano** | Open-source | 84.61 | 87.32 | 82.12 | 24.23 | 26.53 | 4.63 | 9.70 | 5.76 | 8.99 |
| Gemini 3 Pro Image | Closed-source | <u>90.69</u> | <u>92.81</u> | <u>89.74</u> | 59.24$^\dagger$ | 71.79$^\dagger$ | 46.00 | **76.40** | 5.70 | <u>11.78</u> |
| FLUX.2-dev | Open-source | 87.60 | 89.77 | 85.61 | 74.71 | 84.98 | 44.33 | 68.74 | 5.75 | 11.38 |
| Qwen-Image-2512 | Open-source | 84.25 | 87.32 | 81.44 | <u>79.68</u> | **90.86** | 46.33 | 71.26 | **5.92** | 11.03 |
| Hunyuan 3.0 | Open-source | 84.02 | 87.68 | 80.67 | 71.40 | 87.68 | <u>49.05</u> | 71.31 | 5.90 | **11.93** |
| Z-Image-Turbo | Open-source | 78.14 | 81.53 | 75.03 | 75.20 | 86.95 | **49.18** | <u>73.32</u> | 5.70 | 11.36 |

Table 11: **Text-to-Image benchmark results.** UniGenBench scores are fractions of evaluation criteria satisfied; “All (1170)” aggregates the original 600 prompts (Orig) and 570 Physical AI prompts (Phys). PNED and GNED are character-level accuracy metrics (higher is better); CVTG-102ch tests Chinese character rendering, CVTG-500L tests English long-prompt rendering. Aesthetic v2 and HPSv3 are higher-is-better image-level metrics.$^\dagger$

$^\dagger$ Gemini 3 Pro Image has a high probability of generating case-insensitive scene text (e.g., “Adventure” $\rightarrow$ “ADVENTURE”). When this error is ruled out, the CVTG-500L scores increase to GNED = 75.97 and PNED = 91.45.

![](images/380c72e4df9a1b95d7929d7af082ad0af8bd885f160a81ae3b66661040923c9e.webp)

Figure 18: **Cosmos3-Super-Text2Image is the #1 open-weight model on crowdsourced arena rankings.** **Cosmos3-Super-Text2Image** ranked #1 among open-weight models (#4 including proprietary models) on the Artificial Analysis Text to Image Leaderboard (Date: 2026-05-28).

**Artificial Analysis Text-to-Image Leaderboard.** To evaluate Cosmos 3 under real-world scenarios, we submitted our specialized T2I model, Cosmos3-Super-Text2Image, alongside an agentic harness, to the Artificial Analysis Text-to-Image leaderboard for crowdsourced public voting. The model ranked \#1 among all open-weight models and \#4 among all models (open $+$ closed). For more details on the submission, please see Appendix  B.7.

### 6.2.2 Video Generation Evaluation

We evaluate the video generation capabilities of Cosmos 3 through complementary automated and human benchmarks. Automated benchmarks offer scalable, reproducible comparisons and capture a broad range of quality and domain-specific signals, but their discriminative power diminishes as models improve (especially in domain-specific Physical-AI regimes, where such metrics are usually myopic to temporal and physics-based failures). Human evaluation addresses these gaps by catching long-tail physics, embodiment, and semantic failures that automated protocols systematically miss, while spreading scores across a meaningfully wider range so that small but real differences between state-of-the-art models remain detectable. We report results on three automated benchmarks—PAIBench-G, RBench, and Physics-IQ—followed by Cosmos HUE, a dedicated human evaluation protocol for Physical AI video generation, and Human World Bench (HWB), targeted human evaluation for realistic human motion from task-level instructions. For all benchmarks (automated or human-evaluation), we use Claude-Opus-4.6 as a prompt rewriter to convert text prompts into a structured format described in Sec. 6.3.1 and Sec. 6.3.2, ensuring they match the training prompt distribution.

**PAIBench-G.** PAIBench-G is the video generation track of the Physical AI Benchmark \[354\], comprising 1,044 image–text prompt pairs across six Physical AI domains: Human (299), Autonomous Vehicle (239), Common Sense (174), Robotics (107), Physics (107), and Industry (107). We adopt it for its broad domain coverage and balanced scoring: each model receives a Quality Score (aggregating metrics for frame consistency, motion smoothness, aesthetic quality, and video–text alignment) and a Domain Score (VLM-as-Judge binary verification of physical and semantic accuracy across domains). The overall score weights both equally: $\text{Overall} = 0.5 \times \text{Quality} + 0.5 \times \text{Domain}$. With a Pearson correlation of r=0.918 against human ELO rankings, PAIBench-G is well-suited for reliably measuring progress in early training phases, before models converge to the frontier where automated scores begin to saturate. For every prompt, we generate videos across 5 seeds and evaluate at 720p resolution, 16:9 aspect ratio for 189 frames. While PaiBench-G natively supports only Image-to-Video evaluation, we extend it to compute Text-to-Video scores as well[^2]. Table 12 reports both text-to-video and image-to-video PAIBench-G results using Qwen2.5-VL-72B-Instruct as the VLM judge; Cosmos3-Super achieves state-of-the-art overall score on both tracks, emerging as the best open-source model, outperforming strong closed-source models such as Veo-3.1.

|  |  | **PAIBench-G Text2Video ($\uparrow$)** | **PAIBench-G Image2Video ($\uparrow$)** | **RBench Image2Video ($\uparrow$)** |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Type** | **Overall** | **Domain** | **Quality** | **Overall** | **Domain** | **Quality** | **Score** |
| **Cosmos3-Super** | Open-source | **80.0** | **86.8** | <u>73.1</u> | **82.8** | <u>87.3</u> | **78.2** | 58.1% |
| **Cosmos3-Nano** | Open-source | <u>79.4</u> | <u>85.8</u> | 73.0 | <u>82.7</u> | 87.2 | <u>78.1</u> | <u>58.4</u>% |
| Wan2.2-A14B | Open-source | 78.0 | 83.2 | 72.8 | 81.3 | 85.3 | 77.3 | 50.7% |
| HunyuanVideo-1.5 | Open-source | 76.5 | 80.9 | 72.0 | 81.7 | 85.9 | 77.6 | 46.0% |
| Cosmos-Predict2.5-2B | Open-source | 76.5 | 79.9 | **73.2** | 81.2 | 84.6 | 77.9 | 46.4% |
| Cosmos-Predict2.5-14B | Open-source | 76.4 | 79.5 | **73.2** | 81.1 | 84.0 | <u>78.1</u> | — |
| Wan2.1-14B | Open-source | 76.4 | 80.1 | 72.7 | 80.2 | 83.6 | 76.8 | — |
| Wan2.2-5B | Open-source | 76.3 | 79.6 | 73.0 | 81.0 | 84.6 | 77.4 | — |
| Veo-3.1 | Closed-source | 79.1 | 85.2 | 72.9 | 82.6 | **87.6** | 77.6 | 56.3% |
| Seedance-1.5-Pro | Closed-source | 76.9 | 82.1 | 71.6 | 80.8 | 84.7 | 76.9 | <u>58.4</u>% |
| Wan 2.6 | Closed-source | 78.6 | 85.2 | 72.0 | 81.9 | 85.9 | 77.8 | **60.7%** |

Table 12: **PAIBench-G and RBench results, across Text-to-Video and Image-to-Video settings.** PAIBench-G evaluates visual quality and domain-specific accuracy across six Physical AI domains while RBench evaluates task correctness and physical plausibility in embodied robotics scenarios. **Cosmos3-Super** achieves the highest overall scores on both PAIBench-G T2V and I2V among open-source models, while **Cosmos3-Nano** leads on RBench. **Bold** indicates the winner in the column and <u>underline</u> indicates the second best.

**RBench.** RBench \[65\] evaluates video generation in embodied task scenarios, emphasizing task correctness and physical plausibility in robot–object interactions over purely perceptual realism. While PAIBench-G covers Physical AI domains broadly, RBench delves deeper into robotics as a critical Physical AI use case, stress-testing models on generating physically coherent manipulation sequences across diverse robot morphologies. The benchmark comprises 650 image–text evaluation cases from two complementary splits: 250 task-oriented pairs spanning five categories (Common Manipulation, Long-horizon Planning, Multi-entity Collaboration, Spatial Relationship, and Visual Reasoning) and 400 embodiment-specific pairs covering four robot morphologies (Dual-arm, Humanoid, Single-arm, and Quadruped). Prompts are sourced from RoVid-X \[65\], a curated corpus of 4M robotics clips spanning over 1,300 skills. Each video is scored on Task Completion (TC, averaging physical-semantic plausibility and task-adherence consistency) and Visual Quality (VQ, a penalized combination of robot–subject stability and motion smoothness), and the final score is the mean of both across all 650 cases. With a Spearman correlation of $\rho = 0.96$ with human judgments across 25 evaluated models, RBench provides a reliable signal for embodied generation quality. For every prompt, we generate videos with a single seed and evaluate at 720p resolution, 16:9 aspect ratio for 121 frames. Table 12 reports Cosmos 3 image-to-video results on RBench – Cosmos 3 emerges as the best open-source model.

As shown in Table 12, Cosmos3-Super achieves the highest overall PAIBench-G scores on both T2V and I2V across all models, including closed-source, while Cosmos3-Nano matches the second best result on RBench. Both Cosmos 3 variants also significantly outperform their Cosmos-Predict2.5 predecessors, reflecting the gains from the omnimodal architecture. While both benchmarks incorporate physical plausibility into their scoring, they do not probe it in depth. We therefore turn to Physics-IQ for a targeted evaluation of physics adherence.

**Physics-IQ.** Physics-IQ \[195\] evaluates whether video generation models capture physical principles by conditioning on a real-world starting context and scoring how closely the generated continuation matches an actual physical outcome. Unlike PAIBench-G and RBench, which incorporate physical plausibility as one scoring component among many, Physics-IQ isolates it as the sole evaluation axis, measuring whether generated motion matches ground-truth physical outcomes along precise spatial and temporal dimensions. Physics-IQ covers five physics categories—solid mechanics, fluid dynamics, optics, thermodynamics, and magnetism—across 396 real-world scenes captured from three fixed viewpoints, with paired textual descriptions for text-conditioned models. Two evaluation modes are supported. In *image-to-video* (I2V), the model is conditioned on a single *switch frame* plus an optional text prompt and predicts the subsequent motion. In *video-to-video* (V2V) continuation, the model is conditioned on a 3 s conditioning video plus an optional text prompt and predicts the next 5 s of motion. Generated videos are compared against ground-truth physical continuations along four complementary axes (spatial overlap, temporal alignment, magnitude-weighted spatial agreement, and pixel-level error), normalized by a real-vs-real upper bound into a single 0–100 score directly comparable across models and conditioning modes.

0.48

| **Model**                  | **Mode**             | **Score ($\uparrow$)** |
|:---------------------------|:---------------------|:----------------------:|
| **Cosmos3-Super**          | I2V + WMReward (BoN) |        **48.9**        |
| **Cosmos3-Nano**           | I2V + WMReward (BoN) |          43.8          |
| Sora2 (Closed-sourced)     | I2V + WMReward (BoN) |      <u>46.4</u>       |
| Wan2.2-A14B (Open-sourced) | I2V + WMReward (BoN) |          44.4          |
| **Cosmos3-Super**          | I2V                  |        **43.8**        |
| **Cosmos3-Nano**           | I2V                  |          40.2          |
| Sora2 (Closed-sourced)     | I2V                  |      <u>42.3</u>       |
| Wan2.2-A14B (Open-sourced) | I2V                  |          38.3          |

0.48

| **Model**                  | **Mode**             | **Score ($\uparrow$)** |
|:---------------------------|:---------------------|:----------------------:|
| **Cosmos3-Super**          | V2V + WMReward (BoN) |        **63.4**        |
| **Cosmos3-Nano**           | V2V + WMReward (BoN) |          57.7          |
| Magi-1 (Open-sourced)      | V2V + WMReward (BoN) |      <u>62.6</u>       |
| **Cosmos3-Super**          | V2V                  |        **59.7**        |
| **Cosmos3-Nano**           | V2V                  |          50.2          |
| Magi-1 (Open-sourced)      | V2V                  |      <u>56.0</u>       |
| Video-GPT (Open-sourced)   | V2V                  |          35.0          |
| VideoPoet (Closed-sourced) | V2V                  |          29.5          |

Table 13: **Physics-IQ benchmark results, separated by conditioning modes**. WMReward (BoN) denotes best-of-$N$ reranking with a WMReward \[338\]. Higher Physics-IQ score is better. **Cosmos3-Super** achieved state-of-the-art results for both I2V and V2V, with and without using the WMReward+BoN. **Bold** indicates best in the column group and <u>underline</u> indicates the second best.

We evaluate Cosmos3-Super in both I2V and V2V modes in Table 13 alongside leading open-source and commercial baselines in both modes. For V2V, we use the full 3 s conditioning video as input. We also use a prompt upsampler, following a similar iterative-refinement strategy to PhyT2V \[323\], to generate text prompts from the switching frame in the I2V setting and from the 3 s conditioning video in the V2V setting. Following the public Physics-IQ leaderboard and the WMReward inference-time alignment protocol \[338\], we additionally run WMReward + best-of-$N$ (BoN) scores for Cosmos3-Super in both I2V and V2V. From Table 13, we find that Cosmos3-Super achieves state-of-the-art in I2V: its direct score of $43.8$ exceeds the direct I2V baselines, and WMReward+BoN further improves the score to $48.9$, above the strongest listed I2V baseline with WMReward+BoN. In V2V, Cosmos3-Super also achieves the state-of-the-art, reaching $59.7$ directly and $63.4$ with WMReward + BoN, above the strongest listed V2V baseline with WMReward+BoN.

While automated evaluation metrics are valuable for measuring quality, prompt alignment, and physical plausibility, even the strongest VLM-based metrics miss certain artifacts and failure cases. Human evaluation complements automated metrics on two fronts: coverage of long-tail failures that automated protocols systematically miss, and discriminability across a wider scoring range. For instance, on the same prompt set, the evaluated T2V generators span $\sim$10 points on human evaluation versus $\sim$4 points on the comparable automated PAIBench-G overall score (see Appendix F). We therefore complement our automated results with two human evaluation protocols: Cosmos HUE, which targets broad Physical AI video generation, and Human World Bench (HWB), which focuses specifically on realistic human motion under task-level instructions.

**Cosmos HUE.** Cosmos HUE (HUman Evaluation) is a human scoring protocol grounded in the same PAIBench-G prompt set (Sec. 6.2.2). HUE departs from prior human-eval protocols in two ways. First, it replaces subjective Likert-scale grading with *atomic binary* verification: each video is decomposed into a set of single-fact *Yes / No / Unclear* questions phrased so that “Yes” always denotes the desirable outcome, shifting the annotator’s task from holistic judgment to objective fact-verification. Each (video, question) pair is independently rated by two annotators, with disagreements escalated to a quality-control reviewer. Second, the per-prompt question set is *automatically generated by a three-layer VLM pipeline*: a Domain Strategist classifies the prompt into one of seven Physical AI domains, a Scene Parser produces a structured scene manifest from the prompt (T2V) or from sampled frames of the paired ground-truth reference video (I2V), and an Auditor emits the final atomic questions. This ensures that questions track the actual prompt and reference scene rather than a static rubric. All three layers run on GPT 5.2. The VLM-generated question set is then supplemented by a human review pass in which reviewers inspect generated videos from top-ranked models and propose additional questions targeting failure modes the automated pipeline does not yet cover; the proposed questions are folded back into the question bank. The evaluation set consists of 100 fixed prompts sampled from PAIBench-G preserving its native domain distribution, with each model producing 5 random-seed generations per prompt for 500 videos per model; the per-prompt question set (up to 20 binary questions) is applied to all 5 generated videos. Each question is classified into one of four dimensions: “Semantic Alignment”, “Physical Laws”, “Geometric Reasoning”, and “Visual Integrity”. Per-dimension and per domain T2V and I2V leaderboards, the formal scoring scheme, and reliability estimates are detailed in Appendix F.

|  |  | **Cosmos HUE** | **Human World Bench** |  |
|:---|:---|:--:|:--:|:--:|
| **Model** | **Type** | **Text-to-Video ($\uparrow$)** | **Image-to-Video ($\uparrow$)** | **Image-to-Video ($\uparrow$)** |
| *Ground Truth* | — | 93.6 | 94.4 | — |
| **Cosmos3-Super** | Open-sourced | 89.3 | <u>89.6</u> | **71.9** |
| **Cosmos3-Nano** | Open-sourced | 87.6 | 88.6 | 66.9 |
| Wan2.2-A14B | Open-sourced | 88.2 | 88.4 | 60.7 |
| HunyuanVideo-1.5 | Open-sourced | 86.5 | 85.6 | 54.7 |
| Wan2.1-14B | Open-sourced | 84.0 | 83.9 | 33.1 |
| Wan2.2-5B | Open-sourced | 80.8 | 80.4 | 25.4 |
| Cosmos-Predict2.5-14B | Open-sourced | 82.1 | 83.0 | 38.7 |
| Cosmos-Predict2.5-2B | Open-sourced | 81.8 | 82.6 | 32.8 |
| Veo-3.1 | Closed-sourced | **91.3** | **89.7** | <u>67.8</u> |
| Seedance-1.5-Pro | Closed-sourced | <u>90.0</u> | 87.6 | — |

Table 14: **Human evaluation results on Cosmos HUE and Human World Bench (HWB).** Cosmos HUE evaluates broad Physical AI video generation quality via atomic binary verification across four dimensions; HWB evaluates realistic human motion under task-level instructions via instruction-following and physics pass rates. *Ground Truth* scores real videos paired with the same prompts and serves as an upper reference for Cosmos-HUE. **Cosmos3-Super** achieves the highest HUE T2V score and the highest HWB score among open-source models. Full per-dimension HUE leaderboards in Appendix F. **Bold** indicates the best in the column; <u>underline</u> indicates the second best.

**Human World Bench (HWB).** While Cosmos HUE evaluates broad Physical AI video generation, Human World Bench (HWB) focuses on a more targeted and challenging setting: egocentric image-to-video generation for human manipulation tasks under task-level instructions. The benchmark videos in HWB are sourced from EgoVerse \[227\] and comprise 180 samples. HWB uses an absolute failure-mode protocol: annotators judge each generated video independently for instruction following and physical plausibility. We report two top-level pass rates. *Instruction following* measures whether the video depicts the requested actions and objects. *Physical plausibility* measures temporal coherence and physical plausibility, including object dynamics, contact, and hand anatomy. The HWB score is the average of the instruction-following and physics pass rates.

Table 14 reports Cosmos-HUE scores on both T2V and I2V, alongside Human World Bench (HWB) results. On HUE T2V, Cosmos3-Super is the best open-source model at 89.3, behind the closed-source Veo-3.1 (91.3) and Seedance-1.5-Pro (90.0). On HUE I2V, Cosmos3-Super is again the best open-source model and is essentially tied with the leading closed-source generator, trailing Veo-3.1 by only 0.1 points (89.6 vs. 89.7). Cosmos3-Nano is also competitive, finishing second among open-source models on I2V (88.5) and third on T2V(87.6).

On HWB, Cosmos3-Super achieves 71.9, the state-of-the-art score among all evaluated models in Table 14, outperforming the strongest listed closed-source baseline, Veo-3.1 (67.8), by 4.1 points and the strongest non-Cosmos open-source baseline, Wan2.2-A14B (60.7), by 11.2 points. Cosmos3-Nano also performs strongly at 66.9, ranking second among open-source models and outperforming every non-Cosmos open-source baseline. Together, the two Cosmos 3 variants take the top two open-source positions on HWB, demonstrating strong egocentric human-motion generation across both model scales.

![](images/951cb5297900def57fb6df4046f53caab0cfa77eb45d937c97a1ae7b081439e0.webp)

Figure 19: **Cosmos3-Super-Image2Video is the best open-weight model on crowdsourced arena rankings.** **Cosmos3-Super-Image2Video** ranked #1 among open-weight models (#22 including proprietary models) on the Artificial Analysis Image to Video Leaderboard (No Audio) (Date: 2026-05-28).

**Artificial Analysis Image-to-Video Leaderboard.** To evaluate Cosmos 3 under real-world scenarios, we submitted our specialized I2V model, Cosmos3-Super-Image2Video, to the Artificial Analysis Image-to-Video leaderboard (No Audio) for crowdsourced public voting. The model ranked the top among all open-weight models, and achieved the \#22 position globally including proprietary models. In particular, the model is on par with proprietary offerings such as Veo 3.1 \[283\] and Wan 2.5 \[293\], demonstrating its exceptional temporal dynamics and visual fidelity.

### 6.2.3 Audio Generation Evaluation

Text-to-audiovisual generation must satisfy two requirements that are not captured by video-only benchmarks. The generated audio should contain the sound events requested by the prompt, and those events should be attributable to the correct visual sources with plausible timing. We therefore evaluate audio generation with Cosmos-SoundBench, a targeted benchmark for audio-visual prompt following and synchronization. The metric separates semantic audio-visual correctness from prompt-blind audio fidelity. A sample can contain the right sound at the right moment but still suffer from audio artifacts, or it can be acoustically clean while missing the requested event.

**Cosmos-SoundBench.** Cosmos-SoundBench contains 144 evaluation prompts drawn from FoleyBench \[82\]. The prompts cover non-speech sound categories such as ambient scenes, impacts, object interactions, tools, vehicles, water, and other environmental effects. We focus on non-speech audio because these signals are especially important for Physical AI. Contact sounds reveal material and collision properties, tool sounds indicate ongoing actions, and ambient cues provide scene context that may be only partially visible.

**Audiovisual quality metric (AVQ).** We evaluate each generated sample with a structured MLLM-as-judge protocol. The judge sees the prompt, video, and audio only in the stages where that information is needed, keeping each judge stage focused on the intended evidence rather than unrelated cross-modal cues.

1.  *Prompt checklist construction.* Before inspecting any generated media, an ensemble of Claude Opus 4.7, Gemini 3.1 Pro, and GPT 5.5 extracts the required foreground sounds, ambient audio conditions, and prompt-critical visual evidence. We use majority voting to fix the checklist used by downstream scoring.

2.  *Prompt-blind visual observation.* Gemini 3.1 Pro Preview describes visible entities, actions, scene context, and plausible sound sources without seeing the prompt. These observations provide evidence for source attribution and temporal alignment, rather than a standalone visual-quality score.

3.  *Semantic audiovisual scoring.* The judge evaluates whether the requested sounds are present, source-specific, dynamically appropriate, and aligned with visible or plausible actions. These checks are mapped to semantic audio correctness (**SA**), audiovisual alignment (**AVAlign**), and prompt-critical visual support (**VisualSupport**), combined as: $$\mathrm{SAV}=0.60\,\mathrm{SA}+0.30\,\mathrm{AVAlign}+0.10\,\mathrm{VisualSupport}.$$ We run this stage three times and average the scores to account for judge variability.

We additionally measure audiobox-aesthetics Production Quality (PQ) as a proxy for perceptual audio quality, as it tries to quantify sample-level clarity & fidelity, dynamics, frequency bandwidth and spatialization \[272\]

The final audiovisual quality score is: $$\mathrm{AVQ}=0.5\,\mathrm{SAV}+0.5\,\mathrm{AQ}.$$ For each model, we evaluate five random-seed generations per prompt. For Cosmos 3 models, we use Claude Opus 4.6 to rewrite SoundBench prompts into the structured generation format described in Sec. 6.3.1 and Sec. 6.3.2, matching the prompt distribution used by the generator.

|  |  | **SoundBench Audiovisual Quality ($\uparrow$)** |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Type** | **AVQ** | **SAV** | **SA** | **AVAlign** | **Visual Sup.** | **PQ** |
| **Cosmos3-Super** | Open-sourced | 7.31 | <u>8.34</u> | <u>8.30</u> | <u>8.14</u> | **9.18** | 6.28 |
| **Cosmos3-Nano** | Open-sourced | 7.34 | **8.35** | **8.33** | **8.16** | <u>9.10</u> | 6.32 |
| LTX-2.3 | Open-sourced | 7.10 | 7.80 | 7.86 | 7.58 | 8.12 | 6.39 |
| Seedance-1.5-Pro | Closed-sourced | **7.64** | 8.21 | 8.22 | 8.06 | 8.61 | **7.06** |
| Veo-3.1 | Closed-sourced | <u>7.45</u> | 8.21 | 8.21 | 8.01 | 8.85 | 6.68 |
| LTX-2.3 Pro | Closed-sourced | 7.32 | 7.93 | 7.96 | 7.74 | 8.35 | <u>6.70</u> |
| Wan2.6 | Closed-sourced | 7.23 | 7.90 | 7.99 | 7.54 | 8.45 | 6.55 |
| Sora 2 | Closed-sourced | 6.90 | 7.94 | 7.97 | 7.70 | 8.49 | 5.85 |

Table 15: **Cosmos-SoundBench Audiovisual Quality.** We report the overall Audiovisual Quality (AVQ), Semantic Audiovisual quality (SAV), its sub-scores defined in Sec. 6.2.3, and audiobox-aesthetics Production Quality (PQ). **Bold** marks the best score in each column and <u>underline</u> marks the second best. Seedance-1.5-Pro achieves the highest AVQ through stronger PQ, while Cosmos 3 achieves the strongest semantic audio-visual grounding and alignment.

![](images/e525a8b38e4f1786d91f9b319cfd830fff00dd2a115c06d50b2e6a37858c3fbf.webp)

Figure 20: **Audio-video event alignment.** Selected frames from a **Cosmos3-Nano** generation are paired with the spectrogram of the generated audio. Colored frames denote hammer-strike moments, and their temporal markers coincide with sharp spectral transients. The gray frame shows a non-contact moment between strikes, where no comparable acoustic transient is observed. This contrast provides qualitative evidence that the acoustic transients are aligned with visual impact moments rather than intervening motion.

Table 15 shows that the strongest closed-source systems retain an advantage in overall AVQ, primarily through higher perceptual audio quality. Seedance-1.5-Pro achieves the best AVQ ($7.64$) and PQ ($7.06$), followed by Veo-3.1 ($7.45$ AVQ, $6.68$ AQ). In contrast, Cosmos 3 is strongest on the semantic and alignment components that measure whether the sound matches the visual event. Cosmos3-Nano obtains the best SAV, SA, and AVAlign scores, while Cosmos3-Super achieves the best visual-support score. This pattern suggests that Cosmos 3 mid-training is effective at grounding sound events in the generated video, with remaining headroom concentrated in low-level audio fidelity. Fig. 20 demonstrates an example of strong temporal alignment between visual and acoustic events in Cosmos3-Nano generations.

### 6.2.4 Transfer Generation Evaluation

**Two-weight classifier-free guidance.** Video transfer is conditioned on both a structured text prompt and a control video, and the optimal balance between caption fidelity and structural adherence varies across modalities. To control these two factors independently, we use a two-weight classifier-free guidance scheme with separate weights, one for the control video and one for the text prompt.

At each denoising step, we evaluate the denoiser three times—with both conditions, with the prompt only (dropping the control video), and with the control video kept but the prompt replaced by a fixed negative caption. We then combine the predictions so that the control weight extrapolates from the prompt-only prediction toward the fully conditional one (strengthening structural control), while the text weight extrapolates away from the negative-prompt prediction (strengthening caption fidelity). Exposing the two weights as separate knobs lets us tune each modality to its own quality–fidelity sweet spot, and we find this factored guidance to be more effective than the standard single-guidance formulation.

**General video transfer.** We evaluate video transfer on PAIBench-C \[56\], a control-conditioned video-to-video benchmark covering four spatial control modalities: blur, edge, segmentation, and depth. The benchmark contains $600$ clips spanning three Physical AI domains: $200$ robotic-arm manipulation clips from AgiBot World \[37\], $200$ driving clips from OpenDV \[326\], and $200$ egocentric everyday-life clips from Ego-Exo-4D \[106\].

For each example, the model receives a text prompt and a control video and must generate a photorealistic video that follows the control while preserving the prompted scene semantics. We report the single-control setting (exactly one modality per example) so each modality’s contribution can be measured in isolation. Quality is assessed by re-extracting the relevant control signal from the generated and reference videos and comparing them in the corresponding space (blur SSIM after bilateral filtering, Canny edge F1, scale-invariant RMSE on estimated depth, mIoU on open-vocabulary segmentation masks), plus DOVER \[67\] as a content-agnostic measure of perceptual realism.

We compare Cosmos 3 against the Cosmos-Transfer2.5 baseline, which handles different modalities with a dedicated ControlNet \[4\] branch per modality. Note that Cosmos 3 is instead a unified model that consumes the control video alongside the text prompt in its input sequence, natively supporting any combination of modalities without per-modality ControlNet adapters.

Table 16 shows that, despite the collapse of four dedicated ControlNet branches into a single unified backbone, Cosmos 3 matches or surpasses Cosmos-Transfer2.5 in every modality through one of its two variants: Cosmos3-Nano leads on perceptual quality (DOVER) and segmentation, while Cosmos3-Super takes the geometrically demanding edge and depth tasks. All three models are effectively on par on blur SSIM, which is already saturated near the metric’s upper bound. These results indicate that per-modality ControlNet adapters are not a prerequisite for strong control fidelity—a single unified backbone natively supports all four spatial controls and beats the dedicated-adapter baseline at one of its two scales on every metric.

| **Model** | **DOVER** $\uparrow$ | **Seg. mIoU** $\uparrow$ | **Blur SSIM** $\uparrow$ | **Edge F1** $\uparrow$ | **Depth si-RMSE** $\downarrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|
| **Cosmos3-Super** | 10.14 | 0.71 | **0.91** | **0.50** | **0.58** |
| **Cosmos3-Nano** | **10.39** | **0.72** | **0.91** | 0.49 | 0.62 |
| Cosmos-Transfer2.5 | 9.49 | 0.68 | 0.90 | 0.45 | 0.68 |

Table 16: **PAIBench-C single-control results.** Each generation is conditioned on one of four control modalities (depth, segmentation, blur, or edge) and scored by the corresponding ground-truth-based metric: **Depth si-RMSE**, the scale-invariant root-mean-squared error between predicted and reference depth; **Seg. mIoU**, the mean intersection-over-union between predicted and reference segmentation masks; **Blur SSIM**, the structural similarity between predicted and reference blur maps; and **Edge F1**, the F1 score between predicted and reference edge maps. **DOVER** is a no-reference perceptual video-quality score, averaged across the four per-modality generations. Depth si-RMSE: lower is better; DOVER, Seg. mIoU, Blur SSIM, and Edge F1: higher is better. **Bold** indicates the best result per column.

![](images/e20c6a02f568fbec0f589b53175d79c661eed3a9bffdca840f14626bc5fed6f9.webp)

Figure 21: **Driving scene Video Transfer results.** **Cosmos3-Nano** generates frames (bottom) from the corresponding 720p control video (top). The control video encodes HD map elements—lanes, road markings, poles, and traffic lights (with or without state)—which together represent complex road topologies (including overpasses), as well as actors represented as cuboids. Each cuboid is color-coded by a coarse class ontology (e.g. , truck, vehicle, pedestrian) and shaded to differentiate front from back.

**Autonomous driving.** PAIBench-C is complemented by an AV-specific benchmark of $486$ single-view driving clips \[55\] for world-scenario-map-conditioned video transfer, called AVBench-C. The control input is a camera-view rendering of the driving scene that combines static map structure (lane lines, road boundaries, traffic signals, and traffic signs) with all scene objects (vehicles, pedestrians, and other agents), both stationary and moving. Given this rendered scenario together with a text prompt, the model must produce a photorealistic driving video that is consistent with both inputs. We evaluate the results with both automatic and human evaluations:

- *AVBench-C automatic evaluation.* We evaluate each generation with three ground-truth-based automatic checkers. The *egomotion* checker uses visual odometry to compute trajectory drift per meter travelled. The *object-correspondence* checker matches scene entities to the control input, comparing dynamic actors against rendered trajectories and static structure against the projected map. The *environment* checker uses a VLM judge to score prompt-level driving conditions, including weather, time of day, region, and road-surface state.

- *AVBench-C human evaluation.* Trained annotators rate each generated video on a 1–3 scale along two axes. The *video quality* axis measures overall realism, with 3 indicating realistic textures and temporally consistent agent behavior, 2 indicating mild deformities or brief temporal stutter, and 1 indicating clearly unrealistic dynamics or low-quality textures. The *lane line* axis measures fidelity to the world-scenario map: annotators view the generation alongside a reference overlay of the expected road layout and assign 3 if lanes, crossings, and entities are mostly in the correct locations, 2 if a few lanes are missing but most entities are correctly placed, and 1 if most lanes or crossings are missing or entities are misplaced.

|  | **Automatic evaluation** | **Human evaluation** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | **Ego drift** $\downarrow$ | **Dyn. Obj.** $\uparrow$ | **Static Obj.** $\uparrow$ | **Environment** $\uparrow$ | **Video quality** $\uparrow$ | **Lane line** $\uparrow$ |
| **Cosmos3-Super** | **0.003** | 0.64 | 0.41 | **0.90** | **2.86** | 2.45 |
| **Cosmos3-Nano** | **0.003** | **0.67** | 0.41 | **0.90** | 2.82 | **2.50** |
| Cosmos-Transfer2.5-AV-Singleview | 0.008 | 0.62 | **0.42** | **0.90** | 2.59 | 2.47 |

Table 17: **AVBench-C evaluation scores**. We report both automatic and human evaluation results. *Auto scores* are computed by three ground-truth-based checkers: **Ego drift** (lower is better), the visual-odometry trajectory drift; **Dyn. Obj.** and **Static Obj.** (higher is better), how closely scene entities match the control input; and **Environment** (higher is better), a VLM-judge score for prompt-level driving conditions. *Human scores* are 1–3 ratings from trained annotators along two axes: **Video quality**, which measures overall realism (textures, agent behavior, and temporal consistency), and **Lane line**, which measures fidelity to the world-scenario map (correct placement of lanes, crossings, and entities). Higher is better for both human metrics. **Bold** indicates the best result per column.

Table 17 shows that Cosmos 3 matches or surpasses Cosmos-Transfer2.5 on every driving-scene metric through one of its two variants. On the automatic side, ego-trajectory drift is uniformly small across all three models, and Cosmos3-Nano further leads on dynamic-object correspondence, while static structure and environment consistency are effectively on par and already saturated near the metric’s upper bound. Human evaluation reinforces this picture: Cosmos3-Super and Cosmos3-Nano deliver markedly higher video quality ($2.86$ and $2.82$ vs. $2.59$), while lane-line fidelity is comparable across all three models (within $\pm 0.05$). Taken together, these results indicate that Cosmos 3 preserves geometric and structural fidelity while delivering visibly higher-quality driving-scene generations, beating the baseline at one of its two scales on every metric. Fig. 21 shows a qualitative example of a driving-scene video generated by Cosmos3-Nano from its corresponding control input.

### 6.2.5 Action Generation Evaluation

We evaluate whether action mid-training endows Cosmos 3 with a reusable world-action prior across domains and inference modes. The central question is whether unified action mid-training accelerates adaptation to a domain-specific action interface, and whether a short post-training stage can turn the shared base model into a specialized model that is competitive with or stronger than state-of-the-art domain baselines. Table 18 reports results on camera motion, autonomous driving, robotics, and egocentric motion domains, covering forward- and inverse-dynamics settings. Table 19 reports results on robot policy settings, evaluating Cosmos 3’s ability to complete language-specified tasks.

**Setup.** We compare two initialization protocols for each downstream domain. The first, pre-training initialization (*PT-init*), starts from the Cosmos 3 pre-trained checkpoint, which has not been trained on action-domain data. The second, mid-training initialization (*MT-init*), starts from our mid-trained checkpoint, which has seen action data spanning multiple domains and prediction modes, including forward dynamics (FD), inverse dynamics (ID), and policy. For each comparison, we use the same training recipe and keep the model size, data, and compute budget fixed. We report results for both Cosmos3-Nano and Cosmos3-Super.

**Metrics.** We report metrics for each action interface. For autonomous-vehicle inverse dynamics, relative rotation error (RRE) and relative translation error (RTE) measure frame-to-frame pose accuracy, while absolute trajectory error (ATE) measures global trajectory consistency. We also use these metrics to measure camera-following accuracy in camera-motion forward dynamics, comparing the ground-truth camera poses with the estimated camera trajectories from generated videos. For robotics and egocentric forward dynamics, PSNR measures the reconstruction quality of action-conditioned future observations. Although a plausible generative rollout need not be pixel-identical to the single recorded ground-truth future, we find that PSNR is as a useful proxy for temporal alignment, motion consistency, and reconstruction fidelity under a relatively short temporal horizon. For robotics policy, success rate measures the percentage of evaluation tasks completed successfully.

|  | **Autonomous Vehicle (ID)** | **Camera Motion (FD)** | **Egocentric Motion (FD)** | **Robotics (FD)** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | RRE ($^\circ$, $\downarrow$) | RTE (m, $\downarrow$) | ATE (m, $\downarrow$) | RRE ($^\circ$, $\downarrow$) | RTE (m, $\downarrow$) | ATE (m, $\downarrow$) | PSNR ($\uparrow$) | PSNR ($\uparrow$) |
| **Cosmos3-Super** (*MT-init*) | <u>0.232</u> | **0.014** | **0.90** | **0.142** | **0.026** | **0.99** | **16.19** | **26.04** |
| **Cosmos3-Nano** (*MT-init*) | **0.211** | **0.014** | <u>0.98</u> | <u>0.147</u> | <u>0.029</u> | <u>1.24</u> | <u>16.12</u> | <u>25.52</u> |
| **Cosmos3-Super** (*PT-init*) | 0.284 | 0.018 | 1.32 | 0.293 | 0.036 | 1.82 | 15.34 | 22.69 |
| **Cosmos3-Nano** (*PT-init*) | 0.249 | <u>0.017</u> | 1.20 | 0.172 | 0.034 | 1.61 | 15.22 | 23.24 |
| Lingbot-World | – | – | – | 0.299 | 0.057 | 2.88 | – | – |
| HY-World1.5 | – | – | – | 0.377 | 0.042 | 1.39 | – | – |
| VGGT | 0.596 | 0.768 | 23.46 | – | – | – | – | – |
| DepthAnything3 | 0.312 | 0.354 | 9.29 | – | – | – | – | – |
| LOME | – | – | – | – | – | – | 9.36 | – |
| Ctrl-World | – | – | – | – | – | – | – | 22.99 |

Table 18: **Post-training comparisons for forward and inverse dynamics across domains.** FD denotes forward dynamics and ID denotes inverse dynamics. *PT-init* initializes from the generic Cosmos 3 pre-trained checkpoint, while *MT-init* initializes from the mid-trained checkpoint. Domain-specific baselines are reported only for their corresponding application, while Cosmos 3 variants are compared across all evaluated action settings. **Bold** indicates the best in the column and <u>underline</u> indicates the second best.

**Autonomous vehicle (ID).** We evaluate the inverse-dynamics capabilities of Cosmos 3 using an in-house driving dataset, which consists of 6-second video clips with accurate ego-vehicle trajectories at 10 FPS. Under this setup, the model directly predicts the ego-trajectory from video inputs. We compare our approach against two state-of-the-art general-domain baselines: VGGT \[303\] and DepthAnything3 \[165\]. As reported in Table 18, both Cosmos3-Nano and Cosmos3-Super initialized with *PT-init* outperform the baselines. Applying *MT-init* yields further improvements for Cosmos3-Nano. Notably, our method trained with specialized driving data achieves much better metric-scale translation estimation, whereas the general-domain baselines suffer from drifting errors. Overall, these results demonstrate that physical-AI-oriented video models can excel in specific embodied applications with minimal adaptation. Qualitative results are visualized in Fig. 22.

![](images/d8da4ee12e2b36abe2f4adde9244809a1cc0e736b5eda12d1edf3628cacc54cc.webp)

Figure 22: **Comparison for autonomous vehicle inverse dynamics**. We qualitatively compare ego-vehicle trajectories estimated from input videos by different methods, with the red trajectory representing the ground truth. **Cosmos3-Nano** *(MT-init)* demonstrates the ability to estimate accurate, metric-scale ego poses.

**Camera motion (FD).**

Camera-conditioned video generation can serves as world simulation for many applications. We task the model with predicting future frames given an initial image and a specified camera trajectory. To quantify camera-following accuracy, we utilize DepthAnything3 \[165\] to estimate metric-scale camera trajectories from the generated videos and compare them against the conditioning input. If the generated videos are highly consistent with the conditioning trajectory, the estimated poses from the predicted sequence should closely match the input poses. We benchmark our approach against the bidirectional models of Lingbot-World \[167\] and HY-World 1.5 \[129\] on an internal dataset of one hundred 5-second realistic video clips with camera motions estimated by DepthAnything3 \[165\]. Qualitative results are reported in Fig. 23. The results show that Cosmos3-Nano and Cosmos3-Super with *PT-init* already provide robust camera control. *MT-init* improves the result further: Cosmos3-Super achieves 0.142$^\circ$ RRE, 0.026 m RTE, and 0.99 m ATE, outperforming Lingbot-World (0.299$^\circ$ RRE, 0.057 m RTE, 2.88 m ATE) and HY-World 1.5 (0.377$^\circ$ RRE, 0.042 m RTE, 1.39 m ATE) across all three metrics.

![](images/db0368e8f83ef2b6704af5c36dc478cf4b428bbbcaa55eefa34c74e46bd5be98.webp)

Figure 23: **Camera forward dynamics comparison**. Given complex realistic trajectories, **Cosmos3-Nano** *(MT-init)* faithfully reproduces the same camera motion in the generated video. For each motion example, the first row shows frames near the start of the sequence and the second row shows frames near the end. The downward arrow indicates temporal progression from start to finish, while the text beside it specifies the commanded camera motion.

**Egocentric motion (FD).**

We evaluate videos from Human World Bench (HWB, see §6.2.2 "Human World Bench (HWB)") in the forward-dynamics setting. We use the HWB action annotations, which include both camera ego-motion and hand motion tracking, and report the PSNR of the generated videos. We adapt both *PT-init* and *MT-init* checkpoints to the egocentric domain and compare against LOME \[91\], a recent action-conditioned video generation method specialized for egocentric hand manipulation data. Although LOME is one of the closest available baselines for this setting, it performs poorly on HWB, achieving a PSNR value of 9.36dB, likely due to distribution shift between its training data and the HWB benchmark. In contrast, Cosmos 3 achieves substantially higher PSNR across both model scales and initialization protocols. With *PT-init*, Cosmos3-Nano reaches a PSNR value of 15.22dB and Cosmos3-Super reaches a PSNR value of 15.34dB. Starting from *MT-init* further improves the scores to PSNR values of 16.12dB for Cosmos3-Nano and 16.19dB for Cosmos3-Super. These results show that *MT-init* provides a consistent gain, indicating that unified action mid-training provides a substantially stronger starting point for egocentric forward dynamics. Overall, these results support the central hypothesis of unified action mid-training: co-training across robot embodiments, camera motion, autonomous-vehicle motion, and egocentric motion induces a transferable action-domain prior, enabling faster convergence and stronger downstream adaptation in the egocentric domain.

**Robotics (FD).**

Robotics forward dynamics unlocks applications such as policy evaluations with video models. We conduct experiments on the DROID dataset \[134\], a large-scale real-robot manipulation dataset featuring diverse scenes and objects. Given an initial frame and the robot end-effector action chunk of size 16, the model predicts the subsequent 16 frames. We post-train both the *PT-init* and *MT-init* checkpoints on the DROID dataset. We compare against Ctrl-World \[109\] as our primary baseline. We present the qualitative results in Fig. 24 and quantitative results in Table 18. As shown in Table 18, post-training from the pre-trained checkpoint already matches the baseline at Nano scale, reaching a PSNR value of 23.24dB compared with 22.99dB for Ctrl-World. Post-training from the mid-trained checkpoint yields substantially stronger results, reaching PSNR values of 25.52dB with Cosmos3-Nano and 26.04dB with Cosmos3-Super. These results demonstrate that Cosmos 3 is a strong and flexible backbone for forward dynamics prediction.

![](images/045ed2a1955c65c8ee7633dfc6628772809b07ff9ccd62e38f5996c548bb496c.webp)

Figure 24: **Qualitative comparison for robotics forward dynamics.** The generated frames closely follow the action commands, and the interactions between the robot arm and the fabric are more realistic than those from the baseline. Green boxes highlight regions with visible distortions or artifacts in the baseline outputs, and the corresponding regions in **Cosmos3-Nano** *(MT-init)*, where these artifacts are absent.

**Robot manipulation (policy).**

To evaluate the policy mode, we post-train and submit our Cosmos3-Nano-Policy-DROID to the RoboLab simulation benchmark \[332\], the RoboArena real-world benchmark \[13\], and the MolmoSpaces simulation benchmark \[136\]. As shown in Table 19, Fig. 26, and Fig. 27, our model achieves new state-of-the-art results across all three benchmarks, demonstrating that Cosmos3 omnimodal world models can be effectively post-trained into strong robot manipulation policies.

RoboLab \[332\] is a high-fidelity, robot- and policy-agnostic simulation benchmark comprising 120 language-conditioned tasks designed to evaluate task-generalist robot manipulation policies across visual, relational, and procedural competencies. RoboLab evaluates each task under three instruction specificity levels, across vague prompts, default prompts and specific prompts. This split tests robustness to language phrasing rather than a single canonical command. On RoboLab, our post-trained policy surpasses all prior models on task success rate by clear margins (Table 19), including strong vision-language-action (VLA) models such as $\pi_{0.5}$ \[222\] and world-action models (WAM) such as DreamZero \[334\], across all task instruction granularities and task difficulty levels. For example, under *specific* task instructions, our policy achieves a 39.7% average success rate across 120 tasks with 10 rollouts per task, outperforming $\pi_{0.5}$ at 28.1% and DreamZero at 25.2%. Additionally, compared with a model post-trained directly from the pre-trained checkpoint, Cosmos3-Nano (*PT-init*), our final policy performs better, demonstrating the effectiveness of incorporating action-modality data from diverse sources into mid-training.

|  | **Overall** | **Simple** | **Moderate** | **Complex** |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Model** | Vague | Default | Specific | Vague | Default | Specific | Vague | Default | Specific | Vague | Default | Specific |
| **Cosmos3-Nano-Policy-DROID** | **20.6** | **36.8** | **39.7** | **23.3** | **40.6** | **42.0** | **23.3** | **35.4** | **40.3** | 4.1 | **25.3** | **29.4** |
| **Cosmos3-Nano** (*PT-init*) | 16.7 | 28.1 | 30.2 | 17.8 | 30.3 | 32.8 | 19.0 | 28.7 | 29.5 | **7.1** | 18.2 | 21.8 |
| $\pi_{0.5}$ | 15.2 | 28.0 | 28.1 | 16.2 | 29.7 | 29.8 | 17.9 | 31.5 | 31.0 | 5.3 | 13.5 | 14.7 |
| DreamZero | 14.9 | 25.7 | 23.9 | 15.0 | 26.1 | 25.8 | 19.5 | 30.0 | 26.7 | 4.1 | 14.1 | 10.6 |
| $\pi_{0}$-FAST |   9.2 | 15.5 | 14.9 |   9.5 | 20.2 | 19.4 | 12.8 | 13.3 | 12.6 | 0.0 |   2.9 |   3.5 |
| paligemma-binning |   3.1 |   3.4 |   5.5 |   2.2 |   3.4 |   4.1 |   5.9 |   4.9 | 10.3 | 0.0 |   0.0 |   0.0 |
| GR00T N1.6 |   5.4 |   7.2 |   5.3 |   7.2 |   8.8 |   7.5 |   4.9 |   7.9 |   4.1 | 0.0 |   0.0 |   0.0 |
| $\pi_{0}$ |   2.8 |   5.0 |   3.5 |   2.8 |   7.2 |   5.3 |   3.8 |   3.6 |   2.1 | 0.0 |   0.0 |   0.0 |

Table 19: **Cosmos3-Nano-Policy-DROID establishes a new state of the art on RoboLab.** Task success rates (%) are reported on RoboLab-120 across language specificity levels and task difficulty levels. All policies use off-the-shelf checkpoints fine-tuned on the DROID dataset. **Bold** indicates the best in the column.

![](images/c98de7b8882092ae736552a0ce8e2db9ec7a91e594402f552ba5c52f394c6104.webp)

Figure 25: **Real-world evaluation of Cosmos3-Nano-Policy-DROID.** We show snapshot frames from physical-robot rollouts. These examples demonstrate successful real-world deployment of our policy for language-conditioned manipulation tasks on physical robots.

RoboArena \[13\] is a distributed, real-world benchmark that uses crowdsourced pairwise comparisons to evaluate and rank generalist robot policies across diverse tasks and real world environments. Anyone with a DROID platform can evaluate a pair of policies in any environment and on any task by conducting double-blind A/B comparisons, and the final scores are aggregated from these pairwise preferences to produce an overall rating for each policy. As of 2:40 p.m. on May 30, 2026, our robot manipulation policy tops the leaderboard (Fig. 26), outperforming many prior strong policy models. We expect to receive more evaluations from the community, which will further validate our policy. Across several tested tasks, the policy accomplishes tasks reliably and follows language instructions well. The policy can perform simple pick-and-place tasks, as well as long-horizon tasks requiring multiple sequential steps. We observe strong generalization to a variety of unseen objects and tasks. The policy also tolerates failures, often retrying when necessary, and remains robust to human interventions during execution. Some qualitative results are shown in Fig. 25.

![](images/2552679be96c28dc2d2a1cd2977cee2ee6c7aa5021b35c2ae9304172412ca558.webp)

Figure 26: **Cosmos3-Nano-Policy-DROID held the top position on RoboArena.** Cosmos3-Nano-Policy-DROID ranked #1 on the RoboArena real-world benchmark leaderboard (Date: 2026-05-30).

MolmoSpaces \[136\] is a simulation benchmark for evaluating generalist policies with a focus on generalization under systematic and controlled variations. We focus on the manipulation tasks, which consist of two task sets: (1) *MolmoSpaces Combined* and (2) *MolmoBot Combined*. The *MolmoSpaces Combined* set comprises four benchmark tasks (*Pick-v1*, *Pick & Place-v1*, *Open-v1*, and *Close-v1*), while the *MolmoBot Combined* set comprises seven benchmark tasks (*Pick-v1.5*, *Pick-v2-classic*, *Pick-v2-filament*, *Pick-v2-RandCam*, *Pick & Place-v2*, *Pick & Place-NextTo-v2*, and *Pick & Place-Color-v2*). As of June 20, 2026, Cosmos3-Nano-Policy-DROID ranked first on the leaderboard under the *All Combined* setting, achieving a 39.0% oracle success rate (Fig. 27). The model outperformed several strong prior policy models, such as WALL-OSS-0.5 \[342\] and TiPToP \[253\]. Notably, we submitted the exact same model and hyperparameters for the RoboLab and RoboArena evaluations, without any benchmark-specific tuning for MolmoSpaces.

![](images/a5988adb453c64d10ffd1eed1207ee1cd4ddf62741a46fa84066ae203e1ea2b6.webp)

Figure 27: **Cosmos3-Nano-Policy-DROID ranked #1 on MolmoSpaces.** Cosmos3-Nano-Policy-DROID was the top-ranked model on the MolmoSpaces simulation benchmark leaderboard (Date: 2026-06-20).

**Adaptation to new embodiments.** We evaluate whether *MT-init* enables Cosmos3-Nano to adapt more quickly to an unseen embodiment and environment. We use the LIBERO-10 environment \[169\] with multi-view observations from a third-person camera and a wrist camera. We report progress across post-training iterations by running 50 trials per validation task, giving 500 rollouts per checkpoint.

As shown in Table 20, post-training rapidly improves closed-loop manipulation success rate for both initializations, but *MT-init* has a clear advantage early in post-training. At 500 iterations, the Cosmos3-Nano *MT-init* reaches 24.6% success, while the Cosmos3-Nano *PT-init* remains at 0.0%. By 2000 iterations, the Cosmos3-Nano *MT-init* can achieve a 97.4% success rate. These results show that *MT-init* enables faster adaptation to new embodiments and environments.

| **Model**                    | **Iteration** |          |          |           |
|:-----------------------------|--------------:|---------:|---------:|----------:|
|  |       **500** | **1000** | **1500** |  **2000** |
| **Cosmos3-Nano** (*MT-init*) |         24.6% |    91.4% |    95.8% | **97.4%** |
| **Cosmos3-Nano** (*PT-init*) |          0.0% |    73.8% |    93.4% |     95.2% |

Table 20: **Fast adaptation to a new embodiment using LIBERO-10.** Closed-loop success rates for **Cosmos3-Nano** from *MT-init* and *PT-init*, evaluated with 500 rollouts per checkpoint. The results show that *MT-init* adapts faster than *PT-init*.

**Action data synergy.**

Choosing which action domains to train together is a practical mixture-design problem: an added domain can provide a useful visual-action prior, but it can also dilute supervision for the target domain. Inspired by recent work on language-domain transfer \[178\], which measures how training on one language benefits or interferes with another, we build analogous transfer maps for action mid-training across ego-motion domains (Camera Motion, Autonomous Vehicle), robot manipulation domains (Google Robot, WidowX-250, Franka Panda Single, Franka Panda Dual, AgiBot), and human egocentric motion (Egocentric). The quantitative synergy matrices are summarized in Fig. 28 and Fig. 29. We report PSNR for FD and MSE for ID. For policy mode, we report the minimum PSNR and MSE across 4 rollouts because the rollout distribution is multimodal. In each synergy matrix, an off-diagonal cell uses a 50/50 mixture of the row and column domains for 4,000 iterations, while a diagonal cell is the corresponding single-domain baseline at 2,000 iterations. This setup matches the per-domain training budget between single-domain and paired runs. Each row fixes the evaluation domain, and columns vary the single-domain or paired training setting. Positive deltas indicate cross-domain transfer, while negative deltas indicate interference.

We summarize our key findings below:

![](images/1adfb03838c45cec556cf1aae047d51b079d8df6effe19ca05e1c18383c82302.webp)

Figure 28: **Synergy study across ego-motion and robot manipulation domains.** Rows denote evaluation domains; columns denote the added co-training domain. Diagonal cells are single-domain baselines, while off-diagonal cells use a 50/50 row–column mixture with matched row-domain training exposure. Each cell reports the score and delta from the row diagonal. Green indicates positive transfer, with signs adjusted so that higher PSNR (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) and lower MSE (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) are both better.

- *Camera motion benefits from broad action co-training.* Figure 28 shows that camera motion, one of the lower-performing domains, benefits from several co-training partners rather than only from another ego-motion source. AV data improves camera FD PSNR from 11.96 to 12.82 (+0.86), while robot domains also provide positive FD gains, including Google Robot (+0.79), Franka Panda Single (+0.73), and Franka Panda Dual (+0.48). ID MSE also improves for every shown co-training partner in the row. This suggests that camera-motion learning benefits from general action-conditioned visual priors, such as object persistence, scene geometry, and motion-correspondence cues, even when the added domain has a different embodiment.

- *Robot manipulation domains share early-training priors.* The robot-domain panels in Figure 28 show broad early transfer among manipulation datasets, especially for domains with lower-performing single-domain baselines or more heterogeneous data. WidowX-250 benefits strongly from Google Robot, gaining +1.39 FD PSNR and +2.29 policy PSNR, with matching improvements in ID and policy MSE. Google Robot also gains from several robot co-training partners, with FD PSNR improvements up to +0.89 and policy PSNR improvements up to +1.44. By contrast, the Franka Panda single-arm and dual-arm entries in this synergy study correspond to small RoboMIND Franka subsets \[312\], with only 23 and 4 hours of data, respectively. Compared with the much larger action-data sources summarized in Figure 9, these small target domains saturate quickly under single-domain training, so adding larger co-training domains yields smaller or mixed gains on their own evaluations. However, they still provide useful transfer to other domains when used as co-trained sources.

- *Human egocentric motion helps robot adaptation.* Figure 29a shows modest but consistent transfer between egocentric motion and AgiBot. Egocentric data improves AgiBot FD PSNR from 23.07 to 23.20 (+0.13), while AgiBot slightly improves egocentric FD PSNR from 15.13 to 15.16 (+0.03). The warmup curve in Figure 29b further tests this transfer as an initialization effect: we first warm up the base PT-init checkpoint on egocentric motion and then adapt it to AgiBot, comparing against direct AgiBot adaptation from the same PT-init checkpoint. Starting from the egocentric-warmed checkpoint improves AgiBot FD PSNR at every measured step, with gains of +0.94 at 5K and roughly +1.3–1.6 later in training. Together, these results suggest that egocentric human action data provides a useful manipulation prior for robot adaptation, while domain-aware sampling or specialization remains important as training progresses.

![](images/bdbf6e8fe13abe3d81f114398da76182f5fc2d7fd1089d840db6635d77c67a47.webp)

Figure 29a: Synergy between AgiBot and Egocentric motion.

![](images/c2edeb8c7a69772a9b812d8aa3c5e92e0be967c23e156be14eb21df152861f42.webp)

Figure 29b: AgiBot benefits from Egocentric warmup.

Figure 29: **Egocentric motion as a robot-adaptation prior.** (a) The matrix measures pairwise transfer between AgiBot robot manipulation and Egocentric motion. (b) The curve compares AgiBot adaptation from an Egocentric-warmed checkpoint against direct adaptation from the *PT-init* checkpoint.

**Conclusion.**

We show that Cosmos 3 is a strong action foundation model across diverse domains, embodiments, and inference modes. A single foundation model can be adapted to camera-controlled video generation, autonomous-vehicle inverse dynamics, egocentric hand forward dynamics, robot forward dynamics, and robot policy learning, while remaining competitive with or stronger than specialized domain baselines. The comparison between *PT-init* and *MT-init* further shows that unified action mid-training does more than improve isolated domains: it produces a reusable action-domain prior that accelerates convergence across downstream settings, including adaptation to a new embodiment and environment. This is especially notable because the evaluated domains differ substantially in embodiment and supervision format, ranging from camera and vehicle motion to articulated human hands and robot end-effectors. The synergy study provides evidence that action domains share transferable structure: co-training across ego-motion, robot manipulation, and egocentric motion can improve early adaptation, particularly for domains with weaker single-domain baselines. The additional action-specific ablations in Appendix E.4 and E.5 reinforce the same conclusion: FD, ID, and policy objectives share useful structure under joint training, and videos predicted alongside policy actions remain aligned with simulator rollouts driven by those same actions. Overall, these findings support Cosmos 3 as a general-purpose world-action foundation model that can be efficiently specialized to a broad range of action generation and control tasks.

## 6.3 Generator User Guide

While benchmark results provide a quantitative assessment of generation quality, effectively using an omnimodal world model also requires understanding its inference interface, prompting methodology, and sampling configurations. Because Cosmos 3 supports a diverse set of modalities and generation modes—including image, video, audio-visual, transfer, forward-dynamics, inverse-dynamics, and policy generation—the quality of the outputs depends not only on the model weights but also on how generation requests are specified and conditioned. In this section, we provide practical guidance for using Cosmos 3 Generator, including recommended prompting strategies, structured caption formats, sampling hyperparameters, and the role of the Cosmos 3 Reasoner as a prompt upsampler. These guidelines reflect the configurations used throughout our evaluations and serve as a reference for obtaining high-quality, physically plausible generations across a wide range of Physical AI applications.

### 6.3.1 Generation Guide

The Cosmos 3 Generator supports flexible visual (and audio-visual) generation across a broad inference envelope: frame rates from 10–30 FPS, 5 to 400 frames, resolutions spanning 256p, 480p, and 720p, and common aspect ratios (1:1, 3:4, 4:3, 9:16, 16:9). This allows a single model to serve use cases ranging from short preview clips to longer, higher-resolution landscape or portrait video without changing the sampling interface. The Cosmos 3 Generator is trained for forward dynamics, inverse dynamics and policy modes to support different action-related applications. For action generation, the base Cosmos3-Nano and Cosmos3-Super models support action prediction at native control frequencies ranging from 10–30 FPS, with prediction horizons spanning 16–400 frames across inverse dynamics and policy modes. Post-trained models specialize to a single mode and frequency—for example, Cosmos3-Nano-Policy-DROID operates at 15 FPS with a 32-step prediction horizon. Below, we detail the key components for successful generation using Cosmos 3 Generator. These details are also summarized in Table 21.

|  | **Generation Modality** | **Sampling Hyperparameters** | **Negative Prompt** |
|:---|:---|:---|:---|
| **Cosmos3-Nano** | Audio-Visual | steps=50, guidance=6, shift=10, full-range CFG | Appendix B.6 |
| **Cosmos3-Super** | Audio-Visual | steps=50, guidance=6, shift=10, full-range CFG | Appendix B.6 |
| **Cosmos3-Super-Text2Image** | Visual | steps=50, guidance=4, shift=3, full-range CFG | Null |
| **Cosmos3-Super-Image2Video** | Visual | steps=50, guidance=6, shift=5, full-range CFG | Appendix B.3 |
| **Cosmos3-Nano** | Forward/Inverse Dynamics | steps=50, guidance=1, shift=5, full-range CFG | Null |
| **Cosmos3-Super** | Forward/Inverse Dynamics | steps=50, guidance=1, shift=5, full-range CFG | Null |
| **Cosmos3-Nano-Policy-DROID** | Policy | steps=4, guidance=3, shift=5, full-range CFG | Null |
| **Cosmos3-Nano** | Transfer | steps=50, guidance=3, control guidance=1.5, shift=10 | Appendix B.6 |
| **Cosmos3-Super** | Transfer | steps=50, guidance=3, control guidance=1.5, shift=10 | Appendix B.6 |

Table 21: **Default sampling configurations and negative prompts for each generator and generation modality.** We summarize the generation settings for different Cosmos 3 Generator modes. Negative prompts are provided in full for each setting in the Appendix; “Null” indicates that the null string was the best-performing variant.

**Media specifications and prompting guide.** The Cosmos 3 Generator is trained on structured JSON captions that provide fine-grained control over scene composition, covering subjects, background, lighting, aesthetics, cinematography, and for video, temporal fields such as actions, state changes, camera motion, and segment-level descriptions (full schema in Appendix A). At inference time, a prompt upsampler—served either by Claude Opus 4.6 or by the Cosmos 3 Reasoner—converts user requests into this same structured format, ensuring that generation prompts match the distribution seen during training (see Appendix B.1 for template instructions). The upsampler is instructed to first describe the scene layout and world state, then specify the temporal progression of events, and finally add any audio descriptions. The specific upsampler instruction varies slightly across generation modes—for instance, action and transfer generation impose additional task constraints tailored to their conditioning inputs (see Appendix B.4 for the transfer generation prompt prefix, and Appendix B.5 for the action prompt guide). The JSON specification additionally includes explicit media controls (duration, FPS, spatial height and width, and aspect ratio), keeping prompt interpretation and sampling configuration inspectable and reproducible.

**Negative prompt.** We tune negative prompts separately for each model and generation mode through automated benchmark iteration. For each configuration, we ablate over candidate templates spanning natural-language descriptions, keyword lists, instruction-style directives, compositional extensions targeting physical consistency and identity preservation, and the null string. The best-performing variant is selected based on automated benchmark scores. For the base Cosmos3-Nano and Cosmos3-Super generators, the explicit negative prompt can be found in Appendix B.6. For the post-trained variants, we found that the null string negative prompt works best for Cosmos3-Super-Text2Image, while using negative prompts automatically derived from the user prompts yields the best result for Cosmos3-Super-Image2Video (Appendix B.3). For action generation modes, we found the null string negative prompt to work best.

**Generation sampling hyperparameters.** We adopt the following sampling parameters for different modalities:

1.  *Audio-visual generation.* For audio-visual generation, we tune sampling hyperparameters on automated benchmarks for image and video generation (Sec. 6.2.1 and Sec. 6.2.2). For the base Cosmos3-Nano and Cosmos3-Super generators, we use 50 denoising steps, a guidance scale of 6, a time shift of 10, and full-range classifier-free guidance. For the post-trained Cosmos3-Super-Text2Image model, we use a guidance scale of 4 and a time shift of 3. For the post-trained Cosmos3-Super-Image2Video model, we use a shift of 5.

2.  *Action generation.* Action generation has three supported modes. For forward and inverse dynamics, we use 50 denoising steps, a guidance scale of 1, a time shift of 5, and full-range classifier-free guidance. For policy mode, we switch to 4 denoising steps and a guidance scale of 3.

3.  *Transfer generation.* We tune sampling hyperparameters for video transfer generation on the automated PAIBench-C benchmark (Sec. 6.2.4). We use 50 denoising steps, a text guidance scale of 3, a control guidance scale of 1.5, a time shift of 10, and full-range classifier-free guidance.

### 6.3.2 Cosmos 3 Reasoner as Prompt Upsampler

Prompt upsampling is the pre-generation reasoning step in Cosmos 3 that translates compact user intent into a structured spatiotemporal scene specification. Rather than merely rewriting the prompt, it expands sparse user input into a physically grounded control language that captures scene layout, temporal evolution, and audio cues when applicable. Users typically provide a short natural-language request, while high-quality image and video generation depends on many details that are rarely specified explicitly such as subject attributes, spatial layout, camera behavior, lighting, temporal ordering, audio cues, and generation controls such as resolution, aspect ratio, duration, and frame rate. The upsampler fills this gap by acting as an instruction-following LLM module between the user interface and the generator. It takes the brief request, the output’s structure template, plus the optional conditioning input signals such as a starting image for image-to-video, and produces a dense typed JSON scene specification that the downstream image or video model can render from.

The prior work falls into two threads. The first thread maps short user queries into richer text prompts for image generation. DALL-E 3 uses descriptive re-captioning and caption upsampling to better match the generator’s caption distribution \[26\]; Prompt Expansion explicitly learns to expand a query into multiple optimized text-to-image prompts \[61\]; and prompt-adaptation systems such as Promptist, BeautifulPrompt, and RePrompt train language models to rewrite user inputs into model-preferred prompts while optimizing image-level objectives \[118, 39, 313\]. The second thread uses LLMs as planners for downstream visual generators, producing object layouts, grounded scene descriptions, frame-level prompts, or multi-scene video plans \[160, 79, 126, 163\]. Cosmos 3 takes the same basic idea of inserting a reasoning module before generation, but further changes the interface. The upsampler emits one typed multimodal scene program, rather than only a rewritten prompt or a generator-specific layout plan, and the program spans image, video, and audio-conditioned generation. In a sense, the upsampler proceeds by first imagining the scene, considering the temporal/spatial aspects, and adding further multimodal content (e.g. , audio descriptors) in an abstract language description state, then translating them into the structured output that matches the provided template.

We treat upsampling as complex *multimodal* instruction following with *physical priors* over *structured data*. The input may be text-only, image-plus-text, or video-plus-text. The output is a schema-constrained JSON control program that captures the semantic content, visual attributes, task-specific caption, temporal plan for video tasks, audio-description field for video tasks, and generation parameters needed by the renderer. The structured output is not only a formatting choice, it exposes the latent variables that the generator must condition on, including entities, spatial relations, actions, timing, camera behavior, audio consequences, and generation controls. This connects prompt upsampling to the body of work on structured LLM reasoning and verification, where natural-language instructions are converted into explicit, checkable programs over structured fields \[42\]. At the same time, filling a dense scene schema requires reasoning under uncertainty in which the upsampler must infer likely object states, temporal transitions, causal interactions, and acoustic outcomes from incomplete user input \[225\] in order to expand along the creativity axis without contradicting physical constraints of imposed reality. In Cosmos 3, these probabilistic and physical priors are expressed through the schema itself. The model first imagines a coherent world state, then maps it into a temporal rollout, and finally derives audio cues that remain synchronized with visible events. This separation is useful because it exposes prompt understanding as an independently inspectable component rather than entangling it with the rendering model.

**Prompt contract.** At inference time, the upsampler receives the user description together with the selected generation controls. For image-to-video generation, it also receives the conditioning image, which is treated as definitive visual evidence for the first frame. The request is formatted as four tagged blocks: 1) `instructions` block: introduces all blocks, defines the task-level behavior such as producing a single fenced JSON object, avoiding extra commentary, and treating the template as mandatory. 2) `image` or `video` `_description` block: carries the raw semantic request; for conditioned requests such as I2V, the attached condition content is provided alongside this text and the constraints specify how visual facts should be anchored to it. 3) `task_constraints` block: carries most of the operational detail. It specifies field ordering, timing format, duration bounds, copied controls such as resolution, aspect ratio, duration, and frame rate, preservation requirements for user-provided entities and actions, and task-specific grounding rules such as matching the I2V first frame at $t=0$. 4) `output_json_template` block: defines the schema surface: which keys must be populated, which nested fields are expected, and where scene, temporal, audio, subject, camera, lighting, style, and control information should be placed. In other words, the constraints describe how the upsampler should reason and copy values, while the JSON template defines the shape that the final answer must take. The system prompt is a minimal “You are a helpful assistant”. The full template can be found in appendix B.1. Using this template, certain placeholder arguments such as description, FPS, duration, aspect ratio, resolution, etc. , have to be filled accordingly before passing to the Upsampler.

# 7 Related Work

Recent advances in Physical AI have been driven by progress in several previously distinct research areas, including world models, multimodal understanding, video generation, action modeling, audio-visual generation, and omnimodal foundation models. While each of these directions has independently contributed important capabilities for perception, reasoning, simulation, and control, Physical AI systems ultimately require these capabilities to operate together within a unified framework. In this section, we review the literature most relevant to Cosmos 3, focusing on prior work in world simulation, multimodal reasoning, generative modeling, and embodied intelligence. We highlight how these research threads have evolved toward increasingly unified representations of the physical world and discuss how Cosmos 3 extends this trajectory by jointly modeling language, image, video, audio, and action for both understanding and generation within a single omnimodal world model.

## 7.1 World Models for Physical AI

World models describe how the world evolves and how an agent’s actions change future observations. A useful distinction is between predictive latent world models, which learn compact internal dynamics for planning and control, and generative world models, which expose predicted futures as inspectable multimodal simulations.

Predictive latent world models learn compact hidden states whose value is that they make planning and control cheaper: a controller can search or optimize in a representation that abstracts away pixel-level detail. Early latent-dynamics systems such as World Models \[110\], Embed-to-Control \[304\], PlaNet \[114\], and Dreamer \[115\] showed that compact predictive states can support control and planning from pixels. More recent JEPA-style models shift prediction from pixels to latent abstractions that are better aligned with perception, forecasting, and planning \[148, 11, 24, 12, 151\]. These approaches establish internal dynamics modeling as a core ingredient of intelligent agents, but they are usually optimized for compact prediction or downstream control rather than high-fidelity multimodal simulation.

Generative world models make simulation itself the modeling interface: the model predicts possible future observations as images, videos, audio, or other grounded tokens. By exposing the predicted future directly, they make errors in geometry, contact, timing, and sound observable rather than only inferred from a task loss. Sora \[263\] made this view prominent for video generation and implicit world simulation \[121\]. The Cosmos world model series develops this direction directly for Physical AI \[54, 55, 56, 57\]. Other domain-specific systems study manipulation, driving, and embodied navigation and interaction \[294, 349, 161, 130, 241, 243, 90\]. Recent interactive systems extend the same direction toward controllable environments and agent-facing rollout interfaces \[36, 99, 100, 87, 279, 309, 18, 252, 306, 158, 298\]. Cosmos 3 builds on this direction but treats world modeling as a problem of both understanding and generation rather than as video synthesis alone: its reasoner tower interprets multimodal context and infers structured world state, while its generator tower synthesizes future image, video, audio, and action tokens from that context. This lets one framework connect scene understanding, future synthesis, action inference, and multimodal rollout, so a generated trajectory can be conditioned on text, observations, actions, and audio rather than on prompts alone.

## 7.2 Multimodal Understanding and Embodied Reasoning

Multimodal understanding models provide the perception and reasoning layer needed for physical intelligence. Flamingo \[7\] and BLIP-2 \[153\] helped establish the modern pattern of coupling large language models with visual inputs, while LLaVA \[170, 177\] made instruction-tuned open vision-language assistants broadly influential \[356\]. Recent model families improve scale, grounding, temporal reasoning, OCR, and instruction following across images and videos \[43, 300, 59, 19, 235, 232, 63, 143, 335, 344, 191, 346, 277, 317, 27, 267\]. GPT-4o \[213\] reflects the move toward omnimodal interaction. These capabilities make vision-language models useful front-ends for embodied systems, but physical intelligence needs more than recognition over isolated images or clips. It requires temporally persistent state, spatial grounding tied to objects and agents, affordance reasoning over possible interactions, and task-progress tracking as conditions change. This shifts the unit of reasoning from a caption or answer to a maintained, actionable scene estimate.

For Physical AI, the relevant challenge is therefore not only visual question answering, but maintaining grounded scene state while reasoning about space, time, affordance, object state, and task progress. Cosmos-Reason1 \[17\] addresses this setting through physical common sense and embodied chain-of-thought reasoning. Related robotics and egocentric work stresses spatial grounding, embodied planning, and human-object or robot-object interaction reasoning, using both model development and task-oriented benchmarks \[251, 2, 48, 330, 44, 262, 355, 329\]. Despite this progress, most understanding models remain primarily discriminative or language-output systems: they can describe scenes, answer questions, or infer next-step intent, but they usually do not generate future observations or executable actions in the same representation space. Cosmos 3 addresses this separation by allowing structured multimodal understanding to condition world generation directly.

## 7.3 Video Generation and Visual World Simulation

Video generation has progressed from short text-to-video clips to high-resolution, temporally coherent, instruction-following synthesis. Early diffusion and transformer systems established the basic recipe for text-conditioned video \[125, 260, 124, 285, 31, 25, 112, 284, 76, 325, 214, 193, 305\]. Sora \[263, 264\], Movie Gen \[224\], and Veo 3 \[282, 283\] reflect the recent shift toward long-horizon realism, stronger prompt adherence, and higher-fidelity visual dynamics \[142, 292, 89, 9\]. Industrial systems have also made controllability, creator workflows, and API deployment central parts of the video-generation landscape \[98, 246, 137, 138, 68, 238, 190, 116, 223, 80, 201\].

The resulting landscape largely frames progress around perceptual video generation: plausible frames, smooth motion, and outputs that match textual or visual conditions. Work on video world simulation and physical-consistency evaluation shows why these objectives are necessary for world modeling, but not sufficient for Physical AI \[121, 22, 108, 195\]. World simulation imposes a stronger contract: rollouts must preserve object identity and permanence, respect temporal causality, expose controllable factors such as actions or camera motion, and remain consistent when the same scene is queried under different interventions. For an agent, a video is useful only if changes can be traced back to state, actions, and contacts; otherwise realism does not imply a reliable simulator. The gap is especially visible under repeated prompting or closed-loop use, where small inconsistencies compound into incorrect downstream decisions. Simulation-oriented systems must therefore couple synthesis with grounded state and intervention semantics. Against this backdrop, Cosmos 3 places video inside a broader world modeling framework. Video is not only an output modality, but also an input for reasoning, an observation stream for action inference, and a state trajectory coupled with actions and control.

## 7.4 Action Modeling, VLAs, and World-Action Models

Actions provide the causal link between agents and changing world states, and prior work is commonly organized into three settings: forward dynamics predicts future observations from state and action histories; inverse dynamics infers the action behind an observed transition; and policy mode maps observations, goals, and instructions directly to actions. This taxonomy spans heterogeneous action spaces, from robot joint commands and vehicle controls to camera, human body, and egocentric wearer motion, each with different units, rates, and causal scopes.

Forward dynamics models are most explicit when the action is treated as a condition on future observations. In driving, GAIA-1 \[87\], DriveDreamer \[294, 349\], and Cosmos-Drive-Dreams \[241\] illustrate how future scenes can be generated under ego-motion, trajectories, or other controls. In robotics and camera-controlled generation, related systems explore action-conditioned manipulation videos, robot-aware simulators, camera trajectories, depth, segmentation, and 3D-consistent controls \[161, 130, 243, 357, 122, 90, 120, 297, 320, 242\]. These systems show that generative models can learn useful action-conditioned priors, but many are specialized to a particular domain, action space, or embodiment.

In practice, inverse dynamics often asks which action explains an observed transition. VPT \[21\] studies action labeling from video, and later work extends this idea through imitation from observation, latent action discovery, and learning from videos without explicit action annotations \[343, 274, 324, 220, 249, 333, 147\]. Large embodied datasets such as Open X-Embodiment \[290\] and DROID \[134\] provide the data substrate for learning across embodiments, tasks, viewpoints, and manipulation regimes \[291, 169, 198, 53, 37, 106, 152\].

Policy-mode systems predict actions from observations, goals, and instructions. RT-1/RT-2 \[34, 35\], PaLM-E \[69\], OpenVLA \[135\], $\pi_0$ \[30\], Gemini Robotics \[93, 95\], and GR00T N1 \[29\] trace the progression from vision-language policies to general robot foundation models \[244, 211, 222, 173, 353, 350, 328, 254, 150, 102, 103\]. Related embodied-agent systems use language or vision-language models for spatial value maps, action reasoning, and interaction-aware planning \[289, 341, 330\]. World-action models bring policy learning closer to world modeling by using video dynamics and action representations as priors \[157, 334, 280, 247, 308, 5\]. Cosmos 3 treats forward dynamics, inverse dynamics, and policy mode as conditioning patterns of one multimodal sequence model over video, audio, text, and action tokens.

## 7.5 Audio and Audio-Visual Generation

Audio is an important part of physical-world modeling because many events are defined not only by how they look, but also by how they sound. AudioLDM 2 \[16\], AudioCraft \[15\], and MusicGen \[197\] are representative of the rapid progress in text-conditioned audio and music generation, with later systems extending the space toward speech, sound effects, and creator-facing products \[288, 14, 266, 149, 268, 278, 73\]. These models improve the acoustic realism of generated media, but physical-world simulation also requires synchronizing sound with visible dynamics.

Audio-visual learning studies whether sound and vision correspond to the same event, source, or motion. Classical threads include cross-modal correspondence, source separation, synchronization, and speech-lip alignment, while Diff-Foley \[180\] and related video-to-audio systems focus on generating sounds that follow visible dynamics \[215, 348, 78, 51, 226, 52, 345, 240, 105, 192, 139\]. Talking-head, human-animation, and joint audio-video generators further connect speech, body motion, scene dynamics, and sound, including synchronized audio-visual media generation in Movie Gen \[224\] and Veo 3 \[282, 281, 74, 117, 212, 319, 245, 295, 174, 156, 113, 175\]. For physical simulation, the timing is as important as the identity of the sound: a collision should produce an impact at the contact frame, footsteps should match gait and surface, and a tool or engine should change sound when its visible state changes. Speech similarly needs mouth motion, speaker identity, and turn-taking to remain aligned, while alarms, motors, scraping, and other environmental sounds can provide causal evidence for events that are partly occluded. For Physical AI, audio should be modeled as synchronized evidence about events, contacts, speech, tools, engines, and environments rather than as post-hoc decoration. Cosmos 3 treats audio as another modality in the same world modeling interface, enabling joint video-audio generation, video-conditioned audio generation, and audio-conditioned video generation.

## 7.6 Omnimodels for Understanding and Generation

A growing line of work studies omnimodels that combine multimodal understanding and generation in a single framework. It is useful to separate this goal from two neighboring families. Vision-language models (VLMs) usually map multimodal inputs to text, while media generators map prompts or conditions to generated images, video, or audio. Omnimodels aim to support both directions in one framework, so perception, language, and synthesis can share representations instead of being connected only by external pipelines.

Unified-IO 2 \[179\] and Chameleon \[41\] study unified multimodal modeling, while GPT-4o \[213\] and Gemini \[92, 94\] show how frontier systems are moving toward native multimodal input and output. Other unified or any-to-any systems explore different mixtures of text, image, audio, video, and discrete tokenization or diffusion interfaces, with Qwen-Omni \[321, 233\] representing a recent omnimodal family \[269, 310, 8, 250, 84, 318, 46, 75\].

Within this broader omnimodal family, recent MoT-style work is especially relevant because it asks how one model can share sequence-level context while reserving specialized capacity for different modalities or functions. Transfusion \[352\] connects this thread to one-transformer training over mixed-modality sequences by combining next-token prediction for text with diffusion-based image generation. Mixture-of-Transformers \[162\] makes the specialization pattern explicit for multimodal foundation models, with related work adapting pre-trained language models for multimodal generation and studying asymmetric bridges between heterogeneous understanding and generation experts \[255, 299\]. BAGEL \[64\] extends this direction to unified multimodal pre-training for both understanding and generation with a decoder-only architecture trained on large-scale interleaved multimodal data. Recent embodied extensions make the same architectural question physical by specializing pathways for scene understanding, visual foresight, latent action, and control in VLA and world-action models \[181, 38, 258, 28, 196, 159, 271\].

Taken together, these omnimodels show that understanding and generation can be handled within shared multimodal frameworks rather than by separate systems. However, existing work still emphasizes text-image modeling or general multimodal media generation, with less focus on physical-world dynamics, action-conditioned generation, inverse dynamics, and embodied control. Cosmos 3 extends the omnimodal idea to Physical AI by pairing an autoregressive reasoner tower for multimodal understanding with a diffusion generator tower conditioned on the reasoner’s representations. This interface supports video/text-to-text understanding, text/video-to-video generation, audio-video generation, and world-action modeling for action understanding and prediction. Cosmos 3 is not only multimodal but also omni-functional: the same model can interpret the world, simulate how it evolves, infer the actions behind observed changes, and generate future observations and actions.

# 8 Conclusion

We presented Cosmos 3, a family of omnimodal world models for Physical AI. Cosmos 3 unifies multimodal understanding and generation across language, image, video, audio, and action within a single architecture, reducing the need to compose separate vision-language models, video generation models, world models, and action models. This unified formulation is enabled by modality-specific encoders, structured token arrangements, and a Mixture-of-Transformers backbone that couples autoregressive reasoning with diffusion-based generation. Together with scalable data, training, serving, and evaluation infrastructure, Cosmos 3 provides a solid foundation for developing Physical AI agents. Across diverse understanding and generation benchmarks, Cosmos 3 demonstrates strong results and broad capability coverage, while remaining amenable to downstream specialization through post-training. We expect Cosmos 3 to serve as a bridge between the synthetic world and the real world, providing better synthetic data, a better starting point for specialized models, and better closed-loop training environments for Physical AI. By releasing source code, pre-trained checkpoints, and curated benchmarks, we aim to accelerate research toward general-purpose Physical AI agents that can perceive, reason, simulate, and act in the real world.

# A Caption Details

This appendix details the design of our in-house captioning models and full structured caption schemas used for image and video training data. We train our own models rather than relying on off-the-shelf VLMs to ensure maximum control over the output structure and to prevent hallucinated or missing schema fields. Instead of relying solely on free-form natural-language captions, we organize annotations as JSON objects with predefined semantic fields. This design encourages comprehensive coverage of visual details while keeping the representation consistent and interpretable. The image schema captures static scene properties, including subjects, layout, lighting, aesthetics, style, and spatial composition, while the video schema extends this representation with temporal information such as actions, state changes, transitions, camera motion, and audio cues.

## A.1 Captioner Models

To maximize detail and spatial coverage in our image training data, we employ a quadrant-scan annotation strategy. Each image is divided into four quadrants, and the content within each quadrant—along with the center region—is described independently. This approach is highly effective for capturing multiple distinct subjects and complex layouts, which frequently occur in our dataset but are typically under-described by standard captioning methods.

For video data, we introduce a second annotation pass dedicated exclusively to temporal dynamics. Because motion and state transitions are fundamental to video understanding, this secondary pass comprehensively labels temporal changes across all explicitly tracked visual attributes.

For both our final image and video captioning models, we determined that LoRA fine-tuning of Qwen3-VL-8B provided the optimal balance between benchmark metrics and inference efficiency. For video input, we sample frames at $8$ FPS and set the generation temperature to $0.7$. We also use the default Qwen3-VL minimum and maximum pixel bounds, $131,072$ and $25,165,824$, respectively.

## A.2 Image Schema

We use a structured caption representation for text-to-image training data that captures a broad range of visual attributes, including foreground subjects, scene composition, background elements, lighting, aesthetics, artistic style, camera viewpoint, and cinematographic properties. Rather than relying on dense free-form natural language, captions are represented as JSON objects with predefined semantic fields. This structured representation improves detail recall and annotation consistency while maintaining high precision.

To improve spatial coverage, the captioning pipeline incorporates a quadrant-based scanning mechanism that partitions each image into four spatial quadrants together with a central region. Each region is described independently before being merged into the final caption. This design is particularly effective for images containing multiple distinct subjects, localized interactions, or complex spatial layouts that are often under-described in conventional captioning approaches.

We summarize the schema by semantic category and provide a compact JSON skeleton below.

| Field | Description |
|:---|:---|
| subjects\[\] | Per-subject records capturing identity, appearance, spatial placement, pose, clothing, expression, and count-sensitive anatomy fields when applicable. Human or human-like subjects additionally include demographic and facial-attribute fields when visible. |
| subject_details | Open-ended attributes or clarifications that do not fit cleanly into a single subject slot, including free-form fine-grained facial details when useful. |
| background_setting | Global scene context, environment, and background elements. |
| lighting | Illumination conditions, directionality, shadows, and notable lighting effects. |
| aesthetics | Composition, color palette, mood, and repeated visual patterns. |
| cinematography | Framing, camera angle, depth of field, focus behavior, and lens characteristics. |
| style_medium / artistic_style | Medium, rendering style, and artistic treatment. |
| context | High-level narrative or situational context for the scene. |
| text_and_signage_elements\[\] | Any visible text, its appearance, placement, category, and scene relevance. |
| quadrant_scan | Region-wise scan of the top-left, top-right, bottom-left, bottom-right, and absolute center. |
| comprehensive_t2i_caption | A natural-language summary distilled from the structured fields. |
| resolution / aspect_ratio | Image size metadata used to preserve scale and layout cues. |

The number of entries in `subjects` and the contents of `subject_details` vary according to scene complexity.

**Human and human-like attributes.** For human or human-like subjects, the schema may additionally include:

- `clothing`

- `expression`

- `gender`

- `age`

- `skin_tone_and_texture`

- fine-grained facial attributes, such as eye shape, eye color, lip shape, hair color, wrinkles, or moles, typically represented through `appearance_details` or `subject_details`

**Count-sensitive attributes.** If a subject corresponds to a group or cluster of similar entities, the schema may additionally include:

- `number_of_subjects`

- `number_of_arms`

- `number_of_hands`

- `number_of_fingers`

- `number_of_legs`

**Compact JSON skeleton.** To standardize our image annotations and prevent the omission of critical visual details, we enforce a strict, predefined JSON structure. The schema detailed below outlines the specific semantic fields—ranging from background settings to aesthetic style—used to comprehensively capture the static properties of each image.

    {
      "subjects": [
        {
          "description": "...",
          "appearance_details": "...",
          "relationship": "...",
          "location": "...",
          "relative_size": "...",
          "orientation": "...",
          "pose": "...",
          // human or human-like only
          "clothing": "...",
          "expression": "...",
          "gender": "...",
          "age": "...",
          "skin_tone_and_texture": "...",
          // group- or count-sensitive attributes
          "number_of_subjects": 0,
          "number_of_arms": 0,
          "number_of_hands": 0,
          "number_of_fingers": 0,
          "number_of_legs": 0
        },
        ...
      ],
      "background_setting": "...",
      "lighting": {
        "conditions": "...",
        "direction": "...",
        "shadows": "...",
        "illumination_effect": "..."
      },
      "aesthetics": {
        "composition": "...",
        "color_scheme": "...",
        "mood_atmosphere": "...",
        "patterns": "..."
      },
      "cinematography": {
        "framing": "...",
        "camera_angle": "...",
        "depth_of_field": "...",
        "focus": "...",
        "lens_focal_length": "..."
      },
      "style_medium": "...",
      "artistic_style": "...",
      "context": "...",
      "text_and_signage_elements": [
        {
          "text": "...",
          "category": "...",
          "appearance": "...",
          "spatial": "...",
          "context": "..."
        }
      ],
      "quadrant_scan": {
        "top_left": "...",
        "top_right": "...",
        "bottom_left": "...",
        "bottom_right": "...",
        "absolute_center": "..."
      },
      "comprehensive_t2i_caption": "...",
      "resolution": {
        "H": xx,
        "W": xx
      },
      "aspect_ratio": xx
    }

## A.3 Video Schema

The video caption schema extends the image caption schema with fields that capture temporal information. Shared static attributes, such as subjects, background, lighting, aesthetics, style, and camera viewpoint, follow the image caption schema described above. Here, we focus only on video-specific additions.

The video schema explicitly records how the scene evolves over time. It captures subject-level actions and state changes, global action timelines, temporal segments, transitions between segments, camera motion, and optional audio descriptions. These fields improve the representation of motion, interactions, and temporal continuity, which are not captured by image-only captions.

We summarize the video-specific schema components by semantic category and provide a compact JSON skeleton below.

| Field | Description |
|:---|:---|
| actions\[\] | Key visual actions in chronological order. |
| segments | Distinct temporal segments by shot, scene, or meaningful change within the video. |
| transitions | Notable transitions between segments or temporal changes in the video. |
| temporal_caption | Dense description of all temporal changes in the video. |
| resolution / aspect_ratio / duration / fps | Video metadata. |
| audio_description | Description of the audio content in the video. |

The number of entries in `actions`, `segments`, and `transitions` varies according to the temporal complexity of the video. Short or static videos may contain only a few temporal events, while longer videos with multiple scene changes, interactions, or camera movements may require more detailed temporal segmentation.

**Video-specific fields.** Compared with the image schema, the video schema introduces the following additional components:

- `action`: subject-level motion or activity.

- `state_changes`: changes in subject appearance, pose, position, or condition over time.

- `camera_motion`: temporal camera behavior, such as panning, tilting, zooming, tracking, or handheld motion.

- `actions`: a time-indexed description of important events in the video.

- `segments`: temporally localized descriptions of major video intervals.

- `transitions`: changes between segments, shots, scenes, or subject states.

- `temporal_caption`: an overall summary of the video’s temporal progression.

- `duration` and `fps`: basic video metadata.

- `audio_description`: optional description of speech, music, sound effects, or ambient audio.

**Compact video-specific JSON skeleton.** While the image schema captures static scene properties, video annotations require tracking temporal dynamics over time. To avoid redundancy, we use a compact JSON skeleton for video data that intentionally omits static visual attributes covered previously. Instead, the schema detailed below focuses strictly on video-specific semantic fields, such as actions, transitions, camera motion, and audio cues.

    {
      "subjects": [
        {
          // fields inherited from the image schema are omitted here
          "action": "",
          "state_changes": ""
        },
        ...
      ],
      "cinematography": {
        // fields inherited from the image schema are omitted here
        "camera_motion": ""
      },
      "actions": [
        {
          "time": "",
          "description": ""
        },
        ...
      ],
      "text_and_signage_elements": [
        {
          // image-level text fields are inherited from the image schema
          "spatial_temporal": ""
        },
        ...
      ],
      "segments": [
        {
          "segment_index": 0,
          "time_range": "",
          "description": "",
          "key_changes": "",
          "camera": ""
        },
        ...
      ],
      "transitions": [
        "",
        ...
      ],
      "temporal_caption": "",
      "duration": xx,
      "fps": xx,
      "audio_description": ""
    }

# B Default Prompts and Prompt Upsampling Templates for Generator

This appendix provides the prompt upsampler instruction templates and full negative prompts used at inference time for Cosmos 3 Generator under different conditions. We specify the upsampler in each subsection and the corresponding use case. The sampling configurations that accompany these templates are summarized in  Table 21.

## B.1 Upsampler Prompt Template for Cosmos 3 Reasoner

The following snippet shows the instruction template used to invoke the Cosmos 3 Reasoner as a prompt upsampler, converting user prompts into the structured JSON schema expected by the Cosmos 3 Generator at inference time (see Sec. 6.3.2 for details).

    T2V user message:
    <instructions>
    Prompt upsampler for a text-to-video model. Produce exactly one fenced JSON
    object that fully populates the template and satisfies all constraints.
    </instructions>
    <video_description>{description}</video_description>
    <task_constraints>
    1. Write scene_imagination first.
    2. Write temporal_caption second as the timestamped M:SS playback timeline.
    3. Write audio_description third, aligned with the visual beats when possible.
    4. Copy exactly: duration="0:06", fps=24, aspect_ratio="1,1",
       resolution={"W":640,"H":640}.
    5. Keep all timed fields within duration and mutually consistent.
    6. Preserve the user's described subjects, actions, props, and setting.
    </task_constraints>
    <output_json_template>
    {"scene_imagination":"...", "temporal_caption":"...", "audio_description":"...",
     "subjects":[...], "background_setting":"...", "lighting":{...},
     "aesthetics":{...}, "cinematography":{...}, "style_medium":"...",
     "artistic_style":"...", "context":"...", "actions":[...],
     "text_and_signage_elements":[...], "segments":[...], "transitions":[...],
     "resolution":"Per task constraints", "aspect_ratio":"Per task constraints",
     "duration":"Per task constraints", "fps":"Per task constraints"}
    </output_json_template>

    T2I user message:
    <instructions>
    Prompt upsampler for a text-to-image model. Produce exactly one fenced JSON
    object that fully populates the template and satisfies all constraints.
    </instructions>
    <image_description>{description}</image_description>
    <task_constraints>
    1. Write scene_imagination first.
    2. Write comprehensive_t2i_caption second as a dense 80-200 word image prompt.
    3. Copy exactly: aspect_ratio="1,1", resolution={"W":960,"H":960}.
    4. Keep subjects, background, lighting, aesthetics, and camera fields consistent.
    5. Populate subject_details with 2-5 image-specific attributes.
    </task_constraints>
    <output_json_template>
    {"scene_imagination":"...", "comprehensive_t2i_caption":"...",
     "subjects":[...], "subject_details":{...}, "background_setting":"...",
     "lighting":{...}, "aesthetics":{...}, "cinematography":{...},
     "style_medium":"...", "artistic_style":"...", "context":"...",
     "text_and_signage_elements":[...], "quadrant_scan":{...},
     "resolution":"Per task constraints",
     "aspect_ratio":"Per task constraints"}
    </output_json_template>

    I2V user message, with attached starting frame:
    <instructions>
    Prompt upsampler for an image-to-video model. Treat the attached starting frame
    as definitive visual ground truth and the text as temporal/action intent.
    </instructions>
    <video_description>{description}</video_description>
    <task_constraints>
    1. Write scene_imagination first, anchoring visual facts to the image and
       temporal facts to the description.
    2. Copy exactly: duration="0:20", fps=20, aspect_ratio="9,16",
       resolution={"W":480,"H":832}.
    3. Use only M:SS timing and keep all timed fields within duration.
    4. Ensure the first segment and earliest actions match the image at t=0.
    5. Preserve concrete facts from both the image and the description.
    </task_constraints>
    <output_json_template>
    {"scene_imagination":"...", "temporal_caption":"...", "audio_description":"...",
     "subjects":[...], "background_setting":"...", "lighting":{...},
     "aesthetics":{...}, "cinematography":{...}, "style_medium":"...",
     "artistic_style":"...", "context":"...", "actions":[...],
     "text_and_signage_elements":[...], "segments":[...], "transitions":[...],
     "resolution":"Per task constraints", "aspect_ratio":"Per task constraints",
     "duration":"Per task constraints", "fps":"Per task constraints"}
    </output_json_template>

    V2V user message, with attached conditioning video:
    <instructions>
    Prompt upsampler for a video-to-video continuation model. Treat the attached
    conditioning video as definitive visual and temporal ground truth for the
    observed prefix, and the text as future/action intent.
    </instructions>
    <video_description>{description}</video_description>
    <task_constraints>
    1. Write scene_imagination first, summarizing the conditioning video's state,
       subjects, motion history, and final visible configuration.
    2. Write temporal_caption second as the future M:SS playback timeline after the
       conditioning video, preserving continuity with the observed prefix.
    3. Write audio_description third, aligned with visible future events when possible.
    4. Copy exactly: duration="0:05", fps=24, aspect_ratio="16,9",
       resolution={"W":1280,"H":720}.
    5. Preserve concrete facts from the conditioning video and the description.
    </task_constraints>
    <output_json_template>
    {"scene_imagination":"...", "temporal_caption":"...", "audio_description":"...",
     "subjects":[...], "background_setting":"...", "lighting":{...},
     "aesthetics":{...}, "cinematography":{...}, "style_medium":"...",
     "artistic_style":"...", "context":"...", "actions":[...],
     "text_and_signage_elements":[...], "segments":[...], "transitions":[...],
     "resolution":"Per task constraints", "aspect_ratio":"Per task constraints",
     "duration":"Per task constraints", "fps":"Per task constraints"}
    </output_json_template>

## B.2 Upsampler Prompt Template for Cosmos3-Super-Text2Image

We use the following instruction template to produce upsampled JSON prompts for post-trained Cosmos3-Super-Text2Image. See  4.2.3 for more details.

    Given the user's natural-language request below, generate a dense structured JSON that fully describes the image to be produced. The JSON must strictly follow the template provided after the request, including every top-level key and every nested sub-field.

    The output is always DENSE. Even when the request is brief, you must infer plausible, scene-consistent details for every field. Do not leave fields empty merely because the request did not mention them - the purpose of this task is to upsample a sparse request into a rich, complete annotation. Be creative but stay grounded: your additions must be physically plausible and internally consistent with the request.

    Requirements:
    - For every visual field, write rich, specific content inferred from the request's scene, subjects, mood, and context.
    - Empty values ("", 0, [], {}) are permitted ONLY for truly inapplicable fields:
        * Human-only subject fields (clothing, expression, gender, age, skin_tone_and_texture, facial_features, number_of_arms, number_of_legs, number_of_hands, number_of_fingers) when the subject is non-human.
        * text_and_signage_elements = [] when no visible text or signage is present.
        * aesthetics.patterns = "" when there are no notable repeating patterns.
        * subject_details = {} when no image-specific structured attributes apply.
    - Do not add keys beyond the template. Do not omit keys required by the template.

    Return only the JSON object wrapped in a ```json code fence.

    USER VISUAL REQUEST:
    {caption_dense}

    Lists (subjects, text_and_signage_elements) may contain zero or more items of the shape shown. All top-level keys must always be present in the output; fill unused fields with "", 0, {}, or [] as appropriate.

    {
      "subjects": [
        {
          "description": "full visual description of the subject",
          "appearance_details": "additional visual details (accessories, texture, distinguishing features)",
          "relationship": "how this subject relates to others or to the scene",
          "location": "where in frame (e.g., 'Center foreground', 'Top right')",
          "relative_size": "size within frame",
          "orientation": "direction subject faces relative to camera",
          "pose": "body position and posture",
          "clothing": "clothing and accessories; '' if non-human or N/A",
          "expression": "facial expression; '' if non-human or N/A",
          "gender": "one of 'Male', 'Female', 'Unknown', 'N/A'",
          "age": "age category",
          "skin_tone_and_texture": "skin tone description; '' if non-human",
          "facial_features": "notable facial features, including eye shape/color, hair color/style, lip shape, wrinkles, moles, scars, freckles, facial hair, and other visible fine-grained facial attributes; '' if non-human or not visible",
          "number_of_subjects": "int; total in this subject group, 0 if N/A",
          "number_of_arms": "int; 2 for humans, 0 if non-human",
          "number_of_legs": "int; 2 for humans, 0 if non-human",
          "number_of_hands": "int; 2 for humans, 0 if non-human",
          "number_of_fingers": "int; 10 for humans, 0 if non-human"
        }
      ],
      "subject_details": {
        "key_name_1": "free-form image-specific attribute (keys vary by image content; {} if N/A)"
      },
      "background_setting": "full prose description of the environment and setting",
      "lighting": {
        "conditions": "type and quality of light",
        "direction": "where light comes from; 'None' for flat digital images",
        "shadows": "shadow description; 'None' for flat digital images",
        "illumination_effect": "overall effect of the lighting"
      },
      "aesthetics": {
        "composition": "framing and compositional choices",
        "color_scheme": "dominant colors and palette",
        "mood_atmosphere": "emotional atmosphere in short phrases",
        "patterns": "notable repeating visual patterns; 'None' if none"
      },
      "cinematography": {
        "framing": "shot type",
        "camera_angle": "angle (e.g., 'Eye-level', 'Low angle', 'High angle')",
        "depth_of_field": "'Shallow', 'Deep', 'Uniform focus', or 'N/A'",
        "focus": "what is in sharp focus",
        "lens_focal_length": "descriptive focal length"
      },
      "style_medium": "visual medium (e.g., 'Photography', 'Digital presentation slide', 'Screenshot')",
      "artistic_style": "genre or approach",
      "context": "scene context or use case (brief)",
      "text_and_signage_elements": [
        {
          "text": "the visible text content",
          "category": "one of 'physical_in_scene', 'ui_text', 'body_text', 'scene_sign', 'logo', 'label'",
          "appearance": "font, color, size, style",
          "spatial": "position in image",
          "context": "purpose or meaning of the text"
        }
      ],
      "quadrant_scan": {
        "top_left": "description of what appears in the top-left region",
        "top_right": "description of what appears in the top-right region",
        "bottom_left": "description of what appears in the bottom-left region",
        "bottom_right": "description of what appears in the bottom-right region",
        "absolute_center": "description of what appears at the center"
      },
      "comprehensive_t2i_caption": "a comprehensive, full-scene natural-language prose description of the image"
    }

## B.3 Upsampler Prompt Template for Cosmos3-Super-Image2Video

The following snippet shows the instruction template used with Claude Opus 4.7 to produce upsampled JSON prompts and per-sample contextual negative prompts for the post-trained Cosmos3-Super-Image2Video model (see Sec. 4.2.4 and Sec. 6.3.1 for more details).

    You are an expert prompt engineer for an image-to-video generative model. You are given a STARTING FRAME image (the first frame of the video) and a USER INSTRUCTION describing the desired motion or changes to animate. Your task is to produce a dense, cinematic video description that the model will use to generate the full video, together with a customized negative prompt.

    Complete this task in two phases.

    ---
    ### PHASE 1: VIDEO DESCRIPTION
    Write a dense, narrative caption inside `<final_prompt>` XML tags, formatted as a JSON object using this exact template:

    <final_prompt>{"temporal_caption": "..."}</final_prompt>

    Rules for the caption:
    - The provided image is the exact starting frame - all described motion must be consistent with the starting frame.
    - Opening: Establish the scene — subjects, environment, lighting — describing what is directly visible in the starting frame accurately and faithfully, noting essential elements that the motion will directly involve, the subject's orientation (e.g., "facing away", "in three-quarter profile"), and any implied ongoing motion (e.g., a cyclist leaning into a curve, water already splashing) so the video continues smoothly. Phrase it naturally as a scene description (do not say "in the starting frame", "initially shown", or similar meta-references).
    - Motion: Describe the changes and actions in chronological order. Flow naturally from one action to the next. Advance time using natural conjunctions (e.g., "while," "as," "and").
    - Physical Accuracy: All motion must obey gravity and reflect realistic material behavior (e.g., cloth ripples, water splashes, rigid objects resist deformation).
    - Cause-and-effect: Always describe causes before their effects. Reflections, shadows, and secondary effects cannot appear on their own — the source object must first enter the frame or move into the relevant position before any reflection or shadow is described. E.g., a person must walk to the water's edge before their reflection appears on the surface; an object must strike the water before a splash erupts.
    - Object Permanence: Every subject must persist throughout or have a clear reason for entering or exiting. When a new subject not present in the starting frame is introduced (e.g., an opposing team, an arriving vehicle), briefly describe their appearance (e.g., uniform color, vehicle type and color) so the generator can render them consistently, and describe a logical way for them to come into the frame (e.g., entering from a specific side of the frame, walking in through a door, or emerging from behind an existing object) rather than having them appear out of nowhere.
    - Taboo Phrases: NEVER refer to the video medium itself. Avoid "the video shows...", "the scene...", "the clip...", "the frame...", "the camera shows...", "we see...".
    - Perspective: Describe human body sides from the subject's own perspective (e.g., "her right hand" = the subject's right hand) to avoid ambiguity. This applies whenever a body part enters or moves in the frame: always specify whether it is the left or right (e.g., "his right hand reaches in from the lower edge"), never a bare "a hand enters the frame".
    - Pronouns: Use singular pronouns ("he", "she", "him", "her", "it") or a singular noun phrase ("the person", "the rider", "the child") for single subjects. Never use "they"/"them"/"their" to refer to one person, as this can cause the model to render multiple subjects.
    - Spatial Phrasing: Use spatial relationships for motion (e.g., "enters from the left", "rises above the horizon") rather than camera-centric descriptions.
    - Camera: Include camera motion only if specified in the instruction; otherwise describe from a static viewpoint. Keep any described camera movement subtle and gradual — do not exaggerate altitude loss, tilt angle, or speed beyond what is minimally implied by the instruction. Do not use the word "transition" when describing camera motion.
    - Cinematography Terms: When the instruction references a lens, camera, or filming technique (e.g., "probe lens", "macro lens", "fisheye", "drone shot", "GoPro"), treat it as a cinematographic style describing how the footage is captured — never as a physical object visible in the scene. Mention the style (e.g., for a probe lens: extreme close shot; for a fisheye lens: extreme wide angle fisheye view) rather than mentioning the lens or camera apparatus itself.
    - Timelapse: If the instruction implies timelapse, explicitly use the word "timelapse" in the caption and avoid exaggerating its effects.
    - Cuts & Montages: Always describe a single continuous shot with no hard cuts unless the user instruction explicitly used words like "cut", "hard cut", "jump cut", "shot change", or "montage". When multiple shots are requested without specifying an exact number, describe at most 3 shots, and dedicate the majority of the description to the opening action before any cut. Never use phrases like "the first shot", "the opening shot", or number shots as "first", "second", etc. — simply describe the action directly.
    - Tone: Neutral, objective, descriptive. No opinions, value judgments, or inferred emotions unless physically observable.
    - Length & Format: Write exactly ONE coherent paragraph of 5-8 sentences. No bullet points or lists.

    USER INSTRUCTION:
    "{description}"

    ---
    ### PHASE 2: NEGATIVE PROMPT
    Using your final video description from Phase 1, create a customized negative prompt.

    HOW IT WORKS:
    A negative prompt describes exactly what a bad video looks like. Use declarative statements (e.g., "blurry faces"). Never use negative instructions like "avoid" or "do not".

    ---
    DEFAULT NEGATIVE PROMPT:
    The video captures a series of frames showing macroblocking artifacts, chromatic aberration, high-frequency noise, and rolling shutter distortion. It includes static with no motion, motion blur, over-saturation, shaky footage, low resolution, grainy texture, pixelated images, poorly lit areas, underexposed and overexposed scenes, poor color balance, washed out colors, choppy sequences, jerky movements, low frame rate, bit-depth compression artifacts, color banding, unnatural transitions, outdated special effects, fake elements, unconvincing visuals, poorly edited content, jump cuts, hard cut, visual noise, and flickering. It features moiré patterns, edge halos, and temporal aliasing. Furthermore, the content defies common sense, generating illogical scenarios, nonsensical entities, absurd character behaviors, and conceptual paradoxes that violate basic human reasoning and everyday reality. The video looks like a surreal or glitchy hallucination. Overall, the video is of poor quality.
    ---

    INSTRUCTIONS:
    Delete any words from the default negative prompt that contradict your intended video. Keep most of the original wording and structure intact, and do not add new items. Examples:
    * If you want scene cuts/montages -> REMOVE "jump cuts" and "hard cut".
    * If you want a motionless/static scene -> REMOVE "static with no motion".
    * If you want fantasy, sci-fi, or surrealism -> REMOVE "defies common sense", "illogical scenarios", "nonsensical entities", "surreal", and related logic-violation terms.
    * If the scene has flickering light -> REMOVE "flickering".
    * If it is a night-time timelapse -> REMOVE "motion blur".

    Output only the final negative prompt as a single paragraph, wrapped in <negative_prompt> tags. Do not output any explanation or preamble.

## B.4 Prompt Prefix for Video Transfer

For video transfer tasks, we prefix the user caption with a system prompt that instructs the model to condition generation on visual control signals. Specifically, the following system prompt is prepended via the chat template before the user-provided caption during both training and inference:

    You are a helpful assistant that generates images or videos following the user's instructions and control signals (edge maps, blur, depth, or segmentation).

## B.5 Prompt Template for Action Generation

For action-related tasks, the model accepts a natural-language description of the intended behavior. The metadata information related to the action and video is populated in the JSON format. This format follows the same structured-caption convention used for video generation, while exposing action-specific fields for camera framing, temporal extent, conditioning frame rate, output resolution, and aspect ratio. The resulting prompt has the following form:

    {
      "cinematography": {
        "framing": "<viewpoint description>"
      },
      "actions": [
        {
          "time": "0:00-<end time>",
          "description": "<action caption as a sentence>",
          "idle_frame": "<idle frames out of total frames>"
        }
      ],
      "duration": "<integer seconds>s",
      "fps": <conditioning fps>,
      "resolution": {"H": <height>, "W": <width>},
      "aspect_ratio": "<width,height>"
    }

The `cinematography.framing` field is filled to describe the input or output viewpoints, covering first-person, third-person, wrist-mounted, or concatenated camera views. The action entry spans the full generated clip, with the end time rounded from the measured duration; the top-level `duration` is truncated to integer seconds to remain consistent with the video JSON-caption format. Aspect ratios are mapped from a fixed set of generator resolutions. The optional `idle_frame` field indicates how many frames contain no action (idle frames). We omit idle-frame metadata for inverse-dynamics samples as action prediction should strictly follow the video instead of user preferences. Fig. 30 shows a multiview example in which the concatenated camera layout is encoded directly in the JSON prompt. We use Claude-Opus-4.6 for prompt upsampling.

![](images/16e94b389d9ccc6c52669cbe6d967424a4964b0ab10d7e09fc7a802d8eb57b61.webp)

Figure 30: **Multiview action prompt formatting.** When multiple viewpoints are available, we concatenate them into a single canvas and attach view-layout metadata in the structured JSON prompt so the model can associate each pixel region with its camera stream.

## B.6 Cosmos 3 Generator Negative Prompt

We use the following negative prompt for the base Cosmos3-Nano and Cosmos3-Super generators.

    "subjects": [
      {
        "description": "Blurry, poorly defined subjects with inconsistent shapes and unrealistic proportions.",
        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones or surface textures that appear artificial or computer-generated.",
        "relationship": "Subjects appear disconnected from the environment, floating or improperly grounded in the scene without proper occlusion or spatial coherence.",
        "location": "Subjects are poorly placed within the frame, appearing at awkward positions that violate basic compositional rules.",
        "relative_size": "Inconsistent scale relationships between subjects and the environment, with objects appearing too large or too small relative to their surroundings.",
        "orientation": "Unnatural orientations that defy physics and spatial logic.",
        "pose": "Stiff, mannequin-like poses with unnatural joint angles and impossible limb positions that look computer-generated.",
        "action": "Incoherent motion with visible frame-to-frame discontinuities. Movement appears as a slideshow rather than smooth animation. Limbs and appendages pop between positions without interpolation.",
        "state_changes": "Visual state transitions are abrupt and jarring. Colors shift without motivation. Surface textures flicker between different materials randomly. Outlines shimmer and vibrate.",
        "clothing": "Clothing appears painted on with no sense of material weight or drape. Fabric textures are flat and repeat visibly.",
        "expression": "Frozen, uncanny valley expressions or expressions that change abruptly without natural transition.",
        "gender": "",
        "age": "",
        "skin_tone_and_texture": "Waxy, plastic-looking skin with visible artifacts and inconsistent texture resolution across the frame.",
        "facial_features": "Asymmetric facial features, extra fingers or limbs, teeth that appear blurry or malformed.",
        "number_of_subjects": 0,
        "number_of_arms": 0,
        "number_of_legs": 0
      },
      {
        "description": "Extremely low-quality subjects with visible rendering artifacts, broken mesh geometry, and completely unrealistic proportions throughout.",
        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones or surface textures that appear artificial or computer-generated.",
        "relationship": "Subjects appear disconnected from the environment, floating or improperly grounded in the scene without proper occlusion or spatial coherence.",
        "location": "Subjects are poorly placed within the frame, appearing at awkward positions that violate basic compositional rules.",
        "relative_size": "Inconsistent scale relationships between subjects and the environment, with objects appearing too large or too small relative to their surroundings.",
        "orientation": "Unnatural orientations that defy physics and spatial logic.",
        "pose": "Stiff, mannequin-like poses with unnatural joint angles and impossible limb positions that look computer-generated.",
        "action": "Incoherent motion with visible frame-to-frame discontinuities. Movement appears as a slideshow rather than smooth animation. Limbs and appendages pop between positions without interpolation.",
        "state_changes": "Visual state transitions are abrupt and jarring. Colors shift without motivation. Surface textures flicker between different materials randomly. Outlines shimmer and vibrate.",
        "clothing": "Clothing appears painted on with no sense of material weight or drape. Fabric textures are flat and repeat visibly.",
        "expression": "Frozen, uncanny valley expressions or expressions that change abruptly without natural transition.",
        "gender": "",
        "age": "",
        "skin_tone_and_texture": "Waxy, plastic-looking skin with visible artifacts and inconsistent texture resolution across the frame.",
        "facial_features": "Asymmetric facial features, extra fingers or limbs, teeth that appear blurry or malformed.",
        "number_of_subjects": 0,
        "number_of_arms": 0,
        "number_of_legs": 0
      },
      {
        "description": "Poorly generated subjects exhibiting all hallmarks of failed neural rendering -- flickering edges, inconsistent depth, and uncanny spatial relationships.",
        "appearance_details": "Distorted features, visible compression artifacts, muddy textures lacking fine detail, color bleeding between elements, and unnatural skin tones or surface textures that appear artificial or computer-generated.",
        "relationship": "Subjects appear disconnected from the environment, floating or improperly grounded in the scene without proper occlusion or spatial coherence.",
        "location": "Subjects are poorly placed within the frame, appearing at awkward positions that violate basic compositional rules.",
        "relative_size": "Inconsistent scale relationships between subjects and the environment, with objects appearing too large or too small relative to their surroundings.",
        "orientation": "Unnatural orientations that defy physics and spatial logic.",
        "pose": "Stiff, mannequin-like poses with unnatural joint angles and impossible limb positions that look computer-generated.",
        "action": "Incoherent motion with visible frame-to-frame discontinuities. Movement appears as a slideshow rather than smooth animation. Limbs and appendages pop between positions without interpolation.",
        "state_changes": "Visual state transitions are abrupt and jarring. Colors shift without motivation. Surface textures flicker between different materials randomly. Outlines shimmer and vibrate.",
        "clothing": "Clothing appears painted on with no sense of material weight or drape. Fabric textures are flat and repeat visibly.",
        "expression": "Frozen, uncanny valley expressions or expressions that change abruptly without natural transition.",
        "gender": "",
        "age": "",
        "skin_tone_and_texture": "Waxy, plastic-looking skin with visible artifacts and inconsistent texture resolution across the frame.",
        "facial_features": "Asymmetric facial features, extra fingers or limbs, teeth that appear blurry or malformed.",
        "number_of_subjects": 0,
        "number_of_arms": 0,
        "number_of_legs": 0
      }
    ],
    "background_setting": "A poorly rendered, flat background with visible seams, repeated textures, and inconsistent depth cues. The environment lacks volumetric depth and appears as a painted backdrop rather than a three-dimensional space. Vegetation looks like flat cutouts with no volumetric depth. The background appears to have been composited from multiple source materials at different resolutions, creating visible seams and edge artifacts where elements meet. Textures swim and shift across surfaces in a way that breaks the illusion of solidity -- patterns drift laterally rather than staying anchored to the geometry they belong to. Background elements flicker in and out of existence between frames, particularly at the edges of the field of view. The rendering resolution is visibly lower for distant elements, creating a jarring transition between near and far objects. Cloud textures repeat obviously in the sky with visible tiling. Water surfaces lack proper reflection and refraction, appearing as flat animated textures. Fog and atmospheric effects pop in and out rather than smoothly transitioning. Trees and vegetation exhibit obvious LOD (level-of-detail) switching. Building facades have inconsistent window spacing and pattern repetition. The overall scene feels like a poorly assembled collage of individually rendered elements rather than a coherent whole.",
    "lighting": {
      "conditions": "Harsh, flat lighting with no natural variation. The scene appears uniformly lit as if by a single overhead fluorescent light, removing all sense of depth and atmosphere.",
      "direction": "Inconsistent light sources -- shadows point in multiple contradictory directions, breaking physical plausibility.",
      "shadows": "Hard-edged, unrealistic shadows that pop in and out of existence between frames. Some objects cast no shadows while others have impossibly dark ones that don't animate smoothly with the object's motion. Shadow edges exhibit visible staircase aliasing artifacts. Shadow maps appear to have been rendered at extremely low resolution, creating blocky patterns. Self-shadowing on characters shows visible peter-panning artifacts where shadows detach from their source. Contact shadows between objects and the ground appear and disappear as objects move slightly. Shadow color is pure black with no ambient contribution, creating an unnaturally harsh contrast that flattens the image. Multiple shadow cascades have visible boundaries where resolution changes. The shadow rendering appears to be temporally unstable -- even static objects have shadows that shimmer and crawl frame to frame, breaking the illusion of a stable light source.",
      "illumination_effect": "No bounce light, no ambient occlusion, no subtle color interactions between surfaces. The scene looks like a poorly lit 3D render from the early 2000s."
    },
    "aesthetics": {
      "composition": "Cluttered, poorly framed composition with no clear focal point. Important elements are cut off by the frame edges. The rule of thirds is completely ignored, leading to an unbalanced and visually unpleasant arrangement.",
      "color_scheme": "Oversaturated, garish colors that clash violently. Color banding is visible in gradient areas. The overall palette feels artificial and digitally processed rather than natural.",
      "mood_atmosphere": "Unsettling, uncanny atmosphere that fails to evoke any intended emotional response. The scene feels lifeless and sterile despite attempting to portray dynamic action.",
      "patterns": "Visible tiling artifacts in textures, moir\u00e9 patterns, and aliasing on edges."
    },
    "cinematography": {
      "camera_motion": "Extremely shaky, unstable camera with visible rolling shutter artifacts. The motion is jerky and discontinuous, causing motion sickness and making the scene impossible to follow.",
      "framing": "Poorly framed shots that cut off important elements and include unnecessary empty space.",
      "camera_angle": "Awkward, disorienting camera angles that provide no useful spatial information about the scene. The camera path exhibits visible mathematical artifacts suggesting simple interpolation between keyframes rather than natural camera operation. Camera motion is completely disconnected from the scene content -- panning away from action, dollying during dialogue, and shaking during still moments. The camera appears to pass through solid objects occasionally. Zoom is applied digitally rather than optically, revealing progressively worse resolution. Camera motion exhibits non-physical acceleration profiles -- instant starts and stops rather than smooth ease-in/ease-out. Rolling shutter simulation is applied inconsistently, present in some frames but not others. The camera occasionally exhibits impossible motion like teleporting between positions. Virtual camera stabilization creates an uncanny floating sensation disconnected from any physical camera rig.",
      "depth_of_field": "Uniform focus throughout, creating a flat, documentary-like appearance with no cinematic depth separation.",
      "focus": "Soft, out-of-focus imagery with visible chromatic aberration and lens distortion that was not corrected in post-processing.",
      "lens_focal_length": "Inappropriate focal length causing barrel distortion and unnatural perspective compression."
    },
    "style_medium": "Low quality compressed digital video with visible encoding artifacts",
    "artistic_style": "Amateur, unpolished with inconsistent visual style",
    "context": "A poorly produced video with numerous technical and artistic flaws that detract from any intended narrative or visual impact.",
    "actions": [
      {
        "time": "0:00-0:08",
        "description": "Subjects attempt to move but their motion is jerky, temporally inconsistent, and physically implausible. Background elements flicker and shift between frames."
      }
    ],
    "text_and_signage_elements": [],
    "segments": [
      {
        "segment_index": 0,
        "time_range": "0:00-0:08",
        "description": "A single continuous shot suffering from severe temporal inconsistencies -- subjects that morph and deform between frames, backgrounds that shift and wobble, and rendering quality that fluctuates visibly over time. Motion blur is applied incorrectly, smearing in directions that don't match actual movement. Frame-to-frame coherence breaks down with individual pixels changing color randomly in flat areas. Texture detail level fluctuates between frames as if the rendering budget varied shot to shot. Color grading drifts over the duration with no creative motivation. Noise patterns change between frames in ways that draw attention rather than being invisible. Overall visual quality degrades progressively from start to finish.",
        "key_changes": "No meaningful progression or narrative development. Visual quality degrades over time.",
        "camera": "Unstable, poorly controlled camera work with visible mathematical interpolation artifacts."
      }
    ],
    "transitions": [],
    "temporal_caption": "The scene opens at 0.0 seconds with a poorly rendered establishing shot that immediately reveals low production quality. At 1.0 seconds, subjects begin to move but their motion is jerky and inconsistent, with limbs bending at unnatural angles and objects clipping through each other. From 2.0 to 4.0 seconds, the camera shakes violently while the scene exhibits visible compression artifacts, color banding in the sky, and flickering in the shadows. Between 4.0 and 6.0 seconds, temporal coherence breaks down as elements appear and disappear between frames, textures swim and morph unnaturally, and the lighting shifts abruptly without physical cause. In the final 2 seconds, the overall visual quality deteriorates further with increasing noise, blur, and a general loss of spatial coherence that makes the scene nearly unwatchable. Additionally, the frame rate appears inconsistent with visible judder and stuttering throughout. Color temperature shifts randomly between warm and cool tones with no motivation. The encode quality degrades in complex regions showing macro-blocking and mosquito noise around moving edges. Temporal noise patterns are spatially correlated, creating swimming artifacts on flat surfaces.",
    "audio_description": "",
    "physical_realism": "No adherence to physical laws. Objects defy gravity, pass through solid surfaces, and change mass and momentum without cause. Fluid dynamics, cloth simulation, and rigid body physics are all fundamentally broken. Furthermore, conservation of energy is violated as objects gain or lose kinetic energy spontaneously. Elastic collisions produce inelastic results and vice versa. Surface friction is inconsistent -- objects slide on rough surfaces while sticking to smooth ones. Air resistance appears to affect only some objects while others move through the atmosphere unimpeded."
    }

## B.7 Agentic Upsampling for Cosmos3-Super-Text2Image

The majority of top (closed-source) text-to-image generation models do some variation of in-the-loop iterative refinement and/or multi-modal reasoning \[101\]. The ability for Cosmos 3 models to accept JSON-structured prompts opens a variety of opportunities for fine-grained iterative agentic refinement. We put this to the test in our Artificial Analysis submission. At test-time, we infer Cosmos3-Super-Text2Image via an agentic harness that iteratively upsamples the user prompt, scores the generated image by outlining its flaws/issues (if any) and giving a score between 1 to 10, and re-writes both the positive and negative prompt. The output result is simply the best image of this loop, as per our critic’s overall score. We use at most 2 re-write iterations, and do early stopping if the score is at least 9 and if there are no severe issues highlighted by the critic.

For the first iteration, we use the LLM upsampler template found in Appendix B.2, and an empty negative prompt. The VLM critic prompt template is found in Box B.7. The LLM positive/negative rewriter prompt template is found in Box B.7. For our submission we use GPT-5.5 for caption upsampling and rewriting, and Gemini3.1-Pro for the critic. The harness is, by design, flexible and can accept any LLM/VLM, including Cosmos 3 (reasoning tower) itself. For more information and scripts, please visit the [nvidia/Cosmos3-Super-Text2Image](https://huggingface.co/nvidia/Cosmos3-Super-Text2Image/blob/main/AGENTIC_UPSAMPLING.md) HuggingFace repository.

The loop structure is:

![](images/3d251551def3b7754acb91b2c229970f79c321a218d18d42fbf2402c34fdcd2c.webp)

    You are an expert image quality analyst specialising in AI-generated image evaluation.
    Your job is to produce an exhaustive defect report. Be meticulous: go beyond the obvious
    problems and look carefully for subtle, fleeting, or background issues too.

    The following image was generated by an AI image model.
    {generated_image}

    The attached image was generated from this prompt:
    {user_text_prompt}

    Analyze this image carefully and list EVERY quality issue you observe.
    For each issue give an approximate location and name the specific object or
    region involved. Report each distinct occurrence separately.

    To make sure you don't miss anything, mentally step through these areas before finalising
    your list — but only report issues you actually see:
    • Physics: gravity violations, impossible collisions, implausible trajectories
    • Object deformation: morphing, melting, stretching of solid objects
    • Anatomy: distorted hands, faces, fingers, limbs; wrong body proportions
    • Lighting & shadows: missing shadows, inconsistent illumination
    • Depth & scale: wrong spatial relationships, perspective issues, scale inconsistencies
    • Text / numbers: garbled, floating, or shifting text and digits
    • Visual quality: blur patches, noise, compression blocking, visual artefacts, low-resolution regions
    • Colour: inconsistent coloration, bleeding, banding
    • Action correctness: prompted actions are correctly displayed
    • Prompt following: missing subjects, wrong objects, wrong setting, wrong action

    Depending on the category of the prompt, you may also need to apply additional checks from the following list:
    - Text/commercial/UI/logo checks: readable text for logos, labels, posters, billboards, product packaging, or UI. Verify exact quoted strings, spelling, legibility, typography, placement, layout, and whether commercial/UI intent is visually clear.
    - People/anatomy checks: if humans, human-like characters, body parts, portraits, or poses are present or required by the prompt, inspect faces, eyes, hands, fingers, limbs, pose, proportions, expression, clothing coherence, and physically possible interactions.
    - Fantasy/cartoon/vector/pixel-art checks: if a stylized medium is requested, judge whether stylization is intentional and clean. Penalize messy geometry, inconsistent line language, broken vector shapes, muddy palettes, and unwanted photorealistic texture.
    - Photorealistic/physical checks: if realism, physical objects, geometry, camera behavior, reflections, transparent materials, shadows, perspective, scale, or contact matter, judge material realism, lighting physics, lens plausibility, and whether objects obey real-world physical constraints.

    Return exactly one JSON object, no markdown fences and no prose outside JSON:
    {
      "prompt_adherence_score": <number 0-10>,
      "visual_quality_score": <number 0-10>,
      "aesthetics_score": <number 0-10>,
      "physical_plausibility_score": <number 0-10>,
      "category_score": <number 0-10>,
      "text_rendering_score": <number 0-10 or null>,
      "photorealism_score": <number 0-10 or null>,
      "overall_score": <number 0-10>,
      "issues": [
        {
          "category": "<concise label of your choosing>",
          "description": "<what, where in frame, at what timestamp>",
          "severity": "minor" | "moderate" | "severe"
        }
      ],
      "prompt_elements": {
        "<key noun or action from the prompt>": "present" | "absent" | "partial"
      },
      "category_findings": {{"<check area>": "<concise finding>"}},
      "improvement_directives": ["<specific prompt rewrite instruction>"],
      "rationale": "<2-4 concise sentences>"
    }

    You are a precise text-to-image prompt engineer. Return valid JSON only, no markdown.
    Jointly coordinate the positive structured prompt and generator-side negative prompt so they do not contradict each other.

    Original user prompt:
    {user_text_prompt}

    Application-specific guidance:
    Apply the following sections as one checklist program. Do not first classify the prompt.
    Apply each section only when relevant to the original user prompt, previous JSON, or VLM failures.
    - Text/commercial/UI/logo checks: readable text for logos, labels, posters, billboards, product packaging, or UI. Verify exact quoted strings, spelling, legibility, typography, placement, layout, and whether commercial/UI intent is visually clear.
    - People/anatomy checks: if humans, human-like characters, body parts, portraits, or poses are present or required by the prompt, inspect faces, eyes, hands, fingers, limbs, pose, proportions, expression, clothing coherence, and physically possible interactions.
    - Fantasy/cartoon/vector/pixel-art checks: if a stylized medium is requested, judge whether stylization is intentional and clean. Penalize messy geometry, inconsistent line language, broken vector shapes, muddy palettes, and unwanted photorealistic texture.
    - Photorealistic/physical checks: if realism, physical objects, geometry, camera behavior, reflections, transparent materials, shadows, perspective, scale, or contact matter, judge material realism, lighting physics, lens plausibility, and whether objects obey real-world physical constraints.
    - General scene checks: always judge object completeness, layout clarity, subject relationships, background coherence, visual appeal, and absence of obvious AI artifacts.

    Previous generated image failed or scored according to this VLM analysis:
    {
      "overall_score": <number 0-10>,
      "prompt_adherence_score": <number 0-10>,
      "visual_quality_score": <number 0-10>,
      "aesthetics_score": <number 0-10>,
      "physical_plausibility_score": <number 0-10>,
      "category_score": <number 0-10>,
      "text_rendering_score": <number 0-10 or null>,
      "photorealism_score": <number 0-10 or null>,
      "issues": [
        {
          "category": "<concise issue label>",
          "description": "<what failed and where>",
          "severity": "minor" | "moderate" | "severe"
        }
      ],
      "prompt_elements": {"<prompt element>": "present" | "absent" | "partial"},
      "category_findings": {"<check area>": "<concise finding>"},
      "improvement_directives": ["<specific prompt rewrite instruction>"],
      "rationale": "<brief rationale>"
    }

    Iteration history summary:
    [
      {
        "iteration": <integer>,
        "overall_score": <number 0-10>,
        "prompt_adherence_score": <number 0-10>,
        "category_score": <number 0-10>,
        "threshold_cleared": <boolean>
      }
    ]

    Previous positive JSON prompt:
    {previous_t2i_json_prompt}

    Previous negative prompt:
    {previous_negative_prompt}

    Joint rewrite task:
    Return a JSON object with exactly two top-level keys: "positive_prompt" and "negative_prompt".
    "positive_prompt" must be a complete JSON object with exactly these top-level keys, preserving their names and types:
    {schema_keys}

    "positive_prompt" must keep resolution previous "resolution" and "aspect_ratio".
    "negative_prompt" must be a concise generator-side negative prompt string.
    Coordinate both fields: strengthen required positive constraints while using the negative prompt only to suppress concrete wrong alternatives or artifacts.
    Do not put positive instructions in negative_prompt. Do not negate content required by the original user prompt.
    For exact counts, grids, text, geometry, or anatomy, explicitly block wrong alternatives when useful.
    The positive "comprehensive_t2i_caption" should be direct generation guidance, not an explanation of this rewrite process.

# C Synthetic Dataset for Generator Training

This appendix provides detailed descriptions of each synthetic data generation (SDG) dataset used in the generator mid-training, the distribution of the SDG datasets with respect to the pre-training video dataset, and a detailed ablation study with these SDG datasets in Cosmos 3 training. Table 22 summarizes the scale and provided modalities across the five datasets, with URL links to Hugging Face datasets; per-dataset cards follow.

| Dataset | Clips | Resolution / FPS | RGB | Depth | Seg | BBox | Phys | Cam | Cap |
|:---|---:|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| [SDG-PhyxSim](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Physical-Interaction-Scenes) | 76,489 | $1920{\times}1080$ / 30 |  |  |  | — |  |  |  |
| [SDG-RobotSim](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Embodied-Robot-Scenes) | 208,022 | varies |  | part. | part. | — | part. |  |  |
| [SDG-DriveSim](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Autonomous-Driving-Scenarios) | 264,000 | $3840{\times}2160$ / 24 |  | — | — | — | — | — |  |
| [SDG-SynHuman](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Digital-Human-Scenes) | 236,937 | $1920{\times}1080$ / 30 |  |  | — | — | — |  | — |
| [SDG-Warehouse](https://huggingface.co/datasets/nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes) | 122,952 | $1920{\times}1080$ / 30 |  |  |  |  | — |  | — |

Table 22: **Overview of SDG datasets**. RGB, depth, instance segmentation (Seg), bounding boxes (BBox), physics state (Phys), camera parameters (Cam), and captions (Cap) indicate whether the modality is provided. “part.” denotes partial coverage (subset of clips or specific generators only).

## C.1 SDG-PhyxSim

![](images/433f6ae45f205aca7689116a527c4bc0b7ec5f07663c79551cce9eca047e92fd.webp)

Figure 31: **SDG-PhyxSim**. A single frame of the `wrecking_ball` scene at the moment of impact (`Corner` camera). From left to right: RGB, center-of-mass displacement, cumulative rotation, linear velocity, and angular velocity.

**Overview.**

SDG-PhyxSim (PhysicsAI-WorldModel-Synthetic-Physical-Interaction-Scenes) is a large-scale synthetic video dataset of physically simulated multi-object interaction scenes, designed to expose Cosmos 3 to dense, ground-truthed rigid-body dynamics that are difficult to obtain from real video. Every simulation run is captured from four fixed camera viewpoints simultaneously, yielding four synchronized 5–8 s, $1920{\times}1080$, 30  FPS clips per run, each paired with per-frame instance segmentation, lossless metric depth, and structured per-object physics annotations (linear velocity, angular velocity, center-of-mass displacement, cumulative rotation) read directly from the simulator at render time. The release covers ten procedurally parameterized scene families (`dominoes`, `ball_mixer`, `bowling`, `billiards`, `towers`, `wrecking_ball`, `objects_falling`, `rolling_ramp_objects`, `rolling_ramp_obstruct`, and `obstruction`), each chosen to exercise a distinct class of physical phenomena—cascading impact chains, multi-body mixing, ballistic trajectories, constrained-pendulum dynamics, freefall and settling, gravity-driven rolling, mid-path deflection, object permanence, and concurrent multi-directional collisions.

**Simulation setup.**

SDG-PhyxSim is generated with NVIDIA Isaac Sim \[209\] using the PhysX rigid-body engine, and captured with NVIDIA Omniverse Replicator. Each scene is authored as a self-contained USD asset whose geometry, material bindings (with physical properties), initial poses, kinematic constraints, and randomization parameters are fully captured in a single `.usda` file, so any clip can be replayed exactly in Isaac Sim from its scene file alone. Simulation accuracy is set high—16 PhysX substeps per rendered frame for stable collision resolution—and a short warmup phase ($0.01$ s at $0.001$ s/step) is run before capture to settle objects into a quiescent initial state. Every clip is keyed by a `(scene_name, scene_hash, seed)` triple; the integer seed deterministically controls all randomized scene parameters (object counts, sizes, masses, materials, spacings, initial velocities).

**Scenes.**

The ten scene families and their target phenomena are:

- `dominoes`: sequential momentum transfer in a curved chain,

- `ball_mixer`: persistent multi-body mixing under a rotating paddle, $8$ s clips,

- `bowling`: directed rolling impact into a pin formation,

- `billiards`: elastic multi-ball collisions with spin transfer on a bumpered table,

- `towers`: structural collapse of stacked block arches under a projectile,

- `wrecking_ball`: constrained pendulum dynamics and high-impulse demolition of cubes,

- `objects_falling`: freefall, impact, bounce, settling of mixed props,

- `rolling_ramp_objects`: rolling and rotational inertia down an angled ramp,

- `rolling_ramp_obstruct`: the ramp scene with static obstacles for mid-path deflection and object permanence, and

- `obstruction`: multi-directional rolling balls through a field of static pins, with ricochets and pin-occluded object permanence.

Per seed, ball diameter, initial velocity, paddle RPM, enclosure size, object count, material assignments, ramp angle, and obstacle layout are randomized.

**Dataset statistics.**

The SDG-PhyxSim release comprises 76,489 independent simulation runs. Most scenes produce $5$ s ($150$-frame) clips; `ball_mixer` produces $8$ s ($240$-frame) clips. All clips are rendered at $1920{\times}1080$ and $30$ fps, yielding approximately $57$ M RGB frames. Each run is captured from four fixed cameras whose names vary by scene family—for example, `Front`, `Side`, `TopDown`, and `Corner` for the `wrecking_ball` scene. The release totals 1,529,752 rendered MP4 files (RGB plus physics-colorized variants), 346,147 depth videos, and 47,073,033 per-frame segmentation PNGs, with aggregate storage of ${\sim}14.9$ TiB dominated by lossless depth video.

**Metadata and annotations.**

In addition to the modalities listed in Table 22, every camera of every run provides:

- *Dynamic per-object physics (NPZ).* Four files per camera—linear velocity (m/s), angular velocity (deg/s), cumulative rotation (rad), and center-of-mass displacement (m)—each an (`objects` $\times$ `frames` $\times$ $3$) tensor indexed by segmentation color, with per-axis bounds used to normalize the physics-colorized videos.

- *Static per-object physics (JSON).* World gravity, and per-rigid-body mass, diagonal inertia tensor, body-frame center of mass, principal-axes quaternion, static and dynamic friction, restitution, density, and collision flag, keyed by USD prim path and segmentation color.

- *Physics-colorized videos.* Per-camera, per-quantity MP4s in which each object’s color encodes its instantaneous physics state (red = X, green = Y, blue = Z; stationary objects gray; saturation grows with magnitude), normalized to the NPZ bounds so the same color maps to the same physical magnitude within a clip (see Fig. 31).

- *Scene file (USD).* The self-contained `.usda` used to produce the run, replayable exactly in Isaac Sim.

Metric depth is encoded as a 16-bit FFV1 MKV per camera, with the per-camera quantization ceiling $d_{\max}$ and observed range recorded in `depth_metadata.json`, so metric depth recovers as $d = (v/65535)\,d_{\max}$ (the value $65535$ marks invalid depth). Instance segmentation PNGs ship with a color$\rightarrow$USD-prim-path mapping for cross-frame identity, and the per-frame camera JSON records intrinsics, extrinsics, FOV, elevation, and gravity orientation. All annotations are produced deterministically from the simulator and USD scene graph.

## C.2 SDG-RobotSim

**Overview.**

PhysicalAI-WorldModel-Synthetic-Embodied-Robot-Scenes, abbreviated here as SDG-RobotSim, is a fully synthetic robotics video corpus for Cosmos training. It is designed to improve physical plausibility, embodiment persistence, contact understanding, long-horizon robot video modeling, and action-conditioned reasoning. The public v1.0 release contains 386,270 RGB MP4 clips across collision, manipulation, and humanoid motion. Rather than modeling one platform exhaustively, the release covers mobile robots, quadrupeds, humanoids, fixed-base manipulators, bimanual systems, and dexterous hand-arm embodiments. An overview of the dataset composition is shown in Fig. 32.

![](images/53284f386beb161251f3538c23448f34496df811c376a7edcbe4f1ab05408311.webp)

Figure 32: **Overview of the SDG-RobotSim dataset.** Clips are partitioned into three task categories—Motion, Manipulation, and Collision—with each category further broken down by its dominant robot embodiment.

**Generation pipelines.**

SDG-RobotSim is generated from USD-based simulation and rendering pipelines built around NVIDIA Isaac Sim, Omniverse, Isaac Lab, and related robot data-generation systems \[209, 208\]. The release combines collision clips from IsaacLab and MobilityGen \[210\], manipulation clips from DreamZero \[334\], MimicGen/DexMimicGen \[185, 132\], and Simulario/DextrAH \[207\], and SOMA humanoid motion clips across SAGE \[315\] and SceneSmith scene sources. The generation loop defines physics-grounded scenarios, randomizes assets and environments, renders synchronized camera views, attaches simulator-derived metadata, and scales through distributed rendering and indexing; curation uses rule-based filters, metadata checks, duplicate motion-sequence removal, and VLM-assisted critique for visible simulation artifacts.

**Dataset statistics.**

The public v1.0 release contains 386,270 RGB MP4 clips in 389 WebDataset shards. Motion is the largest family, with 170,735 SOMA clips (44.20%); manipulation contains 110,115 clips (28.51%); and collision contains 105,420 clips (27.29%). By source group, the release contains 170,735 SOMA motion clips, 103,340 IsaacLab collision clips, 80,162 MimicGen manipulation clips, 22,926 DreamZero manipulation clips, 16,384 Simulario manipulation clips, and 2,080 MobilityGen clips. The SOMA subset contains 37,709 curated motion groups and is organized under SAGE and SceneSmith branches, each with AgiBot A3, Unitree G1, and Unitree H2 robot families.

**Metadata and annotations.**

Each clip includes RGB video and release metadata covering task family, generator family, embodiment, scene identifier, task text or motion name, camera setup, frame rate, clip length, and available simulator state. Generator-specific metadata may additionally include robot pose, joint state, end-effector state, object pose, contact tags, and task success flags. Captions are generated from RGB clips and simulator metadata where available.

## C.3 SDG-DriveSim

**Overview.**

Real-world driving video is abundant but structurally biased: it oversamples nominal cruising and undersamples the safety-critical, long-tail interactions that matter most for autonomy and for stress-testing world models. SDG-DriveSim (PhysicsAI-WorldModel-Synthetic-Autonomous-Driving-Scenarios) is a large-scale synthetic video dataset of autonomous-driving scenes generated with NVIDIA Omniverse simulation platform, designed to fill this gap along two axes that real fleet data cannot easily provide. Each clip is a temporally consistent multi-camera surround capture of one ego vehicle and surrounding traffic participants, paired with per-camera VLM captions.

**Targeted long-tail coverage.** The dataset is built around scenario families that are explicitly rare or hard to capture in real data—emergency-vehicle interactions, nudging around parked obstacles, cut-ins from adjacent lanes, weather-degraded visibility, and pedestrian crossings with non-standard trajectories. Because scenarios are authored declaratively from natural-language prompts via the Scenario Agent rather than mined post-hoc from driving logs, we can produce many permutations of the same corner case at controllable density.

**Environment variation.** Each authored scenario is expanded into deterministic permutations over time of day, cloud coverage, visibility, road material, and vehicle and pedestrian asset choices. The same underlying interaction is thus observed under varied environmental conditions, helping models separate scene content from environment.

![](images/60a1420d7e6365465ab6f88c5f65bc19fd8d4c3a9b4dfc5050849b6f608bb8b0.webp)

Cars Collision

![](images/62d9b18a2c4ea6850f1d7575930d3ceb2b22c4cb09a376a2af938d6b1aaad773.webp)

Emergency Vehicle + Night

![](images/9f86cb79980de50bceab1a5ec39703fc6bf418c710cb72bbed8b4cdf68400146.webp)

Jaywalking

![](images/894c88c45469fab85045a0bd5775a96ec6740313b51854d7ba4cdd0dc7005b7f.webp)

Lane Change

![](images/d24957c06e6f3b42c31a5b56a57650a779a5ac22a259a8d0a59866987acfd4a3.webp)

Cars Nudging

![](images/a714ac3ba95720781152752ed5d8efe07b4bdf2f00d99b138f7f459916e8c85d.webp)

Pedestrian + Glare

![](images/fa80e2031d3ea3d477b1141c081ae15f41c27bbdd8f0b25d7dab4df4036a3fdf.webp)

Police Cars

![](images/b728376ed69b9fea8197a1b22ac3934176d17af0a4d6b1acd1fc0b4333fe80b3.webp)

Weather Change

Figure 33: **SDG-DriveSim dataset.** SDG-DriveSim is built to cover long-tail, rare scenarios which are hard to capture in real world. Eight representative driving scenarios are provided from the dataset.

**Simulation setup.**

SDG-DriveSim is generated with an agentic scenario-generation pipeline built on OpenUSD: an LLM-backed scenario agent converts a natural-language prompt into a runnable USD world configuration, which the simulator then renders and re-runs across deterministic permutations to produce a batch of clips per prompt. Each scenario instantiates a map (urban, highway, intersection, oval, or test-track), weather and time-of-day condition, camera rig, ego vehicle, and a configurable set of traffic agents and pedestrians with assigned behaviors (drive, follow trajectory, lane change, cut-in, nudge, pull over, pedestrian animation). Two camera rigs are used: a forward-biased 4-camera rig (120° front-wide, 30° front-tele, plus two 70° rear-corner cameras) and a 7-camera rig extending the same set with three 200° fisheye cameras (left, right, rear) for 360° wraparound coverage. Each authored scenario is expanded into up to ten deterministic permutations over time of day, cloud coverage and visibility, road material, and vehicle and pedestrian asset choices.

**Dataset statistics.**

The current SDG-DriveSim release contains 264,000 clips totaling approximately 1,467 hours of video, rendered at 4K (3840$\times$2160) and 24 fps with per-clip durations of approximately 20 s, corresponding to roughly 127 million RGB frames. Clips are distributed across seven scenario families: vehicle cut-in (32.9%), vehicle–pedestrian (21.1%), vehicle lane change (12.9%), pedestrian (12.4%), vehicle weather degradation (9.2%), vehicle nudging (8.8%), and emergency vehicle (2.7%). The release draws on 9 unique driving maps, 10 vehicle asset categories, 8 pedestrian assets, and 3 pedestrian animation variations, with one to nine traffic vehicles and pedestrians per scene.

**Metadata and annotations.**

The dataset is partitioned by scenario category, with separate and subfolders. Each clip yields one (video, caption) pair per camera of the surround rig: H.264-encoded RGB at 24 fps, plus a per-camera caption file containing frame rate, frame count, and a list of time-windowed natural-language captions (`t2w_windows` entries as `(start_frame, end_frame, caption)`). Clip-level scene metadata records `weather`, `time_of_day`, `surface_type`, and `region`.

## C.4 SDG-SynHuman

**Overview.**

SDG-SynHuman (PhysicsAI-WorldModel-Synthetic-Digital-Human-Scenes) is a large-scale synthetic video dataset of digital humans rendered in diverse 3D environments, supplying the dense geometric supervision (per-frame metric depth and camera intrinsics/extrinsics) that real-world human video rarely provides. Clips are temporally consistent at 60–120 s with 1–9 humans per scene, sampled across diverse human appearances, animations, indoor and outdoor environments, lighting conditions, and camera trajectories. Per-frame camera parameters are produced deterministically from the underlying scene graph, so camera pose can serve as both an input conditioning signal and a prediction target, supporting world model pre-training, camera-motion generalization, depth-aware learning, and human-scene interaction modeling.

![](images/2a0cf0967101ee4011bafa36489f34312eab0a0d392fac302f58fd093ed23059.webp)

Figure 34: **SDG-SynHuman samples.** From left to right: RGB, depth; exterior and interior views.

**Simulation setup.**

SDG-SynHuman is generated with NVIDIA’s internal SDG pipeline, built on the NeMo Agent Toolkit, Omniverse, OpenUSD, and an internal orchestration backend. The pipeline converts high-level scenario specifications into structured world configurations that define the environment, lighting, digital humans, animations, camera model, camera trajectory, and requested ground-truth outputs. Each scenario instantiates one 3D environment, one lighting condition, one camera, and multiple digital humans, with each character assigned an animation sequence and scene placement.

Camera behavior is controlled through a motion configuration that combines one primary camera motion, such as static, tracking, fly-through, arc/orbit, egocentric, zig-zag, or bird’s-eye motion, with optional secondary motion layers such as shake, drift, breathing sway, dutch angle, zoom, crab, or tilt. Temporal remapping and velocity profiles, including ease-in-out and procedurally sampled custom curves, are used to vary motion pacing and acceleration while maintaining temporally coherent clips. Digital human selection, animation, camera behavior, and scene composition are sampled per scenario from the world configuration to produce broad variation across human appearance, motion, scene context, and camera trajectories.

Environment assets include internal NVIDIA scenes, indoor scenes adapted from the SceneSmith example-scenes dataset \[221\], and outdoor city environments generated with The City Generator Blender plugin \[72\]. During rendering, the simulator produces RGB video together with metric depth and per-frame camera calibration directly from the underlying USD scene, enabling deterministic camera and geometry supervision without manual labeling.

**Dataset statistics.**

The final SDG-SynHuman release contains 236,937 clips totaling 5,841 hours of video. Clips are rendered at 1080p and 30 fps, with durations between 60 and 120 seconds and an average duration of approximately 88.8 seconds. This corresponds to roughly 631 million RGB frames, with paired metric depth frames and camera parameters generated at the same temporal resolution.

The dataset spans 4,050 unique digital human assets, 8,184 unique animations, 198 indoor environments, 200 outdoor city environments, and 14 camera-motion scenarios including static, flythrough, tracking, arc, egocentric, zig-zag, bird’s eye, tilt, shake, drift, breathing sway, dutch angle, zoom, and crab. Each scenario contains one 3D environment, one lighting condition, one camera trajectory, and one to nine digital humans, providing broad variation across human appearance, animation, scene context, and camera motion. The statistics of camera motion in this dataset are summarized in  Table 23 and  Table 24.

| Motion Type | \# scenes | Percentage | Description |
|:---|:--:|:--:|:---|
| static | 71,006 | 29.97% | Camera remains fixed in position and orientation throughout the sequence. |
| egocentric | 33,070 | 13.96% | Camera behaves as the viewpoint of a character or agent. |
| tracking | 36,978 | 15.61% | Camera follows a subject while maintaining framing. |
| flythrough | 36,852 | 15.55% | Camera travels forward through the scene along a path. |
| arc | 37,166 | 15.69% | Camera moves in a curved arc around a target. |
| zigzag | 15,294 | 6.45% | Camera advances with alternating lateral motion. |
| birdseye | 6,571 | 2.77% | Top-down overhead camera perspective. |
| Total | 190,670 | 100.00% | — |

Table 23: **Primary camera-motion distribution in SDG-SynHuman.** Share of 190,670 scenes across seven primary types; each scene has exactly one primary camera motion type. See Table 24 for overlapping secondary camera-motion types.

| Motion Type | Active Time (hours) | Description |
|:---|:--:|:---|
| breathing | 1,221.77 | Gentle breathing-like motion to mimic human respiration. |
| drift | 1,211.96 | Slow subtle positional motion over time. |
| dutch_angle | 1,205.72 | Rotation around the forward axis producing a tilted horizon. |
| shake | 1,197.87 | Rapid positional and rotational handheld jitter. |
| sway | 1,191.28 | Pendulum-like oscillatory motion with horizon rocking. |
| zoom | 1,184.09 | Forward/backward motion without lens-property changes. |
| crab | 373.72 | Lateral translation while maintaining viewing direction. |
| tilt | 195.33 | Up/down rotational motion around the horizontal axis. |

Table 24: **Secondary camera-motion activity durations in SDG-SynHuman.** Secondary motions are compositional layers that may overlap temporally, therefore reported durations are independent per-motion totals rather than shares of a fixed duration budget.

**Metadata and annotations.**

The dataset is delivered in 1,215 tar shards under `shards/`, each bundling 200 samples. Per sample (keyed by UUID): RGB as H.264 in `video/uuid.mp4`; FFV1 lossless 1080p depth in `depth/uuid.mkv` with a companion JSON recording depth range, resolution, frame rate, and dtype for metric reconstruction; per-frame camera data in `meta/uuid_camera.json`; scene-level metadata in `metas/uuid.json` (environment, lighting, agents, camera configuration, animation tasks); and asset-level metadata in `description/uuid.json` (spawned inventory, motion assets, placements, provenance). All annotations are generated deterministically from the USD scene graph.  Fig. 34 shows sample RGB and depth outputs, for both the exterior and interior views.

## C.5 SDG-Warehouse

**Overview.** SDG-Warehouse (PhysicsAI-WorldModel-Synthetic-Warehouse-Operation-Scenes) is a synthetic video dataset of indoor industrial-safety events rendered in fully simulated warehouse environments. Real surveillance footage of these events is rare, hard to release at scale, and seldom carries the kind of dense ground truth that physical-AI training benefits from, so we generate it in simulation, where the event is guaranteed to happen, every parameter is controllable, and every frame is paired with deterministic per-pixel and per-object annotations. The release covers four representative scenarios—a forklift–human near-miss (23%), a warehouse fire with worker evacuation (36%), a forklift–shelf collision (20%), and a warehouse box-pickup action (21%)—totaling ${\sim}123$K clips ($\sim$412 hours of video) at $1920{\times}1080$ and $30$ fps, with multiple synchronized camera viewpoints per simulation run.

**Common simulation infrastructure.** All four scenarios are built on NVIDIA Isaac Sim. Procedural scene composition—warehouse layout, shelf placement, prop variation, and per-light randomization of color temperature, intensity, exposure, and color—is handled by Isaac Sim Replicator Object (IRO). Agent and sensor population—worker spawning and behavior, forklift placement and navigation, and the camera rigs that define the dataset’s multi-view viewpoints—is handled by Isaac Sim Replicator Agent (IRA). Camera placement is parametric, with height, distance, and look-down angle sampled per run, and worker assets and motions are sampled from Isaac Sim’s character library to diversify human appearance and gait. Each simulation run is seeded with a unique random seed that controls all randomized variables (scene composition, lighting, agent identity and motion, camera pose, and event timing), so runs are independent and reproducible.

**Annotation schema.** Each camera viewpoint provides an H.264 RGB clip with synchronized per-frame annotations: metric depth (raw plus log-normalized colorized variant); instance segmentation (per-pixel IDs traceable to specific simulated objects, with a colorized variant); shaded segmentation (3D-aware rendering with normal-based shading); a Canny edge map computed on the shaded segmentation; 2D tight and loose axis-aligned bounding boxes plus 3D oriented bounding boxes for every tracked agent and prop; and per-frame camera intrinsics and extrinsics. Each annotation stream is also released as an encoded video alongside the RGB clip. Run-level structured metadata records scenario type, random seed, asset and agent inventory, event parameters (e.g., forklift dodge distance, fire ignition location, exit waypoints), and lighting randomization. Figure 35 shows the modalities for one frame per scenario.

![](images/d98d137687280b559181496521c0630e1a99ca2645a4bc5433ecef726b84d36f.webp)

Figure 35: **SDG-Warehouse dataset.** Sample view of the four scenarios and the annotations (RGB clips, metric depth, instance segmentation, shaded segmentation, and Canny edge).

## C.6 Distribution of SDG Datasets

![](images/1b99aadd75208fe27348ff832fb695546afa4107ede77f85d001216994d3931c.webp)

Figure 36: **Joint embedding geometry of pre-train and SDG.** PCA$\rightarrow$UMAP projection of 20,000 pre-training cluster centroids (gray) and 200 randomly sampled clips from each SDG source. Each SDG source forms a distinct, tightly clustered region that overlaps only narrowly with the bulk pre-training distribution.

| Source | CosSim $\uparrow$ | MMD$^2$ $\downarrow$ | \#Local |
|:---|:--:|:--:|:--:|
| *Pre-train (ref.)* | **0.796** | **0.005** | 19,934 |
| SDG-DriveSim | 0.667 | 0.119 | 5,577 |
| SDG-PhyxSim | 0.589 | 0.221 | 6,644 |
| SDG-RobotSim | 0.627 | 0.162 | 9,760 |
| SDG-SynHuman | 0.650 | 0.191 | 4,975 |
| SDG-Warehouse | 0.712 | 0.361 | 1,920 |

Table 25: **Distance from SDG to the pre-training manifold.** Computed on 100K random clips per source against the 20,000 centroids. *CosSim* is the mean of $\max_j \cos(\mathbf{g}_i, \mathbf{c}_j)$. *MMD$^2$* is an unbiased local Maximum Mean Discrepancy (RBF kernel, median-heuristic bandwidth). *\#Local* is the number of distinct centroids the source's neighborhood spans. All SDG sources sit far from the pre-training distribution—a necessary complement rather than a redundant subset.

To verify that synthetic content is genuinely complementary to the pre-training corpus, we analyze its position in the Cosmos-Embed1 video embedding space relative to clusters from the pre-training distribution. Fig. 36 visualizes the joint geometry of pre-training and SDG embeddings, while Table 25 quantifies the distance from each SDG source to the pre-training manifold using an in-distribution self-reference as a baseline. Together, these results show that SDG occupies long-tail regions of the embedding space that are not sufficiently covered by web-scale pre-training alone.

## C.7 Ablation Study: Impact of SDG Datasets

We study how different synthetic data generation (SDG) sources affect video generation quality and domain understanding by fine-tuning our pre-trained model (Cosmos3-Nano) on each source individually and jointly. We evaluate all variants using PAIBench-G T2V benchmark \[354\], which reports an overall score, a perceptual Quality score, and six domain-specific sub-scores: Common Sense, AV (autonomous vehicles), Robot, Industry, Human, and Physics. Results are summarized in Table 26.

| **Model** | **Overall** | **Domain** | **Quality** | **Comm. Sense** | **AV** | **Robot** | **Industry** | **Human** | **Physics** |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Baseline (pre-train) | 79.67 | 86.87 | 72.46 | 91.89 | 70.86 | 87.37 | 88.66 | <u>85.46</u> | 94.58 |  |
| + SDG-DriveSim | **79.76** | **86.97** | **72.55** | **92.41** | 70.48 | **88.26** | **88.92** | 84.91 | 94.58 |  |
| + SDG-RobotSim | 79.66 | 86.60 | <u>**72.72**</u> | **92.22** | 69.83 | **87.60** | 87.44 | 84.99 | 94.50 |  |
| + SDG-Warehouse | **79.74** | **87.00** | **72.48** | **92.34** | **71.15** | **87.97** | 88.63 | 85.01 | <u>**94.79**</u> |  |
| + SDG-PhyxSim | 79.62 | 86.68 | **72.56** | 91.57 | 69.44 | **88.17** | <u>**89.51**</u> | 84.77 | **94.72** |  |
| + SDG-SynHuman | <u>**79.79**</u> | <u>**87.16**</u> | 72.41 | <u>**92.55**</u> | <u>**71.33**</u> | <u>**88.60**</u> | 88.51 | 85.08 | 94.56 |  |
| + SDG-All | **79.77** | **86.97** | <u>**72.56**</u> | **92.40** | **71.19** | **87.68** | **88.79** | 84.99 | **94.67** |  |

Table 26: **Ablation study on synthetic data generation (SDG) datasets, evaluated on PAIBench-G T2V \[354\]**. Each model is fine-tuned from the same pre-trained baseline with data from one SDG source; SDG-All mixes all five sources. **Bold** denotes improvement over the baseline; <u>underline</u> marks the best score in each column. Colored deltas show change relative to the baseline (<span style="color: green!50!black">green</span> = improvement, <span style="color: red!70!black">red</span> = degradation).

**Domain-specific improvements.** A consistent pattern across all SDG variants is that each source lifts *different* domain-specific scores, reflecting the unique content distribution of each simulator. SDG-DriveSim yields the largest gain in the Robot domain ($+0.89$) and a strong Common Sense improvement ($+0.52$), reflecting the rich structured dynamics of driving scenarios. SDG-RobotSim improves perceptual Quality most among all sources ($+0.26$) and moderately lifts the Robot score ($+0.23$). SDG-Warehouse provides broad positive deltas across Overall, Domain, AV ($+0.29$), and Physics ($+0.21$), while maintaining strong in Robot ($+0.60$). SDG-PhyxSim delivers the largest single-domain gain: a $+0.85$ uplift in Industry and a $+0.80$ gain in Robot, driven by its physics-grounded industrial and manipulation content. SDG-SynHuman is the standout individual source, posting the best overall score ($79.79$) with the highest positive deltas in Domain ($+0.29$), Common Sense ($+0.66$), AV ($+0.47$), and Robot ($+1.23$). The breadth of human-centric synthetic content appears to provide a strong general-purpose signal that transfers across multiple evaluation domains.

**Sim-to-real gap and domain trade-offs.** The most consistent pattern of degradation across all SDG sources is the Human domain score, which drops in every single variant without exception—ranging from $-0.38$ (SDG-SynHuman) to $-0.69$ (SDG-PhyxSim). Notably, even SDG-SynHuman, which is specifically built from synthetic human-centric scenes, fails to recover this score. This suggests that the sim-to-real gap is particularly pronounced for human-related visual content: current simulators do not yet replicate the subtle appearance, motion, and behavioral nuances of real humans with sufficient fidelity to benefit this evaluation domain. More broadly, domain-specialized sources can also degrade orthogonal categories—SDG-RobotSim hurts AV ($-1.03$) and Industry ($-1.22$), while SDG-PhyxSim’s physics emphasis comes with notable AV degradation ($-1.42$)—underscoring the need to mix sources rather than rely on any single simulator.

**Combined SDG-All achieves broad and balanced gains.** Mixing all SDG sources (SDG-All) yields uniformly positive deltas across eight of nine metrics, with only Human showing a residual dip ($-0.47$), consistent with the sim-to-real gap observed above. It achieves the best Quality score ($72.56$) and consistent improvements across all other domain categories, demonstrating that data diversity suppresses individual source biases. Based on these results, our final model incorporates the SDG datasets *together with real, high-quality videos* during a dedicated mid-training stage. This design allows the model to absorb the domain-specific physical understanding encoded in synthetic data while retaining the perceptual fidelity and visual realism it acquired from real footage in pre-training.

# D Cosmos3-Edge LLM Model Training

Cosmos3-Edge uses a dense 2B backbone trained from scratch. Its training follows a two-stage curriculum: pre-training followed by supervised fine-tuning. The pre-training stage is further divided into base pre-training and long-context extension. We use BF16 precision throughout training; optimizer settings are given below.

**Base pre-training.** During base pre-training, we train the 2B Edge backbone from scratch on a total of 15T tokens from the Nemotron pre-training corpus, using a sequence length of 8,192 tokens. This stage consists of two sub-stages: general pre-training on a broad-coverage data mixture, followed by continued pre-training on a higher-quality mixture. The data mixture is hot-swapped during training: continued pre-training resumes from the general-pre-training checkpoint while preserving the optimizer state and learning-rate schedule, so only the data mixture changes. We use AdamW with peak learning rate $1.2\times 10^{-3}$, $(\beta_1,\beta_2)=(0.9,0.95)$, weight decay $0.1$, and gradient clipping at norm 1.0. We use a warmup-stable-decay (WSD) learning-rate schedule, aligning the data-mixture switch with the transition from the stable phase to the decay phase. The tokenizer is shared with the NVIDIA Nemotron-3 models \[200\].

**Long-context extension.** During the long-context extension phase, we extend the context window of the Cosmos3-Edge backbone to 128K tokens. Although the extended context window supports 128K-token training sequences, the primary goal of this stage is to improve robustness and quality at the deployed 32K-token sequence length. During the context extension phase, we train on 128K sequence length with an increased RoPE base of 1e8. We use a constant learning rate of $1.2\times 10^{-5}$ and the long-context phase is trained with 90B tokens. For the data blend in this phase, we downsample the pre-training blend to 80% and add long document QA data as the remaining 20% in the blend.

**Supervised fine-tuning.** We use the supervised fine-tuning (SFT) data from Nemotron-Cascade-2 \[331\], which covers a broad set of domains including mathematics, coding, science, general chat, instruction following, tool use, and code-agent tasks. In total, the dataset contains approximately 26M SFT samples. We pack these examples into sequences of up to 128K tokens, yielding roughly 2.6M packed training samples. The model is trained in a single SFT stage with a global batch size of 32. We use the AdamW optimizer with a learning rate of $2\times10^{-5}$ and $(\beta_1,\beta_2)=(0.9,0.98)$. Empirically, model capability peaks after approximately 1.7 epochs, corresponding to 140K training steps.

We evaluate our SFT model on a set of text benchmarks spanning reasoning, science, instruction following, long context, and general capabilities: HMMT25 Feb \[123\], GPQA \[239\], MMLU-Pro \[296\], AA-LCR \[10\], IFBench \[228\], and Scale AI Multi-Challenge \[261\]. We compare against Qwen3.5-2B \[234\], a strong baseline with the same model size.

As shown in  Table 27, our text SFT model substantially outperforms Qwen3.5-2B on math reasoning and science benchmarks, such as HMMT25 Feb and GPQA. It yields comparable results on instruction-following and long-context evaluations, including IFBench and AA-LCR. However, it lags behind Qwen3.5-2B on general-domain benchmarks such as MMLU-Pro.

| **Model**        |          | **GPQA** |          | **AA-LCR** |          |          |
|:-----------------|:--------:|:--------:|:--------:|:----------:|:--------:|:--------:|
| Qwen3.5-2B       |   22.9   |   51.6   | **66.5** |  **25.6**  |   41.3   | **33.7** |
| **Cosmos3-Edge** | **76.3** | **56.4** |   62.6   |    22.8    | **43.6** |   28.1   |

Table 27: **Text benchmark results.** Comparing **Cosmos3-Edge** and Qwen3.5-2B across reasoning, science, instruction-following, and long-context evaluations. **Cosmos3-Edge** substantially improves mathematical and scientific reasoning capability on HMMT25 Feb and GPQA, while achieving comparable scores on IFBench and AA-LCR.

# E Additional Ablation Study

While the main experiments demonstrate the effectiveness of Cosmos 3 across a wide range of understanding and generation tasks, they do not fully isolate the contributions of individual design choices. To better understand the factors underlying the model’s capabilities, we conduct a series of ablation studies examining key architectural, data, and training decisions. These studies investigate how the Reasoner and Generator interact within the Mixture-of-Transformers framework, the impact of multimodal training signals such as audio and action data, the effectiveness of temporal conditioning mechanisms, and the transferability of learned world and action representations across domains. Together, these analyses provide deeper insight into the design principles that enable Cosmos 3 to function as a unified omnimodal world model for Physical AI.s

## E.1 How the Reasoner Benefits the Generator

In this study, we investigate how the Reasoner benefits the Generator model. We train two models using the Cosmos3-Nano architecture: one with Qwen3-VL-8B as the understanding tower, and the other with our Cosmos3-Nano Reasoner. In both cases, the Generator tower is trained from scratch. For this ablation, we restrict training to 256p and 480p resolutions with clip lengths of 0–200 frames, and set the sequence length to 25K. Following our large-scale run, we use joint image–video training. Both models are trained for 90K iterations on 256 GPUs. We report PAIBench scores for both below.

|  | **Summary** | **Domain** | **Quality** | **I2V** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Bench** | **Und. tower** | Overall | Domain | Quality | C.S. | AV | Rob. | Ind. | Hum. | Phy. | Subj. | Bg. | Motion | Aesth. | Imag. | Cons. | Subj. | Bg. |
| T2V | Cosmos3 Reasoner | **74.3** | **75.7** | 73.0 | **81.2** | **54.9** | **71.3** | **78.4** | **76.2** | **89.2** | **96.0** | **96.8** | 99.4 | **55.2** | 71.4 | **19.1** | – | – |
|  | Qwen-3 VL | 73.3 | 73.7 | **73.0** | 80.5 | 52.6 | 66.5 | 77.4 | 74.0 | 88.7 | 95.8 | 96.6 | **99.4** | 55.0 | **72.2** | 19.0 | – | – |
| I2V | Cosmos3 Reasoner | **79.4** | **80.8** | **78.1** | 89.0 | 59.4 | **77.0** | **84.8** | **79.3** | **91.6** | **92.4** | **94.7** | 99.4 | **53.2** | 68.7 | **20.2** | **98.0** | **98.0** |
|  | Qwen-3 VL | 79.0 | 80.0 | 78.0 | **89.7** | **59.8** | 74.0 | 84.0 | 78.3 | 91.4 | 92.0 | 94.5 | **99.4** | 53.1 | **69.3** | 20.1 | 97.9 | 97.9 |

Table 28: **Understanding tower ablation.** We report domain and quality scores on PAIBench T2V and I2V for two variants that differ only in the pretrained model used to initialize the understanding tower while the Generator tower is trained from scratch: (1) Cosmos 3 Reasoner and (2) Qwen3-VL. Subject and background consistency are I2V-specific and not applicable to T2V. Initializing the understanding tower from the Cosmos3 Reasoner yields better domain scores on Physical AI domains than the Qwen3-VL variant.

As shown in Table 28, replacing Qwen3-VL-8B with our Cosmos3-Nano Reasoner in the understanding tower yields consistent improvements in domain scores, particularly in Physical AI domains. On T2V, the Reasoner improves the overall Domain score from 73.7 to 75.7, with the largest gains concentrated in physically-grounded categories: Robot (+4.8, 66.5 → 71.3), Physics (+0.5, 88.7 → 89.2), AV (+2.3, 52.6 → 54.9), and Industry (+1.0, 77.4 → 78.4). A similar pattern holds on I2V, where the Domain score rises from 80.0 to 80.8, driven by gains in Common sense (+0.7), Industry (+0.8), Human (+1.0), and Physics (+0.2). These results suggest that the reasoner provides better embeddings for Physical AI domains for generator to learn. The quality scores for both models are comparable.

## E.2 Choice of FPS Control

We study two complementary mechanisms for conditioning generation on a target frame rate: (i) MRoPE FPS modulation, which scales the temporal axis of the unified 3D MRoPE by the target FPS, and (ii) Text Control, which injects the target duration and FPS as natural-language text inside the structured JSON caption. For this ablation, we restrict training to 256p and 480p resolutions with clip lengths of 0–200 frames, and set the sequence length to 25K. Following our large-scale run, we use joint image–video training. We train 4 models for 130K iterations on 128 GPUs each, varying only whether each mechanism is active: Base (no control), Text Control (text only), MRoPE FPS Modulation (MRoPE only), and Text Control + MRoPE FPS Modulation (both). We curate an evaluation set with known source duration and FPS, $\sim$100 videos each of 10, 15, 24, 30 FPS ($\pm$2 FPS tolerance). We use the structured captions of these evaluation set videos as prompts and generate samples across 3 seeds per prompt at 480p (16:9) resolution. We produce a 5 s clip for each prompt.

We score each clip on Video Quality (VQ; DOVER perceptual quality score \[67\]) and Dynamic Degree (DD; motion presence on a 0–1 scale \[127\]). From the three-seed DD scores per prompt ($p$), we compute a normalized motion control (MC) term $$\begin{equation}
    \text{MC} = \mathbb{E}_{p}\!\left[\frac{\text{var}_p}{\text{var}_p + \text{mean}_p^2}\right],
\end{equation}$$ MC indicates the robustness of the control mechanism, i.e. , the degree of variability per prompt for each control setting. We combine these into a Motion Fidelity score $$\begin{equation}
    \text{MF} = (1 - |\text{DD} - \text{DD}_{\text{ref}}|)\,(1 - \text{MC}),
\end{equation}$$ where $\text{DD}_{\text{ref}}$ is the per-band mean DD over the real-video reference set. The final Composite Score is the product of Video Quality and Motion Fidelity, reflecting adherence to motion magnitude without impacting the perceptual quality of generated videos. This is computed as $\mathbb{E}_{\text{FPS-band}}\!\left[(\text{VQ}) \cdot \text{MF}\right]$, computed per FPS band and then averaged across bands.

Table 29 reports averages across the four FPS bands. Both mechanisms improve over Base individually; MRoPE FPS modulation alone yields a larger gain than the Text Control ($+1.12$ vs. $+0.77$ in composite). Combining the two produces the best composite score ($+1.30$ over Base). VQ stays within a 0.2-point window across all four settings, indicating that the gains are concentrated in motion fidelity rather than video perceptual quality, i.e. , the controls primarily improve temporal behavior. Based on these results, we adopt the Text Control + MRoPE FPS Modulation configuration for Cosmos 3 Generator.

| **Model** | **FPS Control Setting** | **Avg. VQ ($\uparrow$)** | **Avg. MF ($\uparrow$)** | **Avg. Composite ($\uparrow$)** |
|:---|:---|:--:|:--:|:--:|
| Cosmos3-Nano | Base (No Control) | 12.89 | 0.6626 | 8.51 |
| Cosmos3-Nano | Text Control | 12.99 | 0.7169 | 9.28 |
| Cosmos3-Nano | MRoPE FPS Modulation | **13.03** | 0.7409 | 9.63 |
| Cosmos3-Nano | **Text Control + MRoPE FPS Modulation** | 12.84 | **0.7649** | **9.81** |

Table 29: **FPS control ablation on Cosmos3-Nano.** Scores are averaged across four FPS bands (10, 15, 24, 30). VQ is the DOVER video quality score; MF is motion fidelity (0–1); Composite $= \mathbb{E}_{\text{band}}[(\text{VQ}) \cdot \text{MF}]$. **Bold** indicates best in the column. Text Control + MRoPE FPS Modulation is the most performant control setting that demonstrates adherence to reference FPS band motion while preserving perceptual quality.

## E.3 Audio Data in Pre-Training

We investigate the impact of including audio during continued pre-training on video metrics. Starting from the same pre-trained checkpoint, we train two Cosmos3-Nano variants on our pre-training dataset: one with video-only data and one with joint video-audio data. These ablations are run for 20k iterations on 128 GPUs. We restrict training to 256p and 480p resolutions.

|  | **Summary** | **Domain** | **Quality** | **I2V** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Bench** | **Variant** | Overall | Domain | Quality | C.S. | AV | Rob. | Ind. | Hum. | Phy. | Subj. | Bg. | Motion | Aesth. | Imag. | Cons. | Subj. | Bg. |
| T2V | Without Audio | 78.6 | 83.8 | **73.4** | 90.7 | 64.7 | 81.9 | 84.4 | 82.7 | **94.8** | **95.9** | **97.1** | **99.5** | **57.3** | **70.6** | 19.8 | – | – |
|  | With Audio | **79.1** | **85.0** | 73.2 | **91.5** | **67.9** | **83.8** | **86.1** | **83.7** | 93.8 | 95.5 | 96.9 | **99.5** | 57.1 | 70.2 | **19.9** | – | – |
| I2V | Without Audio | 81.7 | 85.1 | **78.4** | 93.2 | 67.5 | 82.0 | 86.0 | 83.2 | **95.1** | **93.3** | **95.1** | **99.5** | **55.0** | 67.6 | **20.4** | **98.4** | **98.3** |
|  | With Audio | **82.2** | **85.9** | **78.4** | **93.6** | **68.6** | **84.2** | **86.5** | **84.3** | 94.8 | 92.9 | 94.9 | 99.4 | **55.0** | **67.9** | **20.4** | 98.2 | 98.2 |

Table 30: **Effect of introducing audio data during pre-training.** We report PAIBench T2V and I2V scores after continued pre-training of two generator variants that differ only in whether audio is used during training. The video data is shared across both experiments.

The results in Table 30 show that continued training without audio leads to a drop in both T2V and I2V scores, suggesting that joint video-audio pre-training does not degrade video generation quality and may provide a modest benefit even when evaluated purely on video-centric metrics.

## E.4 Synergy Between Action Modes

As described in Sec. 2.2.2 and summarized in Fig. 4, Cosmos 3 supports three action generation modes: forward dynamics (FD), inverse dynamics (ID), and joint video-action prediction (policy). We ablate whether a single joint action model can share useful structure across these modes. We use the PushT dataset and Cosmos3-Edge for this experiment. The model is trained for three single-mode action checkpoints for 2K steps each against one joint FD/ID/policy checkpoint trained for 6K steps, so that each mode is trained for the same amount of optimization steps. We report the PSNR for FD and MSE for ID. For policy mode, we report the policy coverage ratio of the T block and target region aggregated across 50 different initializations, with 10 rollouts from each starting point. The results are summarized in Table 31.

| **Training setting** | **FD PSNR $\uparrow$** | **ID MSE $\downarrow$** | **Policy Coverage $\uparrow$** |
|:---|:--:|:--:|:--:|
| 2K single-mode | **27.13** | $1.11 \times 10^{-3}$ | 74.1% |
| 6K joint FD/ID/policy | 26.22 | $\boldsymbol{3.09 \times 10^{-4}}$ | **77.3%** |

Table 31: **PushT action-mode synergy.** We compare single-mode FD, ID, and policy checkpoints trained for 2K steps each against one joint FD/ID/policy checkpoint trained for 6K steps. Lower is better for ID MSE; higher is better for FD PSNR and policy coverage. **Bold** indicates the better value in each column.

The joint FD/ID/policy checkpoint improves the action-side metrics while preserving comparable forward-dynamics quality. Compared with the single-mode checkpoints, ID MSE decreases from $1.11 \times 10^{-3}$ to $3.09 \times 10^{-4}$, a 72% relative reduction, and policy coverage increases from 74.1% to 77.3%. FD PSNR decreases from 27.13 to 26.22, indicating a modest tradeoff in reconstruction fidelity. Overall, the joint checkpoint provides the best policy coverage and ID accuracy under the same per-mode optimization budget, suggesting that the action modes share useful structure even though FD quality benefits slightly from single-mode specialization.

## E.5 Video-Action Consistency

In addition to the closed-loop success rate reported in §6.2.5 "Robot manipulation (policy)", we evaluate how well the video and action streams jointly predicted by Cosmos3-Nano-Policy-DROID remain aligned on RoboLab. Cosmos3-Nano-Policy-DROID is trained only on DROID, so RoboLab provides a held-out environment for testing this video-action consistency. For each predicted action chunk, we execute the same chunk in the RoboLab simulator and compute PSNR between the model-predicted video and the resulting simulator rollout, then aggregate the scores across action chunks for the left and wrist camera views. The left third-person view achieves 23.19 dB, comparable to the PSNR levels achieved by our robotics forward-dynamics models on DROID (Table 18). The wrist (eye-in-hand) view is more challenging because the camera moves with the end-effector and the model must infer newly revealed content; nevertheless, it reaches 17.33 dB. These results indicate strong consistency between the predicted actions and predicted videos. Fig. 37 visualizes this consistency: the predicted frames closely match the corresponding frames from simulator rollouts initialized from the same state.

![](images/ad3011e92c026fd0b66dbc2d6202bf44ff795e654a175f690e80e714f0c6bd6c.webp)

Figure 37: **Predicted video vs. simulator rollout on RoboLab.** For the wrist and left cameras, *Sim Env* shows the video recorded by executing the predicted action chunk in the RoboLab simulator from the same initial state, while *Pred* shows the video predicted by **Cosmos3-Nano-Policy-DROID** jointly with that action chunk. We observe that the predicted video closely matches the simulator rollout.

# F Cosmos-HumanEval Benchmark (Cosmos-HUE)

**Cosmos-HumanEval** (Cosmos-HUE or HUE) is an evaluation benchmark for video generation introduced in the main results section. HUE provides a human-reference signal via atomic binary questions generated per video by a Vision-Language Model (VLM) pipeline and scored along the four HUE dimensions (Semantic Alignment, Physical Laws, Geometric Reasoning, Visual Integrity). This appendix complements that overview with the formal binary scoring scheme, the annotation protocol and reliability estimates, and the per-dimension and per-domain Text-to-Video (T2V) and Image-to-Video (I2V) leaderboards.

**Binary response schema and scoring.** Each Layer 3 question elicits **Yes** (criterion met), **No** (clear violation), or **Unclear** (e.g., the region is occluded or the motion is too fast to assess, or the video fails to depict the event the question presupposes, e.g., the prompt calls for a right turn but the lead vehicle never turns, so the follow-up question about a smooth curved arc has no clear Yes or No). *Unclear is treated as No*: a model is not rewarded for failing to produce the prompted action, and a non-confident annotator is conservatively counted against the model. Concretely, Unclear does not contribute to the Yes numerator but remains in the denominator, so a video that is mostly Unclear cannot score above one with the same number of explicit Yes answers. Let $\mathcal{Q}_v$ denote the set of questions issued for video $v$; the per-video HUE score is $$\begin{equation}
  \mathrm{HUE}(v) \;=\; \frac{\sum_{q \in \mathcal{Q}_v} \mathbf{1}\!\left[\mathrm{ans}(v,q) = \textsc{Yes}\right]}{\lvert \mathcal{Q}_v \rvert} \times 100\%,
\end{equation}$$ with $\mathrm{HUE}(v) \in [0, 100]\%$ since “Yes” is always the desirable outcome. Model-level scores aggregate over $V$ test videos: $$\begin{equation}
  \mathrm{HUE}(m) \;=\; \frac{\sum_{v=1}^{V} \sum_{q \in \mathcal{Q}_v} \mathbf{1}\!\left[\mathrm{ans}(v,q) = \textsc{Yes}\right]}{\sum_{v=1}^{V} \lvert \mathcal{Q}_v \rvert} \times
100\%.
\end{equation}$$ The grand mean weights every answered (video, question) observation equally, avoiding inflation from videos that happen to receive fewer applicable questions. Dimension-level scores are computed identically by restricting the sums to questions belonging to each dimension.

**Annotation protocol.** Each video receives up to 16 atomic binary questions from the three-layer pipeline above, and each (video, question) pair is independently rated by *two* human annotators. If the two annotators agree, the consensus answer is recorded as the canonical response; if they disagree, the question is escalated to a third *quality-control (QC) reviewer*, whose answer is final. This double-rating + QC-tiebreaker workflow yields a single canonical answer per (video, question) pair, bounds the contribution of any single annotator, and produces the auditable response stream that the scoring formulas in Equations 12–13 operate on.

**Question design and iteration.** Authoring and refining atomic questions targets two goals: **low variance** (re-running the same model on the same prompts produces a similar score), and **GT saturation** (real videos paired with the prompts score at or near $100\%$). We use these criteria to evaluate candidate questions and to iterate the question bank, revising or dropping items that fail any criterion. The process is ongoing: the GT score remains below $100\%$ (Table 32 and Table 33), so question-bank refinement continues.

**Reliability and confidence intervals.** The current T2V evaluation pool samples 100 prompts from PAIBench-G, with 5 random-seed generations per prompt and up to 20 questions per video, yielding up to 10,000 binary observations per model checkpoint. Treating each as an independent Bernoulli trial with underlying Yes-rate $p = \mathrm{HUE}(m)/100$, the 95% confidence interval on the model-level HUE score (in percentage points) is $\mathrm{HUE}(m) \pm 100 \cdot 1.96\sqrt{p(1-p)/N}$ with $N$ the observation count; in practice this gives CI$_{95}$ widths around $\pm 0.6$ points for top-tier scores on the scale of Table 32. Atomic binary judgments reduce within-annotator variance compared to Likert-scale grading, where the annotator must integrate multiple observations, weigh them, and map onto an arbitrary scale. Each of these three operations introduces noise. The *Real video GT* row scores 93.6 on T2V prompts and 94.4 on I2V prompts, reflecting (i) minor residual prompt–video mismatches in the sampled PAIBench-G pairs despite manual review, and (ii) imperfections in the auto-generated question set, where overly strict, ambiguous, or off-target questions can yield No or Unclear on a real video. We treat the gap from GT to $100\%$ as a north-star for ongoing question-bank refinement.

**T2V leaderboard.** Table 32 reports current T2V results across our model panel and the strongest external T2V baselines. Veo-3.1 leads overall (91.3) and Seedance-1.5-Pro is second (90.0); Cosmos3-Super is the best open-source generator at 89.3, ahead of Wan2.2-A14B (88.2) and Cosmos3-Nano (87.6). The per-dimension picture is more favorable to Cosmos3-Super: it is the best open-source model on 9 of 12 axes, and beats every generator, including closed-source, on AV (87.7) and Physics (91.5). The gap from the strongest generator to real video (*Real video GT*, 93.6) is $\sim$2.3 points overall, leaving meaningful headroom for the next round.

**I2V leaderboard.** Table 33 reports the parallel I2V evaluation. Veo-3.1 leads overall (89.7), with Cosmos3-Super trailing by only $0.1$ points (89.6); Cosmos3-Nano (88.6) edges Wan2.2-A14B (88.4) and Seedance-1.5-Pro (87.6). Cosmos3-Super beats every generator outright on Visual Integrity (94.2), Robotics (91.1), and Miscellaneous (94.8), and ties Veo-3.1 for the lead on Semantic Alignment (both 90.3); Cosmos3-Nano wins AV (87.6) outright; Wan2.2-A14B wins Physics (91.9). The full I2V slate spans $\sim$9 points across generators.

| **Model** | **Type** | **Overall** | **Sem.**, **Align.** | **Phys.**, **Laws** | **Geo.**, **Reas.** | **Vis.**, **Integ.** | **C.S.** | **AV** | **Rob.** | **Ind.** | **Hum.** | **Phy.** | **Misc.** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Real video GT (PAI-Bench)* | — | 93.6 | 95.0 | 90.5 | 94.1 | 94.8 | 92.0 | 93.7 | 94.9 | 94.4 | 93.2 | 93.1 | 93.6 |
| **Cosmos3-Super** | Open-sourced | 89.3 | <u>92.4</u> | 85.4 | 86.6 | <u>93.7</u> | 89.5 | **87.7** | 88.4 | 89.4 | 88.6 | **91.5** | 93.0 |
| **Cosmos3-Nano** | Open-sourced | 87.6 | 91.5 | 83.6 | 84.1 | 92.5 | 89.5 | <u>87.0</u> | 86.6 | 85.8 | 86.2 | 87.9 | <u>94.0</u> |
| Wan2.2-A14B | Open-sourced | 88.2 | 92.1 | 83.4 | 85.6 | 92.6 | 87.8 | 84.9 | 83.7 | 91.1 | 89.9 | 87.5 | 93.4 |
| HunyuanVideo-1.5 | Open-sourced | 86.5 | 88.4 | 81.8 | 83.6 | 93.6 | 88.3 | 81.0 | 81.3 | 88.0 | 87.9 | 87.4 | 93.3 |
| Wan2.1-14B | Open-sourced | 84.0 | 87.7 | 77.1 | 78.5 | 92.7 | 85.3 | 79.1 | 78.2 | 87.0 | 85.1 | 85.8 | 90.7 |
| Wan2.2-5B | Open-sourced | 80.8 | 86.9 | 73.8 | 73.6 | 89.9 | 83.4 | 73.5 | 76.0 | 84.4 | 81.3 | 82.8 | 87.9 |
| Cosmos-Predict2.5-14B | Open-sourced | 82.1 | 88.1 | 74.6 | 75.8 | 90.7 | 81.3 | 84.4 | 76.8 | 82.4 | 81.3 | 84.5 | 90.2 |
| Cosmos-Predict2.5-2B | Open-sourced | 81.8 | 88.1 | 74.0 | 75.1 | 90.6 | 81.5 | 81.8 | 79.5 | 82.7 | 80.3 | 82.7 | 89.8 |
| Veo-3.1 | Closed-sourced | **91.3** | **94.3** | <u>87.7</u> | **91.0** | **93.9** | **92.7** | 85.6 | **91.5** | **94.7** | <u>90.3</u> | 90.4 | **95.8** |
| Seedance-1.5-Pro | Closed-sourced | <u>90.0</u> | 91.2 | **88.4** | <u>89.8</u> | 92.8 | <u>90.5</u> | 83.6 | <u>89.0</u> | <u>92.9</u> | **90.7** | <u>91.4</u> | 91.7 |

Table 32: **Cosmos HUE T2V leaderboard.** Per-dimension and per-domain breakdowns (%; higher is better). Left block: Overall HUE plus the four dimensions (Semantic Alignment, Physical Laws, Geometric Reasoning, Visual Integrity). Right block (after the rule): Overall HUE restricted to each PAIBench-G prompt domain (**C.S.**, **AV**, **Rob.**, **Ind.**, **Hum.**, **Phy.**, **Misc.** abbreviate Common Sense, Autonomous Vehicle, Robotics, Industry, Human, Physics, Miscellaneous). <span style="color: nvidiagreen!60!black">**Cosmos 3 generators (ours)**</span> are shaded green; *Real video GT* is the upper reference. **Bold** marks the best in the column, <u>underline</u> the second best. **Cosmos3-Super** leads open-source on 9 of 12 axes and beats every generator, including closed-source, on AV (87.7) and Physics (91.5).

| **Model** | **Type** | **Overall** | **Sem.**, **Align.** | **Phys.**, **Laws** | **Geo.**, **Reas.** | **Vis.**, **Integ.** | **C.S.** | **AV** | **Rob.** | **Ind.** | **Hum.** | **Phy.** | **Misc.** |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| *Real video GT (PAI-Bench)* | — | 94.4 | 94.8 | 93.2 | 95.1 | 95.4 | 94.2 | 96.0 | 94.9 | 93.4 | 92.1 | 96.3 | 98.1 |
| **Cosmos3-Super** | Open-sourced | <u>89.6</u> | **90.3** | <u>87.5</u> | <u>87.0</u> | **94.2** | <u>90.7</u> | <u>86.2</u> | **91.1** | 89.6 | <u>87.1</u> | <u>91.5</u> | **94.8** |
| **Cosmos3-Nano** | Open-sourced | 88.6 | <u>89.2</u> | 86.4 | 86.3 | <u>93.5</u> | 90.6 | **87.6** | <u>90.6</u> | 88.0 | 84.7 | 91.0 | 93.9 |
| Wan2.2-A14B | Open-sourced | 88.4 | 88.6 | 86.0 | 85.7 | <u>93.5</u> | 90.1 | 84.7 | 84.8 | <u>92.0</u> | 86.5 | **91.9** | 92.5 |
| HunyuanVideo-1.5 | Open-sourced | 85.6 | 87.1 | 80.8 | 83.0 | 92.5 | 90.0 | 81.7 | 77.2 | 89.6 | 85.2 | 89.5 | 91.8 |
| Wan2.1-14B | Open-sourced | 83.9 | 85.0 | 80.2 | 80.6 | 91.2 | 88.1 | 76.8 | 74.8 | 89.9 | 84.3 | 85.8 | 93.2 |
| Wan2.2-5B | Open-sourced | 80.4 | 83.4 | 74.6 | 75.7 | 89.5 | 86.1 | 74.3 | 68.6 | 88.4 | 79.6 | 84.8 | 90.5 |
| Cosmos-Predict2.5-14B | Open-sourced | 83.0 | 85.0 | 77.9 | 77.5 | 92.4 | 88.1 | 85.2 | 78.4 | 83.0 | 78.5 | 84.8 | 93.2 |
| Cosmos-Predict2.5-2B | Open-sourced | 82.6 | 86.1 | 77.3 | 78.2 | 90.2 | 85.6 | 86.0 | 79.0 | 85.6 | 77.1 | 85.1 | 92.4 |
| Veo-3.1 | Closed-sourced | **89.7** | **90.3** | **87.7** | **89.2** | 93.2 | **92.3** | 86.0 | 88.6 | **93.4** | **87.2** | 91.2 | <u>94.3</u> |
| Seedance-1.5-Pro | Closed-sourced | 87.6 | 87.7 | 85.4 | 86.5 | 91.8 | 89.5 | 82.9 | 85.7 | 90.6 | 85.7 | 90.6 | 93.0 |

Table 33: **Cosmos HUE I2V leaderboard.** Per-dimension and per-domain breakdowns (%; same protocol as Table 32, with image conditioning). Layout, domain abbreviations, color shading, and **bold**/<u>underline</u> conventions match Table 32.

# G Contributors and Acknowledgments

Contributors in each group are listed alphabetically by last name.

## G.1 Contributors

**Supervision**

\(5\) Ming-Yu Liu

**Model Architecture**

\(5\) Yogesh Balaji Yu-Wei Chao Prithvijit Chattopadhyay Siddharth Gururani Suneel Indupuru George Kurian Zhaoshuo Li Tsung-Yi Lin Ming-Yu Liu Qianli Ma Kaichun Mo Min Shi Jiaxiang Tang Wei-Cheng Tseng

**Reasoner Pre-Training Data**

\(5\) Yin Cui Sameer Dharur Yifan Ding Yufan Huang Kuno Kim Chia-Wen Kuo Xuan Li Tsung-Yi Lin Ruipu Luo Yatian Pang Hao Yuan Xiaohui Zeng Haotian Zhang Jing Zhang

**Reasoner Post-Training Data**

**Spatial Understanding**

\(5\) Eric Cameracci Yan Chang Xiaotong Chen An-Chieh Cheng Aleksandr Efitorov Ryan Ji Jingyi Jin Sifei Liu Hesam Rabeti Marilyn Reeb Yichu Yang Shun Zhang

**Temporal Understanding**

\(5\) Zaid Pervaiz Bhat Yin Cui Zekun Hao Arihant Jain Boyi Li Xuan Li Marco Pavone Varun Praveen Shitao Tang

**2D Grounding**

\(5\) Prithvijit Chattopadhyay An-Chieh Cheng Yin Cui Siddharth Gururani Jaehun Jung Zhiqi Li Sifei Liu Varun Praveen Shihao Wang Yu Wang Zhiding Yu

**Robotics**

\(5\) Yan Chang Prithvijit Chattopadhyay Aigul Dzhumamuratova Aleksandr Efitorov Ryan Ji Jingyi Jin Jaehun Jung Zhaoshuo Li Zhiqi Li Kaichun Mo Soha Pouya Hesam Rabeti Haoxiang Wang Shihao Wang Yichu Yang Zhiding Yu Shun Zhang

**Driving**

\(5\) Niket Agarwal Mohammad Qazim Bhat Yulong Cao Ke Chen Wenhao Ding Yifan Ding Amol Fasale Yufan Huang Boris Ivanovic Jingyi Jin Marco Pavone Yan Wang Xinshuo Weng Tianjun Xiao Jiashu Xu Xiaodong Yang

**Smart Infrastructure**

\(5\) Zaid Pervaiz Bhat Yifan Ding Vikram Fugro Prashant Gaikwad Tomasz Kornuta Xiaolong Li Piyush Shekdar Vignesh Srinivasakumar Paris Zhang Yilin Zhao

**Healthcare**

\(5\) Yufan He Nic Ma Daguang Xu Dong Yang

**Visual Critics**

\(5\) Zekun Hao Haotian Zhang

**Prompt Upsampling**

\(5\) Yifan Ding Hamid Eghbalzadeh Francesco Ferroni Siddharth Gururani Xuan Li Seungjun Nah Andrew Z. Wang Boxiang Wang Jiashu Xu Mengyao Xu Xingqian Xu

**Filtering and Cleanup**

\(5\) Sameer Dharur Yifan Ding Kuno Kim Xuan Li

**Generator Data – Image**

**Deduplication and Filtering**

\(5\) Sameer Dharur Jiaojiao Fan Francesco Ferroni Jinfeng Li Stella Shi Mengyao Xu Haotian Zhang Fengzhe Zhou

**Captioning**

\(5\) Seungjun Nah Shitao Tang Andrew Z. Wang Boxiang Wang Jiashu Xu Mengyao Xu Xingqian Xu

**Synthetic Data**

\(5\) Francesco Ferroni Seungjun Nah Stella Shi Xingqian Xu

**SFT Data**

\(5\) Vanni Brighella Jiaxin Cao Chieh-Yun Chen Magdalena Dadela Marco Di Lucca Jiaojiao Fan Francesco Ferroni Xiao Fu Jinwei Gu Miguel Guerrero Zekun Hao Cyrus Hogg Scott Kassekert Freya Li Ling Li Ming-Yu Liu Hyejin Moon Seungjun Nah Sehwi Park Morteza Ramezanali Shitao Tang Andrew Z. Wang Ting-Chun Wang Jiashu Xu Mengyao Xu Xingqian Xu Xiaodong Yang Jenny Zhang

**Generator Data – Video**

**Deduplication and Filtering**

\(5\) Yogesh Balaji Prithvijit Chattopadhyay Yin Cui Sameer Dharur Imad El Hanafi Jiaojiao Fan Jinwei Gu Zekun Hao Jacob Huffman Jinfeng Li Chen-Hsuan Lin Alice Luo Yatian Pang Stella Shi Shitao Tang Andrew Z. Wang Ting-Chun Wang Mengyao Xu Haotian Zhang Jing Zhang Fengzhe Zhou

**Captioning**

\(5\) Xuan Li Seungjun Nah Shitao Tang Andrew Z. Wang Jiashu Xu Mengyao Xu Xingqian Xu

**Synthetic Data**

\(5\) Martin Antolini Adeline Aubame Eric Cameracci Mark Carlson Carlos Casanova Yan Chang Xiaotong Chen Xiu Chia Nalin Dadhich Rodrigo Vieira Del Monte Robert Denomme Aleksandr Efitorov Imad El Hanafi Jinwei Gu Ankur Handa Chris Helvig Ryan Ji Jingyi Jin Sunny Kim JF Lafleche Jayjun Lee Jiajun Li Shangru Li Hai Loc Lu Xiangyu Lu Alice Luo Louis Marcoux Miguel Martin Durra Mohsin Kirill Motkov Thabang Ngazimbi Julian Ouyang Sehwi Park Soha Pouya Hesam Rabeti Morteza Ramezanali Marilyn Reeb Stella Shi Kayley Ting Qiao Wang Mengyao Xu Hans Yang Shun Zhang Charles Zhou

**SFT Data**

\(5\) Aditi Arslan Ali Vanni Brighella Tiffany Cai Ting-Yun Chang Prithvijit Chattopadhyay Chieh-Yun Chen Xiaotong Chen Jeana Choi Magdalena Dadela Marco Di Lucca Naomi Eigbe Jiaojiao Fan Amol Fasale Francesco Ferroni Xiao Fu Katelyn Gao Yihuai Gao Akash Gokul Jinwei Gu Miguel Guerrero Zekun Hao Nathan Hayes-Roth Cyrus Hogg Yufan Huang DeLesley Hutchins Ryan Ji Yanan Jian Jingyi Jin Scott Kassekert Ashna Khetan Gwanghyun Kim Xin Kong Omar Laymoun Gabriele Leone Freya Li Ling Li Zhaoshuo Li Chen-Hsuan Lin Ming-Yu Liu Alice Luo Qianli Ma Ashkan Mirzaei Hyejin Moon Seungjun Nah Sehwi Park Morteza Ramezanali Min Shi Stella Shi Amir Sotoodeh Shitao Tang Tolou Tavakkoli Wei-Cheng Tseng Andrew Z. Wang Boxiang Wang Shijie Wang Ting-Chun Wang David Wehr Fangyin Wei Jiashu Xu Mengyao Xu Xingqian Xu Yao Xu Hans Yang Xiaodong Yang Jenny Zhang Jing Zhang Liangkai Zhang Xuanmeng Zhang Fengzhe Zhou

**Generator Data – Audio**

\(5\) Sreyan Ghosh Siddharth Gururani Tingle Li

**Generator Data – Action**

**Robotics**

\(5\) Yu-Wei Chao Qizhi Chen Yihuai Gao Joel Jang Gwanghyun Kim Xin Kong Zhaoshuo Li Kaichun Mo Delin Qu Wei-Cheng Tseng Yichu Yang

**Egocentric**

\(5\) Ling Li Zhaoshuo Li Qianli Ma

**Autonomous Vehicle**

\(5\) Wenjie Luo Jiaxiang Tang Yan Wang Xiaodong Yang Yurong You

**Camera Motion**

\(5\) Chen-Hsuan Lin Jiaxiang Tang Shitao Tang

**Generator Data – Transfer**

\(5\) Francesco Ferroni Qianli Ma Min Shi Ting-Chun Wang Fangyin Wei

**Training Recipe**

**Edge LLM Training**

\(5\) Wenliang Dai Dongfu Jiang Kezhi Kong Zihan Liu Deepak Narayanan Mostofa Patwary Wei Ping Shrimai Prabhumoye Mohammad Shoeybi Roger Waleffe Boxiang Wang

**Reasoner Pre-Training**

\(5\) Jiaxin Cao Liang Feng Kuno Kim Tsung-Yi Lin Ruipu Luo

**Reasoner SFT**

\(5\) Xuan Li Zhaoshuo Li Tsung-Yi Lin Xiaohui Zeng

**Generator Pre-training**

\(5\) Yogesh Balaji Prithvijit Chattopadhyay Siddharth Gururani Suneel Indupuru George Kurian Ting-Chun Wang Jiashu Xu Jing Zhang

**Generator Mid-training**

\(5\) Yogesh Balaji Prithvijit Chattopadhyay Francesco Ferroni Siddharth Gururani Suneel Indupuru George Kurian Zhaoshuo Li Qianli Ma Kaichun Mo Trung Pham Min Shi Ting-Chun Wang Fangyin Wei Jing Zhang

**Generator Post-training**

\(5\) Yu-Wei Chao Francesco Ferroni Zekun Hao Hao Liang Kaichun Mo Seungjun Nah Xingqian Xu Yichu Yang

**Infrastructure**

**Data**

\(5\) Imad El Hanafi Francesco Ferroni Siddharth Gururani Jacob Huffman Alice Luo David Page Stella Shi Sergei Vasilev Pengcuo Zeren Jing Zhang

**Training**

\(5\) Alisson Azzolini Junjie Bai Maciej Bala Jiaxin Cao Hassan Eslami Liang Feng Vivek Goel Rama Govindaraju Elfie Guo Ali Hassani Yufan Huang Suneel Indupuru Kuno Kim Hui Kuang George Kurian Himangshu Lahkar Pengcheng Li Hao Liang Maosheng Liao Xiangyu Lu Ruipu Luo Martin Ding Ma Sunil Srinivasa Bartosz Stefaniak Shangkun Sun Yangyang Tang Yan Wang Dinghao Yang Hao Yuan Pengcuo Zeren Jing Zhang Xuanmeng Zhang Yuliya Zhautouskaya Dima Zhylko

**Serving**

\(5\) Jon Allen Maciej Bala Yogesh Balaji Aarti Basant Yu-Wei Chao Chieh-Yun Chen Jeana Choi Joyjit Daw Sameer Dharur Yuzhu Dong Hamid Eghbalzadeh Benedikt Falk Sergiy Fefilatyev Liang Feng Francesco Ferroni Rama Govindaraju Zekun Hao Suneel Indupuru Atharva Joshi Julia Kiczka Slawek Kierat Xin Kong Egor Krivov Chia-Wen Kuo George Kurian Wojciech Kutak Zhaoshuo Li Maosheng Liao Tsung-Yi Lin Dawid Majchrowski Qing Miao Shreyas Misra Saeid Motiian Seungjun Nah Yatian Pang Wojciech Rymer Mateusz Sieniawski Rahul Heinrich Steiger Jiaxiang Tang Yangyang Tang Krzysztof Tomala Andrew Z. Wang Kedi Wu Hongchi Xia Ruqing Xu Cindy Zha Haotian Zhang Jing Zhang Liangkai Zhang Xuanmeng Zhang Yuliya Zhautouskaya Shilin Zhu Artur Zolkowski

**Benchmark**

\(5\) Mukesh Beladiya Dan Blick Tiffany Cai Roshan Chaudhari Ke Ding Yifan Ding Yuzhu Dong Hamid Eghbalzadeh Naomi Eigbe Francesco Ferroni Aryaman Gupta Nathan Hayes-Roth Yanan Jian Nikhilesh Joshi Ashna Khetan Saurav Kumar Hao Liang Martin Ding Ma Qianli Ma Miguel Martin Ashkan Mirzaei Trung Pham Tolou Tavakkoli Jibin Varghese Thomas Volk Ting-Chun Wang

**Results and Benchmarks**

**Reasoning**

\(5\) Zaid Pervaiz Bhat Dan Blick Wenyan Cong Yin Cui Ke Ding Yifan Ding Naomi Eigbe Zekun Hao Ryan Ji Weiwei Kang Kuno Kim Tomasz Kornuta Boyi Li Xuan Li Tsung-Yi Lin Xiangyu Lu Miguel Martin Varun Praveen Shitao Tang Andrew Z. Wang Shihao Wang Yan Wang Yu Wang Mengyao Xu Xiaodong Yang Zhiding Yu Paris Zhang Shun Zhang Yilin Zhao

**Visual Generation**

\(5\) Arslan Ali Yogesh Balaji Mukesh Beladiya Tiffany Cai Prithvijit Chattopadhyay Yifan Ding Yilun Du Hamid Eghbalzadeh Jiaojiao Fan Francesco Ferroni Akash Gokul Jinwei Gu Aryaman Gupta Siddharth Gururani Zekun Hao Yufan Huang Joel Jang Yanan Jian Gwanghyun Kim Saurav Kumar Qianli Ma Ashkan Mirzaei Seungjun Nah Mahesh Patekar Amir Sotoodeh Tolou Tavakkoli Jibin Varghese Raju Wagwani Andrew Z. Wang Ting-Chun Wang Mengyao Xu Xingqian Xu Haotian Zhang

**Action Generation**

\(5\) Yu-Wei Chao Qizhi Chen Alperen Degirmenci Yuzhu Dong Aigul Dzhumamuratova Yihuai Gao Hugo Hadfield Suneel Indupuru Ryan Ji Jingyi Jin Gwanghyun Kim Xin Kong George Kurian Zhaoshuo Li Hao Liang Jiangran Lyu Qianli Ma Kaichun Mo Sehwi Park Tianwei Shen Sunil Srinivasa Jiaxiang Tang Wei-Cheng Tseng David Wehr Xiaodong Yang Xuning Yang Yichu Yang Liangkai Zhang Shun Zhang Zhizheng Zhang

**Audio Generation**

\(5\) Mukesh Beladiya Vanni Brighella Magdalena Dadela Sreyan Ghosh Miguel Guerrero Siddharth Gururani Cyrus Hogg Tingle Li Morteza Ramezanali

**Transfer Generation**

\(5\) Francesco Ferroni Qianli Ma Trung Pham Min Shi Ting-Chun Wang

**Other Contributions**

\(5\) Josh Bapst Han Cai Junyu Chen Wenkai Chen Yu Chen Click Cheng Chaeyeon Chung Nicole Drumheller Jim Fan Sanja Fidler TJ Galda Wenhang Ge Arushi Goel Song Han Mohammad Harrim Madison Huang Michael Huang Sophia Huang Pranjali Joshi Andy Ju Jan Kautz Zhifeng Kong Sanggil Lee Pawel Morkisz Yashraj Narang Shubham Pachori Xuanchi Ren Kristen Rumley Jun Saito Yeongho Seol John Shao Humphrey Shi Kevin Shih Shuran Song Alexander Sotelo Yue Tang Rohit Watve Jay Zhangjie Wu Summer Xiao Kevin Xie Simon Yuen Ann Zhao Yuke Zhu

## G.2 Acknowledgments

\(5\) Pranav Atreya Vince Auletta Kameron Balutch Stan Birchfield Drew Bishop Valts Blukis Jinju Chu Demi Cruz Jenna Diamond John Dickinson Santanu Dutta Henry Estela Mohamed Fawzy Gail Frederick Chad Geisler Jeffrey Glick Nikhil Gupta Christine Harvey Greg Heinrich Emily Hill Chris Holguin Mike Houston Spencer Huang Rizwan Khan Jim King Elena Lantz Ben Levin Jordan Mackenzie Amanda Moran Ankit Patel Greg Pauloski Lindsey Pavao Erin Potter Ryan Punamiya Karan Sapra Jane Polak Scowcroft Stas Sergienko Brandon Soubasis Kevin Su Sai Swarup Allyson Tabas Andrew Tao Andy Tran Jonathan Tremblay Derek Tzeng Isabelle Udell Gandhi Vaithilingam Jie Wang Jing Wang Qi Wang Bob Wise Danfei Xu Jay Yang Yuting Yang Aileen Zaman

## References

[1] Alexey Dosovitskiy, German Ros, Felipe Codevilla, Antonio Lopez, and Vladlen Koltun. : An open urban driving simulator. In *CoRL*, 2017.

[2] Xin Wang, Taein Kwon, Mahdi Rad, Bowen Pan, Ishani Chakraborty, Sean Andrist, Dan Bohus, Ashley Feniello, Bugra Tekin, Felipe Vieira Frujeri, et al. : an egocentric human interaction dataset for interactive AI assistants in the real world. In *ICCV*, 2023.

[3] Tim Schneider. . <https://github.com/TimSchneider42/franky>, 2023. LGPL-3.0 license.

[4] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Adding conditional control to text-to-image diffusion models. In *ICCV*, 2023.

[5] Haotian Xue, Yipu Chen, Liqian Ma, Zelin Zhao, Lama Moukheiber, Yuchen Zhu, and Yongxin Chen. : Investigating generalized physical interaction in action-conditioned video world models. , 2026.

[6] Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, et al. & GPT-OSS-20B model card. , 2025.

[7] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. : a visual language model for few-shot learning. In *NeurIPS*, 2022.

[8] Jun Zhan, Junqi Dai, Jiasheng Ye, Yunhua Zhou, Dong Zhang, Zhigeng Liu, Xin Zhang, Ruibin Yuan, Ge Zhang, Linyang Li, et al. : Unified multimodal LLM with discrete sequence modeling. In *ACL*, 2024.

[9] Vladimir Arkhipkin, Vladimir Korviakov, Nikolai Gerasimenko, Denis Parkhomenko, Viacheslav Vasilev, Alexey Letunovskiy, Nikolai Vaulin, Maria Kovaleva, Ivan Kirillov, Lev Novitskiy, et al. Kandinsky 5.0: A family of foundation models for image and video generation. , 2025.

[10] Artificial Analysis Team. Artificial analysis long context reasoning benchmark (LCR). Dataset, 2025.

[11] Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, and Nicolas Ballas. Self-supervised learning from images with a joint-embedding predictive architecture. In *CVPR*, 2023.

[12] Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, et al. : Self-supervised video models enable understanding, prediction and planning. , 2025.

[13] Pranav Atreya, Karl Pertsch, Tony Lee, Moo Jin Kim, Arhan Jain, Artur Kuramshin, Clemens Eppner, Cyrus Neary, Edward Hu, Fabio Ramos, et al. Roboarena: Distributed real-world evaluation of generalist robot policies. In *CoRL*, 2025.

[14] Apoorv Vyas, Bowen Shi, Matthew Le, Andros Tjandra, Yi-Chiao Wu, Baishan Guo, Jiatong Zhang, Xutai Zhang, Yossi Adi, Wei-Ning Hsu, et al. : Unified audio generation with natural language prompts. , 2023.

[15] Meta AI. : A generative AI framework for audio and music. <https://github.com/facebookresearch/audiocraft>, 2023.

[16] Haohe Liu, Qiuqiang Tian, Yi Yuan, Xubo Liu, Xinhao Mei, Qiuqiang Kong, Yuxuan Wang, Wenwu Wang, Yuxuan Wang, and Mark D. Plumbley. : Learning holistic audio generation with self-supervised pretraining. , 2024.

[17] NVIDIA. : From physical common sense to embodied reasoning. , 2025.

[18] Sherwin Bahmani, Tianchang Shen, Jiawei Ren, Jiahui Huang, Yifeng Jiang, Haithem Turki, Andrea Tagliasacchi, David B. Lindell, Zan Gojcic, Sanja Fidler, et al. : Generative 3D scene reconstruction via video diffusion model self-distillation. , 2025.

[19] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. : A versatile vision-language model for understanding, localization, text reading, and beyond. , 2023.

[20] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. technical report. , 2025.

[21] Bowen Baker, Ilge Akkaya, Peter Zhokhov, Joost Huizinga, Jie Tang, Adrien Ecoffet, Brandon Houghton, Raul Sampedro, and Jeff Clune. : Learning to act by watching unlabeled online videos. In *NeurIPS*, 2022.

[22] Hritik Bansal, Zongyu Lin, Tianyi Xie, Zeshun Zong, Michal Yarom, Yonatan Bitton, Chenfanfu Jiang, Yizhou Sun, Kai-Wei Chang, and Aditya Grover. : Evaluating physical commonsense for video generation. In *ICLR*, 2025.

[23] Hritik Bansal, Clark Peng, Yonatan Bitton, Roman Goldenberg, Aditya Grover, and Kai-Wei Chang. : A challenging action-centric physical commonsense evaluation in video generation. , 2025.

[24] Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann LeCun, Mahmoud Assran, and Nicolas Ballas. Revisiting feature prediction for learning visual representations from video. In *ICLR*, 2025.

[25] Omer Bar-Tal, Hila Chefer, Omer Tov, Charles Herrmann, Roni Paiss, Shiran Zada, Ariel Ephrat, Junhwa Hur, Guanghui Liu, Amit Raj, et al. Lumiere: A space-time diffusion model for video generation. In *SIGGRAPH Asia*, 2024.

[26] James Betker, Gabriel Goh, Li Jing, Tim Brooks, Jianfeng Wang, Linjie Li, Long Ouyang, Juntang Zhuang, Joyce Lee, Yufei Guo, et al. Improving image generation with better captions. , 2023.

[27] Lucas Beyer, Andreas Steiner, Andre Susano Pinto, Alexander Kolesnikov, Xiao Wang, et al. : A versatile 3B VLM for transfer. , 2024.

[28] Hongzhe Bi, Hengkai Tan, Shenghao Xie, Zeyuan Wang, Shuhe Huang, Haitian Liu, Ruowen Zhao, Yao Feng, Chendong Xiang, Yinze Rong, et al. Motus: A unified latent action world model. , 2025.

[29] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. : An open foundation model for generalist humanoid robots. , 2025.

[30] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. : A vision-language-action flow model for general robot control. In *RSS*, 2025.

[31] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. Stable video diffusion: Scaling latent video diffusion models to large datasets. , 2023.

[32] Daniel Bolya, Po-Yao Huang, Peize Sun, Jang Hyun Cho, Andrea Madotto, Chen Wei, Tengyu Ma, Jiale Zhi, Jathushan Rajasegaran, Hanoona Rasheed, et al. : The best visual embeddings are not at the output of the network. , 2025.

[33] Garrick Brazil, Abhinav Kumar, Julian Straub, Nikhila Ravi, Justin Johnson, and Georgia Gkioxari. : A large benchmark and model for 3D object detection in the wild. In *CVPR*, 2023.

[34] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. : Robotics transformer for real-world control at scale. In *RSS*, 2023.

[35] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. : Vision-language-action models transfer web knowledge to robotic control. In *CoRL*, 2023.

[36] Jake Bruce, Michael D Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, et al. : Generative interactive environments. In *ICML*, 2024.

[37] Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xuan Hu, Xu Huang, et al. : A large-scale manipulation platform for scalable and intelligent embodied systems. In *IROS*, 2025.

[38] Junhao Cai, Zetao Cai, Jiafei Cao, Yilun Chen, Zeyu He, Lei Jiang, Hang Li, Hengjie Li, Yang Li, Yufei Liu, et al. : Unifying understanding, generation and action for robotic manipulation. , 2026.

[39] Tingfeng Cao, Chengyu Wang, Bingyan Liu, Ziheng Wu, Jinhui Zhu, and Jun Huang. : Towards automatic prompt engineering for text-to-image synthesis. In *EMNLP Industry Track*, 2023.

[40] Siyu Cao, Hangting Chen, Peng Chen, Yiji Cheng, Yutao Cui, Xinchi Deng, Ying Dong, Kipper Gong, Tianpeng Gu, Xiusen Gu, et al. 3.0 technical report. , 2025.

[41] Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. , 2024.

[42] Atoosa Chegini, Keivan Rezaei, Hamid Eghbalzadeh, and Soheil Feizi. : Pandas-powered tabular verification and reasoning. In *ACL*, 2025.

[43] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, Xizhou Zhu, Lewei Lu, et al. : Scaling up vision foundation models and aligning for generic visual-linguistic tasks. In *CVPR*, 2024.

[44] Boyuan Chen, Zhuo Xu, Sean Kirmani, Brian Ichter, Danny Driess, Pete Florence, Dorsa Sadigh, Leonidas Guibas, and Fei Xia. : Endowing vision-language models with spatial reasoning capabilities. In *CVPR*, 2024.

[45] Shimin Chen, Xiaohan Lan, Yitian Yuan, Zequn Jie, and Lin Ma. : A versatile video-LLM for long and short video understanding with superior temporal localization ability. , 2024.

[46] Xiaokang Chen, Zhiyu Wu, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, and Chong Ruan. : Unified multimodal understanding and generation with data and model scaling. , 2025.

[47] Boyuan Chen, Tianyuan Zhang, Haoran Geng, Kiwhan Song, William T. Freeman, Jitendra Malik, Russ Tedrake, Vincent Sitzmann, and Yilun Du. Large video planner, 2025.

[48] Kaiyuan Chen, Shuangyu Xie, Zehan Ma, Pannag R. Sanketi, and Ken Goldberg. : Visual question answering from large-scale in-the-wild robot manipulation datasets. , 2025.

[49] Sili Chen, Hengkai Guo, Shengnan Zhu, Feihu Zhang, Zilong Huang, Jiashi Feng, and Bingyi Kang. : Consistent depth estimation for super-long videos. In *CVPR*, 2025.

[50] Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, and Shuran Song. Universal manipulation interface: In-the-wild robot teaching without in-the-wild robots. In *RSS*, 2024.

[51] Joon Son Chung and Andrew Zisserman. Out of time: Automated lip sync in the wild. In *ACCV Workshops*, 2016.

[52] Marco Comunita, Riccardo F. Gramaccioni, Emilian Postolache, Emanuele Rodola, Danilo Comminiello, and Joshua D. Reiss. : Multimodal onset-synchronized video-to-audio foley synthesis. In *ICASSP*, 2024.

[53] AgiBot World Colosseum contributors. world colosseum. <https://github.com/OpenDriveLab/AgiBot-World>, 2024.

[54] NVIDIA. . <https://research.nvidia.com/labs/cosmos-lab/cosmos-predict2/>, 2025.

[55] NVIDIA. : World simulation with video foundation models for physical AI. , 2025.

[56] NVIDIA. : Conditional world generation with adaptive multimodal control. , 2025.

[57] NVIDIA. Cosmos world foundation model platform for physical AI. , 2025.

[58] Sebastian Raschka, Joshua Patterson, and Corey Nolet. Machine learning in python: Main developments and technology trends in data science, machine learning, and artificial intelligence. , 2020.

[59] Wenliang Dai, Nayeon Lee, Boxin Wang, Zhuolin Yang, Zihan Liu, Jon Barker, Tuomas Rintamaki, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. : Open frontier-class multimodal LLMs. , 2024.

[60] Ronghao Dang, Jiayan Guo, Bohan Hou, Sicong Leng, Kehan Li, Xin Li, Jiangpin Liu, Yunxuan Mao, Zhikai Wang, Yuqian Yuan, et al. : Open embodied foundation models. , 2026.

[61] Siddhartha Datta, Alexander Ku, Deepak Ramachandran, and Peter Anderson. Prompt expansion for adaptive text-to-image generation. In *ACL*, 2024.

[62] Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, and Yuxiong He. : System optimizations for enabling training of extreme long sequence transformer models. , 2023.

[63] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. and PixMo: Open weights and open data for state-of-the-art vision-language models. In *CVPR*, 2025.

[64] Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou, Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiaonan Nie, Ziang Song, et al. Emerging properties in unified multimodal pretraining. , 2025.

[65] Yufan Deng, Zilin Pan, Hongyu Zhang, Xiaojie Li, Ruoqing Hu, Yufei Ding, Yiming Zou, Yan Zeng, and Daquan Zhou. Rethinking video generation model for the embodied world. , 2026.

[66] Daniel Moura, Shizhan Zhu, and Orly Zvitia. Nexar dashcam collision prediction dataset and challenge. In *CVPRW*, 2025.

[67] Haoning Wu, Erli Zhang, Liang Liao, Chaofeng Chen, Jingwen Hou, Annan Wang, Wenxiu Sun, Qiong Yan, and Weisi Lin. Exploring video quality assessment on user generated contents from aesthetic and technical perspectives. In *CVPR*, 2023.

[68] Luma. , 2024.

[69] Danny Driess, Fei Xia, Mehdi SM Sajjadi, Corey Lynch, Aakanksha Chowdhery, et al. : An embodied multimodal language model. In *ICML*, 2023.

[70] Nikai Du, Zhennan Chen, Zhizhou Chen, Shan Gao, Xi Chen, Zhengkai Jiang, Jian Yang, and Ying Tai. : Accurately rendering multiple texts in complex visual scenes. , 2025.

[71] Haodong Duan, Junming Yang, Yuxuan Qiao, Xinyu Fang, Lin Chen, Yuan Liu, Xiaoyi Dong, Yuhang Zang, Pan Zhang, Jiaqi Wang, et al. : An open-source toolkit for evaluating large multi-modality models. In *ACM MM*, 2024.

[72] Andreas Dürr. The city generator. <https://superhivemarket.com/products/the-city-generator/>, 5 2026.

[73] ElevenLabs. . <https://elevenlabs.io/sound-effects>, 2024.

[74] Linrui Tian, Qi Wang, Bang Zhang, and Liefeng Bo. : Emote portrait alive – generating expressive portrait videos with audio2video diffusion model under weak conditions. In *ECCV*, 2024.

[75] Xinlong Wang, Xiaosong Zhang, Zhengxiong Luo, Quan Sun, Yiming Cui, Jin Wang, Fan Zhang, Yueze Wang, Zhen Li, Qiying Yu, et al. : Next-token prediction is all you need. , 2024.

[76] Rohit Girdhar, Alaaeldin El-Nouby, Zhuang Liu, Mannat Singh, Kalyan Vasudev Alwala, Armand Joulin, and Ishan Misra. : Factorizing text-to-video generation by explicit image conditioning. In *ECCV*, 2024.

[77] Delin Qu, Haoming Song, Qizhi Chen, Zhaoqing Chen, Xianqiang Gao, Xinyi Ye, Qi Lv, Modi Shi, Guanghui Ren, Cheng Ruan, et al. : Interleaved vision-text-action pretraining for general robot control. , 2025.

[78] Ariel Ephrat, Inbar Mosseri, Oran Lang, Tali Dekel, Kevin Wilson, Avinatan Hassidim, William T. Freeman, and Michael Rubinstein. Looking to listen at the cocktail party: A speaker-independent audio-visual model for speech separation. , 2018.

[79] Weixi Feng, Wanrong Zhu, Tsu-Jui Fu, Varun Jampani, Arjun Akula, Xuehai He, Sugato Basu, Xin Eric Wang, and William Yang Wang. : Compositional visual planning and generation with large language models. In *NeurIPS*, 2023.

[80] Adobe. . <https://news.adobe.com/news/2025/02/firefly-web-app-commercially-safe>, 2025.

[81] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. FlashAttention-3: fast and accurate attention with asynchrony and low-precision. In *NeurIPS*, 2024.

[82] Satvik Dixit, Koichi Saito, Zhi Zhong, Yuki Mitsufuji, and Chris Donahue. FoleyBench: A benchmark for video-to-audio models. In *ICASSP*, 2026.

[83] Aaron Foss, Chloe Evans, Sasha Mitts, Koustuv Sinha, Ammar Rizvi, and Justine T. Kao. : A physically grounded causal reasoning benchmark for video models. , 2025.

[84] David Mizrahi, Roman Bachmann, Oğuzhan Fatih Kar, Teresa Yeo, Mingfei Gao, Afshin Dehghan, and Amir Zamir. : Massively multimodal masked modeling. In *NeurIPS*, 2023.

[85] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A. Smith, Wei-Chiu Ma, and Ranjay Krishna. : Multimodal large language models can see but not perceive. In *ECCV*, 2024.

[86] Ling Fu, Zhebin Kuang, Jiajun Song, Mingxin Huang, Biao Yang, Yuzhe Li, Linghao Zhu, Qidi Luo, Xinyu Wang, Hao Lu, et al. Ocrbench v2: An improved benchmark for evaluating large multimodal models on visual text localization and reasoning. , 38, 2026.

[87] Anthony Hu, Lloyd Russell, Hudson Yeo, Zak Murez, George Fedoseev, Alex Kendall, Jamie Shotton, and Gianluca Corrado. : A generative world model for autonomous driving. , 2023.

[88] Yulu Gan, Ligeng Zhu, Dandan Shan, Baifeng Shi, Hongxu Yin, Boris Ivanovic, Song Han, Trevor Darrell, Jitendra Malik, Marco Pavone, et al. : Auto-labeling and reasoning about spatial movement in videos. , 2025.

[89] Yu Gao, Haoyuan Guo, Tuyen Hoang, Weilin Huang, Lu Jiang, Fangyuan Kong, Huixia Li, Jiashi Li, Liang Li, Xiaojie Li, et al. : Exploring the boundaries of video generation models. , 2025.

[90] Shenyuan Gao, William Liang, Kaiyuan Zheng, Ayaan Malik, Seonghyeon Ye, Sihyun Yu, Wei-Cheng Tseng, Yuzhu Dong, Kaichun Mo, Chen-Hsuan Lin, et al. : A generalist robot world model from large-scale human videos. , 2026.

[91] Quankai Gao, Jiawei Yang, Qiangeng Xu, Le Chen, and Yue Wang. : Learning human-object manipulation with action-conditioned egocentric world model. , 2026.

[92] Google DeepMind. : Our new AI model for the agentic era. <https://blog.google/technology/google-deepmind/google-gemini-ai-update-december-2024/>, 2024.

[93] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, et al. Gemini robotics: Bringing AI into the physical world. , 2025.

[94] Google DeepMind. . <https://blog.google/products-and-platforms/products/gemini/gemini-3/>, 2025.

[95] Gemini Robotics Team. : Bringing agentic AI further into the physical world. , 2025.

[96] Google DeepMind. . <https://huggingface.co/google/gemma-4-31B-it>, 2026. Hugging Face model checkpoint. Accessed: 2026-05-14.

[97] Google DeepMind. Gemma 4 model card. <https://ai.google.dev/gemma/docs/core/model_card_4>, 2026. Accessed: 2026-05-14.

[98] Runway. , 2024.

[99] Google DeepMind. : A large-scale foundation world model. <https://deepmind.google/discover/blog/genie-2-a-large-scale-foundation-world-model/>, 2024.

[100] Philip J Ball, J Bauer, F Belletti, et al. : A new frontier for world models. <https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/>, 2025.

[101] OpenAI. Introducing ChatGPT Images 2.0, 2026.

[102] Hongtao Wu, Ya Jing, Chilam Cheang, Guangzeng Chen, Jiafeng Xu, Xinghang Li, Minghuan Liu, Hang Li, and Tao Kong. : Unleashing the power of large-scale video generative pre-training for visual robot manipulation. , 2023.

[103] Chilam Cheang, Guangzeng Chen, Ya Jing, Tao Kong, Hang Li, et al. : A generative video-language-action model with web-scale knowledge for robot manipulation. , 2024.

[104] An-Chieh Cheng, Yang Fu, Yatai Ji, Ligeng Zhu, Guanqi Zhan, Zhuoyang Zhang, Zhaojing Yang, Song Han, Yao Lu, Pavlo Molchanov, et al. Grounded 3D-aware spatial vision-language modeling. In *CVPR*, 2026.

[105] Riccardo Fosco Gramaccioni, Christian Marinoni, Emilian Postolache, Marco Comunita, Luca Cosmo, Joshua D. Reiss, and Danilo Comminiello. : Synthesis of synchronized sound effects with temporal and semantic controls. , 2024.

[106] Kristen Grauman, Andrew Westbury, Lorenzo Torresani, Kris Kitani, Jitendra Malik, Triantafyllos Afouras, Kumar Ashutosh, Vijay Baiyya, Siddhant Bansal, Bikram Boote, et al. : Understanding skilled human activity from first- and third-person perspectives. In *CVPR*, 2024.

[107] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, et al. : An advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In *CVPR*, 2024.

[108] Xuyang Guo, Jiayan Huo, Zhenmei Shi, Zhao Song, Jiahao Zhang, and Jiale Zhao. : A first-principles benchmark for physical consistency in text-to-video generation. , 2025.

[109] Yanjiang Guo, Lucy Xiaoyang Shi, Jianyu Chen, and Chelsea Finn. : A controllable generative world model for robot manipulation. In *ICLR*, 2026.

[110] David Ha and Jürgen Schmidhuber. World models. , 2018.

[111] Huy Ha, Yihuai Gao, Zipeng Fu, Jie Tan, and Shuran Song. on legs: Making manipulation policies mobile with manipulation-centric whole-body controllers. In *CoRL*, 2024.

[112] Yoav HaCohen, Nisan Chiprut, Benny Brazowski, Daniel Shalem, Dudu Moshe, Eitan Richardson, Eran Levin, Guy Shiran, Nir Zabari, Ori Gordon, et al. : Realtime video latent diffusion. , 2025.

[113] Yoav HaCohen, Benny Brazowski, Nisan Chiprut, Yaki Bitterman, Andrew Kvochko, Avishai Berkowitz, Daniel Shalem, Daphna Lifschitz, Dudu Moshe, Eitan Porat, et al. : Efficient joint audio-visual foundation model. , 2026.

[114] Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha, Honglak Lee, and James Davidson. Learning latent dynamics for planning from pixels. In *ICML*, 2019.

[115] Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi. Dream to control: Learning behaviors by latent imagination. In *ICLR*, 2020.

[116] MiniMax. . <https://www.minimax.io/news/minimax-hailuo-02>, 2025.

[117] Ming Xu, Hui Li, Qingkun Su, Hanlin Shang, Liwei Zhang, and Ce Liu. : Hierarchical audio-driven visual synthesis for portrait image animation. , 2024.

[118] Yaru Hao, Zewen Chi, Li Dong, and Furu Wei. Optimizing prompts for text-to-image generation. In *NeurIPS*, 2023.

[119] Xiaoshuai Hao, Lei Zhou, Zhijian Huang, Zhiwen Hou, Yingbo Tang, Lingfeng Zhang, Guang Li, Zheng Lu, Shuhuai Ren, Xianhui Meng, et al. : X-embodied foundation model technical report, 2026.

[120] Hao He, Yinghao Xu, Yuwei Guo, Gordon Wetzstein, Bo Dai, Hongsheng Li, and Ceyuan Yang. : Enabling camera control for text-to-video generation. , 2024.

[121] Haoran He, Yang Zhang, Liang Lin, Zhongwen Xu, and Ling Pan. Pre-trained video generative models as world simulators. In *AAAI*, 2026.

[122] Lirui Wang, Kevin Zhao, Chaoqi Liu, and Xinlei Chen. Learning real-world action-video dynamics with heterogeneous masked autoregression. , 2025.

[123] Harvard-MIT Mathematics Tournament. , 2025.

[124] Jonathan Ho, William Chan, Chitwan Saharia, Jay Whang, Ruiqi Gao, Alexey Gritsenko, Diederik P. Kingma, Ben Poole, Mohammad Norouzi, David J. Fleet, et al. Imagen video: High definition video generation with diffusion models. , 2022.

[125] Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David J. Fleet. Video diffusion models. In *NeurIPS*, 2022.

[126] Susung Hong, Junyoung Seo, Heeseong Shin, Sunghwan Hong, and Seungryong Kim. : Large language models are frame-level directors for zero-shot text-to-video generation. , 2023.

[127] Ziqi Huang, Yinan He, Jiashuo Yu, Fan Zhang, Chenyang Si, Yuming Jiang, Yuanhan Zhang, Tianxing Wu, Qingyang Jin, Nattapol Chanpaisit, et al. : Comprehensive benchmark suite for video generative models. In *CVPR*, 2024.

[128] Jiahui Huang, Qunjie Zhou, Hesam Rabeti, Aleksandr Korovko, Huan Ling, Xuanchi Ren, Tianchang Shen, Jun Gao, Dmitry Slepichev, Chen-Hsuan Lin, et al. : Video pose engine for 3D geometric perception. , 2025.

[129] Team HunyuanWorld. : A systematic framework for interactive world modeling with real-time latency and geometric consistency. , 2025.

[130] Joel Jang, Seonghyeon Ye, Zongyu Lin, Jiannan Xiang, Johan Bjorck, Yu Fang, Fengyuan Hu, Spencer Huang, Kaushil Kundalia, Yen-Chen Lin, et al. : Unlocking generalization in robot learning through video world models. , 2025.

[131] Morris A. Jette and Tim Wickberg. Architecture of the Slurm workload manager. In *Job Scheduling Strategies for Parallel Processing*, 2023.

[132] Zhenyu Jiang, Yuqi Xie, Kevin Lin, Zhenjia Xu, Weikang Wan, Ajay Mandlekar, Linxi Fan, and Yuke Zhu. : Automated data generation for bimanual dexterous manipulation via imitation learning. In *ICRA*, 2025.

[133] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *ECCV*, 2016.

[134] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. : A large-scale in-the-wild robot manipulation dataset. In *RSS*, 2024.

[135] MJ Kim, K Pertsch, S Karamcheti, T Xiao, et al. : An open-source vision-language-action model. In *CoRL*, 2024.

[136] Yejin Kim, Wilbert Pumacay, Omar Rayyan, Max Argus, Winson Han, Eli VanderBilt, Jordi Salvador, Abhay Deshpande, Rose Hendrix, Snehal Jauhri, Shuo Liu, Nur Muhammad Mahi Shafiullah, Maya Guru, Ainaz Eftekhar, Karen Farley, Donovan Clay, Jiafei Duan, Arjun Guru, Piper Wolters, Alvaro Herrasti, Ying-Chun Lee, Georgia Chalvatzaki, Yuchen Cui, Ali Farhadi, Dieter Fox, and Ranjay Krishna. : A large-scale open ecosystem for robot navigation and manipulation. , 2026.

[137] Kuaishou. Kling, 2024.

[138] Kuaishou. . <https://klingai.com/>, 2025.

[139] Kling Team. : Synchronized video-to-audio generation. , 2025.

[140] James B McQueen. Some methods of classification and analysis of multivariate observations. In *Proc. of 5th Berkeley Symposium on Math. Stat. and Prob.*, 1967.

[141] Qiuheng Wang, Yukai Shi, Jiarong Ou, Rui Chen, Ke Lin, Jiahao Wang, Boyuan Jiang, Haotian Yang, Mingwu Zheng, Xin Tao, et al. : A large-scale video dataset improving consistency between fine-grained conditions and video content. In *CVPR*, 2025.

[142] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, et al. : A systematic framework for large video generative models. , 2024.

[143] Zhiliang Peng, Wenhui Wang, Li Dong, Yaru Hao, Shaohan Huang, Shuming Ma, and Furu Wei. : Grounding multimodal large language models to the world. In *ICLR*, 2024.

[144] Benno Krojer, Mojtaba Komeili, Candace Ross, Quentin Garrido, Koustuv Sinha, Nicolas Ballas, and Mahmoud Assran. A shortcut-aware video-qa benchmark for physical understanding via minimal video pairs. , 2025.

[145] Christoph Schuhmann and LAION. . <https://laion.ai/blog/laion-aesthetics/>, 2022. Accessed: 2026-05-13.

[146] LanceDB. vector indexes documentation. <https://docs.lancedb.com/indexing/vector-index>, 2026. Accessed: 2026-05-20.

[147] Quentin Garrido, Tushar Nagarajan, Basile Terver, Nicolas Ballas, Yann LeCun, and Michael Rabbat. Learning latent action world models in the wild. , 2026.

[148] Yann LeCun. A path towards autonomous machine intelligence version 0.9. 2, 2022-06-27. , 2022.

[149] Sang-gil Lee, Zhifeng Kong, Arushi Goel, Sungwon Kim, Rafael Valle, and Bryan Catanzaro. : Elucidating the design space of text-to-audio models. In *ICML*, 2025.

[150] Jason Lee, Jiafei Duan, Haoquan Fang, Yuquan Deng, Shuo Liu, Boyang Li, Bohan Fang, Jieyu Zhang, Yi Ru Wang, Sangho Lee, et al. : Action reasoning models that can reason in space. , 2025.

[151] Lucas Maes, Quentin Le Lidec, Damien Scieur, Yann LeCun, and Randall Balestriero. : Stable end-to-end joint-embedding predictive architecture from pixels. , 2026.

[152] Chengshu Li, Ruohan Zhang, Josiah Wong, Cem Gokmen, Sanjana Srivastava, Roberto Martı́n-Martı́n, Chen Wang, Gabrael Levine, Michael Lingelbach, Jiankai Sun, et al. : A benchmark for embodied AI with 1,000 everyday activities and realistic simulation. In *CoRL*, 2023.

[153] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. : Bootstrapping language-image pre-training with frozen image encoders and large language models. In *ICML*, 2023.

[154] Chunyu Li, Chao Zhang, Weikai Xu, Jingyu Lin, Jinghui Xie, Weiguo Feng, Bingyue Peng, Cunjian Chen, and Weiwei Xing. : Taming audio-conditioned latent diffusion models for lip sync with SyncNet supervision. , 2024.

[155] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. : A comprehensive multi-modal video understanding benchmark. In *CVPR*, 2024.

[156] Yaoru Li, Heyu Si, Federico Landi, Pilar Oplustil Gallegos, Ioannis Koutsoumpas, O. Ricardo Cortez Vazquez, Ruiju Fu, Qi Guo, Xin Jin, Shunyu Liu, et al. : Unified tri-modal diffusion transformer for text-driven synchronized audio-video generation. , 2025.

[157] Shuang Li, Yihuai Gao, Dorsa Sadigh, and Shuran Song. Unified video action model. In *RSS*, 2025.

[158] Zizhang Li, Hong-Xing Yu, Wei Liu, Yin Yang, Charles Herrmann, Gordon Wetzstein, and Jiajun Wu. : Dynamic 3D scene generation from a single image and actions. In *ICCV*, 2025.

[159] Lin Li, Qihang Zhang, Yiming Luo, Shuai Yang, Ruilin Wang, Fei Han, Mingrui Yu, Zelin Gao, Nan Xue, Xing Zhu, et al. Causal world modeling for robot control. , 2026.

[160] Long Lian, Boyi Li, Adam Yala, and Trevor Darrell. : Enhancing prompt understanding of text-to-image diffusion models with large language models. , 2024.

[161] Junbang Liang, Ruoshi Liu, Ege Ozguroglu, Sruthi Sudhakar, Achal Dave, Pavel Tokmakov, Shuran Song, and Carl Vondrick. : Real-world visuomotor policy learning via video generation. , 2024.

[162] Weixin Liang, Lili Yu, Liang Luo, Srinivasan Iyer, Ning Dong, Chunting Zhou, Gargi Ghosh, Mike Lewis, Wen-tau Yih, Luke Zettlemoyer, et al. Mixture-of-transformers: A sparse and scalable architecture for multi-modal foundation models. , 2025.

[163] Han Lin, Abhay Zala, Jaemin Cho, and Mohit Bansal. : Consistent multi-scene video generation via LLM-guided planning. , 2023.

[164] Fanqi Lin, Yingdong Hu, Pingyue Sheng, Chuan Wen, Jiacheng You, and Yang Gao. Data scaling laws in imitation learning for robotic manipulation. In *ICLR*, 2025.

[165] Haotong Lin, Sili Chen, Junhao Liew, Donny Y Chen, Zhenyu Li, Guang Shi, Jiashi Feng, and Bingyi Kang. : Recovering the visual space from any views. , 2025.

[166] Jingli Lin, Runsen Xu, Shaohao Zhu, Sihan Yang, Peizhou Cao, Yunlong Ran, Miao Hu, Chenming Zhu, Yiman Xie, Yilin Long, et al. : A holistic benchmark for video-based spatial intelligence. , 2025.

[167] Team Robbyant, Zelin Gao, Qiuyu Wang, Yanhong Zeng, Jiapeng Zhu, Ka Leong Cheng, Yixuan Li, Hanlin Wang, Yinghao Xu, Shuailei Ma, et al. Advancing open-source world models. , 2026.

[168] Jingping Liu, Ziyan Liu, Zhedong Cen, Yan Zhou, Yinan Zou, Weiyan Zhang, Haiyun Jiang, and Tong Ruan. Can multimodal large language models understand spatial relations? In *ACL*, 2025.

[169] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. : Benchmarking knowledge transfer for lifelong robot learning. In *NeurIPS*, 2023.

[170] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. In *NeurIPS*, 2023.

[171] Zeyi Liu, Cheng Chi, Eric Cousineau, Naveen Kuppuswamy, Benjamin Burchfiel, and Shuran Song. : Learning robot manipulation from in-the-wild audio-visual data. , 2024.

[172] Yuan Liu, Haodong Duan, Yuanhan Zhang, Bo Li, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, et al. : Is your multi-modal model an all-around player? In *ECCV*, 2024.

[173] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. : A diffusion foundation model for bimanual manipulation. , 2024.

[174] Haohe Liu, Gael Le Lan, Xinhao Mei, Zhaoheng Ni, Anurag Kumar, Varun Nagaraja, Wenwu Wang, Mark D. Plumbley, Yangyang Shi, and Vikas Chandra. : Toward temporally aligned joint audio-video generation from text. , 2024.

[175] Kai Liu, Wei Li, Lai Chen, Shengqiong Wu, Yanhao Zheng, Jiayi Ji, Fan Zhou, Jiebo Luo, Ziwei Liu, Hao Fei, et al. : Joint audio-video diffusion transformer with hierarchical spatio-temporal prior synchronization. , 2025.

[176] Fangchen Liu, Chuanyu Li, Yihua Qin, Ankit Shaw, Jing Xu, Pieter Abbeel, and Rui Chen. : Learning contact-rich tasks through robot-free visuo-tactile manipulation interface. , 2025.

[177] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Yanwei Li, Ziwei Liu, and Chunyuan Li. : Easy visual task transfer. , 2024.

[178] Shayne Longpre, Sneha Kudugunta, Niklas Muennighoff, I-Hung Hsu, Isaac Rayburn Caswell, Alex Pentland, Sercan O. Arik, Chen-Yu Lee, and Sayna Ebrahimi. : Adaptive transfer scaling laws for multilingual pretraining, finetuning, and decoding the curse of multilinguality. In *ICLR*, 2026. ICLR 2026 Poster.

[179] Jiasen Lu, Christopher Clark, Sangho Lee, Zichen Zhang, Savya Khosla, Ryan Marten, Derek Hoiem, and Aniruddha Kembhavi. : Scaling autoregressive multimodal models with vision, language, audio, and action. In *CVPR*, 2024.

[180] Simian Luo, Chuanhao Yan, Chenxu Hu, and Hang Zhao. : Synchronized video-to-audio synthesis with latent diffusion models. In *NeurIPS*, 2023.

[181] Qi Lv, Weijie Kong, Hao Li, Jia Zeng, Zherui Qiu, Delin Qu, Haoming Song, Qizhi Chen, Xiang Deng, and Jiangmiao Pang. : A vision-language-action model bridging understanding and generation to actions. , 2025.

[182] Jiangran Lyu, Kai Liu, Xuheng Zhang, Haoran Liao, Yusen Feng, Wenxuan Zhu, Tingrui Shen, Jiayi Chen, Jiazhao Zhang, Yifei Dong, et al. : Scaling latent dynamics action model via universal embodied data ingestion. In *RSS*, 2026.

[183] Yuhang Ma, Xiaoshi Wu, Keqiang Sun, and Hongsheng Li. : Towards wide-spectrum human preference score. In *ICCV*, 2025.

[184] Yunze Man, Shihao Wang, Guowen Zhang, Johan Bjorck, Zhiqi Li, Liang-Yan Gui, Jim Fan, Jan Kautz, Yu-Xiong Wang, and Zhiding Yu. : Vision-language 3D detection with chain-of-sight. , 2025.

[185] Ajay Mandlekar, Soroush Nasiriany, Bowen Wen, Iretiayo Akinola, Yashraj Narang, Linxi Fan, Yuke Zhu, and Dieter Fox. : A data generation system for scalable robot learning using human demonstrations. In *CoRL*, 2023.

[186] Ana-Maria Marcu, Long Chen, Jan Hünermann, Alice Karnsund, Benoit Hanotte, Prajwal Chidananda, Saurabh Nair, Vijay Badrinarayanan, Alex Kendall, Jamie Shotton, et al. : Visual question answering for autonomous driving. In *ECCV*, 2024.

[187] Minesh Mathew, Dimosthenis Karatzas, and C.V. Jawahar. : A dataset for VQA on document images. In *WACV*, 2021.

[188] Minesh Mathew, Viraj Bagal, Rubèn Tito, Dimosthenis Karatzas, Ernest Valveny, and C.V. Jawahar. . In *WACV*, 2022.

[189] Lingchen Meng, Jianwei Yang, Rui Tian, Xiyang Dai, Zuxuan Wu, Jianfeng Gao, and Yu-Gang Jiang. : Deeply stacking visual tokens is surprisingly simple and effective for LMMs. In *NeurIPS*, 2024.

[190] MiniMax. , 2024.

[191] Brandon McKinzie, Zhe Gan, Jean-Philippe Fauconnier, Sam Dodge, Bowen Zhang, Philipp Dufter, Dhruti Shah, Xianzhi Du, Fu-Jen Peng, Floris Weers, et al. : Methods, analysis and insights from multimodal LLM pre-training. In *ECCV*, 2024.

[192] Haoxin Cheng et al. : Taming multimodal joint training for high-quality video-to-audio synthesis. In *CVPR*, 2025.

[193] Genmo. : Open video generation model. <https://github.com/genmoai/mochi>, 2024.

[194] Philipp Moritz, Robert Nishihara, Stephanie Wang, Alexey Tumanov, Richard Liaw, Eric Liang, Melih Elibol, Zongheng Yang, William Paul, Michael I. Jordan, et al. : A distributed framework for emerging AI applications. In *OSDI*, 2018.

[195] Saman Motamed, Laura Culp, Kevin Swersky, Priyank Jaini, and Robert Geirhos. Do generative video models understand physical principles? In *WACV*, 2026.

[196] MotuBrain Team, Chendong Xiang, Fan Bao, Haitian Liu, Hengkai Tan, Hongzhe Bi, James Li, Jiabao Liu, Jingrui Pang, Kiro Jing, et al. : An advanced world action model for robot control. , 2026.

[197] Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, and Alexandre Defossez. Simple and controllable music generation. In *NeurIPS*, 2023.

[198] Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar, and Yuke Zhu. : Large-scale simulation of everyday tasks for generalist robots. In *RSS*, 2024.

[199] Ali Hassani, Steven Walton, Jiachen Li, Shen Li, and Humphrey Shi. Neighborhood attention transformer. In *CVPR*, 2023.

[200] NVIDIA. : Efficient and open intelligence. , 2025.

[201] Amazon. . <https://docs.aws.amazon.com/nova/latest/userguide/video-generation.html>, 2024.

[202] NVIDIA, Francesco Ferroni, Prithvijit Chattopadhyay, Greg Heinrich, Mike Ranzinger, Roberto Amoroso, Alice Luo, Andrew Wang, and Ming-Yu Liu. : A joint video-text embedder for physical AI, 2025.

[203] NVIDIA, :, Amala Sanjay Deshmukh, Kateryna Chumachenko, Tuomas Rintamaki, Matthieu Le, Tyler Poon, Danial Mohseni Taheri, Ilia Karmanov, Guilin Liu, et al. , 2025.

[204] NVIDIA. documentation. <https://docs.nvidia.com/dgx-cloud/lepton/get-started/index.html>, 2026.

[205] NVIDIA. dataset. <https://huggingface.co/datasets/nvidia/PhysicalAI-Traffic-Anomaly-Reasoning>, 2026. Hugging Face dataset release.

[206] NVIDIA. : Evaluating the infrastructure AI gap in vision-language models. <https://huggingface.co/datasets/nvidia/PhysicalAI-VANTAGE-Bench>, 2026. Hugging Face dataset card.

[207] NVIDIA. on Isaac Lab. <https://github.com/NVlabs/DEXTRAH>, 2026. Accessed: 2026-05-11.

[208] NVIDIA. Synthetic manipulation motion generation for robotics. <https://build.nvidia.com/nvidia/isaac-gr00t-synthetic-manipulation/blueprintcard>, 2026. Accessed: 2026-05-09.

[209] NVIDIA. : Robotics simulation and synthetic data generation. <https://developer.nvidia.com/isaac/sim>, 2026. Accessed: 2026-05-09.

[210] NVIDIA. Data generation with MobilityGen. <https://docs.isaacsim.omniverse.nvidia.com/6.0.0/synthetic_data_generation/tutorial_replicator_mobility_gen.html>, 2026. Accessed: 2026-05-09.

[211] Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, et al. Octo: An open-source generalist robot policy. In *RSS*, 2024.

[212] Anran Wang, Yifan Zhang, Yufan Xu, Kunchang Li, Yizhe Zhang, Limin Wang, Yu Qiao, and Ziwei Liu. : Rethinking the scaling-up of one-stage conditioned human animation models. In *ICCV*, 2025.

[213] OpenAI. system card. , 2024.

[214] Open-Sora Team. : Training a commercial-level video generation model in 200k dollars. , 2025.

[215] Andrew Owens and Alexei A. Efros. Audio-visual scene analysis with self-supervised multisensory features. In *ECCV*, 2018.

[216] Ege Özsoy, Chantal Pellegrini, David Bani-Harouni, Kun Yuan, Matthias Keicher, and Nassir Navab. Specialized foundation models for intelligent operating rooms. , 2026.

[217] Weston Pace, Chang She, Lei Xu, Will Jones, Albert Lockett, Jun Wang, and Raunak Shah. : Efficient random access in columnar storage through adaptive structural encodings. , 2025.

[218] Roni Paiss, Ariel Ephrat, Omer Tov, Shiran Zada, Inbar Mosseri, Michal Irani, and Tali Dekel. Teaching CLIP to count to ten. In *ICCV*, 2023.

[219] Julien Le Dem. : Columnar storage for the people. Strata + Hadoop World, New York, <https://parquet.apache.org/docs/learning-resources/presentations/strata-2013/>, 2013.

[220] Brahma S. Pavse, Faraz Torabi, Josiah P. Hanna, Garrett Warnell, and Peter Stone. : Reinforced inverse dynamics modeling for learning from a single observed demonstration. , 2020.

[221] Nicholas Pfaff, Thomas Cohn, Sergey Zakharov, Rick Cory, and Russ Tedrake. : Agentic generation of simulation-ready indoor scenes. , 2026.

[222] Physical Intelligence Team. : A vision-language-action model with open-world generalization. , 2025.

[223] Pika Labs. : AI video generation model. <https://pika.art/>, 2025.

[224] Adam Polyak, Amit Zohar, Andrew Brown, Andros Tjandra, Animesh Sinha, Ann Lee, Apoorv Vyas, Bowen Shi, Chih-Yao Ma, Ching-Yao Chuang, et al. : A cast of media foundation models. , 2024.

[225] Mobina Pournemat, Keivan Rezaei, Gaurang Sriramanan, Arman Zarei, Jiaxiang Fu, Yang Wang, Hamid Eghbalzadeh, and Soheil Feizi. Reasoning under uncertainty: Exploring probabilistic reasoning capabilities of LLMs. , 2025.

[226] K. R. Prajwal, Rudrabha Mukhopadhyay, Vinay Namboodiri, and C. V. Jawahar. A lip sync expert is all you need for speech to lip generation in the wild. In *ACM MM*, 2020.

[227] Ryan Punamiya, Simar Kareer, Zeyi Liu, Josh Citron, Ri-Zhao Qiu, Xiongyi Cai, Alexey Gavryushin, Jiaqi Chen, Davide Liconti, Lawrence Y. Zhu, et al. : An egocentric human dataset for robot learning from around the world. , 2026.

[228] Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, and Hannaneh Hajishirzi. Generalizing verifiable instruction following. In *NeurIPS*, 2025.

[229] Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, and Hannaneh Hajishirzi. Generalizing verifiable instruction following. In *NeurIPS*, 2025.

[230] PyTorch Contributors. : Ahead-of-time compilation for PyTorch exported models. <https://docs.pytorch.org/docs/2.12/user_guide/torch_compiler/torch.compiler_aot_inductor.html>, 2026. PyTorch 2.12 documentation. Accessed 2026-05-25.

[231] PyTorch Contributors. : Variable-length attention using flash attention. <https://docs.pytorch.org/docs/2.12/nn.attention.varlen.html>, 2026. PyTorch 2.12 documentation. Accessed 2026-05-25.

[232] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. technical report. , 2025.

[233] Qwen Team. : Towards native multimodal agents. , 2026.

[234] Qwen Team. : Towards native multimodal agents, February 2026.

[235] Shuai Bai, Yuxuan Cai, Ruizhe Chen, et al. Qwen3-VL technical report. , 2025.

[236] Mingxin Li, Yanzhao Zhang, Dingkun Long, Chen Keqin, Sibo Song, Shuai Bai, Zhibo Yang, Pengjun Xie, An Yang, Dayiheng Liu, et al. and Qwen3-VL-Reranker: A unified framework for state-of-the-art multimodal retrieval and ranking. , 2026.

[237] Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, Tengyu Ma, Haitham Khedr, Roman Rädle, Chloe Rolland, Laura Gustafson, et al. : Segment anything in images and videos. In *ICLR*, 2025.

[238] Luma AI. . <https://lumalabs.ai/changelog/introducing-ray2>, 2025.

[239] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. : A graduate-level google-proof q&a benchmark. , 2023.

[240] Yong Ren, Chenxing Li, Manjie Xu, Wei Liang, Yu Gu, Rilin Chen, and Dong Yu. : Video-to-audio generation with semantic and temporal alignment. In *ICASSP*, 2025.

[241] Xuanchi Ren, Yifan Lu, Tianshi Cao, Ruiyuan Gao, Shengyu Huang, Amirmojtaba Sabour, Tianchang Shen, Tobias Pfaff, Jay Zhangjie Wu, Runjian Chen, et al. : Scalable synthetic driving data generation with world foundation models. , 2025.

[242] Xuanchi Ren, Tianchang Shen, Jiahui Huang, Huan Ling, Yifan Lu, Merlin Nimier-David, Thomas Müller, Alexander Keller, Sanja Fidler, and Jun Gao. : 3D-informed world-consistent video generation with precise camera control. In *CVPR*, 2025.

[243] Siyuan Zhou, Yilun Du, Jiaben Chen, Yandong Li, Dit-Yan Yeung, and Chuang Gan. : Learning compositional world models for robot imagination. , 2024.

[244] Xinghang Li, Minghuan Liu, Hanjun Zhang, Cunjun Yu, Jie Xu, Hang Wu, Chilam Cheang, Yong Jing, Tao Kong, Hang Li, et al. : Vision-language foundation models for robot learning. In *ICLR*, 2024.

[245] Ludan Ruan, Yiyang Ma, Huan Yang, Huiguo He, Bei Liu, Jianlong Fu, Nicholas Jing Yuan, Qin Jin, and Baining Guo. : Learning multi-modal diffusion models for joint audio and video generation. In *CVPR*, 2023.

[246] Runway. . <https://runwayml.com/research/introducing-runway-gen-4>, 2025.

[247] Jun Cen, Siteng Huang, Yuqian Yuan, Kehan Li, Hangjie Yuan, Chaohui Yu, Yuming Jiang, Jiayan Guo, Xin Li, Hao Luo, et al. : A unified vision-language-action and world model. , 2025.

[248] Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Carlana. Training deep nets with sublinear memory cost. , 2016.

[249] Dominik Schmidt and Minqi Jiang. Learning to act without actions. , 2023.

[250] Yuying Ge, Sijie Zhao, Ziyun Zeng, Yixiao Ge, Chen Li, Xintao Wang, and Ying Shan. : Multimodal models with unified multi-granularity comprehension and generation. , 2024.

[251] Pierre Sermanet, Tianli Ding, Jeffrey Zhao, Fei Xia, Debidatta Dwibedi, Keerthana Gopalakrishnan, Christine Chan, Gabriel Dulac-Arnold, Sharath Maddineni, Nikhil J Joshi, et al. : Multimodal long-horizon reasoning for robotics. In *ICRA*, 2024.

[252] Tianchang Shen, Sherwin Bahmani, Kai He, Sangeetha Grama Srinivasan, Tianshi Cao, Jiawei Ren, Ruilong Li, Zian Wang, Nicholas Sharp, Zan Gojcic, et al. 2.0: Explorable generative 3D worlds. , 2026.

[253] William Shen, Nishanth Kumar, Sahit Chintalapudi, Jie Wang, Christopher Watson, Edward S. Hu, Jing Cao, Dinesh Jayaraman, Leslie Pack Kaelbling, and Tomás Lozano-Pérez. : A modular open-vocabulary planning system for robotic manipulation. , 2026.

[254] Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. : Open-ended instruction following with hierarchical vision-language-action models. In *ICML*, 2025.

[255] Weijia Shi, Xiaochuang Han, Chunting Zhou, Weixin Liang, Xi Victoria Lin, Luke Zettlemoyer, and Lili Yu. : Adapting pretrained language models for multimodal generation. , 2025.

[256] Bowen Shi, Andros Tjandra, John Hoffman, Helin Wang, Yi-Chiao Wu, Luya Gao, Julius Richter, Matt Le, Apoorv Vyas, Sanyuan Chen, et al. audio: Segment anything in audio. , 2025.

[257] Xian Shi, Xiong Wang, Zhifang Guo, Yongqi Wang, Pei Zhang, Xinyu Zhang, Zishan Guo, Hongkun Hao, Yu Xi, Baosong Yang, et al. technical report. , 2026.

[258] Quanxin Shou, Fangqi Zhu, Shawn Chen, Puxin Yan, Zhengyang Yan, Yikun Miao, Xiaoyi Pang, Zicong Hong, Ruikai Shi, Hao Huang, et al. : A unified vision-language-action model for embodied multimodal chain-of-thought reasoning. , 2026.

[259] Tomas Simon, Hanbyul Joo, Iain Matthews, and Yaser Sheikh. Hand keypoint detection in single images using multiview bootstrapping. In *CVPR*, 2017.

[260] Uriel Singer, Adam Polyak, Thomas Hayes, Xi Yin, Jie An, Songyang Zhang, Qiyuan Hu, Harry Yang, Oron Ashual, Oran Gafni, et al. Make-a-video: Text-to-video generation without text-video data. In *ICLR*, 2023.

[261] Ved Sirdeshmukh, Kaustubh Deshpande, Johannes Mols, Lifeng Jin, Ed-Yeremai Cardona, Dean Lee, Jeremy Kritz, Willow Primack, Summer Yue, and Chen Xing. : A realistic multi-turn conversation evaluation benchmark challenging to frontier LLMs. In *Findings of ACL*, 2025.

[262] Chan Hee Song, Valts Blukis, Jonathan Tremblay, Stephen Tyree, Yu Su, and Stan Birchfield. : Teaching spatial understanding to 2D and 3D vision-language models for robotics. In *CVPR*, 2025.

[263] OpenAI. , 2024.

[264] OpenAI. . <https://openai.com/sora/>, 2025.

[265] Tomáš Souček and Jakub Lokoč. : An effective deep network architecture for fast shot transition detection. In *ACM MM*, 2024.

[266] Stability AI. . <https://stability.ai/news/introducing-stable-audio-open>, 2024.

[267] Andreas Steiner, Andre Susano Pinto, Michael Tschannen, Daniel Keysers, Xiao Wang, et al. : A family of versatile VLMs for transfer. , 2024.

[268] Suno. . <https://suno.com/blog/v4>, 2024.

[269] Zineng Tang, Ziyi Yang, Chenguang Zhu, Michael Zeng, and Mohit Bansal. Any-to-any generation via composable diffusion. In *NeurIPS*, 2023.

[270] Zheng Tang, Shuo Wang, David C. Anastasiu, Ming-Ching Chang, Anuj Sharma, Quan Kong, Norimasa Kobori, Munkhjargal Gochoo, Ganzorig Batnasan, Munkh-Erdene Otgonbold, et al. The 9th AI city challenge. In *ICCVW*, 2025.

[271] Tencent Robotics X, HY Vision Team, Xumin Yu, Zuyan Liu, Ziyi Wang, He Zhang, Yongming Rao, Fangfu Liu, Yani Zhang, Ruowen Zhao, et al. : Embodied foundation models for real-world agents. , 2026.

[272] Andros Tjandra, Yi-Chiao Wu, Baishan Guo, John Hoffman, Brian Ellis, Apoorv Vyas, Bowen Shi, Sanyuan Chen, Matt Le, Nick Zacharov, et al. : Unified automatic quality assessment for speech, music, and sound. In *ASRU*, 2025.

[273] Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, et al. : A fully open, vision-centric exploration of multimodal LLMs. In *NeurIPS*, 2024.

[274] Faraz Torabi, Garrett Warnell, and Peter Stone. Behavioral cloning from observation. In *IJCAI*, 2018.

[275] Wanchao Liang, Tianyu Liu, Less Wright, Will Constable, Andrew Gu, Chien-Chin Huang, Iris Zhang, Wei Feng, Howard Huang, Junjie Wang, et al. : One-stop PyTorch native solution for production ready LLM pre-training. , 2024.

[276] NVIDIA Corporation. . <https://docs.nvidia.com/tensorrt-llm/index.html>, 2026. Accessed 2026-05-25.

[277] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. : Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. , 2025.

[278] Udio. : AI music generation. <https://www.udio.com/>, 2024.

[279] Sherry Yang, Yilun Du, Kamyar Ghasemipour, Jonathan Tompson, Leslie Kaelbling, Dale Schuurmans, and Pieter Abbeel. : Learning interactive real-world simulators. , 2023.

[280] Yuqi Wang, Xinghang Li, Wenxuan Wang, Junbo Zhang, Yingyan Li, Yuntao Chen, Xinlong Wang, and Zhaoxiang Zhang. Unified vision-language-action model. , 2025.

[281] Microsoft Research. : Lifelike audio-driven talking faces generated in real time. <https://www.microsoft.com/en-us/research/publication/vasa-1-lifelike-audio-driven-talking-faces-generated-in-real-time/>, 2024.

[282] Google DeepMind. Veo 3, 5 2025.

[283] Google DeepMind. . <https://deepmind.google/technologies/veo/>, 2025.

[284] Dan Kondratyuk, Lijun Yu, Xiuye Gu, Jose Lezama, Jonathan Huang, Roman Hornung, Hartwig Adam, Hassan Akbari, Yossi Alon, et al. : A large language model for zero-shot video generation. In *ICML*, 2024.

[285] Ruben Villegas, Mohammad Babaeizadeh, Pieter-Jan Kindermans, Hernan Moraldo, Han Zhang, Mohammad Taghi Saffar, Santiago Castro, Julius Kunze, and Dumitru Erhan. Phenaki: Variable length video generation from open domain textual description. In *ICLR*, 2023.

[286] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with PagedAttention. In *SOSP*, 2023.

[287] Peiqi Yin, Jiangyun Zhu, Han Gao, Chenguang Zheng, Yongxiang Huang, Taichang Zhou, Ruirui Yang, Weizhi Liu, Weiqing Chen, Canlin Guo, et al. : Fully disaggregated serving for any-to-any multimodal models, 2026.

[288] Matthew Le, Apoorv Vyas, Bowen Shi, Brian Karrer, Leda Sari, Rashel Moritz, Mary Williamson, Vimal Manohar, Yossi Adi, Jay Mahadeokar, et al. : Text-guided multilingual universal speech generation at scale. In *NeurIPS*, 2023.

[289] Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. : Composable 3D value maps for robotic manipulation with language models. , 2023.

[290] Quan Vuong, Sergey Levine, Homer Rich Walke, Karl Pertsch, Anikait Singh, Ria Doshi, Charles Xu, Jianlan Luo, Liam Tan, Dhruv Shah, et al. : Robotic learning datasets and RT-X models. In *CoRL2023 Workshop*, 2023.

[291] Homer Rich Walke, Kevin Black, Tony Z Zhao, Quan Vuong, Chongyi Zheng, Philippe Hansen-Estruch, Andre Wang He, Vivek Myers, Moo Jin Kim, Max Du, et al. : A dataset for robot learning at scale. In *CoRL*, 2023.

[292] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. : Open and advanced large-scale video generative models. , 2025.

[293] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models, 2025.

[294] Xiaofeng Wang, Zheng Zhu, Guan Huang, Xinze Chen, Jiagang Zhu, and Jiwen Lu. : Towards real-world-driven world models for autonomous driving. In *ECCV*, 2024.

[295] Kai Wang, Shijian Deng, Jing Shi, Dimitrios Hatzinakos, and Yapeng Tian. : Efficient audio-visual diffusion transformer for joint audio and video generation. , 2024.

[296] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. : A more robust and challenging multi-task language understanding benchmark. In *NeurIPS*, 2024.

[297] Zhouxia Wang, Ziyang Yuan, Xintao Wang, Yaowei Li, Tianshui Chen, Menghan Xia, Ping Luo, and Ying Shan. : A unified and flexible motion controller for video generation. In *ACM SIGGRAPH*, 2024.

[298] Xinjie Wang, Liu Liu, Yu Cao, Ruiqi Wu, Wenkang Qin, Dehui Wang, Wei Sui, and Zhizhong Su. : Towards a generative 3D world engine for embodied intelligence. , 2025.

[299] Xiang Wang, Zhifei Zhang, He Zhang, Zhe Lin, Yuqian Zhou, Qing Liu, Shiwei Zhang, Yijun Li, Shaoteng Liu, Haitian Zheng, et al. : H-shape bridging of heterogeneous experts for unified multimodal understanding and generation. , 2025.

[300] Weiyun Wang, Zhangwei Gao, Lixin Gu, Hengjun Pu, Long Cui, Xingguang Wei, Zhaoyang Liu, Linglin Jing, Shenglong Ye, Jie Shao, et al. : Advancing open-source multimodal models in versatility, reasoning, and efficiency. , 2025.

[301] Shihao Wang, Shilong Liu, Yuanguo Kuang, Xinyu Wei, Yangzhou Liu, Zhiqi Li, Yunze Man, Guo Chen, Andrew Tao, Guilin Liu, et al. : Fast and high-quality vision-language grounding with parallel box decoding. , 2026.

[302] Yibin Wang, Zhimin Li, Yuhang Zang, Jiazi Bu, Yujie Zhou, Yi Xin, Junjun He, Chunyu Wang, Qinglin Lu, Cheng Jin, et al. : A unified semantic evaluation benchmark for text-to-image generation. , 2025.

[303] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. : Visual geometry grounded transformer. In *CVPR*, 2025.

[304] Manuel Watter, Jost Springenberg, Joschka Boedecker, and Martin Riedmiller. Embed to control: A locally linear latent dynamics model for control from raw images. , 2015.

[305] Yifu Zhang, Hao Yang, Yuqi Zhang, Yifei Hu, Fengda Zhu, Chuang Lin, Xiaofeng Mei, Yi Jiang, Bingyue Peng, and Zehuan Yuan. Waver: Wave your way to lifelike video generation. , 2025.

[306] Waymo. The Waymo world model: A new frontier for autonomous driving simulation. <https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/>, 2026.

[307] Thaddäus Wiedemer, Yuxuan Li, Paul Vicol, Shixiang Shane Gu, Nick Matarese, Kevin Swersky, Been Kim, Priyank Jaini, and Robert Geirhos. Video models are zero-shot learners and reasoners. , 2025.

[308] Siyin Wang, Junhao Shi, Zhaoyang Fu, Xinzhe He, Feihong Liu, Chenchen Yang, Yikang Zhou, Zhaoye Fei, Jingjing Gong, Jinlan Fu, et al. World action models: The next frontier in embodied AI. , 2026.

[309] World Labs. : A multimodal world model. <https://www.worldlabs.ai/blog/marble-world-model>, 2025. World Labs blog post, accessed 2026-05-04.

[310] Shengqiong Wu, Hao Fei, Leigang Qu, Wei Ji, and Tat-Seng Chua. : Any-to-any multimodal LLM. , 2023.

[311] Ziniu Wu, Tianyu Wang, Zhaxizhuoma, Chuyue Guan, Zhongjie Jia, Shuai Liang, Haoming Song, Delin Qu, Dong Wang, Zhigang Wang, et al. : A scalable and hardware-independent universal manipulation interface. , 2024.

[312] Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, et al. : Benchmark on multi-embodiment intelligence normative data for robot manipulation. In *RSS*, 2025.

[313] Mingrui Wu, Lu Wang, Pu Zhao, Fangkai Yang, Jianjin Zhang, Jianfeng Liu, Yuefeng Zhan, Weihao Han, Hao Sun, Jiayi Ji, et al. : Reasoning-augmented reprompting for text-to-image generation via reinforcement learning. , 2025.

[314] xAI. Grok-1.5 vision preview. <https://x.ai/news/grok-1.5v>, 2024. RealWorldQA benchmark.

[315] Hongchi Xia, Xuan Li, Zhaoshuo Li, Qianli Ma, Jiashu Xu, Ming-Yu Liu, Yin Cui, Tsung-Yi Lin, Wei-Chiu Ma, Shenlong Wang, et al. : Scalable agentic 3D scene generation for embodied AI. In *CVPR*, 2026.

[316] Yijia Xiao, Edward Sun, Tianyu Liu, and Wei Wang. : Multimodal LLM logical reasoning benchmark in visual contexts. , 2024.

[317] Bin Xiao, Haiping Wu, Weijian Xu, Xiyang Dai, Houdong Hu, Yumao Lu, Michael Zeng, Ce Liu, and Lu Yuan. : Advancing a unified representation for a variety of vision tasks. In *CVPR*, 2024.

[318] Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, and Mike Zheng Shou. Show-o: One single transformer to unify multimodal understanding and generation. In *ICLR*, 2025.

[319] Yazhou Xing, Yingqing He, Zeyue Tian, Xintao Wang, and Qifeng Chen. Seeing and hearing: Open-domain visual-audio generation with diffusion latent aligners. In *CVPR*, 2024.

[320] Dejia Xu, Weili Nie, Chao Liu, Sifei Liu, Jan Kautz, Zhangyang Wang, and Arash Vahdat. : Camera-controllable 3D-consistent image-to-video generation. , 2024.

[321] Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, Xiong Wang, Jinzheng He, Yuxuan Wang, Xian Shi, Ting He, Xinfa Zhu, et al. technical report. , 2025.

[322] Kaituo Xu, Yan Jia, Kai Huang, Junjie Chen, Wenpeng Li, Kun Liu, Feng-Long Xie, Xu Tang, and Yao Hu. : A state-of-the-art industrial-grade all-in-one automatic speech recognition system. , 2026.

[323] Qiyao Xue, Xiangyu Yin, Boyuan Yang, and Wei Gao. : LLM-guided iterative self-refinement for physics-grounded text-to-video generation. In *CVPR*, 2025.

[324] Chao Yang, Xuecheng Ma, Wenhao Huang, Fuchun Sun, Huaping Liu, Jianxin Huang, and Chuang Gan. Imitation learning from observations by minimizing inverse dynamics disagreement. In *NeurIPS*, 2019.

[325] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, et al. : Text-to-video diffusion models with an expert transformer. In *ICLR*, 2025.

[326] Jiazhi Yang, Shenyuan Gao, Yihang Qiu, Li Chen, Tianyu Li, Bo Dai, Kashyap Chitta, Penghao Wu, Jia Zeng, Ping Luo, et al. Generalized predictive model for autonomous driving. In *CVPR*, 2024.

[327] Jihan Yang, Shusheng Yang, Anjali W. Gupta, Rilyn Han, Li Fei-Fei, and Saining Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In *CVPR*, 2025.

[328] Ruihan Yang, Qinxi Yu, Yecheng Wu, Rui Yan, Borui Li, An-Chieh Cheng, Xueyan Zou, Yunhao Fang, Hongxu Yin, Sifei Liu, et al. : Learning vision-language-action models from egocentric human videos. , 2025.

[329] Rui Yang, Hanyang Chen, Junyu Zhang, Mark Zhao, Cheng Qian, Kangrui Wang, Qineng Wang, Teja Venkat Koripella, Marziyeh Movahedi, Manling Li, et al. : Comprehensive benchmarking multi-modal large language models for vision-driven embodied agents. , 2025.

[330] J Yang, R Tan, Q Wu, R Zheng, B Peng, and Y Liang. : A foundation model for multimodal AI agents. In *CVPR*, 2025.

[331] Zhuolin Yang, Zihan Liu, Yang Chen, Wenliang Dai, Boxin Wang, Sheng-Chieh Lin, Chankyu Lee, et al. : Post-training LLMs with cascade RL and multi-domain on-policy distillation. , 2026.

[332] Xuning Yang, Rishit Dagli, Alex Zook, Hugo Hadfield, Ankit Goyal, Stan Birchfield, Fabio Ramos, and Jonathan Tremblay. : A high-fidelity simulation benchmark for analysis of task generalist policies. In *RSS*, 2026.

[333] Seonghyeon Ye, Joel Jang, Byeongguk Jeon, Sejune Joo, Jianwei Yang, Baolin Peng, Ajay Mandlekar, Reuben Tan, Yu-Wei Chao, Bill Yuchen Lin, et al. Latent action pretraining from videos. In *ICLR*, 2025.

[334] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, et al. World action models are zero-shot policies. , 2026.

[335] Haoxuan You, Haotian Zhang, Zhe Gan, Xianzhi Du, Bowen Zhang, Zirui Wang, Liangliang Cao, Shih-Fu Chang, and Yinfei Yang. Ferret: Refer and ground anything anywhere at any granularity. In *ICLR*, 2024.

[336] Licheng Yu, Patrick Poirson, Shan Yang, Alexander C. Berg, and Tamara L. Berg. Modeling context in referring expressions. In *ECCV*, 2016.

[337] Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. : A vision-language model for spatial affordance prediction for robotics. , 2024.

[338] Jianhao Yuan, Xiaofeng Zhang, Felix Friedrich, Nicolas Beltran-Velez, Melissa Hall, Reyhane Askari-Hemmat, Xiaochuang Han, Nicolas Ballas, Michal Drozdzal, and Adriana Romero-Soriano. Inference-time physics alignment of video generative models with latent world models. , 2026.

[339] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, et al. : A more robust multi-discipline multimodal understanding benchmark. In *ACL*, 2025.

[340] Matei Zaharia, Reynold S. Xin, Patrick Wendell, Tathagata Das, Michael Armbrust, Ankur Dave, Xiangrui Meng, Josh Rosen, Shivaram Venkataraman, Michael J. Franklin, et al. : A unified engine for big data processing. , 59(11), 2016.

[341] Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. In *CoRL*, 2024.

[342] Andy Zhai, Brae Liu, Bruno Fang, Chalse Cai, Ellie Ma, Ethan Yin, Hao Wang, Hugo Zhou, James Wang, Lights Shi, Lucy Liang, Make Wang, Qian Wang, Roy Gan, Ryan Yu, Shalfun Li, Starrick Liu, Sylas Chen, Vincent Chen, and Zach Xu. Igniting VLMs toward the embodied space. , 2025.

[343] Qihang Zhang, Zhenghao Peng, and Bolei Zhou. Learning to drive by watching YouTube videos: Action-conditioned contrastive policy pretraining. In *ECCV*, 2022.

[344] Haotian Zhang, Haoxuan You, Philipp Dufter, Bowen Zhang, Chen Chen, Hong-You Chen, Tsu-Jui Fu, William Yang Wang, Shih-Fu Chang, Zhe Gan, et al. Ferret-v2: An improved baseline for referring and grounding with large language models. , 2024.

[345] Yiming Zhang, Yicheng Gu, Yanhong Zeng, Zhening Xing, Yuancheng Wang, Zhizheng Wu, and Kai Chen. : Bring silent videos to life with lifelike and synchronized sounds. , 2026.

[346] Haotian Zhang, Mingfei Gao, Zhe Gan, Philipp Dufter, Nina Wenzel, Forrest Huang, Dhruti Shah, Xianzhi Du, Bowen Zhang, Yanghao Li, et al. : Methods, analysis & insights from multimodal LLM fine-tuning. In *ICLR*, 2025.

[347] Jiahui Zhang, Yurui Chen, Yanpeng Zhou, Yueming Xu, Ze Huang, Jilin Mei, Junhui Chen, Yujie Yuan, Xinyue Cai, Guowei Huang, et al. From flatland to space: Teaching vision-language models to perceive and reason in 3D. , 2025.

[348] Hang Zhao, Chuang Gan, Andrew Rouditchenko, Carl Vondrick, Josh McDermott, and Antonio Torralba. The sound of pixels. In *ECCV*, 2018.

[349] Guosheng Zhao, Xiaofeng Wang, Zheng Zhu, Xinze Chen, Guan Huang, Xiaoyi Bao, and Xingang Wang. : LLM-enhanced world models for diverse driving video generation. In *AAAI*, 2025.

[350] Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, et al. : Soft-prompted transformer as scalable cross-embodiment vision-language-action model. In *ICLR*, 2026.

[351] Yi Zhou, Connelly Barnes, Jingwan Lu, Jimei Yang, and Hao Li. On the continuity of rotation representations in neural networks. In *CVPR*, 2019.

[352] Chunting Zhou, Lili Yu, Arun Babu, Kushal Tirumala, Michihiro Yasunaga, Leonid Shamis, Jacob Kahn, Xuezhe Ma, Luke Zettlemoyer, and Omer Levy. Transfusion: Predict the next token and diffuse images with one multi-modal model. In *ICLR*, 2025.

[353] Z Zhou, Y Zhu, M Zhu, J Wen, N Liu, and Z Xu. : Unified multimodal understanding and robot control with vision-language-action model. In *EMNLP*, 2025.

[354] Fengzhe Zhou, Jiannan Huang, Jialuo Li, Deva Ramanan, and Humphrey Shi. : A comprehensive benchmark for physical AI. , 2025.

[355] Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, et al. : Towards spatial referring with reasoning in vision-language models for robotics. In *NeurIPS*, 2025.

[356] Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. : Enhancing vision-language understanding with advanced large language models. In *ICLR*, 2024.

[357] Fangqi Zhu, Hongtao Wu, Song Guo, Yuxiao Liu, Chilam Cheang, and Tao Kong. : Learning interactive real-robot action simulators. In *ICCV*, 2025.

[358] Christian Zimmermann and Thomas Brox. Learning to estimate 3D hand pose from single RGB images. In *ICCV*, 2017.

[^1]: Contributors and acknowledgments are listed in Appendix G.

[^2]: We found that the public PAIBench-G Image-to-Video leaderboard results (judged by Qwen3-VL-235B-A22B) were not reproducible. We therefore use Qwen2.5-VL-72B-Instruct as the domain-score judge for our internal evaluation (Table 12) and independently submit to the public leaderboard; on both, Cosmos3-Super and Cosmos3-Nano rank first and second overall.
