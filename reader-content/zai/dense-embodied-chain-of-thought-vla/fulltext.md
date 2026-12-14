---
id: zai:dense-embodied-chain-of-thought-vla
title: Training Vision-Language-Action Models with Dense Embodied Chain-of-Thought Supervision
source_url: https://arxiv.org/abs/2606.30552v2
source_sha256: 49a78d032d84ebab80bb8f4ee589d9169ca7be8c13c07d5aae0cbcafe7cc8729
arxiv_id: 2606.30552
arxiv_version: v2
arxiv_eprint_sha256: e6b1ee3ce2edcff457039a3cd0a27eff30aa8be11a170c4f7dee6985ab2c7142
arxiv_main_tex: neurips_2025.tex
---
# Training Vision-Language-Action Models with Dense Embodied Chain-of-Thought Supervision

Haoyang Li<sup>1,</sup> Guanlin Li<sup>1,\*</sup> Youhe Feng<sup>1,\*</sup> Chen Zhao<sup>1,\*</sup> Zhuoran Wang<sup>1,\*</sup>\
**Yang Li<sup>1,\*</sup> Qizhe Wei<sup>1</sup> Shifeng Bao<sup>1,\*</sup>**\
**Haitao Shen<sup>1</sup> Yihan Zhao<sup>1</sup> Tong Yang<sup>2</sup> Jing Zhang<sup>1</sup>**\
<sup>1</sup>Renmin University of China <sup>2</sup>Zhipu AI

**Abstract**

Cross-embodiment transfer in vision-language-action (VLA) models remains challenging because low-level state and action spaces differ fundamentally across robot platforms. We observe that the high-level cognitive process underlying manipulation, including scene perception, object identification, task planning, and sub-task decomposition, is largely shared across embodiments. Based on this observation, we present **ZR-0**, a 2.6 billion parameter end-to-end VLA model that uses dense Embodied Chain-of-Thought (ECoT) supervision to align cross-embodiment representations within the vision-language model (VLM). ZR-0 adopts a dual-stream architecture: a pre-trained VLM (System 2) generates structured ECoT reasoning during training, while a Diffusion Transformer-based action expert (System 1) produces continuous action chunks via flow matching. The two components are coupled through cross-attention, with an attention mask that restricts the action expert to input prompt features only, enabling ECoT generation to be entirely skipped at inference without any performance loss. ZR-0 is pre-trained on ProcCorpus-60M, a large-scale dataset comprising approximately 60 million frames (approximately 1,000 hours) from over 400K trajectories, with dense ECoT annotations covering 96.8% of all frames. We evaluate ZR-0 on three simulation benchmarks spanning single-arm (LIBERO), bimanual (RoboTwin 2.0), and humanoid (RoboCasa GR-1 Tabletop) embodiments, as well as real-world experiments on the xArm platform, demonstrating strong performance across all settings. Code and model checkpoints are available at <https://github.com/RUCKBReasoning/ZR-0>.

# 1 Introduction

Building generalist robots capable of performing diverse manipulation tasks across different embodiments is a central goal of embodied AI. Inspired by the success of large-scale pre-training in natural language processing and computer vision, the robotics community has increasingly adopted vision-language-action (VLA) models \[8, 6, 11, 45, 29\] as a paradigm for learning general-purpose robotic policies. By pre-training on large-scale robotics datasets aggregated from diverse sources \[39, 28, 2, 21\], these models aim to acquire transferable physical commonsense and manipulation skills that can be efficiently adapted to new tasks, scenes, and robot embodiments.

A key promise of this paradigm lies in *cross-embodiment transfer*: training a single model on data from many heterogeneous robots, so that knowledge learned from one embodiment benefits others. However, achieving effective cross-embodiment transfer remains a fundamental challenge. Different robot platforms vary substantially in their kinematic configurations (e.g., 6-DoF vs. 7-DoF arms), control interfaces (e.g., joint position vs. end-effector pose with varied rotation representations), base types (e.g., fixed-base vs. mobile), and sensor setups. These differences manifest as heterogeneous state and action spaces, where individual dimensions carry different physical meanings across embodiments. Existing approaches address this primarily through format-level techniques such as zero-padding and per-embodiment normalization \[8, 6\]. Other methods attempt to define a unified action space by assigning fixed semantic roles to each dimension \[36, 3, 56\]. However, even when actions are placed into corresponding dimensions, the same dimension (e.g., joint 1) can carry different physical meanings across embodiments, since the rotation axis and range of each joint differ from one robot to another. These format-level solutions enable joint training but do not resolve the deeper challenge of *semantic alignment*: ensuring that the model learns shared, transferable representations rather than merely fitting embodiment-specific patterns within a unified architecture.

While low-level state and action spaces are inherently embodiment-specific, the high-level cognitive process underlying manipulation, such as perceiving the scene, reasoning about task progress, planning the next steps, and identifying target objects, is largely *shared* across embodiments. A robot arm picking up a cup from a table follows a similar cognitive trajectory regardless of whether the arm has 6 or 7 degrees of freedom. This embodiment-agnostic reasoning constitutes the transferable knowledge that cross-embodiment pre-training should capture.

Based on this observation, we present **ZR-0**, a 2.6 billion parameter end-to-end VLA model that leverages **Embodied Chain-of-Thought (ECoT)** reasoning as a dense supervision signal to align cross-embodiment representations. ZR-0 adopts a dual-stream architecture inspired by the System 1/System 2 cognitive framework: **System 2**, a pre-trained vision-language model (VLM), processes visual observations and task instructions to produce structured ECoT reasoning that captures embodiment-agnostic understanding of the current scene and task; **System 1**, a Diffusion Transformer (DiT)-based action expert, takes the VLM representations and maps them to embodiment-specific continuous action chunks via flow matching. The two systems are connected through cross-attention, enabling rich information flow from reasoning to action.

Crucially, while ECoT supervision is used during training to drive the VLM to learn semantically aligned, transferable representations, ECoT text generation is *entirely omitted at inference*. By applying a cross-attention mask that restricts the action expert to attend only to the VLM’s input prompt features, a single forward pass of the VLM suffices to produce all features required by the action expert. This design retains the representational benefits of ECoT without incurring its inference cost.

ZR-0 is pre-trained on ProcCorpus-60M \[22\], a large-scale ECoT-enriched robotic dataset comprising approximately 60 million frames (approximately 1,000 hours) from over 400K trajectories across diverse embodiments. Each frame is annotated with a structured ECoT sequence consisting of a scene description, task progress assessment, future plan, decomposed atomic sub-task actions, target object bounding boxes, and discretized action tokens, collectively bridging high-level language instructions and low-level control in an embodiment-agnostic format. This dense ECoT supervision across heterogeneous embodiments is what enables ZR-0 to learn aligned, transferable representations.

We evaluate ZR-0 on three simulation benchmarks covering single-arm (LIBERO), bimanual (RoboTwin 2.0), and humanoid (RoboCasa GR-1 Tabletop) embodiments, as well as real-world experiments on the xArm platform. Results demonstrate that ZR-0 achieves strong performance across all settings, validating the effectiveness of dense ECoT supervision for cross-embodiment VLA training.

# 2 Related Work

**Vision-Language-Action (VLA) Models.** Leveraging the rich visual and linguistic knowledge encoded in pretrained vision-language models (VLMs), vision-language-action (VLA) models \[6, 8, 25, 11, 46, 45, 42, 30, 19, 62, 26, 52, 10, 56, 1, 41, 31, 59\] have become a prominent paradigm for learning generalist robotic policies. Early VLA approaches, including RT-2 \[65\], OpenVLA \[29\], and FAST \[41\], represent continuous actions as discrete tokens, thereby aligning action prediction with the autoregressive generation framework of VLMs. While this design enables straightforward integration with standard VLM training pipelines, it introduces sequential decoding overhead and can suffer from precision loss due to action tokenization and detokenization.

To address these limitations, $\pi_0$ \[8\] proposes a Mixture-of-Transformers architecture that combines a pretrained VLM with a flow-matching-based action expert, allowing continuous action chunks to be predicted directly for high-frequency control. $\pi_{0.5}$ \[25\] further augments this architecture with high-level subtask planning, improving long-horizon task execution and generalization. GR00T N1 \[6\] continues this line of work by replacing the Mixture-of-Transformers-based action expert with a cross-attention-based Diffusion Transformer (DiT) \[40\], enabling more flexible combinations of VLM backbones and action experts. ZR-0 is also built on a dual-stream VLA architecture, but differs from these approaches by introducing dense ECoT supervision into the VLM stream to improve cross-embodiment representation learning.

**Vision-Language Data Co-training for Robot Learning.** Robot demonstration data is costly to collect and limited in scale. In addition, fine-tuning on robot trajectories with action-only supervision can erode the general visual and linguistic capabilities inherited from pretrained VLMs, reducing policy generalization. To mitigate these issues, recent works co-train robotic data with auxiliary vision-language (VL) data \[30, 18, 25, 56, 1, 42, 32, 64, 51, 31, 59, 13\] to preserve broad VLM knowledge while adapting models to robotic control.

Some approaches use general-purpose VL corpora, including visual question answering, image captioning, OCR, and visual grounding datasets \[17, 33, 47, 55, 57, 35\], to maintain broad visual and language understanding during VLA fine-tuning. Others construct *embodied reasoning* VL data directly from robot trajectories \[58, 31, 59, 56, 27, 51\], providing fine-grained supervision such as scene descriptions, spatial understanding, subtask prediction, and motion planning. Because such supervision is tightly coupled to the manipulation context, it is often more directly useful for downstream action prediction. The ECoT framework used in ZR-0 follows this second line of work, but focuses on aligning VLM representations across heterogeneous embodiments through dense reasoning supervision at scale.

# 3 ZR-0

We present ZR-0, a 2.6 billion parameter end-to-end Vision-Language-Action (VLA) model that combines embodied chain-of-thought (ECoT) reasoning with diffusion-based action generation. ZR-0 is designed to accommodate diverse robot embodiments, ranging from single arms (e.g., Franka, XArm) to bimanual platforms (e.g., AgiBot G1, Agilex). To this end, ZR-0 is trained on ProcCorpus-60M \[22\], a large-scale ECoT-enhanced robotic dataset constructed by aggregating several major open-source robot datasets (including Open X-Embodiment \[39\], DROID \[28\], RH20T \[21\], and more) and automatically annotating every frame with structured ECoT reasoning via a dedicated pipeline. ProcCorpus-60M spans a diverse range of tasks, scenes, embodiments, and behaviors, enabling ZR-0 to acquire generalizable and transferable physical commonsense for robot control.

## 3.1 Model Architecture

As illustrated in Figure 1, ZR-0 adopts a dual-stream architecture inspired by the System 1 / System 2 cognitive framework. **System 2** is a pre-trained vision-language model (VLM) that processes task instructions and image observations to produce structured ECoT reasoning. **System 1** is a Diffusion Transformer (DiT)-based action expert that generates a chunk of $H$ continuous actions via flow matching. The two components are coupled through cross-attention, allowing the action expert to condition on the VLM’s representations. This architecture flexibly integrates high-level reasoning with low-level continuous control, enabling both interpretable decision-making and precise, high-frequency action generation.

![](images/275cb57a6a4cd5320be348d206b89468a7a81e9e4eb4f6437131de21da09f83b.webp)

Figure 1: The framework of ZR-0. ZR-0 combines a vision-language model (VLM) with a Diffusion Transformer (DiT)-based action expert. Joint training is performed on embodied chain-of-thought (ECoT) via next-token prediction, and on continuous actions using denoising vector field prediction.

**Vision-Language Model (System 2).** Pre-trained on web-scale multimodal data, VLMs encode rich visual and linguistic knowledge that provides a strong foundation for robotic policy learning \[29, 8, 6, 25, 11\]. In ZR-0, the VLM is initialized from Qwen3-VL-2B-Instruct \[4\]. Given a natural language task instruction $l$ and image observations $o_{t} = [img_{t}^{1}, \ldots, img_{t}^{n}]$ from $n$ camera views at timestep $t$, the VLM is trained to generate an ECoT reasoning sequence $r_{t}$.

Prior work \[13, 58\] has shown that ECoT supervision provides rich gradient signals that improve the VLM’s learned representations, which in turn benefit downstream action prediction. In practice, we extract features from the last-layer hidden states of the VLM, denoted $f_{t}$, and pass them to the action expert. All input images are resized to $224 \times 224$.

**Diffusion Transformer-based Action Expert (System 1).** To model actions in continuous spaces, we employ a variant of the Diffusion Transformer (DiT) \[40\] as the action expert. Given VLM features $f_{t}$ and the robot state vector $s_t$, the action expert is trained via flow matching to predict an action chunk $A_{t} = [a_{t}, a_{t+1}, \ldots, a_{t+H-1}]$. As shown in Figure 1, the action expert consists of a state encoder, an action encoder, a stack of DiT blocks, and an action decoder, where the encoders and decoder are implemented as MLPs.

For VLM feature integration, the DiT blocks follow a repeating pattern of one self-attention layer followed by three cross-attention layers. In self-attention layers, bidirectional attention is applied between state and action tokens to facilitate feature fusion. In cross-attention layers, state and action tokens serve as queries while the VLM’s output features serve as keys and values. Crucially, we apply an attention mask that restricts the action expert to attend only to the VLM’s features corresponding to the input prompt (i.e., task instruction and images), excluding the ECoT tokens. This design choice is what enables ZR-0 to skip ECoT generation entirely at inference: a single forward pass of the VLM over the input prompt suffices to produce all features required by the action expert, without the need for autoregressive ECoT decoding. Unlike the 1:1 self-attention-to-cross-attention ratio used in GR00T N1 \[6\], our 1:3 ratio increases the proportion of cross-modal interaction, allowing the action expert to more thoroughly absorb task instructions and visual observations from the VLM.

## 3.2 Pre-Training Data

**ProcCorpus-60M.** Since ZR-0 relies on ECoT supervision to learn cross-embodiment aligned representations, the training corpus must provide dense ECoT annotations across diverse embodiments. We adopt ProcCorpus-60M \[22\] as the primary training corpus for ZR-0. ProcCorpus-60M aggregates over 60 million frames (approximately 1,000 hours) from more than 400K trajectories sourced from a diverse collection of real-robot and simulated datasets, including DROID \[28\], Bridge \[48\], Fractal \[9\], RH20T \[21\], several Open X-Embodiment subsets \[39\], and others. Critically, ProcCorpus-60M provides dense Embodied Chain-of-Thought (ECoT) annotations for nearly every frame (96.8% annotation coverage), generated through an automated VLM-based annotation pipeline \[22\]. This dense supervision across heterogeneous embodiments is what enables ZR-0 to learn aligned, transferable representations through ECoT.

**Components of ECoT and Their Roles.** Each ECoT annotation is a structured sequence comprising six components, each designed to strengthen a specific aspect of the VLM’s capabilities:

- **Scene Description:** A textual depiction of the current visual scene. This component trains the VLM to improve object recognition capabilities, strengthening its ability to identify task-relevant objects in the workspace.

- **Progress Assessment:** A brief reasoning passage that evaluates what has been accomplished so far, followed by a binary completion indicator (Yes/No). This component trains the VLM to perceive task progress.

- **Future Plan:** A free-form natural language description reasoning about what remains to be accomplished to fulfill the instruction. This component trains the VLM to perform temporal reasoning and long-horizon planning based on the current observation and task progress.

- **To-Do Actions:** A structured decomposition of the future plan into a list of atomic sub-tasks, each expressed as an imperative sentence in the form *Verb + Object \[+ Prepositional Phrase\]* (e.g., “Grasp the blue plate from the towel.”, “Place the blue plate into the dish rack.”). While the future plan captures the overall remaining intent in natural language, to-do actions refine it into fine-grained, executable steps. By expressing these sub-goals in an embodiment-agnostic format, this component serves as a key mechanism for cross-embodiment alignment, since the same sub-task decomposition applies regardless of the underlying robot hardware.

- **Target Objects:** Bounding boxes in standard JSON format localizing the object(s) relevant to the current manipulation step (e.g., `{"blue plate": [120, 85, 340, 260]}`). This visual grounding supervision directs the model’s spatial attention toward task-critical regions, improving generalization across camera viewpoints and scene layouts.

- **Discrete Actions:** Embodiment-specific discrete action tokens produced by the FAST tokenizer \[41\]. These tokens provide a compact bridge between the high-level, embodiment-agnostic reasoning in the preceding ECoT components and the low-level continuous control of the action expert.

**Mixing General Vision-Language Data.** In addition to robotic trajectory data, we mix general-purpose vision-language datasets, including CapsFusion \[55\] and Pixmo \[17\], into the pre-training corpus. These datasets cover tasks such as visual question answering, image captioning, and visual grounding. Unlike ECoT-annotated robot data, which provides supervision for both the VLM and the action expert, these pure VL data points are used to train the VLM only via standard language modeling, with no action prediction involved. This co-training strategy preserves the VLM’s general visual perception and language understanding capabilities acquired during its original pre-training, mitigating catastrophic forgetting and thereby improving ZR-0’s robustness to novel scenes and its ability to follow diverse natural language instructions.

## 3.3 Training Objective

ZR-0 is jointly optimized with two complementary objectives: (1) next-token prediction for ECoT reasoning, and (2) denoising vector field prediction for continuous action generation.

For ECoT generation, we adopt a standard next-token prediction loss \[43\]: $$\mathcal{L}_{\mathrm{ntp}} = - \mathbb{E}_{D} \left[ \sum_{i} \log \pi_{\theta'}(r_{t}^{i}\mid l, o_{t}, r_{t}^{<i}) \right],$$ where $D$ denotes the training dataset, $\theta'$ the VLM parameters, $l$ the task instruction, $o_{t}$ the image observations, and $r_{t}^{i}$, $r_{t}^{<i}$ the $i$-th token and all preceding tokens in the ECoT sequence, respectively.

For continuous action chunk prediction, given a ground-truth action chunk $A_{t}$, Gaussian noise $\epsilon \sim \mathcal{N}(0, I)$, and a flow matching timestep $\tau \in [0, 1]$, we construct a noisy action chunk $A_{t}^{\tau} = (1-\tau)\epsilon + \tau A_{t}$. The whole model is trained to approximate the denoising vector field $A_{t} - \epsilon$ by minimizing: $$\mathcal{L}_{\mathrm{fm}} = \mathbb{E}_{D, \tau, \epsilon} \left[ \left\| \pi_\theta(l, o_{t}, s_{t}, A_{t}^{\tau}, \tau) - (A_{t} - \epsilon) \right\|^2 \right],$$ where $l$ is the task instruction and $o_t$ the image observations. Following Black et al. \[8\], we sample $\tau$ from a $\mathrm{Beta}(1.5, 1.0)$ distribution to emphasize noisier timesteps during training. Internally, the VLM first encodes $l$ and $o_t$ into features $f_t$, and a cross-attention mask restricts the action expert to attend only to features corresponding to the input prompt (excluding ECoT tokens), as described in Section 3.1.

The overall loss is a weighted sum of the two objectives: $$\mathcal{L} = \mathcal{L}_{\mathrm{ntp}} + \alpha\,\mathcal{L}_{\mathrm{fm}},$$ where $\alpha \in \mathbb{R}$ controls the trade-off. Notably, $\mathcal{L}_{\mathrm{ntp}}$ updates only the VLM parameters, while $\mathcal{L}_{\mathrm{fm}}$ propagates gradients through both the action expert and the VLM (via $f_t$).

## 3.4 Inference

At inference time, ZR-0 receives the task instruction $l$, image observations $o_t$, and robot state $s_t$ from the environment. A noisy action chunk is initialized from Gaussian noise, $A_{t}^{0} \sim \mathcal{N}(0, I)$, and iteratively refined via forward Euler integration: $$A_{t}^{\tau+\frac{1}{N}} = A_{t}^{\tau} + \frac{1}{N} \cdot \pi_\theta(l, o_{t}, s_{t}, A_{t}^{\tau}, \tau),$$ where $N$ is the number of denoising steps and $\tau$ is initialized to $0$ and incremented by $1/N$ after each step. After $N$ iterations, $A_{t}^{1}$ yields the predicted action chunk.

Importantly, although ECoT is used as a training supervision signal, ZR-0 does not generate ECoT sequences at inference time. By bypassing costly autoregressive text generation, ZR-0 achieves substantially lower inference latency while retaining the representational benefits of ECoT \[13\]. On a single NVIDIA A6000 GPU with `bfloat16` precision, generating an action chunk takes approximately 90 ms, yielding an effective control frequency well suited for real-time deployment.

# 4 Experiments

We evaluate ZR-0 on three simulation benchmarks, LIBERO (single-arm), RoboTwin 2.0 (bimanual), and RoboCasa GR-1 Tabletop (humanoid), as well as real-world experiments on the xArm platform, covering diverse embodiments, tasks, and scene configurations.

![](images/d318d6c2c976696f83d47ecb1585aa8e5ef14ab33c4d9468c7e595352fb86d61.webp)

Figure 2: Examples of real-world robotic environments and task setups. We evaluate ZR-0 on four diverse tasks to assess its capabilities in instruction following, color understanding, long-horizon planning, spatial reasoning, and OCR-based reasoning.

## 4.1 Experimental Setup

### 4.1.1 Evaluation Benchmarks

**LIBERO.** LIBERO \[34\] is a robotic manipulation benchmark designed to evaluate policy generalization across different task compositions, object configurations, and spatial arrangements. It comprises four evaluation suites (Spatial, Object, Goal, and Long), each targeting a distinct aspect of robotic generalization. We train a single model on all 1,693 training trajectories spanning 40 tasks.

**RoboTwin 2.0.** RoboTwin 2.0 \[12\] is a challenging simulated benchmark for robotic manipulation. We evaluate on the ALOHA embodiment across all 50 tasks. For each task, the benchmark provides 50 demonstrations under clean scenes and 500 demonstrations under domain-randomized scenes (with randomization along five axes: clutter, lighting, background, tabletop height, and language instructions), yielding 27,500 training demonstrations in total. We merge the clean and randomized demonstrations and train a single model across all 50 tasks.

**RoboCasa GR-1 Tabletop.** We also introduce RoboCasa GR-1 Tabletop as a evaluation benchmark built upon the RoboCasa simulation platform \[38\]. This benchmark deploys the GR-1 humanoid robot in simulated tabletop environments, comprising 24 manipulation tasks that cover common sensorimotor skills such as picking, placing, and manipulating household objects. The use of a humanoid embodiment provides a complementary evaluation axis to the single-arm (LIBERO) and bimanual (RoboTwin 2.0) settings. We train a single model across all 24 tasks.

**Real-World (xArm).** We conduct real-world experiments on an xArm robotic arm. We collect over 2,000 teleoperated trajectories spanning 4 manipulation tasks with 50+ distinct objects at 5 Hz control frequency. The tasks include Push Blocks, Clean Table, Pick & Place, and Hang Cups, as illustrated in Figure 2. During evaluation, each trial uses different object placements, task instructions (selected from the training set or freely rephrased), and randomly placed distractor objects, to evaluate the model’s generalization under out-of-distribution conditions.

| Model | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 | Avg. |
|:---|:--:|:--:|:--:|:--:|:--:|
| OpenVLA \[29\] | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 |
| CoT-VLA \[61\] | 87.5 | 91.6 | 87.6 | 69.0 | 83.9 |
| $\pi_{0}$ \[8\] | 96.8 | 98.8 | 95.8 | 85.2 | 94.2 |
| NORA-1.5 \[24\] | 97.3 | 96.4 | 94.5 | 89.6 | 94.5 |
| $\pi_{0.5}$ \[25\] | 98.8 | 98.2 | 98.0 | 92.4 | 96.9 |
| GR00T-N1.7 \[7\] | 97.7 | 97.5 | 98.5 | 94.4 | 97.0 |
| DeepThinkVLA \[54\] | 96.6 | 99.0 | 96.4 | 96.2 | 97.0 |
| MolmoAct2 \[20\] | 97.8 | 100.0 | 97.8 | 93.2 | 97.2 |
| ZR-0 | 97.4 | 99.4 | 98.0 | 96.4 | **97.8** |

Table 1: Evaluation results on LIBERO (Success Rate, %).

### 4.1.2 Evaluation metric.

We report the success rate (SR) as the main metric across three simulation benchmarks. For each episode, the score is binary: 1 if the task is successfully completed and 0 otherwise. We evaluate with 50 episodes per task for LIBERO, and 100 episodes per task for RoboTwin 2.0 (under both clean and randomized settings) and RoboCasa GR-1 Tabletop. For real-world experiments, we conduct 10 trials per task and adopt a task progress score $S \in [0, 100]$, where each task is decomposed into a sequence of sub-steps and scored according to a task-specific rubric.

### 4.1.3 Implementation Details

ZR-0 comprises approximately 2.6 billion parameters in total: 2.1 billion in the VLM (initialized from Qwen3-VL-2B-Instruct) and 500 million in the DiT-based action expert. During pre-training, the action chunk length is $H=32$, the global batch size is 1,024, and the loss weight is $\alpha=5$. To accommodate the variability in state and action dimensions across embodiments, we pad both states and actions to 64 dimensions with zeros, and mask the loss on padded dimensions so that they do not contribute gradients during training. Each dimension is min-max normalized using the 1st and 99th percentiles of the training data. We use the AdamW optimizer \[37\] with $\beta_1{=}0.9$, $\beta_2{=}0.95$, and $\epsilon{=}10^{-8}$. The learning rate follows a cosine schedule with a linear warm-up over the first 5% of steps, ramping from $0$ to a peak of $3 \times 10^{-5}$ and decaying to $3 \times 10^{-6}$. Training uses `bfloat16` mixed precision with gradient clipping at 1.0. We employ DeepSpeed ZeRO \[44\] for memory-efficient distributed training, together with Flash-Attention 2 \[16\] and gradient checkpointing to further reduce memory consumption.

### 4.1.4 Post-training and inference setting.

We post-train ZR-0 on each benchmark’s training demonstrations with a batch size of 64, a loss weight of $\alpha=1$, and an action chunk length of $H=10$ for LIBERO and $H=16$ for RoboTwin 2.0, RoboCasa GR-1 Tabletop, and real-world xArm. To ensure a fair comparison with baseline methods, the post-training stage follows a standard protocol using only the publicly available benchmark training data, without any ECoT supervision or VL data co-training. Both ECoT and VL data are used exclusively during pre-training to improve the cross-embodiment representations learned by the VLM. At inference time, ZR-0 generates an action chunk via flow matching, executes it in the environment, and then re-plans from the latest observations.

|  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Task | GR00T | Qwen3PI \[14\] | VP | ABot | JoyAI | ZR-0 |
|  | -N1.6 \[7\] |  | -VLA \[49\] | -M0 \[53\] | -RA \[60\] |  |
| BottleToCabinetClose | 51.5 | 26.0 | 54.0 | 86.0 | 84.0 | 39.0 |
| CanToDrawerClose | 13.0 | 62.0 | 72.0 | 74.0 | 90.0 | 47.0 |
| CupToDrawerClose | 8.5 | 42.0 | 44.0 | 48.0 | 48.0 | 20.0 |
| MilkToMicrowaveClose | 14.0 | 50.0 | 74.0 | 46.0 | 84.0 | 45.0 |
| PotatoToMicrowaveClose | 41.5 | 42.0 | 34.0 | 50.0 | 70.0 | 59.0 |
| WineToCabinetClose | 16.5 | 32.0 | 48.0 | 66.0 | 54.0 | 40.0 |
| CuttingboardToBasket | 58.0 | 40.0 | 66.0 | 70.0 | 88.0 | 82.0 |
| CuttingboardToCardboardbox | 46.5 | 46.0 | 54.0 | 58.0 | 46.0 | 79.0 |
| CuttingboardToPan | 68.5 | 60.0 | 74.0 | 76.0 | 92.0 | 92.0 |
| CuttingboardToPot | 65.0 | 40.0 | 54.0 | 66.0 | 80.0 | 85.0 |
| CuttingboardToTieredbasket | 46.5 | 44.0 | 56.0 | 38.0 | 36.0 | 80.0 |
| PlacematToBasket | 58.5 | 44.0 | 48.0 | 52.0 | 76.0 | 78.0 |
| PlacematToBowl | 57.5 | 52.0 | 74.0 | 66.0 | 52.0 | 87.0 |
| PlacematToPlate | 63.0 | 50.0 | 70.0 | 60.0 | 38.0 | 88.0 |
| PlacematToTieredshelf | 28.5 | 28.0 | 26.0 | 26.0 | 14.0 | 46.0 |
| PlateToBowl | 57.0 | 52.0 | 52.0 | 54.0 | 48.0 | 82.0 |
| PlateToCardboardbox | 43.5 | 40.0 | 44.0 | 48.0 | 38.0 | 81.0 |
| PlateToPan | 51.0 | 36.0 | 56.0 | 66.0 | 46.0 | 89.0 |
| PlateToPlate | 78.7 | 48.0 | 62.0 | 64.0 | 88.0 | 85.0 |
| TrayToCardboardbox | 51.5 | 34.0 | 44.0 | 54.0 | 82.0 | 81.0 |
| TrayToPlate | 71.0 | 64.0 | 66.0 | 68.0 | 88.0 | 81.0 |
| TrayToPot | 64.5 | 44.0 | 38.0 | 64.0 | 88.0 | 74.0 |
| TrayToTieredbasket | 57.0 | 50.0 | 58.0 | 60.0 | 62.0 | 74.0 |
| TrayToTieredshelf | 31.5 | 28.0 | 24.0 | 38.0 | 24.0 | 50.0 |
| Average | 47.6 | 43.9 | 53.8 | 58.3 | 63.2 | **69.3** |

## 4.2 Experimental Results

### 4.2.1 Simulation Experiments

Table 1, 2, and 3 summarize the simulation results across three embodiments. ZR-0 achieves competitive performance on all three benchmarks: 97.8% on LIBERO, 69.3% on RoboCasa GR-1 Tabletop, and 88.70%/87.98% (Clean/Randomized) on RoboTwin 2.0. These results span single-arm, humanoid, and bimanual embodiments, all fine-tuned from the same pre-trained checkpoint, supporting the effectiveness of ECoT-supervised pre-training for cross-embodiment adaptation.

On LIBERO, the performance gap between methods is most visible on LIBERO-10, the long-horizon suite that chains multiple manipulation sub-goals. ZR-0 reaches 96.4% on this suite, 4.0 points above $\pi_{0.5}$. The other three suites are largely saturated across recent methods, making LIBERO-10 the primary differentiating factor.

On RoboCasa GR-1 Tabletop, ZR-0 achieves 69.3% average success rate, outperforming the next best method (JoyAI-RA, 63.2%) by 6.1 points. Compared with JoyAI-RA, ZR-0 shows substantial improvements on pick-and-place tasks, for example CuttingboardToTieredbasket (80% vs. 36%), PlacematToPlate (88% vs. 38%), PlateToPan (89% vs. 46%), and PlateToBowl (82% vs. 48%). However, ZR-0 underperforms on the six Close tasks that require multi-phase interactions with cabinets, drawers, and microwaves (e.g., BottleToCabinetClose 39% vs. 84%, CanToDrawerClose 47% vs. 90%). These results suggest that pick-and-place, the most prevalent manipulation primitive in the pre-training corpus, benefits most from ECoT-supervised representation alignment and transfers effectively to downstream tasks. In contrast, closing actions (e.g., shutting cabinets, drawers, and microwaves) appear far less frequently in the pre-training data, limiting the model’s ability to learn well-aligned representations for these behaviors.

On RoboTwin 2.0, ZR-0 achieves slightly better performance than LingBot-VLA while using a substantially smaller pre-training corpus (approximately 1,000 hours versus 20,000 hours). ZR-0 reaches at or near 100% success rate on several tasks under both Clean and Randomized settings (GrabRoller, HandoverMic, ShakeBottle). On tasks that specifically require bimanual coordination (HandoverBlock 93/87%, HandoverMic 100/99%, PickDualBottles 97/98%), ZR-0 also demonstrates strong performance. On multi-step tasks that require three sequential operations (e.g., BlocksRankingRGB 92/91%, StackBlocksThree 86/88%, StackBowlsThree 79/88%), ZR-0 also shows competitive results, with notably higher Randomized scores than Clean on some tasks (e.g., BlocksRankingSize 70$\to$81%, StackBowlsThree 79$\to$88%), likely benefiting from the diverse open-world scenes encountered through VL data co-training during pre-training. More broadly, the performance gap between Clean and Randomized settings is small across the board: ZR-0 drops only 0.72 points on average, compared to 1.64 for Motus and 5.98 for $\pi_{0.5}$, suggesting stronger robustness to visual variations in clutter, lighting, and background.

| Task | $\pi_0$ \[8\] | $\pi_{0.5}$ \[25\] | X-VLA \[63\] | Motus \[5\] | LB-VLA \[50\] | ZR-0 |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-7 (lr)8-9 (lr)10-11 (lr)12-13 | Clean | Rand. | Clean | Rand. | Clean | Rand. | Clean | Rand. | Clean | Rand. | Clean | Rand. |
| AdjustBottle | 99 | 95 | 100 | 99 | 100 | 99 | 89 | 93 | 100 | 100 | 100 | 99 |
| BeatBlockHammer | 79 | 84 | 96 | 93 | 92 | 88 | 95 | 88 | 92 | 89 | 85 | 88 |
| BlocksRankingRGB | 80 | 63 | 92 | 85 | 83 | 83 | 99 | 97 | 92 | 91 | 92 | 91 |
| BlocksRankingSize | 14 | 5 | 49 | 26 | 67 | 74 | 75 | 63 | 76 | 70 | 70 | 81 |
| ClickAlarmclock | 77 | 68 | 98 | 89 | 99 | 99 | 100 | 100 | 97 | 43 | 96 | 82 |
| ClickBell | 71 | 48 | 99 | 66 | 100 | 100 | 100 | 100 | 43 | 36 | 90 | 83 |
| DumpBinBigbin | 88 | 83 | 92 | 97 | 79 | 77 | 95 | 91 | 97 | 97 | 94 | 93 |
| GrabRoller | 98 | 94 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| HandoverBlock | 47 | 31 | 66 | 57 | 73 | 37 | 86 | 73 | 99 | 93 | 93 | 87 |
| HandoverMic | 97 | 97 | 98 | 97 | 0 | 0 | 78 | 63 | 100 | 99 | 100 | 99 |
| $\vdots$ |  |  |  |  |  |  |  |  |  |  |  |  |
| StackBlocksThree | 72 | 52 | 91 | 76 | 6 | 10 | 91 | 95 | 60 | 62 | 86 | 88 |
| StackBlocksTwo | 93 | 79 | 97 | 100 | 92 | 87 | 100 | 98 | 95 | 93 | 95 | 91 |
| StackBowlsThree | 77 | 75 | 77 | 71 | 76 | 86 | 79 | 87 | 80 | 81 | 79 | 88 |
| StackBowlsTwo | 94 | 95 | 95 | 96 | 96 | 93 | 98 | 98 | 95 | 93 | 94 | 92 |
| StampSeal | 46 | 33 | 79 | 55 | 76 | 82 | 93 | 92 | 90 | 90 | 92 | 92 |
| TurnSwitch | 41 | 42 | 62 | 54 | 40 | 61 | 84 | 78 | 71 | 76 | 83 | 78 |
| Average | 65.92 | 58.40 | 82.74 | 76.76 | 72.80 | 72.84 | 88.66 | 87.02 | 88.56 | 86.68 | **88.70** | **87.98** |

### 4.2.2 Real-World Experiments

We compare ZR-0 with $\pi_{0.5}$ on four real-world xArm tasks, each designed to probe a different capability. As shown in Table 4, ZR-0 achieves an average task progress score of 76.0, outperforming $\pi_{0.5}$ (67.8) by 8.2 points.

**Push Blocks** tests fine-grained manipulation of small objects and OCR-based reasoning, as the model must read letters printed on wooden blocks to identify the correct targets. ZR-0 scores 94.0 on this task, a 27.9-point improvement over $\pi_{0.5}$ (66.1), the largest gain among the four tasks. We attribute this to VL data co-training and ECoT reasoning, which preserves the VLM’s original text recognition capability that would otherwise degrade under action-only fine-tuning. **Clean Table** evaluates long-horizon execution, requiring the model to repeatedly pick up objects and place them into a designated area across many sequential steps. ZR-0 scores 73.4 versus 63.3 for $\pi_{0.5}$. This improvement aligns with the role of the To-Do Actions component in ECoT, which decomposes long-horizon goals into atomic, embodiment-agnostic sub-tasks and provides explicit alignment for the pick-and-place primitive. **Pick & Place** focuses on spatial reasoning and referential language understanding (e.g., “Put the green apple on the plate with a banana.”), where ZR-0 scores 66.7 versus 56.7 for $\pi_{0.5}$. This gain can be traced to ECoT’s Scene Description and Target Objects components, which train the VLM to perceive object spatial relationships and ground task-relevant regions in the visual observation.

On **Hang Cups**, which requires color understanding to identify the target cup and precise dexterous control to align and hang it on a hook, $\pi_{0.5}$ outperforms ZR-0(85.0 vs. 70.0). This task demands fine-grained motor precision that goes beyond high-level reasoning, suggesting that while ECoT supervision strengthens scene understanding and planning, highly precise manipulation may depend more on the scale of action supervision during pre-training.

| Method      | Pick & Place | Hang Cups | Clean Table | Push Blocks |   Avg.   |
|:------------|:------------:|:---------:|:-----------:|:-----------:|:--------:|
| $\pi_{0.5}$ |     56.7     | **85.0**  |    63.3     |    66.1     |   67.8   |
| ZR-0        |   **66.7**   |   70.0    |  **73.4**   |  **94.0**   | **76.0** |

Table 4: Experimental results on real-world xArm platform (Progress Score).

| Method         | LIBERO-Spatial | LIBERO-Object | LIBERO-Goal | LIBERO-10 |   Avg.   |
|:---------------|:--------------:|:-------------:|:-----------:|:---------:|:--------:|
| ZR-0           |    **97.4**    |   **99.4**    |  **98.0**   | **96.4**  | **97.8** |
| \- w/o ECoT PT |      96.8      |     98.6      |    94.8     |   92.6    |   95.7   |

Table 5: Ablation study on LIBERO (Success Rate, %).

## 4.3 Ablation study.

We study the effect of ECoT-supervised pre-training on LIBERO in Table 5. The **w/o ECoT PT** baseline initializes the VLM from the Qwen3-VL-2B-Instruct base model with a randomly initialized action expert and directly fine-tunes on LIBERO, bypassing the ECoT-supervised pre-training stage entirely. Both settings use the same post-training configuration described above. The results show that removing ECoT-supervised pre-training leads to a clear drop in success rate, confirming that the cross-embodiment representations learned during pre-training transfer effectively to downstream tasks. ECoT pre-training provides the VLM with structured supervision for scene understanding, task progress estimation, future planning, and target-object grounding, resulting in stronger initial representations that facilitate more efficient downstream adaptation.

# 5 Discussion

**Scaling Robot Data.** Despite the strong results presented in this work, our current pre-training corpus comprises approximately 1,000 hours of robot data, which is an order of magnitude below leading VLA models such as $\pi_{0}$ \[8\] (over 10,000 hours), LingBot-VLA \[50\] (around 20,000 hours) and Qwen-RobotManip \[56\] (over 30,000 hours). As shown in our RoboCasa experiments, skills that are well-represented in the pre-training data (e.g., pick-and-place) benefit significantly from ECoT-supervised representation alignment, while underrepresented skills (e.g., closing cabinets and drawers) show weaker adaptation. Scaling the pre-training corpus to cover a broader range of manipulation primitives would directly expand the set of skills for which ECoT can learn aligned, transferable representations. Moreover, as suggested by our real-world Hang Cups results, increasing the scale of action supervision during pre-training may also improve fine-grained motor precision for tasks that demand dexterous control beyond high-level reasoning.

**Learning from Human Egocentric Video.** A distinctive property of ECoT is that its structured reasoning (scene descriptions, task planning, sub-task decomposition, and object grounding) is agnostic to whether the manipulation is performed by a robot or a human. This opens a promising avenue for leveraging the vast body of human egocentric video data (e.g., Ego4D \[23\], EPIC-KITCHENS \[15\]) to enhance VLA pre-training. By annotating human manipulation videos with ECoT, the VLM can acquire richer visual and semantic representations of manipulation behaviors at a scale that robot-only data cannot yet provide, without requiring any robot action labels.

**Efficient ECoT Annotation.** Annotating every frame in a robot trajectory with dense ECoT requires substantial computational resources, as each annotation involves a forward pass through a capable VLM. A promising direction for future research is developing strategies to select the most informative frames for ECoT annotation, rather than annotating exhaustively. The goal is to match the representation quality achieved by dense annotation while significantly reducing the annotation cost, making ECoT-based pre-training more scalable and accessible.

# 6 Conclusion

We present ZR-0, a 2.6B parameter VLA model that uses dense Embodied Chain-of-Thought supervision to align cross-embodiment representations within the VLM. By coupling a pre-trained VLM with a DiT-based action expert through cross-attention and restricting the action expert to input prompt features only, ZR-0 benefits from ECoT’s rich training signal while entirely skipping ECoT generation at inference, achieving approximately 100 ms per action chunk on a single H100 GPU. Pre-trained on ProcCorpus-60M (approximately 1,000 hours, 96.8% ECoT annotation coverage), ZR-0 achieves 97.8% on LIBERO, 69.3% on RoboCasa GR-1 Tabletop, and 88.70%/87.98% (Clean/Randomized) on RoboTwin 2.0, all fine-tuned from the same pre-trained checkpoint. Real-world xArm experiments further confirm the benefits of ECoT supervision for scene understanding, spatial reasoning, and long-horizon planning. We hope that ZR-0 demonstrates the potential of structured reasoning supervision as a scalable and embodiment-agnostic approach to cross-embodiment representation learning for VLA models.

## References

[1] Joy Future Academy. Joyai-ra 0.1: A foundation model for robotic autonomy. *CoRR*, abs/2604.20100, 2026. . URL <https://doi.org/10.48550/arXiv.2604.20100>.

[2] AgiBot-World-Contributors, Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xu Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. *CoRR*, abs/2503.06669, 2025. . URL <https://doi.org/10.48550/arXiv.2503.06669>.

[3] I. Apanasevich, M. Artemyev, R. Babakyan, P. Fedotova, Denis Grankin, E. Kupryashin, A. Misailidi, D. Nerus, A. Nutalapati, G. Sidorov, et al. Green-vla: Staged vision-language-action model for generalist robots. *CoRR*, abs/2602.00919, 2026. . URL <https://doi.org/10.48550/arXiv.2602.00919>.

[4] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. *arXiv preprint arXiv:2511.21631*, 2025.

[5] Hongzhe Bi, Hengkai Tan, Shenghao Xie, Zeyuan Wang, Shuhe Huang, Haitian Liu, Ruowen Zhao, Yao Feng, Chendong Xiang, Yinze Rong, et al. Motus: A unified latent action world model. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 35101–35113, 2026.

[6] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. N1: an open foundation model for generalist humanoid robots. *CoRR*, abs/2503.14734, 2025. . URL <https://doi.org/10.48550/arXiv.2503.14734>.

[7] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. *arXiv preprint arXiv:2503.14734*, 2025.

[8] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. ${}_{\mbox{0}}$: A vision-language-action flow model for general robot control. *CoRR*, abs/2410.24164, 2024. . URL <https://doi.org/10.48550/arXiv.2410.24164>.

[9] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alexander Herzog, Jasmine Hsu, et al. robotics transformer for real-world control at scale. In *Robotics: Science and Systems XIX, Daegu, Republic of Korea, July 10-14, 2023*, 2023. . URL <https://doi.org/10.15607/RSS.2023.XIX.025>.

[10] Junhao Cai, Zetao Cai, Jiafei Cao, Yilun Chen, Zeyu He, Lei Jiang, Hang Li, Hengjie Li, Yang Li, Yufei Liu, et al. Internvla-a1: Unifying understanding, generation and action for robotic manipulation. *CoRR*, abs/2601.02456, 2026. . URL <https://doi.org/10.48550/arXiv.2601.02456>.

[11] Chilam Cheang, Sijin Chen, Zhongren Cui, Yingdong Hu, Liqun Huang, Tao Kong, Hang Li, Yifeng Li, Yuxiao Liu, Xiao Ma, et al. technical report. *CoRR*, abs/2507.15493, 2025. . URL <https://doi.org/10.48550/arXiv.2507.15493>.

[12] Tianxing Chen, Zanxin Chen, Baijun Chen, Zijian Cai, Yibin Liu, Zixuan Li, Qiwei Liang, Xianliang Lin, Yiheng Ge, Zhenyu Gu, et al. Robotwin 2.0: A scalable data generator and benchmark with strong domain randomization for robust bimanual robotic manipulation. *arXiv preprint arXiv:2506.18088*, 2025.

[13] William Chen, Suneel Belkhale, Suvir Mirchandani, Oier Mees, Danny Driess, Karl Pertsch, and Sergey Levine. Training strategies for efficient embodied reasoning. *CoRR*, abs/2505.08243, 2025. . URL <https://doi.org/10.48550/arXiv.2505.08243>.

[14] StarVLA Community. Starvla: A lego-like codebase for vision-language-action model developing. *arXiv preprint arXiv:2604.05014*, 2026.

[15] Dima Damen, Hazel Doughty, Giovanni Maria Farinella, Sanja Fidler, Antonino Furnari, Evangelos Kazakos, Davide Moltisanti, Jonathan Munro, Toby Perrett, Will Price, et al. The EPIC-KITCHENS dataset: Collection, challenges and baselines. *IEEE Trans. Pattern Anal. Mach. Intell.*, 43 (11): 4125–4141, 2021. . URL <https://doi.org/10.1109/TPAMI.2020.2991965>.

[16] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. In *The Twelfth International Conference on Learning Representations, ICLR 2024, Vienna, Austria, May 7-11, 2024*. OpenReview.net, 2024. URL <https://openreview.net/forum?id=mZn2Xyh9Ec>.

[17] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art vision-language models. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 91–104. Computer Vision Foundation / IEEE, 2025. . URL <https://openaccess.thecvf.com/content/CVPR2025/html/Deitke_Molmo_and_PixMo_Open_Weights_and_Open_Data_for_State-of-the-Art_CVPR_2025_paper.html>.

[18] Danny Driess, Jost Tobias Springenberg, Brian Ichter, Lili Yu, Adrian Li-Bell, Karl Pertsch, Allen Z. Ren, Homer Walke, Quan Vuong, Lucy Xiaoyang Shi, et al. Knowledge insulating vision-language-action models: Train fast, run fast, generalize better. *CoRR*, abs/2505.23705, 2025. . URL <https://doi.org/10.48550/arXiv.2505.23705>.

[19] Haoquan Fang, Jiafei Duan, Donovan Clay, Sam Wang, Shuo Liu, Weikai Huang, Xiang Fan, Wei-Chuan Tsai, Shirui Chen, Yi Ru Wang, et al. Molmoact2: Action reasoning models for real-world deployment. *CoRR*, abs/2605.02881, 2026. . URL <https://doi.org/10.48550/arXiv.2605.02881>.

[20] Haoquan Fang, Jiafei Duan, Donovan Clay, Sam Wang, Shuo Liu, Weikai Huang, Xiang Fan, Wei-Chuan Tsai, Shirui Chen, Yi Ru Wang, et al. Molmoact2: Action reasoning models for real-world deployment. *arXiv preprint arXiv:2605.02881*, 2026.

[21] Haoshu Fang, Hongjie Fang, Zhenyu Tang, Jirong Liu, Chenxi Wang, Junbo Wang, Haoyi Zhu, and Cewu Lu. A comprehensive robotic dataset for learning diverse skills in one-shot. In *IEEE International Conference on Robotics and Automation, ICRA 2024, Yokohama, Japan, May 13-17, 2024*, pages 653–660. IEEE, 2024. . URL <https://doi.org/10.1109/ICRA57147.2024.10611615>.

[22] Youhe Feng, Hansen Shi, Haoyang Li, Xinlei Guo, Yang Wang, Chengyang Zhang, Jinkai Zhang, Xiaohan Zhang, Jie Tang, and Jing Zhang. Procvlm: Learning procedure-grounded progress rewards for robotic manipulation. *CoRR*, abs/2605.08774, 2026. . URL <https://doi.org/10.48550/arXiv.2605.08774>.

[23] Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, et al. Ego4d: Around the world in 3, 000 hours of egocentric video. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2022, New Orleans, LA, USA, June 18-24, 2022*, pages 18973–18990. IEEE, 2022. . URL <https://doi.org/10.1109/CVPR52688.2022.01842>.

[24] Chia-Yu Hung, Navonil Majumder, Haoyuan Deng, Liu Renhang, Yankang Ang, Amir Zadeh, Chuan Li, Dorien Herremans, Ziwei Wang, and Soujanya Poria. Nora-1.5: A vision-language-action model trained using world model-and action-based preference rewards. *arXiv preprint arXiv:2511.14659*, 2025.

[25] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. ${}_{\mbox{0.5}}$: a vision-language-action model with open-world generalization. *CoRR*, abs/2504.16054, 2025. . URL <https://doi.org/10.48550/arXiv.2504.16054>.

[26] Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, George Bokinsky, Shihao Cao, Thomas Charbonnier, et al. ${}_{\mbox{0.7}}$: a steerable generalist robotic foundation model with emergent capabilities. *CoRR*, abs/2604.15483, 2026. . URL <https://doi.org/10.48550/arXiv.2604.15483>.

[27] Yuheng Ji, Huajie Tan, Jiayu Shi, Xiaoshuai Hao, Yuan Zhang, Hengyuan Zhang, Pengwei Wang, Mengdi Zhao, Yao Mu, Pengju An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 1724–1734, 2025.

[28] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. A large-scale in-the-wild robot manipulation dataset. In *Robotics: Science and Systems XX, Delft, The Netherlands, July 15-19, 2024*, 2024. . URL <https://doi.org/10.15607/RSS.2024.XX.120>.

[29] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Paul Foster, Pannag R. Sanketi, Quan Vuong, et al. Openvla: An open-source vision-language-action model. In *Conference on Robot Learning, 6-9 November 2024, Munich, Germany*, volume 270 of *Proceedings of Machine Learning Research*, pages 2679–2713. PMLR, 2024. URL <https://proceedings.mlr.press/v270/kim25c.html>.

[30] Jason Lee, Jiafei Duan, Haoquan Fang, Yuquan Deng, Shuo Liu, Boyang Li, Bohan Fang, Jieyu Zhang, Yi Ru Wang, Sangho Lee, et al. Molmoact: Action reasoning models that can reason in space. *CoRR*, abs/2508.07917, 2025. . URL <https://doi.org/10.48550/arXiv.2508.07917>.

[31] Fanqi Lin, Ruiqian Nai, Yingdong Hu, Jiacheng You, Junming Zhao, and Yang Gao. Onetwovla: A unified vision-language-action model with adaptive reasoning. *CoRR*, abs/2505.11917, 2025. . URL <https://doi.org/10.48550/arXiv.2505.11917>.

[32] Fanqi Lin, Kushal Arora, Jean Mercat, Haruki Nishimura, Paarth Shah, Chen Xu, Mengchao Zhang, Mark Zolotas, Maya Angeles, Owen Pfannenstiehl, et al. A systematic study of data modalities and strategies for co-training large behavior models for robot manipulation. *CoRR*, abs/2602.01067, 2026. . URL <https://doi.org/10.48550/arXiv.2602.01067>.

[33] Tsung-Yi Lin, Michael Maire, Serge J. Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C. Lawrence Zitnick. Microsoft COCO: common objects in context. In *Computer Vision - ECCV 2014 - 13th European Conference, Zurich, Switzerland, September 6-12, 2014, Proceedings, Part V*, volume 8693 of *Lecture Notes in Computer Science*, pages 740–755. Springer, 2014. . URL <https://doi.org/10.1007/978-3-319-10602-1_48>.

[34] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. Libero: Benchmarking knowledge transfer for lifelong robot learning. *arXiv preprint arXiv:2306.03310*, 2023.

[35] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. In *Advances in Neural Information Processing Systems 36: Annual Conference on Neural Information Processing Systems 2023, NeurIPS 2023, New Orleans, LA, USA, December 10 - 16, 2023*, 2023. URL <http://papers.nips.cc/paper_files/paper/2023/hash/6dcf277ea32ce3288914faf369fe6de0-Abstract-Conference.html>.

[36] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. a diffusion foundation model for bimanual manipulation. In *The Thirteenth International Conference on Learning Representations, ICLR 2025, Singapore, April 24-28, 2025*. OpenReview.net, 2025. URL <https://openreview.net/forum?id=yAzN4tz7oI>.

[37] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *7th International Conference on Learning Representations, ICLR 2019, New Orleans, LA, USA, May 6-9, 2019*. OpenReview.net, 2019. URL <https://openreview.net/forum?id=Bkg6RiCqY7>.

[38] Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar, and Yuke Zhu. Robocasa: Large-scale simulation of everyday tasks for generalist robots. In *Robotics: Science and Systems (RSS)*, 2024.

[39] Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and RT-X models : Open x-embodiment collaboration. In *IEEE International Conference on Robotics and Automation, ICRA 2024, Yokohama, Japan, May 13-17, 2024*, pages 6892–6903. IEEE, 2024. . URL <https://doi.org/10.1109/ICRA57147.2024.10611477>.

[40] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *IEEE/CVF International Conference on Computer Vision, ICCV 2023, Paris, France, October 1-6, 2023*, pages 4172–4182. IEEE, 2023. . URL <https://doi.org/10.1109/ICCV51070.2023.00387>.

[41] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. efficient action tokenization for vision-language-action models. *CoRR*, abs/2501.09747, 2025. . URL <https://doi.org/10.48550/arXiv.2501.09747>.

[42] Delin Qu, Haoming Song, Qizhi Chen, Zhaoqing Chen, Xianqiang Gao, Xinyi Ye, Qi Lv, Modi Shi, Guanghui Ren, Cheng Ruan, et al. Embodiedonevision: Interleaved vision-text-action pretraining for general robot control. *CoRR*, abs/2508.21112, 2025. . URL <https://doi.org/10.48550/arXiv.2508.21112>.

[43] Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, et al. Improving language understanding by generative pre-training. .

[44] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. Zero: memory optimizations toward training trillion parameter models. In *Proceedings of the International Conference for High Performance Computing, Networking, Storage and Analysis, SC 2020, Virtual Event / Atlanta, Georgia, USA, November 9-19, 2020*, page 20. IEEE/ACM, 2020. . URL <https://doi.org/10.1109/SC41405.2020.00024>.

[45] Gemini Robotics Team. Gemini robotics: Bringing AI into the physical world. *CoRR*, abs/2503.20020, 2025. . URL <https://doi.org/10.48550/arXiv.2503.20020>.

[46] Gemini Robotics Team, Abbas Abdolmaleki, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Ashwin Balakrishna, Nathan Batchelor, Alex Bewley, Jeffrey T. Bingham, et al. Gemini robotics 1.5: Pushing the frontier of generalist robots with advanced embodied reasoning, thinking, and motion transfer. *CoRR*, abs/2510.03342, 2025. . URL <https://doi.org/10.48550/arXiv.2510.03342>.

[47] Peter Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Adithya Iyer, Sai Charitha Akula, Shusheng Yang, Jihan Yang, Manoj Middepogu, Ziteng Wang, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. In *Advances in Neural Information Processing Systems 37: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024*, 2024. URL <http://papers.nips.cc/paper_files/paper/2024/hash/9ee3a664ccfeabc0da16ac6f1f1cfe59-Abstract-Conference.html>.

[48] Homer Rich Walke, Kevin Black, Tony Z. Zhao, Quan Vuong, Chongyi Zheng, Philippe Hansen-Estruch, Andre Wang He, Vivek Myers, Moo Jin Kim, Max Du, et al. Bridgedata V2: A dataset for robot learning at scale. In *Conference on Robot Learning, CoRL 2023, 6-9 November 2023, Atlanta, GA, USA*, volume 229 of *Proceedings of Machine Learning Research*, pages 1723–1736. PMLR, 2023. URL <https://proceedings.mlr.press/v229/walke23a.html>.

[49] Zixuan Wang, Yuxin Chen, Yuqi Liu, Jinhui Ye, Pengguang Chen, Changsheng Lu, Shu Liu, Bei Yu, and Jiaya Jia. Vp-vla: Visual prompting as an interface for vision-language-action models. *arXiv preprint arXiv:2603.22003*, 2026.

[50] Wei Wu, Fan Lu, Yunnan Wang, Shuai Yang, Shi Liu, Fangjing Wang, Qian Zhu, He Sun, Yong Wang, Shuailei Ma, et al. A pragmatic vla foundation model. *arXiv preprint arXiv:2601.18692*, 2026.

[51] Ganlin Yang, Tianyi Zhang, Haoran Hao, Weiyun Wang, Yibin Liu, Dehui Wang, Guanzhou Chen, Zijian Cai, Junting Chen, Weijie Su, et al. Vlaser: Vision-language-action model with synergistic embodied reasoning. *CoRR*, abs/2510.11027, 2025. . URL <https://doi.org/10.48550/arXiv.2510.11027>.

[52] Yandan Yang, Shuang Zeng, Tong Lin, Xinyuan Chang, Dekang Qi, Junjin Xiao, Haoyun Liu, Ronghan Chen, Yuzhi Chen, Dongjie Huo, et al. Abot-m0: VLA foundation model for robotic manipulation with action manifold learning. *CoRR*, abs/2602.11236, 2026. . URL <https://doi.org/10.48550/arXiv.2602.11236>.

[53] Yandan Yang, Shuang Zeng, Tong Lin, Xinyuan Chang, Dekang Qi, Junjin Xiao, Haoyun Liu, Ronghan Chen, Yuzhi Chen, Dongjie Huo, et al. Abot-m0: Vla foundation model for robotic manipulation with action manifold learning. *arXiv preprint arXiv:2602.11236*, 2026.

[54] Cheng Yin, Yankai Lin, Wang Xu, Sikyuen Tam, Xiangrui Zeng, Zhiyuan Liu, and Zhouping Yin. Deepthinkvla: Enhancing reasoning capability of vision-language-action models. *arXiv preprint arXiv:2511.15669*, 2025.

[55] Qiying Yu, Quan Sun, Xiaosong Zhang, Yufeng Cui, Fan Zhang, Yue Cao, Xinlong Wang, and Jingjing Liu. Capsfusion: Rethinking image-text data at scale. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2024, Seattle, WA, USA, June 16-22, 2024*, pages 14022–14032. IEEE, 2024. . URL <https://doi.org/10.1109/CVPR52733.2024.01330>.

[56] Haoqi Yuan, Zhixuan Liang, Anzhe Chen, Ye Wang, Haoyang Li, Pei Lin, Yiyang Huang, Zixing Lei, Tong Zhang, Jiazhao Zhang, et al. Qwen-robotmanip technical report: Alignment unlocks scale for robotic manipulation foundation models, 2026. URL <https://arxiv.org/abs/2606.17846>.

[57] Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. Robopoint: A vision-language model for spatial affordance prediction in robotics. In *Conference on Robot Learning, 6-9 November 2024, Munich, Germany*, volume 270 of *Proceedings of Machine Learning Research*, pages 4005–4020. PMLR, 2024. URL <https://proceedings.mlr.press/v270/yuan25c.html>.

[58] Michal Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. In *Conference on Robot Learning, 6-9 November 2024, Munich, Germany*, volume 270 of *Proceedings of Machine Learning Research*, pages 3157–3181. PMLR, 2024. URL <https://proceedings.mlr.press/v270/zawalski25a.html>.

[59] Andy Zhai, Brae Liu, Bruno Fang, Chalse Cai, Ellie Ma, Ethan Yin, Hao Wang, Hugo Zhou, James Wang, Lights Shi, et al. Igniting vlms toward the embodied space. *CoRR*, abs/2509.11766, 2025. . URL <https://doi.org/10.48550/arXiv.2509.11766>.

[60] Tianle Zhang, Zhihao Yuan, Dafeng Chi, Peidong Liu, Dongwei Li, Kejun Hu, Likui Zhang, Junnan Nie, Ziming Wei, Zengjue Chen, et al. Joyai-ra 0.1: A foundation model for robotic autonomy. *arXiv preprint arXiv:2604.20100*, 2026.

[61] Qingqing Zhao, Yao Lu, Moo Jin Kim, Zipeng Fu, Zhuoyang Zhang, Yecheng Wu, Zhaoshuo Li, Qianli Ma, Song Han, Chelsea Finn, et al. Cot-vla: Visual chain-of-thought reasoning for vision-language-action models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 1702–1713, 2025.

[62] Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, et al. soft-prompted transformer as scalable cross-embodiment vision-language-action model. *CoRR*, abs/2510.10274, 2025. . URL <https://doi.org/10.48550/arXiv.2510.10274>.

[63] Jinliang Zheng, Jianxiong Li, Zhihao Wang, Dongxiu Liu, Xirui Kang, Yuchun Feng, Yinan Zheng, Jiayin Zou, Yilun Chen, Jia Zeng, et al. X-vla: Soft-prompted transformer as scalable cross-embodiment vision-language-action model. *arXiv preprint arXiv:2510.10274*, 2025.

[64] Zhongyi Zhou, Yichen Zhu, Junjie Wen, Chaomin Shen, and Yi Xu. Chatvla-2: Vision-language-action model with open-world embodied reasoning from pretrained knowledge. *CoRR*, abs/2505.21906, 2025. . URL <https://doi.org/10.48550/arXiv.2505.21906>.

[65] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, et al. vision-language-action models transfer web knowledge to robotic control. In *Conference on Robot Learning, CoRL 2023, 6-9 November 2023, Atlanta, GA, USA*, volume 229 of *Proceedings of Machine Learning Research*, pages 2165–2183. PMLR, 2023. URL <https://proceedings.mlr.press/v229/zitkovich23a.html>.

# A Full RoboTwin 2.0 Results

Table 6 presents the complete per-task evaluation results on all 50 RoboTwin 2.0 tasks under both Clean and Randomized settings. The abbreviated version in the main text (Table 3) includes a representative subset; this table provides the full breakdown for reference.

| Task | $\pi_0$ \[8\] | $\pi_{0.5}$ \[25\] | X-VLA \[63\] | Motus \[5\] | LingBot-VLA \[50\] | ZR-0 |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-7 (lr)8-9 (lr)10-11 (lr)12-13 | Easy | Hard | Easy | Hard | Easy | Hard | Easy | Hard | Easy | Hard | Easy | Hard |
| AdjustBottle | 99 | 95 | 100 | 99 | 100 | 99 | 89 | 93 | 100 | 100 | 100 | 99 |
| BeatBlockHammer | 79 | 84 | 96 | 93 | 92 | 88 | 95 | 88 | 92 | 89 | 85 | 88 |
| BlocksRankingRGB | 80 | 63 | 92 | 85 | 83 | 83 | 99 | 97 | 92 | 91 | 92 | 91 |
| BlocksRankingSize | 14 | 5 | 49 | 26 | 67 | 74 | 75 | 63 | 76 | 70 | 70 | 81 |
| ClickAlarmclock | 77 | 68 | 98 | 89 | 99 | 99 | 100 | 100 | 97 | 43 | 96 | 82 |
| ClickBell | 71 | 48 | 99 | 66 | 100 | 100 | 100 | 100 | 43 | 36 | 90 | 83 |
| DumpBinBigbin | 88 | 83 | 92 | 97 | 79 | 77 | 95 | 91 | 97 | 97 | 94 | 93 |
| GrabRoller | 98 | 94 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| HandoverBlock | 47 | 31 | 66 | 57 | 73 | 37 | 86 | 73 | 99 | 93 | 93 | 87 |
| HandoverMic | 97 | 97 | 98 | 97 | 0 | 0 | 78 | 63 | 100 | 99 | 100 | 99 |
| HangingMug | 14 | 11 | 18 | 17 | 23 | 27 | 38 | 38 | 31 | 28 | 35 | 33 |
| LiftPot | 80 | 72 | 96 | 85 | 99 | 100 | 96 | 99 | 100 | 99 | 96 | 98 |
| MoveCanPot | 68 | 48 | 51 | 55 | 89 | 86 | 34 | 74 | 97 | 87 | 85 | 81 |
| MovePillbottlePad | 67 | 46 | 84 | 61 | 73 | 71 | 93 | 96 | 98 | 99 | 98 | 99 |
| MovePlayingcardAway | 74 | 65 | 96 | 84 | 93 | 98 | 100 | 96 | 99 | 95 | 99 | 94 |
| MoveStaplerPad | 41 | 24 | 56 | 42 | 78 | 73 | 83 | 85 | 93 | 96 | 85 | 92 |
| OpenLaptop | 71 | 81 | 90 | 96 | 93 | 100 | 95 | 91 | 96 | 100 | 96 | 99 |
| OpenMicrowave | 4 | 32 | 34 | 77 | 79 | 71 | 95 | 91 | 97 | 99 | 94 | 92 |
| PickDiverseBottles | 69 | 31 | 81 | 71 | 58 | 36 | 90 | 91 | 85 | 90 | 90 | 88 |
| PickDualBottles | 59 | 37 | 93 | 63 | 47 | 36 | 96 | 90 | 95 | 93 | 97 | 98 |
| PlaceA2BLeft | 43 | 47 | 87 | 82 | 48 | 49 | 82 | 79 | 99 | 96 | 83 | 80 |
| PlaceA2BRight | 39 | 34 | 87 | 84 | 36 | 36 | 90 | 87 | 97 | 92 | 86 | 87 |
| PlaceBreadBasket | 62 | 46 | 77 | 64 | 81 | 71 | 91 | 94 | 88 | 91 | 90 | 93 |
| PlaceBreadSkillet | 66 | 49 | 85 | 66 | 77 | 67 | 86 | 83 | 92 | 89 | 92 | 85 |
| PlaceBurgerFries | 81 | 76 | 94 | 87 | 94 | 94 | 98 | 98 | 99 | 93 | 98 | 98 |
| PlaceCanBasket | 55 | 46 | 62 | 62 | 49 | 52 | 81 | 76 | 71 | 73 | 66 | 62 |
| PlaceCansPlasticbox | 63 | 45 | 94 | 84 | 97 | 98 | 98 | 94 | 100 | 98 | 86 | 85 |
| PlaceContainerPlate | 97 | 92 | 99 | 95 | 97 | 95 | 98 | 99 | 96 | 99 | 99 | 98 |
| PlaceDualShoes | 59 | 51 | 75 | 75 | 79 | 88 | 93 | 87 | 90 | 97 | 90 | 95 |
| PlaceEmptyCup | 91 | 85 | 100 | 99 | 100 | 98 | 99 | 98 | 100 | 100 | 97 | 97 |
| PlaceFan | 66 | 71 | 87 | 85 | 80 | 75 | 91 | 87 | 91 | 92 | 85 | 78 |
| PlaceMousePad | 20 | 20 | 60 | 39 | 70 | 70 | 66 | 68 | 89 | 82 | 85 | 83 |
| PlaceObjectBasket | 67 | 70 | 80 | 76 | 44 | 39 | 81 | 87 | 90 | 88 | 75 | 77 |
| PlaceObjectScale | 57 | 52 | 86 | 80 | 52 | 74 | 88 | 85 | 90 | 87 | 88 | 89 |
| PlaceObjectStand | 82 | 68 | 91 | 85 | 86 | 88 | 98 | 97 | 95 | 93 | 90 | 91 |
| PlacePhoneStand | 49 | 53 | 81 | 81 | 88 | 87 | 87 | 86 | 95 | 95 | 85 | 81 |
| PlaceShoe | 76 | 76 | 92 | 93 | 96 | 95 | 99 | 97 | 99 | 100 | 98 | 97 |
| PressStapler | 44 | 37 | 87 | 83 | 92 | 98 | 93 | 98 | 87 | 81 | 90 | 92 |
| PutBottlesDustbin | 65 | 56 | 84 | 79 | 74 | 77 | 81 | 79 | 95 | 97 | 82 | 79 |
| PutObjectCabinet | 73 | 60 | 80 | 79 | 46 | 48 | 88 | 71 | 87 | 86 | 82 | 76 |
| RotateQRcode | 74 | 70 | 89 | 87 | 34 | 33 | 89 | 73 | 83 | 82 | 78 | 85 |
| ScanObject | 55 | 42 | 72 | 65 | 14 | 36 | 67 | 66 | 98 | 96 | 86 | 85 |
| ShakeBottleHorizontally | 98 | 92 | 99 | 99 | 100 | 100 | 100 | 98 | 100 | 100 | 100 | 100 |
| ShakeBottle | 94 | 91 | 99 | 97 | 99 | 100 | 100 | 97 | 100 | 100 | 100 | 100 |
| StackBlocksThree | 72 | 52 | 91 | 76 | 6 | 10 | 91 | 95 | 60 | 62 | 86 | 88 |
| StackBlocksTwo | 93 | 79 | 97 | 100 | 92 | 87 | 100 | 98 | 95 | 93 | 95 | 91 |
| StackBowlsThree | 77 | 75 | 77 | 71 | 76 | 86 | 79 | 87 | 80 | 81 | 79 | 88 |
| StackBowlsTwo | 94 | 95 | 95 | 96 | 96 | 93 | 98 | 98 | 95 | 93 | 94 | 92 |
| StampSeal | 46 | 33 | 79 | 55 | 76 | 82 | 93 | 92 | 90 | 90 | 92 | 92 |
| TurnSwitch | 41 | 42 | 62 | 54 | 40 | 61 | 84 | 78 | 71 | 76 | 83 | 78 |
| Average | 65.92 | 58.40 | 82.74 | 76.76 | 72.80 | 72.84 | 88.66 | 87.02 | 88.56 | 86.68 | **88.70** | **87.98** |
