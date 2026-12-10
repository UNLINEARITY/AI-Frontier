---
id: galaxea:galaxea-open-world-dataset-g0-vla
title: Galaxea Open-World Dataset and G0 Dual-System VLA Model
source_url: https://arxiv.org/abs/2509.00576
source_sha256: 151aa3493bcf6c52a62a30e0f84a1ba686dd22a84fc7de602a92abd5e49639c1
ocr_sha256: 699ee1917dc044f84d0c97b30a4bc996bfc68fe7441e1a04699508bd46206efe
---

# Galaxea Open-World Dataset and G0 Dual-System VLA Model

Galaxea Team
https://opengalaxea.github.io/G0/

## Abstract

We present Galaxea Open-World Dataset, a large-scale, diverse collection of robot behaviors recorded in authentic human living and working environments. All demonstrations are gathered using a consistent robotic embodiment, paired with precise subtask-level language annotations to facilitate both training and evaluation. Building on this dataset, we introduce G0, a dual-system framework that couples a Vision-Language Model (VLM) for multimodal planning with a Vision-Language-Action (VLA) model for fine-grained execution. G0 is trained using a three-stage curriculum: cross-embodiment pre-training, single-embodiment pre-training, and task-specific post-training. A comprehensive benchmark—spanning tabletop manipulation, few-shot learning, and long-horizon mobile manipulation—demonstrates the effectiveness of our approach. In particular, we find that the single-embodiment pre-training stage, together with the Galaxea Open-World Dataset, plays a critical role in achieving strong performance.

Galaxea Open-World Dataset  
![](images/5ec3bb0f4e7de7405f2c2959b7b139baa0c457d369d7b0ccb4d6489f49852028.webp)  
Figure 1: We introduce Galaxea Open-World Dataset, a high-quality robot behavior dataset collected in the open world. Building on this dataset, we propose G0, a dual system which is composed of a VLM for slow thinking and a VLA model for fast execution.

## 1 Introduction

Vision-Language-Action (VLA) models have emerged as a pivotal paradigm aimed at enabling robots to autonomously perceive, reason, and perform complex tasks in the physical world. Despite significant progress, a substantial bottleneck persists due to the scarcity of large-scale, high-quality, open-world robot data. Existing datasets, exemplified by Open-X Embodiment $[1]$, are predominantly restricted by their limited task realism and insufficient environmental richness. These limitations impair the generalization of trained models when confronted with diverse real-world contexts.

In response to this challenge, we present Galaxea Open-World Dataset, an extensive, meticulously curated open real-world dataset for mobile manipulation. Galaxea Open-World Dataset comprises 500 hours of high-fidelity data systematically gathered in real-world scenarios where human individuals live and work, incorporating more than 150 distinct tasks across 50 different scenes. Uniquely, Galaxea Open-World Dataset was consistently captured using a single robotic embodiment, thereby ensuring uniformity and reliability. Comprehensive data filtering and precise language annotations further enrich the dataset, facilitating the benchmarking of mobile manipulation methodologies.

Complementing the dataset, we propose G0, a dual system framework. G0 capitalizes on System 2 (G0-VLM) for generalized multimodal planning, directing System 1 (G0-VLA) to perform precise action execution. These two models run asynchronously at different frequencies, enabling both efficient training and real-world deployment. Importantly, we propose a 3-stage training curriculum for G0-VLA: (1) cross-embodiment pre-training on large-scale unlabeled datasets to acquire general world knowledge priors; (2) single-embodiment pre-training on our Galaxea Open-World Dataset to specialize in the perceptual-action pairs on the target platform; and (3) post-training on high-quality task demonstrations for the mastery of specific complex skills.

Finally, we construct a rigorous benchmark covering tasks such as tabletop manipulation, device operation, and long-horizon bed making in normal and few-shot learning settings. Experiments reveal that our high-quality dataset and the proposed pre-training strategy are effective in improving the dual system's performance. Notably, when there is a large embodiment gap between the pre-training platform and the target robot, the benefits of cross-embodiment pre-training diminish or can even degrade the VLA model's performance, underscoring the importance of the proposed single-embodiment pre-training stage.

The Galaxea Open-World Dataset and the models will be open-sourced in the coming weeks. This release represents Galaxea team's first step in open-sourcing robot datasets and models. We invite developers and researchers to build upon our work and push the boundaries of what is possible of embodied AI.

## 2 Related Work

Dual System Designs. Our G0 model architecture builds on the foundation of hierarchical planning in robotics. In early methods such as Task and Motion Planning (TAMP) [2], high-level task planning and low-level motion control were often decoupled. The advent of VLMs has recently revitalized this paradigm. For example, SayCan [3] demonstrated that a pretrained LLM can serve as a zero-shot planner for high-level goals. Inspired by this, the community has started to adopt dual-system frameworks based on Kahneman's theory of System 1 (fast, reactive) and System 2 (deliberative, planning) [4]. This hierarchical approach, separating deliberate planning from reactive control, forms the basis of our work.

VLA as the System 1 Executor. The rise of VLA models has provided a powerful paradigm for building generalist robot policies. Within a dual-system framework, these VLAs are a natural fit for the System 1 executor: a reactive policy that translates immediate sensory inputs and simple instructions into low-level robot control actions $[5, 6, 7]$.

The action generation module in these VLA models employs two prevailing paradigms: autoregressive generation [8, 9, 10, 11] and diffusion generation [12, 13, 14]. Autoregressive models excel at transferring knowledge from pretrained VLMs but can be slow [11, 15], while diffusion models offer higher throughput but risk degrading the VLM's original capabilities [16]. Currently, some work balances these two generation paradigms through more complex architectural designs [17]. Our work also implements a VLA for the System 1 component, employing two training methods similar to that of $\pi_{0.5}$ [16] to leverage the benefits of both generation paradigms.

VLM as the System 2 Planner. While the System 1 VLA handles reactive control, it requires high-level guidance on what to do. This directive role is fulfilled by the System 2 planner. In modern robotic systems, this planner is typically implemented with a large VLM [18, 19, 20]. The VLM acts as the deliberative “brain”, responsible for understanding a user’s complex, open-ended command and decomposing it into a sequence of simpler sub-tasks, which are then passed to the System 1 executor. The primary focus of our research is to systematically investigate this System 2 component. Specifically, we explore effective methods for constructing and fine-tuning the VLM planner. We conduct a systematic comparison using humans and closed-source models as baselines against an open-source VLM fine-tuned on our proprietary dataset, aiming to provide a practical reference for the community.

Large-scale Manipulation Datasets. The advancement of VLA models is fundamentally driven by large-scale, diverse, and high-fidelity robotic manipulation datasets. Current leading efforts have tackled this challenge along different axes. For instance, works like BridgeData V2 $[21]$ and DROID $[22]$ focus on large-scale data collection on a specific robot embodiment. They successfully demonstrated the performance gains from scaling up data, but the single-platform setup inherently limits the diversity of their tasks and scenarios. In parallel, Open X-Embodiment $[1]$ significantly expanded embodiment and task diversity by aggregating data from numerous different sources. However, this heterogeneous aggregation introduced inconsistencies in data quality, annotation standards, and environmental context, creating potential noise for model training.

While these foundational datasets made crucial contributions to scale and diversity, they were predominantly collected in controlled or artificial settings. More recent efforts like RoboMIND $[23]$ and AgiBot world $[24]$, despite pushing the boundaries of scale and task complexity, still operate within this limitation. This collection methodology results in a significant domain gap, impairing the ability of trained models to generalize to unstructured, real-world environments. To directly address this challenge, we introduce a novel dataset uniquely characterized by its large-scale collection in completely unstructured, real-world settings. Our work aims to bridge this critical gap between existing data resources and real-world applications, providing a vital benchmark for training and evaluating truly robust VLAs.

Beyond building a more realistic dataset, we investigate how to leverage existing data best, focusing on the value of a common pre-training paradigm. A widely adopted practice is to first pre-train a model on a large-scale, multi-embodiment dataset, and then continue training it on a target-embodiment-specific dataset. The goal is to synergize the benefits of broad generalization from diverse data with specialization from in-domain data. However, the true efficacy of this paradigm remains an open question with conflicting findings $[12, 25, 26, 27]$. We argue that a key to resolving this is an unbiased, high-fidelity, real-world benchmark. Therefore, this work uses our novel dataset as a testbed. Through rigorous controlled experiments, we systematically analyze and disentangle the actual contribution of cross-embodiment pre-training to a model's generalization performance in the real world.

## 3 Galaxea Open-World Dataset

The Galaxea Open-World Dataset is a large-scale, high-quality, and fully annotated dataset drawn from Galaxea's proprietary data collection efforts. It contains 100K demonstration trajectories spanning 150 task categories performed in 50 distinct real-world scenes. These demonstrations cover more than 1,600 unique objects and 58 operational skills, ranging from fine-grained pick-and-place to coordinated whole-body manipulation. All data are collected with consistent embodiment, ensuring that perception, action, and language annotations are fully aligned across the dataset.

Data Collection Platform. All demonstrations are recorded using the Galaxea R1 Lite platform (Fig. 2a), a mobile, bimanual robot designed for operation in human-centric environments. The robot features a 23-DoF embodiment comprising two 6-DoF arms, a 3-DoF torso with vertical and pitch motion for workspace extension, and a 6-DoF vector-drive omnidirectional base capable of speeds up to 1.5 m/s. The spherical wrists and parallel grippers allow robust manipulation of everyday objects with payloads up to 5 kg and reaches of 60 cm. Perception is provided by a stereo

![](images/c5979a747c0b4b5f96df80dcc990be4189d090d074772180d5001bc3bfe0d22c.webp)  
(a) Galaxea R1 Lite platform.  
- Open-world scenes including residentials, kitchens, retails, offices.

\- Objects and tasks defined by the scenes.

![](images/34bfa179849fcf3b9c02d4c25d80aeb822fe49177ffebd4355d5ef56c9597592.webp)  
(b) Data collected in diverse scenes.  
Figure 2: Galaxea Open-World Dataset is collected by a fleet of robots with identical embodiments, operating across diverse real-world environments.

![](images/d531a9966f73913b8c4682c24a7be885736905938d81c786829bbe491a1eb0c4.webp)  
(a) Scene distribution.

![](images/fd0797c6fb194c91bd39f7ba627d0b0d60f4511fef8984b6bd1c9fc639c1d79f.webp)  
(b) Object distribution.  
Figure 3: Data diversity statistics. (a) The distribution of total interaction time is shown across the four primary scene categories: Residential, Retail, Catering, and Office. (b) Trajectory counts are presented for a rich collection of object subcategories, which are organized into broader classes like Electronics, Household, and Furniture, showcasing the dataset's wide range of interactive items.

RGB head camera for scene-level context and dual Intel RealSense D405 RGB-D wrist cameras for close-range precision during manipulation. The robot's compact dimensions (1280 mm height, 600 mm chassis width, 670 mm overall width) allow it to navigate through narrow spaces while maintaining manipulation capability.

To ensure natural and feasible motions, we adopt an isomorphic teleoperation scheme that maps human operator movements directly to the robot's kinematics. Compared to VR teleoperation, this approach keeps the arms within reachable postures, avoids inverse kinematics failures, and eliminates the need for re-targeting between human and robot morphologies.

Collection Guidelines. Data collection follows three guiding principles: (1) Observability — visual streams contain all task-relevant cues, with key objects kept in view during manipulation; (2) Data quantity and quality — for simple tasks, $\sim$ 100 well-executed demonstrations are sufficient; for more complex sequences, collection proceeds in a quality-first pilot phase before scaling; (3) Linguistic grounding — each demonstration is annotated at the subtask level with structured language descriptions, enabling multi-modal alignment for VLA model training.

% Percentage of Total Time

![](images/c65b38cfb7fbe2707f079cb5618561884101c04d3591a22652f329112fc8530b.webp)  
(a) Task duration distribution.

![](images/a7a0ab330c9ee892e6aa2ea3776a129bf9d6aeb787a8f6b12adbac364023618d.webp)  
(b) Task complexity distribution.

Figure 4: Task statistics. This figure illustrates the temporal and structural properties of the tasks within the dataset. (a) The distribution of task completion times reveals that most tasks are of moderate length, yet the dataset also contains a long tail of complex, long-horizon activities. (b) Task complexity, measured by the number of subtasks per task, is shown to vary widely, covering everything from simple actions to intricate multi-step procedures.  
![](images/cb1c56326ef501f2d64a5c3e8b1e80fa74ddbf52c69f88c56cd6636061b9145e.webp)  
(a) Body part usage.

![](images/c3451fe587b855be99fa478d4ccd6a3420281a1ed3bd87e9f6aea68598a46afd.webp)  
(b) Skill distribution.  
Figure 5: Embodied behavior statistics. (a) A breakdown of interaction time by body part usage illustrates the variety of motions, from simple ‘Arms Only’ manipulations to coordinated ‘Whole Body’ movements. (b) The long-tail distribution of skills highlights the dataset’s rich action vocabulary, covering both frequent, fundamental actions (e.g., ‘pick’, ‘place’) and a wide array of more specialized skills.

Environmental and Object Diversity. The dataset is collected at 11 physical sites—covering residential, catering, retail, and office spaces. Each site provides multiple operational zones, yielding a total of 50 unique scenes. Object sets are sourced from real-world retail suppliers to ensure realistic visual and physical properties. For items that are unsafe or impractical to manipulate repeatedly (e.g., food), high-fidelity replicas are used to preserve visual realism while maintaining hygiene and efficiency.

Annotation Process. Each episode of data is segmented into atomic subtasks. Annotations follow a fixed schema, allowing annotators to select standardized descriptions rather than provide free-form text, thus improving labeling speed and consistency. Every segment undergoes rigorous quality checks at both the episode and clip levels; unqualified data—such as those containing operator mistakes or abnormal ROS topic frequencies—are excluded from training sets.

Comparison with Existing Datasets. We compare the Galaxea Open-World Dataset with prior large-scale robot datasets such as BridgeData $[28]$, RT-1 $[25]$, Open-X-Embodiment $[1]$, and AgiBot World $[24]$. Our dataset offers (i) single-embodiment consistency across a wide range of skills and environments, (ii) fine-grained subtask-level annotations for precise multi-modal alignment, and (iii) significantly higher scene diversity in real-world settings. These properties make it a strong benchmark for studying generalizable VLA models that can operate reliably in unstructured human environments.

![](images/6f01329e8f0b9ac3c1f6b462cf3bfd83ab838253b967fce2481c08998da660a0.webp)  
Figure 6: Data samples with temporal subtask annotations. Our dataset covers most scenes in people's daily lives, ranging from dual-arm manipulation to whole-body control robotics data, and provides high-quality, fine-grained subtask annotations.

## 4 Method

### 4.1 Dual System Overview

As shown in Figure 1, our G0 dual system is comprised of a fast-response System-1 and a deliberative System-2. System-1 is a VLA model responsible for perceiving the environment, interpreting subtask instructions, and executing actions. It is an end-to-end vision-language-action (VLA) model designed to control a bi-manual robot with a mobile torso and a chassis. At each time step t, it generates an action chunk $A_{t} = a_{t:t+k}$ with horizon k conditioned on the input language instruction l, visual observations from three cameras $o_{t}$, and robot's proprioceptive state $s_{t}$. G0-VLA first embeds the robot's visual observations and language instructions with the pre-trained VLM, then generates continuous action with an flow matching action expert conditioned on VLM's KV cache. Meanwhile, System-2 operates as a VLM that processes high-level natural language task instructions, understands the scene, and subsequently plans subtask instructions for System-1.

We adopt different training recipes for these two models. The G0-VLM is trained with the image and subtask annotation pairs derived from our Galaxea Open-World Dataset. Regarding the G0-VLA model, we introduce a 3-stage training strategy that leverages diverse datasets to progressively refine its performance and adaptability. Specifically, pre-training Stage-1 aims to acquire a general prior model from extensive and diverse robotics data, combining Galaxea's proprietary large-scale unlabeled dataset with additional publicly available robotics datasets. pre-training Stage-2 subsequently specializes the model to capture the configuration, dynamics, and kinematics of a single embodiment through diverse physical interactions recorded within our high-quality data. Finally, the Post-training stage fine-tunes the model to master a targeted set of tasks using a small number of high-quality demonstration data. This section elaborates on each stage in detail.

### 4.2 G0-VLA Pre-training Stage-1

In the stage 1 pretraining, we only train the VLM component. To enable the VLM's language model backbone to predict robot actions, we adopt FAST tokenizer as our action tokenizer, which converts raw continuous action chunks into a sequence of discrete indices. In this way, we can train VLM with a standard cross-entropy loss to predict the next action tokens in an autoregressive fashion. Specifically, given the image observations $o_t$, language instruction $l_t$, and proprioceptive state $s_t$ at time $t$ the policy is trained to model the conditional distribution over action tokens:

$$
p \left(\mathbf {A} _ {t} ^ {d}\right) = \prod_ {i = 1} ^ {N} p \left(a _ {i} ^ {d} \mid a _ {<   i} ^ {d}, o _ {t}, l _ {t}, s _ {t}\right),
$$

where $A_{t}^{d}$ denotes the N discrete action tokens $a^{d}$ produced by the action tokenizer. The VLM is initialized from PaLiGemma [29] and consists of a SigLIP vision encoder, followed by a single-layer MLP projector and a standard Transformer. The vision encoder and projector together transform the three input images into a one-dimensional sequence of embeddings, which then attend to the tokenized language instruction, proprioceptive state, and previously predicted action tokens via attention within the Transformer.

For the data used in Stage-1 Pretraining, we train the VLM on a diverse mixture of robot embodiment recordings. This includes approximately 1,000 hours of OXE trajectories, 500 hours from the GalaXea Open-World Dataset (where only the high-level task descriptions are used, excluding low-level language annotations), and 200 hours of in-house data containing high-level task descriptions only.

The motivation for training only the VLM in this stage can be explained from two perspectives: (1) Training data is collected from various embodiments, and the quality of annotations and the accuracy of their corresponding actions are inconsistent. Therefore, the action expert cannot learn sufficiently informative knowledge from these data. (2) Diffusion loss may harm the learning process if applied before the model has converged to generate stable representations.

### 4.3 G0-VLA Pre-training Stage-2

In this stage, we train our System-1 VLA on our labeled Galaxea Open-World Dataset. The VLA consists of the pre-trained VLM and a newly initialized action expert. The action expert generates continuous actions conditioned on proprioceptive states and the representations generated by the VLM. Specifically, we train our VLA by maximizing the following objective:

![](images/be147051aecd5a3a936e8312eb55742161ffabe1f61111bcc3b6535a98970148.webp)  
Figure 7: G0-VLA architecture and our 3-stage training pipeline. Stage 1 pre-trains a vision-language model on cross-embodiment data in an autoregressive manner. Stage 2 and post-train share the same model structure, trained on Galaxea open-world data with embodiment-specific views and high-level and subtask instructions, by supervising the Action Transformer's action reconstruction with a flow-matching loss. Color codes indicate token modalities.

$$
\max _ {\theta} \mathbb {E} _ {p (\boldsymbol {A} _ {t}, o _ {t}, l _ {t}, s _ {t})} \left[ \log \pi_ {\theta} \left(\boldsymbol {A} _ {t} \mid o _ {t}, l _ {t}, s _ {t}\right) \right]
$$

with a flow-matching loss

$$
\mathcal {L} _ {\mathrm{flow}} (\boldsymbol {\theta}) = \mathbb {E} _ {p (\boldsymbol {A} _ {t} ^ {\tau} | o _ {t}, l _ {t}, s _ {t})} \left[ \| v _ {\boldsymbol {\theta}} (\boldsymbol {A} _ {t} ^ {\tau}, \boldsymbol {\tau}, o _ {t}, l _ {t}, s _ {t}) - \boldsymbol {u} (\boldsymbol {A} _ {t} ^ {\tau} \mid \boldsymbol {A} _ {t}) \| ^ {2} \right]
$$

Here, $A_{t}$ denotes the action chunk from time t with horizon H, $o_{t}$ is the visual observation, $l_{t}$ is the language instruction, and $s_{t}$ is the proprioceptive state. $A_{t}^{\tau}$ is the interpolated noisy action $\boldsymbol{A}_{t}^{\tau} = \tau \boldsymbol{A}_{t} + (1 - \tau) \varepsilon$. $v_{\theta}(\cdot)$ is the flow predicted by the VLA and $\boldsymbol{u}(\cdot)$ is the target flow derived from the action trajectory.

Pre-training Stage-2 focuses on improving the action precision and language grounding capabilities, enabled by two key features of the Galaxea Open-World Dataset: 1) single embodiment: All trajectories are collected on a single robotic platform, ensuring a consistent action space and eliminating the need for the action expert to adapt across embodiments. 2) language-action alignment: Instructions and trajectories are segmented at the subtask level, producing fine-grained language-action pairs. This promotes a stronger correspondence between instructions and robot actions.

### 4.4 VLA Post-training: Task-oriented Training

To test the generalization ability of pre-trained models, we fine-tune our VLA with different pre-trained weights on downstream tasks, using the same training objective as Stage-2. For each task, we limit the fine-tuning data to a maximum of 100 trajectories.

### 4.5 G0-VLM Training

G0-VLM is the high-level planner of the dual system which serves several purposes: it interprets humans' high-level instructions, responds with verbal language, performs task planning, and sends low-level atomic action instructions to the G0-VLA for execution. In our implementation, we adopt

![](images/a7dcc28eaf7ee9d835f749101e99a5f783b5548c72cf0ab467ecbf869c757156.webp)  
Table Bussing

![](images/d1d16ba814dae9883ee4626f6c14ac879351d5316f7325ce2c55abbce4938305.webp)  
Microwave Operation

![](images/1cfd84ffb6c50bc07788bc2aa3f49eb5739099395944ff8b72dada5bad9ed68e.webp)  
Bed Making

![](images/8c0a1596d38985f812a99e7e38bbd2ffc5467d97165f5829ea3341838e8628fe.webp)  
Blocks Stacking

Figure 8: Evaluation benchmarks.

the open-source Qwen2.5-VL [30] as a starting point and conduct instruction tuning using data sampled from the Galaxea Open-World dataset.

To train G0-VLM in a scalable manner, we utilize human-annotated subtasks alongside synthesized human-style high-level instructions. First, we sample episodes from the Galaxea Open-World dataset. While sampling, key frames, defined as moments when the subtask is close to terminating, or gripper state changes, are assigned higher sampling weights to facilitate learning of task transitions. Then, we extract head camera images and subtask annotations. In order for the VLM to handle task planning over long temporal contexts, we as well feed the model with k-frame historic image observations and robot actions from preceding time steps at 1-second intervals. The resulting dataset $D_{labeled}$ contains task name, robot observations $o_{t-k},\ldots,o_{t}$, and subtask instructions $l_{t-k},\ldots,l_{t}$.

Subsequently, we apply a reasoning LLM (DeepSeek-R1) on $D_{labeled}$ to produce human-style high-level instructions and the robot's response to humans. We prompt the LLM with each episode's task name (e.g., pull and push chairs), historic and current subtasks, and the next subtask; the LLM then reasons over the prompt, analyzes the entire action sequence, imagining the real-world scenario, and ultimately produces a human-style verbal instruction (e.g., "I am going to be seated, could you help pull the chair out?") and the robot's verbal response to the human (e.g., "I am working on it!"). Here, we do not feed image observations to the LLM, as we argue that the reasoning capabilities of an LLM are sufficient to infer task scenarios from our high-quality atomic action annotations.

## 5 Evaluating G0-VLA

In this section, we build challenging benchmarks and conduct fine-tuning experiments to evaluate G0-VLA model and the effectiveness of our proposed dataset. Each task is carefully designed to probe a specific capability of our model. At the heart of our inquiry lies a central question: How does pre-training data influence VLA? We explore this through three perspectives: (1) Does pre-training enhance fine-tuning performance on downstream tasks? How much does the pre-trained weights matter? (2) Can pre-training on a single embodiment accelerate few-shot transfer? (3) How do single-embodiment and cross-embodiment pre-training compare in embodiment-specific actions?

Our benchmarks consist of the following tasks:

Table bussing: The robot is required to organize a cluttered desk by placing pens into a pen holder, picking up and hanging headphones, and moving a book onto a book stand. This task evaluates the model's capability in precise pick-and-place, coordinated dual-arm manipulation, and maintaining object stability.

![](images/0d7e21fec186ac63e2067beaeeda7ecc67c849d79ac2c48c3e7ffb67b3212919.webp)  
$\pi_{0}$ G0 (Scratch) G0 (Stage-1) G0 (Stage2-200h) G0 (Stage2-400h) G0 (Full)  
Figure 9: Fine-tuning benchmark results of different pre-trained VLAs. G0 (Full) achieves the highest average progress score, excelling in object-picking tasks such as Table Bussing, Microwave Operation, and Bed Making. G0 (Stage-2) lead in language following, action consistency, and whole-body control. G0 (Stage-1) performs the worst among pre-trained models, highlighting the necessity of uniform-embodiment pre-training.

Microwave operation: The robot opens a microwave door, places food onto a plate, transfers the plate into the microwave, and then closes the door to initiate heating. This task assesses the model's ability in interacting with household appliances and executing multi-step manipulation sequences.

Bed Making: The robot is asked to tidy up the messy quilt on the bed to make the quilt flat and neat. This task emphasizes whole-body control, requiring coordination of the chassis, torso, and arms for effective execution.

Blocks Stacking: The robot is asked to build the blocks to form specific words. This task tests the model's ability in language following and precise pick-and-place.

We evaluate these benchmarks by progress score, where the details of progress for each task are defined in the appendix. For reproducibility, we run each test 10 times and get the average score of each task.

### 5.1 Pre-trained Weights

In this experiment, we test the effectiveness of different pre-trained weights. We fine-tune the pretrained models on our proposed benchmarks, using 100 training trajectories per task (each ranging from 30 seconds to 1 minute in duration). The following configurations are evaluated:

• G0 (Stage-1): VLA with only Stage-1 pre-training.

• G0 (Stage-2 200h): VLA with only Stage-2 pre-training (200 hours of data).

• G0 (Stage-2 400h): VLA with only Stage-2 pre-training (400 hours of data).

\- G0 (Full): VLA with Stage-1 followed by Stage-2 pre-training (400 hours of data).

\- G0 (Scratch): VLA without any action pre-training (initialized from the original VLM weights).

\- $\pi_0$: $\pi_0$ [12] with officially released pre-trained weights as a baseline.

All models are fine-tuned under identical settings for four epochs. The results are shown in Figure 9. Overall, G0 (Full) achieves the highest average progress score. In particular, it demonstrates superior object-picking ability in Table Bussing, Microwave Operation, and Bed Making. G0 (Stage-2 400h) and G0 (Stage-2 200h) achieve the best performance in language following and action consistency, as well as the strongest whole-body control capabilities, which are further discussed in Section 5.3. By contrast, G0 (Stage-1) performs the worst among all pre-trained models, underscoring the importance of single-embodiment pre-training.

We observe that Stage-1 pre-training primarily enhances VLA's ability to perform simple and universal action patterns, such as pick-and-place and push-and-pull. Meanwhile, Stage-2 pre-training grounds the model specifically to our robot platform, leading to improved action stability and instruction following.

![](images/68e37489eafb74454b7cbf4179e45853dd1dba131a8d81da1e395d9e6eeca576.webp)  
Figure 11: Per-skill progress scores on the Bed Making task. Stage-2 single-embodiment pre-training substantially improves chassis, torso control, while cross-embodiment pre-training (Stage-1, $\pi_{0}$ ) yields weaker performance, in some cases worse than training from scratch.

### 5.2 Few-shot Transfer

![](images/c8af6137a4a445c321551d080b87de45e42d0f0a9327470e4eeaf476475427af.webp)  
Figure 10: Few-shot performance of VLAs. Few-shot transfer performance on Table Bussing and Microwave Operation. Stage-2 pre-training markedly improves success rates and execution smoothness, while Stage-1 pre-training alone offers no clear advantage over training from scratch.

In this part, we specifically assess the few-shot transfer capability of our VLA. We fine-tune the model using only 20 trajectories for each of two tasks: Table Bussing and Microwave Operation. Each model is fine-tuned with the same setting for 10 epochs.

As shown in Figure 10, models with Stage-2 pre-training significantly outperform those without. In addition to this quantitative improvement, we also observe that these models produce noticeably smoother and more stable actions during execution. These results suggest that single-embodiment pre-training substantially enhances few-shot generalization within the same embodiment, underscoring the importance of single-embodiment data in our Galaxea Open-World Dataset. Notably, models pre-trained solely with Stage-1 do not show a clear advantage over models trained from scratch. This indicates that cross-embodiment action pre-training alone may be insufficient for a model's ability to quickly adapt to a new embodiment in few-shot settings.

### 5.3 Embodiment-specific Actions

In this section, we present a detailed analysis of embodiment-specific actions. The Bed Making is a long-horizon task which requires frequent, coordinated, and precise whole-body control, including the chassis, torso and arms. These are embodiment-specific behaviors that are not represented in cross-embodiment datasets such as OXE. We report the progress scores by skill in Figure 11.

Stage-2 pre-training on single-embodiment data significantly improves the model's performance on these embodiment-specific skills, suggesting that such capabilities are effectively acquired during this stage of pre-training. In contrast, models trained with cross-embodiment data (e.g., Stage-1 pre-training and $\pi_{0}$ ) demonstrate substantially weaker instruction following for chassis-related actions and less accurate torso control. In some cases, they even underperform compared to models trained from scratch. We hypothesize that the large embodiment gap between our robot and those in the OXE dataset used for Stage-1 pre-training hinders the model's ability to acquire embodiment-specific skills. These findings highlight the need to carefully design the use of cross-embodiment data in pre-training strategies to ensure positive knowledge transfer.

## 6 Evaluating G0-VLM

In our dual-system framework, G0-VLM serves as the task planner, processing human instructions and environmental observations to generate executable commands for the downstream VLA module. The effectiveness of this process depends critically on two aspects: the accuracy of command-observation alignment, which ensures the VLM correctly interprets perceptual inputs, and the fidelity of action primitives, which determines whether the VLA can properly execute the generated commands. We therefore design our evaluation metrics to rigorously assess both aspects of VLM performance.

We investigate two key questions: (i) whether fine-tuning is necessary compared to using pretrained models directly, and (ii) how supervised fine-tuning (SFT) can enhance the VLM's capabilities in robotic tasks, particularly in improving action-grounding accuracy. To address these, we benchmark several established models, including Gemini-2.5-pro and Qwen2.5-VL (with variants of different parameter sizes), against our fine-tuned versions. To ensure a fair comparison, we design standardized prompts containing task-specific instructions, atomic action options, and output examples for all baseline models. This setup restricts the models to selecting only from the provided options, eliminating variability due to prompt design and focusing evaluation on their core capabilities.

Table 1 demonstrates that our fine-tuned model surpasses baseline accuracy by over 50%, with task-specific tuning enabling language instructions that are directly executable by VLAs. This validates our key hypothesis that robotic applications require not just general-purpose vision-language understanding, but precisely aligned action primitives through domain adaptation.

Table 1: Instruction accuracy in benchmark tasks (%).

<table><tr><td>Model</td><td>Table bussing</td><td>Microwave operation</td><td>Make the bed</td><td>Build blocks</td></tr><tr><td>Gemini-2.5-pro</td><td>32.0</td><td>15.8</td><td>54.2</td><td>55.0</td></tr><tr><td>Qwen2.5-VL-72B</td><td>26.3</td><td>16.8</td><td>48.1</td><td>21.7</td></tr><tr><td>Qwen2.5-VL-32B</td><td>21.3</td><td>14.8</td><td>54.2</td><td>21.0</td></tr><tr><td>Qwen2.5-VL-7B</td><td>26.3</td><td>17.2</td><td>46.9</td><td>24.7</td></tr><tr><td>G0-VLM</td><td>83.3</td><td>74.2</td><td>78.2</td><td>75.6</td></tr></table>

## 7 Conclusion

We have introduced Galaxea Open-World Dataset, a large-scale, high-fidelity, and richly annotated resource designed to accelerate research in robotic mobile manipulation. By pre-training on the dataset, we present G0, a dual system composed of a VLM for planning and a VLA model for execution. G0 achieves state-of-the-art performance across a diverse set of benchmarks.

## 8 Contributors

Dataset operation. Tao Jiang, Jianning Cui, Xiao Liu

Policy training and evaluation. Tianyuan Yuan, Yicheng Liu, Chenhao Lu, Shuiqi Cheng, Jianning Cui, Xiao Liu, Tao Jiang

Project supervision. Hang Zhao, Huazhe Xu, Jiyang Gao

We sincerely thank the data collection team, the hardware team and the marketing team at Galaxea for their support.

## References

[1] Quan Vuong, Sergey Levine, Homer Rich Walke, Karl Pertsch, Anikait Singh, Ria Doshi, Charles Xu, Jianlan Luo, Liam Tan, Dhruv Shah, et al. Open x-embodiment: Robotic learning datasets and rt-x models. In Towards Generalist Robots: Learning Paradigms for Scalable Skill Acquisition@ CoRL2023, 2023.

[2] Caelan Reed Garrett, Rohan Chitnis, Rachel Holladay, Beomjoon Kim, Tom Silver, Leslie Pack Kaelbling, and Tomás Lozano-Pérez. Integrated task and motion planning. Annual review of control, robotics, and autonomous systems, 4(1):265–293, 2021.

[3] Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, et al. Do as i can, not as i say: Grounding language in robotic affordances. arXiv preprint arXiv:2204.01691, 2022.

[4] Daniel Kahneman. Thinking, fast and slow. macmillan, 2011.

[5] Jun Chen, Han Guo, Kai Yi, Boyang Li, and Mohamed Elhoseiny. Visualgpt: Data-efficient adaptation of pretrained language models for image captioning. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 18030–18040, 2022.

[6] Weijia Shi, Xiaochuang Han, Chunting Zhou, Weixin Liang, Xi Victoria Lin, Luke Zettlemoyer, and Lili Yu. Lmfusion: Adapting pretrained language models for multimodal generation. arXiv preprint arXiv:2412.15188, 2024.

[7] Weihan Wang, Qingsong Lv, Wenmeng Yu, Wenyi Hong, Ji Qi, Yan Wang, Junhui Ji, Zhuoyi Yang, Lei Zhao, Song XiXuan, et al. Cogvlm: Visual expert for pretrained language models. Advances in Neural Information Processing Systems, 37:121475–121499, 2024.

[8] Andrew Szot, Bogdan Mazoure, Omar Attia, Aleksei Timofeev, Harsh Agrawal, Devon Hjelm, Zhe Gan, Zsolt Kira, and Alexander Toshev. From multimodal llms to generalist embodied agents: Methods and lessons. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 10644–10655, 2025.

[9] Suneel Belkhale and Dorsa Sadigh. Minivla: A better vla with a smaller footprint, 2024. URL https://github.com/Stanford-ILIAD/openvla-mini.

[10] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024.

[11] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. Fast: Efficient action tokenization for vision-language-action models. arXiv preprint arXiv:2501.09747, 2025.

[12] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. $\pi_{0}$: A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024.

[13] Songming Liu, Lingxuan Wu, Bangguo Li, Hengkai Tan, Huayu Chen, Zhengyi Wang, Ke Xu, Hang Su, and Jun Zhu. Rdt-1b: a diffusion foundation model for bimanual manipulation. arXiv preprint arXiv:2410.07864, 2024.

[14] Qixiu Li, Yaobo Liang, Zeyu Wang, Lin Luo, Xi Chen, Mozheng Liao, Fangyun Wei, Yu Deng, Sicheng Xu, Yizhong Zhang, et al. Cogact: A foundational vision-language-action model for synergizing cognition and action in robotic manipulation. arXiv preprint arXiv:2411.19650, 2024.

[15] Junjie Wen, Yichen Zhu, Jinming Li, Minjie Zhu, Zhibin Tang, Kun Wu, Zhiyuan Xu, Ning Liu, Ran Cheng, Chaomin Shen, et al. Tinyvla: Towards fast, data-efficient vision-language-action models for robotic manipulation. IEEE Robotics and Automation Letters, 2025.

[16] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. $pi_{0.5}$: a vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

[17] Jiaming Liu, Hao Chen, Pengju An, Zhuoyang Liu, Renrui Zhang, Chenyang Gu, Xiaoqi Li, Ziyu Guo, Sixiang Chen, Mengzhen Liu, et al. Hybridvla: Collaborative diffusion and autoregression in a unified vision-language-action model. arXiv preprint arXiv:2503.10631, 2025.

[18] Can Cui, Pengxiang Ding, Wenxuan Song, Shuanghao Bai, Xinyang Tong, Zirui Ge, Runze Suo, Wanqi Zhou, Yang Liu, Bofang Jia, Han Zhao, Siteng Huang, and Donglin Wang. Open-helix: A short survey, empirical analysis, and open-source dual-system vla model for robotic manipulation, 2025. URL https://arxiv.org/abs/2505.03912.

[19] Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. Hi robot: Open-ended instruction following with hierarchical vision-language-action models. arXiv preprint arXiv:2502.19417, 2025.

[20] Chongkai Gao, Zixuan Liu, Zhenghao Chi, Junshan Huang, Xin Fei, Yiwen Hou, Yuxuan Zhang, Yudi Lin, Zhirui Fang, Zeyu Jiang, et al. Vla-os: Structuring and dissecting planning representations and paradigms in vision-language-action models. arXiv preprint arXiv:2506.17561, 2025.

[21] Homer Rich Walke, Kevin Black, Tony Z Zhao, Quan Vuong, Chongyi Zheng, Philippe Hansen-Estruch, Andre Wang He, Vivek Myers, Moo Jin Kim, Max Du, et al. Bridgedata v2: A dataset for robot learning at scale. In Conference on Robot Learning, pages 1723–1736. PMLR, 2023.

[22] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. Droid: A large-scale in-the-wild robot manipulation dataset. arXiv preprint arXiv:2403.12945, 2024.

[23] Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, et al. Robomind: Benchmark on multi-embodiment intelligence normative data for robot manipulation. arXiv preprint arXiv:2412.13877, 2024.

[24] Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xuan Hu, Xu Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. arXiv preprint arXiv:2503.06669, 2025.

[25] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. In Conference on Robot Learning, pages 2165–2183. PMLR, 2023.

[26] Shiduo Zhang, Zhe Xu, Peiju Liu, Xiaopeng Yu, Yuan Li, Qinghui Gao, Zhaoye Fei, Zhangyue Yin, Zuxuan Wu, Yu-Gang Jiang, et al. Vlabench: A large-scale benchmark for language-conditioned robotics manipulation with long-horizon reasoning tasks. arXiv preprint arXiv:2412.18194, 2024.

[27] Modi Shi, Li Chen, Jin Chen, Yuxiang Lu, Chiming Liu, Guanghui Ren, Ping Luo, Di Huang, Maoqing Yao, and Hongyang Li. Is diversity all you need for scalable robotic manipulation? arXiv preprint arXiv:2507.06219, 2025.

[28] Frederik Ebert, Yanlai Yang, Karl Schmeckpeper, Bernadette Bucher, Georgios Georgakis, Kostas Daniilidis, Chelsea Finn, and Sergey Levine. Bridge data: Boosting generalization of robotic skills with cross-domain datasets. arXiv preprint arXiv:2109.13396, 2021.

[29] Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, Thomas Unterthiner, Daniel Keysers, Skanda Koppula, Fangyu Liu, Adam Grycner, Alexey

Gritsenko, Neil Houlsby, Manoj Kumar, Keran Rong, Julian Eisenschlos, Rishabh Kabra, Matthias Bauer, Matko Bošnjak, Xi Chen, Matthias Minderer, Paul Voigtlaender, Ioana Bica, Ivana Balazevic, Joan Puigcerver, Pinelopi Papalampidi, Olivier Henaff, Xi Xiong, Radu Soricut, Jeremiah Harmsen, and Xiaohua Zhai. PaliGemma: A versatile 3B VLM for transfer. arXiv preprint arXiv:2407.07726, 2024.

[30] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

## A Appendix / supplemental material

### A.1 Evaluation Details

Here we present the score rubric that measures the progress of each task which is presented as follows:

Table Bussing: This task is scored out of 6 points. Each action is treated as a pick-and-place operation, with 1 point awarded for a successful pick and 1 point for a successful place.

Microwave Operation: This task is scored out of 5 points, awarded for the following steps: picking the correct food, placing it on the plate, opening the microwave, placing the plate inside, and closing the microwave.

Bed Making: This task is scored out of 4 points, corresponding to: moving toward the bed, lifting the torso and grasping the quilt, leaning the torso back, and moving to flatten the quilt.

Blocks Stacking: This task is scored out of 6 points. Each action is treated as a pick-and-stack operation, with 1 point awarded for a successful pick and 1 point for a successful stack.
