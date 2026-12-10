---
id: tencent:hy-embodied-vlm-1-0
title: Hy-Embodied-VLM-1.0: Efficient Physical-World Agents
source_url: https://arxiv.org/abs/2607.12894
source_sha256: d39c3dee5a4bd9126b7b65dee63a09d2ea8268c7e000c48f50f41de11496ab68
ocr_sha256: ae2a89e2b3f7e706310952a4be68cc95d3a21fa02b9903fc94c003cccf9f996d
---

# Hy-Embodied-VLM-1.0: Efficient Physical-World Agents

Tencent Robotics X Hy Vision Team Futian Laboratory

Building capable embodied agents requires not only multimodal perception and understanding, but also agentic capabilities for reasoning about actions, adapting to evolving situations, and interacting with the physical world. In this report, we introduce Hy-Embodied-VLM-1.0, an efficient and powerful embodied foundation model specifically designed for embodied agents operating in the physical world. To cultivate such capabilities from the pre-training stage onward, we define an action-centric capability taxonomy comprising three progressive dimensions: Action-Relevant State Understanding, Action-Transition Reasoning, and Sequential and Adaptive Reasoning. Guided by this taxonomy, we develop a systematic data pipeline and curate data mixtures spanning both pre-training and post-training. To deliver strong physical-world understanding and interaction capabilities while supporting latency-sensitive deployment, we build our model on the Hy3-A3B language backbone and the Hy-ViT2 vision encoder. Its efficient Mixture-of-Experts architecture combines strong model capacity with high inference efficiency. We evaluate Hy-Embodied-VLM-1.0 on a comprehensive suite of 38 benchmarks covering embodied perception, physical-world understanding, and embodied reasoning. The model achieves the best performance among similarly sized models on 19 of the 38 benchmarks and substantially outperforms strong competitors, including Qwen3.6-A3B and Cosmos 3. Compared with the previous-generation Hy-Embodied-0.5 MoT-2B, Hy-Embodied-VLM-1.0 improves average performance by $8.4\%$. Despite activating only 3B parameters, it achieves performance close to that of the previous-generation model with 32B activated parameters. Beyond static benchmark evaluation, Hy-Embodied-VLM-1.0 also demonstrates strong performance on embodied agentic tasks requiring multi-turn interaction and long-horizon reasoning.

Github: github.com/Tencent-Hunyuan/HY-Embodied
Model: huggingface.co/tencent/Hy-Embodied-VLM-1.0

![](images/7ccd4779448362826dbe60a4177aca4ce348a39e05a8d13ed7c85f4cca4006d0.webp)

![](images/7bcbbbbcabd152673b2cdb4bf53dbc83b628a3ea9ed25dc0f82bace6928c4f13.webp)  
Fig. 1: Performance Comparison. Hy-Embodied-VLM-1.0 consistently outperforms strong VLM baselines of comparable scale across the three capability levels of our embodied intelligence taxonomy, achieving the best overall performance across all 38 benchmarks.

## Contents

1 Introduction 3
2 Data and Taxonomy 4
2.1 Taxonomy 4
2.2 Data 6
2.2.1 Pre-training Data 6
2.2.2 Supervised Fine-tuning Data 7
2.2.3 Reinforcement Learning Data 9
3 Model Architecture 10
4 Training 11
4.1 Pre-Training 11
4.2 Mid-Training & SFT 12
4.3 Reinforcement Learning 12
4.3.1 Policy Optimization with GRPO 12
4.3.2 Task-Aware Embodied Rewards 13
4.3.3 Stage I: Reasoning-Elicitation RL 14
4.3.4 Stage II: Reward-Specialized RL 15
4.4 Rejection-Sampling Fine-Tuning 15
4.4.1 Reasoning Data Synthesis via Rejection Sampling 15
4.4.2 Reasoning Internalization 16
5 Evaluation 16
5.1 Action-Relevant State Understanding 17
5.2 Action-Transition Reasoning 19
5.3 Sequential and Adaptive Reasoning 20
5.4 Vision-Language Navigation 23
5.4.1 Instruction-Following Navigation on R2R-CE 23
5.4.2 Zero-Shot Object-Goal Navigation on MP3D 24
6 Conclusion 24
A Contributors 31
B Visualizations 32

## 1 Introduction

Agents operating in the digital world have made remarkable progress in recent years (Google, 2025; OpenAI, 2025; Anthropic, 2025; DeepSeek-AI et al., 2024; Park et al., 2023; Yang et al., 2024a; Xie et al., 2024), exhibiting increasingly strong capabilities for multi-step interaction, tool use, and long-horizon reasoning. These advances have enabled agents to autonomously pursue complex goals through iterative perception, reasoning, and action. Extending such agentic capabilities to the physical world, however, requires more than fundamental multimodal perception, understanding, and reasoning (Liu et al., 2023; Bai et al., 2023). Models need to reason about and execute actions, understand how the environment evolves in response to their actions, and continuously adapt their behavior to changing physical conditions. Developing these capabilities remains a significant challenge. To address these challenges and build generalizable, high-performing agents for the physical world, we develop an action-centric capability taxonomy consisting of three progressive levels. Action-Relevant State Understanding focuses on accurately and robustly understanding the states of the agent and its environment, including fundamental physical properties, three-dimensional spatial structures, and embodiment-related attributes. Action-Transition Reasoning focuses on understanding actions and agent-environment interactions, planning basic actions, and reasoning about their consequences and the underlying physical principles. Sequential and Adaptive Reasoning further extends these capabilities to complex, long-horizon action sequences, requiring models to reason over past actions and future goals and to perform reflection, repair, and recovery during complex interactions.

In this report, we introduce Hy-Embodied-VLM-1.0, an efficient and powerful embodied foundation model specifically designed for embodied agents operating in the physical world. Hy-Embodied-VLM-1.0 continues the central vision of the Hy-Embodied series: transferring the broad intelligence developed in the digital world to agents that perceive, reason, and act in the physical world. Following the Vision-Language Model paradigm (Liu et al., 2023), we leverage the extensive knowledge and reasoning capabilities of language models, retain strong multimodal perception and understanding, and extend these capabilities toward action-centric reasoning and interaction in physical environments. As a substantial upgrade over Hy-Embodied-0.5, Hy-Embodied-VLM-1.0 introduces major improvements in both data and model design. On the data side, our action-centric capability taxonomy guides the construction of a systematic data pipeline and carefully designed mixtures across pre-training and post-training. On the model side, we integrate the Hy3-A3B language backbone with the Hy-ViT2 vision encoder (Hunyuan Vision Team et al., 2025; Yu et al., 2026) and adopt an efficient Mixture-of-Experts (Shazeer et al., 2017) architecture, enabling strong physical-world understanding and interaction capabilities while maintaining high inference efficiency for latency-sensitive deployment.

Evaluation continues to play a central role in the development of Hy-Embodied-VLM-1.0. To more comprehensively assess the capabilities required by physical-world agents, we substantially expand our evaluation suite to 38 benchmarks. These benchmarks span three progressive capability levels, ranging from fine-grained multimodal and environmental perception, through action and interaction understanding, to complex agentic tasks requiring sequential decision-making and long-horizon reasoning. We compare Hy-Embodied-VLM-1.0 with three recent state-of-the-art models of comparable scale: Qwen3.6-A3B (Qwen Team, 2026b), NVIDIA Cosmos 3-8B (Agarwal et al., 2026), and Embodied-R1.5-8B (Yuan et al., 2026). Among the compared models, Hy-Embodied-VLM-1.0 ranks first on 19 of the 38 benchmarks and second on another 11. It also achieves the highest average performance across all three capability categories, outperforming the strongest competing model, Qwen3.6-A3B, by $4.4\%$ on average. Compared with the previous-generation Hy-Embodied-0.5 MoT-2B, our model improves average performance by $8.4\%$. Moreover, with only 3B activated parameters—approximately one-tenth of those used by the previous-generation A32B model—it achieves nearly comparable overall performance. These results demonstrate that Hy-Embodied-VLM-1.0 delivers substantial gains in both capability and computational efficiency. We further assess the model on vision-and-language navigation tasks that place greater demands on systematic interaction and long-horizon decision-making. On the R2R-CE benchmark (Anderson et al., 2018; Krantz et al., 2020), our model achieves state-of-the-art performance among methods in the RGB-only setting. It also exhibits strong zero-shot navigation capabilities on the Matterport3D Object Goal Navigation task (Chang et al., 2017), demonstrating its ability to transfer physical-world understanding and agentic reasoning to challenging interactive environments.

![](images/192ad1ac80262fff9a0d29ba5616c8d72905d92226f4cefdf90843037ea88ba7.webp)  
Fig. 2: Capability Taxonomy of Hy-Embodied-VLM-1.0. We organize embodied intelligence into a three-level hierarchy that progresses from action-relevant state understanding, to action-transition reasoning, and finally to sequential and adaptive reasoning. The first level builds an actionable representation of the current physical scene; the second level grounds immediate actions and reasons about the local transitions they induce; and the third level composes and revises decisions over time through planning, navigation, reflection, and recovery. This taxonomy guides our data construction and benchmark evaluation, linking perception, action, and feedback into a unified capability progression.

## 2 Data and Taxonomy

### 2.1 Taxonomy

Embodied foundation models are expected to operate in physical environments where perception, reasoning, and decision-making are tightly coupled. Unlike general-purpose VLMs, which primarily answer visual questions or describe image content, embodied models must understand the physical world in an action-relevant manner. This requires recognizing entities and their properties, reasoning about spatial and robotic constraints, understanding interactions and potential state changes, and supporting temporally extended decision-making under goals and feedback. To systematically characterize these requirements, we introduce a capability taxonomy for Hy-Embodied-VLM-1.0.

As illustrated in Figure 2, the taxonomy organizes embodied capabilities into three conceptual levels: Action-Relevant State Understanding, Action-Transition Reasoning, and Sequential and Adaptive Reasoning. These levels describe a broad progression of capabilities, from understanding the current physical state, through reasoning about actions and local state transitions, to planning, navigation, and recovery over extended horizons. Rather than prescribing a fixed inference procedure, the taxonomy serves as a unified framework that connects capability formulation with targeted data construction and benchmark evaluation, ensuring consistency across model development and empirical assessment.

Action-Relevant State Understanding. The first level focuses on understanding the current physical scene in an action-relevant manner. For embodied agents, perception is not limited to object recognition or image captioning; it should provide useful information for downstream interaction, such as objects, parts, attributes, states, geometry, robot-centric cues, affordances, and task-relevant conditions. We decompose this level into three complementary capabilities: physical and semantic perception, spatial reasoning, and robotics-centric understanding.

Physical and Semantic Perception provides the basic visual grounding needed for embodied reasoning. It includes object and part recognition, counting and pointing, attribute and state understanding, as well as depth and metric estimation. These capabilities allow the model to identify what is present in the scene and describe the physical or semantic properties that may affect later decisions.

Spatial Reasoning extends visual perception to the geometric structure of the environment. It covers 3D geometry and relations, metric distance and orientation, perspective taking, pose reasoning, multi-view correspondence, spatial memory, free-space and placement reasoning, and scene reconstruction. These abilities help the model understand where entities are located, how they are organized, and how spatial structure changes or remains consistent across viewpoints and observations.

Robotics-Centric Understanding further connects scene understanding to robot operation. It emphasizes the robot's embodiment and viewpoint, task-relevant objects, functional parts, affordances, manipulation regions, and feasible placement regions. This capability is important because an embodied model must not only understand the scene as an observer, but also identify which objects, regions, and constraints are relevant for a robot to act.

Together, these capabilities characterize the model's ability to form action-relevant scene understanding. They provide the foundation for downstream embodied reasoning by grounding objects, geometry, robotic context, affordances, and physical constraints in the current environment.

Action-Transition Reasoning. The second level focuses on reasoning about actions, interactions, and the local changes associated with them. While state understanding describes what is currently true in the environment, embodied decision-making also requires the model to understand what can be done, where an action should be applied, and how the scene may change after an action or interaction. We organize this level into interaction understanding, action decision and grounding, and physical feasibility with local effects.

Interaction Understanding captures the ability to recognize and interpret interactions among humans, robots, and objects. It includes identifying participants and targets, understanding interaction semantics, and localizing interactions over time. This capability is especially important for embodied scenarios where the model must reason about ongoing human-object, robot-object, or human-robot activities rather than isolated static objects.

Action Decision and Grounding concerns immediate action-oriented reasoning. Given a scene and a task context, the model should be able to identify plausible next actions or skills, ground them to target objects or functional parts, predict action points, generate trajectories or visual traces, and support task-conditioned grounding for manipulation or navigation. This capability connects scene understanding with concrete embodied decisions.

Physical Feasibility and Local Effects emphasizes whether an action is physically meaningful under the current conditions and what local consequences it may induce. It includes reasoning about spatial preconditions, physical executability, action mechanisms, postconditions, and immediate state changes. For example, an embodied model should be able to reason about whether an object can be grasped, where the action should be applied, and what visible or functional change may follow.

Overall, Action-Transition Reasoning captures the model's ability to connect the current scene with possible actions and their local consequences. It bridges static understanding and temporally extended behavior by emphasizing interaction, grounding, feasibility, and short-range physical change.

Sequential and Adaptive Reasoning. The third level focuses on embodied reasoning over time. Many real-world tasks cannot be solved through a single observation or a single local action: they require maintaining history, following language goals, composing multiple steps, monitoring progress, and adapting when execution deviates from expectation. We therefore define Sequential and Adaptive Reasoning to cover long-horizon composition and planning, vision-language navigation, and reflection-based repair and recovery.

Long-Horizon Composition and Planning requires the model to organize multiple actions or subgoals into a coherent temporal structure. It includes goal decomposition, causal action ordering, progress-aware continuation, and multi-step skill composition. Rather than only selecting a locally plausible next action, this capability emphasizes whether the model can reason about how a sequence of decisions contributes to a longer-term objective.

Vision-Language Navigation represents a class of temporally extended embodied tasks where the model must follow language goals through continuous visual observations. It involves language goal following, spatial memory, egomotion and history, viewpoint and map reasoning, multi-step navigation, and wrong-turn recovery. This capability highlights the need to combine instruction grounding, spatial reasoning, and sequential decision-making under partial and changing observations.

Reflection, Repair, and Recovery focuses on adaptation when execution or planning does not proceed as intended. It includes failure detection and diagnosis, causal analysis, counterfactual reasoning, plan repair, recovery, replanning, and continuation. Such capabilities are essential for robust embodied behavior, since real-world environments are uncertain and physical execution often introduces unexpected outcomes.

Together, these capabilities characterize the model's ability to reason over history, goals, and feedback in temporally extended tasks. They move beyond local action reasoning toward planning, navigation, progress tracking, and recovery, enabling a broader form of embodied intelligence that can adapt over time.

In summary, the proposed taxonomy frames embodied intelligence as a hierarchy of capabilities from action-relevant state understanding, to action-transition reasoning, and finally to sequential and adaptive reasoning. This capability hierarchy provides a top-down design principle for Hy-Embodied-VLM-1.0: it guides how we organize training data, how we select and group evaluation benchmarks, and how we analyze the strengths and limitations of the resulting model across different forms of physical-world reasoning.

### 2.2 Data

#### 2.2.1 Pre-training Data

Hy-Embodied-VLM-1.0 inherits the pre-training data mixture from Hy-Embodied-0.5 (Team et al., 2026) without additional modification. This pre-training corpus provides a broad foundation for physical-world understanding, covering visual perception, spatial reasoning, embodied-centric supervision, and general vision-language understanding. Specifically, it includes large-scale data for object grounding, detection, depth estimation, segmentation, pointing and counting, spatial correspondence, geometry, affordance, trajectory understanding, and planning-oriented reasoning. We keep this stage unchanged because it already establishes the low-level visual grounding and general embodied understanding required by our capability taxonomy. Therefore, the main data evolution of Hy-Embodied-VLM-1.0 is introduced in the subsequent supervised fine-tuning and reinforcement learning stages, where we further specialize the model toward action-transition reasoning and sequential adaptive reasoning.

#### 2.2.2 Supervised Fine-tuning Data

The supervised fine-tuning stage further specializes Hy-Embodied-VLM-1.0 toward the capability hierarchy introduced above. We inherit the high-quality SFT data mixture from Hy-Embodied-0.5, which already covers embodied perception, spatial understanding, grounding, affordance, trajectory, and planning-oriented reasoning (Team et al., 2026). On top of this foundation, we introduce additional capability-oriented data to better cover the three levels of our taxonomy: action-relevant state understanding, action-transition reasoning, and sequential and adaptive reasoning. As illustrated in Figure 3, the SFT mixture expands state-level supervision with depth reasoning and task-conditioned grounding, transition-level supervision with social interaction, trajectory reasoning, and physical-causal reasoning, and sequential-level supervision with failure-aware reasoning and vision-language navigation. We also adapt selected embodied manipulation data from Embodied-R1.5 (Yuan et al., 2026), while reorganizing them according to our capability taxonomy rather than treating them as a separate data source. All added data are constructed to strengthen general embodied capabilities, rather than to target any individual benchmark.

Depth Reasoning. To improve metric depth understanding and geometry-aware reasoning across indoor and outdoor scenes, we construct supervision from Argoverse 2 (Wilson et al., 2023), Matterport3D (Chang et al., 2017), nuScenes (Caesar et al., 2020), ScanNet++ (Yeshwanth et al., 2023), and Taskonomy (Zamir et al., 2018). For aligned RGB–D data, we obtain metric depth directly from valid depth pixels. For driving data, we transform calibrated LiDAR points into the camera frame, project them onto the image plane, filter invalid projections, and randomly retain up to 100 candidates per image. We normalize the reference focal length to 1,000 pixels through isotropic resizing, updating the intrinsics and point coordinates accordingly, and rectify images when required by their calibration. Each target is sampled at least 60 pixels from the image boundary and indicated by a red arrow ending at a solid green anchor, providing localized metric-depth supervision. Based on these geometrically grounded annotations, we further synthesize chain-of-thought (CoT) examples that require combining multiple depth cues through intermediate reasoning steps. For evaluation, we curate Depth-InHouse benchmark, an in-house 4,677-question multiple-choice benchmark for depth-dependent real-world spatial understanding, including counterintuitive cases designed to distinguish genuine depth reasoning from shortcuts based on 2D appearance.

Task-conditioned Grounding and Affordance Localization. To strengthen action-relevant state understanding and action grounding in manipulation scenarios, we incorporate data that requires the model to localize task-relevant objects, functional parts, feasible interaction regions, and target placement regions under natural-language instructions. Unlike generic referring expression grounding, these samples emphasize whether the grounded region is meaningful for a potential robot action. For example, the model may need to identify a graspable part, a pullable surface, a suction point, or a placement region that satisfies the task context and physical constraints. This type of data supports both robotics-centric state understanding and action-transition reasoning, since the model must connect visual entities with their functional roles in embodied tasks.

Social Interaction. To enhance interaction understanding, we introduce data that requires the model to recognize participants, targets, interaction semantics, and temporally localized social or human-object activities. The corpus integrates three complementary data sources. The primary source comprises egocentric videos of human-human social interactions, collected from public web videos and our in-house recordings. For these videos, we manually annotate the social cues of the person currently interacting with the ego wearer, covering interactant identification, gaze and head-direction estimation, pointing gesture and target recognition, body pose and orientation understanding, and emotion recognition. These annotations are provided in two complementary supervision formats: structured JSON predictions and targeted question-answering pairs, which together form the core of the dataset. To broaden the coverage of social interactions, we further incorporate publicly available data sampled from AVA v2.2 (Gu et al., 2018) and HICO-DET (Chao et al., 2018), constructing question-answering pairs that cover human-centric motion, social behaviors, object manipulation, and human-object interactions. These samples require the model to reason over temporal context, localize relevant humans and objects when necessary, and identify the corresponding interaction patterns. In our implementation, all coordinates are normalized to integers ranging from 0 to 1000 and represented in a fixed output format.

![](images/82a36a3503e7c79dc445205f8610fb0f59cfb6d613bf48db42e098399f72ae33.webp)  
Fig. 3: Data Distribution for Supervised Fine-tuning and Reinforcement Learning. We organize the post-training data of Hy-Embodied-VLM-1.0 according to the proposed capability taxonomy, covering state understanding, transition reasoning, and sequential reasoning. The SFT data expands the inherited Hy-Embodied-0.5 mixture with additional capability-oriented supervision for depth reasoning, task-conditioned grounding, social interaction, trajectory reasoning, physical-causal reasoning, failure-aware reasoning, and vision-language navigation. The RL mixture focuses on verifiable embodied reasoning tasks, providing reward-driven supervision across state reasoning, grounding, interaction, planning, reflection, and navigation-related capabilities.

Object-centric and Robot-centric Trajectory Supervision. To enhance action-transition reasoning, we introduce trajectory-oriented supervision that teaches the model how objects, robot end-effectors, or human-operated objects move during manipulation. These data present a visual observation together with a task or motion description, and supervise the model with ordered point sequences representing object motion, end-effector motion, or human-demonstrated manipulation traces. Compared with static point grounding, trajectory supervision exposes the model to the spatial structure of action execution, helping it reason about direction, continuity, intermediate waypoints, and local state changes caused by manipulation. These data mainly strengthen action decision and grounding, physical transition understanding, and the connection between local actions and their expected visual evolution.

Causal Reasoning. To strengthen physically grounded causal reasoning, we construct supervision from egocentric and robotic manipulation videos (Grauman et al., 2022; Lin et al., 2022; Sermanet et al., 2024; Bu et al., 2025), building on prior work on causal task understanding and procedure planning (Jia et al., 2022; Qiu et al., 2024; Azzolini et al., 2025; Lu et al., 2026; Zhao et al., 2026). For each video, we first identify the overall task goal and decompose the procedure into ordered steps with explicit preconditions, effects, and inter-step dependencies. Each step is then temporally grounded to a visually supported interval, while ambiguous or unsupported steps are removed. Within each retained interval, we track the agent, objects, and state change, using keyframes to anchor the transition. Complex actions are decomposed into timestamped atomic interactions. These structured annotations are paired with task-appropriate visual evidence and converted into question-answering samples covering action executability, effect prediction, step composition, and causal robustness. Reasoning traces are generated under physical constraints, and all samples are filtered for visual grounding and logical consistency.

Failure-aware Robotic Reasoning. To strengthen reflection, repair, and recovery, we include failure-aware robotic reasoning data from robot execution videos, perturbed task plans, and failure cases. These samples ask the model to judge execution status, verify whether a subtask plan is reasonable, identify erroneous actions or stages, and provide recovery-oriented suggestions when appropriate. Such supervision encourages the model to reason about execution progress, causal failure patterns, and corrective behavior from visual and textual context. This data is especially relevant to sequential and adaptive reasoning, where the model must go beyond recognizing the current scene and instead reason about whether the task is proceeding as intended and how it may be repaired after deviation.

Vision-Language Navigation. We construct a two-stage vision-language navigation (VLN) dataset to enhance instruction following, spatial memory, and closed-loop decision-making in indoor environments. Trajectories are collected in Habitat (Savva et al., 2019) on the R2R-CE train split (Anderson et al., 2018; Krantz et al., 2020) using only egocentric RGB observations. In the first stage, a shortest-path oracle policy generates expert demonstrations by executing low-level actions along geodesic shortest paths. At each visited state, the language instruction and a temporally sampled observation history are paired with a target action chunk containing four future oracle actions from the discrete action space {forward, left, right, stop}. As expert demonstrations provide limited coverage of the state distribution induced by the learned policy, the second stage applies Dataset Aggregation (DAgger) (Ross et al., 2011) using the first-stage policy. Following Efficient-VLN (Zheng et al., 2025), the behavior policy selects the oracle policy with probability $\beta_t = 1 - \alpha^{t/T}$ and the learned policy otherwise, where $t$ denotes the current step, $T$ denotes the ground-truth path length in steps, and $\alpha = 0.5$. This schedule progressively shifts execution from learned-policy exploration to oracle guidance, exposing the model to error-induced states while constraining rollout length. For every visited state, the corresponding oracle action chunk is retained as the supervision target irrespective of the policy used for execution, providing correction signals for direction-selection errors, premature or missed termination, and accumulated trajectory deviations. After collection, we remove malformed and post-termination samples, truncate repetitive action sequences, and rebalance turning and stopping examples to improve goal-state recognition and termination prediction.

#### 2.2.3 Reinforcement Learning Data

The reinforcement learning stage further improves Hy-Embodied-VLM-1.0 on verifiable embodied reasoning tasks. Compared with supervised fine-tuning, which provides broad capability coverage through high-quality demonstrations, the RL stage emphasizes tasks whose outputs can be automatically parsed and evaluated with reliable rule-based rewards. As illustrated in Figure 3, our RL data follows the same capability-oriented organization as the SFT mixture, covering state reasoning, transition reasoning, pointing and grounding, planning, reflection, and navigation-related capabilities. The training mixture contains both our existing embodied RL data and selected additional data adapted from Embodied-R1.5 (Yuan et al., 2026), which are reorganized according to our taxonomy to strengthen spatial reasoning, object-centric motion understanding, point localization, and 3D trajectory reasoning. All RL samples are constructed around general embodied capabilities rather than individual benchmarks.

Spatial and Metric State Reasoning. To strengthen action-relevant state understanding, we include multi-frame spatial reasoning data that requires the model to estimate physical quantities and reason about spatial relations in indoor environments. These tasks cover object size estimation, object counting, absolute distance estimation between objects, room size estimation, and navigation-oriented spatial relation reasoning. The inputs are represented as multiple visual observations from the same environment, encouraging the model to integrate information across views and build a more stable understanding of scale, distance, layout, and orientation. Such data provides reward-driven supervision for metric physical reasoning and spatially grounded scene understanding.

Pointing, Grounding, and Affordance Prediction. To improve robotics-centric grounding and action-oriented localization, we include tasks that require the model to output structured coordinates or regions, such as points, bounding boxes, and missing-object locations. These samples train the model to identify robot-relevant regions, affordance areas, contact points, placement positions, and geometrically implied target locations under task or scene constraints. Compared with open-ended language supervision, these tasks provide more direct learning signals for embodied grounding because the predicted spatial outputs can be evaluated against ground-truth coordinates or regions. They mainly strengthen the connection between visual-language understanding and actionable spatial representations.

Object-centric and Robot-centric Trajectory Reasoning. To enhance action-transition reasoning, we include trajectory prediction data that requires the model to output ordered point sequences describing object motion, robot end-effector motion, or articulated-part movement. The 2D trajectory data encourages the model to reason about how manipulated objects or robot embodiments move in the image plane, while the 3D trace data further requires depth-aware trajectory prediction for articulated objects such as doors and handles. These samples expose the model to the spatial continuity of action execution and the local changes induced by manipulation. They provide structured supervision for reasoning about action direction, motion topology, intermediate waypoints, and visual consequences of embodied actions.

Sequential Process and Navigation Reasoning. To improve sequential and adaptive reasoning, we include tasks involving process ordering, navigation direction prediction, and history-conditioned spatial decisions. These samples require the model to reason beyond a single static observation by comparing multiple frames, identifying plausible temporal order, or deciding how an embodied agent should move relative to a target. Although these tasks do not define a complete closed-loop system, they provide verifiable signals for temporal organization, navigation-oriented reasoning, and progress-aware embodied understanding.

## 3 Model Architecture

We build our vision-language model upon the Hy-series by adopting the A3B large language model as the language backbone. The backbone follows a Mixture-of-Experts (MoE) architecture (Shazeer et al., 2017) with approximately 30B total parameters, while only around 3B parameters are activated for each token during inference. Following the standard vision-language architecture (Liu et al., 2023), a dedicated vision encoder is coupled with the language model through a lightweight connector. This modular design allows the vision encoder to specialize in visual perception while the language model focuses on reasoning and text generation. Instead of introducing complex architectural modifications, we adopt well-established components to ensure stable training and practical deployment.

A key objective of our design is to achieve a favorable balance between model capability and inference efficiency. Previous studies and empirical experience consistently demonstrate that scaling language models leads to stronger reasoning ability, richer expression, and better instruction following. However, many existing large language models employ dense architectures in which all model parameters participate in every forward pass, resulting in substantial computational cost during inference. To address this issue, A3B adopts a MoE architecture that dynamically routes each token to a small subset of specialized experts. Consequently, only 3B parameters are activated during inference, enabling the model to retain the representational capacity of a much larger model while maintaining computational cost comparable to that of a significantly smaller one. This property makes the model particularly suitable for large-scale deployment.

![](images/bca671365855f0557513c2d16f484b71e76d5e0273bebf25b36e0b4b1f6a3365.webp)  
Fig. 4: Training pipeline of Hy-Embodied-VLM-1.0. Supervised fine-tuning and RL turn $\theta_{pt}$ into a reasoner $\theta_{rl}$, whose rollouts are used to re-train a fresh model $\theta_{cons}$ from $\theta_{pt}$ by rejection-sampling fine-tuning; a final reward-specialized RL stage yields the deployed model $\theta_{final}$.

On the vision side, we employ a native-resolution Vision Transformer (ViT) (Dosovitskiy et al., 2020; Dehghani et al., 2023; Tschannen et al., 2025) as the visual encoder, following the design philosophy of the Hy-ViT series (Hunyuan Vision Team et al., 2025; Yu et al., 2026). Unlike conventional vision encoders that require every image to be resized to a fixed resolution, the deployed Hy-ViT2 encoder accepts images with arbitrary resolutions and aspect ratios. This capability preserves fine-grained visual information and reduces the distortion caused by image resizing. The extracted visual features are projected into the representation space of the language model through the connector and are processed jointly with the textual context within a unified sequence. We further introduce several multimodal adaptations to improve the modeling of visual inputs while preserving the overall simplicity and effectiveness of the architecture.

## 4 Training

The training of Hy-Embodied-VLM-1.0 is organized around a single goal: to cultivate embodied agentic reasoning, so that the model does not merely produce embodied answers but reasons about states, actions, transitions, and long-horizon decisions in the sense of the capability taxonomy. Building on a pre-trained VLM, we inject physical-world competence through embodied pre-training and supervised fine-tuning, and then develop reasoning through a self-evolving post-training loop that couples reinforcement learning with rejection-sampling fine-tuning. All stages share the Hy3-A3B Mixture-of-Experts backbone and the Hy-ViT2 vision encoder, activating roughly 3B parameters per token. Figure 4 illustrates the overall training path: reinforcement learning first elicits a strong reasoner $\theta_{\mathrm{rl}}$ from the supervised checkpoint $\theta_{\mathrm{sft}}$, whose rollouts are rejection-sampled and folded back to re-train a fresh model $\theta_{\mathrm{cons}}$ from the pre-trained checkpoint $\theta_{\mathrm{pt}}$, which a final reward-specialized RL stage then turns into the deployed agent $\theta_{\mathrm{final}}$.

### 4.1 Pre-Training

Hy-Embodied-VLM-1.0 is initialized from a pre-trained VLM with robust general vision-language alignment, which lets us reuse broad multimodal knowledge and devote the pre-training budget to the physical-world competencies that general VLMs typically lack. On this initialization we perform embodied continued pre-training over a large multimodal corpus that couples low-level visual perception (2D/3D grounding, detection, depth estimation, segmentation, pointing, and counting) with spatial correspondence, geometry, affordance, and trajectory and planning-oriented supervision. Optimized with the standard autoregressive objective, this stage establishes the fine-grained visual grounding and general embodied understanding required by the lowest level of our taxonomy, and yields the foundational checkpoint $\theta_{pt}$ that anchors all subsequent post-training.

### 4.2 Mid-Training & SFT

Between pre-training and the post-training loop, we run a mid-training and supervised fine-tuning stage that turns the perceptually grounded backbone into a broadly capable instruction follower covering the full capability taxonomy, while lightly introducing an explicit reasoning mode. We treat this as a single continuous process over a curated mixture rather than two sharply delimited phases, gradually shifting from broad capability coverage toward more targeted, higher-quality supervision as training proceeds.

Concretely, the mixture combines a large amount of general embodied supervision with a small, carefully curated set of high-quality thinking traces. The general supervision is spread across all three taxonomy levels of Section 2 so that no capability is starved, ranging from physical and semantic perception, depth and metric estimation, and spatial and robotics-centric grounding at the state level, through interaction understanding, action grounding, and physical feasibility at the transition level, to long-horizon planning, failure-aware reflection, and vision-language navigation at the sequential level. This breadth gives the model near-complete coverage of the embodied skills we target and teaches it the output interfaces required for downstream reward-driven training. On top of it we mix in the thinking traces, i.e., long chain-of-thought demonstrations that externalize intermediate reasoning before committing to an answer. These traces are produced by a human-model collaborative pipeline and individually verified for reasoning quality, logical correctness, and answer consistency. This thinking set is kept intentionally small, on the order of a few tens of thousands of examples: its purpose is not to teach reasoning content but to activate a reliable thinking format and provide a cold start for RL, while the depth and breadth of embodied reasoning are cultivated by the self-evolving RL/RFT loop that follows. The resulting checkpoint $\theta_{\mathrm{sft}}$ is thus a broadly competent policy carrying a lightly seeded reasoning behavior.

### 4.3 Reinforcement Learning

Reinforcement learning is the engine of embodied agentic reasoning in our pipeline, and we apply it at two points: an elicitation stage that turns the shallowly seeded SFT policy into a genuine reasoner (Section 4.3.3), and a specialization stage that, after reasoning has been consolidated by RFT, sharpens precision by training reward-specialized policies that are then fused into the deployed model (Section 4.3.4). Both stages share the same optimizer, reward family, and normalization scheme, which we describe first. Embodied targets are highly heterogeneous. They span geometric grounding, trajectory prediction, discrete decisions, continuous metric estimation, and open-ended reasoning, so the central technical challenge is to provide a low-noise and comparable learning signal across all of them.

#### 4.3.1 Policy Optimization with GRPO

We optimize the policy with GRPO(Shao et al., 2024), which avoids a separately learned value network by estimating advantages from a group of sampled responses. For each multimodal input $x = (I, Q)$, we draw a group of $G$ responses $\{y_1, \ldots, y_G\}$ from the behavior policy $\pi_{\theta_{\text{old}}}$ and score each with the task-aware reward described below, yielding $\mathbf{r} = \{r_1, \ldots, r_G\}$. The policy is updated with a token-level clipped surrogate objective:

$$
\mathcal {L} _ {\mathrm{RL}} (x) = - \frac {1}{\sum_ {i = 1} ^ {G} | y _ {i} |} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| y _ {i} |} \min \Bigl (\rho_ {i, t} \hat {A} _ {i}, \operatorname{clip} \bigl (\rho_ {i, t}, 1 - \epsilon_ {\text {low}}, 1 + \epsilon_ {\text {high}} \bigr) \hat {A} _ {i} \Bigr),\tag{1}
$$

where the per-token importance ratio is

$$
\rho_ {i, t} = \frac {\pi_ {\theta} (y _ {i , t} \mid x , y _ {i , <   t})}{\pi_ {\theta_ {\mathrm{old}}} (y _ {i , t} \mid x , y _ {i , <   t})}.\tag{2}
$$

The advantage $\hat{A}_{i}$ is shared across all tokens of rollout $y_{i}$. In its standard form, GRPO computes a group-relative advantage by normalizing rewards within the sampled group,

$$
\hat {A} _ {i} ^ {\mathrm{group}} = \frac {r _ {i} - \mu (\mathbf {r})}{\sigma (\mathbf {r}) + \epsilon}, \qquad \mu (\mathbf {r}) = \frac {1}{G} \sum_ {j} r _ {j}, \sigma (\mathbf {r}) = \sqrt {\frac {1}{G} \sum_ {j} \left(r _ {j} - \mu (\mathbf {r})\right) ^ {2}}.\tag{3}
$$

We use a group size of G = 16 and an essentially on-policy update scheme in which the PPO mini-batch size matches the rollout batch size (Schulman et al., 2017). We further adopt asymmetric clipping with an effective importance-ratio range of $[0.8, 1.35]$, which we find more stable than symmetric clipping for long-chain multimodal RL, and we mask groups with zero reward variance $(\sigma(\mathbf{r}) = 0)$ since they carry no relative learning signal.

Because our task mixture is highly heterogeneous, the per-group standard deviation in Eq. (3) leaves reward scales incomparable across tasks. Building on prior work on stabilizing GRPO (Yuan et al., 2026; Li et al., 2026), we therefore keep the within-group mean but normalize by the reward standard deviation over the whole batch B,

$$
\hat {A} _ {i} = \frac {r _ {i} - \mu_ {\mathrm{group}}}{\sigma_ {\mathcal {B}} + \epsilon},\tag{4}
$$

which unifies gradient magnitudes across capabilities. Both RL stages below use $\hat{A}_{i}$ of Eq. (4) in the objective of Eq. (1).

#### 4.3.2 Task-Aware Embodied Rewards

A single uniform reward is inadequate for embodied outputs. We therefore assign each sample a reward function according to the structure of its target, so that partial spatial or temporal correctness is distinguished from complete failure whenever this is meaningful:

$$
r = R _ {\tau} (y, y ^ {\star}) \in [ 0, 1 ],\tag{5}
$$

where $\tau$ is the task type, y the model response, and $y^{\star}$ the reference. Our principle is to use deterministic, structure-aware rewards whenever the target admits reliable parsing, and to fall back to an LLM judge only when necessary.

Geometric grounding. For tasks with explicit geometric structure we use dense overlap-or distance-based rewards rather than exact match. A single bounding box is scored by Intersection-over-Union, $R = \text{IoU}(b, b^*)$. For multi-object detection we first solve a Hungarian assignment between predicted and reference boxes on their center distances, yielding a matched set M, and then penalize count mismatch,

$$
R = \left(\frac {1}{| \mathcal {M} |} \sum_ {(i, j) \in \mathcal {M}} \operatorname{IoU} (b _ {i}, b _ {j} ^ {\star})\right) \cdot \frac {\min (n _ {\text {pred}} , n _ {\text {ref}})}{\max (n _ {\text {pred}} , n _ {\text {ref}})}.\tag{6}
$$

For pointing, a single predicted point p is scored by a sharpened normalized distance,

$$
R = \max \Bigl (0, 1 - \frac {\| p - p ^ {\star} \| _ {2}}{\delta} \Bigr), \qquad \delta = 200,\tag{7}
$$

while multi-point localization (e.g., segmentation-style contact regions) uses a Chamfer-based reward on image coordinates normalized to $[0,1]$,

$$
R = \exp \Big (- \frac {d _ {\mathrm{CD}} (P , P ^ {\star})}{\tau_ {c}} \Big), \qquad d _ {\mathrm{CD}} (P, P ^ {\star}) = \frac {1}{| P |} \sum_ {p \in P} \min _ {q \in P ^ {\star}} \| p - q \| _ {2} + \frac {1}{| P ^ {\star} |} \sum_ {q \in P ^ {\star}} \min _ {p \in P} \| q - p \| _ {2},\tag{8}
$$

with temperature $\tau_{c}=0.05$.

Trajectories and 3D traces. For 2D trajectory and path prediction we use a similarity reward based on the (length-normalized) discrete Fréchet distance $d_{F}$,

$$
R = \max \bigl (0, 1 - \kappa d _ {F} (y, y ^ {\star}) \bigr), \qquad \kappa = 2,\tag{9}
$$

which rewards curves that follow the reference path while penalizing gross deviations. For depth-aware 3D traces we combine a 2D path term with a per-waypoint metric-depth term,

$$
R = 0.7 R _ {\mathrm{traj}} + 0.3 R _ {\mathrm{depth}}, \qquad R _ {\mathrm{depth}} = \frac {1}{N} \sum_ {k = 1} ^ {N} \max \Big (0, 1 - 2 \frac {| d _ {k} - d _ {k} ^ {\star} |}{| d _ {k} ^ {\star} | + \varepsilon} \Big),\tag{10}
$$

so that trajectory correctness is never masked out by missing or noisy depth predictions.

Discrete and constrained outputs. For outputs with discrete or strongly constrained formats we use lighter-weight exact-match-style rewards. Multiple-choice, binary judgment, and counting use $R = \mathbb{1}[\hat{y} = y^{\star}]$. Sequential-but-discrete targets such as ordering use a partial-credit reward based on the normalized longest common subsequence, $R = \text{LCS}(\hat{y}, y^{\star}) / |y^{\star}|$. Continuous estimation tasks (object size, absolute distance, room size) use a regression reward that decays smoothly with relative error,

$$
R = \max \Bigl (0, 1 - 2 \frac {| p - p ^ {\star} |}{| p ^ {\star} | + \varepsilon} \Bigr),\tag{11}
$$

which provides more informative gradients than hard-threshold accuracy. For direction- and navigation-style spatial-relation questions, we extract the model's final committed direction set $\mathcal{D}$ (ignoring intermediate directions mentioned during reasoning) and score it against the reference set $\mathcal{D}^{\star}$ under a "hit-and-no-contradiction" rule: $R = 1$ if $\mathcal{D} \cap \mathcal{D}^{\star} \neq \emptyset$ and $\mathcal{D}$ contains no axis-opposite of any reference direction, and $R = 0$ otherwise.

Open-ended fallback and masking. For open-ended embodied reasoning whose correctness cannot be robustly determined by rules, we use an LLM-based judge as a fallback,

$$
r _ {\text { free }} = J (q, y, y ^ {\star}) \in \{0, 1 \}.\tag{12}
$$

The judge is also used to extract structured answers (choice letters, numbers, directions) when rule-based parsing fails, so that a correct answer is not penalized for formatting alone. When the judge service itself fails to return a verdict, we emit a sentinel reward and mask the corresponding sample from the gradient update, ensuring that infrastructure noise is never confused with an incorrect answer. Overall, this design follows one rule—reward structure should match output structure—which we find essential for stabilizing RL across heterogeneous embodied capabilities.

#### 4.3.3 Stage I: Reasoning-Elicitation RL

The first RL stage acts directly on the cold-started policy $\theta_{sft}$, whose reasoning is shallow and inconsistent, and rewards trajectories that arrive at verifiably correct action-relevant conclusions across the taxonomy. The RL data is refreshed adaptively around the current model, retaining samples near the capability frontier and keeping the mix balanced across the taxonomy so that no capability is over-optimized. Because the reward is verifiable and remains dense wherever partial correctness is meaningful, this stage transforms the seeded thinking format into genuine embodied agentic reasoning, producing the policy $\theta_{rl}$. Rather than training on the RL trajectories directly, which entangle correct and spurious reasoning and reflect a narrow end-of-RL distribution, we use $\theta_{rl}$ as a generator for the rejection-sampling stage of Section 4.4.

#### 4.3.4 Stage II: Reward-Specialized RL

The second RL stage is applied after reasoning has been scaled and consolidated by RFT, starting from the consolidated checkpoint $\theta_{cons}$ of Section 4.4. Its purpose is to squeeze out the last increments of precision, and it exploits a structural property of our reward family: the tasks split cleanly into a continuous-reward regime and a discrete-reward regime, and these two regimes impose conflicting optimization pressures. Continuous rewards, covering pointing, grounding, trajectory, depth, and metric estimation, provide dense, smoothly varying gradients that reward sub-pixel and sub-unit precision and generally favor concise, decisive outputs. Discrete rewards, covering multiple-choice, judgment, ordering, navigation direction, and open-ended reasoning, are sparse and threshold-like, and typically benefit from longer, more exploratory reasoning. Optimizing both with a single policy forces a compromise: the sparse-reward tasks pull the model toward longer chains that slightly blur the fine-grained precision demanded by the dense tasks, and vice versa.

To avoid this interference, we train two specialists from the shared initialization $\theta_{cons}$ using the same GRPO objective (Eq. 1) and global batch reward normalization (Eq. 4), but on disjoint reward regimes: $\theta_{cont}$ is optimized on the continuous-reward mixture to maximize geometric and metric precision, and $\theta_{disc}$ is optimized on the discrete-reward mixture to maximize decision, planning, and reflection accuracy. We then fuse the two sets of parameters into a single model. The fused model $\theta_{final}$ is the deployed Hy-Embodied-VLM-1.0 A3B: an efficient physical-world agent that unifies precise action-relevant state understanding, grounded action and transition reasoning, and robust sequential and adaptive reasoning within a single 3B-active-parameter model.

### 4.4 Rejection-Sampling Fine-Tuning

Rejection-sampling fine-tuning bridges the two RL stages: it turns the reasoning elicited by Stage-I RL into a large, clean, and broadly-covering corpus, and then consolidates it into a fresh model that becomes the initialization for Stage-II RL. Following the self-evolving paradigm of rejection-sampling fine-tuning (DeepSeek-AI et al., 2025), this proceeds in two steps: synthesizing high-quality long-CoT data with the RL policy (Section 4.4.1), and re-training from the clean pre-training checkpoint (Section 4.4.2).

#### 4.4.1 Reasoning Data Synthesis via Rejection Sampling

RL sharpens reasoning but is an expensive way to scale it. We therefore use the reasoning-elicited policy $\theta_{rl}$ (Section 4.3.3) as a generator of high-quality long-CoT data. Concretely, we take queries from the large direct-answer pool of Section 4.2 and, for each query, draw a small number of candidate reasoning trajectories under a best-of-N rollout with N = 4. Each candidate is then filtered along three complementary axes:

1. Answer correctness. The final answer must pass the same verifiable reward $R_{\tau}$ used during RL (Section 4.3.2), i.e., $R_{\tau}(y, y^{\star}) \geq \eta_{\tau}$ for a task-specific threshold $\eta_{\tau}$.

2. Thinking quality. The reasoning trace is scored by an LLM critic for logical coherence, absence of repetition, and grounding of intermediate steps in the visual input; low-quality or shortcut chains are rejected.

3. Self-consistency. We favor queries whose retained trajectories agree on the final answer across the N samples, using inter-sample agreement as a proxy for the reliability of the reasoning rather than a lucky guess.

Because the source queries are drawn from the taxonomy-balanced direct-answer corpus, the synthesized long-CoT data inherits the same broad capability coverage while upgrading the supervision from a bare answer to a verified reasoning trajectory. After filtering, this step yields approximately 1M high-quality long-CoT examples, which we denote $D_{cot}$.

#### 4.4.2 Reasoning Internalization

We then internalize the elicited reasoning into a fresh model. Rather than continuing to fine-tune the RL policy, which would carry over its narrow end-of-RL distribution, we restart from the clean pre-training checkpoint $\theta_{pt}$ and fine-tune on the synthesized long-CoT data together with the remaining direct-answer data. Learning reasoning and direct-answer behaviors jointly from a clean base lets the model absorb long-horizon agentic reasoning while retaining broad, decisive competence. We run this self-evolving cycle for a single iteration, which we find sufficient to internalize stable embodied reasoning, yielding the checkpoint $\theta_{cons}$ that initializes the reward-specialized RL of Section 4.3.4.

## 5 Evaluation

We evaluate Hy-Embodied-VLM-1.0 A3B as an efficient physical-world agent through both capability-oriented benchmarking and closed-loop deployment. Rather than treating embodied intelligence as a collection of isolated visual question-answering tasks, we organize 38 diagnostic benchmarks around three stages of a perception-action loop: understanding the current physical state, reasoning about actions and their state transitions, and maintaining adaptive behavior over extended horizons. We then examine whether these capabilities can be integrated into persistent agent behavior by deploying the model in two complementary vision-language navigation settings.

Comparison Protocol. To disentangle capability improvements from gains obtained simply by increasing model size, our primary ranking on the 38 diagnostic benchmarks compares Hy-Embodied-VLM-1.0 A3B only with models in a comparable active-parameter regime: Hy-Embodied-0.5 MoT-2B (Team et al., 2026), Qwen3.6-A3B (Qwen Team, 2026b), Embodied-R1.5 (Yuan et al., 2026), and Cosmos3-Nano (Agarwal et al., 2026). Specifically, Embodied-R1.5 has 8B parameters, while the VLM component of Cosmos3-Nano is also 8B, placing both within the scale range considered in our comparison. Hy-Embodied-0.5 A30B (Team et al., 2026) is retained solely as a larger-scale reference and is excluded from the best/second-best ranking and highlighting. To ensure a consistent comparison, we independently evaluate Qwen3.6-A3B, Embodied-R1.5, and Cosmos3-Nano using the same evaluation pipeline; hence, their scores may differ from those reported in the corresponding papers. We also account for differences in the inference modes supported by each model. Embodied-R1.5 is available only in its Instruct configuration and does not provide a separate thinking mode. For Cosmos3-Nano, we observe that enabling thinking leads to substantially degraded performance; we therefore report its non-thinking results. Qwen3.6-A3B and all Hy-Embodied variants, including Hy-Embodied-VLM-1.0 A3B, are evaluated in thinking mode. These configurations are explicitly indicated in the table headers. For each benchmark, we follow its official evaluation protocol, orient the reported metric such that higher is better, and present scores in percentage form. Category averages are computed within each capability category, while the overall average covers all 38 diagnostic benchmarks. The downstream VLN experiments follow task-specific agent formulations, baselines, and metrics, which are described separately in Section 5.4.

Overall Results. As summarized in Figure 1, Hy-Embodied-VLM-1.0 A3B achieves the highest average score in all three diagnostic capability categories under the parametercomparable protocol. Across the 38 benchmarks, it ranks first on 19 and second on 11, placing among the top two on 30 benchmarks. Its overall average reaches 65.6, outperforming Qwen3.6-A3B, the strongest comparable baseline overall, by 4.4 points (65.6 vs. 61.2) and improving over Hy-Embodied-0.5 MoT-2B by 8.4 points (65.6 vs. 57.2). This consistent advantage across state understanding, action-transition reasoning, and adaptive planning shows that the gains cannot be attributed merely to a larger active model. Instead, Hy-Embodied-VLM-1.0 A3B combines broad physical-world competence with a compact active-parameter budget, establishing it as an efficient physical-world agent for practical embodied deployment. Complementing these diagnostic results, the closed-loop evaluations in Section 5.4 show that the same compact model attains leading navigation performance under both route-instruction and object-goal specifications, providing system-level evidence that these capabilities transfer to persistent embodied interaction.

To identify where these gains arise and how they translate into agent behavior, we first structure the following three subsections around the perception–action loop that underpins effective physical-world agency. We begin with how the agent constructs an action-relevant representation of its current environment, then study how it converts that representation into grounded actions and predicts their local effects, and finally evaluate how it maintains progress, plans over extended horizons, and recovers from execution failures. Section 5.4 then moves from capability diagnosis to system-level deployment, testing whether the model can integrate perception, action reasoning, and adaptive planning throughout closed-loop navigation.

### 5.1 Action-Relevant State Understanding

Capability. Reliable physical-world action begins with an accurate estimate of the current state. An agent must recognize relevant entities and attributes, recover geometric and viewpoint-dependent relations, and ground objects and affordances into actionable spatial representations. Errors at this stage propagate directly to subsequent decision-making: an agent cannot select a safe interaction or construct a valid plan if it misidentifies the target, its pose, or the surrounding free space. Action-relevant state understanding therefore serves as the perceptual foundation that converts raw visual observations into a structured state on which physical reasoning can operate.

Benchmarks. We evaluate this capability on 23 benchmarks spanning three complementary groups. Physical and Semantic Perception assesses object, attribute, and point-level understanding using BLINK (Fu et al., 2024), CV-Bench (Tong et al., 2024), PixMo-Points (Deitke et al., 2025), and PointBench (Cheng et al., 2025). Spatial Understanding evaluates depth, viewpoint, geometry, and spatial-relation reasoning using our internal Depth-InHouse benchmark, 3DSRBench (Ma et al., 2025), All-Angles-Bench (Yeh et al., 2026), DA-2K (Yang et al., 2024b), ERQA (Team et al., 2025), EmbSpatial-Bench (Du et al., 2024), MMSI-Bench (Yang et al., 2025b), MindCube (Yin et al., 2025), SAT (Ray et al., 2024), SIBench-mini (Yu et al., 2025), SITE-Bench-Image (Wang et al., 2025), and ViewSpatial-Bench (Li et al., 2025). Robotics-Centric Understanding further measures embodied grounding, affordance understanding, and manipulation-relevant scene comprehension using OpenEQA (Majumdar et al., 2024), PartAfford (Xu et al., 2022), RoboAfford (Tang et al., 2025), RoboRefIt (Lu et al., 2023), RefSpatial-Bench (Zhou et al., 2025), RoboSpatial-Home (Song et al., 2025), and Where2Place (Yuan et al., 2024). Together, these benchmarks test whether the model can extract the objects, geometry, spatial relations, and actionable properties required before acting.

Results. As shown in Table 1, Hy-Embodied-VLM-1.0 A3B achieves the highest average among parameter-comparable models, scoring 68.6. This result exceeds Qwen3.6-A3B, the strongest comparable baseline in this category, by 4.9 points (68.6 vs. 63.7). Hy-Embodied-VLM-1.0 A3B ranks first on 11 of the 23 benchmarks and second on nine more, placing among the top two on 20 benchmarks. Its leading results span physical perception, fine-grained spatial reasoning, and robotics-centric grounding, rather than concentrating on a single task format. This breadth indicates that the model constructs a robust, action-relevant representation of the physical scene, providing a reliable perceptual foundation for downstream decision-making.

Table 1: Results on Action-Relevant State Understanding. Physical and semantic perception, spatial understanding, and robotics-centric understanding. All scores are reported as percentages. The primary comparison is conducted among models with a comparable active-parameter scale; Hy-Embodied-0.5 A30B $^{\dagger}$ is included only as a larger-model reference and is excluded from ranking; Embodied-R1.5 is evaluated in its only available Instruct configuration; Cosmos3-Nano is reported in non-thinking mode because enabling thinking substantially degrades its performance; Qwen3.6-A3B and all Hy-Embodied variants are evaluated in thinking mode. \_\_\_\_ and \_\_\_\_ denote the best and second-best results among the parameter-comparable models, respectively.

<table><tr><td>Subcategory</td><td>Benchmark</td><td>Hy-Embodied 0.5 MoT-2B thinking</td><td>Hy-Embodied  ${0.5}\mathrm{A}{30}{\mathrm{\;B}}^{ \dagger }$  thinking</td><td>Qwen3.6 A3B thinking</td><td>Embodied-R1.5 8B Instruct</td><td>Cosmos3-Nano 8B non-thinking</td><td>Hy-Embodied VLM-1.0 A3B thinking</td></tr><tr><td rowspan="4">Physical &amp; Semantic Perception</td><td>BLINK</td><td>82.7</td><td>87.1</td><td>87.9</td><td>77.8</td><td>82.4</td><td>87.3</td></tr><tr><td>CV-Bench</td><td>89.2</td><td>88.8</td><td>88.6</td><td>86.8</td><td>88.0</td><td>89.7</td></tr><tr><td>PixMo-Points</td><td>51.4</td><td>62.6</td><td>57.5</td><td>57.1</td><td>59.8</td><td>64.6</td></tr><tr><td>PointBench</td><td>69.0</td><td>74.8</td><td>35.1</td><td>59.1</td><td>39.2</td><td>71.7</td></tr><tr><td rowspan="12">Spatial Understanding</td><td>Depth-InHouse</td><td>45.7</td><td>57.6</td><td>63.0</td><td>52.0</td><td>47.0</td><td>67.6</td></tr><tr><td>3DSRBench</td><td>57.0</td><td>56.6</td><td>49.9</td><td>42.6</td><td>31.9</td><td>52.6</td></tr><tr><td>All-Angles-Bench</td><td>55.1</td><td>71.8</td><td>64.0</td><td>48.4</td><td>51.9</td><td>63.4</td></tr><tr><td>DA-2K</td><td>92.3</td><td>90.2</td><td>81.4</td><td>80.5</td><td>82.8</td><td>83.2</td></tr><tr><td>ERQA</td><td>54.5</td><td>62.3</td><td>57.5</td><td>37.3</td><td>45.0</td><td>60.8</td></tr><tr><td>EmbSpatial-Bench</td><td>82.8</td><td>84.1</td><td>83.2</td><td>76.0</td><td>80.0</td><td>82.7</td></tr><tr><td>MMSI-Bench</td><td>33.2</td><td>39.2</td><td>41.9</td><td>29.8</td><td>34.0</td><td>41.8</td></tr><tr><td>MindCube</td><td>66.3</td><td>69.2</td><td>55.0</td><td>27.9</td><td>32.8</td><td>70.0</td></tr><tr><td>SAT</td><td>76.7</td><td>87.3</td><td>80.7</td><td>60.7</td><td>54.0</td><td>78.0</td></tr><tr><td>SIBench-mini</td><td>58.2</td><td>67.3</td><td>60.9</td><td>51.9</td><td>52.5</td><td>64.5</td></tr><tr><td>SITE-Bench-Image</td><td>62.7</td><td>74.7</td><td>71.7</td><td>60.3</td><td>59.6</td><td>72.3</td></tr><tr><td>ViewSpatial-Bench</td><td>53.1</td><td>59.8</td><td>49.0</td><td>43.7</td><td>52.0</td><td>53.3</td></tr><tr><td rowspan="7">Robotics-Centric Understanding</td><td>OpenEQA</td><td>54.4</td><td>73.2</td><td>73.2</td><td>53.9</td><td>53.8</td><td>63.1</td></tr><tr><td>PartAfford</td><td>30.1</td><td>65.2</td><td>25.5</td><td>82.6</td><td>32.2</td><td>63.7</td></tr><tr><td>RoboAfford</td><td>73.5</td><td>75.4</td><td>66.7</td><td>60.6</td><td>76.2</td><td>71.5</td></tr><tr><td>RoboReflt</td><td>82.8</td><td>85.2</td><td>78.5</td><td>77.2</td><td>55.4</td><td>88.2</td></tr><tr><td>RefSpatial-Bench</td><td>45.8</td><td>57.2</td><td>53.1</td><td>52.4</td><td>44.4</td><td>53.4</td></tr><tr><td>RoboSpatial-Home</td><td>55.7</td><td>76.6</td><td>70.9</td><td>69.1</td><td>58.3</td><td>69.4</td></tr><tr><td>Where2Place</td><td>68.0</td><td>70.0</td><td>70.0</td><td>73.0</td><td>71.0</td><td>65.0</td></tr><tr><td colspan="2">Category Average</td><td>62.6</td><td>71.1</td><td>63.7</td><td>59.2</td><td>55.8</td><td>68.6</td></tr></table>

Qualitative Analysis. Figure 5 illustrates how these capabilities appear in representative cases. At the physical and semantic level, Hy-Embodied-VLM-1.0 A3B correctly counts the flower pots containing flowers, localizes a specified bag with a point, grounds the boys matching a compositional attribute description, and recognizes the Roman numerals on a clock. The spatial examples require more than object recognition: the model distinguishes whether a car lies directly beneath a road sign, infers the orientation of a bench relative to the camera, and converts a sequence of egocentric room observations into the correct left-right route decisions. In robotics-centric scenes, it identifies task-specific affordances—such as where a bowl can be filled, where a mug should be grasped, and which free region is suitable for placement—and decomposes a manipulation video into meaningful subtasks. Together, these cases show that the model links semantic perception with geometry and actionability, producing the structured scene understanding needed for physical interaction.

![](images/94e97c2f4b912551ebac082ec7b84ff528c910796d0deb07d3ebbc7122d0fe9d.webp)  
Fig. 5: Qualitative analysis of action-relevant state understanding. Hy-Embodied-VLM-1.0 A3B demonstrates physical and semantic perception, spatial understanding, and robotics-centric understanding across counting, pointing, object grounding, attribute recognition, spatial relations, viewpoint reasoning, navigation, affordance grounding, and manipulation-task decomposition.

### 5.2 Action-Transition Reasoning

Capability. Recognizing the current state is necessary but insufficient for acting in the physical world. An agent must also infer the intent and dynamics of an interaction, choose an action that is feasible in the present configuration, ground that action to the correct object or direction, and anticipate its immediate physical effect. Action-transition reasoning provides this bridge from perception to control: it maps a state and goal to an executable local decision while accounting for how that decision changes the environment.

Benchmarks. We assess this capability with eight benchmarks organized into three groups. Interaction Understanding is evaluated with FineBench (Faure et al., 2026) and CrossHOI-Bench (Lei et al., 2026), which require recognizing human-object and cross-object interactions. Action Decision and Grounding is evaluated with PIO (Xue et al., 2025), VABench-Point and VABench-Visual-Trace (Yuan et al., 2025), and the affordance and trajectory tracks of ShareRobot-Bench (Ji et al., 2025); these tasks test interaction-point localization, affordance prediction, action grounding, and trajectory-level reasoning. Finally, RoboBench-MCQ (Luo et al., 2025) evaluates robotics-oriented action selection and local task reasoning. Collectively, these benchmarks measure whether a model can convert an observed physical state into a grounded action while anticipating the resulting local transition.

Results. Table 2 shows the clearest advantage of Hy-Embodied-VLM-1.0 A3B. It achieves an average of 64.1, outperforming Embodied-R1.5, the strongest parameter-comparable baseline in this category, by 5.3 points (64.1 vs. 58.8). The model ranks first on five of the eight benchmarks—FineBench, CrossHOI-Bench, PIO, ShareRobot-Bench-Trajectory, and RoboBench-MCQ—and second on VABench-Point. These gains consistently cover interaction recognition, action grounding, trajectory prediction, and local robotic decision-making. The results therefore show that the model does more than perceive a scene accurately: it can convert observations into grounded action choices and reason about the physical transitions induced by those actions. This strong action-oriented reasoning is central to its role as an efficient physical-world agent.

Table 2: Results on Action–Transition Reasoning. Interaction understanding, action decision and grounding, and local robotic task reasoning. All scores are reported as percentages. The primary comparison is conducted among models with a comparable active-parameter scale; Hy-Embodied-0.5 A30B $^{\dagger}$ is included only as a larger-model reference and is excluded from ranking; Embodied-R1.5 is evaluated in its only available Instruct configuration; Cosmos3-Nano is reported in non-thinking mode because enabling thinking substantially degrades its performance; Qwen3.6-A3B and all Hy-Embodied variants are evaluated in thinking mode. \_\_\_\_ and \_\_\_\_ denote the best and second-best results among the parameter-comparable models, respectively.

<table><tr><td>Subcategory</td><td>Benchmark</td><td>Hy-Embodied 0.5 MoT-2B thinking</td><td>Hy-Embodied 0.5 A30B $^{\dagger}$  thinking</td><td>Qwen3.6 A3B thinking</td><td>Embodied-R1.5 8B Instruct</td><td>Cosmos3-Nano 8B non-thinking</td><td>Hy-Embodied VLM-1.0 A3B thinking</td></tr><tr><td rowspan="2">Interaction Understanding</td><td>FineBench</td><td>56.9</td><td>61.4</td><td>76.9</td><td>67.1</td><td>63.5</td><td>80.3</td></tr><tr><td>CrossHOI-Bench</td><td>40.7</td><td>52.7</td><td>58.0</td><td>55.1</td><td>51.0</td><td>63.2</td></tr><tr><td rowspan="5">Action Decision &amp; Grounding</td><td>PIO</td><td>54.6</td><td>65.3</td><td>47.9</td><td>61.6</td><td>54.4</td><td>65.3</td></tr><tr><td>VABench-Point</td><td>26.0</td><td>57.8</td><td>50.5</td><td>61.4</td><td>45.2</td><td>59.7</td></tr><tr><td>VABench-Visual-Trace</td><td>75.0</td><td>72.0</td><td>80.3</td><td>89.8</td><td>81.6</td><td>79.7</td></tr><tr><td>ShareRobot-Bench-Affordance</td><td>26.8</td><td>28.6</td><td>28.2</td><td>25.2</td><td>23.0</td><td>26.7</td></tr><tr><td>ShareRobot-Bench-Trajectory</td><td>73.3</td><td>76.9</td><td>68.9</td><td>69.2</td><td>65.5</td><td>76.7</td></tr><tr><td>Robot Action &amp; Local Reasoning</td><td>RoboBench-MCQ</td><td>49.2</td><td>62.8</td><td>59.1</td><td>41.1</td><td>43.5</td><td>61.2</td></tr><tr><td colspan="2">Category Average</td><td>50.3</td><td>59.7</td><td>58.7</td><td>58.8</td><td>53.5</td><td>64.1</td></tr></table>

Qualitative Analysis. The cases in Figure 6 reveal how Hy-Embodied-VLM-1.0 A3B reasons across the state-action boundary. For interaction understanding, it identifies the social dynamics in a short video and determines the object attended to by a person from gaze, pose, and scene context. For action decision and grounding, the model tracks the progress of a utensil-cleaning sequence to select “place lid on container” as the appropriate next step, and infers the required downward motion for inserting a controller component into its slot. The physical-feasibility cases further require embodied frame transformation: the model selects a forward-right gripper motion to place a knife on a cloth and predicts how moving a bicycle in one camera view changes its apparent trajectory in another. These examples demonstrate that the model jointly uses interaction semantics, temporal progress, spatial grounding, and local physical constraints to select actions whose effects are consistent with the scene.

### 5.3 Sequential and Adaptive Reasoning

Capability. Real-world tasks unfold over multiple steps and rarely proceed exactly as planned. A capable agent must preserve relevant history, determine how far execution has progressed, compose local actions into a long-horizon plan, detect when an intended subtask has failed, and revise its behavior accordingly. Sequential and adaptive reasoning enables persistent agency: it prevents the model from treating each observation independently and allows it to continue making progress under changing or imperfect execution conditions.

![](images/a30a721b5ccf89e197c06ecad8a196e013367c3d73fbf830f88ba75f72a7a3c1.webp)  
Fig. 6: Qualitative analysis of action-transition reasoning. Hy-Embodied-VLM-1.0 A3B recognizes interaction intent, selects progress-consistent actions, grounds directional decisions, and reasons about local physical feasibility and viewpoint-dependent effects.

Benchmarks. We evaluate this capability on seven benchmarks spanning three groups. History- and Progress-Aware Reasoning uses SITE-Bench-Video (Wang et al., 2025), VSI-Bench (Yang et al., 2025a), EgoPlan2 (Qiu et al., 2024), and Cosmos (Azzolini et al., 2025) to test whether the model can integrate temporal observations with action history and task progress. Long-Horizon Planning and Composition is evaluated on VLABench (Zhang et al., 2025) and RoboBench-Planning (Luo et al., 2025), which require composing multiple actions toward a distant objective. Finally, RoboFAC (Ye et al., 2025) evaluates Reflection, Repair, and Recovery, testing whether the model can identify a failure and revise its behavior. Together, these benchmarks assess the temporal memory, planning, self-correction, and recovery capabilities required in dynamic physical environments.

Results. As reported in Table 3, Hy-Embodied-VLM-1.0 A3B again achieves the highest average among parameter-comparable models, reaching 57.4 and outperforming Qwen3.6-A3B by 1.4 points (57.4 vs. 55.9). It ranks first on VLABench, RoboBench-Planning, and RoboFAC and second on SITE-Bench-Video. The model consequently demonstrates competitive capability across temporal understanding, long-horizon task composition, reflection, and failure recovery—abilities that are particularly challenging for compact models but essential for persistent interaction in dynamic environments.

Qualitative Analysis. Figure 7 demonstrates three forms of reasoning required for sustained task execution. In long-horizon planning, the model traces how a straight dough rod is progressively rolled and bent into a U shape, then identifies joining the two ends as the next action needed to complete the ring. In progress-aware reasoning, it uses the current contents of a package to select placement of the air-column film as the next subtask and correctly orders shuffled frames of an egg-transfer sequence from approaching, to grasping, transporting, and finally releasing the egg. The reflection examples test whether the model can distinguish intended from actual outcomes: it recognizes that a carrot-cutting attempt failed because the knife never contacted the carrot, and, after a failed cylinder insertion, proposes a concrete recovery plan that reorients the grasp, aligns the cylinder with the target hole, and retries insertion. Rather than merely producing a plausible next action, the model explicitly tracks state changes, diagnoses execution failures, and adapts the plan to recover.

Table 3: Results on Sequential and Adaptive Reasoning. History-aware reasoning, long-horizon planning, and reflection and recovery. All scores are reported as percentages. The primary comparison is conducted among models with a comparable active-parameter scale; Hy-Embodied-0.5 A30B $^{\dagger}$ is included only as a larger-model reference and is excluded from ranking; Embodied-R1.5 is evaluated in its only available Instruct configuration; Cosmos3-Nano is reported in non-thinking mode because enabling thinking substantially degrades its performance; Qwen3.6-A3B and all Hy-Embodied variants are evaluated in thinking mode. and denote the best and second-best results among the parameter-comparable models, respectively.

<table><tr><td>Subcategory</td><td>Benchmark</td><td>Hy-Embodied 0.5 MoT-2B thinking</td><td>Hy-Embodied  ${0.5}{\mathrm{{A30B}}}^{ \dagger }$  thinking</td><td>Qwen3.6 A3B thinking</td><td>Embodied-R1.5 8B Instruct</td><td>Cosmos3-Nano 8B non-thinking</td><td>Hy-Embodied VLM-1.0 A3B thinking</td></tr><tr><td rowspan="4">History- &amp; Progress-Aware Reasoning</td><td>SITE-Bench-Video</td><td>63.5</td><td>72.5</td><td>71.1</td><td>59.1</td><td>57.6</td><td>69.2</td></tr><tr><td>VSIBench</td><td>60.5</td><td>68.3</td><td>57.5</td><td>59.2</td><td>50.4</td><td>58.9</td></tr><tr><td>EgoPlan2</td><td>45.5</td><td>51.4</td><td>49.9</td><td>61.0</td><td>42.6</td><td>49.6</td></tr><tr><td>Cosmos</td><td>54.3</td><td>65.5</td><td>67.8</td><td>68.6</td><td>67.1</td><td>66.9</td></tr><tr><td rowspan="2">Long-Horizon Planning &amp; Composition</td><td>VLABench</td><td>16.2</td><td>51.0</td><td>49.9</td><td>39.4</td><td>48.9</td><td>51.1</td></tr><tr><td>RoboBench-Planning</td><td>54.2</td><td>59.3</td><td>53.9</td><td>39.4</td><td>41.5</td><td>54.9</td></tr><tr><td>Reflection, Repair &amp; Recovery</td><td>RoboFAC</td><td>35.6</td><td>42.8</td><td>41.4</td><td>43.9</td><td>34.4</td><td>51.0</td></tr><tr><td colspan="2">Category Average</td><td>47.1</td><td>58.7</td><td>55.9</td><td>52.9</td><td>48.9</td><td>57.4</td></tr></table>

![](images/f0ae90aeda1b0ce499840075630b1cdfa8a2d802ac8d28ab3e9e80f4e4947005.webp)  
Fig. 7: Qualitative analysis of sequential and adaptive reasoning. Hy-Embodied-VLM-1.0 A3B performs long-horizon action composition, progress-aware temporal reasoning, failure diagnosis, and corrective recovery across human and robotic task sequences.

![](images/302d91af34dd5050298bb1eb60937e7979f1847db1366098d0f3046195d683e4.webp)  
Fig. 8: Closed-loop navigation with Hy-Embodied-VLM-1.0 A3B. R2R-CE and MP3D ObjectNav trajectories illustrate how the policy maps successive observations and navigation states to action sequences, replanning decisions, subgoals, and termination predictions.

### 5.4 Vision-Language Navigation

We deploy Hy-Embodied-VLM-1.0 A3B as the decision-making core of two closed-loop navigation agents to evaluate persistent embodied behavior. In both settings, the model operates within a recurrent loop of perception and action: each environment transition updates the observation history and navigation state on which subsequent decisions are conditioned. R2R-CE (Anderson et al., 2018; Krantz et al., 2020) evaluates language-conditioned trajectory execution, whereas zero-shot Object Goal Navigation on Matterport3D (MP3D) (Chang et al., 2017) evaluates category-conditioned exploration without route-level guidance. Together, they provide a system-level evaluation of agentic, long-horizon decision-making under two complementary goal specifications. Representative closed-loop rollouts of the resulting navigation agents are illustrated in Figure 8.

#### 5.4.1 Instruction-Following Navigation on R2R-CE

Agent Formulation and Evaluation. R2R-CE instantiates Room-to-Room navigation in continuous Matterport3D environments using Habitat (Savva et al., 2019). We evaluate on the standard val-unseen split, whose environments are disjoint from training. At each decision step, the policy conditions on the route instruction and accumulated egocentric RGB history. Using role-specific prompts with shared model parameters, the policy performs both action prediction and termination assessment. The model outputs either stop or a finite sequence of low-level navigation actions. Following execution, the newly acquired observation is appended to the history before the policy is queried again. This receding-horizon protocol evaluates instruction grounding, temporal state tracking, corrective decision-making, and terminal-state recognition over extended trajectories. We report Success Rate (SR), Oracle Success (OS), Success weighted by Path Length (SPL), and Navigation Error (NE) under the standard 3 m success criterion.

Results. As shown in Table 4a, Hy-Embodied-VLM-1.0 A3B achieves the best SR (57.9%), SPL (54.2%), and NE (4.5 m), while ranking second in OS (66.4%). Compared with the strongest baseline for each metric, it improves SR and SPL by 0.4 and 2.1 percentage points, respectively, and reduces NE by 0.3 m. Although Qwen-VLA-Instruct obtains a higher OS, Hy-Embodied-VLM-1.0 A3B achieves higher SR with lower NE, a pattern consistent with

Table 4: Closed-loop navigation results. Subtable (a) reports map-free, RGB-only R2R-CE val-unseen. Subtable (b) reports zero-shot MP3D Object Goal Navigation with RGB-D input and identical geometric processing and spatial-memory modules across models. SR, OS, and SPL are percentages and NE is in meters. \_\_\_\_ and \_\_\_\_ denote the best and second-best results, respectively.

(a) R2R-CE val-unseen (RGB-only, map-free).

<table><tr><td>Model</td><td>SR ↑</td><td>OS ↑</td><td>SPL ↑</td><td>NE ↓</td></tr><tr><td>Uni-NaVid (2024)</td><td>47.0</td><td>53.3</td><td>42.7</td><td>5.5</td></tr><tr><td>InternVLA-N1 (2025)</td><td>55.4</td><td>60.6</td><td>52.1</td><td>4.8</td></tr><tr><td>Vesta (2026)</td><td>55.5</td><td>61.4</td><td>50.8</td><td>5.1</td></tr><tr><td>Qwen-VLA-Base (2026)</td><td>53.8</td><td>61.7</td><td>49.4</td><td>5.2</td></tr><tr><td>Qwen-VLA-Instruct (2026)</td><td>57.5</td><td>69.0</td><td>51.2</td><td>5.1</td></tr><tr><td>Hy-Embodied-VLM-1.0 A3B</td><td>57.9</td><td>66.4</td><td>54.2</td><td>4.5</td></tr></table>

(b) MP3D Object Goal Navigation (RGB-D, zero-shot).

<table><tr><td>Model</td><td>SR ↑</td><td>SPL ↑</td></tr><tr><td>Qwen3.5-35B-A3B (2026a)</td><td>35.8</td><td>9.7</td></tr><tr><td>Qwen3.6-35B-A3B (2026b)</td><td>36.1</td><td>9.8</td></tr><tr><td>Hy-Embodied-VLM-1.0 A3B</td><td>38.3</td><td>11.2</td></tr></table>

more reliable terminal-state estimation once the trajectory approaches the destination. Its leading SPL additionally demonstrates higher success-weighted path efficiency during closed-loop execution.

#### 5.4.2 Zero-Shot Object-Goal Navigation on MP3D

Evaluation Protocol. Object Goal Navigation removes route-level guidance: given only a target category and RGB-D observations, the policy must locate a corresponding instance in an unseen environment and terminate within its success region. The navigation framework derives traversability candidates from depth and maintains an explicit spatial representation across successive observations. Within this framework, Hy-Embodied-VLM-1.0 A3B performs direction scoring, subgoal selection, target grounding, and action selection. Following each environment transition, the estimated pose and newly acquired observation update the spatial state before the next policy query. All models are evaluated with identical geometric processing and spatial-memory modules, and no model receives ObjectNav-specific parameter adaptation. This controlled protocol evaluates model-level differences in semantic exploration and sequential decision-making. We report SR and SPL.

Results. As shown in Table 4b, Hy-Embodied-VLM-1.0 A3B achieves an SR of 38.3% and an SPL of 11.2%. It outperforms the stronger Qwen3.6-35B-A3B baseline by 2.2 percentage points in SR and 1.4 points in SPL. Because Object Goal Navigation requires route construction through exploration rather than execution of a provided route description, these gains provide complementary evidence for category-conditioned planning, persistent search, and efficient termination.

Qualitative Agent Rollouts. The complete trajectories in Figs. B18 and B19 complement the aggregate metrics by visualizing the evolution of observations and decisions over an episode. They illustrate instruction following and semantic exploration as temporally extended closed-loop processes rather than isolated action predictions.

## 6 Conclusion

In this report, we introduce Hy-Embodied-VLM-1.0, an efficient embodied foundation model for physical-world understanding, reasoning, and decision-making. We develop an action-centric capability taxonomy spanning action-relevant state understanding, action-transition reasoning, and sequential and adaptive reasoning, and use it to guide data construction, training, and evaluation. Built on the Hy3-A3B backbone and Hy-ViT2 vision encoder, the model activates only approximately 3B parameters per token while maintaining strong embodied capabilities. Across 38 benchmarks, Hy-Embodied-VLM-1.0 achieves the best overall performance among models of comparable scale and improves the average score of Hy-Embodied-0.5 MoT-2B by 8.4%. It also demonstrates strong performance on vision-language navigation tasks requiring multi-step interaction and long-horizon reasoning. We hope that Hy-Embodied-VLM-1.0 provides an efficient and practical foundation for future physical-world agents capable of understanding states, reasoning about actions and transitions, and adapting over time.

## References

N. Agarwal, A. Ali, J. Allen, M. Antolini, A. Aubame, A. Azzolini, J. Bai, M. Bala, Y. Balaji, J. Bapst, et al. Cosmos 3: Omnimodal world models for physical ai. arXiv preprint arXiv:2606.02800, 2026.

P. Anderson, Q. Wu, D. Teney, J. Bruce, M. Johnson, N. Sünderhauf, I. Reid, S. Gould, and A. Van Den Hengel. Vision-and-language navigation: Interpreting visually-grounded navigation instructions in real environments. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 3674–3683, 2018.

Anthropic. Claude 4 system card: Claude opus 4 and claude sonnet 4. Technical report, Anthropic, May 2025. URL https://www.anthropic.com.

A. Azzolini, J. Bai, H. Brandon, J. Cao, P. Chattopadhyay, H. Chen, J. Chu, Y. Cui, J. Diamond, Y. Ding, et al. Cosmos-reason1: From physical common sense to embodied reasoning. arXiv preprint arXiv:2503.15558, 2025.

J. Bai, S. Bai, S. Yang, et al. Qwen-vl: A frontier large vision-language model with versatile abilities. arXiv preprint arXiv:2308.12966, 2023.

J. Bjorck, Z. Li, Y. Man, J. Wang, A.-C. Cheng, S. Liu, S. Wang, Z. Yu, A. Badki, S. Birchfield, et al. Vesta: A generalist embodied reasoning model. arXiv preprint arXiv:2606.20905, 2026.

Q. Bu, J. Cai, L. Chen, X. Cui, Y. Ding, S. Feng, X. He, X. Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. In 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE, 2025.

H. Caesar, V. Bankiti, A. H. Lang, S. Vora, V. E. Liong, Q. Xu, A. Krishnan, Y. Pan, G. Baldan, and O. Beijbom. nuscenes: A multimodal dataset for autonomous driving. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 11621–11631, 2020.

A. Chang, A. Dai, T. Funkhouser, M. Halber, M. Niessner, M. Savva, S. Song, A. Zeng, and Y. Zhang. Matterport3d: Learning from rgb-d data in indoor environments. 2017.

Y.-W. Chao, Y. Liu, X. Liu, H. Zeng, and J. Deng. Learning to detect human-object interactions. In 2018 ieee winter conference on applications of computer vision (wacv), pages 381–389. IEEE, 2018.

L. Cheng, J. Duan, Y. R. Wang, H. Fang, B. Li, Y. Huang, E. Wang, A. Eftekhar, J. Lee, W. Yuan, et al. Pointarena: Probing multimodal grounding through language-guided pointing. arXiv preprint arXiv:2505.09990, 2025.

DeepSeek-AI, A. Liu, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024. URL https://arxiv.org/abs/2412.19437.

DeepSeek-AI, D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. Nature, 645:633–638, 2025. https://doi.org/10.1038/s41586-025-09422-z.

M. Dehghani, B. Mustafa, J. Djolonga, J. Heek, M. Minderer, M. Caron, A. Steiner, J. Puigcerver, R. Geirhos, I. Alabdulmohsin, A. Oliver, P. Padlewski, A. Gritsenko, M. Lučić, and N. Houlsby. Patch n' pack: Navit, a vision transformer for any aspect ratio and resolution. arXiv, 2023. https://doi.org/10.48550/arxiv.2307.06304.

M. Deitke, C. Clark, S. Lee, R. Tripathi, Y. Yang, J. S. Park, M. Salehi, N. Muennighoff, K. Lo, L. Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art vision-language models. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 91–104, 2025.

A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv, 2020. https://doi.org/10.48550/arxiv.2010.11929.

M. Du, B. Wu, Z. Li, X.-J. Huang, and Z. Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), pages 346–355, 2024.

G. J. Faure, M.-H. Chen, J.-F. Yeh, H.-T. Su, and W. H. Hsu. Finebench: Benchmarking and enhancing vision-language models for fine-grained human activity understanding. arXiv preprint arXiv:2605.19846, 2026.

X. Fu, Y. Hu, B. Li, Y. Feng, H. Wang, X. Lin, D. Roth, N. A. Smith, W.-C. Ma, and R. Krishna. Blink: Multimodal large language models can see but not perceive. In European Conference on Computer Vision, pages 148–166. Springer, 2024.

Google. A new era of intelligence with gemini 3, 2025. URL https://blog.google/products-and-platforms/products/gemini/gemini-3.

K. Grauman, A. Westbury, E. Byrne, Z. Chavis, A. Furnari, R. Girdhar, et al. Ego4d: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.

C. Gu, C. Sun, D. A. Ross, C. Vondrick, C. Pantofaru, Y. Li, S. Vijayanarasimhan, G. Toderici, S. Ricco, R. Sukthankar, et al. Ava: A video dataset of spatio-temporally localized atomic visual actions. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 6047–6056, 2018.

Hunyuan Vision Team, P. Lyu, X. Wan, G. Li, S. Peng, W. Wang, L. Wu, H. Shen, Y. Zhou, C. Tang, et al. Hunyuanocr technical report. arXiv preprint arXiv:2511.19575, 2025.

Y. Ji, H. Tan, J. Shi, X. Hao, Y. Zhang, H. Zhang, P. Wang, M. Zhao, Y. Mu, P. An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1724–1734, 2025.

B. Jia, T. Lei, S.-C. Zhu, and S. Huang. In Advances in Neural Information Processing Systems, 2022.

J. Krantz, E. Wijmans, A. Majumdar, D. Batra, and S. Lee. Beyond the nav-graph: Vision-and-language navigation in continuous environments. In European Conference on Computer Vision, pages 104–120. Springer, 2020.

Q. Lei, B. Wang, and R. T. Tan. Crosshoi-bench: A unified benchmark for hoi evaluation across vision-language models and hoi-specific methods. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 38520–38531, 2026.

D. Li, H. Li, Z. Wang, Y. Yan, H. Zhang, S. Chen, G. Hou, Š. Jiang, W. Zhang, Y. Shen, et al. Viewspatial-bench: Evaluating multi-perspective spatial localization in vision-language models. arXiv preprint arXiv:2505.21500, 2025.

Y. Li, J. Cheng, S. Jia, H. Kuang, S. Jiao, Q. Hou, and M.-M. Cheng. Tempsamp-r1: Effective temporal sampling with reinforcement fine-tuning for video llms. Advances in Neural Information Processing Systems, 38:40692–40716, 2026.

K. Q. Lin, J. Wang, M. Soldan, M. Wray, R. Yan, E. Z. XU, D. Gao, R.-C. Tu, W. Zhao, W. Kong, C. Cai, W. HongFa, D. Damen, B. Ghanem, W. Liu, and M. Z. Shou. Egocentric video-language pretraining. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, Advances in Neural Information Processing Systems, volume 35, pages 7575–7586. Curran Associates, Inc., 2022. URL https://proceedings.neurips.cc/paper\_files/paper/2022/file/31fb284a0aaaaad837d2930a610cd5e50-Paper-Conference.pdf.

H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. In Proceedings of the Neural Information Processing Systems (NeurIPS), 2023.

Y. Lu, Y. Fan, B. Deng, F. Liu, Y. Li, and S. Wang. Vl-grasp: a 6-dof interactive grasp policy for language-oriented objects in cluttered indoor scenes. In 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 976–983. IEEE, 2023.

Z. Lu, M. Gao, Q. Xie, W. Zhong, H. Cui, H. Cao, Z. Song, Y. Yang, C. Luo, B. Liu, and Y. Li. Token predictors are not planners: Building physically grounded causal reasoners, 2026. URL https://arxiv.org/abs/2606.01810.

Y. Luo, C.-K. Fan, M. Dong, J. Shi, M. Zhao, B.-W. Zhang, C. Chi, J. Liu, G. Dai, R. Zhang, et al. Robobench: A comprehensive evaluation benchmark for multimodal large language models as embodied brain. arXiv preprint arXiv:2510.17801, 2025.

W. Ma, H. Chen, G. Zhang, Y.-C. Chou, J. Chen, C. de Melo, and A. Yuille. 3dsrbench: A comprehensive 3d spatial reasoning benchmark. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 6924–6934, 2025.

A. Majumdar, A. Ajay, X. Zhang, P. Putta, S. Yenamandra, M. Henaff, S. Silwal, P. McVay, O. Maksymets, S. Arnaud, K. Yadav, Q. Li, B. Newman, M. Sharma, V. Berges, S. Zhang, P. Agrawal, Y. Bisk, D. Batra, M. Kalakrishnan, F. Meier, C. Paxton, S. Sax, and A. Rajeswaran. OpenEQA: Embodied Question Answering in the Era of Foundation Models. In CVPR, 2024.

OpenAI. Gpt-5 technical report. Technical report, OpenAI, August 2025. URL https://openai.com.

J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein. Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology, pages 1–22. ACM, 2023.

L. Qiu, Y. Chen, Y. Ge, Y. Ge, Y. Shan, and X. Liu. Egoplan-bench2: A benchmark for multimodal large language model planning in real-world scenarios. arXiv preprint arXiv:2412.04447, 2024.

Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026a. URL https://qwen.ai/blog?id=qwen3.5.

Qwen Team. Qwen3.6-35B-A3B: Agentic coding power, now open to all, April 2026b. URL https://qwen.ai/blog?id=qwen3.6-35b-a3b.

A. Ray, J. Duan, R. Tan, D. Bashkirova, R. Hendrix, K. Ehsani, A. Kembhavi, B. A. Plummer, R. Krishna, K.-H. Zeng, et al. Sat: Spatial aptitude training for multimodal language models. arXiv preprint arXiv:2412.07755, 3, 2024.

S. Ross, G. Gordon, and D. Bagnell. A reduction of imitation learning and structured prediction to no-regret online learning. In Proceedings of the fourteenth international conference on artificial intelligence and statistics, pages 627–635. JMLR Workshop and Conference Proceedings, 2011.

M. Savva, A. Kadian, O. Maksymets, Y. Zhao, E. Wijmans, B. Jain, J. Straub, J. Liu, V. Koltun, J. Malik, et al. Habitat: A platform for embodied ai research. In Proceedings of the IEEE/CVF international conference on computer vision, pages 9339–9347, 2019.

J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.

P. Sermanet, T. Ding, J. Zhao, F. Xia, D. Dwibedi, K. Gopalakrishnan, C. Chan, G. Dulac-Arnold, S. Maddineni, N. J. Joshi, et al. Robovqa: Multimodal long-horizon reasoning for robotics. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 645–652. IEEE, 2024.

Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. Li, Y. Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv, 2017. https://doi.org/10.48550/arxiv.1701.06538.

C. H. Song, V. Blukis, J. Tremblay, S. Tyree, Y. Su, and S. Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 15768–15780, 2025.

Y. Tang, L. Zhang, S. Zhang, Y. Zhao, and X. Hao. Roboafford: A dataset and benchmark for enhancing object and spatial affordance learning in robot manipulation. In Proceedings of the 33rd ACM International Conference on Multimedia, pages 12706–12713, 2025.

G. R. Team, S. Abeyruwan, J. Ainslie, J.-B. Alayrac, M. G. Arenas, T. Armstrong, A. Balakrishna, R. Baruch, M. Bauza, M. Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv preprint arXiv:2503.20020, 2025.

H. Team, X. Yu, Z. Liu, Z. Wang, H. Zhang, Y. Rao, F. Liu, Y. Zhang, R. Zhao, O. Wang, et al. Hy-embodied-0.5: Embodied foundation models for real-world agents. arXiv preprint arXiv:2604.07430, 2026.

S. Tong, E. Brown, P. Wu, S. Woo, M. Middepogu, S. C. Akula, J. Yang, S. Yang, A. Iyer, X. Pan, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. Advances in Neural Information Processing Systems, 37:87310–87356, 2024.

M. Tschannen, A. Gritsenko, X. Wang, M. F. Naeem, I. Alabdulmohsin, N. Parthasarathy, T. Evans, L. Beyer, Y. Xia, B. Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025.

Q. Wang, M. Li, J. Guan, J. Ye, S. Xie, Y. Liu, J. Chen, Z. Liang, J. Zhang, X. Hu, et al. Qwen-vla: Unifying vision-language-action modeling across tasks, environments, and robot embodiments. arXiv preprint arXiv:2605.30280, 2026.

W. Wang, R. Tan, P. Zhu, J. Yang, Z. Yang, L. Wang, A. Kolobov, J. Gao, and B. Gong. Site: towards spatial intelligence thorough evaluation. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 9058–9069, 2025.

M. Wei, C. Wan, J. Peng, X. Yu, Y. Yang, D. Feng, W. Cai, C. Zhu, T. Wang, J. Pang, et al. Ground slow, move fast: A dual-system foundation model for generalizable vision-and-language navigation. 2025.

B. Wilson, W. Qi, T. Agarwal, J. Lambert, J. Singh, S. Khandelwal, B. Pan, R. Kumar, A. Hartnett, J. K. Pontes, et al. Argoverse 2: Next generation datasets for self-driving perception and forecasting. arXiv preprint arXiv:2301.00493, 2023.

T. Xie, D. Zhang, J. Chen, X. Li, S. Zhao, R. Cao, T. J. Hua, Z. Cheng, D. Shin, F. Lei, Y. Liu, Y. Xu, S. Zhou, S. Savarese, C. Xiong, V. Zhong, and T. Yu. OSWorld: Benchmarking multimodal agents for open-ended tasks in real computer environments. In Advances in Neural Information Processing Systems, volume 37, 2024.

C. Xu, Y. Chen, H. Wang, S.-C. Zhu, Y. Zhu, and S. Huang. Partafford: Part-level affordance discovery from 3d objects. arXiv preprint arXiv:2202.13519, 2022.

H. Xue, Y. Ge, Y. Zeng, Z. Li, M.-Y. Liu, Y. Chen, and J. Fan. Point-it-out: Benchmarking embodied reasoning for vision language models in multi-stage visual grounding. arXiv preprint arXiv:2509.25794, 2025.

J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In Advances in Neural Information Processing Systems, volume 37, 2024a.

J. Yang, S. Yang, A. W. Gupta, R. Han, L. Fei-Fei, and S. Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 10632–10643, 2025a.

L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao. Depth anything v2. Advances in Neural Information Processing Systems, 37:21875–21911, 2024b.

S. Yang, R. Xu, Y. Xie, S. Yang, M. Li, J. Lin, C. Zhu, X. Chen, H. Duan, X. Yue, et al. Mmsibench: A benchmark for multi-image spatial intelligence. arXiv preprint arXiv:2505.23764, 2025b.

Z. Ye, W. Lu, M. Ye, T. Lin, S. Yang, J. Yan, and B. Zhao. Robofac: A comprehensive framework for robotic failure analysis and correction. arXiv preprint arXiv:2505.12224, 2025.

C.-H. Yeh, C. Wang, S. Tong, T.-Y. Cheng, R. Wang, T. Chu, Y. Zhai, Y. Chen, S. Gao, and Y. Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 12000–12008, 2026.

C. Yeshwanth, Y.-C. Liu, M. Nießner, and A. Dai. Scannet++: A high-fidelity dataset of 3d indoor scenes. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 12–22, 2023.

B. Yin, Q. Wang, P. Zhang, J. Zhang, K. Wang, Z. Wang, J. Zhang, K. Chandrasegaran, H. Liu, R. Krishna, et al. Spatial mental modeling from limited views. In Structural Priors for Vision Workshop at ICCV'25, 2025.

S. Yu, Y. Chen, H. Ju, L. Jia, F. Zhang, S. Huang, Y. Wu, R. Cui, B. Ran, Z. Zhang, et al. How far are vlms from visual spatial intelligence? a benchmark-driven perspective. arXiv preprint arXiv:2509.18905, 2025.

X. Yu, Z. Liu, Z. Yang, Y. Dong, S. Qian, J. Lu, H. Hu, and Y. Rao. Viq: Text-aligned visual quantized representations at any resolution. arXiv preprint arXiv:2606.27313, 2026.

W. Yuan, J. Duan, V. Blukis, W. Pumacay, R. Krishna, A. Murali, A. Mousavian, and D. Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. arXiv preprint arXiv:2406.10721, 2024.

Y. Yuan, H. Cui, Y. Chen, Z. Dong, F. Ni, L. Kou, J. Liu, P. Li, Y. Zheng, and J. Hao. From seeing to doing: Bridging reasoning and decision for robotic manipulation. arXiv preprint arXiv:2505.08548, 2025.

Y. Yuan, Y. Huang, X. Yao, Y. Li, S. Zhang, L. Han, P. Li, J. Sun, W. Jia, Z. Zhang, et al. Embodied-r1. 5: Evolving physical intelligence via embodied foundation models. arXiv preprint arXiv:2606.11324, 2026.

A. R. Zamir, A. Sax, W. Shen, L. J. Guibas, J. Malik, and S. Savarese. Taskonomy: Disentangling task transfer learning. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 3712–3722, 2018.

J. Zhang, K. Wang, S. Wang, M. Li, H. Liu, S. Wei, Z. Wang, Z. Zhang, and H. Wang. Uni-navid: A video-based vision-language-action model for unifying embodied navigation tasks. 2024.

S. Zhang, Z. Xu, P. Liu, X. Yu, Y. Li, Q. Gao, Z. Fei, Z. Yin, Z. Wu, Y.-G. Jiang, et al. Vlabench: A large-scale benchmark for language-conditioned robotics manipulation with long-horizon reasoning tasks. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 11142–11152, 2025.

R. Zhao, B. Li, Z. Liu, Y. Liang, J. Ye, F. Liu, D. Wu, Z. Wang, X. Yu, Y. Rao, et al. Gem: Generative supervision helps embodied intelligence. arXiv preprint arXiv:2605.28548, 2026.

D. Zheng, S. Huang, Y. Li, and L. Wang. Efficient-vln: A training-efficient vision-language navigation model. arXiv preprint arXiv:2512.10310, 2025.

E. Zhou, J. An, C. Chi, Y. Han, S. Rong, C. Zhang, P. Wang, Z. Wang, T. Huang, L. Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. arXiv preprint arXiv:2506.04308, 2025.

## A Contributors

\- Project Supervisors: Han Hu, Zhengyou Zhang

• Project Leader: Yongming Rao

\- Core Contributors: Ziyi Wang, Xumin Yu, Yonggen Ling

\- Contributors: Yunheng Li, Oran Wang, Mingqi Gao, Yuchen Zhou, Yves Liang, Zuyan Liu, Yani Zhang, Rui Huang, Xiaoran Xu, Bowen Yuan, Yifu Yuan, Xu Tan, He Zhang, Yufei Huang, Shenghao Zhang, Hongsheng Wu

## B Visualizations

Physical Perception.

![](images/6afb0a29eabc644d043c3195af1f3c86807e368ec3153fdb9b7f15fbf92edbf0.webp)  
Fig.B1: Examples of physical perception.

Spatial Understanding Case 1.  
![](images/96403cf6b91ae27305c8c99d3e3376f106b5095977b714c47121c776c3ad0f25.webp)  
Fig.B2: Example of spatial understanding, case 1.

Spatial Understanding Case 2.  
![](images/625d541e263e1d60be198ef2b654b24b4f1774e293df7e23dc3543906cae384a.webp)  
Fig.B3: Example of spatial understanding, case 2.

Robotics-Centric Understanding Case 1.  
![](images/48039d3f77ed27d70e4eaa99d46f074806b4476b70781d38ef0ae734d1821aef.webp)  
Fig.B4: Example of robotics-centric understanding, case 1.

Robotics-Centric Understanding Case 2.  
![](images/10a569331f62fa03f2726018326434a158c56c7de55cd06ab9bf959d88183964.webp)  
Fig.B5: Example of robotics-centric understanding, case 2.

Interactive Understanding Case 1.  
![](images/da7c6777ec47f3df547e7dbc668dd09a673de7f4af7089c61c8b8f99fba0c977.webp)  
Fig.B6: Example of interactive understanding, case 1.

Interactive Understanding Case 2.  
![](images/0cbc10e5e524d7dc4da0a1df54ec45c48ecd6cbd1467a4c992fbebc8e281d43a.webp)

![](images/f0a050555b6b7b14cb9f86df6f8e2a32ce56dcde0888150ddbb77ea1a10f3012.webp)  
Fig.B7: Example of interactive understanding, case 2.

Action Decision and Grounding Case 1.  
![](images/d9986b6cf0cd9a08fab09c754e5542bb5ac52bd88f3a1c7fb4ee412a7d8e46b8.webp)  
Fig.B8: Example of action decision and grounding, case 1.

Action Decision and Grounding Case 2.  
![](images/77fe64f8fc4568ee72951dc73fa4936762b3a38d5cbfa55985b8b76fa5ac5b28.webp)  
Fig.B9: Example of action decision and grounding, case 2.

Physical Feasibility and Local Effects Case 1.

![](images/59f1deb430756be95acd26818605165b87b91b20940bb55fe9b1be003a8be600.webp)  
Fig.B10: Example of physical feasibility and local effects, case 1.

Physical Feasibility and Local Effects Case 2.

![](images/776889a70484c91fbe2382fb5c5cf399a335ecd05691c4d2f64e3563602bdba2.webp)  
Fig.B11: Example of physical feasibility and local effects, case 2.

Long-Horizon Planning and Composition Case 1.

![](images/3d22fd6bf0034793ee8c9a2908e7b45a6c45fd74a98ebb1fbbc899851b10459e.webp)  
Instructions: Select the best answer to the following multiple-choice question based on the video. Respond with only the letter (A, B, C, or D) of the correct option.

Qustions: Considering the progress shown in the video and my current observation in the last frame, what action should I take next in order to prepare bread? Options: A. turn off sink tap B. pick plates C. adjust plates D. rotate frying pan.

Thinking Process: The user wants to know the next action to prepare bread, based on the video frames. Looking at the sequence: 1. The person is mixing some sort of dough or grounded material in a bowl. [...]Wait, let me look closely at the last few frames. Frames 19-21: The person is washing something under the tap. [...]In the last frame, the water is running, and their hands are under the water. What is the next logical step after washing? To turn off the tap. Let's check the options: A. turn off sink tap B. pick plates C. adjust plates D. rotate frying pan The person just washed their hands or something. Usually, after washing, you turn off the water. [...]So the next action would be to turn off the sink tap. Let's review the frames again. [...]Frame 25: Hands washing. Next step: turn off the water. Option A is "turn off sink tap". Matches perfectly.

Response: A

Fig.B12: Example of long-horizon planning and composition, case 1.

## Long-Horizon Planning and Composition Case 2.

![](images/614b450fd80e786aeb2ad95dc952d20618431590ecee4459b6fbeec919fdd5ac.webp)  
Instructions: You are a robot beginning at the door and facing the toilet. You want to navigate to the bathtub. You will perform the following actions (Note: for each [please fill in], choose either 'turn back,' 'turn left,' or 'turn right.'): 1. Go forward until the toilet 2. [please fill in] 3. Go forward until the bathtub. You have reached the final destination. A. Turn Back B. Turn Left C. Turn Right Select from these choices.  
Fig.B13: Example of long-horizon planning and composition, case 2.

Progress-Aware Sequential Reasoning Case 1.

![](images/a52221c5991f6e1d33e1509e146485bbd75d011363410d28b5b116dcf1b43a29.webp)

Thinking Process: The user wants to identify the next immediate action for the robot arm to complete the task of moving the pot on top of the napkin. [...]. That usually means a viewpoint from the robot's head or wrist. This looks like a fixed view of the workspace, but maybe it's from the robot's perspective). Actually, the view is fixed, showing the robot arm manipulating the objects. [...]. grasp -> lift -> move -> place. Currently grasping. Next is moving. [...] so A is done. Thus, B is the most plausible next action.

Fig.B14: Example of progress-aware sequential reasoning, case 1.

Progress-Aware Sequential Reasoning Case 2.

![](images/3aa86e1ed4a6c4f77bca3b6bf115ec65f425ef016e7757c0cf892ecc2249f753.webp)  
Fig.B15: Example of progress-aware sequential reasoning, case 2.

Reflection, Repair, and Recovery Case 1.

![](images/c19fe34f76959d5a18d681d1fdb4a56e37fa0e20de70fc55aa44f3c282e616a5.webp)  
Question: The robotic arm failed to complete the task, can you locate the specific subtask in which the error occurred? A. Reach for the cylinder on the table. B. Pull the cube back. C. Push the orange to the box. D. Put the USB flash drive in the safe. E. Put the green apple in the cup. Please answer with the letter of your choice.

Thinking Process: The user wants to identify the failed subtask in the sequence of images. The images show a robotic arm with a gripper. There's a blue cylinder on the grey mat. There's a white block with three holes. The task seems to be picking up the blue cylinder and putting it into one of the holes. Let's analyze the images: Image 1: Gripper is above the blue cylinder.[...] Option A mentions "cylinder". The object is a blue cylinder. Perhaps the task was simply to reach for it, and it failed? No, it reached for it successfully. Wait, look at the options again. Could the object be considered a cylinder? Yes. Is it possible the task was "Put the cylinder in the hole" and the options are from different tasks? Usually, in these multiple-choice questions for robotic failure, the options are different stages or different tasks[...] A. Reach for the cylinder on the table. -> The object is a blue cylinder. B, C, D, E are completely unrelated (cube, orange, USB, apple) to the visual scene (cylinder, white board with holes). Therefore, the most logical choice is A, identifying the failure related to the cylinder task. [...]I will choose A.

Response: A

Fig.B16: Example of reflection, repair, and recovery, case 1.

Reflection, Repair, and Recovery Case 2.

![](images/0ace3c6320343cb589e0bcbcfd4d2605776d79411c6bc542445c660d0cee2b7e.webp)  
Question: The robotic arm failed to complete the task, can you describe in detail the cause of the failure in the video?  
Fig.B17: Example of reflection, repair, and recovery, case 2.

## Vision-Language Navigation Case 1.

Vision-Language Navigation Case 1

![](images/2e630f40df5b084219839d0a633ef89e65f1e35324c51ec1d82ab2ad5335be94.webp)

![](images/1fbed602176757d1c67e24ccf16296e96022702e42e989158f524501efa4efbd.webp)

![](images/c0c85504e8c2f66b413138b18d190d4ed2f4661b54a4d03efae3ccfa94dd9ab8.webp)

![](images/db624e7be434b769b6acbe658a3161196b7befcf1ec6ec11e91991a653c58725.webp)

![](images/c03e19e47e25a5404a66e63b54213237a1ba39f2bf9e0fbedd8d856c7e5875c8.webp)

![](images/e9dfe6528a77335aa7d0eb046addf6ee6cced9f49fa9bec9d1d00366d12cfdf4.webp)

![](images/3c4c50a9490854142b9c6150215d5077f91825753725021e47b693dd639f25aa.webp)

![](images/4e03bc40b1e1bcac329f11d17a6a303caf1d74625487e692b327637e8f4193ed.webp)

![](images/d71db55561585f07b74ee00fc6d80ff866149445847c29bc426e2c8c8c6c35a0.webp)

![](images/5318b710b8da5b65da77e6f2e4965f922c59f817ee8e81312cd3be4944c10538.webp)

![](images/93e411014855038b29bb57b7d55a6f57ce497ddc964d66585b0128d6f66c9ff4.webp)

![](images/6f466c557ddce1494698f5bfa214b2e263c6ee704473ce29563c30728b36a15f.webp)

![](images/07c6c188976b516b71a6a85dd504ccb7e6f09a1e327c813f18ecd8e9c4119e12.webp)

![](images/392c0a76575ca2d1dd2f98d1da23ab95838e08a09db87a17cecace8b8ac9b23a.webp)

![](images/f63c904720c04431c18e7c66c9e5c45e8213abb0fb3a8378a7a6897219ee8ae1.webp)  
Fig.B18: Successful R2R-CE val-unseen episode.

![](images/2bf6f8e7a5f187cd3bd57a2947b12b260087bf9fcc416c692ecfb7193ce3324b.webp)

## Object-Goal Navigation Case 1.

Object-Goal Navigation Case 1

![](images/79fe016ee5d59deef2655ab6713257de67c1e8e795139eb491ff96321957ef47.webp)

![](images/71a778572a34e68b287f2b0e7b514f2f669b95f1dc1a10d331edf6827ce132a8.webp)

![](images/2e5876053f079d77c7328b523c9ea7aaad4ec371eb718630971919296d7fd072.webp)

![](images/436f30547cde48ca0b6ebb2b232961b0fd96bd0031780112aaa7f1858291c761.webp)

![](images/4851ea07354391a828f2083dfffa704de81cd7649554eb1ab82e5c495d3b2c03.webp)

![](images/1cddec6a0cfc8601b889bcf42e10ad7f71113c0e5360ab26767dc0afa6fff48b.webp)

![](images/60d596cf3841a61cb9f15a9bfb6b7377ee322e15b59ec0eecbc684d5cd325744.webp)

![](images/18b272ac5eed1a0ec317382f4be215ab91373eb0b75dd5692b36500cf2183aad.webp)

![](images/a5b9f22f30f1254ec62fc47da143f7d677241cbdea975ef7710782fd17f054ef.webp)

![](images/7a49394cb32c5d73907c77463fd8ab055bba8bb774bbbd3542c9ed238b7a6df4.webp)

![](images/778f9f78bcd921b5756564adf10c64eda1855ec17232db9ba1c4aa1b3d7bb1bf.webp)

![](images/d01dc068c6345bf3a7672045cfe188118c123da61a7055b1b2519cedf30fd2ed.webp)

![](images/e9502f749dd2e35ffcb4f1a28accde48017f867a60f724caba66276b544ee551.webp)

![](images/924d092ed3c65f3e6d21d19e6b824d7a3b9c14792db4bc207e87a8526c132ad0.webp)

Fig.B19: Successful zero-shot MP3D ObjectNav episode (target: sofa).  
![](images/76a78d41590d825ece750d2d024389a144843d36837dc7862215d18b2a1b757c.webp)

![](images/749431d0e1ecbea7651b01787dac0a56ab661d9aeffee8bf31c3a657ca81b0d8.webp)
