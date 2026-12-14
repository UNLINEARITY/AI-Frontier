---
id: tencent:hy-embodied-vlm-1-0
title: Hy-Embodied-VLM-1.0: Efficient Physical-World Agents
source_url: https://arxiv.org/abs/2607.12894v1
source_sha256: d39c3dee5a4bd9126b7b65dee63a09d2ea8268c7e000c48f50f41de11496ab68
arxiv_id: 2607.12894
arxiv_version: v1
arxiv_eprint_sha256: 862aa1b4344a102a50e55156a056d8df49ba0ff4609f304b80a15cd971568952
arxiv_main_tex: main.tex
---
# Hy-Embodied-VLM-1.0: Efficient Physical-World Agents

**Tencent Robotics X**      **Hy Vision Team**      **Futian Laboratory**

Building capable embodied agents requires not only multimodal perception and understanding, but also agentic capabilities for reasoning about actions, adapting to evolving situations, and interacting with the physical world. In this report, we introduce Hy-Embodied-VLM-1.0, an efficient and powerful embodied foundation model specifically designed for embodied agents operating in the physical world. To cultivate such capabilities from the pre-training stage onward, we define an action-centric capability taxonomy comprising three progressive dimensions: Action-Relevant State Understanding, Action–Transition Reasoning, and Sequential and Adaptive Reasoning. Guided by this taxonomy, we develop a systematic data pipeline and curate data mixtures spanning both pre-training and post-training. To deliver strong physical-world understanding and interaction capabilities while supporting latency-sensitive deployment, we build our model on the Hy3-A3B language backbone and the Hy-ViT2 vision encoder. Its efficient Mixture-of-Experts architecture combines strong model capacity with high inference efficiency. We evaluate Hy-Embodied-VLM-1.0 on a comprehensive suite of 38 benchmarks covering embodied perception, physical-world understanding, and embodied reasoning. The model achieves the best performance among similarly sized models on 19 of the 38 benchmarks and substantially outperforms strong competitors, including Qwen3.6-A3B and Cosmos 3. Compared with the previous-generation Hy-Embodied-0.5 MoT-2B, Hy-Embodied-VLM-1.0 improves average performance by 8.4%. Despite activating only 3B parameters, it achieves performance close to that of the previous-generation model with 32B activated parameters. Beyond static benchmark evaluation, Hy-Embodied-VLM-1.0 also demonstrates strong performance on embodied agentic tasks requiring multi-turn interaction and long-horizon reasoning.

**Github:** [`github.com/Tencent-Hunyuan/HY-Embodied`](https://github.com/Tencent-Hunyuan/HY-Embodied)\
**Model:** [`huggingface.co/tencent/Hy-Embodied-VLM-1.0`](https://huggingface.co/tencent/Hy-Embodied-VLM-1.0)

![](images/a92334494bcea14efd4074a3db248fa56382cfaa0d94b499fbc66d8bdc5c91e2.webp)

Figure 1: **Performance Comparison.** Hy-Embodied-VLM-1.0 consistently outperforms strong VLM baselines of comparable scale across the three capability levels of our embodied intelligence taxonomy, achieving the best overall performance across all 38 benchmarks.

# 1 Introduction

Agents operating in the digital world have made remarkable progress in recent years \[20, 37, 3, 12, 38, 62, 59\], exhibiting increasingly strong capabilities for multi-step interaction, tool use, and long-horizon reasoning. These advances have enabled agents to autonomously pursue complex goals through iterative perception, reasoning, and action. Extending such agentic capabilities to the physical world, however, requires more than fundamental multimodal perception, understanding, and reasoning \[31, 5\]. Models need to reason about and execute actions, understand how the environment evolves in response to their actions, and continuously adapt their behavior to changing physical conditions. Developing these capabilities remains a significant challenge. To address these challenges and build generalizable, high-performing agents for the physical world, we develop an action-centric capability taxonomy consisting of three progressive levels. **Action-Relevant State Understanding** focuses on accurately and robustly understanding the states of the agent and its environment, including fundamental physical properties, three-dimensional spatial structures, and embodiment-related attributes. **Action–Transition Reasoning** focuses on understanding actions and agent–environment interactions, planning basic actions, and reasoning about their consequences and the underlying physical principles. **Sequential and Adaptive Reasoning** further extends these capabilities to complex, long-horizon action sequences, requiring models to reason over past actions and future goals and to perform reflection, repair, and recovery during complex interactions.

In this report, we introduce Hy-Embodied-VLM-1.0, an efficient and powerful embodied foundation model specifically designed for embodied agents operating in the physical world. Hy-Embodied-VLM-1.0 continues the central vision of the Hy-Embodied series: transferring the broad intelligence developed in the digital world to agents that perceive, reason, and act in the physical world. Following the Vision-Language Model paradigm \[31\], we leverage the extensive knowledge and reasoning capabilities of language models, retain strong multimodal perception and understanding, and extend these capabilities toward action-centric reasoning and interaction in physical environments. As a substantial upgrade over Hy-Embodied-0.5, Hy-Embodied-VLM-1.0 introduces major improvements in both data and model design. On the data side, our action-centric capability taxonomy guides the construction of a systematic data pipeline and carefully designed mixtures across pre-training and post-training. On the model side, we integrate the Hy3-A3B language backbone with the Hy-ViT2 vision encoder \[23, 71\] and adopt an efficient Mixture-of-Experts \[48\] architecture, enabling strong physical-world understanding and interaction capabilities while maintaining high inference efficiency for latency-sensitive deployment.

Evaluation continues to play a central role in the development of Hy-Embodied-VLM-1.0. To more comprehensively assess the capabilities required by physical-world agents, we substantially expand our evaluation suite to 38 benchmarks. These benchmarks span three progressive capability levels, ranging from fine-grained multimodal and environmental perception, through action and interaction understanding, to complex agentic tasks requiring sequential decision-making and long-horizon reasoning. We compare Hy-Embodied-VLM-1.0 with three recent state-of-the-art models of comparable scale: Qwen3.6-A3B \[41\], NVIDIA Cosmos 3-8B \[1\], and Embodied-R1.5-8B \[74\]. Among the compared models, Hy-Embodied-VLM-1.0 ranks first on 19 of the 38 benchmarks and second on another 11. It also achieves the highest average performance across all three capability categories, outperforming the strongest competing model, Qwen3.6-A3B, by 4.4% on average. Compared with the previous-generation Hy-Embodied-0.5 MoT-2B, our model improves average performance by 8.4%. Moreover, with only 3B activated parameters—approximately one-tenth of those used by the previous-generation A32B model—it achieves nearly comparable overall performance. These results demonstrate that Hy-Embodied-VLM-1.0 delivers substantial gains in both capability and computational efficiency. We further assess the model on vision-and-language navigation tasks that place greater demands on systematic interaction and long-horizon decision-making. On the R2R-CE benchmark \[2, 26\], our model achieves state-of-the-art performance among methods in the RGB-only setting. It also exhibits strong zero-shot navigation capabilities on the Matterport3D Object Goal Navigation task \[9\], demonstrating its ability to transfer physical-world understanding and agentic reasoning to challenging interactive environments.

# 2 Data and Taxonomy

## 2.1 Taxonomy

Embodied foundation models are expected to operate in physical environments where perception, reasoning, and decision-making are tightly coupled. Unlike general-purpose VLMs, which primarily answer visual questions or describe image content, embodied models must understand the physical world in an action-relevant manner. This requires recognizing entities and their properties, reasoning about spatial and robotic constraints, understanding interactions and potential state changes, and supporting temporally extended decision-making under goals and feedback. To systematically characterize these requirements, we introduce a capability taxonomy for Hy-Embodied-VLM-1.0.

![](images/ed46a50e36e6a7709b3281293dbe34317047cd5c98f317a3cf95218c7528b04e.webp)

Figure 2: **Capability Taxonomy of Hy-Embodied-VLM-1.0.** We organize embodied intelligence into a three-level hierarchy that progresses from action-relevant state understanding, to action-transition reasoning, and finally to sequential and adaptive reasoning. The first level builds an actionable representation of the current physical scene; the second level grounds immediate actions and reasons about the local transitions they induce; and the third level composes and revises decisions over time through planning, navigation, reflection, and recovery. This taxonomy guides our data construction and benchmark evaluation, linking perception, action, and feedback into a unified capability progression.

As illustrated in Figure 2, the taxonomy organizes embodied capabilities into three conceptual levels: *Action-Relevant State Understanding*, *Action-Transition Reasoning*, and *Sequential and Adaptive Reasoning*. These levels describe a broad progression of capabilities, from understanding the current physical state, through reasoning about actions and local state transitions, to planning, navigation, and recovery over extended horizons. Rather than prescribing a fixed inference procedure, the taxonomy serves as a unified framework that connects capability formulation with targeted data construction and benchmark evaluation, ensuring consistency across model development and empirical assessment.

**Action-Relevant State Understanding.** The first level focuses on understanding the current physical scene in an action-relevant manner. For embodied agents, perception is not limited to object recognition or image captioning; it should provide useful information for downstream interaction, such as objects, parts, attributes, states, geometry, robot-centric cues, affordances, and task-relevant conditions. We decompose this level into three complementary capabilities: physical and semantic perception, spatial reasoning, and robotics-centric understanding.

*Physical and Semantic Perception* provides the basic visual grounding needed for embodied reasoning. It includes object and part recognition, counting and pointing, attribute and state understanding, as well as depth and metric estimation. These capabilities allow the model to identify what is present in the scene and describe the physical or semantic properties that may affect later decisions.

*Spatial Reasoning* extends visual perception to the geometric structure of the environment. It covers 3D geometry and relations, metric distance and orientation, perspective taking, pose reasoning, multi-view correspondence, spatial memory, free-space and placement reasoning, and scene reconstruction. These abilities help the model understand where entities are located, how they are organized, and how spatial structure changes or remains consistent across viewpoints and observations.

*Robotics-Centric Understanding* further connects scene understanding to robot operation. It emphasizes the robot’s embodiment and viewpoint, task-relevant objects, functional parts, affordances, manipulation regions, and feasible placement regions. This capability is important because an embodied model must not only understand the scene as an observer, but also identify which objects, regions, and constraints are relevant for a robot to act.

Together, these capabilities characterize the model’s ability to form action-relevant scene understanding. They provide the foundation for downstream embodied reasoning by grounding objects, geometry, robotic context, affordances, and physical constraints in the current environment.

**Action-Transition Reasoning.** The second level focuses on reasoning about actions, interactions, and the local changes associated with them. While state understanding describes what is currently true in the environment, embodied decision-making also requires the model to understand what can be done, where an action should be applied, and how the scene may change after an action or interaction. We organize this level into interaction understanding, action decision and grounding, and physical feasibility with local effects.

*Interaction Understanding* captures the ability to recognize and interpret interactions among humans, robots, and objects. It includes identifying participants and targets, understanding interaction semantics, and localizing interactions over time. This capability is especially important for embodied scenarios where the model must reason about ongoing human-object, robot-object, or human-robot activities rather than isolated static objects.

*Action Decision and Grounding* concerns immediate action-oriented reasoning. Given a scene and a task context, the model should be able to identify plausible next actions or skills, ground them to target objects or functional parts, predict action points, generate trajectories or visual traces, and support task-conditioned grounding for manipulation or navigation. This capability connects scene understanding with concrete embodied decisions.

*Physical Feasibility and Local Effects* emphasizes whether an action is physically meaningful under the current conditions and what local consequences it may induce. It includes reasoning about spatial preconditions, physical executability, action mechanisms, postconditions, and immediate state changes. For example, an embodied model should be able to reason about whether an object can be grasped, where the action should be applied, and what visible or functional change may follow.

Overall, Action-Transition Reasoning captures the model’s ability to connect the current scene with possible actions and their local consequences. It bridges static understanding and temporally extended behavior by emphasizing interaction, grounding, feasibility, and short-range physical change.

**Sequential and Adaptive Reasoning.** The third level focuses on embodied reasoning over time. Many real-world tasks cannot be solved through a single observation or a single local action: they require maintaining history, following language goals, composing multiple steps, monitoring progress, and adapting when execution deviates from expectation. We therefore define Sequential and Adaptive Reasoning to cover long-horizon composition and planning, vision-language navigation, and reflection-based repair and recovery.

*Long-Horizon Composition and Planning* requires the model to organize multiple actions or subgoals into a coherent temporal structure. It includes goal decomposition, causal action ordering, progress-aware continuation, and multi-step skill composition. Rather than only selecting a locally plausible next action, this capability emphasizes whether the model can reason about how a sequence of decisions contributes to a longer-term objective.

*Vision-Language Navigation* represents a class of temporally extended embodied tasks where the model must follow language goals through continuous visual observations. It involves language goal following, spatial memory, egomotion and history, viewpoint and map reasoning, multi-step navigation, and wrong-turn recovery. This capability highlights the need to combine instruction grounding, spatial reasoning, and sequential decision-making under partial and changing observations.

*Reflection, Repair, and Recovery* focuses on adaptation when execution or planning does not proceed as intended. It includes failure detection and diagnosis, causal analysis, counterfactual reasoning, plan repair, recovery, replanning, and continuation. Such capabilities are essential for robust embodied behavior, since real-world environments are uncertain and physical execution often introduces unexpected outcomes.

Together, these capabilities characterize the model’s ability to reason over history, goals, and feedback in temporally extended tasks. They move beyond local action reasoning toward planning, navigation, progress tracking, and recovery, enabling a broader form of embodied intelligence that can adapt over time.

In summary, the proposed taxonomy frames embodied intelligence as a hierarchy of capabilities from action-relevant state understanding, to action-transition reasoning, and finally to sequential and adaptive reasoning. This capability hierarchy provides a top-down design principle for Hy-Embodied-VLM-1.0: it guides how we organize training data, how we select and group evaluation benchmarks, and how we analyze the strengths and limitations of the resulting model across different forms of physical-world reasoning.

## 2.2 Data

### 2.2.1 Pre-training Data

Hy-Embodied-VLM-1.0 inherits the pre-training data mixture from Hy-Embodied-0.5 \[52\] without additional modification. This pre-training corpus provides a broad foundation for physical-world understanding, covering visual perception, spatial reasoning, embodied-centric supervision, and general vision-language understanding. Specifically, it includes large-scale data for object grounding, detection, depth estimation, segmentation, pointing and counting, spatial correspondence, geometry, affordance, trajectory understanding, and planning-oriented reasoning. We keep this stage unchanged because it already establishes the low-level visual grounding and general embodied understanding required by our capability taxonomy. Therefore, the main data evolution of Hy-Embodied-VLM-1.0 is introduced in the subsequent supervised fine-tuning and reinforcement learning stages, where we further specialize the model toward action-transition reasoning and sequential adaptive reasoning.

### 2.2.2 Supervised Fine-tuning Data

The supervised fine-tuning stage further specializes Hy-Embodied-VLM-1.0 toward the capability hierarchy introduced above. We inherit the high-quality SFT data mixture from Hy-Embodied-0.5, which already covers embodied perception, spatial understanding, grounding, affordance, trajectory, and planning-oriented reasoning \[52\]. On top of this foundation, we introduce additional capability-oriented data to better cover the three levels of our taxonomy: action-relevant state understanding, action-transition reasoning, and sequential and adaptive reasoning. As illustrated in Figure 3, the SFT mixture expands state-level supervision with depth reasoning and task-conditioned grounding, transition-level supervision with social interaction, trajectory reasoning, and physical-causal reasoning, and sequential-level supervision with failure-aware reasoning and vision-language navigation. We also adapt selected embodied manipulation data from Embodied-R1.5 \[74\], while reorganizing them according to our capability taxonomy rather than treating them as a separate data source. All added data are constructed to strengthen general embodied capabilities, rather than to target any individual benchmark.

**Depth Reasoning.** To improve metric depth understanding and geometry-aware reasoning across indoor and outdoor scenes, we construct supervision from Argoverse 2 \[58\], Matterport3D \[9\], nuScenes \[8\], ScanNet++ \[68\], and Taskonomy \[75\]. For aligned RGB–D data, we obtain metric depth directly from valid depth pixels. For driving data, we transform calibrated LiDAR points into the camera frame, project them onto the image plane, filter invalid projections, and randomly retain up to 100 candidates per image. We normalize the reference focal length to 1,000 pixels through isotropic resizing, updating the intrinsics and point coordinates accordingly, and rectify images when required by their calibration. Each target is sampled at least 60 pixels from the image boundary and indicated by a red arrow ending at a solid green anchor, providing localized metric-depth supervision. Based on these geometrically grounded annotations, we further synthesize chain-of-thought (CoT) examples that require combining multiple depth cues through intermediate reasoning steps. For evaluation, we curate Depth-InHouse benchmark, an in-house 4,677-question multiple-choice benchmark for depth-dependent real-world spatial understanding, including counterintuitive cases designed to distinguish genuine depth reasoning from shortcuts based on 2D appearance.

**Task-conditioned Grounding and Affordance Localization.** To strengthen action-relevant state understanding and action grounding in manipulation scenarios, we incorporate data that requires the model to localize task-relevant objects, functional parts, feasible interaction regions, and target placement regions under natural-language instructions. Unlike generic referring expression grounding, these samples emphasize whether the grounded region is meaningful for a potential robot action. For example, the model may need to identify a graspable part, a pullable surface, a suction point, or a placement region that satisfies the task context and physical constraints. This type of data supports both robotics-centric state understanding and action-transition reasoning, since the model must connect visual entities with their functional roles in embodied tasks.

![](images/1807082d48e826cc41a4df888e92df2da2b8461b0e1fd1073199185956e5224f.webp)

Figure 3: **Data Distribution for Supervised Fine-tuning and Reinforcement Learning.** We organize the post-training data of Hy-Embodied-VLM-1.0 according to the proposed capability taxonomy, covering state understanding, transition reasoning, and sequential reasoning. The SFT data expands the inherited Hy-Embodied-0.5 mixture with additional capability-oriented supervision for depth reasoning, task-conditioned grounding, social interaction, trajectory reasoning, physical-causal reasoning, failure-aware reasoning, and vision-language navigation. The RL mixture focuses on verifiable embodied reasoning tasks, providing reward-driven supervision across state reasoning, grounding, interaction, planning, reflection, and navigation-related capabilities.

**Social Interaction.** To enhance interaction understanding, we introduce data that requires the model to recognize participants, targets, interaction semantics, and temporally localized social or human-object activities. The corpus integrates three complementary data sources. The primary source comprises egocentric videos of human-human social interactions, collected from public web videos and our in-house recordings. For these videos, we manually annotate the social cues of the person currently interacting with the ego wearer, covering interactant identification, gaze and head-direction estimation, pointing gesture and target recognition, body pose and orientation understanding, and emotion recognition. These annotations are provided in two complementary supervision formats: structured JSON predictions and targeted question-answering pairs, which together form the core of the dataset. To broaden the coverage of social interactions, we further incorporate publicly available data sampled from AVA v2.2 \[22\] and HICO-DET \[10\], constructing question-answering pairs that cover human-centric motion, social behaviors, object manipulation, and human-object interactions. These samples require the model to reason over temporal context, localize relevant humans and objects when necessary, and identify the corresponding interaction patterns. In our implementation, all coordinates are normalized to integers ranging from 0 to 1000 and represented in a fixed output format.

**Object-centric and Robot-centric Trajectory Supervision.** To enhance action-transition reasoning, we introduce trajectory-oriented supervision that teaches the model how objects, robot end-effectors, or human-operated objects move during manipulation. These data present a visual observation together with a task or motion description, and supervise the model with ordered point sequences representing object motion, end-effector motion, or human-demonstrated manipulation traces. Compared with static point grounding, trajectory supervision exposes the model to the spatial structure of action execution, helping it reason about direction, continuity, intermediate waypoints, and local state changes caused by manipulation. These data mainly strengthen action decision and grounding, physical transition understanding, and the connection between local actions and their expected visual evolution.

**Causal Reasoning.** To strengthen physically grounded causal reasoning, we construct supervision from egocentric and robotic manipulation videos \[21, 30, 46, 7\], building on prior work on causal task understanding and procedure planning \[25, 39, 4, 33, 78\]. For each video, we first identify the overall task goal and decompose the procedure into ordered steps with explicit preconditions, effects, and inter-step dependencies. Each step is then temporally grounded to a visually supported interval, while ambiguous or unsupported steps are removed. Within each retained interval, we track the agent, objects, and state change, using keyframes to anchor the transition. Complex actions are decomposed into timestamped atomic interactions. These structured annotations are paired with task-appropriate visual evidence and converted into question-answering samples covering action executability, effect prediction, step composition, and causal robustness. Reasoning traces are generated under physical constraints, and all samples are filtered for visual grounding and logical consistency.

**Failure-aware Robotic Reasoning.** To strengthen reflection, repair, and recovery, we include failure-aware robotic reasoning data from robot execution videos, perturbed task plans, and failure cases. These samples ask the model to judge execution status, verify whether a subtask plan is reasonable, identify erroneous actions or stages, and provide recovery-oriented suggestions when appropriate. Such supervision encourages the model to reason about execution progress, causal failure patterns, and corrective behavior from visual and textual context. This data is especially relevant to sequential and adaptive reasoning, where the model must go beyond recognizing the current scene and instead reason about whether the task is proceeding as intended and how it may be repaired after deviation.

**Vision-Language Navigation.** We construct a two-stage vision-language navigation (VLN) dataset to enhance instruction following, spatial memory, and closed-loop decision-making in indoor environments. Trajectories are collected in Habitat \[44\] on the R2R-CE `train` split \[2, 26\] using only egocentric RGB observations. In the first stage, a shortest-path oracle policy generates expert demonstrations by executing low-level actions along geodesic shortest paths. At each visited state, the language instruction and a temporally sampled observation history are paired with a target action chunk containing four future oracle actions from the discrete action space {`forward`, `left`, `right`, `stop`}. As expert demonstrations provide limited coverage of the state distribution induced by the learned policy, the second stage applies Dataset Aggregation (DAgger) \[43\] using the first-stage policy. Following Efficient-VLN \[79\], the behavior policy selects the oracle policy with probability $\beta_t=1-\alpha^{t/T}$ and the learned policy otherwise, where $t$ denotes the current step, $T$ denotes the ground-truth path length in steps, and $\alpha=0.5$. This schedule progressively shifts execution from learned-policy exploration to oracle guidance, exposing the model to error-induced states while constraining rollout length. For every visited state, the corresponding oracle action chunk is retained as the supervision target irrespective of the policy used for execution, providing correction signals for direction-selection errors, premature or missed termination, and accumulated trajectory deviations. After collection, we remove malformed and post-termination samples, truncate repetitive action sequences, and rebalance turning and stopping examples to improve goal-state recognition and termination prediction.

### 2.2.3 Reinforcement Learning Data

The reinforcement learning stage further improves Hy-Embodied-VLM-1.0 on verifiable embodied reasoning tasks. Compared with supervised fine-tuning, which provides broad capability coverage through high-quality demonstrations, the RL stage emphasizes tasks whose outputs can be automatically parsed and evaluated with reliable rule-based rewards. As illustrated in Figure 3, our RL data follows the same capability-oriented organization as the SFT mixture, covering state reasoning, transition reasoning, pointing and grounding, planning, reflection, and navigation-related capabilities. The training mixture contains both our existing embodied RL data and selected additional data adapted from Embodied-R1.5 \[74\], which are reorganized according to our taxonomy to strengthen spatial reasoning, object-centric motion understanding, point localization, and 3D trajectory reasoning. All RL samples are constructed around general embodied capabilities rather than individual benchmarks.

**Spatial and Metric State Reasoning.** To strengthen action-relevant state understanding, we include multi-frame spatial reasoning data that requires the model to estimate physical quantities and reason about spatial relations in indoor environments. These tasks cover object size estimation, object counting, absolute distance estimation between objects, room size estimation, and navigation-oriented spatial relation reasoning. The inputs are represented as multiple visual observations from the same environment, encouraging the model to integrate information across views and build a more stable understanding of scale, distance, layout, and orientation. Such data provides reward-driven supervision for metric physical reasoning and spatially grounded scene understanding.

**Pointing, Grounding, and Affordance Prediction.** To improve robotics-centric grounding and action-oriented localization, we include tasks that require the model to output structured coordinates or regions, such as points, bounding boxes, and missing-object locations. These samples train the model to identify robot-relevant regions, affordance areas, contact points, placement positions, and geometrically implied target locations under task or scene constraints. Compared with open-ended language supervision, these tasks provide more direct learning signals for embodied grounding because the predicted spatial outputs can be evaluated against ground-truth coordinates or regions. They mainly strengthen the connection between visual-language understanding and actionable spatial representations.

**Object-centric and Robot-centric Trajectory Reasoning.** To enhance action-transition reasoning, we include trajectory prediction data that requires the model to output ordered point sequences describing object motion, robot end-effector motion, or articulated-part movement. The 2D trajectory data encourages the model to reason about how manipulated objects or robot embodiments move in the image plane, while the 3D trace data further requires depth-aware trajectory prediction for articulated objects such as doors and handles. These samples expose the model to the spatial continuity of action execution and the local changes induced by manipulation. They provide structured supervision for reasoning about action direction, motion topology, intermediate waypoints, and visual consequences of embodied actions.

**Sequential Process and Navigation Reasoning.** To improve sequential and adaptive reasoning, we include tasks involving process ordering, navigation direction prediction, and history-conditioned spatial decisions. These samples require the model to reason beyond a single static observation by comparing multiple frames, identifying plausible temporal order, or deciding how an embodied agent should move relative to a target. Although these tasks do not define a complete closed-loop system, they provide verifiable signals for temporal organization, navigation-oriented reasoning, and progress-aware embodied understanding.

# 3 Model Architecture

We build our vision-language model upon the Hy-series by adopting the A3B large language model as the language backbone. The backbone follows a Mixture-of-Experts (MoE) architecture \[48\] with approximately 30B total parameters, while only around 3B parameters are activated for each token during inference. Following the standard vision-language architecture \[31\], a dedicated vision encoder is coupled with the language model through a lightweight connector. This modular design allows the vision encoder to specialize in visual perception while the language model focuses on reasoning and text generation. Instead of introducing complex architectural modifications, we adopt well-established components to ensure stable training and practical deployment.

A key objective of our design is to achieve a favorable balance between model capability and inference efficiency. Previous studies and empirical experience consistently demonstrate that scaling language models leads to stronger reasoning ability, richer expression, and better instruction following. However, many existing large language models employ dense architectures in which all model parameters participate in every forward pass, resulting in substantial computational cost during inference. To address this issue, A3B adopts a MoE architecture that dynamically routes each token to a small subset of specialized experts. Consequently, only 3B parameters are activated during inference, enabling the model to retain the representational capacity of a much larger model while maintaining computational cost comparable to that of a significantly smaller one. This property makes the model particularly suitable for large-scale deployment.

On the vision side, we employ a native-resolution Vision Transformer (ViT) \[16, 14, 54\] as the visual encoder, following the design philosophy of the Hy-ViT series \[23, 71\]. Unlike conventional vision encoders that require every image to be resized to a fixed resolution, the deployed Hy-ViT2 encoder accepts images with arbitrary resolutions and aspect ratios. This capability preserves fine-grained visual information and reduces the distortion caused by image resizing. The extracted visual features are projected into the representation space of the language model through the connector and are processed jointly with the textual context within a unified sequence. We further introduce several multimodal adaptations to improve the modeling of visual inputs while preserving the overall simplicity and effectiveness of the architecture.

# 4 Training

The training of Hy-Embodied-VLM-1.0 is organized around a single goal: to cultivate *embodied agentic reasoning*, so that the model does not merely produce embodied answers but reasons about states, actions, transitions, and long-horizon decisions in the sense of the capability taxonomy. Building on a pre-trained VLM, we inject physical-world competence through embodied pre-training and supervised fine-tuning, and then develop reasoning through a self-evolving post-training loop that couples reinforcement learning with rejection-sampling fine-tuning. All stages share the Hy3-A3B Mixture-of-Experts backbone and the Hy-ViT2 vision encoder, activating roughly $3$B parameters per token. Figure 4 illustrates the overall training path: reinforcement learning first elicits a strong reasoner $\theta_{\mathrm{rl}}$ from the supervised checkpoint $\theta_{\mathrm{sft}}$, whose rollouts are rejection-sampled and folded back to re-train a fresh model $\theta_{\mathrm{cons}}$ from the pre-trained checkpoint $\theta_{\mathrm{pt}}$, which a final reward-specialized RL stage then turns into the deployed agent $\theta_{\mathrm{final}}$.

![](images/5f8d158ed4c43be7580897e588165743c7a033d177f005442811c1c33dfbc60b.webp)

Figure 4: Training pipeline of Hy-Embodied-VLM-1.0. Supervised fine-tuning and RL turn <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>θ</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">t</mi></mrow></msub><annotation encoding="application/x-tex">\theta_{\mathrm{pt}}</annotation></semantics></math> into a reasoner <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>θ</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">\theta_{\mathrm{rl}}</annotation></semantics></math>, whose rollouts are used to re-train a fresh model <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>θ</mi><mrow><mi mathvariant="normal">c</mi><mi mathvariant="normal">o</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">s</mi></mrow></msub><annotation encoding="application/x-tex">\theta_{\mathrm{cons}}</annotation></semantics></math> from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>θ</mi><mrow><mi mathvariant="normal">p</mi><mi mathvariant="normal">t</mi></mrow></msub><annotation encoding="application/x-tex">\theta_{\mathrm{pt}}</annotation></semantics></math> by rejection-sampling fine-tuning; a final reward-specialized RL stage yields the deployed model <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>θ</mi><mrow><mi mathvariant="normal">f</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">l</mi></mrow></msub><annotation encoding="application/x-tex">\theta_{\mathrm{final}}</annotation></semantics></math>.

## 4.1 Pre-Training

Hy-Embodied-VLM-1.0 is initialized from a pre-trained VLM with robust general vision-language alignment, which lets us reuse broad multimodal knowledge and devote the pre-training budget to the physical-world competencies that general VLMs typically lack. On this initialization we perform embodied continued pre-training over a large multimodal corpus that couples low-level visual perception (2D/3D grounding, detection, depth estimation, segmentation, pointing, and counting) with spatial correspondence, geometry, affordance, and trajectory and planning-oriented supervision. Optimized with the standard autoregressive objective, this stage establishes the fine-grained visual grounding and general embodied understanding required by the lowest level of our taxonomy, and yields the foundational checkpoint $\theta_{\mathrm{pt}}$ that anchors all subsequent post-training.

## 4.2 Mid-Training & SFT

Between pre-training and the post-training loop, we run a mid-training and supervised fine-tuning stage that turns the perceptually grounded backbone into a broadly capable instruction follower covering the full capability taxonomy, while lightly introducing an explicit reasoning mode. We treat this as a single continuous process over a curated mixture rather than two sharply delimited phases, gradually shifting from broad capability coverage toward more targeted, higher-quality supervision as training proceeds.

Concretely, the mixture combines a large amount of general embodied supervision with a small, carefully curated set of high-quality *thinking* traces. The general supervision is spread across all three taxonomy levels of Section 2 so that no capability is starved, ranging from physical and semantic perception, depth and metric estimation, and spatial and robotics-centric grounding at the state level, through interaction understanding, action grounding, and physical feasibility at the transition level, to long-horizon planning, failure-aware reflection, and vision-language navigation at the sequential level. This breadth gives the model near-complete coverage of the embodied skills we target and teaches it the output interfaces required for downstream reward-driven training. On top of it we mix in the thinking traces, i.e., long chain-of-thought demonstrations that externalize intermediate reasoning before committing to an answer. These traces are produced by a human–model collaborative pipeline and individually verified for reasoning quality, logical correctness, and answer consistency. This thinking set is kept intentionally small, on the order of a few tens of thousands of examples: its purpose is not to teach reasoning content but to *activate* a reliable thinking format and provide a cold start for RL, while the depth and breadth of embodied reasoning are cultivated by the self-evolving RL/RFT loop that follows. The resulting checkpoint $\theta_{\mathrm{sft}}$ is thus a broadly competent policy carrying a lightly seeded reasoning behavior.

## 4.3 Reinforcement Learning

Reinforcement learning is the engine of embodied agentic reasoning in our pipeline, and we apply it at two points: an *elicitation* stage that turns the shallowly seeded SFT policy into a genuine reasoner (Section 4.3.3), and a *specialization* stage that, after reasoning has been consolidated by RFT, sharpens precision by training reward-specialized policies that are then fused into the deployed model (Section 4.3.4). Both stages share the same optimizer, reward family, and normalization scheme, which we describe first. Embodied targets are highly heterogeneous. They span geometric grounding, trajectory prediction, discrete decisions, continuous metric estimation, and open-ended reasoning, so the central technical challenge is to provide a low-noise and comparable learning signal across all of them.

### 4.3.1 Policy Optimization with GRPO

We optimize the policy with GRPO\[47\], which avoids a separately learned value network by estimating advantages from a group of sampled responses. For each multimodal input $x=(I,Q)$, we draw a group of $G$ responses $\{y_1,\dots,y_G\}$ from the behavior policy $\pi_{\theta_{\mathrm{old}}}$ and score each with the task-aware reward described below, yielding $\mathbf{r}=\{r_1,\dots,r_G\}$. The policy is updated with a token-level clipped surrogate objective: $$\begin{equation}

\mathcal{L}_{\mathrm{RL}}(x)
= -\frac{1}{\sum_{i=1}^{G}|y_i|}
\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}
\min\!\Big(
\rho_{i,t}\,\hat{A}_i,\;
\mathrm{clip}\big(\rho_{i,t},\,1-\epsilon_{\mathrm{low}},\,1+\epsilon_{\mathrm{high}}\big)\hat{A}_i
\Big),
\end{equation}$$ where the per-token importance ratio is $$\begin{equation}

\rho_{i,t}
= \frac{\pi_{\theta}(y_{i,t}\mid x, y_{i,<t})}
       {\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x, y_{i,<t})} .
\end{equation}$$ The advantage $\hat{A}_i$ is shared across all tokens of rollout $y_i$. In its standard form, GRPO computes a group-relative advantage by normalizing rewards within the sampled group, $$\begin{equation}

\hat{A}_i^{\mathrm{group}}
= \frac{r_i - \mu(\mathbf{r})}{\sigma(\mathbf{r}) + \epsilon},
\qquad
\mu(\mathbf{r})=\tfrac{1}{G}\textstyle\sum_{j} r_j,\;\;
\sigma(\mathbf{r})=\sqrt{\tfrac{1}{G}\textstyle\sum_{j}\big(r_j-\mu(\mathbf{r})\big)^2}.
\end{equation}$$ We use a group size of $G=16$ and an essentially on-policy update scheme in which the PPO mini-batch size matches the rollout batch size \[45\]. We further adopt asymmetric clipping with an effective importance-ratio range of $[0.8,1.35]$, which we find more stable than symmetric clipping for long-chain multimodal RL, and we mask groups with zero reward variance ($\sigma(\mathbf{r})=0$) since they carry no relative learning signal.

Because our task mixture is highly heterogeneous, the per-group standard deviation in Eq. (3) leaves reward scales incomparable across tasks. Building on prior work on stabilizing GRPO \[74, 29\], we therefore keep the within-group mean but normalize by the reward standard deviation over the whole batch $\mathcal{B}$, $$\begin{equation}

\hat{A}_i = \frac{r_i - \mu_{\mathrm{group}}}{\sigma_{\mathcal{B}} + \epsilon},
\end{equation}$$ which unifies gradient magnitudes across capabilities. Both RL stages below use $\hat{A}_i$ of Eq. (4) in the objective of Eq. (1).

### 4.3.2 Task-Aware Embodied Rewards

A single uniform reward is inadequate for embodied outputs. We therefore assign each sample a reward function according to the structure of its target, so that partial spatial or temporal correctness is distinguished from complete failure whenever this is meaningful: $$\begin{equation}

r = R_{\tau}(y, y^{\star}) \in [0,1],
\end{equation}$$ where $\tau$ is the task type, $y$ the model response, and $y^{\star}$ the reference. Our principle is to use deterministic, structure-aware rewards whenever the target admits reliable parsing, and to fall back to an LLM judge only when necessary.

#### Geometric grounding.

For tasks with explicit geometric structure we use dense overlap- or distance-based rewards rather than exact match. A single bounding box is scored by Intersection-over-Union, $R = \mathrm{IoU}(b,b^{\star})$. For multi-object detection we first solve a Hungarian assignment between predicted and reference boxes on their center distances, yielding a matched set $\mathcal{M}$, and then penalize count mismatch, $$\begin{equation}

R = \Bigg(\frac{1}{|\mathcal{M}|}\sum_{(i,j)\in\mathcal{M}}\mathrm{IoU}(b_i,b_j^{\star})\Bigg)
    \cdot \frac{\min(n_{\mathrm{pred}}, n_{\mathrm{ref}})}{\max(n_{\mathrm{pred}}, n_{\mathrm{ref}})} .
\end{equation}$$ For pointing, a single predicted point $p$ is scored by a sharpened normalized distance, $$\begin{equation}

R = \max\!\Big(0,\; 1 - \frac{\lVert p - p^{\star}\rVert_2}{\delta}\Big),
\qquad \delta = 200,
\end{equation}$$ while multi-point localization (e.g., segmentation-style contact regions) uses a Chamfer-based reward on image coordinates normalized to $[0,1]$, $$\begin{equation}

R = \exp\!\Big(-\frac{d_{\mathrm{CD}}(P, P^{\star})}{\tau_c}\Big),
\qquad
d_{\mathrm{CD}}(P,P^{\star}) = \frac{1}{|P|}\sum_{p\in P}\min_{q\in P^{\star}}\lVert p - q\rVert_2
+ \frac{1}{|P^{\star}|}\sum_{q\in P^{\star}}\min_{p\in P}\lVert q - p\rVert_2,
\end{equation}$$ with temperature $\tau_c=0.05$.

#### Trajectories and 3D traces.

For 2D trajectory and path prediction we use a similarity reward based on the (length-normalized) discrete Fréchet distance $d_{F}$, $$\begin{equation}

R = \max\!\big(0,\; 1 - \kappa\, d_{F}(y, y^{\star})\big), \qquad \kappa = 2,
\end{equation}$$ which rewards curves that follow the reference path while penalizing gross deviations. For depth-aware 3D traces we combine a 2D path term with a per-waypoint metric-depth term, $$\begin{equation}

R = 0.7\, R_{\mathrm{traj}} + 0.3\, R_{\mathrm{depth}},
\qquad
R_{\mathrm{depth}} = \frac{1}{N}\sum_{k=1}^{N}
\max\!\Big(0,\; 1 - 2\,\frac{\lvert d_k - d_k^{\star}\rvert}{\lvert d_k^{\star}\rvert + \varepsilon}\Big),
\end{equation}$$ so that trajectory correctness is never masked out by missing or noisy depth predictions.

#### Discrete and constrained outputs.

For outputs with discrete or strongly constrained formats we use lighter-weight exact-match-style rewards. Multiple-choice, binary judgment, and counting use $R = \mathbb{1}[\hat{y} = y^{\star}]$. Sequential-but-discrete targets such as ordering use a partial-credit reward based on the normalized longest common subsequence, $R = \mathrm{LCS}(\hat{y}, y^{\star}) / |y^{\star}|$. Continuous estimation tasks (object size, absolute distance, room size) use a regression reward that decays smoothly with relative error, $$\begin{equation}

R = \max\!\Big(0,\; 1 - 2\,\frac{\lvert p - p^{\star}\rvert}{\lvert p^{\star}\rvert + \varepsilon}\Big),
\end{equation}$$ which provides more informative gradients than hard-threshold accuracy. For direction- and navigation-style spatial-relation questions, we extract the model’s *final committed* direction set $\mathcal{D}$ (ignoring intermediate directions mentioned during reasoning) and score it against the reference set $\mathcal{D}^{\star}$ under a “hit-and-no-contradiction” rule: $R=1$ if $\mathcal{D}\cap\mathcal{D}^{\star}\neq\varnothing$ and $\mathcal{D}$ contains no axis-opposite of any reference direction, and $R=0$ otherwise.

#### Open-ended fallback and masking.

For open-ended embodied reasoning whose correctness cannot be robustly determined by rules, we use an LLM-based judge as a fallback, $$\begin{equation}

r_{\mathrm{free}} = J(q, y, y^{\star}) \in \{0,1\}.
\end{equation}$$ The judge is also used to extract structured answers (choice letters, numbers, directions) when rule-based parsing fails, so that a correct answer is not penalized for formatting alone. When the judge service itself fails to return a verdict, we emit a sentinel reward and *mask* the corresponding sample from the gradient update, ensuring that infrastructure noise is never confused with an incorrect answer. Overall, this design follows one rule—reward structure should match output structure—which we find essential for stabilizing RL across heterogeneous embodied capabilities.

### 4.3.3 Stage I: Reasoning-Elicitation RL

The first RL stage acts directly on the cold-started policy $\theta_{\mathrm{sft}}$, whose reasoning is shallow and inconsistent, and rewards trajectories that arrive at verifiably correct action-relevant conclusions across the taxonomy. The RL data is refreshed adaptively around the current model, retaining samples near the capability frontier and keeping the mix balanced across the taxonomy so that no capability is over-optimized. Because the reward is verifiable and remains dense wherever partial correctness is meaningful, this stage transforms the seeded thinking format into genuine embodied agentic reasoning, producing the policy $\theta_{\mathrm{rl}}$. Rather than training on the RL trajectories directly, which entangle correct and spurious reasoning and reflect a narrow end-of-RL distribution, we use $\theta_{\mathrm{rl}}$ as a *generator* for the rejection-sampling stage of Section 4.4.

### 4.3.4 Stage II: Reward-Specialized RL

The second RL stage is applied *after* reasoning has been scaled and consolidated by RFT, starting from the consolidated checkpoint $\theta_{\mathrm{cons}}$ of Section 4.4. Its purpose is to squeeze out the last increments of precision, and it exploits a structural property of our reward family: the tasks split cleanly into a *continuous-reward* regime and a *discrete-reward* regime, and these two regimes impose conflicting optimization pressures. Continuous rewards, covering pointing, grounding, trajectory, depth, and metric estimation, provide dense, smoothly varying gradients that reward sub-pixel and sub-unit precision and generally favor concise, decisive outputs. Discrete rewards, covering multiple-choice, judgment, ordering, navigation direction, and open-ended reasoning, are sparse and threshold-like, and typically benefit from longer, more exploratory reasoning. Optimizing both with a single policy forces a compromise: the sparse-reward tasks pull the model toward longer chains that slightly blur the fine-grained precision demanded by the dense tasks, and vice versa.

To avoid this interference, we train two specialists from the shared initialization $\theta_{\mathrm{cons}}$ using the same GRPO objective (Eq. 1) and global batch reward normalization (Eq. 4), but on disjoint reward regimes: $\theta_{\mathrm{cont}}$ is optimized on the continuous-reward mixture to maximize geometric and metric precision, and $\theta_{\mathrm{disc}}$ is optimized on the discrete-reward mixture to maximize decision, planning, and reflection accuracy. We then fuse the two sets of parameters into a single model. The fused model $\theta_{\mathrm{final}}$ is the deployed Hy-Embodied-VLM-1.0 A3B: an efficient physical-world agent that unifies precise action-relevant state understanding, grounded action and transition reasoning, and robust sequential and adaptive reasoning within a single $3$B-active-parameter model.

## 4.4 Rejection-Sampling Fine-Tuning

Rejection-sampling fine-tuning bridges the two RL stages: it turns the reasoning *elicited* by Stage-I RL into a large, clean, and broadly-covering corpus, and then *consolidates* it into a fresh model that becomes the initialization for Stage-II RL. Following the self-evolving paradigm of rejection-sampling fine-tuning \[13\], this proceeds in two steps: synthesizing high-quality long-CoT data with the RL policy (Section 4.4.1), and re-training from the clean pre-training checkpoint (Section 4.4.2).

### 4.4.1 Reasoning Data Synthesis via Rejection Sampling

RL sharpens reasoning but is an expensive way to *scale* it. We therefore use the reasoning-elicited policy $\theta_{\mathrm{rl}}$ (Section 4.3.3) as a generator of high-quality long-CoT data. Concretely, we take queries from the large direct-answer pool of Section 4.2 and, for each query, draw a small number of candidate reasoning trajectories under a best-of-$N$ rollout with $N=4$. Each candidate is then filtered along three complementary axes:

1.  **Answer correctness.** The final answer must pass the same verifiable reward $R_{\tau}$ used during RL (Section 4.3.2), i.e., $R_{\tau}(y,y^{\star})\geq
        \eta_{\tau}$ for a task-specific threshold $\eta_{\tau}$.

2.  **Thinking quality.** The reasoning trace is scored by an LLM critic for logical coherence, absence of repetition, and grounding of intermediate steps in the visual input; low-quality or shortcut chains are rejected.

3.  **Self-consistency.** We favor queries whose retained trajectories agree on the final answer across the $N$ samples, using inter-sample agreement as a proxy for the reliability of the reasoning rather than a lucky guess.

Because the source queries are drawn from the taxonomy-balanced direct-answer corpus, the synthesized long-CoT data inherits the same broad capability coverage while upgrading the supervision from a bare answer to a verified reasoning trajectory. After filtering, this step yields approximately $1$M high-quality long-CoT examples, which we denote $\mathcal{D}_{\mathrm{cot}}$.

### 4.4.2 Reasoning Internalization

We then internalize the elicited reasoning into a fresh model. Rather than continuing to fine-tune the RL policy, which would carry over its narrow end-of-RL distribution, we restart from the clean pre-training checkpoint $\theta_{\mathrm{pt}}$ and fine-tune on the synthesized long-CoT data together with the remaining direct-answer data. Learning reasoning and direct-answer behaviors jointly from a clean base lets the model absorb long-horizon agentic reasoning while retaining broad, decisive competence. We run this self-evolving cycle for a single iteration, which we find sufficient to internalize stable embodied reasoning, yielding the checkpoint $\theta_{\mathrm{cons}}$ that initializes the reward-specialized RL of Section 4.3.4.

# 5 Evaluation

We evaluate Hy-Embodied-VLM-1.0 A3B as an *efficient physical-world agent* through both capability-oriented benchmarking and closed-loop deployment. Rather than treating embodied intelligence as a collection of isolated visual question-answering tasks, we organize 38 diagnostic benchmarks around three stages of a perception–action loop: understanding the current physical state, reasoning about actions and their state transitions, and maintaining adaptive behavior over extended horizons. We then examine whether these capabilities can be integrated into persistent agent behavior by deploying the model in two complementary vision-language navigation settings.

**Comparison Protocol.** To disentangle capability improvements from gains obtained simply by increasing model size, our primary ranking on the 38 diagnostic benchmarks compares Hy-Embodied-VLM-1.0 A3B only with models in a comparable active-parameter regime: Hy-Embodied-0.5 MoT-2B \[52\], Qwen3.6-A3B \[41\], Embodied-R1.5 \[74\], and Cosmos3-Nano \[1\]. Specifically, Embodied-R1.5 has 8B parameters, while the VLM component of Cosmos3-Nano is also 8B, placing both within the scale range considered in our comparison. Hy-Embodied-0.5 A30B \[52\] is retained solely as a larger-scale reference and is excluded from the best/second-best ranking and highlighting. To ensure a consistent comparison, we independently evaluate Qwen3.6-A3B, Embodied-R1.5, and Cosmos3-Nano using the same evaluation pipeline; hence, their scores may differ from those reported in the corresponding papers. We also account for differences in the inference modes supported by each model. Embodied-R1.5 is available only in its Instruct configuration and does not provide a separate thinking mode. For Cosmos3-Nano, we observe that enabling thinking leads to substantially degraded performance; we therefore report its non-thinking results. Qwen3.6-A3B and all Hy-Embodied variants, including Hy-Embodied-VLM-1.0 A3B, are evaluated in thinking mode. These configurations are explicitly indicated in the table headers. For each benchmark, we follow its official evaluation protocol, orient the reported metric such that higher is better, and present scores in percentage form. Category averages are computed within each capability category, while the overall average covers all 38 diagnostic benchmarks. The downstream VLN experiments follow task-specific agent formulations, baselines, and metrics, which are described separately in Section 5.4.

**Overall Results.** As summarized in Figure 1, Hy-Embodied-VLM-1.0 A3B achieves the highest average score in all three diagnostic capability categories under the parameter-comparable protocol. Across the 38 benchmarks, it ranks first on 19 and second on 11, placing among the top two on 30 benchmarks. Its overall average reaches 65.6, outperforming Qwen3.6-A3B, the strongest comparable baseline overall, by 4.4 points (65.6 vs. 61.2) and improving over Hy-Embodied-0.5 MoT-2B by 8.4 points (65.6 vs. 57.2). This consistent advantage across state understanding, action–transition reasoning, and adaptive planning shows that the gains cannot be attributed merely to a larger active model. Instead, Hy-Embodied-VLM-1.0 A3B combines broad physical-world competence with a compact active-parameter budget, establishing it as an **efficient physical-world agent** for practical embodied deployment. Complementing these diagnostic results, the closed-loop evaluations in Section 5.4 show that the same compact model attains leading navigation performance under both route-instruction and object-goal specifications, providing system-level evidence that these capabilities transfer to persistent embodied interaction.

To identify where these gains arise and how they translate into agent behavior, we first structure the following three subsections around the perception–action loop that underpins effective physical-world agency. We begin with how the agent constructs an action-relevant representation of its current environment, then study how it converts that representation into grounded actions and predicts their local effects, and finally evaluate how it maintains progress, plans over extended horizons, and recovers from execution failures. Section 5.4 then moves from capability diagnosis to system-level deployment, testing whether the model can integrate perception, action reasoning, and adaptive planning throughout closed-loop navigation.

## 5.1 Action-Relevant State Understanding

max width=

|  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| **Subcategory** | **Benchmark** | Hy-Embodied |  | Qwen3.6 | Embodied-R1.5 | Cosmos3-Nano | Hy-Embodied |
|  |  | 0.5 MoT-2B | $^{\dagger}$ | A3B | 8B | 8B | VLM-1.0 A3B |
|  |  | thinking |  | thinking | Instruct | non-thinking | thinking |
|  |  |  |  |  |  |  |  |
| Perception | BLINK | 82.7 | 87.1 | 87.9 | 77.8 | 82.4 | 87.3 |
|  | CV-Bench | 89.2 | 88.8 | 88.6 | 86.8 | 88.0 | 89.7 |
|  | PixMo-Points | 51.4 | 62.6 | 57.5 | 57.1 | 59.8 | 64.6 |
|  | PointBench | 69.0 | 74.8 | 35.1 | 59.1 | 39.2 | 71.7 |
|  |  |  |  |  |  |  |  |
| Understanding | Depth-InHouse | 45.7 | 57.6 | 63.0 | 52.0 | 47.0 | 67.6 |
|  | 3DSRBench | 57.0 | 56.6 | 49.9 | 42.6 | 31.9 | 52.6 |
|  | All-Angles-Bench | 55.1 | 71.8 | 64.0 | 48.4 | 51.9 | 63.4 |
|  | DA-2K | 92.3 | 90.2 | 81.4 | 80.5 | 82.8 | 83.2 |
|  | ERQA | 54.5 | 62.3 | 57.5 | 37.3 | 45.0 | 60.8 |
|  | EmbSpatial-Bench | 82.8 | 84.1 | 83.2 | 76.0 | 80.0 | 82.7 |
|  | MMSI-Bench | 33.2 | 39.2 | 41.9 | 29.8 | 34.0 | 41.8 |
|  | MindCube | 66.3 | 69.2 | 55.0 | 27.9 | 32.8 | 70.0 |
|  | SAT | 76.7 | 87.3 | 80.7 | 60.7 | 54.0 | 78.0 |
|  | SIBench-mini | 58.2 | 67.3 | 60.9 | 51.9 | 52.5 | 64.5 |
|  | SITE-Bench-Image | 62.7 | 74.7 | 71.7 | 60.3 | 59.6 | 72.3 |
|  | ViewSpatial-Bench | 53.1 | 59.8 | 49.0 | 43.7 | 52.0 | 53.3 |
|  |  |  |  |  |  |  |  |
| Understanding | OpenEQA | 54.4 | 73.2 | 73.2 | 53.9 | 53.8 | 63.1 |
|  | PartAfford | 30.1 | 65.2 | 25.5 | 82.6 | 32.2 | 63.7 |
|  | RoboAfford | 73.5 | 75.4 | 66.7 | 60.6 | 76.2 | 71.5 |
|  | RoboRefIt | 82.8 | 85.2 | 78.5 | 77.2 | 55.4 | 88.2 |
|  | RefSpatial-Bench | 45.8 | 57.2 | 53.1 | 52.4 | 44.4 | 53.4 |
|  | RoboSpatial-Home | 55.7 | 76.6 | 70.9 | 69.1 | 58.3 | 69.4 |
|  | Where2Place | 68.0 | 70.0 | 70.0 | 73.0 | 71.0 | 65.0 |
| **Category Average** | 62.6 | 71.1 | 63.7 | 59.2 | 55.8 | 68.6 |  |

**Capability.** Reliable physical-world action begins with an accurate estimate of the current state. An agent must recognize relevant entities and attributes, recover geometric and viewpoint-dependent relations, and ground objects and affordances into actionable spatial representations. Errors at this stage propagate directly to subsequent decision-making: an agent cannot select a safe interaction or construct a valid plan if it misidentifies the target, its pose, or the surrounding free space. Action-relevant state understanding therefore serves as the perceptual foundation that converts raw visual observations into a structured state on which physical reasoning can operate.

**Benchmarks.** We evaluate this capability on 23 benchmarks spanning three complementary groups. *Physical and Semantic Perception* assesses object, attribute, and point-level understanding using BLINK \[19\], CV-Bench \[53\], PixMo-Points \[15\], and PointBench \[11\]. *Spatial Understanding* evaluates depth, viewpoint, geometry, and spatial-relation reasoning using our internal Depth-InHouse benchmark, 3DSRBench \[35\], All-Angles-Bench \[67\], DA-2K \[64\], ERQA \[51\], EmbSpatial-Bench \[17\], MMSI-Bench \[65\], MindCube \[69\], SAT \[42\], SIBench-mini \[70\], SITE-Bench-Image \[56\], and ViewSpatial-Bench \[28\]. *Robotics-Centric Understanding* further measures embodied grounding, affordance understanding, and manipulation-relevant scene comprehension using OpenEQA \[36\], PartAfford \[60\], RoboAfford \[50\], RoboRefIt \[32\], RefSpatial-Bench \[80\], RoboSpatial-Home \[49\], and Where2Place \[72\]. Together, these benchmarks test whether the model can extract the objects, geometry, spatial relations, and actionable properties required before acting.

**Results.** As shown in Table 1, Hy-Embodied-VLM-1.0 A3B achieves the highest average among parameter-comparable models, scoring 68.6. This result exceeds Qwen3.6-A3B, the strongest comparable baseline in this category, by 4.9 points (68.6 vs. 63.7). Hy-Embodied-VLM-1.0 A3B ranks first on 11 of the 23 benchmarks and second on nine more, placing among the top two on 20 benchmarks. Its leading results span physical perception, fine-grained spatial reasoning, and robotics-centric grounding, rather than concentrating on a single task format. This breadth indicates that the model constructs a robust, action-relevant representation of the physical scene, providing a reliable perceptual foundation for downstream decision-making.

**Qualitative Analysis.** Figure 5 illustrates how these capabilities appear in representative cases. At the physical and semantic level, Hy-Embodied-VLM-1.0 A3B correctly counts the flower pots containing flowers, localizes a specified bag with a point, grounds the boys matching a compositional attribute description, and recognizes the Roman numerals on a clock. The spatial examples require more than object recognition: the model distinguishes whether a car lies directly beneath a road sign, infers the orientation of a bench relative to the camera, and converts a sequence of egocentric room observations into the correct left–right route decisions. In robotics-centric scenes, it identifies task-specific affordances—such as where a bowl can be filled, where a mug should be grasped, and which free region is suitable for placement—and decomposes a manipulation video into meaningful subtasks. Together, these cases show that the model links semantic perception with geometry and actionability, producing the structured scene understanding needed for physical interaction.

![](images/2b55e9822b49a3fcacbdb657c68f104f2c496c9e6eddeaa80e7317bba806a3a7.webp)

Figure 5: **Qualitative analysis of action-relevant state understanding.** Hy-Embodied-VLM-1.0 A3B demonstrates physical and semantic perception, spatial understanding, and robotics-centric understanding across counting, pointing, object grounding, attribute recognition, spatial relations, viewpoint reasoning, navigation, affordance grounding, and manipulation-task decomposition.

## 5.2 Action-Transition Reasoning

**Capability.** Recognizing the current state is necessary but insufficient for acting in the physical world. An agent must also infer the intent and dynamics of an interaction, choose an action that is feasible in the present configuration, ground that action to the correct object or direction, and anticipate its immediate physical effect. Action-transition reasoning provides this bridge from perception to control: it maps a state and goal to an executable local decision while accounting for how that decision changes the environment.

**Benchmarks.** We assess this capability with eight benchmarks organized into three groups. *Interaction Understanding* is evaluated with FineBench \[18\] and CrossHOI-Bench \[27\], which require recognizing human–object and cross-object interactions. *Action Decision and Grounding* is evaluated with PIO \[61\], VABench-Point and VABench-Visual-Trace \[73\], and the affordance and trajectory tracks of ShareRobot-Bench \[24\]; these tasks test interaction-point localization, affordance prediction, action grounding, and trajectory-level reasoning. Finally, RoboBench-MCQ \[34\] evaluates robotics-oriented action selection and local task reasoning. Collectively, these benchmarks measure whether a model can convert an observed physical state into a grounded action while anticipating the resulting local transition.

max width=

@ll\|cccccc **Subcategory** & **Benchmark** & Hy-Embodied & & Qwen3.6 & Embodied-R1.5 & Cosmos3-Nano & Hy-Embodied\
& & 0.5 MoT-2B & $^{\dagger}$ & A3B & 8B & 8B & VLM-1.0 A3B\
& & thinking & & thinking & Instruct & non-thinking & thinking\
&

FineBench & 56.9 & 61.4 & 76.9 & 67.1 & 63.5 & 80.3\
&

CrossHOI-Bench & 40.7 & 52.7 & 58.0 & 55.1 & 51.0 & 63.2\
&

PIO & 54.6 & 65.3 & 47.9 & 61.6 & 54.4 & 65.3\
&

VABench-Point & 26.0 & 57.8 & 50.5 & 61.4 & 45.2 & 59.7\
&

VABench-Visual-Trace & 75.0 & 72.0 & 80.3 & 89.8 & 81.6 & 79.7\
&

ShareRobot-Bench-Affordance & 26.8 & 28.6 & 28.2 & 25.2 & 23.0 & 26.7\
&

ShareRobot-Bench-Trajectory & 73.3 & 76.9 & 68.9 & 69.2 & 65.5 & 76.7\
\[0.9ex\] &

RoboBench-MCQ & 49.2 & 62.8 & 59.1 & 41.1 & 43.5 & 61.2\

**Category Average** & 50.3 & 59.7 & 58.7 & 58.8 & 53.5 & 64.1\

**Results.** Table 2 shows the clearest advantage of Hy-Embodied-VLM-1.0 A3B. It achieves an average of 64.1, outperforming Embodied-R1.5, the strongest parameter-comparable baseline in this category, by 5.3 points (64.1 vs. 58.8). The model ranks first on five of the eight benchmarks—FineBench, CrossHOI-Bench, PIO, ShareRobot-Bench-Trajectory, and RoboBench-MCQ—and second on VABench-Point. These gains consistently cover interaction recognition, action grounding, trajectory prediction, and local robotic decision-making. The results therefore show that the model does more than perceive a scene accurately: it can convert observations into grounded action choices and reason about the physical transitions induced by those actions. This strong action-oriented reasoning is central to its role as an efficient physical-world agent.

![](images/d2734a653497374f6021509f88f36b9c5aea8cda1a1a3f37838ce78d1ae0750c.webp)

Figure 6: **Qualitative analysis of action-transition reasoning.** Hy-Embodied-VLM-1.0 A3B recognizes interaction intent, selects progress-consistent actions, grounds directional decisions, and reasons about local physical feasibility and viewpoint-dependent effects.

**Qualitative Analysis.** The cases in Figure 6 reveal how Hy-Embodied-VLM-1.0 A3B reasons across the state–action boundary. For interaction understanding, it identifies the social dynamics in a short video and determines the object attended to by a person from gaze, pose, and scene context. For action decision and grounding, the model tracks the progress of a utensil-cleaning sequence to select “place lid on container” as the appropriate next step, and infers the required downward motion for inserting a controller component into its slot. The physical-feasibility cases further require embodied frame transformation: the model selects a forward-right gripper motion to place a knife on a cloth and predicts how moving a bicycle in one camera view changes its apparent trajectory in another. These examples demonstrate that the model jointly uses interaction semantics, temporal progress, spatial grounding, and local physical constraints to select actions whose effects are consistent with the scene.

## 5.3 Sequential and Adaptive Reasoning

**Capability.** Real-world tasks unfold over multiple steps and rarely proceed exactly as planned. A capable agent must preserve relevant history, determine how far execution has progressed, compose local actions into a long-horizon plan, detect when an intended subtask has failed, and revise its behavior accordingly. Sequential and adaptive reasoning enables persistent agency: it prevents the model from treating each observation independently and allows it to continue making progress under changing or imperfect execution conditions.

**Benchmarks.** We evaluate this capability on seven benchmarks spanning three groups. *History- and Progress-Aware Reasoning* uses SITE-Bench-Video \[56\], VSIBench \[63\], EgoPlan2 \[39\], and Cosmos \[4\] to test whether the model can integrate temporal observations with action history and task progress. *Long-Horizon Planning and Composition* is evaluated on VLABench \[77\] and RoboBench-Planning \[34\], which require composing multiple actions toward a distant objective. Finally, RoboFAC \[66\] evaluates *Reflection, Repair, and Recovery*, testing whether the model can identify a failure and revise its behavior. Together, these benchmarks assess the temporal memory, planning, self-correction, and recovery capabilities required in dynamic physical environments.

max width=

@ll\|cccccc **Subcategory** & **Benchmark** & Hy-Embodied & & Qwen3.6 & Embodied-R1.5 & Cosmos3-Nano & Hy-Embodied\
& & 0.5 MoT-2B & $^{\dagger}$ & A3B & 8B & 8B & VLM-1.0 A3B\
& & thinking & & thinking & Instruct & non-thinking & thinking\
&

SITE-Bench-Video & 63.5 & 72.5 & 71.1 & 59.1 & 57.6 & 69.2\
&

VSIBench & 60.5 & 68.3 & 57.5 & 59.2 & 50.4 & 58.9\
&

EgoPlan2 & 45.5 & 51.4 & 49.9 & 61.0 & 42.6 & 49.6\
&

Cosmos & 54.3 & 65.5 & 67.8 & 68.6 & 67.1 & 66.9\
&

VLABench & 16.2 & 51.0 & 49.9 & 39.4 & 48.9 & 51.1\
&

RoboBench-Planning & 54.2 & 59.3 & 53.9 & 39.4 & 41.5 & 54.9\
\[1.35ex\] &

RoboFAC & 35.6 & 42.8 & 41.4 & 43.9 & 34.4 & 51.0\

**Category Average** & 47.1 & 58.7 & 55.9 & 52.9 & 48.9 & 57.4\

**Results.** As reported in Table 3, Hy-Embodied-VLM-1.0 A3B again achieves the highest average among parameter-comparable models, reaching 57.4 and outperforming Qwen3.6-A3B by 1.4 points (57.4 vs. 55.9). It ranks first on VLABench, RoboBench-Planning, and RoboFAC and second on SITE-Bench-Video. The model consequently demonstrates competitive capability across temporal understanding, long-horizon task composition, reflection, and failure recovery—abilities that are particularly challenging for compact models but essential for persistent interaction in dynamic environments.

**Qualitative Analysis.** Figure 7 demonstrates three forms of reasoning required for sustained task execution. In long-horizon planning, the model traces how a straight dough rod is progressively rolled and bent into a U shape, then identifies joining the two ends as the next action needed to complete the ring. In progress-aware reasoning, it uses the current contents of a package to select placement of the air-column film as the next subtask and correctly orders shuffled frames of an egg-transfer sequence from approaching, to grasping, transporting, and finally releasing the egg. The reflection examples test whether the model can distinguish intended from actual outcomes: it recognizes that a carrot-cutting attempt failed because the knife never contacted the carrot, and, after a failed cylinder insertion, proposes a concrete recovery plan that reorients the grasp, aligns the cylinder with the target hole, and retries insertion. Rather than merely producing a plausible next action, the model explicitly tracks state changes, diagnoses execution failures, and adapts the plan to recover.

![](images/0be824ec80e4b972f0eb283828fce3123072debc353d53e788c465bfb2612451.webp)

Figure 7: **Qualitative analysis of sequential and adaptive reasoning.** Hy-Embodied-VLM-1.0 A3B performs long-horizon action composition, progress-aware temporal reasoning, failure diagnosis, and corrective recovery across human and robotic task sequences.

## 5.4 Vision-Language Navigation

We deploy Hy-Embodied-VLM-1.0 A3B as the decision-making core of two closed-loop navigation agents to evaluate persistent embodied behavior. In both settings, the model operates within a recurrent loop of perception and action: each environment transition updates the observation history and navigation state on which subsequent decisions are conditioned. R2R-CE \[2, 26\] evaluates language-conditioned trajectory execution, whereas zero-shot Object Goal Navigation on Matterport3D (MP3D) \[9\] evaluates category-conditioned exploration without route-level guidance. Together, they provide a system-level evaluation of agentic, long-horizon decision-making under two complementary goal specifications. Representative closed-loop rollouts of the resulting navigation agents are illustrated in Figure 8.

### 5.4.1 Instruction-Following Navigation on R2R-CE

**Agent Formulation and Evaluation.** R2R-CE instantiates Room-to-Room navigation in continuous Matterport3D environments using Habitat \[44\]. We evaluate on the standard `val-unseen` split, whose environments are disjoint from training. At each decision step, the policy conditions on the route instruction and accumulated egocentric RGB history. Using role-specific prompts with shared model parameters, the policy performs both action prediction and termination assessment. The model outputs either `stop` or a finite sequence of low-level navigation actions. Following execution, the newly acquired observation is appended to the history before the policy is queried again. This receding-horizon protocol evaluates instruction grounding, temporal state tracking, corrective decision-making, and terminal-state recognition over extended trajectories. We report Success Rate (SR), Oracle Success (OS), Success weighted by Path Length (SPL), and Navigation Error (NE) under the standard 3 m success criterion.

![](images/997be90ca85fb3ba636f42d69117e013508204ce979ee02d81de840fdb2c2d93.webp)

Figure 8: **Closed-loop navigation with Hy-Embodied-VLM-1.0 A3B.** R2R-CE and MP3D ObjectNav trajectories illustrate how the policy maps successive observations and navigation states to action sequences, replanning decisions, subgoals, and termination predictions.

max width=,center

**Results.** As shown in Table 4, Hy-Embodied-VLM-1.0 A3B achieves the best SR (57.9%), SPL (54.2%), and NE (4.5 m), while ranking second in OS (66.4%). Compared with the strongest baseline for each metric, it improves SR and SPL by 0.4 and 2.1 percentage points, respectively, and reduces NE by 0.3 m. Although Qwen-VLA-Instruct obtains a higher OS, Hy-Embodied-VLM-1.0 A3B achieves higher SR with lower NE, a pattern consistent with more reliable terminal-state estimation once the trajectory approaches the destination. Its leading SPL additionally demonstrates higher success-weighted path efficiency during closed-loop execution.

### 5.4.2 Zero-Shot Object-Goal Navigation on MP3D

**Evaluation Protocol.** Object Goal Navigation removes route-level guidance: given only a target category and RGB-D observations, the policy must locate a corresponding instance in an unseen environment and terminate within its success region. The navigation framework derives traversability candidates from depth and maintains an explicit spatial representation across successive observations. Within this framework, Hy-Embodied-VLM-1.0 A3B performs direction scoring, subgoal selection, target grounding, and action selection. Following each environment transition, the estimated pose and newly acquired observation update the spatial state before the next policy query. All models are evaluated with identical geometric processing and spatial-memory modules, and no model receives ObjectNav-specific parameter adaptation. This controlled protocol evaluates model-level differences in semantic exploration and sequential decision-making. We report SR and SPL.

**Results.** As shown in Table 4, Hy-Embodied-VLM-1.0 A3B achieves an SR of 38.3% and an SPL of 11.2%. It outperforms the stronger Qwen3.6-35B-A3B baseline by 2.2 percentage points in SR and 1.4 points in SPL. Because Object Goal Navigation requires route construction through exploration rather than execution of a provided route description, these gains provide complementary evidence for category-conditioned planning, persistent search, and efficient termination.

**Qualitative Agent Rollouts.** The complete trajectories in Figs. B and B complement the aggregate metrics by visualizing the evolution of observations and decisions over an episode. They illustrate instruction following and semantic exploration as temporally extended closed-loop processes rather than isolated action predictions.

# 6 Conclusion

In this report, we introduce Hy-Embodied-VLM-1.0, an efficient embodied foundation model for physical-world understanding, reasoning, and decision-making. We develop an action-centric capability taxonomy spanning action-relevant state understanding, action-transition reasoning, and sequential and adaptive reasoning, and use it to guide data construction, training, and evaluation. Built on the Hy3-A3B backbone and Hy-ViT2 vision encoder, the model activates only approximately 3B parameters per token while maintaining strong embodied capabilities. Across 38 benchmarks, Hy-Embodied-VLM-1.0 achieves the best overall performance among models of comparable scale and improves the average score of Hy-Embodied-0.5 MoT-2B by 8.4%. It also demonstrates strong performance on vision-language navigation tasks requiring multi-step interaction and long-horizon reasoning. We hope that Hy-Embodied-VLM-1.0 provides an efficient and practical foundation for future physical-world agents capable of understanding states, reasoning about actions and transitions, and adapting over time.

## References

[1] N. Agarwal, A. Ali, J. Allen, M. Antolini, A. Aubame, A. Azzolini, J. Bai, M. Bala, Y. Balaji, J. Bapst, et al. Cosmos 3: Omnimodal world models for physical ai. *arXiv preprint arXiv:2606.02800*, 2026.

[2] P. Anderson, Q. Wu, D. Teney, J. Bruce, M. Johnson, N. Sünderhauf, I. Reid, S. Gould, and A. Van Den Hengel. Vision-and-language navigation: Interpreting visually-grounded navigation instructions in real environments. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 3674–3683, 2018.

[3] Anthropic. Claude 4 system card: Claude opus 4 and claude sonnet 4. Technical report, Anthropic, May 2025. URL <https://www.anthropic.com>.

[4] A. Azzolini, J. Bai, H. Brandon, J. Cao, P. Chattopadhyay, H. Chen, J. Chu, Y. Cui, J. Diamond, Y. Ding, et al. Cosmos-reason1: From physical common sense to embodied reasoning. *arXiv preprint arXiv:2503.15558*, 2025.

[5] J. Bai, S. Bai, S. Yang, et al. Qwen-vl: A frontier large vision-language model with versatile abilities. *arXiv preprint arXiv:2308.12966*, 2023.

[6] J. Bjorck, Z. Li, Y. Man, J. Wang, A.-C. Cheng, S. Liu, S. Wang, Z. Yu, A. Badki, S. Birchfield, et al. Vesta: A generalist embodied reasoning model. *arXiv preprint arXiv:2606.20905*, 2026.

[7] Q. Bu, J. Cai, L. Chen, X. Cui, Y. Ding, S. Feng, X. He, X. Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. In *2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. IEEE, 2025.

[8] H. Caesar, V. Bankiti, A. H. Lang, S. Vora, V. E. Liong, Q. Xu, A. Krishnan, Y. Pan, G. Baldan, and O. Beijbom. nuscenes: A multimodal dataset for autonomous driving. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 11621–11631, 2020.

[9] A. Chang, A. Dai, T. Funkhouser, M. Halber, M. Niessner, M. Savva, S. Song, A. Zeng, and Y. Zhang. Matterport3d: Learning from rgb-d data in indoor environments. .

[10] Y.-W. Chao, Y. Liu, X. Liu, H. Zeng, and J. Deng. Learning to detect human-object interactions. In *2018 ieee winter conference on applications of computer vision (wacv)*, pages 381–389. IEEE, 2018.

[11] L. Cheng, J. Duan, Y. R. Wang, H. Fang, B. Li, Y. Huang, E. Wang, A. Eftekhar, J. Lee, W. Yuan, et al. Pointarena: Probing multimodal grounding through language-guided pointing. *arXiv preprint arXiv:2505.09990*, 2025.

[12] DeepSeek-AI, A. Liu, et al. Deepseek-v3 technical report. *arXiv preprint arXiv:2412.19437*, 2024. URL <https://arxiv.org/abs/2412.19437>.

[13] DeepSeek-AI, D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. *Nature*, 645: 633–638, 2025. .

[14] M. Dehghani, B. Mustafa, J. Djolonga, J. Heek, M. Minderer, M. Caron, A. Steiner, J. Puigcerver, R. Geirhos, I. Alabdulmohsin, A. Oliver, P. Padlewski, A. Gritsenko, M. Lučić, and N. Houlsby. Patch n’ pack: Navit, a vision transformer for any aspect ratio and resolution. *arXiv*, 2023. .

[15] M. Deitke, C. Clark, S. Lee, R. Tripathi, Y. Yang, J. S. Park, M. Salehi, N. Muennighoff, K. Lo, L. Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art vision-language models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 91–104, 2025.

[16] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. *arXiv*, 2020. .

[17] M. Du, B. Wu, Z. Li, X.-J. Huang, and Z. Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pages 346–355, 2024.

[18] G. J. Faure, M.-H. Chen, J.-F. Yeh, H.-T. Su, and W. H. Hsu. Finebench: Benchmarking and enhancing vision-language models for fine-grained human activity understanding. *arXiv preprint arXiv:2605.19846*, 2026.

[19] X. Fu, Y. Hu, B. Li, Y. Feng, H. Wang, X. Lin, D. Roth, N. A. Smith, W.-C. Ma, and R. Krishna. Blink: Multimodal large language models can see but not perceive. In *European Conference on Computer Vision*, pages 148–166. Springer, 2024.

[20] Google. A new era of intelligence with gemini 3, 2025. URL <https://blog.google/products-and-platforms/products/gemini/gemini-3>.

[21] K. Grauman, A. Westbury, E. Byrne, Z. Chavis, A. Furnari, R. Girdhar, et al. Ego4d: Around the world in 3,000 hours of egocentric video. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022.

[22] C. Gu, C. Sun, D. A. Ross, C. Vondrick, C. Pantofaru, Y. Li, S. Vijayanarasimhan, G. Toderici, S. Ricco, R. Sukthankar, et al. Ava: A video dataset of spatio-temporally localized atomic visual actions. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 6047–6056, 2018.

[23] Hunyuan Vision Team, P. Lyu, X. Wan, G. Li, S. Peng, W. Wang, L. Wu, H. Shen, Y. Zhou, C. Tang, et al. Hunyuanocr technical report. *arXiv preprint arXiv:2511.19575*, 2025.

[24] Y. Ji, H. Tan, J. Shi, X. Hao, Y. Zhang, H. Zhang, P. Wang, M. Zhao, Y. Mu, P. An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 1724–1734, 2025.

[25] B. Jia, T. Lei, S.-C. Zhu, and S. Huang. In *Advances in Neural Information Processing Systems*, 2022.

[26] J. Krantz, E. Wijmans, A. Majumdar, D. Batra, and S. Lee. Beyond the nav-graph: Vision-and-language navigation in continuous environments. In *European Conference on Computer Vision*, pages 104–120. Springer, 2020.

[27] Q. Lei, B. Wang, and R. T. Tan. Crosshoi-bench: A unified benchmark for hoi evaluation across vision-language models and hoi-specific methods. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 38520–38531, 2026.

[28] D. Li, H. Li, Z. Wang, Y. Yan, H. Zhang, S. Chen, G. Hou, S. Jiang, W. Zhang, Y. Shen, et al. Viewspatial-bench: Evaluating multi-perspective spatial localization in vision-language models. *arXiv preprint arXiv:2505.21500*, 2025.

[29] Y. Li, J. Cheng, S. Jia, H. Kuang, S. Jiao, Q. Hou, and M.-M. Cheng. Tempsamp-r1: Effective temporal sampling with reinforcement fine-tuning for video llms. *Advances in Neural Information Processing Systems*, 38: 40692–40716, 2026.

[30] K. Q. Lin, J. Wang, M. Soldan, M. Wray, R. Yan, E. Z. XU, D. Gao, R.-C. Tu, W. Zhao, W. Kong, C. Cai, W. HongFa, D. Damen, B. Ghanem, W. Liu, and M. Z. Shou. Egocentric video-language pretraining. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh, editors, *Advances in Neural Information Processing Systems*, volume 35, pages 7575–7586. Curran Associates, Inc., 2022. URL <https://proceedings.neurips.cc/paper_files/paper/2022/file/31fb284a0aaaad837d2930a610cd5e50-Paper-Conference.pdf>.

[31] H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. In *Proceedings of the Neural Information Processing Systems (NeurIPS)*, 2023.

[32] Y. Lu, Y. Fan, B. Deng, F. Liu, Y. Li, and S. Wang. Vl-grasp: a 6-dof interactive grasp policy for language-oriented objects in cluttered indoor scenes. In *2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pages 976–983. IEEE, 2023.

[33] Z. Lu, M. Gao, Q. Xie, W. Zhong, H. Cui, H. Cao, Z. Song, Y. Yang, C. Luo, B. Liu, and Y. Li. Token predictors are not planners: Building physically grounded causal reasoners, 2026. URL <https://arxiv.org/abs/2606.01810>.

[34] Y. Luo, C.-K. Fan, M. Dong, J. Shi, M. Zhao, B.-W. Zhang, C. Chi, J. Liu, G. Dai, R. Zhang, et al. Robobench: A comprehensive evaluation benchmark for multimodal large language models as embodied brain. *arXiv preprint arXiv:2510.17801*, 2025.

[35] W. Ma, H. Chen, G. Zhang, Y.-C. Chou, J. Chen, C. de Melo, and A. Yuille. 3dsrbench: A comprehensive 3d spatial reasoning benchmark. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 6924–6934, 2025.

[36] A. Majumdar, A. Ajay, X. Zhang, P. Putta, S. Yenamandra, M. Henaff, S. Silwal, P. McVay, O. Maksymets, S. Arnaud, K. Yadav, Q. Li, B. Newman, M. Sharma, V. Berges, S. Zhang, P. Agrawal, Y. Bisk, D. Batra, M. Kalakrishnan, F. Meier, C. Paxton, S. Sax, and A. Rajeswaran. . In *CVPR*, 2024.

[37] OpenAI. Gpt-5 technical report. Technical report, OpenAI, August 2025. URL <https://openai.com>.

[38] J. S. Park, J. C. O’Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein. Generative agents: Interactive simulacra of human behavior. In *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology*, pages 1–22. ACM, 2023.

[39] L. Qiu, Y. Chen, Y. Ge, Y. Ge, Y. Shan, and X. Liu. Egoplan-bench2: A benchmark for multimodal large language model planning in real-world scenarios. *arXiv preprint arXiv:2412.04447*, 2024.

[40] Qwen Team. : Towards native multimodal agents, February 2026. URL <https://qwen.ai/blog?id=qwen3.5>.

[41] Qwen Team. : Agentic coding power, now open to all, April 2026. URL <https://qwen.ai/blog?id=qwen3.6-35b-a3b>.

[42] A. Ray, J. Duan, R. Tan, D. Bashkirova, R. Hendrix, K. Ehsani, A. Kembhavi, B. A. Plummer, R. Krishna, K.-H. Zeng, et al. Sat: Spatial aptitude training for multimodal language models. *arXiv preprint arXiv:2412.07755*, 3, 2024.

[43] S. Ross, G. Gordon, and D. Bagnell. A reduction of imitation learning and structured prediction to no-regret online learning. In *Proceedings of the fourteenth international conference on artificial intelligence and statistics*, pages 627–635. JMLR Workshop and Conference Proceedings, 2011.

[44] M. Savva, A. Kadian, O. Maksymets, Y. Zhao, E. Wijmans, B. Jain, J. Straub, J. Liu, V. Koltun, J. Malik, et al. Habitat: A platform for embodied ai research. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 9339–9347, 2019.

[45] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*, 2017.

[46] P. Sermanet, T. Ding, J. Zhao, F. Xia, D. Dwibedi, K. Gopalakrishnan, C. Chan, G. Dulac-Arnold, S. Maddineni, N. J. Joshi, et al. Robovqa: Multimodal long-horizon reasoning for robotics. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 645–652. IEEE, 2024.

[47] Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. Li, Y. Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. *arXiv preprint arXiv:2402.03300*, 2024.

[48] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. *arXiv*, 2017. .

[49] C. H. Song, V. Blukis, J. Tremblay, S. Tyree, Y. Su, and S. Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15768–15780, 2025.

[50] Y. Tang, L. Zhang, S. Zhang, Y. Zhao, and X. Hao. Roboafford: A dataset and benchmark for enhancing object and spatial affordance learning in robot manipulation. In *Proceedings of the 33rd ACM International Conference on Multimedia*, pages 12706–12713, 2025.

[51] G. R. Team, S. Abeyruwan, J. Ainslie, J.-B. Alayrac, M. G. Arenas, T. Armstrong, A. Balakrishna, R. Baruch, M. Bauza, M. Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. *arXiv preprint arXiv:2503.20020*, 2025.

[52] H. Team, X. Yu, Z. Liu, Z. Wang, H. Zhang, Y. Rao, F. Liu, Y. Zhang, R. Zhao, O. Wang, et al. Hy-embodied-0.5: Embodied foundation models for real-world agents. *arXiv preprint arXiv:2604.07430*, 2026.

[53] S. Tong, E. Brown, P. Wu, S. Woo, M. Middepogu, S. C. Akula, J. Yang, S. Yang, A. Iyer, X. Pan, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. *Advances in Neural Information Processing Systems*, 37: 87310–87356, 2024.

[54] M. Tschannen, A. Gritsenko, X. Wang, M. F. Naeem, I. Alabdulmohsin, N. Parthasarathy, T. Evans, L. Beyer, Y. Xia, B. Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *arXiv preprint arXiv:2502.14786*, 2025.

[55] Q. Wang, M. Li, J. Guan, J. Ye, S. Xie, Y. Liu, J. Chen, Z. Liang, J. Zhang, X. Hu, et al. Qwen-vla: Unifying vision-language-action modeling across tasks, environments, and robot embodiments. *arXiv preprint arXiv:2605.30280*, 2026.

[56] W. Wang, R. Tan, P. Zhu, J. Yang, Z. Yang, L. Wang, A. Kolobov, J. Gao, and B. Gong. Site: towards spatial intelligence thorough evaluation. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 9058–9069, 2025.

[57] M. Wei, C. Wan, J. Peng, X. Yu, Y. Yang, D. Feng, W. Cai, C. Zhu, T. Wang, J. Pang, et al. Ground slow, move fast: A dual-system foundation model for generalizable vision-and-language navigation. .

[58] B. Wilson, W. Qi, T. Agarwal, J. Lambert, J. Singh, S. Khandelwal, B. Pan, R. Kumar, A. Hartnett, J. K. Pontes, et al. Argoverse 2: Next generation datasets for self-driving perception and forecasting. *arXiv preprint arXiv:2301.00493*, 2023.

[59] T. Xie, D. Zhang, J. Chen, X. Li, S. Zhao, R. Cao, T. J. Hua, Z. Cheng, D. Shin, F. Lei, Y. Liu, Y. Xu, S. Zhou, S. Savarese, C. Xiong, V. Zhong, and T. Yu. : Benchmarking multimodal agents for open-ended tasks in real computer environments. In *Advances in Neural Information Processing Systems*, volume 37, 2024.

[60] C. Xu, Y. Chen, H. Wang, S.-C. Zhu, Y. Zhu, and S. Huang. Partafford: Part-level affordance discovery from 3d objects. *arXiv preprint arXiv:2202.13519*, 2022.

[61] H. Xue, Y. Ge, Y. Zeng, Z. Li, M.-Y. Liu, Y. Chen, and J. Fan. Point-it-out: Benchmarking embodied reasoning for vision language models in multi-stage visual grounding. *arXiv preprint arXiv:2509.25794*, 2025.

[62] J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press. -agent: Agent-computer interfaces enable automated software engineering. In *Advances in Neural Information Processing Systems*, volume 37, 2024.

[63] J. Yang, S. Yang, A. W. Gupta, R. Han, L. Fei-Fei, and S. Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 10632–10643, 2025.

[64] L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao. Depth anything v2. *Advances in Neural Information Processing Systems*, 37: 21875–21911, 2024.

[65] S. Yang, R. Xu, Y. Xie, S. Yang, M. Li, J. Lin, C. Zhu, X. Chen, H. Duan, X. Yue, et al. Mmsi-bench: A benchmark for multi-image spatial intelligence. *arXiv preprint arXiv:2505.23764*, 2025.

[66] Z. Ye, W. Lu, M. Ye, T. Lin, S. Yang, J. Yan, and B. Zhao. Robofac: A comprehensive framework for robotic failure analysis and correction. *arXiv preprint arXiv:2505.12224*, 2025.

[67] C.-H. Yeh, C. Wang, S. Tong, T.-Y. Cheng, R. Wang, T. Chu, Y. Zhai, Y. Chen, S. Gao, and Y. Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 40, pages 12000–12008, 2026.

[68] C. Yeshwanth, Y.-C. Liu, M. Nießner, and A. Dai. Scannet++: A high-fidelity dataset of 3d indoor scenes. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 12–22, 2023.

[69] B. Yin, Q. Wang, P. Zhang, J. Zhang, K. Wang, Z. Wang, J. Zhang, K. Chandrasegaran, H. Liu, R. Krishna, et al. Spatial mental modeling from limited views. In *Structural Priors for Vision Workshop at ICCV’25*, 2025.

[70] S. Yu, Y. Chen, H. Ju, L. Jia, F. Zhang, S. Huang, Y. Wu, R. Cui, B. Ran, Z. Zhang, et al. How far are vlms from visual spatial intelligence? a benchmark-driven perspective. *arXiv preprint arXiv:2509.18905*, 2025.

[71] X. Yu, Z. Liu, Z. Yang, Y. Dong, S. Qian, J. Lu, H. Hu, and Y. Rao. Viq: Text-aligned visual quantized representations at any resolution. *arXiv preprint arXiv:2606.27313*, 2026.

[72] W. Yuan, J. Duan, V. Blukis, W. Pumacay, R. Krishna, A. Murali, A. Mousavian, and D. Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. *arXiv preprint arXiv:2406.10721*, 2024.

[73] Y. Yuan, H. Cui, Y. Chen, Z. Dong, F. Ni, L. Kou, J. Liu, P. Li, Y. Zheng, and J. Hao. From seeing to doing: Bridging reasoning and decision for robotic manipulation. *arXiv preprint arXiv:2505.08548*, 2025.

[74] Y. Yuan, Y. Huang, X. Yao, Y. Li, S. Zhang, L. Han, P. Li, J. Sun, W. Jia, Z. Zhang, et al. Embodied-r1. 5: Evolving physical intelligence via embodied foundation models. *arXiv preprint arXiv:2606.11324*, 2026.

[75] A. R. Zamir, A. Sax, W. Shen, L. J. Guibas, J. Malik, and S. Savarese. Taskonomy: Disentangling task transfer learning. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 3712–3722, 2018.

[76] J. Zhang, K. Wang, S. Wang, M. Li, H. Liu, S. Wei, Z. Wang, Z. Zhang, and H. Wang. Uni-navid: A video-based vision-language-action model for unifying embodied navigation tasks. .

[77] S. Zhang, Z. Xu, P. Liu, X. Yu, Y. Li, Q. Gao, Z. Fei, Z. Yin, Z. Wu, Y.-G. Jiang, et al. Vlabench: A large-scale benchmark for language-conditioned robotics manipulation with long-horizon reasoning tasks. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 11142–11152, 2025.

[78] R. Zhao, B. Li, Z. Liu, Y. Liang, J. Ye, F. Liu, D. Wu, Z. Wang, X. Yu, Y. Rao, et al. Gem: Generative supervision helps embodied intelligence. *arXiv preprint arXiv:2605.28548*, 2026.

[79] D. Zheng, S. Huang, Y. Li, and L. Wang. Efficient-vln: A training-efficient vision-language navigation model. *arXiv preprint arXiv:2512.10310*, 2025.

[80] E. Zhou, J. An, C. Chi, Y. Han, S. Rong, C. Zhang, P. Wang, Z. Wang, T. Huang, L. Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. *arXiv preprint arXiv:2506.04308*, 2025.

# A Contributors

- **Project Supervisors:** Han Hu, Zhengyou Zhang

- **Project Leader:** Yongming Rao

- **Core Contributors:** Ziyi Wang, Xumin Yu, Yonggen Ling

- **Contributors:** Yunheng Li, Oran Wang, Mingqi Gao, Yuchen Zhou, Yves Liang, Zuyan Liu, Yani Zhang, Rui Huang, Xiaoran Xu, Bowen Yuan, Yifu Yuan, Xu Tan, He Zhang, Yufei Huang, Shenghao Zhang, Hongsheng Wu

# B Visualizations

**Physical Perception.**

![](images/b126582c9a08897170e1649a916b925ae28c4ed9f8f2ae679a5e0d43d8af4648.webp)

Fig.: **Examples of physical perception.**

**Spatial Understanding Case 1.**

![](images/f4352e02905a7f9a0439cb095da9f1b9028fd3417bddcc0979f6440d147d8eda.webp)

Fig.: **Example of spatial understanding, case 1.**

**Spatial Understanding Case 2.**

![](images/e7b7b0460dea4b590e75a807195f04eb73c387a3e068b3756738f7ecc98cf5f8.webp)

Fig.: **Example of spatial understanding, case 2.**

**Robotics-Centric Understanding Case 1.**

![](images/4caf8571aecee758eb5d56ff2599637f07d2b528fedcab48386dbc1bdc89e5b3.webp)

Fig.: **Example of robotics-centric understanding, case 1.**

**Robotics-Centric Understanding Case 2.**

![](images/20f539aaf2939a427216048f5d6e0e1e5ec3e146bf33e8a43af5a4ce0ae8aad3.webp)

Fig.: **Example of robotics-centric understanding, case 2.**

**Interactive Understanding Case 1.**

![](images/1384b0a30a513feced853280c0f962503d1e43be2cfc830fde36cf404ec08daf.webp)

Fig.: **Example of interactive understanding, case 1.**

**Interactive Understanding Case 2.**

![](images/3f1a840c829572c88c66560cf06f0718cb76132a38ff84e0063158d18f161146.webp)

Fig.: **Example of interactive understanding, case 2.**

**Action Decision and Grounding Case 1.**

![](images/5eebbb9d6c8673d4d9c08c5828b5afdcfc1640d7eea00085e28a72ea6e66391c.webp)

Fig.: **Example of action decision and grounding, case 1.**

**Action Decision and Grounding Case 2.**

![](images/23f5d80d2723124bb4e36fc672fbdad43a788e4e18c78b81d83466456b0218b7.webp)

Fig.: **Example of action decision and grounding, case 2.**

**Physical Feasibility and Local Effects Case 1.**

![](images/bd16dc9722c4e9e44955e78925918154d919e66a1a888266560216a28c84f05d.webp)

Fig.: **Example of physical feasibility and local effects, case 1.**

**Physical Feasibility and Local Effects Case 2.**

![](images/d03b685b902041ec701d252b3983d4c95fcb967984e8b049c6d90d9448781d86.webp)

Fig.: **Example of physical feasibility and local effects, case 2.**

**Long-Horizon Planning and Composition Case 1.**

![](images/66b8721ac0533c44845284826482e0e73886f6519ad6d2ac15a85a8f926f0e07.webp)

Fig.: **Example of long-horizon planning and composition, case 1.**

**Long-Horizon Planning and Composition Case 2.**

![](images/508ef4098c2083b8b47aa92b41c3434ba64484714849833fd616354f2cb11928.webp)

Fig.: **Example of long-horizon planning and composition, case 2.**

**Progress-Aware Sequential Reasoning Case 1.**

![](images/182ddd3f13e171ef4f99e6cbde9870bf6b070799e1a323fc97c1f9bd1276336b.webp)

Fig.: **Example of progress-aware sequential reasoning, case 1.**

**Progress-Aware Sequential Reasoning Case 2.**

![](images/f224d2215d27d808fe9214a7369f76ca96cc2484928cadf97fa73279817fa895.webp)

Fig.: **Example of progress-aware sequential reasoning, case 2.**

**Reflection, Repair, and Recovery Case 1.**

![](images/88d75035fa27e10191541e09338e657807d80d9dd858f6141990265bdcc80a29.webp)

Fig.: **Example of reflection, repair, and recovery, case 1.**

**Reflection, Repair, and Recovery Case 2.**

![](images/69c11d75694cb41c1b93855bfb7f674ca3473d061d09d5a5283f91dc3978672b.webp)

Fig.: **Example of reflection, repair, and recovery, case 2.**

**Vision-Language Navigation Case 1.**

![](images/2b5c7aa284855ac392c507e8e4b3cab3fe717a30d3855e764b035399cb53f55f.webp)

Fig.: **Successful R2R-CE *val-unseen* episode.**

**Object-Goal Navigation Case 1.**

![](images/6224d55bb12e1ef39daa7174574f865b95a74c7cbcb28fbd125e26ac9cb74ac3.webp)

Fig.: **Successful zero-shot MP3D ObjectNav episode (target: sofa).**
