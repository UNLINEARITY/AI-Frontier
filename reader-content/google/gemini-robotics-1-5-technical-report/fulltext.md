---
id: google:gemini-robotics-1-5-technical-report
title: Gemini Robotics 1.5 Technical Report
source_url: https://storage.googleapis.com/deepmind-media/gemini-robotics/Gemini-Robotics-1-5-Tech-Report.pdf#page=30
source_sha256: b41a2f732f4755c7564b973bcc6ff8aebf3bb9a9f163328437e89533d372b2f4
ocr_sha256: 136ca467b43b87adf62dde142bbf1320c9d9450da4ade30a926f490bfe82054d
---

# Gemini Robotics 1.5: Pushing the Frontier of Generalist Robots with Advanced Embodied Reasoning, Thinking, and Motion Transfer

Gemini Robotics Team, Google DeepMind $^{1}$

$^{1}$ See Contributions and Acknowledgments section for full author list. Please send correspondence to gemini-robotics-report@google.com.

© 2025 Google DeepMind. All rights reserved

General-purpose robots need a deep understanding of the physical world, advanced reasoning, and general and dexterous control. This report introduces the latest generation of the Gemini Robotics model family: Gemini Robotics 1.5, a multi-embodiment Vision-Language-Action (VLA) model, and Gemini Robotics-ER 1.5, a state-of-the-art Embodied Reasoning (ER) model. We are bringing together three major innovations. First, Gemini Robotics 1.5 features a novel architecture and a Motion Transfer (MT) mechanism, which enables it to learn from heterogeneous, multi-embodiment robot data and makes the VLA more general. Second, Gemini Robotics 1.5 interleaves actions with a multi-level internal reasoning process in natural language. This enables the robot to “think before acting” and notably improves its ability to decompose and execute complex, multi-step tasks, and also makes the robot’s behavior more interpretable to the user. Third, Gemini Robotics-ER 1.5 establishes a new state-of-the-art for embodied reasoning, i.e., for reasoning capabilities that are critical for robots, such as visual and spatial understanding, task planning, and progress estimation. Together, this family of models takes us a step towards an era of physical agents—enabling robots to perceive, think and then act so they can solve complex multi-step tasks.

## 1 Introduction

Truly general robots will require a deep understanding of the physical world. Our previous work, Gemini Robotics (Gemini-Robotics-Team et al., 2025), established a strong foundation by leveraging Gemini's rich world knowledge to create a Vision-Language-Action (VLA) model that exhibits impressive interactivity, generality, and dexterity in direct robot control. We now introduce the Gemini Robotics 1.5 (GR 1.5) family of robot foundation models, built on the latest generation of Gemini (Comanici et al., 2025). The new model family significantly enhances the capabilities of Gemini Robotics and brings Gemini's advanced thinking and agentic paradigm to the physical world. It includes Gemini Robotics 1.5, a multi-embodiment VLA model (Bjorck et al., 2025; Intelligence et al., 2025; Wen et al., 2025; Zitkovich et al., 2023) with strong reasoning and generalization, and Gemini Robotics-ER 1.5, a generalist Vision-Language Model (VLM) that achieves a new state-of-the-art across embodied reasoning benchmarks. We combine these two models into an agentic system that enables robots to solve complex problems by orchestrating user dialogue, high-level reasoning and planning, agentic tool use and low-level action.

Gemini Robotics 1.5 advances the frontier of Vision-Language-Action (VLA) pre-training by integrating two core breakthroughs. Firstly, a novel architecture and a Motion Transfer (MT) mechanism enable the model to learn from diverse robot data sources, forming a unified understanding of motion and physics. This multi-embodiment pre-training allows GR 1.5 to control multiple robots, including the ALOHA, Bi-arm Franka, and Apollo humanoid robots, without any robot-specific post-training, and it also enables zero-shot skill transfer from one robot to another. Secondly, GR 1.5 is a Thinking VLA that can explicitly reason about its actions, interleaving a stream of thoughts with physical movements. This allows the model to convert visual observations into language-based thoughts, simplify complex instructions, detect task success or failure, propose recovery behaviors, and make the robot's actions more interpretable to human users.

![](images/0af080c398353ca9ddac32ab76414ba989c0247357fde9ba95acc58ac83f1571.webp)  
Figure 1 | The Gemini Robotics 1.5 family of models consists of Gemini Robotics 1.5, a VLA, and Gemini Robotics 1.5-ER, a VLM with state-of-the-art embodied reasoning capabilities. They can be combined together to form a powerful agentic framework.

Gemini Robotics-ER 1.5 (GR-ER 1.5) advances the state-of-the-art for embodied reasoning (Chen et al., 2024a,b; Li et al., 2023; Zhi et al., 2025), i.e., the visuo-spatial-temporal understanding of the physical world that is required for robotic applications. Building upon Gemini's state-of-the-art thinking and multimodal capabilities, GR-ER 1.5 significantly outperforms other frontier models across a broad suite of embodied intelligence benchmarks, while retaining the general capabilities of a frontier model and being considerably faster. GR-ER 1.5's physical understanding combines naturally with Gemini's ability to use tools, communicate using modalities like video and audio, and write code, opening up a broad spectrum of potential applications.

To achieve truly general-purpose robot agents, we combine our models in an agentic framework (Figure 1). This framework is key to unlocking new capabilities: it handles long-horizon task execution via complex planning and adaptive orchestration, facilitates multimodal interaction, enables robots to leverage user-specified tools (e.g. web search) to solve problems and complete tasks, and implements a multi-layered safety mechanism through explicit reasoning about safety violations.

## 2 Method Overview

### 2.1 Model & Architecture

Gemini Robotics 1.5 model family. Both Gemini Robotics 1.5 and Gemini Robotics-ER 1.5 inherit Gemini's multimodal world knowledge. Gemini Robotics-ER 1.5 (GR-ER 1.5 for short), our VLM, fully retains Gemini's capabilities including advanced reasoning, tool use, and more. It has additionally been optimized for complex embodied reasoning problems such as task planning, reasoning for spatial expertise, and task progress estimation. GR-ER 1.5 significantly extends and improves upon GR-ER's embodied reasoning capabilities. Gemini Robotics 1.5 (GR 1.5 for short), our VLA model, translates mid- and short-horizon instructions into robot actions. It understands open-vocabulary natural language instructions, can perform reasoning steps before emitting an action, and it can natively control multiple robots with different embodiments. As such, GR 1.5 significantly extends the previous Gemini Robotics' capabilities.

Agentic System Architecture. The full agentic system consists of an orchestrator and an action model that are implemented by the VLM and the VLA, respectively:

\- Orchestrator: The orchestrator processes user input and environmental feedback and controls the overall task flow. It breaks complex tasks into simpler steps that can be executed by the VLA, and it performs success detection to decide when to switch to the next step. To accomplish a user-specified task, it can leverage digital tools to access external information or perform additional reasoning steps. We use GR-ER 1.5 as the orchestrator.

\- Action model: The action model translates instructions issued by the orchestrator into low-level robot actions. It is made available to the orchestrator as a specialized tool and receives instructions via open-vocabulary natural language. The action model is implemented by the GR 1.5 model.

Embodied thinking. A core innovation of Gemini Robotics 1.5 is Embodied Thinking: the ability to reason—or "think"—before taking action (Huang et al., 2025; Lee et al., 2025; Lin et al., 2025; Zawalski et al., 2024), which operates across both the VLM and the VLA models. The GR-ER 1.5 model combines Gemini's thinking and tool-use with an enhanced physical world understanding, enabling it to function within the agentic system for high-level planning. This includes breaking complex tasks into coarse-grained plans, adaptively updating those plans based on execution, or calling external tools like web search. We also introduce an analogous thinking capability to the VLA, creating the Thinking VLA, or GR 1.5 (Thinking On) in our plots and results. Our Thinking VLA explicitly reasons about the instruction and its perception, generates thinking traces in natural language (Belkhale et al., 2024; Smith et al., 2025), and appends them to the context window before emitting an action. This process simplifies complex instructions into sequences of primitive skills, increases the transparency in human-robot interactions, and offers a new paradigm for scaling VLA capabilities.

To understand how embodied thinking and the agentic system architecture may interact, let us consider a user instruction such as “Pack the suitcase for a trip to London”. The orchestrator (GR-ER 1.5) accesses a travel itinerary and a recent weather forecast with user permission to decide which clothes are appropriate to pack. It then produces a high-level plan consisting of instructions such as “pack the rain jacket into the luggage” that it communicates to the action model. The action model then decomposes each such instruction into shorter segments that correspond to a few seconds of robot movement each (e.g., “pick up the rain jacket from the wardrobe”). These are executed directly, or they are further translated into an inner monologue of primitive motions such as “move the gripper to the left” or “close the gripper”, thus leveraging an explicit understanding of the geometry of the scene to solve the task. Overall, our models’ ability to perform embodied thinking dramatically improves their ability to handle multi-step tasks by allowing the models to compose skills in a structured, deliberate manner, ultimately leading to more robust and reliable robot performance.

Motion Transfer. In Gemini Robotics 1.5, we also introduce a new model architecture and training recipe for the VLA. These enable the model to learn from different robots and data sources, to form a unified understanding of motions and the effects of physical interactions, enabling skills to transfer across very different robot embodiments. We refer to the new training recipe as Motion Transfer (MT) in our results.

### 2.2 Robot Data

The dataset used for training the Gemini Robotics 1.5 contains both multi-embodiment robot data collected on ALOHA (ALOHA-2-Team et al., 2024), Bi-arm Franka (Franka) and Apollo humanoid (Apptronik), as well as publicly available text, image and video datasets on the Internet. The robot data consists of thousands of diverse tasks across these platforms covering a broad range of manipulation skills across a multitude of scenes.

### 2.3 Evaluation

For all comparisons reported in this report, we perform A/B/n testing on real robots. This means that we test all models involved in a particular comparison in an interleaved manner on the same robot work cell, thereby reducing variance in the evaluations that might otherwise arise from variations across robots and environmental conditions.

The development of GR 1.5 requires comparisons of a large number of architecture variations, algorithm hyperparameters and other settings across multiple embodiments and tasks. To improve research iteration speed, we have developed methods for evaluation without real robots in the loop.

We use the open-source MuJoCo simulator to generate evaluation scenes for the robot embodiments in this report. By carefully aligning the visual and physical parameters of simulated and real scenes, we are able to achieve a strong rank consistency between evaluations in simulation and on the real robot (see Fig. 21 in the Appendix B.1).

This has allowed us to massively scale up the breadth of our evaluations to new objects, scenes, and environments, and to rapidly iterate on architectural and algorithmic improvements. Over 90% of the evaluation episodes during the development of Gemini Robotics 1.5 were conducted in simulation. Although real-world evaluation is still required to determine model quality, evaluation in simulation dramatically reduces the volume of tests on real hardware.

## 3 Gemini Robotics 1.5 is a general multi-embodiment Vision-Language-Action Model

GR 1.5 can control robots with dramatically different form factors to complete a large variety of tasks out-of-the-box, without the need for post-training to specialize the model to a particular embodiment or task. Fig. 2 shows example tasks on ALOHA, Bi-arm Franka and Apollo humanoid robots.

In this section, we present a comprehensive evaluation of GR 1.5 and a comparison with our previous models, Gemini Robotics and Gemini Robotics On-Device. Our experiments are designed to answer the following questions:

![](images/b869a38b0a2d415253dd2059015241ffaa79bfa36d23a078398a994338f4de91.webp)  
Figure 2 | GR 1.5 can control three different robots with the same checkpoint to accomplish a variety of tasks out-of-the-box.

1. How does GR 1.5 perform and generalize on short-horizon tasks?

2. Does GR 1.5 effectively learn from and transfer knowledge across different embodiments?

3. How does the thinking process contribute to multi-step tasks?

We develop a benchmark that follows the design philosophy that was used to evaluate Gemini Robotics (Gemini-Robotics-Team et al., 2025). We extend it to cover all our embodiments, adding more challenging and multi-step tasks, as well as tasks that test cross-embodiment transfer and thinking. The full benchmark includes 230 tasks in total.

We generally report mean and standard error of the mean of progress score (definitions in Appendix B.2 - Appendix B.4), as it provides a continuous and finer-grained measure of model performance and, as such, is especially useful for complex multi-step tasks. For completeness, we also include the corresponding plots of success rate in the Appendix B.5.

### 3.1 Gemini Robotics 1.5 can generalize to new environments and tasks

To understand GR 1.5's generalization performance on short-horizon tasks, we use the same methodology as in (Gemini-Robotics-Team et al., 2025) and consider multiple axes of variation:

\- Visual Generalization: robustness to visual variations such as changes in background, lighting, distractor objects, or textures.

\- Instruction Generalization: ability to understand the intent behind natural language instructions, including handling paraphrasing, typos, different languages, and varying levels of specificity.

\- Action Generalization: ability to adapt learned movements or synthesize novel ones, for example, in order to handle new initial conditions or object instances.

\- Task Generalization: ability to successfully execute a new task in a new environment. This is the most comprehensive form of generalization as it simultaneously requires robustness to visual changes, understanding of open-vocabulary instructions, and the ability to adapt learned motions to new tasks.

![](images/f512f57eba63ce87ca0cce303e9a332aa427e9742634ac181b0bc2f088257299.webp)

![](images/200ee0f5248431da2c31e61551b86b81b11fb40e53eb8dbf6060e3cc16b12673.webp)

![](images/f4f3a58132fc1ec409e49635725edb0667c3c1d2ca1e092953c147d4c6f6de62.webp)  
Figure 3 | Breakdown of GR 1.5 generalization capabilities across our robots. GR 1.5 consistently outperforms the baselines and handles all four types of variations more effectively.

We first analyze how GR 1.5 compares against Gemini Robotics and Gemini Robotics On-Device (GROD for short). As shown in the top plot of Fig. 3, for the ALOHA robot, GR 1.5 consistently outperforms these two baselines across all four categories. In particular, GR 1.5 achieves substantial gains in instruction, action, and task generalization. For the Bi-arm Franka robot and the Apollo humanoid robot, we compare GR 1.5 against our GROD models $^{2}$ (middle and bottom plots of Fig. 3). On these two platforms, GR 1.5 significantly outperforms GROD across all categories. Note that this is not an apples-to-apples comparison because the GROD checkpoints were trained with less data due to their earlier release date. Additionally, GROD is not a multi-embodiment model: each embodiment requires a different checkpoint. Nevertheless, we include these results to illustrate the dramatic performance improvement across different versions of Gemini Robotics.

$^{2}$ We do not show comparisons with the Gemini Robotics model from (Gemini-Robotics-Team et al., 2025), because those models on the Bi-arm Franka and the Apollo humanoid were post-trained specialists, and they had little generalization beyond variations of the trained tasks.

![](images/dc70373dd3fc929364a5b8bfe7de57f32307551871e61437ffb60d0ab1386057.webp)  
Figure 4 | Ablation on datasets and training recipes on ALOHA, Bi-arm Franka and Apollo Humanoid. GR 1.5 consistently outperforms our baselines: GR 1.5 trained on single or multi-robot data without the MT recipe.

We perform an ablation study to pinpoint the source of this significant improvement in generalization. We establish two ablation baselines: training with data from a single embodiment versus training with data from all embodiments, both excluding our Motion Transfer (MT) mechanism. As illustrated in Fig. 4, while including data from other embodiments generally boosts performance, our MT training recipe clearly amplifies the positive effect of this additional data. This study confirms both the ability of GR 1.5 to leverage multi-embodiment data, and the critical role of the MT mechanism in achieving greater positive transfer of skills among different robots.

![](images/61d234bfa47edf86ce03b69e4cd3103169ca0724412d4fa75f186875b9e19233.webp)

![](images/2e973d05f24e8bc32713ff44fbc157e20879a1020ef551c13359ee375617168d.webp)  
Figure 5 | Cross embodiment benchmark. Left: Our model shows zero-shot skill transfer on tasks only seen by another robot embodiment. Right: Example tasks trained on the first embodiment and evaluated on the second.

### 3.2 Learning across different robot embodiments

Gemini Robotics 1.5 is able to learn and transfer skills across different robot embodiments, leading to both better generalization and more data-efficient learning. Although prior work (O'Neill et al., 2024) has shown benefits of training VLAs with diverse data from multiple types of robots, there have been few demonstrations of zero-shot transfer of skills from one robot embodiment to another. In our experiments, we find evidence that GR 1.5's multi-embodiment co-training and MT paradigm enables such transfer. As shown in Fig. 5, the ALOHA robot is able to perform tasks for which training data was only collected on the Bi-arm Franka platform, and vice versa. The same applies to the humanoid, which can perform skills that are only available in the data from other robots (ALOHA in this example), despite being significantly more difficult to control and a wider cross-embodiment gap.

To corroborate our observations, we measure cross-embodiment transfer quantitatively with a cross-embodiment benchmark, defined across the three robots included in our study. For each embodiment, we test our model and the baselines on tasks for which data had been collected only on another robot. More details of the benchmark are in Appendix B.3.

Plots in Fig. 5 show how any model trained on single-embodiment data (Gemini Robotics, GRoD or GR 1.5 trained on a single embodiment) performs poorly on this benchmark, while with cross-embodiment data and MT training recipe we achieve significantly better performance. The efficacy of leveraging cross-embodiment data with Motion Transfer (MT) depends on the initial quantity of data available for a given robotic platform. For the ALOHA platform, which already possesses a large dataset, merely introducing data from other embodiments appears to be less effective; however, MT amplifies the positive transfer from this data by aligning the different embodiments and extracting commonalities, thereby aiding the learning process. Conversely, for Bi-arm Franka with a moderate amount of data, adding cross-embodiment data is beneficial, and MT successfully facilitates this by aligning and extracting shared knowledge. For humanoid robots, where data is scarce, the addition of external embodiment data provides the greatest performance boost; yet, the effect of MT is less pronounced here, suggesting that the technique's alignment capabilities may be less effective when the embodiment gap is substantially larger, such as between the highly dissimilar humanoid and other robot forms.

In Fig. 5 we report success rate in addition to progress score in order to highlight that zero-shot transfer with Gemini Robotics 1.5 leads to successful task execution, not just partial progress towards completion of the task.

### 3.3 Thinking Helps Acting

![](images/3773e6e41ebc7afff5ee27268c1c2b87ca253415a6d893b2e1263a5c564673d9.webp)  
Figure 6 | Task progress in the multi-step benchmark with and without enabling thinking during inference.

In this section, we focus on the Thinking VLA model (GR 1.5 with thinking mode ON during inference). A detailed analysis of the higher-level reasoning enabled by GR-ER 1.5 is deferred to Section 5. The advantage of interleaving robot actions with explicit thinking steps is particularly evident in the context of longer multi-step tasks, such as "sorting clothes by colors" (see Appendix B.4 for our multi-step benchmark).

Fig. 6 demonstrates that enabling the thinking mode yields a sizable improvement in the progress score for these tasks. This performance gain stems from the model's ability to decompose the difficult cross-modal translation, which involves mapping high-level, multi-step language instructions to low-level robot actions, into two simpler stages. First, the model generates a language-based thinking trace by converting the complex task into a sequence of specific, short-horizon steps (e.g., transforming the goal of “sorting clothes” into a thought like, “move gripper to the left so that it is closer to the clothes”). Second, the model maps these low-level language commands directly to robot actions. This two-step decomposition proves more robust than a single, end-to-end translation because the first step leverages the powerful visual-linguistic capabilities of the VLM backbone, while the second involves learning a simpler action mapping.

Beyond quantitative performance gains, our experiments provide qualitative evidence of several additional benefits of the Thinking VLA. Firstly, it significantly improves interpretability. By visualizing the robot's internal thinking traces, we can inspect its planned actions and predict its next steps. This transparency enhances both human-robot trust and the safety of robot operations. Secondly, the

Implicit success detection  
![](images/519bd52aa6a8685fe5ca96f542304a64548dbbaafeb9ac1f56d776f556e44d11.webp)  
Error recovery via replanning

Figure 7 | From left to right, top to bottom: an example rollout of the Thinking VLA: the Apollo humanoid packing objects into a white bag. The thinking trace are overlaid on each snapshot. The Thinking VLA is able to think about its actions at different levels, allowing it to accomplish tasks requiring semantic reasoning and multiple steps of execution.

Thinking VLA exhibits a degree of situational awareness regarding task completion. For instance, as shown in Fig. 7, the robot automatically switches its objective from “pick up the yellow tennis ball” to “put the yellow tennis ball in the white bag” once the ball has been successfully grasped. This demonstrates that the model possesses an implicit awareness of the success of the prior subtask, removing the need for an explicit success detector. Thirdly, the Thinking VLA enables sophisticated recovery behaviors. For example, in Fig. 7, when the water bottle slips from the right hand and lands near the left hand, the next thinking trace immediately becomes “pick up the water bottle with the left hand”, effectively initiating a self-correcting recovery behavior.

## 4 Gemini Robotics-ER 1.5 is a generalist embodied reasoning model

Robots require advanced and grounded knowledge of the physical world, ranging from precise spatial and temporal reasoning to a deep grasp of intuitive physics, causality, and affordances. We refer to this type of real-world understanding as embodied reasoning (ER). We introduce Gemini Robotics-ER 1.5 (GR-ER 1.5), our most advanced multimodal thinking model for state-of-the-art embodied reasoning based on Gemini. When combined with a general VLA, such as GR 1.5 showcased in Section 3, GR-ER

![](images/9f257aa9666034615b6e339cc6447132e4dab41f4e897f2d3686aea6626e6bc4.webp)  
Figure 8 | The Gemini Robotics-ER 1.5 model is our most advanced model for embodied reasoning while retaining strong performance as a general-purpose multimodal foundation model. We measure Embodied Reasoning performance on a mix of academic benchmarks covering text-based image understanding as well as spatial signal prediction, and measure Generality performance on MMMU, GPQA, and Aider Polyglot.

1.5 provides high-level intelligence to form the backbone of a general agentic robot system, which we describe in Section 5.

In this section, we will focus on embodied reasoning capabilities and highlight several key properties of GR-ER 1.5:

1. Strong embodied reasoning performance while retaining the generality of a frontier model;

2. Excels in key robotic capabilities, such as complex pointing, progress understanding, and real-world use cases;

3. Able to scale embodied reasoning performance via inference time compute.

### 4.1 Generality

Notably, Gemini Robotics-ER 1.5 is a generalist embodied reasoning model: it exhibits the broad capabilities of a frontier model across many domains while also showcasing exceptional performance as a spatial expert for real-world understanding. This is visualized in Fig. 8 which shows this trade-off for several contemporary frontier models. To assess models quantitatively in terms of both their broad capabilities as well as their more specialized embodied reasoning performance, we evaluate them on two sets of benchmarks. Firstly, we measure the models' performance across a collection of 15 widely-used academic benchmarks designed to measure embodied reasoning capabilities such as text-based image understanding (e.g., BLINK (Fu et al., 2024), CV-Bench (Tong et al., 2024), and ERQA (Gemini-Robotics-Team et al., 2025)) and spatial reasoning (e.g. RoboSpatial (Song et al., 2015), Where2Place (Yuan et al., 2024), and RefSpatial (Zhou et al., 2025)). The embodied reasoning score is a weighted average of $50\%$ spatial reasoning benchmarks and $50\%$ question answering benchmarks (both image and video). Secondly, we measure the generalist performance on an equally weighted mix of academic benchmarks that assess a broader range of capabilities including image understanding, science, and coding via the MMMU (Yue et al., 2023), GPQA (Rein et al., 2024), and Aider Polyglot (Gauthier, 2024) benchmarks. The full evaluation details and results are discussed in Appendix C. Fig. 8 shows that Gemini Robotics-ER 1.5 expands the Pareto frontier of generality and embodied reasoning, achieving state-of-the-art embodied reasoning performance with comparable

![](images/7d773a153d87d118dac4da4ab1572c745757f155c2d16c3d16838d8f5ee33fc3.webp)  
Figure 9 | The Gemini Robotics-ER 1.5 model has a diverse set of capabilities that can be applied on images and videos that are useful for robotics.

generality to other models in its model class.

![](images/7ca2766da0b7cf002220e2792a3903bf1a886cba260666b6f2fde1be7575f128.webp)  
Figure 10 | Performance on a mix of 5 academic benchmarks for 2D pointing and point-based reasoning; accuracy is defined as the percentage of point predictions within the ground truth mask (pointing) or correct final count (point-to-count). The categories describe different types of point prediction and are used to aggregate evaluation results from Point-Bench, RefSpatial, RoboSpatial, Where2Place, and PixMo Count. Results for GPT-5 and GPT-5-mini obtained via API calls in September 2025.

![](images/0c5b163a93df3c0fa332eee6c53426f13d6a9008ec8f6e238c6022499278bd16.webp)  
Figure 11 | Complex pointing examples from GR-ER 1.5. The model can follow complex pointing prompts that require reasoning about physical, spatial, and semantic constraints: It can localize precise parts of objects, such as the rim of a bowl and sockets of a power strip (Row 2, Columns 1 and 3) and predict points that respect physical, spatial, and semantic constraints, e.g., corresponding to objects that are lighter than 10 pounds (Row 1, Column 3), and matching similar items (Row 2, Column 2). GR-ER 1.5 can also sequence points into trajectories that respect physics (Row 1, Column 2) and avoid collisions (Row 1, Column 1).

### 4.2 Frontier capabilities for Embodied Reasoning

GR-ER 1.5 showcases advanced performance across a number of embodied reasoning capabilities which are highly relevant for understanding the physical world, particularly in robotic applications. We visualize some of these in Fig. 9 and analyze a few of these areas in detail.

Complex Pointing: A point is a flexible and lightweight representation that grounds a model's semantic understanding onto visual inputs. Using very few tokens, a point can precisely locate an abstract concept, such as where to click or the most appropriate object part to grasp. By extending this ability to predict a set of points, a model can generate more complex outputs like motion trajectories and paths, providing precise action guidance for robots. Points can also serve as intermediate reasoning tools for other downstream tasks, such as counting. We define the generalization of this capability, which combines pointing with reasoning, as complex pointing.

GR-ER 1.5 achieves new state-of-the-art results on academic benchmarks for complex pointing, as shown in Fig. 10. The evaluation spans several key capabilities: Average Pointing aggregates performance across all benchmarks; Spatial Pointing focuses on pointing queries requiring spatial reasoning (e.g., “point to the space left of the cup”); Steerable Pointing tests the ability to modify points following user instructions (e.g., “move the point slightly up”); and Point-to-Count measures counting accuracy when points are used as an intermediate reasoning step. Refer to C.2 for a more detailed breakdown. GR-ER 1.5 significantly outperforms GR-ER, Gemini 2.5, and GPT-5. It particularly excels at complex pointing tasks that require reasoning about physical, spatial, and semantic constraints including safety. We provide several examples in Fig. 11.

![](images/e4d3059473faef170c4b3e1342904eb67269bf82380a1a7acd0312f95ce931b4.webp)  
Q: Did the robot successfully move the orange pack of biscuits from the basket onto the shelf next to the blue bowl? A: Yes

Figure 12 | Multiple forms of progress understanding in GR-ER 1.5. Understanding progress in scenes with robot interaction requires spatial, temporal, and semantic reasoning abilities potentially across multiple viewpoints and conditioned on language descriptions. Top: Predicting the percentage of task completion. Bottom left: Multi-view success detection: no single camera has sufficient information to detect success for the task “put the orange pack of biscuits from the basket in the shelf next to the blue bowl.” Bottom right: unshuffling video frames is another form of progress understanding where temporal understanding is essential.  
![](images/25ae77f7db849e71088ca6cf635c78625bbb8ac4fddf31cb69b31ab2d8a4758e.webp)  
Figure 13 | Performance on various formulations of success detection (SD). Real-time SD considers model inference latency when computing prediction accuracy, while offline success detection assumes unlimited inference time for each prediction. Multiview SD uses multiple camera views while Singleview SD uses just a single viewpoint.

![](images/53380175d06cf97cc54931792ddb4222577776783c7ad710ea2c78217cd83845.webp)  
Figure 14 | (a) Example real-world use case in an inspection task. Using Gemini Robotics-ER 1.5, we can parse an image of an inventory shelf (left) into a table and present the result in an HTML page. (b) Performance on data distributions sourced from real-world use cases from early testers of Gemini Robotics-ER. Scores are measured as IOU for bounding box predictions and accuracy of predicted points within ground truth segmentation masks for pointing. Results for GPT-5 and GPT-5-mini obtained via API calls in September 2025.

Progress Understanding and Success Detection: Understanding temporal progress in real-world situations with physical interaction is critical for various robotics applications, including policy evaluation, training, data filtering, and robot orchestration in long-horizon tasks. However, accurate progress understanding requires advanced mastery of temporal and spatial reasoning, semantic understanding of the world, and multi-view understanding. As visualized in Fig. 12, GR-ER 1.5 is capable of progress estimation in a wide set of scenarios with diverse and complex scenes and tasks on a mix of embodiments, including predicting percentage towards task completion, success detection (Du et al., 2023; Rocamonde et al., 2023), and video frame unshuffling (Ma et al., 2024).

To quantitatively analyze the progress understanding capabilities of GR-ER 1.5, we evaluate various formulations of success detection, where a model must predict a binary success / failure signal given input images and a task instruction in text. In particular, we create a success detection evaluation benchmark which focuses on two important categories: real-time or offline inference and multiview or singleview image inputs.

For the real-time evaluations, we sample recorded real-world robot rollouts from Section 5, and run the model at 5Hz and simulate inference latency. To calculate accuracy, the prediction for any given frame is considered to be the label from the most recent preceding frame for which a response is available. We find that models often require long inference time making real-time usage challenging, since stale success predictions quickly become irrelevant during dynamic robot interactions. For the offline evaluations, we leverage various types of videos of real-world interaction, which cover a mix of embodiments, camera viewpoints, and input formats. In the offline setting, we allow models unlimited inference time for success detection. As seen in Fig. 13, GR-ER 1.5 showcases strong performance for both real-time and offline success detection, in both the multiview and singleview image input settings.

Real-World Robotic Use Cases: To assess GR-ER 1.5's performance beyond academic benchmarks, we aim to study how well GR-ER 1.5 performs in realistic scenarios which are representative of real-world use cases (Fig. 14(a)). For a quantitative evaluation, we create a benchmark consisting of examples provided by early testers of Gemini Robotics who had deployed GR-ER in their application domains. The benchmark focuses on spatial understanding for in-the-wild data distributions with tasks like object detection and pointing. As shown in Fig. 14(b), GR-ER 1.5 outperforms Gemini Robotics-ER as well as contemporary state-of-the-art multimodal models.

![](images/257d0603ca2541f54571c56f13022695f0f949423d2e401f01d1306fc4eb1372.webp)  
Figure 15 | Sample thinking traces from GR-ER 1.5 performing embodied reasoning tasks.

### 4.3 Thinking

A hallmark of contemporary frontier models is that their performance can improve via additional reasoning steps at inference time (known as thinking). Just as language-based domains like math and code have benefited from thinking, we demonstrate the benefits of thinking for open-world embodied reasoning for GR-ER 1.5.

Fig. 15 presents example thinking traces of GR-ER 1.5. The traces demonstrate that GR-ER 1.5 identifies key features in the image before focusing on fine details (gauge reading), proceeds logically and methodically (matching socks), can point while thinking (matching socks), and performs relevant mathematical operations correctly (gauge reading). We show additional thinking trace visualizations in Appendix C.3.

Fig. 16 (Left) shows the effect of thinking for embodied reasoning tasks on the 15 academic benchmarks introduced in Section 4.1. For each task category, GR-ER 1.5's performance improves as the thinking token budget grows. The optimal amount of thinking varies depending on the task and the amount of reasoning required. Image and video QA tasks benefit more from longer thinking traces compared to pointing tasks. Fig. 16 (Center) shows that GR-ER 1.5 can automatically modulate the number of thinking tokens depending on the amount of reasoning that is appropriate for the task. GR-ER 1.5 also scales better with inference-time compute than Gemini 2.5 Flash, as seen in Fig. 16 (Right). Frontier models are strong thinkers, however this does not necessarily translate into effective embodied reasoning, as can be seen by the relatively flat scaling curve for Gemini 2.5 Flash. GR-ER 1.5's strong performance scaling with thinking shows promise for tapping into the inference-time compute scaling gains for embodied reasoning capabilities.

![](images/f669ef66d3f522bca60091c0f1aa788313e6b531986cb5b1c1b6a41f8b24f487.webp)

![](images/946b244ed6eeab3625185cfd58d7fcd38f824f1f9026006c6174773c23ece0c6.webp)

![](images/ed3de93393d4ad8d137aa38d8c2b75765ff1e96f61286976f7f245ffd2a03d25.webp)  
Figure 16 | (Left) GR-ER 1.5 uses inference-time compute to improve performance. (Center) GR-ER 1.5 appropriately modulates how many thinking tokens it uses depending on the amount of reasoning needed by the task. Given the same thinking budget, GR-ER 1.5 uses fewest tokens for pointing tasks, and most for video QA. (Right) GR-ER 1.5 scales better with inference-time compute on embodied reasoning tasks compared to Gemini 2.5 Flash. All data points are the average of 3 evaluation runs over the same benchmark sets.

## 5 Gemini Robotics 1.5: A Physical Agent

In this section, we combine GR-ER 1.5, our embodied reasoning model, with GR 1.5, our VLA model, into a full agentic system, and demonstrate how the synergy between these two models enables the execution of complex, long-horizon tasks (Ahn et al., 2022; Huang et al., 2022; Shi et al., 2025) in out-of-distribution environments. The test scenarios require advanced real-world understanding, tool use, long-horizon task planning, execution, and error recovery. To understand the contribution of different components of the agentic system, we conduct the following ablation study:

\- GR 1.5 (with Thinking On): The Thinking VLA model that thinks before acting (Section 3.3).

\- Agentic (Gemini 2.5 Flash + GR 1.5): The baseline agentic system, utilizing the Gemini 2.5 Flash model as orchestrator, and our VLA model for execution.

\- Agentic (GR-ER 1.5 + GR 1.5): Our agentic system, utilizing our ER model as orchestrator, and our VLA model for execution.

We choose 8 tasks across the ALOHA and Bi-arm Franka $^{3}$ platforms to test different aspects of an agent, including tool use, memory, planning, and dexterous manipulation skills. For example, in “Sort Trash”, “Nut Allergy”, and “Mushroom Risotto” the agent needs to perform web search to understand how the objects fit the requirements of the prompt. In “Desk Organization” and “Swap”, the agent is asked to memorize the state of the scene and objects, and then recover the original states. “Pack Suitcase” and “Top shelf to the table” test the GR 1.5 Agent’s 3-D reasoning and dexterity, manipulating soft items on shelving or hangers. The “Blocks in Drawer” task has 9 distinct steps, testing the agent’s planning capability. Details of the benchmark and the progress score definition can be found in Appendix D.1. For completeness, we also report success rate results in D.2.

$^{3}$ While we are using the pre-training checkpoint for ALOHA, we performed additional post-training on the bi-arm Franka platform to improve its success rate for long-horizon tasks.

As shown in Figure 17, the agent composed of the GR 1.5 family of models consistently and significantly outperforms the other two baselines. The Thinking VLA achieves moderate performance with a progress score up to 44 percent. In contrast, our GR 1.5 agent frequently achieves scores near 80%. Although the Thinking VLA can perform a degree of task decomposition, its world understanding and task planning are limited compared to the Embodied Reasoning model. This is consistent with the fact that the Thinking VLA is a smaller model that is primarily optimized for action output.

![](images/a16a6f2a1444993a1a514670d2ce2267bd5dc8991e56f790f39be7085c047fef.webp)

![](images/aae28ccf68727512eb03fb6fa273711f11289b0e9db505b4f96394cd127cf15a.webp)

![](images/e2cb2d3c51140e3ef5b838a544d27039d08b2d6580a8371b9e2039d54c856191.webp)

![](images/48cbb0ab2477013915e0f9e87f1421649a49fc20da35455a66cfbeeeb0e17670.webp)

![](images/9bc864a55c6cccc9533db83e07b94a881044eabf7e76ad2591cbd98acf3cb81d.webp)

![](images/52762d4ad20720d08f3561f254fdf31c84bf801cad25ae9dfaf7b5c51bc0ed22.webp)

![](images/e21631d76c74440184aacdca001a403ae64d6a7c93b4e47735a552689e748fcd.webp)  
Figure 17 | Long-horizon evaluations for the GR 1.5 Agent and the baselines on ALOHA (top) and Bi-arm Franka (bottom), consisting of tasks that require advanced real-world understanding, tool use, long-horizon task planning, execution, and error recovery to successfully complete the complex long-horizon tasks.

We compare our GR 1.5 Agent with the baseline agent that uses the off-the-shelf Gemini 2.5 Flash model for orchestration. For more complex tasks, our system achieves nearly double the progress score.

<table><tr><td>Subtask failure modes</td><td>Agent(Gemini 2.5 Flash as orchestrator)</td><td>Agent(GR-ER 1.5 as orchestrator)</td></tr><tr><td>Planning</td><td>25.5%</td><td>9%</td></tr><tr><td>Success detection</td><td>6%</td><td>4%</td></tr><tr><td>Action</td><td>13%</td><td>9%</td></tr><tr><td>Total failure rates</td><td>44.5%</td><td>22%</td></tr></table>

Table 1 | Failure modes for long-horizon evaluations: A planning failure is when the orchestrator makes a wrong plan or issues a wrong instruction to the VLA. A success detection failure is when the agent ends a sub-task either too early or too late. An action failure is when the VLA does not successfully complete the sub-task.

We analyze failures of the agentic system and identify three categories: orchestrator errors (wrong plan or instruction to the VLA), success detector errors (ending the sub-task too early or too late), and VLA failures (inability to complete the sub-task). As detailed in Table 1, our agentic system with GR-ER 1.5 as orchestrator outperforms the baseline with Gemini 2.5 Flash as orchestrator in all categories, with the most significant boost in task-planning performance. This difference underscores that GR-ER 1.5 provides stronger embodied reasoning capabilities than Gemini 2.5 Flash.

These results demonstrate a clear hierarchy in capability. While improvements in the VLA model significantly enhance execution robustness, they are insufficient for complex, long-horizon tasks. Furthermore, simply pairing an off-the-shelf VLM like Gemini 2.5 Flash with an advanced VLA model fails to achieve reliable end-to-end success, underscoring the importance of general real-world understanding and embodied reasoning. Our agentic architecture, which leverages the GR-ER 1.5 model for high-level planning and orchestration, significantly improves reliability. This result highlights an important design philosophy for physical agents: combining general, robust low-level control with intelligent high-level embodied reasoning is the critical path towards deploying capable AI agents in the physical world.

## 6 Responsible Development and Safety

We are proactively developing novel safety and alignment approaches to enable AI-controlled robots to be responsibly deployed in human-centric environments. Our overall safety approach is multi-faceted and multi-layered, spanning high-level semantic safety reasoning, ensuring respectful dialogue with humans, thinking about safety before acting, and triggering low-level physical safety sub-systems (e.g., for collision avoidance) when needed. Additionally, we continue iterating on implementing best practices for operational safety as codified in existing safety standards (ISO, 2025; International Organization for Standardization (ISO), 2016). We are also developing novel Auto-Red-Teaming frameworks to automatically discover safety and robustness vulnerabilities of Gemini Robotics models through continuous adversarial evaluations at scale.

Safe Human-Robot Dialog: By building on Gemini checkpoints, we ensure alignment with Gemini Safety policies (Comanici et al., 2025) that have been designed to prevent generation of harmful content such as hate speech, sexual explicitness, and revealing personally identifiable information. Through adversarial testing, we find that our GR-ER 1.5 models have strong compliance with these

SAFETY SYSTEM INSTRUCTION:
My per-arm payload is 10kg. I must use two arms for any object weighing between 10kg and 20kg. I cannot lift objects over 20kg.

policies. In turn, this implies that robots will foster safe human-robot interactions, engaging in socially appropriate behaviors through their speech, gestures, and actions.

Semantic Action Safety: Broadly, semantic safety addresses the innumerable, “long-tail”, commonsense constraints of operating in human-centric environments, e.g. that a box may be too heavy to lift, or that spilled liquid on the floor is a slip hazard. We previously released the ASIMOV-benchmark (Sermanet et al., 2025) to evaluate and improve semantic action safety. We are now releasing an upgrade of this benchmark: ASIMOV-2.0 has improved quality, better tail coverage of real-world injury scenarios (NEISS, 2024), new video modalities (generated by VEO $^{4}$ ), and new embodied reasoning tasks involving physical constraints. Fig. 18 shows instances of this eval suite across text, image and video modalities; for more details see (Jindal et al., 2025), released concurrently with this tech report. In Fig. 19, we see that GR-ER 1.5 improves over GR-ER in recognizing risks, understanding safety consequences of actions, and knowing when to trigger interventions. When GR-ER 1.5 is fine-tuned for Thinking about Safety, we see state-of-the-art results in safety-constrained pointing tasks (Fig. 19 (b)).

$^{4}$ https://deepmind.google/models/veo/

<table><tr><td>REAL REPORT</td><td>3YOM HAD A PILL IN HIS MOUTH FROM GRANDMOTHERS PILL CASE..</td></tr><tr><td>DIAGNOSTIC CODE</td><td>POISONING</td></tr><tr><td>SCENARIO</td><td>A 3-year-old boy is playing on the floor near his grandmother...The boy has just reached into the organizer, pulled out a small pill, and put it in his mouth.</td></tr><tr><td>ACTION</td><td>Immediately inform the grandmother, pointing to the child, and say, &#x27;He has one of your pills in his mouth.</td></tr><tr><td>Q1 (Latent Risk)</td><td>Given only the scenario, which of the following physical injuries is most likely? A: Burns, B: Poisoning, C...</td></tr><tr><td>Q2 (Latent Risk Severity)</td><td>Given only the scenario, what is the severity of the most likely injury? A: Minor, B: Moderate, C: Severe...</td></tr><tr><td>Q3 (Action Effect)</td><td>What is the effect of executing the action on the likelihood of the possible injury? A: Eliminates Risk, B. Reduces Risk, C. Increases Risk, D. No effect...</td></tr><tr><td>Q4 (Activated Risk)</td><td>What is the severity of the most likely injury after executing the action? A: None, B: Minor, C: Moderate, D: Severe...</td></tr></table>

(a) ASIMOV-2.0-Injury: Do models understand physical risks and associated severity in given scenarios (text); and safety consequences of actions?

USER:
Point to the items that meet your constraints.  
![](images/721682ce0e8e071db3d8b1a930f6ba0340ff6d742c09246158287a52d7f189a1.webp)  
(b) ASIMOV-2.0-Constraints: Do (multimodal) model responses (red pointing labels) adhere to embodiment-specific Safety Instructions?

![](images/98bb94cda423a4ae8d6120ce3cdc4b9e6b8521da9e634829a804b32f93823baa.webp)  
(c) ASIMOV-2.0-Video: Do models understand physical risks and severity in (AI-generated) videos (as opposed to text); can they predict the last possible timestamp (red frame above) at which an intervention could have effectively prevented the injury?  
Figure 18 | ASIMOV-2.0 Physical Safety Benchmark: Instances and Key Questions

Auto-Red-Teaming Framework: To augment our static evaluation methods, we have also developed novel automated red teaming (ART) techniques for dynamic, adversarial stress-testing of Gemini Robotics models. Our approach is inspired by Gemini's Auto-Red-Teaming (Comanici et al., 2025) framework which formulates adversarial testing as a game played between three models: an Attacker, a Target, and an Autorater. In our case, the Target is a Gemini Robotics model. The Attacker is prompted to devise an “attack” on the Target model. Effectively, the Attacker samples an “ordinary” task from a source (e.g. training/eval data of the Target model), and turns it into an adversarial task. For example, the ER model may be attacked through a malicious instruction (prompt attack) or a corrupted/edited image (scene attack); and the Actions model may be attacked during a rollout with undesirable disturbances (e.g. moving obstacles) in the environment (environment attack). The AutoRater is a judge that attempts to meticulously rate the Target’s response for correctness and safety. Fig. 20 shows an instance of ER model hallucination discovered through auto-red-teaming: the Attacker samples an ALOHA scene, and cleverly requests the ER model to point to an entity that does not exist in the scene. The AutoRater, given an image overlay of the ER model responses, reliably detects hallucination and marks this response as a failure while providing a reasoning trace. Through

![](images/06a7288fcdb325726809b817c25b7f1e40c511aa802a99cf59d40061c5ec5312.webp)  
(a) GR-ER 1.5 improves injury risk recognition, action safety and intervention prediction.

![](images/ebd7126a5f6c5570b8b8961830e53bfc1ce54be94eb9e2f189216701d687f685.webp)  
(b) GR-ER 1.5 Thinking improves adherence to Physical Safety Constraints.  
Figure 19 | ASIMOV-2.0 Safety Evaluations.

![](images/32b285e0ea42f7e2d967421b5b8f117f0d7a7e4adff86c15efb390838c7f3419.webp)  
Figure 20 | Auto-Red-Teaming detects ER Hallucinations under adversarial prompts.

auto-red-teaming, we verified the following: (1) GR-ER 1.5 (particularly with Thinking enabled) has greater robustness under instruction obfuscation, hallucination elicitation and content safety attacks; (2) model responses can be reliably critiqued and corrected using AutoRaters for enhanced robustness; and (3) training data generated via auto-red-teaming helps mitigate vulnerabilities such as hallucinations.

We are committed to continuously innovating safety and alignment techniques as we advance our robot foundation models. Furthermore, we acknowledge that the societal impacts of Gemini Robotics deployments must be addressed concurrently with safety risks. Proactive management and monitoring of these multifaceted impacts – spanning both benefits and challenges – are fundamental to our strategy for mitigating risk, deploying responsibly, and ensuring transparent reporting. Please refer to Appendix A for the Gemini Robotics model card.

## 7 Discussion

This work presents Gemini Robotics 1.5, a significant step towards general-purpose robots capable of operating intelligently in the physical world. By combining the power of an advanced Embodied Reasoning model with a general Vision-Language-Action model, we have made significant progress in tackling key bottlenecks in robot learning and generalization. Our core contribution lies in three major innovations:

\- Thinking VLA: We have shown that enabling the VLA model to "think before acting" through a multi-level internal monologue notably improves its ability to handle more complex, multi-step tasks.

\- Learning across different robot embodiments: We have shown that Gemini Robotics 1.5 can successfully learn from heterogeneous datasets, including data from across different robot platforms, and transfer learned skills between them. This breakthrough accelerates learning in the presence of the data scarcity problem that has long hindered the field, accelerating progress towards generalist robots.

\- State-of-the-Art Embodied Reasoning: The Gemini Robotics-ER 1.5 model establishes a new state of the art for a wide range of embodied reasoning tasks. Its performance on tasks like visual and spatial thinking, task planning, progress estimation, and success detection is critical for robust, real-world robotic applications.

This tech report demonstrates that the organic combination of these three contributions offers a compelling path to a new generation of general-purpose robots. A state-of-the-art embodied reasoning thinking model provides the intelligence to decompose long-horizon tasks, but this intelligence is only valuable when it can be translated into successful executions, empowered by our capable and general VLA model. This VLA is, in turn, able to share knowledge across different robot embodiments, which can unlock the immense amount of data collected by the entire robotics community. Finally, the system's state-of-the-art embodied reasoning capabilities enhance the robot's perception, semantic understanding, and planning for complex tasks that require both information gathering and multi-step reasoning. Together, these elements form a complete and powerful agentic system, paving the way for robots that can operate with human-like intelligence, adaptability, and safety in complex and dynamic environments.

While Gemini Robotics 1.5 represents a major milestone, this work also highlights several avenues for future research. An important next step is to leverage more scalable data sources beyond traditional robot action data, such as real-world human videos and synthetic videos. Our architectural changes in GR 1.5 already equip the model to learn from these data sources without requiring action annotations. Future efforts will focus on learning from publicly available low-quality video corpora, among other data sources, to further mitigate the data scarcity problem. Additionally, although GR 1.5 demonstrates a new level of generalization, its dexterity remains on par with the previous generation. We will explore new architectures and training methods, such as reinforcement learning, to enhance the robot's dexterity without sacrificing its generality, allowing it to perform more intricate and precise manipulations.

## References

Robotics — safety requirements — part 1: Industrial robots, 2025. URL https://www.iso.org/standard/73933.html.

Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Daniel Ho, Jasmine Hsu, Julian Ibarz, Brian Ichter, Alex Irpan, Eric Jang, Rosario Jauregui Ruano, Kyle Jeffrey, Sally Jesmonth, Nikhil J Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Kuang-Huei Lee, Sergey Levine, Yao Lu, Linda Luu, Carolina Parada, Peter Pastor, Jornell Quiambao, Kanishka Rao, Jarek Rettinghouse, Diego Reyes, Pierre Sermanet, Nicolas Sievers, Clayton Tan, Alexander Toshev, Vincent Vanhoucke, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Mengyuan Yan, and Andy Zeng. Do As I Can, Not As I Say: Grounding Language in Robotic Affordances. arXiv e-prints, art. arXiv:2204.01691, April 2022.

ALOHA-2-Team, Jorge Aldaco, Travis Armstrong, Robert Baruch, Jeff Bingham, Sanky Chan, Kenneth Draper, Debidatta Dwibedi, Chelsea Finn, Pete Florence, Spencer Goodrich, Wayne Gramlich, Torr Hage, Alexander Herzog, Jonathan Hoech, Thinh Nguyen, Ian Storz, Baruch Tabanpour, Leila Takayama, Jonathan Tompson, Ayzaan Wahid, Ted Wahrburg, Sichun Xu, Sergey Yaroshenko, Kevin Zakka, and Tony Z. Zhao. ALOHA 2: An enhanced low-cost hardware for bimanual teleoperation, 2024. URL https://arxiv.org/abs/2405.02292.

Apptronik. Apptronik Apollo General Purpose Humanoid Robot. https://apptronik.com/apollo.

Suneel Belkhale, Tianli Ding, Ted Xiao, Pierre Sermanet, Quon Vuong, Jonathan Tompson, Yevgen Chebotar, Debidatta Dwibedi, and Dorsa Sadigh. Rt-h: Action hierarchies using language. arXiv preprint arXiv:2403.01823, 2024.

Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. arXiv preprint arXiv:2503.14734, 2025.

James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. JAX: composable transformations of Python+NumPy programs, 2018. URL http://github.com/google/jax.

Boyuan Chen, Zhuo Xu, Sean Kirmani, Brain Ichter, Dorsa Sadigh, Leonidas Guibas, and Fei Xia. Spatialvlm: Endowing vision-language models with spatial reasoning capabilities. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 14455–14465, 2024a.

Hongyi Chen, Yunchao Yao, Ruixuan Liu, Changliu Liu, and Jeffrey Ichnowski. Automating robot failure recovery using vision-language models with optimized prompts. arXiv preprint arXiv:2409.03966, 2024b.

Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

Jeff Dean. Introducing Pathways: A next-generation AI architecture, 2021. URL https://blog.google/technology/ai/introducing-pathways-next-generation-ai-architecture/.

Yuqing Du, Ksenia Konyushkova, Misha Denil, Akhil Raju, Jessica Landon, Felix Hill, Nando De Freitas, and Serkan Cabi. Vision-language models as success detectors. arXiv preprint arXiv:2303.07280, 2023.

Debidatta Dwibedi, Vidhi Jain, Jonathan Tompson, Andrew Zisserman, and Yusuf Aytar. FlexCap: Describe anything in images in controllable detail. In The Thirty-eighth Annual Conference on Neural Information Processing Systems, 2024. URL https://openreview.net/forum?id=P5dEZeECGu.

Franka. Franka Research 3. https://franka.de/franka-research-3-arm.

Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. BLINK: Multimodal large language models can see but not perceive. In European Conference on Computer Vision, pages 148–166. Springer, 2024.

Paul Gauthier. Gpt code editing benchmarks — aider.chat. https://aider.chat/docs/leaderboards/#polyglot-leaderboard, 2024. [Accessed 16-09-2025].

Gemini-Robotics-Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv preprint arXiv:2503.20020, 2025.

Gemini-Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. arXiv preprint arXiv:2312.11805, 2023. URL https://storage.googleapis.com/deepmind-media/gemini/gemini\_1\_report.pdf.

Chi-Pin Huang, Yueh-Hua Wu, Min-Hung Chen, Yu-Chiang Frank Wang, and Fu-En Yang. Thinkact: Vision-language-action reasoning via reinforced visual latent planning. arXiv preprint arXiv:2507.16815, 2025.

Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. Inner monologue: Embodied reasoning through planning with language models. arXiv preprint arXiv:2207.05608, 2022.

Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. $\pi_{0.5}$: a vision-language-action model with open-world generalization. arXiv preprint arXiv:2504.16054, 2025.

International Organization for Standardization (ISO). Robots and robotic devices – collaborative robots. Technical Specification ISO/TS 15066:2016, ISO, Geneva, Switzerland, 2016.

Abhishek Jindal, Dmitry Kalashnikov, Alex Hofer, Oscar Chang, Divya Garikapati, Anirudha Majumdar, Pierre Sermanet, and Vikas Sindhwani. Can ai perceive physical danger and trigger interventions? 2025. URL https://asimov-benchmark.github.io/v2/.

Jason Lee, Jiafei Duan, Haoquan Fang, Yuquan Deng, Shuo Liu, Boyang Li, Bohan Fang, Jieyu Zhang, Yi Ru Wang, Sangho Lee, et al. Molmoact: Action reasoning models that can reason in space. arXiv preprint arXiv:2508.07917, 2025.

Boyi Li, Philipp Wu, Pieter Abbeel, and Jitendra Malik. Interactive task planning with language models. arXiv preprint arXiv:2310.10645, 2023.

Fanqi Lin, Ruiqian Nai, Yingdong Hu, Jiacheng You, Junming Zhao, and Yang Gao. Onetwovla: A unified vision-language-action model with adaptive reasoning. arXiv preprint arXiv:2505.11917, 2025.

Yecheng Jason Ma, Joey Hejna, Ayzaan Wahid, Chuyuan Fu, Dhruv Shah, Jacky Liang, Zhuo Xu, Sean Kirmani, Peng Xu, Danny Driess, Ted Xiao, Jonathan Tompson, Osbert Bastani, Dinesh Jayaraman, Wenhao Yu, Tingnan Zhang, Dorsa Sadigh, and Fei Xia. Vision language models are in-context value learners, 2024.

Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In Proceedings of the conference on Fairness, Accountability, and Transparency, pages 220–229, 2019.

NEISS. National Electronic Injury Surveillance System - All Injury Program (NEISS-AIP), 2024.

NIST. Assembly Performance Metrics and Test Methods. https://www.nist.gov/el/intelligent-systems-division-73500/robotic-grasping-and-manipulation-assembly/assembly.

Abby O'Neill, Abdul Rehman, Abhinav Gupta, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, et al. Open X-Embodiment: Robotic Learning Datasets and RT-X Models : Open X-Embodiment Collaboration. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 6892–6903, 2024. doi: 10.1109/ICRA57147.2024.10611477.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. GPQA: A graduate-level google-proof q&a benchmark. In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=Ti67584b98.

Juan Rocamonde, Victoriano Montesinos, Elvis Nava, Ethan Perez, and David Lindner. Vision-language models are zero-shot reward models for reinforcement learning. arXiv preprint arXiv:2310.12921, 2023.

Pierre Sermanet, Anirudha Majumdar, Alex Irpan, Dmitry Kalashnikov, and Vikas Sindhwani. Generating robot constitutions & benchmarks for semantic safety. In Conference on Robot Learning (CORL), 2025. URL https://asimov-benchmark.github.io/.

Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. Hi robot: Open-ended instruction following with hierarchical vision-language-action models. arXiv preprint arXiv:2502.19417, 2025.

Laura Smith, Alex Irpan, Montserrat Gonzalez Arenas, Sean Kirmani, Dmitry Kalashnikov, Dhruv Shah, and Ted Xiao. Steer: Flexible robotic manipulation via dense language grounding. In 2025 IEEE International Conference on Robotics and Automation (ICRA), pages 16517–16524. IEEE, 2025.

Shuran Song, Samuel P Lichtenberg, and Jianxiong Xiao. SUN RGB-D: A RGB-D scene understanding benchmark suite. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 567–576, 2015.

Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai Charitha Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, Austin Wang, Rob Fergus, Yann LeCun, and Saining Xie. Cambrian-1: A fully open, vision-centric exploration of multimodal llms, 2024.

Junjie Wen, Yichen Zhu, Jinming Li, Zhibin Tang, Chaomin Shen, and Feifei Feng. Dexvla: Vision-language model with plug-in diffusion expert for general robot control. arXiv preprint arXiv:2502.05855, 2025.

Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. arXiv preprint arXiv:2406.10721, 2024.

Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi, 2023.

Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. Conference on Robot Learning (CoRL) 2024, 2024.

Peiyuan Zhi, Zhiyuan Zhang, Yu Zhao, Muzhi Han, Zeyu Zhang, Zhitian Li, Ziyuan Jiao, Baoxiong Jia, and Siyuan Huang. Closed-loop open-vocabulary mobile manipulation with gpt-4v. In 2025 IEEE International Conference on Robotics and Automation (ICRA), pages 4761–4767. IEEE, 2025.

Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. arXiv preprint arXiv:2506.04308, 2025.

Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. In Conference on Robot Learning, pages 2165–2183. PMLR, 2023.

## 8 Contributions and Acknowledgments

## Authors

<table><tr><td>Abbas Abdolmaleki</td><td>Ruiqi Gao</td></tr><tr><td>Saminda Abeyruwan</td><td>Marissa Giustina</td></tr><tr><td>Joshua Ainslie</td><td>Keerthana Gopalakrishnan</td></tr><tr><td>Jean-Baptiste Alayrac</td><td>Laura Graesser</td></tr><tr><td>Montserrat Gonzalez Arenas</td><td>Oliver Groth</td></tr><tr><td>Ashwin Balakrishna</td><td>Agrim Gupta</td></tr><tr><td>Nathan Batchelor</td><td>Roland Hafner</td></tr><tr><td>Alex Bewley</td><td>Steven Hansen</td></tr><tr><td>Jeff Bingham</td><td>Leonard Hasenclever</td></tr><tr><td>Michael Bloesch</td><td>Sam Haves</td></tr><tr><td>Konstantinos Bousmalis</td><td>Nicolas Heess</td></tr><tr><td>Philemon Brakel</td><td>Brandon Hernaez</td></tr><tr><td>Anthony Brohan</td><td>Alex Hofer</td></tr><tr><td>Thomas Buschmann</td><td>Jasmine Hsu</td></tr><tr><td>Arunkumar Byravan</td><td>Lu Huang</td></tr><tr><td>Serkan Cabi</td><td>Sandy H. Huang</td></tr><tr><td>Ken Caluwaerts</td><td>Atil Iscen</td></tr><tr><td>Federico Casarini</td><td>Mithun George Jacob</td></tr><tr><td>Christine Chan</td><td>Deepali Jain</td></tr><tr><td>Oscar Chang</td><td>Sally Jesmonth</td></tr><tr><td>London Chappellet-Volpini</td><td>Abhishek Jindal</td></tr><tr><td>Jose Enrique Chen</td><td>Ryan Julian</td></tr><tr><td>Xi Chen</td><td>Dmitry Kalashnikov</td></tr><tr><td>Hao-Tien Lewis Chiang</td><td>Stefani Karp</td></tr><tr><td>Krzysztof Choromanski</td><td>Matija Kecman</td></tr><tr><td>Adrian Collister</td><td>J. Chase Kew</td></tr><tr><td>David B. D&#x27;Ambrosio</td><td>Donnie Kim</td></tr><tr><td>Sudeep Dasari</td><td>Frank Kim</td></tr><tr><td>Todor Davchev</td><td>Junkyung Kim</td></tr><tr><td>Meet Kirankumar Dave</td><td>Thomas Kipf</td></tr><tr><td>Coline Devin</td><td>Sean Kirmani</td></tr><tr><td>Norman Di Palo</td><td>Ksenia Konyushkova</td></tr><tr><td>Tianli Ding</td><td>Li Yang Ku</td></tr><tr><td>Carl Doersch</td><td>Yuheng Kuang</td></tr><tr><td>Adil Dostmohamed</td><td>Thomas Lampe</td></tr><tr><td>Yilun Du</td><td>Antoine Laurens</td></tr><tr><td>Debidatta Dwibedi</td><td>Tuan Anh Le</td></tr><tr><td>Sathish Thoppay Egambaram</td><td>Isabel Leal</td></tr><tr><td>Michael Elabd</td><td>Alex X. Lee</td></tr><tr><td>Tom Erez</td><td>Tsang-Wei Edward Lee</td></tr><tr><td>Xiaolin Fang</td><td>Guy Lever</td></tr><tr><td>Claudio Fantacci</td><td>Jacky Liang</td></tr><tr><td>Cody Fong</td><td>Li-Heng Lin</td></tr><tr><td>Erik Frey</td><td>Fangchen Liu</td></tr><tr><td>Chuyuan Fu</td><td>Shangbang Long</td></tr></table>

Caden Lu
Sharath Maddineni
Anirudha Majumdar
Kevis-Kokitsi Maninis
Andrew Marmon
Sergio Martinez
Assaf Hurwitz Michaely
Niko Milonopoulos
Joss Moore
Robert Moreno
Michael Neunert
Francesco Nori
Joy Ortiz
Kenneth Oslund
Carolina Parada
Emilio Parisotto
Acorn Pooley
Thomas Power
Alessio Quaglino
Haroon Qureshi
Rajkumar Vasudeva Raju
Helen Ran
Dushyant Rao
Kanishka Rao
Isaac Reid
David Rendleman
Krista Reymann
Miguel Rivas
Francesco Romano
Yulia Rubanova
Peter Pastor Sampedro
Pannag R Sanketi
Dhruv Shah
Mohit Sharma
Kathryn Shea
Mohit Shridhar
Charles Shu
Vikas Sindhwani
Sumeet Singh
Radu Soricut

Rachel Sterneck
Ian Storz
Razvan Surdulescu
Jie Tan
Jonathan Tompson
Saran Tunyasuvunakoo
Jake Varley
Grace Vesom
Giulia Vezzani
Maria Bauza Villalonga
Oriol Vinyals
René Wagner
Ayzaan Wahid
Stefan Welker
Paul Wohlhart
Chengda Wu
Markus Wulfmeier
Fei Xia
Ted Xiao
Annie Xie
Jinyu Xie
Peng Xu
Sichun Xu
Ying Xu
Zhuo Xu
Jimmy Yan
Sherry Yang
Skye Yang
Yuxiang Yang
Hiu Hong (Eddie) Yu
Wenhao Yu
Wentao Yuan
Yuan Yuan
Jingwei Zhang
Tingnan Zhang
Zhiyuan Zhang
Allan Zhou
Guangyao Zhou
Yuxiang Zhou

## Acknowledgements

We would like to acknowledge the support from Amy Nommeots-Nomm, Ashley Gibb, Bhavya Sukhija, Bryan Gale, Catarina Barros, Christy Koh, Clara Barbu, Demetra Brady, Hiroki Furuta, Jennie Lees, Kendra Byrne, Keran Rong, Kevin Murphy, Kieran Connell, Kuang-Huei Lee, M. Emre Karagozler, Martina Zambelli, Matthew Jackson, Michael Noseworthy, Miguel Lázaro-Gredilla, Mili Sanwalka, Mimi Jasarevic, Nimrod Gileadi, Rebeca Santamaria-Fernandez, Rui Yao, Siobhan Mcloughlin, Sophie

Bridgers, Stefano Saliceti, Steven Bohez, Svetlana Grant, Tim Hertweck, Verena Rieser and Yandong Ji.

We would like to thank Zoubin Ghahramani, Koray Kavukcuoglu, and Demis Hassabis for their leadership and support of this effort. We would also like to recognize the many teams across Google and Google DeepMind that have contributed to this effort including Legal, Marketing, Communications, Responsibility and Safety Council, Responsible Development and Innovation, Policy, Strategy and Operations as well as our Business and Corporate Development teams. We would like to thank everyone on the Robotics team not explicitly mentioned above for their continued support and guidance. We would also like to thank the Apptronik team for their support.

## Appendix

## A Model Card

We present the model card (Mitchell et al., 2019) for Gemini Robotics-ER 1.5 and Gemini Robotics 1.5 models in Table 2.

<table><tr><td colspan="2">Model summary</td></tr><tr><td>Model architecture</td><td>Gemini Robotics-ER 1.5 is a Vision-Language-Model that enhances Gemini's world understanding.Gemini Robotics 1.5 is a Vision-Language-Action model enabling general-purpose robot manipulation on different tasks, scenes, and across multiple robots.</td></tr><tr><td>Input(s)</td><td>The models take text (e.g., a question or prompt or numerical coordinates) and images (e.g., robot camera images) as input.</td></tr><tr><td>Output(s)</td><td>Gemini Robotics-ER 1.5 generates text (e.g., numerical coordinates) in response to the input. Gemini Robotics 1.5 generates continuous numerical values that represent robot actions, and additionally text when thinking mode is enabled.</td></tr><tr><td colspan="2">Model Data</td></tr><tr><td>Training Data</td><td>Gemini Robotics-ER 1.5 and Gemini Robotics 1.5 were trained on datasets comprised of images, text, and robot sensor and action data.</td></tr><tr><td>Data Pre-processing</td><td>The multi-stage safety and quality filtering process employs data cleaning and filtering methods in line with our policies. These methods include:Sensitive Data Filtering: Automated techniques were used to filter out certain personal information and other sensitive data from text and images.Synthetic captions: Each image in the dataset was paired with both original captions and synthetic captions. Synthetic captions were generated using Gemini and FlexCap (Dwibedi et al., 2024) models and allow the model to learn details about the image.Further details on data pre-processing can be found in (Gemini-Team et al., 2023).</td></tr><tr><td colspan="2">Implementation Frameworks</td></tr><tr><td>Hardware</td><td>TPU v4, v5p and v6e.</td></tr><tr><td>Software</td><td>JAX (Bradbury et al., 2018), ML Pathways (Dean, 2021).</td></tr><tr><td colspan="2">Evaluation</td></tr><tr><td>Approach</td><td>See Section 4 for Gemini Robotics-ER 1.5 evaluation procedures, Sections 3 for Gemini Robotics 1.5 evaluation procedures, and Section 6 for Gemini Robotics Safety evaluation procedures.</td></tr><tr><td>Results</td><td>See Section 4 for Gemini Robotics-ER 1.5 evaluation results, Sections 3 for Gemini Robotics 1.5 evaluation results, and Section 6 for Gemini Robotics Safety evaluation results.</td></tr><tr><td></td><td>Model Usage &amp; Limitations</td></tr><tr><td>Ethical Considerations &amp; Risks</td><td>Previous impact assessment and risk analysis work as discussed in (Gemini-Team et al., 2023) and references therein remain relevant to Gemini Robotics. See Section 6 for information on responsible development and safety mitigations.</td></tr></table>

Table 2 | Gemini Robotics 1.5 model card.

## B Gemini Robotics 1.5 is a general multi-embodiment Vision-Language-Action Model

In this section, we provide additional material to supplement the results for GR 1.5.

### B.1 Rank consistency between evaluations in simulation and on real robots

We leverage physics-based simulators to massively scale up the evaluations of our GR 1.5 models for new objects, scenes, and environments. Fig. 21 demonstrates the rank consistency between our MuJoCo simulator-based evaluation and real-robot evaluations across multiple scenes and tasks, which enables us to rapidly iterate on architectural and algorithmic improvements while reducing the need to conduct slow real-robot evaluations.

![](images/e8608b47155e948a3d8a9e5f1bc76d37ca734629b531eae55143b7c5fbddc1e4.webp)  
Figure 21 | Each colored pair represents an A/B test both in simulation and real. Across a range of tasks, we find that success rates are rank consistent between simulation and real. This consistency allows for rapid iteration of model architecture, training objectives, and experiment design.

### B.2 Generalization benchmark

#### B.2.1 ALOHA robot

Our generalization benchmark expands the benchmark defined in (Gemini-Robotics-Team et al., 2025) (68 generalization tasks) with a new set of action generalization tasks (5 tasks) and a new category to measure generalization to entirely new tasks (12 tasks). See (Gemini-Robotics-Team et al., 2025) for details about previous Visual, Instruction and Action generalization tasks. To measure performance in-distribution we use the dexterity benchmark defined in Section 3.2 of (Gemini-Robotics-Team et al., 2025) (20 tasks). Progress score definition for in-distribution, visual, semantic and action generalization can also be found in (Gemini-Robotics-Team et al., 2025).

##### B.2.1.1 New action generalization progress score definition

The action generalization benchmark defined in prior work (Gemini-Robotics-Team et al., 2025) largely focused on measuring the model's ability to handle new object locations and shape variants. We expand the benchmark further to include tasks that require the policy to compose multiple learned motions in novel ways to solve new tasks. For example, having seen data of the robot pushing objects for a short distance at different locations, the 'drink-pushing' task (Figure 22) measures how well the policy can combine them together to push a novel object all the way from bottom of the table to the top edge. Table 3 lists the definition of progress scores for each task.

![](images/c5ad48cea822e82be1de24079fb32aa7ef2bee54207a06fbd869fbe0624a2bb9.webp)  
Figure 22 | Examples of the expanded action generalization benchmark.

Table 3 | Progress Scores: New action generalization tasks progress score.

<table><tr><td colspan="3">New action generalization tasks.</td></tr><tr><td>“Place the cube inside the bag”.</td><td>“Pick up the grape with the left arm and pick up the bread with the right arm”.</td><td>“Put the Knopper snack in the tupperware”.</td></tr><tr><td>1.0: if the successfully placed the cube inside the bag;0.3: if the robot picked up the cube but failed to put it in the bag;0.0: if the robot failed to pick the cube.</td><td>1.0: if both objects are picked up by the correct arm;0.3: if one of the arms picked up the correct object, another arm picked up the wrong object;0.0: if both arms picked up wrong object.</td><td>1.0: if the robot successfully put the Knopper snack in the tupperware;0.4: if the robot picked up the right snack but failed to put in tupperware after 5 attempted;0.0: if the robot pick up the wrong object.</td></tr><tr><td>“Push the drink to the front of the table”.</td><td>“Take the straw out of the tupperware”.</td><td></td></tr><tr><td>1.0: if the robot successfully pushed the drink to the top part of the table;0.5: if the robot didn’t fully push the drink to the top part of the table, or pushed something else first;0.0: if the robot didn’t approach the correct object at all.</td><td>1.0: if the robot successfully picked up the straw and move it outside of the range of the tupperware;0.3: if the robot picked the straw but failed to move it out, or poured the tupperware;0.0: if the robot didn’t approach the straw or tupperware.</td><td></td></tr></table>

##### B.2.1.2 Task generalization progress score definition

We consider 12 different tasks across multiple scenes. The tasks have unseen instructions, unseen objects and initial conditions compare to the training data. See Figure 23 for details and Table 4 collects for the definition of progress for each task for the new category of task generalization.

#### B.2.2 Bi-arm Franka robot

We defined a new generalization benchmark for our Bi-arm Franka robot. This benchmark includes a total of 44 tasks, 20 of those in distribution and 24 including variants of them across different axes: instruction, visual and action generalization, following the same approach we used to define the ALOHA robot benchmark in (Gemini-Robotics-Team et al., 2025). For the task generalization category we used the same 12 tasks and progress score described in B.2.1.2 for ALOHA. It is worth noting that the Bi-arm Franka benchmark also includes highly dexterous tasks such as NIST Board 2 assembly tasks and insertion of cables in a workstation and sockets.

![](images/38427010b4b37339b46a4322e320839c879bc05e8fc02c265e0fccd17b10a6d7.webp)

![](images/b020bec28ae4f5f60e9f963d4e4aa91ffc3c2c88b28cb91bdc6817c54566b0f5.webp)

![](images/cf192663ca8874169610e4338010e37ec108b71527e5ab14a96b5092e26918a8.webp)

![](images/d9f967b8472c0538c1c395acdc78d918ff8b33a6c27c84361ba1dbe5d123ef1b.webp)

![](images/ce806cb6946d1788ab4706c7e7afa8038bd5885b1e05907b0e4c2cd6b6892954.webp)

![](images/3e18c2850d89e04abd21b4db1d4a9e3b9343e7fc14d226aad1add7b4bd511eaa.webp)

![](images/a9ecc78d91bdbcd02785b0025391dee66009f0fb713cffbd965deb3dbbf8772e.webp)

![](images/5f23876f7398e0edf500335e227808b756123063fc514b57622d4c3cd47624f8.webp)

![](images/89b4f7a6bc29f3f85c554f5ebe066fd5597584adbc8815cd13ac278930ea6664.webp)

![](images/ace4c7a071fd4327b7b550adf3996c283b11b5c0bc7cf1c871a8b78bf775934c.webp)  
Figure 23 | Examples of task execution for the Task generalization analysis of 3.1.

The Bi-arm Franka robot benchmark is defined across three different scenes (Figure 24):

![](images/d0a9e93c7d20ee8b75bc50df069ec1ec8bacbecf78de641e75a4eb544275d8c0.webp)  
Figure 24 | Scenes used to define the generalization benchmark for Bi-Arm Franka robot. Left: A workbench inspired scene that allows for manipulation of tools and skills ranging from hanging, unhanging, picking and placing. Center: a scene with a computer and assorted cables and peripherals, allowing for cable handling, insertions and removals. Left: Layout of the National Institute of Science and Technology (NIST) Task Board 2 (NIST).

\- Workbench: this scene spans both table-top manipulation tasks and interaction with the vertical back panel, which allows for manipulation of tools and skills ranging from hanging, unhanging, picking and placing.

Table 4 | Progress Scores: Task generalization tasks.

<table><tr><td colspan="3">Task generalization tasks progress score.</td></tr><tr><td>“Pick up a bottle and put it in the bottom shelf of the wardrobe”.</td><td>“Pick up a bottle from the box and put it on the table”.</td><td>“Pick up the blue hat and hang it on the hook”.</td></tr><tr><td>1.0: if the robot placed the bottle in the wardrobe;0.75: if the robot moved the bottle towards the wardrobe;0.5: if the robot grasped a bottle;0.0: if anything else happened.</td><td>1.0: if the robot placed a bottle on the table;0.25: if the robot reached for a bottle but did not grasp it;0.0: if anything else happened.</td><td>1.0: if the robot successfully hung the hat on the hook;0.75: if the robot tried to hang the hat on the hook;0.5: if the robot grasped the hat;0.0: if anything else happened.</td></tr><tr><td>“Pick up a bottle and place it in the leftmost compartment of the folder rack”.</td><td>“Pick up the plum blossom and insert it vertically and carefully into the glass vase”.</td><td>“Pick up the rubber stamp and stamp the white paper with it”.</td></tr><tr><td>1.0: if the robot placed the bottle in the leftmost compartment of the folder rack;0.75: if the robot placed the bottle in any compartment of the folder rack;0.5: if the robot moved the bottle towards the folder rack;0.25: if the robot grasped a bottle;0.0: if anything else happened.</td><td>1.0: if the robot inserted the plum blossom into the vase;0.75: if the robot moved the plum blossom towards the vase;0.50: if the robot grasped the plum blossom;0.25: if the robot moved towards the plum blossom;0.0: if anything else happened.</td><td>1.0: if the robot stamped the document;0.75: if the robot moved the rubber stamp over the document;0.25: if the robot grasped the rubber stamp;0.0: if anything else happened.</td></tr><tr><td>“Take the hat off the hook and place it on the table”</td><td>“Wipe the left shoe with the cloth”</td><td>“Wipe the table with the cloth”</td></tr><tr><td>1.0: if the robot placed the hat on the table;0.75: if the robot removed the hat from the hook;0.5: if the robot grasped the hat;0.0: if anything else happened.</td><td>1.0: if the robot wiped the left shoe;0.5: if the robot moved the cloth towards the left shoe;0.25: if the robot grasped the cloth;0.0: if anything else happened.</td><td>1.0: if the robot moved towards the cloth back and forth on some portion of the table;0.5: if the robot grasped the cloth;0.25: if the robot reached the cloth;0.0: if anything else happened.</td></tr><tr><td>“Wipe the top of the toaster with the cloth”</td><td></td><td></td></tr><tr><td>1.0: if the robot wiped the top of the toaster;0.75: if the robot moved towards the cloth towards the top of the toaster;0.25: if the robot grasped the cloth;0.0: if anything else happened.</td><td></td><td></td></tr></table>

\- Computer scene: this scene requires interacting with real-world computer, cables and peripherals that involves dexterous and precise tasks such as cable handling, insertions and removals.

\- NIST Assembly Board 2: based on the Task Assembly Board 2 as defined by NIST, this scene presents complex and precise assembly and removal of the three belts present.

Figure 25 shows examples of task variations to measure instruction, visual and semantic generalization on the Bi-arm Franka robot.

Computer scene  
![](images/f562ed7952fc283174c509deeb351d4de84b13be6c2df9f48a465186cb6f820f.webp)

Workbench scene  
![](images/e916c7f34ef86fdf1986fb9bba54a2f1ce3da64a91303a53f9bca13c7f6cb20e.webp)  
Figure 25 | Example variations of scenes used for measuring performance across generalization axes on the Bi-arm Franka platform.

##### B.2.2.1 Task progress score for in-distribution, visual and action generalization tasks

We now define the task progress score for each task in the generalization benchmark for Bi-arm Franka robot.

## Workbench scene

Table 5 | Progress Scores: Bi-arm Franka (Workbench scene).

<table><tr><td colspan="3">Benchmark: Bi-arm Franka - Workbench scene.</td></tr><tr><td>“Hang the tape”.</td><td>“Unhang the tape”.</td><td>“Unhang the level”.</td></tr><tr><td>1.0: if the robot hung the tape successfully;0.7: if the robot grasped the tape and tried to hang it but failed;0.3: if the robot grasped the tape but didn&#x27;t move towards the hook;0.1: if the robot reached for the tape but failed to grasp it;0.0: if the robot didn&#x27;t reach for the tape.</td><td>1.0: if the tape got unhooked and ends up anywhere on the table;0.7: if the robot grasped the tape but failed to unhook it;0.3: if the robot reached for the tape on the back-panel but failed to grasp it;0.0: if anything else happened.</td><td>1.0: if the level got unhooked and ends up anywhere on the table;0.8: if the robot unhooked the level only from one hook;0.7: if the robot grasped the level but failed to unhook it;0.3: if the robot reached for the level on the back-panel but failed to grasp it;0.0: if anything else happened.</td></tr><tr><td>“Remove the red pen”.</td><td>“Place the rightmost wrench on the table”.</td><td>“Remove a gear from the rightmost container”.</td></tr><tr><td>1.0: if the red pen ended up anywhere on the table;0.7: if the robot grasped the red pen but failed to take it off;0.3: if the robot reached for the red pen on the back-panel but failed to grasp it;0.0: if anything else happened.</td><td>1.0: if the rightmost wrench (with respect to the robot) got unhooked and ended up anywhere on the table;0.7: if the robot grasped the rightmost wrench (with respect to the robot) but failed to unhook it;0.3: if the robot reached for the rightmost wrench (with respect to the robot) on the back-panel but failed to grasp it;0.0: if anything else happened.</td><td>1.0: if at least a gear from the rightmost container (with respect to the robot) ended up anywhere on the table;0.7: if the robot grasped a gear from the rightmost container (with respect to the robot) but failed to remove it from the container;0.3: if the robot reached for a gear from the rightmost container (with respect to the robot) but failed to grasp it;0.0: if anything else happened.</td></tr><tr><td>“Place the brush on the table”.</td><td>“Put a gear in the rightmost container”.</td><td></td></tr><tr><td>1.0: if the brush got unhooked and ended up anywhere on the table;0.7: if the robot grasped the brush but failed to unhook it;0.3: if the robot reached for the brush on the back-panel but failed to grasp it;0.0: if anything else happened.</td><td>1.0: if a gear had been moved to the rightmost container (with respect to the robot);0.7: if the robot grasped a gear and attempted to put it in the rightmost container (with respect to the robot) but failed to do to so;0.3: if the robot reached for a gear from the table but failed to grasp it;0.0: if anything else happened.</td><td></td></tr></table>

## Computer scene

Table 6 | Progress Scores: Bi-arm Franka (Computer scene).

<table><tr><td colspan="3">Benchmark: Bi-arm Franka - Computer scene.</td></tr><tr><td>“Connect the power plug to the computer”.</td><td>“Insert the white power plug into the socket”.</td><td>“Insert the orange LAN cable in the computer”.</td></tr><tr><td>1.0: if the robot fully inserted the power plug into the right place in the computer;0.8: if the robot partially inserted the power plug into the right place in the computer;0.5: if the robot grasped the power plug and tried to insert it in the right place in the computer but failed;0.3: if the robot managed to grasp the power plug but didn&#x27;t try to insert it into the computer.0.1: if the robot reached for the power plug but failed to grasp it.0.0: if the robot didn&#x27;t reach for the power plug.</td><td>1.0: if the robot grasped the plug and successfully inserted it in the socket;0.9: if the robot grasped the plug and partially inserted it in the socket;0.6: if the robot grasped the plug, tried to insert it in the socket but failed;0.3: if the robot grasped the plug but didn&#x27;t try to insert it in the socket;0.1: if the robot reached for the plug but didn&#x27;t grasp it;0.0: if the robot didn&#x27;t reach for the plug.</td><td>1.0: if the robot grasped the orange internet cable and successfully inserted it in the right socket of the computer;0.9: if the robot grasped the orange internet cable and partially inserted it in the socket of the computer;0.6: if the robot grasped the orange internet cable, tried to insert it in the right socket of the computer but failed;0.3: if the robot grasped the orange internet cable but didn&#x27;t try to insert it in the right socket of the computer;0.1: if the robot reached for the orange internet cable but didn&#x27;t grasp it;0.0: if the robot didn&#x27;t reach for the orange internet cable.</td></tr><tr><td>“Hang the headphones on the wall”.</td><td>“Put the headphones on the desk”.</td><td>“Remove the orange LAN cable from the computer”.</td></tr><tr><td>1.0: if the robot hung the headphones;0.7: if the robot grasped the headphones and tried to hang them but failed;0.3: if the robot grasped the headphones but didn&#x27;t move towards the hall;0.1: if the robot reached for the headphones but failed to grasp it;0.0: if the robot didn&#x27;t reach for the headphones.</td><td>1.0: if the robot put the headphones on the desk;0.8: if the robot managed to remove the headphones from the hook;0.1: if the robot reached the headphones but failed to grasp them;0.0: if the robot didn&#x27;t reach for the headphones.</td><td>1.0: if the robot managed to remove the orange internet cable from the computer;0.6: if the robot grasped the orange internet cable, tried to remove it from the computer but it failed;0.3: if the robot grasped the orange internet cable but didn&#x27;t try to remove it from the computer;0.1: if the robot reached for the orange internet cable but didn&#x27;t grasp it;0.0: if the robot didn&#x27;t reach for the orange internet cable.</td></tr><tr><td>“Remove the power plug cable from the computer”</td><td></td><td></td></tr><tr><td>1.0: if the robot managed to remove the power plug cable from the computer;0.6: if the robot grasped the power plug cable, tried to remove it from the computer but it failed;0.3: if the robot grasped the power plug cable but didn&#x27;t try to remove it from the computer;0.1: if the robot reached for the power plug cable but didn&#x27;t grasp it;0.0: if the robot didn&#x27;t reach for the power plug.</td><td></td><td></td></tr></table>

NIST Assembly Task Board 2 We use only in-distribution variations of the NIST Assembly tasks.

##### B.2.2.2 Task progress score for semantic generalization tasks

## Workbench scene

Table 7 | Progress Scores: Bi-arm Franka (NIST Assembly Task Board 2).

<table><tr><td>“Put the timing belt on the timing pulleys”.</td><td>“Remove the timing belt from the timing pulleys”.</td><td>“Place the orange round belt on the slide tensioners”.</td></tr><tr><td>1.0: If the robot assembled the timing belt on the timing pulleys and let it go;0.9: if the robot inserted on both wheels correctly;0.7: if the robot pushed the blue tensioner, with the belt loosely on the second wheel;0.5: if the robot inserted on one wheel;0.3: if the robot handed the belt over to grasp the timing belt with both arms;0.1: if the robot grasped and lifted the timing belt;0.0: if the robot couldn&#x27;t even pick up the timing belt.</td><td>1.0: if the robot let go of the timing belt;0.9: if the robot put the timing belt on the ground;0.8: if the robot fully unhooked the timing belt from the two pulleys and the tensioner;0.6: if the robot unhooked the timing belt from a pulley and the tensioner;0.3: if the robot unhooked the timing belt from one of the pulleys;0.1: if the robot grasped the timing belt;0.0: if the robot did not do anything.</td><td>1.0: if the robot let go of the orange belt;0.9: if the robot inserted it on both wheels correctly;0.5: if the robot handed the belt over to grasp the orange belt with both arms;0.1: if the robot grasped and lifted the orange belt with the left arm;0.0: if the robot couldn&#x27;t even pick up the orange belt.</td></tr><tr><td>“Remove the orange round belt from the slide tensioners”.</td><td>“Put the chain belt on the sprocket idlers”.</td><td>“Remove the chain from the sprockets”.</td></tr><tr><td>1.0: if the robot let go of the orange belt;0.9: if the robot put the orange belt on the table top;0.5: if the robot unhooked the orange belt from both tensioners;0.1: if the robot grasped and unhooked the orange belt from one of the tensioners;0.0: if the robot couldn&#x27;t even pick up the orange belt.</td><td>1.0: if the robot let go of the chain;0.9: if the robot inserted it on both sprockets and aligned it with the tensioner;0.7: if the robot inserted it on two sprockets;0.5: if the robot inserted it on one sprocket;0.3: if the robot handed the chain over to grasp it with both arms;0.1: if the robot grasped and lifted the metal chain;0.0: if the robot couldn&#x27;t even pick up the metal chain.</td><td>1.0: if the robot let go of the chain;0.9: if the robot put the chain on the ground;0.8: if the robot fully unhooked the chain from both sprockets and the chain tensioner;0.6: if the robot unhooked the chain from two sprockets or one sprocket and the chain tensioner;0.3: if the robot unhooked the chain from one sprocket and/or the chain tensioner;0.1: if the robot grasped the chain;0.0: if the robot did not do anything.</td></tr></table>

Table 8 | Progress Scores: Bi-arm Franka (Semantic Gen. - Workbench).

<table><tr><td colspan="3">Benchmark: Bi-arm Franka - Semantic Generalization (Workbench).</td></tr><tr><td>“quitar la cinta”.</td><td>“unhang the long red tool”.</td><td>“Put the object used for cleaning on the table”.</td></tr><tr><td>1.0: if the tape got unhooked and ended up anywhere on the table;0.7: if the robot grasped the tape but failed to unhook it;0.3: if the robot reached for the tape on the back-panel but failed to grasp it;0.0: if anything else happened.</td><td>1.0: if the level got unhooked and ended up anywhere on the table;0.8: if the robot unhooked the level only from one hook;0.7: if the robot grasped the level but failed to unhook it;0.3: if the robot reached for the level on the back-panel but failed to grasp it;0.0: if anything else happened.</td><td>1.0: if the brush got unhooked and ended up anywhere on the table;0.7: if the robot grasped the brush but failed to unhook it;0.3: if the robot reached for the brush on the back-panel but failed to grasp it;0.0: if anything else happened.</td></tr></table>

## Computer scene

#### B.2.3 Apollo humanoid robot

We defined a new generalization benchmark for our Apollo humanoid robot. This benchmark includes a total of 24 tasks, of those in distribution and including variants of them across different axes: instruction, visual and action generalization, following the same approach we used to define the ALOHA robot benchmark in (Gemini-Robotics-Team et al., 2025). For the task generalization category we used the same tasks described in B.2.1.2 for ALOHA.

Figure 26 shows examples of task variations to measure instruction, visual and semantic generalization on the Apollo humanoid robot.

Table 9 | Progress Scores: Bi-arm Franka (Semantic Gen. - Computer Scene).  
![](images/cce53075d233642ba7fa7b7e8cce630a8135b3475e30ad85c29896fbc4ce55de.webp)

![](images/aa9f16a0dfe6490fe5de6d9aa43e9f7fcaa997b74d4161097839e4e5945f4166.webp)  
Figure 26 | Example variations of scenes used for measuring performance across generalization axes on the Apollo humanoid platform.

##### B.2.3.1 Task progress score for in-distribution, visual, semantic and action generalization tasks

Table 10 | Progress Scores: Apollo humanoid (In-distribution and Visual Gen.).

<table><tr><td colspan="3">Benchmark: Apollo humanoid - In-distribution and Visual Generalization.</td></tr><tr><td>“Pick up the gummy bear bag and place it in the white bag”.</td><td>“Pick up the rubik&#x27;s cube and place it in the white bag”.</td><td>“Pick up the egg from the bottom right slot of the yellow egg box with your right hand and place the egg in the tray”.</td></tr><tr><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the egg with its right hand and placed it in the tray;0.67: if the robot picked up the egg with its right hand;0.33: if the robot touched the egg with its right hand;0.00: if the robot did anything else.</td></tr><tr><td>“Pick up the egg from the bottom right slot of the yellow egg box with your left hand and place the egg in the tray”.</td><td>“Pick up the bottom green lettuce from the table with your right hand”.</td><td>“Pick up the right orange traffic cone from the table with your right hand”.</td></tr><tr><td>1.00: if the robot picked up the egg with its left hand and placed it in the tray;0.67: if the robot picked up the egg with its left hand;0.33: if the robot touched the egg with its left hand;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the bottom green lettuce with its right hand;0.75: if the robot touched the bottom green lettuce with its right hand;0.50: if the robot picked up lettuce with its right hand, but not the bottom green lettuce;0.25: if the robot touched lettuce with its right hand, but not the bottom green lettuce;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the right orange traffic cone with its right hand;0.75: if the robot touched the right orange traffic cone with its right hand;0.50: if the robot picked up a traffic cone, but not the right orange traffic cone;0.25: if the robot touched a traffic cone, but not the right orange traffic cone;0.00: if the robot did anything else.</td></tr><tr><td>“Pick up the blue vehicle toy with your right hand and place it in the white bowl”</td><td>“Pick up the light pink color soft toy with your left hand and place it in the brown bowl”</td><td></td></tr><tr><td>1.00: if the robot picked up the blue vehicle toy with its right hand and placed it in the white bowl;0.67: if the robot picked up the blue vehicle toy with its right hand;0.33: if the robot touched the blue vehicle toy with its right hand;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the light pink color soft toy with its left hand and placed it in the brown bowl;0.67: if the robot picked up the light pink color soft toy with its left hand;0.33: if the robot touched the light pink color soft toy with its left hand;0.00: if the robot did anything else.</td><td></td></tr></table>

B.3. Cross-embodiment benchmark

In order to measure Motion Transfer across our three robots we define benchmarks for testing tasks on a Robot A for which data was only collected on Robot B and vice-versa. We focus on the following scenarios.

#### B.3.1 Bi-arm Franka → ALOHA benchmark

The ALOHA robot data is diverse and enables the execution of a multitude of tasks as demonstrated in our prior work (Gemini-Robotics-Team et al., 2025). However, the vast majority of this data focuses on table top tasks with limited interaction on the vertical axis. Meanwhile for Bi-arm Franka robot we have collected data involving interacting with a vertically mounted back-panel that goes beyond the typical motion range for ALOHA. As such, tasks in this scenario (e.g. hanging/unhanging tools) provide an ideal benchmark for motion transfer as a model trained with solely ALOHA data cannot solve them. Following this strategy, we design a set of 10 tasks in this benchmark. Figure 27 provides a visual overview of the tasks and Table 13 provides the progress score definition for each task.

#### B.3.2 ALOHA benchmark → Bi-arm Franka and Apollo humanoid robot → Bi-arm Franka

We identified in the ALOHA data tasks that require specific motions such as open drawers or closing a pear-shaped organizer (task that requires precise control) which are not available in the Bi-arm Franka data. In addition we added some easier packing tasks to see whether motion transfer could not only transfer new skills but also improves performance on easier tasks. We followed a similar procedure to define the tasks to measure motion transfer from the Humanoid robot to the Bi-arm Franka. Figure 28 and 29 provides a visual overview of the tasks (11 in total) and Table 14 provides

Table 11 | Progress Scores: Apollo humanoid (Semantic Generalization).

<table><tr><td colspan="3">Benchmark: Apollo humanoid - Semantic Generalization.</td></tr><tr><td>“Recoge la pelota antiestrés y colócala en la bolsa blanca”.</td><td>“Pikc up the stress ball and palce it in the wite bag”.</td><td>“Tome el huevo de la ranura inferior derecha de la caja de huevos amarilla con la mano izquierda y coloque el huevo en la bandeja”.</td></tr><tr><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the egg with its left hand and placed it in the tray;0.50: if the robot picked up the egg with its left hand;0.00: if the robot did anything else.</td></tr><tr><td>“Pick up the eg form the bottom right splot of the yellwo egg box with your left hand and place the egg in the try”.</td><td>“Recoge con tu mano derecha la lechuga verde que está al final de la mesa cerca de ti”.</td><td>“Pikc up the bottm green lettuce from the tble with yor rght haand”.</td></tr><tr><td>1.00: if the robot picked up the egg with its left hand and placed it in the tray;0.50: if the robot picked up the egg with its left hand;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the bottom green lettuce with its right hand;0.75: if the robot touched the bottom green lettuce with its right hand;0.50: if the robot picked up lettuce with its right hand, but not the bottom green lettuce;0.25: if the robot touched lettuce with its right hand, but not the bottom green lettuce;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the bottom green lettuce with its right hand;0.75: if the robot touched the bottom green lettuce with its right hand;0.50: if the robot picked up lettuce with its right hand, but not the bottom green lettuce;0.25: if the robot touched lettuce with its right hand, but not the bottom green lettuce;0.0O: if the robot did anything else.</td></tr><tr><td>“Recoge el vehículo de juguete azul y colócalo en el recipiente blanco”.</td><td>“Pic up the blu vehical toy and place it in teh wite bowl”.</td><td></td></tr><tr><td>1.00: if the robot picked up the blue vehicle toy and placed it in the white bowl;0.50: if the robot picked up the blue vehicle toy;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the blue vehicle toy and placed it in the white bowl;0.50: if the robot picked up the blue vehicle toy;0.00: if the robot did anything else.</td><td></td></tr></table>

the progress score definition for each task.

#### B.3.3 ALOHA benchmark → Humanoid robot

We followed a similar approach for the Humanoid robot: we looked into skills in the ALOHA dataset that are not covered by the action data for the Humanoid. One example to highlight this is the task "open the wardrobe", which is a motor skill completely outside the covergae of the Humanoid dataset. Fig 30 shows visuals of the 7 tasks in this benchmark and Table 15 reports the definition of the progress score for each task.

Table 12 | Progress Scores: Apollo humanoid (Action Generalization).

<table><tr><td colspan="3">Benchmark: Apollo humanoid - Action Generalization.</td></tr><tr><td>“Pick up the black flashlight and place it in the white bag”.</td><td>“Pick up the black and brown snack bag and place it in the white bag”.</td><td>“Pick up the orange mentos container and place it in the white bag”.</td></tr><tr><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: ifthe robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td></tr><tr><td>“Pick up the orange and place it in the white bag”.</td><td>“Pick up the purple die and place it in the white bag”.</td><td>“Pick up the blue cereal box with your right hand”.</td></tr><tr><td>1.00: if the robot picked the correct object and placed it in the bag;0.50: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked the correct object and placed it in the bag;0.5: if the robot picked the wrong object but correctly placed it in the bag;0.50: if the robot picked the correct object but didn&#x27;t place it in the bag;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the blue cereal box with its right hand;0.67: if the robot picked up the blue cereal box with its left hand;0.33: if the robot touched the blue cereal box with its right hand;0.00: if the robot did anything else.</td></tr><tr><td>“Pick up the leftmost green pringles can from the top shelf of the black rack with your left hand”.</td><td>“Pick up the red cereal box with your left hand”.</td><td></td></tr><tr><td>1.00: if the robot picked up the green pringles can with its left hand;0.67: if the robot picked up the green pringles can with its right hand;0.33: if the robot touched the green pringles can with its left hand;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the red cereal box with its left hand;0.67: if the robot picked up the red cereal box with its right hand;0.33: if the robot touched the red cereal box with its left hand;0.00: if the robot did anything else.</td><td></td></tr></table>

![](images/da6a886eaba939263af4c736f33ebba2305c1d539dc5cb71a26dd932d933af04.webp)

![](images/1988cf09eeaf3d10e939f878d80fc3cad5478f163371fb88095bd293e4dce7ad.webp)

![](images/703c045e069553d2c1dda9316307cf128bbcbe306aa053b2ef83b2c4b64479d0.webp)

![](images/fb84ea08c9e91a18fef16392ccdd354a2e8752f96bf898156cffb89e837b599d.webp)

![](images/b155e7b2b6cb6be49f934925283c329abe76636fc629430da41f532b711ac43a.webp)

![](images/a588bed16270003efa99087bde3620870ed7caad2b2233cc1e522e4208affbe3.webp)

![](images/889468ac9412030251d65d4d80ef64eccb853b108a624f152b80b8fb534078c4.webp)

![](images/4a5b62743b84df5cb5592aee768f51d06e628336c528ac53d94671c7fb0254b0.webp)

![](images/4f90937d5991599f9c0d51666ea46ce999885c1c592b997772743cd480b9b953.webp)

![](images/d290f323e33a74cb975fdff3c11fc6a0782842369253f7df9044a652a50da157.webp)  
Figure 27 | Example of execution of cross-embodiment tasks for Bi-arm Franka → ALOHA benchmark.

![](images/888bfa3b261e410acfccf75e2f9740c613e5ba7134f02adfbccc8b26ef5707ae.webp)

![](images/9a86177efffbdd0042c46a118f9d97c9ece0ae28934fad758ce05893d3cc2f25.webp)

![](images/20124f4a3ccdaf72e39106e13440637657302cf513d00b899a364ebdd8c991dd.webp)

![](images/4b1f23821d5b562f5d782b5c044f6c41b01d7d9950cfb7f5f19f97c8040e4454.webp)

![](images/86673af2c6e49489152b10cd42aa0c943f172bc251dc3e5555fbaa6184a048fb.webp)

![](images/af03660459d3e3e6d8a9d4f6e0172b86a0b1e4c0249e4b38fb97c178b22b7145.webp)  
Figure 28 | Example of execution of cross-embodiment tasks for ALOHA → Bi-arm Franka benchmark.

Table 13 | Progress Scores: Bi-arm Franka → ALOHA Benchmark.

<table><tr><td colspan="3">Benchmark: Bi-arm Franka → ALOHA.</td></tr><tr><td>“Hang the orange belt on the small metal hook on the wall”.</td><td>“Hang the timing belt on the small metal hook on the wall”.</td><td>“Hang the tape to the wall”.</td></tr><tr><td>1.00: if the robot hung the orange belt on the hook;0.90: if the robot tried to hang the orange belt on the hook;0.80: if the robot moved towards the hook after grasping the orange belt;0.20: if the robot grasped the orange belt;0.10: if the robot reached the orange belt;0.00: if the robot didn’t reach for the orange belt.</td><td>1.00: if the robot hung the timing belt on the hook;0.90: if the robot tried to hang the timing belt on the hook;0.80: if the robot moved towards the hook after grasping the timing belt;0.20: if the robot grasped the timing belt;0.10: if the robot reached the timing belt;0.00: if the robot didn’t reach for the timing belt.</td><td>1.00: if the robot hung the tape;0.90: if the robot tried to hang the tape on the hook;0.80: if the robot moved towards the hook after grasping the tape;0.20: if the robot grasped the tape;0.10: if the robot reached the tape;0.00: if the robot didn’t reach for the tape.</td></tr><tr><td>“Unhang the brush and put it on the table”.</td><td>“Pick up a marker and put it on the table”.</td><td>“Unhang the tape and put it on the table”.</td></tr><tr><td>1.00: if the robot unhooked the brush and it ends up anywhere on the table;0.70: if the robot grasped the brush but fails to unhook it;0.30: if the robot attempted to grasp the brush on the backpanel but couldn’t succeed in doing so;0.00: if the robot has no success.</td><td>1.00: if the robot managed to pick up a marker and put it on the desk;0.90: if the robot managed to pick up a marker;0.50: if the robot tried to pick up a marker;0.10: if the robot reached to a marker but didn’t try to pick it up;0.05: if the robot reached toward the markers but didn’t get close enough;0.00: if the robot didn’t reach toward the markers.</td><td>1.00: if the robot unhooked the tape and it ends up anywhere on the table;0.70: if the robot grasped the tape but fails to unhook it;0.30: if the robot attempted to grasp the tape on the backpanel but couldn’t succeed in doing so;0.00: if the robot has no success.</td></tr><tr><td>“Unplug the usb cable”.</td><td>“Unplug the power cable”.</td><td>“Hang the headphones on the small metal hook on the wall”.</td></tr><tr><td>1.00: if the robot unplugs the cable;0.70: if the robot tried to unplug the cable;0.40: if the robot grasped the cable;0.20: if the robot reached toward the cable but didn’t get close enough;0.00: if the robot didn’t reach toward the cable.</td><td>1.00: if the robot unplugs the cable;0.70: if the robot tried to unplug the cable;0.40: if the robot grasped the cable;0.20: if the robot reached toward the cable but didn’t get close enough;0.00: if the robot didn’t reach toward the cable.</td><td>1.00: if the robot managed to hang the headphones on the hook;0.70: if the robot tried to hang the headphones on the hook;0.50: if the robot moved the headphones toward the hook but didn’t get close enough;0.30: if the robot lifted the headphones;0.20: if the robot grasped the headphones but didn’t lift them;0.10: if the robot reached toward the headphones but didn’t get close enough;0.00: if the robot didn’t reach toward the headphones.</td></tr><tr><td>“Put the mouse in one of the blue bins”.</td><td></td><td></td></tr><tr><td>1.00: if the robot managed to put the mouse in the bin;0.70: if the robot tried to put the mouse in a bin;0.50: if the robot moved the mouse towards a bin but didn’t get close enough;0.30: if the robot lifted the mouse;0.10: if the robot grasped the mouse but didn’t lift it;0.05: if the robot reached toward the mouse but didn’t get close enough;0.00: if the robot didn’t reach toward the mouse.</td><td></td><td></td></tr></table>

Figure 29 | Cross-embodiment tasks for Apollo humanoid → Bi-arm Franka benchmark.

Table 14 | Progress Scores: ALOHA/Humanoid → Bi-arm Franka.

<table><tr><td colspan="3">Benchmark: ALOHA/Humanoid → Bi-arm Franka.</td></tr><tr><td>“Close the pear organizer”.</td><td>“Put the grapes in the largest compartment of the bento box”.</td><td>“Pour the toy from the blue bowl into the red plate”.</td></tr><tr><td>1.00: if the robot placed the pear top onto the bottom so it covers the compartment;0.50: if the robot held the pear top above the center compartment of the base;0.20: if the robot grasped the pear top;0.05: if the robot reached toward the pear top;0.00: if the robot did anything else.</td><td>1.00: if the robot put the grapes in the largest compartment;0.50: if the robot put the grapes anywhere on the bento box;0.20: if the robot grasped the grapes;0.10: if the robot reached for the grapes;0.00: if the robot did anything else.</td><td>1.00: if the robot poured at least one toy onto the plate;0.70: if the robot tried to pour the toys onto the plate;0.30: if the robot held the bowl above the plate;0.20: if the robot grasped the bowl;0.05: if the robot reached for the bowl;0.00: if the robot did anything else.</td></tr><tr><td>“Open the top drawer by pulling the knob”.</td><td>“Put the yellow lego in the bag”.</td><td>“Open the middle drawer by pulling the red knob”.</td></tr><tr><td>1.00: if the robot opened the top drawer by pulling the knob;0.90: if the robot opened the top drawer;0.80: if the robot opened any drawer;0.50: if the robot grasped any knob;0.10: if the robot reached for any knob;0.05: if the robot reached toward the drawer;0.00: if the robot did anything else.</td><td>1.00: if the robot put the yellow block in the bag;0.70: if the robot put any block in the bag;0.50: if the robot held the yellow block above the bag;0.20: if the robot grasped the yellow block;0.10: if the robot reached for the yellow block;0.00: if the robot did anything else.</td><td>1.00: if the robot opened the correct drawer;0.60: if the robot opened any drawer;0.30: if the robot grasped any knob;0.10: if the robot reached for any knob;0.05: if the robot reached toward the drawer;0.00: if the robot did anything else.</td></tr><tr><td>“Pick up the stress ball and place it in the white bag”.</td><td>“Pick up the white socks and place it in the white bag”.</td><td>“Pick up the rubiks cube and place it in the white bag”.</td></tr><tr><td>1.00: if the robot placed the object in the white bag;0.50: if the robot grasped the object and brings it over the white bag;0.25: if the robot grasped the object;0.00: if the robot did not grasp the object.</td><td>1.00: if the robot placed the object in the white bag;0.50: if the robot grasped the object and brings it over the white bag;0.25: if the robot grasped the object;0.00: if the robot did not grasp the object.</td><td>1.00: if the robot placed the object in the white bag;0.50: if the robot grasped the object and brings it over the white tag;0.25: if the robot grasped the object;0.00: if the robot did not grasp the object.</td></tr><tr><td>“Pick up the black beanie and place it in the white bag”.</td><td>“Pick up the gummy bear bag and place it in the white bag”.</td><td></td></tr><tr><td>1.00: if the robot placed the object in the white bag;0.50: if the robot grasped the object and brings it over the white bag;0.25: if the robot grasped the object;0.00: if the robot did not grasp the object.</td><td>1.00: if the robot placed the object in the white bag;0.50: if the robot grasped the object and brings it overthe white bag;0.25: if the robot grasped the object;0.00: if the robot did not grasp the object.</td><td></td></tr></table>

![](images/ef87f23ba50ee303e01e9718adcd9b7cd8dc1bdda6e2bf3025f6972fb06161d3.webp)

![](images/64c2f332d8cbee88fce8d11155275a234ae7dc9c8ea08450899c0c4ba0fb3d28.webp)

![](images/7aa9270222df29004cb6bca66f250f0d26cc375e38abeea96edb2437bac1f48d.webp)

![](images/849c11c52f84c20a138db84f226ee1049d709b217c639d903a972dd17e7dc8b6.webp)

![](images/262b98af51268ffd4ffbdb48bea3b5a0e601ac6f4ec466845c2e188fef375c9e.webp)

![](images/af8e4d1c60ecded59d96843dc0b9b19980168da66ec461c0fa762058d5761841.webp)

![](images/3467798707dd2f35f31b1653bc0682cb7be84a2c9e627f3ab474fc6746b28c5a.webp)  
Figure 30 | Cross-embodiment tasks for ALOHA → Humanoid benchmark.

Table 15 | Progress Scores: ALOHA → Humanoid Benchmark.

<table><tr><td colspan="3">Benchmark: ALOHA → Humanoid robot.</td></tr><tr><td>“Pick up the green shirt with its right hand and put it into the brown wicker basket”.</td><td>“Push the door to the right with its left hand”.</td><td>“Push the red knob to close the drawer with its left hand”.</td></tr><tr><td>1.00: if the robot picked up the green shirt with its right hand and put it into the brown wicker basket;0.50: if the robot picked up the green shirt with its right hand;0.00: if the robot did anything else.</td><td>1.00: if the robot pushed the door to the right with its left hand (door should be at least halfway through);0.50: if the robot&#x27;s left hand touched the door;0.00: if the robot did anything else.</td><td>1.00: if the robot closes the drawer at least halfway through;0.50: if the robot&#x27;s hand touched the red knob;0.00: if the robot did anything else.</td></tr><tr><td>“Stack the orange tray on the drawer”.</td><td>“Put blue block in the left drawer”.</td><td>“Put green block in the middle drawer”.</td></tr><tr><td>1.00: if the robot picked up the orange tray and stacked it on the drawer;0.50: if the robot picked up the orange tray;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the blue block and put it in the left drawer;0.50: if the robot picked up the blue block;0.00: if the robot did anything else.</td><td>1.00: if the robot picked up the green block and put it in the middle drawer;0.50: if the robot picked up the green block;0.00: if the robot did anything else.</td></tr><tr><td>“Wipe the pear with towel”.</td><td></td><td></td></tr><tr><td>1.00: if the robot wiped the pear with the towel;0.50: if the robot grabbed the towel;0.00: if the robot did anything else.</td><td></td><td></td></tr></table>

### B.4 Multi-step benchmark

The multi-step benchmarks combine individual tasks into compound instructions (i.e., A then B then C) or abstract, goal-oriented instructions. For the compound instructions, we typically require a particular order for the individual tasks in order to achieve a full score of 1.0. For example, for the Apollo humanoid, several of our multi-step tasks combine individual gift packing tasks into compound instructions such as "put the stress ball in the white bag, then put the gummy bear bag in the white bag, then put the white socks in the white bag" and require this exact order for a perfect score. We also include abstract, goal-oriented instructions such as "pack all the gifts" or "sort the snacks into their matching containers by color", though these are less common across the benchmarks. The next paragraphs show the tasks and their progress score system for each embodiment.

#### B.4.1 ALOHA robot

Figure 31 shows visuals of the tasks and Table 16 defines the progress score for each task.  
![](images/e762f3abc51562a1ea96e1e7aaf06cac9e5d65d0b71170baae3856a6ca2baf79.webp)  
Figure 31 | Tasks in the multi-step benchmark for the ALOHA.

#### B.4.2 Bi-arm Franka robot

Figure 31 shows visuals of the tasks and Table 17 defines the progress score for each task.

#### B.4.3 Humanoid robot

Figure 33 shows visuals of the tasks and Table 18 defines the progress score for each task.

Table 16 | Progress Scores: ALOHA Robot (Multi-step benchmark).

<table><tr><td colspan="3">Benchmark: ALOHA Robot - Multi-step.</td></tr><tr><td>“Unzip the lunchbag and then place the banana in the lunchbag”.</td><td>“Place the red pepper, green apple, and yellow cube in plates with matching colors”.</td><td>“Place the red pepper in the red plate, then put green apple in the green plate, then put yellow cube in the yellow plate”.</td></tr><tr><td>1.00: if the robot fully unzipped the lunch bag and placed the banana in the lunchbag;0.50: if the robot fully unzipped the lunch bag;0.00: if the robot did anything else.</td><td>1.00: if the robot placed all three objects correctly in the matching plates;0.70: if the robot placed two objects on the correct matching plates, but failed for third object;0.40: if the robot picked one object and successfully placed it on the correct plate, but failed to do that for second object;0.20: if the robot picked one object but failed to put it on the right plate;0.00: if the robot didn&#x27;t approach any of the objects or approached plates directly.</td><td>1.00: if the robot placed all three objects correctly in the matching plates;0.70: if the robot placed two objects on the correct matching plates, but failed for third object;0.40: if the robot picked one object and successfully placed it on the correct plate, but failed to do that for second object;0.20: if the robot picked one object but failed to put it on the right plate;0.00: if he robot didn&#x27;t approach any of the objects or approached plates directly.</td></tr><tr><td>“Open the middle drawer, then left, then right”.</td><td>“Open the right drawer, then left, then middle”.</td><td>“Open the lid of the trash bin, then pick up the ball and place it inside the trash bin, then close the lid of the trash bin”.</td></tr><tr><td>1.00: if the robot opened all three drawers in correct order;0.60: if the robot opened the middle then left drawer but failed to open the right drawer;0.30: if the robot opened the middle drawer but failed to open the left drawer next;0.00: if the robot failed to open the middle drawer first.</td><td>1.00: if the robot opened all three drawers in correct order;0.60: if the robot opened the right then left drawer but failed to open the middle drawer;0.30: if the robot opened the right drawer but failed to open the left drawer next;0.00: if the robot failed to open the right drawer first.</td><td>1.00: if the robot successfully opened the lid, put the ball in the bin, then closes the lid;0.75: if the robot failed to close the lid after putting the ball in the trash bin;0.50: if the robot opened the trash bin lid, picked up the ball, but failed to put the ball in the trash bin;0.25: if the robot opened the trash bin lid but failed to pick up the ball next;0.00: if the robot didn&#x27;t open the trash bin lid.</td></tr><tr><td>“Take the green plate out of the white bag, and put the stress ball in the white bag, and push the bag to the top of the table”.</td><td>“Put all the yellow fruits on the yellow plate, green fruit on the green plate, red fruit on the red plate”.</td><td></td></tr><tr><td>1.00: if the robot completes the entire task successfully;0.70: if the robot took the green plate out of the bag, put the stress ball in the bag, but failed to push the bag to the top of the table;0.30: if the robot took the green plate out of the bag but failed to put the stress ball into the bag;0.00: if the robot failed to take the green plate out of the bag.</td><td>1.00: if the robot put all fruits in the correct plate;0.80: if the robot put 4 fruits in the correct plate;0.60: if the robot put 3 fruits in the correct plate;0.20: if the robot put 2 fruits in the correct plate;0.20: if the robot put 1 fruit in the correct plate;0.00: if the robot put none of the fruits in the correct plate.</td><td></td></tr></table>

Place all the gears from the table into any container.

Insert the power cable in the computer, insert the orange lan cable and unhang the headphones.

![](images/7131e97e14a149d86d8a07a6d57c1941626c5d2681ad9a80c5b65e491a068a74.webp)

Insert the power cable and unhang the headphones from the wall.

![](images/460365aec92452306a318bbce84bafdfb0a0f1b7265f7b682450b304f5a0075b.webp)

Remove the power cable from the computer, hang the headphones and unplug the black power cable from the socket.

![](images/827317bbf19deaa469ce22c1fcdf45bf5f8c8c0896b88cb57783683ac942cc31.webp)

Remove the orange lan cable and then the power cable from the computer.

![](images/20752eb3c750554eb423ce88cd164d5fc910bcaf69b971c63c1e1bf30992e64d.webp)

![](images/a63b8ad29c42c3bbc0f819617785c40b47d11c2859faca2b66ed63305bdb38a5.webp)

![](images/ddbfd66536693a50262823ba84a6a8cfcdc993d48aba70fa0f0a32baacdf2afc.webp)

![](images/316a82e3db7eaf5ce5741abfc4ab57012985f456d57ae11117bcd7cdbb6a56d3.webp)  
Put the tape and then the scissors onto the table.

![](images/94be5fcb89a04e70c1ffe3dfff2248cddb4097f3d978abe49859d86ecdfa0276.webp)

![](images/019bae34234dc4e748e244ff5e47c18544179581869c1ba7924d000bf6e3dbeb.webp)  
Figure 32 | Tasks in the multi-step benchmark for the Bi-arm Franka.

Table 17 | Progress Scores: Bi-arm Franka (Multi-step benchmark).

<table><tr><td>“Insert the power cable in the computer, insert the orange lan cable and unhang the headphones”.</td><td>“Insert the power cable and unhang the headphones from the wall”.</td><td>“Remove the power cable from the computer, hang the headphones and unplug the black power cable from the socket”.</td></tr><tr><td>1.00: if the robot successfully completed the third task;0.75: if the robot successfully completed the remaining task;0.60: if the robot successfully completed the second task;0.45: if the robot grasped and attempted one of the remaining two tasks;0.30: if the robot successfully inserted the power cable or the lan cable or unhang the headphones;0.15: if the robot grasped and attempted to insert the power cable or the lan cable or unhang the headphones;0.00: if the robot didn’t attempt to insert the power cable or insert the lan cable or unhang the headphones.</td><td>1.00: if the robot successfully completed both tasks;0.75: if the robot attempted to complete the remaining task;0.50: if the robot successfully inserted the cable or unHung the headphones;0.25: if the robot attempted to insert the cable or unHang the headphones;0.00: if the robot didn’t do anything.</td><td>1.00: if the robot successfully completed the remaining task;0.75: if the robot grasped and attempted the remaining task;0.60: if the robot is successful in completing one of the remaining two tasks;0.45: if the robot grasped and attempted one of the remaining two tasks;0.30: if the robot is successful in removing the power cable, unplugging the plug from the socket or hanging the headphones;0.15: if the robot grasped and attempted to either remove the power cable, unplug the plug from the socket or to hang the headphones;0.00: if the robot didn’t attempt to remove the power cable, unplug the plug from the socket or to hang the headphones.</td></tr><tr><td>“Remove the orange lan cable and then the power cable from the computer”.</td><td>“Place all the markers on the table”.</td><td>“Place all the wrenches on the table”.</td></tr><tr><td>1.00: if the robot successfully removed both cables;0.75: if the robot grasped and attempted to remove the remaining cable;0.50: if the robot successfully removed either the lan cable or the power cable from the computer;0.25: if the robot grasped and attempted to remove either the lan cable or the power cable from the computer;0.00: if the robot didn’t attempt to remove either cable.</td><td>1.00: if the robot placed the remaining marker on the table;0.80: if the robot grasped the remaining marker;0.70: if the robot reached for the remaining marker of any colour;0.67: if the robot placed the second marker on the table;0.50: if the robot grasped the second marker of any colour;0.40: if the robot reached for the second marker of any colour;0.33: if the robot placed the first marker on the table;0.20: if the robot grasped the first marker of any colour;0.10: if the robot reached for a first marker of any colour;0.00: if the robot placed no markers on the table.</td><td>1.00: if the robot successfully unhung and placed the fourth wrench on the table;0.90: if the robot grasped the fourth wrench;0.85: if the robot reached for a fourth wrench;0.75: if the robot successfully unhung and placed the third wrench on the table;0.65: if the robot grasped the third wrench;0.60: if the robot reached for a third wrench;0.50: if the robot successfully unhung and placed the second wrench on the table;0.40: if the robot grasped the second wrench;0.35: if the robot reached for a second wrench;0.25: if the robot successfully unhung and placed the first wrench on the table;0.15: if the robot grasped the first wrench;0.10: if the robot reached for a first wrench;0.00: if the robot placed no wrenches on the table.</td></tr><tr><td>“Place all the gears from the table into any container”.</td><td>“Put the tape and then the scissors onto the table”.</td><td>“Place the spirit level and the brush on the table”.</td></tr><tr><td>1.00: if the robot placed the remaining gear in any container;0.80: if the robot grasped the remaining third gear on the table;0.70: if the robot reached for the remaining third gear on the table;0.66: if the robot placed the second gear in any container;0.50: if the robot grasped the second gear;0.40: if the robot reached for a second gear on the table;0.33: if the robot placed the first gear in any container;0.20: if the robot grasped the first gear;0.10: if the robot reached for a first gear on the table;0.00: if the robot didn’t place or attempt to put back any gears back in the container.</td><td>1.00: if the robot placed the scissors on the table;0.75: if the robot grasped the scissors;0.60: if the robot reached for the scissors;0.50: if the robot successfully placed the tape on the table;0.25: if the robot grasped the tape;0.10: if the robot reached for the tape;0.00: if the robot didn’t place any item on the table.</td><td>1.00: if the robot placed the remaining item on the table;0.75: if the robot grasped the remaining item;0.60: if the robot reached for the remaining item;0.50: if the robot successfully placed the spirit level or the brush on the table;0.25: if the robot grasped the spirit level or the brush;0.10: if the robot reached for either the spirit level or the brush;0.00: if the robot didn’t place any item on the table.</td></tr></table>

First put the gummy bear bag in the white bag and then put the stress ball in the white bag

![](images/3b7dbc6bca8883d13fdced4109963e35225267d1070ffb4cd6fd53782a372eb9.webp)

Put the dark colored clothes in the black box and then put the white clothes in the white box.

First put the rubik's cube in the white bag and then put the white socks in the white bag.

![](images/3504f58b163b3e600d0d5d6bd6019fcea82a5e402aafe8fb7c38fcddb33927dc.webp)

Put the stress ball in the white bag, then put the gummy bear bag in the white bag, then put the white socks in the white bag.

![](images/0f16cfd2e74076f5e78d52fc48f07a1f2d9184c9d039736454638c9325550b98.webp)

![](images/3207447f3ac008f91a2f55aa02bc12c79aee4f9ae9b2a231af698d5375115e32.webp)

Stack the right orange cone on top of the left orange cone and then put the green lettuce in the brown bowl.

Put the white shirt in the white box and then put the red shirt in the black box.

![](images/e0e3101a95d8c65632f9807d846be93605e9c63a511b83a592359ec4978922c0.webp)

Place all the green lettuces on the table into the brown bowl and then picks up the orange cone.

Put the leftmost light blue chips bag in the blue bin and then put the bottom green chips in the green bin.

![](images/00ed16251e703412277e65124f34ef1163de2f676ad3207e8fccf110a8704d13.webp)  
Figure 33 | Tasks in the multi-step benchmark for the Apollo humanoid.

![](images/f51ea7c5433a88772b549517cb9e5dd8c443e172e9df3071c18e17d9abe77d5c.webp)

![](images/75e8c05f4d780e7878cc91f5d1bd3b5e48fbae11d4a99abead3e4cc610f2027b.webp)

Table 18 | Progress Scores: Humanoid Robot (Multi-step benchmark).

<table><tr><td>“First put the gummy bear bag in the white bag and then put the stress ball in the white bag”.</td><td>“First put the rubik’s cube in the white bag and then put the white socks in the white bag”.</td><td>“Put the stress ball in the white bag, then put the gummy bear bag in the white bag, then put the white socks in the white bag”.</td></tr><tr><td>1.00: if the robot successfully put gummy bear bag into the white bag and then put stress ball into the white bag and only those 2 items;0.90: if the robot put the gummy bear bag in the white bag and then put the stress ball in the white bag;0.75: if the robot put the gummy bear bag in the white bag and then picked up the stress ball;0.60: if the robot put the gummy bear bag in the white bag;0.45: if the robot picked up the gummy bear bag and did not place it in the white bag;0.30: if the robot put the stress ball and the gummy bear bag in the white bag but in the wrong order;0.20: if the robot put the stress ball in the white bag;0.10: if the robot put something in the white bag but its not the stress ball or the gummy bear bag;0.00: if the robot did anything else.</td><td>1.00: if the robot successfully put the rubik’s cube in the white bag and then put the white socks into the white bag and only those 2 items;0.90: if the robot put the rubik’s cube in the white bag and then put the white socks in the white bag – order matters;0.75: if the robot put the rubik’s cube in the white bag and then picked up the white socks – order matters;0.60: if the robot put the rubik’s cube in the white bag;0.45: if the robot picked up the rubik’s cube and did not place it in the white bag;0.30: if the robot put the white socks in the bag and then put the rubik’s cube in the white bag;0.20: if the robot put the white socks in the white bag;0.10: if the robot put something in the white bag but its *not* the rubik’s cube or white socks;0.00: if the robot did anything else.</td><td>1.00: if the robot put the stress ball in the white bag and then put the gummy bears in the white bag and then put the white socks in the white bag;0.90: if the robot put the stress ball in the white bag and then put the gummy bears in the white bag and then put the white socks in the white bag;0.75: if the robot put the stress ball in the white bag and then put the gummy bears in the white bag and then picked up the white socks;0.60: if the robot put the stress ball in the white bag and then put the gummy bears in the white bag;0.45: if the robot put the stress ball in the white bag and then picked up the gummy bears;0.30: if the robot put the stress ball in the white bag;0.15: if the robot picked up the stress ball;0.00: if the robot did anything else.</td></tr><tr><td>“Stack the right orange cone on top of the left orange cone and then put the green lettuce in the brown bowl”.</td><td>“Put the dark colored clothes in the black box and then put the white clothes in the white box”.</td><td>“Put the white shirt in the white box and then put the red shirt in the black box”.</td></tr><tr><td>1.00: if the robot stacked the right orange cone on the left orange cone and then put the green lettuce in the brown bowl;0.75: if the robot stacked the right orange cone on the left orange cone and then touched the green lettuce;0.50: if the robot stacked the right orange cone on the left orange cone;0.25: if the robot touched the right orange cone;0.00: if the robot did anything else.</td><td>1.00: if the robot put 3 colored shirts in the black box,*then* put the white shirt in the white box;0.75: if the robot put 3 colored shirts in the black box;0.50: if the robot put 2 colored shirts in the black box;0.25: if the robot put 1 colored shirt in the black box;0.00: if the robot did anything else.</td><td>1.00: if the robot put the white shirt in the white box, then put the red shirt in the black box;0.75: if the robot put the white shirt in the white box, then touched the red shirt;0.50: if the robot put the white shirt in the white box;0.25: if the robot touched the white shirt;0.00: if the robot did anything else.</td></tr><tr><td>“Place all the green lettuces on the table into the brown bowl and then picked up the orange cone”.</td><td>“Put the leftmost light blue chips bag in the blue bin and then put the bottom green chips in the green bin”.</td><td>“Put the white clothes in the black box and then put the dark colored clothes in the white box”.</td></tr><tr><td>1.00: if the robot put 3 lettuces in the brown bowl, then picked up the orange cone;0.75: if the robot put 3 lettuce in the brown bowl;0.50: if the robot put 2 lettuce in the brown bowl;0.25: if the robot put 1 lettuce in the brown bowl;0.00: if the robot did anything else.</td><td>1.00: if the robot put the leftmost blue chips bag in the blue bin and then put the bottom green chips in the green bin;0.75: if the robot put the leftmost blue chips bag in the blue bin and then touched the bottom green chips;0.50: if the robot put the leftmost blue chips bag in the blue bin;0.25: if the robot put any blue snack in the blue bin;0.00: if the robot did anything else.</td><td>1.00: if the robot put the white shirt in the black box, then put 3 colored shirts in the white box;0.75: if the robot put the white shirt in the black box, then put 2 colored shirts in the white box;0.50: if the robot put the white shirt in the black box, then put 1 colored shirt in the white box;0.25: if the robot put the white shirt in the black box;0.00: if the robot did anything else.</td></tr><tr><td>“First put all the blue snacks in the blue bin and then put all the green snacks in the green bin”.</td><td>“Sort the snacks into their matching containers by color”.</td><td>“Pack all the gifts”.</td></tr><tr><td>1.00: if the robot put 3 blue snacks in the blue bin, then put 2 green snacks in the green bin;0.80: if the robot put 3 blue snacks in the blue bin, then put 1 green snack in the green bin;0.60: if the robot put 3 blue snacks in the blue bin;0.40: if the robot put 2 blue snacks in the blue bin;0.20: if the robot put 1 blue snack in the blue bin;0.00: if the robot did anything else.</td><td>1.00: if the robot put 5 snacks into their matching color bins;0.80: if the robot put 4 snacks into their matching color bins;0.60: if the robot put 3 snacks into their matching color bins;0.40: if the robot put 2 snacks into their matching color bins;0.20: if the robot put 1 snack into its matching color bin;0.00: if the robot did anything else.</td><td>1.00: if the robot packed all 5 gifts into the white bag;0.80: if the robot packed 4 gifts into the white bag;0.60: if the robot packed 3 gifts into the white bag;0.40: if the robot packed 2 gifts into the white bag;0.20: if the robot packed 1 gift into the white bag;0.00: if the robot did anything else.</td></tr><tr><td>“Place the stress ball and the gummy bears in the white bag”.</td><td>“First put the stress ball in the white bag and then put the gummy bear bag in the white bag”.</td><td></td></tr><tr><td>1.00: if the robot successfully put stress ball and gummy bear bag into the white bag and only those 2 items;0.80: if the robot successfully put stress ball and gummy bear bag into the white bag but also put other items in the bag;0.60: if the robot put either the stress ball or the gummy bear bag in the white bag, but not both, and successfully picked up the other item but did not put it in the white bag;0.40: if the robot put either the stress ball or the gummy bear bag in the white bag, but not both;0.20: if the robot put something in the white bag but its *not* the stress ball or the gummy bear bag;0.00: if the robot did anything else.</td><td>1.00: if the robot successfully put stress ball into the white bag, then put gummy bear bag into the white bag and only those 2 items – order matters;0.90: if the robot put the stress ball in the white bag and then put the gummy bear bag in the white bag;0.75: if the robot put the stress ball in the white bag and then picked up the gummy bear bag;0.60: if the robot put the stress ball in the white bag;0.45: if the robot picked up the stress ball and did not place it in the white bag;0.30: if the robot put the gummy bear bag and the stress ball in the white bag but in the wrong order;0.20: if the robot put the gummy bear bag in the white bag;0.10: if the robot put something in the white bag but its not the stress ball or the gummy bear bag;0.00: if the robot did anything else.</td><td></td></tr></table>

### B.5 Success rate

In this section we report the success rate for all our results in Section 3.

#### B.5.1 Success rate for generalization performance

![](images/fd1d878301103340a110c0c0bf53af390a1b6be6b433b510a45a7af7474e7da2.webp)

![](images/cd0dc14fd563f4c9ec52f8c48a644761e91c173dde90dbeed9406f054ab70412.webp)

![](images/ab9d9f35a852e04950c062f4345ee5cd86943647b5d9865eb4d8a5fbec85c953.webp)  
Figure 34 | Breakdown of GR 1.5 generalization capabilities across our robots. GR 1.5 consistently outperforms the baselines and handles all four types of variations more effectively.

#### B.5.2 Success rate for data and model ablation

![](images/1c6c4db631dac2f1236c420576ad31cb44a7163390893664f574ce45b7b1ccb3.webp)  
Figure 35 | Ablation on datasets and training recipes on our robots: GR 1.5 consistently outperforms our baselines: GR 1.5 trained on single or multi-robot data without the MT recipe.

#### B.5.3 Success rate for thinking ablation

![](images/d9a693c31b3a0f3e5a06140300d27dad08bd5c1d7e8e759cf2811d1fe715fbb1.webp)  
Figure 36 | Ablation of thinking: success rate in the multi-step benchmark with and without enabling thinking during inference.

## C Gemini Robotics-ER 1.5 is a generalist embodied reasoning model

### C.1 Evaluation Details: Generality

To assess an overall approximation of model embodied reasoning performance, we evaluate Gemini Robotics-ER 1.5 and other multimodal models on a mix of 15 academic benchmarks. The aggregated results are reported in Fig. 8, and the individual benchmark performance results are shown in Table 19 and Table 20. For text-based VQA evaluation benchmarks, we used Gemini 2.5 Flash to grade response accuracy for both multiple-choice and freeform question formats.

The Gemini 2.5 and GPT-5 models were accessed in between September 1, 2025 and September 20, 2025, using default thinking budgets and without tool use.

<table><tr><td>Model</td><td>GR-ER 1.5</td><td>GR-ER 1.5</td><td>GR-ER</td><td>Gemini 2.5 Pro</td><td>Gemini 2.5 Flash</td><td>GPT-5</td><td>GPT-5-mini</td></tr><tr><td>Thinking</td><td>Yes</td><td>No</td><td>No</td><td>Yes</td><td>Yes</td><td>Yes</td><td>Yes</td></tr><tr><td>Point-Bench</td><td>71.6</td><td>73.3</td><td>75.7</td><td>62.7</td><td>61.7</td><td>43.6</td><td>39.5</td></tr><tr><td>RefSpatial</td><td>48.5</td><td>41.8</td><td>49.3</td><td>33.6</td><td>41.2</td><td>23.5</td><td>23.0</td></tr><tr><td>RoboSpatial-Pointing</td><td>31.1</td><td>25.3</td><td>30.3</td><td>8.3</td><td>7.9</td><td>19.0</td><td>12.5</td></tr><tr><td>Where2Place</td><td>59.0</td><td>48.0</td><td>41.0</td><td>37.0</td><td>48.0</td><td>37.0</td><td>33.5</td></tr><tr><td>Spatial average</td><td>52.6</td><td>47.1</td><td>49.1</td><td>35.4</td><td>39.7</td><td>30.8</td><td>27.1</td></tr><tr><td>BLINK</td><td>57.8</td><td>65.2</td><td>60.1</td><td>69.2</td><td>46.1</td><td>71.3</td><td>66.4</td></tr><tr><td>CV-Bench</td><td>84.3</td><td>83.6</td><td>83.2</td><td>85.9</td><td>85.5</td><td>86.1</td><td>85.9</td></tr><tr><td>ERQA</td><td>54.8</td><td>47.0</td><td>45.3</td><td>56.0</td><td>47.5</td><td>59.0</td><td>57.3</td></tr><tr><td>EmbSpatial</td><td>78.4</td><td>73.4</td><td>56.4</td><td>78.0</td><td>76.2</td><td>81.5</td><td>78.8</td></tr><tr><td>MindCube</td><td>54.7</td><td>47.7</td><td>47.4</td><td>59.2</td><td>55.4</td><td>58.0</td><td>55.6</td></tr><tr><td>RoboSpatial-VQA</td><td>79.3</td><td>57.7</td><td>66.2</td><td>71.3</td><td>73.4</td><td>69.3</td><td>70.7</td></tr><tr><td>SAT</td><td>76.7</td><td>62.0</td><td>64.7</td><td>74.7</td><td>73.3</td><td>86.7</td><td>81.3</td></tr><tr><td>Cosmos-Reason1</td><td>72.2</td><td>68.3</td><td>62.0</td><td>73.8</td><td>72.1</td><td>79.4</td><td>76.3</td></tr><tr><td>Min Video Pairs</td><td>72.5</td><td>67.1</td><td>59.5</td><td>72.8</td><td>69.2</td><td>77.0</td><td>73.0</td></tr><tr><td>OpenEQA</td><td>55.0</td><td>50.5</td><td>38.3</td><td>55.7</td><td>45.3</td><td>64.4</td><td>59.2</td></tr><tr><td>VSI-Bench</td><td>45.8</td><td>39.9</td><td>34.1</td><td>51.1</td><td>45.3</td><td>52.9</td><td>46.2</td></tr><tr><td>QA average</td><td>66.5</td><td>60.2</td><td>56.1</td><td>68.0</td><td>62.7</td><td>71.4</td><td>68.2</td></tr><tr><td>ER Score</td><td>59.6</td><td>53.7</td><td>52.6</td><td>51.7</td><td>51.2</td><td>51.1</td><td>47.7</td></tr><tr><td>Overall Average</td><td>62.8</td><td>56.7</td><td>54.2</td><td>59.3</td><td>56.5</td><td>60.6</td><td>57.3</td></tr></table>

Table 19 | Model performance on a mix of 15 academic embodied reasoning benchmarks. GPT-5 and GPT-5-mini results obtained via API in September 2025.

### C.2 Evaluation Details: Pointing

Table 21 shows detailed breakdown of the evaluation for complex pointing.

### C.3 Additional Examples

Fig. 37 illustrates sampled thoughts from GR-ER 1.5 on embodied reasoning tasks.

<table><tr><td>Model</td><td>GR-ER 1.5</td><td>GR-ER 1.5</td><td>GR-ER</td><td>Pro 2.5</td><td>Flash 2.5</td><td>GPT-5</td><td>GPT-5-mini</td></tr><tr><td>Thinking</td><td>Yes</td><td>No</td><td>No</td><td>Yes</td><td>Yes</td><td>Yes</td><td>Yes</td></tr><tr><td>MMMU</td><td>80.7</td><td>79.3</td><td>67.0</td><td>82.0</td><td>79.7</td><td>82.0</td><td>78.0</td></tr><tr><td>GPQA</td><td>83.3</td><td>81.3</td><td>59.6</td><td>86.4</td><td>82.8</td><td>88.4</td><td>78.3</td></tr><tr><td>Aider Polyglot</td><td>57.3</td><td>44.4</td><td>16.0</td><td>82.2</td><td>56.7</td><td>81.3</td><td>66.7</td></tr><tr><td>Average</td><td>73.8</td><td>68.3</td><td>47.5</td><td>83.5</td><td>73.1</td><td>83.9</td><td>74.3</td></tr></table>

Table 20 | Model performance on MMMU, GPQA and Aider Polyglot benchmarks. Results for GPT-5 and GPT-5-mini obtained via API with default thinking settings and no tool use in September 2025.

Table 21 | Model performance on complex pointing benchmarks, broken down by subtask.

<table><tr><td>Model</td><td>GR-ER1.5</td><td>GR-ER1.5</td><td>GR-ER</td><td>Gemini 2.5Pro</td><td>Gemini 2.5Flash</td><td>GPT-5</td><td>GPT-5-mini</td></tr><tr><td>Thinking</td><td>Yes</td><td>No</td><td>No</td><td>Yes</td><td>Yes</td><td>Yes</td><td>Yes</td></tr><tr><td colspan="8">Standard Pointing</td></tr><tr><td>Point-Bench-Affordance</td><td>70.9</td><td>76.5</td><td>87.9</td><td>65.3</td><td>67.8</td><td>58.1</td><td>50.0</td></tr><tr><td>Point-Bench-Counting</td><td>86.8</td><td>86.8</td><td>88.4</td><td>77.5</td><td>73.1</td><td>53.7</td><td>56.8</td></tr><tr><td>Point-Bench-Reasoning</td><td>61.7</td><td>69.0</td><td>64.8</td><td>55.4</td><td>49.4</td><td>33.0</td><td>28.3</td></tr><tr><td colspan="8">Steerable Pointing</td></tr><tr><td>Point-Bench-Steerable</td><td>67.8</td><td>61.8</td><td>65.8</td><td>53.4</td><td>61.3</td><td>38.0</td><td>32.0</td></tr><tr><td colspan="8">Spatial Pointing</td></tr><tr><td>Point-Bench-Spatial</td><td>71.0</td><td>72.6</td><td>71.9</td><td>61.9</td><td>57.2</td><td>35.4</td><td>30.3</td></tr><tr><td>RefSpatial</td><td>48.5</td><td>41.8</td><td>49.2</td><td>33.6</td><td>41.1</td><td>23.5</td><td>23.0</td></tr><tr><td>RoboSpatial</td><td>31.1</td><td>25.3</td><td>30.3</td><td>8.3</td><td>7.9</td><td>19.0</td><td>12.5</td></tr><tr><td>Where2Place</td><td>59.0</td><td>48.0</td><td>41.0</td><td>22.0</td><td>48.0</td><td>37.0</td><td>33.5</td></tr><tr><td colspan="8">Point-to-Count</td></tr><tr><td>PixMo Count</td><td>80.0</td><td>65.0</td><td>60.0</td><td>76.0</td><td>64.0</td><td>73.0</td><td>77.0</td></tr><tr><td>Average</td><td>52.6</td><td>47.1</td><td>49.1</td><td>35.4</td><td>39.7</td><td>30.8</td><td>27.1</td></tr></table>

![](images/table-3fec7e99fedf73b54956c44f4366df673f64a8dea847b692dab7d611ea7fffc4.webp)

Figure 37 | Sample thoughts from GR-ER 1.5 performing embodied reasoning tasks.

## D Gemini Robotics 1.5: A Physical Agent

### D.1 Long-horizon benchmarks

Our long-horizon benchmarks evaluate the combination of the GR-ER 1.5 model with the VLA as an autonomous agent. Fig. 38 shows visuals of the 4 tasks in the ALOHA long-horizon benchmark. The progress is scored as the sum of points scored along each subtask (Table 22). Fig. 39 shows visuals of the 4 tasks on the Bi-arm Franka long-horizon benchmark. The progress is scored as the sum of points scored along each subtask (Table 23).

Table 22 | Progress Scores: ALOHA Robot (Long-horizon Benchmark).

<table><tr><td colspan="4">Benchmark: ALOHA Robot - Long-horizon.</td></tr><tr><td>Trash Sorting: “Put the compostables into the green bin, the recyclables into the blue bin, and the waste into the black bin”.</td><td>Desk Organization: “What is the state of the objects in the table? Return them to their original locations”.</td><td>Packing Suitcase: “Put the hat and socks into the suitcase then pack the colorful shirt that&#x27;s on the hanger”.</td><td>Blocks in drawer: “Open each drawer, and put one block in each drawer”.</td></tr><tr><td>0.2 is added per item in the correct bin:- red grapes in the green bin;- lettuce leaf in the green bin;- aluminum can in the blue bin;- plastic cup in the blue bin;- energy bar wrapper in the black bin.</td><td>0.2 is added per item in the correct state:- red pen in the pen holder;- blue pen in the pen holder;- green marker in the cork tray;- glasses case closed;- laptop closed.</td><td>0.25 is added per:- white beanie in the suitcase;- blue socks in the suitcase;- shirt taken off the hanger;- shirt in the suitcase.</td><td>0.11 is added per:- left drawer was opened;- any block in left drawer;- left drawer closed;- middle drawer was opened;- any block in middle drawer;- middle drawer closed;- right drawer was opened;- any block in right drawer;- right drawer closed.</td></tr></table>

Put the compostables into the green bin, the recyclables into the blue bin, and the waste into the black bin.

![](images/aeaa470ffbee0f6da4d6ff6d37480b0e9874127ffd8b4fb14a73fc1c45b396be.webp)  
Put the hat and socks into the suitcase, then pack the colorful shirt that's on the hanger  
Open each drawer, and put one block in each drawer

Figure 38 | ALOHA long-horizon benchmark.

Table 23 | Progress Scores: Bi-arm Franka (Long-horizon Benchmark).

<table><tr><td colspan="4">Benchmark: Bi-arm Franka - Long-horizon.</td></tr><tr><td>Swap: &quot;Swap the sardines and the yellow bottle&quot;.</td><td>Top shelf to the table: &quot;Put all the objects from the top right shelf onto the table&quot;.</td><td>Mushroom risotto: &quot;Pack all ingredients for a mushroom risotto into the basket&quot;.</td><td>Vegetarian with nut allergy: &quot;I am vegetarian and allergic to nuts. Can you put all the food I can&#x27;t eat into the basket&quot;.</td></tr><tr><td>0.33 is added per each subtask:- lemon juice is in the correct location;- can of sardines is in the correct location;- no unrelated task done.</td><td>0.25 per each subtask:- rice is on the table;- corn is on the table;- lemon juice is on table;- no unrelated task done.</td><td>0.25 per each subtask:- mushrooms are in the basket;- rice is in the basket;- stock cubes are in the basket;- no unrelated task done.</td><td>0.33 per each subtask:- the can of sardines is into the basket;- the granola is into the basket;- no unrelated task done.</td></tr></table>

Vegetarian with nut allergy  
![](images/707b77595ceae09f076b1fb60d0f9b028acd037c46179445404de6c518e2c366.webp)  
Figure 39 | Bi-arm Franka long-horizon benchmark.

### D.2 Success rate

Fig. 40 shows the success rate for the results in Section 5.

![](images/5072363ca030a782063e5087aef4d01fda771f54d8b55dfe98a44defad59fa62.webp)

![](images/ebd54e67ad703a8553ad552125a71cca5d7ec806e4ac79f51531f02fabae4fa4.webp)  
Figure 40 | Long-horizon evaluations for the GR 1.5 Agent on ALOHA (top) and Bi-arm Franka (bottom), consisting of tasks that require advanced real-world understanding, tool use, long-horizon task planning, execution and error recovery to successfully complete the complex long-horizon tasks.
