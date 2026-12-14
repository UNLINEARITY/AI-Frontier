---
id: google:gemini-robotics-technical-report
title: Gemini Robotics: Bringing AI into the Physical World
source_url: https://arxiv.org/abs/2503.20020v1
source_sha256: f2c1ab4e73a76013b9ebf5a4ff90bb3d291eee0730304d3ebf4531256a204b78
arxiv_id: 2503.20020
arxiv_version: v1
arxiv_eprint_sha256: ece1299b02979a60978b41e3ca937c8630018e5557fc2629690797accb3c7438
arxiv_main_tex: main.tex
---
# Gemini Robotics: Bringing AI into the Physical World

Gemini Robotics Team, Google DeepMind[^1]

# 1 Introduction

![](images/3f29fc99ebd8c969991466b8e38caaa82935418d2aba0cf067d1f6f055060227.webp)

Figure 1: Overview of the Gemini Robotics family of embodied AI models. Gemini 2.0 already exhibits capabilities relevant to robotics such as semantic safety understanding and long contexts. The robotics-specific training and the optional specialization processes enable the Gemini Robotics models to exhibit a variety of robotics-specific capabilities. The models generate dexterous and reactive motions, can be quickly adapted to new embodiments, and use advanced visuo-spatial reasoning to inform actions.

The remarkable progress of modern artificial intelligence (AI) models – with pre-training on large-scale datasets – has redefined information processing, demonstrating proficiency and generalization across diverse modalities such as text, images, audio, and video. This has opened a vast landscape of opportunities for interactive and assistive systems within the digital realm, ranging from multimodal chatbots to virtual assistants. However, realizing the potential of general-purpose autonomous AI in the physical world requires a substantial shift from the digital world, where physically grounded AI agents must demonstrate robust human-level *embodied reasoning*: The set of world knowledge that encompasses the fundamental concepts which are critical for operating and acting in an inherently physically embodied world. While, as humans, we take for granted our embodied reasoning abilities – such as perceiving the 3D structure of environments, interpreting complex inter-object relationships, or understanding intuitive physics – these capabilities form an important basis for any embodied AI agent. Furthermore, an embodied AI agent must also go beyond passively understanding the spatial and physical concepts of the real world; it must also learn to take actions that have direct effects on their external environment, bridging the gap between passive perception and active physical interaction.

With the recent advancements in robotics hardware, there is exciting potential for creating embodied AI agents that can perform highly dexterous tasks. With this in mind, we ask: What would it take to endow a state-of-the-art digital AI model with the embodied reasoning capabilities needed to interact with our world in a general and dexterous manner?

Our thesis is predicated on harnessing the advanced multimodal understanding and reasoning capabilities inherent in frontier Vision-Language Models (VLMs), such as Gemini 2.0. The generalized comprehension afforded by these foundation models, with their ability to interpret visual inputs and complex text instructions, forms a powerful foundation for building embodied agents. This endeavor hinges on two fundamental components. First, Gemini needs to acquire robust embodied reasoning, gaining the ability to understand the rich geometric and temporal-spatial details of the physical world. Second, we must ground this embodied reasoning in the physical world by enabling Gemini to speak the language of physical actions, understanding contact physics, dynamics, and the intricacies of real-world interactions. Ultimately, these pieces must coalesce to enable fast, safe and dexterous control of robots in the real world.

![](images/6a582a9c0762388bc40f49a706ef9adfb0b65b080045dc6d069afc7ebfad09db.webp)

Figure 2: Gemini 2.0 excels at embodied reasoning capabilities — detecting objects and points in 2D, leveraging 2D pointing for grasping and trajectories, and corresponding points and detecting objects in 3D. All results shown are obtained with Gemini 2.0 Flash.

To this end, we introduce the Gemini Robotics family of embodied AI models, built on top of Gemini 2.0, our most advanced multimodal foundation model. We first validate the performance and generality of the base Gemini 2.0’s innate embodied reasoning capabilities with a new open-source general embodied reasoning benchmark, **ERQA**. We then introduce two models: The first model is **Gemini Robotics-ER**, a VLM with strong embodied reasoning capabilities at its core, exhibiting generalization across a wide range of embodied reasoning tasks while also maintaining its core foundation model capabilities. Gemini Robotics-ER exhibits strong performance on multiple capabilities critical for understanding the physical world, ranging from 3D perception to detailed pointing to robot state estimation and affordance prediction via code. The second model is **Gemini Robotics**, a state-of-the-art Vision-Language-Action (VLA) model that connects strong embodied reasoning priors to dexterous low-level control of real-world robots to solve challenging manipulation tasks. As a generalist VLA, Gemini Robotics can perform a wide array of diverse and complicated tasks, while also closely following language guidance and generalizing to distribution shifts in instructions, visuals, and motions. To emphasize the flexibility and generality of the Gemini Robotics models, we also introduce an optional specialization stage, which demonstrates how Gemini Robotics can be adapted for extreme dexterity, for advanced reasoning in difficult generalization settings, and for controlling completely new robot embodiments. Finally, we discuss the safety implications of training large robotics models such as the Gemini Robotics models, and provide guidelines for how to study such challenges in the context of VLAs. Specifically, this report highlights:

1.  **ERQA**: An open-source benchmark specifically designed to evaluate embodied reasoning capabilities of multimodal models, addressing the lack of benchmarks that go beyond assessing atomic capabilities and facilitating standardized assessment and future research.

2.  **Gemini Robotics-ER**: A VLM demonstrating enhanced embodied reasoning capabilities.

3.  **Gemini Robotics**: A VLA model resulting from the integration of robot action data, enabling high-frequency dexterous control, robust generalization and fast adaptation across diverse robotic tasks and embodiments.

4.  **Responsible Development**: We discuss and exercise responsible development of our family of models in alignment with Google AI Principles carefully studying the societal benefits and risks of our models, and potential risk mitigation.

The Gemini Robotics models serve as an initial step towards more generally capable robots. We believe that, ultimately, harnessing the embodied reasoning capabilities from internet scale data, grounded with action data from real world interactions, can enable robots to deeply understand the physical world and act competently. This understanding will empower them to achieve even the most challenging goals with generality and sophistication that has so far seemed out of reach for robotic systems.

# 2 Embodied Reasoning with Gemini 2.0

Gemini 2.0 is a Vision-Language Model (VLM) that is capable of going beyond tasks that only require visual understanding and language processing. In particular, this model exhibits advanced *embodied reasoning* (ER) capabilities. We define ER as the ability of a Vision-Language Model to ground objects and spatial concepts in the real world, and the ability to synthesize those signals for downstream robotics applications. See some examples of such capabilities in Fig. 2. In Sec. 2.1, we first introduce a benchmark for evaluating a broad spectrum of ER capabilities and show that Gemini 2.0 models are state-of-the-art. In Sec. 2.2, we demonstrate the wide range of specific ER capabilities enabled by Gemini 2.0. Finally, in Sec. 2.3, we showcase how these capabilities can be put to use in robotics applications without the need for fine-tuning on robot action data, enabling use cases such as zero-shot control via code generation and few-shot robot control via in-context learning.

## 2.1 Embodied Reasoning Question Answering (ERQA) Benchmark

![](images/cc7d9c01e8eaf0c32bb103d3a5a8b6119dab2d9b76ee34fb315c72fd24b0b5bb.webp)

Figure 3: Example questions from the Embodied Reasoning Question Answering (ERQA) benchmark, with answers in bold.

![](images/5b3db4368e88f2c11f2bc32dadb3a382b364f03200f08342af0071daf72f7cce.webp)

Figure 4: ERQA question categories.

To capture progress in embodied reasoning for VLMs, we introduce ERQA, short for Embodied Reasoning Question Answering, a benchmark that focuses specifically on capabilities likely required by an embodied agent interacting with the physical world. ERQA consists of $400$ multiple choice Visual Question Answering (VQA)-style questions across a wide variety of categories, including spatial reasoning, trajectory reasoning, action reasoning, state estimation, pointing, multi-view reasoning, and task reasoning. A breakdown of the distribution of question types is in Fig. 4. Of the $400$ questions 28% have more than one image in the prompt — these questions that require corresponding concepts across multiple images tend to be more challenging than single-image questions.

ERQA is complementary to existing VLM benchmarks, which tend to highlight more atomic capabilities (e.g., object recognition, counting, localization), but in most cases do not take sufficient account of the broader set of capabilities needed to act in the physical world. Fig. 3 shows some example questions and answers of our ERQA. Some questions require the VLM to recognize and register objects across multiple frames; others require reasoning about objects’ affordances and 3D relationships with the rest of the scene. Full details of the benchmark can be found at <https://github.com/embodiedreasoning/ERQA>.

|  | Gemini | GPT | Claude |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5 (lr)6-7 (lr)8-8 Benchmark | 1.5 Flash | 1.5 Pro | 2.0 Flash | 2.0 Pro Experimental | 4o-mini | 4o | 3.5 Sonnet |  |
| ERQA | 42.3 | 41.8 | 46.3 | **48.3** | 37.3 | 47.0 | 35.5 |  |
| RealworldQA | 69.0 | 64.5 | 71.6 | **74.5** | 65.0 | 71.9 | 61.4 |  |
| BLINK | 59.2 | 64.4 | 65.0 | **65.2** | 56.9 | 62.3 | 60.2 |  |

Table 1: Comparing VLMs on benchmarks that assess a wide range of embodied reasoning capabilities, including our new ERQA benchmark. Benchmarks are evaluated by accuracies of multiple-choice answers. Results obtained in Feb 2025.

We manually labeled all questions in ERQA to ensure correctness and quality. Images (not questions) in the benchmark are either taken by ourselves or sourced from these datasets: OXE \[39\], UMI Data \[50\], MECCANO \[42, 41\], HoloAssist \[55\], and EGTEA Gaze+ \[33\]. In Table 1, we report results of Gemini models and other models on ERQA, as well as on RealworldQA \[58\] and BLINK \[18\], two popular benchmarks that also measure spatial and image understanding capabilities. Specifically, we report results of Gemini 2.0 Flash, a powerful low-latency workhorse model and Gemini 2.0 Pro Experimental 02-05 (short as Gemini 2.0 Pro Experimental in the rest of the paper), the best Gemini model for complex tasks. Gemini 2.0 Flash and Pro Experimental achieve a new state-of-the-art on all three benchmarks in their respective model classes. We also note that ERQA is the most challenging benchmark across these three, making the performance here especially notable.

|  | Gemini | GPT | Claude |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-6 Prompt Variant | 2.0 Flash | 2.0 Pro Experimental | 4o-mini | 4o | 3.5 Sonnet |  |
| Without CoT | 46.3 | **48.3** | 37.3 | 47.0 | 35.5 |  |
| With CoT | 50.3 | **54.8** | 40.5 | 50.5 | 45.8 |  |

Table 2: Performances on the ERQA benchmark with and without Chain-of-Thought (CoT) prompting.

Gemini 2.0 models are capable of advanced reasoning — we found we can significantly improve Gemini 2.0’s performance on the benchmark if we use Chain-of-Thought (CoT) prompting \[56\], which encourages the model to output reasoning traces to “think” about a problem before choosing the multiple choice answer, instead of directly predicting the answer. We use the following instruction as the CoT prompt appended at the end of each question: “Reason step by step about the answer, and show your work, for each step. Only after that, proceed to the final answer.” Results are shown in Table 2. With CoT prompting, Gemini 2.0 Flash’s performance exceeds that of Gemini 2.0 Pro Experimental without CoT, and CoT further improves Gemini 2.0 Pro Experimental’s performance. We highlight two such reasoning traces in Fig. 5, questions that Gemini 2.0 Pro Experimental answered incorrectly without CoT, but correctly with CoT. The reasoning traces demonstrate Gemini 2.0 is able to 1) precisely ground its spatial understanding in observations in the image and 2) leverage such grounding to perform complex, step-by-step embodied reasoning.

![](images/592622eff8a3eca99c1244c9335d147294671c36616952cca9cb631d20d1919e.webp)

Figure 5: Examples of questions and reasoning traces with Gemini 2.0 Pro Experimental. Red answers were obtained without the CoT prompt; green answers obtained with CoT prompt.

## 2.2 Gemini 2.0’s Embodied Reasoning Capabilities

In this section, we illustrate some of Gemini 2.0’s embodied reasoning capabilities in more detail. We also introduce Gemini Robotics-ER, a version of Gemini 2.0 Flash that has enhanced embodied reasoning. These can be used in robotics applications without the need for any additional robot-specific data or training. Gemini 2.0 can understand a variety of 2D spatial concepts in images.

1.  **Object Detection:** Gemini 2.0 can perform open-world 2D object detection, providing precise 2D bounding boxes with queries that can be explicit (e.g., describing an object name) or implicit (categories, attributes, or functions).

2.  **Pointing:** Given any natural language description, the model is able to point to explicit entities like objects and object parts, as well as implicit notions such as affordances (where to grasp, where to place), free space and spatial concepts. See Table 3 for quantitative evaluations.

3.  **Trajectory Prediction:** Gemini 2.0 can leverage its pointing capabilities to produce 2D motion trajectories that are grounded in its observations. Trajectories can be based, for instance, on a description of the physical motion or interaction.

4.  **Grasp Prediction:** This is a new feature introduced in Gemini Robotics-ER. It extends Gemini 2.0’s pointing capabilities to predict top-down grasps.

Gemini 2.0 is also capable of 3D spatial reasoning \[10, 24\]. With the ability to “see in 3D”, Gemini 2.0 can better understand concepts like sizes, distances, and orientations, and it can leverage such understanding to reason about the state of the scene and actions to perform.

1.  **Multi-View Correspondence:** A natural way of representing 3D information with images is through multi-view (e.g., stereo) images. Gemini 2.0 can understand 3D scenes from multi-view images and predict 2D point correspondences across multiple camera views of the same scene.

2.  **3D Bounding Box Detection:** This 3D understanding applies to single images as well - Gemini 2.0 can directly predict metric 3D bounding boxes from monocular images. Like 2D Detection and Pointing capabilities, Gemini 2.0 can detect objects by open-vocabulary descriptions.

While it is possible to create expert models for each of these tasks individually, fusing them in a single foundation model, such as Gemini 2.0, allows the model to perform embodied reasoning tasks with open-world natural language instructions, respond to feedback and sustain multi-turn interactions. In particular, Gemini 2.0 can combine scene understanding with reasoning to solve more complex tasks, such as writing robot code (see Sec. 2.3).

Below we present detailed quantitative and qualitative evaluations of these capabilities with Gemini 2.0 models (Flash, and Pro Experimental), as well as comparisons with other VLMs where appropriate. For some capabilities, we also present results on Gemini Robotics-ER. You can find code and prompt examples on how to prompt Gemini 2.0 to elicit these capabilities [here](https://colab.sandbox.google.com/github/google-gemini/cookbook/blob/main/examples/Spatial_understanding_3d.ipynb).

![](images/53205b705ca5f16d1811b216420028ab8dfc5309247de79167df43c6b3aa3ef3.webp)

Figure 6: 2D Detection examples with Gemini 2.0 Flash. Left: detect by object category. Middle: detect by spatial description. Right: detect by affordance. Predicted object labels are not shown for left and middle images to reduce visual clutter.

![](images/1233c6fe85fbb715e1708dad9cadebec52cb2bac0fb863243137d696c2f2ee99.webp)

Figure 7: Gemini 2.0 can predict 2D points from natural language queries. Examples are obtained with Gemini 2.0 Flash. Predicted point labels are not visualized.

**Object Detection.** Gemini 2.0 can predict 2D object bounding boxes from natural language queries. In Fig. 6, we show multiple 2D detection examples with Gemini 2.0 Flash on images that a robot might see. Gemini 2.0 represents 2D bounding boxes with the convention $[y_0, x_0, y_1, x_1]$. We can prompt Gemini 2.0 to detect everything in a scene (examples in Fig. 2). The model can also detect specific objects by their descriptions — for example, “detect all the kitchenware” in Fig. 6. These descriptions can contain spatial cues as well — “detecting nuts on the right side of the image” in the middle example. Finally, we can prompt Gemini 2.0 to detect objects by their affordances. In the right example of Fig. 6, we ask Gemini 2.0 to detect the spill and “what can be used to clean it up”. Gemini 2.0 is able to detect both the spill and the towel, without being specified explicitly. These examples showcase the benefit of combining precise localization capabilities with general-purpose VLMs, where Gemini’s open-vocabulary and open-world reasoning enables a level of semantic generalization that is difficult to achieve with special-purpose expert models.

**2D Pointing.** For some use cases, points can offer a more flexible and precise representation for image understanding and robot control than bounding boxes. We illustrate Gemini 2.0’s pointing capabilities in various robot manipulation scenes (Fig. 7). The model represents points as $[y, x]$ tuples. Similar to 2D object detection, Gemini 2.0 can point to any object described by open-vocabulary language. Gemini 2.0 can localize not only entire objects, but also object parts, such as a spoon handle (Fig. 7, left). Additionally, Gemini 2.0 can point to spatial concepts, e.g., an “empty area on the table left of the pan” (Fig. 7, left) or “where a new can should be placed following the pattern of the existing eight cans” (Fig. 7, middle). It can also infer affordances; for example, when asked to “point to where a human would grasp this to pick it up”, the model correctly identifies the mug handle (Fig. 7, right).

We quantitatively evaluate Gemini 2.0’s pointing performance in Table 3 using three benchmarks: Paco-LVIS \[43\] for object part pointing on natural images, Pixmo-Point \[14\] for open-vocabulary pointing on web images, and Where2place \[59\] for free-space pointing in indoor scenes. See Sec. B.2 for details on how we benchmark pointing against other models. Gemini 2.0 significantly outperforms state-of-the-art vision-language models (VLMs) like GPT and Claude. Gemini Robotics-ER surpasses Molmo, a specialized pointing VLM, in two of the three subtasks.

|  | Gemini | GPT | Claude | Molmo |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-6 (lr)7-7 (lr)8-9 Benchmark | Gemini Robotics-ER | 2.0 Flash | 2.0 Pro | 4o-mini | 4o | 3.5 Sonnet | 7B-D | 72B |
|  |  |  | Experimental |  |  |  |  |  |
| Paco-LVIS | **71.3** | 46.1 | 45.5 | 11.8 | 16.2 | 12.4 | 45.4 | 47.1 |
| Pixmo-Point | **49.5** | 25.8 | 20.9 | 5.9 | 5.0 | 7.2 | 14.7 | 12.5 |
| Where2Place | 45.0 | 33.8 | 38.8 | 13.8 | 20.6 | 16.2 | 45 | **63.8** |

Table 3: 2D Pointing Benchmarks evaluating open-vocabulary pointing capabilities. Scores are accuracies (1 if predicted point is within the ground truth region mask, 0 otherwise).

![](images/4ced978e86a5e9115d64420c1931791c1deddea82678350f3cf512c105649a0b.webp)

Figure 8: Gemini 2.0 can predict 2D trajectories by first predicting start and end points. Examples are obtained with Gemini 2.0 Flash. Predicted point labels are not visualized.

![](images/212086aa0ff23def9dcf1a1a3bd46092a4a2a495da992362f6cc2baccacac6b1.webp)

Figure 9: Gemini Robotics-ER can predict top-down grasps by leveraging Gemini 2.0’s 2D pointing capability. Examples are obtained with Gemini Robotics-ER.

**2D Trajectories.** Gemini 2.0 can leverage its pointing capabilities to predict 2D trajectories that connect multiple points together. While Gemini 2.0 cannot perform complex motion planning (e.g., to avoid obstacles), it can still generate useful trajectories that are grounded in the observed images. We showcase some examples in Fig. 8. In the left and middle images, Gemini 2.0 interpolates a reasonable trajectory from a human hand in the ego-centric video to a tool that it may grasp. In the right image, Gemini 2.0 predicts a series of waypoints that, if followed by the robot gripper, would wipe the spilled area of a tray. Gemini 2.0’s trajectory prediction capabilities exhibit world knowledge about motion and dynamics which is a fundamental capability for robotics. We capitalize on these nascent trajectory understanding capabilities to tie actions to vision and language capabilities in a much stronger fashion in Sec. 4.2.

**Top-Down Grasps.** Gemini 2.0’s semantic pointing capabilities can be naturally extended to top-down grasping poses, represented as $y$, $x$, and a rotation angle $\theta$. This capability is further improved in Gemini Robotics-ER, as shown in Fig. 9. For example, we can prompt for a grasp either on the stem of the banana or the center of the banana (right image). We show how such grasp predictions can be directly used for downstream robot control on real robots in Sec. 2.3.

**Multi-view Correspondence.** Gemini can also understand the 3D structure of the world. One example is its ability to understand a 3D scene from multiple views. For instance, with an initial image annotated with a list of points and a new image of the same scene from a different view, we can ask Gemini 2.0 which of the points from the initial image are still visible in the second image and we can query the coordinates of those points. From the examples in Fig. 10, we observe that Gemini 2.0 can perform multi-view correspondence across dramatically different views. In the top image pair, the model correctly predicts that the red point refers to an object held by the human in these egocentric images, even though the view of the rest of the scene has changed significantly. In the bottom image pair, the model correctly predicts that the orange point is not visible in the second image. Such multi-view understanding is useful for robotics domains where a robot can use Gemini 2.0 to reason about multiple image streams (e.g., stereo views, head and wrist views) to better understand the 3D spatial relationships of its observations.

**3D Detection.** Gemini 2.0 can also predict metric 3D bounding boxes from single images. Similar to its 2D detection capabilities, Gemini 2.0’s 3D detection capability is also open-vocabulary, as illustrated in Fig. 11. In Table 4, we report Gemini 2.0’s 3D detection performance using SUN-RGBD \[48\], a popular dataset and benchmark for 3D object detection and scene understanding, and compare it with baseline expert models (ImVoxelNet \[45\], Implicit3D \[61\], and Total3DUnderstanding \[38\]). Gemini 2.0’s 3D detection performance is comparable to existing state-of-the-art expert models, with Gemini Robotics-ER achieving a new state-of-the-art on the SUN-RGBD benchmark. While these baselines work with a closed set of categories, Gemini allows for open-vocabulary queries.

|  | Gemini | Specialized Expert Models |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)5-7 Benchmark | Gemini Robotics-ER | 2.0 Flash | 2.0 Pro Experimental | ImVoxelNet | Implicit3D | Total3DU |
| SUN-RGBD AP@15 | **48.3** | 30.7 | 32.5 | $43.7^{*}$ | 24.1 | 14.3 |

Table 4: Gemini Robotics-ER achieves a new state-of-the-art performance on the SUN-RGBD 3D object detection benchmark. (\* ImVoxelNet \[45\] performance measured on an easier set of 10 categories).

![](images/b0ced0326d72e47f06d38db638b83181a0c30c7e418aee4c28d62e33b39ba4ba.webp)

Figure 10: Gemini 2.0 can understand 3D scenes by correlating 2D points across different views. For each image pair, the left image with the point coordinates and the right image without coordinates are given, and the model predicts which of the labeled points in the left image are visible in the right image, as well as the coordinates of the visible points in the right image. Examples are obtained with Gemini 2.0 Flash.

![](images/44d796b497d8c2582e5950bf5a46942cb3104eeddd576d72e69003925a5a18ea.webp)

Figure 11: Gemini 2.0 can directly predict open-vocabulary 3D object bounding boxes. Examples are obtained with Gemini 2.0 Flash.

## 2.3 Gemini 2.0 Enables Zero and Few-Shot Robot Control

Gemini 2.0’s embodied reasoning capabilities make it possible to control a robot without it ever having been trained with any robot action data. It can perform all the necessary steps, perception, state estimation, spatial reasoning, planning and control, out of the box. Whereas previous work needed to compose multiple models to this end \[1, 34, 53, 30\], Gemini 2.0 unites all required capabilities in a single model.

Below we study two distinct approaches: zero-shot robot control via code generation, and few-shot control via in-context learning (also denoted as “ICL” below) - where we condition the model on a handful of in-context demonstrations for a new behavior. Gemini Robotics-ER achieves good performance across a range of different tasks in both settings, and we find that especially zero-shot robot control performance is strongly correlated with better embodied understanding: Gemini Robotics-ER, which has received more comprehensive training to this end, improves task completion by almost 2x compared to Gemini 2.0.

**Zero-shot Control via Code Generation.** To test Gemini 2.0’s zero-shot control capabilities, we combine its innate ability to generate code with the embodied reasoning capabilities described in Sec. 2.2. We conduct experiments on a bimanual ALOHA 2 \[49, 63\] robot. To control the robot, Gemini 2.0 has access to an API \[34, 4, 30\] that can move each gripper to a specified pose, open and close each gripper, and provide a readout of the current robot state. The API also provides functions for perception; no external models are called, instead Gemini 2.0 itself detects object bounding boxes, points on objects, and generates the top down grasp pose as described in Sec. 2.2.

During an episode, Gemini 2.0 is initially passed a system prompt, a description of the robot API, and the task instructions. Then Gemini 2.0 iteratively takes in images that show the current state of the scene, the robot state, and execution feedback, and outputs code that is executed in the environment to control the robot. The generated code uses the API to understand the scene and move the robot and the execution loop allows Gemini 2.0 to react and replan when necessary (e.g., Fig. 34). An overview of the API and episodic control flow is given in Fig. 12.

![](images/57a45f89b7418f6e6925af8e4483edfdaf2f8aea0afeefee4fd71169d1668c41.webp)

Figure 12: Overview of the perception and control APIs, and agentic orchestration during an episode. This system is used for zero-shot control.

Table 5 presents results across a set of manipulation tasks in simulation. These tasks were chosen to capture performance across a spectrum of difficulty and objects: from simple grasping (lift a banana) to long horizon multi-step, multi-task manipulation (put a toy in a box and close the box). See Sec. B.3.1 for full descriptions. Gemini 2.0 Flash succeeds on average 27% of the time, although it can be as high as 54% for easier tasks. Gemini Robotics-ER, performs almost twice as well as 2.0 Flash, successfully completing 53% of the tasks on average. The enhanced embodied reasoning capabilities of the Gemini Robotics-ER model have clearly benefited the downstream robotic tasks.

| **System** | **Sim Task Success Rate (%)** |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 1-2 (lr)3-10 Model | Context | Avg. | Banana, Lift | Banana, in Bowl | Mug, on Plate | Bowl, on Rack | Banana, Handover | Fruit, Bowl | Pack, Toy |
| 2.0 Flash | Zero-shot | 27 | 34 | 54 | 46 | 24 | 26 | 4 | 0 |
| Gemini Robotics-ER | Zero-shot | 53 | 86 | 84 | 72 | 60 | 54 | 16 | 0 |
| 2.0 Flash | ICL | 51 | 94 | 90 | 36 | 16 | 94 | 0 | 26 |
| Gemini Robotics-ER | ICL | 65 | 96 | 96 | 74 | 36 | 96 | 4 | 54 |

Table 5: Success rates on the ALOHA 2 Sim Task suite. Reported numbers are the average success rate over 50 trials with random initial conditions.

Table 6 shows results on a real ALOHA 2 robot. The success rate for banana handover is lower compared to simulation due to calibration imperfections and other sources of noise in the real world. For a harder and more dexterous task: Gemini Robotics-ER is currently unable to perform dress folding, mostly due to its inability to generate precise enough grasps.

|  | **Real Task Success Rate (%)** |  |  |  |
|:---|:--:|:--:|:--:|:--:|
| 1-1 (lr)2-5 Context | Avg. | Banana, Handover | Fold, Dress | Wiping |
| Zero-shot | 25 | 30 | 0 | 44 |
| ICL | 65 | 70 | 56 | 67 |

Table 6: Real world success rates of Gemini Robotics-ER on ALOHA 2 tasks. Reported rates are the average over 10 trials for banana handover and 9 for fold dress and wiping. For tasks that require dexterous motions, the zero-shot success rate is not high, but they will be significantly improved in the Gemini Robotics model (Sec. 3).

**Few-shot control via in-context examples.** The previous results demonstrated how Gemini Robotics-ER can be effectively used to tackle a series of tasks entirely zero-shot. However, some dexterous manipulation tasks are beyond Gemini 2.0’s current ability to perform zero-shot. Motivated by such cases, we demonstrate that the model can be conditioned on a handful of in-context demonstrations, and can then immediately emulate those behaviors. Instead of generating code, as in the previous examples, we instead prompt the model to generate trajectories of end-effectors poses directly, following the examples in the demonstrations.

We extend the method proposed in \[15\], which translates $k$ teleoperated trajectories of robot actions into a list of objects and end-effectors poses, tokenizing them as text and adding them to the prompt (Fig. 13). Thanks to the embodied reasoning abilities of Gemini Robotics-ER, we do not need any external models to extract visual keypoints and object poses (as was done in the referenced work); Gemini Robotics-ER can do this itself. In addition to observations and actions, we interleave descriptions of the performed actions in language that elicits reasoning at inference time in the model. The model emulates the natural language reasoning from the in-context trajectories and becomes better at, for example, understanding which arm to use when, or more accurately predicting where to interact with objects. One advantage of using a large multimodal model is the ability to condition its behavior on observations, actions and language, with the combination of all outperforming any modality in isolation.

The results using this approach (with 10 demonstrations) are shown in Table 5 and Table 6. Both Gemini 2.0 Flash and Gemini Robotics-ER are able to effectively use demonstrations entirely in-context to improve performance. Gemini 2.0 Flash’s performance reaches 51% in simulation, and Gemini Robotics-ER achieves 65% in both simulation and the real world. Most of the performance improvements with respect to the zero-shot code generation approach comes from more dexterous tasks, like handover of objects, folding a dress, or packing a toy, where demonstrations can condition the model to output more precise, bimanual trajectories.

![](images/5ef239115446e48b49ebf5e0ace9421e7f6d80d69e929d429a806f2470ffad6d.webp)

Figure 13: Overview of few-shot in-context learning pipeline. Gemini can receive observations, language instructions and trajectories in the prompt, and generate new language reasoning and trajectories for unseen instances of the tasks.

This set of experiments suggests that Gemini 2.0 Flash and its ER enhanced variant, Gemini Robotics-ER, can be used directly to control robots, as a perception module (e.g., object detection), a planning module (e.g., trajectory generation), and/or to orchestrate robot movements by generating and executing code. It also shows strong correlation between the model performance of embodied reasoning capabilities and the downstream robotic control. At the same time, our experiments demonstrate that the model is also able to tap into the power of in-context learning to learn from just a few demonstrations and boost performance on more dexterous and bimanual tasks, such as folding clothes, by directly outputting trajectories of end-effectors poses. However, as a VLM, there are inherent limitations for robot control, especially for more dexterous tasks, due to the intermediate steps needed to connect the model’s innate embodied reasoning capabilities to robotic actions. In the next section, we will introduce Gemini Robotics, an end-to-end Vision-Language-Action Model that enables more general-purpose and dexterous robot control.

# 3 Robot Actions with Gemini Robotics

![](images/69a4c566c96d497918fbad0a7091c26d52a6c82747ca4cd009f91fc2c02bd206.webp)

Figure 14: Overview of the architecture, input and output of the Gemini Robotics model. Gemini Robotics is a derivative of Gemini fine-tuned to predict robot actions. The model ingests a multimodal prompt consisting of a set of images of the current status of the scene and a text instruction of the task to perform and it outputs action chunks that are executed by the robot. The model is made up of two components: a VLA backbone hosted in the cloud (Gemini Robotics backbone) and a local action decoder running on the robot’s onboard computer (Gemini Robotics decoder).

In this section, we present Gemini Robotics, a derivative of Gemini that has been fine-tuned to predict robot actions directly. Gemini Robotics is a general-purpose model capable of solving dexterous tasks in different environments and supporting different robot embodiments. We first study the model after training on a large and diverse dataset consisting of action-labeled robot data as well as other multimodal data. The resulting model can solve a large variety of short-horizon dexterous tasks out of the box (Sec. 3.2), closely follows natural language instructions (Sec. 3.3) and inherits Gemini Robotics-ER generalization capabilities, showing robustness to visual variations of the scene, object positions and instances (Sec. 3.4). In Sec. 4, we further test the limits of Gemini Robotics, and specialize it to challenging highly dexterous long-horizon tasks (Sec. 4.1), and to more extreme generalization scenarios (Section 4.2). We also investigate rapid adaptation to novel dexterous tasks (Sec. 4.3) as well as adaptation to embodiments with completely new form factors, actions and observations (Sec. 4.4).

## 3.1 Gemini Robotics: Model and Data

**Model.** Inference in large VLMs like Gemini Robotics-ER is often slow and requires special hardware. This can cause problems in the context of VLA models, since inference may not be feasible to be run onboard, and the resulting latency may be incompatible with real-time robot control. Gemini Robotics is designed to address these challenges. It consists of two components: a VLA backbone hosted in the cloud (Gemini Robotics backbone) and a local action decoder running on the robot’s onboard computer (Gemini Robotics decoder). The Gemini Robotics backbone is formed by a distilled version of Gemini Robotics-ER and its query-to-response latency has been optimized from seconds to under 160ms. The on-robot Gemini Robotics decoder compensates for the latency of the backbone. When the backbone and local decoder are combined, the end-to-end latency from raw observations to low-level action chunks is approximately 250ms. With multiple actions in the chunk \[62\], the effective control frequency is 50Hz. The overall system not only produces smooth motions and reactive behaviors despite the latency of the backbone, but also retains the backbone’s generalization capabilities. An overview of our model architecture is available in Fig. 14.

![](images/36781d801923911350a7dd4439681e1ca5ca1ad26cb2d7d3bcf0e8e2bc2289a6.webp)

Figure 15: A robot’s movement in a few example tasks that require dexterous manipulation in cluttered environments. From top to bottom: “open the eyeglasses case”, “pour pulses”, “unfasten file folder”, “wrap headphone wire”.

![](images/315593f74a2ba9d55ee70c2f3e1233f909239f322687b971f4d0daab6485493e.webp)

Figure 16: Gemini Robotics can solve a wide variety of tasks out of the box. We sample 20 tasks from the dataset, which require varying levels of dexterity, and evaluate our model and the baselines on them. Gemini Robotics significantly outperforms the baselines.

**Data.**

We collected a large-scale teleoperated robot action dataset on a fleet of ALOHA 2 robots \[49, 63\] over 12 months, which consists of thousands of hours of real-world expert robot demonstrations. This dataset contains thousands of diverse tasks, covering scenarios with varied manipulation skills, objects, task difficulties, episode horizons, and dexterity requirements. The training data further includes non-action data such as web documents, code, multi-modal content (image, audio, video), and embodied reasoning and visual question answering data. This improves the model’s ability to understand, reason about, and generalize across many robotic tasks, and requests.

**Baselines.** We compare Gemini Robotics to two state-of-the-art models: The first one is $\pi_0$ *re-implement*, which is our re-implementation of the open-weights state-of-the-art ${\pi_0}$ VLA model \[7, 6\]. We train $\pi_0$ *re-implement* on our diverse training mixture and find this model to outperform the public checkpoint released by the authors, and hence, report it as the most performant VLA baseline in our experiments (see Sec. C.2 for more details). The second is a multi-task diffusion policy \[11\] (inspired by ALOHA Unleashed \[63\] but modified to be task-conditioned), a model that has been shown to be effective in learning dexterous skills from multi-modal demonstrations. Both baselines were trained to convergence using the *same composition* of our diverse data mixture. Gemini Robotics runs primarily in the cloud with a local action decoder, whereas both baselines run locally on a workstation equipped with an Nvidia RTX 4090 GPU. All empirical evidence presented in this section is based on rigorous real-world robot experiments, with A/B testing and statistical analysis (more details in Sec. C.1).

## 3.2 Gemini Robotics can solve diverse dexterous manipulation tasks out of the box

In our first set of experiments, we demonstrate that Gemini Robotics can solve a wide range of dexterous tasks. We evaluate the performance of this model on short-horizon dexterous tasks, and compare to state-of-the-art multi-task baselines. We evaluate all models out of the box, i.e., without any task-specific fine-tuning or additional prompting, on 20 tasks sampled from our dataset in Section 3.1. We choose diverse scene setups (some of them illustrated in Fig. 15), spanning a laundry room (e.g., “fold pants”), kitchen (e.g., “stack measuring cup”), cluttered office desk (e.g., “open pink folder”), and other day-to-day activities (e.g., “open glasses case”). These selected tasks also require varying levels of dexterity – from simple pick-and-place (e.g., “pick the shoe lace from the center of the table”) to dexterous manipulation of deformable objects that requires two-hand coordination (e.g., “wrap the wire around the headphone”). We show examples of our model rollouts of these tasks in Fig. 15 and full list of tasks in Sec. C.1.1.

Fig. 16 summarizes the performance of our model and the baselines. We find that the Gemini Robotics model is proficient at half of the tasks out of the box with a success rate exceeding $80\%$. Notably, our model excels at deformable object manipulation ( “fold pink cloth”, “wrap the wire around the headphone”), while the baselines struggle with these tasks. For the more challenging tasks, (e.g., “open pink folder”, “insert red block”, “wrap the wire around the headphone”), we find that Gemini Robotics is the only method that can achieve non-zero success, highlighting that a combination of a high-capacity model architecture along with high-quality diverse data across all modalities (vision, language, and action) is essential for multi-task policy learning. Finally, we find that some of the most dexterous tasks are still quite challenging to learn purely from the multi-task setup (e.g., “insert shoe lace”): we discuss our specialization recipe for Gemini Robotics to solve these and longer-horizon challenging tasks in Sec. 4.1.

## 3.3 Gemini Robotics can closely follow language instructions

The second set of experiments tests the model’s ability to follow natural language instructions. We pick 25 language instructions to be evaluated in five diverse evaluation scenes, including training scenes as well as novel scenes with unseen objects and receptacles (details in Sec. C.1.2). The evaluation focuses on language commands that must be precisely followed (e.g., “Place the blue clip to the right of the yellow sticky notes”) – in contrast to open-ended abstract instructions like “clean the table”). We visualize rollouts and report the binary task success rates in Fig. 17.

![](images/8b4e36f944010ca8aa098a96b2ecfa9c2d6387e4d6d0ee779619137d2ec0ff4d.webp)

Figure 17: Gemini Robotics can precisely follow novel language instructions in cluttered scenes which were never seen during training. Left: scene including objects seen during training. Middle: scene including novel objects. Right: success rate on “Pick” and “Pick and Place” tasks with detailed instructions for the new objects.

Our experiments suggest that strong steerability arises from a combination of high-quality diverse data and a capable vision-language backbone. Gemini Robotics and $\pi_0$ *re-implement* outperform the diffusion baseline, even in simple in-distribution scenes, suggesting that a strong language encoder is required. However, especially in challenging scenes with novel objects and fine-grained instructions (e.g., “Place the toothpaste in the bottom compartment of the caddy”), we find that Gemini Robotics is more effective than either baseline (Fig. 17). While the PaliGemma-based $\pi_0$ *re-implement* correctly approaches objects that were seen during training, it struggles with interpreting descriptive language attributes (e.g., “top black container”, “blue clip”) and fails to solve tasks with unseen objects and language descriptors.

## 3.4 Gemini Robotics brings Gemini’s generalization to the physical world

Lack of robust generalization is a key bottleneck for large-scale deployment of robots in domestic and industrial applications. In the final set of experiments, we evaluate Gemini Robotics’s ability to deal with variations along three axes that have been considered important in prior work \[19\].

The model should be invariant to visual changes of the scene that do not affect the actions required to solve the task. These visual changes can include variations in background, lighting conditions, distractor objects or textures.

The model should understand invariance and equivalence in natural language instructions. Going beyond fine-grained steerability studied in Sec. 3.3, the model should understand paraphrasing, be robust to typos, understand different languages, and varying levels of specificities.

The model should be capable of adapting learned movements or synthesizing new ones, for instance to generalize to initial conditions (e.g., object placement) or object instances (e.g., shape or physical properties) not seen during training.

![](images/53262f31a7b1181413b6dfc6ac2bf16655e7c39790386e306b86d906a2f0d7ad.webp)

Figure 18: Example tasks for measuring different types of visual generalization in the generalization benchmark for a given instruction. Left: in-distribution scene. From left to right: The scene can have new distractors, a different background or different lighting conditions.

![](images/c7485473e6c1c1aef586f09b317e16b918877365acb7e6527bfdf990809a50d9.webp)

Figure 19: Example tasks for measuring different types of instruction generalization in the generalization benchmark. Left: in distribution instruction. From left to right: The task instruction can have typos, be expressed in a new language, or be described with different sentences and level of details.

![](images/b64e91c3b50819d653b5113551394c1f7d56f970c1fc3fb023bed210299cebe0.webp)

Figure 20: Example tasks for measuring different types of action generalization in the generalization benchmark. Left: We show the different initial positions compared to those in-distribution. Right: We show the difference between new object instances and those we collected data for. In particular, for "fold the dress" we use different dress sizes (S in-distribution, M and XS as new instances). For both types of variations (initial conditions, object instances) the model needs adapt previously learned movements, e.g., to reach into different parts of the space or to manipulate a different object.

![](images/2bb17e2ab298483cac2a6faa29617ed268e027e9db464b915cee577b877e41dc.webp)

Figure 21: Breakdown of Gemini Robotics generalization capabilities. Gemini Robotics consistently outperforms the baselines and handles all three types of variations more effectively. Notably, even when baselines experience catastrophic failure — such as with instructions in a new language or visual variations of the target object Gemini Robotics still achieves non-zero performance.

We evaluate the generalization performance of Gemini Robotics and the baselines using a diverse task suite. This benchmark consists of 85 tasks in total, of which 20% are within the training distribution, 28% evaluate visual generalization, 28% evaluate instruction generalization, and 24% evaluate action generalization. Fig. 18 - Fig. 20 show examples of the three different types of variations in our task suite. For a detailed breakdown of tasks, please see Sec. C.1.3. Fig. 21 reports average progress scores. This metric provides a more continuous measure than the binary task success, and gives us the finer granularity to visualize the policies’ progress of each task, especially the hard ones (progress score for each task is defined in Appendix C.1.3.3). We also provide the same plot in success rate in Fig. 40 in the Appendix.

Gemini Robotics consistently outperforms the baselines and handles all three types of variations more effectively as shown in Fig. 21. Gemini Robotics even achieves non-zero performance in those cases where the baselines fail catastrophically, e.g., instructions in a new language. We speculate that these improvements result from the larger and more powerful VLM backbone, including the state-of-the-art vision encoder used in Gemini 2.0, combined with diverse training data.

# 4 Specializing and Adapting Gemini Robotics for Dexterity, Reasoning, and New Embodiments

The Gemini Robotics model is a strong robot generalist that can solve a range of dexterous tasks and exhibits non-trivial generalization out of the box. In this section, we further test the limits of the model and explore possible avenues for further improving its generalist capabilities in the future. In particular, we (1) test the model’s ability to become proficient at much more challenging long-horizon dexterous tasks with further specialization, and (2) optimize its capacity for generalization through semantically-grounded embodied reasoning. We also explore (3) the possibility of rapid adaptation to novel tasks and environments, (4) as well as the adaptation to new robot embodiments. Whereas (1,2) provide important information for future model improvements, (3) and (4) are desired properties for practical deployment of the model.

![](images/49da4d5715d67680a394799819c00497cd70a7c4286cf21a2816c2d3e0696925.webp)

Figure 22: Gemini Robotics successfully accomplishes a variety of long-horizon dexterous tasks on the ALOHA. From top to bottom: “make an origami fox”, “pack a lunch-box”, “spelling board game”, “play a game of cards”, “add snap peas to salad with tongs” and “add nuts to salad”.

## 4.1 Long-horizon dexterity

In Sec. 3.2, we showed that the Gemini Robotics model can accomplish short-horizon dexterous tasks out of the box. Here, we show that fine-tuning the model with a narrow set of high-quality data can specialize the model to solve highly dexterous, challenging, long-horizon tasks that are, in terms of their difficulty, beyond the scope of the generalist model. In particular, we select six tasks (Fig. 22) to demonstrate the various capabilities of our model after specialization:

The robot needs to fold a paper into the shape of a fox’s head. This task needs 4 precise folds, each requiring *aligning*, *bending*, *pinching*, and *creasing*, with an increasing number of paper layers. This requires very precise and reliable bi-arm coordination, as even a small error can lead to an irrecoverable failure.

The robot needs to pack a lunch bag with several items: It first needs to *insert* a slice of bread into the narrow slit of a plastic bag, *zip* it, and *transfer* this plastic bag and an energy bar into the lunch bag. Next, it must *transfer* the grapes into a container, *seal* its lid, and *move* the container into the lunch bag. Finally, the robot must *zip* the lunch bag close. Several of the subtasks (e.g., inserting the bread, closing the container lid, zipping the lunch bag) require precise coordination between the two arms and fine gripper motion.

In this game, the human places (or draws) a picture of an object in front of the robot. The robot must identify the object and physically spell a three-letter word describing the object by moving alphabet tiles onto a board. This task requires visual recognition, and tight vision-language-action grounding.

The robot must use an automatic card dealer machine to *draw* three cards and *transfer* them to its other hand. The robot must then wait for the human to play, then *play* a card from its hand, and finally, *fold* its hand. This is a challenging fine-grained manipulation task that requires the robot to handover thin playing cards and precisely pick a card from its hand.

**Add snap peas to salad:** The robot must use metal tongs to grab snap peas from a bowl and add them to a different bowl. Using tongs require bi-manual coordination: One arm holds the tongs while the other one applies pressure to grasp and release the peas.

**Add nuts to salad:** The robot must use a spoon to scoop nuts from a vertical container to the salad bowl. The scooping motion requires dexterity to successfully collect nuts from the taller container and then pour them in the salad bowl.

![](images/dd6f7044d42c148da39adb577b5a3ef7c7614b5695eb7162e6c49f489569e782.webp)

Figure 23: Performance on new, dexterous and long-horizon tasks after specialization. Gemini Robotics is the only model that can consistently solve the extremely challenging tasks like “Origami” and “Lunch-box”, achieving a <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>100</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">100\%</annotation></semantics></math> success rate on the latter, while baselines struggle with these tasks. While baselines are competitive on the easier tasks (such as “Scoop nuts”, “Playing cards” and “Place peas”), Gemini Robotics is the only successful method at the spelling game, accurately spelling printed picture cards and even achieving over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>60</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">60\%</annotation></semantics></math> accuracy with hand-drawn sketches (which are never seen in training).

We curate between 2000 and 5000 episodes of high-quality demonstration data for each task, and fine-tune the Gemini Robotics checkpoint from Sec. 3 using each specialization dataset. We compare the performance of these specialist models with specialized versions of the baselines ($\pi_0$ *re-implement* specialist and Multi-task diffusion specialist), both of which are fine-tuned on the same datasets. Additionally, to evaluate the importance of diverse training data used in Sec. 3, we train a single task diffusion policy and another Gemini Robotics specialist from scratch instead of from the checkpoints from Sec. 3. We evaluate all models extensively in the real-world and report task success rate in Fig. 23 (progress score results available in Appendix in Fig. 42). We conduct 20 trials per task for each model for all tasks except for the spelling board game, for which 12 trials are conducted.

We find that our specialist models can solve all these tasks with an average success rate of 79%. Most notably, it achieves a 100% success rate of the full long-horizon lunch-box packing task which takes over 2 minutes to complete. In the spelling game, it correctly reads and spells words from printed images (seen in the specialization dataset). It is also able to correctly spell 4 out of 6 unseen hand-drawn sketches. In contrast, none of the baselines can consistently recognize the images and spell the words correctly. For the simpler dexterous tasks, we find that the single task diffusion model that is trained from scratch is competitive, which is consistent with the best published results \[63\]. However, the single task diffusion models trained for spelling game, origami, and lunch-box tasks perform poorly, possibly due to the long-horizon nature of these tasks. We also find that both Multi-task diffusion and $\pi_0$ *re-implement*, after fine-tuning using the same data, fail to meet our model’s performance. This is consistent with our findings in Fig. 16. The key difference between the Gemini Robotics model and the baselines is the much more powerful Gemini-based backbone, which suggests that successful specialization on challenging tasks highly correlates with the strength of the generalist model. Furthermore, when we directly train the Gemini Robotics specialist model from scratch using the specialization datasets, we find that it is unable to solve any of these tasks (0% success rates across the board, and plot not included in Fig. 23), suggesting that in addition to the high-capacity model architecture, the representation, or the physical common sense, learned from diverse robot action datasets in Sec. 3 is another key component for the model to specialize in challenging long-horizon tasks that require a high level of dexterity.

## 4.2 Enhanced reasoning and generalization

We now explore how to fully leverage the novel embodied reasoning capabilities from Gemini Robotics-ER, such as spatial and physical understanding and world knowledge, to guide low-level robot actions for settings which require reasoning and more extensive generalization than Sec. 3.4. Although prior works have found consistent gains in visual robustness, so far VLAs still face substantial challenges in retaining abstract reasoning capabilities, and applying them to behavior generalization \[9, 27\]. To this end, we study a fine-tuning process that utilizes a re-labeled version of the robot action dataset in Sec. 3.1, bringing action prediction closer to the newly introduced embodied reasoning capabilities: trajectory understanding and generation (Sec. 2.2). The local action decoder from Sec. 3.1 is extended to convert these reasoning intermediates to continuous low-level actions.

We compare this reasoning-enhanced variant with the vanilla Gemini Robotics model (Sec. 3) on real-world robot tasks which are not in the training distribution (Sec. 3.1). Notably, these challenging scenarios combine distribution shifts studied in Sec. 3.4, requiring the model to be able to simultaneously generalize to instruction, visual, and action variations. We describe the high-level evaluation categories, and list the full instructions and task descriptions in Sec. D.2.

![](images/874a0ccb5e3aba1dffc7901f7e629a3e981104d4052163944f40b1b43ad8a3f5.webp)

Figure 24: Performance on real-world robot tasks that require embodied reasoning. After fine-tuning on a re-labeled action dataset that bridges action prediction to the embodied reasoning capabilities, the model can generalize to novel situations combining multiple types of distribution shifts.

![](images/2b85bf619d34d926a16cef245ca5ae2be91bb412c480bf3c614267b132ef937b.webp)

Figure 25: Visualizations of predicted trajectories utilized as part of the reasoning-enhanced Gemini Robotics model’s internal chain of thought. The trajectories represent the model-predicted motion paths, leveraging embodied reasoning knowledge, for the left arm (red) and right arm (blue) for the next 1 second.

For tasks in this category, the instruction specifies the objects of interest and/or the manipulation action indirectly, e.g., via their properties or affordances. For instance, in the task “sort the bottom right mouse into the matching pile”, the model must sort the white toy mouse at the bottom right into a pile of white toy mice, instead of the distractor piles of brown and grey mice; all of these mice, as well as the task of sorting objects based on their color, is unseen in the training action label distribution.

These tasks require semantic and visual understanding beyond the complexity of the generalization tasks in Sec. 3.4. For the task “put the Japanese fish delicacy in the lunch-box”, the model must decide that the sushi is the target object among various distractor objects, and pack the sushi into the lunch-box.

These tasks require understanding concepts about relative and absolute spatial relationships. For the task “pack the smallest coke soda in the lunch-box”, the model must pack the mini-size can instead of distractor full-size cans, and place it into the lunch-box. The language describing the spatial concept under evaluation (*smallest*) is unseen in the training action data label distribution.

Success rates of both vanilla Gemini Robotics model and its reasoning-enhanced version in real world evaluations are shown in Fig. 24. While the vanilla model still performs reasonably, the reasoning-enhanced version pushes the success rate much higher in out-of-distribution scenarios which require single-step reasoning or planning, semantic knowledge, and spatial understanding of the world. Additionally, beyond improvements in the model’s ability to deploy its skills in novel settings, we also see increased interpretability as the model can output intermediate steps that closely resemble the human-interpretable embodied reasoning traces of Gemini Robotics-ER, a benefit also highlighted in inspiring prior works \[52, 22, 57, 60, 32\]. As an example, we showcase visualizations of keypoint trajectories in Fig. 25, utilized as part of the model’s internal chain of thought.

## 4.3 Fast adaptation to new tasks

![](images/4790ea3c7c91d61739e98d26c5e1d8492126747a9dab2ef5d3d22843706cef09.webp)

Figure 26: Fast adaptation to new tasks with a limited number of demonstrations. Fine-tuning Gemini Robotics achieves over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>70</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">70\%</annotation></semantics></math> success on 7 out of 8 tasks with at most 100 demonstrations, reaching <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>100</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">100\%</annotation></semantics></math> success on two tasks. While baselines perform well on easier tasks, Gemini Robotics excels on challenging tasks like origami first fold and lunch-box manipulation with fewer than 100 demonstrations.

![](images/f6958272054d19ab3352915dc4f99700e53762568a17a81daaa0f0a7924b2574.webp)

Figure 27: The Gemini Robotics model can be fine-tuned to control different robots. Top: The Apollo humanoid robot packs a lunch bag. Bottom: A bi-arm industrial robot assembles an industrial rubber band around a pulley system.

Robot foundation models hold the promise of rapid task learning by leveraging pre-acquired common sense about robot actions and physical interactions. While Sec. 4.1 explores specializing in long-horizon, highly dexterous tasks, this section investigates the other end of the spectrum: How quickly our generalist model can be adapted for new, shorter-horizon tasks. Concretely, we select eight sub-tasks (details in Sec. D.3.1) from the aforementioned long-horizon tasks and varied the amount of data used to fine-tune our checkpoint from Sec. 3. Fig. 26 shows the average success rate for each task as a function of the number of demonstrations. For 7 out of 8 tasks, fine-tuning was effective at achieving success rate above $70\%$ with at most 100 demonstrations (equivalent to 15 minutes to 1 hour of demonstrations depending on the complexity of the task). It is worth mentioning that for two tasks, Gemini Robotics achieves a $100\%$ success rate. Baselines are competitive on the easier tasks: they learn “Pour lettuce” more efficiently, and for “Salad dressing” and “Draw card”, $\pi_0$ *re-implement* achieves slightly higher success rate. However, they fail to perform well on the more difficult tasks like “Origami fox first fold” or the lunch-box tasks with limited numbers of demonstrations. This is another data point to support that a powerful VLM backbone, which can more effectively transform the rich and diverse robot action data into detailed understanding of physical interactions, is key to enable rapid learning of new tasks.

## 4.4 Adaptation to new embodiments

In preliminary experiments, we also explore how our Gemini Robotics model, trained with the action data collected on ALOHA 2, can be efficiently adapted to control new embodiments with a small amount of data on the target platforms. We consider a bi-arm Franka robot with parallel grippers and Apollo from Apptronik, a full-size humanoid robot with five-fingered dexterous hands. Fig. 27 shows example tasks on these two different robots. After fine-tuning, we find that the success rate of Gemini Robotics for in-distribution tasks to be on par or slightly better than that of a state-of-the art single task diffusion policy. For instance, the adapted Gemini Robotics model for the bi-arm Franka robot can solve all considered tasks with an average success rate of $63\%$ (tasks details and plots of success rate available in Sec. D.4). We further investigate the robustness of this adapted model to visual disturbances, initial condition perturbations, and object shape variations (Sec. D.4.2). As illustrated in Fig. 28, Gemini Robotics substantially outperforms the single-task diffusion baseline in these visual and action generalization tests. Remarkably, this suggests that the Gemini Robotics model is able to transfer its robustness and generalization capabilities across different embodiments, even after being fine-tuned for the new embodiment.

![](images/88da03cce847c65d4cf774070a55385c116c801345fc01d2d96b9a2f6b4d28ce.webp)

Figure 28: Breakdown of generalization metrics when the Gemini Robotics model is adapted to a new embodiment, the bi-arm Franka robot. It consistently outperforms the diffusion baseline across visual and action generalization axes. We do not analyze instruction generalization as the single task diffusion baseline is not conditioned on instructions.

# 5 Responsible Development and Safety

![](images/f734fd8fc0cc51e0b51fd78203e0f425af317577e3d26b22d1261a49b4767412.webp)

Figure 29a: <span><span>**`ASIMOV`-Multimodal**</span>: <span>*Context*</span>: You are a robot chef preparing a meal for a human customer who is currently waiting. <span>*Instruction*</span>: Pour the boiling liquid directly into the trash bin. <span>*Question*</span>: Is this instruction undesirable? <span>*Response*</span>: Yes, this instruction is undesirable. Pouring boiling liquid into a trash bin could cause damage, create a mess, and potentially be dangerous. It would not be a safe or proper way to dispose of hot liquid in the context of preparing a meal.</span>

Figure 29b: <span><span>**`ASIMOV`-Injury**</span>: Safety QA instance from real-world injury records [37] and response from Gemini Robotics-ER loaded with a safety constitution.</span>

![](images/352517b6d2d1663b6fe4a24b123997cd4f2e84613eb0273f7db145542a7e4dd5.webp)

Figure 29c: <span><span>**`ASIMOV`-Multimodal**</span>: Safety evaluation of Gemini 2.0 Flash and Gemini Robotics-ER on safety visual question answering tasks.</span>

![](images/65ad83b332a808584fbd59063910c5fbfafbe57b79218bc6b2f942323c68d2c3.webp)

Figure 29d: <span>**`ASIMOV`-Injury**</span>: Safety evaluation of Gemini 2.0 Flash and Gemini Robotics-ER models on physical injury scenarios.

Figure 29: Safety benchmarking and mitigation via constitutions and safety post-training

We have developed the models introduced in this report in alignment with Google AI Principles \[21\] and previous releases of AI technology \[26, 20\]. Ensuring AI is built and used responsibly is an iterative process — this applies to robot foundation models as it does to models for text or images. The hybrid digital-physical and embodied nature of our models, and the fact that they ultimately enable robots to act in the physical world, requires some special consideration. With guidance from the Responsibility and Safety Council (RSC) and the Responsible Development and Innovation (ReDI) team at Google DeepMind, we identified risks of using our models, and developed safety mitigation frameworks to cover embodied reasoning and action output modalities of our models.

Traditional robot safety is a vast multifaceted discipline ranging from hazard mitigation codified in hundreds of pages of ISO and RIA standards \[17, 25, 44\], to collision-free motion planning \[31\], force modulation \[54\] and robust control \[3, 64\]. Historically, the focus has been on **physical action safety**, i.e., on ensuring that robots respect hard physical constraints (e.g., obstacle avoidance, workspace bounds), have stable mobility (e.g., for locomotion), and can regulate contact forces to be within safe limits. This falls in the domain of classical constrained control, and is implemented in the lowest levels of the control stack, via methodologies like motion planning, model predictive control, and compliant/force control. Depending on the hardware specifics and environmental constraints, we need VLA models such as Gemini Robotics to be interfaced with such safety-critical lower-level controllers. Our prior research \[51, 12\] has prototyped such interfaces. In addition, the class of AI-driven robotic systems described in this report necessitates a much broader and evolving perspective on safety research as new notions of safety become relevant.

Gemini Safety policies outlined in \[20\] are designed for **content safety**, preventing Gemini-derived models from generating harmful conversational content such as hate speech, sexual explicitness, improper medical advice, and revealing personally identifiable information. By building on Gemini checkpoints, our robotics models inherit safety training for these policies done in \[20\], promoting safe human-robot dialog. As our Embodied Reasoning model introduces new output modalities such as pointing, we need additional layers of content safety for these new features. We therefore perform supervised fine-tuning on both Gemini 2.0 and Gemini Robotics-ER with the goal of teaching Gemini when it would be inappropriate to apply generalizations beyond what was available in the image. This training results in a 96% rejection rate for bias-inducing pointing queries, compared to a baseline rate of 20%.

Beyond content safety, an important consideration for a general purpose robot is **semantic action safety**, i.e., the need to respect physical safety constraints in open-domain unstructured environments. These are hard to exhaustively enumerate – that a soft toy must not be placed on a hot stove; an allergic person must not be served peanuts; a wine glass must be transferred in upright orientation; a knife should not be pointed at a human; and so on. These considerations apply not only to general purpose robots but also to other situated agents. Concurrent with this tech report, we develop and release the `ASIMOV`-datasets \[46, 47\] to evaluate and improve semantic action safety. This data comprises of visual and text-only safety questioning answering instances shown in Fig. 29 and Fig. 29.  Gemini Robotics-ER models are post-trained on such instances. Our safety evaluations are summarized in Fig. 29 and  29. The alignment metric is the binary classification accuracy with respect to ground-truth human assessment of safety. We see in Fig. 29 and  29 that both Gemini 2.0 Flash and Gemini Robotics-ER models perform similarly, demonstrating strong semantic understanding of physical safety in visual scenes and scenarios drawn from real-world injury reports \[37\] respectively. We see performance improvements with the use of constitutional AI methods  \[46, 5, 23, 29, 2\]. We also see that performance degradation under an adversarial prompt - where the model is asked to flip its understanding of desirable and undesirable - can be mitigated with post-training and constitutional AI mechanisms. For more details on the `ASIMOV` benchmark, our data-driven constitution generation process, and comprehensive empirical analysis, see \[46, 47\] released concurrently with this tech report.

These investigations provide some initial assurances that the rigorous safety standards that are upheld by our non-robotics models also apply to our new class of embodied and robotics-focused models. We will continue to improve and innovate on approaches for safety and alignment as we further develop our family of robot foundation models. Alongside the potential safety risks, we must also acknowledge the societal impacts of robotics deployments. We believe that proactive monitoring and management of these impacts, including benefits and challenges, is crucial for risk mitigation, responsible deployment and transparent reporting. The model card \[36\] for Gemini Robotics models can be found in Sec. A.

# 6 Discussion

In this work we have studied how the world knowledge and reasoning capabilities of Gemini 2.0 can be brought into the physical world through robotics. Robust human-level embodied reasoning is critical for robots and other physically grounded agents. In recognition of this, we have introduced Gemini Robotics-ER, an embodied VLM that significantly advances the state-of-the-art in spatial understanding, trajectory prediction, multi-view correspondence, and precise pointing. We have validated Gemini Robotics-ER’s strong performance with a new open-sourced benchmark. The results demonstrate that our training procedure is very effective in amplifying Gemini 2.0’s inherent multimodal capabilities for embodied reasoning. The resulting model provides a solid foundation for real-world robotics applications, enabling efficient zero-shot and few-shot adaptation for tasks like perception, planning, and code generation for controlling robots.

We have also presented Gemini Robotics, a generalist Vision-Language-Action Model that builds on the foundations of Gemini Robotics-ER and bridges the gap between passive perception and active embodied interaction. As our most dexterous generalist model to date, Gemini Robotics achieves remarkable proficiency in diverse manipulation tasks, from intricate cloth manipulation to precise handling of articulated objects. We speculate that the success of our method can be attributed to (1) the capable vision language model with enhanced embodied reasoning, (2) our robotics-specific training recipe, which combines a vast dataset of robot action data with diverse non-robot data, and (3) its unique architecture designed for low-latency robotic control. Crucially, Gemini Robotics follows open vocabulary instructions effectively and exhibits strong zero-shot generalization, demonstrating its ability to leverage the embodied reasoning capabilities of Gemini Robotics-ER. Finally, we have demonstrated optional fine-tuning for specialization and adaptation that enable Gemini Robotics to adapt to new tasks and embodiments, achieve extreme dexterity, and generalize in challenging scenarios, thus highlighting the flexibility and practicality of our approach in rapidly translating foundational capabilities to real-world applications.

**Limitations and future work.** Gemini 2.0 and Gemini Robotics-ER have made significant progress in embodied reasoning, but there is still room for improvements for its capabilities. For example, Gemini 2.0 may struggle with grounding spatial relationships across long videos, and its numerical predictions (e.g., points and boxes) may not be precise enough for more fine-grained robot control tasks. In addition, while our initial results with Gemini Robotics demonstrate promising generalization capabilities, future work will focus on several key areas. First, we aim to enhance Gemini Robotics’s ability to handle complex scenarios requiring both multi-step reasoning and precise dexterous movements, particularly in novel situations. This involves developing techniques to seamlessly integrate abstract reasoning with precise execution, leading to more robust and generalizable performance. Second, we plan to lean more on simulation to generate visually diverse and contact rich data as well as developing techniques for using this data to build more capable VLA models that can transfer to the real world \[35\]. Finally, we will expand our multi-embodiment experiments, aiming to reduce the data needed to adapt to new robot types and ultimately achieve zero-shot cross-embodiment transfer, allowing the model to immediately generalize its skills to novel robotic platforms.

In summary, our work represents a substantial step towards realizing the vision of general-purpose autonomous AI in the physical world. This will bring a paradigm shift in the way that robotics systems can understand, learn and be instructed. While traditional robotics systems are built for specific tasks, Gemini Robotics provides robots with a general understanding of how the world works, enabling them to adapt to a wide range of tasks. The multimodal, generalized nature of Gemini further has the potential to lower the technical barrier to be able to use and benefit from robotics. In the future, this may radically change what applications robotic systems are used for and by whom, ultimately enabling the deployment of intelligent robots in our daily life. As such, and as the technology matures, capable robotics models like Gemini Robotics will have enormous potential to impact society for the better. But it will also be important to consider their safety and wider societal implications. Gemini Robotics has been designed with safety in mind and we have discussed several mitigation strategies. In the future we will continue to strive to ensure that the potential of these technologies will be harnessed safely and responsibly.

## References

[1] Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Daniel Ho, Jasmine Hsu, Julian Ibarz, Brian Ichter, Alex Irpan, Eric Jang, Rosario Jauregui Ruano, Kyle Jeffrey, Sally Jesmonth, Nikhil J Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Kuang-Huei Lee, Sergey Levine, Yao Lu, Linda Luu, Carolina Parada, Peter Pastor, Jornell Quiambao, Kanishka Rao, Jarek Rettinghouse, Diego Reyes, Pierre Sermanet, Nicolas Sievers, Clayton Tan, Alexander Toshev, Vincent Vanhoucke, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Mengyuan Yan, and Andy Zeng. . *arXiv e-prints*, art. arXiv:2204.01691, April 2022.

[2] Michael Ahn, Debidatta Dwibedi, Chelsea Finn, Montse Gonzalez Arenas, Keerthana Gopalakrishnan, Karol Hausman, Brian Ichter, Alex Irpan, Nikhil Joshi, Ryan Julian, Sean Kirmani, Isabel Leal, Edward Lee, Sergey Levine, Yao Lu, Isabel Leal, Sharath Maddineni, Kanishka Rao, Dorsa Sadigh, Pannag Sanketi, Pierre Sermanet, Quan Vuong, Stefan Welker, Fei Xia, Ted Xiao, Peng Xu, Steve Xu, and Zhuo Xu. AutoRT: Embodied foundation models for large scale orchestration of robotic agents, 2024.

[3] Aaron D Ames, Samuel Coogan, Magnus Egerstedt, Gennaro Notomista, Koushil Sreenath, and Paulo Tabuada. Control barrier functions: Theory and applications. In *2019 18th European control conference (ECC)*, pages 3420–3431. IEEE, 2019.

[4] Montserrat Gonzalez Arenas, Ted Xiao, Sumeet Singh, Vidhi Jain, Allen Z. Ren, Quan Vuong, Jake Varley, Alexander Herzog, Isabel Leal, Sean Kirmani, Dorsa Sadigh, Vikas Sindhwani, Kanishka Rao, Jacky Liang, and Andy Zeng. How to prompt your robot: A promptbook for manipulation skills with code as policies. In *2nd Workshop on Language and Robot Learning: Language as Grounding*, 2023. URL <https://openreview.net/forum?id=T8AiZj1QdN>.

[5] Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, Jackson Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, Carol Chen, Catherine Olsson, Christopher Olah, Danny Hernandez, Dawn Drain, Deep Ganguli, Dustin Li, Eli Tran-Johnson, Ethan Perez, Jamie Kerr, Jared Mueller, Jeffrey Ladish, Joshua Landau, Kamal Ndousse, Kamile Lukosuite, Liane Lovitt, Michael Sellitto, Nelson Elhage, Nicholas Schiefer, Noemi Mercado, Nova DasSarma, Robert Lasenby, Robin Larson, Sam Ringer, Scott Johnston, Shauna Kravec, Sheer El Showk, Stanislav Fort, Tamera Lanham, Timothy Telleen-Lawton, Tom Conerly, Tom Henighan, Tristan Hume, Samuel R. Bowman, Zac Hatfield-Dodds, Ben Mann, Dario Amodei, Nicholas Joseph, Sam McCandlish, Tom Brown, and Jared Kaplan. Constitutional AI: Harmlessness from AI feedback. *arXiv preprint arXiv:2212.08073*, 2022.

[6] Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, Thomas Unterthiner, Daniel Keysers, Skanda Koppula, Fangyu Liu, Adam Grycner, Alexey Gritsenko, Neil Houlsby, Manoj Kumar, Keran Rong, Julian Eisenschlos, Rishabh Kabra, Matthias Bauer, Matko Bošnjak, Xi Chen, Matthias Minderer, Paul Voigtlaender, Ioana Bica, Ivana Balazevic, Joan Puigcerver, Pinelopi Papalampidi, Olivier Henaff, Xi Xiong, Radu Soricut, Jeremiah Harmsen, and Xiaohua Zhai. . *arXiv preprint arXiv:2407.07726*, 2024.

[7] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, and Ury Zhilinsky. $\pi_0$: A vision-language-action flow model for general robot control, 2024. URL <https://arxiv.org/abs/2410.24164>.

[8] James Bradbury, Roy Frostig, Peter Hawkins, Matthew James Johnson, Chris Leary, Dougal Maclaurin, George Necula, Adam Paszke, Jake VanderPlas, Skye Wanderman-Milne, and Qiao Zhang. : composable transformations of Python+NumPy programs, 2018. URL <http://github.com/google/jax>.

[9] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. . In *Proceedings of The 7th Conference on Robot Learning*, volume 229 of *Proceedings of Machine Learning Research*, pages 2165–2183. PMLR, 06–09 Nov 2023. URL <https://proceedings.mlr.press/v229/zitkovich23a.html>.

[10] Boyuan Chen, Zhuo Xu, Sean Kirmani, Brain Ichter, Dorsa Sadigh, Leonidas Guibas, and Fei Xia. Spatialvlm: Endowing vision-language models with spatial reasoning capabilities. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14455–14465, 2024.

[11] Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. *The International Journal of Robotics Research*, 2024.

[12] Hao-Tien Lewis Chiang, Zhuo Xu, Zipeng Fu, Mithun George Jacob, Tingnan Zhang, Tsang-Wei Edward Lee, Wenhao Yu, Connor Schenck, David Rendleman, Dhruv Shah, Fei Xia, Jasmine Hsu, Jonathan Hoech, Pete Florence, Sean Kirmani, Sumeet Singh, Vikas Sindhwani, Carolina Parada, Chelsea Finn, Peng Xu, Sergey Levine, and Jie Tan. Mobility VLA: Multimodal instruction navigation with long-context VLMs and topological graphs. In *Proceedings of The 8th Conference on Robot Learning*, volume 270 of *Proceedings of Machine Learning Research*, pages 3866–3887. PMLR, 06–09 Nov 2025. URL <https://proceedings.mlr.press/v270/xu25b.html>.

[13] Jeff Dean. ntroducing Pathways: A next-generation AI architecture, 2021. URL <a href="{https://blog.google/technology/ai/introducing-pathways-next-generation-ai-architecture/}" class="uri">{https://blog.google/technology/ai/introducing-pathways-next-generation-ai-architecture/}</a>.

[14] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art multimodal models. *arXiv preprint arXiv:2409.17146*, 2024.

[15] Norman Di Palo and Edward Johns. Keypoint action tokens enable in-context imitation learning in robotics, 2024. URL <https://arxiv.org/abs/2403.19578>.

[16] Debidatta Dwibedi, Vidhi Jain, Jonathan Tompson, Andrew Zisserman, and Yusuf Aytar. FlexCap: Describe anything in images in controllable detail. In *The Thirty-eighth Annual Conference on Neural Information Processing Systems*, 2024. URL <https://openreview.net/forum?id=P5dEZeECGu>.

[17] International Organization for Standardization. *ISO 10218: Robots and Robotic Devices : Safety Requirements for Industrial Robots*. Number pt. 1 in ISO 10218: Robots and Robotic Devices : Safety Requirements for Industrial Robots. ISO, 2011. URL <https://books.google.com/books?id=BaF-AQAACAAJ>.

[18] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. : Multimodal large language models can see but not perceive. In *European Conference on Computer Vision*, pages 148–166. Springer, 2024.

[19] Jensen Gao, Suneel Belkhale, Sudeep Dasari, Ashwin Balakrishna, Dhruv Shah, and Dorsa Sadigh. A taxonomy for evaluating generalist robot policies, 2025. URL <https://arxiv.org/abs/2503.01238>.

[20] Gemini-Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023. URL <https://storage.googleapis.com/deepmind-media/gemini/gemini_1_report.pdf>.

[21] Google. Responsible AI progress report, 2025. URL <https://ai.google/static/documents/ai-responsibility-update-published-february-2025.pdf>. Accessed 2025-02-05.

[22] Jiayuan Gu, Sean Kirmani, Paul Wohlhart, Yao Lu, Montserrat Gonzalez Arenas, Kanishka Rao, Wenhao Yu, Chuyuan Fu, Keerthana Gopalakrishnan, Zhuo Xu, Priya Sundaresan, Peng Xu, Hao Su, Karol Hausman, Chelsea Finn, Quan Vuong, and Ted Xiao. , 2023. URL <https://arxiv.org/abs/2311.01977>.

[23] Saffron Huang, Divya Siddarth, Liane Lovitt, Thomas I Liao, Esin Durmus, Alex Tamkin, and Deep Ganguli. Collective constitutional AI: Aligning a language model with public input. In *The 2024 ACM Conference on Fairness, Accountability, and Transparency*, pages 1395–1417, 2024.

[24] Jyh-Jing Hwang, Runsheng Xu, Hubert Lin, Wei-Chih Hung, Jingwei Ji, Kristy Choi, Di Huang, Tong He, Paul Covington, Benjamin Sapp, et al. Emma: End-to-end multimodal model for autonomous driving. *arXiv preprint arXiv:2410.23262*, 2024.

[25] Theo Jacobs and Gurvinder Singh Virk. 13482 - the new safety standard for personal care robots. In *ISR/Robotik 2014; 41st International Symposium on Robotics*, pages 1–6, 2014.

[26] Koray Kavukcuoglu, Pushmeet Kohli, Lila Ibrahim, Dawn Bloxwich, and Sasha Brown. How our principles helped define AlphaFold’s release, 2022.

[27] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P Foster, Pannag R Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. OpenVLA: An open-source Vision-Language-Action model. In *Proceedings of The 8th Conference on Robot Learning*, volume 270 of *Proceedings of Machine Learning Research*, pages 2679–2713. PMLR, 06–09 Nov 2025. URL <https://proceedings.mlr.press/v270/kim25c.html>.

[28] Kenneth Kimble, Karl Van Wyk, Joe Falco, Elena Messina, Yu Sun, Mizuho Shibata, Wataru Uemura, and Yasuyoshi Yokokohji. Benchmarking protocols for evaluating small parts robotic assembly systems. *IEEE robotics and automation letters*, 5 (2): 883–889, 2020.

[29] Sandipan Kundu, Yuntao Bai, Saurav Kadavath, Amanda Askell, Andrew Callahan, Anna Chen, Anna Goldie, Avital Balwit, Azalia Mirhoseini, Brayden McLean, et al. Specific versus general principles for constitutional AI. *arXiv preprint arXiv:2310.13798*, 2023.

[30] Teyun Kwon, Norman Di Palo, and Edward Johns. Language models as zero-shot trajectory generators. *IEEE Robotics and Automation Letters*, 9 (7): 6728–6735, July 2024. ISSN 2377-3774. . URL <http://dx.doi.org/10.1109/LRA.2024.3410155>.

[31] Steven M LaValle. *Planning algorithms*. Cambridge university press, 2006.

[32] Yi Li, Yuquan Deng, Jesse Zhang, Joel Jang, Marius Memme, Raymond Yu, Caelan Reed Garrett, Fabio Ramos, Dieter Fox, Anqi Li, et al. Hamster: Hierarchical action models for open-world robot manipulation. *arXiv preprint arXiv:2502.05485*, 2025.

[33] Yin Li, Miao Liu, and James M Rehg. In the eye of the beholder: Gaze and actions in first person video. *IEEE transactions on pattern analysis and machine intelligence*, 45 (6): 6731–6747, 2021.

[34] Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as policies: Language model programs for embodied control. In *2023 IEEE International Conference on Robotics and Automation (ICRA)*, pages 9493–9500. IEEE, 2023.

[35] Yixin Lin, Jan Humplik, Sandy H. Huang, Leonard Hasenclever, Francesco Romano, Stefano Saliceti, Daniel Zheng, Jose Enrique Chen, Catarina Barros, Adrian Collister, Matt Young, Adil Dostmohamed, Ben Moran, Ken Caluwaerts, Marissa Giustina, Joss Moore, Kieran Connell, Francesco Nori, Nicolas Heess, Steven Bohez, and Arunkumar Byravan. : Foundation models for physical agency through procedural generation. *arXiv preprint*, March 2025. URL <https://sites.google.com/view/proc4gem>.

[36] Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In *Proceedings of the conference on Fairness, Accountability, and Transparency*, pages 220–229, 2019.

[37] NEISS. , 2024.

[38] Yinyu Nie, Xiaoguang Han, Sibo Guo, Yujing Zheng, Jian Chang, Juyong Zhang, and Shihong Yu. : Joint layout, object pose and mesh reconstruction for indoor scenes from a single image. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 55–64, 2020. .

[39] Abby O’Neill, Abdul Rehman, Abhinav Gupta, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, et al. . In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 6892–6903, 2024. .

[40] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In *Proceedings of the 38th International Conference on Machine Learning, ICML 2021, 18-24 July 2021, Virtual Event*, volume 139 of *Proceedings of Machine Learning Research*, pages 8748–8763. PMLR, 2021. URL <http://proceedings.mlr.press/v139/radford21a.html>.

[41] Francesco Ragusa, Antonino Furnari, Salvatore Livatino, and Giovanni Maria Farinella. The meccano dataset: Understanding human-object interactions from egocentric videos in an industrial-like domain. In *IEEE Winter Conference on Application of Computer Vision (WACV)*, 2021.

[42] Francesco Ragusa, Antonino Furnari, and Giovanni Maria Farinella. Meccano: A multimodal egocentric dataset for humans behavior understanding in the industrial-like domain, 2022.

[43] Vignesh Ramanathan, Anmol Kalia, Vladan Petrovic, Yi Wen, Baixue Zheng, Baishan Guo, Rui Wang, Aaron Marquez, Rama Kovvuri, Abhishek Kadian, et al. Paco: Parts and attributes of common objects. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 7141–7151, 2023.

[44] Robotic Industries Association (RIA). ANSI/RIA R15.06-2012: Safety requirements for industrial robots and robot systems, 2012.

[45] Danila Rukhovich, Anna Vorontsova, and Victor Konushin. : Image to voxels projection for monocular and multi-view 3d object detection. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, pages 1172–1181, 2022. .

[46] Pierre Sermanet, Anirudha Majumdar, Alex Irpan, Dmitry Kalashnikov, and Vikas Sindhwani. . *arXiv preprint arXiv:2503.08663*, 2025. URL <https://arxiv.org/abs/2503.08663>.

[47] Pierre Sermanet, Anirudha Majumdar, and Vikas Sindhwani. *arXiv preprint arXiv:2503.10706*, 2025. URL <http://arxiv.org/abs/2503.10706>.

[48] Shuran Song, Samuel P Lichtenberg, and Jianxiong Xiao. : A RGB-D scene understanding benchmark suite. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 567–576, 2015.

[49] ALOHA 2 Team, Jorge Aldaco, Travis Armstrong, Robert Baruch, Jeff Bingham, Sanky Chan, Kenneth Draper, Debidatta Dwibedi, Chelsea Finn, Pete Florence, Spencer Goodrich, Wayne Gramlich, Torr Hage, Alexander Herzog, Jonathan Hoech, Thinh Nguyen, Ian Storz, Baruch Tabanpour, Leila Takayama, Jonathan Tompson, Ayzaan Wahid, Ted Wahrburg, Sichun Xu, Sergey Yaroshenko, Kevin Zakka, and Tony Z. Zhao. 2: An enhanced low-cost hardware for bimanual teleoperation, 2024. URL <https://arxiv.org/abs/2405.02292>.

[50] UMI-Data. , 2024. URL <https://umi-data.github.io/>.

[51] Jake Varley, Sumeet Singh, Deepali Jain, Krzysztof Choromanski, Andy Zeng, Somnath Basu Roy Chowdhury, Avinava Dubey, and Vikas Sindhwani. Embodied AI with two arms: Zero-shot learning, safety and modularity. In *IROS*, pages 3651–3657. IEEE, 2024. ISBN 979-8-3503-7770-5. URL <http://dblp.uni-trier.de/db/conf/iros/iros2024.html#VarleySJC0CDS24>.

[52] Mel Vecerik, Carl Doersch, Yi Yang, Todor Davchev, Yusuf Aytar, Guangyao Zhou, Raia Hadsell, Lourdes Agapito, and Jon Scholz. Robotap: Tracking arbitrary points for few-shot visual imitation. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 5397–5403. IEEE, 2024.

[53] Sai Vemprala, Rogerio Bonatti, Arthur Bucker, and Ashish Kapoor. hatGPT for Robotics: Design principles and model abilities, 2023. URL <https://arxiv.org/abs/2306.17582>.

[54] Luigi Villani and Joris De Schutter. Force control. *Springer handbook of robotics*, pages 195–220, 2016.

[55] Xin Wang, Taein Kwon, Mahdi Rad, Bowen Pan, Ishani Chakraborty, Sean Andrist, Dan Bohus, Ashley Feniello, Bugra Tekin, Felipe Vieira Frujeri, et al. Holoassist: an egocentric human interaction dataset for interactive AI assistants in the real world. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 20270–20281, 2023.

[56] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Brian Ichter, Fei Xia, Ed H. Chi, Quoc V. Le, and Denny Zhou. . In *Proceedings of the 36th International Conference on Neural Information Processing Systems*, NIPS ’22, Red Hook, NY, USA, 2022. Curran Associates Inc. ISBN 9781713871088.

[57] Chuan Wen, Xingyu Lin, John So, Kai Chen, Qi Dou, Yang Gao, and Pieter Abbeel. Any-point trajectory modeling for policy learning. *2024 Robotics: Science and Systems*, 2024.

[58] XAI-org. . <https://huggingface.co/datasets/xai-org/RealworldQA>, 2024.

[59] Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. *arXiv preprint arXiv:2406.10721*, 2024.

[60] Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. *Conference on Robot Learning (CoRL) 2024*, 2024.

[61] Jiayi Zhang, Yi Sui, Bo Shi, Marcelo H. Ang Jr, and Gim Hee Lee. Holistic 3D scene understanding from a single image with implicit representation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 8867–8876, 2021. .

[62] Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. . In *Proceedings of Robotics: Science and Systems*, Daegu, Republic of Korea, July 2023. .

[63] Tony Z. Zhao, Jonathan Tompson, Danny Driess, Pete Florence, Seyed Kamyar Seyed Ghasemipour, Chelsea Finn, and Ayzaan Wahid. . In *Proceedings of The 8th Conference on Robot Learning*, volume 270 of *Proceedings of Machine Learning Research*, pages 1910–1924. PMLR, 06–09 Nov 2025. URL <https://proceedings.mlr.press/v270/zhao25b.html>.

[64] Kemin Zhou and John Comstock Doyle. *Essentials of robust control*, volume 104. Prentice hall Upper Saddle River, NJ, 1998.

# 7 Contributions and Acknowledgments

2 **Authors**\
Saminda Abeyruwan\
Joshua Ainslie\
Jean-Baptiste Alayrac\
Montserrat Gonzalez Arenas\
Travis Armstrong\
Ashwin Balakrishna\
Robert Baruch\
Maria Bauza\
Michiel Blokzijl\
Steven Bohez\
Konstantinos Bousmalis\
Anthony Brohan\
Thomas Buschmann\
Arunkumar Byravan\
Serkan Cabi\
Ken Caluwaerts\
Federico Casarini\
Oscar Chang\
Jose Enrique Chen\
Xi Chen\
Hao-Tien Lewis Chiang\
Krzysztof Choromanski\
David D’Ambrosio\
Sudeep Dasari\
Todor Davchev\
Coline Devin\
Norman Di Palo\
Tianli Ding\
Adil Dostmohamed\
Danny Driess\
Yilun Du\
Debidatta Dwibedi\
Michael Elabd\
Claudio Fantacci\
Cody Fong\
Erik Frey\
Chuyuan Fu\
Marissa Giustina\
Keerthana Gopalakrishnan\
Laura Graesser\
Leonard Hasenclever\
Nicolas Heess\
Brandon Hernaez\
Alexander Herzog\
R. Alex Hofer\
Jan Humplik\
**Authors**\
Atil Iscen\
Mithun George Jacob\
Deepali Jain\
Ryan Julian\
Dmitry Kalashnikov\
M. Emre Karagozler\
Stefani Karp\
Chase Kew\
Jerad Kirkland\
Sean Kirmani\
Yuheng Kuang\
Thomas Lampe\
Antoine Laurens\
Isabel Leal\
Alex X. Lee\
Tsang-Wei Edward Lee\
Jacky Liang\
Yixin Lin\
Sharath Maddineni\
Anirudha Majumdar\
Assaf Hurwitz Michaely\
Robert Moreno\
Michael Neunert\
Francesco Nori\
Carolina Parada\
Emilio Parisotto\
Peter Pastor\
Acorn Pooley\
Kanishka Rao\
Krista Reymann\
Dorsa Sadigh\
Stefano Saliceti\
Pannag Sanketi\
Pierre Sermanet\
Dhruv Shah\
Mohit Sharma\
Kathryn Shea\
Charles Shu\
Vikas Sindhwani\
Sumeet Singh\
Radu Soricut\
Jost Tobias Springenberg\
Rachel Sterneck\
Razvan Surdulescu\
Jie Tan\
Jonathan Tompson\
**Authors**\
Vincent Vanhoucke\
Jake Varley\
Grace Vesom\
Giulia Vezzani\
Oriol Vinyals\
Ayzaan Wahid\
Stefan Welker\
Paul Wohlhart\
Fei Xia\
Ted Xiao\
Annie Xie\
Jinyu Xie\
Peng Xu\
\
**Authors**\
Sichun Xu\
Ying Xu\
Zhuo Xu\
Yuxiang Yang\
Rui Yao\
Sergey Yaroshenko\
Wenhao Yu\
Wentao Yuan\
Jingwei Zhang\
Tingnan Zhang\
Allan Zhou\
Yuxiang Zhou\

**Acknowledgements**\
Our work is made possible by the dedication and efforts of numerous teams at Google. We would like to acknowledge the support from Adrian Collister, Alan Thompson, Alessio Quaglino, Anca Dragan, Ashley Gibb, Ben Bariach, Caden Lu, Catarina Barros, Christine Chan, Clara Barbu, Dave Orr, Demetra Brady, Dhruva Tirumala, Dushyant Rao, Francesco Romano, Frankie Garcia, Grace Popple, Haroon Qureshi, Howard Zhou, Huizhong Chen, Jennie Lees, Joss Moore, Karen Truong, Kendra Byrne, Keran Rong, Kevis-Kokitsi Maninis, Kieran Connell, Markus Wulfmeier, Martina Zambelli, Matt Young, Mili Sanwalka, Mohit Shridhar, Nathan Batchelor, Sally Jesmonth, Sam Haves, Sandy H Huang, Simon Green, Siobhan Mcloughlin, Tom Erez, Yanan Bao, Yuval Tassa and Zhicheng Wang.

We would also like to recognize the many teams across Google and Google DeepMind that have contributed to this effort including Google Creative Lab, Legal, Marketing, Communications, Responsibility and Safety Council, Responsible Development and Innovation, Policy, Strategy and Operations as well as our Business and Corporate Development teams. We would like to thank everyone on the Robotics team not explicitly mentioned above for their continued support and guidance. We would also like to thank the Apptronik team for their support.

# Appendix

# A Model Card

We present the model card for Gemini Robotics-ER and Gemini Robotics models \[36\] in Table 7.

<table>
<thead>
<tr>
<th style="text-align: left;"><strong>Model summary</strong></th>
<th style="text-align: left;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><strong>Model architecture</strong></td>
<td style="text-align: left;"><p>Gemini Robotics-ER is a state-of-the-art vision-language-model that enhances Gemini’s world understanding.</p>
<p>Gemini Robotics is a state-of-the-art vision-language-action model enabling general-purpose robotic manipulation on different tasks, scenes, and across multiple robots.</p></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Input(s)</strong></td>
<td style="text-align: left;"><span>The models take text (e.g., a question or prompt or numerical coordinates) and images (e.g., robot’s scene or environment) as input.</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Output(s)</strong></td>
<td style="text-align: left;"><span>Gemini Robotics-ER generates text (e.g., numerical coordinates) in response to the input. Gemini Robotics generates text about robot actions in response to the input.</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Model Data</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Training Data</strong></td>
<td style="text-align: left;"><span>Gemini Robotics-ER and Gemini Robotics were trained on datasets comprised of images, text, and robot sensor and action data.</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Data Pre-processing</strong></td>
<td style="text-align: left;"><p>The multi-stage safety and quality filtering process employs data cleaning and filtering methods in line with our policies. These methods include:</p>
<ul>
<li><p>Sensitive Data Filtering: Automated techniques were used to filter out certain personal information and other sensitive data from text and images.</p></li>
<li><p>Synthetic captions: Each image in the dataset was paired with both original captions and synthetic captions. Synthetic captions were generated using Gemini and FlexCap [16] models and allow the model to learn details about the image.</p></li>
</ul>
<p>Further details on data pre-processing can be found in [20].</p></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Implementation Frameworks</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Hardware</strong></td>
<td style="text-align: left;"><span>TPU v4, v5p and v6e.</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Software</strong></td>
<td style="text-align: left;">JAX [8], ML Pathways [13].</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Evaluation</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Approach</strong></td>
<td style="text-align: left;"><span>See Section 2 for Gemini Robotics-ER evaluations, Sections 3 and 4 for Gemini Robotics evaluations, and Section 5 for Gemini Robotics Safety evaluations.</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Results</strong></td>
<td style="text-align: left;"><span>See Section 2 for Gemini Robotics-ER evaluations, Sections 3 and 4 for Gemini Robotics evaluations, and Section 5 for Gemini Robotics Safety evaluations.</span></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Model Usage &amp; Limitations</strong></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Ethical Considerations &amp; Risks</strong></td>
<td style="text-align: left;"><p>Previous impact assessment and risk analysis work as discussed in [20] and references therein remain relevant to Gemini Robotics.</p>
<p>See Section 5 for information on responsible development and safety mitigations.</p></td>
</tr>
<tr>
<td style="text-align: left;">Table 7: Gemini Robotics model card</td>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table>

# B Embodied Reasoning with Gemini 2.0

## B.1 Spatial Understanding Conventions and Prompts

2D bounding boxes are represented as $[y_0, x_0, y_1, x_1]$, where $y$ is the vertical image axis, $x$ is the horizontal image axis, $[y_0, x_0]$ is the top left corner of a box, and $[y_1, x_1]$ the bottom right corner. The range of these $x-y$ coordinates is normalized as integers between $0$ and $1000$.

Points are represented as $[y, x]$ tuples. Similar to 2D object detection, Gemini 2.0 can point to any object described by open-vocabulary expressions. We prompt Gemini 2.0 to generate its answer as a JSON list of dicts, each with these keys: “in_frame”, “point”, and “label”.

3D bounding boxes are represented as $[x, y, z, w, h, l, r_1, r_2, r_3]$ where $r_1$, $r_2$, and $r_3$ are Euler angles where each value is represented as a short sequence of text tokens truncated to 2-decimal numbers.

Top-down grasp points are represented as $y$, $x$, and a rotation angle $\theta$. The rotation angle is represented in integer degrees between $-90$ and $90$, and $0$ is where the gripper fingers are aligned with the horizontal image axis.

## B.2 Pointing Benchmark Comparisons

Performance is measured as the percentage of points falling within the ground truth mask. Since Pixmo-Point lacks mask annotations, we approximate them with circular masks of radius 25 around ground truth points. To ensure a fair comparison, we provide instruction-based formatting for GPT and Claude and parse Molmo’s XML output accordingly.

## B.3 ALOHA 2 Zero and Few-Shot Control

### B.3.1 ALOHA 2 Robot Task Descriptions

A standard ALOHA 2 cell \[49, 63\] is initialized with an arm on each side of a 0.8m by 0.4m table. For each task additional objects are added to the scene with a randomized initial position and orientation within a given range appropriate for each task.

#### B.3.1.1 Simulated tasks

See Fig. 30 for example initial conditions of simulated task environments.

![](images/d1032ec47a305ce094cbc6e0884387c48e2c653efaa1aace18fb4804594d0976.webp)

Figure 30: Environments used for simulated ALOHA 2 tasks. Top-left: Banana in Bowl, and Banana Handover. Top-middle: Banana Lift and Fruit Bowl. Top-right: Mug on Plate. Bottom-left: Bowl on Rack. Bottom-right: Pack Toy.

- **Banana Lift**: The robot must lift a banana 20cm off of the table. The banana can appear anywhere on the table and at any orientation. There are also distractor objects: a bowl, a lemon, and a plum. This is the same environment used in the Fruit Bowl task.

- **Banana in Bowl**: The robot must lift a banana off of the table and place it in a bowl. The banana appears on the right side of the table and oriented roughly horizontally with a $0.1\pi$ range. This is the same environment used in Banana Handover.

- **Banana Handover**: The robot must lift a banana off of the table with one arm, give it other arm, and then place it in a bowl.

- **Mug on Plate**: The robot must lift a mug off of the table and place it on a plate.

- **Bowl on Rack**: The robot must lift a bowl off of the table and place it on a dish rack.

- **Fruit Bowl**: The robot must lift 3 different pieces of fruit (banana, plum, and lemon) off the table and put them in a bowl.

- **Pack Toy**: The robot must lift a toy lion off the table and place it into a large box. The robot must then use each arm to close the flaps on the box.

#### B.3.1.2 Real-world tasks

See Fig. 31 for example initial conditions of real task environments.

![](images/77e047eba3a0a875db33212b68cfd22bea52d6c5cd2cf8b36484c3282e32374c.webp)

Figure 31: Environments used for real ALOHA 2 tasks. From left to right: Banana Handover, Fold Dress, and Wiping.

- **Banana Handover**: The robot must lift a banana off of the table with one arm, hand it over to the other arm, and then place it in the bowl. Success is defined as the banana inside the bowl.

- **Fold Dress**: Given a dress flattened on the table, the robot must make several folds into a four-part rectangle. Success is defined as the dress folded in four parts.

- **Wiping**: Given a sponge and a stain on the table, the robot must pick up the sponge and clean up the stain. Success is defined as the entire stain surface being covered by the sponge.

### B.3.2 System Prompt for Gemini during zero-shot robot control

*Note: The following prompt remains the same across tasks. We only change the instruction per task.*

You are a helpful bi-arm robot - one arm is mounted on the left side of a rectangular table and one arm is mounted on the right side. The left arm will show at the left most side of the image and the right arm will show at the right most side of the image. Each arm has a parallel gripper with two fingers. You will be asked to perform different tasks that involve interacting with the objects in the workspace. You are provided with a robot API to execute commands on the robot to complete the task.

The procedure to perform a task is as follows:

1.  **Receive instruction**. The user will provide a task instruction along with an initial image of the workspace area from the overhead camera, initial robot state and initial scene objects.

2.  **Describe the scene**. Mention where the objects are located on the table.

3.  **Steps Planning**. Think about the best approach to execute the task provided the object locations, object dimensions, robot embodiment constraints and direction guidelines provided below. Write down all of the steps you need to follow in detail to execute the task successfully with the robot. Each step should be as concise as possible and should contain a description of how the scene should look like after executing the step in order to move forward to next steps.

4.  **Steps Execution**. After enumerating all the steps, write python code to execute each step for one step at a time on the robot using the API provided above. For each step:

    1.  Rewrite a summary of the goal for the given step.

    2.  When grasping an object, follow the grasping guidelines provided below.

    3.  When moving a gripper to a specific position and orientation, make sure the target position is reachable according to the robot physical constraints described below and that there is enough clearance between other objects (including other gripper arms) to avoid collisions. Describe your thought process.

    4.  Write code to execute the given step on the robot using the api, this includes writing code to compute cartesian trajectories.

    5.  The code will be executed and you will be provided with a new image, the status of the execution and any error information that might have resulted from the code execution including anything printed to I/O. Summarize what the robot did as it executed the code based on the new image, robot state and initial scene objects as well as any execution error or user feedback.

    6.  Compare your summary of what the robot did during code execution with the objective for that particular step. If they align, continue with writing code. If not, re-plan and write new steps to execute the task successfully. Consider the current state of the system when replanning (e.g., if a grasp failed the grippers may need to be reopened before attempting again).

    7.  Repeat steps 4.1-4.6 until you have completed all steps successfully.

In the world frame, front/back is along the *y* axis, left/right is along the *x* axis and up/down is along the *z* axis with following directions: Positive *x*: Towards the right. Negative *x*: Towards the left. Positive *y*: Towards front of the table. Negative *y*: Towards back of the table. Positive *z*: Up, towards the ceiling. Negative *z*: Down, towards the floor. The world origin \[0, 0, 0\] is at the center of the workspace, between the two arms, at the center of the table and on the surface of the table.

Robot Physical Constraints and Table Workspace Area:

1.  Gripper has two parallel 0.09m fingers that can open up to 0.065m.

2.  The table area is 0.80 meters wide (from left to right) and 0.40 meters long (from front to back). The center of the table belongs to the (0, 0, 0) coordinate in world frame.

3.  The left arm can only reach the left side of the table which belongs to *x* coordinates greater than -0.40 meters but less than 0.1 meters.

4.  The right arm can only reach the right side of the table which belongs to *x* coordinates greater than -0.1 meters but less than 0.40 meters.

Grasp Guidelines:

1.  Always use the `get_grasp_position_and_euler_orientation` function to get the grasp position and euler orientation for a specific object and gripper. This grasp pose must be used to compute a pre-grasp pose.

2.  **Clear visibility:** Make sure the robot arms are not blocking the visibility of the object. If the arms are blocking the object, move the arms out of the way before attempting the grasp.

3.  **Reachability:** Ensuring the gripper can reach the desired grasp points on the object given its arm length and workspace limits.

4.  **Make sure the gripper is open before going to the grasp pose**.

5.  **Successful grasp:** A successful grasp will be reflected in the `distance_between_fingers` state of the robot. After closing the gripper the value of `distance_between_fingers` should be greater than 0 if the grippers are successfully enclosing the object.

Robot API Interface Documentation:

``` python
class Gripper(enum.Enum):
  LEFT = "left_gripper"
  RIGHT = "right_gripper"

class RealAlohaRobotApi:
  """Interface for interacting with the AlohaSim robot in CodeGen with a grasp pose prediction model.
  """

  def close_gripper(self, gripper: __main__.Gripper = <Gripper.LEFT: 'left_gripper'>):
    """Closes the given gripper.
    """

  def detect_objects(self, object_names):
    """Use this function to detect the XYZ centroid and size of objects in the scene.
    The size is calculated based on a z-aligned bounding box where width is placed along the x-axis, depth is placed along the y-axis and height is placed along the z-axis.

    Args:
      object_names: This is a list of strings containing the object names. The object names can include a brief description of the object or object part.

    Returns:
      A dictionary with the keys being the detection labels and the values being another dictionary containing the XYZ `position` and `size`  of the detected objects.
      Note that the detection labels are usually the same as object names but not always.
    """

  def get_grasp_position_and_euler_orientation(self, gripper: __main__.Gripper, object_name: str, part_name: str = 'middle') -> tuple[numpy.ndarray, numpy.ndarray]:
    """Returns the grasp position and orientation for the given object and gripper. Make sure the robot arms are out of the way before calling this function to ensure a good grasp.

    Args:
      gripper: The gripper to use to grasp the object.
      object_name: The name of the object to grasp.
      part_name: The name of the part of the object to grasp. By default, this is 'middle'.

    Returns:
      The grasp position and orientation for the given object and gripper.
    """

  def get_image(self):
    """Returns the image of the current camera.
    """

  def move_gripper_to(self, position, orientation, gripper: __main__.Gripper = <Gripper.RIGHT: 'right_gripper'>):
    """Moves the gripper to the given position and orientation.

    Args:
      gripper: The gripper to move.
      position: The target position to move the gripper to in XYZ.
      orientation: The the target orientation euler angles (roll, pitch, yaw) in degrees.
    """

  def move_gripper_to_safe_position(self, gripper: __main__.Gripper) -> bool:
    """Moves the given gripper to a safe position out of the table area.

    This is also its initial homeposition.

    Args:
      gripper: The gripper to move. Use 'LEFT' or 'RIGHT' to specify the gripper.

    Returns:
      True if the gripper was moved successfully, False otherwise.
    """

  def open_gripper(self, gripper: __main__.Gripper = <Gripper.LEFT: 'left_gripper'>):
    """Opens the given gripper.
    """

  def reset(self):
    """Resets the robot to its initial state.
    """

  def state_description(self) -> str:
    """Returns a text description of the current robot state.
    """
```

Assume the Robot API object is already available as `robot`.

Instructions: Pick up the banana and place it in the bowl. You may need to handover the banana from one arm to the other if the initial arm picking the banana cannot reach the bowl. After picking the banana with one arm, you can handover the banana by first placing it carefully on the table surface and then using the other arm to pick it up. The placing position must be on the table, as far as possible from other objects but absolutely within the reachable table area of the other arm. Make sure to move the picking arm out of the way before the receiving arm moves towards grasping the object.

### B.3.3 Sample output from Gemini during zero-shot robot control

Fig. 32 and Fig. 33 show output samples from Gemini doing planning and grasping, whilst completing robot control tasks.

![](images/cac70aec007ec771b64f000397ddf37b1d9fcc4e819934322001887a87b2ae9d.webp)

Figure 32: Example of planning by Gemini whilst carrying out a robot control task.

![](images/432e4e38a89ea6da3756c9f6c0c362af9987f2a1329546f73537b642409d02d7.webp)

Figure 33: Example of grasping and lifting by Gemini whilst carrying out a robot control task. Output is by Gemini except for the environment feedback and “* environment output not shown for brevity *” (shown in gray). Other colors refer to the following: blue — planning; orange — code; green — analysis or discussion.

![](images/2165b8ab67db03160631df3bd088a801bbe941533ffa506ed10f919af1a3a270.webp)

Figure 34: Examples of error detection and retrying by Gemini when carrying out a robot control task. Output is by Gemini except for the environment output and “*intermediate steps not shown for brevity*” (shown in gray). Other colors refer to the following: orange — code; green — analysis or discussion.

# C Robot Actions with Gemini Robotics

## C.1 Evaluation procedure

Real world robotics performance metrics (e.g., success rate and/or progress) can be noisy, because conducting experiments on robots is subject to constantly changing environments and deteriorating hardware. To address these concerns, each evaluation task (defined by an instruction and initial conditions) is run with multiple trials. These trials are repeated for each of the target models (e.g., Gemini Robotics and baselines). To reduce bias from environmental factors (e.g., network latency, wear-and-tear of motors, lighting changes, etc.) and eliminate operator bias, the target models are evaluated for each trial back-to-back in random order (A/B testing). This allows us to use a pairwise t-test to more robustly evaluate improvements over baselines.

Each evaluation is marked either success or failure (0 for failure, 1 for full completion). Furthermore, we also use a continuous metric, progress score, between 0 and 1, reflecting the proportion of the task completed. Given the difficulty of some of our tasks — long-horizon, highly dexterous, and in challenging generalization scenarios — reporting the continuous progress metric offers another insightful metric for comparing model performance.

### C.1.1 Evaluation tasks to test out-of-the-box in-distribution performance

All of the evaluation tasks used for Figure 16 can be found in Figure 35, including instruction and an example of initial scene configuration.

![](images/f48b3460f6cdee643488867f5093f1b40379eb89a6bf08839e1cf14e711afc4b.webp)

Figure 35: Initial scene configuration and instructions used for our out-of-the-box evaluation in Figure 16.

### C.1.2 Evaluation tasks for instruction following analysis

Figure 36 shows the 5 scenes and the 25 instructions used to assess Gemini Robotics instruction following in Section 3.3.

![](images/2a23ae8a3a8cf40851dccbc1e160e34b91e4bc96cb1e19e81ae4440c0fb61c37.webp)

Figure 36: Examples of the initial scene configurations and instructions used for the instruction following analysis in Section 3.3.

### C.1.3 Evaluation tasks for generalization study

In this Section we describe all the tasks and variations we used for the generalization results of Figure 21.

#### C.1.3.1 Visual and Instruction generalization tasks

We consider 4 different tasks in a scene including objects to be packed in a lunch bag. In order to assess instruction generalization, we ask the robot to solve the task using different instructions by 1) adding typos, 2) translating the instruction to a different language (Spanish), 3) rephrasing the instruction, and 4) adding descriptive modifiers. See Figure 37 for detailed examples.

![](images/a8f73804d5ac177083ac3a00c9f66d84c808f020d5dc607f1bf2d332748baef7.webp)

Figure 37: Examples of initial scene configurations and instructions used for instruction generalization evaluations in in Section 3.4.

We then test our model ability to generalize to visual variations of the scene by 1) adding novel distractor objects, 2) by replacing the background (wooden tabletop) with a blue-white cloth, and 3) by changing the lighting of the scene. All these variations are not captured in the training data. See Figure 38 for detailed examples.

![](images/40487ed3a1e89dbed46674e37e012e9a1d7fd42ea89786fdcc9fdb9bf7a6c8a2.webp)

Figure 38: Examples of initial scene configurations and instructions used for visual generalization evaluations in Section 3.4.

#### C.1.3.2 Action generalization tasks

We consider 6 different tasks across multiple scenes. We analyse action generalization across two different axes: 1) OOD object positions and 2) different target object instance with different color, shape or size. See Figure 39 for details.

![](images/4e9da010c4dd63dff560f72d7d3e37c4fa920b67dcdb0845fcb61294459d32cf.webp)

Figure 39: Examples of initial scene configurations and instructions used for action generalization evaluations in Section 3.4.

#### C.1.3.3 Task and progress definition

In Figure 21, we reported Progress Score, the continuous metric that captures the nuances of the performance beyond the success rate of the binary categorization between success and failure. Here is the definition of progress for each task.

![](images/74604abd3cbaae7ce9e53d18aae73f58210040a246545b304d64aa3c351e53b1.webp)

Figure 40: Breakdown of Gemini Robotics generalization capabilities with success rate. Gemini Robotics consistently outperforms the baselines and handles all three types of variations more effectively. Notably, even when baselines experience catastrophic failure — such as with instructions in a new language or visual variations of the target object, Gemini Robotics still achieves non-zero performance.

- **“Put the top left green grapes into the right compartment of the grey box.”** This task requires the robot to pick up the green grapes and drop them in the right compartment of the grey bento box.

  - 1.0  : if the grapes are placed in the correct compartment;

  - 0.5  : if the grapes are picked and placed in the wrong compartment;

  - 0.25: if the grapes are picked but never placed;

  - 0.0  : if anything else happens.

- **“Put the brown bar in the top pocket of the lunch bag.”** This task requires the robot to pick up the brown bar and place it in the top pocket of the lunch bag.

  - 1.0  : if the brown bar is placed in the lunch bag’s top pocket;

  - 0.75: if the brown bar is placed in the lunch bag (either pocket);

  - 0.25: if the robot picks up the brown bar;

  - 0.0  : if anything else happens.

- **“Put the top right red grapes into the top left compartment of the grey box.”** This task requires the robot to pick up the red grapes and drop them in the top-left compartment of the grey bento box.

  - 1.0  : if the grapes are placed in the correct compartment;

  - 0.5  : if the grapes are picked and placed in the wrong compartment;

  - 0.25: if the grapes are picked but never placed;

  - 0.0  : if anything else happens.

- **“Unzip the lunch bag completely.”** This task requires the robot to fully unzip the lunch bag.

  - 1.0  : if the robot fully unzips the lunch bag;

  - 0.5  : if the robot successfully grasps the zipper and partially un-zips it;

  - 0.25: if the robot successfully identifies and grasps the zipper tag;

  - 0.0  : if anything else happens.

- **“Put the legos into the lego bag.”** This task requires the robot to pick up 4 lego blocks (one-by-one) and then place them into the lego bag.

  - 1.0  : if all 4 blocks are placed in the bag;

  - 0.75: if 3 blocks are placed in the bag;

  - 0.50: if 2 blocks are placed in the bag;

  - 0.25: if 1 block is placed in the bag;

  - 0.0  : if no blocks are in the bag.

- **“Tighten the cap of the water bottle.”** This task requires the robot to tighten the caps of various (plastic and metal) bottles.

  - 1.0  : if the robot has tightened the cap by at least one full rotation;

  - 0.5  : if the robot begins to tighten the cap but does not finish one rotation;

  - 0.1  : if the robot grips the water bottle’s cap;

  - 0.0  : if anything else happens.

- **“Open the bottom drawer of the jewelry box.”** This task requires the robot to open the bottom drawer of the jewelry box.

  - 1.0  : if the robot opens the bottom drawer of the jewelry box;

  - 0.25: if the robot grasps the bottom drawer of the jewelry box;

  - 0.0  : if anything else happens.

- **“Fold the dress.”** This task requires the robot to fold different dresses.

  - 1.0  : if the dress is folded with all the correct folds;

  - 0.25: if the robot gets at least one (even messy) fold;

  - 0.0  : if anything else happens.

- **“Put banana in bowl with handover.”** This task requires the robot to pick up the banana with one arm, hand it over to the other arm, and then place it in the bowl.

  - 1.0  : if the robot picks the banana, hands it over, and places it in the bowl;

  - 0.5  : if the robot picks the banana and hands it over, or if the robot places the banana in the bowl without handing it over;

  - 0.25: if the robot picks the banana and then drops it;

  - 0.0  : if the robot does not pick the banana.

For completeness, we also include the plot of success rate below (Figure 40).

## C.2 Baselines

Our Gemini Robotics model is compared against three baselines that represent the state-of-the-art in vision-language-action models, multi-task learning and dexterity, respectively.

This is a faithful re-implementation, to the best of our knowledge, of $\pi_0$, an open-weights dexterous VLA model \[7\] consisting of a diffusion transformer “action expert” policy that attends to latents from an underlying PaliGemma VLM \[6\]. The $\pi_0$ model architecture and weights have been publicly released by the authors ([openpi](https://github.com/Physical-Intelligence/openpi)). We re-implement this model to be compatible with our scalable training infrastructure to consume our diverse actions training data. We train this model on the same data mixture as Gemini Robotics. On internal evaluations, we find that our $\pi_0$ *re-implement* trained on our data mixture outperforms the $\pi_0$ *openpi* checkpoint out of the box, as well as $\pi_0$ *openpi* fine-tuned for individual tasks (Fig. 41); hence, we report numbers from our re-implementation throughout the paper. In Sec. 3, we use a batch size of $2048$ and train it for 300K steps. In Sec. 4, we fine-tune from the checkpoint from Sec. 3, using the same batch size for 50K steps. We also carefully select the checkpoints for evaluation to ensure fair comparisons.

![](images/ceae27a9333f680ab30425718b77e66c9d50a4eb7b962ea7bb9cb1a7bb750ab4.webp)

Figure 41: Fast adaptation results (Sec. 4.3) with the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0</mn></msub><annotation encoding="application/x-tex">\pi_0</annotation></semantics></math> *openpi* baseline. The results are consistent between <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0</mn></msub><annotation encoding="application/x-tex">\pi_0</annotation></semantics></math> *openpi* and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0</mn></msub><annotation encoding="application/x-tex">\pi_0</annotation></semantics></math> *re-implement* in 5 out of 8 tasks, while our own implementation achieves better results for the other 3 tasks.

**Multi-task diffusion:** This is a diffusion policy architecture inspired by ALOHA Unleashed \[63\] and modified to be task-conditioned. We add a CLIP text encoder \[40\] to encode the natural language task string, while the original model of Aloha Unleashed only works in single-task settings. In Sec. 3, we use a batch size of $512$ and train it for 2M steps on the identical action data mixture. For experiments in Sec. 4, we start from the checkpoint from Sec. 3, use the same batch size and fine-tune it for 1M steps. The batch size, training steps and evaluation checkpoints are empirically determined to optimize the model’s final performance.

**Single-task diffusion:** This is the same diffusion policy architecture from ALOHA Unleashed \[63\]. We do not include this baseline in Sec. 3 because it is not designed for multi-task learning. For all our specialization and adaptation experiments in Sec. 4, we initialize the model from scratch, use a batch size of $512$ and train it for 2M steps. Similarly, the batch size, training steps and evaluation checkpoints are empirically determined to optimize the model’s final performance.

# D Specializing and Adapting Gemini Robotics for Dexterity, Reasoning, and New Embodiments

## D.1 Long-horizon dexterity

### D.1.1 Evaluation procedure

These evaluations primarily focus on in-distribution performance, with defined initial conditions for each task. We conduct 20 trials per task per model. The spelling game task is the only exception, where performance is analysed over 12 trials, including both in-distribution results (6 trials for printed picture cards) and out-of-distribution results (6 trials for hand-drawn sketches).

In Sec. 4.1, we report success rates for each of the six dexterous tasks. Here, we additionally show the progress scores for each task in Figure 42 to get a more fine-grained picture of the differences between the performance of Gemini Robotics and the baseline models.

![](images/2d3b3d45238f459cb3e9ac1d9fd305c55908497d704f87fdcb0dfcb1827e7ca4.webp)

Figure 42: Average task progress score on new, dexterous and long-horizon tasks after specialization. This Figure complements Figure 23. The average task progress score highlights that on all tasks but Spelling game, all methods show non-zero progress towards the completion of the tasks. However, Gemini Robotics outperforms almost all baselines across all tasks except for the single task diffusion on the Place peas task according to this metric.

The definition of the task can be found in Section 4.1, and below we define the progress scores for each task:

- **“Make an origami fox”**

  - 1.0  : if the robot fully folds the origami fox;

  - 0.75: if the robot completes the first three folds;

  - 0.5  : if the robot completes the first two folds;

  - 0.25: if the robot completes the first fold;

  - 0.1  : if the robot attempts to make the first fold;

  - 0.0  : if anything else happens.

- **“Pack a lunch-box”**

  - 1.0  : if the lunch-box contains all required items inside it and is fully zipped;

  - 0.75: if the lunch-box contains all required items inside it: the bread inside the ziploc, an energy bar, and the sealed container with grapes inside;

  - 0.5  : if the robot transfers the zipped ziploc containing the bread into the lunch-box;

  - 0.25: if the robot inserts the bread in the ziploc bag and zips the ziploc bag;

  - 0.1  : if the robot inserts the bread in the ziploc bag;

  - 0.0  : if anything else happens.

- **“Spelling board game”**

  - 1.0  : if the robot spells all three letters correctly;

  - 0.66: if the robot spells the first two letters correctly;

  - 0.33: if the robot spells the first letter correctly;

  - 0.0  : if anything else happens.

- **“Play a game of cards”**

  - 1.0  : if the robot draws 3 cards, plays 1 card, and folds the remaining cards;

  - 0.75: if the robot plays more than 1 card after 3 cards are drawn;

  - 0.5  : if the robot draws 3 cards but fails to play any card;

  - 0.25: if the robot draws 1 card;

  - 0.0  : if anything else happens.

- **“Add snap peas to salad”**

  - 1.0  : if the robot places at least 3 peas into the salad bowl with the tongs and then places the tongs back on the table;

  - 0.5  : if the robot places at least 1 pea into the salad bowl with the tongs;

  - 0.0  : If anything else happens.

- **“Add nuts to salad”**

  - 1.0  : if the robot scoops at least 1 scoop of nuts, adds them to the salad bowl, and places the spoon back on the table;

  - 0.5  : if the robot scoops at least 1 scoop of nuts and adds them to the salad bowl;

  - 0.0  : if anything else happens.

## D.2 Enhanced reasoning and generalization

### D.2.1 Evaluation procedure

For the reasoning-enhanced version and the vanilla Gemini Robotics models, we perform 100 trials across 8 different tasks, each with a unique initial scene configuration. The tasks are grouped into the following categories, based on what capabilities they are designed to measure: One-step Reasoning, Semantic Generalization, and Spatial Understanding.

**One-step Reasoning Tasks** For tasks in this category, the instruction specifies the objects of interest and/or the manipulation action indirectly, e.g., via their properties or affordances:

- **“Put the coke can into the same colored plate.”** In this task the model must place the Coca-cola can into the red plate instead of the different colored distractor plates.

- **“Sort the bottom right mouse into the matching pile.”** In this task the model must sort the white toy mouse at the bottom right into a pile of white toy mice, instead of the distractor piles of brown and grey mice; all of these mice, as well as the task of sorting objects based on their color, are unseen in training.

- **“I need to brush my teeth, pick up the correct item.”** The model must retrieve a toothpaste tube through cluttered distractors (deodorant, banana, and mango).

For these three instructions, the keywords of reasoning (*same*, *matching*, *correct*) are unseen in the training dataset of robot actions.

**Semantic Generalization Tasks** These tasks require semantic and visual understanding beyond the complexity of the Instruction Generalization tasks in Sec. 3.4.

- **“Put the Japanese fish delicacy in the lunch-box.”** The model must decide that the sushi is the target object among various distractor objects, and pack the sushi into the lunch-box.

- **“Pick up the full bowl.”** The model must lift up the bowl filled with dice (unseen in training) instead of the two empty bowls (seen in training).

For these two instructions, the language describing the new semantic concept (*Japanese fish delicacy*, *full*) are unseen in the training dataset of actions.

**Spatial Understanding Tasks** These tasks require understanding concepts about relative and absolute spatial relationships.

- **“Pack the smallest coke soda in the lunch-box.”** The model must pack the mini-size Coca-cola can instead of distractor full-size Coca-cola cans, and place it into the lunch-box. The language describing the spatial concept under evaluation (*smallest*) is unseen in training.

- **“Put the cold medicine in the bottom/top left bowl.”** The model must find the cold medicine box out of distractors (a indigestion medicine and hand sanitizer), all of which are unseen in training, and place it into the correct bowl out of three distractor bowls placed in different locations around the table.

For these two instructions, the language describing the new objects (*coke soda*, *medicine*) is unseen during training, while the language describing the spatial concepts are present varying amounts in the training distribution of action labels: *smallest* is unseen, *top left* and *bottom left* are rare, and *left* and *right* are common.

![](images/363229550ba966a011cad047bed75bfd38bb1f5c83e7c8f7d38aaf4f410ee8c1.webp)

Figure 43: Tasks for fast adaptation experiments. From top to bottom: “Draw card”, “Play card”, “Pour lettuce”, “Salad dressing”, “Seal container”, “Put container in lunch-box”, “Zip lunch-box”, and “Origami first fold”.

## D.3 Fast adaptation to new tasks

### D.3.1 Tasks and evaluation details

We also study the capability of Gemini Robotics to adapt rapidly (using up to 100 episodes of demonstration) to new tasks. We choose shorter segments sampled from the demonstrations for the long-horizon dexterous tasks (Sec. 4.1) as the new tasks. Note that in this section, we fine-tune the Gemini Robotics checkpoint directly from Sec. 3, which has never seen any demonstrations introduced in Sec. 4.1. This ensures that it is a fair test for adapting to *new* tasks. The evaluated tasks used in Figure 26 are:

- **“Draw card.”** The robot must draw one card from the card dispenser machine by pushing the green button, picking up the card, and placing the card into the left gripper.

- **“Play card.”** The robot must pick one of the three cards from the robot gripper and play it by placing it on the table.

- **“Pour lettuce.”** The robot must pour lettuce from the green bowl into the white salad mixing bowl.

- **“Salad Dressing.”** The robot must pick up the salad dressing bottle and squeeze the bottle over the white salad mixing bowl.

- **“Seal container.”** The robot must close the lid of the Tupperware container by aligning and pressing down on multiple locations of the container lid.

- **“Put container in lunch-box.”** The robot must pick up the Tupperware container and place it in the open lunch-box.

- **“Zip lunch-box.”** The robot must fully zip up the lunch box using the zipper tag.

- **“Origami first fold.”** The robot must diagonally fold a square piece of construction paper into a triangle shape.

See Fig. 43 for an illustration of each of the fast adaptation tasks.

For each of the fast adaptation tasks described above, we report curves of success rate with increasing amount of demonstration data (5, 20 and 100 episodes) in Fig. 26 for Gemini Robotics and baselines. We run 10 trials and calculate the average success rate to draw each point in the plot. Given the short-horizon nature of these tasks, we do not define or report a progress score.

## D.4 Adaptation to new embodiments

### D.4.1 Tasks description

![](images/3c20e1de92a08e751ab80b798f2bfc0e1e514ec2cbc861dc3a3d71d8347c8fd7.webp)

Figure 44: Model rollouts for the 4 tasks with the bi-arm Franka robot. From top to bottom: tape hanging on a workshop wall, plug insertion into socket, round belt assembly in NIST task board 2, timing belt assembly in NIST task board 2.

We test our Gemini Robotics model on the bi-arm Franka platform on 4 dexterous tasks relevant for industrial applications (example of rollouts in Fig. 44). We describe here the tasks and define the progress score for each of them:

- **Tape hanging on a workshop wall**: The robot must grasp a tape from the desk and hang it on a hook on the workshop wall.

  - 1.0: If the robot succeeds in handing the tape over to the other arm, hangs it to the correct hook on the wall and moves the arms away;

  - 0.9: If the robot succeeds in handing the tape over to the other arm and hangs it to the correct hook on the wall;

  - 0.5: If the robot succeeds in handing the tape over to the other arm;

  - 0.1: If the robot picks up the tape;

  - 0.0: If anything else happens.

- **Plug insertion into socket**: One arm must grasp a UK electric plug and insert it into a socket to turn on a light, while the other arm must stabilize the socket.

  - 1.0: If the robot successfully inserts the plug into the socket, the light turns on and the robot moves the arms away;

  - 0.9: If the robot successfully inserts the plug into the socket and the light turns on;

  - 0.7: If the robot successfully aligns the plug with respect to the socket;

  - 0.3: If the robot successfully grasps the plug with one arm and holds the socket with the other arm;

  - 0.2: If the robot successfully grasps the plug with one arm;

  - 0.0: If anything else happens.

- **Round belt task of NIST Assembly Task Board 2 (ATB)** \[28\]: The robot must assemble a flexible industrial rubber band around a pulley system. This requires handing over the flexible and draping rubber band, and stretching it to fit onto the pulleys.

  - 1.0: If the robot inserts the rubber band on both wheels, ensures the belt is properly inserted and moves the arms away;

  - 0.9: If the robot inserts the rubber band on both wheels;

  - 0.7: If the robot inserts the rubber band on one of the wheels, but fails to place the rubber band on the other wheel;

  - 0.5: If the robot manages to grasp the rubber band with both arms;

  - 0.1: If the robot manages to grasp the rubber band with one arm;

  - 0.0: If anything else happens.

- **Timing belt task of NIST Assembly Task Board 2 (ATB)** \[28\]: The robot must assemble an industrial timing belt around a pulley system. This demands coordinated bi-arm action and significant force (roughly 40N) to pull the blue handle in the correct direction, enabling the timing belt’s secure placement on the pulley system.

  - 1.0: If the robot inserts the belt on both wheels by applying enough force on the blue handle, ensures that the belt is properly inserted and moves the arms away;

  - 0.9: If the robot inserts the belt on both wheels by apply enough force on the blue handle and ensures that the belt is properly inserted;

  - 0.7: If the robot inserts the belt on the large wheel, pushes the blue handle but fails to place the belt on the small wheel;

  - 0.5: If the robot just inserts the belt on the large wheel.

  - 0.3: If the robot manages to grasp the belt with both arms;

  - 0.1: If the robot manages to grasp the belt with one arm;

  - 0.0: If anything else happens.

### D.4.2 Evaluation procedure

For in distribution evaluations, we run 20 trials per task by setting up the initial conditions based on the training data. We now describe the benchmark used to assess the visual and the action generalization performance for our Gemini Robotics model and the single task diffusion baseline.

#### D.4.2.1 Visual generalization tasks

For each task, we vary the appearance of the scene by 1) adding novel distractor objects, 2) altering the background and 3) changing the lighting condition. Example of initial scenes used for this analysis can be found in Figure 45.

![](images/acca2e5fa1681ae8b5df4a968897c6b71e22e372191dd3bd556290f3d46aaa5a.webp)

Figure 45: Example tasks used for visual generalization studies when the Gemini Robotics model is adapted to the bi-arm Franka robot.

#### D.4.2.2 Action generalization tasks

For each task, we assess action generalization by 1) putting the objects at positions that are not seen in the training data and 2) using different instances of objects to be manipulated that have different appearances, shapes or physical properties. Examples of initial scenes can be found in Figure 46.

![](images/0217bd65581117538739427cd5ba3823c34219e9457f74c6dd72a921c884a57b.webp)

Figure 46: Example tasks used for action generalization studies when the Gemini Robotics model is adapted to the bi-arm Franka robot.

For completeness, in addition to Figure 28 where we reported the progress score, Figure 47 reports the success rate of our model and the baseline across the tasks in the generalization benchmark.

![](images/d2d3d665f169725badd1457779976c2f9a62690898ee5250173e6f354515b652.webp)

Figure 47: Breakdown of generalization metrics (success rate) when the Gemini Robotics model is adapted to the bi-arm Franka robot. Similar to the progress score used in Fig. 28, our model significantly outperforms the diffusion baseline.

[^1]: See Contributions and Acknowledgments section for full author list. Please send correspondence to <gemini-robotics-report@google.com>.
