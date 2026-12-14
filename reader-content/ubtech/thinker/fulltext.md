---
id: ubtech:thinker
title: Thinker: A vision-language foundation model for embodied intelligence
source_url: https://arxiv.org/abs/2601.21199v1
source_sha256: e43491622247b0b3bd2177e85203ff4c5bc7e61c0b47f02b6eab0b9714624358
arxiv_id: 2601.21199
arxiv_version: v1
arxiv_eprint_sha256: f90d86bd7b706fae87cbc33007e72683cea3fcc2d75da8f087aa41af14c80859
arxiv_main_tex: conference_101719.tex
---
# Thinker: A vision-language foundation model for embodied intelligence

**Abstract**

When large vision-language models (VLMs) are applied in the field of robotics, they encounter problems that are simple for humans yet error-prone for the models. Such issues include confusion between third-person and first-person perspectives, and a tendency to overlook information in video endings during video reasoning. To address these challenges, we propose *Thinker*, a large vision language foundation model designed for embodied intelligence. We tackle the aforementioned issues from two perspectives. Firstly, we construct a large-scale dataset tailored for robotic perception and reasoning, which encompasses ego-view videos, visual grounding, spatial understanding and chain-of-thought data. Secondly, we introduce a simple yet effective approach that substantially enhances the model’s capacity for video comprehension by jointly incorporating the key frame and video as inputs. Our models achieved state-of-the-art results on two of the most commonly used benchmark datasets in the field of task planning.

foundation model, vision language model, multi-modal, embodied intelligence, spatial Intelligence

# 1 Introduction

Recently, large vision language models (VLMs) have achieved remarkable results across a wide range of domains. This has led numerous researchers to adopt VLMs in the field of robotics\[8, 10, 16\]. While VLMs excel at scene understanding, they face significant challenges in planning. In particular, they struggle to predict the robot’s future state based on the current and past observations. Most VLMs are trained primarily on visual question answering (VQA) and image captioning datasets\[14, 17, 9\], where scenes are typically depicted from a third-person perspective. The absence of robot-specific training data fundamentally constrains the capacity of current models to enable effective robotic task planning.

The fundamental reason for the gap between existing VLMs and their application in robotics is the absence of temporal and spatial information grounded in a first-person perspective. To address this limitation, we introduce our foundation model, *Thinker*, along with its four core capabilities: **Task Planning** capability enables the VLMs to understand user instructions, maintaining memory of past states and predict future states. **Spatial Understanding** capability allow the VLMs to establish an egocentric coordinate system, with the camera as the origin, such that all states and spatial relationships are defined relative to this frame of reference. **Temporal Understanding** capability is essential for VLMs to extract key information from past events and integrate this historical information with current instructions to assess the present state. **Object Grounding** capability enables the VLMs to describe the object with a format of bounding box and points. Accordingly, we have constructed a large-scale dataset to foster these capabilities. Comprehensive experiments demonstrate that *Thinker* exhibits strong general and robotic capabilities.

In this paper, we reveal partial details of the *Thinker*, including training data, model architecture, training methods, and evaluation results. We also report that our model has achieved state-of-the-art (SOTA) results on the Robovqa\[15\] and Egoplan-bench2\[12\] benchmarks.

![](images/f7429ffbb48340817fa5bf2b41b402abbba319b8718f3c7dcb4672fc2cfb6fb2.webp)

Figure 1: This figure illustrates the distribution of our crafted training datasets, that we categorized in to four types: visual grounding, ego-view, planning, industrial.

# 2 Training Data

As shown in Fig 1, Thinker is trained on large-scale and diverse datasets that strengthen its capabilities in embodied settings. Specifically, we crafted four kinds of datasets covering spatial and temporal understanding, ego-view reasoning, planning, and our in-house industrial dataset, *Industroplan*, which focuses on multi-object manipulation and transport tasks in industrial environments. A summary is provided in Table 1.

| Constructed datasets          | Originates                  | Size\* |
|:------------------------------|:----------------------------|:-------|
| Visual Grounding              | Lvis-520K,                  | 1.7M   |
|                               | Sharerobot-affordance-6.5K, |        |
|                               | Pixmopoint-570K,            |        |
|                               | Robopoint-667K              |        |
| Ego-View Reasoning            | Egoplan-it-100K             | 100K   |
| Robotic Manipulation Planning | Robovqa-800K,               | 1.8M   |
|                               | Sharerobot-1M               |        |
| Industrial Task Planning      | Industroplan-200K           | 200K   |
| the number of files           |                             |        |

Table 1: Overview of the four constructed datasets.

## 2.1 Visual Grounding Data

To develop robust spatial perception, we construct visual grounding datasets for both bounding box and point-level object localization. For bounding box grounding, We built Lvis-520K based on \[13\] which includes QA pair generated by GPT-4o\[7\] regarding object’s functions (e.g., *“Which part of the bicycle is responsible for steering?”*). We also train the model to learn graspable regions by leveraging the Sharerobot-affordance-6.5K\[8\]. For point grounding, we utilized a refined version of Pixmopoint-570K\[5\] and Robopoint-667K\[18\], which we remove instances with more than 10 points and outdoor scenes. These datasets collectively supports the development of precise spatial perception and instruction understanding.

## 2.2 Ego-View Reasoning Data

We constructed Egoplan-it-100K by carefully filtering and refining Egoplan-it\[4\], with the aim of advancing temporal reasoning and egocentric task planning. Each item includes a video clip and the last frame. We designed two task formats: open-ended and multiple-choice question. We use the labeled action as the correct option and randomly sample at least three actions from other sequences as distractors for the multiple-choice question.

## 2.3 Robotic Manipulation Planning Data

We construct a large-scale robotic planning dataset, Robovideo-1.8M, by integrating Robovqa \[15\] and Sharerobot \[8\]. Robovqa\[15\] is a large-scale dataset comprising over 800K QA pairs that span multiple embodiments, including robots, humans, and tool-assisted human interactions. In contrast, Sharerobot\[8\] contains 1M QA pairs designed for fine-grained planning in robotic manipulation tasks, covering 102 diverse scenes and 12 robot embodiments derived from Open-x-embodiment \[11\]. By training with Robovideo-1.8M, *Thinker* acquires the ability to spontaneously perform complex reasoning in robotic task scenarios.

## 2.4 Industrial Task Planning Data

To further strengthen long-horizon reasoning in real-world scenarios, we construct the *Industroplan*-200K dataset, which focuses on task planning in industrial environments involving multi-object manipulation and transportation. Each instance includes video demonstrations, task goals, and chain-of-thought annotations, covering diverse layouts, object types, and action sequences. *Industroplan* is explicitly designed for long-horizon tasks, making it suitable for training and evaluating robotic perception and planning in complex factory environments.

![](images/9f67738d66ba9243b5b0e45b2aa5f57920e4ca564097f91e458dfdb614e8042c.webp)

Figure 2: Our model supports images, videos, and complex language instructions. Video sequences, along with their last frames, are processed through a vision encoder and an adapter. All input tokens are subsequently concatenated and fed into the *Thinker* decoder.

# 3 Thinker Models

## 3.1 Model architecture

We have developed the *Thinker* base model, a large vision language model with ten billion level parameters. The architecture is shown in Fig 2. *Thinker* comprises four modules: a text tokenizer, a visual encoder and a multi-layer perceptron to align the visual and language space, and a language model backbone. This design achieves a unified representation across vision, language, and time. This allows *Thinker* to accurately capture visual details, comprehend task instructions, and conduct reasoning in multiple scenarios, thereby providing a reliable foundation for embodied intelligence.

## 3.2 Training Strategy

Thinker is trained with a two-step strategy to develop robust task planning in complex scenarios. In the first stage, we focus on building the model’s foundational perception and reasoning capabilities. In the second stage, we perform supervised fine-tuning on downstream planning tasks to align its reasoning capability with task-specific goals. This strategy empowers the model to extend its reasoning to diverse scenarios, adapt to downstream tasks, and ultimately produce executable plans in real-world settings.

## 3.3 Stage-1: Building Embodied Capabilities

The first stage focuses on establishing *Thinker*’s foundational embodied capabilities. We fine-tune *Thinker* on a combination of general datasets, spatial understanding datasets, and large-scale planning datasets, which equips it with robust spatial perception and reasoning skills, thereby providing a solid foundation for downstream task alignment and long-horizon planning in complex scenarios. In addition, we incorporate the last frame of each video clip as an auxiliary input during video understanding training, which further enhances the model’s performance.

## 3.4 Stage-2: Downstream Task Fine-Tuning

The second stage focuses on aligning *Thinker*’s reasoning capabilities with complex industrial planning tasks. We perform supervised fine-tuning on the Industroplan-200K dataset. This process enables the model to adapt its inherited reasoning ability form Stage-1 to sequential dependencies, diverse object layouts, and corrective feedback. As a result, *Thinker* can generate executable plans in real-world industrial scenarios, effectively bridging the spatial understanding with practical task execution.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
|  | Robovqa | Egoplan-bench2 |  |  |  |  |  |  |  |  |
|  | BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | BLEU-avg | Daily life | Work | Recreation | Hobbies | Overall |
| Qwen2.5-VL-7B\[3\] | 62.2 | 54.6 | 48.7 | 45.0 | 52.6 | 31.4 | 26.7 | 29.5 | 28.6 | 29.1 |
| GPT-4V\[1\] | 32.2 | 26.5 | 24.7 | 23.9 | 26.8 | 36.7 | 27.7 | 33.9 | 32.5 | 32.6 |
| Cosmos-Reason1-7B\[2\] | / | / | / | / | / | 30.7 | 31.6 | 20.3 | 20.3 | 26.8 |
| ThinkAct-7B\[6\] | 69.1 | 61.8 | 56.0 | 52.4 | 59.8 | 50.1 | 49.8 | 44.8 | 45.2 | 48.2 |
| RoboBrain-7B\[8\] | <u>72.05</u> | <u>65.35</u> | <u>59.39</u> | <u>55.05</u> | <u>62.7</u> | / | / | / | / | / |
| RoboBrain2-7B\[16\] | 37.4 | 31.0 | 27.1 | 25.8 | 30.0 | 39.41 | 32.20 | 33.88 | 26.98 | 33.23 |
| RoboBrain2-32B\[16\] | / | / | / | / | / | **64.01** | <u>53.22</u> | <u>57.92</u> | <u>52.48</u> | <u>57.23</u> |
| ***Thinker-7B*** | **72.7** | **65.7** | **59.5** | **56.0** | **63.5** | <u>63.78</u> | **54.95** | **61.20** | **52.54** | **58.21** |

# 4 Infrastructures

This section outlines our infrastructure that supports the training, fine-tuning, and inference of *Thinker*. The stack is built to (i) train jointly on heterogeneous datasets, (ii) perform parameter-efficient fine-tuning on ***Thinker-7B***, one of our proposed models, and (iii) deploy under benchmark protocols with reliability and observability.

## 4.1 Large-Scale Multi-Task Training Infrastructure

We address three practical challenges in multi-task, multi-modal training: (1) heterogeneity across sources (video with temporal context vs. single-image VQA), (2) efficient and reproducible initialization from a large pre-trained backbone, and (3) stable throughput at scale. We adopt a *unified sampling schema* that normalizes all examples into a task-aware structure covering visual inputs, textual inputs, supervision targets, and task type. Balanced task mixing is implemented with a *dynamic sampler* that adapts to validation feedback, ensuring both datasets contribute meaningfully during training. Moreover, we employ *sharded loading* and *selective freezing* to minimize memory pressure and warm-up time.

## 4.2 Inference Infrastructure for Fine-Tuned Model

A *task-aware inference pipeline* Standardizes inputs and outputs for EgoPlan-Bench2 and RoboVQA. Video inputs are converted to concise temporal visual representations for planning, whereas static-image VQA inputs are formatted for compact reasoning. Outputs are normalized to comply with each benchmark’s evaluation protocol, enabling seamless and repeatable assessment.

## 4.3 Fault Tolerance and Monitoring

We continuously track optimization signals (per-task losses), throughput, accelerator memory, and device utilization. Automated alerts surface anomalies (e.g., drops in utilization or loss drift), enabling rapid operator intervention with minimal wasted compute. Long-horizon training runs employ *periodic checkpointing* (model, optimizer, and data-loader cursor) to allow swift recovery from node failures. On interruption, the launcher resumes from the latest consistent state without reprocessing large portions of the dataset.

# 5 Evaluation Results

## 5.1 Benchmarks and Protocols

For evluation on **Robovqa**\[15\], we report BLEU-1$\sim$4 on free-form textual answers as our primary metric and treat a match against any reference in the answer set as correct. We adopt the standard Top-1 accuracy as the primary evaluation metric for **Egoplan-bench2**\[12\]. These datasets collectively cover a broad spectrum of video-language reasoning and planning capabilities, ensuring a rigorous and fair assessment of performance.

## 5.2 Main Results

We compare our proposed *Thinker-7B* against seven SOTA VLM baselines that span both open-source and closed-source families: Qwen2.5-VL-7B \[3\], GPT-4V \[1\], Cosmos-Reason1-7B \[2\], ThinkAct-7B \[6\], RoboBrain-7B \[8\], RoboBrain2-7B \[16\], and RoboBrain2-32B \[16\]. Table 2 reports the full results on *Robovqa* and *Egoplan-bench2*.

#### Performance on Robovqa

*Thinker-7B* achieves the best performance across BLEU-1/2/3/4 with scores of **72.7, 65.7, 59.5, 56.0** and a average BLEU score of **63.5**. Specifically, *Thinker-7B* surpass the second best\[8\] by **0.8**. This results highlight *Thinker-7B*’s ability to parse fine-grained spatiotemporal cues and to decompose complex long-range planning tasks into coherent textual responses. Importantly, the margin over GPT-4V demonstrates the necessity of robotics-tailored training, as general-purpose VLMs struggle to align with task-specific reasoning requirements.

#### Performance on Egoplan-bench2

With the best accuracy of 58.2, *Thinker-7B* outperforms all baselines in both general and embodied VLMs comprehensively. The consistently strong scores across diverse domains, first place in three of four, indicate that our model is not only adept at handling common household or recreational tasks but also exhibits competitive planning ability in professional and work-related scenarios. This breadth of capability confirms *Thinker-7B*’s adaptability to diverse egocentric contexts.

Across two challenging robotic benchmarks, our model consistently outperforms both general-purpose and embodied VLMs, highlighting its robust video perception and robot-task understanding capabilities.

# 6 Future works

We will soon release the full technical report of *Thinker*, along with detailed descriptions, and open-source its architecture and weights. In parallel, we plan to explore world models and video–language–action models built upon this foundation.

## References

[1] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. , 2023.

[2] Alisson Azzolini, Junjie Bai, Hannah Brandon, Jiaxin Cao, Prithvijit Chattopadhyay, Huayu Chen, Jinju Chu, Yin Cui, Jenna Diamond, Yifan Ding, et al. Cosmos-reason1: From physical common sense to embodied reasoning. , 2025.

[3] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. , 2025.

[4] Yi Chen, Yuying Ge, Yixiao Ge, Mingyu Ding, Bohao Li, Rui Wang, Ruifeng Xu, Ying Shan, and Xihui Liu. Egoplan-bench: Benchmarking multimodal large language models for human-level planning. , 2023.

[5] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art vision-language models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 91–104, 2025.

[6] Chi-Pin Huang, Yueh-Hua Wu, Min-Hung Chen, Yu-Chiang Frank Wang, and Fu-En Yang. Thinkact: Vision-language-action reasoning via reinforced visual latent planning. , 2025.

[7] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. , 2024.

[8] Yuheng Ji, Huajie Tan, Jiayu Shi, Xiaoshuai Hao, Yuan Zhang, Hengyuan Zhang, Pengwei Wang, Mengdi Zhao, Yao Mu, Pengju An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 1724–1734, 2025.

[9] Sahar Kazemzadeh, Vicente Ordonez, Mark Matten, and Tamara Berg. Referitgame: Referring to objects in photographs of natural scenes. In *Proceedings of the 2014 conference on empirical methods in natural language processing (EMNLP)*, pages 787–798, 2014.

[10] Jiaming Liu, Mengzhen Liu, Zhenyu Wang, Lily Lee, Kaichen Zhou, Pengju An, Senqiao Yang, Renrui Zhang, Yandong Guo, and Shanghang Zhang. Robomamba: Multimodal state space model for efficient robot reasoning and manipulation. , pages arXiv–2406, 2024.

[11] Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration 0. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 6892–6903. IEEE, 2024.

[12] Lu Qiu, Yi Chen, Yuying Ge, Yixiao Ge, Ying Shan, and Xihui Liu. Egoplan-bench2: A benchmark for multimodal large language model planning in real-world scenarios. , 2024.

[13] Vignesh Ramanathan, Anmol Kalia, Vladan Petrovic, Yi Wen, Baixue Zheng, Baishan Guo, Rui Wang, Aaron Marquez, Rama Kovvuri, Abhishek Kadian, et al. Paco: Parts and attributes of common objects. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 7141–7151, 2023.

[14] Christoph Schuhmann, Richard Vencu, Romain Beaumont, Robert Kaczmarczyk, Clayton Mullis, Aarush Katta, Theo Coombes, Jenia Jitsev, and Aran Komatsuzaki. Laion-400m: Open dataset of clip-filtered 400 million image-text pairs. , 2021.

[15] Pierre Sermanet, Tianli Ding, Jeffrey Zhao, Fei Xia, Debidatta Dwibedi, Keerthana Gopalakrishnan, Christine Chan, Gabriel Dulac-Arnold, Sharath Maddineni, Nikhil J Joshi, et al. Robovqa: Multimodal long-horizon reasoning for robotics. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 645–652. IEEE, 2024.

[16] BAAI RoboBrain Team, Mingyu Cao, Huajie Tan, Yuheng Ji, Minglan Lin, Zhiyu Li, Zhou Cao, Pengwei Wang, Enshen Zhou, Yi Han, et al. Robobrain 2.0 technical report. , 2025.

[17] Guowei Xu, Peng Jin, Ziang Wu, Hao Li, Yibing Song, Lichao Sun, and Li Yuan. Llava-cot: Let vision language models reason step-by-step. , 2024.

[18] Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. , 2024.
