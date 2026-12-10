---
id: tencent:hy-embodied-0-5
title: HY-Embodied-0.5: Embodied Foundation Models for Real-World Agents
source_url: https://arxiv.org/abs/2604.07430
source_sha256: 6039d1d553836f0483e7fdd037205700c2e1216426fd100a28ceddff0de4765a
ocr_sha256: c71b929ba9ab51bbd1252c3511ea3e451f7e9504c7c6ab35d1c7b6e2e24d512d
---

# HY-Embodied-0.5: Embodied Foundation Models for Real-World Agents

Tencent Robotics X × HY Vision Team

## Abstract

We introduce HY-Embodied-0.5, a family of foundation models specifically designed for real-world embodied agents. To bridge the gap between general Vision-Language Models (VLMs) and the demands of embodied agents, our models are developed to enhance the core capabilities required by embodied intelligence: spatial and temporal visual perception, alongside advanced embodied reasoning for prediction, interaction, and planning. The HY-Embodied-0.5 suite comprises two primary variants: an efficient model with 2B activated parameters designed for edge deployment, and a powerful model with 32B activated parameters targeted for complex reasoning. To support the fine-grained visual perception essential for embodied tasks, we adopt a Mixture-of-Transformers (MoT) architecture to enable modality-specific computing. By incorporating latent tokens, this design effectively enhances the perceptual representation of the models. To improve reasoning capabilities, we introduce an iterative, self-evolving post-training paradigm. Furthermore, we employ on-policy distillation to transfer the advanced capabilities of the large model to the smaller variant, thereby maximizing the performance potential of the compact model. Extensive evaluations across 22 benchmarks, spanning visual perception, spatial reasoning, and embodied understanding, demonstrate the effectiveness of our approach. Our MoT-2B model outperforms similarly sized state-of-the-art models on 16 benchmarks, while the 32B variant achieves performance comparable to frontier models such as Gemini 3.0 Pro. In downstream robot control experiments, we leverage our robust VLM foundation to train an effective Vision-Language-Action (VLA) model, achieving compelling results in real-world physical evaluations. Code and models are open-sourced at https://github.com/Tencent-Hunyuan/HY-Embodied.

![](images/e3fdd9885812e91b31544d1f027e62db25c1e266fbbf70c8675c7a30f4997e83.webp)

![](images/cb67bd10162f34f8ff111e5f9a69485e03f8159a78437ee3331f393326d3326d.webp)

![](images/cf4e72ff4a7eac5c78d90f4eff90efbc9bd15c5851415add1c684d51009a6b0e.webp)  
Fig. 1: Performance of HY-Embodied-0.5 MoT-2B on spatial and embodied benchmarks as well as downstream robot control tasks. HY-Embodied-0.5 pushes the frontier of embodied VLMs, while excelling in downstream real-world robot evaluations.

## Contents

1 Introduction 3
2 Model Architecture 4
2.1 HY-ViT 2.0: Efficient Native-Resolution Visual Encoder . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .
2.2 Modality-Adaptive Computing with Mixture-of-Transformers . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5
2.3 Visual Latent Tokens Connecting Vision and Language 6
3 Pre-training 6
3.1 Pre-training Data 6
3.1.1 Visual Perception Data 7
3.1.2 Embodied-Centric Data 7
3.1.3 Spatial-Centric Data 9
3.1.4 General Understanding Data 10
3.2 Training Recipe 10
3.3 Training Strategy 11
4 Post-training 12
4.1 Supervised Fine-tuning 12
4.1.1 Data Construction 12
4.1.2 Training Recipe 12
4.2 Reinforcement Learning 12
4.2.1 Data Construction 12
4.2.2 Reward Designs 12
4.2.3 Training Recipe 14
4.3 Evolving Deep Thinking with Iterative Training 14
4.4 Large-to-Small On-Policy Distillation 15
5 Evaluation 16
5.1 Results of HY-Embodied-0.5 MoT-2B 16
5.2 Results of HY-Embodied-0.5 MoE-A32B 18
5.3 Analysis 18
6 Robot Control Results 23
7 Conclusion 24
A Contributors 30
B Visualizations 31

## 1 Introduction

Intelligent agents (Yao et al., 2023; Park et al., 2023; Yang et al., 2024a; Xie et al., 2024) have emerged as a foundational paradigm for problem-solving (Lu et al., 2024) and workflow automation (Yang et al., 2024a; Wu et al., 2024b), driven by revolutionary progress in large language models (LLMs) (Google, 2025; OpenAI, 2025; Anthropic, 2025; DeepSeek-AI et al., 2024). These agents are playing an increasingly pivotal role in diverse applications, ranging from coding (Yang et al., 2024a) and personal assistance (Wu et al., 2024b) to scientific research (Lu et al., 2024). Extending agents into physical environments naturally becomes a promising next frontier. While Vision-Language Models (VLMs) (Liu et al., 2023; Bai et al., 2023) have achieved substantive progress in recent years, developing VLMs capable of seamlessly perceiving, reasoning, and acting within physical and embodied scenarios remains a significant challenge. To enable robust real-world agents, current VLMs require substantial advancements in two primary dimensions: (1) Fine-Grained Visual Perception: Precise, fine-grained visual perception is the fundamental prerequisite for understanding the physical world and making informed decisions for specific actions. However, existing VLMs still exhibit notable deficiencies in capturing the granular details required for physical grounding. (2) Embodied Prediction, Interaction, and Planning: Mainstream VLMs, predominantly trained on static, web-scale datasets, excel in general-purpose scenarios but remain inadequately optimized for embodied environments, lacking the action-oriented capabilities essential for dynamic prediction, interaction, and planning in the physical world.

In this report, we present HY-Embodied-0.5, a family of foundation models purpose-built for real-world agents. Driven by the goal of translating digital intelligence into the physical world, we build these models upon the VLM paradigm (Liu et al., 2023). We believe that embodied VLMs uniquely bridge the gap between LLM agents and physical agents, enabling the vast open-world knowledge of large language and multimodal models to be fully leveraged for real-world tasks. The HY-Embodied-0.5 family instantiates two primary variants: a highly efficient multimodal Mixture-of-Transformers (MoT) (Liang et al., 2024) model (2B activated / 4B total parameters) optimized for real-time responsiveness and edge deployment, and a powerful Mixture-of-Experts (MoE) (Shazeer et al., 2017) model (32B activated / 407B total parameters) engineered to tackle complex visual perception and embodied reasoning tasks. By innovating across model architecture, data curation, and training strategies, we systematically enhance the models' capabilities in both visual perception and embodied tasks. Our models achieve state-of-the-art performance across extensive perception and embodied benchmarks, with their practical effectiveness validated in downstream robotic control tasks.

To improve the visual perception and embodied understanding capabilities of the model, we propose several innovations to develop HY-Embodied-0.5. In terms of architecture, we introduce a lightweight yet powerful native-resolution Vision Transformer (ViT) (Dosovitskiy et al., 2020; Dehghani et al., 2023; Tschannen et al., 2025) for visual encoding, a Mixture-of-Transformers architecture to enable modality-adaptive computation and improve the model's visual modeling capacity, and incorporate visual latent tokens (Zelikman et al., 2024; Pfau et al., 2024) to better connect vision and language. For data, we build high-quality perception and embodied pre-training data of over 100M training samples, covering basic perception, spatial perception, embodied perception, and reasoning and planning. By constructing real robot data and high-quality reasoning data, we improve the model's ability to solve real-world problems and complex tasks. Regarding training, we design an iterative, self-evolving post-training paradigm. We iteratively improve the thinking abilities of our model by using a small amount of cold start data, combined with iterative reinforcement learning (Shao et al., 2024) and rejection sampling supervised finetuning (SFT) (DeepSeek-AI et al., 2025). Finally, through a large-to-small on-policy distillation (Agarwal et al., 2024; Thinking Machines Lab, 2025) approach to transfer knowledge from the large model to the small model, we significantly improve the performance of the edge variant of our model.

Evaluation plays a central role in driving the development of HY-Embodied-0.5. To comprehensively evaluate the model's capabilities in visual perception and embodied tasks, we construct an evaluation suite comprising 22 public benchmarks, covering visual perception, spatial reasoning, and embodied understanding. Our HY-Embodied-0.5-MoT-2B achieves the best performance on 16 out of 22 benchmarks among compared generalist and specialist embodied VLMs of similar sizes. It achieves an average score of $58.0\%$ across all 22 benchmarks, outperforming the generalist VLM Qwen3-VL-4B (Bai et al., 2025) and the specialist embodied VLM RoboBrain2.5-4B (Tan et al., 2026)—both of which have larger activated parameters—by $10.2\%$ and $8.6\%$, respectively. Notably, our embodied model also achieves comparable performance to the widely used open-source model Qwen3.5 on general VLM understanding tasks, demonstrating that our model possesses both strong generalizability and powerful embodied task capabilities. Our most powerful HY-Embodied-0.5-MoE-A32B model achieves an average score of $67.0\%$ across the 22 benchmarks, surpassing the frontier model Gemini 3.0 Pro ( $63.6\%$ ) (Google, 2025). These results strongly validate the effectiveness of our training strategy, data construction, and architectural design.

This report provides a comprehensive introduction to HY-Embodied-0.5. The rest of the report is structured as follows: Section 2 details the model architecture and the underlying design rationale. Section 3 presents the details of data construction, training recipes, and training strategies during the pre-training phase. Section 4 details the comprehensive post-training pipeline, covering data design principles and training strategies for both the SFT and RL stages, as well as the iterative post-training process and the specifics of large-to-small distillation. Section 5 presents comprehensive quantitative and qualitative results, validating the superior performance of HY-Embodied-0.5 across various visual perception and embodied tasks. Section 6 introduces our practices of applying the foundational VLM to downstream robot control tasks, demonstrating the strong results of our VLA model in real-world control scenarios.

## 2 Model Architecture

HY-Embodied-0.5 is built upon the common VLM paradigm and architecture comprising a vision encoder and a large language model. To enhance the visual perception capabilities of the model, we introduce several architectural improvements designed for the edge variant (i.e., HY-Embodied-0.5-MoT-2B) to better understand visual inputs while achieving a better balance between visual and language capabilities. Firstly, we train an efficient yet powerful native-resolution Vision Transformer (ViT) (Dosovitskiy et al., 2020; Dehghani et al., 2023) optimized for edge-device deployment. Serving as an advanced iteration of the HY-ViT series (Hunyuan Vision Team et al., 2025), this model inherently supports arbitrary-resolution inputs and achieves accurate, robust perception within a lightweight footprint by distilling knowledge from a larger internal model. Secondly, we adopt a Mixture-of-Transformers architecture (Liang et al., 2024) to enable modality-adaptive computation. By introducing non-shared parameters specifically for the vision branch, we significantly boost visual performance while mitigating the degradation of language capabilities often caused by heavy visual training. We further design an independent full-attention mechanism and apply auxiliary visual supervision for the vision component to facilitate better visual modeling. Finally, inspired by recent progress in latent thinking (Zelikman et al., 2024; Pfau et al., 2024) and vision registers (Darcet et al., 2023), we append dedicated visual latent tokens to the end of each visual input sequence. With a specifically designed supervision, these tokens further improve the models' overall perceptual capacity. The overall architecture is shown in Figure 2.

### 2.1 HY-ViT 2.0: Efficient Native-Resolution Visual Encoder

The ViT model is the fundamental building block for adapting LLMs to multi-modal scenarios. It projects visual inputs into the language embedding space, enabling the LLM to seamlessly process both visual and textual inputs. The ViT model used in HY-Embodied-0.5 is an upgraded version of HY-ViT. Building upon its native support for arbitrary-resolution inputs, HY-ViT 2.0 utilizes a larger scale of pre-training data, introduces a tiny LLM to provide language supervision signals, and incorporates visual reconstruction supervision to ensure minimal information loss in the visual signals fed to the LLM. To ensure real-time performance on edge devices, we employ a 400M-parameter ViT model for HY-Embodied-0.5 and train it via distillation from a more powerful internal ViT, helping our model achieve efficient and accurate visual representations. Furthermore, we train a larger version of the ViT to generate discrete visual representations capable of both understanding and reconstruction. This representation features a codebook size of 2k and compresses every 8×8 image patch into a single discrete code. We use this discrete representation to supervise the output of the model's visual tokens. Further details are provided in Section 2.2.

![](images/98363b21df8d39d10da78021975c087456017be818cf2498cf62ce411a0cfde0.webp)  
Fig. 2: HY-Embodied-0.5 Mixture-of-Transformers Architecture. The MoT design decouples the processing of visual and textual tokens by employing modality-specific QKV and FFN layers, alongside distinct attention mechanisms. Visual latent tokens and mixed optimization loss are employed to bridge and stress the relationships between modalities during large-scale training.

### 2.2 Modality-Adaptive Computing with Mixture-of-Transformers

Adaptive computing architectures have been widely applied in Large Language Models (LLMs) and Vision-Language Models (VLMs), demonstrating an effective balance between computational efficiency and performance, typically through Mixture-of-Experts (MoE) and Mixture-of-Transformers (MoT) strategies. We incorporate the MoT architecture into our model. By introducing non-shared parameters for language and vision tokens, we improve the visual modeling capacity while mitigating the degradation of the model's inherent language capabilities caused by heavy visual training. We find this strategy especially effective for small edge models, as it doubles the inherently limited total parameter count while introducing negligible overhead to training and inference efficiency. Specifically, before multi-modal training begins, we duplicate the Feed-Forward Network (FFN) and QKV parameters of the language model, initializing these duplicated parameters with the weights of the pre-trained LLM. During the forward process, all visual tokens output by the

ViT are computed using this duplicated set of parameters, while text tokens are computed using the original text-specific parameters.

Beyond employing the MoT architecture, we make further improvements to better model visual inputs. As illustrated in Figure 3, we design distinct attention mask patterns for visual and text tokens. Since visual data lacks the unidirectional nature characteristic of language sequences, we find that bidirectional attention is more beneficial for visual modeling, which becomes even more natural when we use the MoT architecture. Additionally, given that over half of the tokens in multi-modal data are vision tokens, we introduce a visual next-code prediction task to better optimize the vision branch in the MoT and provide stronger supervision signals. Specifically, using the discrete visual representations from the larger ViT as supervision, we apply an MLP module to the LLM output features of the vision branch to predict the discrete code of the next patch (see Vision Loss in Figure 2). These designs enable the MoT to achieve better visual modeling, effectively improving the model's overall visual capabilities and performance on fine-grained perception tasks.

![](images/29f0aa9d2a39cc4885e050c108d2c568acdb6a99f4691cdca4d23b972dfadf46.webp)  
Fig. 3: Attention Computation of our Modality-Adaptive MoT. We visualize the attention computation under actual interleaved multi-modal sequences with distinct colors.

### 2.3 Visual Latent Tokens Connecting Vision and Language

Inspired by recent progress in latent thinking (Zelikman et al., 2024; Pfau et al., 2024) and vision registers (Darcet et al., 2023), we find that appending a learnable visual latent token to the end of each visual element (e.g., an image or a video frame) is beneficial for improving the capabilities of small VLMs. Furthermore, during the pre-training phase, we use the global features from a large ViT to supervise the output features of this token, which further improves model performance (see Global Loss in Figure 2). We observe that this visual latent token effectively connects visual and textual content. A more intuitive understanding of its function can be seen from the visualization in Figure 12.

## 3 Pre-training

Building upon the HY large language model (Hunyuan-1.8B, Tencent Hunyuan Team (2025)), our training pipeline embeds physical world understanding from the earliest phases of training. Specifically, during the initial large-scale pre-training stage, we introduce a diverse and extensive corpus of visual perception data—spanning 2D and 3D grounding, depth estimation, and image segmentation. This early integration fundamentally enhances the model's capacity to perceive and interpret complex physical environments. Following this, a targeted mid-training stage aligns the model's capabilities with downstream embodied requirements. By blending rich embodied and spatial datasets with general-domain data, we effectively enhance the model's spatial cognition and complex reasoning capabilities for real-world agentic applications.

### 3.1 Pre-training Data

We compile a diverse and high-quality set of vision-language data to formulate our pre-training and mid-training mixtures. Specifically, the data composition integrates low-level visual perception data with dedicated datasets formulated for embodied tasks and spatial cognition. To construct the overall training corpus, these specialized, domain-specific data sources are directly combined with large-scale general understanding data.

#### 3.1.1 Visual Perception Data

Omni-Detection. We curate an Omni-Detection dataset comprising both 2D and 3D detection data to strengthen the model's grounding and object recognition capabilities. Source images are drawn from large-scale datasets, including OpenImages (Kuznetsova et al., 2020), Objects365 (Shao et al., 2019), RefCOCO (Yu et al., 2016), SA-1B (Kirillov et al., 2023), etc. For samples with high-quality annotations, we directly convert the existing labels into a unified detection format. For unlabeled data or those with low-quality annotations, we employ an automated labeling pipeline: we first utilize a VLM to identify objects, then combine SAM (Carion et al., 2025) with VLM grounding to determine their coordinates. A stronger VLM teacher is subsequently deployed to verify the accuracy of these generated annotations. The detection tasks encompass object tagging and the prediction of 2D and 3D bounding boxes. We obtain 62M Omni-Detection data in total. In our implementation, all coordinates are normalized to integers ranging from 0 to 1000 and represented in a fixed output format.

Depth Estimation. Depth estimation, encompassing both absolute and relative depth, serves as a critical channel for embodied VLMs to perceive the physical environment. We derive sensor-based ground truth from large-scale indoor and outdoor 3D datasets, alongside autonomous driving corpora, to construct question-answering pairs based on specific image coordinates. To ensure data quality, our point-sampling strategy explicitly excludes pixels located on object boundaries, at infinity, or within physically inconsistent regions. To facilitate effective data fusion across diverse sources, we normalize the camera focal lengths across all images, thereby standardizing the scale of depth measurements. In addition to absolute metric depth, we generate a substantial volume of relative depth data based on real-world distances to enhance the model's comprehensive spatial understanding. This process results in a specialized dataset comprising approximately 36M samples.

Segmentation. For semantic segmentation, we source high-resolution, high-quality segmentation maps from the SA-1B dataset (Kirillov et al., 2023). Given the dense and highly detailed nature of SA-1B annotations, we apply a filtering process to remove excessively small, disproportionately large, and highly fragmented object masks. Upon obtaining the refined binary mask matrices, we adopt the methodology established by PaliGemma (Beyer et al., 2024). Specifically, we expand our tokenizer vocabulary to encode these masks, converting them into structured question-answering pairs formatted for VLM prediction. This pipeline yields approximately 5M segmentation samples, designed to enhance the model's fine-grained visual perception and edge-awareness capabilities.

Pointing and Counting. Object pointing and counting are notoriously challenging tasks for VLMs, frequently leading to enumeration errors and spatial hallucinations. However, precise point-level perception is essential for fine-grained embodied manipulation. To explicitly reinforce the model's comprehensive object comprehension, we formulate a specialized, high-difficulty pointing and counting dataset. Specifically, we source ground-truth point annotations from open-source datasets such as Pixmo-Points (Deitke et al., 2025). To ensure sufficient task complexity, we deliberately filter and select scenes containing a high density of target objects from our broader detection corpora. We obtain approximately 11M object-counting and pointing data for training.

#### 3.1.2 Embodied-Centric Data

To construct the embodied dataset, we aggregate open-source annotated data alongside ego-view robotics manipulation sequences recorded in real-world environments. To systematically address the operational requirements of physical agents, we organize our data into a three-tiered hierarchy: embodied perception, semantic understanding, and high-level planning and manipulation. The perception tier establishes foundational spatial and physical awareness; the semantic tier bridges visual inputs with contextual reasoning; and the planning tier provides supervision for sequential decision-making and action execution.

![](images/6b5cf2fbc564f18b81d888fedc9b7a15ed5f10bd5b4bf5f7162062aa5d204111.webp)  
Fig. 4: Data Distribution for Pre-training and Mid-training Stages. We conduct large-scale embodied pre-training and mid-training to establish foundational and advanced physical-world competencies. The pre-training mixture encompasses over 200B tokens based on spatial, robotics, and visual perception tasks. The mid-training stage leverages over 12M high-quality QA pairs for complex real-world execution based on diverse spatial and embodied domains.

Grounding. Visual grounding provides the foundational spatial guidance required for embodied execution. Building upon the large-scale perception pre-training, we incorporate scenarios directly aligned with physical manipulation. This dataset is compiled from open-source datasets, including Molmo (Deitke et al., 2025), RoboPoint (Yuan et al., 2024), and RefSpatial (Zhou et al., 2025), alongside our in-house annotations. The defined tasks encompass point-level object localization, bounding box prediction, and referring expression comprehension. During the data filtering and annotation process, we isolate elements critical to embodied operations, such as target interactive objects and the robotic manipulators themselves. This targeted selection explicitly reinforces the model's spatial recognition within operational environments.

Affordance. Affordance prediction integrates visual grounding with user instructions, demanding a higher level of task comprehension. We source training data from established affordance benchmarks, including RoboAfford (Hao et al., 2025) and ShareRobot (Tan et al., 2026). Additionally, we repurpose a subset of our existing embodied grounding data. Specifically, we employ a VLM to generate contextually appropriate user instructions, directly pairing the original spatial grounding annotations with these generated operational commands.

Trajectory. Trajectory prediction is essential for internal planning in embodied tasks; however, the utility of such data is constrained by factors like waypoint density and spatial accuracy. We source annotated trajectory data from open-source datasets, including MolmoAct (Lee et al., 2025), ShareRobot (Tan et al., 2026), and FSD (Yuan et al., 2025). Furthermore, we extract actual motion trajectories from large-scale embodied manipulation video clips (Wu et al., 2024a; O'Neill et al., 2024; Khazatsky et al., 2024) by employing the tracking model cotracker3 (Karaev et al., 2025) to trace the position of the robotic arm or agent. For these extracted trajectories, we retain the first frame of the video as the visual input for the question-answering pair. The extracted sequences are then downsampled to a maximum of 15 waypoints and visually plotted onto the image. Finally, we deploy a stronger VLM judge to evaluate the accuracy of these plotted trajectories and filter the data accordingly.

Understanding. Embodied understanding represents a synthesis of multi-level VLM capabilities, encompassing foundational spatial cognition, task state evaluation, planning strategy formulation, and the interpretation of in-image annotations. We source a substantial volume of question-answering data from open-source datasets, including Robo2VLM (Chen et al., 2025), RoboVQA (Sermanet et al., 2024), RoboRefit (Lu et al., 2023), and RoboInter-VQA (Li et al., 2026). To construct the final understanding dataset, we filter these raw QA pairs based strictly on data quality and annotation accuracy.

Planning. Embodied planning requires the model to assess the current execution state and comprehend the target task objective. To construct this dataset, we utilize a VLM to annotate the primary tasks within robotic manipulation video clips (Wu et al., 2024a; Bu et al., 2025; Wu et al., 2025). We then temporally segment these videos to extract ground-truth labels for subsequent actions. The resulting segments are formatted into query-response pairs that prompt the model to predict future action sequences. Additionally, we explicitly define task constraints within the user instructions to enhance the model's instruction-following capabilities. Finally, we supplement these generated sequences with open-source planning question-answering pairs sourced from datasets such as RoboVQA (Sermanet et al., 2024) and RoboInter (Li et al., 2026).

Reasoning. To extend the model's capabilities beyond standard operational instructions, we construct a complex, in-house reasoning dataset situated in real-world embodied environments. This corpus specifically targets scenarios demanding long-horizon reasoning. The problem scope encompasses action sequencing, multi-image action comprehension, future state prediction, visual puzzle resolution, and intuitive physics reasoning.

#### 3.1.3 Spatial-Centric Data

Spatial-centric data focuses on understanding and reasoning about three-dimensional environments from visual observations. Unlike embodied-centric data that emphasizes agent-environment interactions, spatial-centric data targets the fundamental capabilities of perceiving geometric structures, establishing visual correspondences, and reasoning about spatial relationships. We categorize spatial-centric data into five types: Correspondence, Geometry, Configuration, Measurement, and Dynamics. Raw data is sourced from ScanNet (Dai et al., 2017), ScanNet++ (Yeshwanth et al., 2023), ARKitScenes (Baruch et al., 2021) and our self-collected data.

Correspondence. Correspondence data establishes associations between visual elements across different viewpoints, frames, or representational spaces (e.g., 2D to 3D). This capability is fundamental for multi-view understanding and serves as the foundation for downstream spatial reasoning tasks. Our correspondence data includes two primary forms: (1) cross-frame point matching that identifies corresponding points between temporally adjacent frames, formulated as both coordinate-based and visual marker-based question-answering pairs; and (2) 2D-3D instance mapping that links 2D bounding boxes in image space to 3D instance identifiers in the scene representation. We leverage posed RGB-D sequences, where camera intrinsics and extrinsics enable precise projection between coordinate systems. The data generation pipeline first computes visibility information for sampled frames, then generates QA pairs that query point correspondences using either explicit coordinates or visual dot markers overlaid on images.

Geometry. Geometry data captures the three-dimensional structure of scenes, including depth relationships and spatial extent. We focus on depth perception tasks that require understanding relative and absolute distances from the camera viewpoint. The geometry data encompasses: (1) depth estimation, where models predict the depth of specific points indicated by coordinates or visual markers; and (2) depth comparison, where models determine which of two indicated points is closer to or farther from the camera. Both coordinate-based and visual dot-based formulations are included to evaluate different input modalities. The pipeline samples point pairs with sufficient depth disparity (typically $\zeta0.3m$ ) to ensure unambiguous annotations.

Configuration. Configuration data addresses the spatial arrangement and relationships between objects within a scene. This category covers static spatial understanding without explicit metric measurements. We generate four types of configuration QA pairs: (1) object counting that queries the number of instances for specific categories or combinations of categories; (2) relative distance identification that determines which object among a candidate set is closest to a reference object; (3) relative direction determination that identifies the directional relationship (left, right, front, back) of a target object relative to an observer's position and facing direction; and (4) distance ranking that orders multiple objects by their proximity to a reference. The data is derived from 3D bounding box annotations and instance segmentation. For relative direction tasks, we compute angles on the 2D ground plane between the observer's forward vector and the query vector, with filtering to exclude ambiguous cases where angular differences are insufficient.

Measurement. Measurement data requires precise metric estimation of spatial quantities. Unlike configuration data that focuses on relative relationships, measurement tasks demand numerical outputs in physical units. We include three measurement types: (1) object size estimation that predicts the longest dimension of an object in centimeters, derived from the maximum axis length of oriented 3D bounding boxes; (2) absolute distance computation that measures the Euclidean distance between two objects in meters, calculated as the minimum distance between their 3D bounding boxes; and (3) room size estimation that predicts the total floor area in square meters. These tasks are generated from scenes with calibrated 3D reconstructions, ensuring metric accuracy. We apply filtering to exclude trivially close object pairs (<0.2m) for distance tasks and restrict size queries to objects with unique instances to avoid ambiguity.

Dynamics. Dynamics data captures motion and temporal changes in spatial environments, including both camera ego-motion and object movement. For camera dynamics, we generate data that describes the spatial transformation between frames, including relative rotation and translation patterns. The pipeline first computes frame-to-frame geometric relations and stores them in a structured format, then generates QA pairs querying camera movement characteristics. For object dynamics, we leverage dense 3D point tracks across video sequences, with annotations containing 3D coordinates, visibility flags, and camera extrinsics. QA pairs query object movement patterns using either coordinate-based or visual marker-based formulations.

#### 3.1.4 General Understanding Data

We incorporate a substantial volume of in-house general VLM data to establish the model's foundational reasoning and comprehension capabilities. This diverse corpus is systematically categorized to target several core domains: general semantics (e.g., image captioning and world knowledge), STEM proficiency (e.g., mathematics, coding, and scientific reasoning), fine-grained visual parsing (e.g., document understanding, charts, and OCR), complex problem-solving (e.g., logical reasoning, multi-round dialogues, multi-image contexts, and complex instruction following), and agentic operations (e.g., GUI navigation). To optimize the learning curriculum, we partition these general datasets into two distinct subsets based on their scale and annotation quality, allocating them to the pre-training and mid-training stages, respectively. Throughout both training phases, these broad-domain datasets are jointly trained with the specialized embodied corpora, ensuring a robust baseline performance alongside advanced physical-world competencies.

### 3.2 Training Recipe

As illustrated in Figure 4, our training recipe is structured into two sequential stages. The first stage consists of large-scale pre-training, where the model is optimized over a massive multimodal corpus comprising more than 600B tokens to establish foundational visual-linguistic alignment. Following this phase, the model undergoes a dedicated mid-training stage. In this second phase, training is conducted on a carefully curated mixture of approximately 25M data samples, seamlessly integrating the aforementioned embodied, spatial, and general understanding datasets.

![](images/da1a5f0c2149e611acbdc32cd2def6bc6377967da4527873108239febf4e75a3.webp)  
Fig. 5: Training Pipeline for HY-Embodied-0.5 Series. Large-scale pre-training establishes the models' foundational multi-modal representations and robust spatial-embodied perception. The subsequent Embodied Post-training phase explicitly enhances complex reasoning capabilities through iterative self-evolution and reinforcement learning. Finally, we employ on-policy distillation to effectively transfer the knowledge from large variants to edge deployment.

Pre-training. In this stage, the training corpus comprises 389 billion tokens of general understanding data and 236 billion tokens of embodied and perception data. Within the latter, spatial and robotics data account for 43%, and visual perception data make up the rest. We allocate large-scale data with homogeneous patterns to this pre-training phase, reserving more fine-grained data for the mid-training stage. We set the base learning rate to 5e-5, the ViT learning rate to 5e-6, the weight decay to 1e-4, and the global batch size to 256. Training samples are packed to a maximum context length of 32k tokens based on the length of each question-answering pair. The parameters of the ViT, the MoT module, and the latent visual tokens are all trainable. The gradients for the ViT and visual tokens are updated once every five steps.

Embodied-Spatial Mid-training. In the Embodied-Spatial Mid-training stage, we introduce higher-quality and more complex embodied and spatial data, encompassing approximately 30 million instances. We mix the general understanding, embodied, and spatial data at a ratio of 12:5:3, and unify all prompt templates and coordinate formats. We apply variant-specific data strategies during this phase: for the MoT-2B model, we utilize a mixture of long and short reasoning chains, differentiated via \think and \no\_think tokens following Qwen3-VL; conversely, for the MoE-32B model, we exclusively employ short-chain data to concentrate on embodied fine-tuning. During training, we retain the sequence packing method and initial learning rate from the pre-training stage, while introducing a cosine learning rate decay. We freeze all ViT parameters and exclusively update the HY-Embodied-0.5 modules.

### 3.3 Training Strategy

Based on our Mixture-of-Transformers (MoT) design, we adopt a vision loss, a global loss, and a standard LLM loss to respective supervise the visual tokens, latent tokens, and language tokens. For the visual next-code prediction task, we apply a cross-entropy loss over the predicted logits from the vision branch. Let $N_{v}$ denote the number of visual tokens, $p_{i}$ be the predicted probability distribution for the i-th token, and $z_{i}$ be the target discrete code generated by the teacher ViT. The vision loss is formulated as:

$$
\mathcal {L} _ {\mathrm{vision}} = - \frac {1}{N _ {v}} \sum_ {i = 1} ^ {N _ {v}} \log p _ {i} (z _ {i})
$$

To explicitly align the visual latent token with the overarching image semantics, we compute the negative cosine similarity between the mapped hidden states of the latent token ( $f_{latent}$ ) and the global CLS feature extracted from the teacher ViT ( $f_{teacher}$ ). The global loss is defined as:

$$
\mathcal {L} _ {\text { global }} = - \frac {f _ {\text { latent }} ^ {\top} f _ {\text { teacher }}}{\| f _ {\text { latent }} \| \| f _ {\text { teacher}} \|}
$$

During the large-scale pre-training phase, the model is jointly optimized using the summation of these three objectives: $L_{total} = L_{llm} + L_{vision} + L_{global}$. In the subsequent mid-training and all fine-tuning stages, we discard the vision and global supervision signals, exclusively optimizing the standard autoregressive language loss ( $L_{llm}$ ).

## 4 Post-training

### 4.1 Supervised Fine-tuning

#### 4.1.1 Data Construction

In the supervised fine-tuning (SFT) stage, we focus on reinforcing the models' long-chain reasoning capabilities. We sample a subset of high-complexity, multi-step problems from the aforementioned spatial, embodied, and general data sources, together with more in-house reasoning data. For these instances, we construct Chain-of-Thought (CoT) (Wei et al., 2022) trajectories via a human-model collaborative pipeline. The generated CoTs are subsequently evaluated by an LLM across multiple dimensions, including reasoning quality, logical correctness, and sequence repetition. We additionally verify the exact match accuracy of the final deduced answers. This pipeline yields approximately 100k cold-start CoT instances, which are utilized to train the MoT-2B and MoE-A32B variants.

#### 4.1.2 Training Recipe

During the cold-start SFT phase, we continue to optimize the models using the standard cross-entropy loss. However, unlike the pre-training and mid-training stages, we explicitly disable sequence packing. Each training sample is processed individually to isolate and emphasize the independent reasoning chain of each data entry. We maintain the base learning rate at 5e-5 throughout this training process.

### 4.2 Reinforcement Learning

#### 4.2.1 Data Construction

For reinforcement learning, we dynamically construct the training data according to the current model capability, rather than relying on a fixed dataset. We maintain a large candidate pool covering diverse embodied capabilities, and in each RL round use the latest model to perform multi-sample evaluation on this pool. Samples that are solved correctly in all attempts are discarded as overly easy, while samples that fail in all attempts are removed as overly difficult. We retain only samples with partial success, as these examples lie near the model's current capability frontier and typically provide the most informative learning signals for policy improvement.

To avoid over-optimizing RL toward a narrow subset of embodied capabilities, we further balance the selected data across different capability dimensions, including perception, prediction, interaction, and planning. Each RL stage is trained on a newly constructed set of 50K samples. As the model improves, this procedure continuously refreshes the effective training distribution, forming a simple capability-adaptive curriculum that stabilizes optimization and supports sustained gains in embodied reasoning.

#### 4.2.2 Reward Designs

A key challenge of RL for embodied models is that the target outputs are highly heterogeneous, spanning geometric grounding, trajectory prediction, discrete decisions, continuous estimation, and open-ended reasoning. A single uniform reward is therefore inadequate. In our RL stage, we adopt a task-aware reward design, where each sample is assigned a reward function according to the structure of its target output:

![](images/e56a3747695cad709dd8df72b9b4a9190fa8218885640189ce409b3d068001f1.webp)  
Fig. 6: Reward Designs for Embodied Reinforcement Learning. To accommodate diverse embodied tasks during RL optimization, we systematically formulate reward functions into four categories: Grounding-Based for spatial localization, Regression-Based for numerical estimation, Trajectory-Based for motion and planning, and Textual-Based for general and semantic reasoning.

$$
r = R _ {t} (y, y ^ {\star}) \in [ 0, 1 ].\tag{1}
$$

Our principle is to use deterministic and structure-aware rewards whenever the target admits reliable parsing, and to resort to an LLM judge only when deterministic evaluation is insufficient.

For tasks with explicit geometric structure, we use dense rewards based on geometric similarity rather than exact match. Concretely, grounding tasks are evaluated by overlap- or distance-based measures such as IoU, Hungarian-matched IoU, normalized point distance, and Chamfer distance, which provide graded supervision for localization and fine-grained perception. For trajectory prediction and planning tasks, we similarly use path-aware rewards based on sequence or curve similarity, such as DTW- and Fréchet-distance-based scores, optionally combined with endpoint consistency terms. These rewards are important for embodied settings, where partial spatial or temporal correctness should be distinguished from complete failure.

For outputs with discrete or strongly constrained formats, we use lighter-weight exact-match-style rewards. This includes multiple-choice prediction, binary judgment, counting, and other structured-answer tasks. When the target is sequential but discrete, such as sorting or ordering, we instead use partial-credit rewards based on sequence similarity, e.g., normalized longest common subsequence. For continuous estimation tasks, we adopt regression-style rewards that decay smoothly with relative error, which provide more informative signals than hard-threshold accuracy.

Finally, for open-ended embodied reasoning tasks whose correctness cannot be robustly determined by rules alone, we use an LLM-based judge as a fallback:

$$
r _ {\mathrm{free}} = J (q, y, y ^ {\star}),\tag{2}
$$

where q is the input, y is the model response, and $y^{\star}$ is the reference answer. This fallback extends the reward framework to free-form reasoning tasks while preserving deterministic scoring whenever possible.

Overall, our reward design follows a simple principle: reward structure should match output structure. Dense geometric and regression-style rewards are used where partial correctness is meaningful, exact matching is used where the answer space is unambiguous, and LLM-based judgment is reserved for genuinely open-ended cases. We find this hybrid design important for stabilizing RL over diverse embodied capabilities.

#### 4.2.3 Training Recipe

We optimize the model in the RL stage with a GRPO-based objective (Shao et al., 2024). For each multimodal input $x = (I, Q)$, we sample a group of $G$ responses from the current policy $\pi_{\theta_{\mathrm{old}}}$ and score them with the task-aware reward in Section 4.2.2. Let the resulting rewards be $\{r_1, \ldots, r_G\}$. We compute group-relative advantages by normalizing rewards within each sampled group,

$$
A _ {i} = \frac {r _ {i} - \mu (\mathbf {r})}{\sigma (\mathbf {r})}, \qquad \mathbf {r} = \{r _ {1}, \ldots , r _ {G} \},\tag{3}
$$

and share the same advantage across all tokens in the corresponding rollout. This relative normalization is particularly suitable for embodied RL, where tasks are highly heterogeneous and raw reward scales are not directly comparable across samples.

The policy is then updated with a clipped policy-ratio objective:

$$
\mathcal {L} _ {\mathrm{RL}} (x) = - \frac {1}{\sum_ {i = 1} ^ {G} | y _ {i} |} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| y _ {i} |} \min \left(\rho_ {i, t} A _ {i}, \operatorname{clip} \left(\rho_ {i, t}, 1 - \epsilon_ {\text {low}}, 1 + \epsilon_ {\text {high}}\right) A _ {i}\right),\tag{4}
$$

where

$$
\rho_ {i, t} = \frac {\pi_ {\theta} (y _ {i , t} \mid x , y _ {i , <   t})}{\pi_ {\theta_ {\mathrm{old}}} (y _ {i , t} \mid x , y _ {i , <   t})}.\tag{5}
$$

In practice, we use a group size of G = 16 and adopt an essentially on-policy update scheme by matching the PPO (Schulman et al., 2017) mini-batch size to the rollout batch size.

To stabilize training, we further incorporate several practical controls. We mask groups with zero reward variance, since they do not provide meaningful relative learning signals. We also apply quality control to overlong and repetitive responses, and use additional length-related shaping for selected subjective tasks. Moreover, we adopt asymmetric clipping with an effective importance-ratio range of $[0.8, 1.35]$, which we find more stable than a symmetric clipping rule in long-chain multimodal RL.

In all RL experiments, we use a maximum prompt length of 16,384 tokens and a maximum response length of 16,384 tokens. Rollouts are sampled with temperature 1.0, top-p = 1.0, and top-k = -1. The training batch size is 128, the learning rate is $8 \times 10^{-7}$, and each RL stage is run for 5 epochs. We also enable standard memory-efficient training techniques such as gradient checkpointing and parameter/optimizer offloading to support stable optimization of the large embodied model.

### 4.3 Evolving Deep Thinking with Iterative Training

While RL directly improves task reward, it does not necessarily guarantee high-quality reasoning traces. In embodied tasks, correct answers may arise from very different internal processes, ranging from coherent spatial reasoning to unstable shortcuts. To further improve the depth and consistency of reasoning, we introduce an iterative self-evolving training paradigm based on rejection sampling fine-tuning (RFT).

Starting from the latest model checkpoint after RL, we perform multi-sample rollout on a curated data pool and evaluate the sampled responses offline using criteria aligned with the reward functions in RL. We then retain only samples that are solved correctly in some, but not all, rollouts. This filtering removes examples that are already saturated as well as examples that remain out of reach, and concentrates on the model's current learnable frontier. Among these retained samples, we further score the quality of the reasoning traces with a stronger teacher model and keep only those whose thinking quality exceeds a predefined threshold. In practice, this process filters approximately 1M candidate examples into around 300K high-quality traces for the subsequent SFT stage.

The role of RFT is complementary to RL. RL is effective for exploration, as it helps the model discover better behaviors through reward-driven search, but its supervision is indirect and relative. RFT instead converts these discoveries into explicit positive supervision by selecting high-quality successful traces and training the model to reproduce them. In this sense, RL expands the capability frontier, while RFT consolidates the best newly discovered reasoning patterns into more stable behavior.

We therefore alternate RL and RFT throughout post-training. In each cycle, RL improves the model through online optimization, and RFT distills the resulting high-quality reasoning traces through supervised refinement. This iterative process gradually transforms occasional success into reliable capability, and we find it particularly effective for cultivating deep thinking in embodied models.

### 4.4 Large-to-Small On-Policy Distillation

Although the large HY-Embodied-0.5 model exhibits substantially stronger embodied reasoning ability, our practical deployment target is the compact model. We therefore introduce a large-to-small on-policy distillation stage to transfer the teacher's reasoning behavior into the student. The goal of this stage is not merely model compression, but preserving as much of the teacher's embodied competence and thinking style as possible under a much smaller capacity budget.

The key observation is that reasoning ability is not only reflected in final outputs, but also in the token-level continuation distribution along the generation process. Standard offline distillation on teacher-generated responses is therefore insufficient, since it only exposes the student to teacher trajectories and does not supervise the student on its own decoding states. To address this, we adopt an on-policy distillation strategy: the student first rolls out its own response

$$
y = (y _ {1}, \ldots , y _ {T}) \sim \pi_ {s} (\cdot | x),\tag{6}
$$

and the teacher is then applied under teacher forcing on the same student-generated prefixes. Let $\pi_{t}(\cdot \mid x, y_{<t})$ and $\pi_{s}(\cdot \mid x, y_{<t})$ denote the teacher and student next-token distributions at step t, respectively. We optimize the student by minimizing

$$
\mathcal {L} _ {\mathrm{OPD}} = \mathbb {E} _ {x, y \sim \pi_ {s} (\cdot | x)} \left[ \frac {1}{| y |} \sum_ {t = 1} ^ {| y |} \mathrm{KL} (\pi_ {t} (\cdot | x, y _ {<   t}) \| \pi_ {s} (\cdot | x, y _ {<   t})) \right].\tag{7}
$$

This design allows the student to learn from the teacher precisely on the states induced by its own policy, where its errors actually occur. Compared with conventional offline distillation, it substantially reduces the mismatch between training and inference, and transfers a richer signal than final-answer imitation alone. In our setting, this is particularly important because the capabilities acquired by the large model through RL and RFT are distributed across the entire reasoning process rather than concentrated only in the final answer.

OPD also fits naturally into our post-training pipeline. RL expands the capability frontier of the large model, RFT consolidates newly discovered high-quality reasoning traces, and OPD then transfers these refined behaviors into the compact model. In this sense, OPD serves as the final bridge from capability discovery in the large model to capability deployment in the small model, enabling the released compact model to inherit a substantial portion of the teacher's embodied reasoning ability.

Table 1: Results for HY-Embodied-0.5 MoT-2B under 22 Embodied-Relevant Benchmarks. We compare HY-Embodied-0.5 MoT-2B with existing state-of-the-art embodied foundation VLMs under 7B parameters across benchmarks for Embodied Understanding, Spatial Understanding, and Perception. We use \_\_\_\_ and \_\_\_\_ to denote the best and second-best results. Results for HY-Embodied-0.5 MoT-2B are reported in thinking mode, while for all other models, we report the better performance between non-thinking and thinking modes.

<table><tr><td>Capability</td><td>Benchmark</td><td>HY-Embodied0.5 MoT-2B</td><td>Qwen3-VL* 2B</td><td>Qwen3-VL* 4B</td><td>RoboBrain2.5 4B</td><td>MiMo-Embodied7B</td></tr><tr><td rowspan="2">Visual Preception</td><td>CV-Bench</td><td>89.2</td><td>80.0</td><td>85.7</td><td>86.9</td><td>88.8</td></tr><tr><td>DA-2K</td><td>92.3</td><td>69.5</td><td>76.5</td><td>79.4</td><td>72.2</td></tr><tr><td rowspan="8">Embodied Understanding</td><td>ERQA</td><td>54.5</td><td>41.8</td><td>47.3</td><td>43.3</td><td>46.8</td></tr><tr><td>EmbSpatial-Bench</td><td>82.8</td><td>75.9</td><td>80.7</td><td>73.8</td><td>76.2</td></tr><tr><td>RoboBench-MCQ</td><td>49.2</td><td>36.9</td><td>45.8</td><td>44.4</td><td>43.6</td></tr><tr><td>RoboBench-Planning</td><td>54.2</td><td>36.2</td><td>36.4</td><td>39.2</td><td>58.7</td></tr><tr><td>RoboSpatial-Home</td><td>55.7</td><td>45.3</td><td>63.2</td><td>62.3</td><td>61.8</td></tr><tr><td>ShareRobot-Aff.</td><td>26.8</td><td>19.8</td><td>25.5</td><td>25.5</td><td>9.0</td></tr><tr><td>ShareRobot-Traj.</td><td>73.3</td><td>41.6</td><td>62.2</td><td>81.4</td><td>50.6</td></tr><tr><td>Ego-Plan2</td><td>45.5</td><td>35.5</td><td>38.8</td><td>52.6</td><td>39.9</td></tr><tr><td rowspan="12">Spatial Understanding</td><td>3DSRBench</td><td>57.0</td><td>39.9</td><td>43.9</td><td>44.8</td><td>42.0</td></tr><tr><td>All-Angles Bench</td><td>55.1</td><td>42.3</td><td>46.7</td><td>43.8</td><td>49.0</td></tr><tr><td>MindCube</td><td>66.3</td><td>28.4</td><td>31.0</td><td>26.9</td><td>36.2</td></tr><tr><td>MMSI-Bench</td><td>33.2</td><td>23.6</td><td>25.1</td><td>20.5</td><td>31.9</td></tr><tr><td>RefSpatial-Bench</td><td>45.8</td><td>28.9</td><td>45.3</td><td>56.0</td><td>48.0</td></tr><tr><td>SAT</td><td>76.7</td><td>45.3</td><td>56.7</td><td>51.3</td><td>78.7</td></tr><tr><td>SIBench-mini</td><td>58.2</td><td>42.0</td><td>50.9</td><td>47.3</td><td>53.1</td></tr><tr><td>SITE-Bench-Image</td><td>62.7</td><td>52.3</td><td>61.0</td><td>57.9</td><td>49.9</td></tr><tr><td>SITE-Bench-Video</td><td>63.5</td><td>52.2</td><td>58.0</td><td>54.8</td><td>58.9</td></tr><tr><td>ViewSpatial</td><td>53.1</td><td>37.2</td><td>41.6</td><td>36.6</td><td>36.1</td></tr><tr><td>VSIBench</td><td>60.5</td><td>48.0</td><td>55.2</td><td>41.7</td><td>48.5</td></tr><tr><td>Where2Place</td><td>68.0</td><td>45.0</td><td>59.0</td><td>65.0</td><td>63.6</td></tr></table>

## 5 Evaluation

### 5.1 Results of HY-Embodied-0.5 MoT-2B

Evaluation Settings. We evaluate HY-Embodied-0.5 MoT-2B on a comprehensive suite of 22 benchmarks covering visual perception, embodied understanding, and spatial understanding.

We evaluate HY-Embodied-0.5 MoT-2B on a comprehensive suite of 22 benchmarks covering visual perception, embodied understanding, and spatial understanding. To assess foundational visual and multimodal capabilities, we utilize CV-Bench (Tong et al., 2024) and DA-2K (Yang et al., 2024b). Moving beyond basic perception, the model's physical and geometric reasoning is tested through benchmarks focusing on 3D spatial comprehension and multi-view geometry, including 3DSRBench (Ma et al., 2025), EmbSpatial-Bench (Du et al., 2024), RoboSpatial-Home (Song et al., 2025), All-Angles Bench (Yeh et al., 2026),

MindCube (Yin et al., 2025), and MMSI-Bench (Yang et al., 2025b). We further evaluate its situated environmental awareness and spatial grounding using RefSpatial-Bench (Zhou et al., 2025), SAT (Ray et al., 2024), SIBench-mini (Yu et al., 2025), SITE-Bench (Wang et al., 2025), ViewSpatial (Li et al., 2025), VSIBench (Yang et al., 2025a), and Where2Place (Yuan et al., 2024). Finally, to measure embodied agency, encompassing affordance recognition, trajectory prediction, and complex task planning, the model is evaluated on ERQA (Team et al., 2025) RoboBench-MCQ (Luo et al., 2025), RoboBench-Planning (Luo et al., 2025), ShareRobot (Ji et al., 2025)-Affordance and Trajectory, and Ego-Plan2 (Qiu et al., 2024).

Unless otherwise specified, we report the micro-average score over all evaluation samples. For several benchmarks with task-specific protocols, we follow their corresponding metrics: 3DSRBench and SAT are evaluated using circular accuracy, ShareRobot-Bench-Affordance is evaluated using mIoU, and ShareRobot-Bench-Trajectory is evaluated using 1-DFD, where DFD denotes Dynamic Fréchet Distance. Since lower DFD indicates better trajectory similarity, we report 1 – DFD so that higher values consistently indicate better performance across benchmarks. We use the same evaluation setting for the A32B model, so that results are directly comparable across model scales.

Baselines and Reporting Protocol. We compare HY-Embodied-0.5 MoT-2B with representative generalist and specialist embodied VLMs, including Qwen3-VL (Bai et al., 2025), RoboBrain (Tan et al., 2026), and MiMo-Embodied (Xiaomi Embodied Intelligence Team, 2025). For the Qwen family, we use Qwen3-VL as the main baseline rather than Qwen3.5-VL. In our evaluation setting, we observe that Qwen3.5-VL often produces excessively repetitive outputs, which can lead to overlong thinking sequences and significantly degraded evaluation results. To reduce the impact of such mode-specific instability and make the comparison more robust, for all baseline models we report the better result between thinking and non-thinking modes. In contrast, for HY-Embodied-0.5 MoT-2B we report the result in thinking mode. This makes the comparison conservative with respect to our model.

Main Results. Table 1 summarizes the benchmark results of HY-Embodied-0.5 MoT-2B. Overall, our model achieves the best performance on 16 out of 22 benchmarks and ranks second on 4 additional benchmarks, showing strong and consistent performance across a broad range of embodied tasks.

Across the three evaluation categories, HY-Embodied-0.5 MoT-2B demonstrates a well-balanced capability profile. It achieves leading results on visual perception benchmarks, indicating that the proposed visual architecture provides a strong foundation for downstream embodied reasoning. On embodied understanding tasks, the model also performs competitively and shows clear strengths in perception, grounding, and structured decision-making, while remaining competitive on planning- and trajectory-intensive benchmarks. Its most significant advantage appears on spatial understanding benchmarks, where it consistently outperforms competing models on the majority of tasks. This strong spatial performance suggests that HY-Embodied-0.5 MoT-2B has developed particularly effective fine-grained spatial reasoning ability, which is a key requirement for real-world embodied agents.

Another notable observation is that HY-Embodied-0.5 MoT-2B remains highly competitive despite its compact size. Compared with larger baselines, our 2B model still achieves superior performance on most benchmarks, suggesting that the gains do not come from scale alone, but also from our embodied-centric design in architecture, data construction, and post-training. Overall, these results show that HY-Embodied-0.5 MoT-2B achieves a strong balance between compact model size and embodied capability, making it a strong edge model for real-world agent deployment.

Results on General Benchmarks. To evaluate our model's general visual understanding capabilities, we test it across several domains. These include general visual knowledge and hallucination mitigation (RealWorldQA (xAi, 2024), Hallusion-Bench (Guan et al., 2024)), perception and reasoning (BLINK (Fu et al., 2024), CharXiv-RQ (Wang et al., 2024)), as well as document parsing and text-centric visual question answering (DocVQA (Mathew et al., 2021), OCRBench (Liu et al., 2024), TextVQA (Singh et al., 2019)). In Figure 7, we compare HY-Embodied-0.5 MoT-2B with two size-matched general VLMs, namely Qwen3-VL-2B-Thinking and InternVL 3.5-2B, on these benchmarks. The results show that while HY-Embodied-0.5 MoT-2B demonstrates strong performance in embodied and spatial understanding, it also achieves performance comparable to the size-matched general VLMs on general visual tasks.

![](images/d0d49aa6360ab842d562abb28b64c9bba77f92bcc0483875cfa06f484aded385.webp)  
Fig. 7: Performance on General Understanding Benchmark. Comparison of HY-Embodied-0.5 MoT-2B with size-matched general VLMs. The results demonstrate that while our model is specifically optimized for spatial and embodied reasoning, it successfully maintains comparable and highly competitive performance across diverse general visual understanding tasks.

### 5.2 Results of HY-Embodied-0.5 MoE-A32B

We evaluated our HY-Embodied-0.5 MoE A32B against several state-of-the-art visual agents, including Kimi K2.5 (Kimi Team, 2026), Seed 2.0 (Bytedance Seed, 2025), Gemini 3.0 Pro (Google, 2025), and Qwen 3.5 A17B (Qwen Team, 2026), using the same benchmarking methodology described above. For Gemini 3.0 Pro and Seed 2.0, assessments were conducted via their official APIs under thinking mode. Results are summarized in Table 2. Across 22 benchmarks, HY-Embodied-0.5 MoE A32B achieved first place in 7 tasks (32%) and second place in 6 tasks (27%), yielding an overall score of 67.0, outperforming Gemini 3.0 Pro by 3.4 points (vs. 63.6), Seed 2.0 by 0.8 points (vs. 66.2), Qwen 3.5 A17B by 0.9 point (vs. 66.1), and Kimi K2.5 by 5.9 points (vs. 61.1).

### 5.3 Analysis

In this subsection, we provide a detailed analysis of the HY-Embodied-0.5 model. We first present qualitative results on critical tasks involving visual perception and embodied environments. Then, leveraging our mix-chain architecture, we illustrate the chain-of-thought process to demonstrate the model's test-time scaling capabilities in long-chain mode. Finally, we validate our design choices through efficiency evaluations of the MoT architecture and attention visualizations of the visual latent tokens.

Qualitative Results on Visual Perception Tasks. Empowered by our large-scale, high-quality visual and embodied perception datasets, as well as comprehensive spatial recognition data, our model demonstrates robust proficiency across foundational visual tasks. As illustrated in Fig. 8, in depth estimation scenarios—encompassing both the absolute distance from a specified point to the camera and the direct distance between objects across multiple views—our model yields predictions that are significantly closer to the Ground Truth (GT) compared to baseline models such as open-sourced model Qwen3 VL, proprietary model Seed2.0 VL, and embodied-specific model RoboBrain-2.5. Furthermore, in visual grounding tasks, the model exhibits high precision, delivering accurate results in bounding box detection, point-level localization, and region-level captioning. Notably, for complex counting tasks, our model effectively leverages a visual Chain-of-Thought (CoT) reasoning process. By sequentially identifying and assigning precise spatial coordinates to each target object during the reasoning phase, it logically deduces the accurate final answer. Collectively, these results underscore our model's exceptional capability in low-level visual perception, which inherently establishes a robust foundation for its superior performance in complex embodied environments.

Table 2: Results for HY-Embodied-0.5 MoE-A32B Compared with Existing Frontier VLMs. We evaluate our model against state-of-the-art agents across 22 benchmarks under visual perception, embodied, and spatial understanding. We use \_\_\_\_ and \_\_\_\_ to denote the best and second-best results.

<table><tr><td>Capability</td><td>Benchmark</td><td>HY-Embodied0.5 MoE A32B</td><td>KimiK2.5</td><td>Seed2.0</td><td>Qwen3.5 A17B</td><td>Gemini3.0 Pro</td></tr><tr><td rowspan="2">Visual Preception</td><td>CV-Bench</td><td>88.8</td><td>89.0</td><td>88.5*</td><td>88.6</td><td>85.4*</td></tr><tr><td>DA-2K</td><td>90.2</td><td>83.4</td><td>92.3*</td><td>83.3</td><td>83.6*</td></tr><tr><td rowspan="8">Embodied Understanding</td><td>ERQA</td><td>62.3</td><td>59.8</td><td>61.8*</td><td>61.0</td><td>65.0*</td></tr><tr><td>EmbSpatial-Bench</td><td>84.1</td><td>81.5</td><td>81.0*</td><td>83.8</td><td>83.6*</td></tr><tr><td>RoboBench-MCQ</td><td>62.8</td><td>59.0</td><td>66.5*</td><td>63.8</td><td>69.2*</td></tr><tr><td>RoboBench-Planning</td><td>59.3</td><td>60.0</td><td>60.1*</td><td>56.7</td><td>60.0*</td></tr><tr><td>RoboSpatial-Home</td><td>76.6</td><td>66.0</td><td>71.7*</td><td>74.9</td><td>57.1*</td></tr><tr><td>ShareRobot-Aff.</td><td>28.6</td><td>21.5</td><td>27.5*</td><td>29.3</td><td>24.8*</td></tr><tr><td>ShareRobot-Traj.</td><td>76.9</td><td>68.5</td><td>71.8*</td><td>73.8</td><td>68.7*</td></tr><tr><td>Ego-Plan2</td><td>51.4</td><td>47.4</td><td>56.6*</td><td>55.3</td><td>60.0*</td></tr><tr><td rowspan="12">Spatial Understanding</td><td>3DSRBench</td><td>56.6</td><td>55.9</td><td>58.2*</td><td>56.6</td><td>58.3*</td></tr><tr><td>All-Angles Bench</td><td>71.8</td><td>64.8</td><td>69.3*</td><td>72.1</td><td>73.4*</td></tr><tr><td>MindCube</td><td>69.2</td><td>57.8</td><td>55.2*</td><td>59.0</td><td>66.0*</td></tr><tr><td>MMSI-Bench</td><td>39.2</td><td>36.5</td><td>47.6*</td><td>43.8</td><td>48.0*</td></tr><tr><td>RefSpatial-Bench</td><td>57.2</td><td>43.3</td><td>72.2*</td><td>61.0</td><td>33.2*</td></tr><tr><td>SAT</td><td>87.3</td><td>79.3</td><td>86.2*</td><td>86.0</td><td>88.0*</td></tr><tr><td>SIBench-mini</td><td>67.3</td><td>63.0</td><td>65.9*</td><td>66.3</td><td>68.0*</td></tr><tr><td>SITE-Bench-Image</td><td>74.7</td><td>73.8</td><td>75.6*</td><td>77.1</td><td>75.4*</td></tr><tr><td>SITE-Bench-Video</td><td>72.5</td><td>71.5</td><td>68.9*</td><td>72.3</td><td>69.8*</td></tr><tr><td>ViewSpatial</td><td>59.8</td><td>45.2</td><td>56.4*</td><td>52.2</td><td>50.8*</td></tr><tr><td>VSIBench</td><td>68.3</td><td>54.2</td><td>51.0*</td><td>61.1</td><td>57.9*</td></tr><tr><td>Where2Place</td><td>70.0</td><td>64.0</td><td>73.0*</td><td>76.0</td><td>52.0*</td></tr></table>

\* Results self-collected via API in March 2026.

Qualitative Results on Embodied Tasks. Benefiting from the extensive and diverse embodied and spatial understanding data utilized during training, our model demonstrates comprehensive and highly accurate performance across multiple hierarchical levels of embodied tasks, specifically Embodied Perception (Grounding), Scene Understanding, and Task Planning. As illustrated in Fig. 9, in the Grounding task, the model exhibits precise localization capabilities, successfully outputting accurate bounding box coordinates for specific target objects (e.g., a pot, an orange, a basket, and a red star) amidst various cluttered robotic environments. For Scene Understanding, the model proves adept at parsing complex 3D spatial relationships. It accurately answers questions by correctly identifying objects based on their relative positions (such as locating a green cube between other blocks) and verifying intricate spatial statements among multiple items. Furthermore, in Task Planning scenarios, the model showcases strong sequential reasoning. Given a high-level objective and a history of completed steps, it accurately deduces the logical next actions—whether it involves determining the sequential placement of a tomato across different receptacles or inferring the next manipulation step in a multi-step supermarket picking task. More visualizations are provided in the Appendix.

![](images/b753db90ae80cb072d6cad57314221d7e18cd48836b6bb5c8137466c0b31fca3.webp)  
Fig. 8: Visualization Results on Visual Perception Tasks. Empowered by our comprehensive visual perception training, HY-Embodied-0.5 MoT-2B demonstrates superior proficiency across foundational vision tasks, including depth estimation, object detection, and complex counting, outperforming competing embodied-specific and general VLMs.

![](images/936ab0a58a3ae9127d247328f36bb8d0c9e19b94a19acb17b7059220246748f1.webp)  
Fig. 9: Visualization Results on Embodied Tasks. Our model demonstrates comprehensive proficiency across embodied tasks, including precise visual grounding, logical action planning, and scene understanding.

Spatial Reasoning  
![](images/baecd2b582a87692db6e54c24e4a764759ebf1ddc38dee26e8ab04a298d7b505.webp)  
Model Reasoning  
Embodied Reasoning

Embodied Reasoning

![](images/3c6a7abc748958fc67f507e05f9428c51b96febb181397cca1d3a2be866a2be4.webp)

If the yellow robot gripper follows the yellow trajectory, what will happen?
Choices: A. Robot puts the soda on the wooden steps. B. Robot moves the soda in front of the wooden steps. C. Robot moves the soda to the very top of the wooden steps. D. Robot picks up the soda can and moves it up.

![](images/9e22e20babd68085a61d6129712d3adea3d9d8bc9eefefeb3c42bd88e659054a.webp)

Got it, let's look at the image.
The soda is on the green gripper,
and the wooden steps are the tray
area behind. The trajectory is
pointing towards the wooden
steps (the tray). So the robot will
move the soda (the can with
yellow path) onto the wooden
steps, which is option A.
Let's check the options: A says
put on wooden steps, which
matches the direction. The other
options are moving in front, top,
or picking up, which don't fit the
path going to the wooden tray.
</Think>
<Answer> A</Answer>

![](images/820ed96e98e7a6ae74ab7ce565d0bb4c82bdda916ab885acd99b0956d4be022f.webp)

Choices: A. Yellow. B. Purple. C. Blue. D. Green.

Model Reasoning

![](images/198caa3824a7dd4127a81025bde4e373ff54330165260ecac2a721017b886a8e.webp)

Got it, let's figure this out. The turkey is in the left bowl, and the gravy is in the bottom right (the small jug with brown gravies). To move gravies on turkey, we need to take gravies from the jug and put them on the turkey. The blue trajectory is from the gravies jug to the turkey bowl. Let's check the paths: Yellow is from the pink bowl (gravies? No, pink has broccoli), Purple is from maybe another place, Green is to the cranberry, Blue is from the gravies to the turkey. So the correct one is C, Blue.
</Think>

<Answer> C </Answer>

HY-Embodied-0.5 MoT-2B

Spatial Reasoning  
![](images/7a3dcbf13a79816228b84e4b47365164a756230efd76f7120095718f78d9e43b.webp)

Question

These are frames of a video. You are a robot beginning at the chair facing the radiator. You want to navigate to the door. You will perform the following actions (Note: for each [please fill in], choose either 'turn back,' 'turn left,' or 'turn right'): 1. [please fill in] 2. Go forward until the door. You have reached the final destination.
Options: A. Turn Back B. Turn Left C. Turn Right

![](images/26b2c046534710df9e6d2aeff506e89ed40a9fe1d27c39c04936672696382433.webp)

<Think> Got it, let's figure this out. The robot starts facing the radiator, wants to get to the door. First, look at the video frames: the door is in the area that's behind the initial direction (since initial is facing radiator, turning back would face the direction of the door, then go forward). Wait, the starting position is chair facing radiator. To get to the door, first, the robot needs to turn back (so face the opposite direction of the radiator, which is towards the door area), then go forward. Let's check the options. So the first action is Turn Back, option A.</Think>
<Answer> A</Answer>

![](images/184af12cf6508791d9bc39e0270fabcdac11e0b716ef3c3c8182b46f411d77b5.webp)

Question

The figure represents a 5x5 grid (5 rows and 5 columns) containing various animals, where each 1x1 square is considered a block and each block contains an animal from ['cat', 'dog', 'elephant', 'giraffe', 'rabbit']. Please answer the following question based on the provided information. How many blocks contain dog? Available options: A. 3 B. 6 C. 0 D. 1.

Model Reasoning

![](images/437e695d2c6cfbca8afb8473c3420cfc3ec76032a3315d6244870fe0cb15fd5e.webp)

General Reasoning

Images Input

Which AED is closest when I'm at the West Gate? Select from the following choices.
(A) AED in 1900 attachment
(B) AED in 1600 attachment
(C) AED in 5000 attachment
(D) AED in 2000 attachment

EMERGENCY MAP

![](images/a11d7a6224a5b2e717f45aaaeaf9332da26bb87113afddbb72469fdc320d887e.webp)

![](images/2a6fbb8e75e01872ea086af1ac731e8d1118a575681ddbec948d34cc5bafc17c.webp)

<Think>
Got it, let's tackle this problem step by step. First, I need to look at the extent map. The West Gate is marked with a black square at the bottom left, and above it is the Innis Arden Way. Now, let's find each AED's position and the distance to the West Gate. First, let's list the AEDs with their numbers and locations: - AED 2100: near the north...- AED 1900: ... Let's check the options: (A) AED in 1900 attachment - let's check the map. The AED 1900 is on the existing route, near the east, not close to West Gate. (B)...(C)...(D)... Now, West Gate is at the bottom left. Wait, the Innis Arden Way runs along the bottom, from West Gate (left) to the main campus. So the AEDs closer to West Gate would be those more west like 1600. Let's confirm: Looking at the map, the 1600 AED is in the lower part of the Existing route, near the Innis Arden Way, which is adjacent to West Gate. The 1600 connection is to the main campus, which is north of West Gate, so 1600 is closer to West Gate than 1900, 2000, 5000, or 2100. So the answer should be (B) AED in 1600 attachment.
</Think>
<Answer> Step 1: Locate the West Gate... Step 2: Evaluate each AED's Distance to the West Gate... Thus, the AED in the 1600 attachment (Option B) is closest to the West Gate. Answer: (B) </Answer>

![](images/3d6b5cfe6b904355fa0ec481fb91f5c93ffda15781b6973a4130c1f3697b3d25.webp)

The robot needs to pick up the bottle of chips and place it on the top shelf. Please select the color of the most likely trajectory of the robot gripper to successfully complete the task.
Choices: A. Red, B. Blue, C. Green, D. Yellow.

![](images/f7ab3b096e1cfc8631788e47f7197904dacc46ed5f0e92de5f9712c882098bb7.webp)

<Think> Got it, let's see. The task is: right!
Wait the trajectory: the gripper first
first you have to go down to the object on the table. Wait
the correct trajectory:
blue line is from the gripper going to the top shelf, but that would skip picking? No,
the robot's path is left of the end of the
trajectory should be the top shelf. Oh right? So
we need to so eliminate red and green first.
Now between blue and yellow. Wait to pick up the
object on the table, you have to , right!
Blue line , not So which line does that?
Oh! Wait with the top shelf to the top shelf. Oh
Oh! Wait the top shelf blue bottle, the
table chips bottle. So the path is; gripper → chips on table → top shelf. Yellow... Blue:
gripper straight to top shelf. Oh right? Another angle: the shortest path? , then move to the
middle path. You will start out from the gripper → table → shelf. So yellow line: yes, it goes down to the table, then up to the top shelf.
So yellow is the correct path, so D <Think>
<Answer> D <Answer>

![](images/3a87cde3d621e797e131dfd5d8778d1cded8ba17273917956092aa887394782a.webp)

Which colored point should a person touch first when trying to remove the umbrella from the backpack? Consider the ways in which the umbrella is attached to the backpack.  
Choices: A. Green, B. Orange, C. Light pink, D. Yellow.

![](images/34f16e9a43023ee4e15bc0861399590c72a6e08f12dda8462c1236fd4989cf6c.webp)

<Think> Got it, let's look at the image. The yellow point? Wait no, the umbrella's strap is attached to the backpack with a buckle? So, to remove the umbrella first, wait: the container is on ... green, yellow ? No, the question is Oh right, the clip (yellow) is the fastener ? Wait: the umbrella's strap is connected via (yellow mark on it). So to remove the umbrella, you need to ? Let's think again; the spring and light will be seen as if you want to see the first step is to release that buckle? Wait, no, maybe green? No, the yellow is on the clip. So you need to touch the yellow point! Wait, maybe I got it wrong. The umbrella is hanging. No, light pink is on the spring. Let's see: the umbrella's handle is at the bottom, the strap goes up, through the clip (yellow mark) which is attached to the backpack's strap (green mark). So the clip is the fastener, so to open that the spring is open to open that clip, which is the yellow point. So the answer is D.
</Think> Answer> D/Answer>

HY-Embodied-0.5 MoE-A32B

Question

![](images/c2f1a4f0b484f22707d2e76d4d8abc273665ff941c8ce605550756cd7b9c9b26.webp)

Based on these four images (image 1, 2, 3, and 4) showing the toy train from different viewpoints (front, left, back, and right), with each camera aligned with room walls and partially capturing the surroundings: If I am standing at the same spot and facing the same direction as shown in image 3, what is behind me?
A. Window B. Black table C. Printed glass door D. Wall

![](images/5a0fbd39354b5e04042fba8741342073054f84d36bb1cc86e8216895a496ff36.webp)

Image 1: printed glass with cherry blossom pattern (option C). Image 2: kitchen with window (option A). Image 3: plain white wall. Image 4: plain black wall. Image 5: plain white wall. Image 6: the back view, camera is behind the object, facing towards it. If I'm facing the same direction as image 3's camera, what's behind me? That's the opposite direction, which is image 1's direction, Wait, the background in a photo is what's behind the object, next to the front of the bus. That's the right hand, when I'm saying "the printed glass door? Wait the glass door is behind the bus (in the background). Image 3: then I'm saying, where the back is behind the bus. The camera for image 3 is covering towards the back of the bus, and the plain wall is the background behind the bus. Let me think again. Oh! If image 3 is the back view, the front of the bus is pointing toward the front of the bus. That's the opposite side. That's white wall. So the camera is on the opposite side — in front of the bus. Then if I'm facing the same direction as this camera (towards the back of the bus), behind me is the direction the camera came from, which is in front of the bus. And what's behind the bus is pointing toward the front of the bus. What's wait let's confirm: image 2 background is the kitchen window (left side), image 4 is the right side. So yes, behind me when facing image 3's direction is the printed glass door, option C.../<Think>./<Answer> C</Answer>

1, 2, 3, 4 are four polyhedral parts, which of the four polyhedral parts of A, B, C, D can not be combined into a cuboid with any one in 1, 2, 3, 4?

General Reasoning

<Think> Got it, let's try to figure this out. To make a cuboid, the gaps and excesses have to fit protrusions on the sides of the corner. The same squares pails on top? Oh that's exactly the complement of part 3? Part 3 has two square blocks on top, so together they make a solid line with a double diagonal line. One of these protrusions of parts 1-4? Part 1: two protrusions on the sides. Part 2: one protrusion in the middle. Part 3: two protrusions on the corners. Part 4: one protrusion in the upper right side. Now options: B: two equal holes, matches 3: A: one step → matches 1? Wait no... Oh my god I mess from the center. Two different-depth recesses, not one? So A's deformation matches part 4's protrusions (one on the side and one on the corner). A pairs with 4: two separate pairs with 5: two different proximings. Part 1's two side protrusions. C pairs with 1: What's let! Di: Another angle; D's deformation is given by the same side. For example, a pair of 4 with a tiny edge protrusion? No, part 2 has a big middle protrusion, not a tiny edge-notch? Oh right! That's the point! D's deformation is tiny of the same side. The same side does not require protrusion. D can't pair with any of them. So then an answer is D.<Think>/Answer> D=Answer/

![](images/e0d924cc9124642512d173fd2bcbf06aca28b76177e119745463ed37f78c563e.webp)

Can we tell if it is raining or about to rain based on the image?

![](images/175bae37430d560fef9db40b264f7cd6b430fee399c2bf07eecb40abecf9bc74.webp)

<Think> Got it, let's look at the image: First, the ground is wet, right! And there's a person holding an open umbrella, and that there's a wet, damp, so that suggests it's currently raining, or at least already wet, and the umbrella is up, so yes. There is no clear rain; but there is a wet (paddles, dark wet-looking pavement), the person is holding an open umbrella, which people do not have a clear rain; and there is always rainy to be raining (or has just rained, but the open umbrella and wet ground indicate active or recent rainfall). There is no clear rain; but there is a wet, the umbrella is open, so probably raining now. Let's make that clear: Yes, we can tell. There are two other things: "It's going to see that the person is holding an open umbrella, which is typically used when it is raining or to shield from them." Then there is a new condition: currently raining, or has not finished raining, but the open umbrella strongly suggests rain at the time of the others.
<Answers> Yes, we can tell:
1. The sidewalk is visibly wet, with damp, dark-looking pavement indicating recent/ongoing or bad conditions.
2. The person is holding an open umbrella, which is used to shield from rain, strongly suggesting it is currently raining, or has just been raining.
</Answers>

Fig. 10: Illustration of Chain-of-Thought Process. Our HY-Embodied series demonstrates exceptional long-chain reasoning capabilities when tackling complex visual and embodied challenges. Regarding the specific thought process, rather than simply guessing outcomes, the models systematically analyze spatial relationships and affordances step-by-step, exhibiting advanced self-reflection and error-correction mechanisms within the thinking phase.

Illustration of CoT. Empowered by our efficient, scientifically designed, multi-stage embodied post-training pipeline, our models exhibit exceptional long-chain reasoning capabilities. As illustrated in Fig. 10, we showcase the profound ability of both the HY-Embodied-0.5 MoT-2B and A32B variants to resolve complex visual and embodied challenges through a robust Chain-of-Thought (CoT) process. Across Embodied Reasoning tasks, the models do not simply guess the final action; instead, they systematically analyze spatial relationships and affordances step-by-step—such as evaluating the correctness of different robot trajectories for manipulating objects or determining the precise interaction points for unbuckling a backpack. Notably, the <think> process reveals advanced self-reflection and correction (e.g., explicitly pausing to reconsider structural details with phrases like "Wait, no..."). Furthermore, in Spatial and General Reasoning scenarios, the CoT mechanism enables the models to perform complex perspective-taking (inferring unseen environments from multi-view images), sequential navigation planning from video frames, and intricate 3D geometric deduction (matching polyhedral parts). These results demonstrate that our models engage in a transparent, logical, and highly reliable cognitive process when faced with complex, multi-step problems.

![](images/9761700685c18845e696fbbda9ab150b5aa469e0adfd40136b206abbccba4df6.webp)  
(a) Training Curve

![](images/84a28bbf01186889233be88c337bd75b971e251395ee6f3b17c3666e79e19015.webp)

![](images/126b0c201b7cbdca6f1ae32fdc8e945d6f3996dd10714c1784d5767bf6e797a7.webp)  
(b) Inference Efficiency

![](images/813678893e4c3330bb7852f7131ee30bdd88ce67cab637ab90d3ece7cf544fc2.webp)

Fig. 11: MoT architecture enables faster convergence than the standard transformers (left), while delivering comparable inference speed (right). (a) presents the training loss curves, and (b) details the inference efficiency by comparing the total inference time, theoretical total FLOPs, prefill time, and decode time across different models.  
![](images/8fc888b855c02692b497fc5cef919a8f70d5a7e2078d3866449de9afcf495c90.webp)  
Fig. 12: Attention Visualizations for Visual Latent Tokens. Visual attention accurately localizes salient objects and key spatial regions, while language attention concurrently focuses on the corresponding core semantic entities, states, and action instructions.

Efficiency for HY-Embodied-0.5 MoT. The proposed Mixture-of-Tokens (MoT) architecture demonstrates highly desirable characteristics, achieving faster convergence and lower final loss during training, while introducing almost no additional overhead during inference. To ensure a fair comparison, both models are trained using identical training data, initialization methods, and hyperparameters. For the inference evaluation, we simulate practical real-world settings by fixing the input image tokens at 576 and the generated output tokens at 100. As illustrated in Figure 11, we present the training loss curves with and without the MoT structure, alongside the actual total inference time and theoretical FLOPs. The training curves clearly show the efficiency of MoT, and during inference, the MoT architecture yields results closely approaching the Dense-2B baseline. Furthermore, we provide a detailed time breakdown for the prefill and decode stages. Because the decoding process dominates the total inference time in practical scenarios, the overall additional time overhead introduced by the MoT structure is negligible.

Attention Visualizations for Visual Latent Tokens. Visual latent tokens act as a connection between the visual full attention and the language causal attention. To demonstrate this, we provide the visualization for the attention map to visual tokens and the attention to text tokens in Fig. 12. We can observe from the figure that the visual attention maps precisely localize salient objects, highly specific object parts (such as the right end of the potato chip can or the handles of the drawers), and key spatial regions relevant to the scene context. Concurrently, the language attention weights are strongly concentrated on core semantic entities, state descriptions (e.g., "closed"), spatial relationships (e.g., "positioned against", "next to"), and action-oriented instructions (e.g., "grab"). This demonstrates that the visual latent tokens effectively bridge the modality gap by extracting fine-grained, semantically meaningful visual features and aligning them explicitly with the corresponding linguistic concepts. Consequently, our model exhibits a strong capacity to ground complex visual observations and embodied affordances into natural language, validating the effectiveness of our latent token design for cross-modal understanding and reasoning.

![](images/e99305d8622d9d1c1b8d1f357c5f0097ff4e69c4f62d22c2b261f91385b0aeb9.webp)

![](images/ebd8e82a13b59158cd5168bbc888d72f0562cb24800e38ec1864a35455965180.webp)  
(a)

![](images/7343d28a514bece118b17cafed6a1890ef95daa87a9a61b9ef773498ed297817.webp)

![](images/edde9739b48c11f5347663f7c3f771ae1946dc903a4cec38e8faedf47383cd23.webp)  
(b)  
Fig. 13: Robot Experimental Setup and Success Rates for the Evaluated Tasks. (a) Real-world setup of three representative tasks. Our platform employs a dual-arm Xtrainer equipped with head-mounted and wrist-mounted cameras. The benchmark includes: (1) Precision Plug-in Packing, (2) Tableware Stacking, and (3) Mug Hanging. Success rates are evaluated over 20 trials per task. (b) Object poses are randomly initialized at the start of each trial. We conduct 20 real-robot trials per task per model. The success rates (%) are summarized above.

## 6 Robot Control Results

Building upon the MoT architecture of HY-Embodied-0.5-MoT-2B base model, we extend the Action Expert module following the structural design of $\pi0/\pi0.5$, resulting in the Vision-Language-Action (VLA) model for robot control experiments in real-world scenarios.

To better unlock the potential of the VLA on real-robot tasks, we first fine-tune the network using 5K hours of UMI data. Since all training data in this stage originates from UMI, the network has not been exposed to any specific robot embodiment during this process. We use a per-GPU batch size of 32 across 32 GPUs, for a total of 200K iterations.

We then perform supervised fine-tuning (SFT) with real-robot data on the following three tasks and conduct deployment evaluations. Depending on the difficulty of each task, varying amounts of demonstration data are collected, ranging from 300 to 700 episodes. As baselines, $\pi0$ and $\pi0.5$ undergo SFT under identical conditions using the same real-robot data, with both the data volume and training iterations.

The robot experimental setup and results are shown in Figure 13. As illustrated, our HY-Embodied-0.5 VLA model demonstrates robust and highly competitive performance across all three evaluated real-world tasks compared to the $\pi 0$ and $\pi 0.5$ baselines. For the Precision Plug-in Packing task, HY-Embodied-0.5 achieves a success rate of $85\%$, matching the perfor mance of $\pi0.5$ and surpassing $\pi0$ (80%). In the Tableware Stacking task, our model attains an 80% success rate, which is a substantial improvement over the 60% achieved by $\pi0$ and remains competitive with the 85% success rate of $\pi0.5$. Most notably, in the Mug Hanging task—which appears to be the most challenging given the baseline performances—HY-Embodied-0.5 demonstrates superior control capabilities, achieving a success rate of 75%. This represents a significant margin of improvement over both $\pi0$ (45%) and $\pi0.5$ (50%). These compelling results suggest that the initial fine-tuning on the extensive 5K-hour UMI dataset, combined with the underlying MoT architecture, successfully equips the model with rich, generalizable representations that effectively transfer to complex, embodiment-specific manipulation tasks following supervised fine-tuning.

## 7 Conclusion

In this report, we propose HY-Embodied-0.5, a strong foundation vision-language model designed for real-world embodied tasks. HY-Embodied-0.5 represents a vital step forward in bridging the divide between general VLMs and the dynamic demands of real-world agents. By pioneering a modality-adaptive Mixture-of-Transformers (MoT) architecture alongside visual latent tokens, the model achieves the fine-grained spatial and visual perception required for physical grounding. Furthermore, its embodied post-training pipeline successfully compresses deep, complex reasoning capabilities into a highly efficient 2B parameter variant tailored for edge deployment. Ultimately, the suite's state-of-the-art performance across 22 demanding benchmarks and its robust execution in real-world robotic manipulation tasks demonstrate that HY-Embodied-0.5 effectively translates expansive digital intelligence into tangible, physical-world competence. We aim to further explore and bridge the gap between language and action models, ultimately training a real-world brain that is more conducive to complex real-world applications.

## References

R. Agarwal, N. Vieillard, Y. Zhou, P. Stanczyk, S. Ramos, M. Geist, and O. Bachem. On-policy distillation of language models: Learning from self-generated mistakes. In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=51KXXia00R.

Anthropic. Claude 4 system card: Claude opus 4 and claude sonnet 4. Technical report, Anthropic, May 2025. URL https://www.anthropic.com.

J. Bai, S. Bai, S. Yang, et al. Qwen-vl: A frontier large vision-language model with versatile abilities. arXiv preprint arXiv:2308.12966, 2023.

S. Bai, Y. Cai, R. Chen, K. Chen, X. Chen, Z. Cheng, L. Deng, W. Ding, C. Gao, C. Ge, W. Ge, Z. Guo, Q. Huang, J. Huang, F. Huang, B. Hui, S. Jiang, Z. Li, M. Li, M. Li, K. Li, Z. Lin, J. Lin, X. Liu, J. Liu, C. Liu, Y. Liu, D. Liu, S. Liu, D. Lu, R. Luo, C. Lv, R. Men, L. Meng, X. Ren, X. Ren, S. Song, Y. Sun, J. Tang, J. Tu, J. Wan, P. Wang, P. Wang, Q. Wang, Y. Wang, T. Xie, Y. Xu, H. Xu, J. Xu, Z. Yang, M. Yang, J. Yang, A. Yang, B. Yu, F. Zhang, H. Zhang, X. Zhang, B. Zheng, H. Zhong, J. Zhou, F. Zhou, J. Zhou, Y. Zhu, and K. Zhu. Qwen3-vl technical report. arXiv preprint arXiv:2511.21631, 2025.

G. Baruch, Z. Chen, A. Dehghan, T. Dimry, Y. Feigin, P. Fu, T. Gebauer, B. Joffe, D. Kurz, A. Schwartz, et al. Arkitscenes: A diverse real-world dataset for 3d indoor scene understanding using mobile rgb-d data. arXiv preprint arXiv:2111.08897, 2021.

L. Beyer, A. Steiner, A. S. Pinto, A. Kolesnikov, X. Wang, D. Salz, M. Neumann, I. Alabdulmohsin, M. Tschannen, E. Bugliarello, et al. Paligemma: A versatile 3b vlm for transfer. arXiv preprint arXiv:2407.07726, 2024.

Q. Bu, J. Cai, L. Chen, X. Cui, Y. Ding, S. Feng, X. He, X. Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. In 2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS). IEEE, 2025.

Bytedance Seed. Seed2.0 model card: Towards intelligence frontier for real-world complexity. Technical report, Bytedance, 2025. URL https://lf3-static.bytednsdoc.com/obj/eden-cn/lapzild-tss/ljhwZthlaukjlkulzlp/seed2/0214/Seed2.0%20Model%20Card.pdf/. Technical Report.

N. Carion, L. Gustafson, Y.-T. Hu, S. Debnath, R. Hu, D. Suris, C. Ryali, K. V. Alwala, H. Khedr, A. Huang, J. Lei, T. Ma, B. Guo, A. Kalla, M. Marks, J. Greer, M. Wang, P. Sun, R. Rädle, T. Afouras, E. Mavroudi, K. Xu, T.-H. Wu, Y. Zhou, L. Momeni, R. Hazra, S. Ding, S. Vaze, F. Porcher, F. Li, S. Li, A. Kamath, H. K. Cheng, P. Dollár, N. Ravi, K. Saenko, P. Zhang, and C. Feichtenhofer. Sam 3: Segment anything with concepts, 2025. URL https://arxiv.org/abs/2511.16719.

K. Chen, S. Xie, Z. Ma, P. R. Sanketi, and K. Goldberg. Robo2vlm: Visual question answering from large-scale in-the-wild robot manipulation datasets. arXiv preprint arXiv:2505.15517, 2025.

A. Dai, A. X. Chang, M. Savva, M. Halber, T. Funkhouser, and M. Nießner. Scannet: Richly-annotated 3d reconstructions of indoor scenes. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 5828–5839, 2017.

T. Darcet, M. Oquab, J. Mairal, and P. Bojanowski. Vision transformers need registers. arXiv preprint arXiv:2309.16588, 2023.

DeepSeek-AI, A. Liu, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024. URL https://arxiv.org/abs/2412.19437.

DeepSeek-AI, D. Guo, D. Yang, H. Zhang, J. Song, P. Wang, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. Nature, 645:633–638, 2025. https://doi.org/10.1038/s41586-025-09422-z.

M. Dehghani, B. Mustafa, J. Djolonga, J. Heek, M. Minderer, M. Caron, A. Steiner, J. Puigcerver, R. Geirhos, I. Alabdulmohsin, A. Oliver, P. Padlewski, A. Gritsenko, M. Lučić, and N. Houlsby. Patch n' pack: Navit, a vision transformer for any aspect ratio and resolution. arXiv, 2023. https://doi.org/10.48550/arxiv.2307.06304.

M. Deitke, C. Clark, S. Lee, R. Tripathi, Y. Yang, J. S. Park, M. Salehi, N. Muennighoff, K. Lo, L. Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art vision-language models. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 91–104, 2025.

A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv, 2020. https://doi.org/10.48550/arxiv.2010.11929.

M. Du, B. Wu, Z. Li, X.-J. Huang, and Z. Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. In Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), pages 346–355, 2024.

X. Fu, Y. Hu, B. Li, Y. Feng, H. Wang, X. Lin, D. Roth, N. A. Smith, W.-C. Ma, and R. Krishna. Blink: Multimodal large language models can see but not perceive. In European Conference on Computer Vision, pages 148–166. Springer, 2024.

Google. A new era of intelligence with gemini 3, 2025. URL https://blog.google/products-and-platforms/products/gemini/gemini-3.

T. Guan, F. Liu, X. Wu, R. Xian, Z. Li, X. Liu, X. Wang, L. Chen, F. Huang, Y. Yacoob, et al. Hallusionbench: an advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 14375–14385, 2024.

X. Hao, Y. Tang, L. Zhang, Y. Ma, Y. Diao, Z. Jia, W. Ding, H. Ye, and L. Chen. Roboafford++: A generative ai-enhanced dataset for multimodal affordance learning in robotic manipulation and navigation. arXiv preprint arXiv:2511.12436, 2025.

Hunyuan Vision Team, P. Lyu, X. Wan, G. Li, S. Peng, W. Wang, L. Wu, H. Shen, Y. Zhou, C. Tang, et al. Hunyuanocr technical report. arXiv preprint arXiv:2511.19575, 2025.

Y. Ji, H. Tan, J. Shi, X. Hao, Y. Zhang, H. Zhang, P. Wang, M. Zhao, Y. Mu, P. An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 1724–1734, 2025.

N. Karaev, Y. Makarov, J. Wang, N. Neverova, A. Vedaldi, and C. Rupprecht. Cotracker3: Simpler and better point tracking by pseudo-labelling real videos. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 6013–6022, 2025.

A. Khazatsky, K. Pertsch, S. Nair, A. Balakrishna, S. Dasari, S. Karamcheti, S. Nasiriany, M. K. Srirama, L. Y. Chen, K. Ellis, et al. Droid: A large-scale in-the-wild robot manipulation dataset. arXiv preprint arXiv:2403.12945, 2024.

Kimi Team. Kimi k2.5: Visual agentic intelligence, 2026. URL https://arxiv.org/abs/2602.02276.

A. Kirillov, E. Mintun, N. Ravi, H. Mao, C. Rolland, L. Gustafson, T. Xiao, S. Whitehead, A. C. Berg, W.-Y. Lo, et al. Segment anything. In Proceedings of the IEEE/CVF international conference on computer vision, pages 4015–4026, 2023.

A. Kuznetsova, H. Rom, N. Alldrin, J. Uijlings, I. Krasin, J. Pont-Tuset, S. Kamali, S. Popov, M. Malloci, A. Kolesnikov, et al. The open images dataset v4: Unified image classification, object detection, and visual relationship detection at scale. International journal of computer vision, 128(7):1956–1981, 2020.

J. Lee, J. Duan, H. Fang, Y. Deng, S. Liu, B. Li, B. Fang, J. Zhang, Y. R. Wang, S. Lee, et al. Molmoact: Action reasoning models that can reason in space. arXiv preprint arXiv:2508.07917, 2025.

D. Li, H. Li, Z. Wang, Y. Yan, H. Zhang, S. Chen, G. Hou, S. Jiang, W. Zhang, Y. Shen, et al. Viewspatial-bench: Evaluating multi-perspective spatial localization in vision-language models. arXiv preprint arXiv:2505.21500, 2025.

H. Li, Z. Wang, Z.-h. Ding, S. Yang, Y. Chen, Y. Tian, X. Hu, T. Wang, D. Lin, F. Zhao, et al. Robointer: A holistic intermediate representation suite towards robotic manipulation. arXiv preprint arXiv:2602.09973, 2026.

W. Liang, L. Yu, L. Luo, S. Iyer, N. Dong, C. Zhou, G. Ghosh, M. Lewis, W.-t. Yih, L. Zettlemoyer, and X. V. Lin. Mixture-of-transformers: A sparse and scalable architecture for multi-modal foundation models. Transactions on Machine Learning Research (2025), ISSN: 2835-8856, 2024. https://doi.org/10.48550/arxiv.2411.04996.

H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. In Proceedings of the Neural Information Processing Systems (NeurIPS), 2023.

Y. Liu, Z. Li, M. Huang, B. Yang, W. Yu, C. Li, X.-C. Yin, C.-L. Liu, L. Jin, and X. Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. Science China Information Sciences, 67(12):220102, 2024.

C. Lu, C. Lu, R. T. Lange, J. N. Foerster, J. Clune, and D. Ha. The ai scientist: Towards fully automated open-ended scientific discovery. arXiv preprint arXiv:2408.06292, 2024. URL https://arxiv.org/abs/2408.06292.

Y. Lu, Y. Fan, B. Deng, F. Liu, Y. Li, and S. Wang. Vl-grasp: a 6-dof interactive grasp policy for language-oriented objects in cluttered indoor scenes. In 2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), pages 976–983. IEEE, 2023.

Y. Luo, C.-K. Fan, M. Dong, J. Shi, M. Zhao, B.-W. Zhang, C. Chi, J. Liu, G. Dai, R. Zhang, et al. Robobench: A comprehensive evaluation benchmark for multimodal large language models as embodied brain. arXiv preprint arXiv:2510.17801, 2025.

W. Ma, H. Chen, G. Zhang, Y.-C. Chou, J. Chen, C. de Melo, and A. Yuille. 3dsrbench: A comprehensive 3d spatial reasoning benchmark. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 6924–6934, 2025.

M. Mathew, D. Karatzas, and C. Jawahar. Docvqa: A dataset for vqa on document images. In Proceedings of the IEEE/CVF winter conference on applications of computer vision, pages 2200–2209, 2021.

OpenAI. Gpt-5 technical report. Technical report, OpenAI, August 2025. URL https://openai.com.

A. O'Neill, A. Rehman, A. Maddukuri, A. Gupta, A. Padalkar, A. Lee, A. Pooley, A. Gupta, A. Mandlekar, A. Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration 0. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 6892–6903. IEEE, 2024.

J. S. Park, J. C. O'Brien, C. J. Cai, M. R. Morris, P. Liang, and M. S. Bernstein. Generative agents: Interactive simulacra of human behavior. In Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology, pages 1–22. ACM, 2023.

J. Pfau, W. Merrill, and S. R. Bowman. Let's think dot by dot: Hidden computation in transformer language models. arXiv preprint arXiv:2404.15758, 2024. URL https://arxiv.org/abs/2404.15758.

L. Qiu, Y. Chen, Y. Ge, Y. Ge, Y. Shan, and X. Liu. Egoplan-bench2: A benchmark for multimodal large language model planning in real-world scenarios. arXiv preprint arXiv:2412.04447, 2024.

Qwen Team. Qwen3.5: Towards native multimodal agents, February 2026. URL https://qwen.ai/blog?id=qwen3.5.

A. Ray, J. Duan, R. Tan, D. Bashkirova, R. Hendrix, K. Ehsani, A. Kembhavi, B. A. Plummer, R. Krishna, K.-H. Zeng, et al. Sat: Spatial aptitude training for multimodal language models. arXiv preprint arXiv:2412.07755, 3, 2024.

J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017.

P. Sermanet, T. Ding, J. Zhao, F. Xia, D. Dwibedi, K. Gopalakrishnan, C. Chan, G. Dulac-Arnold, S. Maddineni, N. J. Joshi, et al. Robovqa: Multimodal long-horizon reasoning for robotics. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 645–652. IEEE, 2024.

S. Shao, Z. Li, T. Zhang, C. Peng, G. Yu, X. Zhang, J. Li, and J. Sun. Objects365: A large-scale, high-quality dataset for object detection. In Proceedings of the IEEE/CVF international conference on computer vision, pages 8430–8439, 2019.

Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, X. Bi, H. Zhang, M. Zhang, Y. Li, Y. Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv, 2017. https://doi.org/10.48550/arxiv.1701.06538.

A. Singh, V. Natarajan, M. Shah, Y. Jiang, X. Chen, D. Batra, D. Parikh, and M. Rohrbach. Towards vqa models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 8317–8326, 2019.

C. H. Song, V. Blukis, J. Tremblay, S. Tyree, Y. Su, and S. Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 15768–15780, 2025.

H. Tan, E. Zhou, Z. Li, Y. Xu, Y. Ji, X. Chen, C. Chi, P. Wang, H. Jia, Y. Ao, et al. Robobrain 2.5: Depth in sight, time in mind. arXiv preprint arXiv:2601.14352, 2026.

G. R. Team, S. Abeyruwan, J. Ainslie, J.-B. Alayrac, M. G. Arenas, T. Armstrong, A. Balakrishna, R. Baruch, M. Bauza, M. Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. arXiv preprint arXiv:2503.20020, 2025.

Tencent Hunyuan Team. Hunyuan-1.8b, 2025. URL https://github.com/Tencent-Hunyuan/Hunyuan-1.8B.

Thinking Machines Lab. On-policy distillation. https://thinkingmachines.ai/blog/on-policy-distillation/, Oct 2025.

S. Tong, E. Brown, P. Wu, S. Woo, M. Middepogu, S. C. Akula, J. Yang, S. Yang, A. Iyer, X. Pan, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. Advances in Neural Information Processing Systems, 37:87310–87356, 2024.

M. Tschannen, A. Gritsenko, X. Wang, M. F. Naeem, I. Alabdulmohsin, N. Parthasarathy, T. Evans, L. Beyer, Y. Xia, B. Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. arXiv preprint arXiv:2502.14786, 2025.

W. Wang, R. Tan, P. Zhu, J. Yang, Z. Yang, L. Wang, A. Kolobov, J. Gao, and B. Gong. Site: towards spatial intelligence thorough evaluation. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 9058–9069, 2025.

Z. Wang, M. Xia, L. He, H. Chen, Y. Liu, R. Zhu, K. Liang, X. Wu, H. Liu, S. Malladi, et al. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. Advances in Neural Information Processing Systems, 37:113569–113697, 2024.

J. Wei, X. Wang, D. Schuurmans, M. Bosma, F. Xia, E. Chi, Q. V. Le, D. Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022.

K. Wu, C. Hou, J. Liu, Z. Che, X. Ju, Z. Yang, M. Li, Y. Zhao, Z. Xu, G. Yang, et al. Robomind: Benchmark on multi-embodiment intelligence normative data for robot manipulation. arXiv preprint arXiv:2412.13877, 2024a.

S. Wu, X. Liu, S. Xie, P. Wang, X. Li, B. Yang, Z. Li, K. Zhu, H. Wu, Y. Liu, et al. Robocoin: An open-sourced bimanual robotic data collection for integrated manipulation. arXiv preprint arXiv:2511.17441, 2025.

Z. Wu, C. Han, Z. Ding, Z. Weng, Z. Liu, S. Yao, T. Yu, and L. Kong. OS-Copilot: Towards generalist computer agents with self-improvement. arXiv preprint arXiv:2402.07456, 2024b.

xAi. Realworldqa: A benchmark for real-world understanding., 2024. URL https://huggingface.co/datasets/xai-org/RealworldQA.

Xiaomi Embodied Intelligence Team. Mimo-embodied: X-embodied foundation model technical report, 2025. URL https://arxiv.org/abs/2511.16518.

T. Xie, D. Zhang, J. Chen, X. Li, S. Zhao, R. Cao, T. J. Hua, Z. Cheng, D. Shin, F. Lei, Y. Liu, Y. Xu, S. Zhou, S. Savarese, C. Xiong, V. Zhong, and T. Yu. OSWorld: Benchmarking multimodal agents for open-ended tasks in real computer environments. In Advances in Neural Information Processing Systems, volume 37, 2024.

J. Yang, C. E. Jimenez, A. Wettig, K. Lieret, S. Yao, K. Narasimhan, and O. Press. SWE-agent: Agent-computer interfaces enable automated software engineering. In Advances in Neural Information Processing Systems, volume 37, 2024a.

J. Yang, S. Yang, A. W. Gupta, R. Han, L. Fei-Fei, and S. Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 10632–10643, 2025a.

L. Yang, B. Kang, Z. Huang, Z. Zhao, X. Xu, J. Feng, and H. Zhao. Depth anything v2. Advances in Neural Information Processing Systems, 37:21875–21911, 2024b.

S. Yang, R. Xu, Y. Xie, S. Yang, M. Li, J. Lin, C. Zhu, X. Chen, H. Duan, X. Yue, et al. Mmsibench: A benchmark for multi-image spatial intelligence. arXiv preprint arXiv:2505.23764, 2025b.

S. Yao, J. Zhao, D. Yu, N. Du, I. Shafran, K. R. Narasimhan, and Y. Cao. ReAct: Synergizing reasoning and acting in language models. In The Eleventh International Conference on Learning Representations, 2023.

C.-H. Yeh, C. Wang, S. Tong, T.-Y. Cheng, R. Wang, T. Chu, Y. Zhai, Y. Chen, S. Gao, and Y. Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 40, pages 12000–12008, 2026.

C. Yeshwanth, Y.-C. Liu, M. Nießner, and A. Dai. Scannet++: A high-fidelity dataset of 3d indoor scenes. In Proceedings of the IEEE/CVF International Conference on Computer Vision, pages 12–22, 2023.

B. Yin, Q. Wang, P. Zhang, J. Zhang, K. Wang, Z. Wang, J. Zhang, K. Chandrasegaran, H. Liu, R. Krishna, et al. Spatial mental modeling from limited views. In Structural Priors for Vision Workshop at ICCV'25, 2025.

L. Yu, P. Poirson, S. Yang, A. C. Berg, and T. L. Berg. Modeling context in referring expressions. In European conference on computer vision, pages 69–85. Springer, 2016.

S. Yu, Y. Chen, H. Ju, L. Jia, F. Zhang, S. Huang, Y. Wu, R. Cui, B. Ran, Z. Zhang, et al. How far are vlms from visual spatial intelligence? a benchmark-driven perspective. arXiv preprint arXiv:2509.18905, 2025.

W. Yuan, J. Duan, V. Blukis, W. Pumacay, R. Krishna, A. Murali, A. Mousavian, and D. Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. arXiv preprint arXiv:2406.10721, 2024.

Y. Yuan, H. Cui, Y. Chen, Z. Dong, F. Ni, L. Kou, J. Liu, P. Li, Y. Zheng, and J. Hao. From seeing to doing: Bridging reasoning and decision for robotic manipulation. arXiv preprint arXiv:2505.08548, 2025.

E. Zelikman, G. Harik, Y. Shao, V. Jayasiri, N. Haber, and N. D. Goodman. Quietstar: Language models can teach themselves to think before speaking. arXiv preprint arXiv:2403.09629, 2024. URL https://arxiv.org/abs/2403.09629.

E. Zhou, J. An, C. Chi, Y. Han, S. Rong, C. Zhang, P. Wang, Z. Wang, T. Huang, L. Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. arXiv preprint arXiv:2506.04308, 2025.

## A Contributors

\- Project Sponsors: Zhengyou Zhang, Linus, Shunyu Yao

\- Project Supervisor: Han Hu

• Project Leader: Yongming Rao

\- Core Contributors: Xumin Yu, Zuyan Liu, Ziyi Wang, He Zhang

\- Contributors: Fangfu Liu, Yani Zhang, Ruowen Zhao, Oran Wang, Yves Liang, Haitao Lin, Minghui Wang, Yubo Dong, Kevin Cheng, Bolin Ni, Rui Huang

## B Visualizations

Trajectory Prediction under End-Effector Control.

![](images/a6f5dc1efab84a29017f72aa99b6e169e9547037f1bcb7236e1fd3d5b064f52e.webp)  
Fig.B1: Example of end-effector trajectory prediction.

Trajectory Prediction under Joint Control.

![](images/a27b46a64b80fa4a5b666046a0fefd553ff695325c34e74bdd87f5606e3c20fc.webp)  
Fig.B2: Example of joint-control trajectory prediction.

2D Bounding Box Grounding.  
![](images/d7acc0138dba04109b044d48902cabc7df2093ad7f8266283ffd9baf461644f6.webp)  
Fig.B3: Examples of 2D bounding box grounding.

Point-Based Localization.  
![](images/33e9caeca63c108784fb07a5cd83e3f5dc70de9c5ed8691b2f8531336ec313ed.webp)  
Fig.B4: Examples of point-based localization.

Metric Reasoning: Distance Estimation.

![](images/2b7867063d0cbdc2728d8944abdfa5bab78f47e51d59c617133cb15ff4e6e155.webp)  
Fig.B5: Example of distance estimation from multi-frame visual input.

Metric Reasoning: Area Estimation.

![](images/aff2b81295742a7a3299a1de5679409a40b571f8b58e758e1e006d3b055df7d6.webp)  
Fig.B6: Example of room-area estimation.

Multi-View Spatial Reasoning.  
![](images/a55ba9a3f3a66522616876fb417b997907782fec97995207f5ccc1a6c95dacd1.webp)  
Fig.B7: Example of multi-view spatial reasoning.

Orientation-Aware Spatial Reasoning.  
![](images/67c826a8ca7af237ecd4357fab7601e3307602c16f10d2d2f589ec3c82f2630f.webp)  
Fig.B8: Example of orientation-aware spatial reasoning.

Embodied Perception.  
![](images/c65178531a338c0e617f56aa4b54029fbaa9a82ce4ed2cf0582c8913ccc5d132.webp)  
Fig.B9: Examples of embodied perception.

![](images/cafa4235e33c81d425d38d00da40c2f9485bba19334d6e49097dfaf631296169.webp)  
Fig.B10: Example of affordance-aware localization.

Navigation-Oriented Localization.

![](images/7cf90b34226c92e8d47313ca68767c64a5340ce42ffbed16359e5dc48619a3ca.webp)  
Fig.B11: Example of navigation-oriented localization.

Task Planning Verification.

![](images/0c33a20d69fa6e45029b2474d8c9873c06309b19405ce95b4d84dff7c0cd6e71.webp)  
Fig. B12: Example of task planning verification.

Embodied Question Answering.  
![](images/ac5ec0a5e5d4422c1ce2289d09ce532705c1253c74ec6e62b55ea58439bd511e.webp)  
Fig.B13: Examples of embodied question answering.

![](images/563dd10a48e68be5a73c63c2152e40dd8898ca90b38fa91605f7551245f29733.webp)  
Fig.B14: Example of sorting-based reasoning task.

Counting-based Reasoning Task.

![](images/8ffedce4210722370feefd391dc3472aef53d332bd07adacb7efe668c1f033ea.webp)  
Fig.B15: Example of counting-based reasoning task.

![](images/96b3e350133488f6f2fe698ddbff8217b8534a36622e1702c68688f730ff4be8.webp)  
Fig. B16: Examples of general visual question answering tasks.
