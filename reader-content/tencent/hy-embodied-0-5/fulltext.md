---
id: tencent:hy-embodied-0-5
title: HY-Embodied-0.5: Embodied Foundation Models for Real-World Agents
source_url: https://arxiv.org/abs/2604.07430v1
source_sha256: 6039d1d553836f0483e7fdd037205700c2e1216426fd100a28ceddff0de4765a
arxiv_id: 2604.07430
arxiv_version: v1
arxiv_eprint_sha256: 0c10b4301817e2cdef8ba1c4556ff68ebbf6954d02984d0cd943e9cd0b81f8bc
arxiv_main_tex: main.tex
---
# HY-Embodied-0.5: Embodied Foundation Models for Real-World Agents

**Tencent Robotics X** ${\times}$ **HY Vision Team**

**Abstract**

We introduce HY-Embodied-0.5, a family of foundation models specifically designed for real-world embodied agents. To bridge the gap between general Vision-Language Models (VLMs) and the demands of embodied agents, our models are developed to enhance the core capabilities required by embodied intelligence: spatial and temporal visual perception, alongside advanced embodied reasoning for prediction, interaction, and planning. The HY-Embodied-0.5 suite comprises two primary variants: an efficient model with 2B activated parameters designed for edge deployment, and a powerful model with 32B activated parameters targeted for complex reasoning. To support the fine-grained visual perception essential for embodied tasks, we adopt a Mixture-of-Transformers (MoT) architecture to enable modality-specific computing. By incorporating latent tokens, this design effectively enhances the perceptual representation of the models. To improve reasoning capabilities, we introduce an iterative, self-evolving post-training paradigm. Furthermore, we employ on-policy distillation to transfer the advanced capabilities of the large model to the smaller variant, thereby maximizing the performance potential of the compact model. Extensive evaluations across 22 benchmarks, spanning visual perception, spatial reasoning, and embodied understanding, demonstrate the effectiveness of our approach. Our MoT-2B model outperforms similarly sized state-of-the-art models on 16 benchmarks, while the 32B variant achieves performance comparable to frontier models such as Gemini 3.0 Pro. In downstream robot control experiments, we leverage our robust VLM foundation to train an effective Vision-Language-Action (VLA) model, achieving compelling results in real-world physical evaluations. Code and models are open-sourced at <https://github.com/Tencent-Hunyuan/HY-Embodied>.

![](images/f9d30d4fc152fa099e21ea63d1dcad8bf4865edf3416c7a01b6310c93ad19467.webp)

Figure 1: **Performance of HY-Embodied-0.5 MoT-2B on spatial and embodied benchmarks as well as downstream robot control tasks.** HY-Embodied-0.5 pushes the frontier of embodied VLMs, while excelling in downstream real-world robot evaluations.

# 1 Introduction

Intelligent agents \[74, 43, 71, 69\] have emerged as a foundational paradigm for problem-solving \[35\] and workflow automation \[71, 66\], driven by revolutionary progress in large language models (LLMs) \[19, 42, 5, 14\]. These agents are playing an increasingly pivotal role in diverse applications, ranging from coding \[71\] and personal assistance \[66\] to scientific research \[35\]. Extending agents into physical environments naturally becomes a promising next frontier. While Vision-Language Models (VLMs) \[32, 6\] have achieved substantive progress in recent years, developing VLMs capable of seamlessly perceiving, reasoning, and acting within physical and embodied scenarios remains a significant challenge. To enable robust real-world agents, current VLMs require substantial advancements in two primary dimensions: **(1) Fine-Grained Visual Perception:** Precise, fine-grained visual perception is the fundamental prerequisite for understanding the physical world and making informed decisions for specific actions. However, existing VLMs still exhibit notable deficiencies in capturing the granular details required for physical grounding. **(2) Embodied Prediction, Interaction, and Planning:** Mainstream VLMs, predominantly trained on static, web-scale datasets, excel in general-purpose scenarios but remain inadequately optimized for embodied environments, lacking the action-oriented capabilities essential for dynamic prediction, interaction, and planning in the physical world.

In this report, we present HY-Embodied-0.5, a family of foundation models purpose-built for real-world agents. Driven by the goal of translating digital intelligence into the physical world, we build these models upon the VLM paradigm \[32\]. We believe that embodied VLMs uniquely bridge the gap between LLM agents and physical agents, enabling the vast open-world knowledge of large language and multimodal models to be fully leveraged for real-world tasks. The HY-Embodied-0.5 family instantiates two primary variants: a highly efficient multimodal Mixture-of-Transformers (MoT) \[40\] model (2B activated / 4B total parameters) optimized for real-time responsiveness and edge deployment, and a powerful Mixture-of-Experts (MoE) \[39\] model (32B activated / 407B total parameters) engineered to tackle complex visual perception and embodied reasoning tasks. By innovating across model architecture, data curation, and training strategies, we systematically enhance the models’ capabilities in both visual perception and embodied tasks. Our models achieve state-of-the-art performance across extensive perception and embodied benchmarks, with their practical effectiveness validated in downstream robotic control tasks.

To improve the visual perception and embodied understanding capabilities of the model, we propose several innovations to develop HY-Embodied-0.5. In terms of architecture, we introduce a lightweight yet powerful native-resolution Vision Transformer (ViT) \[2, 1, 62\] for visual encoding, a Mixture-of-Transformers architecture to enable modality-adaptive computation and improve the model’s visual modeling capacity, and incorporate visual latent tokens \[82, 44\] to better connect vision and language. For data, we build high-quality perception and embodied pre-training data of over 100M training samples, covering basic perception, spatial perception, embodied perception, and reasoning and planning. By constructing real robot data and high-quality reasoning data, we improve the model’s ability to solve real-world problems and complex tasks. Regarding training, we design an iterative, self-evolving post-training paradigm. We iteratively improve the thinking abilities of our model by using a small amount of cold start data, combined with iterative reinforcement learning \[53\] and rejection sampling supervised finetuning (SFT) \[15\]. Finally, through a large-to-small on-policy distillation \[4, 60\] approach to transfer knowledge from the large model to the small model, we significantly improve the performance of the edge variant of our model.

Evaluation plays a central role in driving the development of HY-Embodied-0.5. To comprehensively evaluate the model’s capabilities in visual perception and embodied tasks, we construct an evaluation suite comprising 22 public benchmarks, covering visual perception, spatial reasoning, and embodied understanding. Our HY-Embodied-0.5-MoT-2B achieves the best performance on 16 out of 22 benchmarks among compared generalist and specialist embodied VLMs of similar sizes. It achieves an average score of 58.0% across all 22 benchmarks, outperforming the generalist VLM Qwen3-VL-4B \[3\] and the specialist embodied VLM RoboBrain2.5-4B \[56\]—both of which have larger activated parameters—by 10.2% and 8.6%, respectively. Notably, our embodied model also achieves comparable performance to the widely used open-source model Qwen3.5 on general VLM understanding tasks, demonstrating that our model possesses both strong generalizability and powerful embodied task capabilities. Our most powerful HY-Embodied-0.5-MoE-A32B model achieves an average score of 67.0% across the 22 benchmarks, surpassing the frontier model Gemini 3.0 Pro (63.6%) \[19\]. These results strongly validate the effectiveness of our training strategy, data construction, and architectural design.

This report provides a comprehensive introduction to HY-Embodied-0.5. The rest of the report is structured as follows: Section 2 details the model architecture and the underlying design rationale. Section 3 presents the details of data construction, training recipes, and training strategies during the pre-training phase. Section 4 details the comprehensive post-training pipeline, covering data design principles and training strategies for both the SFT and RL stages, as well as the iterative post-training process and the specifics of large-to-small distillation. Section 5 presents comprehensive quantitative and qualitative results, validating the superior performance of HY-Embodied-0.5 across various visual perception and embodied tasks. Section 6 introduces our practices of applying the foundational VLM to downstream robot control tasks, demonstrating the strong results of our VLA model in real-world control scenarios.

# 2 Model Architecture

HY-Embodied-0.5 is built upon the common VLM paradigm and architecture comprising a vision encoder and a large language model. To enhance the visual perception capabilities of the model, we introduce several architectural improvements designed for the edge variant (i.e., HY-Embodied-0.5-MoT-2B) to better understand visual inputs while achieving a better balance between visual and language capabilities. Firstly, we train an efficient yet powerful native-resolution Vision Transformer (ViT) \[2, 1\] optimized for edge-device deployment. Serving as an advanced iteration of the HY-ViT series \[58\], this model inherently supports arbitrary-resolution inputs and achieves accurate, robust perception within a lightweight footprint by distilling knowledge from a larger internal model. Secondly, we adopt a Mixture-of-Transformers architecture \[40\] to enable modality-adaptive computation. By introducing non-shared parameters specifically for the vision branch, we significantly boost visual performance while mitigating the degradation of language capabilities often caused by heavy visual training. We further design an independent full-attention mechanism and apply auxiliary visual supervision for the vision component to facilitate better visual modeling. Finally, inspired by recent progress in latent thinking \[82, 44\] and vision registers \[13\], we append dedicated visual latent tokens to the end of each visual input sequence. With a specifically designed supervision, these tokens further improve the models’ overall perceptual capacity. The overall architecture is shown in Figure 2.

![](images/e22cb3d407205c5ea6ed41d4dcaa963f2d1e38a4c05aaa9ace7cff671af3d3da.webp)

Figure 2: **HY-Embodied-0.5 Mixture-of-Transformers Architecture.** The MoT design decouples the processing of visual and textual tokens by employing modality-specific QKV and FFN layers, alongside distinct attention mechanisms. Visual latent tokens and mixed optimization loss are employed to bridge and stress the relationships between modalities during large-scale training.

## 2.1 HY-ViT 2.0: Efficient Native-Resolution Visual Encoder

The ViT model is the fundamental building block for adapting LLMs to multi-modal scenarios. It projects visual inputs into the language embedding space, enabling the LLM to seamlessly process both visual and textual inputs. The ViT model used in HY-Embodied-0.5 is an upgraded version of HY-ViT. Building upon its native support for arbitrary-resolution inputs, HY-ViT 2.0 utilizes a larger scale of pre-training data, introduces a tiny LLM to provide language supervision signals, and incorporates visual reconstruction supervision to ensure minimal information loss in the visual signals fed to the LLM. To ensure real-time performance on edge devices, we employ a 400M-parameter ViT model for HY-Embodied-0.5 and train it via distillation from a more powerful internal ViT, helping our model achieve efficient and accurate visual representations. Furthermore, we train a larger version of the ViT to generate discrete visual representations capable of both understanding and reconstruction. This representation features a codebook size of 2k and compresses every 8$\times$8 image patch into a single discrete code. We use this discrete representation to supervise the output of the model’s visual tokens. Further details are provided in Section 2.2.

## 2.2 Modality-Adaptive Computing with Mixture-of-Transformers

Adaptive computing architectures have been widely applied in Large Language Models (LLMs) and Vision-Language Models (VLMs), demonstrating an effective balance between computational efficiency and performance, typically through Mixture-of-Experts (MoE) and Mixture-of-Transformers (MoT) strategies. We incorporate the MoT architecture into our model. By introducing non-shared parameters for language and vision tokens, we improve the visual modeling capacity while mitigating the degradation of the model’s inherent language capabilities caused by heavy visual training. We find this strategy especially effective for small edge models, as it doubles the inherently limited total parameter count while introducing negligible overhead to training and inference efficiency. Specifically, before multi-modal training begins, we duplicate the Feed-Forward Network (FFN) and QKV parameters of the language model, initializing these duplicated parameters with the weights of the pre-trained LLM. During the forward process, all visual tokens output by the ViT are computed using this duplicated set of parameters, while text tokens are computed using the original text-specific parameters.

r0.4 ![](images/44a65a6c895f4f481eae9f59034b18818531f5a6b4bc187129325e0b6caa19c3.webp)

Beyond employing the MoT architecture, we make further improvements to better model visual inputs. As illustrated in Figure 3, we design distinct attention mask patterns for visual and text tokens. Since visual data lacks the unidirectional nature characteristic of language sequences, we find that bidirectional attention is more beneficial for visual modeling, which becomes even more natural when we use the MoT architecture. Additionally, given that over half of the tokens in multi-modal data are vision tokens, we introduce a visual next-code prediction task to better optimize the vision branch in the MoT and provide stronger supervision signals. Specifically, using the discrete visual representations from the larger ViT as supervision, we apply an MLP module to the LLM output features of the vision branch to predict the discrete code of the next patch (see *Vision Loss* in Figure 2). These designs enable the MoT to achieve better visual modeling, effectively improving the model’s overall visual capabilities and performance on fine-grained perception tasks.

## 2.3 Visual Latent Tokens Connecting Vision and Language

Inspired by recent progress in latent thinking \[82, 44\] and vision registers \[13\], we find that appending a learnable visual latent token to the end of each visual element (e.g., an image or a video frame) is beneficial for improving the capabilities of small VLMs. Furthermore, during the pre-training phase, we use the global features from a large ViT to supervise the output features of this token, which further improves model performance (see *Global Loss* in Figure 2). We observe that this visual latent token effectively connects visual and textual content. A more intuitive understanding of its function can be seen from the visualization in Figure 12.

# 3 Pre-training

Building upon the HY large language model (Hunyuan-1.8B, \[59\]), our training pipeline embeds physical world understanding from the earliest phases of training. Specifically, during the initial large-scale pre-training stage, we introduce a diverse and extensive corpus of visual perception data—spanning 2D and 3D grounding, depth estimation, and image segmentation. This early integration fundamentally enhances the model’s capacity to perceive and interpret complex physical environments. Following this, a targeted mid-training stage aligns the model’s capabilities with downstream embodied requirements. By blending rich embodied and spatial datasets with general-domain data, we effectively enhance the model’s spatial cognition and complex reasoning capabilities for real-world agentic applications.

## 3.1 Pre-training Data

We compile a diverse and high-quality set of vision-language data to formulate our pre-training and mid-training mixtures. Specifically, the data composition integrates low-level visual perception data with dedicated datasets formulated for embodied tasks and spatial cognition. To construct the overall training corpus, these specialized, domain-specific data sources are directly combined with large-scale general understanding data.

### 3.1.1 Visual Perception Data

**Omni-Detection.** We curate an Omni-Detection dataset comprising both 2D and 3D detection data to strengthen the model’s grounding and object recognition capabilities. Source images are drawn from large-scale datasets, including OpenImages \[28\], Objects365 \[52\], RefCOCO \[78\], SA-1B \[27\], etc. For samples with high-quality annotations, we directly convert the existing labels into a unified detection format. For unlabeled data or those with low-quality annotations, we employ an automated labeling pipeline: we first utilize a VLM to identify objects, then combine SAM \[10\] with VLM grounding to determine their coordinates. A stronger VLM teacher is subsequently deployed to verify the accuracy of these generated annotations. The detection tasks encompass object tagging and the prediction of 2D and 3D bounding boxes. We obtain 62M Omni-Detection data in total. In our implementation, all coordinates are normalized to integers ranging from 0 to 1000 and represented in a fixed output format.

**Depth Estimation.** Depth estimation, encompassing both absolute and relative depth, serves as a critical channel for embodied VLMs to perceive the physical environment. We derive sensor-based ground truth from large-scale indoor and outdoor 3D datasets, alongside autonomous driving corpora, to construct question-answering pairs based on specific image coordinates. To ensure data quality, our point-sampling strategy explicitly excludes pixels located on object boundaries, at infinity, or within physically inconsistent regions. To facilitate effective data fusion across diverse sources, we normalize the camera focal lengths across all images, thereby standardizing the scale of depth measurements. In addition to absolute metric depth, we generate a substantial volume of relative depth data based on real-world distances to enhance the model’s comprehensive spatial understanding. This process results in a specialized dataset comprising approximately 36M samples.

**Segmentation.** For semantic segmentation, we source high-resolution, high-quality segmentation maps from the SA-1B dataset \[27\]. Given the dense and highly detailed nature of SA-1B annotations, we apply a filtering process to remove excessively small, disproportionately large, and highly fragmented object masks. Upon obtaining the refined binary mask matrices, we adopt the methodology established by PaliGemma \[8\]. Specifically, we expand our tokenizer vocabulary to encode these masks, converting them into structured question-answering pairs formatted for VLM prediction. This pipeline yields approximately 5M segmentation samples, designed to enhance the model’s fine-grained visual perception and edge-awareness capabilities.

**Pointing and Counting.** Object pointing and counting are notoriously challenging tasks for VLMs, frequently leading to enumeration errors and spatial hallucinations. However, precise point-level perception is essential for fine-grained embodied manipulation. To explicitly reinforce the model’s comprehensive object comprehension, we formulate a specialized, high-difficulty pointing and counting dataset. Specifically, we source ground-truth point annotations from open-source datasets such as Pixmo-Points \[16\]. To ensure sufficient task complexity, we deliberately filter and select scenes containing a high density of target objects from our broader detection corpora. We obtain approximately 11M object-counting and pointing data for training.

![](images/2a61d36f0a36913e43f74ec5a8b0d029bb3855a32280d49ce155cc486e5badac.webp)

Figure 4: **Data Distribution for Pre-training and Mid-training Stages.** We conduct large-scale embodied pre-training and mid-training to establish foundational and advanced physical-world competencies. The pre-training mixture encompasses over 200B tokens based on spatial, robotics, and visual perception tasks. The mid-training stage leverages over 12M high-quality QA pairs for complex real-world execution based on diverse spatial and embodied domains.

### 3.1.2 Embodied-Centric Data

To construct the embodied dataset, we aggregate open-source annotated data alongside ego-view robotics manipulation sequences recorded in real-world environments. To systematically address the operational requirements of physical agents, we organize our data into a three-tiered hierarchy: embodied perception, semantic understanding, and high-level planning and manipulation. The perception tier establishes foundational spatial and physical awareness; the semantic tier bridges visual inputs with contextual reasoning; and the planning tier provides supervision for sequential decision-making and action execution.

**Grounding.** Visual grounding provides the foundational spatial guidance required for embodied execution. Building upon the large-scale perception pre-training, we incorporate scenarios directly aligned with physical manipulation. This dataset is compiled from open-source datasets, including Molmo \[16\], RoboPoint \[80\], and RefSpatial \[83\], alongside our in-house annotations. The defined tasks encompass point-level object localization, bounding box prediction, and referring expression comprehension. During the data filtering and annotation process, we isolate elements critical to embodied operations, such as target interactive objects and the robotic manipulators themselves. This targeted selection explicitly reinforces the model’s spatial recognition within operational environments.

**Affordance.** Affordance prediction integrates visual grounding with user instructions, demanding a higher level of task comprehension. We source training data from established affordance benchmarks, including RoboAfford \[22\] and ShareRobot \[56\]. Additionally, we repurpose a subset of our existing embodied grounding data. Specifically, we employ a VLM to generate contextually appropriate user instructions, directly pairing the original spatial grounding annotations with these generated operational commands.

**Trajectory.** Trajectory prediction is essential for internal planning in embodied tasks; however, the utility of such data is constrained by factors like waypoint density and spatial accuracy. We source annotated trajectory data from open-source datasets, including MolmoAct \[29\], ShareRobot \[56\], and FSD \[81\]. Furthermore, we extract actual motion trajectories from large-scale embodied manipulation video clips \[67, 41, 25\] by employing the tracking model cotracker3 \[24\] to trace the position of the robotic arm or agent. For these extracted trajectories, we retain the first frame of the video as the visual input for the question-answering pair. The extracted sequences are then downsampled to a maximum of 15 waypoints and visually plotted onto the image. Finally, we deploy a stronger VLM judge to evaluate the accuracy of these plotted trajectories and filter the data accordingly.

**Understanding.** Embodied understanding represents a synthesis of multi-level VLM capabilities, encompassing foundational spatial cognition, task state evaluation, planning strategy formulation, and the interpretation of in-image annotations. We source a substantial volume of question-answering data from open-source datasets, including Robo2VLM \[11\], RoboVQA \[51\], RoboRefit \[34\], and RoboInter-VQA \[31\]. To construct the final understanding dataset, we filter these raw QA pairs based strictly on data quality and annotation accuracy.

**Planning.** Embodied planning requires the model to assess the current execution state and comprehend the target task objective. To construct this dataset, we utilize a VLM to annotate the primary tasks within robotic manipulation video clips \[67, 9, 68\]. We then temporally segment these videos to extract ground-truth labels for subsequent actions. The resulting segments are formatted into query-response pairs that prompt the model to predict future action sequences. Additionally, we explicitly define task constraints within the user instructions to enhance the model’s instruction-following capabilities. Finally, we supplement these generated sequences with open-source planning question-answering pairs sourced from datasets such as RoboVQA \[51\] and RoboInter \[31\].

**Reasoning.** To extend the model’s capabilities beyond standard operational instructions, we construct a complex, in-house reasoning dataset situated in real-world embodied environments. This corpus specifically targets scenarios demanding long-horizon reasoning. The problem scope encompasses action sequencing, multi-image action comprehension, future state prediction, visual puzzle resolution, and intuitive physics reasoning.

### 3.1.3 Spatial-Centric Data

Spatial-centric data focuses on understanding and reasoning about three-dimensional environments from visual observations. Unlike embodied-centric data that emphasizes agent-environment interactions, spatial-centric data targets the fundamental capabilities of perceiving geometric structures, establishing visual correspondences, and reasoning about spatial relationships. We categorize spatial-centric data into five types: Correspondence, Geometry, Configuration, Measurement, and Dynamics. Raw data is sourced from ScanNet \[12\], ScanNet++ \[76\], ARKitScenes \[7\] and our self-collected data.

**Correspondence.** Correspondence data establishes associations between visual elements across different viewpoints, frames, or representational spaces (e.g., 2D to 3D). This capability is fundamental for multi-view understanding and serves as the foundation for downstream spatial reasoning tasks. Our correspondence data includes two primary forms: (1) cross-frame point matching that identifies corresponding points between temporally adjacent frames, formulated as both coordinate-based and visual marker-based question-answering pairs; and (2) 2D-3D instance mapping that links 2D bounding boxes in image space to 3D instance identifiers in the scene representation. We leverage posed RGB-D sequences, where camera intrinsics and extrinsics enable precise projection between coordinate systems. The data generation pipeline first computes visibility information for sampled frames, then generates QA pairs that query point correspondences using either explicit coordinates or visual dot markers overlaid on images.

**Geometry.** Geometry data captures the three-dimensional structure of scenes, including depth relationships and spatial extent. We focus on depth perception tasks that require understanding relative and absolute distances from the camera viewpoint. The geometry data encompasses: (1) depth estimation, where models predict the depth of specific points indicated by coordinates or visual markers; and (2) depth comparison, where models determine which of two indicated points is closer to or farther from the camera. Both coordinate-based and visual dot-based formulations are included to evaluate different input modalities. The pipeline samples point pairs with sufficient depth disparity (typically \>0.3m) to ensure unambiguous annotations.

**Configuration.** Configuration data addresses the spatial arrangement and relationships between objects within a scene. This category covers static spatial understanding without explicit metric measurements. We generate four types of configuration QA pairs: (1) object counting that queries the number of instances for specific categories or combinations of categories; (2) relative distance identification that determines which object among a candidate set is closest to a reference object; (3) relative direction determination that identifies the directional relationship (left, right, front, back) of a target object relative to an observer’s position and facing direction; and (4) distance ranking that orders multiple objects by their proximity to a reference. The data is derived from 3D bounding box annotations and instance segmentation. For relative direction tasks, we compute angles on the 2D ground plane between the observer’s forward vector and the query vector, with filtering to exclude ambiguous cases where angular differences are insufficient.

**Measurement.** Measurement data requires precise metric estimation of spatial quantities. Unlike configuration data that focuses on relative relationships, measurement tasks demand numerical outputs in physical units. We include three measurement types: (1) object size estimation that predicts the longest dimension of an object in centimeters, derived from the maximum axis length of oriented 3D bounding boxes; (2) absolute distance computation that measures the Euclidean distance between two objects in meters, calculated as the minimum distance between their 3D bounding boxes; and (3) room size estimation that predicts the total floor area in square meters. These tasks are generated from scenes with calibrated 3D reconstructions, ensuring metric accuracy. We apply filtering to exclude trivially close object pairs ($<$0.2m) for distance tasks and restrict size queries to objects with unique instances to avoid ambiguity.

**Dynamics.** Dynamics data captures motion and temporal changes in spatial environments, including both camera ego-motion and object movement. For camera dynamics, we generate data that describes the spatial transformation between frames, including relative rotation and translation patterns. The pipeline first computes frame-to-frame geometric relations and stores them in a structured format, then generates QA pairs querying camera movement characteristics. For object dynamics, we leverage dense 3D point tracks across video sequences, with annotations containing 3D coordinates, visibility flags, and camera extrinsics. QA pairs query object movement patterns using either coordinate-based or visual marker-based formulations.

### 3.1.4 General Understanding Data

We incorporate a substantial volume of in-house general VLM data to establish the model’s foundational reasoning and comprehension capabilities. This diverse corpus is systematically categorized to target several core domains: general semantics (e.g., image captioning and world knowledge), STEM proficiency (e.g., mathematics, coding, and scientific reasoning), fine-grained visual parsing (e.g., document understanding, charts, and OCR), complex problem-solving (e.g., logical reasoning, multi-round dialogues, multi-image contexts, and complex instruction following), and agentic operations (e.g., GUI navigation). To optimize the learning curriculum, we partition these general datasets into two distinct subsets based on their scale and annotation quality, allocating them to the pre-training and mid-training stages, respectively. Throughout both training phases, these broad-domain datasets are jointly trained with the specialized embodied corpora, ensuring a robust baseline performance alongside advanced physical-world competencies.

![](images/c11c852ccca9614177ab8e1ad42bc7515003cd730971b807f6867575363b4a28.webp)

Figure 5: **Training Pipeline for HY-Embodied-0.5 Series.** Large-scale pre-training establishes the models’ foundational multi-modal representations and robust spatial-embodied perception. The subsequent Embodied Post-training phase explicitly enhances complex reasoning capabilities through iterative self-evolution and reinforcement learning. Finally, we employ on-policy distillation to effectively transfer the knowledge from large variants to edge deployment.

## 3.2 Training Recipe

As illustrated in Figure 4, our training recipe is structured into two sequential stages. The first stage consists of large-scale pre-training, where the model is optimized over a massive multimodal corpus comprising more than 600B tokens to establish foundational visual-linguistic alignment. Following this phase, the model undergoes a dedicated mid-training stage. In this second phase, training is conducted on a carefully curated mixture of approximately 25M data samples, seamlessly integrating the aforementioned embodied, spatial, and general understanding datasets.

**Pre-training.** In this stage, the training corpus comprises 389 billion tokens of general understanding data and 236 billion tokens of embodied and perception data. Within the latter, spatial and robotics data account for 43%, and visual perception data make up the rest. We allocate large-scale data with homogeneous patterns to this pre-training phase, reserving more fine-grained data for the mid-training stage. We set the base learning rate to 5e-5, the ViT learning rate to 5e-6, the weight decay to 1e-4, and the global batch size to 256. Training samples are packed to a maximum context length of 32k tokens based on the length of each question-answering pair. The parameters of the ViT, the MoT module, and the latent visual tokens are all trainable. The gradients for the ViT and visual tokens are updated once every five steps.

**Embodied-Spatial Mid-training.** In the Embodied-Spatial Mid-training stage, we introduce higher-quality and more complex embodied and spatial data, encompassing approximately 30 million instances. We mix the general understanding, embodied, and spatial data at a ratio of 12:5:3, and unify all prompt templates and coordinate formats. We apply variant-specific data strategies during this phase: for the MoT-2B model, we utilize a mixture of long and short reasoning chains, differentiated via $\backslash think$ and $\backslash no\_think$ tokens following Qwen3-VL; conversely, for the MoE-32B model, we exclusively employ short-chain data to concentrate on embodied fine-tuning. During training, we retain the sequence packing method and initial learning rate from the pre-training stage, while introducing a cosine learning rate decay. We freeze all ViT parameters and exclusively update the HY-Embodied-0.5 modules.

## 3.3 Training Strategy

Based on our Mixture-of-Transformers (MoT) design, we adopt a vision loss, a global loss, and a standard LLM loss to respective supervise the visual tokens, latent tokens, and language tokens. For the visual next-code prediction task, we apply a cross-entropy loss over the predicted logits from the vision branch. Let $N_v$ denote the number of visual tokens, $p_i$ be the predicted probability distribution for the $i$-th token, and $z_i$ be the target discrete code generated by the teacher ViT. The vision loss is formulated as: $$\mathcal{L}_{\text{vision}} = -\frac{1}{N_v} \sum_{i=1}^{N_v} \log p_i(z_i)$$

To explicitly align the visual latent token with the overarching image semantics, we compute the negative cosine similarity between the mapped hidden states of the latent token ($f_{\text{latent}}$) and the global CLS feature extracted from the teacher ViT ($f_{\text{teacher}}$). The global loss is defined as:

$$\mathcal{L}_{\text{global}} = - \frac{f_{\text{latent}}^\top f_{\text{teacher}}}{\|f_{\text{latent}}\| \|f_{\text{teacher}}\|}$$

During the large-scale pre-training phase, the model is jointly optimized using the summation of these three objectives: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{llm}} + \mathcal{L}_{\text{vision}} + \mathcal{L}_{\text{global}}$. In the subsequent mid-training and all fine-tuning stages, we discard the vision and global supervision signals, exclusively optimizing the standard autoregressive language loss ($\mathcal{L}_{\text{llm}}$).

# 4 Post-training

## 4.1 Supervised Fine-tuning

### 4.1.1 Data Construction

In the supervised fine-tuning (SFT) stage, we focus on reinforcing the models’ long-chain reasoning capabilities. We sample a subset of high-complexity, multi-step problems from the aforementioned spatial, embodied, and general data sources, together with more in-house reasoning data. For these instances, we construct Chain-of-Thought (CoT) \[65\] trajectories via a human-model collaborative pipeline. The generated CoTs are subsequently evaluated by an LLM across multiple dimensions, including reasoning quality, logical correctness, and sequence repetition. We additionally verify the exact match accuracy of the final deduced answers. This pipeline yields approximately 100k cold-start CoT instances, which are utilized to train the MoT-2B and MoE-A32B variants.

### 4.1.2 Training Recipe

During the cold-start SFT phase, we continue to optimize the models using the standard cross-entropy loss. However, unlike the pre-training and mid-training stages, we explicitly disable sequence packing. Each training sample is processed individually to isolate and emphasize the independent reasoning chain of each data entry. We maintain the base learning rate at 5e-5 throughout this training process.

## 4.2 Reinforcement Learning

### 4.2.1 Data Construction

For reinforcement learning, we dynamically construct the training data according to the current model capability, rather than relying on a fixed dataset. We maintain a large candidate pool covering diverse embodied capabilities, and in each RL round use the latest model to perform multi-sample evaluation on this pool. Samples that are solved correctly in all attempts are discarded as overly easy, while samples that fail in all attempts are removed as overly difficult. We retain only samples with partial success, as these examples lie near the model’s current capability frontier and typically provide the most informative learning signals for policy improvement.

To avoid over-optimizing RL toward a narrow subset of embodied capabilities, we further balance the selected data across different capability dimensions, including perception, prediction, interaction, and planning. Each RL stage is trained on a newly constructed set of 50K samples. As the model improves, this procedure continuously refreshes the effective training distribution, forming a simple capability-adaptive curriculum that stabilizes optimization and supports sustained gains in embodied reasoning.

![](images/0adefa02c4dc135d01d6a452655aee5c09c86d8357e346c60e0b14ca648f1bca.webp)

Figure 6: **Reward Designs for Embodied Reinforcement Learning.** To accommodate diverse embodied tasks during RL optimization, we systematically formulate reward functions into four categories: Grounding-Based for spatial localization, Regression-Based for numerical estimation, Trajectory-Based for motion and planning, and Textual-Based for general and semantic reasoning.

### 4.2.2 Reward Designs

A key challenge of RL for embodied models is that the target outputs are highly heterogeneous, spanning geometric grounding, trajectory prediction, discrete decisions, continuous estimation, and open-ended reasoning. A single uniform reward is therefore inadequate. In our RL stage, we adopt a task-aware reward design, where each sample is assigned a reward function according to the structure of its target output: $$\begin{equation}
    r = R_t(y, y^\star) \in [0,1].
\end{equation}$$ Our principle is to use deterministic and structure-aware rewards whenever the target admits reliable parsing, and to resort to an LLM judge only when deterministic evaluation is insufficient.

For tasks with explicit geometric structure, we use dense rewards based on geometric similarity rather than exact match. Concretely, grounding tasks are evaluated by overlap- or distance-based measures such as IoU, Hungarian-matched IoU, normalized point distance, and Chamfer distance, which provide graded supervision for localization and fine-grained perception. For trajectory prediction and planning tasks, we similarly use path-aware rewards based on sequence or curve similarity, such as DTW- and Fréchet-distance-based scores, optionally combined with endpoint consistency terms. These rewards are important for embodied settings, where partial spatial or temporal correctness should be distinguished from complete failure.

For outputs with discrete or strongly constrained formats, we use lighter-weight exact-match-style rewards. This includes multiple-choice prediction, binary judgment, counting, and other structured-answer tasks. When the target is sequential but discrete, such as sorting or ordering, we instead use partial-credit rewards based on sequence similarity, e.g., normalized longest common subsequence. For continuous estimation tasks, we adopt regression-style rewards that decay smoothly with relative error, which provide more informative signals than hard-threshold accuracy.

Finally, for open-ended embodied reasoning tasks whose correctness cannot be robustly determined by rules alone, we use an LLM-based judge as a fallback: $$\begin{equation}
    r_{\text{free}} = J(q, y, y^\star),
\end{equation}$$ where $q$ is the input, $y$ is the model response, and $y^\star$ is the reference answer. This fallback extends the reward framework to free-form reasoning tasks while preserving deterministic scoring whenever possible.

Overall, our reward design follows a simple principle: reward structure should match output structure. Dense geometric and regression-style rewards are used where partial correctness is meaningful, exact matching is used where the answer space is unambiguous, and LLM-based judgment is reserved for genuinely open-ended cases. We find this hybrid design important for stabilizing RL over diverse embodied capabilities.

### 4.2.3 Training Recipe

We optimize the model in the RL stage with a GRPO-based objective \[53\]. For each multimodal input $x=(I,Q)$, we sample a group of $G$ responses from the current policy $\pi_{\theta_{\mathrm{old}}}$ and score them with the task-aware reward in Section 4.2.2. Let the resulting rewards be $\{r_1,\dots,r_G\}$. We compute group-relative advantages by normalizing rewards within each sampled group, $$\begin{equation}
    A_i = \frac{r_i-\mu(\mathbf{r})}{\sigma(\mathbf{r})},
    \qquad
    \mathbf{r}=\{r_1,\dots,r_G\},
\end{equation}$$ and share the same advantage across all tokens in the corresponding rollout. This relative normalization is particularly suitable for embodied RL, where tasks are highly heterogeneous and raw reward scales are not directly comparable across samples.

The policy is then updated with a clipped policy-ratio objective:

$$\begin{align}

\mathcal{L}_{\mathrm{RL}}(x)
=
-\frac{1}{\sum_{i=1}^{G}|y_i|}
\sum_{i=1}^{G}\sum_{t=1}^{|y_i|}
\min\!\Big(
\rho_{i,t}A_i,\,
\mathrm{clip}(\rho_{i,t}, 1-\epsilon_{\mathrm{low}}, 1+\epsilon_{\mathrm{high}})A_i
\Big),
\end{align}$$

where $$\begin{equation}
    \rho_{i,t}
    =
    \frac{\pi_{\theta}(y_{i,t}\mid x,y_{i,<t})}
    {\pi_{\theta_{\mathrm{old}}}(y_{i,t}\mid x,y_{i,<t})}.
\end{equation}$$ In practice, we use a group size of $G=16$ and adopt an essentially on-policy update scheme by matching the PPO \[49\] mini-batch size to the rollout batch size.

To stabilize training, we further incorporate several practical controls. We mask groups with zero reward variance, since they do not provide meaningful relative learning signals. We also apply quality control to overlong and repetitive responses, and use additional length-related shaping for selected subjective tasks. Moreover, we adopt asymmetric clipping with an effective importance-ratio range of $[0.8,\,1.35]$, which we find more stable than a symmetric clipping rule in long-chain multimodal RL.

In all RL experiments, we use a maximum prompt length of 16,384 tokens and a maximum response length of 16,384 tokens. Rollouts are sampled with temperature $1.0$, top-$p=1.0$, and top-$k=-1$. The training batch size is 128, the learning rate is $8\times10^{-7}$, and each RL stage is run for 5 epochs. We also enable standard memory-efficient training techniques such as gradient checkpointing and parameter/optimizer offloading to support stable optimization of the large embodied model.

## 4.3 Evolving Deep Thinking with Iterative Training

While RL directly improves task reward, it does not necessarily guarantee high-quality reasoning traces. In embodied tasks, correct answers may arise from very different internal processes, ranging from coherent spatial reasoning to unstable shortcuts. To further improve the depth and consistency of reasoning, we introduce an iterative self-evolving training paradigm based on rejection sampling fine-tuning (RFT).

Starting from the latest model checkpoint after RL, we perform multi-sample rollout on a curated data pool and evaluate the sampled responses offline using criteria aligned with the reward functions in RL. We then retain only samples that are solved correctly in some, but not all, rollouts. This filtering removes examples that are already saturated as well as examples that remain out of reach, and concentrates on the model’s current learnable frontier. Among these retained samples, we further score the quality of the reasoning traces with a stronger teacher model and keep only those whose thinking quality exceeds a predefined threshold. In practice, this process filters approximately 1M candidate examples into around 300K high-quality traces for the subsequent SFT stage.

The role of RFT is complementary to RL. RL is effective for exploration, as it helps the model discover better behaviors through reward-driven search, but its supervision is indirect and relative. RFT instead converts these discoveries into explicit positive supervision by selecting high-quality successful traces and training the model to reproduce them. In this sense, RL expands the capability frontier, while RFT consolidates the best newly discovered reasoning patterns into more stable behavior.

We therefore alternate RL and RFT throughout post-training. In each cycle, RL improves the model through online optimization, and RFT distills the resulting high-quality reasoning traces through supervised refinement. This iterative process gradually transforms occasional success into reliable capability, and we find it particularly effective for cultivating deep thinking in embodied models.

## 4.4 Large-to-Small On-Policy Distillation

Although the large HY-Embodied-0.5 model exhibits substantially stronger embodied reasoning ability, our practical deployment target is the compact model. We therefore introduce a large-to-small on-policy distillation stage to transfer the teacher’s reasoning behavior into the student. The goal of this stage is not merely model compression, but preserving as much of the teacher’s embodied competence and thinking style as possible under a much smaller capacity budget.

The key observation is that reasoning ability is not only reflected in final outputs, but also in the token-level continuation distribution along the generation process. Standard offline distillation on teacher-generated responses is therefore insufficient, since it only exposes the student to teacher trajectories and does not supervise the student on its own decoding states. To address this, we adopt an on-policy distillation strategy: the student first rolls out its own response $$\begin{equation}
    y=(y_1,\dots,y_T)\sim \pi_s(\cdot\mid x),
\end{equation}$$ and the teacher is then applied under teacher forcing on the same student-generated prefixes. Let $\pi_t(\cdot\mid x,y_{<t})$ and $\pi_s(\cdot\mid x,y_{<t})$ denote the teacher and student next-token distributions at step $t$, respectively. We optimize the student by minimizing $$\begin{equation}

    \mathcal{L}_{\mathrm{OPD}}
    =
    \mathbb{E}_{x,\,y\sim\pi_s(\cdot\mid x)}
    \left[
    \frac{1}{|y|}
    \sum_{t=1}^{|y|}
    \mathrm{KL}\!\left(
        \pi_t(\cdot\mid x,y_{<t})
        \,\|\, 
        \pi_s(\cdot\mid x,y_{<t})
    \right)
    \right].
\end{equation}$$

This design allows the student to learn from the teacher precisely on the states induced by its own policy, where its errors actually occur. Compared with conventional offline distillation, it substantially reduces the mismatch between training and inference, and transfers a richer signal than final-answer imitation alone. In our setting, this is particularly important because the capabilities acquired by the large model through RL and RFT are distributed across the entire reasoning process rather than concentrated only in the final answer.

OPD also fits naturally into our post-training pipeline. RL expands the capability frontier of the large model, RFT consolidates newly discovered high-quality reasoning traces, and OPD then transfers these refined behaviors into the compact model. In this sense, OPD serves as the final bridge from capability discovery in the large model to capability deployment in the small model, enabling the released compact model to inherit a substantial portion of the teacher’s embodied reasoning ability.

# 5 Evaluation

## 5.1 Results of HY-Embodied-0.5 MoT-2B

**Evaluation Settings.** We evaluate HY-Embodied-0.5 MoT-2B on a comprehensive suite of 22 benchmarks covering visual perception, embodied understanding, and spatial understanding.

We evaluate HY-Embodied-0.5 MoT-2B on a comprehensive suite of 22 benchmarks covering visual perception, embodied understanding, and spatial understanding. To assess foundational visual and multimodal capabilities, we utilize CV-Bench \[61\] and DA-2K \[70\]. Moving beyond basic perception, the model’s physical and geometric reasoning is tested through benchmarks focusing on 3D spatial comprehension and multi-view geometry, including 3DSRBench \[37\], EmbSpatial-Bench \[17\], RoboSpatial-Home \[55\], All-Angles Bench \[75\], MindCube \[77\], and MMSI-Bench \[72\]. We further evaluate its situated environmental awareness and spatial grounding using RefSpatial-Bench \[83\], SAT \[47\], SIBench-mini \[79\], SITE-Bench \[64\], ViewSpatial \[30\], VSIBench \[73\], and Where2Place \[80\]. Finally, to measure embodied agency, encompassing affordance recognition, trajectory prediction, and complex task planning, the model is evaluated on ERQA \[57\] RoboBench-MCQ \[36\], RoboBench-Planning \[36\], ShareRobot \[23\]-Affordance and Trajectory, and Ego-Plan2 \[45\].

Unless otherwise specified, we report the micro-average score over all evaluation samples. For several benchmarks with task-specific protocols, we follow their corresponding metrics: 3DSRBench and SAT are evaluated using circular accuracy, ShareRobot-Bench-Affordance is evaluated using mIoU, and ShareRobot-Bench-Trajectory is evaluated using 1-DFD, where DFD denotes Dynamic Fréchet Distance. Since lower DFD indicates better trajectory similarity, we report $1-\mathrm{DFD}$ so that higher values consistently indicate better performance across benchmarks. We use the same evaluation setting for the A32B model, so that results are directly comparable across model scales.

**Baselines and Reporting Protocol.** We compare HY-Embodied-0.5 MoT-2B with representative generalist and specialist embodied VLMs, including Qwen3-VL \[3\], RoboBrain \[56\], and MiMo-Embodied \[21\]. For the Qwen family, we use Qwen3-VL as the main baseline rather than Qwen3.5-VL. In our evaluation setting, we observe that Qwen3.5-VL often produces excessively repetitive outputs, which can lead to overlong thinking sequences and significantly degraded evaluation results. To reduce the impact of such mode-specific instability and make the comparison more robust, for all baseline models we report the better result between thinking and non-thinking modes. In contrast, for HY-Embodied-0.5 MoT-2B we report the result in thinking mode. This makes the comparison conservative with respect to our model.

**Main Results.** Table 1 summarizes the benchmark results of HY-Embodied-0.5 MoT-2B. Overall, our model achieves the best performance on 16 out of 22 benchmarks and ranks second on 4 additional benchmarks, showing strong and consistent performance across a broad range of embodied tasks.

Across the three evaluation categories, HY-Embodied-0.5 MoT-2B demonstrates a well-balanced capability profile. It achieves leading results on visual perception benchmarks, indicating that the proposed visual architecture provides a strong foundation for downstream embodied reasoning. On embodied understanding tasks, the model also performs competitively and shows clear strengths in perception, grounding, and structured decision-making, while remaining competitive on planning- and trajectory-intensive benchmarks. Its most significant advantage appears on spatial understanding benchmarks, where it consistently outperforms competing models on the majority of tasks. This strong spatial performance suggests that HY-Embodied-0.5 MoT-2B has developed particularly effective fine-grained spatial reasoning ability, which is a key requirement for real-world embodied agents.

Another notable observation is that HY-Embodied-0.5 MoT-2B remains highly competitive despite its compact size. Compared with larger baselines, our 2B model still achieves superior performance on most benchmarks, suggesting that the gains do not come from scale alone, but also from our embodied-centric design in architecture, data construction, and post-training. Overall, these results show that HY-Embodied-0.5 MoT-2B achieves a strong balance between compact model size and embodied capability, making it a strong edge model for real-world agent deployment.

**Results on General Benchmarks.** To evaluate our model’s general visual understanding capabilities, we test it across several domains. These include general visual knowledge and hallucination mitigation (RealWorldQA \[48\], Hallusion-Bench \[20\]), perception and reasoning (BLINK \[18\], CharXiv-RQ \[63\]), as well as document parsing and text-centric visual question answering (DocVQA \[38\], OCRBench \[33\], TextVQA \[54\]). In Figure 7, we compare HY-Embodied-0.5 MoT-2B with two size-matched general VLMs, namely Qwen3-VL-2B-Thinking and InternVL 3.5-2B, on these benchmarks. The results show that while HY-Embodied-0.5 MoT-2B demonstrates strong performance in embodied and spatial understanding, it also achieves performance comparable to the size-matched general VLMs on general visual tasks.

![](images/6cd998661d360e72341ba5272eea0613ecd5cf4ef571d168f88bb6c67a59d1f4.webp)

Figure 7: **Performance on General Understanding Benchmark.** Comparison of HY-Embodied-0.5 MoT-2B with size-matched general VLMs. The results demonstrate that while our model is specifically optimized for spatial and embodied reasoning, it successfully maintains comparable and highly competitive performance across diverse general visual understanding tasks.

## 5.2 Results of HY-Embodied-0.5 MoE-A32B

We evaluated our HY-Embodied-0.5 MoE A32B against several state-of-the-art visual agents, including Kimi K2.5 \[26\], Seed 2.0 \[50\], Gemini 3.0 Pro \[19\], and Qwen 3.5 A17B \[46\], using the same benchmarking methodology described above. For Gemini 3.0 Pro and Seed 2.0, assessments were conducted via their official APIs under thinking mode. Results are summarized in Table 2. Across 22 benchmarks, HY-Embodied-0.5 MoE A32B achieved first place in 7 tasks (32%) and second place in 6 tasks (27%), yielding an overall score of 67.0, outperforming Gemini 3.0 Pro by 3.4 points (vs. 63.6), Seed 2.0 by 0.8 points (vs. 66.2), Qwen 3.5 A17B by 0.9 point (vs. 66.1), and Kimi K2.5 by 5.9 points (vs. 61.1).

Results self-collected via API in March 2026.

## 5.3 Analysis

In this subsection, we provide a detailed analysis of the HY-Embodied-0.5 model. We first present qualitative results on critical tasks involving visual perception and embodied environments. Then, leveraging our mix-chain architecture, we illustrate the chain-of-thought process to demonstrate the model’s test-time scaling capabilities in long-chain mode. Finally, we validate our design choices through efficiency evaluations of the MoT architecture and attention visualizations of the visual latent tokens.

**Qualitative Results on Visual Perception Tasks.** Empowered by our large-scale, high-quality visual and embodied perception datasets, as well as comprehensive spatial recognition data, our model demonstrates robust proficiency across foundational visual tasks. As illustrated in Fig. 8, in depth estimation scenarios—encompassing both the absolute distance from a specified point to the camera and the direct distance between objects across multiple views—our model yields predictions that are significantly closer to the Ground Truth (GT) compared to baseline models such as open-sourced model Qwen3 VL, proprietary model Seed2.0 VL, and embodied-specific model RoboBrain-2.5. Furthermore, in visual grounding tasks, the model exhibits high precision, delivering accurate results in bounding box detection, point-level localization, and region-level captioning. Notably, for complex counting tasks, our model effectively leverages a visual Chain-of-Thought (CoT) reasoning process. By sequentially identifying and assigning precise spatial coordinates to each target object during the reasoning phase, it logically deduces the accurate final answer. Collectively, these results underscore our model’s exceptional capability in low-level visual perception, which inherently establishes a robust foundation for its superior performance in complex embodied environments.

![](images/df557021d20913d44690efeb93644273382c8ffbc19342bd8ca9c064f18d7937.webp)

Figure 8: **Visualization Results on Visual Perception Tasks.** Empowered by our comprehensive visual perception training, HY-Embodied-0.5 MoT-2B demonstrates superior proficiency across foundational vision tasks, including depth estimation, object detection, and complex counting, outperforming competing embodied-specific and general VLMs.

**Qualitative Results on Embodied Tasks.**Benefiting from the extensive and diverse embodied and spatial understanding data utilized during training, our model demonstrates comprehensive and highly accurate performance across multiple hierarchical levels of embodied tasks, specifically Embodied Perception (Grounding), Scene Understanding, and Task Planning. As illustrated in Fig. 9, in the Grounding task, the model exhibits precise localization capabilities, successfully outputting accurate bounding box coordinates for specific target objects (e.g., a pot, an orange, a basket, and a red star) amidst various cluttered robotic environments. For Scene Understanding, the model proves adept at parsing complex 3D spatial relationships. It accurately answers questions by correctly identifying objects based on their relative positions (such as locating a green cube between other blocks) and verifying intricate spatial statements among multiple items. Furthermore, in Task Planning scenarios, the model showcases strong sequential reasoning. Given a high-level objective and a history of completed steps, it accurately deduces the logical next actions—whether it involves determining the sequential placement of a tomato across different receptacles or inferring the next manipulation step in a multi-step supermarket picking task. More visualizations are provided in the Appendix.

![](images/83fe5b41c2ee4241f89e252939e65a2bd9a3946982059158721fdd2d0bd89b51.webp)

Figure 9: **Visualization Results on Embodied Tasks.** Our model demonstrates comprehensive proficiency across embodied tasks, including precise visual grounding, logical action planning, and scene understanding.

**Illustration of CoT.** Empowered by our efficient, scientifically designed, multi-stage embodied post-training pipeline, our models exhibit exceptional long-chain reasoning capabilities. As illustrated in Fig. 10, we showcase the profound ability of both the HY-Embodied-0.5 MoT-2B and A32B variants to resolve complex visual and embodied challenges through a robust Chain-of-Thought (CoT) process. Across Embodied Reasoning tasks, the models do not simply guess the final action; instead, they systematically analyze spatial relationships and affordances step-by-step—such as evaluating the correctness of different robot trajectories for manipulating objects or determining the precise interaction points for unbuckling a backpack. Notably, the $<think>$ process reveals advanced self-reflection and correction (e.g., explicitly pausing to reconsider structural details with phrases like "Wait, no..."). Furthermore, in Spatial and General Reasoning scenarios, the CoT mechanism enables the models to perform complex perspective-taking (inferring unseen environments from multi-view images), sequential navigation planning from video frames, and intricate 3D geometric deduction (matching polyhedral parts). These results demonstrate that our models engage in a transparent, logical, and highly reliable cognitive process when faced with complex, multi-step problems.

![](images/15ff0d1f575a1233ba4d4cec1d8f9bb99c2ea8559e91366c72bf3728c3f4af01.webp)

Figure 10: **Illustration of Chain-of-Thought Process.** Our HY-Embodied series demonstrates exceptional long-chain reasoning capabilities when tackling complex visual and embodied challenges. Regarding the specific thought process, rather than simply guessing outcomes, the models systematically analyze spatial relationships and affordances step-by-step, exhibiting advanced self-reflection and error-correction mechanisms within the thinking phase.

**Efficiency for HY-Embodied-0.5 MoT.** The proposed Mixture-of-Tokens (MoT) architecture demonstrates highly desirable characteristics, achieving faster convergence and lower final loss during training, while introducing almost no additional overhead during inference. To ensure a fair comparison, both models are trained using identical training data, initialization methods, and hyperparameters. For the inference evaluation, we simulate practical real-world settings by fixing the input image tokens at 576 and the generated output tokens at 100. As illustrated in Figure 11, we present the training loss curves with and without the MoT structure, alongside the actual total inference time and theoretical FLOPs. The training curves clearly show the efficiency of MoT, and during inference, the MoT architecture yields results closely approaching the Dense-2B baseline. Furthermore, we provide a detailed time breakdown for the prefill and decode stages. Because the decoding process dominates the total inference time in practical scenarios, the overall additional time overhead introduced by the MoT structure is negligible.

![](images/116f86394e0d697b9948f94cb02a18cc3588d07f96c320253a335473b2275350.webp)

Figure 11: **MoT architecture enables faster convergence than the standard transformers (left), while delivering comparable inference speed (right).** (a) presents the training loss curves, and (b) details the inference efficiency by comparing the total inference time, theoretical total FLOPs, prefill time, and decode time across different models.

![](images/976f083ff6146e794ab94d7dc149f9ef1e2bc0fbf7aaf52fe6398c4e74b387fd.webp)

Figure 12: **Attention Visualizations for Visual Latent Tokens.** Visual attention accurately localizes salient objects and key spatial regions, while language attention concurrently focuses on the corresponding core semantic entities, states, and action instructions.

**Attention Visualizations for Visual Latent Tokens.** Visual latent tokens act as a connection between the visual full attention and the language causal attention. To demonstrate this, we provide the visualization for the attention map to visual tokens and the attention to text tokens in Fig. 12. We can observe from the figure that the visual attention maps precisely localize salient objects, highly specific object parts (such as the right end of the potato chip can or the handles of the drawers), and key spatial regions relevant to the scene context. Concurrently, the language attention weights are strongly concentrated on core semantic entities, state descriptions (e.g., "closed"), spatial relationships (e.g., "positioned against", "next to"), and action-oriented instructions (e.g., "grab"). This demonstrates that the visual latent tokens effectively bridge the modality gap by extracting fine-grained, semantically meaningful visual features and aligning them explicitly with the corresponding linguistic concepts. Consequently, our model exhibits a strong capacity to ground complex visual observations and embodied affordances into natural language, validating the effectiveness of our latent token design for cross-modal understanding and reasoning.

# 6 Robot Control Results

Building upon the MoT architecture of HY-Embodied-0.5-MoT-2B base model, we extend the Action Expert module following the structural design of $\pi0$/$\pi0.5$, resulting in the Vision-Language-Action (VLA) model for robot control experiments in real-world scenarios.

To better unlock the potential of the VLA on real-robot tasks, we first fine-tune the network using 5K hours of UMI data. Since all training data in this stage originates from UMI, the network has not been exposed to any specific robot embodiment during this process. We use a per-GPU batch size of 32 across 32 GPUs, for a total of 200K iterations.

We then perform supervised fine-tuning (SFT) with real-robot data on the following three tasks and conduct deployment evaluations. Depending on the difficulty of each task, varying amounts of demonstration data are collected, ranging from 300 to 700 episodes. As baselines, $\pi0$ and $\pi0.5$ undergo SFT under identical conditions using the same real-robot data, with both the data volume and training iterations.

![](images/002d836155502bffbe8dae3aaa699d44bf84d3830656446ff1b24c4c7e0a3400.webp)

Figure 13a:

![](images/b6837085d743f5871d1cfb114204414fa95fa7643964fa4423c72bd85bc37ab2.webp)

Figure 13b:

Figure 13: **Robot Experimental Setup and Success Rates for the Evaluated Tasks.** **(a)** Real-world setup of three representative tasks. Our platform employs a dual-arm Xtrainer equipped with head-mounted and wrist-mounted cameras. The benchmark includes: (1) Precision Plug-in Packing, (2) Tableware Stacking, and (3) Mug Hanging. Success rates are evaluated over 20 trials per task. **(b)** Object poses are randomly initialized at the start of each trial. We conduct 20 real-robot trials per task per model. The success rates (%) are summarized above.

The robot experimental setup and results are shown in Figure 13. As illustrated, our HY-Embodied-0.5 VLA model demonstrates robust and highly competitive performance across all three evaluated real-world tasks compared to the $\pi0$ and $\pi0.5$ baselines. For the Precision Plug-in Packing task, HY-Embodied-0.5 achieves a success rate of 85%, matching the performance of $\pi0.5$ and surpassing $\pi0$ (80%). In the Tableware Stacking task, our model attains an 80% success rate, which is a substantial improvement over the 60% achieved by $\pi0$ and remains competitive with the 85% success rate of $\pi0.5$. Most notably, in the Mug Hanging task—which appears to be the most challenging given the baseline performances—HY-Embodied-0.5 demonstrates superior control capabilities, achieving a success rate of 75%. This represents a significant margin of improvement over both $\pi0$ (45%) and $\pi0.5$ (50%). These compelling results suggest that the initial fine-tuning on the extensive 5K-hour UMI dataset, combined with the underlying MoT architecture, successfully equips the model with rich, generalizable representations that effectively transfer to complex, embodiment-specific manipulation tasks following supervised fine-tuning.

# 7 Conclusion

In this report, we propose HY-Embodied-0.5, a strong foundation vision-language model designed for real-world embodied tasks. HY-Embodied-0.5 represents a vital step forward in bridging the divide between general VLMs and the dynamic demands of real-world agents. By pioneering a modality-adaptive Mixture-of-Transformers (MoT) architecture alongside visual latent tokens, the model achieves the fine-grained spatial and visual perception required for physical grounding. Furthermore, its embodied post-training pipeline successfully compresses deep, complex reasoning capabilities into a highly efficient 2B parameter variant tailored for edge deployment. Ultimately, the suite’s state-of-the-art performance across 22 demanding benchmarks and its robust execution in real-world robotic manipulation tasks demonstrate that HY-Embodied-0.5 effectively translates expansive digital intelligence into tangible, physical-world competence. We aim to further explore and bridge the gap between language and action models, ultimately training a real-world brain that is more conducive to complex real-world applications.

## References

[1] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim Alabdulmohsin, Avital Oliver, Piotr Padlewski, Alexey Gritsenko, Mario Lučić, and Neil Houlsby. Patch n’ pack: Navit, a vision transformer for any aspect ratio and resolution. , 2023.

[2] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. , 2020.

[3] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, Wenbin Ge, Zhifang Guo, Qidong Huang, Jie Huang, Fei Huang, Binyuan Hui, Shutong Jiang, Zhaohai Li, Mingsheng Li, Mei Li, Kaixin Li, Zicheng Lin, Junyang Lin, Xuejing Liu, Jiawei Liu, Chenglong Liu, Yang Liu, Dayiheng Liu, Shixuan Liu, Dunjie Lu, Ruilin Luo, Chenxu Lv, Rui Men, Lingchen Meng, Xuancheng Ren, Xingzhang Ren, Sibo Song, Yuchong Sun, Jun Tang, Jianhong Tu, Jianqiang Wan, Peng Wang, Pengfei Wang, Qiuyue Wang, Yuxuan Wang, Tianbao Xie, Yiheng Xu, Haiyang Xu, Jin Xu, Zhibo Yang, Mingkun Yang, Jianxin Yang, An Yang, Bowen Yu, Fei Zhang, Hang Zhang, Xi Zhang, Bo Zheng, Humen Zhong, Jingren Zhou, Fan Zhou, Jing Zhou, Yuanzhi Zhu, and Ke Zhu. Qwen3-vl technical report. , 2025.

[4] Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos, Matthieu Geist, and Olivier Bachem. On-policy distillation of language models: Learning from self-generated mistakes. In *The Twelfth International Conference on Learning Representations*, 2024.

[5] Anthropic. Claude 4 system card: Claude opus 4 and claude sonnet 4. Technical report, Anthropic, May 2025.

[6] Jinze Bai, Shuai Bai, Shusheng Yang, et al. Qwen-vl: A frontier large vision-language model with versatile abilities. , 2023.

[7] Gilad Baruch, Zhuoyuan Chen, Afshin Dehghan, Tal Dimry, Yuri Feigin, Peter Fu, Thomas Gebauer, Brandon Joffe, Daniel Kurz, Arik Schwartz, et al. Arkitscenes: A diverse real-world dataset for 3d indoor scene understanding using mobile rgb-d data. , 2021.

[8] Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, Michael Tschannen, Emanuele Bugliarello, et al. Paligemma: A versatile 3b vlm for transfer. , 2024.

[9] Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Xindong He, Xu Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. In *2025 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*. IEEE, 2025.

[10] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, Jie Lei, Tengyu Ma, Baishan Guo, Arpit Kalla, Markus Marks, Joseph Greer, Meng Wang, Peize Sun, Roman Rädle, Triantafyllos Afouras, Effrosyni Mavroudi, Katherine Xu, Tsung-Han Wu, Yu Zhou, Liliane Momeni, Rishi Hazra, Shuangrui Ding, Sagar Vaze, Francois Porcher, Feng Li, Siyuan Li, Aishwarya Kamath, Ho Kei Cheng, Piotr Dollár, Nikhila Ravi, Kate Saenko, Pengchuan Zhang, and Christoph Feichtenhofer. Sam 3: Segment anything with concepts, 2025.

[11] Kaiyuan Chen, Shuangyu Xie, Zehan Ma, Pannag R Sanketi, and Ken Goldberg. Robo2vlm: Visual question answering from large-scale in-the-wild robot manipulation datasets. , 2025.

[12] Angela Dai, Angel X Chang, Manolis Savva, Maciej Halber, Thomas Funkhouser, and Matthias Nießner. Scannet: Richly-annotated 3d reconstructions of indoor scenes. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 5828–5839, 2017.

[13] Timothée Darcet, Maxime Oquab, Julien Mairal, and Piotr Bojanowski. Vision transformers need registers. , 2023.

[14] DeepSeek-AI, Aixin Liu, et al. Deepseek-v3 technical report. , 2024.

[15] DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. , 645:633–638, 2025.

[16] Matt Deitke, Christopher Clark, Sangho Lee, Rohun Tripathi, Yue Yang, Jae Sung Park, Mohammadreza Salehi, Niklas Muennighoff, Kyle Lo, Luca Soldaini, et al. Molmo and pixmo: Open weights and open data for state-of-the-art vision-language models. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 91–104, 2025.

[17] Mengfei Du, Binhao Wu, Zejun Li, Xuan-Jing Huang, and Zhongyu Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pages 346–355, 2024.

[18] Xingyu Fu, Yushi Hu, Bangzheng Li, Yu Feng, Haoyu Wang, Xudong Lin, Dan Roth, Noah A Smith, Wei-Chiu Ma, and Ranjay Krishna. Blink: Multimodal large language models can see but not perceive. In *European Conference on Computer Vision*, pages 148–166. Springer, 2024.

[19] Google. A new era of intelligence with gemini 3, 2025.

[20] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, et al. Hallusionbench: an advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 14375–14385, 2024.

[21] Xiaomi Embodied Intelligence Team. Mimo-embodied: X-embodied foundation model technical report, 2025.

[22] Xiaoshuai Hao, Yingbo Tang, Lingfeng Zhang, Yanbiao Ma, Yunfeng Diao, Ziyu Jia, Wenbo Ding, Hangjun Ye, and Long Chen. Roboafford++: A generative ai-enhanced dataset for multimodal affordance learning in robotic manipulation and navigation. , 2025.

[23] Yuheng Ji, Huajie Tan, Jiayu Shi, Xiaoshuai Hao, Yuan Zhang, Hengyuan Zhang, Pengwei Wang, Mengdi Zhao, Yao Mu, Pengju An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 1724–1734, 2025.

[24] Nikita Karaev, Yuri Makarov, Jianyuan Wang, Natalia Neverova, Andrea Vedaldi, and Christian Rupprecht. Cotracker3: Simpler and better point tracking by pseudo-labelling real videos. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 6013–6022, 2025.

[25] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. Droid: A large-scale in-the-wild robot manipulation dataset. , 2024.

[26] Kimi Team. Kimi k2.5: Visual agentic intelligence, 2026.

[27] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo, et al. Segment anything. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 4015–4026, 2023.

[28] Alina Kuznetsova, Hassan Rom, Neil Alldrin, Jasper Uijlings, Ivan Krasin, Jordi Pont-Tuset, Shahab Kamali, Stefan Popov, Matteo Malloci, Alexander Kolesnikov, et al. The open images dataset v4: Unified image classification, object detection, and visual relationship detection at scale. , 128(7):1956–1981, 2020.

[29] Jason Lee, Jiafei Duan, Haoquan Fang, Yuquan Deng, Shuo Liu, Boyang Li, Bohan Fang, Jieyu Zhang, Yi Ru Wang, Sangho Lee, et al. Molmoact: Action reasoning models that can reason in space. , 2025.

[30] Dingming Li, Hongxing Li, Zixuan Wang, Yuchen Yan, Hang Zhang, Siqi Chen, Guiyang Hou, Shengpei Jiang, Wenqi Zhang, Yongliang Shen, et al. Viewspatial-bench: Evaluating multi-perspective spatial localization in vision-language models. , 2025.

[31] Hao Li, Ziqin Wang, Zi-han Ding, Shuai Yang, Yilun Chen, Yang Tian, Xiaolin Hu, Tai Wang, Dahua Lin, Feng Zhao, et al. Robointer: A holistic intermediate representation suite towards robotic manipulation. , 2026.

[32] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. In *Proceedings of the Neural Information Processing Systems (NeurIPS)*, 2023.

[33] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12):220102, 2024.

[34] Yuhao Lu, Yixuan Fan, Beixing Deng, Fangfu Liu, Yali Li, and Shengjin Wang. Vl-grasp: a 6-dof interactive grasp policy for language-oriented objects in cluttered indoor scenes. In *2023 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pages 976–983. IEEE, 2023.

[35] Chris Lu, Cong Lu, Robert Tjarko Lange, Jakob Nicolaus Foerster, Jeff Clune, and David Ha. The ai scientist: Towards fully automated open-ended scientific discovery. , 2024.

[36] Yulin Luo, Chun-Kai Fan, Menghang Dong, Jiayu Shi, Mengdi Zhao, Bo-Wen Zhang, Cheng Chi, Jiaming Liu, Gaole Dai, Rongyu Zhang, et al. Robobench: A comprehensive evaluation benchmark for multimodal large language models as embodied brain. , 2025.

[37] Wufei Ma, Haoyu Chen, Guofeng Zhang, Yu-Cheng Chou, Jieneng Chen, Celso de Melo, and Alan Yuille. 3dsrbench: A comprehensive 3d spatial reasoning benchmark. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 6924–6934, 2025.

[38] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In *Proceedings of the IEEE/CVF winter conference on applications of computer vision*, pages 2200–2209, 2021.

[39] Noam Shazeer, Azalia Mirhoseini, Krzysztof Maziarz, Andy Davis, Quoc Le, Geoffrey Hinton, and Jeff Dean. Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. , 2017.

[40] Weixin Liang, Lili Yu, Liang Luo, Srinivasan Iyer, Ning Dong, Chunting Zhou, Gargi Ghosh, Mike Lewis, Wen-tau Yih, Luke Zettlemoyer, and Xi Victoria Lin. Mixture-of-transformers: A sparse and scalable architecture for multi-modal foundation models. , 2024.

[41] Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open x-embodiment: Robotic learning datasets and rt-x models: Open x-embodiment collaboration 0. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 6892–6903. IEEE, 2024.

[42] OpenAI. Gpt-5 technical report. Technical report, OpenAI, August 2025.

[43] Joon Sung Park, Joseph C. O’Brien, Carrie J. Cai, Meredith Ringel Morris, Percy Liang, and Michael S. Bernstein. Generative agents: Interactive simulacra of human behavior. In *Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology*, pages 1–22. ACM, 2023.

[44] Jacob Pfau, William Merrill, and Samuel R. Bowman. Let’s think dot by dot: Hidden computation in transformer language models. , 2024.

[45] Lu Qiu, Yi Chen, Yuying Ge, Yixiao Ge, Ying Shan, and Xihui Liu. Egoplan-bench2: A benchmark for multimodal large language model planning in real-world scenarios. , 2024.

[46] Qwen Team. : Towards native multimodal agents, February 2026.

[47] Arijit Ray, Jiafei Duan, Reuben Tan, Dina Bashkirova, Rose Hendrix, Kiana Ehsani, Aniruddha Kembhavi, Bryan A Plummer, Ranjay Krishna, Kuo-Hao Zeng, et al. Sat: Spatial aptitude training for multimodal language models. , 3, 2024.

[48] xAi. Realworldqa: A benchmark for real-world understanding., 2024.

[49] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. , 2017.

[50] Bytedance Seed. Seed2.0 model card: Towards intelligence frontier for real-world complexity. Technical report, Bytedance, 2025. Technical Report.

[51] Pierre Sermanet, Tianli Ding, Jeffrey Zhao, Fei Xia, Debidatta Dwibedi, Keerthana Gopalakrishnan, Christine Chan, Gabriel Dulac-Arnold, Sharath Maddineni, Nikhil J Joshi, et al. Robovqa: Multimodal long-horizon reasoning for robotics. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 645–652. IEEE, 2024.

[52] Shuai Shao, Zeming Li, Tianyuan Zhang, Chao Peng, Gang Yu, Xiangyu Zhang, Jing Li, and Jian Sun. Objects365: A large-scale, high-quality dataset for object detection. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 8430–8439, 2019.

[53] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. , 2024.

[54] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards vqa models that can read. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 8317–8326, 2019.

[55] Chan Hee Song, Valts Blukis, Jonathan Tremblay, Stephen Tyree, Yu Su, and Stan Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15768–15780, 2025.

[56] Huajie Tan, Enshen Zhou, Zhiyu Li, Yijie Xu, Yuheng Ji, Xiansheng Chen, Cheng Chi, Pengwei Wang, Huizhu Jia, Yulong Ao, et al. Robobrain 2.5: Depth in sight, time in mind. , 2026.

[57] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. , 2025.

[58] Hunyuan Vision Team, Pengyuan Lyu, Xingyu Wan, Gengluo Li, Shangpin Peng, Weinong Wang, Liang Wu, Huawen Shen, Yu Zhou, Canhui Tang, et al. Hunyuanocr technical report. , 2025.

[59] Tencent Hunyuan Team. Hunyuan-1.8b, 2025.

[60] Thinking Machines Lab. On-policy distillation. <https://thinkingmachines.ai/blog/on-policy-distillation/>, Oct 2025.

[61] Shengbang Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Manoj Middepogu, Sai C Akula, Jihan Yang, Shusheng Yang, Adithya Iyer, Xichen Pan, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. , 37:87310–87356, 2024.

[62] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, et al. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. , 2025.

[63] Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, et al. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. , 37:113569–113697, 2024.

[64] Wenqi Wang, Reuben Tan, Pengyue Zhu, Jianwei Yang, Zhengyuan Yang, Lijuan Wang, Andrey Kolobov, Jianfeng Gao, and Boqing Gong. Site: towards spatial intelligence thorough evaluation. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 9058–9069, 2025.

[65] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. , 35:24824–24837, 2022.

[66] Zhiyong Wu, Chengcheng Han, Zichen Ding, Zhenmin Weng, Zhoumianze Liu, Shunyu Yao, Tao Yu, and Lingpeng Kong. : Towards generalist computer agents with self-improvement. , 2024.

[67] Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, et al. Robomind: Benchmark on multi-embodiment intelligence normative data for robot manipulation. , 2024.

[68] Shihan Wu, Xuecheng Liu, Shaoxuan Xie, Pengwei Wang, Xinghang Li, Bowen Yang, Zhe Li, Kai Zhu, Hongyu Wu, Yiheng Liu, et al. Robocoin: An open-sourced bimanual robotic data collection for integrated manipulation. , 2025.

[69] Tianbao Xie, Danyang Zhang, Jixuan Chen, Xiaochuan Li, Siheng Zhao, Ruisheng Cao, Toh Jing Hua, Zhoujun Cheng, Dongchan Shin, Fangyu Lei, Yitao Liu, Yiheng Xu, Shuyan Zhou, Silvio Savarese, Caiming Xiong, Victor Zhong, and Tao Yu. : Benchmarking multimodal agents for open-ended tasks in real computer environments. In *Advances in Neural Information Processing Systems*, volume 37, 2024.

[70] Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything v2. , 37:21875–21911, 2024.

[71] John Yang, Carlos E. Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, and Ofir Press. -agent: Agent-computer interfaces enable automated software engineering. In *Advances in Neural Information Processing Systems*, volume 37, 2024.

[72] Sihan Yang, Runsen Xu, Yiman Xie, Sizhe Yang, Mo Li, Jingli Lin, Chenming Zhu, Xiaochen Chen, Haodong Duan, Xiangyu Yue, et al. Mmsi-bench: A benchmark for multi-image spatial intelligence. , 2025.

[73] Jihan Yang, Shusheng Yang, Anjali W Gupta, Rilyn Han, Li Fei-Fei, and Saining Xie. Thinking in space: How multimodal large language models see, remember, and recall spaces. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 10632–10643, 2025.

[74] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik R Narasimhan, and Yuan Cao. : Synergizing reasoning and acting in language models. In *The Eleventh International Conference on Learning Representations*, 2023.

[75] Chun-Hsiao Yeh, Chenyu Wang, Shengbang Tong, Ta-Ying Cheng, Ruoyu Wang, Tianzhe Chu, Yuexiang Zhai, Yubei Chen, Shenghua Gao, and Yi Ma. Seeing from another perspective: Evaluating multi-view understanding in mllms. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 40, pages 12000–12008, 2026.

[76] Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner, and Angela Dai. Scannet++: A high-fidelity dataset of 3d indoor scenes. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 12–22, 2023.

[77] Baiqiao Yin, Qineng Wang, Pingyue Zhang, Jianshu Zhang, Kangrui Wang, Zihan Wang, Jieyu Zhang, Keshigeyan Chandrasegaran, Han Liu, Ranjay Krishna, et al. Spatial mental modeling from limited views. In *Structural Priors for Vision Workshop at ICCV’25*, 2025.

[78] Licheng Yu, Patrick Poirson, Shan Yang, Alexander C Berg, and Tamara L Berg. Modeling context in referring expressions. In *European conference on computer vision*, pages 69–85. Springer, 2016.

[79] Songsong Yu, Yuxin Chen, Hao Ju, Lianjie Jia, Fuxi Zhang, Shaofei Huang, Yuhan Wu, Rundi Cui, Binghao Ran, Zaibin Zhang, et al. How far are vlms from visual spatial intelligence? a benchmark-driven perspective. , 2025.

[80] Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. , 2024.

[81] Yifu Yuan, Haiqin Cui, Yibin Chen, Zibin Dong, Fei Ni, Longxin Kou, Jinyi Liu, Pengyi Li, Yan Zheng, and Jianye Hao. From seeing to doing: Bridging reasoning and decision for robotic manipulation. , 2025.

[82] Eric Zelikman, Georges Harik, Yijia Shao, Varuna Jayasiri, Nick Haber, and Noah D. Goodman. Quiet-star: Language models can teach themselves to think before speaking. , 2024.

[83] Enshen Zhou, Jingkun An, Cheng Chi, Yi Han, Shanyu Rong, Chi Zhang, Pengwei Wang, Zhongyuan Wang, Tiejun Huang, Lu Sheng, et al. Roborefer: Towards spatial referring with reasoning in vision-language models for robotics. , 2025.

# A Contributors

- **Project Sponsors:** Zhengyou Zhang, Linus, Shunyu Yao

- **Project Supervisor:** Han Hu

- **Project Leader:** Yongming Rao

- **Core Contributors:** Xumin Yu, Zuyan Liu, Ziyi Wang, He Zhang

- **Contributors:** Fangfu Liu, Yani Zhang, Ruowen Zhao, Oran Wang, Yves Liang, Haitao Lin, Minghui Wang, Yubo Dong, Kevin Cheng, Bolin Ni, Rui Huang

# B Visualizations

**Trajectory Prediction under End-Effector Control.**

![](images/b14b074b5ba282d9378c4f4830a6e85014d769218959fb709eba57cb373f3f3f.webp)

Fig.B1: **Example of end-effector trajectory prediction.**

**Trajectory Prediction under Joint Control.**

![](images/b4661d6a8e39a6fbcdaf24808b2901a16a12918d6d098eec1f6e5318a4af85ec.webp)

Fig.B2: **Example of joint-control trajectory prediction.**

**2D Bounding Box Grounding.**

![](images/f090f29eba64d46f7cec30d38d31a05c0481d1e0cb28411d7a7c316c23baa53f.webp)

Fig.B3: **Examples of 2D bounding box grounding.**

**Point-Based Localization.**

![](images/ac995f3bbf51c648f56240d743347146c80e6160f6fc60d2854802fdd4ec5df6.webp)

Fig.B4: **Examples of point-based localization.**

**Metric Reasoning: Distance Estimation.**

![](images/30f7c9f13044056c2953542e3337bc6a7cf1e5b2b361137a3f3a0affb95aefad.webp)

Fig.B5: **Example of distance estimation from multi-frame visual input.**

**Metric Reasoning: Area Estimation.**

![](images/88660c0ee6b9ef1e9e1945b111ebb693a6b6b5eb8cff96072a38947d5a23a53b.webp)

Fig.B6: **Example of room-area estimation.**

**Multi-View Spatial Reasoning.**

![](images/2ceae344b70dae4809f395ed7a8c6c573b7ae5f71d6d4a1604460427e90f224e.webp)

Fig.B7: **Example of multi-view spatial reasoning.**

**Orientation-Aware Spatial Reasoning.**

![](images/06719ef76a7ab03bc935750a98e694f03e203ba18155814464d6763e76553f47.webp)

Fig.B8: **Example of orientation-aware spatial reasoning.**

**Embodied Perception.**

![](images/048d7c2f58e9f77b9523840045992c25ddc1c56d9111f227c4965090372d2762.webp)

Fig.B9: **Examples of embodied perception.**

**Affordance-Aware Localization.**

![](images/db88aad8b968cfdd521b9be756db1700b3fe1d03fcc2780b000f6fd82f731a22.webp)

Fig.B10: **Example of affordance-aware localization.**

**Navigation-Oriented Localization.**

![](images/26450eea035f9a1ca71b73c5135b05871d280b9046a4e879ed2f15795de71b62.webp)

Fig.B11: **Example of navigation-oriented localization.**

**Task Planning Verification.**

![](images/1928455b4a3ce7a545de940eb61a1fbf1b2dba3dd3613ca9263dccd958693d04.webp)

Fig. B12: **Example of task planning verification.**

**Embodied Question Answering.**

![](images/8e9708ea1945e8c63a8fdf39553b9db9168b120865d343b387e8054d93a51a8f.webp)

Fig.B13: **Examples of embodied question answering.**

**Sorting-based Reasoning Task.**

![](images/869e629f30aee30dcb8d62e3c63e8b4add197ee8cefc1df05b787fa9dae9b760.webp)

Fig.B14: **Example of sorting-based reasoning task.**

**Counting-based Reasoning Task.**

![](images/821fa2fa49735266d25a9fb5c2c607ace68fe9334fb4e9733a616484f13e5e47.webp)

Fig.B15: **Example of counting-based reasoning task.**

**General Visual Question Answering Task.**

![](images/21f6440f0e0142e0cf7a2f74cdc53e50088de27cf2291991bf52c5bbf573b020.webp)

Fig. B16: **Examples of general visual question answering tasks.**
