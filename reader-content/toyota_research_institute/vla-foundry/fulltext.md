---
id: toyota_research_institute:vla-foundry
title: VLA Foundry: A Unified Framework for Training Vision-Language-Action Models
source_url: https://arxiv.org/abs/2604.19728v1
source_sha256: ccd7f4cde47f0ff00e0561ed895ac8af37f6b8b8d349c9a7e457913553924785
arxiv_id: 2604.19728
arxiv_version: v1
arxiv_eprint_sha256: e846dd2022306a9bf1038c87b812be81e100d6a2120f66e4cfcd5c65ea150fdf
arxiv_main_tex: main.tex
---
# VLA Foundry: A Unified Framework for Training Vision-Language-Action Models

Jean Mercat, Sedrick Keh, Kushal Arora, Isabella Huang, Paarth Shah, Haruki Nishimura, Shun Iwase, Katherine Liu

2026-12-11

# 1 Introduction

Robotics foundation models are advancing at a rapid pace, with many systems  demonstrating capabilities that would have seemed out of reach just a few years ago. As the frontier moves faster, the tooling required to support rigorous research must keep pace. Many high-impact questions – about data scaling, backbone pretraining, and the interplay between robotics and non-robotics data – require both scale (compute, data, etc.), as well as modular algorithmic infrastructure that allow users full control over different parts of the model and training pipeline. However, most existing codebases have either not been extensively tested at scale , or are largely focused on model releases   and therefore tightly coupled to specific algorithmic decisions, limiting research flexibility.

At the same time, data scarcity remains a fundamental bottleneck in robotics. Robot interaction data is severely constrained relative to data used for language and vision models, especially in diversity and in signal density per token . As robot policies continue to scale, the relative importance of non-robotics data only grows . Despite this data disparity, most open-source VLA frameworks focus narrowly on the action training stage, treating the upstream data recipe as fixed or out-of-scope. Such separation is problematic: data decisions made during LLM and VLM pretraining have direct consequences for downstream robotics performance. Exploring the design space requires a framework that treats the entire pipeline, from pretraining to policy learning, as a single, controllable system.

We developed **VLA Foundry** to address these challenges. VLA Foundry is a unified, open-source framework with a shared data-loading and training stack that spans LLM, VLM, and VLA training in a single codebase, giving practitioners control over the entire pipeline – from backbone pretraining to action-expert fine-tuning. Because every stage shares the same infrastructure, researchers can co-train across modalities, mix datasets, and prototype new architectures without stitching together disparate tools. The framework natively supports pretrained backbones from Hugging Face, and its modular, configuration-driven design lets users swap architectures, data pipelines, and training recipes through simple command-line or YAML changes.

VLA Foundry has the following key features:

- **Full pipeline controllability**, enabling researchers to intervene at any stage of the data and training recipe — from backbone pretraining to action expert fine-tuning — through a shared, configuration-driven interface.

- **Flexible multi-modal training** with probabilistic dataset mixing and dataloaders that support text, image-caption, and robotics data, allowing precise control over the training mixture at every stage.

- **Native Hugging Face integration** facilitates loading of pretrained vision encoder, LLM, and VLM backbones, making benchmarking new architectures straightforward within the same training and evaluation pipeline.

- **Scalable distributed training** built on FSDP2 and cloud-native tooling (AWS SageMaker, S3), supporting multi-node, multi-GPU runs with automatic gradient accumulation, mixed precision, and checkpoint synchronization.

![](images/6a1a37cb8b5dc36e132b84813451304f7eaba22880e9c807487eda26b65b06bb.webp)

Figure 1: VLA Foundry overview. *Unified and Configurable LLM-VLM-VLA Pipeline*: VLA Foundry was designed to enable flexible model composition. For example, users can train an LLM, use the LLM to train a VLM, and use the VLM to train a VLA. *Bootstrap off Pre-trained Models*: VLA Foundry also supports loading off-the-shelf VLMs from Hugging Face. *Pre-trained Open Models*: We release LLM, VLM, and VLA models trained both from scratch and finetuned from open weights under a permissive license at .

# 2 Related Work

## 2.1 LLM/VLM Training Frameworks

Large Language Models (LLMs) form the foundation of modern multimodal systems, providing scalable sequence modeling capabilities, strong linguistic representations, and emergent reasoning abilities. Early work established the effectiveness of the scaling of transformer-based language models while subsequent efforts have largely focused on improving training efficiency, transparency, and reproducibility. Projects such as Megatron-LM , DeepSpeed , and GPT Neox  introduced distributed training strategies that enabled scaling to hundreds of billions of parameters. More recent and accessible open training initiatives, including OpenLM , Olmo , LLM360 , and its follow-up K2 model  emphasize full stack transparency by releasing training data, code, intermediate checkpoints, and logs. Complementary efforts such as FastLLM  provide practical recipes for training competitive models under more constrained compute budgets, while educational repositories such as nanoGPT  and LLMs from scratch  have further lowered the barrier to reproducing end-end-end LLM training pipelines. Dataset frameworks such as DCLM  and FineWeb  provide high quality language datasets. Together, these works highlight a shift towards reproducible and modular LLM training frameworks.

Vision-language model (VLM) frameworks must additionally address cross-modal representation learning and heterogeneous data integration. A common and prominent design pattern in VLMs is to couple a pretrained vision encoder with language model backbone, with intermediate modules responsible for aligning visual and text representations. Frameworks such as OpenFlamingo  operationalize this approach by providing infrastructure for interleaved image-text sequence construction, multimodal batching, and various architecture choices that enable the training of autoregressive VLMs on web-scale data. Similarly, LLaVA  offers a streamlined pipeline for multimodal instruction tuning, including data formatting, visual feature extraction, and supervised fine-tuning stages.

Other frameworks emphasize modularity and composability as first-class design principles. BLIP-2  introduces a modular bridging component (Q-former) that decouples vision and language backbones, allowing each to be reused independently. Prismatic VLMs  extend this idea by explicitly structuring the framework around interchangeable components, enabling controlled experimentation over vision encoders, language models, and training mixtures. InternVL  further demonstrates how such modular designs can be scaled, incorporating large vision encoders and staged alignment strategies within a unified pipeline. Qwen  offers state-of-the-art VLM capabilities in an open-source codebase. Complementing this line of work that primarily focuses on model architecture, dataset frameworks such as DataComp  provide standardized pipelines for construction and evaluating large-scale image-text datasets, addressing a critical bottleneck in reproducible multimodal training.

Across LLM and VLM settings, these frameworks expose several key dimensions of design including data pipelines (e.g. pre-tokenized vs. dynamic processing), model composition (e.g. monolithic vs. modular architectures), and training orchestration (e.g. distribution execution, staged vs joint optimization). As a result, existing systems span a spectrum from highly optimized distributed training backends to more modular, research oriented frameworks that facilitate experimentation with model architecture and data mixtures.

## 2.2 VLA Training Frameworks

In recent years, the open source vision-language-action (VLA) ecosystem has expanded rapidly, moving from a small number of isolated model releases to a broader set of training pipelines, pre-trained checkpoints and reproducible research frameworks. One of the earliest milestones of this shift was OpenVLA which released a 7B-parameter model with a full PyTorch compatible codebase built off Prismatic . Since then, a number of open-source alternatives have emerged. OpenPi provides training and fine-tuning support for Physical Intelligence’s $\pi_0$ model series, with base checkpoints pretrained on more than 10,000 hours of robot data. GR00T pairs a vision-language backbone with a diffusion transformer action head in a dual-system architecture trained on real, simulated, and synthetic data. MolmoAct explores a complementary direction by introducing an “Action Reasoning Model” that reasons in 3D space via depth-aware perception tokens rather than purely language-based action representations.

Beyond individual model development, several efforts have focused on standardization, infrastructure, and reproducibility of the entire VLA pipeline. LeRobot adopts a community-first approach, emphasizing affordable hardware (SO-100/101 arms), integrating dataset collection, training, and deployment across affordable hardware platforms and lowering the barrier to real-world experimentation. They report results on a 450M-parameter model, SmolVLA , which is trained on a single GPU and remains competitive with much larger VLAs on standard benchmarks. VLAb complements LeRobot as a dedicated pretraining library and SmolVLA reproduction kit. VLA-Scratch provides a modular, performance-oriented training stack built on PyTorch FSDP2 with support for multiple VLM backbones (Qwen3-VL, PaliGemma, SmolVLM), heterogeneous dataset co-training, and Hydra-based configuration for rapid experimentation. StarVLA further advances this direction by explicitly decoupling backbone architectures from action heads and supports both VLM backbones (e.g., Qwen-VL) and world-model backbones (e.g., Cosmos) with multiple options for action heads (autoregressive tokens, continuous decoding, and flow-matching), and integrates multiple benchmarks through a unified evaluation interface. Dexbotic takes an experiment-centric approach, adopting a unified PyTorch toolbox with optimized reimplementations of various VLAs across different platforms such as the Franka and SO-101.

# 3 VLA Foundry

**VLA Foundry** is an open-source framework for training LLMs, VLMs, and VLAs within a single codebase. It is designed around end-to-end control of the embodied-model pipeline: the same training loop, data abstractions, and configuration interface extend from language pretraining to vision-language training and action learning. In this sense, VLA Foundry connects capabilities often treated separately across LLM/VLM training frameworks  and VLA frameworks . For robotics, this unified stack makes it practical to build and scale VLA systems while exploring new training recipes, architectures, and data mixtures. It supports both pre-training from scratch or initialization from pretrained Hugging Face backbones without requiring users to switch codebases across stages. An accompanying tutorial illustrates the full LLM$\rightarrow$VLM$\rightarrow$VLA training path from scratch[^1].

In this section we present the key elements of the VLA Foundry framework that we believe make it a useful tool for policy pretraining research and experimentation.

## 3.1 Design Principles

VLA Foundry is designed around four principles. We state them here; Section 3.2 shows how the architecture embodies each, and Appendix 6 gives the full reference.

1.  **Modularity and Composability** – Components plug together rather than being baked into the training code. Models, data pipelines, encoders, and loss handlers are instantiated by name from a YAML-based configuration system that supports nested includes, so presets can be composed, locally overridden, and reused across experiments; swapping a vision encoder, a language backbone, or an entire model type is a single command-line change.

2.  **Hackability and Interoperability** – Any component can be extended or replaced without touching the rest of the system. We avoid heavy framework wrappers (PyTorch Lightning, Hugging Face Trainer) and keep the training loop thin with parallelism primitives exposed rather than hidden, so users are not locked into a particular stack and can extend the framework with new modeling architectures or distributed-training paradigms as they emerge.

3.  **Performance** – VLA Foundry targets researchers with moderate to medium-scale compute. Training throughput has been benchmarked across LLM, VLM, and VLA stages up to 128 GPUs across 16 nodes.

4.  **Reproducibility** – Runs are repeatable at a given configuration. We rely on deterministic per-rank RNG seeding, dataloader state checkpointing for exact restarts, and immutable frozen dataclasses that prevent hidden configuration changes at runtime.

## 3.2 Framework

VLA Foundry’s architecture has four layers: a YAML-based configuration system backed by frozen dataclasses, a registry that makes models and data pipelines pluggable, modality-specific preprocessing and dataloading, and a model-agnostic training loop. The remainder of this section walks through each; Appendix 6.1 gives the full reference.

### 3.2.1 Modular Configuration System

VLA Foundry’s modularity and composability is ensured by our configuration system. We base it on Draccus : every parameter is declared in a dataclass and can be overridden by a YAML preset or a command-line argument, in increasing order of priority. Presets themselves are composable – a YAML file can inherit from others, so experiments are expressed by combining building blocks rather than by duplicating them. Parameters shared across modules (e.g., hidden dimensions, sequence lengths) are resolved once and propagated through the dataclass tree preventing silent cross-module mismatches. Configuration dataclasses are frozen to avoid run-time configuration changes that easily result in discrepancies between configuration files, logs, and runtime. See Appendix 6.1.2 for details and a worked example.

### 3.2.2 Extending the Framework

VLA Foundry is designed to be hackable and extensible. Adding a model that fits an existing model type (LLM, VLM, or DP-VLA) requires only a parameter dataclass and a factory function, registered by name at import time; the model type’s *batch handler* – which owns batching, loss construction, and output reduction – is shared, and a single training loop drives all model types. A new batch handler is needed only when introducing a new training paradigm. Adding a dataset follows a similar pattern. Raw data is converted to WebDataset  tar shards through a per-modality preprocessing stage. Preprocessing runs in parallel with Ray  and emits both training shards and the per-dataset statistics needed for normalization at training time. The dataloading pipeline itself is an ordered composition of small stages that users extend or reorder independently from the training loop. Dataloader can be mixed and each dataset contributes its own shards, statistics, and modalities with weighted dataset proportions.

### 3.2.3 Robotics Data Handling

Robotics data carries structure beyond what text and image-caption pipelines handle. Normalization is known to require careful handling in multi-dataset robotics training ; our `RoboticsNormalizer` supports global and per-timestep schemes, including percentile-based variants. Statistics can be merged across datasets. For percentile estimation and merging, we use t-digest . Actions may be represented in absolute world-frame coordinates or relative to an anchor end effector pose, with rotations in the 6D continuous format  and relative poses composed in SE(3). Actions are chunked  in a configurable window of past and future time steps around an anchor: the future portion supervises the model, the past portion is available as input. Proprioceptive observations are causally restricted to past and current time steps. See Appendix 6.2.

### 3.2.4 Training Performance

The training loop supports the standard levers for scaling distributed training – FSDP (with optional CPU offloading), mixed precision, gradient checkpointing, `torch.compile`, and gradient accumulation. See Appendix 6.1.1. Figure 2 shows the training throughput across the different stages of our pipeline (LLM, VLM, and VLA). We used a 1.2 billion parameter language model, add a 86 million parameter ViT for the VLM and add a 325 million parameter transformer action head for the VLA. For the LLM, we used a sequence length of 2048 tokens with padding if needed. For the VLM, each image is represented with 64 tokens and the caption inputs are variable lengths but for consistency, we chose a total length of 256 tokens, truncated and padded sequences as needed. For the VLA, the model encodes 8 images from different cameras and timesteps, producing 512 tokens and a short task description. We pad VLA sequences dynamically and the average sequence length is 549 tokens. At this model scale, each GPU can hold the full model weights during training thus FSDP doesn’t offer an advantage, and even shows weaker scaling for the VLM.

![](images/9a92a47cebdc81a7a7d4a1855e03fff2ee5f337680d24ba6a323f433435bca4c.webp)

Figure 2: Throughput scaling as the number of GPU nodes is increased for the LLM, VLM, and VLA with either DDP or FSDP parallelization. Tests were done through Sagemaker on P5 nodes of 8 Nvidia H100 GPUs each. See section 4 for details about the models.

## 3.3 Evaluation

VLA Foundry supports evaluation on `lbm_eval_oss`, the open-source release of the <span class="smallcaps">LBM</span> simulation benchmark . The `lbm_eval_oss` framework is a challenging benchmark that uses the high fidelity Drake physics engine to model the robots and scene dynamics. It defines 49 tasks to measure the performance of table top bimanual manipulation policies. Users can compare their own trained policies against the released checkpoints under a shared protocol. We ship the simulator as a Docker image, sidestepping platform-specific build and dependency issues across user environments. A simple dashboard lets users manage evaluation experiments, view rollout videos, and plot results as they accumulate.

Additionally, we provide rigorous statistical analysis via STEP  to compare success rates of multiple policies. Following , the dashboard has violin plots for Bayesian estimates of individual success rates, with Compact Letter Display (CLD)  attached for comparison. Policies not sharing any CLD alphabet are significantly different at 5% family-wise error rate (FWER). Notably, our statistical framework lets the user base decisions on intermediate comparisons, as results are gathered. The user can decide to stop an evaluation early to save time, or to collect more rollouts than initially planned to seek higher statistical power. Such a practice would constitute harmful “p-hacking”  for standard statistical tests such as Barnard’s test . More details can be found in prior work ; we include our general design principles and suggested best practices as documentation in the dashboard. In particular, when concatenating results over multiple tasks for aggregate comparison, we balance the per-task sample size for each policy to ensure that the aggregate represents an unbiased estimate of the policy’s equally-weighted multi-task performance. For instance, if some Model A has $[50, 49, 50, 50]$ rollouts across 4 tasks, where the second task is missing one rollout, the results are truncated to $[49, 49, 49, 49]$ before aggregation. Therefore, Model A’s aggregated performance is computed by 196 rollouts instead of 199 before it is fed to STEP for comparison. We note that this unbiased aggregation was not strictly enforced in the prior work . Our results as well as those from  are included in the dashboard so that users can compare their own experiments with the reported numbers from the released checkpoints.

# 4 <span class="smallcaps">Foundry-VLA-1.7B</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>

Having described the framework itself, we now turn to two applications. We release two VLA models types alongside this report. Each showcase different capabilities of the VLA Foundry pipeline:

- **<span class="smallcaps">Foundry-VLA-1.7B</span>** – trained fully from scratch along the LLM$\rightarrow$VLM$\rightarrow$VLA pipeline, demonstrating end-to-end controllability over the training recipe.

- **<span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>** – trained on top of a pretrained Qwen3-VL 2B backbone, showing that the same codebase efficiently supports the traditional VLM$\rightarrow$VLA recipe and that a stronger/larger VLM backbone translates into a more capable VLA.

Both models share the same action expert architecture (Section 4.1). Section 4.1 walks through the from-scratch pipeline, Section 4.2 describes the Qwen3-based model, and Section 4.3 reports simulation results, including ablations over multi-task vs. single-task training as well as sim-only and real-only subsets.

## 4.1 <span class="smallcaps">Foundry-VLA-1.7B</span>: Training From Scratch

<span class="smallcaps">Foundry-VLA-1.7B</span> is our end-to-end demonstration of VLA Foundry’s full-pipeline controllability. We first train a language model (LLM), extend it to a vision-language model (VLM), and finally adapt it into a vision-language-action (VLA) model (Figure 1). We release the intermediate <span class="smallcaps">Foundry-LLM-1.2B</span> and <span class="smallcaps">Foundry-VLM-1.3B</span> checkpoints in addition to <span class="smallcaps">Foundry-VLA-1.7B</span> so that the community can reproduce or modify any stage of the pipeline[^2].

#### **LLM training**

We used a standard transformer architecture  to define a 1.2 billion parameter model with a hidden dimension of 2048, 24 layers, and 16 heads. Note that, following the convention , we discount the additional 200 million parameters of the embedding layers.

The model was trained on 500 million samples (or 1 trillion tokens) from the openly available DCLM  dataset with a sequence length of 2048. Text was tokenized with the processor `HuggingFaceTB/SmolVLM2-256M-Video-Instruct`, which has a vocabulary size of 49,280. We used a warmup-stable-decay learning rate schedule . The model and its full set of configuration parameters is available on HuggingFace[^2]. Table 1 shows results of this model on standard benchmarks before the learning rate decay phase and after the full training. Note the lack of instruction tuning and the size of the model keep it close to random chance on difficult benchmarks such as MMLU; however, we see good results well above random chance on easier benchmarks.

| **Model** | **HS** | **MMLU** | **ARC-e** | **ARC-c** | **PIQA** | **WG** | **OBQA** | **BoolQ** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Foundry-LLM-1.2B</span> (800B tokens) | 64.3 | 26.0 | 70.3 | 37.0 | 75.8 | 60.9 | 40.0 | 63.2 |
| <span class="smallcaps">Foundry-LLM-1.2B</span> (1T tokens) | 66.7 | 26.6 | 71.7 | 39.3 | 77.5 | 62.6 | 40.8 | 65.4 |

Table 1: LLM evaluation results on multiple-choice reasoning benchmarks. HS = HellaSwag, WG = WinoGrande, OBQA = OpenBookQA. See descriptions, references, and terms of use in Appendix 8.2.

#### **VLM training**

We add a 86 million parameter randomly initialized vision transformer (ViT) , with a similar architecture as CLIP , to encode ($224\times224$) input images. A pixel-shuffle , operation is used as pooling to reduce the sequence length of the image. We assemble the ViT and pooling with the previously pre-trained 1.2B LLM at 800B tokens of training – before the learning rate cooldown, following recommendations from . The VLM is trained with 200M samples of the openly available DataCompDR-1B  [^3]. Our results are reported in Table 2 as evidence of end-to-end training functionality rather than as a claim of optimal performance. We also include qualitative examples in Figure 3.

Although in this instance we use a randomly initialized ViT and the in-house LLM, both could instead be replaced by off-the-shelf pre-trained components such as SigLIP  or DINO  which would likely lead to improved model performance. Alternatively, the VLM itself can take advantage of pre-trained backbones such as PaliGemma2  or Qwen3-VL ; this is precisely the route we take for <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> in Section 4.2. Here we show that VLA Foundry supports all stages of training and can produce a functional VLM backbone, giving full control to users to experiment with known training data and procedures, modify architectures, and train or fine-tune any part of the model.

| **Model** | **BLEU-1** | **BLEU-2** | **BLEU-3** | **BLEU-4** | **ROUGE_L** | **CIDEr** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Foundry-VLM-1.3B</span> 165M | 57.25 | 37.12 | 23.23 | 14.44 | 37.13 | 50.17 |
| <span class="smallcaps">Foundry-VLM-1.3B</span> 200M | 58.64 | 38.62 | 24.49 | 15.57 | 38.17 | 55.14 |

Table 2: COCO_VAL captioning evaluation. BLEU-n: Measures n-gram overlap between the generated caption and the references, ROUGE-L: Measures longest common subsequences, CIDEr: Measures weighted n-gram similarity (with n=1-4) so distinctive, informative phrases count more than common ones.

![](images/3ae9247e1439b30b8221fcdf1b4c53abcb4310519cbb28d52d255721cebc4c1b.webp)

Figure 3: VLM 1.1B caption-only model predictions (greedy decoding). The model uses normalized, 224<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math>224 input images to generate the captions. Images were sampled from the authors’ phones (+ logo) to avoid any contamination.

#### **VLA training**

We define the VLA architecture on top of the previous VLM (Figure 4). To extend the VLM architecture to to predict robot actions, we begin by adding a new *observation* token to the LLM vocabulary. The VLM input sequence is composed of images and a text describing a task as well as the new observation token, in that order. The embedded sequence that is fed to the LLM part of the VLM is composed of the concatenated embedded image patches from multiple images, embedded text tokens, and the embedded observation token. The hidden features of the last $N$ (in our experiments, 4) layers of the VLM matching the observation token are used to condition a flow transformer that denoises an action sequence. This action head is a 325 million parameter transformer with the same architecture as the LLM (except a vocabulary size of 0). Its input sequence is composed of the concatenated hidden features from the VLM, optionally, the proprioception encoded with a linear layer and the noised action sequence also encoded by a linear layer, in that order. The output action sequence is trained with the flow-matching objective . We denote this model <span class="smallcaps">Foundry-VLA-1.7B</span>.

![](images/7aa67960d846f112f01e09eb658f32ab7fdd66ae922190e097c35197d003eb6c.webp)

Figure 4: <span class="smallcaps">Foundry-VLA-1.7B</span> architecture. Four images over two timesteps each are fed into the same ViT image encoder. For each of the 8 images, the result is pooled with “pixel-shuffle”  (see appendix 8.4) and projected into the embedding space of the LLM. An additional observation token is appended to the sequence. The LLM embedding of the last layer matching this token is passed to a flow transformer with a noised action sequence. The flow transformer outputs the predicted denoising direction.

We train <span class="smallcaps">Foundry-VLA-1.7B</span> models on a data mixtures consisting of both simulated and real teleoperated demonstrations from stationary bimanual manipulation stations described in our previous work <span class="smallcaps">LBM</span> . The data mix features 42 tasks in simulation and 361 tasks in the real world; 39 tasks are replicated in both real and simulation with copies of the stations and manipulands. Unlike our previous work we do not train on open-sourced data such as OXE  or data collected with a universal manipulation device (UMI) . Further details regarding the dataset, including number of episodes per benchmark task and differences from the dataset of <span class="smallcaps">LBM</span>, can be found in Section 8.6. Unless otherwise noted, <span class="smallcaps">Foundry-VLA-1.7B</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> are trained on a multi-task mixture of both real and simulation data[^4]. We additionally train multi-task variants of <span class="smallcaps">Foundry-VLA-1.7B</span> on simulation-only and real-only subsets, yielding <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> and <span class="smallcaps">Foundry-VLA-1.7B-MT-real</span> respectively; these are used for the ablations in Section 4.3.

## 4.2 <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>: Leveraging a Strong VLM Backbone

A key design principle of VLA Foundry is that architectural components can be swapped with minimal effort. To exercise this, we also train a VLA with the pretrained Qwen3-VL 2B model  as backbone. We reuse the same architecture as <span class="smallcaps">Foundry-VLA-1.7B</span> for the action flow transformer and train on the full real and simulated data mixture. We denote this model <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>.

The performance of <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> demonstrates that a stronger and larger VLM backbone yields stronger VLA performance: <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> improves over <span class="smallcaps">Foundry-VLA-1.7B</span> on the shared simulation benchmark and outperforms our prior closed-source multi-task <span class="smallcaps">LBM</span> policy in a statistically significant manner by more than 20 percentage points (Figure 5). Moreover, we show that the traditional VLM$\rightarrow$VLA recipe can be reproduced efficiently inside VLA Foundry, on the same training loop, dataloader, and preprocessing pipeline used for the from-scratch run, so practitioners do not need a separate training stack to adopt off-the-shelf backbones.

## 4.3 Simulation Evaluation Results

![](images/f7f7f7c489164bbfc54f785e497eef89c408e11e4cbbc56cce6da1fdd53d434e.webp)

Figure 5: We compare our multi-task models—<span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span>, <span class="smallcaps">Foundry-VLA-1.7B</span>-<span class="smallcaps">full</span>, and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>—against the <span class="smallcaps">LBM-MT</span>  multi-task model on a set of seen tasks in `lbm_eval_cs`. In aggregate, <span class="smallcaps">LBM-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> are on par, while <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> far outperforms the rest. Note that here only <span class="smallcaps">Foundry-VLA-1.7B</span>-<span class="smallcaps">full</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> share the same exact robot training data; for more details refer to Section 4.3.1.

In line with LBM , we evaluate our models on a set of 16 simulation tasks (see Figure 6) seen at training time, as well as 3 simulation tasks held out from training[^5], and compare performance with the statistical analysis tools introduced in Section 3.3. The tasks in the benchmark vary in complexity and manipulation modes: PutKiwiInCenterOfTable is a simple pick-and-place task, PutRedBellPepperInBin requires one arm to place the bell pepper onto the shelf and the other arm to retrieve the item and place it in the bin, TurnCupUpsideDown requires only one arm but uses a wider range of motion especially in end effector rotations, and PushCoasterToMug requires non-prehensile manipulation. We evaluate on both the closed-source benchmark `lbm_eval_cs` from which results were reported in  and the later open-sourced version `lbm_eval_oss` . Due to updates between the two versions, policy performance can vary substantially, as `lbm_eval_oss` can be considered a distribution-shifted version of the former; a comparison between model performance on the closed-source evaluation and the open-sourced evaluation on selected checkpoints is provided in Figure 11. For brevity, we use the following notation:

- **CS**: closed-source; the simulation environment used in ; it is largely the same used for data collection

- **OSS**: open-source software; the simulation environment that is openly accessible from 

- **ST**: single-task; the model is trained and evaluated on the same task

- **MT**: multi-task; the model is trained on multiple tasks (can be simulation, real, or both)

- **FT**: multi-task finetuned: a multi-task checkpoint that is finetuned on a specific evaluation task

For both ST and FT, each task is evaluated with a specific set of model weights while MT models are evaluated on all the tasks with the same weights. All experiments are done with an evaluation budget of 200 rollout episodes[^6]. Note that some simulation seeds can also result in immediate, default successes; the raw data to produce the violin plots is included in the codebase.

In the following sections, we first compare models trained in VLA Foundry to <span class="smallcaps">LBM</span> on the closed source simulator. We then compare ST, MT, and FT training results for <span class="smallcaps">Foundry-VLA-1.7B</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> on seen and unseen tasks. For details of the violin plots and the CLD letters, refer to Section 3.3. Additional results can be found in Section 9.

![](images/903fb25d83875d69e6385ae08030fd9dcff658faf069d95d94308506dea4e1a6.webp)

Figure 6: Overview of seen simulation evaluation tasks. The `lbm_eval_oss` task suite spans tasks that require different qualities of manipulation capabilities: from pick-and-place to non-prehensile manipulation to bimanual coordination. Here, we show a single still from about the midpoint of a successful rollout from <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>. Video versions of these images can be found at . We note that the images here build on top of , where we re-light and re-render the Meshcat scenes at the desired frame rate from rollouts using Blender’s Cycles after filtering out station geometry such as the external camera mounts, and table base for visual clarity; a representative example of sensor measurements actually used for model inference can be seen in Figure 16. For a comparable figure of failed rollouts, refer to Figure 14.

### 4.3.1 Comparison with <span class="smallcaps">LBM</span>

First, we compare our results with <span class="smallcaps">LBM</span>, a multi-task model from previous work . <span class="smallcaps">LBM</span> is a 566 million parameter model that is composed of a pre-trained CLIP model for text and image embedding and a diffusion transformer head; in contrast to <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B</span>, the <span class="smallcaps">LBM</span> action head architecture utilizes cross-attention for the diffusion conditioning. Additionally, the <span class="smallcaps">LBM</span> model uses all camera images, zero padding when cameras are not present in certain data, whereas <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B</span> use only the two wrist camera and two external camera images shared between the different simulation stations.

Figure 5 compares <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>, <span class="smallcaps">Foundry-VLA-1.7B</span>, and <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> multi-task against <span class="smallcaps">LBM</span> multi-task on `lbm_eval_cs`. In aggregate, <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> outperforms multi-task <span class="smallcaps">LBM</span> in terms of task success by a wide margin, while <span class="smallcaps">LBM</span> and <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> are statistically on par with each other. <span class="smallcaps">Foundry-VLA-1.7B</span> is the worst of the four models considered. Section 4.3.3 includes further evaluation and discussion on the effect of data recipes in the context of <span class="smallcaps">Foundry-VLA-1.7B</span>.

### 4.3.2 Training Stage Comparisons

Figure 7 (a) shows the results of <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> at different training stages: direct single-task training, multi-task training, and multi-task finetuned on each task. After multi-task training on the simulation and real data, the <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> model shows better performance than the single task training regime; finetuning the multi-task model on single seen tasks further improves performance in aggregate.\
Figure 7 (b) shows the same results from <span class="smallcaps">Foundry-VLA-1.7B</span>. We see that while for some tasks such as `Apple:Bowl `$\rightarrow$` Bin` the finetuned model outperforms the single task model, the opposite is true for other tasks such as `Stack Plates:Rack `$\rightarrow$` Table`; in aggregate, the multi-task training and finetuning are statistically worse than the single task model.

![](images/3a2e1af32b81f5f55f08c651381ce00be0863001b7d9527def219fc2ae4930ab.webp)

Figure 7a: <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> model series

![](images/377908999d68c6cd381a71dedc014f28cff16f85e7e3abbfa2386c9f09a87082.webp)

Figure 7b: <span class="smallcaps">Foundry-VLA-1.7B</span> model series

Figure 7: Simulation results on `lbm_eval_oss` (seen tasks). Aggregate performance increases from ST to MT to FT for the <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> series; <span class="smallcaps">Foundry-VLA-1.7B</span> performance is more mixed; the MT and FT variants are statistically worse than the ST.

Figure 8 shows the same models but evaluated on the 3 held-out tasks that are not part of the multi-task dataset. In both multi-task models, we observe some small amount of zero-shot generalization. However, while finetuning the multi-task <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> model results in better performance than the single task variant in aggregate, the same is not true for <span class="smallcaps">Foundry-VLA-1.7B</span>. These results are consistent with the hypothesis that stronger backbones can result in improved policy outcomes.

![](images/5a1ce210da8c7ba25b7f02ce8312711f54881436c3585ec04b27247ca76ce964.webp)

Figure 8a: <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> model series

![](images/d0cd01a406a71ba39887e5413c7a8a8005c7a36277d5234a1daa479daeb6e80e.webp)

Figure 8b: <span class="smallcaps">Foundry-VLA-1.7B</span> model series

Figure 8: Simulation results on `lbm_eval_oss` (unseen tasks). Both <span class="smallcaps">Foundry-VLA-1.7B</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> demonstrate non-zero success rates 0-shot from real training to simulated evaluation.

### 4.3.3 Data Subset Comparisons

To isolate the contribution of each data source, we additionally compare the results of training <span class="smallcaps">Foundry-VLA-1.7B</span> on three subsets of data: simulation only, real robot only, and both combined. Simulation results of multi-task models trained on each of the 3 subsets are given in Figure 9. All three models were trained for the same amount of compute but different amounts of data, i.e., the simulation only model was trained on more epochs of the same data. As expected the real-only training shows almost 0% success rate because the simulation environment is out of its training distribution. Similar to Figure 5, the simulation only variant <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> performs the best in aggregate. The number of episodes used to finetune the seen tasks can be found in Table 6. Potential hypotheseses for the slightly worse performance compared to <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> include model undertraining or the representational power of the model being split between real and simulated tasks; we leave further investigation to future work.

![](images/be49c10765701e6cd24df1b04cd4cce33edbb534d8d6cd327833dfcad2389505.webp)

Figure 9: Simulation results of our three multitask <span class="smallcaps">Foundry-VLA-1.7B</span> variants: trained on simulated data <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span>, real data <span class="smallcaps">Foundry-VLA-1.7B-MT-real</span>, and both combined <span class="smallcaps">Foundry-VLA-1.7B-MT</span>.

# 5 Conclusions

#### **Limitations**

This initial release reflects deliberate choices in scope rather than framework constraints. Our reported evaluation is restricted to closed-loop LBM simulation on a narrow slice of embodiments, and we do not yet include real-hardware numbers; VLA Foundry’s shared evaluation and dataloader abstractions are designed so that additional simulation suites (e.g., LIBERO, SimplerEnv, RoboCasa), new embodiments, and on-robot evaluation can be added without touching the core training stack. All experiments in this report use a flow-matching action head; while additional heads such as a diffusion policy are already implemented in the codebase, the action head is a modular component and integrating further variants – for example, autoregressive discrete action tokenizations – requires only a new head module rather than changes to the training loop or data pipeline. Finally, although VLA Foundry exposes the full LLM–VLM–VLA pipeline with probabilistic multi-modal mixing, we do not yet characterize optimal data recipes across stages, nor do we address safety, alignment, or failure-mode detection for embodied agents. We view these as open research directions that VLA Foundry is well-positioned to enable, and we invite the community to build on it to explore them.

#### **Conclusion**

In this technical report, we introduced **VLA Foundry**, an open-source framework that unifies LLM, VLM, and VLA training within a single codebase. The framework provides end-to-end control over the embodied-model pipeline – from language pretraining through action learning – with shared abstractions for data, configuration, training, and evaluation. Alongside the framework, we released two model types: <span class="smallcaps">Foundry-VLA-1.7B</span>, trained fully from scratch through the LLM$\rightarrow$VLM$\rightarrow$VLA pipeline, and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>, built on a pretrained Qwen3-VL backbone with the same action head and training recipe. On closed-loop LBM evaluation, <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> is statistically on par with our prior closed-source LBM performance over our 16-tasks benchmark. <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> outperforms both models with a wide margin of 23 percentage points on average. We demonstrated that VLA Foundry can be used to build VLAs both from-scratch and starting with a pretrained-backbone model. Together with the released checkpoints, the statistical comparison dashboard, and integration of `lbm_eval_oss`, VLA Foundry’s unified LLM–VLM–VLA stack enables the community to explore the design space that connects these stages – training recipes, multi-modal data mixing, fusion architectures – within a single codebase. We hope these tools will serve the community and that the community will contribute to their improvements.

## 5.1 Acknowledgements

VLA Foundry would not be possible without the support of multiple teams and individuals at TRI.

Max Bajracharya managed the VLA team and provided guidance throughout the project.

Mark Zolotas and Tim Chu provided feedback in various stages of the project and contributed quality-of-life improvements to the general infrastructure. We also thank Aykut Onol, Mengchao Zhang, Mark Zolotas, Naveen Kuppuswamy, and Sunny Sun for testing early versions of VLA Foundry on new embodiments. Ian McMahon and Jeremy Nimmer provided support for simulation evaluation. Andrew Beaulieu provided feedback to VLA Foundry and helped coordinate efforts with the TRI team in Cambridge.

Rishi Shah implemented small bugfixes and quality-of-life improvements, and helped test out VLA Foundry on various sim and hardware environments.

Richard Cheng, Chen Zou, Shanmuga Harikumar, Daiki Mori, Yukinori Kurahashi, and Takahiro Yamazaki provided support for testing VLA foundry on new simulation and mobile hardware environments.

Chen Xu and Swati Gupta helped in early versions of our diffusion implementation. Pooja Kabra, Nagarjun Vinukonda, and David Berkowitz provided additional engineering support. We also thank Rhythm Syed, Jose Barreiros, Krishnan Srinivasan, and Blake Wulfe for support in various stages of the project.

Satya Kotari provided compute infrastructure and AWS support.

Nicholas Pfaff provided advice and code for rendering simulation rollouts.

Finally, we thank our robot teachers – Emma Dixon, Christopher Rodriguez, Derrick Seale, and Rudy Bravo for helping validate VLA Foundry on hardware. We also thank Patrick Miller and Masha Itkina for coordinating our data collection efforts.

## 5.2 Disclaimers

Parts of the initial draft of the repo were taken from OpenLM . Parts of the ViT implementation were taken from nanoVLM .\
The VLA Foundry codebase contains some code generated by LLMs.

# 6 VLA Foundry – Detailed Reference

This appendix expands on the description of VLA Foundry in Section 3. Section 6.1 covers the core framework internals (configuration system, registry, dataloading, dataset mixing, and preprocessing) with representative code and configuration snippets alongside each description, and Section 6.2 covers robotics-specific utilities (normalization, action representations, sampling windows, and proprioception).

## 6.1 Framework Internals

### 6.1.1 Model Training Loop

Training in VLA Foundry is done in a single training loop that is shared across every model stage in the pipeline: LLM pretraining, VLM pretraining, and VLA fine-tuning. VLA Foundry takes a data-centered approach. It expresses training budgets as a number of samples instead of a number of steps, so that runs at different batch sizes or GPU counts remain directly comparable.

The training loop is deliberately model-agnostic. Unpacking a batch into inputs and targets, masking the loss, and reducing model outputs to a scalar is attached to each model class rather than baked into the loop, so the same training pathway drives an LLM learning from raw text, a VLM learning from image–caption pairs, and a VLA learning to denoise actions. The loop composes cleanly with the distributed training primitives users expect: FSDP with optional CPU offloading, mixed-precision execution, gradient accumulation, gradient checkpointing, `torch.compile`, and exponential moving average of weights.

### 6.1.2 Config System and Argument Parsing

We use `draccus`  to parse arguments. At the most basic level, arguments are supplied as command-line flags. Optionally, to avoid manually typing many flags, users can supply `--config_path` and point to a YAML file with nested parameters, and YAML files themselves can be nested with the `include` keyword.

Configurations follow a three-level precedence: command-line arguments override YAML preset files, which override dataclass defaults. Parameters are organized hierarchically and any field can be overridden at arbitrary nesting depth. To give a concrete example, consider the command `python main.py --config_path config.yaml --model.hidden_dim=1024`. Here, the order of priority would be (1) the CLI flag `--model.hidden_dim=1024`, (2) the `hidden_dim` in `config.yaml`, (3) \[if it exists\] the `hidden_dim` in any nested `include` file, (4) the default values defined within the code.

A `--resolve_configs` flag prints the complete merged configuration and generates a YAML, letting users verify exactly what will run. A minimal example of a nested YAML configuration, invoked with `python main.py --config_path config.yaml`, is shown below.

``` yaml
# config.yaml
  model:
    include: vla_foundry/config_presets/models/transformer_11m.yaml
    hidden_dim: 2048  # overrides the preset value
    vit:
      include: vla_foundry/config_presets/models/vit_paligemma.yaml
  hparams:
    lr: 1e-4
    global_batch_size: 256
    per_gpu_batch_size: 8
    precision: amp_bfloat16
```

### 6.1.3 Dataset and Model Registry

The `--model` and `--dataset` arguments have a special keyword called `type`. The `--model.type` and `--data.type` arguments select which parameter class and model or data pipeline to instantiate at runtime. Each model is registered via a `@register_model` decorator on its factory function, and the same pattern applies to datasets.

This means that adding a new model to VLA Foundry requires only two things: a frozen dataclass defining its hyperparameters, and a factory function decorated with `@register_model`. No central configuration file needs to be modified. At runtime, `create_model()` looks up the registry by `model.type` and dispatches to the correct factory. Each model selects a `BatchHandler` – typically one of the shared handlers defined per modality or model type (LLM, VLM, and DP-VLA) – which encapsulates batching, loss construction, and output reduction, and keeps the main training loop model-agnostic. Entirely new training paradigms can register an additional handler via `@register_batch_handler`. Registering a new model looks like:

``` python
# This can be accessed with `--model.type = diffusion_policy`
  class DiffusionPolicy(self, [...]):
     # Implementation here

  @register_model("diffusion_policy")
  def create_diffusion_policy(model_params: ModelParams, load_pretrained: bool = True):
      vision_language_backbone = get_vision_language_backbone(
          model_params.vision_language_backbone, load_pretrained
      )
      transformer = create_model(model_params.transformer, load_pretrained)
      noise_scheduler = create_noise_scheduler(model_params)
      return DiffusionPolicy(model_params, vision_language_backbone, transformer, noise_scheduler)
```

### 6.1.4 Dataloading

We use WebDatasets for dataloading and store the data in tar shards. Within each tar file, each sample is distinguished by its unique prefix. The structure of the directory is shown below. This structure is designed to be extensible, where new fields can be added easily if necessary. For instance, if we want to include depth images, we can do this by adding `unique_name_1_depth1.jpg`. The flexibility of our data format also allows us to extend to other modalities such as video.

The data processing pipeline steps are defined separately for each modality. Currently, the data modalities supported are text, caption (text+image), and robotics (text+image+action). The steps of the WebDataset pipeline are defined sequentially, and notably support both WebDataset built-in functions (e.g., `wds.split_by_node`) and user-defined functions that can be composed freely. This is especially useful for the robotics processing detailed in Section 6.2. An example pipeline for an image-caption dataset follows; the same composition pattern is used for text and robotics pipelines, with different per-modality steps.

``` python
pipeline = [
    wds.SimpleShardList(datastring),
    deterministic_shuffle(
        bufsize=self.data_params.shuffle_buffer_size,
        initial=self.data_params.shuffle_initial,
        seed=self.data_params.seed,
        epoch=checkpoint_num,
    ),
    wds.split_by_node,
    wds.split_by_worker,
    wds.tarfile_to_samples(handler=log_and_continue),
    wds.decode("pilrgb", handler=log_and_continue),
    wds.select(filter_no_caption_or_no_image),
    wds.map(
        lambda sample: self.augmentations.apply_transforms(sample),
        handler=log_and_continue,
    ),
    wds.rename(image="jpg;png;jpeg;webp", text="txt"),
    wds.map(lambda sample: {**sample, "text": "<image> " + sample["text"]}),
    wds.batched(self.batch_size, partial=False),
    wds.map(
        lambda sample: self.processor(
            images=sample["image"],
            text=sample["text"],
            return_tensors="pt",
            padding="max_length",
            padding_side="right",
            max_length=self.data_params.seq_len + 1,
        ),
        handler=log_and_continue,
    ),
    wds.map(
        lambda sample: {
            "input_ids": sample["input_ids"],
            "attention_mask": sample["attention_mask"],
            "pixel_values": sample["pixel_values"],
        }
    ),
]
return pipeline
```

### 6.1.5 Dataset Mixing

VLA Foundry natively supports dataset mixing with command-line arguments. By default, the dataset-related arguments are lists, which means that supporting multiple datasets is as simple as adding elements to the list. Of special note is the `--data.dataset_weighting` parameter, which handles the batch balancing ratios; a 1:2:1 weighting corresponds to 25%/50%/25% of each batch drawn from the respective datasets. An example YAML snippet that mixes three robotics datasets with a 1:2:1 weighting is shown below.

``` yaml

  dataset_manifest:
    - tasks_processed/BimanualPlaceAppleFromBowlIntoBin/shards/manifest.jsonl
    - tasks_processed/BimanualPlaceFruitFromBowlIntoBin/shards/manifest.jsonl
    - tasks_processed/BimanualPutRedBellPepperInBin/shards/manifest.jsonl
  dataset_statistics:
    - tasks_processed/BimanualPlaceAppleFromBowlIntoBin/shards/stats.json
    - tasks_processed/BimanualPlaceFruitFromBowlIntoBin/shards/stats.json
    - tasks_processed/BimanualPutRedBellPepperInBin/shards/stats.json
  dataset_modality:
    - robotics
    - robotics
    - robotics
  dataset_weighting:
    - 1.0
    - 2.0
    - 1.0
```

### 6.1.6 Preprocessing and Manifests

VLA Foundry has custom scripts to convert raw datasets to the WebDataset tar shards described above. As noted in Section 6.1.4, we currently support text, image-caption, and robotics datasets. Text preprocessing reads parquet files (typically stored on S3) and emits one JSON sample per row. Image-caption preprocessing takes a URL list and downloads image–text pairs via `img2dataset`. Utilities are also shipped for fetching upstream data from Hugging Face Hub and from HTTP directory listings into the intermediate storage consumed by these scripts. Robotics raw data can come from any source (simulation logs, real-robot recordings, etc.), as long as a converter knows how to read it and produce a standardized output; for this release, we provide converters from LeRobot and from the Spartan format used in `lbm_eval`. These robotics converters all share the same entry point and follow the same logic, so adding a new one amounts to creating a new class that inherits from `BaseRoboticsConverter` and filling in the necessary methods such as `discover_cameras`.

We use `ray`  to parallelize data preprocessing. Under the `ray` framework, there is a head node that orchestrates the jobs and several worker nodes that each run a small independent job. For robotics datasets, this is done in multiple stages. First, it creates a `frames` folder in the output directory, where each sample is its own unique tar file. Next, it creates an `episodes` folder, where the sample tar files are grouped together by episode. Finally, it creates a `shards` folder, where sample tar files are grouped together randomly. This `shards` folder is what is ultimately used for training. Within the `shards` folder, there is a `manifest.json` which contains an overview of the shards; an example follows.

``` json
{"shard": "00000000", "num_sequences": 1024}
{"shard": "00000001", "num_sequences": 1024}
{"shard": "00000002", "num_sequences": 1024}
{"shard": "00000003", "num_sequences": 488}
```

Robotics datasets additionally have a `stats.json` within the `shards` folder, which contains statistics computed across all samples of the dataset. This computation requires worker nodes to first store local statistics in node memory, then communicate and gather across different nodes. For internal runs, this was tested on AWS EC2 with 60 nodes of `i4i.4xlarge`, but we have tested it locally as well.

## 6.2 Robotics-specific Details

### 6.2.1 Normalization

Actions and proprioceptive states are normalized during dataloading time and denormalized at inference time. Normalization is handled by a `RoboticsNormalizer` class, which supports four normalization methods: standard deviation, min-max, and two percentile-based variants (`percentile_1_99` and `percentile_5_95`). The choice of percentile-based normalization is useful for action fields that contain outliers, as it avoids compressing the bulk of the distribution to a narrow band. Statistics are precomputed across the full dataset during preprocessing and stored in a `stats.json` file alongside each dataset shard.

#### **Normalization scope**

Normalization can be applied at two scopes. In *global* scope, the scalars `mean` and `scale` are applied uniformly across all timesteps in a sequence. In *per-timestep* scope, each timestep within the action window has its own mean and scale derived from statistics computed at that relative offset in the trajectory. Per-timestep normalization is particularly useful for relative action representations, where the distribution of predicted displacements can vary considerably between early and late steps of the prediction horizon. When working with cropped sequences (see Section 6.2.3), per-timestep statistics are aligned to the anchor timestep so that indices into the statistics tensor correspond correctly to the tensor’s time axis.

#### **Merging statistics**

When training on multiple datasets simultaneously (Section 6.1.5), users may wish to use the joint distribution across all datasets rather than any individual one. Since datasets are processed individually with their own per-dataset `stats.json` files, we support merging multiple `stats.json` files together. Means are computed as sample-count-weighted averages. Standard deviations are merged using the law of total variance, $\sigma^2_{\text{overall}} = \mathbb{E}[\sigma^2_i]$. Min and max statistics are obtained as element-wise minima and maxima across datasets. Percentiles cannot be merged exactly from summary statistics alone; instead, each dataset retains a serialized t-digest sketch  during preprocessing, and the sketches are merged at training time to recover approximate percentiles of the pooled distribution. All statistics are computed and merged per action-space dimension, and optionally per timestep within the prediction window when using per-timestep normalization scope.

### 6.2.2 Absolute vs. Relative Actions

VLA Foundry supports both absolute and relative action representations, which are stored as separate fields in the dataset. Absolute actions are poses expressed in the world frame (e.g., end-effector XYZ position and 6D rotation). Relative actions are computed with respect to the robot’s actual pose at the anchor timestep, i.e., the frame at which a prediction is made.

Formally, let $T_{\text{ref}} \in SE(3)$ denote the actual end-effector pose at the anchor timestep and $T_t \in SE(3)$ the action pose at future timestep $t$. The relative action is defined as $$T_t^{\text{rel}} = T_{\text{ref}}^{-1} \cdot T_t,$$ where the product is the standard $SE(3)$ group operation. Rotations are represented in the 6D continuous rotation format  throughout, with conversion to and from $SO(3)$ matrices performed via Gram–Schmidt orthogonalization. VLA Foundry’s preprocessing scripts generate both absolute and relative fields given configurations defining which fields form poses, and the practitioner selects which to use via the `--action_fields` configuration during training.

### 6.2.3 Past/Future Action Window

During dataset preprocessing, each training sample is constructed around an *anchor timestep* $t$ within an episode. The low-dimensional window centered at $t$ spans $[t - N_{\text{past}},\, t + N_{\text{future}}]$, where $N_{\text{past}}$ and $N_{\text{future}}$ are configurable preprocessing parameters (`past_lowdim_steps` and `future_lowdim_steps`). This produces a tensor of $N_{\text{past}} + 1 + N_{\text{future}}$ timesteps per sample. Including past timesteps allows the model to condition on recent action history and proprioceptive context; predicting multiple future timesteps allows for temporal action chunking .

At episode boundaries, sequences are padded using a configurable padding strategy (copy, zero, or reflect). To avoid degenerate samples with excessive padding, samples whose required padding exceeds configurable thresholds (`max_padding_left`, `max_padding_right`) are discarded during preprocessing. The anchor timestep’s position within the cropped window is stored in sample metadata as `anchor_relative_idx`, enabling downstream code to correctly align per-timestep normalization statistics and to separate past from future timesteps without re-parsing raw episode indices. Notably, the preprocessing past/future action window does not need to be identical to the past/future values used during training. This allows users to specify a larger window during preprocessing time, then work with a truncated subwindow during training.

### 6.2.4 Proprioception

Proprioceptive state is specified via a separate `--proprioception_fields` parameter, distinct from `--action_fields`. Typical proprioception fields include joint positions, joint velocities, and actual end-effector poses (XYZ and 6D rotation). During batch construction, the fields listed in `proprioception_fields` are each extracted, normalized, and concatenated along the feature dimension to form a single `proprioception` tensor of shape $[B,\, T_{\text{prop}},\, D_{\text{prop}}]$. A key design difference from actions is that proprioception uses only the *past and current* timesteps within the window (i.e., indices $[0,\, t_{\text{anchor}}]$), whereas actions span the full past-and-future window. This reflects the causal structure of the problem: past proprioception is observed history available to the policy, while future proprioception is not available at inference time.

# 7 Links to Checkpoints and Additional Resources

**Project website:**

**Project code:**

**Model weights:**

# 8 LLM-VLM-VLA Details

## 8.1 Model Sizes

Table 3 details the different module sizes of the two architectures used in this report.

| Model | Embedding | LLM | Vision | Action head | Total | Non-embed |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Foundry-VLA-1.7B</span> | 0.20 | 1.23 | 0.09 | 0.33 | 1.85 | 1.65 |
| <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> | 0.62 | 1.41 | 0.41 | 0.31 | 2.75 | 2.13 |

Table 3: Parameter count (billions). Embedding = VLM input embedding + output projection (lm_head) + ViT patch/position embed. Non-embed = LLM + Vision + Action head.

## 8.2 LLM Benchmarks

The following short descriptions of the benchmarks below are borrowed from .

- HellaSwag  (10,042 examples) is a 4-way multiple choice commonsense reasoning dataset, where the model is required to understand implicit context and common knowledge in order to correctly select the continuation to a context. HellaSwag is distributed under the MIT license as indicated in <https://github.com/rowanz/hellaswag/blob/master/LICENSE>.

- MMLU  (14,042 examples) is a 4-way multiple choice question answering dataset that covers 57 different domains and tasks, evaluating both world knowledge and problem solving capabilities. MMLU is distributed under the MIT license as indicated in <https://github.com/hendrycks/test/blob/master/LICENSE>.

- The ARC easy (2,376 examples) and ARC challenge (1,172 examples) datasets  contain four-way multiple choice questions taken from grade 3-9 science exams, where questions in the easy dataset require knowledge of basic science, and the challenge questions require some procedural reasoning. are distributed under the Creative Commons Attribution-Sharealike 4.0 International license as indicated in <https://allenai.org/data/arc>.

- PIQA  (1,838 examples) is a binary multiple choice question answering dataset that requires the model to use physical commonsense reasoning to answer correctly. PIQA is distributed under the [Academic Free License v. 3.0](https://opensource.org/licenses/AFL-3.0) as indicated in <https://github.com/ybisk/ybisk.github.io/tree/master/piqa>.

- The Winogrande  (273 examples) is binary multiple choice pronoun resolution task where the model is given a context and asked to determine which entity a pronoun refers to, requiring the model to exhibit commonsense knowledge and contextual understanding. Winogrande is distributed under the Apache 2.0 license as indicated in <https://github.com/allenai/winogrande/blob/master/LICENSE>.

- OpenBookQA  (500 examples) is a 4-way multiple choice question answering dataset that requires the model to use multi-step reasoning and commonsense knowledge. OpenBookQA is distributed under the Apache 2.0 license as indicated in <https://github.com/allenai/OpenBookQA/blob/main/LICENSE>.

- BoolQ  (3,270 examples) is a binary question answering dataset where the model is expected to answer questions about relevant passages. BoolQ is distributed under the Creative Commons Share-Alike 3.0 license as indicated in <https://huggingface.co/datasets/google/boolq>.

## 8.3 VLM Benchmark

COCO Captions  (5,000 validation examples) is an image captioning dataset where the model is given an image and is required to generate a natural language description capturing the salient objects, actions, and scene context. Each image is paired with five human-written reference captions, and model outputs are evaluated using standard metrics such as CIDEr and BLEU. COCO Captions annotations are distributed under the Creative Commons Attribution 4.0 International license as indicated in <https://cocodataset.org/#termsofuse>. The images retain their original Flickr licenses, and use of the images must abide by the Flickr Terms of Use.

## 8.4 Image Encoding Details

Figure 10 shows the image encoding operation with an explicit representation of the "pixel-shuffle" pooling operation. Note that "pixel-shuffle" is usually the opposite operation  used for super-resolution. We label it "unshuffle" in the figure for clarity.

![](images/fd9e410914e3ee991a31075b2ab65c27b5ec7f8d441347dcb615a0f1e8f99952.webp)

Figure 10: Representation of the pixel-shuffle operation  used for patch pooling, reducing the number of tokens passed to the downstream VLM

## 8.5 Training Parameters

Table 4 shows the main training parameters used to train our different VLA models.

| Model | LR | Schedule | Warmup | Total samples | Batch size |
|:---|---:|:---|---:|---:|---:|
| Foundry-VLA-1.7B-full | $5\times10^{-5}$ | cosine | 1,000 | 102,400,000 | 1,024 |
| Foundry-VLA-1.7B-sim | $5\times10^{-5}$ | cosine | 1,000 | 102,400,000 | 1,024 |
| Foundry-VLA-1.7B-real | $5\times10^{-5}$ | cosine | 1,000 | 102,400,000 | 1,024 |
| Foundry-VLA-1.7B-ST | $5\times10^{-5}$ | cosine | 1,000 | 5,120,000 | 512 |
| Foundry-VLA-1.7B-FT | $5\times10^{-6}$ | cosine | 1,000 | 1,024,000 | 512 |
| Foundry-VLA-1.7B-FT-sim | $5\times10^{-6}$ | cosine | 1,000 | 1,024,000 | 512 |
| Foundry-Qwen3VLA-2.1B | $5\times10^{-5}$ | cosine | 1,000 | 100,000,000 | 1,024 |
| Foundry-Qwen3VLA-2.1B-ST | $5\times10^{-5}$ | cosine | 1,000 | 2,000,000 | 512 |
| Foundry-Qwen3VLA-2.1B-FT | $5\times10^{-6}$ | cosine | 1,000 | 1,024,000 | 512 |

Table 4: Training hyperparameters for Foundry VLA model variants. All models use AdamW with cosine learning-rate schedule and 1,000 warmup steps. MT variants train for $\sim$100M samples at batch 1,024; per-task ST trains for 2–5M samples at batch 512; per-task FT fine-tunes from the MT checkpoint for 1M samples at 10$\times$ lower LR.

## 8.6 VLA Dataset Details

As shown in Tables 5 and 6, our subset of simulation and real data differs from the training split used in to train <span class="smallcaps">LBM</span>. While a small number of episodes were dropped during pre-processing, the overall dataset size is slightly larger primarily due to differences in filtering criteria and the inclusion of data previously reserved for validation. Of the internal real and simulated data, the <span class="smallcaps">LBM</span> models are trained on the data under column LBM; all other models are trained on the data under column VLA Foundry. Importantly, the multi-task pretrained <span class="smallcaps">LBM</span> model is trained on a larger dataset which includes open source OXE data; refer to for further details. Table 7 shows the number of training samples per dataset split used to train VLA Foundry models; the number of samples generated by a single demonstration episode depends on the length of each demonstration and preprocessing configurations such as padding. While the internally collected real and simulated data is largely shared between <span class="smallcaps">Foundry-VLA-1.7B</span>, <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>, and <span class="smallcaps">LBM</span>, the VLA Foundry models use substantially more finetuning data on the unseen tasks compared to the single task and finetuned versions of <span class="smallcaps">LBM</span>, which we do not compare to in this technical report. Instructions on how to download the tar files used to train the sim data only variants of VLA Foundry models can be found in the released codebase.

|                   |   LBM | VLA Foundry |       |          |
|:------------------|------:|------------:|------:|---------:|
| 2-3 (lr)4-5 Split | Tasks |    Episodes | Tasks | Episodes |
| Real              |   362 |      46,063 |   361 |   47,068 |
| Sim               |    41 |       7,348 |    42 |    7,548 |
| Total             |   403 |      53,411 |   403 |   54,616 |

Table 5: Dataset overview. Previous work incorrectly categorized the “PushBox” simulation task as a real task.

|  |  | Episodes |  |
|---:|:---|---:|---:|
| 3-4 \# | Task | LBM | VLA Foundry |
| *Seen tasks* |  |  |  |
| 1 | BimanualPlaceAppleFromBowlIntoBin | 196 | 200 |
| 2 | BimanualPlaceFruitFromBowlIntoBin | 196 | 200 |
| 3 | BimanualPutRedBellPepperInBin | 196 | 200 |
| 4 | BimanualPutSpatulaOnPlateFromDryingRack | 196 | 200 |
| 5 | BimanualPutSpatulaOnPlateFromTable | 196 | 200 |
| 6 | BimanualStackPlatesOnTableFromDryingRack | 196 | 200 |
| 7 | BimanualStoreCerealBoxUnderShelf | 196 | 200 |
| 8 | PlaceCupByCoaster | 196 | 200 |
| 9 | PushCoasterToCenterOfTable | 196 | 200 |
| 10 | PushCoasterToMug | 196 | 200 |
| 11 | PutBananaOnSaucer | 49 | 50 |
| 12 | PutKiwiInCenterOfTable | 49 | 50 |
| 13 | PutMugOnSaucer | 196 | 200 |
| 14 | PutSpatulaInUtensilCrock | 196 | 200 |
| 15 | TurnCupUpsideDown | 490 | 500 |
| 16 | TurnMugRightsideUp | 490 | 500 |
| *Unseen tasks* |  |  |  |
| 17 | BimanualPlaceAvocadoFromBowlIntoBin | 196 | 375 |
| 18 | BimanualPutSpatulaOnPlateFromUtensilCrock | 195 | 400 |
| 19 | PutMugInCenterOfTable | 294 | 300 |

Table 6: Simulation evaluation tasks. Seen tasks are used in multitask training. Unseen tasks are held out.

| Split | Tasks | Episodes | Training samples |
|:------|------:|---------:|-----------------:|
| Real  |   361 |   47,068 |       17,156,497 |
| Sim   |    42 |    7,548 |        1,647,049 |
| Total |   403 |   54,616 |       18,803,546 |

Table 7: Training data samples in VLA Foundry.

# 9 Additional Simulation Evaluation Analysis

In this section, we provide additional results in from the simulation evaluation.

## 9.1 Comparison of OS and CS Variants of LBM Eval

Due to code changes between the paper submission and the final open-sourcing of the simulation benchmark, the evaluation results may differ slightly from . To provide context, we show the evaluation results here compared to evaluating the models on the original (closed source) simulation benchmark. We observe that the vast majority of the simulation training demonstrations were collected using a version of the simulation much closer to `lbm_eval_cs`.

![](images/e676548e054b82d84100c9acd1de708654bdf2551a3eec6e5e692018f05c1576.webp)

Figure 11: Comparison of checkpoints on `lbm_eval_oss` (OSS) and `lbm_eval_cs` (CS). In aggregate, the performance of both the <span class="smallcaps">Foundry-VLA-1.7B</span> single task checkpoints and the <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> multi task checkpoint is weaker on the open source version of the benchmark, which can be considered a distribution shifted version of the closed source version.

## 9.2 Comparison of <span class="smallcaps">Foundry-VLA-1.7B</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>

We also provide direct comparisons of <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B</span> models in Figure 12 and 13.

## 9.3 Comparison of <span class="smallcaps">Foundry-VLA-1.7B</span> and <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>

Figure 13 shows the performance of the sim-only variant of the VLA Foundry model <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> on unseen tasks in `lbm_eval_oss`.

![](images/931c751d9924c4684e82d44d84f533bea842dc2b2e9fbf01e0576ad2f2162cb1.webp)

Figure 12: Comparison of <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B-MT</span> models (seen tasks). The <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> out performs than <span class="smallcaps">Foundry-VLA-1.7B</span> in aggregate over the seen tasks.

![](images/5336ed15f04cac3f558b026b5d790f0bcf52b9deb863780ff76ed95dabdafc2f.webp)

Figure 13a: <span class="smallcaps">Foundry-VLA-1.7B-MT-sim</span> performance on unseen tasks

![](images/0328d49d6307c2726f0a51dcc834a7abee0cad3981044b42d3cd757014931cff.webp)

Figure 13b: Comparison of <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B-MT</span> on unseen tasks.

Figure 13: Simulation results on `lbm_eval_oss` (unseen tasks). All models demonstrate some non-zero success rates 0-shot.

# 10 Additional Qualitative Simulation Figures

Figure 14 provides example snapshots of randomly sampled failure episodes from the <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> checkpoint as a companion to Figure 6. Figure 16 gives an example of raw sensor measurements from `lbm_eval_oss`. Figure 15 shows temporal examples of successful and non-successful rollouts for qualitative purposes.

![](images/27e2be671d9cf20f8259e10a5d1bed37890600008a8b814e53a6eb6fea82ee66.webp)

Figure 14: Overview of seen simulation evaluation tasks (failures). Here, we show a single still from about the midpoint of a failed rollout from <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span>. Videos of selected successful and failed rollouts can be found at . Companion plot to Figure 6.

![](images/f45fbcdb81f892b14754827c591a4f366df1029f7e49b38f25d49eaa4f86f01e.webp)

Figure 15: Example of success and failure rollouts for <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> on tasks unseen at training time. For each task, the top row is a success and the bottom row is a failure. The timeout for each task depends on benchmark definitions of `lbm_eval_oss`.

![](images/21b436d510027bae466176d6b18e79384a5d648e8c9c86cb7871b56a5d82b381.webp)

Figure 16: Example of sensor measurements at inference time. Image captured at approximately the same timestamp as the PlaceAppleFromBowlIntoBin render in Figure 6. The images are then post processed further for input to the VLA models such as <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B</span>. While some simulation stations include an extra wrist camera per arm, <span class="smallcaps">Foundry-Qwen3VLA-2.1B-MT</span> and <span class="smallcaps">Foundry-VLA-1.7B</span> use only the four shared cameras for VLA training and inference. Refer to for further details on the simulation stations.

## References

[1] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, et al. Qwen3-vl technical report. *arXiv preprint arXiv:2511.21631*, 2025.

[2] TRI LBM Team, Jose Barreiros, Andrew Beaulieu, Aditya Bhat, Rick Cory, Eric Cousineau, Hongkai Dai, Ching-Hsin Fang, et al. LBM Eval: A Simulation Benchmark for Large Behavior Model Policies. *://github.com/ToyotaResearchInstitute/lbm_eval*, 2025.

[3] David Snyder, Asher James Hancock, Apurva Badithela, Emma Dixon, Patrick Miller, Rares Andrei Ambrus, Anirudha Majumdar, Masha Itkina, et al. Is Your Imitation Learning Policy Better Than Mine? Policy Comparison with Near-Optimal Stopping. *Proceedings of the Robotics: Science and Systems Conference (RSS) XXI*, 2025.

[4] TRI LBM Team, Jose Barreiros, Andrew Beaulieu, Aditya Bhat, Rick Cory, Eric Cousineau, Hongkai Dai, Ching-Hsin Fang, et al. A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation. 2025. arXiv:2507.05331.

[5] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, et al. $\pi_0.5$: a Vision-Language-Action Model with Open-World Generalization. 2025. arXiv:2504.16054.

[6] Physical Intelligence, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Kevin Black, Ken Conley, Grace Connors, James Darpinian, et al. $\pi^*_0.6$: a VLA That Learns From Experience. 2025. arXiv:2511.14759.

[7] Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, et al. SmolVLA: A vision-language-action model for affordable and efficient robotics. *arXiv preprint*, 2025. arXiv:2506.01844.

[8] Jason Lee, Jiafei Duan, Haoquan Fang, Yuquan Deng, Shuo Liu, Boyang Li, Bohan Fang, Jieyu Zhang, et al. MolmoAct: Action Reasoning Models that can Reason in Space. 2025. arXiv:2508.07917.

[9] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, et al. World Action Models are Zero-shot Policies. 2026. arXiv:2602.15922.

[10] Xuewu Lin, Tianwei Lin, Yun Du, Hongyu Xie, Yiwei Jin, Jiawei Li, Shijie Wu, Qingze Wang, et al. HoloBrain-0 Technical Report. *arXiv preprint arXiv:2602.12062*, 2026. <https://arxiv.org/abs/2602.12062>

[11] EGalahad. VLA-Scratch: A Modular, Performant, Efficient Stack For Vision-Language-Action Models. *://github.com/EGalahad/vla-scratch*, 2025.

[12] Physical Intelligence. openpi: Open-Source Models and Packages for Robotics. *://github.com/Physical-Intelligence/openpi*, 2025.

[13] NVIDIA, Johan Bjorck, Nikita Cherniadev Fernando Castañeda, Xingye Da, Runyu Ding, Linxi "Jim" Fan, Yu Fang, Dieter Fox, et al. GR00T N1: An Open Foundation Model for Generalist Humanoid Robots. *ArXiv Preprint*, 2025. arXiv:2503.14734.

[14] Rohit Bandaru. Foundation Models for Robotics: Vision-Language-Action (VLA). 2025. <https://rohitbandaru.github.io/blog/Foundation-Models-for-Robotics-VLA/>

[15] Fanqi Lin, Kushal Arora, Jean Mercat, Haruki Nishimura, Paarth Shah, Chen Xu, Mengchao Zhang, Mark Zolotas, et al. A Systematic Study of Data Modalities and Strategies for Co-training Large Behavior Models for Robot Manipulation. *arXiv preprint arXiv:2602.01067*, 2026.

[16] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, Bryan Catanzaro. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. *arXiv preprint arXiv:1909.08053*, 2019.

[17] Jeff Rasley, Samyam Rajbhandari, Olatunji Ruwase, Yuxiong He. DeepSpeed: System Optimizations Enable Training Deep Learning Models with Over 100 Billion Parameters. *Proceedings of the 26th ACM SIGKDD International Conference on Knowledge Discovery & Data Mining*, 2020. doi:10.1145/3394486.3406703. <https://github.com/deepspeedai/DeepSpeed>

[18] Alex Andonian, Quentin Anthony, Stella Biderman, Sid Black, Preetham Gali, Leo Gao, Eric Hallahan, Josh Levy-Kramer, et al. GPT-NeoX: Large Scale Autoregressive Language Modeling in PyTorch. 2023. doi:10.5281/zenodo.5879544. <https://www.github.com/eleutherai/gpt-neox>

[19] Suchin Gururangan, Mitchell Wortsman, Samir Yitzhak Gadre, Achal Dave, Maciej Kilian, Weijia Shi, Jean Mercat, Georgios Smyrnis, et al. open_lm: a minimal but performative language modeling (LM) repository. 2023. <https://github.com/mlfoundations/open_lm/>

[20] Team OLMo, Pete Walsh, Luca Soldaini, Dirk Groeneveld, Kyle Lo, Shane Arora, Akshita Bhagia, Yuling Gu, et al. 2 OLMo 2 Furious. 2024. arXiv:2501.00656.

[21] Zhengzhong Liu, Aurick Qiao, Willie Neiswanger, Hongyi Wang, Bowen Tan, Tianhua Tao, Junbo Li, Yuqi Wang, et al. LLM360: Towards Fully Transparent Open-Source LLMs. *arXiv preprint arXiv:2312.06550*, 2023. doi:10.48550/arXiv.2312.06550. <https://arxiv.org/abs/2312.06550>

[22] Zhengzhong Liu, Bowen Tan, Hongyi Wang, Willie Neiswanger, Tianhua Tao, Haonan Li, Fajri Koto, Xiaodan Wang, et al. LLM360 K2: Building a 65B 360-Open-Source Large Language Model from Scratch. *arXiv preprint arXiv:2501.07124*, 2025. doi:10.48550/arXiv.2501.07124. <https://arxiv.org/abs/2501.07124>

[23] ServiceNow Research. Fast-LLM: Accelerating Your LLM Training to Full Speed. *GitHub*, 2024. <https://github.com/ServiceNow/Fast-LLM>

[24] Andrej Karpathy. nanoGPT: The Simplest, Fastest Repository for Training/Finetuning Medium-Sized GPTs. *GitHub*, 2022. <https://github.com/karpathy/nanoGPT>

[25] Sebastian Raschka. Build A Large Language Model (From Scratch). *Manning*, 2024. <https://www.manning.com/books/build-a-large-language-model-from-scratch>

[26] Jeffrey Li, Alex Fang, Georgios Smyrnis, Maor Ivgi, Matt Jordan, Samir Gadre, Hritik Bansal, Etash Guha, et al. Datacomp-lm: In search of the next generation of training sets for language models. *Advances in Neural Information Processing Systems*, 2024.

[27] Guilherme Penedo, Hynek Kydlı́, Anton Lozhkov, Margaret Mitchell, Colin Raffel, Leandro Von Werra, Thomas Wolf, others. The fineweb datasets: Decanting the web for the finest text data at scale. *Advances in Neural Information Processing Systems*, 2024.

[28] Anas Awadalla, Irena Gao, Josh Gardner, Jack Hessel, Yusuf Hanafy, Wanrong Zhu, Kalyani Marathe, Yonatan Bitton, et al. OpenFlamingo: An Open-Source Framework for Training Large Autoregressive Vision-Language Models. *arXiv preprint arXiv:2308.01390*, 2023.

[29] Haotian Liu, Chunyuan Li, Qingyang Wu, Yong Jae Lee. Visual instruction tuning. *Advances in neural information processing systems*, 2023.

[30] Junnan Li, Dongxu Li, Silvio Savarese, Steven Hoi. BLIP-2: Bootstrapping Language-Image Pre-training with Frozen Image Encoders and Large Language Models. *Proceedings of the 40th International Conference on Machine Learning (ICML)*, 2023. <https://arxiv.org/abs/2301.12597>

[31] Siddharth Karamcheti, Suraj Nair, Ashwin Balakrishna, Percy Liang, Thomas Kollar, Dorsa Sadigh. Prismatic VLMs: Investigating the Design Space of Visually-Conditioned Language Models. *International Conference on Machine Learning (ICML)*, 2024.

[32] Zhe Chen, Jiannan Wu, Wenhai Wang, Weijie Su, Guo Chen, Sen Xing, Muyan Zhong, Qinglong Zhang, et al. Internvl: Scaling up vision foundation models and aligning for generic visual-linguistic tasks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, 2024.

[33] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, et al. Qwen-VL: A Versatile Vision-Language Model for Understanding, Localization, Text Reading, and Beyond. *arXiv preprint arXiv:2308.12966*, 2023.

[34] Samir Yitzhak Gadre, Gabriel Ilharco, Alex Fang, Jonathan Hayase, Georgios Smyrnis, Thao Nguyen, Ryan Marten, Mitchell Wortsman, et al. Datacomp: In search of the next generation of multimodal datasets. *Advances in Neural Information Processing Systems*, 2023.

[35] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, et al. Openvla: An open-source vision-language-action model. *arXiv preprint arXiv:2406.09246*, 2024.

[36] Remi Cadene, Simon Alibert, Alexander Soare, Quentin Gallouedec, Adil Zouitine, Steven Palma, Pepijn Kooijmans, Michel Aractingi, et al. LeRobot: State-of-the-art Machine Learning for Real-World Robotics in Pytorch. *://github.com/huggingface/lerobot*, 2024.

[37] Mustafa Shukor Dana Aubakirova, Jade Cholgari, Leandro von Werra. VLAb: Your Laboratory for Pretraining VLAs. *GitHub repository*, 2025.

[38] Haoyang Weng, Haotian Lin, Marcus Kalander, Chenyang Gu, Ziren Wang, Rujia Yang. VLA-Scratch: Modular, Performant and Efficient Stack. *://github.com/EGalahad/vla-scratch*, 2026.

[39] StarVLA Community. StarVLA: A Lego-like Codebase for Vision-Language-Action Model Developing. *arXiv preprint arXiv:2604.05014*, 2026.

[40] Bin Xie, Erjin Zhou, Fan Jia, Hao Shi, Haoqiang Fan, Haowei Zhang, Hebei Li, Jianjian Sun, et al. Dexbotic: Open-source vision-language-action toolbox. *arXiv preprint arXiv:2510.23511*, 2025.

[41] marin-community. draccus: A Configuration Management Library. *GitHub*, 2024.

[42] Thomas Breuel. WebDataset: A High-Performance Python-Based I/O System for Large Deep Learning Problems. *GitHub*, 2020. <https://github.com/webdataset/webdataset>

[43] Philipp Moritz, Robert Nishihara, Stephanie Wang, Alexey Tumanov, Richard Liaw, Eric Liang, Melih Elibol, Zongheng Yang, et al. Ray: A Distributed Framework for Emerging AI Applications. *Proceedings of the 13th USENIX Symposium on Operating Systems Design and Implementation (OSDI)*, 2018. <https://www.usenix.org/conference/osdi18/presentation/moritz>

[44] Ted Dunning, Otmar Ertl. Computing Extremely Accurate Quantiles Using t-Digests. *arXiv preprint arXiv:1902.04023*, 2019. <https://arxiv.org/abs/1902.04023>

[45] Yi Zhou, Connelly Barnes, Jingwan Lu, Jimei Yang, Hao Li. On the Continuity of Rotation Representations in Neural Networks. *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2019.

[46] Tony Z. Zhao, Vikash Kumar, Sergey Levine, Chelsea Finn. Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware. *Proceedings of Robotics: Science and Systems*, 2023. doi:10.15607/RSS.2023.XIX.016.

[47] Russ Tedrake, the Drake Development Team. Drake: Model-based design and verification for robotics. 2019. <https://drake.mit.edu>

[48] Pepijn Kooijmans, Michel Aractingi, Steven Palma, Caroline Pascal, Jade Choghari, Khalil Meftah, Martino Russi, Nicolas Rabault, et al. Unfolding Robotics: The Open-Source Recipe for Teaching a Robot to Fold Your Clothes. 2026. <https://huggingface.co/spaces/lerobot/robot-folding>

[49] Hans-Peter Piepho. An algorithm for a letter-based representation of all-pairwise comparisons. *Journal of Computational and Graphical Statistics*, 2004.

[50] Angelika M Stefan, Felix D Schönbrodt. Big little lies: A compendium and simulation of p-hacking strategies. *Royal Society Open Science*, 2023.

[51] G. A. Barnard. ://doi.org/10.1093/biomet/34.1-2.123Significance Tests for 2×2 Tables. *Biometrika*, 1947. doi:10.1093/biomet/34.1-2.123.

[52] Haruki Nishimura, Masha Itkina. Statistical Thinking for Robot Policy Evaluation: From Rigorous A/B Testing to Effective Visualization. *Medium*, 2026. <https://medium.com/toyotaresearch/statistical-thinking-for-robot-policy-evaluation-from-rigorous-a-b-testing-to-effective-0ae886fbd68d>

[53] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, et al. Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*, 2020.

[54] Shengding Hu, Yuge Tu, Xu Han, Chaoqun He, Ganqu Cui, Xiang Long, Zhi Zheng, Yewei Fang, et al. Minicpm: Unveiling the potential of small language models with scalable training strategies. *arXiv preprint arXiv:2404.06395*, 2024.

[55] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. 2021. arXiv:2010.11929.

[56] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, et al. Learning transferable visual models from natural language supervision. *International conference on machine learning*, 2021.

[57] Andrés Marafioti, Orr Zohar, Miquel Farré, Merve Noyan, Elie Bakouch, Pedro Cuenca, Cyril Zakka, Loubna Ben Allal, et al. Smolvlm: Redefining small and efficient multimodal models. *arXiv preprint arXiv:2504.05299*, 2025.

[58] Sedrick Keh, Jean Mercat, Samir Yitzhak Gadre, Kushal Arora, Igor Vasiljevic, Benjamin Burchfiel, Shuran Song, Russ Tedrake, et al. Should VLMs be Pre-trained with Image Data?. *arXiv preprint arXiv:2503.07603*, 2025.

[59] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, Lucas Beyer. Sigmoid loss for language image pre-training. *Proceedings of the IEEE/CVF international conference on computer vision*, 2023.

[60] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, et al. Dinov2: Learning robust visual features without supervision. *arXiv preprint arXiv:2304.07193*, 2023.

[61] Oriane Siméoni, Huy V Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab. Dinov3. *arXiv preprint arXiv:2508.10104*, 2025.

[62] Lucas Beyer, Andreas Steiner, André Susano Pinto, Alexander Kolesnikov, Xiao Wang, Daniel Salz, Maxim Neumann, Ibrahim Alabdulmohsin, et al. PaliGemma: A versatile 3B VLM for transfer. *arXiv.org*, 2024. <https://arxiv.org/abs/2407.07726v1>

[63] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, Matt Le. Flow matching for generative modeling. *arXiv preprint arXiv:2210.02747*, 2022.

[64] Open X-Embodiment Collaboration, Abby O’Neill, Abdul Rehman, Abhinav Gupta, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, et al. Open X-Embodiment: Robotic Learning Datasets and RT-X Models. *://arxiv.org/abs/2310.08864*, 2023.

[65] Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, Shuran Song. Universal Manipulation Interface: In-The-Wild Robot Teaching Without In-The-Wild Robots. *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[66] Nicholas Pfaff, Peter Werner. Drake Blender Tools: Importing Drake Simulations into Blender. *://github.com/nepfaff/drake-blender-tools*, 2025.

[67] Luis Wiedmann, Juyoung Suk. nanoVLM: The simplest repository to train your VLM in pure PyTorch. *GitHub repository*, 2024.

[68] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, Yejin Choi. HellaSwag: Can a Machine Really Finish Your Sentence?. *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 2019. doi:10.18653/v1/P19-1472. <https://aclanthology.org/P19-1472>

[69] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, Jacob Steinhardt. Measuring Massive Multitask Language Understanding. *9th International Conference on Learning Representations, ICLR 2021, Virtual Event, Austria, May 3-7, 2021*, 2021. <https://openreview.net/forum?id=d7KBjmI3GmQ>

[70] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, Oyvind Tafjord. Think you have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. *ArXiv preprint*, 2018. <https://arxiv.org/abs/1803.05457>

[71] Yonatan Bisk, Rowan Zellers, Ronan LeBras, Jianfeng Gao, Yejin Choi. PIQA: Reasoning about Physical Commonsense in Natural Language. *The Thirty-Fourth AAAI Conference on Artificial Intelligence, AAAI 2020, The Thirty-Second Innovative Applications of Artificial Intelligence Conference, IAAI 2020, The Tenth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2020, New York, NY, USA, February 7-12, 2020*, 2020. <https://aaai.org/ojs/index.php/AAAI/article/view/6239>

[72] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, Yejin Choi. WinoGrande: An Adversarial Winograd Schema Challenge at Scale. *The Thirty-Fourth AAAI Conference on Artificial Intelligence, AAAI 2020, The Thirty-Second Innovative Applications of Artificial Intelligence Conference, IAAI 2020, The Tenth AAAI Symposium on Educational Advances in Artificial Intelligence, EAAI 2020, New York, NY, USA, February 7-12, 2020*, 2020. <https://aaai.org/ojs/index.php/AAAI/article/view/6399>

[73] Todor Mihaylov, Peter Clark, Tushar Khot, Ashish Sabharwal. Can a Suit of Armor Conduct Electricity? A New Dataset for Open Book Question Answering. *Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing*, 2018. doi:10.18653/v1/D18-1260. <https://aclanthology.org/D18-1260>

[74] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, Kristina Toutanova. BoolQ: Exploring the Surprising Difficulty of Natural Yes/No Questions. *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, 2019. doi:10.18653/v1/N19-1300. <https://aclanthology.org/N19-1300>

[75] Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam, Saurabh Gupta, Piotr Dollár, C Lawrence Zitnick. Microsoft coco captions: Data collection and evaluation server. *arXiv preprint arXiv:1504.00325*, 2015.

[76] Wenzhe Shi, Jose Caballero, Ferenc Huszár, Johannes Totz, Andrew P Aitken, Rob Bishop, Daniel Rueckert, Zehan Wang. Real-time single image and video super-resolution using an efficient sub-pixel convolutional neural network. *Proceedings of the IEEE conference on computer vision and pattern recognition*, 2016.

[^1]: <https://github.com/TRI-ML/vla_foundry/tutorials/training_llm_vlm_vla.ipynb>

[^2]: <https://huggingface.co/collections/TRI-ML/vla-foundry>

[^3]: Image links from this dataset are known to break, which limits exact reproducibility.

[^4]: Download instructions for the processed LBM simulation data can be found in the codebase.

[^5]: We do not evaluate on the distribution shift variant of the benchmark or additional long horizon simulation tasks; we leave this for future work.

[^6]: The results in this report are collated from an initial run and a followup run to patch missing trials; the evaluation results were then combined by keeping the most recent simulated episode. Therefore, exactly 200 rollout episodes were collected for each model.
