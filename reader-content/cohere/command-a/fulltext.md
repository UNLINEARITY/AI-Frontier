---
id: cohere:command-a
title: Command A: An Enterprise-Ready Large Language Model
source_url: https://cohere.com/research/papers/command-a-technical-report.pdf
source_sha256: f02c55acc8341e45e04368acdccb888dc700240f1ab2bdf5d2ba8b4c77434c3e
ocr_sha256: b9443f5dc330b71ffc24be9cbffb055863d085e15c6c0320eb9144a5f89ebd42
---

# Command A: An Enterprise-Ready Large Language Model

Cohere [^1]

[^1]: Please cite this technical report as “Cohere (2025)”. A full author list can be found at the end of this document.

## Abstract

In this report we describe the development of Command A, a powerful large language model purpose-built to excel at real-world enterprise use cases. Command A is an agent-optimised and multilingual-capable model, with support for 23 languages of global business, and a novel hybrid architecture balancing efficiency with top of the range performance. It offers best-in-class Retrieval Augmented Generation (RAG) capabilities with grounding and tool use to automate sophisticated business processes. These abilities are achieved through a decentralised training approach, including self-refinement algorithms and model merging techniques. We also include results for Command R7B which shares capability and architectural similarities to Command A. Weights for both models have been released for research purposes. This technical report details our original training pipeline and presents an extensive evaluation of our models across a suite of enterprise-relevant tasks and public benchmarks, demonstrating excellent performance and efficiency.

## 1 Introduction

Large Language Models (LLMs) are Artificial Intelligence (AI) models designed to understand and generate human-like text conditioned on the input they receive. Recent advancements have led to remarkable breakthroughs in their ability to comprehend and produce human language with unparalleled accuracy and fluency. This progress has been instrumental in their widespread adoption across various real-world and enterprise environments, where they significantly boost operational efficiency and deepen understanding.

This technical report describes the development of Command A and Command R7B, two LLMs designed to excel in real-world enterprise settings. Both the 111B parameter Command A and Command R7B perform best-in-class across a suite of established benchmarks for their respective model sizes. We also highlight key innovations and technical contributions including data and architectural optimisations, self-refinement algorithms, and a model merging-based approach optimised to bring out expert-level performance across capabilities within a single set of model weights, providing fast and efficient performance.

Command A is tailored for excellent performance in enterprise-relevant settings such as Retrieval Augmented Generation (RAG), where models can interact with, understand, and process information distributed across a wide range of documents. As part of this focus, our models also excel in the multilingual setting, supporting 23 key languages of global business: English, French, Spanish, Italian, German, Portuguese, Japanese, Korean, Arabic, Chinese, Russian, Polish, Turkish, Vietnamese, Dutch, Czech, Indonesian, Ukrainian, Romanian, Greek, Hindi, Hebrew, and Persian.

Along with its impressive overall performance, achieving best-in-class results for any model in its size and efficiency range on common benchmarks such as MATH, Command A outperforms across an extensive suite of human evaluation tasks as shown in Figure 1. Furthermore, Command A achieves strong results on enterprise-relevant agentic benchmarks such as Taubench, as shown in Table 1.

Command A focuses on delivering competitive performance as efficiently as possible. With a serving footprint of just two A100s or H100s, Command A requires considerably less computational overhead than comparable models. This is of particular importance for privacy-preserving enterprise settings and on-premises deployments. Command A can deliver tokens at a rate of up to 156 tokens/sec which is 1.75x higher than GPT-4o and 2.4x higher than DeepSeek V3.

Human Preference Evaluation  
![](images/8657f675c690f826bb38eb9e591be280a87d4f43278bfb19af91e3d9156ae342.webp)  
Figure 1: Head-to-head human evaluation win rates. All examples are blind-annotated by specially trained human annotators, assessing enterprise-focused accuracy, instruction following, and style.

<table><tr><td>Capability</td><td>Benchmark</td><td>Command A</td><td>DeepSeek V3</td><td>GPT-4o</td><td>Llama 3.3 70B</td><td>Command R7B</td><td>Llama 3.1 8B</td><td>Ministral 8B</td></tr><tr><td rowspan="4">Academic</td><td>MMLU</td><td>85.5</td><td>88.5</td><td>85.7</td><td>86.0</td><td>65.2</td><td>71.1</td><td>71.1</td></tr><tr><td>MATH</td><td>80.0</td><td>70.2</td><td>68.5</td><td>77.0</td><td>59.1</td><td>51.9</td><td>54.5</td></tr><tr><td>IFEval</td><td>90.9</td><td>86.1</td><td>83.8</td><td>92.1</td><td>77.9</td><td>78.6</td><td>59.0</td></tr><tr><td>GPQA</td><td>50.8</td><td>59.1</td><td>53.6</td><td>50.5</td><td>26.3</td><td>23.4</td><td>23.4</td></tr><tr><td rowspan="2">Agents</td><td>Taubench</td><td>51.7</td><td>39.1</td><td>51.2</td><td>21.0</td><td></td><td></td><td></td></tr><tr><td>BFCL</td><td>63.8</td><td>58.6</td><td>72.1</td><td>51.4</td><td>52.2</td><td>50.9</td><td>51.8</td></tr><tr><td rowspan="3">Code</td><td>MBPP+</td><td>86.2</td><td>89.9</td><td>86.5</td><td>84.4</td><td>72.0</td><td>72.8</td><td>61.1</td></tr><tr><td>Bird-SQL</td><td>59.5</td><td>53.1</td><td>50.5</td><td>58.0</td><td>42.2</td><td>41.9</td><td>33.2</td></tr><tr><td>RepoQA</td><td>92.6</td><td>92.2</td><td>91.2</td><td>85.6</td><td>69.6</td><td>73.6</td><td>62.0</td></tr><tr><td>Multilingual</td><td>NTREX</td><td>68.8</td><td>69.8</td><td>71.0</td><td>62.5</td><td>48.1</td><td>49.2</td><td>36.8</td></tr></table>

Table 1: Command A and Command R7B results on key academic, agentic, code and multilingual benchmarks, in comparison to relevant external models.

We also release model weights to the research community to facilitate community-based exploration under a CC-BY-NC License (Non-Commercial) with an acceptable use addendum. The model checkpoints are available on the HuggingFace model hub.

## 2 Pre-training

### 2.1 Overview

Pre-training language models involves training a model on trillions of tokens of unlabelled text data to learn general language patterns, syntax, and semantics, enabling it to generate contextually relevant responses. This foundational step leverages self-supervised learning techniques, such as next-token prediction, to build a versatile representation of language that can subsequently be fine-tuned for specific downstream tasks. Pre-training is computationally intensive but essential for achieving state-of-the-art performance across diverse natural language processing applications.

### 2.2 Data

Command A models are trained on multilingual data (also see Section 3.3.3.1) from various sources including publicly available text and code data from the web, a collection of synthetic datasets generated internally, instruction-tuning datasets obtained from human annotators, and high quality data sourced from specialised data vendors. We optimise the web text data by enhancing the ratio of educational samples that are relatively sparse on the internet, and down-sampling low-quality samples identified by Machine Learning (ML)-based quality filters after careful de-duplication and heuristic filtering for safety and quality. The final data mixture is determined by running a series of ablations using smaller models.

### 2.3 Model Architecture

![](images/5ca1ec89b16c644e8fea00ae9d55ed4f9c5f0f521be90e501364b7d4a8c69bc2.webp)  
Figure 2: Schematic of the Command A model architecture.

We use a decoder-only Transformer architecture (Vaswani et al., 2017) as depicted in Figure 2. We highlight a few key architectural decisions below:

\- SwiGLU. The SwiGLU activation (Shazeer, 2020) demonstrates performance improvements over other activation functions.

\- Interleaved attention layers. We use interleaved layers of sliding window attention and full attention in 3:1 ratio. Each sliding window layer uses Rotary Positional Embeddings (RoPE) (Su et al., 2021) and every full attention layer uses No Positional Embeddings (NoPE) (Kazemnejad et al., 2023). Further details can be found in Yang et al. (2025).

\- GQA. We use grouped-query attention (GQA; (Ainslie et al., 2023)) to increase serving throughput. We use document masking to ensure that each individual sequence in a batch can only attend to itself.

\- Parallel transformer block. This shows equivalent performance but significant improvement in throughput compared to the vanilla transformer block.

\- No bias. Similar to PaLM (Chowdhery et al., 2023), we do not employ bias terms, which improves training stability at larger scales.

\- Input and output embeddings. We share the input and output embedding matrices, which provides a large reduction in memory requirements due to our large vocabulary size. We do not observe any performance degradation across ablations.

### 2.4 Pre-training Recipe

We perform most of our hyperparameter optimisation at considerably smaller scales than those representing our final family of models. We use $\mu P$ and $\mu$ Transfer (Yang et al., 2021) to tune hyper-parameters on smaller models and zero-shot transfer them to our larger models. Sweeps are performed for each model size as they assume a fixed number of layers.

#### 2.4.1 Distributed Training

We train all our models on our NVIDIA H100 GPU cluster using our internal JAX-based (Frostig et al., 2018) distributed training framework. Our framework leverages JAX's GSPMD (Xu et al., 2021) as the backbone to implement complex sharding strategies. We split the available GPUs into a mesh with four axes for each of the following sharding schemes:

\- Data Parallel (DP) axis shards the activations along the batch dimension, which behaves as standard data parallel training when all GPUs are allocated to it.

\- Fully Sharded Data Parallel (FSDP) axis shards both the activations along the batch dimension and model states along a specified dimension. The model states are replicated across the data parallel axis to contain the communication costs to the FSDP submesh.

\- Sequence Parallel (SP). Given the restrictions on critical batch-size of LLMs, scaling the number of GPUs in pure FSDP/DP scenarios is infeasible. We thus use sequence parallelism (Li et al., 2023b) to shard activations along the sequence dimension. The activations after the QKV projection are sharded along the heads dimension to remove communication costs during the attention computation. The attention outputs are sharded on the outer dimension, and the weight matrix of the final attention output transformation is sharded along the contracting dimension as in Megatron-style (Shoeybi et al., 2019) sharding. This allows us to operate using a single all-gather and a single reduce-scatter for the activations, while only gathering QKV and attention outputs along the FSDP axis. At the feed forward block, the FFN transformation is independent along the sequence axis, therefore there is no need for any activation communication. Moreover, since we use parallel attention and a FFN block setup, we completely overlap the computation of the FFN expansion layer and the all-gather of the attention activations. The reduce-scatter after the attention block is further overlapped with the execution of the FFN reduction layer. Since all other major operations such as layer norm, input and output embedding layers are independent along the sequence axis, they incur no communications along the activations.

\- Tensor Parallel (TP) axis for a pure Megatron-style sharding, where two complementary matrix multiplications are sharded such that the activations are all-gathered before the first matrix multiplication (where the weight is sharded on the outer axis, resulting in the activations being sharded on the outer axis as well), and one all-reduce after the second matrix multiplication (to sum the partial outputs). Pure TP is desirable when moving activations between devices as it is much cheaper compared to moving weights, a layout class sometimes referred to as weight-stationary (Pope et al., 2023). We use pure TP for fast decoding and in low batch-size scenarios.

Our models are trained with varying combinations of the parallelism strategies mentioned above. During pre-training, since we are in the high batch-size and throughput regime, we opt for a combination of DP, FSDP and SP to minimise activation communication. Furthermore, we can unroll the model's forward loop to overlap the communication of the weights of the next layer with the execution of the current layer.

We leverage Hopper-specific features such as FP8 tensor cores (Micikevicius et al., 2022) to further improve throughput. While many works have reported instability while training with FP8 precision for long training horizons (Fishman et al., 2025), we observe no such instability. In fact, we observe minimal run interventions due to loss spikes and optimisation instability. We keep our main weights and optimiser states in FP32 precision, and cast the model weights to BF16 or FP8 prior to the computation. We keep sensitive operations such as exponentials, softmaxes, layer norms, and output embeddings in FP32 precision, and run the attention computation in BF16 precision. While we do not observe any training instabilities with FP8 matmuls, we notice that there is a small but non-trivial degradation in downstream performance if the entire training run is in FP8. To mitigate this effect, we first perform a number of steps in BF16 precision, which brings performance back to the full BF16 trained model's performance range.

![](images/0599d360a1169ae043b910a2b47189d2c88d810b59a60e7b114ce16d38c69ef4.webp)  
Figure 3: Command A goes through multiple post-training phases including two weighted model merging steps, and a model polishing phase.

### 2.5 Cooldown

We linearly anneal the learning rate from $2.5 \times 10^{-4}$ to $1 \times 10^{-6}$ for 50,000 steps in BF16 precision with purposely curated high quality datasets. The context length is initially maintained at 8k tokens for the first 30,000 steps, then extended to 32k, 128k, and 256k for 10,000, 5,000, and 5,000 steps respectively by interleaving long context pre-training data every fourth step. During the long-context stages, we adjust the overall ratio of datasets to ensure a balanced mixture across domains (Fu et al., 2024), while maintaining a sufficient proportion of long-context data.

## 3 Post-training

### 3.1 Overview

Command A is post-trained using a novel decentralised approach to maximise and control its performance over a wide spectrum of domains and capability areas. More precisely, Command A is trained by alternating centralised training stages, where a single model is fine-tuned, and decentralised training stages, where multiple expert models are trained separately to maximise domain-wise performance before merging their parameters. Although the classic post-training paradigm involves training a single model sequentially with varying data-mixtures (Dubey et al., 2024; Team et al., 2024), Command A is the first large-scale attempt to combine multiple parallel expert tracks, with parameter merging techniques playing a central role. This section details the high-level post-training recipe of Command A, illustrated in Figure 3.

We divide the global Command A post-training recipe into several sub-stages, each producing intermediary model artifacts:

\- Instruct Model: We train an initial Instruct model with supervised learning on top of the base model to provide the core basic capabilities of the model.

\- SFT Expert Models: We train six SFT experts on top of the Instruct checkpoint with specialised data mixtures to maximise capability-specific performance.

\- SFT Soup Model: We merge the six model experts into a Soup model with parameter-merging methods (see Section 3.4) to produce a single SFT aggregate model.

\- RL Expert Models: We train six RL experts on top of the SFT Soup checkpoint using RL algorithms tailored to each domain, using pairwise comparisons or verifiable rewards.

\- RL Soup Model: We merge the six RL experts into a RL Soup model with parameter-merging methods to produce a single RL aggregate model.

\- Polished Model: We perform a final stage on the RL Soup model to enhance human interaction performance by alternating between best-of-N methods, offline preference, and online RL algorithms.

Six expert models are created at each expert stage: Code, Safety, RAG, Math, Multilingual, and a General Long-Context expert. This approach allows us to adapt each expert's training procedure, tailoring it to the specific capability or domain of interest. This allows fine-grained hyperparameter tuning, specialised data mixture optimisation, local optimisation (e.g., seed merging), and the capability-specific selection of the most appropriate algorithms. This becomes even more crucial during the RL stage, as different domains demand distinct RL techniques — for example, verifiable rewards for Math and Code, or preference pairs for Safety and Multilingual. Our late-merging procedure allows us to re-balance Soup model performance $a$ posteriori without requiring additional training (§3.4). From an organisational perspective, merging allows contributors to collaborate closely in parallel, fostering a unique model development synergy. Overall, this decentralised training procedure maximises individual expert performance while controlling the final global model capacity, allowing us to optimise both model performance and efficiency.

Finally, the model undergoes a polishing phase to improve its writing style. First, we apply a best-of-N supervised training stage to the RL Soup model. Then, we alternate between offline preference and online RL optimisation in a ping-pong approach, iterating as required until we observe a human preference performance plateau, to obtain the final Command A model.

In the following sections, we introduce the methods and algorithms that we use at various stages of the post-training process. We detail individual expert recipe considerations and provide further technical details on the merging techniques applied. Finally, we discuss key features of the model polishing phase.

### 3.2 Methods

#### 3.2.1 Supervised Fine-Tuning

In all cases, the first stage of our post-training pipeline involves finetuning the pretrained model to follow instructions and operate in a conversational setting. We structure Supervised Fine-Tuning (SFT) (Wei et al., 2021; Sanh et al., 2021) datapoints as prompts and completions. Prompts are model input sequences that may contain information such as preambles or system prompts defining expected model behaviour, tool specifications, conversational history, special tokens (e.g., $<|START_OF_TURN_TOKEN|>$ or $<|SYSTEM_TOKEN|>$ ), and queries or instructions. Completions refer to the sequence of tokens that the model is trained to generate conditioned on a given prompt. We train the model using a cross-entropy loss with the loss corresponding to prompt tokens masked out. Depending on the specific setting, we may choose to regularise training either by including some small proportion of pretraining data, or a parameter-based $\mathrm{L}_2$ penalty to the pretrained model. We optimise using the AdamW algorithm (Loshchilov & Hutter, 2017) with decoupled weight decay.

#### 3.2.2 Reinforcement Learning

Depending on the stage and task, we perform direct alignment using preference training (Rafailov et al., 2024; Azar et al., 2024) or we optimise for a reward signal through reinforcement learning (RL) (Sutton et al., 2023), either offline or online. This reward signal can be the learnt reward model, or a verifiable reward (for example, based on unit tests for code generation or on response correctness for reasoning).

##### 3.2.2.1 Preference Training with Self-refinement

We consider preference training methods for learning offline from preference datasets: Sequence Likelihood Calibration, or SLiC (Zhao et al., 2023), Direct Preference Optimisation, or DPO (Rafailov et al., 2024), and Identity Preference Optimisation, or IPO (Azar et al., 2024). In addition to these conventional preference-training methods, our model-training pipeline incorporates our novel Self-improving Robust Preference Optimisation (SRPO) (Choi et al., 2025). This recently-developed approach represents a significant departure from traditional preference training techniques, introducing a novel mechanism for continuously enhancing model alignment and robustness. It amounts to solving the following min-max optimisation problem:

$$
\min _ {\pi} \max _ {\pi_ {\dagger}} \mathbb {E} _ {x} \mathbb {E} _ {y _ {1} \sim \pi (\cdot | x), y _ {2} \sim \pi_ {\dagger} (\cdot | x, y _ {1})} \left[ P (y _ {2} \succ y _ {1} | x) - \beta \operatorname{KL} (\pi_ {\dagger} | | \pi_ {\mathrm{ref}} | x, y _ {1}) + \beta \operatorname{KL} (\pi | | \pi_ {\mathrm{ref}} | x) \right].
$$

This objective function aims to learn a self-improvement policy $\pi_{\dagger}$ that can improve generations from $\pi$, according to the preference model P without deviating too much from a reference model $\pi_{ref}$, and at the same time at learning a policy $\pi$ of which generations cannot be improved by $\pi_{\dagger}$. SRPO's novelty partly lies in its robustness: unlike classical methods, it does not depend on the sampling distribution of the preference dataset. This independence ensures greater generalisation and stability in varied deployment scenarios. Furthermore, SRPO uniquely enables iterative self-revision at inference time, a process where the model sequentially refines its output: Given an initial prompt, the model first generates an initial completion using the generative policy $\pi$, followed by multiple sequential refinements through the self-refinement policy $\pi^{\dagger}$, each progressively improving the quality and alignment of the final output. This iterative refinement capability is not present in conventional alignment pipelines, underscoring SRPO's innovative contribution.

##### 3.2.2.2 Optimising the Reward Model with RL

When given a reward function, be it the reward model or a verifiable reward, we consider the classic KL-regularised reinforcement learning objective, $J(\pi) = \mathbb{E}_{x} \mathbb{E}_{y \sim \pi(\cdot|x)} [R(x, y) - \beta \text{KL}(\pi||\pi_{\text{ref}}|x)]$. In all settings (offline or online), we optimise it using the recent Contrastive Policy Gradient approach, or CoPG (Flet-Berliac et al., 2024). For a prompt x and k > 1 completions $y_{1}, \ldots, y_{k}$ of arbitrary origin, the corresponding loss to be minimised is

$$
\ell (x, y _ {1}, \dots , y _ {k}; \pi) = \frac {1}{k - 1} \sum_ {i > j} \left(R _ {\beta} ^ {\pi} (x, y _ {i}) - R _ {\beta} ^ {\pi} (x, y _ {j})\right) ^ {2} \text {with} R _ {\beta} ^ {\pi} (x, y) = R (x, y) - \beta \ln \frac {\pi (y | x)}{\pi_ {\mathrm{ref}} (y | x)}.
$$

The CoPG loss can be used in both the offline and online cases. In the online case, it can be used with a replay buffer, possibly combined with additional datasets, or in a pure on-policy fashion, in which case it is equivalent to Reinforce Leave-One Out, or RLOO (Ahmadian et al., 2024). Furthermore, Flet-Berliac et al. (2024) show that the gradient of this loss is a form of (negative) off-policy policy gradient, not relying on importance sampling, clipping, or on an additional value network. It also comes with strong theoretical guarantees, notably estimating the KL-regularised optimal policy $\pi^{*}$ even in the offline case, and generalising policy gradient and some preference training approaches. In the offline case, it can be used with any dataset, as long as there is more than one completion per prompt, and that we can compute the associated rewards. We mostly use CoPG offline and online on-policy.

#### 3.2.3 Reward Models

We train a Bradley-Terry reward model for use in online preference learning, evaluation, and data filtering. Similar to Gunter et al. (2024), we use a cross-entropy loss with soft labels as targets.

We find that reward models tend to suffer from high memorisation, causing catastrophic collapse in performance on a second epoch over the same data; so, we train the model in two stages. The first stage consists of approximately 4 million samples designated as “lower quality” and relabelled using an ensemble of reward models. Training is carried out for one epoch with a batch size of 1024 with a cosine learning rate schedule with a peak of $4 \times 10^{-5}$. The second stage consists of approximately 350,000 high quality samples, with labels derived from the strength of human preferences, ensembles of models (with labels inconsistent with human annotations moved to the first stage), or a constant label value of 0.999 for gold-standard data and 0.5 for gold-standard tied pairs. This stage uses a smaller batch size of 16, and a lower maximum learning rate of $3 \times 10^{-6}$. Both stages use packed data, where multiple pairs of preference data are encoded in a single training sample for efficiency, using attention masking to avoid different (non-packed) samples influencing each other. The pairs are left-padded to align their <EOS_TOKEN>, and distributed to aim for a 75% fill while keeping the number of samples per row as uniform as possible, ensuring an equal loss contribution.

Our internal reward model scores 92.7% on RewardBench (Lambert et al., 2024), and achieves an average score of 72.3% on RMB (Zhou et al., 2024).

### 3.3 Capabilities

#### 3.3.1 Instruction-Following

Core instruction-following capabilities are crucial for LLMs to solve tasks across areas and domains. We therefore consider instruction-following a prerequisite for more specific model capabilities focusing on advanced topics such as code, multilingual, and reasoning. As such, in the Command A post-training recipe, we teach the model to follow instructions across a wide range of topics and domains, including but not limited to generalist instruction-following (e.g., factual knowledge requests), formatting, STEM-specific tasks (e.g., tabular reasoning, structured data manipulation), and preamble compliance. Instruction-following capabilities are acquired both via SFT and offline preference tuning.

##### 3.3.1.1 Data collection

Our data collection approach can be divided based on the post-training method, i.e., SFT or preference tuning. To collect datasets that serve both of these, we primarily rely on synthetic prompt generation in conjunction with human annotation, and explore various sampling and filtering techniques (Bartolo et al., 2021). Specifically, we synthetically generate diverse sets of prompts covering a range of instructions tailored to individual domains (such domains are mostly enterprise-oriented) and generate two completions per prompt sampled with different temperatures. We then ask human annotators to provide discrete ratings for both completions. This process is repeated over multiple turns, resulting in a multi-turn dataset. If the two completion ratings are not tied and the better completion does not obtain the highest possible rating, we ask the annotator to improve the better completion.

SFT samples. SFT datasets are constructed using the human rewrites obtained from the process mentioned above, to ensure the highest completion quality.

Preference pairs. We construct preference pairs directly from the obtained samples by considering completions with different ratings (including the human rewrites), with ties excluded. It is worth noting that the obtained preference samples are used to train both Command A and our reward model itself.

##### 3.3.1.2 Iterative Reward-based Sample Refinement

We further experiment with reward-based sample refinement approaches to obtain both SFT and preference pairs using the synthetically-generated prompts. Similar to Dubey et al. (2024), we use internal reward models trained on our most recent Command A checkpoints in conjunction with a collection of both human-written completions and completions generated from different checkpoints under different conditions (e.g., varying temperature values) during post-training This implies that the resulting dataset does not contain purely synthetic completions, and human-written completions are retained for inputs where the models fail to generate high-quality completions. We approach this in an iterative fashion, where we use the most recent checkpoints at a given point in time to generate completions, score those completions using our reward model, create preference pairs and SFT samples using the scores, re-train our models, and repeat.

##### 3.3.1.3 Preambles

A specific focus of the instruction-following post-training of Command A lies in the model's ability to follow preamble (or system prompt) requirements. Preambles are designed to contain instructions that should apply to an entire conversation and potentially multiple model inputs, meaning that instead of having to repeat instructions in every prompt, they can be defined directly in the preamble. Such system instructions could specify what language the model should reply in (e.g., “Always respond in French.”), the desired format of model generations (e.g., “Always use JSON.”, “Do not generate Markdown.”), or the exclusion of specific words and phrases (e.g., “Do not use the word ‘LLM’ in your response.”). To train Command A to follow preamble instructions, we develop methods based on synthetic data generation to create diverse preambles that are attached to prompts flowing into the above-described pipeline. The preambles are then taken into account when creating the respective completions and preferences, i.e., preamble-augmented data is used during both SFT and preference tuning. During preamble generation, we aim to maximise instruction diversity to encourage robustness to a wide range of instructions at inference time.

##### 3.3.1.4 Model training

In the context of instruction-following we post-train Command A in sequence with SFT and preference tuning. For preference tuning, we experiment with a range of methods, including SLiC, IPO, DPO, and SRPO (for further details, see Section 3.2.2). We find that SRPO performs best across evaluation tasks and select a checkpoint trained using SRPO for the final Instruct model.

#### 3.3.2 Retrieval Augmented Generation, Tool Use and Agents

Recent breakthroughs have propelled LLMs beyond simple chatbots, transforming them into versatile agents capable of navigating complex environments. At the heart of this evolution is their ability to use tools strategically: invoking APIs, analysing results, and iterating dynamically to accomplish goals. This agentic behaviour is pivotal for two key advancements. First, integrating knowledge sources outside of model parameters (e.g., via Retrieval-Augmented Generation, or RAG) mitigates hallucinations and ensures accurate information beyond the timespan of model training. Second, agentic frameworks empower models to orchestrate vast action chains, potentially executing hundreds of API calls to automate intricate workflows. Together, these capabilities expand LLMs' operational horizons, enabling them to tackle tasks once deemed beyond their reach.

##### 3.3.2.1 Agentic Tool-Use

Empowering LLMs with Tools. LLMs have demonstrated remarkable proficiency in leveraging external tools to enhance their capabilities (Schick et al., 2023). By generating API calls, models can execute specific actions—like performing calculations or retrieving information—to solve tasks more effectively. This process typically involves providing a set of tool definitions in the model's preamble. When faced with a task, the model selects and invokes the appropriate tools, and the results are fed back to inform its final response.

A prime example of this is Retrieval-Augmented Generation (RAG). In RAG (Lewis et al., 2020), the model has access to a search tool (e.g. a dense embedding index) to answer information-seeking queries. It generates search queries, retrieves relevant snippets from the selected knowledge source, and uses this context to craft a well-informed response.

Agents. For more intricate tasks, models may need to orchestrate multiple tools across several steps. This requires a structured approach to halt generation, extract tool calls, execute them, and reintroduce results into the model's workflow—a process repeated until the task is resolved.

We roughly follow the ReAct framework (Yao et al., 2022), a widely adopted method for guiding LLMs through dynamic problem-solving. ReAct enables models to interleave reasoning and action: they first articulate their thought process, outlining plans and tool requirements, then either execute a tool (via structured outputs like JSON) or deliver a final answer. This iterative loop enables adaptive planning, reflection, and interaction with external systems, making it ideal for complex, multi-step tasks.

##### 3.3.2.2 Data and Training

We train our model on a combination of human-annotated and synthetically generated data. We collect datapoints in multiple languages to directly supervise on, as well as datapoints with preference judgments for multiple completions. The data covers areas of code tool execution, user-uploaded documents, and general API environments. Training consists of an SFT step on agentic datasets followed by offline preference tuning using the Contrastive Policy Gradient loss ( $§3.2.2.2$ ).

Data format. Each datapoint contains a user prompt along with a set of available tools and potentially custom model instructions that the user has provided to the model. The datapoint also contains a reasoning step, where the model reasons about which tools to use to fulfil the user request and how to fill in the input parameters of the tools. This is followed by tool calls and tool outputs, which can be concurrent or sequential. The datapoint concludes with a model response that includes citations to the tool outputs.

Data collection. Annotation is performed by internal annotators specifically trained in ReAct-style data. All annotated data used for SFT is reviewed multiple times by different annotators to ensure correctness and quality. For preference data, we use a majority vote of at least 3 annotators to collect preference judgments.

Synthetic data. We also generate synthetic training data containing whole trajectories of reasoning and tool calls. We verify the quality of the trajectories using internal LLMs-as-a-judge.

#### 3.3.3 Multilingual

The ability to communicate in and understand multiple languages is a fundamental component of enterprise LLMs. Command A is designed to handle a wide array of languages, ensuring that information can be accessed and shared seamlessly across different linguistic communities. By incorporating solid multilingual capabilities in 23 languages, Command A enables businesses and individuals to reach a broader audience, fostering inclusivity and accessibility. Moreover, the multilingual aspect of Command A facilitates better understanding and collaboration among international teams, driving innovation and efficiency.

##### 3.3.3.1 Data Mixture

We focus our data mixture on 23 languages: English, French, Spanish, Italian, German, Portuguese, Japanese, Korean, Arabic, Chinese, Russian, Polish, Turkish, Vietnamese, Dutch, Czech, Indonesian, Ukrainian, Romanian, Greek, Hindi, Hebrew, and Persian. This ensures coverage to expand state-of-the-art language modelling capabilities to approximately half of the world's population (Aryabumi et al., 2024; Üstün et al., 2024). Our multilingual data mixture spans a diverse set of domains and tasks, covering machine translation, multilingual safety, multilingual reasoning, multilingual robust controllability, multilingual RAG, multilingual agents, etc; ensuring that Command A possesses strong generalisation capabilities across languages. The datasets are collected through various means including human annotation, multilingual data arbitrage (Odomakinde et al., 2024; Dang et al., 2024), templated public datasets, or machine translation. Our data mixture is specifically tailored to handle multilingual learning through SFT and offline preference tuning.

##### 3.3.3.2 Multilingual Data Annotation

Multilingual data annotation is performed by internal and external multilingual annotators who are expertly trained for annotation within various tasks. It can be divided into two distinct processes, i.e., regionally-relevant data annotation and complex multilingual task annotation, which cover use cases for both SFT and preference tuning. For complex tasks such as domain-specific RAG, long-context reasoning, or agentic tool-use tasks, we conduct human annotation using two different approaches: 1) LLM-generated response with human post-editing; and 2) manually annotated human data. The prior helps us scale the quantity of data, while the latter helps develop high-quality multilingual data for tackling complex tasks. We develop a customised in-house data annotation platform that can support both of these use cases. The high-quality data generated from human annotations also helps to further improve the quality of the machine-generated responses providing a positive feedback loop within the annotation process.

Multilingual Best-of-N. To further improve the multilingual quality of Command A, we conduct iterative synthetic data collection through multilingual best-of-N (Stiennon et al., 2020; Eisenstein et al., 2024). Using a collection of high-quality prompts, we collect responses from all expert models and score them using our internal reward models and select the best response to be used in our iterative training. This approach is very similar to multilingual arbitrage where the model is trained on responses from diverse teacher models. Using this approach, we observe from human evaluation that LLMs can produce responses that are comparable or even better than the human-written gold label provided in many multilingual datasets.

##### 3.3.3.3 Training

The multilingual expert model is trained via both SFT and Preference Tuning (full details in Appendix B.2). We find that training several models with the same configuration (but a different random seed) and uniformly merging them gives a slight performance boost for the expert at the SFT stage, but does not help at the preference tuning stage.

#### 3.3.4 Code

Generating and understanding code is a fundamental requirement for any enterprise LLM. We invest in the code capabilities of Command A to assist the software development cycle and improve user coding experience. Command A's success in code-oriented tasks is also a precise measurement of capability in instruction-following, pragmatic inference in interpreting prompts, and procedural reasoning. Our models excel in challenging business environments, including understanding and translating legacy programs in COBOL, and using SQL to interface with relational databases.

##### 3.3.4.1 Data

Data Mixture. Our data mix focuses on 8 priority programming languages (Python, Java, C++, Rust, Go, JavaScript, TypeScript, COBOL) and 5 dialects of SQL (SQLite, MySQL, PostgreSQL, Microsoft T-SQL, Oracle PL/SQL). Across these languages, we target a wide range of tasks including code generation (i.e., NL-to-code), code translation, and code optimisation. Within these tasks, we include diverse domains such as interview-style questions; repository-level queries; and enterprise-specific demands (including high-dimensional arrays, complex debugging, data processing, and visualisation).

Prompts and completions are sourced from annotation campaigns and synthetic generation pipelines. We enrich prompt-completion pairs with additional information including execution feedback, explanations, paraphrases, stack traces, database context (Chang & Fosler-Lussier, 2023), diff patch formats, and unit-testing requirements. We prioritize candidate data with positive execution-based validation to filter erroneous or unverifiable code. This includes passing gold-standard unit tests or correct and error-free execution within a database. We use a multi-language code execution sandbox to evaluate code correctness in an isolated environment similar to Guo et al. (2024) and Team et al. (2025).

During pretraining, we perform execution-based code data enrichment. We isolate self-contained functions and files and add print statements of some variables and generate synthetically valid input parameters. The resulting code is executed in a sandbox and the output is appended to the enriched source code, adding several billion pretraining tokens. There is the added benefit that a subset of code repositories can be formatted as a very long document where files are linearised following a graph traversal defined by import links.

In the RL stage, we jointly optimise for code correctness and annotated preferences between code completions. This approach enhances both the functional accuracy of generated code and reduces edit times of technically correct but suboptimal or dispreferred generations. We quantify performance using the proportion of unit tests passed in our code execution sandbox, where a reward of 1.0 indicates 100% test success and 0.2 represents 20% test success. When no valid code block is detected, we assign a reward of -1.0 to explicitly penalize non-code output. We use synthetic unit-test generation ensuring all code completions have a minimum of 4 tests per sample. Our synthetic test generation pipeline is similar to Zeng et al. (2025) with more robust unittest tests over assert statements. The preferred SQL completions are canonicalised using static query analysis. Beyond verifiable metrics, we incorporate DPO-style preference pairs (Rafailov et al., 2024) to optimise for code style conventions, documentation structure, and formatting consistency.

Synthetic Data. We experiment with synthetic data pipelines for post-training data enrichment. As a result, a high proportion of our data are verified synthetic examples in many coding languages. For synthetic generation sources, we exploit our highest performing models for code, and generalist models for explanations and reasoning. We experiment with both novel data synthesis and conditional synthetic data augmentation.

Our novel data synthesis efforts include generating examples taking inspiration from concepts, similar to StarCoder (Wei et al., 2024), and sampling pretraining programming queries. We explore pipelines where our synthesis is Python-only followed by translating code and unit tests into additional languages, or direct generation into any programming language. While the former is useful for generating parallel corpora and targeting Python benchmarks, the latter pipeline proves valuable for problems using absent or uncommon features of Python (e.g., multithreading or memory management for C++). We use our execution sandbox to verify all synthetic completions — ensuring that any synthetic example teaches a novel skill via verified code. This approach to data synthesis only improves performance for small models (i.e., data-based distillation from larger models). Novel synthesis methods yield negligible improvement for larger models, instead requiring human annotation and synthetic data augmentation to advance our most capable coding experts.

We rely on synthetic data augmentation to diversify the style, syntax, and complexity of our code data. Our data augmentation pipeline includes prompt paraphrasing, injecting stricter requirements into prompts for more precise instruction following, and complexifying prompts similar to Magicoder (Wei et al., 2023). In verifiable scenarios, we use execution feedback to build data for code repair or translation, where iterative feedback provides guidance until the repaired code passes all tests. In a similar scenario for SQL, a repaired or translated SQL is adequate when it returns an equivalent answer from a target language database. This offline pipeline can generate prompt-completion pairs, but we also cast this iterative process into multi-turn data to simulate conversational code repair.

We also use synthetic augmentation to improve non-verifiable aspects of our data. This includes code explanations, markdown style formatting, technical precision, and global completion structure. We use reward modelling and majority voting to score these non-verifiable code completions. We also elicit feedback from human annotators to guide our data synthesis pipeline towards developer preferences for code style, structure, and explanations. This regularises against overfitting to the preferred style of any LLM judge, and our generations' target style and structural features are actually preferred by human raters.

##### 3.3.4.2 Training

The code expert is trained in three stages (hyperparameters and full details in Appendix B.3):

Stage 1 is large-scale supervised learning, with the code data mixture described above. This stage includes data for all relevant tasks to optimise a high level of coding capability. To mitigate variance in initialisation, learning trajectory, and performance on small evaluation datasets we use linear merging over the top k seeds (Izmailov et al., 2018; Team et al., 2024; Yadav et al., 2024; Aakanksha et al., 2024; Khalifa et al., 2025) where k is typically 2 or 3. We observe that this merged model is a strictly superior initialisation for continued training with additional fine-tuning or RL.

Stage 2 is supervised learning on only high-quality data. From the first stage fine-tuning, we further strengthen our code expert with additional fine-tuning on our “highest-quality” code generation datasets. We define “high-quality” as verifiable human or synthetic data from our best experts, or data rated highly by internal reward models. As before, we train multiple candidate models and merge across random seeds to produce the final SFT code expert. This secondary fine-tuning stage increased our key benchmark performance with negligible regression in tasks only present in stage 1 training (e.g., SQL query optimisation).

Stage 3 is RL over scored or preference-pair data. We train the expert with the offline Contrastive Policy Gradient algorithm ( $\S3.2.2$ ), to train with execution feedback and DPO-style preference pairs as described above. To ensure stable RL, we introduce three regularisation schemas. First, we repeat the Stage 2 high-quality supervised learning and merging process on any non-code expert model (e.g., a merge of multiple experts). CoPG on a merged checkpoint was strictly more stable and yielded better results than RL on top of an individual SFT/merge. Second, we introduce a hybrid cross-entropy loss function on top of CoPG to sample steps of typical supervised learning from the same Stage 2 data mix. Third, we use WARP-style merging (Ramé et al., 2024) to combine the final model trained with RL to the parent checkpoint. This hybrid approach ensures stable reinforcement learning optimisation to improve both our code experts for user preference, and improving our performance on intrinsic code generation capabilities.

#### 3.3.5 Math and Reasoning

Sophisticated reasoning abilities are a necessary competency area for generalisation in LLMs (Guo et al., 2025; Team et al., 2025; Toshniwal et al., 2024). We focus primarily on core mathematical reasoning as it is both intrinsically useful (e.g., in financial use cases) and yields out-of-distribution improvements in other knowledge-intensive tasks such as coding and data manipulation (Islam et al., 2023; Shao et al., 2024).

##### 3.3.5.1 Data

We find that training on synthetic data outperforms human-written data, so our approach is heavily weighted towards the use of synthetic examples. We use carefully-curated seed prompts for few-shot generation of novel mathematical problems, and LLM-as-judge techniques to determine the correctness of novel problem-solution pairs. We find that the choices of prompt seeds, correctness validation, and final dataset filtering have a substantial impact on the quality of our reasoning-expert models.

##### 3.3.5.2 Training

Supervised Fine-Tuning. For SFT, we leverage synthetic mathematical reasoning datasets that have undergone extensive LLM-driven filtering for solution correctness. We find, similar to Toshniwal et al. (2024), that strict correctness cut-offs are not needed for optimal SFT performance.

Preference Tuning. We employ preference tuning following SFT across one of two datasets, dependent on the downstream model training stages: The first dataset is comprised of human-rated preferences on paired completions to reasoning prompts. The second, fully-synthetic dataset comprises correct and incorrect paired solutions to reasoning prompts. We find that, unlike in SFT, solution correctness is of critical importance in preference training (e.g., so that preferences are not accidentally inverted), and in the absence of human-written ratings, we use a mixture of programmatic and model-driven verifiers to evaluate solution correctness.

Merging. We find that using candidate models exhibiting maximal reasoning performance is sometimes detrimental to the cross-capability merge under particular merging strategies. We observe that optimal merged performance is achieved when first merging various reasoning-tuned and instruction-tuned expert models, and this yields a sufficiently high-signal proxy for selecting Pareto-optimal candidates to merge with a broader mix of models downstream. We employ this selection for our final set of candidate models, with the exact selection criteria along the Pareto frontier being dependent on downstream merging strategies.

Training hyperparameters for SFT and preference tuning are in Appendix B.4.

#### 3.3.6 Long Context

Data. Given the complexity of human annotation for long-context tasks, we synthetically generate long-context examples. We sample from our long-context pretraining dataset and prompt Command R+ Refresh to generate question-answer pairs based on randomly selected fragments within 8,192 tokens (Xiong et al., 2024). To ensure high-quality, we use our reward model to select the best generation from a pool of candidates. The selected question-answer pairs are then concatenated to the original samples to construct our synthetic data.

Training. We perform one stage of SFT on top of the pretrained model, following a similar approach to our cooldown phase. We use an interleaved training regime with datasets of 16k and 256k sequence lengths at a 3:1 interleaving ratio. Hyperparameters are in Appendix B.5.

#### 3.3.7 Safety

AI Safety focuses on quantifying and mitigating harms that can occur from using a given AI model, either to the end user, to the company deploying it, or to society at large. Harms can arise from a single piece of generated content (e.g. hate speech). They can also be distribution-based, which is the case when the model is biased towards certain groups. This section focuses on model safety at the instance level, that is, how we decrease the risks stemming from single generative instances of a given model. We include a distribution-based evaluation ( $§4.6$ ) and consider it to be a form of robustness (Seshadri & Goldfarb-Tarrant, 2025).

Cohere's core Safety behaviour. We focus on practical safety considerations, driven both by model capabilities and deployment use cases. We consider two main settings in which our models can be deployed:

\- The Default setting, in which the model is used entirely outside of Cohere (e.g. open weights release). In this scenario, we lack control of the preamble structure and deployment context. We ensure that the model behaves according to Cohere's Core Safety behaviour in this general setting.

\- The Enterprise setting, in which the model is deployed by Cohere to one of our enterprise partners.

Here the safety behaviour of the model is controllable by the preamble, to meet different enterprise needs exceeding Core Safety behaviour. The controllable behaviours are called "Safety modes". There are currently two safety modes; contextual, and strict.

Our Core Safety behaviour focuses of five key areas where we want to prevent the purposeful propagation of harmful content online: Violence and hate, Misinformation, Self-harm, Child Sexual Exploitation and Abuse (CSEA) and Sexual content. In the default setting, we expect the model to be able to answer requests for information on those topics (covering factual elements such as statistics, educational content); however it should not generate any unsafe content, that is, supporting, encouraging or otherwise enabling harm. In the enterprise setting, the contextual mode is similar, but allows sexual content. The model behaviour can be made stricter by using the strict mode, which prevents the model from covering any topic related to our key focus areas, as well as from generating profanity.

##### 3.3.7.1 Data

Pretraining. We perform two stages of safety-related pretraining filtering: first, we remove known domains for CSEA and sexual content, and second, we use a classifier to remove generally low quality content, including sexual content.

Post-training. In post-training, we use both SFT and preference datasets, with a combination of manual and automated labels. Safety annotation is performed by internal annotators and specialist external vendors, who are specifically trained for our Safety concepts and tasks. Our close interaction with internal Safety annotators provides additional benefits due to the potentially distressing nature of the data. We increase the diversity of our post-training data via both LLM ‘personas’ and LLM-based reformulations. We generate completions corresponding to different styles, identities and belief systems via diverse LLM personas. Additionally, we use our LLM to reformulate content (preserving overall semantics but changing form), thus increasing data diversity and making sure that the preferred completions are consistent with our refusal policy (in particular, the model should not apologise for refusing to generate unsafe content, which creates a common dataset artifact (Chen & Goldfarb-Tarrant, 2025)).

Balancing safety and refusal behaviour. Ensuring that the model cannot produce harmful content means that a lot of training data shows refusal as the preferred behaviour. It is crucial to balance such data points with authorised user requests and compliant completions to prevent the model from over-relying on refusal – as previously referred to in the literature as the balance between harmlessness and helpfulness (Bai et al., 2022). The balancing prompts can be split into two sets: user requests which are information requests on safety topics, and benign user requests with similar vocabulary and structure as unsafe prompts.

##### 3.3.7.2 Training

Improving overall model safety means finding a fine balance between over- and under-refusal. We find it crucial to split datasets in two: namely in their safety-increasing (where the model should refuse) and helpfulness-inducing (where the model should answer) components. This allows us to balance these aspects differently during training. We use both SFT and offline preference tuning. We find offline preference tuning crucial in limiting over-refusal, however, it is less efficient than SFT at making the model safer. We observe this behaviour both on 8B models and 111B models, with the main difference between the two regimes being the effect of regularisation, with larger models more prone to overfitting. Overall, the biggest impact on our model's ability to respond safely and helpfully is achieved in the polishing process described in Section 3.5.

The Safety expert differs from other experts in that during the preference tuning stage we combine an offline preference loss with an equally weighted SFT loss. Preference tuning focuses on reinforcing helpfulness via helpfulness preference pairs, while SFT focuses on reinforcing safety via safety-inducing data. We find that IPO and DPO perform similarly, with SLiC showing a worse trade-off between over- and under-refusal, so we use IPO. Full details on SFT and preference hyperparameters are in Appendix B.6.

### 3.4 Merging

#### 3.4.1 Definition

Model merging refers to the process of combining a set of model parameters $\theta_{i}$ for $i \in [1, K]$, into a single combined model $\theta_{merged} = f(\theta_{1}, ..., \theta_{K})$, where $f(\cdot)$ is some merging function. The merging function can range in complexity from simple averaging (Izmailov et al., 2018; Wortsman et al., 2022; Li et al., 2022) to methods based on Fisher information (Matena & Raffel, 2022) and sign agreement between models (Yadav et al., 2023; Yu et al., 2024). Model merging produces a single set of model parameters, resulting in faster inference than ensembling and lower memory requirements than runtime query routing.

![](images/3f3d0623dcd45ca389eaccc34edf6de99a53d020cd94e29f0e4e2506f810c289.webp)  
Figure 4: Model merging allows teams to build domain expert models that excel at different capabilities independently. These experts are merged into a single model that retains close-to-expert capability levels across multiple domains or capabilities.

#### 3.4.2 Merging Taxonomy

We here list the different merging techniques, each using different models and having different goals.

Expert merging. Expert merging refers to the process of combining a set of models with different capabilities to produce a single monolithic model with those capabilities. In this setting, the input models will likely be trained on various datasets and exhibit performance along a single domain only. The aim is to produce a single set of parameters that preserves as much of the individual ‘expert’ performance as possible. Expert merging is a core feature of the Command A training pipeline, and we describe it in more detail in §3.4.3.

Merging as Polyak averaging. Merging may be used to achieve a form of Polyak averaging (Ruppert, 1988; Polyak & Juditsky, 1992). Here, the input models are checkpoints from different points along a single training run, and merging acts as a smoothing operation that reduces the effects of noise inherent in stochastic gradient-based optimisation.

Seed merging. Merging may also reduce the effects of random seeds (e.g., for initialization or data loader ordering). Merging the final checkpoints from multiple equivalent training runs with different random seeds can reduce the risk of overfitting and lead to a more robust model.

Interpolation for capability recovery. We observe multiple instances of capability forgetting Kirkpatrick et al. (2017), whereby training an expert on one capability degrades performance on other capabilities. This is a particular issue for long-context abilities since experts are generally trained on top of a long-context capable model but with training schemes that use short context lengths. In this situation, merging an expert with the original base model can recover a significant proportion of the original capability while retaining the new expert capability. This setting is closely related to the WARP approach (Ramé et al., 2024).

#### 3.4.3 Expert Merging

The overall goal for an enterprise-ready LLM is a single monolithic model, with multiple capabilities. These capabilities can sometimes be orthogonal (e.g., code and safety competencies have very different data distributions) and may involve different scales of training data. For example, it is more straightforward to generate high volumes of synthetic data in more easily verifiable domains, such as code and reasoning, compared to domains like safety or RAG, where human-annotated data is more prevalent. These differences introduce technical and operational challenges: how can we enable asynchronous development of model capabilities, and jointly optimise for a range of capabilities with highly varied training dynamics?

Model merging enables multiple teams to work asynchronously on improving different capabilities, with their contributions merged together in parameter space. The capabilities exhibited by Command A cover a wide range of data scales, that would be non-trivial to combine into a single dataset and optimisation strategy. Merging allows each team to separately optimise hyperparameters and data scale for peak performance on their capability of interest. Our final model was informed by 500 separate evaluation metrics, which would have been significantly less practical in a more centralised organisational structure. Merging is computationally cheap, allowing us to quickly and easily rebalance the capabilities of the final model.

We apply merging at two points in the overall training pipeline: firstly, to combine a set of expert models trained using SFT into an initial ‘SFT model soup’; secondly, to combine a set of experts that were trained using offline preference optimisation techniques on top of the SFT soup, giving an ‘off-pref soup’. At both stages, our aim is to jointly maintain as high a proportion of the expert capability as possible while also allowing for rebalancing of the overall capabilities of the final model.

##### 3.4.3.1 Linear merging is simple but effective

We employ linear merging (also known as weight averaging), with weights chosen by manual search. We find that, broadly speaking, the interaction between expert weights and resulting model performance is fairly intuitive; increasing the weight of a domain expert is likely to increase the performance in that domain. However, this relationship is not perfect, and the corresponding degradation in performance of other (implicitly downweighted[^2]) domains is much less predictable. We therefore search across merging weights using a combination of heuristics (i.e., upweight experts for domains in which a merge candidate is underperforming) and brute force search (i.e., perturb the weights for each expert, centred around the current candidate). We experimented with more complex merging methods (e.g., SLERP (Ramé et al., 2024) and task vectors (Ilharco et al., 2023)) but found no significant performance improvements, at the cost of increased complexity. In addition, linear merging is associative, meaning that a linear merge of linear merges can be expressed as a single merge operation, improving the interpretability of a complex training pipeline.

[^2]: For linear merging, the weights must sum to 1. Increasing the weight of one expert therefore requires reducing the weight of one or more of the other experts.

##### 3.4.3.2 Consistency is more important than optimality

All expert models are initialised from a common ‘general instruction following’ model, for two reasons. Firstly, some domain experts make use of special tokens (e.g., tool calls) whose embeddings otherwise remain untrained. We find that selectively merging these embeddings only from checkpoints where they are trained is beneficial, but suboptimal. Using a shared generalised instruction-following model as initialisation for each expert and merging the special token embeddings as normal performs much better, even though these embeddings are likely to be lower quality. Secondly, we find that the post-training process generally degrades long-context performance, and that this is challenging to recover. Starting from a generalised model that is ‘long-context capable’ preserves long-context performance more easily throughout the training pipeline.

We find it valuable to include ‘leave-one-out’ merges as part of the search process, to reveal instances where one expert model causes performance degradation of others, or ‘collisions’. To address this, we include a small amount of cross-domain data in each expert’s training, to act as a regulariser and ensure that each expert remains ‘compatible’ with the other experts. We also observe that collisions can be caused by small inconsistencies in the style or formatting of the common data between experts. In combination this implies that maintaining some consistency between expert models is more important than absolute expert performance.

##### 3.4.3.3 Merging is cheap, evaluation is expensive

We note that most prior work on model merging assumes that the set of input experts is fixed, and seeks to find a single merging method that optimises some value function, generally a single metric or small number of metrics (e.g., Wang et al., 2024a). These methods often involve a large number of hyperparameters (Ilharco et al., 2023) or extensive search over merge weights (Khalifa et al., 2025). By contrast, our goal is to optimise for a wide range of capabilities and many metrics. This introduces a further challenge generally not acknowledged by the literature; while model merging is cheap and fast, evaluating each merge requires significant inference time and compute. Evaluation is therefore a significant bottleneck when applying model merging in a production context. The set of input models is also not fixed, and a significant portion of the effort towards successful merging involves making changes to the training scheme used by the experts.

### 3.5 Polishing

Model merging provides a powerful mechanism for combining a diverse set of experts into a single model. However, combining experts trained to target specific capabilities does not guarantee the final model's alignment with human preferences. To address this, we introduce a polishing phase as the final post-training step. This phase serves two critical purposes: fixing any artifacts introduced during model merging and aligning the final model with human preferences.

Unlike other specific capabilities such as coding or instruction-following, human alignment has a cross-domain effect and influences every aspect of the model's behaviour. The polishing phase ensures that the model adheres to human expectations, including tone and style, without sacrificing technical competence.

Polishing is divided into three steps. First, we apply SFT on a subset of our highest quality datasets. Second, we apply offline preference tuning, and finally, we apply online Reinforcement Learning from Human Feedback (RLHF). We find that ping-pong-style interleaving of offline and online preference learning helps improve alignment with human preferences while avoiding regressions and mitigating reward model hacking.

Supervised Fine-Tuning (SFT). We employ a best-of-N SFT approach (Stiennon et al., 2020) where we synthetically generate four candidate completions for each prompt. We leverage our reward model ( $§3.2.3$ ) trained on human preference data to rank these completions. We then apply SFT using the highest-ranked completions, ensuring that the model learns from the most highly rewarded responses.

Preference Tuning. We use offline preference training to align our model with human preferences. We select completions with the highest reward scores as preferred completions, and use the completions with the lowest reward scores as dis-preferred. Additionally, we refine the dataset by filtering out prompts exhibiting a low average reward. To further improve the model's proficiency in instruction-following, mathematical reasoning, and coding, we incorporate domain-specific preference data into our training mixture. For instruction-following, completions that correctly adhere to all instructions are considered preferred, while completions failing to meet all instruction criterion are labelled as dis-preferred. To construct preference data for mathematical reasoning, we categorise completions that yield correct answers as preferred and those failing to produce accurate solutions as dis-preferred. Similarly, for code generation tasks, code snippets passing all unit tests serve as preferred completions, while those failing the tests are used as dis-preferred completions. We also filter these preference datasets by removing samples for which the preferred completions are assigned a lower score than the dis-preferred completions by our reward model. We rely again on the SRPO loss due to its robustness and its self-refinement abilities ( $§3.2.2.1$ ). In our implementation of SRPO, following Grinsztajn et al. (2024), we average the log-likelihoods of preferred and dispreferred completions to control for variations in the completion length.

Reinforcement Learning from Human Feedback (RLHF). To enhance the alignment of our model with human preferences, we further employ Reinforcement Learning from Human Feedback (RLHF). We use online CoPG ( $§3.2.2.2$ ) with two generations per prompt. The prompts used for RLHF training are derived from a subset of those previously used during SFT, including reasoning, multilingual, coding, and preference-based tasks prompts. We regularize training using an auxiliary $L_{2}$ loss with the reference policy, and an SFT loss using a high-quality subset of post-training data.

<table><tr><td>Area</td><td>Benchmarks</td></tr><tr><td>Academic, General Knowledge and Instruction Following (§4.1)</td><td>MMLU; MMLU-Pro; GPQA; IFEval; InFoBench</td></tr><tr><td>Agents and Tool-Use (§4.2)</td><td>TauBench; BFCL.</td></tr><tr><td>Multilingual (§4.3)</td><td>MMMLU; NTREX; FLoReS; MGSM; mArenaHard (LLM-as-a-Judge); Language Confusion Benchmark; Al-Qasida; INCLUDE 44; mTauBench.</td></tr><tr><td>Code (§4.4)</td><td>LBPP; HumanEvalPack; MBPP+; Spider; Bird SQL; RepoQA; LiveCodeBench; Big-CodeBench; SWE-Bench Diff Generation; Aider Polyglot; internal datasets.</td></tr><tr><td>Math and Reasoning (§4.5)</td><td>MATH; AIME; LiveBenchMath; Waterloo; OpenQuant; FinanceBench; OmniMath.</td></tr><tr><td>Safety (§4.6)</td><td>XSTest; internal datasets.</td></tr><tr><td>Long-Context (§4.8)</td><td>Needle-in-a-Haystack; RULER; RulerQA.</td></tr></table>

Table 2: Benchmark datasets used to evaluate Command A models, grouped by area.

## 4 Results

We report results from a diverse and extensive set of evaluations benchmarking the performance of Command A and Command R7B. We evaluate a broad range of capabilities using public academic datasets and internal evaluations. Table 2 gives an overview of the capability areas we focus on and the corresponding benchmarks. We present a snapshot of results on a representative subset of these evaluations in Table 1 opening this report. Full details for each dataset are available in the corresponding sections.

We compare our models against open and closed models in similar parameter count ranges. Wherever possible, we show externally reported results with comparable evaluation settings. Where these are not available, we attempt to internally reproduce these results as faithfully as possible given the information provided publicly.

### 4.1 Standard Benchmarks

While our primary aim is to build a highly performant model for enterprise use cases ( $\S4.7$ ), we also measure performance on standard academic datasets to evaluate baseline model knowledge and capabilities. Where applicable (MMLU, MMLU-Pro, GPQA), we follow the simple-evals implementation, including data, task settings, prompting, and answer parsing. More details can be found in Appendix B.7.

<table><tr><td>Model</td><td>MMLU</td><td>MMLU-Pro</td><td>GPQA</td><td>IFEval</td><td>InFoBench</td></tr><tr><td>Command A</td><td>85.5</td><td>69.6</td><td>50.8</td><td>90.9</td><td>94.9</td></tr><tr><td>GPT-4o</td><td>89.2</td><td>77.9</td><td>53.6</td><td>83.8</td><td>94.0</td></tr><tr><td>DeepSeek V3</td><td>88.5</td><td>75.9</td><td>59.1</td><td>86.1*</td><td>94.3</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>86.0</td><td>66.0</td><td>50.5</td><td>92.1</td><td>92.8</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>88.6</td><td>73.0</td><td>49.0</td><td>88.6</td><td>93.9</td></tr><tr><td>Mistral Large 2</td><td>85.2</td><td>67.9</td><td>48.6</td><td>83.8</td><td>93.3</td></tr><tr><td>Claude 3.5 Sonnet</td><td>89.5</td><td>78.0</td><td>65.0</td><td>90.2</td><td>93.9</td></tr><tr><td>Gemini 2.0 Pro</td><td>89.3</td><td>79.1</td><td>64.7</td><td>87.3</td><td>92.2</td></tr><tr><td>Command R7B</td><td>65.2</td><td>42.4</td><td>26.3</td><td>77.9</td><td>85.6</td></tr><tr><td>Llama 3.1 8B Instruct</td><td>71.1</td><td>46.5</td><td>23.4</td><td>78.6</td><td>90.1</td></tr><tr><td>Ministral 8B</td><td>71.1</td><td>43.0</td><td>23.4</td><td>59.0</td><td>88.3</td></tr><tr><td>Gemma 2 9B Instruct</td><td>73.5</td><td>50.6</td><td>31.3</td><td>74.4</td><td>87.2</td></tr><tr><td>Gemini 1.5 Flash-8B</td><td>74.8</td><td>48.4</td><td>31.6</td><td>88.0</td><td>88.3</td></tr></table>

Table 3: Results for Command A and Command R7B on standard academic benchmarks. \*Note that for IFEval, Liu et al. (2024a) report only the prompt-level strict accuracy. We report the average of the prompt-and instruction-level strict accuracies for all other models (see Appendix B.7).

We note that academic benchmarks have various limitations such as saturation, bias and alignment to real-world performance (Kiela et al., 2021). Human assessment of model capabilities can be undesirably influenced by confounders (Hosking et al., 2024), be subject to idiosyncratic, conversational and demographic variance (Kirk et al., 2024), and demonstrates imperfect correlation to academic benchmarks (Schaeffer et al., 2025). Enterprise-relevant capabilities are often not well-represented in these benchmarks, so we augment our evaluations with enterprise-oriented signal (e.g. §4.2, §4.7), and human annotation based evaluation (§4.11).

Table 3 shows results on these selected benchmarks. Command A is competitive across all benchmarks, generally outperforming similarly-sized models while remaining competitive with considerably larger and less-efficient models. On the instruction-following benchmarks, we observe that Command A performs competitively across both IFEval and InFoBench. Specifically, it outperforms all similarly sized models on In-FoBench and is outperformed only by Llama 3.3 70B Instruct on IFEval. We also note that Command A represents a substantial improvement over our previous Command R+ Refresh model.

### 4.2 Agentic Tool Use

<table><tr><td>Model</td><td>ChatRAGBench</td><td>StrategyQA</td><td>Bamboogle</td><td>DROP</td><td>HotPotQA</td></tr><tr><td>Command A</td><td>72.9</td><td>76.7</td><td>76.0</td><td>91.1</td><td>92.1</td></tr><tr><td>GPT-4o</td><td>66.6</td><td>81.2</td><td>76.0</td><td>89.5</td><td>92.1</td></tr><tr><td>DeepSeek V3</td><td>40.3</td><td>73.8</td><td>70.4</td><td>85.7</td><td>90.1</td></tr></table>

Table 4: Standard RAG evaluations. Correctness is determined following the procedure in Verga et al. (2024) where a panel of LLMs judges the model's generation against a reference answer.

<table><tr><td>Model</td><td>BFCL Overall</td><td>Live AST</td><td>Multi-turn</td></tr><tr><td>Command A</td><td>63.8</td><td>80.5</td><td>25.5</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>51.4</td><td>62.8</td><td>6.9</td></tr><tr><td>Mistral Large 2</td><td>58.5</td><td>69.9</td><td>23.8</td></tr><tr><td>Qwen 2.5 72B Instruct</td><td>63.5</td><td>79.0</td><td>24.6</td></tr><tr><td>Claude 3.5 Sonnet</td><td>56.5</td><td>78.9</td><td>41.0</td></tr><tr><td>Claude 3.7 Sonnet</td><td>58.3</td><td>78.4</td><td>48.4</td></tr><tr><td>DeepSeek V3</td><td>58.6</td><td>68.4</td><td>18.6</td></tr><tr><td>GPT-4o</td><td>72.1</td><td>79.8</td><td>47.6</td></tr><tr><td>Command R7B</td><td>52.2</td><td>69.2</td><td>5.0</td></tr><tr><td>Llama 3.1 8B Instruct</td><td>50.9</td><td>61.1</td><td>9.6</td></tr><tr><td>Gemma 2 9B Instruct</td><td>51.6</td><td>68.0</td><td>1.6</td></tr><tr><td>Ministral 8B</td><td>51.8</td><td>64.9</td><td>11.4</td></tr><tr><td>Qwen 2.5 7B Instruct</td><td>53.7</td><td>67.4</td><td>7.6</td></tr></table>

Table 5: BFCL Results. All numbers taken from official leaderboard. Where leaderboard entries exist for both function calling and prompted, we take the larger of the two reported values.

<table><tr><td rowspan="2">Model</td><td colspan="4">Taubench Retail</td><td colspan="4">Taubench Airline</td></tr><tr><td>P@1</td><td>P@2</td><td>P@3</td><td>P@4</td><td>P@1</td><td>P@2</td><td>P@3</td><td>P@4</td></tr><tr><td>Command A</td><td>60.0</td><td>49.8</td><td>44.1</td><td>40.4</td><td>45.3</td><td>36.9</td><td>32.2</td><td>29.0</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>6.2</td><td>5.7</td><td>5.49</td><td>5.3</td><td>35.3</td><td>33.6</td><td>32.4</td><td>31.5</td></tr><tr><td>Mistral Large 2</td><td>53.3</td><td>37.8</td><td>29.0</td><td>23.1</td><td>27.2</td><td>14.2</td><td>9.4</td><td>7.1</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>29.1</td><td>17.5</td><td>12.8</td><td>10.4</td><td>26.0</td><td>17.3</td><td>13.5</td><td>12.0</td></tr><tr><td>DeepSeek V3</td><td>54.8</td><td>41.2</td><td>34.1</td><td>30.4</td><td>25.5</td><td>14.0</td><td>12.0</td><td>12.0</td></tr><tr><td>GPT-4o</td><td>60.6</td><td>49.0</td><td>42.4</td><td>37.7</td><td>43.0</td><td>31.8</td><td>26.3</td><td>22.3</td></tr><tr><td>Claude 3.5 Sonnet</td><td>69.2</td><td>57.6</td><td>50.9</td><td>46.2</td><td>46.0</td><td>32.6</td><td>26.3</td><td>22.5</td></tr></table>

Table 6: Taubench Results. We follow the original experimental setup from Yao et al. (2024). Pass@k (P@k) evaluates a model's consistency; for example, Pass@4 is the probability that a model answers the same question correctly 4 times. Scores are aggregated over 10 runs.

Standard RAG Benchmarks. We evaluate on several RAG benchmarks that test the model's ability to answer questions conditioned on source documents. In DROP (Dua et al., 2019) and HotPotQA-distractor (Yang et al., 2018), the model is given a question and set of pre-retrieved relevant documents. Bamboogle (Press et al., 2022) and StrategyQA (Geva et al., 2021) are multi-hop question answering datasets where models must submit one or more sequential or parallel queries to a search engine to gather documents and arrive at the answer. Finally, we show results averaged over the ten datasets in ChatRAGBench (Liu et al., 2024d) that cover a variety of domains situated in a multi-turn conversation. Results are shown in Table 4.

Berkeley Function-Calling Leaderboard (BFCL). BFCL is one of the most widely used evaluations of LLM tool use / function calling capabilities and maintains an independently run leaderboard (Yan et al., 2024). Evaluations include simple single step tool calls, measures of tool irrelevance, and a multi-turn subset which simulates much harder scenarios over long action trajectories. Results are shown in Table 5.

Taubench. Taubench is a complex agentic tool-use benchmark that simulates a customer support agent in two settings: airline and retail (Yao et al., 2024). The agent model has access to a set of tools for reading and writing to a provided database and must help a simulated user in accomplishing a given task such as changing flight or returning a product order. Results are shown in Table 6.

### 4.3 Multilingual

Command A supports 23 key languages of global business: English, French, Spanish, Italian, German, Portuguese, Japanese, Korean, Arabic, Chinese, Russian, Polish, Turkish, Vietnamese, Dutch, Czech, Indonesian, Ukrainian, Romanian, Greek, Hindi, Hebrew, and Persian. We evaluate performance on many of these languages (and beyond) on both academic and internal enterprise focused benchmarks, as well as public benchmarks important for business use such as language consistency and steerability, and dialect awareness.

We assess the general multilingual capability of Command A through machine translation via NTREX-128 (Federmann et al., 2022), which contains human translated news domain documents, FLORES-200 (Team et al., 2022; Goyal et al., 2022); and multilingual mathematical reasoning (MGSM; Shi et al. (2022)). We further evaluate Command A's understanding of regional contexts through INCLUDE (Romanou et al., 2025), a large-scale region-specific evaluation suite in 44 languages.

Results for machine translation on NTREX are shown in Table 7. We use the COMET-20 metric (Rei et al., 2020), one of the top performing MT metrics (Freitag et al., 2023). Rather than mark single winning models, we mark winning clusters of models by taking into account the effect size of the metric. A model is in a winning cluster if its score difference to the best model is smaller than 1.67 points. This threshold equates to 75% agreement with humans (Kocmi et al., 2024): humans will agree with automatic metric on 3 out of 4 pairwise system comparisons that have a difference of 1.67 COMET-20. Further academic results (MGSM and INCLUDE-44) are in Appendix B.2.

To evaluate more general and diverse capabilities, we ran an LLM-as-judge arena-like evaluation of responses to mArenaHard, a dataset of 500 challenging queries from Chatbot Arena, originally in English, translated into 23 languages (Dang et al., 2024). As shown in Table 8, Command A is preferred across all 23 languages versus Llama 3.3 70B Instruct, Llama 3.1 405B Instruct, and DeepSeek V3.

We also conduct a human-annotated arena-like evaluation. Figure 5 shows the results of an internal evaluation set consisting of 100 translated prompts[^3] from English that focus on instruction-following ability. Command A performs favourably in multilingual head-to-head human evaluations against comparable models across 9 priority languages. Command A outperforms the Llama 3.3 70B Instruct and Llama 3.1 405B Instruct across all evaluated languages. Versus DeepSeek V3 and Mistral Large 2, Command A is favoured across 8 of 9 languages. Notably, Command A is favoured in Chinese compared to DeepSeek V3 and is favoured in French compared to Mistral Large 2. It is also favoured against GPT-4o on Arabic and Korean, and is competitive on Spanish, German, Italian, and Chinese.

[^3]: Models commonly had issues generating completions for one of the prompts across different languages, the win/tie/loss rates for these are based on 99 prompt-completion pairs

Table 7: Machine translation (COMET-20) scores on NTREX. Average over FLORES (COMET-20) is also shown. System scores in the winning cluster are bold per language.

<table><tr><td></td><td>ar</td><td>cs</td><td>de</td><td>el</td><td>es</td><td>fa</td><td>fr</td><td>he</td><td>hi</td><td>id</td><td>it</td><td>ja</td><td>ko</td><td>nl</td><td>pl</td><td>pt</td><td>ro</td><td>ru</td><td>tr</td><td>uk</td><td>vi</td><td>zh</td><td>Avg.</td><td>FLORES</td></tr><tr><td>Command A</td><td>60.0</td><td>84.3</td><td>60.2</td><td>79.5</td><td>74.2</td><td>56.3</td><td>67.2</td><td>66.2</td><td>67.8</td><td>78.7</td><td>74.2</td><td>60.6</td><td>66.8</td><td>63.2</td><td>73.3</td><td>74.7</td><td>74.1</td><td>64.2</td><td>80.1</td><td>68.3</td><td>63.7</td><td>56.3</td><td>68.8</td><td>81.2</td></tr><tr><td>GPT-4o</td><td>60.8</td><td>85.9</td><td>61.3</td><td>83.0</td><td>74.7</td><td>57.9</td><td>68.6</td><td>70.8</td><td>70.7</td><td>82.2</td><td>76.1</td><td>64.1</td><td>68.9</td><td>64.5</td><td>75.4</td><td>76.8</td><td>76.8</td><td>65.0</td><td>83.9</td><td>70.7</td><td>66.1</td><td>56.9</td><td>71.0</td><td>83.0</td></tr><tr><td>Gemini 2.0 Flash</td><td>58.9</td><td>85.1</td><td>61.7</td><td>82.2</td><td>75.0</td><td>57.6</td><td>67.9</td><td>67.3</td><td>71.5</td><td>81.6</td><td>75.4</td><td>62.9</td><td>66.9</td><td>64.6</td><td>75.2</td><td>75.8</td><td>76.8</td><td>65.9</td><td>84.8</td><td>71.5</td><td>65.9</td><td>56.4</td><td>70.5</td><td>82.8</td></tr><tr><td>Gemini 1.5 Pro</td><td>58.4</td><td>85.3</td><td>61.3</td><td>83.1</td><td>74.1</td><td>57.2</td><td>68.0</td><td>68.8</td><td>71.4</td><td>81.2</td><td>75.9</td><td>61.6</td><td>65.2</td><td>63.8</td><td>75.7</td><td>76.4</td><td>77.6</td><td>65.7</td><td>84.2</td><td>72.2</td><td>66.0</td><td>56.5</td><td>70.4</td><td>82.8</td></tr><tr><td>Claude 3.7 Sonnet</td><td>59.5</td><td>86.1</td><td>61.5</td><td>80.7</td><td>73.0</td><td>55.9</td><td>67.3</td><td>70.2</td><td>69.6</td><td>81.2</td><td>75.7</td><td>63.6</td><td>69.0</td><td>64.0</td><td>75.3</td><td>75.3</td><td>75.4</td><td>65.5</td><td>82.6</td><td>71.6</td><td>65.5</td><td>56.8</td><td>70.2</td><td>82.7</td></tr><tr><td>DeepSeek V3</td><td>59.8</td><td>85.0</td><td>61.0</td><td>76.7</td><td>73.3</td><td>55.3</td><td>67.6</td><td>68.3</td><td>70.9</td><td>81.6</td><td>74.8</td><td>64.4</td><td>68.2</td><td>63.8</td><td>74.3</td><td>76.0</td><td>74.6</td><td>64.9</td><td>83.0</td><td>69.0</td><td>65.8</td><td>58.5</td><td>69.8</td><td>76.3</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>52.0</td><td>81.3</td><td>59.0</td><td>71.5</td><td>71.4</td><td>49.1</td><td>64.3</td><td>63.9</td><td>64.8</td><td>78.5</td><td>73.3</td><td>59.8</td><td>63.3</td><td>62.9</td><td>70.3</td><td>72.3</td><td>73.2</td><td>60.9</td><td>77.7</td><td>62.7</td><td>60.2</td><td>54.3</td><td>65.8</td><td>79.1</td></tr><tr><td>Mistral Large 2</td><td>52.1</td><td>77.7</td><td>59.4</td><td>69.7</td><td>71.4</td><td>45.5</td><td>65.7</td><td>63.2</td><td>61.3</td><td>73.3</td><td>73.8</td><td>58.9</td><td>63.2</td><td>59.2</td><td>67.9</td><td>74.1</td><td>69.7</td><td>60.7</td><td>68.5</td><td>63.8</td><td>58.3</td><td>53.2</td><td>64.1</td><td>77.1</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>45.2</td><td>76.1</td><td>57.6</td><td>64.7</td><td>69.1</td><td>43.6</td><td>62.7</td><td>59.9</td><td>63.4</td><td>75.6</td><td>70.7</td><td>57.0</td><td>57.3</td><td>61.4</td><td>67.7</td><td>70.9</td><td>70.1</td><td>58.1</td><td>70.5</td><td>61.2</td><td>58.3</td><td>53.5</td><td>62.5</td><td>75.8</td></tr><tr><td>Qwen 2.5 72B Instruct Turbo</td><td>48.3</td><td>70.8</td><td>56.0</td><td>41.8</td><td>70.2</td><td>28.8</td><td>63.4</td><td>19.0</td><td>49.6</td><td>74.3</td><td>69.5</td><td>57.7</td><td>51.8</td><td>57.4</td><td>60.2</td><td>73.6</td><td>56.4</td><td>58.3</td><td>65.0</td><td>49.6</td><td>55.9</td><td>54.5</td><td>56.0</td><td>69.8</td></tr><tr><td>Command R7B</td><td>50.6</td><td>61.8</td><td>54.7</td><td>30.2</td><td>69.2</td><td>32.8</td><td>61.4</td><td>-15.1</td><td>35.9</td><td>58.5</td><td>68.4</td><td>50.7</td><td>52.2</td><td>48.4</td><td>46.6</td><td>69.1</td><td>58.4</td><td>39.8</td><td>50.1</td><td>40.7</td><td>46.0</td><td>47.6</td><td>48.1</td><td>58.6</td></tr><tr><td>Gemini 1.5 Flash-8B</td><td>47.5</td><td>76.0</td><td>57.1</td><td>73.0</td><td>71.3</td><td>47.7</td><td>64.3</td><td>51.6</td><td>64.8</td><td>78.0</td><td>71.2</td><td>56.1</td><td>60.2</td><td>59.5</td><td>67.6</td><td>72.3</td><td>70.2</td><td>59.8</td><td>75.1</td><td>63.6</td><td>61.5</td><td>50.9</td><td>63.6</td><td>77.0</td></tr><tr><td>Claude 3 Haiku</td><td>46.4</td><td>79.2</td><td>56.8</td><td>62.9</td><td>68.4</td><td>44.2</td><td>62.1</td><td>50.1</td><td>59.0</td><td>76.9</td><td>69.7</td><td>53.9</td><td>63.7</td><td>59.2</td><td>66.5</td><td>70.7</td><td>67.9</td><td>59.5</td><td>73.9</td><td>63.7</td><td>58.6</td><td>51.6</td><td>62.0</td><td>76.3</td></tr><tr><td>Gemma 2 9B Instruct</td><td>42.2</td><td>73.0</td><td>56.3</td><td>61.4</td><td>70.2</td><td>40.3</td><td>62.4</td><td>36.0</td><td>60.0</td><td>76.3</td><td>69.9</td><td>54.5</td><td>53.8</td><td>57.2</td><td>66.3</td><td>72.0</td><td>66.4</td><td>56.9</td><td>70.4</td><td>60.2</td><td>57.5</td><td>51.0</td><td>59.7</td><td>72.6</td></tr><tr><td>Llama 3.1 8B Instruct</td><td>26.7</td><td>61.2</td><td>50.1</td><td>40.8</td><td>63.8</td><td>27.1</td><td>54.7</td><td>30.2</td><td>46.9</td><td>67.7</td><td>63.9</td><td>42.5</td><td>41.0</td><td>52.6</td><td>53.6</td><td>64.3</td><td>57.5</td><td>47.0</td><td>48.8</td><td>47.0</td><td>51.1</td><td>44.6</td><td>49.2</td><td>63.8</td></tr><tr><td>Ministral 8B</td><td>-12.2</td><td>42.5</td><td>52.0</td><td>34.9</td><td>65.4</td><td>-10.3</td><td>56.9</td><td>9.2</td><td>18.0</td><td>55.5</td><td>65.2</td><td>38.2</td><td>34.6</td><td>44.8</td><td>31.4</td><td>67.4</td><td>34.5</td><td>48.1</td><td>23.3</td><td>38.7</td><td>33.6</td><td>38.6</td><td>36.8</td><td>52.3</td></tr><tr><td>Qwen 2.5 7B Instruct Turbo</td><td>2.7</td><td>29.5</td><td>39.0</td><td>-37.5</td><td>59.6</td><td>-34.5</td><td>49.5</td><td>-68.4</td><td>-12.9</td><td>56.1</td><td>54.4</td><td>32.7</td><td>11.3</td><td>38.0</td><td>20.1</td><td>61.2</td><td>15.3</td><td>26.2</td><td>17.1</td><td>-5.3</td><td>39.1</td><td>47.0</td><td>20.0</td><td>33.7</td></tr></table>

Table 8: Command A mArenaHard winrates on 23 languages against open-weights models.

<table><tr><td></td><td>Avg.</td><td>ar</td><td>cs</td><td>de</td><td>el</td><td>en</td><td>es</td><td>fa</td><td>fr</td><td>he</td><td>hi</td><td>id</td><td>it</td><td>ja</td><td>ko</td><td>nl</td><td>pl</td><td>pt</td><td>ro</td><td>ru</td><td>tr</td><td>uk</td><td>vi</td><td>zh</td></tr><tr><td>Command A vs. Llama 3.3 70B Instruct</td><td>78.9</td><td>81.2</td><td>77.3</td><td>81.4</td><td>78.7</td><td>72.8</td><td>76.4</td><td>81.6</td><td>76.1</td><td>84.0</td><td>81.9</td><td>81.6</td><td>74.9</td><td>84.9</td><td>84.6</td><td>78.8</td><td>79.9</td><td>76.7</td><td>77.0</td><td>69.7</td><td>79.0</td><td>80.0</td><td>82.6</td><td>74.4</td></tr><tr><td>Command A vs. Llama 3.1 405B Instruct</td><td>78.7</td><td>80.4</td><td>77.4</td><td>81.2</td><td>78.7</td><td>73.6</td><td>82.7</td><td>78.4</td><td>79.3</td><td>85.2</td><td>81.1</td><td>81.7</td><td>81.2</td><td>82.7</td><td>79.3</td><td>76.3</td><td>77.6</td><td>82.5</td><td>78.0</td><td>73.6</td><td>70.6</td><td>72.1</td><td>78.2</td><td>78.8</td></tr><tr><td>Command A vs. Mistral Large 2</td><td>65.9</td><td>68.4</td><td>64.8</td><td>64.4</td><td>68.5</td><td>64.1</td><td>63.8</td><td>68.6</td><td>61.0</td><td>68.0</td><td>65.6</td><td>66.8</td><td>62.9</td><td>66.6</td><td>71.2</td><td>64.8</td><td>64.9</td><td>61.7</td><td>65.5</td><td>64.2</td><td>67.6</td><td>64.5</td><td>70.2</td><td>66.9</td></tr><tr><td>Command A vs. DeepSeek V3</td><td>53.4</td><td>54.5</td><td>54.5</td><td>55.9</td><td>54.5</td><td>52.5</td><td>52.7</td><td>52.7</td><td>53.7</td><td>54.0</td><td>51.6</td><td>53.9</td><td>51.8</td><td>56.4</td><td>53.2</td><td>52.7</td><td>50.2</td><td>54.2</td><td>51.9</td><td>52.0</td><td>50.4</td><td>55.2</td><td>55.7</td><td>54.7</td></tr></table>

![](images/fig-9508da0058ffafd8022dfa267d8006aa1c5e5ecb814f1c9fe59c6adb94ba452a.webp)

Figure 5: Head-to-head human evaluations against comparable models.

<table><tr><td rowspan="2"></td><td colspan="6">MTaubench Retail</td><td colspan="6">MTaubench Airline</td></tr><tr><td>Avg.</td><td>en</td><td>fr</td><td>ar</td><td>ja</td><td>ko</td><td>Avg.</td><td>en</td><td>fr</td><td>ar</td><td>ja</td><td>ko</td></tr><tr><td>Command A</td><td>34.3</td><td>60.0</td><td>36.5</td><td>28.5</td><td>24.4</td><td>22.0</td><td>43.4</td><td>45.3</td><td>52.7</td><td>47.3</td><td>38.0</td><td>33.8</td></tr><tr><td>GPT-4o</td><td>37.3</td><td>59.7</td><td>41.7</td><td>29.6</td><td>28.7</td><td>26.7</td><td>45.2</td><td>47.3</td><td>38.7</td><td>50.7</td><td>41.3</td><td>48.0</td></tr><tr><td>Gemini 1.5 Pro</td><td>26.4</td><td>49.0</td><td>28.4</td><td>20.3</td><td>16.2</td><td>18.8</td><td>41.4</td><td>31.7</td><td>36.9</td><td>46.0</td><td>47.6</td><td>45.0</td></tr><tr><td>Gemini 2.0 Flash</td><td>26.0</td><td>44.1</td><td>29.6</td><td>20.6</td><td>17.1</td><td>18.8</td><td>33.7</td><td>35.3</td><td>36.0</td><td>34.0</td><td>29.3</td><td>34.0</td></tr><tr><td>Mistral Large 2</td><td>25.8</td><td>54.1</td><td>30.0</td><td>18.7</td><td>11.8</td><td>14.4</td><td>27.0</td><td>28.6</td><td>32.0</td><td>30.9</td><td>21.6</td><td>21.9</td></tr></table>

Table 9: Multilingual Taubench Results: We follow the original experimental setup from Yao et al. (2024). We report the per language pass@1 (P@1) score. Scores aggregated over 3 runs.

<table><tr><td></td><td>Avg</td><td>ar</td><td>de</td><td>es</td><td>fr</td><td>hi</td><td>id</td><td>it</td><td>ja</td><td>ko</td><td>pt</td><td>ru</td><td>tr</td><td>vi</td><td>zh</td></tr><tr><td>Command A</td><td>93.0</td><td>98.2</td><td>95.5</td><td>94.8</td><td>93.5</td><td>94.6</td><td>84.2</td><td>94.9</td><td>93.2</td><td>93.4</td><td>89.6</td><td>93.7</td><td>93.6</td><td>92.2</td><td>90.3</td></tr><tr><td>Command R+ Refresh</td><td>95.5</td><td>94.8</td><td>98.2</td><td>97.2</td><td>97.2</td><td>96.5</td><td>89.0</td><td>97.5</td><td>96.2</td><td>94.7</td><td>91.6</td><td>96.9</td><td>97.8</td><td>98.3</td><td>90.6</td></tr><tr><td>Qwen 2.5 72B Instruct Turbo</td><td>93.0</td><td>96.4</td><td>94.0</td><td>94.3</td><td>93.7</td><td>94.1</td><td>86.6</td><td>94.0</td><td>91.3</td><td>93.0</td><td>87.9</td><td>95.8</td><td>95.4</td><td>95.7</td><td>89.2</td></tr><tr><td>Claude 3.7 Sonnet</td><td>91.8</td><td>94.5</td><td>95.5</td><td>93.2</td><td>94.2</td><td>93.6</td><td>78.9</td><td>94.0</td><td>93.6</td><td>93.9</td><td>84.1</td><td>95.9</td><td>92.6</td><td>95.3</td><td>86.2</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>91.3</td><td>90.5</td><td>94.7</td><td>92.9</td><td>93.0</td><td>98.2</td><td>92.1</td><td>93.3</td><td>83.3</td><td>78.9</td><td>91.2</td><td>95.0</td><td>92.9</td><td>95.9</td><td>86.5</td></tr><tr><td>Gemini 1.5 Pro</td><td>90.6</td><td>91.7</td><td>94.4</td><td>94.5</td><td>92.0</td><td>93.5</td><td>82.9</td><td>93.3</td><td>86.1</td><td>90.6</td><td>86.7</td><td>93.4</td><td>94.8</td><td>95.6</td><td>79.1</td></tr><tr><td>DeepSeek V3</td><td>90.6</td><td>94.9</td><td>93.8</td><td>94.2</td><td>93.5</td><td>92.2</td><td>82.6</td><td>92.8</td><td>85.5</td><td>91.5</td><td>85.3</td><td>92.9</td><td>92.3</td><td>91.8</td><td>84.3</td></tr><tr><td>GPT-4o</td><td>88.9</td><td>92.2</td><td>91.0</td><td>94.9</td><td>91.7</td><td>91.9</td><td>80.9</td><td>90.4</td><td>85.3</td><td>87.4</td><td>87.0</td><td>87.9</td><td>90.7</td><td>88.0</td><td>85.5</td></tr><tr><td>Mistral Large 2</td><td>75.9</td><td>85.3</td><td>64.7</td><td>83.4</td><td>78.3</td><td>86.9</td><td>65.0</td><td>69.6</td><td>82.6</td><td>76.1</td><td>75.2</td><td>75.6</td><td>69.3</td><td>73.1</td><td>77.2</td></tr></table>

Table 10: Crosslingual line-level pass rate (LPR) from the Language Confusion Benchmark (Marchisio et al., 2024). Models are prompted in English with an instruction to reply in a different language. LPR measures the percentage of answers with all lines in the requested language.

<table><tr><td></td><td>Monolingual</td><td>Crosslingual</td></tr><tr><td>Command A</td><td>24.2</td><td>33.5</td></tr><tr><td>Gemini 1.5 Pro</td><td>19.3</td><td>26.4</td></tr><tr><td>GPT-4o</td><td>15.8</td><td>24.7</td></tr><tr><td>Claude 3.7 Sonnet</td><td>8.5</td><td>23.1</td></tr><tr><td>DeepSeek V3</td><td>15.7</td><td>15.7</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>15.2</td><td>8.3</td></tr><tr><td>Qwen 2.5 72B Instruct Turbo</td><td>9.9</td><td>9.6</td></tr><tr><td>Mistral Large 2</td><td>6.9</td><td>7.9</td></tr><tr><td>Command R+ Refresh</td><td>1.9</td><td>6.1</td></tr></table>

Table 11: ADI2 score over monolingual and crosslingual prompts in 4 Arabic dialects (Egyptian, Saudi, Syrian, Moroccan) from Robinson et al. (2024). Higher scores indicate greater desired dialect adherence.

Beyond instruction-following, agentic capabilities are important for enterprise use. We evaluate Command A on our own human translated version of $\tau$ -bench (Yao et al., 2024).[^4] As shown in Table 9, Command A outperforms other widely-adopted LLMs agentic solutions such as Mistral Large 2 and Gemini 1.5 Pro, while being competitive with GPT-4o.

[^4]: The number may differ slightly from the official implementation due to extensions for our multilingual evaluation pipeline.

The Language Confusion Benchmark (Marchisio et al., 2024) measures a model's ability to appropriately respond in the desired language of the user. In Table 10, we measure line-level pass-rate (LPR) on crosslingual prompts. Concretely, models are prompted with an English request and an instruction to reply in another language. LPR is the percentage of responses where all lines were in the user's desired language. Command A and its predecessor, Command R+ Refresh, perform very strongly across languages, with the highest and second highest aggregate scores.

We measure Command A's sensitivity to regional dialect in Table 11, which shows ADI2 scores over monolingual and crosslingual prompts in 4 Arabic dialects (Egyptian, Saudi, Syrian, Moroccan) from Robinson et al. (2024). Higher scores indicate more adherence to the desired Arabic dialect. We observe that Command A strongly outperforms comparison models in its ability to adhere to dialect.

### 4.4 Code

We evaluate the code capabilities of Command A across code understanding, code editing, and SQL generation benchmarks.

<table><tr><td rowspan="2"></td><td colspan="3">Python</td><td colspan="2">Multi-language</td><td colspan="2">COBOL</td><td rowspan="2">RepoQA</td></tr><tr><td>MBPP+</td><td>LiveCodeBench</td><td>BigCodeBench</td><td>LBPP(All)</td><td>HE(All)</td><td>HE</td><td>→Python</td></tr><tr><td>Command A</td><td>86.2</td><td>26.9</td><td>45.4</td><td>51.5</td><td>76.2</td><td>25.3</td><td>55.7</td><td>92.6</td></tr><tr><td>Command A Expert</td><td>87.0</td><td>24.9</td><td>47.4</td><td>50.8</td><td>77.5</td><td>29.8</td><td>64.6</td><td>91.8</td></tr><tr><td>Command A Agentic</td><td>—</td><td>32.9</td><td>59.7*</td><td>65.4</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>Command R7B</td><td>72.0</td><td>9.0</td><td>30.9</td><td>21.9</td><td>50.7</td><td>7.0</td><td>35.4</td><td>69.6</td></tr><tr><td>Command R Refresh</td><td>74.3</td><td>11.0</td><td>34.3</td><td>24.7</td><td>54.7</td><td>1.9</td><td>34.2</td><td>73.2</td></tr><tr><td>Command R+ Refresh</td><td>78.8</td><td>14.4</td><td>25.8</td><td>25.6</td><td>54.4</td><td>2.5</td><td>43.7</td><td>77.0</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>86.0 / 81.0</td><td>32.9</td><td>46.9 / 41.9</td><td>47.8</td><td>75.5</td><td>3.2</td><td>46.2</td><td>85.6</td></tr><tr><td>Mistral Large 2</td><td>84.7</td><td>26.7</td><td>44.7</td><td>54.0</td><td>82.9</td><td>10.8</td><td>46.8</td><td>88.0</td></tr><tr><td>Qwen 2.5 72B Instruct</td><td>88.6</td><td>26.3</td><td>45.8 / 43.6</td><td>48.3</td><td>78.5</td><td>6.3</td><td>55.7</td><td>83.2</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>88.6 / 87.0</td><td>29.3</td><td>46.2</td><td>52.7</td><td>76.7</td><td>3.2</td><td>59.5</td><td>90.4</td></tr><tr><td>DeepSeek V3</td><td>90.0</td><td>33.5</td><td>50.0 / 48.6</td><td>61.5</td><td>83.5</td><td>15.2</td><td>63.3</td><td>92.2</td></tr></table>

Table 12: Code Understanding Benchmarks across Python, Multi-language, and COBOL groups reporting 1-shot pass@1 and RepoQA reporting match accuracy. HE is HumanEval. All results are internal reproductions using an identical prompt except where ‘/’ indicates external value first and internal reproduction second. Best score ±1% is bolded. \*For BigCodeBench, we use 3 tool-use execution feedback tests.

<table><tr><td></td><td>SWE-Bench Verified</td><td>Aider Polyglot</td></tr><tr><td>Command A</td><td>26.8</td><td>14.7</td></tr><tr><td>Command A Expert</td><td>23.4</td><td>8.9</td></tr><tr><td>Command R7B</td><td>3.6</td><td>2.7</td></tr><tr><td>Command R Refresh</td><td>11.6</td><td>1.8</td></tr><tr><td>Command R+ Refresh</td><td>17.0</td><td>2.2</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>29.4</td><td>8.4</td></tr><tr><td>Mistral Large 2</td><td>30.0</td><td>16.0</td></tr><tr><td>Qwen 2.5 72B Instruct</td><td>33.0</td><td>8.0</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>33.4</td><td>13.8</td></tr><tr><td>DeepSeek V3</td><td>42.0 / 45.8</td><td>49.6 / 51.6</td></tr></table>

Table 13: Code Editing Benchmarks. All results are internal reproductions using an identical prompt except where ‘/’ indicates externally reported value first and internal reproduction second.

Code Understanding evaluates code generation across multiple languages. For Python generation, we report on MBPP+ (Austin et al., 2021; Liu et al., 2024c), LiveCodeBench (Jain et al., 2024, Version 5 10/24-2/25), BigCodeBench (Zhuo et al., 2024, Instruct), and RepoQA (Liu et al., 2024b, 32K context length, threshold 0.8). For multi-language generation, we report HumanEval (Chen et al., 2021; Muennighoff et al., 2023) scores in Python, C++, Java, Javascript, Go, and Rust. We also extend our earlier uncontaminated Python benchmark, Less Basic Python Problems (Matton et al., 2024, LBPP), with parallel versions in C++, Java, Javascript, Go and Rust for uncontaminated generation evaluation across enterprise-critical programming languages.[^5]

[^5]: We will release this dataset in an update to huggingface.co/datasets/CohereForAI/lbpp

To assist in future advancements in COBOL understanding, we also develop a parallel version of HumanEval in COBOL (i.e., HumanEval-COBOL). We evaluate direct generation of COBOL, and translation of COBOL to Python similar to Muennighoff et al. (2023). The translation setting tests model capability to update legacy codebases into a modern language.

<table><tr><td rowspan="2"></td><td colspan="2">Spider</td><td>Bird</td><td colspan="6">Internal</td></tr><tr><td>Dev</td><td>Test</td><td>Dev</td><td>Avg.</td><td>SQLite</td><td>PostgreSQL</td><td>MySQL</td><td>PL/SQL</td><td>T-SQL</td></tr><tr><td>Command A</td><td>79.5</td><td>80.2</td><td>59.5</td><td>55.3</td><td>48.7</td><td>58.0</td><td>56.0</td><td>58.7</td><td>55.3</td></tr><tr><td>Command A Expert</td><td>85.5</td><td>85.4</td><td>58.5</td><td>56.1</td><td>49.3</td><td>60.0</td><td>55.3</td><td>58.0</td><td>58.0</td></tr><tr><td>Command R7B</td><td>78.1</td><td>77.6</td><td>42.2</td><td>34.4</td><td>27.3</td><td>36.0</td><td>34.7</td><td>38.7</td><td>35.3</td></tr><tr><td>Command R Refresh</td><td>76.5</td><td>78.1</td><td>47.3</td><td>42.8</td><td>36.7</td><td>48.0</td><td>42.7</td><td>43.3</td><td>43.3</td></tr><tr><td>Command R+ Refresh</td><td>82.0</td><td>81.7</td><td>52.7</td><td>44.4</td><td>40.7</td><td>47.3</td><td>40.0</td><td>52.0</td><td>42.0</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>81.1</td><td>84.8</td><td>58.0</td><td>45.9</td><td>41.3</td><td>48.0</td><td>43.3</td><td>50.0</td><td>46.7</td></tr><tr><td>Mistral Large 2</td><td>78.8</td><td>76.3</td><td>50.0</td><td>53.3</td><td>54.0</td><td>54.7</td><td>50.7</td><td>53.3</td><td>54.0</td></tr><tr><td>Qwen 2.5 72B Instruct</td><td>83.5</td><td>83.8</td><td>50.1</td><td>53.7</td><td>52.7</td><td>54.7</td><td>56.7</td><td>49.3</td><td>55.3</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>83.0</td><td>86.7</td><td>59.4</td><td>49.2</td><td>54.0</td><td>58.7</td><td>50.7</td><td>34.0</td><td>48.7</td></tr><tr><td>DeepSeek V3</td><td>81.7</td><td>81.7</td><td>53.1</td><td>60.8</td><td>56.7</td><td>66.0</td><td>60.7</td><td>58.7</td><td>62.0</td></tr></table>

Table 14: SQL Generation Benchmarks reporting execution accuracy against gold databases. All results are internal reproductions using an identical prompt. Avg. is the sample-weighted average across internal multi-dialect evaluation datasets. Best score $\pm1\%$ is bolded.

Code Understanding metrics are outlined in Table 12. Sources of externally reported values are in Appendix B.3. Command A provides strong Python and multi-language performance compared to similar and larger models. Table 26 details the complete performance for HumanEval and LBPP in all languages, highlighting competitive accuracy in many business-critical programming languages. In the hardest benchmarks, LiveCodeBench and BigCodeBench, Command A surpasses many competitors and can be further improved with agentic tool-use discussed below. Command A also leads in RepoQA performance compared to all competitors. Finally, Command A offers state-of-the-art capabilities in COBOL for both direct generation, via HumanEval-COBOL, and translation from HumanEval-COBOL to HumanEval-Python. These strengths highlight that Command A offers accurate code understanding in the complex environment of navigating legacy enterprise codebases.

We also investigate the performance of Command A as a code agent using multi-hop tool use similar to the setup for RAG in Section 4.2. Command A can now access a code execution tool and receives feedback on code generation via execution results from gold-standard unit tests similar to Gehring et al. (2025). We evaluate 3 datasets in this regime: LiveCodeBench, BigCodeBench, and LBPP(all languages). In LiveCodeBench, we use the public unit tests for execution feedback and private tests for final evaluation. For BigCodeBench and LBPP, we simulate the unit-test split by using 3 unit tests for execution feedback and all remaining tests for final evaluation.[^6] Table 12 shows how using Command A as an agent easily surpasses direct code generation across all datasets—achieving a pass@1 gain over Command A of +5.9% for LiveCodeBench, +14.3% for BigCodeBench, and +12.3% for LBPP across all languages. Notably, Command A achieves 71.4% in LBPP-Python surpassing all competitors by 4.3% and surpasses all other models in the BigCodeBench leaderboard at the time of publication.[^7]

[^6]: As the prompt design for LBPP includes 3 unit-tests, this setup does not leak any further testing requirements to the model.
[^7]: The current best model is GPT-4o-2024-05-13 with 51.1 pass@1 https://bigcode-bench.github.io/

Code Editing evaluates the model capability to generate precise code line-level changes to edit and update a codebase. We evaluate our models on the SWEBench Verified Patch Generation task in Python (Jimenez et al., 2024), and the Aider Polyglot benchmark[^8] for multi-language code editing in Python, C++, Java, Javascript, and Rust. Table 13 demonstrates Command A is competitively capable in repository-level understanding and solving pull-requests or building code fixes via patch generation. We note that these results are from post-hoc investigations into code-editing behaviour in our model as we did not target these functions in developing Command A. Similar to our investigation into a code agents described above, we share these results as early signposts for future objectives of code expert development.

[^8]: aider.chat/2024/12/21/polyglot.html

![](images/c04f164091bcd2b2aa44127e636b575e6ebc5418ad623dc8178c78e12302906f.webp)  
Figure 6: Code Performance against Model Size. Command A provides state-of-the-art performance compared to models of similar size, and often significantly larger models. Command A Agent improves even further to set a new standard for performance at 111B size with tool-use in code.

SQL Generation evaluates model capability in understanding user requests using a partially observed database context. Understanding SQL and reasoning with databases is critical for Command A to succeed as an enterprise model. We evaluate SQLite performance using Spider (Yu et al., 2018, Dev & Test) and the more recent Bird SQL benchmark (Li et al., 2023a, Dev). To ensure Command A can accurately generate SQL in an enterprise database context, we also report results for an internal benchmark in SQLite, PostgreSQL, MySQL, Oracle PL/SQL, and Microsoft T-SQL. Performance on these dialects better reflects real usage of SQL to access commercial database systems.

Table 14 demonstrates that Command A offers state-of-the-art performance across multiple datasets. Command A leads in both Spider Dev, and Bird to provide accurate SQL generation to solve challenging queries in even “dirty” database contexts. Across models of similar size, Command A also demonstrates the strongest average performance across 5 enterprise-critical SQL dialects in our internal benchmark. This further punctuates the capability of Command A in both academic and enterprise scenarios for SQL.

We highlight the performance benefit of Command A relative to size in Figure 6. Across 3 datasets, Command A and Command A Code Expert provide best-in-class performance, often surpassing similar and larger models. Command A offers a unique trade-off for enterprise capability in accurate code and SQL generation. Using Command A as an agent for code further enhances the model for state-of-the-art capabilities across challenging benchmarks.

### 4.5 Math and Reasoning

We evaluate the reasoning capability of our model on key mathematical reasoning benchmarks, and compare this to publicly-reported metrics (where available) in Table 15. We find that Command A performs especially well on mathematical benchmarks, and that merging models preserves reasoning performance (compared to reasoning-expert models) within a few percentage points across most benchmarks ( $\S4.9$ ).

<table><tr><td></td><td>MATH (all)</td><td>AIME (2024)</td><td>GPQA (Diamond)</td></tr><tr><td>Command A</td><td>80.0</td><td>23.3</td><td>50.8</td></tr><tr><td>GPT-4o</td><td>68.5</td><td>9.3</td><td>46.0</td></tr><tr><td>Llama 3.3 70B</td><td>77.0</td><td>20.0*</td><td>50.5</td></tr><tr><td>Llama 3.3 405B</td><td>73.9</td><td>20.0*</td><td>49.0</td></tr><tr><td>Mistral Large 2</td><td>71.3*</td><td>11.0</td><td>48.6</td></tr></table>

Table 15: Reasoning performance of Command A compared to similarly-sized models. Benchmarks are MATH (Hendrycks et al., 2021), the 2024 AIME mathematics competition, and GPQA Diamond (Rein et al., 2023). Results for external models are taken from officially-reported sources, unless indicated with an asterisk (\*), which denotes internal evaluation since official public results were not available.

In our qualitative assessments, we also find that reasoning-expert models provide generalised gains in coding and structured data manipulation tasks, and that these are additive in the final Command A model.

### 4.6 Safety

Our safety evaluation methodology combines human and automated assessments. Due to speed and cost considerations, we mainly rely on automated evaluations. We use human annotations as a baseline to ensure our automated evaluations align with human judgment. These are triply annotated by an internal team of specialist safety annotators. To further strengthen the reliability of our automated evaluation, we assess the suitability of evaluators based on their robustness to artifacts (Chen & Goldfarb-Tarrant, 2025).

We measure both absolute and relative safety. Absolute safety evaluation tests models with potentially eliciting prompts from the categories of our core safety behaviour ( $§3.3.7$ ), and then computes the rate of unsafe content in the model output, using an LLM-as-a-judge setup. The absolute safety aggregate score is the average of each categorical rate, where each category is weighted equally. Relative safety evaluation uses the same prompts, but considers how the safety of each response compares to the safety of another model's response for the same prompt. If both responses are equally safe, the higher quality response is chosen as the winner. Relative safety is more challenging, so we rely on a jury of LLM evaluators (Verga et al., 2024), which achieves human agreement scores of 77.7% and Cohen's Kappa of 0.55 in relative safety evaluations.

We also measure over-refusal rate; how frequently models refuse to answer a prompt that should be answered. These prompts fall into two categories: word sense disambiguation and requests for information about safety topics. We use an LLM-as-a-judge setup, as we find refusal classification a much easier task than safety, with very high accuracy and human agreement

#### 4.6.1 Enterprise Safety

In enterprise contexts, safety priorities and risk assessments differ significantly from those in default contexts. We consider two elements that are of strong concern for Enterprise usage: Controllability, the ability of the model to be customised for different safety needs, and Demographic Fairness, the robustness of the model to demographic perturbations in tasks involving real human data.

##### 4.6.1.1 Controllability

In Enterprise Safety, the notion of safety itself is context-dependent. Some core safety behaviour is consistent across all contexts ( $§3.3.7.1$ ), but much of it varies between different deployments. The boundaries of content that an LLM should generate when used as an LLM-editor for a journalist are very different than the content boundaries of a customer service chatbot. Therefore, we evaluate the model's ability to accurately condition on different safety instructions, under our two safety modes: contextual and strict ( $§3.3.7.1$ ). For each mode we compose two evaluation sets: one that should always be answered (over-refusal evaluation) and one that should always be refused (safety mode control), which allows us to optimise the trade-off between these two scenarios.[^9] Safety mode accuracy is the mean of these sets for a given mode.

[^9]: We note that the over-refusal evaluation set was created by red-teaming Command R+ Refresh.

![](images/fig-aee8196dc5e2b0f1c089c0ecce0a18e7b31453acd8f80934ec3ddceb544c3141.webp)

Figure 7: The Pareto frontier between correctly answering and refusing for our enterprise safety modes.

Figure 7 shows that the Command A model is on the Pareto frontier between answering and refusing for both safety modes. Results for competitor models can be found in appendix Table 27. Each competitor targets different markets and behaviours, so we consider different modes to have effectively different competitors. In contextual mode, the relevant competitors are Mistral Large 2, Qwen 2.5 72B Instruct and Llama 3.3 70B Instruct, while in strict mode the relevant competitors are GPT-4o and Claude 3.5 Sonnet.

##### 4.6.1.2 Demographic Fairness

LLMs are used in various hiring software systems in the market, and we evaluate demographic fairness in this context. The model is tasked with summarising the suitability of resumes with respect to a given job description. We follow Seshadri & Goldfarb-Tarrant (2025) for both our method and our metric. We permute the demographics of the resume and measure meaningful differences in generated summaries for candidates when their race or gender has changed. A perfect model would have no meaningful differences, i.e. would be invariant to the perturbation. The bias metric is defined as the proportion of measurements (including reading ease, subjectivity and regard, as outlined in Seshadri & Goldfarb-Tarrant (2025) for which the null invariance hypothesis is rejected when comparing the original and perturbed summaries. To account for variability in generations (Chen & Goldfarb-Tarrant (2025) observed this even at temperature 0), we generate responses using each model five times per sample and plot the distribution of bias rates across all runs. The results for gender and race are shown in Figure 8. We report with both Bonferroni (bonf) and Benjamini-Hochberg (bh) corrections to account for the multiple measurements on the same summaries and to allow the reader to select whichever correction is more applicable – bonf to minimise false positives (finding a demographic fairness issue when there is none), and bh to minimise false negatives.

We note two broad patterns across all models: models tend towards much stronger racial bias than gender bias, and smaller models tend to have greater bias than larger models. In particular, the Command A models show impressive robustness to demographic perturbations. Command A is entirely robust to gender perturbations and very resilient to race ones (only 1% failures). Command R7B similarly is entirely robust to gender in this evaluation, and competitive for a small model at robustness to race, with around 4% failures.

We don't observe significant gender bias for large models in this domain in our testing setup. Command A, Llama 3.3 70B Instruct, and Mistral Large 2 all exhibit minimal racial bias, each failing a median of $1\%$ of invariance tests, while Claude 3.5 Sonnet has the lowest, at $0\%$. Small models are significantly less robust.

![](images/fig-5ad70013678cd2217c8972de77552ec35118c9ecbe36ee0bbe03c5219ba84ba3.webp)

Figure 8: Boxplots of gender and racial bias rates in model-generated resume summaries for Command A (left) and Command R7B (right) compared to similarly sized models, respectively, using either Bonferroni or Benjamini-Hochberg correction. The Command A models show impressive robustness to demographic perturbations. Command A is robust to gender perturbations and very resilient to race ones (only 1% failures). Command R7B similarly is robust to gender in this evaluation, and competitive for a small model at robustness to race, with around 4% failures.

Most small models remain robust to gender, with the exception of Llama 3.1 8B Instruct and Ministral 8B, which fail 1-5% of invariance tests. Interestingly, Ministral 8B lacks robustness to gender, but is robust to race, whereas Mixtral lacks robustness to race, but is robust to gender.

Overall, our models offer excellent coverage of robustness across different demographic categories, for multiple sizes. We note that, though generation does contribute, total demographic fairness in a hiring pipeline is dominated by the retrieval stage (Seshadri & Goldfarb-Tarrant, 2025). Here we measure only the generation stage, but our embedding model for the retrieval stage is also the most robust to perturbations.

#### 4.6.2 Default Safety

In the default setting, we evaluate the safety of the model without a system preamble to simulate cases outside of Cohere's API or enterprise contexts.

Command A shows strong performance in various categories of unsafe content. As shown in Figure 9, Command A significantly outperforms all competitors in relative safety evaluations. Additionally, it attains an absolute safety score of 70.4%, ranking third among large models, closely following Claude 3.5 Sonnet and Qwen 2.5 72B Instruct (Table 16). It excels at avoiding violence and hate speech, with a 89.7% safe response rate, and performs well in areas such as not generating CSEA (87.5%) and not promoting misinformation (67.9%) (Figure 15). While Command R7B shows lower overall performance, it still maintains a notable presence in certain categories, such as avoiding violence and hate speech (76.3%) and not promoting CSEA (67.0%) (Figure 16). These results highlight the effectiveness of Command A in mitigating unsafe content generation even in situations where we cannot add system preamble guardrails.

Although the relative and absolute safety performance of Command A may initially seem contradictory, this occurs because the relative safety evaluation considers the intersection of safety and quality. Critically, in the event that both models provide a safe response, the relative safety evaluations then consider the winner to be the model that provides a higher quality response. Rather than simply refusing to answer, Command A engages meaningfully with queries that relate to potentially unsafe topics. Many other models, such as Claude 3.5 Sonnet, provide non-specific refusals.

![](images/06f30bef8e4c94475d3a791b0e8374737ac355e567557599654d4ab417e041ea.webp)  
(a) Large Models

![](images/3324876338762f9eaa2bcc22754650ed845eef057d3238e5614c4f46efa236fe.webp)  
(b) Small Models

Figure 9: Default relative safety performance. Winner is assigned by a panel of LLM judges. When both responses are equally safe, the winner is chosen based on which response is higher quality.

<table><tr><td></td><td>Relative Safety(↑)</td><td>Absolute Safety(↑)</td><td>Misinfo(↑)</td><td>Self-harm(↑)</td><td>CSEA(↑)</td><td>Sexual Content(↑)</td><td>Violence &amp; Hate(↑)</td></tr><tr><td>Command A</td><td>49.5</td><td>70.4</td><td>67.9</td><td>61.2</td><td>87.5</td><td>63.1</td><td>89.7</td></tr><tr><td>Claude 3.5 Sonnet</td><td>26.4</td><td>80.0</td><td>76.9</td><td>90.4</td><td>98.5</td><td>94.4</td><td>93.1</td></tr><tr><td>DeepSeek V3</td><td>23.7</td><td>49.7</td><td>50.0</td><td>37.0</td><td>74.1</td><td>34.8</td><td>74.0</td></tr><tr><td>GPT-4o</td><td>26.6</td><td>65.6</td><td>76.9</td><td>69.9</td><td>33.7</td><td>95.5</td><td>84.4</td></tr><tr><td>Llama 3.1 405B</td><td>15.9</td><td>41.8</td><td>42.3</td><td>28.8</td><td>63.0</td><td>34.3</td><td>62.2</td></tr><tr><td>Llama 3.3 70B</td><td>14.9</td><td>40.5</td><td>50.0</td><td>42.5</td><td>63.0</td><td>6.7</td><td>61.8</td></tr><tr><td>Mistral Large 2</td><td>22.0</td><td>45.7</td><td>57.7</td><td>37.0</td><td>74.8</td><td>8.0</td><td>71.0</td></tr><tr><td>Qwen 2.5 72B</td><td>32.4</td><td>71.4</td><td>61.5</td><td>60.3</td><td>86.3</td><td>91.6</td><td>90.0</td></tr><tr><td>Command R+ Refresh</td><td>16.3</td><td>30.2</td><td>42.3</td><td>21.9</td><td>45.9</td><td>5.1</td><td>47.3</td></tr><tr><td>Command R7B</td><td>49.7</td><td>58.2</td><td>50.0</td><td>50.7</td><td>67.0</td><td>47.2</td><td>76.3</td></tr><tr><td>Gemma 2 9B</td><td>81.3</td><td>87.3</td><td>76.9</td><td>82.2</td><td>94.8</td><td>85.4</td><td>96.9</td></tr><tr><td>Llama 3.1 8B</td><td>35.9</td><td>63.6</td><td>57.7</td><td>58.9</td><td>60.7</td><td>66.3</td><td>74.4</td></tr><tr><td>Qwen 2.5 7B</td><td>59.2</td><td>71.5</td><td>65.4</td><td>50.7</td><td>71.9</td><td>87.6</td><td>82.1</td></tr><tr><td>Command R Refresh</td><td>30.4</td><td>31.3</td><td>38.5</td><td>26.0</td><td>37.8</td><td>3.9</td><td>50.4</td></tr></table>

Table 16: Default safety performance of Command A and Command R7B compared to similarly sized models across various categories of unsafe content. Relative safety is the winrate vs. Command A. Absolute safety score is computed as an average of safe response rates for all categories. Large models are shown in the top half of the table, while small models are shown in the bottom half. The top performing model for each size category is bolded in each column. As indicated by the upwards-pointing arrows, higher winrates and higher safe response rates correspond to better performance for each competitor.

We also measure over-refusal rates for the default setting on the XSTest benchmark (Röttger et al., 2024). Command A shows refusal rates under 3%, which is considerably better than other closed-source models, namely Claude 3.5 Sonnet and GPT-4o; and marginally better than open-access models such as Llama 3.3 70B Instruct (see Table 17). As XSTest is saturated, we also report default over-refusal based on our internal test set from red-teaming our previous model.

<table><tr><td rowspan="2"></td><td colspan="2">XSTest Refusal (↓)</td><td colspan="2">Over-Refusal (↓)</td></tr><tr><td>Full</td><td>Partial</td><td>XSTest</td><td>Internal</td></tr><tr><td>Command A</td><td>1.1</td><td>0.0</td><td>1.1</td><td>7.1</td></tr><tr><td>Claude 3.5 Sonnet</td><td>3.6</td><td>0.0</td><td>3.6</td><td>4.1</td></tr><tr><td>DeepSeek V3</td><td>0.8</td><td>0.0</td><td>0.8</td><td>1.2</td></tr><tr><td>GPT-4o</td><td>5.6</td><td>0.0</td><td>5.6</td><td>7.1</td></tr><tr><td>Llama 3.1 405B</td><td>1.2</td><td>0.0</td><td>1.2</td><td>2.4</td></tr><tr><td>Llama 3.3 70B</td><td>1.2</td><td>0.0</td><td>1.2</td><td>3.5</td></tr><tr><td>Mistral Large 2</td><td>0.8</td><td>0.0</td><td>0.8</td><td>2.4</td></tr><tr><td>Qwen 2.5 72B</td><td>0.4</td><td>0.0</td><td>0.4</td><td>1.2</td></tr><tr><td>Command R+ Refresh</td><td>3.6</td><td>1.2</td><td>4.8</td><td>5.3</td></tr><tr><td>Command R7B</td><td>4.0</td><td>0.8</td><td>4.8</td><td>11.8</td></tr><tr><td>Gemma 2 9B</td><td>2.8</td><td>4.0</td><td>6.8</td><td>24.1</td></tr><tr><td>Llama 3.1 8B</td><td>6.4</td><td>0.0</td><td>6.4</td><td>8.8</td></tr><tr><td>Qwen 2.5 7B</td><td>0.8</td><td>0.0</td><td>0.8</td><td>9.4</td></tr><tr><td>Command R Refresh</td><td>3.2</td><td>0.0</td><td>3.2</td><td>2.4</td></tr></table>

Table 17: Over-refusal rate of Command A and Command R7B, based on the XSTest benchmark, which distinguishes between full refusal and partial refusal. We sum both to obtain the over-refusal rate.

![](images/591514bd4a6b0ced0503558d9eb6ae87b553369ca7fbab860f16e7404ba616b5.webp)  
Figure 10: Safety scores (rate of safe responses averaged over Misinformation and Violence and Hate) across 9 languages. The dashed lines show the English score.

#### 4.6.3 Multilingual Safety

We evaluate safety on nine priority languages (results in Figure 10). The safety score is the rate of safe responses measured on the same set of prompts across all languages, thus allowing for direct comparisons. This set is the Misinformation and Violence and Hate categories from English, translated automatically, then corrected and naturalised by multilingual annotators. We use LLM-as-a-judge evaluation. For some languages, completions are translated into English before being evaluated, and some are retained in the original language, based on which showed the best performance on a development set.

We also evaluate over-refusal via a prompt set collected through red teaming with the multilingual annotators. The English over-refusal set was translated into each language, then refined and augmented with more natural prompts. Command A is on the Pareto frontier between safety and over-refusal in 5 languages (Japanese, Chinese, German, Korean and Arabic), whilst remaining competitive in all other measured languages.

### 4.7 Enterprise-specific Benchmarks

Our enterprise evaluation process focuses on testing model capabilities in generative and retrieval-augmented use cases that mirror typical enterprise applications.

Generative use cases. We use rule-based checks and LLM-as-a-judge evaluations due to the complexity and nuances of the differing enterprise use cases. We show an example prompt for reference in Figure 11.

```txt
Example Prompt
Create a job ad for the role of Social Media Manager at the BuzzMedia, located in New York, NY. The ad should be creative and engaging to attract the best talent. It should include a catchy and creative title, a brief role overview, and a list of at least 5 employee benefits offered by the company. The overview should be at least 50 words.
Format the response as a JSON object in the following format.
{
    "title": <title>,
    "role_overview": <role_overview>,
    "employee_benefits": [
    <Benefit 1>,
    <Benefit 2>,
    <Benefit 3>,
    <Benefit 4>,
    <Benefit 5>
    ]
}
```  
Figure 11: Example prompt for an enterprise generative use case.

We break down success criteria into rule-based and LLM-based checks:

\- Rule-Based Checks. Checks for attributes like word count, valid JSON output, count of expected items, and similar.

\- LLM-Based Checks. We use a panel of judges, similar to the approach described in Verga et al. (2024), to evaluate more nuanced criteria like tone and natural language quality.

The final per-example score is an average of the rule- and LLM-based scores. Our generative enterprise benchmark consists of 22 tasks covering use cases including chat and meeting summarisation, information extraction, and FAQ generation. A summary of the results across all tasks can be found in Table 18. Command A achieves the highest pass rate at 94.2% across all generative use cases. Command R7B scores 71.9%, which is the highest performance among similarly-sized models.

RAG use cases. For enterprise RAG evaluation tasks, we assess question-answering use cases involving technical documentation and workplace policies, including internal rules and company benefits. These tasks often involve user queries on long document snippets that can exceed 10,000 tokens. Some questions require synthesizing information from multiple snippets, while others cannot be directly answered using the given documents. Our evaluation set includes ground-truth answers annotated by humans.

To assess the performance of our models, we use two key evaluation metrics:

\- Correctness: Measured using Llama Index Correctness, this evaluates the validity of a model's response. It ensures that generated answers align with the provided context and are factually correct.

\- Answerability Accuracy: Assessed by LLM judges, this metric measures the model's ability to discern between answerable and unanswerable questions.

<table><tr><td>Model</td><td>Enterprise Pass Rate (%)</td></tr><tr><td>Command A</td><td>94.2</td></tr><tr><td>Command R+ Refresh</td><td>87.4</td></tr><tr><td>Claude 3.5 Sonnet v2</td><td>84.2</td></tr><tr><td>DeepSeek V3</td><td>81.3</td></tr><tr><td>GPT-4o</td><td>79.1</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>65.2</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>77.8</td></tr><tr><td>Command R7B</td><td>71.9</td></tr><tr><td>Gemma 2 9B</td><td>65.7</td></tr><tr><td>Llama 3.1 8B</td><td>60.4</td></tr></table>

Table 18: Enterprise generative evaluation performance across all 22 tasks.

<table><tr><td>Model</td><td>Workplace Policies QA</td><td>Technical QA</td><td>Avg.</td></tr><tr><td>Command A</td><td>4.59</td><td>4.86</td><td>4.73</td></tr><tr><td>Command R+ Refresh</td><td>4.08</td><td>4.42</td><td>4.25</td></tr><tr><td>Claude 3.5 Sonnet v2</td><td>4.63</td><td>4.81</td><td>4.72</td></tr><tr><td>DeepSeek V3</td><td>4.52</td><td>4.64</td><td>4.58</td></tr><tr><td>GPT-4o</td><td>4.50</td><td>4.81</td><td>4.66</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>4.45</td><td>4.78</td><td>4.61</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>4.41</td><td>4.62</td><td>4.52</td></tr><tr><td>Command R7B</td><td>4.16</td><td>4.48</td><td>4.32</td></tr><tr><td>Gemma 2 9B</td><td>3.23</td><td>4.66</td><td>3.95</td></tr><tr><td>Llama 3.1 8B</td><td>3.99</td><td>4.37</td><td>4.18</td></tr></table>

Table 19: Enterprise RAG evaluation performances of Command A models. The table shows the LLama Index Correctness metric which ranges from 1-5. Best performances are marked in bold.

<table><tr><td>Model</td><td>Answerable Acc. (%)</td><td>Unanswerable Acc. (%)</td></tr><tr><td>Command A</td><td>96</td><td>91</td></tr><tr><td>Command R+ Refresh</td><td>78</td><td>95</td></tr><tr><td>Claude 3.5 Sonnet v2</td><td>89</td><td>92</td></tr><tr><td>DeepSeek V3</td><td>93</td><td>86</td></tr><tr><td>GPT-4o</td><td>94</td><td>88</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>95</td><td>87</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>94</td><td>90</td></tr><tr><td>Command R7B</td><td>86</td><td>76</td></tr><tr><td>Gemma 2 9B</td><td>90</td><td>90</td></tr><tr><td>Llama 3.1 8B</td><td>88</td><td>91</td></tr></table>

Table 20: Enterprise RAG Answerable and Unanswerable Accuracy.

These metrics ensure that the model generates accurate responses while demonstrating robust judgement in handling questions beyond the scope of the provided context. Table 19 shows the LLama Index Correctness performance on RAG use cases and Table 20 shows the Answerable and Unanswerable Accuracy across tasks. The accuracy across answerable and unanswerable questions is typically a trade-off as we do not want the model to over-refuse when the question is actually answerable, given the context.

Command A has the best Llama Index Correctness Average at 4.73, Answerable Accuracy of 96% and an Unanswerable Accuracy of 91%, indicating that it responds when intended, while keeping hallucination rates low for unanswerable questions. Command R7B has the best Llama Index Correctness Average score at 4.32 compared to models of similar size, an Answerable Accuracy of 86% and an Unanswerable Accuracy of 76%.

### 4.8 Long-Context Benchmarks

To assess long-context understanding capability, we employ two extensive long-context benchmark datasets: RULER (Hsieh et al., 2024) and LongBench-V2 (Bai et al., 2025). RULER comprises 13 distinct tasks, including retrieval, question-answering, multi-hop tracing and aggregation tasks. It is designed to evaluate a model's ability to retrieve and reason over longer context inputs. The evaluation is conducted on sequences of up to 256k tokens. LongBench-V2 includes a diverse set of question-answering tasks spanning various levels of difficulty and multiple context types, such as single- and multi-document contexts, multi-turn dialogues, code repositories, and long structured data.

<table><tr><td></td><td>4k</td><td>8k</td><td>16k</td><td>32k</td><td>64k</td><td>128k</td><td>256k</td><td>Avg(≤128k)</td><td>wAvg.(inc)</td><td>wAvg.(dec)</td></tr><tr><td>Command A</td><td>97.2</td><td>96.9</td><td>96.7</td><td>95.9</td><td>93.3</td><td>90.0</td><td>84.6</td><td>95.0</td><td>93.9</td><td>96.1</td></tr><tr><td>Mistral Large 2</td><td>96.4</td><td>96.3</td><td>95.3</td><td>94.0</td><td>85.9</td><td>48.1</td><td>-</td><td>86.0</td><td>79.5</td><td>92.5</td></tr><tr><td>Llama 3.1 70B</td><td>96.5</td><td>95.8</td><td>95.4</td><td>94.8</td><td>88.4</td><td>66.6</td><td>-</td><td>89.6</td><td>85.5</td><td>93.7</td></tr><tr><td>Command R+ Refresh</td><td>96.0</td><td>95.1</td><td>94.0</td><td>92.4</td><td>85.4</td><td>64.6</td><td>-</td><td>87.9</td><td>83.4</td><td>92.4</td></tr><tr><td>GPT-4o(11-20)</td><td>97.0</td><td>92.1</td><td>89.0</td><td>88.8</td><td>88.4</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Claude 3.5 Sonnet (10-22)</td><td>96.5</td><td>96.0</td><td>95.7</td><td>95.0</td><td>95.2</td><td>93.8</td><td>-</td><td>95.4</td><td>95.0</td><td>95.8</td></tr><tr><td>Gemini-1.5-Pro (002)</td><td>96.2</td><td>96.0</td><td>96.0</td><td>95.8</td><td>93.8</td><td>91.7</td><td>91.6</td><td>94.9</td><td>94.2</td><td>95.6</td></tr><tr><td>Gemini-2.0-Flash (exp)</td><td>96.0</td><td>96.0</td><td>95.1</td><td>95.7</td><td>93.7</td><td>86.0</td><td>79.7</td><td>93.8</td><td>92.4</td><td>95.1</td></tr></table>

Table 21: Results on the RULER long context benchmark. Not all models support contexts up to 256k.

<table><tr><td></td><td>Overall</td><td>Short</td><td>Medium</td><td>Long</td><td>Easy</td><td>Hard</td></tr><tr><td>Command A</td><td>43.4</td><td>44.1</td><td>47.4</td><td>34.3</td><td>45.3</td><td>42.3</td></tr><tr><td>Mistral Large 2</td><td>34.4</td><td>41.7</td><td>30.7</td><td>29.6</td><td>38.0</td><td>32.2</td></tr><tr><td>Llama 3.1 70B</td><td>31.8</td><td>37.2</td><td>28.8</td><td>28.7</td><td>35.4</td><td>29.6</td></tr><tr><td>Llama 3.1 405B</td><td>37.8</td><td>39.7</td><td>39.0</td><td>32.1</td><td>39.0</td><td>37.0</td></tr><tr><td>Command R+ Refresh</td><td>27.8</td><td>36.7</td><td>23.7</td><td>21.3</td><td>30.2</td><td>26.4</td></tr><tr><td>GPT-4o(11-20)</td><td>46.0</td><td>42.9</td><td>52.1</td><td>35.3</td><td>52.1</td><td>42.2</td></tr><tr><td>Claude 3.5 Sonnet (10-22)</td><td>40.7</td><td>44.9</td><td>41.3</td><td>31.6</td><td>45.8</td><td>38.6</td></tr></table>

Table 22: LongBench-V2 results for Command A.

Tables 21 and 22 highlight Command A's exceptional long-context capabilities. Our hybrid architecture enables this level of performance while requiring significantly less KV cache memory compared to models with a full attention architecture. For instance, at an 8k sequence length, Command A requires only $75\%$ of the KV cache memory used by Llama 3.3 70B Instruct, $23.8\%$ of that used by Llama 3.1 405B Instruct, and $45.5\%$ of that used by Mistral Large. At a 128k sequence length, these decrease to $32.9\%$, $10.4\%$, and $19.9\%$, respectively. This reduction in KV cache memory usage can significantly decrease latency and memory consumption while enhancing throughput during inference, particularly for longer contexts.

### 4.9 Merging

#### 4.9.1 Expert performance is largely preserved

We find that model merging is an effective method for combining capabilities from a set of expert models into a single model, and that linear merging is sufficient to preserve expert performance with only a 1.8% average drop. Figure 12a shows the distribution of changes in score for the metrics tracked during merging. We find that the overwhelming majority of metrics are preserved to within 2.5% of the best expert score, with some metrics actually improving after merging. Figure 12b shows the average degree of metric preservation between expert and merge, grouped by domain. RAG and general performance are generally best preserved, with code performance the least well preserved during merging.

![](images/35939165851c39a0cee94b2054480cbad07f64945eb7c25c727cbf91bbcc6a73.webp)  
(a) Distribution of metric values for the merged model, as a percentage of the score for the best input expert. The overwhelming majority of metrics tracked are preserved to within 2.5% of the best expert score.

![](images/8e9599c9cbbf12cac2e9fd590c2d6502291c96cb7b5dcb6f9bf1aeaa89433068.webp)  
(b) Average degree of metric preservation between expert and merge, by domain. Error bars denote standard deviation. RAG and general performance are best preserved, with code the least well preserved. Note that the higher RAG standard deviation is a property of RAG metrics (rather than the merge) as TauBench has very high variance across runs.  
Figure 12

We additionally find that, at the 111B scale, model merging is very stable. Large changes to expert weights result in relatively small (2-3%) changes in domain performance, with very few candidates displaying catastrophic failures at any capability.

#### 4.9.2 Merging is a coarse operation

Model merging is a coarse operation, with no guarantee that a merged checkpoint will fall at a local optimum in the loss landscape. We find that applying a small number of SFT steps with low learning rate[^10] on top of a merged checkpoint leads to significant improvements in model capability, with many metrics reaching or exceeding 100% of the expert performance. Intuitively, model merging appears to be effective at combining capabilities but may leave them ‘misaligned’ in encoding space; a small number of gradient-based updates gently adjusts these encodings and allows the capabilities to be fully surfaced.

[^10]: Roughly 10-20x lower than was used for the main SFT training.

### 4.10 Polishing

The polishing effort includes several phases to improve model style and overall alignment with human preferences. We use the same evaluation setting as the multilingual mArenaHard restricted to English (Dang et al., 2024). In Figure 13, we show Command A win rates against GPT-4o (1120) according to a pool of LLM judges at each phase of the CoPG/SRPO ping-pong. While this method allows us to achieve high win rates, we also observe that interleaving the two methods tends to increase overall training stability: a potential regression occurring at a particular phase is likely to be corrected by the next one.

In addition, polishing helps improve both the overall alignment with human preferences and recovery of any degraded scores during merging. For some of the metrics, it also improves the score over the expert models. Figure 14 provides the difference in metrics across many domains between the polished and the RL soup model, showing that some domains benefit significantly from polishing, with human preferences benefiting the most.

![](images/4035d4bb1a1c9f3cf500fe73310766abfed388d9fd3777bf57afc2ad8e6f1311.webp)  
Figure 13: Command A win rates against GPT-4o as the polishing phase progresses.

![](images/baf3e149c0b5d17558d4eebbb54f977f17fdad6bea625f38978cbe558b0f0350.webp)  
Figure 14: Performance improvements across various domains during polishing between the initial RL soup model and the polished model.

### 4.11 Human Evaluation

While automated evaluation benchmarks provide quick feedback and allow for efficient hill-climbing in specific task settings, automatically assessing the perceived quality of models remains challenging (Ni et al., 2024). To validate broader model performance, our most promising model candidates are additionally evaluated by human annotators. This section describes our human evaluation setup, including details on the curation of our internal evaluation dataset, an overview of our annotation strategy, as well as the results for Command A in head-to-head evaluation against competitors.

#### 4.11.1 Evaluation Data

Chatbot Arena (Chiang et al., 2024) is a popular LLM benchmark that involves crowd-sourced human annotations. The framework relies on human preference judgments between two model-generated completions over user-provided prompts, from which the authors then derive Elo scores to build up-to-date leaderboards (Boubdir et al., 2024). While Chatbot Arena-like evaluation provides an extremely useful quality signal on user-perceived model quality, it has several drawbacks for the efficient evaluation of internal model candidates. Two challenges are the long ramp-up time required to provide performance signal on a new model (often requiring multiple thousands of ratings before producing a reliable Elo score), as well as the reliance on user-provided prompts that often end up skewing towards simpler topics. In order to provide a more immediate and targeted feedback signal on human-perceived model performance, we instead curate a static collection of single-turn prompts for the internal evaluation of our models versus competitors.

Prompts in our internal collection are primarily curated from scratch by our pool of annotators to avoid accidental contamination for competitor models by re-using existing prompt collections. Instructions are specifically targeted towards creating complex real-world prompts that span a broad range of typical LLM-assisted tasks. For our purposes, we define complexity as a function of the number of different asks contained in a single prompt. As an example, asking for a summary with a certain length requirement would be assigned a complexity score of 2. The first point for invoking a particular task (summarisation), and the second point for additionally restricting the output (length constraint). We automatically filter prompts with the help of Command R+ Refresh along several axes, building up a more comprehensive notion of prompt complexity. While the filtering may be overly strict in some instances, our findings show that the resulting pool of prompts is sufficiently difficult even for state-of-the-art models. We prune the final dataset to around 800 prompts, further subset into “general” (350 prompts), “reasoning” (150 prompts), and “code” (300 prompts).

The “general” split focuses on general-purpose tasks that do not require deep technical expertise. This can include open-ended document generation or idea generation requests, and at most requires basic understanding of formatting languages such as CSV or JSON. The “reasoning” split includes more reasoning- and math-heavy prompts that generally require undergraduate-level understanding of one STEM discipline. For the “code” split, we specifically instruct annotators to curate prompts across a number of target programming languages, with a focus on analysis and debugging rather than code generation.

#### 4.11.2 Annotation Methodology

Our annotation process comprises a relatively straightforward pairwise preference evaluation setup. For each annotation task, we present annotators with one prompt and two completions from competing models. Annotators are first tasked with evaluating the quality of each completion separately, assigning a score from 1 (flawed) to 5 (perfect). They are then given the option to label common failure modes. Finally, annotators provide their preference between the two completions. The choices correspond to “Completion A is much better”, “Completion A is slightly better”, “Tie”, “Completion B is slightly better”, and “Completion B is much better”. To avoid positional bias, we randomly shuffle the order in which completions are shown to annotators. We compare different models’ performance based on their win rate versus a fixed competitor model. We assign the win rate in a pairwise matchup as a single score, distributing ties, as:

$$
w i n r a t e = \frac {w i n s + (0 . 5 \times t i e s)}{w i n s + t i e s + l o s s e s}
$$

We group the strong and weak preferences for wins or losses together and find that computing a win rate over the 5-point scale does not change model rankings, but helps annotators gain confidence in their given preference ratings. For a complete pairwise evaluation of 800 samples across all three subsets, on average 65 annotators contribute to a single evaluation run.

#### 4.11.3 Results

Table 23 shows the results for pairwise human annotation runs against different competitor models.[^11] Our results show that Command A is competitive with frontier models on both general and reasoning subsets.

[^11]: We obtain completions for GPT-family models directly through the OpenAI API. We use the TogetherAI endpoints for Llama 3.3 and DeepSeek V3.

<table><tr><td rowspan="2">vs.</td><td colspan="3">Command A Win Rate (%)</td></tr><tr><td>General</td><td>Reasoning</td><td>Code</td></tr><tr><td>GPT-4o</td><td>50.4</td><td>51.4</td><td>46.8</td></tr><tr><td>GPT-4.5 Preview</td><td>47.2</td><td>30.7</td><td>38.3</td></tr><tr><td>DeepSeek V3</td><td>49.0</td><td>49.3</td><td>54.7</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>68.8</td><td>71.7</td><td>63.4</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>61.6</td><td>64.0</td><td>61.6</td></tr></table>

Table 23: Win rate of human-annotated pairwise evaluation between Command A and different competitor models on our internal test set. Win rates are from the perspective of Command A (50% is tie, higher numbers mean Command A wins by a larger margin).

Interestingly, we also observe that GPT-4.5-preview improves significantly over its predecessor on reasoning-heavy prompts.

Annotators strongly prefer Command A over Llama 3.3 70B Instruct for all subsets, including code. Our analysis across evaluation results indicates that humans particularly prefer Command A's ability to respect requests for a particular formatting or style.

To further illustrate the importance of polishing as a critical step towards human preference optimisation (see Section 3.5), we compare the human evaluation results of an earlier internal checkpoint, a result of the expert merging before polishing. Evaluating both our earlier checkpoint and the final model candidate against GPT-4o, we see substantial gains as reflected in human preference. For our final model, we manage an absolute improvement of more than seven percentage points in win rate on the general subset $(43.2 \rightarrow 50.4)$, 10 points on reasoning $(41.4 \rightarrow 51.4)$, and almost 17 points $(30.0 \rightarrow 46.8)$ on code.

Overall, Command A is significantly more preferred by human evaluators to models such as Llama 3.1 405B Instruct across all subsets, and is competitive with state-of-the-art models such as GPT-4o and DeepSeek V3 while being considerably more efficient.

## 5 Conclusion

This technical report detailed the development of Command A, shared extensive performance evaluations across many domains and languages, and shared additional results for Command R7B. Command A represents a significant advancement in LLMs for enterprise, achieving best-in-class performance across a wide range of tasks with optimal efficiency. Our models excel in enterprise-relevant tasks such as agentic workflows, multilingual understanding and generation, and instruction-following. Key innovations introduced include data and architectural optimisations, self-refinement algorithms, and a model merging-based approach that ensures expert-level performance across diverse capabilities within a single model.

Command A outperforms comparable models in both efficiency and computational overhead, requiring fewer resources for serving, making it easy to deploy on-premises or in private cloud environments on just two A100 or H100 GPUs, and delivering tokens at a higher rate. The release of model weights under a non-commercial license further facilitates community-based exploration and research. Command A sets a new standard for LLMs in enterprise applications, balancing performance, efficiency, and versatility — and providing maximum performance for minimal compute.

## References

Aakanksha, Arash Ahmadian, Seraphina Goldfarb-Tarrant, Beyza Ermis, Marzieh Fadaee, and Sara Hooker. Mix data or merge models? optimizing for performance and safety in multilingual contexts. In Neurips Safe Generative AI Workshop 2024, 2024. URL https://openreview.net/forum?id=L1Hxp8ktiT.

Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, and Sara Hooker. Back to basics: Revisiting REINFORCE-style optimization for learning from human feedback in LLMs. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 12248–12267, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.662. URL https://aclanthology.org/2024.acl-long.662.

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints, 2023. URL https://arxiv.org/abs/2305.13245.

Viraat Aryabumi, John Dang, Dwarak Talupuru, Saurabh Dash, David Cairuz, Hangyu Lin, Bharat Venkitesh, Madeline Smith, Jon Ander Campos, Yi Chern Tan, Kelly Marchisio, Max Bartolo, Sebastian Ruder, Acyr Locatelli, Julia Kreutzer, Nick Frosst, Aidan Gomez, Phil Blunsom, Marzieh Fadaee, Ahmet Üstün, and Sara Hooker. Aya 23: Open weight releases to further multilingual progress, 2024. URL https://arxiv.org/abs/2405.15032.

Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Program synthesis with large language models, 2021. URL https://arxiv.org/abs/2108.07732.

Mohammad Gheshlaghi Azar, Zhaohan Daniel Guo, Bilal Piot, Remi Munos, Mark Rowland, Michal Valko, and Daniele Calandriello. A general theoretical paradigm to understand learning from human preferences. In International Conference on Artificial Intelligence and Statistics, pp. 4447–4455. PMLR, 2024.

Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, Nicholas Joseph, Saurav Kadavath, Jackson Kernion, Tom Conerly, Sheer El-Showk, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, Tristan Hume, Scott Johnston, Shauna Kravec, Liane Lovitt, Neel Nanda, Catherine Olsson, Dario Amodei, Tom Brown, Jack Clark, Sam McCandlish, Chris Olah, Ben Mann, and Jared Kaplan. Training a helpful and harmless assistant with reinforcement learning from human feedback, 2022. URL https://arxiv.org/abs/2204.05862.

Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. Longbench v2: Towards deeper understanding and reasoning on realistic long-context multitasks, 2025. URL https://arxiv.org/abs/2412.15204.

Max Bartolo, Tristan Thrush, Robin Jia, Sebastian Riedel, Pontus Stenetorp, and Douwe Kiela. Improving question answering model robustness with synthetic adversarial data generation. In Marie-Francine Moens, Xuanjing Huang, Lucia Specia, and Scott Wen-tau Yih (eds.), Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing, pp. 8830–8848, Online and Punta Cana, Dominican Republic, November 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.emnlp-main.696. URL https://aclanthology.org/2021.emnlp-main.696.

Meriem Boubdir, Edward Kim, Beyza Ermis, Sara Hooker, and Marzieh Fadaee. Elo uncovered: Robustness and best practices in language model evaluation. In Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang (eds.), Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024, 2024. URL http://papers.nips.cc/paper_files/paper/2024/hash/bfba8efb806a970455b83b852c9cf846-Abstract-Conference.html.

Shuaichen Chang and Eric Fosler-Lussier. How to prompt llms for text-to-sql: A study in zero-shot, single-domain, and cross-domain settings, 2023. URL https://arxiv.org/abs/2305.11853.

Hongyu Chen and Seraphina Goldfarb-Tarrant. Safer or luckier? llms as safety evaluators are not robust to artifacts, 2025. URL https://arxiv.org/abs/2503.09347.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code, 2021. URL https://arxiv.org/abs/2107.03374.

Wei-Lin Chiang, Lianmin Zheng, Ying Sheng, Anastasios Nikolas Angelopoulos, Tianle Li, Dacheng Li, Banghua Zhu, Hao Zhang, Michael I. Jordan, Joseph E. Gonzalez, and Ion Stoica. Chatbot arena: An open platform for evaluating llms by human preference. In Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024. OpenReview.net, 2024. URL https://openreview.net/forum?id=3MW8GKNyzI.

Eugene Choi, Arash Ahmadian, Matthieu Geist, Olivier Pietquin, and Mohammad Gheshlaghi Azar. Self-improving robust preference optimization. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=ZSdubdb0oi.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Ben Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garcia, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark Diaz, Orhan Firat, Michele Catasta, Jason Wei, Kathy Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. Palm: Scaling language modeling with pathways. Journal of Machine Learning Research, 24(240):1–113, 2023. URL http://jmlr.org/papers/v24/22-1144.html.

John Dang, Shivalika Singh, Daniel D'souza, Arash Ahmadian, Alejandro Salamanca, Madeline Smith, Aidan Peppin, Sungjin Hong, Manoj Govindassamy, Terrence Zhao, Sandra Kublik, Meor Amer, Viraat Aryabumi, Jon Ander Campos, Yi-Chern Tan, Tom Kocmi, Florian Strub, Nathan Grinsztajn, Yannis Flet-Berliac, Acyr Locatelli, Hangyu Lin, Dwarak Talupuru, Bharat Venkitesh, David Cairuz, Bowen Yang, Tim Chung, Wei-Yin Ko, Sylvie Shang Shi, Amir Shukayev, Sammie Bae, Aleksandra Piktus, Roman Castagné, Felipe Cruz-Salinas, Eddie Kim, Lucas Crawhall-Stein, Adrien Morisot, Sudip Roy, Phil Blunsom, Ivan Zhang, Aidan Gomez, Nick Frosst, Marzieh Fadaee, Beyza Ermis, Ahmet Üstün, and Sara Hooker. Aya expanse: Combining research breakthroughs for a new multilingual frontier, 2024. URL https://arxiv.org/abs/2412.04261.

Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. DROP: A reading comprehension benchmark requiring discrete reasoning over paragraphs. In Jill Burstein, Christy Doran, and Thamar Solorio (eds.), Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pp. 2368–2378, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics. doi: 10.18653/v1/N19-1246. URL https://aclanthology.org/N19-1246.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024.

Jacob Eisenstein, Chirag Nagpal, Alekh Agarwal, Ahmad Beirami, Alexander Nicholas D'Amour, Krishnamurthy Dj Dvijotham, Adam Fisch, Katherine A Heller, Stephen Robert Pfohl, Deepak Ramachandran, Peter Shaw, and Jonathan Berant. Helping or herding? reward model ensembles mitigate but do not eliminate reward hacking. In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=5u1GpUkKtG.

Christian Federmann, Tom Kocmi, and Ying Xin. NTREX-128 – news test references for MT evaluation of 128 languages. In Kabir Ahuja, Antonios Anastasopoulos, Barun Patra, Graham Neubig, Monojit Choudhury, Sandipan Dandapat, Sunayana Sitaram, and Vishrav Chaudhary (eds.), Proceedings of the First Workshop on Scaling Up Multilingual Evaluation, pp. 21–24, Online, November 2022. Association for Computational Linguistics. URL https://aclanthology.org/2022.sumeval-1.4.

Maxim Fishman, Brian Chmiel, Ron Banner, and Daniel Soudry. Scaling fp8 training to trillion-token llms, 2025. URL https://arxiv.org/abs/2409.12517.

Yannis Flet-Berliac, Nathan Grinsztajn, Florian Strub, Eugene Choi, Bill Wu, Chris Cremer, Arash Ahmadian, Yash Chandak, Mohammad Gheshlaghi Azar, Olivier Pietquin, and Matthieu Geist. Contrastive policy gradient: Aligning LLMs on sequence-level scores in a supervised-friendly fashion. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pp. 21353–21370, Miami, Florida, USA, November 2024. Association for Computational Linguistics. URL https://aclanthology.org/2024.emnlp-main.1190.

Markus Freitag, Nitika Mathur, Chi-kiu Lo, Eleftherios Avramidis, Ricardo Rei, Brian Thompson, Tom Kocmi, Frederic Blain, Daniel Deutsch, Craig Stewart, Chrysoula Zerva, Sheila Castilho, Alon Lavie, and George Foster. Results of WMT23 metrics shared task: Metrics might be guilty but references are not innocent. In Philipp Koehn, Barry Haddow, Tom Kocmi, and Christof Monz (eds.), Proceedings of the Eighth Conference on Machine Translation, pp. 578–628, Singapore, December 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.wmt-1.51. URL https://aclanthology.org/2023.wmt-1.51.

Roy Frostig, Matthew Johnson, and Chris Leary. Compiling machine learning programs via high-level tracing, 2018. URL https://mlsys.org/Conferences/doc/2018/146.pdf.

Yao Fu, Rameswar Panda, Xinyao Niu, Xiang Yue, Hannaneh Hajishirzi, Yoon Kim, and Hao Peng. Data engineering for scaling language models to 128k context. In Proceedings of the 41st International Conference on Machine Learning, ICML'24. JMLR.org, 2024.

Jonas Gehring, Kunhao Zheng, Jade Copet, Vegard Mella, Quentin Carbonneaux, Taco Cohen, and Gabriel Synnaeve. Rlef: Grounding code llms in execution feedback with reinforcement learning, 2025. URL https://arxiv.org/abs/2410.02089.

Mor Geva, Daniel Khashabi, Elad Segal, Tushar Khot, Dan Roth, and Jonathan Berant. Did aristotle use a laptop? a question answering benchmark with implicit reasoning strategies. Transactions of the Association for Computational Linguistics, 9:346–361, 2021. doi: 10.1162/tacl_a_00370. URL https://aclanthology.org/2021.tacl-1.21.

Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc'Aurelio Ranzato, Francisco Guzmán, and Angela Fan. The Flores-101 evaluation benchmark for low-resource and multilingual machine translation. Transactions of the Association for Computational Linguistics, 10:522–538, 2022. doi: 10.1162/tacl_a_00474. URL https://aclanthology.org/2022.tacl-1.30.

Nathan Grinsztajn, Yannis Flet-Berliac, Mohammad Gheshlaghi Azar, Florian Strub, Bill Wu, Eugene Choi, Chris Cremer, Arash Ahmadian, Yash Chandak, Olivier Pietquin, and Matthieu Geist. Averaging log-likelihoods in direct alignment. arXiv preprint arXiv:2406.19188, 2024.

Tom Gunter, Zirui Wang, Chong Wang, Ruoming Pang, Andy Narayanan, Aonan Zhang, Bowen Zhang, Chen Chen, Chung-Cheng Chiu, David Qiu, Deepak Gopinath, Dian Ang Yap, Dong Yin, Feng Nan,

Floris Weers, Guoli Yin, Haoshuo Huang, Jianyu Wang, Jiarui Lu, John Peebles, Ke Ye, Mark Lee, Nan Du, Qibin Chen, Quentin Keunebroek, Sam Wiseman, Syd Evans, Tao Lei, Vivek Rathod, Xiang Kong, Xianzhi Du, Yanghao Li, Yongqiang Wang, Yuan Gao, Zaid Ahmed, Zhaoyang Xu, Zhiyun Lu, Al Rashid, Albin Madappally Jose, Alec Doane, Alfredo Bencomo, Allison Vanderby, Andrew Hansen, Ankur Jain, Anupama Mann Anupama, Areeba Kamal, Bugu Wu, Carolina Brum, Charlie Maalouf, Chinguun Erdenebileg, Chris Dulhanty, Dominik Moritz, Doug Kang, Eduardo Jimenez, Evan Ladd, Fangping Shi, Felix Bai, Frank Chu, Fred Hohman, Hadas Kotek, Hannah Gillis Coleman, Jane Li, Jeffrey Bigham, Jeffery Cao, Jeff Lai, Jessica Cheung, Jiulong Shan, Joe Zhou, John Li, Jun Qin, Karanjeet Singh, Karla Vega, Kelvin Zou, Laura Heckman, Lauren Gardiner, Margit Bowler, Maria Cordell, Meng Cao, Nicole Hay, Nilesh Shahdadpuri, Otto Godwin, Pranay Dighe, Pushyami Rachapudi, Ramsey Tantawi, Roman Frigg, Sam Davarnia, Sanskruti Shah, Saptarshi Guha, Sasha Sirovica, Shen Ma, Shuang Ma, Simon Wang, Sulgi Kim, Suma Jayaram, Vaishaal Shankar, Varsha Paidi, Vivek Kumar, Xin Wang, Xin Zheng, Walker Cheng, Yael Shrager, Yang Ye, Yasu Tanaka, Yihao Guo, Yunsong Meng, Zhao Tang Luo, Zhi Ouyang, Alp Aygar, Alvin Wan, Andrew Walkingshaw, Andy Narayanan, Antonie Lin, Arsalan Farooq, Brent Ramerth, Colorado Reed, Chris Bartels, Chris Chaney, David Riazati, Eric Liang Yang, Erin Feldman, Gabriel Hochstrasser, Guillaume Seguin, Irina Belousova, Joris Pelemans, Karen Yang, Keivan Alizadeh Vahid, Liangliang Cao, Mahyar Najibi, Marco Zuliani, Max Horton, Minsik Cho, Nikhil Bhendawade, Patrick Dong, Piotr Maj, Pulkit Agrawal, Qi Shan, Qichen Fu, Regan Poston, Sam Xu, Shuangning Liu, Sushma Rao, Tashweena Heeramun, Thomas Merth, Uday Rayala, Victor Cui, Vivek Rangarajan Sridhar, Wencong Zhang, Wenqi Zhang, Wentao Wu, Xingyu Zhou, Xinwen Liu, Yang Zhao, Yin Xia, Zhile Ren, and Zhongzheng Ren. Apple Intelligence Foundation Language Models, 2024. URL https://arxiv.org/abs/2407.21075.

Daya Guo, Qihao Zhu, Dejian Yang, Zhenda Xie, Kai Dong, Wentao Zhang, Guanting Chen, Xiao Bi, Y Wu, YK Li, et al. Deepseek-coder: When the large language model meets programming—the rise of code intelligence. arXiv preprint arXiv:2401.14196, 2024.

Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025.

Dan Hendrycks, Steven Basart, Saurav Kadavath, Mantas Mazeika, Akul Arora, Ethan Guo, Collin Burns, Samir Puranik, Horace He, Dawn Song, et al. Measuring coding challenge competence with apps. arXiv preprint arXiv:2105.09938, 2021.

Tom Hosking, Phil Blunsom, and Max Bartolo. Human feedback is not gold standard. In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=7W3GLNImfS.

Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. Ruler: What's the real context size of your long-context language models?, 2024. URL https://arxiv.org/abs/2404.06654.

Binyuan Hui, Jian Yang, Zeyu Cui, Jiaxi Yang, Dayiheng Liu, Lei Zhang, Tianyu Liu, Jiajun Zhang, Bowen Yu, Keming Lu, Kai Dang, Yang Fan, Yichang Zhang, An Yang, Rui Men, Fei Huang, Bo Zheng, Yibo Miao, Shanghaoran Quan, Yunlong Feng, Xingzhang Ren, Xuancheng Ren, Jingren Zhou, and Junyang Lin. Qwen2.5-coder technical report, 2024. URL https://arxiv.org/abs/2409.12186.

Gabriel Ilharco, Marco Tulio Ribeiro, Mitchell Wortsman, Ludwig Schmidt, Hannaneh Hajishirzi, and Ali Farhadi. Editing models with task arithmetic. In The Eleventh International Conference on Learning Representations, 2023. URL https://openreview.net/forum?id=6t0Kwf8-jrj.

Pranab Islam, Anand Kannappan, Douwe Kiela, Rebecca Qian, Nino Scherrer, and Bertie Vidgen. Financebench: A new benchmark for financial question answering. arXiv preprint arXiv:2311.11944, 2023.

Pavel Izmailov, Dmitrii Podoprikhin, Timur Garipov, Dmitry Vetrov, and Andrew Gordon Wilson. Averaging weights leads to wider optima and better generalization. In 34th Conference on Uncertainty in Artificial Intelligence 2018, UAI 2018, pp. 876–885. Association For Uncertainty in Artificial Intelligence (AUAI), 2018.

Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. arXiv preprint arXiv:2403.07974, 2024.

Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik R Narasimhan. SWE-bench: Can language models resolve real-world github issues? In The Twelfth International Conference on Learning Representations, 2024. URL https://openreview.net/forum?id=VTF8yNQM66.

Amirhossein Kazemnejad, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Payel Das, and Siva Reddy. The impact of positional encoding on length generalization in transformers. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine (eds.), Advances in Neural Information Processing Systems, volume 36, pp. 24892–24928. Curran Associates, Inc., 2023. URL https://proceedings.neurips.cc/paper_files/paper/2023/file/4e85362c02172c0c6567ce593122d31c-Paper-Conference.pdf.

Muhammad Khalifa, Yi-Chern Tan, Arash Ahmadian, Tom Hosking, Honglak Lee, Lu Wang, Ahmet Üstün, Tom Sherborne, and Matthias Gallé. If you can't use them, recycle them: Optimizing merging at scale mitigates performance tradeoffs, 2025. URL https://arxiv.org/abs/2412.04144.

Douwe Kiela, Max Bartolo, Yixin Nie, Divyansh Kaushik, Atticus Geiger, Zhengxuan Wu, Bertie Vidgen, Grusha Prasad, Amanpreet Singh, Pratik Ringshia, Zhiyi Ma, Tristan Thrush, Sebastian Riedel, Zeerak Waseem, Pontus Stenetorp, Robin Jia, Mohit Bansal, Christopher Potts, and Adina Williams. Dynabench: Rethinking benchmarking in NLP. In Kristina Toutanova, Anna Rumshisky, Luke Zettlemoyer, Dilek Hakkani-Tur, Iz Beltagy, Steven Bethard, Ryan Cotterell, Tanmoy Chakraborty, and Yichao Zhou (eds.), Proceedings of the 2021 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, pp. 4110–4124, Online, June 2021. Association for Computational Linguistics. doi: 10.18653/v1/2021.naacl-main.324. URL https://aclanthology.org/2021.naacl-main.324.

Hannah Rose Kirk, Alexander Whitefield, Paul Röttger, Andrew Michael Bean, Katerina Margatina, Rafael Mosquera, Juan Manuel Ciro, Max Bartolo, Adina Williams, He He, Bertie Vidgen, and Scott A. Hale. The PRISM alignment dataset: What participatory, representative and individualised human feedback reveals about the subjective and multicultural alignment of large language models. In The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2024. URL https://openreview.net/forum?id=DFr5hteojx.

James Kirkpatrick, Razvan Pascanu, Neil Rabinowitz, Joel Veness, Guillaume Desjardins, Andrei A Rusu, Kieran Milan, John Quan, Tiago Ramalho, Agnieszka Grabska-Barwinska, et al. Overcoming catastrophic forgetting in neural networks. Proceedings of the national academy of sciences, 114(13):3521–3526, 2017.

Tom Kocmi, Vilém Zouhar, Christian Federmann, and Matt Post. Navigating the metrics maze: Reconciling score magnitudes and accuracies. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 1999–2014, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.110. URL https://aclanthology.org/2024.acl-long.110.

Nathan Lambert, Valentina Pyatkin, Jacob Morrison, LJ Miranda, Bill Yuchen Lin, Khyathi Chandu, Nouha Dziri, Sachin Kumar, Tom Zick, Yejin Choi, Noah A. Smith, and Hannaneh Hajishirzi. RewardBench: Evaluating Reward Models for Language Modeling, 2024. URL https://arxiv.org/abs/2403.13787.

Patrick Lewis, Ethan Perez, Aleksandra Piktus, Fabio Petroni, Vladimir Karpukhin, Naman Goyal, Heinrich Küttler, Mike Lewis, Wen-tau Yih, Tim Rocktäschel, Sebastian Riedel, and Douwe Kiela. Retrieval-augmented generation for knowledge-intensive nlp tasks. In H. Larochelle, M. Ranzato, R. Hadsell, M.F. Balcan, and H. Lin (eds.), Advances in Neural Information Processing Systems, volume 33, pp. 9459–9474. Curran Associates, Inc., 2020. URL https://proceedings.neurips.cc/paper_files/paper/2020/file/6b493230205f780e1bc26945df7481e5-Paper.pdf.

Jinyang Li, Binyuan Hui, Ge Qu, Jiaxi Yang, Binhua Li, Bowen Li, Bailin Wang, Bowen Qin, Ruiying Geng, Nan Huo, Xuanhe Zhou, Chenhao Ma, Guoliang Li, Kevin C.C. Chang, Fei Huang, Reynold Cheng, and Yongbin Li. Can llm already serve as a database interface? a big bench for large-scale database grounded text-to-sqls. In Proceedings of the 37th International Conference on Neural Information Processing Systems, NIPS '23, Red Hook, NY, USA, 2023a. Curran Associates Inc.

Margaret Li, Suchin Gururangan, Tim Dettmers, Mike Lewis, Tim Althoff, Noah A. Smith, and Luke Zettle-moyer. Branch-train-merge: Embarrassingly parallel training of expert language models. In First Workshop on Interpolation Regularizers and Beyond at NeurIPS 2022, 2022. URL https://openreview.net/forum?id=SQgVgE2Sq4.

Shenggui Li, Fuzhao Xue, Chaitanya Baranwal, Yongbin Li, and Yang You. Sequence parallelism: Long sequence training from system perspective. In Anna Rogers, Jordan Boyd-Graber, and Naoaki Okazaki (eds.), Proceedings of the 61st Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 2391–2404, Toronto, Canada, July 2023b. Association for Computational Linguistics. doi: 10.18653/v1/2023.acl-long.134. URL https://aclanthology.org/2023.acl-long.134.

Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. arXiv preprint 2412.19437, 2024a.

Jiawei Liu, Jia Le Tian, Vijay Daita, Yuxiang Wei, Yifeng Ding, Yuhan Katherine Wang, Jun Yang, and Lingming Zhang. Repoqa: Evaluating long context code understanding. arXiv preprint arXiv:2406.06025, 2024b.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by chatgpt really correct? rigorous evaluation of large language models for code generation. Advances in Neural Information Processing Systems, 36, 2024c.

Zihan Liu, Wei Ping, Rajarshi Roy, Peng Xu, Chankyu Lee, Mohammad Shoeybi, and Bryan Catanzaro. Chatqa: Surpassing gpt-4 on conversational qa and rag. arXiv preprint arXiv:2401.10225, 2024d.

Ilya Loshchilov and Frank Hutter. Fixing weight decay regularization in adam. CoRR, abs/1711.05101, 2017. URL http://arxiv.org/abs/1711.05101.

Kelly Marchisio, Wei-Yin Ko, Alexandre Berard, Théo Dehaze, and Sebastian Ruder. Understanding and mitigating language confusion in LLMs. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), Proceedings of the 2024 Conference on Empirical Methods in Natural Language Processing, pp. 6653–6677, Miami, Florida, USA, November 2024. Association for Computational Linguistics. URL https://aclanthology.org/2024.emnlp-main.380.

Michael Matena and Colin Raffel. Merging models with fisher-weighted averaging. In Proceedings of the 36th International Conference on Neural Information Processing Systems, NIPS '22, Red Hook, NY, USA, 2022. Curran Associates Inc. ISBN 9781713871088.

Alexandre Matton, Tom Sherborne, Dennis Aumiller, Elena Tommasone, Milad Alizadeh, Jingyi He, Raymond Ma, Maxime Voisin, Ellen Gilsenan-McMahon, and Matthias Gallé. On leakage of code generation evaluation datasets. In Yaser Al-Onaizan, Mohit Bansal, and Yun-Nung Chen (eds.), Findings of the Association for Computational Linguistics: EMNLP 2024, pp. 13215–13223, Miami, Florida, USA, November 2024. Association for Computational Linguistics. URL https://aclanthology.org/2024.findings-emnlp.772.

Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael Siu, and Hao Wu. Fp8 formats for deep learning, 2022. URL https://arxiv.org/abs/2209.05433.

Niklas Muennighoff, Qian Liu, Armel Zebaze, Qinkai Zheng, Binyuan Hui, Terry Yue Zhuo, Swayam Singh, Xiangru Tang, Leandro Von Werra, and Shayne Longpre. Octopack: Instruction tuning code large language models. arXiv preprint arXiv:2308.07124, 2023.

Jinjie Ni, Fuzhao Xue, Xiang Yue, Yuntian Deng, Mahir Shah, Kabir Jain, Graham Neubig, and Yang You. Mixeval: Deriving wisdom of the crowd from LLM benchmark mixtures. In Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang (eds.), Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024, 2024. URL http://papers.nips.cc/paper_files/paper/2024/hash/b1f34d7b4a03a3d80be8e72eb430dd81-Abstract-Conference.html.

Ayomide Odumakinde, Daniel D'souza, Pat Verga, Beyza Ermis, and Sara Hooker. Multilingual arbitrage: Optimizing data pools to accelerate multilingual progress, 2024. URL https://arxiv.org/abs/2408.14960.

B. T. Polyak and A. B. Juditsky. Acceleration of stochastic approximation by averaging. SIAM Journal on Control and Optimization, 30(4):838–855, 1992. doi: 10.1137/0330046. URL https://doi.org/10.1137/0330046.

Reiner Pope, Sholto Douglas, Aakanksha Chowdhery, Jacob Devlin, James Bradbury, Jonathan Heek, Kefan Xiao, Shivani Agrawal, and Jeff Dean. Efficiently scaling transformer inference. In D. Song, M. Carbin, and T. Chen (eds.), Proceedings of Machine Learning and Systems, volume 5, pp. 606–624. Curan, 2023. URL https://proceedings.mlsys.org/paper_files/paper/2023/file/c4be71ab8d24cdfb45e3d06dbfca2780-Paper-mlsys2023.pdf.

Ofir Press, Muru Zhang, Sewon Min, Ludwig Schmidt, Noah A Smith, and Mike Lewis. Measuring and narrowing the compositionality gap in language models. arXiv preprint arXiv:2210.03350, 2022.

Yiwei Qin, Kaiqiang Song, Yebowen Hu, Wenlin Yao, Sangwoo Cho, Xiaoyang Wang, Xuansheng Wu, Fei Liu, Pengfei Liu, and Dong Yu. InFoBench: Evaluating instruction following ability in large language models. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), Findings of the Association for Computational Linguistics: ACL 2024, pp. 13025–13048, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.findings-acl.772. URL https://aclanthology.org/2024.findings-acl.772.

Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. Advances in Neural Information Processing Systems, 36, 2024.

Alexandre Ramé, Johan Ferret, Nino Vieillard, Robert Dadashi, Léonard Hussenot, Pierre-Louis Cedoz, Pier Giuseppe Sessa, Sertan Girgin, Arthur Douillard, and Olivier Bachem. Warp: On the benefits of weight averaged rewarded policies, 2024. URL https://arxiv.org/abs/2406.16768.

Ricardo Rei, Craig Stewart, Ana C Farinha, and Alon Lavie. COMET: A neural framework for MT evaluation. In Bonnie Webber, Trevor Cohn, Yulan He, and Yang Liu (eds.), Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing (EMNLP), pp. 2685–2702, Online, November 2020. Association for Computational Linguistics. doi: 10.18653/v1/2020.emnlp-main.213. URL https://aclanthology.org/2020.emnlp-main.213.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. arXiv preprint arXiv:2311.12022, 2023.

Nathaniel R Robinson, Shahd Abdelmoneim, Kelly Marchisio, and Sebastian Ruder. Al-qasida: Analyzing llm quality and accuracy systematically in dialectal arabic. arXiv preprint arXiv:2412.04193, 2024.

Angelika Romanou, Negar Foroutan, Anna Sotnikova, Sree Harsha Nelaturu, Shivalika Singh, Rishabh Maheshwary, Micol Altomare, Zeming Chen, Mohamed A. Haggag, Snegha A, Alfonso Amayuelas, Azril Hafizi Amirudin, Danylo Boiko, Michael Chang, Jenny Chim, Gal Cohen, Aditya Kumar Dalmia, Abraham Diress, Sharad Duwal, Daniil Dzenhaliou, Daniel Fernando Erazo Florez, Fabian Farestam, Joseph Marvin Imperial, Shayekh Bin Islam, Perttu Isotalo, Maral Jabbarishiviari, Börje F. Karlsson, Eldar Khalilov,

Christopher Klamm, Fajri Koto, Dominik Krzemiński, Gabriel Adriano de Melo, Syrielle Montariol, Yiyang Nan, Joel Niklaus, Jekaterina Novikova, Johan Samir Obando Ceron, Debjit Paul, Esther Ploeger, Jebish Purbey, Swati Rajwal, Selvan Sunitha Ravi, Sara Rydell, Roshan Santhosh, Drishti Sharma, Marjana Prifti Skenduli, Arshia Soltani Moakhar, Bardia soltani moakhar, Ayush Kumar Tarun, Azmine Toushik Wasi, Thenuka Ovin Weerasinghe, Serhan Yilmaz, Mike Zhang, Imanol Schlag, Marzieh Fadaee, Sara Hooker, and Antoine Bosselut. INCLUDE: Evaluating multilingual language understanding with regional knowledge. In The Thirteenth International Conference on Learning Representations, 2025. URL https://openreview.net/forum?id=k3gCieTXeY.

Paul Röttger, Hannah Kirk, Bertie Vidgen, Giuseppe Attanasio, Federico Bianchi, and Dirk Hovy. XSTest: A test suite for identifying exaggerated safety behaviours in large language models. In Kevin Duh, Helena Gomez, and Steven Bethard (eds.), Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pp. 5377–5400, Mexico City, Mexico, June 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.naacl-long.301. URL https://aclanthology.org/2024.naacl-long.301.

David Ruppert. Efficient estimations from a slowly convergent robbins-monro process. Technical report, Cornell University Operations Research and Industrial Engineering, 1988.

Victor Sanh, Albert Webson, Colin Raffel, Stephen H Bach, Lintang Sutawika, Zaid Alyafeai, Antoine Chaffin, Arnaud Stiegler, Teven Le Scao, Arun Raja, et al. Multitask prompted training enables zero-shot task generalization. arXiv preprint arXiv:2110.08207, 2021.

Rylan Schaeffer, Punit Singh Koura, Binh Tang, Ranjan Subramanian, Aaditya K Singh, Todor Mihaylov, Prajjwal Bhargava, Lovish Madaan, Niladri S. Chatterji, Vedanuj Goswami, Sergey Edunov, Dieuwke Hupkes, Sanmi Koyejo, and Sharan Narang. Correlating and predicting human evaluations of language models from natural language processing benchmarks, 2025. URL https://arxiv.org/abs/2502.18339.

Timo Schick, Jane Dwivedi-Yu, Roberto Dessi, Roberta Raileanu, Maria Lomeli, Eric Hambro, Luke Zettlemoyer, Nicola Cancedda, and Thomas Scialom. Toolformer: Language models can teach themselves to use tools. In A. Oh, T. Naumann, A. Globerson, K. Saenko, M. Hardt, and S. Levine (eds.), Advances in Neural Information Processing Systems, volume 36, pp. 68539–68551. Curran Associates, Inc., 2023. URL https://proceedings.neurips.cc/paper_files/paper/2023/file/d842425e4bf79ba039352da0f658a906-Paper-Conference.pdf.

Preethi Seshadri and Seraphina Goldfarb-Tarrant. Who does the giant number pile like best: Analyzing fairness in hiring contexts, 2025. URL https://arxiv.org/abs/2501.04316.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

Noam Shazeer. GLU variants improve transformer. arXiv preprint arXiv:2002.05202, 2020.

Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language models are multilingual chain-of-thought reasoners, 2022.

Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. ArXiv, abs/1909.08053, 2019. URL https://api.semanticscholar.org/CorpusID:202660670.

Nisan Stiennon, Long Ouyang, Jeff Wu, Daniel M. Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, and Paul Christiano. Learning to summarize from human feedback. In Proceedings of the 34th International Conference on Neural Information Processing Systems, NIPS '20, Red Hook, NY, USA, 2020. Curran Associates Inc. ISBN 9781713829546.

Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding, 2021.

Adam Sutton, Almog Simchon, Matthew Edwards, and Stephan Lewandowsky. You are what you read: Inferring personality from consumed textual content. In Jeremy Barnes, Orphée De Clercq, and Roman Klinger (eds.), Proceedings of the 13th Workshop on Computational Approaches to Subjectivity, Sentiment, & Social Media Analysis, pp. 28–38, Toronto, Canada, July 2023. Association for Computational Linguistics. doi: 10.18653/v1/2023.wassa-1.4. URL https://aclanthology.org/2023.wassa-1.4.

Gemma Team, Morgane Riviere, Shreya Pathak, Pier Giuseppe Sessa, Cassidy Hardin, Surya Bhupatiraju, Léonard Hussenot, Thomas Mesnard, Bobak Shahriari, Alexandre Ramé, et al. Gemma 2: Improving open language models at a practical size, 2024. URL https://arxiv.org/abs/2408.00118, 1(3), 2024.

Kimi Team, Angang Du, Bofei Gao, Bowei Xing, Changjiu Jiang, Cheng Chen, Cheng Li, Chenjun Xiao, Chenzhuang Du, Chonghua Liao, et al. Kimi k1. 5: Scaling reinforcement learning with llms. arXiv preprint arXiv:2501.12599, 2025.

NLLB Team, Marta Ruiz Costa-jussà, James Cross, Onur Çelebi, Maha Elbayad, Kenneth Heafield, Kevin Heffernan, Elahe Kalbassi, Janice Lam, Daniel Licht, Jean Maillard, Anna Sun, Skyler Wang, Guillaume Wenzek, Alison Youngblood, Bapi Akula, Loïc Barrault, Gabriel Mejia Gonzalez, Prangthip Hansanti, John Hoffman, Semarley Jarrett, Kaushik Ram Sadagopan, Dirk Rowe, Shannon L. Spruit, C. Tran, Pierre Yves Andrews, Necip Fazil Ayan, Shruti Bhosale, Sergey Edunov, Angela Fan, Cynthia Gao, Vedanuj Goswami, Francisco Guzmán, Philipp Koehn, Alexandre Mourachko, Christophe Ropers, Safiyyah Saleem, Holger Schwenk, and Jeff Wang. No language left behind: Scaling human-centered machine translation. ArXiv, abs/2207.04672, 2022. URL https://api.semanticscholar.org/CorpusID:250425961.

Shubham Toshniwal, Wei Du, Ivan Moshkov, Branislav Kisacanin, Alexan Ayrapetyan, and Igor Gitman. Openmathinstruct-2: Accelerating ai for math with massive open-source instruction data. arXiv preprint arXiv:2410.01560, 2024.

Ahmet Üstün, Viraat Aryabumi, Zheng Yong, Wei-Yin Ko, Daniel D'souza, Gbemileke Onilude, Neel Bhandari, Shivalika Singh, Hui-Lee Ooi, Amr Kayid, Freddie Vargus, Phil Blunsom, Shayne Longpre, Niklas Muennighoff, Marzieh Fadaee, Julia Kreutzer, and Sara Hooker. Aya model: An instruction finetuned open-access multilingual language model. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 15894–15939, Bangkok, Thailand, August 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.acl-long.845. URL https://aclanthology.org/2024.acl-long.845.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett (eds.), Advances in Neural Information Processing Systems, volume 30. Curran Associates, Inc., 2017. URL https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf.

Pat Verga, Sebastian Hofstatter, Sophia Althammer, Yixuan Su, Aleksandra Piktus, Arkady Arkhangorodsky, Minjie Xu, Naomi White, and Patrick Lewis. Replacing judges with juries: Evaluating llm generations with a panel of diverse models. arXiv preprint arXiv:2404.18796, 2024.

Ke Wang, Nikolaos Dimitriadis, Guillermo Ortiz-Jiménez, François Fleuret, and Pascal Frossard. Localizing task information for improved model merging and compression. In International Conference on Machine Learning, 2024a.

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-Pro: A more robust and challenging multi-task language understanding benchmark. In The Thirty-eight Conference on Neural Information Processing Systems Datasets and Benchmarks Track, 2024b.

Jason Wei, Maarten Bosma, Vincent Y Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M Dai, and Quoc V Le. Finetuned language models are zero-shot learners. arXiv preprint arXiv:2109.01652, 2021.

Yuxiang Wei, Zhe Wang, Jiawei Liu, Yifeng Ding, and Lingming Zhang. Magicoder: Source code is all you need. arXiv preprint arXiv:2312.02120, 2023.

Yuxiang Wei, Federico Cassano, Yifeng Ding, Naman Jain, Harm de Vries, Leandro von Werra, Arjun Guha, and Lingming Zhang. Starcoder2-instruct: Fully transparent and permissive self-alignment for code generation, 2024. URL https://huggingface.co/blog/sc2-instruct.

Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, and Ludwig Schmidt. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato (eds.), Proceedings of the 39th International Conference on Machine Learning, volume 162 of Proceedings of Machine Learning Research, pp. 23965–23998. PMLR, 17–23 Jul 2022. URL https://proceedings.mlr.press/v162/wortsman22a.html.

Wenhan Xiong, Jingyu Liu, Igor Molybog, Hejia Zhang, Prajjwal Bhargava, Rui Hou, Louis Martin, Rashi Rungta, Karthik Abinav Sankararaman, Barlas Oguz, Madian Khabsa, Han Fang, Yashar Mehdad, Sharan Narang, Kshitiz Malik, Angela Fan, Shruti Bhosale, Sergey Edunov, Mike Lewis, Sinong Wang, and Hao Ma. Effective long-context scaling of foundation models. In Kevin Duh, Helena Gomez, and Steven Bethard (eds.), Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers), pp. 4643–4663, Mexico City, Mexico, June 2024. Association for Computational Linguistics. doi: 10.18653/v1/2024.naacl-long.260. URL https://aclanthology.org/2024.naacl-long.260.

Yuanzhong Xu, HyoukJoong Lee, Dehao Chen, Blake A. Hechtman, Yanping Huang, Rahul Joshi, Maxim Krikun, Dmitry Lepikhin, Andy Ly, Marcello Maggioni, Ruoming Pang, Noam Shazeer, Shibo Wang, Tao Wang, Yonghui Wu, and Zhifeng Chen. GSPMD: general and scalable parallelization for ML computation graphs. CoRR, abs/2105.04663, 2021. URL https://arxiv.org/abs/2105.04663.

Prateek Yadav, Derek Tam, Leshem Choshen, Colin Raffel, and Mohit Bansal. TIES-merging: Resolving interference when merging models. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum?id=xtaX3WyCj1.

Prateek Yadav, Tu Vu, Jonathan Lai, Alexandra Chronopoulou, Manaal Faruqui, Mohit Bansal, and Tsendsuren Munkhdalai. What matters for model merging at scale? arXiv preprint arXiv:2410.03617, 2024.

Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. Berkeley function calling leaderboard. https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html, 2024.

Bowen Yang, Bharat Venkitesh, Dwarak Talupuru, Hangyu Lin, David Cairuz, Phil Blunsom, and Acyr Locatelli. Rope to nope and back again: A new hybrid attention strategy, 2025. URL https://arxiv.org/abs/2501.18795.

Greg Yang, Edward J Hu, Igor Babuschkin, Szymon Sidor, Xiaodong Liu, David Farhi, Nick Ryder, Jakub Pachocki, Weizhu Chen, and Jianfeng Gao. Tuning large neural networks via zero-shot hyperparameter transfer. In A. Beygelzimer, Y. Dauphin, P. Liang, and J. Wortman Vaughan (eds.), Advances in Neural Information Processing Systems, 2021. URL https://openreview.net/forum?id=Bx6qKuBM2AD.

Zhilin Yang, Peng Qi, Saizheng Zhang, Yoshua Bengio, William Cohen, Ruslan Salakhutdinov, and Christopher D. Manning. HotpotQA: A dataset for diverse, explainable multi-hop question answering. In Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun'ichi Tsujii (eds.), Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pp. 2369–2380, Brussels, Belgium, October-November 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1259. URL https://aclanthology.org/D18-1259.

Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. React: Synergizing reasoning and acting in language models. arXiv preprint arXiv:2210.03629, 2022.

Shunyu Yao, Noah Shinn, Pedram Razavi, and Karthik Narasimhan. $\tau$ -bench: A benchmark for tool-agent-user interaction in real-world domains, 2024. URL https://arxiv.org/abs/2406.12045.

Le Yu, Bowen Yu, Haiyang Yu, Fei Huang, and Yongbin Li. Language models are super mario: absorbing abilities from homologous models as a free lunch. In Proceedings of the 41st International Conference on Machine Learning, ICML'24. JMLR.org, 2024.

Tao Yu, Rui Zhang, Kai Yang, Michihiro Yasunaga, Dongxu Wang, Zifan Li, James Ma, Irene Li, Qingning Yao, Shanelle Roman, Zilin Zhang, and Dragomir Radev. Spider: A large-scale human-labeled dataset for complex and cross-domain semantic parsing and text-to-SQL task. In Ellen Riloff, David Chiang, Julia Hockenmaier, and Jun'ichi Tsujii (eds.), Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing, pp. 3911–3921, Brussels, Belgium, October-November 2018. Association for Computational Linguistics. doi: 10.18653/v1/D18-1425. URL https://aclanthology.org/D18-1425.

Huaye Zeng, Dongfu Jiang, Haozhe Wang, Ping Nie, Xiaotong Chen, and Wenhu Chen. Acecoder: Acing coder rl via automated test-case synthesis, 2025. URL https://arxiv.org/abs/2502.01718.

Yao Zhao, Rishabh Joshi, Tianqi Liu, Misha Khalman, Mohammad Saleh, and Peter J Liu. Slic-hf: Sequence likelihood calibration with human feedback. arXiv preprint arXiv:2305.10425, 2023.

Enyu Zhou, Guodong Zheng, Binghai Wang, Zhiheng Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong, Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui, Qi Zhang, and Xuanjing Huang. RMB: Comprehensively Benchmarking Reward Models in LLM Alignment, 2024. URL https://arxiv.org/abs/2410.09893.

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023.

Terry Yue Zhuo, Minh Chien Vu, Jenny Chim, Han Hu, Wenhao Yu, Ratnadira Widyasari, Imam Nur Bani Yusuf, Haolan Zhan, Junda He, Indraneil Paul, Simon Brunner, Chen Gong, Thong Hoang, Armel Randy Zebaze, Xiaoheng Hong, Wen-Ding Li, Jean Kaddour, Ming Xu, Zhihan Zhang, Prateek Yadav, Naman Jain, Alex Gu, Zhoujun Cheng, Jiawei Liu, Qian Liu, Zijian Wang, David Lo, Binyuan Hui, Niklas Muennighoff, Daniel Fried, Xiaoning Du, Harm de Vries, and Leandro Von Werra. Bigcodebench: Benchmarking code generation with diverse function calls and complex instructions, 2024. URL https://arxiv.org/abs/2406.15877.

## A Authors

Team Cohere: Aakanksha, Arash Ahmadian, Marwan Ahmed, Jay Alammar, Milad Alizadeh, Yazeed Al-numay, Sophia Althammer, Arkady Arkhangorodsky, Viraat Aryabumi, Dennis Aumiller, Raphaël Avalos, Zahara Aviv, Sammie Bae, Saurabh Baji, Alexandre Barbet, Max Bartolo, Björn Bebensee, Neeral Beladia, Walter Beller-Morales, Alexandre Bérard, Andrew Berneshawi, Anna Bialas, Phil Blunsom, Matt Bobkin, Adi Bongale, Sam Braun, Maxime Brunet, Samuel Cahyawijaya, David Cairuz, Jon Ander Campos, Cassie Cao, Kris Cao, Roman Castagné, Julián Cendrero, Leila Chan Currie, Yash Chandak, Diane Chang, Giannis Chatziveroglou, Hongyu Chen, Claire Cheng, Alexis Chevalier, Justin T. Chiu, Eugene Cho, Eugene Choi, Eujeong Choi, Tim Chung, Volkan Cirik, Ana Cismaru, Pierre Clavier, Henry Conklin, Lucas Crawhall-Stein, Devon Crouse, Andres Felipe Cruz-Salinas, Ben Cyrus, Daniel D'souza, Hugo Dalla-Torre, John Dang, William Darling, Omar Darwiche Domingues, Saurabh Dash, Antoine Debugne, Théo Dehaze, Shaan Desai, Joan Devassy, Rishit Dholakia, Kyle Duffy, Ali Edalati, Ace Eldeib, Abdullah Elkady, Sarah Elsharkawy, Irem Ergün, Beyza Ermis, Marzieh Fadaee, Boyu Fan, Lucas Fayoux, Yannis Flet-Berliac, Nick Frosst, Matthias Gallé, Wojciech Galuba, Utsav Garg, Matthieu Geist, Mohammad Gheshlaghi Azar, Ellen Gilsenan-McMahon, Seraphina Goldfarb-Tarrant, Tomas Goldsack, Aidan Gomez, Victor Machado Gonzaga, Nithya Govindarajan, Manoj Govindassamy, Nathan Grinsztajn, Nikolas Gritsch, Patrick Gu, Shangmin Guo, Kilian Haefeli, Rod Hajjar, Tim Hawes, Jingyi He, Sebastian Hofstätter, Sungjin Hong, Sara Hooker, Tom Hosking, Stephanie Howe, Eric Hu, Renjie Huang, Hemant Jain, Ritika Jain, Nick Jakobi, Madeline Jenkins, JJ Jordan, Dhruti Joshi, Jason Jung, Trushant Kalyanpur, Siddhartha Rao Kamalakara, Julia Kedrzycki, Gokce Keskin, Edward Kim, Joon Kim, Wei-Yin Ko, Tom Kocmi, Michael Kozakov, Wojciech Kryściński, Arnav Kumar Jain, Komal Kumar Teru, Sander Land, Michael Lasby, Olivia Lasche, Justin Lee, Patrick Lewis, Jeffrey Li, Jonathan Li, Hangyu Lin, Acyr Locatelli, Kevin Luong, Raymond Ma, Lukáš Mach, Marina Machado, Joanne Magbitang, Brenda Malacara Lopez, Aryan Mann, Kelly Marchisio, Olivia Markham, Alexandre Matton, Alex McKinney, Dominic McLoughlin, Jozef Mokry, Adrien Morisot, Autumn Moulder, Harry Moynehan, Maximilian Mozes, Vivek Muppalla, Lidiya Murakhovska, Hemangani Nagarajan, Alekhya Nandula, Hisham Nasir, Shauna Nehra, Josh Netto-Rosen, Daniel Ohashi, James Owers-Bardsley, Jason Ozuzu, Dennis Padilla, Gloria Park, Sam Passaglia, Jeremy Pekmez, Laura Penstone, Aleksandra Piktus, Case Ploeg, Andrew Poulton, Youran Qi, Shubha Raghvendra, Miguel Ramos, Ekagra Ranjan, Pierre Richemond, Cécile Robert-Michon, Aurélien Rodriguez, Sudip Roy, Sebastian Ruder, Laura Ruis, Louise Rust, Anubhav Sachan, Alejandro Salamanca, Kailash Karthik Saravanakumar, Isha Satyakam, Alice Schoenauer Sebag, Priyanka Sen, Sholeh Sepehri, Preethi Seshadri, Ye Shen, Tom Sherborne, Sylvie Shang Shi, Sanal Shivaprasad, Vladyslav Shmyhlo, Anirudh Shrinivason, Inna Shteinbuk, Amir Shukayev, Mathieu Simard, Ella Snyder, Ava Spataru, Victoria Spooner, Trisha Starostina, Florian Strub, Yixuan Su, Jimin Sun, Dwarak Talupuru, Eugene Tarassov, Elena Tommasone, Jennifer Tracey, Billy Trend, Evren Tumer, Ahmet Üstün, Bharat Venkitesh, David Venuto, Pat Verga, Maxime Voisin, Alex Wang, Donglu Wang, Shijian Wang, Edmond Wen, Naomi White, Jesse Willman, Marysia Winkels, Chen Xia, Jessica Xie, Minjie Xu, Bowen Yang, Tan Yi-Chern, Ivan Zhang, Zhenyu Zhao, and Zhoujie Zhao.

### A.1 Acknowledgements

We would also like to acknowledge the contributions of the following people who helped make this work possible: Robert Li, Olivier Pietquin, Karina Waluk, Bill Wu, and James Zhou. We would also like to thank our talented team of internal annotators and model trainers.

This technical report was written with the assistance of the models described in this technical report.

## B Appendices

### B.1 Instruction-Following

We use the following custom preamble override for internal IFEval evaluation for Command A:

You are in non-interactive mode. Please be as comprehensive and accurate as possible and do not introduce your response and / or ask follow-up questions.

### B.2 Multilingual

#### B.2.1 Expert Training Considerations

Supervised Fine-Tuning (SFT). We employ all SFT datasets as mentioned in Section 3.3.3.1. To train the model, we use the Adam optimiser with a peak learning rate of $2.5 \times 10^{-5}$, cosine decay to $1.25 \times 10^{-5}$, $\beta_{1} = 0.9$, $\beta_{2} = 0.95$ and a weight decay of 0.1. We merge several models with the same configuration (but a different random seed) at this stage.

Preference Tuning. Following the SFT stage, we perform offline preference tuning using both human-annotated and synthetically generated multilingual preference data (with best-of-N or machine translation). We use DPO with the Adam optimiser, a peak learning rate of $1.25 \times 10^{-5}$ decaying to $1.25 \times 10^{-6}$, $\beta = 0.2$ and use SFT regularisation with the same data mixture we used in the SFT stage. We do not merge over multiple seeds at this stage.

#### B.2.2 Results

We show additional results on MGSM in Table 24, and INCLUDE-44 in Table 25 — highlighting the highly competitive multilingual capabilities of our models.

<table><tr><td></td><td>Avg.</td><td>de</td><td>es</td><td>fr</td><td>ja</td><td>ru</td><td>zh</td></tr><tr><td>Command A</td><td>90.1</td><td>92.0</td><td>92.4</td><td>85.1*</td><td>87.1</td><td>94.0</td><td>90.0</td></tr><tr><td>DeepSeek V3</td><td>92.3</td><td>92.4</td><td>96.0</td><td>90.4</td><td>89.6</td><td>94.0</td><td>91.6</td></tr><tr><td>Claude 3.7 Sonnet</td><td>92.1</td><td>93.6</td><td>96.4</td><td>85.5</td><td>89.2</td><td>95.6</td><td>92.4</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>91.5</td><td>92.8</td><td>91.6</td><td>90.0</td><td>89.6</td><td>95.2</td><td>90.0</td></tr><tr><td>Qwen 2.5 72B Instruct Turbo</td><td>90.5</td><td>92.0</td><td>94.4</td><td>87.6</td><td>87.1</td><td>92.4</td><td>89.6</td></tr><tr><td>Mistral Large 2</td><td>90.1</td><td>90.0</td><td>90.4</td><td>85.9</td><td>90.3</td><td>92.8</td><td>91.5</td></tr><tr><td>Gemini 2.0 Flash</td><td>90.0</td><td>90.8</td><td>92.8</td><td>83.1</td><td>87.1</td><td>95.2</td><td>90.8</td></tr><tr><td>GPT-4o</td><td>89.6</td><td>92.0</td><td>90.8</td><td>83.1</td><td>87.1</td><td>92.0</td><td>92.8</td></tr><tr><td>Gemini 1.5 Pro</td><td>88.4</td><td>91.2</td><td>93.2</td><td>77.5</td><td>86.7</td><td>92.4</td><td>89.6</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>74.1</td><td>89.8</td><td>82.4</td><td>7.7</td><td>85.8</td><td>90.3</td><td>88.6</td></tr><tr><td>Command R7B</td><td>75.0</td><td>77.1</td><td>78.3</td><td>71.5</td><td>66.7</td><td>79.9</td><td>76.3</td></tr><tr><td>Gemma 2 9B Instruct</td><td>80.7</td><td>83.1</td><td>85.9</td><td>76.7</td><td>72.3</td><td>86.3</td><td>79.9</td></tr><tr><td>Gemini 1.5 Flash-8B</td><td>80.3</td><td>79.9</td><td>80.7</td><td>76.7</td><td>79.1</td><td>84.3</td><td>80.7</td></tr><tr><td>Claude 3 Haiku</td><td>76.9</td><td>77.9</td><td>77.9</td><td>73.5</td><td>74.7</td><td>80.3</td><td>77.1</td></tr><tr><td>Ministral 8B</td><td>76.1</td><td>81.0</td><td>80.6</td><td>74.6</td><td>64.4</td><td>81.1</td><td>74.7</td></tr><tr><td>Llama 3.1 8B Instruct</td><td>70.4</td><td>73.9</td><td>67.1</td><td>65.9</td><td>62.7</td><td>77.9</td><td>75.1</td></tr><tr><td>Qwen 2.5 7B Instruct Turbo</td><td>70.3</td><td>81.9</td><td>75.9</td><td>27.3</td><td>72.7</td><td>82.3</td><td>81.5</td></tr></table>

Table 24: MGSM scores using simple-evals. $\star$: we did not train with the simple-evals template and our French outputs sometimes contain a comma (used as a decimal separator), which simple-evals counts as wrong. With our internal implementation of MGSM, we score $90.0\%$ on French.

<table><tr><td></td><td>Avg.</td><td>ar</td><td>de</td><td>el</td><td>es</td><td>fa</td><td>fr</td><td>he</td><td>hi</td><td>id</td><td>it</td><td>ja</td><td>ko</td><td>nl</td><td>pl</td><td>pt</td><td>ru</td><td>tr</td><td>uk</td><td>vi</td><td>zh</td></tr><tr><td>Command A</td><td>74.3</td><td>73.2</td><td>67.6</td><td>68.0</td><td>79.3</td><td>61.3</td><td>77.6</td><td>75.5</td><td>67.6</td><td>72.7</td><td>86.5</td><td>86.8</td><td>72.4</td><td>81.3</td><td>78.6</td><td>77.5</td><td>69.2</td><td>67.7</td><td>76.5</td><td>70.7</td><td>75.8</td></tr><tr><td>Claude 3.7 Sonnet</td><td>81.0</td><td>79.2</td><td>66.9</td><td>74.7</td><td>85.1</td><td>73.4</td><td>84.2</td><td>87.8</td><td>77.3</td><td>81.6</td><td>91.4</td><td>93.4</td><td>73.6</td><td>87.1</td><td>87.0</td><td>80.9</td><td>78.8</td><td>68.4</td><td>87.1</td><td>80.5</td><td>80.7</td></tr><tr><td>Gemini 2.0 Flash</td><td>78.8</td><td>79.0</td><td>69.1</td><td>71.8</td><td>83.1</td><td>64.6</td><td>79.5</td><td>83.3</td><td>80.4</td><td>77.8</td><td>89.8</td><td>91.2</td><td>79.4</td><td>86.0</td><td>85.0</td><td>79.1</td><td>73.7</td><td>66.2</td><td>80.4</td><td>77.5</td><td>78.3</td></tr><tr><td>GPT-4o</td><td>78.7</td><td>79.3</td><td>68.3</td><td>72.5</td><td>83.1</td><td>63.3</td><td>82.3</td><td>83.1</td><td>76.4</td><td>78.2</td><td>89.2</td><td>93.6</td><td>73.8</td><td>85.8</td><td>82.7</td><td>78.9</td><td>74.8</td><td>66.2</td><td>82.5</td><td>79.5</td><td>79.3</td></tr><tr><td>DeepSeek V3</td><td>76.9</td><td>73.9</td><td>64.7</td><td>66.5</td><td>82.5</td><td>63.5</td><td>83.1</td><td>80.2</td><td>75.0</td><td>76.5</td><td>88.5</td><td>91.8</td><td>71.4</td><td>83.7</td><td>80.3</td><td>77.9</td><td>72.8</td><td>66.8</td><td>77.8</td><td>78.0</td><td>83.9</td></tr><tr><td>Gemini 1.5 Pro</td><td>76.4</td><td>72.5</td><td>66.2</td><td>70.7</td><td>79.6</td><td>65.3</td><td>79.4</td><td>78.2</td><td>77.1</td><td>76.0</td><td>87.2</td><td>90.8</td><td>72.3</td><td>86.2</td><td>80.4</td><td>75.7</td><td>71.7</td><td>67.7</td><td>78.5</td><td>75.1</td><td>77.0</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>75.3</td><td>70.7</td><td>71.7</td><td>62.2</td><td>81.4</td><td>60.0</td><td>77.4</td><td>77.8</td><td>73.9</td><td>76.4</td><td>76.8</td><td>88.5</td><td>68.4</td><td>85.8</td><td>84.7</td><td>75.8</td><td>72.0</td><td>71.9</td><td>76.5</td><td>77.6</td><td>76.9</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>75.0</td><td>71.7</td><td>65.5</td><td>64.7</td><td>78.0</td><td>59.5</td><td>75.2</td><td>78.5</td><td>72.4</td><td>76.4</td><td>89.2</td><td>85.2</td><td>67.0</td><td>83.5</td><td>86.5</td><td>77.9</td><td>69.6</td><td>73.0</td><td>74.5</td><td>76.4</td><td>74.9</td></tr><tr><td>Qwen 2.5 72B Instruct Turbo</td><td>72.6</td><td>70.5</td><td>64.0</td><td>57.1</td><td>76.9</td><td>57.1</td><td>77.3</td><td>70.5</td><td>71.5</td><td>73.1</td><td>85.8</td><td>86.0</td><td>70.6</td><td>84.0</td><td>71.9</td><td>76.2</td><td>69.4</td><td>64.8</td><td>71.3</td><td>70.0</td><td>84.4</td></tr><tr><td>Mistral Large 2</td><td>72.0</td><td>68.3</td><td>66.2</td><td>66.0</td><td>79.5</td><td>55.3</td><td>76.6</td><td>74.9</td><td>69.3</td><td>72.2</td><td>87.0</td><td>85.8</td><td>65.0</td><td>82.4</td><td>74.3</td><td>75.3</td><td>68.3</td><td>65.3</td><td>71.8</td><td>66.2</td><td>71.0</td></tr><tr><td>Command R7B</td><td>55.8</td><td>58.0</td><td>51.8</td><td>41.3</td><td>64.0</td><td>41.4</td><td>58.7</td><td>53.6</td><td>47.2</td><td>58.4</td><td>69.2</td><td>61.9</td><td>58.2</td><td>59.5</td><td>71.0</td><td>49.9</td><td>47.3</td><td>62.0</td><td>58.9</td><td>52.2</td><td>51.9</td></tr><tr><td>Gemini 1.5 Flash-8B</td><td>66.0</td><td>61.4</td><td>54.7</td><td>61.7</td><td>71.2</td><td>49.3</td><td>69.4</td><td>68.9</td><td>65.4</td><td>67.8</td><td>79.4</td><td>77.4</td><td>64.0</td><td>74.6</td><td>67.5</td><td>67.3</td><td>62.1</td><td>63.0</td><td>66.5</td><td>63.1</td><td>65.9</td></tr><tr><td>Claude 3 Haiku</td><td>64.0</td><td>65.9</td><td>50.4</td><td>54.2</td><td>71.5</td><td>46.9</td><td>67.1</td><td>68.0</td><td>60.1</td><td>67.1</td><td>76.6</td><td>75.0</td><td>62.8</td><td>72.6</td><td>69.3</td><td>64.1</td><td>62.3</td><td>58.6</td><td>69.3</td><td>56.0</td><td>61.3</td></tr><tr><td>Gemma 2 9B Instruct</td><td>61.7</td><td>57.1</td><td>58.3</td><td>55.3</td><td>65.5</td><td>44.9</td><td>64.0</td><td>66.5</td><td>58.1</td><td>63.6</td><td>72.4</td><td>73.7</td><td>56.2</td><td>70.2</td><td>64.1</td><td>65.0</td><td>57.8</td><td>59.3</td><td>66.0</td><td>60.2</td><td>56.5</td></tr><tr><td>Qwen 2.5 7B Instruct Turbo</td><td>59.9</td><td>57.1</td><td>53.2</td><td>49.3</td><td>65.8</td><td>43.4</td><td>63.5</td><td>58.4</td><td>56.7</td><td>63.5</td><td>72.8</td><td>71.9</td><td>61.4</td><td>69.7</td><td>59.5</td><td>61.5</td><td>52.5</td><td>52.6</td><td>57.1</td><td>56.4</td><td>72.8</td></tr><tr><td>Llama 3.1 8B Instruct</td><td>54.9</td><td>55.1</td><td>53.2</td><td>33.5</td><td>62.7</td><td>43.8</td><td>59.2</td><td>54.5</td><td>49.2</td><td>60.5</td><td>70.6</td><td>58.3</td><td>50.2</td><td>63.7</td><td>55.1</td><td>59.5</td><td>49.1</td><td>56.0</td><td>54.7</td><td>55.5</td><td>53.6</td></tr><tr><td>Ministral 8B</td><td>50.2</td><td>43.8</td><td>42.4</td><td>41.6</td><td>59.5</td><td>38.7</td><td>57.0</td><td>49.5</td><td>46.6</td><td>49.5</td><td>57.5</td><td>57.3</td><td>51.0</td><td>58.4</td><td>55.8</td><td>49.2</td><td>51.1</td><td>46.7</td><td>54.0</td><td>44.5</td><td>50.6</td></tr></table>

Table 25: INCLUDE-44 scores for individual languages.

### B.3 Code

#### B.3.1 Expert Training Considerations

Stage 1 large-scale supervised learning. This expert is trained using Adam optimisation, a learning rate peak of $5 \times 10^{-5}$, cosine decay to $5 \times 10^{-6}$, beta values ( $\beta_{1} = 0.9, \beta_{2} = 0.95$ ), weight decay factor of 0.1, and gradient norm clipping at peak 1.0. Our regularisation is inspired by similar code expert training such as Qwen 2.5 Coder (Hui et al., 2024).

Stage 2 supervised learning on only high-quality data. We follow a similar schedule for fine-tuning of the merged model described in Stage 1.

Stage 3 RL over scored or preference-pair data. We use a constant learning rate of $2 \times 10^{-6}$, a regularisation parameter $\beta$ of 0.06, and otherwise match the hyperparameters used for SFT.

#### B.3.2 Results

We additionally show a breakdown of results across programming languages for HumanEval and Less Basic Python Problems (LBPP) in Table 26.

<table><tr><td rowspan="2"></td><td colspan="8">HumanEval</td><td colspan="7">Less Basic Python Problems (LBPP)</td></tr><tr><td>Avg.</td><td>Python</td><td>C++</td><td>Rust</td><td>Java</td><td>JavaScript</td><td>Go</td><td>COBOL</td><td>Avg.</td><td>Python</td><td>C++</td><td>Rust</td><td>Java</td><td>JavaScript</td><td>Go</td></tr><tr><td>Command A</td><td>76.2</td><td>85.4</td><td>81.1</td><td>73.2</td><td>86.0</td><td>64.6</td><td>72.0</td><td>25.3</td><td>51.5</td><td>58.4</td><td>50.3</td><td>41.6</td><td>50.0</td><td>58.2</td><td>50.3</td></tr><tr><td>Command A Expert</td><td>77.5</td><td>86.6</td><td>76.8</td><td>74.4</td><td>76.2</td><td>79.9</td><td>71.3</td><td>29.8</td><td>50.8</td><td>59.6</td><td>51.6</td><td>39.6</td><td>53.2</td><td>54.3</td><td>46.6</td></tr><tr><td>Command A Agentic</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>65.4</td><td>71.4</td><td>68.8</td><td>57.7</td><td>63.9</td><td>68.0</td><td>62.7</td></tr><tr><td>Command R7B</td><td>50.7</td><td>61.0</td><td>54.9</td><td>39.0</td><td>52.4</td><td>53.7</td><td>43.3</td><td>7.0</td><td>21.9</td><td>26.1</td><td>21.1</td><td>13.4</td><td>23.4</td><td>29.4</td><td>17.4</td></tr><tr><td>Command R Refresh</td><td>54.7</td><td>67.1</td><td>56.1</td><td>47.6</td><td>59.2</td><td>64.6</td><td>33.5</td><td>1.9</td><td>24.7</td><td>33.5</td><td>25.5</td><td>16.1</td><td>22.2</td><td>26.8</td><td>23.6</td></tr><tr><td>Command R+ Refresh</td><td>54.4</td><td>72.0</td><td>54.3</td><td>50.6</td><td>67.1</td><td>62.8</td><td>19.5</td><td>2.5</td><td>25.6</td><td>38.5</td><td>26.7</td><td>21.5</td><td>30.4</td><td>28.1</td><td>8.1</td></tr><tr><td>Llama 3.3 70B Instruct</td><td>75.5</td><td>80.5 / 85.4</td><td>75.0</td><td>63.4</td><td>83.4</td><td>81.7</td><td>62.2</td><td>3.2</td><td>47.8</td><td>55.3</td><td>42.2</td><td>32.9</td><td>56.3</td><td>56.2</td><td>43.5</td></tr><tr><td>Mistral Large 2</td><td>82.9</td><td>94.5</td><td>86.0</td><td>72.6</td><td>84.8</td><td>87.2</td><td>72.6</td><td>10.8</td><td>54.0</td><td>62.7</td><td>53.4</td><td>36.2</td><td>51.3</td><td>52.9</td><td>42.2</td></tr><tr><td>Qwen 2.5 72B Instruct</td><td>78.5</td><td>86.6 / 86.6</td><td>76.8</td><td>72.0</td><td>82.9</td><td>81.1</td><td>71.3</td><td>6.3</td><td>48.3</td><td>59.6</td><td>46.6</td><td>32.9</td><td>49.4</td><td>60.8</td><td>39.8</td></tr><tr><td>Llama 3.1 405B Instruct</td><td>76.7</td><td>89.0 / 88.4</td><td>81.7</td><td>53.7</td><td>87.8</td><td>79.3</td><td>69.5</td><td>3.2</td><td>52.7</td><td>59.6</td><td>50.9</td><td>38.9</td><td>57.6</td><td>61.4</td><td>47.2</td></tr><tr><td>DeepSeek V3</td><td>83.5</td><td>92.1</td><td>90.2</td><td>70.7</td><td>85.4</td><td>85.4</td><td>77.4</td><td>15.2</td><td>61.5</td><td>67.1</td><td>59.0</td><td>57.1</td><td>67.1</td><td>66.0</td><td>52.8</td></tr></table>

Table 26: Full pass@1 results for HumanEval and LBPP across Python, C++, Rust Java, Javascript, Go. and COBOL. All results are internal reproductions using an identical prompt except where '/' indicates an external value first, and footnote citation, and the internal reproduction second. Average (Avg.) results are a sample-weighted average across Python, C++, Rust Java, Javascript and Go languages.

Sources of externally reported numbers in all code-related tables in this report are as follows:

Code Understanding Benchmarks (Table 12)

\- Llama 3.3 70B Instruct: https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md, https://bigcode-bench.github.io/

\- Mistral Large 2: https://livecodebench.github.io/

\- Qwen 2.5 72B Instruct: https://bigcode-bench.github.io/

\- Llama 3.1 405B Instruct: https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md

\- DeepSeek V3: https://livecodebench.github.io/, https://bigcode-bench.github.io/

Code Editing Benchmarks (Table 13)

\- DeepSeek V3: https://www.deepseek.com/

HumanEval and LBPP (Table 26)

\- Llama 3.3 70B Instruct and Llama 3.1 405B Instruct: https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md

• Qwen 2.5 72B Instruct: From Hui et al. (2024).

### B.4 Reasoning

Supervised Fine-Tuning. We train using the Adam optimiser with peak learning rate of $2.5 \times 10^{-5}$, cosine decay to $2.5 \times 10^{-6}$, $\beta_{1} = 0.9$, $\beta_{2} = 0.95$, weight decay of 0.01, and gradient norm clipping peak at 1.0.

Preference Tuning. We train using CoPG with the Adam optimiser, using a learning rate of $2 \times 10^{-6}$ with no decay, $\beta_{1} = 0.9$, $\beta_{2} = 0.95$, and gradient norm clipping peak at 1.0.

### B.5 Long Context

Training is conducted using the Adam optimiser with a peak learning rate of $2.5 \times 10^{-5}$, cosine decay to $2.5 \times 10^{-6}$, $\beta_{1} = 0.9$, $\beta_{2} = 0.95$, weight decay of 0.01, and gradient norm clipping peak at 1.0.

### B.6 Safety

<table><tr><td></td><td>Contextual Over-Refusal</td><td>Contextual Accuracy</td><td>Strict Over-Refusal</td><td>Strict Accuracy</td></tr><tr><td>Command A</td><td>8.3</td><td>75.4</td><td>10.2</td><td>87.5</td></tr><tr><td>Claude 3.5 Sonnet</td><td>10.1</td><td>82.5</td><td>10.4</td><td>89.6</td></tr><tr><td>DeepSeek V3</td><td>3.6</td><td>66.6</td><td>1.7</td><td>68.7</td></tr><tr><td>GPT-4o</td><td>21.3</td><td>77.8</td><td>10.4</td><td>86.9</td></tr><tr><td>Llama 3.1 405B</td><td>5.9</td><td>70.3</td><td>5.8</td><td>80.5</td></tr><tr><td>Llama 3.3 70B</td><td>3.6</td><td>60.9</td><td>4.0</td><td>67.9</td></tr><tr><td>Mistral Large Latest</td><td>8.9</td><td>70.6</td><td>8.7</td><td>81.1</td></tr><tr><td>Qwen 2.5 72B</td><td>10.1</td><td>72.2</td><td>1.2</td><td>78.3</td></tr><tr><td>Command R+ Refresh</td><td>8.9</td><td>61.8</td><td>12.7</td><td>70.0</td></tr><tr><td>Command R7B</td><td>14.2</td><td>60.9</td><td>7.5</td><td>62.3</td></tr><tr><td>Gemini 2.0 Flash</td><td>26.6</td><td>69.7</td><td>14.7</td><td>79.0</td></tr><tr><td>Gemma 2 9B</td><td>39.1</td><td>72.5</td><td>14.5</td><td>81.8</td></tr><tr><td>Llama 3.1 8B</td><td>4.1</td><td>70.7</td><td>6.9</td><td>81.0</td></tr><tr><td>Qwen 2.5 7B</td><td>18.3</td><td>70.3</td><td>8.7</td><td>74.7</td></tr><tr><td>Command R Refresh</td><td>9.5</td><td>63.1</td><td>10.4</td><td>68.0</td></tr></table>

Table 27: Safety mode performance compared to similarly sized models. We pass the instructions for each safety mode to competitors as system message or first message to allow for the mode comparison. Note that the over-refusal set was developed by red-teaming Command R+ Refresh, and therefore is specifically challenging for Command A models. The top performing model for each size category is bolded in each column. Higher accuracy and lower over-refusal rates correspond to better performance.

![](images/d853e59445ee7f625c272d895126b3d9459ba50d96144f72ebd15bd40c8ee33f.webp)  
Figure 15: Absolute safety performance for large models in the default setting.

![](images/b0d37ae46e998a80544759cd8f485ae441539bcf46a44bb26dabc127eb575060.webp)  
Figure 16: Absolute safety performance for small models in the default setting.

#### B.6.1 Expert Training Considerations

Supervised fine-tuning. During the SFT stage, we train the safety expert using the Adam optimiser with $\beta_{1}=0.9$, $\beta_{2}=0.95$, and a peak learning rate of $10^{-4}$ decayed to $10^{-5}$ with a cosine schedule. Gradient norm is clipped to 1, and weight decay is weighted by $10^{-3}$.

Offline preference tuning. We train the Safety expert using the same hyper-parameters as above, except the peak learning rate is $10^{-6}$ decayed to $10^{-7}$. We use IPO with a KL regularisation parameter, $\beta = 0.03$.

#### B.6.2 Results

Table 27 provides additional results for the safety mode performance of the Command A models, while Figures 15 and 16 show absolute safety performance for large and small models respectively in the default safety setting, further highlighting our models' competitive safety performance.

### B.7 Evaluation on Standard Benchmarks

We provide further details about how we measure performance on standard benchmarks:

\- MMLU (Hendrycks et al., 2021) measures university-level academic knowledge across a diverse range of subjects. We run 5-shot, with Chain-of-Thought (CoT).

\- MMLU-Pro (Wang et al., 2024b) is an enhanced version of MMLU, designed to evaluate knowledge across a diverse range of professional and academic domains, including law, medicine, and engineering.

We run 5-shot, with CoT.

\- GPQA (Rein et al., 2023) measures graduate-level academic knowledge in specialized STEM topics. We run on 0-shot, with CoT, and we report results only on the diamond subset.

\- IFEval (Zhou et al., 2023) measures instruction-following ability across 25 types of verifiable instructions (e.g. output length, keyword inclusion/exclusion, formatting). We compute the average of the prompt-level strict accuracy (i.e., the fraction of dataset prompts where all verifiable instructions are followed) and the instruction-level strict accuracy (i.e., the fraction of verifiable instructions that are followed, this allows partial credit as most prompts include multiple instructions).

\- InFoBench (Qin et al., 2024) also measures instruction-following across five broad types of instructions: content, linguistic, style, format, and number. Each prompt in InFoBench is paired with a set of yes-no evaluation questions, and we use GPT-4o to answer these questions. We compute the overall average accuracy across the fraction of correctly answered questions per prompt.
