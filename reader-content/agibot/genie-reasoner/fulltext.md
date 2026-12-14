---
id: agibot:genie-reasoner
title: Unified Embodied VLM Reasoning with Robotic Action via Autoregressive Discretized Pre-training
source_url: https://arxiv.org/abs/2512.24125v3
source_sha256: 2df3595c3d45ab7213e1fadeb66354b3c1d0a02c67743373931b1bdb30b09d60
arxiv_id: 2512.24125
arxiv_version: v3
arxiv_eprint_sha256: ea31536c20e75523bde192cd66c6f412a93146102db3a22875eddbb0b6758570
arxiv_main_tex: main.tex
---
# Unified Embodied VLM Reasoning with Robotic Action via Autoregressive Discretized Pre-training

Yi Liu$^{1*}$, Sukai Wang$^{1*\dagger}$, Dafeng Wei$^{1}$, Xiaowei Cai$^{1}$, Linqing Zhong$^{1}$, Jiange Yang$^{1}$, Guanghui Ren$^{2}$,\
Jinyu Zhang$^{1,3}$, Maoqing Yao$^{2}$, Chuankang Li$^{1}$, Xindong He$^{1}$, Liliang Chen$^{1}$, Jianlan Luo$^{1,3\ddagger}$\
$^{1}$AgiBot Research $^{2}$AgiBot $^{3}$Shanghai Innovation Institute\

**Abstract**

General-purpose robotic systems operating in open-world environments must achieve both broad generalization and high-precision action execution, a combination that remains challenging for existing Vision-Language-Action (VLA) models. While large Vision-Language Models (VLMs) improve semantic generalization, insufficient embodied reasoning leads to brittle behavior, and conversely, strong reasoning alone is inadequate without precise control. To provide a decoupled and quantitative assessment of this bottleneck, we introduce Embodied Reasoning Intelligence Quotient (ERIQ), a large-scale embodied reasoning benchmark in robotic manipulation, comprising 6K+ question–answer pairs across four reasoning dimensions. By decoupling reasoning from execution, ERIQ enables systematic evaluation and reveals a strong positive correlation between embodied reasoning capability and end-to-end VLA generalization. To bridge the gap from reasoning to precise execution, we propose FACT, a flow-matching-based action tokenizer that converts continuous control into discrete sequences while preserving high-fidelity trajectory reconstruction. The resulting GenieReasoner jointly optimizes reasoning and action in a unified space, outperforming both continuous-action and prior discrete-action baselines in real-world tasks. Together, ERIQ and FACT provide a principled framework for diagnosing and overcoming the reasoning–precision trade-off, advancing robust, general-purpose robotic manipulation.

![](images/4369eaa6aef4f82342ce7eb20c6fc79697e25cf5443a2f54b1a1e938acdc132f.webp)

Figure 1: Overview of GenieReasoner. (Left) We leverage large-scale general and embodied multimodal data alongside FACT, a flow-matching tokenizer that discretizes continuous actions for alignment with semantic inputs. (Center) A unified autoregressive transformer co-optimizes high-level reasoning and low-level control via next-token prediction. (Right) This design yields state-of-the-art results: a 41% accuracy improvement on ERIQ, superior reconstruction fidelity compared to $\pi_0$-FAST, and robust real-world generalization outperforming flow-based baselines like $\pi_{0.5}$.

# 1 Introduction

The pursuit of general-purpose robotic systems capable of operating autonomously in unstructured, open-world environments represents a fundamental challenge in artificial intelligence \[45, 46, 39, 9, 10\]. This endeavor necessitates simultaneous achievement of two critical, yet often competing objectives: achieving *broad generalization* across diverse, unseen scenarios \[8, 22\] while maintaining *high-precision action execution* for reliable task completion \[4, 16, 66\]. Recent advances in Large Vision-Language Models (VLMs), pre-trained on extensive internet-scale datasets, have established a new research direction by enabling the integration of rich semantic knowledge derived from diverse multimodal data, thereby significantly enhancing generalization capabilities for downstream tasks. These advances have led to Vision-Language-Action (VLA) models that extend VLMs’ reasoning capability to directly predict robotic actions, unifying perception, reasoning, and control, establishing a principled bridge between abstract semantic reasoning and concrete low-level physical execution \[9, 8, 10, 3, 39, 41, 45, 46, 35, 22, 5, 43, 67, 26, 33, 52, 69\].

We posit that robust *embodied reasoning* is an indispensable prerequisite for achieving such generalization. This capability encompasses the synthesis of spatial awareness, temporal dynamics, and causal logic to explicitly plan, monitor, and adaptively correct physical actions. Without sufficient reasoning, learned policies are prone to falling back on superficial visual-action correlations. This leads to brittle performance under distribution shifts, novel object configurations, or unexpected environmental perturbations \[64, 3, 18\]. However, possessing strong reasoning is fundamentally insufficient in isolation. Real-world success equally demands *high-precision action execution*, which we define as the ability to generate fine-grained control signals that faithfully translate reasoning into movement. Empirical observations suggest a persistent tension in current systems where models optimized for reasoning often exhibit reduced precision, while those achieving high-fidelity execution demonstrate limited generalization \[18, 41\].

To address the lack of a systematic way to diagnose this tension, we first introduce the Embodied Reasoning Intelligence Quotient (ERIQ), which stands as the first large-scale closed-loop benchmark for embodied reasoning in robotic manipulation. ERIQ provides a solution to the evaluation bottleneck by decoupling cognitive reasoning from motor control, which enables the independent quantification of reasoning without confounding action execution errors. The benchmark comprises over 6,000 question-answer pairs across four key dimensions: Spatial Perception & Grounding, Task Planning & Monitoring, Error Detection & Recovery, and Human Intent Understanding. By incorporating reactive dimensions such as error recovery and intent anticipation, ERIQ provides a comprehensive lens into the ability of a model to reason within a dynamic, closed-loop environment. Our empirical analysis on ERIQ reveals a strong positive correlation between VLM reasoning capabilities and end-to-end VLA performance, providing evidence that reasoning capacity is a primary driver of generalization.

The empirical insights gained from ERIQ validate that embodied reasoning is the primary driver of generalization, yet they also highlight a critical implementation gap: current architectures struggle to translate this reasoning into high-precision physical movement. Achieving such precision requires bridging discrete semantic representations from language-centric reasoning tokens with the continuous control signals necessary for physical execution. One common class of methods discretizes robotic actions to enable co-training with language tokens. However, this approach faces a steep precision-efficiency trade-off. Simple uniform binning necessitates an excessive number of tokens to achieve fine-grained control, which consumes valuable context space \[46, 39\]. Learned quantization, such as VQ-VAE, offers compact codes but lacks the high-precision control required for dexterity, often failing to reproduce exact continuous signals \[58, 55\]. Furthermore, rule-based adaptive schemes like FAST rely on variable-length encodings, where the non-deterministic structure frequently leads to decoding failures \[41, 54\]. Alternative hybrid architectures, such as $\pi_0$, append continuous prediction heads to discrete model backbones \[9\]. However, joint training with conflicting objectives often degrades performance \[18\]. The competition between discrete cross-entropy for semantic tokens and continuous regression for actions creates a training misalignment that can undermine the model’s reasoning capabilities \[18\].

To bridge the gap between reasoning and execution, we present the Flow-matching Action Tokenizer (FACT), a discrete action tokenizer that leverages flow-matching to reconstruct high-fidelity continuous trajectories from compact token sequences. FACT transforms motor control into a discrete sequence modeling while preserving continuous-space precision. This enables the GenieReasoner(illustrated in Figure 1) to co-optimize reasoning and action within a unified gradient space. This alignment directly projects the VLM’s reasoning capabilities into precise actions, avoiding the generalization penalty of continuous heads while surpassing the fidelity limits of existing discrete tokenizers. Empirical evaluation demonstrates that GenieReasoner achieves superior performance over both continuous-action baselines (e.g., $\pi_{0.5}$ \[8\]) and discrete-action baselines (e.g., $\pi_0$-FAST \[41\]), effectively balancing embodied reasoning and action precision across diverse benchmarks and real-world robotic deployments.

Our key contributions are twofold. First, we introduce ERIQ, the first large-scale closed-loop benchmark that provides empirical evidence that robust reasoning is essential for open-world generalization. Second, we present FACT, a flow-matching action tokenizer that bridges discrete semantic representations with continuous control. The resulting GenieReasoner achieves state-of-the-art performance through unified co-optimization of embodied reasoning and precise action execution within a single gradient space.

# 2 Related Works

GenieReasoner bridges the gap between abstract semantic reasoning and high-precision physical control. We contextualize our approach by surveying the literature across two primary dimensions: embodied reasoning frameworks and the evolution of VLA architectures.

## 2.1 Embodied Reasoning and Benchmarks

As robotic systems scale beyond primitive execution, research has focused on the intersection of high-level reasoning and low-level control, necessitating robust embodied reasoning capabilities and benchmarks.

#### Hierarchical Planning

Early research in hierarchical planning utilized pre-trained or fine-tuned Large Language Models (LLMs) to decompose complex goals into high-level sub-tasks, which were then executed by specialized low-level policies \[48, 25, 17, 24, 47, 30, 65, 38, 50, 23\]. Subsequent efforts have focused on developing more structured reasoning systems. Efforts like Gemini Robotics \[22\] and RoboBrain \[44\] augment planning via auxiliary affordances or specialized fine-tuning. However, separating high-level reasoning from low-level control often causes misalignment, where physical execution diverges from reasoning instructions.

#### Reasoning Integration and Co-training

To bridge the gap between abstract planning and physical execution, recent frameworks integrate reasoning directly into the policy’s inference pipeline, either through explicit intermediate traces or implicit large-scale co-training \[8, 64, 3, 5, 42, 20\]. Embodied Chain-of-Thought (ECoT) \[64\] trains VLAs to generate explicit multi-step reasoning outputs before predicting actions. $\pi_{0.5}$ \[8\] employs a two-stage strategy that pre-trains on diverse multimodal data to acquire broad semantic priors before fine-tuning a continuous control expert. Recent works further explore reasoning and generalization through $\pi_{0}$-style co-training or purely autoregressive approaches \[3, 5, 42, 62\].

#### Embodied Reasoning Benchmarks

To measure embodied reasoning capabilities, the community has developed benchmarks spanning various levels of embodied understanding \[49, 11, 28, 14, 61, 53\]. Some benchmarks have focused on isolated embodied reasoning facets, such as egocentric perception \[37, 14\], long-horizon planning \[49, 11\], or affordance-aware placement \[63, 68\]. Recent works have moved toward comprehensive and systemic evaluation frameworks for embodied reasoning \[22, 44, 42\]. For instance, ERQA\[22\] pioneered the integration of capabilities essential for physical world interaction, including spatial awareness, trajectory reasoning, and task-level awareness.

![](images/7a2ad65fcc4d38f5ec3bedb758245b67a5c84c6e6f4f59126ab63f78e234cfa4.webp)

Figure 2: Illustration of the ERIQ benchmark. Example samples from the four major categories of embodied reasoning.

## 2.2 Vision-Language-Action Models

Current VLA architectures predominantly fall into two categories based on their action representation strategies.

#### Discrete Quantization and Autoregressive Tokenization

A prominent class of VLAs transforms continuous robotic actions into discrete tokens, allowing the model to treat action prediction as a next-token prediction task similar to natural language \[46, 39, 64, 58, 31, 33, 57, 21\]. While this approach benefits from the mature optimization landscape of Transformer-based VLMs, its maximum potential is inherently constrained by the action tokenizer. Concretely, simple uniform binning requires an excessively large vocabulary to achieve the resolution necessary for fine motor control \[39\], whereas learned quantization methods suffer from imprecise execution \[58\]. Recent attempts like FAST \[41\] utilize byte-pair encoding (BPE) to achieve compact action compression, which introduces variable-length sequence structures that destabilize autoregressive decoding \[54\].

#### Continuous Control via Generative Action Heads

To achieve the high-fidelity control required for dexterous tasks, several recent works have integrated continuous action representations using diffusion or flow-matching objectives \[4, 9, 10, 7, 8, 52, 51, 42, 62, 33, 12\]. While these generative heads offer superior precision, they often face significant optimization conflicts when paired with discrete VLM backbones. Specifically, high-frequency gradients from the action-denoising objective can interfere with and degrade the VLM’s pre-trained semantic reasoning capabilities. Current literature addresses this through complex architectural safeguards: Driess et al. \[18\] propose “Knowledge Insulation” to block gradient flow into the backbone, while ChatVLA \[5\] utilizes “Phased Alignment” to incrementally synchronize multimodal modalities.

# 3 Embodied Reasoning Intelligence Quotient Benchmark

While broad generalization in robotics demands robust embodied reasoning, current evaluation methodologies suffer from a fundamental credit assignment problem. When a robotic system fails a task, it is often unclear whether the failure stemmed from a high-level cognitive misunderstanding or a low-level motor execution error. This ambiguity obscures the specific bottlenecks limiting model performance and hinders the systematic development of more capable systems. To resolve this, we introduce the Embodied Reasoning Intelligence Quotient (ERIQ) benchmark (Figure 2), a diagnostic framework designed to isolate cognitive proficiency from physical dexterity. ERIQ comprises 6,052 Visual Question Answering (VQA) pairs specifically curated to quantify embodied comprehension independently of control policies. By evaluating a model’s ability to process and reason about physical scenes without the confounding variables of continuous action execution, ERIQ provides a transparent metric for a model’s cognitive readiness. The benchmark is organized into four core domains that encompass 15 fine-grained sub-tasks:

#### Spatial Perception and Grounding

A prerequisite for deliberate robotic action is the ability to perceive and interpret the environment. This domain tests global and relational understanding through tasks such as *Scene Understanding* and *Relative Position Grounding*. These tasks assess an agent’s ability to resolve object referents from complex instructions (e.g., “the bowl to the left of the cutting board”) and to solve the symbol grounding problem in cluttered scenes.

#### Task Planning and Execution Monitoring

Intelligent agents must reason over causal structures to achieve complex goals. This domain includes *Sub-task Planning* and *Trajectory Analysis*, evaluating whether the agent can decompose high-level instructions into coherent action sequences and recognize task completion through visual state transitions.

#### Error Detection and Recovery

Robust operation requires diagnosing and recovering from failures. We establish a hierarchy—*Mistake Existence*, *Classification*, and *Recovery*, which measure the agent’s ability to recognize errors, attribute causes, and propose corrective actions without requiring physical execution.

#### Human Intent Understanding

Robots in human-centric environments must proactively anticipate needs rather than passively waiting for commands. We assess this by asking the agent to infer underlying goals and propose appropriate cooperative actions, treating social intelligence as a core reasoning challenge.

ERIQ comprises 6,052 VQA pairs derived entirely from authentic, first-person robotic trials across 100+ distinct task scenarios. More details are provided in Appendix A.1.1. Unlike existing benchmarks that offer fragmented support, ERIQ provides full coverage across four critical reasoning dimensions. Specifically, it addresses the "credit assignment problem" in robotics by incorporating *Error Detection & Recovery* and *Human Intent Understanding* to evaluate closed-loop cognitive proficiency independently of motor errors. Detailed comparisons with other benchmarks are available in Appendix A.1.2. As demonstrated in Section 5, our analysis reveals a strong positive correlation between ERIQ scores and end-to-end manipulation success, confirming that a robust embodied reasoning backbone is a primary driver of generalization in unstructured environments.

![](images/39818e12f582accdef238c86d932c0fb0c6600332a038c6997a120de0cb9e518.webp)

Figure 3: The GenieReasoner system architecture. (a) Training: Our unified pipeline jointly optimizes the VLM backbone for multimodal reasoning and robotic control by tokenizing continuous actions into a discrete latent space. This process encompasses the second and third stages of the training recipe (Section 5.1), where General VQA data is incorporated during the second stage to preserve foundational vision-language knowledge. (b) Inference: Discrete action codes generated by the VLM backbone are decoded into continuous control signals via the FACT decoder, ensuring high-precision manipulation that is semantically grounded in the task instructions.

# 4 GenieReasoner: Unified Discrete Low-level Policy Framework

## 4.1 Preliminaries

We formulate the generalist robotic manipulation task as a learning problem for a policy $\pi_\theta$, parameterized by $\theta$. The system receives a multimodal observation stream and operates within a continuous action space $\mathcal{A} \subset \mathbb{R}^{S}$ (e.g., end-effector pose and gripper state). At each time step $\tau$, the observation $\mathbf{o}_{\tau}$ comprises $T_{obs}$ images $\mathbf{I}_{\tau} \in \mathbb{R}^{T_{obs} \times h \times w \times 3}$ and a natural language instruction $l$.

Following the Vision-Language-Action (VLA) route, we cast policy learning as a multimodal action generation task. Specifically, the objective is to maximize the log-likelihood of predicting future action chunks $\mathbf{a}_{\tau:\tau+H} \in \mathbb{R}^{H \times S}$ conditioned on the current observation and instruction, where $H$ denotes the prediction horizon. The optimization objective over a demonstration dataset $\mathcal{D}$ is formulated as: $$\begin{equation}
    \theta^* = \operatorname*{argmax}_{\theta} \mathbb{E}_{\zeta \sim \mathcal{D}} \left[ \sum_{\tau=1}^{|\zeta|} \log p_\theta(\mathbf{a}_{\tau:\tau+H} \mid \mathbf{I}_{\tau}, l) \right],
\end{equation}$$ where $|\zeta|$ denotes the episode length. The model $\pi_\theta$ serves as a unified conditional probability estimator mapping high-dimensional inputs to low-level control.

## 4.2 System Architecture

To effectively ground the semantic reasoning of VLMs into high-precision robotic control, we must reconcile the conflict between the model’s discrete autoregressive backbone and the continuous nature of motor execution. Existing discretization strategies face distinct limitations: uniform binning necessitates an excessive number of tokens to match the resolution required for manipulation \[39, 46\]; learned quantization (e.g., VQ-VAE) achieves compactness but often lacks high-precision control \[58\]; and rule-based adaptive methods (e.g., FAST \[41\]) introduce decoding instability due to their non-deterministic sequence lengths \[54\].

To address these issues, we introduce FACT (Flow-matching Action Tokenizer). Our key insight is to combine VQ-VAE-style discretization with a flow-matching decoding head \[32\]. By shifting the burden of fine-grained motion generation from the discrete latent resolution to a generative decoding process, FACT enables the VLM to plan in a compact, stable discrete space while recovering high-fidelity, continuous trajectories via Ordinary Differential Equation integration.

Based on FACT, we propose the GenieReasoner system, which is illustrated in Figure 3. The system operates in two phases:(1) Training (Figure 3a): We employ a unified pipeline that jointly trains the VLM on multimodal reasoning and robotic control. By tokenizing continuous action sequences into a sequence of discrete action tokens, the VLM backbone learns to map multimodal observations and high-level instructions to compact action tokens. (2) Inference (Figure 3b): During deployment, the discrete action codes generated by the VLM backbone are mapped back to continuous control signals via the FACT decoder. By solving the probability flow ODE, the decoder ensures high-precision manipulation that is semantically grounded in the task instruction. This integrated framework allows GenieReasoner to leverage the reasoning prowess of VLMs while maintaining the dexterity and precision required for robotic tasks.

## 4.3 FACT: **F**low-matching **Ac**tion **T**okenizer

![](images/349a8adda3e53cd344958cabe636e5a3370ec1a90f2db1b4dc2b915a4da7a080.webp)

Figure 4: The FACT Action Tokenizer. We discretize continuous robot actions into compact tokens via a VQ-encoder, enabling autoregressive modeling by the VLM. To preserve control precision, the decoder utilizes flow matching to reconstruct smooth, continuous trajectories from the quantized tokens and Gaussian noise z.

The FACT architecture comprises a VQ-encoder $\mathcal{E}_\theta$ and a flow-matching decoder $\mathcal{D}_\theta$. For the backbone of both components, we employ the Multimodal Diffusion Transformer (MM-DiT) architecture \[40\], configured to process sequences with a patch size of one.

#### Encoder and Quantization

The tokenization process begins with the action chunk input $\mathbf{a}_{\tau:\tau+H} \in \mathbb{R}^{H \times S}$. The encoder $\mathcal{E}_\theta$ maps this input to a continuous latent representation $e \in \mathbb{R}^{L \times D}$, performing both temporal ($L \leq H$) and spatial ($D \leq S$) compression. As shown in Figure 4, we use zero-initialized queries $e_{ini}$ to interact with action features $e = \mathcal{E}_\theta(\mathbf{a}_{\tau:\tau+H}, e_{ini})$. To obtain a discrete representation, we employ a bitwise quantizer following the lookup-free quantization method \[36\]. The continuous embedding $e$ is mapped to a discrete code $c \in \{-1, +1\}^{L \times D}$ based on the sign of its elements $c = \mathcal{Q}(e) = \operatorname{sign}(e)$.

#### Flow-Matching Decoder

We train the decoder network $\mathcal{D}_\theta$ using the Rectified Flow objective \[32\]. The goal is to learn the velocity field along a straight-line trajectory that transports samples from a standard Gaussian distribution to the data distribution. This trajectory is defined by the linear interpolation: $$\begin{equation}
    a^{(t)} = (1-t)z + t a, \quad t \in [0, 1],
\end{equation}$$ where $z \sim \mathcal{N}(0, I)$ is the noise sample and $a$ is the target action chunk. The target constant velocity along this path is simply $v^{(t)} = \frac{d}{dt}a^{(t)} = a - z$. The decoder is trained to predict this velocity $v^{(t)}$ given the noisy state $a^{(t)}$, the flow time step $t$, and the condition discrete code$c$: $$\begin{equation}
    v^{(t)} = \mathcal{D}_\theta(a^{(t)}, c, t).
\end{equation}$$ Architecturally, $t$ is injected into the MM-DiT blocks via AdaLN modulation, allowing the model to adapt its predictions across the integration trajectory.

#### Training Loss

The training objective combines quantization regularization with the flow-matching loss. Following \[36\], we apply entropy and commitment losses to the quantization process. The entropy loss maximizes codebook usage over the empirical distribution of codes within a batch, denoted as $\bar{p}(c)$: $$\begin{equation}
\mathcal{L}_{\text{entropy}} = \mathbb{E}_{a \sim \mathcal{D}}\left[H\bigl(\bar{p}(c \mid a)\bigr)\right] - H\left(\bar{p}(c)\right).
\end{equation}$$

The commitment loss ensures the continuous embedding stays close to its quantized value: $$\begin{equation}
\mathcal{L}_{\text{commit}} = \mathbb{E}_{a \sim \mathcal{D}} \bigg[ \big\|e - \bar{p}(c) \big\|_2^2 \bigg].
\end{equation}$$ The flow-matching loss for the decoder network $\mathcal{D}_\theta$ is formulated as a simple mean-squared error objective: $$\begin{equation}
\mathcal{L}_{\text{flow}} = \mathbb{E}_{a, z, t \sim \mathcal{U}[0,1]}\left[ \left\| (a - z) - \mathcal{D}_\theta(a^{(t)}, c, t) \right\|_2^2 \right].
\end{equation}$$

#### Inference and Integration

At inference time, the VLA policy $\pi_\theta$ autoregressively predicts the sequence of discrete action codes $\hat{c}$. These codes are passed to the pre-trained decoder $\mathcal{D}_\theta$ to generate the continuous action trajectory. Specifically, starting from Gaussian noise $\hat{a}^{(t=0)} \sim \mathcal{N}(0, I)$, we numerically integrate the velocity predicted by the decoder: $$\begin{equation}
    \hat{a}^{(t+\Delta t)} = \hat{a}^{(t)} + \Delta t \cdot \mathcal{D}_\theta(\hat{a}^{(t)}, \hat{c}, t).
\end{equation}$$ The reconstructed action $\hat{a}^{(t=1)}$ is subsequently executed by the robot controller. This inference procedure bridges high-level reasoning and low-level motor control: the policy generates discrete and semantically grounded action tokens, while the diffusion decoder ensures high-fidelity and physically feasible motion reconstruction.

# 5 Experiments

We empirically validate GenieReasoner by addressing four primary research objectives. First, we assess whether the ERIQ metric effectively decouples reasoning from control and serves as a reliable predictor of downstream task success. Second, we examine whether our unified approach achieves superior generalizability in real-world environments compared to leading continuous (e.g., $\pi_{0.5}$) and discrete (e.g., $\pi_0$-FAST) baselines. Third, we verify the capacity of the FACT tokenizer to reconstruct high-fidelity continuous trajectories from compact discrete representations. Finally, we analyze the influence of the training curriculum, particularly the stage of embodied data integration, on the final model performance. These inquiries are systematically addressed through benchmark evaluations, real-robot experiments, and extensive ablation studies.

## 5.1 Implementation Details

We employ a unified training framework to equip the model with both embodied reasoning capabilities and precise control. We curated a mixed-source dataset combining generic multimodal corpora (e.g., Cambrian-10M \[56\]), embodied reasoning datasets (e.g., NVIDIA Cosmos-Reason \[6\]), and large-scale robotic demonstrations. Our training pipeline consists of three stages: (1) Tokenizer Training: Learning the FACT tokenizer to compress continuous actions; (2) Pre-training: End-to-end optimization on a mixture of general VQA, embodied VQA, and tokenized action data; and (3) Post-training: Task-specific fine-tuning with co-training objectives to prevent catastrophic forgetting. Details about the training data and recipes are provided in Section A.2.

## 5.2 Main Results

max width=

| **Model** | **Spatial** | **Planning** | **Human Intent** | **Error Loop** | **Avg** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Qwen2.5-VL-3B | 62.83 | 54.00 | 82.52 | 47.21 | 58.64 |
| Qwen2.5-VL-7B | 75.18 | 61.35 | 75.66 | 57.66 | 66.69 |
| Qwen3-VL-8B | 85.56 | 69.46 | 83.19 | 65.04 | 75.53 |
| InternVL-3.5-8B | 76.25 | 60.59 | 82.08 | 58.38 | 66.72 |
| RoboBrain2.0-7B | 76.54 | 60.89 | 84.07 | 57.48 | 67.38 |
| Cosmos-Reason1-7B | 74.48 | 61.64 | 82.97 | 63.24 | 67.99 |
| Claude-Sonnet-4 | 72.56 | 59.43 | 88.05 | 55.86 | 65.66 |
| GPT-4o-mini | **87.98** | 71.22 | 84.74 | 69.37 | 77.61 |
| Gemini-2.5-pro | 86.96 | 75.29 | 89.38 | 75.86 | 80.55 |
| **Ours-3B** | 82.21 | **81.33** | **89.82** | **81.08** | **82.72** |

Table I: Performance evaluation on the ERIQ Benchmark with *Spatial Perception & Grounding* (Spatial), *Planning & Monitoring* (Planning), *Human Intent Understanding* (Human Intent), and *Error Detection & Recovery* (Error Loop). Best results are in bold.

We evaluate GenieReasoner across the two dimensions of abstract *embodied reasoning* and concrete *end-to-end real-world performance*. First, we isolate *embodied reasoning capabilities* using a model variant trained exclusively on VQA data. This approach allows us to quantify semantic understanding on the ERIQ benchmark without confounding errors from motor execution. Second, we assess *end-to-end real-world performance* by evaluating the complete GenieReasoner system trained via the unified protocol in Section 5.1.

### 5.2.1 Embodied Reasoning Capabilities

We benchmark GenieReasoner against a comprehensive suite of models, categorized into: (1) general open-source VLMs, (2) specialized open-source embodied VLMs, and (3) large-scale commercial models. As shown in Table I, our model achieves a state-of-the-art average score of 82.72% on the ERIQ benchmark, significantly outperforming its base model (58.64%) and surpassing larger commercial models like Gemini-2.5-pro (80.55%). Crucially, GenieReasoner demonstrates balanced proficiency across all four reasoning dimensions, with a particularly dramatic improvement in *Error Detection & Recovery* (81.08% vs. 47.21% for the base model). These capabilities underscore our model’s capacity for complex real-world task execution. For a granular performance breakdown across the 15 specific sub-tasks, along with results on open-source spatial benchmarks and qualitative assessments, please refer to Appendix A.3.

![](images/beebb99165b974aac706f03ddbc8591c01541ea3d227b8da0e1d4edc5580a90f.webp)

Figure 5: Real-robot language following evaluation which measures the robot’s ability to correctly interpret instructions and approach the target object’s vicinity.

![](images/18c9b538860362607f36bfba40a531c6a1a5caf47b3eece9f09f81ba5d3c294a.webp)

Figure 6: Real-robot success rates which measure the full completion of the task, specifically whether the robot successfully *grasps and manipulates* the target object.

| **Exp#** | **Pre-train** | **ERIQ** $\uparrow$ | **Post-train** | **Language Following** $\uparrow$ | **Success Rate** $\uparrow$ |  |  |  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (lr)6-7 (lr)8-10 (lr)11-13 | Gen. VQA | Emb. VQA | Action |  | Emb. VQA | Action | Target | Spatial | Color | Target | Spatial | Color |
| \#0 |  |  |  | 58.64 |  |  | 0.24 | 0.05 | 0.17 | 0.05 | 0.00 | 0.06 |
| \#1 |  |  |  | **82.72** |  |  | 0.28 | 0.15 | 0.25 | 0.04 | 0.00 | 0.03 |
| \#2 |  |  |  | 0.00 |  |  | 0.57 | 0.45 | 0.52 | 0.12 | 0.20 | 0.07 |
| \#3 |  |  |  | 80.39 |  |  | 0.78 | **0.68** | 0.73 | 0.18 | 0.05 | 0.14 |
| \#4 |  |  |  | 80.39 |  |  | **0.79** | 0.54 | **0.91** | **0.25** | **0.35** | **0.22** |

### 5.2.2 End-to-End Real World Performance

We validated GenieReasoner on the AgiBot G1 platform against state-of-the-art continuous action baselines ($\pi_0$, $\pi_{0.5}$, GR00T) and the discrete action baseline $\pi_0$-FAST. To ensure a rigorous assessment, our evaluation protocol encompasses five settings of increasing complexity. These range from basic *Seen Object* and *Color Variation* tasks to challenging *Unseen Object* and *Spatial/Pose Variation* scenarios involving novel items and extreme orientations. Additionally, we included a *Semantic Understanding* setting that requires the model to map abstract instructions, such as “pick up something to clean the table,” to specific physical targets. The quantitative results for these experiments are detailed in Figure 5 and Figure 6.

Our analysis reveals a critical dichotomy in traditional action representations. The discrete action baseline, $\pi_0$-FAST, achieves superior instruction adherence and high Language Following Scores (Figure 5) by effectively leveraging VLM semantic reasoning to identify targets. However, this semantic proficiency does not guarantee task completion. As illustrated in Figure 6, the success rate for discrete models suffers significantly from quantization artifacts. Such models struggle to represent the continuous precision required for millimeter-level grasping, which leads to frequent alignment failures during physical contact. In contrast, continuous action baselines like $\pi_{0.5}$ and GR00T exhibit robust motor control once a target is correctly identified but remain highly prone to semantic errors. In complex scenarios involving unseen objects or color shifts, these models frequently approach the wrong target because their action heads lack direct access to the rich reasoning representations of the VLM. This limitation results in a weak connection between perception and control. GenieReasoner resolves this tension by aligning the action space with the VLM’s discrete reasoning while utilizing a flow-matching decoder for high-fidelity reconstruction. This unified design matches the manipulation success rates of continuous policies while maintaining or surpassing the instruction following accuracy of discrete architectures. For qualitative visualizations of more real-world deployments with different embodiedments, please refer to the Appendix A.4.

## 5.3 Ablation Study

To systematically validate the contributions of core design components, we conduct ablation studies targeting the action tokenizer and the training recipes. Specifically, we aim to isolate the impact of the FACT tokenizer on reconstruction fidelity and to quantify the necessity of aligning embodied reasoning data with action supervision. To facilitate rigorous variable isolation and assess generalization within a reproducible framework, we conduct our training recipe ablations using the high-fidelity `GenieSim` environment \[1\]. This approach allows for a systematic evaluation of data composition strategies while mitigating the confounding noise inherent in real-world robotic deployments.

### 5.3.1 Ablation on FACT Tokenizer

We evaluate FACT’s reconstruction fidelity against the FAST+ baseline across varying code lengths (Figure. 7). While the error of FAST+ spikes precipitously as token counts decrease, FACT maintains superior stability, achieving an order-of-magnitude lower error in compact sequences. This resilience confirms that FACT provides a more expressive mapping than BPE-based compression. To isolate the impact of our training objective, we compare FACT against a VQVAE-based tokenizer (using standard MSE loss, same as VQ-VLA \[58\]) with an identical architecture. FACT ($2^{12}$) outperforms this MSE-based variant, validating that FACT is more effective for capturing intricate action trajectories.

![](images/1962cb17cfbc2a1ed5cb46885de5eb0f0d957fd318288f83fa6ee3a0eeb31d3b.webp)

Figure 7: Comparison of Reconstruction Mean Squared Error. Values in parentheses (e.g., <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mn>2</mn><mn>12</mn></msup><annotation encoding="application/x-tex">2^{12}</annotation></semantics></math>) indicate the vocabulary size used for each configuration.

### 5.3.2 Ablation of different training recipes

We evaluate the training recipe on a similar Open-Set Pick task, mirroring the real-world experiment in Section 5.2.2 with *Target*, *Color*, and *Spatial* instructions. Similarly, to isolate the source of improvements, we decouple performance into *Language Following* and *Task Success*, post-training all variants on 1,200 real-world episodes.

#### Embodied VQA as a Foundation

Comparing the baseline (Exp \#0) with Embodied VQA pre-training (Exp \#1) reveals that VQA data is a prerequisite for grounding. While both models yield negligible success rates ($<5\%$) due to the lack of action alignment, Exp \#1 achieves a dramatically higher ERIQ score (82.72 vs. 58.64). This indicates that while Embodied VQA data is insufficient for motor execution in isolation, it establishes the necessary spatial and semantic foundation required for instruction adherence.

#### Action Alignment and the ERIQ Advantage

Introducing Action Alignment (Exp \#2, \#3) bridges the gap to physical execution, triggering a performance leap (e.g., 20% success on spatial tasks). Crucially, these results validate ERIQ as a diagnostic tool: the high reasoning score in Exp \#1 accurately foreshadowed the superior end-to-end performance realized in the fully trained Exp \#4. This confirms that ERIQ serves as a reliable and efficient predictor of downstream success, enabling the evaluation of reasoning capabilities without the high computational overhead of full action training.

#### Optimal Synthesis and Post-training

Finally, Exp \#4 achieves the highest overall performance, surpassing Exp \#3 in both success rates and instruction following. The decisive factor is the inclusion of Embodied VQA data during post-training. Unlike the “Action Only” approach in Exp \#3, this joint optimization prevents the catastrophic forgetting of reasoning capabilities, ensuring that high-level semantic understanding is preserved to effectively guide precise physical execution.

# 6 Conclusion

In this work, we demonstrated the necessity of evaluating VLMs independently from action policies and introduced the ERIQ, a large-scale benchmark designed to systematically diagnose embodied reasoning capabilities across four critical dimensions. To bridge the gap between semantic reasoning and execution, we proposed GenieReasoner, a unified VLA architecture powered by FACT. By converting continuous control into a high-fidelity discrete representation, this design resolves the reasoning-precision trade-off, enabling the consistent co-optimization of high-level planning and low-level action within a single autoregressive framework.

## References

[1] GenieSim Team. Geniesim, 2025.

[2] Zhili Cheng, Yuge Tu, Ran Li, Shiqi Dai, Jinyi Hu, Shengding Hu, Jiahao Li, Yang Shi, Tianyu Yu, Weize Chen, Lei Shi, and Maosong Sun. Embodiedeval: Evaluate multimodal llms as embodied agents, 2025.

[3] Fanqi Lin, Ruiqian Nai, Yingdong Hu, Jiacheng You, Junming Zhao, and Yang Gao. . , 2025.

[4] Dibya Ghosh, Homer Rich Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, Jianlan Luo, et al. Octo: An open-source generalist robot policy. In *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[5] Zhongyi Zhou, Yichen Zhu, Minjie Zhu, Junjie Wen, Ning Liu, Zhiyuan Xu, Weibin Meng, Ran Cheng, Yaxin Peng, Chaomin Shen, et al. . , 2025.

[6] Alisson Azzolini, Junjie Bai, Hannah Brandon, Jiaxin Cao, Prithvijit Chattopadhyay, Huayu Chen, Jinju Chu, Yin Cui, Jenna Diamond, Yifan Ding, et al. Cosmos-reason1: From physical common sense to embodied reasoning. , 2025.

[7] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. Gr00t n1: An open foundation model for generalist humanoid robots. , 2025.

[8] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. $\pi_{0.5}$: a vision-language-action model with open-world generalization. , 2025.

[9] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, and Mohith. . In *Proceedings of Robotics: Science and Systems*, Los Angeles, CA, USA, June 2025.

[10] Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xuan Hu, Xu Huang, et al. Agibot world colosseo: A large-scale manipulation platform for scalable and intelligent embodied systems. , 2025.

[11] Yi Chen, Yuying Ge, Yixiao Ge, Mingyu Ding, Bohao Li, Rui Wang, Ruifeng Xu, Ying Shan, and Xihui Liu. Egoplan-bench: Benchmarking multimodal large language models for human-level planning. , 2023.

[12] Yuhui Chen, Shuai Tian, Shugao Liu, et al. Internvla-m1: A spatially guided vision-language-action framework for generalist robot policy. , 2025.

[13] Kaiyuan Chen, Shuangyu Xie, Zehan Ma, Pannag R Sanketi, and Ken Goldberg. Robo2vlm: Visual question answering from large-scale in-the-wild robot manipulation datasets. , 2025.

[14] Sijie Cheng, Zhicheng Guo, Jingwen Wu, Kechen Fang, Peng Li, Huaping Liu, and Yang Liu. Egothink: Evaluating first-person perspective thinking capability of vision-language models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14291–14302, 2024.

[15] Sijie Cheng, Kechen Fang, Yangyang Yu, Sicheng Zhou, Bohao Li, Ye Tian, Tingguang Li, Lei Han, and Yang Liu. Videgothink: Assessing egocentric video understanding capabilities for embodied ai. , 2024.

[16] Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. , 44(10-11):1684–1704, 2025.

[17] Danny Driess, Fei Xia, Mehdi SM Sajjadi, Corey Lynch, Aakanksha Chowdhery, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, Wenlong Huang, et al. Palm-e: An embodied multimodal language model. .

[18] Danny Driess, Jost Tobias Springenberg, Brian Ichter, Lili Yu, Adrian Li-Bell, Karl Pertsch, Allen Z Ren, Homer Walke, Quan Vuong, Lucy Xiaoyang Shi, et al. Knowledge insulating vision-language-action models: Train fast, run fast, generalize better. , 2025.

[19] Mengfei Du, Binhao Wu, Zejun Li, Xuan-Jing Huang, and Zhongyu Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. In *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)*, pages 346–355, 2024.

[20] William Chen, Suneel Belkhale, Suvir Mirchandani, Oier Mees, Danny Driess, Karl Pertsch, and Sergey Levine. Training strategies for efficient embodied reasoning. , 2025.

[21] Yang Liu, Shiyuan Zhang, Zilong Dong, Binbin Ye, Tao Yuan, Xin Yu, Lanqing Yin, Cewu Lu, Jianping Shi, Li-Jia-Tian Yu, Liang Zheng, and Tao Jiang. Faster: Toward efficient autoregressive vision language action modeling via neural action tokenization. , 2025.

[22] Gemini Robotics Team, Saminda Abeyruwan, Joshua Ainslie, Jean-Baptiste Alayrac, Montserrat Gonzalez Arenas, Travis Armstrong, Ashwin Balakrishna, Robert Baruch, Maria Bauza, Michiel Blokzijl, et al. Gemini robotics: Bringing ai into the physical world. , 2025.

[23] Lucy Xiaoyang Shi, Brian Ichter, Michael Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. Hi robot: Open-ended instruction following with hierarchical vision-language-action models. , 2025.

[24] Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. Inner monologue: Embodied reasoning through planning with language models. , 2022.

[25] Wenlong Huang, Pieter Abbeel, Deepak Pathak, and Igor Mordatch. Language models as zero-shot planners: Extracting actionable knowledge for embodied agents. In *International conference on machine learning*, pages 9118–9147. PMLR, 2022.

[26] Moo Jin Kim, Chelsea Finn, and Percy Liang. . In *Proceedings of Robotics: Science and Systems*, Los Angeles, CA, USA, June 2025.

[27] Bo Li, Yuanhan Zhang, Dong Guo, Renrui Zhang, Feng Li, Hao Zhang, Kaichen Zhang, Peiyuan Zhang, Yanwei Li, Ziwei Liu, et al. Llava-onevision: Easy visual task transfer. , 2024.

[28] Jinming Li, Yichen Zhu, Zhiyuan Xu, Jindong Gu, Minjie Zhu, Xin Liu, Ning Liu, Yaxin Peng, Feifei Feng, and Jian Tang. Mmro: Are multimodal llms eligible as the brain for in-home robotics? , 2024.

[29] Long Lian, Yifan Ding, Yunhao Ge, Sifei Liu, Hanzi Mao, Boyi Li, Marco Pavone, Ming-Yu Liu, Trevor Darrell, Adam Yala, et al. Describe anything: Detailed localized image and video captioning. , 2025.

[30] Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as policies: Language model programs for embodied control. , 2022.

[31] Zhixuan Liang, Yizhuo Li, Tianshuo Yang, Chengyue Wu, Sitong Mao, Liuao Pei, Xiaokang Yang, Jiangmiao Pang, Yao Mu, and Ping Luo. Discrete diffusion vla: Bringing discrete diffusion to action decoding in vision-language-action policies. , 2025.

[32] Xingchao Liu, Chengyue Gong, and Qiang Liu. Flow straight and fast: Learning to generate and transfer data with rectified flow. , 2022.

[33] Jiaming Liu, Hao Chen, Pengju An, Zhuoyang Liu, Renrui Zhang, Chenyang Gu, Xiaoqi Li, Ziyu Guo, Sixiang Chen, Mengzhen Liu, et al. Hybridvla: Collaborative diffusion and autoregression in a unified vision-language-action model. , 2025.

[34] Yulin Luo, Chun-Kai Fan, Menghang Dong, Jiayu Shi, Mengdi Zhao, Bo-Wen Zhang, Cheng Chi, Jiaming Liu, Gaole Dai, Rongyu Zhang, et al. Robobench: A comprehensive evaluation benchmark for multimodal large language models as embodied brain. , 2025.

[35] Qi Lv, Weijie Kong, Hao Li, Jia Zeng, Zherui Qiu, Delin Qu, Haoming Song, Qizhi Chen, Xiang Deng, and Jiangmiao Pang. F1: A vision-language-action model bridging understanding and generation to actions. , 2025.

[36] Lijun Yu, José Lezama, Nitesh B Gundavarapu, Luca Versari, Kihyuk Sohn, David Minnen, Yong Cheng, Vighnesh Birodkar, Agrim Gupta, Xiuye Gu, et al. Language model beats diffusion–tokenizer is key to visual generation. , 2023.

[37] Arjun Majumdar, Anurag Ajay, Xiaohan Zhang, Pranav Putta, Sriram Yenamandra, Mikael Henaff, Sneha Silwal, Paul Mcvay, Oleksandr Maksymets, Sergio Arnaud, et al. Openeqa: Embodied question answering in the era of foundation models. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 16488–16498, 2024.

[38] Oier Mees, Jessica Borja-Diaz, and Wolfram Burgard. Grounding language with visual affordances over unstructured data. , 2022.

[39] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. , 2024.

[40] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 4195–4205, 2023.

[41] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. . In *Proceedings of Robotics: Science and Systems*, Los Angeles, CA, USA, June 2025.

[42] Delin Qu, Haoming Song, Qizhi Chen, Zhaoqing Chen, Xianqiang Gao, Xinyi Ye, Qi Lv, Modi Shi, Guanghui Ren, Cheng Ruan, et al. Eo-1: Interleaved vision-text-action pretraining for general robot control. , 2025.

[43] Delin Qu, Haoming Song, Qizhi Chen, Yuanqi Yao, Xinyi Ye, Jiayuan Gu, Zhigang Wang, Yan Ding, Bin Zhao, Dong Wang, and Xuelong Li. . In *Proceedings of Robotics: Science and Systems*, Los Angeles, CA, USA, June 2025.

[44] Yuheng Ji, Huajie Tan, Jiayu Shi, Xiaoshuai Hao, Yuan Zhang, Hengyuan Zhang, Pengwei Wang, Mengdi Zhao, Yao Mu, Pengju An, et al. Robobrain: A unified brain model for robotic manipulation from abstract to concrete. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 1724–1734, 2025.

[45] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. Rt-1: Robotics transformer for real-world control at scale. , 2022.

[46] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, et al. Rt-2: Vision-language-action models transfer web knowledge to robotic control. In *Conference on Robot Learning*, pages 2165–2183. PMLR, 2023.

[47] Suneel Belkhale, Tianli Ding, Ted Xiao, Pierre Sermanet, Quon Vuong, Jonathan Tompson, Yevgen Chebotar, Debidatta Dwibedi, and Dorsa Sadigh. : Action hierarchies using language. In *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[48] Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, et al. Do as i can, not as i say: Grounding language in robotic affordances. , 2022.

[49] Pierre Sermanet, Tianli Ding, Jeffrey Zhao, Fei Xia, Debidatta Dwibedi, Keerthana Gopalakrishnan, Christine Chan, Gabriel Dulac-Arnold, Sharath Maddineni, Nikhil J Joshi, et al. Robovqa: Multimodal long-horizon reasoning for robotics. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 645–652. IEEE, 2024.

[50] Pratyusha Sharma, Antonio Torralba, and Jacob Andreas. Skill induction and planning with latent language. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 1713–1726, 2022.

[51] Hao Shi, Bin Xie, Yingfei Liu, Lin Sun, Fengrong Liu, Tiancai Wang, Erjin Zhou, Haoqiang Fan, Xiangyu Zhang, and Gao Huang. Memoryvla: Perceptual-cognitive memory in vision-language-action models for robotic manipulation. , 2025.

[52] Mustafa Shukor, Dana Aubakirova, Francesco Capuano, Pepijn Kooijmans, Steven Palma, Adil Zouitine, Michel Aractingi, Caroline Pascal, Martino Russi, Andres Marafioti, et al. Smolvla: A vision-language-action model for affordable and efficient robotics. , 2025.

[53] Chan Hee Song, Valts Blukis, Jonathan Tremblay, Stephen Tyree, Yu Su, and Stan Birchfield. Robospatial: Teaching spatial understanding to 2d and 3d vision-language models for robotics. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 15768–15780, 2025.

[54] Xu Luo, Xiaoran Yin, Hao Wu, Lianli Gao, and Jingkuan Song. Stable-fast: Stabilizing inference of autoregressive vision-language-action models.

[55] Andrew Szot, Bogdan Mazoure, Harsh Agrawal, R Devon Hjelm, Zsolt Kira, and Alexander Toshev. Grounding multimodal large language models in actions. , 37:20198–20224, 2024.

[56] Peter Tong, Ellis Brown, Penghao Wu, Sanghyun Woo, Adithya Jairam Vedagiri IYER, Sai Charitha Akula, Shusheng Yang, Jihan Yang, Manoj Middepogu, Ziteng Wang, et al. Cambrian-1: A fully open, vision-centric exploration of multimodal llms. , 37:87310–87356, 2024.

[57] Ankit Goyal, Hugo Hadfield, Xuning Yang, Valts Blukis, and Fabio Ramos. Vla-0: Building state-of-the-art vlas with zero modification. , 2025.

[58] Yating Wang, Haoyi Zhu, Mingyu Liu, Jiange Yang, Hao-Shu Fang, and Tong He. Vq-vla: Improving vision-language-action models via scaling vector-quantized action tokenizers. , 2025.

[59] Weihan Wang, Qingsong Lv, Wenmeng Yu, Wenyi Hong, Ji Qi, Yan Wang, Junhui Ji, Zhuoyi Yang, Lei Zhao, Song XiXuan, et al. Cogvlm: Visual expert for pretrained language models. , 37:121475–121499, 2024.

[60] Le Xue, Manli Shu, Anas Awadalla, Jun Wang, An Yan, Senthil Purushwalkam, Honglu Zhou, Viraj Prabhu, Yutong Dai, Michael S Ryoo, et al. xgen-mm (blip-3): A family of open large multimodal models. , 2024.

[61] Rui Yang, Hanyang Chen, Junyu Zhang, Mark Zhao, Cheng Qian, Kangrui Wang, Qineng Wang, Teja Venkat Koripella, Marziyeh Movahedi, Manling Li, et al. Embodiedbench: Comprehensive benchmarking multi-modal large language models for vision-driven embodied agents. , 2025.

[62] Shuai Yang, Hao Li, Yilun Chen, Bin Wang, Yang Tian, Tai Wang, Hanqing Wang, Feng Zhao, Yiyi Liao, and Jiangmiao Pang. Instructvla: Vision-language-action instruction tuning from understanding to manipulation. , 2025.

[63] Wentao Yuan, Jiafei Duan, Valts Blukis, Wilbert Pumacay, Ranjay Krishna, Adithyavairavan Murali, Arsalan Mousavian, and Dieter Fox. Robopoint: A vision-language model for spatial affordance prediction for robotics. , 2024.

[64] Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. , 2024.

[65] Andy Zeng, Maria Attarian, Brian Ichter, Krzysztof Choromanski, Adrian Wong, Stefan Welker, Federico Tombari, Aveek Purohit, Michael Ryoo, Vikas Sindhwani, et al. Socratic models: Composing zero-shot multimodal reasoning with language. , 2022.

[66] Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. Learning fine-grained bimanual manipulation with low-cost hardware. In Kostas E. Bekris, Kris Hauser, Sylvia L. Herbert, and Jingjin Yu, editors, *Proceedings of Robotics: Science and Systems (RSS)*, 2023.

[67] Wentao Zhao, Jiaming Chen, Ziyu Meng, Donghui Mao, Ran Song, and Wei Zhang. Vlmpc: Vision-language model predictive control for robotic manipulation, 2024.

[68] Enyu Zhao, Vedant Raval, Hejia Zhang, Jiageng Mao, Zeyu Shangguan, Stefanos Nikolaidis, Yue Wang, and Daniel Seita. Manipbench: Benchmarking vision-language models for low-level robot manipulation. , 2025.

[69] Ruijie Zheng, Yongyuan Liang, Shuaiyi Huang, Jianfeng Gao, Hal Daumé III, Andrey Kolobov, Furong Huang, and Jianwei Yang. Tracevla: Visual trace prompting enhances spatial-temporal awareness for generalist robotic policies. , 2024.

# A appendix

|  |  | **Test Scale** | **Data Source** | **Reasoning Dimensions** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-5 (lr)6-9 **Benchmark** | **Type** | **(QA Pairs)** | **Robo View** | **Real-world Data** | **Spatial** | **Plan** | **Error** | **Human Intent** | **Evaluation Method** |
| RoboSpatial-home \[53\] | Image | 350 |  |  |  |  |  |  | MC/Rule |
| RoboSpatial-val \[53\] | Image | 6,000 |  |  |  |  |  |  | MC/Rule |
| EmbodiedBench \[61\] | Image | 1128 |  |  |  |  |  |  | Policy S.R. |
| EmbodiedEval \[2\] | Image | 328 |  |  |  |  |  |  | MC |
| EgoThink \[14\] | Image | 700 |  |  |  |  |  |  | LLM based Open-ended |
| EO-bench \[42\] | Image | 648 |  |  |  |  |  |  | MC |
| MMRo \[28\] | Image | 26,175 |  |  |  |  |  |  | MC/LLM+Human based Open-ended/Reg. |
| Cosmos-Reason1 \[6\] | Video | 1,205 |  |  |  |  |  |  | MC |
| EgoPlan \[11\] | Video | 1,584 |  |  |  |  |  |  | MC |
| ERQA \[22\] | Video | 400 |  |  |  |  |  |  | MC |
| RoboVQA \[49\] | Video | 1,000 |  |  |  |  |  |  | Human based Open-ended |
| OpenEQA \[37\] | Video | 2,193 |  |  |  |  |  |  | LLM based Open-ended |
| VidEgoThink \[15\] | Video | 4,993 |  |  |  |  |  |  | MC/LLM-based Open-ended/Reg. |
| ShareRobot-Bench \[44\] | Video | 3,442 |  |  |  |  |  |  | LLM based Open-ended/Reg. |
| RoboBench \[34\] | Video | 6,092 |  |  |  |  |  |  | MC/Rule/LLM based Open-ended/Reg. |
| **ERIQ (Ours)** | **Video** | **6,052** |  |  |  |  |  |  | **MC** |

\
: Fully Supported  : Partially Supported   : Not Supported

## A.1 ERIQ Benchmark

![](images/3bde59e53dc35741ec86d18ddc59d2c702cc150b9c9b92bc9b6fdcb3155c5118.webp)

Figure 8: Distribution of the ERIQ benchmark across its 15 fine-grained sub-tasks.

![](images/80c3c6e44652b6b3683553f88338103a6b0befd923df45ed9cccb1c0f82498fe.webp)

Figure 9: Qualitative visualization of the VLM’s multi-task reasoning capabilities. We display spatial reasoning, subtask planning, and Chain-of-Thought (CoT) inference across diverse embodiments (AgiBot G01, AgiBot Genie Simulation, AgileX, ARX). These results are generated in a zero-shot setting, demonstrating robust spatial and causal reasoning without task-specific adaptation.

### A.1.1 Benchmark Details

Each sub-task in ERIQ adheres to a standardized multiple-choice or binary (Yes/No) format, enabling deterministic, straightforward evaluation. The specific number of QA pairs for each sub-task is detailed in Figure 8. The dataset is constructed from over 100 distinct task scenarios spanning five domains: household (35%), restaurant (20%), supermarket (20%), industrial (15%), and office (10%). To assess multi-modal reasoning comprehensively, the dataset integrates three modalities: Single Image (53%) for foundational perception, Sequential Images (26%) for temporal dynamics, and Interleaved Image–Text Sequences (21%) for context-rich reasoning.

### A.1.2 Benchmark Comparison

Despite the expanding scope of existing embodied reasoning benchmarks, they frequently treat task failure as a terminal diagnostic state, overlooking the closed-loop reasoning required for actionable error recovery. Furthermore, dimensions such as human intent inference and collaborative reasoning remain largely absent from current assessments. As illustrated in Table III, ERIQ establishes a new frontier in embodied reasoning by providing a more comprehensive evaluation suite to date. Unlike existing benchmarks that offer fragmented support, ERIQ is the only framework to provide exhaustive, full coverage () across all four critical reasoning dimensions: *Spatial Awareness*, *Temporal Planning*, *Error Detection & Recovery*, and *Human Intent Understanding*. In stark contrast, even large-scale benchmarks such as MMRo \[28\] or specialized ones like EgoPlan \[11\] focus primarily on fundamental spatial or planning tasks, leaving high-order cognitive dimensions like Error Recovery and Human Intent Understanding either entirely absent or only partially addressed (). ERIQ comprises 6,052 QA pairs, all of which are derived entirely from authentic, real-world robotic trials to ensure a faithful first-person *Robo View* perspective. By adopting a deterministic Multiple Choice (MC) evaluation protocol, ERIQ eliminates the subjectivity and noise inherent in LLM-based scoring or human-based open-ended evaluations, providing a rigorous and reproducible diagnostic tool for advancing robust, general-purpose VLA models.

width=

| **Model** | **Open-Source Spatial Benchmarks** | **ERIQ Benchmark** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5 (lr)6-9 | CV-Bench | EmbSpa | BLINK-S | BLINK-R | Scene Und. | Dualview | Task Grd. | Rel. Pos. |
| Qwen2.5-VL-3B | 71.29 | 62.01 | 81.12 | 66.94 | 78.49 | 37.53 | 60.08 | 52.61 |
| Qwen2.5-VL-7B | 80.78 | 70.47 | **90.21** | 79.03 | 86.66 | 50.56 | 75.93 | 73.09 |
| Qwen3-VL-8B | 85.69 | 78.32 | 86.71 | **87.10** | **90.90** | 81.35 | 88.27 | 67.07 |
| InternVL-3.5-8B | 82.16 | 75.11 | 86.01 | 79.84 | 85.94 | 52.58 | 81.69 | 70.28 |
| RoboBrain2.0-7B | **86.44** | 75.80 | 79.02 | 83.87 | 85.73 | 57.53 | 78.40 | 71.08 |
| Cosmos-Reason1-7B | 75.20 | 68.90 | 84.62 | 79.84 | 85.94 | 53.48 | 74.69 | 67.07 |
| Claude-Sonnet-4 | 75.80 | 64.29 | 79.72 | 72.58 | 79.83 | 64.94 | 66.26 | 70.28 |
| GPT-4o-mini | 85.21 | 78.29 | 88.11 | 79.03 | 88.00 | **93.48** | 90.12 | 73.90 |
| Gemini-2.5-pro | 84.59 | **78.74** | 84.62 | 79.03 | 88.42 | 89.89 | 89.71 | 70.68 |
| **Ours-3B** | 83.48 | 68.52 | 84.62 | 86.29 | 84.18 | 68.54 | **93.21** | **77.51** |

width=

| **Model** | **ERIQ Benchmark** | **ERIQ-Avg** |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-12 | Act. Und. | Success | Subtask | Fine-grained | Traj. | Progress | Intention | Interact. | Exist. | Classify | Recov. |  |
| Qwen2.5-VL-3B | 65.50 | 52.75 | 55.67 | 46.43 | 57.62 | 25.98 | 86.22 | 78.85 | 34.43 | 73.28 | 59.05 | 58.64 |
| Qwen2.5-VL-7B | 76.83 | 62.62 | 60.67 | 54.46 | 60.40 | 24.20 | 73.78 | 77.53 | 50.30 | 72.41 | 64.76 | 66.69 |
| Qwen3-VL-8B | 89.17 | 69.38 | 66.33 | 65.18 | 63.76 | 33.45 | 89.78 | 76.65 | 52.99 | 86.21 | 80.00 | 75.53 |
| InternVL-3.5-8B | 78.33 | 55.00 | 59.50 | 59.82 | 58.42 | 27.40 | 80.89 | 83.26 | 50.60 | 74.14 | 65.71 | 66.72 |
| RoboBrain2.0-7B | 82.33 | 56.88 | 61.00 | 51.79 | 58.22 | 24.56 | 84.89 | 83.26 | 50.90 | 76.72 | 57.14 | 67.38 |
| Cosmos-Reason1-7B | 86.33 | 54.75 | 65.00 | 53.57 | 63.37 | 22.78 | 84.00 | 81.94 | 58.08 | 69.83 | 72.38 | 67.99 |
| Claude-Sonnet-4 | 67.67 | 61.50 | 61.33 | 62.50 | 55.84 | 32.03 | 92.89 | 83.26 | 37.13 | 84.48 | 83.81 | 65.66 |
| GPT-4o-mini | 84.67 | 71.63 | 65.17 | 71.43 | 68.91 | 49.82 | 89.78 | 79.74 | 66.77 | 77.59 | 68.57 | 77.61 |
| Gemini-2.5-pro | 89.83 | 67.37 | 76.67 | **81.25** | **75.05** | **62.28** | 91.11 | **87.67** | 67.07 | 90.52 | **87.62** | 80.55 |
| **Ours-3B** | **96.67** | **85.25** | **90.50** | 55.36 | 73.86 | 51.60 | **96.44** | 83.26 | **75.45** | **93.10** | 85.71 | **82.72** |

## A.2 Detailed Implementation Settings

#### Training Data Composition

To preserve general visual-language capability while enhancing embodied understanding and reasoning, we curated a mixed-source training dataset that combines generic multimodal data with embodied reasoning-specific datasets. For generic VLM training, we use open-source multimodal datasets including *Cambrian-10M* \[56\], *LLaVA-OneVision* \[27\], *Describe Anything* \[29\], *CogVLM-SFT-311K* \[59\], and *BLIP3-Grounding-50M* \[60\], covering images, videos, dialogue-style QA, and detection-template QA. Parts of these corpora are converted and translated to support bilingual (Chinese/English) training. To strengthen embodied understanding, we further incorporate several open-source embodied-intelligence datasets, such as *NVIDIA Cosmos-Reason* \[6\], *ShareRobot* \[44\], *Robo2VLM* \[13\], *EmbSpatial-SFT* \[19\], and *ManipulationVQA-60K* \[13\], which span planning, trajectory reasoning, spatial understanding, and embodied VQA.

While publicly available datasets provide broad embodied knowledge, they often exhibit a distributional mismatch with the specific egocentric perspectives required for real-world deployment. To ensure homologous alignment between reasoning and the robot’s observation space, we curated an embodied reasoning dataset based on *AgiBot World* \[10\], which includes (i) 2D trajectory data, where action sequences are projected onto images from three views (top-head and dual wrists); (ii) grounding annotations combining human labels with automated labels for key-object recognition and localization; (iii) sub-task planning data, which are fully annotated and linguistically rewritten to ensure diversity; and (iv) scene understanding, alongside other essential auxiliary tasks.

For action pre-training, we utilize large-scale embodied demonstrations from the *AgiBot World* platform, multi-embodiment data collected on ARX and AgileX robots, and various open-source manipulation datasets, providing substantial diversity across embodiments, scenes, and actuation styles.

#### Detailed Training Recipe

We implement a three-stage training strategy comprising two pre-training stages followed by a final post-training stage.

- Stage 1 (Tokenizer Training): We train the FACT tokenizer as in Figure 4 with the loss function described in Section 4.3.

- Stage 2 (Joint Pre-training): We perform end-to-end joint training on a mixture of general VQA data, embodied VQA data, and tokenized action data. This joint pre-training enables the model to simultaneously acquire spatio-temporal grounding and motor control capabilities within a unified representation space.

- Stage 3 (Post-training): In the final stage, we conduct task-specific post-training while maintaining the co-training objective—mixing embodied VQA and action data—to stabilize alignment and prevent the catastrophic forgetting of reasoning capabilities.

![](images/6df82d47c4845e6e7e88a12d2696dae89115f62c83c230c3d132380d2a5349ca.webp)

Figure 10: Visualization of different manipulation tasks in real world.

## A.3 Embodied Reasoning Experiments

### A.3.1 Detailed Embodied Reasoning Capabilities Evaluation

Table IV provides a comprehensive breakdown of performance, split into two parts: Part I covers open-source spatial benchmarks and the Spatial ERIQ subset, while Part II details the remaining ERIQ reasoning dimensions. On established external benchmarks such as CV-Bench and BLINK, our model generally outperforms the base model (Qwen2.5-VL-3B) despite not being explicitly trained on these datasets. For instance, on CV-Bench and BLINK-R, GenieReasoner achieves 83.48% and 86.29%, respectively (compared to 71.29% and 66.94% for the base model), indicating that our embodied pre-training enhances general spatial reasoning capabilities. On our specific fine-grained sub-tasks:

- *Spatial Perception & Grounding:* Within our proposed benchmark, the model effectively grounds abstract instructions in physical space, achieving 93.21% on Task Grounding and 84.18% on Scene Understanding, proving its robustness in cluttered, real-world environments.

- *Error Detection & Recovery:* In this critical closed-loop domain, the model demonstrates robust diagnostic skills, scoring 93.10% on Mistake Classification and 85.71% on Mistake Recovery. This represents a significant leap over the base model, enabling actionable fixes for execution failures.

- *Human Intent Understanding:* The model achieves its highest domain score here (Avg: 89.82%), driven by a near-perfect 96.44% on Human Intention Comprehension, significantly surpassing the base Qwen2.5-VL-3B (86.22%).

- *Planning & Monitoring:* We observe strong performance in logical sequencing, with scores of 96.67% in Action Understanding and 90.50% in Subtask Planning. Additionally, the model excels at Success Detection (85.25%), effectively identifying task completion.

### A.3.2 Qualitative results of Generalized Embodied Reasoning

As shown in Figure 9, we qualitatively demonstrate the model’s robust generalization and spatial reasoning capabilities across diverse robotic platforms. We visualize three core outputs: task-oriented grounding, trajectory prediction, and chain-of-thought (CoT) inference, across a variety of tasks and scenes. These include real-world deployments on AgiBot G01, AgileX, and ARX platforms, and a high-fidelity simulation environment AgiBot GenieSim\[1\]. The results reported herein were obtained in a *zero-shot* manner, necessitating no task-specific adaptation. This underscores the robust inherent generalization of our VLM across both spatial and causal reasoning dimensions. These findings validate the framework’s efficacy in facilitating cross-embodiment transfer and operational robustness within unstructured real-world environments.

## A.4 Real-World Deployment and Evaluation

### A.4.1 Operational Details of Real-World Evaluation

We evaluated the system across diverse environmental configurations in Section 5.2.2, with each scene containing 4 to 11 objects to simulate the entropy of unstructured workspaces. To test discriminative precision, we introduced distractors with high chromatic and semantic similarity into the workspace. A typical setup involved placing visually analogous items—such as a blue sponge and a blue toy—in close proximity. This forced the model to ground instructions to the specific target based on nuanced semantic cues rather than relying on simple color-based saliency.

Spatial reasoning was further challenged through trials involving identical objects that could only be disambiguated by their relative physical attributes. For instance, we used water bottles of varying heights, requiring the model to resolve linguistic descriptors like “higher” and “lower” to generate the appropriate physical trajectory. To test the robustness of the vision-action coupling, we also introduced unconventional object orientations not present in the training set, such as a milk carton placed in a horizontal, tipped-over pose. These scenarios helped determine whether the vision encoder captures the invariant semantic identity of the object or is merely overfitted to the canonical upright poses found in standard datasets.

Finally, we addressed a common egocentric bias observed in vision-based controllers, where models tend to heuristically grasp whatever appears directly beneath the gripper in the head-mounted camera’s view. We specifically configured our experimental scenes to include proximal distractors in these "low-hanging" areas. This allowed us to verify that the model maintains fidelity to the actual linguistic intent rather than defaulting to proximity-based visual shortcuts.

Our evaluation also revealed that some models often default to grasping the most accessible object, effectively replicating common trajectories rather than reasoning about the instruction. In certain cases, this behavior can artificially inflate performance metrics. For example, when tasked with retrieving either the “higher” or “lower” bottle, certain models (such as $\pi_{0.5}$) consistently targeted the lower one regardless of the prompt. While this resulted in a partial score due to the occasional alignment with the target, it highlights a failure in semantic grounding, where the model prioritizes high-probability motion patterns over actual linguistic intent.

### A.4.2 More Real World Visualization

To evaluate the cross-embodiment robustness and operational generalization of GenieReasoner, we conducted extensive real-world experiments leveraging both the AgiBot G1 humanoid platform and the ARX AC-One robotic arm. The evaluation protocol consists of three core task categories designed to investigate the integration of high-level semantic grounding with fine-grained motor control: (i) *fine-grained OOD manipulation*, involving the retrieval of out-of-distribution objects (e.g., data cables, TV remotes) in high-entropy, cluttered environments, extending the evaluation protocol described in Section 5.2.2; (ii) *long-horizon semantic tasks*, such as structured shelf restoration; and (iii) *deformable object manipulation*, exemplified by garment folding conducted on the ARX platform. These diverse scenarios require the model to translate abstract multimodal instructions into adaptive, high-precision physical trajectories. Qualitative visualizations of these results across the two distinct robotic embodiments and complex environments are provided in Figure 10. Comprehensive video demonstrations are provided in the supplementary materials.
