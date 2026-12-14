---
id: stepfun:step-3-5-flash
title: Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters
source_url: https://arxiv.org/abs/2602.10604v2
source_sha256: 0f91d0a5accac488ce3f607be93253c3a9e2e76a74b042fa597bf6d47e2822c9
arxiv_id: 2602.10604
arxiv_version: v2
arxiv_eprint_sha256: f8893419beea6d65bd9f5c33be8ac60d842ecf7b73d2884f657d3a7fa787e6d7
arxiv_main_tex: step3p5_turbo_2026.tex
---
# Step 3.5 Flash: Open Frontier-Level Intelligence with 11B Active Parameters

StepFun Team\
[ GitHub](https://github.com/stepfun-ai/Step-3.5-Flash) [ HuggingFace](https://huggingface.co/stepfun-ai/Step-3.5-Flash) [ ModelBlog](https://static.stepfun.com/blog/step-3.5-flash/)

**Abstract**

We introduce **Step 3.5 Flash**, a sparse Mixture-of-Experts (MoE) model that bridges the gap between frontier-level agentic intelligence and computational efficiency. We focus on what matters most when building agents: reasoning that’s sharp, and execution that’s fast and reliable. Reflecting these priorities, Step 3.5 Flash pairs a **196B-parameter foundation** for high-fidelity modeling with **11B active parameters** for efficient inference, optimized by interleaved **3:1 Sliding Window/Full Attention** and **Multi-Token Prediction** (MTP-3) to minimize the latency and cost of multi-round agentic interactions. Toward frontier-level intelligence, we design a scalable RL framework that integrates verifiable signals and preference feedback while maintaining stability during large-scale off-policy training to drive consistent self-improvement across mathematics, code, and tool use. Step 3.5 Flash demonstrates strong intelligence across agent, coding, and math tasks, achieving 85.4% on IMO-AnswerBench and 86.4% on LiveCodeBench-v6 (2024.08–2025.05), 88.2% on $\tau^2$-Bench, 69.0% on BrowseComp (w. Context Manage), and 51.0% on Terminal-Bench 2.0 performance on par with frontier models such as GPT-5.2 xHigh and Gemini 3.0 Pro. By redefining the efficiency frontier, Step 3.5 Flash provides a high-density foundation for deploying sophisticated agents in real-world industrial environments.

![](images/eee06f652324e4d2905b2bad80149b56fdb0c8f60e92d75bd2e1c34e48f7ecd8.webp)

Figure 1: Step 3.5 Flash achieves frontier-level intelligence with only 11B active parameters (196B MoE), comparable to leading closed and open-source models.

# 1 Introduction

While open-source large language models (LLMs)  have rapidly narrowed the performance gap with closed-source frontier systems  across verifiable tasks , new challenges emerge as agentic systems gain prominence. In particular, open-source models still trail closed-source frontiers in complex reasoning. Furthermore, critical efficiency bottlenecks hinder their application in long-context agentic tasks , let alone deployment in edge or resource-constrained settings.

In designing the architecture of Step 3.5 Flash, we focus on two core aspects: efficiency and capacity. We adopt a sparse Mixture-of-Experts (MoE)   architecture with 196B total parameters and only 11B activated per token, together with a 3:1 ratio of sliding-window attention (SWA)  to full attention and multi-token prediction (MTP-3)  to reduce long-context latency. To improve capacity under hybrid attention with minimal overhead, we increase the number of query heads in sliding-window attention (SWA) layers from 64 to 96 and use head-wise gated attention . This design enables large-scale online deployment, sustaining $\sim$170 tokens/s on Hopper GPUs during the first week on OpenRouter [^1].

On the pretraining side, we treat stability as a first-class requirement and build a comprehensive observability and diagnostic stack via a lightweight asynchronous metrics server with micro-batch-level continuous logging. This infrastructure enables systematic identification and mitigation of large-scale MoE failure modes (*e.g.*, Muon-related precision sensitivity, expert collapse , and activation blow-ups ). Combined with an improved Muon optimizer that offers more accurate and stable updates, we achieve stable training over 17.2T high-quality and diverse tokens with only a single transient loss spike. With this stable training regime, Step 3.5 Flash Base achieves competitive performance against larger counterparts, such as DeepSeek-V3.2-Exp Base and Kimi-K2-Base , on math, coding and knowledge benchmarks. Notably, on SimpleQA , it scores 31.6%, surpassing DeepSeek-V3.2-Exp Base despite using only one-third of the parameters.

Toward frontier-level intelligence, current post-training systems face two tightly coupled challenges: inefficient iteration of domain-specific experts for self-distillation  and limited scalability of Reinforcement Learning (RL) to long-horizon reasoning for MoE models. Training a single generalist to directly cover diverse domains often sacrifices domain-specific expertise, whereas maintaining separate expert models leads to fragmentation and an unsustainable cost of continual multi-model iteration. At the same time, as models are extended to deeper reasoning trajectories, even small token-level discrepancies in off-policy rollouts can accumulate into high-variance gradients. This effect is particularly severe in MoE models, where expert-level routing induces larger distributional shifts and destabilizes optimization in the frontier performance regime .

To address these challenges, we propose a unified post-training recipe for large-scale RL built on a shared SFT foundation. The framework alternates between domain-specific specialization and global synthesis, enabling efficient expert iteration while maintaining a single, high-performing generalist. A dedicated mid-training phase scales the context window to 128k and strengthens core agentic and reasoning capabilities via synthetic data, providing a strong initialization for downstream post-training. To support stable and scalable RL within this unified framework, we introduce Metropolis Independence Sampling-Filtered Policy Optimization (MIS-PO) , replacing continuous importance weighting with discrete, distributional filtering at both token and trajectory levels. By restricting optimization to samples within a stable trust region, MIS-PO substantially reduces gradient variance while preserving effective learning signals, enabling RL to scale reliably to long-horizon reasoning and agentic behaviors.

Step 3.5 Flash achieves competitive performance with leading frontier models and systems across a broad range of reasoning and agentic benchmarks, despite 11B active parameters. It delivers strong results under standard inference on reasoning tasks, including 85.4% on IMO-AnswerBench  and 86.4% on LiveCodeBench-v6 (2024.08–2025.05) , while also demonstrating robust long-horizon, tool-augmented capabilities with 88.2% on $\tau^2$-Bench , 69.0% on BrowseComp (with context management) , and 51.0% on Terminal-Bench 2.0 . With PaCoRe  deep think inference, Step 3.5 Flash further improves performance on reasoning-intensive benchmarks requiring extended deliberation and multi-round synthesis. Taken together, these results indicate that Step 3.5 Flash substantially narrows the gap between advanced open models and frontier proprietary systems in both reasoning and agentic settings.

# 2 Architecture

## 2.1 Design Philosophy

The architecture of Step 3.5 Flash reflects a paradigm shift in model–system co-design. Beyond the traditional objectives of intelligence and cost, the era of autonomous agents elevates a third critical constraint: ***inference latency***. In interactive agentic workflows , minimized latency translates directly to reduced wall-clock time for task completion, or conversely, allows for increased intelligence within a fixed time budget via test-time scaling .

Agentic workloads typically exhibit a distinct profile: extensive context prefilling followed by prolonged, multi-turn interactive decoding. Accordingly, we co-design Step 3.5 Flash for low wall-clock latency along three coupled axes: *attention* (to accelerate long-context processing and have good affinity with MTP), *sparse MoE* (to prevent stragglers in distributed deployments that reduce throughput), and *multi-token prediction* (MTP; to facilitate fast generation through speculative decoding).

#### Attention.

To accelerate prefilling, we employ a hybrid attention mechanism  to mitigate the quadratic complexity of long-context processing. For decoding, we prioritize architectural compatibility with speculative decoding , since verification efficiency is the dominant lever on bandwidth-bound hardware. These considerations motivate two attention design decisions:

- ***Sliding-Window Attention (SWA).*** We select SWA  over linear attention  to maximize decoding efficiency. Although both have linear complexity, the state-update mechanism of linear attention complicates efficient draft tree generation and parallel tree verification needed for speculative decoding . In contrast, SWA preserves standard attention semantics and remains inherently amenable to parallel verification via $KV$ masking. Moreover, in the absence of robust empirical evidence that linear attention yields superior long-context modeling for agentic tasks, we find that SWA with window size $W{=}512$ strikes a favorable balance between kernel efficiency and capturing local dependencies.

- ***Hardware-Aligned Grouped-Query Attention (GQA-8).*** Targeting deployment on standard 8-GPU server nodes, we configure the model with eight $KV$ heads (GQA-8) . This aligns $KV$-cache sharding with 8-way tensor parallelism and improves memory access patterns. Crucially, while GQA-8 makes attention more memory-bandwidth bound, it also creates computational slack that can absorb speculative drafting and verification overhead, enabling aggressive multi-token speculation without a proportional latency penalty.

#### Sparse MoE.

On the feed-forward side, we employ fine-grained MoE  to reduce the average FFN compute while maintaining capacity. Expert parallelism (EP)  is utilized to enable scalable deployment. However, under EP, end-to-end latency can be dominated by *stragglers* induced by routing imbalance: token assignment skew concentrates workload on a small subset of experts and their hosting GPUs, throttling throughput at synchronization points. We therefore introduce an *EP-Group Balanced MoE Routing* strategy.

#### Multi-Token Prediction (MTP).

To further reduce autoregressive latency, we incorporate Multi-Token Prediction (MTP)  as a complementary lever to speculative decoding . To keep speculation lightweight, we streamline the MTP heads by leveraging SWA and dense FFNs .

We further constrain the model size to under 200B parameters, enabling high-performance inference within the 128GB memory budget of high-end workstations.

## 2.2 Sparse MoE Backbone with Hybrid Attention

![](images/fef1638656c36ec973f8b10d63bb6d74cf30cce69d48d052d616eac8b4049999.webp)

Figure 2: <span>Illustration of Step 3.5 Flash.</span> The model uses head-wise gated attention with a leading Full Attention layer followed by <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>=</mo><mn>11</mn></mrow><annotation encoding="application/x-tex">L=11</annotation></semantics></math> Hybrid Blocks, each interleaving 3 Sliding Window Attention (SWA) layers with one Full Attention layer (*for visual clarity, the first layer is omitted in the figure*). We apply zero-centered RMSNorm throughout. The first three blocks use dense FFNs; later blocks employ sparse MoE FFNs. MTP modules use SWA and dense FFNs. To limit overhead, only MTP module 1 is trained during main training; MTP modules 2–3 are cloned from it and jointly fine-tuned in a lightweight final phase.

As illustrated in Figure 2, Step 3.5 Flash adopts a 45-layer sparse-MoE Transformer backbone (3 dense layers and 42 MoE layers) paired with a specialized hybrid attention layer layout. Each MoE layer contains 288 routed experts plus one shared expert, with a top-$k$ router activating $k{=}8$ experts per token. This configuration maintains an extensive knowledge capacity (196B total parameters) while restricting per-token activation to just 11B, ensuring inference latency remains low enough for highly responsive agent interaction. Table 6 summarizes key architecture hyperparameters of Step 3.5 Flash.

#### Hybrid Attention Layer Layout.

To balance long-context efficiency with robust long-range connectivity, Step 3.5 Flash leverages an interleaved attention layout at a $3:1$ ratio (SWA : Full) inspired by , denoted as $S3F1$. This configuration repeats a four-layer motif consisting of three SWA layers ($W{=}512$) followed by a single full GQA-8 layer. However, in our initial experiments, a naive interleaving strategy consistently underperforms a dense attention baseline across various benchmarks (Table 10). To bridge this performance gap without adding practical overheads, we leverage two complementary enhancements: (i) an increased SWA query-head count, and (ii) adopting head-wise gated attention .

#### Augmented Query Heads in SWA.

Using a higher query-head number (from $64$ to $96$) effectively mitigates performance drop typically observed when transitioning from a uniform full-attention architecture to the $S3F1$ layout (Table 10). We consider this to be nearly a “free lunch”. Because in long-text scenarios, the overhead of naive SWA is very small, even though our solution scales up significantly.

#### Head-wise Gated Attention.

A limitation of naive SWA is its inability to effectively absorb unused attention weights when there is no useful information in the input window . Previous work  introduce learnable, data-independent sink tokens into the window to address this issue. Instead, we opt for a different approach by integrating a parameter-efficient head-wise gating mechanism , which can be viewed as integrating data-dependent sink tokens. Please refer to Appendix A.1 for implementation details and further discussion. Head-wise gating is also negligible to both theoretical FLOPs and practical latency. We report more performance analysis and benchmarks for gating and augmenting the number of SWA heads in Appendix A.2.

#### MoE Expert-parallel Load Balancing.

We use loss-free load-balancing  to encourage *global* token balance across experts. However, this approach does not guarantee balanced loads across EP ranks at the micro-batch level, potentially leading to stragglers and reduced throughput. We therefore introduce an EP-level balancing loss that explicitly promotes uniform rank-level utilization .

EP partitions experts $\mathcal{E}$ into $G$ disjoint groups $\{\mathcal{E}_g\}_{g=1}^{G}$ across ranks. For token $t$, let $S_t$ denote the top-$K$ experts (mask $s_{t,e}=\mathbf{1}[e\in S_t]$) and $p_{t,\cdot}$ the routing probabilities. Then, the EP load balancing loss $\mathcal{L}_{EP}$ is: $$\begin{equation}
\begin{aligned}
p_e = \frac{1}{T}\sum_{t=1}^{T} p_{t,e}, & &
f_e = \frac{1}{TK}\sum_{t=1}^{T} s_{t,e}, & &
p_g = \sum_{e\in\mathcal{E}_g} p_e, & &
f_g = \sum_{e\in\mathcal{E}_g} f_e, & &
\mathcal{L}_{\mathrm{EP}} &= G\sum_{g=1}^{G} f_g\,p_g.
\end{aligned}
\end{equation}$$

#### Multi-token Prediction (MTP).

To speedup speculative decoding on long-context agentic workloads, we attach three lightweight multi-token prediction (MTP) heads. Each MTP head consists of a SWA and a dense FFN, adding only 0.81B parameters ($\sim$0.41%). We index these heads by their *additional* prediction offset beyond the standard LM head: for $h\in\{1,2,3\}$, MTP-$h$ predicts the token $x_{t+1+h}$ conditioned on the backbone hidden states at position $t$. To control training overhead, we activate and optimize only MTP-$1$ in most training stages. Once the backbone is well-trained, we initialize MTP-$2$ and MTP-$3$ from MTP-$1$ and jointly train all MTP heads in a lightweight post-training phase. Inspired by Fast-MTP , we adopt position-dependent loss reweighting across prediction offsets in MTP heads to prevent over-optimizing for distant-token predictions.

## 2.3 Architecture Ablations and Results

We conduct extensive experiments to validate key design choices in Step 3.5 Flash, focusing on (i) attention layouts, including SWA and head scaling, and (ii) head-wise gated attention versus sink tokens. To ensure our efficiency optimizations do not degrade model performance, we adopt two complementary ablation protocols: one evaluates full end-to-end pipelines covering pre-training, 32k long-context extension, and 64k context-length supervised fine-tuning (SFT), and the other scales the analysis up to 100B parameters to study how these design choices behave with scale. Detailed architecture and evaluation setups for all tables are provided in Appendix A.4. Key findings from these large-scale experiments are summarized below.

#### SWA w.r.t. Long Context.

We train a 30B-A3B model through the full pipeline (1.4T-token pretraining followed by SFT) to evaluate the end-to-end impact of hybrid attention on reasoning and long-context performance. We ablate four attention layouts: all-full attention ($FFFF$), alternating SWA/full ($S1F1$), a 3:1 SWA-to-full layout ($S3F1$), and an $S3F1$ variant with increased SWA query heads ($S3F1$`+Head`). To isolate attention-structure effects, we fix the SWA window size to $W{=}512$ and disable MTP (see Appendix, Table 9 and Table 10).

Table 1 shows a clear cost–quality trade-off across layouts. $S3F1$ achieves the lowest normalized attention-side FLOPs (normalized to 1.00 for prefill and 1.00 for decode separately), whereas $FFFF$ is $\sim$2.68$\times$/2.90$\times$ as expensive as $S3F1$; however, $S3F1$ exhibits a consistent quality degradation (*e.g.*, LongCtx drops from 28.8 to 27.5).

Increasing the number of SWA query heads largely compensates for this loss. Notably, $S3F1$`+Head` already surpasses $FFFF$ during pretraining (55.7 vs. 54.1), and remains competitive after post-training: LongCtx improves from 27.5 to 28.2 and Sci from 42.4 to 44.0, closing most of the gap to the $FFFF$ baseline with negligible additional attention cost. The remaining downside is limited and localized (*e.g.*, a modest drop on Code to 18.3), while overall quality trends favor $S3F1$`+Head`.

Interestingly, the alternating $S1F1$ layout delivers the best overall SFT quality and the strongest LongCtx score (29.6), but requires substantially higher attention-side prefill/decode FLOPs ($\sim$1.58/1.65), about a 60% cost increase relative to $S3F1$`+Head`. We therefore adopt $S3F1$`+Head` as the default configuration for long-context agentic workloads, prioritizing its much lower prefill/decode cost with strong and stable long-context performance.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Layout** | **SWA** , **Heads** | **Rel. FLOPs** |  |  |  |  |  |  |  |  |
| **Avg.** | **Downstream Performance** |  |  |  |  |  |  |  |  |  |
| 3-3 (lr)5-11 |  |  |  | **Reasoning** | **Math** | **Code** | **Sci** | **General** | **LongCtx** | **Avg.** |
| $FFFF$ | 32 | $\sim$2.68 / 2.90 | 54.1 | 40.8 | 40.9 | **19.6** | 42.7 | 26.5 | 28.8 | 33.2 |
| $S1F1$ | 32 | $\sim$1.58 / 1.65 | 54.6 | **42.1** | **42.3** | 19.3 | **44.5** | **26.8** | **29.6** | **34.1** |
| $S3F1$ | 32 | **1.00 / 1.00** | 53.6 | 40.2 | 40.4 | 18.9 | 42.4 | 25.4 | 27.5 | 32.5 |
| $S3F1$`+Head` | 48 | $\sim$1.01 / 1.02 | **55.7** | 40.6 | 40.3 | 18.3 | 44.0 | 26.0 | 28.2 | 32.9 |

Table 1: Downstream results on 30B-A3B. $F$ denotes full attention and $S$ denotes SWA. $S3F1$ indicates three $S$ layers followed by one $F$ layer in the hybrid layout. Rel. FLOPs are normalized to the $S3F1$ configuration and averaged over 64k/256k contexts (Table 8). Pre-train Avg. aggregates results across general, math, and code benchmarks (Table 16).

| **Method** | **BBH** | **MMLU** | **GPQA** | **MBPP** | **C-EVAL** | **CMMLU** | **Avg.** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Sink Token | 70.6 | 65.1 | 27.2 | 61.2 | 76.2 | 74.6 | 62.5 |
| Head-wise Gate | **73.7** | **67.0** | **28.1** | **62.6** | **77.9** | **77.1** | **64.4** |

Table 2: Pretraining-only evaluation on a 100B-A10B model under the $S3F1$ layout. Head-wise gating consistently outperforms a fixed sink token across benchmarks, including the overall average.

#### Head-wise Gated Attention vs. Sink Tokens.

We conduct scaled, controlled pretraining experiments on a 100B-A10B MoE to study attention-side mechanisms under realistic scaling conditions. Specifically, we compare *sink tokens* and *head-wise gated attention* while holding the attention layout fixed to the same $S3F1$ configuration with window size $W{=}512$. As shown in Table 2, head-wise gating consistently improves quality, raising the average performance from 62.46 to 64.43 (+1.97). We therefore adopt head-wise gated attention as the default mechanism in subsequent studies.

# 3 Infrastructure

## 3.1 Compute Cluster

Step 3.5 Flash is trained on a large-scale cluster with 4,096 NVIDIA H800 GPUs. Each node contains 8 GPUs interconnected through NVLink and NVSwitch for high-bandwidth intra-node communication. For inter-node connectivity, the cluster relies on 8×200 Gbps RoCE links to maintain efficient synchronization and data exchange at scale.

## 3.2 Training Framework

The training of Step 3.5 Flash is powered by our internal *Steptron* framework, a lightweight high-performance system built on top of PyTorch  and Megatron-LM . Steptron unifies the full model development pipeline, supporting large-scale pre-training, post-training, and reinforcement learning (RL) workloads under a single engineering stack.

Step 3.5 Flash employs a hybrid parallelization strategy, including 8-way pipeline parallelism (PP)  with virtual pipeline stages (VPP), and 8-way expert parallelism (EP) , and ZeRO-1 Data Parallelism (DP) . In order to facilitate efficient training of Step 3.5 Flash, we employ the following engineering techniques.

#### Decoupled Parallelism.

Following Megatron-Core , we implement a decoupled parallelization scheme that allows the attention and MoE modules to use different parallelization strategies. We assign them independent parallel groups and perform gradient reduction and scaling within each module’s corresponding data-parallel group.

#### Communication Optimization.

Concurrent DP communication streams for decoupled attention and MoE can saturate RoCE links, incurring considerable increases in DP overheads due to congestion. To address this, we propose two complementary communication optimizations that jointly reduce iteration time by up to 5%. First, *fabric-aware communication scheduling* partitions DP traffic into intra-node NVLink and inter-node RoCE phases, and pipelines them to fully utilize both fabrics. Second, *communication-aware rank placement* uses job-level communication profiles to place ranks across switches, reducing hop counts and steering heavy traffic away from inter-switch hotspots.

#### Muon ZeRO-1 Resharding.

Muon  requires full (unsharded) per-parameter gradients for Newton–Schulz orthogonalization, which conflicts with ZeRO-1  reduce-scatter that shards a parameter’s gradient across DP ranks. The current implementation in Megatron-LM resolves this mismatch by naively all-reducing FP32 gradients to reconstruct full gradients prior to the Muon update but nearly doubles communication. We instead assign whole parameters to DP ranks and repack the gradients buffer into a rank-major buffer so a single reduce-scatter delivers each parameter’s complete gradient to its owner. Since padding to the fattest rank incurs overhead that grows with the data-parallel size, we apply this only to expert parameters and use DP all-reduce for non-expert parameters. This hybrid strategy reduces end-to-end iteration time by approximately 5% with less than 4 GB additional memory compared to the naive all-reduce baseline.

#### GPU Kernels Optimization.

We also apply kernel-level optimizations to improve training efficiency. In attention, we fuse QK normalization with RoPE. In MoE, we fuse multiple small operators to reduce kernel-launch overhead and memory traffic, and implement a fused MoE gather/scatter with grouped GEMM, similar to SonicMoE .

#### Fine-grained Selective Checkpointing.

Our training framework supports fine-grained activation recomputation with per-layer, submodule-level toggles (*e.g.*, attention, FFN, normalization, SiLU, and MoE permutation), enabling selective recomputation of only the most memory-intensive components to reduce peak memory with minimal overhead.

## 3.3 High-Throughput Lightweight Monitoring

We collect a comprehensive suite of metrics (e.g., expert distribution within each micro-batch and gradient norms) for fine-grained monitoring of the training. However, the telemetry scale is immense: a 4,096-GPU workload generates nearly 6 million messages per iteration. Conducting a synchronous global reduction within the main loop would introduce a significant overhead of several seconds, effectively doubling the iteration time, which is clearly intolerable for high-performance training. To mitigate this, we develop a Lightweight Metrics Server to decouple telemetry processing from the training path. Each rank utilizes *StepRPC*, an in-house asynchronous communication framework, to asynchronously offload local metrics to the remote server. This approach reduces telemetry overhead to approximately 100 ms per iteration.

The Metrics Server buffers incoming metrics and triggers reduction and database persistence only after receiving *end-of-iteration* signals from all participating ranks, eliminating synchronization in the main loop. To ingest and process millions of messages with low latency, the server is implemented as a high-concurrency multi-process system with two decoupled modules: (i) a Message Receiver optimized for high-throughput ingestion, and (ii) a Reduction Processor responsible for aggregation and persistence. By exploiting multi-core parallelism within and across these modules, the server keeps pace with the telemetry stream and ensures that metrics management never lags behind training.

# 4 Pre-Training and Mid-Training

#### Overview.

This section summarizes our pre-training and mid-training process, with an emphasis on the practical stability constraints of large-scale sparse MoE training. We first describe training stability diagnostics and mitigations (Section 4.1), then detail the curriculum used for pre-training and mid-training, including the data mixture, schedule, and key hyper-parameters (Section 4.2).

## 4.1 Training Stability

![](images/64bdc12befafaef6fec6472e6b6c743a22d0b32d48f95520a9b756730564ffe3.webp)

Figure 3: Per-step training loss of Step 3.5 Flash, plotted **without smoothing or sub-sampling**. We observe merely **one** isolated loss spike across the full training duration. The initial training steps are omitted for clarity. Markers ****–**** indicate batch size increases to 8,192, 12,288, and 16,384, respectively. Marker **** denotes the activation of the loss mask on meta tokens (see Appendix A.3 for details).

Training stability is a **first-class** requirement for large-scale sparse MoE pre-training. To make stability actionable, we build a comprehensive observability and diagnostic stack based on a lightweight asynchronous metrics server with micro-batch-level continuous logging (described in Section 3.3). This infrastructure provides fine-grained visibility into both optimizer-level and expert-level signals, enabling systematic mitigation of recurring failure modes in large-scale MoE training.

In practice, we find three dominant instabilities that the metrics stack helps surface early and localize precisely: (i) transient loss spikes and occasional stochastic numerical blow-ups caused by Muon’s  numerically sensitive polar-factor iteration under reduced precision, (ii) expert-side collapse ("dead experts") that can occur even when router dispatch statistics remain apparently healthy, and (iii) localized activation blow-ups confined to a small subset of experts.

With the mitigations guided by these diagnostics, the pre-training loss remains smooth throughout the run, exhibiting only a single loss spike. Figure 3 shows the full curve prior to learning-rate cooldown.

### 4.1.1 Numerical Sensitivity of Muon

Muon approximates a semi-orthogonal update direction via a Newton–Schulz (NS) iteration . In early experiments, we find modest, consistent loss reduction when using a faster-converging orthogonalization approximation. We therefore adopt the Polar Express  iteration and run a fixed $T{=}6$ steps to balance optimization quality and throughput.

However, we occasionally observe sharp, unrecoverable loss spikes despite using the recommended safety scaling . The spikes are non-deterministic (often avoided by resuming from a nearby checkpoint), suggesting a numerical pathology. Simulations indicate that `bfloat16` Polar Express can rarely yield extreme intermediate outliers under certain update statistics due to cumulative error in addition. We therefore cast **only** the Polar Express iteration (state and intermediates) to `float16` while keeping the rest of the training mixed-precision. After this change, the spikes do not recur.

### 4.1.2 Expert Collapse Beyond Routing Collapse

Step-3 , our prior work, reports that MoE training may exhibit "dead experts", often described as experts receiving negligible token dispatch for extended periods and therefore obtaining little effective gradient signal. In our prior investigation, we find that expert collapse can also manifest as an *expert-side* pathology even when router dispatch remains stable, *i.e.*, vanishing expert activations and stagnant or decaying expert parameter norms.

We observe that two factors are particularly influential: (i) Routed-expert aggregation requires explicit scaling. When incorporating a shared expert, it is important to introduce an explicit scaling factor to calibrate the relative contribution of the shared expert and the routed experts. While smaller models may implicitly learn such a balance, larger models are less reliable at self-calibration. A mismatch can suppress the effective contribution of routed experts even if routing frequencies appear healthy. (ii) Micro-batch balancing can be overly restrictive under fine-grained sparsity. For sparse, fine-grained MoE designs, micro-batch-level load-balancing constraints (as commonly implemented in Switch-style routing ) can become overly stringent. As analyzed in , micro-batch LBL may induce excessive cross-expert competition and hinder effective specialization.

We therefore prefer broader-scope balancing (*e.g.*, global-batch statistics)  or loss-free bias adjustment based on observed load . In practice, router dispatch statistics are typically stable and are not sensitive indicators of expert collapse. We recommend monitoring expert-side signals, including per-expert activation norms (*e.g.*, RMS/mean norm at the MoE FFN intermediate) and parameter norms (*e.g.*, Frobenius norms of expert projection matrices). When a subset of experts drifts toward near-zero activations/updates while the median remains stable (*e.g.*, decreasing min-to-median ratios), it provides an early warning of expert “death”.

### 4.1.3 Localized Activation Blow-up in MoE Layers

As expert specialization matures during the main training phase, we observe a localized stability pathology in the deeper MoE layers. Specifically, the activation **norm** of a small subset of experts (often just one or two per layer) grows rapidly, while the majority of experts in the same layer remain well-behaved. This disparity results in a heavy-tailed activation distribution: the median expert activation norm remain stable, but the maximum activation norm explodes, significantly increasing the risk of numerical overflow and downstream instability.

Figure 4 illustrates this failure mode. **Remarkably, this internal instability is entirely masked by the training loss**, which shows negligible variation despite the underlying explosion in norms shown in Panel (a). We track this phenomenon by monitoring the dispersion of per-expert FFN output norms. As observed in Panels (b) and (c), while the middle layers (*e.g.*, Layer 38) retain stable distributions, the final layers (*i.e.*, Layer 45) exhibit a rapidly widening gap between the maximum (solid lines) and the median (dashed lines). This indicates that activation energy is concentrating dangerously in a few "rogue" experts in the deeper network. To mitigate this, we evaluate two distinct interventions:

- Weight clipping on expert projections: We constrain the norm of the MoE FFN expert projection matrices. For each expert projection matrix $W$, if its maximum activation norm $\max_x\lVert Wx \rVert$ exceeds a threshold $\tau$, we rescale it via $W \leftarrow W \cdot \frac{\tau}{\max_x\lVert Wx \rVert}$. This is similar to MuonClip in attention , but we perform clipping offline on the checkpoint rather than on-the-fly.

- Activation clipping inside experts: We apply element-wise clipping directly to the MoE FFN intermediate activations prior to the output projection, as in .

![](images/f1f5562604dd36b5b89e5824dc6b639725a8bf12dd1d73840057520b1e30f993.webp)

Figure 4: <span>Analysis of expert activation stability and mitigation strategies.</span> In Panels (b)–(c), solid lines represent the maximum expert output norm, while dashed lines represent the median. <span>(1) Depth-Dependent Instability:</span> While training loss appears identical across methods (Panel a) and middle layers remain stable (*e.g.*, Layer 38 in Panel b), the final layers (*i.e.*, Layer 45 in Panel c) suffer from catastrophic norm explosion in the *No clipping* baseline. <span>(2) Mitigation:</span> *Weight clipping* merely delays this explosion. In contrast, *Activation clipping* effectively bounds maximum norms, ensuring stability across all layers.

Although the training loss appears indistinguishable across different mitigation strategies in Figure 4 (a), the max-to-median ratio reliably unmasks underlying instability. As evidenced in Panels (b) and (c), activation clipping ensures a stable trajectory for internal norms, whereas weight clipping alone fails to prevent the recurrence of outlier experts. Consequently, we establish the max-to-median ratio of per-expert activation norms as a robust and necessary metric for monitoring training stability.

The activation blow-up is driven by several factors. We observe that high-frequency bi-grams can trigger expert specialization. When using pre-norm , a single expert can amplify its output boundlessly and dominate the final output norm, leading to near-deterministic prediction behavior. This risk is exacerbated by SwiGLU , where strong alignment between the gate and up-projection branches produces sparse activations with extreme magnitudes. Muon further accelerates this collapse by amplifying persistent low-rank updates. A detailed analysis is provided in Appendix B.

## 4.2 Training Curriculum

The training proceeds from broad open-domain coverage to increasingly agentic and long-context specialization. We first pre-train at 4k context on a broad open-domain mixture to establish general-purpose capabilities, then anneal the mixture toward higher-quality knowledge and more software-development data (code, PRs, issues, and commits) while extending the context window to 32k . Next, a dedicated mid-training stage expands the context window from 32k to 128k to strengthen long-horizon reasoning and improve initialization for downstream post-training and agentic workloads. Overall, we train on approximately 17.6T tokens for pre-training and 750B tokens for mid-training.

### 4.2.1 Data Mixture

Our corpus combines general open-domain data with agentic-oriented data. We summarize the key sources below, more details can be refered in Appendix C.

#### General Knowledge Data.

To support broad world knowledge, we build **StepCrawl** (Appendix C.1.1), an in-house crawling and curation infrastructure beyond standard Common Crawl , to harvest trillions of high-quality tokens at scale from web pages (HTML) and book-/document-like sources (ePub/PDF). All content is processed with multi-stage quality filtering, site/category tagging, deduplication, and sanitization.

#### Code Data.

Strong code capacity is foundational for agentic models. Our code corpus is curated and refined using a modified OpenCoder  pipeline. We relax filtering from a zero-tolerance policy to allowing 0–6 heuristic violations (Appendix C.2.1) per document, balancing quality and diversity, and upsample code-centric data during annealing and mid-training to strengthen agent-related programming.

#### PR/Issue/Commit Data.

To better match real software-engineering workflows, we curate a comprehensive PR/Issue/Commit dataset(Appendix C.2.2) from GitHub repositories with 10+ stars. This includes (1) Base Data validated against `git diff` (deduplicated against benchmarks ); (2) PR-Dialogue Data derived from PR threads and commits using Agentless-style templates  for file localization and code repair; and (3) derivative software-engineering corpora used in mid-training and post-training.

#### Tool-Use and Reasoning Data.

To improve tool-use robustness and multi-step reasoning, we add synthetic and semi-synthetic data spanning math/code/science/general knowledge, and domain-specific samples targeting search agent, SWE agent, and tool execution. During mid-training, we further introduce long-context samples (natural long documents and long-form synthetic tasks) to reinforce planning and reasoning over extended contexts.

### 4.2.2 Schedule

#### Pre-training schedule.

Pre-training consists of two stages:

1.  **Pre-training Stage 1: Open-domain pre-training** (14.6T tokens, 4k context). Broad open-domain training to maximize coverage and foundational capability.

2.  **Pre-training Stage 2: Annealing + long-context initialization** (3T tokens, 4k to 32k context). We anneal the data mixture toward code and PR/Issue/Commit-centric sources, while increasing the share of higher-quality knowledge and reasoning-dense samples. This stage starts with 2T tokens at 4k context, then transitions to 1T tokens at 32k context under the same annealed mixture to initialize long-context training.

#### Mid-training schedule.

Mid-training also consists of two stages:

1.  **Mid-training Stage 1: Specialization at 32k** (386B tokens, 32k context). We replay 81B tokens (21%) from pre-training to mitigate distribution shift and stabilize specialization, while emphasizing software-engineer and tool-use-centric mixtures.

2.  **Mid-training Stage 2: Long-context specialization** (364B tokens, 128k context). We retain 10.5B replay tokens, and further specialize long-context capability with a mixture of synthetic long-horizon reasoning and natural long documents (selected from pre-training data with length $>32$k), plus domain-specific data for code agent, search agent, and tool-use.

### 4.2.3 Hyper-Parameters

#### Pre-training hyper-parameters.

We use the Muon optimizer  throughout pre-training, set weight decay to 0.1 and gradeint clip to 1.0. The learning rate is linearly warmed up from 0 to $2.5\times10^{-4}$ over the first 2,000 steps and then cosine-decayed to $5\times10^{-5}$ over Pre-training Stage 1. In Pre-training Stage 2, we apply a secondary cosine decay from $5\times10^{-5}$ to $2\times10^{-5}$ over the 4k portion (2T tokens) and keep the learning rate fixed at $2\times10^{-5}$ for the 32k portion (1T tokens). The global batch size gradually increases from 4096 to 16384 over the first 400B tokens, and keeps 16384 in the remaining training, and is set to 2k for the 32k portion of annealing. The MTP loss weight is set to 0.3 in Pre-training Stage 1 and 0.1 in Pre-training Stage 2, following . For loss-free load balancing, the bias update rate is 0.001 for the first 14.6T tokens and decays to 0.0 during annealing, and an EP-group balance loss with coefficient 0.001 is applied throughout pre-training. For RoPE , we use $\theta=10{,}000$ for both full attention and sliding window attention (SWA) during 4k training, and set $\theta_{\mathrm{Full}}=1{,}000{,}000$ only for full attention and maintain $\theta_{\mathrm{SWA}}=10{,}000$ for the 32k portion of annealing.

#### Mid-training hyper-parameters.

We continue to use Muon  during mid-training. We freeze the MoE router weights and disable the EP-group balance loss and fix the MTP loss weight to 0.1 for both mid-training stages. The learning rate is warmed up from 0 to $2\times10^{-5}$ over the first 3% of iterations, kept constant in Mid-training Stage 1, and decayed to $7.3\times10^{-6}$ in Mid-training Stage 2. For RoPE selective scaling, we set $\theta_{\mathrm{Full}}=1{,}000{,}000$ at 32k (Mid-training Stage 1) and increase to $\theta_{\mathrm{Full}}=5{,}000{,}000$ at 128k (Mid-training Stage 2), while keeping $\theta_{\mathrm{SWA}}=10{,}000$ throughout mid-training .

# 5 Post-Training

In this section, we introduce a unified post-training recipe for large-scale Reinforcement Learning (RL), which begins with a unified Supervised Fine-Tuning (SFT) model. This framework enables consistent self-improvement by combining verifiable reward signals with human preference feedback, while maintaining stability even during large-scale off-policy training for Mixture-of-Experts (MoE) models. The process follows a two-phase approach similar to prior works . First, we construct **Expert Models** by enhancing the unified SFT baseline with domain-specific RL across Math, Code, STEM, Tool-use, Long Context Understanding, Human Preference, and Agentic Reasoning. These specialized experts are then distilled into a generalist model using **Self-Distillation** and **Scalable RL**, ensuring the final model remains competitive with specialized baselines across diverse tasks. By systematically alternating between targeted specialization and broad synthesis, we achieve robust generalization without compromising expert-level performance.

## 5.1 Expert Model Construction and Self-Distillation

We employ a two-stage SFT pipeline to build a robust foundation for subsequent RL. The first stage executes large-scale multi-domain SFT spanning Math, Code, STEM, Logic, General QA, Code Agent, Tool-use, Search Agent, and Long Context Understanding. Difficulty-aware filtering and strategic balancing are applied to foster broad agentic behaviors. The second stage explicitly maximizes reasoning density by injecting out-of-distribution (OOD) signals , comprising $\sim$30k expert-level chemistry trajectories and synthetic arithmetic tasks. This targeted exposure to distinct reasoning patterns unlocks latent capabilities within just three epochs, equipping the model with the sophisticated structural complexity necessary to initialize the subsequent domain-specific RL phase.

Following domain-specific RL, we consolidate the divergent expert capabilities into a unified student model, initialized from the mid-train checkpoint. In this phase, the expert models generate high-quality trajectories using a prompt distribution shared with the first-stage SFT corpus, offering a more stable and efficient alternative to direct RL integration. This approach employs rejection sampling to eliminate undesirable patterns such as language mixing or overthinking, centralizing expert knowledge into a single student model. By establishing this high-quality foundation, self-distillation significantly reduces the optimization burden on subsequent RL stages.

#### Hyper-Parameters.

The Muon optimizer  is employed with a $3\%$ warmup and a cosine decay from $1.0 \times 10^{-5}$ to $5.0 \times 10^{-6}$. We freeze the MoE router weights and disable the EP-group balance loss similar to mid-training. The SFT training is executed with an MTP loss weight of 0.1, a global batch size of 32, and a global sequence length of $128\text{k}$. Regarding Rotary Position Embeddings (RoPE) , we maintain $\theta_{SWA}=10,000$ and adjust $\theta_{Full}=5,000,000$ to accommodate the 128k context length .

## 5.2 Scalable RL

In RL for LLMs, we optimize a policy $\pi_\theta$ to maximize terminal rewards over trajectories $\tau = (s_0, a_0, \dots, s_T)$, where $a_t$ denotes the token generated at state $s_t$. For reasoning tasks, however, this process faces severe instability arising from high gradient variance, further amplified by extremely long horizons and model scale (Figure 5 (2)). This variance primarily from **infrastructure divergence** between high-throughput inference engines and training frameworks, as well as the **off-policy misalignment** inherent to iterative updates. In such settings, importance sampling is inherently unstable, as minor token-level probability shifts compound into noisy gradients that impede convergence.

![](images/120120943ed524a603d96e925d72b41f74bd5f790b0ad627f61fdb7bd7f6fc4d.webp)

Figure 5: **Scalability comparison between MIS-PO and PPO on our internal model**. **(1) Efficiency**: MIS-PO demonstrates superior sample efficiency, achieving higher reward plateaus with an accelerated convergence trend. **(2) Stability**: MIS-PO significantly stabilizes training dynamics by suppressing gradient noise and eliminating the large spikes in the policy gradient norm. **(3) Exploration Persistence**: MIS-PO exhibits slower entropy decay, enabling a better exploration–exploitation balance.

### 5.2.1 MIS-Filtered Policy Optimization (MIS-PO)

To address these stability challenges, we propose MIS-PO, a method inspired by Metropolis Independence Sampling (MIS) . We treat the inference policy as a proposal distribution and the training policy as the target, restricting updates to samples that remain sufficiently close to the target distribution. Unlike importance sampling, which scales gradients by bounded ratios and often suffers from high variance, MIS-PO applies binary masking to filter off-distribution samples and treats retained trajectories as effectively on-policy, resulting in significantly reduced gradient variance and stable optimization.

Formally, we define a binary indicator function $\mathbb{I}(x) = \mathbb{1}[\rho_{\min} \le x \le \rho_{\max}]$ and apply it at two distinct granularities. At the **token level**, the function filters the probability ratio $x_t = \pi_{\theta_{\text{old}}}(a_t|s_t) / \pi_{\theta_\text{vllm}}(a_t|s_t)$ to suppress localized mismatches between the training and inference policies . At the **trajectory level**, we apply the same indicator to the geometric mean ratio $\bar{\rho}(\tau) = (\prod_t x_t)^{\frac 1T}$, effectively discarding entire trajectories that have drifted significantly from the target distribution. The reformulated actor loss replaces continuous importance weights with these dual-level discrete masks: $$\begin{equation}
    \mathcal{L}_{actor} = - \mathbb{E}_{\tau \sim \pi_{\theta_\text{vllm}}} \left[ \mathbb{I}(x_t) \cdot \mathbb{I}(\bar{\rho}(\tau)) \cdot \log \pi_\theta(a_t|s_t) \cdot \hat{A}_t \right].
\end{equation}$$

By treating valid samples as effectively on-policy, this objective substantially reduces gradient variance for long-horizon reasoning tasks under a trust-region constraint. Figure 5 presents an ablation study over approximately 5,000 training steps, where MIS-PO exhibits significantly lower noise in the actor gradient norm than PPO, indicating improved scalability. More ablations are shown in Appendix D.2.3.

To further stabilize training dynamics, we employ several techniques: **Truncation-Aware Value Bootstrapping**  to correct the ambitious reward bias introduced by context-length truncation and **Routing Confidence** monitoring to predict instability specific to MoE architectures.

#### Truncation-Aware Value Bootstrapping.

Assigning zero rewards to context-truncated trajectories conflates truncation with task failure. This ambiguity penalizes long-chain reasoning by failing to distinguish between incomplete and incorrect outcomes. To address this, we replace the zero reward with a bootstrapped value estimate of the final state, effectively treating truncation as a horizon interruption rather than a terminal failure. The modified reward for trajectory $\tau_i$ is defined as: $$\begin{align}
    \hat{R_i} &= \begin{cases} V_\phi(s_T) & \text{if the response is truncated,} \\ R_i & \text{otherwise}. \end{cases}
\end{align}$$

Empirically, this truncation-aware value bootstrapping stabilizes training even at truncation rates as high as 20%, preventing the reward degradation typically triggered by incomplete trajectories . Ablation studies confirm that this technique is particularly beneficial for competition-level benchmarks, where long-horizon reasoning makes truncation effects most prevalent.

#### Routing Confidence as a Stability Proxy.

Recent studies  bridge RL stability with MoE routing consistency. Building on this, we propose the **Routing Confidence** ($\Sigma_k$) as a proxy for stability, which is the average probability mass of activated experts. Low $\Sigma_k$ implies high routing uncertainty, which amplifies the training-inference mismatch. Through preliminary experiments, we identify a distinct stability phase transition: models with low routing confidence are brittle and require extreme stabilization (*e.g.*, Router Replay , strict on-policy updates ). In contrast, models with high routing confidence maintain robustness, enabling off-policy training without complex interventions.

#### RL Training Dynamics.

To provide a holistic view of our method, we illustrate the RL with verifiable rewards (RLVR) training dynamics and downstream evaluation improvements of Step 3.5 Flash in Figure 6. The steady rise in training rewards suggests a stable and effective learning process. Furthermore, Step 3.5 Flash achieves consistent performance gains across diverse evaluation benchmarks. Specifically, we observe substantial improvements of +3.2% on IMO-AnswerBench , +6.1% on CF-Div2-Stepfun-cpp (Appendix E.2.1: our custom CodeForces[^2] Div.2 Benchmark), +10.6% on ARC-AGI-1 , and +3.4% on $\text{HLE}_\text{text}$ .

![](images/d257216427fd02b92bd60c95a1ad82fb9258ae5bfdf42e950d2b5786d1357b2e.webp)

Figure 6: **RL training dynamics and cross-domain improvements of Step 3.5 Flash.** RL drives steady reward growth (left) and delivers consistent accuracy boosts across multiple benchmarks (right).

### 5.2.2 Reward System

We decouple the RL framework into RL with verifiable rewards (RLVR ) and RL with non-verifiable rewards (e.g., RLHF  ), each supported by a distinct reward tailored to its supervision characteristics.

#### Verifiable Rewards.

For RLVR, each prompt is paired with a task-specific verifier that outputs a reward. The rule-based checkers are used for logic, instruction following, and code, while model-based verifiers are employed for STEM tasks. In ablation studies over 450 RL training steps on our internal model, using model-based verifiers for STEM tasks outperforms direct vanilla math-verify by an average of 2.0%; additional details are provided in Appendix D.2.2.

#### Non-Verifiable Reward.

We address non-verifiable tasks using a pairwise generative reward model (GenRM ) that benchmarks responses against a fixed reference. GenRM is a reasoning model that outputs a confidence score indicating the likelihood of a response winning. This score is subsequently converted into a Bradley–Terry win rate  to serve as the reward signal. Length control is modeled within GenRM as a confidence score penalty and propagated to the win-rate reward, effectively suppressing excessive length growth during RL training. We further ensure robustness by assigning zero reward to responses with fabricated citations, overconfident claims, or language inconsistencies.

#### Agent Reward.

Search tasks are evaluated using an LLM based on entity-matching scores. For report generation, a rubric-based LLM judge evaluates the research query, rubric specifications, and candidate reports, producing ternary judgments (*satisfied*, *partially satisfied*, *unsatisfied*) . As the intermediate category often misaligns with expert preferences, we map the outputs to asymmetric binary rewards, yielding clearer learning signals and faster convergence toward expert-aligned behaviors.

#### GenRM Training and MetaRM.

We initialize the GenRM by fine-tuning our SFT model with RM-specific prompts. For RL training, we use curated pairwise preference data with a logsigmoid loss similar to the scalar reward model formulation. To improve the robustness of GenRM, we penalize responses exhibiting spurious reasoning (*i.e.*, correct preference derived from flawed logic) by integrating MetaRM, an additional verifier that reduces the training reward when such patterns are detected. In ablation studies spanning 200 RL training steps on our internal model, MetaRM-augmented GenRM outperforms vanilla GenRM by 0.5% - 3% on every benchmark.

### 5.2.3 Hyper-Parameters

For rollout, we set both the sampling temperature and top-$p$ to 1.0 with a maximum sequence length of 128k tokens. Per generation, we sample 256 unique prompts with 16 responses each for reasoning tasks, 512 unique prompts with 8 responses each for human preference tasks, and 128 unique prompts with 8 responses each for tool-use tasks. After rollout, completed samples are partitioned into mini-batches and used for training over a single epoch, with 4 mini-batches for the actor and 12 mini-batches for the critic. Optimization is performed using the Muon optimizer with a weight decay of 0.1. The actor is trained with a learning rate of $2 \times 10^{-6}$ and 20 warmup steps, while the critic uses a learning rate of $5 \times 10^{-6}$ with 50 warmup steps. Following ORZ , we set both $\gamma$ and $\lambda$ to 1. We further adopt an unbiased KL loss  with a coefficient of 0.001 in the final stage. For Equation (2), the token-level and trajectory-level masking bounds are set to $[0.5, 2]$ and $[0.996, 1.001]$, respectively.

## 5.3 Data Synthesis & Curation

We construct a diverse and difficulty-balanced prompt pool by aggregating open-source data, synthetic generations, and user trajectories. A unified synthesis and curation pipeline is applied, combining strict global filtering with domain-specific refinement to maximize reasoning density. Data quality is ensured through a hybrid of rule-based heuristics and model-based fidelity checks. The resulting dataset contains 871k samples (7.23B tokens), with detailed statistics summarized in Table 3.

| **Domain**   | **Num Samples** | **Tokens** | **Corpus Contribution** |
|:-------------|----------------:|-----------:|------------------------:|
| Math         |           68055 |      0.98B |                  11.19% |
| Code         |           86421 |      1.23B |                  21.10% |
| STEM         |          120399 |      0.55B |                   6.31% |
| Logic        |           93323 |      0.81B |                  13.87% |
| General      |          314495 |      0.80B |                   9.16% |
| Code Agent   |           37240 |      0.90B |                  17.70% |
| Tool-use     |          114507 |      0.76B |                   8.72% |
| Search Agent |           20256 |      0.50B |                   8.75% |
| Long Context |           15565 |      0.70B |                   4.00% |
| Total        |          870687 |      7.23B |                 100.00% |

Table 3: Data Statistics of first-stage SFT.

### 5.3.1 General and Reasoning

Our training corpus aggregates community prompts, expert responses, and synthetic data from diverse open-source, including **Mathematics** , **Coding** , and **Science and Open-ended QA** . To maximize reasoning density, we employ a unified pipeline that couples strict global filtering with domain-specific refinement, enforcing quality via a hybrid of rule-based heuristics and model-based fidelity checks. Specifically, in mathematics, we ensure numerical stability through specialist-guided rejection sampling and synthetic large-number arithmetic. For programming, we prioritize offline executability by selecting rigorous algorithmic challenges while strictly purging RAG-related hallucinations. In particular, we mitigate the model’s tendency to falsely claim access to external search engines or pretend to retrieve online solutions. Furthermore, we restrict scientific data to unambiguous questions with unique, determinable solutions.

To enable generalization across practical scenarios, we expand open-source checkers[^3] and augment samples with several real-world constraints. In parallel, we collect general prompts from open-source, synthetic, and user trajectories to form a diverse, difficulty-balanced pool. This process yields a high-fidelity dataset comprising millions of samples at the billion-token scale.

### 5.3.2 Generalized Tool Learning

We propose an execution-driven data generation framework for learning reliable tool-use behaviors in intelligent agents, addressing key limitations of existing synthetic pipelines such as data inconsistency, lack of verifiability, and model hallucinations. Instead of relying on random exploration  or model-based simulation , our approach decomposes tool-use behavior into atomic intents and models them using a finite state machine (FSM), explicitly separating abstract tool-call logic from parameterized execution constraints. Data is generated through a sample–execute–verify loop with rejection sampling, where all candidate trajectories are executed in real environments and validated by deterministic feedback, ensuring fidelity and eliminating hallucinated behaviors. By compositionally combining atomic intents, the framework supports scalable generation of complex, controllable tool-use scenarios. Using this paradigm, we construct over 100K high-quality trajectories totaling billions of tokens, providing precise supervision for tool-based planning, reasoning, and execution.

### 5.3.3 Code Agents

Code agents can self-improve through a closed-loop intervention between verifiable **environment construction** and **solution generation**, where executable feedback continuously refines both capabilities. We treat environment construction as a first-class capability alongside bug fixing and feature implementation, synthesizing it under verifiable reward signals. To this end, we develop a specialized agentic pipeline evolved from the SWE-factory  framework, incorporating a cross-task memory pool that retrieves historical build successes as few-shot demonstrations and a loop-detection mechanism to prevent redundant exploration. This pipeline achieves a 40% environment-building success rate, forming a positive feedback loop for model self-evolution through dense supervision from construction trajectories, including shell commands and error recovery. To further improve signal quality, we normalize environment construction trajectories by abstracting and masking transient failures and redundant execution patterns that do not contribute to the final resolution. The bootstrapped environments function as dynamic testbeds, leveraging execution feedback and unit tests to generate high-quality synthetic data and reward signals for continuous alignment. Empirically, we observe a bidirectional transfer: construction expertise accelerates coding performance, while coding within these environments further improves construction accuracy, as shown in DockSmith . Leveraging this evolution pipeline, we curate 50k verified environments spanning over 15k GitHub repositories and more than 20 programming languages. This diverse collection captures a broad spectrum of real-world scenarios, providing a robust foundation for training generalist code agents. Furthermore, we incorporate several prominent open-source environments, including SWE-smith , SWE-Gym , R2E-Gym , SWE-rebench , and SETA .

### 5.3.4 Search and Research Agents

To facilitate advanced information-seeking, our pipeline integrates graph-based and multi-document synthesis to enforce multi-hop reasoning. By performing topological expansions on knowledge graphs (*e.g.*, Wikidata5m ) and simulating cross-website browsing trajectories, we generate data that reflects real-world research complexity. Crucially, to guarantee the necessity of external retrieval, we validate generated queries against DeepSeek-R1 , systematically excluding instances solvable by this strong reasoning model without tool interaction. The resulting trajectories are refined through a structured report generation pipeline  that enforces rigorous instruction compliance and structural integrity. Specifically, we enforce strict adherence to preset research plans, discarding any trajectories that deviate from the structure. Subsequently, valid outputs undergo iterative cleaning via model-based judgers and heuristic rules to resolve fine-grained issues such as informal writing, temporal hallucinations, and mixed-language artifacts. This end-to-end approach achieves industry-leading performance on the <span class="smallcaps">ResearchRubrics</span>  benchmark.

## 5.4 Agent Infrastructure

#### Reasoning with Tool-Use Template Design.

To effectively integrate reasoning and agentic capabilities into a single foundation model, it is crucial to determine the appropriate templates for the thinking process and tool usage. Regarding the reasoning template, we evaluate three management strategies. The approach of discarding reasoning history at every turn , while incentivizing independent generation, leads to task failure in long-horizon tasks(*e.g.*, coding sessions exceeding 100 turns). Conversely, retaining the full reasoning history incurs prohibitive context consumption, which rapidly saturates the model’s capacity and blocks subsequent tool invocations. To resolve this, we adopt a selective retention strategy: preserving reasoning traces exclusively for the tool-use trajectory triggered by the most recent user instruction. This design achieves an optimal trade-off between reasoning coherence and context efficiency, a practice aligned with recent frontier models . Regarding the tool-use template, we compared the prevalent JSON and XML formats. The rigid syntax of JSON, including escape sequences and delimiters, frequently induces parsing errors in small, under-trained models. In contrast, the XML format allows for flat string output with significantly lower grammatical overhead. Therefore, we select the XML format to ensure robustness in complex, real-world agentic coding scenarios.

#### Scalable Code Agent Infrastructure.

Our integrated architecture focuses on scalable session management and cross-framework generalization to facilitate high-throughput agentic coding. Central to this is a proprietary Session-Router that orchestrates container lifecycles via Kubernetes and ensures interaction consistency through Tmux. This architecture supports thousands of concurrent environments with seamless state persistence, eliminating the need for manual, scaffold-specific Docker configurations. To ensure high generalization across diverse agentic workflows, we trained the model to adapt to a wide spectrum of interaction frameworks, ranging from academic standards (*e.g.*, OpenHands , SWE-agent , and Terminus-2 ) to enterprise grade protocols (*e.g.*, Kilocode , Roocode , and ClaudeCode ). By exposing the model to these varied interaction paradigms during training, we effectively prevent it from overfitting to specific pipeline patterns, ensuring it remains robust regardless of the underlying execution environment.

# 6 Evaluations

## 6.1 Pre-training Evaluations

| **Benchmark** | **\# Shots** | **Step 3.5 Flash**, **Base** | **MiMo-V2 Flash**, **Base** | **GLM-4.5**, **Base** | **DeepSeek V3.1**, **Base** | **DeepSeek V3.2**, **Exp Base** | **Kimi-K2**, **Base** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| \# Activated Params | \- | <span style="color: glm_text">**11B**</span> | 15B | 32B | 37B | 37B | 32B |
| \# Total Params | \- | <span style="color: glm_text">**196B**</span> | 309B | 355B | 671B | 671B | 1043B |
| <span class="smallcaps">**General**</span> |  |  |  |  |  |  |  |
| BBH | 3-shot | <span style="color: glm_text">**88.2**</span> | 88.5 | 86.2 | 88.2$\dagger$ | 88.7$\dagger$ | **88.7** |
| MMLU | 5-shot | <span style="color: glm_text">**85.8**</span> | 86.7 | 86.1 | 87.4$\dagger$ | **87.8**$\dagger$ | 87.8 |
| MMLU-Redux | 5-shot | <span style="color: glm_text">**89.2**</span> | **90.6** | \- | 90.0$\dagger$ | 90.4$\dagger$ | 90.2 |
| MMLU-Pro | 5-shot | <span style="color: glm_text">**62.3**</span> | **73.2** | \- | 58.8$\dagger$ | 62.1$\dagger$ | 69.2 |
| HellaSwag | 10-shot | <span style="color: glm_text">**90.2**</span> | 88.5 | 87.1 | 89.2$\dagger$ | 89.4$\dagger$ | **94.6** |
| WinoGrande | 5-shot | <span style="color: glm_text">**79.1**</span> | 83.8 | \- | **85.9**$\dagger$ | 85.6$\dagger$ | 85.3 |
| GPQA | 5-shot | <span style="color: glm_text">**41.7**</span> | 43.5\* | 33.5\* | 43.1\* | 37.3\* | 43.1\* |
| SuperGPQA | 5-shot | <span style="color: glm_text">**41.0**</span> | 41.1 | \- | 42.3$\dagger$ | 43.6$\dagger$ | **44.7** |
| SimpleQA | 5-shot | <span style="color: glm_text">**31.6**</span> | 20.6 | 30.0 | 26.3$\dagger$ | 27.0$\dagger$ | **35.3** |
| <span class="smallcaps">**Mathematics**</span> |  |  |  |  |  |  |  |
| GSM8K | 8-shot | <span style="color: glm_text">**88.2**</span> | **92.3** | 87.6 | 91.4$\dagger$ | 91.1$\dagger$ | 92.1 |
| MATH | 4-shot | <span style="color: glm_text">**66.8**</span> | **71.0** | 62.6 | 62.6$\dagger$ | 62.5$\dagger$ | 70.2 |
| <span class="smallcaps">**Code**</span> |  |  |  |  |  |  |  |
| HumanEval | 3-shot | <span style="color: glm_text">**81.1**</span> | 77.4\* | 79.8\* | 72.5\* | 67.7\* | **84.8**\* |
| MBPP | 3-shot | <span style="color: glm_text">**79.4**</span> | 81.0\* | 81.6\* | 74.6\* | 75.6\* | **89.0**\* |
| HumanEval+ | 0-shot | <span style="color: glm_text">**72.0**</span> | 70.7 | \- | 64.6$\dagger$ | 67.7$\dagger$ | \- |
| MBPP+ | 0-shot | <span style="color: glm_text">**70.6**</span> | 71.4 | \- | **72.2**$\dagger$ | 69.8$\dagger$ | \- |
| MultiPL-E HumanEval | 0-shot | <span style="color: glm_text">**67.7**</span> | 59.5 | \- | 45.9$\dagger$ | 45.7$\dagger$ | 60.5 |
| MultiPL-E MBPP | 0-shot | <span style="color: glm_text">**58.0**</span> | 56.7 | \- | 52.5$\dagger$ | 50.6$\dagger$ | **58.8** |
| <span class="smallcaps">**Chinese**</span> |  |  |  |  |  |  |  |
| C-EVAL | 5-shot | <span style="color: glm_text">**89.6**</span> | 87.9 | 86.9 | 90.0$\dagger$ | 91.0$\dagger$ | **92.5** |
| CMMLU | 5-shot | <span style="color: glm_text">**88.9**</span> | 87.4 | \- | 88.8$\dagger$ | 88.9$\dagger$ | **90.9** |
| C-SimpleQA | 5-shot | <span style="color: glm_text">**63.2**</span> | 61.5 | 70.1 | 70.9$\dagger$ | 68.0$\dagger$ | **77.6** |

#### Evaluation Setup.

We evaluate Step 3.5 Flash on a series of benchmarks, encompassing various capabilities: (1) General language understanding and reasoning, including BBH , MMLU , MMLU-Redux , MMLU-Pro , HellaSwag , WinoGrande , GPQA , SuperGPQA , and SimpleQA . (2) Mathematics reasoning, including GSM8K  and MATH . (3) Coding, including HumanEval , MBPP , HumanEval+, MBPP+  and MultiPL-E . (4) Chinese understanding, including C-Eval , CMMLU , and C-SimpleQA .

#### Evaluation Results.

Table 4 summarizes the pre-training evaluation of Step 3.5 Flash across general reasoning, mathematics, code, and Chinese benchmarks. Despite activating only 11B parameters (196B total), Step 3.5 Flash remains broadly competitive with substantially larger sparse baselines (15–37B activated; 309–1043B total), demonstrating a strong accuracy–efficiency trade-off. On core general benchmarks, Step 3.5 Flash achieves 88.2 on BBH (within 0.5 of the best) and 85.8 on MMLU. Notably, Step 3.5 Flash reaches 31.6 on SimpleQA, outperforming DeepSeek-V3.2-Exp Base (27.0) while using only 196B total parameters versus 671B (i.e., $\sim$3.4$\times$ total parameters), highlighting stronger capability density per parameter budget. Step 3.5 Flash further demonstrates strong coding capabilities, including 81.1 on HumanEval, 67.7 on MultiPL-E HumanEval and 58.0 on MultiPL-E MBPP. Overall, these results show that Step 3.5 Flash delivers high strong performance per activated compute, providing a solid foundation for downstream reasoning and agentic post-training.

## 6.2 Post-training Evaluations

We evaluate Step 3.5 Flash on representative benchmarks, including the reasoning oritend HLE (text subset) , MMLU-Pro , GPQA-Diamond , AIME2025 , HMMT , IMO-AnswerBench ; the coding related LiveCodeBench-v6 (2024.08-2025.05) , CF-Div2-Stepfun[^4], SWE-Bench Verified  and SWE-Bench Multilingual ; the agent series $\tau^2$-Bench , Terminal-Bench 2.0 , GAIA , BrowseComp , xbench-DeepSearch , BrowseComp-zh , and <span class="smallcaps">ResearchRubrics</span> ; the general related ArenaHard v2 , IFBench  and MultiChallenge ; and the long-context related LongBench v2 , MRCR  [^5], FRAMES  and RepoQA .

We further investigate the test-time scaling properties of Step 3.5 Flash on reasoning, general, and long-context benchmarks by adopting the **Parallel Coordinated Reasoning (PaCoRe)** paradigm . Leveraging Step 3.5 Flash’s extreme inference efficiency, this approach decouples reasoning capacity from context limitations by launching parallel reasoning trajectories and synthesizing their insights into higher-fidelity solutions via multi round coordination. Specifically, we employ a multi-round PaCoRe trajectory configuration as $\vec{K} = [4,4,4,4]$, yielding significant gains across benchmarks.

We maintain a maximum sequence length of 256k, using the default decoding configuration with decoding temperature and top-p of 1.0. And we apply YaRN  with a scaling factor of 2.0 on top of the original 128k positional embeddings, restricting it to full-attention layers only. We report pass@1 accuracy for all approaches based on average performance of multiple independent generations per problem: 64 for AIME 2025, HMMT 2025 Feb., and HMMT 2025 Nov.; 8 for IMO-AnswerBench, LiveCodeBench, GPQA-Diamond, and MultiChallenge; 1 for HLE and 4 runs for all other benchmarks. More details are provided in Appendix E.

#### Evaluation Results.

Table 5 presents a comprehensive comparison of Step 3.5 Flash against a broad set of strong baselines across reasoning, code agents, general agents, long-context understanding, and general capability benchmarks. Despite activating only 11B parameters (196B total), Step 3.5 Flash demonstrates strong performance across a wide range of tasks, particularly excelling on reasoning-intensive benchmarks such as AIME 2025, HMMT 2025 Feb., HMMT 2025 Nov., IMO-AnswerBench, and LiveCodeBench-v6. It consistently outperforms open-source models with larger parameter counts and achieves performance on par with frontier models such as GPT-5.2 xHigh and Gemini 3.0 Pro. Notably, Step 3.5 Flash achieves strong results on agentic evaluations, including SWE-Bench Verified, Terminal-Bench 2.0, BrowseComp (with Context Manager), GAIA, and $\tau^2$-Bench, highlighting robust tool-use and long-horizon decision-making capabilities.

l\|SS ccccc\|ccc **Benchmark** &

, \[0.0em\] Step 3.5 Flash, \[0.2em\]

|             |            |
|:------------|:-----------|
| **Vanilla** | **PaCoRe** |

Table 5: Comparison between Step 3.5 Flash and closed/open models. \* denotes cases where the original score was unavailable or inferior to our reproduced result; we therefore report results evaluated under the same test conditions as Step 3.5 Flash for fair comparison. $\dagger$ indicates scores quoted from non-official sources, including technical reports, or independent evaluation platforms. Our evaluation on HLE focuses on the text-only subset. BrowseComp (w. Ctx Manage) denotes the evaluation of BrowseComp with a Context Management enabled.

& **MiniMax**, **M2.1** & **MiMo V2**, **Flash** & **GLM**, **4.7** & **DeepSeek**, **V3.2** & ****Kimi K2.5**** & **Gemini**, **3.0 Pro** & **Claude**, **Opus**, **4.5** & **GPT-5.2**, **xHigh**\
\# Activated params & <span style="color: glm_text">**11B**</span> & 10B & 15B & 32B & 37B & 32B & - & - & -\
\# Total params & <span style="color: glm_text">**196B**</span> & 230B & 309B & 355B & 671B & 1T & - & - & -\
<span class="smallcaps">**Reasoning**</span>\
AIME 2025 & <span style="color: glm_text">**97.3**</span> & <span style="color: glm_text">**99.9**</span> & 83.0 & 95.1\* & 95.7 & 93.1 & 96.1 & 95.0 & 92.8 & **100.0**\
HMMT 2025 Feb. & <span style="color: glm_text">**98.4**</span> & <span style="color: glm_text">**100.0**</span> & 71.0\* & 95.4\* & 97.1 & 92.5 & 95.4 & 97.5$\dagger$ & 92.9$\dagger$ & **99.4**\
HMMT 2025 Nov. & <span style="color: glm_text">**94.0**</span> & <span style="color: glm_text">**97.8**</span> & 74.3\* & 91.0\* & 93.5 & 90.2 & 91.1 & 94.5$\dagger$ & 91.7\* & **97.1**\*\
IMO-AnswerBench & <span style="color: glm_text">**85.4**</span> & <span style="color: glm_text">**88.8**</span> & 60.4\* & 80.9\* & 82.0 & 78.3 & 81.8 & 83.3$\dagger$ & 84.0$\dagger$ & **86.3**$\dagger$\
LiveCodeBench-v6 & <span style="color: glm_text">**86.4**</span> & <span style="color: glm_text">**88.9**</span> & 75.4\* & 81.6\* & 84.9 & 83.3 & 85.0 & **90.7**$\dagger$ & 84.8$\dagger$ & 87.7$\dagger$\
CF-Div2-Stepfun-cpp & <span style="color: glm_text">**86.1**</span> & <span style="color: glm_text">**93.3**</span> & 59.0\* & 46.9\* & 74.1\* & 81.6\* & 73.6\* & 83.5\* & 72.2\* & -\
MMLU-Pro & <span style="color: glm_text">**84.4**</span> & <span style="color: glm_text">**84.8**</span> & 88.0 & 84.9 & 84.3 & 85.0 & 87.1 & **90.1**$\dagger$ & 89.5$\dagger$ & 87.4$\dagger$\
GPQA-Diamond & <span style="color: glm_text">**83.5**</span> & <span style="color: glm_text">**85.0**</span> & 83.0 & 84.1\* & 85.7 & 82.4 & 87.6 & 91.9 & 87.0 & **92.4**\
$\text{HLE}_\text{text}$ & <span style="color: glm_text">**23.1**</span> & <span style="color: glm_text">**27.9**</span> & 22.2 & 22.1 & 24.8 & 25.1 & 31.5 & **37.7**$\dagger$ & 30.8$\dagger$ & 35.5$\dagger$\

<span class="smallcaps">**Code Agent**</span>\
SWE Verified & <span style="color: glm_text">**74.4**</span> & <span style="color: glm_text">**-**</span> & 74.0 & 73.4 & 73.8 & 73.1 & 76.8 & 76.2 & **80.9** & 80.0\
SWE Multilingual & <span style="color: glm_text">**67.4**</span> & <span style="color: glm_text">**-**</span> & 72.5 & 71.7 & 66.7 & 70.2 & 73.0 & 65.0$\dagger$ & **77.5**$\dagger$ & 72.0$\dagger$\
Terminal-Bench 2.0 & <span style="color: glm_text">**51.0**</span> & <span style="color: glm_text">**-**</span> & 47.9 & 38.5 & 41.0 & 46.4 & 50.8 & 56.9$\dagger$ & **59.3**$\dagger$ & 54.0$\dagger$\

<span class="smallcaps">**General Agent**</span>\
BrowseComp & <span style="color: glm_text">**51.6**</span> & <span style="color: glm_text">**-**</span> & 47.4 & 45.4 & 52.0 & 51.4 & **60.6** & 37.8$\dagger$ & 37.0$\dagger$ & -\
BrowseComp (w. Ctx Manage) & <span style="color: glm_text">**69.0**</span> & <span style="color: glm_text">**-**</span> & 62.0 & 58.3 & 67.5 & 67.6 & **74.9** & 59.2$\dagger$ & 57.8$\dagger$ & 65.8\
BrowseComp-ZH & <span style="color: glm_text">**66.9**</span> & <span style="color: glm_text">**-**</span> & 47.8\* & 51.2\* & 66.6 & 65.0 & 62.3\* & 66.8\* & 62.4\* & **76.1\***\
GAIA & <span style="color: glm_text">**84.5**</span> & <span style="color: glm_text">**-**</span> & 64.3\* & 78.2\* & 61.9\* & 75.1\* & 75.9\* & 76.6\* & 76.1\* & 83.5\*\
xbench-DeepSearch-2505 & <span style="color: glm_text">**83.7**</span> & <span style="color: glm_text">**-**</span> & 68.7\* & 69.3\* & 72.0\* & 78.0\* & 76.7\* & 78.3\* & 77.0\* & 83.0\*\
xbench-DeepSearch-2510 & <span style="color: glm_text">**56.3**</span> & <span style="color: glm_text">**-**</span> & 43.0\* & 44.0\* & 52.3\* & 55.7\* & 40.0$\dagger$ & 57.7\* & 59.3\* & **67.0\***\
<span class="smallcaps">ResearchRubrics</span>& <span style="color: glm_text">**65.3**</span> & <span style="color: glm_text">**-**</span> & 60.2\* & 54.3\* & 62.0\* & 55.8\* & 59.5\* & 50.1\* & 61.6\* & 57.8\*\
$\tau^2$-Bench & <span style="color: glm_text">**88.2**</span> & <span style="color: glm_text">**-**</span> & 86.6\* & 84.1\* & 87.4 & 85.2\* & 85.4\* & 90.7 & **92.5** & 85.5\*\
<span class="smallcaps">**General**</span>\
Arena-Hard-v2.0 & <span style="color: glm_text">**74.0**</span> & <span style="color: glm_text">**93.1**</span> & 63.1\* & 68.2\* & 73.1\* & 66.0\* & **85.8**\* & 81.7$\dagger$ & 76.7$\dagger$ & 80.6$\dagger$\
MultiChallenge & <span style="color: glm_text">**55.7**</span> & <span style="color: glm_text">**60.8**</span> & 50.5\* & 44.3\* & 67.8\* & 57.1\* & **73.6**\* & 71.8\* & 65.8\* & 71.9\*\
IFBench & <span style="color: glm_text">**67.4**</span> & <span style="color: glm_text">**56.8**</span> & 70.0 & 64.0$\dagger$ & 68.0$\dagger$ & 61.0$\dagger$ & 72.8\* & 70.4$\dagger$ & 58.0$\dagger$ & **75.4**$\dagger$\
<span class="smallcaps">**Long Context**</span>\
LongBench v2 & <span style="color: glm_text">**57.5**</span> & <span style="color: glm_text">**62.0**</span> & 53.9\* & 60.6$\dagger$ & 59.1\* & 58.4$\dagger$ & 61.0 & **70.0**\* & 67.8\* & 62.4\*\
MRCR-8needle & <span style="color: glm_text">**28.8**</span> & <span style="color: glm_text">**26.3**</span> & 20.0$\dagger$ & 19.9$\dagger$ & 25.4$\dagger$ & 27.2$\dagger$ & 36.5\* & 73.0$\dagger$ & 54.0\* & **88.2\***\
FRAMES-Oracle & <span style="color: glm_text">**76.5**</span> & <span style="color: glm_text">**77.2**</span> & 76.5\* & 78.0\* & 75.1\* & 80.1\* & 77.4\* & 79.7\* & 85.8\* & **87.3\***\
RepoQA & <span style="color: glm_text">**88.5**</span> & <span style="color: glm_text">**88.7**</span> & 88.2\* & 91.2\* & 89.5\* & 91.9\* & 89.8\* & 91.5\* & **95.7\*** & 93.8\*\

# 7 Limitations

#### Token Efficiency.

Step 3.5 Flash achieves frontier-level intelligence but currently requires longer generation trajectories than Gemini 3.0 Pro to reach comparable quality. Next step we will prune and compress the thinking for better efficiency while maintaining the same competitive performance.

#### Efficient Universal Mastery.

We aim to unify generalist versatility with deep domain expertise. To achieve this efficiently, we are advancing variants of on-policy distillation, allowing the model to internalize expert behaviors with higher sample efficiency.

#### RL for Open-World Agentic Tasks.

While Step 3.5 Flash demonstrates competitive performance on academic agentic benchmarks, the next frontier of agentic AI necessitates the application of RL to intricate, expert-level tasks found in professional work, advanced engineering, and scientific research. Solving these challenges is a prerequisite for deploying agents capable of genuine autonomy.

#### Operational Scope and Constraints.

Step 3.5 Flash is tailored for coding and work-centric tasks, but may experience reduced stability during distribution shifts. This typically occurs in highly specialized domains or long-horizon, multi-turn dialogues, where the model may exhibit repetitive reasoning, mixed-language outputs, or inconsistencies in time and identity awareness.

# Contributors

The listing of authors is in alphabetical order based on their first names.

4 Ailin Huang\
Ang Li\
Aobo Kong\
Bin Wang\
Binxing Jiao\
Bo Dong\
Bojun Wang\
Boyu Chen\
Brian Li\
Buyun Ma\
Chang Su\
Changxin Miao\
Changyi Wan\
Chao Lou\
Chen Hu\
Chen Xu\
Chenfeng Yu\
Chengting Feng\
Chengyuan Yao\
Chunrui Han\
Dan Ma\
Dapeng Shi\
Daxin Jiang\
Dehua Ma\
Deshan Sun\
Di Qi\
Enle Liu\
Fajie Zhang\
Fanqi Wan\
Guanzhe Huang\
Gulin Yan\
Guoliang Cao\
Guopeng Li\
Han Cheng\
Hangyu Guo\
Hanshan Zhang\
Hao Nie\
Haonan Jia\
Haoran Lv\
Hebin Zhou\
Hekun Lv\
Heng Wang\
Heung-Yeung Shum\
Hongbo Huang\
Hongbo Peng\
Hongyu Zhou\
Hongyuan Wang\
Houyong Chen\
Huangxi Zhu\
Huimin Wu\
Huiyong Guo\
Jia Wang\
Jian Zhou\
Jianjian Sun\
Jiaoren Wu\
Jiaran Zhang\
Jiashu Lv\
Jiashuo Liu\
Jiawen Luo\
Jiayi Fu\
Jiayu Liu\
Jie Cheng\
Jie Luo\
Jie Yang\
Jie Zhou\
Jieyi Hou\
Jing Bai\
Jingcheng Hu\
Jingjing Xie\
Jingwei Wu\
Jingyang Zhang\
Jishi Zhou\
Junfeng Liu\
Junzhe Lin\
Ka Man Lo\
Kai Liang\
Kaibo Liu\
Kaijun Tan\
Kaiwen Yan\
Kaixiang Li\
Kang An\
Kangheng Lin\
Lei Yang\
Liang Lv\
Liang Zhao\
Liangyu Chen\
Lieyu Shi\
Liguo Tan\
Lin Lin\
Lina Chen\
Luck Ma\
Mengqiang Ren\
Michael Li\
Ming Li\
Mingliang Li\
Mingming Zhang\
Mingrui Chen\
Mitt Huang\
Na Wang\
Peng Liu\
Qi Han\
Qian Zhao\
Qinglin He\
Qinxin Du\
Qiuping Wu\
Quan Sun\
Rongqiu Yang\
Ruihang Miao\
Ruixin Han\
Ruosi Wan\
Ruyan Guo\
Shan Wang\
Shaoliang Pang\
Shaowen Yang\
Shengjie Fan\
Shijie Shang\
Shiliang Yang\
Shiwei Li\
Shuangshuang Tian\
Siqi Liu\
Siye Wu\
Siyu Chen\
Song Yuan\
Tiancheng Cao\
Tianchi Yue\
Tianhao Cheng\
Tianning Li\
Tingdan Luo\
Wang You\
Wei Ji\
Wei Yuan\
Wei Zhang\
Weibo Wu\
Weihao Xie\
Wen Sun\
Wenjin Deng\
Wenzhen Zheng\
Wuxun Xie\
Xiangfeng Wang\
Xiangwen Kong\
Xiangyu Liu\
Xiangyu Zhang\
Xiaobo Yang\
Xiaojia Liu\
Xiaolan Yuan\
Xiaoran Jiao\
Xiaoxiao Ren\
Xiaoyun Zhang\
Xin Li\
Xin Liu\
Xin Wu\
Xing Chen\
Xingping Yang\
Xinran Wang\
Xu Zhao\
Xuan He\
Xuanti Feng\
Xuedan Cai\
Xuqiang Zhou\
Yanbo Yu\
Yang Li\
Yang Xu\
Yanlin Lai\
Yanming Xu\
Yaoyu Wang\
Yeqing Shen\
Yibo Zhu\
Yichen Lv\
Yicheng Cao\
Yifeng Gong\
Yijing Yang\
Yikun Yang\
Yin Zhao\
Yingxiu Zhao\
Yinmin Zhang\
Yitong Zhang\
Yixuan Zhang\
Yiyang Chen\
Yongchi Zhao\
Yongshen Long\
Yongyao Wang\
Yousong Guan\
Yu Zhou\
Yuang Peng\
Yuanhao Ding\
Yuantao Fan\
Yuanwei Lu\
Yuanzhen Yang\
Yuchu Luo\
Yudi Zhao\
Yue Peng\
Yueqiang Lin\
Yufan Lu\
Yuling Zhao\
Yunzhou Ju\
Yurong Zhang\
Yusheng Li\
Yuxiang Yang\
Yuyang Chen\
Yuzhu Cai\
Zejia Weng\
Zetao Hong\
Zexi Li\
Zhe Xie\
Zheng Ge\
Zheng Gong\
Zheng Zeng\
Zhenyi Lu\
Zhewei Huang\
Zhichao Chang\
Zhiguo Huang\
Zhiheng Hu\
Zidong Yang\
Zili Wang\
Ziqi Ren\
Zixin Zhang\
Zixuan Wang\

**Appendix**

# A Architecture Details

Table 6 summarizes key architecture hyper-parameters of Step 3.5 Flash.

| **Hyper-Parameter** | **Value** |
|:---|:--:|
| <span class="smallcaps">**Backbone**</span> |  |
| Vocabulary size ($V$) | 128,896 |
| Model width ($d_{\text{model}}$) | 4096 |
| Transformer blocks | 45 (3 dense + 42 MoE) |
| <span class="smallcaps">**MoE FFN**</span> |  |
| Experts per MoE block | 288 + 1 shared |
| Routing | top-$k=8$ |
| Dense FFN hidden size | 11,264 |
| MoE expert hidden size | 1,280 |
| <span class="smallcaps">**Attention**</span> |  |
| Hybrid block structure | 3 SWA blocks + 1 full attention block |
| SWA window size | 512 |
| KV heads (GQA) | 8 |
| Query heads (full / SWA) | 64 / 96 |
| Gate Type | head-wise on output |
| Head dimension | 128 |
| RoPE $\theta$ | 10,000 |
| RoPE dims (full / SWA) | 64 / 128 |
| <span class="smallcaps">**Multi-Token Prediction**</span> |  |
| MTP blocks | 3 (Dense SWA) |
| <span class="smallcaps">**Parameter Counts**</span> |  |
| Total params (backbone) | 196B |
| Activated params / token (backbone) | 11B |
| Total params (with MTP3) | 198B |
| Activated params / token (with MTP3) | 13B |

Table 6: Key architecture hyper-parameters of Step 3.5 Flash. “Activated params” are reported per token and exclude embedding/output matrices.

## A.1 Head-wise Gated Attention

Each attention head is assigned a lightweight, input-dependent scalar gate, allowing the model to dynamically modulate information flow across the hybrid layout with negligible computational overhead.

Formally, for a (single) head of dimension $d$, let $\boldsymbol{q}_i,\boldsymbol{k}_j,\boldsymbol{v}_j\in\mathbb{R}^{d}$ denote the query vector at position $i$ and the key and value vectors at position $j$, the scaled dot-product scores $s$, the corresponding attention weights $\alpha$ and the outputs $\boldsymbol{y}$ are computed as follows: $$\begin{equation}

s_{i,j} = \langle \boldsymbol{q}_i,\boldsymbol{k}_j\rangle/\sqrt{d},
\qquad
Z_i = \sum_{j'} \exp(s_{i,j'}),
\qquad
\alpha_{i,j} = \exp(s_{i,j})/Z_i,
\qquad
\boldsymbol{y}_i = \sum_j \alpha_{i,j}\,\boldsymbol{v}_j .
\end{equation}$$ Given the input representation $\boldsymbol{x}_i$ at position $i$, we compute a head-wise gate $g_i$ to modulate the head output: $$\begin{equation}

    g_i = \sigma(\boldsymbol{w}_{gate}^\top \boldsymbol{x}_i),
    \qquad
    o^{\mathrm{gate}}_{i} = g_i\,\boldsymbol{y}_i,
\end{equation}$$ where $\sigma(\cdot)$ is the sigmoid function and $\boldsymbol{w}_{gate}$ is a learnable vector.

Head-wise gated attention can be viewed as introducing an *input-dependent sink token*  into the attention mechanism. Substituting $\sigma(g) = \frac{1}{1+\exp(-g)}$ into Equation 6, we have $$\begin{equation}
    \boldsymbol{o}^{\mathrm{gate}}_i
    = \sum_j \frac{\exp(s_{i,j})}{Z_i + e^{-g_i} Z_i} \boldsymbol{v}_j,
\end{equation}$$ where $\exp(-g_i)Z_i$ acts as an *input-dependent sink mass* in the softmax normalizer. As shown in Section 2.3, this adaptive formulation consistently outperforms fixed (input-independent) sink tokens.

## A.2 Speed Benchmark of Attention Enhancements

We conduct simulations with MTP-3 to evaluate the latency overheads of the two enhancements under an ideal workload. Table 7 presents the relative increment of theoretical FLOPs and latency. Increasing the number of query heads in SWA slightly raises the FLOPs but has less impact on latency. This is due to a query-to-$kv$ ratio of 12, which keeps SWA in the IO-bound region, even when considering MTP-3. For head-wise gating, neither FLOPs nor latency has noticeable difference because of its lightweight.

| **Backbone** | **SWA** , **Heads** | **Setting** | **Decode (FLOPs / Lat.)** | **Prefill (FLOPs / Lat.)** |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-5 (lr)6-7 |  |  | 64k | 256k | 64k | 256k |
| Step 3.5 Flash, ($S3F1$ layout) | 64 | no gate | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
|  | 96 | no gate | 1.02 / 1.01 | 1.01 / 1.00 | 1.08 / 1.06 | 1.04 / 1.03 |
|  | 64 | head-wise | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.02 | 1.00 / 1.01 |
|  | 96 | head-wise | 1.02 / 1.02 | 1.01 / 1.00 | 1.08 / 1.08 | 1.04 / 1.05 |

Table 7: Relative increment under different SWA head counts and gating strategies. The metrics are presented as FLOPs / Latency. The baseline configuration (first line) is normalized to 1.0.

| **Backbone** | **Layout** | **SWA** , **Heads** | **Decode** | **Prefill** |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|
| 4-5 (lr)6-7 |  |  | 64K | 256K | 64K | 256K |
| Step 3.5 Flash | $S3F1$ | 64 | 1.00 | 1.00 | 1.00 | 1.00 |
|  | $S3F1+$`Head` | 96 | 1.02 | 1.01 | 1.08 | 1.04 |
|  | $S1F1$ | 64 | 1.18 | 1.47 | 1.38 | 1.71 |
|  | $FFFF$ | 64 | 1.51 | 2.33 | 2.07 | 3.00 |
| Internal 30B-A3B | $S3F1$ | 32 | 1.00 | 1.00 | 1.00 | 1.00 |
|  | $S3F1+$`Head` | 48 | 1.02 | 1.01 | 1.05 | 1.02 |
|  | $S1F1$ | 32 | 1.42 | 1.74 | 1.50 | 1.80 |
|  | $FFFF$ | 32 | 2.21 | 3.16 | 2.47 | 3.34 |

Table 8: Relative FLOPs cost across different backbones and attention patterns. The head count refers to SWA heads. For each backbone, the configuration with minimum FLOPs ($S3F1$ with reduced heads) is the baseline (1.0).

## A.3 Meta Token

Recent literature has shown both theoretically and empirically that pre-pending structured metadata to pre-training sequences can improve data efficiency and accelerate convergence: by exposing high-level attributes (*e.g.*, modality, language, domain), metadata provides global cues that reduce uncertainty about the upcoming content and thus makes next-token prediction easier.

Motivated by this paradigm, we associate each training example with a metadata string $\mathbf{M}$ in a human-readable format, including content type (*e.g.*, Code, Book, Paper, Web), language (*e.g.*, EN, ZH), domain, and source. We then prepend $\mathbf{M}$ to the original token sequence $\mathbf{x}$, forming a single training sequence $\mathbf{s} = [\mathbf{M}; \mathbf{x}]$. During pre-training, the model is trained to maximize the likelihood of $\mathbf{s}$: $$\begin{equation}
\mathcal{L}_{\text{full}}(\theta)
= -\sum_{t=1}^{|\mathbf{s}|} \log P_\theta(s_t \mid \mathbf{s}_{<t}).
\end{equation}$$

After an initial phase of approximately 3.8T tokens, we keep $\mathbf{M}$ in the context but mask out its positions from the loss while continuing to predict the payload tokens: $$\begin{equation}
\mathcal{L}_{\text{mask}}(\theta)
= -\sum_{t=|\mathbf{M}|+1}^{|\mathbf{s}|} \log P_\theta(s_t \mid \mathbf{s}_{<t})
= -\sum_{t=1}^{|\mathbf{x}|} \log P_\theta(x_t \mid \mathbf{M}, \mathbf{x}_{<t}).
\end{equation}$$

We hypothesize that by this stage the model has already learned to effectively use metadata as a conditioning signal. Masking the metadata loss therefore allocates optimization pressure entirely to the payload tokens, while still benefiting from the explicit conditioning on data characteristics.

| **Hyper-Parameter**   |    **100B-A10B**    |    **30B-A3B**     |
|:----------------------|:-------------------:|:------------------:|
| Total Tokens          |        250B         |        1.4T        |
| Optimizer             |        Muon         |                    |
| Peak learning rate    | $1.31\times10^{-4}$ | $1.1\times10^{-3}$ |
| Batch-size warmup     |         \-          |  First 30B tokens  |
| Layers                |         43          |         48         |
| Dimension             |        4096         |        2048        |
| Leading Dense Layers  |          1          |         1          |
| Routed Experts        |         96          |        128         |
| Active Experts        |          4          |         8          |
| Shared Experts        |          1          |         1          |
| Load Balancing Method |      Loss Free      |                    |
| Attention module      |        GQA8         |                    |
| Sequence Length       |        4096         |                    |
| Vocab Size            |       129280        |                    |
| Batch Size            |        8192         |       16384        |
| Weight Decay          |         0.1         |                    |
| Partial RoPE          |      Disabled       |      Enabled       |
| MTP                   |       Enabled       |      Disabled      |

Table 9: Training configuration for the 100B-A10B and the 30B-A3B architecture ablation suite.

| **Layout** | **SWA** , **Heads** | **Pre-train Evaluation** |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-14 |  | **BBH** | **MMLU** | **MMLU-Redux** | **MMLU-Pro** | **SimpleQA** | **GSM8K** | **MATH** | **HumanEval** | **MBPP** | **C-EVAL** | **CMMLU** | **Avg.** |
| $FFFF$ | 32 | **66.0** | 64.5 | 69.7 | 35.7 | 7.2 | 70.0 | 39.2 | **48.8** | 53.4 | 69.7 | 70.5 | 54.1 |
| $S1F1$ | 32 | 64.1 | 64.7 | 69.8 | **37.7** | 7.5 | 70.1 | 43.9 | 47.0 | 56.2 | 69.8 | 69.8 | 54.6 |
| $S3F1$ | 32 | 61.7 | 64.2 | 69.4 | 33.7 | **8.0** | 67.4 | 41.5 | 47.6 | 56.0 | 69.5 | 70.9 | 53.6 |
| $S3F1$`+Head` | 48 | 65.3 | **65.9** | **71.0** | 37.4 | 7.5 | **72.2** | **44.5** | **48.8** | **58.6** | **70.2** | **71.0** | **55.7** |

Table 10: Pre-training evaluation results for hybrid attention layout ablations ($W{=}512$) on 30B-A3B. $F$ denotes full attention and $S$ denotes SWA; $S3F1$ indicates three $S$ and one $F$ in the hybrid layout. $S3F1$`+Head` increases the number of SWA heads from 32 to 48.

## A.4 Pre-training Ablations Details

We conduct controlled pre-training ablations to isolate the effects of (i) different hybrid attention layout and (ii) sink tokens versus head-wise gated attention.

**Hybrid attention layout.** We adopt a **30B-A3B MoE** architecture to evaluate the downstream impact of different hybrid attention layout under a fixed token budget. The training follows a strict, multi-stage pipeline: a 30B-token warmup phase, followed by 1T tokens of main pre-training, a 300B-token cooldown phase, and an additional 100B-token long-context specialization stage—totaling approximately 1.4T tokens. Supervised fine-tuning (SFT) is then performed on a 0.1× downsampled dataset. Full training details are provided in Table 9.

**Gate vs. sink (scaled setting).** We pre-train a **100B-A10B MoE** model for $\sim$250B tokens to compare sink tokens and head-wise gating under a larger-scale regime.

Pre-training results of the architectural ablations are presented in Tables 2 and 12. We employ the evaluation protocols detailed in Section 6.1. Specifically, GPQA is evaluated using 5-shot prompting, while HumanEval and MBPP utilize 3-shot prompting.

The post-training results in Table 1 are aggregated as follows:

- **Reasoning:** The average of MMLU-Pro , GPQA-Diamond , LiveCodeBench v6 , and LiveBench.

- **Math:** The average of AIME 2024 , AIME 2025 , HMMT 2025 Feb. , and CNMO 2024[^6].

- **Code:** The average of CF-Div2-Stepfun and LiveCodeBench v6 .

- **Sci:** Represented by GPQA-Diamond .

- **General:** The average of IFEval , IFBench, WildBench, Arena-Hard , and MultiChallenge .

- **LongCtx:** The average of six benchmark-level averages: (i) the average score across context lengths 8k-128k on RULER , (ii) the average score over the Short and Medium subsets of LongBench v2 , (iii) the average score across context lengths 8k-128k on HELMET , (iv) GSM-Infinite , (v) the overall score on FRAMES , and (vi) the overall score on RepoQA .

Tables 1 and 12 show that the vanilla $S3F1$ layout underperforms the full-attention baseline on general pre-training benchmarks and consistently degrades SFT quality (*e.g.*, BBH: $-4.3$; SFT Avg: $-0.7$). Increasing the number of SWA query heads substantially closes this gap (e.g., MMLU-Pro: $+3.7$; SFT Reasoning: $+0.4$), with only a minor regression on SFT Code ($-0.6$), while matching or exceeding the full-attention baseline on several metrics. Table 2 further demonstrates that head-wise gated attention yields an average improvement from 62.5 to 64.4 ($+1.9$) on the sink token metric.

# B Detail Analysis of Localized Activation Blow-up

To investigate the root cause of the localized activation blow-up, we analyze the tokens that trigger the largest expert activations across all layers, and identify two distinct large activation patterns: (1) Specific lexical items, such as special tokens and punctuation, commonly elicit large but not dramatic activations, particularly in the shallower layers. This pattern is not recognized as a failure mode by us, as there is no rapid increment and it may serve as an internal mechanism for semantic modeling . Another pattern is that (2) some high-frequency bi-grams trigger extremely large activations on the first token, which represents the failure mode we are investigating. The pattern is triggered by several factors: The frequency of a bi-gram’s occurrence is sufficiently high, and the MoE FFN is fine-grained enough, allowing an expert to specialize in that bi-gram without being regulated by the load balancing mechanism. This specialization serves as a shortcut: once the expert is activated, the output becomes deterministic, and other networks no longer influence the prediction. While finding shortcuts is a reasonable approach to minimizing loss, in a MoE model with a pre-norm architecture , there is a straightforward, pathological solution for achieving such deterministic predictions, as outlined next. The model’s final representation is the sum of the outputs from all layers, followed by a RMSNorm. This can be expressed as a combination of the outputs from the experts and the attention layers: $$\begin{equation}
\boldsymbol{h}_{\text{final}} = \text{RMSNorm}(\underbrace{\text{expert}_{\text{outlier}}}_{\boldsymbol{h}_{\text{outlier}}} + \underbrace{\sum_{l=1}^L \text{attn}_l + \sum_{\substack{l,e\\(l,e)\text{ is not a outlier}}} \text{expert}_{l,e}}_{\boldsymbol{h}_{\text{others}}}),
\end{equation}$$ where attn, MoE, expert represent the output hidden states of their respective modules, while $L$ and $E$ denote the number of layers and experts, respectively. The straightforward solution is to boundlessly enlarge $\text{expert}_{\text{outlier}}$, then $$\begin{equation}
\text{RMSNorm}(\boldsymbol{h}_{\text{final}}) = \lim_{c\rightarrow \infty}\text{RMSNorm}(c \cdot \hat{\boldsymbol{h}}_\text{outlier} + \boldsymbol{h}_{\text{others}}) = \text{RMSNorm}(\boldsymbol{h}_\text{outlier}),
\end{equation}$$ where we decouple $\boldsymbol{h}_\text{outlier}$ to the magnitude $c$ and the unit vector $\hat{\boldsymbol{h}}_\text{outlier}$ denoting the direction.

SwiGLU , the expert architecture in Step 3.5 Flash, provides a way to generate large outputs, even when the weight decay effectively suppresses the weight norms. SwiGLU is defined as follows: $$\begin{equation}
\text{SwiGLU}(\boldsymbol{x}) = \boldsymbol{W}_{\text{down}}\left(\text{SiLU}(\boldsymbol{W}_{\text{gate}}\boldsymbol{x})\cdot\boldsymbol{W}_{\text{up}}\boldsymbol{x}\right).
\end{equation}$$ We analyze the activation norms of $\boldsymbol{W}_{\text{gate}}\boldsymbol{x}$ and $\boldsymbol{W}_{\text{up}}\boldsymbol{x}$ and find no significant differences between outlier experts and normal experts. However, the element-wise product produces abnormal outputs, which have $$\begin{equation}
\|\text{SiLU}(\boldsymbol{W}_{\text{gate}}\boldsymbol{x})\|\cdot\|\boldsymbol{W}_{\text{up}}\boldsymbol{x}\|\approx\|\text{SiLU}(\boldsymbol{W}_{\text{gate}}\boldsymbol{x})\cdot\boldsymbol{W}_{\text{up}}\boldsymbol{x}\|,
\end{equation}$$ in outlier experts. It can be achieved only if $\text{SiLU}(\boldsymbol{W}_{\text{gate}}\boldsymbol{x})$ and $\boldsymbol{W}_{\text{up}}\boldsymbol{x}$ are highly aligned and concentrate on a very limited number of dimensions. Consequently, only a limited number of rows from $\boldsymbol{W}_{\text{up}}$ are utilized due to the sparse input. This observation leads us to prefer activation clipping over weight clipping, as activation’s numerical property directly contribute to the blow-up and the sparsity, and activation clipping can promptly address these issues. Besides, activation clipping has negligible negative effects, as well-behaved activations rarely exceed the threshold.

When using the Muon optimizer, gated linear units, such as SwiGLU, are susceptible to logit explosion. This vulnerability arises from similar mechanisms that cause explosion in attention, as reported in . For an outlier expert specialized to some specific bi-gram, hidden states routed to it are expected to be closely aligned to its router embedding. We validate this by inputting the router embedding into a outlier expert and directly predicting outputs based on this expert’s output. The predicted distribution aligns with that of the real data and the entire network’s performance. Combined with the overly single training target (to predict the second token in the bi-gram), we argue that gradients w.r.t. the outlier expert’s parameters, $\boldsymbol{W}_{\text{gate}}$, $\boldsymbol{W}_{\text{up}}$ and $\boldsymbol{W}_{\text{down}}$, are not only abnormally low rank (denoted as $r$), but also consistently point in a direction that emphasizes the magnitude as analyzed in the first factor, without rotation. Let the update matrices of a parameter matrix $\boldsymbol{W}\in\mathbb{R}^{N\times N}$ to be $$\begin{equation}
\Delta \boldsymbol{W} = \sum_i \sigma_i \boldsymbol{u}_i\boldsymbol{v}_i^\top =  \underbrace{\sum_{i=1}^r \sigma_i \boldsymbol{u}_i\boldsymbol{v}_i^\top}_{\text{low rank signal}} + \underbrace{\sum_{j=r+1}^{N} \sigma_j \boldsymbol{u}_j\boldsymbol{v}_j^\top}_{\text{noise}}
\end{equation}$$ Accumulating updates over optimization steps will rapidly increase the singular value of the low-rank signals, resulting in an explosion of the weight parameter. In the GLU structure, $\|\text{SiLU}(\boldsymbol{W}_{\text{gate}}\boldsymbol{x})\cdot\boldsymbol{W}_{\text{up}}\boldsymbol{x}\|$ squares the spectral norm in our strong alignment case, making the progress more sharp. Additionally, Muon completely eliminates the influence of gradient magnitudes. During the blow-up process, RMSNorm reduces the gradients of large inputs. When using the Adam optimizer, its $\epsilon$ acts as a threshold to filter out small gradients during the learning rate adaptation, which can hinder the progress. In contrast, Muon consistently and effectively orthogonalizes the gradients, resulting in more aggressive updates.

# C Step Pre-training Data Foundation

## C.1 Knowledge Data Construction

### C.1.1 StepCrawl

Beyond standard web-scale datasets (*e.g.*, CommonCrawl), we develop **StepCrawl**, an in-house crawling and curation system designed to acquire *high-quality* and *diverse* tokens at scale. StepCrawl serves as a primary data source for both high-signal web pages and document-like content (notably PDFs), which frequently contain long-form, high-information-density material.

A key component of StepCrawl is a site and URL selection layer powered by a WebOrganizer-style model . We adapt the capabilities introduced in WebOrganizer and further fine-tune a version tailored to our pipeline. During crawling, each fetched web page is analyzed by this model, forming a lightweight LM-in-the-loop feedback cycle that (i) filters SEO-driven and other low-utility pages, and (ii) guides crawl-budget allocation by balancing site categories (e.g., preventing disproportionate crawling of tool and e-commerce sites) to preserve corpus diversity and reduce topical skew. In practice, StepCrawl processes on the order of $\sim$1B pages per day under this quality- and diversity-aware scheduling policy.

All crawling activities strictly adhere to `robots.txt` and site-specific access policies. The collected content is subsequently passed through a multi-stage filtering process (quality scoring, deduplication, and sanitization), ensuring that only high-utility and policy-compliant data are retained for training.

### C.1.2 Quality Refinement and Stratification

#### Quality stratification.

Inspired by Nemotron-CC -style quality bucketing, we divide the internal web data into quality tiers and sample preferentially from higher tiers. We label each document using an ensemble of six lightweight scorers/classifiers and ensemble the tier assignments across scorers. In the final recipe, we keep High/Medium-High/Medium and discard Medium-Low/Low, which substantially improves token efficiency in ablations. For book and paper corpora, we apply the same stratification but restrict retention to High/Medium-High tiers exclusively during the annealing stage to maximize diversity. In addition to the shared six-scorer ensemble, we integrate additional domain-specific filters targeting STEM and knowledge-dense content, and down-sample overrepresented domains to ensure balanced representation.

#### Embedding-based cluster rebalancing.

We leverage embedding-based corpus balancing as a principled way to further reduce redundancy and mitigate distribution skew. Specifically, we embed large-scale Chinese/English web data, run k-means clustering (100k+ clusters), and down-sample clusters with disproportionate mass. In ablations, this cluster-level rebalancing in the cooldown stage improves a broad set of benchmarks.

#### Knowledge-Intensive Mining and Augmentation.

We construct a dedicated knowledge subset using a lightweight two-stage pipeline built on the shared embedding representation described above. First, a curated inventory of high-value entities, concepts, and relations is used to retrieve knowledge-dense documents and passages from the full corpus in embedding space; these candidates are ranked by a knowledge-density model and simple coverage heuristics. Second, for a portion of the retrieved content, we apply targeted transformations such as controlled rephrasing and QA synthesis to improve learnability. The resulting samples are mixed back into the training mixture to increase effective knowledge signal density. We observe consistent gains from this pipeline in ablations, while a detailed causal analysis of its benefits is left for future work.

## C.2 Code Data

### C.2.1 Pure-Code

We refine our internal programming dataset using a modified version of the OpenCoder filtering rules , introducing a calibrated relaxation to balance data quality and diversity. In our pipeline, applying OpenCoder filters generates a set of “hits” for each document, where each hit represents a violation of a heuristic rule (signaling potential noise). We categorize the corpus by these hit counts: `hit0` for clean documents (zero violations), `hit1` for one violation, and so on.

Our internal ablations reveal a clear quality-diversity trade-off: strict filtering (e.g., `hit0`-only) over-prunes the corpus, while no filtering introduces excessive noise. We find that the `hit0--6` configuration (accepting documents with up to 6 violations) yields the best overall benchmark performance, retaining a wider variety of high-signal code compared to the original strict constraints.

### C.2.2 PR/Issue/Commit Data

To enhance software engineering capabilities, we construct a comprehensive dataset from GitHub repositories with over 10 stars, comprising PRs, issues, and commits. We apply strict filtering on repository popularity and content quality, and use LLMs to generate missing issue descriptions, resulting in a 5-million-sample foundation. From this, we derive four training subsets:

**(1) Base PR/Issue/Commit Data:** We crawl data via GHArchive and GitHub API, including full commit histories. We extract changes and validate a small portion of samples against `git diff` ground truth, then filter to 20+ mainstream languages (*e.g.*, Python, Java, C++). We strictly deduplicate against SWE-Bench Verified  and SWE-Bench Multilingual  to prevent leakage.

**(2) Concatenated PR-Dialogue Data (90B tokens):** We generate 90B tokens of code-editing training data by applying two Agentless-inspired templates : (1) *File localization*: Given a problem description and repository structure, identify target file paths; (2) *Code repair*: Given a problem description and file content, generate precise modifications via SEARCH/REPLACE blocks.

We integrate this 90B code-editing data into two training phases with phase-specific masking strategies. In the annealing stage of pre-training, only template scaffolding is masked; in mid-training, the data is converted to chat dialogs with user prompts masked. Internal ablations show consistent gains over SWE-Bench Verified and SWE-Bench Multilingual in the cooldown stage and mid-training.

**(3) Rewritten Reasoning-Oriented Data (12B tokens):** From the Python subset of our base dataset, we derive bug-fix samples via LLM change-type annotation. We apply two concise rewriting strategies: (1) *Reasoning reconstruction*: an LLM reconstructs the PR author’s problem-solving process (problem analysis, root cause identification, solution design, and code implementation), injected into PR-Dialogue format. Hallucinated/inconsistent traces are filtered via rule-based and LLM verification. (2) *Active Reading notebooks*: PR/issue/commit data is converted into structured learning outlines (motivation, root causes, design decisions, insights), then synthesized into coherent technical notes. These rewritten datasets ($\sim$12B tokens) are incorporated during mid-training, yielding further gains on SWE-Bench Verified.

**(4) Environment-based Seed Data.** We curate executable environments derived from raw PR, issue, and commit records using the environment building pipeline described in Appendix E.2.2. Candidate samples are rigorously filtered to ensure test-patch inclusion and validated via strict rule-based criteria to guarantee environmental reproducibility. Furthermore, selected issues undergo targeted rewriting to augment data quality and coverage. The resulting dataset comprises hundreds of thousands of seed samples, including problem descriptions, code changes, and test functions, and serves as the foundational bedrock for enhancing agentic coding capabilities, driving significant performance gains in downstream agent tasks.

## C.3 Mathematics & STEM Data

To enhance reasoning capabilities and elicit intelligence from knowledge, we curate a large-scale mathematics and STEM dataset. Beyond the standard Common Crawl data used in prior works , we leverage our in-house StepCrawl system to harvest a massive scale of additional mathematics-related data. Specifically, we implement a filtering pipeline inspired by MegaMath , utilizing an ensemble of internal classifiers alongside FineMath . This allows us to retain hundreds of billions of mathematics-related tokens distinct from Common Crawl. We further collect a diverse 100M-sample educational dataset encompassing exercises, quizzes, and instructional content. This collection bridges the gap between academic theory and professional application, covering domains from K-12 mathematics/physics/chemistry and humanities to adult vocational exams (CPA, Legal). Early-stage experiments confirm that this problem-solving data is crucial for optimizing token efficiency during pre-training.

## C.4 Data Infrastructure

Our data construction and curation pipeline runs on a high-throughput in-house data infrastructure system designed for large-scale deduplication, mining, and model-inference filtering. We operate hybrid CPU/GPU clusters with distributed frameworks such as `Spark` and `Ray` to execute both large-volume processing (e.g., minhash-based deduplication) and model-driven curation workloads (e.g., embedding generation and classifier/LM inference), backed by a storage layer spanning object storage (OSS), `HDFS`, and `JuiceFS` for efficient reads/writes of raw corpora and intermediate artifacts.

## C.5 Data Ablations Setting

To rigorously assess data quality and the impact of curation strategies, we conduct an extensive ablation suite using the 30B-A3B MoE architecture trained with the Muon optimizer, consistent with the mainline settings (Table 9). Adhering to a strict token efficiency protocol, we set a fixed training budget for all experiments. Models are evaluated on the comprehensive benchmarks listed in Section 6.1, alongside a series of carefully designed held-out compression (perplexity) test sets. We observe that compression metrics often provide a more direct measure of knowledge capacity, offering signals complementary to mainstream benchmarks.

Internal experiments on the 30B-A3B MoE model demonstrate its superior performance and stability compared to smaller proxies. While smaller models are computationally cheaper, they often fail to capture the nuances of complex reasoning and lack the capacity to memorize long-tail patterns, leading to an artificial bias towards data repetition. Empirically, the 30B-A3B size offers stronger stability and better fidelity to full-scale trends.

# D Post Training Details

This section describes the post-training process that refines the base model into a high-performance agentic system, covering SFT with rigorous data processing and quality control, followed by large-scale RL to further improve reasoning, tool use, and generalization.

## D.1 SFT Details

### D.1.1 SFT Data Processing Pipeline

Across all domains, we apply a unified data processing pipeline that emphasizes answer verifiability, reasoning quality, and execution realism. To ensure overall data integrity, the aggregated dataset undergoes a strict two-stage filtration process:

1.  **Rule-based Filtering:** We eliminate low-quality data exhibiting degenerate patterns, such as infinite repetition, harmful content, and personally identifiable information.

2.  **Model-based Filtering:** We utilize specialized models to detect and filter out linguistically inconsistent data. By identifying and removing samples with unnatural language mixing, we significantly refine the dataset’s linguistic purity and overall quality.

3.  **Decontamination:** We conduct comprehensive benchmark decontamination to prevent test set leakage. This involves both exact matching (with digit masking to catch numerical modifications) and $N$-gram matching.

This process yields a final refined dataset of 871k samples, totaling 7.23B tokens.The detailed distribution of the SFT data is presented in Table 3.

## D.2 RL Details and Ablations

This section details the large-scale RL post-training, covering data curation, asynchronous search-agent training, and ablations on dense and MoE models.

### D.2.1 Data Curation

We curate the RL training dataset by aggregating problems from open-source collections and competition archives spanning competitive coding, STEM, and synthetic data for general RLVR training. To prevent data contamination, we strictly exclude problems from competitions held during 2024–2026. The dataset is further augmented with: (i) synthetic arithmetic problems involving 11–13 digit integers; (ii) a generator–validator pipeline that synthesizes additional test cases for coding tasks; and (iii) synthetic environments for general reasoning tasks, such as puzzle and instruction following.

We apply a two-stage filtering process. First, deterministic rule-based pruning removes prompts containing images, external links, or open-ended requirements without a unique final answer. Second, an accuracy-based filter excludes trivial or degenerate problems. During training, each batch is constructed by sampling from different domains according to predefined sampling probabilities.

### D.2.2 Reward System

#### Verifiable Rewards.

For STEM tasks, we employ gpt-oss-120b  as the verifier model, using the following structured prompt (originally in Chinese) to rigorously assess final-answer correctness. For coding tasks, we utilize sandboxes to validate code execution against test cases with soft reward.

You are a strict grader. Below you are given the problem, the student’s answer, and the reference answer. Please determine whether the student’s answer is correct according to the rules below.

**Grading procedure:**

1\. **Overall check:** If the student’s response is incomplete, lacks a clear final answer, or contains repeated content multiple times $\rightarrow$ mark as incorrect.

2\. **Final-answer match:** Extract the student’s **explicit final answer** and compare it with the reference answer:

- If they are exactly equivalent semantically or mathematically $\rightarrow$ proceed to process check.

- If numerical computation is involved and the discrepancy is solely due to rounding $\rightarrow$ proceed to process check.

- Otherwise $\rightarrow$ mark as incorrect.

3\. **Process check:** Carefully verify each reasoning step:

- If there are errors, contradictions, obvious irrelevance to the problem, or the student merely copies the prompt without a substantive solution $\rightarrow$ mark as incorrect.

- If the solution process is correct, clear, and consistent $\rightarrow$ mark as correct.

4\. **Format requirements:** If the problem requires a specific format (*e.g.*, units, step-by-step answers, or explicit equations) and the student does not satisfy it $\rightarrow$ mark as incorrect.

5\. **Multiple sub-questions:** If the problem contains multiple sub-questions, the student must answer *all* of them correctly to be marked correct.

6\. **Other cases:** If the above rules do not cover the situation, make an overall judgment from the perspective of whether the student truly knows how to solve the problem.

**Output requirement:**

Your final output must be *strictly* one of the following:

- `<correct> True </correct>`

- `<correct> False </correct>`

Now begin:

`<question>`\
{question}\
`</question>`

`<student_answer>`\
{student_answer}\
`</student_answer>`

`<reference_answer>`\
{reference_answer}\
`</reference_answer>`

### D.2.3 RL Ablation Details

#### MIS-PO vs. GSPO.

![](images/3baf2290cb9de02e2b4b421c3bbe86a687ef47e05ce4f733643163f02b0c4a1d.webp)

(a) **Comparison on the dense model.** While GSPO also effectively reduces the variance of the actor gradient norm, its efficiency is inferior to that of MIS-PO. Under the same iteration budget, MIS-PO achieves higher rewards and all acceptance ratio.

![](images/5d2109234027246b0d77e40e709d1a018ffa1122bef7b022d744e112294452e7.webp)

(b) **Comparison on the MoE model.** **(1) Efficiency:** MIS-PO demonstrates superior sample efficiency, achieving higher rewards with accelerated convergence, whereas GSPO plateaus around iteration 200. **(2) Stability:** GSPO exhibits an increasing training-inference discrepancy during training, quantified by the density ratio <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>π</mi><msub><mi>θ</mi><mtext mathvariant="normal">old</mtext></msub></msub><mi>/</mi><msub><mi>π</mi><msub><mi>θ</mi><mtext mathvariant="normal">vllm</mtext></msub></msub></mrow><annotation encoding="application/x-tex">\pi_{\theta_\text{old}}/\pi_{\theta_\text{vllm}}</annotation></semantics></math> (where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><msub><mi>θ</mi><mtext mathvariant="normal">vllm</mtext></msub></msub><annotation encoding="application/x-tex">\pi_{\theta_\text{vllm}}</annotation></semantics></math> is the rollout policy in the inference backend and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><msub><mi>θ</mi><mtext mathvariant="normal">old</mtext></msub></msub><annotation encoding="application/x-tex">\pi_{\theta_\text{old}}</annotation></semantics></math> is the pre-update policy snapshot in the training backend). Conversely, MIS-PO consistently maintains this discrepancy within a stable range.

Figure 7: **Performance comparison between MIS-PO and GSPO.** The top figure (a) shows results on the dense model, and the bottom figure (b) shows results on the MoE model. MIS-PO consistently outperforms GSPO in both efficiency and stability across different architectures.

To rigorously validate the effectiveness of our method, we benchmark MIS-PO against GSPO  on both Dense and MoE architectures. We select GSPO as the primary baseline because it represents a competitive strategy for reducing the gradient variance inherent in importance sampling. In our implementation, we extend the original GSPO estimator to the actor-critic setting by integrating its Generalized Importance Sampling mechanism into the actor loss. Specifically, we replace the standard token-level importance sampling ratio with the geometric mean of trajectory-level ratios. The resulting actor loss is formulated as follows ($\gamma=\lambda=1$): $$\begin{gather}
    r_\tau(\theta) = \left(\prod_{t=0}^{T-1}\frac{\pi_\theta(a_t|s_t)}{\pi_{\theta_\text{old}}(a_t|s_t)}\right)^{\frac 1T} \\
    \hat{A}_t = \hat{R} - V_\phi(s_t) \\
    \mathcal{L}^{\text{GSPO}}_\text{actor} = -\mathbb{E}_{\tau \sim \pi_{\theta_\text{vllm}}} \left[ \mathbb{I}(x_t) \cdot \mathbb{I}(\bar{\rho}(\tau)) \cdot  \min (r_\tau(\theta)\hat{A}_t, \text{clip}(r_\tau(\theta),1-\epsilon,1+\epsilon)\hat{A}_t) \right]
\end{gather}$$ To ensure a fair comparison, we apply the same token- and sample-level masking strategies used in MIS-PO to exclude data with significant training–inference mismatches. Regarding the clip ratio $\epsilon$, we conduct a grid search over $\{1,2,3,4\}\times10^{-4}$. We adopt $\epsilon = 10^{-4}$ for all experiments primarily because it achieves the best benchmark performance after 200 RL training steps. Additionally, we observe that this setting yields a clip fraction of approximately 15%, consistent with the original GSPO .

Figure 7 presents the comparative results. Empirically, MIS-PO demonstrates superior sample efficiency and scalability compared to GSPO. Crucially, MIS-PO effectively constrains the training-inference mismatch within a stable range. This stability proves particularly critical for the large-scale RL training of MoE models, where the baseline GSPO fails to maintain consistent convergence.

#### Extended Training Dynamics on MoE.

To further validate the scalability of our method, we conduct an extended training run of MIS-PO on the MoE model using a challenging dataset. As illustrated in Figure 8, the model maintains a continuous upward trend in rewards, stable actor gradient norms, and well-controlled entropy levels. These results empirically confirm that MIS-PO is reliability for large-scale MoE off-policy RL training.

![](images/473c5829ea2b75a5c55f822f88ab780402774c56417c143a90741590a699210a.webp)

Figure 8: **Extended training dynamics of MIS-PO on the MoE model.** The metrics include Reward (left), Actor Gradient Norm (middle), and Entropy (right). Notably, the middle panel displays the raw gradient norm without smoothing or downsampling to highlight the stability of the optimization.

### D.2.4 Search Agent

Regarding the training architecture, the early client–server one-step off-policy framework is severely bottlenecked by long-tail latency: approximately 5% of samples accounted for roughly 80% of the generation cost. However, our observations indicate that the policy exhibits strong robustness to staleness, maintaining stable performance even with a latency of approximately 20 steps. Consequently, we adopt the FullyAsync paradigm, decoupling generation and updates into a completely asynchronous process. Furthermore, to minimize inference overhead during multi-turn interactions, we implement sticky scheduling, where the same session is consistently dispatched to the same node to maximize KV-cache reuse. Overall, this configuration achieves an approximate $10\times$ efficiency gain while maintaining training stability.

Throughout the training process, the FullyAsync paradigm demonstrates robust stability, evidenced by a sustained increase in rewards and a Truncated Importance Sampling (TIS) truncation rate maintained within a controllable range, thereby indicating limited policy drift induced by asynchrony. Notably, we observe that distinct from the limited scalability of “RL from zero” regarding training budgets, injecting task-relevant knowledge and tool-use priors during the mid-training phase elicited significantly higher performance gains and a more stable emergence of capabilities during the RL.

| **Model** | **BrowseComp** | **BrowseComp-ZH       ** | **GAIA         ** | **xbench**, **DeepSearch-2505** | **xbench**, **DeepSearch-2510** | **Avg Gain** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">**Agent $\Delta$avg@3 (Metric: Pass Rate %)**</span> |  |  |  |  |  |  |
| Step 3.5 Flash\* | 1.5 | 25.0 | 17.0 | 26.0 | 11.3 | **52.0** |
| Kimi K2-Thinking\* | 3.6 | 23.8 | 18.8 | 28.7 | 14.3 | 35.9 |
| Kimi K2.5\* | 7.4 | 40.3 | 26.7 | 36.0 | 19.7 | 40.2 |
| DeepSeek V3.2 | 8.1 | 41.2 | 23.4 | 35.7 | 18.7 | 38.1 |
| GLM-4.7 | 3.4 | 30.2 | 19.6 | 29.7 | 19.3 | 33.9 |
| MiniMax M2.1 | 1.3 | 10.1 | 15.4 | 18.7 | 6.0 | 39.5 |
| MiMo-V2 Flash | 0.9 | 12.9 | 12.9 | 19.7 | 6.3 | 37.7 |
| Gemini 3.0 Pro | 25.2 | \- | 32.1 | 45.0 | \- | 29.7 |
| Claude Sonnet 4.5 | 1.4 | 21.2 | 16.2 | 24.7 | 7.3 | 35.5 |

**Discussion.** To rigorously evaluate agentic competence isolated from parametric memorization, we focus on the *tool-usage gain*, defined as: $$\Delta_{\text{tool}} = \text{Score}_{\text{with tools}} - \text{Score}_{\text{no tools}}$$ This metric decouples the model’s inherent knowledge from its ability to dynamically leverage external tools. As detailed in Table 11, **Step 3.5 Flash** demonstrates the most robust capability to leverage external information, achieving the highest average gain ($52.0$) and leading significantly on complex benchmarks such as GAIA and xbench-DeepSearch.

This distinction is critical because high absolute scores on benchmarks like BrowseComp can sometimes stem from strong internalized knowledge rather than effective search strategies. A smaller $\Delta_{\text{tool}}$ in a high-performing model may ambiguously indicate either high efficiency (the model already “knows” the answer) or a failure to effectively utilize tools to improve results. Conversely, a large $\Delta_{\text{tool}}$ explicitly signals the model’s proficiency in bridging knowledge gaps through retrieval. Therefore, we argue that future optimization should not merely chase higher absolute scores (“benchmark grinding”), but should aim to maximize this $\Delta_{\text{tool}}$ in long-context, evidence-critical scenarios. This ensures the agent is truly mastering the *process* of information retrieval and reasoning, rather than overfitting to static knowledge or benchmark artifacts.

## D.3 Tool-integrated Reasoning and Parallel Reasoning

In this section, we introduce two primary methodologies for test-time scaling in Step 3.5 Flash: tool-integrated reasoning and parallel reasoning.

#### Tool-integrated Reasoning

For complex reasoning tasks, we integrate the model with a Python interpreter to facilitate tool-assisted reasoning. In this framework, the model operates within a sandbox to iteratively think and execute code for computational, simulation, and visualization purposes. In our experiments, we evaluate on AIME 2025, HMMT 2025, IMO-AnswerBench, GPQA, HLE$_{\text{text}}$, and ARC-AGI-1 with a 100-turn limit. As shown in Table 12, tool-integrated reasoning significantly enhances performance across challenging mathematics, STEM, and puzzle benchmarks, highlighting the advanced agentic reasoning capabilities of Step 3.5 Flash.

| **Benchmark**       | **Step 3.5 Flash** | **Step 3.5 Flash w. Python** |
|:--------------------|:------------------:|:----------------------------:|
| AIME 2025           |        97.3        |       **99.8** (+2.5)        |
| HMMT 2025 Feb.      |        98.4        |       **98.7** (+0.3)        |
| HMMT 2025 Nov.      |        94.0        |       **98.0** (+4.0)        |
| IMO-AnswerBench     |        85.4        |       **86.7** (+1.3)        |
| GPQA-Diamond        |        83.5        |       **84.4** (+0.9)        |
| HLE$_{\text{text}}$ |        23.1        |       **26.5** (+3.4)        |
| ARC-AGI-1           |        54.8        |       **56.5** (+1.7)        |

Table 12: Comparison of Step 3.5 Flash and Step 3.5 Flash w. Python.

#### Tool-integrated Parallel Reasoning

We present a preliminary exploration of extending PaCoRe to a multi-turn interactive environment. By design, PaCoRe preserves the standard LLM message interface. This compatibility allows for seamless integration into existing agentic frameworks that utilize multi-turn tool interaction. To adapt PaCoRe to this setting, we implement a state-aware input serialization protocol as shown in Table 14.

We evaluate this approach on the GPQA and HLE$_{\text{text}}$ benchmarks using Step 3.5 Flash equipped with a Python interpreter. As shown in Table 13, extending parallel reasoning to these agentic loops yields significant performance improvements over the standard reasoning baseline. These findings demonstrate that PaCoRe effectively generalizes to environments requiring interactive feedback, highlighting a promising avenue for agentic test-time scaling.

| **Benchmark w. Python** | **Step 3.5 Flash** | **Step 3.5 Flash + PaCoRe** |
|:------------------------|:------------------:|:---------------------------:|
| GPQA-Diamond            |        84.4        |       **85.7** (+1.3)       |
| HLE$_{\text{text}}$     |        26.5        |       **28.2** (+1.7)       |

Table 13: Comparison of Step 3.5 Flash w. Python and the same model with PaCoRe test-time scaling.

| **Panel A: Standard User Query** (Last role: `user`) |
|:---|
| You are given a problem and a list of reference responses. Your job is to analyze these references and provide your own response. |
|  |
| Original Problem: |
| <span style="color: blue"> {{ original_content }} </span> |
|  |
| Reference Responses: |
| *Note: Some references may contain \<tool_call\> tags indicating tool calls the reference intended to make.* |
| *These tool calls have NOT been executed - they are shown only as reference for your analysis.* |
| <span style="color: blue"> {% for response in ref_responses %} </span> |
| Reference <span style="color: blue">{{ loop.index }}</span>: |
| <span style="color: blue"> {{ response }} </span> |
| <span style="color: blue"> {% endfor %} </span> |
|  |
| Now, based on the original problem and reference responses above, please provide your own comprehensive solution. |
| **Panel B: Tool Observation** (Last role: `tool`) |
| You are given a tool response and a list of reference responses analyzing it. Your job is to analyze these references and provide your own response. |
|  |
| Original Tool Response: |
| <span style="color: blue"> {{ original_content }} </span> |
|  |
| Reference Responses: |
| *\[Same preamble regarding unexecuted tool calls as in Panel A\]* |
| <span style="color: blue"> {% for response in ref_responses %} </span> |
| Reference <span style="color: blue">{{ loop.index }}</span>: |
| <span style="color: blue"> {{ response }} </span> |
| <span style="color: blue"> {% endfor %} </span> |
|  |
| Now, based on the original tool response and reference responses above, please provide your own comprehensive analysis and next steps. |

Table 14: **Input serialization templates for Tool-integrated PaCoRe.** We introduce distinct templates to handle the initial user query (Panel A) and subsequent tool observations (Panel B). Note that `tool_calls` within reference branches are serialized as text for analysis.

# E Detailed Evaluation Protocols and Prompts

This section provides the implementation details for our evaluation suite. We outline the specific prompt templates, few-shot configurations, and the judge models employed across different benchmarks. For complex metrics, such as those used in long-context or reasoning tasks, we also detail the underlying calculation logic and scoring criteria to ensure reproducibility. In the templates provided below, `{question}` denotes the placeholder for the textual problem description, while other placeholders (e.g., `{test}`, `{context}`) represent task-specific information.

## E.1 Evaluation Details of Pre-trained Models

### E.1.1 General language understanding and reasoning benchmarks

#### BBH.

We use the official CoT-prompts [^7] of BBH , with only "Q:" and "A:" replaced by "Problem:" and "Solution:" as follows:

Problem:\
{question}\
\
Solution:\

#### MMLU.

We use the official evaluation metric of MMLU  with 5-shot. We employ the following task-specific system prompt:

The following are multiple choice questions (with answers) about {category}.

The corresponding question prompt is structured as follows:

{question}\
Answer:

#### MMLU-Redux.

We use the official evaluation metric of MMLU-Redux  with 5-shot. and employ the following question prompt:

Answer the question and place the option (A/B/C/D...) inside \boxed{}.\
{question}

#### MMLU-Pro.

We follow the official evaluation metric of MMLU-Pro  with 5-shot. All evaluations use the following system prompt:

The following are multiple choice questions (with answers) about {category}. Think step by step and then output the answer in the format of "The answer is (X)" at the end.

The question prompt is structured as follows, with a deliberate trailing space after the final period:

Question: {question}\
Answer: Let’s think step by step.

Notably, we observe that a subset of the original MMLU-Pro dataset (470 out of 12,102 questions) contained an inconsistent leading space before the ground-truth options. We explicitly remove these spaces to mitigate potential formatting bias and ensure evaluation consistency.

#### HellaSwag.

We use the official evaluation metric of HellaSwag  with 10-shot. We employ the following question prompt:

Question: {question}\
A. {option_0}\
B. {option_1}\
C. {option_2}\
D. {option_3}\
Answer:

#### WinoGrande.

We use the official evaluation metric of WinoGrande  with 5-shot. The question prompt is structured to present the binary choices clearly:

Question: {question}\
Options:\
A. {option_0}\
B. {option_1}\
\
Answer:

#### GPQA.

We use the official evaluation metric of GPQA  with 5-shot. The question prompt is structured to present the choices clearly:

Question: {question}\
Options:\
A. {option_0}\
B. {option_1}\
C. {option_2}\
D. {option_3}\
\
Answer: Let’s think step by step.

#### SuperGPQA.

We use the official evaluation metric of SuperGPQA  with 5-shot. The question prompt follows a Chain-of-Thought (CoT) structure, where each few-shot example includes a step-by-step derivation leading to the final answer:

Question:\
{question}\
\
Answer: Let’s think step by step.

#### SimpleQA.

We use the official evaluation metric of SimpleQA  with 5-shot. As SimpleQA requires open-ended short answers, we employ an LLM-based judgement for evaluation, specifically using gpt-oss-120b as the judge model. The question prompt is formatted as a concise query:

Question: {question} Answer:

### E.1.2 Mathematics reasoning benchmarks

#### GSM8K.

We use the official evaluation metric of GSM8K  with 8-shot. The question prompt is designed to elicit CoT reasoning by using the following template:

Q: {question}\
A: Let’s think step by step.

#### MATH.

We use the official evaluation metric of MATH  with 4-shot. The question prompt is structured with explicit problem and solution delimiters:

Problem:\
{question}\
\
Solution:

### E.1.3 Coding benchmarks

#### HumanEval.

We use the official evaluation metric of HumanEval with 3-shot. The question prompt is structured with three ground-truth examples to provide contextual guidance for code generation:

    # Below are the ground-truth solutions:

    def add_two_numbers(a, b):
    """ Given two numbers a and b, return the sum of a and b. """
        # get the sum of a and b
        sum_of_a_and_b = a + b
        return sum_of_a_and_b

    def reverse_list(some_list: list) -> list:
        """ Given a list, return a reversed copy of the list. """
        new_list = []
        # iterate over the list
        for item in some_list:
            # insert item into new list
            new_list.insert(0, item)
        return new_list

    def fast_reverse_list(some_list: list) -> list:
        """ Given a list, return a reversed copy of the list. Be fast! """
        # use faster built-in reverse
        some_list.reverse()
        return some_list
    {question}

#### MBPP.

We follow the official evaluation metric of MBPP with 3-shot.

#### HumanEval+.

We follow the official evaluation metric of HumanEval+  with 3-shot.

#### MBPP+.

We use the official evaluation metric of MBPP+  with zero-shot. We employ a structured instruction prompt that specifies the task requirements and includes a sample test case for alignment:

You are an expert Python programmer, and here is your task:\
{question}\
Your code should pass the test:\
{test}\
Here is the corresponding code:\
python

#### MultiPL-E.

We use the official evaluation metric of MultiPL-E  with zero-shot. We follow the official test cases to judge the generated code.

### E.1.4 Chinese understanding benchmarks

#### C-Eval.

We use the official evaluation metric of C-Eval  and add a 5-shot setting. We employ the following system prompt:

你是一个中文人工智能助手，以下是中国关于 {category}考试的单项选择题，请选出其中的正确答案。

The corresponding question prompt is structured as follows:

{question}\
答案：

#### CMMLU.

We use the official evaluation metric of CMMLU  and add a 5-shot setting. We employ the following system prompt:

你是一个中文人工智能助手，以下是中国关于 {category}考试的单项选择题，请选出其中的正确答案。

The corresponding question prompt is structured as follows:

{question}\
答案：

#### C-SimpleQA.

We use the official evaluation metric and LLM-based judgement protocols of Chinese SimpleQA . We add a 5-shot setting and use gpt-oss-120b as the judge model. We employ the following question prompt:

问题：{question}\
答案：

## E.2 Evaluation Details of Post-Trained Models

In this section, we detail the evaluation protocols used to assess the post-trained models across a diverse set of agentic tasks. Our evaluations span both code-centric and general-purpose agent settings, covering software engineering, terminal interaction, deep search, research workflows, and real-world tool use. We report standardized metrics under carefully controlled environments and inference budgets to ensure fair, stable comparisons across benchmarks.

### E.2.1 Reasoning benchmarks

#### CF-Div2-Stepfun.

Recent studies and advanced benchmarks emphasize the critical need to evaluate models on fresh, competition-level problem . We evaluate the competitive programming capabilities of our model using a custom CodeForces Div. 2 Benchmark [^8]. The benchmark comprises 53 problems sourced from official CodeForces Div.2 contests held between September 2024 and February 2025. We develop an offline evaluation framework that utilizes a local grading mechanism as an alternative to real-time online submissions. We try to construct test cases similar to the original test cases. Specifically, we first generate enough small-scale test cases for evaluation correctness coverage, then add randomized data for large-scale testing. Finally, we performed adversarial construction of edge cases by analyzing common error patterns and "hacked" submissions from actual users. Some edge cases are also auto-generated by the stress testing technique, which keeps generating countless test cases until one can distinguish failed submissions from correct submissions. To validate the reliability of this benchmark, we run both correct and representative failed submissions selected from the original contests. Our evaluator correctly identifies 100% of the accepted submissions as "Passed", while 92.45% of the failed submissions are accurately flagged.  

|  | **Accuracy (avg@8)** | **Codeforces C++** |  |  |
|:---|:--:|:--:|:--:|:--:|
| 2-4 **Model** | **C++** | **Python** | **Java** | **pass@8 Rating** |
| Step 3.5 Flash | **86.1%** | **81.5%** | 77.1% | **2489** |
| Deepseek V3.2 | 81.6% | 66.5% | 80.7% | 2319 |
| GLM-4.7 | 74.1% | 63.0% | 70.5% | 2156 |
| Kimi K2-Thinking | 67.9% | 60.4% | 58.5% | 1976 |
| Minimax-M2.1 | 59.0% | 46.4% | 58.0% | 1869 |
| Mimo-V2 Flash | 46.9% | 43.6% | 39.6% | 1658 |
| Gemini 3.0 Pro | 83.5% | 74.1% | **81.6**% | 2397 |
| Claude Opus 4.5 | 72.2% | 68.4% | 68.9% | 2100 |

Table 15: Full evaluation results of variable models in CF-Div2-Stepfun.

We sample 8 responses for each problem and report the average accuracy. The user prompt utilized for this process is:

You are a coding expert. Given a competition-level coding problem, you need to write a {LANGUAGE} program to solve it. You may start by outlining your thought process. In the end, please provide the complete code in a code block enclosed with \`\`\` \`\`\`. {question}

The compilation and execution commands for C++, Python, Java are given below:

g++ -std=c++20 -fno-asm -fsanitize=bounds -fno-sanitize-recover=bounds –static -O2 -DONLINE_JUDGE -o code.exe code.cpp

./code.exe

python3 code.py

javac -J-Xmx544m {JAVA_CLASS_NAME}.java

java -XX:+UseSerialGC -Xmx544m -Xss64m -DONLINE_JUDGE {JAVA_CLASS_NAME}

To maintain consistency with competitive programming norms and avoid the inconsistent overhead associated with JIT "warm-up" periods, we use the standard Python interpreter with a double time limit rather than PyPy[^9]. We apply this same double time limit to all Java submissions.

While the Table 15 reports raw accuracy, we recognize that problem difficulty varies significantly. Therefore, rating scores provide more robust metrics. Although frameworks like CodeELO  can calculate competitive ratings, current top-tier models perform so effectively in Division 2 contests that their ratings may result in statistical outliers. Furthermore, we adopt a simplified rating calculation that disregards submission time penalties by assuming all solutions are submitted at the onset of the contest. While this approach deviates from empirical competitive scenarios and may result in ratings that are not directly comparable to human participants, it provides a standardized benchmark for consistent cross-model comparison.

#### LiveCodeBench-v6.

We use the official evaluation method of LiveCodeBench. We employ the following system prompt:

You are an expert Python programmer. You will be given a question (problem specification) and will generate a correct Python program that matches the specification and passes all tests.

The corresponding question prompt is structured as follows:

\### Question:\
{question}\
\### Format: You will use the following starter code to write the solution to the problem and enclose your code within delimiters.\
python\
{starter_code}\
\
\### Answer: (use the provided format with backticks)

#### AIME 2025.

We use the official evaluation method of AIME 2025 with repeat@64. We employ the following question prompt:

Answer the question and place the answer inside \boxed {} with MathTeX format.\
{question}

#### HMMT 2025 Feb./Nov.

We use the official evaluation method of HMMT 2025  with repeat@64. We employ the following question prompt:

Answer the question and place the answer inside \boxed {} with MathTeX format.\
{question}

#### IMO-AnswerBench.

We use the official evaluation method of IMO-AnswerBench with repeat@64. We employ the following question prompt:

Answer the question and place the answer inside \boxed {} with MathTeX format.\
{question}

#### MMLU-Pro.

We use the official evaluation method of MMLU-Pro . The processing of dataset remains consistent with our pre-training MMLU-Pro evaluation methodology (see Appendix E.1.1 for details).

Answer the question and place the option (A/B/C/D...) inside \boxed{}.{question}

#### GPQA-Diamond.

We use the official evaluation method of GPQA-Diamond . We employ the following question prompt:

Answer the question and place the option (A/B/C/D...) inside \boxed{}.{question}

#### $_\text{text}$.

We use the official evaluation metric and LLM-based judgement protocols of HLE. We use gpt-oss-120b  as the judge model.

### E.2.2 Code Agent benchmarks

#### SWE-Bench.

SWE-Bench Verified  is a high-quality subset of the original SWE-bench dataset, consisting of 500 software engineering tasks rigorously validated by human expert developers to ensure reliable and accurate evaluation. SWE-Bench Multilingual extends the original benchmark to a diverse set of 300 real-world software engineering tasks across 9 programming languages.

We test the software engineering agent ability of Step 3.5 Flash on SWE-Bench Verified and SWE-Bench Multilingual using our internal agent infrastructure, which is built upon the described session-router architecture. For each evaluation instance, we provision a containerized session orchestrated via Kubernetes. We then perform environment initialization specific to SWE-Bench, which includes removing future commits to prevent data leakage, as well as configuring network proxies and critical system settings. Regarding the agent scaffold, we adopted the OpenHands  CodeAct Agent framework, which is widely used in the research community. We enabled a default suite of four tools: execute_bash, str_replace_editor, finish, and think. The max interactive turns is set to 350.

Given the resource-intensive nature of compiled languages, we allocate 12GB of memory for the multilingual setting, whereas the verified instances are restricted to a 4GB limit. In evaluations, the tool execution timeout is set to 1200s, and the model inference parameters are: temperature=1, top-p=0.95. Following the above settings, Step 3.5 Flash reach 74.4% on SWE-Bench Verified, and 67.4% on SWE-Bench Multilingual benchmark with an average score of 4 repeat of runnings. We also cross-evaluate Step 3.5 Flash on other popular agent scaffolds: SWE-Agent  with the original agent pipeline settings achieving 74.2% accuracy on SWE-Bench Verified, and standard Claude Code [^10] environment scoring 72.0% with an extended time limit of 4 hours for each instance and no time limit for single tool execution.

#### Terminal-Bench 2.0.

We test the Terminal-Bench benchmark  within remote task-independent containers. We limit the container memory to 16GB. We have deployed an internal Artifactory repository and update the default package sources for all Docker containers. During session creation and dependency installation of the testing phases, the system will retry multiple times if an error occurs. To streamline the system-agent interaction, we modify the Terminus 2 framework so that it automatically interrupts timed-out commands and prevents subsequent commands in the same round from executing, returning a timeout warning to the agent. Accordingly, we modify the command duration control part of the original system prompt:

Keystroke duration sets the command hard timeout. The system automatically interrupts timed-out commands and prevents subsequent commands in the same round from executing. You can simply continue with your next round - no special action is required.

During inference, we cap the model’s single-turn output at 64k and the maximum context window at 256k for all interactions. The thinking process will be preserved in the multi-round history. If the model output exceeds the 256k context window limit, we execute a pruning context management: Keep the problem statement and the last 50% of history before retrying. We use the inference parameters of top-p=0.95 and temperature=1. The interaction protocol is primarily conducted using XML-formatted structured responses. The agent is limited to 200 interaction rounds and will proceed directly to the testing phase once this limit is reached. The total time limit for interaction and testing is 6 hours.

To ensure consistency, we verify and refine each task’s checker against its problem statement [^11], which improved overall accuracy by approximately 1.5%. Each task is executed across 8 trials. Notably, 88.6% of successful trajectories are completed within 30 interactions. The final pass@8 stands at 67/89, with an avg@8 of 50.98%. Our agent achieves a 100% success rate across all 8 trials in 23 out of 89 tasks. In the successful trajectories, 9.41% of the runs triggered history pruning to manage context limits.

| **Setting** | **Max Output** | **Max Round** | **Timeout** | **Context Management** | **Avg@8** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Baseline | 64k | 200 | 6h |  | **50.98%** |
| Limit 16k | 16k | 200 | 6h |  | 48.03% |
| Limit 16k w/o Pruning | 16k | 200 | 6h | $\times$ | 45.22% |
| Rounds 100 | 64k | 100 | 6h |  | 50.42% |
| Timeout 2h | 64k | 200 | 2h |  | 49.72% |

Table 16: Ablation study of inference constraints on Terminal-Bench 2.0.

The ablation study shows that Limit 16k causes the largest performance drop because the model’s long reasoning for complex tasks often exhausts the token limit before it can output the terminal commands. The further decline to 45.22% when disabling context management under the 16k limit. Meanwhile, Rounds 100 has minimal impact as most tasks finish early. The Timeout 2h decrease reflects that certain tasks involving model training, heavy compilation, or complex environment configuration require more time to complete.

### E.2.3 General Agent benchmarks

#### Deep Search.

We evaluate our agent’s deep search capabilities on multiple benchmarks  (e.g, **BrowseComp , BrowseComp-ZH , GAIA , xbench-DeepSearch **). The results reported in Table 5 are based on the avg@3 metric; GPT-5.2 xHigh uses avg@1. The agent is equipped with a core toolset including:

- **search**: Executes multiple search queries in parallel.

- **visit**: Analyzes the content of the webpage to answer specific questions based on LLM.

- **google_scholar**: Search for academic articles and technical literature.

- **python_interpreter**: Runs Python code for calculations and data analysis.

- **file**: Downloads and saves files from direct URLs.

During inference, we employ a 256k-token context window with no limit on the maximum generation length. Inference is conducted with top-p = 0.95, temperature = 1.0, and presence penalty = 1.1, allowing for an execution budget of up to 400 steps.

The detailed system prompts for the agent and the LLM judge are consistent with the configurations provided in the GitHub repository associated with .

#### BrowseComp (w. Ctx Manage).

The BrowseComp (w. Ctx Manage) result of 69.0 reported in Table 5 corresponds to the discard-all methodology evaluated on the full BrowseComp dataset. This approach, same as DeepSeek V3.2 , is triggered when the context length exceeds predefined thresholds, at which point the agent discards its entire context and reinitializes the operational loop. Under a maximum iteration constraint of 1000 steps, this strategy employs a context length threshold of 72k tokens for BrowseComp and 41k tokens for BrowseComp-ZH.

We also evaluate various context management strategies on a subset of 200 instances from BrowseComp, including Summary, Keep-first&last$K$, Discard-all, and Multi-agent orchestration. As shown in Table 17, our model demonstrates robust adaptability across these diverse paradigms. Among single-agent strategies, Discard-all yields a competitive $66.0\%$ accuracy. We posit that Discard-all functions as a test-time pass@$k$ strategy, forcing the model to re-reason from scratch until a self-verified path is found. The performance follows a clear hierarchy: Multi-agent ranks highest by leveraging a master agent to decompose tasks and dispatch specialized agents for parallel reasoning, followed by Discard-all, Keep-first&last$K$ and Summary —closely aligns with the increase in real steps. This alignment reflects a direct trade-off between inference cost (number of steps) and accuracy, suggesting that intensive context management effectively converts increased computation into superior performance.

| **Method**          | **Accuracy (%)** | **Real Steps** |
|:--------------------|:----------------:|:--------------:|
| Step 3.5 Flash      |       49.5       |       86       |
| \+ Summary          |       57.0       |      131       |
| \+ Keep-first&lastK |       58.0       |      244       |
| \+ Discard-all      |       66.0       |      302       |
| \+ Multi-Agent      |       68.5       |      721       |

Table 17: Evaluation results of context manager methods.

#### <span class="smallcaps">ResearchRubrics</span>.

To evaluate deep research capabilities, we utilize the <span class="smallcaps">ResearchRubrics</span>  benchmark. This dataset comprises 101 domain-diverse research tasks, each accompanied by 20–43 expert-written, fine-grained scoring criteria that assess factual accuracy, reasoning soundness, and clarity. We benchmark performance against two representative system families: commercial agent systems and ReAct agents.

For commercial agents, we collect reports via their official web interfaces (captured Dec 2–15, 2025) under default configurations. As shown in Table 18, the leading commercial system (Gemini DeepResearch) achieves an aggregated score of 63.69.

| **Agent System**    | **Score** |
|:--------------------|:---------:|
| Gemini DeepResearch |   63.69   |
| OpenAI DeepResearch |   60.67   |
| Kimi Researcher     |   53.67   |
| MiniMax Agent Pro   |   51.85   |
| Qwen DeepResearch   |   49.24   |

Table 18: Performance of Commercial Agent Systems on the <span class="smallcaps">ResearchRubrics</span> benchmark.

For ReAct agents, detailed performance comparisons are presented in Table 5. Our model achieves a score of **65.3**, surpassing the complex, proprietary commercial baselines. Notably, when evaluating Gemini 3.0 Pro within our standardized ReAct framework, we observe a score of 50.1. We attribute this performance gap to insufficient search depth when addressing open-ended research questions; the model tends to rely on internal parametric knowledge rather than perform extensive external retrieval. Consequently, the generated reports lack comprehensiveness, failing to adequately cover the user’s implicit criteria.

We standardize the execution environment for ReAct agents with a maximum of 30 reasoning turns and a per-turn output limit of 16k tokens. For inference parameters, other API-based models use their default settings, and our model is configured with a temperature of $1$ and top-p=$0.95$. All outputs are subsequently appraised by an LLM judge using a ternary grading for each criterion. To support the end-to-end research workflow, our ReAct framework provides access to the following suite of tools:

- **batch_web_surfer**: For concurrent web searching and multi-page browsing.

- **file**: For robust file operations, including reading, writing, and iterative editing.

- **file_parser**: For converting files into Markdown format.

- **shell**: For interactive command execution and environment interaction.

- **todo**: For dynamic task state management and tracking.

- **tmux**: For simulating a multiplexed terminal environment with persistent sessions and scrollback history.

#### $\tau^2$-Bench.

$\tau^2$-Bench is an agentic benchmark that evaluates general tool-use capability in three customer service domains: airline, retail, telecom. We evaluate Step 3.5 Flash using the official settings in the original codebase. Specifically, we use the default LLM agent framework and set the temperature to 1.0, top-p to 0.95, max sequence length to 256K. The user model is set to GPT-4.1 with 0.0 temperature to ensure a stable interaction during evaluation. For the airline domain, since it has incorrect ground truth answers, we use the fixed version from Claude Opus 4.5 to ensure evaluation reliability [^12]. For the retail and telecom domains, we also follow Claude Opus 4.5 to include a general prompt addendum to the user prompt to avoid failure modes from the user ending the interaction incorrectly [^13]. We report an average score of 8 runs to ensure stable evaluation results.

### E.2.4 General benchmarks

#### Arena-Hard-v2.0.

We use the official evaluation metric of Arena-Hard-v2.0  and use GPT-4.1  as the judge model.

#### MultiChallenge.

We use the official evaluation metric of MultiChallenge  with o3-mini  as the judge model. This follows findings from the GPT-5 release that GPT-4o  frequently mis-scores complex responses, leading to underestimated results.

#### IFBench.

We use the official evaluation method of IFBench .

### E.2.5 Long Context benchmarks

#### LongBench v2.

We use the official evaluation method of LongBench v2 .

#### MRCR-8needle.

For MRCR-8needle  benchmark, we report the Area Under Curve (AUC) metric, following the protocol established by ContextArena [^14]. Specifically, we use the **AUC@128k** metric, which provides a single holistic score summarizing performance across context lengths up to 131,072 tokens.

The AUC is calculated by plotting the average retrieval accuracy for each context bin (ranging from 8k to 128k) against the bin’s maximum context length. We apply the trapezoidal rule on a linear scale to measure the area under the resulting curve, which is then normalized by the total context width (128k minus the initial bin size) to yield a percentage score between 0% and 100%. This metric effectively penalizes performance degradation as difficulty increases with longer context sequences.

#### FRAMES-Oracle.

We use the official evaluation metric of FRAMES. Since our focus is on long-context capabilities, we specifically report results for the **Oracle Prompt** subset. In this setting, the model is provided with the question alongside all ground-truth Wikipedia articles used during human annotation. This configuration serves as an upper bound for model performance, simulating a perfect retrieval system that delivers all relevant context to the model.

#### RepoQA.

We use the official evaluation method of REPOQA .

## E.3 Internal Evaluation - Benchmarks and Methodology

### E.3.1 Data Analysis Benchmark

To reliably assess Step 3.5 Flash’s ability to perform practical data-analysis tasks in the Claude Code environment, we develop an internal Data Analysis Benchmark for evaluating end-to-end analytical problem solving under realistic business constraints. The benchmark is constructed by systematically distilling senior practitioners’ tacit expertise into a rubric-grounded evaluation suite. This approach captures the ambiguity and contextual nuance of real-world analytics while ensuring consistent evaluation through standardized rubrics and verifiable ground-truth artifacts.

The benchmark is constructed using an expert-driven, rubric-based protocol to ensure domain authenticity and scoring reliability. Ten senior data analytics leaders from major Chinese internet companies, each with over 15 years of experience, contributed real-world business cases through structured interviews that elicited core analytical patterns and decision logic. This process yields representative tasks paired with expert-endorsed solution strategies.

Interview materials are normalized into machine-consumable tasks, each comprising a problem statement, a CSV dataset, a reference analysis, and a weighted checklist-style scoring rubric. The resulting benchmark contains 50 items spanning diverse analytical intents, with an average of 26.9 rubric items per task. Quality is ensured through iterative expert review, aligning task definitions, data, reference solutions, and evaluation criteria to improve validity and reproducibility.

We further implement a unified end-to-end evaluation framework covering task execution, automated scoring, and report synthesis. The framework supports code-based, research-oriented, and text-based analyses within a single pipeline, enabling scalable and reproducible evaluation across heterogeneous environments with low integration overhead.

#### Evaluation Method.

Each task is evaluated by a model-based evaluator that scores generated outputs against expert-defined rubrics, with results averaged over 3 identical runs to reduce stochastic variance and ensure reliable, comparable cross-model evaluation.

| **Model**       | **Avg@3(%)** |
|:----------------|-------------:|
| Claude Opus 4.5 |         45.0 |
| Step 3.5 Flash  |         39.6 |
| GPT-5.2         |         39.3 |
| Gemini 3.0 Pro  |         33.6 |
| Deepseek V3.2   |         27.9 |

Table 19: Evaluation Results on the Data Analysis Benchmark

#### Evaluation Results.

Table 19 presents the results on the Data Analysis Benchmark. Claude Opus 4.5 ranks first overall, while Step 3.5 Flash achieves a strong second place (39.58%) and remains very close to GPT-5.2 (39.31%). Its competitive performance may be partly related to relatively good adaptation to the Claude Code environment. In addition, Step 3.5 Flash demonstrates a favorable speed–capability trade-off, maintaining solid analytical quality while delivering faster responses. The results position Step 3.5 Flash as a highly efficient and competitive option for real-world data analysis tasks.

### E.3.2 Consulting and Recommendations Benchmark

To rigorously evaluate Step 3.5 Flash in real-world advisory scenarios, we curate a benchmark of 500 diverse queries sourced from authentic social platforms such as Reddit, Stack Exchange, and various community forums. These queries represent authentic user intent across everyday life, academic learning, entertainment, and professional workplace contexts.

Here, we implement an "Anchor-Based" scoring framework to evaluate candidate models. In this process, we first utilize leading models, including GPT-5.2, Claude Opus 4.5, and DeepSeek V3.2 to generate independent responses for each query. These high-level outputs are then synthesized and refined by human experts to create a Reference Response as Ground Truth. This reference serves as a high-quality "Anchor" with a standardized performance value of 88/100.

We then measure the performance of the models across four critical dimensions, applying a rigorous scoring rubric, including Usefulness, Logic, Instruction Following, and Tone. Usefulness assesses whether the model delivers a ready-to-use solution that meaningfully resolves the task with expert-level depth, actionable steps, and feasible recommendations. Logic evaluates factual accuracy and structural soundness, checking for hallucinations, incorrect citations, invalid conclusions, or causal and temporal inconsistencies, as well as overall coherence and argument flow. Instruction Following measures adherence to both explicit constraints (*e.g.*, formatting, length, and stated requirements) and implicit contextual expectations embedded in the user query. Tone assesses communicative quality, including appropriateness of language and register, clarity in unpacking complex reasoning, and calibrated expression that avoids overconfidence while clearly signaling uncertainty when appropriate.

We employ a Hybrid LLM-as-a-Judge system. Recognizing that different frontier models have distinct evaluative strengths, we assign specific scoring responsibilities as follows: Logic, Instruction Following, and Usefulness: These three dimensions are evaluated by GPT-5.2, leveraging its industry-leading capabilities in factual verification, constraint checking, and objective problem-solving. Tone: This dimension is evaluated by Claude Opus 4.5, utilizing its superior nuance in linguistic style, emotional calibration, and "human-like" resonance. Judge reliability is validated through an alignment study with human experts, yielding a high Pearson correlation between AI- and human-assigned scores. Final scores are computed using equal weighting across the four dimensions (25% each), ensuring a balanced assessment that jointly reflects technical correctness and communicative quality.

| **Model** | **Average** | **Usefulness** | **Logic** | **Tone** | **Instruction-following** |
|:---|:--:|:--:|:--:|:--:|:--:|
| GPT-5.2 | 77.8% | 77.2% | 81.9% | 73.0% | 79.6% |
| Kimi K2.5 | 72.2% | 77.1% | 62.1% | 72.7% | 77.3% |
| Gemini 3.0 Pro | 70.6% | 73.9% | 61.7% | 72.3% | 74.4% |
| Step 3.5 Flash | 70.5% | 73.3% | 62.1% | 72.4% | 74.2% |
| Deepseek V3.2 | 70.3% | 72.5% | 64.4% | 71.2% | 72.9% |
| GLM-4.7 | 70.3% | 73.5% | 61.5% | 72.5% | 73.6% |
| Claude Opus 4.5 | 68.5% | 69.7% | 66.5% | 65.9% | 72.1% |
| Mimo-V2 Flash | 67.9% | 71.5% | 58.0% | 70.6% | 71.4% |
| Minimax M2.1 | 67.1% | 70.7% | 60.1% | 67.2% | 70.4% |

Table 20: Evaluation results on the Consulting and Recommendations Benchmark

#### Evaluation Results.

Table 20 shows that Step 3.5 Flash achieves an average Score of 70.5% on the Consulting and Recommendations Benchmark, securing the 4th position overall. Step 3.5 Flash matches Gemini 3.0 Pro performance across all dimensions, achieving comparable Pro-level scores (70.5% vs. 70.6%) while offering substantially lower inference cost and latency. Unlike many fast models that trade speed for degraded reasoning quality, Step 3.5 Flash surpasses larger models in the Logic dimension, reducing hallucinations and logical failures and making it well suited for automated consulting workflows where factual integrity is critical.

### E.3.3 Step 3.5 Flash+ Step-GUI

To validate Step 3.5 Flash’s efficacy in real-world agentic scenarios, we evaluate on **AndroidDaily Hard** , a challenging benchmark designed for Chinese mobile application environments. This benchmark comprises compositional tasks spanning e-commerce transactions, multimedia interactions, and daily mobile operations, offering a naturalistic testbed for assessing GUI agent capabilities in complex, multi-step workflows representative of production deployments.

We empirically investigate two architectural instantiations: (1) **Step-GUI** , a lightweight on-device agent (Edge Only) that executes tasks autonomously using local computational resources, and (2) **Step 3.5 Flash+ Step-GUI**, an edge-cloud collaborative framework wherein Step 3.5 Flash functions as a cloud-based reasoning orchestrator that synthesizes high-level task plans, decomposes them into executable primitives via the GUI-MCP protocol, and delegates low-level control to the on-device Step-GUI agent. This hierarchical architecture exploits the complementary strengths of cloud-scale reasoning and edge efficiency: Step 3.5 Flash’s 11B active parameters enable sophisticated multi-step planning and contextual understanding, while Step-GUI ensures low-latency action execution and privacy-preserving local control.

#### Quantitative Results.

The edge-cloud collaborative paradigm achieves a success rate of **57.0%** on AndroidDaily Hard, substantially outperforming the edge-only baseline (**40.0%**). This result suggests that combining strong cloud-side reasoning with efficient edge execution is an effective strategy for navigating deployment constraints in multi-round agent interactions.

#### Architectural Generalization.

Critically, this collaborative pattern extends beyond mobile ecosystems to heterogeneous platforms including desktop computers and automotive infotainment systems. By decoupling cognitive orchestration (cloud) from embodied execution (edge), the framework establishes a scalable paradigm for deploying sophisticated agents in resource-constrained industrial environments—directly aligned with Step 3.5 Flash’s design objective of redefining the efficiency frontier for production-grade agentic systems. The results underscore that effective real-world agents require not only advanced reasoning capabilities but also architectures that harmonize computational distribution across infrastructure tiers.

## References

[1] DeepSeek-AI. DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention. 2025.

[2] Aohan Zeng, Xin Lv, Qinkai Zheng, Zhenyu Hou, Bin Chen, Chengxing Xie, Cunxiang Wang, Da Yin, et al. Glm-4.5: Agentic, reasoning, and coding (arc) foundation models. *arXiv preprint arXiv:2508.06471*, 2025.

[3] LLM-Core Xiaomi. MiMo-V2-Flash Technical Report. 2026. arXiv:2601.02780.

[4] Meituan LongCat Team, Bei Li, Bingye Lei, Bo Wang, Bolin Rong, Chao Wang, Chao Zhang, Chen Gao, et al. Longcat-flash technical report. *arXiv preprint arXiv:2509.01322*, 2025.

[5] Kimi Team, Yifan Bai, Yiping Bao, Guanduo Chen, Jiahao Chen, Ningxin Chen, Ruijue Chen, Yanru Chen, et al. Kimi k2: Open agentic intelligence. *arXiv preprint arXiv:2507.20534*, 2025.

[6] MiniMax Team. MiniMax-M2.1. 2025. <https://huggingface.co/MiniMaxAI/MiniMax-M2.1>

[7] OpenAI. GPT-5.2. 2025. <https://openai.com/index/introducing-gpt-5-2/>

[8] Google DeepMind. Gemini 3 ProModel Card. 2025. <https://storage.googleapis.com/deepmind-media/Model-Cards/Gemini-3-Pro-Model-Card.pdf>

[9] Anthropic. System card: Claude opus 4.5. 2025. <https://assets.anthropic.com/m/64823ba7485345a7/Claude-Opus-4-5-System-Card.pdf>

[10] Angelos Katharopoulos, Apoorv Vyas, Nikolaos Pappas, FranFleuret. Transformers are RNNs: fast autoregressive transformers with linear attention. *Proceedings of the 37th International Conference on Machine Learning*, 2020.

[11] HMMT. HMMT 2025 Feb. 2025. <https://www.hmmt.org/www/archive/282>

[12] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, et al. LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language Models for Code. *arXiv preprint arXiv:2403.07974*, 2024.

[13] OpenAI. Introducing SWE-bench Verified We’re releasing a human-validated subset of SWE-bench that more. 2024. <https://openai.com/index/introducing-swe-bench-verified/>

[14] John Yang, Kilian Lieret, Carlos E. Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, et al. SWE-smith: Scaling Data for Software Engineering Agents. 2025. arXiv:2504.21798.

[15] Sierra Research. tau2-bench. *://github.com/sierra-research/tau2-bench*, 2025.

[16] Mike A Merrill, Alexander G Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, et al. Terminal-Bench: Benchmarking Agents on Hard, Realistic Tasks in Command Line Interfaces. *arXiv preprint arXiv:2601.11868*, 2026.

[17] Jason Wei, Zhiqing Sun, Spencer Papay, Scott McKinney, Jeffrey Han, Isa Fulford, Hyung Won Chung, Alex Tachard Passos, et al. BrowseComp: A Simple Yet Challenging Benchmark for Browsing Agents. 2025. arXiv:2504.12516.

[18] Peilin Zhou, Bruce Leon, Xiang Ying, Can Zhang, Yifan Shao, Qichen Ye, Dading Chong, Zhiling Jin, et al. BrowseComp-ZH: Benchmarking Web Browsing Ability of Large Language Models in Chinese. 2025. arXiv:2504.19314.

[19] Grégoire Mialon, Clémentine Fourrier, Craig Swift, Thomas Wolf, Yann LeCun, Thomas Scialom. GAIA: a benchmark for General AI Assistants. 2023. arXiv:2311.12983.

[20] Kaiyuan Chen, Yixin Ren, Yang Liu, Xiaobo Hu, Haotong Tian, Tianbao Xie, Fangfu Liu, Haoye Zhang, et al. xbench: Tracking Agents Productivity Scaling with Profession-Aligned Real-World Evaluations. *arXiv preprint arXiv:2506.13651*, 2025.

[21] Manasi Sharma, Chen Bo Calvin Zhang, others. ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents. *arXiv preprint arXiv:2511.07685*, 2025.

[22] William Fedus, Barret Zoph, Noam Shazeer. Switch Transformers: Scaling to Trillion Parameter Models with Simple and Efficient Sparsity. *arXiv preprint arXiv:2101.03961*, 2021. doi:10.48550/arXiv.2101.03961. <https://arxiv.org/abs/2101.03961>

[23] Barret Zoph, Irwan Bello, Sameer Kumar, Nan Du, Yanping Huang, Jeff Dean, Noam Shazeer, William Fedus. ST-MoE: Designing Stable and Transferable Sparse Expert Models. 2022. arXiv:2202.08906.

[24] Nan Du, Yanping Huang, Andrew M Dai, Simon Tong, Dmitry Lepikhin, Yuanzhong Xu, Maxim Krikun, Yanqi Zhou, et al. GLaM: Efficient Scaling of Language Models with Mixture-of-Experts. *Proceedings of the 39th International Conference on Machine Learning*, 2022. <https://proceedings.mlr.press/v162/du22c.html>

[25] Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, et al. GShard: Scaling Giant Models with Conditional Computation and Automatic Sharding. 2020. arXiv:2006.16668.

[26] Damai Dai, Chengqi Deng, Chenggang Zhao, R. X. Xu, Huazuo Gao, Deli Chen, Jiashi Li, Wangding Zeng, et al. DeepSeekMoE: Towards Ultimate Expert Specialization in Mixture-of-Experts Language Models. 2024. arXiv:2401.06066.

[27] Rewon Child, Scott Gray, Alec Radford, Ilya Sutskever. Generating Long Sequences with Sparse Transformers. *CoRR*, 2019. arXiv:1904.10509.

[28] Fabian Gloeckle, Badr Youbi Idrissi, Baptiste Rozière, David Lopez-Paz, Gabriel Synnaeve. Better & faster large language models via multi-token prediction. *arXiv preprint arXiv:2404.19737*, 2024.

[29] DeepSeek-AI. DeepSeek-V3 Technical Report. *arXiv preprint arXiv:2412.19437*, 2024. doi:10.48550/arXiv.2412.19437. <https://arxiv.org/abs/2412.19437>

[30] LLM Xiaomi, Bingquan Xia, Bowen Shen, Dawei Zhu, Di Zhang, Gang Wang, Hailin Zhang, Huaqiu Liu, et al. MiMo: Unlocking the Reasoning Potential of Language Model–From Pretraining to Posttraining. *arXiv preprint arXiv:2505.07608*, 2025.

[31] Zihan Qiu, Zekun Wang, Bo Zheng, Zeyu Huang, Kaiyue Wen, Songlin Yang, Rui Men, Le Yu, et al. Gated Attention for Large Language Models: Non-linearity, Sparsity, and Attention-Sink-Free. 2025. arXiv:2505.06708.

[32] StepFun Team. Step3: Cost-Effective Multimodal Intelligence. <https://stepfun.ai/research/step3>

[33] OpenAI. GPT-OSS-120B & GPT-OSS-20B Model Card. 2025. arXiv:2508.10925.

[34] Keller Jordan, Yuchen Jin, Vlado Boza, Jiacheng You, Franz Cesista, Laker Newhouse, Jeremy Bernstein. Muon: An optimizer for hidden layers in neural networks. 2024. <https://kellerjordan.github.io/posts/muon/>

[35] Jason Wei, Nguyen Karina, Hyung Won Chung, Yunxin Joy Jiao, Spencer Papay, Amelia Glaese, John Schulman, William Fedus. Measuring short-form factuality in large language models. *arXiv preprint arXiv:2411.04368*, 2024.

[36] Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, et al. Group sequence policy optimization. *arXiv preprint arXiv:2507.18071*, 2025.

[37] Feng Yao, Liyuan Liu, Dinghuai Zhang, Chengyu Dong, Jingbo Shang, Jianfeng Gao. Your Efficient RL Framework Secretly Brings You Off-Policy RL Training. *Feng Yao’s Notion*, 2025. <https://fengyao.notion.site/off-policy-rl>

[38] Wenhan Ma, Hailin Zhang, Liang Zhao, Yifan Song, Yudong Wang, Zhifang Sui, Fuli Luo. Stabilizing moe reinforcement learning by aligning training and inference routers. *arXiv preprint arXiv:2510.11370*, 2025.

[39] Nicholas Metropolis, Arianna W Rosenbluth, Marshall N Rosenbluth, Augusta H Teller, Edward Teller. Equation of state calculations by fast computing machines. *The journal of chemical physics*, 1953.

[40] W Keith Hastings. Monte Carlo sampling methods using Markov chains and their applications. *Oxford University Press*, 1970.

[41] Thang Luong, Dawsen Hwang, Hoang H. Nguyen, Golnaz Ghiasi, Yuri Chervonyi, Insuk Seo, Junsu Kim, Garrett Bingham, et al. Towards Robust Mathematical Reasoning. 2025. arXiv:2511.01846.

[42] Jingcheng Hu, Yinmin Zhang, Shijie Shang, Xiaobo Yang, Yue Peng, Zhewei Huang, Hebin Zhou, Xin Wu, et al. PaCoRe: Learning to Scale Test-Time Compute with Parallel Coordinated Reasoning. 2026. arXiv:2601.05593.

[43] Building effective agents. *://www.anthropic.com/engineering/building-effective-agents*.

[44] Unrolling the Codex agent loop. *://openai.com/index/unrolling-the-codex-agent-loop/*.

[45] Charlie Victor Snell, Jaehoon Lee, Kelvin Xu, Aviral Kumar. Scaling LLM Test-Time Compute Optimally Can be More Effective than Scaling Parameters for Reasoning. *The Thirteenth International Conference on Learning Representations*, 2025. <https://openreview.net/forum?id=4FWAwZtd2n>

[46] Niklas Muennighoff, Zitong Yang, Weijia Shi, Xiang Lisa Li, Li Fei-Fei, Hannaneh Hajishirzi, Luke Zettlemoyer, Percy Liang, et al. s1: Simple test-time scaling. *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, 2025.

[47] Xinyu Yang, Yuwei An, Hongyi Liu, Tianqi Chen, Beidi Chen. Multiverse: Your Language Models Secretly Decide How to Parallelize and Merge Generation. *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025. <https://openreview.net/forum?id=r9YDEErKXU>

[48] Iz Beltagy, Matthew E. Peters, Arman Cohan. Longformer: The Long-Document Transformer. *arXiv:2004.05150*, 2020.

[49] Gemma Team, Aishwarya Kamath, Johan Ferret, others. Gemma 3 Technical Report. 2025. arXiv:2503.19786.

[50] Yaniv Leviathan, Matan Kalman, Yossi Matias. Fast inference from transformers via speculative decoding. *Proceedings of the 40th International Conference on Machine Learning*, 2023.

[51] Imanol Schlag, Kazuki Irie, Jürgen Schmidhuber. Linear transformers are secretly fast weight programmers. *International conference on machine learning*, 2021.

[52] Jikai Wang, Yi Su, Juntao Li, Qingrong Xia, Zi Ye, Xinyu Duan, Zhefeng Wang, Min Zhang. Opt-tree: Speculative decoding with adaptive draft tree structure. *Transactions of the Association for Computational Linguistics*, 2025.

[53] Yunfan Xiong, Ruoyu Zhang, Yanzeng Li, Lei Zou. DySpec: Faster speculative decoding with dynamic token tree structure. *World Wide Web*, 2025.

[54] Haoran You, Yichao Fu, Zheng Wang, Amir Yazdanbakhsh, Yingyan (Celine) Lin. When linear attention meets autoregressive decoding: towards more effective and efficient linearized large language models. *Proceedings of the 41st International Conference on Machine Learning*, 2024.

[55] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebron, Sumit Sanghai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. *Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing*, 2023. doi:10.18653/v1/2023.emnlp-main.298. <https://aclanthology.org/2023.emnlp-main.298/>

[56] Yuhui Li, Fangyun Wei, Chao Zhang, Hongyang Zhang. EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty. *International Conference on Machine Learning*, 2024.

[57] Gemma Team, Thomas Mesnard, Cassidy Hardin, Robert Dadashi, Surya Bhupatiraju, Shreya Pathak, Laurent Sifre, Morgane Rivière, et al. Gemma: Open Models Based on Gemini Research and Technology. 2024. arXiv:2403.08295.

[58] Team Cohere, :, Aakanksha, Arash Ahmadian, Marwan Ahmed, others. Command A: An Enterprise-Ready Large Language Model. 2025. arXiv:2504.00698.

[59] Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, Mike Lewis. Efficient Streaming Language Models with Attention Sinks. *The Twelfth International Conference on Learning Representations*, 2024. <https://openreview.net/forum?id=NG7sS51zVF>

[60] Mingjie Sun, Xinlei Chen, J Zico Kolter, Zhuang Liu. Massive Activations in Large Language Models. *First Conference on Language Modeling*, 2024. <https://openreview.net/forum?id=F7aAhfitX6>

[61] Xiangming Gu, Tianyu Pang, Chao Du, Qian Liu, Fengzhuo Zhang, Cunxiao Du, Ye Wang, Min Lin. When Attention Sink Emerges in Language Models: An Empirical View. *The Thirteenth International Conference on Learning Representations*, 2025. <https://openreview.net/forum?id=78Nn4QJTEN>

[62] John Jumper, Richard Evans, Alexander Pritzel, Tim Green, Michael Figurnov, Olaf Ronneberger, Kathryn Tunyasuvunakool, Russ Bates, et al. Highly accurate protein structure prediction with AlphaFold. *Nature*, 2021. doi:10.1038/s41586-021-03819-2. <https://www.nature.com/articles/s41586-021-03819-2>

[63] Zhixuan Lin, Evgenii Nikishin, Xu He, Aaron Courville. Forgetting Transformer: Softmax Attention with a Forget Gate. *The Thirteenth International Conference on Learning Representations*, 2025. <https://openreview.net/forum?id=q2Lnyegkr8>

[64] Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, Damai Dai. Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts. *arXiv preprint arXiv:2408.15664*, 2024. doi:10.48550/arXiv.2408.15664. <https://arxiv.org/abs/2408.15664>

[65] Yuxuan Cai, Xiaozhuan Liang, Xinghua Wang, Jin Ma, Haijin Liang, Jinwen Luo, Xinyu Zuo, Lisheng Duan, et al. FastMTP: Accelerating LLM Inference with Enhanced Multi-Token Prediction. 2025. arXiv:2509.18362.

[66] Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, et al. PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. *29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Volume 2 (ASPLOS ’24)*, 2024. doi:10.1145/3620665.3640366. <https://docs.pytorch.org/assets/pytorch2-2.pdf>

[67] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, Bryan Catanzaro. Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism. *arXiv preprint arXiv:1909.08053*, 2019.

[68] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Anand Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, et al. Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM. 2021. arXiv:2104.04473.

[69] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, Yuxiong He. ZeRO: Memory optimizations Toward Training Trillion Parameter Models. *SC20: International Conference for High Performance Computing, Networking, Storage and Analysis*, 2020. doi:10.1109/SC41405.2020.00024.

[70] Dennis Liu, Zijie Yan, Xin Yao, Tong Liu, Vijay Korthikanti, Evan Wu, Shiqing Fan, Gao Deng, et al. MoE Parallel Folding: Heterogeneous Parallelism Mappings for Efficient Large-Scale MoE Model Training with Megatron Core. 2025. arXiv:2504.14960.

[71] Wentao Guo, Mayank Mishra, Xinle Cheng, Ion Stoica, Tri Dao. SonicMoE: Accelerating MoE with IO and Tile-aware Optimizations. 2025. arXiv:2512.14080.

[72] Jeremy Bernstein, Laker Newhouse. Old Optimizer, New Norm: An Anthology. 2024. arXiv:2409.20325. doi:10.48550/arXiv.2409.20325.

[73] Noah Amsel, David Persson, Christopher Musco, Robert M. Gower. The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm. 2025. arXiv:2505.16932. doi:10.48550/arXiv.2505.16932.

[74] Zihan Qiu, Zeyu Huang, Bo Zheng, Kaiyue Wen, Zekun Wang, Rui Men, Ivan Titov, Dayiheng Liu, et al. Demons in the Detail: On Implementing Load Balancing Loss for Training Specialized Mixture-of-Expert Models. *arXiv preprint arXiv:2501.11873*, 2025. doi:10.48550/arXiv.2501.11873. <https://arxiv.org/abs/2501.11873>

[75] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, et al. Qwen3 Technical Report. *arXiv preprint arXiv:2505.09388*, 2025. doi:10.48550/arXiv.2505.09388. <https://arxiv.org/abs/2505.09388>

[76] Alec Radford, Jeff Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever. Language Models are Unsupervised Multitask Learners. 2019.

[77] Ruibin Xiong, Yunchang Yang, Di He, Kai Zheng, Shuxin Zheng, Chen Xing, Huishuai Zhang, Yanyan Lan, et al. On layer normalization in the transformer architecture. *International conference on machine learning*, 2020.

[78] Noam Shazeer. GLU Variants Improve Transformer. 2020. arXiv:2002.05202.

[79] Common Crawl. Common Crawl. *://commoncrawl.org*.

[80] Siming Huang, Tianhao Cheng, J. K. Liu, Jiaran Hao, Liuyihan Song, Yang Xu, J. Yang, Jiaheng Liu, et al. OpenCoder: The Open Cookbook for Top-Tier Code Large Language Models. 2025. arXiv:2411.04905.

[81] Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, Karthik R Narasimhan. SWE-bench: Can Language Models Resolve Real-world Github Issues?. *The Twelfth International Conference on Learning Representations*, 2024. <https://openreview.net/forum?id=VTF8yNQM66>

[82] Chunqiu Steven Xia, Yinlin Deng, Soren Dunn, Lingming Zhang. Agentless: Demystifying llm-based software engineering agents. *arXiv preprint arXiv:2407.01489*, 2024.

[83] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *Neurocomputing*, 2024.

[84] Wenhan Xiong, Jingyu Liu, Igor Molybog, Hejia Zhang, Prajjwal Bhargava, Rui Hou, Louis Martin, Rashi Rungta, et al. Effective long-context scaling of foundation models. *Proceedings of the 2024 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, 2024.

[85] Aixin Liu, Aoxue Mei, Bangcai Lin, Bing Xue, Bingxuan Wang, Bingzheng Xu, Bochao Wu, Bowei Zhang, et al. Deepseek-v3. 2: Pushing the frontier of open large language models. *arXiv preprint arXiv:2512.02556*, 2025.

[86] Yixin Ye, Zhen Huang, Yang Xiao, Ethan Chern, Shijie Xia, Pengfei Liu. LIMO: Less is More for Reasoning. 2025. arXiv:2502.03387.

[87] Fabio Pardo, Arash Tavakoli, Vitaly Levdik, Petar Kormushev. Time Limits in Reinforcement Learning. 2022. arXiv:1712.00378.

[88] Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Y. Tang, Manan Roongta, Colin Cai, Jeffrey Luo, et al. DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL. *://pretty-radio-b75.notion.site/DeepScaleR-Surpassing-O1-Preview-with-a-1-5B-Model-by-Scaling-RL-19681902c1468005bed8ca303013a4e2*, 2025.

[89] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, et al. Dapo: An open-source llm reinforcement learning system at scale. *arXiv preprint arXiv:2503.14476*, 2025.

[90] Jingcheng Hu, Yinmin Zhang, Qi Han, Daxin Jiang, Xiangyu Zhang, Heung-Yeung Shum. Open-Reasoner-Zero: An Open Source Approach to Scaling Up Reinforcement Learning on the Base Model. *arXiv preprint arXiv:2503.24290*, 2025.

[91] Minh-Thang Luong, Dawsen Hwang, Hoang H Nguyen, Golnaz Ghiasi, Yuri Chervonyi, Insuk Seo, Junsu Kim, Garrett Bingham, et al. Towards robust mathematical reasoning. *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, 2025.

[92] FranChollet. On the measure of intelligence. *arXiv preprint arXiv:1911.01547*, 2019.

[93] Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Chen Bo Calvin Zhang, Mohamed Shaaban, et al. Humanity’s Last Exam. 2025. arXiv:2501.14249.

[94] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. arXiv:2402.03300.

[95] Long Ouyang, Jeff Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, et al. Training language models to follow instructions with human feedback. 2022. arXiv:2203.02155.

[96] Lunjun Zhang, Arian Hosseini, Hritik Bansal, Mehran Kazemi, Aviral Kumar, Rishabh Agarwal. Generative Verifiers: Reward Modeling as Next-Token Prediction. 2025. arXiv:2408.15240.

[97] Ralph Allan Bradley, Milton E Terry. Rank analysis of incomplete block designs: I. the method of paired comparisons. *Biometrika*, 1952.

[98] Chen Hu, Haikuo Du, Heng Wang, Lin Lin, Mingrui Chen, Peng Liu, Ruihang Miao, Tianchi Yue, et al. Step-DeepResearch Technical Report. 2025. arXiv:2512.20491.

[99] Jia Li, Edward Beeching, Lewis Tunstall, Ben Lipkin, Roman Soletskyi, Shengyi Huang, Kashif Rasul, Longhui Yu, et al. Numinamath: The largest public dataset in ai4maths with 860k pairs of competition math problems and solutions. 2024.

[100] Alon Albalak, others. Big-Math: A Large-Scale, High-Quality Math Dataset for Reinforcement Learning in Language Models. *arXiv preprint arXiv:2502.17387*, 2025.

[101] Arindam Mitra, Hamed Khanpour, Corby Rosset, Ahmed Awadallah. Orca-Math: Unlocking the Potential of SLMs in Grade School Math. *arXiv preprint arXiv:2402.14830*, 2024.

[102] aslawliet. Olympiads. *://huggingface.co/datasets/aslawliet/olympiads*, 2024.

[103] aslawliet. CN-K12. *://huggingface.co/datasets/aslawliet/cn-k12*, 2024.

[104] Open-R1 Team. OpenR1-Math-220k. *://huggingface.co/datasets/open-r1/OpenR1-Math-220k*, 2025.

[105] X. He, others. DeepMath-103K: A Large-Scale, Challenging Math QA Benchmark. *arXiv preprint arXiv:2504.11456*, 2025.

[106] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, et al. DAPO: An Open-Source LLM Reinforcement Learning System at Scale. 2025. arXiv:2503.14476.

[107] Etash Guha, others. OpenThoughts: Data Recipes for Reasoning Models. *arXiv preprint arXiv:2506.04178*, 2025.

[108] Niklas Muennighoff, others. s1: Simple Test-Time Scaling. *://arxiv.org/abs/2501.19393*, 2025. arXiv:2501.19393.

[109] Yunjie Ji, Xiaoyu Tian, Sitong Zhao, Haotian Wang, Shuaiting Chen, Yiping Peng, Han Zhao, Xiangang Li. AM-Thinking-v1: Advancing the Frontier of Reasoning at 32B Scale. 2025. arXiv:2505.08311.

[110] LIMO Authors. Less is More for Reasoning: Semi-Parametric Math Reasoners. *arXiv preprint arXiv:2502.03387*, 2025.

[111] Rongao Li, Jie Fu, Bo-Wen Zhang, Tao Huang, Zhihong Sun, Chen Lyu, Guang Liu, Zhi Jin, et al. TACO: Topics in Algorithmic COde generation dataset. 2023. arXiv:2312.14852.

[112] Michael Luo, Sijun Tan, Roy Huang, Ameen Patel, Alpay Ariyak, Qingyang Wu, Xiaoxiang Shi, Rachel Xin, et al. DeepCoder: A Fully Open-Source 14B Coder at O3-mini Level. *://www.together.ai/blog/deepcoder*, 2025.

[113] Zihan Wang, Siyao Liu, Yang Sun, Hongyan Li, Kai Shen. CodeContests+: High-Quality Test Case Generation for Competitive Programming. 2025. arXiv:2506.05817.

[114] Guohao Li, Hasan Abed Al Kader Hammoud, Hani Itani, Dmitrii Khizbullin, Bernard Ghanem. CAMEL: Communicative Agents for "Mind" Exploration of Large Scale Language Model Society. 2023. arXiv:2303.17760.

[115] Akhiad Bercovich, Itay Levy, Izik Golan, Mohammad Dabbah, Ran El-Yaniv, Omri Puny, Ido Galil, Zach Moshe, et al. Llama-Nemotron: Efficient Reasoning Models. 2025. arXiv:2505.00949.

[116] Run-Ze Fan, Zengzhi Wang, Pengfei Liu. MegaScience: Pushing the Frontiers of Post-Training Datasets for Science Reasoning. *arXiv preprint arXiv:2507.16812*, 2025. <https://arxiv.org/abs/2507.16812>

[117] Wenting Zhao, Xiang Ren, Jack Hessel, Claire Cardie, Yejin Choi, Yuntian Deng. Wildchat: 1m chatgpt interaction logs in the wild. *arXiv preprint arXiv:2405.01470*, 2024.

[118] Junteng Liu, Yunji Li, Chi Zhang, Jingyang Li, Aili Chen, Ke Ji, Weiyu Cheng, Zijia Wu, et al. Webexplorer: Explore and evolve for training long-horizon web agents. *arXiv preprint arXiv:2509.06501*, 2025.

[119] Kuan Li, Zhongwang Zhang, Huifeng Yin, Liwen Zhang, Litu Ou, Jialong Wu, Wenbiao Yin, Baixuan Li, et al. WebSailor: Navigating Super-human Reasoning for Web Agent. *arXiv preprint arXiv:2507.02592*, 2025.

[120] Yuetai Li, Huseyin A Inan, Xiang Yue, Wei-Ning Chen, Lukas Wutschitz, Janardhan Kulkarni, Radha Poovendran, Robert Sim, et al. Simulating environments with reasoning models for agent training. *arXiv preprint arXiv:2511.01824*, 2025.

[121] Lianghong Guo, Yanlin Wang, Caihua Li, Wei Tao, Pengyu Yang, Jiachi Chen, Haoyu Song, Duyu Tang, et al. SWE-Factory: Your Automated Factory for Issue Resolution Training Data and Evaluation Benchmarks. 2026. arXiv:2506.10954.

[122] Jiaran Zhang, Luck Ma, Yanhao Li, Fanqi Wan, Di Qi, Xu Zhao, Jieyi Hou, Zhe Xie, et al. DockSmith: Scaling Reliable Coding Environments via an Agentic Docker Builder. 2026. arXiv:2602.00592.

[123] John Yang, Kilian Lieret, Carlos E Jimenez, Alexander Wettig, Kabir Khandpur, Yanzhe Zhang, Binyuan Hui, Ofir Press, et al. Swe-smith: Scaling data for software engineering agents. *arXiv preprint arXiv:2504.21798*, 2025.

[124] Jiayi Pan, Xingyao Wang, Graham Neubig, Navdeep Jaitly, Heng Ji, Alane Suhr, Yizhe Zhang. Training software engineering agents and verifiers with swe-gym. *arXiv preprint arXiv:2412.21139*, 2024.

[125] Naman Jain, Jaskirat Singh, Manish Shetty, Liang Zheng, Koushik Sen, Ion Stoica. R2e-gym: Procedural environments and hybrid verifiers for scaling open-weights swe agents. *arXiv preprint arXiv:2504.07164*, 2025.

[126] Ibragim Badertdinov, Alexander Golubev, Maksim Nekrashevich, Anton Shevtsov, Simon Karasik, Andrei Andriushchenko, Maria Trofimova, Daria Litvintseva, et al. SWE-rebench: An Automated Pipeline for Task Collection and Decontaminated Evaluation of Software Engineering Agents. *arXiv preprint arXiv:2505.20411*, 2025.

[127] Qijia Shen, Jay Rainton, Aznaur Aliev, Ahmed Awelkair, Boyuan Ma, Zhiqi Huang, Yuzhen Mao, Wendong Fan, et al. SETA: Scaling Environments for Terminal Agents. 2026.

[128] Xiaozhi Wang, Tianyu Gao, Zhaocheng Zhu, Zhengyan Zhang, Zhiyuan Liu, Juanzi Li, Jian Tang. KEPLER: A unified model for knowledge embedding and pre-trained language representation. *Transactions of the Association for Computational Linguistics*, 2021.

[129] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, et al. DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning. *Nature*, 2025. doi:10.1038/s41586-025-09422-z. <http://dx.doi.org/10.1038/s41586-025-09422-z>

[130] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, et al. Qwen3 Technical Report. 2025. arXiv:2505.09388.

[131] Xingyao Wang, Boxuan Li, Yufan Song, Frank F Xu, Xiangru Tang, Mingchen Zhuge, Jiayi Pan, Yueqi Song, et al. Openhands: An open platform for ai software developers as generalist agents. *arXiv preprint arXiv:2407.16741*, 2024.

[132] John Yang, Carlos E Jimenez, Alexander Wettig, Kilian Lieret, Shunyu Yao, Karthik Narasimhan, Ofir Press. Swe-agent: Agent-computer interfaces enable automated software engineering. *Advances in Neural Information Processing Systems*, 2024.

[133] Inc. Kilo Code. Move at Kilo Speed. *://kilo.ai/*, 2026.

[134] Roo Code. Your AI Software Engineering Team is here. *://roocode.com/*, 2026.

[135] ANTHROPIC PBC. Autocomplete finishes lines. Claude Code finishes features. *://claude.com/product/claude-code*, 2026.

[136] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, et al. Challenging BIG-Bench Tasks and Whether Chain-of-Thought Can Solve Them. 2022. arXiv:2210.09261.

[137] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, Jacob Steinhardt. Measuring Massive Multitask Language Understanding. 2020. arXiv:2009.03300.

[138] Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, et al. Are We Done with MMLU?. 2024. arXiv:2406.04127.

[139] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, et al. MMLU-Pro: A More Robust and Challenging Multi-Task Language Understanding Benchmark. 2024. arXiv:2406.01574.

[140] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, Yejin Choi. HellaSwag: Can a Machine Really Finish Your Sentence?. 2019. arXiv:1905.07830.

[141] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, Yejin Choi. WinoGrande: An Adversarial Winograd Schema Challenge at Scale. 2019. arXiv:1907.10641.

[142] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, Samuel R. Bowman. GPQA: A Graduate-Level Google-Proof Q&A Benchmark. 2023. arXiv:2311.12022.

[143] Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, King Zhu, Minghao Liu, Yiming Liang, et al. SuperGPQA: Scaling LLM Evaluation across 285 Graduate Disciplines. 2025. arXiv:2502.14739.

[144] OpenAI. SimpleQA. *://github.com/openai/simple-evals*, 2024.

[145] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, et al. Training Verifiers to Solve Math Word Problems. 2021. arXiv:2110.14168.

[146] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, Jacob Steinhardt. Measuring Mathematical Problem Solving With the MATH Dataset. 2021. arXiv:2103.03874.

[147] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, et al. Evaluating Large Language Models Trained on Code. 2021. arXiv:2107.03374.

[148] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, et al. Program Synthesis with Large Language Models. 2021. arXiv:2108.07732.

[149] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, Lingming Zhang. Is Your Code Generated by ChatGPT Really Correct? Rigorous Evaluation of Large Language Models for Code Generation. 2023. arXiv:2305.01210.

[150] Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, et al. MultiPL-E: A Scalable and Extensible Approach to Benchmarking Neural Code Generation. 2022. arXiv:2208.08227.

[151] Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv, et al. C-Eval: A Multi-Level Multi-Discipline Chinese Evaluation Suite for Foundation Models. 2023. arXiv:2305.08322.

[152] Haonan Li, Yixuan Zhang, Fajri Koto, Yifei Yang, Hai Zhao, Yeyun Gong, Nan Duan, Timothy Baldwin. CMMLU: Measuring massive multitask language understanding in Chinese. 2023. arXiv:2306.09212.

[153] Yancheng He, Shilong Li, Jiaheng Liu, Yingshui Tan, Weixun Wang, Hui Huang, Xingyuan Bu, Hangyu Guo, et al. Chinese SimpleQA: A Chinese Factuality Evaluation for Large Language Models. 2024. arXiv:2411.07140.

[154] Long Phan, Tony CY Pang, Adam Wecker, Yifan Xiong, Dan Hendrycks, others. Humanity’s Last Exam. 2025. arXiv:2501.14249.

[155] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Banghua Zhu, Joseph E. Gonzalez, Ion Stoica. From Live Data to High-Quality Benchmarks: The Arena-Hard Pipeline. 2024. <https://lmsys.org/blog/2024-04-19-arena-hard/>

[156] Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, Hannaneh Hajishirzi. Generalizing Verifiable Instruction Following. *arXiv preprint arXiv:2507.02833*, 2025.

[157] Ved Sirdeshmukh, Kaustubh Deshpande, Johannes Mols, Lifeng Jin, Ed-Yeremai Cardona, Dean Lee, Jeremy Kritz, Willow Primack, et al. MultiChallenge: A Realistic Multi-Turn Conversation Evaluation Benchmark Challenging to Frontier LLMs. 2025. arXiv:2501.17399.

[158] Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, et al. LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks. 2024. arXiv:2412.15204. doi:10.48550/arXiv.2412.15204.

[159] Kiran Vodrahalli, Santiago Ontanon, Nilesh Tripuraneni, Kelvin Xu, Sanil Jain, Rakesh Shivanna, Jeffrey Hui, Nishanth Dikkala, et al. Michelangelo: Long context evaluations beyond haystacks via latent structure queries. *arXiv preprint arXiv:2409.12640*, 2024.

[160] Satyapriya Krishna, Kalpesh Krishna, Anhad Mohananey, Steven Schwarcz, Adam Stambler, Shyam Upadhyay, Manaal Faruqui. Fact, fetch, and reason: A unified evaluation of retrieval-augmented generation. *Proceedings of the 2025 Conference of the Nations of the Americas Chapter of the Association for Computational Linguistics: Human Language Technologies (Volume 1: Long Papers)*, 2025.

[161] Jiawei Liu, Jia Le Tian, Vijay Daita, Yuxiang Wei, Yifeng Ding, Yuhan Katherine Wang, Jun Yang, Lingming Zhang. RepoQA: Evaluating Long Context Code Understanding. 2024. arXiv:2406.06025.

[162] Bowen Peng, Jeffrey Quesnelle, Honglu Fan, Enrico Shippole. YaRN: Efficient Context Window Extension of Large Language Models. 2023. arXiv:2309.00071.

[163] Tianyu Gao, Alexander Wettig, Luxi He, Yihe Dong, Sadhika Malladi, Danqi Chen. Metadata Conditioning Accelerates Language Model Pre-training. *International Conference on Machine Learning (ICML)*, 2025.

[164] Zeyuan Allen-Zhu, Yuanzhi Li. Physics of Language Models: Part 3.3, Knowledge Capacity Scaling Laws. *arXiv preprint arXiv:2404.05405*, 2024.

[165] Dongyang Fan, Diba Hashemi, Sai Praneeth Karimireddy, Martin Jaggi. Beyond URLs: Metadata Diversity and Position for Efficient LLM Pretraining. 2025. arXiv:2511.21613.

[166] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

[167] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, et al. Program synthesis with large language models. *arXiv preprint arXiv:2108.07732*, 2021.

[168] Colin White, Samuel Dooley, Manley Roberts, Arka Pal, Ben Feuer, Siddhartha Jain, Ravid Shwartz-Ziv, Neel Jain, et al. LiveBench: A Challenging, Contamination-Limited LLM Benchmark. 2025. arXiv:2406.19314.

[169] MAA. American Invitational Mathematics Examination - AIME. *American Invitational Mathematics Examination - AIME*, 2024. <https://maa.org/math-competitions/american-invitational-mathematics-examination-aime>

[170] MAA. American Invitational Mathematics Examination - AIME. *American Invitational Mathematics Examination - AIME*, 2025. <https://maa.org/math-competitions/american-invitational-mathematics-examination-aime>

[171] Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions. *arXiv preprint arXiv:2505.23281*, 2025.

[172] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, Le Hou. Instruction-Following Evaluation for Large Language Models. 2023. arXiv:2311.07911.

[173] Bill Yuchen Lin, Yuntian Deng, Khyathi Chandu, Faeze Brahman, Abhilasha Ravichander, Valentina Pyatkin, Nouha Dziri, Ronan Le Bras, et al. WildBench: Benchmarking LLMs with Challenging Tasks from Real Users in the Wild. 2024. arXiv:2406.04770.

[174] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, Boris Ginsburg. RULER: What’s the Real Context Size of Your Long-Context Language Models?. 2024. arXiv:2404.06654. doi:10.48550/arXiv.2404.06654.

[175] Howard Yen, Tianyu Gao, Minmin Hou, Ke Ding, Daniel Fleischer, Peter Izsak, Moshe Wasserblat, Danqi Chen. HELMET: How to Evaluate Long-Context Language Models Effectively and Thoroughly. 2024. arXiv:2410.02694. doi:10.48550/arXiv.2410.02694.

[176] Yang Zhou, Hongyi Liu, Zhuoming Chen, Yuandong Tian, Beidi Chen. GSM-Infinite: How Do Your LLMs Behave over Infinitely Increasing Context Length and Reasoning Complexity?. 2025. arXiv:2502.05252. doi:10.48550/arXiv.2502.05252.

[177] Yongqi An, Xu Zhao, Tao Yu, Ming Tang, Jinqiao Wang. Systematic Outliers in Large Language Models. *The Thirteenth International Conference on Learning Representations*, 2025. <https://openreview.net/forum?id=rLX7Vyyzus>

[178] Alexander Wettig, Kyle Lo, Sewon Min, Hannaneh Hajishirzi, Danqi Chen, Luca Soldaini. Organize the Web: Constructing Domains Enhances Pre-Training Data Curation. 2025. arXiv:2502.10341.

[179] Dan Su, Kezhi Kong, Ying Lin, Joseph Jennings, Brandon Norick, Markus Kliegl, Mostofa Patwary, Mohammad Shoeybi, et al. Nemotron-CC: Transforming Common Crawl into a Refined Long-Horizon Pretraining Dataset. 2025. arXiv:2412.02595.

[180] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, et al. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models. 2024. arXiv:2402.03300.

[181] Fan Zhou, Zengzhi Wang, Nikhil Ranjan, Zhoujun Cheng, Liping Tang, Guowei He, Zhengzhong Liu, Eric P. Xing. MegaMath: Pushing the Limits of Open Math Corpora. 2025. arXiv:2504.02807.

[182] Loubna Ben Allal, Anton Lozhkov, Elie Bakouch, Gabriel Martín Blázquez, Guilherme Penedo, Lewis Tunstall, Andrés Marafioti, Hynek Kydlíček, et al. SmolLM2: When Smol Goes Big – Data-Centric Training of a Small Language Model. 2025. arXiv:2502.02737.

[183] Zihan Zheng, Zerui Cheng, Zeyu Shen, Shang Zhou, Kaiyuan Liu, Hansen He, Dongruixuan Li, Stanley Wei, et al. LiveCodeBench Pro: How Do Olympiad Medalists Judge LLMs in Competitive Programming?. *arXiv preprint arXiv:2506.11928*, 2025.

[184] Anonymous. AutoCode: LLMs as Problem Setters for Competitive Programming. *The Fourteenth International Conference on Learning Representations*, 2026. <https://openreview.net/forum?id=F96nsbbhXC>

[185] Shanghaoran Quan, Jiaxi Yang, Bowen Yu, Bo Zheng, Dayiheng Liu, An Yang, Xuancheng Ren, Bofei Gao, et al. CodeElo: Benchmarking Competition-level Code Generation of LLMs with Human-comparable Elo Ratings. 2025. arXiv:2501.01257.

[186] OpenAI, Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, et al. GPT-4 Technical Report. 2024. arXiv:2303.08774.

[187] OpenAI. OpenAI o3-mini. 2025. <https://openai.com/index/openai-o3-mini/>

[188] OpenAI. Introducing GPT-5. 2025. <https://openai.com/index/introducing-gpt-5/>

[189] Haolong Yan, Jia Wang, Xin Huang, Yeqing Shen, Ziyang Meng, Zhimin Fan, Kaijun Tan, Jin Gao, et al. Step-gui technical report. *arXiv preprint arXiv:2512.15431*, 2025.

[^1]: https://openrouter.ai

[^2]: https://codeforces.com/

[^3]: https://github.com/allenai/open-instruct/tree/main/open_instruct/IFEvalG

[^4]: https://huggingface.co/datasets/stepfun-ai/CF-Div2-Stepfun

[^5]: https://huggingface.co/datasets/openai/mrcr

[^6]: https://www.cms.org.cn/Home/comp/comp/cid/12.html

[^7]: https://github.com/suzgunmirac/BIG-Bench-Hard/tree/main/cot-prompts

[^8]: https://huggingface.co/datasets/stepfun-ai/CF-Div2-Stepfun

[^9]: https://pypy.org/

[^10]: https://github.com/anthropics/claude-code

[^11]: https://huggingface.co/datasets/zai-org/terminal-bench-2-verified

[^12]: https://github.com/sierra-research/tau2-bench/pulls/chrisgorgo

[^13]: https://github.com/anthropics/model-cards/tree/main/claude-opus-4-5-20251101/tau2

[^14]: https://contextarena.ai/
