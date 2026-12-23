# MiniMax-M4: Scaling Model Intelligence Under Compute Constraints

[Official source](https://arxiv.org/abs/2612.11484)

We present MiniMax-M4, an open-weight, natively multimodal Mixture-of-Experts (MoE) model with 2.74T total parameters, 66B active parameters per token, and a 1M-token context window. To continue scaling model intelligence, we maximize compute efficiency through deep model–system co-design while expanding our usable compute capacity across a broader range of accelerators. Through hardware-aware model design, we push training and inference workloads to the hardware power wall, achieving high compute utilization. To mitigate HBM capacity constraints across diverse hardware, we introduce MiniMax Sparse Attention 2 (MSA2) alongside MFlashKV, enabling runtime KV caches to be offloaded directly to SSDs without compromising latency. Building on these foundations, we adopt a scale- out-then-scale-in strategy to scale the compute devoted to reinforcement learning (RL): we scale out across multiple clusters, collaborating with domain experts to train specialized models in parallel, and then scale in by consolidating their capabilities into a single unified model via multi-teacher on-policy distillation (MOPD). Evaluations show that M4 advances the intelligence frontier of open-weight models, demonstrating competitive performance on long-horizon coding and agentic tasks. At the same time, it delivers high inference efficiency—on the Ascend 950DT accelerator, M4 achieves higher throughput and lower latency than many smaller open-weight models running on GB300.

![Figure 1](../../figures/minimax/minimax-m4-technical-report/figure-01.png)

Figure 1

p. 1

![Figure 2](../../figures/minimax/minimax-m4-technical-report/figure-02.png)

Figure 2 | Overview of MiniMax-M4 post-training and RL scaling. Left: Built upon model–system–hardware co-design, post-training scales out 28 domain-specialized RL experts across multiple domains and scales in via multi-teacher on-policy distillation (MOPD) into a single model with frontier coding and agency at low latency and high throughput. Right: Scaling up RL compute from small- to large-scale regimes yields non-saturating gains on the Composite Benchmark Index, with ongoing training (dashed arrow and shaded band) projecting continued scaling into the unexplored compute regime.

p. 4

![Figure 3](../../figures/minimax/minimax-m4-technical-report/figure-03.png)

Figure 3

p. 5

![Figure 6](../../figures/minimax/minimax-m4-technical-report/figure-04.png)

Figure 6 | Relative sparse attention kernel TFLOP/s for QSA, GLM DSA, DeepSeek-V4-Pro Compressed Sparse Attention (CSA), MSA, and MSA2 (MSA = 1×). Left: BF16 training. Right: FP8 prefill and decode.

p. 11
