# NextStep-1.1

[Official source](https://stepfun-ai.github.io/NextStep-1/nextstep_1p1_blog/)

As shown in Fig. 1, NextStep-1.1 effectively addresses the visualization failure cases observed in NextStep-1 and delivers substantial improvements in overall image quality through extended training schedules and stable post-training.

Initialized from the NextStep-1 (256px) checkpoint, we perform continued pre-training for 300K steps at 256 resolution with a learning rate of 1e-4. This is followed by 20K steps at 512 resolution to enhance high-resolution generation capability. Finally, we conduct a 20K-step annealing phase using high-quality curated data, resulting in the NextStep-1.1-Pretrain model.

Starting from the NextStep-1.1-Pretrain model, we adopt full-parameter fine-tuning using FlowGRPO [1], with a composite reward model consisting of PickScore [3] (Human Preference Alignment) and OCR-based supervision [4] (Text Rendering).

As shown in Fig. 2, the original FlowGRPO configuration exhibits instability when applied to the autoregressive-like NextStep-1.1-Pretrain model. This instability manifests as gradient norm spikes and occasional collapse, reward hacking behaviors in generated images, and a consistent decline in PickScore reward during training.

To address these issues, we introduce a stabilized post-training strategy tailored for the autoregressive generation paradigm. As shown in Fig. 3, the resulting NextStep-GRPO framework significantly improves optimization stability, mitigates reward hacking, and maintains sustained reward growth throughout training. Empirically, this leads to better alignment, improved text rendering fidelity, and enhanced visual coherence.

While FlowGRPO has demonstrated strong empirical performance in diffusion models [5], directly applying it to the autoregressive NextStep-1 architecture introduces substantial instability. The root cause lies in several off-policy behaviors and numerical mismatches that become amplified under sequential generation. To resolve these challenges, we move from FlowGRPO to NextStep-GRPO, a strictly on-policy formulation that shifts the focus from aggressive convergence to stable optimization, controlled reward learning, and long-term performance scalability.

1. Re-computation for Training-Inference Consistency: Autoregressive models under BF16 precision suffer from accumulated numerical errors: token-by-token sampling diverges from the parallel processing used during training. To bridge this gap, we implement a two-stage sampling mechanism. We first generate the image token-by-token, then feed the complete text-image sequence back into the LLM backbone to recompute log-probabilities in parallel. This ensures that the log-probability computation aligns strictly with the parallel training paradigm, eliminating numerical discrepancies caused by sequential sampling.

2. Disabling CFG for Stability and Exploration: Classifier-Free Guidance (CFG) acts as an amplifier for BF16 numerical errors by scaling the delta between conditional and unconditional logits. Furthermore, CFG reduces output variance, thereby shrinking the exploration space essential for GRPO. Consequently, we disable CFG during training. As shown in Fig. 2, while this lowers the initial performance baseline, it significantly stabilizes the optimization trajectory and ultimately yields higher final rewards.

3. Strictly On-Policy Optimization: The original FlowGRPO enables multiple weight updates per epoch across different timesteps, causing the model weights to drift from the sampling snapshot—a technically off-policy behavior. To enforce strict on-policy consistency, we restrict optimization to a single timestep per iteration, adhering to a "one sampling step, one weight update" protocol.

4. Numerical Stability via FlowCPS: FlowGRPO involves division by small floating-point values in its log-probability computation, making it susceptible to gradient explosion when processing outlier samples. To mitigate this, we adopt the FlowCPS [2] formulation for computing log-probabilities, which offers superior numerical stability.

5. Online Rejection Sampling: To maximize sample efficiency, NextStep-GRPO implements online rejection sampling. We discard prompt groups where the reward distribution exhibits either a high mean (indicating trivial samples) or a low standard deviation (indicating collapsed exploration), as these fail to provide the necessary contrastive signals for effective reinforcement learning.

As shown in Tab. 2, we evaluate NextStep-GRPO in a standard diffusion setting using the same base model (SD3.5-Medium [5]) and identical reward models as FlowGRPO. The results demonstrate that the stabilized NextStep-GRPO achieves performance comparable to FlowGRPO, while maintaining its improved training stability properties. Notably, NextStep-GRPO slightly outperforms FlowGRPO on both PickScore and OCR metrics, indicating that the proposed stabilization strategies do not compromise performance when applied to diffusion architectures.
