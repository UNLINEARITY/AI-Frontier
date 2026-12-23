# MobileLLM-R2: Advancing On-Device Language Models from Reasoning to Agents

[Official source](https://arxiv.org/abs/2611.39870)

## 1 Introduction

Recent progress in agentic AI, where models plan, call tools, and act autonomously (Yao et al., 2022; Schick et al., 2023; Gao et al., 2023), has been driven largely by frontier-scale models trained by a small number of well-resourced labs (e.g., Claude (Anthropic, 2024) and Kimi K2 (Team et al., 2025)). This concentration means that architectural and training innovations for agentic capability rarely reach the broader community: most teams that need an agentic model for a specific, in-domain task are limited to prompting or lightly fine-tuning an existing frontier or open-weight model, rather than participating in how such capability is built from the ground up. Yet a growing number of agentic systems are shifting toward small, specialized models (e.g., Octopus v2 (Chen and Li, 2024), TinyAgent (Erdogan et al., 2024), Hammer (Lin et al., 2024)) precisely because narrow, tool-heavy workloads do not require frontier-scale general intelligence; they require reliability, low latency, and low cost on a bounded task distribution. Meanwhile, mobile device manufacturers are also

exploring a new interaction paradigm in which language models serve as an intelligent interface between users and applications, translating natural-language intentions into coordinated actions (Apple; Google, 2025; HONOR, 2024). These developments raise a fundamental question: how can reliable agentic capabilities be developed from scratch within the stringent model capacity and computational constraints of on-device deployment? To investigate this question, we focus on a deployment-relevant model size of 2.5B parameters, with our model requiring only 3.0 GiB of inference memory at a 32K-token context under weight and KV-cache quantization on an Apple M4 Max, suggesting memory feasibility on commodity mobile devices.

Existing recipes for small agentic models formulate agentic capability acquisition primarily as a post-training problem: they curate supervised fine-tuning or distillation data over tool-calling trajectories while treating pre-training as a fixed, off-the-shelf ingredient (see, e.g., ToolLLM (Qin et al., 2024), APIGen (Liu et al., 2024b), ToolACE (Liu et al., 2025), APIGen-MT (Prabhakar et al., 2026)). This practice implicitly assumes that any reasonably capable pre-trained model can reach a similar agentic endpoint when paired with a sufficiently strong post-training recipe. Our findings challenge this assumption. Through interventions across the training pipeline, we find that downstream agentic trainability is path-dependent: the composition and serialization of pre-training data substantially affect both the data efficiency and the attainable performance of subsequent agentic post-training. Introducing the same capability only during post-training does not close this gap within the data regime we study.

Establishing a balanced capability foundation from scratch is particularly challenging for small models, where limited capacity makes data relevance and cross-domain capability interactions especially consequential. We recursively optimize pre-training and mid-training data mixtures through influence-based data selection and model performance feedback, and introduce synthetic cross-domain bridge data to mitigate capability competition rather than simply reweighting competing domains. Beyond data composition, we investigate which

pre-training signals predict downstream learnability. We identify sampling lift, ∆k = pass @k −pass @1 (Brown et al., 2024; Chen et al., 2021), as a complementary signal to zero-shot accuracy that captures solvable capability beyond single-sample performance. We further find that pre-trained capabilities differ substantially in their predictive power for downstream agentic performance, motivating a readiness predictor that guides checkpoint selection and identifies diminishing returns during pre-training.

Building on this foundation, we jointly train on long-horizon reasoning and multi-turn agentic trajectories during SFT, enabling a compact model to accommodate distinct reasoning patterns. We further find that effective on-policy distillation (OPD) requires both structural and behavioral alignment during SFT, as interaction protocols and learned behavioral patterns persist in student rollouts. We establish this alignment through chat template adaptation and teacher rewriting of SFT solutions. For multi-turn agentic tasks, where student actions alter subsequent interaction states, we generalize teacher rewriting from initial prompts to student-induced intermediate states, allowing the teacher to complete the remaining interaction.

We validate these findings end-to-end across both agentic and general reasoning capabilities. We use SWE- Bench Verified as our primary agentic benchmark, as it requires multi-turn planning, tool invocation, error recovery, and long-horizon state tracking, which are foundational capabilities for application-level agents. With only 1.2T pre-training tokens, roughly 30× fewer than Qwen3-1.7B (Yang et al., 2025), our 2.5B-parameter model achieves the highest accuracy on AIME’24 (59.4%), LiveCodeBench (47.3%), and SWE-Bench Verified (30.9%) among evaluated models up to 7.3B parameters, with a substantial 15.3-percentage-point lead on SWE-Bench Verified, as shown in Figure 1. Our training pipeline relies predominantly on publicly available data sources, with detailed data compositions provided in Tables 2, 3, and 7.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/1d/1dcf8f0b0ce39cd23f7ae1bb7d1ed9c19330698c3df654b588ae7333c6d6c779.png)

Figure 1 Performance comparison across reasoning, coding, and agentic benchmarks. With only 2.5B parameters and 1.2T pre-training tokens, MobileLLM-R2 outperforms OLMo-3-7B-Instruct (7.3B parameters, 5.9T pre-training tokens) on five of the six benchmarks shown, spanning mathematical reasoning, coding, and agentic tasks. Notably, MobileLLM-R2 achieves the highest accuracy on AIME’24, LiveCodeBench, SWE-Bench Verified, and Aider Polyglot among all evaluated models, surpassing the strongest baseline by 15.3 percentage points on SWE-Bench Verified. Full results are reported in Table 9.

p. 2

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/a3/a326256a94a789c358d1ea61ec9b2cfab0dd0d0388dbe4162a9b58e59ca82e57.png)

Figure 2 Overall training pipeline of MobileLLM-R2.

p. 3

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f8/f85c16765c52a8d5b11798506f29e64f928027358ba019506fa8708c7b5f3660.png)

Figure 3 Data curation pipeline. Stage 1 (mixture selection): automatic data mixing derives candidate mixtures over the data pool, which includes synthetic bridge data, by influence-based sample selection in simulated runs; candidates are ranked by zero-shot scores averaged within and then across capability categories, together with sampling lift, and the best becomes the final mixture w⋆ . Stage 2 (full-scale run): pre-training on w⋆ is monitored by a readiness predictor, fit once on post-trained checkpoints, to detect diminishing returns.

p. 4

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/7c/7cc78f690fab24d0faa403eea932904eedfcdd2896cf5bef3a9374e4948eb60b.png)

Figure 4 Sampling lift provides an early signal of post-training potential. Later in pre-training, pass @1 keeps improving while pass @16 saturates or declines, shrinking the sampling lift ∆16 = pass @16 − pass @1. This indicates that less solvable capability remains beyond the model’s most likely output. This shrinkage coincides with diminishing post-training gains: checkpoints with a plateauing ∆16 improve little after post-training. The data-improvement loop therefore uses ∆16 as a predictor input.

p. 7
