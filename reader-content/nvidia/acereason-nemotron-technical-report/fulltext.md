---
id: nvidia:acereason-nemotron-technical-report
title: AceReason-Nemotron: Advancing Math and Code Reasoning through Reinforcement Learning
source_url: https://arxiv.org/abs/2505.16400
source_sha256: 29e0386797a739eea1c83300f71f02388f33fb9e6e39bacbdd254e2588509dca
ocr_sha256: d3e1fe43183a7f64251af1ac6318625c7442f4aab021cd1827b3f2ae38189f9a
---

# AceReason-Nemotron: Advancing Math and Code Reasoning through Reinforcement Learning

Yang Chen $^{*‡}$, Zhuolin Yang $^{*‡}$, Zihan Liu, Chankyu Lee, Peng Xu, Mohammad Shoeybi, Bryan Catanzaro, Wei Ping $^{†‡}$

## Abstract

Despite recent progress in large-scale reinforcement learning (RL) for reasoning, the training recipe for building high-performing reasoning models remains elusive. Key implementation details of frontier models, such as DeepSeek-R1, including data curation strategies and RL training recipe, are often omitted. Moreover, recent research indicates distillation remains more effective than RL for smaller models. In this work, we demonstrate that large-scale RL can significantly enhance the reasoning capabilities of strong, small- and mid-sized models, achieving results that surpass those of state-of-the-art distillation-based models. We systematically study the RL training process through extensive ablations and propose a simple yet effective approach: first training on math-only prompts, then on code-only prompts. Notably, we find that math-only RL not only significantly enhances the performance of strong distilled models on math benchmarks (e.g., +14.6% / +17.2% on AIME 2025 for the 7B / 14B models), but also code reasoning tasks (e.g., +6.8% / +5.8% on LiveCodeBench for the 7B / 14B models). In addition, extended code-only RL iterations further improve code benchmark performance with minimal or no degradation in math results. We develop a robust data curation pipeline to collect challenging prompts with high-quality, verifiable answers and test cases to enable verification-based RL across both domains. Finally, we identify key experimental insights, including curriculum learning with progressively increasing response lengths and the stabilizing effect of on-policy parameter updates. We find that RL not only elicits the foundational reasoning capabilities acquired during pretraining and supervised fine-tuning (e.g., distillation), but also pushes the limits of the model's reasoning ability, enabling it to solve problems that were previously unsolvable. We release the model at: https://huggingface.co/nvidia/AceReason-Nemotron-14B.

![](images/c5646d1ed283a2221b25dc68dbeccbce6b49e06e0c196c80552b2f7aab33bf69.webp)  
Figure 1: Benchmark accuracy of AceReason-Nemotron-7B/14B on AIME25 (avg@64) and LiveCodeBench v5 (2024.08 - 2025.02, avg@8) using 32,768 output length.

## Contents

1 Introduction 3   
2 Related Work 4   
3 Method 4   
3.1 Framework 4   
3.2 Math-only RL 6   
3.2.1 Data Curation 6   
3.2.2 Training Process 6   
3.3 Code-only RL 7   
3.3.1 Data Curation 7   
3.3.2 Training Process 7   
3.4 Summary of Training Curriculum 8   
4 Evaluation 8   
4.1 Experimental Setup 8   
4.1.1 Math Evaluation 8   
4.1.2 Code Evaluation 8   
4.2 Main Results 9   
4.3 Analysis 10   
4.3.1 Response Length Grows alongside Performance 10   
4.3.2 Hard Prompts Drive the Largest Gains 10   
4.3.3 Starting from 8K Improves Later Performance 11   
4.3.4 Interplay of Math-only RL and Code-only RL 12   
4.3.5 Topic-wise Accuracy Analysis on LiveCodeBench v5 12   
4.3.6 False Positive and False Negative Rewards in Code RL Training 13   
4.3.7 Does RL Improve pass@k or pass@1 over the SFT Model? 13   
4.3.8 Where does RL Improve over the SFT Model? 14   
5 Conclusion 15   
6 Acknowledgement 15   
A Appendix 20   
A.1 Instruction for evaluation 20   
A.2 Example of AceReason-Nemotron-14B response to simple query 20   
A.3 Additional Math-RL Analysis 21   
A.4 Code-RL Dataset Curation Details 23

## 1 Introduction

Reasoning capabilities are a fundamental component of AI. Since the introduction of OpenAI o1 (OpenAI, 2024), building reasoning models using large-scale reinforcement learning (RL) has attracted significant attention. Remarkable progress has followed the open-sourcing of DeepSeek-R1 (Guo et al., 2025), empowering the open LLM and research communities to develop state-of-the-art reasoning models through RL or distillation. However, key technical details necessary for reproduction, such as data curation strategies and the specific RL training recipe, were omitted from the original DeepSeek-R1 report (Guo et al., 2025), leaving the community scrambling to replicate its success.

Subsequent efforts by different teams explored different model sizes (e.g., 1.5B (Luo et al., 2025), 7B (Wen et al., 2025), 14B (Luo et al., 2025), and 32B-only (Yu et al., 2025)), different initial checkpoints (e.g., base models (Yu et al., 2025) and distilled reasoning models (He et al., 2025)), and different target domains (e.g., math (Luo et al., 2025), code (Luo et al., 2025), and physical AI (Azzolini et al., 2025)). Each study demonstrates a potential path to success in specific settings but lacks a conclusive or consistent training recipe. Moreover, both DeepSeek-R1 (Guo et al., 2025) and Llama-Nemotron (Bercovich et al., 2025) report that distillation outperforms RL for small and mid-sized models, recommending RL only for the largest models, such as the DeepSeek-V3-671B (Liu et al., 2024) or Llama-3.1-Nemotron-Ultra-253B. The most recent release of Qwen3 adopts a similar strategy (Qwen, 2025).

In this work, we demonstrate that large-scale reinforcement learning (RL) can significantly enhance the reasoning capabilities of strong small- and mid-sized SFT models (DeepSeek-R1-Qwen-Distilled-7B/14B)—achieving performance competitive with state-of-the-art distillation-based results at 7B, and surpassing them at 14B (Ahmad et al., 2025; Moshkov et al., 2025).

Specifically, we make the following contributions:

1. We propose conducting math-only and code-only RL separately: the distilled SFT model is first trained on math-only prompts, followed by training on code-only prompts. This approach was initially motivated by training efficiency considerations, as the average verification time for code is significantly longer than that for math. Subsequently, we found two exciting observations: i) Math-only RL significantly boosts the performance of strong distilled models not only on math benchmarks (e.g., +14.6% / +17.2% on AIME 2025 for the 7B / 14B models), but also on code reasoning tasks (e.g., +6.8% / +5.8% on LiveCodeBench v5 for the 7B / 14B models); see Table 1 for details. ii) Extended iterations of code-only RL lead to minimal or no degradation on math reasoning tasks (e.g., +1.0% / -0.8% on AIME 2024 / 2025 for the 7B model); see Table 4 for details. These observations contrast with domain-specific supervised fine-tuning (SFT), which can lead to catastrophic forgetting and degraded performance on other domains.

2. We develop and share a systematic data curation recipe to collect high quality math problems with verifiable answers, as well as coding descriptions with test cases, ensuring that all data is reliable and testable. We will open-source the dataset for the benefit of the community.

3. To ensure consistent conclusions, we examine the RL training recipe through detailed ablation studies and analysis under state-of-the-art settings. Our findings include: i) Curriculum learning with a progressively increasing maximum response length improves both training efficiency and final accuracy on reasoning benchmarks. ii) On-policy parameter updates stabilize the RL process. iii) RL not only elicits the foundational reasoning capabilities acquired during pretraining and supervised fine-tuning (e.g., distillation), as evidenced by significant improvements in pass@1, but also expands the model's capabilities to solve previously unsolvable problems, as demonstrated by substantial and consistent gains from pass@64 to even pass@1024.

## 2 Related Work

Training LLMs to reason has been a long-standing research focus (Wei et al., 2022), especially in the domains of code (Chen et al., 2021) and math (Cobbe et al., 2021). In recent years, major development efforts have focused on acquiring reasoning capabilities by training on math and code data during both the pretraining and supervised fine-tuning (SFT) stages (Grattafiori et al., 2024; Guo et al., 2024; Liu et al., 2024; Shao et al., 2024; Yang et al., 2024). Reinforcement learning (RL) has previously been explored for math reasoning using reward models tailored to the math and code domains (Shao et al., 2024; Yang et al., 2024). However, the gains have been limited, largely due to the inherent challenges of reward modeling in mathematical and coding domains (Lightman et al., 2023; Liu et al., 2024,).

The release of OpenAI o1 (OpenAI, 2024), and especially the open-sourcing of DeepSeek-R1 (Guo et al., 2025), highlights the effectiveness of large-scale RL through rule-based verification. In the case of math problems with deterministic answers, models are required to output the final result in a specific format (e.g., boxed), enabling accurate rule-based verification (e.g., Liu et al., 2024; Yang et al., 2024). For code problems, feedback is provided through compilation and execution against predefined test cases (e.g., Luo et al., 2025; Zeng et al., 2025).

Due to the absence of key implementation details in frontier models, such as RL training recipes and data curation strategies, subsequent works have explored and shared data curation methods (He et al., 2025; Luo et al., 2025,), and introduced various techniques to improve and stabilize the widely adopted GRPO training (Shao et al., 2024). These include progressively increasing the maximum response length (He et al., 2025; Luo et al., 2025,), clip-higher to mitigate entropy collapse (Yu et al., 2025), and overlong filtering to avoid penalties from truncated generations within the maximum response length (Yu et al., 2025). Many of these efforts focus exclusively on either the math domain (Chen et al., 2025; Luo et al., 2025; RL Lab, 2025; Yu et al., 2025) or the code domain (Luo et al., 2025; Zeng et al., 2025), highlighting the difficulty of handling heterogeneous prompts and inherent complexity of RL training. Furthermore, the range of reported benchmarks remains limited, typically to AIME 2024 / 2025, and LiveCodeBench (Jain et al., 2024), compared to broader evaluations in frontier reasoning models (Guo et al., 2025; Qwen, 2025).

Another line of follow-up work focuses on distilling existing frontier reasoning models, which are originally trained via RL (Guo et al., 2025; Qwen, 2025), through strong-to-weak distillation using rejection sampling (Ahmad et al., 2025; Bercovich et al., 2025; Moshkov et al., 2025), as prior studies have found that RL yields suboptimal results for smaller models compared to distillation (Bercovich et al., 2025; Guo et al., 2025). In this work, we initiate RL from strong distilled models, and show that it can achieve results that are competitive with or surpass existing state-of-the-art distillation-based approaches on math (Moshkov et al., 2025) and code (Ahmad et al., 2025).

## 3 Method

### 3.1 Framework

We adopt the GRPO algorithm (Shao et al., 2024), as used in DeepSeek-R1, instead of PPO (Schulman et al., 2017), due to its simplicity and the advantage of not requiring a separate value function model. For each question-answer pair $(q, a)$, we sample from policy model $\pi_{\theta_{\mathrm{old}}}$ to generate a group of $G$ individual rollouts $\{o_i\}_{i=1}^G$. We assign a reward score $S_i = S(o_i, a)$ to each response $o_i$, given the oracle answer $a$, using a rule-based reward function $S$. We employ the token-level policy gradient loss variant of GRPO, as introduced by Yu et al. (2025),

$$
\begin{array}{l}\mathcal {J} _ {\mathrm{GRPO}} (\theta) = \mathbb {E} _ {(q, a) \sim \mathcal {D}, \{o _ {i} \} _ {i = 1} ^ {G} \sim \pi_ {\theta_ {\mathrm{old}}} (\cdot | q)}\\\left[ \right. \frac {1}{\sum_ {i = 1} ^ {G} | o _ {i} |} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| o _ {i} |} \left(\min \Big (r _ {i, t} (\theta) \hat {A} _ {i, t}, \operatorname{clip} \Big (r _ {i, t} (\theta), 1 - \varepsilon , 1 + \varepsilon \Big) \hat {A} _ {i, t}\right) - \beta D _ {\mathrm{KL}} (\pi_ {\theta} | | \pi_ {\mathrm{ref}})\left. \right)\left. \right],\end{array}\tag{1}
$$

therein,

$$
r _ {i, t} (\theta) = \frac {\pi_ {\theta} (o _ {i , t} \mid q , o _ {i , <   t})}{\pi_ {\theta_ {\mathrm{old}}} (o _ {i , t} \mid q , o _ {i , <   t})},   \hat {A} _ {i, t} = \frac {S _ {i} - \operatorname{mean} (\{S _ {i} \} _ {i = 1} ^ {G})}{\operatorname{std} (\{S _ {i} \} _ {i = 1} ^ {G})} \text {for} \forall t,\tag{2}
$$

where $r_{i,t}(\theta)$ is the token-level importance weight, and the token-level advantage $\hat{A}_{i,t}$ within each response is uniformly assigned with the value of normalized reward score across the group $\{S_{i}\}_{i=1}^{G}$.

Our experiments strictly adhere to on-policy training by performing a single gradient update after generating a group of G rollouts. This approach ensures stable RL training and helps prevent entropy collapse. Consequently, the policy used for data collection matches the current policy, i.e., $\pi_{\theta_{\mathrm{old}}}(\cdot|q)=\pi_{\theta}(\cdot|q)$, and the importance weight $r_{i,t}(\theta)=1$. Additionally, we eliminate the KL divergence term by setting $\beta=0$, thus the GRPO objective becomes REINFORCE objective (Williams, 1992) with group-normalized rewards,

$$
\mathcal {J} _ {\mathrm{GRPO}} (\theta) = \mathbb {E} _ {(q, a) \sim \mathcal {D}, \{o _ {i} \} _ {i = 1} ^ {G} \sim \pi_ {\theta} (\cdot | q)} \left[ \frac {1}{\sum_ {i = 1} ^ {G} | o _ {i} |} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| o _ {i} |} \hat {A} _ {i, t} \right].\tag{3}
$$

So, the update rule becomes,

$$
\nabla_ {\theta} \mathcal {J} _ {\mathrm{GRPO}} (\theta) = \mathbb {E} _ {(q, a) \sim \mathcal {D}, \{o _ {i} \} _ {i = 1} ^ {G} \sim \pi_ {\theta} (\cdot | q)} \left[ \frac {1}{\sum_ {i = 1} ^ {G} | o _ {i} |} \sum_ {i = 1} ^ {G} \sum_ {t = 1} ^ {| o _ {i} |} \nabla_ {\theta} \log \pi_ {\theta} (o _ {i, t} | q, o _ {i, <   t}) \cdot \hat {A} _ {i, t} \right].\tag{4}
$$

We started RL experiments from distilled reasoning models DeepSeek-R1-Qwen-Distilled-7B/14B (Guo et al., 2025), ensuring that the experiments were conducted under controlled conditions without introducing variations in distillation data or fine-tuning compute. We use the veRL framework (Sheng et al., 2024), which implements token-level loss for GRPO, and employ the vLLM inference engine (v0.7.3) (Kwon et al., 2023) for sample generation. Our custom modification includes adding math and code reward functions (verifiers) to the implementation. All experiments are conducted using 128 NVIDIA H100 GPUs.

**Reward functions:**

\- For verification of math problems, we employ a rule-based Python verification function built on top of sympy, following the approach of AceMath (Liu et al., 2024). Specifically, it relies on antlr4-python3-runtime (v4.11.1) and sympy (v1.12). This specific configuration is crucial for ensuring accurate symbolic equivalence. We extract the answer from \\boxed{} appearing after the <\think> token and assign rewards strictly based on the correctness of this answer (1 for correct, 0 for incorrect), without applying any format-based rewards or length penalties. Using a process pool with 64 workers, the average verification time is approximately 3.9 seconds per 1,024 instances.

\- For coding problem verification, we utilize a local sandbox verifier, following the code execution tools implemented in the LiveCodeBench repository (Jain et al., 2024). Given the model's output, we extract the code generated within \`\`python[code]\`\` code block that follows <\think> token. Binary rewards are then assigned based on code execution outcome on full set of test cases. A positive reward will be granted if and only if the extracted code successfully passes all test cases within the specific time limit. Using a process pool with 64 workers, the average verification time for code is approximately 552.4 seconds per 1,024 instances.

Given the significant difference in verification time between math and code, we propose conducting math-only and code-only RL separately.

### 3.2 Math-only RL

#### 3.2.1 Data Curation

We developed a data collection and verification pipeline to generate high-quality mathematical data for RL training. Our dataset combines DeepScaler (Gao et al., 2024; Luo et al., 2025; Min et al., 2024) and NuminaMath (Li et al., 2024), covering algebra, combinatory, number theory, and geometry. We apply 9-gram filtering to avoid contamination with common math benchmarks and implement filtering rules to exclude unsuitable data, such as questions involving multiple sub-questions, multiple-choice or true/false questions, overly long or complex answers, proof-based questions, non-English content, references to figures, or excessively brief prompts.

Since NuminaMath data often originates from online sources processed through OCR and parsing tools, it contains considerable noise due to incorrect questions or answers. To address this, we use the DeepSeek-R1 model with up to eight attempts per question, retaining only those that achieve correct majority-voted solutions via a rule-based verifier. Questions that are consistently unsolvable by DeepSeek-R1 often exhibit ambiguity or OCR-related errors upon human inspection and are therefore discarded. We further filter out questions requiring fewer than 2,000 R1 response tokens to answer, as we consider these questions to be solvable without extensive reasoning, and downsample problems with responses of 2,000–4,000 tokens to balance the dataset based on response length. Our final, rigorously verified dataset contains approximately 49,000 high-quality math problems suitable for RL training.

#### 3.2.2 Training Process

RL training can be computationally intensive when involving long CoT reasoning, with around 80% training time spent on generating model outputs. To address this challenge, our RL pipeline focuses on enhancing reliability and efficiency through three primary strategies: 1) strict on-policy training to maintain stable training and prevent entropy collapse, 2) stage-wise length extension from 8K to 32K tokens, and 3) curriculum training using increasingly difficult prompts at later stages.

\- On-policy training to stabilize entropy loss. The entropy of the policy model serves as a key metric for assessing its ability to explore during RL training. In early experiments, we found applying multiple (2 or 4) gradient updates after model generation with a group of $G$ rollouts per prompt led to rapid entropy collapse around 100 steps (see Figure 3c). In contrast, using exactly one gradient update after model generation, as in original DeepSeek-Math's GRPO implementation (Shao et al., 2024), consistently prevented collapse. We therefore adopted this strict on-policy approach throughout RL training.

\- Length extension to accelerate training. Length extension has been shown to be effective for smaller models (e.g., the 1.5B DeepScaler (Luo et al., 2025)), but Wen et al. (2025) reported challenges in scaling to larger models, as training at an 8K response length initially led to degraded performance. In contrast, we were surprised to observe substantial performance improvements when extending training from 8K to 16K maximum response length. Based on this, we adopted a stage-wise length extension strategy (8K → 16K → 24K → 32K) to enable more efficient training, as directly starting from 16K or 24K resulted in suboptimal results (see Figure 3b).

\- Harder problems to push the model. We used curriculum learning by introducing more difficult prompts during the 24K and 32K stages. As the model mastered easier examples, their advantage reach 0 in the GRPO objective. We filtered prompts by model pass rate, filtering out those with pass rate >6/16, which significantly improves model performance (Table 3).

Math RL improves code reasoning. In Table 1, we show performing math RL not only improves math reasoning on AIME24/25 but also boosts LiveCodeBench v5 score to 44.4% (6.8% ↑) for 7B and 58.9% (5.8% ↑) for 14B, which already outperforms the very recent code RL model DeepCoder-14B (57.9%) (Luo et al., 2025). Furthermore, we show that math-only RL improves coding performance across all problem topics—not just math-related coding tasks (see Figure 4 in section 4.3.5). This cross-domain generalization is a compelling advantage of reinforcement learning. In contrast, domain-specific supervised fine-tuning (SFT) often results in poor performance on other domains.

Table 1: Math-only RL improves code reasoning, demonstrating cross-domain generalization through reinforcement learning. In contrast, math-only SFT can yield poor performance on code benchmark.

<table><tr><td>Models</td><td>AIME24 avg@64</td><td>AIME25 avg@64</td><td>LCB v5 avg@8</td></tr><tr><td>DeepSeek-R1-Distill-Qwen-7B</td><td>55.5</td><td>39.0</td><td>37.6</td></tr><tr><td>AceReason-Nemotron-7B (math-only RL)</td><td>69.0</td><td>53.6</td><td>44.4 (6.8↑)</td></tr><tr><td>OpenMath-Nemotron-14B (math-only SFT)</td><td>76.3</td><td>63.0</td><td>19.3</td></tr><tr><td>DeepSeek-R1-Distill-Qwen-14B</td><td>69.7</td><td>50.2</td><td>53.1</td></tr><tr><td>AceReason-Nemotron-14B (math-only RL)</td><td>78.6</td><td>67.4</td><td>58.9 (5.8↑)</td></tr></table>

We used a batch size of 128, sampling G = 8 responses per prompt for 8K length training and 16 responses otherwise. We adopted a learning rate of $1 \times 10^{-6}$ with AdamW (Kingma, 2014), and set both the entropy loss coefficient and KL loss coefficient $\beta$ to 0.

### 3.3 Code-only RL

#### 3.3.1 Data Curation

We curated our code-only RL training dataset from modern competitive programming platforms using strict selection criteria to ensure high-quality coding problems. The dataset includes both function-calling and standard input/output (stdin/stdout) formats and covers a wide range of algorithmic topics, including graph theory, data structures, number theory, greedy algorithms, and more.

To ensure stability for RL training, we filtered out problems incompatible with standard output comparison (e.g., multi-solution or interactive problems requiring special judges) or those needing platform-specific templates, thereby minimizing potential false negative reward. Furthermore, we curated strong testcases covering tricky edge cases or extreme cases under input limitations, ensuring that incorrect solutions would fail and thereby eliminating potential false positive reward. As discussed in Sec. 4.3.6, both false positive reward and false negative reward can obfuscate RL training by introducing noisy reward signals. To gauge difficulty, we evaluated each problem using DeepSeek-R1-671B with 8 rollouts, assigning a difficulty score from 0 to 8. Problems where the model failed all 8 attempts (level 8) were excluded. Finally, we performed careful benchmark decontamination and problem deduplication across platforms using n-gram context analysis and original URL matching (see App. A.4 for details). After such aggressive filtering process, 8,520 problems remained, forming our final training set.

#### 3.3.2 Training Process

We apply the two-stage code-only RL pipeline designed to accommodate models of varying scales. The pipeline leverages training sets composed of coding problems within specific difficulty ranges, along with customized settings for maximum response length and sampling temperature.

\- Stage 1 initiates the code RL process, launching after prior math-only RL to ensure training stability. In Stage 1, training data is constructed by difficulty: problems with difficulty up to level 5 are used for 7B model, while problems up to level 7 are used for 14B model. We set maximum response length as 24,000, temperature as 0.6 and number of rollouts as 8 for Stage 1 training.

\- Stage 2 employs the full set of training problems with 32,768 maximum response length. In this stage, we implement an epoch-wise filtering strategy by filtering out relatively easy problems w.r.t. prior epoch checkpoints and gradually increasing the sampling temperature from 0.6 to 1.0, number of rollouts from 8 to 16 across epochs. This aims to encourage policy convergence while encouraging exploration.

We set batch size to 128 and learning rate to $5 \times 10^{-6}$ with AdamW, continuing training in both stages until policy converges. Regarding the reward function, we adopt the strict rule-based reward: positive reward 1 is granted if and only if the generated code successfully passes all test cases for the given problem. As for efficient evaluation, we deploy a parallelized local verifier to check testcase correctness.

### 3.4 Summary of Training Curriculum

We use DeepSeek-R1-Distill-Qwen2.5-7B and 14B as our initial SFT models. To integrate math-only and code-only RL, we first perform math-only RL with stage-wise length extension from 8K to 24K. Next, we apply code-only RL, further extending the length from 24K to 32K. Finally, we conduct math-only RL with a response length of 32K. We find that this training curriculum is slightly more effective and efficient in practice than first performing math-only RL from 8K to 32K, followed by code-only RL from 24K to 32K.

## 4 Evaluation

We provide the experimental setup, results, and extensive analysis in this section. The main results are summarized in Table 2.

### 4.1 Experimental Setup

Our experiments start from strong SFT models, DeepSeek-R1-Distill-Qwen-7B and 14B, which are based on the Qwen2.5 model family (Yang et al., 2024) and distilled from DeepSeek-R1 (Guo et al., 2025). To ensure consistency and reproducibility, we follow the DeepSeek-R1 evaluation protocol, using a temperature of 0.6, top-p of 0.95, and a maximum output length of 32,768 tokens.

#### 4.1.1 Math Evaluation

We use a diverse math competition benchmarks, including AIME2024, AIME2025, MATH500 (Hendrycks et al., 2021), in addition with HMMT2025 Feb and BRUMO2025 from MathArena (Balunović et al., 2025). Due to the high variance in outputs from reasoning models when using sampling, we report pass@1 performance averaged over k generations (avg@k). For small-scale benchmarks such as AIME, we use k = 64, following DeepSeek-R1. This choice of k is critical for obtaining a reliable evaluation, as lower values of k lead to a significantly higher standard error of the mean (e.g., on AIME2024 @16/32/64 : 1.8/1.2/0.7).

To isolate the effects of pre-training, we primarily compare with reasoning models based on either Qwen2.5 or Llama-3.1 at similar parameter scales. These include SFT models (distilled from much larger frontier models) such as Light-R1-7B (Wen et al., 2025), OpenMathReasoning-7/14/32B (Moshkov et al., 2025), and LLaMA-Nemotron-Nano/Super-8/49B (Bercovich et al., 2025), as well as RL models like AReal-boba-RL-7B (RL Lab, 2025), Skywork-OR1-Math-7B (He et al., 2025), and Light-R1-14B (Wen et al., 2025). For context, we also include frontier reasoning models such as DeepSeek-R1 (Guo et al., 2025), QwQ-32B (Qwen, 2025), LLaMA-Nemotron-Ultra-253B (Bercovich et al., 2025), and o3-mini (OpenAI, 2024).

#### 4.1.2 Code Evaluation

For coding tasks, we evaluate our AceReason-Nemotron models on LiveCodeBench (Jain et al., 2024) v5 (20240801 – 20250201) and v6 (20250201 – 20250501) subsets, containing recently released AtCoder, LeetCode problems. We also report Codeforces ELO and percentile number of our models based on LiveCodeBench Pro dataset (Zheng et al., 2025), which contains Codeforces problems ranging from 202407 to 202412. We also include evaluations on EvalPlus (Liu et al., 2023, 2024) benchmark.

We compare our model with state-of-the-art open-sourced code-gen LLMs of similar parameter scales, including OlympicCoder-7B (HuggingFace, 2025), Llama-3.1-Nemotron-Nano-8B-v1 (Bercovich et al., 2025), OpenCodeReasoning-7B/14B (Ahmad et al., 2025), DeepCoder-14B (Luo et al., 2025). For further context, we also include strong frontier reasoning models as titled above.

Table 2: Math and Code reasoning evaluation. We report pass@1 averaged over k generations (avg@k) following the DeepSeek-R1 evaluation framework (template, temperature=0.6, top_p=0.95, max response length=32,768). By default, we report self-reported numbers from model developers if they are available. Otherwise, $\dagger$ we evaluate the model using the same evaluation setting, or $\ddagger$ we collected from MathArena or LiveCodeBench leaderboard.

<table><tr><td rowspan="2">Models</td><td colspan="2">AIME</td><td rowspan="2">MATH500 avg@4</td><td rowspan="2">HMMT2025 avg@64</td><td rowspan="2">BRUMO2025 avg@64</td><td rowspan="2">LiveCodeBench v5 avg@8</td><td rowspan="2">v6 avg@8</td><td rowspan="2">Codeforces ELO pass@1</td><td rowspan="2">Percentile pass@1</td><td rowspan="2">EvalPlus avg@4</td></tr><tr><td>2024 avg@64</td><td>2025 avg@64</td></tr><tr><td>QwQ-32B</td><td>79.5</td><td> $65.8^‡$ </td><td>96.0</td><td> $47.5^‡$ </td><td>-</td><td>63.4</td><td>-</td><td>1982</td><td>97.7</td><td>-</td></tr><tr><td>DeepSeek-R1-671B</td><td>79.8</td><td> $70.0^‡$ </td><td>97.3</td><td> $41.7^‡$ </td><td> $80.8^‡$ </td><td>65.9</td><td>-</td><td>2029</td><td>98.1</td><td>-</td></tr><tr><td>Llama-Nemotron-Ultra-253B</td><td>80.8</td><td>72.5</td><td>97.0</td><td>-</td><td>-</td><td>66.3</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>o3-mini (low)</td><td>60.0</td><td> $48.3^‡$ </td><td>95.8</td><td> $28.3^‡$ </td><td> $66.7^†$ </td><td> $60.9^‡$ </td><td>-</td><td>1918</td><td>97.1</td><td>-</td></tr><tr><td>o3-mini (medium)</td><td>79.6</td><td> $76.7^‡$ </td><td>97.3</td><td> $53.3^‡$ </td><td> $80.0^†$ </td><td> $67.4^‡$ </td><td>-</td><td>2036</td><td>98.1</td><td>-</td></tr><tr><td>AReal-boba-RL-7B</td><td>61.9</td><td>48.3</td><td> $93.8^†$ </td><td> $29.4^†$ </td><td> $58.9^†$ </td><td> $34.3^†$ </td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Skywork-OR1-Math-7B</td><td>69.8</td><td>52.3</td><td> $94.4^†$ </td><td> $31.4^†$ </td><td> $60.6^†$ </td><td>43.6</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>OlympicCoder-7B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>40.7</td><td> $37.1^†$ </td><td>-</td><td>-</td><td> $79.8^†$ </td></tr><tr><td>Light-R1-7B</td><td>59.1</td><td>44.3</td><td> $92.4^†$ </td><td> $27.6^†$ </td><td> $52.8^†$ </td><td> $40.6^†$ </td><td> $36.4^†$ </td><td>-</td><td>-</td><td>-</td></tr><tr><td>Light-R1-14B</td><td>74.0</td><td>60.2</td><td> $94.6^†$ </td><td> $37.8^†$ </td><td> $67.1^†$ </td><td> $57.9^†$ </td><td> $51.5^†$ </td><td>-</td><td>-</td><td>-</td></tr><tr><td>DeepCoder-14B (32K-Inference)</td><td> $71.0^†$ </td><td> $56.1^†$ </td><td>-</td><td>-</td><td>-</td><td>57.9</td><td> $50.4^†$ </td><td>1922</td><td>97.2</td><td> $85.3^†$ </td></tr><tr><td>OpenMath-Nemotron-7B</td><td>74.8</td><td>61.2</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>OpenMath-Nemotron-14B</td><td>76.3</td><td>63.0</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>OpenMath-Nemotron-32B</td><td>76.5</td><td>62.5</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>OpenCodeReasoning-Nemotron-7B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>51.3</td><td> $46.1^†$ </td><td>-</td><td>-</td><td> $83.4^†$ </td></tr><tr><td>OpenCodeReasoning-Nemotron-14B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>59.4</td><td> $54.1^†$ </td><td>-</td><td>-</td><td> $84.1^†$ </td></tr><tr><td>Llama-Nemotron-Nano-8B-v1</td><td>61.3</td><td>47.1</td><td>95.4</td><td>-</td><td>-</td><td>46.6</td><td> $46.2^†$ </td><td>-</td><td>-</td><td> $81.2^†$ </td></tr><tr><td>Llama-Nemotron-Super-49B-v1</td><td>67.5</td><td>60.0</td><td>96.6</td><td>-</td><td>-</td><td>45.5</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>DeepSeek-R1-Distill-Qwen-7B</td><td>55.5</td><td> $39.0^†$ </td><td>92.8</td><td> $26.3^†$ </td><td> $51.2^†$ </td><td>37.6</td><td> $34.1^†$ </td><td>1189</td><td>57.4</td><td> $80.4^†$ </td></tr><tr><td>DeepSeek-R1-Distill-Qwen-14B</td><td>69.7</td><td> $50.2^†$ </td><td>93.9</td><td> $31.7^‡$ </td><td> $61.1^†$ </td><td>53.1</td><td> $47.9^†$ </td><td>1481</td><td>85.6</td><td> $83.9^†$ </td></tr><tr><td>DeepSeek-R1-Distill-Qwen-32B</td><td>72.6</td><td> $54.9^†$ </td><td>94.3</td><td> $33.3^‡$ </td><td> $68.3^‡$ </td><td>57.2</td><td>-</td><td>1691</td><td>93.2</td><td>-</td></tr><tr><td>DeepSeek-R1-Distill-Llama-70B</td><td>70.0</td><td> $55.0^‡$ </td><td>94.5</td><td> $33.3^‡$ </td><td> $66.7^‡$ </td><td>57.5</td><td>-</td><td>1633</td><td>91.4</td><td>-</td></tr><tr><td>AceReason-Nemotron-7B</td><td>69.0</td><td>53.6</td><td>94.1</td><td>33.9</td><td>62.2</td><td>51.8</td><td>44.1</td><td>1475</td><td>84.8</td><td>84.6</td></tr><tr><td>AceReason-Nemotron-14B</td><td>78.6</td><td>67.4</td><td>95.0</td><td>46.4</td><td>72.3</td><td>61.1</td><td>54.9</td><td>2024</td><td>98.1</td><td>85.7</td></tr></table>

### 4.2 Main Results

From the evaluation results in Table 2, we summarize the key conclusions as follows:

\- RL significantly improves reasoning capabilities. Our AceReason-Nemotron-7B/14B models show that using RL significantly improves over the initial SFT models (DeepSeek-R1-Distill-Qwen-7B/14B) on both math and coding tasks. Specifically, for math tasks, our AceReason-Nemotron-7B achieves remarkable improvements over SFT model by increasing 14.5% accuracy on AIME 2024, and 14.6% accuracy on AIME 2025. For coding tasks, it achieves 14.2% and 8% accuracy improvements over DeepSeek-R1-Distill-Qwen-7B on LiveCodeBench v5 and v6, respectively. Meanwhile, AceReason-Nemotron-14B improves from 69.7%/50.2% to 78.6%/67.4% on AIME24/25, and 53.1%/47.9% to 61.1%/54.9% on LiveCodeBench v5/v6 from initial SFT model DeepSeek-R1-Distill-Qwen-14B, even surpassing significantly larger SFT models such as DeepSeek-R1-Distill-Qwen-32B and DeepSeek-R1-Distill-Llama-70B.

\- AceReason-Nemotron vs. SOTA RL-based reasoning models. While comparing with state-of-the-art open RL-based reasoning models under the same parameter scale, AceReason-Nemotron model still remains its superiority. In math reasoning domain, AceReason-Nemotron-7B model provides competitive results while comparing with strong RL-based models (Skywork-OR1-Math, Light-R1, etc.), while AceReason-Nemotron-14B provides the best-in-class results. In code generation domain, AceReason-Nemotron models outperform all open-sourced reasoning models with similar parameter scale. Its Math-Code ability remains competitive even comparing with frontier reasoning models, such as QWQ-32B, o3-mini, etc.

\- AceReason-Nemotron vs. SOTA models through distillation. AceReason-Nemotron-14B shows better math and code performance than the latest SOTA specialized distilled model such as OpenMath-14B/32B by $+2.1\% / +4.4\%$ on AIME24/25, OpenCodeReasoning-14B by $+1.7\% / +0.8\%$ on LiveCodeBench v5/v6, demonstrating RL leads to higher upper-bound of model performance than distillation. In contrast, at 7B model scale, AceReason-Nemotron-7B performs competitively with OpenCodeReasoning-7B on coding tasks, while OpenMath-7B appears to have bigger advantage than RL-trained AceReason-Nemotron-7B on math reasoning. In all cases, AceReason-Nemotron models significantly outperform the general-purpose reasoning model Llama-Nemotron-8B/49B, which is trained via distillation. This indicates that the effectiveness of distillation versus RL still depends on model size and task domain, though RL offers the potential for significantly higher accuracy at the 14B scale and beyond.

![](images/ab95fd79629ee9dcdedb9c8bba946a371e53cfaaec863f2001daac50159ffd4e.webp)

![](images/61295d18f575744ddfecfb7e1be50ba683e322f4a291b7cd7754c806156f8c40.webp)  
Figure 2: Model accuracy on AIME2024 and LiveCodeBench v5 during math-only RL (left subfigure) and continued code-only RL (right subfigure). We observe a significant accuracy boost during Stage 2 (with a 16K response length) of math-only RL. For code-only RL, initializing from math-RL checkpoints provides a substantially better starting point and leads to significantly higher final accuracy on LiveCodeBench.

### 4.3 Analysis

#### 4.3.1 Response Length Grows alongside Performance

Fig. 2 (left subfigure) and Fig. 3a illustrate the evolution of response length on the training set and corresponding AIME24 accuracy (AIME25 in appendix Figure 9) throughout the RL training of AceReason-Nemotron-7B model. We analyze two distinct stages in the 8K → 16K length-extension training strategy: 1) Stage 1 (8K) – Transition from imitation to RL: During this stage, the model learns to compress its reasoning process to adapt to an 8K token limit, causing an initial drop in problem-solving capabilities compared to baseline. However, after approximately 1K–2K RL steps, the model gradually recovers its performance; 2) Stage 2 (16K) – Accelerated learning: Upon extending the token limit to 16K, the model immediately exploits the extra reasoning tokens capacity: within 500 RL steps, its average response length increases from 4K to around 6.5K tokens. At the same time, AIME24 accuracy improves sharply from 55% to 62%, after which both response length and accuracy plateau. Extending the maximum response length further to 24K and 32K demonstrates a similar trend.

#### 4.3.2 Hard Prompts Drive the Largest Gains

At the 24K response length RL stage, we build {Easy, Medium, Hard}-prompt sets based on difficulty estimated by 7B model's performance over 16 attempts. Easy prompt set includes prompts except those solved more than 14 times, Medium prompt set excludes those solved more than 10, and Hard excludes those solved more than 6. As shown in Table 3, our ablation confirms that training with Hard prompts yields a $2.6\%$ improvement on the AIME24 benchmark compared to fullset data and outperforms using Easy and Medium prompts, although it only contains 2.2K prompts.

Table 3: Prompt difficulty and its impact on Stage 3 (24K) training.

<table><tr><td>Data</td><td>AIME24 avg@64</td><td>AIME25 avg@64</td></tr><tr><td>Starting Checkpoint - 7B</td><td>62.2</td><td>50.2</td></tr><tr><td>Full (no filtering, #49K)</td><td>63.3</td><td>51.1</td></tr><tr><td>Easy (#10K)</td><td>64.4</td><td>50.8</td></tr><tr><td>Medium (#4.6K)</td><td>65.3</td><td>51.9</td></tr><tr><td>Hard (#2.2K)</td><td>65.9</td><td>52.5</td></tr></table>

![](images/31108257dab48775e2b1c3d608c8e1801436885339b95fa738cc4a86d19da46e.webp)  
(a)

![](images/185bdf6c79edd6f30fe3b5d5bf2136b9fc5d6e0393e388de4a6253ab785b1066.webp)  
(b)

![](images/14c367b66ca26ef0695b8b5ba3d0b41c683c0748df4b2e56ea28a15b6c13f6c5.webp)  
(c)  
Figure 3: Analysis of RL training: (a) response length during math-RL training, (b) GPU hours for different length extension configurations, and (c) entropy of output logits using on-policy RL training versus off-policy training with Chip-Higher trick.

Table 4: Interplay of math-only RL and code-only RL. Math-only RL significantly improves performance on LiveCodeBench v5 and v6. Extended iterations of code-only RL result in minimal or no degradation on AIME 2024 and 2025.

<table><tr><td rowspan="2">Models</td><td colspan="2">AIME</td><td colspan="2">LiveCodeBench</td></tr><tr><td>2024 avg@64</td><td>2025 avg@64</td><td>v5 avg@8</td><td>v6 avg@8</td></tr><tr><td>DeepSeek-R1-Distill-Qwen-7B</td><td>55.5</td><td>39.0</td><td>37.6</td><td>34.1</td></tr><tr><td>+ Math-only RL (8K → 24K)</td><td>65.9 (10.4↑)</td><td>52.5 (13.5↑)</td><td>44.4 (6.8↑)</td><td>37.6 (3.5↑)</td></tr><tr><td>+ + Code-only RL (24K → 32K)</td><td>66.9 (1.0↑)</td><td>51.7 (0.8↓)</td><td>51.8 (7.4↑)</td><td>44.1 (6.5↑)</td></tr><tr><td>DeepSeek-R1-Distill-Qwen-14B</td><td>69.7</td><td>50.2</td><td>53.1</td><td>47.9</td></tr><tr><td>+ Math-only RL (8K → 24K)</td><td>76.6 (6.9↑)</td><td>63.4 (13.2↑)</td><td>58.6 (5.5↑)</td><td>50.9 (3.0↑)</td></tr><tr><td>+ + Code-only RL (24K → 32K)</td><td>75.7 (0.9↓)</td><td>63.9 (0.5↑)</td><td>61.1 (2.5↑)</td><td>54.9 (4.0↑)</td></tr></table>

#### 4.3.3 Starting from 8K Improves Later Performance

Although training initially at 8K max response length offers faster training per step than starting at 16K or 24K, the early decline in AIME24 accuracy raises questions about its necessity for 7B-sized models. Figure 3b presents an ablation study comparing three strategies: 8K→16K→24K, 16K→24K, and directly at 24K. Each strategy utilizes identical full data, with accuracy measured on AIME24 alongside GPU hours consumed. The results indicate that while the 16K→24K strategy initially outperforms the baseline, the 8K→16K strategy quickly catches up during the 16K stage and consistently outperforms other strategies thereafter. Conversely, starting directly at 24K results in minimal performance gains and significantly longer training times, suggesting limited effectiveness during RL training for 7B model.

![](images/c30e4561df974daae8d2e66ef321d969340993e2495f1cb239d36ecdb4410979.webp)

![](images/15374190635b4ea5f4bce22882c01a1e55ca71f1835fcd17aa017bcee730c363.webp)  
Figure 4: Both math-only and code-only RL enhance the performance of AceReason-Nemotron-7B and 14B across all coding problem topics. As expected, math-only RL provides greater gains on math-related coding tasks.

#### 4.3.4 Interplay of Math-only RL and Code-only RL

In Fig. 2 (right subfigure), we observe that initializing code RL training from math-RL checkpoints offers a substantially better starting point and results in significantly higher final accuracy on LiveCodeBench.

We investigate the effects of sequential Math RL and Code RL training stages on developing strong reasoning model in both math and code reasoning domains. Starting from DeepSeek-R1-Distill-Qwen-7B/14B as our initial models, we first apply Math-RL and then Code-RL, evaluating performance on standard Math (AIME 24/25) and Code (LiveCodebench v5/v6) benchmarks. Surprisingly, as shown in Tab. 4, initial Math-RL training not only significantly improves accuracy on math benchmarks, but also improves model performance on coding benchmarks. Subsequent Code-RL training further boosts coding benchmark scores, with negligible degradation on math benchmark performance. This indicates that our proposed sequential training strategy is effective in developing models with strong reasoning abilities across both math and coding domains.

#### 4.3.5 Topic-wise Accuracy Analysis on LiveCodeBench v5

Given the observation that both Math-RL and Code-RL enhance code generation ability on coding benchmarks, we are interested to see in detail how these two RL stages improve accuracy on topic-specific coding problems. Specifically, this ablation aims to identify which problem topics benefit the most from Math-RL and the subsequent Code-RL. Motivated by this, we conducted ablation studies on LiveCodeBench v5 dataset, which consists of coding problems from AtCoder and LeetCode platforms. While LeetCode problems come with human-annotated topic tags (e.g., Greedy, Math, DFS), there is no tag on Atcoder problems. To address this, we first extract a set of problem tags from LeetCode. Then, for each AtCoder problem, we query the o4-mini-high model to infer candidate tags given the problem statement and the set of topics. Furthermore, we group all LiveCodeBench v5 problems by their assigned topics and evaluate model performance (avg@8 accuracy) for each topic group.

We compare the performance of our initial SFT models, DeepSeek-R1-Distill-Qwen-7B/14B, against corresponding AceReason-Nemotron-7B/14B after applying Math-RL stage only and final models that incorporate both Math-RL and Code-RL. As shown in Fig. 4, we plot the accuracy for each topic before and after Math-RL and Code-RL. The figure shows that applying math-only RL enhances model performance across all coding problem topics, with especially strong gains in algorithmic and math-related areas such as Math, Counting, and Combinatorics—domains that rely heavily on mathematical concepts and general reasoning abilities. Furthermore, for topics like Simulation, String, and Graph, which rely more heavily on coding implementation and data structure skills, Code-RL leads to significant further improvement.

#### 4.3.6 False Positive and False Negative Rewards in Code RL Training

To highlight the importance of eliminating false positive reward (incorrect code passing all tests within time constraints) and false negative reward (incorrect test cases that fail correct code) in RL Training, we conduct two ablation experiments, showing that both types of errors can be harmful to RL training, resulting in early convergence on sub-optimal policies, or even complete training collapse.

![](images/ed4e5518b936c5d2a2d14a66431660a9e4a56c3d589a835017e8a7dac7a6b92f.webp)  
Figure 5: The impact of false positive and false negative rewards in Code RL Training

To simulate the impact of false negative rewards, we introduce a subset of problems into the training data where either the correctness of test cases could not be verified, or the official "golden" solution failed to pass all provided tests. From Fig. 5 we can see that, the RL model tends to converge to a sub-optimal point, with no further improvement on the evaluation set. We hypothesize that such false negative reward causes the model to discard correct algorithms for certain training problems. Consequently, when encountering testing problems that share similar underlying concepts and require these discarded algorithms, the model remains unable to identify the correct solution, thereby degrading its performance.

To simulate RL training with false positive rewards, we blend problems with weak test cases that allow incorrect solutions to pass into our training set. As a notable example, we examined DeepCoder's RL training set. Despite their claims of providing strong test case selection criteria, we find that their tests still cannot cover all tricky edge cases - there exists incorrect solutions that can pass all their selected test cases but will subsequently fail on official test cases. After incorporating unfiltered Code-RL training data from these sources into our problem set, we observed a sudden drop on testing set accuracy midway through the training process, as shown in Fig. 5. We suspect that this performance degradation occurs because the model learns to solve some training problems without considering all corner cases or by generating brute-force solutions with incorrect time complexity. This wrongly learned policy is then penalized while evaluating against strong test cases in the testing set.

#### 4.3.7 Does RL Improve pass@k or pass@1 over the SFT Model?

Recent studies (Shao et al., 2024; Yue et al., 2025) suggest that RL primarily improves pass@1 accuracy over SFT model (e.g., DeepSeek-R1-Distilled) without significantly impacting pass@k. However, Figure 6 demonstrates that RL consistently improves pass@k score (from k = 8 to k = 64) for both 7B and 14B models on LiveCodeBench v5 and v6, with an improved pass@k scores maintaining a 10% margin from pass@8 to pass@64. On AIME24/25, we found the 7B and 14B model also show better pass@k compared to the SFT model across all k. For both AIME and LiveCodeBench, we generated 128 responses for each question and randomly sampled k to calculate the pass@k result with an average of 100 runs to reduce variance.

AceReason-Nemotron-14B DeepSeek-R1-Distill-14B AceReason-Nemotron-7B DeepSeek-R1-Distill-7B  
![](images/1799b16c81a6154fcd1d661dde269882518252d198e17b97a2b1353bb661a730.webp)

![](images/89e60fd05b88520a8b5efec47be7d73ba71574ae25be58e52da46aed2dd2cd6a.webp)

![](images/7c336b6326ab6f7dcdcbb2d86c1ca01654ae1b9c9a822ebf21e427dd7bf32faa.webp)

![](images/f9f304097603adadf6f6a0ac3dc355d832211d25760aa95e2b6c9c3d0df4a456.webp)

Figure 6: The Pass@K of RL (AceReason-Nemotron) and SFT models (DeepSeek-R1-Distilled) on AIME 2024/2025 and LiveCodeBench v5/v6.  
![](images/2b2ae58f14061afae5fcee4f79c838c6114b99d5381182408618ef87a07c4e8c.webp)

![](images/9d1812945b00746292ef48cada05ad215cc0062769674f2b383accb78d0ab8f8.webp)

![](images/cef918bbbf90ebb8ac39fb9deacd41d89f45188b59c3efb1562771e0d9d7a0c3.webp)  
Figure 7: Problem-level solving rates comparison between distilled model and after RL training. Accuracy for each problem is calculated on average of 64 attempts.

To further validate our conclusion, we extend pass@k evaluation from k=64 to 1024 on LiveCodeBench v6, where correct answers are difficult to “guess” through limited sampling. For each question, we generated 1,024 responses to compute pass@1024. For smaller values of k (k<1024), we randomly sampled k responses from the 1,024 and calculated pass@k by averaging over 100 runs. In Figure 8, we observe that our AceReason-Nemotron-7B consistently outperforms the SFT model (DeepSeek-R1-Distill-Qwen-7B) by approximately 10% across all pass@k values (k=1,2,4,...,1024).

#### 4.3.8 Where does RL Improve over the SFT Model?

Figure 7 compares the problem-level accuracies of the initial 7B SFT model with AceReason-Nemotron-7B after RL on LiveCodeBench v5/v6 and AIME 2024/2025. Results for the 14B model are shown in Appendix Figure 11. On LiveCodeBench, we observe RL unlocks a long tail of hard coding problems that the distilled model fails to solve in 64 attempts, adding 30 and 23 additional solvable problems to LiveCodeBench v5 and v6. It also significantly improves on challenging problems where the SFT model has lower than 20% accuracy. On the AIME, for the most challenging problems with zero solve rate, RL enables the model to solve 3 more problems on AIME24. In conclusion, we find RL not only improves the accuracy on problems with high solve-rate but also extends the boundary to solve hard problems that the SFT model was initially unable to solve.

![](images/45ba327839306bf521e0d179e00ed3fba1a25c64f9db43beedccbf05d1471876.webp)  
Figure 8: The Pass@K (k = 1, 2, 4, ..., 1024) of RL (AceReason-Nemotron) and SFT models (DeepSeek-R1-Distilled) on LiveCodeBench v6, which features a large answer space and high-quality test cases that are difficult to ‘guess’ even with a large number of samples.

## 5 Conclusion

We demonstrate that large-scale reinforcement learning (RL) can substantially enhance the reasoning capabilities of strong, small- and mid-sized SFT models. We propose performing RL on math-only prompts first, followed by code-only prompts. Notably, math-only RL significantly boosts performance not only on math benchmarks but also on code reasoning tasks. Crucially, subsequent code-only RL further improves code benchmark performance with minimal to no degradation in math results. To support this process, we develop a robust data curation pipeline that collects challenging prompts with high-quality, verifiable answers and test cases, enabling verification-based RL across both domains. We derive several key empirical insights from RL training. In particular, we find that RL not only elicits the foundational reasoning capabilities acquired during pretraining and supervised fine-tuning, but also pushes the limits of the model's reasoning ability, enabling it to solve previously unsolvable problems.

## 6 Acknowledgement

We would like to extend our gratitude to the NVIDIA Nemo team for the valuable discussion and collaboration on building reasoning models. We especially wish to thank Boris Ginsburg, Oleksii Kuchaiev, Igor Gitman, Wei Du, Somshubra Majumdar, Siddhartha Jain, Jiaqi Zeng, Yi Dong, Alexander Bukharin, Olivier Delalleau, Tugrul Konuk, Vahid Noroozi, and Jonathan Cohen.

## References

[1] Wasi Uddin Ahmad, Sean Narenthiran, Somshubra Majumdar, Aleksander Ficek, Siddhartha Jain, Jocelyn Huang, Vahid Noroozi, and Boris Ginsburg. Opencodereasoning: Advancing data distillation for competitive coding. arXiv preprint arXiv:2504.01943, 2025. 3, 4, 8

[2] Alisson Azzolini, Hannah Brandon, Prithvijit Chattopadhyay, Huayu Chen, Jinju Chu, Yin Cui, Jenna Diamond, Yifan Ding, Francesco Ferroni, Rama Govindaraju, et al. Cosmos-reason1: From physical common sense to embodied reasoning. arXiv preprint arXiv:2503.15558, 2025. 3

[3] Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions, February 2025. URL https://matharena.ai/.8

[4] Akhiad Bercovich, Itay Levy, Izik Golan, Mohammad Dabbah, Ran El-Yaniv, Omri Puny, Ido Galil, Zach Moshe, Tomer Ronen, Najeeb Nabwani, et al. Llama-Nemotron: Efficient Reasoning Models. arXiv preprint arXiv:2505.00949, 2025. 3, 4, 8

[5] Huayu Chen, Kaiwen Zheng, Qinsheng Zhang, Ganqu Cui, Yin Cui, Haotian Ye, Tsung-Yi Lin, Ming-Yu Liu, Jun Zhu, and Haoxiang Wang. Bridging supervised learning and reinforcement learning in math reasoning. arXiv preprint, 2025. 4

[6] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374, 2021. 4

[7] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021. 4

[8] Bofei Gao, Feifan Song, Zhe Yang, Zefan Cai, Yibo Miao, Qingxiu Dong, Lei Li, Chenghao Ma, Liang Chen, Runxin Xu, et al. Omni-math: A universal olympiad level mathematic benchmark for large language models. arXiv preprint arXiv:2410.07985, 2024. 6

[9] Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The llama 3 herd of models. arXiv preprint arXiv:2407.21783, 2024. 4

[10] Daya Guo, Qihao Zhu, Dejian Yang, Zhenda Xie, Kai Dong, Wentao Zhang, Guanting Chen, Xiao Bi, Yu Wu, YK Li, et al. Deepseek-coder: When the large language model meets programming—the rise of code intelligence. arXiv preprint arXiv:2401.14196, 2024. 4

[11] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. Deepseek-R1: Incentivizing reasoning capability in LLMs via reinforcement learning. arXiv preprint arXiv:2501.12948, 2025. 3, 4, 5, 8

[12] Jujie He, Jiacai Liu, Chris Yuhao Liu, Rui Yan, Chaojie Wang, Peng Cheng, Xiaoyu Zhang, Fuxiang Zhang, Jiacheng Xu, Wei Shen, Siyuan Li, Liang Zeng, Tianwen Wei, Cheng Cheng, Bo An, Yang Liu, and Yahui Zhou. Skywork open reasoner series, 2025. Notion Blog. 3, 4, 8

[13] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. NeurIPS, 2021. 8

[14] HuggingFace. Open r1: A fully open reproduction of deepseek-r1, January 2025. URL https://github.com/huggingface/open-r1.8

[15] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. arXiv preprint arXiv:2403.07974, 2024. 4, 5, 8

[16] Diederik P Kingma. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980, 2014.7

[17] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023. 5

[18] Jia Li, Edward Beeching, Lewis Tunstall, Ben Lipkin, Roman Soletskyi, Shengyi Costa Huang, Kashif Rasul, Longhui Yu, Albert Jiang, Ziju Shen, Zihan Qin, Bin Dong, Li Zhou, Yann Fleureau, Guillaume Lample, and Stanislas Polu. Numinamath. [https://huggingface.co/AI-MO/NuminaMath-CoT] (https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf), 2024. 6

[19] Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let's verify step by step. In The Twelfth International Conference on Learning Representations, 2023. 4

[20] Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-V3 technical report. arXiv preprint arXiv:2412.19437, 2024. 3

[21] Chris Yuhao Liu, Liang Zeng, Jiacai Liu, Rui Yan, Jujie He, Chaojie Wang, Shuicheng Yan, Yang Liu, and Yahui Zhou. Skywork-reward: Bag of tricks for reward modeling in llms. arXiv preprint arXiv:2410.18451, 2024. 4

[22] Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by chatGPT really correct? rigorous evaluation of large language models for code generation. In Thirty-seventh Conference on Neural Information Processing Systems, 2023. URL https://openreview.net/forum?id=1qvx610Cu7.8

[23] Jiawei Liu, Songrun Xie, Junhao Wang, Yuxiang Wei, Yifeng Ding, and Lingming Zhang. Evaluating language models for efficient code generation. In First Conference on Language Modeling, 2024. URL https://openreview.net/forum?id=IBCBMeAhmC.8

[24] Zihan Liu, Yang Chen, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. AceMath: Advancing frontier math reasoning with post-training and reward modeling. arXiv preprint arXiv:2412.15084, 2024. 4, 5

[25] Michael Luo, Sijun Tan, Roy Huang, Xiaoxiang Shi, Rachel Xin, Colin Cai, Ameen Patel, Alpay Ariyak, Qingyang Wu, Ce Zhang, Li Erran Li, Raluca Ada Popa, and Ion Stoica. Deepcoder: A fully open-source 14b coder at o3-mini level, 2025. Notion Blog. 3, 4, 6, 8

[26] Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Y. Tang, Manan Roongta, Colin Cai, Jeffrey Luo, Li Erran Li, Raluca Ada Popa, and Ion Stoica. DeepScaleR: Surpassing O1-Preview with a 1.5B Model by Scaling RL, 2025. Notion Blog. 3, 4, 6

[27] Yingqian Min, Zhipeng Chen, Jinhao Jiang, Jie Chen, Jia Deng, Yiwen Hu, Yiru Tang, Jiapeng Wang, Xiaoxue Cheng, Huatong Song, Wayne Xin Zhao, Zheng Liu, Zhongyuan Wang, and Ji-Rong Wen. Imitate, explore, and self-improve: A reproduction report on slow-thinking reasoning systems. arXiv preprint arXiv:2412.09413, 2024. 6

[28] Ivan Moshkov, Darragh Hanley, Ivan Sorokin, Shubham Toshniwal, Christof Henkel, Benedikt Schifferer, Wei Du, and Igor Gitman. Aimo-2 winning solution: Building state-of-the-art mathematical reasoning models with openmathreasoning dataset. arXiv preprint arXiv:2504.16891, 2025. 3, 4, 8

[29] OpenAI. Learning to reason with LLMs, 2024. 3, 4, 8

[30] Team Qwen. Qwen3, April 2025. URL https://qwenlm.github.io/blog/qwen3/.3,4

[31] Team Qwen. Qwq-32b: Embracing the power of reinforcement learning, March 2025. URL https://qwenlm.github.io/blog/qwq-32b/.4,8

[32] Ant Research RL Lab. Areal: Ant reasoning rl. https://github.com/inclusionAI/AReaL, 2025.4, 8

[33] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347, 2017. 4

[34] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. DeepseekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024. 4, 6, 13

[35] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient rlhf framework. arXiv preprint arXiv: 2409.19256, 2024. 5

[36] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. Advances in neural information processing systems, 35:24824–24837, 2022. 4

[37] Liang Wen, Yunke Cai, Fenrui Xiao, Xin He, Qi An, Zhenyu Duan, Yimin Du, Junchen Liu, Lifu Tang, Xiaowei Lv, et al. Light-R1: Curriculum SFT, DPO and RL for Long COT from Scratch and Beyond. arXiv preprint arXiv:2503.10460, 2025. 3, 6, 8

[38] Ronald J Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. Machine learning, 8:229–256, 1992. 5

[39] An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. arXiv preprint arXiv:2412.15115, 2024. 8

[40] An Yang, Beichen Zhang, Binyuan Hui, Bofei Gao, Bowen Yu, Chengpeng Li, Dayiheng Liu, Jianhong Tu, Jingren Zhou, Junyang Lin, et al. Qwen2.5-Math technical report: Toward mathematical expert model via self-improvement. arXiv preprint arXiv:2409.12122, 2024. 4

[41] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, et al. DAPO: An open-source LLM reinforcement learning system at scale. arXiv preprint arXiv:2503.14476, 2025. 3, 4

[42] Yang Yue, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Shiji Song, and Gao Huang. Does reinforcement learning really incentivize reasoning capacity in llms beyond the base model? arXiv preprint arXiv:2504.13837, 2025. 13

[43] Huaye Zeng, Dongfu Jiang, Haozhe Wang, Ping Nie, Xiaotong Chen, and Wenhu Chen. Acecoder: Acing coder rl via automated test-case synthesis. arXiv preprint arXiv:2502.01718, 2025. 4

[44] Zihan Zheng, Zerui Cheng, Zeyu Shen, Shang Zhou, Kaiyuan Liu, Stanley Wei, Hansen He, Dongruixuan Li, Hangyi Hao, Jianzhu Yao, Peiyao Sheng, Zixuan Wang, Wenhao Chai, Peter Henderson, Aleksandra Korolova, Pramod Viswanath, Saining Xie, and Jingbo Shang. Livecodebench pro: How olympiad medalists view llms in competitive programming?, 2025. URL https://livecodebenchpro.com/. Available at LiveCodeBench Pro website. 8

## A Appendix

### A.1 Instruction for evaluation

## Math

```txt
Please reason step by step, and put your final answer within \\boxed{{}}.
```

## No Starter Code (Python)

```txt
Write Python code to solve the problem. Please place the solution code in the following format:
```python
# Your solution code here
```

## Has Starter Code

```txt
Solve the problem starting with the provided function header.
Function header:
...
<starter_code>
...
Please place the solution code in the following format:
```python
# Your solution code here
...
```

### A.2 Example of AceReason-Nemotron-14B response to simple query

```txt
User: hi
Model:
<think>
Alright, the user wrote "hi" in the middle of the message.
Probably just saying hello.
I should respond in a friendly and welcoming way.
Maybe ask how I can assist them today.
Keep it open-ended to encourage them to share what they need help with.
</think>
Hello! How can I assist you today?
```

```markdown
User: How many strawberries do I need to collect 9 r's?
Model:
<think>
First, I need to understand what the user is asking. They want to know how many strawberries are needed to collect 9 r's.

I interpret r's as the letter 'r'. Each strawberry is associated with a certain number of 'r's.

Looking at the word strawberry, I count the number of 'r's it contains. There are three 'r's in strawberry.

If one strawberry provides three 'r's, then to get a total of nine 'r's, I divide the total needed by the number each strawberry provides.

So, nine divided by three equals three.

Therefore, the user needs to collect three strawberries to have nine 'r's.
</think>

To determine how many strawberries you need to collect **9 "r's**, let's break it down step by step.

### Step 1: Understand the Context
- It seems you're referring to the letter **"r"** within the word **strawberry.**

### Step 2: Count the r's in strawberry
- Let's look at the word **strawberry**: 
- **s t r a w b e r r y**
- **r**, **r**, **r** (there are **3 r's**)

### Step 3: Calculate the Number of Strawberries Needed
- Each **strawberry** contains **3 r's.**
- To collect **9 r's**, you would need:

\[ 
\text{Number of strawberries} = \frac{\text{Total r's needed}}{\text{r's per strawberry}} = \frac{9}{3} = 3
\]

### Final Answer
\[ 
\boxed{3}
\]
```

### A.3 Additional Math-RL Analysis

In Figure 9, we show the accuracy on AIME2025 during math RL training. We found the stage 2 (16K) training leads to a large performance improvement within 300 steps. In Figure 10, we plot boxplots of AIME2024 and AIME2025 accuracy for the 7B and 14B AceReason model comparing to DeepSeek-R1-Distill-Qwen. We can observe the accuracy of AceReason over 64 generations at 25% and 75% percentile and median, significantly improve over the distilled SFT model. Finally, in Figure 11, we inspect the problem-level solve rate for AceReason-Nemotron-14B on AIME2024 and AIME2025. On AIME24 and AIME25, the AceReason model solves one additional problem. We also observe large gains on problems with higher initial accuracy, showing the benefits of RL training.

![](images/ee74f7d1af8be322e60b618de955b6786393fa92e549914aed50b913ea06d79c.webp)  
Figure 9: Model accuracy on AIME2025 during math-only RL training.

![](images/ef37d52ad77fda4a3f04a50883cabf3a09288a9c04f4ae7fbd6ff84f80b81f1d.webp)  
(a) 7B

![](images/0c518f37f93532721d08dd607ad5a2562ad9bbbb5dcf7302e16fc901480e31eb.webp)  
(b) 14B

Figure 10: Boxplot of AceReason vs Deepseek-R1-Distill on AIME24/25 over 64 generations.  
![](images/f2d69658a6509040cfd1150a88652358f7349558290d8dadd3675de06599769c.webp)  
Problem ID

![](images/5da7967abc2d10d69c1951a2a5d6daaa9b0df14ba1d6b68d3bc64482f2ced1e1.webp)  
Problem ID  
Figure 11: Comparison of problem-solving rates after RL training.

### A.4 Code-RL Dataset Curation Details

We collect our Code-RL training data from various modern competitive programming platforms, such as AtCoder, LeetCode, Aizu, etc., with public strong test cases, while most open-sourced coding datasets (e.g., TACO, APPs) suffer from noisy problem statements, self-contamination, and weak LLM synthetic test cases that are unreliable for RL training. To ensure data quality, we performed very strict filtering rules, by filtering out 1) Multi-solution or interactive problems that requires special judge or other external tools; 2) Problems where images within the statement obscure a clear understanding; 3) Problems containing incorrect test cases or those lacking golden solutions; 4) Problems with weak test cases that allow incorrect solutions to pass all tests. Furthermore, to prevent self-contamination within our collected problem set, we conduct strict problem statement and source URL matching. To avoid any potential contamination of our test set, we exclude all problems released after 20240801, and apply n-gram matching (with n = 14) to our testing set problem statement.

To prepare for subsequent curriculum training for Code-RL, we estimate the relative difficulty of the collected problems. We deploy the local DeepSeek-R1-671B model, allow it to generate 8 attempts on each problem, and assign a corresponding difficulty score ranging from 0 to 8. Problems that the DeepSeek-R1-671B model failed to solve in all 8 attempts are excluded from the training set. Following this aggressive filtering process, 8,520 problems remain, forming our final Code-RL training set.
