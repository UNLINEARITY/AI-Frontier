---
id: nvidia:acereason-nemotron-technical-report
title: AceReason-Nemotron: Advancing Math and Code Reasoning through Reinforcement Learning
source_url: https://arxiv.org/abs/2505.16400v3
source_sha256: 29e0386797a739eea1c83300f71f02388f33fb9e6e39bacbdd254e2588509dca
arxiv_id: 2505.16400
arxiv_version: v3
arxiv_eprint_sha256: 195f1fbfd3898f1dedb3fee300ca1024c2a66c13d519feaf3497dd11b78a4c2d
arxiv_main_tex: paper.tex
---
# AceReason-Nemotron: Advancing Math and Code Reasoning through Reinforcement Learning

Yang Chen[^1]$^\ddagger$,  Zhuolin Yang$^*$$^\ddagger$,  Zihan Liu,  Chankyu Lee,  Peng Xu, \
**Mohammad Shoeybi,  Bryan Catanzaro,  Wei Ping[^2][^3]**

![](images/ed8b9a29288ca2fff10e455df262a64225d2688e3d8584923edd699ea12d821f.webp)

Figure 1: Benchmark accuracy of AceReason-Nemotron-7B/14B on AIME25 (avg@64) and LiveCodeBench v5 (2024.08 - 2025.02, avg@8) using 32768 output length.

# 1 Introduction

Reasoning capabilities are a fundamental component of AI. Since the introduction of OpenAI o1 \[29\], building reasoning models using large-scale reinforcement learning (RL) has attracted significant attention. Remarkable progress has followed the open-sourcing of DeepSeek-R1 \[11\], empowering the open LLM and research communities to develop state-of-the-art reasoning models through RL or distillation. However, key technical details necessary for reproduction, such as data curation strategies and the specific RL training recipe, were omitted from the original DeepSeek-R1 report \[11\], leaving the community scrambling to replicate its success.

Subsequent efforts by different teams explored diferent model sizes (e.g., 1.5B \[26\], 7B \[37\], 14B \[25\], and 32B-only \[41\]), different initial checkpoints (e.g., base models \[41\] and distilled reasoning models \[12\]), and different target domains (e.g., math \[26\], code \[25\], and physical AI \[2\]). Each study demonstrates a potential path to success in specific settings but lacks a conclusive or consistent training recipe. Moreover, both DeepSeek-R1 \[11\] and Llama-Nemotron \[4\] report that distillation outperforms RL for small and mid-sized models, recommending RL only for the largest models, such as the DeepSeek-V3-671B \[20\] or Llama-3.1-Nemotron-Ultra-253B. The most recent release of Qwen3 adopts a similar strategy \[30\].

In this work, we demonstrate that large-scale reinforcement learning (RL) can significantly enhance the reasoning capabilities of strong small- and mid-sized SFT models (DeepSeek-R1-Qwen-Distilled-7B/14B)—achieving performance competitive with state-of-the-art distillation-based results at 7B, and surpassing them at 14B \[28, 1\].

Specifically, we make the following contributions:

1.  We propose conducting math-only and code-only RL separately: the distilled SFT model is first trained on math-only prompts, followed by training on code-only prompts. This approach was initially motivated by training efficiency considerations, as the average verification time for code is significantly longer than that for math. Subsequently, we found two exciting observations: *i)* Math-only RL significantly boosts the performance of strong distilled models not only on math benchmarks (e.g., +14.6% / +17.2% on AIME 2025 for the 7B / 14B models), but also on code reasoning tasks (e.g., +6.8% / +5.8% on LiveCodeBench v5 for the 7B / 14B models); see Table 1 for details. *ii)* Extended iterations of code-only RL lead to minimal or no degradation on math reasoning tasks (e.g., +1.0% / -0.8% on AIME 2024 / 2025 for the 7B model); see Table 4 for details. These observations contrast with domain-specific supervised fine-tuning (SFT), which can lead to catastrophic forgetting and degraded performance on other domains.

2.  We develop and share a systematic data curation recipe to collect high quality math problems with verifiable answers, as well as coding descriptions with test cases, ensuring that all data is reliable and testable. We will open-source the dataset for the benefit of the community.

3.  To ensure consistent conclusions, we examine the RL training recipe through detailed ablation studies and analysis under state-of-the-art settings. Our findings include: *i)* Curriculum learning with a progressively increasing maximum response length improves both training efficiency and final accuracy on reasoning benchmarks. *ii)* On-policy parameter updates stabilize the RL process. *iii)* RL not only elicits the foundational reasoning capabilities acquired during pretraining and supervised fine-tuning (e.g., distillation), as evidenced by significant improvements in pass$@$1, but also expands the model’s capabilities to solve previously unsolvable problems, as demonstrated by substantial and consistent gains from pass$@$64 to even pass$@$1024.

# 2 Related Work

Training LLMs to reason has been a long-standing research focus \[36\], especially in the domains of code \[6\] and math \[7\]. In recent years, major development efforts have focused on acquiring reasoning capabilities by training on math and code data during both the pretraining and supervised fine-tuning (SFT) stages \[34, 10, 9, 40, 24\]. Reinforcement learning (RL) has previously been explored for math reasoning using reward models tailored to the math and code domains \[34, 40\]. However, the gains have been limited, largely due to the inherent challenges of reward modeling in mathematical and coding domains \[19, 24, 21\].

The release of OpenAI o1 \[29\], and especially the open-sourcing of DeepSeek-R1 \[11\], highlights the effectiveness of large-scale RL through rule-based verification. In the case of math problems with deterministic answers, models are required to output the final result in a specific format (e.g., boxed), enabling accurate rule-based verification \[40, 24\]. For code problems, feedback is provided through compilation and execution against predefined test cases \[43, 25\].

Due to the absence of key implementation details in frontier models, such as RL training recipes and data curation strategies, subsequent works have explored and shared data curation methods \[26, 12, 25\], and introduced various techniques to improve and stabilize the widely adopted GRPO training \[34\]. These include progressively increasing the maximum response length \[26, 25, 12\], clip-higher to mitigate entropy collapse \[41\], and overlong filtering to avoid penalties from truncated generations within the maximum response length \[41\]. Many of these efforts focus exclusively on either the math domain \[26, 41, 5, 32\] or the code domain \[25, 43\], highlighting the difficulty of handling heterogeneous prompts and inherent complexity of RL training. Furthermore, the range of reported benchmarks remains limited, typically to AIME 2024 / 2025, and LiveCodeBench \[15\], compared to broader evaluations in frontier reasoning models \[11, 30\].

Another line of follow-up work focuses on distilling existing frontier reasoning models, which are originally trained via RL \[11, 31\], through strong-to-weak distillation using rejection sampling \[1, 28, 4\], as prior studies have found that RL yields suboptimal results for smaller models compared to distillation \[11, 4\]. In this work, we initiate RL from strong distilled models, and show that it can achieve results that are competitive with or surpass existing state-of-the-art distillation-based approaches on math \[28\] and code \[1\].

# 3 Method

## 3.1 Framework

We adopt the GRPO algorithm \[34\], as used in DeepSeek-R1, instead of PPO \[33\], due to its simplicity and the advantage of not requiring a separate value function model. For each question-answer pair $(q, a)$, we sample from policy model $\pi_{\theta_\text{old}}$ to generate a group of $G$ individual rollouts $\{ o_i\}_{i=1}^G$. We assign a reward score $S_i = S(o_i, a)$ to each response $o_i$, given the oracle answer $a$, using a rule-based reward function $S$. We employ the token-level policy gradient loss variant of GRPO, as introduced by Yu et al. \[41\],

$$\begin{equation}
\begin{aligned}
\mathcal{J}_\text{GRPO}(\theta)& = \mathbb{E}_{(q,a)\sim \mathcal{D},~ \{o_i\}_{i=1}^G\sim \pi_{\theta_\text{old}}(\cdot\mid q)} \\&
\Bigg[ \frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|} \Bigg( 
\min \Big( r_{i,t}(\theta) \hat{A}_{i,t},  
\ \text{clip} \Big( r_{i,t}(\theta), 1 - \varepsilon, 1 + \varepsilon \Big) \hat{A}_{i,t} \Big)
- \beta D_{\text{KL}}(\pi_{\theta} || \pi_{\text{ref}}) 
\Bigg) \Bigg],

\end{aligned}
\end{equation}$$ therein, $$\begin{equation}
    r_{i,t}(\theta)=\frac{\pi_{\theta}(o_{i,t} \mid q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t} \mid q,o_{i,<t})},~
    \hat{A}_{i,t} = \frac{S_i - \text{mean}(\{S_i\}_{i=1}^G)}{\text{std}(\{S_i\}_{i=1}^G)} ~\text{for}~ \forall t ,
\end{equation}$$ where $r_{i,t}(\theta)$ is the token-level importance weight, and the token-level advantage $\hat{A}_{i,t}$ within each response is uniformly assigned with the value of normalized reward score across the group $\{S_i\}_{i=1}^G$.

Our experiments strictly adhere to on-policy training by performing a single gradient update after generating a group of $G$ rollouts. This approach ensures stable RL training and helps prevent entropy collapse. Consequently, the policy used for data collection matches the current policy, i.e., $\pi_{\theta_\text{old}}(\cdot \mid q) = \pi_{\theta}(\cdot \mid q)$, and the importance weight $r_{i,t}(\theta) = 1$. Additionally, we eliminate the KL divergence term by setting $\beta = 0$, thus the GRPO objective becames *REINFORCE* objective \[38\] with group-normalized rewards, $$\begin{equation}
\begin{aligned}
\mathcal{J}_\text{GRPO}(\theta)& = \mathbb{E}_{(q,a)\sim \mathcal{D},~ \{o_i\}_{i=1}^G\sim \pi_{\theta}(\cdot\mid q)}
\Bigg[
\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}
\hat{A}_{i,t}
\Bigg].

\end{aligned}
\end{equation}$$ So, the update rule becomes, $$\begin{equation}
\begin{aligned}
\nabla_{\theta}  \mathcal{J}_\text{GRPO}(\theta)& = \mathbb{E}_{(q,a)\sim \mathcal{D},~ \{o_i\}_{i=1}^G\sim \pi_{\theta}(\cdot\mid q)}
\Bigg[
\frac{1}{\sum_{i=1}^{G}|o_i|}\sum_{i=1}^{G}\sum_{t=1}^{|o_i|}
\nabla_{\theta} 
\log \pi_{\theta}(o_{i,t} \mid q, o_{i,<t})
\cdot
\hat{A}_{i,t}
\Bigg].

\end{aligned}
\end{equation}$$

We started RL experiments from distilled reasoning models DeepSeek-R1-Qwen-Distilled-7B/14B \[11\], ensuring that the experiments were conducted under controlled conditions without introducing variations in distillation data or fine-tuning compute. We use the veRL framework \[35\], which implements token-level loss for GRPO, and employ the vLLM inference engine (v0.7.3) \[17\] for sample generation. Our custom modification includes adding math and code reward functions (verifiers) to the implementation. All experiments are conducted using 128 NVIDIA H100 GPUs.

#### Reward functions:

- For verification of math problems, we employ a rule-based Python verification function built on top of `sympy`, following the approach of AceMath \[24\]. Specifically, it relies on antlr4-python3-runtime (v4.11.1) and sympy (v1.12). This specific configuration is crucial for ensuring accurate symbolic equivalence. We extract the answer from `\\boxed{}` appearing after the `<\think>` token and assign rewards strictly based on the correctness of this answer (1 for correct, 0 for incorrect), without applying any format-based rewards or length penalties. Using a process pool with 64 workers, the average verification time is approximately 3.9 seconds per 1024 instances.

- For coding problem verification, we utilize a local sandbox verifier, following the code execution tools implemented in the LiveCodeBench repository \[15\]. Given the model’s output, we extract the code generated within ```` ```python[code]``` ```` code block that follows `<\think>` token. Binary rewards are then assigned based on code execution outcome on full set of test cases. A positive reward will be granted if and only if the extracted code successfully passes all test cases within the specific time limit. Using a process pool with 64 workers, the average verification time for code is approximately $552.4$ seconds per 1024 instances.

Given the significant difference in verification time between math and code, we propose conducting math-only and code-only RL separately.

## 3.2 Math-only RL

### 3.2.1 Data Curation

We developed a data collection and verification pipeline to generate high-quality mathematical data for RL training. Our dataset combines DeepScaler \[26, 8, 27\] and NuminaMath \[18\], covering algebra, combinatory, number theory, and geometry. We apply 9-gram filtering to avoid contamination with common math benchmarks and implement filtering rules to exclude unsuitable data, such as questions involving multiple sub-questions, multiple-choice or true/false questions, overly long or complex answers, proof-based questions, non-English content, references to figures, or excessively brief prompts.

Since NuminaMath data often originates from online sources processed through OCR and parsing tools, it contains considerable noise due to incorrect questions or answers. To address this, we use the DeepSeek-R1 model with up to eight attempts per question, retaining only those that achieve correct majority-voted solutions via a rule-based verifier. Questions that are consistently unsolvable by DeepSeek-R1 often exhibit ambiguity or OCR-related errors upon human inspection and are therefore discarded. We further filter out questions requiring fewer than 2000 R1 response tokens to answer, as we consider these questions to be solvable without extensive reasoning, and downsample problems with responses of 2000–4000 tokens to balance the dataset based on response length. Our final, rigorously verified dataset contains approximately 49000 high-quality math problems suitable for RL training.

### 3.2.2 Training Process

RL training can be computationally intensive when involving long CoT reasoning, with around 80% training time spent on generating model outputs. To address this challenge, our RL pipeline focuses on enhancing reliability and efficiency through three primary strategies: 1) strict on-policy training to maintain stable training and prevent entropy collapse, 2) stage-wise length extension from 8K to 32K tokens, and 3) curriculum training using increasingly difficult prompts at later stages.

- **On-policy training to stabilize entropy loss**. The entropy of the policy model serves as a key metric for assessing its ability to explore during RL training. In early experiments, we found applying multiple ($2$ or $4$) gradient updates after model generation with a group of $G$ rollouts per prompt led to rapid entropy collapse around $100$ steps (see Figure 3). In contrast, using exactly one gradient update after model generation, as in original DeepSeek-Math’s GRPO implementation \[34\], consistently prevented collapse. We therefore adopted this strict on-policy approach throughout RL training.

- **Length extension to accelerate training**. Length extension has been shown to be effective for smaller models (e.g., the $1.5$B DeepScaler \[26\]), but Wen et al. \[37\] reported challenges in scaling to larger models, as training at an $8$K response length initially led to degraded performance. In contrast, we were surprised to observe substantial performance improvements when extending training from $8$K to $16$K maximum response length. Based on this, we adopted a stage-wise length extension strategy ($8$K → $16$K → $24$K → $32$K) to enable more efficient training, as directly starting from $16$K or $24$K resulted in suboptimal results (see Figure 3).

- **Harder problems to push the model**. We used curriculum learning by introducing more difficult prompts during the $24$K and $32$K stages. As the model mastered easier examples, their advantage reach $0$ in the GRPO objective. We filtered prompts by model pass rate, filtering out those with pass rate $>$ $6/16$, which significantly improves model performance (Table 3).

<table>
<caption>Table 1: Math-only RL improves code reasoning, demonstrating cross-domain generalization through reinforcement learning. In contrast, math-only SFT can yield poor performance on code benchmark.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Models</strong></th>
<th style="text-align: center;"><table>
<caption>Table 1: Math-only RL improves code reasoning, demonstrating cross-domain generalization through reinforcement learning. In contrast, math-only SFT can yield poor performance on code benchmark.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>AIME24</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 1: Math-only RL improves code reasoning, demonstrating cross-domain generalization through reinforcement learning. In contrast, math-only SFT can yield poor performance on code benchmark.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>AIME25</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 1: Math-only RL improves code reasoning, demonstrating cross-domain generalization through reinforcement learning. In contrast, math-only SFT can yield poor performance on code benchmark.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>LCB v5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@8</span></span></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-7B</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">39.0</td>
<td style="text-align: center;">37.6</td>
</tr>
<tr>
<td style="text-align: left;">AceReason-Nemotron-7B (math-only RL)</td>
<td style="text-align: center;"><strong>69.0</strong></td>
<td style="text-align: center;"><strong>53.6</strong></td>
<td style="text-align: center;"><strong>44.4</strong> <span><span style="color: Green">(6.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
</tr>
<tr>
<td style="text-align: left;">OpenMath-Nemotron-14B (math-only SFT)</td>
<td style="text-align: center;">76.3</td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;">19.3</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-14B</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">50.2</td>
<td style="text-align: center;">53.1</td>
</tr>
<tr>
<td style="text-align: left;">AceReason-Nemotron-14B (math-only RL)</td>
<td style="text-align: center;"><strong>78.6</strong></td>
<td style="text-align: center;"><strong>67.4</strong></td>
<td style="text-align: center;"><strong>58.9</strong> <span><span style="color: Green">(5.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
</tr>
</tbody>
</table>

**Math RL improves code reasoning**. In Table 1, we show performing math RL not only improves math reasoning on AIME24/25 but also boosts LiveCodeBench v5 score to $44.4\%$ $\textcolor{Green}{(6.8\%\uparrow)}$ for 7B and $58.9\%$ $\textcolor{Green}{(5.8\%\uparrow)}$ for 14B, which already outperforms the very recent code RL model DeepCoder-14B $(57.9\%)$ \[25\]. Furthermore, we show that math-only RL improves coding performance across all problem topics—not just math-related coding tasks (see Figure 4 in section 4.3.5). This cross-domain generalization is a compelling advantage of reinforcement learning. In contrast, domain-specific supervised fine-tuning (SFT) often results in poor performance on other domains.

We used a batch size of $128$, sampling $G = 8$ responses per prompt for $8$K length training and $16$ responses otherwise. We adopted a learning rate of $1\times10^{-6}$ with AdamW \[16\], and set both the entropy loss coefficient and KL loss coefficient $\beta$ to $0$.

## 3.3 Code-only RL

### 3.3.1 Data Curation

We curated our code-only RL training dataset from modern competitive programming platforms using strict selection criteria to ensure high-quality coding problems. The dataset includes both function-calling and standard input/output (stdin/stdout) formats and covers a wide range of algorithmic topics, including graph theory, data structures, number theory, greedy algorithms, and more.

To ensure stability for RL training, we filtered out problems incompatible with standard output comparison (e.g., multi-solution or interactive problems requiring special judges) or those needing platform-specific templates, thereby minimizing potential *false negative* reward. Furthermore, we curated strong testcases covering tricky edge cases or extreme cases under input limitations, ensuring that incorrect solutions would fail and thereby eliminating potential *false positive* reward. As discussed in Section 4.3.6, both false positive reward and false negative reward can obfuscate RL training by introducing noisy reward signals. To gauge difficulty, we evaluated each problem using DeepSeek-R1-671B with 8 rollouts, assigning a difficulty score from 0 to 8. Problems where the model failed all 8 attempts (level 8) were excluded. Finally, we performed careful benchmark decontamination and problem deduplication across platforms using n-gram context analysis and original URL matching (see Section A.4 for details). After such aggressive filtering process, 8520 problems remained, forming our final training set.

### 3.3.2 Training Process

We apply the two-stage code-only RL pipeline designed to accommodate models of varying scales. The pipeline leverages training sets composed of coding problems within specific difficulty ranges, along with customized settings for maximum response length and sampling temperature.

- **Stage 1** initiates the code RL process, launching after prior math-only RL to ensure training stability. In Stage $1$, training data is constructed by difficulty: problems with difficulty up to level $5$ are used for $7$B model, while problems up to level $7$ are used for $14$B model. We set maximum response length as 24000, temperature as $0.6$ and number of rollouts as $8$ for Stage $1$ training.

- **Stage 2** employs the full set of training problems with 32768 maximum response length. In this stage, we implement an epoch-wise filtering strategy by filtering out relatively easy problems w.r.t. prior epoch checkpoints and gradually increasing the sampling temperature from $0.6$ to $1.0$, number of rollouts from $8$ to $16$ across epochs. This aims to encourage policy convergence while encouraging exploration.

We set batch size to 128 and learning rate to $5\times10^{-6}$ with AdamW, continuing training in both stages until policy converges. Regarding the reward function, we adopt the strict rule-based reward: positive reward 1 is granted if and only if the generated code successfully passes all test cases for the given problem. As for efficient evaluation, we deploy a parallelized local verifier to check testcase correctness.

## 3.4 Summary of Training Curriculum

We use DeepSeek-R1-Distill-Qwen2.5-7B and 14B as our initial SFT models. To integrate math-only and code-only RL, we first perform math-only RL with stage-wise length extension from 8K to 24K. Next, we apply code-only RL, further extending the length from 24K to 32K. Finally, we conduct math-only RL with a response length of 32K. We find that this training curriculum is slightly more effective and efficient in practice than first performing math-only RL from 8K to 32K, followed by code-only RL from 24K to 32K.

# 4 Evaluation

We provide the experimental setup, results, and extensive analysis in this section. The main results are summarized in Table 2.

## 4.1 Experimental Setup

Our experiments start from strong SFT models, DeepSeek-R1-Distill-Qwen-7B and 14B, which are based on the Qwen2.5 model family \[39\] and distilled from DeepSeek-R1 \[11\]. To ensure consistency and reproducibility, we follow the DeepSeek-R1 evaluation protocol, using a temperature of $0.6$, `top-p` of $0.95$, and a maximum output length of 32768 tokens.

### 4.1.1 Math Evaluation

We use a diverse math competition benchmarks, including AIME2024, AIME2025, MATH500 \[13\], in addition with HMMT2025 Feb and BRUMO2025 from MathArena \[3\]. Due to the high variance in outputs from reasoning models when using sampling, we report pass$@$1 performance averaged over $k$ generations (avg$@k$). For small-scale benchmarks such as AIME, we use $k=64$, following DeepSeek-R1. This choice of $k$ is critical for obtaining a reliable evaluation, as lower values of $k$ lead to a significantly higher standard error of the mean (e.g., on AIME2024 @$16/32/64:$ $1.8/1.2/0.7$).

To isolate the effects of pre-training, we primarily compare with reasoning models based on either Qwen2.5 or Llama-3.1 at similar parameter scales. These include SFT models (distilled from much larger frontier models) such as Light-R1-7B \[37\], OpenMathReasoning-7/14/32B \[28\], and LLaMA-Nemotron-Nano/Super-8/49B \[4\], as well as RL models like AReal-boba-RL-7B \[32\], Skywork-OR1-Math-7B \[12\], and Light-R1-14B \[37\]. For context, we also include frontier reasoning models such as DeepSeek-R1 \[11\], QwQ-32B \[31\], LLaMA-Nemotron-Ultra-253B \[4\], and o3-mini \[29\].

### 4.1.2 Code Evaluation

For coding tasks, we evaluate our AceReason-Nemotron models on LiveCodeBench \[15\] v5 ($20240801-20250201$) and v6 ($20250201-20250501$) subsets, containing recently released AtCoder, LeetCode problems. We also report Codeforces ELO and percentile number of our models based on LiveCodeBench Pro dataset \[44\], which contains Codeforces problems ranging from $202407$ to $202412$. We also include evaluations on EvalPlus \[23, 22\] benchmark.

We compare our model with state-of-the-art open-sourced code-gen LLMs of similar parameter scales, including OlympicCoder-7B \[14\], Llama-3.1-Nemotron-Nano-8B-v1 \[4\], OpenCodeReasoning-7B/14B \[1\], DeepCoder-14B \[25\]. For further context, we also include strong frontier reasoning models as titled above.

<table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Models</strong></td>
<td style="text-align: center;"><strong>AIME</strong></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>MATH</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>500</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@4</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>HMMT</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>2025</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>BRUMO</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>2025</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><strong>LiveCodeBench</strong></td>
<td style="text-align: center;"><strong>Codeforces</strong></td>
<td style="text-align: center;"><strong>EvalPlus</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>2024</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>2025</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>v5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@8</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>v6</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@8</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>ELO</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">pass@1</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Percentile</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">pass@1</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 2: <strong>Math and Code reasoning evaluation</strong>. We report pass@1 averaged over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> generations (avg@<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math>) following the DeepSeek-R1 evaluation framework (template, temperature=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.6</mn><annotation encoding="application/x-tex">0.6</annotation></semantics></math>, <code>top_p</code>=<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>, max response length=32768). By default, we report self-reported numbers from model developers if they are available. Otherwise, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^\dagger</annotation></semantics></math>we evaluate the model using the same evaluation setting, or <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^\ddagger</annotation></semantics></math>we collected from MathArena or LiveCodeBench leaderboard.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong></strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@4</span></span></td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">QwQ-32B</td>
<td style="text-align: center;">79.5</td>
<td style="text-align: center;">65.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">96.0</td>
<td style="text-align: center;">47.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">63.4</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">1982</td>
<td style="text-align: center;">97.7</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-671B</td>
<td style="text-align: center;">79.8</td>
<td style="text-align: center;">70.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">97.3</td>
<td style="text-align: center;">41.7<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">80.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">65.9</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">2029</td>
<td style="text-align: center;">98.1</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Llama-Nemotron-Ultra-253B</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">72.5</td>
<td style="text-align: center;">97.0</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">o3-mini (low)</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;">48.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">95.8</td>
<td style="text-align: center;">28.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">66.7<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">60.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">1918</td>
<td style="text-align: center;">97.1</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">o3-mini (medium)</td>
<td style="text-align: center;">79.6</td>
<td style="text-align: center;">76.7<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">97.3</td>
<td style="text-align: center;">53.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">80.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">67.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">2036</td>
<td style="text-align: center;">98.1</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">AReal-boba-RL-7B</td>
<td style="text-align: center;">61.9</td>
<td style="text-align: center;">48.3</td>
<td style="text-align: center;">93.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">29.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">58.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">34.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Skywork-OR1-Math-7B</td>
<td style="text-align: center;">69.8</td>
<td style="text-align: center;">52.3</td>
<td style="text-align: center;">94.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">31.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">60.6<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">OlympicCoder-7B</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">40.7</td>
<td style="text-align: center;">37.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">79.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Light-R1-7B</td>
<td style="text-align: center;">59.1</td>
<td style="text-align: center;">44.3</td>
<td style="text-align: center;">92.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">27.6<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">52.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">40.6<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">36.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">Light-R1-14B</td>
<td style="text-align: center;">74.0</td>
<td style="text-align: center;">60.2</td>
<td style="text-align: center;">94.6<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">37.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">67.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">57.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">51.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">DeepCoder-14B (32K-Inference)</td>
<td style="text-align: center;">71.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">56.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">57.9</td>
<td style="text-align: center;">50.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">1922</td>
<td style="text-align: center;">97.2</td>
<td style="text-align: center;">85.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">OpenMath-Nemotron-7B</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">61.2</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">OpenMath-Nemotron-14B</td>
<td style="text-align: center;">76.3</td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">OpenMath-Nemotron-32B</td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">OpenCodeReasoning-Nemotron-7B</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;">46.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">83.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">OpenCodeReasoning-Nemotron-14B</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;">54.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">84.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Llama-Nemotron-Nano-8B-v1</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">95.4</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">46.2<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">81.2<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Llama-Nemotron-Super-49B-v1</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">60.0</td>
<td style="text-align: center;"><strong>96.6</strong></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-7B</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">39.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">92.8</td>
<td style="text-align: center;">26.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">51.2<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">37.6</td>
<td style="text-align: center;">34.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">1189</td>
<td style="text-align: center;">57.4</td>
<td style="text-align: center;">80.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-14B</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">50.2<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">93.9</td>
<td style="text-align: center;">31.7<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">61.1<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;">47.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">1481</td>
<td style="text-align: center;">85.6</td>
<td style="text-align: center;">83.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-32B</td>
<td style="text-align: center;">72.6</td>
<td style="text-align: center;">54.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>†</mo></msup><annotation encoding="application/x-tex">^{\dagger}</annotation></semantics></math></td>
<td style="text-align: center;">94.3</td>
<td style="text-align: center;">33.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">68.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">1691</td>
<td style="text-align: center;">93.2</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Llama-70B</td>
<td style="text-align: center;">70.0</td>
<td style="text-align: center;">55.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">94.5</td>
<td style="text-align: center;">33.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">66.7<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>‡</mo></msup><annotation encoding="application/x-tex">^{\ddagger}</annotation></semantics></math></td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">1633</td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">AceReason-Nemotron-7B</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">94.1</td>
<td style="text-align: center;">33.9</td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;">51.8</td>
<td style="text-align: center;">44.1</td>
<td style="text-align: center;">1475</td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;">84.6</td>
</tr>
<tr>
<td style="text-align: left;">AceReason-Nemotron-14B</td>
<td style="text-align: center;"><strong>78.6</strong></td>
<td style="text-align: center;"><strong>67.4</strong></td>
<td style="text-align: center;">95.0</td>
<td style="text-align: center;"><strong>46.4</strong></td>
<td style="text-align: center;"><strong>72.3</strong></td>
<td style="text-align: center;"><strong>61.1</strong></td>
<td style="text-align: center;"><strong>54.9</strong></td>
<td style="text-align: center;"><strong>2024</strong></td>
<td style="text-align: center;"><strong>98.1</strong></td>
<td style="text-align: center;"><strong>85.7</strong></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

## 4.2 Main Results

From the evaluation results in Table 2, we summarize the key conclusions as follows:

- **RL significantly improves reasoning capabilities.** Our AceReason-Nemotron-7B/14B models show that using RL significantly improves over the initial SFT models (DeepSeek-R1-Distill-Qwen-7B/14B) on both math and coding tasks. Specifically, for math tasks, our AceReason-Nemotron-7B achieves remarkable improvements over SFT model by increasing $14.5\%$ accuracy on AIME 2024, and $14.6\%$ accuracy on AIME 2025. For coding tasks, it achieves $14.2\%$ and $8\%$ accuracy improvements over DeepSeek-R1-Distill-Qwen-7B on LiveCodeBench v5 and v6, respectively. Meanwhile, AceReason-Nemotron-14B improves from $69.7\%/50.2\%$ to $78.6\%/67.4\%$ on AIME24/25, and $53.1\%/47.9\%$ to $61.1\%/54.9\%$ on LiveCodeBench v5/v6 from initial SFT model DeepSeek-R1-Distill-Qwen-14B, even surpassing significantly larger SFT models such as DeepSeek-R1-Distill-Qwen-32B and DeepSeek-R1-Distill-Llama-70B.

- **AceReason-Nemotron vs. SOTA RL-based reasoning models.** While comparing with state-of-the-art open RL-based reasoning models under the same parameter scale, AceReason-Nemotron model still remains its superiority. In math reasoning domain, AceReason-Nemotron-7B model provides competitive results while comparing with strong RL-based models (Skywork-OR1-Math, Light-R1, etc.), while AceReason-Nemotron-14B provides the best-in-class results. In code generation domain, AceReason-Nemotron models outperform all open-sourced reasoning models with similar parameter scale. Its Math-Code ability remains competitive even comparing with frontier reasoning models, such as QWQ-32B, o3-mini, etc.

- **AceReason-Nemotron vs. SOTA models through distillation.** AceReason-Nemotron-14B shows better math and code performance than the latest SOTA specialized distilled model such as OpenMath-14B/32B by +2.1%/+4.4% on AIME24/25, OpenCodeReasoning-14B by +1.7%/+0.8% on LiveCodeBench v5/v6, demonstrating RL leads to higher upper-bound of model performance than distillation. In contrast, at 7B model scale, AceReason-Nemotron-7B performs competitively with OpenCodeReasoning-7B on coding tasks, while OpenMath-7B appears to have bigger advantage than RL-trained AceReason-Nemotron-7B on math reasoning. In all cases, AceReason-Nemotron models significantly outperform the general-purpose reasoning model Llama-Nemotron-8B/49B, which is trained via distillation. This indicates that the effectiveness of distillation versus RL still depends on model size and task domain, though RL offers the potential for significantly higher accuracy at the 14B scale and beyond.

## 4.3 Analysis

### 4.3.1 Response Length Grows alongside Performance

![](images/6dc81ff24190f641ba67485a717de41eaad4f27e25cb90c1abc79ddeaf236306.webp)

Figure 2: Model accuracy on AIME2024 and LiveCodeBench v5 during math-only RL (left subfigure) and continued code-only RL (right subfigure). We observe a significant accuracy boost during Stage 2 (with a 16K response length) of math-only RL. For code-only RL, initializing from math-RL checkpoints provides a substantially better starting point and leads to significantly higher final accuracy on LiveCodeBench.

Figure 2 (left subfigure) and Figure 3 illustrate the evolution of response length on the training set and corresponding AIME24 accuracy (AIME25 in appendix Figure 9) throughout the RL training of AceReason-Nemotron-7B model. We analyze two distinct stages in the 8K → 16K length-extension training strategy: **1) Stage 1 (8K) – Transition from imitation to RL:** During this stage, the model learns to compress its reasoning process to adapt to an 8K token limit, causing an initial drop in problem-solving capabilities compared to baseline. However, after approximately 1K–2K RL steps, the model gradually recovers its performance; **2) Stage 2 (16K) – Accelerated learning:** Upon extending the token limit to 16K, the model immediately exploits the extra reasoning tokens capacity: within 500 RL steps, its average response length increases from 4K to around 6.5K tokens. At the same time, AIME24 accuracy improves sharply from $55\%$ to $62\%$, after which both response length and accuracy plateau. Extending the maximum response length further to 24K and 32K demonstrates a similar trend.

### 4.3.2 Hard Prompts Drive the Largest Gains

<table>
<caption>Table 3: Prompt difficulty and its impact on Stage 3 (24K) training.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Data</strong></th>
<th style="text-align: center;"><table>
<caption>Table 3: Prompt difficulty and its impact on Stage 3 (24K) training.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>AIME24</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 3: Prompt difficulty and its impact on Stage 3 (24K) training.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>AIME25</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Starting Checkpoint - 7B</td>
<td style="text-align: center;">62.2</td>
<td style="text-align: center;">50.2</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Full</strong> (<span>no filtering, #<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>49</mn><annotation encoding="application/x-tex">49</annotation></semantics></math>K</span>)</td>
<td style="text-align: center;">63.3</td>
<td style="text-align: center;">51.1</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Easy</strong> (<span>#<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>10</mn><annotation encoding="application/x-tex">10</annotation></semantics></math>K</span>)</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">50.8</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Medium</strong> (<span>#<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.6</mn><annotation encoding="application/x-tex">4.6</annotation></semantics></math>K</span>)</td>
<td style="text-align: center;">65.3</td>
<td style="text-align: center;">51.9</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Hard</strong> (<span>#<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2.2</mn><annotation encoding="application/x-tex">2.2</annotation></semantics></math>K</span>)</td>
<td style="text-align: center;"><strong>65.9</strong></td>
<td style="text-align: center;"><strong>52.5</strong></td>
</tr>
</tbody>
</table>

At the 24K response length RL stage, we build {Easy, Medium, Hard}-prompt sets based on difficulty estimated by 7B model’s performance over 16 attempts. Easy prompt set includes prompts except those solved more than 14 times, Medium prompt set excludes those solved more than 10, and Hard excludes those solved more than 6. As shown in Table 3, our ablation confirms that training with Hard prompts yields a 2.6% improvement on the AIME24 benchmark compared to fullset data and outperforms using Easy and Medium prompts, although it only contains 2.2K prompts.

### 4.3.3 Starting from 8K Improves Later Performance

Although training initially at 8K max response length offers faster training per step than starting at 16K or 24K, the early decline in AIME24 accuracy raises questions about its necessity for 7B-sized models. Figure 3 presents an ablation study comparing three strategies: 8K$\to$16K$\to$24K, 16K$\to$24K, and directly at 24K. Each strategy utilizes identical full data, with accuracy measured on AIME24 alongside GPU hours consumed. The results indicate that while the 16K$\to$24K strategy initially outperforms the baseline, the 8K$\to$16K strategy quickly catches up during the 16K stage and consistently outperforms other strategies thereafter. Conversely, starting directly at 24K results in minimal performance gains and significantly longer training times, suggesting limited effectiveness during RL training for 7B model.

![](images/72675567c3cda17dc4ef5a72e3e460939ff91a3ae5c49216841475ed260d8afe.webp)

Figure 3a:

![](images/848cb8f4bd8b44b3d81ea201ba6d0f99cff0b2646c85281fa34c4f232072fb13.webp)

Figure 3b:

![](images/4276f0592bec662cbd4264e9665914983ef75b062b37562835b842dcf1d0d450.webp)

Figure 3c:

<figcaption>Figure 3: Analysis of RL training: (a) response length during math-RL training, (b) GPU hours for different length extension configurations, and (c) entropy of output logits using on-policy RL training versus off-policy training with Chip-Higher trick.</figcaption>
</figure>

<table>
<caption>Table 4: Interplay of math-only RL and code-only RL. Math-only RL significantly improves performance on LiveCodeBench v5 and v6. Extended iterations of code-only RL result in minimal or no degradation on AIME 2024 and 2025.</caption>
<tbody>
<tr>
<td style="text-align: left;"><strong>Models</strong></td>
<td style="text-align: center;"><strong>AIME</strong></td>
<td style="text-align: center;"><strong>LiveCodeBench</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><table>
<caption>Table 4: Interplay of math-only RL and code-only RL. Math-only RL significantly improves performance on LiveCodeBench v5 and v6. Extended iterations of code-only RL result in minimal or no degradation on AIME 2024 and 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>2024</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: Interplay of math-only RL and code-only RL. Math-only RL significantly improves performance on LiveCodeBench v5 and v6. Extended iterations of code-only RL result in minimal or no degradation on AIME 2024 and 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>2025</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@64</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: Interplay of math-only RL and code-only RL. Math-only RL significantly improves performance on LiveCodeBench v5 and v6. Extended iterations of code-only RL result in minimal or no degradation on AIME 2024 and 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>v5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@8</span></span></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 4: Interplay of math-only RL and code-only RL. Math-only RL significantly improves performance on LiveCodeBench v5 and v6. Extended iterations of code-only RL result in minimal or no degradation on AIME 2024 and 2025.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>v6</strong></td>
</tr>
<tr>
<td style="text-align: center;"><span><span style="color: gray">avg@8</span></span></td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-7B</td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">39.0</td>
<td style="text-align: center;">37.6</td>
<td style="text-align: center;">34.1</td>
</tr>
<tr>
<td style="text-align: left;">+ Math-only RL (8K<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mspace width="0.167em"></mspace><mo>→</mo><mspace width="0.167em"></mspace></mrow><annotation encoding="application/x-tex">\,\rightarrow\,</annotation></semantics></math>24K)</td>
<td style="text-align: center;">65.9 <span><span style="color: Green">(10.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">52.5 <span><span style="color: Green">(13.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">44.4 <span><span style="color: Green">(6.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">37.6 <span><span style="color: Green">(3.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
</tr>
<tr>
<td style="text-align: left;">+ + Code-only RL (24K<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mspace width="0.167em"></mspace><mo>→</mo><mspace width="0.167em"></mspace></mrow><annotation encoding="application/x-tex">\,\rightarrow\,</annotation></semantics></math>32K)</td>
<td style="text-align: center;">66.9 <span><span style="color: Green">(1.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">51.7 <span><span style="color: red">(0.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">51.8 <span><span style="color: Green">(7.4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">44.1 <span><span style="color: Green">(6.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-R1-Distill-Qwen-14B</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">50.2</td>
<td style="text-align: center;">53.1</td>
<td style="text-align: center;">47.9</td>
</tr>
<tr>
<td style="text-align: left;">+ Math-only RL (8K<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mspace width="0.167em"></mspace><mo>→</mo><mspace width="0.167em"></mspace></mrow><annotation encoding="application/x-tex">\,\rightarrow\,</annotation></semantics></math>24K)</td>
<td style="text-align: center;">76.6 <span><span style="color: Green">(6.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">63.4 <span><span style="color: Green">(13.2<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">58.6 <span><span style="color: Green">(5.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">50.9 <span><span style="color: Green">(3.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
</tr>
<tr>
<td style="text-align: left;">+ + Code-only RL (24K<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mspace width="0.167em"></mspace><mo>→</mo><mspace width="0.167em"></mspace></mrow><annotation encoding="application/x-tex">\,\rightarrow\,</annotation></semantics></math>32K)</td>
<td style="text-align: center;">75.7 <span><span style="color: red">(0.9<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">63.9 <span><span style="color: Green">(0.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">61.1 <span><span style="color: Green">(2.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
<td style="text-align: center;">54.9 <span><span style="color: Green">(4.0<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>)</span></span></td>
</tr>
</tbody>
</table>

### 4.3.4 Interplay of Math-only RL and Code-only RL

In Figure 2 (right subfigure), we observe that initializing code RL training from math-RL checkpoints offers a substantially better starting point and results in significantly higher final accuracy on LiveCodeBench.

We investigate the effects of sequential Math RL and Code RL training stages on developing strong reasoning model in both math and code reasoning domains. Starting from DeepSeek-R1-Distill-Qwen-7B/14B as our initial models, we first apply Math-RL and then Code-RL, evaluating performance on standard Math (AIME 24/25) and Code (LiveCodebench v5/v6) benchmarks. Surprisingly, as shown in Table 4, initial Math-RL training not only significantly improves accuracy on math benchmarks, but also improves model performance on coding benchmarks. Subsequent Code-RL training further boosts coding benchmark scores, with negligible degradation on math benchmark performance. This indicates that our proposed sequential training strategy is effective in developing models with strong reasoning abilities across both math and coding domains.

### 4.3.5 Topic-wise Accuracy Analysis on LiveCodeBench v5

![](images/1cb3480bbda9ff54baf7f12fd57d5c6a02161078da1a4c25fec3f70463dab7bf.webp)

<figcaption>Figure 4: Both math-only and code-only RL enhance the performance of AceReason-Nemotron-7B and 14B across all coding problem topics. As expected, math-only RL provides greater gains on math-related coding tasks. </figcaption>
</figure>

Given the observation that both Math-RL and Code-RL enhance code generation ability on coding benchmarks, we are interested to see in detail how these two RL stages improve accuracy on topic-specific coding problems. Specifically, this ablation aims to identify which problem topics benefit the most from Math-RL and the subsequent Code-RL. Motivated by this, we conducted ablation studies on LiveCodeBench v5 dataset, which consists of coding problems from AtCoder and LeetCode platforms. While LeetCode problems come with human-annotated topic tags (e.g., Greedy, Math, DFS), there is no tag on Atcoder problems. To address this, we first extract a set of problem tags from LeetCode. Then, for each AtCoder problem, we query the o4-mini-high model to infer candidate tags given the problem statement and the set of topics. Furthermore, we group all LiveCodeBench v5 problems by their assigned topics and evaluate model performance (avg@8 accuracy) for each topic group.

We compare the performance of our initial SFT models, DeepSeek-R1-Distill-Qwen-7B/14B, against corresponding AceReason-Nemotron-7B/14B after applying Math-RL stage only and final models that incorporate both Math-RL and Code-RL. As shown in Figure 4, we plot the accuracy for each topic before and after Math-RL and Code-RL. The figure shows that applying math-only RL enhances model performance across all coding problem topics, with especially strong gains in algorithmic and math-related areas such as Math, Counting, and Combinatorics—domains that rely heavily on mathematical concepts and general reasoning abilities. Furthermore, for topics like Simulation, String, and Graph, which rely more heavily on coding implementation and data structure skills, Code-RL leads to significant further improvement.

### 4.3.6 False Positive and False Negative Rewards in Code RL Training

To highlight the importance of eliminating *false positive* reward (incorrect code passing all tests within time constraints) and *false negative* reward (incorrect test cases that fail correct code) in RL Training, we conduct two ablation experiments, showing that both types of errors can be harmful to RL training, resulting in early convergence on sub-optimal policies, or even complete training collapse.

![](images/25d41341b3755edf55bf97f7a67206639c0693d1dc422a02aa5fc91ada2f7b68.webp)

Figure 5: The impact of false positive and false negative rewards in Code RL Training

To simulate the impact of false negative rewards, we introduce a subset of problems into the training data where either the correctness of test cases could not be verified, or the official "golden" solution failed to pass all provided tests. From Figure 5 we can see that, the RL model tends to converge to a sub-optimal point, with no further improvement on the evaluation set. We hypothesize that such false negative reward causes the model to discard correct algorithms for certain training problems. Consequently, when encountering testing problems that share similar underlying concepts and require these discarded algorithms, the model remains unable to identify the correct solution, thereby degrading its performance.

To simulate RL training with false positive rewards, we blend problems with weak test cases that allow incorrect solutions to pass into our training set. As a notable example, we examined DeepCoder’s RL training set. Despite their claims of providing strong test case selection criteria, we find that their tests still cannot cover all tricky edge cases - there exists incorrect solutions that can pass all their selected test cases but will subsequently fail on official test cases. After incorporating unfiltered Code-RL training data from these sources into our problem set, we observed a sudden drop on testing set accuracy midway through the training process, as shown in Figure 5. We suspect that this performance degradation occurs because the model learns to solve some training problems without considering all corner cases or by generating brute-force solutions with incorrect time complexity. This wrongly learned policy is then penalized while evaluating against strong test cases in the testing set.

![](images/69559f78682829da1fb8bd2ae97b0658ebd58f55966cb749c663a32f3837f817.webp)

Figure 6: The Pass@K of RL (AceReason-Nemotron) and SFT models (DeepSeek-R1-Distilled) on AIME 2024/2025 and LiveCodeBench v5/v6.

![](images/2379da3cb63fc39bd394248da0dedf0c53258140761bbba060b69c150ae0569f.webp)

Figure 7: Problem-level solving rates comparison between distilled model and after RL training. Accuracy for each problem is calculated on average of 64 attempts.

### 4.3.7 Does RL Improve pass@k or pass@1 over the SFT Model?

Recent studies \[34, 42\] suggest that RL primarily improves pass@1 accuray over SFT model (e.g., DeepSeek-R1-Distilled) without significantly impacting pass@$k$. However, Figure 6 demonstrates that RL consistently improves pass@$k$ score (from $k=8$ to $k=64$) for both 7B and 14B models on LiveCodeBench v5 and v6, with an improved pass@k scores maintaining a $10\%$ margin from pass@$8$ to pass@$64$. On AIME24/25, we found the 7B and 14B model also show better pass@k compared to the SFT model across all $k$. For both AIME and LiveCodeBench, we generated 128 responses for each question and randomly sampled $k$ to calculate the pass@$k$ result with an average of 100 runs to reduce variance.

To further validate our conclusion, we extend pass$@$k evaluation from k= 64 to 1024 on LiveCodeBench v6, where correct answers are difficult to “guess” through limited sampling. For each question, we generated 1,024 responses to compute pass$@$1024. For smaller values of k (k \< 1024), we randomly sampled k responses from the 1,024 and calculated pass$@$k by averaging over 100 runs. In Figure 8, we observe that our AceReason-Nemotron-7B consistently outperforms the SFT model (DeepSeek-R1-Distill-Qwen-7B) by approximately 10% across all pass@$k$ values ($k$ = 1, 2, 4, ..., 1024).

![](images/c21b14d072715153047091ac7030f6e32efdaefbdc858346599e19f58b15b9f9.webp)

Figure 8: The Pass@K (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>k</mi><annotation encoding="application/x-tex">k</annotation></semantics></math> = 1, 2, 4, ..., 1024) of RL (AceReason-Nemotron) and SFT models (DeepSeek-R1-Distilled) on LiveCodeBench v6, which features a large answer space and high-quality test cases that are difficult to ‘guess’ even with a large number of samples.

### 4.3.8 Where does RL Improve over the SFT Model?

Figure 7 compares the problem-level accuracies of the initial 7B SFT model with AceReason-Nemotron-7B after RL on LiveCodeBench v5/v6 and AIME 2024/2025. Results for the 14B model are shown in Appendix Figure 11. On LiveCodeBench, we observe RL unlocks a long tail of hard coding problems that the distilled model fails to solve in 64 attempts, adding $30$ and $23$ additional solvable problems to LiveCodeBench v5 and v6. It also significantly improves on challenging problems where the SFT model has lower than $20\%$ accuracy. On the AIME, for the most challenging problems with zero solve rate, RL enables the model to solve 3 more problems on AIME24. In conclusion, we find RL not only improves the accuracy on problems with high solve-rate but also extends the boundary to solve hard problems that the SFT model was initially unable to solve.

# 5 Conclusion

We demonstrate that large-scale reinforcement learning (RL) can substantially enhance the reasoning capabilities of strong, small- and mid-sized SFT models. We propose performing RL on math-only prompts first, followed by code-only prompts. Notably, math-only RL significantly boosts performance not only on math benchmarks but also on code reasoning tasks. Crucially, subsequent code-only RL further improves code benchmark performance with minimal to no degradation in math results. To support this process, we develop a robust data curation pipeline that collects challenging prompts with high-quality, verifiable answers and test cases, enabling verification-based RL across both domains. We derive several key empirical insights from RL training. In particular, we find that RL not only elicits the foundational reasoning capabilities acquired during pretraining and supervised fine-tuning, but also pushes the limits of the model’s reasoning ability, enabling it to solve previously unsolvable problems.

# 6 Acknowledgement

We would like to extend our gratitude to the NVIDIA Nemo team for the valuable discussion and collaboration on building reasoning models. We especially wish to thank Boris Ginsburg, Oleksii Kuchaiev, Igor Gitman, Wei Du, Somshubra Majumdar, Siddhartha Jain, Jiaqi Zeng, Yi Dong, Alexander Bukharin, Olivier Delalleau, Tugrul Konuk, Vahid Noroozi, and Jonathan Cohen.

44

urlstyle

Wasi Uddin Ahmad, Sean Narenthiran, Somshubra Majumdar, Aleksander Ficek, Siddhartha Jain, Jocelyn Huang, Vahid Noroozi, and Boris Ginsburg. Opencodereasoning: Advancing data distillation for competitive coding. *arXiv preprint arXiv:2504.01943*, 2025.

Alisson Azzolini, Hannah Brandon, Prithvijit Chattopadhyay, Huayu Chen, Jinju Chu, Yin Cui, Jenna Diamond, Yifan Ding, Francesco Ferroni, Rama Govindaraju, et al. Cosmos-reason1: From physical common sense to embodied reasoning. *arXiv preprint arXiv:2503.15558*, 2025.

Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions, February 2025. URL <https://matharena.ai/>.

Akhiad Bercovich, Itay Levy, Izik Golan, Mohammad Dabbah, Ran El-Yaniv, Omri Puny, Ido Galil, Zach Moshe, Tomer Ronen, Najeeb Nabwani, et al. . *arXiv preprint arXiv:2505.00949*, 2025.

Huayu Chen, Kaiwen Zheng, Qinsheng Zhang, Ganqu Cui, Yin Cui, Haotian Ye, Tsung-Yi Lin, Ming-Yu Liu, Jun Zhu, and Haoxiang Wang. Bridging supervised learning and reinforcement learning in math reasoning. *arXiv preprint*, 2025.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. *arXiv preprint arXiv:2107.03374*, 2021.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

Bofei Gao, Feifan Song, Zhe Yang, Zefan Cai, Yibo Miao, Qingxiu Dong, Lei Li, Chenghao Ma, Liang Chen, Runxin Xu, et al. Omni-math: A universal olympiad level mathematic benchmark for large language models. *arXiv preprint arXiv:2410.07985*, 2024.

Aaron Grattafiori, Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Alex Vaughan, et al. The llama 3 herd of models. *arXiv preprint arXiv:2407.21783*, 2024.

Daya Guo, Qihao Zhu, Dejian Yang, Zhenda Xie, Kai Dong, Wentao Zhang, Guanting Chen, Xiao Bi, Yu Wu, YK Li, et al. Deepseek-coder: When the large language model meets programming–the rise of code intelligence. *arXiv preprint arXiv:2401.14196*, 2024.

Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. . *arXiv preprint arXiv:2501.12948*, 2025.

Jujie He, Jiacai Liu, Chris Yuhao Liu, Rui Yan, Chaojie Wang, Peng Cheng, Xiaoyu Zhang, Fuxiang Zhang, Jiacheng Xu, Wei Shen, Siyuan Li, Liang Zeng, Tianwen Wei, Cheng Cheng, Bo An, Yang Liu, and Yahui Zhou. Skywork open reasoner series, 2025. Notion Blog.

Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. *NeurIPS*, 2021.

HuggingFace. Open r1: A fully open reproduction of deepseek-r1, January 2025. URL <https://github.com/huggingface/open-r1>.

Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. *arXiv preprint arXiv:2403.07974*, 2024.

Diederik P Kingma. Adam: A method for stochastic optimization. *arXiv preprint arXiv:1412.6980*, 2014.

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, 2023.

Jia Li, Edward Beeching, Lewis Tunstall, Ben Lipkin, Roman Soletskyi, Shengyi Costa Huang, Kashif Rasul, Longhui Yu, Albert Jiang, Ziju Shen, Zihan Qin, Bin Dong, Li Zhou, Yann Fleureau, Guillaume Lample, and Stanislas Polu. Numinamath. <a href="[https://huggingface.co/AI-MO/NuminaMath-CoT](https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf)" class="uri">[https://huggingface.co/AI-MO/NuminaMath-CoT](https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf)</a>, 2024.

Hunter Lightman, Vineet Kosaraju, Yuri Burda, Harrison Edwards, Bowen Baker, Teddy Lee, Jan Leike, John Schulman, Ilya Sutskever, and Karl Cobbe. Let’s verify step by step. In *The Twelfth International Conference on Learning Representations*, 2023.

Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. . *arXiv preprint arXiv:2412.19437*, 2024.

Chris Yuhao Liu, Liang Zeng, Jiacai Liu, Rui Yan, Jujie He, Chaojie Wang, Shuicheng Yan, Yang Liu, and Yahui Zhou. Skywork-reward: Bag of tricks for reward modeling in llms. *arXiv preprint arXiv:2410.18451*, 2024.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang. Is your code generated by chatGPT really correct? rigorous evaluation of large language models for code generation. In *Thirty-seventh Conference on Neural Information Processing Systems*, 2023. URL <https://openreview.net/forum?id=1qvx610Cu7>.

Jiawei Liu, Songrun Xie, Junhao Wang, Yuxiang Wei, Yifeng Ding, and Lingming Zhang. Evaluating language models for efficient code generation. In *First Conference on Language Modeling*, 2024. URL <https://openreview.net/forum?id=IBCBMeAhmC>.

Zihan Liu, Yang Chen, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. . *arXiv preprint arXiv:2412.15084*, 2024.

Michael Luo, Sijun Tan, Roy Huang, Xiaoxiang Shi, Rachel Xin, Colin Cai, Ameen Patel, Alpay Ariyak, Qingyang Wu, Ce Zhang, Li Erran Li, Raluca Ada Popa, and Ion Stoica. Deepcoder: A fully open-source 14b coder at o3-mini level, 2025. Notion Blog.

Michael Luo, Sijun Tan, Justin Wong, Xiaoxiang Shi, William Y. Tang, Manan Roongta, Colin Cai, Jeffrey Luo, Li Erran Li, Raluca Ada Popa, and Ion Stoica. , 2025. Notion Blog.

Yingqian Min, Zhipeng Chen, Jinhao Jiang, Jie Chen, Jia Deng, Yiwen Hu, Yiru Tang, Jiapeng Wang, Xiaoxue Cheng, Huatong Song, Wayne Xin Zhao, Zheng Liu, Zhongyuan Wang, and Ji-Rong Wen. Imitate, explore, and self-improve: A reproduction report on slow-thinking reasoning systems. *arXiv preprint arXiv:2412.09413*, 2024.

Ivan Moshkov, Darragh Hanley, Ivan Sorokin, Shubham Toshniwal, Christof Henkel, Benedikt Schifferer, Wei Du, and Igor Gitman. Aimo-2 winning solution: Building state-of-the-art mathematical reasoning models with openmathreasoning dataset. *arXiv preprint arXiv:2504.16891*, 2025.

OpenAI. , 2024.

Team Qwen. Qwen3, April 2025. URL <https://qwenlm.github.io/blog/qwen3/>.

Team Qwen. Qwq-32b: Embracing the power of reinforcement learning, March 2025. URL <https://qwenlm.github.io/blog/qwq-32b/>.

Ant Research RL Lab. Areal: Ant reasoning rl. <https://github.com/inclusionAI/AReaL>, 2025.

John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*, 2017.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. . *arXiv preprint arXiv:2402.03300*, 2024.

Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient rlhf framework. *arXiv preprint arXiv: 2409.19256*, 2024.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. *Advances in neural information processing systems*, 35: 24824–24837, 2022.

Liang Wen, Yunke Cai, Fenrui Xiao, Xin He, Qi An, Zhenyu Duan, Yimin Du, Junchen Liu, Lifu Tang, Xiaowei Lv, et al. . *arXiv preprint arXiv:2503.10460*, 2025.

Ronald J Williams. Simple statistical gradient-following algorithms for connectionist reinforcement learning. *Machine learning*, 8: 229–256, 1992.

An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Haoran Wei, et al. Qwen2.5 technical report. *arXiv preprint arXiv:2412.15115*, 2024.

An Yang, Beichen Zhang, Binyuan Hui, Bofei Gao, Bowen Yu, Chengpeng Li, Dayiheng Liu, Jianhong Tu, Jingren Zhou, Junyang Lin, et al. . *arXiv preprint arXiv:2409.12122*, 2024.

Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, et al. . *arXiv preprint arXiv:2503.14476*, 2025.

Yang Yue, Zhiqi Chen, Rui Lu, Andrew Zhao, Zhaokai Wang, Shiji Song, and Gao Huang. Does reinforcement learning really incentivize reasoning capacity in llms beyond the base model? *arXiv preprint arXiv:2504.13837*, 2025.

Huaye Zeng, Dongfu Jiang, Haozhe Wang, Ping Nie, Xiaotong Chen, and Wenhu Chen. Acecoder: Acing coder rl via automated test-case synthesis. *arXiv preprint arXiv:2502.01718*, 2025.

Zihan Zheng, Zerui Cheng, Zeyu Shen, Shang Zhou, Kaiyuan Liu, Stanley Wei, Hansen He, Dongruixuan Li, Hangyi Hao, Jianzhu Yao, Peiyao Sheng, Zixuan Wang, Wenhao Chai, Peter Henderson, Aleksandra Korolova, Pramod Viswanath, Saining Xie, and Jingbo Shang. Livecodebench pro: How olympiad medalists view llms in competitive programming?, 2025. URL <https://livecodebenchpro.com/>. Available at LiveCodeBench Pro website.

# A Appendix

## A.1 Instruction for evaluation

## Math

    Please reason step by step, and put your final answer within \\boxed{{}}.

## No Starter Code (Python)

    Write Python code to solve the problem. Please place the solution code in 
    the following format:
    ```python
    # Your solution code here
    ```

## Has Starter Code

    Solve the problem starting with the provided function header.

    Function header:
    ``` 
    <starter_code>
    ```
    Please place the solution code in the following format:
    ```python
    # Your solution code here
    ```

## A.2 Example of AceReason-Nemotron-14B response to simple query

    (*@\textbf{User: hi}@*)
    (*@\textbf{Model: }@*)
    (*@\textbf{<think>}@*)
    Alright, the user wrote "hi" in the middle of the message. 

    Probably just saying hello.

    I should respond in a friendly and welcoming way.

    Maybe ask how I can assist them today.

    Keep it open-ended to encourage them to share what they need help with.
    (*@\textbf{</think>}@*)
    (*@\textbf{Hello! How can I assist you today?}@*)

    (*@\textbf{User:}@*) How many strawberries do I need to collect 9 r's?
    (*@\textbf{Model:}@*)
    (*@\textbf{<think>}@*)
    First, I need to understand what the user is asking. They want to know how many strawberries are needed to collect 9 r's.

    I interpret r's as the letter 'r'. Each strawberry is associated with a certain number of 'r's.

    Looking at the word strawberry, I count the number of 'r's it contains. There are three 'r's in strawberry.

    If one strawberry provides three 'r's, then to get a total of nine 'r's, I divide the total needed by the number each strawberry provides.

    So, nine divided by three equals three.

    Therefore, the user needs to collect three strawberries to have nine 'r's.
    (*@\textbf{</think>}@*)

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

## A.3 Additional Math-RL Analysis

In Figure 9, we show the accuracy on AIME2025 during math RL training. We found the stage 2 (16K) training leads to a large performance improvement within 300 steps. In Figure 10, we plot boxplots of AIME2024 and AIME2025 accuracy for the 7B and 14B AceReason model comparing to DeepSeek-R1-Distill-Qwen. We can observe the accuracy of AceReason over 64 generations at 25% and 75% percentile and median, significantly improve over the distilled SFT model. Finally, in Figure 11, we inspect the problem-level solve rate for AceReason-Nemotron-14B on AIME2024 and AIME2025. On AIME24 and AIME25, the AceReason model solves one additional problem. We also observe large gains on problems with higher initial accuracy, showing the benefits of RL training.

![](images/856f24f660c6a15ebcd405c01f65ce1f5f1111c0b915ffc109a6fe08d0e9934c.webp)

<figcaption>Figure 9: Model accuracy on AIME2025 during math-only RL training.</figcaption>
</figure>

![](images/222ce2f3ae844806bc03f5b9abea0c309577659dd665eace83bd3a2bb9030112.webp)

Figure 10a: 7B

![](images/c6755601298885945ec39da32bc56d0d2640b155ffde7c414a6f7e728c1f0b76.webp)

Figure 10b: 14B

<figcaption>Figure 10: Boxplot of AceReason vs Deepseek-R1-Distill on AIME24/25 over 64 generations.</figcaption>
</figure>

![](images/a81cb0fdb36629c942142079cac9259408b49942962e7f3e6ec6d3ce6acaf1a2.webp)

<figcaption>Figure 11: Comparison of problem-solving rates after RL training.</figcaption>
</figure>

## A.4 Code-RL Dataset Curation Details

We collect our Code-RL training data from various modern competitive programming platforms, such as AtCoder, LeetCode, Aizu, etc., with public strong test cases, while most open-sourced coding datasets (e.g., TACO, APPs) suffer from noisy problem statements, self-contamination, and weak LLM synthetic test cases that are unreliable for RL training. To ensure data quality, we performed very strict filtering rules, by filtering out 1) Multi-solution or interactive problems that requires special judge or other external tools; 2) Problems where images within the statement obscure a clear understanding; 3) Problems containing incorrect test cases or those lacking golden solutions; 4) Problems with weak test cases that allow incorrect solutions to pass all tests. Furthermore, to prevent self-contamination within our collected problem set, we conduct strict problem statement and source URL matching. To avoid any potential contamination of our test set, we exclude all problems released after $20240801$, and apply $n$-gram matching (with $n=14$) to our testing set problem statement.

To prepare for subsequent curriculum training for Code-RL, we estimate the relative difficulty of the collected problems. We deploy the local DeepSeek-R1-671B model, allow it to generate $8$ attempts on each problem, and assign a corresponding difficulty score ranging from $0$ to $8$. Problems that the DeepSeek-R1-671B model failed to solve in all $8$ attempts are excluded from the training set. Following this aggressive filtering process, 8520 problems remain, forming our final Code-RL training set.

[^1]: Equal contribution.

[^2]: Leads the effort.

[^3]: Correspondence to: Yang Chen\<yachen@nvidia.com\>, Zhuolin Yang\<zhuoliny@nvidia.com\>, Wei Ping\<wping@nvidia.com\>.
