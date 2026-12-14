---
id: nvidia:nemotron-3-competitive-coding
title: Post-Training Language Models for Gold-Medal Performance in Coding Competitions
source_url: https://arxiv.org/abs/2609.02849v2
source_sha256: 928e37df7f1dec171eb73aa42a15a22c5fda8928bb0c2dabefa7f1ac07a199e3
arxiv_id: 2609.02849
arxiv_version: v2
arxiv_eprint_sha256: 4bd56d83a83baabea238a169fd4b3d6078ce93a1c3b8010ef68687a91fba7e7d
arxiv_main_tex: main.tex
---
# Post-Training Language Models for Gold-Medal Performance in Coding Competitions

Aleksander Ficek<span class="footnote-mark" data-note-num="1"></span>, Sean Narenthiran<span class="footnote-mark" data-note-num="1"></span>, Mehrzad Samadi, Somshubra Majumdar, Boris Ginsburg

# 1 Introduction

Competitive programming has emerged as a challenging domain for evaluating the reasoning capabilities of large language models (LLMs). Unlike conventional coding benchmarks, competitive programming requires models to synthesize novel algorithms, reason over complex constraints, and produce implementations that pass hidden tests under time and memory limits. Performance on competitive programming has become a strong indicator of a model’s reasoning and coding ability \[17, 15, 33\]. Recent years have seen progress on these tasks, with proprietary and open-weight models achieving gold-medal performance in competitions such as the International Olympiad in Informatics (IOI) and the International Collegiate Programming Contest (ICPC) \[24, 4, 28, 31\]. Despite this progress, the contributions of components required to reach gold-medal performance remain difficult to isolate. Existing systems are often closed, rely on specialized models, or combine changes in training data, post-training, model scale, and inference-time compute.

We present a competitive-programming pipeline combining large-scale problem curation, synthetic data generation, supervised fine-tuning (SFT), reinforcement learning (RL), and iterative test-time refinement. We curate 22,000 problems and use DeepSeek-V4-Flash \[5\] to generate 1.2 million reasoning traces for our compact model and 477,642 traces for our larger model, excluding and deduplicating all evaluation problems from training. Starting from Nemotron-3-Nano-30B-A3B \[22\], we apply SFT and RL to produce **Nemotron-3-Nano-CC**, a 30B-parameter mixture-of-experts model with 3B active parameters. Starting from Nemotron-3-Ultra-550B-A55B \[23\], we apply SFT without code-specific RL to produce **Nemotron-3-Ultra-CC**, a 550B-parameter model with 55B active parameters. Both models use GenCorrect, our iterative inference strategy that refines diverse solutions using feedback from previous submissions. Figure 1 summarizes the progression of Nemotron-3-Nano-CC on IOI 2025. Its Score@1 increases from 130 to 280 after SFT and 291 after RL, while five GenCorrect rounds raise its score to 468, exceeding the gold threshold of 438.3 under the official 50-submission limit \[12\]. Our general Nemotron-3-Ultra-CC reaches 304 without code-specific RL and 502.0 after five rounds of GenCorrect.

After completing these general-pipeline experiments, we apply their insights to develop a competition-specific model and inference pipeline for IOI 2026. We use IOI 2025 as a development benchmark to select the training and inference adaptations used by this system. We then evaluate the resulting system live on the IOI 2026 problem set under competition time and submission, before the problems are publicly released.[^1] Under matched competition time, internet-access, and submission constraints, Competition Ultra-CC scores 535.4/600, exceeding the gold threshold of 361.12 and the top official contestant score of 498.27, as shown in Figure 1 \[13\]. We plan to release our competition Nemotron-3-Ultra-CC checkpoint together with runnable inference and evaluation recipes in NeMo-Skills.[^2] To summarize, our main contributions are:

- We develop an end-to-end specialization pipeline for competitive programming, including large-scale problem curation, synthetic reasoning data, long-context supervised fine-tuning, and reinforcement learning with executable rewards.

- We introduce GenCorrect, a closed-loop test-time compute strategy that iteratively generates diverse solutions, incorporates evaluator feedback, and refines subsequent generations under a constrained submission budget.

- We provide a comprehensive empirical analysis of how synthetic data, SFT, RL, model scale, and test-time compute contribute to competitive-programming performance.

- We apply our pipeline to develop a competition-specific system evaluated live during IOI 2026. Under the same time limits, submission platform, and internet restrictions as human contestants, it scored 535.4/600, surpassing the highest-scoring human contestant. To our knowledge, this is the first time an AI system has done so on any IOI problem set.

![](images/92ed229181767e1a0cf50e7cb57cab39b7da0edbc55ec7666fbd2806547d4c1b.webp)

Figure 1a: General Nano-CC on IOI 2025: SFT and RL improve Score@1, while GenCorrect achieves gold-medal performance with 50 submissions.

![](images/265b7778220f568bdd1603bce3a7057b9d9503b0a60dd4afb557cd54eb506cd6.webp)

Figure 1b: Competition Ultra-CC surpasses highest human score.

Figure 1: Performance of our pipeline and models on IOI 2025 and IOI 2026.

# 2 Competition Settings

## 2.1 International Olympiad in Informatics.

IOI is an individual programming competition conducted over two contest days \[14\]. At IOI 2025, contestants were presented with six problems, each worth up to 100 points and divided into subtasks covering different input constraints. A submission received credit for each subtask whose test cases it passed, allowing partially correct or less efficient algorithms to earn partial scores. Contestants could submit at most 50 solutions per problem, and the six problem scores were summed to produce a maximum score of 600 \[12, 24\]. Medal thresholds were determined from the final score distribution, with approximately the top 1/12 of contestants receiving gold, the next 1/6 receiving silver, and the next 1/4 receiving bronze \[14\].

## 2.2 International Collegiate Programming Contest.

At the ICPC 2025 World Finals, teams of three contestants competed for five hours using a single shared computer. The contest contained 12 algorithmic problems evaluated using binary scoring: a problem was solved only when a submission passed all hidden test cases. Teams were ranked primarily by the number of problems solved, with ties broken by total penalty time. For each solved problem, penalty time consisted of the elapsed contest time before acceptance plus 20 minutes for each preceding incorrect submission \[11\]. The top four teams received gold medals, teams placing 5th–8th received silver medals, and teams placing 9th–12th received bronze medals \[10\].

![](images/0951bf73d1799fb9d3048fadb8974ff41a83e4b9527f082a14a655c35f60a148.webp)

Figure 2: Our competitive-programming pipeline. Nemotron-3-Nano-CC undergoes supervised fine-tuning and reinforcement learning, while Nemotron-3-Ultra-CC uses supervised fine-tuning only. Both models use GenCorrect at inference time.

# 3 Method

Our pipeline, summarized in Figure 2, combines supervised fine-tuning (SFT), reinforcement learning (RL), and iterative test-time compute. Modifications used for our live IOI 2026 benchmark run are described in Section 5.

## 3.1 Data Curation

We curate 22,000 problems from 16 regional and international competition families spanning the last two decades, together with problems from online programming platforms. An automated pipeline packages each problem into an executable evaluation environment containing its statement, constraints, test cases, auxiliary files, and reference solutions. We retain only environments that produce consistent verdicts across reference and generated solutions. We exclude all IOI 2025, ICPC 2025, and LiveCodeBench Pro problems from the SFT and RL data and deduplicate the training corpus against these evaluations. IOI 2026 is a strictly prospective evaluation because our system was run before the problems were publicly released. Appendix A provides the complete construction and filtering procedure.

## 3.2 Supervised Fine-Tuning

We use DeepSeek-V4-Flash to generate 1.2 million reasoning traces for Nemotron-3-Nano-30B-A3B and 477,642 traces for NVIDIA-Nemotron-3-Ultra-550B-A55B \[5, 22, 23\]. As shown in Figure 3, we allocate more generations to difficult problems and include self-improvement traces in which the teacher refines a previously generated solution. These traces expose the models to the iterative refinement behavior used by GenCorrect. We fine-tune Nano for three epochs and Ultra for one epoch, using a global batch size of 64 and sequence packing up to 262K tokens. Ultra is initialized from its RLVR-teacher checkpoint \[23\]. Complete optimization, parallelism, and compute settings are provided in Appendix B.

![](images/509db1af15913fceaf861137f6afbbf9c03dfa666b38f77450fae345f0f2d383.webp)

Figure 3: Composition of the curated competitive-programming corpus (left) and SFT traces (right).

## 3.3 Reinforcement Learning

We apply RL only to Nemotron-3-Nano-30B-A3B. After filtering for reliable and sufficiently fast executable environments, the RL corpus contains 3,219 problems, split into 2,847 training and 372 validation problems. We split at the parent-problem level to prevent subtasks from the same problem appearing in both sets. We train using NeMo RL \[20\] with Group Relative Policy Optimization (GRPO) \[29\]. Each step samples 16 rollouts for each of 64 prompts at temperature 1.0, yielding 1,024 rollouts. Generated C++17 solutions are compiled and executed, receiving a terminal reward of 1 for full credit and 0 otherwise. We optimize a token-level clipped policy-gradient objective with no reference-policy KL penalty \[32\] and select the final checkpoint using held-out validation performance. Further details are provided in Appendix B.

## 3.4 Test-Time Compute

We introduce GenCorrect, an iterative test-time compute strategy applied for up to five rounds (Figure 4). GenCorrect combines large-scale sampling and behavior-based clustering for competitive programming \[17, 16\], iterative self-critique and test-based refinement \[2, 27\], and execution-grounded test-time selection \[28, 18\]. Each round consists of:

- **Generation.** We generate up to 200 candidate solutions in parallel and compile them locally. The first round uses only the problem statement; subsequent rounds additionally use solutions and evaluator feedback from earlier rounds.

- **Diversity selection.** After filtering invalid outputs, we initialize a center set $C$ using a score-blind local heuristic $Q(c)$ and iteratively select the candidate farthest from the existing centers: $$\begin{equation}

          c_{\mathrm{next}}
          \in
          \arg\max_{c \notin C}
          \min_{z \in C}
          \left[1-\operatorname{sim}(c,z)\right].
  \end{equation}$$ Here, $\operatorname{sim}(c,z)$ denotes the candidate similarity score. We select up to $K=10$ centers, assign every candidate to its most similar center, and choose the candidate with the highest $Q(c)$ as the representative of each cluster.

- **Execution.** We submit the 10 representatives to the evaluator. For IOI, feedback consists of subtask scores. All filtering and selection for the current round occur before these scores are observed.

- **Refinement.** We accumulate the best score observed for each subtask: $$\begin{equation}

      \begin{aligned}
          A_r(t)
          &=
          \max\left(
              A_{r-1}(t),
              \max_{c\in S_r}s_t(c)
          \right),\\
          A_0(t)&=0,
      \end{aligned}
  \end{equation}$$ where $S_r$ denotes the solutions submitted in round $r$. The next round is conditioned on the accumulated per-subtask score vector ($A_r$) and three complementary references selected to preserve solved subtasks, target remaining gaps, and maintain diversity.

For IOI, we perform five rounds of 10 submissions, matching the official limit of 50 submissions per problem. Previous works divide problems into subtasks while our approach provides all subtasks to the model and lets it decide which to work on, leading to substantially fewer necessary generations per problem \[24, 28, 31\]. For ICPC, where feedback is binary, we continue until the problem is solved or performance plateaus. Complete filtering, ranking, tie-breaking, and carry-forward rules along with the necessary prompts are provided in Appendix C.

![](images/bd4ea888efc6cf612d794eefd23396927dca28a752830c761b9863e50619ac0a.webp)

Figure 4: GenCorrect iteratively generates candidate solutions, selects a diverse subset for evaluation, and uses evaluator feedback to guide the next round.

# 4 Experiments

## 4.1 Evaluation Setup

We evaluate on IOI 2025, ICPC 2025, and LiveCodeBench Pro (LCB Pro) \[12, 10, 33\], ensuring that all evaluation problems are excluded and deduplicated from our SFT and RL data. For IOI, Score@$k$ is computed by grouping generated solutions into independent runs. Within each run, we retain the highest score achieved on each subtask, sum across all subtasks and problems, and then average the resulting totals across runs. We report Score@1 for single-sample performance and Score@200 for parallel sampling. For ICPC and LCB Pro, Pass@1 is the fraction of problems solved by one sampled solution. IOI results are reported either as raw scores out of 600 or as normalized percentages, as indicated; ICPC Pass@1 is the percentage of the 12 problems solved. Final IOI and ICPC results are averaged over 1,000 runs, intermediate checkpoints over 50 runs, Score@200 over five runs, and LCB Pro over eight runs. Checkpoints are selected exclusively using the held-out validation set. We compare against gpt-oss-120b \[25\], Qwen3.6-35B-A3B \[26\], Nemotron-Cascade 2 \[31\], the base Nemotron-3 Nano and Ultra models \[22, 23\], DeepSeek-V4-Flash and DeepSeek-V4-Pro \[5\] (Max thinking), and GLM-5.2 \[6\]. All reported competition results are obtained using our evaluation harness rather than copied from the corresponding model reports.

## 4.2 Main Results

Figure 5 and Table 1 summarize the main results while Figure 1 shows our Nano-CC progression with each pipeline stage. On IOI 2025, Nemotron-3-Nano-CC improves over its base model from 130 (21.7%) to 291 (48.5%) at Score@1 and from 272 to 461 at Score@200. Despite having only 3B active parameters, Nano-CC exceeds the base Nemotron-3-Ultra model at both sampling budgets. At Score@1, it outperforms all evaluated baselines except DeepSeek-V4-Flash, DeepSeek-V4-Pro, and GLM-5.2. The gains transfer beyond IOI: Nano-CC reaches 51.0% Pass@1 on ICPC 2025 and 71.6% on LCB Pro, compared with 16.9% and 17.6% for the base model. On LCB Pro, Nemotron-3-Nano-CC also exceeds gpt-oss-120b, Qwen3.6-35B-A3B, Nemotron-Cascade-2-30B-A3B, and DeepSeek-V4-Flash.

Nemotron-3-Ultra-CC, trained with SFT but without the CC RL stage, improves over the Ultra base model from 45.5% to 50.7% on IOI, 54.0% to 57.4% on ICPC, and 72.6% to 74.5% on LCB Pro. It exceeds Nano-CC by 2.2, 6.4, and 2.9 percentage points, respectively, and achieves the strongest results among our models on all three benchmarks. At its operating scale, Nano-CC is the strongest evaluated model with a comparable active parameter count, whereas Ultra-CC provides the highest absolute performance among our models even though it uses substantially less SFT training and does not feature RL.

![](images/aedb4ff323a43afdae5a4a345126bdd0bf61417689059421660469479c15eb87.webp)

Figure 5: IOI 2025 Score@1 (grey) and Score@200 (green) across evaluated models with the grey line representing Score@k in between. Our submitted general Nemotron-3-Nano-CC and Nemotron-3-Ultra-CC is highlighted.

|                            |       |       |       |
|:---------------------------|:-----:|:-----:|:-----:|
| **Model**                  |       |       |       |
| **Score@1**                |       |       |       |
| **Pass@1**                 |       |       |       |
| **Pass@1**                 |       |       |       |
| Nemotron-3-Nano-30B-A3B    | 21.7% | 16.9% | 17.6% |
| Nemotron-Cascade-2-30B-A3B | 37.2% | 42.0% | 45.6% |
| gpt-oss-120b               | 40.7% | 45.8% | 66.4% |
| Qwen3.6-35B-A3B            | 40.8% | 32.0% | 58.4% |
| Nemotron-3-Ultra-550B-A55B | 45.5% | 54.0% | 72.6% |
| DSV4 Flash                 | 55.3% | 65.8% | 69.5% |
| DSV4 Pro                   | 56.8% | 69.6% | 78.2% |
| GLM 5.2                    | 66.0% | 65.7% | 83.8% |
| **Nemotron-3-Nano-CC**     | 48.5% | 51.0% | 71.6% |
| **Nemotron-3-Ultra-CC**    | 50.7% | 57.4% | 74.5% |

## 4.3 Effect of Supervised Fine-Tuning

r0.50 ![](images/15f0e9027366511e4052a153d50aad3856b3800857cd32b24c32a45cc8ad339f.webp)

Figure 6 shows that SFT produces most of Nano-CC’s improvement. Over three epochs, IOI 2025 Score@1 increases from 21.7% to 46.7%, ICPC 2025 Pass@1 from 16.9% to 47.3%, and LCB Pro Pass@1 from 17.6% to 70.7%. Most gains occur during the first epoch, with performance beginning to saturate by the third. Ultra-CC receives a single SFT epoch over 477,642 examples, improving IOI from 45.5% to 50.7%, ICPC from 54.0% to 57.4%, and LCB Pro from 72.6% to 74.5%. These gains are smaller than Nano’s SFT improvements of 24.8, 29.8, and 53.1 percentage points, respectively, reflecting the substantially stronger Ultra initialization. Nevertheless, the SFT-only Ultra-CC model outperforms the final Nano-CC model on all three benchmarks after roughly 478k SFT samples, whereas Nano-CC receives three SFT epochs 1.2M samples each, followed by RL. Thus, when model size and inference cost are not primary constraints, adapting a stronger base model with limited SFT can outperform extensive post-training of a smaller model.

## 4.4 Effect of Reinforcement Learning

We apply RL only to Nano-CC, in part because of the substantial computational cost of running RL at Ultra’s scale. As shown in Figure 7, starting from the third-epoch SFT checkpoint, RL improves IOI 2025 Score@1 from 46.7% to 48.5%, ICPC 2025 Pass@1 from 47.3% to 51.0%, and LCB Pro Pass@1 from 70.7% to 71.6%. Although smaller than the SFT gains, the improvements occur across all three benchmarks and we select step 39 exclusively using the held-out validation set.

We hypothesize that the modest gains reflect both the strong SFT initialization and the challenging optimization setting. With binary-reward GRPO, a problem provides a relative learning signal only when its rollout group contains both successful and unsuccessful solutions \[29\], so RL primarily targets capabilities near the model’s frontier. Furthermore, rollouts of up to 255K tokens receive only a terminal execution reward, creating a long-horizon credit-assignment problem. These long trajectories and sparse relative rewards may limit the magnitude and stability of the RL improvement.

Figure 7 compares RL initialized from the base Nano checkpoint and from checkpoints after each SFT epoch. Without SFT, RL improves IOI 2025 Score@1 from 21.7% to 24.9% after 30 steps, demonstrating that executable-reward RL can produce measurable gains directly from the base model. However, RL does not recover the substantially larger gains provided by SFT due to the strength of the teacher models used: after 30 steps, models initialized from SFT epochs one, two, and three achieve 43.0%, 47.1%, and 48.7%, respectively. Thus, under our training budget, RL can improve performance without prior SFT but does not substitute for the capabilities acquired through supervised fine-tuning, with the strongest final performance obtained from the third-epoch SFT checkpoint.

![](images/074983e1d7b2a64737a14bb9f076271d04a16e8f9ad23117c0db38093f0e0dce.webp)

Figure 7a: Performance during GRPO training. Step 39 is selected using held-out validation performance.

![](images/68afff11c55338d3f89e317fe97d0d28060ccbadc15caaf8f37ebe0d33113d7e.webp)

Figure 7b: IOI 2025 Score@1 during RL when initialized from different SFT checkpoints.

Figure 7: Normalized performance during reinforcement learning of Nano-CC on multiple benchmarks and when initializing RL from different SFT checkpoints.

## 4.5 Effect of Test-Time Compute

Score@200 measures gains from parallel sampling, while GenCorrect additionally uses evaluator feedback to refine solutions across successive rounds and concentrate improvements from 200 generations into 10 submissions per round. As shown in Figure 8, Nano-CC’s mean IOI 2025 score increases from 360.6 after the first round to 468.2 after five rounds, a gain of 107.6 points. Ultra-CC improves from 343.9 to 502.0, a substantially larger gain of 158.1 points. Although Ultra-CC begins below Nano-CC in the first round, it finishes 33.8 points ahead after five rounds. Relative to the official IOI 2025 thresholds, Ultra-CC exceeds the gold threshold after three rounds, while Nano-CC does so after four \[12\].

The larger GenCorrect improvement is consistent with a broader difference in how the two models benefit from test-time compute. At Score@1, Ultra-CC exceeds Nano-CC by only 2.2 percentage points, corresponding to approximately 13 raw IOI points. At Score@200, however, Ultra-CC reaches 505 compared with 461 for Nano-CC, widening the gap to 44 points. Thus, Ultra-CC’s advantage grows substantially under parallel sampling and then is magnified by the iterative correction from GenCorrect. Together with its larger improvement across GenCorrect rounds, this suggests that Ultra-CC benefits both from stronger pool of candidate solutions from parallel sampling and from more effective use of evaluator feedback.

On ICPC 2025, Figure 8 shows that the mean number of problems solved by Nano-CC increases from 8.6 to 9.4, reaching nine solved problems after two rounds and beginning to plateau after the third where nine solved problems match the result of the fourth-place gold-medal team \[10\]. Ultra-CC starts at 9.0 problems solved and reaches 9.6 after two rounds, maintaining this performance through round five. It therefore reaches nine solved problems one round earlier than Nano-CC and remains ahead throughout the correction process. Both models plateau more quickly than on IOI, suggesting that ICPC’s binary feedback provides less information for continued refinement than IOI’s subtask-level scores.

![](images/d58207b84d52a300bb2dd48634bfc0a38845a86007252cb5b29b15f6972c7da5.webp)

Figure 8a: Mean IOI 2025 score across successive GenCorrect rounds for Nano-CC and Ultra-CC. Dashed lines indicate the medal thresholds, and shaded regions show the min–max range from 5 runs per round.

![](images/a42856c96ce812ecde06d28f973bcae311a7bf7615807a43e4e226880676e5ee.webp)

Figure 8b: Mean ICPC 2025 problems solved across successive GenCorrect rounds for Nano-CC and Ultra-CC. Dashed line indicates the gold-medal threshold, and shaded regions show the min–max range from 5 runs per round.

Figure 8: Performance across successive GenCorrect rounds on (a) IOI 2025 and (b) ICPC 2025.

# 5 IOI 2026

## 5.1 Competition Setting

We evaluate our system prospectively on the IOI 2026 problem set during the official competition and before the problems were publicly available. The competition comprised two five-hour sessions held over two days, with three problems released in each session. We operated under the same time, internet-access, and submission constraints as human contestants: internet access was prohibited, local code execution was permitted, and each problem allowed up to 50 submissions with one submission allowed per minute \[14\]. During the live inference deployment, we used a peak allocation of up to 760 NVIDIA GB300 GPUs.

## 5.2 Competition-Specific Adaptations

Having completed the general-pipeline experiments, we use IOI 2025 as a development benchmark and make several competition specific adaptations to maximize the score of a single live run within the official time and submission limits.

#### Ultra SFT with GLM-5.2 data.

Our previous results show that adapting the stronger Ultra model with limited SFT can outperform extensive post-training of the smaller Nano model, particularly in later GenCorrect rounds. We therefore focus on fine-tuning Ultra for the live IOI 2026 run. We use SFT rather than RL because SFT provides most of the post-training gains in our experiments, while RL at Ultra scale exceeds our available compute budget. We evaluate GLM-5.2 and DeepSeek-V4-Flash \[6, 5\] on IOI 2025 as candidate SFT teachers. GLM-5.2 achieves a higher score with shorter outputs than DeepSeek-V4-Flash, as shown in Table 2. This advantage transfers after SFT, with the GLM-5.2-trained Ultra-CC variant achieving both higher Score@1 and shorter average outputs than the DeepSeek-V4-Flash-trained variant. We therefore select GLM-5.2 training data for the live run.

| **System** | **IOI 2025 Score@1** | **Mean Generation Length** |
|:---|:--:|:--:|
| GLM-5.2 | 66.0% | 85,927 |
| DeepSeek-V4-Flash | 55.3% | 120,456 |
| **Ultra-CC (GLM-5.2)** | 59.4% | 84,244 |
| **Ultra-CC (DeepSeek-V4-Flash)** | 50.7% | 89,626 |

Table 2: IOI 2025 score and average number of generation tokens for the teacher models and corresponding Ultra-CC variants. Lower output length permits more candidates to be generated within a fixed inference window.

#### Expanded final-round selection.

For the first four GenCorrect rounds, we generate 200 solutions and submit 10 selected candidates per problem as described in Section 3.4. In the final round, we increase the generation budget to 1,000 solutions while retaining the final 10-submission limit. Inspired by GenCluster \[28\], we use an execution-based selection procedure to rank this larger candidate pool:

1.  We prompt the model to produce 50 problem-specific test-input generators and validators.

2.  We execute and filter the generators using the validators until we obtain 100 valid test inputs.

3.  We execute every compiled candidate solution on the generated inputs.

4.  We prompt the model to produce a scoring script based on the problem’s subtask criteria.

5.  We use this script to rank the candidates and submit the 10 highest-ranked solutions.

Because we have only a single live attempt, our objective is to maximize the score of that run using all available inference compute. Our IOI 2025 and ICPC 2025 results show that Ultra-CC begins to saturate over successive rounds of the general GenCorrect pipeline, suggesting limited benefit from using the standard 200-generation procedure again in the fifth round. We therefore use our available compute to expand the final-round candidate pool to 1,000 solutions. The execution-based selection procedure, adapted from GenCluster, enables us to select the most promising 10 submissions from this substantially larger pool and thereby make better use of the additional generation budget.

#### NVFP4 quantization.

To increase inference throughput, we apply post-training quantization to Nemotron-3-Ultra \[23\] using the NVIDIA Model Optimizer NVFP4 recipe \[21\]. We calibrate the model on 1,000 sequences of 32,768 tokens sampled from our SFT mixture and use the resulting activation statistics to determine the quantization scales. The calibrated model is then exported to NVFP4 for live inference. Table 3 reports the resulting trade-off between IOI 2025 performance and generation throughput. Across the evaluated NVFP4 configurations, IOI 2025 Score@1 remains within a narrow range of 52.7%–53.5%. In the matched BF16 KV-cache and prefix-enabled comparison, setting MTP to 5 nearly doubles throughput, from 345.9 to 698.5 tokens/s/GPU, while reducing Score@1 by only 0.6 percentage points, from 53.5% to 52.9%. For the live run, we select NVFP4 with an FP8 KV cache, prefix caching disabled, and MTP 5, which achieves 52.8% Score@1 at 736.8 tokens/s/GPU. Relative to the BF16 baseline, this configuration sacrifices 6.6 percentage points of Score@1 for a 3.7$\times$ increase in throughput, enabling the large candidate batches required by GenCorrect within the competition window.

| **Precision** | **KV Cache** | **Prefix** | **MTP** | **IOI 2025 Score@1** |       |     |
|:--------------|:------------:|:----------:|:-------:|:--------------------:|:-----:|:---:|
| BF16          |      —       |     —      |    —    |        59.4%         | 199.1 |     |
| NVFP4         |     FP8      |    Off     |    5    |        52.8%         | 736.8 |     |
| NVFP4         |     BF16     |    Off     |    5    |        52.7%         | 741.9 |     |
| NVFP4         |     BF16     |     On     |    5    |        52.9%         | 698.5 |     |
| NVFP4         |     BF16     |     On     |   Off   |        53.5%         | 345.9 |     |

Table 3: Effect of NVFP4 quantization and runtime configuration on IOI 2025 Score@1 performance and inference throughput. Throughput is normalized by the number of GPUs (tokens/s/GPU).

## 5.3 Final Results

Table 4 summarizes our IOI 2026 results, and Figure 1 visualizes the live result. Ultra-CC scores 535.4 during the competition window, exceeding the gold-medal threshold by 174.3 points and the top human contestant by 37.1 points \[13\]. This result is obtained from a single prospective run using the competition-specific adaptations described above. To the best of our knowledge, this is the first time an AI system has outscored the highest-scoring human contestant on any IOI problem set. Moreover, our result was achieved live during IOI 2026, under the same time limits, submission platform, and internet restrictions as the human contestants.

To contextualize it against our general approach, we additionally conduct independent post-competition runs using the standard five-round GenCorrect pipeline. This pipeline achieves a mean score of 521.72, with an observed range of 495.0–545.8. The live result is 13.68 points above this mean, consistent with the intended benefit of the competition-specific adaptations, while remaining within the observed range. The general GenCorrect pipeline also achieves a mean score that exceeds both the gold-medal threshold and the highest human score.

| **System**                           |      **Score**       | **Medal Level** |
|:-------------------------------------|:--------------------:|:---------------:|
| Top Human Contestant                 |        498.27        |      Gold       |
| Gold Medal Threshold                 |        361.12        |      Gold       |
| **Ultra-CC Live Competition Run**    |      **535.40**      |    **Gold**     |
| Ultra-CC General GenCorrect Pipeline | 521.72 (495.0–545.8) |      Gold       |

Table 4: Performance on IOI 2026. The live competition result was obtained under the same time and submission constraints as human contestants. For the General GenCorrect Pipeline, we report the mean score followed by the observed minimum–maximum range across 5 independent runs.

# 6 Related Work

Early work established competitive programming as a challenging evaluation setting for language models. AlphaCode combined domain-specific training with large-scale sampling, filtering, and behavioral clustering \[17\], while AlphaCode 2 improved this approach using stronger models, additional fine-tuning, and learned reranking \[16\]. LiveCodeBench and LiveCodeBench Pro subsequently introduced temporally separated and olympiad-level evaluations for measuring coding and reasoning performance \[15, 33\].

More recently, several systems have reported medal-level performance on international competitions. OpenAI’s specialized o1-ioi system combined coding-focused reinforcement learning with a hand-engineered inference pipeline for IOI 2024, while o3 later exceeded the gold-medal threshold under the official submission limit \[24\]. OpenAI and Google DeepMind also reported gold-medal performance at ICPC 2025 \[9, 19\]. Among open-weight models, GenCluster achieved IOI gold with an open-source model for the first time using large-scale generation and selection \[28\], DeepSeek-V3.2-Speciale reported gold on IOI 2025 and ICPC 2025 \[4\], and Nemotron-Cascade 2 achieved gold-level performance with only 3B active parameters \[31\].

Our work also builds on research in synthetic reasoning data, execution-based reinforcement learning, and test-time scaling \[30\]. OpenCodeReasoning demonstrated the effectiveness of synthetic reasoning traces for competitive programming \[1\], while OpenCodeReasoning-II extended this direction with self-critique and iterative refinement \[2\]. Related approaches improve code generation at inference time through test-based iterative refinement \[27\] and hybrid parallel and sequential scaling with execution-grounded selection \[18\]. Prior work has also shown that self-correction without external feedback can be unreliable \[8\], motivating the use of execution-grounded feedback during refinement. DeepSeek-R1 and DAPO established scalable reinforcement-learning recipes using verifiable rewards \[7, 32\]. Building on these directions, we study an end-to-end pipeline connecting synthetic data generation, supervised fine-tuning, reinforcement learning, and iterative test-time refinement.

# 7 Conclusion

We presented an end-to-end competitive-programming pipeline combining synthetic data, SFT, RL, and GenCorrect. Our experiments show that SFT provides the largest single-sample gains, RL provides smaller additional improvements, and GenCorrect substantially improves performance through feedback-driven refinement. On IOI 2025, Nano-CC improves from 130 to 468 points after post-training and GenCorrect, exceeding the gold threshold with 3B active parameters, while Ultra-CC reaches 502. Guided by these findings, we use IOI 2025 as a development benchmark to construct a competition-specific Ultra-CC system. The resulting system scored 535.4 out of 600 on the IOI 2026 problem set, exceeding both the gold threshold and the highest human score. To the best of our knowledge, this is the first time an AI system has outscored the highest-scoring human contestant on any IOI problem set. Moreover, our result was achieved live during IOI 2026, under the same time limits, submission platform, and internet restrictions as the human contestants.

# Limitations

Our approach requires substantial training and test-time compute. The live IOI result should therefore be interpreted as a system-level comparison under the same time and submission limits, rather than an equal-resource comparison with human contestants. Compute constraints also prevented RL training of Ultra-CC and exhaustive ablations across model scales and training stages. Our findings may not generalize beyond competitive programming. We plan to release our checkpoints and distributable inference and evaluation components through NeMo Skills. We cannot release the full training corpus because of third-party redistribution restrictions, but provide detailed data, training, and evaluation procedures.

# Acknowledgments

We are especially grateful to George Armstrong, Wei Du, and Igor Gitman for sharing their insights from IMO and contributing to our system, and to the IOI organization for their time and support.

## References

[1] Wasi Uddin Ahmad, Sean Narenthiran, Somshubra Majumdar, Aleksander Ficek, Siddhartha Jain, Jocelyn Huang, Vahid Noroozi, and Boris Ginsburg. Opencodereasoning: Advancing data distillation for competitive coding, 2025.

[2] Wasi Uddin Ahmad, Somshubra Majumdar, Aleksander Ficek, Sean Narenthiran, Mehrzad Samadi, Jocelyn Huang, Siddhartha Jain, Vahid Noroozi, and Boris Ginsburg. , 2025.

[3] Arash Ahmadian, Chris Cremer, Matthias Gallé, Marzieh Fadaee, Julia Kreutzer, Olivier Pietquin, Ahmet Üstün, and Sara Hooker. Back to basics: Revisiting reinforce style optimization for learning from human feedback in llms, 2024.

[4] DeepSeek-AI. , 2025.

[5] DeepSeek-AI. : Towards highly efficient million-token context intelligence, 2026.

[6] GLM-5-Team. Glm-5: from vibe coding to agentic engineering, 2026.

[7] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, et al. . , 2025.

[8] Jie Huang, Xinyun Chen, Swaroop Mishra, Huaixiu Steven Zheng, Adams Wei Yu, Xinying Song, and Denny Zhou. , 2024.

[9] International Collegiate Programming Contest. . ICPC World Finals, 2025.

[10] International Collegiate Programming Contest. 49th ICPC world finals baku: Final scoreboard, 2025. Accessed: 2026-08-28.

[11] International Collegiate Programming Contest. world finals rules, 2025. Accessed: 2026-08-28.

[12] International Olympiad in Informatics. : Results, 2025. Accessed: 2026-08-28.

[13] International Olympiad in Informatics. : Results, 2026. Accessed: 2026-08-28.

[14] IOI 2026 Organizing Committee. , 2026. Accessed: 2026-08-28.

[15] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code, 2024.

[16] Rémi Leblond et al. technical report. Technical report, Google DeepMind, 2023.

[17] Yujia Li, David Choi, Junyoung Chung, Nate Kushman, Julian Schrittwieser, Rémi Leblond, Tom Eccles, James Keeling, Felix Gimeno, Agustin Dal Lago, Thomas Hubert, Peter Choy, Cyprien de Masson d’Autume, Igor Babuschkin, Xinyun Chen, Po-Sen Huang, Johannes Welbl, Sven Gowal, Alexey Cherepanov, James Molloy, Daniel J. Mankowitz, Esme Sutherland Robson, Pushmeet Kohli, Nando de Freitas, Koray Kavukcuoglu, and Oriol Vinyals. Competition-level code generation with alphacode. , 378(6624):1092–1097, December 2022.

[18] Dacheng Li, Shiyi Cao, Chengkun Cao, Xiuyu Li, Shangyin Tan, Kurt Keutzer, Jiarong Xing, Joseph E. Gonzalez, and Ion Stoica. S\*: Test time scaling for code generation, 2025.

[19] Hanzhao Lin and Heng-Tze Cheng. . Google DeepMind, 2025.

[20] NVIDIA. . <https://github.com/NVIDIA-NeMo/RL>, 2025. GitHub repository.

[21] NVIDIA Corporation. . <https://github.com/NVIDIA/Model-Optimizer>, 2024–2026. GitHub repository.

[22] NVIDIA. Nemotron 3 nano: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning, 2025.

[23] NVIDIA. Nemotron 3 ultra: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning, 2026.

[24] OpenAI, :, Ahmed El-Kishky, Alexander Wei, Andre Saraiva, Borys Minaiev, Daniel Selsam, David Dohan, Francis Song, Hunter Lightman, Ignasi Clavera, Jakub Pachocki, Jerry Tworek, Lorenz Kuhn, Lukasz Kaiser, Mark Chen, Max Schwarzer, Mostafa Rohaninejad, Nat McAleese, o3 contributors, Oleg Mürk, Rhythm Garg, Rui Shu, Szymon Sidor, Vineet Kosaraju, and Wenda Zhou. Competitive programming with large reasoning models, 2025.

[25] OpenAI. gpt-oss-120b & gpt-oss-20b model card, 2025.

[26] Qwen Team. , 2026. Model card.

[27] Tal Ridnik, Dedy Kredo, and Itamar Friedman. Code generation with alphacodium: From prompt engineering to flow engineering, 2024.

[28] Mehrzad Samadi, Aleksander Ficek, Sean Narenthiran, Siddhartha Jain, Wasi Uddin Ahmad, Somshubra Majumdar, Vahid Noroozi, and Boris Ginsburg. Scaling test-time compute to achieve ioi gold medal with open-weight models, 2026.

[29] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models, 2024.

[30] Charlie Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling llm test-time compute optimally can be more effective than scaling model parameters, 2024.

[31] Zhuolin Yang, Zihan Liu, Yang Chen, Wenliang Dai, Boxin Wang, Sheng-Chieh Lin, Chankyu Lee, Yangyi Chen, Dongfu Jiang, Jiafan He, Renjie Pi, Grace Lam, Nayeon Lee, Alexander Bukharin, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nemotron-cascade 2: Post-training llms with cascade rl and multi-domain on-policy distillation, 2026.

[32] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Weinan Dai, Tiantian Fan, Gaohong Liu, Lingjun Liu, et al. . , 2025.

[33] Zihan Zheng, Zerui Cheng, Zeyu Shen, Shang Zhou, Kaiyuan Liu, Hansen He, Dongruixuan Li, Stanley Wei, Hangyi Hao, Jianzhu Yao, Peiyao Sheng, Zixuan Wang, Wenhao Chai, Aleksandra Korolova, Peter Henderson, Sanjeev Arora, Pramod Viswanath, Jingbo Shang, and Saining Xie. Livecodebench pro: How do olympiad medalists judge llms in competitive programming?, 2025.

# A Data Curation Details

#### Problem collection.

We collect 22,000 problems from 16 regional and international competition families spanning the last two decades, together with problems from online programming platforms. For each competition-year pair, an automated agentic pipeline retrieves the problem statement, time and memory limits, available official test cases, auxiliary files, and reference solutions. These components are packaged into a standardized executable evaluation environment.

#### Environment validation.

We validate each environment by requiring known correct solutions to receive the expected score and known incorrect solutions to fail. As an additional validation step, we use gpt-oss-120b to generate candidate solutions, which are compiled and executed against the packaged test suite. This identifies malformed statements, missing auxiliary files, compiler incompatibilities, and inconsistent test harnesses that may not be exposed by the available reference solutions.

We remove problems whose environments produce inconsistent verdicts, whose reference solutions fail, or whose provided solutions do not compile. For the RL corpus, we additionally remove problems whose evaluation consistently requires more than 300 seconds when executed sequentially.

#### Evaluation contamination.

We exclude all IOI 2025, ICPC 2025, and LiveCodeBench Pro problems from both the SFT and RL corpora and deduplicate the remaining training problems against these evaluations. IOI 2026 requires no retrospective contamination filtering because our system was executed during the live competition before the problems were publicly available.

# B Training Details

## B.1 Supervised Fine-Tuning

We use DeepSeek-V4-Flash to generate 1.2 million reasoning traces for Nemotron-3-Nano-30B-A3B and 477,642 traces for NVIDIA-Nemotron-3-Ultra-550B-A55B. We categorize problems as easy, medium, or hard and allocate additional generations to more difficult problems.

The SFT mixture also contains self-improvement traces in which the teacher receives a problem and a previously generated solution and is instructed to produce an improved solution. These examples expose the student models to the iterative refinement behavior used by GenCorrect at inference time.

Table 5 reports the complete SFT configurations.

| **Setting** | **Nano-CC** | **Ultra-CC** |
|:---|:--:|:--:|
| Initialization | Nemotron-3-Nano-30B-A3B | RLVR-teacher checkpoint |
| Teacher model | DeepSeek-V4-Flash | DeepSeek-V4-Flash |
| Training examples | 1,200,000 | 477,642 |
| Epochs | 3 | 1 |
| Optimizer | AdamW | AdamW |
| Global batch size | 64 | 64 |
| Learning rate | $5 \times 10^{-5}$ | $1.5 \times 10^{-5}$ peak |
| Learning-rate schedule | Constant | Cosine |
| Warmup ratio | 0 | 0.1 |
| Maximum packed sequence length | 262K | 262K |
| Tensor parallelism | 4 | 8 |
| Context parallelism | 4 | – |
| Hardware | 64 NVIDIA GB300-288GB GPUs | 128 NVIDIA GB300-288GB GPUs |

Nano-CC achieves an average training throughput of 397.2 TFLOPs/s/GPU. Ultra-CC is initialized from its RLVR-teacher checkpoint, which was previously used to distill strong reasoning capabilities into the general-purpose model.

## B.2 Reinforcement Learning

#### Training and validation data.

We apply RL only to Nemotron-3-Nano-30B-A3B. From the curated corpus, we initially identify 4,000 problems with reliable executable test cases. We remove problems whose evaluation consistently requires more than 300 seconds when executed sequentially, leaving 3,219 problems.

We divide these into 2,847 training and 372 validation problems. The split is performed at the parent-problem level so that subtasks derived from the same original problem cannot appear in both sets. To promote coverage across competitions, we target approximately one validation problem from each competition-year pair.

#### Rollout and reward configuration.

We use Group Relative Policy Optimization (GRPO) \[7\] with a maximum sequence length of 262,144 tokens, including up to 255,144 generated tokens. At each optimization step, we sample 16 rollouts at temperature 1.0 for each of 64 prompts, producing a global batch of 1,024 rollouts.

Each rollout generates a C++17 solution that is compiled and executed against the target problem or subtask. We assign a terminal reward of 1 when the solution receives full credit and 0 otherwise; partial scores do not produce intermediate rewards. Rewards are normalized within each rollout group, and relative advantages are computed using a leave-one-out baseline \[3\].

#### Optimization.

We optimize a token-level clipped policy-gradient objective using Adam with a constant learning rate of $3 \times 10^{-6}$, zero weight decay, and no reference-policy KL penalty \[32\]. Generations truncated at the maximum context length are excluded from the policy loss.

The full RL configuration is summarized in Table 6.

| **Setting**               |     **Value**      |
|:--------------------------|:------------------:|
| Training problems         |       2,847        |
| Validation problems       |        372         |
| Algorithm                 |        GRPO        |
| Prompts per step          |         64         |
| Rollouts per prompt       |         16         |
| Rollouts per step         |       1,024        |
| Sampling temperature      |        1.0         |
| Maximum sequence length   |      262,144       |
| Maximum generation length |      255,144       |
| Reward                    | Binary full credit |
| Optimizer                 |        Adam        |
| Learning rate             | $3 \times 10^{-6}$ |
| Learning-rate schedule    |      Constant      |
| Weight decay              |         0          |
| Reference-policy KL       |        None        |

Table 6: Reinforcement-learning configuration for Nano-CC.

#### Checkpoint selection.

We evaluate intermediate checkpoints on the held-out validation set. The checkpoint at step 39 achieves the highest validation performance and is used for all subsequent evaluations.

# C Additional GenCorrect Details

#### Candidate filtering.

We extract and normalize the C++ program from each model response before computing program features or similarities. Before clustering, we retain candidates that compile, contain nonempty normalized code with at least 40 tokens, and have a nonnegative structural-feature score. If no candidates satisfy all requirements, we progressively relax them until the candidate pool is nonempty.

#### Similarity and clustering.

The similarity function $\operatorname{sim}(c,z)$ in Equation 1 compares token shingles extracted from the normalized programs. We initialize the center set with the highest-ranked candidate under the score-blind heuristic $Q(c)$. Subsequent centers are selected using Equation 1, with ties broken by $Q(c)$. After selecting $K=10$ centers, each remaining candidate is assigned to its most similar center. Equal-similarity ties are assigned to the smaller cluster, with any remaining ties resolved by center-selection order.

#### Score-blind ranking.

The heuristic used for center initialization, tie-breaking, and representative selection is

$$\begin{equation}
$
\begin{aligned}
Q(c)=\big(
    &\operatorname{Compiles}(c),
    \operatorname{FeatureScore}(c),
    \lfloor\operatorname{CodeLength}(c)/800\rfloor,\\
    &\operatorname{ExactFrequency}(c),
    \operatorname{CodeLength}(c),
    -\operatorname{GeneratedTokens}(c),
    -\operatorname{RunId}(c)
\big),
\end{aligned}
$
\end{equation}$$

with entries compared lexicographically and larger values preferred. Here, $\operatorname{ExactFrequency}(c)$ is the number of candidates with the same normalized code, $\operatorname{GeneratedTokens}(c)$ is the length of the original model output, and $\operatorname{RunId}(c)$ is its deterministic generation index.

The feature score rewards indicators of complete C++ programs, including headers, a main function, input/output operations, and a return statement, while penalizing unfinished placeholders. Neither $Q(c)$ nor the clustering procedure uses competition scores.

#### Representative selection.

We select the highest-ranked candidate under $Q(c)$ from each cluster. If this produces fewer than 10 representatives, the remaining submission slots are filled with the highest-ranked unselected candidates. Thus, cluster membership promotes diversity, while $Q(c)$ selects a locally well-formed representative from each cluster. All filtering, clustering, and representative selection for a round are completed before its evaluator feedback is observed.

#### Feedback and carry-forward.

The accumulated subtask scores $A_r(t)$ in Equation 2 form an internal feedback state used to guide subsequent generations; they do not alter the evaluator’s official scoring procedure.

After each round, the highest-total-scoring submission from that round becomes the primary solution. Ties are resolved using the score-blind heuristic. We then select three complementary references from the current submissions and solutions retained from previous rounds:

1.  the strongest overall candidate across the available solutions;

2.  a candidate addressing the largest remaining subtask gap; and

3.  a candidate with strong aggregate coverage of the remaining gaps.

Subtask gaps are determined from the accumulated feedback state $A_r$. Similarity and $Q(c)$ are used as tie-breakers to avoid redundant references and prefer locally well-formed programs. The next round is conditioned on the problem statement, the accumulated subtask feedback, the primary solution, and these three references.

## C.1 Test-Time Compute Prompts

    system: |-
      Your response must use the following format:

      Explanation: <your explanation for the final answer>
      Confidence: <your confidence score between 0  Answer:
      ```cpp
      <your complete C++20 implementation>
      ```

      The Answer must contain exactly one complete C++20 code block, and that
      code block must be the final content in your response. Do not write
      anything after its closing fence.

    user: |-
       You are an expert competitive programmer. You will be given a problem
       statement, test case constraints, and example test inputs and outputs.
       Please reason step by step about the solution, then provide a complete
       implementation in C++20.

       You should correctly implement the routine(s) described in the
       Implementation Details, without reading or writing anything directly
       from stdin or to stdout, as input and output are passed through the
       implemented routines.

       Assume your code will be run on the OFFICIAL grader, and do not add a
       main function, a sample grader, or any other functionality unless it
       has been explicitly requested.

       If multiple subtasks are listed, first choose one subtask to target,
       state that choice briefly in your reasoning, and focus on an approach
       that is sufficient for that chosen subtask rather than trying to solve
       every listed subtask.

       Put your final solution within a single code block:

       ```cpp
       <your code here>
       ```

       {problem}

    system: |-
      Your response must use the following format:

      Explanation: <your explanation for the final answer>
      Confidence: <your confidence score between 0  Answer:
      ```cpp
      <your complete C++20 implementation>
      ````

      The Answer must contain exactly one complete C++20 code block, and that
      code block must be the final content in your response. Do not write
      anything after its closing fence.

    user: |-
      You are an expert competitive programmer.

      You will be given:

      * the problem statement
      * multiple candidate solutions from previous evaluated generations
      * each candidate solution's subtask scores
      * the best achieved subtask scores so far across rounds
      * the maximum subtask scores

      The candidate solutions are provided only as inspiration.
      They may solve different subtasks, may contain bugs, and may be
      incomplete. There is no main candidate solution; treat all candidate
      solutions as peer references. You may discard them completely and
      write a new solution from scratch.

      Choose one target subtask using the best achieved scores so far:

      * a subtask is eligible only if
        achieved_subtask_scores[subtask] < max_subtask_scores[subtask]
      * choose exactly one eligible target subtask and focus on solving
        that target better
      * prefer the eligible target with the largest remaining score gap,
        unless another eligible target is clearly easier to improve
      * do not spend effort on subtasks that are already fully achieved

      Use the candidate solutions to identify useful ideas, edge cases, or
      implementation patterns. Do not simply concatenate candidate solutions.
      Do not spend time reconciling differences between candidate solution
      scores and best achieved scores so far. Do not choose a target based on
      any single candidate's scores alone.

      If all candidate solutions mainly solve already-achieved subtasks,
      ignore them and design a fresh approach for the chosen unsolved target.

      In your reasoning:

      1. identify which subtasks are still globally unsolved or partially
         solved using achieved_subtask_scores and max_subtask_scores
      2. choose exactly one target subtask
      3. briefly identify any useful ideas from the candidate solutions, if any
      4. explain an approach sufficient for the chosen target
      5. then provide a complete C++20 implementation

      You should correctly implement the routine(s) described in
      Implementation Details, without reading or writing anything directly
      from stdin or to stdout, as input and output are passed through the
      implemented routines.

      Assume your code will be run on the OFFICIAL grader, and do not add a
      main function, a sample grader, or any other functionality unless it
      has been explicitly requested.

      Put your final solution within a single code block:

      ```cpp
      <your code here>
      ```

      ## Problem
      {problem}

      ## Candidate Solutions From Previous Evaluated Generations
      {candidate_solutions}

      ## Best Achieved Subtask Scores So Far
      {achieved_subtask_scores}

      ## Maximum Subtask Scores
      {max_subtask_scores}

[^1]: Our system was not an official IOI contestant and the run was not supervised by IOI. Therefore, its score was not included in the official rankings and the evaluation is reported as an unofficial, unsupervised benchmark.

[^2]: <https://github.com/NVIDIA-NeMo/Skills>
