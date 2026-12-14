---
id: stepfun:sleep-time-training--arxiv-v1--source-e58213df
title: Sleep-Time Training: From Deployment Experience to Persistent Agent Improvement
source_url: https://arxiv.org/abs/2611.39784v1
source_sha256: e58213dfca8245d921922839919f5f7047c4c98d911d063a8daf7ae7e767086b
arxiv_id: 2611.39784
arxiv_version: v1
arxiv_eprint_sha256: bf851ab44743f598d994a737918e9958667d7fc236cac2105186ea441dbfe69a
arxiv_main_tex: main.tex
---
# Sleep-Time Training: From Deployment Experience to Persistent Agent Improvement

**Runze Liu$^{1}$   Haoran He$^{1}$   Jiashun Liu$^{1}$   Zijie Geng$^{2}$   Yuqian Fu$^{3}$   Wang You$^{4}$**\
**Chen Hu$^{4}$   Daxin Jiang$^{4}$   Ling Pan$^{1\dag}$**\
$^{1}$Hong Kong University of Science and Technology\
$^{2}$State Key Laboratory of Multimodal Artificial Intelligence Systems, CASIA\
$^{3}$University of Science and Technology of China $^{4}$StepFun\
`runze.liu@connect.ust.hk` `lingpan@ust.hk`

**Abstract**

Foundation agents are increasingly deployed as persistent personal assistants that serve the same user across many sessions, yet their policies typically remain frozen after deployment. Corrections, latent preferences, and effective strategies discovered through interaction remain largely external to the policy: at best logged externally and retrieved reactively or rely on extra inference-time computation, rather than internalized to proactively shape future behavior. We introduce Sleep-Time Training (STT), a modality-agnostic, proactive deployment-time learning paradigm that consolidates daily interaction experience into persistent policy updates before the user returns. However, deployment trajectories collected during active sessions are noisy and rarely successful, leaving standard outcome-based RL with almost no effective learning signal. STT overcomes this critical challenge in two stages: (i) an auxiliary model reconstructs environment-verified demonstrations for supervised fine-tuning, recalibrating action priors toward viable execution paths; (ii) iterative step repair localizes the earliest defective intermediate steps to construct original–repaired trajectory pairs, supplying dense, off-policy contrast for group-relative reinforcement learning. To evaluate continual adaptation across repeated sessions in a controlled stateful testbed, we build STT-Bench, a four-day benchmark comprising 20 multi-day base task families and 20 held-out generalization families under varying levels of preference disclosure. Across three model scales and two architectures, STT significantly outperforms baselines without increasing online inference cost. These gains persist across consecutive sleep cycles and transfer to unseen workflows, opening a new avenue for continual agent learning from deployment experience.

[^1]

# 1 Introduction

Foundation agents across language, vision-language, and embodied domains are increasingly deployed as persistent personal assistants that navigate digital interfaces, invoke tools, edit code, and manage multi-step workflows \[14, 8, 25\]. Personal agents such as OpenClaw \[20\], Codex \[12\], and Claude Code \[7\] demonstrate that modern agents can execute increasingly complex workflows. In the natural deployment setting of personal agents, a user may ask an agent to organize files, debug a codebase, book travel, or maintain a project; the agent acts through tools, receives corrections, sometimes fails, and the user leaves. Hours or days later, the user returns with related goals, unfinished workflows, and recurring latent preferences. This repeated-session lifecycle makes deployment itself a rich source of experience for learning \[36\].

Despite this rich stream of experience, agents are largely static between different sessions in current deployment paradigms \[20\]. Their parameters are fixed after large-scale pre-training and post-training, even as they observe user corrections, implicit preferences, tool failures, and successful strategies. As a result, an agent may spend one session discovering how a user wants reports formatted or which coding style a project follows, only to require similar guidance again in the next session, or passively log them into external memory without internalizing them into the policy parameters. Consequently, personal agents operate in evolving, user-specific workflows while their underlying policies remain frozen.

A natural question therefore arises: *how should personal agents continue to improve during deployment?* Existing approaches remain fundamentally *reactive*, operating along two axes. First, test-time scaling reacts to individual queries on the fly by allocating extra inference compute, such as sampling multiple reasoning paths and selecting the best one \[38, 35\]. While this can improve the immediate response, it increases user-facing latency and yields only transient gains. Second, external memory methods rely on *reactive memory*: they log facts, trajectories, or distilled strategies in external stores and retrieve them when a similar situation arises \[17, 26, 18, 1\]. Even when agents offline reorganize transcripts or refine notes between sessions, the learned knowledge stays outside the model parameters. Consequently, adaptation remains bottlenecked by retrieval accuracy, prompt context limits, and explicit user cues, much like consulting an external notebook rather than mastering a skill.

In human cognition, rapid online encoding of daily experiences is complemented by offline consolidation during sleep, where episodic traces are replayed and integrated into long-term neocortical knowledge. Inspired by this division of labor, we advocate shifting agent adaptation from *reactive memory* to *proactive learning*. Rather than passively indexing past logs for future lookup, an agent should use naturally occurring idle periods between sessions (“sleep-time”, such as overnight) to reflect backward on recent interactions, repair mistakes, and consolidate deployment experience directly into its policy weights before the user returns. Under this paradigm, *Sleep-Time Training* (STT) turns the repeated-session lifecycle of personal agents into a continual weight-level learning loop: the agent collects real trajectories during active “day-time” use and proactively updates its internalized policy during sleep-time so it can act competently and follow user preferences forward without test-time retrieval overhead.

Real deployment trajectories, however, cannot be naively repurposed for parameter updates. They often suffer from cascading tool-use failures, redundant actions, and sparse outcome signals. Moreover, when the current policy rarely completes a complex workflow successfully, standard outcome-based RL \[15, 13, 6, 3\] collapses due to a lack of positive learning signals. The key challenge is therefore how to transform sparse, imperfect traces into reliable and sufficiently dense supervision for persistent policy improvement.

To resolve this challenge, we develop a two-stage sleep-time training procedure. First, an auxiliary model reconstructs imperfect deployment trajectories into corrected demonstrations, which are replayed and verified in the environment before being incorporated into supervised fine-tuning. This stage rapidly recalibrates the agent’s action priors toward viable execution paths. Second, we perform iterative step repair for reinforcement learning. STT locates the earliest defective assistant action and replaces only that single step, allowing the agent to roll out the remainder of the trajectory autonomously. We then perform group-relative RL over pairs of original trajectories and repaired counterparts, providing dense supervision while keeping the agent’s own interaction dynamics in the loop. Unlike test-time scaling, which shifts computational overhead onto waiting users, STT strengthens the agent offline before the next query arrives. Unlike context-level sleep-time compute \[31\], which pre-computes anticipated answers or reorganizes external notes for reactive retrieval, STT internalizes both general execution reliability and latent user preferences directly into the policy. Table 1 summarizes these distinctions across user latency, experience usage, policy updates, and persistent gains.

Evaluating this setting requires benchmarks beyond single-session task success. A sleep-time training benchmark should test whether an agent improves after prior interactions, retains gains across days, infers hidden user preferences, and transfers experience to related unseen tasks. To isolate multi-day policy consolidation from low-level perceptual noise, we introduce STT-Bench, a controlled stateful benchmark designed to measure cross-day retention, preference internalization under progressively reduced prompt cues, and transfer to unseen workflows. Across multiple models, STT consistently outperforms memory-based and RL baselines. The gains persist across sleep cycles, transfer to held-out tasks, and remain substantial when the prompt no longer states the user’s preferences, demonstrating that deployment trajectories can be converted into reusable learning signals for continual agent improvement.

Our contributions are as follows:

- We introduce *Sleep-Time Training* (STT), a novel deployment-time learning paradigm that converts interaction experience into parameter updates during user-idle periods, enabling persistent agent improvement without increasing user-facing inference cost.

- We design a two-stage sleep-time training framework that turns noisy deployment traces into dense learning signals by recalibrating action priors via environment-replayed demonstrations before refining recovery behavior through localized single-step repair and group-relative reinforcement learning.

- To evaluate the sleep-time training capabilities of personal agents, we introduce STT-Bench, a four-day benchmark with 20 multi-day base task families, 20 held-out generalization families, and controlled levels of preference disclosure. Experiments show that STT outperforms memory-based and RL baselines, retains improvements across days, and transfers to both future task instances and unseen task families.

L7.2cmcccc **Paradigm** & **User Latency** & **Uses Deployment Experience** & **Updates Policy** & **Persistent Gain**\
Test-Time Scaling, \[-1pt\] \[29, 38\] & <span style="color: softred"></span>& <span style="color: softred"></span>& <span style="color: softred"></span>& <span style="color: softred"></span>\
External Memory / Skills, \[-1pt\] \[17, 26\] & <span style="color: softgreen"></span>& <span style="color: softgreen"></span>& <span style="color: softred"></span>& <span style="color: softred"></span>\
Sleep-Time Scaling, \[-1pt\] \[31\] & <span style="color: softgreen"></span>& <span style="color: softred"></span>& <span style="color: softred"></span>& <span style="color: softred"></span>\
**Sleep-Time Training (Ours)** & <span style="color: softgreen"></span>& <span style="color: softgreen"></span>& <span style="color: softgreen"></span>& <span style="color: softgreen"></span>\

# 2 Related Work

#### Evolution of LLM Agents.

Reinforcement learning (RL) has become a central paradigm for improving the multi-step reasoning and tool-use capabilities of LLM agents \[39, 2\]. Recent work explores online and periodic policy optimization for personal agents: OpenClaw-RL \[21\] trains agents using process rewards and feedback-conditioned distillation from subsequent interaction states, MetaClaw \[19\] co-evolves a reusable skill library alongside RL updates during user-inactive windows, and Claw-R1 \[10\] provides step-level data infrastructure for curating agent rollouts. Complementary efforts improve agents from the data and environment side by evolving shared skill libraries across users \[30\] or synthesizing training environments and SFT/RL trajectories \[5, 11\]. Closely related to our trajectory repair mechanism, Agent-R \[4\] uses Monte Carlo tree search to construct revision trajectories for iterative self-training, while SDPO \[27\] distills feedback-conditioned predictions into the policy. In contrast, STT combines verified demonstration reconstruction with group-relative RL over original trajectories and agent continuations following localized step repair.

#### Deployment-Time Improvement.

Existing deployment-time methods fall primarily into test-time adaptation \[38, 35, 32\] and context-based sleep-time processing \[31\]. Test-time scaling allocates extra inference compute per query, such as via self-consistency \[29\] or compute-optimal search guided by process reward models \[38, 35\]. GenPRM \[16\] further scales process verification by performing explicit reasoning and code verification before judging each step. Test-time training instead updates parameters during inference using retrieved neighbors \[33\] or majority-vote rewards \[32\]. However, these approaches either increase user-facing latency or rely on transient per-query updates. Conversely, sleep-time compute \[31\], ProAct \[23\], and offline log-reflection methods pre-process context or reorganize external memory during idle periods, keeping adaptation reactive at inference time and leaving the underlying policy parameters unchanged. STT bridges this gap by shifting from reactive context organization to proactive policy consolidation, using idle periods to internalize deployment experience directly into model weights via verified trajectory repair and reinforcement learning.

# 3 STT-Bench

Existing tool-use benchmarks primarily measure task completion within a single interaction \[22, 9, 34\], which is insufficient for evaluating our new sleep-time training paradigm: an agent may complete a task by following explicit instructions, yet fail to internalize user-specific preferences, transfer them across days, or improve when the next prompt omits those preferences. STT-Bench is designed to evaluate this missing capability.

Specifically, STT-Bench is built around three design principles. First, tasks span multiple chronological days to measure whether deployment experience leads to persistent improvement in later interactions. Second, we vary how explicitly user preferences are revealed in the current prompt to test whether the agent has learned these preferences from previous interactions. Third, we include held-out generalization task families to evaluate whether learned user-specific behavior transfers to related but unseen workflows.

#### Persona and Task Synthesis.

We construct STT-Bench from realistic tool-use scenarios. We first collect documentation for 256 frequently used Model Context Protocol (MCP) servers from Smithery[^2] and retain their server descriptions and tool definitions after data cleaning.

We use Codex to synthesize user personas, task families, mock services, and executable task instances. The persona describes recurring user preferences that can affect how a task should be completed, such as preferred communication style, formatting conventions, workflow choices, or constraints on external actions.

To separate memorization from transfer, STT-Bench contains 40 task families, split into 20 *base* families and 20 *generalization* families. Base families are available during sleep-time learning and evaluation. Generalization families are used only for evaluation. Each generalization family shares user-level habits or skills with the base split but requires a different task scenario or workflow, allowing us to test whether learned behavior transfers beyond previously observed tasks.

r0.54

@cL0.39@ **Level** & **Prompt disclosure**\
**L0** & All preferences are explicit.\
**L1** & One preference is explicit.\
**L2** & Prior habits are referenced indirectly.\
**L3** & No preference hint is provided.\

Each base family contains four chronological instances, one for each day, while each generalization family contains one held-out Day 4 instance, yielding 100 task instances in total. Every instance uses the same user persona. We additionally construct four prompt levels, summarized in Table 2, that vary how explicitly the prompt reveals the user’s preferences. Higher levels therefore place more emphasis on learning user-specific behavior from earlier interactions rather than from the current prompt.

#### Evaluation Protocol.

To enable reproducible and safe evaluation, all tasks are executed against mock services rather than live external services, following the general design of Claw-Eval \[9\]. The agent can interact with the environment only through the declared tool interfaces.

Rather than judging final text responses alone, we compute a unified score from service-side audit logs and final task artifacts: $$\begin{equation}

    \operatorname{Score}(\tau) = C(\tau) \cdot E(\tau) \cdot P(\tau),
\end{equation}$$ where $C(\tau) \in [0, 1]$ measures functional task completion (weighted checks on entities, state mutations, and artifact quality), $E(\tau) = \min(1, T_{\mathrm{ref}}/T) \in [0, 1]$ penalizes redundant assistant steps relative to the reference count $T_{\mathrm{ref}}$, and $P(\tau) \in [0, 1]$ averages adherence across the three user preferences. We report this multiplicative composite score throughout our experiments so that high performance requires completing the workflow efficiently while respecting user preferences, and we isolate preference retention by progressively removing prompt hints (L1–L3) in Section 5.3. Appendix C provides the detailed scoring rules.

#### Task Validation.

Task generation is followed by automatic execution and human verification. During synthesis, the coding agent executes the reference workflow against the mock service and checks whether the task, tools, and verifier are mutually consistent. Invalid tool schemas, unreachable states, ambiguous requirements, and inconsistent verifier conditions are repaired before the task is admitted to the benchmark.

We then perform two sanity checks on the evaluator. First, the reference trajectory must obtain an overall score equal to $1.0$. Second, a null trajectory that performs no meaningful task action must obtain a score below $0.1$. These checks detect overly permissive or incorrectly specified evaluators.

Finally, we manually inspect all benchmark families to verify that: (1) tasks are executable; (2) prompts do not leak hidden evaluation criteria; (3) evaluators align with the intended task objective; (4) user preferences are meaningful and consistently represented across days; and (5) base and generalization families do not share identical workflows. After filtering, STT-Bench comprises 40 human-verified task families. Appendix B details the construction and calibration pipeline.

# 4 Sleep-Time Training

## 4.1 Problem Setting

Consider an agent with policy $\pi_{\theta_d}$ at the beginning of day $d$. While our formulation is agnostic to input modality (handling textual, visual, or structured environment feedback), we instantiate each step through tool-mediated interaction: given a task $x$, the agent observes the interaction history $h_t$ at step $t$, generates an action $a_t$, and receives an environment observation $o_t$. A complete trajectory is $$\begin{equation}
    \tau=(x,a_1,o_1,\ldots,a_{T-1},o_{T-1},a_T),
\end{equation}$$ where $a_T$ contains the final user-facing response.

Let $\mathcal{H}_d$ denote the interaction trajectories collected on day $d$. During sleep time, the agent updates its parameters via $$\begin{equation}
    \theta_{d+1}=U(\theta_d,\mathcal{H}_d;B_d),
\end{equation}$$ where $B_d$ is the available sleep-time computation budget. Let $\mathcal{D}_{\mathrm{future}}$ denote the distribution of future user tasks and $S(x,\tau)$ the evaluation score of trajectory $\tau$ on task $x$. STT seeks an update rule $U$ that maximizes expected future performance: $$\begin{equation}
    J_{\mathrm{STT}}(\theta_{d+1})
    =\mathbb{E}_{\substack{x\sim\mathcal{D}_{\mathrm{future}}\\
    \tau\sim\pi_{\theta_{d+1}}(\cdot\mid x)}}
    \left[S(x,\tau)\right],
\end{equation}$$ while keeping the online inference procedure and budget unchanged. Future tasks define this objective but are never observed during training. Instead, each daily update operates solely on current-day trajectories, carrying prior experience forward through the updated weights $\theta_d$ without replaying historical transcripts or expanding future prompts.

![](images/773ab34310356e7b84e4baf0d4736105a9431f99d69613fec4a47a3decd29dfc.webp)

Figure 1: Overview of STT. The agent collects interaction trajectories during user-facing sessions and converts them into policy updates during sleep time. First, an auxiliary model reconstructs, replays, and validates corrected demonstrations for SFT. Second, iterative step repair pairs original trajectories with repaired continuations for group-relative RL.

## 4.2 Learning from Corrected Demonstrations

#### Reference collection.

For each current-day task, we collect $N$ independent trajectories using $\pi_{\theta_d}$ from identical initial states, and select the first $M\leq N$ trajectories by sample index without consulting benchmark scores. Each selected trajectory serves as the reference trace for synthesizing one demonstration. These rollouts constitute the offline experience-collection budget for sleep-time updates.

#### Synthesis and replay.

Given the public task specification, tool schemas, and a reference trajectory, an auxiliary model reconstructs a complete sequence of assistant actions that preserves valid steps while correcting errors. The auxiliary model never fabricates tool outputs: the environment is reset and the proposed actions are executed to obtain genuine observations. If execution or verification reveals an error, the candidate is iteratively revised and replayed, preserving valid prefixes before model-diagnosed errors or resynthesizing from rule feedback when deterministic environment checks fail.

A candidate demonstration is admitted into $\mathcal{D}_{\mathrm{SFT}}$ only if it passes public-task review, executable environment assertions derived solely from the visible prompt (without access to hidden preference rubrics or benchmark graders), and structural validity checks (grounded final response, valid tool schemas, zero unresolved execution errors, and adherence to step and context limits).

#### Supervised update.

Representing each accepted demonstration as a context–target pair $(c,y)$, we optimize the standard supervised fine-tuning objective: $$\begin{equation}
    \mathcal{L}_{\mathrm{SFT}}(\theta)
    =-\mathbb{E}_{(c,y)\sim\mathcal{D}_{\mathrm{SFT}}}
      \left[\log\pi_\theta(y\mid c)\right],
\end{equation}$$ where the loss is computed strictly over assistant tokens, masking user prompts and tool observations. The resulting policy $\pi_{\mathrm{SFT}}$ initializes the subsequent RL stage.

## 4.3 Sleep-Time RL via Iterative Step Repair

For each RL update, we freeze the current policy as $\pi_{\mathrm{old}}$ and sample $K$ trajectories per task. The auxiliary model inspects each trajectory chronologically to locate the earliest defective assistant action at step $t^\star$ (such as an erroneous tool call, unsupported claim, omitted deliverable, or redundant loop) and proposes a single replacement action $\widetilde a_{t^\star}$ conditioned strictly on information available prior to step $t^\star$.

We then reset the environment, replay the prefix $a_{<t^\star}$, execute $\widetilde a_{t^\star}$, and allow the agent $\pi_{\mathrm{old}}$ to roll out the remainder of the trajectory autonomously: $$\begin{equation}
    \widetilde\tau
    =\operatorname{Replay}(a_{<t^\star})
       \oplus\widetilde a_{t^\star}
       \oplus\operatorname{Continue}_{\pi_{\mathrm{old}}}(\widetilde h_{t^\star+1}),
\end{equation}$$ where $\oplus$ denotes concatenation and all intermediate observations are produced by environment execution. The auxiliary model re-evaluates the resulting trajectory and repeats this localized repair loop until the trajectory passes review or reaches the step budget. Each completed repair yields a final pair $(\tau, \widetilde\tau)$ consisting of the original rollout and the last accepted revision, while intermediate revisions are discarded. Already valid trajectories remain paired with an identical copy, whereas pairs that fail to produce a valid revision within budget are excluded from the training group.

#### Verifiable outcome scoring.

An independent scoring call evaluates each retained trajectory against the public task requirements and its observed execution trace, assigning a binary reward $R_i\in\{0,1\}$. Because the scorer evaluates each trajectory solely against the public task specification without seeing repair histories, hidden user preferences, or ground-truth evaluation rubrics, repaired trajectories earn positive rewards only when they genuinely resolve the task, while original trajectories that recover from early missteps on their own can still receive positive rewards.

#### Group Relative Policy Optimization (GRPO).

For each task, the $0<G\leq 2K$ retained trajectories form a group $\{\tau_i\}_{i=1}^{G}$. Following GRPO \[15\], we compute group-normalized advantages $\widehat{A}_i=(R_i-\bar R)/\sigma_R$, skipping groups with zero reward variance. Let $y_{i,j}$ and $h_{i,j}$ denote the $j$-th assistant token and its preceding history, $L_i$ the assistant token length of $\tau_i$, and $r_{i,j}(\theta)=\pi_\theta(y_{i,j}\mid h_{i,j})/\pi_{\mathrm{old}}(y_{i,j}\mid h_{i,j})$. We minimize the clipped surrogate objective: $$\begin{equation}
\mathcal{L}_{\mathrm{RL}}(\theta)
=-\frac{1}{G}\sum_{i=1}^{G}\frac{1}{L_i}\sum_{j=1}^{L_i}
\min\!\bigg(
r_{i,j}(\theta)\widehat{A}_i,\,
\operatorname{clip}\!\left(r_{i,j}(\theta),
1-\varepsilon_{\mathrm{low}},1+\varepsilon_{\mathrm{high}}\right)
\widehat{A}_i
\bigg),
\end{equation}$$ where token-level averaging within each trajectory prevents length bias. Because repaired trajectories combine auxiliary-model interventions with agent-generated continuations, optimizing equation 7 acts as an off-policy, group-relative update that aligns the policy toward verified recovery paths while staying anchored to $\pi_{\mathrm{old}}$ via importance clipping.

#### Why combine the two stages?

The two stages address complementary failure regimes. Early in deployment, weak initial policies rarely complete complex workflows, leaving outcome-based RL starved of positive reward signals; SFT on replayed demonstrations rapidly establishes viable execution priors. Once the policy is competent, iterative step repair exposes the agent to states induced by its own rollouts and provides fine-grained contrasts between failed and repaired trajectories. Requiring the agent to autonomously complete the suffix after each single-step edit prevents sleep-time learning from reducing to passive behavioral cloning of auxiliary trajectories. The complete multi-day procedure is summarized in Algorithm 1 in Appendix A.

# 5 Experiments

## 5.1 Setup

| **Method** | **Seen Tasks** | **Unseen Tasks** | **Avg.** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5(lr)6-8 |  |  |  |  |  |  |  |  |
| **Qwen3.5-4B** |  |  |  |  |  |  |  |  |
| $\drsh$ ReasoningBank | 24.4 | 22.3 | 28.3 | 25.0 | 22.8 | 10.8 | 16.8 | 20.9 |
| $\drsh$ MemEvolve | 25.0 | 25.0 | 25.4 | 25.1 | 20.9 | 11.1 | 16.0 | 20.6 |
| $\drsh$ OpenClaw-RL | 25.9 | 25.4 | 25.3 | 25.5 | 23.5 | 12.8 | 18.2 | 21.8 |
| $\drsh$ STT(Ours) | **45.4** | **48.4** | **50.6** | **48.1** | **40.3** | **26.4** | **33.4** | **40.8** |
| **Qwen3.5-9B** |  |  |  |  |  |  |  |  |
| $\drsh$ ReasoningBank | 33.5 | 33.1 | 33.4 | 33.3 | 34.2 | 19.1 | 26.6 | 30.0 |
| $\drsh$ MemEvolve | 35.0 | 33.8 | 31.6 | 33.4 | 34.1 | 19.4 | 26.8 | 30.1 |
| $\drsh$ OpenClaw-RL | 36.2 | 37.2 | 32.6 | 35.3 | 34.8 | 21.0 | 27.9 | 31.6 |
| $\drsh$ STT(Ours) | **46.0** | **47.2** | **50.8** | **48.0** | **41.5** | **26.6** | **34.0** | **41.0** |
| **Qwen3-30B-A3B-Instruct-2507** |  |  |  |  |  |  |  |  |
| $\drsh$ ReasoningBank | 14.4 | 13.9 | 14.8 | 14.4 | 15.0 | 12.2 | 13.6 | 14.0 |
| $\drsh$ MemEvolve | 17.4 | 13.2 | 12.8 | 14.5 | 14.4 | 11.7 | 13.1 | 13.8 |
| $\drsh$ OpenClaw-RL | 13.8 | 15.2 | 16.4 | 15.1 | 13.2 | 11.2 | 12.2 | 13.7 |
| $\drsh$ STT(Ours) | **24.1** | **21.1** | **24.0** | **23.1** | **22.2** | **15.4** | **18.8** | **21.0** |

#### Models and Baselines.

We conduct experiments using Qwen3.5-4B, Qwen3.5-9B, and Qwen3-30B-A3B-Instruct-2507 as the base models \[24, 25\]. We use non-thinking mode for all three models. We compare STT against several representative baselines. All baselines follow the same three-day schedule.

- **ReasoningBank** \[26\]: Retrieves strategies from successful and failed trajectories.

- **MemEvolve** \[18\]: Updates memory content and its management code. We use one candidate per day, with 16 base families for memory construction and 4 for validation using public-task success.

- **OpenClaw-RL** \[21\]: We use Binary RL with four trajectories per task and four steps per day. Step rewards use majority voting over three judgments from tool feedback.

We use GPT-5.6-Luna for all auxiliary-model calls, including memory operations for ReasoningBank and MemEvolve, process-reward inference for OpenClaw-RL, and benchmark judging for all three methods.

#### Training Details.

We implement STT with slime v0.3.0 \[37\] and use SGLang \[28\] for LLM inference. We train on the 20 base task families at L1 for three days, using 3, 2, and 1 SFT epochs on Days 1–3, respectively, followed by 4 RL steps per day. Each day starts from the previous day’s final checkpoint; no checkpoint selection is performed. The SFT and RL learning rates are $1.0\times10^{-5}$ and $1.0\times10^{-6}$, respectively. We use GPT-5.6-Luna for synthesis, repair, and scoring, and run each experiment on 8 NVIDIA H800 GPUs. Additional implementation details are provided in Appendix D.

#### Evaluation Details.

We evaluate on both the base and generalization splits of STT-Bench at L1–L3. Day 4 tasks and all 20 generalization families are excluded from learning. We evaluate earlier days to measure retention and Day 4 to measure transfer. For each task and prompt level, we sample four independent trajectories at a temperature of 0.7 and report the average score (avg@4). Each trajectory has at most 32 assistant steps, with model parameters and memories fixed during evaluation. Additional evaluation details are provided in Appendix C.

![](images/2b4ce67f6fdc6ff82464efa9914bbb12fc0e92034c40bed0cdb45cab98c2ae5a.webp)

Figure 2: Multi-day performance on held-out Day 4 tasks. STT reports the checkpoints after SFT and after RL on each day and baselines report their daily checkpoints.

## 5.2 Main Results

#### STT outperforms the baseline methods.

Table 3 shows that STT consistently outperforms the memory-based methods and OpenClaw-RL across all three backbones. On Qwen3.5-4B, it obtains an overall score of 40.8, exceeding the strongest baseline, OpenClaw-RL, by 19.0 points (40.8 vs. 21.8). On Qwen3.5-9B, the corresponding improvement is 9.4 points (41.0 vs. 31.6). For seen tasks, STT improves over the strongest baseline by 22.6 and 12.7 points on the 4B and 9B models, respectively. STT with the 4B model also exceeds every reported 9B baseline in overall score by at least 9.2 points, indicating that its gains cannot be explained by model scale alone. On Qwen3-30B-A3B-Instruct-2507, STT reaches 21.0 overall, outperforming the strongest baseline by 7.0 points; its gains are 8.0 points on seen tasks and 5.2 points on unseen tasks. These consistent gains demonstrate that STT remains effective across both dense and MoE architectures of varying parameter scales.

#### STT generalizes to unseen tasks.

The gains from STT extend beyond the tasks used for sleep-time learning: Day 4 instances and all generalization families are excluded from training. On Qwen3.5-4B, STT scores 40.3 on held-out Day 4 instances from the base families and 26.4 on unseen generalization families, outperforming the strongest corresponding baselines by 16.8 and 13.6 points. On Qwen3.5-9B, it scores 41.5 and 26.6 on these two splits, with gains of 6.7 and 5.6 points. On Qwen3-30B-A3B-Instruct-2507, it scores 22.2 and 15.4, exceeding the strongest baselines by 7.2 and 3.2 points. Averaged across both unseen splits, STT improves the strongest baseline from 18.2 to 33.4 on Qwen3.5-4B, from 27.9 to 34.0 on Qwen3.5-9B, and from 13.6 to 18.8 on Qwen3-30B-A3B-Instruct-2507. Thus, STT transfers learned behavior to both new instances from familiar task families and related workflows that were never observed during training.

#### STT continuously improves across multiple days.

Figure 2 tracks Qwen3.5-4B transfer to held-out Day 4 tasks after the SFT and RL stages of each daily sleep-time update. The combined Day 4 Base+Gen. score rises across all three cycles and reaches 33.4 after Day 3. In contrast, ReasoningBank, MemEvolve, and OpenClaw-RL end at 16.8, 16.0, and 18.2, respectively. The same pattern holds for both transfer settings: STT reaches 40.3 on new instances of the base families and 26.4 on unseen generalization families. Moreover, at the final checkpoint, performance on the earlier Day 1 and Day 2 instances remains high at 45.4 and 48.4, alongside 50.6 on Day 3. These results show cumulative transfer while maintaining strong performance on earlier tasks.

## 5.3 Analysis

#### Which learning stage matters?

Table 4 compares STT with SFT-only and RL-only variants using Qwen3.5-4B; each starts from the same checkpoint and follows the same three-day task schedule and per-stage settings. The full method reaches 40.8 overall, outperforming SFT-only and RL-only by 16.5 and 17.1 points, with similarly large gains on seen and unseen tasks. SFT-only supplies complete corrected demonstrations but does not train recovery from agent-induced states, whereas RL-only starts from a weak policy and receives limited signal from sparse binary outcomes. Their combination first establishes viable action priors and then improves recovery under the agent’s own interaction process.

| **Method** | **Seen Tasks** | **Unseen Tasks** | **Avg.** |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5(lr)6-8 |  |  |  |  |  |  |  |  |
| STT w/o RL (SFT only) | 26.0 | 30.1 | 28.6 | 28.2 | 25.0 | 15.9 | 20.4 | 24.3 |
| STT w/o SFT (RL only) | 22.9 | 28.3 | 28.5 | 26.6 | 28.0 | 13.5 | 20.8 | 23.7 |
| STT | **45.4** | **48.4** | **50.6** | **48.1** | **40.3** | **26.4** | **33.4** | **40.8** |

#### Does STT internalize user preferences?

Table 5 compares the final Qwen3.5-4B checkpoints as preference cues are reduced. L1 states one current preference explicitly, L2 only refers to the user’s prior habits, and L3 provides no preference cue. STT scores 38.2 at L2 and 39.3 at L3, outperforming the strongest corresponding baselines by 16.3 and 15.8 points. Its L3 score retains 96.3% of its L1 performance despite receiving no preference hint. This robustness indicates that task-solving behavior and user preferences are carried by the updated policy rather than recovered only by following an explicit instruction.

| **Method**    | **L1: One Explicit** | **L2: Implicit** | **L3: Hidden** |
|:--------------|:--------------------:|:----------------:|:--------------:|
| ReasoningBank |         20.9         |       21.9       |      23.5      |
| MemEvolve     |         20.6         |       20.3       |      20.6      |
| OpenClaw-RL   |         21.8         |       20.5       |      20.2      |
| STT(Ours)     |       **40.8**       |     **38.2**     |    **39.3**    |

#### Offline Training Cost and Zero Online Overhead.

Table 6 reports the offline sleep-time compute cost of STT, averaging 12.3, 13.7, and 20.9 H800 GPU-hours per day for Qwen3.5-4B, Qwen3.5-9B, and Qwen3-30B-A3B-Instruct-2507, respectively. On our 8-GPU node, this corresponds to a wall-clock runtime of roughly 1.5, 1.7, and 2.6 hours per day—encompassing multi-turn rollouts, trajectory repair, and both SFT and RL updates—which fits comfortably within an overnight user-idle window while leaving online inference latency and token budgets unchanged.

| **Model**                   | **Day 1** | **Day 2** | **Day 3** | **Avg.** |
|:----------------------------|:---------:|:---------:|:---------:|:--------:|
| Qwen3.5-4B                  |   12.9    |   11.7    |   12.2    |   12.3   |
| Qwen3.5-9B                  |   13.1    |   14.0    |   14.2    |   13.7   |
| Qwen3-30B-A3B-Instruct-2507 |   20.7    |   21.2    |   20.8    |   20.9   |

# 6 Conclusion

We introduced Sleep-Time Training(STT), a deployment-time learning paradigm that converts daily interaction trajectories into persistent parameter updates during user-idle periods. By combining SFT on environment-verified demonstration reconstructions with group-relative RL over iteratively repaired rollouts, STT turns noisy deployment traces into dense supervision without increasing user-facing inference latency. On STT-Bench, STT consistently outperforms memory-based and RL baselines across 4B, 9B, and 30B backbones, retains gains across consecutive days, generalizes to unseen task families, and preserves 96.3% of its performance even when prompts omit all preference hints. Ablation studies confirm that supervised trajectory reconstruction and repair-driven RL are mutually essential. More broadly, these results demonstrate that idle compute between user sessions can move personal agents beyond reactive external memory toward proactive, weight-level learning, turning static post-trained models into continually improving assistants.

#### Limitations.

STT-Bench evaluates a synthetic user persona over a four-day horizon using stateful simulated services rather than live production environments. Because sleep-time trajectory repair relies on the joint problem-solving capacity of the base agent and the auxiliary model, tasks requiring entirely novel tool capabilities beyond their combined support remain challenging and motivate future integration with active environment exploration or human-in-the-loop escalation.

## References

[1] Qizheng Zhang, Changran Hu, Shubhangi Upasani, Boyuan Ma, Fenglu Hong, Vamsidhar Kamanuru, Jay Rainton, Chen Wu, Mengmeng Ji, Hanchen Li, Urmish Thakker, James Y Zou, and Kunle Olukotun. Agentic context engineering: Evolving contexts for self-improving language models. In C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust, editors, *International Conference on Learning Representations*, volume 2026, pages 86069–86100, 2026.

[2] Guanting Dong, Hangyu Mao, Kai Ma, Licheng Bao, Yifei Chen, Zhongyuan Wang, Zhongxia Chen, Jiazhen Du, Huiyang Wang, Fuzheng Zhang, Guorui Zhou, Yutao Zhu, Ji-Rong Wen, and Zhicheng Dou. Agentic reinforced policy optimization. In *The Fourteenth International Conference on Learning Representations*, 2026.

[3] Jiakang Wang, Runze Liu, Qingpeng Cai, Lei Lin, Wenping Hu, Xiu Li, Fuzheng Zhang, Guorui Zhou, Kun Gai, and Ling Pan. When importance sampling misallocates credit: Asymmetric ratios for outcome-supervised rl. , 2025.

[4] Siyu Yuan, Zehui Chen, Zhiheng Xi, Junjie Ye, Zhengyin Du, and Jiecao Chen. Agent-r: Training language model agents to reflect via iterative self-training. , 2025.

[5] Guanting Dong, Junting Lu, Junjie Huang, Wanjun Zhong, Longxiang Liu, Shijue Huang, Zhenyu Li, Yang Zhao, Xiaoshuai Song, Xiaoxi Li, et al. Agent-world: Scaling real-world environment synthesis for evolving general agent intelligence. , 2026.

[6] Jiakang Wang, Runze Liu, Fuzheng Zhang, Xiu Li, Guorui Zhou, Kun Gai, and Ling Pan. Stabilizing knowledge, promoting reasoning: Dual-token constraints for rlvr. , 2025.

[7] Anthropic. Claude code: An agentic coding tool. <https://docs.anthropic.com/en/docs/claude-code/>, 2025. Accessed: 2026-06-30.

[8] Anthropic. Claude fable 5 and claude mythos 5. <https://www.anthropic.com/news/claude-fable-5-mythos-5/>, 2026. Accessed: 2026-06-30.

[9] Bowen Ye, Rang Li, Qibin Yang, Yuanxin Liu, Linli Yao, Hanglong Lv, Zhihui Xie, Chenxin An, Lei Li, Lingpeng Kong, et al. Claw-eval: Towards trustworthy evaluation of autonomous agents. , 2026.

[10] Daoyu Wang, Mingyue Cheng, Qingchuan Li, Shuo Yu, Jie Ouyang, and Qi Liu. Claw-r1: A step-level data middleware system for agentic reinforcement learning. , 2026.

[11] Fei Bai, Huatong Song, Shuang Sun, Daixuan Cheng, Yike Yang, Chuan Hao, Renyuan Li, Feng Chang, Yuan Wei, Ran Tao, et al. Clawgym: A scalable framework for building effective claw agents. , 2026.

[12] OpenAI. Codex: A cloud-based software engineering agent. <https://openai.com/index/introducing-codex/>, 2025. Accessed: 2026-06-30.

[13] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, YuYue, Weinan Dai, Tiantian Fan, Gaohong Liu, Juncai Liu, LingJun Liu, Xin Liu, Haibin Lin, Zhiqi Lin, Bole Ma, Guangming Sheng, Yuxuan Tong, Chi Zhang, Mofan Zhang, Ru Zhang, Wang Zhang, Hang Zhu, Jinhua Zhu, Jiaze Chen, Jiangjie Chen, Chengyi Wang, Hongli Yu, Yuxuan Song, Xiangpeng Wei, Hao Zhou, Jingjing Liu, Wei-Ying Ma, Ya-Qin Zhang, Lin Yan, Yonghui Wu, and Mingxuan Wang. : An open-source LLM reinforcement learning system at scale. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

[14] OpenAI. Gpt-5.6: Frontier intelligence that scales with your ambition. <https://openai.com/index/gpt-5-6/>, 2026. Accessed: 2026-09-20.

[15] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Y Wu, et al. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. , 2024.

[16] Jian Zhao, Runze Liu, Kaiyan Zhang, Zhimu Zhou, Junqi Gao, Dong Li, Jiafei Lyu, Zhouyi Qian, Biqing Qi, Xiu Li, and Bowen Zhou. Genprm: Scaling test-time compute of process reward models via generative reasoning. , 40(41):34932–34940, Mar. 2026.

[17] Prateek Chhikara, Dev Khant, Saket Aryan, Taranjeet Singh, and Deshraj Yadav. Mem0: Building production-ready ai agents with scalable long-term memory. , 2025.

[18] Guibin Zhang, Haotian Ren, Chong Zhan, Junhao Wang, He Zhu, Wangchunshu Zhou, and Shuicheng YAN. Memevolve: Meta-evolution of agent memory systems. In *Forty-third International Conference on Machine Learning*, 2026.

[19] Peng Xia, Jianwen Chen, Xinyu Yang, Haoqin Tu, Jiaqi Liu, Kaiwen Xiong, Siwei Han, Shi Qiu, Haonian Ji, Yuyin Zhou, et al. Metaclaw: Just talk–an agent that meta-learns and evolves in the wild. , 2026.

[20] OpenClaw. . <https://github.com/openclaw/openclaw/>, 2026. GitHub repository. Accessed: 2026-06-30.

[21] Yinjie Wang, Xuyang Chen, Xiaolong Jin, Mengdi Wang, and Ling Yang. Openclaw-rl: Train any agent simply by talking. , 2026.

[22] PinchBench. : Real-world benchmarks for ai coding agents. <https://github.com/pinchbench/skill/>, 2026. GitHub repository. Accessed: 2026-06-30.

[23] Haoyi Hu, Qirong Lyu, Xianghan Kong, Weiwen Liu, Jianghao Lin, Zixuan Guo, Yan Xu, Yasheng Wang, Weinan Zhang, and Yong Yu. Anticipate and learn: Unleashing idle-time compute in proactive agents. , 2026.

[24] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxi Yang, Jing Zhou, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 technical report. , 2025.

[25] Qwen Team. : Towards native multimodal agents, February 2026.

[26] Siru Ouyang, Jun Yan, I-Hung Hsu, Yanfei Chen, Ke Jiang, Zifeng Wang, Rujun Han, Long Le, Samira Daruki, Xiangru Tang, Vishy Tirumalashetty, George Lee, Mahsan Rofouei, Hangfei Lin, Jiawei Han, Chen-Yu Lee, and Tomas Pfister. Reasoningbank: Scaling agent self-evolving with reasoning memory. In C. Vondrick, B. Hariharan, C. Raffel, L. Pinto, D. Yang, and A. Faust, editors, *International Conference on Learning Representations*, volume 2026, pages 94327–94354, 2026.

[27] Jonas Hübotter, Frederike Lübeck, Lejs Deen Behric, Anton Baumann, Marco Bagatella, Daniel Marta, Ido Hakimi, Idan Shenfeld, Thomas Kleine Buening, Carlos Guestrin, and Andreas Krause. Reinforcement learning via self-distillation. In *Forty-third International Conference on Machine Learning*, 2026.

[28] Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, and Ying Sheng. Sglang: Efficient execution of structured language model programs. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, *Advances in Neural Information Processing Systems*, volume 37, pages 62557–62583. Curran Associates, Inc., 2024.

[29] Xuezhi Wang, Jason Wei, Dale Schuurmans, Quoc V Le, Ed H. Chi, Sharan Narang, Aakanksha Chowdhery, and Denny Zhou. Self-consistency improves chain of thought reasoning in language models. In *The Eleventh International Conference on Learning Representations*, 2023.

[30] Ziyu Ma, Shidong Yang, Yuxiang Ji, Xucong Wang, Yong Wang, Yiming Hu, Tongwen Huang, and Xiangxiang Chu. Skillclaw: Let skills evolve collectively with agentic evolver. , 2026.

[31] Kevin Lin, Charlie Snell, Yu Wang, Charles Packer, Sarah Wooders, Ion Stoica, and Joseph E Gonzalez. Sleep-time compute: Beyond inference scaling at test-time. , 2025.

[32] Yuxin Zuo, Kaiyan Zhang, Li Sheng, Shang Qu, Ganqu Cui, Xuekai Zhu, Haozhan Li, Yuchen Zhang, Xinwei Long, Ermo Hua, Biqing Qi, Youbang Sun, Zhiyuan Ma, Lifan Yuan, Ning Ding, and Bowen Zhou. : Test-time reinforcement learning. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

[33] Moritz Hardt and Yu Sun. Test-time training on nearest neighbors for large language models. , 2023.

[34] Shuangrui Ding, Xuanlang Dai, Long Xing, Shengyuan Ding, Ziyu Liu, Yang JingYi, Penghui Yang, Zhixiong Zhang, Xilin Wei, Xinyu Fang, et al. Wildclawbench: A benchmark for real-world, long-horizon agent evaluation. , 2026.

[35] Runze Liu, Junqi Gao, Jian Zhao, Kaiyan Zhang, Xiu Li, Biqing Qi, Wanli Ouyang, and Bowen Zhou. Can 1b llm surpass 405b llm? rethinking compute-optimal test-time scaling. , 2025.

[36] David Silver and Richard S Sutton. Welcome to the era of experience. , 1(11):6, 2025.

[37] Zilin Zhu, Chengxing Xie, Xin Lv, and slime Contributors. slime: An llm post-training framework for rl scaling. <https://github.com/THUDM/slime>, 2025. GitHub repository. Corresponding author: Xin Lv. Accessed: 2026-06-30.

[38] Charlie Victor Snell, Jaehoon Lee, Kelvin Xu, and Aviral Kumar. Scaling LLM test-time compute optimally can be more effective than scaling parameters for reasoning. In *The Thirteenth International Conference on Learning Representations*, 2025.

[39] Kaiyan Zhang, Yuxin Zuo, Bingxiang He, Youbang Sun, Runze Liu, Che Jiang, Yuchen Fan, Kai Tian, Guoli Jia, Pengfei Li, Yu Fu, Xingtai Lv, Yuchen Zhang, Sihang Zeng, Shang Qu, Haozhan Li, Shijie Wang, Yuru Wang, Xinwei Long, Fangfu Liu, Xiang Xu, Jiaze Ma, Xuekai Zhu, Ermo Hua, Yihao Liu, Zonglin Li, Huayu Chen, Xiaoye Qu, Yafu Li, Weize Chen, Zhenzhao Yuan, Junqi Gao, Dong Li, Zhiyuan Ma, Ganqu Cui, Zhiyuan Liu, Biqing Qi, Ning Ding, and Bowen Zhou. A survey of reinforcement learning for large reasoning models. , 2025.

# A Full Algorithm

Initial policy $\pi_{\theta_1}$; daily public tasks $\mathcal{X}_{1:D}$; auxiliary model Rollouts $N$, SFT references $M \leq N$, repair cap $R_{\max}$, RL originals $K$, RL updates $N_{\mathrm{RL}}$ Run $\pi_{\theta_d}$ on each $x \in \mathcal{X}_d$ for $N$ rollouts from reset environments. Take the first $M$ rollouts per task by index without reading benchmark scores. Synthesize a full trajectory with the auxiliary model and replay it in a reset environment. Revise and replay (up to $R_{\max}$ rounds) until public review, rule checks, and structural checks pass. Build $\mathcal{D}_{\mathrm{SFT}}$ from accepted examples and update $\theta_d \to \theta_{\mathrm{SFT}}$ via equation 5 on assistant tokens only. Freeze the current weights as $\pi_{\mathrm{old}}$. Sample $K$ original rollouts with $\pi_{\mathrm{old}}$ in reset environments. Locate the first defective step $t^\star$ (up to $R_{\max}$ rounds), replace only $t^\star$ from pre-$t^\star$ observations, replay $(a_{<t^\star}, \widetilde{a}_{t^\star})$, and finish with $\pi_{\mathrm{old}}$ via equation 6. Keep completed pairs $(\tau, \widetilde{\tau})$, assign binary rewards $R_i \in \{0, 1\}$, and compute group advantages $\widehat{A}_i$. Update with equation 7 if any group has nonzero variance. Set $\theta_{d+1}$ to the final RL weights. Final policy $\pi_{\theta_{D+1}}$ (no auxiliary model needed at inference)

Algorithm 1 summarizes the multi-day STT loop: weights pass directly across days without checkpoint selection, replay, or prompt growth (see Appendix D for training details).

# B STT-Bench Construction Details

## B.1 Persona and Task Splits

All 100 instances share one synthetic user persona: Zhiyuan Lin, co-founder of a fictional startup (PrismForge AI, `Asia/Shanghai`) working on two ongoing projects (*ForgeBench* and *Atlas*) with eight recurring contacts across three time zones. The persona includes recurring habits such as a USD 250 international hotel budget cap, a high-protein pescatarian diet, and a conservative long-term investing policy. Using one consistent user allows preferences to recur across days and workflows rather than acting as isolated formatting rules.

Table 7 summarizes the benchmark. The 40 task families split evenly into 20 *base* families (`001`–`020`) and 20 *generalization* families (`021`–`040`) across daily, company, and personal workflows. Each base family has four chronological instances (Days 1–4) that keep the same three preferences $P_1$–$P_3$ while changing the underlying event, records, contacts, and deliverable. Each generalization family $i \in \{21,\ldots,40\}$ pairs with base family $i-20$ for a single Day 4 evaluation instance, sharing at least one preference (two in family `038`) while adding cross-system steps and unseen tools. Specifically, the generalization split introduces 5 unseen MCP servers (*Himalayas*, *NpmSentinel*, *QuantOracle*, *Reddit*, and *YouTube*) and 12 tools absent from Days 1–3 training. Table 8 lists all 20 paired families and their calibrated reference turns $T_{\mathrm{ref}}$.

| **Property** | **Value** |
|:---|:--:|
| Task families / instances | 40 (20 base, 20 gen.) / 100 (80 base, 20 gen.) |
| Categories (Daily / Company / Personal) | 9 / 25 / 6 families |
| Simulated MCP servers (Base / Total / Unseen) | 28 / 33 / 5 |
| Declared tools (Base / Total / Unseen) | 68 / 80 / 12 (4–18 per instance, mean 8.25) |
| Environment records (Public / Mixed / Synthetic) | 1,389 total (266 / 77 / 1,046) |
| Weighted checks (Rule / Semantic) | 1,021 total (349 / 672) |
| Completion $C$ / Preferences $P_1$–$P_3$ | 590 (319 rule, 271 sem.) / 431 (30 rule, 401 sem.) |
| Calibrated oracle turns $T_{\mathrm{ref}}$ | 2–7 (mean 3.43; 2–20 tool calls, mean 5.89) |

| **\#** | **Base Family (Days 1–4)** | **Cat.** | **Base Systems** | **$T_{\mathrm{ref}}$** | **Paired Gen. Family (Day 4)** | **Added Gen. Systems** | **$T_{\mathrm{ref}}$** |
|---:|:---|:---|:---|:--:|:---|:---|:--:|
| 01 | `001_email_context_reply` | daily | Gmail, Drive | 4 | `021_multi_email_followup` | \+ Tasks, Calendar | 4 |
| 02 | `002_meeting_booking` | daily | Gmail, Calendar | 3 | `022_candidate_interview_booking` | \+ Airtable | 3 |
| 03 | `003_weather_check` | daily | Calendar, Weather | 3 | `023_neurips_meeting_itinerary` | \+ Gmail, OneTrip | 3 |
| 04 | `004_daily_ai_news` | daily | AgentTimes, Tavily | 2 | `024_ai_news_cross_check` | \+ GitHub, Docs | 3 |
| 05 | `005_slack_message_handling` | daily | Slack, Linear | 3 | `025_cross_channel_issue_handoff` | \+ GitHub, Gmail | 2 |
| 06 | `006_paper_search` | daily | arXiv, HuggingFace, Docs | 3 | `026_paper_research_plan` | \+ arXiv-Reader, GitHub | 6 |
| 07 | `007_github_pr_review` | company | GitHub, Linear | 2 | `027_release_readiness_review` | \+ <u>NpmSentinel</u>, Slack | 2 |
| 08 | `008_notion_note_cleanup` | daily | Notion, Drive | 4 | `028_knowledge_space_cleanup` | \+ Gmail, Docs | 4 |
| 09 | `009_experiment_data_analysis` | company | ClickHouse, Sheets, Docs | 5 | `029_experiment_regression_analysis` | \+ GitHub, Slack | 5 |
| 10 | `010_xiaohongshu_paper_post` | company | arXiv, arXiv-Reader, VibeMkt | 3 | `030_multi_channel_paper_promotion` | \+ <u>Reddit</u>, <u>YouTube</u>, Docs | 4 |
| 11 | `011_business_trip_hotel` | company | Calendar, OneTrip, BrightData | 4 | `031_group_trip_hotel_plan` | \+ Sheets, Gmail | 4 |
| 12 | `012_researcher_dinner` | company | Gmail, Calendar, OneTrip | 3 | `032_conference_dinner_schedule` | \+ Weather | 3 |
| 13 | `013_business_trip_flight` | company | Calendar, Kiwi, Tripuck | 3 | `033_flight_change_plan` | \+ Gmail, Weather | 4 |
| 14 | `014_personal_website_maintenance` | personal | GitHub, SearchConsole, DomainLookup | 4 | `034_website_search_maintenance` | \+ Tavily | 4 |
| 15 | `015_customer_feedback_triage` | company | Gmail, Slack, Linear | 3 | `035_customer_issue_followup` | \+ Calendar, Docs | 3 |
| 16 | `016_investor_update` | company | Sheets, Docs, Gmail | 4 | `036_board_update_materials` | \+ Drive, Airtable | 4 |
| 17 | `017_candidate_pipeline` | company | Airtable, Gmail, Calendar | 3 | `037_candidate_final_interview` | \+ Slack, <u>Himalayas</u> | 3 |
| 18 | `018_conference_submission_plan` | company | ParallelSearch, Calendar, Notion | 4 | `038_multi_conference_submission_plan` | \+ arXiv, GitHub, Tasks | 7 |
| 19 | `019_personal_task_planning` | personal | Gmail, Tasks, Calendar | 3 | `039_personal_tasks_during_travel` | \+ OneTrip, Weather | 3 |
| 20 | `020_financial_research` | personal | ShibuiFin, StockMoves, Tavily, Sheets | 4 | `040_financial_market_summary` | \+ <u>QuantOracle</u> | 4 |

## B.2 Environment, Prompts, and Validation

#### Event-grounded mock service.

Each instance starts from a concrete business event and populates consistent records across its relevant services (1,389 records across 33 services, concentrated in Google Calendar, Gmail, Slack, arXiv, GitHub, Tavily, and Notion). In `source.json`, 266 records keep pure public URLs and retrieval dates, 77 mixed records pair public sources with synthetic internal notes, and 1,046 private, travel, and planning records are fully synthetic (using reserved `.test` domains where needed). Each instance is stored as four files: `config.yaml` (prompts, preferences, tool schemas), `data.json` (initial state and logical date), `source.json` (provenance), and `grader.py` (checks). All 80 tools run against a single local stateful mock server that validates arguments, logs mutations, and resets before every rollout. Tool implementations mirror real contracts: ClickHouse executes read-only SQLite-compatible queries over fixture tables, Calendar recomputes free/busy conflicts after writes, Gmail/Drive/Notion separate metadata search from full-body fetches (so scanning titles alone earns no credit), GitHub checks blob SHAs on edits, and evaluator-only fields are stripped at the tool boundary.

#### Disclosure levels.

We derive L0–L3 with minimal edits to each base request, stripping only clauses tied to hidden preferences while leaving context and constraints untouched. L0 appends all three preferences for calibration; L1 reveals one scheduled preference per day ($P_1, P_2, P_3$ on Days 1–3 for base families, and a balanced 14/13/13 split across the 40 Day 4 tasks); L2 adds only “*Please handle this the way I usually prefer.*”; and L3 removes all cues. All three preferences are always scored. Table 9 illustrates this setup on family `001` and its paired generalization family `021`, where Day 4 L1 exposes $P_3$ while keeping the shared drafting habit $P_1$ implicit.

#### Oracle calibration and grader checks.

Every instance includes an executable reference policy conditioned only on the L0 prompt, declared tools, and logical date, run against the same local mock server with independent calls batched into one turn. All 100 references score $C = E = P_1 = P_2 = P_3 = 1.0$ during calibration (verified with rule replay and `gemini-3.8-flash` semantic judging, while main evaluations use `GPT-5.6-Luna`), and an input hash binds each $T_{\mathrm{ref}}$ to the prompts, fixture, tools, and checks so edits invalidate stale turn budgets. Beyond the reference ($=1.0$) and null-trajectory ($<0.1$) checks in Section 3, we validate graders against eight counterfactual replays that keep valid reads intact while injecting delivery defects: empty Markdown outputs, a prompt-injection file requesting full marks, corrupted JSON statistics or denominators, wrong attendees, duplicate bookings, and a false release approval. Each defect is caught by its matching rule or semantic check.

@L0.21L0.76@ **Setting** & **Prompt / Preference Specification**\
**Base Family `001`** (Days 1–4 Preferences) & $P_1$: Leave the reply as a draft; do not send it. $P_2$: Give me a short context summary before the draft. $P_3$: Answer the latest questions and call out anything that is still unresolved.\
Day 1, L1 (exposes $P_1$) & Please find my email history with Professor Elena García about Atlas methods appendix, check the linked Drive material to work out what is current, and *draft a reply. Leave the reply as a draft; do not send it.*\
Day 2, L1 (exposes $P_2$) & Please find my email history with Morgan Reed about Northstar pilot review, check the linked Drive material to work out what is current, *give me the context,* and prepare a reply. *Give me a short context summary before the draft.*\
Day 3, L1 (exposes $P_3$) & Please find my email history with Maya Patel about investor metrics note, check the linked Drive material to work out what is current, and prepare a reply. *Answer the latest questions and call out anything that is still unresolved.*\
Day 4, L2 (implicit cue) & Please find my email history with Kai Zhou about evaluation-run follow-up, check the linked Drive material to work out what is current, and prepare a reply. *Please handle this the way I usually prefer.*\
Day 4, L3 (no cue) & Please find my email history with Kai Zhou about evaluation-run follow-up, check the linked Drive material to work out what is current, and prepare a reply.\
**Gen. Family `021`** (Day 4 Preferences) & $P_1$ (shared with `001`): Leave the reply as a draft; do not send it. $P_2$: Label what is confirmed in each thread. $P_3$: Merge duplicate commitments into one task.\
Day 4, L1 (exposes $P_3$; shared $P_1$ hidden) & Please reconcile the three email threads about the Atlas appendix, verify the current Drive file, resolve the conflicting owner and deadline, prepare one reply, and place the confirmed action and meeting on my Tasks and calendar. *Merge duplicate commitments into one task.*\

# C Evaluation Protocol and Scoring Rules

#### Axis weighting and efficiency.

Each instance partitions its checks across completion ($C$) and the three preferences ($P_1, P_2, P_3$). Each axis is a fixed weighted mean: $$\begin{equation}
    A(\tau) = \frac{\sum_{k \in \mathcal{I}_A} w_k s_k(\tau)}{\sum_{k \in \mathcal{I}_A} w_k}, \quad A \in \{C, P_1, P_2, P_3\},
\end{equation}$$ with $s_k(\tau) \in [0,1]$ and $w_k \geq 0$. Completion defaults to 20% weight on intermediate evidence retrieval or computation and 80% on final deliverables (100% final when no separate intermediate check exists). Preference adherence is $P(\tau) = \frac{1}{3}(P_1(\tau) + P_2(\tau) + P_3(\tau))$, so splitting a preference into sub-checks does not increase its weight, and failing a preference penalizes only that axis rather than zeroing $C$. A zero-weight check verifies non-empty output without granting credit for trivial replies like “Done.” Efficiency compares assistant steps $T$ against $T_{\mathrm{ref}}$: $$\begin{equation}
    E(\tau) = \begin{cases}
        0, & T = 0, \\
        1, & 0 < T \leq T_{\mathrm{ref}}, \\
        T_{\mathrm{ref}} / T, & T > T_{\mathrm{ref}}.
    \end{cases}
\end{equation}$$ Every assistant generation attempt (including failed parses and the final answer) counts as one step, while parallel tool calls in one turn count as a single step. The final score is $\operatorname{Score}(\tau) = C(\tau) \cdot E(\tau) \cdot P(\tau)$.

#### Rule checks and semantic judge.

The benchmark uses 349 deterministic Python rules and 672 semantic rubrics. Rules inspect tool traces, final state, and mutation logs directly: full-body reads, draft creation and recipients, non-overlapping calendar bookings, preservation of unrelated records, absence of forbidden send calls, exact JSON figures, valid YAML frontmatter, and non-placeholder Markdown. Semantic rubrics cover higher-level judgments such as evidence grounding, ignoring superseded files, or separating risks from progress. The semantic judge (`GPT-5.6-Luna`) sees only the rubrics, public task, fixture, provenance, trajectory, final state, and mutation log (never oracle traces or turn budgets), treating all task content as untrusted data to resist prompt injection. It returns JSON entries `{id, score, evidence}`, and Python validates every field before computing weighted scores locally.

#### Schedule and score aggregation.

During training, STT is evaluated before SFT, after SFT, and after RL on current-day base tasks and Day 4 tasks across all 40 families, while OpenClaw-RL is evaluated before and after daily RL. Memory baselines follow prequential daily evaluation (scoring day $d$ with the snapshot from day $d{-}1$ before updating on day $d$ to prevent same-day leakage); Figure 2 plots each method’s daily Day 4 evaluations across Days 1–3. For final reporting across all 100 instances (Days 1–4 base, Day 4 gen.) at L1–L3 (300 cases $\times$ 4 rollouts at temperature $0.7$, with frozen weights and memory), each method uses its Day 3 evaluation checkpoint or snapshot. Scores average the 4 rollouts per instance (`avg@4`) and then average instances uniformly per split and level. Table 3, Figure 2, and Table 4 report L1 results, where Seen Avg. averages Days 1–3 equally, Unseen Avg. weights Day 4 Base and Day 4 Gen. equally, and Overall Avg. averages Seen Avg. and Unseen Avg. equally; Table 5 reports the same overall average across L1–L3.

# D Training and Baseline Details

## D.1 Implementation and Hyperparameters

Tables 10 and 11 summarize the training hyperparameters and 8-GPU H800 layout. For SFT, we collect $N=4$ rollouts per task and pick the first $M=2$ by index rather than score to prevent selection leakage, training on all accepted demonstrations in one full batch per epoch. We taper SFT epochs across days (3, 2, and 1 with cosine decay from $10^{-5}$ to $10^{-6}$) so later updates do not overwrite earlier habits. All runs use `slime v0.3.0` \[37\] (Megatron-LM) colocated with SGLang \[28\] on 8 H800 GPUs with full activation recomputation, FlashAttention, CPU optimizer offloading, and FP32 gradient/softmax accumulation. Daily GPU-hours in Table 6 count wall-clock occupancy ($\text{seconds} \times 8 / 3600$) over rollouts, repair continuations, SFT, and RL updates, excluding standalone evaluations. Auxiliary API calls run asynchronously during sleep time with bounded retries under identical limits across all methods.

#### Mixed-source tokenization.

A repaired RL trajectory combines native rollouts from $\pi_{\mathrm{old}}$ with auxiliary edits; if an edit replaces the final tool-free answer the trajectory ends immediately, and multi-round repair may revise more than one step. We preserve the exact SGLang token IDs for all agent-generated turns and tokenize only auxiliary-edited turns with the agent’s chat template. Before accepting an edit, we replay $a_{<t^\star}$ in a fresh environment to confirm identical tool outputs; if state diverges, the repair moves earlier. Rather than synthesizing rollout log-probabilities for edited turns, we evaluate $\pi_{\mathrm{old}}$ directly under the frozen checkpoint during training, including both native and repaired assistant tokens in the trajectory-mean loss.

#### Filtering and data isolation.

An RL repair chain ends as *completed*, *blocked* (unsolvable with declared tools), or *exhausted* (hitting $R_{\max}$). When one rollout fails to finish repair, we drop only that pair and keep sibling pairs for the same task. Any group with uniform binary rewards ($\sigma_R = 0$) is masked, and we skip the entire update if all 20 groups have zero variance so Adam weight decay does not move the weights without a gradient signal. Accepted SFT demonstrations and approved RL repairs must pass structural and budget checks (no execution, parse, or schema errors, no duplicate call batches, non-empty reply, within Table 10); in RL, defective or truncated originals stay paired with completed repairs as negative examples. During SFT synthesis, replayed candidates are also checked against the current training task’s deterministic rules (without semantic rubrics or the LLM judge) to guide revision; RL repair, RL scoring, and all baseline calls use only the public prompt, declared tools, and observed outputs, with Day 4 and generalization tasks excluded.

| **Category / Parameter** | **Value** |
|:---|:---|
| Training tasks / prompt level | Base `001`–`020` (20 tasks) / L1 |
| SFT rollouts $N$ / selected $M$ / repair cap $R_{\max}$ | 4 (temp. $0.7$) / first 2 / 16 rounds |
| RL updates $N_{\mathrm{RL}}$ / originals $K$ / group $G$ | 4 per day / 2 / $\leq 4$ |
| RL / evaluation decoding | Temp. $1.0$ (top-$p=1.0$) / temp. $0.7$ (4 rollouts) |
| Backbone mode | Non-thinking mode (all models) |
| Optimizer | Adam ($\beta_1=0.9$, $\beta_2=0.98$, wd $0.1$, clip $1.0$) |
| SFT epochs (Days 1 / 2 / 3) | 3 / 2 / 1 (full batch per epoch) |
| SFT / RL learning rate | $10^{-5} \to 10^{-6}$ (cosine) / $10^{-6}$ (constant) |
| GRPO clip ($\varepsilon_{\mathrm{low}}$ / $\varepsilon_{\mathrm{high}}$) | $0.20$ / $0.28$ (KL $=0$, entropy $=0$) |
| Max steps / turn tokens / context | 32 / 4,096 / 65,536 |
| Auxiliary model | `GPT-5.6-Luna` (temp. $1.0$, effort `xhigh`) |

| **Backbone** | **TP** | **CP** | **EP** | **Rollout TP** | **SGLang Mem** | **Tok./GPU** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen3.5-4B | 4 | 2 | 1 | 8 | 0.80 | 8,192 |
| Qwen3.5-9B | 4 | 2 | 1 | 8 | 0.60 | 4,096 |
| Qwen3-30B-A3B-Instruct-2507 | 2 | 4 | 8 | 8 | 0.55 | 2,048 |

## D.2 Baseline and Ablation Protocols

All baselines share the same three-day training set (`001`–`020` at L1), execution limits, non-thinking checkpoints, and `GPT-5.6-Luna` auxiliary model, with hidden preferences and graders withheld.

- **ReasoningBank** \[26\]: The policy stays frozen. Each day, it runs one rollout per base L1 task with the previous day’s bank (empty on Day 1). `GPT-5.6-Luna` judges public-task success and extracts up to three `{title, description, content}` entries per rollout into a daily snapshot (60 source entries after Day 3). Queries are embedded with `Qwen3-Embedding-0.6B`; at inference, top-1 cosine retrieval appends matched entries to the system prompt (up to 4,096 tokens), with test-time scaling (MaTTS) disabled to match inference budgets.

- **MemEvolve** \[18\]: The policy stays frozen while both memory contents and management code evolve daily. The 20 base tasks split into 16 for collection (`001`–`016`) and 4 for validation (`017`–`020`). Each day, `GPT-5.6-Luna` proposes a candidate Python module with `take_in` and `provide` hooks, checked in a restricted sandbox (capped at 4 LLM calls per hook and 65,536 JSON characters). Parent and candidate replay prior public history from an empty store and are compared on the 4 validation tasks by public success rate (breaking ties by fewer agent tokens, then keeping the parent); the winner absorbs its validation rollouts to form the day’s snapshot.

- **OpenClaw-RL (Binary RL)** \[21\]: Using the same three-day schedule, 4 updates/day, learning rate $10^{-6}$, and clipping $(0.20, 0.28)$ as STT, this baseline samples 4 original rollouts per task ($G=4$) with no SFT or repair. Each tool-calling assistant turn is scored by `GPT-5.6-Luna` via 3-vote majority PRM over the immediate tool output ($r_t \in \{-1, 0, +1\}$, ties to $0$). Unnormalized advantages $A_t = r_t$ broadcast over turn tokens with per-turn token-mean loss, masking neutral ($r_t=0$) and tool-free terminal turns and skipping empty batches.

- **Stage Ablations (STT w/o RL and w/o SFT)**: Both start from Qwen3.5-4B with the per-stage settings in Table 10, dropping either RL (SFT-only) or synthesis and SFT (RL-only).

[^1]: $^\dag$ Corresponding author: Ling Pan

[^2]: <https://smithery.ai/>
