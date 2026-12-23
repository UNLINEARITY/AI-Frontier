---
id: ubtech:thinker-rsi
title: Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot
source_url: https://arxiv.org/abs/2612.18668v4
source_sha256: 896e549ec50a0bd41bc138e04f4428c3d1d2ee0e14cc3eed330a55c4199d348a
arxiv_id: 2612.18668
arxiv_version: v4
arxiv_eprint_sha256: eab9752dbd835d04cab1fee24b5e5b88cadba02b5ef492f307c69285e8053208
arxiv_main_tex: main.tex
---
# Thinker-RSI: A Self-Improving Agentic Harness for Humanoid Robot

Thinker Team, UBTECH

**Abstract**

Building autonomous humanoid robots requires not only diverse motor skills but also the ability to reason, coordinate, and improve through experience. We introduce **Thinker-RSI**, a self-improving agentic robot harness that unifies high-level reasoning, skill orchestration, and real-time control for tabletop manipulation and whole-body loco-manipulation.

**Thinker-RSI** adopts a three-system architecture, integrating a reasoning agent (S2), a heterogeneous skill library (S1), and a real-time control system (S0). By combining vision-language-action models, world-action models, geometry-conditioned motion generation, and direct inverse kinematics, Thinker-RSI enables predictive action review, geometry-grounded motion planning, and closed-loop execution. At its core is a dual-loop recursive self-improvement mechanism: Harness RSI refines task strategies, skill orchestration, and recovery behaviors through accumulated experience, while Policy RSI improves the underlying models through learning from execution feedback.

We evaluate Thinker-RSI across multiple simulation benchmarks, including RoboDojo, RoboColiseum, and DexJoCo, as well as real-world tasks on UBTECH robots. On RoboDojo tasks, dual-loop RSI improves the success rate from 60% to 90%, while reducing token consumption and reasoning calls by 58.6% and 23.4%, respectively. In real-world experiments, iterative system refinement achieves reductions of up to 96% in token consumption, and 88% in task completion time. These results demonstrate the effectiveness of Thinker-RSI in skill orchestration, adaptive execution, and experience-driven improvement, paving the way toward general-purpose humanoid robots capable of continuous self-improvement.

[ <span class="sans-serif">**Project Page:**</span><span style="color: 92352F">`https://thinkercosmos.ubtrobot.com/thinker-rsi/`</span>](https://thinkercosmos.ubtrobot.com/thinker-rsi/)

# 1 Introduction

Recent work on *robot-use agents* has focused largely on simulation benchmarks and tabletop manipulation with robotic arms \[1, 2, 3, 4\]. Long-horizon execution with agents such as GPT-6-Astra can require repeated model calls and substantial token budgets, while retaining task-relevant information across extended interactions remains challenging \[5\]. We introduce **Thinker-RSI**, a unified harness for upper-body manipulation and whole-body loco-manipulation. A central question is how an agent can judge whether a proposed action will establish the physical conditions needed by the next skill, then use the observed outcome to improve future decisions.

![](images/597780c6f0a07be747abf4148b364acfb366847b19bf72738e0d3e034e8dd968.webp)

Figure 1: Thinker-RSI architecture and feedback loops. S2 invokes and reviews S1 skills, while S0 executes approved commands and returns measured feedback. Harness RSI updates reusable experience in HMR; Policy RSI uses execution data to train action-generation and world-prediction models.

Much of the quantitative evidence for Astra-based robot-use agents comes from simulated arm-manipulation benchmarks. Early RoboDojo evaluations \[6\] found that GPT-6-Astra could interpret task goals and recover from some errors, with lower reliability on tasks requiring precise, dynamic, or coordinated bimanual control. JustRUA \[7\] showed that retaining the full episode history, limiting motion duration, and providing scene geometry improve performance on simulated RoboDojo tasks. PhysEvo \[8\] extended evaluation to physical robot arms by revising tools and skills from execution feedback. These results leave open how to sustain effective decisions over longer interactions under practical token and latency budgets and how to coordinate manipulation with humanoid locomotion in the real world \[5\]. In parallel, motion-based systems have expanded the scope of humanoid execution. HALO \[9\] composes navigation, posture transitions, and interactions such as pushing boxes through vision-conditioned motion generation and tracking. ATLAS \[10\] edits human motion references and corrects end-effector tracking online, supporting tasks such as object pickup, cabinet opening, and force-controlled contact. The evaluated tasks provide limited evidence for dexterous hand manipulation, such as regrasping or adjusting an object within the hand. For both systems, manipulation precision on tasks requiring tight alignment or fine control of finger contacts remains underexplored. This motivates a unified harness that coordinates whole-body motion with specialized policies for precise, contact-rich manipulation.

**Thinker-RSI** is a unified whole-body harness for humanoid robots. It integrates upper-body manipulation and whole-body loco-manipulation through a shared interface for skill invocation, review, and execution feedback. The reasoning agent (S2) evaluates candidate actions or motion references from the skill library (S1) against the current subgoal. The real-time controller (S0) executes the approved output, and the agent verifies progress from new observations. As shown in Figure 1, we organize the S1 skill library into three groups. For *fine manipulation*, vision-language-action (VLA) policies propose actions and world action models (WAMs) predict their effects. *Whole-body motion skills* use learned policies and motion generators to coordinate locomotion and manipulation. *Perception and geometry tools* combine segmentation with SAM 3 \[11\] and depth information to localize targets and specify end-effector poses. A proposed trajectory specifies how the robot would move, but a handoff also depends on how the object responds. In *Action-to-Video* (A2V) mode, Thinker-WM \[12\] predicts scene changes for each proposal so that S2 can decide which action sequence to execute and how far to proceed. After execution, *Historical Memory Reuse* (HMR) distills measured outcomes into checks and recovery strategies for subsequent episodes. The same records provide training examples for the VLA and WAM. On two RoboDojo tasks, the combined updates raise success from 60% to 90%. On the Cruzr S2, token usage, reasoning calls, and completion time fall by approximately 96%, 83%, and 88%, respectively, between the first and last development iterations.

The main contributions of this work are:

- **A unified agentic harness for humanoid intelligence.** We unify upper-body manipulation and whole-body loco-manipulation within a shared architecture that integrates VLA, WAM, Whole-Body VLA, geometry-grounded motion generation, and real-time control, enabling coordinated locomotion and manipulation, adaptive skill orchestration, and feedback-driven recovery.

- **Compact execution context and predictive action review.** Historical Memory Reuse (HMR) retrieves task-relevant frames and distilled guidance to limit the amount of history in the agent’s context. Action-to-Video (A2V) forecasts guide the selection of a candidate and its execution horizon.

- **Geometry-grounded text-to-motion.** The reach requirements of the next manipulation constrain the approach distance, heading, and pelvis height used for language-guided motion generation.

- **Dual-loop Recursive Self-Improvement.** Two loops use shared execution records to improve the agent and its skill models across episodes. Harness RSI refines verification criteria and recovery strategies. Policy RSI uses verified subtask segments to train the VLA and pairs executed actions with subsequent observations to train the WAM.

# 2 Related Work

## 2.1 Robot-Use Agents and Recursive Self-Improvement

Robot-use agents couple vision-language reasoning with robot perception and control through a harness. JustRUA \[7\] studies how episode history, action duration, and scene geometry affect direct robot control with GPT-6-Astra. X-Harness \[2\] examines how policy code and perception tools can coordinate frozen VLA and WAM policies, while Fast-RUA \[13\] combines dedicated 3D perception tools with post-training for concise reasoning to reduce decision latency. Execution feedback also supports recursive self-improvement (RSI), with different systems updating different parts of the agent. Harness VLA \[3\] reuses execution traces and recovery rules to improve the orchestration of frozen skills, and PhysEvo \[8\] uses execution outcomes to revise tools and skills while keeping model weights fixed. AdaRSI \[14\] trains a specialist VLA for subtasks that remain unreliable after attempts to improve skill invocation. SenseNova-RoboRSI \[15\] alternates harness revisions with post-training of the reasoning model on interaction traces collected using the revised tools. Thinker-RSI uses shared execution records to update the agent’s verification and recovery memory, train the VLA on verified subtask segments, and train the WAM on executed actions paired with their observed outcomes.

## 2.2 Vision-Language-Action and World Action Models

Vision-language-action (VLA) models learn robot control from observations, language instructions, and demonstrations. OpenVLA \[16\] transfers pretrained vision-language representations to robot control through training on cross-embodiment demonstrations. $\pi_{0.5}$ \[17\] co-trains on heterogeneous data and combines semantic subtask prediction with continuous action chunks to support manipulation in unseen environments. Harness VLA \[3\] illustrates how an agent can invoke a pretrained VLA as a skill for contact-rich manipulation in a hierarchical system. World action models (WAMs) use future observations as an additional source of supervision for robot control. DreamZero \[18\] jointly models future video and robot actions by adapting a pretrained video diffusion model. LingBot-VA 2.0 \[19\] trains a causal video-action model from scratch and predicts future latents in parallel with action execution. Motubrain 2.0 \[20\] uses a four-stream architecture for text, video, action, and 3D geometry, and exposes the pretrained WAM as a manipulation skill within an agentic harness. GR00T 2 \[21\] jointly predicts future video and robot actions in a diffusion transformer. Its agentic control system invokes the WAM for contact-rich manipulation and uses a reasoning model to monitor progress and coordinate recovery.

The role of future prediction at inference depends on how the model is used. Fast-WAM \[22\] retains video prediction during training and omits future video generation at test time, finding that action performance remains competitive in its evaluated settings. GR00T 2 Turbo \[21\] retains joint video-action prediction and reduces its cost through a more compact video representation, enabling onboard whole-body control with SONIC on a Unitree G1. DreamDojo \[23\] demonstrates how action-conditioned forecasts can support policy evaluation and model-based planning.

## 2.3 Whole-Body Locomotion and Loco-Manipulation

Generative motion models provide whole-body references that can be adapted to new instructions and spatial constraints. TextOp \[24\] generates short kinematic references from streaming language instructions and executes them with a learned humanoid tracker. Kimodo \[25\] and ARDY \[26\] support both language and explicit kinematic constraints, such as root waypoints and body keyframes. ARDY generates motion autoregressively to accommodate new instructions and constraints during execution. MotionBricks \[27\] combines a modular latent generator with keyframe-based primitives for navigation and object interaction, and demonstrates real-time whole-body control on Unitree G1. Retargeting and tracking address complementary parts of physical execution. General Motion Retargeting (GMR) \[28\] maps human motion to the robot’s morphology, and SONIC \[29\] uses a learned policy to track whole-body references.

Beyond motion tracking, WholeBodyVLA \[30\] learns from action-free egocentric video and produces upper-body joint targets and locomotion commands for a lower-body controller. HALO \[9\] combines task orchestration with vision-conditioned motion generation and depth-informed tracking to compose navigation, posture transitions, and object interactions such as box pushing. ATLAS \[10\] derives motion references from a human demonstration video, aligns the interaction phases with target geometry, and applies online corrections to reduce tracking error during tasks such as floor pickup and cabinet opening. For tasks that require a transition from locomotion to precise manipulation, the approach must end in a maintainable stance that places the target within the arm’s workspace.

# 3 The RSI Framework

## 3.1 Overview of the Harness Architecture

Thinker-RSI is a unified harness for upper-body manipulation and whole-body loco-manipulation. As illustrated in Figure 1, the architecture comprises three interacting systems. The **reasoning agent (S2)** interprets language instructions, decomposes long-horizon tasks into subgoals, and selects appropriate skills from the **skill library (S1)**. Given the current subgoal and observations, S1 generates candidate actions and visual predictions for manipulation, or motion references and geometric information for whole-body loco-manipulation. S2 evaluates these proposals against the current subgoal and physical constraints, determines which actions to execute and how far to proceed, or requests revised proposals from S1. The **real-time control system (S0)** executes the action sequences or tracks the motion references approved by S2. Based on subsequent observations and execution feedback, S2 verifies task progress and decides whether to continue execution, revise the plan, initiate recovery, or advance to the next subgoal.

Execution records support two coupled loops of recursive self-improvement. *Harness RSI* uses Historical Memory Reuse (HMR) to retain relevant visual evidence and refine guidance for skill selection, progress verification, and failure recovery. *Policy RSI* uses verified action segments to train the VLA and executed actions paired with subsequent observations to train the WAM. The updated memory and models guide later episodes, whose outcomes provide further evidence for improvement.

## 3.2 Harness RSI via Historical Memory Reuse

Historical Memory Reuse (HMR) enables Thinker-RSI to improve agent decision-making by transforming execution experience into reusable knowledge and multimodal demonstrations. During execution, S2 retrieves relevant experience to guide subtask planning, action review, and progress verification. Across episodes, execution records provide evidence for refining existing strategies and enriching the historical reference library. Figure 2 illustrates the workflow of memory retrieval and refinement within Harness RSI.

![](images/7c3c747bc3f9268fc3c1a0ffda9d752c3b3ec1e1307c9ed5faf23c61bb8097f8.webp)

Figure 2: Historical Memory Reuse in Harness RSI. S2 retrieves relevant experience to guide execution and verify progress. After each episode, S2 reviews execution records and proposes memory revisions. Validated revisions are carried into the next RSI round.

#### Memory Organization.

HMR organizes execution experience into three complementary categories. (i) *Task-specific experience* captures strategies and verification criteria associated with individual tasks and execution phases. Each entry specifies observable triggering conditions, recommended actions, expected outcomes, and recovery procedures. For example, in bowl stacking, the agent verifies that two bowls are stably nested before attempting to grasp the next bowl. (ii) *General experience* consolidates transferable manipulation principles supported by execution evidence across multiple tasks. A representative example is verifying grasp stability through a short lifting motion before initiating transport, a strategy applicable to both bowl stacking and ball pouring. (iii) *Verified successful subtask segments* preserve multimodal demonstrations of successful interactions, providing S2 with concrete references for intermediate configurations, action sequences, and their physical consequences. Each memory entry retains references to its supporting execution records, enabling subsequent retrieval, verification, and refinement.

#### Verified Successful Subtask Segments.

A central component of HMR is the construction of a growing library of successful subtask demonstrations. Although an episode may ultimately succeed, its execution trajectory can contain unsuccessful attempts, corrective actions, and intermediate recoveries. We therefore perform verification at both the episode and subtask levels. For RoboDojo, we first collect trajectories satisfying the native task success criterion. Each trajectory is then organized into semantically meaningful execution phases according to subtask instructions, agent decisions, and measured state transitions. For instance, a ball-pouring episode can be decomposed into grasping, handoff, transport, pouring, upright recovery, placement, and return-to-home phases. For each segment, we align the decisions made by S2 with the actions executed by S0 and the corresponding measured observations. Representative keyframes capture the initial configuration, intermediate interaction, and resulting physical state. A segment is retained as a successful demonstration when the observed outcome satisfies the intended subtask objective. For operations requiring sustained physical conditions, verification extends to subsequent observations. In a bimanual handoff, for example, successful transfer requires evidence that the receiving gripper independently retains the object after the original gripper withdraws and transport begins. We represent each subtask segment as $$\begin{equation}
    \mathcal{S}_i = \bigl(g_i,\,\mathcal{K}_i,\,\mathcal{A}_i,\,\mathcal{F}_i,\,\mathcal{P}_i\bigr),
\end{equation}$$ where $g_i$ denotes the subtask specification, $\mathcal{K}_i$ contains representative visual keyframes, $\mathcal{A}_i$ records the executed action sequence, and $\mathcal{F}_i$ captures execution feedback and outcome evidence. The provenance information $\mathcal{P}_i$ identifies the source episode, layout, decision indices, and corresponding control steps. Complete execution trajectories remain in the underlying archive, while a lightweight index organizes historical segments by task, execution phase, and source layout for efficient retrieval.

#### Cross-Episode Retrieval and Reuse.

During execution, the agent identifies the current manipulation phase from the active subtask, recent execution history, and measured state transitions. It retrieves relevant task-specific and general experience according to the current context. S2 can additionally query historical execution segments using the subtask phase and observable scene cues to inspect previous decisions, executed actions, and subsequent outcomes. For visual subtask guidance, the agent retrieves representative keyframes from a matching layout or a designated alternative when a same-layout reference is unavailable. These historical observations are presented alongside current multi-view observations, providing S2 with visual references for interaction sequences and intermediate object configurations.

Figure 3 illustrates cross-layout memory reuse in ball pouring. A successful transport segment from a previous episode captures the progression of a right-arm cup transport through three representative keyframes. In a subsequent episode with a different object configuration, S2 combines these historical references with current head and wrist observations. Based on the observed grasp configuration, S2 specifies a left-arm transport subtask and identifies the cup and vase locations in the current scene. Historical experience thus informs the intended interaction sequence, while current observations determine the active arm, spatial targets, and execution parameters. S2 subsequently reviews candidate actions using current observations and action-conditioned world predictions.

![](images/2f325eaa844206201c51d93ca6f3b9a7e90b32f955ebf61fee7142ce6e95b573.webp)

Figure 3: **Cross-layout reuse of verified successful subtask segments.** (A) Representative keyframes from a successful ball-pouring episode are indexed by execution phase. (B) S2 combines the retrieved transport keyframes with current multi-view observations to generate a subtask instruction and spatial guidance adapted to the current scene.

#### Memory Evolution and Validation.

Harness RSI progressively updates the three categories of memory through episode-level review. After each development episode, S2 examines critical decisions, executed actions, and measured outcomes to identify effective behaviors, recurring failure modes, and opportunities for refinement. Let $\mathcal{C}_r$ denote the set of candidate segments extracted from successful development episodes in round $r$. For a subtask $g_i$, the binary verification function $V_{g_i}(\mathcal{A}_i,\mathcal{F}_i)$ equals one if the execution record confirms that the actions were carried out and the measured outcome satisfies the subtask’s completion criteria, and zero otherwise. We update the library of verified segments $\mathcal{M}^{\mathrm{seg}}_r$ according to $$\begin{equation}
    \mathcal{M}^{\mathrm{seg}}_{r+1}
    = \mathcal{M}^{\mathrm{seg}}_r \cup
    \bigl\{\mathcal{S}_i \in \mathcal{C}_r \mid V_{g_i}(\mathcal{A}_i,\mathcal{F}_i) = 1\bigr\}.
\end{equation}$$ The updated index makes newly verified segments available to subsequent RSI rounds, expanding coverage of execution phases, object configurations, and interaction patterns. In parallel, task-specific strategies are added, revised, or retired according to accumulated execution evidence. New strategies are initially maintained as candidates and evaluated independently of their originating episodes. For manipulation, acceptance requires supporting evidence from at least two distinct development layouts, more supporting than contradicting outcomes, and no unresolved disputes. Strategies whose applicability conditions or recommended actions change undergo renewed validation. Recurring principles supported by evidence from at least two distinct tasks are further reviewed and consolidated into general experience. Memory revisions take effect between episodes, and each evaluation batch uses a fixed memory version to ensure consistent comparisons.

Through this process, Harness RSI progressively improves how S2 interprets observations, coordinates skills, and verifies execution outcomes. The same execution records also provide supervision for improving the underlying S1 models through Policy RSI, as described in Section 3.3.

## 3.3 Manipulation and Policy RSI

Figure 4 illustrates the two RSI loops for gripper and dexterous-hand manipulation. The harness compares predicted action outcomes before execution and uses measured outcomes to improve its memory and models.

![](images/12e3daf5ad4d1e747c6701822d5c62910681568ee021b03f2c6eaf6b91daf638.webp)

Figure 4: RSI loops for robotic manipulation. (A) Within a task, S2 reviews action-conditioned forecasts and uses measured execution feedback to assess progress. (B) Across tasks, Harness RSI uses execution records to update HMR memory, and Policy RSI curates training data from those records to update the VLA and WAM.

### 3.3.1 Action-Conditioned Prediction and Review

At a review point $t$, the VLA receives the current observation $o_t$ and the task or subtask instruction. It proposes $K$ action sequences $A_t^{(k)}$, each containing $H$ commands. Here $t$ indexes robot action steps; S2 is invoked at review points rather than at every control cycle. After action preprocessing, Thinker-WM \[12\] predicts each candidate’s consequences in Action-to-Video (A2V) mode: $$\begin{equation}
    \widehat{O}_t^{(k)}=W_\phi\bigl(o_t,A_t^{(k)}\bigr),
    \qquad k=1,\ldots,K,
\end{equation}$$ where $\phi$ denotes the WAM parameters. The forecast starts from the current camera observation and contains future RGB frames and, when enabled, depth predictions. S2 compares the forecasts using the current instruction, subgoal, measured observations, and HMR context, collectively denoted by $c_t$. When approving execution, it selects both a candidate $k_t$ and a prefix length $\ell_t$: $$\begin{equation}
    (k_t,\ell_t)=\operatorname{Review}\!\left(
        c_t,\{(A_t^{(k)},\widehat{O}_t^{(k)})\}_{k=1}^{K}\right),
    \qquad 1\leq\ell_t\leq H.
\end{equation}$$

Selecting the prefix allows S2 to request fresh observations before a consequential event, such as release, or execute a longer segment when the forecast supports continued progress. If no candidate is suitable, S2 requests new proposals, revises a candidate and obtains a new forecast, or invokes another skill.

![](images/8a57c37c7249a842cdfcd312062516db5f2c6950c16f2f0b875cd10bb68eed6b.webp)

Figure 5: **Predictive action review in RoboDojo.** Three candidates share the measured observation at step 264. Thinker-WM forecasts head and wrist RGB-D views at offsets 8, 22, and 24. S2 selects <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>A</mi><mi>t</mi><mrow><mo stretchy="false" form="prefix">(</mo><mn>2</mn><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><annotation encoding="application/x-tex">A_t^{(2)}</annotation></semantics></math> and approves all 24 commands; the resulting measured observation at step 288 supports the next review.

S0 executes the approved prefix and returns measured observations. S2 checks subgoal progress and the expected outcome before continuing or recovering. The record retains only commands actually executed, including any interrupted prefix, paired with their measured consequences. In Figure 5, the wrist-view forecasts distinguish different release motions; S2 selects gradual release and verifies the resulting placement before withdrawal.

### 3.3.2 Policy RSI from Execution Feedback

Figure 6 illustrates how the two RSI loops use the same execution records. Harness RSI refines how S2 evaluates and recovers from failures. Policy RSI uses verified recoveries to improve VLA action proposals and measured outcomes to improve WAM predictions.

#### Recovery Segment Selection.

When a skill fails to complete a subtask, S2 takes over from the current state and guides corrective actions. A recovery segment comprises the actions S0 executes from takeover to completion and the corresponding observations. S2 verifies success against the subtask’s physical completion criteria. In bowl stacking, for example, the placed bowl must remain stably nested after the gripper releases it and withdraws. We also screen successful recoveries for abrupt changes in motion. For a RoboDojo execution window $i$, let $\mathbf{q}_t\in\mathbb{R}^{12}$ denote the commanded positions of the two arms at step $t$, excluding the grippers. We compute $$\begin{equation}
    \begin{aligned}
    \Delta^2\mathbf{q}_t &= \mathbf{q}_{t+1}-2\mathbf{q}_t+\mathbf{q}_{t-1},\\
    J_i &= \operatorname{P}_{95}\!\left(\left\{\lVert\Delta^2\mathbf{q}_t\rVert_{\infty}\right\}_{t\in\mathcal{T}_i}\right),
    \end{aligned}
\end{equation}$$ where $\mathcal{T}_i$ indexes valid consecutive triplets and $\operatorname{P}_{95}$ denotes the 95th percentile. Windows with $J_i$ above the reference threshold for the task and phase require further review. We retain recovery windows for VLA training only after both physical verification and motion screening.

![](images/08a3c03bfb8a2048697c5f01138c22efca75689c27ad31f1fd2557a198e51887.webp)

Figure 6: **Harness RSI and Policy RSI from execution records.** The failed and recovered RoboDojo continuations share the same measured bowl-stacking state in Random Layout 2. (A) Harness RSI validates and updates HMR for S2 review. (B) Policy RSI uses annotated subtask segments to train the VLA and action-aligned measured observations to train the WAM. The WAM panel shows measured RGB frames.

#### Training Data Construction.

For VLA training, we combine verified recovery windows with existing demonstrations. As shown in Figure 7, each example pairs an initial observation $o_i$ with a subtask instruction $g_i$, optionally augmented with a textual cue identifying the target. The VLA learns to reproduce the executed actions $A_i^{\mathrm{exec}}$. The WAM learns to predict the subsequent measured observations $O_i^{\mathrm{meas}}$ given the initial observation and executed actions. The two training sets in round $r$ are $$\begin{equation}
    \begin{aligned}
    \mathcal{D}_r^{\mathrm{VLA}}
    &= \left\{(o_i,g_i,A_i^{\mathrm{exec}})\right\}_{i\in\mathcal{V}_r},\\
    \mathcal{D}_r^{\mathrm{WAM}}
    &= \left\{(o_i,A_i^{\mathrm{exec}},O_i^{\mathrm{meas}})\right\}_{i\in\mathcal{W}_r}.
    \end{aligned}
\end{equation}$$ Here, $\mathcal{V}_r$ indexes verified demonstrations. The WAM can learn from both successful and failed executions. Inclusion in $\mathcal{W}_r$ requires time-aligned actions and observations but no subtask labels.

![](images/00b251f4c2e5e413b121a8182a96d30c03dc887ce1a742b686ba37a2e20db26d.webp)

Figure 7: **Subtask annotations for VLA supervision in RoboDojo.** Each subtask segment is associated with its initial observation, language instruction, and, when available, a text description of the visual cue identifying the object or target.

#### Checkpoint Validation and Selection.

We compare each candidate checkpoint with its deployed counterpart. For the VLA, we measure subtask completion from matched starting states. For the WAM, we compare forecasts against measured RGB-D observations using identical initial observations and action sequences. Candidates with improved component scores proceed to closed-loop task evaluation with the other model held fixed. For either model, let $\Theta_r$ and $\widehat{\Theta}_{r+1}$ denote the deployed and candidate weights. Define $\Delta V_k=V_k(\widehat{\Theta}_{r+1})-V_k(\Theta_r)$ for the component score ($k=\mathrm{comp}$) and closed-loop task success rate ($k=\mathrm{loop}$), with higher values indicating better performance. We select the next checkpoint as $$\begin{equation}
    \Theta_{r+1}=
    \begin{cases}
        \widehat{\Theta}_{r+1}, & \text{if } \Delta V_{\mathrm{comp}}>0 \text{ and } \Delta V_{\mathrm{loop}}>0,\\
        \Theta_r, & \text{otherwise}.
    \end{cases}
\end{equation}$$ Subsequent episodes use the selected checkpoints and reveal which subtasks need additional demonstrations in the next RSI round.

## 3.4 Geometry-Grounded Whole-Body Control

Whole-body manipulation in humanoid robots requires coordinated locomotion, posture adjustment, and object interaction. Unlike tabletop manipulation, walking, turning, crouching, and reaching change the robot’s support conditions and available workspace. Decomposing these behaviors into individual motion primitives requires repeated reasoning, skill invocation, and execution verification, increasing the complexity of long-horizon task execution.

Thinker-RSI integrates two complementary approaches to whole-body execution: learned whole-body policies and geometry-grounded motion generation. Whole-Body VLA provides observation-conditioned behaviors that jointly coordinate locomotion and manipulation, while geometry-grounded motion generation constructs task-specific motion references from language, scene geometry, and motion priors. S2 orchestrates these capabilities according to the current subgoal, available skills, and measured execution outcomes. Both approaches use S0 for real-time execution, with targeted geometric interventions when additional spatial precision or failure recovery is required.

### 3.4.1 Whole-Body VLA as a Skill

Whole-Body VLA serves as an S1 skill for executing coordinated humanoid behaviors. Rather than requiring S2 to explicitly construct a sequence of elementary commands for walking, turning, posture adjustment, and manipulation, a learned policy can encapsulate multiple motion primitives within a continuous observation-conditioned behavior. This temporal abstraction reduces the need for low-level reasoning and allows S2 to operate at the level of task-relevant subgoals and execution checkpoints. Our Whole-Body VLA adopts a VLA policy coupled with a motion tracking decoder through a shared latent action space. Given the visual observation $o_t$, robot state $x_t$, and subtask instruction $g_j$ specified by S2, the policy predicts a sequence of whole-body latent actions: $$\begin{equation}
\mathbf{z}_{t:t+H-1}
=
\pi_{\theta}(o_t, x_t, g_j),
\end{equation}$$ where $\pi_{\theta}$ denotes the learned Whole-Body VLA policy, $\mathbf{z}$ represents the latent action sequence, and $H$ denotes the prediction horizon. The motion decoder converts each latent action into whole-body joint references conditioned on the current robot state:

$$\begin{equation}
q_t^{\mathrm{VLA}}
=
D_{\mathrm{tracker}}(z_t,x_t),
\end{equation}$$ where $q_t^{\mathrm{VLA}}$ contains the joint references for the arms, waist, and legs. The latent action interface allows the VLA to operate within a learned whole-body motion representation, while SONIC handles real-time motion execution.

### 3.4.2 From Scene Geometry to Motion Conditions

Geometry-grounded motion generation complements Whole-Body VLA by providing explicit control over body motion, spatial targets, and interaction postures. It is particularly useful when the required behavior is not adequately covered by the learned policy or when task execution requires specific geometric conditions. Bipedal humanoid manipulation couples balance, body posture, and end-effector reachability. Motion planning must therefore account for joint limits and collision avoidance, bring the target within reach, and establish a posture that can be maintained during both manipulation and pauses between agent decisions. As shown in Figure 8, the harness converts target geometry into metric motion conditions, generates and reviews candidate motions, and refines the selected reference for execution.

![](images/5abe1b0687761f3bfa0e85c132e568c4dd366f0550cec5207049e64ff288110b.webp)

Figure 8: **Task-conditioned motion references and Harness RSI for geometry-grounded whole-body execution.** (A) S2 grounds stage goals and retrieves key poses for ARDY motion synthesis. GMR retargets the generated motion, which is refined into a task-conditioned motion reference (TMR) with a steady endpoint for SONIC tracking. Measured feedback informs the next decision. (B) Harness RSI evaluates candidate revisions to task and embodiment-response experience under matched conditions and retains validated updates in the versioned memory. Dashed arrows indicate the experience-validation protocol.

Calibrated camera and depth perception tools locate the target in the robot base frame. S2 combines this estimate with a posture-dependent arm workspace derived from URDF geometry and an inward reach margin. It determines the approach position, heading, and pelvis height needed to bring the interaction region within reach. These targets, together with motion duration and a language description, become explicit generation conditions with defined units and coordinate frames. For a low-object pickup, walking establishes the horizontal approach and lowering brings the target into the arm workspace. After arrival, S0 maintains the achieved body reference while S2 re-localizes the target. Depending on the resulting posture and task requirements, S2 can invoke a learned manipulation policy or perform targeted geometric adjustments.

### 3.4.3 Constrained Motion Generation and Selection

#### Motion priors.

Figure 9 illustrates how the motion library is constructed. The library supplies semantic descriptions and key poses from human motion datasets, motions recovered from Internet videos, and robot execution experience. Instead of requiring S2 to construct every motion from individual joint-level commands, the library provides structured motion priors that capture the characteristic body configurations and temporal structure of relevant behaviors. S2 retrieves references relevant to the subgoal, scene, and robot state. Their key poses guide the motion structure, while scene geometry determines where the motion should occur. The retrieved motions are used as generation conditions rather than directly executed trajectories, allowing the resulting behavior to adapt to the current spatial requirements.

Figure 9: **Motion library construction.** Human videos are processed by GVHMR [31] to recover world-coordinate 3D human motions using 2D keypoints, image features, and estimated camera motion. The recovered motions, represented with SOMA, are combined with existing motion datasets to form a shared motion library.

ARDY \[26\] receives the language description, recent source-motion history, and sparse targets formed from scene constraints and retrieved poses. An adapter aligns these targets with the model’s coordinate frame, skeleton scale, and temporal indices. Scene constraints take precedence over incompatible retrieved poses; the pretrained generator fills the unconstrained motion components.

#### Test-time scaling.

S2 constructs different constraint sets for the same stage goal and generates a candidate under each set. After retargeting and refinement, it selects the candidate that best satisfies the scene geometry, body-motion objective, and reach requirements of the next manipulation. Unsuitable candidates prompt revised constraints and regeneration. The selected segment is executed, and the process repeats using measured feedback and updated motion history. Additional inference computation therefore explores alternative motion conditions over successive rollout segments, allowing S2 to adapt the generated behavior without updating the motion generation model. Generation history includes only the source-motion prefix consumed by execution. A wait is represented by repeated terminal poses, and an unexecuted suffix is discarded. This history supports continuity between generated segments; measured robot state remains the basis for task decisions.

### 3.4.4 Reference Refinement and Execution

Generated human motions provide structured whole-body references, but do not necessarily satisfy the robot’s morphology or the precise interaction requirements of the task. We therefore separate motion generation from robot-specific reference refinement and execution. GMR \[28\] retargets generated motion to robot root poses and joint references. Arm-only IK then refines required hand poses while preserving the root, waist, and leg references. This allows the body motion to satisfy approach and posture requirements while the arms satisfy local interaction targets. The refined trajectory, together with its stage goal and geometric conditions, forms the task-conditioned motion reference (TMR) reviewed by S2.

Before execution, the reference is checked against robot limits and retimed to stop at its endpoint. S0 uses SONIC \[29\] to track the approved reference and holds its terminal target while the agent reasons. Body drift, attitude, and foot support are measured during the wait. The next reference starts from the held target, while fresh observations determine the next manipulation command.

### 3.4.5 Agent-Guided Hybrid Execution

Thinker-RSI prioritizes Whole-Body VLA for coordinated learned behaviors and introduces targeted geometric interventions when task-specific constraints or execution failures require explicit spatial reasoning. S2 can refine the initial conditions before policy invocation, interrupt unsuitable behaviors during execution, or perform precise adjustments after execution. For local Cartesian interventions, S2 selectively transfers arm control from Whole-Body VLA to dual-arm IK while retaining SONIC control of the waist and legs: $$\begin{equation}
\begin{aligned}
q_{\mathrm{arms}}^{\mathrm{ref}}
&=\begin{cases}
q_{\mathrm{arms}}^{\mathrm{Tracker}},
& s=\text{Whole-Body VLA},\\
q_{\mathrm{arms}}^{\mathrm{IK}},
& s=\mathrm{IK},
\end{cases}\\[2pt]
q_{\mathrm{waist,legs}}^{\mathrm{ref}}
&=q_{\mathrm{waist,legs}}^{\mathrm{Tracker}},
\end{aligned}
\end{equation}$$ where $q^{\mathrm{ref}}$ denotes the joint reference and $s$ the active arm-control source. S2 checks reachability, posture, support, and task preconditions before switching, while S0 maintains real-time execution. For example, S2 can invoke Whole-Body VLA for coordinated approach and grasping, verify object identity and retention at execution checkpoints, and use IK to adjust the placement target when the intended region is occupied. Local monitoring handles fast events such as closure and slip. This mechanism combines learned whole-body behaviors with explicit geometric constraints and feedback-driven recovery.

### 3.4.6 Harness RSI for Whole-Body Skills

Harness RSI improves whole-body execution through two complementary forms of experience reuse, with the underlying policy, motion generator, and tracker held fixed.

#### Policy orchestration.

HMR records policy invocation conditions, execution outcomes, interventions, and recovery behaviors. S2 uses these records to refine subtask decomposition, execution checkpoints, and intervention strategies. For example, recurring grasp failures associated with lateral misalignment can motivate an IK alignment step before VLA invocation.

#### Embodiment-specific motion adaptation.

Execution records distinguish reference-generation errors from tracking deviations by comparing task targets, prepared references, and measured outcomes. Reference errors motivate revised generation constraints, while systematic tracking deviations motivate adjustments to commanded distance, duration, or posture targets. Candidate revisions are evaluated against previous strategies using task outcomes, geometric errors, and measured execution stability. Validated experience is retained in HMR and reused under matching conditions. Successful executions and verified recoveries can additionally support subsequent Policy RSI.

# 4 Experiments

## 4.1 Experimental Setup

We evaluate gripper manipulation on RoboDojo \[32\] and RoboColiseum \[33\], and dexterous-hand manipulation on DexJoCo \[34\]. For whole-body loco-manipulation, we test text-to-motion with SONIC tracking in MuJoCo and on the UBTECH Walker C1, and evaluate whole-body VLA on the same humanoid. The hybrid control experiments cover grasping and targeted placement in randomized scenes on the UBTECH Walker C1 and visual navigation and workpiece placement on the UBTECH Cruzr S2.

## 4.2 Manipulation Experiments

We first compare action review with and without world prediction, then examine how execution records inform subsequent decisions and model updates.

### 4.2.1 Gripper Manipulation

**Experimental Setup.** We run ten trials per configuration on each of ten RoboDojo tasks and five RoboColiseum tasks. RoboDojo includes randomized layouts. For dual-loop RSI on bowl stacking and ball pouring, data collection, checkpoint validation, and final testing use disjoint layouts. We collect additional rollouts for unreliable subtasks. RoboColiseum uses ten layouts per task.

All configurations use S0 for low-level arm and gripper control. The $\pi_{0.5}$ VLA \[17\] supplies commands in **S1 + S0**, and GPT-6-Astra supplies commands in **S2 + S0**. In **S2 + S1 + S0**, S2 reviews VLA proposals alongside current observations, following the proposal review procedure in SenseNova-RoboRSI \[15\]. **+WAM (RGB)** adds action-conditioned forecasts from Thinker-WM \[12\]. RoboDojo also tests **+WAM (RGB-D)**, with six forecast time points per candidate in both WAM conditions. RoboDojo uses `high` reasoning effort for S2 and **limits each episode to 60 Astra calls** and the benchmark’s task-specific execution budget. For RoboColiseum, we report the +WAM (RGB) results on the development layouts separately from retries with Harness RSI.

| **Task** | **S1 + S0** | **S2 + S0** | **S2 + S1 + S0** |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 4-6 | VLA | Direct | VLA | +WAM (RGB) | +WAM (RGB-D) |
| `stack_bowls` | 2/10 | 4/10 | 4/10 | 5/10 | **7/10** |
| `build_tower` | 1/10 | 0/10 | 2/10 | 4/10 | **5/10** |
| `cover_blocks` | 3/10 | 1/10 | 1/10 | 2/10 | **4/10** |
| `sort_nesting_dolls_by_size` | **2/10** | 1/10 | **2/10** | 1/10 | **2/10** |
| `match_and_pick_from_conveyor` | 2/10 | **5/10** | 3/10 | 3/10 | 4/10 |
| `classify_objects` | 1/10 | 0/10 | 2/10 | 1/10 | **3/10** |
| `pour_liquid_into_cup` | 2/10 | 1/10 | **3/10** | 2/10 | **3/10** |
| `pour_balls_into_vase` | 3/10 | 0/10 | 2/10 | **5/10** | **5/10** |
| `fasten_screws` | 0/10 | 0/10 | 0/10 | 1/10 | **2/10** |
| `put_bottles_into_dustbin` | 9/10 | 1/10 | **10/10** | 9/10 | **10/10** |
| **Total successes / trials** | 25/100 | 13/100 | 29/100 | 33/100 | **45/100** |
| **Overall success rate** | 25% | 13% | 29% | 33% | **45%** |
| Mean S2 tokens (M) | 0.00 | 0.69 | 1.18 | 1.15 | 1.38 |
| Mean S2 calls | 0.00 | 42.00 | 32.79 | 23.52 | 25.40 |

Table 1: RoboDojo task success and S2 token usage. The +WAM (RGB-D) column corresponds to the base Thinker-RSI configuration. Per-task results report successes out of 10 trials. Overall results report successes out of 100 trials and the corresponding success rate. S2 token usage and calls are averaged over successful episodes. Bold marks the highest success in each row, including ties.

**Results on RoboDojo.** Table 1 shows that RGB-D review achieves 45% success across ten tasks, compared with 25% for standalone VLA execution and 13% for direct Astra control. It achieves the highest or tied-highest success rate on nine tasks. Within **S2 + S1 + S0**, adding RGB forecasts to trajectory review raises success from 29% to 33% and reduces mean S2 calls from 32.79 to 23.52 and token usage from 1.18 to 1.15 million per successful episode. Adding depth raises success to 45%, with 25.40 calls and 1.38 million tokens per successful episode. On `stack_bowls` and `pour_balls_into_vase`, Table 2 shows that Harness RSI raises success from 60% to 80% by refining HMR checks and recovery strategies. Policy RSI updates the VLA and WAM and raises ball-pouring success from 7/10 to 9/10. With both updates, Thinker-RSI achieves 90% success and, relative to RGB-D review before RSI, reduces mean S2 calls from 27.42 to 21.00 and token usage from 1.40 to 0.58 million per successful episode.

**Results on RoboColiseum.** Table 3 shows that **+WAM (RGB)** succeeds in 16/50 trials (32%), compared with 7/50 (14%) for trajectory review, 9/50 (18%) for standalone VLA, and 0/50 for direct S2 control. Relative to trajectory review, RGB forecasts improve workpiece pouring from 5/10 to 10/10, package sorting from 0/10 to 3/10, and pot handling from 2/10 to 3/10. Desktop cleaning and popcorn scooping remain unsolved in all four configurations. The mean process score rises from 28.0% to 44.13%. On successful episodes, mean S2 calls increase from 18.57 to 21.06 and mean token usage from 0.58 to 0.92 million. **RoboColiseum Process Scores.** Table 4 shows that the mean score rises from 44.13% to 48.53%, with the largest gain in popcorn scooping (15% to 30%). Task success remains at 16/50. Retaining only higher scores from retries prevents us from isolating the effect of Harness RSI.

| **Task** | **S1 + S0** | **S2 + S0** | **S2 + S1 + S0** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-8 | VLA | Direct | VLA |  |  |  |  |
| (RGB) |  |  |  |  |  |  |  |
| (RGB-D) |  |  |  |  |  |  |  |
| RSI |  |  |  |  |  |  |  |
| +Policy RSI |  |  |  |  |  |  |  |
| `stack_bowls` | 2/10 | 4/10 | 4/10 | 5/10 | 7/10 | **9/10** | **9/10** |
| `pour_balls_into_vase` | 3/10 | 0/10 | 2/10 | 5/10 | 5/10 | 7/10 | **9/10** |
| **Total successes / trials** | 5/20 | 4/20 | 6/20 | 10/20 | 12/20 | 16/20 | **18/20** |
| **Overall success rate** | 25% | 20% | 30% | 50% | 60% | 80% | **90%** |
| Mean S2 tokens (M) | 0.00 | 0.74 | 1.02 | 1.03 | 1.40 | 1.01 | 0.58 |
| Mean S2 calls | 0.00 | 45.50 | 28.67 | 21.50 | 27.42 | 20.00 | 21.00 |

Table 2: RoboDojo task success and S2 usage for Thinker-RSI and its baselines. Each configuration is evaluated over 10 trials per task. The penultimate column adds Harness RSI to the RGB-D configuration. The final column is the full Thinker-RSI configuration, combining RGB-D review with both Harness RSI and Policy RSI. S2 calls and token usage are averaged over successful episodes. Bold marks the highest success in each row, including ties.

| **Task** | **S1 + S0** | **S2 + S0** | **S2 + S1 + S0** |  |
|:---|:--:|:--:|:--:|:--:|
| 4-5 | VLA | Direct | VLA | +WAM (RGB) |
| `clean_the_desktop` | 0/10 | 0/10 | 0/10 | 0/10 |
| `pour_workpiece` | 7/10 | 0/10 | 5/10 | 10/10 |
| `hold_pot` | 2/10 | 0/10 | 2/10 | 3/10 |
| `scoop_popcorn` | 0/10 | 0/10 | 0/10 | 0/10 |
| `sorting_packages` | 0/10 | 0/10 | 0/10 | 3/10 |
| **Total successes / trials** | 9/50 | 0/50 | 7/50 | 16/50 |
| **Overall success rate** | 18% | 0% | 14% | 32% |
| Mean native process score | 29.8% | 14.7% | 28.0% | 44.13% |
| Gain over VLA review (pp) |  |  |  | $+16.13$ |
| Mean recorded S2 tokens (M) | 0.00 |  | 0.58 | 0.92 |
| Mean metered S2 calls | 0.00 |  | 18.57 | 21.06 |

Table 3: RoboColiseum task success and S2 usage over ten layouts per task. S2 usage is averaged over successful episodes. The +WAM (RGB) column reports scores before any retries with Harness RSI.

indicates an unavailable or inapplicable value.

| **Task** | **S2 + S1 + S0** | **Change (pp)** |  |
|:---|:--:|:--:|:--:|
| 2-3 | +WAM (RGB) | +WAM (RGB) + Harness RSI |  |
| `clean_the_desktop` | 4.00% | 6.00% | **+2.00** |
| `pour_workpiece` | 100.00% | 100.00% | 0.00 |
| `hold_pot` | 40.00% | 43.33% | **+3.33** |
| `scoop_popcorn` | 15.00% | 30.00% | **+15.00** |
| `sorting_packages` | 61.67% | 63.33% | **+1.67** |
| **Overall (50 layouts)** | 44.13% | 48.53% | **+4.40** |

Table 4: RoboColiseum process scores across 50 layouts. For each layout, we retain the original +WAM (RGB) score unless a retry with Harness RSI yields a higher score. Changes are in percentage points (pp).

**Qualitative Analysis.** Figure 10 shows S2 reviewing a cup handoff at step 144. S2 approves ten steps during which the left gripper begins to withdraw. At step 154, the right hand holds the cup with the balls still inside. Pouring finishes at step 290. Figure 11 compares the original $\pi_{0.5}$ with fine-tuned policies. In `stack_bowls`, both policies stack all three bowls, but only the fine-tuned policy passes the arm-return check. This comparison changes both the checkpoint and the prompt. In `pour_balls_into_vase`, both policies start with the cup held and receive identical instructions and target cues. The fine-tuned policy deposits all seven balls in the vase, whereas the original deposits none.

![](images/5d2c13d93d67138c4af1d873f6ee5e9dcf1e8c438a07d54132ebbfbef0c5e85d.webp)

Figure 10: World prediction and measured execution in a successful RoboDojo ball-pouring episode. The upper panel shows RGB and depth forecasts at three horizons from step 144. The three-view forecast at +10 steps can be compared with the measured views at step 154, after S0 executes the approved action prefix.

![](images/ae81ba400afc565b9e5e09dcc64c361899da8edfb4757bec2696554650334526.webp)

Figure 11: RoboDojo rollouts before and after VLA fine-tuning with Policy RSI. (A) Bowl stacking with the original task instruction and with subtask guidance after fine-tuning. (B) Ball pouring from a matched grasped-cup state under shared subtask guidance. Boxes indicate manipulated objects, and circles indicate target openings. The final-frame symbols summarize each rollout outcome.

### 4.2.2 Dexterous-Hand Manipulation

**Experimental Setup.** We assess Thinker-RSI on six DexJoCo tasks. `Click Mouse`, `Pick Bucket`, and `Fold Glasses` use one hand. `Unlock iPad`, `Hanoi`, and `Microwave Cook` use both. Franka Panda arms with Allegro Hands operate in MuJoCo under `rand_full` with fixed dynamics. Table 5 reports ten trials per task and configuration, or 60 trials per configuration. All configurations use S0, and all S2 configurations use GPT-6-Astra with `high` reasoning effort. In both VLA review configurations, S2 reviews three 24-step VLA proposals alongside current observations, selects a proposal, and decides how many steps to execute. With **+WAM (RGB)**, S2 also receives an action-conditioned RGB forecast for each proposal. Simulation pauses for S2 inference. Episodes allow 60 S2 calls and at most 1,200 control steps, with limits of 1,500 for Hanoi and 1,100 for Microwave Cook. When the call budget runs out, direct S2 control terminates and VLA review falls back to asynchronous $\pi_{0.5}$.

|  | **S1 + S0** | **S2 + S0** | **S2 + S1 + S0** |  |
|:---|:--:|:--:|:--:|:--:|
| 4-5 **Task** | VLA | Direct | VLA | +WAM (RGB) |
| Click Mouse | 6/10 | 7/10 | 7/10 | **8/10** |
| Pick Bucket | **8/10** | 3/10 | **8/10** | **8/10** |
| Fold Glasses | 4/10 | 0/10 | 4/10 | **5/10** |
| Unlock iPad | 3/10 | 3/10 | 4/10 | **5/10** |
| Hanoi | 2/10 | 2/10 | 2/10 | **4/10** |
| Microwave Cook | 7/10 | 8/10 | 8/10 | **9/10** |
| **Total successes / trials** | 30/60 | 23/60 | 33/60 | 39/60 |
| **Mean task success rate** | 50.0% | 38.3% | 55.0% | **65.0%** |
| **Mean S2 tokens (M)** | 0.00 | 0.68 | 0.86 | 2.15 |
| **Mean S2 calls** | 0.0 |  | 23.2 | 30.9 |

Table 5: DexJoCo success and S2 usage. Each task contributes ten trials per configuration to the success rates. We average tokens and calls over successful episodes within each task, then over tasks with at least one success.

indicates an unreported statistic.

**Results on DexJoCo.** Table 5 shows that **+WAM (RGB)** achieves 65.0% mean task success, compared with 55.0% for VLA review, 50.0% for S1 + S0, and 38.3% for S2 + S0. RGB review matches or exceeds VLA review on all six tasks. Its largest gain is on Hanoi, from 2/10 to 4/10 successes. Fold Glasses and Unlock iPad each improve from 4/10 to 5/10. With both configurations allowing S2 to choose the execution length, the addition of RGB forecasts raises the number of successes from 33 to 39 in 60 trials. Mean S2 usage rises from 23.2 to 30.9 calls and from 0.86 to 2.15 million tokens under the successful-episode averaging protocol in Table 5.

**Recovery on Failed Episodes.** Table 6 reports reruns of the 21 failed **+WAM (RGB)** episodes from the ten-seed protocol. HMR checks are derived from these failures and frozen before the reruns. Recovery rates measure retries of known failures and do not establish generalization to new episodes. On Unlock iPad, these checks cover fingertip alignment, key activation, and finger lift. HMR alone recovers 7/21 failures (33.3%). Drift-Aware Review supplies kinematic summaries and can trigger an extra review within the same call budget when forecasts diverge from observed execution or when S2 hands off early. The combined configuration recovers 13/21 failures (61.9%) with fixed model weights. The largest difference is on Fold Glasses, where recovery rises from 1/5 with HMR to 5/5 with the combined configuration.

|                                | **S2 + S1 + S0** |           |
|:-------------------------------|:----------------:|:---------:|
| 2-3 **Task**                   |                  |           |
| (HMR)                          |                  |           |
| (HMR + Drift-Aware Review)     |                  |           |
| Click Mouse                    |     **1/2**      |  **1/2**  |
| Pick Bucket                    |       1/2        |  **2/2**  |
| Fold Glasses                   |       1/5        |  **5/5**  |
| Unlock iPad                    |       2/5        |  **3/5**  |
| Hanoi                          |     **1/6**      |  **1/6**  |
| Microwave Cook                 |     **1/1**      |  **1/1**  |
| **Total recovered / failures** |       7/21       | **13/21** |
| **Overall recovery rate**      |      33.3%       | **61.9%** |

Table 6: DexJoCo recovery with fixed model weights and review budget. Entries give recoveries out of failures. The overall row aggregates the 21 failures from the ten-seed protocol.

**Qualitative Analysis.** Figure 12 compares two Unlock iPad candidates proposed from the same observation. Their reaching motions appear similar in the third-person view. At step 24, the wrist forecast for the rejected candidate leaves key 2 unhighlighted. The selected forecast shows the key turning yellow on contact, and the measured wrist view confirms activation after execution. The predicted key state gives S2 a visible criterion for choosing between the two reaches. Figure 13 shows a single episode with successive instructions to press keys 3, 1, and 2. The fine-tuned VLA redirects the fingertip to the newly instructed key at each subtask. The progress indicator advances after each registered press, and the final unlocked screen confirms completion of the requested sequence.

![](images/350bb53d4da1d572351e8f8901f7fe188d671a5c4c95be4691008f13b186640f.webp)

Figure 12: Unlock iPad action review. Rows show rejected and selected Thinker-WM forecasts and measured execution. Insets show fingertip–key interactions at step 24.

![](images/b1d1f42f3a0f8f737e0d3cb021967784901b55301613bead3d864bf551289919.webp)

Figure 13: Unlock iPad after Policy RSI. Key markers show the targets, and the progress indicator tracks completed presses.

## 4.3 Whole-Body Loco-Manipulation Experiments

In simulation, we evaluate whole-body motion generation and reference refinement against the geometric requirements of the subsequent manipulation. On the UBTECH Walker C1, we assess whether the robot can complete loco-manipulation tasks end to end.

### 4.3.1 Motion-Level Evaluation in Simulation

**Experimental Setup.** The MuJoCo evaluation combines three pelvis descents (10, 20, and 30 cm) with two yaw targets (0 and 20 degrees). We compare precomputed whole-body IK references (S0) with generated references before and after refinement (S1 + S0). SONIC tracks the reference in all three configurations. Each of the six target conditions uses five paired initial-state perturbations. We reuse one reference per method and condition across these perturbations, so reference errors summarize six unique references per method.

**Motion-Level Results.** Table 7 summarizes the reference and execution errors. Relative to Generation Only, our method reduces mean wrist reference error from 34.79 to 0.01 cm and executed wrist error from 36.33 to 3.41 cm. Executed wrist rotation error also decreases from 49.12 to 15.82 degrees. These results support reference refinement as a necessary complement to generated motion for this evaluation: the generated body movement alone does not sufficiently specify the required hand targets.

|                                |    **S0**     |   **S1 + S0**   |          |
|:-------------------------------|:-------------:|:---------------:|:--------:|
| 2-2(lr)3-4 **Mean error**      | Whole-body IK | Generation only |          |
| \+ refinement                  |               |                 |          |
| Wrist reference position (cm)  |     0.06      |      34.79      | **0.01** |
| Wrist execution position (cm)  |   **2.11**    |      36.33      |   3.41   |
| Wrist execution rotation (deg) |   **11.03**   |      49.12      |  15.82   |
| Pelvis descent (cm)            |     7.71      |      4.47       | **1.84** |
| Pelvis yaw (deg)               |   **0.80**    |      17.73      |   1.61   |
| Hold drift (cm)                |     0.30      |      16.86      | **0.22** |

Table 7: Walker C1 squat accuracy in SONIC–MuJoCo. Reference errors are averaged over six target conditions. Execution errors use five paired initial-state perturbations per condition. Bold marks the lowest mean in each row.

S0 tracks precomputed whole-body IK references with SONIC. Both S1 + S0 configurations use motion synthesis and GMR retargeting followed by SONIC tracking. The refined configuration further applies arm IK to the reference.

![](images/469e480f7a4ce153c88d4c66ff1b0fc0e9d9880108c3f9ef3060ee38c7ef3c2b.webp)

Figure 14: C1 squat tracking across six target conditions in SONIC–MuJoCo. Targets combine pelvis descents of 10, 20, and 30 cm with left yaw angles of 0 and 20 degrees. Small translucent points show five paired initial-state perturbations per condition; connected markers show their means. Each condition reuses one reference across the five perturbations. All metrics are lower-is-better (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>); hold displacement is measured over three seconds. Panel (e) uses a logarithmic vertical axis. Panel (f) uses a symmetric logarithmic axis with a linear region up to 0.1 cm; all three methods have zero heel-clearance P95 in the first five conditions. Hollow markers of different shapes and sizes distinguish coincident zero values. S0 tracks precomputed whole-body IK references. S1 + S0 uses motion generation and retargeting followed by SONIC tracking, with or without reference refinement.

**Whole-body objectives and local accuracy.** The whole-body IK baseline (S0) achieves the lowest executed wrist position, wrist rotation, and yaw errors. Our method instead achieves lower pelvis descent error (1.84 versus 7.71 cm) and lower mean hold drift (0.22 versus 0.30 cm). Thus, the benefit is not uniform superiority on every metric. The combined approach better preserves the requested lowering motion while providing accurate hand references and a low-drift endpoint. The three-second hold measurement directly evaluates the waiting phase required between agent decisions, although low drift alone does not establish contact stability or successful manipulation.

**Reference accuracy does not guarantee execution accuracy.** Despite a mean wrist reference error of 0.01 cm, our method retains an executed error of 3.41 cm. We report reference and execution errors separately to distinguish accuracy in the planned motion from accuracy under tracking. The aggregate errors do not identify the individual contributions of tracking, initialization, and contact, nor should their scalar means be subtracted to estimate tracking error. Figure 14 complements the aggregate comparison with condition-level outcomes and variation across paired perturbations.

### 4.3.2 Task-Level Evaluation on Walker C1

**Tasks and Evaluation Protocol.** To evaluate the ability of Thinker-RSI to coordinate diverse robotic skills over extended execution horizons, we design a long-horizon whole-body manipulation task on the UBTECH Walker C1, as illustrated in Figure 15.

![](images/022647a5a4bcee21910491516880ed31bb3a74cd2a8540060b6fc11862c47491.webp)

Figure 15: **Long-horizon loco-manipulation on Walker C1.** (a) A vision-language-action (VLA) policy guides the robot as it places two toys on a tray. (b) The robot turns and walks to the basket. (c) It squats, grasps the handle (inset), and stands up with the basket. (d) It returns to the table and begins sweeping the toys toward the basket. Arrows indicate the intended direction of motion. Each row adds one stage to the cumulative task settings in Table 9.

The robot first performs tabletop pick-and-place (P&P) using a vision-language-action (VLA) policy to collect objects onto a tray. It then turns away from the worktable, approaches a basket, squats to grasp its handle, and stands up while maintaining the grasp. Subsequently, the robot carries the basket back to the worktable, positions it alongside the table edge, and uses its free hand to sweep the objects into the basket. The complete task spans multiple interaction locations and involves substantial changes in body posture, object manipulation, locomotion, and bimanual coordination. It requires the framework to coordinate independently developed skills while maintaining task-relevant physical states across successive stages.

To investigate how increasing task complexity and execution horizon affect performance, we evaluate four cumulative task settings: (a) tabletop P&P, (b) additional turning and basket approach, (c) additional squatting, basket grasping, and standing up, and (d) the full long-horizon task, including basket transport and sweeping. Each setting is evaluated over ten episodes under a fixed time limit and retry budget. An episode is considered successful only if all stages specified in the corresponding setting are completed.

**Long-Horizon Task Execution.** Table 9 reports 9/10 successes for tabletop P&P and 9/10 when the task also requires turning and approaching the basket. The robot succeeds in 7/10 trials when it must additionally squat, grasp the basket, and stand up. It completes the full sequence, including basket transport and sweeping, in 2/10 trials.

**Cross-Stage Physical State Consistency.** In Figure 15(c), the robot closes its hand around the basket handle while squatting. It must preserve the grasp as it stands, turns, and walks. The motion generator uses the current body configuration, motion history, and grasp constraints to maintain the hand position relative to the handle. In Figure 15(d), one arm holds the basket alongside the table edge while the other sweeps objects into it. The position reached during transport therefore determines whether the free hand can complete the sweep.

**Discussion.** Success drops from 70% for the sequence through basket pickup to 20% for the full task. Positioning errors accumulated during transport make it difficult to align the basket with the table while keeping the objects within reach of the free hand.

| **Method** | **XMovePick** | **BendPick** | **Mobile P&P** | **Mean Success** |
|:--:|:--:|:--:|:--:|:--:|
| DP | 4/10 | 8/10 | 2/10 | 46.7% |
| $\pi_{0.5}$ | 6/10 | 9/10 | 3/10 | 60.0% |
| $\Psi_0$ | 9/10 | 8/10 | 5/10 | 73.3% |
| DreamZero | 9/10 | 10/10 | 3/10 | 73.3% |
| Astra zero-shot | 4/10 | 4/10 | 3/10 | 36.7% |
| @c@**S2 + S1 + S0** |  |  |  |  |
| Thinker-RSI (WBC) | $10/10$ | $6/10$ | $6/10$ | 73.3% |

Table 8: SIMPLE simulation results. WBC denotes whole-body control. For published baselines, $k/10$ represents a converted score. We average the L0–L2 success rates from SomaWAM \[35\] and set $k=\lceil p/10\rceil$ for the resulting percentage $p$. These scores do not represent ten observed trials. Mean success averages the three displayed entries.

| **Task setting** | **Success ($n/N$)** |
|:---|:--:|
| \(a\) Tabletop P&P | 9 / 10 |
| \(b\) P&P + turning and approaching the basket | 9 / 10 |
| \(c\) P&P + turning and approaching the basket + squatting, grasping the basket, then standing up | 7 / 10 |
| \(d\) P&P + turning and approaching the basket + squatting, grasping the basket, then standing up + returning to the worktable and sweeping ***(full long-horizon task)*** | 2 / 10 |

Table 9: Real-robot success on Walker C1 across the four cumulative task settings illustrated in Figure 15. Starting with tabletop pick-and-place (P&P), each setting adds a stage to the preceding workflow, culminating in the full long-horizon task. Entries report successful completion of all stages in each setting divided by all evaluated episodes ($n/N$), under a fixed time limit and retry budget.

**Additional Task-Level Evaluation.** With whole-body control (WBC) as its execution backend, Thinker-RSI succeeds in five of five development trials on XMovePick and three of five on box pickup-and-carry. For box pickup-and-carry, the first two attempts fail, followed by three consecutive successful attempts with retained experience.

Table 8 reports SIMPLE \[36\] simulation results under a different protocol from the five XMovePick trials above. Rounding the published rates limits the precision of baseline comparisons. Isolating the contributions of motion retrieval, test-time scaling, and Harness RSI requires further controlled evaluation.

## 4.4 Real-World Hybrid Control

### 4.4.1 Grasping and Placement on Walker C1

**Tasks and Evaluation Protocol.** On the UBTECH Walker C1, we vary object type, initial position, and tray occupancy. *T1 (Occupied Placement)* requires preserving existing tray contents, *T2 (Targeted Grasping)* requires selecting the instructed object among distractors, and *T3 (Ordered Placement)* requires placing three objects in order. Each configuration runs 20 trials each for T1 and T2 and 10 for T3. Success requires correct placement, retention of all tray contents after withdrawal, and continuous standing balance. We count a success as recovered if the agent detects and corrects an error within the same trial. Operators reset the scene after failures.

**Experimental Setup.** We compare S1 + S0 with Thinker-RSI (S2 + S1 + S0). Thinker-VLA (S1) provides arm actions, and S0 executes them while SONIC controls the waist and legs. GPT-6-Astra (S2, high reasoning effort) checks the identity of the grasped object, available space in the tray, and placement order from measured observations. S2 can continue with S1 when these checks pass or direct S0 to correct the motion through bimanual inverse kinematics (IK). Local monitoring handles fast events such as hand closure and object slip. Table 10 summarizes the skill interfaces. Following the HMR procedure in Section 3.2, S2 uses execution records to refine checks for tray occupancy before placement and grasp stability before handover. S2 retrieves the applicable checks in later trials. Control-interface revisions are validated offline before deployment.

**Experimental Results.** Table 11 compares S1 + S0 with S2 + S1 + S0. Across all three tasks, S1 + S0 succeeds in 3 of 50 trials. With S2 coordination, success rises from 3/20 to 12/20 on T1, from 0/20 to 7/20 on T2, and from 0/10 to 3/10 on T3. S2 + S1 + S0 succeeds in 22 of 50 trials, with 10 successes involving recovery within the episode. Table 12 shows that S2 token usage, S2 calls, and completion time decrease on all three tasks from the first to the last development iteration. Estimated failure shares are highest for lower-body instability (approximately 50%), followed by prolonged policy execution (20%), collisions during agent-directed motion (15%), system faults (10%), and other causes (5%). Figures 16, 17, and 18 show S2 selecting a free tray location, releasing a wrongly grasped distractor before transport, and correcting a premature grasp to restore the specified order.

| **Skill** | **Role** |
|:---|:---|
| `observe` | Returns camera images, proprioception, and action acknowledgments. |
| `run_vla` | Executes learned grasp, transport, and placement motions. |
| `move_arm` | Converts Cartesian targets into dual-arm IK references. |
| `hold`, `switch_skill` | Holds valid references and switches arm control sources. |
| `wait_event`, `release` | Handles hand-closure and release checkpoints. |
| `update_task` | Tracks the target, execution order, and tray occupancy. |

Table 10: Skill interfaces for hybrid control on Walker C1.

| **Subtask** | **S1 + S0** | **S2 + S1 + S0** |  |  |
|:---|:--:|:--:|:--:|:--:|
| 3-5 | VLA | Successes / trials | First try | Recovered |
| T1 Occupied placement | 3/20 | **12/20** | 9 | 3 |
| T2 Targeted grasping | 0/20 | **7/20** | 2 | 5 |
| T3 Ordered placement (3 objects) | 0/10 | **3/10** | 1 | 2 |

Table 11: Walker C1 task success. First-try and recovered counts decompose the successes of S2 + S1 + S0.

| **Subtask** | **S2 tokens ($10^3$)** | **S2 calls**  | **Time (min)** |
|:------------|:----------------------:|:-------------:|:--------------:|
| T1          |      $100 \to 20$      |  $82 \to 17$  |   $30 \to 5$   |
| T2          |      $400 \to 90$      | $230 \to 101$ |   $50 \to 9$   |
| T3          |     $1000 \to 130$     | $350 \to 99$  |  $85 \to 20$   |

Table 12: Walker C1 efficiency from the first to the last development iteration with S2 + S1 + S0. S2 token counts include uncached input and output tokens. Token and time values are approximate.

![](images/28f7cc1af0c9909030ce739e302a3ec7f4369e017355a8ed59f0f7da51bb6cd0.webp)

Figure 16: **T1 placement in an occupied tray.** In S1 + S0 (top), the robot contacts the existing cube. With S2 + S1 + S0 (bottom), S2 selects a free location and preserves the tray contents. Blue marks tray occupants, red marks unsafe contact, and green marks the corrected placement.

![](images/2918040ed2f29b54e676c8f207a9e5dfb6abbf770c5795c3bdaf8bd6065fb082.webp)

Figure 17: **T2 recovery from a wrong grasp.** S2 detects that S1 grasped the white distractor, releases it before transport, and redirects the arm to the instructed yellow toy.

![](images/a1b1d06a93293bc6741939140d6c6913a552a13ba7c2d6c3938622d1a1d4f2a8.webp)

Figure 18: **T3 ordered placement.** S2 rejects a premature grasp of the panda, restores the required sequence (yellow toy, red bag, panda), and adjusts the final placement to the occupied tray.

### 4.4.2 Visual Navigation and Workpiece Placement on Cruzr S2

**Task and Evaluation Protocol.** At the start of each trial, the wheeled dual-arm Cruzr S2 holds a long workpiece with both grippers. It must navigate to a fixture, align and seat the workpiece, release both grippers, and withdraw. A trial succeeds if the fixture supports the workpiece and it remains stationary after the robot withdraws. We evaluate 20 trials from varied starting positions.

**Experimental Setup.** We evaluate S2 + S1 + S0. S2 checks fixture distance, orientation, and grasp state from head and wrist observations before switching from navigation to placement. S0 executes base, arm, and gripper commands, including local arm adjustments at the handoff. Table 13 summarizes the skill interfaces. S1 combines Thinker-VLA, which proposes placement motions, and Thinker-WM, which uses A2V to forecast workpiece alignment and clearance. S2 reviews these forecasts before execution and verifies placement, release, and withdrawal from measured observations. In Figure 19, the VLA seats the workpiece and terminates with both grippers closed. S2 verifies support before commanding release through S0, then checks separation before withdrawal. S2 records these handoff and recovery conditions as evidence for subsequent HMR review.

| **Skill** | **Role** |
|:---|:---|
| `observe` | Supplies head and wrist images and robot state for S2 review. |
| `navigate` | Executes base approach and pose adjustments through S0. |
| `move_arm` | Adjusts arm poses through S0 during handoff or recovery. |
| `run_vla` | Uses S1 (Thinker-VLA) to propose or execute placement motions. |
| `simulate_future` | Uses S1 (Thinker-WM) to forecast head and wrist views. |
| `release` | Opens both grippers through S0 after S2 verifies support. |
| `switch_skill`, `verify` | Lets S2 switch control sources and verify task completion. |

Table 13: Skill interfaces for S2 + S1 + S0 on Cruzr S2.

![](images/ed77c80387fa5254b5d1004039b840aeae971fb89f0ff4b09b311d187b3cd60d.webp)

Figure 19: **Cruzr S2 workpiece placement with S2 + S1 + S0.** (a)–(c) The robot approaches the fixture under S0 execution and S2 checks the entry conditions. (d) The S1 world model predicts locating-pin alignment for candidate actions from the S1 VLA. (e)–(f) S2 verifies workpiece support and separation as S0 releases the grippers and withdraws.

**Experimental Results.** S2 + S1 + S0 succeeds in 17 of 20 trials (85%), as reported in Table 14. From the first to the last development iteration, S2 tokens per task decrease from approximately 10M to 400k, S2 calls from 355 to 60, and completion time from approximately 60 to 7 minutes. Failures occur mainly at the navigation-to-placement handoff, where residual position or orientation errors lead to inaccurate seating.

|                             | **S2 + S1 + S0** |          |               |
|:----------------------------|:----------------:|:--------:|:-------------:|
| 2-4 **Metric**              |    **First**     | **Last** | **Reduction** |
| S2 tokens per task ($10^6$) |       10.0       |   0.40   |      96%      |
| S2 calls                    |       355        |    60    |      83%      |
| Time (min)                  |        60        |    7     |      88%      |
| **Overall success**         | **17/20 (85%)**  |          |               |

Table 14: Cruzr S2 task success across 20 trials and efficiency in the first and last development iterations. Token and time values are approximate.

# 5 Conclusion and Future Work

Thinker-RSI connects predictive action review with two forms of learning from execution. Harness RSI updates the checks and recovery strategies used by S2, while Policy RSI uses verified actions and measured outcomes to train S1 models. On two RoboDojo tasks, success rises from 12/20 with RGB-D review to 16/20 with Harness RSI and 18/20 with both updates.

On Walker C1, the robot completes the sequence through basket pickup in 7/10 trials and the full task, including transport and sweeping, in 2/10. The gap highlights the difficulty of maintaining alignment and grasp stability across stages. Future work will examine how to correct accumulated positioning errors and how well memory and model updates transfer to new tasks and layouts.

# Contributors

# Acknowledgments

We would like to express our sincere gratitude to the Data Team and Project Management Team for their generous support, especially to Tao Hu, Hao Yuan, Lina Lv, and Yanlei Feng for their valuable contributions.

## References

[1] Jiaheng Hu, Mohit Shridhar, Caden Lu, Dhruv Shah, Hao-Tien Lewis Chiang, Jie Tan, and Annie Xie. What matters in orchestrating robot policies: A systematic study of hierarchical VLA agents. *arXiv preprint arXiv:2606.10267*, 2026. URL <https://arxiv.org/abs/2606.10267>.

[2] Yuxiang Lai, Jike Zhong, Yu-Jhe Li, Lan Wang, Chengzhi Liu, Youbao Tang, Ming Li, Xi Xiao, Wei-Lun Chao, Konstantinos Psounis, Xiaofeng Yang, Liang Zhao, Zheda Mai, and Ruixi Fan. Toward agentic robotics: A large-scale study of harness design for robot-use agents. *arXiv preprint arXiv:2611.34778*, 2026. URL <https://arxiv.org/abs/2611.34778>.

[3] Yixian Zhang, Huanming Zhang, Feng Gao, Xiao Li, Zhihao Liu, Yi Nie, Chunyang Zhu, Jiaxing Qiu, Yuchen Yan, Jiyuan Liu, Wenhao Tang, Jiaji Rao, Zhengru Fang, Changxu Wei, Yu Wang, Wenbo Ding, and Chao Yu. Harness VLA: Steering frozen VLAs into reliable manipulation primitives via memory-guided agents. *arXiv preprint arXiv:2607.08448*, 2026. URL <https://arxiv.org/abs/2607.08448>.

[4] ACE-CaP Team, Changxu Wei, Yunpeng Qing, Guozheng Ma, Bowen Liu, et al. ACE-CaP-0: Real-world code-as-policies in the era of experience. *arXiv preprint arXiv:2611.16872*, 2026. URL <https://arxiv.org/abs/2611.16872>.

[5] Team SenseNova, Joint Research Team, et al. Has GPT-6-Astra achieved embodied intelligence? *arXiv preprint arXiv:2610.22471*, 2026. URL <https://arxiv.org/abs/2610.22471>.

[6] Wenbo Zhang, Kaixuan Wang, Yutao Ouyang, Xiaoyu Huang, Liyang Li, Kailun Su, Weiyang Jin, Wenhao Chai, Haotian Liang, Zhiyang Dou, Yue Chen, and Tianxing Chen. An unexpected robot policy: Early evaluations of GPT-6 Astra on RoboDojo and beyond. *arXiv preprint arXiv:2609.24170*, 2026. URL <https://arxiv.org/abs/2609.24170>.

[7] Zefan Wang, Yufan Dang, Xuanwei Shi, Mingqi Gao, Cheng Yin, SikYuen Tam, Hanyu Liu, Yasheng Wang, Yaxi Lu, Songyang Zhang, Xin Cong, and Yuan Yao. JustRUA: A controlled study of GPT-6 robot-use agents. *arXiv preprint arXiv:2611.16009*, 2026. URL <https://arxiv.org/abs/2611.16009>.

[8] Wenqing Tian, Zeyu Zhang, Zhaocheng Liu, Fengwei Liu, Qiang Liu, and Liang Wang. PhysEvo: Astra can act, let it. *arXiv preprint arXiv:2610.08995*, 2026. URL <https://arxiv.org/abs/2610.08995>.

[9] Siyuan Hu, Abulikemu Abuduweili, Yue Meng, Shipeng Liu, Quentin Leboutet, Chen Chen, Matthias Müller, and Vladlen Koltun. Perceptive humanoid motion from simulation. *arXiv preprint arXiv:2611.06908*, 2026.

[10] Junli Ren, Kaixiang Yao, Junfeng Long, Tao Huang, Huayi Wang, Yuxiao Chen, Wenhao Ding, Yan Wang, Wenjie Luo, Boris Ivanovic, Ping Luo, Masayoshi Tomizuka, Pieter Abbeel, Marco Pavone, Yuxin Chen, and Ran Tian. ATLAS: Agentic harness for whole-body intelligence from human video. *arXiv preprint arXiv:2611.39194*, 2026. URL <https://arxiv.org/abs/2611.39194>.

[11] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, Jie Lei, Tengyu Ma, Baishan Guo, Arpit Kalla, Markus Marks, Joseph Greer, Meng Wang, Peize Sun, Roman Rädle, Triantafyllos Afouras, Effrosyni Mavroudi, Katherine Xu, Tsung-Han Wu, Yu Zhou, Liliane Momeni, Rishi Hazra, Shuangrui Ding, Sagar Vaze, Francois Porcher, Feng Li, Siyuan Li, Aishwarya Kamath, Ho Kei Cheng, Piotr Dollár, Nikhila Ravi, Kate Saenko, Pengchuan Zhang, and Christoph Feichtenhofer. Sam 3: Segment anything with concepts, 2026. URL <https://arxiv.org/abs/2511.16719>.

[12] Thinker Team, UBTECH, Peng Gao, Jichao Jiao, Chen Liao, Daqin Luo, Yiming Ma, Baiyu Pan, Hailin Shi, Jiyuan Wang, Xiangming Xu, and Xiongwei Zhao. Thinker-WM: A unified world model with shared multimodal representations for embodied intelligence. *arXiv preprint arXiv:2610.18447*, 2026. URL <https://arxiv.org/abs/2610.18447>.

[13] Yanjiang Guo, Haodong Yan, Zhide Zhong, Tun Ban, Jingyue Gao, Xiang Ji, Chenxin Liu, Yichen Liu, Qingzhou Lu, Yibo Ma, Chengming Shi, Qingyuan Yang, Puzhen Yuan, Shunkai Zhou, Xiang Zhu, Haoang Li, and Jianyu Chen. Fast-RUA: Post-training a real-time robot-use agent. *arXiv preprint arXiv:2612.06021*, 2026. URL <https://arxiv.org/abs/2612.06021>.

[14] Peidong Wang, Ying Chang, Zhiming Ma, Lirong Che, Zihao Liu, Xiaocui Yang, Shi Feng, Daqi Liu, Yuzhe Yang, Xu Cao, Chuang Wang, Jian Su, and Daling Wang. AdaRSI: On-demand recursive self-improvement for embodied agents. *arXiv preprint arXiv:2610.20474*, 2026. URL <https://arxiv.org/abs/2610.20474>.

[15] OpenSenseNova. SenseNova-RoboRSI-27B: Integrating VLA and code as policy through model–harness co-evolution. Technical report accompanying the full model release, 2026. URL <https://github.com/OpenSenseNova/SenseNova-RoboRSI/blob/main/docs/sensenova-roborsi-27b.md>.

[16] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. OpenVLA: An open-source vision-language-action model. *arXiv preprint arXiv:2406.09246*, 2024. URL <https://arxiv.org/abs/2406.09246>.

[17] Physical Intelligence. $\pi_{0.5}$: A vision-language-action model with open-world generalization. *arXiv preprint arXiv:2504.16054*, 2025. URL <https://arxiv.org/abs/2504.16054>.

[18] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, et al. World action models are zero-shot policies. *arXiv preprint arXiv:2602.15922*, 2026. URL <https://arxiv.org/abs/2602.15922>.

[19] Qihang Zhang, Lin Li, Luyao Zhang, Shuai Yang, Yiming Luo, et al. Native video-action pretraining for generalizable robot control. *arXiv preprint arXiv:2607.08639*, 2026. URL <https://arxiv.org/abs/2607.08639>.

[20] Motubrain Team. Motubrain 2.0: An agentic world action model with aligned and scaled data. Technical report, GensPI Technology, 2026. URL <https://www.motubrain.com/assets/motubrain-2-tech-report.pdf>.

[21] NVIDIA et al. GR00T 2: Scaling robot foundation models for generalization, dexterity, and adaptation. Whitepaper, NVIDIA, 2026. URL <https://research.nvidia.com/labs/gear/gr00t-2/assets/gr00t2_whitepaper.pdf>.

[22] Tianyuan Yuan, Zibin Dong, Yicheng Liu, and Hang Zhao. Fast-WAM: Do world action models need test-time future imagination? *arXiv preprint arXiv:2603.16666*, 2026. URL <https://arxiv.org/abs/2603.16666>.

[23] Shenyuan Gao, William Liang, Kaiyuan Zheng, Ayaan Malik, Seonghyeon Ye, et al. DreamDojo: A generalist robot world model from large-scale human videos. *arXiv preprint arXiv:2602.06949*, 2026.

[24] Weiji Xie, Jiakun Zheng, Jinrui Han, Jiyuan Shi, Weinan Zhang, Chenjia Bai, and Xuelong Li. TextOp: Real-time interactive text-driven humanoid robot motion generation and control. *arXiv preprint arXiv:2602.07439*, 2026. URL <https://arxiv.org/abs/2602.07439>.

[25] Davis Rempe, Mathis Petrovich, Ye Yuan, Haotian Zhang, Xue Bin Peng, et al. Kimodo: Scaling controllable human motion generation. *arXiv preprint arXiv:2603.15546*, 2026. URL <https://arxiv.org/abs/2603.15546>.

[26] Kaifeng Zhao, Mathis Petrovich, Haotian Zhang, Tingwu Wang, Siyu Tang, and Davis Rempe. ARDY: Autoregressive diffusion with hybrid representation for interactive human motion generation. *ACM Transactions on Graphics*, 45 (4), 2026. . URL <https://research.nvidia.com/labs/sil/projects/ardy/>.

[27] Tingwu Wang, Olivier Dionne, Michael De Ruyter, David Minor, Davis Rempe, Kaifeng Zhao, Mathis Petrovich, Ye Yuan, Chenran Li, Zhengyi Luo, Brian Robison, Xavier Blackwell, Bernardo Antoniazzi, Xue Bin Peng, Yuke Zhu, and Simon Yuen. MotionBricks: Scalable real-time motions with modular latent generative model and smart primitives. *arXiv preprint arXiv:2604.24833*, 2026. URL <https://arxiv.org/abs/2604.24833>.

[28] Joao Pedro Araujo, Yanjie Ze, Pei Xu, Jiajun Wu, and C. Karen Liu. Retargeting matters: General motion retargeting for humanoid motion tracking, 2025. URL <https://arxiv.org/abs/2510.02252>.

[29] Zhengyi Luo, Ye Yuan, Tingwu Wang, Chenran Li, Fernando Castañeda, Sirui Chen, Zi-Ang Cao, Jiefeng Li, David Minor, Qingwei Ben, Jinhyung Park, David Sami, Zi Wang, Xingye Da, Runyu Ding, Cyrus Hogg, Lina Song, Edy Lim, Eugene Jeong, Tairan He, Haoru Xue, Wenli Xiao, Simon Yuen, Jan Kautz, Yan Chang, Umar Iqbal, Linxi Jim Fan, and Yuke Zhu. Sonic: Supersizing motion tracking for natural humanoid whole-body control. *Science Robotics*, 11 (117): eaed4592, 2026. . URL <https://arxiv.org/abs/2511.07820>.

[30] Haoran Jiang, Jin Chen, Qingwen Bu, Li Chen, Modi Shi, Yanjie Zhang, Delong Li, Chuanzhe Suo, Chuang Wang, Zhihui Peng, and Hongyang Li. WholeBodyVLA: Towards unified latent VLA for whole-body loco-manipulation control. In *International Conference on Learning Representations*, 2026. URL <https://arxiv.org/abs/2512.11047>.

[31] Zehong Shen, Huaijin Pi, Yan Xia, Zhi Cen, Sida Peng, Zechen Hu, Hujun Bao, Ruizhen Hu, and Xiaowei Zhou. World-grounded human motion recovery via gravity-view coordinates. In *SIGGRAPH Asia Conference Proceedings*, 2024.

[32] Tianxing Chen, Yue Chen, Zixuan Li, Junyuan Tang, Kailun Su, Haoran Lu, Weijie Wan, Baijun Chen, Songling Liu, Haowen Yan, Honghao Su, Zhiyang Dou, Kaixuan Wang, Dandan Zhang, Yunze Liu, Yan Qin, Qiwei Liang, Qiwei Wu, Zijian Lin, Wenwei Lin, Yuran Wang, Minghua He, Tianshu Wu, Ruihai Wu, Jingquan Zhou, Kai-Chong Lei, Haibao Yu, Yuanfeng Ji, Weiyang Jin, Guanyu Lin, Xiaofan Li, Qi Xiong, Renjing Xu, Zhongyu Li, Wenhao Chai, Enze Xie, Ziwei Wang, Yao Mu, Hao Dong, Wojciech Matusik, Mingyu Ding, Wenbo Ding, Ping Luo, and Masayoshi Tomizuka. RoboDojo: A unified sim-and-real benchmark for comprehensive evaluation of generalist robot manipulation policies. *arXiv preprint arXiv:2607.04434*, 2026. URL <https://arxiv.org/abs/2607.04434>.

[33] Chenghao Yin, Da Huang, Di Yang, Jichao Wang, Junhui Wu, Nanshu Zhao, Tong Ran, Zhijun Li, Gang Zhao, Linting Guo, Rui Feng, Sheng Zhang, Tianyu Jiang, Wenjun Sun, Yongxin Su, Zhaobo Liu, Zheyuan Xing, Sukai Wang, Yue Zhou, Qihan Jiang, Jianhua Jiang, Chuang Men, Yuxiang Yan, Daizhen Lv, Kunyu Yu, Yongjian Shen, Tianxiang Zhu, Siying Zhang, Wenhao Wang, Jun Zhao, Bowen Jiang, Zhi Zeng, Maoqing Yao, and Qian Wang. RoboColiseum: Co-evolution of simulation, evaluation, and models. *arXiv preprint arXiv:2611.27042*, 2026.

[34] Hanwen Wang, Weizhi Zhao, Xiangyu Wang, Siyuan Huang, He Lin, Boyuan Zheng, Rongtao Xu, Gang Wang, Yao Mu, He Wang, Lue Fan, Hongsheng Li, Zhaoxiang Zhang, and Tieniu Tan. DexJoCo: A benchmark and toolkit for task-oriented dexterous manipulation on MuJoCo. *arXiv preprint arXiv:2605.16257*, 2026. URL <https://arxiv.org/abs/2605.16257>.

[35] Yinxi Wang, Yiming Zhang, Jiaming Liu, Hao Chen, Zeping Xi, Zean Xi, Yankai Shu, Peiyuan Zhi, Zihan Yang, Chenyang Gu, Sixiang Chen, Huajie Tan, and Shanghang Zhang. SomaWAM: Learning how the body meets the world. *arXiv preprint arXiv:2612.04358*, 2026. URL <https://arxiv.org/abs/2612.04358>.

[36] Songlin Wei, Zhenhao Ni, Jie Liu, Zhenyu Zhao, Junjie Ye, Hongyi Jing, Junkai Xia, Xiawei Liu, Michael Leong, Liang Heng, Di Huang, and Yue Wang. SIMPLE: Simulation-based policy learning and evaluation for humanoid loco-manipulation. *arXiv preprint arXiv:2606.08278*, 2026. URL <https://arxiv.org/abs/2606.08278>.
