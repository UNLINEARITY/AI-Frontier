---
id: toyota_research_institute:mixed-initiative-hierarchical-robot-control--arxiv-v1--source-7b00ca3e
title: Mixed-Initiative Hierarchical Robot Control with Procedural Memory
source_url: https://arxiv.org/abs/2612.08595v1
source_sha256: 7b00ca3ee9ea05f58f33b715ae4c7091e1cac3a5392432c6d8dcf3441803e4a7
arxiv_id: 2612.08595
arxiv_version: v1
arxiv_eprint_sha256: ef61047e559af29e42b0a1f420bc5b734a95d95738e5d13bf0c36fa6f772fedd
arxiv_main_tex: main.tex
---
# Mixed-Initiative Hierarchical Robot Control with Procedural Memory

Yinpei Dai$^{1,2,\dagger}$ Jean Mercat$^{2}$ Isabella Huang$^{2}$ Shanmuga Harikumar$^{2}$\
**Paarth Shah$^{2}$** **Joyce Chai$^{1}$** **Kushal Arora$^{2,\ddagger}$**\
$^{1}$University of Michigan $^{2}$Toyota Research Institute\
{yinpei.dai.pi, kushal.arora}@tri.global

**Abstract**

Hierarchical robot policies typically combine a vision-language model (VLM) for high-level reasoning with a vision-language-action model (VLA) for low-level control. However, these systems remain largely VLM-driven, with limited feedback from execution progress and little reuse of accumulated experience. We introduce MIRA (Mixed-Initiative Reasoning and Action), a hierarchical framework that coordinates reasoning, action, and procedural memory. System 1 jointly predicts robot actions and subgoal execution progress, enabling the VLA to help determine when further deliberation is needed. System 2 operates in three modes (planning, execution, and summary) to maintain milestone-level plans, generate fine-grained subgoals, monitor execution, and distill demonstrations into reusable task recipes. On RoboCasa365, MIRA achieves 45.5% success compared with 16.9% for the released $\pi_{0.5}$ baseline, and language steering further improves success to 53.7%. On unseen task compositions specified by short goals, a task recipe extracted from a single demonstration video improves success from 3.5% to 9.6%, reaching 16.7% with language steering, without parameter updates. Furthermore, integrating the frozen System 1 into an agentic coding harness achieves 87.9% success while delegating 71.4% of control steps to the learned policy. These results highlight the benefits of coordinating reasoning, action, and procedural memory for long-horizon robot manipulation. Code is available at <https://github.com/yinpei-tri-pi/sys1_sys2>.

# 1 Introduction

Vision-language-action (VLA) models have emerged as a promising route toward general-purpose robot policies that map visual observations and language goals directly to actions \[24, 6\]. Yet long-horizon manipulation requires more than reactive control: a robot must track what has happened and what remains to be done, determine when an ongoing behavior has completed, and distill reusable knowledge from prior experience. This naturally motivates hierarchical architectures, where a high-frequency VLA serves as a reactive System 1 and a lower-frequency vision-language model (VLM) acts as a deliberative System 2 \[36, 18, 42, 35, 29\]. Such hierarchies provide a natural interface between fast motor control and slower reasoning, but also raise two practical questions: *when should the system think, and what should it remember during and across episodes?*

Existing hierarchical systems remain largely *VLM-initiated*: System 2 generates a language subgoal, while System 1 passively executes it until the next high-level invocation. This handoff is typically governed by a fixed query frequency \[36, 35\], an external success detector \[23, 22\], or a VLM-predicted execution duration \[22\]. As a result, the low-level policy has limited ability to communicate its own execution progress or determine when further deliberation is needed. Meanwhile, repeatedly generating only the next command can bias System 2 toward shallow, reactive reasoning rather than maintaining a structured view of task progress and execution history, while also introducing redundant high-level queries. Beyond the current episode, cross-episode experience reuse remains comparatively underexplored. These limitations motivate a hierarchy that can both determine *when* deliberation is needed and preserve useful task knowledge within and across episodes.

We propose <span class="smallcaps">Mira</span> (**Mi**xed-Initiative **R**easoning and **A**ction), a hierarchical robot policy that couples mixed-initiative control with procedural memory. The central idea is intuitive: *System 1 predicts actions and helps decide when to think, while System 2 determines what to reason about and what to remember*. Within an episode, *Plan Mode* constructs an active procedural memory as a milestone-level task plan, while *Execution Mode* maintains and updates its progress and decomposes the active milestone into fine-grained subgoals. Meanwhile, System 1 jointly predicts robot actions and normalized execution progress, allowing its execution state to trigger further deliberation. Across episodes, *Summary Mode* narrates a demonstration and consolidates it into a compact task recipe, providing long-term procedural memory for future planning. MIRA therefore maintains procedural knowledge both online during execution and across repeated task experiences.

To train these capabilities, we develop an automatic task segmentation and annotation pipeline that converts robot trajectories into milestone plans, fine-grained subgoals, narrations, progress supervision, and task recipes. We instantiate <span class="smallcaps">Mira</span> with $\pi_{0.5}$ \[6\] as System 1 and Qwen3-VL \[3\] as System 2. On RoboCasa365, the base <span class="smallcaps">Mira</span> system improves the $\pi_{0.5}$ baseline from 16.9% to 45.5% success, and lightweight language steering further raises performance to 53.7%. More importantly for memory-driven adaptation, on composite-unseen tasks, procedural memory extracted by System 2 from a single demonstration video improves one-shot success from 3.5% to 9.6%, and reaches 16.7% when combined with language steering, all without parameter updates. We further demonstrate the reusability of System 1 by integrating it into HexaShell \[16\], an agentic coding harness, achieving 87.9% success compared with its reported 85.6%, with System 1 executing 71.4% of all control steps.

In summary, our main contributions are:

- A mixed-initiative System 1/System 2 hierarchy where System 1 predicts actions and execution progress to help determine *when* deliberation should resume;

- A multi-mode System 2 for planning, execution, and summary, maintaining within-episode task structure and reusable cross-episode procedural memory;

- An automatic hierarchical annotation pipeline and experiments demonstrating strong long-horizon control, one-shot experience reuse, and the reusability of learned skills in an agentic harness.

![](images/ec3992b58116e73aba452fe821a88c73d6a5c61dd01259cfb9da4bcf020e8fc5.webp)

Figure 1: **Overview of MIRA.** System 2 operates in three modes: *Plan Mode* generates milestone plans, *Execution Mode* produces fine-grained subgoals and estimated execution length, and *Summary Mode* distills completed demonstrations into reusable task recipes. System 1 executes subgoals while predicting progress, enabling mixed-initiative communication between systems.

# 2 Related Work

#### Hierarchical vision-language-action models.

Large vision-language-action models (VLAs) map observations and instructions directly to robot actions across diverse tasks \[24, 6, 35, 11\]. Hierarchical approaches augment these policies with language-based reasoning. SayCan \[1\] selects skills using learned affordances, Inner Monologue \[23\] incorporates execution feedback into reasoning, and RT-H \[5\] introduces intermediate language motions. More recent methods pair VLM-based reasoning with low-level robot policies. RACER \[12\] guides waypoint-based control, Hi-Robot \[36\] generates language commands for $\pi_{0.5}$ and supports free-form human interaction, and RoboCerebra \[18\] monitors execution and revises subgoals. These systems largely follow a top-down hierarchy, where high-level reasoning determines what to execute and when to intervene.

#### Mixed-initiative interaction.

Mixed-initiative interaction has been extensively studied in dialogue systems, where either participant can take the initiative to guide task completion or resolve uncertainties  \[44, 2, 21, 43, 19, 20\]. Recent full-duplex dialogue systems further enable flexible turn-taking and interruption  \[27, 33, 38, 15, 49\]. Such bidirectional coordination between reasoning and action remains less explored in hierarchical robot control. Recent studies investigate adaptive reasoning through visual completion signals or action uncertainty  \[9, 47\], as well as completion- and progress-aware subtask transitions  \[46, 30\]. <span class="smallcaps">Mira</span> builds on these ideas by jointly predicting actions and execution progress, enabling the low-level policy to initiate high-level deliberation for execution assessment and plan revision.

#### Memory and experience reuse.

Robot memory supports both within-episode execution and cross-episode experience reuse  \[42, 10, 13, 14\]. MemoryVLA \[37\] maintains perceptual and cognitive memory banks, MemER \[40\] retrieves task-relevant keyframes, and MEM \[42\] combines short-term visual memory with long-term textual memory. RoboMME \[13\] benchmarks memory capabilities and provides memory-augmented $\pi_{0.5}$ baselines. For experience reuse, RICL \[39\] retrieves relevant demonstration segments, while ViVLA \[7\] and GEN-1.5 \[17\] condition action policies directly on demonstrations. <span class="smallcaps">Mira</span> maintains within-episode procedural memory through an evolving milestone plan and distills demonstrations into reusable language-based task recipes, enabling experience reuse through high-level reasoning without requiring the low-level policy to process demonstration videos or actions.

#### Trajectory segmentation and annotation.

Training hierarchical policies requires decomposing demonstrations into semantically meaningful subtasks. MimicGen \[31\] identifies object-centric boundaries using task-specific signals, while UVD \[48\] detects boundaries through changes in pretrained visual representations. Recent methods provide richer semantic supervision. RoboAnnotatorX \[25\] annotates long-horizon demonstrations, RoboInter \[26\] provides dense intermediate representations, IVLR \[28\] augments UVD segments with interleaved reasoning traces, and Cortex \[34\] organizes annotations around executable skills. Our pipeline combines visual-semantic boundaries with gripper and end-effector motion cues, and leverages a pretrained VLM to refine segmentation and generate hierarchical annotations.

# 3 Hybrid Trajectory Segmentation and Annotation

Long-horizon manipulation tasks can be decomposed into a hierarchy of *milestones* (e.g., *“open the fridge door”*), each consisting of finer-grained *subgoals* (e.g., *“grasp the door handle”* and *“pull the door open”*). Training a hierarchical policy requires milestone plans and temporally aligned subgoal annotations, which are typically absent from raw robot demonstrations. We therefore develop an automatic two-stage pipeline (Fig. 2) that first identifies candidate subgoal boundaries using complementary robot-state and visual cues, then employs a VLM to merge semantically coherent clips and generate hierarchical annotations.

#### Candidate boundary detection.

We identify candidate boundaries from three complementary sources. First, *coarse state boundaries* are detected at gripper opening and closing events of either arm, capturing transitions associated with grasping and releasing objects (). Second, *fine state boundaries* are identified from transitions between moving and near-stationary end-effector states within each coarse segment, capturing finer motion phases such as reaching, transport, and alignment (). Third, *semantic boundaries* are detected using UVD \[48\] within each coarse segment, capturing changes in visual representations that may not be apparent from robot-state signals alone (). We combine these boundaries and consolidate near-duplicates to produce an over-segmentation of each demonstration into short clips (). This stage favors boundary coverage over semantic precision, leaving potentially redundant boundaries for subsequent refinement.

#### Semantic merging and annotation.

Given the task instruction, initial scene, and sequence of candidate clips, a VLM annotator (Gemini 3.1 Pro) identifies adjacent clips that belong to the same semantic action and merges them accordingly (). Rather than predicting temporal boundaries from scratch, the VLM refines the proposed segmentation and assigns semantic labels to the resulting clips. Specifically, it generates an initial-scene description, a milestone-level plan, fine-grained subgoals aligned with the merged clips, and clip-level narrations. Each milestone corresponds to a contiguous sequence of subgoals, establishing temporal alignment between the two levels of the hierarchy. We additionally assign each subgoal a progress target that increases linearly from 0 to 1 over its duration. These annotations provide supervision for both levels of <span class="smallcaps">Mira</span> (Sec. 4): subgoal progress targets train System 1 to estimate execution progress, while milestone plans, subgoals, narrations, and task recipes provide training examples for System 2 (Appendix A).

![](images/d8e076644ed21025e84e4cd577e9bd35522515118fda41e89c21b557bc6d4caf.webp)

Figure 2: **Hybrid trajectory segmentation and annotation.** Illustration on a bimanual manipulation demonstration (593 frames). *Segmentation:*  Gripper events define coarse boundaries;  end-effector motion transitions introduce finer boundaries; and  UVD identifies additional visual-semantic boundaries.  Their union produces 20 candidate clips. *Annotation:*  A VLM merges semantically coherent clips (discarded boundaries marked by <span style="color: B03030"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math></span>), retaining 9 of 19 candidate boundaries. The resulting 10 subgoals are organized into 4 milestones, with linear progress targets assigned to each subgoal. The VLM also generates an initial-scene description, milestone plan, and clip-level narrations (bottom).

# 4 <span class="smallcaps">Mira</span>: Mixed-Initiative Reasoning and Action

![](images/76774d12b08987e58a102907e23b429e16b978b9ed88ec3bd8ba47517bb1c392.webp)

Figure 3a: System 2: one VLM with three modes, all formulated as visual QA problems.

![](images/d85d1f52c194c1f09ec530545555ec12bda4d3f946dc0d58ca3f408cf8725677.webp)

Figure 3b: System 1: <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0.5</mn></msub><annotation encoding="application/x-tex">\pi_{0.5}</annotation></semantics></math> (left) adapted to predict progress (right).

Figure 3: **Model architectures of <span class="smallcaps">Mira</span>.** (a) System 2 uses a single VLM shared across Plan, Execution, and Summary Modes. Each mode follows a unified visual question-answering format with a mode-specific system prompt, image or video observations, and a textual query, producing structured reasoning outputs. (b) System 1 extends <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0.5</mn></msub><annotation encoding="application/x-tex">\pi_{0.5}</annotation></semantics></math> with subgoal-conditioned inputs, including an anchor image and execution metadata. Its flow-matching action expert jointly predicts robot actions and subgoal progress, enabling progress-aware handoffs to System 2.

We introduce <span class="smallcaps">Mira</span>, a hierarchical robot policy that coordinates high-level reasoning, low-level control, and experience reuse through two interacting systems. Given a task goal $g$, the robot receives multi-view observations $o_t$ and proprioceptive state $s_t$, and predicts actions $a_t$. As illustrated in Fig. 1, <span class="smallcaps">Mira</span> consists of a deliberative System 2 that maintains a hierarchical task plan and a reactive System 1 that executes fine-grained subgoals. Unlike conventional VLM-driven hierarchies, <span class="smallcaps">Mira</span> allows System 1 to initiate reasoning based on its own execution progress, rather than relying solely on high-level decisions or fixed intervention intervals.

At the beginning of an episode, System 2 generates a milestone-level plan from the task goal and initial observations, optionally incorporating a task recipe extracted from a previous demonstration. It then selects a fine-grained subgoal $z$ and estimates its execution length $\hat{L}$. Conditioned on this subgoal, System 1 predicts robot actions together with execution progress $p_t \in [0,1]$: $$\begin{equation}
    (a_t, p_t) =
    \pi_{\mathrm{S1}}
    \big(o_t, o^{\mathrm{anc}}, s_t, g, z, \hat{L}\big),
\end{equation}$$ where $o^{\mathrm{anc}}$ is an anchor observation captured at the beginning of the current subgoal. When progress or motion signals indicate that execution should be reassessed, System 1 hands control back to System 2, which evaluates the outcome, updates the plan, and issues the next subgoal. This cycle continues until System 2 determines that the task is complete. In this way, System 1 helps determine *when to think*, while System 2 determines *what to do* and *what to remember*.

## 4.1 System 2: Multi-Mode Reasoning

System 2 is instantiated as a VLM operating in three modes: *Plan*, *Execution*, and *Summary*. As shown in Fig. 3, all three modes share a visual question-answering formulation, with a mode-specific system prompt, visual context, and a textual query. Plan Mode processes the initial multi-view image, whereas Execution and Summary Modes process video clips. The model generates structured responses using tags such as `<plan>`, `<judge>`, and `<subgoal>`, which are parsed into the corresponding outputs. This unified formulation allows the three reasoning functions to share model parameters and be trained jointly. More details can be found in Appendix B.

#### Plan Mode: Milestone planning.

Plan Mode takes the task goal and initial scene as input and generates a milestone-level plan describing the major stages needed to complete the task. Each milestone represents a meaningful task outcome, such as opening a container or placing an object, rather than an individual robot motion. The plan is maintained as explicit working memory throughout execution, allowing subsequent decisions to track completed milestones and remaining steps. When a task recipe from a previous demonstration is available, Plan Mode additionally uses it to guide the plan for the current scene.

#### Execution Mode: Subgoal selection and monitoring.

Execution Mode translates milestone plans into executable subgoals and monitors their completion. It is invoked immediately after planning and whenever System 1 requests a handoff. Given the task goal, current plan, robot status, and most recent execution clip, it performs three functions: (1) assesses the previous subgoal as `completed`, `incomplete`, or `failed`; (2) updates the milestone checklist and expands the active milestone into finer-grained subgoals; and (3) selects the next subgoal $z$ together with an estimated execution length $\hat{L}$, discretized into 16 bins. By maintaining and updating the same plan across handoffs, Execution Mode preserves long-horizon task context while adapting subsequent actions to observed outcomes.

#### Summary Mode: Experience distillation.

Beyond online task execution, Summary Mode converts demonstration videos into reusable procedural memory. Given a segmented demonstration, it generates a narration for each clip conditioned on the preceding narrations, then summarizes the trajectory into a compact task recipe. The recipe captures procedural information such as action order, relevant object relationships, preconditions, and arm choices. During subsequent tasks, this recipe is provided to Plan Mode to guide milestone planning. Unlike approaches that directly condition action generation on past demonstrations, <span class="smallcaps">Mira</span> transfers experience through language-level planning, without requiring System 1 to process demonstration videos or actions.

## 4.2 System 1: Progress-Aware VLA

We instantiate System 1 by extending $\pi_{0.5}$ \[6\], which consists of a VLM expert for visual-language encoding and a flow-matching action expert for generating robot action chunks. As illustrated in Fig. 3, we retain the original architecture while modifying its inputs and outputs to support subgoal-conditioned control and progress prediction.

#### Subgoal-conditioned inputs.

In addition to the current observations and task goal, System 1 receives two forms of subgoal-specific context. First, an *anchor image* captured at the start of the current subgoal provides a visual reference for tracking changes during execution. Second, the language prompt includes the subgoal instruction and execution metadata, including the estimated length $\hat{L}$, the robot state at subgoal initiation, the current state, and gripper status. Together, these inputs provide both the intended behavior and the temporal context needed to estimate its progress. Prompt details can be found in Appendix C.

#### Joint action and progress prediction.

We augment each action in the predicted chunk with an additional scalar representing subgoal execution progress. The action expert therefore jointly predicts robot actions and progress through the same flow-matching process, without introducing additional prediction heads or training objectives. Following Sec. 3, progress supervision is defined by a linear increase from 0 to 1 over each annotated subgoal segment. Through joint training, System 1 learns to estimate how far execution has advanced while generating the corresponding actions. At inference time, these predictions provide an explicit signal for deciding when to return control to System 2.

## 4.3 Mixed-Initiative Handoff and Language Steering

#### Progress-aware handoff.

Rather than invoking System 2 at fixed intervals, <span class="smallcaps">Mira</span> allows System 1 to initiate a handoff based on three conditions: (1) predicted subgoal progress approaches completion, (2) end-effector commands remain near zero without gripper events, indicating convergence or stalled execution, or (3) execution exceeds a timeout proportional to the estimated subgoal length $\hat{L}$. The first two conditions require sustained evidence over multiple steps to avoid premature handoffs (see Appendix D). A handoff does not imply success; instead, System 2 evaluates the execution clip and determines whether to advance, retry, or revise the current subgoal. This enables System 1 to determine *when to think*, while System 2 decides *how to proceed*.

#### Language steering.

The language interface between System 1 and System 2 also enables lightweight corrections without retraining either model. We introduce heuristic steering rules that modify the subgoals generated by System 2 in response to common execution failures. For example, the system may request a regrasp after an unsuccessful grasp, repeat a button press when its effect is uncertain, or retry the last milestone if the plan is exhausted but the episode remains active. These interventions operate entirely through language instructions, allowing high-level reasoning to redirect low-level behavior without directly modifying the action predictions.

# 5 Experiments

We first assess annotation quality, then investigate four questions: (RQ1) whether mixed-initiative coordination improves long-horizon manipulation, (RQ2) whether language steering enables test-time correction, (RQ3) whether a single video provides reusable procedural memory, and (RQ4) whether System 1 can serve as a reusable skill when an agentic coding harness replaces the trained System 2.

0.49

| Method | Miss.$\downarrow$ | Gran.$\downarrow$ | Broad$\downarrow$ | Clean$\uparrow$ |
|:---|:--:|:--:|:--:|:--:|
| Uniform | 24 | **4** | 37 | 52 |
| Weighted | 32 | 9 | 30 | 53 |
| UVD | 39 | 17 | **21** | 49 |
| Ours | **21** | 11 | **21** | **61** |

Table 1: **Human evaluation of annotations** (% of judgments). (a) Plans with missing steps, too granular, too broad, or free of all three issues (clean). (b) Subgoals that name the correct object and action, show the action only partially, include extra actions, or are fully aligned with the clip.

0.49

| Method | Corr.$\uparrow$ | Partial$\downarrow$ | Extra$\downarrow$ | Aligned$\uparrow$ |
|:---|:--:|:--:|:--:|:--:|
| Uniform | 83 | 25 | 31 | 48 |
| Weighted | 80 | 43 | 36 | 32 |
| UVD | 82 | 31 | 28 | 47 |
| Ours | **91** | **24** | **16** | **62** |

Table 1: **Human evaluation of annotations** (% of judgments). (a) Plans with missing steps, too granular, too broad, or free of all three issues (clean). (b) Subgoals that name the correct object and action, show the action only partially, include extra actions, or are fully aligned with the clip.

| System 1 input | Overall | Atomic-seen | Comp.-seen | Comp.-unseen |
|:---|:--:|:--:|:--:|:--:|
| Full context | **29.5** | 56.9 | 14.7 | **13.4** |
| w/o anchor image | 28.7 | **59.2** | **15.3** | 7.8 |
| w/o metadata | 23.1 | 46.4 | 12.2 | 7.8 |
| w/o robot state | 24.8 | 53.3 | 10.9 | 6.6 |
| w/o task goal | 21.6 | 43.6 | 10.6 | 7.8 |
| w/o estimated length ($\hat{L}$) | 26.1 | 56.4 | 9.7 | 8.4 |

Table 2: **System 1 ablations** (%) under our open-loop protocol (Appendix C). Each row removes one input.

| Backbone | Tuning | Plan$\uparrow$ | Subgoal$\uparrow$ | Judge$\uparrow$ | Est. len.$\uparrow$ | Thought$\uparrow$ | Narration$\uparrow$ | Summary$\uparrow$ | No-video drop |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Qwen3.5-4B | Full | 65.3 | 86.0 | 89.9 | 57.2 | .404 | .326 | .416 | $-$10.1 |
| Qwen3.5-4B | LoRA | 65.5 | 87.0 | 89.9 | 53.5 | .407 | .349 | **.423** | $-$3.5 |
| Qwen3-VL-4B | Full | **70.5** | **92.5** | **95.7** | 61.7 | .421 | **.464** | .416 | $-$9.1 |
| Qwen3-VL-4B | LoRA | 70.3 | 92.4 | 95.5 | **63.1** | **.422** | .458 | .422 | $-$8.2 |

Table 3: **System 2 ablations** (offline, held-out target-split data). Plan and Subgoal are LLM-judge scores (%); Judge and Est. len. are exact-match accuracies (%); Thought, Narration, and Summary are BLEU. No-video drop measures the average change (in percentage points) across Plan, Subgoal, Judge, and Est. len. when video inputs are withheld. More negative values indicate greater reliance on visual information.

## 5.1 Annotation Quality

We evaluate annotation quality through a Prolific [^1] study covering 30 episodes from RoboCOIN \[45\], LBM \[4\], and RoboCasa \[32\] (10 each). In total, 269 participants provided 3,447 responses, with three judgments per item (see Appendix A.1). We compare four strategies for preparing visual inputs for Gemini-3.1-Pro-based annotation. Uniform sampling selects up to 20 evenly spaced frames from each video, while weighted sampling selects keyframes based on gripper motion speed, sampling more densely during faster movements. UVD uses only visual-semantic boundaries to segment the video. Our method combines UVD boundaries with gripper open/close transitions and end-effector motion cues. Compared with these alternatives, our method produces the highest proportions of clean milestone plans (61% vs. 49-53%) and fully aligned subgoals (62% vs. 32-48%; Table 1), while reducing missing plan steps and extraneous subgoal actions.

## 5.2 Model Selection and Experimental Setup

We first determine which inputs System 1 needs for reliable execution and which backbone and fine-tuning strategy best support System 2’s reasoning modes. To limit the cost of configuration selection, we conduct System 1 input ablations using 10% of the training data (the full training set contains 33M samples) before full-scale training. For System 2, we compare fully trained models on a validation set.

#### System 1 input design.

We train each configuration on 3.3M samples and evaluate it under an open-loop protocol: System 1 executes annotated subgoals sequentially, without System 2, and is scored by episode success. Providing annotated subgoals isolates the effect of low-level input design from high-level planning errors. As shown in Table 2, the full configuration achieves the highest overall success of 29.5%. Removing the task goal, execution metadata, or robot state reduces success by 7.9, 6.4, and 4.7 percentage points, respectively. The anchor image improves composite-unseen success from 7.8% to 13.4%, while removing the estimated subgoal length from the input prompt reduces overall success from 29.5% to 26.1%. We therefore retain all inputs for full-scale System 1 training.

#### System 2 backbone selection.

We compare Qwen3-VL-4B and Qwen3.5-4B under full fine-tuning and LoRA, using 1.1M multimodal examples spanning all three modes. Validation results in Table 3 show that fully fine-tuned Qwen3-VL-4B performs best on planning (70.5%), subgoal prediction (92.5%), execution judgment (95.7%), and narration (0.464 BLEU). Removing video reduces average prediction performance by 3.5–10.1 percentage points, indicating that the models make use of visual information beyond the available language context. These results motivate our choice of fully fine-tuned Qwen3-VL-4B with video inputs as System 2.

#### Full-scale training and evaluation.

With both configurations selected, we then train the final <span class="smallcaps">Mira</span> system on the full RoboCasa365 pretraining split and evaluate it on the target split \[32\], comprising 50 tasks: 18 atomic-seen, 16 composite-seen, and 16 composite-unseen. We evaluate 30 episodes per task (1,500 in total) and report closed-loop success rates, comparing with the leaderboard results.

## 5.3 RQ1: Closed-Loop Performance

As shown in Table 4, <span class="smallcaps">Mira</span> achieves 45.5% overall success, compared with 16.9% for the released $\pi_{0.5}$ baseline (a gain of 28.6 percentage points and approximately 2.7 times the success rate). Despite the limited standalone performance of $\pi_{0.5}$ on RoboCasa365, integrating it into our mixed-initiative hierarchy yields competitive performance with more extensively pretrained models, particularly when combined with language steering. Starting from the released checkpoint, we train <span class="smallcaps">Mira</span> using only RoboCasa demonstrations and their automatically generated annotations, without additional large-scale external pretraining. These results highlight the substantial gains achievable by equipping an existing policy with progress awareness, high-level planning, and execution monitoring. Success increases from 7.1% to 42.7% on composite-seen tasks and from 1.2% to 18.5% on composite-unseen tasks, demonstrating the hierarchy’s effectiveness on multi-stage tasks and unfamiliar task compositions. Removing the anchor image reduces overall success from 45.5% to 39.2%, indicating its role in supporting execution. Figure 4 illustrates how System 1 tracks progress and initiates handoffs to System 2 for execution assessment and plan updates.

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
| Policy | Overall | Atomic-seen | Comp.-seen | Comp.-unseen |
|  | \(50\) | \(18\) | \(16\) | \(16\) |
| Xiaomi-Robotics-1 \[41\] | **57.4** | **80.2** | **57.1** | **32.1** |
| ABot-M0.6 \[8\] | 46.6 | <u>79.4</u> | 48.3 | 7.9 |
| ABot-M0.5 \[8\] | 40.3 | 75.6 | 37.7 | 3.3 |
| $\pi_{0.5}$ \[6\] | 16.9 | 39.6 | 7.1 | 1.2 |
| <span class="smallcaps">Mira</span> w/o anchor | 39.2 | 68.7 | 32.1 | 13.1 |
| <span class="smallcaps">Mira</span> | 45.5 | 71.9 | 42.7 | 18.5 |
| <span class="smallcaps">Mira</span> + steering | <u>53.7</u> | <u>79.4</u> | <u>54.4</u> | <u>24.0</u> |

Table 4: **Closed-loop task success rates (%) on RoboCasa365.** Parentheses indicate task counts. Top: public leaderboard results; bottom: $\pi_{0.5}$ baseline and <span class="smallcaps">Mira</span> variants. “+ steering” applies the rules in Sec. 5.4. Best results are **bolded** and second-best results are <u>underlined</u> (including ties).

![](images/332d68d2bf8df3b154ac54d1f07d8c15ca4ad630e733937b8117ad6f7141c30e.webp)

Figure 4: **Closed-loop rollout of <span class="smallcaps">Mira</span> on *GarnishPancake*.** *Left:* The milestone plan, active subgoal, and structured System 2 response, including its execution assessment and updated subgoal. *Right:* Multi-view observations and the subgoal progress predicted by System 1. When the handoff condition is met, System 2 assesses the preceding execution clip before deciding how to proceed.

| Language steering rule | Overall | Atomic-seen | Comp.-seen | Comp.-unseen |
|:---|:--:|:--:|:--:|:--:|
| None (<span class="smallcaps">Mira</span>) | 45.5 | 71.9 | 42.7 | 18.5 |
| \+ regrasp | 46.5 | 72.2 | 44.2 | 19.8 |
| \+ press again | 46.5 | 72.6 | 43.5 | 20.0 |
| \+ retry last milestone | 51.1 | 79.1 | 44.0 | **26.7** |
| \+ all | **53.7** | **79.4** | **54.4** | 24.0 |

Table 5: **Language steering** (success rate, %). Each intermediate row applies one rule independently to <span class="smallcaps">Mira</span>; the final row combines all rules. Steering edits plans or subgoals, not continuous actions.

| Task specification | System 2 modes | Comp.-unseen |
|:---|:---|:--:|
| Short goal | Plan + Exec. | 3.5 |
| Short goal + recipe | Plan + Exec. + Summary | 9.6 |
| Short goal + recipe + language steering | Plan + Exec. + Summary | **16.7** |
| <span style="color: gray">Full goal (reference)</span> | <span style="color: gray">Plan + Exec.</span> | <span style="color: gray">18.5</span> |

Table 6: **One-shot learning from a single video** on composite-unseen tasks (success rate, %). Summary Mode distills one demonstration per task into a recipe supplied to Plan Mode; System 1 receives no demonstration data. The full goal is shown for reference.

## 5.4 RQ2: Test-time Language Steering

As shown in Table 4, language steering further improves <span class="smallcaps">Mira</span>’s overall success from 45.5% to 53.7% without retraining either model, achieving more than three times the success rate of the released $\pi_{0.5}$ baseline. The largest gain occurs on composite-seen tasks, where success increases from 42.7% to 54.4%, demonstrating that language-level interventions can resolve additional execution failures within the existing hierarchy.

We steer execution through simple corrections to high-level plans and subgoals, such as retrying a grasp when the gripper width is near zero, repeating a button press when necessary, or retrying the last milestone when the plan is exhausted but the episode remains active. These interventions use available observations and the episode termination signal, without requiring privileged object states (Appendix E). Table 5 evaluates the contribution of each rule. Retrying the previous milestone provides the largest individual gain, raising overall success from 45.5% to 51.1% and composite-unseen success from 18.5% to 26.7%. Combining all rules achieves the highest overall success of 53.7%. These results highlight the practical value of the language interface, which enables execution corrections by revising what the robot should do next, without modifying continuous actions or model parameters.

## 5.5 RQ3: One-Shot Learning from a Single Video

We evaluate whether System 2 can distill a single successful demonstration video into a reusable recipe for each composite-unseen task. The original instructions already specify object locations and intermediate steps, leaving little procedural information to infer from the demonstration. To assess Summary Mode’s ability to extract this information, we reformulate the setting as one-shot learning: the model receives one demonstration video and a short task goal (e.g., *“garnish the pancake”*), with detailed instructions withheld (e.g., *“take the strawberry from the fridge and place it on top of the pancake, located on the dining counter."*). The demonstration is segmented using only video frames, without robot-state information. Summary Mode extracts a recipe from the video, which Plan Mode then uses to guide execution. System 1 receives no demonstration, and neither model is updated.

As shown in Table 6, the recipe raises success from 3.5% to 9.6%, and language steering further improves it to 16.7%, approaching the 18.5% achieved with full instructions. The *GarnishPancake* recipe, for example, recovers the required sequence from fridge opening to strawberry placement (Appendix B.4). These results demonstrate that a single video can provide actionable procedural memory without gradient updates.

| Method | Overall | Atomic-seen | Comp.-seen | Comp.-unseen |
|:---|:--:|:--:|:--:|:--:|
| HexaShell \[16\] | 85.6 | 91.1 | 85.0 | 80.0 |
| <span class="smallcaps">Mira</span> S1 + harness | **87.9** | **93.7** | **85.8** | **83.3** |

Table 7: **<span class="smallcaps">Mira</span>’s System 1 as a skill for an agentic harness.** Success rates (%) on RoboCasa365. The coding agent replaces System 2 and invokes System 1 through language subgoals. System 1 executes 71.4% of all control steps.

## 5.6 RQ4: System 1 as a Skill for an Agentic Harness

We investigate whether <span class="smallcaps">Mira</span>’s System 1 can serve as a reusable skill for agentic harnesses, where a frontier VLM writes code to control robots through perception and motion APIs. We extend HexaShell \[16\] with a single `robot.s1()` API that executes language subgoals using the frozen System 1, without retraining. The wrapper supplies the remaining inputs of Eq. 1 and applies the progress-aware handoff of Sec. 4.3. The coding agent replaces System 2, delegating subgoals to System 1 whenever possible while using scripted primitives for challenging steps, failure recovery, and scene setup. Appendix G provides implementation details. Integrating System 1 improves success from HexaShell’s reported 85.6% to 87.9% (Table 7), with the largest gain on composite-unseen tasks (+3.3 percentage points). Notably, System 1 executes 71.4% of all control steps, demonstrating that its learned closed-loop control can be effectively reused by a different high-level reasoner through language subgoals.

# 6 Conclusion

We presented <span class="smallcaps">Mira</span>, a mixed-initiative framework that integrates reasoning, action, and memory for long-horizon robot manipulation. System 1 tracks execution progress and determines *when to think*, while System 2 plans *what to do next*, monitors execution, and distills demonstrations into reusable procedural memory. On RoboCasa365, <span class="smallcaps">Mira</span> raises $\pi_{0.5}$’s success rate from 16.9% to 45.5%, and language steering further improves it to 53.7%. A single demonstration also improves performance on unseen task compositions by supplying procedural knowledge. Beyond the trained hierarchy, System 1 can serve as a reusable skill for an agentic coding harness, demonstrating its compatibility with different high-level reasoning systems. These findings support a hierarchy in which reasoning guides action and execution informs deliberation. Future work will use execution feedback to jointly improve both systems, allowing robots to refine their planning, control, and memory through experience.

## References

[1] Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Chuyuan Fu, Keerthana Gopalakrishnan, Karol Hausman, et al. Do as i can, not as i say: Grounding language in robotic affordances. In *Conference on Robot Learning*, 2022.

[2] James E. Allen, Curry I. Guinn, and Eric Horvitz. Mixed-initiative interaction. , 14(5):14–23, 1999.

[3] Shuai Bai, Yuxuan Cai, Ruizhe Chen, Keqin Chen, Xionghui Chen, Zesen Cheng, Lianghao Deng, Wei Ding, Chang Gao, Chunjiang Ge, et al. Qwen3-vl technical report. , 2025.

[4] Jose Barreiros, Andrew Beaulieu, Aditya Bhat, Rick Cory, Eric Cousineau, Hongkai Dai, Ching-Hsin Fang, Kunimatsu Hashimoto, Muhammad Zubair Irshad, Masha Itkina, et al. A careful examination of large behavior models for multitask dexterous manipulation. , 11(113):eaea6201, 2026.

[5] Suneel Belkhale, Tianli Ding, Ted Xiao, Pierre Sermanet, Quan Vuong, Jonathan Tompson, Yevgen Chebotar, Debidatta Dwibedi, and Dorsa Sadigh. Rt-h: Action hierarchies using language. , 2024.

[6] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Robert Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, et al. $\pi_{0.5}$: a vision-language-action model with open-world generalization. In *Proceedings of the Conference on Robot Learning*, 2025.

[7] Guangyan Chen, Meiling Wang, Qi Shao, Zichen Zhou, Weixin Mao, Te Cui, Minzhao Zhu, Yinan Deng, Luojie Yang, Zhanqi Zhang, Yi Yang, Hua Chen, and Yufeng Yue. See once, then act: Vision-language-action model with task learning from one-shot video demonstrations. , 2025.

[8] Ronghan Chen, Yandan Yang, Zuojin Tang, Dongjie Huo, Tong Lin, Haoning Wu, Haoyun Liu, Yuzhi Chen, Lulu Zheng, Botai Yuan, Tianlun Li, Mingxin Wang, Dekang Qi, Bin Hu, Wei Mei, Yuze Xuan, Haolong Yang, Yanqing Zhu, Mu Xu, Zhiheng Ma, and Xinyuan Chang. Abot-m0.5: Unified mobility-and-manipulation world action model. , 2026.

[9] Tongqing Chen, Hang Wu, Jiasen Wang, Xiaotao Li, and Lu Fang. : Breaking the reason-act cycle via completion-state gating. , 2026.

[10] Yinpei Dai, Run Peng, Sikai Li, and Joyce Chai. Think, act, and ask: Open-world interactive personalized robot navigation. In *2024 IEEE international conference on robotics and automation (ICRA)*, pages 3296–3303. IEEE, 2024.

[11] Yinpei Dai, Jayjun Lee, Yichi Zhang, Ziqiao Ma, Jed Yang, Amir Zadeh, Chuan Li, Nima Fazeli, and Joyce Chai. Aimbot: A simple auxiliary visual cue to enhance spatial awareness of visuomotor policies. , 2025.

[12] Yinpei Dai, Jayjun Lee, Nima Fazeli, and Joyce Chai. Racer: Rich language-guided failure recovery policies for imitation learning. In *2025 IEEE international conference on robotics and automation (ICRA)*, pages 15657–15664. IEEE, 2025.

[13] Yinpei Dai, Hongze Fu, Jayjun Lee, Yuejiang Liu, Haoran Zhang, Jianing Yang, Chelsea Finn, Nima Fazeli, and Joyce Chai. Robomme: Benchmarking and understanding memory for robotic generalist policies. , 2026.

[14] Yinpei Dai, Hongze Fu, Yuejiang Liu, Chelsea Finn, Nima Fazeli, and Joyce Chai. : Benchmarking memory generalization for robot policies, October 2026.

[15] Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, and Neil Zeghidour. Moshi: A speech-text foundation model for real-time dialogue. , 2024.

[16] Hongcheng Gao, Jianshu Zeng, Alex Zhou, Shijia Ge, Xuan Shangguan, Yazhe Wang, Yexing Wan, Zelin Zheng, Jay Zhu, Xiping Li, Di Wu, Yongli Wang, Lingyu He, Zhiqi Jia, Sihang Wu, and Xiao He. Hexashell: A thin harness for exploring the limits of vlm agents as robot coding agents. , 2026.

[17] Generalist Team. Gen-1.5: Embodied foundation models are one-shot learners. , 2026. August 19, 2026.

[18] Songhao Han, Boxiang Qiu, Yue Liao, Siyuan Huang, Chen Gao, Shuicheng Yan, and Si Liu. Robocerebra: A large-scale benchmark for long-horizon robotic manipulation evaluation. , 2025.

[19] Wanwei He, Yinpei Dai, Yinhe Zheng, Yuchuan Wu, Zheng Cao, Dermot Liu, Peng Jiang, Min Yang, Fei Huang, Luo Si, et al. Galaxy: A generative pre-trained model for task-oriented dialog with semi-supervised learning and explicit policy injection. In *Proceedings of the AAAI conference on artificial intelligence*, volume 36, pages 10749–10757, 2022.

[20] Wanwei He, Yinpei Dai, Min Yang, Jian Sun, Fei Huang, Luo Si, and Yongbin Li. Unified dialog model pre-training for task-oriented dialog understanding and generation. In *Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval*, pages 187–200, 2022.

[21] Eric Horvitz. Principles of mixed-initiative user interfaces. In *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*, pages 159–166, 1999.

[22] Jiaheng Hu, Mohit Shridhar, Caden Lu, Dhruv Shah, Hao-Tien Lewis Chiang, Jie Tan, and Annie Xie. What matters in orchestrating robot policies: A systematic study of hierarchical vla agents. , 2026.

[23] Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. Inner monologue: Embodied reasoning through planning with language models. In *Proceedings of the Conference on Robot Learning*, 2023.

[24] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan P. Foster, Pannag R. Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. Openvla: An open-source vision-language-action model. In *Proceedings of the Conference on Robot Learning*, 2025.

[25] Longxin Kou, Fei Ni, Yan Zheng, Peilong Han, Jinyi Liu, Haiqin Cui, Rui Liu, and Jianye Hao. Roboannotatorx: A comprehensive and universal annotation framework for accurate understanding of long-horizon robot demonstration. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 10353–10363, 2025.

[26] Hao Li, Ziqin Wang, Zi-han Ding, Shuai Yang, Yilun Chen, Yang Tian, Xiaolin Hu, Tai Wang, Dahua Lin, Feng Zhao, Si Liu, and Jiangmiao Pang. Robointer: A holistic intermediate representation suite towards robotic manipulation. In *International Conference on Learning Representations*, 2026.

[27] Ting-En Lin, Yuchuan Wu, Fei Huang, Luo Si, Jian Sun, and Yongbin Li. Duplex conversation: Towards human-like interaction in spoken dialogue systems. In *Proceedings of the 28th ACM SIGKDD Conference on Knowledge Discovery and Data Mining*, pages 3299–3308, 2022.

[28] Jinkun Liu, Haohan Chi, Lingfeng Zhang, Yifan Xie, YuAn Wang, Long Chen, Hangjun Ye, Xiaoshuai Hao, and Wenbo Ding. Thinking in text and images: Interleaved vision–language reasoning traces for long-horizon robot manipulation. , 2026.

[29] Isabella Liu, An-Chieh Cheng, Rui Yan, Geng Chen, Ri-Zhao Qiu, Xueyan Zou, Sha Yi, Hongxu Yin, Xiaolong Wang, and Sifei Liu. Long-horizon manipulation via trace-conditioned vla planning. , 2026.

[30] Yuanzhe Liu, Jingyuan Zhu, Yuchen Mo, Gen Li, Xu Cao, Jin Jin, Yifan Shen, Zhengyuan Li, Tianjiao Yu, Wenzhen Yuan, Fangqiang Ding, and Ismini Lourentzou. : Progress-aware policy learning via affordance reasoning for long-horizon robotic manipulation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 28096–28110, 2026.

[31] Ajay Mandlekar, Soroush Nasiriany, Bowen Wen, Iretiayo Akinola, Yashraj Narang, Linxi Fan, Yuke Zhu, and Dieter Fox. Mimicgen: A data generation system for scalable robot learning using human demonstrations. In *7th Annual Conference on Robot Learning*, 2023.

[32] Soroush Nasiriany, Sepehr Nasiriany, Abhiram Maddukuri, and Yuke Zhu. Robocasa365: A large-scale simulation framework for training and benchmarking generalist robots. , 2026.

[33] Tu Anh Nguyen, Eugene Kharitonov, Jade Copet, Yossi Adi, Wei-Ning Hsu, Ali Elkahky, Paden Tomasello, Robin Algayres, Benoît Sagot, Abdelrahman Mohamed, and Emmanuel Dupoux. Generative spoken dialogue language modeling. , 11:250–266, 2023.

[34] Jiaqi Peng, Xiqian Yu, Delin Feng, Yuqiang Yang, Wenzhe Cai, Jing Xiong, Manuel Y. Yang, Galnliker, Dibya Ghosh, Lachy Groom, Hausmn, Jinliang Zheng, Jiafei Cao, Xueyuan Wei, Karol Pang, Brian Ichter, et al. Cortex: A bidirectionally aligned embodied agent framework for long-horizon manipulation. , 2025Jiangmiao and Shen, Yuan and Wang, Tai.

[35] Physical Intelligence. $\pi_{0.7}$: a steerable generalist robotic foundation model with emergent capabilities. , 2026.

[36] Lucy Xiaoyang Shi, Brian Ichter, Michael Robert Equi, Liyiming Ke, Karl Pertsch, Quan Vuong, James Tanner, Anna Walling, Haohuan Wang, Niccolo Fusai, et al. Hi robot: Open-ended instruction following with hierarchical vision-language-action models. In *Proceedings of the International Conference on Machine Learning*, 2025.

[37] Hao Shi, Bin Xie, Yingfei Liu, Lin Sun, Fengrong Liu, Tiancai Wang, Erjin Zhou, Haoqiang Fan, Xiangyu Zhang, and Gao Huang. Memoryvla: Perceptual-cognitive memory in vision-language-action models for robotic manipulation. , 2026.

[38] Shuzheng Si, Wentao Ma, Haoyu Gao, Yuchuan Wu, Ting-En Lin, Yinpei Dai, Hangyu Li, Rui Yan, Fei Huang, and Yongbin Li. Spokenwoz: A large-scale speech-text benchmark for spoken task-oriented dialogue agents. , 36:39088–39118, 2023.

[39] Kaustubh Sridhar, Souradeep Dutta, Dinesh Jayaraman, and Insup Lee. Ricl: Adding in-context adaptability to pre-trained vision-language-action models. In *Proceedings of the Conference on Robot Learning*, 2025.

[40] Ajay Sridhar, Jennifer Pan, Satvik Sharma, and Chelsea Finn. Memer: Scaling up memory for robot control via experience retrieval. In *International Conference on Learning Representations*, 2026.

[41] Xiaomi Robotics Team, Jun Guo, Piaopiao Jin, Jason Li, Peiyan Li, Yingyan Li, Futeng Liu, Wanli Peng, Optimus Qin, Yifei Su, et al. Xiaomi-robotics-1: Scaling vision-language-action models with over 100k hours of real-world trajectories. , 2026.

[42] Marcel Torne, Karl Pertsch, Homer Walke, Kyle Vedder, Suraj Nair, Brian Ichter, Allen Z. Ren, Haohuan Wang, Jiaming Tang, Kyle Stachowicz, Karan Dhabalia, Michael Equi, Quan Vuong, Jost Tobias Springenberg, Sergey Levine, Chelsea Finn, and Danny Driess. Mem: Multi-scale embodied memory for vision language action models. , 2026.

[43] Stefan Ultes, Lina M Rojas Barahona, Pei-Hao Su, David Vandyke, Dongho Kim, Inigo Casanueva, Paweł Budzianowski, Nikola Mrkšić, Tsung-Hsien Wen, Milica Gašić, et al. Pydial: A multi-domain statistical dialogue system toolkit. In *Proceedings of ACL 2017, System Demonstrations*, pages 73–78, 2017.

[44] Marilyn Walker and Steve Whittaker. Mixed initiative in dialogue: An investigation into discourse segmentation. In *Proceedings of the 28th Annual Meeting of the Association for Computational Linguistics*, pages 70–78, 1990.

[45] Shihan Wu, Xuecheng Liu, Shaoxuan Xie, Pengwei Wang, Xinghang Li, Bowen Yang, Zhe Li, Kai Zhu, Hongyu Wu, Yiheng Liu, et al. Robocoin: An open-sourced bimanual robotic data collection for integrated manipulation. , 2025.

[46] Ran Yang, Zijian An, Lifeng Zhou, and Yiming Feng. : Sequential task execution for long-horizon manipulation with completion-aware vision-language-action model. , 2025.

[47] Hyemin Yang, Wooseong Jeong, Giwon Lee, and Kuk-Jin Yoon. Triggering generalist reasoning via predictive uncertainty for dual-system VLA. In *Advances in Neural Information Processing Systems*, 2026.

[48] Zichen Zhang, Yunshuang Li, Osbert Bastani, Abhishek Gupta, Dinesh Jayaraman, Yecheng Jason Ma, and Luca Weihs. Universal visual decomposer: Long-horizon manipulation made easy. In *IEEE International Conference on Robotics and Automation*, 2024.

[49] Yunqi Zhao, Run Peng, Ze Dong, Ryan Lu, Yinpei Dai, and Joyce Chai. Fluid: Flexible, evidence-grounded situated task guidance. , 2026.

# Appendix

# A Trajectory Segmentation and Annotation

#### Notation.

We represent a trajectory as $\tau=\{(o_t,\mathbf{x}_t,c_t)\}_{t=0}^{T-1}$, where $o_t$ denotes camera observations, $\mathbf{x}_t$ the end-effector (EE) poses, and $c_t$ the gripper apertures across arms. We segment each trajectory using complementary state and semantic cues, with each boundary marking the start of a new clip.

#### State boundaries.

Gripper open/close transitions define coarse boundaries $\mathcal{B}_{\mathrm{c}}$. Within each coarse segment, changes in EE speed $\lVert\dot{\mathbf{x}}_t\rVert$ define fine boundaries $\mathcal{B}_{\mathrm{f}}$ between moving and near-stationary phases.

#### Semantic boundaries.

To complement these kinematic cues, we apply Universal Visual Decomposer (UVD) \[48\] within each coarse segment to obtain semantic boundaries $\mathcal{B}_{\mathrm{s}}$. Taking the final frame as its initial goal, UVD searches backward for the earliest frame from which the visual-embedding distance to the goal decreases monotonically. It then adopts that frame as the next goal and repeats the search, producing boundaries based on visual features.

#### Merging and labeling.

We take the union $\mathcal{B}_{\mathrm{c}}\cup\mathcal{B}_{\mathrm{f}}\cup\mathcal{B}_{\mathrm{s}}$ and merge boundaries within a temporal tolerance $\delta$. Given the resulting clips, task instruction, initial scene, and state-derived context, Gemini 3.1 Pro selects the final boundaries and generates an initial-scene description, a milestone plan, clip-level subgoals, and narrations. Each milestone groups consecutive subgoals. For example, “open the box with the left gripper” consists of “reach toward the box flap”, “grasp the box flap”, “pull the box flap open”, and “release the box flap” (Fig. 2).

#### Progress targets.

For a subgoal segment spanning frames $[s_k,e_k)$, we define the progress target as $$\begin{equation}
    p_t=\frac{t-s_k}{e_k-1-s_k},\qquad s_k\le t<e_k .
\end{equation}$$ This target tracks elapsed progress within a demonstrated segment, while System 2 assesses whether the subgoal has actually been completed.

#### Training data for System 2.

These annotations provide supervision for all three modes. Plan Mode learns to generate a milestone plan from the initial scene and task goal. Execution Mode uses the current plan state, execution clip, and goal to predict an execution judgment, plan update, next subgoal, and estimated duration bin. Summary Mode learns to narrate individual clips and summarize their ordered narrations into a task recipe. We will release the post-processed annotations.

## A.1 Human Study

We evaluate annotation quality on 10 episodes from each of three datasets: RoboCOIN, an internal LBM dataset, and RoboCasa. We compare four boundary-proposal methods—uniform sampling, weighted sampling, UVD alone, and our hybrid approach—and collect 3,447 responses from 269 Prolific participants, with three judgments per item. For plans, participants assess whether necessary steps are missing, the decomposition is overly granular, or the steps are too broad. A plan is *clean* when none of these issues is identified. For subgoals, participants view the clip, task instruction, and plan, then assess whether the action–object label is correct, the clip covers only part of the labeled action, or extra actions are present. A subgoal is *fully aligned* when its label is correct and the clip covers the complete action without extra actions. Figure 5 shows the subgoal assessment interface.

![](images/5b91b442c252d8af4c9052d5727943f94e535033eeb480b516e61815db922b0d.webp)

Figure 5: **Human study interface for subgoal assessment.** Participants watch three camera views of a clip (left), read the task instruction and full plan with the evaluated step highlighted in red (right), and answer three yes/no questions about action–object correctness, partial coverage, and extra actions.

# B System 2 Details

System 2 operates in Plan, Execution, and Summary Modes using shared model weights and mode-specific system prompts and queries (Fig. 3). For visual input, we tile the three camera views into a single image or video. The following subsections describe the modes, their use of recipe memory, and the training and offline evaluation setup.

## B.1 Plan Mode

Plan Mode takes the task goal and initial camera observations and produces a milestone checklist. Its output begins with scene analysis and reasoning in `<thought>`, followed by the checklist in `<plan>`. Milestones are marked as completed `[x]`, in progress `[~]`, or pending `[ ]`. Figure 6 shows an example for “pick the wooden spoon from the drawer and place it on the counter.”

![](images/3daf8ae9f5a6d6450f02080d9d8f1fed0413e5c45fd2c89bdb521d77a1f90830.webp)

Figure 6: **Plan Mode.** Given the task goal and initial observations, System 2 analyzes the scene and generates a three-milestone plan for retrieving a wooden spoon from a drawer and placing it on the counter.

## B.2 Execution Mode

At each handoff, Execution Mode uses the task goal, current plan state, and latest execution clip to assess the preceding segment, update the milestone checklist, and select the next subgoal $z_j$ with estimated duration $\hat{L}_j$. It returns `<thought>`, `<judge>`, `<plan_update>`, `<estimated_step>`, and `<subgoal>`, optionally followed by `<subgoal_detail>` for a more detailed instruction. Thus, each response both assesses the preceding execution and specifies what System 1 should do next.

The judgment is one of five labels: `task_begin`, `subgoal_completed`, `subgoal_incomplete`, `subgoal_failed`, or `task_finish`. Duration is measured in control steps and selected from 16 bins: 50, 75, 100, 125, 150, 175, 200, 250, 300, 350, 400, 500, 600, 800, 1000, and 1300. Figure 7 illustrates the transition after a completed subgoal.

![](images/76ffc860a019092a99b01389aeb916c6bfe6af08b1642e739e6e2c0c88a0fb9b.webp)

Figure 7: **Execution Mode.** Given the plan state and latest execution clip, System 2 judges the preceding subgoal complete, checks off M1.3, and issues the next subgoal with an estimated duration. The task is the same as in Fig. 6.

## B.3 Summary Mode

Summary Mode distills a demonstration into a reusable task recipe by first narrating its clips and then summarizing the resulting narrations.

#### Clip narration.

System 2 processes demonstration clips in order, conditioning each narration on the task goal, current clip, and earlier narrations. It describes the demonstrated actions in `<narration>`, retaining context across clips. Figure 8 shows an example.

![](images/199531364ca60065e086b7844cdbafc297798a4214de17b3f0b7cec2ed5dee2f.webp)

Figure 8: **Summary Mode: clip narration.** Conditioned on the task goal and preceding narrations, System 2 describes a demonstration clip from the task in Fig. 6.

#### Recipe summarization.

Once all clips have been narrated, System 2 condenses the narrations into a procedural recipe in `<summary>` (Fig. 9). This language-based memory can then guide planning without requiring System 1 to process the demonstration video or actions.

![](images/5e1f5a4cf950c6e64eeadfe881651728f264822887cc2a34a8124dbca1bb4c61.webp)

Figure 9: **Summary Mode: recipe summarization.** System 2 condenses the ordered clip narrations into a reusable task recipe. The demonstration is the same as in Fig. 8.

## B.4 Plan Mode with Recipe Memory

At test time, a recipe distilled from a demonstration can be supplied to Plan Mode alongside the current goal and initial observations. Plan Mode adapts this procedural guidance to the current scene to produce a milestone plan (Fig. 10), which guides execution through the standard hierarchy. This process requires neither parameter updates nor direct reuse of demonstration actions.

#### One-shot evaluation.

Because the original task instructions already specify object locations and intermediate steps, they leave little procedural information to infer from a demonstration. We therefore evaluate Summary Mode in a one-shot setting, replacing the detailed instructions with a short task goal and one successful demonstration video per composite-unseen task. Demonstration segmentation uses only video frames, without robot-state information. Summary Mode extracts the missing procedural information into a recipe for Plan Mode. System 1 receives no demonstration, and neither model is updated.

#### Example: GarnishPancake.

For “garnish the pancake”, Summary Mode produces the following recipe from a single demonstration: *“Navigate to the refrigerator and pull open the right door to access the items inside. Reach into the refrigerator, grasp the strawberry, and lift it out. Navigate to the kitchen counter to locate the plate of pancakes, then align the strawberry over the stack of pancakes, lower it, and release it to place it on top.”* Plan Mode uses this recipe to generate four milestones: M1 open the right refrigerator door; M2 pick up the strawberry; M3 navigate to the plate of pancakes on the counter; and M4 place the strawberry on top of the pancake.

![](images/be295299e7342a0d895fd5e119bf8bb0799341cfa50811e7d0bf0d70c9380599.webp)

Figure 10: **Plan Mode with recipe memory.** A recipe distilled from a demonstration is added to the planning prompt. System 2 combines it with the current goal and scene to generate a milestone plan for GarnishPancake.

## B.5 Training and Offline Evaluation

#### Training.

We train System 2 on 1.1M examples for three epochs with a batch size of 192, using learning rates of $1\times10^{-5}$ for the language model and $2\times10^{-6}$ for the vision encoder. We sample videos at 4 FPS, retain at most 32 frames, and use spatial and temporal merge factors of 2. The maximum sequence length is 8,192 tokens.

#### Offline evaluation.

For the System 2 ablations in Table 3, we score plans and subgoals against the annotations using an LLM judge. Judgment labels and duration bins are evaluated by exact string match, while free-form thoughts, narrations, and summaries are evaluated using BLEU.

# C System 1 Details

#### Inputs.

At the start of each subgoal, we capture an anchor image and keep it fixed until the next handoff (Fig. 3). We augment the language prompt with the current subgoal and execution metadata, retaining the task goal and discretizing robot states as in $\pi_{0.5}$. The example below compares the original prompt with the adapted System 1 prompt.

| Original $\pi_{0.5}$ prompt | Adapted System 1 prompt |
|:---|:---|
| `Task: close the lid blender by securely placing the lid on top; Current State: 120 132 172 250 137 159 136; Action:` | `Task: close the lid blender by securely placing the lid on top; Current Subgoal: reach to the blender lid; Estimated Length: 100; Initial State: 120 132 172 250 137 159 136; Current State: 127 131 171 250 139 122 139; Current Gripper: Open; Action:` |

#### Training.

We append a progress scalar to the action target and train it jointly with the standard $\pi_{0.5}$ action objective. For the ablation studies, we fine-tune on 3.3M samples, approximately 10% of the available RoboCasa365 training data, for 50k steps. Full-scale fine-tuning uses all 33M samples for 270k steps. Both configurations use a batch size of 512 and a fixed learning rate of $5\times10^{-5}$. Training takes approximately 1.5 days for each ablation model and 10 days for the full-scale model using 32 H100 GPUs.

#### Open-loop development protocol.

We use an open-loop protocol to evaluate the System 1 ablations in Table 2 independently of System 2. The evaluation uses 1,000 additionally annotated episodes, with 20 episodes per target task.

# D Handoff Criteria

System 1 hands control back to System 2 when any of the following conditions is met:

- **Progress saturation:** predicted progress exceeds 0.95 for five consecutive control steps.

- **Motor convergence:** the norm of the EE delta action remains below $10^{-3}$ for five consecutive steps with no gripper open/close event. This condition avoids a handoff during gripper opening or closing.

- **Adaptive timeout:** execution reaches $\max(400,\,2\hat{L})$ steps since the subgoal began, allowing twice the estimated duration with a minimum of 400 steps.

# E Language Steering Rules

Language steering revises high-level plans and subgoals to correct execution. Interventions are triggered by heuristic rules using available observations, System 2’s assessment, and the episode termination signal, without requiring privileged object states. Continuous actions are not directly modified, and model parameters remain unchanged. We use three types of intervention:

- **Regrasp:** when the current subgoal is to grasp an object and the observed gripper width is near zero, issue a new grasp subgoal for the same object.

- **Press again:** when the outcome of a button press or control activation is uncertain, repeat the activation.

- **Retry last milestone:** when all planned milestones have been exhausted but the episode remains active, reattempt the last milestone.

# F Benchmark Details

RoboCasa365 \[32\] simulates a Franka Panda arm mounted on an Omron mobile base in kitchen environments, with observations from left-shoulder, right-shoulder, and wrist cameras. We use two splits:

- **Pretraining split:** 300 tasks—65 atomic and 235 composite—with approximately 30k demonstrations totaling over 400 hours.

- **Target split:** 50 tasks—18 atomic-seen, 16 composite-seen, and 16 composite-unseen—with over 25k released demonstrations totaling over 300 hours. This split is used for our main evaluation.

# G Agentic Harness with System 1

## G.1 Harness Integration

We adapt HexaShell \[16\], an agentic harness in which a VLM coding agent writes Python to control a robot through perception and motion APIs. We add a single `robot.s1()` API that executes language subgoals with the frozen <span class="smallcaps">Mira</span> System 1, without retraining. The wrapper supplies the task goal, anchor observation, robot state, and execution metadata (Eq. 1), and returns control to the agent through the progress-aware handoff (Sec. 4.3).

The coding agent uses GPT-6-Astra and replaces System 2. Each turn contains four fields: `thought`, `judge`, `subgoal`, and `code`. The agent delegates subgoals to System 1 by default, but uses HexaShell’s motion primitives for unreliable steps, recovery, and scene setup. Task-specific guidance is derived from System 1’s training subgoals and development rollouts on learning and validation seeds, disjoint from evaluation.

For example, the agent can delegate a step to System 1:

    {
      "thought": "The hand is aligned with the door.
                  S1 can now push it closed.",
      "judge": "subgoal_complete",
      "subgoal": "push the fridge door closed",
      "code": "print(robot.s1())"
    }

When System 1 fails or stops short, the agent can instead execute a corrective motion through the harness:

    {
      "thought": "The hand stopped short of contact.
                  I will complete the reach.",
      "judge": "subgoal_incomplete",
      "subgoal": "continue to reach to the right fridge door",
      "code": "robot.goto((.30,-.785,1.25),
                           pitch=25,yaw=82,roll=0)"
    }

## G.2 Example Rollout

We follow HexaShell’s evaluation protocol on 50 tasks with 30 test seeds each (1,500 episodes). Across these episodes, the agent makes 17,956 System 1 calls, and System 1 executes 71.4% of all control steps. Each System 1 call runs until its progress-based stop condition or step budget is reached.

Table 8 illustrates a successful *CloseFridge* episode. System 1 first reaches the fridge door but fails to close it after two attempts. The agent then switches to scripted control, repositions the base, corrects the reach, and closes the door. This example demonstrates how the agent combines learned closed-loop skills with targeted corrective motions.

| Turn | Executor | Subgoal                   |  Steps  |
|:----:|:---------|:--------------------------|:-------:|
|  1   | System 1 | Reach to fridge door      |  0–70   |
| 2–3  | System 1 | Push door closed (failed) | 70–172  |
|  4   | Harness  | Inspect and measure       |    –    |
| 5–6  | Harness  | Reposition base           | 172–291 |
|  7   | Harness  | Inspect and measure       |    –    |
| 8–9  | Harness  | Reach to right door       | 291–367 |
|  10  | Harness  | Push door closed          | 367–420 |

Table 8: **Example rollout** on *CloseFridge* (test seed 27, success at step 420). After System 1 fails to close the door, the coding agent uses harness primitives to reposition and complete the task.

All executed steps are recorded with their observations, actions, subgoal labels, and executors. Harness-generated recovery trajectories can subsequently provide additional training data for System 1.

[^1]: https://www.prolific.com/
