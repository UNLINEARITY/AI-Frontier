---
id: toyota_research_institute:exploratory-midtraining-robot-policies--arxiv-v1--source-a338c32d
title: Exploratory Midtraining for Robot Policies
source_url: https://arxiv.org/abs/2611.33130v1
source_sha256: a338c32dcad278c08b834c33deb3adc78e953f22b4394a7b483d94cfe52c06d5
arxiv_id: 2611.33130
arxiv_version: v1
arxiv_eprint_sha256: 914d528677f6472b2e996115442d2d059de3083a975d74bee552270b649a114b
arxiv_main_tex: main.tex
---
# Exploratory Midtraining for Robot Policies

Kshitiz<sup>1, \#</sup>, Zheyuan Hu<sup>1, \#</sup>, Robyn Wu<sup>1</sup>, Yizhou Li<sup>1</sup>, Yunchu Zhang<sup>2</sup>, Vattanary Tevy<sup>2</sup>, Kavya Tayal<sup>2</sup>, Shawn Yin<sup>2</sup>, Aykut Onol<sup>3</sup>, Kushal Arora<sup>3</sup>, Dhruv Shah<sup>4</sup>, Abhishek Gupta<sup>2</sup>, Zackory Erickson<sup>1</sup>, Aviral Kumar<sup>1</sup>\
<sup>1</sup>Carnegie Mellon University, <sup>2</sup>University of Washington, <sup>3</sup>Toyota Research Institute, <sup>4</sup>Princeton University\
$^{\#}$*Joint first authors*. Correspondence emails: `{kshitiz2, zheyuanh}@andrew.cmu.edu`

![](images/aad4bc85798cc2e9464ee1913726196763e1dd1c4f2fd88770b2d45a76355c40.webp)

Figure 1: <span>**Connected behavioral coverage (CBC) induced by training on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> in LEGO disassembly.** From the same initial assembly and natural language goal, variations in grasps, orientations, and contacts produce diverse sequences of outcomes. The top and middle rollouts detach different red bricks, while the bottom rollout separates all bricks through a distinct strategy. The policy generates meaningful alternative interactions while sustaining progress toward task completion.</span>

### 1 Introduction

Generalist robot policies are trained on demonstrations spanning diverse tasks and environments, but this diversity does not necessarily ensure coverage of the low-level behaviors needed to sustain progress in challenging configurations. Human-collected demonstrations, including teleoperation and UMI-style collection \[6\], largely consist of competent behaviors. While there are some natural mistakes and recovery segments in human data, the coverage over them depends on which difficulties arise during collection and how operators respond to them. As a result, collecting more demonstrations does not directly amplify the breadth or diversity of challenging conditions covered naturally by human data. We study whether deliberately broadening this coverage provides a more useful midtraining distribution. Our focus is on *behavioral coverage*: increasing the coverage over low-level behaviors available to a policy for adapting, recovering, and continuing from the states encountered during execution. Such coverage can support both robust task completion and online improvement, since the behaviors a policy can execute also determine the experience it can generate for subsequent learning.

For instance, consider packing unfamiliar objects of different shapes, sizes, and rigidity into a box. Even with a correct high-level language plan specifying which object to manipulate next, the required low-level behavior depends on the evolving geometry of the task. Placing an object may require approaching from another direction, changing its grasp or orientation, repositioning it before insertion, or rearranging the existing contents of the box. Language can describe some of these strategies coarsely, but the policy must still possess the motions needed to execute them under the current physical constraints. The challenge is not primarily one of specifying *what* should happen next, but of providing sufficient coverage over *how* that outcome can be physically realized[^1]. These realizations are difficult to enumerate precisely in advance, yet they determine whether the policy can sustain progress in unfamiliar configurations. Figure 1 illustrates this diversity of low-level behaviors in the disassembly of brick structures.

Deliberately broadening coverage in robot data requires reaching challenging states and eliciting useful behaviors from them. Existing approaches often provide limited direct control over which challenging states are covered. Intervention-based methods \[23, 29\] collect human corrections during policy execution, but the resulting coverage is tied to the states visited and mistakes made by a particular policy, and may not carry over when the policy changes. Noise injection into the policy \[8\] or teleoperation interface \[26, 49\] broadens experience by perturbing actions, but offers limited control over semantically useful challenging states. Language-based metadata conditioning \[36\] can steer behavior along predefined axes, but does not by itself ensure coverage of the low-level behaviors needed from different states. These considerations motivate a collection procedure that deliberately drives the data collection system to challenging states and allows a competent operator to find coherent ways to adapt their demonstration and resume progress.

***How can we enhance low-level behavioral coverage?*** We seek data that deliberately broadens the useful behaviors available in challenging configurations of the system. Diversity over states or actions alone does not ensure this: a dataset may contain many states and many different individual actions at these states in disconnected “islands”. What influences success in challenging situations is coverage over behaviors that can help move the robot from a challenging state to one from which further progress is possible. For example, when an object cannot be inserted into a crowded container, the robot may need to reorient it or push another object aside before inserting it (Figures 6 and 7). The relevant coverage includes these alternative behaviors together with the “connective” transitions needed to enable continued progress. We refer to this property as *connected behavioral coverage*, and define it formally in Section 4.1.

To amplify connected behavioral coverage, we utilize *adversarial data collection* \[19\], a protocol for human teleoperation, which separates data collection into two roles: an *operator*, who attempts to complete the task, and an *adversary*, who reversibly changes the environment or task to elicit adaptation. The adversary controls *where* alternative behavior is needed, while the operator determines *how* to respond. During packing, for example, the adversary may rotate an object, obstruct a placement, or change container occupancy, prompting the operator to reorient objects, rearrange the scene, or change their motion sequence. These interventions create additional challenging configurations, including outcomes of mistakes that the operator need not actually make. The operator continues from each perturbed state without resetting, providing trajectories that connect adaptation and recovery to resumed task progress. Since training on these trajectories is expected to produce more exploratory behaviors, we call the collected data $\beta$-<span class="smallcaps">Data</span> (<span class="smallcaps">Beta-Data</span>): **B**uilding **E**xploratory policies via mid**T**r**A**ining.

We use $\beta$-<span class="smallcaps">Data</span> to *midtrain* a pretrained robot policy, expanding its behavioral repertoire before task-specific post-training. Long rollouts present two challenges: an episode-level instruction may not capture the local outcome being pursued, and the appropriate low-level continuation may depend on previous actions. We address these challenges by relabeling coherent trajectory segments with their local outcomes and conditioning the policy on recent action history. The annotations specify what to accomplish locally, while the history provides context for selecting how to continue.

**Results.** We evaluate the utility of midtraining on $\beta$-<span class="smallcaps">Data</span> through comprehensive data-scaling studies and downstream online improvement. On a long-horizon bimanual simulated packing environment with twenty evaluation tasks, eight in-distribution (ID) and twelve out-of-distribution (OOD), $\beta$-<span class="smallcaps">Data</span> improves the success rate of a $\pi_{0.5}$ \[35\] base pretrained policy from 54.7% with standard demonstrations to 69.7% with $\beta$-<span class="smallcaps">Data</span>. The gains remain large on OOD tasks with long time horizons, where success improves from 39.2% to 57.6%. Analysis of behavior associates these gains with productive retries and sustained progress through the final stages of a task. We further find more favorable data-scaling curves with $\beta$-<span class="smallcaps">Data</span>, and observe similar improvements across three real-world long-horizon bimanual tasks involving item packing, disassembling complex shapes, and folding clothes on three different robot platforms. We also find that increasing the time limit of the rollout increases performance of the policy trained with $\beta$-<span class="smallcaps">Data</span> further. We also show that policies trained with $\beta$-<span class="smallcaps">Data</span> are better able to collect more useful and larger amounts of successful experience for online improvement via practice. Finally, we compare against a frontier model GPT-6.2 Astra and find that it plans correctly but struggles with low-level execution.

### 2 Preliminaries and Notation

We consider solving tasks specified in natural language $l\in\mathcal L$, with the robot low-level action space denoted by $\mathcal A$. At timestep $t$, the robot receives an observation $s_t$, consisting of image observations and proprioceptive states, and executes an action $a_t\in\mathcal A$. The policy predicts an action chunk $a_{t:t+H-1} = (a_t,\ldots,a_{t+H-1})$ of $H$ actions rather than a single action. Because many behaviors of interest in this work depend on previous attempts and failures, we train history-conditioned policies. We denote the action history at timestep $t$ by $h_t = (a_{0:t-1})$, and write a policy with learned parameters $\theta$ as $a_{t:t+H-1}\sim\pi_\theta(\cdot|s_t,h_t,l)$. Our implementation uses the $W=120$ most recent actions, $\bar h_t=(a_{\max(0,t-W)},\ldots,a_{t-1})$, expressed relative to the current state (Section 4).

Executing a policy for $T$ timesteps produces a trajectory $\tau=(s_0,a_0,\ldots,s_T)$. Each task $l$ induces a binary success function $r_l(\tau) \in \{0,1\}$ indicating completion at the end of the rollout. We also measure task progress, a “dense” metric quantifying the amount of progress made by the rollout trajectory (Appendix C). Imitation learning trains $\pi_\theta$ on a dataset $\mathcal{D}_{\mathrm{demo}}$ of demonstrations. A demonstration can be written as $(\tau_i,l_i)$ with $\tau_i = (s^i_0,a^i_0,\ldots,s^i_{T_i})$, where the human controls the robot toward successful completion of instruction $l_i$. Such trajectories may be collected through teleoperation or other forms of human-generated behavior data, but in each case predominantly consist of goal-directed behavior produced by competent human operators. For a dataset $\mathcal D$ of such demonstrations, we write the log-loss form of behavioral cloning as

$$
\mathcal{L}_{\mathrm{BC}}(\theta;\mathcal{D})
=
-\mathbb{E}_{(\tau,l)\sim\mathcal{D}}
\left[
\sum_t
\log \pi_\theta
(a_{t:t+H-1} | s_t, h_t, \tilde l_t)
\right].
$$

For **subtask-conditioned** training, $\tilde l_t$ is the local-outcome annotation of the segment containing timestep $t$; for full-task conditioning, $\tilde l_t=l$ throughout the rollout. The log-loss expression describes behavioral cloning conceptually; our implementation on top of a flow-matching pretrained policy instead minimizes its standard conditional flow-matching objective. In this work, we ask how data should be collected so that a robot policy acquires broad coverage over low-level behaviors, rather than primarily reproducing expert execution.

**Online finetuning.** Policies that exhibit broader behavioral coverage should provide a better initialization for autonomous online improvement on previously unseen tasks. Given a downstream task $l^\star$ and an initial policy $\pi_{\theta_0}$, we perform filtered behavioral cloning (filtered BC) over successive rounds. At round $k$, we roll out the current policy $\pi_{\theta_k}$ on $l^\star$ until it produces $n_s$ successful trajectories $\tau_k^{(1)}, \cdots, \tau_k^{(n_s)}$. We add these trajectories to an online success buffer,

$$
\mathcal{D}^{(k)}_{\mathrm{on}} = \mathcal{D}^{(k-1)}_{\mathrm{on}}
\cup \{\tau_k^{(1)}, \cdots, \tau_k^{(n_s)}\},
$$

and update the policy using behavioral cloning. Following standard practice, we retain a fraction of the original offline data during each update \[24, 31\] to regularize the policy and mitigate forgetting. We describe our procedure for online finetuning in Section 6, with simulation replay and optimization details in Appendices E and G, and the real-world protocol in Appendix J.

### 3 Environments, Tasks, and Robot Setups

r0.4 ![](images/3998dcc87e4500715d9932d616c4ec1cf0ab3670cc1824010053dcd6582c617b.webp)

We study several long-horizon bimanual manipulation tasks that require complex low-level skills across a sequence of dependent subtasks. To study coverage over low-level behavior, we choose tasks that remain challenging even when a capable high-level planner specifies *what* to do next, including a rearrangement or a retry. The robot must still determine *how* to grasp, reorient, and move objects to realize that outcome under the constraints of the current scene. For example, placing an object in a crowded container may require changing the grasp or moving an obstruction before attempting the placement. These decisions also affect subsequent subtasks: an early placement can restrict later motions, and execution errors can accumulate over long horizons. Completing the task, therefore, requires the policy to adapt its low-level behavior reactively and sustain progress via exploration.

**Simulation and real-world tasks.** We instantiate these settings in one simulated and three real-world domains. For simulation, in MuJoCo \[40\], we construct 72 distinct *grocery packing* training tasks and 12 held-out tasks, in which bimanual xArm 7 robot arms arrange multiple grocery items of varying shapes and sizes between differently sized containers, posing non-trivial spatial constraints on the low-level dexterous skills as shown in Figure 2. We describe the twenty evaluation tasks, their split into in-distribution and held-out tasks, task goals, numbers of subtasks, and horizon length in Table 3 of Appendix A.

Our real-world experiments are conducted on three bimanual robot platforms: **(1)** ***grocery packing*** on a bimanual xArm 7 robot, where grocery items are to be packed into two containers with spatial constraints; **(2)** ***LEGO disassembly*** on a bimanual YAM robot, where complex LEGO brick structures are taken apart and sorted into colored trays, requiring precise contact forces and dexterous manipulation strategies; and **(3)** ***garment folding*** on Raiden \[21\] bimanual YAM arms, where pants and T-shirts are folded. Detailed task definitions are in Appendix C, and Appendix B describes each robot platform.

**Full tasks and subtasks.** A *full task* specifies the desired final state, including object destinations and constraints or objectives (e.g., “pack all objects efficiently”, “fold the shirt”). It may require a sequence of *subtasks* $\tilde l$, each specifying a local semantic outcome, such as “pack the sugar box into the medium tray” or “lift up the bottom left of the shirt”. Neither level fully specifies the *low-level behavior*: the sequence of motor actions used to achieve that outcome. Depending on the scene, the same subtask may require different grasps, approach directions, reorientations, bimanual transfers, temporary restaging, or repeated attempts. Our goal is to broaden coverage over these low-level realizations, as opposed to only increasing the diversity of subtasks or improving language subtask following.

**Hierarchical and direct execution.** In the *hierarchical* setting, a high-level planner provides the current subtask instruction $\tilde l_t$, and the policy produces continuous actions to realize it. In the *direct* setting, the policy receives the full task instruction $l$ throughout the rollout, without a high-level planner. The hierarchical setting tests whether broader behavioral coverage helps even when *what* to do next is given, leaving the policy to determine *how* to achieve it.

### 4 $\beta$-<span class="smallcaps">Data</span>: Exploratory Policies via Adversarial Midtraining

We introduce $\beta$-<span class="smallcaps">Data</span>, a midtraining dataset collected to broaden the low-level behavioral coverage of pretrained robot policies. We first characterize the notion of this coverage, then describe our data collection protocol, and finally our training procedure.

#### 4.1 Connected Behavioral Coverage

Naïvely diversifying initial states during teleoperation can expose operators to challenging configurations and elicit recovery behaviors. However, this alone does not ensure broad coverage of the configurations robot policies might encounter during execution, and the various low-level action sequences needed to recover and resume progress from them. Directly diversifying teleoperator actions by injecting noise into the interface or changing the instructions given to the operator might help reach some of these challenging configurations, but still offers limited control over the set of states where multiple low-level behaviors should be illustrated. In addition, adding action noise may reduce the overall coherence of the learned policy. To circumvent these limitations, we seek high *connected behavioral coverage*: coverage over challenging states we expect to see when a policy is deployed, together with diverse low-level continuations that connect them to states from which further progress is possible.

**Quantifying connected behavioral coverage (CBC).** We first define connected behavioral coverage quantitatively to enable comparisons between datasets. Conceptually, a dataset of episodes can be represented as a graph, where nodes correspond to abstract states of the environment and robot, and directed edges represent transitions demonstrated in the dataset. The number of distinct edges then provides a measure of CBC. To instantiate this idea, we annotate existing robot data. Each annotated trajectory segment manipulates one object, taking it from a starting abstract state to an ending abstract

r0.6 ![](images/221c92068589b97f8815a10ec2441730939ae8886a8a9d50e2d56b0c3f668af6.webp)

state. When the two states differ, the segment demonstrates a transition between them, which we count as one directed edge from the first to the second. We measure the connected behavioral coverage of a dataset by the number of distinct directed edges in its demonstrations at a given data budget. Figure 3 illustrates this count for the cracker box in simulated packing. A transfer from the large tray to the medium tray contributes one edge, regardless of how often it occurs. Both datasets contain the box on the table and in each of the three trays, but standard demonstrations connect these four states with three distinct directed edges, while $\beta$-<span class="smallcaps">Data</span> connects them with seven.

Formally, suppose we have access to a state representation $\phi$ that maps observations to a discrete set of abstract states. We use the same representation and segmentation rule when comparing datasets. For each annotated trajectory segment $\tau_i$, let $u_i=\phi(s_{b_i}), v_i=\phi(s_{e_i})$, where $s_{b_i}$ and $s_{e_i}$ are the starting and ending observations of the segment. Let $\mathcal D_B$ denote the demonstrations selected under a data budget $B$, measured in recorded hours, and let $\mathcal I(\mathcal D_B)$ index their annotated trajectory segments. We define $$\begin{equation}
\begin{aligned}
E_{\mathcal D}(B)
&=\{(u_i,v_i): i\in\mathcal I(\mathcal D_B),\ u_i\neq v_i\},\\
\mathrm{CBC}(\mathcal D;B)
&=|E_{\mathcal D}(B)|.
\end{aligned}
\end{equation}$$ This definition counts the distinct directed transitions demonstrated between abstract states. Each distinct directed edge counts once, regardless of how often it appears or which low-level action sequences produce it. We use an object-based discrete representation $\phi(s,o_i)$ that maps the tracked object $o_i$ and its location in observation $s$ to an abstract state in Figure 4 (first three panels) and a discretized, feature-vector based representation for an observation $s$ as an abstract state in Figure 4 (bottom right). We describe our procedure for counting edges in Appendix H.

**Measuring connected behavioral coverage.** Using Equation 1, we compare the distinct directed edges in the annotated demonstrations at matched data budgets (Figure 4). $\beta$-<span class="smallcaps">Data</span> contains 85 versus 54 edges for standard demonstrations in simulated packing, 125 versus 72 for standard demonstrations in real-world packing, and 19 versus 15 in LEGO disassembly. Even when we keep the abstract states the same, by restricting both real-world packing graphs to the 82 object-location states that both datasets contain, $\beta$-<span class="smallcaps">Data</span> still has 121 distinct edges versus 72 for standard demonstrations, a 68% increase. Thus, $\beta$-<span class="smallcaps">Data</span> adds new transitions between the same abstract states, and not only new states.

**Measuring CBC with pretrained visual features.** In simulated packing, we embed the start and end observations of each annotated segment with the frozen vision encoder of pretrained $\pi_{0.5}$, cluster the

r0.5 ![](images/66763f65cc46e8920c9c52323f69bc90e600dc62daff84f3946324114a5a439a.webp)

embeddings from both datasets together, and count distinct directed transitions between clusters using Equation 1. Both datasets visit every cluster, yet $\beta$-<span class="smallcaps">Data</span> connects more of these states at the matched data budget, and the difference grows with the number of clusters (Figure 4, bottom right). Appendix H gives the details.

#### 4.2 Collecting High CBC Data & Midtraining

**Protocol: *operator-adversary data collection (Figure 5).*** To attain connected behavioral coverage, we utilize the adversarial data collection protocol of Huang et al. \[19\] since our goal is to primarily understand if CBC is important for autonomous improvement. In simulation, the adversary is implemented programmatically. During real-world collection, two humans jointly collect each episode: an *operator* continually attempts to complete the task, while an *adversary* intervenes during the episode to change the environment or task instructions and force the operator to adapt. This separation allows the adversary to control *where* alternative behavior is elicited while leaving *how* to respond up to the operator. The objective of the operator remains task completion, and they are never instructed to behave diversely or produce a particular recovery strategy, avoiding arbitrary variation in low-level actions at states where expert behavior is already sufficient. After each intervention, the operator continues from the perturbed state without restarting. As a result, the collected episodes are long-horizon and contain connected sequences from disruption through adaptation to resumed task progress, providing alternative low-level continuations precisely at critical states. We refer to the collected data as $\beta$-<span class="smallcaps">Data</span>. Appendices I, J, and K show examples of this protocol in simulated and real-world packing, and LEGO disassembly.

![](images/3b4bfff2d65ef46e173c183c489111745348eb88e5d12d884c7fed123997d920.webp)

Figure 5: <span>**Perturbation and recovery during the adversarial data collection of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span>.** The operator packs an item, the adversary returns it to the table, and the operator repacks it. We use this protocol to collect <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span>. Figure 18 in Appendix J shows more of this episode.</span>

**Midtraining on the collected data.** The protocol above produces distinct behaviors as the operator adapts to changing states and goals. Conditioning every action in such a trajectory only on the original task instruction can present a misspecified setting: the operator may locally remove an obstruction, transfer an object, retry a failed maneuver, or temporarily undo progress before continuing toward the final goal. To train on $\beta$-<span class="smallcaps">Data</span>, we incorporate two design choices. First, <span style="color: magenta">**D1: segment-level outcome relabeling**</span>, where we segment each episode according to the local outcome achieved and annotate each segment with this outcome in language, $\tilde l_t$. The annotation specifies *what* the operator is trying to accomplish locally, while the demonstrated actions determine *how* that outcome is realized. We apply the same relabeling procedure to trajectories from standard demonstrations. Second, <span style="color: magenta">**D2: action-history conditioning**</span>, where we condition the policy on a short history of recent actions. At critical states, the same observation and subtask instruction can require different continuations depending on whether the robot has just approached an object, failed a grasp, withdrawn, or begun a retry. Recent actions therefore provide *behavioral context* for selecting among these continuations, rather than merely compensating for partial observability. We then train the pretrained robot policy to predict future action chunks conditioned on the current observation, segment-level language annotation, and recent action history. At evaluation, a high-level planner supplies a corresponding subtask instruction in the hierarchical setting described in Section 3. We ablate these design choices in Section 5.

**Implementation details.** We midtrain the open-source vision-language-action model $\pi_{0.5}$ \[35\]. To implement action-history conditioning, we express each of the previous 120 actions (two seconds at 60 Hz, or four seconds for garment folding at 30 Hz) relative to the current state, keeping the gripper command absolute, and encode them into four tokens that are provided as a prefix to the action expert. During training, we add small Gaussian noise to the history and drop the whole history with probability 0.2. During full-data midtraining, we fully finetune the image encoder and action expert and train rank-16 LoRA adapters \[17\] on the language backbone, using the standard flow-matching objective for 10 epochs. Training configurations are listed in Appendix E, and simulation evaluation details are provided in Appendix D.

### 5 Results: Zero-Shot Performance Scaling with $\beta$-<span class="smallcaps">Data</span>

![](images/6c68fde7bdce4792da5839eb289e052d6e61c7767eca1006305ae47fe409c3b0.webp)

Figure 6: <span>**Recovery after a failed placement in simulated packing, from the same initial state.** On an OOD task, both policies start from the same state and are instructed to pack the sugar box into the medium tray. The policy trained on standard demonstrations (top) packs the foam brick, then lifts the sugar box and holds it beside the tray until the rollout ends, packing one of five objects. The policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (bottom) places the sugar box, and when the box slides over the tray rim, it regrasps the box, sets it flat in the tray, and packs all five objects.</span>

We first study the zero-shot benefits of midtraining on $\beta$-<span class="smallcaps">Data</span> by answering two questions. **RQ1:** Does $\beta$-<span class="smallcaps">Data</span> improve connected behavioral coverage and improve zero-shot generalization? We evaluate task progress and success in simulation and the real world, examine low-level policy behavior, and test harder configurations to answer this question. **RQ2:** How do these benefits scale with training data (i.e., training compute) and rollout time (i.e., test-time compute)? We also ablate the two main design choices from Section 4: **Ablation 1:** action-history conditioning (<span style="color: magenta">**D2**</span>), which provides behavioral context; and **Ablation 2:** segment-level outcome annotations (<span style="color: magenta">**D1**</span>), which condition control on the local subtask.

r0.65

|  | **Success rate** | **Progress (%)** |  |  |
|:---|:---|:---|:---|:---|
| (lr)4-5 **Task** | **Standard** | **$\beta$-<span class="smallcaps">Data</span> *(Ours)*** | **Standard** | **$\beta$-<span class="smallcaps">Data</span> *(Ours)*** |
| *Simulation* |  |  |  |  |
| Short, OOD | /150 | **148/150** |  | **99.4** |
| Medium, ID | /150 | **137/150** |  | **94.3** |
| Medium, OOD | /200 | **183/200** |  | **94.7** |
| Long, ID | /250 | **85/250** |  | **58.9** |
| Long, OOD | /250 | **144/250** |  | **77.6** |
| *Real robot (OOD)* |  |  |  |  |
| YAM, interlock | /20 | **19/20** |  | **96.7** |
| YAM, double | /20 | ** 6/20** |  | **59.4** |
| xArm, packing | /20 | **12/20** |  | **74.4** |
| Raiden YAM, pants | /20 | **14/20** |  | **83.9** |
| Raiden YAM, T-shirt | /20 | ** 9/20** |  | **76.7** |

<span style="color: lightblue">**Result : Zero-shot successes from $\beta$-<span class="smallcaps">Data</span> compared with standard demonstrations.**</span> We first study whether training on $\beta$-<span class="smallcaps">Data</span> improves zero-shot success rates on held-out tasks. Table 1 summarizes results for policies trained on standard demonstrations and $\beta$-<span class="smallcaps">Data</span> on simulated and real-world tasks. The twenty simulated packing tasks consist of in-distribution (ID) tasks represented during training and out-of-distribution (OOD) tasks with held-out goals and configurations and are grouped into “short”, “medium”, and “long” tasks according to the task structure defined in Appendix A. We provide a six-minute limit for any evaluation rollout in simulation and a five-minute limit for real-world xArm packing. We report detailed per-task results in Appendix D. Appendices I, J, and K show selected rollouts of both policies in simulated packing, real-world packing, and LEGO disassembly. Overall, we see that $\beta$-<span class="smallcaps">Data</span> substantially improves zero-shot task completion compared with training on standard demonstrations, both on the success rate of the entire task and task progress.

**Comparison with PostBC \[41\].** We also compare with posterior behavioral cloning (PostBC), which attempts to broaden pretrained robot-policy behavior by modeling uncertainty in demonstrator actions. This work shares a similar motivation to ours: broadening policy behavior for better downstream adaptation. We midtrain a PostBC policy on the same standard demonstrations and starting from the same pretrained policy checkpoint (i.e., $\pi_{0.5}$), using an ensemble of 20 members trained on frozen policy features and a noise scale of $\alpha=1$. On the twelve OOD simulation tasks, PostBC achieves a 64.0% success rate, compared with 62.7% for standard demonstrations, while still being far below 79.2% for $\beta$-<span class="smallcaps">Data</span> (Table 4). On the eight ID tasks, the success rates are 43.0%, 42.8%, and 55.5% respectively for PostBC, standard demonstrations, and $\beta$-<span class="smallcaps">Data</span>. PostBC thus performs comparably to midtraining on standard demonstrations, but underperforms $\beta$-<span class="smallcaps">Data</span>.

**Comparison with frontier models.** We also compare with a frontier model, GPT-6.2 Astra, run directly as the robot policy on real-world LEGO disassembly. This comparison tests the motivation for the tasks: the challenge is not primarily one of specifying *what* should happen next, but of *how* to realize that outcome physically. At each step, the model observes the camera images and the current subtask instruction, and outputs an end-effector motion and a gripper command, which we execute after inverse-kinematics and collision checks. The model plans correctly: it holds the assembly with one arm and pulls a brick with the other. However, it takes 88 minutes to take apart and sort a single assembly (Appendix L). The difficulty lies in low-level execution rather than in the plan, which indicates that this task tests the low-level behavioral coverage.

![](images/9df86e8496e831c93d3901251a43106826488a1e49542b7701ade7ce4954c45e.webp)

Figure 7: <span>**Repeated grasp attempts and recovery in real-world packing.** Both policies are instructed to pack a jar that lies on its side. The policy trained on standard demonstrations (top) repeats the same grasp below the lid, and the jar stays on the table. The policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (bottom) lifts the jar, and when the jar falls, it grasps the jar across its body and packs it.</span>

**Qualitative behavior.** In Figures 6 and 7, we illustrate how improving connected behavioral coverage can be crucial even when the desired subtask is already specified. Starting from the same state, both policies are instructed to pack the sugar box into the medium tray. The policy trained on standard demonstrations lifts the sugar box and holds it beside the tray without placing it. The policy trained on $\beta$-<span class="smallcaps">Data</span> places the sugar box, and when the box slides over the tray rim, it regrasps the box, sets it flat in the tray, and completes the task. This example shows that the remaining challenge is not deciding *what* to do, but executing an appropriate low-level realization of the specified subtask, including after a failed attempt. In real-world packing as well (Figure 7), both policies are instructed to pack a jar that lies on its side. The policy trained on standard demonstrations repeatedly attempts the grasp in the same manner, and the jar stays on the table. The policy trained on $\beta$-<span class="smallcaps">Data</span> grasps the jar with one gripper, and when the jar falls back onto the table, it retries, grasps the jar across its body with the other gripper, and packs it. As in Figure 1 for LEGO disassembly, this reflects the connected behavioral coverage induced by training on $\beta$-<span class="smallcaps">Data</span>: under the same instruction, the policy packs the jar through three different sequences of grasps (Figure 20 in Appendix J). We also run PostBC \[41\] from the state of Figure 6 (Figure 17 in Appendix I). PostBC lifts the sugar box but leaves it on the tray rim, while the policy trained on $\beta$-<span class="smallcaps">Data</span> carries the sugar box into the tray and then packs the remaining objects. In garment folding (Figure 8), the policy trained on standard demonstrations does not make the final fold of either garment. On the pants, it loses its grasp and does not fold them in half, while the policy trained on $\beta$-<span class="smallcaps">Data</span> completes this fold. On the T-shirt, it stops after folding the T-shirt in half once, while the policy trained on $\beta$-<span class="smallcaps">Data</span> folds it in half again.

![](images/91b6a92a6e64dfe3052a15120003c7bdf1831b846ffb932ebcb1c72e6c5c566d.webp)

Figure 8: <span>**The policy trained on standard demonstrations is usually unable to make the final fold of either garment.** The pants are folded twice: legs together, then in half. The T-shirt is folded three times: sleeves, in half, then in half again, which is the final fold. Yellow outlines mark the garment or the part that the final fold moves. Frames with a time range overlay several frames from that range. ***Top:*** pants. Both policies fold the legs together. The policy trained on standard demonstrations (first row) loses its grasp on the folded pants, and its repeated attempts do not fold them in half. The policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (second row) folds the pants in half, and the fold holds. ***Bottom:*** T-shirt, from the same initial layout. Both policies fold the T-shirt in half. The policy trained on standard demonstrations (third row) then stops, and the T-shirt stays unchanged until the rollout ends. The policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (fourth row) makes the final fold.</span>

<span style="color: lightblue">**Result : $\beta$-<span class="smallcaps">Data</span> scales more favorably with both training data and rollout time (i.e., test-time compute).**</span> Next, we study if the benefits of $\beta$-<span class="smallcaps">Data</span> and its relative gains over standard demonstrations persist as we scale up the amount of data. We train policies on varying amounts of $\beta$-<span class="smallcaps">Data</span> or standard demonstrations and evaluate zero-shot success on the twelve OOD simulation tasks. We use the same batch size of 256 and train for the same number of epochs at every data budget, so the number of training updates increases in proportion to the amount of midtraining data. Training compute therefore scales with the data budget. Figure 9 (left) shows that while standard demonstrations perform better at the smallest budget (16.5% vs. 6.0%), $\beta$-<span class="smallcaps">Data</span> overtakes them thereafter. On the right, we note that the test-time scaling behavior of $\beta$-<span class="smallcaps">Data</span> is substantially better than with standard demonstrations. Notably, $\beta$-<span class="smallcaps">Data</span> trained on 2.6 hours reaches 60.3% success, comparable to the 58.7% achieved by training on *twice* as many hours of standard demonstrations. Here, $\beta$-<span class="smallcaps">Data</span> achieves comparable performance with about *half as much midtraining data*, while continuing to improve as the training data increases.

The same policies also benefit from additional rollout time (i.e., test-time compute), including budgets well beyond typical human completion times. In simulated packing, 86% of teleoperated demonstrations finish within two minutes and 99% within four minutes, whereas $\beta$-<span class="smallcaps">Data</span> continues to improve up to six minutes. With 5.2 hours of training data, increasing the rollout limit from two to four to six minutes raises its success rate from 55.5% to 65.2% to 69.3%, compared with 47.8% to 56.7% to 58.7% for the policy trained on standard demonstrations. These gains reflect productive progress during extended rollouts: at the 5.2-hour data budget, 12.0% of $\beta$-<span class="smallcaps">Data</span> evaluation rollouts still unfinished at four minutes succeed by six minutes, compared with only 4.6% for standard demonstrations. Thus, $\beta$-<span class="smallcaps">Data</span> benefits from extending rollout time beyond human demonstration lengths and achieves a higher success rate at the longest budget tested. Alongside these scaling benefits, $\beta$-<span class="smallcaps">Data</span> reaches a given success rate sooner. With 1.3, 2.6, and 5.2 hours of training data, it matches the six-minute success rate of policies trained on the same amount of standard demonstrations in 1.3, 1.7, and 2.5 minutes, respectively, and continues improving afterward. For data budgets of at least 1.3 hours, it outperforms standard demonstrations at every rollout limit. Table 7 in Appendix F reports results across all rollout and data budgets.

![](images/496e27d84b795523a093d44279456463bfe39bdd3accc56c87485d0989082976.webp)

Figure 9: <span>**Training data and test-time scaling of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> in simulation.** ***Left:*** zero-shot success as a function of the amount of midtraining data across four matched data budgets. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> overtakes midtraining on standard demonstrations beyond the smallest budget and achieves comparable performance with roughly half as much data at the larger budgets. ***Right:*** success as a function of rollout time for policies trained at each data budget. From 1.3 hours onward, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> outperforms standard demonstrations at every rollout time limit and continues to gain from additional rollout time. Each point is evaluated over 600 trials (12 tasks <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> 50); error bars show pointwise 95% bootstrap intervals over tasks and trials.</span>

Takeaways: Data and rollout-time scaling

- Midtraining on $\beta$-<span class="smallcaps">Data</span> achieves a higher success rate than training on twice as many hours of standard demonstrations, on out-of-distribution tasks.

- Extending rollout time from two to six minutes raises $\beta$-<span class="smallcaps">Data</span> success by a larger amount than for standard demonstrations.

**Ablation 1: Action history <span style="color: magenta">(D2)</span> helps sustain behavior over long horizons.** We next ablate the two design choices involved in midtraining on $\beta$-<span class="smallcaps">Data</span>. First, we study whether recent action history helps the policy select how to continue a low-level behavior, beyond what is specified by the current observation and subtask instruction. We compare policies trained on $\beta$-<span class="smallcaps">Data</span> and on standard demonstrations, trained and evaluated either with a 120-step action history or without history, using matched training and evaluation settings otherwise. Figure 10(a) shows that the benefit is largest for $\beta$-<span class="smallcaps">Data</span> on long-horizon tasks. In simulation, on OOD long-horizon tasks, history improves $\beta$-<span class="smallcaps">Data</span> success from 41.6% to 57.6%, compared with a 4% improvement for the policy trained on standard demonstrations, and increases task progress from 62.8% to 77.6%. All five OOD Long tasks improve. On ID long-horizon tasks, $\beta$-<span class="smallcaps">Data</span> success increases from 28.8% to 34.0%, with task progress increasing from 47.0% to 58.9%. In contrast, history has little effect on the easier OOD Short and Medium tasks, where $\beta$-<span class="smallcaps">Data</span> is already near saturation.

r0.6 ![](images/e544be43b935c8cf65ce9fb97b6102108cbab94e39693853f5800034ac81fb38.webp)

These results support the role of action history as context when training on $\beta$-<span class="smallcaps">Data</span>. Long adversarial trajectories in $\beta$-<span class="smallcaps">Data</span> expose the policy to diverse low-level behaviors, and recent actions help distinguish which stage of such a maneuver the policy is currently executing. This is particularly important on long-horizon tasks, where repeated manipulation and rearrangement continually change the constraints faced by the policy. Thus, improving connected behavioral coverage (CBC) of the training dataset alone is not sufficient: the policy must also condition on its recent behavior to select an appropriate continuation from that coverage.

**Ablation 2: Subtask annotations <span style="color: magenta">(D1)</span> improve held-out performance.** We next study the role of the segment-level outcome annotations used during midtraining. We compare the two execution settings from Section 3: direct execution from a single full-task instruction, and hierarchical execution, where a high-level planner provides the policy with the current subtask. The two settings differ in both the training annotations and the instructions given at execution. The intuition is that a subtask instruction makes the immediate goal explicit, while action history specifies how the current attempt has unfolded. Figure 10(b) shows that providing subtask instructions substantially improves performance on OOD tasks. For $\beta$-<span class="smallcaps">Data</span>, success on OOD Long tasks increases from 20.0% to 57.6%, with task progress increasing from 52.6% to 77.6%; on OOD Medium tasks, success increases from 62.5% to 91.5%. Policies trained on standard demonstrations also benefit, improving from 4.8% to 39.2% on OOD Long tasks and from 2.5% to 71.0% on OOD Medium tasks. The gains are much smaller and more mixed on ID tasks, suggesting that explicitly specifying the local outcome is most useful when the policy needs to generalize to new tasks.

Finally, we observe that ***subtask decomposition does not remove the need for increasing connected behavioral coverage***. Even when policies trained on $\beta$-<span class="smallcaps">Data</span> and on standard demonstrations receive subtask instructions, $\beta$-<span class="smallcaps">Data</span> exceeds the policy trained on standard demonstrations by 20.5% and 18.4% on OOD Medium and Long tasks, respectively. However, both policies remain at or below a success rate of 16% on the hardest OOD rearrangement tasks, showing that specifying *what* outcome to pursue does not by itself determine *how* to realize it. Together with Ablation 1, these results suggest complementary roles for the two design choices: subtask annotations specify the outcome we desire, while action history provides context for selecting an appropriate continuation from the behavioral repertoire of the policy.

Takeaways: Subtask instructions and action history

- Action-history conditioning is more useful for $\beta$-<span class="smallcaps">Data</span> on longer tasks.

- Subtask instructions improve OOD performance for both policies, but $\beta$-<span class="smallcaps">Data</span> retains an advantage over standard demonstrations.

### 6 Results: Training on $\beta$-<span class="smallcaps">Data</span> Enables Efficient Online Finetuning

Next, we study whether training with $\beta$-<span class="smallcaps">Data</span> also improves the resulting policy’s ability to learn from its own experience. Why could this be true? First, broader low-level behavioral coverage should help a policy generate successful experience more easily: a policy that can recover from challenging situations and retry is more likely to succeed. Second, even given the same number of successful rollouts, the content of those rollouts can differ across policies. A policy with broader coverage can succeed from a wider range of states and through more diverse low-level behaviors, potentially providing richer supervision for subsequent on-policy updates[^2]. We study these possibilities when finetuning $\beta$-<span class="smallcaps">Data</span> policies via filtered BC. In this procedure, the current policy collects rollouts, admits the successful ones, and is repeatedly updated on a mixture of these admitted successful trajectories and existing offline data.

<span style="color: lightblue">**Result : $\beta$-<span class="smallcaps">Data</span> makes useful online experience substantially easier to collect on challenging tasks.**</span> The largest difference appears on long-horizon tasks, where a successful trajectory may require recovering from local failures while still completing the full task. As shown in Figure 11 (right) and Figure 13 in Appendix G, the total rollout count, averaged across the five OOD Long tasks, is 160 from the $\beta$-<span class="smallcaps">Data</span> initialization, compared with 3,810 from the policy trained on standard demonstrations. Despite this substantially smaller interaction budget, $\beta$-<span class="smallcaps">Data</span> improves from 57.6% to 73.2% success, while the policy trained on standard demonstrations improves from 39.2% to 52.0%. Across these tasks, the performance improvement per rollout is higher for $\beta$-<span class="smallcaps">Data</span> than for standard demonstrations. Thus, the $\beta$-<span class="smallcaps">Data</span> initialization lowers the interaction cost of obtaining experience for online improvement.

**Fitting a law to online finetuning performance.** A policy that starts with a higher success rate can collect successful trajectories in fewer attempts. We therefore ask how much each policy improves after admitting the same number of successful trajectories. On the held-out long-horizon tasks, we model success after finetuning as a function of the initial success rate $p_0$ and the number of admitted successful trajectories $M$. This follows the distinction between initial model capability and post-training budget in scaling studies of language-model reinforcement learning \[38\]. We model $\log\frac{p}{1-p}$ rather than the success rate $p$ itself, so the output of the law can span the entire real line. We use $\log M$ so that each doubling of $M$ adds the same amount, $c\log 2$, to $\log\frac{p_M}{1-p_M}$: doubling the number of successful trajectories from 10 to 20 has the same modeled effect as doubling it from 20 to 40. For each dataset, we fit (Figure 11): $$\begin{align*}
\boxed{\smash[b]{\log\frac{p_M}{1-p_M} \;=\; \underbrace{a + b\,\log\frac{p_0}{1-p_0}\rule[-13pt]{0pt}{13pt}}_{\text{initial success rate}} \;+\; \underbrace{c\,\log{M}\rule[-13pt]{0pt}{13pt}}_{\text{online experience}}}\vphantom{\ln\frac{p_M}{1-p_M}}}\rule[-31pt]{0pt}{31pt}
\end{align*}$$

![](images/0f3680331a4bb161df3834709883ceb758d662485c788eb1299f07a6d1a7eb62.webp)

Figure 11: <span>**On held-out long-horizon tasks, the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> starts higher and improves more with online experience.** On simulated ***grocery packing*** tasks, success rate averaged over the five tasks, against the number of admitted successful trajectories <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>M</mi><annotation encoding="application/x-tex">M</annotation></semantics></math> (left) and against the total number of online rollouts, including failures (right). Dashed lines show the law fitted separately to each training dataset. At <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>M</mi><mo>=</mo><mn>50</mn></mrow><annotation encoding="application/x-tex">M = 50</annotation></semantics></math>, the policy trained on standard demonstrations remains below the initial success rate of the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (dotted line).</span>

where $p_0$ is the initial success rate on the task and $p_M$ is the success rate after $M = 10, 20, \dots, 50$ admitted successful trajectories. Here, $a$ is the intercept, $b$ captures the effect of the initial success rate, and $c$ the effect of the amount of ***successful*** online experience. $\beta$-<span class="smallcaps">Data</span> policies start from a higher success rate (57.6% against 39.2%) and improve to 73.2% after fifty admitted successful trajectories, while policies trained on standard demonstrations improve to 52.0% and remain below the initial success rate of $\beta$-<span class="smallcaps">Data</span> policies. Between $M = 10$ and $M = 50$, the law gives a larger effect of online experience for $\beta$-<span class="smallcaps">Data</span> policies ($c = 0.43$, with a 95% bootstrap confidence interval over tasks from $0.09$ to $0.74$) than for policies trained on standard demonstrations ($c = 0.20$, from $0.02$ to $0.48$). At a fixed initial success rate, each doubling of $M$ raises $\log\frac{p_M}{1-p_M}$ by $c\log 2$: by $0.30$ for $\beta$-<span class="smallcaps">Data</span> and by $0.14$ for standard demonstrations. This suggests that the utility of each new successful rollout from a $\beta$-<span class="smallcaps">Data</span> policy is higher than that of a policy trained on standard demonstrations.

r0.5

| Training data | Success (%) | Progress (%) |
|:---|:--:|:--:|
| Standard demonstrations | $20.0 \rightarrow 20.0$ | $45.0 \rightarrow 68.3$ |
|  |  |  |
| **$\beta$-<span class="smallcaps">Data</span> (Ours)** | $60.0 \rightarrow \textbf{85.0}$ | $74.4 \rightarrow \textbf{98.3}$ |
|  |  |  |

Measuring the effect of online experience by the total number of online rollouts, including failures, in place of $M$, with a separate intercept for each task in place of the initial-success term, gives a similar result (Figure 11, right; $c = 0.46$, from $0.08$ to $0.86$, against $c = 0.20$, from $0.01$ to $0.57$).

![](images/9bba6558aee8562cdb1b91fea2602e09e6834d515592f0f5afb262062ea1f86e.webp)

Figure 12: <span>***[Spurious correlations analysis]* In these rollouts, the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> attends to the instructed item before and after online finetuning, while the baseline trained on standard demonstrations attends diffusely or elsewhere.** Real-world bimanual xArm ***grocery packing*** rollouts. The first frame for each policy shows attention from the name of the item in the instruction to the wrist-camera image, computed on the same frame for both policies; the region receiving the most attention is circled and magnified. The remaining two frames show the rollout of that policy. ***Top:*** before online finetuning, both policies are instructed to pack the yak. The <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> policy attends tightly to the yak and packs it; the attention of the baseline is diffuse, and it packs the chip bag into the large box. ***Bottom:*** after online finetuning, both policies are instructed to pack the hand soap, shown after the baseline has knocked it down. The <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> policy attends to the soap and packs it; the baseline attends inside the small box and packs the gum.</span>

<span style="color: lightblue">**Result : $\beta$-<span class="smallcaps">Data</span> improves through online finetuning on the bimanual, real-world packing task.**</span> We next test whether the policy trained on $\beta$-<span class="smallcaps">Data</span> can improve through successful experience collected on the real-world bimanual xArm packing task. Starting from the midtraining checkpoint, we collect twenty admitted successful trajectories and perform ten gradient updates after each admitted success, for 200 updates in total. Each training batch mixes equal amounts of offline demonstrations and online successful experience. The policy improves from $12/20$ ($60\%$) to $17/20$ ($85\%$) full-task success, while task progress increases from $74.4\%$ to $98.3\%$ (Table 2). Selected rollouts in Figure 21 in Appendix J illustrate a change in behavior: the zero-shot policy fails to pack the mustard, while the policy after online finetuning packs it and continues until all items are packed. In contrast, the policy midtrained on standard demonstrations does not improve from $20\%$ success before finetuning (Table 2). It needs 82 rollouts to collect twenty admitted successful trajectories, while the $\beta$-<span class="smallcaps">Data</span> policy only needs 28.

**Dynamics of finetuning with $\beta$-<span class="smallcaps">Data</span>.** We next study why $\beta$-<span class="smallcaps">Data</span> enables faster and more effective finetuning on the real robot, compared with the policy trained on standard demonstrations. To ground our understanding of this difference, we examine what the online finetuning process reinforces. As shown in Figure 12, policies trained on standard demonstrations appear to rely on some spurious aspects of the scene: before online finetuning, the policy packs the chip bag when it is instructed to pack the yak in 11 of 20 trials. This reliance persists through finetuning, and finetuning reinforces repeated grasping failures of the same kind: after online finetuning, the policy knocks down or drops the hand soap in 12 of 20 trials, and in 6 of these trials it then packs the gum, which the instruction does not name. In contrast, with $\beta$-<span class="smallcaps">Data</span>, reliance on spurious cues present in the initial policy diminishes over time: the policy packs an item that the instruction does not name in 3 of 20 trials before online finetuning and in none after. The attention maps in Figure 12 show the same difference: the attention from the words that name the item falls on that item for the $\beta$-<span class="smallcaps">Data</span> policy, while for the policy trained on standard demonstrations it is spread out or falls elsewhere, and online finetuning does not fix this issue.

Takeaways: Online finetuning

- $\beta$-<span class="smallcaps">Data</span> policies require substantially fewer rollouts to see an improvement than policies trained on standard demonstrations. Both the initial policy success rate and “quality” of successful rollouts contribute to effective online finetuning of the $\beta$-<span class="smallcaps">Data</span> policy.

### 7 Related Work

**Data scaling in robot learning.** The success of foundation models \[22, 15, 3\] has motivated efforts to scale data, model size, and compute in robot learning. Scaling real-world demonstrations has enabled both dexterous task-specific policies \[51\] and increasingly generalist policies spanning tasks, environments, and embodiments \[32, 2\]. As robot datasets continue to grow, an important question is therefore not only how much data to collect, but what kind of experience is most productive to scale. Our work focuses on this question at the level of low-level behavior: standard demonstrations, teleoperated or otherwise, provide broad task and state coverage, but may still provide narrow coverage over the different ways a policy can adapt, recover, and continue making progress. In contrast, $\beta$-<span class="smallcaps">Data</span> targets this coverage directly, and our results show that it scales more favorably than standard demonstrations.

**Data for imitation learning.** Because real-robot data is expensive, several works study how to use a fixed collection budget more effectively. Prior approaches broaden coverage across objects, environments, initial poses, or combinations of these factors \[28, 9, 48, 45\]. However, the resulting trajectories still largely consist of successful expert execution and do not necessarily improve low-level behavioral coverage. Play data \[30\] provides broader experience through task-agnostic interaction, but does not deliberately interrupt task progress to elicit alternative low-level behaviors. A complementary line of work collects corrections or recoveries during policy execution \[44, 18\]. While this exposes diverse behaviors from challenging states, the resulting data distribution remains tied to the failures of the base policy, making it harder to collect reusable training data independently of the downstream learner. Injecting noise into the expert’s actions during data collection, or predicting action chunks, avoids the exponential compounding of imitation errors \[49\]. Adversarial data collection \[19\] instead perturbs the environment or task during human teleoperation while the operator continues toward completion, naturally eliciting retries, strategy changes, and recovery without learner rollouts. We build on this idea in $\beta$-<span class="smallcaps">Data</span> and use these trajectories as midtraining data for pretrained policies. Our contribution is to study how the resulting behavioral coverage affects generalization, scaling, and online improvement. To the best of our knowledge, we are also the first to scale up adversarial data collection to complex multi-stage, bimanual tasks.

**Exploratory behaviors in robot policies.** Broad behavioral coverage can be useful in two related ways. First, it can allow a policy to continue attempting actions in order to identify a successful realization of a task *within* a single rollout. Analogously, language and vision-language models can revise intermediate solutions through reasoning and interaction \[43, 46, 47, 12\], while recurrent policies can adapt their behavior based on previous observations and actions \[7\]. In robotics, this motivates policies that can retry, recover, or change low-level strategy rather than committing to a single execution attempt or strategy. Second, a policy’s behavioral coverage determines the experience it can generate for subsequent learning. Reinforcement-learning methods encourage exploration through action noise \[8\], entropy maximization \[14\], or intrinsic rewards \[33, 4\], while offline approaches learn behavioral priors, skills, or exploratory policies that improve subsequent data collection \[39, 34, 42\]. Robot policies can also improve from their own experience \[1\]. Recent work finetunes pretrained vision-language-action policies with online reinforcement learning \[13, 5\], or lets the robot practice downstream tasks autonomously with a reward function and a success detector obtained from the pretrained model \[11\]. These methods study how to learn from online experience given a pretrained policy. Our work is complementary: we study how the midtraining demonstrations shape the experience that a policy collects for online finetuning. Recent work also broadens pretrained robot-policy behavior by modeling uncertainty in demonstrator actions \[41\] or using timestep-modulated pretraining \[16\]. We also compare our approach with PostBC \[41\] in Section 5, and find that PostBC broadens the action distribution without improving behavioral coverage meaningfully. In contrast, we aim to build exploratory behavior into a pretrained robot policy by midtraining it on $\beta$-<span class="smallcaps">Data</span>. The resulting policy can use alternative low-level behaviors to sustain progress on unfamiliar configurations and generate experience for subsequent finetuning.

**Frontier models for robot control.** Recent work studies frontier models for both planning and direct robot control. Gemini Robotics is a vision-language-action model trained for robot control \[10\]. Other work runs a general-purpose frontier model directly as the robot policy. GPT-6 Astra produces end-effector targets for simulated manipulation tasks without task-specific finetuning \[50\], and controls the robot on selected long-horizon household tasks in simulation through observation and motion tools, starting from its own practice on training instances \[25\]. These approaches remain limited in low-level execution. Code-as-policies methods can only use the behaviors that their perception modules can describe and their control primitives provide \[27, 20\]. When a frontier model produces the actions directly, it generalizes on tasks that require semantic understanding, but performs poorly on tasks that require precision, dynamic control, or bimanual coordination \[50\], and a household episode takes about 17 times longer than real time \[25\]. $\beta$-<span class="smallcaps">Data</span> targets this low-level execution: we study how midtraining demonstrations affect low-level behavior once a subtask instruction is given.

### 8 Discussion and Perspectives on Future Work

In this paper, we studied whether broadening coverage over low-level behaviors improves robot policies and their ability to learn from autonomous interaction (“post-training”). Our tasks remain challenging even when a frontier LLM-level high-level planner specifies what to do next, and our results show that deliberately collecting this form of midtraining data improves policy performance and adaptation. Our results also suggest benefits to feature learning arising from broader and more intricate state-action coverage offered by $\beta$-<span class="smallcaps">Data</span>. More rigorously understanding how broader behavioral coverage affects the features a policy learns, and how these features contribute to downstream performance and improvement, is an important direction for future work. It remains unclear whether comparable benefits would emerge simply by scaling naturally collected demonstrations in a “grokking” fashion, or whether deliberate changes to data collection are needed.

These behaviors also raise questions about how to enable more autonomous improvement. A policy trained to recover from perturbed states may be able to continue from the states left by its own failed attempts or execute behaviors needed to reset the environment. Frontier models could also help coordinate resets using learned low-level policies. Understanding when to continue pursuing a goal, when to reset, and how to carry out these resets could make autonomous practice more effective. There is also an opportunity to combine $\beta$-<span class="smallcaps">Data</span> with intervention-based collection. Human interventions provide targeted corrections for the states visited and mistakes made by a particular policy, while $\beta$-<span class="smallcaps">Data</span> can be collected independently of that policy. How to combine this reusable midtraining data with policy-specific corrections and autonomous experience remains an open question.

Finally, we would like to understand how $\beta$-<span class="smallcaps">Data</span> scales across more tasks, embodiments, and adversaries. Our protocol requires only that perturbations be reversible by the operator; their form is otherwise unrestricted, so the collected data can vary substantially across adversaries. In our experiments, data was collected by 10 different people. Despite this variation, we observe consistent scaling trends in our experiments. This motivates a question analogous to those studied in language modeling: can heterogeneous human-generated data yield predictable improvements as collection scales? Testing whether the benefits of $\beta$-<span class="smallcaps">Data</span> persist at larger scales is a direct next step. Automating the adversary, or standardizing aspects of the protocol without restricting behavioral diversity, could make this collection easier. Understanding the trade-offs between standardization and embracing diversity and heterogeneity is another interesting direction for future work.

### Acknowledgments

We thank Saksham Singh, Sreyas Venkataraman, Anthony Liang, Paarth Shah, Masha Itkina, and Patrick Miller for feedback and discussions. We thank Limin Wei, Naveen Enock, Jeffrey Yu, Niharika Pant, and David Shustin for their help with robot setups and data collection. We thank members of the CMU AIRe and RCHI labs, and UW WEIRD lab for their support. This work was primarily funded by the Toyota Research Institute U2.0 and U3.0 programs. We thank the Babel computing cluster at Carnegie Mellon University, the TPU research cloud (TRC) program of Google Cloud, the Delta AI cluster at NCSA, and NVIDIA for compute support associated with different parts of the project. We also thank the CMU FLAME center for providing compute resources on the Orchard cluster.

### Author Contributions

ZH initially proposed the idea of studying exploration via data collection protocols, and K formulated the data collection protocol to be used in practice and scaled it up with input from ZH. K designed and built the simulation environments with guidance from ZH and others, and set up the real-world packing task. ZH and RW designed the LEGO task in the real world. YZ, SY, KT, and VT from UW owned and designed the garment folding task with inputs from K and ZH. K and ZH designed different parts and versions of the codebase, designed and debugged policy training experiments in different domains of this paper. ZH proposed and implemented the action history component of the VLA policy. K wrote the formal definition of connected behavioral coverage and its measurement with inputs from AK and ZH. K set up the online finetuning experiments in simulation and ran real-world packing online finetuning. Both K and ZH performed several analyses with inputs from AK, many of which did not make it into the final paper. YL and RW helped with data collection, robot policy evaluations, and online finetuning experiments on the real robots at CMU. Both K and ZH designed, performed, and analyzed the experiments and wrote the paper. K, ZH, and AK worked on writing the manuscript and polishing the overall narrative and story. K ran the comparison to frontier models. DS provided feedback on the initial idea development, AG supervised the UW part of the project, and AG, ZE, AO, and KA gave regular feedback on the underlying research process and the manuscript. All authors contributed to ideas and feedback at various stages of the project, helped with editing, and contributed to the overall project.

## References

[1] Konstantinos Bousmalis, Giulia Vezzani, Dushyant Rao, et al. : A self-improving generalist agent for robotic manipulation. *Transactions on Machine Learning Research*, 2023. URL <https://arxiv.org/abs/2306.11706>.

[2] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. : Vision-language-action models transfer web knowledge to robotic control. *arXiv preprint arXiv:2307.15818*, 2023.

[3] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. *Advances in Neural Information Processing Systems*, 33: 1877–1901, 2020.

[4] Yuri Burda, Harrison Edwards, Amos Storkey, and Oleg Klimov. Exploration by random network distillation. *arXiv preprint arXiv:1810.12894*, 2018.

[5] Yuhui Chen, Shuai Tian, Shugao Liu, Yingting Zhou, Haoran Li, and Dongbin Zhao. Conrft: A reinforced fine-tuning method for vla models via consistency policy. *arXiv preprint arXiv:2502.05450*, 2025.

[6] Cheng Chi, Zhenjia Xu, Chuer Pan, Eric Cousineau, Benjamin Burchfiel, Siyuan Feng, Russ Tedrake, and Shuran Song. Universal manipulation interface: In-the-wild robot teaching without in-the-wild robots. In *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[7] Yan Duan, John Schulman, Xi Chen, Peter L Bartlett, Ilya Sutskever, and Pieter Abbeel. $^2$: Fast reinforcement learning via slow reinforcement learning. *arXiv preprint arXiv:1611.02779*, 2016.

[8] Scott Fujimoto, Herke Hoof, and David Meger. Addressing function approximation error in actor-critic methods. In *International Conference on Machine Learning*, pages 1587–1596. PMLR, 2018.

[9] Jensen Gao, Annie Xie, Ted Xiao, Chelsea Finn, and Dorsa Sadigh. Efficient data collection for robotic manipulation via compositional generalization. *arXiv preprint arXiv:2403.05110*, 2024.

[10] Gemini Robotics Team et al. : Bringing AI into the physical world. *arXiv preprint arXiv:2503.20020*, 2025. URL <https://arxiv.org/abs/2503.20020>.

[11] Seyed Kamyar Seyed Ghasemipour, Ayzaan Wahid, Jonathan Tompson, Pannag Sanketi, and Igor Mordatch. Self-improving embodied foundation models. In *Proceedings of the 39th International Conference on Neural Information Processing Systems*, pages 112651–112686, 2025.

[12] Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Peiyi Wang, Qihao Zhu, Runxin Xu, Ruoyu Zhang, Shirong Ma, Xiao Bi, et al. : Incentivizing reasoning capability in LLMs via reinforcement learning. *arXiv preprint arXiv:2501.12948*, 2025.

[13] Yanjiang Guo, Jianke Zhang, Xiaoyu Chen, Xiang Ji, Yen-Jen Wang, Yucheng Hu, and Jianyu Chen. Improving vision-language-action model with online reinforcement learning. In *2025 IEEE International Conference on Robotics and Automation (ICRA)*, pages 15665–15672. IEEE, 2025.

[14] Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In Jennifer Dy and Andreas Krause, editors, *Proceedings of the 35th International Conference on Machine Learning*, volume 80 of *Proceedings of Machine Learning Research*, pages 1861–1870. PMLR, 10–15 Jul 2018. URL <https://proceedings.mlr.press/v80/haarnoja18b.html>.

[15] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training compute-optimal large language models. *arXiv preprint arXiv:2203.15556*, 2022.

[16] Matthew M. Hong, Jesse Zhang, Anusha Nagabandi, and Abhishek Gupta. : Diffusion timestep-modulated pretraining enables exploration for efficient policy finetuning. In *Robotics: Science and Systems (RSS)*, 2026.

[17] Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen. : Low-rank adaptation of large language models. *arXiv preprint arXiv:2106.09685*, 2021. URL <https://arxiv.org/abs/2106.09685>.

[18] Zheyuan Hu, Robyn Wu, Naveen Enock, Jasmine Li, Riya Kadakia, Zackory Erickson, and Aviral Kumar. : Robot learning for long-horizon tasks by scaling recovery and correction. *IEEE Transactions on Robotics*, 2026.

[19] Siyuan Huang, Yue Liao, Siyuan Feng, Shu Jiang, Si Liu, Hongsheng Li, Maoqing Yao, and Guanghui Ren. Adversarial data collection: Human-collaborative perturbations for efficient and robust robotic imitation learning. *arXiv preprint arXiv:2503.11646*, 2025.

[20] Wenlong Huang, Chen Wang, Ruohan Zhang, Yunzhu Li, Jiajun Wu, and Li Fei-Fei. Voxposer: Composable 3d value maps for robotic manipulation with language models. *arXiv preprint arXiv:2307.05973*, 2023.

[21] Shun Iwase, Patrick Miller, Jonathan Yao, Krishna Murthy Jatavallabhula, and Sergey Zakharov. : A toolkit for policy learning with YAM bimanual robot arms, 2026.

[22] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*, 2020.

[23] Michael Kelly, Chelsea Sidrane, Katherine Driggs-Campbell, and Mykel J. Kochenderfer. : Interactive imitation learning with human experts. In *2019 International Conference on Robotics and Automation (ICRA)*, pages 8077–8083, 2019. .

[24] Shreyas Kowshik, Sreyas Venkataraman, Leo Wang, Niharika Pant, Max Simchowitz, and Aviral Kumar. Adaptation of generalist robot policies with minimal data. *arXiv preprint arXiv:2608.11363*, 2026.

[25] Ilia Larchenko, Gleb Zarin, Atindra Nair, Keerti Manney, Vitaly Kleban, Mirko Kiefer, and Anjana Yodaiken. One policy for 100 household tasks: Our solution for the 2026 behavior challenge. *arXiv preprint arXiv:2611.14432*, 2026.

[26] Michael Laskey, Jonathan Lee, Roy Fox, Anca Dragan, and Ken Goldberg. : Noise injection for robust imitation learning. In *Conference on Robot Learning*, pages 143–156. PMLR, 2017.

[27] Jacky Liang, Wenlong Huang, Fei Xia, Peng Xu, Karol Hausman, Brian Ichter, Pete Florence, and Andy Zeng. Code as policies: Language model programs for embodied control. In *2023 IEEE International conference on robotics and automation (ICRA)*, pages 9493–9500. IEEE, 2023.

[28] Fanqi Lin, Yingdong Hu, Pingyue Sheng, Chuan Wen, Jiacheng You, and Yang Gao. Data scaling laws in imitation learning for robotic manipulation. *arXiv preprint arXiv:2410.18647*, 2024.

[29] Huihan Liu, Soroush Nasiriany, Lance Zhang, Zhiyao Bao, and Yuke Zhu. Robot learning on the job: Human-in-the-loop autonomy and learning during deployment. In *Robotics: Science and Systems (RSS)*, 2023.

[30] Corey Lynch, Mohi Khansari, Ted Xiao, Vikash Kumar, Jonathan Tompson, Sergey Levine, and Pierre Sermanet. Learning latent plans from play. *Conference on Robot Learning (CoRL)*, 2019. URL <https://arxiv.org/abs/1903.01973>.

[31] Max Sobol Mark, Tian Gao, Georgia Gabriela Sampaio, Mohan Kumar Srirama, Archit Sharma, Chelsea Finn, and Aviral Kumar. Policy agnostic rl: Offline rl and online rl fine-tuning of any class and backbone. *arXiv preprint arXiv:2412.06685*, 2024.

[32] Abby O’Neill, Abdul Rehman, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. : Robotic learning datasets and RT-X models. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 6892–6903. IEEE, 2024.

[33] Deepak Pathak, Pulkit Agrawal, Alexei A Efros, and Trevor Darrell. Curiosity-driven exploration by self-supervised prediction. In *International Conference on Machine Learning*, pages 2778–2787. PMLR, 2017.

[34] Karl Pertsch, Youngwoon Lee, and Joseph Lim. Accelerating reinforcement learning with learned skill priors. In *Conference on Robot Learning*, pages 188–204. PMLR, 2021.

[35] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, et al. : A vision-language-action model with open-world generalization. *arXiv preprint arXiv:2504.16054*, 2025.

[36] Physical Intelligence, Bo Ai, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Greg Balke, Kevin Black, George Bokinsky, Shihao Cao, Thomas Charbonnier, et al. : A steerable generalist robotic foundation model with emergent capabilities. *arXiv preprint arXiv:2604.15483*, 2026.

[37] Amrith Setlur, Matthew Yang, Charlie Snell, Jeremiah Greer, Ian Wu, Virginia Smith, Max Simchowitz, and Aviral Kumar. e3: Learning to explore enables extrapolation of test-time compute for llms. In *International Conference on Learning Representations*, volume 2026, pages 127323–127361, 2026.

[38] Jingyan Shen, Ang Li, Salman Rahman, Yifan Sun, Micah Goldblum, Matus Telgarsky, and Pavel Izmailov. Understanding reasoning from pretraining to post-training. *arXiv preprint arXiv:2607.16097*, 2026.

[39] Avi Singh, Huihan Liu, Gaoyue Zhou, Albert Yu, Nicholas Rhinehart, and Sergey Levine. Parrot: Data-driven behavioral priors for reinforcement learning. *arXiv preprint arXiv:2011.10024*, 2020.

[40] Emanuel Todorov, Tom Erez, and Yuval Tassa. : A physics engine for model-based control. In *2012 IEEE/RSJ International Conference on Intelligent Robots and Systems*, pages 5026–5033. IEEE, 2012. .

[41] Andrew Wagenmaker, Perry Dong, Raymond Tsao, Chelsea Finn, and Sergey Levine. Posterior behavioral cloning: Pretraining BC policies for efficient RL finetuning, 2025. URL <https://arxiv.org/abs/2512.16911>.

[42] Andrew Wagenmaker, Zhiyuan Zhou, and Sergey Levine. Behavioral exploration: Learning to explore via in-context adaptation. In Aarti Singh, Maryam Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix Berkenkamp, Tegan Maharaj, Kiri Wagstaff, and Jerry Zhu, editors, *Proceedings of the 42nd International Conference on Machine Learning*, volume 267 of *Proceedings of Machine Learning Research*, pages 61885–61912. PMLR, 13–19 Jul 2025. URL <https://proceedings.mlr.press/v267/wagenmaker25a.html>.

[43] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems*, 35: 24824–24837, 2022.

[44] Philipp Wu, Yide Shentu, Qiayuan Liao, Ding Jin, Menglong Guo, Koushil Sreenath, Xingyu Lin, and Pieter Abbeel. : Human-in-the-loop interactive imitation learning for robot manipulation. *arXiv preprint arXiv:2503.07771*, 2025.

[45] Yuyang Xiao, Yifei Zhou, Haoran Wang, Wenxuan Ou, and Yuxiao Liu. Towards generalizable robotic data flywheel: High-dimensional factorization and composition. *arXiv preprint arXiv:2603.25583*, 2026.

[46] Shunyu Yao, Jeffrey Zhao, Dian Yu, Nan Du, Izhak Shafran, Karthik Narasimhan, and Yuan Cao. : Synergizing reasoning and acting in language models. *arXiv preprint arXiv:2210.03629*, 2022.

[47] Michał Zawalski, William Chen, Karl Pertsch, Oier Mees, Chelsea Finn, and Sergey Levine. Robotic control via embodied chain-of-thought reasoning. *arXiv preprint arXiv:2407.08693*, 2024.

[48] Lihan Zha, Apurva Badithela, Michael Zhang, Justin Lidard, Jeremy Bao, Emily Zhou, David Snyder, Allen Z Ren, Dhruv Shah, and Anirudha Majumdar. Guiding data collection via factored scaling curves. *arXiv preprint arXiv:2505.07728*, 2025.

[49] Thomas T Zhang, Daniel Pfrommer, Chaoyi Pan, Nikolai Matni, and Max Simchowitz. Action chunking and exploratory data collection yield exponential improvements in behavior cloning for continuous control. *arXiv preprint arXiv:2507.09061*, 2025.

[50] Wenbo Zhang, Kaixuan Wang, Yutao Ouyang, et al. An unexpected robot policy: Early evaluations of GPT-6 Astra on RoboDojo and beyond. *arXiv preprint arXiv:2609.24170*, 2026. URL <https://arxiv.org/abs/2609.24170>.

[51] Tony Z Zhao, Jonathan Tompson, Danny Driess, Pete Florence, Kamyar Ghasemipour, Chelsea Finn, and Ayzaan Wahid. unleashed: A simple recipe for robot dexterity. *arXiv preprint arXiv:2410.13126*, 2024.

# Appendices

### A Simulation task descriptions

This appendix describes the twenty simulated packing tasks that we evaluate in Sections 5 and 6, and defines the short, medium, and long categories used in Table 1. The twenty evaluation tasks consist of eight in-distribution (ID) training tasks and twelve held-out out-of-distribution (OOD) tasks.

**Task categories.** We group tasks by the object-level changes required from their initial configurations. Short-horizon tasks require one or two object-level outcomes, such as a placement or the removal of an obstruction. Medium-horizon tasks require three to five direct placements. Long-horizon tasks require either three or more changes, at least one of which removes or transfers existing tray contents, or the placement of eight to ten objects. The OOD split contains three short-horizon, four medium-horizon and five long-horizon tasks. The ID split contains three medium-horizon and five long-horizon tasks.

**Subtask counts.** Table 3 counts one subtask for each required placement, transfer or obstruction removal. An object that is already in its required location adds no subtask, and moving an object from one tray to another counts as one subtask.

| Split | Task | Full goal (summary) | Subtasks |
|:---|:---|:---|---:|
| **Short** |  |  |  |
| OOD | Task 1 | Move the gelatin box from medium to small, then pack the foam brick into small. | 2 |
| OOD | Task 2 | Pack the gelatin box and foam brick into the medium tray alongside the sugar box already there. | 2 |
| OOD | Task 7 | Remove the soup can obstructing the small tray while retaining the gelatin box and foam brick there. | 1 |
| **Medium** |  |  |  |
| OOD | Task 9 | Pack the gelatin box and foam brick into medium; pack the sugar box and tuna can into large. | 4 |
| OOD | Task 10 | Pack the soup can into small, the sugar box into medium, and the cracker box and gelatin box into large. | 4 |
| OOD | Task 11 | Pack the foam brick and sugar box into medium; pack the soup can, tuna can, and gelatin box into large. | 5 |
| OOD | Task 12 | Pack the gelatin box into small, the foam brick and sugar box into medium, and the soup can and cracker box into large. | 5 |
| ID | Task 1 | Pack the cracker box, soup can, gelatin box, and foam brick into the large tray. | 4 |
| ID | Task 3 | Pack the cracker box and soup can into the medium tray; the sugar box and foam brick into the large tray. | 4 |
| ID | Task 4 | Pack the cracker box, soup can, and gelatin box into the large tray; leave the foam brick and tuna can unpacked. | 3 |
| **Long** |  |  |  |
| OOD | Task 3 | Remove the cracker box from medium, then pack the sugar box and foam brick there; keep the gelatin box in small. | 3 |
| OOD | Task 4 | Move the gelatin box and foam brick from medium to small, then pack the sugar box into medium; retain the soup can there. | 3 |
| OOD | Task 5 | Five objects start in large: keep the cracker box there, move the sugar box and soup can to medium, and the gelatin box and foam brick to small. | 4 |
| OOD | Task 6 | Move the soup can from small to medium and the gelatin box and foam brick from medium to small. Pack the sugar box into medium. | 4 |
| OOD | Task 8 | Redistribute five misplaced objects: the cracker box to large, the sugar box and soup can to medium, and the gelatin box and foam brick to small. | 5 |
| ID | Task 2 | Clear three obstructions from the medium tray, then pack the sugar box and gelatin box there. | 5 |
| ID | Task 5 | Route six specified objects to the large tray; place the mug and can opener in the medium tray. | 8 |
| ID | Task 6 | Sort nine objects by size and type: large items to large, cans and the canister to medium, small flat items to small. | 9 |
| ID | Task 7 | Sort ten objects: food and food containers to large, the mug to medium, and the can opener and foam brick to small. | 10 |
| ID | Task 8 | Distribute ten objects by explicit assignment across three trays: four to large, three to medium, and three to small. | 10 |

Table 3: **Simulation tasks.** Tasks are grouped by the horizon categories defined above, and each group shows its OOD tasks first and then its ID tasks.

### B Robot setups

This appendix describes the three bimanual robot platforms of Section 3: the xArm setup for real-world grocery packing, the YAM setup for LEGO disassembly and sorting, and the Raiden YAM setup for garment folding.

**xArm setup.** The platform uses two 7-DoF UFactory xArm 7 arms with xArm grippers fitted with scaled-down soft grippers. An overhead ZED Mini stereo camera and two wrist-mounted Intel RealSense D405 cameras provide RGB observations at 60 Hz. Operators teleoperate the arms with Meta Quest 3 VR controllers, following the setup of RaC \[18\]: controller motions are mapped to end-effector motions, and we read the controller poses with the `oculus_reader` package.[^3]

**YAM setup.** The platform uses two 6-DoF I2RT YAM arms with two-finger grippers. Three global-shutter USB RGB cameras, one overhead and one on each wrist, capture $1920\times1080$ images at 60 Hz with fixed exposure and white balance. Robot states streamed at 200 Hz are interpolated to the shared timestamp of each camera frame set. The state and absolute action targets each contain 12 arm joint positions and two gripper positions. Two Dynamixel-based GELLO leader arms are read at 200 Hz, with their latest positions applied and recorded at 60 Hz. On the xArm and YAM setups, operators mark subtask boundaries with a foot pedal and label each episode as a success or a failure. We label the trajectories after collection to form language-labeled subtask training episodes and resize images to $224\times224$.

**Raiden YAM setup.** The Raiden \[21\] platform consists of two 6-DoF I2RT YAM arms equipped with parallel grippers. RGB observations are streamed at 30 Hz using one overhead Intel RealSense D435 camera and two wrist-mounted Intel RealSense D405 cameras. A second pair of 6-DoF YAM arms serves as the leader devices for teleoperation, continuously sending their latest poses as control commands to the follower arms. During data collection, operators mark subtask boundaries using buttons integrated into the leader handles. After collection, each trajectory is segmented and annotated with language labels to form subtask-level training episodes. All RGB observations are resized to $224 \times 224$ before training.

### C Task definitions and progress scores

This appendix defines the success rate and the task progress reported in Table 1 (packing ratio in Table 4). A trial succeeds only when it completes all subtask requirements. For task progress in packing and LEGO disassembly, we divide the score of each trial by its maximum possible score and multiply by 100. The reported progress is the mean of these percentages across evaluation trials.

#### C.1 Simulated grocery packing

Two simulated xArm 7 arms pack grocery objects in the containers specified by the task instruction. Some tasks also require removing obstructions or transferring previously packed objects. Each target object receives one point for being packed into its assigned container while following the instruction for that object, and zero otherwise. For a task with $N$ target objects, the maximum score is $N$. The task goals and horizon categories are listed in Appendix A.

#### C.2 Real-world grocery packing (xArm)

Two xArm 7 arms pack nine grocery items into two containers. An item receives one point only when it is packed into its assigned container while following its instruction. The maximum score is therefore nine points, and each correctly packed item contributes one ninth to the progress of a trial. Full-task success requires packing all nine items correctly.

#### C.3 LEGO disassembly and sorting (YAM)

Two YAM arms disassemble interlocking LEGO structures and sort the individual bricks into their assigned trays. We evaluate two configurations: **YAM interlock** contains one assembly of six bricks, while **YAM double** contains two assemblies with nine bricks in total.

Each brick receives half a point for being separated from the assembly and another half for placement in its correct tray. The maximum scores are therefore six points for YAM interlock and nine points for YAM double. Separating all bricks without sorting them gives 50% progress. Separating and correctly sorting all bricks gives 100% progress and completes the task.

#### C.4 Garment folding (Raiden YAM)

The robot folds pants that are initially laid flat. It first folds the legs together, and then folds the garment in half. A trial is successful only when both folds are completed.

Progress is the average of the success rates of the two folds, multiplied by 100. We compute the success rate of the second fold over the trials in which the first fold succeeds.

For T-shirt folding, the robot folds both sleeves, folds the garment in half, and folds it in half again. A trial is successful only when all three folds are completed. Progress is the average of the success rates of the three folds, multiplied by 100. We compute the success rate of each fold over the trials in which the previous fold succeeds. We evaluate each policy in twenty trials on each garment.

### D Per-task zero-shot simulation results

Table 4 reports the per-task results that the simulation part of Table 1 summarizes. Standard denotes the policy trained on standard demonstrations. The packing ratio is the fraction of objects correctly placed out of the total number of objects, averaged across trials. For a task with $c$ successes in 50 trials, pass@$k$ is computed as $1-\binom{50-c}{k}/\binom{50}{k}$, with $\binom{50-c}{k}=0$ when $50-c<k$. Pass@$k$ measures success within $k$ attempts, with resets between attempts.

|  | **Standard** | **$\beta$-<span class="smallcaps">Data</span>** |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-5(lr)6-9 Task | Success |  |  |  |  |  |  |  |
| ratio | Pass@5 | Pass@10 | Success ($\Delta$) |  |  |  |  |  |
| ratio | Pass@5 | Pass@10 |  |  |  |  |  |  |
| **Out-of-distribution (OOD)** |  |  |  |  |  |  |  |  |
| *Short* |  |  |  |  |  |  |  |  |
| Task 1 | **100** | 100.0 | 100 | 100 |  | 100.0 | 100 | 100 |
| Task 2 | **98** | 99.3 | 100 | 100 |  | 99.3 | 100 | 100 |
| Task 7 | 74 | 87.0 | 100 | 100 |  | 99.0 | 100 | 100 |
| *Medium* |  |  |  |  |  |  |  |  |
| Task 9 | 92 | 96.0 | 100 | 100 |  | 100.0 | 100 | 100 |
| Task 10 | 64 | 83.5 | 100 | 100 |  | 90.5 | 100 | 100 |
| Task 11 | 50 | 66.4 | 97 | 100 |  | 92.8 | 100 | 100 |
| Task 12 | 78 | 93.6 | 100 | 100 |  | 95.6 | 100 | 100 |
| *Long* |  |  |  |  |  |  |  |  |
| Task 3 | 70 | 86.7 | 100 | 100 |  | 95.3 | 100 | 100 |
| Task 4 | 64 | 87.5 | 100 | 100 |  | 92.5 | 100 | 100 |
| Task 5 | 4 | 26.8 | 19 | 36 |  | 55.2 | 60 | 86 |
| Task 6 | 56 | 81.5 | 99 | 100 |  | 90.0 | 100 | 100 |
| Task 8 | 2 | 37.6 | 10 | 20 |  | 55.2 | 42 | 69 |
| OOD mean | 62.7 | 78.8 | 85 | 88 |  | 88.8 | 92 | 96 |
| **In-distribution (ID)** |  |  |  |  |  |  |  |  |
| *Medium* |  |  |  |  |  |  |  |  |
| Task 1 | 76 | 85.5 | 100 | 100 |  | 96.0 | 100 | 100 |
| Task 3 | 74 | 83.0 | 100 | 100 |  | 87.5 | 100 | 100 |
| Task 4 | 92 | 96.7 | 100 | 100 |  | 99.3 | 100 | 100 |
| *Long* |  |  |  |  |  |  |  |  |
| Task 2 | 90 | 92.0 | 100 | 100 |  | 98.0 | 100 | 100 |
| Task 5 | 10 | 36.8 | 42 | 69 |  | 65.5 | 94 | 100 |
| Task 6 | 0 | 24.2 | 0 | 0 |  | 48.7 | 65 | 89 |
| Task 7 | 0 | 30.6 | 0 | 0 |  | 45.2 | 42 | 69 |
| Task 8 | 0 | 23.4 | 0 | 0 |  | 37.2 | 19 | 36 |
| ID mean | 42.8 | 59.0 | 55 | 59 |  | 72.2 | 78 | 87 |
| Overall | 54.7 | 70.9 | 73 | 76 |  | 82.1 | 86 | 92 |

Table 4: **Zero-shot performance with subtask instructions.** A high-level planner provides each policy with subtask instructions. Within each split, tasks follow the structural categories in Appendix A. Each task uses 50 trials per policy and a limit of 21,600 steps, which is six minutes at 60 Hz. All metrics are percentages, and higher is better. Bold marks the higher observed success rate in each row, with both values bold on ties. Packing ratio measures the fraction of objects correctly placed out of the total number of objects. Parentheses show the difference in success rate from Standard. Pass@$k$ estimates success within $k$ attempts, as defined in the text. We weight tasks equally in the split and overall averages. Each policy has 600 OOD trials, 400 ID trials, and 1,000 trials overall. Each policy has one training run.

### E Policy training settings

Table 5 gives the settings we use to midtrain the simulated packing policies in Section 4 and to finetune them online in Section 6.

| Setting | Midtraining | Online finetuning |
|:---|:---|:---|
| Initialization | Released $\pi_{0.5}$ base checkpoint | Final midtraining checkpoint from the same dataset |
| Trainable modules | Image encoder; action expert; rank-16 backbone adapters; history network and projections | Rank-32 action-expert adapters; rank-16 backbone adapters; history network and projections |
| Frozen weights | Base language-backbone weights | Image encoder and base weights of the language backbone and action expert |
| Trainable parameters | 874M of 3.38B | 53.6M: 22.1M action-expert adapters, 27.9M backbone adapters, and 3.6M history network and projections |
| Optimizer | AdamW: $\beta_1=0.9$, $\beta_2=0.95$, $\epsilon=10^{-8}$, weight decay $10^{-10}$; gradient-norm clipping at 1 | Same as midtraining |
| Learning rate | Linear warmup over the first 5% of training to $10^{-4}$; cosine decay to $10^{-5}$ | Linear warmup over ten updates to $3\times10^{-5}$; then constant |
| Training budget | epochs over the training dataset | One successful rollout and ten gradient updates per round, for 50 rounds and 500 updates in total |
| Batch | examples from the training dataset | offline and 128 online examples |
| Weight averaging | None | Per-round exponential moving average; decay $\min\{0.95,(k+1)/(k+10)\}$ after $k\geq1$ rounds (0.85 at round 50) |
| Actions and history | -action chunks at 60 Hz; 14 action dimensions; 120-action history relative to the current state (gripper command absolute), encoded as four tokens; history noise (std. 0.015) and dropout (0.2) during training | Same as midtraining |
| Normalization | Per-coordinate 1st and 99th percentiles of the dataset mapped to $-1$ and $1$ | Fixed midtraining statistics |
| Online replay | Not applicable | Equal trajectory weights within the fresh and earlier groups; uniform sampling of eligible timesteps within each trajectory |
| Eligible online frames | Not applicable | At least one state coordinate changes by $10^{-3}$ or more; use all frames if fewer than 10% qualify |

Table 5: **Training settings for simulated packing.** Standard and $\beta$-<span class="smallcaps">Data</span> share these settings, with separate datasets and normalization statistics. The LoRA adapters act on the attention and feed-forward weights. In each round of online finetuning, we add one successful rollout to the training data (Appendix G).

#### E.1 Demonstration datasets

We collect teleoperated demonstrations in four task domains. In each domain, we compare standard demonstrations with $\beta$-<span class="smallcaps">Data</span> of about the same number of hours (Table 6). Demonstrations are recorded at 60 Hz, except garment demonstrations, which are recorded at 30 Hz. All domains use 60-action chunks and a 120-action history. For simulated packing, each policy is initialized from $\pi_{0.5}$ and midtrained for 50,000 updates with batch size 256, which is about ten passes through its dataset. The data scaling study in Appendix F uses matched data budgets of 0.65, 1.3, 2.6, and 5.2 hours.

| Task | Standard demonstrations (hours) | $\beta$-<span class="smallcaps">Data</span> (hours) |
|:---|---:|---:|
| Simulated grocery packing | 6.1 | 5.9 |
| Real-world grocery packing (xArm) | 4.4 | 4.9 |
| LEGO disassembly and sorting (YAM) | 4.0 | 4.0 |
| Pants folding (Raiden YAM) | 8.1 | 7.9 |
| T-shirt folding (Raiden YAM) | 4.2 | 4.6 |

Table 6: **Demonstration datasets.** Hours of standard demonstrations and of $\beta$-<span class="smallcaps">Data</span> for each task.

### F Data and rollout-time scaling details

This appendix gives the rollout-time results shown on the right of Figure 9 (Result 2 in Section 5). We train policies on four data budgets of standard demonstrations (Standard) or $\beta$-<span class="smallcaps">Data</span> and evaluate zero-shot success on the twelve OOD simulation tasks. As in Section 5, we use the same batch size of 256 and the same number of training epochs at every data budget.

**Rollout time at every data budget.** Table 7 gives the values of the curves on the right of Figure 9. At 1.3, 2.6, and 5.2 hours of data, $\beta$-<span class="smallcaps">Data</span> succeeds more often than standard demonstrations at every rollout limit from one to six minutes. At 0.65 hours, standard demonstrations succeed more often at every rollout limit. The packing ratio under the six-minute limit follows the same order at each data budget. At 5.2 hours, it reaches 82.8% for $\beta$-<span class="smallcaps">Data</span>, compared with 76.8% for standard demonstrations.

|  |  |  |  |  |  |  |  |
|:---|:---|---:|---:|---:|---:|---:|---:|
|  |  | Success (%) by limit |  |  |  |  |  |
| ratio (%) |  |  |  |  |  |  |  |
| (min) |  |  |  |  |  |  |  |
| completion (%) |  |  |  |  |  |  |  |
| 3-5 Data | Method | 2 min | 4 min | 6 min |  |  |  |
| 0.65 h | Standard | 14.0 | 15.8 | 16.5 | 33.7 | 5.20 | 0.8 |
| 0.65 h | $\beta$-<span class="smallcaps">Data</span> | 4.7 | 5.7 | 6.0 | 27.8 | 5.74 | 0.4 |
|  h | Standard | 21.3 | 25.3 | 26.8 | 46.8 | 4.73 | 2.0 |
| 1.3 h | $\beta$-<span class="smallcaps">Data</span> | 32.8 | 40.2 | 43.2 | 64.7 | 4.00 | 5.0 |
|  h | Standard | 36.3 | 44.0 | 46.5 | 65.8 | 3.88 | 4.5 |
| 2.6 h | $\beta$-<span class="smallcaps">Data</span> | 49.7 | 58.0 | 60.3 | 74.9 | 3.12 | 5.6 |
|  h | Standard | 47.8 | 56.7 | 58.7 | 76.8 | 3.28 | 4.6 |
| 5.2 h | $\beta$-<span class="smallcaps">Data</span> | 55.5 | 65.2 | 69.3 | 82.8 | 2.79 | 12.0 |

Table 7: **Rollout-time statistics at matched data budgets.** Standard denotes the policies trained on standard demonstrations. Packing ratio and mean time used are measured under the six-minute limit, with failed trials counted at the limit for time used. Late completion is the percentage of trials still running at four minutes that succeed by six minutes.

### G Online finetuning protocol and task-level results

This appendix gives the details of the online finetuning in Section 6 and shows the results on each task. Table 5 lists the settings, and Appendix J describes online finetuning on the real robot.

In simulation, each round of filtered BC (Section 2) admits one successful trajectory ($n_s=1$) and then performs ten gradient updates. We run fifty rounds, so each run admits fifty successful trajectories and performs 500 gradient updates.

**Training batches and replay.** Each gradient update uses 256 training examples: 128 from offline demonstrations and 128 from admitted online trajectories. In the first round, all 128 online examples come from the newly admitted trajectory. In later rounds, half of the online examples come from the newly admitted trajectory and half from the buffer of earlier online successes. Earlier trajectories are sampled uniformly with replacement, so each of the $m$ trajectories in this buffer is selected with probability $1/m$.

**Optimization.** Table 5 lists the learning rate, the averaging decay, and the criterion for the timesteps sampled from online trajectories.

**Per-task results.** Figure 13 shows the success rate of online finetuning on each OOD task as a function of the number of rollouts, for policies midtrained on standard demonstrations and on $\beta$-<span class="smallcaps">Data</span>. Figure 14 shows the same curves for the ID tasks.

![](images/404561c22bc6b46d350960e663b9a9991bb13bee81596f1b9e674f362e0ce448.webp)

Figure 13: **Online finetuning on individual OOD tasks.** Rows show Short, Medium, and Long tasks. Each panel shows one task. The horizontal axis of each panel ends at the larger of the final rollout counts of the two methods, and the tasks in each row are sorted by this count, from fewest to most rollouts. The horizontal axes are linear from 0 to 10 rollouts and logarithmic above 10. Shading shows pointwise 95% bootstrap intervals for success. Standard is blue and dashed, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> is orange and solid.

![](images/682bb038ed33c193ea1e6b3c9f283c84ed38b2799e82a1f02b3144b95d7cf8f5.webp)

Figure 14: **Online finetuning on individual ID tasks.** Rows show Medium and Long tasks. Each panel shows one task, using the ordering, axis scales, and pointwise 95% bootstrap intervals of Figure 13. Standard is blue and dashed, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> is orange and solid.

### H Connected behavioral coverage (CBC) measurement

This appendix describes how we compute the edge counts reported in Section 4 and plotted in Figure 4. Table 8 lists the annotated demonstrations and the resulting counts for each domain.

**Counting directed edges.** Each edge comes from one annotated trajectory segment and goes from its starting abstract state to its ending abstract state. For both datasets of a domain, we use the representation $\phi(s,o_i)$ from Section 4, which maps the tracked object and its location to an abstract state. An abstract state does not include the pose of the object, the rest of the scene, or the task goal. As a result, two segments that start and end in the same abstract states count as one edge, even when their low-level action sequences differ.

**Annotated demonstrations.** We annotate the standard demonstrations and the $\beta$-<span class="smallcaps">Data</span> demonstrations for simulated packing, real-world packing and LEGO disassembly, and count the distinct directed edges (Eq. 1) in each dataset. $\beta$-<span class="smallcaps">Data</span> contains more distinct directed edges than the standard demonstrations. For each dataset, Table 8 lists the number of hours, the number of demonstrations, and the number of distinct starting and ending states when all of its demonstrations are used. A starting state is the abstract state at the beginning of an annotated segment, and an ending state is the abstract state at its end. The same abstract state can appear both as a starting state and as an ending state.

**Matched data budgets.** To select the demonstrations under the matched budget, we shuffle the demonstrations of a dataset and keep adding whole demonstrations in that order for as long as they fit within the budget. We repeat this selection for 1,000 random orders and report the median edge count.

|  |  |  |  |  |  |  |
|:---|:---|---:|---:|---:|---:|---:|
| Domain | Data | Hours |  |  |  |  |
| strations |  |  |  |  |  |  |
| (matched |  |  |  |  |  |  |
| budget) |  |  |  |  |  |  |
| states |  |  |  |  |  |  |
| states |  |  |  |  |  |  |
| Simulated packing | Standard | 6.1 | 288 | 54 | 27 | 35 |
|  | $\beta$-<span class="smallcaps">Data</span> | 5.9 | 200 | 85 | 36 | 37 |
| Real-world packing | Standard | 4.4 | 312 | 72 | 36 | 68 |
|  | $\beta$-<span class="smallcaps">Data</span> | 4.9 | 156 | 125 | 65 | 76 |
| LEGO disassembly | Standard | 4.0 | 103 | 15 | 9 | 13 |
|  | $\beta$-<span class="smallcaps">Data</span> | 4.0 | 54 | 19 | 13 | 13 |

Table 8: **Annotated demonstrations used to measure CBC.** Standard denotes standard demonstrations. Hours, demonstrations, starting states and ending states are computed using all demonstrations of a dataset. Edges (matched budget) is the median number of distinct directed edges (Eq. 1) over 1,000 random selections at the matched data budget of the domain.

**CBC with pretrained visual features.** The bottom-right panel of Figure 4 measures CBC in simulated packing with abstract states computed from pretrained visual features. For each annotated segment, we take the pretrained $\pi_{0.5}$ vision features of the top-camera image at both endpoints, averaged over image tokens. When the adversary changes the scene during a segment, the start is the first observation after the last change, so the transition begins from the scene the operator faces. We cluster the endpoint features of both datasets with $k$-means, and a segment contributes a directed edge when it starts and ends in different clusters. We compare the datasets at the same recorded hours, drawing standard demonstrations to match the hours of $\beta$-<span class="smallcaps">Data</span>, and report the interquartile mean over clustering seeds and draws with bootstrap intervals. $\beta$-<span class="smallcaps">Data</span> also contains more distinct transitions when both datasets contribute the same number of segments, though the difference is smaller.

### I Simulated packing data collection and policy rollouts

This appendix gives simulated packing examples for the data collection protocol in Section 4 and for the zero-shot results in Section 5. Figure 15 shows how the operator continues the task when perturbations change the scene during data collection. Figure 16 compares a policy trained on standard demonstrations with a policy trained on $\beta$-<span class="smallcaps">Data</span>, starting from the same initial state. Figure 17 compares these two policies and PostBC from the state of Figure 6.

![](images/db70e7b89a2827b827288a8375b0328414d17217e91e949396dd45ba9ab9b925.webp)

Figure 15: **Data collection in simulated packing.** Simulated perturbations (such as adding objects to the task or moving packed objects back onto the table) are applied and the human operator continues packing. The operator packs the cracker box again and lifts the cup, and then completes the goal. Dashed boxes show the relevant objects. Curved arrows show the direction of movement.

![](images/ba3fec9259272a70d3a97fd8ec84e7c8df9296a07cb7203f9b820f92ffab30d1.webp)

Figure 16: <span>**Simulated packing rollouts of two policies from the same initial state.** The two rows are selected paired rollouts from a separate comparison, in which the policy must pack four objects. Top row: the policy trained on standard demonstrations packs three objects and is then instructed to pack the tuna can. It closes its gripper 23 times near the tuna can and never lifts it, and the tuna can is still on the table when the rollout ends. Bottom row: the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> grasps the tuna can with its left gripper, lifts it, hands it to its right gripper, and packs it into the large tray. It completes the four-object task in 34.4 s. The text below each frame gives the execution time and the number of packed objects.</span>

![](images/6294fa704b9cea40027045063ca6df5fd33f4f9155789c2d9a791f0c01a13dc2.webp)

Figure 17: <span>**From the same initial state, only the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> packs the sugar box in these rollouts.** The three policies start from the state of Figure 6 and are instructed to pack the sugar box into the medium tray. Yellow outlines mark the sugar box. Frames with a time range overlay several frames from that range. The policy trained on standard demonstrations (top) places the sugar box, but the box leaves the tray, and the policy does not return to it. PostBC (middle) lifts the sugar box and sets it on the tray rim, and its gripper stays at the box until the rollout ends. The policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (bottom) carries the sugar box into the tray and then packs the remaining objects.</span>

### J Real-world packing data collection and policy rollouts

**Adversarial data collection.** Figure 18 shows a sample teleoperated episode collected with the adversarial data collection protocol from Section 4.

![](images/6ea9f2e037599cf77a8cce5bb46db4abb54894a8e4622909528851c799c9e91e.webp)

Figure 18: **Perturbation and recovery during real-world data collection.** In one teleoperated episode, the adversary removes packed objects and adds the toy and spatula to the goal. The operator recovers and completes the updated packing task. Numbered circles show selected moments in chronological order.

**Zero-shot rollouts.** Figure 19 compares zero-shot rollouts of the policies trained on standard demonstrations and on $\beta$-<span class="smallcaps">Data</span>. The policy trained on $\beta$-<span class="smallcaps">Data</span> recovers after the chip bag drops and completes the task. As Figure 1 does for LEGO disassembly, Figure 20 presents the connected behavioral coverage induced by training on $\beta$-<span class="smallcaps">Data</span> in real-world packing.

![](images/99d70a9cd5f63f34b559a70157c963fdb18bc1ab08dab97e63caa54e0a597418.webp)

Figure 19: **Zero-shot rollouts on real-world xArm packing.** The policy trained on standard demonstrations (top) makes repeated grasp attempts on the chip bag while it is instructed to pack the yak, and the yak is not packed at the end. The policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> (bottom) packs the yak on its first attempt, recovers after the chip bag drops, and completes the task. Dashed boxes identify relevant objects, and arrows indicate schematic movement directions.

![](images/4789062dee64c1802cfa729efd3300da14c2334dc54805e6c2bc65676039e42b.webp)

Figure 20: <span>**Under one instruction, the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> packs a jar through three different sequences of grasps in real-world packing.** The pin marks the jar in every frame. In the top and middle rollouts, the jar starts upright on the table and the left gripper grasps it. In the top rollout, the jar ends up back on the table, and the right gripper grasps its lid and packs it. In the middle rollout, the jar falls on its side, and the right gripper grasps it across its body and places it upright in the box. In the bottom rollout, the jar starts on its side. The policy holds the jar with both grippers and, after further attempts, grasps it across its body with the right gripper and packs it.</span>

**Before and after online finetuning.** Figure 21 compares sample rollouts of the policy trained on $\beta$-<span class="smallcaps">Data</span> at the midtraining checkpoint and after online finetuning. Table 2 reports the success rates of these two checkpoints.

![](images/2615000f108433bb70548d64501b661095129f0dd462fc395f794a76a1aca8d2.webp)

Figure 21: **Real-world xArm packing before and after online finetuning.** Both rows show the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span>. The zero-shot policy (top) fails to grasp the mustard and packs the chip bag while it is instructed to pack the mustard. After online finetuning, the policy (bottom) packs the mustard and continues until all items are packed.

In real-world packing, starting from the midtraining checkpoint of each policy, each run collects twenty admitted successful trajectories and performs ten gradient updates after each admitted success, for 200 updates in total. Each batch has 256 examples: 128 come from offline demonstrations and 128 from admitted online trajectories. The learning rate increases to $3\times10^{-5}$ over ten warmup updates and remains constant thereafter.

### K LEGO data collection and policy rollouts

Figure 22 shows how the operator responds when the adversary rejoins or relocates bricks during collection. Figure 23 illustrates the policies’ different grasping and disassembly behavior in selected evaluation episodes.

![](images/bd473538805f79f52fddfcb4b618e2bc0a06cd4c76147e23faabf2ddfa0e02e0.webp)

Figure 22: **Data collection in LEGO disassembly and sorting.** The two rows show two separate sequences. Top row: the adversary joins two bricks, and the operator separates them with both arms. Bottom row: the adversary moves a placed brick into another tray, and the operator takes it back. Dashed boxes show the relevant bricks. Arrows show the direction of movement.

![](images/ef66af8c4344a50395fd6909e489ecc0139e5603dde2efbe9909b056d1b2bd8e.webp)

Figure 23: **LEGO disassembly and sorting rollouts.** Top row: the policy trained on standard demonstrations regrasps the structure many times but does not separate its bricks. Bottom row: the policy trained on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>β</mi><annotation encoding="application/x-tex">\beta</annotation></semantics></math>-<span class="smallcaps">Data</span> separates the bricks and places the final brick to complete sorting. Dashed boxes show the relevant bricks.

### L Frontier models as robot policies

Our tasks require low-level behaviors that are difficult to specify in language (Section 1). If language-level reasoning were sufficient, a frontier model that plans well should also be able to carry out these tasks. We test this directly: we run GPT-6.2 Astra as the robot policy on real-world LEGO disassembly and sorting, with no task-specific training, and report the result in Section 5. This appendix gives the details.

**Setup.** We use GPT-6.2 Astra as the policy for the YAM arms. At each step, the model receives the overhead camera image and both wrist camera images, the measured end-effector pose and gripper opening of each arm, its recent actions, and the current subtask instruction. As in-context demonstrations, the prompt also includes overhead camera keyframes from teleoperated demonstrations of the same subtask, which show the model how a human operator holds the structure and removes each brick. The model outputs either a single-arm action, specified by a change in end-effector position and orientation relative to the measured pose and a gripper command, or a subtask completion signal. The other arm maintains its pose and grip, so one arm can hold the structure while the other pulls a brick. We ask for a change rather than an absolute target because the model estimates relative motion from images more reliably than an exact position and orientation. A controller adds the change to the measured pose, solves inverse kinematics, and moves the end effector within speed limits. It rejects moves that leave the workspace, have no inverse kinematics solution, or would cause the arms to collide, and reports the reason to the model at the next step. The model has no tools or code execution. A high-level planner provides the current subtask instruction.

**Results.** Across nine runs, the model successfully completes the task once, taking 88 minutes, of which 81 minutes are spent waiting for model outputs, averaging 31 seconds per step (Figure 24). The model follows a consistent strategy: it holds the structure with one arm, pulls a brick with the other, checks the wrist camera image, and retries after failed attempts. It also adapts to the scene. When the controller rejects a motion that would bring the grippers too close, the model moves one arm out of the way and retries. After grasping the red and green bricks with separate grippers, it identifies the blue brick between them as the next to remove. Once a brick is free, it places the brick in its tray. However, two failures recur during execution (Figure 25). First, the gripper closes beside or short of the brick, and the grasp fails again and again. Second, when holding a brick in each gripper, the model rocks, twists, or pulls at an angle rather than pulling the bricks apart. These motions tilt or shift the joined bricks or cause a grasp to slip, and the bricks stay joined after multiple attempts (Figure 25(b)).

**Discussion.** These runs show the gap that motivates $\beta$-<span class="smallcaps">Data</span>: the model specifies what should happen next, but fails at simple low-level behaviors that realize it, such as aligning the gripper with a brick before closing it or pulling bricks apart. A correct plan can be realized through many different grasps, orientations, and contacts (Figure 1), so a policy needs CBC at the low level. The runs thus support the validity of our tasks as tests of low-level behavior. We view the result as complementary to our study rather than in tension with it. $\beta$-<span class="smallcaps">Data</span> concerns the data from which a policy learns low-level behavior, and a frontier model that acts through low-level actions would face the same question of which behaviors its training data covers.

![](images/761c3cb64ac3c23b73be6a6b0a84d80734f2c70f701274a1019923cdb9d38593.webp)

Figure 24: **GPT-6.2 Astra takes apart and sorts a single assembly in about 88 minutes.** Each frame shows the elapsed time of model control and the model step. The model separates and places one brick at a time.

![](images/a070b2fa83b6aefb7123d2f328154fd0df1b935b9c888755df4b3969a7718791.webp)

Figure 25: **GPT-6.2 Astra follows a correct plan but fails at the low-level execution.** Left wrist camera view. Each frame shows the model step and elapsed time. (a) The left gripper fails to grasp the blue brick on two attempts despite reopening and repositioning. (b) Both grippers grasp a brick, but fail to pull the bricks apart even after multiple attempts.

[^1]: To emphasize the need for low-level behaviors on our tasks, we evaluate GPT-6.2 Astra directly as the robot policy and find that it struggles to complete our LEGO disassembly task even when given far more time (Section 5 and Appendix L). We often observe correct high-level planning from this reasoning model but not the correct low-level behavior.

[^2]: For analogy, note that large language models (LLMs) that “think” for longer and explore better also generalize to harder problems, i.e., exploration enables extrapolation \[37\].

[^3]: <https://github.com/rail-berkeley/oculus_reader>
