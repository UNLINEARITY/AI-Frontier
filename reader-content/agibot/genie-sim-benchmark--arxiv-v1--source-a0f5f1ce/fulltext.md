---
id: agibot:genie-sim-benchmark--arxiv-v1--source-a0f5f1ce
title: Genie Sim Benchmark: Real-to-Sim Fidelity and Evaluation
source_url: https://arxiv.org/abs/2611.15020v1
source_sha256: a0f5f1ce7e718db4228bf5f3c65d75ab3a8cac332ac1b830cdf60a586d9445b2
arxiv_id: 2611.15020
arxiv_version: v1
arxiv_eprint_sha256: eecb929744a12807d2d830f84a77a82a038ed5c2e69aebb015171781e06ebd7d
arxiv_main_tex: root.tex
---
# Genie Sim Benchmark: Real-to-Sim Fidelity and Evaluation

Di Yang$^{*}$Da Huang$^{*}$Yang Lv$^{*}$Fan YangYi LuZheyuan Xing\
Linting GuoJia’en ShenWenjun SunMaoqing Yao$^{\dagger}$Qian Wang$^{\dagger}$\
First authors$\dagger$ Corresponding authors

# Real–Sim Consistency Across Benchmark Tasks

Genie Sim Benchmark connects simulation evaluation with real-robot performance through paired manipulation tasks. Across 22 robot–task pairs spanning 16 task names, the evaluated Scores show strong real–simulation correspondence (Pearson r = 0.9686), with signed simulation–real differences from $-$0.110 to +0.080. Together with robot- and object-level physical validation, these results establish an evidence-led basis for assessing simulation fidelity at both the task and interaction levels.

The report begins with this task-level correspondence, then develops the Real2Sim pipeline and system-identification methods that support it. Section [sec:2] details the evaluation protocol and task coverage; Sections 3–4 examine execution and contact consistency. Complete Scores, identification comparisons and test quantities are retained in Tables B1–B2.

| **Task family** | **Tasks** | **G1 Omnipicker** | **G2 Swiftpicker** | **G2 Wuji** | **Arx X5** |
|:---|:---|:---|:---|:---|:---|
| Selection & reasoning |  |  |  |  |  |
| Placement & sorting |  |  |  |  |  |
| Bimanual handover |  |  |  |  |  |
| Stacking |  |  |  |  |  |
| Textile manipulation |  |  |  |  |  |

# 1 Introduction

A simulation benchmark is useful only when its task outcomes remain informative about real robots.

Matching joint and gripper behavior addresses only one part of the reality gap. Object geometry, contact response, rotational resistance and initial state can determine whether a grasp, handover or placement succeeds. We organize the report around Genie Sim Benchmark: which task families are covered, which execution and interaction errors can change their outcomes, and whether frozen real–simulation evaluations preserve task scores and failure stages. Section [sec:2] presents benchmark coverage, the paired-evaluation protocol, reported scores and failure boundaries. Sections 3 and 4 then explain the Real2Sim pipeline and the robot/object identification methods supporting this evaluation.

We examine 22 final Score pairs and 14 G2/Arx before/after system-identification comparisons. Robot-identification replay and five G2 object recordings provide complementary evidence on execution and contact response. The evaluation compares real and simulated task Scores and physical responses, and examines how these discrepancies change after system identification \[1, 4, 5\].

# 2 Genie Sim Benchmark: Protocol, Coverage and Real–Sim Evaluation

## 2.1 Genie Sim Benchmark: platform and capability dimensions

Genie Sim Benchmark is an embodied-model evaluation platform built around a systematic, multidimensional assessment framework \[27\]. It uses high-fidelity simulation evaluation closely aligned with real-robot performance to help developers identify model strengths and weaknesses and guide continuous improvement. The platform reports 78 simulation tasks across four capability dimensions. Per-dimension results, completed substeps and failure-stage diagnostics help developers localize limitations and prioritize model and training-data improvements.

#### Platform capability dimensions

**Instruction Following.** Colour, quantity, shape, size, category, logic and common-sense instructions test whether a model selects the intended target and executes the requested action.

**Spatial Reasoning.** Absolute position, relative relations, size and ordinal ordering, stacking and spatial alignment test the interpretation of object arrangements.

**Robustness.** Changes in background, lighting, material, robot initial state, camera pose, image quality and instruction wording probe performance under perturbations.

**General Manipulation.** Door opening, pouring, scooping, stocking, sorting, table clearing and bimanual coordination test the composition of atomic skills in multi-step tasks.

The platform description organizes its 78 tasks into these four capability dimensions and records completed substeps and failure stages. It describes diverse samples, domain randomization, separate training and test sets, and in-distribution and out-of-distribution tests as evaluation design mechanisms.

## 2.2 Real2Sim task selection and embodiment coverage

To examine real–simulation consistency across robot embodiments and end effectors, the evaluation covers G1 Omnipicker, G2 Swiftpicker, G2 Wuji and Arx X5.

The newly added G2 and Arx tasks cover rigid-object manipulation and deformable textile manipulation. Figure 2 presents representative real–simulation scene pairs for all four configurations, illustrating the robot embodiments, object arrangements and interaction contexts used in the experiments.

![](images/a79287b5e0cebf020b4d163642575e0d1e43a66333a16d489b5381fa7bcf6915.webp)

Figure 2: Representative scenes from the Real2Sim experiments summarized in <span>Table 1</span>: sixteen scene pairs across G1 Omnipicker, G2 Swiftpicker, G2 Wuji and Arx X5 configurations. Rows 1 and 3 are real scenes; rows 2 and 4 are their simulation counterparts. Corresponding columns preserve the paired object arrangements and interaction context.

The evaluation spans five task families. **Selection & reasoning** tests instruction-conditioned target selection and grasp execution. **Placement & sorting** tests object transport and release into containers, drawers or onto supports. **Bimanual handover** examines coordinated transfer between hands, while **Stacking** examines alignment and stable placement. **Textile manipulation** extends the evaluation to towels and clothing, whose deformation changes the object configuration during manipulation. Together, these tasks assess real–simulation correspondence across target selection, rigid-object contact and deformable-object interaction.

Table 1 summarizes the complete task coverage; Figure 2 illustrates representative scenes from this evaluation. Per-task Scores and test quantities are provided in Table B1, and the matched identification comparisons are reported in Table B2.

## 2.3 Scene and evaluation specification

Paired layouts and scoring. Simulation evaluation uses a fixed Genie Sim experimental branch. Each simulation layout corresponds to a real-robot test layout instance by instance. Evaluation criteria, scene layouts, test conditions and test settings are aligned between the two environments. Test personnel participate throughout real-robot testing, assign the scores manually and adjudicate failures and timeouts. Simulation scores are assigned automatically using the aligned evaluation criteria.

Identification comparison. G2 Swiftpicker, G2 Wuji and Arx X5 have simulation Scores reported before and after system identification. G1 Omnipicker data are taken from the experiments reported in Genie Sim 3.0 \[28\]; we did not perform system identification specifically for G1 in this study. All newly added experiments underwent system identification. The 22 final pairs use the G1 reference Scores and the post-identification Scores of the other configurations; the 14 before/after comparisons revisit existing robot–task pairs (Tables B1–B2). Section [sec:4] details representative robot and object studies; the X5 study retains its simplified-model scope.

The evaluator distinguishes stage-averaged Score from its separate E2E field. Task families and instruction modes can use different scored stages. We retain the final results table’s Score label and report $\Delta$ = Sim $-$ Real.

Within a fixed layout of S scored stages and N recorded episodes, $\mathrm{Score}=\frac{1}{NS}\sum_i\sum_s c_{is}$ before implementation rounding. The evaluator rounds instruction-level stage means, weights them by recorded episode counts and rounds the result to four decimals. Full-instruction selection scores Follow and PickUpOnGripper; subtask mode can use a different layout. A separate E2E field is one when the last recorded scored entry is one. Score, E2E and binary task success are distinct; the formula does not pool heterogeneous layouts.

## 2.4 Experimental coverage and settings

The current results contain 22 robot–task pairs across G1 Omnipicker (8), G2 Swiftpicker (6), G2 Wuji (1) and Arx X5 (7). The other 14 pairs have before/after simulation Scores; these are repeated conditions of existing tasks, not additional task coverage.

Real and simulation evaluations use the same number of trials. Experimental settings are summarized in Table B1.

Model training and inference. The newly added experiments use the $\pi_{0.5}$ \[29\] baseline with supervised fine-tuning (SFT) on real-robot data collected for the corresponding task. The resulting task-specific models are evaluated by inference in both the real and simulated environments. The paired study tests whether a real-data-trained model exhibits corresponding task performance in simulation and on the physical robot.

## 2.5 Paired Scores and identification comparison

Absolute Score agreement. Across the 22 final pairs in Table B1, MAE = 0.0405, RMSE = 0.0520 and mean signed gap = -0.0068. With $\Delta$<sub>i</sub> = Sim<sub>i</sub> $-$ Real<sub>i</sub>, these are mean(\|$\Delta$<sub>i</sub>\|), $\surd$mean($\Delta$<sub>i</sub><sup>2</sup>) and mean($\Delta$<sub>i</sub>), respectively. All 22 pairs have equal weight (Table B1). These describe task-specific Score differences, not success-rate differences or uncertainty intervals.

Paired identification results. Across the 14 G2/Arx comparisons, task-level MAE decreases from 0.0554 to 0.0443 (20.0%), and RMSE decreases from 0.0653 to 0.0551 (15.6%). The mean signed gap shifts from -0.0004 to -0.0086. G2 Swiftpicker MAE decreases from 0.0583 to 0.0392; G2 Wuji decreases from 0.0750 to 0.0500. Arx MAE decreases from 0.0500 to 0.0479, while RMSE remains approximately 0.0601. These equal-weight task comparisons use the same Real reference (Table B2).

Arx X5 shows mixed effects of system identification: some task gaps decrease, others remain unchanged, and size recognition worsens. Table B2 provides the full task-level comparisons.

Before/after comparison. Among the 14 G2/Arx pairs, eight have smaller absolute Sim–Real gaps after identification or calibration, one has a larger gap, and five are unchanged. G2 Swiftpicker has four improvements and two unchanged pairs; G2 Wuji improves; Arx X5 has three improvements, one deterioration and three unchanged pairs. Table B2 retains all conditions, including the worsened Arx size result.

Conclusion for the completed Real2Sim experiments. The evaluated G2 and Arx tasks already show strong real–simulation correspondence before identification. Across these 14 pairs, correspondence improves overall after identification: Pearson r increases from 0.9518 to 0.9669, while MAE and RMSE decrease by 20.0% and 15.6%, respectively (Table B2). Across all 22 final robot–task pairs, Pearson r = 0.9686 (Table B1).

Across the 22 final robot–task pairs, real and simulated Scores show strong consistency: Pearson r = 0.9686, MAE = 0.0405 and RMSE = 0.0520 (Table B1). This agreement supports using simulation as a reference for real-robot performance across the evaluated embodiments, end effectors and task families.

# 3 Genie Sim & Real2Sim Pipeline

Real2Sim connects benchmark task construction with physical-response validation: define paired tasks, instantiate robot and interacting assets, reproduce recorded commands, identify robot and object response, and evaluate simulation against real observations and task Scores. This report presents complementary evidence from G2 crsB system identification, five signature-asset object studies and 22 paired robot–task evaluations.

## 3.1 Real2Sim construction and execution

The object-replay study uses the full G2 model, initializing robot and mimic joints from real feedback and applying 22 joint-position targets and two gripper-position targets. Commands originate from HAL and end-effector command messages; the H5 action channel is not substituted. Recorded targets are held at approximately 100 Hz while physics advances in 1 ms substeps. Objects remain free rigid bodies throughout integration: there is no grasp attachment, frame-wise object-pose overwrite or inverse-kinematics rewrite.

| **Stack** | **Version / path** | **Model route** | **Interpretation** |
|:---|:---|:---|:---|
| MuJoCo | .0 CPU | Frozen native G2 + task model | Source fit; soft contact settings |
| Newton / MJWarp | MuJoCo-Warp 3.10.0 CUDA; Newton 1.4.0 | Frozen MJB via SolverMuJoCo | Same contact family; GPU repeat variation |
| PhysX | Isaac Sim 6.0.0 RC $\cdot$ CPU TGS | USD built from frozen numeric arrays | Original hard-contact transfer; updated native contact/damping adaptations (Appendix [sec:D]) |

![](images/b642504051cab0bac25cec127c0271659b9403fdb89eccf2ee3cf04d514b2a1c.webp)

Figure 3: Implemented Real2Sim workflow and corresponding evidence. Robot identification, object replay and paired task evaluation provide complementary measurements; arrows organize the process rather than denote a single end-to-end experiment.

Figure 4: Three complementary evidence layers: robot execution, object interaction and task outcomes. Each layer has its own metrics and experimental units. Author-created schematic; quantitative results appear in Sections 2 and 4.

Newton in this study uses SolverMuJoCo / MuJoCo-Warp to load the frozen MJB. MuJoCo and MJWarp share contact semantics; PhysX provides a distinct contact implementation. Table 2 identifies the three execution stacks used for the object comparisons.

## 3.2 Fixed-parameter replay and evidence alignment

The object study fixes robot execution settings while comparing candidate object parameters and execution stacks. Command response, object behavior, stage events and task Score are measured separately. Five signature-asset recordings examine representative interaction families; 22 benchmark pairs evaluate task outcomes. The excitation-family robot diagnostics compare joint-side sensor torque with sensor-observer predictions. The independent teleoperation replay instead compares simulated motor-side joint torque with current-derived joint torque. External position targets pass through simulated motion-controller (MC) command shaping and the calibrated position servo, with mechanical parameters and servo gains fixed. Each study retains its own experimental units and denominator. The object replay retains its own G2 simulation priors and Swiftpicker settings; Table D1 records the object-replay and excitation-family robot-diagnostic configurations.

## 3.3 What is measured?

We distinguish *real-observation alignment*, *cross-engine trajectory agreement*, and *physical task completion*. The observation error is RMSE = $\surd$\[mean($\Vert$p<sub>sim</sub> $-$ p<sub>obs</sub>$\Vert$<sup>2</sup>)\], measured in mm for 3D points or px for image points. It is evaluated at the valid observation timestamps. Neither the feature points nor their visibility are common across tasks, so their errors are not pooled into a single accuracy score.

RGB-D centres are model-assisted observations rather than motion-capture ground truth. Native simulated contact forces use different readback semantics, and no real contact-force reference is supplied. The “held-out” time windows are later segments of the same recording; whole-trajectory feasibility gates and development inspection mean they are not blind independent tests.

# 4 System Identification

Benchmark fidelity depends on two separately testable responses: robot command execution and object interaction under a fixed robot and scene configuration. The independent G2 crsB teleoperation replay applies external position targets through simulated MC command shaping and a calibrated position servo, evaluating position and current-derived joint torque with fixed dynamics and gains. The excitation-family sensor diagnostics and G2–Swiftpicker object replays retain their own frozen configurations (Appendices C and D). These studies provide complementary execution- and interaction-level evidence under their respective configurations.

## 4.1 Robot Dual-Arm System Identification: G2 crsB

The G2 crsB study identifies both seven-joint arms using friction, sine and Fourier experiments. Sections 4.1.1–4.1.3 describe the model, staged estimation and recorded-data reconstruction; Section [sec:4.1.4] tests an unused teleoperation recording. These robot-level evaluations do not establish an asset-linked benchmark benefit.

The earlier Simulation Closed-Loop Validation in Figure 5 comprises one 60 s coupled Fourier run, seven 30 s single-joint friction runs and seven 30 s single-joint sine runs, all for the left arm. The 15 runs yield 21 joint–excitation cells (J1–J7 $\times$ Fourier/friction/sine), with only the designated driven joint scored in each single-joint run. Position RMSE spans 0.035$^{\circ}$–1.002$^{\circ}$ (median 0.293$^{\circ}$), and all runs complete without numerical warnings.

![](images/700d0ebdefe78c7e30c3d2d52daf6a7adf06ca32118f56f36d0ae452d47a07b8.webp)

Figure 5: Long-horizon closed-loop consistency with frozen parameters. Top: seven-joint RMSE across three excitation families, with separate position/torque scales. Bottom: absolute-error CDFs, equally weighted by family per joint; logarithmic error axes include the full observed upper tail. Full native rows score each cell; time samples are correlated. Torque is uncentred, and the J2 mismatch remains visible. Separate joint-side sensor diagnostics appear in <span>Appendix [[sec:C.4]](#sec:C.4)</span>.

Position tracking and torque agreement are separate evidence. Common torque residuals and reversal/cross-frequency failures remain in Appendix [sec:C]. These are same-recording diagnostics under stated control/posture assumptions, not independent benchmark task validation.

### 4.1.1 Dynamics model and identifiable parameter groups

We identify the seven active joints of each arm under a fixed-base model. Joint position, velocity and acceleration are $\boldsymbol{q}$, $\boldsymbol{\dot{q}}$ and $\boldsymbol{\ddot{q}}$ $\in$ $\mathbb R$<sup>7</sup>, in rad, rad/s and rad/s<sup>2</sup>. The observation $\boldsymbol{\tau _{I}}$ $\in$ $\mathbb R$<sup>7</sup> is motor current converted to joint-side torque; joint-side and end-effector force sensors do not enter the fit.

$$\begin{equation}
\boldsymbol{\tau}_{I,k}=\mathbf Y_k\boldsymbol\pi+\operatorname{diag}(\ddot{\mathbf q}_k)\mathbf J_a+\boldsymbol\tau_f(\dot{\mathbf q}_k)+\mathbf b_\tau+\boldsymbol\epsilon_k
\end{equation}$$ Here j indexes joints J1–J7 and k indexes time samples. The jth torque component is $\tau _{I,j,k}$ = $p_{j}$ $K_{t,j}$ $n_{j}$ $i_{j,k}$, where $i_{j,k}$ is current in A, $K_{t,j}$ the fixed motor torque constant in N$\cdot$m/A, $n_{j}$ the reduction ratio, and $p_{j}$ $\in$ {$-$1,1} the joint-coordinate sign. $\boldsymbol{Y_{k}}$ = $\boldsymbol{Y}$($\boldsymbol{q_{k}}$,$\boldsymbol{\dot{q}_{k}}$,$\boldsymbol{\ddot{q}_{k}}$) $\in$ $\mathbb R$<sup>7$\times$70</sup> is the Pinocchio rigid-body torque regressor, $\boldsymbol{\pi }$ $\in$ $\mathbb R$<sup>7</sup>${}^0$ the link inertial parameter vector, and diag forms a diagonal matrix. $\boldsymbol{J_{a}}$ $\in$ $\mathbb R$<sup>7</sup> is armature in kg$\cdot$m<sup>2</sup>, $\boldsymbol{b_{\tau }}$ $\in$ $\mathbb R$<sup>7</sup> a constant current-to-torque offset in N$\cdot$m, and $\boldsymbol{\epsilon _{k}}$ $\in$ $\mathbb R$<sup>7</sup> the torque residual. The friction vector has components $\tau _{f,j,k}$ = $f_{c,j}$ tanh($\dot{q}_{j,k}$/C$_0$) + $f_{v,j}$ $\dot{q}_{j,k}$; $f_{c,j}$ and $f_{v,j}$ are nonnegative Coulomb and viscous coefficients, in N$\cdot$m and N$\cdot$m$\cdot$s/rad. C$_0$ = 0.001 rad/s is the smoothing scale.

Armature denotes inertia reflected to the joint coordinate, including rotor and approximately acceleration-proportional transmission effects. It is installed directly in the simulator without another reduction-ratio-squared factor. The bias is a calibration/compensation term, separate from link inertia.

$$\begin{equation}
\begin{aligned}\boldsymbol\pi_i=[&m_i,h_{x,i},h_{y,i},h_{z,i},I_{xx,i},I_{xy,i},\\&I_{yy,i},I_{xz,i},I_{yz,i},I_{zz,i}]^T\end{aligned}
\end{equation}$$ Here i indexes the seven links, and $\boldsymbol{\pi _{i}}$ contains the ten standard inertial parameters of link i: mass m<sub>i</sub> (kg), three first moments $h_{x,i}$, $h_{y,i}$ and $h_{z,i}$ (kg$\cdot$m), and six independent entries of the symmetric inertia tensor $\boldsymbol{I_{O,i}}$ (kg$\cdot$m<sup>2</sup>). The first-moment vector is $\boldsymbol{h_{i}}$ = m<sub>i</sub>$\boldsymbol{c_{i}}$, where $\boldsymbol{c_{i}}$ is the centre of mass relative to the link-local origin; x, $\boldsymbol{y}$ and z denote the local coordinate axes. $\boldsymbol{I_{O,i}}$ is about that origin, expressed in the same axes, and the superscript T denotes transpose. The full $\boldsymbol{\pi }$ concatenates these seven link blocks. Thus the model has 70 inertial, seven armature, fourteen friction and seven bias unknowns: 98 scalars per arm.

These 98 coordinates are not all independently observable from joint torque. Rigid-body regressors contain structural dependencies, while limited excitation can further correlate inertia, armature and friction columns. A simultaneous fit therefore cannot generally recover a unique full physical parameter vector. We separate the experiments and regularize physically feasible estimates; this reduces coupling without claiming unique identification of every link property \[12–16\].

Both dynamic stages require each link’s pseudo-inertia matrix to be positive semidefinite, constrain mass to 50%–150% of its original URDF/CAD reference, and enforce nonnegative armature/friction; bias signs are unrestricted.

### 4.1.2 Staged excitation and constrained estimation

Each arm contributes 18 recordings: seven single-joint constant-speed friction sweeps, ten single-joint sine recordings, and one synchronous seven-joint Fourier recording. J1–J3 sine recordings each use two background postures (zero posture and J4 approximately $-\pi$/2); J4–J7 each use one zero-posture background. This gives 7 + (3$\times$2 + 4) + 1 = 18, rather than eighteen distinct trajectories per joint.

**Stage 1: friction.** Twenty speed levels span 0.0087–3.0 rad/s, with forward/reverse plateaus. Samples must be within 1% of the prescribed speed and satisfy \|$\ddot q$\| $\leq$ 0.15 rad/s<sup>2</sup>. Adjacent opposite-direction plateaus are matched over their common position interval and divided into ten bins, each retaining at least five samples per direction.

$$\begin{equation}
\begin{aligned}v_\ell&=[\operatorname{med}(\dot q_+)-\operatorname{med}(\dot q_-)]/2,\\z_\ell&=[\operatorname{med}(\tau_{I,+})-\operatorname{med}(\tau_{I,-})]/2,\\r_\ell&=f_{c,j}\tanh(v_\ell/C_0)+f_{v,j}v_\ell-z_\ell\end{aligned}
\end{equation}$$ Here med denotes the median; + and $-$ denote positive- and negative-direction samples in paired position bin $\ell$. $v_{\ell }$ is the paired speed, $z_{\ell }$ the paired torque difference, and $r_{\ell }$ the friction-fit residual. Position matching approximately cancels gravity, static load and constant bias. Nonnegative Huber iteratively reweighted least squares yields $\boldsymbol{f_{j}^{(1)}}$ = \[$f_{c,j}$,$f_{v,j}$\]${}^T$, where the superscript (1) denotes the first-stage output, with zero prior, ridge weight 10<sup>-</sup>${}^6$, and adaptive threshold $\delta _{f}$ = 2$\times$1.4826$\times$MAD(r). MAD is the median absolute deviation of residuals from their median; $\delta _{f}$ has torque units.

**Stage 2: armature.** Each target joint is excited at 0.5, 0.7, 1.0, 1.3 and 1.5 Hz for at least 10 s per frequency. Amplitude is limited by the safe position interval and 80% of joint velocity/acceleration limits. Transitions and waits are excluded; continuous segments are cropped by 0.5 s at each end. Different frequencies and background postures help separate acceleration-proportional armature from configuration-dependent link inertia.

$$\begin{equation}
\begin{aligned}\min\quad &\frac1{N_j}\sum_k\rho_1(e_{j,k})\\&+\lambda_\pi\|\mathbf D_\pi(\boldsymbol\pi-\boldsymbol\pi^{\mathrm{URDF}})\|_2^2\\&+\lambda_f\|\mathbf D_f(\mathbf f_j-\mathbf f_j^{(1)})\|_2^2\end{aligned}
\end{equation}$$ Here N<sub>j</sub> counts retained time samples for target joint j, and $e_{j,k}$ is predicted minus current-derived measured torque at sample k. Prediction follows the dynamics model above, with a separate constant nuisance offset $b_{j,s}^{seg}$ for each continuous segment s in place of the final $b_{\tau ,j}$. The first term averages the Huber loss $\rho_1$ over samples: for residual e and threshold $\delta$ = 1 N$\cdot$m, it equals e<sup>2</sup> when \|e\| $\leq$ $\delta$ and 2$\delta$\|e\| $-$ $\delta$<sup>2</sup> otherwise. The second and third terms penalize deviations from the original inertia prior $\boldsymbol{\pi }$<sup>URDF</sup> and first-stage friction estimate $\boldsymbol{f_{j}^{(1)}}$. The friction pair is $\boldsymbol{f_{j}}$ = \[$f_{c,j}$,$f_{v,j}$\]${}^T$; $\lambda _{\pi }$ = 1.0 and $\lambda _{f}$ = 0.1 are regularization weights, $\Vert\cdot\Vert_2$ is the Euclidean norm, and $\boldsymbol{D_{\pi }}$/$\boldsymbol{D_{f}}$ are diagonal inverse-prior-magnitude scaling matrices. Inertia scales are floored at 10<sup>-</sup>${}^3$ times their positive-scale median; friction scales at 10<sup>-</sup>${}^3$. Each solve estimates a temporary full $\boldsymbol{\pi }$, one $J_{a,j}$, $\boldsymbol{f_{j}}$ and the segment offsets; armature has no prior penalty.

After seven solves, only the ten inertial parameters of the target joint’s link are retained from each temporary $\boldsymbol{\pi }$. These blocks form $\boldsymbol{\pi }$<sup>(2)</sup>, while the seven armature and fourteen friction estimates form $\boldsymbol{J_{a}^{(2)}}$ and $\boldsymbol{f}$<sup>(2)</sup>. The superscript (2) denotes the second-stage output.

**Stage 3: coupled Fourier dynamics.** All seven joints execute a five-harmonic Fourier trajectory with a 20 s period for five cycles (approximately 100 s). Coefficients are optimized for the nonzero-singular-value conditioning of the normalized rigid-body regressor, subject to safe joint position and 90% velocity/acceleration limits. Cycle 1 is skipped, cycles 2–4 fit the model, and cycle 5 is reserved in the identification procedure. The full-recording diagnostic below deliberately scores the original recording, including its fitting intervals.

$$\begin{equation}
\begin{aligned}\min_{\boldsymbol\pi,\mathbf b_\tau}\quad &\frac1{N_\tau}\sum_r\rho_1(u_r)\\&+0.5\|\mathbf D_\pi(\boldsymbol\pi-\boldsymbol\pi^{(2)})\|_2^2\end{aligned}
\end{equation}$$ Here r indexes stacked sample–joint rows, N<sub>$\tau$</sub> is their training count, and $u_{r}$ is predicted minus current-derived measured torque for row r. Prediction follows the dynamics model above, with armature $\boldsymbol{J_{a}^{(2)}}$ and friction $\boldsymbol{f}$<sup>(2)</sup> fixed at their second-stage estimates; only $\boldsymbol{\pi }$ and $\boldsymbol{b_{\tau }}$ are optimized. The first term is the mean Huber loss with the same 1 N$\cdot$m threshold. The second term regularizes inertia toward $\boldsymbol{\pi }$<sup>(2)</sup> with weight 0.5. $\boldsymbol{D_{\pi }}$ now scales by $\boldsymbol{\pi }$<sup>(2)</sup>, with a floor of 10<sup>-</sup>${}^3$ times the positive-scale median and an absolute floor of 10<sup>-</sup>${}^8$. CLARABEL is preferred, with SCS as fallback; only optimal or optimal_inaccurate solver statuses are accepted.

Identification data are time-sorted, deduplicated, split at gaps longer than 0.10 s and linearly resampled. General dynamic processing uses 100 Hz with a 0.11 s, second-order Savitzky–Golay velocity/acceleration window; sine processing uses 200 Hz with a 0.035 s, third-order window. These method settings are separate from the archived scoring harness and display sampling described in Appendix [sec:C.1].

### 4.1.3 Identified parameters and Fourier reconstruction

Table 3 reports the final identified model on the original approximately 100 s Fourier recording only. Its current-derived torque RMS retains the model’s own constant offset; no new per-recording centring is fitted for this score. For an arm, RMS = $\surd$($\sum$<sub>r=1</sub><sup>N</sup>$e_{r}$<sup>2</sup>/N), where $e_{r}$ is predicted minus measured joint torque and N = 6,986 scored joint-time rows (998 time rows $\times$ seven joints). The supplied scoring rows are temporally correlated; they are neither independent trials nor plot vertices.

| **Arm** | **Torque RMS (N$\cdot$m)** | **Scored joint-time rows** |
|:--------|:---------------------------|:---------------------------|
| Left    |                            | ,986                       |
| Right   |                            | ,986                       |

Table 3: Final-model Fourier torque reconstruction, approximately 100 s. One recording per arm; all seven joints; own-offset RMS. Same-recording diagnostics, including fitting intervals.

Figure C3 shows the full left-arm torque reconstruction. Its plotted curves use the archived recording/joint centring, while its Own RMS annotations follow Table 3’s own-offset convention. Tables C1–C2 preserve the complete joint/family breakdown. The full-recording archive does not supply a matching approximately 100 s simulated-position score; position and torque response on an unused trajectory are evaluated together in Section [sec:4.1.4].

| **Arm** | **Joint** | **Armature J$_a$** | **Coulomb f_c** | **Viscous f_v** | **Bias b$\tau$** |
|:---|:---|:---|:---|:---|:---|
| Left | J1 |  |  |  |  |
| Left | J2 |  |  |  |  |
| Left | J3 |  |  |  |  |
| Left | J4 |  |  |  |  |
| Left | J5 |  |  |  |  |
| Left | J6 |  |  |  |  |
| Left | J7 |  |  |  |  |
| Right | J1 |  |  |  |  |
| Right | J2 |  |  |  |  |
| Right | J3 |  |  |  |  |
| Right | J4 |  |  |  |  |
| Right | J5 |  |  |  |  |
| Right | J6 |  |  |  |  |
| Right | J7 |  |  |  |  |

Both arms show armature groups near 1.5 kg$\cdot$m<sup>2</sup> for J1–J2, 0.57 kg$\cdot$m<sup>2</sup> for J3–J4 and 0.29 kg$\cdot$m<sup>2</sup> for J5–J7. This is a plausibility check, not an independent rotor measurement. Link inertias, armature, motor friction and current-to-torque bias remain distinct from the joint-side sensor observation terms examined in Appendix [sec:C.4]. Those diagnostics retain their original simulation PD configuration in Table D1 and their seven-joint results in Table C6.

**Reading the parameter groups.** These parameter groups describe complementary contributions to the simulated execution chain. The regressor represents configuration-dependent link dynamics, armature represents acceleration-proportional drive effects, and friction represents velocity-dependent resistance. Keeping them separate makes the estimated model directly usable for replay and control. Fourier reconstruction inspects their combined response during coupled motion, while the independent teleoperation recording evaluates identified mechanics within the calibrated command-to-motion chain.

### 4.1.4 Independent teleoperation validation

A separate 32.6503 s teleoperation recording was excluded from mechanical identification and servo-gain search. External position targets pass through simulated motion-controller (MC) command shaping before an equivalent joint PD servo drives the identified MuJoCo model. The servo uses both shaped position and velocity commands: $$\begin{aligned}\tau_{\mathrm{PD},j}&=K_{p,j}(q_j^c-q_j)\\&\quad+K_{d,j}(\dot q_j^c-\dot q_j).\end{aligned}$$ Here superscript c denotes the MC command and the unmarked variables are simulated states. The derivative term tracks commanded velocity; it is not zero-target damping. Mechanics and servo gains remain fixed for this recording. Appendix [sec:C.3] specifies the execution chain and gains; Table C3 retains both arms.

Across both arms, per-joint position RMSE spans 0.00614–0.03522 rad and current-derived torque RMSE spans 0.73545–4.00099 N$\cdot$m. Scores use 3,165 measured-time samples after excluding the first 1 s of warmup. Figure C4 shows the complete left-arm recording; Table C3 retains all fourteen arm/joint results. This single-recording test evaluates the combined execution chain rather than isolating the contribution of mechanical identification.

#### Supplementary result: simplified X5 identification

X5-related platform and simulation references include LeggedManip_Lab \[9\], DISCOVERSE \[10\], and SIM1 \[11\]; repository-level references do not establish which assets were reused. X5 lacks force control, so we use a simplified model for its Real2Sim parameter identification. This is a supplementary result; the detailed robot SysID study focuses on G2 crsB.

## 4.2 Object Identification and Cross-Engine Diagnostics

We deliberately select five signature assets from Genie Sim Benchmark to validate representative interaction families: a kettle and gum box for grasping and carrying, a sponge for effective compliant contact, and a shuttlecock and pen for handover and rotational resistance. This is a category-level validation of how our simulator performs object identification, rather than an exhaustive, identical experiment on every benchmark asset.

### 4.2.1 Representative assets and identification workflow

With the G2–Swiftpicker execution configuration fixed, we fit bounded effective object parameters against recorded real interactions. The original study freezes each MuJoCo candidate for transfer to MJWarp and PhysX; separate native PhysX adaptation is reported in Section [sec:4.2.2]. Kettle fitting adjusts geometry, COM, initial yaw and contact; other cases emphasize contact, with an additional pen-radius search. Object mass priors remain fixed.

Observation and fitting protocol. Each asset has one recorded real interaction. Observations are compared at valid timestamps. For the gum box and sponge, the reported objective combines training centre RMSE $e_{\mathrm{3D}}$ and holding-gripper RMSE ehold: $$\begin{equation}
J_{\mathrm{3D}}=\left(\frac{e_{\mathrm{3D}}}{0.01\,\mathrm m}\right)^2
+0.1\left(\frac{e_{\mathrm{hold}}}{0.03\,\mathrm{rad}}\right)^2.
\end{equation}$$ Handover fitting uses RGB error and dual-gripper feedback. Full-trajectory task gates and development inspection make the later segment a same-episode temporal check. Table D2 gives all six search rows, objectives, time windows and selection scope; Table D3 retains all 15 case–stack results.

| **Asset** | **Real observations** | **Search and adjusted quantities** |
|:---|:---|:---|
| Kettle | RGB-D lid observations | Geometry, COM, yaw, contact; 3 grid rounds |
| Gum box | RGB-D centre observations | Contact; 100 candidates |
| Sponge | RGB-D centre observations | Effective contact; 120 MuJoCo candidates |
| Shuttlecock | RGB points; 3 valid depths | Sliding/rotational contact; 81 candidates |
| Pen | RGB points and valid depths | contact + 42 radius candidates; rejected |

![](images/a4d979d1991e4dc601edfe83cbdf6a043d3784c288c698ed5f8cd195dcda62ac.webp)

Figure 6: Fifteen case–stack mean pairs, compacted for the main text. PhysX<sup><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>†</mi><annotation encoding="application/x-tex">\dagger</annotation></semantics></math></sup> uses the matched native configurations in <span>Table D3</span>; other rows retain source results. Hollow markers are baseline, filled markers are fitted / candidate models; red marks increased error. The source pen candidate remains unaccepted. Units and log axes differ between panels. Historical repeat ranges and failures remain in <span>Appendix [[sec:D]](#sec:D)</span>; no confidence intervals are inferred.

### 4.2.2 Replay results and native PhysX recovery

Section [sec:4.2.1] describes the original frozen-parameter transfer study. Recorded real joint and gripper position commands drive each replay. The later native PhysX comparisons use separate engine adaptations; the sponge additionally uses a declared native friction refit. Figure 7 distinguishes these two protocols.

**Original cross-engine results.** Kettle lid-centre RMSE decreases from **39.56 to 25.24 mm** in MuJoCo, 40.98 to 25.12 mm in MJWarp, and 38.66 to 26.23 mm in PhysX. The gum box improves slightly in MuJoCo (12.78 $\rightarrow$ 12.23 mm), while errors increase in MJWarp (13.37 $\rightarrow$ 13.58 mm) and PhysX (10.99 $\rightarrow$ 11.46 mm). The source pen candidate remains rejected. Figure 6 and Table D3 retain all fifteen case–stack comparisons, including these mixed outcomes.

**Contact-transfer failures and recovery.** The original sponge transfer increases PhysX error from 25.50 to 524.61 mm and fails to lift the object; the original PhysX shuttlecock and pen roll away before closure. Native recovery applies common finger-contact settings to both sponge models (800 N/m stiffness, 5 N$\cdot$s/m damping), and common angular damping to both handover models (20 s<sup>-1</sup> for shuttlecock, 500 s<sup>-1</sup> for pen). Both parameter sets then complete their respective tasks: sponge 2/2 $\rightarrow$ 4/4, shuttlecock 2/2 $\rightarrow$ 2/2, and pen 2/2 $\rightarrow$ 2/2 replays. Historical failures and the earlier separate sponge fit remain in D.1–D.3.

**Identification under matched settings.** Native sponge friction fitting reduces full centre RMSE **41.54 $\rightarrow$ 26.73 mm (+35.64%)**, although vertical error increases 13.40 $\rightarrow$ 19.38 mm. Shuttlecock RGB error increases **20.47 $\rightarrow$ 21.05 px** ($-$2.84% improvement), so its baseline remains recommended. Pen RGB error decreases **9.72 $\rightarrow$ 9.31 px (+4.20%)**, a 0.408 px change below approximately 3 px annotation uncertainty. Table D3 gives full, training and later-time errors; Figures D1 and D2 show the native trajectories and valid-time residuals.

### 4.2.3 Findings and scope

**Task recovery and identification gain are distinct outcomes.** The matched native comparisons show that feasible contact execution can be restored for both baseline and fitted models. The remaining parameter changes improve one object overall, worsen another, and produce a pen change smaller than annotation uncertainty. Successful execution alone therefore cannot establish an identification benefit, and improved aggregate error does not imply improvement along every coordinate.

**Scope of the evidence.** These five single-episode studies demonstrate recorded-command object identification and contact diagnostics. Repeated simulations and temporal subsets of those recordings do not establish independent-episode generalization. MuJoCo/MJWarp agreement involves related backends; fixed mass priors, approximate geometry, effective penetration and strong damping also limit physical-parameter interpretation. The current results do not establish a causal reduction in benchmark task-score discrepancy.

**Reading the evidence together.** The paired task evaluation measures correspondence of outcomes, while the robot and object studies expose the physical responses behind those outcomes. Their complementary views make simulation agreement inspectable at the task, motion and contact levels, linking benchmark results to concrete execution and interaction evidence.

![](images/a1bc9363677af9ff01b9c736aa5a187db11f4bd2ab5a0ec799468b52a344bf9d.webp)

Figure 7: Two evaluated object-replay protocols. The source study freezes the MuJoCo candidate for three-stack comparison. The native PhysX experiments apply the same accepted engine settings to both parameter sets and separately declare the sponge friction refit. Both protocols evaluate task completion and observation error. The dashed strip outlines future VLM priors, agent-selected interactions and independent real evaluation; these steps have not been executed. Author-created schematic, not an additional experiment.

Complete results: Appendix [sec:D], Tables D1–D9 and Figures D1–D9.

**Future work.** VLM-based priors and agent-selected interactions are proposed extensions, not yet validated in this study.

# 5 Conclusion

**Task-level consistency.** We present Genie Sim Benchmark through paired real–simulation evaluation. This report details selected robot- and object-level identification evidence. Across 22 robot–task pairs spanning 16 task names and four configurations, the evaluated Scores exhibit strong correspondence, with a descriptive Pearson correlation of **0.9686** and signed simulation–real differences from $-$0.110 to +0.080. These results demonstrate close task-level correspondence within the evaluated conditions and support the use of simulation as an informative reference for real-robot performance.

**Physical-response evidence.** Beyond task Scores, this report examines the physical responses underlying benchmark interactions. G2 crsB identification and excitation-family closed-loop diagnostics assess coupled robot motion through position and joint-side sensor torque. A separate 32.6503 s teleoperation trajectory, excluded from mechanical identification and servo-gain search, evaluates external position targets through simulated MC command shaping, the calibrated position servo and fixed robot dynamics. Across both arms, per-joint position RMSE spans 0.00614–0.03522 rad and current-derived torque RMSE spans 0.73545–4.00099 N$\cdot$m. This single-recording validation supports transfer of the combined execution model to the evaluated motion; it does not isolate the contribution of mechanical identification or establish benchmark task-level gains. Five signature-asset studies examine representative grasping, carrying, contact and handover mechanics. Fixed-parameter replay across MuJoCo, MJWarp and PhysX exposes the influence of object parameters and contact representations, while native PhysX adaptations recover recorded interactions. Together, these studies provide complementary evidence at the execution, interaction and task levels.

**Evaluation value.** A central contribution is the connection between real-data-driven calibration and measurable simulation behavior. Task outcomes establish whether an interaction succeeds; motion, torque and object observations characterize how closely its physical response follows reality. Evaluating both distinguishes successful execution from trajectory alignment and makes model differences actionable for simulator development. By organizing paired task evaluation alongside targeted physical diagnostics, Genie Sim Benchmark provides an evidence-led approach to assessing and improving simulation fidelity for robot manipulation.

## References

[1] 99 Li et al. Evaluating Real-World Robot Manipulation Policies in Simulation. 2024. [Link $\nearrow$](https://arxiv.org/abs/2405.05941)

[2] Acosta, Yang and Posa. Validating Robotics Simulators on Real-World Impacts. 2022 version. [Link $\nearrow$](https://arxiv.org/abs/2110.00541)

[3] Mehta et al. A User’s Guide to Calibrating Robotic Simulators. CoRL 2020 / PMLR 2021. [Link $\nearrow$](https://proceedings.mlr.press/v155/mehta21a.html)

[4] Kadian et al. Sim2Real Predictivity: Does Evaluation in Simulation Predict Real-World Performance? 2019 preprint. [Link $\nearrow$](https://arxiv.org/abs/1912.06321)

[5] Manda Robotics. Comparing physics engines for robotics simulation. October 5, 2026. [Link $\nearrow$](https://mandarobotics.com/blog/comparing-physics-engines/index.html)

[6] Manda Robotics. Understanding the Limits of Open-Source General Robotics Policies. September 17, 2026. [Link $\nearrow$](https://mandarobotics.com/blog/state-of-robot-policies/index.html)

[7] He et al. RigPI: Dynamic Parameter Identification of Rigid Body via VLM-Seeded Differentiable Simulation. 2026, v2. [Link $\nearrow$](https://arxiv.org/abs/2606.25212v2)

[8] K. Chen et al. RoboSimStudio: An Interactive Toolkit for Human and Agent Rapid Real2Sim of Robot Manipulation Tasks. arXiv:2610.18835v2, 2026. [Link $\nearrow$](https://arxiv.org/abs/2610.18835v2)

[9] LeggedManip_Lab. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/zzzJie-Robot/LeggedManip_Lab)

[10] DISCOVERSE. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/discoverse-dev/DISCOVERSE)

[11] SIM1: Physics-Aligned Simulator as Zero-Shot Data Scaler in Deformable Worlds. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/InternRobotics/SIM1)

[12] P. M. Wensing, S. Kim and J.-J. Slotine. Linear Matrix Inequalities for Physically-Consistent Inertial Parameter Identification: A Statistical Perspective on the Mass Distribution. IEEE Robotics and Automation Letters, 3(1):60–67, 2018. [Link $\nearrow$](https://doi.org/10.1109/LRA.2017.2729659)

[13] C. D. Sousa and R. Cortesão. Physical feasibility of robot base inertial parameter identification: A linear matrix inequality approach. The International Journal of Robotics Research, 33(6):931–944, 2014. [Link $\nearrow$](https://doi.org/10.1177/0278364913514870)

[14] J. Swevers, C. Ganseman, D. B. Tükel, J. De Schutter and H. Van Brussel. Optimal robot excitation and identification. IEEE Transactions on Robotics and Automation, 13(5):730–740, 1997. [Link $\nearrow$](https://doi.org/10.1109/70.631234)

[15] P. M. Wensing, G. Niemeyer and J.-J. E. Slotine. A geometric characterization of observability in inertial parameter identification. The International Journal of Robotics Research, 2024. [Link $\nearrow$](https://doi.org/10.1177/02783649241258215)

[16] T. Lee, P. M. Wensing and F. C. Park. Geometric Robot Dynamic Identification: A Convex Programming Approach. IEEE Transactions on Robotics, 36(2):348–365, 2020. [Link $\nearrow$](https://doi.org/10.1109/TRO.2019.2926491)

[17] dynamic_calibration. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/shamilmamedov/dynamic_calibration)

[18] figaroh-plus. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/thanhndv212/figaroh-plus)

[19] PACE. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/leggedrobotics/pace-sim2real)

[20] BAM. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/Rhoban/bam)

[21] M. Gautier and S. Briot. New method for global identification of the joint drive gains of robots using a known payload mass. IEEE/RSJ International Conference on Intelligent Robots and Systems, pp. 3728–3733, 2011. [Link $\nearrow$](https://doi.org/10.1109/IROS.2011.6094519)

[22] A. Jubien and M. Gautier. Global identification of spring balancer, dynamic parameters and drive gains of heavy industrial robots. IEEE/RSJ International Conference on Intelligent Robots and Systems, pp. 1355–1360, 2013. [Link $\nearrow$](https://doi.org/10.1109/IROS.2013.6696525)

[23] S. Briot and M. Gautier. Global identification of joint drive gains and dynamic parameters of parallel robots. Multibody System Dynamics, 33(1):3–26, 2015. [Link $\nearrow$](https://doi.org/10.1007/s11044-013-9403-6)

[24] M. Gautier and S. Briot. Global identification of joint drive gains and dynamic parameters of robots. Journal of Dynamic Systems, Measurement, and Control, 136(5):051025, 2014. [Link $\nearrow$](https://doi.org/10.1115/1.4027506)

[25] C. D. Sousa and R. Cortesão. Physically feasible dynamic parameter identification of the 7-DOF WAM robot. IEEE/RSJ International Conference on Intelligent Robots and Systems, pp. 2868–2873, 2013. [Link $\nearrow$](https://doi.org/10.1109/IROS.2013.6696762)

[26] RPNA. Software repository. Accessed 20 October 2026. [Link $\nearrow$](https://github.com/pwensing/RPNA)

[27] Genie Sim Benchmark. Platform specification: scope, capability dimensions and evaluation workflow. Unpublished project documentation; accessed 22 October 2026.

[28] Yin et al. Genie Sim 3.0: A High-Fidelity Comprehensive Simulation Platform for Humanoid Robot. arXiv:2601.02078, 2026, v4. [Link $\nearrow$](https://arxiv.org/abs/2601.02078v4)

[29] Physical Intelligence et al. $\pi_{0.5}$: a Vision-Language-Action Model with Open-World Generalization. arXiv:2504.16054, 2025. [Link $\nearrow$](https://arxiv.org/abs/2504.16054)

# 6 Task inventory and pairing coverage

Figure 8: The 16 evaluated task names represented in the paired benchmark results.

| **Source task name**        | **Editorial family**  | **Evidence status** |
|:----------------------------|:----------------------|:--------------------|
| Grasp Target Object         | Selection & reasoning | Score available     |
| Select by Color             | Selection & reasoning | Score available     |
| Recognize Size              | Selection & reasoning | Score available     |
| Stack Blocks                | Stacking              | Score available     |
| Fold Towel                  | Textile manipulation  | Score available     |
| Fold The Clothes In Half    | Textile manipulation  | Score available     |
| Folding Clothes             | Textile manipulation  | Score available     |
| Place Object Into Box Color | Placement & sorting   | Score available     |
| Pack In Supermarket         | Placement & sorting   | Score available     |
| Sort Fruit                  | Placement & sorting   | Score available     |
| Place Block Into Drawer     | Placement & sorting   | Score available     |
| Bimanual Chip Handover      | Bimanual handover     | Score available     |
| Apply Common Sense          | Selection & reasoning | Score available     |
| Follow Logic (OR)           | Selection & reasoning | Score available     |
| Place Bottle On Coaster     | Placement & sorting   | Score available     |
| Fold Cloth                  | Textile manipulation  | Score available     |

@=@ by -

# 7 Complete Benchmark Evaluation Results

Figure 9: Final benchmark Scores for all 22 robot–task pairs. $\Delta$ = Sim $-$ Real. Mini-plots show the final gap on a common $-$0.12 to +0.12 scale, not uncertainty intervals. OP = Omnipicker; SP = Swiftpicker. Rollouts are the evaluation counts in each environment; real and simulation use equal counts. Scores and gaps in Tables B1–B2 are displayed to two decimals; calculations use full precision.

| **Config.** | **Task** | **Real** | **Sim** | **$\Delta$ Score** | **Rollouts** |
|:---|:---|:---|:---|:---|:---|
| G1 OP | Grasp Target Object |  |  |  |  |
| G1 OP | Select by Color |  |  | +0.02 |  |
| G1 OP | Recognize Size |  |  | +0.00 |  |
| G1 OP | Place Object Into Box Color |  |  | +0.05 |  |
| G1 OP | Pack In Supermarket |  |  | +0.05 |  |
| G1 OP | Sort Fruit |  |  |  |  |
| G1 OP | Place Block Into Drawer |  |  | +0.00 |  |
| G1 OP | Bimanual Chip Handover |  |  |  |  |
| G2 SP | Grasp Target Object |  |  |  |  |
| G2 SP | Select by Color |  |  |  |  |
| G2 SP | Recognize Size |  |  | +0.05 |  |
| G2 SP | Apply Common Sense |  |  |  |  |
| G2 SP | Follow Logic (OR) |  |  |  |  |
| G2 SP | Fold Cloth |  |  | +0.03 |  |
| G2 Wuji | Place Bottle On Coaster |  |  | +0.05 |  |
| Arx X5 | Grasp Target Object |  |  |  |  |
| Arx X5 | Select by Color |  |  |  |  |
| Arx X5 | Recognize Size |  |  |  |  |
| Arx X5 | Stack Blocks |  |  | +0.00 |  |
| Arx X5 | Fold Towel |  |  | +0.04 |  |
| Arx X5 | Fold The Clothes In Half |  |  |  |  |
| Arx X5 | Folding Clothes |  |  | +0.08 |  |

Figure 10: All 14 G2/Arx before/after identification or calibration comparisons. The Real reference is the same in the two source columns. Change in \|gap\| = \|Sim $-$ Real\|after $-$ \|Sim $-$ Real\|before; negative denotes a smaller discrepancy. Mini-plots share the $-$0.12 to +0.12 scale of Table B1: open circles show before, filled circles after.

| **Config.** | **Task** | **Real** | **Sim before $\rightarrow$ after** | **Gap before $\rightarrow$ after** | **Change in \|gap\|** |
|:---|:---|:---|:---|:---|:---|
| G2 SP | Grasp Target Object |  | $\rightarrow$ 0.82 | $\rightarrow$ -0.02 |  |
| G2 SP | Select by Color |  | $\rightarrow$ 0.76 | $\rightarrow$ -0.10 |  |
| G2 SP | Recognize Size |  | $\rightarrow$ 0.47 | +0.05 $\rightarrow$ +0.05 | +0.00 |
| G2 SP | Apply Common Sense |  | $\rightarrow$ 0.46 | $\rightarrow$ -0.03 |  |
| G2 SP | Follow Logic (OR) |  | $\rightarrow$ 0.73 | $\rightarrow$ -0.01 | +0.00 |
| G2 SP | Fold Cloth |  | $\rightarrow$ 0.33 | +0.10 $\rightarrow$ +0.03 |  |
| G2 Wuji | Place Bottle On Coaster |  | $\rightarrow$ 0.73 | +0.08 $\rightarrow$ +0.05 |  |
| Arx X5 | Grasp Target Object |  | $\rightarrow$ 0.79 | $\rightarrow$ -0.06 | +0.00 |
| Arx X5 | Select by Color |  | $\rightarrow$ 0.90 | $\rightarrow$ -0.01 |  |
| Arx X5 | Recognize Size |  | $\rightarrow$ 0.66 | $\rightarrow$ -0.11 | +0.03 |
| Arx X5 | Stack Blocks |  | $\rightarrow$ 0.24 | +0.00 $\rightarrow$ +0.00 | +0.00 |
| Arx X5 | Fold Towel |  | $\rightarrow$ 0.86 | +0.06 $\rightarrow$ +0.04 |  |
| Arx X5 | Fold The Clothes In Half |  | $\rightarrow$ 0.80 | $\rightarrow$ -0.04 | +0.00 |
| Arx X5 | Folding Clothes |  | $\rightarrow$ 0.80 | +0.10 $\rightarrow$ +0.08 |  |

2 Result definitions and reporting convention. Table B1 reports final Scores; Table B2 separates all 14 G2/Arx before/after conditions. Stage-rate records retain their own definitions and are excluded from the final paired correspondence statistics.

Score is task-specific and distinct from the stage-level rates in Figure E1. Figure 1 displays the 22 final pairs in Table B1, with all 14 G2/Arx comparisons in Table B2.

@=@ by -

# 8 G2 crsB identification evidence

2

## 8.1 Evaluation data and metric conventions

2

Each arm has 18 identification recordings: seven single-joint friction recordings, ten sine recordings and one coupled Fourier recording. J1–J3 sine recordings cover two background postures; J4–J7 cover one. The three-stage mechanical-identification method is described in Section [sec:4.1] and is not repeated here.

The recorded-data summaries use 3,696 scored time rows per arm: 25,872 all-joint rows and 9,684 driven-joint rows. Tables C1–C2 retain the complete joint/family breakdown, including held joints. These are correlated recording diagnostics, not independent trials. Centred residuals remove one constant per recording and joint; their RMS and pooled R<sup>2</sup> are not validation-set scores.

Friction conventions differ across the archived evaluations. Mechanical identification uses tanh(v/C$_0$), where v is joint speed and C$_0$ = 0.001 rad/s. The recorded-data scoring harness uses sign(v) for \|v\| $\geq$ 0.02 rad/s and zero otherwise. The joint-side sensor diagnostics use motor-side sign(v), with sign(0) = 0 and no finite dead zone. Constant offsets remain in forward simulation; sensor errors are evaluated without centring.

Figure 11: Per-joint centred torque residuals; all recorded motions, including unexcited rows.

| **Joint** | **Left RMS (N$\cdot$m)** | **Left R<sup>2</sup>** | **Right RMS (N$\cdot$m)** | **Right R<sup>2</sup>** |
|:---|:---|:---|:---|:---|
| J1 |  |  |  |  |
| J2 |  |  |  |  |
| J3 |  |  |  |  |
| J4 |  |  |  |  |
| J5 |  |  |  |  |
| J6 |  |  |  |  |
| J7 |  |  |  |  |

Figure 12: Excitation-family breakdown. Joint samples are correlated time-series rows, not independent trials.

| **Excitation** | **Arm** | **Joint samples** | **RMS (N$\cdot$m)** | **R<sup>2</sup>** | **Max \|error\| (N$\cdot$m)** |
|:---|:---|:---|:---|:---|:---|
| friction | left |  |  |  |  |
| friction | right |  |  |  |  |
| sine | left |  |  |  |  |
| sine | right |  |  |  |  |
| fourier | left |  |  |  |  |
| fourier | right |  |  |  |  |

2 Figures C1–C2 retain the left-arm friction and sine recording diagnostics, showing source-designated driven joints only. Displayed curves are centred per recording/joint; Own RMS labels use full-row residuals with the identified constant offset. The displayed curves and labels therefore use different offset conventions.

**Joint and excitation-family views**

2The two tables organize the identification archive along complementary axes. The per-joint view makes the distribution of residual error across the arm visible, whereas the excitation-family view shows how that distribution changes with the imposed motion. Friction sweeps, sine excitation and coupled Fourier motion therefore remain separate entries instead of being collapsed into a single apparent accuracy. The RMS and R<sup>2</sup> columns are read together: one measures error in torque units, while the other describes agreement relative to the variation in the recorded signal. Maximum error further identifies departures that an average can soften. Together, these views connect the compact parameter summary in the main text to the complete recording-level evidence behind the following diagnostic figures.

![](images/0893db3a9ed2e36f18f2e670652ed99739b3772f231749935dc859d3f51e624b.webp)

Figure 13: Left-arm friction recording diagnostics, driven joints only. Curves use recording/joint centring; Own RMS labels use full-row own-offset scores. These are fitting-recording diagnostics.

![](images/4ef2d15294ce1ae9217e9a766f719290cae8a8a57dcec3cb39d4899932a9cbbc.webp)

Figure 14: Left-arm sine recording diagnostics, driven joints only. All background postures and driven joints are retained. Curves use recording/joint centring; Own RMS labels use full-row own-offset scores.

**Interpreting the recording overlays**

2Each panel pairs the recorded and identified-model torque over the displayed source interval. Their common time axis makes repeated periods, reversals and waveform shape directly comparable. The panels retain the driven joints and background-posture variants used by the source experiments, so the reader can inspect a collection of motions rather than one selected instant. The overlays and their numeric annotations answer related questions: the centred curves expose temporal structure, while the Own RMS labels retain the scoring convention stated in the caption. Reading both avoids attributing a constant display alignment to improved absolute torque calibration. All shown joints and the complete metrics remain part of the comparison.

@=@ by -

## 8.2 Full-recording Fourier reconstruction

2

The approximately 100 s Fourier recording is evaluated over its full recorded interval. Figure C3 shows all seven driven left-arm joints, comparing current-derived torque with inverse-dynamics reconstruction. Curves use recording/joint centring; Own RMS labels retain full-row own-offset scores. This is a same-recording reconstruction diagnostic, not an independent holdout test. Tables C1–C2 retain both arms and their complete metric denominators.

![](images/8b71259799a5059e44b7a7116ef597e70405c19c962ff110a52f66ba7cf6adf2.webp)

Figure 15: Full-recording Fourier torque reconstruction, left-arm J1–J7, approximately 100 s (display samples span 0–99.7 s). Solid blue: current-derived measured torque; dashed orange: identified model. Curves use recording/joint centring; Own RMS labels use full-row own-offset scores. These are same-recording diagnostics.

@=@ by -

## 8.3 Independent teleoperation validation

2

The teleoperation replay uses external position targets, MC command shaping and the joint PD law in Section [sec:4.1.4]. Both arms use separate identified gains (Table C3). The mechanical model, armature and torque-bias parameters remain fixed. Native MuJoCo Coulomb frictionloss and linear damping are active; this replay does not evaluate the exact fitted smooth friction function.

MC settings. Position–velocity–time (PVT) interpolation, configured position/velocity/acceleration and coupling limits, and a second-order 5 Hz Butterworth low-pass filter are enabled. The optional joint-delay filter and position-lead compensation are disabled. The documented command publication order includes one control-tick staging. Simulation control and physics run at 1 kHz (1 ms steps). The MC control-period scale is 1.1; the validation summary records an 11 ms command period. This command-period setting is distinct from the 1 ms simulation step.

Sampling and scoring. Recorded external targets average 90.625 Hz; recorded joint commands and states are approximately 100 Hz. Simulated position and motor torque are linearly interpolated to measured receive timestamps, with no further centring or filtering of the published comparison. Torque compares current converted to joint-side units with simulated PD motor torque; it is not the joint-side sensor channel used in the older diagnostics. All 3,265 aligned rows are shown, while RMSE uses 3,165 rows after the first 1 s.

Implementation details pending. Exact limiter thresholds, coupling rules and filter recurrences/initial states, actuator-limit settings, full-robot initialisation and teleoperation hand/payload configuration still require executable configuration records. The available summary and method description do not establish these details.

Table C3 reports raw, uncentred per-joint position RMSE in radians and simulated motor-side joint torque RMSE against current-derived joint torque in N$\cdot$m. Both arms are retained; no joint-side or end-effector force sensor correction is applied. There are no independent repeated real trials or uncertainty intervals in the supplied results.

**Connecting configuration and response.** Table C3 and Figure C4 form a paired view of this execution chain: the table retains each arm’s gains and errors, while the curves show when error occurs. The recorded inputs and accepted settings remain fixed throughout the replay.

Figure 16: Independent teleoperation replay, 32.6503 s: frozen PD gains and all fourteen arm/joint results. Position/torque RMSE units are rad/N$\cdot$m; Kp/Kd units are N$\cdot$m/rad and N$\cdot$m$\cdot$s/rad. Five-decimal RMSE uses 3,165 aligned measured-time rows after the first 1 s of warmup, without centring or pooling. These gains belong to this teleoperation servo, not the older sensor-diagnostic controller.

|       |          |           |          |             |       |       |          |             |
|:------|---------:|----------:|---------:|------------:|------:|------:|---------:|------------:|
| Joint | Left arm | Right arm |          |             |       |       |          |             |
|       |    $K_p$ |     $K_d$ | $q$ RMSE | $\tau$ RMSE | $K_p$ | $K_d$ | $q$ RMSE | $\tau$ RMSE |
| J1    |      925 |     177.5 |  0.01377 |     2.46279 |  1375 | 267.5 |  0.01914 |     4.00099 |
| J2    |      850 |     307.5 |  0.00881 |     2.11839 |   975 | 382.5 |  0.00614 |     1.95315 |
| J3    |      400 |        70 |  0.00945 |     0.73545 |   600 |  92.5 |  0.00933 |     0.97216 |
| J4    |      375 |        85 |  0.01832 |     1.23392 |   675 |   135 |  0.02902 |     1.92842 |
| J5    |      150 |        35 |  0.01819 |     1.28795 |   200 |    45 |  0.02057 |     1.52118 |
| J6    |      200 |        30 |  0.01777 |     1.00963 |   225 |  37.5 |  0.01990 |     1.13422 |
| J7    |      200 |      32.5 |  0.03522 |     1.36333 |   225 |    45 |  0.02067 |     0.87570 |

![](images/0eb2483727feab43bedceeddebb0df4b2d52808ced27cd4636e985e22294d93c.webp)

Figure 17: Independent teleoperation validation, left-arm J1–J7: position and torque over the complete approximately 32.65 s recording. Measured traces are blue/solid; simulation is orange/dashed. Torque compares current-derived measurements with simulated PD motor torque in joint-side units. All 3,265 aligned rows are displayed; RMSE excludes the grey first 1 s and uses 3,165 rows. Right-arm results remain in Table C3.

## 8.4 Joint-side sensor diagnostics under the original configuration

2

These sensor diagnostics retain their separately frozen, gripper-free full-robot configuration. They use joint-side sensor torque rather than the current-derived torque of Section [sec:C.3]. Both grippers are removed; remaining degrees of freedom remain live, with XML-rest non-arm targets and a compliant base fixture. The original controller uses Kp = 1000 N$\cdot$m/rad and Kd = \[1,5,1,1,1,1,1\] N$\cdot$m$\cdot$s/rad, with damping on simulated velocity and no target-velocity term. Table D1 retains these gains alongside the object-replay settings.

At each 1 ms step, the controller applies position-error torque minus velocity damping. No explicit drive saturation is applied. Motor-side Coulomb friction and the fixed offset are subtracted once from applied force; viscous friction is installed once as joint damping and armature once as joint inertia. The six live base coordinates use fixture gains of 200000 N/m and 20000 N$\cdot$s/m for translation, and 200000 N$\cdot$m/rad and 20000 N$\cdot$m$\cdot$s/rad for rotation, relative to the initial base state. These are simulation boundary assumptions.

Torque readback. Before integration, simulated link torque is the arm components of qfrc_actuator + qfrc_applied + qfrc_passive minus armature times simulated joint acceleration. These are MuJoCo generalized-force arrays. Sensor-side sign or memory terms are added only to predicted readback and never to plant force or control. Observation-model changes leave full states, control and forces bitwise identical. These examined recordings are not a blind independent episode test.

Figure 18: Uncentred prediction errors in the gripper-free full-robot configuration. Ten-second windows, 1 ms physics. Frequency-group sensor transfer is separately reported below; its windows differ from this original-window prediction.

| **Window** | **Joint** | **Time rows** | **Position RMSE (deg)** | **Sensor RMSE (Nm)** | **Sensor RMS (Nm)** |
|:---|:---|:---|:---|:---|:---|
| Fourier, proximal | J1 |  |  |  |  |
| Fourier, proximal | J2 |  |  |  |  |
| Fourier, proximal | J3 |  |  |  |  |
| Fourier, proximal | J4 |  |  |  |  |
| Fourier, wrist | J5 |  |  |  |  |
| Fourier, wrist | J6 |  |  |  |  |
| Fourier, wrist | J7 |  |  |  |  |
| Friction, J2 | J2 |  |  |  |  |
| Sine, J1 | J1 |  |  |  |  |

Figure 19: Consolidated joint-side sensor diagnostics for wrist, speed-group and frequency tests. Sign / memory values are paired RMSEs, in that order. Position RMSE uses degrees; torque RMSE, mean error and sensor coefficients use N$\cdot$m. Frequency rows report full-window and separate near-zero RMSE. Speed groups and time rows are different denominators; a dash means the source table did not report that metric.

**Wrist and speed-group diagnostics**

| **Joint / check** | **Position RMSE** | **Torque RMSE sign / memory** | **Additional values / rows** |
|:---|:---|:---|:---|
| **Wrist, 10 s $\cdot$ 10000 rows per joint $\cdot$ sign / memory observers** |  |  |  |
| J5 |  | / 0.0993 | Mean -0.0830 |
| J6 |  | / 0.3277 | Mean +0.2427 |
| J7 |  | / 0.0790 | Mean -0.0670 |
| **Posture-matched wrist sweeps $\cdot$ frozen sign observer $\cdot$ 7 training / 6 held-out speed groups per joint** |  |  |  |
| J5 | — | — | Coeff. 0.09094 |
| J6 | — | — | Coeff. 0.47542 |
| J7 | — | — | Coeff. 0.11322 |
| **Wrist failure check $\cdot$ sign / memory observers** |  |  |  |
| J5 near zero | — | / 0.1133 | rows; reversal-error cases retained |
| J6 full | — | / 0.3277 | Memory worse than sign |
| J7 full | — | / 0.0790 | Memory worse than sign |

**Frequency holdout $\cdot$ torque RMSE**

| **Hz** | **Observer** | **Full rows** | **Near-zero rows** | **Full RMSE** | **Near-zero RMSE** |
|:---|:---|:---|:---|:---|:---|
|  | sign |  |  |  |  |
| 0.7 | smooth |  |  |  |  |
|  | lag_memory |  |  |  |  |
| 0.7 | schmitt_memory |  |  |  |  |
|  | sign |  |  |  |  |
| 1.3 | smooth |  |  |  |  |
|  | lag_memory |  |  |  |  |
| 1.3 | schmitt_memory |  |  |  |  |

Position RMSE is not reported for the speed and frequency rows. The wrist-failure rows report torque errors; no additional position RMSE is supplied.

2 Wrist sensor coefficients use seven training and six held-out speed groups per joint, matched within 1 degree across all seven arm angles, with no intercept. Near-zero checks use measured \|joint speed\| \< 0.02 rad/s. J5 reversal errors remain; wrist memory worsens full-window J6/J7 error. The J1 lag model improves 0.7 Hz and degrades 1.3 Hz; only six and nine near-zero rows are available, respectively. Mounting, filtering and zeroing are incompletely documented, so these residuals have no uniquely established mechanical cause.

![](images/eeacd49632bc02e4c37de7524e32c2a2648440a4ed19df9663f663ce86d2d3e3.webp)

Figure 20: Joint-side sensor frequency-transfer diagnostic. All sign, smooth, lag and Schmitt observer families retain full-window and near-zero metrics, including cross-frequency degradation. These are sensor-output models, not changes to robot dynamics.

Figure 21: Adopted simulation PD gains and complete seven-joint Fourier-window results: 10000 native rows per joint, 10 s. Mean error is prediction minus joint-side sensor. The gain vector is retained after training-only search, not a new performance improvement; the motor group does not imply equal hardware controller gains.

| **Motor group** | **Joint** | **Kp (Nm/rad)** | **Kd (Nm s/rad)** | **Position RMSE (deg)** | **Sensor RMSE (Nm)** | **Mean error (Nm)** |
|:---|:---|:---|:---|:---|:---|:---|
| J1–J2 | J1 |  |  |  |  | +0.54830 |
| J1–J2 | J2 |  |  |  |  | +0.82437 |
| J3–J4 | J3 |  |  |  |  | +0.12997 |
| J3–J4 | J4 |  |  |  |  | +0.04318 |
| J5–J7 | J5 |  |  |  |  |  |
| J5–J7 | J6 |  |  |  |  | +0.24271 |
| J5–J7 | J7 |  |  |  |  |  |

2 The original gain search used 29 training windows and position-preservation guards. No tested alternative passed all guards; the original gains were retained. Table C6 preserves all seven-joint results. This controller belongs to these sensor diagnostics and the separately documented configurations; it is not substituted for the calibrated teleoperation servo.

@=@ by -

# 9 Object data, model choices and identifiability

Figure 22: Separately frozen robot configurations. Object arm arrays are verified in the 14 archived native PhysX mappings for sponge and handovers; original five-case coverage is report-level.

| **Setting** | **G2 crsB robot validation** | **G2–Swiftpicker object replay** |
|:---|:---|:---|
| Robot and load | G2 crsB; both grippers removed; flange frames retained | G2 with both Swiftpicker grippers; fixed within the object study |
| Dynamics / drive source | Identified arm inertials and A/F/D/b; explicit simulation PD (Appendix [sec:C]) | G2 simulation priors; accepted gripper settings reported below |
| Arm Kp (N$\cdot$m/rad) | Left: \[1000, 1000, 1000, 1000, 1000, 1000, 1000\] | Each arm: \[13500, 13500, 7200, 7200, 7200, 1800, 1800\] |
| Arm Kd (N$\cdot$m$\cdot$s/rad) | Left: \[1, 5, 1, 1, 1, 1, 1\] | Each arm: \[360, 360, 138, 138, 138, 74, 74\] |
| Passive / effort settings | Frozen identified A/F/D/b; no explicit drive saturation in the validation controller | Native armature: \[0.05, 0.05, 0.05, 0.05, 0.05, 0.02, 0.02\]; native friction tuple $\approx$\[0.3, 0.3, 1\]; arm effort limit 10<sup>7</sup> N$\cdot$m (simulation prior) |
| Initialization / integration | Left measured q/v initialized once; other joints at XML rest; compliant base fixture; 1 ms | Recorded initial robot feedback; 22 joint + 2 gripper targets; $\approx$100 Hz zero-order hold; 1 ms |
| Observation | Joint-side torque sensor; wrist direction term only in predicted sensor output | Object RGB/RGB-D and gripper feedback; sponge/handover camera adjustment uses finger geometry and real-feedback FK |
| Gripper Kp / Kd | Grippers absent | / 13.345311 |
| Gripper effort / damping | Grippers absent | N$\cdot$m / 1.253346 (source setting) |
| Gripper armature / friction loss | Grippers absent | / 0.072053 (source settings) |

2 Configuration scope. The 14 mappings have identical joint names, drive gains, armatures, native friction tuples and effort limits, with parameter readback verified. This establishes fixed settings within those replays, not equality with the gripper-free configuration. Model-to-PhysX FK agreement is a numerical mapping check; the rendering camera is separate from the scoring camera. Simulation effort limits are not measured hardware ratings.

Configuration records pending. The original gripper-calibration dataset/version, original per-case robot/model bindings (including kettle and gum box), and scoring-camera, finger-geometry and FK versions remain to be archived. Complete run/asset manifests are needed for parameter-level traceability. Fixed use does not exclude robot-model error.

Figure 23: Original object searches and same-episode windows: original recording time for kettle, elapsed time from the retained command start for other cases. The 41-candidate PhysX fit is separate from the later matched adaptation.

| **Case / engine** | **Search budget** | **Train / later (s)** | **Adjusted quantities** | **Objective / decision** |
|:---|:---|:---|:---|:---|
| Kettle $\cdot$ MuJoCo | bounded coordinate-grid rounds | –19 / 19–24 | Geometry, initial yaw, COM, contact | Lid-position squared error + right-gripper feedback |
| Gum box $\cdot$ MuJoCo | candidates | –7.120 / 7.120–8.620 | Friction, contact time, impedance | $J_{\mathrm{3D}}$ |
| Sponge $\cdot$ MuJoCo | candidates | –4.870 / 4.870–6.370 | Effective contact | $J_{\mathrm{3D}}$ + task-feasibility gate |
| Sponge $\cdot$ original native PhysX | candidates | –4.870 / 4.870–6.370 | Stiffness, damping, friction, contact scope | $J_{\mathrm{3D}}$ + grasp / release / target-placement gate |
| Shuttlecock $\cdot$ MuJoCo | candidates | –8.5 / 8.5–end | Sliding / rotational friction, contact time, impedance | $J_{\mathrm{RGB}}$ |
| Pen $\cdot$ MuJoCo | contact + 42 radius candidates | –6.2 / 6.2–end | Contact parameters and radius | $J_{\mathrm{RGB}}$; source candidate rejected |

2 **Configuration and search scope.** The configuration table describes the robot and load assumptions; the search table describes what was varied in the object study. Keeping these records together separates fixed execution settings from fitted effective object parameters. The following results retain the original observation units and compare each candidate within its stated replay protocol.

2 Objective definitions. $$\begin{equation}
J_{\mathrm{3D}}=\left(\frac{e_{\mathrm{3D}}}{0.01\,\mathrm m}\right)^2
+0.1\left(\frac{e_{\mathrm{hold}}}{0.03\,\mathrm{rad}}\right)^2.
\end{equation}$$ Here $e_{\mathrm{3D}}$ is training centre RMSE and ehold is holding-gripper RMSE. $J_{\mathrm{RGB}}=e_{\mathrm{RGB}}+150e_{\mathrm{dual}}$, with training RGB RMSE in pixels and dual-gripper RMSE in radians; 150 is the reported numerical weight. Later-segment error is excluded from the documented $J_{\mathrm{3D}}$ and $J_{\mathrm{RGB}}$ objectives; development checks, including kettle inspection and full-trajectory feasibility, are not independent blind tests. The pen candidate is rejected because its small training gain accompanies worse full/later error.

Reported completion checks. Kettle: lift \>50 mm, airborne hand-contact samples \>100, held tilt \>25$^{\circ}$, and after original t\>25 s, no hand contact with table-support samples \>100. Pick-and-place: lift \>30 mm, hand normal force \>0.1 N, unsupported samples \>30, post-release support samples \>30, and endpoint inside the target. Handovers: at least 20/3/20/20 samples for left hold / dual contact / right hold / released container support in preset windows, lift \>25 mm, hand normal force \>0.02 N, with endpoint centre and conservative horizontal envelope inside the opening. These are replay predicates, not measured real contact forces.

Separate native selection. The original 41-candidate sponge search accepts 400 N/m and 1 N$\cdot$s/m. The later matched comparison uses 800 N/m and 5 N$\cdot$s/m for both models with a separate friction refit. Its archived training objective recomputes to 7.97275 $\rightarrow$ 6.76392. Another archived 400/1 candidate scores 5.63802, so the later accepted setup is not a global minimum of that objective across these records. The two experiments retain separate results in Table D9.

Search records pending. Exact bounds/grids, candidate generation and per-candidate losses/gates, acceptance, tie-breaking and stopping rules, kettle weights, holding masks and dual-gripper aggregation remain to be archived. Reported completion thresholds do not specify executable gate bindings, all window/region definitions or sample cadence. Local archives contain plotting code and references to search artifacts, not the search implementations. The later native selection rationale cannot be inferred from its final settings or later-segment performance.

**Reading the search protocol.** The objectives use different observation channels, so their magnitudes are interpreted within each case. Compare each candidate with its own baseline under the stated configuration. This keeps contact-model adaptation, trajectory alignment and completion checks distinct while retaining a common route from observation to replay.

Figure 24: Object alignment before and after identification. PhysX<sup>$\dagger$</sup> denotes the updated native comparisons; other rows retain source results. The source pen candidate remains unaccepted.

| **Case** | **Execution stack** | **Unit** | **Full replay: before $\rightarrow$ after** | **Training: before $\rightarrow$ after** | **Later-time: before $\rightarrow$ after** | **Full-replay improvement** | **Completed replays** |
|:---|:---|:---|:---|:---|:---|:---|:---|
| Kettle motion | MuJoCo | mm | $\rightarrow$ 25.24 | $\rightarrow$ 29.15 | $\rightarrow$ 22.68 | +36.2% | /1 $\rightarrow$ 1/1 |
| Kettle motion | Newton / MJWarp | mm | $\rightarrow$ 25.12 | $\rightarrow$ 29.05 | $\rightarrow$ 22.68 | +38.7% | /3 $\rightarrow$ 3/3 |
| Kettle motion | PhysX | mm | $\rightarrow$ 26.23 | $\rightarrow$ 32.11 | $\rightarrow$ 24.01 | +32.2% | /1 $\rightarrow$ 2/2 |
| Gum-box pick and place | MuJoCo | mm | $\rightarrow$ 12.23 | $\rightarrow$ 11.75 | $\rightarrow$ 14.51 | +4.3% | /1 $\rightarrow$ 1/1 |
| Gum-box pick and place | Newton / MJWarp | mm | $\rightarrow$ 13.58 | $\rightarrow$ 12.85 | $\rightarrow$ 16.09 | % | /3 $\rightarrow$ 3/3 |
| Gum-box pick and place | PhysX | mm | $\rightarrow$ 11.46 | $\rightarrow$ 12.86 | $\rightarrow$ 13.41 | % | /1 $\rightarrow$ 1/1 |
| Sponge pick and place | MuJoCo | mm | $\rightarrow$ 20.84 | $\rightarrow$ 28.40 | $\rightarrow$ 20.81 | +40.5% | /1 $\rightarrow$ 1/1 |
| Sponge pick and place | Newton / MJWarp | mm | $\rightarrow$ 21.77 | $\rightarrow$ 28.27 | $\rightarrow$ 21.06 | +63.6% | /3 $\rightarrow$ 3/3 |
| Sponge pick and place | PhysX<sup>$\dagger$</sup> | mm | $\rightarrow$ 26.73 | $\rightarrow$ 25.89 | $\rightarrow$ 26.80 | +35.64% | /2 $\rightarrow$ 4/4 |
| Shuttlecock handover | MuJoCo | px | $\rightarrow$ 11.15 | $\rightarrow$ 9.93 | $\rightarrow$ 14.83 | +43.4% | /1 $\rightarrow$ 1/1 |
| Shuttlecock handover | Newton / MJWarp | px | $\rightarrow$ 11.34 | $\rightarrow$ 10.11 | $\rightarrow$ 15.07 | +42.8% | /3 $\rightarrow$ 3/3 |
| Shuttlecock handover | PhysX<sup>$\dagger$</sup> | px | $\rightarrow$ 21.05 | $\rightarrow$ 18.91 | $\rightarrow$ 28.37 | % | /2 $\rightarrow$ 2/2 |
| Pen handover | MuJoCo | px | $\rightarrow$ 9.50 | $\rightarrow$ 8.50 | $\rightarrow$ 11.83 | % | /1 $\rightarrow$ 1/1 |
| Pen handover | Newton / MJWarp | px | $\rightarrow$ 9.52 | $\rightarrow$ 8.51 | $\rightarrow$ 11.86 | % | /3 $\rightarrow$ 3/3 |
| Whiteboard-pen handover | PhysX<sup>$\dagger$</sup> | px | $\rightarrow$ 9.31 | $\rightarrow$ 8.43 | $\rightarrow$ 11.47 | +4.20% | /2 $\rightarrow$ 2/2 |

2 <sup>$\dagger$</sup> Both baseline and identified models receive the same accepted PhysX settings within each case. Sponge friction is fitted separately in native PhysX; handovers compare the source parameter sets with shared angular damping. See the configuration notes below and D.1–D.3. Historical failures remain in the diagnostics and source figures; these rows do not claim unchanged-parameter equivalence across engines.

Figure 25: Source recordings and observation coverage.

| **Case** | **Real episode** | **Command samples** | **Replay duration** | **Object observations** | **Task goal** |
|:---|:---|:---|:---|:---|:---|
| Kettle motion |  |  | s | valid RGB-D lid centres | Grasp, lift, tilt, return and release |
| Gum box |  |  | s | RGB-D box-fit centres | Move to yellow hexagonal tray |
| Sponge |  |  | s | RGB-D box-fit centres | Place in target area right of white bottle |
| Yellow shuttlecock |  |  | s | RGB head points; only 3 valid depth points | Left grasp, right receive, place in red container |
| Whiteboard pen |  |  | s | RGB body centres and 11 valid depth points | Left grasp, right receive, place in blue container |

**Connecting alignment and observation coverage**

2The coverage table identifies which observations support each trajectory metric. Dense command streams drive complete replays, while object error is evaluated where the recorded feature is available. Missing depth for most shuttlecock annotations therefore does not become a fabricated three-dimensional path. Keeping observation counts next to replay durations makes the measurement basis visible. Across engines, completion and feature alignment remain separate evidence: a model can execute the interaction while following a different object path. Reading the tables together preserves both outcomes and gives the trajectory figures a concrete source, time range and unit.

2

#### Model geometry, fixed mass priors and limitations

Figure 26: Model choices, fixed mass priors and limitations.

| **Object** | **Asset / geometry source** | **Model and fixed mass prior** | **Main limitations** |
|:---|:---|:---|:---|
| Green-lid kettle | Video-based approximate reconstruction | Cylinder body, spout, green lid, hollow five-segment handle; 0.8 kg | Approximate CAD; exact object match not established; water and kettle form an effective rigid body; liquid COM shifts omitted |
| Gum box | building_blocks/benchmark_building_blocks_090 | mm blue-cube proxy; 0.1 kg | Cube proxy; exact physical-object geometry not established |
| Sponge | bowl_sponge/benchmark_bowl_sponge_001 | Scaled from static RGB-D to approximately 118.4$\times$82.6$\times$31.8 mm; 0.1 kg | Free rigid box with effective soft contact; no volumetric deformation |
| Whiteboard pen | pen/benchmark_pen_006 | mm cylinder with black cap appearance; diameter approximately 15 mm; 0.1 kg | Category proxy; exact physical-object geometry not established |
| Shuttlecock | Approximate yellow-shuttlecock reconstruction | Solid head plus 16 convex skirt sectors with openings; length 75 mm, skirt diameter 62 mm; 0.005 kg | Exact object match not established; no skirt deformation or aerodynamics; equivalent-cylinder inertia prior |

2 These representative and approximate models support an object-identification workflow across interaction families. They do not establish exact asset identity for every scored benchmark task, coverage of all benchmark assets, or an independent robot $\times$ object ablation.

#### Identified effective contact settings and mass-sensitivity measurements

Figure 27: Original MuJoCo identification parameters. Native PhysX settings are given below and belong to separate experiments.

| **Case** | **Fixed mass (kg)** | **Sliding friction: before $\rightarrow$ after** | **MuJoCo contact time (s): before $\rightarrow$ after** | **Impedance: before $\rightarrow$ after** | **Other changes** |
|:---|:---|:---|:---|:---|:---|
| Kettle motion |  | $\rightarrow$1.2 | $\rightarrow$0.008 | Model default retained | Geometry, COM and initial yaw jointly adjusted |
| Gum box |  | $\rightarrow$0.8380273 | $\rightarrow$0.0039090 | $\rightarrow$0.98 | Geometry / inertia strategy fixed |
| Sponge |  | $\rightarrow$1.5380 | $\rightarrow$0.018283 | $\rightarrow$0.95 | Effective soft finger-pad contact; stiffer table support |
| Shuttlecock |  | $\rightarrow$0.499165 | $\rightarrow$0.004626972 | $\rightarrow$0.9387749 | Torsional friction 0.005$\rightarrow$0.0003694332 m; rolling 0.003$\rightarrow$0.0003632741 m |
| Pen candidate |  | $\rightarrow$0.6440305 | $\rightarrow$0.002277796 | $\rightarrow$0.9004645 | Radius 7.5$\rightarrow$7.4 mm; torsional 0.005$\rightarrow$0.004163496 m; rolling 0.003$\rightarrow$0.001974794 m |

2 **Updated native PhysX configuration.** Both baseline and identified models share the accepted engine settings and initial state within each case. Native integration uses CPU TGS, 32/1 solver iterations and a 1 ms step; recorded real joint and gripper position commands, robot settings, camera calibration and scoring times are retained.

**Sponge:** right-finger contact stiffness 800 N/m and damping 5 N$\cdot$s/m for both models; native object sliding friction 3.0 $\rightarrow$ 1.2. **Shuttlecock:** target angular damping 20 s<sup>-1</sup> for both models; sliding friction 0.500000 $\rightarrow$ 0.499165, with fixed geometry and a 5 g mass prior. **Pen:** target angular damping 500 s<sup>-1</sup> and the same frozen baseline initial state; sliding friction 0.500000 $\rightarrow$ 0.644031, radius 7.5 $\rightarrow$ 7.4 mm with associated source inertia, and a fixed 100 g mass prior. Unmapped MuJoCo contact terms are not counted as applied native differences.

**Evaluation windows and repetition.** For the updated native comparisons, full / training / later-time primary-observation counts are 92 / 34 / 15 for sponge, 12 / 8 / 3 for shuttlecock, and 11 / 6 / 4 for pen. Relative to replay start, sponge training is \[1.430, 4.870) s and later-time is \[4.870, 6.370) s (boundaries rounded to 1 ms); shuttlecock training is \[1, 8.5) s and later-time is $\geq$ 8.5 s; pen training is \[1, 6.2) s and later-time is $\geq$ 6.2 s, within each replay. Full errors include additional valid early or released observations and are not averages of the two subset errors. These temporal subsets were inspected during development and are not blind independent tests. Recorded-state repeat checks find identical trajectories within each handover condition; repetition counts therefore do not support confidence intervals or population success rates.

Figure 28: Mass sensitivity with fixed contact settings.

| **Mass varied with accepted contact settings fixed** | **Mass (kg)** | **Training 3D RMSE (mm)** | **Interpretation** |
|:---|:---|:---|:---|
| Kettle motion | / 0.4 / 0.8 / 1.2 / 1.6 | / 29.21 / 29.15 / 29.23 / 29.43 | Similar errors over 0.4–1.6 kg; insufficient mass excitation |
| Gum box | / 0.03 / 0.1 / 0.3 | / 11.6 / 11.8 / 12.8 | All complete; 0.1 kg is not uniquely identified |
| Sponge | / 0.03 / 0.1 / 0.3 | / 396.2 / 28.4 / 30.3 | First two settings fail; parameter coupling does not establish unique mass identification |

2 Contact time and impedance are MuJoCo settings, not independent stiffness measurements. Rotational-friction terms follow MuJoCo’s length-unit convention. Pen settings are a rejected candidate.

## 9.1 Handover diagnostics and task stages

Shuttlecock and pen left-to-right replays expose holding, simultaneous contact and receiver-grasp stages relevant to the bimanual benchmark family. These are representative handover-interaction probes, evaluated separately from robot dynamics identification. MuJoCo/MJWarp complete the recorded sequences. Original unadapted PhysX objects roll away before grasp; each task has historical completion counts of 0/1 $\rightarrow$ 0/2. The updated native pairs complete both tasks under shared angular damping. This separates contact-stage recovery from changes in observation error.

Figure 29: Handover completion counts; baseline $\rightarrow$ identified / candidate. PhysX<sup>$\dagger$</sup> uses shared adapted settings; source failures are retained above.

| **Case** | **Observations** | **MuJoCo** | **MJWarp** | **PhysX<sup>$\dagger$</sup>** |
|:---|:---|:---|:---|:---|
| Shuttlecock | RGB / 3 depth points | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /2 $\rightarrow$ 2/2 |
| Whiteboard pen | RGB / 11 depth points | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /2 $\rightarrow$ 2/2 |

2

## 9.2 A separate rotational-resistance diagnostic

The rotational-resistance ablation reproduces pre-grasp rolling in MuJoCo, supporting a contact-representation explanation for the shuttlecock and pen failures. It does not rule out other model and solver differences. The identification study did not flatten the table to hide the failure or claim an independent PhysX identification for these two objects.

**Updated native rotational damping.** Applying target angular damping to both object parameter sets prevents pre-grasp roll-away without changing the recorded commands, task geometry or success predicates. Historical full RGB errors were 97.38 $\rightarrow$ 97.36 px for the shuttlecock and 203.52 $\rightarrow$ 251.12 px for the pen; these failures remain archived. With shared 20 s<sup>-1</sup> damping, both shuttlecock models complete the handover and container placement, but full RGB error rises 20.47 $\rightarrow$ 21.05 px and later-time error rises 26.67 $\rightarrow$ 28.37 px. There is no matched-setting identification gain; the baseline remains recommended.

2 With shared 500 s<sup>-1</sup> damping, both pen models also complete the task. Full RGB error falls 9.72 $\rightarrow$ 9.31 px, only 0.408 px; this is below approximately 3 px annotation uncertainty. Auxiliary full 3D error is nearly unchanged at 19.39 $\rightarrow$ 19.35 mm, while training 3D error worsens 17.15 $\rightarrow$ 18.01 mm. Strong damping is an effective engine adaptation rather than measured rolling friction. A fixed 100 g mass prior, unvalidated contact forces and approximately 0.8–0.9 mm final conservative clearance limit physical conclusions.

Each updated handover pair completes 2/2 $\rightarrow$ 2/2 replays of one real episode. Later-time segments were inspected during recovery; they are not blind independent tests. MuJoCo/MJWarp values are archived source results, not newly integrated runs. Task recovery and identification gains are reported separately.

2

## 9.3 Historical transfer failure and native PhysX recovery

**Historical question and observation.** Can an effective contact model fitted in MuJoCo preserve a sponge grasp after fixed transfer? The G2 source recording contains 92 RGB-D centre observations over 9.210 s, from one real episode (4247312). After a 120-candidate MuJoCo search, full-replay centre RMSE falls from 34.99 to 20.84 mm in MuJoCo and 59.85 to 21.77 mm in MJWarp. PhysX instead rises from 25.50 to **524.61 mm**; completed replays change from 1/1 to 0/1, with failure to lift. These are replay counts, not population success rates.

**Working hypothesis.** The fitted effective compliant contact is not represented equivalently in the PhysX transfer. The source path does not express MuJoCo solref/solimp equivalently. This supports investigating contact representation and parameter mapping; it does not uniquely identify the cause. Geometry, initialization, robot/observation calibration and numerical differences remain potential contributors.

**Earlier correction attempt — a separate experiment.** A native PhysX round searches 41 candidates with effective compliant finger-pad contact, while holding the accepted robot settings fixed. Its baseline already completes 3/3 replays and its fitted model completes 4/4. Therefore this round cannot be described as rescuing the failed fixed-transfer baseline.

![](images/f7321e82ded76c11bb3821abf3b2fd220d191292d868f37b69c2b02b53d59664.webp)

Figure 30: Sponge motion under shared native contact settings. Complete simulated x/y/z centre trajectories are curves; 92 valid real observations and Euclidean centre residuals retain their sampled times. Blue dashed / crosses: baseline; teal solid / circles: fitted model; charcoal: real observations. Units are metres for coordinates and millimetres for residuals. No dense real trajectory or independent validation interval is inferred. Historical experiment. Removing MuJoCo rotational resistance reproduces pre-grasp rolling for the shuttlecock and pen; this supports a mechanism without excluding other causes.

Figure 31: Native PhysX sponge comparisons, separated by experiment. Matched 800/5 denotes shared contact stiffness 800 N/m and damping 5 N$\cdot$s/m.

| **Experiment and metric**                  | **Before** | **After** | **Unit** |
|:-------------------------------------------|:-----------|:----------|:---------|
| Earlier native fit: full centre RMSE       |            |           | mm       |
| Earlier native fit: training centre RMSE   |            |           | mm       |
| Earlier native fit: later-time centre RMSE |            |           | mm       |
| Earlier native fit: holding-gripper RMSE   |            |           | rad      |
| Earlier native fit: completed replays      | /3         | /4        | count    |
| Matched 800/5: full centre RMSE            |            |           | mm       |
| Matched 800/5: training centre RMSE        |            |           | mm       |
| Matched 800/5: later-time centre RMSE      |            |           | mm       |
| Matched 800/5: full-replay improvement     | —          | +35.64    | %        |
| Matched 800/5: completed replays           | /2         | /4        | count    |

2 **What the earlier correction establishes.** Holding-gripper RMSE improves from 0.8221 to 0.0120 rad, while full-replay centre error changes only from 25.5031 to 24.8778 mm. Later-time error worsens from 27.2964 to 29.5705 mm. Reported finger-pad penetration changes from about 0.10 to 35.92 mm. The model can approximate compression through effective contact; it does not validate real volumetric deformation, generalization or measured material stiffness.

**Updated matched-contact comparison.** Both models complete grasp, lift, transport and release onto the specified support. Under the same 800 N/m stiffness and 5 N$\cdot$s/m damping, native friction refitting from 3.0 to 1.2 reduces full centre RMSE by 35.64%; training and later-time errors also decrease (Table D9). The full-trajectory gain is driven mainly by horizontal x alignment (38.31 $\rightarrow$ 16.79 mm axis RMSE); vertical z error worsens from 13.40 to 19.38 mm, so lift-height agreement does not improve. Maximum effective hand penetration remains 35.82 $\rightarrow$ 32.79 mm, so successful rigid-contact motion does not validate volumetric deformation or measured material stiffness. Common engine recovery is not included in the identification improvement. The earlier baseline belongs to a different contact configuration and is not substituted into this matched pair.

![](images/47959690bd6ba9ae1bab85b584648105b08db25df477f49f50d501821a691158.webp)

Figure 32: Handover recovery and alignment diagnostics: shuttlecock (top) and whiteboard pen (bottom) under shared native angular damping. Task completion is recovered in both conditions; the shuttlecock error increases and the pen gain is below annotation uncertainty. Complete tracked-feature horizontal x and vertical z trajectories are curves; valid real depth points remain scatter. The right column shows Euclidean RGB residuals only at valid annotation times: 12 for the shuttlecock and 11 for the pen. Full x/y/z data are retained in the editable snapshots. Blue dashed / crosses: baseline; teal solid / circles: after / candidate; charcoal: real observations. The shuttlecock has only three valid depth points. Sparse residuals are not joined.

2

## 9.4 Original identification and fixed-parameter transfer

Reading Figures D3 and D5–D7. Each cell retains before $\rightarrow$ after means, signed error reduction and repeat ranges; logarithmic RMSE axes are shared across engines within each object row, with units shown per row. Crosses mark incomplete tasks; pen after-results use an unaccepted candidate. Repeat ranges are all-repeat min–max, not confidence intervals. Reduction = 100 $\times$ (1 $-$ after/before); millimetre and pixel errors are not pooled.

**Reading recovery alongside alignment**

2The trajectory panels make a distinction that a completion label alone cannot show. With shared native settings, both parameter sets can carry out a handover, while their predicted feature paths remain distinguishable. The real points provide the same visual anchor for judging each path; residual panels retain errors only at the available annotations. In particular, smooth simulated curves do not increase the number of real observations. The supplementary matrices that follow widen this view from individual trajectories to the recorded case–stack comparisons. They preserve increases as well as reductions in error and keep the original transfer study separate from the adapted native comparisons. Together, these presentations connect the recovered interaction to its measured path instead of reducing the result to a single success indicator.

![](images/f1ffbed0410d9da16df58ca48fb9be27bc18b0d733bc64eb47d8eec071773c4f.webp)

Figure 33: Original identification: object-observation RMSE across three stacks, including repeat ranges and incomplete replays.

| **Case** | **MuJoCo: before $\rightarrow$ after** | **MJWarp: before $\rightarrow$ after** | **PhysX: before $\rightarrow$ after** |
|:---|:---|:---|:---|
| Kettle | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /1 $\rightarrow$ 2/2 |
| Gum box | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /1 $\rightarrow$ 1/1 |
| Sponge | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /1 $\rightarrow$ 0/1 |
| Shuttlecock | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /1 $\rightarrow$ 0/2 |
| Pen candidate (not accepted) | /1 $\rightarrow$ 1/1 | /3 $\rightarrow$ 3/3 | /1 $\rightarrow$ 0/2 |

Figure 34: Original fixed-transfer completion counts, before $\rightarrow$ after. All 30 source fractions are retained; the pen uses an unaccepted candidate. Command repeats are not independent real trials; the separate PhysX refit is excluded.

![](images/51373f6804bf26dd97e9f31c14d01fbaa009ea328efe27e0fe758be8e557dcfe.webp)

Figure 35: Same-parameter trajectory differences relative to MuJoCo: cross-stack agreement, rather than real-observation accuracy.

## 9.5 Later-time evaluation and gripper response

![](images/aaae213b30d75410da4823c2d7a10c361f6e93dfd5a68f28eff50f598e2e7fb7.webp)

Figure 36: Later-time observation errors from the same recorded episodes; these temporal checks are not independent-episode tests.

![](images/70052401619c6274ec96f2914a937391df68b64421b1cf1e3781ae1b22f598d3.webp)

Figure 37: Gripper-feedback errors across the original replays. Gum box and sponge use the holding phase; other cases use full replay. A missed grasp may still produce a small angle error.

2 **Two complementary error views.** The upper matrix reports object-observation error later in each recorded episode; the lower matrix reports gripper feedback over its stated phase. Their units, time windows and denominators differ. A small gripper-angle error can occur even when object contact fails, so it is read alongside the retained completion counts and object trajectories rather than as a substitute for them. These panels also preserve cases where the candidate increases error.

**Cross-reading the two matrices.** Cross-read the matrices by object, retaining each panel’s units and phase. Their complementary view distinguishes gripper feedback from object-path agreement and keeps unsuccessful contacts visible even when an angle-based error is small.

## 9.6 Separate native PhysX re-identification

![](images/bbd2d7437483db414f54a1f25a1cb421938c22d748cc94d32a0b4a68d510df65.webp)![](images/40eeda7d6112408573440cdc765d9ff49c00fca8c8d0d0d87ac5df298f65a611.webp)![](images/009ecfa94df4f6a32e159916510214ff6aafe92a4295b30bd367dfe726ed4768.webp) Figure 38: Separate native PhysX sponge refit: full/later-time centre RMSE and holding-gripper RMSE. Completed replays: baseline 3/3, refit 4/4; linear axes start at zero. Later-time error increases. The training-centre metric remains in the supplementary table and was not an original panel.

## 9.7 Recorded observations and trajectories

![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp) ![image](images/71da478c515ea386ec1a97231e7c1abe5248c8fb4b97fc761583ff55bb25e0fb.webp)

Figure 39: Recorded 3D feature observations and corresponding simulated trajectories. Only valid observations are plotted; the shuttlecock has three valid depth observations.

# 10 Supplementary Real2Sim evaluation results

This appendix reports stage-level success rates and supplementary task Scores for Real2Sim evaluation. Complete benchmark results are reported in Appendix [sec:B]. Table values are displayed to two decimal places; calculations use full precision.

| **Source task** | **Capability** | **Real follow** | **Real grasp** | **Sim follow** | **Sim grasp** |
|:---|:---|:---|:---|:---|:---|
| Select by Color | Color |  |  |  |  |
| Grasp Target Object | Semantics |  |  |  |  |
| Recognize Size | Size |  |  |  |  |
| Follow Logic (OR) | Logic |  |  |  |  |
| Apply Common Sense | Common sense |  |  |  |  |

Figure 40: G2 stage-level instruction-following and grasping success rates across five capability categories. Each cell shows the final reported value. These stage rates are distinct from the task-level benchmark Score in Table B1. The source provides neither evaluation counts nor exact phase definitions.

| **Task**            | **Capability** | **Real Score** | **Sim Score** |
|:--------------------|:---------------|:---------------|:--------------|
| Select by Color     | Color          |                |               |
| Recognize Size      | Size           |                |               |
| Grasp Target Object | Semantics      |                |               |
| Stack Blocks        | Precision      |                |               |

Figure 41: Arx X5 final task-level Scores for four representative capabilities, using the final results table’s after-identification columns. Full before/after comparisons for all seven tasks appear in Table B2. Score retains its task-specific definition and is distinct from stage-level success rate.
