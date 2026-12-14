---
id: skild:grasping-the-future--arxiv-v1--source-3345e747
title: Grasping the Future: Joint 3D Hand-Object Forecasting From Internet Videos
source_url: https://arxiv.org/abs/2611.12879v1
source_sha256: 3345e7471ef58aad6bd21bc1663e9b55162e92be21a3a24cb5135f71bd66b5d0
arxiv_id: 2611.12879
arxiv_version: v1
arxiv_eprint_sha256: 39c63de217af638b6b74285dbf8c0ab6c2010fdc95613e9f523b7f3f2690b9db
arxiv_main_tex: iclr2027_conference.tex
---
# Grasping the Future: Joint 3D Hand-Object Forecasting From Internet Videos

Rustin Soraki$^{1}$, Matthew Wallingford$^{1}$, Ryan Aby$^{1}$, Brandon Chee$^{1}$, Jason Ren$^{2}$,\
**Ali Farhadi$^{1}$, Homanga Bharadhwaj$^{3}$<span class="footnote-mark" data-note-num="2"></span>, Roozbeh Mottaghi$^{4}$<span class="footnote-mark" data-note-num="2"></span>**\
$^{1}$University of Washington $^{2}$University of North Carolina at Chapel Hill\
$^{3}$Johns Hopkins University $^{4}$Skild AI

**Abstract**

To interact with an object, we need to anticipate both how it will move and how our hands should move with it. Human videos capture these relationships across everyday activities, offering a natural source for learning to predict future interactions. Learning from them requires recovering motion from completed interactions and using it to anticipate what could happen next. We present *Grasping-the-Future*, a unified generative model of joint 3D hand-object motion, including wrist motion, finger articulation, and object position and orientation. Through masked spatiotemporal completion and flow matching, we train a single model for several prediction tasks: forecasting future interactions, predicting hand motion given object motion or vice versa, generating both trajectories toward a desired final object pose, and completing partially observed interactions. We explicitly model hand-object relations and incorporate contact constraints to help preserve grasp relationships during motion. To obtain 3D supervision from internet videos, we develop a scalable pipeline that combines pretrained perception models with joint geometric optimization to reconstruct completed interactions. We combine these recovered trajectories with annotated interaction datasets as training data for all tasks. We demonstrate strong performance across all tasks, outperforming released forecasters on datasets with 3D annotations. Moreover, we show geometric and physical plausibility of the predicted trajectories by retargeting them to a robotic embodiment. Videos are available at <https://grasping-the-future.github.io>.

.tocmain

![](images/f36bf52558f692c90febbcb67e03f768b2f620e14fde88185ffc244cf42dd5fa.webp)

Figure 1: **Unified model for different types of hand-object prediction.** *Grasping-the-Future* forecasts future motion, fills temporal gaps, predicts either entity from the other’s motion, and generates motion toward a given goal. Neutral poses show observations; teal and amber arrows indicate hand and object prediction, respectively. Fading poses show successive times.

# 1 Introduction

*“Life can only be understood backwards; but it must be lived forwards.”*\
— Søren Kierkegaard

To interact with an object, we need to anticipate how our actions will affect it. Placing a mug on a shelf is a simple everyday action, but predicting how it will unfold requires understanding how the hand and mug move together. The fingers must hold the mug as it is lifted and release it only once it rests on the shelf. The way the mug is grasped affects how it can be carried, and the position of the shelf affects where the hand needs to move. From the eyes of the human manipulating, parts of the hand or the object may be occluded, and several plausible future motions may be possible. Anticipating the interaction therefore requires predicting the motion of both the hand and the object, while preserving firm hand-object contact as the object moves through the 3D world.

Human videos are a natural source for learning these predictions, showing how people handle objects across many everyday situations. Learning from them involves two steps: first, extracting hand and object motion from completed interactions, and then using these examples to learn how an interaction might continue from a partial observation. These steps echo Kierkegaard’s distinction: a recorded video allows us to look back and understand what happened, while acting requires anticipating what comes next. Image-based predictions, such as generated videos, can leave relative depth and contact ambiguous. Predicting in 3D makes the spatial relationships between the hands, objects, and scene explicit: where the fingers touch the mug, how it is oriented as it is carried, and where it comes to rest on the shelf. This geometric description also provides an unambiguous reference for later retargeting the predicted motion to a different embodiment like a robot.

Our key insight is that a *single* model can learn these different forms of prediction: predicting an object’s trajectory given the hand’s motion, predicting the hand’s trajectory given the object’s motion, generating both trajectories given a desired final object pose, and forecasting or completing an interaction from partial 3D observations. People reason this way intuitively: watching a hand move suggests where an object will go, while imagining where an object should end up suggests how the hand needs to move. We present ***Grasping-the-Future***, a unified generative model of joint 3D hand-object motion. The same model forecasts an interaction from a short observed context, predicts hand trajectories given object motion or object trajectories given hand motion, generates motion toward a desired object pose, and fills gaps between observed poses (Figure 1). Across these tasks, we must handle observations of different entities and times. We bring these tasks together through masked spatiotemporal completion: we reveal different parts of a hand-object trajectory to the prediction model, and a flow-matching objective learns to generate the missing pieces of the trajectory. The generated trajectories include wrist motion, finger articulation, and object position and orientation. Since plausible hand and object trajectories can still drift apart, we use explicit hand-object relations and contact constraints to keep them moving together during a grasp.

Learning this predictive model requires 3D hand-object supervision that large-scale internet videos do not directly provide. We therefore develop a scalable pipeline that combines pretrained perception models with joint geometric optimization to extract hand-object trajectories from complete monocular videos. The pipeline separates camera motion from object motion, refines the alignment between the hands and object using contact and temporal constraints, and filters unreliable reconstructions. We extract over $62{,}000$ trajectories from internet videos and combine them with existing annotated hand-object datasets in a common 3D representation, accounting for differences in annotation quality during training. On egocentric video, our reconstructions are on par with or slightly better than those of HOPformer \[3\], a recent model for egocentric images. From third-person viewpoints, our hand error is about nine times lower and our object pose error about a quarter lower (Appendix B.3). The reconstructed trajectories serve as pseudo-ground truth for all tasks.

We evaluate *Grasping-the-Future* across forecasting and conditional generation tasks on datasets with 3D annotations, including OakInk2 \[64\] and HOT3D \[27\], and on held-out internet videos using our extracted trajectories as pseudo-ground truth. On the annotated datasets, a single forecast from *Grasping-the-Future* has $17\%$ lower final wrist error and $10\%$ lower final object error than the best released methods. The same model also predicts object motion from hand motion, which none of these methods supports, with $63\%$ lower final error than keeping the object rigidly attached to the hand. We also demonstrate that these predictions can guide robot manipulation: by retargeting the predicted human motion to simulated robot hands with SPIDER \[51\], we enable the hands to manipulate objects along the forecast trajectories for different types of manipulation tasks.

In summary, our contributions are threefold. We develop a unified generative model of 3D hand-object motion that supports forecasting, cross-entity prediction, goal-conditioned generation, and temporal completion through a common masking formulation. We propose a scalable pipeline for reconstructing temporally aligned hand-object trajectories from internet videos and using them as supervision for learning future interactions. We incorporate explicit hand-object relations and geometric contact constraints into trajectory generation, producing structured 3D predictions that we evaluate through robot retargeting and object manipulation.

# 2 Related Work

**Reconstructing hand-object interactions from video.** Recent methods recover 3D hand-object geometry and motion from monocular videos by combining visual observations with geometric and learned priors \[26\]. Joint priors over hand configurations and object shape support reconstruction and grasp synthesis \[59\], while temporal attention helps recover coherent hand trajectories \[60\]. Other methods reconstruct bimanual interactions using Gaussian splatting \[41\] or use novel-view synthesis priors to recover object geometry that is not visible in short clips \[56\]. Hand priors also support joint hand-object pose estimation from a single egocentric image \[3\]. Recent work recovers world-space hand and object motion from egocentric videos with known object templates and supports hand-guided interaction synthesis \[61\]. We build on these advances to extract supervision from completed human interactions. Our focus is on using the recovered trajectories to learn how an interaction unfolds over time from a partial observation.

**Interaction forecasting and robot manipulation.** Prior work predicts hand trajectories and interaction hotspots from egocentric video \[34\]. Recent methods account for uncertainty in future 3D hand motion \[4\], use language queries to guide trajectory prediction \[5\], and combine interaction reasoning with 3D hand motion prediction \[11\]. Forecasting object poses \[50\] and 3D point trajectories \[9, 40\] further describes how objects move during an interaction. Some methods model the relationship between human and object motion by conditioning object forecasts on hand motion \[52\] or combining diffusion with physics-informed correction for full-body human-object forecasting \[58\]. Other work forecasts motion in unconstrained videos through dense 2D point trajectories \[53\]. These predictions can also guide robot manipulation. HOPMan translates predicted human interaction plans into robot actions \[6\], while Track2Act combines predicted point tracks with geometric transfer and a residual policy \[7\]. Gen2Act learns policies conditioned on generated human videos \[8\]. We learn to predict articulated hand motion together with object pose, capturing how the fingers, wrist, and object move through an interaction. We then retarget these forecasts to simulated robot hands to test their use for manipulation.

**Controllable motion synthesis.** A complementary line of work, often motivated by graphics and animation, generates plausible motion from text, object geometry, reference grasps, or goal poses. These methods typically emphasize generation plausibility without necessarily requiring grounding the predictions in a real scene. Prior work synthesizes dynamic grasps from a grasp reference and a desired object pose using physics-based control \[13\]. Bimanual manipulation datasets also provide models for completing task primitives \[64\]. Text-conditioned methods generate hand-object motion through contact-guided diffusion \[10\] or masked latent flow matching \[12\], while other work separates global motion from local hand articulation using latent diffusion and a grasp VAE \[32\]. Some methods ground generated motion through initial human-object poses and sparse object waypoints \[31\]. Masks over frames and joints also support sparse or partial motion constraints \[14\]. We ground our predictions in partial observations of a hand-object interaction and the surrounding scene geometry. In *Grasping-the-Future*, one model forecasts its continuation, predicts either entity from the other’s motion, generates both trajectories toward a desired object pose, and completes missing portions of an interaction while modeling hand-object contact.

# 3 Method

![](images/24cc4e2de5ad2adc56b2466e3901a5e1746340fe69b68f32b0ffc957f3df54b7.webp)

Figure 2: **Model overview.** An interaction is represented as a grid of tokens, with rows indicating states <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒔</mi><annotation encoding="application/x-tex">\mathbf{s}</annotation></semantics></math> and relations <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="bold-italic">𝒓</mi><annotation encoding="application/x-tex">\mathbf{r}</annotation></semantics></math>, and one column per frame. Observed cells are given, and unobserved cells are initialized to noise. A transformer attends to rows, columns and across the grid to predict the flow velocity of the noise cells (with the context tokens (blue) as additional keys/values). The noise is decoded into a sample by ten Euler steps, producing hand and object trajectories. Multiple samples for the same input vs. ground truth (dashed). The bottom row is used for training. An observation mask is sampled per window during training so the same model trains on all tasks (but with a different set of observed cells). Flow matching is used for velocity supervision and auxiliary losses are applied to decoded trajectories.

We develop *Grasping-the-Future* to predict how hands and objects interact with each other in 3D. We represent an interaction as a trajectory of hand and object poses. We observe a part of this trajectory, and our goal is to generate the rest. By changing which parts we observe, we use the same model to forecast the future, to generate the hand trajectory from a given object trajectory and vice versa, to generate the motion that reaches a given final pose, and to fill a gap in the middle of a trajectory. We first describe this representation and the prediction model and then introduce the losses that help maintain hand-object contact. Finally, we describe how we obtain 3D hand-object reconstructions from internet videos to create a dataset for training the model.

## 3.1 Problem Formulation

**Representation.** We segment each recorded interaction into windows of $T$ consecutive frames. A window contains up to two hands and one rigid object, which are the three entities we model. At frame $k$, each hand $e\in\{L,R\}$ has a state $\mathbf{s}^{e}_{k}\in\mathbb{R}^{99}$ made of the wrist position and rotation and the $15$ joint rotations of the MANO hand model \[46\]. The object state, $\mathbf{s}^{O}_{k}\in\mathbb{R}^{9}$, is made of its position and rotation. We use the continuous 6-D form \[65\] for the rotations. The states of a window form $\mathbf{X}$. We also give the model a static context $\mathbf{c}$ with the object mesh and its scale, the MANO shape of each hand, the gravity direction when available, and a point cloud of the scene.

**Input and output.** A mask $\mathbf{m}\in\{0,1\}^{3\times T}$ is formed with one row per entity and one column per frame, so each cell represents one entity at one frame. If an entity’s state is visible at that frame, a cell is $1$; therefore, its complement $\bar{\mathbf{m}}$ indicates the cells the model needs to generate. The model learns a distribution over the generated states, $\mathbf{X}_{\bar{\mathbf{m}}}\sim p_\theta(\,\cdot\mid\mathbf{X}_{\mathbf{m}},\mathbf{c})$, and samples from this distribution. This formulation unifies the tasks by using randomized masks to train a single model on all of them (Table 3). At evaluation, the masks are:

- **Forecasting**. The first $0.5$ s of the window are observed and the remaining $4.5$ s are generated for all entities.

- **Hands $\to$ object** and **object $\to$ hands.** One entity is observed throughout the window and the other only at the first frame.

- **Goal-conditioned generation.** Only the first frame is observed, together with the final state of the object, the hands, or both, and the model generates the motion toward that final state.

- **Temporal infilling.** The middle third of the window is hidden for every entity and generated from the frames before and after it.

**Window coordinates.** We call the last frame with an observed cell the present frame. For forecasting, it is the last frame of the observed $0.5$ s. For hands $\to$ object and object $\to$ hands, where one entity is always observed, it is the last frame of the window. We re-express all poses in the camera coordinates of the present frame, which removes camera motion from the window. We also subtract the 3D point halfway between the observed wrists and object at that frame from every position so that each window is centered on the interaction.

## 3.2 Generation as Masked Spatiotemporal Completion

We generate the masked cells with a flow-matching transformer over a grid of tokens (Figure 2).

**Relation tokens.** We also include a *relation token* for each hand-object pair, which encourages the model to directly output the hand-object relation rather than depending on the two independently generated poses to somehow result in the hand-object correlation. Each frame then has five tokens, the three states and the two relation tokens. The relation token holds the wrist pose expressed in the object’s coordinates and the distance from each of the five fingertips to the object surface. Let $(R^{O}_{k}, \mathbf{p}^{O}_{k})$ denote the object’s rotation and position at frame $k$, $(R^{e}_{k}, \mathbf{p}^{e}_{k})$ the wrist’s rotation and position, $\mathbf{u}^{e}_{f,k}$ the position of fingertip $f$, and $\mathcal{S}_{k}$ the object surface. In the object’s coordinates, the wrist has rotation $Q^{e}_{k}=R_{k}^{O\top}R^{e}_{k}$ and position $\mathbf{q}^{e}_{k}=R_{k}^{O\top}(\mathbf{p}^{e}_{k}-\mathbf{p}^{O}_{k})$. We define the token as $$\begin{equation}
\mathbf{r}^{e}_{k}=\Big[\;\mathbf{q}^{e}_{k},\;\;Q^{e}_{k},\;\;\big\{\mathrm{dist}\big(\mathbf{u}^{e}_{f,k},\mathcal{S}_{k}\big)\big\}_{f=1}^{5}\;\Big]\in\mathbb{R}^{14}.
\end{equation}$$ If the hand or the object is not observed in a frame, we do not give the model that frame’s relation token either, since it would reveal a pose the model has to generate. The model then generates the relation token along with the pose.

**$\Delta$-codec and flow matching.** We represent motion using a temporal-difference encoding, which we call the $\Delta$-codec. The initial state is presented in standardized absolute form and subsequent states as changes per unit time for each continuous interval in which an entity is present. Writing $\mathbf{s}_{k}$ for the state of any entity at time $\tau_{k}$, we encode these changes as $$\begin{equation}
\mathbf{z}_{k}=\frac{\mathbf{s}_{k}-\mathbf{s}_{k-1}}{(\tau_k-\tau_{k-1})\,\boldsymbol{\sigma}_{v}}.
\end{equation}$$ Here, $\boldsymbol{\sigma}_{v}$ contains per-channel velocity scales estimated from training data. Stationary states have zero difference tokens, and dividing by elapsed time accommodates different frame rates of different windows. A difference token is observed only when both adjacent states are observed. We also add the absolute observed states as additional inputs so the model can attend to observations on both sides of a gap. We reconstruct the absolute states by summing the changes from the interval’s start state. During inference, we correct the generated gaps by linear interpolation (in time) of translation corrections and geodesics on SO(3) for rotation corrections of observed entity state past the gap. We preserve all observed states exactly.

We train the masked tokens with flow matching \[33\]. With $\mathbf{x}_{1}$ their clean encoded values, $\boldsymbol{\epsilon}$ Gaussian noise and $\mathbf{x}_{t}=(1-t)\boldsymbol{\epsilon}+t\mathbf{x}_{1}$ at a flow time $t\sim\mathcal{U}(0,1)$, the network $v_\theta(\mathbf{x}_{t},t;\mathbf{X}_{\mathbf{m}},\mathbf{c})$ regresses the velocity $\mathbf{x}_{1}-\boldsymbol{\epsilon}$ on the masked tokens, while the observed tokens enter without noise. We call this loss $\mathcal{L}_{\mathrm{FM}}$.

![](images/e1d50409c290a3e0f8327197265626be10f5401171db7f88f247b6e7d91efaa9.webp)

Figure 3: **Extraction pipeline.** Using four refinement steps, we combine pretrained estimates of hands, objects, depth, and camera motion into a canonical trajectory (green). We only keep clips that pass all consistency checks. The bottom row displays examples rejected by each check, and the bar displays the number of clips we discard across stages.

**Architecture and sampling.** Each hand, object, or relation token is embedded into the feature space using a layer for its type. Both hands share a layer, as do both relation tokens, so a learned embedding identifies each of the five tokens. We also add a learned embedding for whether the token is observed or masked, a sinusoidal encoding of elapsed time, and a learned projection of its confidence. The confidence distinguishes annotated data from trajectories extracted from video (Section 3.4), so the model can rely less on noisy labels. The transformer repeats a group of four blocks. The first three attend to the five tokens over time and to each of the five tokens for each frame. The fourth attends over all tokens of all frames at once. Every attention layer also reads the context $\mathbf{c}$ as extra key-value tokens, with the object mesh encoded by Uni3D \[66\] and the scene point cloud, carrying DINOv3 features \[19\], by LitePT \[63\]. At inference, the masked tokens start as Gaussian noise and are denoised by integrating the predicted velocity over $10$ Euler steps.

## 3.3 Losses on Decoded Trajectories

Small errors under framewise flow matching can accumulate in decoded trajectories, causing the hand to drift from the object. We therefore supervise hand-object attachment and score complete sampled trajectories.

**Attachment loss.** We estimate and decode a clean trajectory from a single flow-velocity prediction. For each hand $e$, we use the object-frame wrist pose $(Q^{e}_{k},\mathbf{q}^{e}_{k})$ and the object-frame fingertip positions $\mathbf{w}^{e}_{f,k}=R_{k}^{O\top}(\mathbf{u}^{e}_{f,k}-\mathbf{p}^{O}_{k})$. We define reference contact frames $\mathcal{C}_{e}$ as those with at least one fingertip within $5$ mm of the object surface. For each hand, we minimize $$\begin{equation}
\mathcal{L}^{e}_{\mathrm{att}}=\sum_{k\in\mathcal{C}_{e}}\Big[\;\|\hat{\mathbf{q}}^{e}_{k}-\mathbf{q}^{e}_{k}\|+\tfrac{1}{5}\textstyle\sum_{f}\|\hat{\mathbf{w}}^{e}_{f,k}-\mathbf{w}^{e}_{f,k}\|\;+\;\lambda_{R}\,d_{\mathrm{c}}\big(\hat{Q}^{e}_{k},Q^{e}_{k}\big)\;+\;\lambda_{v}\,\|\dot{\hat{\mathbf{q}}}^{e}_{k}-\dot{\mathbf{q}}^{e}_{k}\|\;\Big],
\end{equation}$$ where hats denote predictions, $d_{\mathrm{c}}$ is the chordal rotation distance, and $\dot{\mathbf{q}}^{e}_{k}$ is the object-relative wrist velocity. We match the reference relative motion, allowing changes such as regrasping. We also supervise fingertip-to-surface distances and penalize acceleration, jerk, and finger-joint violations beyond their reference values (Appendix A).

**Scoring sets of samples.** To capture multiple plausible futures, we generate $M=3$ trajectories $\hat{\mathbf{X}}_i$ from the same observations on a quarter of optimizer steps. We use six Euler steps per sample and backpropagate through all six. We compare these samples with the annotated or reconstructed trajectory $\mathbf{X}$ using the energy score \[24, 42, 17\], which balances agreement with the reference against diversity among samples: $$\begin{equation}
\mathcal{L}_{\mathrm{ES}}=\mathrm{ES}\big(\{\phi_{\ell}(\hat{\mathbf{X}}_i)\}_{i=1}^{M},\,\phi_{\ell}(\mathbf{X})\big)\;+\;\lambda_{d}\,\mathrm{ES}\big(\{\phi_{d}(\hat{\mathbf{X}}_i)\}_{i=1}^{M},\,\phi_{d}(\mathbf{X})\big).
\end{equation}$$ The landmark summary $\phi_{\ell}$ records how far each entity, and each wrist relative to the object, has moved after one-third, two-thirds, and all of the generated frames, along with each entity’s final rotation change. The dense summary $\phi_d$ records positional changes at every generated frame, with $\lambda_d=0.5$. To maintain focus on final positions and rotations, we score these summaries independently. The expected score is minimized when the predicted and reference summary distributions match \[44\].

## 3.4 Extracting Trajectories from Video

Existing annotated 3D datasets cover a limited range of objects, environments, and interactions, so we also extract hand and object trajectories from monocular internet videos and train on both (Section 4.1). Figure 3 summarizes the pipeline; we provide implementation details in Appendix B and compare the extracted trajectories with HOPformer on EPIC-Contact, HOT3D, and DexYCB in Appendix B.3.

**Per-frame estimates.** We use Molmo 2 \[39\] to identify manipulation clips from Action100M \[2\] and locate the manipulated object, then track its mask with SAM 3 \[47\]. We estimate MANO hand poses with WiLoR \[57\], object meshes and poses with SAM 3D \[48\], metric depth with MoGe \[38\], and camera motion with MegaSaM \[37\].

**Trajectory refinement.** Each per-frame estimate is in its own frame’s camera coordinates, so we use the MegaSaM camera poses to bring them into one world coordinate system. We lift CoTracker3 \[15\] object tracks into 3D with depth and fit a rigid object trajectory by robust bundle adjustment \[28\]. We then jointly refine hand and object poses to match the 2D masks and keep contact, penalizing interpenetration, abrupt motion, and implausible finger poses, with hand scale fixed. When a held object is hidden for a long stretch, its rotation follows the hand’s. A transformer trained on corrupted motion-capture trajectories estimates each clip’s depth bias, which we correct by shifting the object and the grasping hand along the viewing direction. Finally, we smooth the remaining hand jitter (Appendix B.2).

**Verification.** Finally, we check image agreement, contact, interpenetration, temporal consistency, and object size. To make sure we tracked the correct object, we also ask a VLM to point to the object in the hand through the clip. Of the total candidate clips, about $12\%$ yield valid trajectories after final verification. For each verified trajectory, we also compute an interaction-fidelity score. A higher score means the reconstructed hand(s)-object contact fits the video better, the object motion is smoother, and the hands and object align better with their 2D detections. This score goes into the model as part of the confidence input. If a supporting surface is visible, we also estimate the direction of gravity from it.

![](images/d410affd375b5a185fa6f2f7b89260d65c9f4ab656c0a4705906a745db8252e7.webp)

Figure 4: **Qualitative predictions across five tasks.** Each row shows one clip, its observation mask, the input frame with and without the observed motion, and three snapshots of the predictions. Mask rows correspond to the two hands and the object. Orange denotes observations and purple predictions; darker orange indicates later observations, while faded purple shows earlier predictions. Blue denotes the reference object pose in the hands-to-object row and the given goal pose.

# 4 Experiments

Our experiments evaluate prediction across seven tasks and its transfer to robotic motion. We compare against non-learned baselines and released forecasting models from prior work, and evaluate the benefit of training on trajectories extracted from internet videos (Section 4.2). We then evaluate how well forecast trajectories transfer to robots (Section 4.3). Additional ablations on the model’s losses and inputs are provided in Appendix D.

## 4.1 Setup

**Training.**

We train on eight annotated hand-object datasets \[18, 27, 35, 64, 45, 25, 29, 55\] and trajectories extracted from internet videos. Together, they provide $74{,}312$ trajectories and $134{,}661$ five-second windows, including $62{,}562$ trajectories and $109{,}346$ windows from internet videos. Each training window receives a task observation pattern sampled uniformly across the five task families, or a random block mask. Training details are provided in Appendix A.

**Benchmark.** We evaluate every task on the same $331$ five-second windows from diverse scenarios unseen during training, $256$ from the annotated datasets and $75$ from internet videos, with one window per video. For forecasting, the model observes the first $0.5$ seconds and predicts the remaining $4.5$ seconds. For internet videos, the references are our extracted trajectories, which are less accurate than the annotations (Appendix C). We will release the code and data publicly.

**Metrics.** We compare each prediction with the recorded trajectory of its window, which we call the reference, and measure position error in millimeters at the wrists and the object center. For a predicted trajectory, the average displacement error (ADE) is this error averaged over its generated frames, while the final displacement error (FDE) is the error at its last frame. When the final pose is observed, the final error is zero by definition, so we report the mid-gap error, calculated at the midpoint of the generated frames. Since a single observation can lead to multiple plausible futures, we generate $20$ samples per input and evaluate the results in three different ways..

- **Single sample.** We score the first of the $20$ samples on its own, as when the model is asked to make a single prediction.

- **Energy score.** The energy score \[24, 49\] of the $20$ samples is their average error minus half their average distance from each other. The second term rewards spread, while the first penalizes samples far from the reference. If we view the reference as one draw from all the futures that could follow the observation, the expected score is lowest when the samples come from the same distribution as those futures. A method that makes only one prediction has no spread, so its score equals its error and can be compared directly.

- **Best of $\mathbf{20}$.** The error of the sample with the lowest ADE shows how close the nearest of the $20$ samples comes to the reference. This sample is selected using the ground-truth reference, which is unavailable to the model at inference time.

The energy score rewards both accuracy and spread, so we also check the spread on its own. Let $x_1,\dots,x_{20}$ be the sample positions and $x_{21}=y$ the reference position at the frame scored by FDE or mid-gap error, and let $d_i$ be the distance from $x_i$ to the mean of the other $20$ positions. The reference lies inside the samples if $d_{21}$ is not the largest of $d_1,\dots,d_{21}$. If the samples and the reference come from the same distribution, each $d_i$ is equally likely to be the largest, so the reference lies inside the samples in $20/21\approx95\%$ of windows. A rate below $95\%$ means that the samples are too concentrated or centered away from the reference, and a rate above $95\%$ means that they are too dispersed. For all of these metrics, each annotated dataset counts equally, and annotated data and internet videos each count for half. Appendix C gives full definitions, eligibility rules, and additional interaction metrics.

**Baselines.** Stay-put holds the last observed pose, while constant velocity extrapolates observed motion. Interpolation connects observed endpoint poses. Rigid carry predicts one entity from the other’s motion. It keeps their relative pose from the first frame fixed, as if the hand and object were rigidly attached, so a predicted object moves with the nearest wrist and predicted hands move with the object. We also compare with the prior released models for hand and object trajectory forecasting in Table 2. Each released model uses its required inputs, and all predictions are evaluated with our scoring code.

|  | Future prediction | Hands$\to$obj. | Obj.$\to$hands | Temporal infilling | Goal, all given | Goal, hands given | Goal, object given |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-3 (lr)4-4 (lr)5-5 (lr)6-7 (lr)8-9 (lr)10-11 (lr)12-13 Entity | object | hands | object | hands | object | hands | object | hands | object | hands | object | hands |
| Error at | end | end | end | end | middle | middle | middle | middle | end | middle | middle | end |
| Stay-put | 142.6 | 145.6 | 149.0 | 156.6 | 51.7 | 69.3 | 98.8 | 127.7 | 149.0 | 127.7 | 98.8 | 156.6 |
| Constant velocity | 627.1 | 819.3 | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> |
| Interpolation | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | 38.2 | 49.0 | 76.0 | 92.3 | <span style="color: gray"></span> | 92.3 | 76.0 | <span style="color: gray"></span> |
| Rigid carry | <span style="color: gray"></span> | <span style="color: gray"></span> | 108.6 | 156.4 | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> | <span style="color: gray"></span> |
| Motion capture only | 159.0 | 185.6 | 71.6 | 132.9 | 39.0 | 50.0 | 91.2 | 101.9 | 146.1 | 110.3 | 96.4 | 166.9 |
| Motion capture only, ES | <u>115.3</u> | <u>136.7</u> | <u>52.2</u> | <u>97.8</u> | <u>25.0</u> | <u>34.0</u> | <u>61.7</u> | <u>67.1</u> | <u>99.8</u> | <u>69.0</u> | <u>62.8</u> | <u>117.9</u> |
| Ours | 145.8 | 157.4 | 59.1 | 98.7 | 39.5 | 52.1 | 89.8 | 101.6 | 126.1 | 110.2 | 97.4 | 129.3 |
| Ours, ES | **89.0** | **94.4** | **35.1** | **59.6** | **22.2** | **29.8** | **51.0** | **59.3** | **71.1** | **62.0** | **53.5** | **70.5** |
| Best of the $20$ samples, chosen using the reference |  |  |  |  |  |  |  |  |  |  |  |  |
| Motion capture only | 121.8 | 153.9 | 50.0 | 103.7 | 26.6 | 35.0 | 62.6 | 74.1 | 107.4 | 78.2 | 68.0 | 137.1 |
| Ours | 102.8 | 113.2 | 36.6 | 75.1 | 23.4 | 32.8 | 56.5 | 70.2 | 91.1 | 73.8 | 61.6 | 91.7 |
| Reference inside the $20$ samples (%) |  |  |  |  |  |  |  |  |  |  |  |  |
| Motion capture only | 59 | 48 | 54 | 46 | 72 | 70 | 72 | 65 | 64 | 69 | 75 | 51 |
| Ours | 78 | 76 | 77 | 81 | 86 | 85 | 86 | 79 | 83 | 82 | 87 | 88 |

Table 1: **Prediction across seven tasks.** Position errors are in millimeters, and hand errors average the left and right wrists. The row “Error at” shows whether a column scores the last frame or, when the final pose is given as input, the middle of the generated frames. “Motion capture only” is our model trained without the trajectories extracted from internet videos. For both models, we report the error of a single sample, the energy score of the $20$ samples, and the error of the best of the $20$ samples (Section 4.1). Because the energy score subtracts the distance between samples, it is not the error of any one trajectory and can be lower than the best-of-$20$ error. The best of $20$ is chosen using the reference, so it has its own block and is left out when marking the best (bold) and second-best (underlined) results. The last block shows the percentage of windows in which the reference lies within the $20$ samples, ideally $95\%$.

## 4.2 Prediction Across Tasks

Table 1 compares our model with non-learned baselines across all seven tasks. When predicting one entity from the other’s motion, a single sample has $46\%$ lower object FDE and $37\%$ lower hand FDE than rigid carry. A single sample is less accurate than stay-put for forecasting ($2$–$8\%$ higher error) and than interpolation at the middle of gaps whose endpoints are both given ($3$–$28\%$). These baselines stay close to the observed poses, which is a safe guess when the future is uncertain. A sample instead commits to one plausible motion, and when this motion differs from the reference, its error can exceed that of not moving at all. The energy score accounts for this by scoring the $20$ samples together, and under it our model scores $30$–$68\%$ lower than the best baseline in every task column. Since the energy score subtracts the distance between samples and a single prediction has none, part of this difference could come from spread alone. To test this, we give stay-put and interpolation the spread of our samples, turning each of their predictions into $20$ samples with Gaussian noise that has the covariance of our samples in that window. With about the same spread, our score is still $9$–$44\%$ lower (Appendix E.1), so our samples also lie closer to the reference. Figure 4 shows examples across five tasks.

We also train the same model without the trajectories extracted from internet videos (“Motion capture only” in Table 1) to see how much they help. Compared with this model, a single sample of our model has $8\%$ lower forecasting FDE for objects and $15\%$ for hands, and $18$–$26\%$ lower FDE when predicting one entity from the other’s motion. When only the final pose of the hands or of the object is given, the FDE of the other entity is $14$–$23\%$ lower. On internet videos, the forecasting gain comes from motion across the image, where extracted references are more accurate than in depth (Appendix C). Across the image, the final error falls from $112$ to $73$ mm for objects and from $155$ to $83$ mm for hands, while the error in depth barely changes. The reference also lies inside our samples more often, in $76$–$88\%$ of windows in every column (ideally $95\%$), against $46$–$75\%$ for the motion-capture-only model, whose samples are too close together.

Table 2 compares our model with released forecasting methods. Under the energy score, our ADE and FDE are $16$–$37\%$ lower than those of the best released method, ForeHand4D for the wrists and ObjectForesight for the object. When each method is scored on one prediction, our wrist ADE and FDE are $13$–$16\%$ lower than those of USST, the most accurate released method in this setting. For the object, MotionForesight has $11\%$ lower ADE and $5\%$ lower FDE than our single sample, but it barely moves the object. Its median predicted displacement at the end of the window is $18$ mm, against $81$ mm for the reference, and its FDE is within $1$ mm of stay-put. The reference lies inside our samples more often than inside those of ObjectForesight, General Flow, and Uni-Hand ($77$–$78\%$ versus $0$–$69\%$). ForeHand4D and MolmoMotion contain it more often ($82\%$ and $95\%$ versus $76\%$ and $71\%$), but their samples are much farther apart and farther from the reference. They are on average $19$ and $48$ cm apart with errors of $22$ and $42$ cm, against $13$ and $11$ cm apart with errors of $16$ and $15$ cm for ours (Table 12). A set this wide contains the reference easily but provides poor motion predictions, which the energy score penalizes.

|  | Inputs at inference |  | ADE | FDE |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|---:|---:|---:|---:|---:|---:|
| 2-6 (lr)8-10 (lr)11-13 Method | RGB | Depth | Hands | Object | Text | $N$ | L wrist | R wrist | Object | L wrist | R wrist | Object |
| USST \[4\] |  | <span style="color: gray">$\times$</span> |  | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | 1 | 134.6 | 135.2 | <span style="color: gray"></span> | 196.3 | 182.3 | <span style="color: gray"></span> |
| ForeHand4D \[23\] |  | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | 20 | <u>92.4</u> | <u>103.1</u> | <span style="color: gray"></span> | <u>122.8</u> | <u>133.6</u> | <span style="color: gray"></span> |
| EgoH4 \[20\] |  | <span style="color: gray">$\times$</span> | 2D | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | 1 | 223.4 | 266.9 | <span style="color: gray"></span> | 292.5 | 327.8 | <span style="color: gray"></span> |
| Uni-Hand \[54\] |  |  |  | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | 20 | 360.8 | 344.1 | <span style="color: gray"></span> | 359.5 | 348.7 | <span style="color: gray"></span> |
| ObjectForesight \[50\] |  |  | <span style="color: gray">$\times$</span> |  | <span style="color: gray">$\times$</span> | 20 | <span style="color: gray"></span> | <span style="color: gray"></span> | <u>77.0</u> | <span style="color: gray"></span> | <span style="color: gray"></span> | <u>130.4</u> |
| MotionForesight \[9\] |  |  | <span style="color: gray">$\times$</span> | mask | <span style="color: gray">$\times$</span> | 1 | <span style="color: gray"></span> | <span style="color: gray"></span> | 85.1 | <span style="color: gray"></span> | <span style="color: gray"></span> | 142.9 |
| General Flow \[62\] |  |  | <span style="color: gray">$\times$</span> | 3D pts |  | 20 | <span style="color: gray"></span> | <span style="color: gray"></span> | 121.0 | <span style="color: gray"></span> | <span style="color: gray"></span> | 198.9 |
| MolmoMotion \[40\] |  | <span style="color: gray">$\times$</span> | <span style="color: gray">$\times$</span> | 3D pts |  | 10 | <span style="color: gray"></span> | <span style="color: gray"></span> | 98.9 | <span style="color: gray"></span> | <span style="color: gray"></span> | 182.3 |
| *Grasping-the-Future*, one sample |  |  |  |  | <span style="color: gray">$\times$</span> | 1 | 113.1 | 118.0 | 95.9 | 170.3 | 156.1 | 150.9 |
| *Grasping-the-Future* |  |  |  |  | <span style="color: gray">$\times$</span> | 20 | **67.5** | **65.0** | **55.5** | **103.4** | **92.4** | **91.1** |

Table 2: **Comparison with different forecasting approaches.** ADE and FDE in millimeters with the listed inputs. Methods with $N$ samples are scored with the energy score of all samples, which equals the error when $N{=}1$. Our model uses estimated depth here. Bold and underline mark the best and second-best results.

![](images/837fa7bb1ccfda586841bbde7b53e82fb7c315fd1c2ffd94db9816fc08f96714.webp)

Figure 5: **Testing physical plausibility through retargeting.** We test whether simulated robot hands can manipulate the object along the predicted trajectory from *Grasping-the-Future*. The left panel shows the observed frame, our <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4.5</mn><annotation encoding="application/x-tex">4.5</annotation></semantics></math> s forecast, and simulated replay after SPIDER retargeting [51]. The table reports success across <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>103</mn><annotation encoding="application/x-tex">103</annotation></semantics></math> trajectories in different scenes.

## 4.3 Testing Physical Plausibility of Forecasting through Retargeting

We assess the physical plausibility of our forecasts by retargeting them to simulated XHands. We test whether the robot hands can manipulate the object and reproduce its predicted motion under the simulator’s dynamics.

Kinematic retargeting matches the robot’s wrist and fingertips to the predicted hand poses. Dynamic retargeting with SPIDER \[51\] further optimizes robot controls in simulation to follow the predicted object motion. We also test kinematic retargeting with SPIDER’s grasp preparation but without trajectory optimization. Using only the observed frames, grasp preparation adjusts the robot hand’s starting pose and grip in simulation until the hand holds the object steadily. While the forecast hand holds the object, it then moves the robot wrist together with the predicted object and keeps the grip unchanged. All three methods use the same forecast for each observation.

We evaluate $103$ examples whose reference hand-object trajectories retarget successfully with SPIDER, and we run SPIDER with three optimizer seeds per example. We consider a retarget to be successful if the robot hand moves the object through the whole prediction interval and the object’s position and rotation errors relative to the forecast, averaged over the predicted frames, are below $100$ mm and $0.5$ rad.

We see that kinematic retargeting succeeds in only $14.6\%$ of examples, showing that these manipulations are difficult to carry out under physics by matching wrist and fingertip poses alone (Figure 5). Grasp preparation raises success to $43.7\%$, so many of these failures come from a grasp that does not hold the object. When the robot controls are also optimized with SPIDER, $73.8\%$ of our forecasts are reproduced in simulation. Once adapted to the robot hand, most of our forecast hand-object motions can therefore be carried out through physical interaction, which indicates that they are physically plausible.

# 5 Conclusion

We presented *Grasping-the-Future*, a unified model for forecasting and completing joint 3D hand-object motion. We combined masked spatiotemporal completion with explicit hand-object relations and contact supervision to predict coordinated motion under different observations and goals. We reconstructed over $62{,}000$ trajectories from internet videos and showed that this supervision improved forecasting beyond training on annotated datasets alone. Under the energy score, our forecasts outperformed all released hand and object forecasting methods by $16$–$37\%$. We also demonstrated that our forecasts could guide object manipulation after retargeting to simulated robot hands, connecting prediction from human videos to robot execution.

## References

[1] Karim Abou Zeid. : Winning submission to the HANDS’2023 ARCTIC challenge. <https://github.com/kabouzeid/JointTransformer>, 2023.

[2] Delong Chen, Tejaswi Kasarla, Yejin Bang, Mustafa Shukor, Willy Chung, Jade Yu, Allen Bolourchi, Theo Moutakanni, and Pascale Fung. : A large-scale video action dataset. , 2026.

[3] Siddhant Bansal, Zhifan Zhu, Shashank Tripathi, Jiahe Zhao, Michael J. Black, and Dima Damen. Towards in-the-wild egocentric 3d hand-object pose estimation. In *ECCV*, 2026.

[4] Wentao Bao, Lele Chen, Libing Zeng, Zhong Li, Yi Xu, Junsong Yuan, and Yu Kong. Uncertainty-aware state space transformer for egocentric 3D hand trajectory forecasting. In *ICCV*, 2023.

[5] Chen Bao, Jiarui Xu, Xiaolong Wang, Abhinav Gupta, and Homanga Bharadhwaj. : Vision-language models for hand-object interaction prediction. , 2025.

[6] Homanga Bharadhwaj, Abhinav Gupta, Vikash Kumar, and Shubham Tulsiani. Towards generalizable zero-shot manipulation via translating human interaction plans. In *ICRA*, 2024.

[7] Homanga Bharadhwaj, Roozbeh Mottaghi, Abhinav Gupta, and Shubham Tulsiani. : Predicting point tracks from internet videos enables generalizable robot manipulation. In *ECCV*, 2024.

[8] Homanga Bharadhwaj, Debidatta Dwibedi, Abhinav Gupta, Shubham Tulsiani, Carl Doersch, Ted Xiao, Dhruv Shah, Fei Xia, Dorsa Sadigh, and Sean Kirmani. : Human video generation in novel scenarios enables generalizable robot manipulation. In *CoRL*, 2025.

[9] Homanga Bharadhwaj and Yash Jangir. : Re-purposing video models for future 3D scene-flow prediction. , 2026.

[10] Junuk Cha, Jihyeon Kim, Jae Shin Yoon, and Seungryul Baek. : Text-guided 3D motion generation for hand-object interaction. In *CVPR*, 2024.

[11] Mingfei Chen, Yifan Wang, Zhengqin Li, Homanga Bharadhwaj, Yujin Chen, Chuan Qin, Ziyi Kou, Yuan Tian, Eric Whitmire, Rajinder Sodhi, Hrvoje Benko, Eli Shlizerman, and Yue Liu. : Interaction-structured reasoning for egocentric 3D hand trajectory prediction. In *ECCV*, 2026.

[12] Zerui Chen, Rolandos Alexandros Potamias, Shizhe Chen, Jiankang Deng, Cordelia Schmid, and Stefanos Zafeiriou. : Generalizable hand-object interaction generation with latent flow matching. In *ECCV*, 2026.

[13] Sammy Christen, Muhammed Kocabas, Emre Aksan, Jemin Hwangbo, Jie Song, and Otmar Hilliges. : Physically plausible dynamic grasp synthesis for hand-object interactions. In *CVPR*, 2022.

[14] Setareh Cohan, Guy Tevet, Daniele Reda, Xue Bin Peng, and Michiel van de Panne. Flexible motion in-betweening with diffusion models. In *ACM SIGGRAPH*, 2024.

[15] Nikita Karaev, Iurii Makarov, Jianyuan Wang, Natalia Neverova, Andrea Vedaldi, and Christian Rupprecht. : Simpler and better point tracking by pseudo-labelling real videos. In *ICCV*, 2025.

[16] Angela Dai, Angel X. Chang, Manolis Savva, Maciej Halber, Thomas Funkhouser, and Matthias Nießner. : Richly-annotated 3D reconstructions of indoor scenes. In *CVPR*, 2017.

[17] Valentin De Bortoli, Alexandre Galashov, J. Swaroop Guntupalli, Guangyao Zhou, Kevin Patrick Murphy, Arthur Gretton, and Arnaud Doucet. Distributional diffusion models with scoring rules. In *ICML*, 2025.

[18] Yu-Wei Chao, Wei Yang, Yu Xiang, Pavlo Molchanov, Ankur Handa, Jonathan Tremblay, Yashraj S Narang, Karl Van Wyk, Umar Iqbal, Stan Birchfield, Jan Kautz, and Dieter Fox. : A benchmark for capturing hand grasping of objects. In *CVPR*, 2021.

[19] Oriane Siméoni, Huy V. Vo, Maximilian Seitzer, Federico Baldassarre, Maxime Oquab, Cijo Jose, Vasil Khalidov, Marc Szafraniec, Seungeun Yi, Michaël Ramamonjisoa, et al. . , 2025.

[20] Masashi Hatano, Zhifan Zhu, Hideo Saito, and Dima Damen. The invisible EgoHand: 3D hand forecasting through EgoBody pose estimation. , 2025.

[21] Zicong Fan, Omid Taheri, Dimitrios Tzionas, Muhammed Kocabas, Manuel Kaufmann, Michael J. Black, and Otmar Hilliges. : A dataset for dexterous bimanual hand-object manipulation. In *CVPR*, 2023.

[22] Martin A. Fischler and Robert C. Bolles. Random sample consensus: A paradigm for model fitting with applications to image analysis and automated cartography. , 1981.

[23] Aditya Prakash, Richard Li, David Forsyth, and Saurabh Gupta. Bimanual 3D hand motion and articulation forecasting in everyday images. , 2025.

[24] Tilmann Gneiting and Adrian E. Raftery. Strictly proper scoring rules, prediction, and estimation. , 2007.

[25] Shreyas Hampali, Mahdi Rad, Markus Oberweger, and Vincent Lepetit. : A method for 3D annotation of hand and object poses. In *CVPR*, 2020.

[26] Yana Hasson, Gül Varol, Cordelia Schmid, and Ivan Laptev. Towards unconstrained joint hand-object reconstruction from RGB videos. In *3DV*, 2021.

[27] Prithviraj Banerjee, Sindi Shkodrani, Pierre Moulon, Shreyas Hampali, Shangchen Han, Fan Zhang, Linguang Zhang, Jade Fountain, Edward Miller, Selen Basol, Richard Newcombe, Robert Wang, Jakob Julian Engel, and Tomas Hodan. : Hand and object tracking in 3D from egocentric multi-view videos. In *CVPR*, 2025.

[28] Peter J Huber. Robust estimation of a location parameter. , 1964.

[29] Taein Kwon, Bugra Tekin, Jan Stühmer, Federica Bogo, and Marc Pollefeys. : Two hands manipulating objects for first person interaction recognition. In *ICCV*, 2021.

[30] Vincent Lepetit, Francesc Moreno-Noguer, and Pascal Fua. : An accurate O(n) solution to the PnP problem. , 2009.

[31] Jiaman Li, Alexander Clegg, Roozbeh Mottaghi, Jiajun Wu, Xavier Puig, and C. Karen Liu. Controllable human-object interaction synthesis. In *ECCV*, 2024.

[32] Muchen Li, Sammy Christen, Chengde Wan, Yujun Cai, Renjie Liao, Leonid Sigal, and Shugao Ma. : On the generalizable hand object motion generation with latent hand diffusion. In *CVPR*, 2025.

[33] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. In *ICLR*, 2023.

[34] Shaowei Liu, Subarna Tripathi, Somdeb Majumdar, and Xiaolong Wang. Joint hand motion and interaction hotspots prediction from egocentric videos. In *CVPR*, 2022.

[35] Yun Liu, Haolin Yang, Xu Si, Ling Liu, Zipeng Li, Yuxiang Zhang, Yebin Liu, and Li Yi. : Benchmarking generalizable bimanual tool-action-object understanding. In *CVPR*, 2024.

[36] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *ICLR*, 2019.

[37] Zhengqi Li, Richard Tucker, Forrester Cole, Qianqian Wang, Linyi Jin, Vickie Ye, Angjoo Kanazawa, Aleksander Holynski, and Noah Snavely. : Accurate, fast and robust structure and motion from casual dynamic videos. In *CVPR*, 2025.

[38] Ruicheng Wang, Sicheng Xu, Cassie Dai, Jianfeng Xiang, Yu Deng, Xin Tong, and Jiaolong Yang. : Unlocking accurate monocular geometry estimation for open-domain images with optimal training supervision. In *CVPR*, 2025.

[39] Christopher Clark, Jieyu Zhang, Zixian Ma, Jae Sung Park, Mohammadreza Salehi, Rohun Tripathi, Sangho Lee, Zhongzheng Ren, Chris Dongjoo Kim, Yinuo Yang, et al. : Open weights and data for vision-language models with video understanding and grounding. , 2026.

[40] Jianing Zhang, Chenhao Zheng, Yajun Yang, Max Argus, Rustin Soraki, Winson Han, Taira Anderson, Chun-Liang Li, Shuo Liu, Jiafei Duan, Zhongzheng Ren, Jieyu Zhang, and Ranjay Krishna. : Forecasting point trajectories in 3D with language instruction. , 2026.

[41] Jeongwan On, Kyeonghwan Gwak, Gunyoung Kang, Junuk Cha, Soohyun Hwang, Hyein Hwang, and Seungryul Baek. : Bimanual category-agnostic interaction reconstruction from monocular videos via 3D gaussian splatting. In *CVPR*, 2025.

[42] Lorenzo Pacchiardi, Rilwan Adewoyin, Peter Dueben, and Ritabrata Dutta. Probabilistic forecasting with generative networks via scoring rule minimization. , 2024.

[43] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *ICCV*, 2023.

[44] Romain Pic, Clément Dombry, Philippe Naveau, and Maxime Taillardat. Proper scoring rules for multivariate probabilistic forecasts based on aggregation and transformation. , 2025.

[45] Patrick Rim, Kevin Harris, Braden Copple, Shangchen Han, Xu Xie, Ivan Shugurov, Sizhe An, He Wen, Alex Wong, Tomas Hodan, and Kun He. : Capturing scenes of 3D hands and objects in the wild. In *CVPR*, 2026.

[46] Javier Romero, Dimitrios Tzionas, and Michael J Black. Embodied hands: Modeling and capturing hands and bodies together. , 2017.

[47] Nicolas Carion, Laura Gustafson, Yuan-Ting Hu, Shoubhik Debnath, Ronghang Hu, Didac Suris, Chaitanya Ryali, Kalyan Vasudev Alwala, Haitham Khedr, Andrew Huang, et al. : Segment anything with concepts. , 2025.

[48] Xingyu Chen, Fu-Jen Chu, Pierre Gleize, Kevin J Liang, Alexander Sax, Hao Tang, Weiyao Wang, Michelle Guo, Thibaut Hardin, Xiang Li, et al. : 3Dfy anything in images. , 2025.

[49] Novin Shahroudi, Mihkel Lepson, and Meelis Kull. Evaluation of trajectory distribution predictions with energy score. In *ICML*, 2024.

[50] Rustin Soraki, Homanga Bharadhwaj, Ali Farhadi, and Roozbeh Mottaghi. : Predicting future 3D object trajectories from human videos. In *ECCV*, 2026.

[51] Chaoyi Pan, Changhao Wang, Haozhi Qi, Zixi Liu, Homanga Bharadhwaj, Akash Sharma, Tingfan Wu, Guanya Shi, Jitendra Malik, and Francois Hogan. : Scalable physics-informed dexterous retargeting. In *IROS*, 2026.

[52] Neerja Thakkar, Tara Sadjadpour, Jathushan Rajasegeran, Shiry Ginosar, and Jitendra Malik. Poly-autoregressive prediction for modeling interactions. In *CVPR*, 2025.

[53] Neerja Thakkar, Shiry Ginosar, Jacob C Walker, Jitendra Malik, João Carreira, and Carl Doersch. Forecasting motion in the wild. In *ECCV*, 2026.

[54] Junyi Ma, Wentao Bao, Jingyi Xu, Guanzhong Sun, Yu Zheng, Erhang Zhang, Xieyuanli Chen, and Hesheng Wang. : Universal hand motion forecasting in egocentric views. , 2026.

[55] Jikai Wang, Qifan Zhang, Yu-Wei Chao, Bowen Wen, Xiaohu Guo, and Yu Xiang. : A capture system and dataset for 3D reconstruction and pose tracking of hand-object interaction. , 2024.

[56] Shibo Wang, Haonan He, Maria Parelli, Christoph Gebhardt, Zicong Fan, and Jie Song. : Leveraging 3D priors for accurate hand-object reconstruction from short monocular video clips. In *ICCV*, 2025.

[57] Rolandos Alexandros Potamias, Jinglei Zhang, Jiankang Deng, and Stefanos Zafeiriou. : End-to-end 3D hand localization and reconstruction in-the-wild. In *CVPR*, 2025.

[58] Sirui Xu, Zhengyuan Li, Yu-Xiong Wang, and Liang-Yan Gui. : Generating 3D human-object interactions with physics-informed diffusion. In *ICCV*, 2023.

[59] Yufei Ye, Abhinav Gupta, Kris Kitani, and Shubham Tulsiani. : Generative hand-object prior for interaction reconstruction and grasp synthesis. In *CVPR*, 2024.

[60] Yufei Ye, Yao Feng, Omid Taheri, Haiwen Feng, Shubham Tulsiani, and Michael J. Black. Predicting 4D hand trajectory from monocular videos. In *3DV*, 2026.

[61] Yufei Ye, Jiaman Li, Ryan Rong, and C. Karen Liu. : World-grounded hand-object lifted from egocentric videos. In *CVPR Findings*, 2026.

[62] Chengbo Yuan, Chuan Wen, Tong Zhang, and Yang Gao. General flow as foundation affordance for scalable robot learning. In *CoRL*, 2024.

[63] Yuanwen Yue, Damien Robert, Jianyuan Wang, Sunghwan Hong, Jan Dirk Wegner, Christian Rupprecht, and Konrad Schindler. : Lighter yet stronger point transformer. In *CVPR*, 2026.

[64] Xinyu Zhan, Lixin Yang, Yifei Zhao, Kangrui Mao, Hanlin Xu, Zenan Lin, Kailin Li, and Cewu Lu. : A dataset of bimanual hands-object manipulation in complex task completion. In *CVPR*, 2024.

[65] Yi Zhou, Connelly Barnes, Jingwan Lu, Jimei Yang, and Hao Li. On the continuity of rotation representations in neural networks. In *CVPR*, 2019.

[66] Junsheng Zhou, Jinsheng Wang, Baorui Ma, Yu-Shen Liu, Tiejun Huang, and Xinlong Wang. : Exploring unified 3D representation at scale. In *ICLR*, 2024.

.tocsupplementary

# A Model and Training Details

In this section we provide additional details on the model, losses and training from Sections 3.2,  3.3, and  4.1. Also, Tables 4 and 5 provide information on the settings and loss weights.

**Representation.** We divide each trajectory into five-second windows with a $2.5$-second stride, with the last window ending at the trajectory’s endpoint. Frames keep their timestamps and cover 5 seconds for each window, regardless of frame rate. So, a window can hold at most $150$ frames for $30$ fps recordings or about $50$ frames for $10$ fps extracted videos. We pad shorter windows (and windows from trajectories less than 5 seconds) and exclude padding and absent entities from attention and losses.

The coordinates are as described in Section 3.1, with two additional details. If the gravity direction is known, we also rotate them so that this direction points downward. When the object is unobserved at the present frame, centering uses the mean wrist position alone, and when no hand is observed there, the object alone.

**$\Delta$-codec.** We compute rotation changes by subtracting consecutive 6-D rotation vectors, including those for finger joints. Relation tokens skip this encoding and describe each frame directly. The absolute observed states of Section 3.2 are standardized and paired with a flag, $1$ when the state is observed and $0$ otherwise. Both are zero at unobserved frames. They are mapped to a vector added to the state embedding by a linear layer initialized to zero, so they have no effect at the start of training.

**Flow-matching loss.** The flow-matching loss $\mathcal{L}_{\mathrm{FM}}$ is split into six components, for hand translation, wrist rotation, finger articulation, object translation, object rotation, and hand-object relations. Each component is the squared velocity error averaged over its channels and masked frames. Hand and relation components are computed for each side and averaged over the sides with masked frames. The weights in Table 5 combine the components into a weighted mean for each window, and the loss averages these means across windows. A component with no masked frames in a window is left out of that window’s mean, and a window with no masked frames is left out entirely. This averaging prevents over-weighting windows with many masked frames and components with many channels. For losses on decoded trajectories, we estimate clean tokens as $\hat{\mathbf{x}}_1=\mathbf{x}_t+(1-t)v_\theta$ and decode them into poses.

**Architecture.** We use a $12$-block transformer with $512$-dimensional embeddings and eight attention heads, with the attention pattern and token embeddings of Section 3.2. Each token type has a two-layer MLP that embeds it and a linear layer that predicts its flow velocity. Both hands use the same layers, and so do both relation tokens. AdaLN-Zero \[43\] gives every attention and feed-forward layer the flow time and the average time between frames. Another MLP takes the three state tokens and predicts fingertip contact, defined as a fingertip-to-object distance below $5$ mm, and is trained with binary cross-entropy. Other settings are given in Table 4.

Each entity’s confidence features describe motion smoothness, stability of fingertip-to-object distances, presence in adjacent frames, and source quality. The relation token receives the confidence features of both its hand and the object. Smoothness and fingertip-distance stability are computed from neighboring frames, so close to a masked frame they can reveal the hidden pose. We therefore set them to $0.5$ within $0.1$ seconds of the entity’s masked frames. Fingertip distances depend on both the hand and the object, so for this feature we use the masked frames of both.

**Conditioning.** The scene point cloud is derived from the final frame in which all entities are observed. This is because using partially observed frames might reveal a masked entity’s pose. We then remove the hand and object pixels using their masks. We then prune background points farther than $0.5$ m from the hand-object midpoint, widening this to $1$ or $2$ m when too few points remain. We then downsample the point cloud to $4{,}096$ points with farthest-point sampling and express it in the present frame’s centered coordinates.

Each scene point has $12$ channels to pack the point’s position, surface normal, distances to the hands and object, height above the support plane, normal tilt from vertical, curvature, and log density. It also has $32$ channels of PCA-reduced DINOv3 image features \[19\]. We then use LitePT-S \[63\] (pretrained on ScanNet \[16\]) to encode the point cloud. Finally, eight learned queries pool the scene encoder’s output into eight scene tokens through two attention blocks. We train only the input layer, the output projection, and the pooling blocks while the rest of the scene encoder remains frozen during training. In $20\%$ of training windows, we zero the image features.

We also uniformly sample $10{,}000$ points from the object mesh’s surface and use a frozen Uni3D-g encoder \[66\] to encode them. A trainable projection layer then maps the encoded vector to four object-shape tokens. We also add one context token for the object’s log scale and one for each hand’s MANO shape.

| Task | Observed in training | Observed at evaluation | Training probability |
|:---|:---|:---|:---|
| Forecasting | first $K$ frames, $K\sim\mathrm{Unif}\{1,\ldots,T_v-1\}$ | first $0.5$ s | $0.19$ |
| Hands $\to$ object | hands throughout, object in the first frame | same | $0.19$ |
| Object $\to$ hands | object throughout, hands in the first frame | same | $0.19$ |
| Goal-conditioned$^{\dagger}$ | first $1$–$5$ and last $1$–$3$ frames | first and last frames | $0.19$ |
| Temporal infilling | all except one gap of $20$–$50\%$ of the window | all except the middle third | $0.19$ |
| Random blocks | all except one block per selected entity | training only | $0.05$ |

Table 3: **Observation patterns of each task.** $T_v$ is the number of valid frames. $^{\dagger}$Goal-conditioned training gives goals for all entities, only the hands, or only the object, with probabilities $0.5$, $0.25$, and $0.25$. Entities without a goal are observed only in the first frame.

**Training masks.** Table 3 lists the observed frames of each task in training and evaluation and how often each task is drawn during training. In temporal infilling, the gap length and start are drawn uniformly, and the first and last frames are always observed. For random blocks, each entity is selected independently with probability $0.5$ and gets one masked segment of random length, from one frame to all but one valid frame, at a random start. The first frame stays observed, and at least one hand or object pose is masked after it.

**Trajectory losses.** We supervise decoded wrist and object positions with squared error and decoded rotations of the wrists, object, and $15$ finger joints of each hand with $\theta^2/2$, where $\theta$ represents the angle to the reference rotation. These losses also include observed frames decoded by the $\Delta$-codec based on predicted differences, in addition to masked frames.

We also regularize smoothness and finger articulation. To improve smoothness, we penalize increases in the squared acceleration and jerk of the wrists and object over the reference within masked segments, with jerk weighted $1/30$ relative to acceleration. For finger articulation, we penalize joint-limit violations and the MANO pose prior when they exceed the reference’s. Table 4 lists the joint limits.

The fingertip-distance loss is the absolute error in fingertip-to-object distance, counted only for fingertips within $10$ cm of the object in the reference. For each hand, we evaluate it on the last frame where the hand or the object is predicted and on up to $15$ other such frames chosen at random. The attachment loss of Equation 3 applies to periods of at least two consecutive frames in which the hand touches the object in the reference. For each hand, we take up to $48$ frames spread across these periods, longest first. Its velocity term also covers steps between observed and predicted frames within a contact period.

Each energy-score term in Equation 4 is $$\begin{equation}
\mathrm{ES}(\{\hat{\mathbf{y}}_i\}_{i=1}^{M},\mathbf{y})
=\frac{1}{M}\sum_i\|\hat{\mathbf{y}}_i-\mathbf{y}\|_2
-\frac{1}{2M(M-1)}\sum_{i\ne j}\|\hat{\mathbf{y}}_i-\hat{\mathbf{y}}_j\|_2,
\end{equation}$$ where $\hat{\mathbf{y}}_i=\phi(\hat{\mathbf{X}}_i)$ and $\mathbf{y}=\phi(\mathbf{X})$ summarize a sample and the reference. Both summaries measure changes from the reference pose at the present frame, and when the hand or the object is predicted, they also include each wrist’s change relative to the object. We scale the dense summary so that its size does not depend on the number of predicted frames. Table 4 gives this scaling and how the landmark summary represents the final rotation change. We also penalize predicted objects that extend more than $10$ mm below nearby supporting surfaces, such as tabletops.

**Training.** We train for $40{,}000$ steps with AdamW \[36\] and evaluate the final checkpoint (see Table 4 for the remaining settings). We sample windows with source and label-quality weights, up-weighting windows with a left hand by up to $10\times$ to balance supervision across hands. We also use a curriculum in which extracted videos make up about $23.5\%$ of sampled windows for the first $20{,}000$ steps, then decrease linearly to $2\%$ by step $32{,}000$ and stay there, to focus the end of training on the more accurate annotated data.

For augmentation, with probability $0.5$, we rotate the hands, object, and scene collectively around the vertical axis by a Gaussian angle with standard deviation $0.35$ rad. Independently, with probability $0.5$, we also resample a $30$ fps window at $30$, $15$, or $10$ fps while maintaining the frame timestamps.

**Loss weights.** Since our losses differ greatly in scale, we use gradient norms to set their weights instead of setting them manually. Before training, we set each loss weight so it contributes a target fraction of the flow-matching gradient by measuring its gradient norm on batches from the annotated datasets. Wrist and object position, the energy score, and the support penalty keep a weight of $1$, and the contact-classifier weight rises linearly from about zero to $0.1$ over the first $5{,}000$ steps. Table 5 lists the resulting weights.

|  |  |
|:---|:---|
| **Architecture** |  |
| Transformer | $12$ blocks; width $512$; $8$ heads; feed-forward width $2048$; GELU; dropout $0.1$ |
| Parameters | $103.3$M trainable; $12.7$M frozen |
| **Training data** |  |
| Dataset sizes | Action100M $62{,}562$/$109{,}346$; TACO $4{,}089$/$6{,}267$; DexYCB $2{,}280$/$2{,}280$; OakInk2 $2{,}213$/$9{,}938$; SHOW3D $1{,}638$/$3{,}552$; HOT3D $1{,}016$/$1{,}016$; H2O $191$/$930$; HO3D $173$/$867$; HO-Cap $150$/$465$; total $74{,}312$/$134{,}661$ |
| Data splits | Grouped by recording |
| Source weighting | Sampling weight per dataset $\propto N_s^{1/4}$ at the start of training, where $N_s$ is its number of training windows |
| Label-quality weights | HOT3D, OakInk2 $3$; DexYCB, TACO, H2O, HO3D, HO-Cap $2$; SHOW3D $1.5$; Action100M $1$ |
| **Optimization** |  |
| Optimizer | AdamW, $\beta_1=0.9$, $\beta_2=0.999$, weight decay $0.01$ |
| Learning rate | Linear warmup to $10^{-4}$ over $1{,}000$ steps, then cosine decay to $10^{-5}$ at step $40{,}000$ |
| Gradient clipping | Global norm $1.0$ |
| Batch size | $512$ windows; $32$ per GPU |
| Compute | $16$ H100 GPUs; about two days |
| **Loss settings** |  |
| Finger-joint limits | Twist up to $25^\circ$ at finger bases and $15^\circ$ elsewhere; swing up to $135^\circ$ |
| Landmark rotation change | Flattened $0.3(R_{\mathrm{ref}}^\top R_{\mathrm{end}}-I)/\sqrt{2}$, where $R_{\mathrm{ref}}$ is the reference rotation at the present frame and $R_{\mathrm{end}}$ the rotation at the last predicted frame |
| Dense-summary scaling | Each position-change sequence is scaled by $\sqrt{3/n}$, where $n$ is its number of predicted frames |

Table 4: **Model and training settings.** Dataset sizes give training trajectories / five-second windows.

| **Flow matching** | **Decoded trajectory** | **Contact and samples** |  |  |  |
|:---|---:|:---|---:|:---|---:|
| Hand translation | $0.884$ | Wrist and object position | $1.0$ | Fingertip distance | $0.335$ |
| Wrist rotation | $0.738$ | Wrist and object rotation | $0.368$ | Attachment position | $0.178$ |
| Finger articulation | $1.112$ | Finger-joint rotation | $0.422$ | Attachment rotation | $0.041$ |
| Object translation | $0.730$ | Smoothness | $3.2\times10^{-4}$ | Attachment velocity | $0.121$ |
| Object rotation | $0.306$ | Joint limits | $3.35\times10^{-3}$ | Contact classifier | $0.1$ |
| Hand-object relations | $0.185$ | MANO pose prior | $5.0\times10^{-4}$ | Energy score | $1.0$ |
|  |  |  |  | Support penalty | $1.0$ |

Table 5: **Training loss weights.** The flow-matching weights combine the six components of $\mathcal{L}_{\mathrm{FM}}$, and the other weights scale the auxiliary losses.

# B Extraction Pipeline Details

## B.1 Pipeline Implementation

We describe the exported trajectories, processing steps, and quality checks for the video extraction pipeline introduced in Section 3.4.

**Exported trajectories.** Each exported trajectory contains frames sampled at approximately $10$ Hz, with their original video timestamps. It includes MANO parameters \[46\] for up to two hands, per-frame validity flags for each hand, and the rotation and translation of a reconstructed object mesh. The export also includes an estimated gravity direction when available.

**Clip selection and validation.** We take candidate clips from Action100M’s timestamped action captions \[2\]. Molmo 2 \[39\] names the manipulated object from each caption, with no predefined object list, and clips where it names none are discarded. The same model is used again, this time on the video, to determine whether a hand is interacting with any objects. In clips that pass, it checks one frame per second to find when the interaction occurs, and these times decide which frames we use to locate the object. Clips are split at detected shot boundaries, and each shot of at least $4$ seconds is processed independently.

**Hand and object estimation.** WiLoR \[57\] gives MANO hand estimates in each frame. We discard low-confidence detections and short-lived tracks, and reject the clip if no hand track remains. To find the object, we ask Molmo 2 \[39\] to point to it in a frame using the name given in the clip’s caption. We remove outlier points and require the remaining points to lie near a hand whenever one is tracked in that frame. If we can’t find the object with enough points in up to four frames, we discard the candidate clip. SAM 3 \[47\] then tracks the object mask forward and backward through the clip, starting from the accepted points.

SAM 3D \[48\] then reconstructs the object mesh from one frame, chosen to have a large object mask. Masks much larger than the adjacent frames or multi-part or oddly shaped are given lower priority. At other sampled frames, SAM 3D reuses this mesh to estimate the object’s pose and scale. We run the full reconstruction only when this fails for a frame.

**Object motion estimation.** CoTracker3 \[15\] tracks points in the object mask, and depth from MoGe \[38\] lifts them into 3D. RANSAC PnP \[22, 30\] gives initial object poses, which we refine before removing tracks with high reprojection error. Bundle adjustment then refines the poses and the points’ positions within the object together, with fixed camera poses. The Huber loss  \[28\] assesses agreement with image tracks, while additional penalties promote smooth rotations and maintain the estimated 3D shape. Rotations come from this fit and object centers from SAM 3D’s estimates. If no fit is found or if the median per-frame reprojection error is $>12$ pixels, we fall back on the rotation estimates from SAM 3D.

**Joint optimization.** We then fix the hand shape and size and jointly refine the hand and object poses. Although the object shape is fixed, we refine the object size estimated from MoGe depth with a single scale factor per clip. The objective penalizes interpenetration, fits the reprojected object to its mask, and maintains hand contact with the object. Other terms discourage abrupt motion, unnatural finger poses, and large deviations from the initial estimates. We also penalize changes in the hand’s position relative to the object and, during grasps, changes in its relative rotation.

We optimize with Adam and a cosine learning-rate schedule in stages. In the initial frames, we align the wrists and fix those poses. We then refine the wrist and object motions, followed by the finger poses, and finally all of them together. A final stage again refines the wrists and fingers in frames with low tracking confidence and poor hand-object alignment by fixing the object and pulling each finger toward its position relative to the palm in nearby reliable frames. After optimization, we correct object rotation during occlusions, remove a learned depth bias, and smooth the remaining hand jitter (Appendix B.2).

**Object scale and depth correction.** An object’s reconstruction can change size and depth across frames and still match the image mask, since a larger object farther away casts the same silhouette. We correct this when the 95th-percentile object size is at least $1.35$ times the 5th-percentile size. Each frame’s mesh is first rescaled to the clip’s median object size. Comparing its projected area with the observed mask area then gives a smooth depth correction, leaving out frames where hands cover at least half the projected object. We reject a correction with too few reliable observations or increased depth variation. Any hand in contact with the object shifts along with it, so the contact is maintained.

**Interaction intervals.** We call a frame an interaction frame when the object is visible and a tracked hand is within $5$ cm of its surface. Consecutive interaction frames form intervals, and we merge intervals separated by at most $2$ seconds. We then extend each interval by up to $0.75$ seconds on both sides to include the frames where the hand approaches the object or releases it. Frames where the estimated object pose jumps abruptly are likely reconstruction errors. We leave them out, and no interval is merged or extended across them. We export each interval as a trajectory if it lasts at least $2.5$ seconds and includes at least eight frames. Trajectories from the same clip do not overlap.

**Final pose refinement.** We adjust each trajectory’s object position so that the projected silhouette more closely resembles the observed mask. Each modification is restricted to $0.30$ m of translation and $35^\circ$ of rotation. We consider a hand to be grasping an object if it remains within $4$ cm of it for multiple consecutive frames. To maintain their relative stance throughout a grip, we adjust each frame and move the hand with the object. Next, without altering finger articulation, we smooth the hand’s rotation in relation to the object during grasps. Lastly, we relocate each hand by up to $8$ mm to minimize residual hand-object penetration.

**Gravity estimation.** We estimate gravity from a supporting surface, such as a table or the floor, in the MoGe depth maps of several trajectory frames. The surface must appear consistently across these frames and lie below the hands, the object, and most of the scene. We favor large surfaces near the interaction, especially one the object rests on. A wall can meet these conditions too, since the hands and the object are in front of it. But for a wall to be the floor, the camera would usually have to be rolled far to the side or pointed sharply upward. People rarely film their hands like that, so we reject these surfaces. There are two more cases that we skip, because in both of them we cannot tell which way is up. A surface the camera sees at a grazing angle could face up or down. A surface facing the camera squarely could be a wall in front of the camera or a table filmed from straight above. Gravity is the normal of the selected surface, pointing away from the interaction; if no surface qualifies, we leave it undetermined.

**Quality filtering.** We keep only trajectories that agree with the video. The projected object must match the outline and size of its tracked mask, and we reject trajectories in which the object changes shape or size or moves abruptly. A hand must also stay within $5$ cm of the object in at least $25\%$ of the frames. Further checks catch shot boundaries, excessive hand-object penetration, and object masks that follow the hand rather than the object. We also drop trajectories where the hand touches the object in 3D but, in the image, almost never touches its mask. Lastly, we ask Molmo 2 to point to “the object held in the hand” in several frames, and we reject the trajectory if it often returns no point or points far from our tracked mask (i.e., we are likely tracking the wrong object).

## B.2 Refinement Details

**Object rotation.** When the object is occluded for at least three consecutive frames, the grasping hand’s motion guides its rotation only when contact is stable and the camera rotates slowly. During the occlusion, the object rotates more closely with the hand, with the correction growing gradually as the occlusion begins and shrinking as it ends. We reject corrections that introduce large rotation jumps.

**Bias denoiser.** A separate denoiser learns to recover clean trajectories from simulated extraction errors. It trains on $11{,}568$ windows of $50$ frames from DexYCB and HOT3D, sampled at $10$ Hz, excluding the $129$ segments from the sequences we use to evaluate refinement. The simulated errors are designed to reproduce the observed errors in the extraction pipeline. For instance, hands and objects are positioned too near or too far from the camera, their positions are disturbed over several frames, and the object’s orientation changes gradually.

The denoiser receives the hand and object poses at each frame, including finger articulation, and predicts corrections that we add to the standardized input states. It is an eight-layer bidirectional transformer with width $384$, six attention heads, and feedforward width $1024$. We train it for $15{,}000$ steps with batch size $256$, learning rate $2\times10^{-4}$, and $500$ warmup steps. The loss is squared reconstruction error with weights of $10$ for translation, $3$ for rotation, and $1$ for finger articulation, plus a velocity term with weight $0.5$ that encourages the recovered motion to match the clean trajectory.

**Applying the correction.** On extracted trajectories, we use only part of this output: how far each hand and the object should move toward or away from the camera. We average these corrections over the trajectory and apply the same shift at each frame. To maintain their relative positions, the object and any hands in contact combine their shifts and move together. Next, we smooth each wrist’s position and rotation over three consecutive sampled frames. We do the same for the finger rotations, which we also keep within anatomical limits.

**Evaluation.** Table 6 evaluates refinement on $30$ DexYCB and $28$ HOT3D sequences. Full refinement follows the procedure described above, which keeps only the denoiser’s constant depth shift. We compare the final recipe with the raw, unrefined poses and two other refinement variants: one that applies every denoiser correction and one that takes a five-frame moving average of the raw poses. Full refinement lowers the median wrist error from $106.4$ to $88.6$ mm on DexYCB and from $191.2$ to $158.7$ mm on HOT3D. Although applying every denoiser correction reduces depth bias about as much as full refinement, it increases hand surface error on both datasets and object rotation drift on HOT3D. Moving-average smoothing slightly lowers the error on DexYCB but raises it on HOT3D.

|  | DexYCB | HOT3D |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-5 (lr)6-10 Variant | wrist | depth | surface | obj. depth | wrist | depth | surface | obj. depth | drift |
| Raw extraction | $106.4$ | $-93.5$ | $26.1$ | $-56.2$ | $191.2$ | $153.3$ | $67.4$ | $69.7$ | $30.1$ |
| All denoiser corrections | $97.6$ | $-4.3$ | $41.9$ | $-12.3$ | $162.5$ | $72.5$ | $93.6$ | $19.6$ | $43.5$ |
| Moving-average smoothing | $99.2$ | $-62.4$ | $29.1$ | $-48.6$ | $205.7$ | $173.2$ | $72.1$ | $75.7$ | $32.2$ |
| Full refinement | $88.6$ | $-4.7$ | $27.3$ | $-23.8$ | $158.7$ | $78.6$ | $70.2$ | $19.4$ | $30.1$ |

Table 6: **Refinement results.** Median errors in millimeters, except object rotation drift in degrees. Hand metrics use the right hand, and surface is the hand vertex error after aligning the wrists. Depth errors are signed and best at zero.

## B.3 Extraction Quality

We evaluate the extraction pipeline of Section 3.4 on the EPIC-Contact test set \[3\] with the authors’ released evaluator and fitted reference poses (Table 7). Unlike HOPformer, our pipeline is not trained on EPIC-Contact. It produces trajectories for $215$ of the $237$ test clips, and we score both methods on these clips. Since our trajectories are sampled at about $10$ Hz, we sample HOPformer’s predictions at the same frames for metrics that depend on frame rate. Our hand joint error is lower than HOPformer’s ($16.0$ vs. $19.7$ mm), and so is our motion deviation ($10.6$ vs. $13.8$ mm). Our contact deviation ($34.6$ vs. $20.8$ mm) and hand-object relative position error ($71.8$ vs. $64.7$ mm) are higher, reflecting the main limitation of the extracted trajectories, namely absolute depth and hand placement relative to the object.

|  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|
| Method |  |  |  |  |  |  |  |
| deviation $\downarrow$ |  |  |  |  |  |  |  |
| position $\downarrow$ |  |  |  |  |  |  |  |
| deviation $\downarrow$ | Acceleration $\downarrow$ |  |  |  |  |  |  |
| error $\downarrow$ | SR@0.05 $\uparrow$ | SR@0.1 $\uparrow$ |  |  |  |  |  |
|  | \(mm\) | \(mm\) | \(mm\) | (m/s$^2$) | \(mm\) | (%) | (%) |
| *Published results* |  |  |  |  |  |  |  |
| ArcticNet-SF \[21\] | 94.2 | 166.7 | 70.1 | 3.9 / 5.3 | 44.8 | 16.5 | 55.9 |
| JointTransformer \[1\] | 30.1 | 78.6 | 20.0 | 3.1 / 9.5 | 22.9 | 17.6 | 56.9 |
| HOPformer \[3\] | 20.7 | 65.8 | 11.4 | 2.5 / 4.1 | 19.9 | 29.8 | 69.7 |
| *Same $215$ clips, prepared inputs and ground-truth mesh* |  |  |  |  |  |  |  |
| HOPformer | 20.8 | 64.7 | 13.8 | 3.9 / 7.9 | 19.7 | 29.6 | 68.9 |
| *Same $215$ clips, video frames only* |  |  |  |  |  |  |  |
| HOPformer | **27.2** | **68.5** | 14.2 | 4.5 / 8.1 | 23.9 | 15.1 | 56.1 |
| Ours | 34.6 | 71.8 | **10.6** | **3.7** / **3.8** | **16.0** | **28.5** | **74.9** |

Table 7: **EPIC-Contact reconstruction.** Published results cover all $237$ test clips. We score the other rows on the $215$ clips our pipeline completes. Motion deviation and acceleration depend on frame rate, so we compute them for both methods at our frames, sampled at about $10$ Hz. Acceleration is given for the hand and the object. SR is the percentage of frames whose object pose error is below $5\%$ or $10\%$ of the object diameter. HOPformer is trained on EPIC-Contact and, like the other published methods, receives prepared hand crops and each clip’s ground-truth object mesh. In the last block, HOPformer instead receives only the video frames, hand crops from the WiLoR detector, and the SAM 3D mesh of the object, aligned to the template of the class it predicts, and our pipeline reconstructs the mesh from video given the object’s name. Bold marks the better result in the last block.

Table 8 repeats the comparison when every input comes from the video, as for an internet clip. HOPformer then receives hand crops from the WiLoR detector and the SAM 3D reconstruction of the object, aligned to the template of the class it predicts. On EPIC-Contact, its hand error rises from $19.7$ to $23.9$ mm and its object error from $20.6$ to $24.0$ mm, both above ours ($16.0$ and $18.3$ mm). Its object head was trained to pose its own templates, and it predicts the right class for only $60\%$ of clips and labels almost every DexYCB object a bottle. HOPformer also depends on the egocentric viewpoint. On egocentric HOT3D, its hand error is close to ours ($52.2$ vs. $55.0$ mm), but on third-person DexYCB it rises to $96.6$ mm, against $10.3$ mm for ours. The failure depends on the camera. For the camera that views the table from the side, its hand error is $117.8$ mm, compared with $41.4$ mm for a camera that looks down at about $50^\circ$, while ours stays between $9$ and $16$ mm. Our object error is also lower on both datasets ($25.5$ vs. $38.5$ mm on HOT3D and $20.7$ vs. $28.0$ mm on DexYCB).

|  | EPIC-Contact | HOT3D | DexYCB |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|
| 2-3(lr)4-5(lr)6-7 Method | Hand $\downarrow$ | Object $\downarrow$ | Hand $\downarrow$ | Object $\downarrow$ | Hand $\downarrow$ | Object $\downarrow$ |
| HOPformer | 23.9 | 24.0 | **52.2** | 38.5 | 96.6 | 28.0 |
| Ours | **15.8** | **18.3** | 55.0 | **25.5** | **10.3** | **20.7** |

Table 8: **HOPformer and our pipeline when every input comes from the video.** HOPformer receives the video frames, hand crops from the WiLoR detector, and the SAM 3D mesh of the object, aligned to the template of the class it predicts. Hand error is the $21$-joint error after aligning the wrist. Object error is the ADD-S error after aligning the object centers, as in the EPIC-Contact evaluator, which averages the distance from each point of the predicted mesh to the nearest point of the reference mesh. Errors are in millimeters, and both methods are scored on the same frames. EPIC-Contact is HOPformer’s training domain, HOT3D is also egocentric, and DexYCB is filmed from third-person views.

HOPformer is cheaper to run. On one H100, it needs about $39$ ms of GPU time per frame including hand detection, or about $9$ GPU-seconds per candidate clip, whereas our pipeline needs about $2.8$ GPU-minutes per candidate clip, or about $28{,}700$ H100-hours for the $610{,}080$ candidate clips we processed. HOPformer, however, can only pose objects from its nine EPIC-Contact classes, has no check that rejects failed reconstructions, and is accurate only near its training viewpoint, so it cannot replace our pipeline for building a corpus from arbitrary internet videos.

# C Prediction Benchmark Details

**Benchmark construction.** The $256$ annotated windows come from $168$ recordings: $36$ from DexYCB; $35$ each from HO3D, HOT3D, OakInk2, SHOW3D, and TACO; $24$ from HO-Cap; and $21$ from H2O. The $75$ internet windows come from $75$ different Action100M videos. We further refine the extracted poses to better match the video and add a new AI-assisted review using six sampled frames to increase reference accuracy. The selection process never uses model predictions or errors, and no window is hand-selected.

**How extraction error affects internet-video scores.**

We evaluate predictions on internet videos against our own extracted trajectories, so extraction errors can affect the results. Much of what Appendix B.2 reports, however, is a constant offset per clip, mostly in depth ($45$–$62\%$ of the squared position error on DexYCB, $77\%$ on HOT3D). An offset like this largely cancels. If a clip sits $10$ cm too far from the camera, the observed frames the model receives sit $10$ cm too far as well, and so does the reference. What remains drifts slowly over the clip, is also mostly in depth, and this part does affect the scores. On clips that pass our quality checks, a true motion of $50$–$150$ mm comes out $10$–$15\%$ too short, and the error in that motion is smaller across the image than in depth, with medians of $28$ versus $49$ mm for objects and $41$ versus $55$ mm for wrists.

**Trajectory scoring.** ADE uses only generated frames in which the hand or object is present, and FDE uses only windows in which the reference moves at least $50$ mm from its last observed position. Best of $20$ selects the sample with the lowest ADE summed over the predicted hands and object, and reports every metric for that sample. For samples $x_1,\dots,x_N$ and a reference $y$, the energy score is $\frac{1}{N}\sum_i\lVert x_i-y\rVert-\frac{1}{2N(N-1)}\sum_{i\neq j}\lVert x_i-x_j\rVert$, an unbiased estimate of $\mathbb{E}\lVert X-y\rVert-\frac{1}{2}\mathbb{E}\lVert X-X'\rVert$ \[24\]. It is computed on the same frames and windows as the matching ADE, FDE, or mid-gap error.

**Physical metrics.** Finger error (Table 9) is the angle between predicted and reference rotations, averaged over the $15$ finger joints of each hand. For closed object meshes, we measure how deeply hand vertices penetrate the object and the percentage of vertices inside it. Joint limits follow Table 4 and are strict, since $14.8\%$ of joint poses in the annotated references exceed them. A violation therefore counts only when the predicted joint exceeds a limit and the reference joint does not, and we report violations as a percentage of all evaluated joint poses.

**Interaction metrics.** The hand-object metrics of Table 10 use frames where the hand and object are both present and at least one of them is generated. A fingertip touches the object when it is within $10$ mm of its surface. Tip error is the fingertip position error relative to the object on frames where the reference hand touches the object, and contact F1 accepts predicted contact up to two frames earlier or later than the reference. A reference grasp is a run of at least three frames in which at least two reference fingertips touch the object. On each grasp frame, the movement error is the difference between how the predicted and reference fingertips have moved relative to the object since the grasp began, averaged over the five fingertips. The frame is held when at least two predicted fingertips touch the object and this error is at most $10$ mm, slipping when a predicted fingertip touches the object but the frame is not held, and detached when every predicted fingertip is at least $20$ mm away. Other frames are unclassified, and we report the percentage of grasp frames in each class.

Each window’s interaction score averages the $20$ samples, and the two hands when both are present. We then average windows within each task, separately for annotated data and internet videos, and unlike for the other metrics, every annotated window counts equally regardless of its dataset. Tasks count equally, and so do annotated data and internet videos. For differences between models, we estimate $95\%$ confidence intervals by resampling video segments $5{,}000$ times, using the same resampled segments for both models.

**Learned baselines.** For Table 2, we use the USST ResNet-18, ObjectForesight EPIC-DiT, and Uni-Hand SAM-3D-Body/DINOv2 checkpoints, the variant of each that scores best on this benchmark. ObjectForesight takes one step per video frame, which scores better than one step per $1/55$ s, the frame interval of its training videos. The ForeHand4D checkpoint was trained on DexYCB, HOT3D, and H2O, and the Uni-Hand checkpoints on robot demonstrations. Methods that use depth get monocular depth from Depth Anything 3 for MotionForesight and from MoGe-2 for the others, including our model. General Flow and MolmoMotion get action text for each clip, from dataset labels where available and a generic description otherwise. All predictions start from the reference at the last observed frame. To ensure a fair comparison with hand forecasting methods, we shift their predictions to start at the observed wrist, removing a constant placement offset that would otherwise dominate their error. For methods that predict 3D point trajectories, we fit a rotation and translation per frame without changing object size, and we interpolate all predictions to the reference timestamps.

# D Model Ablations

We ablate our main model with configurations that exclude specific losses, inputs, or augmentations (Tables 9 and 10). Each configuration is trained for the same number of steps and with the same optimizer settings as the main model, and we evaluate its final checkpoint as described in Appendix C.

**(a) Trajectory accuracy**

l\*4C\>C\>CCC & Hands ADE $\downarrow$ & Object ADE $\downarrow$ & Hands FDE $\downarrow$ & Object FDE $\downarrow$ & Inside (%)\
(lr)2-4 (lr)5-7 (lr)8-10 (lr)11-13 (l)14-15 Model & $N{=}1$ & $N{=}20$ & ES & $N{=}1$ & $N{=}20$ & ES & $N{=}1$ & $N{=}20$ & ES & $N{=}1$ & $N{=}20$ & ES & Hands & Object\
Main model & 86.7 & 60.2 & 49.6 & 64.9 & 42.0 & 37.5 & 128.5 & 93.3 & 74.8 & 110.3 & 76.9 & 65.1 & 82 & 79\
Losses and relation tokens\
No physical-loss group & 90.2 & 62.2 & 51.3 & 64.9 & 43.0 & 38.5 & 135.4 & 101.3 & 80.1 & 111.9 & 80.5 & 68.8 & 81 & 76\
No relation tokens & 91.2 & 62.4 & 51.1 & 67.9 & 43.7 & 39.3 & 132.7 & 98.8 & 76.4 & 113.4 & 78.8 & 67.7 & 81 & 76\
Scene conditioning and augmentation\
No scene encoder & 86.7 & 60.7 & 50.5 & 66.5 & 42.7 & 38.9 & 129.6 & 95.4 & 75.9 & 116.1 & 80.1 & 69.3 & 84 & 79\
No pose or stride augmentation & 90.2 & 62.2 & 51.2 & 67.4 & 43.3 & 39.0 & 134.5 & 102.7 & 78.7 & 115.9 & 81.2 & 69.0 & 80 & 77\

**(b) Physical quality**

l\>C\>C\>C\>C Model & Finger error ($^\circ$) $\downarrow$ & Penetration depth (mm) $\downarrow$ & Penetrating vertices (%) $\downarrow$ & Joint-limit violations (%) $\downarrow$\
Main model & 12.9 & 3.01 & 4.20 & 9.9\
Losses and relation tokens\
No physical-loss group & 12.9 & 2.98 & 3.94 & 10.2\
No relation tokens & 13.1 & 3.03 & 3.94 & 10.1\
Scene conditioning and augmentation\
No scene encoder & 12.8 & 2.93 & 4.14 & 9.9\
No pose or stride augmentation & 13.3 & 3.03 & 3.94 & 10.8\

l\*5C Model & Tip error (mm) $\downarrow$ & Contact F1 (%) $\uparrow$ & Held (%) $\uparrow$ & Slipping (%) $\downarrow$ & Detached (%) $\downarrow$\
Main model & 65.7 & 68.2 & 15.5 & 47.5 & 24.9\
Losses and relation tokens\
No physical-loss group & 72.2 & 65.3 & 14.3 & 44.5 & 29.1\
No relation tokens & 70.4 & 66.3 & 14.2 & 45.5 & 28.1\
Scene conditioning and augmentation\
No scene encoder & 67.6 & 67.3 & 15.6 & 46.6 & 26.0\
No pose or stride augmentation & 70.0 & 66.5 & 14.4 & 45.8 & 27.8\

#### Accuracy and spread of the samples.

By energy score, the main model has the lowest ADE and FDE, yielding $1$–$7\%$ lower values than the other configurations for hands and $3$–$6\%$ lower for objects. At the final position, the main model’s samples are on average $2$–$6\%$ closer to the reference for hands and $3$–$5\%$ closer for objects, while the distance between samples is about the same or smaller. Across both data sources, the reference lies inside the samples about equally often for all configurations: $80$–$84\%$ of windows for hands and $76$–$79\%$ for objects, versus an ideal of $95\%$. On annotated data, the samples are too close together, and the reference lies inside the main model’s samples more often than for the ablations without physical losses, relation tokens, or augmentation ($69\%$ versus $64$–$66\%$ for hands and $69\%$ versus $60$–$63\%$ for objects). On internet video, where every configuration comes close to the ideal, the main model’s samples are closer together and closer to the reference.

**Losses and relation tokens.** Two parts of the model are there for hand-object contact, the physical losses and the relation tokens (Section 3.2). The physical losses are the attachment, fingertip-distance, joint-limit, MANO pose prior, and support penalty terms, which supervise contact and plausibility on decoded trajectories (Section 3.3). We train one ablation without them and one without the relation tokens. The latter still has the attachment and fingertip-distance losses, so its contact is supervised. Removing either part weakens the grasp. In the main model, fingertip error during contact is $7$–$9\%$ lower, contact F1 is $68.2\%$ (versus $65.3\%$ and $66.3\%$), and $24.9\%$ of grasp frames are detached (versus $29.1\%$ and $28.1\%$; Table 10). The closer grasp costs a little. Slipping, i.e., frames where the hand touches the object without following the reference grasp, rises to $47.5\%$ (from $44.5\%$ and $45.5\%$), and the share of penetrating vertices to $4.20\%$ (from $3.94\%$), at about the same depth. The main model’s hand ADE and FDE are also $2$–$8\%$ lower in every column of Table 9.

**Scene conditioning.** Nearby surfaces and obstacles limit where an object can go, and the scene encoder tells the model about them. We also train without it, i.e., without scene geometry or DINOv3 features (the object shape is still given). The hands are barely affected, within $2\%$ on ADE and FDE, and detach about as often ($26.0\%$ versus $24.9\%$ of grasp frames). The objects are not. The main model’s object FDE is $4$–$6\%$ lower in every column of Table 9, and $7\%$ lower for a single sample on annotated data, where the references are most accurate.

**Augmentation.** We rotate the hands, object, and scene together around the vertical axis and resample windows at lower frame rates (Appendix A) so that the model does not depend on the usual orientation and frame rate of each training dataset. Without this augmentation, every ADE and FDE in Table 9 gets worse. The main model’s are $3$–$9\%$ lower, and the gap is largest for best-of-$20$ hand FDE. The ablation’s hand also detaches from the object more often ($27.8\%$ versus $24.9\%$ of grasp frames). It has the most joint-limit violations in the table ($10.8\%$ versus $9.9\%$) and the largest finger error ($13.3^\circ$ versus $12.9^\circ$).

**Interpreting the interaction scores.** Each sample is scored against a single reference, frame by frame, so a sample that follows a plausible but different hand path is penalized. The scores therefore depend on how much of the hand’s path the model has to generate. Fingertip error during contact is $26$ mm in temporal infilling and $46$ mm when the hand motion is given, but $60$–$93$ mm in the five tasks where the model generates most of the hand’s path. Table 10 averages all seven tasks. For scale, stay-put on the same frames has a fingertip error of $92$ mm and a contact F1 of $55\%$. The main model beats it on both in every task, and its overall fingertip error is $28\%$ lower.

# E Additional Model Results

This section adds energy-score checks and task-specialist comparisons to the evaluation in Section 4, following the protocol in Appendix C.

## E.1 Energy Score

Table 6 gives the numbers behind the matched-spread test of Section 4.2. With the spread of our samples, the best baseline scores lower than before, but ours is still $9$–$44\%$ lower in every column where the test applies. Paired $95\%$ confidence intervals, from resampling windows within each dataset $5{,}000$ times, exclude zero for every comparison with the best baseline in Table 1. Figure 6 shows examples.

Table 12 applies the inside test of Section 4.1 to the released methods of Table 2, at their final predicted positions. USST and MotionForesight make one prediction, so they cannot be tested. The $20$ samples of EgoH4 coincide, which is why Table 2 lists it with $N{=}1$, and those of Uni-Hand and General Flow almost never contain the reference ($0$–$4\%$ of windows). ObjectForesight contains it in $69\%$ of windows, against $78\%$ for our model. ForeHand4D and MolmoMotion contain it more often than ours, but their samples are much wider and farther from the reference (Section 4.2).

![](images/0d25cc9cc408c16a35697b3e19390f025bd80f05df263eddbe1040e9ed25e525.webp)

Figure 6: **What the energy score rewards.** Examples for Table 6. Forecast object paths of our <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>20</mn><annotation encoding="application/x-tex">20</annotation></semantics></math> samples (top) and of stay-put with noise matching their spread (bottom), in the plane of largest motion. The windows are clear cases where our score is lower, which holds in <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>65</mn><mi>%</mi></mrow><annotation encoding="application/x-tex">65\%</annotation></semantics></math> of forecasting windows with at least <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>50</mn><annotation encoding="application/x-tex">50</annotation></semantics></math> mm of object motion. Numbers are in millimeters.

| Method                 | $N$ | Inside | Apart | Error |
|:-----------------------|:---:|-------:|------:|------:|
| Hand forecasting       |     |        |       |       |
| ForeHand4D \[23\]      | 20  |    82% | 191.8 | 224.1 |
| EgoH4 \[20\]           | 20  |     0% |   0.2 | 310.2 |
| Uni-Hand \[54\]        | 20  |     0% |  11.2 | 359.8 |
| Ours                   | 20  |    76% | 125.2 | 160.5 |
| Object forecasting     |     |        |       |       |
| ObjectForesight \[50\] | 20  |    69% | 107.4 | 184.0 |
| General Flow \[62\]    | 20  |     4% |  32.4 | 215.1 |
| MolmoMotion \[40\]     | 10  |    95% | 480.4 | 422.5 |
| Ours                   | 20  |    78% | 110.3 | 146.2 |
| Ours                   | 10  |    71% | 110.0 | 146.7 |

Table 12: **Reference inside the samples.** Forecasting at the final position on the windows of Table 2, with both wrists averaged for hand methods. Ours is scored on the same windows and with the same number of samples as the methods in its group. Inside is the percentage of windows with the reference inside the samples, ideally $95\%$ for $N{=}20$ and $91\%$ for $N{=}10$. Apart is the mean distance between two samples and Error the mean distance from a sample to the reference, both in millimeters.

## E.2 Task Specialists

We train five specialists with the shared model’s architecture, data, source-sampling schedule, objective, and training budget. Four cover forecasting, hands-to-object prediction, object-to-hands prediction, and temporal infilling, and the fifth covers all three goal patterns. A specialist trains only on its assigned task family and has its own normalization statistics. Table 13 compares each one with the shared model on the tasks it trained for.

Under the energy score, the shared model is lower than the specialists in $7$ of the $12$ columns of Table 13, including every forecasting and cross-entity column ($4$–$7\%$). The temporal-infilling specialist is only $2$–$4\%$ lower. The goal specialist gains most for the entity whose final pose is not given, with a $13$–$25\%$ lower energy score. These partial-goal patterns are each about $5\%$ of the shared model’s training windows and $25\%$ of the specialist’s (Table 3). The reference lies inside the shared model’s samples more often in every column, by $2$–$22$ points.

|  | Future prediction | Hands$\to$obj. | Obj.$\to$hands | Temporal infilling | Goal, all given | Goal, hands given | Goal, object given |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2-3 (lr)4-4 (lr)5-5 (lr)6-7 (lr)8-9 (lr)10-11 (lr)12-13 Entity | object | hands | object | hands | object | hands | object | hands | object | hands | object | hands |
| Error at | end | end | end | end | middle | middle | middle | middle | end | middle | middle | end |
| Energy score of the $20$ samples |  |  |  |  |  |  |  |  |  |  |  |  |
| Specialist | 95.2 | 101.2 | 37.5 | 62.0 | **21.7** | **28.7** | 53.6 | 60.0 | **53.0** | **61.3** | 54.7 | **61.0** |
| Ours | **89.0** | **94.4** | **35.1** | **59.6** | 22.2 | 29.8 | **51.0** | **59.3** | 71.1 | 62.0 | **53.5** | 70.5 |
| Reference inside the $20$ samples (%) |  |  |  |  |  |  |  |  |  |  |  |  |
| Specialist | 73 | 73 | 58 | 59 | 78 | 78 | 81 | 77 | 80 | 77 | 82 | 83 |
| Ours | **78** | **76** | **77** | **81** | **86** | **85** | **86** | **79** | **83** | **82** | **87** | **88** |

Table 13: **Comparison with task specialists.** In each column, the specialist is the model trained only for that task, and one goal specialist covers all three goal patterns. Bold marks the better of the two models in each block. Notation follows Table 1.

# F Limitations

We extract the internet-video trajectories with pretrained models, and their mistakes end up in our training data. MoGe estimates depth from a single image, where a large object far away casts the same silhouette as a small one nearby, so the hands and object can sit at the wrong distance from the camera. Refinement fixes much of this, though not all, and extracted motions come out a bit short. WiLoR loses the fingers when the object covers them and occasionally takes a hand-shaped object for a hand. SAM 3D can flip an object’s orientation between frames, and we often fail to pose thin objects such as spoons or cables. On tripod shots, MegaSaM sometimes reports a small camera motion, which then shows up as motion of an object resting on the table. We also reject most candidate clips, many only after all these models and the per-clip optimization have run, so extracting more videos takes a lot of compute.
