---
id: meta:robojepa
title: RoboJEPA: Scaling Robotic Latent World Models
source_url: https://arxiv.org/abs/2610.10515v1
source_sha256: 78a0772ca15fd68f7970c3c6f66f3abfa89d12ff1ef345af5c5b699278d5794c
arxiv_id: 2610.10515
arxiv_version: v1
arxiv_eprint_sha256: d54d8e4924bcc96e7a075f1352bfa934d876a41a0765b2373defd3640d1a9942
arxiv_main_tex: paper.tex
---
# RoboJEPA: Scaling Robotic Latent World Models

Artem Zholus, Nicolas Beltran-Velez, Jianhao Yuan, Sarath Chandar, Tushar Nagarajan, Daniel Severo, Koustuv Sinha, Michal Drozdzal, Adriana Romero Soriano, Jeannette Bohg, Nicolas Ballas, Mahmoud Assran

2026-12-11

![](images/b452a7c6f190ed0a6084770dc7f8131b877926bdd1d7e70acfbb35e69740584c.webp)

Figure 1: **RoboJEPA scales predictably from offline prediction to real-robot control.** *Left*: the world model’s forward-prediction ($\ell_1$) error, averaged over the DROID and RoboCasa held-out sets, follows a scaling law in training compute. *Middle*: downstream planning success in RoboCasa improves predictably with compute across tasks of increasing difficulty. *Right*: on the real Franka robot, the success rate improves with model size across Grasp, Object Lift, and Pick and Place. **Actions are sampled from a uniform distribution and prioritized using the World Model during planning.**

# 1 Introduction

![](images/cd3582ebec8736a1ca5b3cd3f27387f61610454aa398bd0e2fa62461e39b9fe0.webp)

Figure 2: **World-model imagination improves with scale.** Decoded imagination rollouts on an AgiBot episode for RoboJEPA at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.3</mn><annotation encoding="application/x-tex">0.3</annotation></semantics></math>B, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2</mn><annotation encoding="application/x-tex">2</annotation></semantics></math>B, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8</mn><annotation encoding="application/x-tex">8</annotation></semantics></math>B parameters, compared against the ground-truth (GT) video (bottom row). Each row shows the same rollout sampled at equal-time steps; larger models track the true dynamics and preserve object and contact detail markedly better . All world models share the same encoder (V-JEPA 2.1-G) and decoder.

Scaling has been one of the primary engines of recent progress in artificial intelligence. What makes scaling particularly actionable is *predictability*: empirical scaling laws relate a model’s loss to the amount of data, parameters, and compute used to train it, so that the return on an additional order of magnitude of compute can be forecast before it is spent \[55, 47\]. This predictability turns scaling from a gamble into a science, it tells practitioners how large a model to train for a given budget, how much data to pair it with, and when returns will diminish. Scaling laws of this kind have been established across language models \[55, 47\], generative modeling of images, video, and other modalities \[44\], or semantic classification of images \[97\]. Comparatively little is known about whether, and how, the same scaling predictability holds for models of the physical world.

We study this question for *world models* in robotics. A world model is a learned model of environment dynamics that an agent can roll out to imagine future states and plan \[35, 39\]. We focus on latent world models that predict and plan in a latent representation space \[37, 58, 7\]. Latent world models have shown the ability to plan toward goals specified at test time without the need of a task-specific policy \[7\]. Previous latent world models are typically trained at a single scale, and how their quality changes with data, parameters, and compute has not been characterized \[7, 40, 99\]. Other studies, focusing on scaling, either target generative video and interactive-environment models outside of robot control \[15, 34, 49\], or scale *policies* rather than world models \[59, 83, 3\]. In contrast, our goal is to establish scaling laws for latent world models. This matters particularly in robotics, where high-quality interaction data is scarce and computationally expensive to collect: knowing which capabilities a world model will have at a given training-compute budget lets practitioners decide whether to invest in a larger model, more demonstrations, or more compute, and reveals when a data budget has been saturated.

To this end, this work introduces **RoboJEPA**, a family of action-conditioned latent joint-embedding predictive world models. We keep the training recipe deliberatly simple to focus on the scaling behavior. **RoboJEPA** is a feed-forward transformer that predicts the next latent state deterministically in a single forward pass. It is trained with a plain $\ell_1$ regression loss in the frozen encoder’s latent space. **RoboJEPA** operates in the representation space of a frozen V-JEPA 2.1 encoder \[7, 66\] and is trained on a unified mixture of 23 public manipulation datasets spanning 12 embodiments and 26 different action spaces. We study model scaling of the *world model*, ranging parameter count from 22M up to 8B, while holding the representation encoder fixed, so our laws characterize how a plannable dynamics model scales on top of a shared representation. We build scaling laws estimating the compute-efficient frontier of the forward-prediction evaluation loss as a function of the training compute \[55, 75\].

Our central finding is that robotic world-model quality scales predictably with compute. First, the latent forward-prediction loss on out-of-distribution data follows a scaling law $L(C)=A\,C^{\alpha-\gamma \ln C}+E$, where $C$ is the training compute, $E$ is the irreducible loss, and $A,\alpha,\gamma$ are scaling-law parameters that we estimate alongside $E$. This holds on both real-robot holdout (DROID \[56\]) data and simulated holdout (RoboCasa \[69\]) data. Second, this improvement on the offline data transfers to downstream planning performance on a robot: on a suite of RoboCasa planning tasks, downstream success improves predictably with training compute, so that a world model’s latent forward-prediction loss is a strong predictor of its online planning performance. For example, only models trained with more than $10^{22}$ FLOPs of training compute (at sizes 2B, 4B, and 8B) can solve object-interaction tasks in RoboCasa via non-greedy planning, while smaller models trained with less compute cannot (see Figure 9).

We deploy RoboJEPA on real and simulated robots, planning toward a single goal image that defines the final state of the environment. Across two robot platforms, we perform planning in over $50{,}000$ evaluation episodes. We keep the planning hyperparameters fixed for each robot, varying only the planning horizon for harder tasks. We perform planning on a set of real world manipulation tasks that include grasping, lifting, and pick-and-place. In simulation, our planning spans tasks of increasing difficulty from reaching to object pushing. We observe an improvement trend in the success rate on the real robot as we increase the model size. Qualitatively, we also observe that the behavior of the planning policies changes as the model grows: for example, in object-manipulation tasks, only models with 2B parameters or more keep the gripper closed after grasping to complete the task, while smaller models often accidentally open it, dropping the object.

Finally, to support open research and reproducibility, we release all model checkpoints together with the training and robot-deployment code. To the best of our knowledge, this is the first work to establish compute-optimal scaling laws for action-conditioned robotic world models trained on large-scale, multi-embodiment real robot data, and the first scaling law for JEPA with verified extrapolation. We also train the largest JEPA *predictor* to date, at 8B parameters.

# 2 Method and Data

To study the scaling behavior of robotic world models, we require a model family that scales with training compute. To this end we introduce RoboJEPA, a family of action-conditioned latent world models . The goal of RoboJEPA models is to predict how the latent features of a scene will evolve under the robot’s actions. Formally, at timestep $t$, given a history of past visual features $z_{\le t}$ (where $z_t$ is the latent encoding of a given visual input $x_t$), proprioceptive states $s_{\le t}$, and actions $a_{\le t}$, our models are functions $g_\theta$ that deterministically predict the features of the next frame in one neural network forward pass: $$\begin{equation}
  \hat{z}_{t+1} \;=\; g_\theta\big([z_{\le t}],\, a_{\le t},\, s_{\le t}\big).
\end{equation}$$ Actions are either state deltas, i.e. $s_{t+1}=s_t+a_t$, or absolute robot commands, in which case $s_t=0$. Feeding predictions back as inputs lets us roll the model out autoregressively over future actions, e.g. $$\begin{equation}
  \hat{z}_{t+2} \;=\; g_\theta\big([z_{\le t}, \hat{z}_{t+1}],\, a_{\le t+1},\, s_{\le t+1}\big), \quad
  \hat{z}_{t+3} \;=\; g_\theta\big([z_{\le t}, \hat{z}_{t+1}, \hat{z}_{t+2}],\, a_{\le t+2},\, s_{\le t+2}\big), \quad \dots
\end{equation}$$ This allows us to autoregressively roll out the world model to predict the effect of a sequence of actions on the latent features of the scene, and consequently to *plan*.

Planning in RoboJEPA is specified by a goal image encoded once into goal features $z_g$, and at every timestep $t$ we search for the $H$-step action sequence whose imagined latent rollout comes closest to the goal: $$\begin{equation}
  a^{\star}_{t:t+H-1} \;=\; \arg\min_{a_{t:t+H-1}}\; \big\lVert \hat{z}_{t+H}(a_{t:t+H-1}) - z_g \big\rVert_1,
\end{equation}$$ where $\hat{z}_{t+H}$ is obtained by rolling $g_\theta$ forward $H$ steps from the current context under the action sequence $a_{t:t+H-1}$. We optimize Equation 3 with the cross-entropy method (a concrete instance is given in Section 2.2 and Section 11).

The rest of this section describes the design and training of this family of world models and how to use them for planning, with the goal of subsequently studying their scaling behavior.

## 2.1 RoboJEPA Architecture

![](images/fb8aa1d294c91383904b8cd7e4b8bb1caa1a538136b9fc668e32a860210b0712.webp)

Figure 3: RoboJEPA training. The frozen V-JEPA 2.1 encoder <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>f</mi><annotation encoding="application/x-tex">f</annotation></semantics></math> [66] maps the input multiview frames <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>x</mi><mi>t</mi><mrow><mo stretchy="false" form="prefix">(</mo><mn>1</mn><mo>:</mo><mi>V</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><annotation encoding="application/x-tex">x_t^{(1:V)}</annotation></semantics></math> to a grid of features. The predictor <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>g</mi><mi>θ</mi></msub><annotation encoding="application/x-tex">g_\theta</annotation></semantics></math> consumes per-step sequences of multiview visual (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msubsup><mi>z</mi><mi>t</mi><mrow><mo stretchy="false" form="prefix">(</mo><mn>1</mn><mo>:</mo><mi>V</mi><mo stretchy="false" form="postfix">)</mo></mrow></msubsup><annotation encoding="application/x-tex">z_t^{(1:V)}</annotation></semantics></math>), action (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>a</mi><mi>t</mi></msub><annotation encoding="application/x-tex">a_t</annotation></semantics></math>) and proprioceptive state (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>s</mi><mi>t</mi></msub><annotation encoding="application/x-tex">s_t</annotation></semantics></math>) tokens, conditioned on view and embodiment identifiers, and predicts the next-step features <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mover><mi>z</mi><mo accent="true">̂</mo></mover><mrow><mi>t</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">\hat z_{t+1}</annotation></semantics></math>. Training minimises two losses: **(left) the teacher-forcing loss**, the per-token <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>1</mn></msub><annotation encoding="application/x-tex">\ell_1</annotation></semantics></math> distance between predicted features and the next-step features from the encoder (Equation 5); and **(right) the rollout loss**, which attempts to predict the same target sequence as the teacher-forcing loss, but given fewer input frames. The model is given the full training sequence of actions but only a prefix of the encoded features, and predicts the remaining features autoregressively, with a KV-cache. This way the model learns to make accurate long term predictions.

The family of RoboJEPA world models builds on the action-conditioned recipe of V-JEPA 2 \[7\] and V-JEPA 2.1 \[66\]. This subsection introduces the architecture of the RoboJEPA predictor. The full list of differences between RoboJEPA and V-JEPA 2-AC is summarised in Table 4 and detailed in Section 6.

Scaling world models across robot datasets is challenging because each dataset comes with a different number of camera views, proprioceptive state size, and controller type and frequency. Therefore, we aim to build a world model architecture that can work with any combination of views, controller type, and proprioceptive information. At each timestep $t$, a frozen V-JEPA 2.1-G encoder maps up to $V$ simultaneous camera views at resolution $H \times W$, each spanning $T$ frames, denoted $x_t^{(1:V)} = (x_t^{(1)}, \dots, x_t^{(V)})$, to the latent features $z_t^{(1:V)} = (z_t^{(1)}, \dots, z_t^{(V)})$, where each $z_t^{(v)}$ is an $H_p \times W_p$ grid of $D_e$-dimensional patch embeddings with $D_e = 1664$ and $H_p = H/16$, $W_p = W/16$. We use V-JEPA 2.1 as the encoder because early in the work we found that it leads to successful and predictable scaling of the world model, whereas V-JEPA 2 does not (we hypothesize why in Appendix 16). Alongside these features, each timestep provides the action $a_t \in \mathbb{R}^{d_a}$ and proprioceptive state $s_t \in \mathbb{R}^{d_s}$, while each input is associated with a robot type operating in a particular action space, identified by the *robot id* $e \in \mathcal{E}$, and a per-view camera type $c^{(v)} \in \mathcal{C}$. Here, $\mathcal{E}$ and $\mathcal{C}$ are finite sets of known robot ids and camera types. Next we describe how we tokenize inputs, and the world model architecture.

| Dataset group | Episodes | Video hours | Action hours | Embodiments |
|:---|---:|---:|---:|:---|
| DROID \[56\] | 92k | 414 | 138 | Franka |
| Roboset \[10\] | 73k | 1244 | 380 | Franka (Roboset) |
| RoboMind \[94\] | 35.3k | 276 | 98 | Franka, AgileX |
| LeRobot \[18\] | 21.5k | 182 | 93 | SO-101 |
| RoboCasa365 \[69\] | 32k | 482 | 482 | Franka + Omron (sim) |
| 1X \[1\] | 23.5k | 90 | 90 | 1X humanoid |
| AgiBot World \[2\] | 167.5k | 8036 | 2734 | AgiBot dual-arm, humanoid |
| Open-X Embodiment \[73\][^1] | 2.4265M | 4298 | 2677 | 8 platforms |
| **Total** | **2.8713M** | **15,022** | **6,692** | 12 platforms / 26 ids |

Table 1: Compressed view of the $23$-dataset, $26$-action-space mixture. Video hours sum the durations of all recorded videos. Action hours measure the total duration of teleoperation or policy execution, counted once regardless of the number of cameras. The per-dataset breakdown with resolutions and source FPS is in Table 7; sampling weights are in Table 8; and semantic-camera mappings are in Table 9. We report dataset sizes that we were able to collect and verify, which may be smaller than those reported in the original papers.

**Tokenization.** We encode each modality separately and interleave the results into a single flat sequence. We refer to these encoded multimodal vectors as tokens. The motivation of our tokenization scheme is to let the model learn all temporal dependencies only from a structured sequence of tokens. To tokenize each $z_t^{(v)}$, we project each patch from $D_e$ to the world-model width $D$ with a single linear layer, giving a visual token tensor of shape $[T, V, H_p, W_p, D]$. Actions and proprioceptive states are mapped to $D$ by linear encoders (specific to robot id) applied to $a_t$ and $s_t$.

We interleave these tokens by timestep, $$\begin{equation}
\big(z_1^{(1{:}V)},\,a_1,\,s_1\big),\;\big(z_2^{(1{:}V)},\,a_2,\,s_2\big),\;\dots,\;
\big(z_T^{(1{:}V)},\,a_T,\,s_T\big),
\end{equation}$$ so that each timestep contributes $V H_p W_p$ visual tokens followed by one action and one state token. Beyond this ordering we impose no structure: the model consumes a flat sequence and recovers spatio-temporal and view structure from the position encodings and external conditioning information, such as the robot id and view type.

**World Model Architecture.** RoboJEPA performs the next embedding prediction via a deterministic model. RoboJEPA uses the vision transformer \[29\] as the backbone and we parameterize the prediction such that each spatial input token of $z_{t}^{(1:V)}$ predicts the corresponding spatial token of $z_{t+1}^{(1:V)}$. We use the frame-level causal attention mask so that queries that correspond to timestep $t$ have only access to keys and values at step $t$ or earlier. The model stacks $L$ blocks that form a standard residual stream of ViT. The architecture of each block follows the standard recipe for modern variants of ViTs: we use pre-normalization, Rotary Position Encoding \[87\], RMSNorm normalization \[98\], GELU feed-forward block \[43\], and QK-normalization \[27\]. We found QK-normalization to be of particular importance for training stability when scaling the dataset size and the model size.

**Factorized RoPE and view conditioning.** The spatio-temporal position information is supplied by a multi-axis Rotary Position Embedding \[87\] that splits each head’s channels into *four* equal sub-blocks of width $d_h/4$, one for each of the four axes $(t,i,j,v)$ for time, height, width, and view, where $d_h$ is the head dimension. Our version of RoPE rotates each independently by its own per-axis frequency (Section 6.1). Action and state tokens have a temporal index but no spatial index, i.e. the 4D index of the action $a_t$ would be $(t,0,0,0)$. We combine this 4D RoPE with a per-layer learnable view bias applied after RoPE. The idea is that the 4D RoPE informs the model that tokens belong to different views, while the view bias informs the model which content each view holds (e.g. left camera, wrist camera; Section 6.2). This allows us to randomize the order of views and at the same time provide the information which views the model works with.

**Attention pattern.** We use joint space-time-view attention and do not factorize it, meaning that each token can have access to potentially all other tokens in the space-time-view sequence, unless restricted by the attention mask. However, using no mask would allow past token activations access future information that they need to predict. For example, token activations of $z_t$ will have access to tokens of $z_{t+1}$ in self-attention. Therefore, we use a *timestep-causal* mask \[7, 79, 74\]. That is, a query associated with timestep $t$ has access to keys only at timestep $t$ or less. This includes attention queries and keys associated with different views, actions, and states. In addition to that, we make the attention *local* by letting queries only access keys that are at most $8$ timesteps in the past \[7, 79, 74\]. This design helps the model extrapolate to predicting longer sequences of embeddings because no query will ever attend to a history longer than the model was trained on, including during long autoregressive prediction. For implementation details on the attention masking, see Section 6.3.

**Outputs.** After feeding the entire sequence of tokens through the backbone, we project tokens that correspond to $z^{(1:V)}_{1:T}$ back to the encoder space. We map the output from $D$ dimensions to $D_e$ dimensions and apply layer normalisation. The idea is that since both input and output features are normalized, this strenghtens the learning signal and lowers the gap between the training and the autoregressive generation. We do not use any learnable modules to predict states and we simply compute the proprioceptive state $s_t$ either through integration, i.e. $s_{t+1}=s_t+a_t$, or $s_t=0$ (for example when working with commanded actions with non-trivial robot dynamics).

**Training objective.** We train the world model to predict the next embedding and, to minimize exposure bias, we additionally train it on its own outputs over potentially long horizons. Our objective therefore has two loss components. The first component trains the model to predict every next embedding along a sequence of encoded multiview frames. The second component uses the same objective, but the model is given only a prefix of fewer encoded frames (but the entire sequence of actions); it then predicts the missing embeddings autoregressively (Equation 1 and Equation 2) and is trained on them with the same objective. We use a key-value cache to speed up this autoregressive prediction (Section 2.2 and Section 13). While the first loss component ensures that the model predicts the representations of a fixed encoder, the second makes the world model robust to its own errors and suppresses error accumulation. Both components use the same per-token $\ell_1$ objective, and the total loss is their average: $$\begin{equation}
\mathcal{L}_{\mathrm{TF}} = \sum_{t,v} \big\lVert \textcolor{tfpred}{\boldsymbol{\hat z}_{t+1}^{(v)}} - z_{t+1}^{(v)} \big\rVert_1,
\quad
\mathcal{L}_{\mathrm{AR}} = \sum_{t,v} \big\lVert \textcolor{arpred}{\boldsymbol{\tilde z}_{t+1}^{(v)}} - z_{t+1}^{(v)} \big\rVert_1,
\quad
\mathcal{L} = \tfrac{1}{2}\mathcal{L}_{\mathrm{TF}} + \tfrac{1}{2}\mathcal{L}_{\mathrm{AR}},
\end{equation}$$ where $\textcolor{tfpred}{\boldsymbol{\hat z}_{t+1}^{(v)}}$ is the teacher-forced one-step prediction and $\textcolor{arpred}{\boldsymbol{\tilde z}_{t+1}^{(v)}}$ is the autoregressive prediction rolled out from a shorter prefix, both compared against the encoder feature $z_{t+1}^{(v)}$. The full form of the loss (with the per-frame mask and patch normalization), the rollout schedule, and the optimizer are described in Section 2.2 and Section 8.

## 2.2 Data, Training and Inference

**Data.** Training a world model that generalizes across robot embodiments and scenes requires both scale and diversity. We assemble $23$ public manipulation datasets spanning $12$ robot platforms—single- and dual-arm robots and humanoids—across real and simulated data. The compiled dataset contains $15{,}022$ hours of video, including $6{,}692$ hours synchronized with actions; some demonstrations are recorded from multiple cameras. Some platforms record with only one camera (e.g. most of Open-X Embodiment data), whereas others use two or three cameras (e.g. DROID and RoboSet). In addition, the datasets were collected with different robot action spaces, camera poses, sensor resolutions, and frame rates. Therefore, to build a data-scalable world model, we unify our training datasets and formulate the architecture and training recipe to be general enough to work with any robotic dataset. Table 1 summarizes the mixture, and Section 7 provides further details about its action spaces, unification, and sampling.

![](images/fa5735a2145ecb1e60d2404a93368b7ab8edfbe6cb626c5a98c6fecd42c9abfe.webp)

Figure 4: **Two-view imagination scales in simulation.** First <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>60</mn><annotation encoding="application/x-tex">60</annotation></semantics></math> s of a RoboCasa rollout (two agent-view cameras, stacked within each cell) imagined by RoboJEPA at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.3</mn><annotation encoding="application/x-tex">0.3</annotation></semantics></math>B, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2</mn><annotation encoding="application/x-tex">2</annotation></semantics></math>B, and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>8</mn><annotation encoding="application/x-tex">8</annotation></semantics></math>B parameters. Larger models keep the two views mutually consistent and preserve manipulation detail markedly deeper into the rollout. All world models share the same encoder (V-JEPA 2.1-G) and decoder.

**Training.** We train a series of RoboJEPA models that range in size from $22$M to $8$B parameters and in training compute from $2{\times}10^{19}$ to $9.5{\times}10^{22}$ FLOPs. For all models, we use AdamW \[61\] with a weight decay of $0.1$ and global gradient-norm clipping at $1.0$. We linearly warm up the learning rate, hold it constant at a peak of $5\times10^{-5}$ for most of training, and then linearly decay it to zero over a short cooldown phase at the end \[50\]. This allows us to overlap the flat learning-rate stage across models trained with different amounts of compute: we run the flat stage only once and perform learning-rate annealing from intermediate checkpoints. For the detailed description of the training configuration and hyperparameters, please refer to Appendix 8.

The training recipe of RoboJEPA is designed to facilitate scaling the model on as much data as is available, which requires training on many heterogeneous robotic datasets at once. A central issue with such heterogeneous data is that some datasets supply only a single view while others provide multiple views, often at different resolutions. We therefore train the model to work with a variable number of views and a variable resolution. To achieve this, we partition the GPUs into groups, where all GPUs within a group work with the same number of views and the same resolution. In practice this often leads to imbalanced step times across groups, which is why we balance these times by using different batch sizes for different groups. Our initial scaling-law experiments were done at a resolution of $240\times 320$ with only two GPU groups: one working with single-view data and the other with dual-view data. However, eventually we found it beneficial to include high-resolution GPU groups, resulting in four groups: single-view low-resolution ($240\times 320$), dual-view low-resolution, single-view high-resolution ($480\times 640$), and dual-view high-resolution. We describe the GPU grouping and batch-size balancing in detail in Section 8.1 and Section 8.2.

![](images/cae99e081ff65b5697c98915e27847b1e96b86f66584eb4aafbb589309c3da95.webp)

Figure 5a: DROID holdout (real Franka, unseen scenes).

![](images/27d56761709b3370d2a71baeef0756edecff7a7c4e121e801692b50b033c15c8.webp)

Figure 5b: RoboCasa target scenes (simulation).

Figure 5: **World-model scaling laws.** Out-of-distribution forward-prediction <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>L</mi><mn>1</mn></msub><annotation encoding="application/x-tex">L_1</annotation></semantics></math> error versus training compute for RoboJEPA models from 22M to 8B parameters (color), evaluated on a real-robot DROID holdout and simulated RoboCasa scenes. The compute-optimal frontier (lower envelope) follows the second-order power law <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo stretchy="false" form="prefix">(</mo><mi>C</mi><mo stretchy="false" form="postfix">)</mo><mo>=</mo><mi>E</mi><mo>+</mo><mi>A</mi><mspace width="0.167em"></mspace><msup><mi>C</mi><mrow><mi>α</mi><mo>−</mo><mi>γ</mi><mrow><mi mathvariant="normal">ln</mi><mo>&#8289;</mo></mrow><mi>C</mi></mrow></msup></mrow><annotation encoding="application/x-tex">L(C){=}E{+}A\,C^{\alpha-\gamma\ln C}</annotation></semantics></math> (dashed).

**Inference and Planning.** RoboJEPA performs planning by predicting the future in the latent space and searching over the action sequence that brings that future to the desired goal. We employ receding-horizon CEM \[81, 26\] as our planning algorithm with image goals; importantly, we use only a single image goal that represents the final state of the task, and we do not use subgoals. Notably, we run all planning with the same set of hyperparameters across embodiments and tasks. This process requires running thousands of forward passes of the world model, which is prohibitively expensive if the full history is recomputed every step. Therefore, we employ a rolling KV-cache that reuses the keys and values of past steps in self-attention. This way, at every step the model only processes a single frame, action, and proprioceptive vector, while the past information is provided by the cache (see Section 13). Additionally, we employ PyTorch compilation to further speed up inference. However, in the typical planning scenario we need to run compiled inference during planning on the real robot, and since first-time compilation is time-consuming, running planning with compilation can become prohibitively slow in practice. This is why we build a simple inference engine that precompiles the inference computation and saves it to disk, and at planning time simply loads it back (see Section 14.2). Finally, since CEM planning is heavily parallelizable, we connect the robot directly to the GPU cluster and run the planning on multiple GPUs. This way, we make the planning fast enough to be practical: while it is not real-time, it takes only several seconds to perform a multi-step planning even for an $8$B model.

## 2.3 Diffusion Decoder

To qualitatively understand the capabilities of our world models, we train a diffusion decoder that produces pixel outputs from the predicted features; its goal is to visualize the forward predictions of the world model. The decoder is a diffusion model \[46, 86\] that denoises the continuous video tokens of the Cosmos tokenizer \[72\][^2] spatially conditioned on the V-JEPA 2.1 features. The purpose of using a generative model here is that the decoder does not merely convert the V-JEPA features into Cosmos tokens, but also imagines unseen motion. During the training of the decoder, we compute V-JEPA features with a frame skip of $4$ frames, whereas the Cosmos tokens compress the same frames without any frame skip. As a result, the Cosmos tokens contain more information than the original V-JEPA feature frames, and this extra information — precisely, the $3$ RGB frames between consecutive frames encoded by the V-JEPA encoder — must be generated. With such a decoder, we can run forward prediction with the world model at, for example, $5$ Hz actions, producing latent features at the same rate, and then use the decoder to expand them into an RGB stream at $20$ FPS that covers exactly the same motion. Full architecture, training, and sampling details are in Section 9.

# 3 Experiments

## 3.1 World Model Scaling Laws

Our goal is to empirically find the concrete functional form of the scaling law that allows us to extrapolate predictions about the performance of the RoboJEPA model trained at larger scales. We consider four candidate functional forms. First, the standard power law $L(C)=E+A\,C^{\alpha}$ \[44\], whose exponent $\alpha$ is constant. Second, a generalization whose exponent itself changes linearly with compute, $L(C)=E+A\,C^{\alpha-\gamma\ln C}$; we refer to the former as a *first-order* and to the latter as a *second-order* power law[^3]. Finally, the Broken \[16\] and Unified \[17\] Neural Scaling Laws. Here, $C$ is the total training compute (in FLOPs) and $L(C)$ is the world model’s forward-prediction error, i.e. the per-token $\ell_1$ distance between the predicted and the encoder features, averaged over a $9$-step latent rollout on held-out data. Among these four forms, we find that RoboJEPA predictably follows the second-order power law.

**Setup.** We evaluate each model trained at each compute budget by its forward-prediction $L_1$ error, $L(C)$, on held-out data. Importantly, this is the same per-token $L_1$ objective the model is trained on and that the planner minimizes at deployment (Equation 5). We report $L(C)$ on two embodiments, a DROID holdout dataset collected on a real robot and a simulated RoboCasa suite. Evaluation is always on scenes unseen during training, always uses two views: one side camera (left or right) and one wrist camera, and predicts nine future steps from an initial observation under the recorded action sequence, giving a ten-step sequence in total. Further evaluation details are provided in Section 15. For each model at each training duration we compute the total training compute $C$ exactly, by counting the FLOPs of every operation in one training step and multiplying by the number of steps taken across all stages. We plot the prediction error for every model and training duration against its total training compute. At each compute budget, we retain the lowest error across model sizes. These best-achievable errors form the compute-optimal frontier as a function of the training compute. Finally, we fit each candidate curve to the frontier points of the smaller models (22M–2B) and select as our scaling law the one that best extrapolates to the held-out 4B and 8B models.

|  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|
| Parametric Curve | Curve parameters |  |  |  |
| (4B and 8B), $\times 10^{-3}$ |  |  |  |  |
| 2-3 (lr)4-5 | DROID | RoboCasa | DROID | RoboCasa |
| $L(C) = E + A\,C^{\alpha}$ | $E{=}0.182,\ A{=}108.8,\ \alpha{=}{-}0.151$ | $E{=}0.075,\ A{=}23.2,\ \alpha{=}{-}0.103$ | $2.0$ | $3.7$ |
| $L(C) = E + A\,C^{\alpha - \gamma \ln C}$ |  |  |  |  |
| $\alpha{=}1.91,\ \gamma{=}0.02308$ |  |  |  |  |
| $\alpha{=}1.761,\ \gamma{=}0.02105$ | $\mathbf{0.6}$ | $\mathbf{1.4}$ |  |  |
| BNSL \[16\], $n{=}1$ | Section 15.1 | $1.0$ | $1.8$ |  |
| UNSL \[17\], $n{=}1$ | Section 15.2 | $1.4$ | $5.7$ |  |

Table 2: Variants of parametric curves as scaling-law candidates for the $L_1$ rollout error of RoboJEPA world models. Curve fits use models sized $22$M–$2$B parameters; we report held-out extrapolation error at 4B and 8B for DROID and RoboCasa. The BNSL and UNSL functional forms and their fitted parameter values are in Section 15.

**Results.** Table 2 compares the four candidate curves by how well a fit on the smaller models (22M–2B) extrapolates to the held-out 4B and 8B models. The second-order power law extrapolates best, with a held-out error of $0.6$ and $1.4\times10^{-3}$ on DROID and RoboCasa respectively, roughly $2$–$3\times$ lower than the standard power law ($2.0$ and $3.7\times10^{-3}$) and below both BNSL and UNSL. We therefore adopt it as our scaling law. Figure 5 plots the forward-prediction error against training compute for all models. The lower envelope across model sizes forms the compute-optimal frontier, and no model size lies on the frontier entirely. In addition, Figure 5 plots the scaling law computed on all models as the dashed line. Interestingly, the two best candidates, the second-order law and BNSL, estimate nearly the same irreducible error, $\approx 0.2$ on DROID and $\approx 0.17$ on RoboCasa, indicating that RoboJEPA is close to saturation on both evaluations under its current training and data budget.

## 3.2 Downstream Planning Scaling

![](images/079f74f8eab5d5a35ec26c1767224cdb5986fcf1e60b88b07cb604433296d858.webp)

Figure 6a: The normalized return for the pose reach task in RoboCasa environment evaluated in unseen kitchens.

![](images/d7831d7b90b26cc3f15394254da359a7769c10c32cb4d4a05aa37015b6fec199.webp)

Figure 6b: The normalized return for the task of pose reach while holding an object.

Figure 6: Downstream planning success scales with training compute. Median success rate on the reach task versus total training compute, following a power-law fit.

Having identified an improvement trend in offline performance of world models, we hypothesize that this improvement translates to the world model’s physical understanding of the new environment in which it operates. For example, is the action conditioning accurately mapped to the correct movements of the robot in the representation space? Are the grasping and object interaction actions correctly represented by the world model in response to incoming action? We test this hypothesis via online planning with image goals. Section 3.1 introduced the predictable improvement in offline forward-prediction, and we verify that this improvement translates into a better success rate.

To test this hypothesis, we build a set of interactive environments on top of RoboCasa 365 \[69\], each isolating one basic capability, and test whether more training compute improves it. In this section we focus on *greedy* tasks, which can be solved by one-step planning where simply moving toward the goal at every step is enough. (i) *3D understanding* (pose reaching): reach a target end-effector pose in as few steps as possible. (ii) *Object understanding* (pose reaching while holding an object): reach a target pose while holding a grasped object, so the planner must additionally search over gripper actions to avoid dropping it. Harder tasks that require non-greedy, longer-horizon planning — such as moving around an obstacle or pushing an object to a target — are studied in Section 3.3. Full environment and reward details are in Section 12.4.

We use the same range of RoboJEPA checkpoints as in Section 3.1 and run each of them in our RoboCasa environments with closed-loop planning \[64\], where the model re-plans toward the goal image after every executed action (full protocol in Section 12.4). Figure 6 shows the evaluation results, measured by the simulator’s normalized cumulative reward on the performed trajectory (Section 12.4). Just like with the offline performance, we see a clear improvement trend of the downstream performance as we scale the training compute. For both tasks, models form a clear performance frontier, with larger models surpassing smaller ones as the training compute grows. For example, the simplest end-effector 3D movement capabilities emerge after around $10^{20}$ FLOPs while the basic capability of moving while holding an object emerges at around $3\times10^{20}$ FLOPs of training, both of which correspond to training $50$M–$100$M-parameter models on the full multi-embodiment dataset. Due to the simplicity of these tasks, performance saturates early. Therefore, for building robotic world models, we recommend first building downstream evaluations that reflect the desired capabilities, then estimating the minimal training compute required to achieve them.

## 3.3 Better Scaling for Long Horizon Planning

With the established transfer from offline performance to online greedy performance in Section 3.1 and Section 3.2, we now ask whether the same offline-to-online connection holds for *non-greedy*, longer-horizon tasks that cannot be solved in one step. We design two such tasks in RoboCasa. The first is an *obstacle-reach* task: the goal is again to reach a target end-effector position, but we place a large object (a kitchen appliance) as an obstacle so that a direct straight-line motion cannot reach the goal. The second is an *object-push* task, where an object is placed on the table in front of the robot and the goal is to move it toward a target position, which requires the arm to descend to the object, push it, and ascend back. Full task definitions are in Section 12.4.

We first deploy the models trained with the recipe of Section 3.1 on the obstacle-reach task. Figure 7 shows that the final reward correlates with training compute, but the correlation is weak and no clean compute

r0.5 ![](images/a273401937b4e350e753a594383f9689bd2351297351315b3d3dc4ebc16a014e.webp)

frontier emerges: smaller models often beat larger ones (for example, the $300$M planner reaches a higher final reward than the $1$B one). Unlike the greedy tasks of Section 3.2, predictable scaling does not emerge for longer-horizon tasks, which we attribute to a mismatch between training and deployment. Planning on these tasks relies on accurate *long-horizon* prediction, yet the models were trained with only a short autoregressive rollout ($K=2$ steps). We therefore align training with how the model is used at test time and increase the training rollout to $K=10$ steps during the cooldown, together with higher-resolution inputs. We refer to the two cooldown recipes as *short-horizon prediction training* ($K=2$, $240\times 320$) and *long-horizon prediction training* ($K=10$, a mix of $240\times 320$ and $480\times 640$). Retraining every model from scratch this way would be prohibitively computationally expensive, so we run the long-horizon cooldown only from the flat-learning-rate pretraining checkpoints (Section 2.2): the long flat-learning-rate stage only needs to learn the coarse dynamics cheaply, and the computationally expensive long-rollout, high-resolution signal is spent where it matters, in the final annealing phase.

![](images/470ea0ebcbe14470572f9a4b6dd57cab0c348405eec477e1763e767d779609ca.webp)

Figure 8a: Imagination error scaling for short- vs. long-horizon prediction training.

![](images/ccf435cc8e9cf6f96be616ec4e0f6fec49970e404c974215e7feb408026325c7.webp)

Figure 8b: Obstacle-reach final reward, long-horizon prediction training.

Figure 8: **Longer-horizon prediction training improves scaling and downstream long-horizon planning.** (a) Second-order scaling laws of the imagination error on DROID and RoboCasa for the two cooldown recipes. (b) Obstacle-reach final reward versus total training compute for the long-horizon (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>=</mo><mn>10</mn></mrow><annotation encoding="application/x-tex">K=10</annotation></semantics></math>) models.

Figure 8a compares the two recipes by their scaling laws on DROID and RoboCasa. Long-horizon prediction training is more computationally expensive per step, but it becomes more compute-efficient beyond about $10^{21}$ FLOPs of total training compute (around $300$M–$1$B parameters at the compute-optimal frontier) and reaches a substantially lower forward-prediction error. It also lowers the *irreducible* error of the fit, indicating a genuine reduction in error accumulation.

R0.5 ![](images/ba5f42d9d486cb9a5545d0ef6a2b5b64673bca31539cff964c08a920faea8599.webp)

Deploying the non-greedy planning models on the obstacle-reach task (Figure 8b) significantly improves the trend: the final reward now strongly follows the predictable scaling pattern. Small models (below $300$M parameters) cap at around $0.3$, which corresponds to the end-effector remaining stuck on the wrong side of the obstacle. The obstacle-avoidance capability then takes off around $10^{21}$ FLOPs and saturates around $10^{22}$ FLOPs. This is much later than the end-effector capabilities of Section 3.2, which emerged around $10^{20}$–$3\times10^{20}$ FLOPs, indicating that modeling interaction with the static scene geometry requires considerably more training.

Finally, the object-push task assesses the object interaction understanding (through non-greedy planning) by the world model: because the robot’s start and goal poses are identical (so the side and wrist views change only through the object’s position), the model must understand that pushing the object is what changes the scene. Figure 9 shows the success rate, defined simply as whether the object moved toward its target position (Section 12.4). Interestingly, no model achieves a positive success rate until around $10^{22}$ FLOPs, after which all models begin to succeed, suggesting that fine-grained understanding of surrounding objects emerges after certain training computation regardless of the model size. In summary, these results align in a natural order in which capabilities appear with more compute: first the 3D control of the end-effector, then manipulating a grasped object, then the geometry of the static scene, and finally the dynamics of objects in the scene.

## 3.4 Real World Robotic Capabilities

R0.5 ![](images/1f2a21c6a6f1505da9ecc149c6fa237e88dc9275b51bdbf69fc4f67673117178.webp)

Our ultimate goal is to showcase the capabilities of RoboJEPA in real-world settings. As a step towards this goal, we deploy RoboJEPA models ranging from 22M to 8B parameters on the DROID \[56\] platform with a single-arm Franka robot and two cameras: an external camera mounted to the left of the arm and a wrist camera using the standard DROID mount. To deploy RoboJEPA via planning, we record an image goal on the robot by executing a predefined robot motion and manually placing the object in the grasping position so the robot can interact with it. We provide only a single final image goal, requiring longer-horizon, non-greedy planning. We evaluate three tasks: Grasp, Object Lift, and Pick and Place. We use the same planning hyperparameters across tasks and model sizes, evaluating the highest-compute checkpoint at each size. Setup, task definitions, episode counts, scoring criteria, and planning hyperparameters are detailed in Appendices G.1 to G.3.

To contextualize the RoboJEPA results, we also evaluate the Vision-Language-Action (VLA) models $\pi_0$-FAST \[78\] and $\pi_{0.5}$ \[12\]. However, their deployment differs in goal specification (text instructions versus a single goal image) and training (DROID fine-tuning for the VLA baselines versus pretraining on a mixture that includes DROID for RoboJEPA). Neither RoboJEPA nor the VLA baselines receive task-specific fine-tuning. These differences make the VLA results contextual references rather than directly comparable baselines. Figure 10 shows the scaling trend. For each task, all RoboJEPA models, including very small models, demonstrate non-zero success rates. Overall, success rates show a clear trend of improving with model size and generally decreasing with task complexity. This picture does not hold for the reference models, which work best on Pick and Place, the hardest task, but degrade significantly on the others. For example, $\pi_{0.5}$ achieves a $53\%$ success rate on Pick and Place but $0\%$ on Object Lift. We hypothesize that this difference may be an artifact of training, as verbs such as “lift” are heavily underrepresented in the DROID dataset, which focuses mostly on pick-and-place tasks. Due to the planning nature of the agent and the task specification as an image goal, RoboJEPA models are not susceptible to this type of degradation. Qualitatively, behavior transitioned gradually from smooth but less adaptive execution in smaller models to more reliable recovery from mistakes in larger models (Section 12.7). Table 3 reports task progress and success rates for the largest RoboJEPA models and VLA references.

| Model | Goal | Grasp | Object Lift | Pick and Place |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4(lr)5-6(lr)7-8 |  | Progress | Success | Progress | Success | Progress | Success |
| $\pi_0$-FAST | Text | 35 | 22 | 20 | 12 | 55 | 40 |
| $\pi_{0.5}$ |  | 25 | 5 | 12 | 0 | 69 | 53 |
| RoboJEPA-4B | Image | 60 | 60 | 54 | 30 | 49 | 21 |
| RoboJEPA-8B |  | 67 | 67 | 65 | 50 | 42 | 27 |

Table 3: **Real-robot task progress and success rates (%).** Full results are in Table 12.

## 3.5 Qualitative Analysis

So far we have quantified the world model through its prediction loss and downstream planning success; we now inspect how the prediction improves qualitatively by decoding its latent rollouts back to pixels. To do that, we use the diffusion decoder introduced in Section 2.3. The decoder serves purely as a visualization tool and is trained only on the frozen V-JEPA 2.1-G encoder features (see Section 9). Note that all visualizations use the same encoder and decoder and vary only the RoboJEPA world model size. We perform forward prediction given a single frame (or a pair of frames) and a sequence of robot actions, and each sequence of predicted embeddings is decoded back to pixels. We run the prediction across a range of settings — low- and high-resolution, single- and dual-view — and report them separately (Figure 2 and Figure 4; full set in Section 10); the decoder itself is trained at a single $240{\times}320$ resolution. These visualizations show that the forward-prediction improves with model scale in several concrete ways: larger models track the true dynamics more accurately over the rollout, preserve object identity and fine manipulation detail, and keep multiple camera views mutually consistent. Several behaviors are effectively *emergent* with scale — gripper–object contact and structured deformation such as folding appear only once the predictor is large enough, whereas smaller models blur these interactions away. Finally, we finetune the $8$B version of RoboJEPA on DROID to imagine all three camera views simultaneously at high ($720$p) resolution (Section 8.4; Figure 11). These rollouts demonstrate that RoboJEPA performs accurate object manipulation even at very high resolution, and they exhibit strong cross-view information transfer, with content from the side (exterior) cameras propagating into the wrist-camera imagination.

# 4 Related Work

**Joint-Embedding Predictive Architectures.** Joint-Embedding Predictive Architectures (JEPAs) were proposed as a path towards self-supervised models that learn abstract representations of the world by predicting in a latent space rather than at the pixel level \[58\]. I-JEPA \[6\] instantiated this recipe for images by predicting the representations of masked image regions from visible context, avoiding pixel-level reconstruction and the resulting collapse to low-level texture. V-JEPA extended the framework to video by predicting masked spatio-temporal feature regions and showed that the resulting features capture motion and temporal structure \[9\]. Assran et al. \[7\] scaled feature prediction to over a million hours of internet video and, crucially for our setting, post-trained an action-conditioned predictor (V-JEPA 2-AC) on a small amount of unlabeled robot interaction data, enabling zero-shot Franka manipulation by latent planning against image goals. Our work, *RoboJEPA*, is similar to V-JEPA 2-AC in terms of the approach. We keep the V-JEPA encoder frozen and focus on the action-conditioned predictor as a *world model*. However, compared to V-JEPA 2 AC, we replace the small post-training corpus with a unified, large-scale mixture of robot demonstrations, therefore, the methods are not apples-to-apples comparable. To our knowledge, we provide the first systematic recipe for scaling V-JEPA-style action-conditioned predictors on large-scale, multi-embodiment robot data, and we characterize how predictor performance scales with parameters and demonstration tokens.

**World Models for Robotics.** World models compress experience into a learned simulator of the environment that an agent can train and plan in \[35\]. The Dreamer family pioneered this paradigm at scale: PlaNet learned latent dynamics for planning from pixels \[36\], Dreamer used latent imagination to learn behaviors \[37\], DreamerV2 introduced discrete latents to master Atari \[38\], and DreamerV3 demonstrated a single set of hyperparameters that succeeds across a wide range of domains including 3D control \[39\]. DayDreamer applied Dreamer directly to physical robots and learned locomotion and manipulation in the real world \[95\], while Masked World Models showed that decoupling visual representation learning from dynamics modeling improves sample efficiency \[85\]. More recent work has scaled video-based world models with transformer and diffusion backbones: IRIS \[65\] and iVideoGPT \[93\] treat world modeling as autoregressive token prediction; UniSim \[96\], Genie \[15\], and GAIA-1 \[49\] train large generative simulators of interactive scenes; and the Cosmos platform releases physical-AI world foundation models at industrial scale \[72\]. In contrast to these pixel-space generators, RoboJEPA predicts in the *representation space* of a frozen V-JEPA encoder, which is what allows us to scale the predictor to billions of parameters on robot data without paying the computational cost of pixel-level reconstruction at every step.

**Planning with Learned World Models.** A central use of a world model is test-time planning. Classical model-based control methods such as PETS \[22\], model-based RL with neural network dynamics \[67\], and visual foresight \[32\] optimize action sequences against a learned dynamics model. Sampling-based shooting methods, in particular the Cross-Entropy Method \[81, 26\] and Model Predictive Path Integral control \[92\], remain the workhorses for high-dimensional action search. TD-MPC and TD-MPC2 combine latent dynamics, value learning, and CEM-style trajectory optimization for robust continuous control \[41, 42\]. DINO-WM \[100\] learns task-agnostic dynamics in DINOv2 feature space from offline trajectories using an approximately $20$M-parameter predictor, and uses CEM to plan toward image goals without additional task-specific training. RoboJEPA follows this line: at deployment, we use CEM in the latent space of the world model to score action sequences by how close their predicted features land to a goal image’s features, and execute the first action of the best plan in receding-horizon fashion.

Closely related to our work, Terver et al. \[88\] investigate how architectural, training, and planning choices affect latent world-model performance, including model and data scaling, albeit at smaller scales. Their proposed DROID predictor has approximately $229$M parameters and is trained on an $8{,}000$-trajectory dataset. We extend this investigation both by scaling to substantially larger world models (up to $8$B parameters) and datasets (a mixture of approximately $2.87$M trajectories across $12$ robot platforms) and by explicitly studying their scaling behavior through scaling laws.

**Robotic Foundation Models from Demonstrations.** A complementary line of work scales *policies* directly on robot demonstrations rather than scaling world models. RT-1 \[14\] and RT-2 \[102\] train large transformer- and vision-language-action policies on broad manipulation data. Open X-Embodiment Collaboration et al. \[73\] aggregate demonstrations across many embodiments to enable cross-embodiment generalist policies, and a wave of recent generalist models such as Octo \[33\], OpenVLA \[57\], and $\pi_0$ \[11\] push this behavior-cloning recipe further. RoboJEPA shares the same data substrate (in particular Open X-Embodiment, DROID \[56\], RoboMIND \[94\], BridgeData V2 \[89\], LeRobot \[18\], and AgiBot World \[2\]), but trains a goal-agnostic, action-conditioned *predictive* model instead of a task-conditioned policy. The same world model can then be used to evaluate or improve any policy, and to plan zero-shot for new goals at test time.

**Scaling Laws.** Power-law scaling of model loss with parameters, data, and compute has been documented extensively for language models \[55\], generative modeling more broadly \[44\], and vision transformers \[97\], with compute-optimal allocations of model and data established by Chinchilla \[47\]. In robotics, however, scaling laws are largely an open question because high-quality interaction data is scarce. We provide, to our knowledge, the first systematic scaling study for action-conditioned world models trained on large-scale, multi-embodiment real robot demonstrations, characterizing how forward-prediction loss scales with predictor parameters and demonstration tokens, and showing that this scaling behavior transfers to downstream planning performance.

**Scaling world models.** A growing body of work reports that world models improve with scale. In autonomous driving, the GAIA line of latent-diffusion world models has been scaled to billions of parameters for controllable simulation and offline evaluation \[82, 90, 91\], though technical details beyond GAIA-2 are not publicly available. Pearce et al. \[76\] fit power laws for pre-trained agents and world models and, in their appendix, report scaling laws for a robotic world model, but their study is otherwise centered on game and simulated environments rather than large-scale real-world multi-embodiment robot data. Sato et al. \[84\] study how world-model quality varies with model size; IRASim \[101\] reports empirical scaling trends for a fine-grained video world model for manipulation; PointWorld \[51\] shows that a 3D point-flow world model improves with more data and parameters; and DINO-world \[8\] scales video prediction in the feature space of a frozen DINOv2 encoder using predictors with up to $1.1$B parameters. Closest in spirit, $\tau_0$-VLA \[19\] scales *test-time* computation of a hierarchical policy using a world model to score candidate subtasks, and Dyna-2 \[30\] scales a *world-action* model over a million hours of human and robot video and measures *action*-prediction quality. RoboJEPA differs from these along two axes: we scale *training* compute of a pure world model and measure its *future-embedding* (imagination) accuracy, and we fit an explicit scaling law rather than an empirical trend. This is a very important distinction, as an empirical scaling trend only establishes that a metric improves as one adds parameters, data, or compute, but says nothing about *how much* it will improve, whether returns have begun to saturate, or whether the next unit of budget is better spent on model size or on data. A scaling law, by contrast, is *predictive*: it extrapolates performance well beyond the scale at which it was fit, turning these decisions into quantitative forecasts. Establishing such predictive laws for action-conditioned robotic world models—and connecting them to downstream planning—is, to our knowledge, what sets this work apart.

# 5 Conclusion

We introduced **RoboJEPA**, a family of action-conditioned latent world models trained on a large-scale, multi-embodiment robotic data collection in the latent space of V-JEPA 2.1. RoboJEPA predicts the next embedding in a single forward pass, and we train it to predict the future conditioned on past embeddings and future actions. We presented a recipe for scaling the predictor that works from 22M to 8B parameters, the latter being the largest JEPA predictor model trained to date. We then established scaling laws that predict the world-modeling error as we scale training compute. These take the form of a second-order power law $L(C)=E+A\,C^{\alpha-\gamma\ln C}$. We established these laws for both a real-world (DROID) and a simulated (RoboCasa) embodiment. Finally, we demonstrated that offline prediction scaling laws correlate with the online downstream performance of world models, evaluated via planning toward a single image goal, which makes the offline imagination error a reliable proxy for real-robot evaluation and spares much of its computational cost. We also found that distinct manipulation capabilities emerge at their own compute thresholds, in a natural order from end-effector control, to manipulating a grasped object, to reasoning about static scene geometry, and finally to the dynamics of objects in the scene. On a real robot, we showed that the policy induced by world-model planning improves in success rate and in qualitative behavior as the world model scales. We also built a diffusion decoder to visualize the predicted action-conditioned future in pixel space, and used it to show that qualitatively better robotic predictions emerge with scale. We release all model checkpoints together with our training and robot-deployment code.

Our study also has limitations that mark natural next steps. We scaled the predictor while keeping the V-JEPA 2.1 encoder frozen, so our laws describe a dynamics model on top of a fixed representation rather than the encoder and predictor jointly. Because we train for multiple epochs over a fixed corpus, our fits already sit close to data saturation, so pushing the frontier further will likely require more and more diverse interaction data rather than parameters alone. RoboJEPA also makes no use of text, planning instead toward a single image goal, and it makes no use of a learned policy proposal during planning, sampling actions from a uniform distribution and prioritizing them with the world model.

## References

[1] 1X Technologies. world model dataset. <https://huggingface.co/datasets/1x-technologies/world_model_raw_data>, 2024.

[2] AgiBot-World-Contributors, Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xuan Hu, Xu Huang, et al. : A large-scale manipulation platform for scalable and intelligent embodied systems. *arXiv preprint arXiv:2503.06669*, 2025.

[3] Bo Ai, Liu Dai, et al. Towards embodiment scaling laws in robot locomotion. In *Conference on Robot Learning (CoRL)*, 2025.

[4] Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. : Training generalized multi-query transformer models from multi-head checkpoints. In *Empirical Methods in Natural Language Processing (EMNLP)*, 2023.

[5] Jason Ansel, Edward Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, David Berard, Evgeni Burovski, Geeta Chauhan, Anjali Chourdia, Will Constable, Alban Desmaison, Zachary DeVito, Elias Ellison, Will Feng, Jiong Gong, Michael Gschwind, Brian Hirsh, Sherlock Huang, Kshiteej Kalambarkar, Laurent Kirsch, Michael Lazos, Mario Lezcano, Yanbo Liang, Jason Liang, Yinghai Lu, C. K. Luk, Bert Maher, Yunjie Pan, Christian Puhrsch, Matthias Reso, Mark Saroufim, Marcos Yukio Siraichi, Helen Suk, Michael Suo, Phil Tillet, Eikan Wang, Xiaodong Wang, William Wen, Shunting Zhang, Xu Zhao, Keren Zhou, Richard Zou, Ajit Mathews, Gregory Chanan, Peng Wu, and Soumith Chintala. 2: Faster machine learning through dynamic Python bytecode transformation and graph compilation. In *Proceedings of the 29th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)*, 2024. doi: [`10.1145/3620665.3640366`](https://doi.org/10.1145/3620665.3640366).

[6] Mahmoud Assran, Quentin Duval, Ishan Misra, Piotr Bojanowski, Pascal Vincent, Michael Rabbat, Yann LeCun, and Nicolas Ballas. Self-supervised learning from images with a joint-embedding predictive architecture. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2023.

[7] Mahmoud Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Mojtaba Komeili, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, Sergio Arnaud, Abha Gejji, Ada Martin, Francois Robert Hogan, Daniel Dugas, Piotr Bojanowski, Vasil Khalidov, Patrick Labatut, Francisco Massa, Marc Szafraniec, Kapil Krishnakumar, Yong Li, Xiaodong Ma, Sarath Chandar, Franziska Meier, Yann LeCun, Michael Rabbat, and Nicolas Ballas. 2: Self-supervised video models enable understanding, prediction and planning. *arXiv preprint arXiv:2506.09985*, 2025.

[8] Federico Baldassarre, Marc Szafraniec, Basile Terver, Vasil Khalidov, Francisco Massa, Yann LeCun, Patrick Labatut, Maximilian Seitzer, and Piotr Bojanowski. Back to the features: DINO as a foundation for video world models. *arXiv preprint arXiv:2507.19468*, 2025. <https://arxiv.org/abs/2507.19468>.

[9] Adrien Bardes, Quentin Garrido, Jean Ponce, Xinlei Chen, Michael Rabbat, Yann LeCun, Mahmoud Assran, and Nicolas Ballas. Revisiting feature prediction for learning visual representations from video. In *Transactions on Machine Learning Research (TMLR)*, 2024.

[10] Homanga Bharadhwaj, Jay Vakil, Mohit Sharma, Abhinav Gupta, Shubham Tulsiani, and Vikash Kumar. : Generalization and efficiency in robot manipulation via semantic augmentations and action chunking. In *IEEE International Conference on Robotics and Automation (ICRA)*, 2024.

[11] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, and Ury Zhilinsky. : A vision-language-action flow model for general robot control. *arXiv preprint arXiv:2410.24164*, 2024.

[12] Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. : a vision-language-action model with open-world generalization. *arXiv preprint arXiv:2504.16054*, 2025.

[13] Florian Bordes, Quentin Garrido, Justine T Kao, Adina Williams, Michael Rabbat, and Emmanuel Dupoux. 2: Benchmarking intuitive physics understanding in complex synthetic environments. *arXiv preprint arXiv:2506.09849*, 2025.

[14] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. : Robotics transformer for real-world control at scale. In *Robotics: Science and Systems (RSS)*, 2023.

[15] Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, Yusuf Aytar, Sarah Bechtle, Feryal Behbahani, Stephanie Chan, Nicolas Heess, Lucy Gonzalez, Simon Osindero, Sherjil Ozair, Scott Reed, Jingwei Zhang, Konrad Zolna, Jeff Clune, Nando de Freitas, Satinder Singh, and Tim Rocktäschel. Genie: Generative interactive environments. In *International Conference on Machine Learning (ICML)*, 2024.

[16] Ethan Caballero, Kshitij Gupta, Irina Rish, and David Krueger. Broken neural scaling laws. *arXiv preprint arXiv:2210.14891*, 2022.

[17] Ethan Caballero, Priyank Jaini, David Krueger, and Irina Rish. Unified neural scaling laws. *arXiv preprint arXiv:2605.26248*, 2026.

[18] Remi Cadene, Simon Alibert, Alexander Soare, Quentin Gallouedec, Adil Zouitine, Steven Palma, Pepijn Kooijmans, Michel Aractingi, Mustafa Shukor, Dana Aubakirova, Martino Russi, Francesco Capuano, Caroline Pascal, Jade Choghari, Khalil Meftah, Maxime Ellerbach, Jess Moss, and Thomas Wolf. : State-of-the-art machine learning for real-world robotics in PyTorch. <https://github.com/huggingface/lerobot>, 2024.

[19] Xiaowei Cai, Yunuo Cai, Bingao Chen, Jingxiao Chen, Zhi Chen, Siyuan Feng, et al. $\tau_0$-VLA: a hierarchical robot foundation model with world-model-guided test-time computation. *arXiv preprint arXiv:2608.16885*, 2026.

[20] Boyuan Chen, Diego Martı́ Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, and Vincent Sitzmann. Diffusion forcing: Next-token prediction meets full-sequence diffusion. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 37, pages 24081–24125, 2024. doi: [`10.52202/079017-0759`](https://doi.org/10.52202/079017-0759). <https://proceedings.neurips.cc/paper_files/paper/2024/hash/2aee1c4159e48407d68fe16ae8e6e49e-Abstract-Conference.html>.

[21] Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Yue Wu, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, and Zhenguo Li. : Fast training of diffusion transformer for photorealistic text-to-image synthesis. In *International Conference on Learning Representations (ICLR)*, 2024.

[22] Kurtland Chua, Roberto Calandra, Rowan McAllister, and Sergey Levine. Deep reinforcement learning in a handful of trials using probabilistic dynamics models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.

[23] Tri Dao. : Faster attention with better parallelism and work partitioning. In *International Conference on Learning Representations (ICLR)*, 2024.

[24] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. : Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2022.

[25] Sudeep Dasari, Frederik Ebert, Stephen Tian, Suraj Nair, Bernadette Bucher, Karl Schmeckpeper, Siddharth Singh, Sergey Levine, and Chelsea Finn. : Large-scale multi-robot learning. In *Conference on Robot Learning (CoRL)*, 2019.

[26] Pieter-Tjerk de Boer, Dirk P. Kroese, Shie Mannor, and Reuven Y. Rubinstein. A tutorial on the cross-entropy method. *Annals of Operations Research*, 134 (1): 19–67, 2005.

[27] Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, Rodolphe Jenatton, Lucas Beyer, Michael Tschannen, Anurag Arnab, Xiao Wang, Carlos Riquelme, Matthias Minderer, Joan Puigcerver, Utku Evci, Manoj Kumar, Sjoerd van Steenkiste, Gamaleldin F. Elsayed, Aravindh Mahendran, Fisher Yu, Avital Oliver, Fantine Huot, Jasmijn Bastings, Mark Patrick Collier, Alexey Gritsenko, Vighnesh Birodkar, Cristina Vasconcelos, Yi Tay, Thomas Mensink, Alexander Kolesnikov, Filip Pavetić, Dustin Tran, Thomas Kipf, Mario Lučić, Xiaohua Zhai, Daniel Keysers, Jeremiah Harmsen, and Neil Houlsby. Scaling vision transformers to 22 billion parameters. In *International Conference on Machine Learning (ICML)*, 2023.

[28] Jia Deng, Wei Dong, Richard Socher, Li-Jia Li, Kai Li, and Li Fei-Fei. : A large-scale hierarchical image database. In *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2009.

[29] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations (ICLR)*, 2021.

[30] Dyna Robotics. : A 1-million-hour scaling law for world-action models. <https://www.dyna.co/dyna-2>, 2026. Accessed: 2026-09-04.

[31] Frederik Ebert, Yanlai Yang, Karl Schmeckpeper, Bernadette Bucher, Georgios Georgakis, Kostas Daniilidis, Chelsea Finn, and Sergey Levine. Bridge data: Boosting generalization of robotic skills with cross-domain datasets. In *Robotics: Science and Systems (RSS)*, 2022.

[32] Chelsea Finn and Sergey Levine. Deep visual foresight for planning robot motion. In *IEEE International Conference on Robotics and Automation (ICRA)*, 2017.

[33] Dibya Ghosh, Homer Rich Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Tobias Kreiman, Charles Xu, Jianlan Luo, You Liang Tan, Lawrence Yunliang Chen, Quan Vuong, Ted Xiao, Pannag R Sanketi, Dorsa Sadigh, Chelsea Finn, and Sergey Levine. Octo: An open-source generalist robot policy. In *Proceedings of Robotics: Science and Systems*, 2024. doi: [`10.15607/RSS.2024.XX.090`](https://doi.org/10.15607/RSS.2024.XX.090). <https://www.roboticsproceedings.org/rss20/p090.html>.

[34] Google DeepMind. Genie 2: A large-scale foundation world model. <https://deepmind.google/blog/genie-2-a-large-scale-foundation-world-model/>, 2024. Technical report / blog post.

[35] David Ha and Jürgen Schmidhuber. Recurrent world models facilitate policy evolution. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.

[36] Danijar Hafner, Timothy Lillicrap, Ian Fischer, Ruben Villegas, David Ha, Honglak Lee, and James Davidson. Learning latent dynamics for planning from pixels. In *International Conference on Machine Learning (ICML)*, 2019.

[37] Danijar Hafner, Timothy Lillicrap, Jimmy Ba, and Mohammad Norouzi. Dream to control: Learning behaviors by latent imagination. In *International Conference on Learning Representations (ICLR)*, 2020.

[38] Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi, and Jimmy Ba. Mastering Atari with discrete world models. In *International Conference on Learning Representations (ICLR)*, 2021.

[39] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. Mastering diverse domains through world models. *arXiv preprint arXiv:2301.04104*, 2023.

[40] Danijar Hafner, Wilson Yan, and Timothy Lillicrap. Training agents inside of scalable world models. *arXiv preprint arXiv:2509.24527*, 2025.

[41] Nicklas Hansen, Xiaolong Wang, and Hao Su. Temporal difference learning for model predictive control. In *International Conference on Machine Learning (ICML)*, 2022.

[42] Nicklas Hansen, Hao Su, and Xiaolong Wang. : Scalable, robust world models for continuous control. In *International Conference on Learning Representations (ICLR)*, 2024.

[43] Dan Hendrycks and Kevin Gimpel. Gaussian error linear units (gelus). *arXiv preprint arXiv:1606.08415*, 2016.

[44] Tom Henighan, Jared Kaplan, Mor Katz, Mark Chen, Christopher Hesse, Jacob Jackson, Heewoo Jun, Tom B. Brown, Prafulla Dhariwal, Scott Gray, Chris Hallacy, Benjamin Mann, Alec Radford, Aditya Ramesh, Nick Ryder, Daniel M. Ziegler, John Schulman, Dario Amodei, and Sam McCandlish. Scaling laws for autoregressive generative modeling. *arXiv preprint arXiv:2010.14701*, 2020.

[45] Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. *arXiv preprint arXiv:2207.12598*, 2022. <https://arxiv.org/abs/2207.12598>.

[46] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[47] Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Thomas Hennigan, Eric Noland, Katherine Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karén Simonyan, Erich Elsen, Oriol Vinyals, Jack Rae, and Laurent Sifre. An empirical analysis of compute-optimal large language model training. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 35, pages 30016–30030, 2022. doi: [`10.52202/068431-2176`](https://doi.org/10.52202/068431-2176). <https://proceedings.neurips.cc/paper_files/paper/2022/hash/c1e2faff6f588870935f114ebe04a3e5-Abstract.html>.

[48] Emiel Hoogeboom, Jonathan Heek, and Tim Salimans. simple diffusion: End-to-end diffusion for high resolution images. In *International Conference on Machine Learning (ICML)*, 2023.

[49] Anthony Hu, Lloyd Russell, Hudson Yeo, Zak Murez, George Fedoseev, Alex Kendall, Jamie Shotton, and Gianluca Corrado. : A generative world model for autonomous driving. *arXiv preprint arXiv:2309.17080*, 2023.

[50] Shengding Hu, Yuge Tu, Xu Han, Chaoqun He, Ganqu Cui, Xiang Long, Zhi Zheng, Yewei Fang, Yuxiang Huang, Weilin Zhao, Xinrong Zhang, Zheng Leng Thai, Kaihuo Zhang, Chongyi Wang, Yuan Yao, Chenyang Zhao, Jie Zhou, Jie Cai, Zhongwu Zhai, Ning Ding, Chao Jia, Guoyang Zeng, Dahai Li, Zhiyuan Liu, and Maosong Sun. Minicpm: Unveiling the potential of small language models with scalable training strategies. *arXiv preprint arXiv:2404.06395*, 2024.

[51] Wenlong Huang, Yu-Wei Chao, Arsalan Mousavian, Ming-Yu Liu, Dieter Fox, Kaichun Mo, et al. : Scaling 3d world models for in-the-wild robotic manipulation. *arXiv preprint arXiv:2601.03782*, 2026.

[52] Eric Jang, Alex Irpan, Mohi Khansari, Daniel Kappler, Frederik Ebert, Corey Lynch, Sergey Levine, and Chelsea Finn. : Zero-shot task generalization with robotic imitation learning. In *Conference on Robot Learning (CoRL)*, 2022.

[53] Dmitry Kalashnikov, Alex Irpan, Peter Pastor, Julian Ibarz, Alexander Herzog, Eric Jang, Deirdre Quillen, Ethan Holly, Mrinal Kalakrishnan, Vincent Vanhoucke, and Sergey Levine. Scalable deep reinforcement learning for vision-based robotic manipulation. In *Proceedings of The 2nd Conference on Robot Learning*, volume 87 of *Proceedings of Machine Learning Research*, pages 651–673, 2018. <https://proceedings.mlr.press/v87/kalashnikov18a.html>.

[54] Dmitry Kalashnikov, Jacob Varley, Yevgen Chebotar, Benjamin Swanson, Rico Jonschkowski, Chelsea Finn, Sergey Levine, and Karol Hausman. : Continuous multi-task robotic reinforcement learning at scale. *arXiv preprint arXiv:2104.08212*, 2021.

[55] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling laws for neural language models. *arXiv preprint arXiv:2001.08361*, 2020.

[56] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, Peter David Fagan, Joey Hejna, Masha Itkina, Marion Lepert, Yecheng Jason Ma, Patrick Tree Miller, Jimmy Wu, Suneel Belkhale, Shivin Dass, Huy Ha, Arhan Jain, Abraham Lee, Youngwoon Lee, Marius Memmel, Sungjae Park, Ilija Radosavovic, Kaiyuan Wang, Albert Zhan, Kevin Black, Cheng Chi, Kyle Beltran Hatch, Shan Lin, Jingpei Lu, Jean Mercat, Abdul Rehman, Pannag R Sanketi, Archit Sharma, Cody Simpson, Quan Vuong, Homer Rich Walke, Blake Wulfe, Ted Xiao, Jonathan Heewon Yang, Arefeh Yavary, Tony Z. Zhao, Christopher Agia, Rohan Baijal, Mateo Guaman Castro, Daphne Chen, Qiuyu Chen, Trinity Chung, Jaimyn Drake, Ethan Paul Foster, Jensen Gao, Vitor Guizilini, David Antonio Herrera, Minho Heo, Kyle Hsu, Jiaheng Hu, Muhammad Zubair Irshad, Donovon Jackson, Charlotte Le, Yunshuang Li, Kevin Lin, Roy Lin, Zehan Ma, Abhiram Maddukuri, Suvir Mirchandani, Daniel Morton, Tony Nguyen, Abigail O’Neill, Rosario Scalise, Derick Seale, Victor Son, Stephen Tian, Emi Tran, Andrew E. Wang, Yilin Wu, Annie Xie, Jingyun Yang, Patrick Yin, Yunchu Zhang, Osbert Bastani, Glen Berseth, Jeannette Bohg, Ken Goldberg, Abhinav Gupta, Abhishek Gupta, Dinesh Jayaraman, Joseph J Lim, Jitendra Malik, Roberto Martín-Martín, Subramanian Ramamoorthy, Dorsa Sadigh, Shuran Song, Jiajun Wu, Michael C. Yip, Yuke Zhu, Thomas Kollar, Sergey Levine, and Chelsea Finn. : A large-scale in-the-wild robot manipulation dataset. *arXiv preprint arXiv:2403.12945*, 2024.

[57] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, Quan Vuong, Thomas Kollar, Benjamin Burchfiel, Russ Tedrake, Dorsa Sadigh, Sergey Levine, Percy Liang, and Chelsea Finn. : An open-source vision-language-action model. In *Conference on Robot Learning (CoRL)*, 2024.

[58] Yann LeCun. A path towards autonomous machine intelligence. Open Review, 2022. <https://openreview.net/forum?id=BZ5a1r-kVsf>.

[59] Fanqi Lin, Yingdong Hu, Pingyue Sheng, Chuan Wen, Jiacheng You, and Yang Gao. Data scaling laws in imitation learning for robotic manipulation. In *International Conference on Learning Representations (ICLR)*, 2025.

[60] Shanchuan Lin, Bingchen Liu, Jiashi Li, and Xiao Yang. Common diffusion noise schedules and sample steps are flawed. In *IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, 2024.

[61] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR)*, 2019.

[62] Jianlan Luo, Charles Xu, Fangchen Liu, Liam Tan, Zipeng Lin, Jeffrey Wu, Pieter Abbeel, and Sergey Levine. : A functional manipulation benchmark for generalizable robotic learning. *The International Journal of Robotics Research*, 2024.

[63] Corey Lynch, Ayzaan Wahid, Jonathan Tompson, Tianli Ding, James Betker, Robert Baruch, Travis Armstrong, and Pete Florence. Interactive language: Talking to robots in real time. In *IEEE Robotics and Automation Letters (RA-L)*, 2023.

[64] D. Q. Mayne, J. B. Rawlings, C. V. Rao, and P. O. M. Scokaert. Constrained model predictive control: Stability and optimality. *Automatica*, 36 (6): 789–814, 2000. doi: [`10.1016/S0005-1098(99)00214-9`](https://doi.org/10.1016/S0005-1098(99)00214-9).

[65] Vincent Micheli, Eloi Alonso, and François Fleuret. Transformers are sample-efficient world models. In *International Conference on Learning Representations (ICLR)*, 2023.

[66] Lorenzo Mur-Labadia, Matthew Muckley, Amir Bar, Mido Assran, Koustuv Sinha, Mike Rabbat, Yann LeCun, Nicolas Ballas, and Adrien Bardes. 2.1: Unlocking dense features in video self-supervised learning. *arXiv preprint arXiv:2603.14482*, 2026.

[67] Anusha Nagabandi, Gregory Kahn, Ronald S. Fearing, and Sergey Levine. Neural network dynamics for model-based deep reinforcement learning with model-free fine-tuning. In *IEEE International Conference on Robotics and Automation (ICRA)*, 2018.

[68] Soroush Nasiriany, Abhiram Maddukuri, Lance Zhang, Adeet Parikh, Aaron Lo, Abhishek Joshi, Ajay Mandlekar, and Yuke Zhu. : Large-scale simulation of everyday tasks for generalist robots. In *Robotics: Science and Systems (RSS)*, 2024.

[69] Soroush Nasiriany, Sepehr Nasiriany, Abhiram Maddukuri, and Yuke Zhu. : A large-scale simulation framework for training and benchmarking generalist robots. *arXiv preprint arXiv:2603.04356*, 2026.

[70] Alexander Quinn Nichol and Prafulla Dhariwal. Improved denoising diffusion probabilistic models. In *International Conference on Machine Learning (ICML)*, 2021.

[71] Nilaksh, Saurav Jha, Artem Zholus, and Sarath Chandar. Reconstruction or semantics? what makes a latent space useful for robotic world models. *arXiv preprint arXiv:2605.06388*, 2026. <https://arxiv.org/abs/2605.06388>.

[72] NVIDIA. Cosmos world foundation model platform for physical AI. *arXiv preprint arXiv:2501.03575*, 2025.

[73] Open X-Embodiment Collaboration, Abby O’Neill, Abdul Rehman, Abhinav Gupta, Abhiram Maddukuri, Abhishek Gupta, Abhishek Padalkar, Abraham Lee, Acorn Pooley, Agrim Gupta, Ajay Mandlekar, Ajinkya Jain, et al. Open X-embodiment: Robotic learning datasets and RT-X models. *arXiv preprint arXiv:2310.08864*, 2023.

[74] PAN Team, Jiannan Xiang, Yi Gu, Zihan Liu, Zeyu Feng, Qiyue Gao, Yiyan Hu, Benhao Huang, Guangyi Liu, Yichi Yang, Kun Zhou, et al. : A world model for general, interactable, and long-horizon world simulation. *arXiv preprint arXiv:2511.09057*, 2025. <https://arxiv.org/abs/2511.09057v1>.

[75] Tim Pearce and Jinyeop Song. Reconciling kaplan and chinchilla scaling laws. *arXiv preprint arXiv:2406.12907*, 2024.

[76] Tim Pearce, Tabish Rashid, Dave Bignell, Raluca Georgescu, Sam Devlin, and Katja Hofmann. Scaling laws for pre-training agents and world models. *arXiv preprint arXiv:2411.04434*, 2024.

[77] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *IEEE/CVF International Conference on Computer Vision (ICCV)*, 2023.

[78] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. : Efficient action tokenization for vision-language-action models. *arXiv preprint arXiv:2501.09747*, 2025.

[79] Ryan Po, Yotam Nitzan, Richard Zhang, Berlin Chen, Tri Dao, Eli Shechtman, Gordon Wetzstein, and Xun Huang. Long-context state-space video world models. *arXiv preprint arXiv:2505.20171*, 2025.

[80] Samuele Punzo, Niccolò Caselli, Ippokratis Pantelidis, Francesco Massafra, Salvatore Lo Sardo, and Mohammadreza Salehi. How do video foundation models encode intuitive physics? probing across pretraining paradigms. *arXiv preprint arXiv:2606.09646*, 2026.

[81] Reuven Y. Rubinstein. Optimization of computer simulation models with rare events. *European Journal of Operational Research*, 99 (1): 89–112, 1997.

[82] Lloyd Russell, Anthony Hu, Lorenzo Bertoni, George Fedoseev, Jamie Shotton, Elahe Arani, and Gianluca Corrado. : A controllable multi-view generative world model for autonomous driving. *arXiv preprint arXiv:2503.20523*, 2025.

[83] Sebastian Sartor and Neil C. Thompson. Neural scaling laws in robotics. *arXiv preprint arXiv:2405.14005*, 2024.

[84] Makoto Sato, Ryosuke Unno, Masahiro Negishi, Koudai Tabata, Taiju Watanabe, Junnosuke Kamohara, Taiga Kume, Ryo Okada, Yusuke Iwasawa, and Yutaka Matsuo. Scaling laws of model size for world models. In *Proceedings of the Annual Conference of the Japanese Society for Artificial Intelligence (JSAI)*, 2023. doi: [`10.11517/pjsai.JSAI2023.0_2G5OS21e02`](https://doi.org/10.11517/pjsai.JSAI2023.0_2G5OS21e02). In Japanese.

[85] Younggyo Seo, Danijar Hafner, Hao Liu, Fangchen Liu, Stephen James, Kimin Lee, and Pieter Abbeel. Masked world models for visual control. In *Conference on Robot Learning (CoRL)*, 2023.

[86] Jiaming Song, Chenlin Meng, and Stefano Ermon. Denoising diffusion implicit models. In *International Conference on Learning Representations (ICLR)*, 2021.

[87] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. *Neurocomputing*, 568: 127063, 2024.

[88] Basile Terver, Tsung-Yen Yang, Jean Ponce, Adrien Bardes, and Yann LeCun. What drives success in physical planning with joint-embedding predictive world models? *Transactions on Machine Learning Research*, 2026. <https://openreview.net/forum?id=cHZn5Gdh8e>.

[89] Homer Walke, Kevin Black, Abraham Lee, Moo Jin Kim, Max Du, Chongyi Zheng, Tony Zhao, Philippe Hansen-Estruch, Quan Vuong, Andre He, Vivek Myers, Kuan Fang, Chelsea Finn, and Sergey Levine. : A dataset for robot learning at scale. In *Conference on Robot Learning (CoRL)*, 2023.

[90] Wayve. : Scaling world models to power safety and evaluation. <https://wayve.ai/thinking/gaia-3/>, 2025. Accessed: 2026-09-04.

[91] Wayve. : Multimodal world models powering closed-loop simulation for safe and scalable autonomy. <https://wayve.ai/thinking/gaia-4/>, 2026. Accessed: 2026-09-04.

[92] Grady Williams, Nolan Wagener, Brian Goldfain, Paul Drews, James M. Rehg, Byron Boots, and Evangelos A. Theodorou. Information theoretic MPC for model-based reinforcement learning. In *IEEE International Conference on Robotics and Automation (ICRA)*, 2017. doi: [`10.1109/ICRA.2017.7989202`](https://doi.org/10.1109/ICRA.2017.7989202).

[93] Jialong Wu, Shaofeng Yin, Ningya Feng, Xu He, Dong Li, Jianye Hao, and Mingsheng Long. : Interactive VideoGPTs are scalable world models. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[94] Kun Wu, Chengkai Hou, Jiaming Liu, Zhengping Che, Xiaozhu Ju, Zhuqin Yang, Meng Li, Yinuo Zhao, Zhiyuan Xu, Guang Yang, Zhen Zhao, Guangyu Li, Zhao Jin, Lecheng Wang, Jilei Mao, Xinhua Wang, Shichao Fan, Ning Liu, Pei Ren, Qiang Zhang, Yaoxu Lyu, Mengzhen Liu, Jingyang He, Yulin Luo, Zeyu Gao, Chenxuan Li, Chenyang Gu, Yankai Fu, Di Wu, Xingyu Wang, Sixiang Chen, Zhenyu Wang, Pengju An, Siyuan Qian, Shanghang Zhang, and Jian Tang. : Benchmark on multi-embodiment intelligence normative data for robot manipulation. *arXiv preprint arXiv:2412.13877*, 2024. <https://arxiv.org/abs/2412.13877v1>.

[95] Philipp Wu, Alejandro Escontrela, Danijar Hafner, Ken Goldberg, and Pieter Abbeel. : World models for physical robot learning. In *Conference on Robot Learning (CoRL)*, 2023.

[96] Sherry Yang, Yilun Du, Seyed Ghasemipour, Jonathan Tompson, Leslie Kaelbling, Dale Schuurmans, and Pieter Abbeel. Learning interactive real-world simulators. In *International Conference on Learning Representations (ICLR)*, pages 45210–45234, 2024. <https://proceedings.iclr.cc/paper_files/paper/2024/hash/c4d66eae503694424123b93ac0fbaf17-Abstract-Conference.html>.

[97] Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2022.

[98] Biao Zhang and Rico Sennrich. Root mean square layer normalization. *Advances in Neural Information Processing Systems (NeurIPS)*, 2019.

[99] Wancong Zhang, Basile Terver, Artem Zholus, Soham Chitnis, Harsh Sutaria, Mido Assran, Randall Balestriero, Amir Bar, Adrien Bardes, Yann LeCun, et al. Hierarchical planning with latent world models. *arXiv preprint arXiv:2604.03208*, 2026.

[100] Gaoyue Zhou, Hengkai Pan, Yann LeCun, and Lerrel Pinto. : World models on pre-trained visual features enable zero-shot planning. In *Proceedings of the 42nd International Conference on Machine Learning*, volume 267 of *Proceedings of Machine Learning Research*, pages 79115–79135. PMLR, 2025. <https://proceedings.mlr.press/v267/zhou25t.html>.

[101] Fangqi Zhu, Hongtao Wu, Song Guo, Yuxiao Liu, Chilam Cheang, and Tao Kong. : A fine-grained world model for robot manipulation. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, 2025.

[102] Brianna Zitkovich, Tianhe Yu, Sichun Xu, Peng Xu, Ted Xiao, Fei Xia, Jialin Wu, Paul Wohlhart, Stefan Welker, Ayzaan Wahid, Quan Vuong, Vincent Vanhoucke, Huong Tran, Radu Soricut, Anikait Singh, Jaspiar Singh, Pierre Sermanet, Pannag R. Sanketi, Grecia Salazar, Michael S. Ryoo, Krista Reymann, Kanishka Rao, Karl Pertsch, Igor Mordatch, Henryk Michalewski, Yao Lu, Sergey Levine, Lisa Lee, Tsang-Wei Edward Lee, Isabel Leal, Yuheng Kuang, Dmitry Kalashnikov, Ryan Julian, Nikhil J. Joshi, Alex Irpan, Brian Ichter, Jasmine Hsu, Alexander Herzog, Karol Hausman, Keerthana Gopalakrishnan, Chuyuan Fu, Pete Florence, Chelsea Finn, Kumar Avinava Dubey, Danny Driess, Tianli Ding, Krzysztof Marcin Choromanski, Xi Chen, Yevgen Chebotar, Justice Carbajal, Noah Brown, Anthony Brohan, Montserrat Gonzalez Arenas, and Kehang Han. : Vision-language-action models transfer web knowledge to robotic control. In Jie Tan, Marc Toussaint, and Kourosh Darvish, editors, *Proceedings of The 7th Conference on Robot Learning*, volume 229 of *Proceedings of Machine Learning Research*, pages 2165–2183. PMLR, 06–09 Nov 2023. <https://proceedings.mlr.press/v229/zitkovich23a.html>.

# 6 Model Architecture: Additional Details

*Expands Section 2.1.* We collect here the implementation-level details of the predictor block: the channel-pair derivation behind factorised RoPE (Section 6.1); the per-block view bias under grouped-query attention (Section 6.2); the per-embodiment input projection (Section 6.4); the embodiment-id breakdown that yields $|\mathcal{E}|{=}26$ (Section 6.5); and the predictor scaling sweep across all eight scales used in the scaling law of Section 3 (Section 6.6). All notation is shared with Section 2.1; in particular, $\ell$ is reserved for the predictor layer index and $\tau$ for autoregressive rollout steps.

Table 4 summarises how the RoboJEPA predictor differs from the action-conditioned V-JEPA 2 predictor (V-JEPA 2-AC) \[7\] it builds on. The two share the same backbone family and the same next-frame prediction parameterisation; RoboJEPA changes the normalisation, position encoding, and the conditioning that supports cross-view, cross-embodiment world modeling.

<table style="width:30%;">
<caption>Table 4: Architectural comparison between the action-conditioned V-JEPA 2 predictor (V-JEPA 2-AC) [7] and the RoboJEPA predictor. Both share the V-JEPA 2 backbone and the next-frame latent-prediction parameterisation; RoboJEPA adds RMSNorm and QK-norm for training stability at scale, a fourth (view) RoPE axis, and explicit per-embodiment and per-view conditioning for cross-embodiment, multi-view world modeling.</caption>
<colgroup>
<col style="width: 30%" />
<col />
<col />
</colgroup>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: left;">V-JEPA 2-AC [7]</th>
<th style="text-align: left;">RoboJEPA (ours)</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><strong>Architecture</strong></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Base ViT architecture</td>
<td style="text-align: left;">V-JEPA 2</td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Training parameterisation</td>
<td style="text-align: left;"><div class="minipage">
<p>Feed-forward next-embedding (frame) prediction with frame-causal mask; trained with an <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>1</mn></msub><annotation encoding="application/x-tex">\ell_1</annotation></semantics></math> latent loss.</p>
</div></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Normalisation</td>
<td style="text-align: left;">LayerNorm</td>
<td style="text-align: left;">RMSNorm</td>
</tr>
<tr>
<td style="text-align: left;">QK-norm</td>
<td style="text-align: left;">No</td>
<td style="text-align: left;">Yes</td>
</tr>
<tr>
<td style="text-align: left;">Position embedding</td>
<td style="text-align: left;">-D spatio-temporal RoPE</td>
<td style="text-align: left;">-D RoPE (space–time <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math> views)</td>
</tr>
<tr>
<td style="text-align: left;">Multi-view world modeling</td>
<td style="text-align: left;">No, single view</td>
<td style="text-align: left;">Yes, single or multi-view without adaptation</td>
</tr>
<tr>
<td style="text-align: left;">Multi-embodiment conditioning</td>
<td style="text-align: left;">None</td>
<td style="text-align: left;">Learnable per-embodiment bias</td>
</tr>
<tr>
<td style="text-align: left;">Multi-view conditioning</td>
<td style="text-align: left;">None</td>
<td style="text-align: left;">Post-RoPE per-block per-view bias</td>
</tr>
<tr>
<td style="text-align: left;">Attention variant</td>
<td style="text-align: left;">ViT self-attention</td>
<td style="text-align: left;">GQA</td>
</tr>
<tr>
<td style="text-align: left;">Action conditioning</td>
<td style="text-align: left;">Linear action embedding as token</td>
<td style="text-align: left;">per-embodiment multi-linear action embedding as token</td>
</tr>
<tr>
<td style="text-align: left;">Attention head dim</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>64</mn><annotation encoding="application/x-tex">64</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>128</mn><annotation encoding="application/x-tex">128</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;"><strong>Training</strong></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Training loss</td>
<td style="text-align: left;">Teacher-forced L1 + One AR step rollout L1 loss</td>
<td style="text-align: left;">Teacher-forced L1 + <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math>-step AR rollout loss with KV-cache (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>=</mo><mn>2</mn></mrow><annotation encoding="application/x-tex">K=2</annotation></semantics></math> during pretrain and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi><mo>=</mo><mn>10</mn></mrow><annotation encoding="application/x-tex">K=10</annotation></semantics></math> in cooldown)</td>
</tr>
<tr>
<td style="text-align: left;">Learning Rate Schedule</td>
<td style="text-align: left;">Linear warmup <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\rightarrow</annotation></semantics></math> cosine LR annealing</td>
<td style="text-align: left;">Linear warmup <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\rightarrow</annotation></semantics></math> flat LR <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\rightarrow</annotation></semantics></math> LR cooldown with more per-train-step compute</td>
</tr>
<tr>
<td style="text-align: left;">Number of context steps for AR rollout loss</td>
<td style="text-align: left;"></td>
<td style="text-align: left;">Random</td>
</tr>
<tr>
<td style="text-align: left;">LR warmup steps</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4500</mn><annotation encoding="application/x-tex">4500</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>2000</mn><annotation encoding="application/x-tex">2000</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Peak LR</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>4.25</mn><mo>×</mo><msup><mn>10</mn><mrow><mi>−</mi><mn>4</mn></mrow></msup></mrow><annotation encoding="application/x-tex">4.25 \times 10^{-4}</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>5</mn><mo>×</mo><msup><mn>10</mn><mrow><mi>−</mi><mn>5</mn></mrow></msup></mrow><annotation encoding="application/x-tex">5\times 10^{-5}</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Weight Decay</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.04</mn><annotation encoding="application/x-tex">0.04</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.1</mn><annotation encoding="application/x-tex">0.1</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">AdamW <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>β</mi><mn>1</mn></msub><annotation encoding="application/x-tex">\beta_1</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.9</mn><annotation encoding="application/x-tex">0.9</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.9</mn><annotation encoding="application/x-tex">0.9</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">AdamW <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>β</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\beta_2</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.999</mn><annotation encoding="application/x-tex">0.999</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Gradient clipping</td>
<td style="text-align: left;">None</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1.0</mn><annotation encoding="application/x-tex">1.0</annotation></semantics></math>, by global <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>l</mi><mn>2</mn></mrow><annotation encoding="application/x-tex">l2</annotation></semantics></math> norm</td>
</tr>
<tr>
<td style="text-align: left;">Training resolution</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>256</mn><mo>×</mo><mn>256</mn></mrow><annotation encoding="application/x-tex">256 \times 256</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>240</mn><mo>×</mo><mn>320</mn></mrow><annotation encoding="application/x-tex">240 \times 320</annotation></semantics></math> (in pretrain) and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>240</mn><mo>×</mo><mn>320</mn></mrow><annotation encoding="application/x-tex">240\times 320</annotation></semantics></math> + <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>480</mn><mo>×</mo><mn>640</mn></mrow><annotation encoding="application/x-tex">480 \times 640</annotation></semantics></math> (in cooldown)</td>
</tr>
<tr>
<td style="text-align: left;"><strong>Data</strong></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;">Training dataset</td>
<td style="text-align: left;">DROID</td>
<td style="text-align: left;">RoboJEPA train mixture</td>
</tr>
<tr>
<td style="text-align: left;">Training episodes</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>≤</mo><mn>73000</mn></mrow><annotation encoding="application/x-tex">\leqslant 73000</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>2</mn><mo>,</mo><mn>871</mn><mo>,</mo><mn>300</mn></mrow><annotation encoding="application/x-tex">2{,}871{,}300</annotation></semantics></math></td>
</tr>
<tr>
<td style="text-align: left;">Training hours</td>
<td style="text-align: left;">approximately <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>26</mn><annotation encoding="application/x-tex">26</annotation></semantics></math></td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>15</mn><mo>,</mo><mn>022</mn></mrow><annotation encoding="application/x-tex">15{,}022</annotation></semantics></math> video; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>6</mn><mo>,</mo><mn>692</mn></mrow><annotation encoding="application/x-tex">6{,}692</annotation></semantics></math> action</td>
</tr>
<tr>
<td style="text-align: left;">Training cameras</td>
<td style="text-align: left;">left only</td>
<td style="text-align: left;">any (external and wrist)</td>
</tr>
<tr>
<td style="text-align: left;">Training framerate</td>
<td style="text-align: left;"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>4</mn><annotation encoding="application/x-tex">4</annotation></semantics></math> FPS</td>
<td style="text-align: left;">varies per dataset</td>
</tr>
</tbody>
</table>

## 6.1 Factorised multi-axis RoPE

Each per-head channel space $\{0,\dots,d_h-1\}$ partitions into four contiguous, equal-size sub-blocks of width $d_\mathrm{ax}{=}d_h/4$, one per spatio-temporal axis. Fix the enumeration $\mathcal{A}_{\max}\!=\!\{t,i,j,v\}$ for the time, height, width, and view axes, and let $j_\alpha$ denote the starting channel of axis $\alpha$, so $$\begin{equation}
\begin{gathered}
\{0,\dots,d_h-1\}
\;=\;
\bigsqcup_{\alpha\in\mathcal{A}_{\max}}
\big\{o_\alpha,\,o_\alpha+1,\,\dots,\,o_\alpha+d_\mathrm{ax}-1\big\},
\\
o_t = 0,\; o_i = d_\mathrm{ax},\; o_j = 2 d_\mathrm{ax},\; o_v = 3 d_\mathrm{ax}.
\end{gathered}
\end{equation}$$ Within axis $\alpha$, the sub-block is partitioned in turn into $d_\mathrm{ax}/2$ *channel pairs* $\big(o_\alpha + 2m,\, o_\alpha + 2m+1\big)$ for $m\!\in\!\{0,\dots,d_\mathrm{ax}/2-1\}$. We use the channel-pair index $m$ rather than the conventional $k$ to avoid collision with the key tensor $k$. Each pair is rotated as a 2-D vector by the per-pair angle $$\begin{equation}
\theta_\alpha^{(m)}(p)
\;=\;
p \cdot 10000^{-2m/d_\mathrm{ax}},
\qquad
p \;=\; \mathrm{pos}_\alpha \;\in\; \mathbb{N}
\end{equation}$$ evaluated at the integer coordinate of the token along axis $\alpha$ (time index for $\alpha\!=\!t$, row for $\alpha\!=\!i$, column for $\alpha\!=\!j$, view slot for $\alpha\!=\!v$); this matches the `lang` frequency convention used by the predictor’s `RotaryEmbedding` module \[87\]. Concretely, for a query channel pair $\big(q_{o_\alpha+2m},\, q_{o_\alpha+2m+1}\big)$ at axis position $p\!=\!\mathrm{pos}_\alpha$, $$\begin{equation}
\begin{pmatrix} q'_{o_\alpha+2m} \\ q'_{o_\alpha+2m+1} \end{pmatrix}
\;=\;
\begin{pmatrix}
\cos\theta_\alpha^{(m)}(p) & -\sin\theta_\alpha^{(m)}(p) \\
\sin\theta_\alpha^{(m)}(p) & \;\,\cos\theta_\alpha^{(m)}(p)
\end{pmatrix}
\begin{pmatrix} q_{o_\alpha+2m} \\ q_{o_\alpha+2m+1} \end{pmatrix},
\end{equation}$$ and identically for the key channels. Pairs in different axis sub-blocks rotate independently and at independent frequencies, so the inner product $\langle q', k'\rangle$ telescopes into a sum of per-axis, per-pair terms whose differences depend only on relative positions $\Delta\!\mathrm{pos}_\alpha = \mathrm{pos}_\alpha - \mathrm{pos}'_\alpha$. This relative-position property lets the predictor generalize across $V\!\in\!\{1,2\}$ views and across the training and deployment patch grids of Section 2.2 without re-learning positional codes.

Under multi-view training ($V_{\max}{=}2$) we use the full 4-axis partition $\mathcal{A}\!=\!\{t,i,j,v\}$: the $v$-axis sub-block contributes its own rotation, and viewpoint identity is *additionally* supplied by the per-block additive bias of Section 6.2 (the two are complementary). For purely single-view runs ($V{=}1$) the $v$-axis sub-block carries no rotation and is left as the identity. Action and state tokens are detached from the visual slab before the RoPE rotation is applied: only the time component of RoPE rotates them (indexed by their step id), so that a single proprioceptive token per step does not spuriously inherit a spatial position.

## 6.2 Per-block view bias under grouped-query attention

The view information is encoded into the model in two ways. First, the *view position encoding* disambiguates different views of tokens with the same spatio-temporal position. This is achieved by rotating the view-axis sub-block ($d_h/4$ channels per head). However, the view position only informs the model that two different views are distinct without any encoding of the type of the content (e.g. the model has to know which view represents the side camera looking from the left and which one is mounted on the wrist). One way of dealing with it is to just let the model learn this end-to-end; however, we decided to directly inject the view information as a learnable bias added across the full head width of visual-token queries and keys after the four-axis RoPE rotation: $$\begin{equation}
q_\ell^{(v)} \,\leftarrow\, q_\ell^{(v)} + U_\ell\!\big[c^{(v)}\big],
\qquad
k_\ell^{(v)} \,\leftarrow\, k_\ell^{(v)} + U_\ell\!\big[c^{(v)}\big],
\end{equation}$$ with $U_\ell\!\in\!\mathbb{R}^{|\mathcal{V}|\times d_h}$ a learnable view embedding (zero-initialised), broadcast across all query and KV heads. This bias supplements, rather than replaces, the view-axis rotation. A learned global embodiment vector $E_\mathrm{emb}[e]$ and a per-view embedding $E_\mathrm{view}[c^{(v)}]$ are added once at the predictor input.

The strong-view conditioning of Equation 9 is a zero-initialised, layer-wise additive bias indexed by the *semantic* camera id $c^{(v)}\!\in\!\mathcal{V}$ (left, right, wrist, front, back, head, top), implemented as $U_\ell\!\in\!\mathbb{R}^{|\mathcal{V}|\times d_h}$ for each $\ell\!\in\!\{1,\dots,N_{\text{layers}}\}$ and added to all $d_h$ channels of every visual token’s queries and keys *after* the RoPE rotation of Equation 8. Concretely, let $Q_\ell\!\in\!\mathbb{R}^{N\times h_q\times d_h}$ and $K_\ell\!\in\!\mathbb{R}^{N\times h_{kv}\times d_h}$ be the post-RoPE query and key tensors of layer $\ell$ for a per-step token bag of length $N$, and let $b_\ell^{(v)}\!:=\!U_\ell[c^{(v)}]\!\in\!\mathbb{R}^{d_h}$ be the bias gathered for view $v$. Under grouped-query attention \[4\] with $h_q$ query heads and $h_{kv}$ KV heads sharing the same head dimension $d_h$, the bias is added by the broadcast rule $$\begin{equation}
Q_\ell[n, r, :]\;\mathrel{+}=\;b_\ell^{(v(n))} \quad \forall\,r\!\in\!\{1,\dots,h_q\},
\qquad
K_\ell[n, r, :]\;\mathrel{+}=\;b_\ell^{(v(n))} \quad \forall\,r\!\in\!\{1,\dots,h_{kv}\},
\end{equation}$$ for every visual token index $n$ with view assignment $v(n)$; that is, the same $d_h$-vector $b_\ell^{(v)}$ is broadcast across *all* query heads and *all* KV heads of layer $\ell$, so the table $U_\ell$ has no head dimension and the parameter count is $|\mathcal{V}|\,d_h$ per layer (for the 1B model: $7 \cdot 128 \!=\! 896$ parameters per layer, $40 \cdot 896 \!=\! 35{,}840$ in total). The bias is *not* added to action or state tokens, since these have no view assignment; their post-RoPE queries and keys propagate through the attention block unchanged.

This per-layer additive bias *supplements* the $v$-axis RoPE rotation of Equation 6: under our default strong-view configuration both signals are active, the rotation contributes a relative-view phase to attention scores, and the bias contributes a $d_h$-wide per-layer per-camera offset on top of it. The combination gives a stable handle on viewpoint identity for multi-view planning (Section 2.2); zero initialisation of $U_\ell$ makes loading a checkpoint trained without strong view conditioning a no-op at step $0$.

## 6.3 Attention masking

We use a similar attention mask to V-JEPA 2-AC \[7\] but extend it to multiple views: attention is *timestep-level causal* and restricted to a local temporal window of $8$ timesteps, while within a step all $V H_p W_p$ visual tokens (plus the action and state tokens) attend omnidirectionally (any-to-any). More precisely, the rasterized sequence of tokens has $T \times N_{\text{tok}}$ tokens in total and the token at index $k$ can attend to tokens with indices $j$ such that $\lfloor\frac{k}{N_{\text{tok}}}\rfloor - 7 \leqslant \lfloor\frac{j}{N_{\text{tok}}}\rfloor \leqslant \lfloor\frac{k}{N_{\text{tok}}}\rfloor$. Schematically, this means that packing the sequence as $T$ frame-blocks of size $N_{\mathrm{tok}}$ given by Equation 20, the attention mask between blocks is banded lower-triangular: each block of size $N_{\mathrm{tok}}{\times}N_{\mathrm{tok}}$ is fully attended within the diagonal band of width $W_t$ and zero outside it. This trick makes the computational cost of attention grow linearly as a function of the step number and it alleviates the problem of the position extrapolation – the predicted content quality depends only on the accumulated error, not the ability of the model to extrapolate, because it never observes a sequence longer than the window size. This is a classical trick for language models and world models \[7, 79, 74\]. The bounded window keeps the per-step computational cost of attention constant and makes the predictor KV-cacheable in $\mathcal{O}(W_t \cdot V \cdot H_p \cdot W_p)$ keys per layer; Section 2.2 uses this at deployment.

## 6.4 Per-embodiment input projection

Every embodiment $e$ owns its own input weight matrix $W_a^{(e)}$ in a single multi-embodiment linear projection. The raw action vector $a_t\!\in\!\mathbb{R}^{d_a}$ is zero-padded to a common width $d_a^{\max}$ jointly large enough to absorb the widest action convention in our mixture (Section 2.2; for the 1B run $d_a^{\max}{=}d_s^{\max}{=}64$, set by the chunked DROID `joint_vel` action-key variant which produces an $8\!\cdot\!8\!=\!64$-D mega-action) before projection, $$\begin{equation}
\tilde a_t \;=\; \big[\,a_t \,;\, \bm{0}_{d_a^{\max}-d_a}\,\big] \;\in\; \mathbb{R}^{d_a^{\max}},
\qquad
\mathrm{ActTok}(a_t,e) \;=\; (W_a^{(e)})^{\!\top}\,\tilde a_t \,+\, b_a^{(e)} \,+\, \mathrm{PE}_t^a,
\end{equation}$$ with $W_a^{(e)}\!\in\!\mathbb{R}^{d_a^{\max}\times D}$, and an analogous projection $\mathrm{StTok}(s_t,e)$ for state; $\mathrm{PE}_t^{\{a,s\}}$ are 1-D sin–cos positional embeddings over time. This lets a single predictor consume the heterogeneous action / state conventions of Section 2.2 (chunked DROID controller commands, multi-D AgiBot World dual-arm states, planar Language-Table poses, etc.) without per-embodiment branching at the transformer level: the embodiment identity affects only the input projection.

The action token participates in self-attention as a regular token: the projected vector $\mathrm{ActTok}(a_t,e)$ is concatenated to the per-step token bag and attends to (and is attended by) all visual and state tokens of the same step, and all visual / action / state tokens within the local temporal window $W_t$. The state token participates symmetrically. Token-style conditioning, in contrast to additive action embedding, lets the predictor express step-dependent gating of action effects (e.g., the gripper acting differently early vs. late in a grasp) without inflating the per-step input dimensionality.

## 6.5 Robot-id breakdown

The training mixture spans $12$ physical robotic platforms (the *Total* row of Table 1). We treat each (platform, action-source) pair as a distinct robot id, which yields $|\mathcal{E}|{=}26$ ids, split into $12$ default state-delta ids (one per platform) plus $14$ extra splits for those datasets that ship more than one synchronized controller stream or distinct state convention not collapsed by the action-key pipeline of Section 7.7. Table 5 lists the visible breakdown ($\#$ / Platform / Notes); the internal `embodiment_name` strings used by the training config are collected in the table footnote.

| \# | Platform | Notes |
|:--:|:---|:---|
| *$12$ default state-delta ids (one per physical platform)* |  |  |
| 1 | Franka | DROID, RoboMind-Franka, Roboset, OXE-FMB (default) |
| 2 | Franka + Omron | RoboCasa (action-key) |
| 3 | SO-101 | LeRobot |
| 4 | AgiBot dual-arm (Robotiq) | AgiBot World |
| 5 | AgiBot humanoid | AgiBot World |
| 6 | AgileX (dual-arm) | RoboMind AgileX |
| 7 | WidowX (Bridge) | OXE Bridge, OXE Bridge V2 |
| 8 | Google robot | OXE RT-1, OXE BC-Z |
| 9 | Kuka | OXE QT-Opt, OXE MT-Opt |
| 10 | Planar arm | OXE Language-Table (sim, real) |
| 11 | 1X humanoid | 1X |
| 12 | Baxter | OXE RoboNet (Baxter) |
| *$14$ extra (platform, action-source / state-convention) splits* |  |  |
| 13 | Franka | DROID, joint-state convention |
| 14 | Franka | DROID, cartesian controller actions |
| 15 | Franka | DROID, joint controller actions |
| 16 | Franka | DROID, cartesian-velocity controller actions |
| 17 | Franka | DROID, joint-velocity controller actions |
| 18 | SO-101 | LeRobot, joint-state convention |
| 19 | Franka + Omron | RoboCasa, state-delta convention |
| 20 | Franka | RoboMind-Franka, separate id from generic Franka |
| 21 | Franka | Roboset, separate id from generic Franka |
| 22 | Franka | OXE RoboNet (Franka split) |
| 23 | Franka | OXE FMB, separate id from generic Franka |
| 24 | Sawyer | OXE RoboNet (Sawyer) |
| 25 | WidowX | OXE RoboNet (WidowX) |
| 26 | Kuka | OXE RoboNet (Kuka) |

Table 5: Robot-id breakdown used in this work. The first $12$ rows are default state-delta ids, one per physical platform. The next $14$ rows are extra (platform, action-source) or (platform, state-convention) splits. Total robot ids: $|\mathcal{E}|\!=\!12\!+\!14\!=\!26$.

## 6.6 Predictor scaling sweep

For the scaling study of Section 3, we train $22$M, $50$M, $100$M, $300$M, $1$B, $2$B, $4$B, and $8$B variants with the same block recipe (pre-norm GQA + GELU MLP, factorised 4-axis RoPE on $(t,i,j,v)$ supplemented by the per-block view bias of Equation 9, encoder, padded action / state widths, local temporal window, optimizer schedule). The eight variants differ only in $N_{\text{layers}}$, $D$, and the GQA head counts $(h_q,\,h_{kv})$ (Table 6); the head dimension $d_h{=}128$ and the MLP hidden ratio $4D$ are held constant. The KV head count matches the query head count at the smallest scales and approaches $h_{kv}=h_q/2$ as model size increases.

| Hyperparameter | 22M | 50M | 100M | 300M | 1B | 2B | 4B | 8B | Notation |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Predictor depth | $7$ | $10$ | $14$ | $24$ | $40$ | $40$ | $52$ | $72$ | $N_{\text{layers}}$ |
| Predictor width | $512$ | $640$ | $768$ | $1024$ | $1536$ | $2048$ | $2560$ | $3072$ | $D$ |
| Query heads | $4$ | $5$ | $6$ | $8$ | $12$ | $16$ | $20$ | $24$ | $h_q$ |
| KV heads (GQA) | $4$ | $5$ | $6$ | $8$ | $4$ | $8$ | $10$ | $12$ | $h_{kv}$ |
| Head dim | $128$ | $128$ | $128$ | $128$ | $128$ | $128$ | $128$ | $128$ | $d_h$ |
| MLP hidden ratio | $4$ | $4$ | $4$ | $4$ | $4$ | $4$ | $4$ | $4$ | $r_{\mathrm{ffn}}$ |
| Predictor parameters | $0.02$ B | $0.05$ B | $0.1$ B | $0.3$ B | $1.0$ B | $2.4$ B | $4.4$ B | $8.4$ B | — |
| *Shared across all scales* |  |  |  |  |  |  |  |  |  |
| Encoder (frozen) | V-JEPA 2.1 ViT-G \[66\] | $f$ |  |  |  |  |  |  |  |
| Encoder embed dim | $1664$ | $D_e$ |  |  |  |  |  |  |  |
| Encoder patch / tubelet | $16{\times}16$ / $1$ | — |  |  |  |  |  |  |  |
| Frames per clip | $16$ | $T$ |  |  |  |  |  |  |  |
| Spatial grid (per view) | $15{\times}20$ at $240{\times}320$ | $H_p{\times}W_p$ |  |  |  |  |  |  |  |
| Views per clip | $1$ or $2$ | $V$ |  |  |  |  |  |  |  |
| Action / state width (padded) | $64$ | $d_a^{\max}$, $d_s^{\max}$ |  |  |  |  |  |  |  |
| Action / state tokens per step | $1$ / $1$ | $n_a$, $n_s$ |  |  |  |  |  |  |  |
| Embodiment / camera ids | $26$ / $7$ | $|\mathcal{E}|$, $|\mathcal{V}|$ |  |  |  |  |  |  |  |
| Position encoding | factorised 4-axis RoPE on $(t,i,j,v)$ \[87\] | — |  |  |  |  |  |  |  |
| Per-block view conditioning | additive $U_\ell[c^{(v)}]$ on $q,k$ | $U_\ell$ |  |  |  |  |  |  |  |
| Local temporal window | $8$ frames (causal); spatial $H_p\!\times\!W_p$ and view $V$ unrestricted | $W_t$ |  |  |  |  |  |  |  |
| Output projection | $\mathrm{Linear}(D{\to}D_e) + \mathrm{LayerNorm}$ | $W_\mathrm{out}$ |  |  |  |  |  |  |  |
| Loss | per-token $\ell_1$ on encoder features (Equation 5) | $\mathcal{L}_{\mathrm{TF}}$ |  |  |  |  |  |  |  |
| Rollout steps (training) | $2$ | $K_{\mathrm{ar}}$ |  |  |  |  |  |  |  |

Table 6: Hyperparameters of the RoboJEPA predictor at eight scales (zero-init view bias). Only depth $N_{\text{layers}}$, width $D$, and head counts $(h_q,h_{kv})$ change across scales; everything else (encoder, factorised RoPE on $(t,i,j,v)$, post-RoPE full-head-width view bias, padded action / state widths, local temporal window $W_t$, attention kernel, output projection, training loss) is held fixed. Predictor parameter counts are approximate $D^2 N_{\text{layers}}$-dominated estimates.

# 7 Data: Additional Details

*Expands Section 2.2.* Heterogeneous robot data become a single token stream by being normalized onto a common temporal grid (Section 7.6), a common padded action / state width (Section 7.7), and a common semantic camera vocabulary (Section 7.9). The on-disk format (Section 7.3) and the non-trivial per-dataset conversions needed to reach it (Section 7.4) make this routing reproducible, the view-mixed-rank mixture (Section 7.5) fixes the sampling, and the full per-dataset breakdown lives in Section 7.2.

## 7.1 Dataset mixture and unification

#### Actions.

For most datasets, the per-step action is the difference between consecutive states (which we refer to as the state-delta action): whether it is an end-effector (EEF) absolute pose, absolute joint angles, a commanded motion, or any combination of those for multiarm or wheeled robots. The same demonstration can often be described through several such parameterisations at once (for example joint angle control or EEF pose control), and each one shows the world model the same behavior from a different control perspective, acting as an action-level augmentation. We exploit this: we found it beneficial to train on different action parameterisations of the same embodiment whenever they are available. For example, with the DROID dataset arm we cannot only train on state-delta of the end-effector but also on the velocities of the end-effector or joint angles. Early in the work, we found that this improves the world model at a fixed training compute budget.

In addition to that, different embodiments provide a much richer potential learning signal for world models since they expose manipulation through different action spaces, each following its own unique dynamics and a set of constraints. Therefore, the world model has more potential to learn the underlying physics and dynamics of the world than with one embodiment. We treat each (platform, action-space) pair as a distinct embodiment id, giving $|\mathcal{E}|{=}26$ over the $12$ physical platforms ($26 = 12$ default state-delta ids $+ 14$ extra splits; full enumeration in Table 5).

We use a lean per-embodiment linear projection of actions to facilitate learning a shared latent action tokenization within the world model. The dimensionality of the actions also varies. For the single-arm end-effector delta poses, we use seven dimensions that represent a $6$D translation+rotation and gripper closure. For dual arm platforms (e.g. AgileX in RoboMind or AgiBot World), this gets doubled since we have to control two arms independently. For wheeled platforms, the action space is extended by the commanded actions for the wheeled navigation - for example the RoboCasa platform reserves four actions for navigation atop the standard $7$D EEF control and 1X reserves $2$D for navigation (see more details in Table 7 and Section 7.7).

#### Unification and sampling.

To facilitate efficient training, we convert all datasets into the unified data format. Since datasets are collected with different sensor frequencies, loading continuous chunks of data would often lead to an overly short horizon for prediction. Additionally, different datasets have different motion velocities due to differences in data collection mechnisms – often different teleoperated platforms scale human motion to a faster or slower motion of the robot. Therefore, we employ different frame sampling frequencies for different datasets which we report in Table 7 (see Section 7.6 for details). Each frame is processed via the image embedding of the V-JEPA 2.1 recipe \[66\], whose features performed strongly in policy-based evaluations of latent diffusion world models \[71\] on Bridge V2 \[89\]. To correctly represent the total action between sampled frames, we either use the total measured state delta action or the concatenated chunk of commanded actions between sampled frames when working with commanded actions. The world model does not have a well-defined notion of modeling frequency. Instead, we simply let the world model integrate the total motion represented by the action into the next predicted latent state.

## 7.2 Per-dataset breakdown

Table 1 collapses the OXE, AgiBot World, and RoboMind sub-corpora into single rows. Table 7 gives the full per-dataset breakdown with resolutions and source FPS.

| Dataset | Traj. | Vid. hrs | Act. hrs | Resolution | FPS | Embodiment |
|:---|---:|---:|---:|---:|---:|:---|
| DROID \[56\] | 92k | 414 | 138 | $720{\times}1280$ | 60 | Franka |
| Roboset \[10\] | 73k | 1244 | 380 | $240{\times}424$ | 5 | Franka (Roboset) |
| RoboMind Franka \[94\] | 25k | 92 | 37 | $480{\times}640$ | 30 | Franka |
| RoboMind AgileX \[94\] | 10.3k | 184 | 61 | $480{\times}640$ | 30 | AgileX |
| LeRobot \[18\] | 21.5k | 182 | 93 | $480{\times}640$ | 30 | SO-101 |
| RoboCasa365 \[69\] | 32k | 482 | 482 | $720{\times}1280$ | 20 | Franka + Omron (sim) |
| 1X \[1\] | 23.5k | 90 | 90 | $512{\times}512$ | 30 | 1X humanoid |
| AgiBot World Robotiq \[2\] | 160k | 7951 | 2649 | $480{\times}640$ | 30 | AgiBot dual-arm |
| AgiBot World Humanoid \[2\] | 7.5k | 85 | 85 | $480{\times}640$ | 30 | AgiBot humanoid |
| OXE RT-1 \[14, 73\] | 87k | 105 | 105 | $256{\times}320$ | 10 | Google robot |
| OXE Bridge \[31, 73\] | 25k | 48 | 48 | $480{\times}640$ | 5 | WidowX |
| OXE Bridge V2 \[89, 73\] | 60k | 244 | 121 | $256{\times}256$ | 5 | WidowX |
| OXE QT-Opt \[53, 73\] | 580k | 238 | 238 | $512{\times}640$ | 10 | Kuka |
| OXE MT-Opt \[54, 73\] | 920k | 654 | 654 | $512{\times}640$ | 5 | Kuka |
| OXE RoboNet Franka \[25, 73\] | 7.8k | 196 | 63 | $240{\times}320$ | 1 | Franka |
| OXE RoboNet Baxter \[25, 73\] | 18k | 451 | 145 | $240{\times}320$ | 1 | Baxter |
| OXE RoboNet Sawyer \[25, 73\] | 50k | 1254 | 404 | $240{\times}320$ | 1 | Sawyer |
| OXE RoboNet WidowX \[25, 73\] | 5k | 126 | 40 | $240{\times}320$ | 1 | WidowX |
| OXE RoboNet Kuka \[25, 73\] | 1.6k | 40 | 12 | $240{\times}320$ | 1 | Kuka |
| OXE Language-Table sim \[63, 73\] | 180k | 259 | 259 | $360{\times}640$ | 5 | Planar arm |
| OXE Language-Table real \[63, 73\] | 440k | 392 | 392 | $360{\times}640$ | 5 | Planar arm |
| OXE BC-Z \[52, 73\] | 43.5k | 165 | 165 | $171{\times}213$ | 10 | Google robot |
| OXE FMB \[62, 73\] | 8.6k | 126 | 31 | $171{\times}213$ | 10 | Franka |
| **Total** | **2.8713M** | **15,022** | **6,692** | — | — | 12 platforms |

Table 7: Full per-dataset breakdown of the $23$-dataset, $26$-embodiment mixture. “Act. hrs” counts only frames with synchronized proprioception. The compressed main-text view is Table 1; per-rank sampling weights are in Table 8.

## 7.3 Standardised on-disk format

Every source dataset is re-packaged into a single object-storage layout so that the dataloader does not need per-source branching beyond a thin adapter that emits the standard tuple consumed by the predictor. Each trajectory exposes three groups: an MP4-encoded camera stream per view (`cameras/`), HDF5 datasets holding the native proprioceptive vector (`trajectory/observation/robot_state/`), and, when the source ships a controller stream, raw controller commands (`trajectory/action/`). Episode-level metadata (e.g. DROID `building`/`labs` fields used by the negative filter that drops setup-room recordings) is recorded in a per-dataset `aggregated_metadata.json`; a per-dataset index maps episode ids to S3 paths, episode lengths, and per-camera availability so the sampler operates on this index without touching object storage. Per-clip sampling reads $T{=}16$ frames at the world-model rate (Section 7.6) and $V$ cameras (Section 7.9); intrinsics, extrinsics, and uncalibrated metadata are loaded as NaN-filled placeholders and discarded by the predictor in this configuration.

## 7.4 Per-dataset postprocessing

Beyond the common repackaging of Section 7.3, several datasets require non-trivial numerical, geometric, or video conversions before they can enter the shared token stream. We describe these here grouped by the kind of transformation; the trivial relabelling of fields onto the common schema is omitted.

#### Video decoding and re-encoding.

Every source is emitted as one MP4 per view at its native frame rate (Table 7). Most OXE \[73\] sources ship RLDS/TFDS records with per-step RGB arrays, which we re-encode to MP4 (e.g. $1$ fps for RoboNet \[25\], $5$ fps for Bridge \[31\]/MT-Opt \[54\]/Language-Table \[63\], $10$ fps for RT-1 \[14\]/QT-Opt \[53\]/BC-Z \[52\]/FMB \[62\]). RoboMind \[94\] stores each frame as a JPEG byte-string inside HDF5: we decode every frame individually, falling back to a raw-buffer reshape ($720{\times}1280$ or $480{\times}640$) when the JPEG header is missing, and correct the channel order from BGR to RGB for the real Franka streams (the simulated streams are already RGB). For DROID \[56\] we discard the stereo/SVO recordings and keep the rectified monocular left, right, and wrist MP4 streams. For sources with multiple nominal cameras we detect and drop all-zero (absent) camera streams so they are not written as empty views (e.g. the unused auxiliary cameras in Bridge V2 \[89\]).

#### Forward kinematics for joint-only sources.

Roboset \[10\] and LeRobot \[18\] record only joint encoders, with no end-effector pose. We reconstruct the end-effector Cartesian pose with a differentiable forward-kinematics model of the corresponding arm (a Franka Panda for Roboset, the SO-101 URDF for LeRobot), applied to both the state trajectory and, for Roboset, the commanded-joint trajectory to recover a Cartesian action. LeRobot joint encoders are first converted from degrees to radians. For Roboset we additionally apply constant per-joint offsets (a $+\pi/2$ shift on the wrist joints of both state and action, and a $-\pi/2$ shift on one action joint) so that the joint zero convention matches the URDF used by the kinematics model.

#### Orientation representation.

Sources that store the end-effector orientation as a quaternion (RT-1, QT-Opt, MT-Opt, FMB, the simulated RoboMind Franka split) and the forward-kinematics outputs above are all converted to an $xyz$ Euler parameterisation, so that the entire mixture shares a single $3$-D translation $+$ $3$-D Euler orientation convention for end-effector poses.

#### Gripper normalisation.

Gripper signals are placed on a common $[0,1]$ closedness scale. Roboset state grippers are divided by their observed open width ($0.8305$) and clipped to $[0,1]$, and its command grippers are affinely mapped from $[-1,1]$ to $[0,1]$. WidowX sources (Bridge and Bridge V2) invert and clip the raw gripper signal, $g \leftarrow 1-\mathrm{clip}(g,0,1)$, so that larger values consistently denote a more closed gripper.

#### Multi-arm and humanoid assembly.

Bimanual and humanoid embodiments are assembled into a single per-step vector. For the RoboMind AgileX dual-arm platform we concatenate the left and right end-effector poses and the left and right arm joints, taking each arm’s last joint as its gripper. Bridge (v1) actions, which are stored as separate translation and rotation-delta fields, are concatenated into a single delta-pose action vector, and BC-Z end-effector poses are assembled from separately stored translation and axis-angle observations.

## 7.5 View-mixed-rank training: mixture composition

The 1B run uses $W_{\mathrm{ddp}}{=}256$ data-parallel ranks (32 nodes $\times$ 8 H100s), partitioned into two equally sized *view-groups*:

- **Two-view group** (ranks $0{\dots}127$): each rank loads $V_g{=}2$ camera views per clip with $B_g{=}2$ clips per microbatch and gradient accumulation $K_g{=}1$, contributing $4$ view-clips per rank per step, i.e. $512$ view-clips group-wide.

- **One-view group** (ranks $128{\dots}255$): each rank loads $V_g{=}1$ view per clip with $B_g{=}2$, $K_g{=}1$, contributing $2$ view-clips per rank per step, i.e. $256$ view-clips group-wide.

This yields the effective per-step batch of $768$ view-clips ($512$ clips) derived in Section 8.1 (Equation 13). The two groups share predictor parameters and step the optimizer in lockstep.

Table 8 lists the per-(dataset, action-source) sampling weights for both groups in a single table, together with the per-row total. The top block lists datasets that ship two reliably informative external cameras and feed both groups; the lower block lists single-camera sources that feed only the 1-view group. For datasets appearing in both groups, the 1-view rank uses a contracted camera regex selected so that the rank still sees a representative external view (e.g. left/right exterior for DROID excludes the wrist; AgiBot World Robotiq is restricted to its head-mounted RGB stream).

|  |  |  |  |  |
|:---|---:|---:|---:|---:|
| Dataset (action-source) | 1-view weight | 2-view weight | Total |  |
| weight |  |  |  |  |
| 5-5 DROID (state-delta cartesian) | $0.0233$ | $0.0306$ | $0.0282$ | 0.1692 |
| DROID (state-delta joints) | $0.0233$ | $0.0306$ | $0.0282$ |  |
| DROID (action-key cartesian) | $0.0233$ | $0.0306$ | $0.0282$ |  |
| DROID (action-key joints) | $0.0233$ | $0.0306$ | $0.0282$ |  |
| DROID (action-key cartesian-vel) | $0.0233$ | $0.0306$ | $0.0282$ |  |
| DROID (action-key joint-vel) | $0.0233$ | $0.0306$ | $0.0282$ |  |
| 5-5 LeRobot (cartesian) | $0.0103$ | $0.0135$ | $0.0124$ | 0.0248 |
| LeRobot (joints) | $0.0103$ | $0.0135$ | $0.0124$ |  |
| 5-5 AgiBot World Robotiq | $0.4478$ | $0.5878$ | $0.5411$ |  |
| RoboMind AgileX | $0.0104$ | $0.0136$ | $0.0125$ |  |
| 5-5 RoboCasa (action-key) | $0.0271$ | $0.0356$ | $0.0328$ | 0.0656 |
| RoboCasa (state-delta) | $0.0271$ | $0.0356$ | $0.0328$ |  |
| 5-5 Roboset | $0.0701$ | $0.0920$ | $0.0847$ |  |
| OXE Bridge V2 | $0.0137$ | $0.0180$ | $0.0166$ |  |
| RoboMind Franka | $0.0052$ | $0.0068$ | $0.0063$ |  |
| OXE RT-1 | $0.0059$ | — | $0.0020$ |  |
| OXE Bridge | $0.0027$ | — | $0.0009$ |  |
| OXE QT-Opt | $0.0134$ | — | $0.0045$ |  |
| OXE MT-Opt | $0.0368$ | — | $0.0123$ |  |
| OXE RoboNet Franka | $0.0110$ | — | $0.0037$ |  |
| OXE RoboNet Baxter | $0.0254$ | — | $0.0085$ |  |
| OXE RoboNet Sawyer | $0.0706$ | — | $0.0235$ |  |
| OXE RoboNet WidowX | $0.0071$ | — | $0.0024$ |  |
| OXE RoboNet Kuka | $0.0023$ | — | $0.0008$ |  |
| OXE Language-Table sim | $0.0146$ | — | $0.0049$ |  |
| OXE Language-Table real | $0.0221$ | — | $0.0074$ |  |
| OXE BC-Z | $0.0093$ | — | $0.0031$ |  |
| OXE FMB | $0.0071$ | — | $0.0024$ |  |
| 1X | $0.0051$ | — | $0.0017$ |  |
| AgiBot World Humanoid | $0.0048$ | — | $0.0016$ |  |
| **Group total** | **1.0000** | **1.0000** | — |  |

Table 8: Sampling weights for the 1-view and 2-view groups of the 1B run. The top block lists datasets that ship two reliably informative external cameras and feed both groups; the lower block lists single-camera sources that feed only the 1-view group. DROID and RoboCasa appear under multiple (platform, action-source) pairs — each one is a distinct embodiment id with its own per-embodiment input projection (Section 7.7) — but all variants share the same underlying source episodes.

#### Effective per-step mixture.

At the clip level the split is $50/50$; at the *token-with-loss* level the run sees $\tfrac{2}{3}$ of the signal at $V{=}2$ (the $V{=}2$ clips contribute two view-clips each). Both view counts therefore appear in every optimizer step, so the per-block view conditioning (Equation 9) and the factorised RoPE of Section 2.1 are jointly exposed to both regimes rather than separated by curriculum.

## 7.6 Frame rate, decimation and the per-frame mask

Every dataset is normalized to a target world-model rate $f_{\text{wm}}$ that determines the temporal stride between consecutive frames in a clip. Source FPS varies by two orders of magnitude across the mixture (Table 7): $1$ Hz for OXE RoboNet, $5$–$10$ Hz for most OXE sources, $20$–$30$ Hz for RoboCasa / RoboMind / AgiBot / LeRobot, $60$ Hz for DROID. The loader decimates by the integer factor $c \;=\; \lceil f_{\text{raw}} / f_{\text{wm}} \rceil$ and indexes frames as `np.arange(start_frame, end_frame, c)`, so one predictor step always corresponds to a fixed $1/f_{\text{wm}}$ of robot wall-clock regardless of source FPS. Trajectories whose effective length falls below $T{=}16$ are right-padded with zero frames, and a per-frame mask $$\begin{equation}
m_{t,v} \;=\; \mathbb{1}[\text{frame }(t,v)\text{ is a real, non-padded sample}]
\;\in\;\{0,1\}
\end{equation}$$ is propagated to the loss — the same $m_{t,v}$ that gates the masked $\ell_1$ in Equation 5 and the rollout objective in Section 2.2. Within a single clip the mask is the same across views, $m_{t,v}\!\equiv\!m_t$, because clip-level padding is applied symmetrically to all $V$ streams; we keep the per-view subscript in Equation 5 for notational consistency with the $V{=}1$ vs $V{=}2$ rank groups.

#### Rate bridge $f_{\text{wm}}\!\to\!f_{\text{ctrl}}$ at deployment.

At deployment the Franka controller of Section 2.2 runs at $f_{\text{ctrl}}{=}10$ Hz while the world model operates at $f_{\text{wm}}{=}5$ Hz. The planner replans on every other controller tick and the $7$-D end-effector delta returned by the planner is split into $f_{\text{ctrl}}/f_{\text{wm}}{=}2$ equal sub-steps emitted back-to-back; this keeps training and deployment aligned on the same $200$ ms predictor stride and isolates the controller from the world-model rate.

## 7.7 Action conditioning details

The mixture exposes two complementary action-vector pipelines per (dataset, action-source) pair. Each pair is a distinct *embodiment id* from the $|\mathcal{E}|{=}26$ registry consumed by the predictor’s per-embodiment input projection (Section 2.1); duplicates of the same physical platform under different action sources (e.g. the six DROID embodiments listed in Table 8) share encoder inputs but learn distinct $W_a^{(e)}$, $W_s^{(e)}$ slices.

#### State-delta pipeline (default).

For most datasets the per-step action is computed as a finite difference of the synchronized state trajectory: $\Delta x_t \in \mathbb{R}^3$ for the end-effector position, $\Delta R_t \in \mathfrak{so}(3)$ for orientation (computed in the Lie algebra so that the magnitude is independent of the rotation representation used by the source), and a scalar $\Delta g_t$ for the gripper. The vector concatenates these into a per-platform native width: $7$-D for the standard Franka / Bridge / Kuka end-effector, $14$-D for AgileX (two end-effectors), $23$-D for AgiBot dual-arm, $25$-D for the 1X humanoid, and so on across the mixture.

#### Action-key pipeline (high-rate sources).

For datasets that ship a high-rate controller stream — DROID (four cartesian / joint, position / velocity variants) and RoboCasa (cartesian-position) — the loader instead reads the raw controller stream at $f_{\text{raw}}$ and concatenates the $f_{\text{raw}}/f_{\text{wm}}$ sub-step commands within one world-model step into a single per-step vector. For DROID at $60\!\to\!7.5$ Hz this yields a chunk of $8$ controller commands per predictor step (up to $8{\times}8{=}64$ dimensions); for RoboCasa at $20\!\to\!5$ Hz it yields a chunk of $4$ commands. This recovers the high-frequency controller signal (which the world model must match if its rollout is to drive a downstream planner — Section 2.2) without changing the $f_{\text{wm}}$ stride at which video features are produced.

#### Padding to $d_a^{\max}{=}64$ and per-embodiment projection.

To batch heterogeneous embodiments together within a single rank’s microbatch, every per-step action vector — whether a single state-delta or an action-key chunk — is right-zero-padded to the fixed width $d_a^{\max}{=}64$ used by the predictor’s per-embodiment input projection. The width $64$ is chosen jointly to absorb the widest native state-delta (the $25$-D 1X humanoid) and the largest action-key chunk emitted by the pipeline above. The per-embodiment projection $W_a^{(e)}\!\in\!\mathbb{R}^{D\times d_a^{\max}}$ is a multi-embodiment linear (a single $|\mathcal{E}|\!\times\!D\!\times\!d_a^{\max}$ weight tensor indexed by embodiment id) that recovers the native action space from the padded slot. The same construction is mirrored on the proprioceptive side ($d_s^{\max}$, $W_s^{(e)}$); the action and state tokens enter the predictor as $n_a{=}n_s{=}1$ tokens per step in Equation 20.

At deployment the planner of Section 2.2 targets a single Franka-style $7$-D end-effector delta convention, so the action dimensionality the user sees on a real robot is fixed regardless of which subset of the mixture trained the model. The deployment pipeline mirrors the training-time padding and embodiment-id lookup exactly, so the projection $W_a^{(e)}$ used at planning time is the same one trained against the corresponding state-delta variant.

## 7.8 Image preprocessing

The video tensor returned by the loader has shape $[C, V, T, H_{\text{img}}, W_{\text{img}}]$ with $C{=}3$, $V\!\in\!\{1,2\}$ and $T{=}16$ frames at $f_{\text{wm}}$. Spatial cropping follows the V-JEPA 2.1 input recipe \[66\]: at training time each clip is randomly resized with aspect ratio sampled from $[1.333, 1.777]$ and area scale sampled from $[0.5, 1.0]$, then center-cropped to $240{\times}320$, while at evaluation we use a deterministic $1.0/1.0$-scale crop of the same size. Random horizontal flips, auto-augmentation, motion shift and random erasing are disabled to avoid distorting end-effector geometry. Frames are normalized with the standard ImageNet statistics \[28\] expected by the V-JEPA 2.1 encoder \[66\], and the resulting $240{\times}320$ tensor is fed to the frozen encoder which produces an $H_p{\times}W_p{=}15{\times}20$ patch grid with $D_e{=}1664$ channels per patch.

## 7.9 Per-camera enumeration

Every physical camera in the mixture is mapped at load time to one of $|\mathcal{V}|{=}7$ semantic camera ids by a per-dataset regex map. Cameras with the same semantic role (e.g. all left-exterior cameras across DROID, Roboset, RoboMind, RoboCasa, OXE FMB) are mapped to the same id and therefore share the learned per-block view bias of Equation 9 regardless of which dataset they come from or whether the rank is $V{=}1$ or $V{=}2$. Table 9 reports the mapping in transposed form (semantic ids run across columns, datasets down rows).

|  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Semantic id $c$ | $0$ | $1$ | $2$ | $3$ | $4$ | $5$ | $6$ |
| Role | Left exterior | Right exterior | Wrist / eye-in-hand | Head / front-facing | Default / unmapped | Top-down | Planar-arm overhead |
| DROID | `left` | `right` | `wrist` | — | — | — | — |
| Roboset | `left` | `right` | `wrist` | — | — | `top` | — |
| RoboMind | `camera_left` | `camera_right` | — | `camera_front` | — | `camera_top` | — |
| RoboMind AgileX | — | — | `camera_{left,right}_wrist` | `camera_front` | — | — | — |
| RoboCasa | `robot0_agentview_left` | `robot0_agentview_right` | `robot0_eye_in_hand` | — | — | — | — |
| OXE FMB | `left` | `right` | — | — | — | — | — |
| OXE Bridge | — | `right` | — | — | — | — | — |
| OXE Bridge V2 | — | `right_back` | — | — | `camera{1,2}` | — | — |
| OXE RT-1 | — | — | — | `back` | — | — | — |
| OXE BC-Z | — | — | — | `back` | — | — | — |
| OXE RoboNet | — | — | — | — | `.*` | — | — |
| OXE Language-Table | — | — | — | — | — | — | `front` |
| LeRobot | — | — | — | — | `.*` | — | — |
| AgiBot World | — | — | `hand_{left,right}_color` | `head_color` | — | — | — |
| 1X | — | — | — | `front` | — | — | — |

Table 9: Mapping from raw per-dataset camera names to the $|\mathcal{V}|{=}7$ semantic camera ids consumed by the predictor’s per-block view conditioning (Equation 9). Rows are datasets; columns are semantic ids; each cell shows the raw camera name(s) routed to that id by the per-dataset regex. After regex matching, only the semantic id $c\!\in\!\{0,\dots,6\}$ is consumed by the predictor’s per-block view bias $U_\ell[c^{(v)}]$; the original camera names are not seen by the model. The *Default / unmapped* bucket (id $4$) collects sources that emit a single generic camera (LeRobot, OXE RoboNet) or a non-canonical camera label (OXE Bridge V2 `camera{1,2}`) for which no semantic role is reliably consistent across the corpus.

# 8 Training: Additional Details

*Expands Section 2.2.* We document the per-rank batch decomposition across view-groups (Section 8.1). The loss is defined once in Equation 5.

We use data parallelism for models up to $2$B parameters and FSDP2 for the $4$B and $8$B models during pretraining and short-horizon prediction training. For long-horizon prediction finetuning, we instead use data parallelism combined with tensor parallelism ($\mathrm{tp}{=}2$) for the $4$B and $8$B models. Sharing each sequence across two tensor-parallel GPUs allows an effective per-GPU batch size below one sequence in the most memory-intensive group (two-view, high-resolution), accommodating the $K{=}10$ autoregressive rollout used during this cooldown.

## 8.1 Per-rank batch decomposition and view groups

The dataloader of Section 2.2 partitions the $W_{\mathrm{ddp}}{=}256$ DDP ranks into $G_v{=}2$ *view-groups*, indexed by $g\!\in\!\{1,2\}$. Group $g$ owns $R_g{=}128$ ranks, processes clips with $V_g$ cameras ($V_1{=}1$, $V_2{=}2$), and runs $K_g$ gradient-accumulation microbatches per optimizer step ($K_1{=}K_2{=}1$ for the 1B run, but the same code path supports $K_g{>}1$ on memory-constrained configurations). Each microbatch on a rank in group $g$ contains $B_g$ clips ($B_2{=}2$ for $g{=}2$, $B_1{=}2$ for $g{=}1$). The effective number of clip-views consumed per optimizer step is therefore $$\begin{equation}
N_{\mathrm{cv}}^{\mathrm{eff}}
\;=\;
\sum_{g=1}^{G_v} R_g \cdot K_g \cdot B_g \cdot V_g
\;=\;
128\!\cdot\!1\!\cdot\!2\!\cdot\!1
\;+\;
128\!\cdot\!1\!\cdot\!2\!\cdot\!2
\;=\;
768,
\end{equation}$$ i.e. $256$ single-view clips and $256$ two-view clips ($512$ clips, $768$ clip-views) per optimizer step. Because the encoder is run per-view independently, the encoder forward sees the full $768$ clip-views; the predictor processes each clip as a single sequence of $T\!\cdot\!(V_g H_p W_p + n_a + n_s)$ tokens (concretely $16\cdot 302$ for $g{=}1$ and $16\cdot 602$ for $g{=}2$ with the geometry of Table 6).

## 8.2 Cooldown phase

The schedule of Section 2.2 is warmup–stable–decay (WSD) \[50\]: warmup linear $0\!\to\!\eta$, then a long stable phase held flat at $\eta{=}5{\times}10^{-5}$, then a *cooldown* (decay) phase. We do not run cooldown inline; instead we resume the final stable-phase checkpoint as a fresh job that (i) swaps the optimizer schedulers to a linear LR cooldown paired with a constant weight-decay schedule, (ii) raises the autoregressive rollout horizon from $K_{\mathrm{ar}}{=}2$ to $K_{\mathrm{ar}}{=}10$, and (iii) re-partitions the ranks into four view$\times$resolution groups. The LR decays as $\eta_t = \eta\,(1 - \min(t, N_{\mathrm{cool}})/N_{\mathrm{cool}})$ with $N_{\mathrm{cool}}{=}5000$ optimizer steps, reaching $0$ at the end; weight decay stays at $0.1$ throughout (the cooldown is a pure LR sweep), and the per-group $\mu$P `lr_scale` factors are preserved.

#### Four view$\times$resolution groups.

During cooldown the two view-groups of Section 8.1 are each split by input resolution, giving four groups that evenly partition the world ($25\%$ of ranks each on the $128$-rank 1B cooldown): two-view $240{\times}320$, two-view $480{\times}640$, one-view $240{\times}320$, and one-view $480{\times}640$. The predictor and the frozen V-JEPA 2.1 encoder are unchanged: at $480{\times}640$ the encoder’s $16{\times}16$ patching yields a $30{\times}40$ grid, i.e. $H_p W_p{=}1200$ tokens per view per frame versus $300$ at $240{\times}320$ (a $4\times$ increase), and the predictor’s factorised RoPE (Section 6.1) interpolates to the larger grid with no new parameters. High-resolution groups use a smaller per-rank batch and matched gradient accumulation to keep per-GPU memory within budget; the gradient-synchronization machinery is unchanged, now aggregating four groups instead of two in the single per-step all-reduce.

## 8.3 Training hyperparameters

Table 10 lists the loss, optimizer, and cooldown settings for the $1$B predictor, complementing the model configurations in Table 6.

| Hyperparameter | Symbol | Value |
|:---|:---|:---|
| *Loss (defined once in Equation 5)* |  |  |
| Pre-loss normalization | $\mathrm{LN}_0$ | parameter-free LayerNorm on $D_e$ |
| Rollout step index | $\tau\!\in\!\{0,\dots,K_{\mathrm{ar}}\}$ | — |
| Rollout prefix sampling | $\tau_0$ | uniform on $\{0,\dots,T{-}K_{\mathrm{ar}}\}$ |
| Recurrent rollout input | — | detached from autograd graph |
| Rollout / TF mixing | — | $\tfrac{1}{2}\!:\!\tfrac{1}{2}$ |
| *Optimiser (AdamW \[61\])* |  |  |
| $(\beta_1,\beta_2)$ | — | $(0.9,\,0.95)$ |
| Numerical floor | $\varepsilon$ | $10^{-8}$ |
| Learning rate (peak, held flat) | $\eta$ | $5\!\times\!10^{-5}$ |
| Schedule | — | warmup $\to$ flat (stable) $\to$ linear cooldown (WSD \[50\]) |
| Warm-up (epochs) | $W_{\mathrm{warm}}$ | $10$ |
| Weight decay (constant) | — | $0.1$ |
| Decay-group scope | — | all $\geq\!2$-D parameter tensors |
| No-decay scope | — | biases, $1$-D LayerNorm, view-bias table $U_\ell$, per-embodiment input projections, RoPE buffers |
| Gradient clipping (global $\ell_2$) | — | $1.0$ |
| *Cooldown phase (Section 8.2), resumed from stable-phase checkpoint* |  |  |
| Cooldown steps | $N_{\mathrm{cool}}$ | $5000$ |
| LR schedule (cooldown) | — | linear $\eta\!\to\!0$ over $N_{\mathrm{cool}}$ |
| Weight decay (cooldown) | — | held constant at $0.1$ |
| Rollout horizon (cooldown) | $K_{\mathrm{ar}}$ | $10$ |
| View$\times$resolution groups | — | $4$: $\{1,2\}$-view $\times\,\{240{\times}320,\,480{\times}640\}$ |
| High-res grid / tokens per view-frame | $H_p{\times}W_p$ | $30{\times}40 = 1200$ ($4\times$ base $15{\times}20$) |

Table 10: Additional training hyperparameters for the 1B-predictor RoboJEPA run, covering the loss, optimizer, and cooldown configuration. Settings already listed in Table 6, including the loss type and pretraining rollout horizon, are omitted here. The loss is defined in Equation 5, and AdamW follows Loshchilov and Hutter \[61\].

## 8.4 DROID 3-view Finetuning at 720$\times$1280

We additionally finetune a high-resolution DROID world model. It initializes from the $8$B long-horizon prediction training checkpoint at $300{,}000$ pretraining steps (Section 15.3), and the only things we change relative to the scaling runs are the input resolution and the number of views. Training uses DROID \[56\] only, with three fixed views at $720{\times}1280$ resolution over $16$ timesteps. The three views are the exterior-left, exterior-right, and wrist cameras, selected in this fixed order; this is unlike pretraining, where the views are sampled in a random order. With patch size $16$, each $720{\times}1280$ view becomes a $45{\times}80{=}3{,}600$-token grid, so a full sequence is about $170{,}000$ input tokens. At this resolution the model would also generate more than $10{,}000$ tokens per forward pass, which highlights the utility of a feedforward world model that predicts all next-frame tokens in one pass.

We keep the same world-model objective as in pretraining but with a $K{=}10$-step autoregressive rollout. We train for $2{,}000$ optimizer steps on $256$ GPUs (tensor-parallel $\mathrm{tp}{=}4$, giving $64$ data-parallel replicas and a global batch of $64$ sequences) with AdamW (weight decay $0.1$, gradient clipping), warming the learning rate up to $5{\times}10^{-5}$ over $140$ optimization steps and then decaying it with a cosine schedule over the remaining steps. The per-step compute of this stage is the finetune row of Table 20.

# 9 Diffusion Decoder: Additional Details

*Expands Section 2.3.*

#### Role and rate hierarchy.

The world model produces dense V-JEPA features at $f_{\mathrm{wm}}{=}5$ Hz, i.e. one feature frame for every fourth RGB frame; the Cosmos tokenizer compresses the raw video time axis by $4{\times}$, so each Cosmos latent frame aligns with exactly one V-JEPA frame. The decoder therefore does two jobs at once — *reconstruct* the appearance the V-JEPA features already encode, and *imagine* the three RGB frames of motion between consecutive V-JEPA frames. Because $f_{\mathrm{wm}}$ is low, the inter-frame motion the decoder needs to fabricate is small, which is why a relatively small DiT (${\sim}800$M parameters) suffices for $240{\times}320$ video.

#### Visualisation-only.

The decoder $D_\phi$ is used *only for visualization*: it is never invoked inside CEM, and no gradient flows between it and the world model. Its training data is exclusively frozen V-JEPA 2.1 encoder features \[66\]; the encoder, the predictor of Section 2.1, and both halves of the Cosmos-0.1-Tokenizer-CV4x8x8 \[72\] are all frozen, and the only trainable parameters are those of $D_\phi$ itself.

#### Frame alignment between V-JEPA and Cosmos.

Throughout this appendix a decoder clip spans $T_{\text{dec}}$ V-JEPA steps ($T_{\text{dec}}{=}8$ in our experiments) and $\nu\!\in\!\{0,\dots,T_{\text{dec}}\}$ indexes its frames (we reserve the symbol $f$ for the frozen V-JEPA encoder). To keep the two grids exactly aligned, the dataloader loads video at two frame rates simultaneously: a high-fps stream of $4T_{\text{dec}}{+}1$ RGB frames that the Cosmos encoder compresses into the latents to be denoised, and a low-fps stream of every fourth frame, i.e. the $T_{\text{dec}}{+}1$ RGB frames $0, 4, \dots, 4T_{\text{dec}}$, that the V-JEPA encoder turns into conditioning features. Because the Cosmos tokenizer downsamples space by $8\times$ and time by $4\times$, encoding the first frame on its own, the $4T_{\text{dec}}{+}1$ RGB frames yield $T_{\text{dec}}{+}1$ Cosmos latent frames of shape $H_p{\times}W_p$ with 16 latent channels. The frame-rate multiplier equals the tokenizer’s $4{\times}$ temporal compression, so each Cosmos latent frame $\nu$ corresponds to exactly one V-JEPA frame $z_\nu$; for $T_{\text{dec}}{=}8$ the clip has $9$ V-JEPA frames (RGB frames $0, 4, \dots, 32$), $33$ RGB frames and $9$ Cosmos latent frames. Operating in this $8{\times}8{\times}4$-compressed latent space, rather than on pixels, is what makes training a transformer denoiser on $240{\times}320$ video tractable on a single node.

#### DiT denoiser architecture.

$D_\phi$ is a PixArt-style diffusion transformer \[77, 21\] with $L{=}32$ blocks of hidden dimension $d{=}1280$. Each block uses grouped-query attention \[4\] with $20$ query heads and $10$ KV heads, an MLP ratio of $4.0$, and rotary position embeddings \[87\] on the attention queries and keys. Self-attention is restricted to a *local temporal window* of $W_\tau{=}4$ Cosmos frames (full attention across the spatial $H_p{\times}W_p$ grid), which keeps the computational cost per token linear in the clip length and admits an efficient block-sparse mask while encouraging local temporal coherence. This $W_\tau{=}4$ window acts on Cosmos latents (themselves $4{\times}$ temporally compressed) and is distinct from the predictor’s $W_t{=}8$-V-JEPA-frame window of Section 2.1.

#### Conditioning.

The V-JEPA features $z_{0:T_{\text{dec}}}$ enter $D_\phi$ through dense spatial concat conditioning. The features are upsampled with nearest-neighbour interpolation to the Cosmos grid (in space; in time the two grids already match one-to-one) and concatenated, along the channel axis, with the patchified noisy Cosmos input; a learned linear $\mathrm{Linear}(d{+}1664)\!\to\!d$ then mixes the two streams into the input token embeddings of the first DiT block. The adaLN modulation \[77\] of every DiT block is conditioned only on the diffusion noise level: for each Cosmos frame $\nu$, the embedding of its timestep $t_\nu$ produces six per-block parameters $(\text{shift}_{\text{attn}}, \text{scale}_{\text{attn}}, \text{gate}_{\text{attn}}, \text{shift}_{\text{ffn}}, \text{scale}_{\text{ffn}}, \text{gate}_{\text{ffn}})$ that modulate both the attention and FFN sub-layers for that frame. Concretely, with input tokens $h\in\mathbb{R}^{B\times T\times N\times d}$, $$\begin{equation}
h' \;=\; \text{gate}\,\odot\,\text{Sublayer}\!\big(\text{LN}(h)\odot(1{+}\text{scale}) + \text{shift}\big) \;+\; h ,
\end{equation}$$ applied per Cosmos frame before flattening back to the joint $(T\!\cdot\!N)$-token sequence consumed by attention.

#### Training objective.

We train $D_\phi$ with a standard DDPM \[46\] forward process applied to the Cosmos latents. Let $t_\nu \!\sim\! \mathcal{U}\{0,\dots,K{-}1\}$ denote the diffusion timestep sampled independently for each frame $\nu$, following diffusion forcing \[20\]. With a noise schedule $\bar\alpha_t$, the per-frame forward corruption is $$\begin{equation}
x_{t_\nu}^{(\nu)} \;=\; \sqrt{\bar\alpha_{t_\nu}}\;x_0^{(\nu)} \;+\; \sqrt{1-\bar\alpha_{t_\nu}}\;\epsilon^{(\nu)}, \quad \epsilon^{(\nu)} \sim \mathcal{N}(0, I) .
\end{equation}$$ Unlike the original $\epsilon$-parameterisation of Ho et al. \[46\], the network directly predicts the clean signal $\hat x_0^{(\nu)} = D_\phi(x_{t_\nu}^{(\nu)}, t_\nu, z)$. The training loss sums per-frame $x_0$-MSE terms, with $t_\nu$ promoted to a per-frame random variable inside the expectation: $$\begin{equation}
\mathcal{L}_{\text{dec}}(\phi)
\;=\;
\mathbb{E}_{x_0,\;\{t_\nu\overset{\text{iid}}{\sim}\mathcal{U}\{0,\ldots,K-1\}\}_{\nu},\;\epsilon,\;z}
\!\left[\,\sum_{\nu}\big\lVert
D_\phi(x_{t_\nu}^{(\nu)}, t_\nu, z) - x_0^{(\nu)}
\big\rVert_2^2\,\right] .
\end{equation}$$ We use unweighted $x_0$-MSE, with no additional timestep-dependent weighting. For equivalent $x_0$ and $\epsilon$ predictions at $0<\bar\alpha_t<1$, the squared errors satisfy $\|\hat x_0-x_0\|^2 = \frac{1-\bar\alpha_t}{\bar\alpha_t}\|\hat\epsilon-\epsilon\|^2$. Thus, expressed as an $\epsilon$-prediction loss, this corresponds to inverse-SNR weighting, emphasizing high-noise rather than low-noise timesteps. The condition $z$ is dropped to the zero vector independently per sample with probability $p_{\text{drop}}{=}0.1$ during training to support classifier-free guidance \[45\], although in practice we use a guidance scale of $w{=}1.0$ (no guidance) by default since this is the most faithful for visualization. We use the log-SNR-parameterised cosine schedule of Simple Diffusion \[48\] in preference to the cosine schedule of IDDPM \[70\]: parameterising in log-SNR gives finer control over the signal-to-noise trajectory and avoids the degenerate near-zero-SNR behavior at $t\!\to\!K{-}1$ that the IDDPM schedule exhibits. We use $K{=}1000$ training timesteps and enforce zero terminal SNR following Lin et al. \[60\]; the per-frame independent $t_\nu$-sampling above is what makes the trained denoiser robust to mixed noise levels and, in turn, what enables prefix-conditioned generation at inference time.

#### Sampling.

Despite training with $K{=}1000$ DDPM steps, at inference we run only **2** DDIM steps \[86\] from $x_{K-1}\!\sim\!\mathcal{N}(0,I)$ per Cosmos frame and pipe the result through the frozen Cosmos decoder to pixels. We attribute this to the strength of the V-JEPA conditioning: dense V-JEPA 2.1 features already pin down most of the appearance, so the denoiser’s effective conditional distribution is nearly unimodal and its sampling path nearly straight. For streaming generation we keep the same local-window KV cache as the predictor (Section 13) and write each new frame’s keys/values only on the last DDIM step so the cache never holds noisy activations; the streaming sampler runs at $4$ DDIM steps per new frame, the small overhead buying robustness to the cache turnover. AOT compilation of $D_\phi$ for offline visualization is described alongside the predictor’s compilation pipeline in Section 14; all decoder hyperparameters are collected in Table 11.

| Hyperparameter | Symbol | Value |
|:---|:---|:---|
| *Architecture* |  |  |
| DiT depth | $L$ |  |
| Hidden dim | $d$ |  |
| Query / KV heads | – | / 10 (GQA, \[4\]) |
| MLP ratio | – |  |
| Cosmos latent channels | – |  |
| V-JEPA 2.1 condition dim | $D_e$ |  |
| Local temporal attention window | $W_\tau$ | Cosmos frames |
| Position encoding | – | RoPE \[87\] |
| Total trainable parameters | – | $\sim$800 M |
| *Diffusion training* |  |  |
| V-JEPA steps per decoder clip | $T_{\text{dec}}$ | ($9$ V-JEPA / $9$ Cosmos frames) |
| Diffusion steps (training) | $K$ |  |
| Noise schedule | – | cosine simple-diffusion \[48\] |
| Terminal SNR | – | enforced to $0$ \[60\] |
| Per-frame timesteps | – | diffusion forcing \[20\] |
| Parameterisation | – | $x_0$-prediction |
| Condition dropout (CFG training) | $p_{\text{drop}}$ | $0.1$ |
| *Optimisation* |  |  |
| Optimiser | – | AdamW, $\beta{=}(0.9, 0.95)$ |
| Learning rate | $\eta$ | $10^{-4}$ (constant) |
| Grad clip | – | $1.0$ |
| Precision | – | bfloat16 mixed |
| *Sampling* |  |  |
| DDIM steps (inference, default / streaming KV-cached) | – | $\mathbf{2}$ / $4$ |
| Temporal upsampling (V-JEPA $\to$ RGB) | – | $4{\times}$ |
| Guidance scale | $w$ | $1.0$ (default) |

Table 11: Diffusion-decoder hyperparameters. The decoder is trained on frozen V-JEPA 2.1 encoder features only; the world model, V-JEPA encoder, and Cosmos tokenizer \[72\] are frozen, with no gradient flow between the decoder and the world model. The local temporal window $W_\tau{=}4$ acts on Cosmos latents (themselves $4{\times}$ temporally compressed) and is distinct from the predictor’s $W_t{=}8$-frame window over V-JEPA features (Section 2.1).

![](images/63ab2d8d0cb0ca79686309a215ba367932ea387c29131c017796aa2f688dcfff.webp)

Figure 11: High Resolution 720p World Model Imagination Rollout.

# 10 Qualitative World-Model Imagination Examples

*Model-size comparison filmstrips.* Each figure seeds RoboJEPA with the initial frame(s) of a held-out episode, replays the recorded actions, and shows the decoded imagination for every model size ($22$M–$8$B) alongside the ground-truth (GT) video. Rows are ordered smallest-to-largest with **GT at the bottom**, directly beneath the $8$B model for the most direct comparison; each row is sampled at $k{=}5$ equal-time columns spanning the first $20$ s of the rollout. *Big* figures are decoded at the $480{\times}640$ encoder resolution and *small* at $240{\times}320$; the number of camera views is fixed per embodiment.

## 10.1 Large resolution ($480{\times}640$)

Figures 12 to 15 show high-resolution rollouts on AgiBot, Bridge, and RoboCasa with one or two camera views.

![](images/66fc3e16b04a089b5ef9f30efb71c681ae1f09188ca1449738a26213fd5cd919.webp)

Figure 12: AgiBot (single view), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>480</mn><mo>×</mo><mn>640</mn></mrow><annotation encoding="application/x-tex">480{\times}640</annotation></semantics></math>. Model-size comparison of world-model imaginations against ground truth; folding structure emerges only at larger scales.

![](images/c1ed0294751cabc92355da60084c120917a26d73e17b6206b98c0ead29d0f4f5.webp)

Figure 13: Open X-Embodiment Bridge (single view), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>480</mn><mo>×</mo><mn>640</mn></mrow><annotation encoding="application/x-tex">480{\times}640</annotation></semantics></math>. Physical contact between the gripper and the object develops only for the larger models.

![](images/1d6bd9682d3f6c8d83bdb958dc171c85187b28ec587b68d36de04099d98530be.webp)

Figure 14: AgiBot (two views), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>480</mn><mo>×</mo><mn>640</mn></mrow><annotation encoding="application/x-tex">480{\times}640</annotation></semantics></math>. Bimanual manipulation rollout across model sizes; finer details are preserved as scale increases.

![](images/844c6e55ff1233eab9598f2cba1ff8fc30f7a2912e9e458674e7869fb3010d02.webp)

Figure 15: RoboCasa (two views), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>480</mn><mo>×</mo><mn>640</mn></mrow><annotation encoding="application/x-tex">480{\times}640</annotation></semantics></math>. Simulated kitchen manipulation rollout across model sizes.

## 10.2 Small resolution ($240{\times}320$)

Figures 16 to 19 show low-resolution rollouts on Bridge, Bridge V2, LeRobot, and DROID.

![](images/22863b2598db016cf403854141f6d7f601ddd4a6e91e767bab79af4c3af24d1b.webp)

Figure 16: Open X-Embodiment Bridge (single view), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>240</mn><mo>×</mo><mn>320</mn></mrow><annotation encoding="application/x-tex">240{\times}320</annotation></semantics></math>. Contact with the manipulated object develops only in the larger models.

![](images/23892c66c2c5e6e8652a801bf90888dfd13ecb52adb3ea851b27d8d941701cd8.webp)

Figure 17: Bridge-V2 (single view), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>240</mn><mo>×</mo><mn>320</mn></mrow><annotation encoding="application/x-tex">240{\times}320</annotation></semantics></math>. Clear progression of imagination quality with model scale.

![](images/a7eebcc831c18a9fcb313abd88f5226d949d1e520ced716d73a7065422486932.webp)

Figure 18: LeRobot (two views), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>240</mn><mo>×</mo><mn>320</mn></mrow><annotation encoding="application/x-tex">240{\times}320</annotation></semantics></math>. Two-view manipulation rollout across model sizes.

![](images/d6794edb08a9d2ee236a7cbfd39c3af5a9fd0cb376c3d590aad0863a185fcaa5.webp)

Figure 19: Franka / DROID (two views), <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>240</mn><mo>×</mo><mn>320</mn></mrow><annotation encoding="application/x-tex">240{\times}320</annotation></semantics></math>, joint-space actions. Two-view manipulation rollout across model sizes.

# 11 Planning: Additional Details

*Expands Section 2.2.* We give the full algorithm box (Section 11.1), the data-parallel elite selection (Section 11.2), the spherical translation-sampling distribution (Section 11.3), the $\ell_2$-ball projection (Section 11.4), and multi-view goal handling (Section 11.5). The computational cost of Equation 3 matches the per-token training loss (Section 2.2, Equation 5) and the controller-rate bridge (Section 7.6) is what carries the planner output to the robot.

## 11.1 Full CEM algorithm

Algorithm 1 restates one call to CEM with all loop details the main text suppressed. It exposes the per-iteration micro-batch loop ($M$ micro-batches per GPU), the cross-rank <span class="smallcaps">AllGather</span>, the explicit per-step return accumulation $R^{(n)} = \sum_h r^{(n)}_h$, and the momentum-smoothed Gaussian refit. Across consecutive environment steps the planner is warm-started by shifting the previous mean by $L_{\mathrm{exec}}$ steps and re-using its tail, so it converges in only $I_{\mathrm{step}}$ refinement iterations after the cold-start computational cost of $I_0$.

predictor $g_\theta$, goal features $\{z^{(v)}_g\}$, current context $z_{t-L_{\mathrm{ctx}}+1:t}$, horizon $H$, samples per iteration per GPU $N_{\mathrm{samp}}$, micro-batches $M$, iterations $I$, elite count $k$, momenta $(\beta_\mu, \beta_\sigma)$, init std $\sigma_0$, displacement bound $\rho_{\max}$, distance $d(\cdot,\cdot)$, world size $G$, per-view weights $\{w_v\}$ $\mu_{0:H-1} \gets$ warm start (shift previous plan by $L_{\mathrm{exec}}$); $\sigma_{0:H-1} \gets \sigma_0$ $\mathcal{S} \gets \emptyset$ Draw $N_{\mathrm{samp}}/M$ translation samples $u^{(n)}_h \in \mathbb{R}^3$ via the spherical parameterisation of Section 11.3 Draw rotation/gripper coords $\sim \mathcal{N}(0,I)$ when active; concatenate into $\tilde a^{(n)}_h \in \mathbb{R}^{d_a}$ $a^{(n)}_h \gets \mu_h + \sigma_h \odot \tilde a^{(n)}_h$; project translation block onto $\ell_2$-ball of radius $\rho_{\max}$ (Section 11.4) $\mathrm{state} \gets \mathrm{repeat}(z_{t-L_{\mathrm{ctx}}+1:t}, N_{\mathrm{samp}}/M)$ $\hat z^{(n)}_{t+h+1}, \mathrm{state} \gets g_\theta(\mathrm{state}, a^{(n)}_h)$ for all $n$ $R^{(n)} \gets -\sum_v w_v\, d\!\big(\hat z^{(v,n)}_{t+H},\, z^{(v)}_g\big)$ $\mathcal{S} \gets \mathcal{S} \cup \{(a^{(n)}, R^{(n)})\}$ across $G$ ranks, yielding pool of size $N_{\mathrm{samp}}\times G$ Select elites $\mathcal{E} \subset \mathcal{S}$: top-$k$ by $R$ $\hat\mu_h, \hat\sigma_h \gets \mathrm{mean}, \mathrm{std}$ of $\mathcal{E}$ at step $h$ $\mu_h \gets (1\!-\!\beta_\mu)\hat\mu_h + \beta_\mu \mu_h;\;
         \sigma_h \gets (1\!-\!\beta_\sigma)\hat\sigma_h + \beta_\sigma \sigma_h$ $a^\star_{0:H-1} \gets \mu_{0:H-1}$

## 11.2 Distributed elite selection

The planner is sharded data-parallel across $G$ GPUs: every rank draws its own $N_{\mathrm{samp}}$ samples per refinement iteration and rolls them through its replica of $g_\theta$, using the same shared KV cache trick along the sample axis as on a single GPU. The per-rank rewards and the matching action tensors are then <span class="smallcaps">AllGather</span>-ed (line 17 of Algorithm 1) so that every rank sees the same global pool of size $N_{\mathrm{samp}}\times G$ and can pick the top-$k$ elites independently and consistently. Because this elite set is selected from the global pool, the elite count $k$ is decoupled from the per-GPU sample count: in our DROID configuration we use $N_{\mathrm{samp}}{=}16$ samples per GPU but $k{=}20$ elites, which would be ill-defined on a single rank but is in fact a $k{=}20$ out of a pool of $N_{\mathrm{samp}}\!\cdot\!G$ ($\geq 256$ in our deployments).

## 11.3 Spherical translation sampling

Within each refinement iteration the proposal mean and standard deviation are per-step Gaussian, but we deviate from a vanilla isotropic Gaussian for the 3-D translation block. Following V-JEPA 2-AC \[7\], we draw the unit translation sample $\tilde u \in \mathbb{R}^3$ from the joint density $$\begin{equation}

r \sim \mathrm{Unif}[0,1], \quad
\theta_1 \sim \mathrm{Unif}[0, 2\pi), \quad
\theta_2 \sim \mathrm{Unif}[0, 2\pi),
\end{equation}$$ $$\begin{equation}
\tilde u_x = r \cos\theta_1 \cos\theta_2, \;
\tilde u_y = r \cos\theta_1 \sin\theta_2, \;
\tilde u_z = r \sin\theta_1,
\end{equation}$$ which is then scaled by the per-axis std and shifted by the per-step mean before the $\ell_2$-ball projection of Section 11.4. The motivation is twofold. First, with $r$ uniform on $[0,1]$ and angles uniform on $[0,2\pi)$, the distribution puts noticeable mass at small $\|\tilde u\|$ (because the radial coordinate is uniform rather than thrice-folded), which corresponds to “stay close to the warm-started mean” and stabilizes CEM in regimes where the previous plan is already near-optimal. Second, decoupling radius from angles makes the proposal density easy to clip in norm without distorting the angular distribution: the subsequent projection onto an $\ell_2$-ball only renormalizes samples whose radius exceeds $\rho_{\max}$, leaving the angular content untouched. Rotation and gripper dimensions, when active, are drawn from a standard isotropic Gaussian and treated identically in the subsequent affine warp by $(\mu_h, \sigma_h)$.

## 11.4 Translation $\ell_2$-ball projection

After the affine warp $a^{(n)}_h = \mu_h + \sigma_h \odot \tilde a^{(n)}_h$, the translation block is projected onto an $\ell_2$-ball of radius $\rho_{\max}$ that bounds the per-step end-effector displacement: $$\begin{equation}

a^{(n)}_h{:}3 \;\leftarrow\;
\begin{cases}
a^{(n)}_h{:}3 & \text{if } \|a^{(n)}_h{:}3\|_2 \le \rho_{\max}, \\
\rho_{\max}\,\dfrac{a^{(n)}_h{:}3}{\|a^{(n)}_h{:}3\|_2} & \text{otherwise}.
\end{cases}
\end{equation}$$ The projection enforces a per-step end-effector displacement bound that respects the robot’s velocity limits, regardless of how aggressively an unlucky elite refit inflated the CEM covariance. We use $\rho_{\max}{=}0.05$ m on DROID and $\rho_{\max}{=}0.10$ m on RoboCasa, matching the per-step delta scales of the corresponding demonstration corpora. Because the projection only fires outside the ball, it leaves the (warm-started) mean direction unbiased and, combined with Equation 17, keeps the angular content close to uniform after clipping. The gripper dimension, when active, is element-wise clipped to $[-\rho_{\mathrm{gripper}},\rho_{\mathrm{gripper}}]$ rather than projected, since it is a scalar with a different physical meaning.

## 11.5 Multi-view goal handling

When the world model is conditioned on multiple cameras, the computational cost in Equation 3 is summed across views with configurable per-view weights $w_v$, re-using the per-block view conditioning of Section 6.2 so that goal patches are compared at the correct viewpoint. Goal images that are unavailable for some views are handled by zeroing the corresponding $w_v$ at runtime, which lets us re-use the same multi-view checkpoint for single-camera DROID episodes without any retraining.

# 12 Robotic Setup

## 12.1 Franka: DROID Platform

Our real-robot experiments run on a Franka Panda arm with a parallel-jaw gripper, controlled through the original DROID software stack \[56\]. Deployment is split across two machines. A *robot-control server* runs on the robot PC and exposes the arm and cameras through a simple TCP/ZMQ request–reply interface; the *planner client* runs on a GPU cluster and connects to this server remotely. This separation lets the planner marshal a large number of GPUs for parallel world-model inference — the CEM optimizer samples and scores thousands of candidate rollouts per step across the cluster — while a single client process is the only one that exchanges observations and actions with the physical robot (Section 12.3).

The scene is observed by two cameras: one ZED camera mounted on the wrist and one Intel RealSense camera placed externally to the left of the workspace (unlike the multi-ZED upstream DROID rig, we do not use a third camera). The wrist ZED records at $720{\times}1280$ and the external RealSense at $480{\times}640$; both streams are converted to RGB and resized to each agent’s native input resolution ($240{\times}320$ for the RoboJEPA models) before encoding. At deployment RoboJEPA uses the resulting two views — external (left) and wrist.

For RoboJEPA we drive the robot with *blocking end-effector control* rather than a fixed-rate stream: each environment step commands an end-effector delta pose and then waits until the arm and gripper reach the commanded target before the next observation is returned, so the loop is paced by motion completion rather than a fixed control frequency. Although the underlying environment supports the full DROID action interface (7-DoF Cartesian and 8-DoF joint spaces, in velocity or position mode), our planner acts in a reduced space: it plans only $3$D end-effector translation together with a $1$D gripper command, holding the end-effector orientation fixed. The proprioceptive state we read back is the end-effector pose and gripper opening (with joint angles also available). At each step the planner encodes the current views and state into the world-model latent space, chooses an action by imagining short rollouts and scoring them against a goal image (Section 2.2), executes it, and repeats; each episode begins by homing the arm and recording the goal observation that defines the task. The full planning configuration is given in Section 12.3.

For baseline policies such as $\pi_{0.5}$ \[12\] we instead use the standard DROID setup: non-blocking control at $15$ Hz in the joint-velocity action space, matching the interface these models were trained for.

![](images/a0b32528c7450a6e288b19b4e1576f36550bf2b730c83522dccad4652128da1d.webp)

Figure 20: **Real-world Franka *lift the cup* task.** A goal image (left) and the initial observation (right) for one episode on the DROID/Franka platform, shown from both cameras: the external side camera (top) and the wrist-mounted camera (bottom). The task is specified purely by the goal image, in which the cup has been lifted off the table; from the start state the planner drives the world model toward these goal features. The two camera views are the inputs the world model is conditioned on at deployment.

## 12.2 Real-robot tasks and evaluation protocol

#### Tasks and success criteria.

We evaluate three tasks on the Franka/DROID platform: Grasp, Object Lift, and Pick and Place. Grasp requires the robot to grasp the object. Object Lift requires the robot to hold the object lifted in the air until the end of the episode. Pick and Place requires the object to end up at the target position, regardless of how many times it was dropped during the episode. These completion criteria do not imply one another: success on Pick and Place does not require satisfying the Object Lift criterion. Goal and initial observations for all three tasks are shown in Section 12.6.

#### Evaluation protocol.

For each model–task combination, we run $30$ episodes for RoboJEPA and $50$ episodes for each VLA baseline. We evaluate RoboJEPA models ranging from $22$M to $8$B parameters, using the checkpoint trained with the most compute at each size. All RoboJEPA models use the same planning hyperparameters across tasks, including the planning horizon. Hardware and controller details are provided in Section 12.1, and the planning configuration is given in Section 12.3.

For RoboJEPA, we generate a goal image by executing a predefined robot motion and manually placing the object in the grasping position so the robot can interact with it. Only the final image is provided as the goal for closed-loop planning; no intermediate image subgoals are used. The VLA baselines receive text instructions. Neither RoboJEPA nor the baselines receive task-specific fine-tuning.

#### Scoring and reported metrics.

We manually score each episode according to the task-specific completion criteria. For each model–task combination, we report task progress as the mean episode score and success rate as the fraction of episodes with $100\%$ progress. The per-model values are reported in Table 12.

| Model | Goal specification | Grasp | Object Lift | Pick and Place |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-4(lr)5-6(lr)7-8 |  | Task Progress | Success Rate | Task Progress | Success Rate | Task Progress | Success Rate |
| *Model finetuned on DROID, no in-domain finetuning* |  |  |  |  |  |  |  |
| $\pi_0$-FAST | text instruction | $35\%$ | $22\%$ | $20\%$ | $12\%$ | $55\%$ | $40\%$ |
| $\pi_{0.5}$ |  | $25\%$ | $5\%$ | $12\%$ | $0\%$ | $69\%$ | $53\%$ |
| *Pretrained models, no DROID finetuning, no in-domain finetuning, a unified planner for all tasks* |  |  |  |  |  |  |  |
| RoboJEPA-22M | single goal image | $30\%$ | $30\%$ | $34\%$ | $2\%$ | $30\%$ | $17\%$ |
| RoboJEPA-50M |  | $30\%$ | $30\%$ | $51\%$ | $8\%$ | $27\%$ | $13\%$ |
| RoboJEPA-100M |  | $27\%$ | $27\%$ | $72\%$ | $20\%$ | $20\%$ | $10\%$ |
| RoboJEPA-300M |  | $37\%$ | $37\%$ | $52\%$ | $18\%$ | $43\%$ | $17\%$ |
| RoboJEPA-1B |  | $50\%$ | $50\%$ | $53\%$ | $24\%$ | $38\%$ | $10\%$ |
| RoboJEPA-2B |  | $43\%$ | $43\%$ | $60\%$ | $40\%$ | $47\%$ | $31\%$ |
| RoboJEPA-4B |  | $60\%$ | $60\%$ | $54\%$ | $30\%$ | $49\%$ | $21\%$ |
| RoboJEPA-8B |  | $67\%$ | $67\%$ | $65\%$ | $50\%$ | $42\%$ | $27\%$ |

Table 12: Real-world robotic capabilities on the Franka/DROID platform. Task progress and success rate on the grasp, object-lift, and pick-and-place tasks. VLA baselines ($\pi_0$-FAST and $\pi_{0.5}$) are conditioned on a text instruction, whereas all RoboJEPA models are conditioned on a single image goal.

## 12.3 Real robot planning hyperparameters

On the DROID/Franka platform the world model is deployed with the closed-loop CEM planner of Section 2.2 (full algorithm in Algorithm 1). The planner searches only over $3$D end-effector translation and a $1$D gripper command (rotation frozen), scores imagined rollouts by per-token $\ell_1$ distance to the goal features in $\mathrm{LN}_0$ space, and applies $L_{\mathrm{exec}}$ actions per replan before re-observing. Table 13 lists the configuration used for all real-robot experiments.

| Hyperparameter | Symbol | Value |
|:---|:---|:---|
| *Horizon and closed loop* |  |  |
| Planning horizon (predictor steps) | $H$ | $5$ |
| Context length (encoder steps) | $L_{\mathrm{ctx}}$ | $2$ |
| Execution prefix (actions per replan) | $L_{\mathrm{exec}}$ | $2$ |
| Environment steps per episode | — | $20$ |
| *CEM search* |  |  |
| CEM iterations (cold / warm) | $I_0 / I_{\mathrm{step}}$ | $15$ / $10$ |
| Samples per iteration (global) | $N_{\mathrm{samp}}\!\cdot\!M\!\cdot\!G$ | $4096$ |
| Elite count, top-$k$ (post-AllGather) | $k$ | $20$ (pool $N_{\mathrm{samp}}\!\cdot\!G$) |
| Computational cost | $d(\cdot,\cdot)$ | per-token $\ell_1$ in $\mathrm{LN}_0$ space |
| *Translation search (3D)* |  |  |
| Init std | $\sigma_0$ | $0.15$ |
| Max-norm ($\ell_2$-ball radius) | $\rho_{\max}$ | $0.15$ |
| Mean / std momentum | $\beta_\mu / \beta_\sigma$ | $0.15$ / $0.70$ |
| *Gripper search (1D)* |  |  |
| Init std | — | $0.80$ |
| Max magnitude | $\rho_{\mathrm{gripper}}$ | $0.99$ |
| Mean / std momentum | — | $0.15$ / $0.45$ |
| *Observations and execution* |  |  |
| Views fed to the world model | — | left ($0$), wrist ($2$) |
| Per-view reward weights | $\{w_v\}$ | $\{1.0,\, 0.0\}$ (goal scored on the left view) |
| Input resolution | — | $240{\times}320$ |
| Action substeps | — | $1$ |
| Predictor precision | — | AOT-compiled bf16 |

Table 13: Closed-loop CEM planning hyperparameters for the DROID/Franka real-robot deployment (Section 2.2, Algorithm 1). Elites are selected from the pooled $N_{\mathrm{samp}}\!\cdot\!G$ samples gathered across the $G$ planner GPUs, so $k$ may exceed the per-GPU sample count. The planner acts in a $3$D-translation $+$ $1$D-gripper space with the end-effector orientation held fixed.

## 12.4 RoboCasa Custom Environments

Our simulated evaluations use four custom tasks built on top of RoboCasa kitchen scenes \[68, 69\] with the mobile-base `PandaOmron` (Franka Panda) robot. The four tasks share the same common controller. We drive the robot with a blocking controller that we implement on top of the simulator: each planner action specifies a target end-effector offset, which the environment servos toward with operational-space control until it converges (or a step cap is reached) before returning the next observation. We further extend the controller to drive the commanded end-effector *rotation* to convergence: rather than the default operational-space controller, which does not guarantee the orientation reaches its target, our controller feeds back the world-frame rotation error at every sub-step and only terminates once both the position and rotation errors fall below tolerance. We found this rotation convergence to be important for correctly matching the wrist-camera view during planning, since the planner scores candidates by a distance induced by both the side-view and the wrist-view predictions and the wrist camera is rigidly mounted to the end-effector, so any residual orientation drift would misalign the wrist view. RoboCasa exposes a large collection of kitchens split into training and evaluation scenes; the world model is trained on the training kitchens and all four tasks are run in the held-out evaluation kitchens. Because the environment is fully simulated, we can define both the goal image and the reward directly inside it. Every episode is instantiated from up to ten held-out target kitchens (one per layout/style pair), with non-structural countertop appliances near the workspace hidden to reduce clutter. Observations are rendered at $480{\times}640$ from the agent-view and, when enabled, wrist cameras. In every task the reward is the normalized progress toward the goal, $r_t = \max\!\big(0,\, 1 - \lVert x_t - x_{\mathrm{goal}} \rVert / d_0\big)$, where $d_0$ is the initial goal distance.

#### Reach.

The robot must move its end-effector from a randomly sampled start pose to a randomly sampled goal pose in the kitchen. We remove all objects from the scene so that nothing occludes the path from the start to the goal. Start and goal are drawn uniformly within a small ball around the robot’s home pose and rejection-sampled so that they lie a fixed distance apart ($0.25$–$0.35$ m) and are reachable without a large reorientation of the end-effector. This task isolates the world model’s ability to predict free-space end-effector motion across kitchens. Figure 21 shows example goal and initial observations.

#### ObstacleReach.

A harder variant of Reach: one appliance (by default a coffee machine) is kept in the scene and repositioned directly in front of the robot, and the start and goal are constrained to lie on opposite sides of it. The end-effector must therefore arc *around* the obstacle rather than travel in a straight line, and the reachable distance band is widened ($0.25$–$0.50$ m). It tests whether the planner can find collision-free trajectories through the world model. Figure 22 shows an example episode.

#### ObjectReach.

Here the robot must perform a reach while holding an object. To set this up, we first grasp the object with a heuristic scripted agent: a small Python controller that executes a top-down grasp (approach, descend, close, and lift) inside the simulator. Running the grasp in simulation ensures the object is held in a physically correct way before planning begins. The world model then has to move the held object to a randomly sampled goal position, and the reward is the normalized progress of the *object* toward its goal rather than of the end-effector. The object is one of a banana, a can, or a mug, which differ in shape and physical properties (friction and grasp offsets are tuned per object). Figures 23 to 25 show examples for the three objects.

#### ObjectPush.

The robot must push the object across the counter by contact from a randomly sampled start position to a randomly sampled goal position. The gripper is held closed so that it acts as a solid pusher, and the arm is driven by translation deltas, so the object moves only through contact rather than being grasped. Start and goal are sampled a fixed distance apart ($0.10$–$0.15$ m) within a small disk on the counter; because forward pushes (along the robot’s reach direction) are far more reliable than lateral ones, the push direction is restricted to a $60^\circ$ cone around the forward axis. As in ObjectReach, the reward is the normalized progress of the *object* toward its goal. This task probes whether the world model captures non-prehensile, contact-rich dynamics. Figure 26 shows example goal and initial observations.

## 12.5 RoboCasa planning hyperparameters

All four RoboCasa tasks are solved with the same closed-loop CEM planner (Section 2.2, Algorithm 1). Across the four tasks the only CEM hyperparameter we vary is the predictor horizon $H$; every other CEM setting is shared (Table 14, top). Push uses the same planning configuration as ObstacleReach. As in the DROID configuration (Table 13) the planner scores rollouts by per-token $\ell_1$ distance to the goal features and re-plans after every executed action. Reach and ObstacleReach and Push search over $3$D end-effector translation, while ObjectReach first grasps an object with a scripted agent and then additionally searches the gripper. The tasks otherwise differ in their environment configuration (Table 14, bottom).

|  | Symbol | Reach | ObstacleReach | ObjectReach | Push |
|:---|:---|:--:|:--:|:--:|:--:|
| *Planning hyperparameters* |  |  |  |  |  |
| Predictor horizon | $H$ | $1$ | $5$ | $1$ | $5$ |
| CEM samples per iteration (total) | — | $1024$ |  |  |  |
| CEM iterations (cold / warm) | $I_0 / I_{\mathrm{step}}$ | $15$ / $10$ |  |  |  |
| Elite count, top-$k$ | $k$ | $20$ |  |  |  |
| Computational cost | $d(\cdot,\cdot)$ | per-token $\ell_1$ in $\mathrm{LN}_0$ space |  |  |  |
| Context length (encoder steps) | $L_{\mathrm{ctx}}$ | $2$ |  |  |  |
| Execution prefix (actions per replan) | $L_{\mathrm{exec}}$ | $1$ |  |  |  |
| Action substeps | — | $1$ |  |  |  |
| Translation init std | $\sigma_0$ | $0.30$ |  |  |  |
| Translation max-norm ($\ell_2$-ball radius) | $\rho_{\max}$ | $0.30$ |  |  |  |
| Mean / std momentum | $\beta_\mu / \beta_\sigma$ | $0.15$ / $0.70$ |  |  |  |
| Views fed to the world model | — | left ($0$), wrist ($2$) |  |  |  |
| Per-view reward weights | $\{w_v\}$ | $\{0.5,\, 0.5\}$ |  |  |  |
| Input resolution | — | $240{\times}320$ |  |  |  |
| Gripper init std | — | $0.25$ |  |  |  |
| Gripper max magnitude | $\rho_{\mathrm{gripper}}$ | $0.3$ |  |  |  |
| Predictor precision | — | bf16 (compiled) | bf16 (eager) | bf16 (compiled) | bf16 (eager) |
| *Environment parameters* |  |  |  |  |  |
| Environment steps per episode | — | $5$ | $18$ | $5$ | $18$ |
| Start–goal distance | — | $0.25$–$0.35$ m | $0.25$–$0.50$ m | $0.11$–$0.26$ m | $0.10$–$0.15$ m |
| Manipulated object | — | — | — | banana / can / mug | flour bag |

Table 14: Planning and environment configuration for the four RoboCasa tasks (Section 12.4). The table is split into the planning hyperparameters (top) and the environment parameters (bottom). Among the planning hyperparameters, only the predictor horizon $H$ varies across tasks; the rest are shared. The effective CEM sample budget is $1024$ candidates per iteration for every task (distributed across the planner GPUs), from which the top-$k$ elites are selected.

## 12.6 Real-Robot Task Examples

Figures 27 to 29 show goal and initial observations for Grasp, Object Lift, and Pick and Place, respectively. We show goal and initial observations for the three real-robot deployment tasks (grasp, lift, and pick-and-place), ten episodes each, from both the external side camera and the wrist camera. The goal is provided to the planner as a single image; recall that the goal and the initial robot pose coincide, so the visible difference between the goal and initial columns is the configuration of the manipulated object.

![](images/8ea6d52700970e62d417e6ec4e4c88b6779a282fc1f2aa1dea4f70316aa15b13.webp)

Figure 27: **Real-robot Grasp task: goal and initial observations.** Ten episodes (rows) of the Grasp task on the DROID/Franka platform. For each episode we show the goal image (left pair) and the initial state (right pair), each from the external side camera and the wrist camera. The goal is specified purely by these images; the planner drives the robot from the initial state toward the goal.

![](images/9dae304d55088126d324dfd13bbaa66669bde3694e9231fca23b83b62706d2b5.webp)

Figure 28: **Real-robot Lift task: goal and initial observations.** Ten episodes (rows) of the Lift task on the DROID/Franka platform. For each episode we show the goal image (left pair) and the initial state (right pair), each from the external side camera and the wrist camera. The goal is specified purely by these images; the planner drives the robot from the initial state toward the goal.

![](images/086c04a641a1e4988780cbbf3fe9212e0783ab711e73d757984bf7dd6b6a0569.webp)

Figure 29: **Real-robot Pick-and-Place task: goal and initial observations.** Ten episodes (rows) of the Pick-and-Place task on the DROID/Franka platform. For each episode we show the goal image (left pair) and the initial state (right pair), each from the external side camera and the wrist camera. The goal is specified purely by these images; the planner drives the robot from the initial state toward the goal.

## 12.7 Real World Robotic Capabilities

We observe qualitative differences in the behavior induced by planning with small and large world models. Small models’ main weakness is poor gripper control, yet their successful episodes exhibit smooth end-effector trajectories and accurate approaches to objects. They struggle to recover after approaching an object from an unsuitable grasping position, whereas larger models can adapt and recover from such mistakes. As model size increases, behavior gradually shifts from smooth execution relying on a single grasping attempt toward more adaptive and robust execution. Intermediate models, such as the $300$M and $1$B variants, appear to lie between these behavioral regimes, combining some of the limitations of smaller models with emerging recovery capabilities.

When comparing RoboJEPA with the VLA reference models, we cannot fully disentangle the contribution of image-goal specification from that of world-model scaling. The differences in training data and controller interfaces described in Section 12.1 also limit this comparison. Nevertheless, all RoboJEPA model sizes use the same goal specification and planning configuration, and the observed improvement across sizes suggests that model scaling contributes to the capabilities of the resulting planner. These qualitative observations complement the task progress and success rates reported in Table 12.

# 13 Key-Value Cache: Additional Details

For each predictor layer, we cache the keys and values of past timesteps so that autoregressive prediction processes only the new frame, action, and state tokens. Each timestep contains $$\begin{equation}
N_{\mathrm{tok}} = V H_p W_p + n_a + n_s, \qquad n_a = n_s = 1,
\end{equation}$$ where $V H_p W_p$ is the number of visual tokens across views. The per-layer cache tensors have shape $$\begin{equation}
K^{(\ell)},\,V^{(\ell)} \in \mathbb{R}^{B\times h_{kv}\times L_{\mathrm{cache}}\times N_{\mathrm{tok}}\times d_h},
\end{equation}$$ where $B$ is the batch size, $h_{kv}$ is the number of key/value heads, and $d_h$ is the head dimension. We store tokens in frame-sized slots and bound the cache by the predictor’s local temporal attention window.

As prediction advances, the rolling cache replaces the oldest frame with the new one. RoPE uses absolute timestep indices, so cached positions do not need to be renumbered when the buffer wraps. Each new frame attends only to the retained window, keeping the amount of cached history bounded even for long rollouts.

At the start of each planning call, we process the observation context once and share its cached keys and values across the CEM candidates. Subsequent predictions maintain candidate-specific caches because their action sequences differ. This avoids repeatedly processing the same observation history, while each prediction step processes only the new tokens and attends to a fixed-size window of cached tokens. The compilation pipeline is described in Section 14.

# 14 Inference Engine: Additional Details

*Expands Section 2.2.* The story of the inference engine is one long descent: start from the V-JEPA 2-AC \[7\] eager BF16 baseline, identify what binds it (host-side dispatch, not arithmetic; Section 14.1), unbind it with PyTorch Inductor lowering and ahead-of-time compilation that also makes cold start usable on a robot (Section 14.2), then squeeze the remaining matmul time with a static FP8 path on top (Section 14.3). Section 14.4 records the roads we abandoned because the workload simply was not where they help. All numbers are wall-clock measurements on a single NVIDIA H200 (140 GB HBM3) running PyTorch 2.9, on the 1 B predictor at 240p with grouped-query attention (12 query heads, 4 KV heads, 40 layers, 1536 hidden dim), and the rolling KV cache of $L_{\mathrm{cache}}{=}8$ frames.

## 14.1 Where the time goes (why the model is not matmul-bound)

#### Naive BF16 inference is bound by host-side dispatch, not by matrix multiplication.

At steady state ($B{=}16$, full KV cache, 2-view) GEMMs take only ${\sim}26\%$ of GPU time, attention ${\sim}41\%$, and fused pointwise ops (RoPE, GELU, normalizations, cache management) the remaining ${\sim}33\%$; on top of that, eager mode burns ${\sim}31\%$ of wall time in dispatch overhead. Doubling GEMM throughput would buy at most a $1.21\times$ end-to-end factor; removing dispatch and fusing the long pointwise tail are the first-order wins. At $B{=}1$ the same decomposition is even more dispatch-dominated (${\sim}47\%$ of wall time), which is why the headline speedups in Section 2.2 are largest at small batch. Per-step kernel share within a single rollout is dominated by attention growing with cache occupancy: at step $0$ attention is ${\sim}14\%$ of step time; at step $4$ ${\sim}32\%$; at full cache (step $7^+$) ${\sim}41\%$. GEMM time stays roughly constant at ${\sim}25$ ms per step regardless of cache depth. *This is the computational-cost picture that the rest of the engine targets.*

| Configuration | Wall (ms) | GPU kernel (ms) | Dispatch (ms) | Dispatch % |
|:--------------|----------:|----------------:|--------------:|-----------:|
| 1-view eager  |     145.6 |            76.7 |          68.9 |      47.3% |
| 1-view AOT    |      45.0 |            41.9 |           3.1 |       6.8% |
| 2-view eager  |     217.1 |           148.7 |          68.4 |      31.5% |
| 2-view AOT    |      96.7 |            93.7 |           3.0 |       3.1% |

Table 15: Per-step decomposition into GPU kernel time and host-side dispatch overhead at $B{=}16$ on H200. AOT Inductor removes essentially all dispatch ($-65$ ms) and additionally speeds up GPU compute by ${\sim}1.8\times$ through kernel fusion ($8{,}975 \to 1{,}291$ kernels for the 1-view model). $1$-view rows are retained here because dispatch behavior is qualitatively different at small sequence length, even though the deployed CEM planner runs the 2-view path.

## 14.2 AOT Inductor compilation: from dispatch to deployment

The natural answer to dispatch overhead is to lower the per-step graph into fused Triton kernels with PyTorch Inductor \[5\]. A JIT `torch.compile` path does this, but it specializes into many shape variants on the first call; we measure $15$–$20$ minutes of warm-up at robot start *per autoregressive step pattern*, which is incompatible with closed-loop deployment where the operator turns the robot on and expects it to plan in seconds.

Autoregressive predictor inference, however, has a small predictable shape set. At step $k$ with batch size $B$, every tensor shape is fully determined; the rolling cache has only $9$ distinct configurations (steps $0$–$7$ grow the cache; step $8$ overwrites the oldest entry and repeats forever). With six compiled batch sizes $B\in\{1,2,4,8,16,32\}$ this produces $54$ static programs for the predictor; the diffusion decoder of Section 2.3 compiles to an analogous family of programs through the same pipeline. Each program is exported with `torch.export` under static shapes and packaged via `torch._inductor.aoti_compile_and_package` into a $30$–$50$ MB compiled C++ artefact.

The static-shape lowering has two prerequisites that drive engineering choices upstream. First, a *mutation-free* cache: `torch.export`’s functionalisation rewrites in-place slices into hundreds of `aten.copy` ops, which inflated GPU buffer count by ${\sim}5\times$ in our first pass. We thread a functional cache through every block (each block reads the input cache tensors and returns fresh ones, the per-layer outputs are stacked, and a wrapper module bakes `cache_size` and `input_position` as compile-time constants). The functional path produces bitwise-identical outputs to the in-place version across all cache regimes (empty, mid, full). Second, *shared weight tensors across programs*: because the $\sim$$2$ GB BF16 weight set is held once rather than once per program, this drops resident memory from $\sim$108 GB to ${\sim}14$ GB — the difference between fitting and not fitting on the deployment box. Non-compiled batch sizes are padded up to the nearest compiled value (e.g. $B{=}3 \to 4$) and sliced back on output, so the worst-case waste from bucketing is ${\sim}50\%$ when the requested $B$ is just above a compiled size.

End-to-end the AOT pipeline yields a $7\times$ reduction in launched kernels ($8{,}975\!\to\!1{,}291$ for the 1-view predictor), a $1.8\times$ GPU compute speedup from better fusion, and a $23\times$ reduction in dispatch overhead (Table 15). Crucially, cold start collapses from $15$–$20$ minutes (JIT) to $1.2$–$1.5$ seconds: the time to load the $54$ `.pt2` files and inject the shared weights. The computational cost of offline compilation ($40$–$60$ minutes total, parallelised across multiple H200s by an offline compiler) is paid once per checkpoint; thereafter the runtime dispatcher loads the compiled archives and routes each `step()` call to the matching program. Inside the AOT pipeline we keep one positive low-level result that the failed-attempts ledger would otherwise hide: native GQA dispatched to FlashAttention \[24, 23\] avoids the implicit `repeat_interleave` expansion that the cuDNN attention path uses, contributing the $\sim$$3\%$ on top that survives in the headline recipe.

## 14.3 Static FP8 path: the last small lever

After AOT removes dispatch, what remains is steady-state GEMM and attention time. We can shave a final factor by running the predictor’s linear layers in FP8. Because the workload is not matmul-bound, this is genuinely a *small* lever — which is itself the data point that justifies the engineering: order wins, not low-precision arithmetic. The FP8 path (Table 16) runs through `torch.compile(fullgraph=True)` rather than the AOTI path because the AOTI loader currently mishandles many co-resident FP8 programs; the JIT path with the Inductor disk cache is instant after the first compile. Activation scales are calibrated once on a small held-out set and stored as fixed buffers; weights are kept as `float8_e4m3fn` with fast-accumulate FP8 GEMMs. Outputs match the BF16 reference to within the spatial-sensitivity benchmark’s noise floor (Section 3.2). Table 16 reports per-cache-step latency at $B{=}16$ on the 2-view model: the FP8 advantage is largest at low cache occupancy where the GEMM share is relatively higher; once attention dominates at full cache it shrinks to ${\sim}5\%$.

| Cache step | BF16 AOTI (ms) | FP8 `torch.compile` (ms) |               Speedup |
|:-----------|---------------:|-------------------------:|----------------------:|
| $0$        |           61.5 |                     54.8 |          $1.12\times$ |
| $4$        |           94.2 |                     82.4 |          $1.14\times$ |
| $7$–$9$    |    ${\sim}108$ |              ${\sim}103$ |          $1.05\times$ |
| average    |       **93.1** |                 **84.1** | $\mathbf{1.11\times}$ |

Table 16: Static FP8 vs. BF16 AOTI on the 2-view 1B predictor at $B{=}16$, averaged across the rolling-cache trajectory.

## 14.4 Optimisations that did not work

We document the negative results because they sharpen the picture of what the dominant computational cost actually is.

#### Dynamic FP8.

A first FP8 attempt with per-call activation amax computation was *slower* than BF16 ($177$ ms vs. ${\sim}100$ ms): the three extra ops per linear (cast to FP32, amax reduction, quantise) have a higher computational cost than the FP8 GEMM saves on a model that is not matmul-bound. Static, pre-calibrated scales (Section 14.3) eliminate this overhead.

#### Weight-only INT8 and W8A8 / F8A8 variants.

The torchao implementations were either incompatible with the dispatcher’s requirement that linear outputs match the BF16 KV-cache dtype required by FlashAttention, or produced ${\sim}2\times$ slower forwards because dequantisation overhead dominates on a compute-bound (not bandwidth-bound) model.

#### CUDA graphs.

Reduce-overhead capture segfaults inside the captured graph because the KV cache slice assignment mutates a GPU tensor whose target offset changes between replays. A clone-based workaround runs but is slower ($96$ ms vs. $91$ ms) than the non-graph path: once AOT has reduced dispatch overhead to ${\sim}3$ ms there is essentially nothing left for graph capture to amortise.

#### TensorRT.

Both whole-model and per-block TensorRT wrappers were slower ($0.5$–$0.7\times$) and produced incorrect outputs, tripping a known multi-output-export bug. AOT Inductor already produces near-optimal fused Triton kernels for this architecture, so TensorRT did not add value.

#### RoPE pre-computation.

Pre-computing cos/sin tables as registered buffers gave $0\%$ speedup under AOT, because Inductor already fuses RoPE inline into its surrounding Triton kernels.

#### cuDNN attention in AOT.

`sdpa_cudnn` is $2.4\times$ faster than `xformers_fmha` in isolation but only ${\sim}3\%$ faster in the AOT pipeline: `torch.export` captures all SDPA variants as the same ATen op and AOT Inductor lowers to flash-attention regardless of context-manager hint. The native-GQA-without-`repeat_interleave` factor that survives is reported as part of the AOT pipeline (Section 14.2).

# 15 Scaling Laws: Additional Parametric Forms

*Expands Section 3.1 and Table 2.* In addition to the saturating power law and the second-order power law of Section 3.1, we fit two published functional forms as extrapolation baselines: the Broken Neural Scaling Law (BNSL) \[16\] and the Unified Neural Scaling Law (UNSL) \[17\]. Here we give their full functional forms and the fitted parameter values for the single-break ($n{=}1$) instances whose extrapolation errors are reported in Table 2.

#### Fitting protocol.

For each episode we pick a random starting timestep, encode its initial observation, and roll the predictor forward for nine steps under the recorded action sequence, giving a ten-step sequence including the initial observation. We then encode the corresponding ground truth future frames and average the $L_1$ distance between predicted and encoder features at each token over the rollout. We average this over roughly 1,024 episodes with randomized starting timesteps.

For both laws the prediction target is the loss $L$, defined as the mean rollout-$\ell_1$ over horizons $1$–$9$. We fit each law on the $47$ checkpoints of the small models ($22$M–$2$B; a fixed set of cooldown steps per size) and report held-out extrapolation error as the mean absolute error over the $33$ large-model checkpoints ($21$ at $4$B and $12$ at $8$B). We deliberately avoid the $C\!\approx\!6ND$ approximation: compute is taken from the empirical per-size accounting, $C = P_N\cdot s$, where $s$ is the number of optimization steps and $P_N$ the measured FLOPs per step for each size ($22$M${=}1.56\!\times\!10^{15}$, …, $300$M${=}1.57\!\times\!10^{16}$, …, $8$B${=}3.05\!\times\!10^{17}$). Training data is $D = s\cdot T_{\text{tok}}$ with $T_{\text{tok}} = B(V_1{+}V_2)(2T{-}1)(HW{+}A{+}S) = 7{,}190{,}016$ tokens per optimization step, and model size $N$ is the nominal parameter count. All curves are fit by minimizing the root-mean-squared log error between predicted and observed $L$, with light $\ell_2$ regularization ($\lambda\!=\!3\!\times\!10^{-6}$) on the parameters, log-transformed and standardized inputs, and multiple random restarts to mitigate local optima.

## 15.1 Broken Neural Scaling Law (BNSL)

The general BNSL functional form with $n$ breaks is \[16\] $$\begin{equation}
L = a + \big(b\,x^{-c_0}\big)\prod_{i=1}^{n}\left(1 + \left(\frac{x}{d_i}\right)^{1/f_i}\right)^{-c_i f_i}.
\end{equation}$$ The instance in Table 2 is univariate in compute ($x{=}C$) with a single break ($n{=}1$), $$\begin{equation}
L(C) = E + A\,C^{-\alpha}\left(1 + (C/d)^{1/f}\right)^{-\beta f},
\end{equation}$$ with an irreducible floor $E$, a first-segment scale/exponent $(A,\alpha)$, and one smooth transition of sharpness $f$ at compute scale $d$ that changes the log–log slope of $L-E$ from $-\alpha$ to $-(\alpha+\beta)$. It assumes the loss depends on $N$ and $D$ only through total compute $C$.

| Dataset | $E$ | $A$ | $\alpha$ | $d$ | $f$ | $\beta f$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| DROID | $0.201$ | $0.115$ | $\approx 0$ | $3.15\times10^{19}$ | $0.651$ | $0.14$ |
| RoboCasa | $0.184$ | $3.17$ | $0.067$ | $2.60\times10^{36}$ | $3.11$ | $7.9\times10^{4}$ |

Table 17: Fitted BNSL ($n{=}1$, Equation 23) parameters for the DROID and RoboCasa holdouts.

## 15.2 Unified Neural Scaling Law (UNSL)

The UNSL functional form \[17\] generalises BNSL to the multivariate setting in which several quantities are scaled simultaneously. Its core building block is the Multivariate Broken Neural Scaling Law (MBNSL) kernel $$\begin{equation}
K = b\prod_{i} x_i^{-c_{i0}}\left(1 + \left(\frac{\prod_i x_i^{c_{i1}}}{d}\right)^{1/f}\right)^{-f}.
\end{equation}$$ The instance in Table 2 is the multivariate form in $(N,D)$, $$\begin{equation}
L(N,D) = a_0 + \big(R^{-1} + A_3^{-1}\big)^{-1}, \qquad R = K_{ND} + K_{N} + K_{D},
\end{equation}$$ where each component $K$ is a broken power law with one break ($n{=}1$). Because our runs are single-epoch, we specialize the general UNSL by (i) collapsing dataset size and training steps into a single data axis $D$ and dropping the overfitting component, (ii) omitting the hyperparameter (“oppositional-force”) terms since no hyperparameters are swept, and (iii) taking the evaluation metric to be unbounded above (no $a_2$ term). Unlike the other three candidates, the UNSL is a *surface* in $(N,D)$ rather than a curve in $C$: it does not admit a closed-form $L(C)$ (the compute-optimal envelope $L^{*}(C)=\min_N L(N,D(N,C))$ has no analytic solution for this form), so its extrapolation error is evaluated per checkpoint at each large model’s actual $(N,D)$.

| Dataset | Fitted parameters |
|:---|:---|
| DROID |  |
| $K_{ND}\!:\ b{=}1.23\times10^{11},\ c_0{=}({-}0.38,1.31),\ f{=}1.81,\ d{=}2.18\times10^{9},\ c_1{=}(2.09,{-}0.68)$ |  |
| $K_{N}\!:\ b{=}3174,\ c_0{=}0.50,\ f{=}0.65,\ d{=}2.76,\ c_1{=}0.06$ |  |
| $K_{D}\!:\ b{=}1.36,\ c_0{=}0.064,\ f{=}{-}0.19,\ d{=}1114,\ c_1{=}0.27$ |  |
| RoboCasa |  |
| $K_{ND}\!:\ b{=}3505,\ c_0{=}({-}0.12,0.48),\ f{=}0.67,\ d{=}1.23\times10^{15},\ c_1{=}({-}0.75,1.81)$ |  |
| $K_{N}\!:\ b{=}5.03\times10^{5},\ c_0{=}0.76,\ f{=}0.55,\ d{=}1.85\times10^{-5},\ c_1{=}{-}0.55$ |  |
| $K_{D}\!:\ b{=}2.62\times10^{-12},\ c_0{=}{-}0.92,\ f{=}0.65,\ d{=}2.52\times10^{8},\ c_1{=}0.73$ |  |

Table 18: Fitted UNSL ($n{=}1$, Equation 25) parameters for the DROID and RoboCasa holdouts. Each $K$ component is an MBNSL kernel (Equation 24); for $K_{ND}$ the exponents $c_0,c_1$ are vectors over $(N,D)$.

## 15.3 Scaling Laws for Short- and Long-Horizon Prediction Training

*Expands the “Towards better scaling” discussion of Section 3.3.* There we show that spending extra compute *only* in the final learning-rate annealing (cooldown) phase — resumed from the same flat-LR pretraining checkpoints — improves the world model’s scaling without any new data. We compare two cooldown recipes, both fit with the second-order power law $L(C){=}E{+}A\,C^{\alpha-\gamma\ln C}$ on the compute-optimal frontier:

- **short-horizon prediction training** — the standard cooldown: a short autoregressive rollout ($K{=}2$) at a single $240{\times}320$ resolution;

- **long-horizon prediction training** — a cooldown with a $K{=}10$ autoregressive rollout computed with a KV cache, with mixed $240{\times}320$ and $480{\times}640$ resolutions, which has several times the computational cost per optimizer step.

The main-text Figure 8a plots the combined (DROID${+}$RoboCasa) metric; Figures 30 and 31 break the same comparison down per evaluation suite, and Figures 32 and 33 show the long-horizon training law on its own. On both suites the long-horizon training frontier crosses below the short-horizon training one at ${\sim}5{\times}10^{20}$ FLOPs and continues to a lower floor, i.e. long-horizon prediction training scales strictly better at large compute budgets, confirming that the imagination scaling law can be improved with compute alone.

![](images/96069b659357e2077251036a2d4ed40803d70c68ef85d94214cbdecc8d416ff6.webp)

Figure 30: **Short- vs. long-horizon prediction training on DROID.** Out-of-distribution imagination L1 on the DROID holdout versus training compute. Faded curves are per-size checkpoints (blue: short-horizon training, orange: long-horizon training; shade encodes model size); the bold curves are the two second-order power laws fit on each recipe’s frontier. The long-horizon training law overtakes the short-horizon training one at high compute and reaches a lower irreducible floor.

![](images/6c72bb38d59d061390d7b44a78ad3f304388e887c08e38c1c23ad1427cd05eaf.webp)

Figure 31: **Short- vs. long-horizon prediction training on RoboCasa.** As Figure 30, for the RoboCasa target evaluation. The same crossover and lower floor for long-horizon training hold on the simulated suite.

![](images/a92c77110f142a73c5d555f73cb8153cd383401685cda64d3bde4b626b526ac6.webp)

Figure 32: **Long-horizon training scaling law on DROID.** Long-horizon prediction training alone: per-size checkpoint curves colored by parameter count, with the fitted second-order power law (dashed) on the compute-optimal frontier of the DROID holdout evaluation.

![](images/434d7d491271a4c6a841395fa06115ffffd4de68825b461d03801b7b0345323a.webp)

Figure 33: **Long-horizon training scaling law on RoboCasa.** As Figure 32, for the RoboCasa target evaluation.

## 15.4 Per-Step Training Compute across Stages

*Underpins the compute axis of Section 3.1 and Section 3.3.* The training-compute value $C$ on every scaling-law plot is accumulated as $C = (\text{per-step FLOPs}) \times (\text{optimizer steps})$, so the per-step computational cost of each stage sets the horizontal scale. We compute it for each run from its real configuration (view-group layout, per-cell batch size, resolution grid, view count, rollout steps, and node/GPU count), counting both the forward and backward pass. A single “per step” figure is the total the whole job performs for one optimizer update, and therefore already includes all gradient-accumulation microbatches, all data-parallel replicas, and — for rollout recipes — the autoregressive rollout unrolled over its configured steps. We report compute in $\mathrm{PF}$ ($1\,\mathrm{PF}=10^{15}$ FLOPs).

RoboJEPA training has three stages with very different per-step computational costs. The long *pretraining* (flat learning-rate) phase and the *short-horizon prediction training* cooldown share the same cheap recipe (a short $K{=}2$ rollout at a single $240{\times}320$ resolution). The *long-horizon prediction training* cooldown of Section 3.3 instead uses a $K{=}10$ rollout with a KV cache and mixed $240{\times}320$ and $480{\times}640$ resolutions, and the *DROID $720{\times}1280$ finetune* (Section 12.1) adds three high-resolution views on top of the KV-cached $K{=}10$ rollout. Table 19 gives the per-step computational cost of the two cooldown/pretraining recipes at every model size, and Table 20 compares all three stages at $8$B.

|  |  |  |
|:---|:--:|:--:|
| Model size | Short-horizon training | Long-horizon training |
|  | ($K{=}2$, $240{\times}320$) | ($K{=}10$, $240{\times}320 + 480{\times}640$) |
| $22$M | $1.56$ | $6.86$ |
| $50$M | $3.10$ | $13.11$ |
| $100$M | $5.74$ | $23.53$ |
| $300$M | $15.66$ | $41.9$ |
| $1$B | $47.77$ | $176.15$ |
| $2$B | $81.17$ | $286.4$ |
| $4$B | $157.84$ | $534.45$ |
| $8$B | $305.36$ | $1002.75$ |

Table 19: Per-optimizer-step training compute (in $\mathrm{PF}$, i.e. $10^{15}$ FLOPs) for each model size. All values report total FLOPs per optimizer step across the full training job and are used for the compute axis of the scaling-law plots. The short-horizon training column also applies to pretraining. The short-horizon recipe is exact; the long-horizon recipe runs its rollout with a KV cache and is the estimate without the cache scaled by the measured KV-cache factor $0.36$.

| Stage | Recipe | Total per-step PFLOPs |
|:---|:--:|:--:|
|  |  |  |
| short-horizon training | $K{=}2$, $240{\times}320$ ($\mathrm{tp}{=}1$) | $305$ PF |
| Long-horizon training | $K{=}10$ with KV cache, multi-res ($\mathrm{tp}{=}2$) | $1{,}003$ PF |
| DROID $720{\times}1280$ finetune | $3$-view $720{\times}1280$, $K{=}10$ with KV cache ($\mathrm{tp}{=}4$) | ${\sim}18{,}900$ PF |

Table 20: Per-step training compute at $8$B for the three stages. All values report total FLOPs per optimizer step across the full training job. One finetune step is ${\sim}19\times$ a long-horizon training step and ${\sim}62\times$ a short-horizon training step. The finetune uses a longer sequence: a $720{\times}1280$ image is a $45{\times}80{=}3{,}600$-token grid per view ($\times 3$ views $=10{,}800$ tokens, versus ${\sim}300$ tokens/view at $240{\times}320$), and self-attention is $\mathcal{O}(n^2)$ in tokens.

## 15.5 Stochastic upper-envelope selection

*Extracts the compute-optimal frontier of the downstream planning success-rate (reward) curves reported in the visual abstract (Figure 1).* This procedure applies to the RoboCasa downstream planning tasks, where higher success rate is better. Every model size contributes many checkpoints, so at a fixed size the (compute, success-rate) pairs are stochastic rather than a single clean curve: evaluation noise and training instabilities give a scatter of points at nearby compute values. Fitting a scaling law requires the compute-optimal upper envelope — the best achievable success rate at each compute — rather than the raw scatter, but the obvious envelope estimators are both unsatisfying. A running maximum over compute is not robust: a single lucky, high-variance checkpoint pulls the envelope up prematurely and the estimate never recovers. Fitting the law to all points instead is dragged toward the mean of the scatter, since many dominated, lower checkpoints outnumber the few near the ceiling.

We instead select frontier points with a stochastic upper-envelope procedure that tracks a running estimate of the achievable ceiling and admits only points consistent with it, rejecting downward outliers before they can corrupt the running estimate. Concretely, we pool all (compute, success-rate) pairs $(C_i, y_i)$ across model sizes (higher $y$ is better) and sort them by ascending compute. The running mean $m$ and variance $v$ are initialized from the first three points, which are always kept. Each subsequent point is compared against the current upper trend $m - k s$, where $s=\sqrt{v}$ and $k \geq 0$ is a rejection threshold in standard-deviation units: a point is accepted onto the frontier only if it does not fall more than $k$ standard deviations below the running mean. Accepted points update $m$ and $v$ with an exponentially-weighted (West) moving-average and moving-variance update governed by a retention factor $\alpha \in (0,1)$, so recent frontier points dominate the running estimate while stale ones decay away; rejected points leave $m$ and $v$ untouched, so a single downward outlier can neither join the frontier nor bias the trend used to judge later points. The scaling law is then fit only on the resulting frontier set. We use $\alpha = 0.9$ throughout, with a per-task rejection threshold matched to the four RoboCasa downstream planning tasks of the visual abstract: $k \approx 0.5$ for the two shorter-horizon, greedy tasks, a larger $k \approx 2$ for the noisier long-horizon obstacle task, and no rejection ($k \to \infty$, all points kept) for the object-push task, reflecting the differing success-rate evaluation noise of each task (short-horizon vs. long-horizon, and whether object interaction is involved).

points $\{(C_i, y_i)\}$ pooled across model sizes (higher $y$ is better); retention factor $\alpha \in (0,1)$; rejection threshold $k \geq 0$ frontier index set $S$ Sort points by ascending compute $C$ Initialize running mean $m$ and variance $v$ from the first three points $S \gets \{1, 2, 3\}$ $s \gets \sqrt{v}$ $S \gets S \cup \{i\}$ $d \gets y_i - m$ $m \gets m + (1 - \alpha) d$ $v \gets \alpha \big(v + (1 - \alpha) d^2\big)$ **reject** $i$ $\{(C_i, y_i) : i \in S\}$

The new-point weight $(1-\alpha)$ controls how quickly the running estimate adapts: $\alpha$ close to $1$ retains a long memory of past frontier points and adapts slowly, while smaller $\alpha$ tracks recent points more aggressively. Because $m$ and $v$ are updated only on accepted points, the procedure is robust to an arbitrary number of downward outliers at any compute scale, unlike a plain running maximum. A reference implementation is provided in `make_plot.py` as the function `stochastic_envelope`.

# 16 Encoder Choice and World-Model Scaling

Initially, we started the project by scaling the predictor on top of the V-JEPA 2 encoder. However, we faced numerous issues and instabilities during training. The predictor often collapsed beyond a certain model size, despite the frozen encoder, and increasing the dataset size often led to training instabilities or sometimes divergence. For both encoders, we worked with image features only. We hypothesize that this behavior can be attributed to the type of features the encoder computes.

Table 21 restates published evaluations of V-JEPA 2 \[7\] and V-JEPA 2.1 \[66\] on the classification, semantic segmentation, and depth estimation benchmarks shown in Figure 2 of the latter paper, together with IntPhys2 \[13\] results reported by Punzo et al. \[80\]. These are results from the cited papers, not evaluations conducted in this work.

Table 21 shows that the V-JEPA 2 and V-JEPA 2.1 encoders perform on par on image and video understanding tasks, measured through image and video classification, and V-JEPA 2.1 even obtains a lower reported score on the IntPhys2 intuitive physics task than V-JEPA 2. On the other hand, V-JEPA 2.1 substantially outperforms V-JEPA 2 on dense tasks such as depth estimation and semantic segmentation. Given this large gap, we hypothesize that high-quality dense features are the most important features for scaling robotic world models, even more important than features associated with physical understanding.

|  |  |  |  |  |
|:---|:---|:---|---:|---:|
| Type | Benchmark | Metric | V-JEPA 2 | V-JEPA 2.1 |
|  |  |  | ViT-g (1B) | ViT-G (2B) |
| Global | SSv2 action recognition | Top-1 (%) $\uparrow$ | 77.3 | 77.7 |
| Global | K400 action recognition | Top-1 (%) $\uparrow$ | 87.3 | 87.7 |
| Global | IN1K image classification | Top-1 (%) $\uparrow$ | 85.1 | 85.5 |
| Global | IntPhys2 \[13\] | VOE (%) $\uparrow$ | 66.0 | 58.8 |
| Dense | ADE20K semantic segmentation | mIoU (%) $\uparrow$ | 24.4 | 47.9 |
| Dense | NYUv2 depth estimation | RMSE $\downarrow$ | 0.642 | 0.307 |

Table 21: Restated results from Mur-Labadia et al. \[66\] (Tables 8–9) and Punzo et al. \[80\] (Table 1, IntPhys2); V-JEPA 2 classification results are also reported by Assran et al. \[7\] (Table 4). We distinguish global tasks (action recognition, image classification, and intuitive physics) from dense tasks (semantic segmentation and depth estimation), following the grouping in Figure 2 of Mur-Labadia et al. \[66\]. Classification uses attentive probes; segmentation and depth use linear probes, with frozen encoders. IntPhys2 reports mean violation-of-expectation (VOE) accuracy over three seeds with a temporal attentive probe at each model’s best reported layer. Higher accuracy and mIoU, and lower RMSE, are better. Model sizes and pretraining recipes differ, so this is not a controlled ablation.

[^1]: We use 9 datasets of Open-X Embodiment \[73\]: RT-1 \[14\], Bridge \[31\], Bridge V2 \[89\], QT-Opt \[53\], MT-Opt \[54\], RoboNet \[25\], Language-Table \[63\], BC-Z \[52\], FMB \[62\].

[^2]: Cosmos-CV4x8x8.

[^3]: It is easy to show that, for the latter, the dependency between $\ln(L-E)$ and $\ln C$ is a quadratic function of $\ln C$.
