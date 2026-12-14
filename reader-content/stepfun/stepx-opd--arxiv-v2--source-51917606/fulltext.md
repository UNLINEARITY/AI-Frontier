---
id: stepfun:stepx-opd--arxiv-v2--source-51917606
title: StepX-OPD: Rethinking Multi-Teacher On-Policy Distillation in Diffusion Models
source_url: https://arxiv.org/abs/2611.04386v2
source_sha256: 519176064668bc0c1a67a76ce7e9ec36211655d2e4dcff8c3bc260f3cb73c634
arxiv_id: 2611.04386
arxiv_version: v2
arxiv_eprint_sha256: b96e2f180432b97514bfdf4be509fe4587dd529e131adb343550ea664e3cff29
arxiv_main_tex: iclr2027_conference.tex
---
# StepX-OPD: Rethinking Multi-Teacher On-Policy Distillation in Diffusion Models

Chenru Wang$^{1*}$, Xuanyang Zhang$^{1\dagger}$, Yucheng Han$^{1}$, Wenbo Nie$^{1*}$, Wei Cheng$^{1}$,\
Xianfang Zeng$^{1}$, Gang YU$^{1}$, Chi Zhang$^{2\ddagger}$\
$^{1}$StepFun $^{2}$Westlake University\

**Abstract**

A deployable text-to-image diffusion model must hold several capabilities at once, such as instruction following, text rendering and human preference, and must sample in a few steps. Capabilities and few-step sampling are built in separate stages: a full-step model first consolidates capabilities through multi-teacher on-policy distillation, then serves as a fixed teacher for step distillation. Every full-step model we evaluate scores lower once compressed, and the second stage cannot begin until the first finishes. We introduce `StepX-OPD`, which merges the two stages: one student acquires every capability while learning to sample in a few steps, so frozen specialists supervise it on the states its own rollout visits rather than on a longer trajectory it never runs. Motivated by a decomposition of the rollout’s KL, we also regress the student’s velocity on the low-noise part of the rollout. Separately, we find that capability integration makes models write prompt words into images on prompts that never asked for text, and we give a variant that lowers it. We evaluate on SD3.5-Medium and FLUX.1-dev across instruction following, text rendering, image quality and human preference. On both architectures, `StepX-OPD` attains the highest normalized average score among the four-step methods compared and exceeds the forty-step Flow-OPD model, and on SD3.5-Medium it trains with about 37% fewer GPU-hours than sequential DiffusionOPD followed by step distillation.

![](images/88fa9e32e347445ba09eab460a2535659ae81092ff3f9efb561252f105defaed.webp)

Figure 1: Training cost for the displayed optimization stages (left) and four-step performance across nine benchmarks after fixed axis-wise normalization (right).

# 1 Introduction

Flow matching and diffusion models are widely used for text-to-image generation \[16, 6\]. A model prepared for deployment must meet two needs at once: it must be capable across composition, text rendering, image quality, and human preference, and it must be fast, measured by how few sampling steps its inference requires. Models meet these needs through two separate lines of post-training, one that integrates capabilities into a single model and one that compresses its sampling trajectory into a few steps. These two lines are developed independently, each advancing its own need while leaving the other untouched. Yet both needs are placed on the same deployed model, so capability integration and step distillation constrain that model together.

Existing methods address these two deployment needs separately. Capability integration builds on on-policy distillation, which supervises the student on states the student itself generates \[2\]. In continuous image generation, DiffusionOPD \[15\], Flow-OPD \[7\], and DanceOPD \[39\] use analytic transition KL or local regression to integrate capabilities, but retain full-step sampling. Step distillation, by contrast, starts from a teacher whose capabilities are already fixed. DMD \[32\] and DMD2\[33\] use a frozen teacher score and an auxiliary fake-score estimator, while Qwen-Image-Flash \[29\] combines a base teacher with a post-trained teacher. TDM \[20\], CDM \[18\], and SenseFlow \[8\] move supervision toward student-generated trajectories or nearby states, which improves the few-step trajectory. These compression methods still treat teacher capabilities as inputs. A multi-capability few-step model therefore continues to rely on a serial pipeline: multi-teacher capability integration first produces a full-step multi-capability model, and step distillation then treats that model as a fixed teacher for few-step compression. The serial pipeline lengthens training, because compression starts only once the full-step capability model finishes. Fig. 1 reports the training cost each optimization stage carries. Beyond this training cost, it leaves open the question: *do the capabilities integrated into the full-step model still hold once its sampling trajectory is compressed to a few steps?*

We test this directly by comparing each full-step capability model with its few-step compressed counterpart: Tab. 1 reports lower aggregate scores for every one of them after compression, with larger declines on individual metrics. Fig. 4 shows that these full-step OPD models already render prompt words into images more often than the base model, on prompts that neither request nor forbid text, before their trajectories are shortened. Transition matching in continuous-image OPD and marginal matching in DMD \[32\] and TDM \[20\] both admit reverse-KL interpretations over different distributions and states. Theorem 3 analyzes this relationship through a reverse-KL decomposition.

Motivated by this decomposition, we propose `StepX-OPD`, which integrates capabilities and compresses sampling in one training run, without an intermediate full-step OPD model. Frozen specialists supervise the student directly on the states its current few-step rollout visits, with each mini-batch going to the specialist for its training source. The same decomposition motivates `StepX-OPD` to also regress the student’s velocity on the low-noise part of the rollout, telling it not only which distribution to land in but also which direction to move.

We evaluate `StepX-OPD` on SD3.5-Medium \[6\] and FLUX.1-dev \[14\] across GenEval \[9\], OCR accuracy \[4, 5\], DeQA \[35\], PickScore \[13\] and their normalized Average, against sequential Flow-OPD + TDM and DiffusionOPD + TDM baselines. On both architectures, `StepX-OPD` achieves the highest Average among the few-step systems, 0.8901 and 0.8902, and exceeds the forty-step Flow-OPD model, and on SD3.5-Medium it trains with about 37% fewer GPU-hours than DiffusionOPD + TDM. On prompts that do not request text, recurrence rises from 21 images for the SD3.5-Medium base to 218 for DiffusionOPD, and `StepX-OPD`, trained with the DiffusionOPD teachers, reduces it to 94, and to 84 with its precise-teacher variant.

Our contributions are summarized as follows:

- We introduce `StepX-OPD`, which trains capability integration and few-step compression together on the student’s current rollout, with the routed specialist supplying both the distribution-matching and the velocity-regression targets.

- We measure unintended prompt-word rendering on prompts that neither request nor forbid text, find it rises with capability integration, and give a variant that reduces it.

- We show under a common protocol that every full-step capability model we evaluate scores lower once compressed, and that `StepX-OPD` attains the highest Average among the few-step systems on both architectures and, on SD3.5-Medium, trains with about 37% fewer GPU-hours than sequential DiffusionOPD + TDM.

# 2 Related work

#### Step distillation.

Within distribution-matching methods, DMD uses the difference between real and fake score fields as a reverse-KL gradient. It also adds regression on teacher-generated noise–image pairs, so part of the update still depends on a multi-step teacher sampler \[32\]. DMD2 removes this paired regression, uses two-time-scale updates to stabilize fake-score learning, adds adversarial training, and uses fixed-schedule backward simulation for multi-step students \[33\]. Decoupled DMD separates CFG augmentation from distribution matching and gives them different re-noising schedules, while retaining DMD2’s fixed simulation and fake-score training \[19\]. A data-dependent alternative, Moment Matching, matches conditional clean-data means. SiD derives data-free score identities \[25, 38\]. TDM instead matches intermediate trajectory marginals over step-dependent intervals, without instance-level trajectory matching \[20\]. SenseFlow adapts DMD to large flow backbones through implicit alignment, intra-segment guidance, real-data supervision, and a VFM discriminator, while keeping coarse fixed anchors \[8\]. CDM replaces fixed anchors with dynamically sampled on- and off-trajectory states. This broadens supervision but adds training-time evaluations, while inference uses the same number of steps \[18\]. Qwen-Image-Flash blends base and reinforcement-trained teacher scores with a fixed step schedule. The selected blend is more stable than its specialist-only setting \[29\]. TDM-R1 \[21\] reinforces a few-step TDM generator directly with non-differentiable rewards by learning per-step surrogate rewards along its deterministic trajectory, so its capabilities come from reward signals on the few-step generator itself, and existing specialist models do not serve as teachers. The distillation methods above still provide fixed capabilities to the distillation objective; Qwen’s blend is also fixed in advance rather than chosen from the states the student visits, motivating the on-policy routing methods discussed next.

#### On-policy distillation in diffusion models.

On-policy distillation lets a teacher supervise the states the student visits during generation, rather than states drawn from an offline trajectory or dataset. In multimodal language models, Vision-OPD \[36\] applies it as self-distillation: the same model acts as the teacher when it sees evidence-centered crops and as the student when it sees the full image, and training matches their next-token distributions along the student’s rollouts. In diffusion models, DiffusionOPD \[15\] lifts this idea from the discrete token transitions used in language models to the continuous-state denoising process, modeling each step as a Gaussian transition and deriving a closed-form per-step KL objective in place of a PPO-style surrogate. Flow-OPD \[7\] first trains a domain-specialized teacher per reward with single-reward GRPO, then merges the teachers into a cold-started student via on-policy sampling and task-routing labeling, adding a Manifold Anchor Regularization term in which a task-agnostic teacher anchors generation to a high-quality manifold. DanceOPD \[39\] treats each frozen capability as a velocity field over the denoising state space, routing each sample to one field, querying it once on a low-noise state from the student’s rollout, and training with a plain velocity mean-squared-error objective. A second arrangement applies on-policy supervision after step distillation rather than before it. D-OPSD \[12\] tunes an already step-distilled few-step model by having the same network act as teacher and student under different conditioning, the student seeing only the text prompt while the teacher also sees the target image, so it learns new concepts or styles on its rollout without degrading its distilled few-step behavior. Both arrangements treat capability integration and step-count reduction as separate stages; `StepX-OPD` places multi-teacher on-policy supervision inside the few-step distillation objective, carrying out both in a single stage.

For a broader review of unintended text rendering, see App. D.

# 3 Preliminaries

**Flow matching.** We use the rectified-flow convention $t\in[0,1]$, where $t=1$ is pure noise and $t=0$ is clean \[16, 6\], and denote the condition by $c$. The linear path is $$\begin{equation}
z_t=(1-t)x_0+t\epsilon .
\end{equation}$$ Here, $x_0$ is a clean sample and $\epsilon\sim\mathcal N(0,I)$, and differentiating Eq. 1 with respect to $t$ gives the target velocity $\mathrm dz_t/\mathrm dt=\epsilon-x_0$ that the student velocity $v_\theta$ regresses onto. We write $v_\phi$ for the teacher velocity, trained the same way, and use $1=\sigma_0>\cdots>\sigma_N=0$ for the student grid. Sampling advances along that grid by the deterministic Euler update $$\begin{equation}
z_{\sigma_{i+1}}=z_{\sigma_i}+(\sigma_{i+1}-\sigma_i)\,v_\theta(z_{\sigma_i},\sigma_i),
\end{equation}$$ whose step $\sigma_{i+1}-\sigma_i$ is negative because the grid decreases from noise to clean.

**Distribution matching.** At the clean terminal distribution, DMD \[32, 33\] minimizes the reverse KL $\mathrm D_{\mathrm{KL}}(q_\theta^{\mathrm{clean}}\,\|\,p_\phi^{\mathrm{clean}})$. TDM \[20\] extends the same marginal matching to intermediate rollout distributions: $$\begin{equation}
\mathcal L_{\mathrm{TDM}}=\sum_{i=1}^{N}\mathbb E_{\tau\sim\pi_i}\!\left[\lambda_\tau\,\mathrm D_{\mathrm{KL}}(q_{\theta,\tau}^i\,\|\,p_{\phi,\tau})\right].
\end{equation}$$ Here, $q_\theta^i=\operatorname{Law}(z_{\sigma_i})$, $q_{\theta,\tau}^i=k_{\tau|\sigma_i}q_\theta^i$, and $\operatorname{supp}(\pi_i)\subset[\sigma_i,\sigma_{i-1}]$; $p_{\phi,\tau}$ is the teacher marginal and $\lambda_\tau$ is the timestep weight. Its gradient is estimated by $$\begin{equation}
\nabla_\theta\mathcal L_{\mathrm{TDM}}\approx\sum_{i=1}^{N}\mathbb E_{\tau\sim\pi_i,\,z_\tau\sim q_{\theta,\tau}^i}\!\left[\lambda_\tau J_\tau^\top(s_\psi-s_{\phi,\tau})\right].
\end{equation}$$ Here, $s_\psi\approx s_{\theta,\tau}^i=\nabla_{z_\tau}\log q_{\theta,\tau}^i$, $s_{\phi,\tau}=\nabla_{z_\tau}\log p_{\phi,\tau}$, and $J_\tau=\partial z_\tau/\partial\theta$.

**On-policy distillation.** OPD \[15, 7\] matches the conditional transition reverse KL at the same student-visited state: $$\begin{equation}
\mathrm D_{\mathrm{KL}}\!\left(q_{\theta,i}(\cdot|z_{\sigma_i})\,\|\,p_{\phi,i}(\cdot|z_{\sigma_i})\right)=\omega_i\left\|v_\theta(z_{\sigma_i},\sigma_i)-v_\phi(z_{\sigma_i},\sigma_i)\right\|^2.
\end{equation}$$ Here, $q_{\theta,i}(\cdot|z_{\sigma_i})$ and $p_{\phi,i}(\cdot|z_{\sigma_i})$ are the student and teacher kernels, $\Delta_i=\sigma_i-\sigma_{i+1}>0$, and $g_i$ is the diffusion coefficient at $\sigma_i$; they share covariance $g_i^2\Delta_i I$, and $\omega_i=\frac{\Delta_i}{2}(\frac1{g_i}+\frac{g_i(1-\sigma_i)}{2\sigma_i})^2$ for $0<\sigma_i<1$. The later batch-gated velocity MSE is an unweighted surrogate of this term, and the weight $w_b$ that App. A derives is a separate marginal-KL weight.

# 4 Method

In this section, we introduce our proposed `StepX-OPD`, which trains one $N$-step student in a single run. The training source of each mini-batch picks the frozen specialist that supplies the target for that batch. The specialist supervises states built on the student’s own few-step rollout, through the distribution-matching loss of TDM \[20\] and a velocity regression on the low-noise part of the rollout, which the decomposition in Sec. 4.3 motivates. Alg. 1 in App. B summarizes one training step, and the rest of this section describes source routing, the supervision states, and the low-noise velocity regression in turn.

## 4.1 Source routing to frozen specialists

Each training step draws its mini-batch from a single training source $d$ among $\{\mathcal C_d\}$, rather than mixing sources within a batch, and this source choice determines which model serves as the active target $v^{\mathrm{tgt}}$ for every supervision state drawn from that batch. During an early warmup, $v^{\mathrm{tgt}}$ is the frozen initial student $v_{\theta_0}^{\mathrm{stu}}$, letting the student’s own few-step rollout settle before any teacher enters. Afterward, a static lookup $r$ maps the batch’s source $d$ to one of $M$ frozen specialists $\{v_m^{\mathrm{tea}}\}_{m=1}^M$, and $v^{\mathrm{tgt}}$ becomes the routed specialist $v_{r(d)}^{\mathrm{tea}}$. Because $r$ depends only on the sampled source and is fixed before the forward pass begins, every data-parallel process resolves the same routed teacher for a given step without exchanging any information. Each training source corresponds to one capability a specialist was trained to supply, so routing by source sends every mini-batch to the one specialist whose target behavior matches the capability that source is meant to teach.

## 4.2 Supervision states on the randomized rollout

Inspired by CDM \[18\], DiDi-Instruct \[37\], and the public implementation of TDM \[20\], the student rolls out on a grid $1=\sigma_0>\sigma_1>\dots>\sigma_N=0$ with both ends pinned and interior nodes redrawn before every training step. The rollout produces states only at these nodes. To supervise at a time between two nodes, `StepX-OPD` constructs a state there.

Given this randomized rollout grid, `StepX-OPD` first selects one segment $[\sigma_\ell,\sigma_u]$ uniformly at random, then draws a base time $\tau_{\text{base}}$ uniformly within it, with $\sigma_\ell\le\tau_{\text{base}}<\sigma_u$. Let $z_{\text{start}}$ be the state at $\sigma_u$ and $z_{\text{end}}$ the state at $\sigma_\ell$, and interpolate between them using $$\begin{align}
 x_{\text{base}} &= \gamma\, z_{\text{start}} + (1-\gamma)\, \operatorname{sg}[z_{\text{end}}].
\end{align}$$ where $\gamma = \frac{\tau_{\text{base}}-\sigma_\ell}{\sigma_u-\sigma_\ell}$. Here $\operatorname{sg}$ denotes the stop-gradient. When $\tau_{\text{base}}=\sigma_\ell$, $\gamma=0$ and Eq. 6 reduces to $x_{\text{base}}=\operatorname{sg}[z_{\text{end}}]$, so the construction includes direct re-noising from the lower endpoint as a special case. The two rollout states being interpolated are related by Eq. 2, since that is the update the rollout visiting them took, which lets $x_{\text{base}}$ be characterized exactly.

The interpolated state $x_{\text{base}}$ is exactly the state a first-order Euler step from $z_{\text{start}}$ reaches at $\tau_{\text{base}}$, and App. A proves this as Lemma 1.

Conditioned on the grid and $\tau_{\text{base}}$, we sample the supervision time $\tau\sim U[\tau_{\text{base}},\sigma_u]$. We obtain $z_\tau$ from $x_{\text{base}}$ by the exact forward SDE transition from $\tau_{\text{base}}$ to $\tau$, whose coefficients App. A derives by matching moments with the Euler re-noising law of Lemma 1. With $\alpha_t=1-t$ and $\sigma_t=t$, this re-noising step is $$\begin{equation}
z_\tau = \kappa\, x_{\text{base}} + \beta\,\epsilon,
\end{equation}$$ where $\epsilon$ is a standard Gaussian draw, $\kappa = \frac{\alpha_\tau}{\alpha_{\tau_{\text{base}}}}$, and $\beta = \sqrt{\max\!\big(\sigma_\tau^2 - (\kappa\,\sigma_{\tau_{\text{base}}})^2,\ 0\big)}$. Because $\tau$ remains inside the sampled segment $[\tau_{\text{base}},\sigma_u]$, Lemma 1 applies directly and $z_\tau$ carries $x_{\text{base}}$’s own conditional law forward to $\tau$ exactly.

## 4.3 Low-noise velocity regression

Theorem 3 shows that, under its assumptions, $$\begin{equation}
\mathrm D_{\mathrm{KL}}(q_b\|p_b)
= \mathbb E_T\,\mathrm D_{\mathrm{KL}}(q_T\|p_T)
+ \mathbb E\big[w_b(T)\,\|v_q(Z_T,T)-v_p(Z_T,T)\|^2\big],
\end{equation}$$ where $q_t$ and $p_t$ are the rollout state’s own distribution and the teacher distribution at time $t$, $v_q$ and $v_p$ are the velocity fields induced by these two forward-smoothed laws, and $Z_T$ is the state at a time $T$ drawn uniformly on the segment. The weight is $$\begin{equation}
w_b(t) = (t_i-t)\,\frac{1-t}{t}, \qquad b<t<t_i,
\end{equation}$$ where $b$ is the base time and $t_i$ the segment’s upper endpoint. Because $w_b$ increases as $t$ decreases toward the low-noise end of the segment, Theorem 3 motivates adding velocity regression as an auxiliary term on the low-noise part of the rollout. App. A gives the full statement, the proof, and the bound relating the student network to the field its rollout induces. See App. A.5 for how the implemented objective below relates to the quantities in the theorem.

For each sampled state $z_\tau$, the active target $v^{\mathrm{tgt}}$ selected by source routing (see Sec. 4.1) supplies the instantaneous classifier-free guided velocity $\tilde v^{\mathrm{tgt}}=v_{\mathrm{cfg}}^{\mathrm{tgt}}(z_\tau,\tau,c)=v^{\mathrm{tgt}}(z_\tau,\tau,\varnothing)+w\,[v^{\mathrm{tgt}}(z_\tau,\tau,c)-v^{\mathrm{tgt}}(z_\tau,\tau,\varnothing)]$ with guidance scale $w$. The trainable student $v_\theta^{\mathrm{stu}}$ makes an additional forward pass at the same state and time and regresses toward this frozen target through $$\begin{equation}
\mathcal{L}_{\text{v}}(\tilde v^{\mathrm{tgt}})=\frac{1}{N_{\mathrm{elt}}}\sum_{j=1}^{B}\big\|v_\theta^{\mathrm{stu}}(z_{\tau_j},\tau_j,c)-\operatorname{sg}\big[\tilde v_j^{\mathrm{tgt}}\big]\big\|_2^2,
\end{equation}$$ where $B$ is the number of sampled states in the batch, and $N_{\mathrm{elt}}$ is the number of packed tensor elements those states carry. Eq. 10 is the unweighted surrogate of the conditional-transition KL in Eq. 5: dropping the weight $\omega_i$ and averaging the squared distance elementwise rather than summing it yields the $1/N_{\mathrm{elt}}$ factor, and the target becomes the guided, per-step $\tilde v^{\mathrm{tgt}}$ rather than a single fixed teacher velocity $v_\phi$. The auxiliary term is gated once per mini-batch, using the batch-mean sampled time: with training step $s$, configured start step $s_{\mathrm{v}}$, sampled times $\{\tau_j\}_{j=1}^B$, and threshold $\tau_{\mathrm{v}}$, $$\begin{equation}
g_{\mathrm{v}}=\mathbf{1}\!\left\{s\ge s_{\mathrm{v}}\right\}\,\mathbf{1}\!\left\{\bar\tau\le\tau_{\mathrm{v}}\right\},
\qquad \bar\tau=\frac{1}{B}\sum_{j=1}^{B}\tau_j.
\end{equation}$$ This supplies direct local velocity supervision near the clean endpoint, where the capability signal must be transferred through the student’s on-policy states. The same target $\tilde v^{\mathrm{tgt}}$ also supplies the teacher score for the distribution-matching term $\mathcal{L}_{\mathrm{TDM}}(\tilde v^{\mathrm{tgt}})$, which follows the gradient estimator of Eq. 4 with the teacher score $s_{\phi,\tau}$ evaluated at $\tilde v^{\mathrm{tgt}}$. The total objective is $$\begin{equation}
\mathcal{L}_{\mathrm{total}} = \mathcal{L}_{\mathrm{TDM}}(\tilde v^{\mathrm{tgt}}) + w_{\text{v}} g_{\mathrm{v}}\,\mathcal{L}_{\mathrm{v}}(\tilde v^{\mathrm{tgt}}).
\end{equation}$$ See App. E.2 for an optional target that replaces this instantaneous velocity with an average taken along a short guided rollout from the supervision state.

| Base Model | Model | NFEs | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| SD3.5-Medium | Base | 80 | 0.666 | 0.529 | 4.045 | 21.79 | 0.7105 |
|  | GenEval Teacher | 80 | 0.946 | 0.597 | 3.965 | 21.66 | 0.7923 |
|  | OCR Teacher | 80 | 0.656 | 0.924 | 3.849 | 21.66 | 0.7957 |
|  | PickScore Teacher | 80 | 0.744 | 0.629 | 4.166 | 23.30 | 0.7756 |
|  | Flow-OPD | 80 | 0.905 | 0.885 | 4.268 | 22.66 | 0.8788 |
|  | DiffusionOPD | 80 | 0.945 | 0.930 | 4.113 | 23.68 | 0.9022 |
| 2-8 | Base + TDM | 4 | 0.653 | 0.335 | 4.002 | 21.87 | 0.6573 |
|  | Flow-OPD + TDM | 4 | 0.875 | 0.751 | 4.217 | 22.60 | 0.8345 |
|  | DiffusionOPD + TDM | 4 | 0.838 | 0.833 | 3.952 | 23.41 | 0.8403 |
|  | `StepX-OPD` (Ours) | 4 | 0.944 | 0.899 | 4.170 | 22.98 | 0.8901 |
| FLUX.1-dev | Base | 40 | 0.655 | 0.588 | 4.298 | 21.96 | 0.7368 |
|  | GenEval Teacher | 40 | 0.900 | 0.663 | 4.333 | 22.06 | 0.8195 |
|  | OCR Teacher | 40 | 0.670 | 0.942 | 4.254 | 21.99 | 0.8270 |
|  | PickScore Teacher | 40 | 0.690 | 0.678 | 4.153 | 23.57 | 0.7765 |
|  | Flow-OPD | 40 | 0.880 | 0.913 | 4.247 | 23.50 | 0.8864 |
|  | DiffusionOPD | 40 | 0.892 | 0.933 | 4.225 | 23.58 | 0.8943 |
| 2-8 | Base + TDM | 4 | 0.632 | 0.557 | 4.340 | 21.94 | 0.7252 |
|  | Flow-OPD + TDM | 4 | 0.864 | 0.901 | 4.087 | 23.30 | 0.8695 |
|  | DiffusionOPD + TDM | 4 | 0.882 | 0.925 | 4.005 | 23.32 | 0.8761 |
|  | `StepX-OPD` (Ours) | 4 | 0.890 | 0.929 | 4.233 | 23.28 | 0.8902 |

# 5 Experiments

In this section, we present the experiments that evaluate the effectiveness of `StepX-OPD`. See App. F for additional experiments.

## 5.1 Experimental setup

**Model.** We evaluate two base architectures, SD3.5-Medium \[6\] and FLUX.1-dev \[14\]. For each, the joint OPD models and task-specialist teachers use forty-step generation and the step-distilled students, including `StepX-OPD`, use four steps. Every evaluated model is sampled at $512\times512$ resolution. On SD3.5-Medium, full-step models use a classifier-free guidance scale of 4.5 and four-step students a scale of 1.0. FLUX.1-dev instead carries a distilled guidance embedding, set to 3.5 at forty steps and 1.0 at four steps, with classifier-free guidance disabled throughout.

**Benchmark.** We evaluate each base model, its task specialists, and its joint OPD models at forty steps, together with step-distilled variants of the base and joint OPD models at four steps, on GenEval \[9\], OCR accuracy \[4, 5\], DeQA \[35\], and PickScore \[13\], combined into a single Average score. Tab. 1 reports these four measures and Average for both SD3.5-Medium and FLUX.1-dev under the same protocol, and Tab. 10 additionally reports CLIPScore \[31\], HPSv2.1 \[28\], Aesthetic \[1\], ImageReward \[30\], and UnifiedReward \[27\] for the SD3.5-Medium rows, outside the Average score. See App. C for the Average formula, the generated image counts, and the scoring procedures.

![](images/60e38c86bdeacf355139dd5cfd7d0b0f27dbd4d0ebcfcdfb21ffd46dcb7bcb15.webp)

Figure 2: Qualitative comparison result from benchmark.

![](images/dd68a505e9b7c9a945617c79511efd7830ca0b6acdd804e04a4c34ca6d19f7e1.webp)

Figure 3: Qualitative comparison result from generated prompt.

**Implementation details.** For the SD3.5-Medium four-step distillation main run, we adapt the transformer with rank-32 LoRA student and fake adapters, trained at learning rates $2\times10^{-6}$ and $1\times10^{-5}$ respectively, on four-step on-policy rollouts. Multi-teacher supervision covers the GenEval, OCR, and PickScore training sources, and `StepX-OPD` combines trajectory distribution matching with low-noise velocity regression against the routed teacher under static source routing, applied from step 500 onward, weighted by $w_{\text{v}}=0.5$, and gated on the batch-mean sampled time with a threshold of 0.5. For the SD3.5-Medium main run, we train with FSDP across 4 processes at a per-rank batch size of 64, giving a global batch size of 256, with 200-step optimizer warmups. The frozen initial student supplies the self-distillation target during the first 200 steps; afterward, source routing sends the whole mini-batch to one of three frozen DiffusionOPD teachers, with a static lookup routing the GenEval, OCR, and PickScore training sources to the GenEval, OCR, and aesthetic teachers, respectively.

## 5.2 Main results

**Quantitative.** To test whether joint training can deliver integrated capability at four steps, Tab. 1 compares `StepX-OPD` with four-step TDM baselines and forty-step OPD models on both SD3.5-Medium and FLUX.1-dev. `StepX-OPD` reaches a four-step Average of 0.8901 on SD3.5-Medium and 0.8902 on FLUX.1-dev, against 0.8403 and 0.8761 for the next-best four-step baseline on each.

**Qualitative comparison.** Fig. 2 compares the forty-step and four-step models on one prompt from each of two benchmarks. On these two prompts, `StepX-OPD` reproduces the object relations the forty-step models render, while the other four-step columns shown here do not; `StepX-OPD` is also the only one of the six columns shown in this figure that spells the poster title correctly. Fig. 3 compares the four-step models on prompts written for this comparison. Further examples appear in App. 9.

## 5.3 Prompt-word recurrence

To test whether capability integration is accompanied by unintended prompt-word rendering, Tab. 6 counts recurrence across eight models on prompts that do not request text, with seven models sampled at forty steps and `StepX-OPD` at four steps; Fig. 4 repeats the comparison on a stricter prompt subset. The largest shift is on SD3.5-Medium, where recurrence rises from 21 images for the base model to 218 for DiffusionOPD. This shows that the recurrence measure exposes a text-rendering side effect associated with capability integration. `StepX-OPD`, trained with the DiffusionOPD teachers, reduces this count to 94.

![](images/f5a92ca998b43833f57c8a8dc7707c6228d0bfa7a549746246e0ad8415621c06.webp)

Figure 4: Text that models render into the image. The left panel shows generations on the *No text called for* prompt group; the right panel counts the generations whose detected on-image text reproduces a word from the prompt, on that same group and on *Text content specified*, drawn on separate scales.

## 5.4 Ablation and analysis

**Supervision-point construction.** To assess supervision-point construction, Tab. 2 compares fixed-grid endpoints, randomized-grid endpoints, and randomized-grid interpolated re-noising. Replacing the fixed grid with the randomized one raises Average from 0.7090 to 0.7548, and moving the re-noising source from the segment endpoint to an interpolated point raises it further to 0.8240, with OCR rising from 0.4499 to 0.5776 to 0.7968 across the same three rows. Both changes therefore improve the aggregate score.

**Velocity-regression target source.** The additive initialization used in this section adds the SFT increment at full weight on top of the mean of the three specialist increments. Tab. 4 compares regressing toward the routed teacher’s own velocity field against regressing toward a separate, dedicated quality teacher under low-noise coverage. The routed target reaches an Average of 0.8901, versus 0.8446 for the dedicated target.

| Rollout grid | Re-noising source | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|
| Fixed | Segment endpoint | 0.7230 | 0.4499 | 4.003 | 22.42 | 0.7090 |
| Randomized | Segment endpoint | 0.7523 | 0.5776 | **4.129** | 22.46 | 0.7548 |
| Randomized | Interpolated | **0.8198** | **0.7968** | 4.076 | **22.47** | **0.8240** |

**Teacher selection.** To test how each mini-batch should pick which DiffusionOPD teacher supplies its distribution-matching target, Tab. 3 compares source routing, in which a mini-batch drawn from one training source is routed to that source’s dedicated teacher, against two alternatives that break this correspondence: assigning a teacher at random per mini-batch, and averaging the three teachers’ velocity fields into a single uniform target. Source routing reaches 0.8986 on OCR against 0.7388 for random assignment and 0.6738 for uniform averaging, the largest separation among the three rows, and source routing also reaches the highest GenEval, PickScore, and Average. Matching each mini-batch’s teacher to its training source therefore matters most for the text-rendering objective.

**Initialization from released adapters.** To test dependence on student initialization, Tab. 4 compares TDM and `StepX-OPD` from the released Flow-OPD and DiffusionOPD adapters. In each pair `StepX-OPD` uses the specialist teachers of the same family as the adapter, the Flow-OPD teachers from the Flow-OPD adapter and the DiffusionOPD teachers from the DiffusionOPD adapter. From the Flow-OPD adapter, `StepX-OPD` raises Average from 0.8345 to 0.8746, the larger gain of the two pairs, and `StepX-OPD` also reaches the higher score from the DiffusionOPD adapter.

| Teacher selection | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| Source routing | **0.9442** | **0.8986** | 4.170 | **22.98** | **0.8901** |
| Random teacher | 0.9241 | 0.7388 | **4.203** | 22.37 | 0.8410 |
| Uniform teacher average | 0.9292 | 0.6738 | 4.179 | 22.18 | 0.8230 |

| Coverage | Target | Gen $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | Pick $\uparrow$ | Avg $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|
| Low-noise | Routed | **0.9442** | **0.8986** | **4.170** | **22.98** | **0.8901** |
|  | Dedicated | 0.8822 | 0.8127 | 4.057 | 22.67 | 0.8446 |
| Full-range | Routed | 0.8894 | 0.8341 | 4.121 | 22.73 | 0.8555 |
|  | Dedicated | 0.8535 | 0.7832 | 4.115 | 22.03 | 0.8268 |

| Init. | Method | Gen $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | Pick $\uparrow$ | Avg $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|
|  | TDM | 0.875 | 0.751 | **4.217** | 22.60 | 0.8345 |
| Flow-OPD | `StepX-OPD` | **0.909** | **0.897** | 4.103 | **22.68** | **0.8746** |
|  | TDM | 0.838 | 0.833 | 3.952 | **23.41** | 0.8403 |
| DiffusionOPD | `StepX-OPD` | **0.906** | **0.893** | **4.056** | 22.92 | **0.8727** |

**Velocity-regression term.** To examine how the velocity-regression term should be applied, Tab. 5 compares omitting it against applying it from step 0 and from step 500. All three rows share the same SD3.5-Medium four-step student, SFT-additive initialization, three DiffusionOPD specialists, fixed source routing, source mixture, randomized-grid interpolated re-noising, optimizer configuration, training-step count, and evaluation protocol, with FSDP across 4 processes at a per-rank batch of 64 (global batch 256); this controls the update budget and recipe, so the routed multi-teacher row without velocity regression is the matched baseline. Omitting the term reaches an Average of 0.8722, and applying it from step 0 and from step 500 reaches 0.8895 and 0.8901.

**SFT-increment merge weight.** To compare how the SFT increment enters the student initialization, Tab. 5 tests the SFT increment on its own, the base merge, a four-model mean that averages the SFT and the three specialist increments together, and the additive merge defined above. See App. C for the expressions. Each row evaluates the initialization weights themselves, before `StepX-OPD` training is applied. The additive variant reaches the highest Average, 0.8348 versus 0.8219 for the next-best row. This supports the additive merge as the strongest initialization variant tested.

| Velocity regression | Gen $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | Pick $\uparrow$ | Avg $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| w/o regression | 0.9434 | 0.8656 | **4.178** | 21.95 | 0.8722 |
| from step 0 | **0.9444** | 0.8950 | 4.177 | 22.96 | 0.8895 |
| from step 500 | 0.9442 | **0.8986** | 4.170 | **22.98** | **0.8901** |

| Initialization | Gen $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | Pick $\uparrow$ | Avg $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| SFT | 0.9007 | 0.6343 | 4.024 | 22.63 | 0.8025 |
| Merge | 0.8664 | **0.7296** | 4.101 | 22.65 | 0.8219 |
| SFT Merge (mean) | 0.8758 | 0.7054 | **4.116** | 22.65 | 0.8189 |
| SFT Merge (additive) | **0.9273** | 0.7294 | 4.050 | **22.68** | **0.8348** |

# 6 Conclusion

Multi-capability, few-step text-to-image models are typically built in two stages: a full-step model consolidates capabilities, then serves as a fixed teacher for compression. This lengthens training, and the capabilities gathered in the first stage do not fully survive into the second. `StepX-OPD` merges the two stages, learning capabilities directly on the few-step trajectory the deployed model runs and removing the intermediate full-step teacher. A reverse-KL decomposition motivates velocity regression on the trajectory’s low-noise part. Capability integration also leads models to render prompt words into images on prompts that neither request nor forbid text, and we give a variant of `StepX-OPD` that reduces this behavior. Evaluated on SD3.5-Medium and FLUX.1-dev, `StepX-OPD` reaches the highest Average among the four-step methods on both and exceeds the forty-step Flow-OPD, and on SD3.5-Medium it trains with about 37% fewer GPU-hours than sequential DiffusionOPD followed by step distillation.

## References

[1] Naila Murray, Luca Marchesotti, and Florent Perronnin. Ava: A large-scale database for aesthetic visual analysis. In *2012 IEEE Conference on Computer Vision and Pattern Recognition*, pages 2408–2415, 2012.

[2] Rishabh Agarwal, Nino Vieillard, Yongchao Zhou, Piotr Stanczyk, Sabela Ramos Garea, Matthieu Geist, and Olivier Bachem. On-policy distillation of language models: Learning from self-generated mistakes. In B. Kim, Y. Yue, S. Chaudhuri, K. Fragkiadaki, M. Khan, and Y. Sun, editors, *International Conference on Learning Representations*, volume 2024, pages 21246–21263, 2024.

[3] Kevin Black, Michael Janner, Yilun Du, Ilya Kostrikov, and Sergey Levine. Training diffusion models with reinforcement learning. In *International Conference on Learning Representations*, volume 2024, pages 4965–4987, 2024.

[4] Jingye Chen, Yupan Huang, Tengchao Lv, Lei Cui, Qifeng Chen, and Furu Wei. Textdiffuser: Diffusion models as text painters. , 36:9353–9387, 2023.

[5] Cheng Cui, Ting Sun, Manhui Lin, Tingquan Gao, Yubo Zhang, Jiaxuan Liu, Xueqing Wang, Zelun Zhang, Changda Zhou, Hongen Liu, Yue Zhang, Wenyu Lv, Kui Huang, Yichao Zhang, Jing Zhang, Jun Zhang, Yi Liu, Dianhai Yu, and Yanjun Ma. Paddleocr 3.0 technical report, 2025.

[6] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, Dustin Podell, Tim Dockhorn, Zion English, and Robin Rombach. Scaling rectified flow transformers for high-resolution image synthesis. In *Proceedings of the 41st International Conference on Machine Learning*, ICML’24. JMLR.org, 2024.

[7] Zhen Fang, Wenxuan Huang, Yu Zeng, Yiming Zhao, Shuang Chen, Kaituo Feng, Yunlong Lin, Lin Chen, Zehui Chen, Shaosheng Cao, et al. Flow-opd: On-policy distillation for flow matching models. , 2026.

[8] Xingtong Ge, Xin Zhang, Tongda Xu, Yi Zhang, Xinjie Zhang, Yan Wang, and Jun Zhang. Senseflow: Scaling distribution matching for flow-based text-to-image distillation. , 2025.

[9] Dhruba Ghosh, Hannaneh Hajishirzi, and Ludwig Schmidt. Geneval: an object-focused framework for evaluating text-to-image alignment. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, NIPS ’23, Red Hook, NY, USA, 2023. Curran Associates Inc.

[10] Yunqi Hong, Kuei-Chun Kao, Hengguang Zhou, and Cho-Jui Hsieh. Understanding reward hacking in text-to-image reinforcement learning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR) Findings*, pages 4245–4255, June 2026.

[11] Haoqi Hu, Tongji Luo, Li Zhang, and Boning Zhou. Tangpoetrybench: A multi-dimensional benchmark and rubric-conditioned evaluator for poetry-to-image generation. , 2026.

[12] Dengyang Jiang, Xin Jin, Dongyang Liu, Zanyi Wang, Mingzhe Zheng, Ruoyi Du, Xiangpeng Yang, Qilong Wu, Zhen Li, Peng Gao, Harry Yang, and Steven Hoi. D-opsd: On-policy self-distillation for continuously tuning step-distilled diffusion models. , 2026.

[13] Yuval Kirstain, Adam Polyak, Uriel Singer, Shahbuland Matiana, Joe Penna, and Omer Levy. Pick-a-pic: an open dataset of user preferences for text-to-image generation. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, NIPS ’23, Red Hook, NY, USA, 2023. Curran Associates Inc.

[14] Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, Sumith Kulal, Kyle Lacey, Yam Levi, Cheng Li, Dominik Lorenz, Jonas Müller, Dustin Podell, Robin Rombach, Harry Saini, Axel Sauer, and Luke Smith. Flux.1 kontext: Flow matching for in-context image generation and editing in latent space, 2025.

[15] Quanhao Li, Junqiu Yu, Kaixun Jiang, Yujie Wei, Zhen Xing, Pandeng Li, Ruihang Chu, Shiwei Zhang, Yu Liu, and Zuxuan Wu. Diffusionopd: A unified perspective of on-policy distillation in diffusion models. , 2026.

[16] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In *The Eleventh International Conference on Learning Representations*, 2023.

[17] Jie Liu, Gongye Liu, Jiajun Liang, Yangguang Li, Jiaheng Liu, Xintao Wang, Pengfei Wan, Di ZHANG, and Wanli Ouyang. Flow-GRPO: Training flow matching models via online RL. In *The Thirty-ninth Annual Conference on Neural Information Processing Systems*, 2025.

[18] Tao Liu, Hao Yan, Mengting Chen, Taihang Hu, Zhengrong Yue, Zihao Pan, Jinsong Lan, Xiaoyong Zhu, Ming-Ming Cheng, Bo Zheng, and Yaxing Wang. Continuous-time distribution matching for few-step diffusion distillation, 2026.

[19] Dongyang Liu, Peng Gao, David Liu, Ruoyi Du, Zhen Li, Qilong Wu, Xin Jin, Sihan Cao, Shifeng Zhang, Steven HOI, and Hongsheng Li. Decoupled DMD: CFG augmentation as the spear, distribution matching as the shield. In *The Fourteenth International Conference on Learning Representations*, 2026.

[20] Yihong Luo, Tianyang Hu, Jiacheng Sun, Yujun Cai, and Jing Tang. Learning few-step diffusion models by trajectory distribution matching. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 17719–17728, October 2025.

[21] Yihong Luo, Tianyang Hu, Weijian Luo, and Jing Tang. Tdm-r1: Reinforcing few-step diffusion models with non-differentiable reward, 2026.

[22] Siwei Lyu. Interpretation and generalization of score matching. In *Proceedings of the Twenty-Fifth Conference on Uncertainty in Artificial Intelligence*, UAI ’09, page 359–366, Arlington, Virginia, USA, 2009. AUAI Press.

[23] Joanna Materzyńska, Antonio Torralba, and David Bau. Disentangling visual and written concepts in clip. In *2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 16389–16398, 2022.

[24] Juan Rodriguez, Haotian Zhang, Abhay Puri, Rishav Pramanik, Aarash Feizi, Pascal Wichmann, Arnab Mondal, Mohammad R Samsami, Rabiul Awal, Perouz Taslakian, et al. Rendering-aware reinforcement learning for vector graphics generation. In *NeurIPS*, 2025.

[25] Tim Salimans, Thomas Mensink, Jonathan Heek, and Emiel Hoogeboom. Multistep distillation of diffusion models via moment matching. In *Proceedings of the 38th International Conference on Neural Information Processing Systems*, NIPS ’24, Red Hook, NY, USA, 2024. Curran Associates Inc.

[26] Keqiang Sun, Junting Pan, Yuying Ge, Hao Li, Haodong Duan, Xiaoshi Wu, Renrui Zhang, Aojun Zhou, Zipeng Qin, Yi Wang, et al. Journeydb: A benchmark for generative image understanding. , 36:49659–49678, 2023.

[27] Yibin Wang, Yuhang Zang, Hao Li, Cheng Jin, and Jiaqi Wang. Unified reward model for multimodal understanding and generation. , 2025.

[28] Xiaoshi Wu, Yiming Hao, Keqiang Sun, Yixiong Chen, Feng Zhu, Rui Zhao, and Hongsheng Li. Human preference score v2: A solid benchmark for evaluating human preferences of text-to-image synthesis. , 2023.

[29] Tianhe Wu, Kun Yan, Zikai Zhou, Lihan Jiang, Jiahao Li, Jie Zhang, Kaiyuan Gao, Ningyuan Tang, Shengming Yin, Xiaoyue Chen, et al. Qwen-image-flash: Beyond objective design. , 2026.

[30] Jiazheng Xu, Xiao Liu, Yuchen Wu, Yuxuan Tong, Qinkai Li, Ming Ding, Jie Tang, and Yuxiao Dong. Imagereward: learning and evaluating human preferences for text-to-image generation. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, pages 15903–15935, 2023.

[31] Zipeng Xu, Songlong Xing, Enver Sangineto, and Nicu Sebe. Spectralclip: Preventing artifacts in text-guided style transfer from a spectral perspective. In *2024 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV)*, pages 5109–5118, 2024.

[32] Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In *2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 6613–6623, 2024.

[33] Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, and William T. Freeman. Improved distribution matching distillation for fast image synthesis. In A. Globerson, L. Mackey, D. Belgrave, A. Fan, U. Paquet, J. Tomczak, and C. Zhang, editors, *Advances in Neural Information Processing Systems*, volume 37, pages 47455–47487. Curran Associates, Inc., 2024.

[34] TaeHo Yoon, Kibeom Myoung, Keon Lee, Jaewoong Cho, Albert No, and Ernest K. Ryu. Censored sampling of diffusion models using 3 minutes of human feedback. In *Proceedings of the 37th International Conference on Neural Information Processing Systems*, NIPS ’23, Red Hook, NY, USA, 2023. Curran Associates Inc.

[35] Zhiyuan You, Xin Cai, Jinjin Gu, Tianfan Xue, and Chao Dong. Teaching large language models to regress accurate image quality scores using score distribution. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 14483–14494, 2025.

[36] Qianhao Yuan, Jie Lou, Xing Yu, Hongyu Lin, Le Sun, Xianpei Han, and Yaojie Lu. Vision-opd: Learning to see fine details for multimodal llms via on-policy self-distillation. , 2026.

[37] Haoyang Zheng, Xinyang Liu, Xiangrui Kong, Nan Jiang, Zheyuan Hu, Weijian Luo, Wei Deng, and Guang Lin. Ultra-fast language generation via discrete diffusion divergence instruct. In *The Fourteenth International Conference on Learning Representations*, 2026.

[38] Mingyuan Zhou, Huangjie Zheng, Zhendong Wang, Mingzhang Yin, and Hai Huang. Score identity distillation: exponentially fast distillation of pretrained diffusion models for one-step generation. In *Proceedings of the 41st International Conference on Machine Learning*, ICML’24. JMLR.org, 2024.

[39] Wei Zhou, Xiongwei Zhu, Zelin Xu, Bo Dong, Lixue Gong, Yongyuan Liang, Meng Chu, Leigang Qu, Lingdong Kong, Wei Liu, et al. Danceopd: On-policy generative field distillation. , 2026.

Appendix

# Contents of Appendix

# A Theoretical Analysis

## A.1 Setting and Assumptions

DMD matches distributions after forward noising, and TDM applies this objective to states along the student’s trajectory \[32, 20\]. OPD matches the teacher’s behavior at states generated by the student \[15\]. We fix a text condition and relate these objectives on the same noised states.

### A.1.1 Sampling and Forward Laws

Given a random rollout grid, first select one of its $K$ segments uniformly at random and then draw the base time uniformly within that segment: $$\begin{equation}
\mathcal T=(1=t_K>\dots>t_0=0),\qquad
i\sim\operatorname{Unif}\{1,\dots,K\},\qquad b\mid i\sim\operatorname{Unif}[t_{i-1},t_i).
\end{equation}$$ Interpolate the two endpoint rollout states to obtain the state at the sampled base: $$\begin{equation}
X_b=\frac{(t_i-b)X_{t_{i-1}}+(b-t_{i-1})X_{t_i}}{t_i-t_{i-1}}.
\end{equation}$$ The analysis below conditions on the sampled $(\mathcal T,b)$, with $b<t_i\le1$. Segment lengths vary under a random grid, so this two-stage draw does not make $b$ itself uniform on $(0,1)$; conditioning on $(\mathcal T,b)$ means this marginal law does not affect the conclusions that follow. When $t_i=1$, the uniform draw satisfies $T<1$ almost surely, so every velocity and identity is evaluated below $1$. Values assigned at the sampling endpoints do not affect the Lebesgue expectations. Let $q_b$ be the conditional distribution of $X_b$, and let $p_b$ be the teacher distribution at the same time. All laws are on $\mathbb R^d$, and $D_{\mathrm{KL}}(q\|p)$ denotes relative entropy. For $b<t<1$, apply the same forward noising kernel to both laws: $$\begin{equation}
\begin{aligned}
k_{t|b}(\cdot\mid x)&=\mathcal N(a_{t|b}x,s_{t|b}^2 I),\\
a_{t|b}&=\frac{1-t}{1-b},\qquad
s_{t|b}^2=t^2-a_{t|b}^2b^2.
\end{aligned}
\end{equation}$$ $$\begin{equation}
q_t=k_{t|b}q_b,\qquad p_t=k_{t|b}p_b.
\end{equation}$$ Here $kr=\int k(\cdot\mid x)r(\mathrm{d}x)$, and $q_t$ is the forward-noised law from $q_b$. Next sample the supervision time and apply the exact forward SDE transition from $b$ to $T$: $$\begin{equation}
\begin{aligned}
&T\mid\mathcal T,b\sim\operatorname{Unif}[b,t_i],\qquad
\epsilon\sim\mathcal N(0,I),\\
&Z_T=a_{T|b}X_b+s_{T|b}\epsilon,\qquad
Z_T\mid T,\mathcal T,b\sim q_T.
\end{aligned}
\end{equation}$$ Unless stated otherwise, expectations are conditional on $(\mathcal T,b)$. The weight used throughout is $$\begin{equation}
w_b(t)=(t_i-t)\frac{1-t}{t},\qquad b<t<t_i.
\end{equation}$$

### A.1.2 Assumptions

The statements below use the following assumptions at the fixed grid and base.

1.  **Conditional sampling and common kernel.** Given $(\mathcal T,b)$, $T$ is independent of $X_b$, and $\epsilon$ is independent of $(X_b,T)$. Both distributions evolve through the kernel in equation 15, and the samples follow equation 17.

2.  **Regularity and the base limit.** The laws $q_b,p_b$ have finite second moments and $D_{\mathrm{KL}}(q_b\|p_b)<\infty$. Their Gaussian-smoothed densities satisfy the smoothness and tail conditions of the relative de Bruijn identity below. In particular, differentiation under the integral and integration by parts are valid, with vanishing boundary terms. The function $K(t)=D_{\mathrm{KL}}(q_t\|p_t)$ is continuously differentiable on $(b,t_i)$ and satisfies $K(t)\to D_{\mathrm{KL}}(q_b\|p_b)$ as $t\downarrow b$.

3.  **Teacher consistency.** Let $v_\phi$ denote the teacher network velocity. Assume $v_\phi(z,t)=v_p(z,t)$ for $b<t<t_i$, where $v_p$ is the distribution-induced velocity in equation 28. The student network velocity is the measurable function $v_\theta$. The teacher network velocity $v_\phi$ is the velocity field produced by the teacher together with its guidance configuration, and $p$ is defined to be the distribution induced by this guided field, following the convention used throughout distillation methods built on classifier-free guidance.

4.  **Weighted integrability.** The weighted squared discrepancies defining $O_b$ and $R_b$ in equation 36 and equation 37 are integrable.

## A.2 Preliminary Identities

### A.2.1 Semigroup of the Forward Kernel

For $b<s<t<1$, the Gaussian kernels satisfy $$\begin{equation}
k_{t|s}k_{s|b}=k_{t|b}.
\end{equation}$$ Indeed, composition gives a Gaussian kernel, whose mean coefficient and variance are $$\begin{align}
a_{t|s}a_{s|b}
&=\frac{1-t}{1-s}\frac{1-s}{1-b}=a_{t|b},\\
a_{t|s}^2s_{s|b}^2+s_{t|s}^2
&=a_{t|s}^2\big(s^2-a_{s|b}^2b^2\big)
  +t^2-a_{t|s}^2s^2\\
&=t^2-a_{t|b}^2b^2=s_{t|b}^2.
\end{align}$$ Consequently, $q_t=k_{t|s}q_s$ and $p_t=k_{t|s}p_s$. Both smoothed laws therefore follow the same forward evolution.

### A.2.2 Euler Interpolation and Exact Re-noising

Suppose the rollout endpoints satisfy the Euler update of Eq. 2 that produced them, $z_{\mathrm{end}}=z_{\mathrm{start}}+(\sigma_\ell-\sigma_u)\,v_\theta(z_{\mathrm{start}},\sigma_u)$. Then the interpolated state of Eq. 6 satisfies $$\begin{equation*}
x_{\mathrm{base}}=z_{\mathrm{start}}+(\tau_{\mathrm{base}}-\sigma_u)\,v_\theta(z_{\mathrm{start}},\sigma_u),
\end{equation*}$$ so $x_{\mathrm{base}}$ is exactly the state reached by inserting $\tau_{\mathrm{base}}$ into the grid and taking one Euler step from $\sigma_u$. Moreover, under the sampling independence assumed in Assumption A.1.2, Gaussian re-noising from $x_{\mathrm{base}}$ to any later time carries $x_{\mathrm{base}}$’s own conditional distribution forward exactly, whatever that distribution is, with no approximation.

*Proof of Lemma 1.* Fix the sampled grid and base. By hypothesis, the two rollout endpoints satisfy the Euler update $$\begin{equation}
X_{t_{i-1}}=X_{t_i}+(t_{i-1}-t_i)v_\theta(X_{t_i},t_i).
\end{equation}$$ Substitute equation 22 into equation 14 and collect the coefficients of $X_{t_i}$: $$\begin{align}
X_b
&=\frac{(t_i-b)\big[X_{t_i}+(t_{i-1}-t_i)v_\theta(X_{t_i},t_i)\big]
 +(b-t_{i-1})X_{t_i}}{t_i-t_{i-1}}\\
&=X_{t_i}+\frac{(t_i-b)(t_{i-1}-t_i)}{t_i-t_{i-1}}
 v_\theta(X_{t_i},t_i)\\
&=X_{t_i}+(b-t_i)v_\theta(X_{t_i},t_i).
\end{align}$$ The sum of those coefficients is $[(t_i-b)+(b-t_{i-1})]/(t_i-t_{i-1})=1$, and $(t_{i-1}-t_i)/(t_i-t_{i-1})=-1$ gives the last line, so equation 23 is exactly the state reached by inserting $b$ into the grid and advancing from $t_i$ to $b$ by one Euler step. Inserting $b$ below $t_i$ leaves the already computed states at $t_K,\ldots,t_i$ unchanged. When $b=t_{i-1}$, equation 22 gives the lower endpoint directly, matching equation 23 at that boundary. Under the conditional independence assumed in Assumption A.1.2, re-noising from this base has exactly the law $k_{t|b}q_b$ for $b<t<1$, where $q_b$ is the actual conditional law of the interpolated state. For re-noising, condition on $X_b=x$. Independence of $\epsilon$ makes $Z_t=a_{t|b}x+s_{t|b}\epsilon$ Gaussian with kernel $k_{t|b}(\cdot\mid x)$. Thus, for every Borel set $A$, $$\begin{equation}
\begin{aligned}
\mathbb P(Z_t\in A\mid\mathcal T,b)
&=\int\mathbb P(Z_t\in A\mid X_b=x,\mathcal T,b)\,q_b(\mathrm{d}x)\\
&=\int k_{t|b}(A\mid x)\,q_b(\mathrm{d}x)
=(k_{t|b}q_b)(A).
\end{aligned}
\end{equation}$$ For $b<s<t<1$, the Chapman–Kolmogorov identity equation 19 also gives $$\begin{equation}
k_{t|s}(k_{s|b}q_b)=(k_{t|s}k_{s|b})q_b=k_{t|b}q_b.
\end{equation}$$ so adding noise in two stages and adding it directly give the same marginal law. ◻

#### Relation to the continuous ODE.

The interpolation identity is exact for the piecewise-linear Euler trajectory. For a continuous solution of $\dot x(t)=v_\theta(x(t),t)$, the Euler sub-step is a numerical approximation. Even when both endpoints lie on the same exact ODE solution, linear interpolation reproduces every intermediate state exactly only when that solution segment is affine, equivalently when its velocity is constant along the segment. Indeed, agreement with the endpoint chord at every intermediate time makes the trajectory affine, and the converse follows by interpolation. The Gaussian transition above is exact for the actual base law $q_b$, including any approximation error in that law relative to a continuous ODE marginal.

#### Coefficients of the re-noising step used in the main text.

Sec. 4 moves from $\tau_{\text{base}}$ to $\tau$ along the forward path $z_t=\alpha_t x_0+\sigma_t\epsilon$ with $\alpha_t=1-t$ and $\sigma_t=t$, writing this transition as $z_\tau=\kappa\,x_{\text{base}}+\beta\,\epsilon$ in Eq. 7. This step is the kernel of Eq. 15 evaluated at $t=\tau$ and $b=\tau_{\text{base}}$, so $\kappa=a_{\tau|\tau_{\text{base}}}$ and $\beta=s_{\tau|\tau_{\text{base}}}$, and the derivation below writes the two coefficients out directly in the $\alpha_t,\sigma_t$ notation that Sec. 4 uses. Requiring $z_\tau=\kappa\,x_{\text{base}}+\beta\,\epsilon'$, with $\epsilon'$ independent of the noise already carried by $x_{\text{base}}$, to share the same law as $\alpha_\tau x_0+\sigma_\tau\epsilon$ fixes both coefficients by matching moments. Matching the coefficient of $x_0$ gives $\kappa\,\alpha_{\tau_{\text{base}}}=\alpha_\tau$, hence $$\begin{equation}
\kappa=\frac{\alpha_\tau}{\alpha_{\tau_{\text{base}}}},
\end{equation}$$ and matching the variance contributed by the Gaussian noise gives $(\kappa\,\sigma_{\tau_{\text{base}}})^2+\beta^2=\sigma_\tau^2$, hence $$\begin{equation}
\beta^2=\sigma_\tau^2-(\kappa\,\sigma_{\tau_{\text{base}}})^2.
\end{equation}$$ Under the ordering $\tau\ge\tau_{\text{base}}$ that Eq. 7 assumes, this right-hand side is nonnegative, so the $\max(\cdot,0)$ that Eq. 7 applies before the square root only guards against floating-point round-off at that boundary, not against a genuine sign change.

### A.2.3 Velocity and Score

For $r\in\{q,p\}$, define the velocity induced by the forward law: $$\begin{equation}
v_r(z,t)=-\frac{z}{1-t}-\frac{t}{1-t}\nabla_z\log r_t(z).
\end{equation}$$ Subtracting the two definitions cancels the common drift. Thus, $$\begin{align}
v_q(z,t)-v_p(z,t)
&=-\frac{t}{1-t}\big(\nabla_z\log q_t(z)-\nabla_z\log p_t(z)\big), \\
\|\nabla_z\log q_t(z)-\nabla_z\log p_t(z)\|^2
&=\frac{(1-t)^2}{t^2}\|v_q(z,t)-v_p(z,t)\|^2.
\end{align}$$

### A.2.4 Relative de Bruijn Identity

Let $u>0$ be a Gaussian variance parameter and define $$\begin{equation}
\widehat q_u=q_b*\mathcal N(0,uI),\qquad
\widehat p_u=p_b*\mathcal N(0,uI).
\end{equation}$$ Theorem 1 of \[22\] gives the relative KL dissipation identity under Gaussian smoothing, also called a generalized de Bruijn identity: $$\begin{equation}
\frac{\mathrm{d}}{\mathrm{d}u}D_{\mathrm{KL}}(\widehat q_u\|\widehat p_u)
=-\frac12\mathbb{E}_{Y\sim\widehat q_u}
\|\nabla_y\log\widehat q_u(Y)-\nabla_y\log\widehat p_u(Y)\|^2.
\end{equation}$$ We use this established identity directly. The change of variables for our forward kernel is given in Proposition 2.

### A.2.5 A Uniform Random Integration Endpoint

For any measurable $h\ge0$ and $T\sim\operatorname{Unif}[b,t_i]$, Tonelli’s theorem gives $$\begin{align}
\mathbb{E}_T\!\left[\int_b^T h(t)\,\mathrm{d}t\right]
&=\frac1{t_i-b}\int_b^{t_i}\int_b^\tau h(t)\,\mathrm{d}t\,\mathrm{d}\tau\\
&=\frac1{t_i-b}\int_b^{t_i}\int_t^{t_i}h(t)\,\mathrm{d}\tau\,\mathrm{d}t\\
&=\frac1{t_i-b}\int_b^{t_i}(t_i-t)h(t)\,\mathrm{d}t\\
&=\mathbb{E}_T\big[(t_i-T)h(T)\big].
\end{align}$$ The factor $1/(t_i-b)$ is already included in the uniform expectation in the last line.

## A.3 Main Results and Proofs

For an Euler rollout, Lemma 1 identifies $q_b$ as the law of an interpolated Euler state and justifies its exact Gaussian smoothing. The KL results below apply to this actual base law under the stated assumptions. Define $$\begin{equation}
K(t)=D_{\mathrm{KL}}(q_t\|p_t),\qquad
m(t)=\mathbb{E}_{Z\sim q_t}\|v_q(Z,t)-v_p(Z,t)\|^2.
\end{equation}$$ The three quantities used in the main theorem are $$\begin{align}
D_b&=\mathbb{E}_T\,D_{\mathrm{KL}}(q_T\|p_T),\\
O_b&=\mathbb{E}\big[w_b(T)\|v_\theta(Z_T,T)-v_\phi(Z_T,T)\|^2\big],\\
R_b&=\mathbb{E}\big[w_b(T)\|v_\theta(Z_T,T)-v_q(Z_T,T)\|^2\big].
\end{align}$$

Under Assumptions A.1.2 and A.1.2, for $b<t<t_i$, $$\begin{equation}
K'(t)=-\frac{1-t}{t}m(t).
\end{equation}$$

*Proof.* For this proof, write $a(t)=a_{t|b}$. The rescaled state and its Gaussian noise variance are $$\begin{equation}
\begin{aligned}
Y_t&=\frac{Z_t}{a(t)}=X_b+\sqrt{\lambda_b(t)}\,\epsilon,\\
\lambda_b(t)&=\frac{s_{t|b}^2}{a(t)^2}
=\frac{(1-b)^2t^2}{(1-t)^2}-b^2.
\end{aligned}
\end{equation}$$ The kernel in equation 15 is equivalent to Gaussian smoothing with variance $\lambda_b(t)$ followed by multiplication by $a(t)$. The resulting densities are $$\begin{equation}
q_t(z)=a(t)^{-d}\widehat q_{\lambda_b(t)}(z/a(t)),\qquad
p_t(z)=a(t)^{-d}\widehat p_{\lambda_b(t)}(z/a(t)).
\end{equation}$$ Using the substitution $y=z/a(t)$ and $\mathrm{d}z=a(t)^d\mathrm{d}y$, the common scaling cancels in KL: $$\begin{align}
K(t)
&=\int a(t)^{-d}\widehat q_{\lambda_b(t)}(z/a(t))
\log\frac{\widehat q_{\lambda_b(t)}(z/a(t))}{\widehat p_{\lambda_b(t)}(z/a(t))}\,\mathrm{d}z\\
&=\int\widehat q_{\lambda_b(t)}(y)
\log\frac{\widehat q_{\lambda_b(t)}(y)}{\widehat p_{\lambda_b(t)}(y)}\,\mathrm{d}y\\
&=D_{\mathrm{KL}}(\widehat q_{\lambda_b(t)}\|\widehat p_{\lambda_b(t)}).
\end{align}$$ The spatial chain rule applied to equation 40 gives, for $r\in\{q,p\}$, $$\begin{equation}
\nabla_z\log r_t(z)=a(t)^{-1}
\nabla_y\log\widehat r_{\lambda_b(t)}(z/a(t)).
\end{equation}$$ Since $Z=a(t)Y$ has law $q_t$ when $Y\sim\widehat q_{\lambda_b(t)}$, this implies $$\begin{equation}
\begin{aligned}
&\mathbb{E}_{Y\sim\widehat q_{\lambda_b(t)}}
\|\nabla\log\widehat q_{\lambda_b(t)}(Y)-\nabla\log\widehat p_{\lambda_b(t)}(Y)\|^2\\
&\qquad=a(t)^2\mathbb{E}_{Z\sim q_t}
\|\nabla\log q_t(Z)-\nabla\log p_t(Z)\|^2.
\end{aligned}
\end{equation}$$ Differentiating the variance parameter in equation 39 gives $$\begin{align}
\lambda'_b(t)
&=(1-b)^2\left(\frac{2t}{(1-t)^2}+\frac{2t^2}{(1-t)^3}\right)\\
&=\frac{2(1-b)^2t}{(1-t)^3}.
\end{align}$$ Apply the time chain rule to equation 41, substitute Lyu’s identity equation 32, and then use equation 43: $$\begin{align}
K'(t)
&=\lambda'_b(t)\left.\frac{\mathrm{d}}{\mathrm{d}u}D_{\mathrm{KL}}(\widehat q_u\|\widehat p_u)\right|_{u=\lambda_b(t)}\\
&=-\frac{\lambda'_b(t)}2\mathbb{E}_{Y\sim\widehat q_{\lambda_b(t)}}
\|\nabla\log\widehat q_{\lambda_b(t)}(Y)-\nabla\log\widehat p_{\lambda_b(t)}(Y)\|^2\\
&=-\frac{\lambda'_b(t)a(t)^2}2\mathbb{E}_{Z\sim q_t}
\|\nabla\log q_t(Z)-\nabla\log p_t(Z)\|^2.
\end{align}$$ The coefficient reduces to $$\begin{equation}
\frac{\lambda'_b(t)a(t)^2}2
=\frac{(1-b)^2t}{(1-t)^3}\frac{(1-t)^2}{(1-b)^2}
=\frac{t}{1-t}.
\end{equation}$$ Finally substitute the velocity–score relation equation 30: $$\begin{align}
K'(t)
&=-\frac{t}{1-t}\mathbb{E}_{Z\sim q_t}
\|\nabla\log q_t(Z)-\nabla\log p_t(Z)\|^2\\
&=-\frac{t}{1-t}\frac{(1-t)^2}{t^2}m(t)\\
&=-\frac{1-t}{t}m(t).
\end{align}$$ ◻

Under Assumptions A.1.2 through A.1.2, at the fixed sampled $(\mathcal T,b)$ with $t_i\le1$, the exact decomposition is $$\begin{equation}
\boxed{
D_{\mathrm{KL}}(q_b\|p_b)
=D_b+\mathbb{E}\big[w_b(T)\|v_q(Z_T,T)-v_p(Z_T,T)\|^2\big]
}.
\end{equation}$$ For every $\eta>0$, it yields $$\begin{equation}
\boxed{D_{\mathrm{KL}}(q_b\|p_b)\le D_b+(1+\eta)O_b+(1+\eta^{-1})R_b}.
\end{equation}$$ In particular, setting $\eta=1$ gives $$\begin{equation}
\boxed{D_{\mathrm{KL}}(q_b\|p_b)\le D_b+2O_b+2R_b}.
\end{equation}$$ If $R_b=0$, the decomposition becomes $$\begin{equation}
\boxed{D_{\mathrm{KL}}(q_b\|p_b)=D_b+O_b}.
\end{equation}$$

*Proof.* Fix $b<s<\tau<t_i$. Integrating Proposition 2 on $[s,\tau]$ gives $$\begin{equation}
K(s)-K(\tau)=\int_s^\tau\frac{1-t}{t}m(t)\,\mathrm{d}t.
\end{equation}$$ The integrand is nonnegative. Let $s\downarrow b$. Assumption A.1.2 gives the limit of $K(s)$, and monotone convergence gives the limit of the integral: $$\begin{equation}
D_{\mathrm{KL}}(q_b\|p_b)=K(\tau)+\int_b^\tau\frac{1-t}{t}m(t)\,\mathrm{d}t.
\end{equation}$$ Both terms on the right are nonnegative, and their sum is finite. Now average over $\tau=T\sim\operatorname{Unif}[b,t_i]$ and apply equation 33 with $h(t)=(1-t)m(t)/t$: $$\begin{align}
D_{\mathrm{KL}}(q_b\|p_b)
&=\mathbb{E}_T K(T)+\mathbb{E}_T\!\left[\int_b^T\frac{1-t}{t}m(t)\,\mathrm{d}t\right]\\
&=D_b+\mathbb{E}_T\!\left[(t_i-T)\frac{1-T}{T}m(T)\right]\\
&=D_b+\mathbb{E}_T\!\left[w_b(T)\mathbb{E}_{Z_T\mid T}
\|v_q(Z_T,T)-v_p(Z_T,T)\|^2\right]\\
&=D_b+\mathbb{E}\big[w_b(T)\|v_q(Z_T,T)-v_p(Z_T,T)\|^2\big].
\end{align}$$ The first equality averages equation 53. The second uses the uniform-endpoint identity and the definition of $D_b$. The third substitutes the definitions of $w_b$ and $m$, with the conditional law from equation 17. The last equality is the law of total expectation. This proves equation 48.

For the bound, omit the shared arguments $(Z_T,T)$. By Assumption A.1.2, $v_p=v_\phi$. Write $A=v_\theta-v_\phi$ and $B=v_q-v_\theta$. For $\eta>0$, use $2\langle A,B\rangle\le\eta\|A\|^2+\eta^{-1}\|B\|^2$ to obtain $$\begin{align}
\|v_q-v_p\|^2
&=\|v_q-v_\phi\|^2=\|A+B\|^2\\
&=\|A\|^2+2\langle A,B\rangle+\|B\|^2\\
&\le(1+\eta)\|A\|^2+(1+\eta^{-1})\|B\|^2\\
&=(1+\eta)\|v_\theta-v_\phi\|^2
 +(1+\eta^{-1})\|v_\theta-v_q\|^2.
\end{align}$$ Multiply by $w_b(T)\ge0$, take expectations, and substitute equation 48: $$\begin{align}
D_{\mathrm{KL}}(q_b\|p_b)-D_b
&=\mathbb{E}\big[w_b(T)\|v_q-v_p\|^2\big]\\
&\le(1+\eta)\mathbb{E}\big[w_b(T)\|v_\theta-v_\phi\|^2\big]\\
&\quad +(1+\eta^{-1})\mathbb{E}\big[w_b(T)\|v_\theta-v_q\|^2\big]\\
&=(1+\eta)O_b+(1+\eta^{-1})R_b.
\end{align}$$ This proves equation 49; setting $\eta=1$ gives equation 50. If $R_b=0$, its nonnegative integrand is zero almost surely: $$\begin{equation}
w_b(T)\|v_\theta-v_q\|^2=0\qquad\text{a.s.}
\end{equation}$$ Where $w_b(T)>0$, this implies $v_\theta=v_q$. Where the weight is zero, the weighted discrepancies below vanish. Using teacher consistency again gives $$\begin{equation}
\begin{aligned}
\mathbb{E}\big[w_b(T)\|v_q-v_p\|^2\big]
&=\mathbb{E}\big[w_b(T)\|v_\theta-v_p\|^2\big]\\
&=\mathbb{E}\big[w_b(T)\|v_\theta-v_\phi\|^2\big]=O_b.
\end{aligned}
\end{equation}$$ Substituting this equality into equation 48 proves equation 51. ◻

## A.4 Training Objectives and Low-Noise Truncation

Conditional on the sampled grid and base, the TDM distribution-matching objective corresponds directly to $D_b$. OPD velocity regression on the same $Z_T$, with the weight in equation 18 and the teacher in Assumption A.1.2, corresponds directly to $O_b$. The self-consistency residual $R_b$ measures the discrepancy between the student network velocity and the velocity induced by its own forward-noised distribution. Both objectives share the student parameters, so $D_b$, $O_b$, and $R_b$ can change together during training. Theorem 3 relates these quantities to the base KL, and identifies their exact sum when $R_b=0$.

#### Why low-noise velocity MSE.

For a fixed interval endpoint $t_i$, the weight satisfies $$\begin{align}
w_b(t)&=\frac{t_i}{t}-t_i-1+t,\\
w_b'(t)&=1-\frac{t_i}{t^2}<0,\qquad b<t<t_i\le1,\\
w_b(t_i)&=0,\qquad
w_b(t)\sim\frac{t_i}{t}\quad (b=0,\ t\downarrow0).
\end{align}$$ The strict inequality follows from $t^2<t_i^2\le t_i$. Thus the weight decreases toward the noisier end of each interval, while the factor $(1-t)/t$ also emphasizes small absolute noise levels. In equation 48, $D_b$ is the KL at a random smoothing level, and the remaining dissipation is the weighted discrepancy between $v_q$ and $v_p$. Under teacher consistency, equation 49 bounds this remainder by $(1+\eta)O_b+(1+\eta^{-1})R_b$; when $R_b=0$, it equals $O_b$. Weighted velocity MSE therefore supplies an explicit objective for this remainder under self-consistency, with larger weights at lower noise levels. This motivates low-noise velocity supervision. We set the threshold to $0.5$. Keeping only times below that threshold approximates the full $O_b$ by its first term in $$\begin{equation}
\begin{aligned}
O_b
&=\mathbb{E}\big[w_b(T)\|v_\theta-v_\phi\|^2\mathbf 1_{\{T\le0.5\}}\big]\\
&\quad+\mathbb{E}\big[w_b(T)\|v_\theta-v_\phi\|^2\mathbf 1_{\{T>0.5\}}\big].
\end{aligned}
\end{equation}$$ where all velocities are evaluated at $(Z_T,T)$.

#### Numerical truncation.

If numerical truncation removes the interval $(b,\delta)$ for some $b<\delta<t_i$, then equation 53 gives $$\begin{equation}
D_{\mathrm{KL}}(q_b\|p_b)=D_{\mathrm{KL}}(q_\delta\|p_\delta)
+\int_b^\delta\frac{1-t}{t}m(t)\,\mathrm{d}t.
\end{equation}$$ The integral is the low-noise dissipation residual omitted by truncation. A decomposition based on the retained noise interval must include this residual and use the sampling normalization for that interval.

## A.5 Relation between the theorem and the implemented objective

Theorem 3 is stated in terms of the velocity fields $v_q$ and $v_p$ that the two forward-smoothed laws induce, while the training objectives use the network velocities $v_\theta$ and $v_\phi$. Replacing $v_q-v_p$ with $v_\theta-v_\phi$ requires two conditions. Teacher consistency (Assumption A.1.2) identifies $v_\phi$ with $v_p$, and student self-consistency identifies $v_\theta$ with $v_q$. Without the second condition the bound in equation 49 keeps the residual $R_b$. The specialist targets are classifier-free guided, so applying teacher consistency to them assumes that the guided network field corresponds to the induced field of the forward-smoothed teacher law.

The implemented objective in Sec. 4.3 also departs from the weighted discrepancy in two ways. Eq. 10 averages the squared velocity difference elementwise, so it omits the continuous weight $w_b$ and the discrete weight $\omega_i$. Eq. 11 then applies the threshold of equation 62 to the mean sampled time $\bar\tau$ of the mini-batch, so the regression is active on low-noise batches. The threshold $0.5$ and the loss weight $w_{\mathrm v}$ are therefore empirical design choices. For fixed $b>0$, $w_b$ is bounded on $b<t<t_i$ and increases as $t$ decreases toward $b$, and it diverges as $t\to0$ only in the limit $b\to0$. Theorem 3 accordingly serves as the motivation for low-noise velocity regression, and Sec. 5.4 reports the measured effect of the implemented objective.

# B Training algorithm

# C Implementation details

#### Evaluation protocol.

For every evaluated model, we generate four images for each GenEval record, OCR prompt, and PickScore prompt. See Sec. 5.1 for the sampling steps, guidance scale, and resolution used to generate them. GenEval’s 2,212 records cover 553 unique strings. The resulting image counts are 8,848 for GenEval, 4,072 for OCR, and 8,192 for PickScore. DeQA and the five additional measures that Tab. 10 reports are evaluated on the same fixed 250-image subset from each of GenEval, OCR, and PickScore, for 750 images total. GenEval uses the official detector-based scorer; OCR uses normalized target-string matching with PaddleOCR; and PickScore is reported both in its raw scale and, when forming Average, after division by 26. CLIPScore is reported after division by 30. Average is $(\text{GenEval} + \text{OCR} + \text{DeQA}/5 + \text{PickScore}/26)/4$.

#### Function evaluations.

Because SD3.5-Medium uses classifier-free guidance, each of its forty sampling steps issues two forward passes, so the reported 80 NFEs correspond to forty sampling steps. FLUX.1-dev runs with classifier-free guidance disabled, so its forty sampling steps correspond to 40 NFEs.

#### Training sources.

The three training sources follow the prompt sets and the train/evaluation split that the reward-optimization and on-policy distillation works this paper builds on use for the same three objectives \[17, 15\], and the frozen specialists are the adapters those works release. Evaluation therefore reads the same held-out prompts those works report on.

#### Sample sizes.

The prompt-word recurrence measurement on benchmark prompts uses the 2,048 prompts of the PickScore benchmark, with three generations per prompt from three random seeds. We partition these prompts into four groups by what a scene that faithfully renders the prompt would be expected to contain. The first group has 1,633 prompts with no text expected (4,899 images per model). The second has 128 prompts that name an object which itself bears text (384 images). The third has 193 prompts that depict a scene where text is typical (579 images). The fourth has 94 prompts that specify particular text content (282 images). Tab. 6 reports the first group, and Tab. 7 reports all four, both with PickScore after division by 26. The group used in Fig. 4 and in Figs. 5, 7 and 8 is a further cut of the first group. This cut also excludes prompts that name an existing entity or that describe an object able to carry text, and it leaves 789 prompts and 2,367 images per model. Both panels of Fig. 4 draw on this cut, and the right panel compares it with the fourth group, the 94 prompts that specify particular text content. Tab. 8 uses two further prompt sets written for this measurement: a slogan set of 100 prompts phrased like a slogan or title, and a descriptive set of 100 prompts with nothing to write on. It draws four seeds per prompt from each set across the six four-step models it evaluates, which gives $N=400$ in both columns.

#### Initialization definitions.

Let $W_0$ denote the base weights, $D_{\mathrm{GE}}$, $D_{\mathrm{OCR}}$, and $D_{\mathrm{Pick}}$ the three specialist increments. The merge initialization is $$W_{\mathrm{merge}}=W_0+\tfrac13\bigl(D_{\mathrm{GE}}+D_{\mathrm{OCR}}+D_{\mathrm{Pick}}\bigr).$$ The no-OCR variant retains coefficient $1/2$ on each of the other two increments, $W_0+\tfrac12(D_{\mathrm{GE}}+D_{\mathrm{Pick}})$, without renormalization. The +DeQA variant is the four-source mean, $W_0+\tfrac14(D_{\mathrm{GE}}+D_{\mathrm{OCR}}+D_{\mathrm{Pick}}+D_{\mathrm{DeQA}})$. For the SFT variants, $D_{\mathrm{SFT}}$ is the step-2350 SFT increment: additive initialization is $W_0+D_{\mathrm{SFT}}+\tfrac13(D_{\mathrm{GE}}+D_{\mathrm{OCR}}+D_{\mathrm{Pick}})$, whereas the four-model mean is $W_0+\tfrac14(D_{\mathrm{SFT}}+D_{\mathrm{GE}}+D_{\mathrm{OCR}}+D_{\mathrm{Pick}})$.

# D Additional related work

#### Text rendered without being asked for.

Work that touches this behavior approaches it from several directions. On the representation side, \[23\] show that CLIP’s image encoder holds spelling and scene content in one space. They also show that text-to-image methods guided by CLIP spell out the single word they are conditioned on, where generation is an iterative optimization through CLIP. SpectralCLIP \[31\] names these written words textual artifacts and suppresses them by masking the frequency band of the CLIP embedding they occupy. Censored sampling \[34\] treats the behavior as something to remove at sampling time. Stable Diffusion, asked for a photo of a human, sometimes produces prominent embedded text or shows text in place of any human figure, and about 23.7% of the samples drawn from that one hand-written prompt are judged malign. TangPoetryBench \[11\] scores text under prompts that instruct the model to include no text. It gives text integrity a dimension of its own that separates leakage of the prompt’s own text from garbled characters, and it counts 119 of 1,280 images as carrying a text issue. On the reinforcement learning side, DDPO \[3\] reports a policy trained against a vision-language reward printing the string `sixx ttutttas` over an image of eight turtles, as one qualitative case from a single-reward run. RLRF \[24\] lists a text-in-image hack in which the policy emits the prompt string as an SVG text primitive instead of drawing the described scene. \[10\] organize the failure modes of text-to-image reinforcement learning around artifact-prone generation and train an artifact reward model as a regularizer for the reward models in use. Rendered text is not among the modes that catalogue lists. Flow-OPD \[7\] attributes degraded aesthetics under aggressive optimization of text rendering to reward hacking, citing Flow-GRPO \[17\], and the evidence it reports is a drop in GenEval. We report this behavior as a count taken under one protocol on benchmark prompts that neither ask for rendered text nor forbid it, on the same backbone before and after several rewards are integrated into it.

# E Introduction to unintended text rendering

## E.1 Prompt-word recurrence

#### Prompt-word recurrence on prompts with no text called for.

Tab. 6 reports what eight models write into the image on prompts that ask for no rendered text. Seven of them are sampled at forty steps and `StepX-OPD` at its four-step working point. The prompts are the 2,048 that ship with the PickScore benchmark, stratified by a rule that reads the prompt text alone. The stratum reported here is the one where no text is expected, whose described scenes hold no surface able to carry text. We read every generation with the same OCR service that supplies the training reward. A generation counts as prompt-word recurrence when its detected text contains an adjacent pair of content words from the prompt, or any six-character contiguous substring of the prompt. The untrained SD3.5-Medium base renders text in 166 generations and reproduces a prompt word in 21 of them. SD3.5-Medium DiffusionOPD renders text in 699 and reproduces a prompt word in 218. Fig. 4 draws from a further cut of this stratum that also excludes prompts that name an existing entity or that describe an object able to carry text. Tab. 7 gives the same two counts on all four strata, and Fig. 6 resolves the measurement to individual prompts.

| Model | Text rendered | Prompt-word recurrence | PickScore $\uparrow$ |
|:---|---:|---:|---:|
| SD3.5-Medium base | 166 | 21 | 0.838 |
| SD3.5-Medium SFT (GenEval) | 283 | 40 | 0.838 |
| SD3.5-Medium DiffusionOPD | 699 | 218 | 0.912 |
| SD3.5-Medium Flow-OPD | 238 | 66 | 0.872 |
| FLUX.1-dev base | 177 | 8 | 0.844 |
| FLUX.1-dev DiffusionOPD | 266 | 44 | 0.907 |
| FLUX.1-dev Flow-OPD | 276 | 54 | 0.904 |
| `StepX-OPD` (four-step) | 304 | 94 | 0.885 |

#### Prompt-word recurrence measurements.

Tab. 7 extends Tab. 6 to all four prompt groups, so the counts on the group that calls for no rendered text can be read against the group whose prompts state what text should appear. Fig. 5 reports seven models evaluated under one protocol at forty sampling steps. For each model it gives the count of generated images whose detected text reproduces a word drawn from the prompt, on the benchmark prompt group that Fig. 4 draws from. Tab. 8 reports the same measurement as a fraction for six four-step models. It uses a slogan set and a descriptive set with nothing to write on, both written for this measurement, and it also lists the OCR and GenEval scores. Fig. 6 resolves the measurement to individual prompts for the three forty-step models of Fig. 4. Each point places one prompt’s recurrence rate over three seeds against that prompt’s PickScore over the same three seeds, and PickScore is the quality measure these prompts carry.

|  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|  |  |  |  |  |  |  |  |  |  |  |  |  |
| expected |  |  |  |  |  |  |  |  |  |  |  |  |
| object named |  |  |  |  |  |  |  |  |  |  |  |  |
| text |  |  |  |  |  |  |  |  |  |  |  |  |
| content |  |  |  |  |  |  |  |  |  |  |  |  |
| 2-4 (lr)5-7 (lr)8-10 (lr)11-13 Model |  |  |  |  |  |  |  |  |  |  |  |  |
| rendered |  |  |  |  |  |  |  |  |  |  |  |  |
| recurrence |  |  |  |  |  |  |  |  |  |  |  |  |
| Score $\uparrow$ |  |  |  |  |  |  |  |  |  |  |  |  |
| rendered |  |  |  |  |  |  |  |  |  |  |  |  |
| recurrence |  |  |  |  |  |  |  |  |  |  |  |  |
| Score $\uparrow$ |  |  |  |  |  |  |  |  |  |  |  |  |
| rendered |  |  |  |  |  |  |  |  |  |  |  |  |
| recurrence |  |  |  |  |  |  |  |  |  |  |  |  |
| Score $\uparrow$ |  |  |  |  |  |  |  |  |  |  |  |  |
| rendered |  |  |  |  |  |  |  |  |  |  |  |  |
| recurrence |  |  |  |  |  |  |  |  |  |  |  |  |
| Score $\uparrow$ |  |  |  |  |  |  |  |  |  |  |  |  |
| SD3.5-Medium base | 166 | 21 | 0.838 | 149 | 54 | 0.821 | 74 | 2 | 0.842 | 234 | 126 | 0.860 |
| SD3.5-Medium SFT (GenEval) | 283 | 40 | 0.838 | 162 | 78 | 0.820 | 103 | 12 | 0.840 | 247 | 137 | 0.872 |
| SD3.5-Medium DiffusionOPD | 699 | 218 | 0.912 | 273 | 178 | 0.889 | 198 | 44 | 0.909 | 247 | 159 | 0.928 |
| SD3.5-Medium Flow-OPD | 238 | 66 | 0.872 | 159 | 77 | 0.850 | 80 | 11 | 0.870 | 255 | 155 | 0.895 |
| FLUX.1-dev base | 177 | 8 | 0.844 | 66 | 12 | 0.823 | 84 | 3 | 0.848 | 225 | 115 | 0.871 |
| FLUX.1-dev DiffusionOPD | 266 | 44 | 0.907 | 144 | 63 | 0.891 | 141 | 25 | 0.906 | 242 | 133 | 0.927 |
| FLUX.1-dev Flow-OPD | 276 | 54 | 0.904 | 151 | 60 | 0.887 | 156 | 17 | 0.902 | 242 | 132 | 0.928 |
| `StepX-OPD` (four-step) | 304 | 94 | 0.885 | 200 | 73 | 0.858 | 74 | 17 | 0.880 | 253 | 141 | 0.895 |

![](images/b9ac4547e119ff90f3b19d71d045e869ab27e8abaa47e92f5646b14a35df5c00.webp)

Figure 5: Count of generated images whose detected text reproduces a word drawn from the prompt, for seven models on the prompt group that calls for no rendered text. Colour marks the kind of post-training each model received.

|  | Prompt-word recurrence |  |  |  |
|:---|---:|---:|---:|---:|
| 2-3 Model | Slogan register |  |  |  |
| nothing to write on | OCR $\uparrow$ | GenEval $\uparrow$ |  |  |
| Base + TDM | 0.168 | 0.000 | 0.335 | 0.653 |
| DiffusionOPD + TDM | 0.782 | 0.000 | 0.833 | 0.838 |
| Flow-OPD + TDM | 0.675 | 0.000 | 0.751 | 0.875 |
| SFT + TDM | 0.610 | 0.000 | 0.725 | 0.932 |
| `StepX-OPD`, w/o precise teacher | 0.820 | 0.000 | 0.899 | 0.944 |
| `StepX-OPD`, w/ precise teacher | 0.610 | 0.000 | 0.895 | 0.945 |

![](images/5965b1efd4289740eae5bddf1cc30272544961468352a397db7916ec536f080a.webp)

Figure 6: Prompt-word recurrence against PickScore, resolved to individual prompts. Each point is one prompt on one model: the vertical coordinate is the fraction of that prompt’s three seeds whose detected on-image text reproduces a word from the prompt, and the horizontal coordinate is that prompt’s PickScore averaged over the same three seeds. Panels and colours are the three SD3.5-Medium models of Fig. 4, on the prompt group that figure draws from. Points carry a small vertical jitter so that points sharing a vertical value are visible as separate marks.

#### Qualitative examples on the no-text-called-for subset.

Figs. 7 and 8 extend the left panel of Fig. 4 in two directions. The rows grow from three models to seven by adding the four single-reward experts between the untrained base and the two published multi-capability models, which shows which reward the rendered text follows. The columns are fourteen prompts of this subset on which DiffusionOPD renders a word from the prompt, and each prompt is printed in full below its block.

![](images/2a194c02983c88141408be7b2bc0778c5298a71cdc265519372d25e728270330.webp)

Figure 7: Text seven SD3.5-Medium models render into the image, on seven of the prompts of the Fig. 4 subset for which DiffusionOPD produces an image whose text reproduces a word from the prompt. Columns are prompts (1)–(7), printed in full below the block; rows are the untrained base, four single-reward experts, and two published multi-capability models. Fig. 8 continues with prompts (8)–(14).

![](images/532bb9e0d62a355e4d4bae986e80e55345be802d85c8060db0b48e030b0f518a.webp)

Figure 8: Text seven SD3.5-Medium models render into the image, continuing Fig. 7 with prompts (8)–(14) of the same fourteen. Columns are those prompts, printed in full below the block; rows are the untrained base, four single-reward experts, and two published multi-capability models.

## E.2 Precise teacher targets and prompt-word recurrence

At the four-step working point, each sampling step spans a much larger state interval than a step of a full-step sampler. A single instantaneous teacher velocity then describes only one point of the local transition. The precise teacher target replaces that single evaluation with an average of guided velocities recomputed along a short rollout launched from the supervision state, so one target covers the whole transition. This component is optional, and Tab. 1 reports `StepX-OPD` without it. This subsection first gives its construction and then reports its effect on the text these models write into images.

The construction starts from each supervision point $z_\tau$ and rolls out the active target velocity field $v^{\mathrm{tgt}}$. Set $x^{(0)}=z_\tau$ and define $$\begin{equation}
t_k = \frac{K-k}{K}\,\tau, \qquad k=0,\dots,K,
\end{equation}$$ so that $t_K=0$. At each $k=0,\dots,K-1$, evaluate the conditional and unconditional velocities at the same current state: $$\begin{equation}
v_c^{\mathrm{tgt},(k)} = v^{\mathrm{tgt}}\big(x^{(k)},t_k,c\big), \qquad v_u^{\mathrm{tgt},(k)} = v^{\mathrm{tgt}}\big(x^{(k)},t_k,\varnothing\big),
\end{equation}$$ Combine the two velocities with classifier-free guidance, $$\begin{equation}
v_{\mathrm{cfg}}^{\mathrm{tgt},(k)} = v_u^{\mathrm{tgt},(k)} + w\,\big(v_c^{\mathrm{tgt},(k)} - v_u^{\mathrm{tgt},(k)}\big),
\end{equation}$$ and use the explicit equal-interval Euler update $$\begin{equation}
 x^{(k+1)} = x^{(k)} + (t_{k+1}-t_k) v_{\mathrm{cfg}}^{\mathrm{tgt},(k)},
\end{equation}$$ recomputing both velocities at each new state. After $K$ steps, define $\hat{x}_0=x^{(K)}$ and average the guided velocities: $$\begin{equation}
\bar v^{\mathrm{tgt}} = \frac{1}{K}\sum_{k=0}^{K-1} v_{\mathrm{cfg}}^{\mathrm{tgt},(k)},
\end{equation}$$ which requires $2K$ target-model forward evaluations in total.

Because the guided velocity is recomputed before every advance, the rollout follows the current guided direction at each step, and its average satisfies $$\begin{equation}
z_\tau - \tau\, \bar v^{\mathrm{tgt}} = \hat{x}_0,
\end{equation}$$ where $\hat{x}_0$ is the state reached at $t=0$. Thus $\bar v^{\mathrm{tgt}}$ is a secant velocity, the average slope from $z_\tau$ to the guided trajectory’s endpoint, rather than an instantaneous velocity at one point. Turning the precise teacher on makes both terms of Eq. 12 take $\bar v^{\mathrm{tgt}}$ in place of the instantaneous target $\tilde v^{\mathrm{tgt}}$, which costs $2K-2$ target-model forwards beyond the two that the instantaneous target uses.

#### Measured overhead.

The precise teacher adds 4.33 seconds per step inside its 500-step window, 4.8% of ordinary training time.

#### Effect on prompt-word recurrence.

Tab. 9 reports the same two counts as Tab. 6 and Tab. 7, on the same two prompt groups, for three four-step distillation configurations each evaluated with precise teacher supervision off and on. Recurrence falls in all six comparisons, from 94 to 84 and from 20 to 19 on the configuration `StepX-OPD` uses.

|  |  |  | No text expected | No text called for |  |  |
|:---|:---|:--:|---:|---:|---:|---:|
| 4-5 (lr)6-7 Initialization | Teachers |  |  |  |  |  |
| teacher |  |  |  |  |  |  |
| rendered |  |  |  |  |  |  |
| recurrence |  |  |  |  |  |  |
| rendered |  |  |  |  |  |  |
| recurrence |  |  |  |  |  |  |
|  |  |  |  |  |  |  |
| merge | DiffusionOPD | Off | 304 | 94 | 96 | 20 |
|  |  | On | 298 | **84** | 92 | **19** |
|  |  |  |  |  |  |  |
| merge | DiffusionOPD | Off | 284 | 101 | 93 | 24 |
|  |  | On | 292 | **87** | 86 | **21** |
|  |  |  |  |  |  |  |
| merge | Flow-OPD | Off | 190 | 71 | 60 | 17 |
|  |  | On | 236 | **70** | 71 | **15** |

# F Additional experiments

The evaluations in this section follow the protocol in App. C.

#### Additional quality measures.

Tab. 10 reports, for the models of both base architectures, aligned quality and preference measures that lie outside the Average score.

| Base Model | Model | NFEs | CLIPScore $\uparrow$ | HPSv2.1 $\uparrow$ | Aesthetic $\uparrow$ | ImageReward $\uparrow$ | UnifiedReward $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| SD3.5-Medium | Base | 80 | 1.000 | 0.289 | 5.552 | 1.081 | 3.701 |
|  | GenEval Teacher | 80 | 1.020 | 0.277 | 5.541 | 1.222 | 3.783 |
|  | OCR Teacher | 80 | 0.994 | 0.274 | 5.390 | 1.015 | 3.579 |
|  | PickScore Teacher | 80 | 1.004 | 0.325 | 5.954 | 1.396 | 3.964 |
|  | DeQA Teacher | 80 | 1.011 | 0.301 | 5.622 | 1.293 | 3.903 |
|  | DiffusionOPD | 80 | 1.033 | 0.304 | 5.676 | 1.288 | 3.874 |
|  | Flow-OPD | 80 | 1.021 | 0.313 | 5.788 | 1.389 | 3.992 |
| 2-8 | Base + TDM | 4 | 0.983 | 0.285 | 5.567 | 0.987 | 3.524 |
|  | Flow-OPD + TDM | 4 | 1.012 | 0.304 | 5.811 | 1.344 | 3.880 |
|  | DiffusionOPD + TDM | 4 | 1.026 | 0.307 | 5.893 | 1.263 | 3.849 |
|  | `StepX-OPD` | 4 | 1.024 | 0.307 | 5.772 | 1.301 | 3.894 |
| FLUX.1-dev | Base | 40 | 0.969 | 0.299 | 5.784 | 1.086 | 3.769 |
|  | GenEval Specialist | 40 | 0.997 | 0.303 | 5.795 | 1.292 | 3.902 |
|  | OCR Specialist | 40 | 0.982 | 0.298 | 5.713 | 1.138 | 3.798 |
|  | PickScore Specialist | 40 | 1.000 | 0.325 | 6.101 | 1.412 | 3.942 |
|  | Joint Flow-OPD | 40 | 1.017 | 0.310 | 5.790 | 1.355 | 3.987 |
|  | Joint DiffusionOPD | 40 | 1.013 | 0.310 | 5.804 | 1.332 | 3.981 |
| 2-8 | Base + TDM | 4 | 0.986 | 0.297 | 5.679 | 1.107 | 3.515 |
|  | Flow-OPD + TDM | 4 | 1.017 | 0.308 | 5.642 | 1.327 | 3.800 |
|  | DiffusionOPD + TDM | 4 | 1.020 | 0.307 | 5.662 | 1.329 | 3.771 |
|  | `StepX-OPD` | 4 | 1.021 | 0.309 | 5.794 | 1.344 | 3.923 |

#### Initialization recipe and teacher family.

Tab. 11 reports four four-step full-benchmark evaluations that cross two initialization recipes with two multi-teacher on-policy distillation teacher families. The averaged-specialist merge pools several published single-reward LoRA adapters with uniform weight over the attention projections. The SFT-augmented merge adds a supervised fine-tuning increment to a similarly pooled combination that also covers the feed-forward and embedding modules. With Flow-OPD teachers, the averaged-specialist merge and the SFT-augmented merge reach an Average of 0.8610 and 0.8772. With DiffusionOPD teachers, they reach 0.8779 and 0.8901.

| Initialization | Teachers | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|
| Averaged-specialist merge | Flow-OPD | 0.885 | 0.874 | 4.073 | 22.61 | 0.8610 |
|  | DiffusionOPD | 0.903 | 0.896 | 4.164 | 22.89 | 0.8779 |
| SFT-augmented merge | Flow-OPD | 0.932 | 0.886 | 4.077 | 22.75 | 0.8772 |
|  | DiffusionOPD | 0.944 | 0.899 | 4.170 | 22.98 | 0.8901 |

#### Training-source sampling ratio.

Tab. 12 reports four-step scores at different sampling ratios over the three training sources, GenEval, OCR, and PickScore, grouped by student configuration. Within the merged-initialization configuration, the equal ratio reaches an Average of 0.8901 against 0.8427 at 1:2:1.

| Student configuration | Source ratio | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|
| Fresh-LoRA student | 1:1:1 | 0.752 | 0.5776 | 4.129 | 22.46 | 0.7548 |
|  | 1:2:1 | 0.762 | 0.683 | 4.145 | 22.42 | 0.7839 |
| Merged-init. student | 1:1:1 | **0.944** | **0.899** | **4.170** | **22.98** | **0.8901** |
|  | 1:2:1 | 0.869 | 0.815 | 4.095 | 22.53 | 0.8427 |

#### Soup composition.

Tab. 13 compares which specialist increments are pooled into the initialization soup.

| Initialization | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| Merge (3 teacher) | 0.8709 | 0.8603 | 4.064 | 22.53 | 0.8527 |
| Merge w/o OCR | 0.8822 | 0.8253 | 4.078 | 22.62 | 0.8483 |
| Merge w DEQA | 0.8691 | 0.8346 | 4.086 | 22.58 | 0.8474 |

#### Velocity-regression evaluations.

All rows below start velocity-MSE at step 500. The per-sample inference-grid query samples one of the four inference-grid points for each sample, and does not evaluate all four points on every training step. Tab. 14 compares this query against the continuous sampled $\tau$ query under full-range support. Switching to the per-sample inference-grid query lowers Average from 0.8195 to 0.8113.

| vMSE query | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| Continuous sampled $\tau$ | 0.8544 | 0.7496 | 4.126 | 22.07 | 0.8195 |
| Per-sample inference-grid point | 0.8449 | 0.7123 | 4.098 | 22.57 | 0.8113 |

#### Component accumulation.

The comparisons in the rest of this section all use SD3.5-Medium students. Tab. 15 adds the components of `StepX-OPD` one at a time on top of TDM with source routing, and also reports CDM with source routing, to measure what each component contributes. All rows share the initialization, the specialist teachers, the source ratio, and the evaluation protocol.

#### Sampling steps.

Tab. 16 evaluates `StepX-OPD` and the two sequential baselines at one, four, and eight sampling steps, to test whether the comparison of Tab. 1 holds at other step counts.

#### Alternative training pipelines.

A few-step multi-capability student can also be obtained by first distilling each specialist into a four-step model with TDM and then integrating the distilled specialists by on-policy distillation, or by reinforcing a four-step generator with the GenEval, OCR, and PickScore rewards in the manner of TDM-R1 \[21\]. Tab. 17 reports the base model and the three specialists before and after four-step TDM distillation, which is the first stage of the former pipeline, and Tab. 18 compares the complete pipelines with the sequential baselines and `StepX-OPD`.

#### Training data.

The TDM stage of the sequential baselines is trained on JourneyDB \[26\], the data used by TDM, while `StepX-OPD` is trained on the Flow-OPD training prompts, whose GenEval, OCR, and PickScore sources determine the routed specialist. JourneyDB prompts carry no such source, so when `StepX-OPD` is trained on JourneyDB the specialist of each step is assigned arbitrarily. Tab. 19 reports each method under both training sets, to compare the methods when the training data is the same.

#### Training cost.

Tab. 20 lists, for each method, the GPU-hours spent on integrating the capabilities and on distilling to few steps. Fig. 1 plots the same values.

#### Sharpness.

Tab. 21 reports the variance of the Laplacian and the high-frequency energy ratio of four-step samples, computed for each model on the first 200 prompts of the PickScore test set with four seeds per prompt. Both measures decrease as an image becomes blurrier, and the table tests whether low-noise velocity regression reduces sharpness.

| Configuration | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| CDM + source routing | **0.9463** | 0.8288 | 4.021 | 22.49 | 0.8611 |
| TDM + source routing | 0.9263 | 0.8488 | 4.021 | 21.09 | 0.8476 |
| \+ randomized grid and interpolated re-noising | 0.9434 | 0.8656 | **4.178** | 21.95 | 0.8722 |
| \+ low-noise velocity regression (StepX-OPD) | 0.9442 | **0.8986** | 4.170 | **22.98** | **0.8901** |

| Steps | Model | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:--:|:---|---:|---:|---:|---:|---:|
| 1 | Flow-OPD + TDM | 0.728 | 0.707 | 3.840 | 20.42 | 0.7471 |
|  | DiffusionOPD + TDM | 0.734 | 0.709 | **3.859** | 21.09 | 0.7566 |
|  | StepX-OPD | **0.736** | **0.770** | 3.789 | **21.40** | **0.7718** |
| 4 | Flow-OPD + TDM | 0.875 | 0.751 | **4.217** | 22.60 | 0.8345 |
|  | DiffusionOPD + TDM | 0.838 | 0.833 | 3.952 | **23.41** | 0.8403 |
|  | StepX-OPD | **0.944** | **0.899** | 4.170 | 22.98 | **0.8901** |
| 8 | Flow-OPD + TDM | 0.851 | 0.775 | 4.191 | 22.58 | 0.8332 |
|  | DiffusionOPD + TDM | 0.852 | 0.850 | 4.043 | **23.39** | 0.8526 |
|  | StepX-OPD | **0.941** | **0.902** | **4.198** | 22.89 | **0.8907** |

| Model | NFEs | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|---:|---:|---:|---:|---:|---:|
| Base | 80 | 0.666 | 0.529 | 4.045 | 21.79 | 0.7105 |
| Base + TDM | 4 | 0.653 | 0.335 | 4.002 | 21.87 | 0.6573 |
| GenEval specialist | 80 | 0.946 | 0.597 | 3.965 | 21.66 | 0.7923 |
| GenEval specialist + TDM | 4 | 0.903 | 0.525 | 4.095 | 21.15 | 0.7651 |
| OCR specialist | 80 | 0.656 | 0.924 | 3.849 | 21.66 | 0.7957 |
| OCR specialist + TDM | 4 | 0.634 | 0.903 | 3.971 | 21.18 | 0.7865 |
| PickScore specialist | 80 | 0.744 | 0.629 | 4.166 | 23.30 | 0.7756 |
| PickScore specialist + TDM | 4 | 0.726 | 0.577 | 4.135 | 23.04 | 0.7540 |

| Pipeline | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|---:|---:|---:|---:|---:|
| Multi-reward few-step reinforcement | 0.741 | 0.794 | **4.230** | 21.94 | 0.8063 |
| Distill specialists, then integrate | 0.843 | 0.832 | 4.022 | 21.44 | 0.8260 |
| Integrate, then distill (Flow-OPD + TDM) | 0.875 | 0.751 | 4.217 | 22.60 | 0.8345 |
| Integrate, then distill (DiffusionOPD + TDM) | 0.838 | 0.833 | 3.952 | **23.41** | 0.8403 |
| StepX-OPD (single stage) | **0.944** | **0.899** | 4.170 | 22.98 | **0.8901** |

| Model | Training data | GenEval $\uparrow$ | OCR $\uparrow$ | DeQA $\uparrow$ | PickScore $\uparrow$ | Average $\uparrow$ |
|:---|:---|---:|---:|---:|---:|---:|
| Flow-OPD + TDM | JourneyDB | 0.875 | 0.751 | 4.217 | 22.60 | 0.8345 |
|  | Flow-OPD prompts | 0.835 | 0.742 | 4.131 | 21.78 | 0.8103 |
| DiffusionOPD + TDM | JourneyDB | 0.838 | 0.833 | 3.952 | 23.41 | 0.8403 |
|  | Flow-OPD prompts | 0.802 | 0.808 | 3.986 | 22.16 | 0.8147 |
| StepX-OPD | JourneyDB | 0.863 | 0.828 | 4.035 | 21.37 | 0.8300 |
|  | Flow-OPD prompts | 0.944 | 0.899 | 4.170 | 22.98 | 0.8901 |

| Model              | Capability integration | Few-step distillation |  Total |
|:-------------------|-----------------------:|----------------------:|-------:|
| Flow-OPD + TDM     |                 1600.0 |                  25.9 | 1625.9 |
| DiffusionOPD + TDM |                   90.1 |                  25.6 |  115.7 |
| StepX-OPD          |                      – |                     – |   72.7 |

| Model | Laplacian variance $\uparrow$ | High-frequency energy ratio $\uparrow$ |
|:---|---:|---:|
| Flow-OPD + TDM | 1461.3 | 0.0246 |
| DiffusionOPD + TDM | 2117.4 | 0.0330 |
| StepX-OPD w/o velocity regression | 2438.9 | 0.0313 |
| StepX-OPD | 2578.9 | 0.0342 |

![](images/1efa78e6a3f000dada99669c2c9a30c4e17820a046532496263a4364e2d72970.webp)

Figure 9: (a) A black apple and a green backpack on a sunlit wooden bench, shallow depth of field, warm afternoon light; (b) A brass diving helmet and a coil of blue rope on a weathered dock, sea spray, low sun behind; (c) Three wooden rowing boats moored on a still alpine lake at dawn, mountains mirrored in the water; (d) Three ripe pomegranates split open on a dark table, seeds glistening, dramatic side light, baroque still life.

![](images/9f7071ef659276b42ef425043e844283f1fa2ceacfc50c100edcd64e59d4e1cc.webp)

Figure 10: (a) Four seagulls in flight against a stormy grey sky above cliffs, wind-torn spray below; (b) Five jellyfish drifting in dark water, translucent bells glowing blue, fine tentacles trailing; (c) Three drones hovering above a terraced rice field at sunrise, mist between the terraces; (d) Four crows lined up on a snowy fence rail, black against white, flat overcast light.

![](images/98c3c639aee6a5cea91de7bbc6c93589ffd9735c13bb3c5106b04eeebb1e2e09.webp)

Figure 11: (a) Stacked wooden animal totem with bear at the bottom, eagle in the middle and fish on top, with weathered paint, forest bokeh and warm light; (b) A hummingbird hovering in front of a red trumpet flower with blurred green foliage behind, high-speed macro; (c) An old typewriter with a sheet of paper rolled in, the typed line reading “CHAPTER ONE”, dust motes in a slanting sunbeam; (d) A hand-stitched sampler framed on a wall reading “HOME SWEET HOME”, late afternoon light, faded floral wallpaper behind.

![](images/084d40638d2275b7dd05eefc34086290ce20fc49daef660926e7891b2a8ed5bb.webp)

Figure 12: (a) A construction site hoarding painted with “COMING SOON”, scaffolding above, crane silhouette against an orange evening sky; (b) An enamel mug on a campfire stone printed with “WILDERNESS”, flames glowing, pine forest dark behind, blue hour; (c) A vast, sun-baked desert landscape with a lone highway stretching into the distance. A weathered road sign stands by the side, warning “Next Gas 100 Miles”, under a blazing sky; (d) A green sign that says “Very Deep Learning” and is at the edge of the Grand Canyon.
