---
id: toyota_research_institute:gaussian-is-enough-flow-matching-vla--arxiv-v1--source-c07dfd52
title: The Gaussian Is Enough: Flow-Matching Priors Do Not Help When Fine-Tuning Large Behavior Models
source_url: https://arxiv.org/abs/2609.27070v1
source_sha256: c07dfd5205225e987702d49dbc81d5eac7254cfc122262d5754ba9b4fe1d35ac
arxiv_id: 2609.27070
arxiv_version: v1
arxiv_eprint_sha256: 7443c60255fc504f445e1df648f562d6364fa38867f41d17e3811ff0be58a325
arxiv_main_tex: main_arxiv.tex
---
# The Gaussian Is Enough: Flow-Matching Priors Do Not Help When Fine-Tuning Large Behavior Models

Chen Xu<sup>1</sup>, Rishi Shah<sup>2</sup>, Hadas Kress-Gazit<sup>3</sup>, Haruki Nishimura<sup>1</sup>, and Masha Itkina<sup>1</sup>\
<sup>1</sup>Toyota Research Institute <sup>2</sup>Woven by Toyota <sup>3</sup>Cornell University

**Abstract**

Modern robot imitation learning increasingly relies on generative policies based on diffusion or flow-matching models, which generate actions by transforming samples from a prior distribution. A key question is whether the choice of prior matters. Replacing the standard Gaussian with a closer-to-target, non-Gaussian prior has been shown to substantially improve performance when *training from scratch*. A natural next step is to ask whether these gains transfer to *fine-tuning* pretrained Large Behavior Models (LBMs) such as LBM 1.0, $\pi_{0.5}$, and GR00T N1.5, where one might expect even larger gains. Surprisingly, we find that this is not the case, except possibly at very low fine-tuning data fractions. Across over 100K simulation rollouts spanning all three aforementioned LBMs on 40+ tasks in two simulation platforms, and 1250 hardware rollouts on five bimanual manipulation tasks, non-Gaussian priors that are demonstrably closer to the target yield statistically indistinguishable or worse fine-tuning performance than a standard Gaussian prior. Diagnostic analyses suggest why: fine-tuned imitation learning policies converge to similar action predictions across priors, despite their fine-tuned *encoder embeddings* diverging substantially from the pretrained embeddings and each other. A learning-rate ablation further confirms that encoder training is the dominant factor in fine-tuning performance, substantially outweighing the effect of prior choice. We conclude with concrete directions for future research on when and why learned priors might still matter in fine-tuning. Project page: <https://cxu-tri.github.io/non_gaussian_FT/>.

Xu *et al.*: The Gaussian Is Enough: Flow-Matching Priors in LBM Fine-Tuning

Imitation learning, flow-matching & diffusion policies, action priors, large behavior models, fine-tuning.

# 1 Introduction

learning for robot manipulation increasingly employs generative models, such as diffusion and flow-matching policies \[1, 2\], which transport samples from a prior distribution $p_0$ to a target action distribution conditioned on observations. Large Behavior Models (LBMs) scale this approach: pretrain once on diverse vision, language, and robot action data, then fine-tune on a modest set of task-specific demonstrations. Recent examples include LBM 1.0 \[3\], $\pi_{0.5}$ \[4\], and GR00T N1.5 \[5\]. By default, these LBMs use an isotropic Gaussian $\mathcal{Z}\sim\mathcal{N}(0,I)$ as the prior, though flow matching \[6\] is agnostic to $p_0$ by construction. In other words, the Gaussian is a convention, not a requirement. A line of recent work \[7, 8, 9, 10\] has exploited this flexibility when *training from scratch*: learning single-task policies without loading weights pretrained on large-scale data. Replacing the Gaussian with a closer-to-target prior substantially improves success rates on common benchmarks such as LIBERO \[11\], MetaWorld \[12\], and Adroit \[13\]. It remains unknown whether this benefit carries over to *fine-tuning* pretrained LBMs, where policies are initialized from pretrained weights rather than learned from scratch.

A natural question arises: *Can we fine-tune more capable policies by starting from an informed action prior rather than a standard Gaussian?* Swapping the Gaussian for another distribution, such as actions sampled from the pretrained LBM itself, requires no change to the training pipeline. The intuition is appealing: if the prior is already close to the target, the policy only needs to traverse a short transport distance in action space, and doing so should facilitate fine-tuning and improve policy performance (Fig. 1).

![](images/ec65841da38d3548974f778f59416afb3a0c1d97db7d6ae0da9e0e78030f9606.webp)

Figure 1: **Prior definition and visualization.** **Bottom:** schematic of an example flow-matching policy. The action head <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>v</mi><mi>θ</mi></msub><annotation encoding="application/x-tex">v_\theta</annotation></semantics></math> is conditioned on the encoder embedding <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>e</mi><annotation encoding="application/x-tex">e</annotation></semantics></math> and takes in diffusion step <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math> as well as the action prior <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>p</mi><mn>0</mn></msub><annotation encoding="application/x-tex">p_0</annotation></semantics></math>. Only the prior varies across our experiments. **Top:** samples drawn *directly from two examples of the prior <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>p</mi><mn>0</mn></msub><annotation encoding="application/x-tex">p_0</annotation></semantics></math>* on the simulated DumpVegetablesIntoContainer task from LBM Eval [3], with overlaid colored dots showing both arms’ predicted end-effector positions over the action chunk horizon. Color gradient indicates temporal ordering within the chunk, with lighter dots representing predictions further into the future. The Gaussian <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> (left) produces incoherent, random motion, while <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> (right) already makes partial task progress by picking up the avocado and moving it to the bin, reflecting a prior close to the target action. We hypothesize that the close-to-target prior <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> would outperform <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> after policy fine-tuning, but we empirically find that this is not the case.

We therefore evaluate whether the from-scratch-training benefits of non-Gaussian priors persist after LBM pretraining. If so, learned priors would compound the gains from pretraining with no change to the deployment pipeline. Surprisingly, we consistently obtain negative results to this question based on average success rates and average task progress across tasks (Fig. 2). The priors that help when training from scratch almost always do not improve fine-tuning performance, and in several regimes they do worse than the default Gaussian prior.

![](images/118e6ccb138251045c79296763bc9bb4c72e8538a48d9245d99fd5b9b1a95b21.webp)

Figure 2: Action priors help when training from scratch but not when fine-tuning (Setting A, 5 LBM Eval kitchen tasks [3], 1000 rollouts per prior; see Sec. 6.1 for details). All fine-tuning prior variants start from the same pretrained LBM 1.0 checkpoint. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> denotes the action prior sampled from the pretrained policy. **Left:** <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\ell_2</annotation></semantics></math> distance between prior samples and ground-truth actions, in un-normalized action coordinates; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> is <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>3</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">3\times</annotation></semantics></math> closer to the target data than the Gaussian. **Middle:** from-scratch training; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> significantly outperforms the Gaussian. **Right:** after fine-tuning, the Gaussian prior matches or, in this case, exceeds <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> in success rate. The full comparison across all seven prior variants (Fig. 3) confirms that most priors we consider yield statistically indistinguishable performance after fine-tuning, and, thus, provide no benefit to the policy.

To our knowledge, this paper is the first large-scale study of non-Gaussian action priors for LBM fine-tuning. We make three contributions:

- *A negative finding at scale:* Non-Gaussian priors that are demonstrably closer to the target yield fine-tuning performance that is statistically indistinguishable from, or worse than, a standard Gaussian. This holds both on average and for the majority of individual tasks.

- *Consistency across the fine-tuning design space:* The finding is consistent across seven prior constructions, most data fractions (25%–100% of fine-tuning data), three LBM architectures (LBM 1.0, $\pi_{0.5}$, and GR00T N1.5), as well as both simulation and robot hardware settings. One exception is the very-low-data regime (5% fraction), which we discuss in Sec. 8.

- *An introspective explanation:* Across priors, three diagnostics reveal that fine-tuned encoder embeddings diverge from pretrained embeddings and each other, yet yield indistinguishable conditional action likelihoods, and the resulting policy head outputs comparable action predictions. A learning-rate ablation confirms that encoder training matters far more than prior choice for policy performance, pointing to the pretrained encoder, not the prior, as the dominant factor. In short, action priors shape fine-tuning training dynamics, particularly in the observation embedding space, but do not affect policy performance.

# 2 Related Work

## 2.1 Flow-Matching and Diffusion Policies for Robotics

Diffusion and flow-matching policies have become prominent approaches for visuomotor imitation learning. At their core, both families define time-dependent transport between a prior and target distribution in action space. Single-task diffusion policy \[1\] introduced the formulation, which was then extended in BESO \[2\] to goal-conditioned settings, and scaled in LBMs \[14, 4, 3, 5\]. Compared to DDPM-based diffusion models \[15\], flow-matching variants \[6\] take a more direct path from the prior to the target distribution and make no distributional assumption on the prior. These desirable properties are central to recent flow policies \[5, 4\] and to this paper. Within the generative policy paradigm, LBMs (e.g., LBM 1.0 \[3\], $\pi_{0.5}$ \[4\], and GR00T N1.5 \[5\]) pretrain on large-scale, diverse manipulation data before fine-tuning on downstream tasks, but by default use the Gaussian prior distribution in both pretraining and fine-tuning. Parallel empirical studies of fine-tuning design choices (action-space parameterization \[16\], data scaling \[17\], co-training \[18\]) have examined many axes of the recipe but hold the prior fixed. Our paper investigates the effect of action prior choice on policy fine-tuning performance.

## 2.2 Pretraining, Transfer Learning, and Introspection

Fine-tuning adapts a pretrained model’s learned representations to new tasks, a form of transfer learning that has proven highly effective. Prior works have shown that pretrained features improve performance in both computer vision \[19, 20\] and robotics: frozen pretrained encoders \[21, 22\], shared trunks \[23\], and full pretrained policies \[3, 5, 4\] all outperform training from scratch. Other works examine *what explains* whether a pretrained model transfers well to a new task. Training-free probes such as LogME \[24\] estimate the predictive power of pretrained features. Scaling-law studies \[25, 26\] and likelihood-based assessments \[27\] examine when pretraining metrics can be trusted as proxies for downstream policy performance. Our work applies these introspective tools to the choice of prior: we compare priors using downstream performance (Sec. 6) and training-free metrics, such as LogME, per-observation $\ell_2$ distance, and cosine similarity in action and embedding spaces (Sec. 7).

## 2.3 Non-Gaussian Prior Distributions

A growing body of work has proposed structured non-Gaussian priors for policy learning. BRIDGER \[8\] trains a conditional variational autoencoder (CVAE) to produce informative action priors. Cocos \[9\] uses a condition-dependent Gaussian whose parameters are learned from observations to prevent loss collapse. Retrieval \[39, 40, 41\] constructs the action prior from nearest-neighbor actions, with distances measured in the observation embedding space. Action-to-action flow matching \[7\] maps demonstration actions directly to target actions for single-step inference. Other variants include equivariance guarantees for non-Gaussian priors \[10\], cluster-based and residual-action priors \[28, 29\], and Schrödinger-bridge formulations \[30, 31\]. In each case, however, the proposed prior is evaluated by training a policy from scratch; none of these works investigates whether the benefit transfers to fine-tuning a pretrained LBM.

A complementary line of research modifies the prior without changing the policy’s weights. Frozen-policy steering methods operate on the latent noise space of a trained policy: DSRL \[32\] defines a reward function over the noise space to denoise high-reward noise samples, Golden Ticket \[33\] searches for optimal constant noise vectors, and GoldenStart \[34\] trains a Q-guided CVAE noise prior. Related inference-time warm-starting methods \[35, 36, 37, 38\] adjust the prior at rollout time. These methods change sampling, not training, and apply to any pretrained policy. Since we focus on the effects of training-time priors in fine-tuned policies, these approaches are outside the scope of this work.

# 3 Problem Setup

**Setting.** We fine-tune a pretrained LBM $\pi_{\text{pre}}$ on task-specific demonstration datasets and consider whether replacing the default Gaussian prior with a non-Gaussian prior improves the fine-tuned policy performance. The pretrained policy $\pi_{\text{pre}}$ can be any flow-matching- or diffusion-based LBM (in our experiments: LBM 1.0 \[3\], $\pi_{0.5}$ \[4\], or GR00T N1.5 \[5\]).

**Notation.** We follow the diffusion policy notation \[1\]. The target $a_1$ is an action chunk ($H$ steps of future actions) drawn from the demonstration dataset $\mathcal{D}$. The raw observation $o$ (camera images, language instructions, proprioception) is passed through the LBM’s vision-language-action encoder to produce the observation embedding $e$, which conditions the action-head network $v_\theta$. The action head is trained to transport prior samples $a_0\sim p_0$ to targets $a_1$. We write $a_0 \sim p_0$ for a generic prior sample; the specific prior constructions (e.g., $\mathcal{Z}$, $A_{\text{pre}}$, etc.) defined in Sec. 4 each instantiate $p_0$. We use “prior” throughout the paper to refer to $p_0$.

**Why flow matching is the right testbed.** Flow matching (FM) \[6\] regresses a velocity field directly between prior and target samples. The conditional FM objective $$\begin{equation}
\begin{aligned}
    \mathcal{L}_{\text{FM}} &= \mathbb{E}_{t, a_0, a_1} \left\| v_\theta(a_t, t \mid e) - (a_1 - a_0) \right\|^2, \\
    a_t &= (1-t)\, a_0 + t\, a_1,
\end{aligned}
\end{equation}$$ only requires paired samples $(a_0, a_1)$ from the prior and target, so swapping $p_0$ from $\mathcal{N}(0, I)$ to any other distribution requires no change to the training or inference procedure. DDPM-style diffusion models \[15\], by contrast, are designed around a forward noising process whose stationary distribution is Gaussian. Replacing this distribution would require redesigning the noise schedule, objective, and sampling procedure, which are non-trivial changes.

# 4 Prior Variants

| **Prior** | **Description** |
|:---|:---|
| $\mathcal{Z}$ | Isotropic Gaussian $\mathcal{N}(0, I)$ |
| *Proposed priors (constructed from $\pi_{\text{pre}}$)* |  |
| $A_{\text{pre}}$ | Actions generated by $\pi_{\text{pre}}$ |
| $A_{\text{pre}} {+} \sigma_A\mathcal{Z}$ | Actions from $\pi_{\text{pre}}$ with added Gaussian noise (scale $\sigma_A$) |
| $E_{\text{pre}} {+} \sigma_E\mathcal{Z}$ | Encoder embeddings with added Gaussian noise (scale $\sigma_E$) |
| *Baselines from the literature* |  |
| Cocos | Condition-dependent Gaussian prior \[9\] |
| BRIDGER | CVAE-based action prior \[8\] |
| Retrieval | $k$-NN-based action prior \[39, 40, 41\] |

Table 1: The seven prior variants compared in this work. $\pi_{\text{pre}}$ is the pretrained LBM (LBM 1.0, $\pi_{0.5}$, or GR00T N1.5). Sec. 10 gives full sampling procedures and auxiliary-training details.

Our study compares seven types of priors, including the default Gaussian $\mathcal{Z}$, *three we propose* (built directly from the pretrained LBM with no auxiliary training), and *three baselines* from the literature. Table 1 summarizes the priors; Sec. 10 gives the exact sampling procedures.

**Proposed priors.** Our three proposed priors are constructed on the fly from $\pi_{\text{pre}}$, inheriting the structure the pretrained policy has already learned.

- $A_{\text{pre}}$ (**pretrained actions**) is a partially denoised action chunk from a frozen copy of $\pi_{\text{pre}}$ run for half of its usual denoising budget (“half” splits the denoising budget evenly between $\pi_{\text{pre}}$ and the fine-tuned action head to avoid extra computational costs). The pretrained model already roughly outputs plausible actions, so the velocity field only needs to cover a shorter transport distance to reach the target (see Fig. 2 left against $\mathcal{Z}$).

- $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ (**noise-perturbed actions**) is $A_{\text{pre}}$ with added isotropic Gaussian jitter at action-space scale $\sigma_A$. Unperturbed $A_{\text{pre}}$ can collapse the prior too tightly around certain modes of the pretrained policy’s output; adding noise enriches the distribution of $A_{\text{pre}}$.

- $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ (**noise-perturbed embedding**) is the pretrained encoder output embedding $e$, injected with Gaussian noise at embedding-space scale $\sigma_E$ *before* inputting into $\pi_{\text{pre}}$ to produce $a_0$. This perturbs the prior in embedding space rather than action space, exploring a different axis of prior variation.

**Baselines from the literature.** We include three representative external priors effective for policy learning.

- **Cocos** \[9\] is a condition-dependent Gaussian whose mean is produced by passing the observation embedding $e$ through a small encoder into the action space. The encoder is jointly trained with a decoder that maps back to the embedding space of $e$.

- **BRIDGER** \[8\] is a CVAE-based action prior that maps a Gaussian latent to an action chunk, conditioned on the observation embedding $e$.

- **Retrieval ($k$-NN)** \[39, 40, 41\] is a non-parametric prior that averages the $k$ nearest-neighbor action chunks from a frozen bank indexed by the observation embedding $e$. The three cited works used $k$-NN actions directly as policies; we repurpose this approach as a prior for fine-tuning.

Some existing non-Gaussian prior methods, such as action-to-action FM \[7\] and VITA \[42\], replace the policy network with a custom architecture, conflating the effect of the prior with architectural changes. These methods are thus incompatible with fine-tuning from pretrained weights. The seven priors above all preserve the pretrained encoder and action-head weights, so *only the prior differs across experiments*.

# 5 Experimental Setup

In this section, we detail our experimental setup for evaluating whether and under what conditions non-Gaussian priors benefit policy fine-tuning. We cover: how we control for confounds, test for statistical significance, evaluate in simulation and on robot hardware, and define our plotting conventions.

## 5.1 Experimental Controls

Throughout the paper, we hold the task, data, architecture, optimizer, and number of fine-tuning steps identical across all prior variants within each experimental setting (see Sec. 12 for hyperparameter choices). This protocol applies uniformly to all settings. For prior noise levels, we select $\sigma_A$ and $\sigma_E$ via grid search (Fig. 19; values in Sec. 10).

## 5.2 Statistical Testing

We treat policy comparison as a formal hypothesis test rather than only reporting empirical average success rates, following prior work \[3, 18, 43\]. For binary success/failure we use the STEP statistical framework \[43\]; for continuous metrics (per-observation $\ell_2$ distance and cosine similarity) we use Welch’s $t$-test \[44\]. All tests use a global significance level $\alpha{=}0.05$ (95% confidence level). When more than two priors are compared we apply Bonferroni correction: the family-wise false-positive probability of $m$ independent pairwise tests at level $\alpha$ is $1-(1-\alpha)^m$. Bonferroni controls this by testing each pair at $\alpha/m$ such that the overall false-positive rate is upper-bounded by $\alpha$. A compact letter display (CLD) \[45\] concisely summarizes each method comparison: two methods share at least one alphabetical letter *if and only if* their pairwise difference is not significant at the corrected level. Implementation details (STEP’s anytime-valid guarantee, Lai’s \[46\] fallback at per-method sample sizes above ${\sim}600$, and CLD ordering conventions) are in Sec. 11.

## 5.3 Hardware A/B testing

Following best practices for robot policy evaluation \[47\], hardware rollouts use blind A/B testing: for each fixed initial condition (IC), all priors under evaluation are run in a randomized order before moving to the next IC, ensuring the human operator does not know which prior is being tested at any given trial. This design eliminates operator bias and, because priors are interleaved rather than grouped by prior, distributes any ambient drift (e.g., lighting, wear, operator attention) approximately equally across all priors.

## 5.4 Benchmarks

We use two simulators and one hardware setup. The *LBM Eval* \[3\] Drake-based \[48\] simulation benchmark serves as our main testbed. It consists of eight bimanual manipulation tasks of varying difficulty and sample sizes (approximately 196–392 per task at 100%) that were unseen during the pretraining phase for LBM 1.0 (see \[3\] for pretraining data selection). We also evaluate on the *RoboCasa365* \[49\] MuJoCo-based \[50\] simulation suite. This benchmark is split into 18 *atomic* tasks (single-step manipulations, e.g., opening a cabinet) and 16 *composite* tasks (multi-step sequences, e.g., preparing coffee), totaling 34 tasks. Hardware is a tabletop bimanual setup with two Franka FR3 arms and parallel grippers. Each rollout is scored by a human with a binary success label and a task-specific *partial task progress* rubric. The latter decomposes the task into ordered milestone predicates (e.g., *rotor picked up*, *rotor seated*, *lockring tightened*) and reports the fraction of milestones achieved. Hardware details and per-task demonstration counts are in Sec. 12.

## 5.5 Plotting Conventions

In all figures, an ($\uparrow$) arrow indicates higher is better and a ($\downarrow$) arrow lower is better. Violin plots for binary success rates show Bayesian posterior distributions; a black horizontal tick marks the posterior mean and a colored dot marks the empirical mean. Violin plots for continuous metrics (e.g., $\ell_2$ distance, cosine similarity, task progress) show empirical distributions with a colored dot at the empirical mean. All plots are annotated with CLD letters: methods sharing a letter are statistically indistinguishable; methods with different letters are statistically separable.

| **Setting** | **Description** | **Model** | **Figures** | **\# Rollouts** |
|:---|:---|:---|:---|---:|
| *Main experiments* |  |  |  |  |
| A | Do closer-to-target priors improve fine-tuning performance? | LBM 1.0 \[3\] | 2, 3 | 14000 |
| B<sub>sim</sub> | Do priors matter across varying data fractions? | LBM 1.0 \[3\] | 4 | 56000 |
| Analysis | How similar are fine-tuned models across priors? |  | 7–10 | $\dagger$ |
| Encoder LR | Does the encoder matter more than the prior? |  | 11 | 9600 |
| B<sub>real</sub> | Do priors matter on robot hardware? | LBM 1.0 \[3\] | 5 | 1250 |
| Encoder LR | Does the encoder-LR effect carry over to hardware? |  | 11 | 500 |
| C | Do priors matter across LBM architectures? | $\pi_{0.5}$ \[4\] | 6 | 27200 |
|  |  | GR00T N1.5 \[5\] |  | 27200 |
| *Appendix controls & ablations* |  |  |  |  |
| B<sub>sim</sub>: easy/hard | Does task difficulty affect prior behavior? | LBM 1.0 \[3\] | 12 | $\dagger$ |
| B<sub>FP</sub> | Do priors depend on the pretraining objective? | LBM 1.0 \[3\] | 14 | 7000 |
| Analysis | Do the Sec. 7 diagnostics hold for flow-matching-only training? |  | 15–18 | $\dagger$ |
| Noise $\sigma$ | How do noise-perturbed priors scale with $\sigma$? |  | 19 | 6000 |
| B<sub>real</sub>: pilot | Which learned prior to carry forward to the full hardware evaluation (small real-robot pilot)? | LBM 1.0 \[3\] | 20 | 225 |

# 6 Research Questions and Results

Our experiments are guided by three research questions:

- Do non-Gaussian priors that are measurably closer to the target improve policy fine-tuning performance?

- Do informed priors have an advantage across data fractions, particularly in the low-data regime where the added inductive bias may be most beneficial?

- Is the effect of prior choice consistent across model architectures as well as simulation and hardware experiments?

We design four experimental settings, summarized in Table 2, to carefully study these three questions. Setting A isolates Q1 using a contrived prior that is by construction closer in $\ell_2$ distance to the target action distribution than the Gaussian. Setting B<sub>sim</sub> addresses both Q1 and Q2 by varying the amount of fine-tuning data across five fractions on eight tasks. Setting B<sub>real</sub> tests Q3 on whether the result transfers to hardware. Setting C further studies Q3 on other LBMs by repeating the experiments on $\pi_{0.5}$ and GR00T N1.5. We consistently find that non-Gaussian priors do not improve fine-tuning, with a possible exception in very low-data regimes. Alongside each main setting we run targeted ablations (encoder learning rate, training objective, noise scale), each isolating a single confounding variable.

## 6.1 Setting A: Fraction-Pretrained Prior

The key challenge in studying non-Gaussian priors for fine-tuning is controlling prior quality: a pretrained LBM has never seen the fine-tuning task, so its zero-shot actions may be out-of-distribution and form a weak prior. A null result would then be hard to tell apart from a poor-quality prior. Setting A therefore isolates this question by constructing an artificially strong prior that is measurably close to the target in $\ell_2$ distance. We use a two-stage pipeline: first, the pretrained LBM 1.0 is fine-tuned using the Gaussian prior on 50% of the demonstrations to produce a task-aware checkpoint whose actions are much closer to the target than the Gaussian (Fig. 2, left); second, this checkpoint serves as the “pretrained model” for another round of fine-tuning, in which we vary only the prior. We evaluate on five kitchen-scenario tasks from LBM Eval (see Table 6 for full names) and compare all seven priors from Table 1, with 200 rollouts per task (1000 total per prior).

**Results.** Fig. 3 summarizes the key finding across all seven prior variants. When training from scratch (i.e., training the same LBM 1.0 architecture from random weight initialization), all non-Gaussian priors (except for Cocos; see Sec. 10) outperform the Gaussian baseline $\mathcal{Z}$ based on empirical success rates, though they are largely statistically indistinguishable. The simplest of our proposed priors, $A_{\text{pre}}$, significantly outperforms $\mathcal{Z}$ (CLD “a” vs. “bc”) with an average success rate of roughly 28% vs. 18%. This is consistent with prior work on non-Gaussian priors in the from-scratch regime \[8, 9, 7\]. Nevertheless, this empirical advantage disappears entirely in the fine-tuning regime: $A_{\text{pre}}$ becomes the worst-performing method based on success rate and no prior is statistically separable from the Gaussian. Additionally, the posterior distributions overlap more substantially in the fine-tuning case than in the from-scratch case, reflecting the lesser impact of action priors on policy performance during fine-tuning.

![](images/c7fa811a69da6dfc1067fdbac2b3ab714e808ccda839659677514d4962693b65.webp)

Figure 3: Setting A: full seven-prior comparison; each violin corresponds to 1000 rollouts. **Top:** from scratch; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> statistically outperforms <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math>, which is second lowest in empirical success rate among all priors. **Bottom:** fine-tuned; all priors perform comparably to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> with six of seven priors sharing CLD group “a” or “b”.

## 6.2 Setting B$_{\text{sim}}$: LBM Fine-Tuning in Simulation

Setting A tests Q1 and finds no prior advantage under a controlled good prior at small scale. Two questions remain for the practical fine-tuning regime. First, do priors matter at full LBM scale without the artificial construction in Setting A (Q1)? Second, how do learned priors perform across fine-tuning data fractions, especially in the low-data regime that may benefit from inductive biases of learned priors (Q2)? To address both questions, we fine-tune the LBM 1.0 model on the eight LBM Eval unseen tasks and sweep over multiple data fractions (5%, 25%, 50%, 75%, 100% of available demonstrations). This mirrors the standard LBM deployment pipeline \[3, 18\]. Of the eight tasks, three are comparatively easier (higher success rates under the standard Gaussian) and five are harder; we report both the overall average and the per-task breakdown (Sec. 13). Each of the seven priors is evaluated with 200 rollouts per prior–task–fraction combination, totaling 56,000 simulation rollouts for this setting.

**Results.** Fig. 4 shows the success rates averaged across the eight simulation tasks as a function of data fraction. At every data fraction from 25% upward, most prior variants cluster closely and all share the CLD letter “a”. The one exception is at 5% data, where $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ outperforms $\mathcal{Z}$ (CLD “a” vs. “bc,” 25.9% vs. 18.9% success rate). Intuitively, at such a low data fraction the demonstrations cover only a small portion of the target action space, and the embedding-space jitter from $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ appears to act as an informative inductive bias that the Gaussian cannot provide. This very low-data regime (approximately 10–20 demonstrations per task) is the one exception in our study where a learned prior helps.

![](images/0eb614734be7dcb02610bc5cd84ec7ff0effc9a3a3754eb797963ee456b2ed71.webp)

Figure 4: Fine-tuning performance across data fractions (Setting B<sub>sim</sub>, eight tasks). CLD letters are computed within each data fraction independently. All priors are statistically indistinguishable or worse than <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> across fractions. The one exception is <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>E</mi><mtext mathvariant="normal">pre</mtext></msub><mo>+</mo><msub><mi>σ</mi><mi>E</mi></msub><mi mathvariant="script">𝒵</mi></mrow><annotation encoding="application/x-tex">E_{\text{pre}}{+}\sigma_E\mathcal{Z}</annotation></semantics></math> at 5% data, which significantly outperforms <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math>.

## 6.3 Setting B$_{\text{real}}$: LBM Fine-Tuning on Robot Hardware

Settings A and B<sub>sim</sub> both rely on simulation, which could in principle mask simulation-specific artifacts. The hardware setting tests whether the finding holds under real-world conditions that cannot be replicated in simulation. We fine-tune LBM 1.0 on five bimanual FR3 hardware tasks, spanning varying difficulty levels: *FoodBank*, *ClearKitchenCounter* \[3\], *GatheringIngredientsForCookies*, *BusBin*, and *BikeRotorInstall* \[3\]. Per-task descriptions and demonstration counts are in Sec. 12. We compare five of the seven prior variants: $\mathcal{Z}$ (the standard Gaussian baseline), $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$, Cocos, BRIDGER[^1], and Retrieval, with 50 A/B-test rollouts per prior per task (250 per prior, 1250 total; protocol in Sec. 5). The remaining two priors, $A_{\text{pre}}$ and $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$, were dropped after a pilot study (Sec. 13.6) in which all three action-space priors were statistically tied and $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ was selected as the representative learned prior for the full evaluation.

**Results.** Fig. 5 shows full results across the five bimanual FR3 hardware tasks. Out of 250 A/B-test rollouts per prior, four of the five priors (i.e., $\mathcal{Z}$, $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$, Cocos, and Retrieval) fall in the same CLD group “a,” with partial-progress scores in the 71–77% range. BRIDGER is the sole outlier (group “b,” partial progress ${\sim}56\%$), consistent with the training instability noted earlier and documented in Sec. 10. Excluding BRIDGER, the pattern mirrors our simulation findings: the choice of prior has no statistically significant effect on fine-tuning performance.

![](images/f3a3f9647f62d5b18970c4cf5e2ac9f8e36345c6cabf38e292699154548dad6e.webp)

Figure 5: Setting B<sub>real</sub>: hardware A/B testing (five bimanual FR3 tasks, 50 rollouts per prior per task, 1250 total). **Top:** Success rate violins; four of five priors share CLD group “a” and BRIDGER (group “b”) underperforms. **Bottom:** Partial-task-progress violins; the same grouping holds.

## 6.4 Setting C: Validation on Other LBM Architectures

Settings A, B<sub>sim</sub>, and B<sub>real</sub> all use LBM 1.0 as the backbone, which uses a CLIP encoder and DiT action head. Setting C tests whether the results generalize across model architectures and simulation environments. We repeat the comparison on the RoboCasa simulation benchmark using two additional LBMs: $\pi_{0.5}$ \[4\] (fused SigLIP + Gemma 2B with interleaved cross-attention) and GR00T N1.5 \[5\] (Eagle-2 VLM + diffusion transformer action expert).

Each model is fine-tuned on each of the 34 RoboCasa tasks and evaluated with 200 rollouts per task (see Sec. 13.8 for per-task breakdowns). The fused architecture constrains which priors can be ported from the LBM 1.0 experiments. Of the seven priors from Setting B<sub>sim</sub>, four have natural analogues here: $\mathcal{Z}$ (Gaussian), $A_{\text{pre}}$ (pretrained actions), $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ (action + noise), and Retrieval ($k$-NN in the LBM’s vision-encoder feature space, $k{=}3$). We construct $A_{\text{pre}}$ for each model from a frozen copy of itself (e.g., $\pi_{0.5}$’s $A_{\text{pre}}$ uses frozen $\pi_{0.5}$). The embedding-space priors $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$, Cocos, and BRIDGER are not immediately portable because both LBMs lack a single bottleneck embedding: visual and action tokens are fused across many transformer layers with per-layer cross-attention, leaving no natural injection point. They are thus omitted in this setting.

**Results.** Fig. 6 reports success rates for atomic and composite tasks separately for each of the two LBMs. Both architectures exhibit the same qualitative ordering across task types: $\mathcal{Z}$ and $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ tie at the top in CLD group “a,” while the pure learned prior $A_{\text{pre}}$ falls into group “b”; Retrieval is either “b” or in a distinct group “c.” Despite the observed performance degradation of $A_{\text{pre}}$ and Retrieval, $A_{\text{pre}}$ remains ${\sim}3\times$ closer to the target than $\mathcal{Z}$ in $\ell_2$ on RoboCasa (Fig. 21), the same factor as in Setting A on LBM Eval (Fig. 2, left). Yet $A_{\text{pre}}$ degrades only here in Setting C, indicating that geometric proximity to the target is not what drives the gap. A key difference in this setting compared to the earlier ones is that LBM 1.0’s pretraining includes simulation data from the same simulator, whereas $\pi_{0.5}$ and GR00T N1.5 were pretrained predominantly on real-world data. This domain gap specifically hurts $A_{\text{pre}}$ and Retrieval because both rely solely on a frozen copy of the pretrained LBM (for action generation and for building the retrieval bank, respectively). We hypothesize that the other two priors, $\mathcal{Z}$ and $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$, are regularized by random noise and thus are less affected by this domain gap.

![](images/ff8d04703071db989f249d987abb5d28a095d55405767084cc1630c920aca642.webp)

Figure 6: Setting C: LBM fine-tuning on RoboCasa, with shared y-axis (Success Rate, 0–1) across all four panels. **Left two panels:** <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0.5</mn></msub><annotation encoding="application/x-tex">\pi_{0.5}</annotation></semantics></math> on 18 atomic (3600 rollouts per prior) and 16 composite (3200 rollouts per prior) tasks. **Right two panels:** GR00T N1.5 on the same splits. Both architectures share the same qualitative ordering; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><mo>+</mo><msub><mi>σ</mi><mi>A</mi></msub><mi mathvariant="script">𝒵</mi></mrow><annotation encoding="application/x-tex">A_{\text{pre}}{+}\sigma_A\mathcal{Z}</annotation></semantics></math> tie at the top on both task types, while <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> and Retrieval priors underperform.

# 7 Analysis: Why Does the Prior Not Matter Under Fine-Tuning?

Summarizing the negative-result experiments against our research questions, we found that Q1 (closer priors should help) yields a negative answer, Q2 (advantage across fine-tuning data fractions) is only partly supported at 5% data, and Q3 (generalization across policies and hardware) also yields a negative answer. The experimental results thus raise a central question: if a non-Gaussian prior is measurably closer to the target distribution (in Setting A by construction, and in Settings B and C empirically), why does this proximity not translate to better fine-tuning performance?

We approach this question from two complementary perspectives. First, we ask whether fine-tuned models *converge toward the target* despite starting from different priors. We examine convergence at two levels: whether different priors produce encoder features with comparable predictive power for the target actions (Sec. 7.1), and whether the resulting action predictions are similarly close to ground truth (Sec. 7.2). Second, we ask whether fine-tuned models *diverge from a shared starting point*: that is, whether different priors lead to structurally different optimization trajectories, as measured by $\ell_2$ distance and cosine similarity in the action or embedding space (Sec. 7.3). The observed embedding-space divergence motivates a natural hypothesis: fine-tuning performance is governed primarily by the observation encoder rather than by the prior itself. We test this hypothesis directly through a learning-rate ablation that deliberately undertrains the encoder (Sec. 7.4).

All analyses in this section are carried out in Setting B<sub>sim</sub> (LBM 1.0 simulation), where we have the most comprehensive results: seven prior variants $\times$ five data fractions $\times$ eight tasks, enabling controlled comparisons across the prior–data landscape. We focus on four representative priors: $\mathcal{Z}$ (Gaussian), $A_{\text{pre}}$ (pure learned prior, closest to target), $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ (action + noise; defined in Sec. 4), and $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ (embedding + noise). The baselines (Cocos, BRIDGER, Retrieval) are omitted from these introspective ablations as their performance was found to be worse than or comparable to these four priors. Action-space metrics are computed on the flattened action chunk. Embedding-space metrics are computed on the observation embedding $e$ defined in Sec. 3. For notation, we reuse $A_{\text{pre}}$ from Sec. 4 (actions drawn from the frozen pretrained policy) and introduce $A_{\text{post}}$ for the corresponding actions drawn from the fine-tuned policy. The observation embedding $e$ (Sec. 3) has two instances depending on the encoder checkpoint: $E_{\text{pre}} = e_{\pi_{\text{pre}}}(o)$ is the embedding from the pretrained encoder, and $E_{\text{post}} = e_{\pi_{\text{post}}}(o)$ is the embedding from the fine-tuned encoder, evaluated on the same $o$.

## 7.1 Feature Quality: LogME Analysis

We begin at the feature layer, asking whether fine-tuned observation encoders produce features of equal predictive power for the target actions, regardless of the prior used during training. We measure this with LogME \[24\], a training-free proxy for feature quality that estimates the log marginal evidence of a Bayesian linear regression from encoder features $E_{\text{post}}$ to ground-truth actions $A_{\text{target}}$. LogME produces a single aggregate score per prior–task–fraction combination by fitting a weight matrix to all (observation-embedding, action) pairs. Higher LogME indicates more predictive encoder features for action prediction. As shown in Fig. 7, LogME scores are inseparable across all priors. The prior thus governs how much the encoder restructures, but not the quality of the final result: all priors arrive at features that are equally predictive of actions (Sec. 7.1).

![](images/3a5470ef54d270e100a34289dde5982009d3f6b06c818a08d329a2ace2de97fa.webp)

Figure 7: LogME feature quality as percentage difference from <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> at each fraction (Setting B<sub>sim</sub>, eight tasks). A value of five means LogME for that prior is 5% higher than <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> (dashed green line at zero) at the same fraction. Ribbons show <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>±</mi><mn>1</mn></mrow><annotation encoding="application/x-tex">\pm 1</annotation></semantics></math> standard error across the eight tasks. We normalize because raw LogME drops sharply from 5% to 25% data due to a small-sample artifact of the LogME computation (see raw values in Fig. 13); normalizing to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> removes this artifact since we only compare across priors at the same sample size. CLD letters (computed on raw values) confirm all priors share group “a” at every fraction.

## 7.2 Action-Space Similarity After Fine-Tuning

Sec. 7.1 established convergence at the feature layer: fine-tuned observation encoders are equally predictive of actions across priors. We now examine convergence at the output layer, asking whether the post-fine-tuning predicted actions $A_{\text{post}}$ converge to the ground-truth actions $A_{\text{target}}$ in the target demonstration data. Quantitatively, we measure the per-observation $\ell_2$ distance (computed over random samples in the demonstration data; Fig. 8) and the per-observation cosine similarity (Fig. 8). The two metrics probe complementary aspects of the action discrepancy: $\ell_2$ captures both magnitude and directional errors, while cosine similarity is scale-invariant and isolates directional agreement. We also note that the per-prior sample size in these distributions is very large ($n{\approx}16000$ per prior per fraction), so Welch’s $t$-test with Bonferroni correction can detect extremely small mean differences. CLD letters here should therefore be interpreted as indicators of *any* detectable mean difference, not as indicators of practically significant separation.

The post-fine-tuning action predictions are broadly similar across priors under both metrics, with violin distributions that overlap substantially at every fraction. Under $\ell_2$ (Fig. 8), the Gaussian prior ($\mathcal{Z}$) consistently shows a slightly higher (worse) mean distance (${\sim}6.4$) than the non-Gaussian priors (${\sim}5.7$–$5.9$), with the absolute gap remaining below 0.8 at every data fraction. Under cosine similarity (Fig. 8), the four priors still have largely overlapping violins, with means within ${\sim}0.79$–$0.83$ at every fraction; again, $\mathcal{Z}$ is consistently slightly worse (lower cosine similarity). Note that this small open-loop gap in both metrics does not translate into closed-loop success rate differences (Fig. 4, except against $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ at 5%), suggesting it is within the noise tolerance of the downstream rollout evaluation. These action-space results confirm that post-fine-tuning predictions are similar across priors, consistent with the equal feature quality reported in Sec. 7.1.

![](images/d2c4ae3e57e7aedf4fb04d725f831f5056a662cccaf5d5961c8b9dc18ac21180.webp)

Figure 8: Action-space similarity after fine-tuning (Setting B<sub>sim</sub>, eight tasks). Violins show per-observation distances between predicted and ground-truth actions at each fraction, with CLD letters from Welch’s <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math>-test. **Top:** <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\ell_2</annotation></semantics></math> distance (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>). All four priors cluster within a narrow range (5.7–6.4), with the Gaussian consistently <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>0.5</mn></mrow><annotation encoding="application/x-tex">{\sim}0.5</annotation></semantics></math> higher than the non-Gaussian priors. **Bottom:** cosine similarity (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>). All four priors largely overlap at every fraction (means within <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>0.79</mn></mrow><annotation encoding="application/x-tex">{\sim}0.79</annotation></semantics></math>–<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.83</mn><annotation encoding="application/x-tex">0.83</annotation></semantics></math>). Note: per-prior sample sizes are very large (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>≈</mo><mn>16000</mn></mrow><annotation encoding="application/x-tex">n{\approx}16000</annotation></semantics></math>), so CLD letters here flag any detectable mean difference and may not reflect practical separation.

## 7.3 Representation Divergence Despite Similar Outputs

The preceding two analyses together characterize convergence *toward the target*: fine-tuned observation encoders produce features of indistinguishable quality for action prediction (Sec. 7.1), and their action predictions reach the ground truth with broadly comparable accuracy (Sec. 7.2). We now shift perspective and measure *divergence from the pretrained starting point*: how much do the model’s representations change during fine-tuning, and does the amount of change depend on the prior? If different priors induce different amounts of change, this would indicate that prior choices affect the optimization landscape yet admit multiple equally good solutions as judged by closed-loop performance. We quantify this also at two levels (action-space and embedding-space) using two complementary metrics: the per-observation $\ell_2$ distance between pre- and post-fine-tuning outputs (Fig. 9) and the corresponding per-observation cosine similarity (Fig. 10). Note that absolute $\ell_2$ values are not directly comparable across the two panels because the action and embedding spaces have different dimensionalities; cosine similarity is scale-free and enables direct comparison.

**Action-space change.** Across all priors, the post-fine-tuning actions remain close to their pretrained counterparts: both $\ell_2$ metrics ($\sim$2.5–2.9) and cosine similarity metrics ($\sim$0.92–0.95) span a narrow band (top figures of Fig. 9 and Fig. 10). The takeaway is that fine-tuning makes comparable adjustments to the action output across priors, though $A_{\text{pre}}$ shifts slightly less (smaller $\ell_2$ metrics and higher cosine similarity) from the pretrained starting point than the other priors.

**Embedding-space change.** In the observation embedding space ($E_{\text{post}}$ vs. $E_{\text{pre}}$), however, the priors diverge sharply, and the CLD analysis reveals statistically significant separation at every data fraction under both $\ell_2$ (Fig. 9 bottom) and cosine similarity (Fig. 10 bottom). The Gaussian prior shows the smallest change (CLD group “a”), meaning the encoder barely moves from its pretrained state. The learned prior $A_{\text{pre}}$, however, induces the largest restructuring (group “d”), roughly 2 to 2.5 times the Gaussian’s $\ell_2$ change and the largest drop in cosine similarity. The mixed priors $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ and $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ fall between these extremes, each occupying a distinct CLD group under both metrics.

**Practical significance.** The action-space distributions (Fig. 9 top) also show statistically distinct CLD groups, but their empirical distributions overlap almost entirely—the detected differences are too small to be practically meaningful. In contrast, the embedding-space separability corresponds to large, visually apparent gaps between the violin distributions, particularly at lower data fractions, and the same prior ranking holds under both $\ell_2$ and cosine metrics. We speculate one possible explanation for the large embedding-space changes: because the Gaussian was used during pretraining, fine-tuning with $\mathcal{Z}$ only shifts the target action distribution toward the fine-tuning task data while the prior remains unchanged. Fine-tuning with a pretrained action prior $A_{\text{pre}}$, in contrast, shifts both the prior and the target relative to the pretrained policy, forcing the encoder to compensate more. Mixed priors that combine noise with pretrained actions dilute this shift and produce intermediate encoder changes.

![](images/70e0559908d9f4af2e299a454a45c344f250437624eae2dfc5a5f33a2d3a7be4.webp)

Figure 9: How much does fine-tuning change the model’s internal representations? (Setting B<sub>sim</sub>, eight tasks.) Violins show per-observation <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\ell_2</annotation></semantics></math> distances with CLD letters from Welch’s <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math>-test at each fraction. **Top:** action change (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">post</mtext></msub><annotation encoding="application/x-tex">A_{\text{post}}</annotation></semantics></math> vs. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math>); all priors cluster within a narrow band (2.5–2.9). **Bottom:** encoder change (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>E</mi><mtext mathvariant="normal">post</mtext></msub><annotation encoding="application/x-tex">E_{\text{post}}</annotation></semantics></math> vs. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>E</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">E_{\text{pre}}</annotation></semantics></math>); the four priors show large, visually apparent separation between violin distributions at every fraction (unlike the action change above, where the four CLD groups arise from small mean differences within an otherwise largely overlapping band), with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> restructuring the encoder substantially (mean <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\ell_2</annotation></semantics></math> roughly 9–12 across fractions) while <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> moves much less (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>ℓ</mi><mn>2</mn></msub><mo>≈</mo><mn>5</mn></mrow><annotation encoding="application/x-tex">\ell_2 \approx 5</annotation></semantics></math>).

![](images/88097208da8f8a90eead7a1af8f768eac02c4c23d0a9555eb676c6d236a8d228.webp)

Figure 10: Representation change, cosine-similarity view (Setting B<sub>sim</sub>, eight tasks); companion to Fig. 9. Higher values indicate less directional rotation from the pretrained representation. **Top:** action change; all priors largely overlap (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">cos</mi><mo>&#8289;</mo></mrow><mo>≈</mo><mn>0.92</mn></mrow><annotation encoding="application/x-tex">\cos \approx 0.92</annotation></semantics></math>–<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.95</mn><annotation encoding="application/x-tex">0.95</annotation></semantics></math>). **Bottom:** encoder change; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> retains the highest similarity (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">cos</mi><mo>&#8289;</mo></mrow><mo>≈</mo><mn>0.84</mn></mrow><annotation encoding="application/x-tex">\cos \approx 0.84</annotation></semantics></math>) while <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> rotates the most (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">cos</mi><mo>&#8289;</mo></mrow><mo>≈</mo><mn>0.55</mn></mrow><annotation encoding="application/x-tex">\cos \approx 0.55</annotation></semantics></math>–<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0.64</mn><annotation encoding="application/x-tex">0.64</annotation></semantics></math>), with the mixed priors in between.

The prior thus governs how much the encoder restructures, but not the quality of the final result: all priors arrive at features that are equally predictive of actions (Sec. 7.1). This view resonates with previous loss landscape analyses \[19, 20\] on vision transfer learning, where different encoder configurations could lead to equivalent downstream performance. In our case, it is likely that the prior determines which local minimum the optimizer settles into, but these local minima are comparably effective downstream. Whether this divergence in encoder representations has other implications for transfer learning, beyond the downstream success rate we measure here, remains to be explored.

## 7.4 Encoder Training Matters More Than Prior Choice

The previous subsection shows that with respect to the pretrained policy, action-space changes after fine-tuning are relatively small (significant overlap in the violins), whereas the observation encoder restructures substantially across priors. This naturally raises the question: how much does encoder training quality matter relative to prior choice? If the encoder dominates and the prior is secondary, then degrading the encoder should hurt performance far more than changing the prior. We test this by reducing the observation encoder’s learning rate to $1/10$ of the action head’s, deliberately undertraining it while keeping all other hyperparameters identical.

In simulation, we run this ablation on the LBM 1.0 model with three representative priors—$\mathcal{Z}$ (Gaussian baseline), $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ (best-performing among our proposed priors), and Cocos (most recent external baseline)—across all eight Setting B<sub>sim</sub> tasks at 100% data (Fig. 11). Reducing the encoder learning rate consistently and significantly degrades performance across all three priors: success rates drop from the 56–59% range to the 41–43% range. Statistical tests confirm significant degradation for all three priors (reduced-LR variants share CLD group “b”; standard-LR variants share group “a”). Moreover, the magnitude of degradation is comparable across priors, which is exactly the expected result if the encoder, not the prior, is the dominant factor.

![](images/928f419043ff4e39e1b6828d7130ae78711079ca79ab5dc8c219965e88113d7d.webp)

Figure 11: Encoder learning rate ablation. **Top:** Setting <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>B</mi><mrow><mi mathvariant="normal">s</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">m</mi></mrow></msub><annotation encoding="application/x-tex">B_{\mathrm{sim}}</annotation></semantics></math> (eight tasks, 100% data, three representative priors). Reducing the encoder LR to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mi>/</mi><mn>10</mn></mrow><annotation encoding="application/x-tex">1/10</annotation></semantics></math> of the action head’s (lighter violins, “b”) degrades performance by 15–17% across all three priors, while the choice of prior has minimal effect within each LR group (both groups share a single CLD letter). **Bottom:** Setting B<sub>real</sub> (Gaussian prior, five tasks). Reducing the encoder LR to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mi>/</mi><mn>10</mn></mrow><annotation encoding="application/x-tex">1/10</annotation></semantics></math> drops both success rate and partial task progress (different CLD groups), a larger effect than any prior-related difference in this study.

On hardware (Setting B<sub>real</sub>), we validate this finding with the Gaussian prior across five tasks (Fig. 11). The standard encoder LR achieves 37% success rate, while the reduced $1/10$ LR drops to 28%, a statistically significant decrease (different CLD letters). This hardware result confirms the simulation finding: undertraining the encoder has a far larger impact on policy quality than any prior-related change we study.

Overall, observation-encoder training quality is the dominant factor in fine-tuning performance: within each encoder-LR regime, the choice of action-space prior makes no measurable difference, while changing the encoder’s learning rate shifts performance by an amount that exceeds any prior-related effect. This resonates with recent work on run-time monitoring \[51, 52\], which found that policy encoder embeddings carry rich information predictive of downstream task success. Our encoder-LR ablation supports the view that the quality of these embeddings is a critical lever for policy performance.

# 8 Discussion

## 8.1 Implications for Practitioners

In practice, the standard Gaussian prior is sufficient for fine-tuning LBMs with a flow-matching action head. Implementing learned priors adds engineering complexity with no measurable benefit. Our encoder-LR ablation (Sec. 7.4) suggests that the key factor appears to be not the prior itself but the quality of the pretrained representations: once the encoder is sufficiently well-pretrained, the encoder dominates the transport regardless of where the flow starts. On the other hand, in the from-scratch regime without pretrained models, learned priors may still be valuable, improving success rates even though differences could be statistically indistinguishable, as supported by both our results and prior work \[8, 9, 7, 10\].

## 8.2 Limitations

Our findings are established on three LBMs (LBM 1.0, $\pi_{0.5}$, and GR00T N1.5). The prior-independence finding holds consistently across all three, suggesting it is not an artifact of a particular model capacity or architecture. Nevertheless, we cannot rule out that much larger or smaller models, or models trained on special pretraining distributions, might behave differently. Similarly, our fine-tuning datasets are relatively small (20–400 demonstrations per task); whether the prior-independence finding persists under substantially larger or more diverse fine-tuning data remains open. Our proposed explanation, that the pretrained encoder dominates the action prior choices, is plausible at other scales but remains unverified. Although the metrics we use (LogME, per-observation $\ell_2$, and cosine similarity) are widely adopted in the transfer learning literature \[24, 19\], alternative metrics such as LEEP \[53\] or H-Score \[54\] could reveal additional aspects of how priors affect LBM fine-tuning that we have not explored.

## 8.3 Future Work

We point out three concrete research directions:

1.  **Where is the transition?** At 5% data in Setting B<sub>sim</sub> (approximately 20 demonstrations per task), $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ shows significant improvements over $\mathcal{Z}$. This hints at a regime where the prior begins to matter, but the boundary is not clearly characterized. Mapping this transition as a function of dataset size, task complexity, and model capacity would let practitioners decide when learned priors are worth the engineering cost.

2.  **Why do different priors yield divergent encoder representations of equal quality?** Our analysis shows that they do, but not why the loss landscape admits multiple equally good encoder configurations. Loss-landscape geometry, plasticity \[55\], and linear mode connectivity \[56\] are all plausible directions worth investigating.

3.  **Does encoder divergence have downstream consequences?** Different priors lead to structurally different encoders with indistinguishable nominal policy performance. Whether these solutions differ in robustness to distribution shift, continual-learning stability, or catastrophic forgetting is an open question with practical implications.

# 9 Conclusion

We presented a large-scale empirical study of non-Gaussian priors under LBM fine-tuning for visuomotor imitation learning. Across 100K+ cross-architecture simulation rollouts on 40+ tasks in two simulation platforms, and 1250 hardware rollouts, the evidence consistently points in the same direction: learned priors that help when training from scratch do not improve fine-tuning performance. Diagnostic analyses reveal that regardless of prior choice, fine-tuned encoders yield indistinguishable conditional action likelihoods, and the resulting policy outputs similar actions. However, their encoder representations diverge from the pretrained model and each other. An encoder-LR ablation further confirms that the observation encoder, not the prior, is the dominant factor. These findings corroborate that the standard Gaussian prior used in current LBM fine-tuning pipelines is a well-supported choice. More broadly, given these negative results, we hope to inspire the community to explore the underlying learning dynamics of large-scale visuomotor architectures, focusing on why certain components (such as the observation encoder) matter more than others and how that understanding can improve different aspects of downstream robot policy performance.

# Acknowledgment

The authors thank Paarth Shah, Eric Cousineau, Aykut Onol, and Katherine Liu for helpful discussions and feedback, and Patrick Tree Miller and all the robot teachers (Rudy Bravo, Emma Dixon, Fredy Navas, Christopher Rodriguez, Derick Seale) for assistance with the hardware experiments.

10

url@samestyle

## References

[1] C. Chi, Z. Xu, S. Feng, E. Cousineau, Y. Du, B. Burchfiel, R. Tedrake, and S. Song, “Diffusion policy: Visuomotor policy learning via action diffusion,” in *Proc. Robotics: Science and Systems (RSS)*, 2023.

[2] M. Reuss, M. Li, X. Jia, and R. Lioutikov, “Goal-conditioned imitation learning using score-based diffusion policies,” in *Proc. Robotics: Science and Systems (RSS)*, 2023.

[3] J. Barreiros, A. Beaulieu, A. Bhat, R. Cory, E. Cousineau, H. Dai, C.-H. Fang, K. Hashimoto, M. Z. Irshad, M. Itkina *et al.*, “A careful examination of large behavior models for multitask dexterous manipulation,” *Science Robotics*, 2026.

[4] Physical Intelligence, K. Black, N. Brown, J. Darpinian, K. Dhabalia, D. Driess, A. Esmail, M. Equi, C. Finn, N. Fusai, M. Y. Galliker, D. Ghosh, L. Groom, K. Hausman, B. Ichter, S. Jakubczak, T. Jones, L. Ke, D. LeBlanc, S. Levine, A. Li-Bell, M. Mothukuri, S. Nair, K. Pertsch, A. Z. Ren, L. X. Shi, L. Smith, J. T. Springenberg, K. Stachowicz, J. Tanner, Q. Vuong, H. Walke, A. Walling, H. Wang, L. Yu, and U. Zhilinsky, “$\pi_{0.5}$: A vision-language-action model with open-world generalization,” *arXiv:2504.16054*, 2025.

[5] J. Bjorck, F. Castañeda, N. Cherniadev, X. Da, R. Ding, L. Fan, Y. Fang, D. Fox, F. Hu, S. Huang *et al.*, “Gr00t n1: An open foundation model for generalist humanoid robots,” *arXiv:2503.14734*, 2025.

[6] Y. Lipman, R. T. Q. Chen, H. Ben-Hamu, M. Nickel, and M. Le, “Flow matching for generative modeling,” in *Proc. International Conference on Learning Representations (ICLR)*, 2023.

[7] J. Jia, G. Li, X. Chen, T. An, Y. Hu, J. Li, X. Guo, and J. Yang, “Action-to-action flow matching,” in *Proc. Robotics: Science and Systems (RSS)*, 2026.

[8] K. Chen, E. Lim, K. Lin, Y. Chen, and H. Soh, “Don’t start from scratch: Behavioral refinement via interpolant-based policy diffusion,” in *Proc. Robotics: Science and Systems (RSS)*, 2024.

[9] Z. Dong, Y. Liu, Y. Li, H. Zhao, and J. Hao, “Conditioning matters: Training diffusion policies is faster than you think,” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2026.

[10] J. Chang, R. Mei, W. Ke, and X. Xu, “Efficientflow: Efficient equivariant flow policy learning for embodied ai,” in *Proc. AAAI Conference on Artificial Intelligence (AAAI)*, 2026.

[11] B. Liu, Y. Zhu, C. Gao, Y. Feng, Q. Liu, Y. Zhu, and P. Stone, “LIBERO: Benchmarking knowledge transfer for lifelong robot learning,” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[12] T. Yu, D. Quillen, Z. He, R. Julian, K. Hausman, C. Finn, and S. Levine, “Meta-world: A benchmark and evaluation for multi-task and meta reinforcement learning,” in *Proc. Conference on Robot Learning (CoRL)*, 2020.

[13] A. Rajeswaran, V. Kumar, A. Gupta, G. Vezzani, J. Schulman, E. Todorov, and S. Levine, “Learning complex dexterous manipulation with deep reinforcement learning and demonstrations,” in *Proc. Robotics: Science and Systems (RSS)*, 2018.

[14] K. Black, N. Brown, D. Driess, A. Esmail, M. Equi, C. Finn, N. Fusai, L. Groom, K. Hausman, B. Ichter, S. Jakubczak, T. Jones, L. Ke, S. Levine, A. Li-Bell, M. Mothukuri, S. Nair, K. Pertsch, L. X. Shi, J. Tanner, Q. Vuong, A. Walling, H. Wang, and U. Zhilinsky, “$\pi_0$: A vision-language-action flow model for general robot control,” in *Proc. Robotics: Science and Systems (RSS)*, 2025.

[15] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2020.

[16] Y. Feng, J. Zheng, Z. Wang, D. Liu, J. Li, J. Pang, T. Wang, and X. Zhan, “Demystifying action space design for robotic manipulation policies,” in *Proc. International Conference on Learning Representations (ICLR)*, 2026.

[17] F. Lin, Y. Hu, P. Sheng, C. Wen, J. You, and Y. Gao, “Data scaling laws in imitation learning for robotic manipulation,” in *Proc. International Conference on Learning Representations (ICLR)*, 2025.

[18] F. Lin, K. Arora, J. Mercat, H. Nishimura, P. Shah, C. Xu, M. Zhang, M. Zolotas, M. Angeles, O. Pfannenstiehl, A. Beaulieu, and J. Barreiros, “A systematic study of data modalities and strategies for co-training large behavior models for robot manipulation,” in *Proc. Robotics: Science and Systems (RSS)*, 2026.

[19] J. Yosinski, J. Clune, Y. Bengio, and H. Lipson, “How transferable are features in deep neural networks?” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2014.

[20] K. He, R. Girshick, and P. Dollár, “Rethinking ImageNet pre-training,” in *Proc. International Conference on Computer Vision (ICCV)*, 2019.

[21] I. Radosavovic, T. Xiao, S. James, P. Abbeel, J. Malik, and T. Darrell, “Real-world robot learning with masked visual pre-training,” in *Proc. Conference on Robot Learning (CoRL)*, 2022.

[22] S. Nair, A. Rajeswaran, V. Kumar, C. Finn, and A. Gupta, “R3M: A universal visual representation for robot manipulation,” in *Proc. Conference on Robot Learning (CoRL)*, 2022.

[23] L. Wang, X. Chen, J. Zhao, and K. He, “Scaling proprioceptive-visual learning with heterogeneous pre-trained transformers,” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[24] K. You, Y. Liu, J. Wang, and M. Long, “LogME: Practical assessment of pre-trained models for transfer learning,” in *Proc. International Conference on Machine Learning (ICML)*, 2021.

[25] J. Kaplan, S. McCandlish, T. Henighan, T. B. Brown, B. Chess, R. Child, S. Gray, A. Radford, J. Wu, and D. Amodei, “Scaling laws for neural language models,” *arXiv:2001.08361*, 2020.

[26] R. Schaeffer, B. Miranda, and S. Koyejo, “Are emergent abilities of large language models a mirage?” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[27] L. Theis, A. van den Oord, and M. Bethge, “A note on the evaluation of generative models,” in *Proc. International Conference on Learning Representations (ICLR)*, 2016.

[28] C. Chiang, K.-H. Tu, J.-W. Liao, C.-F. Chou, and T.-W. Ke, “COT-FM: Cluster-wise optimal transport flow matching,” in *Proc. Conference on Computer Vision and Pattern Recognition (CVPR)*, 2026.

[29] E. Su, T. Westenbroek, A. Nagabandi, and A. Gupta, “RFS: Reinforcement learning with residual flow steering for dexterous manipulation,” in *Proc. International Conference on Learning Representations (ICLR)*, 2026.

[30] Z. Liu, M. Pan, Z. Wang, K. Zhu, H. Lu, H. Zhang, J. Wang, and Y. Shi, “Sample from what you see: Visuomotor policy learning via diffusion bridge with observation-embedded stochastic differential equation,” *arXiv:2512.07212*, 2025.

[31] K. Nguyen and M. N. Vu, “XFlowMP: Task-conditioned motion fields for generative robot planning with schrödinger bridges,” *arXiv:2512.00022*, 2025.

[32] A. Wagenmaker, M. Nakamoto, Y. Zhang, S. Park, W. Yagoub, A. Nagabandi, A. Gupta, and S. Levine, “Steering your diffusion policy with latent space reinforcement learning,” in *Proc. Conference on Robot Learning (CoRL)*, 2025.

[33] O. Patil, O. Biza, T. Weng, K. Schmeckpeper, W. Thomason, X. Zhang, R. Walters, N. Gopalan, S. Castro, and E. Rosen, “You’ve got a golden ticket: Improving generative robot policies with a single noise vector,” *arXiv:2603.15757*, 2026.

[34] H. Zhang, Y. Sun, and H. Xiong, “Goldenstart: Q-guided priors and entropy control for distilling flow policies,” in *Proc. International Conference on Learning Representations (ICLR)*, 2026.

[35] J. Li, Y. Cong, Y. Wang, H. Xia, S. Huang, Y. Zhang, N. Xu, and G. Dai, “STEP: Warm-started visuomotor policies with spatiotemporal consistency prediction,” *arXiv:2602.08245*, 2026.

[36] S. Jiang, X. Fang, N. Roy, T. Lozano-Pérez, L. P. Kaelbling, and S. Ancha, “Streaming flow policy: Simplifying diffusion/flow-matching policies by treating action trajectories as flow trajectories,” in *Proc. Conference on Robot Learning (CoRL)*, 2025.

[37] Z. Li, R. Yang, R. Chen, Z. Luo, and L. Chen, “ADPro: A test-time adaptive diffusion policy via manifold-constrained denoising and task-aware initialization for robotic manipulation,” *arXiv:2508.06266*, 2025.

[38] S. Odonchimed, T. Matsushima, S. Holk, Y. Iwasawa, and Y. Matsuo, “Retrieve-augmented generation for speeding up diffusion policy without additional training,” *arXiv:2507.21452*, 2025.

[39] J. Pari, N. M. M. Shafiullah, S. P. Arunachalam, and L. Pinto, “The surprising effectiveness of representation learning for visual imitation,” in *Proc. Robotics: Science and Systems (RSS)*, 2022.

[40] C. He, X. Liu, G. M. Sznaier Camps, J. Bruno, G. A. Sartoretti, and M. Schwager, “Demystifying robot diffusion policies: Action memorization and a simple lookup table alternative,” in *Proc. International Conference on Learning Representations (ICLR)*, 2026.

[41] K. Chen, C. Li, C. Tu, J. Pan, Y. Ma, W. Chen, Z. Zhou, X. Xu, S. James, C.-W. Fu, R. Xiong, P. Abbeel, Y.-H. Liu, and Q. Dou, “A retrieval-augmented framework enabling vlm spatial awareness for object-centric robot manipulation,” *Science Robotics*, 2026.

[42] D. Gao, B. Zhao, A. Lee, I. Chuang, H. Zhou, H. Wang, Z. Zhao, J. Zhang, and I. Soltani, “VITA: Vision-to-action flow matching policy,” in *Proc. International Conference on Learning Representations (ICLR)*, 2026.

[43] D. Snyder, A. J. Hancock, A. Badithela, E. Dixon, P. Miller, R. A. Ambrus, A. Majumdar, M. Itkina, and H. Nishimura, “Is your imitation learning policy better than mine? policy comparison with near-optimal stopping,” in *Proc. Robotics: Science and Systems (RSS)*, 2025.

[44] B. L. Welch, “The generalization of ‘Student’s’ problem when several different population variances are involved,” *Biometrika*, 1947.

[45] H.-P. Piepho, “An algorithm for a letter-based representation of all-pairwise comparisons,” *Journal of Computational and Graphical Statistics*, 2004.

[46] T. L. Lai, “Nearly optimal sequential tests of composite hypotheses,” *The Annals of Statistics*, 1988.

[47] H. Kress-Gazit, K. Hashimoto, N. Kuppuswamy, P. Shah, P. Horgan, G. Richardson, S. Feng, and B. Burchfiel, “Robot learning as an empirical science: Best practices for policy evaluation,” *arXiv:2409.09491*, 2024.

[48] R. Tedrake and the Drake Development Team, “Drake: Model-based design and verification for robotics,” <https://drake.mit.edu>, 2019.

[49] S. Nasiriany, S. Nasiriany, A. Maddukuri, and Y. Zhu, “RoboCasa365: A large-scale simulation framework for training and benchmarking generalist robots,” in *Proc. International Conference on Learning Representations (ICLR)*, 2026.

[50] E. Todorov, T. Erez, and Y. Tassa, “MuJoCo: A physics engine for model-based control,” in *Proc. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2012.

[51] C. Xu, T. K. Nguyen, E. Dixon, C. Rodriguez, P. Miller, R. Lee, P. Shah, R. A. Ambrus, H. Nishimura, and M. Itkina, “Can we detect failures without failure data? uncertainty-aware runtime failure detection for imitation learning policies,” in *Proc. Robotics: Science and Systems (RSS)*, 2025.

[52] Q. Gu, Y. Ju, S. Sun, I. Gilitschenski, H. Nishimura, M. Itkina, and F. Shkurti, “SAFE: Multitask failure detection for vision-language-action models,” in *Proc. Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[53] C. V. Nguyen, T. Hassner, M. Seeger, and C. Archambeau, “LEEP: A new measure to evaluate transferability of learned representations,” in *Proc. International Conference on Machine Learning (ICML)*, 2020.

[54] Y. Bao, Y. Li, S.-L. Huang, L. Zhang, L. Zheng, A. Zamir, and L. Guibas, “An information-theoretic approach to transferability in task transfer learning,” in *Proc. IEEE International Conference on Image Processing (ICIP)*, 2019.

[55] C. Lyle, Z. Zheng, E. Nikishin, B. Avila Pires, R. Pascanu, and W. Dabney, “Understanding plasticity in neural networks,” in *Proc. International Conference on Machine Learning (ICML)*, 2023.

[56] J. Frankle, G. K. Dziugaite, D. M. Roy, and M. Carbin, “Linear mode connectivity and the lottery ticket hypothesis,” in *Proc. International Conference on Machine Learning (ICML)*, 2020.

# 10 Prior Formulations

This appendix specifies, for each of the seven prior variants in Table 1, the exact sampling procedure used to draw the prior sample $a_0$ that the flow-matching velocity field transports to the target action during training and inference. A common convention applies to denoising budgets: if invoking $\pi_{\text{pre}}$ to denoise from a Gaussian to a clean action would take $N$ steps under its pretraining objective (DDPM for LBM 1.0, flow matching for $\pi_{0.5}$ and GR00T N1.5), then priors that invoke $\pi_{\text{pre}}$ to construct $a_0$ ($A_{\text{pre}}$, $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$, $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$) spend $N/2$ steps on prior construction and $N/2$ on the subsequent flow-matching transport. Priors that do not invoke $\pi_{\text{pre}}$ during sampling ($\mathcal{Z}$, Cocos, BRIDGER, Retrieval) use the full $N$ steps for transport. Concretely, $N{=}8$ for LBM 1.0, $N{=}10$ for $\pi_{0.5}$, and $N{=}4$ for GR00T N1.5. We select $\sigma_A{=}1$ and $\sigma_E{=}0.25$ for the main experiments; see Sec. 13.5 for the supporting grid search.

Following Sec. 3, $o$ denotes the conditioning observation and $e \in \mathbb{R}^{d_e}$ the observation embedding passed to the pretrained action head. For LBM 1.0, $e$ is the concatenated output of the CLIP ViT-B/16 vision encoder applied to each camera over the two-frame history ($d_e{=}6732$). For $\pi_{0.5}$, $e$ is the concatenation of the SigLIP visual tokens across cameras. For GR00T N1.5, $e$ is the 1536-dimensional EAGLE-VLM embedding (Qwen3-1.7B LLM + SigLIP-2 vision encoder with a learned projection) conditioning the DiT action head. $H$ denotes the action-horizon length and $d_a$ the per-timestep action dimensionality, so each action sample lies in $\mathbb{R}^{H\times d_a}$: $H{=}16$, $d_a{=}20$ for LBM 1.0; $H{=}50$, $d_a{=}12$ for $\pi_{0.5}$ on RoboCasa; and $H{=}16$, $d_a{=}12$ (effective; padded to a 32-dimensional action slot) for GR00T N1.5 on RoboCasa.

#### Gaussian, $\mathcal{Z}$.

$$\begin{equation}
a_0 \sim \mathcal{N}(0, I), \quad a_0 \in \mathbb{R}^{H\times d_a}.
\end{equation}$$ No auxiliary training.

#### Pretrained-model actions, $A_{\text{pre}}$.

$a_0$ is produced by denoising a Gaussian sample through a frozen copy of the pretrained policy for $N/2$ steps, $$\begin{equation}
a_0 \;=\; \pi_{\text{pre}}\bigl(z \mid e;\, N/2\bigr), \qquad z\sim\mathcal{N}(0,I),
\end{equation}$$ where $\pi_{\text{pre}}(\cdot \mid e; K)$ denotes running the pretrained denoiser from $z$ for $K$ steps conditioned on $e$, under its pretraining objective (DDPM for LBM 1.0, flow matching for $\pi_{0.5}$ and GR00T N1.5). No auxiliary training.

#### Perturbed pretrained-model actions, $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$.

$$\begin{equation}
a_0 \;=\; \pi_{\text{pre}}\bigl(z \mid e;\, N/2\bigr) + \sigma_A\,\tilde z, \qquad z, \tilde z \sim \mathcal{N}(0,I),
\end{equation}$$ with $\sigma_A{=}1$ (selected from the noise-scale ablation of Fig. 19). No auxiliary training.

#### Perturbed-embedding prior, $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$.

Noise is injected into the observation embedding before $\pi_{\text{pre}}$ denoises, $$\begin{equation}
\tilde e = e + \sigma_E\,\xi,\ \ \xi\sim\mathcal{N}(0,I); \quad
a_0 = \pi_{\text{pre}}\bigl(z \mid \tilde e;\, N/2\bigr),
\end{equation}$$ with $\sigma_E{=}0.25$ (selected from Fig. 19). No auxiliary training.

#### Cocos \[9\].

An auxiliary encoder–decoder $F_\phi$ is trained to reconstruct $e$ through an action-space bottleneck of dimension $H\cdot d_a$; its bottleneck activation is then used as the mean of a Gaussian prior in the action space, $$\begin{equation}
a_0 \sim \mathcal{N}\!\bigl(\alpha\, F_\phi(e),\ \beta^2 I\bigr), \quad \alpha{=}1, \ \beta{=}1.
\end{equation}$$ $F_\phi$ is a single-layer Transformer autoencoder (hidden dimension 384, 6 attention heads) whose decoder output matches $e$. Before policy fine-tuning, we collect 1000 steps of $(e, a)$ pairs under the frozen pretrained policy (2000 for Setting B<sub>real</sub>), then train $F_\phi$ for 100 epochs with a negative cosine-similarity reconstruction loss (Adam, learning rate $3{\times}10^{-4}$, batch size 256). $F_\phi$ is frozen thereafter. The original Cocos paper uses $\beta{=}0.2$; that value collapsed the prior too tightly around its mean to remain useful under policy fine-tuning, so we report $\beta{=}1$, which was reliable in preliminary sweeps. Additionally, we noted that the original paper kept the policy encoder frozen during training, but the frozen encoder led to ${\sim}0\%$ success rate on the LBM Eval benchmark. We hence keep the policy encoder trainable when training the policy action head, and note that this is a usage difference from the original paper.

#### BRIDGER \[8\].

A CVAE maps a Gaussian latent to an action prior, conditioned on the observation embedding: $$\begin{equation}
z \sim \mathcal{N}(0, I), \quad a_0 \;=\; D_\psi(z, e) + \sigma\,\eta,\ \ \eta\sim\mathcal{N}(0,I),
\end{equation}$$ with $\sigma{=}0.5$ and latent dimension 64. Encoder and decoder are 3-layer MLPs (hidden dimension 512, ELU activations). Auxiliary training mirrors Cocos: 1000 frozen-policy collection steps (2000 for Setting B<sub>real</sub>), followed by 200 epochs of CVAE training (Adam, learning rate $10^{-3}$, batch size 256, ELBO with reconstruction MSE and KL weight annealed linearly from 0 to $\beta_{\text{KL}}{=}0.5$). The CVAE is frozen thereafter. The original BRIDGER paper reports $\sigma{=}0$ and $\beta_{\text{KL}}{=}0.01$; in our fine-tuning regime those values collapsed the decoder onto a narrow slice of the demonstration manifold, so we report the values above, identified in preliminary sweeps. BRIDGER’s CVAE training was also unstable on the Setting B<sub>real</sub> datasets: NaN losses required restarting with a different random seed to obtain a usable prior.

#### Retrieval, $k$-NN.

Before policy fine-tuning, we collect 1000 steps of $(e_i, a_i)$ pairs under the frozen pretrained policy (2000 for Setting B<sub>real</sub>) and store them as a retrieval bank. At every training and inference step, given a query embedding $e$, we compute $$\begin{equation}
\mathcal{I}_k(e) \;=\; \operatorname*{arg\,top}\text{-}k\ \bigl\{-\lVert e - e_i\rVert_2\bigr\}, \quad
a_0 \;=\; \frac{1}{k}\sum_{i\in\mathcal{I}_k(e)} a_i + \sigma\,\eta,
\end{equation}$$ with $k{=}3$, $\sigma{=}0.5$, and $\eta\sim\mathcal{N}(0,I)$. The bank is built once at the end of warm-up and then frozen; distances are in the same embedding space $e$ that conditions the pretrained action head.

# 11 Statistical Testing Details

This appendix expands on the condensed stats description in Sec. 5.

**STEP for binary outcomes.** Sequential Testing for Efficient Policy Comparison (STEP) \[43\] provides strict error control with adaptive stopping for success/failure comparisons. Because STEP’s false-positive rate is guaranteed to stay below a specific value (e.g., 0.05) at *any* stopping time (“anytime-valid” error control), we can monitor the test as rollouts accumulate and stop as soon as the result is decisive, without inflating the false-positive rate.

**Lai fallback at large $n$.** At per-method sample sizes above ${\sim}600$, STEP’s per-comparison computation becomes heavy; we fall back to the Lai sequential test \[46\], which is near-optimal asymptotically for the same hypothesis class. The fallback is used for the per-task CLD plots in Sec. 13.8 where $n$ accumulates across tasks.

**Welch’s $t$-test for continuous outcomes.** For continuous metrics (per-observation $\ell_2$ distance and cosine similarity in Sec. 7) we use Welch’s $t$-test \[44\]. The per-method sample sizes in our experiments (typically ${\geq}10000$) allow tight central-limit-theorem approximation for the sample mean.

**Compact letter display (CLD) \[45\].** CLD assigns one or more letters to each method such that two methods *share at least one letter if and only if* their pairwise difference is not significant at the corrected level. Letters are typically ordered by mean performance (earlier letters = better) unless false negatives occur between some pairs. For example, a four-method CLD of “a,” “ab,” “b,” “c” means the first and third differ significantly, the second is indistinguishable from the first and third, and the fourth is strictly worse than all others.

# 12 Implementation Details

All fine-tuning runs use a single AWS `p5.48xlarge` node with up to 8${\times}$NVIDIA H100 80 GB GPUs.

## 12.1 Fine-Tuning Hyperparameters: LBM 1.0 Backbone

Settings A, B<sub>sim</sub>, B<sub>real</sub>, and their ablations (B<sub>FP</sub>, A$'$, noise $\sigma$, encoder LR) all fine-tune the same pretrained LBM 1.0 policy \[3\] (${\sim}560$M parameters: CLIP ViT-B/16 vision encoder, DiT action head with depth 10, embed dim 768, 12 heads). Table 3 lists the hyperparameters held identical across all prior variants; per the controlled comparison protocol of Sec. 5, only the prior differs.

| **Hyperparameter** | **Value** |
|:---|:---|
| Optimizer | AdamW ($\beta_1{=}0.95$, $\beta_2{=}0.999$, $\epsilon{=}10^{-8}$) |
| Weight decay | $10^{-6}$ |
| Peak learning rate | $2\times 10^{-5}$ |
| LR schedule | Cosine decay with 50-step linear warmup |
| Trainable parameters | Full model (CLIP ViT-B/16 encoder + DiT action head), with encoder LR multiplier $1.0$ ($0.1$ in the encoder-LR ablation) |
| Global batch size | 304 (38 per GPU $\times$ 8 GPUs) |
| Gradient accumulation | 1 |
| EMA | enabled (inverse-gamma $1.0$, power $0.75$, max decay $0.9999$) |
| Action horizon $H$ | 16 (first 8 executed before replanning) |
| Observation history | 2 frames |
| Fine-tuning steps (Setting B<sub>sim</sub>, 100%) | 3000 |
| Fine-tuning steps (Setting B<sub>sim</sub>, 5/25/50/75%) | 500 / 1000 / 1500 / 2500 |
| Fine-tuning steps (Setting A, stage 1 + 2) | 1500 (on 50% data) + 3000 (on 100% data) |
| Fine-tuning steps (Setting B<sub>real</sub>) | 30000 |
| Denoising steps at inference | 8 total (4 via frozen copy for $A_{\text{pre}}$ construction, 4 via the fine-tuned action expert) |
| Aux-model data collection (Cocos, BRIDGER, Retrieval) | 1000 steps of frozen-policy $(e, a)$ collection (2000 for Setting B<sub>real</sub>) |

The Gaussian baseline $\mathcal{Z}$ keeps LBM 1.0’s DDPM pretraining objective; all non-Gaussian priors use flow matching. Setting B<sub>FP</sub> (Fig. 14) re-runs the Gaussian under flow matching to confirm that this objective choice does not confound the comparison.

## 12.2 Fine-Tuning Hyperparameters: $\pi_{0.5}$ Backbone

Setting C fine-tunes the public $\pi_{0.5}$ checkpoint \[4\] (${\sim}3$B parameters: SigLIP vision encoder, Gemma 2B VLM, Gemma 300M action expert). Hyperparameters follow the official `openpi` release and are reproduced in Table 4 for completeness.

| **Hyperparameter** | **Value** |
|:---|:---|
| Optimizer | AdamW ($\beta_1{=}0.9$, $\beta_2{=}0.95$, $\epsilon{=}10^{-8}$) |
| Weight decay | $10^{-10}$ |
| Peak learning rate | $2.5\times 10^{-5}$ |
| LR schedule | Cosine decay to $2.5\times 10^{-6}$ with 100-step linear warmup |
| Gradient clipping | $\lVert g\rVert_2 \le 1.0$ |
| Trainable parameters | Full model (SigLIP vision encoder + Gemma 2B VLM + Gemma 300M action expert) |
| Global batch size | 64 (8 per GPU $\times$ 8 GPUs) |
| Gradient accumulation | 1 |
| Precision | bfloat16 |
| Action horizon $H$ | 50 |
| Observation history | 1 frame |
| Fine-tuning steps | 4000 |
| Denoising steps at inference | 10 total (5 via frozen copy for $A_{\text{pre}}$ construction, 5 via the fine-tuned action expert) |

## 12.3 Fine-Tuning Hyperparameters: GR00T N1.5 Backbone

Setting C’s GR00T N1.5 runs fine-tune the public GR00T N1.5 3B checkpoint \[5\] (EAGLE vision-language backbone with Qwen3-1.7B LLM and SigLIP-2 vision encoder, flow-matching DiT action head; ${\sim}3.7$B total parameters). Following the official GR00T N1.5 release, we freeze the EAGLE backbone and update only the action-head projector and the DiT; Table 5 lists the hyperparameters.

| **Hyperparameter** | **Value** |
|:---|:---|
| Optimizer | AdamW ($\beta_1{=}0.95$, $\beta_2{=}0.999$, $\epsilon{=}10^{-8}$) |
| Weight decay | $10^{-5}$ |
| Peak learning rate | $3\times 10^{-5}$ |
| LR schedule | Cosine decay with 200-step linear warmup (5% of 4000 steps) |
| Gradient clipping | $\lVert g\rVert_2 \le 1.0$ |
| Trainable parameters | Action-head projector + DiT (EAGLE backbone frozen) |
| Global batch size | 128 (64 per GPU $\times$ 2 GPUs) |
| Gradient accumulation | 1 |
| Precision | bfloat16 (with tf32 matmul accumulators) |
| Action horizon $H$ | 16 |
| Observation history | 1 frame |
| Fine-tuning steps | 4000 |
| Denoising steps at inference | 4 total (2 via frozen copy for $A_{\text{pre}}$ construction, 2 via the fine-tuned action expert) |

## 12.4 Tasks and Demonstration Counts

Table 6 lists the eight LBM Eval tasks used in Settings A and B<sub>sim</sub>, with full names as in the LBM 1.0 paper \[3\]. Setting A uses only the five-task Kitchen-K subset. All eight tasks were unseen during LBM 1.0 pretraining: the five Kitchen-K tasks come from a new scenario, while the three Breakfast/Shelf/DryingRack tasks are unseen-variant tasks whose scenarios (but not the tasks themselves) appeared during pretraining. The three unseen-variant tasks form the “easier” group of Fig. 12, and the five Kitchen-K tasks the “harder” group.

| **Short name** | **Full name** | **Scenario** | **\# demos** |
|:---|:---|:---|---:|
| *Easier group (three tasks, used in Setting B<sub>sim</sub> only)* |  |  |  |
| PutMug | PutMugInCenterOfTable | Breakfast (B) | 294 |
| PlaceAvocado | PlaceAvocadoFromBowlIntoBin | Shelf (S) | 196 |
| PutSpatula | PutSpatulaOnPlateFromUtensilCrock | DryingRack (D) | 196 |
| *Harder group (five tasks, used in Settings A and B)* |  |  |  |
| DumpVeg | DumpVegetablesFromSmallToLargeContainer | Kitchen (K) | 392 |
| PutContainer | PutContainersOnPlate | Kitchen (K) | 392 |
| PutFruit | PutFruitInLargeContainerAndCoverWithPlate | Kitchen (K) | 392 |
| SeparateFruit | SeparateFruitsVegetablesIntoContainers | Kitchen (K) | 392 |
| TurnContainer | TurnLargeContainerUpsideDown | Kitchen (K) | 392 |

Table 7 lists the five hardware tasks used in Setting B<sub>real</sub>. *BikeRotorInstall* and *ClearKitchenCounter* are adapted from LBM 1.0 \[3\]; the remaining three (*FoodBank*, *GatheringIngredientsForCookies*, *BusBin*) are new long-horizon bimanual tasks (kitchen preparation and sorting) introduced in this work.

| **Task name** | **One-line description** | **\# demos** |
|:---|:---|---:|
| FoodBank | Pack the food box with at least one of each type of food item on the table | 354 |
| GatheringIngredientsForCookies | Gather the ingredients for making cookies | 199 |
| BusBin | Place plates and silverware into the separate bus bin, and place compost and recycling into the correct bins | 202 |
| ClearKitchenCounter \[3\] | Place tools into a tray, clean a cutting board with a sponge, and sweep the remaining waste into a trash bin | 305 |
| BikeRotorInstall \[3\] | Seat a rotor on a bicycle wheel, place a lockring, and tighten it at least one revolution with a tool | 533 |

For Setting C, we use all 34 RoboCasa \[49\] tasks (18 atomic, 16 composite) as released; demonstration counts and per-task descriptions follow the RoboCasa paper and we do not reproduce them here.

# 13 Additional Experimental Results

## 13.1 Setting B$_{\text{sim}}$: Easier vs. Harder Task Breakdown

The eight tasks in Setting B<sub>sim</sub> were all unseen during LBM 1.0 pretraining but vary in difficulty. Fig. 12 splits them into the three easier tasks (higher baseline success rates) and the five harder Kitchen-K tasks; the prior-independence finding holds within each group.

![](images/e4e8f008f7c418c20b17ff2796ed419e1ed05b3ad6e25d0d490448421b640a67.webp)

Figure 12: Setting B<sub>sim</sub>: easier (top, three tasks) vs. harder (bottom, five tasks) breakdown.

## 13.2 Raw LogME Scores

Fig. 13 shows the raw (unnormalized) LogME scores across data fractions. The sharp drop from 5% to 25% data is a small-sample artifact of the LogME computation (not necessarily a real change in feature quality). CLD letters are identical to those in Fig. 7 since both are computed from the same raw values.

![](images/6dffd977f02cb226e9cfd3bbcb22a640b75da0d059a6cc522e2f068afd63da06.webp)

Figure 13: Raw LogME scores across data fractions (Setting B<sub>sim</sub>, eight tasks). Each violin shows the distribution of scores across tasks. The sharp drop from 5% to 25% is a small-sample artifact of the LogME computation, not necessarily a real change in feature quality. All priors share CLD group “a” at every fraction.

## 13.3 Setting B<sub>FP</sub>: Flow-Matching-Pretrained Baseline

In the main experiments, the Gaussian baseline keeps LBM 1.0’s DDPM pretraining objective while the non-Gaussian priors use flow matching (Sec. 5). To rule out that this objective mismatch confounds our results, Setting B<sub>FP</sub> retrains all seven methods—including the Gaussian—under flow matching end-to-end on the five Kitchen-K tasks at 100% data. Fig. 14 shows that the conclusion is unchanged: no prior significantly outperforms the others. The three diagnostic analyses of Sec. 7 carry over to this regime and are reported in Sec. 13.4 ().

![](images/62b9e67284d9a64e7416fbf48c11b1390a5f0ddfefc02dbb7b836e55265ebeec.webp)

Figure 14: Setting B<sub>FP</sub>: all methods, including Gaussian, use the flow-matching objective in both pretraining and fine-tuning (five tasks).

## 13.4 Setting B<sub>FP</sub>: Diagnostic Analyses

We re-run the three analyses of Sec. 7 (LogME feature quality, action-space similarity, and representation divergence) on Setting B<sub>FP</sub> rollouts, where every method uses flow matching end-to-end, to confirm the diagnostic picture is not driven by the objective mismatch in Setting B. Only the 100% data fraction is available, so each prior contributes a single per-observation distribution per metric; violins are therefore laid out horizontally along the prior axis and the two representation-change panels shown side by side. Distance conventions follow Sec. 7: un-normalized action coordinates for action-space metrics, the observation embedding $e$ for embedding-space metrics.

**Feature quality (LogME).** Fig. 15 reports LogME averaged across the five tasks. All four priors share CLD group “a” with means within a ${\sim}0.02$ band, matching Sec. 7.1: the fine-tuned encoder is equally predictive of target actions regardless of prior.

![](images/a41cec39adeebee6763c418639a392fc206552434fbbf3c237a53f09ee36c91c.webp)

Figure 15: LogME feature quality in Setting B<sub>FP</sub> (five tasks, 100% data). Each violin shows the distribution of scores across tasks. All four priors are indistinguishable.

**Action-space similarity after fine-tuning.** Fig. 16 shows $\|A_{\text{post}}-A_{\text{target}}\|_2$ and the corresponding cosine similarity across priors. As in Setting B (Fig. 8), the four priors largely overlap: post-fine-tuning action predictions are comparably accurate.

![](images/3af05ec2dd2dd9f506ef918210aa973f560c679e60683d6c4387b4e174bf9eb4.webp)

Figure 16: Action-space similarity in Setting B<sub>FP</sub> (five tasks, 100% data). **Top:** <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="postfix">∥</mo><msub><mi>A</mi><mtext mathvariant="normal">post</mtext></msub><mo>−</mo><msub><mi>A</mi><mtext mathvariant="normal">target</mtext></msub><msub><mo stretchy="false" form="postfix">∥</mo><mn>2</mn></msub></mrow><annotation encoding="application/x-tex">\|A_{\text{post}}-A_{\text{target}}\|_2</annotation></semantics></math>. **Bottom:** <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">cos</mi><mo>&#8289;</mo></mrow><mo stretchy="false" form="prefix">(</mo><msub><mi>A</mi><mtext mathvariant="normal">post</mtext></msub><mo>,</mo><msub><mi>A</mi><mtext mathvariant="normal">target</mtext></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">\cos(A_{\text{post}}, A_{\text{target}})</annotation></semantics></math>. Violins show per-observation distributions with CLD letters from Welch’s <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math>-test.

**Representation divergence from the pretrained starting point.** Fig. 17 shows the $\ell_2$ action change $\|A_{\text{post}}-A_{\text{pre}}\|_2$ alongside the encoder change $\|E_{\text{post}}-E_{\text{pre}}\|_2$, with the cosine view in Fig. 18. The pattern of Sec. 7.3 is preserved: action-space changes largely overlap while embedding-space changes are separated more, with $\mathcal{Z}$ moving the encoder least and $A_{\text{pre}}$ the most. Since every method now trains under flow matching, the encoder-representation divergence is driven by the prior rather than by the pretraining objective.

![](images/8540bd101b3a9bacb7415a81b6abd25507b65ab0afef6981b5c5d3990f39d8a8.webp)

Figure 17: Representation change in Setting B<sub>FP</sub> (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\ell_2</annotation></semantics></math> view, five tasks, 100% data). **Top:** action change <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="postfix">∥</mo><msub><mi>A</mi><mtext mathvariant="normal">post</mtext></msub><mo>−</mo><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><msub><mo stretchy="false" form="postfix">∥</mo><mn>2</mn></msub></mrow><annotation encoding="application/x-tex">\|A_{\text{post}}-A_{\text{pre}}\|_2</annotation></semantics></math>; all priors cluster within a narrow band. **Bottom:** encoder change <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false" form="postfix">∥</mo><msub><mi>E</mi><mtext mathvariant="normal">post</mtext></msub><mo>−</mo><msub><mi>E</mi><mtext mathvariant="normal">pre</mtext></msub><msub><mo stretchy="false" form="postfix">∥</mo><mn>2</mn></msub></mrow><annotation encoding="application/x-tex">\|E_{\text{post}}-E_{\text{pre}}\|_2</annotation></semantics></math>; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> restructures the encoder most and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math> the least, with the mixed priors in between.

![](images/caf0347d6078d1636c426326d6cfb98b9057d14df4180c1bcfc9e036a206e756.webp)

Figure 18: Representation change in Setting B<sub>FP</sub>, cosine-similarity view (companion to Fig. 17). Higher values indicate less directional rotation from the pretrained representation.

## 13.5 Setting B<sub>FP</sub>: Noise Ablation

The noise scales $\sigma_A$ and $\sigma_E$ in the mixed priors $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ and $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ trade off informativeness (low scale, prior dominates) against coverage (high scale, closer to Gaussian). We run this ablation under Setting B<sub>FP</sub> so that every variant shares the flow-matching objective. Fig. 19 sweeps both scales over $\{0.25, 0.5, 1.0\}$. The $E_{\text{pre}}$ variants are robust across scales; the $A_{\text{pre}}$ variants degrade at higher noise, suggesting that action-space jitter is more disruptive than embedding-space jitter. Based on this grid search we select $\sigma_A{=}1$ for $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$ and $\sigma_E{=}0.25$ for $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ in the main experiments.

We also tried a learned observation-dependent noise scale $\sigma(o)$ parameterized as a small network, but this approach overfit severely: $\sigma(o)$ collapsed toward zero, driving training loss down while degrading rollout performance. We therefore use a fixed $\sigma$ throughout.

![](images/13eb42675d31801373ef663e8fa7d4139984e2e2a18e08e066d462f33b701213.webp)

Figure 19: Noise ablation (Setting B<sub>FP</sub>, five tasks). Performance is robust to noise scale for <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>E</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">E_{\text{pre}}</annotation></semantics></math> variants; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> variants degrade with higher noise.

## 13.6 Setting B<sub>real</sub>: Hardware Prior-Selection Pilot

Before the full hardware evaluation (Sec. 6.3), we ran a pilot to choose a single representative learned prior among our three proposed action- and embedding-space variants. We compared $A_{\text{pre}}$, $A_{\text{pre}}{+}\sigma_A\mathcal{Z}$, and $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ on 3 of the 5 hardware tasks with 25 rollouts per method per task (75 per method, 225 total). Fig. 20 shows all three fall in CLD group “a” on partial-progress (69%, 74%, and 76% respectively) and on binary success (31/75, 36/75, 40/75). We carry $E_{\text{pre}}{+}\sigma_E\mathcal{Z}$ forward to the full 5-method evaluation on the strength of its numerical lead, alongside $\mathcal{Z}$ and the three external baselines (Cocos, BRIDGER, Retrieval).

![](images/bc36755d18f4e64b4c865d851ab46c820fbaf20cdac629ed71a4b9c449ceffb9.webp)

Figure 20: Setting B<sub>real</sub> prior-selection pilot (three tasks, 25 rollouts per method). **Left:** success rate. **Right:** partial task progress. All three priors are statistically tied on both metrics.

## 13.7 Setting C: Zero-Shot Prior Quality

In Setting C (Sec. 6.4), $A_{\text{pre}}$ and Retrieval both underperform the Gaussian, which could suggest they are poor priors. We rule this out in Fig. 21: across both task splits, zero-shot $\pi_{0.5}$ actions remain measurably closer to the target than the Gaussian, by a factor of ${\sim}3\times$.

![](images/3c6c4ece30ac7428eac71d87f056415f4210748f7d39ffd572e298cd7b14db38.webp)

Figure 21: Zero-shot prior-to-target distance for <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>0.5</mn></msub><annotation encoding="application/x-tex">\pi_{0.5}</annotation></semantics></math> on RoboCasa. Violins show the distribution of per-step prior-to-target <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ℓ</mi><mn>2</mn></msub><annotation encoding="application/x-tex">\ell_2</annotation></semantics></math> distances pooled across tasks (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>=</mo><mn>18</mn></mrow><annotation encoding="application/x-tex">n{=}18</annotation></semantics></math> atomic, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>n</mi><mo>=</mo><mn>16</mn></mrow><annotation encoding="application/x-tex">n{=}16</annotation></semantics></math> composite); dots mark the mean and CLD letters are from Welch’s <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>t</mi><annotation encoding="application/x-tex">t</annotation></semantics></math>-test. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> remains substantially closer to the target than the Gaussian on both splits.

## 13.8 Per-Task CLD Breakdowns

The main text reports success rates averaged across tasks within each setting. Here we break those averages down per task for the two LBM 1.0 settings, with CLD letters computed independently within each task. Fig. 22 shows Setting B<sub>sim</sub> at 100% data across all eight tasks, ordered easier (three seen-scenario tasks) to harder (five Kitchen-K tasks); Fig. 23 shows Setting B<sub>real</sub> across the five hardware tasks, with partial task progress printed under each task name. The Gaussian $\mathcal{Z}$ sits in CLD group “a” or “ab” on every task in both settings, so it remains statistically indistinguishable from every other prior at the task level.

![](images/11b0db3a36b7f45883432f72baf9ff5921008be957300eb41dee6226efeae019.webp)

Figure 22: Setting B<sub>sim</sub> per-task success rates at 100% data (LBM 1.0, eight tasks, 200 rollouts per method–task). CLD letters are assigned independently within each task. The vertical dotted line separates the 3 easier tasks (left) from the 5 harder Kitchen-K tasks (right).

![](images/2690ad17f41fb1330a2eccb4a685c4d457902adb63aeb8edb48838b03e3f8ad7.webp)

Figure 23: Setting B<sub>real</sub> per-task performance (LBM 1.0 on hardware, five tasks, 50 A/B-test rollouts per method–task). **Top:** success rate violins with CLD letters computed within each task. **Bottom:** partial-task-progress violins with Welch CLD.

## 13.9 Zero-Shot Prior Rollouts

To complement Fig. 1, Fig. 24 shows rollouts of all seven prior variants side by side on the DumpVeg task: columns are priors in the order of Table 1, rows are fixed time steps of the 20 s rollout (${\sim}1, 5, 9, 13, 15, 19$ s). To probe how closely each prior already aligns with the target task before any prior-based fine-tuning, we replace the policy’s predicted action at every step with a sample drawn directly from the prior.

![](images/33a5e97d96dc367d2b1c8afee5fd18306fe2a21ae6b56a2767ebe4e514f7c31f.webp)

Figure 24: Zero-shot rollouts of all seven priors on DumpVeg (columns: priors as in Table 1; rows: progression over a 20 s rollout). Colored dots show both arms’ predicted end-effector positions over the action chunk horizon (color gradient indicates temporal ordering). Frames without visible dots occur when predicted positions project outside the camera’s field of view (e.g., <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math> at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>9</mn></mrow><annotation encoding="application/x-tex">{\sim}9</annotation></semantics></math>–<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>19</mn><annotation encoding="application/x-tex">19</annotation></semantics></math> s, where arms moved off-screen after task progress) or cluster into a single indistinguishable point due to near-stationary predictions (e.g., Cocos at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo>∼</mo><mn>5</mn></mrow><annotation encoding="application/x-tex">{\sim}5</annotation></semantics></math> s). The Gaussian baseline (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="script">𝒵</mi><annotation encoding="application/x-tex">\mathcal{Z}</annotation></semantics></math>) is erratic throughout, as expected from pure noise. Several learned priors (e.g., <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>A</mi><mtext mathvariant="normal">pre</mtext></msub><annotation encoding="application/x-tex">A_{\text{pre}}</annotation></semantics></math>, Cocos, Retrieval) occasionally produce rollouts that make legitimate task progress; the rest sit between these extremes.

[^1]: Its CVAE training was unstable on both simulation and hardware datasets (NaN losses, requiring restarts with different random seeds until stable); despite this instability, stable runs of BRIDGER were included in the evaluation.
