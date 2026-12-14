---
id: physical_intelligence:rl-scaling-generalist-robot-policy-improvement
title: Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement
source_url: https://arxiv.org/abs/2611.06905v1
source_sha256: 59496f36251bd9f056655a7d6a3a7dfa67b05e4c494152ef3cc61286937a5bf8
arxiv_id: 2611.06905
arxiv_version: v1
arxiv_eprint_sha256: c848ed74110646afb95c37532ec292dcd30124da80eb3c2b2fea6ce6103a38ef
arxiv_main_tex: main_ICLR.tex
---
# Reinforcement Learning Enables Scaling Generalist Robot Policy Improvement

Michal Korniak$^{1,*}$Marco Bagatella$^{1,2,*}$Ralf Römer$^{3,*}$ Michal Nauman$^{4,5}$Yarden As$^{1}$Pranav Vignesh$^{6}$Manan Agarwal$^{6}$ Leander Diaz-Bone$^{1,2}$Piotr Zalewski$^{5}$Mikołaj Czarnecki$^{4}$ Lenart Treven$^{1}$Shashwat Saxena$^{6}$Sreyas Venkataraman$^{6}$ Sarvesh Patil$^{6}$Zhiyuan Zhou$^{7}$Daniel Marta$^{1}$ Oier Mees$^{1, 8, \dagger}$Nur Muhammad Mahi Shafiullah$^{7,\dagger}$Carmelo Sferrazza$^{7, \dagger}$ Bhavya Sukhija$^{1, \dagger}$Angela P. Schoellig$^{3, \dagger}$Andreas Krause$^{1,\dagger}$ Max Simchowitz$^{6, 9, \ddagger}$Andrew Wagenmaker$^{7, 10, \ddagger}$\
\
$^{1}$ETH Zurich $^{2}$MPI for Intelligent Systems, Tübingen $^{3}$Technical University of Munich\
$^{4}$University of Warsaw $^{5}$Nomagic $^{6}$Carnegie Mellon University $^{7}$UC Berkeley\
$^{8}$Microsoft $^{9}$Amazon FAR $^{10}$Physical Intelligence\
\
$^{*}$Co-First Authors, order by coin flip $^{\dagger}$Co-Principal Investigators $^{\ddagger}$Lead Principal Investigators\
\
Project page: <https://lasgroup.github.io/generalist-improvement>\
Repository: <https://github.com/lasgroup/generalist-improvement>

**Abstract**

The introduction of generalist robot policies has enabled a single, large model to learn to perform a variety of tasks from a vast pre-training corpus. While these models often exhibit powerful zero-shot generalization capabilities, they typically require an adaptation phase to achieve sufficient performance in deployment. Iterated self-improvement via reinforcement learning (RL) has demonstrated promise in enabling this adaptation, yet such approaches have been largely explored in *single-task* settings – where the goal is to simply improve on a narrow deployment task – which lies in stark contrast to the *multi-task* capabilities of the base policy. In this work we ask whether generalist robot policies are capable of multi-task, *generalist improvement in deployment* – targeting many diverse tasks simultaneously – and what algorithmic recipe enables this. To answer this question, we first develop a set of structured evaluations to test generalist improvement capabilities, and systematically evaluate algorithmic and practical design choices regarding value estimation, policy extraction and resource allocation. We show that not only can generalist policies be improved online across diverse tasks, but that the right recipe can enable *generalization* and increase performance on tasks not considered during online training. We characterize when this generalization occurs and show that both the training task distribution and the use of value-based RL are critical. To the best of our knowledge, this is <span style="color: black">among</span> the first evidence for online generalist improvement for robot foundation models.

# 1 Introduction

r0.38 ![](images/d0a8eea882923843f9fec9ef7050a896109d9961d1f0c42d152716326c558bd2.webp)

Generalist robot policies, particularly Vision-Language-Action Models (VLAs), have shown promise in enabling general-purpose robotic capabilities, allowing a single policy to be deployed across diverse tasks \[5, 47, 4, 19\]. However, despite encoding diverse task-solving behaviors, such policies often lack sufficient reliability for robust deployment, and a degree of adaptation is typically necessary for effective performance \[28, 24, 59\]. While enabling this adaptation through human supervision is often prohibitively expensive, autonomous adaptation through reinforcement learning (RL) has emerged as a promising approach to scale policy improvement, enabling robots to learn from their own experience in deployment \[23\]. Yet, such autonomous improvement is typically limited to narrow *single-task* settings. <span style="color: black">As such, while these approaches enable generalist policies to improve, they may also specialize this improvement to the particular deployment task considered, and achieving improved performance on additional tasks of interest generally requires further online interaction and fine-tuning.</span>

A generalist policy, however, can produce a wide range of behaviors across diverse tasks, even if these behaviors may be far from optimal. Ideally we might hope that, by deploying on a diverse range of tasks, we could improve the performance of the policy *across all tasks simultaneously* – boosting its performance not just on a single deployment task, but on the entire distribution of tasks of interest. <span style="color: black">In particular, we might hope to enable truly *generalist improvement*: improvement on both the diverse set of tasks we deploy on, as well as *generalization* beyond these deployment tasks and improved performance on future novel deployment settings.</span> This motivates the central question we consider in this work: ***how can we leverage interaction across a diverse set of tasks to enable online generalist improvement of generalist policies?*** That is, can a careful adaptation phase over multiple tasks enable both (i) improvement across these tasks simultaneously, and (ii) generalization beyond them, improving performance on tasks not encountered during post-training?

In this paper, we undertake a systematic study to **quantify generalist policy improvement** across different axes of generalization. We show that appropriate recipes, when instantiated carefully, can enable not only generalist policy improvement across a diverse set of training tasks, but also **task-generalization** – improvement on tasks not seen during training. Further, we show that this improvement *scales* with the number and diversity of tasks trained on, as we showcase in Figure 1. <span style="color: black">Our results suggest that moving beyond the single-task paradigm is not only possible but also *crucial* for achieving broader, generalist improvement.</span>

We isolate the **essential algorithmic ingredients** that enable multi-task learning and generalization.

Specifically, we compare three families of learning approaches:

- ***Direct Policy Adaptation***, which directly improves the policy via filtered supervised fine-tuning on successful trajectories \[54, 75, 56\].

- ***Critic-Guided Test-Time Refinement***, which uses test-time optimization against a learned state-action critic to improve actions. Here, we focus on Best-of-N sampling  \[44, 18\] with respect to that critic’s induced action ranking as a representative recipe.

- ***Critic-Guided Policy Extraction***, which updates a policy so as to maximize the value the critic assigns to the actions produced. Here, we adopt off-policy generative policy optimization \[52\] as a representative recipe, while also ablating alternative approaches such as combining FSFT and BoN sampling, or using AWR-inspired policy updates \[53\].

<span style="color: black">Overall, while all three approaches enable some degree of generalization given a sufficient diversity in training tasks, we find that *critic-guided methods enable a substantially greater degree of task generalization than direct policy adaptation alone*. In particular, we show that critic-guided methods afford generalization both across training scenes, and, perhaps more surprisingly, across object types. Furthermore, we find that critic-guided policy extraction (OGPO) significantly outperforms test-time refinement (BoN), while also exhibiting similar scaling trends with training task diversity. This finding further points to *critic-learning* as the key component that enables generalist robotic policy improvement as task diversity scales. </span>

<span style="color: black">In addition to investigating algorithmic choices, we also systematically evaluate the **training task distribution** necessary for achieving such generalist improvement. We show that both the number of distinct training tasks, as well as the type of diversity exhibited in these training tasks, is critical to achieving generalist improvement. In particular, we find that a high degree of diversity in the required solution strategies within the training task distribution is crucial to learning generalizable task-solving behaviors.</span>

<span style="color: black">We believe these results illustrate a path forward for efficient online improvement of generalist robot policies. Rather than expensive single-task improvement on each deployment task of interest, our results show that, by amortizing this cost across a diverse set of tasks, one can enable generalist improvement, achieving improved performance on future deployment tasks of interest without paying the cost of additional online fine-tuning.</span>

# 2 Related Work

**VLA post-training.** Diffusion and flow-matching provide expressive generative policy classes that, when trained through behavior cloning at sufficient scale and diversity, can form the basis of generalist policies \[26, 8, 57\]. Recent <span style="color: black">RL fine-tuning</span> methods directly optimize such policies \[55, 50, 65, 52, 32\], but scaling them to large VLAs remains challenging. Existing VLA post-training therefore often relies on simpler, readily scalable methods. One family directly updates the policy using high-quality experience, including filtered supervised fine-tuning \[56, 70\], conditioned behavior cloning \[23\], and soft variants that weight demonstrations by estimated value \[53, 63\]. A complementary family leaves the policy unchanged and instead uses learned value functions for test-time action selection, such as Best-of-N \[44, 11\]<span style="color: black">, or by learning residual policies to modify the output action \[2, 13, 67\] or steer the pre-trained policy’s denoising process \[65\].</span> We likewise focus on simple, scalable techniques, demonstrating (cf. Section 4) that they can achieve competitive performance. <span style="color: black">While these existing approaches to VLA post-training have demonstrated performance gains \[73, 22, 2, 42, 31, 7, 12, 20, 39, 64\], they are limited, primarily, to improvement on single, individual tasks \[69, 49, 19, 68\].</span> In contrast, we study joint post-training across increasingly broad task distributions and ask whether the resulting policy also improves on tasks outside the training distribution.

**Multi-task generalization.** A separate literature studies how robotic performance scales with the diversity of training tasks. Prior work considers multi-task scaling without foundation-model policies \[46\], while meta-reinforcement learning instead develops algorithms that *learn to rapidly adapt* to unseen tasks (rather than to directly transfer a fixed policy to new tasks, the setting we consider), traditionally with relatively small policies \[14, 16, 72\]. More recent work extends this perspective to VLA policies through behavior cloning \[3\]. Other works study generalization arising from scaling behavior cloning during pretraining \[74, 15\] or post-training \[34, 35\]. Here we focus on self-improvement via reinforcement learning. Perhaps closest to our setting is \[37\], who compare generalization of offline <span style="color: black">SFT from expert demonstrations</span> with on-policy reinforcement-learning algorithms such as PPO \[60\] and GRPO \[61\]. Our study differs in two important ways. <span style="color: black">First, \[37\] utilize a single fixed distribution over training environments for all experiments; in contrast, a primary contribution of our work is quantifying which training distributions are necessary to induce generalization. Second, while we consider standard online RL fine-tuning procedures commonly used for VLAs, and study which such fine-tuning procedures enable generalization, this work compares non-RL approaches (SFT on expert demonstrations) to on-policy RL. While \[37\] show that RL fine-tuning can enable greater generalization than SFT, our work provides informative guidance as to which design decisions are key to enabling this in practice. We note as well that multi-task generalization in post-training</span> has been long studied in LLM post-training. We refer to Appendix A where we draw parallels to this work.

# 3 Problem Setting and Experimental Methodology

## 3.1 Problem Setting: Generalist Improvement of Generalist Policies

We model our environment as a contextual Markov decision process $\mathcal{M}=(\mathcal{S}, \mathcal{A}, \mathcal{C}, P, R, \mu_0, \gamma)$, where $\mathcal{S}$ and $\mathcal{A}$ are continuous state and action spaces, $\mathcal{C}$ is a space of contexts encoding different tasks[^1], $P: \mathcal{S \times A \times C} \to \Delta(\mathcal{S})$ is a stochastic transition function, $R: \mathcal{S} \times \mathcal{A} \times \mathcal{C} \to [R_{\min}, R_{\max}]$ is a context-conditional reward function specifying each task, $\mu_0: \mathcal{C} \to \Delta(\mathcal{S})$ is an initial distribution and $\gamma \in [0, 1)$ is a discount factor. We model a generalist agent as a context-conditional policy $\pi: \mathcal{S} \times \mathcal{C} \to \Delta(\mathcal{A})$[^2], and evaluate its <span style="color: black">expected return</span> from a state-action pair $(s,a)$ and task $c$ according to its Q-function: $$\begin{equation}
    \textstyle Q^\pi(s,a,c) = \mathbb{E}_{P,\pi,c} \left[\sum_{t \geq 0} \gamma^t R(s_t, a_t,  c) \mid s_0 = s, a_0 = a\right],  \;\;
\end{equation}$$ where above, $\mathbb{E}_{P,\pi,c}$ denotes expectation with respect to $a_t \sim \pi(\cdot \,|\,s_t, c)\;\text{and}\; s_{t+1} \sim P(\cdot\,|\,s_t, a_t,c)$. We denote $V^\pi(s,c)=\mathbb{E}_{a \sim \pi(\cdot\,|\,s,c)}[Q^\pi(s,a,c)]$.

<span style="color: black">In this work, we are interested in enabling improvement on tasks from some test distribution $\rho_\mathrm{test} \in \Delta(\mathcal{C})$, which may or may not correspond to the training distribution. We refer to this setting as **generalist improvement of generalist policies** (or **generalist improvement** for brevity).</span> Given a task distribution $\rho_\mathrm{test}$, the objective of generalist improvement of generalist policies is to update $\pi$ so as to maximize: $$\begin{equation}
   \textstyle  J(\pi; \rho_{\mathrm{test}}) = \mathbb{E}_{c \sim \rho_\mathrm{test}, s_0 \sim \mu_0(c)} \left[V^{\pi}(s_0, c)\right] .
\end{equation}$$

**Generalist improvement protocol.** = -1 In this work we assume we are given some initial generalist policy $\pigen$, achieving non-zero but imperfect zero-shot success across tasks, and <span style="color: black">that we</span> can interact online with a set of training tasks drawn from a distribution $\rhotrain$. <span style="color: black">As stated, our goal is to learn</span> a fine-tuned policy $\pift$ that maximizes $J(\pift; \rhotest)$. Crucially, $\rhotest$ need not coincide with $\rhotrain$<span style="color: black">, in which case the policy must generalize</span> to tasks it was not trained on. At the same time, these two distributions need to be related (see Figure 3), as generalization to arbitrary tasks is in practice unrealistic (see Appendix C.1,  \[71\] and  \[40\]). For simplicity, we will assume that $\rhotrain$ is supported on a finite set of tasks $[c_1,\ldots,c_{N_{\mathrm{task}}}]$. We consider interaction with the training tasks through repeated iterations $m = 1, \ldots, M$, each involving online interaction and training. For each iteration $m$, we first collect $K$ episodes $\tau_{1,1:K},\dots,\tau_{N_{\mathrm{task}},1:K}$ from each training task $[c_1,\dots,c_{N_{\mathrm{task}}}]$, with the policy frozen, and then update the policy given the newly collected experience. This protocol approaches traditional, single-task online RL by choosing $\rho_{\mathrm{train}}=\rho_{\mathrm{test}}$ and setting $K =1$, and tends towards multi-task offline RL \[12\] when a single iteration is applied ($M=1$, $K \gg 1$) and $\rho_\mathrm{train}$ has larger support. To simulate realistic fleet-level robot deployments, we choose a moderately large $K$ and $M$, discussed in Section C.3. We visualize the protocol in Figure 2.

Figure 2: **Generalist improvement and evaluation.** **(1)** A generalist policy collects <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>K</mi><annotation encoding="application/x-tex">K</annotation></semantics></math> rollouts <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>τ</mi><mrow><mi>n</mi><mo>,</mo><mi>k</mi></mrow></msub><annotation encoding="application/x-tex">\tau_{n,k}</annotation></semantics></math> across training tasks <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>c</mi><mi>n</mi></msub><mo>∼</mo><msub><mi>ρ</mi><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi></mrow></msub></mrow><annotation encoding="application/x-tex">c_n\sim\rho_{\mathrm{train}}</annotation></semantics></math>. **(2)** Task-specific experience is pooled in a shared replay buffer and used to enact <span style="color: black">one of three families of methods</span>: direct policy adaptation updates the policy <span style="color: black">according to success labels</span>, critic-guided refinement learns critics for action ranking<span style="color: black">, and critic-guided policy extraction learns critics and updates the policy towards actions with high critic values.</span> This process is iterated <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>M</mi><annotation encoding="application/x-tex">M</annotation></semantics></math> times. **(3)** Evaluation is carried out over training tasks (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>c</mi><mo>∼</mo><msub><mi>ρ</mi><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi><mi mathvariant="normal">a</mi><mi mathvariant="normal">i</mi><mi mathvariant="normal">n</mi></mrow></msub></mrow><annotation encoding="application/x-tex">c\sim\rho_{\mathrm{train}}</annotation></semantics></math>), as well as on unseen test tasks (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>c</mi><mo>∼</mo><msub><mi>ρ</mi><mrow><mi mathvariant="normal">t</mi><mi mathvariant="normal">e</mi><mi mathvariant="normal">s</mi><mi mathvariant="normal">t</mi></mrow></msub></mrow><annotation encoding="application/x-tex">c\sim\rho_{\mathrm{test}}</annotation></semantics></math>) to test generalization.

## 3.2 Mechanisms for Generalist Improvement

In this work, we aim to understand what algorithmic approaches enable generalist improvement. We distinguish between two complementary and independent mechanisms for policy improvement: *direct policy adaptation*, which updates the parameters of the robot policy alone, and *critic-guided refinement*, which instead learns a value function to “grade” robot actions. <span style="color: black">We consider approaches that isolate each of these components (FSFT, BoN), in order to determine which mechanism drives generalist improvement, as well as representative approaches that combine both (in particular, we primarily consider OGPO). We emphasize that the focus of this work is not primarily developing novel algorithms, but rather understanding whether existing techniques for policy learning can enable generalist improvement. We therefore focus on existing paradigmatic approaches. We defer specific implementation details of the algorithms described below to Appendix D.2.</span>

**Direct policy adaptation.** As a representative and scalable approach to direct policy adaptation, we consider weighted supervised learning. At each iteration, we sample a batch of state-action-task tuples from the buffer, and define a weighting function $w: \mathcal{S \times A \times C} \to \mathbb{R}$ in order to minimize a weighted negative log-likelihood under the policy: $$\begin{equation}
    \mathcal{L}_\text{DPA}(\theta) = -\,\mathbb{E}_{(s,a,c)\sim\mathcal{D}} \big[ w(s,a,c)\log \pi_\theta(a|s,c)\big],
\end{equation}$$ for policy parameters $\theta$. When an explicit likelihood is not available, a tractable lower bound can be adopted (e.g., the flow matching loss in the case of modern VLAs \[24\]). The simplest instantiation of this mechanism is referred to as %-BC \[6\] or filtered supervised fine-tuning \[75\], which <span style="color: black">sets</span> $w(s_t,a_t,c)=\mathbf{1}_{G(s_t,a_t,c)>G_{\min}}$ where $G(s_t,a_t,c)=\sum_{t' \geq t} R(s_{t'}, a_{t'}, c)$ is the empirical return, and $G_{\min}$ a threshold. This mechanism implements a form of policy improvement \[56\] while isolating the policy update mechanism and conveniently remaining as close as possible to a purely supervised objective. <span style="color: black">We thus adopt FSFT as our paradigmatic approach for direct policy adaptation; we nevertheless also consider approaches that set $w(s,a,c)$ based on a learned value function in Section 4.4.3.</span>

**Critic-guided <span style="color: black">test-time</span> refinement.** Orthogonally to direct policy adaptation, improvement can also occur through utilizing a learned value function. We consider training a parametric state-action critic $Q_\psi$ to estimate the state-action value function expressed in Equation 1. While many approaches for value estimation exist (and are ablated in Section 4.4.2), we find that training $Q_\psi$ together with a state value function $V_\eta$ through the following standard temporal difference (TD) learning update performs reliably: $$\begin{align}

    \textstyle \mathcal{L}_{Q}(\psi) & = \mathbb{E}_{(s,a,r,s',c) \sim \mathcal{D}} \Big[ \big(Q_\psi(s,a,c) - (r + \gamma V_\eta(s',c))\big)^2 \Big] \quad \text{and} \quad \\ 

    \textstyle \mathcal{L}_V(\eta) &= \mathbb{E}_{(s,a,c) \sim \mathcal{D}} \Big[ \big(Q_\psi(s,a,c) - V_\eta(s,c)\big)^2 \Big].
\end{align}$$ <span style="color: black">We refer to</span> Section 4.4.2 for ablations of our critic-learning objective (e.g., Monte Carlo returns and distributional critics). As our goal is to understand the mechanisms that enable generalist improvement, we wish to isolate the contribution of policy adaptation from critic refinement. To achieve this, we build on a long line of works on test-time action selection \[27\] that guide the policy via Best-of-N (BoN) sampling \[44\]. In particular, we keep the policy parameters frozen and re-rank sampled actions at test-time according to their estimated values. That is, for a task $c$ and the current state $s_t$ in a rollout, we draw $N$ action candidates $\{a_t^i\}_{i=1}^{N} \sim \pi_\theta(s_t, c)$, score them and execute action chunk $a_t^{i^\star}$ with $$\begin{equation}

    i^\star = \arg \max_i Q_{\mathrm{targ}}(s_t, a_t^i, c).
\end{equation}$$ <span style="color: black">where $Q_{\mathrm{targ}}$ is a target critic network \[33\] derived from $Q_{\psi}$ (see Section D.2 for details). This allows online</span> experience to influence behavior through action selection while preserving the policy parameters inherited from pre-training; moreover, <span style="color: black">despite its simplicity, we found this recipe to perform reliably in practice (see Section 4).</span>

<span style="color: black"> **Critic-guided policy extraction.** Lastly, we consider a third approach to policy improvement: updating the base policy so as to maximize the value the learned critic assigns to its actions \[53, 33\]. Formally, rather than simply using the critic to select actions from the base policy as in Equation 6, we *train* the policy to produce actions with large critic values, for example, maximizing an objective of the form: $$\begin{equation}
    \mathcal{L}_{\mathrm{CPE}}(\theta) = \mathbb{E}_{(s,c) \sim \mathcal{D}} \mathbb{E}_{a \sim \pi_\theta(\cdot \mid s, c)}[Q_{\mathrm{targ}}(s,a)].
\end{equation}$$ As a representative recipe, we focus on off-policy generative policy optimization \[52\]. Specifically, OGPO is targeted at generative control policies \[8, 48\], such as flow-policies \[4\], which produce actions via a sequence of denoising steps. OGPO alternates between training a critic on observed transitions, using an update similar to Equation 4, and updating the generative control policy $\pi_\theta$ to maximize (Equation 7), applying a PPO-like update \[60\] to the action generation process to shift its generated actions towards higher critic values (see Appendix B for a detailed description). </span>

<span style="color: black"> In addition to OGPO, we ablate against two other approaches to critic-guided policy extraction: (i) FSFT+BoN, which adapts the policy with $\mathcal{L}_\mathrm{DPA}$ and filters action at test-time according to a critic trained with $\mathcal{L}_\mathrm{Q/V}$, and (ii) flow-based advantage-weighted regression \[53\], where we use critic-derived estimates of the advantage function to reweight the supervised learning loss following Equation 3. We evaluate each in Section 4.4.3 and provide full details in Appendices B and D. </span>

## 3.3 Experimental Setup

Our experiments are designed to answer the following core questions:

- **Q1:** As the diversity of training tasks increases, how effective are the <span style="color: black">three</span> representative recipes (direct policy adaptation, critic-guided <span style="color: black">test-time</span> refinement <span style="color: black">and critic-guided policy extraction</span>) at driving self-improvement on the tasks they are exposed to?

- **Q2:** To what extent and at which scale does either mechanism generalize to unseen tasks?

- <span style="color: black">**Q3:** What is the nature of the observed generalization, and in which cases is it most effective?</span>

- **<span style="color: black">Q4:</span>** Which specific algorithmic design choices drive learning within and beyond the training task distribution, i.e., enable generalist improvement?

To answer these questions, we design a post-training and evaluation protocol centered on directly controlling the training and test task distributions $\rho_\mathrm{train}$ and $\rho_\mathrm{test}$ introduced in Section 3.1.

Figure 3: **Objects and scenes in `MolmoSpaces`**. Left: 4 tasks covering two objects, each with two scenes. Center: unseen scenes of the training objects. Right: examples of unseen objects.

**Training environments.** To answer Q1 and Q2, we consider training distributions that differ in both the number of distinct tasks and their diversity. We base our evaluation on the `MolmoSpaces` \[29\] benchmark, which gives precise control over task diversity. We focus on the `pick` suite, which instructs the agent to grasp and lift various objects in different domestic environments. This benchmark exposes 18 task objects and 55-56 scenes per object (e.g., the “fork" object spans 56 distinct scenes)<span style="color: black">; we visualize examples in Figure 3. This enables task variation along multiple axes: scene variation, which is primarily visual in nature, and object variation, which generally alters the grasping strategy necessary to successfully solve the task.</span> In our main evaluation (Figure 4), we consider training task distributions over growing numbers of tasks, from $1$ to <span style="color: black">$144$</span>, spanning different objects and scenes. Each set of tasks is procedurally selected to be a superset of smaller sets, while maintaining the same non-zero average performance of the base policy over tasks (${\approx}30\%$). This ensures that larger sets of tasks are at least as diverse as smaller ones, as they cannot include fewer objects and scenes. Additional evaluations, e.g., in Figure 6, ablate the diversity in the set of training tasks, which may only vary in terms of scenes, or also in terms of objects. We additionally evaluate on the popular `LIBERO` \[36\] manipulation suite, for which tasks are sampled from the `LIBERO-90` subset.

**Evaluation tasks.** To address Q1, we evaluate policy performance with respect to the training task distribution ($\rho_\mathrm{test} = \rho_\mathrm{train}$). To address Q2, we largely leverage `MolmoSpaces`’s structured task diversity, varying task novelty across both the axes of task objects and scenes, described above and depicted in Figure 3. Similarly, we evaluate both training and unseen tasks in `LIBERO` to assess generalization capability when task diversity cannot be easily controlled. For a full description of task sets in `MolmoSpaces` we refer to Appendix D.1. In all experiments, we report the final mean success rate over three training seeds and 95% bootstrap CIs; see Appendix E for training curves.

**Base model, critic architecture, and policy improvement protocol.** Across experiments, we use the $\pi_{0.5}$ VLA \[24\] as the base <span style="color: black">generalist policy $\pigen$</span>, in its `droid` and `libero` checkpoints for `MolmoSpaces` and `LIBERO`, respectively. Method-specific hyperparameters are optimized individually, and main results are stated for the best-performing hyperparameters for each approach. We briefly recap them here, and present detailed allocation studies and ablations justifying these decisions in Section 4.4 and Appendix C. We implement our critic networks as BroNet \[45\] residual MLPs whose input is the concatenation of the $\pi_{0.5}$ prefix representation, mean-pooled over the prefix token sequence, the proprioceptive state, and the flattened action chunk. We use an ensemble of  $Q$ and $V$-heads and aggregate them by taking the minimum \[17\], both when forming the TD target in Equation 4 and when scoring candidate actions at inference time via Equation 6. In each experiment, we apply $M = 10$ iterations of policy improvement, collecting $K = 20$ episodes per task per epoch<span style="color: black">; we find that task performance does not improve much for larger $K$ and $M$, as we report in Appendix C.3.</span> <span style="color: black">For direct policy adaptation,</span> we fine-tune policies for $100$ gradient steps in single-task settings, and $500$ gradient steps in multi-task settings due to greater data scale and variability. <span style="color: black">In the case of critic-guided test-time refinement, </span>the critic MLPs, being both smaller and trained from scratch, are trained with $100\times$ gradient steps (reaching convergence, and roughly matching the training cost of policy adaptation). <span style="color: black">We found methods relying on critic-guided policy extraction to prefer a different allocation of gradient steps (fewer critic updates with off-policy targets, and more policy updates, as detailed in Appendix D.3).</span>

<span style="color: black">We ensure reproducibility by open-sourcing our full pipeline at this [repository](https://github.com/lasgroup/generalist-improvement).</span>

# 4 Generalist Improvement Scales With Task Diversity

![](images/d0707d68bfefd54acfc324c191d7b0dc5d0f0566a20747f7b9044289b7af80a6.webp)

Figure 4: **Value-based generalist improvement generalizes beyond the training tasks.** Final success rate on training tasks (left) and held-out tasks (center and right, unseen scenes and objects) in `MolmoSpaces` as the number of distinct training tasks increases (x-axis). BoN <span style="color: black">and OGPO</span> display stronger generalization. We report the mean and 95% stratified bootstrap CIs across three seeds.

We seek to answer our <span style="color: black">four</span> core questions about generalist policy improvement. Our analysis centers on Figure 4, in which each point corresponds to a training split of $k$ objects with $k$ scenes each, evaluated on its own training tasks (left)<span style="color: black">, on eight unseen scenes of each of its $k$ training objects (center), and on a fixed set of six unseen objects with eight scenes each (right).</span> Appendix D.1 lists every split in full.

## 4.1 Q1: Can we enable generalist improvement on training tasks?

r0.39 ![](images/bb4fc8e7d43032b5b2c8ecdbdf1c4f6bdcb96b380988097bc03da845d5d19478.webp)

The left panel of Figure 4 evaluates to what extent post-training can improve performance on the tasks sampled from the training task distribution. For <span style="color: black">FSFT, BoN and OGPO</span>, we observe that success rate increases with respect to the base policy, and generalist improvement succeeds. We find <span style="color: black">OGPO and BoN</span> to be generally more effective than FSFT in the single-task setting, where <span style="color: black">they lead by $+53$ pp and $+26$ pp, respectively</span>. As the number of training tasks increases, we find that in the multi-task setting <span style="color: black">OGPO and BoN</span> outperform FSFT by <span style="color: black">$+43$–$50$ pp and $+15$–$21$ pp, respectively.</span> Neither of the recipes displays fully convincing cross-task expertise: while potentially overfitting to a specific task, the average performance of single-task experts <span style="color: black">(represented as the leftmost point on these curves)</span> <span style="color: black">slightly</span> exceeds that of multi-task policies. We observe similar trends on training tasks for `LIBERO`, in which the performance gap with respect to single-task experts is perhaps more marked – see Appendix C.1. <span style="color: black">We note, however, that generalist improvement nevertheless holds a computational edge over post-training single-task experts, as we display in Figure 5: with a matched data collection budget, a single BoN post-training run over 16 tasks requires $2.9\times$ fewer gradient steps than 16 single-task runs to achieve similar multi-task performance improvements. Thus, even on in-distribution training tasks, generalist improvement enables more efficient improvement than single-task training.</span>

## 4.2 Q2: Do we see generalization beyond training tasks?

=-1A different pattern emerges when, instead of measuring performance on the tasks we train on, we turn to evaluating success rate on unseen tasks in `MolmoSpaces`. In this setting, we find, to the best of our knowledge, <span style="color: black">one of</span> the first examples of generalization in VLA RL post-training at this scale. As shown in Figure 4 (center and right), single-task post-training <span style="color: black">leads to forgetting on unseen objects, and yields at most modest gains on unseen scenes –</span> while we can improve on the task we train on, performance <span style="color: black">often</span> degrades on others.

r0.66 ![](images/46d1e4a1ddddfdb866147054455bd49bf2294b1136798e46595adabebbfb3ed3.webp)

However, as we increase the number of training tasks, <span style="color: black">critic-based recipes (OGPO and BoN) exhibit</span> a transition from forgetting to generalization. Specifically, we observe performance gains over the base policy of up to <span style="color: black">$+58$ pp</span> for tasks where the object remains consistent but the scene changes from the training task, and <span style="color: black">$+39$ pp</span> for tasks where the object also changes. This indicates that <span style="color: black">OGPO and </span>BoN can even handle different objects altogether (e.g., picking up a knife after training only on other items, such as ladles, pots, and cups<span style="color: black">, as we further analyze in the next section).</span> More generally, these results highlight that post-training VLAs on sufficiently diverse tasks can yield improvements *beyond* the training distribution. <span style="color: black">Indeed, this generalization *scales with the number of training tasks* – the more tasks we train on, the greater the generalization benefit – as long as the correct algorithmic approach is applied.</span> In particular, this improvement is much more pronounced for <span style="color: black">OGPO and</span> BoN than FSFT, demonstrating that critic-guided <span style="color: black">policy extraction or</span> refinement is critical for enabling generalization. <span style="color: black">Together, this suggests that an effective recipe for generalist improvement is to (i) apply critic-based policy improvement while (ii) scaling the number of tasks we RL post-train on.</span> We additionally evaluate generalization in `LIBERO` in Appendix C.1, in which we find that this benchmark presents a much greater challenge in terms of generalization, as inter-task variability is extreme: in this case, similar patterns occur, but only in terms of forgetting.

## 4.3 <span style="color: black">Q3: What Is the Nature of the Observed Generalization?</span> 

<span style="color: black"> We next carefully analyze which training task splits are most critical for enabling generalization, and which types of generalization we might expect a given set of training tasks to induce. </span>

<span style="color: black">**Scaling training objects is critical for generalist improvement.**</span> We first isolate the two axes – scene and object – of task diversity. In Figure 4 they grow together: a split with $k^2$ tasks contains $k$ objects with $k$ scenes each. In this experiment, we instead vary the number of scenes of a single object, and separately the number of objects with one scene each. Both are evaluated on eight unseen objects, and on eight unseen scenes of the object whose scenes the first sweep scales (details and results for all recipes in Appendix C.2). As shown in Figure 6, we observe <span style="color: black">earlier</span> generalization to new scenes by training on more diverse scenes, and greater generalization to new objects by training on more diverse objects. The two are not symmetric: scaling objects enables the post-trained policy to surpass the base policy on both unseen objects and scenes, whereas scaling scenes <span style="color: black">hardly</span> exceeds it on unseen objects, even with 16 scenes. This <span style="color: black">suggests</span> that, to achieve generalization to novel manipulation strategies (e.g., the grasp mechanics <span style="color: black">required to handle</span> a new object), it is necessary to train on tasks <span style="color: black">involving diverse</span> manipulation strategies, <span style="color: black">while robustness over the scene layout and appearance is easier to achieve.</span>

![](images/4b8888a951b6e98168d010bc3f1fa2fa6d51389d11446e301ea2c6dd7759b697.webp)

Figure 7: `MolmoSpaces`. Final success rate on each of the 6 unseen objects, none of which appears in any training split, as a function of the number of training tasks. Points show the mean over three seeds with 95% stratified bootstrap CIs.

![](images/5b9d8f77510b0fbef6e2cf12d6917869c3314c5e4ad9b12f776de1bf25fb7e02.webp)

Figure 8: **Generalization across objects.** **Left:** Training objects per `MolmoSpaces` split. Each split contains all objects of the previous one; <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>+</mi><annotation encoding="application/x-tex">+</annotation></semantics></math> marks objects added. The 1-task split is trained separately on a single *box* or *spatula* task. Full task details are in Table 3. **Right:** We train each method on tasks involving a single object (box or spatula) and evaluate on the unseen knife. For methods that use a critic (BoN, OGPO), training on a similar object transfers better, whereas FSFT shows no such pattern. We report the mean and 95% stratified bootstrap CIs across three seeds.

<span style="color: black"> **Critic learning enables generalization on unseen objects that resemble training objects.** Figure 8 illustrates this directly: for BoN, training on a similarly shaped object transfers better (e.g., boxes to bowls, spatulas to knives), whereas FSFT shows no such pattern. The per-object results (Figure 7) show the same trend at scale. BoN improves on atomizers and wine bottles mainly at 144 tasks (atomizer $0.29 {\rightarrow} 0.42$, wine bottle $0.24 {\rightarrow} 0.44$), the split that adds bottle-like objects such as soap dispensers and salt/pepper shakers (Figure 8, left). Forks and knives show substantial improvement with OGPO when we move from 1 to 4 tasks; at 4 tasks each training split contains spatulas, which require similar grasping motion to forks and knives; we believe this enables this generalization. The performance on forks and knives plateaus at 64 tasks, however. We hypothesize this is because the objects added between 64 and 144 tasks do not exhibit significant similarity to forks and knives. OGPO shows a similar pattern on atomizers ($0.42 {\rightarrow} 0.58$) but not on wine bottles ($0.09 {\rightarrow} 0.12$), while FSFT improves on neither. Since BoN keeps the policy frozen, the critic alone suffices to transfer to similar objects, while policy updates alone do not. Across all objects, we see that critic learning is essential to generalization—with the exception of bowls, we observe substantial generalization only when applying critic learning. </span>

<span style="color: black"> **Policy updates help on some objects but degrade performance on others.** FSFT and OGPO both improve on some objects (e.g., bowls) but degrade on wine bottles, where both fall sharply below the base policy while BoN recovers to about 0.44 at 144 tasks. We find that policy updates can enable more effective generalization to objects similar to those in the training distribution (e.g., OGPO on forks), while leading to poor generalization and even forgetting on objects further from the training distribution (e.g. wine bottles). In contrast, critic-only updates can enable effective generalization even on objects far from the training distribution (e.g., BoN on wine bottle). </span>

## 4.4 <span style="color: black">Q4:</span> What enables generalist policy improvement?

Having evaluated our recipes at scale, we now validate key design decisions for multi-task VLA post-training, and investigate several <span style="color: black">alternative techniques for critic-guided policy extraction</span>; see Appendix C for additional ablations including data/compute scaling and resource allocation.

![](images/aae0b286cba707fe21feb0d062232c820431bb9ceb6f8cafaff53f6546e5fbec.webp)

Figure 9: **Recipe ablations.** Left: full VLA vs. expert-only tuning for FSFT on `MolmoSpaces` (64 tasks). Full tuning is essential in-distribution and on unseen scenes, but degrades most on unseen objects. Center: architecture for BoN. Right: TD vs MC, classification vs regression for BoN. <span style="color: black">Center and right are evaluated on `LIBERO` (4 tasks; see Table 4) and the object-diverse `MolmoSpaces` (8 objects, 1 scene each; see Table 1).</span>

### 4.4.1 What Makes Direct Policy Adaptation Effective?

An important fine-tuning decision concerns which parameters to update: the entire VLA or only the action expert, i.e., the flow model mapping tokens from the backbone to continuous actions. We compare both settings for FSFT on the `MolmoSpaces` (64 tasks) split, evaluating in-distribution, on unseen scenes, and on strongly OOD unseen objects. The left panel of Figure 9 shows that ***full VLA fine-tuning is beneficial***: it outperforms expert-only tuning by more than $+12$ pp both in-distribution and on unseen scenes, whereas expert-only tuning improves only marginally over the base policy. This comes at a cost: on unseen objects, full VLA tuning degrades performance by $10.6$ pp relative to the base policy, against $-2.2$ pp for expert-only tuning. This suggests that full fine-tuning increases overfitting risks. The two settings therefore trade in-distribution gains against OOD performance.

r0.44 ![](images/9ad095df984b2a481c1f9d26bbe8dd34c97b855d2a97608302b6be78c59fcefa.webp)

### 4.4.2 What Makes a Good Value Function in VLA Post-Training?

Value function learning admits many possible implementations. To find a scalable recipe for multi-task VLA post-training, we conduct controlled ablations along multiple design axes, focusing on training-tasks improvement. <span style="color: black">We will use BoN as a representative algorithm, arguably being the simplest recipe involving a critic.</span> Figure 9 (center, right) compares two network architectures, regression and classification objectives, as well as TD and MC targets. Compared to standard MLP critics, adding **residual connections** \[45\] increases performance by more than $+10$ pp. Regarding the training objective, combining **TD targets with a simple regression loss** yields the largest and most consistent improvements in our experiments. Notably, we find distributional critic formulations to scale poorly to multi-task settings; we hypothesize this is due to return distributions of different tasks varying significantly. Finally, <span style="color: black">BoN</span> introduces one further hyperparameter, the number of sampled candidates $N$. We ablate its impact on performance and inference time in Appendix C.6, and use $N=32$ throughout.

### 4.4.3 <span style="color: black">Recipes for Policy Extraction</span>

<span style="color: black"> Through our experiments, we find that OGPO \[52\] largely retains the generalization properties of BoN while enabling expressive policy extraction, and therefore reaches significantly higher performance. </span>

<span style="color: black"> As such, OGPO, and critic-guided policy extraction in general, can be interpreted as the combination of the other two mechanisms, namely direct policy adaptation and critic-guided test-time refinement, where the latter is applied at training time instead. OGPO is, however, one of many ways in which this combination can be instantiated. We thus ablate two alternatives in Figure 10. As a straightforward instantiation, we consider FSFT+BoN, which simultaneously fine-tunes the policy on successful rollouts and trains a critic for inference-time action selection. </span> <span style="color: black"> We also evaluate advantage-weighted regression  \[53\], a popular technique which weights the objective in Equation 3 by exponentiated advantages, thus implementing a form of regularized policy improvement. We find that all three schemes are effective. Yet, OGPO and AWR generally outperform a straightforward combination of FSFT and BoN; we hypothesize this is due to a finer implementation of policy improvement. </span>

# 5 Discussion

=-1This work studies the adaptation regimes of generalist policies as the diversity of their set of fine-tuning tasks increases. We isolate <span style="color: black">three</span> techniques for self-improvement, centered respectively on updating the policy parameters, on training value estimates <span style="color: black">and refining actions at test-time, and on extracting a better policy according to those value estimates</span>. While <span style="color: black">all</span> mechanisms <span style="color: black">improve performance on</span> training tasks, we find that, at a sufficient scale, value-based RL is instrumental in inducing a degree of generalization beyond observed tasks, and in achieving generalist improvement of generalist policies. We believe these results show a promising way forward <span style="color: black">for efficiently improving</span> generalist robot policies, moving beyond expensive single-task improvement to enable improvement through generalization on diverse training tasks.

**Limitations.** Our contributions are empirical in nature. As such, while we dedicated significant effort and compute to broadening the scope of our evaluation, it remains limited to manipulation environments, which currently form a major domain of application for VLAs. Further studies on loco-manipulation and whole-body control \[19\] remain important directions for future work. Moreover, the evaluation was designed with the constraint that the base policy (in our case, $\pi_{0.5}$) would make non-trivial progress on training tasks out of the box: for this reason, including tasks of arbitrary complexity would be less informative. Finally, given the large scale of our evaluation, and the number of diverse tasks required, it remains constrained to simulated environments.

The main goal of this work is thus to contribute to the understanding of mechanisms and trends of online self-improvement in dynamical systems. We believe that our results represent a promising starting point for future works, which can bootstrap off the simple and scalable RL recipes we derived, and study the benefits of multi-task post-training at scale on real hardware.

## Reproducibility statement

We ensure reproducibility by releasing code for our full training pipeline at the URL listed at the end of Section 3.3. All data it uses is collected online, and no offline dataset is necessary to reproduce results. Moreover, we thoroughly report training details, hyperparameters and task splits in Appendix D.

## Acknowledgements

This work was supported under project IDs 143, 037 and 0220 as part of the Swiss AI Initiative, through a grant from the ETH Domain and computational resources provided by the Swiss National Supercomputing Centre (CSCS) under the Alps infrastructure. M.B. and L.D.B. were supported by the Max Planck ETH Center for Learning Systems. R.R. was supported by the German Research Foundation (DFG) within the RTG project ConVeY funded by grant GRK 2428. Y.A. received funding from grant no. 21039 of the Hasler Foundation and the ETH AI Center. M.C. was supported by the National Science Centre under Grant No. 2023/50/E/ST6/00665. D.M. was supported by the Knut and Alice Wallenberg Foundation. This work was supported by the German Federal Ministry of Research, Technology and Space (BMFTR) under the Robotics Institute Germany (RIG) funded by BMFTR grant 16ME0997K.

## References

[1] Rishabh Agarwal, Max Schwarzer, Pablo Samuel Castro, Aaron C Courville, and Marc Bellemare. Deep reinforcement learning at the edge of the statistical precipice. , 2021.

[2] Lars Ankile, Anthony Simeonov, Idan Shenfeld, Marcel Torne, and Pulkit Agrawal. From imitation to refinement – residual RL for precise assembly. , 2025.

[3] Christian Bianchi, Siamak Yousefi, Alessio Sampieri, Andrea Roberti, Luca Rigazio, Fabio Galasso, and Luca Franco. Robotic policy adaptation via weight-space meta-learning. , 2026.

[4] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Lucy Xiaoyang Shi, James Tanner, Quan Vuong, Anna Walling, Haohuan Wang, and Ury Zhilinsky. $\pi_0$: A vision-language-action flow model for general robot control. , 2025.

[5] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, Julian Ibarz, Brian Ichter, Alex Irpan, Tomas Jackson, Sally Jesmonth, Nikhil J Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Isabel Leal, Kuang-Huei Lee, Sergey Levine, Yao Lu, Utsav Malla, Deeksha Manjunath, Igor Mordatch, Ofir Nachum, Carolina Parada, Jodilyn Peralta, Emily Perez, Karl Pertsch, Jornell Quiambao, Kanishka Rao, Michael Ryoo, Grecia Salazar, Pannag Sanketi, Kevin Sayed, Jaspiar Singh, Sumedh Sontakke, Austin Stone, Clayton Tan, Huong Tran, Vincent Vanhoucke, Steve Vega, Quan Vuong, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Tianhe Yu, and Brianna Zitkovich. : Robotics transformer for real-world control at scale. , 2023.

[6] Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. Decision transformer: Reinforcement learning via sequence modeling. , 2021.

[7] Yuhui Chen, Shuai Tian, Shugao Liu, Yingting Zhou, Haoran Li, and Dongbin Zhao. : A reinforced fine-tuning method for VLA models via consistency policy. , 2025.

[8] Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. , 2023.

[9] Tianzhe Chu, Yuexiang Zhai, Jihan Yang, Shengbang Tong, Saining Xie, Dale Schuurmans, Quoc V. Le, Sergey Levine, and Yi Ma. memorizes, RL generalizes: A comparative study of foundation model post-training. , 2025.

[10] Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Yunxuan Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, Albert Webson, Shixiang Shane Gu, Zhuyun Dai, Mirac Suzgun, Xinyun Chen, Aakanksha Chowdhery, Alex Castro-Ros, Marie Pellat, Kevin Robinson, Dasha Valter, Sharan Narang, Gaurav Mishra, Adams Yu, Vincent Zhao, Yanping Huang, Andrew Dai, Hongkun Yu, Slav Petrov, Ed H. Chi, Jeff Dean, Jacob Devlin, Adam Roberts, Denny Zhou, Quoc V. Le, and Jason Wei. Scaling instruction-finetuned language models. , 2024.

[11] Lakshita Dodeja, Ondrej Biza, Shivam Vats, Stephen Hart, Stefanie Tellex, Robin Walters, Karl Schmeckpeper, and Thomas Weng. When life gives you BC, make Q-functions: Extracting Q-values from behavior cloning for on-robot reinforcement learning. , 2026.

[12] Perry Dong, Suvir Mirchandani, Dorsa Sadigh, and Chelsea Finn. What matters for batch online reinforcement learning in robotics? , 2026.

[13] Perry Dong, Qiyang Li, Dorsa Sadigh, and Chelsea Finn. : Stable reinforcement learning with expressive policies. , 2026.

[14] Yan Duan, John Schulman, Xi Chen, Peter L. Bartlett, Ilya Sutskever, and Pieter Abbeel. $^2$: Fast reinforcement learning via slow reinforcement learning. , 2016.

[15] Dyna Robotics. Dyna-2: A 1-million-hour scaling law for world-action models. August 2026.

[16] Chelsea Finn, Pieter Abbeel, and Sergey Levine. Model-agnostic meta-learning for fast adaptation of deep networks. , 2017.

[17] Scott Fujimoto, Herke van Hoof, and David Meger. Addressing function approximation error in actor-critic methods. , 2018.

[18] Varun Giridhar, Anant Khandelwal, Jeremy A. Collins, Ignat Georgiev, and Animesh Garg. Beyond imitation: Self-improving robot policies via off-policy Q-planning. , 2026.

[19] NVIDIA, Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Jim Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, Joel Jang, Zhenyu Jiang, Jan Kautz, Kaushil Kundalia, Lawrence Lao, Zhiqi Li, Zongyu Lin, Kevin Lin, Guilin Liu, Edith Llontop, Loic Magne, Ajay Mandlekar, Avnish Narayan, Soroush Nasiriany, Scott Reed, You Liang Tan, Guanzhi Wang, Zu Wang, Jing Wang, Qi Wang, Jiannan Xiang, Yuqi Xie, Yinzhen Xu, Zhenjia Xu, Seonghyeon Ye, Zhiding Yu, Ao Zhang, Hao Zhang, Yizhou Zhao, Ruijie Zheng, and Yuke Zhu. N1: An open foundation model for generalist humanoid robots. , 2025.

[20] Yanjiang Guo, Jianke Zhang, Xiaoyu Chen, Xiang Ji, Yen-Jen Wang, Yucheng Hu, and Jianyu Chen. Improving vision-language-action model with online reinforcement learning. , 2025.

[21] Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. , 2018.

[22] Jiaheng Hu, Rose Hendrix, Ali Farhadi, Aniruddha Kembhavi, Roberto Martin-Martin, Peter Stone, Kuo-Hao Zeng, and Kiana Ehsani. : Achieving masterful and adaptive robot policies with large-scale reinforcement learning fine-tuning. , 2025.

[23] Physical Intelligence, Ali Amin, Raichelle Aniceto, Ashwin Balakrishna, Kevin Black, Ken Conley, Grace Connors, James Darpinian, Karan Dhabalia, Jared DiCarlo, Danny Driess, Michael Equi, Adnan Esmail, Yunhao Fang, Chelsea Finn, Catherine Glossop, Thomas Godden, Ivan Goryachev, Lachy Groom, Hunter Hancock, Karol Hausman, Gashon Hussein, Brian Ichter, Szymon Jakubczak, Rowan Jen, Tim Jones, Ben Katz, Liyiming Ke, Chandra Kuchi, Marinda Lamb, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Yao Lu, Vishnu Mano, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Charvi Sharma, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, Will Stoeckle, Alex Swerdlow, James Tanner, Marcel Torne, Quan Vuong, Anna Walling, Haohuan Wang, Blake Williams, Sukwon Yoo, Lili Yu, Ury Zhilinsky, and Zhiyuan Zhou. $\pi^{*}_{0.6}$: a VLA that learns from experience. , 2025.

[24] Physical Intelligence, Kevin Black, Noah Brown, James Darpinian, Karan Dhabalia, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Manuel Y. Galliker, Dibya Ghosh, Lachy Groom, Karol Hausman, Brian Ichter, Szymon Jakubczak, Tim Jones, Liyiming Ke, Devin LeBlanc, Sergey Levine, Adrian Li-Bell, Mohith Mothukuri, Suraj Nair, Karl Pertsch, Allen Z. Ren, Lucy Xiaoyang Shi, Laura Smith, Jost Tobias Springenberg, Kyle Stachowicz, James Tanner, Quan Vuong, Homer Walke, Anna Walling, Haohuan Wang, Lili Yu, and Ury Zhilinsky. $\pi_{0.5}$: a vision-language-action model with open-world generalization. , 2025.

[25] Srinivasan Iyer, Xi Victoria Lin, Ramakanth Pasunuru, Todor Mihaylov, Daniel Simig, Ping Yu, Kurt Shuster, Tianlu Wang, Qing Liu, Punit Singh Koura, Xian Li, Brian O’Horo, Gabriel Pereyra, Jeff Wang, Christopher Dewan, Asli Celikyilmaz, Luke Zettlemoyer, and Ves Stoyanov. : Scaling language model instruction meta learning through the lens of generalization. , 2022.

[26] Michael Janner, Yilun Du, Joshua B Tenenbaum, and Sergey Levine. Planning with diffusion for flexible behavior synthesis. , 2022.

[27] Dmitry Kalashnikov, Alex Irpan, Peter Pastor, Julian Ibarz, Alexander Herzog, Eric Jang, Deirdre Quillen, Ethan Holly, Mrinal Kalakrishnan, Vincent Vanhoucke, and Sergey Levine. : Scalable deep reinforcement learning for vision-based robotic manipulation. , 2018.

[28] Moo Jin Kim, Chelsea Finn, and Percy Liang. Fine-tuning vision-language-action models: Optimizing speed and success. , 2025.

[29] Yejin Kim, Wilbert Pumacay, Omar Rayyan, Max Argus, Winson Han, Eli VanderBilt, Jordi Salvador, Abhay Deshpande, Rose Hendrix, Snehal Jauhri, Shuo Liu, Nur Muhammad Mahi Shafiullah, Maya Guru, Ainaz Eftekhar, Karen Farley, Donovan Clay, Jiafei Duan, Arjun Guru, Piper Wolters, Alvaro Herrasti, Ying-Chun Lee, Georgia Chalvatzaki, Yuchen Cui, Ali Farhadi, Dieter Fox, and Ranjay Krishna. : A large-scale open ecosystem for robot navigation and manipulation. , 2026.

[30] Ilya Kostrikov, Ashvin Nair, and Sergey Levine. Offline reinforcement learning with implicit Q-learning. , 2022.

[31] Yunfei Li, Xiao Ma, Jiafeng Xu, Yu Cui, Zhongren Cui, Zhigang Han, Liqun Huang, Tao Kong, Yuxiao Liu, Hao Niu, Wanli Peng, Jingchao Qiao, Zeyu Ren, Haixin Shi, Zhi Su, Jiawen Tian, Yuyang Xiao, Shenyu Zhang, Liwei Zheng, Hang Li, and Yonghui Wu. : Going dexterous and precise for long-horizon robotic manipulation. , 2025.

[32] Qiyang Li and Sergey Levine. Q-learning with adjoint matching. , 2026.

[33] Timothy P. Lillicrap, Jonathan J. Hunt, Alexander Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David Silver, and Daan Wierstra. Continuous control with deep reinforcement learning. , 2016.

[34] Fanqi Lin, Yingdong Hu, Pingyue Sheng, Chuan Wen, Jiacheng You, and Yang Gao. Data scaling laws in imitation learning for robotic manipulation. , 2025.

[35] Sixu Lin, Yunpeng Qing, Litao Liu, Ming Zhou, Ruixing Jin, Xiaoyi Fan, and Guiliang Liu. : Cross-task scaling of vision-language-action models via dynamic grouped residual optimization. , 2026.

[36] Bo Liu, Yifeng Zhu, Chongkai Gao, Yihao Feng, Qiang Liu, Yuke Zhu, and Peter Stone. : Benchmarking knowledge transfer for lifelong robot learning. , 2023.

[37] Jijia Liu, Feng Gao, Bingwen Wei, Xinlei Chen, Qingmin Liao, Yi Wu, Chao Yu, and Yu Wang. What can RL bring to VLA generalization? An empirical study. , 2025.

[38] Shayne Longpre, Le Hou, Tu Vu, Albert Webson, Hyung Won Chung, Yi Tay, Denny Zhou, Quoc V Le, Barret Zoph, Jason Wei, and Adam Roberts. The FLAN collection: Designing data and methods for effective instruction tuning. , 2023.

[39] Guanxing Lu, Wenkai Guo, Chubin Zhang, Yuheng Zhou, Haonan Jiang, Zifeng Gao, Yansong Tang, and Ziwei Wang. : Towards masterful and general robotic manipulation with scalable reinforcement learning. , 2025.

[40] Dhruv Malik, Yuanzhi Li, and Pradeep Ravikumar. When is generalizable reinforcement learning tractable? , 2021.

[41] Max Sobol Mark, Tian Gao, Georgia Gabriela Sampaio, Mohan Kumar Srirama, Archit Sharma, Chelsea Finn, and Aviral Kumar. Policy agnostic RL: Offline RL and online RL fine-tuning of any class and backbone. , 2024.

[42] Vivek Myers, Bill Chunyuan Zheng, Oier Mees, Sergey Levine, and Kuan Fang. Policy adaptation via language optimization: Decomposing tasks for few-shot imitation. , 2024.

[43] Mitsuhiko Nakamoto, Yuexiang Zhai, Anikait Singh, Max Sobol Mark, Yi Ma, Chelsea Finn, Aviral Kumar, and Sergey Levine. : Calibrated offline RL pre-training for efficient online fine-tuning. , 2023.

[44] Mitsuhiko Nakamoto, Oier Mees, Aviral Kumar, and Sergey Levine. Steering your generalists: Improving robotic foundation models via value guidance. , 2024.

[45] Michal Nauman, Mateusz Ostaszewski, Krzysztof Jankowski, Piotr Miłoś, and Marek Cygan. Bigger, regularized, optimistic: scaling for compute and sample efficient continuous control. , 2024.

[46] Michal Nauman, Marek Cygan, Carmelo Sferrazza, Aviral Kumar, and Pieter Abbeel. Bigger, regularized, categorical: High-capacity value functions are efficient multi-task learners. , 2025.

[47] Octo Model Team, Dibya Ghosh, Homer Walke, Karl Pertsch, Kevin Black, Oier Mees, Sudeep Dasari, Joey Hejna, Charles Xu, Jianlan Luo, Tobias Kreiman, You Liang Tan, Lawrence Yunliang Chen, Pannag Sanketi, Quan Vuong, Ted Xiao, Dorsa Sadigh, Chelsea Finn, and Sergey Levine. Octo: An open-source generalist robot policy. , 2024.

[48] Chaoyi Pan, Giridharan Anantharaman, Nai-Chieh Huang, Claire Jin, Daniel Pfrommer, Chenyang Yuan, Frank Permenter, Guannan Qu, Nicholas Boffi, Guanya Shi, et al. Much ado about noising: Dispelling the myths of generative robotic control. , 2026.

[49] Mingjie Pan, Siyuan Feng, Qinglin Zhang, Xinchen Li, Jianheng Song, Chendi Qu, Yi Wang, Chuankang Li, Ziyu Xiong, Zhi Chen, Yi Liu, and Jianlan Luo. : A scalable online post-training system for vision-language-action models. , 2026.

[50] Seohong Park, Qiyang Li, and Sergey Levine. Flow Q-learning. , 2025.

[51] Seohong Park, Kevin Frans, Benjamin Eysenbach, and Sergey Levine. : Benchmarking offline goal-conditioned RL. , 2025.

[52] Sarvesh Patil, Mitsuhiko Nakamoto, Manan Agarwal, Shashwat Saxena, Jesse Zhang, Giri Anantharaman, Cleah Winston, Chaoyi Pan, Douglas Chen, Nai-Chieh Huang, Zeynep Temel, Oliver Kroemer, Sergey Levine, Abhishek Gupta, Hongkai Dai, Paarth Shah, and Max Simchowitz. : Sample efficient full-finetuning of generative control policies. , 2026.

[53] Xue Bin Peng, Aviral Kumar, Grace Zhang, and Sergey Levine. Advantage-weighted regression: Simple and scalable off-policy reinforcement learning. , 2019.

[54] Jan Peters and Stefan Schaal. Reinforcement learning by reward-weighted regression for operational space control. , 2007.

[55] Michael Psenka, Alejandro Escontrela, Pieter Abbeel, and Yi Ma. Learning a diffusion model policy from rewards via Q-score matching. , 2024.

[56] Chongli Qin and Jost Tobias Springenberg. Supervised fine tuning on curated data is reinforcement learning (and can be improved). , 2025.

[57] Scott Reed, Konrad Zolna, Emilio Parisotto, Sergio Gómez Colmenarejo, Alexander Novikov, Gabriel Barth-Maron, Mai Giménez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, Tom Eccles, Jake Bruce, Ali Razavi, Ashley Edwards, Nicolas Heess, Yutian Chen, Raia Hadsell, Oriol Vinyals, Mahyar Bordbar, and Nando de Freitas. A generalist agent. , 2022.

[58] Allen Ren, Justin Lidard, Lars Ankile, Anthony Simeonov, Pulkit Agrawal, Anirudha Majumdar, Benjamin Burchfiel, Hongkai Dai, and Max Simchowitz. Diffusion policy policy optimization. , 2025.

[59] Moritz Reuss, Hongyi Zhou, Marcel Rühle, Ömer Erdinç Yağmurlu, Fabian Otto, and Rudolf Lioutikov. : Democratizing generalist robot policies with efficient vision-language-action flow policies. , 2025.

[60] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. , 2017.

[61] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. : Pushing the limits of mathematical reasoning in open language models. , 2024.

[62] Idan Shenfeld, Jyothish Pari, and Pulkit Agrawal. ’s razor: Why online reinforcement learning forgets less. , 2026.

[63] Zhian Su, Weijie Kong, Haonan Dong, and Huixu Dong. : An interaction-guided RL framework for VLA models in long-horizon robotic manipulation. , 2026.

[64] Zhanyi Sun and Shuran Song. From prior to pro: Efficient skill mastery via distribution contractive RL finetuning. , 2025.

[65] Andrew Wagenmaker, Mitsuhiko Nakamoto, Yunchu Zhang, Seohong Park, Waleed Yagoub, Anusha Nagabandi, Abhishek Gupta, and Sergey Levine. Steering your diffusion policy with latent space reinforcement learning. , 2025.

[66] Jason Wei, Maarten Bosma, Vincent Y. Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, and Quoc V. Le. Finetuned language models are zero-shot learners. , 2022.

[67] Wenli Xiao, Haotian Lin, Andy Peng, Haoru Xue, Tairan He, Zhengyi Luo, Yuqi Xie, Fengyuan Hu, Linxi Fan, Guanya Shi, and Yuke Zhu. Self-improving vision-language-action models with data generation via residual RL. , 2026.

[68] Xiaomi Robotics Team, Jun Guo, Piaopiao Jin, Jason Li, Peiyan Li, Yingyan Li, Futeng Liu, Wanli Peng, Optimus Qin, Yifei Su, Nan Sun, Qiao Sun, Runze Suo, Heyun Wang, Yunhong Wang, Rujie Wu, Caoyu Xia, Lina Zhang, Jack Zhao, Guoliang Chen, Wenlong Chen, Xinze He, Bin Li, Qing Li, Zhuorong Li, Heng Qu, Wenxuan Song, Diyun Xiang, Yifan Xie, Peiran Xu, Hangjun Ye, Wen Ye, Han Zhao, and Quanyun Zhou. : Scaling vision-language-action models with over 100K hours of real-world trajectories. , 2026.

[69] Charles Xu, Jost Tobias Springenberg, Michael Equi, Ali Amin, Adnan Esmail, Sergey Levine, and Liyiming Ke. token: Bootstrapping online RL with vision-language-action models. , 2026.

[70] Rushuai Yang, Hecheng Wang, Zhichao Wu, Chiming Liu, Xiaohan Yan, Xuan Du, Shuoyu Yue, Chuheng Zhang, Yunlong Wang, Yongcheng Liu, Lizhe Qi, Yi Chen, Wei Shan, and Maoqing Yao. : Action-level off-policy evaluation for vision-language-action model post-training. , 2026.

[71] Tianhe Yu, Saurabh Kumar, Abhishek Gupta, Sergey Levine, Karol Hausman, and Chelsea Finn. Gradient surgery for multi-task learning. , 2020.

[72] Tianhe Yu, Deirdre Quillen, Zhanpeng He, Ryan Julian, Avnish Narayan, Hayden Shively, Adithya Bellathur, Karol Hausman, Chelsea Finn, and Sergey Levine. : A benchmark and evaluation for multi-task and meta reinforcement learning. , 2019.

[73] Zijian Zhang, Kaiyuan Zheng, Zhaorun Chen, Joel Jang, Yi Li, Siwei Han, Chaoqi Wang, Mingyu Ding, Dieter Fox, and Huaxiu Yao. : Generalizing robot policy via preference alignment. , 2024.

[74] Ruijie Zheng, Dantong Niu, Yuqi Xie, Jing Wang, Mengda Xu, Yunfan Jiang, Fernando Castañeda, Fengyuan Hu, You Liang Tan, Letian Fu, Trevor Darrell, Furong Huang, Yuke Zhu, Danfei Xu, and Linxi Fan. : Scaling dexterous manipulation with diverse egocentric human data. , 2026.

[75] Zhiyuan Zhou, Pranav Atreya, Abraham Lee, Homer Walke, Oier Mees, and Sergey Levine. Autonomous improvement of instruction following skills via foundation models. , 2024.

# A Extended Related Work

**Connections to LLM post-training.** A closely related pattern to the ones we observe appears in LLM post-training. For instance, increasing the diversity of instruction-finetuning tasks improves generalization to held-out tasks \[66, 25, 38, 10\], with evidence of approximately log-linear scaling with task coverage \[38\] and stronger gains for larger models \[10\]. These works primarily study supervised fine-tuning on fixed datasets, whereas we consider *online self-improvement* through reinforcement learning and study how its benefits scale with task diversity—a question that, to our knowledge, has not been systematically investigated in robotics. More directly, recent work comparing RL and supervised fine-tuning finds that RL can generalize better to unseen task variants \[9\] and better preserve previously acquired capabilities during post-training \[62\]. These observations relate to our results in Figure 4, where FSFT similarly exhibits weaker generalization and degraded performance on the training tasks compared to BoN.

# B A Taxonomy of Post-Training Algorithms

r0.40

Many algorithms have been proposed for finetuning pretrained generative control policies, such as Vision-Language-Action (VLA) models. We review a few representative approaches and connect them to the two policy improvement mechanisms identified in Section 3: direct policy adaptation and critic-guided refinement. As displayed in Figure 11, we distinguish whether these methods use value estimates and perform policy updates, and whether they use an unweighted supervised loss for policy extraction. As FSFT, BoN and FSFT+BoN are already introduced in Section 3, we focus on the remaining methods listed in Figure 11. This list is not meant to be exhaustive, but rather a representative comparison of existing methods. For simplicity, we will absorb the task conditioning in the state.

#### DPPO.

Diffusion Policy Policy Optimization \[58\] is designed for generative policies involving a denoising process $a_{K:0} = (a_{K},\dots,a_{0})$: starting from $a_{K}\sim\mathcal{N}(0,\mathbf{I})$, the generative model samples $a_{k-1}\sim \pi_\theta(\cdot \mid s, a_{k},k,c) \quad \forall k=K,\dots, 1$, until it arrives at the generated chunk $a_0$. DPPO applies on-policy PPO to a two-layer MDP, embedding the inner denoising MDP within the outer environment MDP. Policy gradients use tractable Gaussian likelihoods at each denoising step, with environment-step advantages estimated from on-policy rollouts and a state-value baseline. This allows policy extraction through simple PPO updates. For $k=1,\dots,K$, $$\begin{equation}
    \omega_{k}(\theta)=\frac{\bar\pi_\theta(a_{k-1}\mid s,a_{k},k)}{\bar\pi_{\theta_{\mathrm{EMA}}}(a_{k-1}\mid s,a_{k},k)},
    \quad 
    \widehat{A}_{k}=\gamma_{\mathrm{den}}^{k-1}
    \widehat{A}^{\mathrm{env}},
\end{equation}$$

$$\begin{equation}
\mathcal L_{\mathrm{DPPO}}(\theta)= -\mathbb E \left[\sum_{k=1}^{K} C_\epsilon\!\left(\omega_{k}(\theta),\widehat A_{k}\right)\right],
\end{equation}$$

where $\theta_{\mathrm{EMA}}$ is an exponential moving average of the policy parameters, $\widehat A^{\mathrm{env}}$ is estimated using environment rewards and a learned value baseline, $\gamma_{\mathrm{den}}$ discounts credit to earlier denoising transitions and the PPO surrogate is $C_\epsilon(\omega,A)=\min\{\omega A,\operatorname{clip}(\omega, 1-\epsilon, 1+\epsilon)A\}$. We do not classify this method as leveraging critic-based guidance, as the learned value function is not action-conditional, and is mostly used for variance reduction rather than for evaluating actions. Nevertheless, it updates the policy parameters, and thus performs direct policy adaptation.

#### RECAP.

RL with Experience and Corrections via Advantage-conditioned Policies \[23\] learns a state-only distributional critic from Monte Carlo (MC) returns and converts estimated advantages into binary conditioning labels. The policy is then *conditioned* on these labels, and trained with a supervised flow matching loss on both successful and unsuccessful trajectories. With the original method’s undiscounted $n$-step estimation, the advantage and the advantage labels for some state $s_0$ are expressed as $$\begin{equation}
    \widehat{A}=\sum_{j=0}^{n-1}r_{t+j} + V_\eta(s_{n}) - V_\eta(s_t), \quad I_t=\mathbf{1}\{\widehat{A}>\varepsilon\},
\end{equation}$$ for some threshold $\varepsilon$. As such, this method combines a form of critic-based guidance (through advantage conditioning) with policy adaptation through conditional behavior cloning.

#### AWR.

Advantage Weighted Regression \[53\] is an actor-critic algorithm which avoids differentiation through the critic, and updates the actor through a weighted supervised objective. Its early instantiations rely on a critic trained through Monte Carlo return estimation, but AWR has since been applied widely, e.g., with temporal-difference critics in offline RL \[51\]. With the notation introduced in Section 3, the advantage-weighted policy extraction objective is $$\begin{equation}
    \mathcal{L}_\text{AWR}(\theta) = -\,\mathbb{E}_{(s,a)\sim\mathcal{D}} \big[ e^{\frac{\widehat A(s,a)}{\beta}}\log \pi_\theta(a|s)\big],
\end{equation}$$ where $\widehat A$ is the advantage, often computed from $Q_\psi(s,a)$, and $\beta$ is a temperature parameter that recovers pure behavior cloning as $\beta \to \infty$.

#### PARL.

Policy Agnostic RL \[41\] trains a state-action critic $Q_\psi(s,a)$, originally with either IQL \[30\] or Cal-QL \[43\], while policy extraction relies on two steps: action optimization, and policy updates. The former consists of sampling action candidates from the current policy, and leveraging first- and zeroth-order optimization to approximately find $a^\star = \arg \max_{a} Q_\psi (s,a)$ for each state and task in the training batch. The latter simply encourages the policy to regress the best candidate through unweighted behavior cloning (see Equation 3). PARL is thus a close neighbor of FSFT+BoN; PARL optimizes over actions at training-time instead of test-time, and trains its policy on both successful and unsuccessful trajectories.

#### EXPO.

Expressive Policy Optimization  \[13\] combines a critic trained through TD learning with a policy improvement scheme that integrates an expressive base policy with a lightweight edit policy. The edit policy is trained to maximize Q-values with a SAC-style objective \[21\], while the base policy is updated according to a simple behavior cloning loss. Crucially, EXPO integrates a BoN-like mechanism, both for selecting actions during evaluation, and for computing TD targets. Thus, EXPO is also closely connected to FSFT+BoN, mostly differing in the introduction of an edit policy, and in the slightly different recipe used for value learning.

#### OGPO.

Off-Policy Generative Policy Optimization (OGPO) \[52\] decouples the bi-level MDP formulation proposed in \[58\] and uses off-policy Q functions with TD-learning for the environment MDP, while using on-policy PPO-style policy extraction \[60\] for the denoising MDP of the generative control policy. For each replay state from the replay buffer, OGPO rolls out a group of $G$ stochastic actions to obtain group-relative advantages. This mitigates the need for first-order optimization through the Q-functions and allows zeroth-order updates by conditioning the likelihoods via the PPO objective keeping the critics frozen during policy extraction: <span style="color: black"> $$\begin{equation}
    \widehat{A_i}=Q_{\mathrm{targ}}(s,a^{i,(0)}) - \frac{1}{G}\sum_{j=1}^{G}Q_{\mathrm{targ}}(s,a^{j, (0)}), \quad \omega_i(\theta) = \prod_{k=1}^K\frac{\pi_\theta(a^{i,(k-1)}\mid s,a^{i,(k)},k)}{\pi_{\theta_{\mathrm{slow}}}(a^{i,(k-1)}\mid s,a^{i,(k)},k)}
\end{equation}$$ </span>and $$\begin{equation}
    \mathcal{L}_{\mathrm{OGPO}}(\theta)= -\mathbb{E}_{\mathcal{D},\theta_{\mathrm{ref}}} \left[\frac{1}{G}\sum_{i=1}^{G} C_\epsilon\!\left(\omega_i(\theta),\widehat{A_i}\right)\right].
\end{equation}$$ Here, $\widehat{A_i}$ is the group relative advantage, $\omega_i(\theta)$ is the annealed importance sampling ratio, $Q_\mathrm{targ}$ is the EMA version of the online $Q$ function, and similarly environment rollouts are conducted via $\pi_{\textsc{ema}}$. <span style="color: black"> Moreover, $(a^{i,(K)},\dots,a^{i, (0)})_{i = 1}^G \sim \pi_{\theta}(\cdot \mid s)$ is a group of denoising sequences, and $\pi_{\theta}(a^{(k-1)} \mid s,a^{(k)})$ denotes denoising-step likelihoods. </span> OGPO proposes an ODE-to-SDE conversion of pretrained flow policies that allows the log probability updates on pretrained VLAs. <span style="color: black"> Via these likelihoods, $\omega_i(\theta)$ captures the importance ratio between the denoising trajectories under current policy $\pi_{\theta}$, and a slower-updating policy $\pi_{\theta_{\mathrm{slow}}}$ computed via a parameter exponential-moving average. Finally, $C_\epsilon$ is a clipping function $C_\epsilon(\omega,A) := \min\{\omega A,\operatorname{clip}(\omega, 1-\epsilon, 1+\epsilon)A\}$ \[60\]. Informally, this update up-weights denoising sequences which lead to positive $\hat A$, down-weights those which lead to negative $\hat A$, and incorporates clipping $C_\epsilon$ to mitigate aggressive updates where the policy is uncertain. </span> OGPO also proposes two key stabilization techniques: (1) a success buffer for FSFT on the base objective, and (2) conservative advantages that stabilize the gradient updates through underfit Q-functions in the beginning of RL-finetuning. Finally to improve critic accuracy, OGPO incorporates Q-variance reduction which averages the TD targets over $N_{vr}$ actions sampled from the actor. $$\begin{equation}
    \mathcal{L}_{\mathrm{critic}} = \mathbb{E}\left[\left(Q(s_t , a_t ) -  \left(r_t + \gamma 
    \frac{1}{N_{vr}}\sum_{i=1}^{N_{vr}} Q(s_{t+1}, a^{(i)}_{t+1})\right)\right)^2 \right],
a^{(i)}_{t+1} \sim \pi_\theta(\cdot\mid s_{t+1}).
\end{equation}$$

# C Additional Empirical Results

## C.1 Generalist improvement on `LIBERO`: does generalization occur for completely novel tasks?

h0.66 ![](images/894d81221ab07c859c1f42676a64c13251aa97f543bb6720ae9a6458258ae8dd.webp)

We extend the evaluation reported in Figure 4 to `LIBERO`, in terms of performance on seen and unseen tasks. <span style="color: black">For simplicity, we only consider the two most fundamental mechanisms out of the three introduced in Section 3.</span> When evaluated on seen tasks (Figure 12, left), both direct policy adaptation (FSFT) and critic-guided refinement (BoN) are generally able to improve success rates with respect to the base policy. As observed in Figure 4, performance of multi-task models does not reach that of single-task experts, particularly for BoN, which barely improves over the base policy when trained over $64$ tasks.

The evaluation on unseen tasks (Figure 12, right) is instead distinct from the one in Figure 4, and highlights the limits of generalization to unseen tasks. Here, the degree of diversity of tasks is harder to control, and the variability across tasks is higher. Unseen tasks often involve completely different setups, motion patterns and goals compared to the training tasks. At the scale we train on ($N_{\mathrm{task}}\leq 64$), generalization does not emerge. Nevertheless, BoN remains preferable to FSFT, as it only displays minimal forgetting.

## C.2 Extended Scaling Task Diversity Ablation 

![](images/dcd29e2271c5485b9bdf2b1dfcb0ae481c437d5a862a827bc281952ce0bbbdeb.webp)

Figure 13: **Diversify along the axis of desired generalization.** Scaling scenes of a single object (*left two*) or objects with one scene each (*right two*), evaluated on unseen scenes and unseen objects. Each axis transfers best along itself, and BoN scales better than FSFT, which falls below the base policy on unseen objects. Mean over three seeds, 95% stratified bootstrap CIs.

We extend Figure 6 <span style="color: black">by reporting trends for BoN and</span> FSFT, and specify the task splits in full. We scale the number of scenes of a single object, $\{1, 4, 8, 16\}$, and separately the number of objects, $\{1, 4, 8\}$, with one scene each, evaluating both on eight held-out scenes of that object and on eight unseen objects. `MolmoSpaces` has 18 objects, of which we reserve 8 for evaluation, so at most 10 remain for training, explaining why the object sweep has no 16-object split. Table 1 lists the splits.

As shown in Figure 13, scaling scenes improves performance on unseen scenes by $+36.5$ pp for BoN and $+31$ pp for FSFT, but does not transfer across objects: both fall below the base policy there, although BoN recovers with more scenes while FSFT does not. Scaling objects eventually transfers: BoN falls below the base policy at $1$ and $4$ objects, but overtakes it at $8$. At a matched budget of eight tasks each axis transfers best along itself, by $+6.6$ pp on unseen scenes and $+9.4$ pp on unseen objects. It is therefore beneficial to diversify along the axis of desired generalization, though object diversity is more effective overall.

## C.3 Allocating resources: data and compute

![](images/82f23cca9c469c7032573ed4e6b73370dae563bc89e581e9ef60629dd0763f01.webp)

Figure 14: **Post-training benefits from more data and more frequent iterations.** Final success rates for critic-guided refinement (BoN) on `LIBERO`. Each subplot changes one hyperparameter: the number of episodes collected per iteration (left), the number of gradient steps per iteration (middle) and the number of iterations (right) over which a data and compute budget is distributed. The other hyperparameters are fixed per plot. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>1</mn><mo>×</mo></mrow><annotation encoding="application/x-tex">1\times</annotation></semantics></math> marks the values used across the standard experimental protocol described in Section 3.3. Collecting more data is beneficial with diminishing gains, while more updates may be harmful; frequent iterations beat a single update phase after data collection.

Online post-training involves three important design axes when it comes to resource allocation: (i) how much data should be collected, (ii) how many gradient steps should be applied and (iii) how data collection and gradient updates should be interleaved. We thus consider these three axes, and validate the main experimental protocol outlined in Section 3.3 <span style="color: black">for BoN</span>: post-training for $10$ iterations, each alternating data collection ($20$ episodes per task) and model updates (100-500 gradient steps for the policy, $100\times$ for the critic). While we present this ablation for BoN in `LIBERO`, we observed similar trends across algorithms and environments.

As shown in the first column of  Figure 14, we first study how performance changes with the amount of data collected per iteration, while keeping the number of iterations and of gradient steps fixed. We observe that in both single- and multi-task settings (adopting the $4$-task split in this case), performance increases at a decreasing rate. We thus adopt the highest budget which brings significant benefits — $20$ episodes per task. The second column keeps the number of episodes and iterations fixed instead, and ablates the amount of compute that should be allocated to training. In this case, we observe that more training is not always helpful, suggesting that the underlying training dynamics of online RL are not entirely stable. For these reasons, we settle on an intermediate budget. Finally, in the third column, we keep the amount of data and compute fixed, and we purely validate the number of iterations that should be applied. The leftmost point of the plot collects all the data at once, and follows this single data collection phase by a lengthy update phase, exhausting the entire gradient budget. The rightmost point instead distributes data and compute budgets across a large number of shorter iterations, each collecting $1/20$th of the data and applying $1/20$th of the gradient steps. Overall, we observe a gentle scaling trend which plateaus at high iteration frequencies, suggesting that frequent iterated online fine-tuning is beneficial. Accordingly, we post-train our base model over $10$ iterations.

## C.4 Does a multi-task pre-trained critic transfer to new tasks?

r0.66 ![](images/f02dd534c12b348a5ee30059ee6bc2b024dfb73cab4b32cf28c66e509149a8cd.webp)

A natural question in our setting is whether a critic pretrained on many tasks can accelerate value learning on unseen ones. We compare BoN with a critic pretrained on the `MolmoSpaces` (64 tasks) split against one trained from scratch, evaluating on unseen scenes of the pretrained critic’s training objects and on unseen objects. Figure 15 shows that pretraining helps only initially: the pretrained critic starts at a substantially higher success rate, but the gap closes in the next iteration, after which it trails the randomly initialized critic on both splits. These results indicate that pretrained critics offer little benefit for accelerating value learning and can even be detrimental. One possible explanation is a loss of plasticity in the pretrained critic, though we leave the identification of the precise mechanism to future work.

## C.5 Stability in direct policy adaptation

![](images/65473fc11656914b31244d848a4bee4181dfa726effb3106c953e51ef877ac72.webp)

Figure 16: **Learning rate ablation for FSFT.** We sweep three learning rates across four task splits: `LIBERO` (1 task), `LIBERO` (16 tasks), `MolmoSpaces` (1 task), and `MolmoSpaces` (8 tasks). We evaluate performance on the training tasks (In-Distr.) and on the validation tasks (OOD). Bars show the mean over three seeds, with error bars denoting 95% stratified bootstrap confidence.

FSFT has few hyperparameters, of which the learning rate is among the most impactful. To assess its importance, we measure its influence on in-distribution and out-of-distribution (OOD) performance across four single- and multi-task splits: `LIBERO` (1 task), `LIBERO` (16 tasks), `MolmoSpaces` (1 task), and `MolmoSpaces` (8 tasks). We sweep three learning rates, $\{2.5 \cdot 10^{-6},\, 2.5 \cdot 10^{-5},\,
2.5 \cdot 10^{-4}\}$, over three seeds each, leaving all other hyperparameters unchanged. Figure 16 presents the results. The smallest value, $2.5 \cdot 10^{-6}$, degrades in-distribution performance, while the largest, $2.5 \cdot 10^{-4}$, is detrimental OOD. These results suggest that the learning rate mediates a trade-off between in-distribution and OOD performance. The middle value, $2.5 \cdot 10^{-5}$, balances the two, and we adopt it as the default in our FSFT experiments.

## C.6 Number of action candidates $N$ in Best-of-$N$

![](images/9ea2bf08f21fc447b7cc568ef503561d73450d8cdca9588999bbf186807e3182.webp)

Figure 17: **Impact of the number of candidates <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> in Best-of-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> on performance.** Success rate of BoN on each of the four single-task `MolmoSpaces` runs as <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> grows. On average, performance grows with <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> and peaks at <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>=</mo><mn>32</mn></mrow><annotation encoding="application/x-tex">N=32</annotation></semantics></math>, though the gains over <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>∈</mo><mo stretchy="false" form="prefix">{</mo><mn>8</mn><mo>,</mo><mn>16</mn><mo stretchy="false" form="postfix">}</mo></mrow><annotation encoding="application/x-tex">N \in \{8, 16\}</annotation></semantics></math> are marginal. We report mean and 95% stratified bootstrap CIs over three seeds.

r0.42

Beyond critic learning, Best-of-$N$ introduces a single hyperparameter: the number of sampled actions $N$. At each step it draws $N$ candidates $\{a_t^i\}_{i=1}^N \sim \pi_\theta(s_t, c)$, scores them, and executes $a_t^\star = \arg\max_i Q_\psi(s_t, a_t^i, c)$. Larger $N$ gives the critic more candidates to choose from, at the cost of slower inference. To assess the impact of $N$ on performance, we ablate $N \in \{2, 4, 8, 16, 32\}$ on four single-task `MolmoSpaces` runs. As shown in Figure 17, performance roughly grows with $N$ on all tasks and peaks on average at $N = 32$, which we adopt as our default. The gains are diminishing, however: $N = 32$ improves only marginally over $N \in \{8, 16\}$.

Table 2 reports the wall-clock time of one BoN step as a function of $N$. Our default $N=32$ costs $3.49\times$ the time of $N=1$, against $1.59\times$ for $N=8$, which offers a better balance between performance and inference cost. Since our experiments run in simulation, we keep $N=32$ to prioritize performance; on a real robot, $N=8$ would likely be preferable.

# D Experimental Details

## D.1 Environments and Task Splits

This section describes the environments we use and how we construct task splits. In all of our experiments, we utilize two benchmarks: `LIBERO-90` and `MolmoSpaces`. `LIBERO` is a widely used manipulation benchmark, whereas `MolmoSpaces` offers precise control over task diversity, which makes it better suited to studying generalization. We use its `pick` suite, which exposes 18 objects with 55–56 scenes each, allowing us to vary scene and object diversity independently.

Figure 18: **`MolmoSpaces` training tasks – visualization.** Initial exterior-camera frame of every training task of the 144-task split, ordered as in Table 3. Task IDs are shown in the lower-left corner of each frame.

Figure 19: **`MolmoSpaces` unseen scenes – visualization.** Initial exterior-camera frame of every unseen scene task of the 144-task split, ordered as in Table 3. Task IDs are shown in the lower-left corner of each frame.

Figure 20: **`MolmoSpaces` unseen objects – visualization.** Initial exterior-camera frame of every unseen object task of the 144-task split, ordered as in Table 3. Task IDs are shown in the lower-left corner of each frame.

Studying multi-task training and generalization requires training splits of increasing size but comparable difficulty, together with held-out tasks. For `MolmoSpaces`, we first estimate the initial success rate of each task by rolling out 48 episodes with the base policy. From these we construct five training splits of 1, 4, 16, 64, and 144 tasks, each a superset of the smaller ones, with a mean initial success rate near $30\%$. A split of $k^2$ tasks contains $k$ objects with $k$ scenes each. We evaluate each training split on two held-out sets. The first contains eight unseen scenes of every object the split was trained on, so each split is tested only on new scenes of its own objects. The second, shared by all splits, contains eight scenes each of six objects that appear in no training split. Table 3 lists the resulting splits together with their objects and the initial success rates, and Figures 18, 19, and 20 visualize the tasks.

We construct the `LIBERO` splits in the same way, estimating initial success rates from 48 rollouts on 89 of the 90 tasks, and again running the single-task split on four tasks. `LIBERO` is smaller than `MolmoSpaces`, so its splits cannot be balanced as tightly: mean initial success rate ranges from $23.4\%$ to $27.0\%$. A further 25 tasks are held out to measure generalization. Table 4 lists the splits and their initial success rates.

## D.2 Implementation Details

**Common Setup.** All methods start from the same pretrained $\pi_{0.5}$ checkpoint, i.e., `pi05_libero` on `LIBERO` and `pi05_droid_jointpos` on `MolmoSpaces`, and share the same data collection loop. As in the released checkpoint, the policy sees only camera images and the language instruction; we verified that omitting proprioceptive state helps. Each iteration begins with a collection phase, in which the policy collects 20 episodes per task into a replay buffer; training then proceeds and differs by method. After the last iteration, a final evaluation phase begins. Collection and evaluation both use an exponential moving average of the policy parameters for stability. The policy outputs a chunk of 15 actions (10 actions on `LIBERO`) but executes only the first 5 before being queried again. We nonetheless store one sample per environment step, pairing each observation with the full action chunk executed from that step onward, stitched across consecutive queries rather than taken from a single predicted chunk. The buffer is FIFO and sampled uniformly.

**FSFT.** FSFT stores only successful episodes and fine-tunes all policy parameters, i.e., VLM backbone, action expert, and vision encoder, with the standard $\pi_{0.5}$ flow-matching loss.

**BoN.** BoN keeps the VLA’s parameters frozen and instead learns a $Q$-function conditioned on observations and action chunks. At every query, it samples $N{=}32$ candidate chunks with independent initial noise and executes the one maximizing the minimum over the critic’s ensemble, both during data collection and at evaluation. The critic never sees raw images as it takes the mean-pooled final-layer token embeddings of the policy’s backbone, the proprioceptive state, and the flattened action chunk as input. Since the policy is frozen, this embedding is computed once at collection time and cached, which makes critic training substantially faster. We use a time-to-success reward ($-1$ per step, $0$ on success), with episodes terminating only on success and time limits treated as truncation. We train $Q$ and $V$ on all collected episodes with $H$-step TD targets from slowly updated target networks: the $H$ discounted rewards accumulated over the chunk, plus $\gamma^{H}$ times the bootstrapped value of the state reached at its end. Because $V$ regresses $Q$ at buffer actions rather than at a maximum or an upper expectile, this is a SARSA-style evaluation of the data-collecting policy.

**OGPO.** Our implementation of OGPO mostly follows the design choices specified in the original paper (\[52\]). However, we make some additional design choices and modifications to adapt it to fine-tune $\pi_{0.5}$. Specifically, we make the following design choices for our runs:

- **Critic:** Our implementation parametrizes the state-action value function using a BroNet residual MLP and uses an ensemble of 10 critics \[52\]. The critics are aggregated by randomly sub-sampling two critics and then picking the minimum among the two.

- **Critic Update:** The critic is learned by regressing on a TD target with Q-variance reduction expressed in Equation 14. At every training step, this critic receives two gradient updates: one on a batch of transitions sampled from the replay buffer, and one on a batch sampled only from successful episodes. This *success oversampling* helps amplify the sparse reward signal.

- **Policy Updates:** Policy updates are performed using the group relative advantages as per Equation 12 and Equation 13. Additionally, policy updates also use conservative advantages and BC loss on transitions from successful episodes for stability.

- **BoN:** During collection rounds, we generate a set of $N=32$ candidate chunks using SDE sampling and execute the one with the highest Q-value. We aggregate the Q-function for this using the same aggregation strategy described above. <span style="color: black">Evaluation uses $N=1$.</span>

- **Training:** In experiments with OGPO, the backbone is frozen and only the action expert is trained.

The other design choices and exact hyperparameters used in our implementation are specified in Table 5.

**AWR.** The training pipeline of AWR is mostly the same pipeline as OGPO. The sole difference is in the policy training objective. AWR uses a weighted supervised loss (see Equation 3). The AWR weights are computed using the group relative advantages computed from the critic and normalize the advantages by dividing by the group’s standard deviation. The BC loss on successful transitions from OGPO is retained with the same weight.

**FSFT+BoN.** FSFT+BoN collects data with BoN and additionally fine-tunes the expert head of the policy on the successful transitions of the shared buffer. The critic training pipeline and collection strategy are the same as OGPO.

## D.3 Hyperparameters

## D.4 Evaluation Protocol

In this section we describe the evaluation protocol. On both `LIBERO` and `MolmoSpaces` we evaluate each policy in distribution and on unseen tasks. For `LIBERO`, the unseen set comprises 25 tasks; for `MolmoSpaces`, eight unseen scenes of objects from the 144-task split and six unseen objects (see Appendix D.1). Our metric throughout is success rate.

During training, the in-distribution success rate is measured on the 20 episodes the policy collects per task in each round, so no extra mid-evaluation rollouts are needed. After the last training phase, we run a separate evaluation phase of 32 episodes per task, both in distribution and on unseen tasks. We repeat every experiment with three seeds and report the mean success rate over seeds, together with 95% stratified bootstrap confidence intervals computed with `rliable` \[1\].

## D.5 Computational Resources

Our experiments ran on nodes with four NVIDIA GH200 GPUs each. A single-task run took about 2-5 hours of wall-clock time depending on the task, and runs on the largest multi-task splits took 200 hours.

# E Training curves

We report success-rate curves over training for the experiments in Figures 4,  12 and  10.

## E.1 Generalization Per Task - `MolmoSpaces`

### E.1.1 `MolmoSpaces` Unseen Scenes

![](images/78a64766a8e92e6c68b95a0586d797c11de35fbe578d6798a084c59305cd3aed.webp)

Figure 21: `MolmoSpaces`. Final success rate on unseen scenes of the training objects. Points show the mean over three seeds with 95% stratified bootstrap CIs.

## E.2 Main Results — `MolmoSpaces`

### E.2.1 `MolmoSpaces` (1 Task) In-Distribution

![](images/2d672362b4fc5f9d6abf9e043dd299fbee015f428b6a63c8e109198f88de992c.webp)

Figure 22: **`MolmoSpaces` (1 task): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.2.2 `MolmoSpaces` (1 Task) Unseen Scenes

![](images/cd5770c4825663560059fb5b8403fae93a9ce898c918659978a19fe335da62e9.webp)

Figure 23: **`MolmoSpaces` (1 task): unseen scenes.** Final success rate on unseen scenes. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.3 `MolmoSpaces` (1 Task) Unseen Objects

![](images/d06c6be267649d8cc5a90f094309c1d68510124100648f5019afa6f4f247fe3e.webp)

Figure 24: **`MolmoSpaces` (1 task): unseen objects.** Final success rate on unseen objects. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.4 `MolmoSpaces` (4 Tasks) In-Distribution

![](images/112d4d9b7c9553575ee856a2dc809eec547f740925021b75e250aaeb53ada501.webp)

Figure 25: **`MolmoSpaces` (4 tasks): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.2.5 `MolmoSpaces` (4 Tasks) Unseen Scenes

![](images/87a6eb3191a6e306f7824e18c396515f6c4deb230a05067c7e1284043c0c9ca1.webp)

Figure 26: **`MolmoSpaces` (4 tasks): unseen scenes.** Final success rate on unseen scenes. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.6 `MolmoSpaces` (4 Tasks) Unseen Objects

![](images/fb4037b20025c67ff2d22e306faaaf3956690b77ad0330bba26fa9346459d2bd.webp)

Figure 27: **`MolmoSpaces` (4 tasks): unseen objects.** Final success rate on unseen objects. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.7 `MolmoSpaces` (16 Tasks) In-Distribution

![](images/ec0490ce5cdc4e80de4402855c21f793808e38beabc90fc5461c7e00bb4226df.webp)

Figure 28: **`MolmoSpaces` (16 tasks): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.2.8 `MolmoSpaces` (16 Tasks) Unseen Scenes

![](images/8dd6ad3711dc219133aea9268b87d1dfa9f9ad09f2bd07857eac8ea105e90119.webp)

Figure 29: **`MolmoSpaces` (16 tasks): unseen scenes.** Final success rate on unseen scenes. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.9 `MolmoSpaces` (16 Tasks) Unseen Objects

![](images/82f6b7820124ede2d74066865c19a57161ebbe6059d38a330a9885f494704d80.webp)

Figure 30: **`MolmoSpaces` (16 tasks): unseen objects.** Final success rate on unseen objects. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.10 `MolmoSpaces` (64 Tasks) In-Distribution

![](images/fc0facc0d6578bb7cbc9faa8ed0333cf6eea0dae8fd8a42195e58ffde3297b95.webp)

Figure 31: **`MolmoSpaces` (64 tasks): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.2.11 `MolmoSpaces` (64 Tasks) Unseen Scenes

![](images/68454711f3c3c6635941a4673c59c716c90cb42d532cad5fd7952a61191a4981.webp)

Figure 32: **`MolmoSpaces` (64 tasks): unseen scenes.** Final success rate on unseen scenes. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.12 `MolmoSpaces` (64 Tasks) Unseen Objects

![](images/ed48dd35c55cb1e8a81b3cc05a6b0b3ac2aab1808b6bbccd846aec39a8e40c4f.webp)

Figure 33: **`MolmoSpaces` (64 tasks): unseen objects.** Final success rate on unseen objects. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.13 `MolmoSpaces` (144 Tasks) In-Distribution

![](images/332368e806b86ecb431fbdc40d4e8344846331ac631c0193c0e97019c405bef2.webp)

Figure 34: **`MolmoSpaces` (144 tasks, Part 1): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

![](images/3984d0170ff08db1fac11f6076dcea77b03b29b806ff2ebb8927c02071d00124.webp)

Figure 35: **`MolmoSpaces` (144 tasks, Part 2): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.2.14 `MolmoSpaces` (144 Tasks) Unseen Scenes

![](images/947cd18b542722093a37f7d35581d6f733e74ed6cf7fe2dfeccdf68b14416342.webp)

Figure 36: **`MolmoSpaces` (144 tasks, Part 1): unseen scenes.** Final success rate on unseen scenes. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

![](images/443f9b2cfe5611b237e362ae0eec428edccde32b5c356dbaede0ea790de32846.webp)

Figure 37: **`MolmoSpaces` (144 tasks, Part 2): unseen scenes.** Final success rate on unseen scenes. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.2.15 `MolmoSpaces` (144 Tasks) Unseen Objects

![](images/480558d1bb63cdf2a10c492a732416ad3adb734bf52a1c4de7fa107e243c96a8.webp)

Figure 38: **`MolmoSpaces` (144 tasks): unseen objects.** Final success rate on unseen objects. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

## E.3 Main Results — `LIBERO`

### E.3.1 `LIBERO` (1 Task) In-Distribution

![](images/6b79079c061734a5e165190ce3c6307365b3ae6232d31bf9040fd645178148df.webp)

Figure 39: **`LIBERO` (1 task): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.3.2 `LIBERO` (1 Task) Unseen Tasks

![](images/d699c37978191db1711cfafe5f9aee19849c4a3e47b5eadeac055dca69ca60b5.webp)

Figure 40: **`LIBERO` (1 task): unseen tasks.** Final success rate on unseen tasks. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.3.3 `LIBERO` (4 Tasks) In-Distribution

![](images/62a4b588cb547bcbe6ce4b771a2d62c7c2a853cda3a8ec4e1a89926bd6184718.webp)

Figure 41: **`LIBERO` (4 tasks): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.3.4 `LIBERO` (4 Tasks) Unseen Tasks

![](images/dbe3a00ea36f1e02ec3b8410e87b2c5383b5321d10d5e7dc65d68e30f2bdf558.webp)

Figure 42: **`LIBERO` (4 tasks): unseen tasks.** Final success rate on unseen tasks. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.3.5 `LIBERO` (16 Tasks) In-Distribution

![](images/9835e0db38658a0d06fc37840773b732320b57ffa50a45343794e1ba340e9cc9.webp)

Figure 43: **`LIBERO` (16 tasks): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.3.6 `LIBERO` (16 Tasks) Unseen Tasks

![](images/979da35163551f077564d545e51a8a4e4b5a8ba3c1f9f3df4dc5366a926143cc.webp)

Figure 44: **`LIBERO` (16 tasks): unseen tasks.** Final success rate on unseen tasks. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

### E.3.7 `LIBERO` (64 Tasks) In-Distribution

![](images/a307f6f3c98fcda3d67dff50f152b2405826e3d4aaa06b7ac129b3537189bdbd.webp)

Figure 45: **`LIBERO` (64 tasks): training tasks.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

### E.3.8 `LIBERO` (64 Tasks) Unseen Tasks

![](images/c90060ca4f58b8dd7e192bdb1051a1a5076fdf3d0b72cf49500c5d2aaad98d7f.webp)

Figure 46: **`LIBERO` (64 tasks): unseen tasks.** Final success rate on unseen tasks. Bars show the mean over three seeds with 95% stratified bootstrap CIs.

## E.4 Recipes for Policy Extraction Results

### E.4.1 `MolmoSpaces` (16 Tasks)

![](images/e7a99e81c1606e33b997d3f17ba983e76c04e8bb3bfa2411df8f0dde9c41ed6b.webp)

Figure 47: **`MolmoSpaces` (16 tasks): recipes for policy extraction.** Success rate on the training tasks as a function of normalized training progress, where <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math> denotes the end of post-training. Lines show the mean over three seeds. Shaded regions denote 95% stratified bootstrap CIs.

[^1]: In practice, a task will correspond to following a specific prompt in a specific manipulation environment.

[^2]: We overload notation and condition $\pi$ on $c \in \mathcal{C}$ for simplicity; in practice, if $\pi$ is a VLA, the task conditioning is provided in the form of a language command, and the policy outputs action chunks.
