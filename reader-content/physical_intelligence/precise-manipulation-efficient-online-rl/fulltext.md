---
id: physical_intelligence:precise-manipulation-efficient-online-rl
title: RL Token: Bootstrapping Online RL with Vision-Language-Action Models
source_url: https://www.pi.website/research/rlt
source_sha256: feecf0f5799bcb3775f42d5de5d5832e61eb379bd47b627ad9a0f6c86f3ebf31
ocr_sha256: 2eccc5e7294079d6f57a98af40923e95071f6593ab7dc7cf1a0c57cfba0d6104
---

# RL Token: Bootstrapping Online RL with Vision-Language-Action Models

Charles Xu, Jost Tobias Springenberg, Michael Equi, Ali Amin, Adnan Esmail, Sergey Levine, Liyiming Ke Physical Intelligence
https://pi.website/research/rlt

![](images/d20031645302dfd39e4124cbce5ade5fc0e7ab6f039373769231adf0a538cf85.webp)  
Fig. 1: Our method introduces an “RL token” into the VLA by training an encoder and decoder to produce a compact and meaningful representation from a VLA’s internal features. The extracted representation is then used to train lightweight actor-critic networks with sample-efficient online RL, enabling very precise tasks to be fine-tuned with a few hours or even minutes of robot experience.

Abstract—Vision-language-action (VLA) models can learn to perform diverse manipulation skills “out of the box,” but achieving the precision and speed that real-world tasks demand requires further fine-tuning – for example, via reinforcement learning (RL). We introduce a lightweight method that enables sample-efficient online RL fine-tuning of pretrained VLAs using just a few hours of real-world practice. We (1) adapt the VLA to expose an “RL token,” a compact readout representation that preserves task-relevant pretrained knowledge while serving as an efficient interface for online RL, and (2) train a small actor-critic head on this RL token to refine the actions, while anchoring the learned policy to the VLA. Online RL with the RL token (RLT) makes it possible to fine-tune even large VLAs with RL quickly and efficiently. Across four real-robot tasks (screw installation, zip tie fastening, charger insertion, and Ethernet insertion) RLT improves the speed on the hardest part of the task by up to $3\times$ and raises success rates significantly within minutes to a few hours of practice. It can even surpass the speed of human teleoperation on some of the tasks.

## I INTRODUCTION

General-purpose vision-language-action (VLA) models can learn a wide range of diverse manipulation skills from data. Yet they often struggle in the last millimeter of execution: motions can be slow, successful completion may require pauses and retries, and small errors at critical stages of precise tasks can compound into failure. A natural way to address this challenge is to fine-tune VLAs with reinforcement learning (RL). By practicing on the target task, RL can improve precisely the stages of the task that are most critical for success, which are often the stages most sensitive to small errors and the hardest to cover reliably with demonstrations alone. But real-world robotics operates under a tight budget: every episode takes time, every failure consumes effort and wear, and meaningful adaptation often has to happen within a few hours of practice.

Sample-efficient fine-tuning of VLAs, however, presents major challenges. On one hand, conventional methods for RL training of foundation models [1-3] rely on large-scale data and can be inefficient for rapid online adaptation. On the other hand, data-efficient real-world RL methods [4, 5] typically train much smaller models, which can improve within hours but sacrifice the generalization capabilities of the VLA. The central question, then, is how to leverage the VLA's generalization while achieving the speed and sample efficiency of lightweight online RL.

We introduce a practical recipe that bootstraps fast online reinforcement learning with representations obtained from a pretrained VLA policy. Our key idea is to adapt the VLA so that it exposes a compact interface that can be used for sample-efficient online RL. We achieve this by training the VLA to expose an RL token, a compressed representation that makes task-relevant pretrained knowledge accessible to a lightweight online RL policy. Running RL with this RL token (RLT) creates a simple division of labor: the frozen VLA provides broad perceptual understanding and action recommendations, while the lightweight actor and critic adapt the policy to succeed at the hardest parts of a task online. To make this practical in the sample-efficient real-world regime, our method uses a sample-efficient online RL algorithm to train the small actor and critic networks that use the RL token representation, with an additional regularizer to anchor the actor to the VLA action, so that online RL refines promising behaviors rather than learning from scratch.

We evaluate RLT on four challenging robot manipulation tasks that can require millimeter or sub-millimeter precision: screw installation, zip tie fastening, Ethernet, and charger insertion. Across these tasks, RLT improves both success rate and execution speed within a few hours of online training. The largest gains appear in the critical phases of the tasks, which require high precision and determine task success, where RLT speeds up execution by up to $3\times$ and substantially improves success rates, for example from 20% to 65% for a challenging screw-insertion task. On one of the most dexterous parts of our tasks, policies trained with our method can surpass expert teleoperation speed while maintaining reliability. These results suggest that combining a VLA model with lightweight online RL offers a practical path to high-performance manipulation without extensive task-specific engineering.

## II. RELATED WORK

Vision-language-action models. Behavioral cloning from large demonstration datasets has recently emerged as the dominant paradigm for training generalist robot manipulation policies (see e.g. $[6–11]$ ). Two critical ingredients that have enabled this success are action chunking $[12]$, which predicts multiple actions for sequential open-loop execution, and using expressive output distributions, such as diffusion $[13]$ or autoregressive generation $[6]$, that can capture the multimodality inherent in demonstration data. A further advancement came from using large pretrained vision-language models as a backbone for language-conditioned generalist policies, yielding vision-language-action (VLA) models $[6, 7]$. These models import large web-scale prior knowledge into closed-loop robot policies. Recent work has combined VLA backbones with chunked action generation, either via diffusion $[8]$ or autoregressive tokenization $[14, 15]$, achieving state-of-the-art generalist manipulation. While these policies exhibit impressive generalization capabilities $[9, 16]$, their performance on any given task is ultimately bounded by the quality and coverage of the teleoperation data they were trained on—achieving reliable success on precision-critical tasks remains difficult when demonstrations themselves are noisy or inconsistent.

Real-world reinforcement learning. Reinforcement learning offers a natural way to go beyond the performance ceiling of demonstration data: by practicing on a task, the agent can discover faster, more precise, or more robust strategies that were never demonstrated. In practice, real-world RL for robotics operates under tight sample budgets, since every robot rollout costs time and wear. Off-policy actor-critic methods (e.g. $[17–20]$ ) address this by reusing transitions stored in a replay buffer, and sample efficiency can be pushed further by increasing the update-to-data ratio $[21]$, though regularization may be necessary to avoid instability [22]. Crucially, off-policy methods can also incorporate human demonstration data to bootstrap learning (e.g. [23]), combining the strengths of imitation and RL. A growing body of work has developed practical recipes for deploying RL on physical robots, including autonomous data-collection pipelines [24], efficient learning frameworks such as SERL [4, 25] and RL $^{100}$ [5], and human-in-the-loop variants that allow operators to intervene and provide corrections during autonomous execution [4]. These systems have demonstrated that off-policy actor-critic methods, combined with demonstrations and human corrections, can solve contact-rich manipulation tasks within hours of robot time. However, they typically train small policies from scratch atop standard pretrained visual encoders (e.g., ResNet), forgoing the rich behavioral priors available in modern VLA models. RLT bridges this gap by using a frozen VLA as both the perceptual backbone and the behavioral prior for a lightweight online RL policy.

RL fine-tuning of VLA models. A rapidly growing line of work studies how to improve a pretrained VLA via RL. These approaches vary primarily in what is updated and how the RL signal is incorporated. At one end of the spectrum, several methods update the full VLA model. RECAP $[3]$ trains the entire $\pi_{0.6}^{*}$ model end-to-end using offline RL via advantage-conditioned policy extraction: a distributional value function estimates per-timestep advantages, and the VLA is trained on all collected data—demonstrations, autonomous rollouts, and human interventions—with an optimality indicator that upweights high-advantage actions. By iterating between on-robot data collection and offline RL updates, RECAP more than doubles throughput on complex long-horizon tasks such as espresso making, laundry folding, and box assembly. Other works apply proximal policy optimization (PPO) or variants thereof to VLA fine-tuning (e.g. $[1, 26, 27]$ ), though on-policy methods are difficult to extend to real-world RL in a sample-efficient and scalable fashion. At the other end, lightweight methods avoid updating the full VLA and instead train a small auxiliary module on top of the frozen model. ConRFT $[28]$ freezes the VLA encoder and fine-tunes an action head using a consistency-based training objective together with a learned binary reward classifier, but operates on single-step actions without chunking on short-horizon tasks. Policy Decorator $[29]$ learns a residual policy whose output is scaled by a hand-tuned hyperparameter and added to the frozen VLA's prediction, but has been demonstrated only in simulation with high sample requirements (on the order of millions of steps). Probe-Learn-Distill (PLD) $[30]$ pre-trains a critic with Cal-QL $[31]$ on base-policy rollouts and then learns a single-step residual policy on top of the frozen VLA, optionally distilling the result back into the VLA via supervised fine-tuning. GR-RL $[2]$ takes a multistage approach for specializing a generalist VLA on a long-horizon shoe-lacing task: it first performs offline filtered BC, and then performs online RL by learning a noise predictor that steers the frozen VLA's diffusion process in latent space $[32]$. DSRL $[32]$ similarly operates in the diffusion noise space, learning a latent policy that modulates the denoising process to steer actions toward high-return regions.

RLT shares with these methods the goal of improving a pretrained VLA without the cost of full-model RL, but differs in several key design choices. First, RLT introduces an RL token—a compact readout representation trained to compress the VLA's internal embeddings—that serves as the state observation for a lightweight actor-critic, preserving the VLA's pretrained perceptual structure while enabling efficient online learning. Second, RLT operates over chunked actions aligned with the VLA's native action interface, shortening the effective decision horizon for temporal-difference learning under sparse rewards at high control frequencies—in contrast to single-step methods $[28–30]$ that face a much longer credit-assignment problem. Third, rather than predicting residuals or latent noise, the RLT actor is directly conditioned on the VLA's sampled reference action chunk and regularized toward it, turning online RL into local refinement of a good VLA prior behavior policy rather than unconstrained search or implicit modulation of a diffusion process. Together, these choices enable sample-efficient online RL on real robots—improving both success rate and execution speed within a few hours of practice.

## III. PRELIMINARIES

Vision-language-action models. Large-scale VLA models learn manipulation behaviors from diverse human demonstration datasets spanning tens of thousands of hours, in some cases augmented with non-robot vision-language data [7, 9, 16]. A typical VLA comprises two components: (i) a VLM backbone, i.e., a vision-language model that encodes multimodal inputs (images, language instructions, and proprioceptive state) into a shared token sequence, and (ii) an action expert, i.e., a diffusion-based module that attends to the backbone tokens and generates continuous actions through iterative denoising. We build on the $\pi_{0.6}$ model [33]. Given up to four camera images, a language instruction $\ell$, and proprioceptive state $\mathbf{s}_t^{\mathrm{p}}$, $\pi_{0.6}$ produces an action sequence (referred to as an action chunk): $\tilde{\mathbf{a}}_{t:t + H - 1} = (\tilde{\mathbf{a}}_t,\dots ,\tilde{\mathbf{a}}_{t + H - 1})\in \mathbb{R}^{H\times d}$, a sequence of $H = 50$ actions corresponding to 1s of control. We write $\pi_{\mathrm{vla}}$ for the chunked policy produced by the pretrained VLA. In practice, the robot executes only a prefix of this chunk open loop (e.g., the first 20 steps) before re-planning from a new observation. Due to the difficulty of some tasks (e.g., high-precision tasks) it can be challenging to collect large amounts of high-quality imitation learning data at scale for them, limiting the VLA's performance on these tasks. This motivates the online RL refinement method we develop in the next section.

Reinforcement learning and actor-critic methods. We formulate robot control as a Markov decision process (MDP) $(\mathcal{S},\mathcal{A},p,r,\gamma)$, where $\mathcal{S}$ is the state observation space, $\mathcal{A}$ is a continuous action space, $p(\mathbf{s}_{t + 1}\mid \mathbf{s}_t,\mathbf{a}_t)$ denotes the transition dynamics, $r(\mathbf{s}_t,\mathbf{a}_t)$ is the reward function, and $\gamma \in [0,1)$ is the discount factor. The goal of RL is to learn a policy $\pi (\mathbf{a}_t\mid \mathbf{s}_t)$ that maximizes the expected discounted return: $J(\pi) = \mathbb{E}_{\tau \sim \rho_{\pi}}\left[\sum_{t = 0}^{T}\gamma^{t}r_{t}\right]$, where $\rho_{\pi}(\tau)$ denotes the trajectory distribution induced by policy $\pi$. We assume access only to a sparse binary reward: a human supervisor labels the end of each episode as success or failure, and we set $r_{T}=1$ for success and $r_{T}=0$ otherwise. The action-value function of a policy $\pi$ is $Q^{\pi}(\mathbf{s}_{t},\mathbf{a}_{t})=\mathbb{E}_{\tau\sim\rho_{\pi}}\left[\sum_{t'=t}^{T}\gamma^{t'-t}r_{t'}\mid\mathbf{s}_{t},\mathbf{a}_{t}\right]$. In our setting, both policies and critics operate over action chunks $\mathbf{a}_{t:t+C-1}=(\mathbf{a}_{t},\ldots,\mathbf{a}_{t+C-1})\in\mathbb{R}^{C\times d}$, where C denotes the RL chunk length (and H denotes the chunk horizon predicted by the VLA). We choose C<H to give the policy the ability to be more reactive. We define the chunked policy as $\pi(\mathbf{a}_{t:t+C-1}\mid\mathbf{s}_{t})$ together with the corresponding chunk-level C-step estimate of the value $Q^{\pi}(\mathbf{s}_{t},\mathbf{a}_{t:t+C-1})=\sum_{t'=t}^{t+C-1}\gamma^{t'-t}r_{t'}+\gamma^{C}\mathbb{E}_{\mathbf{a}'\sim\pi|\mathbf{s}_{t+C}}[Q^{\pi}(\mathbf{s}_{t+C},\mathbf{a}')]$. We build on classic off-policy actor-critic methods [17, 19, 34] that jointly train a stochastic actor $\pi_{\theta}$ and a critic $Q_{\psi}$. Crucially, learning is off-policy, using transitions stored in a replay buffer B, regardless of the policy that generated them. This property is essential in our setting, where B aggregates data from the VLA policy, the RL learner, and human teleoperated interventions.

## IV. REINFORCEMENT LEARNING FROM RL TOKEN

Figure 1 summarizes our recipe for enabling fast and stable online RL from pretrained VLA models with RLT. The core idea is to maximally utilize the pretrained VLA to improve the efficiency of the RL training process. Training the entire VLA with online RL could be too compute- and sample-inefficient to produce an improved policy in just a few hours. Instead, we use the frozen VLA to provide the RL state representation, to supply reference actions and to guide exploration toward actions close to its own predictions, while still using a small actor and critic network. We first adapt the VLA on a small amount of task-specific demonstration data, both to improve its initial task policy and to expose an RL token for downstream RL. We then freeze the VLA and train lightweight off-policy actor and critic networks online, conditioning on both the RL token representation and the VLA's reference actions, and regularize the learned policy to stay close to the VLA model. Our method turns online RL into local refinement of promising behaviors rather than unconstrained search. This design gives the online RL method the efficiency of a small actor-critic algorithm, while retaining the representation and behaviors of the pretrained VLA model.

## A Adapting the VLA to expose an RL interface

Sample-efficient online RL depends critically on the choice of state representation. Applying RL directly to the full VLA model is a poor match for rapid real-world adaptation: the representation is high-dimensional, and online updates to the billion-parameter model are both computationally expensive and sample-inefficient. At the same time, we would like to utilize the representation already contained inside a VLA after pretraining, since it was trained on large-scale web and robotic data and already contains information useful for generating actions for many tasks. However, it is generally not obvious which features from a transformer-based VLA make up a good representation for online RL and the embeddings in each transformer layer are high-dimensional. Our goal therefore is to compress the VLA representation into a compact embedding for RL that preserves task-relevant information while remaining small enough for lightweight online actor-critic learning.

![](images/b60a3cde31e0d6da9055f56b4fcf4823aa2e673886b427b1a671696b43415595.webp)  
Fig. 2: Details on RL token extraction. RLT adds an encoder-decoder transformer to a pretrained VLA. It produces a compressed embedding of the VLA representation (the RL token). This representation then enables data and parameter efficient fine-tuning during online RL.

We achieve this by adding an RL token (Fig. 2): a learned readout embedding that summarizes the VLA's knowledge into a small vector serving as the RL state. Concretely, we obtain the RL token from a small additional transformer that we add to the pretrained VLA. We train this transformer in an encoder-decoder [35] fashion, with the last input to the encoder being the RL token. Because the representation for the RL token must retain enough information to enable the decoder to reconstruct the inputs, it acts as a bottleneck. Let $\mathbf{z} = f(s, \ell; \theta_{\mathrm{vla}})$ denote the final-layer token embeddings produced by the pretrained VLA for state s and language instruction $\ell$. The embeddings z decompose into $z_{1:M} = \{z_1, \ldots, z_M\}$, where each $z_i$ corresponds to the embedding for one input token. We append a learned embedding $\mathbf{e}_{\mathrm{rl}} = \mathbf{e}_{\phi} (<\mathrm{rl}>)$ to the sequence and process the augmented sequence with a lightweight encoder transformer $g_\phi$. The encoder output at the special-token position, denoted as $z_{rl}$, is our RL token $^{1}$

$$
\mathbf {z} _ {\mathrm{rl}} = g _ {\phi} \big ([ \mathbf {z} _ {1: M}, \mathbf {e} _ {\mathrm{rl}} ] \big) _ {M + 1}.\tag{1}
$$

A decoder transformer $d_{\phi}$ with a linear output projection $h_{\phi}$ is then trained to autoregressively reconstruct the original embeddings from $z_{rl}$. Let $\bar{\mathbf{z}}_{i} = \operatorname{sg}(\mathbf{z}_{i})$ denote the stop-gradient operation applied to VLA embeddings, then the autoregressive reconstruction objective on the demonstrations D is given as:

$$
\mathcal {L} _ {\mathrm{ro}} = \mathbb {E} _ {\mathcal {D}} \Big [ \sum_ {i = 1} ^ {M} \big | \big | h _ {\phi} \big (d _ {\phi} ([ \mathbf {z} _ {\mathrm{rl}}, \bar {\mathbf {z}} _ {1: i - 1} ]) \big) _ {i} - \bar {\mathbf {z}} _ {i} \big | \big | ^ {2} \Big ].\tag{2}
$$

We train the parameters $\phi$ on a small task-specific demonstration dataset with the VLA considered frozen with respect to $L_{ro}$, and (optionally) combine it with supervised fine-tuning of the VLA ( $\theta_{vla}$ ). Afterwards, both $\theta_{vla}$ and $\phi$ are frozen, and online RL operates on the RL token representation $z_{rl}$.

## B Online RL to refine VLA action chunks

After the initial adaptation stage we freeze both the VLA and the RL token representation. We then train lightweight actor $(\pi_{\theta})$ and critic $(Q_{\psi})$ networks online. Their inputs x combine the RL token with any additional information useful to enable closed-loop control (e.g. the proprioceptive state of the robot). The critic model estimates the value of the state and action: $Q_{\psi}(\mathbf{x}, \mathbf{a}_{1:C}) \in \mathbb{R}$. Notably, rather than generating actions from scratch, the RL actor $\pi_{\theta}(\cdot | \mathbf{x}, \tilde{\mathbf{a}}_{1:C})$ is trained to refine action sequences $\tilde{a}_{1:C}$ (referred to as action chunks) proposed by the VLA.

Training the critic. Our critic $Q_{\psi}(\mathbf{x}, \mathbf{a}_{1:C})$ takes as input the state and the action chunk $a_{1:C}$. We train the critic with standard off-policy temporal-difference learning on action chunk transitions sampled from the replay buffer B:

$$
\begin{array}{r l} & {\mathcal {L} _ {Q} = \mathbb {E} _ {(\mathbf {x}, \mathbf {a} _ {1: C}, \mathbf {x} ^ {\prime}) \sim \mathcal {B}} \Big [ \big (\hat {Q} - Q _ {\psi} (\mathbf {x}, \mathbf {a} _ {1: C}) \big) ^ {2} \Big ],} \\ & {\hat {Q} = \sum_ {t ^ {\prime} = 1} ^ {C} \gamma^ {t ^ {\prime} - 1} r _ {t ^ {\prime}} + \gamma^ {C} \mathbb {E} _ {\mathbf {a} ^ {\prime} \sim \pi_ {\theta}} \Big [ Q _ {\psi^ {\prime}} (\mathbf {x} ^ {\prime}, \mathbf {a} ^ {\prime}) \Big ].} \end{array}\tag{3}
$$

where the input state is $\mathbf{x} = (\mathbf{z}_{\mathrm{rl}}, \mathbf{s}^{\mathrm{p}})$, and $s^{p}$ denotes the proprioceptive state information, $\mathbf{z}_{\mathrm{rl}}(\mathbf{s})$ denotes the RL token extracted for state s; $x'$ denotes the next input state; $a' \sim \pi_{\theta}$ denotes taking a sample from the RL policy. In practice, we follow TD3 [19] and $\psi'$ are the parameters of the target network.

Training the RL Policy. Our actor network $\pi_{\theta}(\cdot|\mathbf{x},\tilde{\mathbf{a}}_{1:C})$ produces a Gaussian action distribution over action chunks. It takes in the input state and a reference action chunk $\tilde{a}_{1:C}$, and produces the action distribution:

$$
\pi_ {\theta} \left(\mathbf {a} _ {1: C} \mid \mathbf {x}, \tilde {\mathbf {a}} _ {1: C}\right) = \mathcal {N} \left(\mu_ {\theta} \left(\mathbf {x}, \tilde {\mathbf {a}} _ {1: C}\right), \sigma^ {2} \mathbf {I}\right),\tag{4}
$$

where, as before, $\mathbf{x} = (\mathbf{z}_{\mathrm{rl}}, \mathbf{s}^{\mathrm{p}})$. Conditioning on $\tilde{a}$ exposes the actor directly to the VLA's predicted actions, so that online RL refines a strong initial proposal rather than learning from scratch. A second benefit is that the sampled reference chunk preserves mode information from the VLA's multimodal action distribution, which would otherwise be difficult for a unimodal Gaussian actor to recover [36]. We further stabilize learning by regularizing its action toward the reference action. Concretely, we optimize the actor to maximize critic value while staying close to the VLA reference chunk $\tilde{a}$, similar in spirit to KL-regularized RL methods (see e.g. [20, 37–40]). This effectively turns online RL into local action editing around the VLA generated action distribution, rather than an unconstrained search over high-dimensional action chunks. The objective for learning the RL policy is given as

$$
\begin{array}{c} \mathcal {L} _ {\pi} (\theta) = \mathbb {E} _ {\underset {\mathbf {a} _ {1: C} \sim \pi_ {\theta}} {\mathbf {s} \sim \mathcal {B}}} \left[ - Q _ {\psi} (\mathbf {x}, \mathbf {a} _ {1: C}) + \beta \left\| \mathbf {a} _ {1: C} - \tilde {\mathbf {a}} _ {1: C} \right\| _ {2} ^ {2} \right], \\ \tilde {\mathbf {a}} _ {1: C} \sim \pi_ {\mathrm{vla}} (\cdot | \mathbf {s}, \ell), \end{array}\tag{5}
$$

where the coefficient $\beta$ controls how strongly the actor is regularized towards the sampled VLA action.

Reference action dropout. A practical failure mode of reference-action conditioning is that the actor may simply copy $\tilde{a}$ instead of learning to improve it. This is especially likely before the critic becomes informative, since both conditioning on $\tilde{a}$ and regularizing towards it encourage the actor to remain close to the VLA proposal. To prevent this, we apply reference action dropout: for a random subset of transitions in each training batch, we replace the reference chunk with zeros before passing it to the actor. This forces the actor to maintain an independent action-generation pathway, while still allowing it to exploit the VLA action distribution whenever the reference chunk is present. In practice, once the critic provides useful signal, the actor naturally learns to deviate from the reference whenever doing so increases predicted value.

## V THE COMPLETE SYSTEM

Algorithm 1 summarizes our full training loop. After an initial warmup stage to collect episodes with the base VLA policy, training alternates between collecting experience on the robot and performing off-policy actor-critic updates from replay. The replay buffer aggregates VLA warmup data, online RL rollouts, and optional human interventions. In addition, a human supervisor provides sparse success/failure labels. The steps are described in detail below.

Warmup. After training the RL token representation (Sec. IV-A), we pre-fill the replay buffer B by rolling out the VLA reference policy for $N_{warm}$ environment steps. This gives the critic an initial learning signal and ensures that online RL begins from competent VLA behavior.

Rollout. At each action chunk boundary during online collection, the frozen VLA produces a reference chunk $\tilde{a}_{1:H}$ and the RL token module extracts $z_{rl}$. The actor then outputs an action chunk $\mathbf{a}_{1:C} \sim \pi_{\theta}(\cdot \mid \mathbf{x}, \tilde{\mathbf{a}}_{1:C})$. To accelerate learning of contact-rich or safety-critical behaviors, a human operator may optionally intervene by providing teleoperated commands $a_{1:C}^{h}$ that overwrite the actor output for the duration of the intervention. When this occurs, the intervention replaces the VLA reference in the replay buffer. In all cases, each transition stored in B includes the executed action and the corresponding reference, enabling the actor to learn from both autonomous rollouts and human corrections.

Subsampling Action Chunks. While the RL policy uses an action chunk length of C, we obtain observations for each intermediate step. We can thus increase data and improve learning efficiency by storing intermediate steps into the replay buffer. Concretely we pick a stride of 2 and save transitions corresponding to $<x_{0}, a_{0:C}>$, $<x_{2}, a_{2:C+2}>$,< $x_{4}, a_{4:C+4} >, \ldots$ to the replay buffer. Note that, due to the off-policy nature of our RL algorithm we can use all action chunks (including VLA-generated actions and human interventions).

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 RLT

Require: Frozen VLA backbone $f_{\theta_{vla}}$ and VLA action distribution $\pi_{vla}$; demo data $\mathcal{D}$, chunk length $C$, replay buffer $\mathcal{B}$, warmup steps $N_{warm}$, ratio $G$, VLA fine-tuning weight $\alpha$, policy constraint $\beta$.

1: Train RL token and (optionally) fine-tune the VLA
2: Train $\phi$ using $\mathbf{z}_i = f_i(\mathbf{s}, \ell, \theta_{vla})$, $\mathbf{z}_{\text{rl}} = g_\phi([\mathbf{z}_{1:M}, \mathbf{e}_{\text{rl}}])_{M+1}$, and $\theta_{vla}$ (only if $\alpha &gt; 0$).

$\mathcal{L}_{\text{ro}}(\phi) = \mathbb{E}_{\mathcal{D}} \left[ \sum_{i=1}^{M} \left| \left| h_\phi(d_\phi([z_{\text{rl}}, \bar{z}_{1:i-1}]))_i - \bar{z}_i \right|^2 \right. \right]$.

3:
$\phi, \theta_{vla} = \arg\min_{\phi, \theta_{vla}} \mathcal{L}_{\text{ro}}(\phi) + \alpha \mathcal{L}_{\text{vla}}(\theta_{vla})$

4: Train RL actor and critic
5: Initialize critic $Q_\psi$ and RL Policy $\pi_\theta$.

6: for environment steps $t = 0, C, 2C \ldots$ do
7: Sample VLA reference chunk $\tilde{\mathbf{a}}_{t:t+C-1} \sim \pi_{vla}(\mathbf{s}_t)$.

8: Form RL state $\mathbf{x}_t = (\mathbf{z}_{\text{rl}}(\mathbf{s}_t), \mathbf{s}_t^p)$.

9: $\mathbf{a}_{t:t+C-1} \leftarrow \begin{cases} a^{\text{human}} &amp; \text{if intervention} \\ \tilde{a}_{t:t+C-1} &amp; \text{if } t &lt; N_{\text{warm}} \\ \sim \pi_\theta(\cdot | x_t, \tilde{a}) &amp; \text{otherwise} \end{cases}$

10: Execute $a_{t:t+C-1}$ and observe $r_t, s_{t+1}, s_{t+1}^p$

11: $\tilde{a}_{t:t+C-1} \leftarrow a^{\text{human}}$ if intervention
12: Store transition in $\mathcal{B}$: $\langle x_t, a_{t:t+C-1}, \tilde{a}, r_t, x_{t+1} \rangle$

13: for $g = 1, \ldots, G$ do
14: Sample batch of data $b \sim \mathcal{B}$.

15: Compute target Q values

$\hat{Q} = \sum_{t'=1}^{C} \gamma^{t'-1} r_{t'} + \gamma^C E_{a'~\pi_\theta}[Q_{\psi'}(x', a')]$

16: Train Critic with TD backup (Eq. (3))
$\mathcal{L}_Q(\psi) = E_b[(\hat{Q} - Q_\psi(x, a))^2]$

17: Train Policy $a \sim \pi_\theta(\cdot | s, \tilde{a})$ (Eq. (5))
$\mathcal{L}_\pi(\theta) = E_b[-Q_\psi(x, a) + \beta \|a - \tilde{a}\|_2^2]$

18: end for
19: end for
</div>

Update. Policy updates are performed off-policy from the replay buffer according to Algorithm 1. To remain compute and time-efficient during training, we perform the rollouts and learning asynchronously. In practice, we perform two critic updates for each actor update, and begin learning shortly after the warmup phase. We use a high update-to-data ratio of 5, which is essential in the low-data online regime.

![](images/d3bdc22100a2b9217c08374b2fef88568ecb68edec95eb4b7b87605b66466c02.webp)  
Fig. 3: The tasks in our experiments: each task contains a critical phase that requires high precision: (top) using a screwdriver to install a screw, (middle) fastening a zip tie, (bottom) plugging in an Ethernet cable and plugging in a charger.

Targeted improvement of critical phases. For practicality and efficiency of learning, we apply RLT to improve the critical phase of each task we consider – corresponding to the most difficult sections which require high-precision – and let the base VLA perform the easier parts of the task. Concretely, each episode starts by executing the base model. During data collection, a human operator can then choose at which point to hand the control from the base VLA to the RL policy. This is analogous to human intervention decisions in interactive imitation learning $[41]$. Our system then applies RL to the chosen task segment, storing and training on transitions during this critical phase, until receiving a terminal signal from the human operator that indicates success or failure of the RL task. This concentrates data collection and credit assignment on the part of the behavior where online adaptation matters most. To enable autonomous execution at test time, we can conclude training with a final short fine-tuning phase of the VLA where we ask it to additionally predict when to hand over execution to the RL policy (using the human interventions as labels). We can then automatically trigger the switch of policies at test-time.

## VI. REAL-WORLD EXPERIMENTS

We evaluate RLT on four real-world manipulation tasks that require dexterous control and sub-millimeter precision. A pretrained VLA provides a strong initialization for most parts of these tasks, but success and speed ultimately depend on refining the critical contact-rich phase that demands the most precision. Our experiments test whether our method can deliver such improvements under the practical constraints that motivate the method: limited robot interaction time, sparse human supervision, and lightweight online learning.

We structure the evaluation around the following questions:

Q1. Can RLT improve manipulation performance over the base VLA model?

Q2. How does RLT compare to alternative RL approaches on these tasks?

Q3. How much does each component of the method—the RL token, chunked action prediction, policy regularization, and reference-action pass-through—contribute to the method's performance?

Q4. Does RLT enable the policy to discover a better strategy and how does its strategy compare to the original demonstration data?

## A Tasks and Setup

We evaluate our method on the following tasks (Fig. 3):

\- Screw installation. The robot must use an electric screw-driver to drive an M3 screw into a threaded receptacle. This requires sub-millimeter alignment between the screw head and screwdriver tip. The task is especially difficult because (1) the screw may not always sit perfectly upright, (2) when holding the screwdriver, any rotation of the end effector is amplified by the 10 cm distance between the screwdriver tip and the grasp point, and (3) critical visual cues are visible primarily from the wide-angle wrist camera on the opposite arm, presenting a challenging perceptual problem.

\- Zip tie fastening. The robot must thread a zip tie tail through its narrow locking slot. This task involves coordinated bimanual control of a deformable object with tight tolerances. Successful insertion requires inferring the position of the tip and slot solely from the wrist cameras and executing with millimeter precision.

\- Ethernet insertion. The robot must insert an Ethernet connector into a recessed port. This requires accurate positional and angular alignment, followed by a firm and decisive insertion motion. Small orientation errors or hesitant contact typically cause the connector to catch on the housing rather than insert into the port, making success sensitive to both precision and contact dynamics.

\- Charger insertion. The robot must align and insert a charger into a power strip. The task is difficult because the policy must achieve centimeter-level alignment while not always having clear observability of the prongs and socket. Small alignment errors often lead to repeated probing or failed insertion attempts.

Each task includes grasping, repositioning, and alignment, and spans 30–120 s (at 50 Hz roughly 1500–6000 control steps). For each task, we identify the critical phase—the insertion, fastening, or rotation segment—where precision requirements are the highest and where the base VLA most frequently slows down or fails. These phases typically last 5–20 s (250–1000 control steps).

Critical-phase evaluation. Since our method is designed to improve exactly these critical phases, we first focus our evaluation on comparing methods and ablations only on the critical phase. In this setting, episodes begin after being reset to a partially completed task state right before the critical phase, using a slightly randomized set of initial configurations. For example, in zip tie fastening, the robot begins already holding the two ends of the zip tie before the insertion attempt begins. This setup isolates the precision-critical segment where RL is expected to matter most, and reduces confounding variance from earlier phases of the task, such as grasping and transport, which are already handled reasonably well by the base VLA. Each agent is evaluated over 50 episodes per task in this controlled setting.

Full-task evaluation. Controlled critical-phase evaluation is useful for isolating the bottleneck that our method is designed to improve, but it does not capture the full variability of long-horizon execution. We therefore additionally evaluate full-task performance in a more realistic setting, where the robot starts from its “home position”, executes the earlier stages of the task with the base policy, and enters the critical phase under the state variation induced by that execution. This setting is substantially harder, since the RL-improved behavior must remain effective under the broader distribution of states produced by the preceding policy. For the full-task training, we start by having RL focus on the critical phase with small randomization, and then move on to the full-task setting.

Experiment Details. The RL policy inputs consist of the RL token (produced from two wrist camera images and one base-camera image), and additional proprioceptive state. Depending on the task, this auxiliary state may include joint position (screw), end-effector pose (zip tie, Ethernet and charger). We use $\pi_{0.6}$ [33] as the base VLA policy. The robot runs at a control frequency of 50 Hz. With a 14-dimensional per-timestep action space, this corresponds to a 140-dimensional chunked action for the RL actor. We provide more implementation details in App. B.

## B Baselines and Ablations

We start from a pretrained VLA model $\pi_{0.6}$ [33]. For each task, we collect 1–10 hours of teleoperated demonstrations. We then fine-tune the VLA model while training our RL token representation. This produces the base VLA policy that we use throughout all of the experiments. We run RL training for between 400 and 1000 episodes depending on the task difficulty. Excluding reset and various overhead, each of the experiments produces approximately 15 minutes to 5 hours of actual robot data. We measure the performance in terms of the success rate on each task, judged by a binary reward signal from a human operator. We also report throughput, the number of successful task completions per 10 minute interval, in order to evaluate improvements in terms of both robustness and speed. We evaluate all tasks on their critical phases, and we evaluate the two harder tasks—the screw and zip tie tasks—in the full-task setting.

We compare RLT to four baseline methods that improve policies from experience. For fair comparisons, we train each RL method with the same amount of data (see App. C).

\- HIL-SERL [4]: Like our method, HIL-SERL trains a small actor and critic with a combination of experience and interventions, but unlike RLT, it does not use representations from a pretrained VLA, instead using a simple ResNet encoder pretrained for standard computer vision tasks.

\- Probe-Learn-Distill [30]: PLD learns a residual policy that outputs a residual for each single-step action. It scales the residual by a hyperparameter and sums it with one step from the frozen VLA's action prediction to execute.

\- DSRL [32]: DSRL learns an online RL policy in the latent noise space of a flow VLA model. It “steers” the VLA action generation by selecting the noise to feed into the frozen VLA model’s action generator. This method implicitly constrains exploration to those actions that can be generated by the VLA, and explores among its modes.

\- DAgger [41, 42]: We fine-tune the base VLA model on the human intervention data collected during our training.

We also isolate the contribution of each component of our method by removing them individually:

\- w/o RL token: Replace the RL token with a frozen, ImageNet pretrained ResNet-10 encoder from [25].

\- w/o Chunk: The RL policy outputs single-step actions (C=1) instead of action chunks. Because this policy needs to run at 50 Hz and querying the base VLA model at 50 Hz would be infeasible, we have to replace the RL token with the ResNet-10 encoder.

\- w/o BC Regularizer: Set $\beta = 0$ in Eq. (5); the policy is trained with the $Q$ -function alone.

\- w/o Pass-Through: Remove $\tilde{a}$ from the policy input in

![](images/b4942061db27431f2547517509b986cee68ce3f192c4b98fb4b52710a480ab25.webp)

![](images/b00fd27e8d3d8530c6a1498fc8f7d59fb62ee76d15aaa4db1a68c7f13603251e.webp)

![](images/959f9ac891dab98b649f4ebda5fc35219111f06a805b59071e24284680991f96.webp)

![](images/fd003807762fca1f63dd149f1430d2e92a73c814493ca2f63969c5e6e1c38b56.webp)

![](images/e515749184f1d420136b4381b64f9725d29754a459768667187a6fb471d2df61.webp)

![](images/756eed2a0d9ad3a22aa1054d3e84cecd661550e427fe75476345657ee6f953e0.webp)  
Fig. 4: RLT increases throughput significantly over the base VLA policy, improving both the speed and consistency of the critical phase of each task. The improvement is especially pronounced for the harder tasks where the VLA policy is prone to making mistakes.

![](images/86f8943b7ee53d9a5b016c7f1aec8156a66a635925a9f923d578db05f07e38df.webp)  
Fig. 5: RLT can boost success rates across multiple tasks. Where the VLA is already competent (e.g., the Ethernet task) it maintains success rate and increases throughput. For tasks that are challenging for the base VLA policy (screwdriver and zip tie) RLT leads to a significant improvement in success.

![](images/de4058a54456be071124cb58949d1f66da954dc233fcd839a34be0c0b1101ed4.webp)

![](images/2cc5beb0210df4bc92df4ee3c7e3200be97b709f9ff98065e53597d6fd55a8e3.webp)  
Fig. 6: Comparison to other RL algorithms. We compare RLT against several baselines from the recent RL literature. Methods that consider only single actions, rather than action chunks, (HIL-SERL, PLD) perform poorly. DSRL leads to high success but significantly lags behind in throughput.

Eq. (4); the RL actor generates actions from state and RL token alone.

## C Experimental Results

Q1: Does online RL improve over the base VLA policy? We evaluate our method in two regimes: the controlled setting that isolates the critical phase and the full-task setting that requires the RL policy to be more robust. Online RL improves success rate and execution speed of the base model in both settings. In the controlled setting, RLT consistently improves the critical phase of all four tasks. Even on the relatively easier charger and Ethernet tasks, where the base policy already achieves good reliability, the policy learned by RLT is about $3\times$ faster in the critical phase. The boost to success rate is more pronounced on the harder zip tie and screwdriver tasks. In the full-task evaluation, overall success rates are lower due to compounding errors from earlier parts of the task (grasping/lifting objects etc.), but RLT still improves the success rate by 40% on the screwdriver task and 60% on the zip tie task.

Q2: How does RLT compare to alternative methods? As shown in Fig. 6, RLT results in a significant boost to throughput compared to baselines. We compare against four baselines on the Ethernet task. HIL-SERL and PLD—both single-step online RL methods—fail to learn effectively on this task, which spans hundreds of steps with a sparse reward. Without action chunking, the horizon of the task is very long, and the value function updates are ineffective at propagating the sparse reward signal. For this simpler task, DAgger and DSRL achieve success rates comparable to RLT (Fig. 6), but provide significantly less improvement in terms of speed. DAgger is an imitation learning method, and is limited to the speed of the human demonstrations and interventions. DSRL is an RL method that strongly constrains the policy to remain close to the base VLA, providing stable training but comparatively less potential for improvement. In contrast, RLT matches the base policy's high success rate while reducing mean steps to completion by $2\times$ over the base policy.

Q3: How much does each component contribute? All four design choices—RL token, action chunks, the BC regularizer, and reference-action pass-through—contribute meaningfully. We validate that each component of our recipe provides a positive contribution (Fig. 7): replacing the RL token with a

![](images/d6c88c48d4dbd10d96dce7edf63ef43d3c47c5e86ef52e8d6b0a43e968d013b9.webp)  
Fig. 7: Throughput at different points in training for Ethernet task. The ablation study shows that each part of our method is important for good performance, and the full system learns fastest and performs best at the end. Notably, RLT outperforms the alternative policy after consuming only 5 minutes of data on the critical part of the task (total experiment time $\sim$ 40mins). Dropping the reference action from the actor input (“w/o Pass-Through”) still allows reaching the best final performance, but at the cost of slower learning and significantly more failures over the course of training.

![](images/b46ececc5803e70f68ed6ce06fe68b0d692a9ba2c5c7f2397c25176f73ab9e62.webp)  
Fig. 8: Success rate evaluation during training for the Ethernet task. RLT quickly matches the success rate of the VLA policy on the Ethernet insertion task, while boosting throughput. Not using the reference-action pass-through or not using the RL token leads to slower learning.

ResNet-10 encoder reduces throughput by 50%, confirming that our token encodes manipulation-relevant structure that an off-the-shelf encoder trained on standard computer vision tasks does not provide. Replacing chunks (C=10) with single-step actions dramatically increases the effective horizon of the task, since the value function needs to perform credit assignment over a much longer horizon. It also would make it infeasible to run our method with the RL token. In practice, the single-step variant cannot reliably match the base policy performance. Removing the BC regularizer ( $\beta=0$ ) causes the largest single drop in performance, since it forces the actor to explore the full action space with only gradients from the Q-function. Removing the reference-action pass-through slows down learning, leads to early exploration drift, and occasionally degenerate behaviors. This ablation does eventually match the performance of RLT for this simpler task, but experiences more failures during the training process, as seen on the learning curve in Fig. 7.

Q4: Does RLT lead to more effective emergent strategies? Beyond aggregate metrics, the effect of online RL is a qualitative change in how the robot performs the task. On the critical phase for the Ethernet task, we visualize the distribution of speeds for the teleoperated demonstrations, the base policy, and the final RL policy (Fig. 9). The base

![](images/8918c3f424072999396bfd6967a8d25c44617676bb1656b771e420b710587529.webp)  
Fig. 9: Speed on the Ethernet task. RLT significantly improves the speed of the Ethernet task. The final policy is faster even than the demonstrations produced by expert teleoperators, and significantly faster than the base VLA model. Half of the RL episodes during the critical insertion phase (yellow) are faster than all of the teleoperated demonstrations (green).

VLA frequently exhibits “probing” behavior near contact: it approaches the target, retreats slightly, readjusts, and attempts again—sometimes cycling through several such attempts before succeeding. RLT instead approaches the port, and inserts the connector in a fluid motion. Even when it fails on the first attempt, RLT applies pressure and wiggles the connector slightly to exploit compliance, leading to faster insertion. This behavior is not seen in the demonstration data and emerges purely from online exploration, illustrating that the method can go beyond imitating human strategies.

## VII. CONCLUSION

We presented RLT, a method for fast online RL on top of representations extracted from a large pretrained VLA. By training the VLA to expose a compact representation, our method enables a lightweight actor and critic to improve highly precise and delicate tasks with just a few hours of real-world practice. Across four difficult tasks that require precision and speed, RLT consistently improves both the success rate and execution speed, achieving up to $3\times$ speedup on the hardest phase of each task and, in some cases, surpassing expert human teleoperation speed through strategies that emerge from online RL.

While RLT provides fast and efficient learning, it does require additional human intervention during training to provide reward signals, intervention corrections, and switching between RL (for the critical phase) and the base policy (for the other phases). In principle, some of these components can be automated, for example by using reward models and progress prediction. Developing a fully autonomous RL improvement pipeline based on RLT is a promising direction for future work. More broadly, we believe that our method represents an important step toward robotic systems that not only learn from demonstration data, but can improve directly on the job. When improvement is fast and reliable, it is enough for the pretraining phase of the VLA to simply provide a good initialization for downstream exploration, while the most successful and performant strategy can be discovered through reinforcement learning. We hope that RLT will serve as a step toward this future.

## ACKNOWLEDGMENTS

Robotics is a team effort. We are grateful to all of the people at Physical Intelligence who contributed to the many facets of this work, including hardware, data collection, robot operations, and robot infrastructure. We thank Liam Murphy and Cameron Myers for their help on the gripper design. We thank the robot operators and the operation and annotation team at PI. We thank Connor Jacobsen for help with the website and blog post, Brian Ichter for help with figures, Kyle Vedder for proofreading, Claudio Guglieri for help with visualizations for the blog post, and Donald Jewkes and Thomas Burton for help with filming and editing of the video.

## REFERENCES

[1] Haozhan Li, Yuxin Zuo, Jiale Yu, Yuhao Zhang, Zhao-hui Yang, Kaiyan Zhang, Xuekai Zhu, Yuchen Zhang, Tianxing Chen, Ganqu Cui, Dehui Wang, Dingxiang Luo, Yuchen Fan, Youbang Sun, Jia Zeng, Jiangmiao Pang, Shanghang Zhang, Yu Wang, Yao Mu, Bowen Zhou, and Ning Ding. Simplevla-rl: Scaling vla training via reinforcement learning. arXiv preprint, arXiv:2509.09674, 2025. 1, 2

[2] Yunfei Li, Xiao Ma, Jiafeng Xu, Yu Cui, Zhongren Cui, Zhigang Han, Liqun Huang, Tao Kong, Yuxiao Liu, Hao Niu, Wanli Peng, Jingchao Qiao, Zeyu Ren, Haixin Shi, Zhi Su, Jiawen Tian, Yuyang Xiao, Shenyu Zhang, Liwei Zheng, Hang Li, and Yonghui Wu. Gr-rl: Going dexterous and precise for long-horizon robotic manipulation, 2025. URL https://arxiv.org/abs/2512.01801. 2

[3] Physical Intelligence. $\pi_{0.6}^{*}$: a VLA That Learns From Experience, 2025. URL https://arxiv.org/abs/2511.14759.1, 2

[4] Jianlan Luo, Charles Xu, Jeffrey Wu, and Sergey Levine. Precise and dexterous robotic manipulation via human-in-the-loop reinforcement learning. arXiv preprint arXiv:2410.21845, 2024. 1, 2, 7

[5] Kun Lei, Huanyu Li, Dongjie Yu, Zhenyu Wei, Lingxiao Guo, Zhennan Jiang, Ziyu Wang, Shiyu Liang, and Huazhe Xu. Rl-100: Performant robotic manipulation with real-world reinforcement learning, 2026. URL https://arxiv.org/abs/2510.14830.1, 2

[6] Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, Pete Florence, Chuyuan Fu, Montse Gonzalez Arenas, Keerthana Gopalakrishnan, Kehang Han, Karol Hausman, Alex Herzog, Jasmine Hsu, Brian Ichter, Alex Irpan, Nikhil Joshi, Ryan Julian, Dmitry Kalashnikov, Yuheng Kuang, Isabel Leal, Lisa Lee, Tsang-Wei Edward Lee, Sergey Levine, Yao Lu, Henryk Michalewski, Igor Mordatch, Karl Pertsch, Kanishka Rao, Krista Reymann, Michael Ryoo, Grecia Salazar, Pannag Sanketi, Pierre Sermanet, Jaspiar Singh, Anikait Singh, Radu Soricut, Huong Tran, Vincent Vanhoucke, Quan Vuong, Ayzaan Wahid, Stefan Welker, Paul Wohlhart, Jialin Wu, Fei Xia, Ted Xiao, Peng Xu, Sichun Xu, Tianhe Yu, and Brianna

Zitkovich. Rt-2: Vision-language-action models transfer web knowledge to robotic control. In arXiv preprint arXiv:2307.15818, 2023. 2

[7] Moo Jin Kim, Karl Pertsch, Siddharth Karamcheti, Ted Xiao, Ashwin Balakrishna, Suraj Nair, Rafael Rafailov, Ethan Foster, Grace Lam, Pannag Sanketi, et al. Openvla: An open-source vision-language-action model. arXiv preprint arXiv:2406.09246, 2024. 2, 3

[8] Physical Intelligence. $\pi_{0}$: A vision-language-action flow model for general robot control. arXiv preprint arXiv:2410.24164, 2024. 2

[10] Hongtao Wu, Ya Jing, Chilam Cheang, Guangzeng Chen, Jiafeng Xu, Xinghang Li, Minghuan Liu, Hang Li, and Tao Kong. Unleashing large-scale video generative pre-training for visual robot manipulation, 2023.

[11] NVIDIA, :, Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi "Jim" Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang,

Joel Jang, Zhenyu Jiang, Jan Kautz, Kaushil Kundalia, Lawrence Lao, Zhiqi Li, Zongyu Lin, Kevin Lin, Guilin Liu, Edith Llontop, Loic Magne, Ajay Mandlekar, Avnish Narayan, Soroush Nasiriany, Scott Reed, You Liang Tan, Guanzhi Wang, Zu Wang, Jing Wang, Qi Wang, Jiannan Xiang, Yuqi Xie, Yinzhen Xu, Zhenjia Xu, Seonghyeon Ye, Zhiding Yu, Ao Zhang, Hao Zhang, Yizhou Zhao, Ruijie Zheng, and Yuke Zhu. Gr00t n1: An open foundation model for generalist humanoid robots, 2025. URL https://arxiv.org/abs/2503.14734. 2

[12] Tony Z. Zhao, Vikash Kumar, Sergey Levine, and Chelsea Finn. Learning fine-grained bimanual manipulation with low-cost hardware, 2023. URL https://arxiv.org/abs/2304.13705.2

[13] Cheng Chi, Zhenjia Xu, Siyuan Feng, Eric Cousineau, Yilun Du, Benjamin Burchfiel, Russ Tedrake, and Shuran Song. Diffusion policy: Visuomotor policy learning via action diffusion. The International Journal of Robotics Research, page 02783649241273668, 2023. 2

[14] Karl Pertsch, Kyle Stachowicz, Brian Ichter, Danny Driess, Suraj Nair, Quan Vuong, Oier Mees, Chelsea Finn, and Sergey Levine. Fast: Efficient action tokenization for vision-language-action models. arXiv preprint arXiv:2501.09747, 2025. 2

[15] Suneel Belkhale and Dorsa Sadigh. Minivla: A better vla with a smaller footprint, 2024. URL https://github.com/Stanford-ILIAD/openvla-mini.2

[16] Physical Intelligence. $\pi_{0.5}$: a vision-language-action model with open-world generalization. In 9th Annual Conference on Robot Learning, 2025. 2, 3

[17] Tuomas Haarnoja, Aurick Zhou, Pieter Abbeel, and Sergey Levine. Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor. In International conference on machine learning, pages 1861–1870. Pmlr, 2018. 2, 3

[18] Timothy P Lillicrap, Jonathan J Hunt, Alexander Pritzel, Nicolas Heess, Tom Erez, Yuval Tassa, David Silver, and Daan Wierstra. Continuous control with deep reinforcement learning. arXiv preprint arXiv:1509.02971, 2015.

[19] Scott Fujimoto, Herke van Hoof, and David Meger. Addressing function approximation error in actor-critic methods. arXiv preprint arXiv:1802.09477, 2018. 3, 4, 12

[20] Abbas Abdolmaleki, Jost Tobias Springenberg, Yuval Tassa, Remi Munos, Nicolas Heess, and Martin Riedmiller. Maximum a Posteriori Policy Optimisation. In International Conference on Learning Representations (ICLR), 2018. URL https://openreview.net/forum?id=S1ANxQW0b.2,4

[21] Marcel Hussing, Claas Voelcker, Igor Gilitschenski, Amir massoud Farahmand, and Eric Eaton. Dissecting deep rl with high update ratios: Combatting value divergence, 2024. URL https://arxiv.org/abs/2403.05996. 2

[22] Xinyue Chen, Che Wang, Zijian Zhou, and Keith Ross. Randomized ensembled double q-learning: Learning fast without a model. arXiv preprint arXiv:2101.05982, 2021.

2

[23] Philip J Ball, Laura Smith, Ilya Kostrikov, and Sergey Levine. Efficient online reinforcement learning with offline data. In International Conference on Machine Learning, pages 1577–1594. PMLR, 2023. 2

[24] Henry Zhu, Justin Yu, Abhishek Gupta, Dhruv Shah, Kristian Hartikainen, Avi Singh, Vikash Kumar, and Sergey Levine. The ingredients of real-world robotic reinforcement learning. arXiv preprint arXiv:2004.12570, 2020. 2

[25] Jianlan Luo, Zheyuan Hu, Charles Xu, You Liang Tan, Jacob Berg, Archit Sharma, Stefan Schaal, Chelsea Finn, Abhishek Gupta, and Sergey Levine. Serl: A software suite for sample-efficient robotic reinforcement learning. In 2024 IEEE International Conference on Robotics and Automation (ICRA), pages 16961–16969. IEEE, 2024. 2, 7

[26] Allen Z. Ren, Justin Lidard, Lars Lien Ankile, Anthony Simeonov, Pulkit Agrawal, Anirudha Majumdar, Benjamin Burchfiel, Hongkai Dai, and Max Simchowitz. Diffusion Policy Policy Optimization. In Proceedings of the 2025 International Conference on Learning Representations (ICLR), 2025. 2

[27] Kang Chen, Zhihao Liu, Tonghe Zhang, Zhen Guo, Si Xu, Hao Lin, Hongzhi Zang, Quanlu Zhang, Zhaofei Yu, Guoliang Fan, Tiejun Huang, Yu Wang, and Chao Yu. $\pi_{RL}$: Online rl fine-tuning for flow-based vision-language-action models. arXiv preprint, arXiv:2510.25889, 2025. 2

[28] Yuhui Chen, Shuai Tian, Shugao Liu, Yingting Zhou, Haoran Li, and Dongbin Zhao. Conrft: A reinforced fine-tuning method for vla models via consistency policy. arXiv preprint arXiv:2502.05450, 2025. 2, 3

[29] Xiu Yuan, Tongzhou Mu, Stone Tao, Yunhao Fang, Mengke Zhang, and Hao Su. Policy decorator: Model-agnostic online refinement for large policy model. In The Thirteenth International Conference on Learning Representations, 2025. 2

[30] Wenli Xiao, Haotian Lin, Andy Peng, Haoru Xue, Tairan He, Yuqi Xie, Fengyuan Hu, Jimmy Wu, Zhengyi Luo, Linxi "Jim" Fan, Guanya Shi, and Yuke Zhu. Self-improving vision-language-action models with data generation via residual rl, 2025. 2, 3, 7

[31] Mitsuhiko Nakamoto, Simon Zhai, Anikait Singh, Max Sobol Mark, Yi Ma, Chelsea Finn, Aviral Kumar, and Sergey Levine. Cal-ql: Calibrated offline rl pre-training for efficient online fine-tuning. Advances in Neural Information Processing Systems, 36:62244–62269, 2023. 2, 12

[32] Andrew Wagenmaker, Mitsuhiko Nakamoto, Yunchu Zhang, Seohong Park, Waleed Yagoub, Anusha Nagabandi, Abhishek Gupta, and Sergey Levine. Steering your diffusion policy with latent space reinforcement learning. In Proceedings of the 9th Conference on Robot Learning (CoRL), 2025. 2, 7

[33] Physical Intelligence. $\pi_{0.6}$ model card, 2025. URL https://website.pi-asset.com/pi06star/PI06_model_card.pdf. 3,7

[34] Nicolas Heess, Gregory Wayne, David Silver, Timothy Lillicrap, Tom Erez, and Yuval Tassa. Learning continuous control policies by stochastic value gradients. In C. Cortes, N. Lawrence, D. Lee, M. Sugiyama, and R. Garnett, editors, Advances in Neural Information Processing Systems, volume 28. Curran Associates, Inc., 2015. URL https://proceedings.neurips.cc/paper_files/paper/2015/file/148510031349642de5ca0c544f31b2ef-Paper.pdf. 3

[35] Ilya Sutskever, Oriol Vinyals, and Quoc V Le. Sequence to sequence learning with neural networks. In Advances in neural information processing systems, pages 3104-3112, 2014. 4

[36] Seohong Park, Qiyang Li, and Sergey Levine. Flow q-learning. In International Conference on Machine Learning (ICML), 2025. 4

[37] Xue Bin Peng, Erwin Coumans, Tingnan Zhang, Tsang-Wei Lee, Jie Tan, and Sergey Levine. Learning agile robotic locomotion skills by imitating animals. RSS, 2020. 4

[38] Jan Peters, Katharina Mülling, and Yasemin Altün. Relative entropy policy search. In Proceedings of the Twenty-Fourth AAAI Conference on Artificial Intelligence, AAAI'10, page 1607–1612. AAAI Press, 2010.

[39] Peter Dayan and Geoffrey E. Hinton. Using expectation-maximization for reinforcement learning. Neural Computation, 9(2):271–278, 1997. doi: 10.1162/neco.1997.9.2.271.

[40] Sergey Levine. Reinforcement learning and control as probabilistic inference: Tutorial and review, 2018. URL https://arxiv.org/abs/1805.00909. 4

[41] Michael Kelly, Chelsea Sidrane, Katherine Driggs-Campbell, and Mykel J. Kochenderfer. Hg-dagger: Interactive imitation learning with human experts, 2019. URL https://arxiv.org/abs/1810.02890. 6, 7

[42] Stephane Ross, Geoffrey Gordon, and Drew Bagnell. A reduction of imitation learning and structured prediction to no-regret online learning. In Geoffrey Gordon, David Dunson, and Miroslav Dudík, editors, Proceedings of the Fourteenth International Conference on Artificial Intelligence and Statistics, volume 15 of Proceedings of Machine Learning Research, pages 627–635, Fort Lauderdale, FL, USA, 11–13 Apr 2011. PMLR. URL https://proceedings.mlr.press/v15/ross11a.html. 7

## A Contributions

CX, LK started the project. CX built the infrastructure for online RL. JTS designed and trained the RL token. ME built the intervention interface. AA and AE designed and built the gripper and robot hardware. CX, LK designed the system implementation, task suite and the experiments. SL, LK provided advice throughout the project. LK, CX, JTS, SL, ME worked on writing, illustrations and the video.

## B Additional experiment details

First, we collect a demonstration dataset on the target task; we then fine-tune the base VLA model and train the RL token for 2000 to 10000 gradient steps on the single task data. The VLA is then frozen during online RL training.

During online RL, we initialize the RL actor and critic from scratch with a two-layer MLP (hidden dimension 256) for the zip tie fastening, Ethernet, and charger insertion tasks. We use a larger network consisting of a three-layer MLP with hidden dimension 512 for the more challenging screw installation task. Both networks receive the RL token produced by the frozen base VLA model, proprioceptive position and velocity as input. The critic is trained with an ensemble of two Q functions following Fujimoto et al. [19] and we use the minimum of the two Q functions to calculate target values. The actor additionally takes in the reference action chunk produced by the VLA model, which is masked out at $50\%$ during training and always provided during inference. The actor is parameterized as a Gaussian policy with a small fixed standard deviation that outputs an action chunk $\mathbf{a}_{t:t + C - 1} \in \mathbb{R}^{C \times d}$ with $C = 10$ from the current observation. To increase sample efficiency, we subsample action chunks 2 control steps apart during training, so each second of data produces roughly 25 samples for the RL network. A sparse +1 reward is provided by the operator during training when the RL task has been completed.

For the screw installation and zip tie fastening tasks, we first start the RL training in the critical-phase setting only. We then advance to a full task phase, first running the base model to complete the non-critical phase of the task, and switching to the RL policy when the critical phase is reached. This two-phase training strategy improves training efficiency while ensuring the RL policy is robust to the initial distributions induced by the base policy on the earlier part of the task. We report the policy performance after gathering about 5 hours of data.

## C Additional experimental details for the baselines

For all baseline methods, we use the same environment and action space setup as for our method – policies execute in delta action space at 50 Hz.

PLD: Following the original paper, we first pre-train the critic network on 50 base policy rollouts with Cal-QL [31] for better sample efficiency. We then proceed to the online RL stage.

DSRL: Following the original implementation, our implementation predicts a $(1,32)$ dimensional latent action, which is repeated 50 times in the first dimension to match the noise input space of our action-chunk VLA.

HIL-SERL: Following the original implementation, we initialize RLPD training with 20 episodes of demonstrations and provide interventions throughout training. However, it was not able to succeed in our setting because of the higher control frequency (50 Hz) compared to the original system (10 Hz) and the absence of an action-space bounding box to reduce exploration space.

DAgger: We fine-tune our VLA with a mixture of demonstration data and the same set of intervention data collected during the online RL training.
