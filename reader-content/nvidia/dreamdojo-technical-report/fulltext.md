---
id: nvidia:dreamdojo-technical-report
title: DreamDojo: A Generalist Robot World Model from Large-Scale Human Videos
source_url: https://arxiv.org/abs/2602.06949v1
source_sha256: c8f02e22c8fbe98e0b50215e10e1f6baf2f589b1987e5c6dc07175bfe6fe8587
arxiv_id: 2602.06949
arxiv_version: v1
arxiv_eprint_sha256: 3e639dced1f2beda4db7f2de4ef7a609d174b7316a47f2295add3dc255e5c956
arxiv_main_tex: main-nv.tex
---
# DreamDojo: A Generalist Robot World Model from Large-Scale Human Videos

Shenyuan Gao$^{1,2\dagger}$ William Liang$^{1,3\dagger}$ Kaiyuan Zheng$^{1,4\ast}$ Ayaan Malik$^{1,5\ast}$ Seonghyeon Ye$^{1,6}$ Sihyun Yu$^{6}$ Wei-Cheng Tseng$^{1,7}$ Yuzhu Dong$^{1}$ Kaichun Mo$^{1}$ Chen-Hsuan Lin$^{1}$ Qianli Ma$^{1}$ Seungjun Nah$^{1}$ Loic Magne$^{1}$ Jiannan Xiang$^{8}$ Yuqi Xie$^{1}$ Ruijie Zheng$^{1}$ Dantong Niu$^{1,3}$ You Liang Tan$^{1}$ K.R. Zentner$^{1}$ George Kurian$^{1}$ Suneel Indupuru$^{1}$ Pooya Jannaty$^{1}$ Jinwei Gu$^{1}$ Jun Zhang$^{2}$ Jitendra Malik$^{3}$ Pieter Abbeel$^{3}$ Ming-Yu Liu$^{1}$ Yuke Zhu$^{1,9\ddagger}$ Joel Jang$^{1\ddagger}$ Linxi “Jim” Fan$^{1\ddagger}$\
$^{1}$NVIDIA $^{2}$HKUST $^{3}$UC Berkeley $^{4}$UW $^{5}$Stanford $^{6}$KAIST $^{7}$UofT $^{8}$UCSD $^{9}$UT Austin\
$^{\dagger}$Co-First Authors $^{\ast}$Core Contributors $^{\ddagger}$Project Leads\
[`dreamdojo-world.github.io`](https://dreamdojo-world.github.io/)

**Abstract**

Being able to simulate the outcomes of actions in varied environments will revolutionize the development of generalist agents at scale. However, modeling these world dynamics, especially for dexterous robotics tasks, poses significant challenges due to limited data coverage and scarce action labels. As an endeavor towards this end, we introduce <span class="smallcaps">DreamDojo</span>, a foundation world model that learns diverse interactions and dexterous controls from 44k hours of egocentric human videos. Our data mixture represents the largest video dataset to date for world model pretraining, spanning a wide range of daily scenarios with diverse objects and skills. To address the scarcity of action labels, we introduce continuous latent actions as unified proxy actions, enhancing interaction knowledge transfer from unlabeled videos. After post-training on small-scale target robot data, <span class="smallcaps">DreamDojo</span> demonstrates a strong understanding of physics and precise action controllability. We also devise a distillation pipeline that accelerates <span class="smallcaps">DreamDojo</span> to a real-time speed of 10.81 FPS and further improves context consistency. Our work enables several important applications based on generative world models, including live teleoperation, policy evaluation, and model-based planning. Systematic evaluation on multiple challenging out-of-distribution (OOD) benchmarks verifies the significance of our method for simulating open-world, contact-rich tasks, paving the way for general-purpose robot world models.

# 1 Introduction

World models, which predict futures based on actions, have emerged as a key component in the development of generalist robots \[80, 49, 34, 72\]. Recent advances in video generation \[1, 82\] have driven video world models, in which future states are represented as video frames \[66, 74, 79\]. However, they primarily plateau at discrete controls, while the high-dimensional action spaces for contact-rich robot tasks have yet to make similar progress. Unlike game and driving data, robot data often has limited coverage due to hardware variability and collection cost. The nearly infinite variety of real-world environments can easily exceed the distribution of available robot data. Additionally, existing datasets predominantly consist of expert demonstrations, lacking the stochasticity in intentions necessary for learning strong action controllability. As a result, existing video world models remain confined to simulating observed setups and are often unresponsive to counterfactual actions, constraining their applicability for diverse scenarios and complex tasks.

In this work, we introduce **<span class="smallcaps">DreamDojo</span>**, a foundation world model for open-world dexterous robot tasks. Unlike previous methods that typically rely on teleoperation data, we exploit *human videos* for pretraining. Despite the embodiment gap, the underlying physics during interactions is largely consistent between humans and robots, enabling effective knowledge transfer. Therefore, we curate the *largest* egocentric human video dataset to date, **DreamDojo-HV** (Human Videos), which comprises 44k hours of video sequences, surpassing the datasets used in prior works by several orders of magnitude. In addition to its scale, DreamDojo-HV incorporates an exceptionally diverse range of activities, encompassing approximately 96$\times$ more skills and 2,000$\times$ more scenes than the most diverse public datasets for robot learning \[44, 9\]. This provides us with a rich corpus for learning physics and dynamics about diverse interactions.

Nevertheless, fine-grained action labels are much scarcer than raw videos at scale. Naively training on passive videos overlooks the causality between video observations and actions, leading to inferior knowledge transfer for action-conditioned world simulation. Moreover, converting various action formats into a unified one entails inevitable engineering effort. To address these challenges, we introduce *continuous latent actions* \[19\] as unified proxy actions for all videos. The proposed latent action model can extract semantically meaningful actions between frames in a self-supervised manner, ensuring effective transfer of both physics and controllability as the data scales to the internet level. Through rigorous designs of model architecture and training recipe, <span class="smallcaps">DreamDojo</span> is able to acquire a comprehensive understanding of physics, achieving plausible simulations across diverse environments and fine-grained controllability over continuous robot actions.

To achieve real-time prediction without visual degradation, we further introduce a distillation pipeline following the Self Forcing paradigm \[35\]. Our distillation also enhances the long-horizon consistency by efficiently modeling a short temporal context. The resulting model can autoregressively predict future frames at a resolution of $640\times480$ at 10.81 FPS for an arbitrary horizon, significantly reducing the cost for various downstream applications such as live teleoperation and model-based planning.

In summary, our main contributions include:

- **A large-scale video dataset**, DreamDojo-HV, that accumulates 44k hours of egocentric experiences from a wide spectrum of daily activities. To the best of our knowledge, this is the *largest* and most diverse data corpus to date for world model learning.

- **A foundation world model** for general-purpose robots. By scaling up human videos and introducing continuous latent actions as unified proxy, we present <span class="smallcaps">DreamDojo</span>, the *first* world model of its kind that shows zero-shot generalization to unseen objects and novel environments.

- **A distillation pipeline** that enables efficient autoregressive prediction and improves context consistency. The final model can be interacted with for more than 1 minute in real time without degradation.

- **Multiple downstream applications** highlight the potential of <span class="smallcaps">DreamDojo</span> in performing live teleoperation, policy evaluation, model-based planning, etc. , accelerating the development of robot policies.

# 2 Preliminary

![](images/3e589cdca92f34813825009236efbc8d5a9af44b8ac2a6fec5b39405b3ec7122.webp)

Figure 1: **<span class="smallcaps">DreamDojo</span> overview.** <span class="smallcaps">DreamDojo</span> acquires comprehensive physical knowledge from large-scale human datasets by utilizing latent actions as unified labels. After post-training and distillation on the target robots, our model can predict the future world in real time with continuous action controls. <span class="smallcaps">DreamDojo</span> can robustly generalize to various objects and environments, facilitating large-scale policy evaluation without real-world deployment. It also enables live teleoperation and online model-based planning.

**Interactive world model.** The objective of an interactive world model is to infer future states based on actions. Formally, given an action $a\in \mathcal{A}$, the interactive world model acts as a state transition function that samples the next state: $$\begin{equation}

    s_{t+1}\sim p(\cdot|s_{t},a_{t}),
\end{equation}$$ where $p:\mathcal{S}\times\mathcal{A}\rightarrow\Delta(\mathcal{S})$ is the transition distribution. In this paper, the term “world model” refers specifically to this category unless otherwise stated.

**Cosmos-Predict2.5 model.** We establish our world model on the pretrained Cosmos-Predict2.5 model \[1\], a latent video diffusion model that predicts future frames with text and conditional frame inputs. The Cosmos-Predict2.5 model operates in the continuous latent space produced by WAN2.2 tokenizer \[82\]. It injects language and timestep conditions into each DiT block \[68\]. The text embedding is processed by cross-attention layers, while the timestep information is first encoded by sinusoidal embeddings, projected by a lightweight MLP, and then used by adaptive layer normalization for dynamic modulations (scale, shift, gate) \[1\]. The whole network is trained using flow matching loss \[57\]. Specifically, given the noise corrupted video latent $\mathbf{x}_{t}$ at timestep $t$, the flow matching loss minimizes the prediction error with the ground-truth velocity $\mathbf{v}_{t}$: $$\begin{equation}

    \mathcal{L}_{\text{flow}}(\theta)=\mathbb{E}_{\mathbf{x},\epsilon,\mathbf{c},t}\left\|\mathbf{u}(\mathbf{x}_{t},t,\mathbf{c};\theta)-\mathbf{v}_{t}\right\|^2,
\end{equation}$$ where $\mathbf{v}_{t}$ is a difference between the noise $\boldsymbol{\epsilon}$ and the clean sample $\mathbf{x}$ (i.e. , $\mathbf{v}_{t}=\boldsymbol{\epsilon}-\mathbf{x}$), $\mathbf{c}$ denotes any conditions (e.g. , text, conditional frames, and actions for world models), and $\mathbf{u}(\cdot;\theta)$ is the denoiser parametrized by $\theta$.

# 3 Approach

![](images/e14184f23da03a5c1d14b33f82af7778057fc985d1e811a14b9f8b601bbfbd8b.webp)

Figure 2: **Distribution analysis of DreamDojo-HV.** **(a)** Distribution of the scenarios and random examples from the most frequent categories. **(b)** [Left]: Distribution of subtask numbers within each video. Most videos involve long-horizon tasks that require multiple interactions to accomplish. [Right]: Representative skills in DreamDojo-HV and their frequencies. Our dataset covers a wide range of interaction types beyond pick-and-place. **(c)** Visualization of skill verbs and object names based on their frequency of occurrence in language annotations.

## 3.1 Overview

In this section, we first introduce the features of our dataset in Section 3.2, and then describe the architecture of <span class="smallcaps">DreamDojo</span> and its training recipe in Section 3.3. Our whole training procedure consists of three phases:

1.  **Pretraining from human videos.** At this stage, we curate three egocentric human datasets for pretraining: In-lab, EgoDex, and DreamDojo-HV. Continuous latent actions are introduced as conditions for all videos.

2.  **Post-training on target robots.** To adapt <span class="smallcaps">DreamDojo</span> to different embodiments, we reset the action conditioning layer and learn the new action space through finetuning. The post-training can be conducted on a target robot dataset collected from limited scenarios.

3.  **Distillation.** Once <span class="smallcaps">DreamDojo</span> has learned the target action space, a distillation process can be applied to improve real-time interactivity and context consistency.

## 3.2 DreamDojo-HV Dataset

Existing robot world models are primarily limited to in-distribution settings and fall short in generalizing to unseen interactions with new objects \[81, 116\]. In essence, this limitation arises because most datasets only cover a relatively narrow distribution with limited verbs, objects, and environments, thereby restricting the breadth of interaction patterns. As a result, training on these datasets often fails to preserve the model’s abilities when extending to out-of-distribution scenarios.

To address this limitation, one might consider increasing the scale of real robot data. However, this may not be the most efficient approach to encompass all potential interaction types, as each new trajectory involves costly teleoperation. On the other hand, human videos, which can be captured during daily activities, emerge as a promising axis to empower robot learning \[117, 14, 62, 51, 86, 58, 5, 101, 70, 43, 104, 13\]. Inspired by these studies, we scale up human videos as a pioneering step for world model pretraining. Our human data comes from three sources:

1.  **In-lab** is collected in our tabletop settings at our laboratory to validate our core designs. The collectors are wearing Manus gloves with Vive Ultimate Tracker to capture precise hand poses, which can be readily retargeted to the GR-1 robot actions. It contains several new objects and new verbs that are unseen in our default robot training dataset.

2.  **EgoDex** \[30\] is a public dexterous human manipulation dataset with egocentric views recorded by Apple Vision Pro. It has 829 hours of egocentric videos with high-precision 3D hand and finger poses collected at the time of recording. It also contains a variety of everyday household objects. We include it to our data suite to enrich object variety.

3.  **DreamDojo-HV** is a large-scale in-house dataset collected through crowdsourcing. It features a wide spectrum of loco-manipulation skills and extremely diverse environments, such as household, industrial, retail, educational, and administrative (see Fig. 2 for the distribution), which significantly increases the scale and diversity of our data corpus. Each episode is annotated with a text that describes the task being performed.

| Dataset  | Type | Prior Works  | \# Hour | \# Trajectory | \# Skill | \# Scene |
|:---|:---|:---|:---|:---|:---|:---|
| RT-1 | Robot | IRASim, UniSim | 900 | 130k | 8 |  |
| BridgeData V2 | Robot | IRASim, UniSim, WorldGym, WMPE | 130 | 60.1k | 13 |  |
| Language-Table | Robot | IRASim, UniSim, HMA | 2.7k | 442k | \- | \- |
| RoboNet | Robot | iVideoGPT, IRASim | \- | 162k | \- |  |
| DROID | Robot | Ctrl-World, UWM | 350 | 76k | 86 |  |
| AgiBot-World | Robot | EnerVerse-AC | 2.9k | 1,000k | 87 |  |
| Nymeria | Human | PEVA, EgoTwin, EgoControl | 300 | 1.2k | \- |  |
| In-lab | Human | \- | 55 | 13.9k | 35 |  |
| EgoDex | Human | \- | 829 | 30k | 194 |  |
| DreamDojo-HV | Human | \- | 43,827 | 1,135k | 6,015$^{\dagger}$ | ,135k |
| **Our Mixture** | Human | \- | 44,711 | 1,179k | $\geq$6,015$^{\dagger}$ | $\geq$1,135k |

As shown in Table 1, our final dataset comprises a total of 44,711 hours, making it the largest human interaction dataset to date for world model pretraining. It includes more than 9,869 unique scenes, 6,015 unique tasks, and 43,237 unique objects, representing the majority of interactions in daily activities. Its scale and diversity also provide thorough coverage of various action distributions and increase the stochasticity of the future, thereby enhancing the controllability of actions. In Section 4.3, we demonstrate that increasing the data scale and diversity continues to enhance model performance across all benchmarks.

## 3.3 <span class="smallcaps">DreamDojo</span> Foundation World Model

### 3.3.1 Model Architecture

Unlike conventional video generators \[82, 1\], world models are distinct in their prioritization on action controllability \[98, 103, 37\]. Different from interactive games with discrete inputs \[65\], achieving genuine controllability for robot actions presents more challenges due to its high dimensionality and contact-rich nature.

To realize precise action following, we propose two improvements based on the original architecture. First, instead of using the absolute robot joint poses, we transform them into relative actions by rebaselining the inputs with the pose at the beginning of each latent frame (i.e. , every 4 timesteps). Since relative actions are often concentrated in a narrower space shared across various trajectories, this significantly reduces modeling complexity, thereby enhancing generalization to continuous and compositional robot actions.

Second, since the consequences of interactions strictly follow causality, observing future actions does not aid predictions at the current timestep but rather increases irrelevant noise. Therefore, instead of sending the entire relative action trajectory as a global condition for all latent frames, we inject actions into the latent frames as chunks \[37, 119, 22\]. Specifically, since the temporal compression ratio of the WAN2.2 tokenizer \[82\] is 4 (i.e. , video latent $x^{i}$ corresponds to 4 frames $f^{i:i+4}$ in the pixel space, $x^{i+1}$ corresponds to $f^{i+4:i+8}$, and so on), we concatenate 4 consecutive actions $a^{t:t+4}$ as a chunk and send them to the corresponding latent frame together. This strong prior can greatly mitigate the causality confusion, thereby improving learning efficiency and ultimately enhancing controllability. We show the effects of these two designs above on both expert and counterfactual trajectories in Section 4.5.

### 3.3.2 Pretraining from Human Videos

**Latent action as proxy action.** While our data suite includes comprehensive real-world activities, it does not come with fine-grained action annotations. To inherit the rich knowledge from this unlabeled dataset, one straightforward solution is to pretrain the model by passively predicting future frames. In our experiments, we found that this simple approach can transfer certain physical knowledge from human videos, resulting in more physically plausible modeling for unseen objects. Nevertheless, since world models must learn the consequences of actions, relying solely on actionless videos may lead to an inadequate understanding of the causality, ultimately resulting in inferior interactivity when adapting to the target robots.

To address the inefficient knowledge transfer caused by absence of action labels, it is crucial to derive pseudo labels from pixels that describe the current actions. While off-the-shelf models like HaMeR \[67\] can extract hand poses at scale, these models struggle to represent actions beyond the hands (e.g. , arm movements and locomotions) and often face challenges in inferring hand positions in heavy occlusions and camera movements. In addition, they primarily focus on low-level features of the human hands, which may hinder effective knowledge transfer to the target robot when there is a significant embodiment gap.

![](images/0abab8e34bc53e6b37134bf79b025f771f0652150d3027f3331fd5bb400fc877.webp)

Figure 3: **Latent action model.** [Left]: The information bottleneck design of our latent action model enforces action disentanglement, producing a continuous latent vector that represents actions between frames. [Right]: We retrieve and group the frame pairs from different datasets that share the most similar latent actions. The embodiments are performing the same actions despite the significant differences in context.

On the other hand, latent actions \[8, 104, 19\], which extract action information purely from videos in a self-supervised manner and provide consistent action interpretation across embodiments, have gained increasing attention recently. Inspired by \[19\], we adopt continuous latent actions due to their superiority in cross-embodiment generalization and efficient adaptability. We establish a latent action model as a VAE \[47\] using the spatiotemporal Transformer architecture \[8\]. It has an information bottleneck design that can automatically disentangle the most critical action information from the context. Specifically, unlike the standard VAE, our VAE encoder takes two consecutive frames $f^{t:t+1}$, extracts spatiotemporal features, and projects the global features to a low-dimensional embedding $\hat{a}_{t}$. The VAE decoder receives this embedding along with the former frame $f^{t}$, aggregates the information and predicts the subsequent frame $f^{t+1}$. The entire VAE is supervised by the reconstruction loss of the later frame and the KL divergence. The compactness of the embedding and the regularization term together create an information bottleneck. To reconstruct the later frame, the model has to disentangle and compress the most critical motions between frames.

$$\begin{equation}

    \mathcal{L}^{pred}_{\theta,\phi}(f^{t+1})=\;\mathbb{E}_{q_{\phi}(\hat{a}|f^{t:t+1})}\log p_{\theta}(f^{t+1}|\hat{a},f^{t})-\beta\,D_{KL}(q_{\phi}(\hat{a}|f^{t:t+1})||p(\hat{a})).
\end{equation}$$

In egocentric human videos, we found that this embedding particularly captures the human actions and can be transferred across embodiments (see Fig. 3). Ultimately, we are able to utilize latent actions as unified proxy labels for world models. During pretraining, we condition each latent frame on the chunked latent actions. Concretely, after extracting latent actions from consecutive frames, we project them using a lightweight MLP to match the dimensions of the timestep embeddings. The last layer of the action MLP is initialized with zeros to avoid perturbing the pretrained model state at the beginning of training \[112\], which we empirically found leads to improved physics. The projected embeddings are added with the timestep embeddings and then fed into the adaptive layer normalization within each DiT block.

**Training objective.** As mentioned in Section 2, Cosmos-Predict2.5 employs the standard flow matching loss (Eq. 2) as its training objective. However, this individual supervision of each frame overlooks the temporal correlation between video frames, which could provide a more direct signal for learning object dynamics and action following. Inspired by previous studies \[87, 18, 103\], we modify Eq. 2 to a new loss that aims to match the ground-truth temporal transitions. Let $\mathbf{z}_{t}=\mathbf{u}(\mathbf{x}_{t},t,\mathbf{c};\theta)$ represent the predicted velocity, then the proposed temporal consistency loss can be expressed as: $$\begin{equation}

    \mathcal{L}_{\text{temporal}}(\theta)=\mathbb{E}\Big[\sum^{K-1}_{i=1}\left\|(z^{i+1}-z^{i})-(v^{i+1}-v^{i}))\right\|^2\Big].
\end{equation}$$

Here, $K$ is the total length of the video latent, $[z^{1},z^{2},\ldots,z^{k}]$ and $[v^{1},v^{2},\ldots,v^{k}]$ are frames in $\mathbf{z}_{t}$ and $\mathbf{v}_{t}$, respectively. In practice, we found that this loss term not only accelerates the learning of action controllability but also effectively enhances object completeness and reduces artifacts. Therefore, our final training objective becomes: $$\begin{equation}

    \mathcal{L}_{\text{final}}(\theta)=\mathcal{L}_{\text{flow}}(\theta)+\lambda\,\mathcal{L}_{\text{temporal}}(\theta),
\end{equation}$$ where $\lambda>0$ is a trade-off coefficient to balance the optimization. We use $\lambda=0.1$ in our experiments.

### 3.3.3 Post-Training on Target Robots

Although learning from human videos exposes the model to a wide range of physics interactions, we still require a post-training stage on the target robot data to adapt our model for downstream applications. To achieve this, we flatten the ground-truth actions of the target robot into a sequence and project the entire sequence through the action MLP. To match the target action space, we reinitialize the first layer of the action MLP and fully finetune it along with all other pretrained weights. Thanks to strong pretraining, the target robot dataset can be collected in limited domains at a small scale while still achieving zero-shot generalization after finetuning. The continuity of our latent action space also ensures better adaptation results compared to other variants \[19\].

### 3.3.4 Distillation

In order to unlock capabilities like live teleoperation and online model-based planning, our world model must be able to run autoregressively in real time \[36\]. However, existing video diffusion models are often limited in achieving this due to (1) their bidirectional attention architecture, which defines a fixed horizon length, and (2) a large number of denoising timesteps (e.g. , 50), which severely hampers inference speed.

Thus, we introduce an additional distillation stage that converts the foundation <span class="smallcaps">DreamDojo</span> model into an autoregressive, few-step diffusion model. We build on the process introduced by Self Forcing \[35\], which uses two training stages to distill teacher $G_{\text{teacher}}$ to student $G_{\text{student}}$. We construct $G_{\text{student}}$ with the same architecture and model weights of $G_{\text{teacher}}$, with the exception of the bidirectional attention mechanism, which is replaced with causal attention, and the timestep schedule, which is shortened to a few steps (e.g. , 4).

**Warmup stage.** In the first “warmup” stage, we regress student predictions to match ODE solutions generated by our teacher, $$\begin{equation}

    \mathcal{L}_{\text{warmup}}(G_{\text{teacher}},G_{\text{student}})=\mathbb{E}_{x,t}\|G_{\text{student}}(x_{t},t)-x_{0}\|^2,
\end{equation}$$ where $x_{0}$ is from the teacher’s ODE trajectory. In this stage, the student generates via teacher forcing, i.e. , its context consists of latents generated by the teacher.

**Distillation stage.** Afterwards, in the second “distillation” stage, we construct the student context with its own previously-generated latents, instead of continuing teacher forcing from the first stage. This aligns the training distribution with what the model will receive at inference time, thereby reducing compounding error. To supervise this stage, we guide the student distribution toward the teacher via a distribution matching loss \[107\]  based on the Kullback-Leibler (KL) divergence between real (teacher) and fake (student) distributions, $$\begin{equation}

    \mathcal{L}_{\text{distill}}=D_{\text{KL}}(p_{\text{teacher}}\|p_{\text{student}}).
\end{equation}$$

Computing the loss in this form is intractable, but we can directly compute its gradient, using real and fake diffusion models $s_{\text{real}}$ and $s_{\text{fake}}$ to estimate the score, $$\begin{equation}

    \nabla\mathcal{L}_{\text{distill}}=-\mathbb{E}_{z, t}\left[(s_{\text{real}}(x_{t},t)-s_{\text{fake}}(x_{t},t))\frac{dG_{\text{student}}}{d\theta}\right],
\end{equation}$$ where $z\sim\mathcal{N}(0,I)$ is noise, $x_{t}$ is produced via forward diffusion with $G_{\text{student}}$ starting at $z$, and $s_{\text{real}}$ is estimated by $G_{\text{teacher}}$ whereas $s_{\text{fake}}$ is estimated by a model trained on the predictions of $G_{\text{student}}$.

This process minimizes the train-test distribution mismatch, as the student is trained to generate from its previous outputs. However, despite this alignment, generation quality can still degrade over long horizons. To improve robustness against compounding errors, we propose to have the student generate $N'>N$ frames, where $N$ represents the horizon of the teacher. This simulates longer student rollouts, thus further minimizing the train-test discrepancy. To supervise the student’s prediction, we randomly select a window of size $N$, which receives gradients via the $\mathcal{L}_{\text{distill}}$ loss (Eq. 8).

# 4 Experiments

In this section, we conduct extensive experiments to demonstrate <span class="smallcaps">DreamDojo</span>’s strengths. Specifically, we aim to answer the following questions: (1) Compared to actionless pretraining, can latent actions enable more effective transfer from human videos? (Section 4.2) (2) Can more diverse data help generalize to new types of physical interaction and scenarios? (Section 4.3 and Section 4.4) (3) Can our architectural design and training objective improve the action-conditioned prediction? (Section 4.5) (4) Can our distillation pipeline accelerate and stabilize long-horizon interactions? (Section 4.6) (5) How can we apply <span class="smallcaps">DreamDojo</span> in downstream applications to facilitate robot learning? (Section 4.7)

## 4.1 Experimental Setup

![](images/6e2ce204846bae558ec030411f399cdfe0587ff0f5aa91c868d15da9260263bc.webp)

Figure 4: **Benchmark visualization.** We rigorously construct six evaluation benchmarks that reflect the diverse scenarios and actions present in human datasets, while being out-of-distribution for the robot training datasets.

**Training and inference.** The latent action model is a 700M spatiotemporal Transformer \[8\] that is trained for 400k steps with a total batch size of 256. The dimension of the latent action is 32. The model has 24 encoder blocks for latent action extraction and 24 decoder blocks for forward dynamics prediction. It is trained on a data mixture of the three human video datasets, as well as our in-house robot datasets, including Unitree G1, Fourier GR-1, AgiBot, and YAM. The original videos are temporally downsampled by a random factor of $\{1, 2, 3, 4\}$ to capture various kinds of motions. The video frames are center cropped and resized to a fixed resolution of $320\times240$. The $\beta$ in Eq. 3 is set to $10^{-6}$ to achieve a good trade-off between representation capacity and transferability for post-training. We employ the AdamW \[61\] with a weight decay of 0.01 and a constant learning rate of $2.5\times10^{-5}$ to train the latent action model from scratch.

The world model is initialized from Cosmos-Predict2.5 \[1\] and pretrained on the mixture of our In-lab, EgoDex, and DreamDojo-HV datasets, with a sampling ratio of 1:2:10, respectively. The video frames are center cropped and resized to a fixed resolution of $640\times480$, and then clipped into sequences with a length of 13 for pretraining. The text condition is fixed as an empty prompt. We present two variants of <span class="smallcaps">DreamDojo</span>: a 2B model and a 14B model. Both models are pretrained for 140k steps with an effective batch size of 1024 using 256 NVIDIA H100 GPUs. We use AdamW \[61\] with a weight decay of 0.1, and set the learning rate to $1.6\times10^{-4}$. An exponential moving average (EMA) is maintained throughout the training and used to generate all our results.

In the post-training stage, the videos of the target embodiment (e.g. , G1, GR-1, AgiBot) are sampled at roughly 10 Hz to capture feasible motions. The video clips are then organized as sequences with a length of 13. The first frame serves as the condition frame, and the raw actions are processed as relative actions with a length of 12. The world model is finetuned with all weights updated using a similar hyperparameter setting as in the pretraining stage. By default, post-training is conducted with 128 NVIDIA H100 GPUs for 50k steps with a batch size of 512.

The distillation stage initializes the autoregressive student model with the weights of the teacher, while replacing bidirectional attention with causal attention over a sliding window size of 12 frames. First, for the warmup stage, we generate 10k ODE trajectories and train for 10k iterations. Next, for the distillation step, we have the student randomly generate between 13 and 49 frames during training, and compute loss on the last 13 generated frames. We run this distillation step for 3k iterations. All distillation is conducted on 64 NVIDIA H100 GPUs, using a batch size of 256 for the warmup stage and 64 for the distillation stage.

During inference, the teacher model utilizes 35 denoising steps for generation, while the distilled model reduces this number to 4 steps. Classifier-free guidance \[27\] is disabled as we empirically found it brought limited benefits.

**Benchmark construction.** To demonstrate the effectiveness of our method, we conduct a systematic evaluation that emphasizes out-of-distribution scenarios and counterfactual actions. To be specific, we mirror the diverse and novel interactions in the three human datasets and construct three corresponding evaluation sets using the Fourier GR-1 humanoid robot: (1) **In-lab Eval**, (2) **EgoDex Eval**, (3) **DreamDojo-HV Eval**. We make every effort to replicate the objects observed in the human videos, allowing our robots to perform the same interactions that reflect similar underlying physics. We also collect a (4) **Counterfactual Eval** set that focuses on counterfactual actions not present in current robot learning datasets, such as patting a toy or reaching toward an object but missing it. To assess <span class="smallcaps">DreamDojo</span>’s generalization to diverse environmental changes, we further employ Gemini 2.5 Flash Image (Nano Banana) \[15\] to edit the backgrounds of EgoDex Eval and DreamDojo-HV Eval to replicate typical observations in the original datasets. This results in (5) **EgoDex-novel Eval** and (6) **DreamDojo-HV-novel Eval**, with each consisting of 25 samples. A glimpse of the samples from our benchmarks is provided in Fig. 4.

**Evaluation protocol.** To quantify the model performance on our evaluation sets, we use PSNR \[31\], SSIM \[31\], and LPIPS \[111\] as our three main automatic metrics. When evaluating the models without distillation, we generate 100 future videos over three rounds by autoregressively resetting the condition frame with the last prediction to make the discrepancies between different variants more discriminative, resulting in 100 samples with 49 frames for most of our evaluations. We choose Fourier GR-1 as a representative target embodiment for most ablative studies.

| **Method** | **In-lab Eval** |  |  |
|:---|:---|:---|:---|
| 2-4 | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ |
| w/o pretrain | 20.576 | <u>0.774</u> | <u>0.222</u> |
| action-free | <u>20.797</u> | 0.773 | <u>0.222</u> |
| latent action | **20.913** | **0.776** | **0.219** |
| <span style="color: gray">retargeted action</span> | <span style="color: gray">20.960</span> | <span style="color: gray">0.773</span> | <span style="color: gray">0.219</span> |

| **Method** | **EgoDex Eval** |  |  |
|:---|:---|:---|:---|
| 2-4 | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ |
| w/o pretrain | <u>19.952</u> | <u>0.787</u> | <u>0.219</u> |
| action-free | 19.924 | 0.783 |  |
| latent action | **20.344** | **0.790** | **0.214** |
| <span style="color: gray">MANO</span> | <span style="color: gray">20.474</span> | <span style="color: gray">0.795</span> | <span style="color: gray">0.211</span> |

Since the ground-truth videos are unavailable for EgoDex-novel Eval and DreamDojo-HV-novel Eval, we design a human preference evaluation protocol following recent advances \[18, 82, 108\]. Specifically, we make a web UI and invite 12 volunteers to judge side-by-side video pairs from physics correctness of object interactions and action following compared to the ground-truth video. For physics correctness, they are suggested to focus on object permanence, shape consistency, and contact causality. For action following, we encourage the evaluators to pay more attention to the pose of the robots and allow for a “tie”. We also provide evaluation examples beforehand to justify the key factors the evaluators should focus on. The order of the videos in each pair will be randomly switched to avoid bias, and we average all win rates against the anchor model to obtain the final results. More details can be found in the Appendix.

| **Pretrained Model** | **In-lab Eval** | **EgoDex Eval** | **DreamDojo-HV Eval** | **Counterfactual Eval** |  |  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 2-4 (lr)5-7 (lr)8-10 (lr)11-13 | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ |
| Cosmos-Predict2.5 | 20.576 | 0.774 | 0.222 | 19.952 | 0.787 | 0.219 | 18.274 | 0.754 | 0.236 | 20.472 | 0.802 |  |
| Data Mixture |  |  |  |  |  |  |  |  |  |  |  |  |
| In-lab | 20.913 | 0.776 | 0.219 | 20.267 | 0.785 | 0.218 | 18.621 | 0.754 | 0.233 | 20.755 | <u>0.796</u> | <u>0.187</u> |
| In-lab+EgoDex | 20.972 | 0.778 | 0.216 | 20.334 | **0.791** | <u>0.215</u> | 18.706 | **0.762** | <u>0.230</u> | 20.797 | <u>0.796</u> |  |
| In-lab+EgoDex+DreamDojo-HV | 21.016 | <u>0.781</u> | <u>0.215</u> | <u>20.414</u> | <u>0.790</u> | 0.216 | 18.724 | <u>0.759</u> | 0.232 | 20.852 | **0.799** |  |
| <span class="smallcaps">DreamDojo</span>-2B | <u>21.114</u> | 0.774 | 0.222 | 20.411 | 0.775 | 0.226 | <u>18.813</u> | 0.747 | 0.238 | <u>20.907</u> | 0.787 |  |
| <span class="smallcaps">DreamDojo</span>-14B | **21.413** | **0.788** | **0.208** | **20.525** | 0.787 | **0.213** | **18.924** | 0.751 | **0.228** | **21.087** | 0.793 | **0.185** |

## 4.2 Effects of Different Action Conditions

We conduct experiments on both In-lab Eval and EgoDex Eval. To demonstrate the efficacy of the proposed latent action conditioning, we compare our method with three representative baselines:

1.  **Without pretraining.** In this setup, the model is initialized from Cosmos-Predict2.5 directly for post-training without observing the human videos.

2.  **Action-free pretraining.** In this baseline, we pretrain the world model on unlabeled videos as passive future prediction. The pretrained model is then used for post-training.

3.  **Ground-truth action conditioning.** In this baseline, we pretrain the world model with ground-truth action conditioning. This is an ideal setting, where additional equipment is required to obtain high-quality action labels. Specifically, on the In-lab dataset, we condition our model on retargeted GR-1 actions captured by Manus gloves with a Vive Ultimate Tracker, which are mapped to the real GR-1 action specifications for each degree of freedom. The EgoDex dataset utilizes Apple Vision Pro to capture hand poses, which are subsequently transformed into MANO \[73\] by ourselves as conditions during pretraining.

All compared methods are pretrained for 50k steps on the corresponding human datasets and post-trained for 25k steps on the in-distribution GR-1 dataset. The post-trained models are evaluated on In-lab Eval and EgoDex Eval, which contain novel objects and actions not present in the GR-1 training dataset. The results are reported in Table 2. While pretraining on human videos through action-free video prediction brings marginal benefits, introducing latent actions significantly narrows the gap to the ideal scenario where ground-truth action labels are available. We also provide the PSNR curves throughout the post-training stage in the Appendix. Pretraining with latent actions can reach a much higher upper bound than action-free pretraining and without pretraining. Note that, although MANO actions can also be extracted from videos \[67\], it is likely not as precise as using the Apple Vision Pro to derive the MANO labels in Table 2. Hence, we choose latent actions as unified proxy actions for all human videos during pretraining.

## 4.3 Effects of Different Data Mixtures

We also conduct a dataset ablation to validate the benefits of increasing data diversity. Specifically, we pretrain our model on different data combinations for 50k steps, and then post-train on the GR-1 dataset for 25k steps. Unlike our final models, the sampling ratio is uniform across each dataset for the model variants in this ablation study. We evaluate the post-trained models on In-lab Eval, EgoDex Eval, and DreamDojo-HV Eval, which contain unseen object interactions, as well as on Counterfactual Eval, which features counterfactual actions. From the results in Table 3, increasing data diversity not only improves physics modeling but also enhances the controllability for out-of-distribution actions.

## 4.4 Generalization to Unseen Scenarios

To benchmark the generalization ability in unseen scenarios, we generate video samples using the two final models, <span class="smallcaps">DreamDojo</span>-2B and <span class="smallcaps">DreamDojo</span>-14B, and conduct evaluations with Cosmos-Predict2.5 without human video pretraining. All models are post-trained for 30k steps. After post-training, we ask 12 volunteers to evaluate three model pairs: <span class="smallcaps">DreamDojo</span>-2B vs. Cosmos-Predict2.5, <span class="smallcaps">DreamDojo</span>-14B vs. Cosmos-Predict2.5, and <span class="smallcaps">DreamDojo</span>-14B vs. <span class="smallcaps">DreamDojo</span>-2B. The evaluation is conducted on 50 samples from EgoDex-novel Eval and DreamDojo-HV-novel Eval. The results in Table 4 show that our <span class="smallcaps">DreamDojo</span>-2B surpass the original Cosmos-Predict2.5 in both physics correctness and action following by a non-trivial margin, while <span class="smallcaps">DreamDojo</span>-14B exhibits a clear advantage over <span class="smallcaps">DreamDojo</span>-2B in both axes due to its large capacity.

## 4.5 Ablations of Our Design Choices

|  |  |  |  |
|:---|:---|:---|:---|
| **Metric** | <span class="smallcaps">DreamDojo</span>-2B \> | <span class="smallcaps">DreamDojo</span>-14B \> | <span class="smallcaps">DreamDojo</span>-14B \> |
|  | Cosmos-Predict2.5 | Cosmos-Predict2.5 | <span class="smallcaps">DreamDojo</span>-2B |
| Physics Correctness | 62.50% | 73.50% | % |
| Action Following | 63.45% | 72.55% | % |

| **Modifications** | **GR-1 Val** | **Counterfactual Eval** |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 1-3 (lr)4-6 (lr)7-9 relative | chunked | temporal | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ |
|  |  |  | 16.199 | 0.557 | 0.315 | 19.448 | 0.768 |  |
|  |  |  | 16.522 | 0.576 | 0.304 | 19.482 | 0.772 |  |
|  |  |  | <u>17.626</u> | <u>0.620</u> | <u>0.267</u> | <u>20.783</u> | <u>0.790</u> | <u>0.193</u> |
|  |  |  | **17.630** | **0.622** | **0.266** | **20.980** | **0.796** | **0.189** |

To efficiently verify the effectiveness of our architectural design and training objective, we finetune Cosmos-Predict2.5 for 30k steps only on the GR-1 training dataset. The finetuned models are then evaluated on a held-out GR-1 validation set with expert demonstrations and the Counterfactual Eval set. Starting with the simple Cosmos-Predict2.5 base architecture, we gradually apply our modifications: relative action transformation, chunked action injection, and the temporal consistency loss. The evaluation results are shown in Table 5. Both relative actions and chunked injection can significantly improve simulation quality, indicating their importance for achieving precise action controllability. The proposed temporal consistency loss further improves performance on both benchmarks, demonstrating its effectiveness in enhancing action following and object modeling. In the Appendix, we also provide qualitative comparisons for these variants.

## 4.6 Benefits of Distillation

To unlock real-time inference, we distill the GR-1 post-trained variant of <span class="smallcaps">DreamDojo</span>-2B using the same GR-1 dataset. Stress testing the capabilities of this distillation process, we run both the teacher and student models on GR-1 Long Eval, generating 600 frames (1 minute) of long-horizon, multi-stage tasks. As seen in Table 6, our student model, despite being few-step and autoregressive, achieves performance close to that of the teacher while running nearly 4$\times$ faster on a single NVIDIA H100 GPU. In addition, the autoregressive architecture of our student offers two extra advantages. First, since the student generates each latent frame autoregressively, it enables real-time streaming, which we demonstrate in Section 4.7 is crucial for multiple downstream applications. Second, unlike the teacher that is conditioned on a single initial frame, the distilled model can naturally incorporate multiple frames as context, resulting in superior robustness to occlusions and camera shifts. See our Appendix for qualitative samples.

| **Method** | **GR-1 Long Eval** | **Interactivity** |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|
| 2-4 (lr)5-7 | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | FPS$\uparrow$ | predict len$\downarrow$ | context len$\uparrow$ |
| Teacher | 14.086 | 0.442 | 0.412 | 2.72 | 12 |  |
| Student | 13.146 | 0.379 | 0.485 | 10.81 | 4 |  |

| **Method** | **In-lab Eval** | **EgoDex Eval** | **DreamDojo-HV Eval** | **Counterfactual Eval** |  |  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| 2-4 (lr)5-7 (lr)8-10 (lr)11-13 | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ | PSNR$\uparrow$ | SSIM$\uparrow$ | LPIPS$\downarrow$ |
| w/o pretrain | 20.304 | 0.770 | 0.230 | 19.119 | 0.762 | 0.240 | 17.869 | 0.736 | 0.259 | 19.782 | 0.758 |  |
| w/ pretrain | 20.733 | 0.782 | 0.220 | 19.313 | 0.765 | 0.235 | 18.195 | 0.740 | 0.254 | 19.891 | 0.746 |  |

Lastly, we ablate the choice of teacher model in Table 7, evaluating the distillation results of a teacher pretrained on human videos versus one without pretraining (Cosmos-Predict2.5). Across all four evaluation datasets, we observe that the former significantly outperforms the latter. This suggests that the benefits of generalization achieved through our human video pre-training are preserved after distillation, resulting in student models that also excel in unseen scenarios.

## 4.7 Downstream Applications

**Policy evaluation.** One of the most straightforward application of world models is for policy evaluation \[54, 71, 110, 84, 81\]. In this work, we choose AgiBot fruit packing as a typical long-horizon task to verify whether <span class="smallcaps">DreamDojo</span> can perform policy evaluation accurately. We train a single-view state-free variant of GR00T N1.5 \[6\] on the fruit packing dataset. We also post-train <span class="smallcaps">DreamDojo</span>-2B on the same AgiBot dataset. Afterwards, we deploy different checkpoints from training to collect closed-loop rollouts in the real world.

We set up 20 different scenes for the fruit packing tasks, covering various combinations of multiple fruits (pear, mango, banana, and starfruit) located in different places on the table. The success rate is determined by the number of fruits successfully picked up from the table and placed into the bag, with 5 fruits designated as 100% success. For each scene, we collect an approximately 80-second rollout in the real world and simulate the entire rollout with the post-trained <span class="smallcaps">DreamDojo</span>-2B using the same initial frame. The generated rollouts are scored by human evaluators based on consistent criteria as the real world. The final success rate is averaged across all 20 scenes for both real-world and <span class="smallcaps">DreamDojo</span>.

Following WorldEval \[54\] and SIMPLER \[50\], we utilize Pearson correlation coefficient to quantify linear agreement between real-world and <span class="smallcaps">DreamDojo</span>’s success rates and Mean Maximum Rank Violation (MMRV) to measure the rank consistency between these two. Fig. 5 shows that <span class="smallcaps">DreamDojo</span>’s success rate has a strong linear correlation with real-world success rate (Pearson $r$=0.995) and maintains a highly consistent ranking (MMRV=0.003), indicating that <span class="smallcaps">DreamDojo</span> is able to serve as a reliable simulator for policy evaluation.

![](images/214c781115f6c14c741a3c7ba4a910961eaee45fefbc3f4ed205c96c22717ccb.webp)

Figure 5a: Real vs. <span class="smallcaps">DreamDojo</span> success rates.

![](images/fa62629c89f9f02c4d45bda10a5af1c80abb81ba472f5e85a0fd529d713fc6a0.webp)

Figure 5b: Model-based planning results.

Figure 5: **Downstream applications.** We show evidences that can be readily applied to benefit robot learning in policy evaluation without requiring real-world deployment, as well as for test-time model-based planning.

![](images/6c39bc77571825e669465067894f5badc0984855205c39172e12a6b39b6b4ab2.webp)

Figure 6: **Live teleoperation.** We can teleoperate a virtual G1 robot using the PICO VR controller in real time.

**Model-based planning.** Being able to simulate future outcomes conditioned on actions allows model-based planning that can strengthen and correct the policies at test time \[69\]. In this paper, we adopt a simple algorithm for model-based planning. Specifically, similar to the policy evaluation experiment above, we setup 10 AgiBot fruit packing scenes as our touchstone. We ensemble 5 model checkpoints from training to generate action proposals that exhibit sufficient variance at inference time. These action proposals are sent to <span class="smallcaps">DreamDojo</span> to predict future video trajectories. To ensure execution efficiency, we batch all the action inputs and process them using the distilled <span class="smallcaps">DreamDojo</span>-2B. Subsequently, the best proposal is selected by an external value model that takes a short video clip as input and is executed by the robot. The implementation details of the value model are provided in the Appendix.

We experiment with two different groups of checkpoints. The results are presented in Fig. 5. While our world model will introduce additional latency, it will also significantly improve the overall performance. With the help of <span class="smallcaps">DreamDojo</span>, the policies can anticipate the outcomes of their predictions in advance and adaptively select the most promising mode for execution. For the policy group that has a larger performance variance, our approach improves the success rate by 17% over the best model checkpoint. Compared to uniformly sampling from all policy proposals, applying model-based planning with <span class="smallcaps">DreamDojo</span> yields nearly a 2$\times$ increase in success rate. Another policy group, which mainly consists of converged checkpoints, yields a smaller yet still nearly a 2$\times$ increase in success rate. These results highlight the huge promise of <span class="smallcaps">DreamDojo</span> for online policy steering. Based on the observation that ensembling models with greater variance has a higher probability of improvement, we anticipate that using policies from more diverse architectures \[11\] may further boost performance gains.

**Live teleoperation.** We can also provide action conditions by connecting the teleoperation devices used for robot data collection to <span class="smallcaps">DreamDojo</span>. To verify this, we deploy <span class="smallcaps">DreamDojo</span>-2B on a local desktop equipped with an NVIDIA RTX 5090 GPU and connect a PICO VR controller to capture the upper-body action inputs for the G1 robot. As a result, we found that we could directly teleoperate the virtual robot at real-time speed. An example is shown in Fig. 6. For live teleoperation videos, please visit our website.

# 5 Conclusion

In this paper, we introduce <span class="smallcaps">DreamDojo</span>, a foundation world model that can simulate dexterous robotics tasks and generalize to unseen scenarios. Our model is pretrained on large-scale human datasets that encompass a wide variety of daily interactions. To further enhance knowledge transfer and action controllability, continuous latent actions are introduced as proxy actions for all videos. We further introduce a distillation pipeline that enables stable long-horizon interactions at real-time speed. Extensive evaluations underscore the significance of <span class="smallcaps">DreamDojo</span>, demonstrating improved physics understanding and action following in out-of-distribution scenarios, a positive correlation with real-world evaluations, and real-time interactivity for live teleoperation and test-time policy steering. We hope our effort can pave the way for general-purpose robot world models.

**Limitations.** While <span class="smallcaps">DreamDojo</span> demonstrates significant improvements over the baseline, it is by no means perfect when simulating uncommon actions, such as slapping and fast waving. Additionally, when conducting policy evaluation, the absolute success rates in <span class="smallcaps">DreamDojo</span> are often higher than their real counterparts, indicating a limitation in accurately generating nuanced failures. Future work should explore how to cover broader action distribution, e.g. , using policy rollouts \[121, 28\]. We also believe that there remains significant space for improving inference speed through engineering optimizations \[29, 66, 83, 106\]. In addition, our model does not naturally support multi-view simulation, which is crucial for state-of-the-art policies \[6, 7\]. Moreover, how to retain the pretrained knowledge as much as possible has not been studied in depth. Future work could explore other fine-tuning strategies \[32, 97\] to achieve better post-training performance on the target embodiment.

# A Acknowledgement

We would like to thank Fernando Castaneda, Yunhao Ge, Sally Huynh, Yen-Chen Lin, Alec Nagal, Connor Pedersen, Shreya Raj, Yinzhen Xu, and the rest of the members of the GEAR Team for their invaluable support and feedback throughout this project. We also appreciate all the anonymous participants who contributed to the human evaluation.

# B Related Work

**World model.** World models can simulate world transitions in response to actions, which have been proven critical for developing intelligent agents \[24, 25, 2, 72\]. Building upon advances in generative models, a surge of works have developed high-quality video world models for simulating interactive games \[109, 45, 2, 23, 65, 66, 105, 78, 42, 26\] and autonomous driving \[48, 46, 33, 74, 99, 4\]. Motivated by successes in these domains, recent works have also introduced video generative models to simulate robot manipulation tasks \[94, 89, 52, 120, 40, 22\], which hold great promise for scalable policy evaluation \[54, 71, 110, 84, 81\], reinforcement learning \[98, 96, 53, 41, 121, 116\], and policy steering \[118, 3, 38, 17, 95, 69\]. However, existing models are typically trained and evaluated in in-distribution settings, leaving it unclear whether these models can truly facilitate planning in unseen scenarios.

Another thread of research focuses on world model pretraining from internet-scale videos to improve downstream performance \[76, 63, 93, 113\]. Our work is more related to works such as VAP \[90\] which utilizes 2D skeletons to unify action conditions from different robots and hands for joint training, as well as AdaWorld \[19\] and the follow-up works \[88, 20\] which propose pretraining a world model with latent actions to enhance transferability. Additionally, DexWM \[21\] leverages human videos to help generalization to unseen dexterous manipulation skills. However, they primarily focus on tabletop datasets in laboratory setups and demonstrate inferior visual quality compared to recent advancements. In contrast, we introduce the first foundation world model for dexterous manipulation, which exhibits strong generalization in simulating diverse out-of-distribution manipulation skills across multiple embodiments.

**Latent action.** Internet-scale video is an intriguing source for sparking emergent abilities \[100, 92\], but the unavailability of action labels could significantly hinder learning efficiency. To address this issue, latent actions have recently been proposed as a promising approach for learning from unlabeled videos \[75, 104, 39, 10, 115\]. Besides serving as supervision for policy learning, latent actions can also be utilized as a control interface for world models \[8, 12, 19, 88, 20\]. Several works have also demonstrated the effectiveness of continuous latent actions \[19, 55, 102, 60\]. Inspired by these explorations, we extract latent actions as a unified proxy for our foundation world model and investigate how this approach can promote robust generalization when interacting with unseen objects after adapting to new embodiments.

**Autoregressive video generation.** Autoregressive video generation offers the finest granularity and flexibility for interaction \[91\], which is well-suited for action-conditioned world modeling \[85, 8, 19, 36\]. To accelerate inference speed, previous methods \[108, 56\] distill the bidirectional model into an autoregressive student model that only requires fewer steps to generate videos of comparable quality. More recently, Self Forcing and its follow-ups \[35, 59, 16, 77, 114\] further reduce long-term drift by mirroring the inference process during training. Building upon these techniques, we present a distillation pipeline that significantly boosts inference speed to real-time levels while ensuring the final model is aware of historical context. This makes our distilled model readily applicable to various downstream tasks, such as performing long-horizon dexterous teleoperation in real time.

![](images/c182b6511eb55e9d7182fbaadb9f76e4ece33a34451ccdc60ff243eb1130e31a.webp)

Figure 7: **Web UI for human preference evaluation.** To intuitively compare physics correctness and action controls, we devise a web UI that can display the ground-truth video alongside two videos generated by two different models simultaneously. The order of the generated videos will be randomly switched to avoid any potential bias.

# C Human Preference Evaluation

Fig. 7 shows our web UI for our human preference evaluation, allowing the evaluators to assess physics correctness and action following intuitively.

# D Additional Visualizations

## D.1 Effects of Our Data Mixtures

In addition to the quantitative evaluations, we demonstrate the effectiveness of human data pretraining through visualizations. The samples in Fig. 8 verify that incorporating human data pretraining is essential for precise physics modeling of objects not captured by the robot dataset.

## D.2 Effects of Our Model Designs

We provide qualitative comparisons of the results from different model designs as outlined in Table 5. Both relative actions and chunked injection significantly enhance simulation quality, underscoring their importance for achieving precise action controllability. Additionally, the proposed temporal consistency loss further reinforces the modeling quality of objects.

![](images/617d805a80a5ae529f201bb03080e59591bec6b0246149b40162df03797dd754.webp)

Figure 8: **Qualitative comparison of human data pretraining effects.** Through pretraining on diverse human interaction data, <span class="smallcaps">DreamDojo</span> acquires a generalizable understanding of general physics, resulting in more realistic simulation for objects that are unseen in the target robot dataset.

![](images/044b19838967d13fc71f3b2a85f7af3a7670f813efbe7ca5bca79650b00daa9e.webp)

Figure 9: **Qualitative comparison of our design choices.** Applying all our techniques results in the best capabilities for object modeling and action following.

## D.3 Benefits of Distillation

We compare the 1-minute videos generated by the teacher model and the student model in Fig. 10. <span class="smallcaps">DreamDojo</span> can continuously predict long-horizon rollouts in real time with strong stability and action following.

In Fig. 11, we also visualize representative samples that illustrate the superior consistency of the student model. The distilled <span class="smallcaps">DreamDojo</span> can recover objects from occlusions by modeling a short context, whereas the teacher model is unable to achieve this due to its single-frame conditioning.

## D.4 DreamDojo-HV Samples

To assist a better understanding of the DreamDojo-HV dataset, we visualize more data samples in Fig. 12, highlighting its extensive coverage of interaction types and scenarios.

## D.5 PSNR Curves in Post-Training

We visualize how the PSNR scores will evolve during post-training. Fig. 13 shows that pretraining with latent actions can reach a much higher upper bound than action-free pretraining and without pretraining, especially on EgoDex Eval.

## D.6 Value Model

To automatically judge the value of the predicted futures, we train an external model based on the DINOv2 \[64\] architecture. Our value model takes a video clip consisting of 4 frames as input. The DINOv2 backbone is frozen and independently extracts image features from each frame. The features from all frames are then processed by a value prediction module with global attention. The value prediction module is trained to estimate the number of time steps remaining until each subtask boundary, which is defined as the keyframe between consecutive subtask language annotations. The ground-truth value is normalized by the maximum subtask interval in the dataset. For each generated video, the value estimation is performed as a sliding window with a stride of 1. The final value of the current video is defined as the average of all clips from the start to the dip before the estimated value increases. The action proposal with the lowest value (i.e. , closest to subtask completion) will be selected for real-world execution. A visualization of the accuracy of our value model is shown in Fig. 14.

![](images/69ee147de5e643d8311b9da775ca4d12a9cf98103ff4b443a1eccac6e1cb8862.webp)

Figure 10: **Long-horizon rollouts for 1 minute.** Note that the teacher model generates videos in a chunk-wise manner and operates at a speed (2.72 FPS) that is 4<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>×</mi><annotation encoding="application/x-tex">\times</annotation></semantics></math> slower than that of the student model (10.81 FPS).

![](images/495e37b297c7abbaa48fc87d84e99e04203e9b9cc2165f2f2477e60fd81c8846.webp)

Figure 11: **The advantage of student context.** The student model exhibits better consistency in handling occlusions and camera shifts, while the teacher model has no way to ensure that due to the missing context.

![](images/f15cd8e8e1f7903d98c505737077265a76c9eafbbaec72e3785e5496ce976d52.webp)

Figure 12: **Diversity of DreamDojo-HV.** We visualize more samples from the curated DreamDojo-HV dataset, which encompasses extremely diverse actions and tool-using scenarios.

![](images/f3f031544e1f38fac18f10c43e6c7823d3420e37a0a91fd8fd53edeb1f852a8f.webp)

Figure 13a: Post-training PSNR curves on In-lab Eval.

![](images/00fd6eec071c3ea7b62acb12dfb2b4e0c7063d7e2f8ec42dcc416062302e40f0.webp)

Figure 13b: Post-training PSNR curves on EgoDex Eval.

Figure 13: **Post-training PSNR curves using different action conditioning.** Latent action conditioning can achieve comparable performance as high-quality action labels obtained using extra devices. On EgoDex Eval, our approach can also reach a much higher upper bound compared to action-free pretraining and without pretraining.

![](images/091180e2a93077df855364fe5e7c833883bf8fef42db3e2f4e2098b6c4801bf1.webp)

![](images/b39bca649b82b7448ecb001603bc4e45049a1e208fb50bd9e68fa302a2dcf568.webp)

Figure 14: **Value model estimation.** We visualize the estimated value and the ground-truth value of two representative episodes. Our value model reliably estimates the number of steps remaining to complete the current subtask.

## References

[1] Arslan Ali, Junjie Bai, Maciej Bala, Yogesh Balaji, Aaron Blakeman, Tiffany Cai, Jiaxin Cao, Tianshi Cao, Elizabeth Cha, Yu-Wei Chao, et al. . , 2025.

[2] Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, and François Fleuret. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[3] Mido Assran, Adrien Bardes, David Fan, Quentin Garrido, Russell Howes, Matthew Muckley, Ammar Rizvi, Claire Roberts, Koustuv Sinha, Artem Zholus, et al. . , 2025.

[4] Amir Bar, Gaoyue Zhou, Danny Tran, Trevor Darrell, and Yann LeCun. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2025.

[5] Hongzhe Bi, Lingxuan Wu, Tianwei Lin, Hengkai Tan, Zhizhong Su, Hang Su, and Jun Zhu. . In *Proc. of the Conf. on Artificial Intelligence (AAAI)*, 2025.

[6] Johan Bjorck, Fernando Castañeda, Nikita Cherniadev, Xingye Da, Runyu Ding, Linxi Fan, Yu Fang, Dieter Fox, Fengyuan Hu, Spencer Huang, et al. . , 2025.

[7] Kevin Black, Noah Brown, Danny Driess, Adnan Esmail, Michael Equi, Chelsea Finn, Niccolo Fusai, Lachy Groom, Karol Hausman, Brian Ichter, et al. . , 2024.

[8] Jake Bruce, Michael Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, et al. . In *Proc. of the International Conf. on Machine learning (ICML)*, 2024.

[9] Qingwen Bu, Jisong Cai, Li Chen, Xiuqi Cui, Yan Ding, Siyuan Feng, Shenyuan Gao, Xindong He, Xuan Hu, Xu Huang, et al. . , 2025.

[10] Qingwen Bu, Yanting Yang, Jisong Cai, Shenyuan Gao, Guanghui Ren, Maoqing Yao, Ping Luo, and Hongyang Li. . In *Proc. Robotics: Science and Systems (RSS)*, 2025.

[11] Jiahang Cao, Yize Huang, Hanzhong Guo, Rui Zhang, Mu Nan, Weijian Mai, Jiaxu Wang, Hao Cheng, Jingkai Sun, Gang Han, et al. . , 2025.

[12] Xiaoyu Chen, Junliang Guo, Tianyu He, Chuheng Zhang, Pushi Zhang, Derek Cathera Yang, Li Zhao, and Jiang Bian. . , 2024.

[13] Boyuan Chen, Tianyuan Zhang, Haoran Geng, Kiwhan Song, Caiyi Zhang, Peihao Li, William Freeman, Jitendra Malik, Pieter Abbeel, Russ Tedrake, et al. . , 2025.

[14] Xiaoyu Chen, Hangxing Wei, Pushi Zhang, Chuheng Zhang, Kaixin Wang, Yanjiang Guo, Rushuai Yang, Yucen Wang, Xinquan Xiao, Li Zhao, et al. . , 2025.

[15] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. . , 2025.

[16] Justin Cui, Jie Wu, Ming Li, Tao Yang, Xiaojie Li, Rui Wang, Andrew Bai, Yuanhao Ban, and Cho-Jui Hsieh. . , 2025.

[17] Maximilian Du and Shuran Song. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[18] Shenyuan Gao, Jiazhi Yang, Li Chen, Kashyap Chitta, Yihang Qiu, Andreas Geiger, Jun Zhang, and Hongyang Li. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[19] Shenyuan Gao, Siyuan Zhou, Yilun Du, Jun Zhang, and Chuang Gan. . In *Proc. of the International Conf. on Machine learning (ICML)*, 2025.

[20] Quentin Garrido, Tushar Nagarajan, Basile Terver, Nicolas Ballas, Yann LeCun, and Michael Rabbat. . , 2026.

[21] Raktim Gautam Goswami, Amir Bar, David Fan, Tsung-Yen Yang, Gaoyue Zhou, Prashanth Krishnamurthy, Michael Rabbat, Farshad Khorrami, and Yann LeCun. . , 2025.

[22] Yanjiang Guo, Lucy Xiaoyang Shi, Jianyu Chen, and Chelsea Finn. . , 2025.

[23] Junliang Guo, Yang Ye, Tianyu He, Haoyu Wu, Yushu Jiang, Tim Pearce, and Jiang Bian. . , 2025.

[24] David Ha and Jürgen Schmidhuber. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2018.

[25] Danijar Hafner, Jurgis Pasukonis, Jimmy Ba, and Timothy Lillicrap. . , 2025.

[26] Danijar Hafner, Wilson Yan, and Timothy Lillicrap. . , 2025.

[27] Jonathan Ho and Tim Salimans. . , 2022.

[28] Daniel Ho, Jack Monas, Juntao Ren, and Christina Yu. , 2025.

[29] Yicong Hong, Yiqun Mei, Chongjian Ge, Yiran Xu, Yang Zhou, Sai Bi, Yannick Hold-Geoffroy, Mike Roberts, Matthew Fisher, Eli Shechtman, et al. . , 2025.

[30] Ryan Hoque, Peide Huang, David Yoon, Mouli Sivapurapu, and Jian Zhang. . , 2025.

[31] Alain Hore and Djemel Ziou. . In *Proc. of the International Conf. on Pattern Recognition (ICPR)*, 2010.

[32] Edward Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. . In *Proc. of the International Conf. on Learning Representations (ICLR)*, 2022.

[33] Anthony Hu, Lloyd Russell, Hudson Yeo, Zak Murez, George Fedoseev, Alex Kendall, Jamie Shotton, and Gianluca Corrado. . , 2023.

[34] Yafei Hu, Quanting Xie, Vidhi Jain, Jonathan Francis, Jay Patrikar, Nikhil Keetha, Seungchan Kim, Yaqi Xie, Tianyi Zhang, Hao-Shu Fang, et al. . , 2023.

[35] Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[36] Xun Huang. , 2025.

[37] Siqiao Huang, Jialong Wu, Qixing Zhou, Shangchen Miao, and Mingsheng Long. . , 2025.

[38] Arnav Kumar Jain, Vibhakar Mohta, Subin Kim, Atiksh Bhardwaj, Juntao Ren, Yunhai Feng, Sanjiban Choudhury, and Gokul Swamy. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[39] Joel Jang, Seonghyeon Ye, Zongyu Lin, Jiannan Xiang, Johan Bjorck, Yu Fang, Fengyuan Hu, Spencer Huang, Kaushil Kundalia, Yen-Chen Lin, et al. . In *Proc. Conf. on Robot Learning (CoRL)*, 2025.

[40] Yuxin Jiang, Shengcong Chen, Siyuan Huang, Liliang Chen, Pengfei Zhou, Yue Liao, Xindong He, Chiming Liu, Hongsheng Li, Maoqing Yao, et al. . , 2025.

[41] Zhennan Jiang, Kai Liu, Yuxin Qin, Shuai Tian, Yupeng Zheng, Mingcai Zhou, Chao Yu, Haoran Li, and Dongbin Zhao. . , 2025.

[42] Anssi Kanervisto, Dave Bignell, Linda Yilin Wen, Martin Grayson, Raluca Georgescu, Sergio Valcarcel Macua, Shan Zheng Tan, Tabish Rashid, Tim Pearce, Yuhan Cao, et al. . , 2025.

[43] Simar Kareer, Karl Pertsch, James Darpinian, Judy Hoffman, Danfei Xu, Sergey Levine, Chelsea Finn, and Suraj Nair. . , 2025.

[44] Alexander Khazatsky, Karl Pertsch, Suraj Nair, Ashwin Balakrishna, Sudeep Dasari, Siddharth Karamcheti, Soroush Nasiriany, Mohan Kumar Srirama, Lawrence Yunliang Chen, Kirsty Ellis, et al. . , 2024.

[45] Seung Wook Kim, Yuhao Zhou, Jonah Philion, Antonio Torralba, and Sanja Fidler. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2020.

[46] Seung Wook Kim, Jonah Philion, Antonio Torralba, and Sanja Fidler. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2021.

[47] Diederik Kingma and Max Welling. . , 2013.

[48] Lingdong Kong, Wesley Yang, Jianbiao Mei, Youquan Liu, Ao Liang, Dekai Zhu, Dongyue Lu, Wei Yin, Xiaotao Hu, Mingkai Jia, et al. . , 2025.

[49] Yann LeCun. . , 2022.

[50] Xuanlin Li, Kyle Hsu, Jiayuan Gu, Karl Pertsch, Oier Mees, Homer Rich Walke, Chuyuan Fu, Ishikaa Lunawat, Isabel Sieh, Sean Kirmani, et al. . , 2024.

[51] Qixiu Li, Yu Deng, Yaobo Liang, Lin Luo, Lei Zhou, Chengtang Yao, Lingqi Zeng, Zhiyuan Feng, Huizhi Liang, Sicheng Xu, et al. . , 2025.

[52] Shuang Li, Yihuai Gao, Dorsa Sadigh, and Shuran Song. . In *Proc. Robotics: Science and Systems (RSS)*, 2025.

[53] Hengtao Li, Pengxiang Ding, Runze Suo, Yihao Wang, Zirui Ge, Dongyuan Zang, Kexian Yu, Mingyang Sun, Hongyin Zhang, Donglin Wang, et al. . , 2025.

[54] Yaxuan Li, Yichen Zhu, Junjie Wen, Chaomin Shen, and Yi Xu. . , 2025.

[55] Anthony Liang, Pavel Czempin, Matthew Hong, Yutai Zhou, Erdem Biyik, and Stephen Tu. . , 2025.

[56] Shanchuan Lin, Ceyuan Yang, Hao He, Jianwen Jiang, Yuxi Ren, Xin Xia, Yang Zhao, Xuefeng Xiao, and Lu Jiang. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[57] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. . , 2022.

[58] Vincent Liu, Ademi Adeniji, Haotian Zhan, Siddhant Haldar, Raunaq Bhirangi, Pieter Abbeel, and Lerrel Pinto. . , 2025.

[59] Kunhao Liu, Wenbo Hu, Jiale Xu, Ying Shan, and Shijian Lu. . , 2025.

[60] Mingyu Liu, Jiuhe Shu, Hui Chen, Zeju Li, Canyu Zhao, Jiange Yang, Shenyuan Gao, Hao Chen, and Chunhua Shen. . , 2025.

[61] Ilya Loshchilov and Frank Hutter. . In *Proc. of the International Conf. on Learning Representations (ICLR)*, 2019.

[62] Hao Luo, Yicheng Feng, Wanpeng Zhang, Sipeng Zheng, Ye Wang, Haoqi Yuan, Jiazheng Liu, Chaoyi Xu, Qin Jin, and Zongqing Lu. . , 2025.

[63] Russell Mendonca, Shikhar Bahl, and Deepak Pathak. . In *Proc. Robotics: Science and Systems (RSS)*, 2023.

[64] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. . , 2023.

[65] Jack Parker-Holder, Philip Ball, Jake Bruce, Vibhavari Dasagi, Kristian Holsheimer, Christos Kaplanis, Alexandre Moufarek, Guy Scully, Jeremy Shar, Jimmy Shi, et al. , 2024.

[66] Philip Ball, Jakob Bauer, Frank Belletti, Bethanie Brownfield, Ariel Ephrat, Shlomi Fruchter, Agrim Gupta, Kristian Holsheimer, Aleksander Holynski, Jiri Hron, et al. , 2025.

[67] Georgios Pavlakos, Dandan Shan, Ilija Radosavovic, Angjoo Kanazawa, David Fouhey, and Jitendra Malik. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[68] William Peebles and Saining Xie. . In *Proc. of the IEEE International Conf. on Computer Vision (ICCV)*, 2023.

[69] Han Qi, Haocheng Yin, Aris Zhu, Yilun Du, and Heng Yang. . , 2025.

[70] Ri-Zhao Qiu, Shiqi Yang, Xuxin Cheng, Chaitanya Chawla, Jialong Li, Tairan He, Ge Yan, David Yoon, Ryan Hoque, Lars Paulsen, et al. . In *Proc. Conf. on Robot Learning (CoRL)*, 2025.

[71] Julian Quevedo, Percy Liang, and Sherry Yang. . , 2025.

[72] Jonathan Richens, Tom Everitt, and David Abel. . In *Proc. of the International Conf. on Machine learning (ICML)*, 2025.

[73] Javier Romero, Dimitrios Tzionas, and Michael J Black. . , 2022.

[74] Lloyd Russell, Anthony Hu, Lorenzo Bertoni, George Fedoseev, Jamie Shotton, Elahe Arani, and Gianluca Corrado. . , 2025.

[75] Dominik Schmidt and Minqi Jiang. . In *Proc. of the International Conf. on Learning Representations (ICLR)*, 2024.

[76] Younggyo Seo, Kimin Lee, Stephen James, and Pieter Abbeel. . In *Proc. of the International Conf. on Machine learning (ICML)*, 2022.

[77] Joonghyuk Shin, Zhengqi Li, Richard Zhang, Jun-Yan Zhu, Jaesik Park, Eli Shechtman, and Xun Huang. . , 2025.

[78] Wenqiang Sun, Fangyun Wei, Jinjing Zhao, Xi Chen, Zilong Chen, Hongyang Zhang, Jun Zhang, and Yan Lu. . , 2025.

[79] Wenqiang Sun, Haiyu Zhang, Haoyuan Wang, Junta Wu, Zehan Wang, Zhenwei Wang, Yunhong Wang, Jun Zhang, Tengfei Wang, and Chunchao Guo. . , 2025.

[80] Richard S Sutton. . , 1991.

[81] Gemini Robotics Team, Coline Devin, Yilun Du, Debidatta Dwibedi, Ruiqi Gao, Abhishek Jindal, Thomas Kipf, Sean Kirmani, Fangchen Liu, Anirudha Majumdar, et al. . , 2025.

[82] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. . , 2025.

[83] Robbyant Team, Zelin Gao, Qiuyu Wang, Yanhong Zeng, Jiapeng Zhu, Ka Leong Cheng, Yixuan Li, Hanlin Wang, Yinghao Xu, Shuailei Ma, et al. . , 2026.

[84] Wei-Cheng Tseng, Jinwei Gu, Qinsheng Zhang, Hanzi Mao, Ming-Yu Liu, Florian Shkurti, and Lin Yen-Chen. . , 2025.

[85] Dani Valevski, Yaniv Leviathan, Moab Arar, and Shlomi Fruchter. . In *Proc. of the International Conf. on Learning Representations (ICLR)*, 2025.

[86] Chen Wang, Haochen Shi, Weizhuo Wang, Ruohan Zhang, Li Fei-Fei, and C Karen Liu. . In *Proc. Robotics: Science and Systems (RSS)*, 2024.

[87] Xiang Wang, Shiwei Zhang, Hangjie Yuan, Zhiwu Qing, Biao Gong, Yingya Zhang, Yujun Shen, Changxin Gao, and Nong Sang. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[88] Yucen Wang, Fengming Zhang, De-Chuan Zhan, Li Zhao, Kaixin Wang, and Jiang Bian. . , 2025.

[89] Lirui Wang, Kevin Zhao, Chaoqi Liu, and Xinlei Chen. . , 2025.

[90] Yuang Wang, Chao Wen, Haoyu Guo, Sida Peng, Minghan Qin, Hujun Bao, Xiaowei Zhou, and Ruizhen Hu. . In *Proc. of the IEEE International Conf. on Computer Vision (ICCV)*, 2025.

[91] Wenming Weng, Ruoyu Feng, Yanhui Wang, Qi Dai, Chunyu Wang, Dacheng Yin, Zhiyuan Zhao, Kai Qiu, Jianmin Bao, Yuhui Yuan, et al. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[92] Thaddäus Wiedemer, Yuxuan Li, Paul Vicol, Shixiang Shane Gu, Nick Matarese, Kevin Swersky, Been Kim, Priyank Jaini, and Robert Geirhos. . , 2025.

[93] Jialong Wu, Haoyu Ma, Chaoyi Deng, and Mingsheng Long. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2023.

[94] Jialong Wu, Shaofeng Yin, Ningya Feng, Xu He, Dong Li, Jianye Hao, and Mingsheng Long. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2024.

[95] Yilin Wu, Ran Tian, Gokul Swamy, and Andrea Bajcsy. . In *Proc. Robotics: Science and Systems (RSS)*, 2025.

[96] Junjin Xiao, Yandan Yang, Xinyuan Chang, Ronghan Chen, Feng Xiong, Mu Xu, Wei-Shi Zheng, and Qing Zhang. . , 2025.

[97] Yajat Yadav, Zhiyuan Zhou, Andrew Wagenmaker, Karl Pertsch, and Sergey Levine. . , 2025.

[98] Mengjiao Yang, Yilun Du, Kamyar Ghasemipour, Jonathan Tompson, Dale Schuurmans, and Pieter Abbeel. . In *Proc. of the International Conf. on Learning Representations (ICLR)*, 2024.

[99] Jiazhi Yang, Shenyuan Gao, Yihang Qiu, Li Chen, Tianyu Li, Bo Dai, Kashyap Chitta, Penghao Wu, Jia Zeng, Ping Luo, et al. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[100] Sherry Yang, Jacob Walker, Jack Parker-Holder, Yilun Du, Jake Bruce, Andre Barreto, Pieter Abbeel, and Dale Schuurmans. . In *Proc. of the International Conf. on Machine learning (ICML)*, 2024.

[101] Ruihan Yang, Qinxi Yu, Yecheng Wu, Rui Yan, Borui Li, An-Chieh Cheng, Xueyan Zou, Yunhao Fang, Xuxin Cheng, Ri-Zhao Qiu, et al. . , 2025.

[102] Jiange Yang, Yansong Shi, Haoyi Zhu, Mingyu Liu, Kaijing Ma, Yating Wang, Gangshan Wu, Tong He, and Limin Wang. . , 2025.

[103] Jiazhi Yang, Kashyap Chitta, Shenyuan Gao, Long Chen, Yuqian Shao, Xiaosong Jia, Hongyang Li, Andreas Geiger, Xiangyu Yue, and Li Chen. . In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[104] Seonghyeon Ye, Joel Jang, Byeongguk Jeon, Sejune Joo, Jianwei Yang, Baolin Peng, Ajay Mandlekar, Reuben Tan, Yu-Wei Chao, Bill Yuchen Lin, et al. . In *Proc. of the International Conf. on Learning Representations (ICLR)*, 2025.

[105] Deheng Ye, Fangyun Zhou, Jiacheng Lv, Jianqi Ma, Jun Zhang, Junyan Lv, Junyou Li, Minwen Deng, Mingyu Yang, Qiang Fu, et al. . , 2025.

[106] Seonghyeon Ye, Yunhao Ge, Kaiyuan Zheng, Shenyuan Gao, Sihyun Yu, George Kurian, Suneel Indupuru, You Liang Tan, Chuning Zhu, Jiannan Xiang, et al. , 2026.

[107] Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Fredo Durand, William Freeman, and Taesung Park. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2024.

[108] Tianwei Yin, Qiang Zhang, Richard Zhang, William Freeman, Fredo Durand, Eli Shechtman, and Xun Huang. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2025.

[109] Jiwen Yu, Yiran Qin, Haoxuan Che, Quande Liu, Xintao Wang, Pengfei Wan, Di Zhang, Kun Gai, Hao Chen, and Xihui Liu. . , 2025.

[110] Lukas Zbinden, Nigel Nelson, Juo-Tung Chen, Xinhao Chen, Ji Woong, Mahdi Azizian, Axel Krieger, Sean Huver, et al. . , 2025.

[111] Richard Zhang, Phillip Isola, Alexei Efros, Eli Shechtman, and Oliver Wang. . In *Proc. IEEE Conf. on Computer Vision and Pattern Recognition (CVPR)*, 2018.

[112] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. . In *Proc. of the IEEE International Conf. on Computer Vision (ICCV)*, 2023.

[113] Lixuan Zhang, Meina Kan, Shiguang Shan, and Xilin Chen. . In *Proc. of the European Conf. on Computer Vision (ECCV)*, 2024.

[114] Ke Zhang, Yiqun Mei, Jiacong Xu, and Vishal M Patel. . , 2025.

[115] Chuheng Zhang, Tim Pearce, Pushi Zhang, Kaixin Wang, Xiaoyu Chen, Wei Shen, Li Zhao, and Jiang Bian. In *Advances in Neural Information Processing Systems (NeurIPS)*, 2025.

[116] Jiahui Zhang, Ze Huang, Chun Gu, Zipei Ma, and Li Zhang. . , 2025.

[117] Ruijie Zheng, Jing Wang, Scott Reed, Johan Bjorck, Yu Fang, Fengyuan Hu, Joel Jang, Kaushil Kundalia, Zongyu Lin, Loic Magne, et al. . In *Proc. Conf. on Robot Learning (CoRL)*, 2025.

[118] Gaoyue Zhou, Hengkai Pan, Yann LeCun, and Lerrel Pinto. . In *Proc. of the International Conf. on Machine learning (ICML)*, 2025.

[119] Fangqi Zhu, Hongtao Wu, Song Guo, Yuxiao Liu, Chilam Cheang, and Tao Kong. . In *Proc. of the IEEE International Conf. on Computer Vision (ICCV)*, 2025.

[120] Chuning Zhu, Raymond Yu, Siyuan Feng, Benjamin Burchfiel, Paarth Shah, and Abhishek Gupta. . In *Proc. Robotics: Science and Systems (RSS)*, 2025.

[121] Fangqi Zhu, Zhengyang Yan, Zicong Hong, Quanxin Shou, Xiao Ma, and Song Guo. . , 2025.
