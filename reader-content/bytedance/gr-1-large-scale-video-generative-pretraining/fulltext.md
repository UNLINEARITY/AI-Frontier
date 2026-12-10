---
id: bytedance:gr-1-large-scale-video-generative-pretraining
title: Unleashing Large-Scale Video Generative Pre-training for Visual Robot Manipulation
source_url: https://arxiv.org/abs/2312.13139
source_sha256: 9a623a395e4eb6229e125f9b037603084421fbec775069e13eda71c941599ae5
ocr_sha256: 98ef68bd8f2808c164ac4e78073d9fcd48cb990e7cd9b7ab15fe214b81ccfd0e
---

# UNLEASHING LARGE-SCALE VIDEO GENERATIVE PRE-TRAINING FOR VISUAL ROBOT MANIPULATION

Hongtao Wu $^{\dagger}$, Ya Jing $^{\dagger}$, Chilam Cheang, Guangzeng Chen, Jiafeng Xu, Xinghang Li, Minghuan Liu, Hang Li, Tao Kong $^{\ddagger}$ ByteDance Research
{wuhongtao.123,kongtao}@bytedance.com

$^{\dagger}$ Equal contribution. $^{\ddagger}$ Corresponding authors.

## ABSTRACT

Generative pre-trained models have demonstrated remarkable effectiveness in language and vision domains by learning useful representations. In this paper, we extend the scope of this effectiveness by showing that visual robot manipulation can significantly benefit from large-scale video generative pre-training. We introduce GR-1, a straightforward GPT-style model designed for multi-task language-conditioned visual robot manipulation. GR-1 takes as inputs a language instruction, a sequence of observation images, and a sequence of robot states. It predicts robot actions as well as future images in an end-to-end manner. Thanks to a flexible design, GR-1 can be seamlessly finetuned on robot data after pre-trained on a large-scale video dataset. We perform extensive experiments on the challenging CALVIN benchmark and a real robot. On CALVIN benchmark, our method outperforms state-of-the-art baseline methods and improves the success rate from 88.9% to 94.9%. In the setting of zero-shot unseen scene generalization, GR-1 improves the success rate from 53.3% to 85.4%. In real robot experiments, GR-1 also outperforms baseline methods and shows strong potentials in generalization to unseen scenes and objects. We provide inaugural evidence that a unified GPT-style transformer, augmented with large-scale video generative pre-training, exhibits remarkable generalization to multi-task visual robot manipulation. Project page: https://GR1-Manipulation.github.io

## 1 INTRODUCTION

Recently, generative pre-trained models have demonstrated impressive performance in both natural language processing (NLP) and computer vision (CV) (Brown et al., 2020; Chen et al., 2020; He et al., 2022; Touvron et al., 2023). They model sequences of inputs in a generative manner and pre-train on large-scale datasets before finetuning on specific tasks. Large-scale pre-training allows these models to learn general patterns from large datasets and thus enables them to easily generalize to related finetuning tasks with inherited generalizability and robustness. Robotics data is also generative in a sense that the observation is only revealed after the action is taken. However, unlike NLP and CV, robot data is sparse, as its collection often requires costly and time-consuming human demonstrations. Moreover, robot data is multi-modal, including images, robot states, actions, and language instructions. To address these challenges, prior research has delved into diverse pre-training methods, aiming to enhance the learning capabilities of robots (Nair et al., 2022; Radosavovic et al., 2022; Seo et al., 2023; Radosavovic et al., 2023; Parisi et al., 2022; Shah et al., 2023; Lin et al., 2023; Kumar et al., 2022; Liu et al., 2022; Yen-Chen et al., 2020).

In this paper, we adapt similar generative pre-training paradigm for tackling the challenging problem of multi-task language-conditioned visual robot manipulation. We argue that video generative pre-training is a closely related task to robot action learning for the reason that a robot trajectory itself contains a video sequence. The ability to forecast future frames based on past images and language instructions empowers the robot to anticipate forthcoming events, thereby facilitating the generation of relevant and suitable actions. To this end, we propose to leverage large-scale video generative pre-training for efficient and effective learning of multi-task visual robot manipulation. We introduce GR-1 (Fig. 1), a straightforward GPT-style model which takes as input a language instruction, a sequence of observation images, and a sequence of robot states and predicts robot actions and future images in an end-to-end manner. GR-1 is first pre-trained on video prediction using a large-scale video dataset (Grauman et al., 2022), and subsequently undergoes seamless fine-tuning with robot data. We perform extensive experiments on the challenging CALVIN benchmark, which contains 34 different manipulation tasks with language instructions. Results show that our method outperforms state-of-the-art baseline methods and improves 1) the success rate from 88.9% to 94.9% and 2) the average length (average number of completed tasks in a row of 5) from 3.06 to 4.21. More importantly, when trained on 10% data of the full dataset, GR-1 achieves a success rate of 77.8% while that of the best baseline method is 66.8%. In the setting of zero-shot unseen scene generalization, GR-1 improves the success rate from 53.3% to 85.4%. When evaluated on unseen language instructions, GR-1 also outperforms all the baseline methods. We perform real robot experiments of end-to-end object transportation and articulated object manipulation to verify the performance of GR-1 in the real world. GR-1 outperforms the comparing state-of-the-art baselines and shows promising potentials in out-of-distribution settings, including generalization to unseen scenes and unseen objects. To the best of our knowledge, GR-1 for the first time shows that a unified GPT-style transformer, augmented with large-scale video generative pre-training, is able to effectively generalize to multi-task visual robot manipulation. Key contributions of the paper includes:

![](images/197cd5e01db84e1600c0ff51d51e0cff6e6ccf300fd924a94444521c26b57705.webp)  
Figure 1: Overview of GR-1. GR-1 is first pre-trained on the task of video prediction with a large-scale video dataset. It is then finetuned on robot data to learn multi-task visual robot manipulation.

\- We show that large-scale video generative pre-training is able to effectively benefit visual robot manipulation learning.

\- We present a flexible GPT-style transformer model, GR-1, which allows large-scale video generative pre-training and robot data finetuning with a unified model. Therefore, the model trained on large-scale video datasets can be directly used for robot policy learning.

\- We conduct extensive experiments in both simulation and the real world to study the performance of GR-1 in various settings.

## 2 RELATED WORK

### 2.1 LANGUAGE-CONDITIONED VISUAL ROBOT MANIPULATION

Language-conditioned visual robot manipulation is a flexible and intuitive way for non-expert humans to instruct the robot to perform different tasks (Brohan et al., 2022; 2023; Shridhar et al., 2023;

2022; Ahn et al., 2022; Driess et al., 2023; Du et al., 2023; Guhur et al., 2023; Jang et al., 2022; Lynch & Sermanet, 2020; Lynch et al., 2022; Mees et al., 2022a;c; Ha et al., 2023). Some existing methods (Driess et al., 2023; Ahn et al., 2022; Huang et al., 2022) exploit large language models (LLMs) to plan over task domain and pass instructions to low-level action policies to generate robot actions. Ha et al. (2023) uses LLMs to scale up data generation and leverages the diffusion policy (Chi et al., 2023) to learn a language-conditioned policy. Recently, RT-2 (Brohan et al., 2023) proposes to co-fine-tune robot trajectory data and vision-language data together and achieves great generalization capabilities on novel objects and instructions. CLIPort (Shafiullah et al., 2022) and PerAct (Shridhar et al., 2023) learn language-conditioned manipulation by leveraging CLIP (Radford et al., 2021) to connect visual signals and language instructions. Hiveformer (Guhur et al., 2023) proposes to jointly model languages, multiple views, and history with a unified transformer model. These methods predict sparse end-effector keypoint poses and rely on motion planners to plan trajectories, making them less flexible compared to predicting continuous actions. Another line of work learns language-conditioned policies from unstructured play data which contains demonstrations with and without language labels (Lynch & Sermanet, 2020; Mees et al., 2022b;a). These methods leverage sequence-to-sequence conditional variational auto-encoder to generate latent plans which are used to condition the action policy. In contrast, our method uses only demonstrations with language labels and leverages a simple GPT-style transformer to model the trajectory.

### 2.2 SEQUENTIAL DECISION MAKING WITH TRANSFORMERS

There is a growing interest in using transformers (Vaswani et al., 2017) to model sequential decision-making problems. Decision Transformer (DT) (Chen et al., 2021) takes as inputs a sequence of return-to-go, observations, and actions in the past, and outputs actions auto-regressively by leveraging a causal transformer. VIMA (Jiang et al., 2022) enables a multi-modal prompting interface for generalist robot manipulation with an encoder-decoder transformer architecture. GATO (Reed et al., 2022) uses a decoder-only transformer to learn a multi-modal, multi-task, and multi-embodiment generalist policy. RoboCat (Bousmalis et al., 2023) proposes to use heterogeneous robot data to develop a self-improving agent for robot manipulation. It predicts both actions and future images. However, RoboCat does not perform video pre-training and it is goal image-conditioned instead of language-conditioned.

### 2.3 PRE-TRAINING FOR ROBOT LEARNING

Recently, pre-training for robot learning has been an active research topic (Radosavovic et al., 2022; Nair et al., 2022; Xiao et al., 2022; Radosavovic et al., 2023; Liu et al., 2022; Seo et al., 2023; Lin et al., 2023; Kumar et al., 2022; Shah et al., 2023; Jing et al., 2023; Parisi et al., 2022; Escontrela et al., 2023; Laskin et al., 2020; Brohan et al., 2023; Liu et al., 2022; Thomas et al., 2023; Schwarzer et al., 2021; Sun et al., 2023; Yen-Chen et al., 2020; Mendonca et al., 2023; Ma et al., 2022; Bhateja et al., 2023; Karamcheti et al., 2023). Some methods aim to learn useful visual representations by masked image modeling (Xiao et al., 2022; Radosavovic et al., 2022; Seo et al., 2023; Karamcheti et al., 2023) and contrastive learning (Nair et al., 2022; Sermanet et al., 2018; Jing et al., 2023; Laskin et al., 2020). Another line of work aims to first learn a world model and then train an RL agent with the learned model (Seo et al., 2023; Hafner et al., 2020). SpawnNet (Lin et al., 2023) introduces a two-stream architecture that fuses pre-trained networks with a separate network for learning generalizable policies. VPT (Baker et al., 2022) trains an inverse dynamics model from a small amount of labeled videos and uses it to label large amount of unlabeled videos for action learning in Minecraft. VIPER (Escontrela et al., 2023) leverages pre-trained video prediction models as reward signals for reinforcement learning. The video data in VPT and VIPER are both in-domain data from task environments. In contrast, our method is pre-trained on large-scale non-robotics data which is out-of-domain. Model-based approaches propose to learn a video prediction model and leverage model predictive control (Finn & Levine, 2017; Gupta et al., 2022) or learn an inverse dynamics model (Du et al., 2023) to infer actions. Our method is different from these approaches as it uses a unified model for both video prediction and action prediction. Recently, RPT (Radosavovic et al., 2023) proposes a self-supervised sensorimotor pre-training approach to learn a model of the physical world by predicting masked-out tokens of different modalities. Our method is different in that it adapts video prediction tasks (Yan et al., 2021; 2023) for large-scale pre-training and focuses on language-conditioned multi-tasking.

## 3 METHOD

### 3.1 PROBLEM FORMULATION

Video Generative Pre-Training. We leverage language-conditioned video prediction as the video generative pre-training task. Specifically, we pre-train a model $\pi$ to predict the video frame at timestep $t + \Delta t$ given the language description of the video l and a sequence of video frames $o_{t-h:t}$ from timestep t - h to t:

$$
\pi (l, \mathbf {o} _ {t - h: t}) \rightarrow \mathbf {o} _ {t + \Delta t}\tag{1}
$$

We assume access to a dataset containing pairs of a video and a language description of the video:

$$
v = \{l, \mathbf {o} _ {1}, \mathbf {o} _ {2}, \dots , \mathbf {o} _ {T} \}
$$

Multi-Task Visual Robot Manipulation. We formulate multi-task language-conditioned visual robot manipulation as learning a model $\pi$ that maps a language instruction l and a sequence of observation images $o_{t-h:t}$ and states $s_{t-h:t}$ from timestep t - h to the current timestep t to an action $a_{t}$. In addition, we add future image prediction similar to the video prediction in the pre-training phase:

$$
\pi (l, \mathbf {o} _ {t - h: t}, \mathbf {s} _ {t - h: t}) \rightarrow \mathbf {o} _ {t + \Delta t}, \mathbf {a} _ {t}\tag{2}
$$

The language instruction l describes the task that the robot is instructed to accomplish, e.g. “slide left the red block”. The observation sequence $o_{t-h:t}$ contains visual observation images from the environment. The state sequence $s_{t-h:t}$ denotes the robot states, i.e. the end-effector pose and the binary gripper status. We also assume access to a dataset containing N expert trajectories of M different tasks $D = \{\tau_i\}_{i=1}^N$. Each trajectory consists of a language instruction and a sequence of observation images, robot states, and actions:

$$
\boldsymbol {\tau} = \left\{l, \mathbf {o} _ {1}, \mathbf {s} _ {1}, \mathbf {a} _ {1}, \mathbf {o} _ {2}, \mathbf {s} _ {2}, \mathbf {a} _ {2}, \dots , \mathbf {o} _ {T}, \mathbf {s} _ {T}, \mathbf {a} _ {T} \right\}
$$

### 3.2 ARCHITECTURE

GR-1 (Fig. 1) is a simple GPT-style transformer (Radford et al., 2018) which is able to take different modalities as inputs and outputs future images and actions.

#### 3.2.1 INPUTS

\- Language input. The language $l$ is encoded via a text encoder (Fig. 2(a)). Following (Shridhar et al., 2022; 2023), we employ CLIP (Radford et al., 2021) as the language encoder.

\- Visual input. Visual observations o are encoded via a Vision Transformer (ViT) which has been pre-trained with MAE (He et al., 2022) (Fig. 2(c)). The output CLS token $z_{\mathrm{o}}^{CLS}$ is used as a global representation of the image. The output patch tokens $z_{\mathrm{o}}^{p_{1:i}}$ are used as local representations which are further processed with a perceiver resampler (Jaegle et al., 2021) to reduce the token number.

\- Robot state input. The robot state s contains the 6D pose of the robot end-effector $\mathbf{s}_{\mathrm{arm}} \in SE(3)$ and a binary status of the gripper $\mathbf{s}_{\mathrm{gripper}} \in \{0,1\}$. We use linear layers to encode them (Fig. 2(b)).

Before being fed into the causal transformer, the embeddings of all modalities are passed through linear layers to align the dimension. For action prediction, we learn an action prediction token embedding to predict the arm and gripper actions. For brevity, we refer to it as [ACT]. For video prediction, we learn several observation prediction token embeddings to predict future frames. For brevity, we refer to them as [OBS]. During video generative pre-training, the tokens are sequenced as:

![](images/e5071670d8c6d8d79c73caf79e39735f51402f2851232b47507d3c336cb67e5c.webp)  
Figure 2: Encoders and Decoders. (a) Language encoder. (b) Robot state encoder. (c) Image encoder. (d) Image decoder. (e) Action decoder.

$$
\left(l, \mathbf {o} _ {t - h}, [ \mathrm{OBS} ], l, \mathbf {o} _ {t - h + 1}, [ \mathrm{OBS} ],..., l, \mathbf {o} _ {t}, [ \mathrm{OBS} ]\right)
$$

When finetuning on robot data, the tokens are sequenced as:

$$
\left(l, \mathbf {s} _ {t - h}, \mathbf {o} _ {t - h}, [ \mathrm{OBS} ], [ \mathrm{ACT} ], l, \mathbf {s} _ {t - h + 1},..., l, \mathbf {s} _ {t}, \mathbf {o} _ {t}, [ \mathrm{OBS} ], [ \mathrm{ACT} ]\right)
$$

Note that the language token is repeated in each timestep to avoid being overwhelmed by other modalities. To inject temporal information, we add learned relative timestep embeddings to the tokens. All modalities at a timestep share the same timestep embedding.

#### 3.2.2 NETWORK

We follow the causal attention mechanism typically used in generative pre-trained models, except that all the [ACT] and [OBS] tokens are masked (Fig. 1). That is, during pre-training, a token can attend to all the tokens in the previous positions except the [OBS] tokens; during finetuning, a token can attend to all the tokens in the previous positions except the [ACT] and [OBS] tokens. We refer the reader to Radford et al. (2018) for more details about causal transformers.

#### 3.2.3 OUTPUTS

For video prediction, we attach a transformer decoder consisting of self-attention blocks and multilayer perceptrons (MLPs). The decoder operates on the outputs corresponding the [OBS] tokens and mask tokens (Fig. 2(d)). Each mask token is a shared and learnable embedding added with a corresponding positional encoding. The output corresponding to a mask token reconstructs a patch of the predicted future image. Following He et al. (2022), the loss function $L_{\text{video}}$ computes the mean squared error (MSE) between the reconstructed and original images in the pixel space. The outputs from the [ACT] tokens are passed through linear layers to predict the arm and gripper actions (Fig. 2(e)). Since the arm action is continuous, we use Smooth-L1 loss $L_{\text{arm}}$ for training. Gripper actions are optimized using Binary Cross Entropy (BCE) loss $L_{\text{gripper}}$.

### 3.3 TRAINING

We first pre-train GR-1 on video prediction and then finetune it on robot data (Fig. 1). In both pre-training and finetuning phases, we freeze the CLIP text encoder and MAE image encoder.

Pre-Training. The data for the large-scale video generative pre-training are sourced from the recently proposed Ego4D dataset (Grauman et al., 2022) which contains massive-scale human-object interactions. Ego4D contains more than 3,500 hours of data. Each video clip also contains a natural language annotation describing the behavior of the person in the video. We crop a short clip with a duration of 3s from each video. With this strategy, a total of 800,000 video clips, containing 8M frames, are collected. During pre-training, we randomly sample video sequences and train GR-1 to predict $o_{t+\Delta t}$ (see the left part of Fig. 1). The network is optimized with causal video prediction loss $L_{video}$.

Robot Data Finetuning. During finetuning, we randomly sample sequences from the robot dataset and optimize GR-1 end-to-end with causal behavior cloning loss and video prediction loss:

$$
L _ {\mathrm{finetune}} = L _ {\mathrm{arm}} + L _ {\mathrm{gripper}} + L _ {\mathrm{video}}\tag{3}
$$

## 4 EXPERIMENT

We perform experiments on the challenging CALVIN benchmark (Mees et al., 2022c) and a real robot. We aim to answer three questions: 1) Is GR-1 effective on visual robot manipulation? 2) Does GR-1 work on real robots? 3) Can GR-1 handle challenging settings including small dataset, generalization to unseen scenes, generalization to unseen objects, and generalization to unseen languages? We also perform ablation studies to understand how different modules of GR-1 help visual robot manipulation learning. Ablation studies and more results can be found in the appendix.

Table 1: CALVIN Benchmark Results.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Experiment</td><td colspan="6">Tasks completed in a row</td></tr><tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>Avg. Len.</td></tr><tr><td>MCIL</td><td>ABCD→D</td><td>0.373</td><td>0.027</td><td>0.002</td><td>0.000</td><td>0.000</td><td>0.40</td></tr><tr><td>RT-1</td><td>ABCD→D</td><td>0.844</td><td>0.617</td><td>0.438</td><td>0.323</td><td>0.227</td><td>2.45</td></tr><tr><td>HULC</td><td>ABCD→D</td><td>0.889</td><td>0.733</td><td>0.587</td><td>0.475</td><td>0.383</td><td>3.06</td></tr><tr><td>MT-R3M</td><td>ABCD→D</td><td>0.752</td><td>0.527</td><td>0.375</td><td>0.258</td><td>0.163</td><td>2.08</td></tr><tr><td>GR-1 (Ours)</td><td>ABCD→D</td><td>0.949</td><td>0.896</td><td>0.844</td><td>0.789</td><td>0.731</td><td>4.21</td></tr><tr><td>MCIL</td><td>ABC→D</td><td>0.304</td><td>0.013</td><td>0.002</td><td>0.000</td><td>0.000</td><td>0.31</td></tr><tr><td>RT-1</td><td>ABC→D</td><td>0.533</td><td>0.222</td><td>0.094</td><td>0.038</td><td>0.013</td><td>0.90</td></tr><tr><td>HULC</td><td>ABC→D</td><td>0.418</td><td>0.165</td><td>0.057</td><td>0.019</td><td>0.011</td><td>0.67</td></tr><tr><td>MT-R3M</td><td>ABC→D</td><td>0.529</td><td>0.234</td><td>0.105</td><td>0.043</td><td>0.018</td><td>0.93</td></tr><tr><td>GR-1 (Ours)</td><td>ABC→D</td><td>0.854</td><td>0.712</td><td>0.596</td><td>0.497</td><td>0.401</td><td>3.06</td></tr><tr><td>RT-1</td><td>10% data</td><td>0.249</td><td>0.069</td><td>0.015</td><td>0.006</td><td>0.000</td><td>0.34</td></tr><tr><td>HULC</td><td>10% data</td><td>0.668</td><td>0.295</td><td>0.103</td><td>0.032</td><td>0.013</td><td>1.11</td></tr><tr><td>MT-R3M</td><td>10% data</td><td>0.408</td><td>0.146</td><td>0.043</td><td>0.014</td><td>0.002</td><td>0.61</td></tr><tr><td>GR-1 (Ours)</td><td>10% data</td><td>0.778</td><td>0.533</td><td>0.332</td><td>0.218</td><td>0.139</td><td>2.00</td></tr><tr><td>RT-1</td><td>unseen lang</td><td>0.494</td><td>0.222</td><td>0.086</td><td>0.036</td><td>0.017</td><td>0.86</td></tr><tr><td>HULC</td><td>unseen lang</td><td>0.715</td><td>0.470</td><td>0.308</td><td>0.199</td><td>0.130</td><td>1.82</td></tr><tr><td>MT-R3M</td><td>unseen lang</td><td>0.512</td><td>0.249</td><td>0.106</td><td>0.040</td><td>0.017</td><td>0.92</td></tr><tr><td>GR-1 (Ours)</td><td>unseen lang</td><td>0.764</td><td>0.555</td><td>0.381</td><td>0.270</td><td>0.196</td><td>2.17</td></tr></table>

![](images/7b41fe5c4b7e9fb95911f33ce91a929f77dfb8233cb9429fdb5d059649558c5a.webp)  
Figure 3: CALVIN Benchmark Results. We show examples of multi-task learning trained on ABCD→D split.

### 4.1 CALVIN BENCHMARK EXPERIMENT

CALVIN is a challenging benchmark focusing on learning language-conditioned policy for long-horizon robot manipulation (Fig. 3). It contains 34 tasks and features unconstrained language instructions. The environment contains a Franka Emika Panda robot with a parallel-jaw gripper and a desk with a sliding door, a drawer that can be opened or closed, blocks with different colors, an LED and a light bulb that can be turned on or off.

Experiment Setup. For action prediction, similar to Mees et al. (2022c), we train GR-1 to predict delta XYZ positions and delta Euler angles for arm actions and binary gripper actions. The training dataset contains over 20k expert trajectories paired with language instruction labels. Note that the CALVIN dataset contains 24 hours of teleoperated undirected play data. To simulate a real-world scenario, only 1% of the data contains crowd-sourced language instruction labels, on which we train our method. We perform experiments on two splits of data: ABCD→D and ABC→D. A, B, C, and D stand for four different environments (Fig. 4). The four environments are different in desk colors and object configurations. In ABCD→D, we train models with data from all four environments and evaluate in environment D. In ABC→D, models are trained with data from environments A, B, and C and evaluated in environment D which is unseen during training.

Baseline Methods. We compare with four baseline methods: MCIL (Lynch & Sermanet, 2020), RT-1 (Brohan et al., 2022), HULC (Mees et al., 2022b), and a multi-task version of R3M (Nair et al., 2022). RT-1 (Brohan et al., 2022) is a state-of-the-art method that uses convolution layers and transformers to generate actions in an end-to-end manner. It uses FiLM layers to condition the convolution layers with the pre-trained embedding of the language instruction. MCIL and HULC take a hierarchical approach which first generates latent plans and conditions the plans on the policy to predict actions. These two methods take as inputs language instructions and observation images taken from the static and gripper cameras. To showcase the effectiveness of video generative pre-training, we compare with another pre-training method R3M (Nair et al., 2022) which is also pre-trained on Ego4D dataset. We use R3M to encode the observation images and leverages a GPT-style transformer to output actions. The number of trainable parameters is the same as that in GR-1. We freeze the R3M image encoder during training as in Nair et al. (2022). We denote this multi-tasking method as MT-R3M. MCIL and HULC are trained on the full CALVIN dataset containing data with and without language annotations. RT-1, MT-R3M, and our method are trained on the data with language annotations which accounts for 1% of the full dataset. We refer the reader to Mees et al. (2022c) for more details on the dataset and language annotations.

Multi-Task Learning. We first perform experiments on the ABCD→D split. Quantitative results are shown in Tab. 1. Qualitative results are shown in Fig. 3 and 8. GR-1 outperforms all the baseline methods on sequentially completing 1, 2, 3, 4, and 5 tasks in a row. The average length in the last column, computed by averaging the number of completed tasks in a row of 5 in all the evaluated sequences, shows the long-horizon capability in a comprehensive way. GR-1 outperforms all the comparing baseline methods and improves the best baseline method from 3.06 to 4.21. This demonstrates 1) the superiority of our method on long-horizon multi-tasking and 2) the effectiveness of video generative pre-training.

Zero-Shot Unseen Scene Generalization. We also perform experiments on the ABC→D split to evaluate the capability of zero-shot unseen scene generalization. Results are shown in Tab. 1. GR-1 substantially improves the performance in terms of success rate and average length. Specifically, GR-1 achieves a success rate of 85.4%, while that of the best baseline method is 53.3%. This demonstrates that GR-1 possesses strong zero-shot unseen scene generalization capability.

![](images/e32e69c0b0f97645f284f7099c5a5d88ccaef18dbc04b21409d4b54332aed81e.webp)  
Env A

![](images/f7592e76555240202e43e16a3710e60c87b6cc854074d0c1c9447ece8d8eb60f.webp)

![](images/c02b3434cff1150163fecd3f9c84f2e538d6be3ec7df16a9aab26c6e7f60d786.webp)

Env B  
![](images/3f67404a26c6cd9a89431b8e722770daaf1ef3b264c0221d87d7d63ab371eab6.webp)  
Env C  
Env D  
Figure 4: The positions of the sliding door, LED, bulb, light switch, and button are different across the four environments.

We hypothesize that the zero-shot capability of our method is owing to pre-training on large-scale egocentric video clips with rich human-object interactions. This provides consistent and robust visual-textual alignment across different environments for generalization.

Data Efficiency. Robot data is expensive and sparse compared to vision-language data. To study the data efficiency, we train on 10% data of the full training dataset from ABCD→D split. Specifically, we sample 66 trajectories for each of the 34 tasks, i.e. 2244 trajectories, from the total 22,966 training trajectories. Results are shown in Tab. 1. The performance of all methods degrades compared to training on the full dataset. The best baseline method, i.e. HULC, achieves a success rate of 66.8% and an average length of 1.11. GR-1 significantly outperforms all the comparing baseline methods, achieving a success rate of 77.8% and an average length of 2.00. This highlights that GR-1 is efficient when it comes to data. And this is very important as it allows GR-1 to quickly learn skills without collecting a large amount of data.

Zero-Shot Unseen Language Generalization. To investigate whether GR-1 can generalize to unseen language instructions, we use GPT-4 (OpenAI, 2023) to generate 50 synonymous instructions for each of the 34 tasks and randomly sampled from them during evaluation. See Tab. 6 for some examples. For GR-1 and all the comparing baseline methods, we use the model trained on ABCD→D split for evaluation and test on the same sampled set of unseen language instructions. The results are shown in Tab. 1. The performance of all the methods drops when evaluated on unseen language instructions. GR-1 outperforms all the comparing baseline methods. We hypothesize that this generalization capability attributes to 1) being exposed to diverse languages in the large video dataset during pre-training and 2) freezing the strong CLIP text encoder during the whole training process to retain its powerful text encoding capability.

![](images/852ccc617c8adac72a3898818e16dd5eab4db553adc35741eaa635b804692924.webp)  
Figure 5: Real Robot Experiments. We perform real robot experiments of object transportation and articulated object manipulation.

Table 2: Real Robot Experiment Results.

<table><tr><td rowspan="2">Method</td><td colspan="3">Object Transportation</td><td rowspan="2">Articulated Object Manipulation</td></tr><tr><td>Seen Objects</td><td>Unseen Instances</td><td>Unseen Categories</td></tr><tr><td>RT-1</td><td>0.27</td><td>0.13</td><td>0.00</td><td>0.35</td></tr><tr><td>MT-R3M</td><td>0.15</td><td>0.13</td><td>0.10</td><td>0.30</td></tr><tr><td>GR-1 (Ours)</td><td>0.79</td><td>0.73</td><td>0.30</td><td>0.75</td></tr></table>

### 4.2 REAL ROBOT EXPERIMENT

To evaluate how GR-1 works in the real world, we perform real robot experiments of object transportation and articulated object manipulation (Fig. 5). More details and results can be found in the appendix.

#### 4.2.1 OBJECT TRANSPORTATION

Experiment Setup. In this experiment, the basic scene for training contains a plate and three objects: an eggplant, a broccoli, and a bell pepper (leftmost figure in Fig. 5). We collected 1775 demonstrations of transporting one of the three objects from the plate to the desk or vice versa, with the HTC Vive VR system. We evaluate in three settings. In the first setting, denoted as Seen Objects, the robot is instructed to transport the three objects appeared in the training data. Besides evaluating in a scene that only contains these three objects as in the training data, we also evaluate in two more unseen scenes with disturbance. In the first disturbed scene, we add a tomato, a corn, and a yellow peach as distractors; in the second one, we further change the background by adding a wooden board and a bowl. These two scenes help us evaluate the robustness of GR-1 against disturbance. In the second setting, denoted as Unseen Instances, we evaluate the capability of generalization to unseen object instances. The robot is instructed to transport a novel set of eggplant, broccoli and bell pepper which are unseen in the robot training data. In the last setting, denoted as Unseen Categories, we evaluate the capability of generalization to unseen categories. That is, the categories of the transported objects are unseen in the robot data. The robot is instructed to transport a tomato and a yellow peach. Example instructions can be found in Fig. 5 and Fig. 9.

Results. Quantitative results are shown in Tab. 2. Qualitative results are shown in Fig. 9. GR-1 outperforms the comparing baseline methods in all the three settings. In all settings, RT-1 and MT-R3M typically fail with picking the wrong object and incorrect placing. Another failure mode of RT-1 is collision with the plate or the desk. GR-1 achieves a high success rate in the setting of seen objects. And its performance only drops modestly in the setting of unseen instances. This showcases that GR-1 possesses powerful generalization to unseen instances. In the most challenging setting of unseen categories, a typical failure mode of GR-1 is that it sometimes mixes up the bell pepper with the peach which has a similar color.

#### 4.2.2 ARTICULATED OBJECT MANIPULATION

In this experiment, we aim to evaluate on contact-rich articulated object manipulation. We evaluate GR-1 on manipulation of a drawer (rightmost figure in Fig. 5). We collected 2856 trajectories of opening and closing the drawer for training. Quantitative results are shown in Tab. 2 and qualitative results are shown in Fig. 9. GR-1 outperforms the two baseline methods by a large margin. Typical failure modes of GR-1 include 1) failing to completely close the drawer in the closing task and 2) failing to engage with the drawer handle when pulling it out in the opening task.

"grasp the blue block and rotate it right"  
![](images/f3db9e4e03409aa19b6f660009e7c784d722dc274c99128bf0ca634908b79437.webp)  
Figure 6: Video Prediction Results. The images in green boxes are ground-truth images; the images in blue boxes are predicted images.

### 4.3 QUALITATIVE ANALYSIS ON VIDEO PREDICTION

We investigate the video prediction performance of GR-1 finetuned on CALVIN and real robot data. Qualitative results are shown in Fig. 6. And more results can be found in the appendix. GR-1 is able to reconstruct the future frame correctly on both CALVIN data and real robot data, although some details (e.g. occluded objects) are missing. The video prediction signal can serve as a strong guide for action predictions.

## 5 CONCLUSION

In this paper, we propose to leverage large-scale video generative pre-training for enhancing visual robot manipulation learning. We present GR-1, a strightforward GPT-style transformer that takes as input a language instruction, a sequence of observation images and robot states, and outputs actions and future images in an end-to-end manner. GR-1 is first pre-trained on language-conditioned video prediction with a large-scale video dataset. Owing to a flexible design, it can then be seamlessly finetuned on robot data to predict actions and future frames. Extensive experiments were performed on both CALVIN benchmark and a real robot to verify the performance of GR-1. Results show that GR-1 improves state-of-the-art methods in the settings of multi-task learning, zero-shot unseen scene generalization, small dataset and zero-shot unseen language generalization on CALVIN benchmark. In addition, GR-1 outperforms a state-of-the-art method in real robot experiments. By incorporating large-scale video data, we showcase that GR-1 is able to perform robustly in scenes which are disturbed heavily from those in the training data. More importantly, GR-1 is able to generalize to unseen object instances and categories in a zero-shot manner. In the future, we hope to combine video data both with and without languages in training to further enhance the robustness and generalization capability of GR-1. Also, we want to explore the difference of pre-training on videos of any kind v.s. only videos that are more relevant to manipulation. In addition, we plan to scale up the robot data by increasing both the number of robot trajectories in diverse environments and the number of manipulation skills.

Acknowledgement We would like to express our gratitude to the authors of Ego4D and CALVIN benchmark. Furthermore, we would like to extend our gratefulness to our colleagues at ByteDance Research for their support throughout this project.

## REFERENCES

Michael Ahn, Anthony Brohan, Noah Brown, Yevgen Chebotar, Omar Cortes, Byron David, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, et al. Do As I Can, Not As I Say: Grounding language in robotic affordances. arXiv preprint arXiv:2204.01691, 2022.

Bowen Baker, Ilge Akkaya, Peter Zhokov, Joost Huizinga, Jie Tang, Adrien Ecoffet, Brandon Houghton, Raul Sampedro, and Jeff Clune. Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos. Advances in Neural Information Processing Systems, 35:24639–24654, 2022.

Chethan Bhateja, Derek Guo, Dibya Ghosh, Anikait Singh, Manan Tomar, Quan Vuong, Yevgen Chebotar, Sergey Levine, and Aviral Kumar. Robotic Offline RL from Internet Videos via Value-Function Pre-Training. arXiv preprint arXiv:2309.13041, 2023.

Konstantinos Bousmalis, Giulia Vezzani, Dushyant Rao, Coline Devin, Alex X Lee, Maria Bauza, Todor Davchev, Yuxiang Zhou, Agrim Gupta, Akhil Raju, et al. RoboCat: A self-improving foundation agent for robotic manipulation. arXiv preprint arXiv:2306.11706, 2023.

Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Joseph Dabis, Chelsea Finn, Keerthana Gopalakrishnan, Karol Hausman, Alex Herzog, Jasmine Hsu, et al. RT-1: Robotics transformer for real-world control at scale. arXiv preprint arXiv:2212.06817, 2022.

Anthony Brohan, Noah Brown, Justice Carbajal, Yevgen Chebotar, Xi Chen, Krzysztof Choromanski, Tianli Ding, Danny Driess, Avinava Dubey, Chelsea Finn, et al. RT-2: Vision-language-action models transfer web knowledge to robotic control. arXiv preprint arXiv:2307.15818, 2023.

Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. Advances in Neural Information Processing Systems, pp. 1877–1901, 2020.

Lili Chen, Kevin Lu, Aravind Rajeswaran, Kimin Lee, Aditya Grover, Misha Laskin, Pieter Abbeel, Aravind Srinivas, and Igor Mordatch. Decision Transformer: Reinforcement learning via sequence modeling. Advances in Neural Information Processing Systems, 2021.

Mark Chen, Alec Radford, Rewon Child, Jeffrey Wu, Heewoo Jun, David Luan, and Ilya Sutskever. Generative pretraining from pixels. In International Conference on Machine Learning, pp. 1691–1703. PMLR, 2020.

Cheng Chi, Siyuan Feng, Yilun Du, Zhenjia Xu, Eric Cousineau, Benjamin Burchfiel, and Shuran Song. Diffusion Policy: Visuomotor policy learning via action diffusion. arXiv preprint arXiv:2303.04137, 2023.

Danny Driess, Fei Xia, Mehdi SM Sajjadi, Corey Lynch, Aakanksha Chowdhery, Brian Ichter, Ayzaan Wahid, Jonathan Tompson, Quan Vuong, Tianhe Yu, et al. PaLM-E: An embodied multimodal language model. arXiv preprint arXiv:2303.03378, 2023.

Yilun Du, Mengjiao Yang, Bo Dai, Hanjun Dai, Ofir Nachum, Josh Tenenbaum, Dale Schuurmans, and Pieter Abbeel. Learning universal policies via text-guided video generation. arXiv preprint arXiv:2302.00111, 2023.

Alejandro Escontrela, Ademi Adeniji, Wilson Yan, Ajay Jain, Xue Bin Peng, Ken Goldberg, Youngwoon Lee, Danijar Hafner, and Pieter Abbeel. Video prediction models as rewards for reinforcement learning. arXiv preprint arXiv:2305.14343, 2023.

Chelsea Finn and Sergey Levine. Deep visual foresight for planning robot motion. In 2017 IEEE International Conference on Robotics and Automation (ICRA), pp. 2786–2793. IEEE, 2017.

Kristen Grauman, Andrew Westbury, Eugene Byrne, Zachary Chavis, Antonino Furnari, Rohit Girdhar, Jackson Hamburger, Hao Jiang, Miao Liu, Xingyu Liu, et al. Ego4D: Around the world in 3,000 hours of egocentric video. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 18995–19012, 2022.

Pierre-Louis Guhur, Shizhe Chen, Ricardo Garcia Pinel, Makarand Tapaswi, Ivan Laptev, and Cordelia Schmid. Instruction-driven history-aware policies for robotic manipulations. In Conference on Robot Learning, pp. 175–187. PMLR, 2023.

Agrim Gupta, Stephen Tian, Yunzhi Zhang, Jiajun Wu, Roberto Martín-Martín, and Li Fei-Fei. MaskViT: Masked visual pre-training for video prediction. arXiv preprint arXiv:2206.11894, 2022.

Huy Ha, Pete Florence, and Shuran Song. Scaling up and distilling down: Language-guided robot skill acquisition. arXiv preprint arXiv:2307.14535, 2023.

Danijar Hafner, Timothy Lillicrap, Mohammad Norouzi, and Jimmy Ba. Mastering atari with discrete world models. arXiv preprint arXiv:2010.02193, 2020.

Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, and Ross Girshick. Masked autoencoders are scalable vision learners. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pp. 16000–16009, 2022.

Wenlong Huang, Fei Xia, Ted Xiao, Harris Chan, Jacky Liang, Pete Florence, Andy Zeng, Jonathan Tompson, Igor Mordatch, Yevgen Chebotar, et al. Inner Monologue: Embodied reasoning through planning with language models. arXiv preprint arXiv:2207.05608, 2022.

Andrew Jaegle, Felix Gimeno, Andy Brock, Oriol Vinyals, Andrew Zisserman, and Joao Carreira. Perceiver: General perception with iterative attention. In International Conference on Machine Learning, pp. 4651–4664. PMLR, 2021.

Eric Jang, Alex Irpan, Mohi Khansari, Daniel Kappler, Frederik Ebert, Corey Lynch, Sergey Levine, and Chelsea Finn. BC-Z: Zero-shot task generalization with robotic imitation learning. In Conference on Robot Learning, 2022.

Yunfan Jiang, Agrim Gupta, Zichen Zhang, Guanzhi Wang, Yongqiang Dou, Yanjun Chen, Li Fei-Fei, Anima Anandkumar, Yuke Zhu, and Linxi Fan. VIMA: General robot manipulation with multimodal prompts. arXiv preprint arXiv:2210.03094, 2022.

Ya Jing, Xuelin Zhu, Xingbin Liu, Qie Sima, Taozheng Yang, Yunhai Feng, and Tao Kong. Exploring visual pre-training for robot manipulation: Datasets, models and methods. In IEEE/RSJ International Conference on Intelligent Robots and Systems, 2023.

Siddharth Karamcheti, Suraj Nair, Annie S Chen, Thomas Kollar, Chelsea Finn, Dorsa Sadigh, and Percy Liang. Language-driven representation learning for robotics. arXiv preprint arXiv:2302.12766, 2023.

Aviral Kumar, Anikait Singh, Frederik Ebert, Yanlai Yang, Chelsea Finn, and Sergey Levine. Pretraining for robots: Offline RL enables learning new tasks from a handful of trials. arXiv preprint arXiv:2210.05178, 2022.

Michael Laskin, Aravind Srinivas, and Pieter Abbeel. CURL: Contrastive unsupervised representations for reinforcement learning. In International Conference on Machine Learning, pp. 5639–5650. PMLR, 2020.

Xingyu Lin, John So, Sashwat Mahalingam, Fangchen Liu, and Pieter Abbeel. Spawnnet: Learning generalizable visuomotor skills from pre-trained networks. arXiv preprint arXiv:2307.03567, 2023.

Fangchen Liu, Hao Liu, Aditya Grover, and Pieter Abbeel. Masked autoencoding for scalable and generalizable decision making. arXiv preprint arXiv:2211.12740, 2022.

Ilya Loshchilov and Frank Hutter. Sgdr: Stochastic gradient descent with warm restarts. arXiv preprint arXiv:1608.03983, 2016.

Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. arXiv preprint arXiv:1711.05101, 2017.

Corey Lynch and Pierre Sermanet. Language conditioned imitation learning over unstructured data. arXiv preprint arXiv:2005.07648, 2020.

Corey Lynch, Ayzaan Wahid, Jonathan Tompson, Tianli Ding, James Betker, Robert Baruch, Travis Armstrong, and Pete Florence. Interactive Language: Talking to robots in real time. arXiv preprint arXiv:2210.06407, 2022.

Yecheng Jason Ma, Shagun Sodhani, Dinesh Jayaraman, Osbert Bastani, Vikash Kumar, and Amy Zhang. Vip: Towards universal visual reward and representation via value-implicit pre-training. arXiv preprint arXiv:2210.00030, 2022.

Oier Mees, Jessica Borja-Diaz, and Wolfram Burgard. Grounding language with visual affordances over unstructured data. arXiv preprint arXiv:2210.01911, 2022a.

Oier Mees, Lukas Hermann, and Wolfram Burgard. What matters in language conditioned robotic imitation learning over unstructured data. IEEE Robotics and Automation Letters, 7(4):11205–11212, 2022b.

Oier Mees, Lukas Hermann, Erick Rosete-Beas, and Wolfram Burgard. CALVIN: A benchmark for language-conditioned policy learning for long-horizon robot manipulation tasks. IEEE Robotics and Automation Letters (RA-L), 7(3):7327–7334, 2022c.

Russell Mendonca, Shikhar Bahl, and Deepak Pathak. Structured world models from human videos. arXiv preprint arXiv:2308.10901, 2023.

Suraj Nair, Aravind Rajeswaran, Vikash Kumar, Chelsea Finn, and Abhinav Gupta. R3M: A universal visual representation for robot manipulation. In 6th Annual Conference on Robot Learning, 2022.

R OpenAI. GPT-4 technical report. arXiv, pp. 2303–08774, 2023.

Simone Parisi, Aravind Rajeswaran, Senthil Purushwalkam, and Abhinav Gupta. The unsurprising effectiveness of pre-trained vision models for control. In International Conference on Machine Learning, pp. 17359–17371. PMLR, 2022.

Alec Radford, Karthik Narasimhan, Tim Salimans, Ilya Sutskever, et al. Improving language understanding by generative pre-training. 2018.

Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In International Conference on Machine Learning, pp. 8748–8763, 2021.

Ilija Radosavovic, Tete Xiao, Stephen James, Pieter Abbeel, Jitendra Malik, and Trevor Darrell. Real-world robot learning with masked visual pre-training. In Conference on Robot Learning, 2022.

Ilija Radosavovic, Baifeng Shi, Letian Fu, Ken Goldberg, Trevor Darrell, and Jitendra Malik. Robot learning with sensorimotor pre-training. arXiv preprint arXiv:2306.10007, 2023.

Scott Reed, Konrad Zolna, Emilio Parisotto, Sergio Gomez Colmenarejo, Alexander Novikov, Gabriel Barth-Maron, Mai Gimenez, Yury Sulsky, Jackie Kay, Jost Tobias Springenberg, et al. A generalist agent. arXiv preprint arXiv:2205.06175, 2022.

Max Schwarzer, Nitarshan Rajkumar, Michael Noukhovitch, Ankesh Anand, Laurent Charlin, R Devon Hjelm, Philip Bachman, and Aaron C Courville. Pretraining representations for data-efficient reinforcement learning. Advances in Neural Information Processing Systems, pp. 12686–12699, 2021.

Younggyo Seo, Danijar Hafner, Hao Liu, Fangchen Liu, Stephen James, Kimin Lee, and Pieter Abbeel. Masked world models for visual control. In Conference on Robot Learning, pp. 1332–1344. PMLR, 2023.

Pierre Sermanet, Corey Lynch, Yevgen Chebotar, Jasmine Hsu, Eric Jang, Stefan Schaal, Sergey Levine, and Google Brain. Time-contrastive networks: Self-supervised learning from video. In 2018 IEEE International Conference on Robotics and Automation (ICRA), pp. 1134–1141. IEEE, 2018.

Nur Muhammad Shafiullah, Zichen Cui, Ariuntuya Arty Altanzaya, and Lerrel Pinto. Behavior Transformers: Cloning k modes with one stone. Advances in Neural Information Processing Systems, pp. 22955–22968, 2022.

Dhruv Shah, Błazej Osiński, Sergey Levine, et al. LM-Nav: Robotic navigation with large pre-trained models of language, vision, and action. In Conference on Robot Learning, pp. 492–504. PMLR, 2023.

Mohit Shridhar, Lucas Manuelli, and Dieter Fox. CLIPort: What and where pathways for robotic manipulation. In Conference on Robot Learning, pp. 894–906, 2022.

Mohit Shridhar, Lucas Manuelli, and Dieter Fox. Perceiver-Actor: A multi-task transformer for robotic manipulation. In Conference on Robot Learning, pp. 785–799, 2023.

Yanchao Sun, Shuang Ma, Ratnesh Madaan, Rogerio Bonatti, Furong Huang, and Ashish Kapoor. SMART: Self-supervised multi-task pretraining with control transformers. arXiv preprint arXiv:2301.09816, 2023.

Garrett Thomas, Ching-An Cheng, Ricky Loynd, Vibhav Vineet, Mihai Jalobeanu, and Andrey Kolobov. PLEX: Making the most of the available data for robotic manipulation pretraining. arXiv preprint arXiv:2303.08789, 2023.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and efficient foundation language models. arXiv preprint arXiv:2302.13971, 2023.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in Neural Information Processing Systems, 2017.

Tete Xiao, Ilija Radosavovic, Trevor Darrell, and Jitendra Malik. Masked visual pre-training for motor control. arXiv preprint arXiv:2203.06173, 2022.

Wilson Yan, Yunzhi Zhang, Pieter Abbeel, and Aravind Srinivas. VideoGPT: Video generation using vq-vae and transformers. arXiv preprint arXiv:2104.10157, 2021.

Wilson Yan, Danijar Hafner, Stephen James, and Pieter Abbeel. Temporally consistent transformers for video generation, 2023.

Lin Yen-Chen, Andy Zeng, Shuran Song, Phillip Isola, and Tsung-Yi Lin. Learning to see before learning to act: Visual pre-training for manipulation. In IEEE International Conference on Robotics and Automation (ICRA), pp. 7286–7293. IEEE, 2020.

## A APPENDIX

### A.1 NETWORK AND TRAINING DETAILS

The causal transformer of GR-1 contains 12 layers and 12 heads with a hidden size of 384. In total, GR-1 contains 195M parameters, in which 46M of them are trainable. The output layer for action prediction is a three-layer MLP in which the last layer contains two heads for predicting arm actions and gripper actions, respectively. The output layer for video prediction is a transformer consisting of self-attention blocks and linear layers. Following He et al. (2022), the prediction target is normalized patch-wise. Random shift augmentation is applied to the images. In pre-training, we sample equally-spaced frames from video clips in Ego4D dataset to train GR-1. The duration between consecutive frames is 1/3 seconds to ensure that they have sufficient visual difference. At each timestep, GR-1 is trained to predict the image at the next timestep in the sampled frame sequence, i.e. $\Delta t = 1$ in Eq. 1. Robot data is denser compared to the sampled video frame sequences in pre-training. Therefore, when finetuning on robot data, we set $\Delta t = 3$. And we train the network to predict captured images from the static camera and the gripper camera. The input sequence length is set as 10. We compare on different future steps in Sec. A.4. We apply dropout and use AdamW (Loshchilov & Hutter, 2017) with cosine learning rate decay (Loshchilov & Hutter, 2016) to optimize the network. Hyperparameters for pre-training and finetuning on CALVIN data are shown in Tab 3.

Table 3: Training Hyperparameters

<table><tr><td>Hyperparameters</td><td>Pre-training</td><td>Finetuning</td></tr><tr><td>batch size</td><td>1024</td><td>512</td></tr><tr><td>learning rate</td><td>3.6e-4</td><td>1e-3</td></tr><tr><td>dropout</td><td>0.1</td><td>0.1</td></tr><tr><td>optimizer</td><td>AdamW</td><td>AdamW</td></tr><tr><td>learning rate schedule</td><td>cosine decay</td><td>cosine decay</td></tr><tr><td>warmup epochs</td><td>5</td><td>1</td></tr><tr><td>training epochs</td><td>50</td><td>20</td></tr></table>

### A.2 CALVIN BENCHMARK EXPERIMENTS

We follow the evaluation protocol in CALVIN (Mees et al., 2022c) and evaluate 1000 unique sequence instruction chains. For each sequence, the robot aims to continuously solve up to 5 tasks by understanding a series of 5 language instructions in a row. If a task is not completed within 360 timesteps, it is considered a failure. The robot receives the next task only if the current one is successfully completed. After each sequence, the robot is set to a neutral position. Fig. 8 shows more rollouts of GR-1 in different settings.

### A.3 REAL ROBOT EXPERIMENTS

In real robot experiments, we use a 7-Dof Kinova Gen2 robot mounted with a RealSense camera on its end-effector. A Kinect Azure camera is used to provide the static view of the scene. In the articulated object manipulation experiment, there are 2 tasks, i.e. opening and closing the drawer. In the object transportation experiment, we evaluate in three settings. In total, there are 10 tasks. They are “put the OBJECT onto the desk” and “put the OBJECT onto the plate”. OBJECT={eggplant, bell pepper, broccoli, tomato, yellow peach}. For all the three scenes in the setting of Seen Objects (Fig. 5), the robot is instructed to transport the three seen objects in the training data, i.e. an eggplant, a broccoli, and a bell pepper. The settings of Unseen Instances and Unseen Categories share an identical scene which includes a tomato, a yellow peach, and a novel set of eggplant, broccoli, and bell pepper. The robot is instructed to transport the unseen eggplant, broccoli, and bell pepper in the setting of Unseen Instances and the tomato and yellow peach in the setting of Unseen Categories, respectively. In both experiments, we use the same training setting as in the CALVIN experiments except that the batch size and training epochs are changed to 64 and 30, respectively. See Fig. 9 for real robot rollouts.

![](images/16c7d71b1e9e06b2113ecd74056033524d8bced940c77557f719a41f3ba5c365.webp)

(b)  
![](images/58473f339153896b64e0ccd3ac3b1d280b75265abd1a28289d53afce8c0fa8a4.webp)  
Figure 7: Ablation Studies. (a) We show the average length (averaged number of completed tasks in a row of 5) on CALVIN benchmark. (b) We show the success rates of picking and transporting in real robot experiments.

Table 4: Ablation Studies.

<table><tr><td rowspan="2">Pre-Training</td><td rowspan="2">Video Prediction</td><td rowspan="2">Data</td><td colspan="6">Tasks completed in a row</td></tr><tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>Avg. Len.</td></tr><tr><td>X</td><td>X</td><td>ABCD→D</td><td>0.889</td><td>0.775</td><td>0.661</td><td>0.549</td><td>0.459</td><td>3.33</td></tr><tr><td>X</td><td>√</td><td>ABCD→D</td><td>0.918</td><td>0.833</td><td>0.761</td><td>0.685</td><td>0.619</td><td>3.82</td></tr><tr><td>√</td><td>√</td><td>ABCD→D</td><td>0.949</td><td>0.896</td><td>0.844</td><td>0.789</td><td>0.731</td><td>4.21</td></tr><tr><td>X</td><td>X</td><td>ABC→D</td><td>0.823</td><td>0.609</td><td>0.425</td><td>0.318</td><td>0.225</td><td>2.40</td></tr><tr><td>X</td><td>√</td><td>ABC→D</td><td>0.815</td><td>0.651</td><td>0.498</td><td>0.392</td><td>0.297</td><td>2.65</td></tr><tr><td>√</td><td>√</td><td>ABC→D</td><td>0.854</td><td>0.712</td><td>0.596</td><td>0.497</td><td>0.401</td><td>3.06</td></tr><tr><td>X</td><td>X</td><td>10% data</td><td>0.526</td><td>0.288</td><td>0.138</td><td>0.061</td><td>0.022</td><td>1.04</td></tr><tr><td>X</td><td>√</td><td>10% data</td><td>0.698</td><td>0.415</td><td>0.223</td><td>0.133</td><td>0.052</td><td>1.52</td></tr><tr><td>√</td><td>√</td><td>10% data</td><td>0.778</td><td>0.533</td><td>0.332</td><td>0.218</td><td>0.139</td><td>2.00</td></tr></table>

### A.4 ABLATION STUDIES

Video Prediction & Pre-training. In this section, we perform ablation studies to study how video generative pre-training helps GR-1 on learning visual robot manipulation. We investigate two variants of GR-1. The first variant, denoted as GR-1 w/o Video Prediction & Pre-training, is trained from scratch and does not predict videos. That is, [OBS] tokens are removed from the input token sequence. The second variant, denoted as GR-1 w/o Video Pre-training, is trained from scratch and retains video prediction. On CALVIN benchmark, we perform experiments on ABCD→D split, ABC→D split, and 10% training data (Fig. 7(a) and Tab. 4). We also perform real-robot experiments in a pick-and-place setting which uses the training scene in Fig. 5. The robot is trained to perform picking an object on the desk/plate and placing it onto the plate/desk. Results are shown in Fig. 7(b). GR-1 outperforms both variants in all experiments. We hypothesize that this is because the large-scale video pre-training helps GR-1 learn an accurate video prediction model which helps the robot understand what shall happen in future steps given the language instruction and previous observations. And this information acts as a strong signpost for the robot to generate pertinent actions for rolling out trajectories. Without pre-training, the video prediction of GR-1 w/o Video Pre-training may not be as robust. On CALVIN benchmark, it outperforms GR-1 w/o Video Prediction & Pre-training but achieves a lower success rate in real robot experiments.

Different Future Predictions. We compare the effectiveness of predicting images at different future steps (i.e. 1, 3, and 5) on CALVIN benchmark. Results are shown in Tab. 5. Pre-training is not used in this ablation. It is observed that increasing the step from 1 to 3 improves success rates. This may be because consecutive frames are very similar and predicting frames that are farther away from the current step helps the robot to understand more about the future. But the improvement saturates soon. We hypothesize that this is because the model is trained to predict local actions and predicting frames that are too far into the future may not be able to provide good guidance for immediate local action prediction.

Table 5: Ablation Studies on Video Prediction.

<table><tr><td rowspan="2">Future Step</td><td colspan="6">Tasks completed in a row</td></tr><tr><td>1</td><td>2</td><td>3</td><td>4</td><td>5</td><td>Avg. Len.</td></tr><tr><td>1</td><td>0.895</td><td>0.802</td><td>0.710</td><td>0.643</td><td>0.562</td><td>3.61</td></tr><tr><td>3</td><td>0.918</td><td>0.833</td><td>0.761</td><td>0.685</td><td>0.619</td><td>3.82</td></tr><tr><td>5</td><td>0.909</td><td>0.806</td><td>0.719</td><td>0.649</td><td>0.583</td><td>3.67</td></tr></table>

### A.5 TASK SUCCESS RATES

To probe into how video generative pre-training helps visual robot manipulation learning, we compare task success rates of GR-1 with GR-1 w/o Video Prediction & Pre-traing. Results are shown in Tab. 7. Tasks with large improvements mostly involve block manipulation. They are difficult because the robot needs to first grasp the correct block and then manipulate it according to the language instruction. With video generative pre-training, the performance of these tasks improves.

We also compare the task success rates with training on 10% data from ABCD→D split to investigate the effect of different data sizes. Similar to the pattern found in the above, when increasing the data size, tasks involving block manipulation show large improvement. Also, the success rate of turning on/off lightbulb also increases substantially.

### A.6 MORE RESULTS

Table 6: Examples of Unseen Language Instructions Generated by GPT-4 (OpenAI, 2023) for the Zero-Shot Unseen Language Generalization Experiment in CALVIN.

<table><tr><td>Original</td><td>Generated</td></tr><tr><td>“use the switch to turn off the light bulb”</td><td>“use the switch to stop the light source”</td></tr><tr><td>“slide the block that it falls into the drawer”</td><td>“Move the block ensuring it goes into the drawer”</td></tr><tr><td>“pull the handle to open the drawer”</td><td>“Acquire a grip on the handle to slide the drawer out”</td></tr><tr><td>“lift the pink block from the sliding cabinet”</td><td>“Hoist up the pink block kept in the sliding cabinet”</td></tr><tr><td>“store the grasped block in the sliding cabinet”</td><td>“Hide the item gripped in sliding stash”</td></tr><tr><td>“take the red block and rotate it to the right”</td><td>“Twist the red object to the right”</td></tr><tr><td>“press the button to turn on the led light”</td><td>“press the switch to turn on the glowing LED”</td></tr><tr><td>“grasp and lift the blue block”</td><td>“grasp firmly and raise the blue block”</td></tr></table>

Table 7: Task Success Rates.

<table><tr><td>Task</td><td>GR-1</td><td>GR-1 w/o Video Prediction &amp; Pre-training</td><td>GR-1 trained on 10% data from ABCD→D split</td></tr><tr><td>rotate blue block right</td><td>94.9</td><td>71.2</td><td>51.6</td></tr><tr><td>move slider right</td><td>99.3</td><td>99.6</td><td>86.9</td></tr><tr><td>lift red block slider</td><td>98.5</td><td>91.7</td><td>50.6</td></tr><tr><td>turn off led</td><td>100</td><td>100</td><td>95.6</td></tr><tr><td>push into drawer</td><td>82.9</td><td>79.8</td><td>74.7</td></tr><tr><td>lift blue block drawer</td><td>100</td><td>93.8</td><td>80.0</td></tr><tr><td>lift pink block slider</td><td>97.8</td><td>93.8</td><td>56.4</td></tr><tr><td>place in slider</td><td>91.3</td><td>89.1</td><td>34.8</td></tr><tr><td>open drawer</td><td>99.4</td><td>100</td><td>94.2</td></tr><tr><td>rotate red block right</td><td>98.6</td><td>81.9</td><td>45.3</td></tr><tr><td>lift red block table</td><td>97.7</td><td>76.7</td><td>36.5</td></tr><tr><td>lift pink block table</td><td>94.1</td><td>72.0</td><td>73.8</td></tr><tr><td>move slider left</td><td>99.2</td><td>99.5</td><td>90.7</td></tr><tr><td>turn on lightbulb</td><td>99.4</td><td>98.6</td><td>79.8</td></tr><tr><td>rotate blue block left</td><td>97.1</td><td>71.2</td><td>66.7</td></tr><tr><td>push blue block left</td><td>84.1</td><td>72.7</td><td>56.1</td></tr><tr><td>close drawer</td><td>99.5</td><td>98.8</td><td>91.3</td></tr><tr><td>turn off lightbulb</td><td>99.3</td><td>100</td><td>79.6</td></tr><tr><td>turn on led</td><td>100</td><td>98.7</td><td>95.6</td></tr><tr><td>stack block</td><td>80.1</td><td>45.7</td><td>43.2</td></tr><tr><td>push pink block right</td><td>61.8</td><td>60.3</td><td>50.0</td></tr><tr><td>push red block left</td><td>82.3</td><td>77.8</td><td>54.7</td></tr><tr><td>lift blue block table</td><td>97.1</td><td>66.2</td><td>64.9</td></tr><tr><td>place in drawer</td><td>98.9</td><td>98.6</td><td>95.0</td></tr><tr><td>rotate red block left</td><td>95.3</td><td>70.5</td><td>61.5</td></tr><tr><td>push pink block left</td><td>89.6</td><td>84.5</td><td>73.8</td></tr><tr><td>lift blue block slider</td><td>97.0</td><td>90.1</td><td>54.7</td></tr><tr><td>push red block right</td><td>54.2</td><td>49.3</td><td>43.6</td></tr><tr><td>lift pink block drawer</td><td>100</td><td>81.8</td><td>50.0</td></tr><tr><td>rotate pink block right</td><td>91.5</td><td>79.1</td><td>51.7</td></tr><tr><td>unstack block</td><td>100</td><td>84.4</td><td>100.0</td></tr><tr><td>rotate pink block left</td><td>96.4</td><td>70.4</td><td>66.0</td></tr><tr><td>push blue block right</td><td>53.6</td><td>50.0</td><td>33.9</td></tr><tr><td>lift red block drawer</td><td>100</td><td>100</td><td>87.5</td></tr></table>

Long-Horizon Multi-Tasking: ABCD→D  
![](images/e5c0ec665ccd76de15fdfd16c873a63d7240903607730f47b2c6107d108d5c06.webp)  
Figure 8: Rollouts on CALVIN benchmark.

![](images/28c2830b7524c2529a747600b0238d591a68d79fd48ee206955122f0536ef317.webp)

![](images/10d528ec18ebf632717393da23caac5521bb05ea98d238d4659d5599034b857d.webp)  
"put the broccoli onto the plate"

![](images/5bef51caf189cd34281cdfdb76dcf99689275084699990b5436a297d5f1db113.webp)

![](images/a694a18e1877bac21d6881912e59fa1cb2a409f9e87596a0b3254079aa264a9c.webp)

![](images/ca5f23fcd54578427d01dc6b15c70a7376c377cd26a84ec3790a9e544d0c9c83.webp)

![](images/b44b41620310c47bbd8d0815981e869ba6c9c51b2e36693dd958fe58b2eb6ff5.webp)  
"put the eggplant onto the plate"

![](images/4377127d3e4e894edbb9b190056695ac7a9aad1db6423c56d952eed8e0dddd4b.webp)

![](images/c20c7360af80a678e48bed06cdb2ad1cbf7c742b19459db566b93bce8f7c0852.webp)

![](images/3f92f0cc4abd09a004e0ec1a97ed54a0a1b1a63b047a406ede961351cb6c584e.webp)

![](images/64fe87a225eabe5da32a185cfa8f677760782f794b5e2223b851569577b44cb1.webp)

![](images/3ac70836f1e4ff561b544e7fbcc1c3714732ec02315815c58c8d971d2f7f961a.webp)  
"put the bell pepper onto the plate"

![](images/347e38fc0ce154f9dc122929b93e3eb5848f3c3ad720c7b3b1ae99eb7cb0ae60.webp)

![](images/15ac4d9bab027b9011ace25ce31d11355041efc4d0a9ed0eb358d51e3210e43b.webp)

![](images/106db9b9f819d86ad08082e41d0dbe743ae444b501eaae25038e6fa8e2701cd8.webp)

![](images/70ca2a12154739c85c81849d265320a1feeae42f68bcad98c23d9616db782b0c.webp)

![](images/3cedac815433516a16b9a6247a0fb568ae121c9b51f2394b04418cd1607b0e1f.webp)

![](images/52be8d1ed095bb939f727ef786acbac5aeaf89d7fb306e97e378e2df10badadb.webp)  
"put the bell pepper onto the desk"

![](images/6c91705ca1e0e429d8ca9876fbff2642637854598e2ddc8efa99dbbca7326d21.webp)

![](images/41ecb2f1244d8e16388aae595ca1ea10dd51bef8ca01deaae0fc4093aa838590.webp)

![](images/aaafc5a9305db778980078f4c6051985de97b01ca5100700555bba3ab87c5200.webp)

![](images/ca7147b507528ce3e6ccaa547fe109ad3501b48222437fe0a19b45e65bbcbcc8.webp)

![](images/3d4f4e22f0d1d002289fa655b8b4694c9df8fac48877fc5876558b4a8048fd65.webp)

![](images/429cd250fe9d0bf54977ed1b33e6eca66c4bfb072f48bbdb92971ecd99ed142b.webp)  
"put the yellow peach onto the plate"

![](images/145caca0f1eda0e3cae9bbaf4d74279a1b14f3010fcbe522b5802968b4e0f892.webp)

![](images/9dd210dcde77730dfb5d479de3ce45df64948d818567f988a0db1292d8c1ae68.webp)

![](images/927249a8719ade92c3921d85c0b65d0b8bfecc052b97c3b1dfe55b1abf053b16.webp)

![](images/b72fdadcab9c789292cedc4f8f5a1369b504eb8e8d1249de4ff74d21c88e69d9.webp)

![](images/78f2394dfc602af6a388948c0ccc21e9396fb704161c9f0a6d87b538f2fdb822.webp)  
"open the drawer"

![](images/27b88b462466d20f5df2ec373b10260ce39b10df6240c3e6f64dd28e3c1b0d8c.webp)

![](images/6dc5fca7dc40e90481a0ffbd7e634a2d1828dac3fc6aaf04609297f49cdd7392.webp)

![](images/883e20f498b4949b10ba01655acbe5a6a6cc924a1b288dfd52956ca8fc4368de.webp)

![](images/6a523dee5f2b5de53d91d7f4db93e28e7ac790584dc0124bef7d503b5c9c4517.webp)

![](images/24aee5e87a3d49a05bbd0f27aab79e60c1df3f2e847c636ff11c4ec76e0c6c0e.webp)

![](images/5f0edf674660cc8ec2537a9be9d0913174a1ec0fc4ce171d6a918c8166bad0d6.webp)

![](images/f28d177d9f25b4dcf03c8e0ad01ccbbd88522c71448953d2a20c1d49c43f2f82.webp)  
"close the drawer"

![](images/0a9f5b0f9cb9deecf8e92ea5be79e9f470d1db2a180da9b587955bc81249e1d3.webp)

![](images/9754f200fb7b832826bb7faea52b8c1e569b6d8aa48785c9862faf1f67e33eb8.webp)

![](images/a3a1c0bfebcd4a4b63a291c899220ded7747186d0fd7858a31acf061e7d762d3.webp)

![](images/3f23486682de4900e28b70818443e41504c17aa9337abeed0ee303231f414148.webp)

![](images/2c371593b9a6d39162f0402ceebb16b6ce0086eb7a7798df8dfb1679921b4a56.webp)

![](images/2ab390639e81c708fde6916214533b8aed223cbfcf4373a63e1725ade673311a.webp)

![](images/bc153928ec8efb213d395cbd6530b028a00c6bd7d84675149c1c11c74aa6bbd7.webp)  
Figure 9: Real Robot Rollouts. The first five rows show object transportation rollouts. The last two rows show articulated object manipulation rollouts.

"go slide the pink block to the right"  
![](images/6917f2330699dcbe00752e93954badb4f8f3983483e3c67746cf3680344e14dc.webp)  
Figure 10: Video Prediction Results on Calvin Benchmark. The images in green boxes are ground-truth images; the images in blue boxes are predicted images.

![](images/c675ba3620d34f38a7e640f776eb35738a69c051ac017f8ed3f6d84775a41586.webp)  
Figure 11: Video Prediction Results of Object Transportation and Articulated Object Manipulation Experiments in Sec. 4. The images in green boxes are ground-truth images; the images in blue boxes are predicted images.

![](images/b41d447b4a4f9494f0137cdaae40f2ef2771c7c880231e7226cc5ce5fb439466.webp)  
Figure 12: Video Prediction Results of Pick-and-Place Experiments in Ablation Studies in Sec. A.4. The images in green boxes are ground-truth images; the images in blue boxes are predicted images.
