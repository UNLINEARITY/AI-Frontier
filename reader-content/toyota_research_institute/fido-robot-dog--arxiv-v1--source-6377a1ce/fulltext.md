---
id: toyota_research_institute:fido-robot-dog--arxiv-v1--source-6377a1ce
title: FIDO the Robot Dog: Learning Dynamics Models via In-the-Wild Fetch
source_url: https://arxiv.org/abs/2611.37297v1
source_sha256: 6377a1cefbad4c6b4924f02711acf650e817fd80b7f9d91c7bfe6bf44a85cc02
arxiv_id: 2611.37297
arxiv_version: v1
arxiv_eprint_sha256: 7e829b990f98fbe15a6c150420db8cbfa4cfb183b0b64063a4c26b21c59072b0
arxiv_main_tex: main.tex
---
# FIDO the Robot Dog: Learning Dynamics Models via In-the-Wild Fetch

Michelle Pan$^{1}$, Maximilian Du$^{1}$, Sriram Yenamandra$^{1}$, Ajay Sridhar$^{1}$,\
Mark Zolotas$^{2}$, Dorsa Sadigh$^{1}$, Jennifer Grannen$^{1}$

**Abstract**

Learning generalizable dynamics models requires diverse, grounded training data. Existing approaches trained on internet-sourced data are constrained by the availability of high-quality samples, while the diversity of real-world data collection efforts is limited by infrastructure and operator demands. In our work, we propose collecting dynamics data through natural, embodied robot interactions. We present Fetch Interaction for Dynamics Observation (FIDO), a robot quadruped that collects in-the-wild dynamics data by playing fetch. FIDO first observes a ball trajectory thrown by a user. Then, it retrieves the ball and returns it, creating a naturally engaging and repeatable interaction that yields grounded observations of object dynamics, including the arc of throws, the effect of gravity, and the variability of real-world conditions. We collect FIDO data across $N=18$ users in three in-the-wild environments. A projectile dynamics model trained on this data exhibits strong transfer to unseen domain-adjacent tasks. FIDO outperforms a pretrained VLM baseline by 29.1% on shuttlecock trajectory prediction in badminton and by 26.8% on ball trajectory prediction in baseball, with both results improving monotonically with the diversity of collected fetch data. Our learned dynamics model is also directly useful for robot planning: a robot plans through these learned dynamics to catch a balloon before it hits the ground, where the addition of FIDO data improves catching performance by 20.0%. These results suggest that in-the-wild interaction diversity is a key driver of learning generalizable physical dynamics. Additional visuals can be found at our website [fido-robot.github.io/site](https://fido-robot.github.io/site).

![image](images/d66197d0db7d4172e8c8ac2803ef9356e413d24f774072894bb646e2c3382cfd.webp)

Fig. . **FIDO: Fetch Interaction for Dynamics Observation**. Natural robot interactions can provide diverse dynamics data that improve models for downstream applications. We show this by designing a robot quadruped fetch game that collects crowdsourced ball trajectory data in a variety of environments \[**Left**\]. We fine-tune a Vision-Language Model (VLM) on the collected dynamics observations \[**Center**\] and demonstrate its improvement by evaluating it on a real robotics task of catching a balloon mid-air and two domain-adjacent sports tasks of badminton and baseball trajectory prediction \[**Right**\].

![](images/dd0851305ce5ad8fc07b3c4503fc018c70423fa849bf51cd91bc6683e2442d9f.webp)

Figure 1: **In-the-Wild Data Collection.** The FIDO system is a robot quadruped that plays fetch using a magnetic ball and a felt-covered “tongue” (§3). During this interaction, FIDO collects video data on the ball trajectory. We use these videos to fine-tune a VLM for dynamics prediction. (§4).

# 1 Introduction

Physical reasoning is a core requirement for robots operating in the real world. Dynamics models capture representations of how objects move and interact, and are a key component of robot planning and control \[1, 2, 3, 4\]. While traditionally limited to narrow, task-specific settings \[5, 6, 7\], recent advances in foundation models have opened the possibility of learning general dynamics models, capable of reasoning across tasks and physical conditions \[8\]. Realizing this potential, however, requires observations that expose the physical events these models must learn.

Internet-sourced training data is abundant but the relevant physical interactions occur only incidentally, making it difficult to curate data aligned with downstream robotics and domain-adjacent tasks \[8, 9\]. Collecting *grounded, real-world* training data that is aligned with the physical phenomena of interest while spanning enough variation to support transfer remains an open challenge.

Prior work has explored crowdsourcing as a path to data diversity. Human participation can yield large and varied datasets, but curating a useful dataset often requires significant infrastructure, operator expertise, or explicit incentive mechanisms \[10, 11\]. These demands make in-the-wild collection difficult in practice. One source of this overhead is that crowdsourced robotics data are often framed as soliciting expert task demonstrations \[11\]. Unlike imitation learning, however, dynamics learning does not require every interaction to demonstrate expert or optimal behavior \[12\]: a casual interaction still provides valid observations of how the world responds. <u>We propose using natural human–robot interactions as a data-collection mechanism.</u> When an interaction is easy to understand, engaging, and naturally repetitive, participants generate dynamics-relevant observations as a byproduct of interacting with the robot. This produces data that is intentionally aligned with the target physical phenomenon while retaining the variation that arises across people and environments.

We instantiate this principle in FIDO (**F**etch **I**nteraction for **D**ynamics **O**bservation), a quadruped robot that plays fetch with a human partner. During each round, the robot observes a thrown ball, retrieves it, and returns it to the participant. Fetch provides a simple experimental setting for studying whether casual interaction can yield transferable dynamics knowledge. Each round produces observations of physically meaningful events: the arc of a throw, the pull of gravity, and the bounce on landing. The resulting data captures a greater variety of physical conditions than laboratory collection allows (e.g., backgrounds, lighting and weather conditions, surface types, and throwing styles). Unlike passive internet video, active collection from FIDO makes relevant physical events directly elicitable, rather than contingent on their availability in existing footage. Because collection can take place outside a controlled setting and does not depend on a fixed set of trained operators, we refer to it as *in-the-wild*. <u>Our key contribution is an intuitive system for in-the-wild data collection that turns casual human play into observations of real-world object dynamics.</u>

Using the FIDO system, we collect data across 18 interaction partners and three environments. We fine-tune a Vision Language Model (VLM) for dynamics prediction on this data (§4) and verify its generalizability in two experimental setups. First, we demonstrate transfer to two unseen domain-adjacent tasks: shuttlecock trajectory prediction in badminton and ball trajectory prediction in baseball. Compared to the VLM before training on FIDO data, the FIDO-trained model achieves a **29.1%** and **26.8%** improvement on shuttlecock and baseball prediction respectively, with performance improving monotonically with data diversity (§5.2). Second, we show that the FIDO-trained model is effective on a real-world dynamics prediction task: catching a balloon in a basket held by the robot before it hits the ground (§5.3). FIDO achieves **20.0%** better catching performance than baselines trained without FIDO data. Together, these results show that data elicited through a simple human-robot interaction can improve dynamics prediction across unseen objects and tasks and support downstream real-world robot behavior.

# 2 Related Work

**Learning Dynamics Models.** Past approaches to learning dynamics models have focused on task-specific settings, relevant to a single robot or environment \[5, 13, 6, 14, 15, 16, 17\]. While effective within their target domains, their performance often degrades outside the training distribution. Large-scale foundation models have enabled more general-purpose modeling \[18, 19\], with recent works demonstrating that Vision-Language Models (VLMs) can capture diverse object dynamics and can be leveraged for planning \[8, 20, 9, 21\]. However, these models are often trained on broad corpora that were not constructed to repeatedly expose a target physical event, such as object flight and impact \[8, 22, 23\]. Our work complements these model-centric advances by studying the source of adaptation data. The FIDO system elicits repeated object-motion events through a fetch interaction. We evaluate whether finetuning a VLM on trajectory prediction on this data supports transfer across environments, viewpoints, and object-motion regimes. We also compare the FIDO-trained model with a model fine-tuned on curated internet videos of object motion.

![](images/7d4a8a341015716b2ed4e29a725de4328208eeec32ab8d6db87ee71ce325790a.webp)

Figure 2: **State Machine of Fetch Behavior.** The FIDO system is a finite state machine consisting of seven states. Each round of fetch starts in an idle state. Upon detecting a ball in the camera view, the robot moves to pick up and return the ball to the interaction partner. At the end of each interaction, the robot resets to a starting position facing away from the interaction partner and waits for the next throw.

**Crowdsourcing Data.** Crowdsourcing is an appealing option for collecting large and diverse datasets across many application domains \[24, 25, 26, 27\]. In robot learning, Mandlekar et al. \[10\] use a mobile phone teleoperation interface to collect manipulation data remotely at scale. Mirchandani et al. \[11\] investigate incentive strategies for crowdsourcing data collection using a bimanual robot teleoperation system deployed in a public space. Other works have developed new hardware interfaces — sensorized grippers, portable motion capture systems, or egocentric wearables — to enable demonstration collection in the real world without requiring access to a physical robot \[28, 29, 30\]. These approaches broaden demonstration collection, but participants must still deliberately produce useful demonstrations through specialized hardware, interfaces, or collection protocols. FIDO changes the contribution required of the participant: rather than producing a prescribed task demonstration, the participant plays a familiar game, and dynamics observations arise from the resulting physical interaction. Because the learning target is the object motion rather than the participant’s proficiency, nonexpert variation in ball trajectory remains useful in training.

**In-the-Wild Robot Data Collection.** Deploying robots in homes, outdoor spaces, and other uncontrolled environments exposes them to physical conditions that are difficult to enumerate in the laboratory \[31, 32, 33, 34, 35\]. These deployments provide not only a test of robustness but also a source of data for continued model adaptation. UMI \[30\] demonstrates that collecting manipulation demonstrations in diverse, real-world environments rather than fixed lab settings enables zero-shot generalization to novel environments and objects. UMI increases accessibility by decoupling demonstration collection from the target robot. FIDO takes a complementary approach: it retains the robot but reduces participant burden by embedding data collection in a familiar interaction.

Most closely related to our work, Grannen et al. \[36\] use an in-the-wild robot platform to collect data that continually improve a VLM’s Optical Character Recognition (OCR) capabilities, and similarly demonstrate transfer to domain-adjacent settings. However, their evaluation centers on a static perceptual recognition task. Our work shares Grannen et al.’s view of in-the-wild deployment as an opportunity for continued model improvement, but connects the learned model back to robot action: we target *dynamics prediction* and deploy the model in a real-world robot balloon-catching task.

# 3 FIDO: A System for In-the-Wild Data Collection

Our method, Fetch Interaction for Dynamics Observation (FIDO), considers the setting of “fetch”, in which a user throws a ball for the robot to retrieve. The naturally repetitive and unconstrained nature of this task yields a diverse set of video observations of thrown ball trajectories, which we use downstream to learn generalizable projectile-style dynamics models.

**Hardware Setup.** We use a Unitree Go2 quadruped robot as our data collection platform. The Go2’s portability and ability to traverse varied terrain enables usage in diverse environments, ideal for in-the-wild data collection. We additionally mount an Intel RealSense D435i depth camera facing horizontally forward on the robot’s head.

Since the Go2 lacks native manipulation capabilities, we design a custom end-effector to enable ball retrieval. Our mechanism consists of a magnet enclosed in a felt “tongue", secured by a 3D-printed mount in place of the stock LiDAR unit at the base of the robot’s head. We attach magnets of opposite polarity on the surface of the ball, a foam dodgeball, creating a passive retrieval mechanism that does not require additional actuation (Fig. 1 Right). The zoomorphic embodiment of the Go2 naturally affords the fetch interaction, lowering the barrier to crowdsourcing data by grounding data collection in a familiar activity that requires little training or instruction for the interaction partner.

**Fetch Interaction.** The interaction begins with the robot standing at the interaction partner’s feet and facing away from them (Fig. 1). The interaction partner is instructed to throw the ball into view of the RealSense camera mounted on the robot head (approx. $70^{\circ}$ horizontal FOV). Once the robot detects the ball with an off-the-shelf object detection model, it begins approaching the ball. Upon reaching a close range, the robot tilts forward to lower the “tongue” end-effector and attempts to magnetically attach to the ball by moving towards the last known position of the ball. The robot then returns to a neutral stance to lift the ball off the ground and reverses to verify success of the retrieval. If the ball is still visible after backing up, the robot reattempts the approach. Once the robot has successfully obtained the ball, it navigates back towards its initial position, using an object detection model to identify the interaction partner. Finally, the robot assumes a sitting position in front of the person to hand off the ball.

**Implementation Details.** The fetch behavior is implemented using a finite state machine (Fig. 2) which responds to perception and proprioception feedback. We use YOLO11n \[37\] as our off-the-shelf object detector to run real-time ball and person detection onboard the robot. For each fetch interaction, we record video data from the RealSense camera and save the segment from which the ball first appears in the frame, until the robot begins to move to fetch the ball. The robot approaches the ball by running a PD controller to perform visual servoing. We control the dog’s gait using a pretrained locomotion policy provided through the high-level interface in the Unitree SDK \[38\].

![](images/a334a011318eecafabb772b8e1108c0969297eff370a949146557a68b9e7f063.webp)

Figure 3: **FIDO Data and Domain Adjacent Test Settings.** We evaluate the generalizability of dynamics models trained on FIDO data on three different settings. The domain-adjacent domains of Balloon Catch, Badminton, and Baseball differ substantially from the FIDO data in object appearance, scale, and aerodynamic properties, as well as in camera viewpoint and environmental context. Our goal is zero-shot transfer to the sport domains without any in-domain training data, testing whether grounded in-the-wild fetch interactions can yield dynamics models that generalize across this diversity.

# 4 Learning a Dynamics Model with FIDO

We use videos obtained from FIDO’s fetch interactions to adapt a dynamics model that predicts future object locations given past locations. In this section, we first formulate the dynamics prediction problem, then we describe how we obtain necessary supervision from FIDO, and finally explain how we adapt a pretrained VLM using this supervision.

**Problem Setting.** We model object dynamics as future prediction in image space. At time $t$, the dynamics model $f_\theta$ observes a past image $I_{t - h + 1}$, and a short history of object locations $H_{t} = \{ p_{t - h + 1}, \ldots, p_{t}\}$, where each location is represented by its pixel position in the image $p_{t} = (x_t, y_t)$. The model is further provided with a query specifying which future timesteps to predict: $\Delta = \{\delta_1, \delta_2, \ldots, \delta_{K} \}$. The dynamics model is expected to predict the corresponding set of future object positions $Y_t = \{p_{t+\delta_1}, \ldots, p_{t + \delta_K}\}$. We write the dynamics model as: $\hat{Y}_t = f_\theta(I_{t - h + 1}, H_t, \Delta)$. Here, $I_{t - h + 1}$ provides visual context at the beginning of the trajectory, while the history $H_t$ provides recent motion of the object. The offset query allows the model to be transferred to varied use cases without changing model architecture. For example, catching a falling balloon requires long-horizon predictions while predicting whether a shuttlecock will land in bounds might require shorter-horizon predictions.

**Trajectory Supervision with FIDO.** We learn a dynamics model using trajectory supervision extracted from FIDO videos, broadly focusing on modeling the “throwing" motion. Each fetch interaction provides a video sequence $V=\{I_1, \ldots, I_T\}$ demonstrating motion of a ball thrown by an interaction partner. We use state-of-the-art object detection and tracking methods \[39, 40\] to obtain the trajectory of the ball in image space, $\{p_1, p_2, \ldots p_T\}$, where $p_t$ is the tracked pixel location of ball center. We sample an observation at time $t$ such that a trajectory contains a valid history window and enough timesteps into the future to construct a prediction target. For each sampled observation, we randomly choose the number and stride of future predictions, while ensuring that all requested future timesteps are available in the trajectory. This generates multiple training examples by varying the observation and the future offset query from a single trajectory. In our implementation the history contains five observed points, which we found in practice to contain the necessary information for predicting future trajectories, such as the velocity and initial position of the ball. **VLM Adaptation to Dynamics Prediction.** Our goal with FIDO is to build a generalizable dynamics model, enabling transfer to related projectile trajectory prediction settings. Hence, we instantiate the dynamics model as a VLM which incorporates priors from large-scale Internet data. While state-of-the-art VLMs can produce qualitatively plausible outputs on physical reasoning tasks, their answers are often numerically inaccurate \[41\]. In this work, we improve a pretrained VLM’s ability to predict physically realistic trajectories using FIDO data. To adapt the pretrained model efficiently while retaining its broad visual priors, we train it using low-rank adaptation (LoRA) \[42\], which keeps the pretrained backbone fixed and learns a small set of trainable low-rank updates to selected weight matrices.

![](images/1ab048ab2004e1c72f53dd7d5a9c30260c23c9b1948d38110d687eb7541f96ee.webp)

Figure 4: **VLM Dynamics Model.** We fine-tune a pretrained VLM on FIDO data to learn an image-space dynamics model. We extract object trajectories from video using state-of-the-art object detection and tracking methods. From image input <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>I</mi><mrow><mi>t</mi><mo>−</mo><mi>h</mi><mo>+</mo><mn>1</mn></mrow></msub><annotation encoding="application/x-tex">I_{t-h+1}</annotation></semantics></math> and object location history <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>H</mi><mi>t</mi></msub><annotation encoding="application/x-tex">H_t</annotation></semantics></math>, the VLM <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>f</mi><mi>θ</mi></msub><annotation encoding="application/x-tex">f_\theta</annotation></semantics></math> predicts future object locations <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mover><mi>Y</mi><mo accent="true">̂</mo></mover><annotation encoding="application/x-tex">\hat{Y}</annotation></semantics></math> at specified timesteps <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="normal">Δ</mi><annotation encoding="application/x-tex">\Delta</annotation></semantics></math>.

# 5 Experimental Results

We evaluate our FIDO-trained dynamics model on three tasks, as shown in Fig. 3. First, we test the generalizability of the learned dynamics across two unseen domain-adjacent tasks: shuttlecock trajectory prediction in badminton and ball trajectory prediction in baseball. Second, we demonstrate its utility for robot planning on a real robotics task of catching a falling balloon before it hits the ground. Across both settings, we investigate whether the diversity of in-the-wild fetch data is the key driver of generalization.

l c c @\|@ c c @\|@ c c \[0.9ex\] & \[0.9ex\] & \[0.9ex\] & **Badminton Shuttlecock** & **Baseball Ball**\
& & & RMSE ($\downarrow$) & DTW ($\downarrow$) & RMSE ($\downarrow$) & DTW ($\downarrow$)\

Pretrain VLM & – & – & $0.55 \pm 0.08$ & $2.50 \pm 0.37$ & $0.41 \pm 0.06$ & $3.17 \pm 0.48$\
Classical predictor (Kalman) & – & – & $0.79 \pm 0.02$ & $4.35 \pm 0.16$ & $0.59 \pm 0.01$ & $5.19 \pm 0.15$\
Coordinates-only LLM & – & – & $0.54 \pm 0.05$ & $2.83 \pm 0.27$ & **0.30 $\pm$ 0.03** & **2.42 $\pm$ 0.28**\
Internet-tuned VLM & – & – & $0.52 \pm 0.07$ & $2.41 \pm 0.37$ & $0.38 \pm 0.05$ & $3.01 \pm 0.40$\
FIDO-tuned VLM & 2 & 1 & $0.59 \pm 0.04$ & $3.04 \pm 0.26$ & $0.63 \pm 0.02$ & $5.59 \pm 0.17$\
& 2 & 3 & $0.50 \pm 0.05$ & $2.53 \pm 0.28$ & $0.51 \pm 0.03$ & $4.39 \pm 0.31$\
& 18 & 3 & **0.39 $\pm$ 0.05** & **1.87 $\pm$ 0.26** & **0.30 $\pm$ 0.03** & **2.35 $\pm$ 0.25**\

Table I. **FIDO’s in-the-wild data collection yields more diverse data, leading to better domain-adjacent transfer.** We evaluate the generalizability of dynamics models on two unseen trajectory prediction domains: badminton shuttlecock \[43\] and baseball \[44\]. We report the average and 95% confidence intervals of root mean squared error (RMSE) and dynamic time warping (DTW), both normalized by trajectory geodesic distance in pixels. Fine-tuning on the most diverse set of fetch data across throwers and environments achieves the best performance across both metrics and both domains.

## 5.1 FIDO Dataset

The FIDO dataset consists of 75 videos collected across three environments with 18 interaction partners, solicited as passersby in public outdoor areas. Each video captures a single throw of the ball, and the dataset is gathered over 59 minutes of human interaction time.

Following collection, we post-process the video data to isolate the trajectory of the ball for each throw. Each trajectory segment begins with the first video frame where the ball is visible and ends with the last frame before the robot moves to retrieve the ball. The average trajectory clip length per throw after post-processing is 1.64 seconds.

## 5.2 Generalizable Dynamics Modeling

We consider two domain-adjacent trajectory prediction tasks to evaluate the generalizability of our fetch-data trained dynamics model as visualized in Fig. 3. The first is shuttlecock trajectory prediction in badminton, evaluated on the TrackNet dataset \[43\]. The second is ball trajectory prediction in baseball, evaluated on the MLB-YouTube dataset \[44\]. Both tasks share underlying physical structure with fetch, specifically projectile motion under gravity, but differ in object properties, camera perspectives, and environmental context, making them a meaningful test of out-of-domain generalization.

For badminton, we evaluate on $100$ TrackNetV2 trajectory segments constructed from official shuttlecock annotations. For baseball, we evaluate on $77$ pitch trajectories from MLB-Youtube. Since MLB-Youtube does not provide frame-level ball locations, we initialize ball detections with LangSAM \[39\] and track them across the clip using AllTracker \[40\], followed by automatic filtering and manual removal of failed tracks.

We fine-tune Qwen3-VL-2B-Instruct \[18\] on fetch data collected by FIDO and evaluate the resulting dynamics model on both tasks. We use LoRA finetuning with LoRA rank $8$, $\alpha=16$ and dropout $0.05$, and optimize with AdamW at a learning rate of $10^{-5}$ with cosine decay. We train with an effective batch size of 8 for 1000 gradient steps.

**Baselines.** We compare a FIDO-trained model against four baselines: 1) the pretrained VLM, 2) a classical trajectory predictor tuned on FIDO trajectories, 3) a coordinates-only LLM finetuned on FIDO trajectories, and 4) a VLM fine-tuned using the FIDO method with object trajectory videos from the internet instead of FIDO data.

For the classical baseline (#2), we tune a family of classical trajectory predictors using FIDO trajectories, including constant-velocity and constant-acceleration Kalman filters, least-squares linear and quadratic trajectory fits, particle filters, and variants that blend their predictions with the last observed position. We sweep $14,056$ configurations over predictor type, process and observation noise, acceleration damping, and the weighting of the last-position prediction, and select the lowest RMSE variant. For the coordinates-only baseline (#3), we test whether the image adds useful information beyond the observed trajectory. We therefore finetune the same model on the same FIDO trajectories while removing the image input, leaving only the trajectory history $H_t$ and timestep query $\Delta$ as inputs. Next, to test whether similar supervision can be obtained from readily available video rather than robot-collected interactions, we fine-tune the same VLM on projectile trajectories extracted from internet videos (#4). We collect candidate projectile-motion clips from UCF-101 \[45\] and process them using the same trajectory extraction pipeline applied to the MLB dataset, discarding clips with tracking failures or unsuitable motion. From the remaining clips, we sample $75$ trajectories to match the size of the FIDO dataset.

**Diversity Ablations.** Finally, to investigate the role of data diversity in generalization, we conduct ablations by fine-tuning on equally-sized datasets of fetch data with varying diversity:

1.  Fine-tuning with fetch data collected in **1 environment** with **2 interaction partners**,

2.  Fine-tuning with fetch data collected across **3 environments** with the same **2 partners**,

3.  Fine-tuning with FIDO data collected *in-the-wild* across **3 environments** and with **18 interaction partners**.

The datasets for (1) and (2) are disjoint from the original FIDO dataset and are collected with two authors serving as interaction partners. By comparing performance across these conditions, we aim to demonstrate that diversity in data collection, both across interaction and environment, is a key driver of transfer to unseen domains.

**Results.** As shown in Table I, we measure the success of our generalizability with two metrics: root mean squared error (RMSE) and dynamic time warping (DTW), both normalized to the ground-truth length of the predicted trajectory. We report normalized RMSE and normalized DTW averaged across evaluation trials and three independent training seeds. The reported intervals denote $95\%$ hierarchical bootstrap confidence intervals over evaluation trajectories and training seeds. For fixed baselines (first two rows in Table I) that are not trained in our experiments, intervals reflect evaluation-trajectory variability only. <u>The VLM tuned on the full FIDO set achieves the best RMSE and DTW performance for badminton shuttlecock trajectory prediction, outperforming all baselines and lower-diversity fetch data ablations.</u> We observe consistent improvement in both metrics with increasing data diversity, from a single environment and two throwers, to three environments, to the full in-the-wild collection. Overall, FIDO achieves a 29.1% improvement in RMSE and a 25.2% improvement in DTW over the pretrained baseline, and outperforms the best lower-diversity ablation by 22.0% in RMSE and 26.1% in DTW.

We observe a similar trend in the baseball setting, where model performance on both RMSE and DTW improves monotonically with the diversity of fetch data collected. However, unlike badminton, the pretrained baseline outperforms both lower-diversity fetch data ablations. We hypothesize that this is because baseball ball dynamics are far more common in internet-scale training data than badminton shuttlecock dynamics, giving the pretrained model a stronger prior for this domain. Fine-tuning on fetch data consisting of relatively homogeneous throw styles (from only two throwers) appears to overfit to fetch-specific trajectory patterns, degrading generalization to baseball dynamics. With sufficient diversity, however, this effect is overcome – a model fine-tuned with in-the-wild FIDO data outperforms the pretrained baseline by 26.8% and 25.9% across RMSE and DTW respectively.

Together, these results highlight the need for diverse collection conditions to enable generalizable learnings, even in domains well-represented in pretraining data. Critically, this diversity is made possible by FIDO’s data collection through natural interaction. By lowering the barrier to participation, FIDO naturally accumulates a breadth of throwing styles and environments, driving generalization.

l !\|! c c c c !\|! c c \[0.9ex\] & **Robot Balloon Catching** & **Balloon Dynamics Modeling**\
& Caught & Rim & Miss & Score & RMSE ($\downarrow$) & DTW ($\downarrow$)\
Pretrain & 12/50 & 27/50 & 11/50 & 25.5 & $1.28 \pm 0.69$ & $5.16 \pm 1.91$\
FIDO & 12/50 & 29/50 & 9/50 & 26.5 & $0.85 \pm 0.26$ & $3.35 \pm 0.83$\
Few-Shot Balloon & 12/50 & 31/50 & 7/50 & 27.5 & $0.81 \pm 0.27$ & $3.19 \pm 0.97$\
FIDO + Few-Shot Balloon & **17/50** & **32/50** & **1/50** & **33.0** & **0.78 $\pm$ 0.27** & **3.11 $\pm$ 0.93**\

![image](images/8f37986c25e3d05373807129be5ea0c27b39c1780c7124c557f1845727c9f519.webp)

Table II. **Planning and offline evaluation with a FIDO Dynamics Model for Balloon Catch \[**Right**\].** We evaluate dynamics models fine-tuned on different data mixtures for the task of physical robot balloon catching (Caught / Rim / Miss) and on offline balloon dynamics modeling (RMSE / DTW). We consider catching success classified as either a successful catch, a rim hit, or a miss. We also calculate a composite score `#Caught` + $0.5 \times$`#Rim`. Combining FIDO data with a small amount of balloon-specific data yields the strongest performance across both the physical catching task and offline trajectory prediction. Notably, this combined model outperforms both the pretrained baseline and the balloon-only fine-tuned model, suggesting that the diversity of FIDO’s fetch data provides a meaningful foundation for downstream robot planning.

## 5.3 Robot Balloon Catching

We consider the task of catching a thrown balloon in a basket attached to the head of the robot. This task tests both the generalization capabilities of FIDO to a novel dynamics situation and its applicability to a downstream robot task. Because the robot has a limited speed, it strongly benefits from proactively moving to where the balloon will land, which is predicted by our dynamics model. Thus, the catching success is a reflection of the performance of the dynamics model predictions.

We employ an angled, overhead Intel RealSense D435i camera with the full arena workspace in view, as demarcated by four Aruco tags. Similar to Sec. 3, the position of the balloon in the scene is tracked using YOLO11n \[37\]. A context of past balloon positions, as well as an initial image of the scene, are fed into the Qwen3-VL-2B-Instruct \[18\] dynamics model to predict the future trajectory of the balloon. Given these dynamics predictions, we leverage known camera extrinsics and an Aruco tag mounted on the back of the robot to determine the waypoints for the robot to execute, computed as a linear trajectory towards the predicted future location of the balloon.

We evaluate performance across four VLM variants with increasing in-domain data exposure:

1.  **Pretrain**, which measures out-of-the-box performance of the VLM without finetuning on balloon or FIDO data,

2.  **FIDO**, which measures performance after finetuning with 75 videos of FIDO data,

3.  **Few-Shot Balloon**, which measures performance after fine-tuning with five in-domain balloon throw trajectories,

4.  **FIDO + Few-Shot Balloon**, which measures performance after fine-tuning with a combination of FIDO data and five in-domain balloon throw trajectories.

Due to the inference latency of the VLM (650ms on an L40S GPU), we fill our balloon with a mixture of helium and air to increase its buoyancy and slow its fall. We conduct $50$ trials of balloon catch for each method and record three outcomes: `Caught`, when the balloon touches the bottom of the basket; `Rim`, when the balloon hits the rim of the basket before falling out; and `Miss`, when the balloon fails to make contact with any part of the basket. We report outcome counts and a composite score `#Caught` + $0.5 \times$`#Rim`.

**Results.** As shown in Table II, fine-tuning on FIDO fetch data alone yields modest improvements over the pretrained baseline in balloon catching, reducing misses from 11/50 to 9/50. We attribute the limited gains to the domain gap between fetch and balloon dynamics. While both involve falling objects, balloons are significantly more affected by air resistance and drift, making direct transfer from fetch data alone insufficient. Fine-tuning on a small amount of balloon-specific data similarly improves over the pretrained baseline (7/50 misses), but without sufficient diversity in the training distribution, the model struggles to robustly generalize across the range of balloon trajectories encountered at test time. Combining FIDO fetch data with the few-shot balloon data results in the strongest performance, catching 17/50 balloons and nearly eliminating misses (1/50), achieving the highest composite score across conditions.

We additionally perform offline evaluations on the 200 balloon trajectories recorded from the trials above. Because the VLM has nontrivial inference latency, these results isolate the quality of dynamics predictions from physical task execution. The offline results align with performance in balloon catching, where fine-tuning on a combination of FIDO and few-shot balloon data yields the best dynamics modeling. We believe the diverse fetch data provides a strong foundation for the general dynamics of falling objects under gravity, which the balloon-specific data then refines to align with this narrower domain. This complementary combination is enabled by FIDO’s in-the-wild data collection strategy, which provides the breadth of physical conditions necessary to serve as a generalizable prior for downstream dynamics tasks.

# 6 Discussion and Conclusion

In this work, we present FIDO, a robot quadruped that collects grounded, in-the-wild dynamics data by playing fetch. By designing an interaction that is natural, repeatable, and accessible to non-expert participants, we enable data collection across diverse environments and a broad pool of interaction partners without specialized training or infrastructure. FIDO generalizes to two unseen domain-adjacent tasks of badminton shuttlecock and baseball ball trajectory prediction with performance improving monotonically with data diversity. Compared to the pretrained baseline, FIDO achieves a **29.1%** and **26.8%** improvement on shuttlecock trajectory prediction in badminton and ball trajectory prediction in baseball respectively. Additionally, results on both sports tasks show monotonically increasing performance with the diversity of collected data. FIDO’s learned dynamics model is also directly useful for robot planning, enabling real-time balloon catching **20.0%** better than baselines trained without FIDO data. Together, these results suggest that the diversity afforded by in-the-wild data collection is central to generalizable physical dynamics learning.

**Limitations and Future Work.** While our results with $N=18$ interaction partners across three environments are encouraging, scaling up data collection to more throwers, more environments, and longer deployment horizons would further stress-test the relationship between diversity and generalization. Additionally, our current data collection is limited to successful fetch interactions; incorporating failure modes such as missed catches and mid-air deflections, other multimodal interactions, and passive environmental observation could expose the model to a richer and more varied distribution of physical phenomena. We believe scaling up data collection could further unlock downstream applications such as reward learning and general-purpose video-based world modeling.

As data collection scales, protecting participant privacy becomes an increasingly important consideration. The FIDO system captures forward-facing video, which excludes the interaction partner in the collected ball trajectories. Additional safeguards could include careful handling of incidentally captured bystanders through automated data anonymization.

# Acknowledgements

This study was determined to be exempt from review by the Stanford University Institutional Review Board.

*AI Tool Disclosure*: The authors are responsible for all content in this article. AI tools (Claude, ChatGPT) were used for coding assistance.

10

url@samestyle

## References

[1] R. M. Murray, Z. Li, and S. S. Sastry, *A Mathematical Introduction to Robotic Manipulation*.plus 0.5em minus 0.4emBoca Raton, FL: CRC Press, 1994.

[2] S. J. Qin and T. A. Badgwell, “A survey of industrial model predictive control technology,” *Control Engineering Practice*, vol. 11, no. 7, pp. 733–764, 2003.

[3] Q. Le Lidec, W. Jallet, L. Montaut, I. Laptev, C. Schmid, and J. Carpentier, “Contact models in robotics: A comparative analysis,” *IEEE Transactions on Robotics*, vol. 40, pp. 3716–3733, 2024.

[4] J. Collins, S. Chand, A. Vanderkop, and D. Howard, “A review of physics simulators for robotic applications,” *IEEE Access*, vol. 9, pp. 51 416–51 431, 2021.

[5] A. Nagabandi, K. Konoglie, S. Levine, and V. Kumar, “Deep Dynamics Models for Learning Dexterous Manipulation,” in *Conference on Robot Learning (CoRL)*, 2019.

[6] B. Ai, S. Tian, H. Shi, Y. Wang, T. Pfaff, C. Tan, H. I. Christensen, H. Su, J. Wu, and Y. Li, “A review of learning-based dynamics models for robotic manipulation,” *Science Robotics*, vol. 10, no. 106, p. eadt1497, 2025. \[Online\]. Available: <https://www.science.org/doi/abs/10.1126/scirobotics.adt1497>

[7] Y. Li, J. Wu, R. Tedrake, J. B. Tenenbaum, and A. Torralba, “Learning particle dynamics for manipulating rigid bodies, deformable objects, and fluids,” in *ICLR*, 2019.

[8] M. J. Kim, Y. Gao, T.-Y. Lin, Y.-C. Lin, Y. Ge, G. Lam, P. Liang, S. Song, M.-Y. Liu, C. Finn, and J. Gu, “Cosmos policy: Fine-tuning video models for visuomotor control and planning,” *arXiv preprint arXiv:2601.16163*, 2026.

[9] Z. Zhu, X. Wang, W. Zhao, C. Min, N. Deng, M. Dou, Y. Wang, B. Shi, K. Wang, C. Zhang, Y. You, Z. Zhang, D. Zhao, L. Xiao, J. Zhao, J. Lu, and G. Huang, “Is sora a world simulator? a comprehensive survey on general world models and beyond,” *arXiv preprint arXiv:2405.03520*, 2024.

[10] A. Mandlekar, J. Booher, M. Spero, A. Tung, A. Gupta, Y. Zhu, A. Garg, S. Savarese, and L. Fei-Fei, “Scaling robot supervision to hundreds of hours with roboturk: Robotic manipulation dataset through human reasoning and dexterity,” in *2019 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*.plus 0.5em minus 0.4emIEEE, 2019, pp. 1048–1055.

[11] S. Mirchandani, D. D. Yuan, K. Burns, M. S. Islam, T. Z. Zhao, C. Finn, and D. Sadigh, “Robocrowd: Scaling robot data collection through crowdsourcing,” in *International Conference on Robotics and Automation (ICRA)*, May 2025.

[12] Z. Sun and S. Song, “Latent policy barrier: Learning robust visuomotor policies by staying in-distribution,” 2026. \[Online\]. Available: <https://arxiv.org/abs/2508.05941>

[13] C. Finn and S. Levine, “Deep visual foresight for planning robot motion,” in *IEEE International Conference on Robotics and Automation (ICRA)*.plus 0.5em minus 0.4emIEEE, 2017.

[14] Y. Wang, Y. Li, K. Driggs-Campbell, L. Fei-Fei, and J. Wu, “Dynamic-Resolution Model Learning for Object Pile Manipulation,” in *Proceedings of Robotics: Science and Systems*, Daegu, Republic of Korea, July 2023.

[15] D. Driess, Z. Huang, Y. Li, R. Tedrake, and M. Toussaint, “Learning multi-object dynamics with compositional neural radiance fields,” in *Proc. of the Annual Conf. on Robot Learning (CoRL)*, ser. Proceedings of Machine Learning Research, vol. 205.plus 0.5em minus 0.4emPMLR, 14–18 Dec 2023, pp. 1755–1768.

[16] D. Hafner, T. Lillicrap, I. Fischer, R. Villegas, D. Ha, H. Lee, and J. Davidson, “Learning latent dynamics for planning from pixels,” *arXiv preprint arXiv:1811.04551*, 2018.

[17] J. Xu, E. Heiden, I. Akinola, D. Fox, M. Macklin, and Y. Narang, “Neural robot dynamics,” in *9th Annual Conference on Robot Learning*, 2025.

[18] Qwen Team, “Qwen3-vl technical report,” *arXiv preprint arXiv:2511.21631*, 2025.

[19] Gemini 2.5 Team, “Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities,” 2025. \[Online\]. Available: <https://arxiv.org/abs/2507.06261>

[20] D. Tran, R. Martín-Martín, and K. Grauman, “Egoexo-wm: Unlocking exo video for ego world models,” 2026.

[21] A. Bardes, Q. Garrido, J. Ponce, M. Rabbat, Y. LeCun, M. Assran, and N. Ballas, “Revisiting feature prediction for learning visual representations from video,” *arXiv:2404.08471*, 2024.

[22] Team Wan *et al.*, “Wan: Open and advanced large-scale video generative models,” *arXiv preprint arXiv:2503.20314*, 2025.

[23] T. Brooks, B. Peebles, C. Holmes, W. DePue, Y. Guo, L. Jing, D. Schnurr, J. Taylor, T. Luhman, E. Luhman, C. Ng, R. Wang, and A. Ramesh, “Video generation models as world simulators,” 2024. \[Online\]. Available: <https://openai.com/research/video-generation-models-as-world-simulators>

[24] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. Fei-Fei, “Imagenet: A large-scale hierarchical image database,” in *2009 IEEE Conference on Computer Vision and Pattern Recognition*, 2009, pp. 248–255.

[25] K. Crowston, “Amazon mechanical turk: A research tool for organizations and information systems scholars,” in *Shaping the Future of ICT Research. Methods and Approaches*, A. Bhattacherjee and B. Fitzgerald, Eds.plus 0.5em minus 0.4emSpringer Berlin Heidelberg, 2012, pp. 210–221.

[26] Prolific, “Prolific,” <https://www.prolific.com>, 2026, online participant recruitment platform.

[27] R. Vaish, K. Wyngarden, J. Chen, B. Cheung, and M. S. Bernstein, “Twitch crowdsourcing: Crowd contributions in short bursts of time,” in *Proceedings of the SIGCHI Conference on Human Factors in Computing Systems*.plus 0.5em minus 0.4emACM, 2014, pp. 3645–3654.

[28] V. Liu, A. Adeniji, H. Zhan, R. Bhirangi, P. Abbeel, and L. Pinto, “Egozero: Robot learning from smart glasses,” 2025. \[Online\]. Available: <https://arxiv.org/abs/2505.20290>

[29] S. Kareer, D. Patel, R. Punamiya, P. Mathur, S. Cheng, C. Wang, J. Hoffman, and D. Xu, “Egomimic: Scaling imitation learning via egocentric video,” 2024. \[Online\]. Available: <https://arxiv.org/abs/2410.24221>

[30] C. Chi, Z. Xu, C. Pan, E. Cousineau, B. Burchfiel, S. Feng, R. Tedrake, and S. Song, “Universal manipulation interface: In-the-wild robot teaching without in-the-wild robots,” in *Proceedings of Robotics: Science and Systems (RSS)*, 2024.

[31] M. Du, J. Grannen, S. Song, and D. Sadigh, “Will people enjoy a robot trainer? a case study with snoopie the pacerbot,” in *IEEE International Conference on Robotics and Automation (ICRA)*, 2026.

[32] P. Liu, Y. Orru, C. Paxton, N. M. M. Shafiullah, and L. Pinto, “Ok-robot: What really matters in integrating open-knowledge models for robotics,” *arXiv preprint arXiv:2401.12202*, 2024.

[33] Z. Fu, T. Z. Zhao, and C. Finn, “Mobile aloha: Learning bimanual mobile manipulation with low-cost whole-body teleoperation,” in *Conference on Robot Learning (CoRL)*, 2024.

[34] Physical Intelligence, K. Black, N. Brown, J. Darpinian, K. Dhabalia, D. Driess *et al.*, “$\pi_{0.5}$: a vision-language-action model with open-world generalization,” 2025. \[Online\]. Available: <https://arxiv.org/abs/2504.16054>

[35] N. M. M. Shafiullah, A. Rai, H. Etukuru, Y. Liu, I. Misra, S. Chintala, and L. Pinto, “On bringing robots home,” *arXiv preprint arXiv:2311.16098*, 2023.

[36] J. Grannen, M. Pan, K. Llontop, C. Ho, M. Zolotas, J. Bohg, and D. Sadigh, “Robot-powered data flywheels: Deploying robots in the wild for continual data collection and foundation model adaptation,” 2025. \[Online\]. Available: <https://arxiv.org/abs/2511.19647>

[37] G. Jocher, J. Qiu, and A. Chaurasia, “Ultralytics YOLO,” Jan. 2023. \[Online\]. Available: <https://github.com/ultralytics/ultralytics>

[38] U. Robotics, “Sports services interfaces,” 2026. \[Online\]. Available: <https://support.unitree.com/home/en/developer/sports_services>

[39] L. Medeiros, “Language segment-anything,” <https://github.com/luca-medeiros/lang-segment-anything>, 2023.

[40] A. W. Harley, Y. You, X. Sun, Y. Zheng, N. Raghuraman, Y. Gu, S. Liang, W.-H. Chu, A. Dave, P. Tokmakov, S. You, R. Ambrus, K. Fragkiadaki, and L. J. Guibas, “AllTracker: Efficient dense point tracking at high resolution,” in *ICCV*, 2025.

[41] P. Li, T. Xiang, E. Mao, S. Wei, X. Chen, A. Masood, F.-F. Li, and E. Adeli, “Quantiphy: A quantitative benchmark evaluating physical reasoning abilities of vision-language models,” *arXiv preprint arXiv:2512.19526*, 2025.

[42] E. J. Hu, yelong shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, and W. Chen, “LoRA: Low-rank adaptation of large language models,” in *International Conference on Learning Representations*, 2022. \[Online\]. Available: <https://openreview.net/forum?id=nZeVKeeFYf9>

[43] N.-E. Sun, Y.-C. Lin, S.-P. Chuang, T.-H. Hsu, D.-R. Yu, H.-Y. Chung, and T.-U. Ik, “Tracknetv2: Efficient shuttlecock tracking network,” in *Proceedings of the 2020 International Conference on Pervasive Artificial Intelligence (ICPAI)*.plus 0.5em minus 0.4emIEEE, 2020.

[44] A. Piergiovanni and M. S. Ryoo, “Fine-grained activity recognition in baseball videos,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops*, June 2018.

[45] K. Soomro, A. R. Zamir, and M. Shah, “Ucf101: A dataset of 101 human actions classes from videos in the wild,” 2012. \[Online\]. Available: <https://arxiv.org/abs/1212.0402>
