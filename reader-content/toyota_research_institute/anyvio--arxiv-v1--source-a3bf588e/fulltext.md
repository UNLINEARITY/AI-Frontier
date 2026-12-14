---
id: toyota_research_institute:anyvio--arxiv-v1--source-a3bf588e
title: AnyVIO: Feed-Forward Streaming Visual-Inertial Odometry Across Platforms
source_url: https://arxiv.org/abs/2611.26625v1
source_sha256: a3bf588e3d934803d052b7483d6b040ea10471bede78585f1669f70d86f86437
arxiv_id: 2611.26625
arxiv_version: v1
arxiv_eprint_sha256: f60d665d737af9e740c801178a520ad973e0116eae7c0135a813403bf0294fb5
arxiv_main_tex: main.tex
---
# AnyVIO: Feed-Forward Streaming Visual-Inertial Odometry Across Platforms

Omoruyi Atekha\
MIT\
@mit.edu , Marcus Greiff\
TRI\
.greiff@tri.global , Ray Zhang\
TRI\
.zhang@tri.global , Luca Carlone\
MIT\
@mit.edu

**Abstract**

Geometric foundation models (GFMs) estimate camera motion and scene structure from images without requiring expert parameter tuning, but either lack metric scale or rely on learned priors to infer scale, which is unobservable from monocular images alone. Inertial sensing offers a way to observe metric scale, but existing methods add inertial information through a filter or factor graph, which reintroduces bespoke parameter tuning and optimization costs that can grow with the trajectory. To bridge this gap, we present *AnyVIO*, a real-time, feed-forward streaming model for monocular visual-inertial odometry (VIO), which combines a streaming GFM with an inertial foundation model (IFM). Both the GFM and IFM predict the metric motion between consecutive frames, and a lightweight learned fusion head quantifies the reliability of each estimate and blends them in a single forward pass. Across nine datasets recorded from cars, legged and ground robots, and handheld and head-mounted devices, AnyVIO reduces the metric position error of its visual model by 36% while publishing each pose estimate 70  ms after an image is received. We further deploy AnyVIO onboard two real vehicles at up to 140  km/h, where it remains accurate in poor lighting and heavy dust.

![](images/47831b986fde789359eb2227880d5d8d70c9609d49254f36c94ef63c2bbc90c5.webp)

Figure 2: **AnyVIO**: a real-time, feed-forward model for monocular visual-inertial odometry (VIO), which combines a streaming GFM with an inertial foundation model to estimate metric odometry and 3D structure online across platforms and environments. AnyVIO’s trajectory follows the ground truth closely. From left to right: Oxford Spires [53] (handheld), GrandTour [26] (legged robot), and our self-collected RaceDataset(vehicle racing).

# 1 Introduction

Visual-Inertial Odometry (VIO) enables robots, autonomous vehicles, and virtual/augmented reality devices to estimate motion \[38, 4, 14\]. VIO extends visual odometry (VO) by incorporating high-frequency inertial measurements to improve localization and enable metric-scale monocular estimation \[13\]. Classical VIO methods \[7, 13, 12, 11, 45, 33, 10\] estimate camera poses by tracking image features across frames and fusing them with integrated IMU measurements, but require deployment-specific tuning. Early learned VIO methods \[63, 71, 47, 46\] encode both camera and IMU and regress fused motion without a filter or optimizer. However, they are trained on small visual backbones and typically constrained to one domain.

Geometric foundation models (GFMs) have been proposed as a more flexible alternative to classical structure-from-motion, SLAM, and VO methods, where a single feed-forward model can be used to obtain odometry and 3D reconstruction without scene-dependent hyperparameter tuning. Rather than estimating poses through explicit feature tracking, GFMs \[25, 37, 58, 59, 32, 21\] regress camera poses directly from pixels in one forward pass. *Batch-wise* GFMs perform well in low-texture scenes where feature-based methods struggle, but their computational cost increases over time \[50\]. *Streaming* GFM variants \[56, 73, 35, 17, 19, 20, 68\] address this problem by processing one image at a time with bounded memory, but are currently limited to camera inputs alone and generally struggle to reliably estimate metric scale in different scenes \[32, 19\].

Recent efforts attempt to combine GFM with inertial measurements through preintegration and factor-graph optimizations \[72, 50\]. While carrying the promise of enabling or improving GFM metric-scale estimation, these methods reintroduce the need for expert parameter tuning and often lead to pipelines whose computational cost increases over time \[50\]. On the other hand, inertial foundation models (IFMs) \[70\] have recently been investigated as a way to obtain motion estimates using only IMU data, but still have the drawback of requiring platform-specific heads and being less accurate than classical VIO methods.

To enable cross-platform generalization, reduce the reliance on expert tuning, and leverage visual and inertial data, we introduce *AnyVIO*, the first VIO streaming method to combine a 3D geometric foundation model (GFM) with an inertial foundation model (IFM). AnyVIO adapts a non-metric GFM to incremental inference with bounded memory and augments it with a learned metric scale. A lightweight reliability-aware head fuses its motion estimate with that of an IFM without any filter, factor graph, or other optimization at inference. In cross-platform evaluations, a *single AnyVIO model* demonstrates improved metric accuracy and faster frame-wise time compared to state-of-the-art classical or GFM-based VO and VIO methods on driving, indoor, and walking datasets. We deploy AnyVIO on two vehicles driving at up to 140 km/h and through heavy dust, where it remains robust to poor lighting and degraded sensing. In summary, the contributions of this work are:

- **Feed-forward Streaming VIO.** A streaming VIO method that combines a GFM with an IFM using reliability-aware learned fusion, inheriting the cross-domain generalization of the foundation models without filters, factor graphs, or optimization. The model will be released open-source upon acceptance.

- **Cross-Domain Evaluation.** A comprehensive evaluation of AnyVIO, a single trained model, against state-of-the-art VO and VIO systems on nine datasets covering urban driving, racing, legged and ground robots, and hand-held devices. AnyVIO improves metric accuracy over its VO counterpart and outperforms the tested baselines despite using constant memory and compute.

- **Hardware Deployment.** In deployments on real vehicles, AnyVIO remains accurate and robust to poor lighting, reversed driving directions, and heavy dust. In each condition, it is more accurate with the IMU than without.

# 2 Related Works

**Optimization-Based VO and VIO.** Classical visual odometry and SLAM track image features and estimate motion in an optimization backend, as in ORB-SLAM3 \[10\] and cuVSLAM \[33\]. Learned visual odometry maintains a similar backend to classical visual odometry and SLAM systems and learns a visual frontend: D3VO \[66\] feeds learned depth, pose, and uncertainty to direct odometry, while DROID-SLAM \[24\] and DPVO \[23\] learn correspondences and refine poses with differentiable bundle adjustment. With a single camera, these methods lack metric scale. In parallel, visual-inertial odometry incorporates inertial measurements directly into the optimization via IMU preintegration \[7\], to improve pose estimates and recover metric scale, as in VINS-Fusion \[12\], Kimera \[11\], and OKVIS2 \[45\]. Learned variants \[71, 47, 46\] add IMU factors to a learned bundled adjustment. These systems rely on an optimizer at inference time and remain sensitive to degraded visual measurements and tuned sensor noise models.

**Geometric Foundation Models (GFMs).** GFMs replace the feature-based frontend of classical VO with a single visual network trained on a large-scale, diverse set of 3D data. DUSt3R \[25\] and MASt3R \[37\] estimate dense pointmaps from an image pair and recover the relative camera pose from them, without feature tracking. Multi-view batch-wise methods \[57, 32, 21\], such as VGGT \[62, 60\], use a single transformer to attend a sequence of input images and predicts the geometry and trajectory of a short clip in one forward pass. These models are robust where classical VO feature tracking fails and need no-scene specific tuning. However, they process a limited number of images at a time.

To adapt GFMs for longer input streams, one line of work makes GFMs themselves causal, processing each image once as it arrives. Spann3R \[55\] and Point3R \[64\] keep an explicit spatial memory, CUT3R \[56\] and TTT3R \[18\] a recurrent state, and StreamVGGT \[73\] and STream3R \[35\] a cache of past tokens read through causal attention. Recent models keep this cache bounded over long sequences by pruning, refreshing, or restricting it \[68, 20, 17, 19, 30, 61\]. Streaming GFMs need no optimizer, run in real time with bounded memory, and return each pose with low latency. One limitation is that they lack metric scale entirely or must predict it from appearance alone, and they cannot directly take advantage of IMU data even when available.

**GFMs in Factor Graph-based SLAMs.** GFMs can serve as frontends to be placed inside classical optimization frameworks. MASt3R-SLAM \[42\] builds a real-time dense SLAM system on MASt3R keyframes. VGGT-SLAM \[40, 41\] runs VGGT on short submaps and aligns them in a factor graph with loop closures. VGGT-Motion \[65\] aligns submaps with similarity transforms, and UniSim-SLAM \[36\] jointly optimizes keyframe and submap poses in a SIM(3) factor graph. ScaRF-SLAM \[69\] instead tracks the camera with classical visual SLAM and uses the GFM only to build the map. While these systems make submaps consistent with one another, they can at best regress metric scale from images; MASt3R-Fusion \[72\] and FoundationVIO \[50\] estimate scale by adding IMU preintegration to the factor graph, and VI3 \[39\] encodes a preintegrated IMU trajectory into the GFM as a pose input for short clips. These methods integrate the IMU and optimize at inference, but the complexity may grow with sequence length (Table 6).

**VIO with Learned Inertial Odometry.** Learned inertial odometry replaces analytic preintegration with a network that regresses velocity or displacement from a short window of IMU measurements \[3, 48, 49\], often fused afterwards in a filter. TartanIMU \[70\] pretrains a shared backbone with platform-specific heads across cars, legged robots, drones, and pedestrians, as an inertial foundation model. End-to-end learned VIO methods, from VINet \[5\] to recent transformer-based models \[34, 63\], fuse visual and inertial features directly, but typically rely on compact encoders trained on individual benchmarks. AnyVIO instead combines a streaming GFM with an inertial foundation model through a learned, reliability-weighted fusion head, benefiting from large-scale visual and inertial pretraining without inference-time optimization.

![](images/b0bf787f090b2e1db97ebedccaf367f00422fb7112cca964ff469dc94c4006b3.webp)

Figure 3: **AnyVIO overview**. Images are processed one at a time by a causal VGGT-<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="normal">Ω</mi><annotation encoding="application/x-tex">\Omega</annotation></semantics></math> backbone that predicts camera motion, metric scale, dense depth, and a non-ambiguity mask. The inertial model integrates the gyroscope and predicts velocity from IMU histories. The reliability fusion head weighs both incremental motion estimates and outputs metric poses and a dense 3D map online. Fusion reduces drift over a 218 m-long trajectory from 10.4 m (VO) to 5.1 m (VIO).

# 3 Method

AnyVIO has three main components outlined in Fig. 3. A streaming visual backbone (Sec. 3.1) processes one image at a time and predicts visual features and metric camera motion. An IFM (Sec. 3.2) produces inertial features and an independent odometry estimate. Finally, a fusion module (Sec. 3.2) predicts the reliability of both estimates and blends them into the output of AnyVIO. We denote the variant of AnyVIO that only uses the visual pathway as AnyVO.

## 3.1 AnyVO: Visual Foundation Model

Inspired by \[54, 41\], we process fixed *submaps* that share one frame, reset the cache at each boundary, and chain the submaps into a trajectory similar to \[37\], producing a bounded streaming window. We develop our streaming visual backbone from VGGT-$\Omega$ \[59\], which has recently shown promise in VIO settings \[50, 39\] and is generally superior to VGGT \[58\] on which \[73, 50, 39\] are built.

**Streaming Visual Backbone.** Let $\boldsymbol{I}_{k,i}\in\mathbb{R}^{W\times H\times 3}$ denote the $i$th keyframe (RGB image) used in constructing the $k$th submap, where $i=1,...,N$. For each keyframe, let $\mathcal{C}_{k,i}$ contain the decoded camera-to-world pose in the submap frame and field-of-view parameters. Let $\mathcal{D}_{k,i}$ be the dense depth and confidence maps as defined in VGGT-$\Omega$. We add a non-ambiguity mask and scale head, predicting $\boldsymbol{M}_{k,i}\in[0,255]^{W\times H}$ and $s_{k,i}>0$, respectively. The streaming visual backbone $f_{\mathrm{vis}}$ is then $$\begin{equation}
(\mathcal{C}_{k,i}, \mathcal{D}_{k,i}, \boldsymbol{M}_{k,i}, 
s_{k,i},
\mathsf{S}_{k,i}) =f_{\mathrm{vis}}(\boldsymbol{I}_{k,i}, \mathsf{S}_{k,i-1}),
\end{equation}$$ where $\mathsf{S}$ denotes a streaming KV-cache. The metric camera odometry is computed and externalized on each call of (1).

Similar to \[73, 35, 20\], inter-frame attention at frame $i$ is restricted to tokens from frames $j\leq i$. We apply this to the camera head and the aggregator module of VGGT-$\Omega$, making it causal. Each new image passes through the image encoder and aggregator once, except for a shared boundary image, which is re-encoded when a new submap begins. The cache $\mathsf{S}_{k,i-1}$ in (1) contains the keys and values for inter-frame attention layers of frames processed prior to $\boldsymbol{I}_{k,i}$. At each submap boundary ($i=N$), the cache and local buffers are reset, analogous to the KV-cache logic in \[20\].

**Mask Head.** Inspired by MapAnything \[32\], we add a non-ambiguity mask head that marks pixels with well-defined geometry. In our driving experiments, it is supervised to exclude the sky and the vehicle body. The fraction of unambiguous pixels is informative in assessing reliability and used as an input to the scale head.

**Scale Head.** AnyVO predicts poses in scene-normalized units, so each submap is estimated at its own normalized scale. As each frame arrives, the scale head predicts metric scale from a visual feature, $\boldsymbol{f}^{\mathrm{V}}$, which contains the camera-head latent, pixel-wise statistics of the predicted depth confidence and the mask coverage, and the camera pose relative to the first frame of the submap. A GRU accumulates these inputs continuously, and an MLP on its state predicts the log-scale of an incoming frame $\lambda_k$. The state of the GRU is reset each time the cache is reset ($i=N$). Additional details on the training of the mask and scale head, and GRU initialization and states are given in the supplementary.

## 3.2 Inertial Foundation Model

To generate IMU features and odometry that generalize across various datasets, we consider the recent TartanIMU \[70\]. This IFM combines a shared ResNet–LSTM encoder with separate velocity heads for each platform (car, quadruped, drone, and human), as their speed profiles differ substantially. We adapt this to be a single shared velocity head, so that one model serves multiple platforms. To facilitate this, we fine-tune with platform-balanced sampling and a normalized smooth L1 \[1\] loss on the velocities $$\begin{equation}
\mathcal L_{\mathrm{IMU}}
=
\frac{1}{N}\sum_n
\operatorname{SmoothL1}_{\beta=1}\!\left(
\frac{\hat{\boldsymbol v}_n^B-\boldsymbol v_n^{B,*}}{c_n}
\right).
\end{equation}$$ For a given sample $n$, $\hat{\boldsymbol v}_n^B$ and ${\boldsymbol v}_n^{B}$ are the predicted and ground-truth body velocities. For each sample, the scalar $c_n$ normalizes the error by a scale derived from the standard deviation of the training velocities in its dataset, shared across all three velocity components (see the supplementary material for details). The output of the fine-tuned IFM is a translational velocity in the body frame, $\hat{\boldsymbol v}^B$, and a feature vector, $\boldsymbol{f}^I$, which are used as inputs to the fusion module. The former is integrated along with the gyroscopic measurements to produce a relative pose between consecutive key-frames, and rotated into a camera frame using known IMU-camera extrinsics.

## 3.3 AnyVIO: VIO Fusion

**Motion Hypotheses.** From frame $i$ to $i+1$, the visual backbone and the inertial model estimate the metric translation and rotation quaternion as $(\boldsymbol{t}_i^V,\boldsymbol{q}_i^V)$ and $(\boldsymbol{t}_i^I,\boldsymbol{q}_i^I)$, respectively. The fusion head uses a geometric descriptor and the VIO embedding to predict the reliability of the two motion hypotheses before fusing them. The geometric descriptor, $\boldsymbol{g}_i$, contains the motion estimates, the difference between them in translation and rotation, statistics of the raw IMU signal over the time window of the motion, and measures of how well the two estimates agree over the time window. The VIO embedding, $\boldsymbol{z}_i\in\mathbb{R}^{64}$, is a compact projection of the visual and inertial features $\boldsymbol{f}^{\mathrm{V}}$ and $\boldsymbol{f}^I$ of two consecutive frames, capturing both the inertial and visual information. Full details are reported in the supplementary.

We introduce a simple model to fuse this information: a GRU with two output heads, a correction head and a reliability head. The correction head, $f_c$, predicts two varying corrections to the inertial hypothesis: a bounded inertial log-scale, $\gamma_I$, and gyroscope bias, ${\boldsymbol{b}}_i$. This accounts for slowly varying biases and errors in the inertial estimate. The reliability head, $f_\ell$, uses the state $\boldsymbol{h}_i^F$ from a GRU network along with $\boldsymbol{z}_i$ to predict $\boldsymbol{\ell}_i \in \mathbb{R}^{12}$, the log error variances for the visual and inertial translation and rotation, respectively. This is intended to capture sensor changes with environmental and dynamic conditions. We also include an MLP, $f_{\rho}$, which computes a correction $\rho_V$ to the scale of the visual translation, predicted from the visual features alone: $$\begin{equation}
\begin{aligned}
\boldsymbol{h}_i^F&=\operatorname{GRU}(\boldsymbol{g}_i,\boldsymbol{h}_{i-1}^F), &
(\gamma_i,{\boldsymbol{b}}_i)&=f_c(\boldsymbol{h}_i^F),\\
\boldsymbol{\ell}_i&=f_\ell(\boldsymbol{z}_i,\boldsymbol{h}_i^F), &
\rho_V&=f_\rho(\boldsymbol{z}_i).
\end{aligned}
\end{equation}$$ These corrections $\gamma_i$ and $\boldsymbol{b}_i$ are applied to the inertial hypothesis, as $\hat{\boldsymbol{t}}_i^I = e^{\gamma_i}\boldsymbol{t}_i^I$ and $\hat{\boldsymbol{q}}_i^I = \boldsymbol{q}_i^I \otimes \operatorname{Exp}(-\boldsymbol{b}_i\Delta t_i)$, where $\Delta t_i$ is the time step between the two camera frames.

**Motion Update.** Rotations and translations from the GFM and IFM are combined separately. Over the interval between $i$ and $i+1$, the gyroscope, $\hat{\boldsymbol{q}}_i^I$ corrects the visual rotation, $\boldsymbol{q}_i^V$, to get $\boldsymbol{q}_i^F$. To keep the translation fusion independent of rotation, we assume both translation hypotheses share the same direction and differ only in scale. Over the $N$ most recent frames, we sum the length of the submap to step $i$, giving the distances $L^V$ and $L^I$. Their ratio is the inertial scale $\rho_I=L^I/L^V$, which describes how much longer or shorter the IFM estimated the translation compared to the GFM. The inertial translation hypothesis is $\rho_I\,\boldsymbol{t}_i^V$, and the visual translation hypothesis is $\rho_V\,\boldsymbol{t}_i^V$. For each coordinate of the translation and rotation, the two estimates are weighed by the difference, $d$, between the visual and inertial log-variance, $d^u_{i,a}=\ell^{V,u}_{i,a}-\ell^{I,u}_{i,a}$ for $u\in\{t,r\}$ and coordinate $a$. The inertial weight is $\boldsymbol{w}_i^u$ with elements $$\begin{equation}
w^u_{i,a}=\operatorname{sigmoid}(d^u_{i,a})\operatorname{sigmoid}(\tfrac12 (d^u_{i,a}-1)).
\end{equation}$$ The fused motion is then computed as $$\begin{equation}
\begin{aligned}
\boldsymbol{t}_i^F&=\big(\rho_V+\boldsymbol{w}_i^t(\rho_I-\rho_V)\big)\odot\boldsymbol{t}_i^V,\\
\boldsymbol{q}_i^F&=\boldsymbol{q}_i^V\otimes\operatorname{Exp}\!\Big(\boldsymbol{w}_i^r\odot\operatorname{Log}\big((\boldsymbol{q}_i^V)^{-1}\otimes\hat{\boldsymbol{q}}_i^I\big)\Big),
\end{aligned}
\end{equation}$$ where $\odot$ denotes coordinate-wise multiplication. Rotation is then fused with the bias-corrected gyroscope, while the IMU affects translation only through its scale.

**Fusion Loss and Training.** The VIO fusion head is trained after training the IFM (Sec. 3.2) and streaming GFM (Sec. 3.1). Training it jointly with the visual pose and scale layers gave lower validation accuracy (see supplementary), so the fusion head was trained with both models frozen. The fusion head is trained with the following loss on sequences of consecutive windows, so that the GRU state and the smoothed corrections are carried from one window to the next as they would during inference: $$\begin{equation}
    \mathcal{L}_F = \mathcal{L}_\text{pose} + \mathcal{L}_\text{rel} + \mathcal{L}_\text{corr}.
\end{equation}$$

$\mathcal{L}_\text{pose}$ is a Huber loss on the error of the fused motion (5) with respect to the ground truth. $\mathcal{L}_\text{rel}$, the Gaussian negative log-likelihood of each hypothesis’s error under its predicted variance, trains the reliability head. The $\mathcal{L}_\text{corr}$, supervises the corrections $\gamma_i$ and $\boldsymbol{b}_i$ with targets computed from ground truth. At each training step, the same number of sequences is sampled from each dataset, so that the model is trained evenly across platforms. Loss hyperparameters and training details are provided in the supplementary material.

Figure 4: **The RaceDataset.** Sample images from training (left) and test sequences (center), images from challenging deployments with poor lighting and visibility (right).

# 4 Experimental Results

We train and evaluate AnyVIO on a collection of visual-inertial datasets across different settings (Table 1): car racing (on- and off-road), urban driving, legged and ground robots, and handheld and head-mounted devices. Subsets of the datasets support different training stages: the inertial foundation model (I), the visual foundation model (V), the fusion head (F), or for evaluation (E). KITTI Odometry \[27\] \[8\], ScaRF \[69\], and OpenLORIS \[51\] are held-out for evaluation only and excluded from the training dataset, marked with $\ddagger$ in our tables. For IMU training, we include the original data from TartanIMU \[70\]. We further collect a self-recorded vehicle racing dataset, *RaceDataset*, as shown in Fig. 4, to evaluate extreme motions and dusty, repetitive, and glary camera observations, see the supplementary for further details. Lastly, we deploy AnyVIO on the real hardware in the nominal and out-of-distribution racing scenes.

| **Dataset** | **Rates (Hz)** | **Sequences** | **Usage** |  |  |  |  |  |  |
|:---|---:|---:|---:|---:|---:|:--:|:--:|:--:|:--:|
| 2-3(lr)4-6(lr)7-10 | **Cam** | **IMU** | **Train** | **Val** | **Test** | **I** | **V** | **F** | **E** |
| RaceDataset | 29 | 501 | 40 | 18 | 6 | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| KITTI-360 \[9\] | 10 | 100 | 4 | 2 | 2 | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| KITTI Odometry$^\ddagger$ \[27\] \[8\] | 10 | 100 | – | – | 10 | – | – | – | $\checkmark$ |
| TartanDrive 2 \[52\] | 10 | 100 | 14 | 4 | 4 | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| nuScenes \[6\] | 10 | 100 | 60 | 2 | – | – | $\checkmark$ | $\checkmark$ | – |
| GrandTour \[26\] | 10 | 201 | 11 | 8 | 8 | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Oxford Spires \[53\] | 20 | 400 | 7 | 3 | 3 | $\checkmark$ | $\checkmark$ | $\checkmark$ | $\checkmark$ |
| Aria Digital Twin \[2\] | 10 | 1002 | 32 | 8 | 16 | $\checkmark$ | – | $\checkmark$ | $\checkmark$ |
| Nymeria \[43\] \[44\] | 15 | 1001 | 13 | 3 | – | $\checkmark$ | $\checkmark$ | $\checkmark$ | – |
| M2DGR \[67\] | 15 | 146 | 7 | 2 | – | $\checkmark$ | $\checkmark$ | $\checkmark$ | – |
| ScaRF$^\ddagger$ \[69\] | 30 | 1000 | – | – | 3 | – | – | – | $\checkmark$ |
| OpenLORIS$^\ddagger$ \[51\] | – | – | – | – | 5 | – | – | – | $\checkmark$ |
| TartanIMU \[70\] $^{\dagger}$ | – | 200 | 395 | 80 | – | $\checkmark$ | – | – | – |

Table 1: **Dataset inventory and usage.** **I**: used for IFM training; **V**: used for GFM training; **F**: used for fusion-head training; **E**: used for evaluation (Secs. 4.3–4.4).

@c@l\|cc\|cc\|cc\|cc\|cc\[code-before= \] **Method** & **Opt.** & **IMU** & **RaceDataset** & **KITTI-360** & **TartanDrive 2** & **KITTI Odom.$^\ddagger$**\
& & & & **Trans.** & **Rot.** & **Trans.** & **Rot.** & **Trans.** & **Rot.** & **Trans.** & **Rot.**\
\[(---)/2\] Incremental / streaming & ORB-SLAM3 (VO) & & & – & $48.66^{*}$ & $\times$ & $\times$ & $\times$ & $\times$ & – & $0.59^{*}$\
& cuVSLAM (VO) & & & – & $42.39^{*}$ & $\times$ & $\times$ & $\times$ & $\times$ & – & $0.49$\
& HorizonStream & & & $61.00$ & $6.09$ & $50.15$ & $11.44$ & $49.80$ & $15.49$ & $30.42$ & $6.77$\
& LingBot-Map & & & – & $27.15$ & – & $5.35$ & – & $9.44$ & – & $2.18$\
& STream3R & & & – & $70.59$ & – & $27.54$ & – & $24.13$ & – & $18.85$\
& ABot & & & – & $3.95$ & – & $2.36$ & – & $6.66$ & – & $1.45$\
& **AnyVO (stream)** & & & $3.75$ & $1.53$ & $3.37$ & $2.34$ & $5.84$ & $2.95$ & $15.52$ & $3.02$\
& ORB-SLAM3 (VIO) & & & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$ & $\times$\
& BotVIO & & & $80.25$ & $36.35$ & $80.49$ & $32.52$ & $69.00$ & $91.40$ & $88.41$ & $3.50$\
& **AnyVIO (stream)** & & & $3.42$ & $1.08$ & $2.57$ & $0.46$ & $5.19$ & $2.00$ & $14.03$ & $1.01$\
\[(---)/2\] Batch / submap & VGGT-SLAM2$^{\dagger}$ & & & $6.62$ & $1.97$ & $15.34$ & $4.81$ & $10.06$ & $6.10$ & $20.17$ & $3.26$\
& MapAnything & & & $35.51$ & $13.52$ & $15.47$ & $13.26$ & $21.37$ & $11.50$ & $23.60$ & $10.46$\
& VGGT-$\Omega$ & & & – & $8.33$ & – & $3.40$ & – & $5.49$ & – & $1.75$\
& **AnyVO (batch)** & & & $4.14$ & $1.27$ & $2.84$ & $1.11$ & $5.25$ & $2.11$ & $15.01$ & $2.89$\
& MASt3R-Fusion & & & $101.61^{*}$ & $11.03^{*}$ & $1.45$ & $0.29$ & $4.38^{*}$ & $1.92^{*}$ & $4.18$ & $0.35$\
& FoundationVIO$^{\dagger}$ & & & $7.67$ & $1.61$ & $1.37$ & $0.20$ & $4.92$ & $1.82$ & $10.41$ & $0.19$\
& **AnyVIO (batch)** & & & $2.96$ & $1.15$ & $2.35$ & $0.47$ & $5.15$ & $1.79$ & $15.48$ & $0.47$\

$*$: failures excluded; $\times$: no completed segment; –: scale-ambiguous translation or no eligible pairs; $\dagger$: uses finetuned AnyVIO/AnyVO frontend; $^\ddagger$: held-out dataset excluded from training.

@c@l\|ccc\|ccc\|ccc\|ccc\|ccc\[ code-before = \] **Method** & **IMU** & **Opt.** & **Metric** & **RaceDataset** & **KITTI-360** & **TartanDrive 2** & **KITTI Odom.$^\ddagger$**\
& & & & & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A**\
Incremental / streaming & ORB-SLAM3 (VO) & & & & – & $97.56^{*}$ & $6/17$ & – & $\times$ & $0/2$ & – & $0.03^{*}$ & $2/4$ & – & $28.19^{*}$ & $15/17$\
& cuVSLAM (VO) & & & & – & $19.01^{*}$ & $6/17$ & – & $\times$ & $0/2$ & – & $0.03^{*}$ & $2/4$ & – & $31.20$ & $17/17$\
& HorizonStream & & & & $107.24$ & $37.21$ & $17/17$ & $326.33$ & $160.36$ & $2/2$ & $123.06$ & $45.78$ & $4/4$ & $92.65$ & $31.56$ & $17/17$\
& LingBot-Map & & & & – & $84.87$ & $17/17$ & – & $32.37$ & $2/2$ & – & $21.94$ & $4/4$ & – & $16.05$ & $17/17$\
& STream3R & & & & – & $114.04$ & $17/17$ & – & $226.45$ & $2/2$ & – & $103.60$ & $4/4$ & – & $185.18$ & $17/17$\
& ABot & & & & – & $25.54$ & $17/17$ & – & $19.84$ & $2/2$ & – & $14.00$ & $4/4$ & – & $7.97$ & $17/17$\
& **AnyVO (stream)** & & & & $8.97$ & $7.91$ & $17/17$ & $23.55$ & $22.83$ & $2/2$ & $7.97$ & $7.60$ & $4/4$ & $40.43$ & $18.10$ & $17/17$\
& ORB-SLAM3 (VIO) & & & & $\times$ & $\times$ & $0/17$ & $\times$ & $\times$ & $0/2$ & $\times$ & $\times$ & $0/4$ & $\times$ & $\times$ & $0/17$\
& BotVIO & & & & $111.89$ & $69.39$ & $17/17$ & $221.11$ & $175.93$ & $2/2$ & $103.42$ & $90.64$ & $4/4$ & $183.10$ & $29.27$ & $17/17$\
& **AnyVIO (stream)** & & & & $5.90$ & $5.22$ & $17/17$ & $6.96$ & $6.48$ & $2/2$ & $3.73$ & $3.39$ & $4/4$ & $30.88$ & $9.28$ & $17/17$\
Batch / submap & VGGT-SLAM2$^{\dagger}$ & & & & $9.99$ & $6.15$ & $17/17$ & $34.33$ & $16.04$ & $2/2$ & $11.16$ & $8.77$ & $4/4$ & $45.10$ & $17.13$ & $17/17$\
& MapAnything & & & & $94.26$ & $36.05$ & $17/17$ & $200.40$ & $156.58$ & $2/2$ & $34.02$ & $15.44$ & $4/4$ & $76.65$ & $55.20$ & $17/17$\
& VGGT-Omega & & & & – & $34.91$ & $17/17$ & – & $52.41$ & $2/2$ & – & $20.88$ & $4/4$ & – & $16.76$ & $17/17$\
& **AnyVO (batch)** & & & & $7.38$ & $5.09$ & $17/17$ & $12.89$ & $12.00$ & $2/2$ & $4.90$ & $3.97$ & $4/4$ & $37.66$ & $16.35$ & $17/17$\
& FoundationVIO$^{\dagger}$ & & & & $7.97$ & $6.03$ & $17/17$ & $9.92$ & $8.07$ & $2/2$ & $4.12$ & $3.60$ & $4/4$ & $52.80$ & $25.02$ & $17/17$\
& MASt3R-Fusion & & & & $135.71^{*}$ & $74.18^{*}$ & $6/17$ & $2.96$ & $2.33$ & $2/2$ & $1.53^{*}$ & $1.34^{*}$ & $2/4$ & $8.79$ & $4.88$ & $17/17$\
& **AnyVIO (batch)** & & & & $4.94$ & $4.65$ & $17/17$ & $6.34$ & $5.89$ & $2/2$ & $3.29$ & $2.60$ & $4/4$ & $31.98$ & $4.26$ & $17/17$\

$*$ excludes failures; $\times$ no successful segment; – is inapplicable or no eligible pairs; $\dagger$ uses finetuned AnyVIO/AnyVO frontend; $^\ddagger$ is a held-out dataset.

@c@l\|cc\|cc\|cc\|cc\|cc\|cc\[code-before= \] **Method** & **Opt.** & **IMU** & **GrandTour** & **Oxford Spires** & **ADT** & **ScaRF$^\ddagger$** & **OpenLORIS$^\ddagger$**\
& & & & **Trans.** & **Rot.** & **Trans.** & **Rot.** & **Trans.** & **Rot.** & **Trans.** & **Rot.** & **Trans.** & **Rot.**\
\[(---)/2\] Incremental / streaming & ORB-SLAM3 (VO) & & & – & $0.26^{*}$ & $\times$ & $\times$ & – & $0.32^{*}$ & – & $0.26^{*}$ & – & $0.74^{*}$\
& cuVSLAM (VO) & & & – & $0.23^{*}$ & $\times$ & $\times$ & – & $0.47^{*}$ & – & $0.36^{*}$ & – & $0.86^{*}$\
& HorizonStream & & & $0.41$ & $0.64$ & $0.11$ & $0.50$ & $0.03$ & $0.47$ & $0.10$ & $0.93$ & $0.05$ & $0.82$\
& LingBot-Map & & & – & $1.31$ & – & $4.19$ & – & $0.33$ & – & $2.87$ & – & $0.67$\
& STream3R & & & – & $14.89$ & – & $16.76$ & – & $1.38$ & – & $33.36$ & – & $12.09$\
& ABot & & & – & $0.38$ & – & $0.42$ & – & $0.41$ & – & $0.53$ & – & $0.67$\
& **AnyVO (stream)** & & & $0.08$ & $0.32$ & $0.11$ & $0.27$ & $0.01$ & $0.25$ & $0.09$ & $0.71$ & $0.09$ & $1.36$\
& ORB-SLAM3 (VIO) & & & $0.56^{*}$ & $0.26^{*}$ & $0.06^{*}$ & $0.12^{*}$ & $0.22^{*}$ & $1.71^{*}$ & $0.03$ & $0.20$ & $\times$ & $\times$\
& BotVIO & & & $0.43$ & $2.90$ & $1.07$ & $7.47$ & $0.51^{*}$ & $13.45^{*}$ & $0.50$ & $13.45$ & $0.13$ & $4.11$\
& **AnyVIO (stream)** & & & $0.08$ & $0.26$ & $0.11$ & $0.11$ & $0.01$ & $0.19$ & $0.09$ & $0.24$ & $0.09$ & $0.45$\
\[(---)/2\] Batch / submap & VGGT-SLAM2$^{\dagger}$ & & & $0.09$ & $0.58$ & $0.17$ & $0.78$ & $0.01$ & $0.25$ & $0.09$ & $1.17$ & $0.12$ & $0.77$\
& MapAnything & & & $0.23$ & $0.58$ & $0.18$ & $0.46$ & $0.03$ & $0.47$ & $0.17$ & $1.14$ & $0.06$ & $0.91$\
& VGGT-$\Omega$ & & & – & $0.35$ & – & $0.25$ & – & $0.27$ & – & $0.56$ & – & $0.51$\
& **AnyVO (batch)** & & & $0.10$ & $0.26$ & $0.09$ & $0.18$ & $0.01$ & $0.21$ & $0.08$ & $0.40$ & $0.12$ & $0.79$\
& MASt3R-Fusion & & & $0.17$ & $0.29$ & $0.16$ & $0.19$ & $0.10^{*}$ & $0.21^{*}$ & $0.06$ & $0.26$ & $0.52^{*}$ & $0.73^{*}$\
& FoundationVIO$^{\dagger}$ & & & $0.13$ & $0.26$ & $0.07$ & $0.11$ & $0.02$ & $0.18$ & $0.03$ & $0.19$ & $0.07$ & $0.46$\
& **AnyVIO (batch)** & & & $0.08$ & $0.25$ & $0.10$ & $0.12$ & $0.01$ & $0.19$ & $0.08$ & $0.22$ & $0.11$ & $0.43$\

$*$: failures excluded; $\times$: no completed segment; –: scale-ambiguous translation or no eligible pairs; $\dagger$: uses finetuned AnyVIO/AnyVO frontend; $^\ddagger$: held-out dataset excluded from training.

ll\|ccc\|ccc\|ccc\|ccc\|ccc\|ccc\[ code-before = \] **Method** & **IMU** & **Opt.** & **Metric** & **GrandTour** & **Oxford Spires** & **ADT** & **ScaRF$^\ddagger$** & **OpenLORIS$^\ddagger$**\
& & & & & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A** & **SE(3)** & **Sim(3)** & **C/A**\
Incremental / streaming & ORB-SLAM3 (VO) & & & & – & $1.47^{*}$ & $2/8$ & – & $\times$ & $0/3$ & – & $0.04^{*}$ & $11/16$ & – & $1.36^{*}$ & $2/3$ & – & $0.03^{*}$ & $4/5$\
& cuVSLAM (VO) & & & & – & $3.57^{*}$ & $4/8$ & – & $\times$ & $0/3$ & – & $0.12^{*}$ & $10/16$ & – & $1.62^{*}$ & $1/3$ & – & $0.04^{*}$ & $4/5$\
& HorizonStream & & & & $16.67$ & $5.47$ & $8/8$ & $13.83$ & $13.08$ & $3/3$ & $0.23$ & $0.16$ & $16/16$ & $0.99$ & $0.99$ & $3/3$ & $0.16$ & $0.06$ & $5/5$\
& LingBot-Map & & & & – & $2.45$ & $8/8$ & – & $10.83$ & $3/3$ & – & $0.03$ & $16/16$ & – & $1.46$ & $3/3$ & – & $0.04$ & $5/5$\
& STream3R & & & & – & $16.16$ & $8/8$ & – & $34.51$ & $3/3$ & – & $0.12$ & $16/16$ & – & $5.34$ & $3/3$ & – & $0.64$ & $5/5$\
& ABot & & & & – & $2.49$ & $8/8$ & – & $5.69$ & $3/3$ & – & $0.17$ & $16/16$ & – & $0.52$ & $3/3$ & – & $0.06$ & $5/5$\
& **AnyVO (stream)** & & & & $2.38$ & $1.73$ & $8/8$ & $2.67$ & $2.04$ & $3/3$ & $0.06$ & $0.06$ & $16/16$ & $0.95$ & $0.83$ & $3/3$ & $0.23$ & $0.15$ & $5/5$\
& ORB-SLAM3 (VIO) & & & & $28.49^{*}$ & $10.27^{*}$ & $2/8$ & $3.26^{*}$ & $1.99^{*}$ & $1/3$ & $0.57^{*}$ & $0.26^{*}$ & $1/16$ & $0.30$ & $0.23$ & $3/3$ & $\times$ & $\times$ & $0/5$\
& BotVIO & & & & $15.79$ & $14.79$ & $8/8$ & $28.19$ & $25.55$ & $3/3$ & $5.46^{*}$ & $0.21^{*}$ & $1/16$ & $6.32$ & $4.79$ & $3/3$ & $0.55$ & $0.33$ & $5/5$\
& **AnyVIO (stream)** & & & & $2.13$ & $1.55$ & $8/8$ & $2.45$ & $1.82$ & $3/3$ & $0.05$ & $0.05$ & $16/16$ & $0.85$ & $0.69$ & $3/3$ & $0.22$ & $0.15$ & $5/5$\
Batch / submap & VGGT-SLAM2$^\dagger$ & & & & $2.96$ & $1.81$ & $8/8$ & $4.31$ & $3.42$ & $3/3$ & $0.04$ & $0.04$ & $16/16$ & $0.74$ & $0.66$ & $3/3$ & $0.40$ & $0.11$ & $5/5$\
& MapAnything & & & & $8.89$ & $3.79$ & $8/8$ & $6.39$ & $5.85$ & $3/3$ & $0.13$ & $0.10$ & $16/16$ & $1.56$ & $1.01$ & $3/3$ & $0.14$ & $0.08$ & $5/5$\
& VGGT-Omega & & & & – & $5.54$ & $8/8$ & – & $14.08$ & $3/3$ & – & $0.06$ & $16/16$ & – & $1.35$ & $3/3$ & – & $0.12$ & $5/5$\
& **AnyVO (batch)** & & & & $3.06$ & $1.68$ & $8/8$ & $2.85$ & $2.26$ & $3/3$ & $0.05$ & $0.04$ & $16/16$ & $0.71$ & $0.57$ & $3/3$ & $0.40$ & $0.11$ & $5/5$\
& FoundationVIO$^\dagger$ & & & & $5.84$ & $3.41$ & $8/8$ & $2.17$ & $1.90$ & $3/3$ & $0.07$ & $0.06$ & $16/16$ & $0.35$ & $0.35$ & $3/3$ & $0.17$ & $0.11$ & $5/5$\
& MASt3R-Fusion & & & & $1.72$ & $1.60$ & $8/8$ & $1.76$ & $1.75$ & $3/3$ & $0.17^{*}$ & $0.13^{*}$ & $10/16$ & $0.25$ & $0.23$ & $3/3$ & $1.28^{*}$ & $1.25^{*}$ & $1/5$\
& **AnyVIO (batch)** & & & & $2.30$ & $1.67$ & $8/8$ & $2.44$ & $1.90$ & $3/3$ & $0.05$ & $0.04$ & $16/16$ & $0.57$ & $0.49$ & $3/3$ & $0.38$ & $0.12$ & $5/5$\

$*$ excludes failures; $\times$ no successful segment; – is inapplicable or no eligible pairs; $\dagger$ uses finetuned AnyVIO/AnyVO frontend; $^\ddagger$ is held-out dataset.

## 4.2 Baselines

Baselines are grouped along the two axes used in our tables: streaming or batch processing, and visual-only (VO) or visual-inertial (VIO) input. All methods run with a monocular camera and with loop closures (LC) disabled.

**Streaming.** We compare AnyVO to the classical geometric methods ORB-SLAM3 \[16\] and cuVSLAM \[33\], and also evaluate it against the learned methods HorizonStream \[19\], LingBot-Map \[17\], STream3R \[35\], and ABot \[30\]. In the VIO setting, we evaluate AnyVIO against BotVIO \[63\], a lightweight self-supervised VIO that fuses visual and inertial features with cross-attention.

**Batch.** When using bidirectional multi-view attention on batches of images, we compare AnyVO with VGGT-SLAM2 \[41\], MapAnything \[32\], and VGGT-$\Omega$ \[60\], with odometry stitched as described in Sec. 3. With the IMU, we compare AnyVIO to MASt3R-Fusion \[72\] and FoundationVIO \[50\], which solve factor-graph optimization problems with Sim(3) and IMU pre-integration factors. For VGGT-SLAM2 and FoundationVIO, we use the AnyVO frontend for fair comparisons. In FoundationVIO, we changed the linear solver in iSAM2 \[31\] from the default Cholesky factorization to QR decomposition, which is necessary for the method to complete the longer driving sequences.

**Metrics.** We compute the mean relative pose error (RPE) over 100 m intervals for driving datasets, and 1 s intervals for indoor and walking datasets, and report an absolute position error (APE) under SE(3) and Sim(3) alignments using `EVO` \[29\]. We average each metric over the completed segments of a recording, and then over the recordings of a dataset. A segment is completed if the method initializes within the first half of the segment, leaves no gap longer than 2 s without a pose estimate, reaches an APE no greater than the length of the reference path, and returns a pose for at least 95% of its frames.

![](images/ea60148746a00d60fc7a914418744514167ae0528d309c2a2e177187f0bde6da.webp)

Figure 5: **Qualitative comparison.** Single odometry sequences from ScaRF [69] (top) and KITTI-360 [9] (bottom). AnyVIO has the lowest error at the end of both sequences.

## 4.3 Driving Evaluations

Table 3 and Table 2 report results on the driving datasets. Among streaming methods, AnyVIO has the lowest SE(3) APE and translational RPE on every dataset and completes every segment, whereas ORB-SLAM3 \[10\] and cuVSLAM \[33\] fail on most RaceDataset segments and on all of KITTI-360 \[9\], as seen in Fig. 5. Without the IMU, AnyVO is the most accurate metric streaming VO. After Sim(3) alignment, it is more accurate than the non-metric ABot \[30\] on RaceDataset and TartanDrive 2 \[52\] and less accurate on the two KITTI datasets; ABot’s training data includes the Virtual KITTI \[15\] scenes, which ours does not. The IMU lowers the APE and RPE on every dataset, mainly by reducing rotational drift. With KITTI Odometry \[27\] \[8\], which is not used for training, a large gap remains between SE(3) and Sim(3) APE, so the metric scale transfers only partly to unseen data.

In the batch setting, AnyVIO has a lower APE on every dataset than VGGT-SLAM2 \[41\] and FoundationVIO \[50\], which use the same frontend. The optimization-based VIO methods keep a lower RPE on the two KITTI datasets, and MASt3R-Fusion \[72\] also a lower SE(3) APE there, but it completes only 6 of 17 RaceDataset segments and its cost grows over time (Table 6), whereas AnyVIO uses only forward passes. For AnyVIO, batch processing with bidirectional attention is generally more accurate than the equivalent streaming model, but the difference is marginal both for VO and VIO.

## 4.4 Indoor and Walking Evaluations

Table 5 and Table 4 report results on the indoor and walking datasets. In non-driving environments, we observe that classical methods are quite accurate where they finish, but might fail to complete many segments: ORB-SLAM3 and cuVSLAM each complete 19 of 35 segments and none on Oxford Spires, whereas AnyVIO completes all of them.

Among streaming methods, AnyVIO has the lowest SE(3) APE on four of the five datasets, with the widest margins on the large-scale walking datasets GrandTour and Oxford Spires. It does poorly on OpenLORIS, which is not used for training: there, HorizonStream has a lower SE(3) APE, and LingBot-Map, ABot, and HorizonStream a lower Sim(3) APE. As in driving, the IMU leaves the translational RPE unchanged and lowers the rotational RPE on every dataset, giving a small but consistent reduction in APE.

In the batch setting, as in driving, the optimization in VGGT-SLAM2 without loop closures brings no significant gain over AnyVO with the same frontend: the two are close in SE(3) APE on every dataset except Oxford Spires. Furthermore, AnyVIO has a lower SE(3) APE on Oxford Spires, ScaRF, and OpenLORIS, and a higher one on GrandTour and ADT. While MASt3R-Fusion has the lowest SE(3) APE on GrandTour, Oxford Spires, and ScaRF, it only completes 10 of 16 ADT segments and 1 of 5 OpenLORIS segments. Ultimately, the batched cross-attention version of AnyVIO gives no consistent gain over streaming.

## 4.5 Runtime Performance

c\|cc\|cc\|cc\[ code-before = \] & **FoundationVIO** & **AnyVIO** & **AnyVIO$^\dagger$**\
**Frames** & **Time (s)** & **FPS** & **Time (s)** & **FPS** & **Time (s)** & **FPS**\
& 39.15 & 8.07 & 27.90 & 11.33 & 17.67 & 17.88\
1,999 & 587.32 & 3.40 & 176.24 & 11.34 & 113.35 & 17.64\
4,798 & 5 480.39 & 0.88 & 420.91 & 11.40 & 273.66 & 17.53\

$\dagger$: Cuda graph optimization enabled.

r0.5

cl\|cc\[ code-before = \] **Method** & **FPS** & **Delay**\

Incremental / streaming &ORB-SLAM3 & 37.2 & 28\
&cuVSLAM & 80.2 & 15\
&HorizonStream & 12.4 & 82\
&LingBot-Map & 14.7 & 62\
&STream3R & 13.1 & 78\
&ABot & 12.5 & 78\
&**AnyVO (stream)** & 13.1 & 76\
&**AnyVO$^{\dagger}$ (stream)** & 22.8 & 42\
&BotVIO & 112.5 & 9\
&**AnyVIO (stream)** & 9.8 & 237\
&**AnyVIO$^{\dagger}$ (stream)** & 14.5 & 70\

Batch / submap &VGGT-SLAM2 & 12.3 & $2044$\
&MapAnything & 23.2 & $1348$\
&VGGT-$\Omega$ & 34.2 & $1141$\
&**AnyVO (batch)** & 31.9 & $1172$\
&MASt3R-Fusion & 11.0 & 1980\
&FoundationVIO & 8.5 & $4079$\
&**AnyVIO (batch)** & 18.9 & 1482\

$\dagger$: Cuda graph optimization enabled.

AnyVIO fuses images and inertial measurements in a single forward pass with bounded memory and compute. We demonstrate this by measuring *throughout* as the number of frames processed per second of wall time (FPS), excluding I/O, model loading, and model warm-up, and *pose delay* as the average time from when an image is acquired to when the system publishes its camera pose. Table 6 shows this on a KITTI-360 drive. AnyVIO’s throughput stays constant, both without and with CUDA graphs \[28\]. FoundationVIO, whose factor graph grows with the sequence length, falls from 8.1 to 0.9 FPS and needs 91 minutes for this 8-minute recording, 20 times longer than AnyVIO$^\dagger$. In Table 7, AnyVIO has a throughput of 14.5 FPS and a delay of 70 ms, only 28 ms later than AnyVO. While BotVIO is the fastest VIO method, its translational RPE on driving is above 65% (Table 2). AnyVIO is metric, accurate, within a real-time budget, and with no optimizer to tune.

l\|rrrr\[ code-before = \] & **APE (m)** & **RPE / 100 m**\
**Variant** & **SE(3)** & **Sim(3)** & **Trans. (%)** & **Rot. ($^\circ$)**\
Fine-tuned VO & 11.19 & 8.13 & 5.48 & 6.77\
+ Fusion Head w/o IMU & 11.12 & 7.93 & 5.40 & 6.32\
+ IMU fusion & 5.86 & 3.48 & 4.55 & 2.61\

## 4.6 Ablations

In Tab. 9, AnyVIO’s fusion head performs better with IMU inputs than without them and than the vision-only variant. Additional method ablations are in the supplementaries.

## 4.7 Hardware results

Next, we demonstrate AnyVIO on real hardware in the `tarmac` and `offroad` racing settings of the RaceDataset(Fig. 4). The `tarmac` vehicle runs inference on an onboard 4070 Ti S GPU, and the `offroad` vehicle uses an onboard L4 GPU. Both cars use a version of AnyVIO with a causal visual frontend fine-tuned on a subset of RaceDataset without Cuda graph optimization. The results in Table 10 are grouped in nominal and out-of-distribution deployments, and the numbers are computed in real time on the vehicles. Additional experiments and details are in the supplementaries, and the video attachment includes live visualizations.

**Nominal Conditions.** In these experiments, the scene is visually similar to the training data, and both lighting and visibility are good. The ordering is as expected: AnyVIO is more accurate than AnyVO, which is far more accurate than the IMU model alone (SE(3) APE above 100 m). On `tarmac`, the IMU lowers the translational RPE from 6.57% to 4.35% and the SE(3) APE from 29.98 to 17.03 m. On `offroad`, AnyVIO reaches an SE(3) APE of 3.76 m.

**Out-of-Distribution Robustness Tests.** To control for overfitting and analyze robustness, we conduct a series of experiments in settings that are OOD by design: “`tarmac`, dark” is tested in poor lighting that differs significantly from training; “`tarmac`, reverse” involves driving the track in the reverse (CW) direction with good visibility; and “`offroad`, dusty” has poor visibility and significant glare.

In poor lighting (see Fig. 4), the odometry errors match those in broad daylight. In the reverse direction, the IMU helps less: the SE(3) APE of AnyVIO increases to 26.71 m, close to that of AnyVO(27.52 m), although the RPE remains lower. In heavy dust, AnyVIO keeps an SE(3) APE of 6.72 m, against 10.53 m without the IMU, and an RPE below that of daylight track driving (Table 10 and Fig. 6).

@lcc\|cccc\|cccc@ & & & **AnyVO** & **AnyVIO**\
& & & RPE & APE & RPE & APE\
**Condition** & $v$ & $\beta$ & Tr. & Rot. & SE(3) & Sim(3) & Tr. & Rot. & SE(3) & Sim(3)\
`tarmac`$^\S$, nominal & 38 & 10$^{\circ}$ & 6.57 & 1.43 & 29.98 & 17.82 & 4.35 & 1.14 & 17.03 & 11.37\
`offroad`, nominal & 23 & 38$^{\circ}$ & 3.57 & 1.54 & 6.17 & 5.60 & 2.77 & 0.85 & 3.76 & 3.06\
`tarmac`, dark$^\S$ & 39 & 5$^{\circ}$ & 5.55 & 1.39 & 27.97 & 16.05 & 3.78 & 1.15 & 15.88 & 12.15\
`tarmac`, reverse & 32 & 4$^{\circ}$ & 6.08 & 1.51 & 27.52 & 18.56 & 4.90 & 1.21 & 26.71 & 16.62\
`offroad`, dusty & 26 & 54$^{\circ}$ & 4.12 & 1.68 & 10.53 & 10.38 & 3.22 & 1.04 & 6.72 & 6.06\

$\S$: mean of two runs. Sideslip is defined as $\beta = \arctan(v_y^B/v_x^B)$ with velocities expressed in a vehicle-fixed frame. See e.g., \[22\].

Figure 6: **Out-of-distribution results from on-board inference.** SE(3) aligned trajectories in the dusty `offroad` experiment.

# 5 Conclusion

We propose AnyVIO, the first feed-forward visual-inertial streaming method, which combines a foundation model for 3D reconstruction and a foundation model for inertial sensing. AnyVIO adapts a non-metric 3D foundation model to causal, incremental inference with bounded memory, and learned metric scale. The two motion estimates are fused according to their predicted reliability, so the cost per frame is constant and every pose is published 70 ms after receiving the corresponding image. Across driving, indoor, and walking datasets, the inertial model improves accuracy over the visual model alone. These results support our hypothesis that foundation models for vision and inertial sensing can be combined without a geometric backend to yield robust metric odometry in challenging real-world environments.

**Limitations.** AnyVIO has no loop closure or global refinement, and batch methods therefore remain more accurate on several datasets. While the model runs on datasets not seen in training without modification, its metric scale is less accurate there than on the training domains. The cost of the inertial model also depends on the IMU stream, which can lower the frame rate. Finally, similar to other VIOs, AnyVIO requires the camera-IMU extrinsic calibration.

# Acknowledgement

The Authors acknowledge John Subosits for helpful feedback on the manuscript and its presentation. We also thank Geoff Budd, Phung Ngyen, Michael Thompson, Steven Goldine, and Kazunori Nimura for thir support and work on the hardware platforms used in data collection and experimentation.

# LLM Usage Statement

Claude is used for code prototyping, refactoring, and running experiments. ChatGPT is used to fix syntax and grammar errors of the main text.

## References

[1] Ross Girshick. Fast r-cnn. In *Proceedings of the 2015 IEEE International Conference on Computer Vision (ICCV)*, ICCV ’15, page 1440–1448, USA, 2015. IEEE Computer Society.

[2] Xiaqing Pan, Nicholas Charron, Yongqian Yang, Scott Peters, Thomas Whelan, Chen Kong, Omkar Parkhi, Richard Newcombe, and Yuheng Carl Ren. . In *2023 IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 20076–20086, Los Alamitos, CA, USA, October 2023. IEEE Computer Society.

[3] Wenxin Liu, David Caruso, Eddy Ilg, Jing Dong, Anastasios I. Mourikis, Kostas Daniilidis, Vijay Kumar, and Jakob Engel. Tlio: Tight learned inertial odometry. , 5(4):5653–5660, 2020.

[4] Michael Bloesch, Sammy Omari, Marco Hutter, and Roland Siegwart. Robust visual inertial odometry using a direct EKF-based approach. In *IEEE/RSJ Intelligent Robots and Systems (IROS)*, pages 298–304, 2015.

[5] Ronald Clark, Sen Wang, Hongkai Wen, Andrew Markham, and Niki Trigoni. Vinet: Visual-inertial odometry as a sequence-to-sequence learning problem. , 31(1), Feb. 2017.

[6] Holger Caesar, Varun Bankiti, Alex H. Lang, Sourabh Vora, Venice Erin Liong, Qiang Xu, Anush Krishnan, Yu Pan, Giancarlo Baldan, and Oscar Beijbom. nuscenes: A multimodal dataset for autonomous driving. , abs/1903.11027, 2019.

[7] Christian Forster, Luca Carlone, Frank Dellaert, and Davide Scaramuzza. On-manifold preintegration for real-time visual–inertial odometry. , 33(1):1–21, 2017.

[8] Andreas Geiger, Philip Lenz, and Raquel Urtasun. Are we ready for autonomous driving? the kitti vision benchmark suite. In *Conference on Computer Vision and Pattern Recognition (CVPR)*, 2012.

[9] Yiyi Liao, Jun Xie, and Andreas Geiger. -360: A novel dataset and benchmarks for urban scene understanding in 2d and 3d. , 2022.

[10] Carlos Campos, Richard Elvira, Juan J. Gómez Rodríguez, Jose M. M. Montiel, and Juan D. Tardós. : An accurate open-source library for visual, visual-inertial and multi-map SLAM. <https://github.com/UZ-SLAMLab/ORB_SLAM3>, 2020.

[11] Antoni Rosinol, Marcus Abate, Yun Chang, and Luca Carlone. Kimera: an open-source library for real-time metric-semantic localization and mapping. In *IEEE International Conference on Robotics and Automation (ICRA)*, pages 1689–1696, 2020.

[12] Tong Qin, Shaozu Cao, Jie Pan, Peiliang Li, and Shaojie Shen. : An optimization-based multi-sensor state estimator. <https://github.com/HKUST-Aerial-Robotics/VINS-Fusion>, 2019.

[13] Tong Qin, Peiliang Li, and Shaojie Shen. : A robust and versatile monocular visual-inertial state estimator. <https://github.com/HKUST-Aerial-Robotics/VINS-Mono>, 2018.

[14] Michael Bloesch, Michael Burri, Sammy Omari, Marco Hutter, and Roland Siegwart. Iterated extended Kalman filter based visual-inertial odometry using direct photometric feedback. , 36(10):1053–1072, 2017.

[15] Yohann Cabon, Naila Murray, and Martin Humenberger. Virtual kitti 2, 2020.

[16] Carlos Campos, Richard Elvira, Juan J Gómez Rodrı́guez, José MM Montiel, and Juan D Tardós. Orb-slam3: An accurate open-source library for visual, visual–inertial, and multimap slam. , 37(6):1874–1890, 2021.

[17] Lin-Zhuo Chen, Jian Gao, Shangzhan Zhang, Yihang Chen, Ka Leong Cheng, Yipengjing Sun, Liangxiao Hu, Nan Xue, Xing Zhu, Yujun Shen, Yao Yao, and Yinghao Xu. Lingbot-map: Geometric context transformer for streaming 3d reconstruction, 2026.

[18] Xingyu Chen, Yue Chen, Yuliang Xiu, Andreas Geiger, and Anpei Chen. Ttt3r: 3d reconstruction as test-time training. In *International Conference on Learning Representations*, volume 2026, pages 50694–50718, 2026.

[19] Chong Cheng, Peilin Tao, Nanjie Yao, Guanzhi Ding, Xianda Chen, Yuansen Du, Xiaoyang Guo, Wei Yin, Weiqiang Ren, Qian Zhang, Zhengqing Chen, and Hao Wang. Horizonstream: Long-horizon attention for streaming 3d reconstruction, 2026.

[20] Chong Cheng, Xianda Chen, Tao Xie, Wei Yin, Weiqiang Ren, Qian Zhang, Xiaoyang Guo, and Hao Wang. Longstream: Long-sequence streaming autoregressive visual geometry. , 2026.

[21] Haotong Lin, Sili Chen, Jun Hao Liew, Donny Y. Chen, Zhenyu Li, Guang Shi, Jiashi Feng, and Bingyi Kang. Depth anything 3: Recovering the visual space from any views. , 2025.

[22] Franck Djeumou, Thomas Jonathan Lew, Nan Ding, Michael Thompson, Makoto Suminaka, Marcus Greiff, and John Subosits. One model to drift them all: Physics-informed conditional diffusion model for driving at the limits. In *8th Annual Conference on Robot Learning*, 2024.

[23] Jia Deng Zachary Teed, Lahav Lipson. . <https://github.com/princeton-vl/DPVO>, 2025.

[24] Jia Deng Zachary Teed. . <https://github.com/princeton-vl/droid-slam>, 2025.

[25] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d vision made easy. In *CVPR*, 2024.

[26] Jonas Frey, Turcan Tuna, Frank Fu, Katharine Patterson, Tianao Xu, Maurice Fallon, Cesar Cadena, and Marco Hutter. Grandtour: A legged robotics dataset in the wild for multi-modal perception and state estimation. , 2026.

[27] Andreas Geiger, Philip Lenz, Christoph Stiller, and Raquel Urtasun. Vision meets robotics: The KITTI dataset. , 32(11):1231–1237, 2013.

[28] Alan Gray. Getting started with CUDA graphs, 2019. NVIDIA Technical Blog.

[29] Michael Grupp. evo: Python package for the evaluation of odometry and slam. <https://github.com/MichaelGrupp/evo>, 2017.

[30] Jiarong Han, Jincheng Xiong, Yuzhou Liu, Linzhe Shi, Changjie Wu, Ning Guo, Mu Xu, Hang Zhang, and Ming Qian. Revisiting local context for long-horizon streaming 3d reconstruction. , 2026.

[31] Michael Kaess, Hordur Johannsson, Richard Roberts, Viorela Ila, John J Leonard, and Frank Dellaert. isam2: Incremental smoothing and mapping using the bayes tree. , 31(2):216–235, 2012.

[32] Nikhil Keetha, Norman Müller, Johannes Schönberger, Lorenzo Porzi, Yuchen Zhang, Tobias Fischer, Arno Knapitsch, Duncan Zauss, Ethan Weber, Nelson Antunes, Jonathon Luiten, Manuel Lopez-Antequera, Samuel Rota Bulò, Christian Richardt, Deva Ramanan, Sebastian Scherer, and Peter Kontschieder. Mapanything: Universal feed-forward metric 3d reconstruction, 2026.

[33] Alexander Korovko, Dmitry Slepichev, Alexander Efitorov, Aigul Dzhumamuratova, Viktor Kuznetsov, Hesam Rabeti, Joydeep Biswas, and Soha Pouya. cuvslam: Cuda accelerated visual odometry and mapping. , 2025.

[34] Yunus Bilge Kurt, Ahmet Akman, and Aydın Alatan. Causal transformer for fusion and pose estimation in deep visual inertial odometry. , 2024.

[35] Yushi Lan, Yihang Luo, Fangzhou Hong, Shangchen Zhou, Honghua Chen, Zhaoyang Lyu, Shuai Yang, Bo Dai, Chen Change Loy, and Xingang Pan. Stream3r: Scalable sequential 3d reconstruction with causal transformer, 2025.

[36] Inha Lee, Dongjae Jeong, Junhee Lee, and Kyungdon Joo. Unisim-slam: Feed-forward slam with unified sim (3) optimization. In *European Conference on Computer Vision*, pages 20–38. Springer, 2026.

[37] Vincent Leroy, Yohann Cabon, and Jérôme Revaud. Grounding image matching in 3d with mast3r. In *European conference on computer vision*, pages 71–91. Springer, 2024.

[38] Mingyang Li and Anastasios I Mourikis. High-precision, consistent EKF-based visual-inertial odometry. , 32(6):690–711, 2013.

[39] Ernesto Lozano, Alberto Jaenal, and Javier Civera. Vi3: Grounding pretrained 3d foundation models with inertial cues, 2026.

[40] Dominic Maggio, Hyungtae Lim, and Luca Carlone. : Dense slam optimized on the $sl(4)$ manifold. In *NeurIPS*, 2025.

[41] Dominic Maggio and Luca Carlone. 2.0: Real time dense feed-forward scene reconstruction. In *Proc. Robotics: Science and Systems*, 2026.

[42] Riku Murai, Eric Dexheimer, and Andrew J Davison. Mast3r-slam: Real-time dense slam with 3d reconstruction priors. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 16695–16705. IEEE, 2025.

[43] Lingni Ma, Yuting Ye, Fangzhou Hong, Vladimir Guzov, Yifeng Jiang, Rowan Postyeni, Luis Pesqueira, Alexander Gamino, Vijay Baiyya, Hyo Jin Kim, Kevin Bailey, David Soriano Fosas, C. Karen Liu, Ziwei Liu, Jakob Engel, Renzo De Nardi, and Richard Newcombe. Nymeria: A massive collection of multimodal egocentric daily motion in the wild. In *the 18th European Conference on Computer Vision (ECCV)*, 2024.

[44] Daniel DeTone, Federica Bogo, Eric-Tuan Le, Duncan Frost, Julian Straub, Yawar Siddiqui, Yuting Ye, Jakob Engel, Richard Newcombe, and Lingni Ma. Nymeriaplus: Enriching nymeria dataset with additional annotations and data, 2026.

[45] Stefan Leutenegger, Simon Lynen, Michael Bosse, Roland Siegwart, and Paul Timothy Furgale. . <https://github.com/ethz-mrl/okvis2>, 2022.

[46] Youqi Pan, Wugen Zhou, Yingdian Cao, and Hongbin Zha. Adaptive vio: Deep visual-inertial odometry with online continual learning. In *2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 18019–18028. IEEE, 2024.

[47] Xiongfeng Peng, Zhihua Liu, Weiming Li, Ping Tan, Soon Yong Cho, and Qiang Wang. Dvi-slam: A dual visual inertial slam network. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 12020–12026. IEEE, 2024.

[48] Yuheng Qiu, Can Xu, Yutian Chen, Shibo Zhao, Junyi Geng, and Sebastian Scherer. Airio: Learning inertial odometry with enhanced imu feature observability. , 10(9):9368–9375, 2025.

[49] Yuheng Qiu, Yutian Chen, Carlton Cort, Weison Huang, Shibo Zhao, Pieter Abbeel, Rocky Duan, Koushil Sreenath, C. Karen Liu, Carmelo Sferrazza, Junyi Geng, Sebastian Scherer, and Guanya Shi. Self-supervised inertial odometry. , 2026.

[50] Jin Rhee, Yuhao Zhang, Frank Dellaert, and Maurice Fallon. Foundationvio: Enforcing metric scale in feed-forward visual-inertial odometry, 2026.

[51] Xuesong Shi, Dongjiang Li, Pengpeng Zhao, Qinbin Tian, Yuxin Tian, Qiwei Long, Chunhao Zhu, Jingwei Song, Fei Qiao, Le Song, Yangquan Guo, Zhigang Wang, Yimin Zhang, Baoxing Qin, Wei Yang, Fangshi Wang, Rosa H. M. Chan, and Qi She. Are we ready for service robots? the OpenLORIS-Scene datasets for lifelong SLAM. In *2020 International Conference on Robotics and Automation (ICRA)*, pages 3139–3145, 2020.

[52] Matthew Sivaprakasam, Parv Maheshwari, Mateo Guaman Castro, Samuel Triest, Micah Nye, Steve Willits, Andrew Saba, Wenshan Wang, and Sebastian Scherer. Tartandrive 2.0: More modalities and better infrastructure to further self-supervised learning research in off-road driving tasks. In *2024 IEEE International Conference on Robotics and Automation (ICRA)*, pages 12606–12606. IEEE, 2024.

[53] Yifu Tao, Miguel Ángel Muñoz-Bañón, Lintong Zhang, Jiahao Wang, Lanke Frank Tarimo Fu, and Maurice Fallon. The oxford spires dataset: Benchmarking large-scale lidar-visual localisation, reconstruction and radiance field methods. , 2025.

[54] Dominic Maggio, Hyungtae Lim, and Luca Carlone. . <https://github.com/MIT-SPARK/VGGT-SLAM>, 2026.

[55] Hengyi Wang and Lourdes Agapito. 3d reconstruction with spatial memory. In *2025 International Conference on 3D Vision (3DV)*, pages 78–89. IEEE, 2025.

[56] Qianqian Wang, Yifei Zhang, Aleksander Holynski, Alexei A Efros, and Angjoo Kanazawa. Continuous 3d perception model with persistent state. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 10510–10522. IEEE, 2025.

[57] Yifan Wang, Jianjun Zhou, Haoyi Zhu, Wenzheng Chang, Yang Zhou, Zizun Li, Junyi Chen, Jiangmiao Pang, Chunhua Shen, and Tong He. $\pi^3$: Permutation-equivariant visual geometry learning. , 2025.

[58] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. Vggt: Visual geometry grounded transformer. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 5294–5306. IEEE, 2025.

[59] Jianyuan Wang, Minghao Chen, Shangzhan Zhang, Nikita Karaev, Johannes Schönberger, Patrick Labatut, Piotr Bojanowski, David Novotny, Andrea Vedaldi, and Christian Rupprecht. Vggt-$\omega$. In *Conference on Computer Vision and Pattern Recognition 2026*, 2026.

[60] Jianyuan Wang, Minghao Chen, Shangzhan Zhang, Nikita Karaev, Johannes Schönberger, Patrick Labatut, Piotr Bojanowski, David Novotny, Andrea Vedaldi, and Christian Rupprecht. Vggt-$\omega$, 2026.

[61] Runze Wang, Yuxuan Song, Youcheng Cai, and Ligang Liu. Stac: Plug-and-play spatio-temporal aware cache compression for streaming 3d reconstruction. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 7567–7576, June 2026.

[62] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. : Visual Geometry Grounded Transformer. In *CVPR*, pages 5294–5306, 2025.

[63] Wenhui Wei, Yangfan Zhou, Yimin Hu, Zhi Li, Sen Wang, Xin Liu, and Jiadong Li. Botvio: A lightweight transformer-based visual–inertial odometry for robotics. , 41:3760–3778, 2025.

[64] Yuqi Wu, Wenzhao Zheng, Jie Zhou, and Jiwen Lu. Point3r: Streaming 3d reconstruction with explicit spatial pointer memory. , 38:69675–69699, 2026.

[65] Zhuang Xiong, Chen Zhang, Qingshan Xu, and Wenbing Tao. Vggt-motion: Motion-aware calibration-free monocular slam for long-range consistency. , 2026.

[66] Nan Yang, Lukas von Stumberg, Rui Wang, and Daniel Cremers. : Deep depth, deep pose and deep uncertainty for monocular visual odometry. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 1281–1292, 2020.

[67] Jie Yin, Ang Li, Tao Li, Wenxian Yu, and Danping Zou. M2dgr: A multi-sensor and multi-scenario slam dataset for ground robots. , 7(2):2266–2273, 2021.

[68] Shuai Yuan, Yantai Yang, Xiaotian Yang, Xupeng Zhang, Zhonghao Zhao, Lingming Zhang, and Zhipeng Zhang. Infinitevggt: Visual geometry grounded transformer for endless streams. , 2026.

[69] Yuhao Zhang, Yifu Tao, Frank Dellaert, and Maurice Fallon. Scarf-slam: Scale-consistent reconstruction with feed-forward models and classical visual slam. , 2026.

[70] Shibo Zhao, Sifan Zhou, Raphael Blanchard, Yuheng Qiu, Wenshan Wang, and Sebastian Scherer. Tartan imu: A light foundation model for inertial positioning in robotics. In *2025 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, pages 22520–22529. IEEE, 2025.

[71] Yuxuan Zhou, Xingxing Li, Shengyu Li, Xuanbin Wang, Shaoquan Feng, and Yuxuan Tan. Dba-fusion: Tightly integrating deep dense visual bundle adjustment with multiple sensors for large-scale localization and mapping. , 9(7):6138–6145, 2024.

[72] Yuxuan Zhou, Xingxing Li, Shengyu Li, Zhuohao Yan, Chunxi Xia, and Shaoquan Feng. Mast3r-fusion: Integrating feed-forward visual model with imu, gnss for high-functionality slam. , 2025.

[73] Dong Zhuo, Wenzhao Zheng, Jiahe Guo, Yuqi Wu, Jie Zhou, and Jiwen Lu. Streaming visual geometry transformer. In *International Conference on Learning Representations*, volume 2026, pages 88055–88072, 2026.
