---
id: tencent:worldmirror
title: WorldMirror: Universal 3D World Reconstruction with Any-Prior Prompting
source_url: https://arxiv.org/abs/2510.10726v2
source_sha256: 183f7a08fc782048c35bb57af00428c34b7325e38fc479d5dab8e64dab9a4420
arxiv_id: 2510.10726
arxiv_version: v2
arxiv_eprint_sha256: 99900a1cec7bd7c2f46f40cf584e7288521a813c37fca6af6446de149d730cf6
arxiv_main_tex: main.tex
---
# WorldMirror: Universal 3D World Reconstruction with Any-Prior Prompting

**Abstract**

We present *WorldMirror*, a unified feed-forward model for comprehensive 3D geometric prediction tasks. Unlike existing methods constrained to image-only inputs or customized for a specific task, our framework flexibly integrates diverse geometric priors, including camera poses, intrinsics, and depth maps, while simultaneously generating multiple 3D representations: dense point clouds, multi-view depth maps, camera parameters, surface normals, and 3D Gaussians. Remarkably, prior injection yields universal gains across all tasks, suggesting that input flexibility and multi-task prediction are mutually reinforcing. *WorldMirror* achieves state-of-the-art performance across diverse benchmarks from camera, point map, depth, and surface normal estimation to novel view synthesis, while maintaining the efficiency of feed-forward inference. Code and model weights are publicly available at [<span style="color: linkpink">`https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror`</span>](https://github.com/Tencent-Hunyuan/HunyuanWorld-Mirror).

# 1 Introduction

Visual geometry learning is fundamental to augmented reality, robotics, and autonomous navigation. Traditional SfM \[43\] and MVS rely on costly iterative optimization. Recently, the field has shifted toward feed-forward foundation models, with models like DUSt3R \[54\] and VGGT \[57\] demonstrating remarkable capabilities in reconstructing geometry from image pairs, videos, and multi-view inputs. Yet, compared to foundation models in other domains, these methods remain limited in scope.

Foundation models in language and 2D vision have demonstrated the power of unified architectures that handle diverse inputs and tasks within a single framework. However, no such unified model exists for 3D geometry. Current methods remain fragmented, typically assuming RGB images as the sole input and ignoring auxiliary cues such as camera intrinsics, poses, or depth measurements that are often available in practice. They also target isolated tasks such as depth estimation \[62\], point map regression \[54\], or camera pose prediction \[53\], requiring separate models for each application.

We argue that a foundation model for 3D geometry should possess two key properties: (1) accepting flexible inputs that leverage auxiliary cues when available, and (2) producing comprehensive geometric outputs within a single architecture. Recent works have explored these directions separately. Pow3R \[18\] enables prior-conditioned binocular reconstruction but outputs only point maps, while VGGT \[57\] predicts multiple geometric quantities but lacks the ability to incorporate auxiliary inputs. Unifying both properties, however, is non-trivial: flexible input conditioning must generalize across diverse auxiliary modalities without entangling with task-specific designs, while multiple outputs demand careful training strategies that become more complex with heterogeneous inputs.

To address these challenges, we introduce WorldMirror, a unified end-to-end framework that performs comprehensive 3D tasks while flexibly leveraging any available geometric modalities. Unlike existing approaches that either focus on prior injection or multi-task prediction in isolation, *WorldMirror* jointly addresses both through two core designs. The first is **Multi-modal Tokenization**, which encodes all input modalities, including images, camera intrinsics, poses, and depth maps, as tokens within a unified sequence, enabling seamless integration of any available priors without architectural modifications. All tokens are then jointly fed into the transformer backbone, allowing the model to reason over heterogeneous inputs in a unified manner. The second is **Unified Spatial Prediction**, a transformer-based architecture with unified decoder heads that handles the full spectrum of tasks from camera and depth estimation to point maps, normals, and novel view synthesis, coordinated by curriculum learning. As expected, we observe that any-modal prior injection does not merely help reconstruction, but universally boosts all output predictions. This emergent synergy highlights the advantage of unifying input flexibility and multi-task prediction within a single architecture, where shared representations enable different modalities and tasks to benefit from each other.

Extensive experiments demonstrate that *WorldMirror* achieves state-of-the-art performance across diverse benchmarks and tasks. It surpasses recent 3D reconstruction methods, such as VGGT \[57\] and $\pi^3$ \[56\] in point map and camera estimation, while outperforming StableNormal \[66\] and GeoWizard \[15\] in surface normal prediction and significantly exceeding recent method AnySplat \[20\] in novel view synthesis.

We summarize our contributions as follows: (1) We present *WorldMirror*, a unified end-to-end framework for 3D geometry that jointly addresses flexible prior conditioning and comprehensive multi-task prediction within a single model. (2) We propose Multi-modal Tokenization, which treats multiple input types including RGB images, camera intrinsics, poses, and depth as tokens, enabling seamless integration of these geometric priors without architectural modifications. (3) We introduce a Unified Spatial Prediction architecture with a decoupled sequential training that effectively coordinates multi-task training across camera poses, depth, normals, point maps, and novel view synthesis. (4) Extensive experiments demonstrate state-of-the-art performance across diverse benchmarks, outperforming recent methods in point map estimation, camera pose prediction, surface normal estimation, and novel view synthesis.

![](images/c285bf60e8c063b11abab5b3381872c3314dea81785808095d6d8e5e93401cf6.webp)

Figure 1: **Overview of *WorldMirror*.** Our framework employs *Multi-modal Tokenization* to encode all inputs (images, optional priors including intrinsics, camera poses, and depth maps) into a unified token sequence. The merged tokens are processed by a transformer backbone and decoded by *Unified Spatial Prediction* heads to produce comprehensive 3D outputs, including point maps, camera poses, depth maps, surface normals, and 3D Gaussians. To our knowledge, *WorldMirror* is the first framework to unify flexible 3D inputs with comprehensive multi-task 3D prediction in a single feed-forward model.

# 2 Related Works

**Feed-Forward 3D Reconstruction.** Feed-forward 3D reconstruction models have emerged as powerful alternatives to traditional SfM/MVS pipelines. DUSt3R \[54\] pioneers point map prediction, with subsequent works improving scalability \[63\], introducing multi-task learning \[57\], and extending to large-scale sequences \[13, 56\]. Building on these advances, *WorldMirror* unifies camera poses, depth, normals, point maps, and 3D Gaussians in a single feed-forward pass.

**3D Prior Guidance.** Traditional methods like COLMAP \[42\] leverage known camera parameters for reconstruction. Learning-based approaches explore various priors: intrinsics for monocular depth \[36\], camera trajectories for video generation \[16, 17\], and multi-modal inputs for sparse-view reconstruction \[18\]. Concurrently, MapAnything \[23\] fuses heterogeneous geometric cues with unified additive priors, while OmniVGGT \[35\] injects priors via per-layer zero-convolution adapters. WorldMirror instead mixes token concatenation (global) with selective dense additions by modality, and further predicts normals and 3D Gaussians for novel view synthesis. We study multi-modal prior injection for versatile spatial prediction under this design.

**Multi-task Learning.** Multi-task learning (MTL) for dense prediction has been extensively studied, including uncertainty-based loss weighting \[24\], task relationship modeling \[70\], and cross-task representation sharing \[74\]. While joint training succeeds in 2D settings, we find that 3DGS heads (optimizing for rendering) conflict with geometry heads (optimizing for accuracy). We address this via curriculum learning: training geometry tasks first, then the GS head with frozen geometry features.

**Generalizable Novel View Synthesis.** Novel view synthesis has advanced with NeRF \[31\] and 3D Gaussian Splatting \[25\], though these require per-scene optimization. Generalizable methods \[68, 32, 9, 33\] enable feed-forward NVS but often rely on known camera parameters or fixed view counts. Recent pose-free approaches \[65, 20\] eliminate calibration but with limitations in flexibility. We advance beyond these by enabling pose-free NVS with flexible view counts, optional prior injection, and superior rendering quality.

# 3 Method

Given $N$ multi-view images $\{{\bm{I}}_i\}_{i=1}^{N}$, our goal is to leverage any available geometric priors for unified 3D prediction. We introduce two core components: (1) *Multi-modal Tokenization* (Sec. 3.1), which encodes diverse input modalities, including camera intrinsics, poses, and depth maps, into a unified token sequence; and (2) *Unified Spatial Prediction* (Sec. 3.2), a multi-task architecture with curriculum learning that produces comprehensive geometric outputs, including point maps, camera poses, depth maps, surface normals, and 3D Gaussians. We describe each component in detail below.

## 3.1 Multi-modal Tokenization

A core challenge in leveraging geometric priors is flexible conditioning across diverse modalities without entangling with task-specific designs. Priors come in heterogeneous formats: intrinsics are compact matrices, poses are SE(3) transformations, and depths are dense per-pixel measurements. Rather than designing modality-specific fusion modules, we unify all inputs as tokens. Below, we describe tokenization for each modality, followed by merging and training strategies for inference with any available priors.

**Modality-Specific Tokenization.** *(i) Camera Pose:* Given poses $\{[{\bm{R}}_i|{\bm{t}}_i]\}_{i=1}^N$, we first normalize the scene to a unit cube via ${\bm{t}}_i^{norm} = ({\bm{t}}_i - {\bm{c}}) / \alpha$, where ${\bm{c}}$ is the scene centroid and $\alpha$ is the maximum camera-to-centroid distance, ensuring consistent numerical ranges. Each rotation ${\bm{R}}_i$ is converted to a quaternion ${\bm{q}}_i\in\mathbb{R}^{4}$, concatenated with ${\bm{t}}_i^{norm}$, and projected to a pose token ${\bm{T}}_i^{cam}\in \mathbb{R}^{1\times D}$ for each view via a two-layer MLP.

*(ii) Camera Intrinsics:* Given ${\bm{K}}_i\in\mathbb{R}^{3\times3}$, we extract the focal lengths and principal points $(f_x, f_y, c_x, c_y)$ and normalize them by the image width $W$ and height $H$. This ensures training stability across varying resolutions. The normalized 4D vector is then projected to an intrinsic token ${\bm{T}}_i^{intr}\in\mathbb{R}^{1\times D}$ via a two-layer MLP.

*(iii) Depth Map:* Unlike poses and intrinsics, depth maps are dense signals requiring a different strategy. Given ${\bm{D}}_i\in\mathbb{R}^{H\times W}$, we normalize to $[0, 1]$ and apply a patch embedding layer to produce depth tokens ${\bm{T}}_i^{depth}\in\mathbb{R}^{(H_p\times W_p)\times D}$ spatially aligned with visual tokens. Rather than concatenating, we add depth tokens directly to visual tokens, fusing appearance and geometry while preserving spatial structure.

![](images/c5a1c8b6e63db109f7ec58ad07b22920ab34cd353e211f889b8ff4d3edb2e88a.webp)

Figure 2: **Feed-Forward 3D Gaussians Predicted by *WorldMirror*  with In-The-Wild Inputs.** Besides real photos, our method generalizes well to AI-created videos spanning diverse styles.

**Flexible Token Merging.** We merge all modality tokens into a unified sequence: pose and intrinsic tokens are concatenated with image tokens ${\bm{T}}_i^{img}\in\mathbb{R}^{(H_p\times W_p)\times D}$, while depth tokens are added element-wise: $$\begin{equation}
    {\bm{T}}^{prompt}_i=[{\bm{T}}_i^{cam},~{\bm{T}}_i^{intr}, {\bm{T}}_i^{img}+{\bm{T}}_i^{depth}].
\end{equation}$$ During training, we randomly drop each of ${\bm{T}}_i^{cam}$, ${\bm{T}}_i^{intr}$, and ${\bm{T}}_i^{depth}$ independently with probability 0.5, setting the dropped tokens to zero. This enables flexible control over input modalities at inference time.

**Remark.** We treat modalities differently based on their nature. Poses and intrinsics are global properties, making concatenation natural. Depth maps, however, are spatially dense; concatenating them would double the token count and incur quadratic attention cost. Besides, the proposed design is task-agnostic: the same merged sequence feeds all prediction heads without modality-specific branches. This agnostic property also makes future extensions straightforward, as new modalities (e.g., optical flow, semantic masks) can be incorporated by simply adding corresponding tokenizers without modifying the architecture. Finally, we observe that incorporating priors effectively improves reconstruction quality, as shown in Fig. 5 and Sec. Sec. 3.2.

## 3.2 Unified Spatial Prediction

To achieve a truly unified multi-task framework, we design a comprehensive architecture that jointly predicts point maps, camera parameters, depth maps, surface normals, and 3D Gaussians within a single feed-forward pass. However, jointly optimizing these tasks poses significant challenges: the entanglement of geometry and appearance learning often limits individual task performance. To address these issues, we introduce a decoupled modeling strategy that separates geometry prediction from appearance reconstruction, along with a curriculum learning scheme that progressively balances task difficulties during training.

**Geometry Modeling.** Inspired by the architecture used in VGGT \[57\], we construct a Transformer backbone with a global–local attention mechanism and multi-head decoders for multi-task regression. The input images along with optional priors are tokenized as described in Sec. 3.1, and the resulting tokens ${\bm{T}}_i$ are fed into the backbone to extract multi-view features ${\bm{F}}_i$. These features are subsequently passed to DPT decoders \[38\] to produce dense predictions, including 3D point maps $\hat{{\bm{P}}}_i$, multi-view depth maps $\hat{{\bm{D}}}_i$, and surface normal maps $\hat{{\bm{N}}}_i$. Additionally, ${\bm{F}}_i$ is processed by an MLP decoder to estimate camera parameters $\hat{{\bm{E}}}_i$.

For the surface normal estimation task, which is not included in VGGT, we apply L2 normalization to ensure unit-length vector outputs: $$\begin{equation}
    \hat{{\bm{N}}}_i=\mathtt{DPT}_n(\hat{{\bm{T}}}^{img}_i)~/~||\mathtt{DPT}_n(\hat{{\bm{T}}}^{img}_i)||_2.
\end{equation}$$

To address the scarcity of ground-truth normal annotations, we leverage both annotated normal labels and pseudo normals derived from ground-truth depth maps via plane fitting. This strategy enables effective utilization of diverse datasets for improved generalization.

!

| **Method** | **7-Scenes** (scene) | **NRGBD** (scene) | **DTU** (object) |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5 (r)6-9 (r)10-13 | Acc. $\downarrow$ | Comp. $\downarrow$ | Acc. $\downarrow$ | Comp. $\downarrow$ | Acc. $\downarrow$ | Comp. $\downarrow$ |  |  |  |  |  |  |
| 2-3 (r)4-5 (r)6-7 (r)8-9 (r)10-11 (r)12-13 | Mean | Med. | Mean | Med. | Mean | Med. | Mean | Med. | Mean | Med. | Mean | Med. |
| Fast3R \[63\] | 0.096 | 0.065 | 0.145 | 0.093 | 0.135 | 0.091 | 0.163 | 0.104 | 3.340 | 1.919 | 2.929 | 1.125 |
| CUT3R \[55\] | 0.094 | 0.051 | 0.101 | 0.050 | 0.104 | 0.041 | 0.079 | 0.031 | 4.742 | 2.600 | 3.400 | 1.316 |
| FLARE \[72\] | 0.085 | 0.058 | 0.142 | 0.104 | 0.053 | 0.024 | 0.051 | 0.025 | 2.541 | 1.468 | 3.174 | 1.420 |
| VGGT \[57\] | 0.046 | 0.026 | 0.057 | 0.034 | 0.051 | 0.029 | 0.066 | 0.038 | 1.338 | 0.779 | 1.896 | 0.992 |
| $\pi^3$\[56\] | 0.048 | 0.028 | 0.072 | 0.047 | 0.026 | 0.015 | 0.028 | 0.014 | 1.198 | 0.646 | 1.849 | 0.607 |
| WorldMirror | 0.043 | 0.026 | 0.049 | 0.028 | 0.041 | 0.020 | 0.045 | 0.019 | 1.017 | 0.564 | 1.780 | 0.690 |
| WorldMirror (w/ intrinsics) | 0.042 | 0.028 | 0.048 | 0.026 | 0.041 | 0.020 | 0.045 | 0.019 | 0.977 | 0.542 | 1.762 | 0.682 |
| WorldMirror (w/ depth) | 0.038 | 0.024 | 0.039 | 0.023 | 0.032 | 0.015 | 0.031 | 0.014 | 0.831 | 0.506 | 1.022 | 0.599 |
| WorldMirror (w/ camera pose) | 0.023 | 0.014 | 0.036 | 0.019 | 0.029 | 0.018 | 0.032 | 0.017 | 0.990 | 0.548 | 1.847 | 0.686 |
| WorldMirror (w/ intrinsics/depth/camera pose) | 0.018 | 0.011 | 0.023 | 0.014 | 0.016 | 0.011 | 0.014 | 0.010 | 0.735 | 0.461 | 0.935 | 0.550 |

| **Method** | **RealEstate10K** (mixed, static) | **Sintel** (outdoor, dynamic) | **TUM-dynamics** (indoor, dynamic) |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (r)5-7 (r)8-10 | RRA@30 $\uparrow$ | RTA@30 $\uparrow$ | AUC@30 $\uparrow$ | ATE$\downarrow$ | RPE trans$\downarrow$ | RPE rot$\downarrow$ | ATE$\downarrow$ | RPE trans$\downarrow$ | RPE rot$\downarrow$ |
| Fast3R\[63\] | 99.05 | 81.86 | 61.68 | 0.371 | 0.298 | 13.75 | 0.090 | 0.101 | 1.425 |
| CUT3R \[55\] | 99.82 | 95.10 | 81.47 | 0.217 | 0.070 | 0.636 | 0.047 | 0.015 | 0.451 |
| FLARE \[72\] | 99.69 | 95.23 | 80.01 | 0.207 | 0.090 | 3.015 | 0.026 | 0.013 | 0.475 |
| VGGT \[57\] | 99.97 | 93.13 | 77.62 | 0.167 | 0.062 | 0.491 | 0.012 | 0.010 | 0.312 |
| $\pi^3$ \[56\] | 99.99 | 95.62 | 85.90 | 0.074 | 0.040 | 0.282 | 0.014 | 0.009 | 0.312 |
| WorldMirror | 99.99 | 95.81 | 86.28 | 0.096 | 0.058 | 0.490 | 0.010 | 0.009 | 0.297 |

**Appearance Modeling.** We model appearance using 3D Gaussian Splatting to render high-quality novel view images. A special DPT decoder $\mathtt{DPT}_{g}(\cdot)$ is used to regress pixel-wise 3DGS attributes, including position $x_{g}$, color $c_{g}$, opacity $\sigma_{g}$, scale $s_{g}$, and rotation $r_{g}$. The Gaussian positions are computed from the predicted depths $\hat{{\bm{D}}}_{g}$ and ground-truth camera parameters $[{\bm{R}}|{\bm{t}}]$. Gaussian colors are obtained by combining the original image RGB values with a predicted RGB residual. To reduce Gaussian redundancy caused by overlapping regions across multiple views, we cluster and prune per-pixel Gaussians through voxelization, similar to AnySplat \[20\].

Simultaneously predicting Gaussian attributes, point cloud positions, and camera parameters is inherently challenging, as it constitutes an ill-posed problem. To mitigate the entanglement between geometric and appearance information, we carefully design $\mathtt{DPT}_{g}(\cdot)$ and the novel-view training strategy. Specifically, we apply **dual rendering supervision** on both input and novel views, compelling the model to learn a geometrically consistent 3D representation across viewpoints and effectively suppress floating artifacts. To prevent the accumulation of camera errors from corrupting appearance supervision, 3DGS rendering relies on ground-truth camera parameters rather than predicted ones. Moreover, the GS head predicts Gaussian positions independently instead of reusing outputs from the depth or point map heads, enabling the rendering task to autonomously balance geometric accuracy and appearance quality without degrading other tasks. Finally, we find that these carefully designed components stabilize training and significantly enhance rendering performance, as shown in Tab. 6.

**Decoupled Sequential Training.** During training, we employ a systematic decoupled sequential training designed to optimize training efficiency and enhance performance by progressing from simple to complex across task sequencing. Specifically, we jointly train the Multi-modal Tokenization module with other parameters initialized from the pretrained weights of VGGT, which establishes a foundational capability of prior-aware prediction. We then incorporate the normal prediction task into the joint training scheme. Finally, we freeze all model parameters and exclusively train the 3DGS head for 3DGS attributes prediction. This progressive task sequencing strategy ensures effective training for universal geometric prediction with any prior combination. We observe that training all tasks jointly makes it difficult for the model to disentangle geometry from appearance, resulting in suboptimal performance.

**Remark.** Benefiting from our unified multi-task architecture, *WorldMirror* achieves a true "one-for-all" paradigm where a single feed-forward pass simultaneously predicts a comprehensive spectrum of heterogeneous 3D representations, including point maps, depth, surface normals, camera parameters, and 3D Gaussians. This eliminates the need for cascaded pipelines or task-specific models, greatly simplifying deployment while maintaining competitive performance across all tasks. Moreover, the multi-modal tokenization design enables priors from each input modality to not only enhance their respective tasks but also collaboratively improve all geometric and rendering objectives. As illustrated in Fig. 5 and Tab. 4, we find that the gain arises from the 3D geometric consistency constraints imposed by the universal spatial representation.

| **Method** | **ScanNet** | **NYUv2** | **iBims-1** |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-5 (r)6-9 (r)10-13 | mean $\downarrow$ | med $\downarrow$ | $22.5^\circ\uparrow$ | $30^\circ\uparrow$ | mean $\downarrow$ | med $\downarrow$ | $22.5^\circ\uparrow$ | $30^\circ\uparrow$ | mean $\downarrow$ | med $\downarrow$ | $22.5^\circ\uparrow$ | $30^\circ\uparrow$ |
| OASIS \[10\] | 32.8 | 28.5 | 38.5 | 52.6 | 29.2 | 23.4 | 48.4 | 60.7 | 32.6 | 24.6 | 46.6 | 57.4 |
| EESNU \[5\] | \- | \- | \- | \- | 16.2 | 8.5 | 77.2 | 83.5 | 20.0 | 8.4 | 73.4 | 78.2 |
| Omnidata v1 \[14\] | 22.9 | 12.3 | 66.1 | 73.2 | 23.1 | 12.9 | 66.3 | 73.6 | 19.0 | 7.5 | 76.1 | 80.1 |
| Omnidata v2 \[21\] | 16.2 | 8.5 | 79.5 | 84.7 | 17.2 | 9.7 | 76.5 | 83.0 | 18.2 | 7.0 | 77.4 | 81.1 |
| DSine \[6\] | 16.2 | 8.3 | 78.7 | 84.4 | 16.4 | 8.4 | 77.7 | 83.5 | 17.1 | 6.1 | 79.0 | 82.3 |
| GeoWizard \[15\] | 16.7 | 9.5 | 78.3 | 84.2 | 19.5 | 11.7 | 74.5 | 81.6 | 20.4 | 9.4 | 76.4 | 80.6 |
| StableNormal \[66\] | 16.0 | 9.9 | 81.5 | 86.5 | 18.5 | 11.2 | 77.5 | 83.6 | 17.9 | 8.5 | 80.4 | 83.9 |
| WorldMirror | 13.8 | 7.3 | 82.5 | 87.3 | 15.1 | 8.0 | 80.1 | 85.7 | 16.6 | 6.4 | 80.1 | 83.7 |

| **Method** | **Prior Condition** | **Resolution** | **DL3DV** (8 Views) | **DL3DV** (24 Views) | **DL3DV** (64 Views) |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 4-6 (r)7-9 (r)10-12 |  |  | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ |
| AnySplat | None | 448$\times$252 | 15.62 | 0.453 | 0.305 | 18.68 | 0.571 |  | 19.50 | 0.610 |  |
| WorldMirror | None | 448$\times$252 |  |  |  |  |  | 0.241 |  |  | 0.239 |
| FLARE | Intrinsics | 256$\times$256 | 14.77 | 0.412 | 0.647 | 14.11 | 0.398 | 0.761 | - | - | - |
| WorldMirror | Intrinsics | 252$\times$252 |  |  |  |  |  |  | 19.10 | 0.593 | 0.240 |
| DepthSplat | Intrinsics + Poses | 448$\times$256 | 18.79 | 0.619 | 0.316 | 18.71 | 0.643 | 0.313 | 16.80 | 0.551 | 0.416 |
| $\text{WorldMirror}^{*}$ | Intrinsics + Poses | 448$\times$252 |  |  |  |  |  |  |  |  |  |

![](images/10530374ea8552cc2662cb08950e45ca6843c3138adcb8eb379696203825dbc0.webp)

Figure 3: **Qualitative Comparisons of Novel View Synthesis.** We compare with FLARE and AnySplat on RealEstate10K and DL3DV. The first four columns correspond to the sparse-view setting, while the latter three correspond to the dense-view setting. Our approach surpasses baselines in both appearance fidelity and geometric perception.

# 4 Model Training

Our model is trained end-to-end by minimizing a composite loss function $\mathcal{L}$ that integrates supervision for all prediction tasks: $$\begin{equation}
    \mathcal{L}= \lambda_{\text{1}} \mathcal{L}_{\text{points}} + \lambda_{\text{2}} \mathcal{L}_{\text{depth}} + \lambda_{\text{3}} \mathcal{L}_{\text{cam}} + \lambda_{\text{4}} \mathcal{L}_{\text{normal}} + \lambda_{\text{5}} \mathcal{L}_{\text{3dgs}}
\end{equation}$$ where $\mathcal{L}_{\text{points}}$ supervises point map regression, $\mathcal{L}_{\text{depth}}$ supervises multi-view depth estimation, $\mathcal{L}_{\text{cam}}$ supervises camera pose prediction, $\mathcal{L}_{\text{normal}}$ supervises surface normal estimation, and $\mathcal{L}_{\text{3dgs}}$ supervises 3D Gaussian prediction through rendering losses. Please refer to Sec. A.1 for the details of training losses and the specific values of these weights.

![](images/2b74a021e285e751e836378834b096d9dbbf922c7f031d6154a2fecac8bd73fc.webp)

Figure 4: **Comparison with Pow3R and MapAnything under different prior conditions**. Results are averaged on 7-Scenes, NRGBD, and DTU datasets. Pow3R (pro) refers to the original Pow3R with Procrustes alignment.

![](images/3e872c1c100317591f8bbc4ad44bc38cdd39e3540df450c4a11525d828238252.webp)

Figure 5: **Geometric Priors Unlock Enhanced Scene Reconstruction of *WorldMirror*.** (`Top`) Camera poses help the model to capture relative view positions accurately. (`Middle`) Calibrated intrinsic enhances the reconstruction by enabling precise projection modeling and geometry alignment. (`Bottom`) Depth guidance enables the network to better handle unusual geometric configurations.

# 5 Experiments

We evaluate *WorldMirror* on comprehensive tasks: point map reconstruction, camera pose estimation, surface normal estimation, and novel view synthesis (§5.1). We further assess prior-guidance effectiveness (Sec. 5.2) and conduct ablations on prior embedding strategies and novel view synthesis design choices (Sec. 5.4). Qualitative results on AI-generated videos demonstrate in-the-wild generalization (<span style="color: black">Fig. 8</span>, <span style="color: black">Fig. 10</span>). Training details are in Sec. A.2.

## 5.1 Evaluation on Different Tasks

**Point Map Reconstruction.** We evaluate point map reconstruction on scene-level datasets, including 7-Scenes \[46\], NRGBD \[4\] and object-level dataset DTU \[19\], using the same sequence mappings as \[56\]. As shown in Tab. 1, our method without priors already surpasses VGGT and $\pi^3$, with 10.4% and 17.8% accuracy gains on 7-Scenes and DTU. Incorporating priors further improves results; using all priors yields 58.1% and 53.1% accuracy gains on 7-Scenes and NRGBD over our no-prior baseline, demonstrating effective prior utilization.

**Camera Pose Estimation.** Following the protocol of \[56\], we evaluate camera pose estimation on RealEstate10K \[73\], Sintel \[7\], and TUM-dynamics \[49\]. We report RRA, RTA, and AUC@30° for RealEstate10K, and ATE, RPE for Sintel and TUM-dynamics. As shown in Tab. 2, our method achieves superior zero-shot performance on RealEstate10K and TUM-dynamics, while remaining competitive on Sintel despite limited outdoor dynamic scenes data involved in the training datasets.

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| **Inputs** | **Prior Embedding** | **Extra** | **Focal** | **Depth** | **Pose** | **Point** | **Avg.** $\uparrow$ |  |  |  |
|  |  | **Params** | acc@1.03$\uparrow$ | $\tau$@1.03 $\uparrow$ | RRA@5 $\uparrow$ | RTA@5 $\uparrow$ | AUC@5 $\uparrow$ | $\tau$@1.03 $\uparrow$ |  |  |
| Images & Poses | Dense Plücker | 9.02M | 33.07 | 31.00 | 98.59 | 93.52 | 72.74 | 33.74 | 60.44 |  |
|  | Single Token | 1.06M | 33.82 | 28.02 | 98.89 | 92.57 | 74.55 | 38.51 | 61.06 |  |
| Images & Intrinsics | Dense Raymap | 6.65M | 86.48 | 29.36 | 97.17 | 88.48 | 60.57 | 37.40 | 66.58 |  |
|  | Single Token | 1.06M | 84.43 | 34.70 | 98.18 | 93.64 | 66.52 | 36.29 | 68.96 |  |

| **Method** | **RealEstate10K** (2 views) | **DL3DV** (8 views) | **VR-NeRF** (32 views) |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (r)5-7 (r)8-10 | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ |
| w/o GT Cameras | 20.30 | 0.691 | 0.193 | 20.69 | 0.666 | 0.206 | 24.76 | 0.788 | 0.197 |
| w/o Novel Views | 18.51 | 0.651 | 0.215 | 20.21 | 0.664 | 0.196 | 24.35 | 0.781 | 0.199 |
| w/o GS DPT | 20.28 | 0.693 | 0.195 | 20.55 | 0.667 | 0.218 | 25.08 | 0.798 | 0.191 |
| Ours | 20.29 | 0.693 | 0.192 | 20.91 | 0.671 | 0.198 | 25.75 | 0.811 | 0.198 |

**Surface Normal Estimation.** Following \[6\], we evaluate on iBims-1 \[26\], NYUv2 \[47\], and ScanNet \[11\], reporting mean/median angular error and percentage below 22.5°/30.0° thresholds. Tab. 3 shows substantial improvements over existing methods, demonstrating that multi-task learning with shared representations can outperform specialized single-task approaches.

**Novel View Synthesis.** We introduce a multi-resolution benchmark on DL3DV \[29\] following FLARE \[72\] to fairly compare methods with different input resolutions (details in Sec. B.2). As shown in Tab. 4, our method consistently outperforms DepthSplat \[60\] at 8, 24, and 64 views, with gains increasing as view count grows. This improvement likely stems from a combination of our unified architecture and the broader training data scale, where the expanded data coverage provides richer scene diversity and contributes to the observed gains. While acknowledging this data advantage, our unified design still better exploits multi-view correlations as more observations become available. Trained with dynamic resolutions, our model generalizes robustly across varying resolutions and consistently surpasses baselines. Additional results on post-optimization, more input views, and two-view settings are provided in Sec. B.3, Sec. B.4, and Sec. B.5.

## 5.2 Evaluation on Different Input Configurations

Fig. 5 illustrates how different priors contribute to reconstruction quality, with quantitative results in Sec. B.6. Camera poses capture global geometry, calibrated intrinsics resolve scale ambiguity, and depth priors provide pixel-level constraints for complex regions. Combining all priors yields further gains, confirming that multi-modal priors work synergistically with complementary geometric cues.

## 5.3 Comparison with Prior-guided Methods

We also compare with recent prior-guided methods Pow3R \[18\] and MapAnything \[23\] under different prior conditions. Note that Pow3R was designed for 2-view reconstruction; we extend it to multi-view scenarios using Procrustes alignment for camera pose estimation. Results are shown in Fig. 4. As demonstrated, *WorldMirror* consistently outperforms both methods across most conditions. Compared to Pow3R, our method employs more multi-view-friendly embedding strategies that better preserve geometric consistency. Compared to MapAnything, our model benefits from fine-tuning on VGGT, leading to improved generalization on out-of-domain data.

## 5.4 Ablation Study

**Prior Embedding Ablation.** We explore different ways of embedding priors in Tab. 5. For camera poses, we experiment with (1) dense Plücker ray embeddings that are added element-wise to the image tokens, and (2) a single token concatenation approach where the pose is compressed into a single token and concatenated to the sequence. For camera intrinsics, we similarly compare dense raymap embeddings that are added to the image tokens versus a single token. Our experiments reveal that the single token approach achieves better performance for embedding both camera poses and intrinsics, suggesting that a compact global representation is more effective than dense per-pixel conditioning while being more efficient.

**Novel View Synthesis Ablation.** Tab. 6 reports ablation analysis on novel view synthesis: (1) We replace ground-truth camera parameters with predicted ones for 3DGS rendering to examine their importance. (2) We remove novel-view rendering supervision similar to \[20\] to assess the necessity of supervising both input and novel views. (3) The GS head predicts all Gaussian attributes except positions, which are derived from depth maps estimated by the Depth head. These studies confirm that both our 3DGS prediction framework and training strategy are essential for optimal performance.

# 6 Conclusion

We presented *WorldMirror*, a unified end-to-end framework addressing flexible prior conditioning and comprehensive multi-task prediction for 3D geometry. This design fills a gap where prior methods address these capabilities in isolation. Through Multi-modal Tokenization, our model integrates images, camera intrinsics, poses, and depth maps as tokens without architectural modifications. Coordinated by curriculum learning, Unified Spatial Prediction handles tasks from camera estimation to novel view synthesis, where prior injection universally boosts all predictions. Experiments show *WorldMirror* achieves state-of-the-art across point maps, camera poses, surface normals, and novel view synthesis. This establishes unified, prior-aware architectures as a promising direction for versatile 3D understanding.

# Acknowledgment

This work was support by CUHK Start-up Grant, CUHK SSFCRS 23/24, National Natural Science Foundation of China (62293554, U2336212), “Pioneer” and “Leading Goose” R&D Program of Zhejiang (2024C01073), Ningbo Innovation “Yongjiang 2035” Key Research and Development Programme (2024Z292), and Natural Science Foundation of Zhejiang Province, China (LZ24F020002).

# Impact Statement

*WorldMirror* enables efficient 3D scene reconstruction across multiple applications, making advanced geometric prediction more accessible. While benefiting researchers and small teams, we recognize concerns about privacy implications, potential misrepresentation of environments, and algorithmic biases. We encourage ongoing research into verification methods and ethical guidelines for responsible implementation of 3D reconstruction technologies.

## References

[1] Po-Han Huang, Kevin Matzen, Johannes Kopf, Narendra Ahuja, and Jia-Bin Huang. Deepmvs: Learning multi-view stereopsis. In *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2018.

[2] Zhengqi Li and Noah Snavely. Megadepth: Learning single-view depth prediction from internet photos. In *Computer Vision and Pattern Recognition (CVPR)*, 2018.

[3] Eduardo Arnold, Jamie Wynn, Sara Vicente, Guillermo Garcia-Hernando, Aron Monszpart, Victor Prisacariu, Daniyar Turmukhambetov, and Eric Brachmann. Map-free visual relocalization: Metric pose relative to a single image. In *European Conference on Computer Vision*, pages 690–708. Springer, 2022.

[4] Dejan Azinović, Ricardo Martin-Brualla, Dan B Goldman, Matthias Nießner, and Justus Thies. Neural rgb-d surface reconstruction. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 6290–6301, 2022.

[5] Gwangbin Bae, Ignas Budvytis, and Roberto Cipolla. Estimating and exploiting the aleatoric uncertainty in surface normal estimation. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 13137–13146, 2021.

[6] Gwangbin Bae and Andrew J Davison. Rethinking inductive biases for surface normal estimation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 9535–9545, 2024.

[7] Aljaz Bozic, Pablo Palafox, Justus Thies, Angela Dai, and Matthias Nießner. Transformerfusion: Monocular rgb scene reconstruction using transformers. , 34:1403–1414, 2021.

[8] Angel Chang, Angela Dai, Thomas Funkhouser, Maciej Halber, Matthias Niessner, Manolis Savva, Shuran Song, Andy Zeng, and Yinda Zhang. Matterport3d: Learning from rgb-d data in indoor environments. , 2017.

[9] David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, and Vincent Sitzmann. pixelsplat: 3d gaussian splats from image pairs for scalable generalizable 3d reconstruction. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 19457–19467, 2024.

[10] Weifeng Chen, Shengyi Qian, David Fan, Noriyuki Kojima, Max Hamilton, and Jia Deng. Oasis: A large-scale dataset for single image 3d in the wild. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 679–688, 2020.

[11] Angela Dai, Angel X Chang, Manolis Savva, Maciej Halber, Thomas Funkhouser, and Matthias Nießner. Scannet: Richly-annotated 3d reconstructions of indoor scenes. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 5828–5839, 2017.

[12] Gilad Baruch, Zhuoyuan Chen, Afshin Dehghan, Tal Dimry, Yuri Feigin, Peter Fu, Thomas Gebauer, Brandon Joffe, Daniel Kurz, Arik Schwartz, and Elad Shulman. itscenes - a diverse real-world dataset for 3d indoor scene understanding using mobile RGB-d data. In *Thirty-fifth Conference on Neural Information Processing Systems Datasets and Benchmarks Track (Round 1)*, 2021.

[13] Kai Deng, Zexin Ti, Jiawei Xu, Jian Yang, and Jin Xie. Vggt-long: Chunk it, loop it, align it–pushing vggt’s limits on kilometer-scale long rgb sequences. , 2025.

[14] Ainaz Eftekhar, Alexander Sax, Jitendra Malik, and Amir Zamir. Omnidata: A scalable pipeline for making multi-task mid-level vision datasets from 3d scans. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 10786–10796, 2021.

[15] Xiao Fu, Wei Yin, Mu Hu, Kaixuan Wang, Yuexin Ma, Ping Tan, Shaojie Shen, Dahua Lin, and Xiaoxiao Long. Geowizard: Unleashing the diffusion priors for 3d geometry estimation from a single image. In *European Conference on Computer Vision*, pages 241–258. Springer, 2024.

[16] Hao He, Yinghao Xu, Yuwei Guo, Gordon Wetzstein, Bo Dai, Hongsheng Li, and Ceyuan Yang. Cameractrl: Enabling camera control for text-to-video generation. , 2024.

[17] Tianyu Huang, Wangguandong Zheng, Tengfei Wang, Yuhao Liu, Zhenwei Wang, Junta Wu, Jie Jiang, Hui Li, Rynson WH Lau, Wangmeng Zuo, et al. Voyager: Long-range and world-consistent video diffusion for explorable 3d scene generation. , 2025.

[18] Wonbong Jang, Philippe Weinzaepfel, Vincent Leroy, Lourdes Agapito, and Jerome Revaud. Pow3r: Empowering unconstrained 3d reconstruction with camera and scene priors. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 1071–1081, 2025.

[19] Rasmus Jensen, Anders Dahl, George Vogiatzis, Engin Tola, and Henrik Aanæs. Large scale multi-view stereopsis evaluation. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 406–413, 2014.

[20] Lihan Jiang, Yucheng Mao, Linning Xu, Tao Lu, Kerui Ren, Yichen Jin, Xudong Xu, Mulin Yu, Jiangmiao Pang, Feng Zhao, et al. Anysplat: Feed-forward 3d gaussian splatting from unconstrained views. , 2025.

[21] Oğuzhan Fatih Kar, Teresa Yeo, Andrei Atanov, and Amir Zamir. 3d common corruptions and data augmentation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 18963–18974, 2022.

[22] Michael Kazhdan, Matthew Bolitho, and Hugues Hoppe. Poisson surface reconstruction. In *Proceedings of the fourth Eurographics symposium on Geometry processing*, volume 7, 2006.

[23] Nikhil Keetha, Norman Müller, Johannes Schönberger, Lorenzo Porzi, Yuchen Zhang, Tobias Fischer, Arno Knapitsch, Duncan Zauss, Ethan Weber, Nelson Antunes, et al. Mapanything: Universal feed-forward metric 3d reconstruction. , 2025.

[24] Alex Kendall, Yarin Gal, and Roberto Cipolla. Multi-task learning using uncertainty to weigh losses for scene geometry and semantics. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 7482–7491, 2018.

[25] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. 3d gaussian splatting for real-time radiance field rendering. , 42(4):139–1, 2023.

[26] Tobias Koch, Lukas Liebel, Friedrich Fraundorfer, and Marco Korner. Evaluation of cnn-based single-image depth estimation methods. In *Proceedings of the European Conference on Computer Vision (ECCV) Workshops*, pages 0–0, 2018.

[27] Vincent Leroy, Yohann Cabon, and Jérôme Revaud. Grounding image matching in 3d with mast3r. In *European Conference on Computer Vision*, pages 71–91. Springer, 2024.

[28] Yixuan Li, Lihan Jiang, Linning Xu, Yuanbo Xiangli, Zhenzhi Wang, Dahua Lin, and Bo Dai. Matrixcity: A large-scale city dataset for city-scale neural rendering and beyond. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 3205–3215, 2023.

[29] Lu Ling, Yichen Sheng, Zhi Tu, Wentian Zhao, Cheng Xin, Kun Wan, Lantao Yu, Qianyu Guo, Zixun Yu, Yawen Lu, et al. Dl3dv-10k: A large-scale scene dataset for deep learning-based 3d vision. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 22160–22169, 2024.

[30] Qiaowei Miao, Kehan Li, Jinsheng Quan, Zhiyuan Min, Shaojie Ma, Yichao Xu, Yi Yang, Ping Liu, and Yawei Luo. Advances in 4d generation: A survey. , 2025.

[31] Ben Mildenhall, Pratul P Srinivasan, Matthew Tancik, Jonathan T Barron, Ravi Ramamoorthi, and Ren Ng. Nerf: Representing scenes as neural radiance fields for view synthesis. , 65(1):99–106, 2021.

[32] Zhiyuan Min, Yawei Luo, Wei Yang, Yuesong Wang, and Yi Yang. Entangled view-epipolar information aggregation for generalizable neural radiance fields. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 4906–4916, 2024.

[33] Zhiyuan Min, Yawei Luo, Jianwen Sun, and Yi Yang. Epipolar-free 3d gaussian splatting for generalizable novel view synthesis. , 37:39573–39596, 2024.

[34] Xiaqing Pan, Nicholas Charron, Yongqian Yang, Scott Peters, Thomas Whelan, Chen Kong, Omkar Parkhi, Richard Newcombe, and Yuheng Carl Ren. Aria digital twin: A new benchmark dataset for egocentric 3d machine perception. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 20133–20143, 2023.

[35] Haosong Peng, Hao Li, Yalun Dai, Yushi Lan, Yihang Luo, Tianyu Qi, Zhengshen Zhang, Yufeng Zhan, Junfei Zhang, Wenchao Xu, et al. Omnivggt: Omni-modality driven visual geometry grounded transformer. , 2025.

[36] Luigi Piccinelli, Yung-Hsu Yang, Christos Sakaridis, Mattia Segu, Siyuan Li, Luc Van Gool, and Fisher Yu. Unidepth: Universal monocular metric depth estimation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 10106–10116, 2024.

[37] Jinsheng Quan, Qiaowei Miao, Yichao Xu, Zizhuo Lin, Ying Li, Yang Wei, Zhihui Li, and Yawei Luo. Particlegs: Learning neural gaussian particle dynamics from videos for prior-free physical motion extrapolation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)*, 2026.

[38] René Ranftl, Alexey Bochkovskiy, and Vladlen Koltun. Vision transformers for dense prediction. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 12179–12188, 2021.

[39] Jeremy Reizenstein, Roman Shapovalov, Philipp Henzler, Luca Sbordone, Patrick Labatut, and David Novotny. Common objects in 3d: Large-scale learning and evaluation of real-life 3d category reconstruction. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 10901–10911, 2021.

[40] Mike Roberts, Jason Ramapuram, Anurag Ranjan, Atulit Kumar, Miguel Angel Bautista, Nathan Paczan, Russ Webb, and Joshua M Susskind. Hypersim: A photorealistic synthetic dataset for holistic indoor scene understanding. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 10912–10922, 2021.

[41] Manolis Savva, Abhishek Kadian, Oleksandr Maksymets, Yili Zhao, Erik Wijmans, Bhavana Jain, Julian Straub, Jia Liu, Vladlen Koltun, Jitendra Malik, et al. Habitat: A platform for embodied ai research. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 9339–9347, 2019.

[42] Johannes L Schönberger, Enliang Zheng, Jan-Michael Frahm, and Marc Pollefeys. Pixelwise view selection for unstructured multi-view stereo. In *European conference on computer vision*, pages 501–518. Springer, 2016.

[43] Johannes L Schonberger and Jan-Michael Frahm. Structure-from-motion revisited. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 4104–4113, 2016.

[44] Thomas Schops, Johannes L Schonberger, Silvano Galliani, Torsten Sattler, Konrad Schindler, Marc Pollefeys, and Andreas Geiger. A multi-view stereo benchmark with high-resolution images and multi-camera videos. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 3260–3269, 2017.

[45] You Shen, Zhipeng Zhang, Yansong Qu, and Liujuan Cao. Fastvggt: Training-free acceleration of visual geometry transformer. , 2025.

[46] Jamie Shotton, Ben Glocker, Christopher Zach, Shahram Izadi, Antonio Criminisi, and Andrew Fitzgibbon. Scene coordinate regression forests for camera relocalization in rgb-d images. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 2930–2937, 2013.

[47] Nathan Silberman, Derek Hoiem, Pushmeet Kohli, and Rob Fergus. Indoor segmentation and support inference from rgbd images. In *European conference on computer vision*, pages 746–760. Springer, 2012.

[48] Brandon Smart, Chuanxia Zheng, Iro Laina, and Victor Adrian Prisacariu. Splatt3r: Zero-shot gaussian splatting from uncalibrated image pairs. , 2024.

[49] Jürgen Sturm, Nikolas Engelhard, Felix Endres, Wolfram Burgard, and Daniel Cremers. A benchmark for the evaluation of rgb-d slam systems. In *2012 IEEE/RSJ international conference on intelligent robots and systems*, pages 573–580. IEEE, 2012.

[50] Yu Sun, Xiaolong Wang, Zhuang Liu, John Miller, Alexei Efros, and Moritz Hardt. Test-time training with self-supervision for generalization under distribution shifts. In *International conference on machine learning*, pages 9229–9248. PMLR, 2020.

[51] Fabio Tosi, Yiyi Liao, Carolin Schmitt, and Andreas Geiger. Smd-nets: Stereo mixture density networks. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 8942–8952, 2021.

[52] Wenshan Wang, Delong Zhu, Xiangwei Wang, Yaoyu Hu, Yuheng Qiu, Chen Wang, Yafei Hu, Ashish Kapoor, and Sebastian Scherer. Tartanair: A dataset to push the limits of visual slam. In *2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, pages 4909–4916. IEEE, 2020.

[53] Jianyuan Wang, Christian Rupprecht, and David Novotny. Posediffusion: Solving pose estimation via diffusion-aided bundle adjustment. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 9773–9783, 2023.

[54] Shuzhe Wang, Vincent Leroy, Yohann Cabon, Boris Chidlovskii, and Jerome Revaud. Dust3r: Geometric 3d vision made easy. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 20697–20709, 2024.

[55] Qianqian Wang, Yifei Zhang, Aleksander Holynski, Alexei A Efros, and Angjoo Kanazawa. Continuous 3d perception model with persistent state. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 10510–10522, 2025.

[56] Yifan Wang, Jianjun Zhou, Haoyi Zhu, Wenzheng Chang, Yang Zhou, Zizun Li, Junyi Chen, Jiangmiao Pang, Chunhua Shen, and Tong He. pi3: Scalable permutation-equivariant visual geometry learning. , 2025.

[57] Jianyuan Wang, Minghao Chen, Nikita Karaev, Andrea Vedaldi, Christian Rupprecht, and David Novotny. Vggt: Visual geometry grounded transformer. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 5294–5306, 2025.

[58] Hongchi Xia, Yang Fu, Sifei Liu, and Xiaolong Wang. Rgbd objects in the wild: Scaling real-world 3d object learning from rgb-d videos, 2024.

[59] Linning Xu, Vasu Agrawal, William Laney, Tony Garcia, Aayush Bansal, Changil Kim, Samuel Rota Bulò, Lorenzo Porzi, Peter Kontschieder, Aljaž Božič, et al. Vr-nerf: High-fidelity virtualized walkable spaces. In *SIGGRAPH Asia 2023 Conference Papers*, pages 1–12, 2023.

[60] Haofei Xu, Songyou Peng, Fangjinhua Wang, Hermann Blum, Daniel Barath, Andreas Geiger, and Marc Pollefeys. Depthsplat: Connecting gaussian splatting and depth. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 16453–16463, 2025.

[61] Haofei Xu, Daniel Barath, Andreas Geiger, and Marc Pollefeys. Resplat: Learning recurrent gaussian splats. , 2025.

[62] Lihe Yang, Bingyi Kang, Zilong Huang, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything: Unleashing the power of large-scale unlabeled data. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 10371–10381, 2024.

[63] Jianing Yang, Alexander Sax, Kevin J Liang, Mikael Henaff, Hao Tang, Ang Cao, Joyce Chai, Franziska Meier, and Matt Feiszli. Fast3r: Towards 3d reconstruction of 1000+ images in one forward pass. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 21924–21935, 2025.

[64] Yao Yao, Zixin Luo, Shiwei Li, Jingyang Zhang, Yufan Ren, Lei Zhou, Tian Fang, and Long Quan. Blendedmvs: A large-scale dataset for generalized multi-view stereo networks. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 1790–1799, 2020.

[65] Botao Ye, Sifei Liu, Haofei Xu, Xueting Li, Marc Pollefeys, Ming-Hsuan Yang, and Songyou Peng. No pose, no problem: Surprisingly simple 3d gaussian splats from sparse unposed images. , 2024.

[66] Chongjie Ye, Lingteng Qiu, Xiaodong Gu, Qi Zuo, Yushuang Wu, Zilong Dong, Liefeng Bo, Yuliang Xiu, and Xiaoguang Han. Stablenormal: Reducing diffusion variance for stable and sharp normal. , 43(6):1–18, 2024.

[67] Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner, and Angela Dai. Scannet++: A high-fidelity dataset of 3d indoor scenes. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 12–22, 2023.

[68] Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo Kanazawa. pixelnerf: Neural radiance fields from one or few images. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 4578–4587, 2021.

[69] Zehao Yu, Anpei Chen, Binbin Huang, Torsten Sattler, and Andreas Geiger. Mip-splatting: Alias-free 3d gaussian splatting. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 19447–19456, 2024.

[70] Amir R Zamir, Alexander Sax, William Shen, Leonidas J Guibas, Jitendra Malik, and Silvio Savarese. Taskonomy: Disentangling task transfer learning. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 3712–3722, 2018.

[71] Junyi Zhang, Charles Herrmann, Junhwa Hur, Varun Jampani, Trevor Darrell, Forrester Cole, Deqing Sun, and Ming-Hsuan Yang. Monst3r: A simple approach for estimating geometry in the presence of motion. , 2024.

[72] Shangzhan Zhang, Jianyuan Wang, Yinghao Xu, Nan Xue, Christian Rupprecht, Xiaowei Zhou, Yujun Shen, and Gordon Wetzstein. Flare: Feed-forward geometry, appearance and camera estimation from uncalibrated sparse views. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pages 21936–21947, 2025.

[73] Tinghui Zhou, Richard Tucker, John Flynn, Graham Fyffe, and Noah Snavely. Stereo magnification: Learning view synthesis using multiplane images. , 2018.

[74] Ling Zhou, Zhen Cui, Chunyan Xu, Zhenyu Zhang, Chaoqun Wang, Tong Zhang, and Jian Yang. Pattern-structure diffusion for multi-task learning. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 4514–4523, 2020.

# A Model Training

## A.1 Training Losses

Our model is trained end-to-end by minimizing a composite loss function, $\mathcal{L}$, which integrates supervision for all prediction tasks: $$\begin{equation}
    \mathcal{L}= \lambda_{\text{points}}\mathcal{L}_{\text{points}} + \lambda_{\text{depth}}\mathcal{L}_{\text{{depth}}} + \lambda_{\text{cam}}\mathcal{L}_{\text{{cam}}} + \lambda_{\text{normal}}\mathcal{L}_{\text{{normal}}} + \lambda_{\text{3dgs}}\mathcal{L}_{\text{{3dgs}}}.
\end{equation}$$ We follow VGGT to implement $\mathcal{L}_{\text{{cam}}}$, $\mathcal{L}_{\text{points}}$, and $\mathcal{L}_{\text{{depth}}}$. Specifically, we use a gradient-based term to supervise the predicted point $\hat{P}_i$: $$\begin{equation}
    \mathcal{L}_{\text{point}} = \sum_{i=1}^{N} \|\Sigma_i^P \odot (\hat{{\bm{P}}}_i - {\bm{P}}_i)\| + \|\Sigma_i^P \odot (\nabla\hat{{\bm{P}}}_i - \nabla {\bm{P}}_i)\| - \alpha \log \Sigma_i^P,
\end{equation}$$ where $\odot$ is the channel-broadcast element-wise product and $\Sigma_i^P$ refers to the point uncertainty. The depth loss $\mathcal{L}_{\text{depth}}$ is analogous to $\mathcal{L}_{\text{point}}$ but replaces the point with depth. For camera loss $\mathcal{L}_{\text{cam}}$, we implement a Huber loss $\|\cdot\|_{\epsilon}$ to supervise the predicted camera ${\bm{E}}_i$: $$\begin{equation}
    \mathcal{L}_{\text{cam}}=\Sigma_{i=1}^N\|{\bm{E}}_i-\hat{{\bm{E}}}_i\|_{\epsilon}.
\end{equation}$$ To supervise the predicted surface normals $\hat{{\bm{E}}_i}$, we use Angle Loss (AL), which effectively measures the directional deviation between predicted and ground truth normal vectors. The normal loss function is specifically defined as: $$\begin{equation}
    \mathcal{L}_{\text{normal}} = \Sigma_{i=1}^{N} \alpha_l \cdot (1 - |\hat{{\bm{N}}}_i \cdot {\bm{N}}_i|).
\end{equation}$$

To enhance robustness in novel views, at each training iteration, we partition the input views $I$ into $K$ candidate context and novel view splits. The pixel overlap rate between the ground truth depth map and camera parameters is computed for each novel view in the context of the candidate context views. The split with the highest pixel overlap rate is selected, with the corresponding context views and novel views being used for further training. Next, based on the selected context images, we regress the 3DGS positions and properties, and render both context view images and novel view images $\hat{I}$. Then, the RGB rendering loss across all views is defined as follows: $$\begin{equation}
\mathcal{L}_{rgb} = \Sigma_{i=1}^N\|I_i[M_i] - \hat{I}_i[M_i]\| + \lambda_{\text{lpips}} \mathtt{LPIPS}(I_i[M_i], \hat{I_i}[M_i]),
\end{equation}$$ where $M$ denotes the mask indicating whether the pixels in the current view are visible from the context views, analogous to the novel view mask introduced in \[48\].

To explicitly supervise the locations of the 3D Gaussian splats, we introduce the depth supervision loss $\mathcal{L}_{\text{gsdepth}}$, which enforces consistency between the ground truth depth map and the depth map predicted by the GS head. The formulation of $\mathcal{L}_{gsdepth}$ follows the same definition as Eq. 5. It is worth noting that, instead of using the depth estimated by the depth head to compute the Gaussian positions, we rely on the GS head to directly predict both the positions and other attributes of the splats. This design choice is further validated in our ablation studies (see Tab. 6). However, due to inherent ambiguities in multi-view rendering and potential noise in the ground truth depth, relying solely on $\mathcal{L}_{\text{rgb}}$ and $\mathcal{L}_{gsdepth}$ often leads to the presence of floating points in the predicted 3DGS. To mitigate this issue, we introduce a gradient consistency loss $\mathcal{L}_{\text{consis}}$, which regularizes the gradients of the GS-rendered depth map $\tilde{D}$ to be consistent with the pseudo depth $\hat{D}$ predicted by the depth head: $$\begin{equation}
\mathcal{L}_{\text{consis}} = \Sigma_{i=1}^N\|{\nabla\hat{D}_i}[\hat{M}_i] - \nabla\tilde{D}_i[\hat{M}_i]\|,
\end{equation}$$ where $\hat{M}$ is the depth confidence mask corresponding to the top $30\%$-quantile of the confidence map. Finally, the 3DGS loss is defined as $\mathcal{L}_{\text{3dgs}} = \mathcal{L}_{\text{rgb}} + \lambda_{\text{gsdepth}}\mathcal{L}_{\text{gsdepth}}+\lambda_{\text{consis}}\mathcal{L}_{\text{consis}}$.

| **Method** | **NYU-v2** (Monocular) | **Sintel** (Monocular) | **KITTI** (Video) | **Sintel** (Video) |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (r)4-5 (r)6-7 (r)8-9 | Abs Rel $\downarrow$ | $\delta < 1.25 \uparrow$ | Abs Rel $\downarrow$ | $\delta < 1.25 \uparrow$ | Abs Rel $\downarrow$ | $\delta < 1.25 \uparrow$ | Abs Rel $\downarrow$ | $\delta < 1.25 \uparrow$ |
| DUSt3R \[54\] | 0.081 | 0.909 | 0.488 | 0.532 | 0.143 | 0.814 | 0.662 | 0.434 |
| MASt3R \[27\] | 0.11 | 0.865 | 0.413 | 0.569 | 0.115 | 0.848 | 0.558 | 0.487 |
| MonST3R \[71\] | 0.094 | 0.887 | 0.492 | 0.525 | 0.107 | 0.884 | 0.399 | 0.519 |
| Fast3R \[63\] | 0.093 | 0.898 | 0.544 | 0.509 | 0.138 | 0.834 | 0.638 | 0.422 |
| CUT3R \[55\] | 0.081 | 0.914 | 0.418 | 0.52 | 0.122 | 0.876 | 0.417 | 0.507 |
| FLARE \[72\] | 0.089 | 0.898 | 0.606 | 0.402 | 0.356 | 0.57 | 0.729 | 0.336 |
| VGGT \[57\] | 0.056 | 0.951 | 0.606 | 0.599 | <u>0.062</u> | <u>0.969</u> | 0.299 | 0.638 |
| $\pi^3$ \[56\] | <u>0.054</u> | <u>0.956</u> | **0.277** | <u>0.614</u> | **0.038** | **0.986** | **0.233** | <u>0.664</u> |
| **WorldMirror** | **0.052** | **0.957** | <u>0.339</u> | **0.624** | 0.063 | 0.968 | <u>0.289</u> | **0.668** |

| **Method** | **Iterations** | **RealEstate10K** (32 views) | **DL3DV** (64 views) | **VRNeRF** (64 views) |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6 (r)7-10 (r)11-14 |  | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Time $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Time $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | Time $\downarrow$ |
| **Feedforward** |  |  |  |  |  |  |  |  |  |  |  |  |  |
| AnySplat | \- | 19.96 | 0.718 | 0.234 | $<$2s | 18.40 | 0.602 | 0.286 | $<$2s | 22.11 | 0.759 | 0.288 | $<$2s |
| WorldMirror | \- | 25.14 | 0.859 | 0.109 | $<$2s | 21.25 | 0.703 | <u>0.223</u> | $<$2s | 25.77 | 0.830 | **0.208** | $<$2s |
| **Post Optimization** |  |  |  |  |  |  |  |  |  |  |  |  |  |
| *random points cloud* | 3,000 | 26.03 | 0.875 | 0.145 | 19s | <u>23.61</u> | 0.765 | 0.244 | 21s | **26.45** | 0.840 | 0.259 | 21s |
| *predicted points cloud* | 1,000 | <u>27.29</u> | <u>0.906</u> | <u>0.092</u> | 10s | 23.43 | <u>0.772</u> | 0.248 | 12s | 25.19 | <u>0.841</u> | 0.257 | 11s |
| AnySplat | 1,000 | 23.85 | 0.834 | 0.192 | 23s | 20.84 | 0.695 | 0.287 | 55s | 23.19 | 0.782 | 0.322 | 33s |
| AnySplat | 3,000 | 26.03 | 0.870 | 0.155 | 56s | 22.20 | 0.723 | 0.226 | 126s | 24.64 | 0.798 | 0.272 | 65s |
| WorldMirror | 1,000 | **27.79** | **0.915** | **0.076** | 23s | **23.86** | **0.786** | **0.172** | 45s | <u>25.98</u> | **0.845** | <u>0.214</u> | 38s |

## A.2 Training Settings

**Implementation Details.** Our model undergoes a two-phase training process. Initially, we train for 100 epochs using multi-modal prior prompting with a normal head, followed by 50 epochs of fine-tuning with a Gaussian head. Throughout both phases, we implement dynamic image resolutions, maintaining total pixel counts between 100,000 and 250,000, while sampling aspect ratios from 0.5 to 2.0. We employ a dynamic batch sizing approach similar to VGGT, processing 24 images per GPU across a cluster of 32 H20 GPUs. Our optimization strategy features parameter-specific learning rates: 2e-5 for patch embedding layers, 1e-4 for alternated attention modules and pre-trained pointmap, depth, and camera head, and 2e-4 for newly introduced parameters. We use a CosineAnnealing scheduler that gradually decreases from maximum to minimum values following a cosine curve. For our composite loss function, we carefully balance component weights as follows: $\lambda_{\text{points}}=1.0$, $\lambda_{\text{depth}}=1.0$, $\lambda_{\text{cam}}=5.0$, $\lambda_{\text{normal}}=1.0$, $\lambda_{\text{3dgs}}=1.0$, $\lambda_{\text{lpips}}=0.05$, $\lambda_{\text{gsdepth}}=0.1$, $\lambda_{\text{consis}}=0.1$.

**Training Data.** The training data comprises a diverse collection of 15 datasets spanning various scene types and capture conditions. This heterogeneous mix includes both established benchmarks and recent collections: DL3DV \[29\], BlenderMVS \[64\], TartanAir \[52\], ASE \[34\], Unreal4K \[51\], Habitat \[41\], MapFree \[3\], MVS-Synth \[1\], ArkitScenes \[12\], ScanNet++ \[67\], MegaDepth \[2\], Hypersim \[40\], Matterport3D \[8\], Co3dv2 \[39\], and WildRGBD \[58\] datasets. This extensive dataset aggregation provides rich supervision across indoor/outdoor environments, real/synthetic scenes, and static/dynamic objects, enabling our model to learn generalizable geometric representations.

# B Additional Comparisons

## B.1 Monocular and video depth benchmark

In Tab. 7, we evaluate *WorldMirror* in comparison with contemporary approaches for both single-view and sequential depth estimation across diverse input scenarios. Despite *WorldMirror* not being explicitly optimized for monocular metric depth inference, it delivers performance that matches or exceeds current leading methods. When processing video sequences, *WorldMirror* produces results that rival specialized feed-forward reconstruction frameworks. We note a modest performance gap on the KITTI benchmark relative to $\pi^3$, which we attribute to the under-representation of urban driving environments in our training distribution. Future iterations of our work will incorporate a more comprehensive collection of street-level imagery to enhance generalization to such scenarios.

## B.2 Implementation details for the evaluation of novel view synthesis

We evaluate zero-shot novel view synthesis on three datasets: RealEstate10K \[73\], DL3DV \[29\], and VR-NeRF \[59\] under both sparse-view and dense-view settings. For RealEstate10K, we randomly sample 200 scenes from the NopoSplat \[65\] test split, using 3 novel views per scene in the sparse-view setting and 4 novel views per scene in the dense-view setting. For DL3DV, we follow the FLARE test split and evaluate in 112 unseen scenes, each containing 9 novel views. For VR-NeRF, consistent with AnySplat, we select 5 scenes, each with 64 input views and 6 novel views. For calculating the rendering metrics, we follow the *test-time camera pose alignment* introduced by AnySplat to ensure fair evaluation.

Tab. 9 reports the quantitative evaluation results at a unified resolution of $518\times378$ for novel view synthesis under the feed-forward setting. Our method achieves substantial improvements over the previous state-of-the-art AnySplat, with consistent gains across all metrics on both datasets, demonstrating the effectiveness of our unified geometric representation for high-quality view synthesis.

| **Method** | **RealEstate10K** (2 views) | **DL3DV** (8 views) | **RealEstate10K** (32 views) | **DL3DV** (64 views) |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (r)5-7 (r)8-10 (r)11-13 | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ |
| FLARE \[72\] | 16.33 | 0.574 | 0.410 | 15.35 | 0.516 | 0.591 | \- | \- | \- | \- | \- | \- |
| AnySplat \[20\] | 17.62 | 0.616 | 0.242 | 18.31 | 0.569 | 0.258 | 19.96 | 0.718 | 0.234 | 18.40 | 0.602 | 0.286 |
| WorldMirror | 20.62 | 0.706 | 0.187 | 20.92 | 0.667 | 0.203 | 25.14 | 0.859 | 0.109 | 21.25 | 0.703 | 0.223 |
| WorldMirror (w/ intrinsics) | <u>22.03</u> | <u>0.765</u> | <u>0.165</u> | <u>22.08</u> | <u>0.723</u> | <u>0.175</u> | <u>25.71</u> | <u>0.877</u> | **0.101** | <u>21.55</u> | <u>0.731</u> | <u>0.207</u> |
| WorldMirror (w/ camera pose) | 20.84 | 0.713 | 0.182 | 21.18 | 0.674 | 0.197 | 25.14 | 0.865 | <u>0.107</u> | 21.28 | 0.700 | 0.222 |
| WorldMirror (w/ intrinsics/camera pose) | **22.30** | **0.774** | **0.155** | **22.15** | **0.726** | **0.174** | **25.77** | **0.879** | **0.101** | **21.66** | **0.736** | **0.204** |

| **Method** | **MatrixCity** (100 views) | **MatrixCity** (150 views) | **MatrixCity** (200 views) |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-4 (r)5-7 (r)8-10 | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ |
| 3D-GS \[25\] | 18.21 | 0.568 | 0.445 | 18.86 | 0.593 | 0.412 | 19.54 | 0.612 | 0.388 |
| Mip-Splatting \[69\] | 17.97 | 0.536 | 0.450 | 18.24 | 0.579 | 0.438 | 18.63 | 0.588 | 0.414 |
| AnySplat \[20\] | 20.51 | 0.620 | **0.347** | 19.24 | 0.601 | 0.399 | 19.18 | 0.605 | 0.397 |
| **WorldMirror** | **20.88** | **0.640** | 0.360 | **20.62** | **0.626** | **0.370** | **20.36** | **0.630** | **0.375** |

| **Method** | **Prior-Type** | **RealEstate10K** (2 views) | **DL3DV** (2 views) |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-5 (r)6-8 |  | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ | PSNR $\uparrow$ | SSIM $\uparrow$ | LPIPS $\downarrow$ |
| NoPoSplat \[65\] | Intrinsics | **25.06** | **0.836** | 0.164 | 19.00 | 0.575 | 0.350 |
| AnySplat \[20\] | None | 18.01 | 0.602 | 0.207 | 13.56 | 0.368 | 0.338 |
| WorldMirror | None | 23.48 | 0.805 | 0.124 | 18.41 | 0.582 | 0.270 |
| WorldMirror | Intrinsics | 23.89 | 0.826 | **0.113** | **19.08** | **0.636** | **0.250** |

## B.3 Novel view synthesis with optimization

Although recent feed-forward pipelines are capable of synthesizing competitive 3D Gaussian splats (3DGS) within seconds, they inevitably suffer from errors introduced by single-pass predictions, such as suboptimal Gaussian placement and appearance. We hypothesize that incorporating a brief post-optimization stage—initialized with either our predicted point cloud or 3DGS primitives—can significantly refine both geometry and appearance at only modest additional cost, thereby accelerating the convergence of 3DGS training and enhancing rendering quality.

As shown in Tab. 8, we compare (i) feed-forward baselines and (ii) post-optimization with 3,000 or 1,000 iterations, initialized either from a random point cloud or from feed-forward 3DGS primitives. The camera parameters for optimizing 3DGS are obtained from the feed-forward outputs of the chosen method. Our predicted point cloud, camera, and 3DGS primitives provide a robust and high-quality initialization for 3DGS optimization, significantly accelerating the training process and consistently surpassing baseline methods across all metrics.

## B.4 Novel view synthesis with large-scale multi-view inputs

We evaluate novel view synthesis with 100, 150, and 200 input views on the MatrixCity dataset \[28\]. Following AnySplat \[20\], we use a resolution of $448\times448$ for all methods and compare *WorldMirror*  with AnySplat \[20\], 3D-GS \[25\], and Mip-Splatting \[69\]. As shown in the Tab. 10, the experiment demonstrates that our method generalizes far beyond the maximum of 24 input views used during training, and achieves superior performance to both feed-forward and optimization-based approaches, without any post-processing or additional refinement.

## B.5 Novel view synthesis in the two-view setting

We conduct two-view NVS experiments on both RealEstate10K \[73\] and DL3DV \[29\] compared with NoPoSplat \[65\]. NoPoSplat takes inputs at a resolution of $256\times256$, whereas AnySplat \[20\] and *WorldMirror* use input images at $406\times406$ (center-cropping and resizing to ensure an equivalent receptive field to $256\times256$). All methods are evaluated at $256\times256$ by downsampling the rendered results. As shown in the Tab. 11, our model is not trained specifically on RealEstate10K for the two-view setting, yet it achieves performance comparable to NoPoSplat across most metrics. Moreover, when compared to AnySplat, which more closely matches our training configuration, our method substantially outperforms it.

| **Prior Type** | **Noise Level** | **7S-Acc.** $\downarrow$ | **7S-Comp.** $\downarrow$ | **DTU-Acc.** $\downarrow$ | **DTU-Comp.** $\downarrow$ |
|:---|:---|:--:|:--:|:--:|:--:|
| None (baseline) | - | 0.044 | 0.050 | 0.982 | 1.486 |
| Pose (Rotation) | 0° (clean) | **0.022** | **0.035** | **0.966** | 1.502 |
|  | 20° | 0.023 | **0.035** | 0.976 | 1.483 |
|  | 40° | 0.025 | 0.036 | 1.017 | **1.466** |
| Pose (Translation) | $\sigma=0.0$ (clean) | **0.022** | **0.035** | **0.966** | 1.502 |
|  | $\sigma=0.05$ | **0.022** | **0.035** | 0.967 | 1.503 |
|  | $\sigma=0.1$ | 0.024 | 0.036 | 0.967 | 1.503 |
| Intrinsics | $1.0\times$ (clean) | 0.047 | 0.051 | **0.948** | **1.579** |
|  | $0.8\times$ | **0.044** | **0.049** | 1.047 | 1.740 |
|  | $0.6\times$ | 0.051 | 0.054 | 2.691 | 1.830 |
| Depth | $\sigma=0.0$ (clean) | **0.058** | **0.060** | **0.790** | **0.977** |
|  | $\sigma=0.05$ | **0.058** | 0.061 | 0.795 | 0.980 |
|  | $\sigma=0.1$ | 0.064 | 0.071 | 1.387 | 1.820 |

![](images/2a607a6e4e36cf3bb6c76603722dfc737a37c8d3366d331ea815d0622eb19c8e.webp)

Figure 6: **Geometric Priors Boosts Model’s Feed-Forward Performance across All Tasks.** Incorporating a single modality not only enhances predictions for its corresponding task but also improves performance across other tasks. This suggests that modal information enables the model to develop a more comprehensive understanding of the overall geometry.

## B.6 Additional experiments under different input configurations

To demonstrate the benefits of incorporating priors into model predictions, we evaluate model performance across various input configurations. We present four key metrics: the inlier ratio at a relative threshold of 1.03% of points and depths, the area under the curve at a 5° error threshold (AUC@5), and the average focal error in pixels, measured across the ETH3D \[44\] and DTU \[19\] datasets. As shown in Fig.6, incorporating even a single modality prior yields dual benefits: it enhances both the corresponding task prediction and the model’s capacity to infer other geometric attributes.

# C Additional Ablation Studies

## C.1 Curriculum Learning vs. Joint Training

To validate our decoupled training strategy, we compare it against a joint training baseline in which the geometry backbone and all heads are optimized simultaneously from the outset. For a fair comparison under time constraints, both variants are trained for 32,500 steps on 32 GPUs. As reported in Tab. 13, our decoupled strategy consistently outperforms joint training across nearly all benchmarks.

| **Strategy** | **7S-Acc $\downarrow$** | **7S-Comp $\downarrow$** | **NRGBD-Acc $\downarrow$** | **NRGBD-Comp $\downarrow$** | **DTU-Acc $\downarrow$** | **DTU-Comp $\downarrow$** | **RE10K PSNR $\uparrow$** | **DL3DV PSNR $\uparrow$** |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Joint Training | 0.048 | 0.077 | 0.084 | 0.085 | 1.264 | **1.792** | 20.12 | 20.31 |
| Decoupled (Ours) | **0.043** | **0.049** | **0.041** | **0.045** | **1.017** | 1.780 | **20.62** | **20.92** |

Table 13: **Ablation study comparing our decoupled training strategy against joint training.** Lower is better for all error metrics ($\downarrow$); higher is better for PSNR ($\uparrow$). Best results are in **bold**.

## C.2 Sensitivity Analysis on Prior Dropout Probability

The prior dropout probability $p$ governs the proportion of training iterations in which depth and normal priors are randomly withheld from the model, thereby encouraging robustness to missing or unavailable priors at inference time. To characterize the sensitivity of our approach to this hyperparameter, we perform a systematic sweep over $p \in \{0.0, 0.3, 0.5, 0.7, 1.0\}$ and evaluate each configuration under two inference regimes: *no-prior* (all priors withheld) and *all-prior* (all priors provided). Results are summarized in Tab. 14.

| **Dropout $p$** | **No Prior: 7S-Acc $\downarrow$** | **No Prior: DTU-Acc $\downarrow$** | **All Priors: 7S-Acc $\downarrow$** | **All Priors: DTU-Acc $\downarrow$** |
|:---|:--:|:--:|:--:|:--:|
| 0.0 (always on) | 0.068 | 1.356 | **0.015** | **0.698** |
| 0.3 | 0.049 | 1.042 | 0.019 | 0.728 |
| 0.5 (Ours) | **0.044** | **0.982** | 0.018 | 0.735 |
| 0.7 | 0.044 | 0.989 | 0.021 | 0.753 |
| 1.0 (always off) | 0.047 | 0.985 | 0.049 | 0.988 |

Table 14: **Sensitivity analysis on the prior dropout probability $p$.** Performance is reported under both no-prior and all-prior inference conditions. Lower is better for all accuracy metrics ($\downarrow$). Best results are in **bold**.

# D Robustness to Noisy or Low-Quality Priors

To evaluate the robustness of our method to noisy or low-quality priors, we conducted comprehensive experiments with controlled noise injection across different prior types. Following Pow3R \[18\], we designed realistic noise patterns that simulate real-world sensor inaccuracies and calibration errors.

**Noise injection settings.** For Camera Pose, we follow Pow3R and apply rotational noise by rotating the rotation matrix clockwise by 0° (clean), 20°, and 40°. In addition to rotation errors, we also consider isotropic Gaussian noise on the camera translation component with standard deviation $\sigma=0.0$ (clean), $0.05$, and $0.1$. For Camera Intrinsics, we follow Pow3R and scale the intrinsic parameters by factors of $1.0\times$ (clean), $0.8\times$, and $0.6\times$. For Depth Prior, we apply pixel-wise multiplicative noise to depth maps by scaling each pixel with a random factor $\sim \mathcal{N}(1.0, \sigma)$, where $\sigma=0.0$ (clean), $0.05$, and $0.1$. We evaluate reconstruction quality on 7-Scenes and DTU datasets, comparing against the baseline model without any priors (None). The results are shown in Tab. 12.

Our model exhibits graceful performance degradation as noise increases, indicating robust feature learning. Even with moderate noise (20° rotation, $0.8\times$ intrinsics, $\sigma=0.05$ depth), noisy priors still provide meaningful guidance compared to the no-prior baseline in many cases. Camera pose priors show strong robustness up to 20° rotation error, maintaining better performance than the baseline. Depth priors are more sensitive to noise due to direct geometric guidance, but still maintain reasonable performance with $\sigma=0.05$. These results demonstrate that *WorldMirror* can effectively leverage imperfect priors while maintaining robustness to various noise levels.

# E More Analysis of Depth Prior Design

## E.1 Depth Prior Injection: Addition vs. Concatenation

We compared two depth prior injection strategies to validate our design choice: (1) Concat: Concatenate depth features with image tokens along the token dimension; (2) Addition (Ours): Directly add depth features to image tokens. The quantitative comparison is presented in Tab. 15.

| **Depth Input** | **7S-Acc.** $\downarrow$ | **7S-Comp.** $\downarrow$ | **DTU-Acc.** $\downarrow$ | **DTU-Comp.** $\downarrow$ | **Inference Time (s)** $\downarrow$ | **TFLOPs** $\downarrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Concat | 0.06 | 0.07 | 0.82 | 0.98 | 0.11 | 1.74 |
| Addition (Ours) | **0.06** | **0.06** | **0.79** | **0.97** | **0.09** | **1.14** |

Addition achieves superior accuracy with optimal efficiency, while concatenation increases computational cost by 52.6% with comparable performance. Token addition offers two advantages: (1) Enhanced Spatial Alignment: Direct addition maintains pixel-wise correspondence between depth and image features, enabling more effective feature integration. (2) Computational Efficiency: Additive fusion introduces minimal overhead, avoiding expensive attention operations that would increase computational costs.

## E.2 Depth Normalization and Scale Information

To demonstrate that depth prior normalization improves relative geometry, we conduct an ablation study comparing normalized vs. unnormalized depth inputs on 7-Scenes and DTU datasets, as shown in Tab. 16.

| **Depth Input** | **7S-Acc.** $\downarrow$ | **7S-Comp.** $\downarrow$ | **7S-NC1** $\uparrow$ | **7S-NC2** $\uparrow$ | **DTU-Acc.** $\downarrow$ | **DTU-Comp.** $\downarrow$ | **DTU-NC1** $\uparrow$ | **DTU-NC2** $\uparrow$ |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Unnormalized | 0.11 | 0.12 | 0.66 | 0.67 | 2.60 | 5.96 | 0.52 | 0.51 |
| Normalized (Ours) | **0.06** | **0.06** | **0.77** | **0.78** | **0.79** | **0.97** | **0.70** | **0.71** |

The substantial improvement demonstrates that normalized depth effectively provides geometric priors for better relative-scale reconstruction. We hypothesize this is because normalization offers several key advantages: (1) Consistent Feature Range: Normalization maps depth values from diverse scenes with varying absolute scales into a unified \[0,1\] range, enabling the model to learn consistent depth-to-geometry mappings across different environments. (2) Improved Training Stability: Unnormalized depth values can vary by orders of magnitude across scenes, leading to unstable gradients during training. Normalization mitigates this issue by providing a bounded input space.

# F More Details of Training and Inference

## F.1 GPU Memory Requirements for Multi-View Processing

We evaluate the GPU memory requirements on a single H20 GPU with input resolution of $518 \times 378$. The results are shown in Tab. 17.

| **N Views** | **Camera** | **Pointmap** | **Depth** | **Normal** | **3DGS** |
|:-----------:|:----------:|:------------:|:---------:|:----------:|:--------:|
|      1      |   5.441    |    4.759     |   4.759   |   4.759    |  4.761   |
|      4      |   5.658    |    4.976     |   4.976   |   4.976    |  4.989   |
|     16      |   6.512    |    5.988     |   5.976   |   5.988    |  7.588   |
|     64      |   9.960    |    9.277     |   9.277   |   9.277    |  17.816  |
|     256     |   23.732   |    23.050    |  23.050   |   23.050   |  60.540  |
|     512     |   42.102   |    41.421    |  41.421   |   41.421   |   OOM    |

The memory consumption scales approximately linearly with the number of input views for most prediction tasks (camera, pointmap, depth, normal), growing from $\sim$5GB for single-view to $\sim$23GB for 256 views. However, the 3D Gaussian Splatting task exhibits significantly higher memory usage (60.5GB for 256 views), primarily due to additional convolutional layers in the GS head that decode high-dimensional Gaussian attributes (position, rotation, scaling, opacity, spherical harmonics) from dense feature maps. Further memory reduction could be achieved through optimized attention mechanisms and more compact 3D representations, following recent approaches like FastVGGT \[45\] and ReSplat \[61\], which we leave for future work.

## F.2 Maximum Number of Input Views

We evaluate the maximum number of input views that our model can handle on a single H20 GPU with input resolution of $518 \times 378$. The results are shown in Tab 18.

| **Task**      | **Camera** | **Pointmap** | **Depth** | **Normal** | **3DGS** |
|:--------------|:----------:|:------------:|:---------:|:----------:|:--------:|
| **Max Views** |    1024    |     1024     |   1024    |    1024    |   360    |

Most dense prediction tasks (camera, pointmap, depth, normal) can handle up to 1024 input views, while 3D Gaussian Splatting is limited to 360 views due to its higher memory footprint from decoding high-dimensional Gaussian attributes.

## F.3 Training Time (Wall-Clock)

We provide the wall-clock training time for full transparency and reproducibility. Our training was conducted on 32 NVIDIA H20 GPUs with gradient checkpointing for memory efficiency, Flash Attention v3 for accelerated attention computation, and mixed precision training (BF16).

The complete training process consists of two sequential stages. Stage 1 trains the dense prediction heads and requires approximately 42 hours of wall-clock time. Stage 2 trains the 3D Gaussian Splatting head and takes approximately 28 hours. The total end-to-end training time amounts to approximately 70 hours. Further acceleration could be achieved through advanced optimization techniques such as model parallelism (e.g., FSDP), FP8 precision training, or compiler-level optimizations (e.g., torch.compile).

## F.4 Inference Speed and Practical Usability.

We agree that a systematic comparison under uniform hardware is crucial. We provide median inference times on a single NVIDIA H20 GPU at a resolution of $518\times378$. The results are shown in Tab. 19.

| **Method** | **4 views** | **16 views** | **64 views** | **Tasks** |
|:---|:--:|:--:|:--:|:--:|
| VGGT | 218.1 | 967.3 | 7158.2 | Camera + Points + Depths |
| Pi3 | 210.2 | 908.6 | 6029.5 | Camera + Points + Depths |
| *WorldMirror*  (Geo) | 218.3 | 963.4 | 7192.2 | Camera + Points + Depths |
| *WorldMirror*  (Full) | 278.9 | 1196.2 | 8134.9 | All 5 Tasks |

Table 19: **Inference speed comparison across different methods and view counts.** Median inference times are measured in milliseconds.

As shown in Tab. 19, *WorldMirror*  (Geo) matches VGGT’s latency, indicating that our prior injection adds negligible computational cost. The full model introduces $\sim$13% overhead at 64 views but completes all five tasks in a single forward pass. Regarding practical usability, the 3DGS head is modular and on-demand. At 64 views, the Geo model uses 9.96 GB of memory, while the Full model uses 17.82 GB; both fit comfortably on a single GPU. Furthermore, techniques such as chunked rendering or efficient attention mechanisms \[13, 45\] can be employed to further reduce memory consumption for higher view counts.

# G Limitations and Future Works

Despite the promising results achieved by our approach, several limitations remain. First, our method demonstrates suboptimal performance on dynamic scenes and autonomous driving environments \[30\], primarily due to the under-representation of such data in our training distribution. We plan to address this through strategic dataset expansion to enhance model generalization \[56\]. In addition, incorporating physical motion priors \[37\] to enhance the model’s capability in dynamic environments represents a promising direction for future research. Additionally, our current implementation supports input resolutions ranging from 300 to 700 pixels and cannot effectively handle scenarios where the number of input views reaches into the thousands. This constraint becomes particularly apparent when running on consumer-grade GPUs. Future work will explore computational optimizations \[50\] to improve model efficiency and enable processing of longer visual sequences with reduced memory requirements.

# H More Visual Results

## H.1 Novel view synthesis

In Fig. 8, we present additional results of feedforward Gaussians and their corresponding novel view renderings. Whether the input consists of AI-generated videos or real multi-view images, our method consistently infers 3D Gaussian splatting with plausible geometric structures and renders high-quality novel view images. This demonstrates that our model generalizes effectively across diverse input scenarios.

## H.2 Point map reconstruction

We provide additional visual comparisons of point map reconstruction in Fig. 9 and Fig. 10. Fig. 9 features selected scenes from 7-scenes, NRGBD, and DTU datasets, where comparisons with ground truth reveal that *WorldMirror* produces more consistent reconstructions, particularly when processing sparse viewpoints that require inference of spatial distributions. In Fig. 10, we evaluate model performance on in-the-wild images by processing both video generation model outputs and real-world multi-view captures. The results demonstrate that *WorldMirror* generates geometrically coherent and plausible reconstructions across these diverse inputs, highlighting its strong generalization capabilities.

# I Other Applications

## I.1 Surface Reconstruction.

*WorldMirror* supports high-quality 3D surface reconstruction with the predicted smooth normal maps. As shown in <span style="color: black">Fig. 7</span>, by leveraging the predicted normals instead of traditional geometric normal estimation from point clouds, *WorldMirror*  produces a cleaner surface with sharp details via Poisson surface reconstruction \[22\].

![](images/0b8d884e6d6b200a288b5475e6d29f4f6134a04c67e33545b173bad423dd8340.webp)

Figure 7: ***WorldMirror*  Improves Surface Reconstruction with Predicted Normal Maps.**

![](images/9051bfed2ab8ac6cb9ffcdbd3b2b785d1671c670fbc3ac5a4e8638a9031b9c6b.webp)

Figure 8: **Visual Results of Feed-Forward 3D Gaussians Generated by *WorldMirror*.**

![](images/f41d1e6c472a4d47b9132cafd39539cd3f30619a208b32f1dafd34fba2ae5dac.webp)

Figure 9: **Visual Comparisons on 7-Scenes, NRGBD, and DTU datasets.** *WorldMirror* delivers superior reconstruction fidelity compared to VGGT, effectively capturing spatial relationships within scenes while producing geometrically coherent structures.

![](images/2e17d2913d77a0afe9be7cfbf16a4b1f654c7a2d3f7f00bee8a9aeeb647f91e6.webp)

Figure 10: **Visual Comparisons of In-The-Wild Multi-View 3D Reconstruction.** *WorldMirror* delivers superior reconstruction fidelity with in-the-wild images as input, generating more plausible results in challenging scenarios compared to VGGT. Our approach effectively resolves complex spatial arrangements and maintains geometric consistency even when confronted with difficult viewing conditions, occlusions, or intricate environmental structures.
