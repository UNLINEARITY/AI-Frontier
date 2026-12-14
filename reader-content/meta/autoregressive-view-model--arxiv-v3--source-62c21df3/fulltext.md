---
id: meta:autoregressive-view-model--arxiv-v3--source-62c21df3
title: Autoregressive View Model
source_url: https://arxiv.org/abs/2611.23417v3
source_sha256: 62c21df384485a09a2a00587fcc204d3d0e1c0202cc30d160cd21af40046e9c7
arxiv_id: 2611.23417
arxiv_version: v3
arxiv_eprint_sha256: b1f5b2d8690e662ea8b21a4239a68dbec9700c883942cd4c9f1da1e158338b09
arxiv_main_tex: main.tex
---
# Autoregressive View Model

Jensen (Jinghao) Zhou, Samuel Rota Bulo, Denis Rozumny, Duncan Zauss, Peter Hedman, Nikhil Keetha, Philip Torr, Christian Rupprecht, Andrea Vedaldi, Peter Kontschieder

November 18, 2026

![](images/508bf155aefbb7969b143be3b710f7eb728f997560bf274cdeef3ffcbfb004fd.webp)

![](images/7f698ecfbcf475c102b797d3e6a7dacec6a0d869147f7ad2df2e2e97838cafe9.webp)

Figure 2: **AVM capabilities.** The same model handles different input and output settings through a unified in-context interface. It uses context ranging from a single image to dense image sets and synchronized video streams, supporting camera control, event prompting, and long-horizon revisits in static and dynamic scenes. Each row shows context views (left), their camera poses and the requested trajectory (center), and target views (right).

# 1 Introduction

We seek to generate a video of a complex 3D scene along a requested virtual camera trajectory, given one or more images or videos of the scene. The model must reconstruct observed regions, synthesize newly visible content as the camera moves, and stay consistent with both the inputs and its own earlier outputs on revisits. Reconstruction methods such as neural radiance fields \[55\] and 3D Gaussian splatting \[39\] fit 3D-consistent representations to the input views and depend on dense captures for faithful rendering across viewpoints. Video generators \[5\] can synthesize unseen content but may drift from the inputs and earlier outputs as trajectories lengthen. Consistency becomes harder still once inputs and outputs accumulate more views than the model can condition on at once.

We present the *Autoregressive View Model* (AVM), which generates a scene as a stream of views without constructing an explicit 3D representation. Through a unified in-context interface, AVM generates short clips along a requested camera path, conditioning on posed images or videos as *prefill* and on earlier generated views as *history*. Visual context grounds reconstruction and interpolation, while a pretrained video prior supports extrapolation into unseen regions. AVM retrieves views by camera pose or timestamp from a shared pool of prefill and history, keeping each target’s active context bounded even with dense inputs or long histories (Section 4). Retrieval keeps earlier views accessible beyond the local window, persistent input views anchor style and content, and recent motion context supports temporal continuity. By varying the context, one model can reconstruct, explore, and revisit a scene.

We fine-tune a pretrained video diffusion transformer with flow matching in an *$N$-in-1-out* formulation, where $N$ context slots condition one target clip. We then derive a causal model, initialized off-policy with teacher and diffusion forcing and tuned on its own rollouts. Distribution matching distillation and an adversarial loss improve photorealism and reduce denoising steps. Context-augmented distillation conditions on prefill and history just as inference does, and training on longer rollouts limits drift (Section 3.3). We train on approximately 8M scenes and video clips from real-world captures and synthetic renderings (Section 3.4).

We evaluate generation capacity and scene persistence (Section 5). From one input image, AVM achieves strong visual quality, and its camera control rivals that of view-synthesis models while substantially outperforming world models (Table 2). AVM also supports sparse reconstruction from images and 4D reconstruction from video. Retrieval improves long-horizon revisits, where AVM leads on five of six metrics (). Text alignment and dynamic degree remain limitations. Figure 2 shows how AVM handles dense inputs and long generated histories.

In summary, our contributions are: 1) unified in-context training for generation, reconstruction, and long-horizon consistency across base training and causal tuning, 2) unified context management and retrieval from prefill and history to support 3D consistency during generation, and 3) a unified benchmark protocol for generation capacity and scene persistence across single-image, multi-image, video, and generated history contexts.

# 2 Related Work

| **Method** | **Context** | **Space** | **Time** | **Text** | **Causal** |
|:---|:--:|:--:|:--:|:--:|:--:|
| **View-synthesis models** |  |  |  |  |  |
| GEN3C \[63\] |   |  |   | <span style="color: DC3545"></span> | <span style="color: DC3545"></span> |
| Gen3R \[32\] |  | (, ) |  | <span style="color: 228B22"></span> | <span style="color: DC3545"></span> |
| SEVA \[106\] |  | (, ) |  | <span style="color: DC3545"></span> | <span style="color: DC3545"></span> |
| ReCamMaster \[3\] |  | (, ) |  | <span style="color: 228B22"></span> | <span style="color: DC3545"></span> |
| **World models** |  |  |  |  |  |
| LingBot-World \[64\] |  | ( / , ) |   | <span style="color: 228B22"></span> | <span style="color: 228B22"></span> |
| HY-WorldPlay 1.5 \[34\] |  | (, , ) |   | <span style="color: 228B22"></span> | <span style="color: 228B22"></span> |
| DreamX-World \[18\] |  | (, ) |   | <span style="color: 228B22"></span> | <span style="color: 228B22"></span> |
| **AVM** |   | (, ) |   | <span style="color: 228B22"></span> | <span style="color: 228B22"></span> |

Table 1: **Comparison of related work.** Context denotes images (single image , image set ) or videos (single stream , synchronized multi-camera streams ). Space denotes conditioning on action commands (), camera translation (), camera rotation (), or point-cloud renders (); parentheses group jointly used signals, and a slash separates alternative variants. Time denotes static () or dynamic () scenes; Text indicates text-prompt conditioning; Causal indicates an available causal variant.

#### View-synthesis models.

NeRF \[55\] and 3D Gaussian splatting \[39\] typically require dense captures and time-consuming per-scene fitting. Feed-forward regression predicts target views directly \[36, 35, 71\] or infers 3D representations \[96, 9, 11\]. Diffusion models also predict views \[23, 106, 89, 32\] or 3D representations \[66, 2\], and can additionally sample plausible unseen content. Conditioning on renders \[85, 87, 80, 15, 98\] or geometric features \[37, 41\] can improve 3D consistency. 4D novel view synthesis must preserve dynamics across viewpoints given single-camera captures \[3, 63, 82, 86, 79\] or synchronized multi-camera captures \[7, 42, 53\]. AVM supports text-conditioned generation of static and dynamic scenes from posed image sets or synchronized video (Table 1). Causal tuning enables interactive streaming with few-step denoising and key–value (KV) cache reuse across blocks.

#### World models.

World models generate driving video, game frames, and interactive observations from inputs such as actions, text prompts, and a starting image or video prefix \[28, 8, 77, 33, 108, 64, 34\]. As rollouts grow longer, the camera can revisit locations whose earlier views lie outside the model’s local context. For scene consistency on revisits, models maintain rolling caches \[64\], condition on 3D renderings \[88\], encode history as 3D-aware latents \[99\], or retrieve frames (by view overlap \[18, 72, 97\], position and yaw \[12\], or point-cloud covisibility \[68\]). Likewise, AVM aims to preserve long-horizon scene consistency through a unified in-context interface that retrieves prefill and history views for image-based reconstruction and revisits.

#### Efficient video generation.

Repeated denoising over long spatiotemporal sequences motivates several ways to accelerate video diffusion: 1) sparsifying attention with local windows \[102\], selected blocks \[103\], or causal masks that block future frames or chunks and enable streaming with KV caching \[76, 31, 95\] as in autoregressive language models, 2) distilling for fewer denoising steps via consistency along sampling trajectories \[44, 76\] or distribution matching \[93, 95, 107\], and 3) applying inference-specific optimizations \[104, 50, 100\]. AVM starts causal tuning with teacher and diffusion forcing \[10\], then distills on-policy for few-step generation.

# 3 Modeling

The architecture (Section 3.1) jointly models context latents $\mathbf z_0^{\mathrm{ctx}}$ and target latents $\mathbf z_0^{\mathrm{tgt}}$. We first train the base model (Section 3.2) and then apply causal tuning (Section 3.3); both stages share a unified data pipeline (Section 3.4).

## 3.1 Architecture

![](images/8d8b6e8665a85ed1c8704e79f71dbb3d1281652f9384ee35640131025ad7fc17.webp)

Figure 3: **In-context learning.** AVM uses an *<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math>-in-1-out* formulation, conditioning one target video clip on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> context slots. *Consolidated* context (e.g., image #1, image #2, video clip #1) uses views from one scene without timestamps; *synced* context (e.g., synced clip #1) provides simultaneous views from another camera at target timestamps. The transformer processes context and target slots in one sequence.

#### Diffusion transformer.

AVM fine-tunes a pretrained image-to-video diffusion transformer with 14 billion parameters. A spatiotemporal variational autoencoder (VAE) maps images and videos to latents $\mathbf z_0$, with each latent representing an $8\times8\times4$ video block. At diffusion timestep $t\in[0,1]$, the transformer ingests noisy latents $\mathbf z_t=(1-t)\mathbf z_0+t\boldsymbol\epsilon$, where $\boldsymbol\epsilon\sim\mathcal N(0,I)$. The transformer processes the concatenated latents $[\mathbf z_t^{\mathrm{ctx}};\mathbf z_t^{\mathrm{tgt}}]$, as illustrated in Figure 3. It uses FlashAttention \[100\] for full attention (as in base training and on-policy causal tuning) and FlexAttention \[17\] for sparse attention (as in off-policy causal tuning). Training uses BF16 mixed precision, fully sharded data parallelism (FSDP2) \[60\], context parallelism (CP) with Ring Attention \[49\], and selective activation checkpointing \[59\].

#### Conditioning.

For each slot $i$, we concatenate the $C$-channel noisy latent $\mathbf z_{i,t}$, the $C$-channel reference latent $\mathbf c_i$, and the binary context mask $\mathbf m_i$ as $\mathbf x_{i,t}=[\mathbf z_{i,t}\Vert\mathbf c_i\Vert\mathbf m_i]$. We set $\mathbf c^{\mathrm{ctx}}=\mathbf z_0^{\mathrm{ctx}}$ and $\mathbf m^{\mathrm{ctx}}=\mathbf 1$ for the context slots, while $\mathbf c^{\mathrm{tgt}}=\mathbf m^{\mathrm{tgt}}=\mathbf 0$ for the target slots. This gives $2C+1$ input channels for patch embedding. For camera pose conditioning, we use metric-scale camera poses in their original world coordinates. For translation (), we use rotary position embeddings (RoPE) \[70\] applied to the self-attention queries and keys; for rotation (), we add absolute position embeddings (APE) derived from pixel-aligned camera rays to the patch embeddings. RoPE keeps conditioning in distribution for large absolute coordinates, while ray embeddings retain orientation cues. We add sinusoidal position embeddings (SinPE) for timestamps to the patch embeddings. Timestamps remain constant for static scenes () and increase monotonically for dynamic scenes (), with a randomly sampled offset during training. T5 \[62\] encodes text prompts for cross-attention.

## 3.2 Training Objective

The model predicts the flow field $\hat{\mathbf v}_{i,t}$ at each slot $i$, with ground truth $\mathbf v_{i,t}=\boldsymbol\epsilon_i-\mathbf z_{i,0}$. The flow-matching loss \[48\] is $\mathcal L_{\mathrm{FM}}=\mathbb E\|\hat{\mathbf v}-\mathbf v\|_2^2$, with the expectation taken over slots, timesteps, and noise draws.

#### In-context learning.

In-context learning lets language models adapt to examples without test-time parameter updates \[6\]. AVM applies this principle through an *$N$-in-1-out* formulation: $N$ context slots act as spatial prompts for one target video clip. Images \[106, 23\] or video clips of the same scene provide *consolidated* context; timestamps are discarded and temporal indices set to 0. Camera streams at target timestamps provide *synced* context \[3\], sharing the target views’ temporal indices. Occasionally, initial frames of the target clip provide *prefix* context for start-frame or motion conditioning during chunk-wise autoregressive generation \[76\] (see Section 4). Context and target views are concatenated into one sequence, as shown in Figure 3.

#### Error recycling.

Error-recycling fine-tuning (ERFT) \[45\] exposes the model to its own errors to reduce error accumulation in long chunk-wise rollouts (e.g., those used as supervision for subsequent on-policy causal distillation). At timestep $t$, the error $\mathbf e=-t(\hat{\mathbf v}^{\mathrm{tgt}}-\mathbf v^{\mathrm{tgt}})$ is stored in a timestep-binned memory bank. Later batches add stored errors to the noisy latents at all slots, $\tilde{\mathbf z}_t=\mathbf z_t+(1-t)\mathbf e$, and to the reference latents at context slots only, $\tilde{\mathbf c}^{\mathrm{ctx}}=\mathbf c^{\mathrm{ctx}}+\mathbf e$. A batch receives no recycled error with probability $p$ (set to $0.5$ in practice).

## 3.3 Causal Tuning

After base training, we use off-policy tuning as an initialization stage, followed by on-policy tuning on the model’s own rollouts of varying length.

#### Off-policy tuning.

We retain the flow-matching objective with ERFT from Section 3.2 and initialize causal tuning with a mixture of teacher forcing (TF) \[84\] and diffusion forcing (DF) \[10\]. TF conditions on clean copies of the preceding blocks but halves the effective context length \[31\]. DF conditions on noisy preceding blocks, creating a train–test mismatch with the denoised history used at inference \[107\]. AVM mixes TF and DF to limit this mismatch while exposing the model to imperfect context \[76\]. *Prefix* context (Section 3.2) is intrinsic to TF and can also be used with DF; Figure 8 illustrates the attention patterns.

#### On-policy tuning.

We continue to tune the model on its own rollouts using distribution matching distillation (DMD) \[94\] and an adversarial loss \[93, 24\] to sharpen the model’s output distribution and improve photorealism. Few-step sampling with KV caching and classifier-free guidance (CFG) folding \[31\] enables fast rollouts. To reduce error accumulation and encourage scene persistence over long horizons, we tune on rollouts of gradually increasing length \[90, 14\], with reflected and synthetic camera trajectories (Section B). Distillation mirrors sampling (Section 4): 1) context-augmented distillation \[13, 34\] conditions supervision on prefill and history views (Figure 9), and 2) per-sample CFG distillation uses distinct guidance for static and dynamic scenes. Table 6 ablates per-sample CFG distillation.

## 3.4 Data Modeling

#### Data sources.

We train on $\sim$6M labeled scenes and $\sim$2M unlabeled video clips. Labeled scenes span indoor captures (e.g., ScanNet++ \[92\] and RealEstate10K \[105\]), outdoor captures (e.g., DL3DV \[47\]), posed in-the-wild videos (e.g., SpatialVID \[83\]), object videos (e.g., uCO3D \[51\]), synthetic environment renderings (e.g., Aria Synthetic Environments \[1\], ParallelDomain-4D \[78\], BlendedMVS \[91\], MVS-Synth \[29\], and Spring \[54\]), game renderings, synchronized multi-camera video (e.g., MultiCamVideo \[3\]), and cubemap renderings (e.g., Poly Haven \[58\]). Labeled scenes have metric-aligned camera poses and text annotations. We use the unlabeled, unposed in-the-wild clips for camera-unconditional training to preserve the base video model’s dynamics and text-prompt following. Training uses five-second clips and follows a resolution curriculum, starting at $448\times448$ and then increasing to $720\times1280$.

#### Data augmentation.

Training samples are augmented to improve model robustness. Temporal downsampling, applied only to static-scene videos, lets fixed-length video clips span longer, more complex camera trajectories. FLUX edits \[21\] manipulate objects or transfer style in images, encouraging coherent target views despite inconsistencies across context images. Original and augmented inputs are randomly mixed during training.

#### Data loading.

For each batch, a weighted sampler selects a task request specifying image count, video count, clip length, and conditioning scheme. The request is routed to a matching dataset pool and is shared across the batch; batch size is set per request. VAE latents for images and videos and T5 \[62\] embeddings for text are precomputed offline.

# 4 Sampling

AVM samples view streams autoregressively, retrieving prefill and history views to condition target-view generation.

#### Autoregressive generation.

Both the base and causal models can generate long videos autoregressively. Let $L^{\mathrm{win}}=L^{\mathrm{mot}}+L^{\mathrm{tgt}}$ denote the length of a local latent window: $L^{\mathrm{mot}}$ is the length of the *motion* context, which supports temporal continuity, and $L^{\mathrm{tgt}}$ is the target length. The base model generates each target *chunk* conditioned on *motion* context from the previous chunk (e.g., $L^{\mathrm{mot}}=2$, $L^{\mathrm{tgt}}=19$) and reprocesses its selected context latents at every chunk. The causal model generates shorter target *blocks* within a fixed-size attention window (e.g., $L^{\mathrm{mot}}=15$, $L^{\mathrm{tgt}}=3$) and reuses past states from a KV cache.

r.48

#### Context management.

AVM assembles a bounded context for each target, supporting diverse input and output regimes even with large prefill or history (e.g., dense view prefilling and long-horizon consistency in Figure 2). As shown in Figure 4, *sink* and *retrieved* context precede a local window of recent *motion* context and target views, giving a sequence length of $L=L^{\mathrm{sin}}+L^{\mathrm{rtr}}+L^{\mathrm{win}}$. AVM retrieves views from the prefill and history pool and can retain prefill views as sink context to preserve input style and content throughout generation. At each forward pass, AVM reassigns temporal indices \[52, 34\]: retrieved views by context type (see below), sink views at 0, and motion and target views as one consecutive segment.

During prefilling, the causal model fills its KV cache with one forward pass at zero noise per input block. During streaming, the causal model reuses sink, retrieved, and motion KV states for all denoising steps of each target block, then runs one extra pass on the denoised block to cache its KV states for later use as motion context and, beyond the local window, for retrieval. Retrievable KV states can be offloaded to the CPU and loaded back onto the GPU when selected.

#### Context retrieval.

At each autoregressive step, AVM retrieves context using per-view metadata. 1) Camera poses identify spatially adjacent views as *consolidated* context, with temporal indices reassigned to 0. Section E details the selection, and Figure 10 compares $L^{\mathrm{rtr}}$ across policies. 2) Timestamps identify temporally aligned views as *synced* context, with temporal indices matching the corresponding targets. 3) Other retrieval cues, such as geotags on Internet images, are left for future study. Table 6 ablates retrieval.

| Method | Dimension | **Controllability** | **Visual Quality** | **Dynamics** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| (lr)3-10(lr)11-17(l)18-20 | Metric | Camera$\uparrow$ | Rot.$\downarrow$ | Trans.$\downarrow$ | Obj.$\uparrow$ | Text$\uparrow$ | Aesth.$\uparrow$ | Image$\uparrow$ | FID$\downarrow$ | VMAF$\uparrow$ | DSim$\downarrow$ | Acc.$\uparrow$ | Deg.$\uparrow$ | Smooth.$\uparrow$ |  |  |  |  |  |
| (lr)3-4(lr)5-6(lr)7-8(lr)9-9(lr)10-10(lr)11-12(lr)13-14(lr)15-15(lr)16-16(lr)17-17(lr)18-18(lr)19-19(l)20-20 | Split | D | Ws | D | Ws | D | Ws | Ws | Ws | D | Ws | D | Ws | D | D | D | Wd | Wd | Wd |
| **View-synthesis models** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| GEN3C \[63\] | 68.92 | 83.74 | 8.22 | 1.55 | 0.091 | 0.087 | 40.62 | 33.09 | 0.463 | 0.496 | 44.69 | 51.95 | 57.26 | 13.42 | 0.328 | n.a. | n.a. | n.a. |  |
| Gen3R \[32\] | 82.55 | n.a. | 3.25 | n.a. | 0.059 | n.a. | n.a. | n.a. | 0.540 | n.a. | 62.84 | n.a. | 26.33 | 14.83 | 0.139 | n.a. | n.a. | n.a. |  |
| SEVA \[106\] | 97.07 | 68.94 | 0.56 | 1.66 | 0.011 | 0.177 | n.a. | n.a. | 0.531 | 0.542 | 63.12 | 59.82 | 25.04 | 19.08 | 0.124 | n.a. | n.a. | n.a. |  |
| **World models** |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
| LingBot-World \[64\] | 58.45 | 3.91 | 8.17 | 36.23 | 0.099 | 0.464 | 38.75 | 54.07 | 0.544 | 0.602 | 63.88 | 65.34 | 25.04 | 11.91 | 0.121 | 68.75 | 35.55 | 36.59 |  |
| HY-WorldPlay 1.5 \[34\] | 15.86 | 3.16 | 19.23 | 18.71 | 0.283 | 0.484 | 26.25 | 41.41 | 0.546 | 0.502 | 64.70 | 53.64 | 35.71 | 12.86 | 0.151 | 57.48 | 26.28 | 76.54 |  |
| DreamX-World \[18\] | 61.73 | 2.09 | 8.83 | 23.97 | 0.107 | 0.478 | 42.50 | 41.48 | 0.524 | 0.558 | 59.48 | 60.88 | 37.07 | 12.44 | 0.172 | 53.31 | 27.65 | 63.68 |  |
| AVM | 96.48 | 70.67 | 0.65 | 1.71 | 0.013 | 0.172 | 41.88 | 39.65 | 0.544 | 0.580 | 65.40 | 61.56 | 18.69 | 20.47 | 0.109 | 66.36 | 24.88 | 67.72 |  |

#### Classifier-free guidance.

The base model uses 50 Euler steps with CFG. Let $\hat{\mathbf v}_{+}$ and $\hat{\mathbf v}_{-}$ denote the flow predictions under full and reduced conditioning, respectively; the guided flow is $\hat{\mathbf v}_{\mathrm{CFG}}=\hat{\mathbf v}_{+}+(s-1)(\hat{\mathbf v}_{+}-\hat{\mathbf v}_{-})$. For static scenes, $\hat{\mathbf v}_{-}$ omits context and text conditioning, with $s=1.2$ on context views and $s=5$ on target views. For dynamic scenes, $\hat{\mathbf v}_{-}$ omits only text conditioning, with $s=5$ throughout. The causal model uses 4 DDPM-style ancestral steps \[27\] with CFG folded in: during on-policy tuning, per-sample CFG distillation bakes each training example’s static or dynamic guidance into the model (Section 3.3).

# 5 Evaluation

We evaluate AVM on a wide range of generation and reconstruction tasks. Ablations (Section 5.4) test model and sampling choices.

## 5.1 Benchmark

#### Evaluation dimensions and metrics.

A view model must extrapolate beyond observed views, interpolate between them, and maintain scene consistency. We therefore evaluate two complementary dimensions: 1) Generation capacity assesses extrapolation through controllability (camera control and pose errors \[47, 19\], object and text alignment \[19\]), visual quality (aesthetic and imaging scores \[30\], FID \[26\], VMAF \[57\], DreamSim \[22\]), and dynamics (motion accuracy \[19\], dynamic degree and motion smoothness \[30\]); 2) Scene persistence assesses interpolation through reconstruction from prefill views and consistency on revisits to generated history, using PSNR \[47\], SSIM \[81\], LPIPS \[101\], place recognition (VPR) and geometric matching (SP) \[18\], and 3D consistency (3D Cons.) \[19\]. See Section C for the protocol and Section D for metric definitions.

#### Datasets, splits, and task setup.

We detail the datasets, splits, and task settings for generation capacity in Section 5.2 and for scene persistence in Section 5.3.

#### Baselines.

As discussed in Section 2 and compared in Table 1, we evaluate against view-synthesis models (GEN3C \[63\], Gen3R \[32\], SEVA \[106\], and ReCamMaster \[3\]) and world models (LingBot-World \[64\], HY-WorldPlay 1.5 \[34\], and DreamX-World \[18\]). Metrics use generated frames directly unless stated otherwise.

![](images/11b5ecd3ee9fcb1511676a4944443329fc55dad66ea9922caa820c14fd427b9a.webp)

Figure 5: **Qualitative comparison on generation capacity.** We compare AVM with LingBot-World [64], HY-WorldPlay 1.5 [34], and DreamX-World [18]. The rows show camera control (top), text control with two prompt changes (middle), and dynamics (bottom).

## 5.2 Generation Capacity

We compare generation capacity using a starting image as context. For camera controllability and visual quality, we use 1) 141 DL3DV-Benchmark (D) \[47\] scenes with the first 81 frames of each original trajectory; and 2) 26 scenes from the static split (Ws) of WorldScore \[19\] with the 721-frame *translation & rotation* trajectory (see Section A). For text and object controllability, we use 20 separate scenes from the static split, retaining the original 241-frame trajectory and three-segment prompts. For dynamics, we use 32 scenes from the dynamic split (Wd) of WorldScore \[19\], with a static camera and 81 frames.

#### Camera controllability.

Consistent with its view-synthesis formulation, AVM retains precise camera control during autoregressive generation, remaining competitive with view-synthesis models and substantially outperforming world models (70.67 *vs.* the best world model’s 3.91 on the Ws split). Figure 5 likewise shows AVM following the camera trajectory more faithfully.

#### Text and object controllability.

AVM is competitive in object controllability but trails all world-model baselines in text alignment (39.65 *vs.* 54.07 for the best baseline). In Figure 5, the garden-party prompt still produces an indoor room while retaining elements of the input layout, illustrating weak text adherence alongside structural continuity.

#### Visual quality.

AVM retains the strong visual quality of its pretrained image-to-video diffusion model (Section 3.1), outperforming most view-synthesis models and world models across splits, notably in FID (18.69 *vs.* the next-best 25.04 on the D split).

#### Dynamics.

AVM retains the pretrained video model’s capacity for motion, ranking second of the four models evaluated on the Wd split in both motion accuracy and smoothness. However, its dynamic degree is the lowest (24.88 *vs.* 35.55 for the best baseline), meaning that fewer of its videos are classified as dynamic. The cow example in Figure 5 similarly preserves appearance across frames but shows only subtle pose changes.

## 5.3 Scene Persistence

We compare scene persistence against different types of context. To measure how well generated views are grounded in the input views, we evaluate on 1) the D split with the same 141 scenes, using seven input images as context; and 2) 24 MultiCam \[3\] held-out test scenes, using the video from one camera rig as context to reconstruct 81 synchronized frames from a second camera rig.

l.48

To evaluate consistency with history views, we use the same 26 scenes from the Ws split with the 721-frame *loop closure* trajectory (see Section A). Revisit consistency compares temporally separated generated frames, paired by proximity in camera position and yaw \[18\].

#### Persistence against image context.

In sparse reconstruction, AVM matches or surpasses view-synthesis models on all reported metrics (Table 3). Gains over SEVA are modest in fidelity but clearer in geometric matching (0.83 *vs.* 0.75). The room example in Figure 6 shows clearer furniture details and more coherent room structure than SEVA, illustrating higher visual quality and greater robustness to viewpoint changes.

#### Persistence against video context.

AVM uses the same interface for 4D reconstruction from video context, outperforming ReCamMaster in PSNR (21.16 *vs.* 13.53) and all other metrics in Table 4. Figure 6 also shows better preservation of character appearance and pose.

#### Persistence over history context.

AVM retrieves generated views from outside its local window to maintain long-horizon consistency on revisits, whereas world models without explicit history retrieval cannot directly reuse those earlier views. AVM outperforms world models in revisit PSNR (28.04 *vs.* the best baseline’s 12.29) in Table 5 and preserves the kitchen layout in Figure 6. The ablation confirms retrieval’s contribution (Section 5.4).

@V6 Method & PSNR$\uparrow$ & SSIM$\uparrow$ & LPIPS$\downarrow$ & VPR$\uparrow$ & SP$\uparrow$ & 3D Cons.$\uparrow$\
LingBot-World \[64\] & 11.06 & 0.412 & 0.697 & 0.49 & 0.12 & 57.00\
HY-WorldPlay 1.5 \[34\] & 10.70 & 0.411 & 0.891 & 0.13 & n.a. & 15.76\
DreamX-World \[18\] & 12.29 & 0.409 & 0.727 & 0.40 & 0.07 & 47.86\
AVM & 28.04 & 0.836 & 0.136 & 0.92 & 0.77 & 53.13\

## 5.4 Ablation Studies

We compare model variants and inference strategies in Table 6 using the settings of Section 5.2 and Section 5.3. We report the camera control score (CC) on the D split; visual quality (VQ) with global FID on the D split; dynamics (DY) with motion accuracy on the Wd split; sparse reconstruction (SR) with PSNR on the D split; and long-horizon consistency (LC) with revisit PSNR on the Ws split.

@V5 & **CC**$\uparrow$ & **VQ**$\downarrow$ & **DY**$\uparrow$ & **SR**$\uparrow$ & **LC**$\uparrow$\
AVM & 96.48 & 18.69 & 66.36 & 24.14 & 28.04\
**Model variant**\
AVM (base model) & 97.12 & 19.86 & 66.98 & 24.32 & 28.53\
AVM (causal init model) & 88.90 & 34.86 & 56.41 & 18.97 & 10.12\
AVM (w/o per-sample CFG dist.) & 93.12 & 18.34 & 67.21 & 22.30 & 28.12\
**Inference strategy**\
AVM ($L^{\mathrm{rtr}}=0$) & – & – & – & – & 11.13\
AVM ($L^{\mathrm{win}}=21$) & 96.54 & 18.88 & 66.25 & 24.07 & 28.04\
AVM ($L^{\mathrm{win}}=15$) & 96.31 & 19.02 & 66.17 & 23.98 & 28.00\

#### Model variants.

On-policy tuning largely restores the base model’s camera control and reconstruction after causal initialization, notably in revisit PSNR (28.04 *vs.* 10.12), which supports tuning on the model’s own rollouts. Per-sample CFG distillation improves camera control and sparse reconstruction but slightly worsens FID and motion accuracy, exposing a guidance trade-off.

#### Inference strategies.

Disabling retrieval ($L^{\mathrm{rtr}}=0$) reduces revisit PSNR from 28.04 to 11.13. In contrast, reducing the active window from 21 to 15 latent frames barely changes revisit PSNR (28.04 *vs.* 28.00) or the other scores, supporting a bounded active context with retrieved history.

# 6 Conclusion

AVM generates a scene as a stream of views, using one in-context interface for reconstruction, exploration, and revisiting without fitting an explicit 3D representation. Observed views ground reconstruction and interpolation, while a pretrained video prior supports extrapolation into unseen regions. Retrieval from prefill and generated history lets the model use dense inputs and revisit earlier locations with a bounded active context. Results across generation and reconstruction tasks show strong camera controllability and visual quality, with retrieval improving revisit fidelity. Future directions include adapting stronger open-weight video priors such as MiniMax H3 \[56\], adding optional geometric proxies for finer control over scene structure, and integrating AVM into agentic workflows.

#### Acknowledgment.

We thank Ethan John Weber for leading efforts on a predecessor internal model. We thank Nelson Antunes, Li Dong, Markos Georgopoulos, Xun Huang, Zhening Huang, Manuel Lopez Antequera, Norman Mueller, Lorenzo Porzi, Christian Richardt, Ayush Saraf, Johannes Schönberger, Ethan John Weber, Paul Yoo, and Zheng Zhang for helpful discussions at different stages of the project.

## References

[1] Armen Avetisyan, Christopher Xie, Henry Howard-Jenkins, Tsun-Yi Yang, Samir Aroudj, Suvam Patra, Fuyang Zhang, Duncan P. Frost, Luke Holland, Campbell Orme, Jakob J. Engel, Edward Miller, Richard A. Newcombe, and Vasileios Balntas. : Reconstructing scenes with an autoregressive structured language model. In *Proc. ECCV*, 2024.

[2] Sherwin Bahmani, Tianchang Shen, Jiawei Ren, Jiahui Huang, Yifeng Jiang, Haithem Turki, Andrea Tagliasacchi, David B. Lindell, Zan Gojcic, Sanja Fidler, Huan Ling, Jun Gao, and Xuanchi Ren. : Generative 3D scene reconstruction via video diffusion model self-distillation. In *Proc. ICLR*, 2026.

[3] Jianhong Bai, Menghan Xia, Xiao Fu, Xintao Wang, Lianrui Mu, Jinwen Cao, Zuozhu Liu, Haoji Hu, Xiang Bai, Pengfei Wan, and Di Zhang. : Camera-controlled generative rendering from a single video. In *Proc. ICCV*, 2025.

[4] Jonathan T. Barron, Ben Mildenhall, Dor Verbin, Pratul P. Srinivasan, and Peter Hedman. : Unbounded anti-aliased neural radiance fields. In *Proc. CVPR*, 2022.

[5] Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Li Jing, David Schnurr, Joe Taylor, Troy Luhman, Eric Luhman, Clarence Ng, Ricky Wang, and Aditya Ramesh. Video generation models as world simulators. Technical report, OpenAI, 2024. [Online report](https://openai.com/index/video-generation-models-as-world-simulators/).

[6] Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss, Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language models are few-shot learners. In *Proc. NeurIPS*, 2020.

[7] Michael Broxton, John Flynn, Ryan Overbeck, Daniel Erickson, Peter Hedman, Matthew DuVall, Jason Dourgarian, Jay Busch, Matt Whalen, and Paul Debevec. Immersive light field video with a layered mesh representation. , 2020.

[8] Jake Bruce, Michael D. Dennis, Ashley Edwards, Jack Parker-Holder, Yuge Shi, Edward Hughes, Matthew Lai, Aditi Mavalankar, Richie Steigerwald, Chris Apps, Yusuf Aytar, Sarah Bechtle, Feryal M. P. Behbahani, Stephanie C. Y. Chan, Nicolas Heess, Lucy Gonzalez, Simon Osindero, Sherjil Ozair, Scott E. Reed, Jingwei Zhang, Konrad Zolna, Jeff Clune, Nando de Freitas, Satinder Singh, and Tim Rocktäschel. Genie: Generative interactive environments. In *Proc. ICML*, 2024.

[9] David Charatan, Sizhe Lester Li, Andrea Tagliasacchi, and Vincent Sitzmann. : 3D gaussian splats from image pairs for scalable generalizable 3D reconstruction. In *Proc. CVPR*, 2024.

[10] Boyuan Chen, Diego Martı́ Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, and Vincent Sitzmann. Diffusion forcing: Next-token prediction meets full-sequence diffusion. In *Proc. NeurIPS*, 2024.

[11] Yuedong Chen, Haofei Xu, Chuanxia Zheng, Bohan Zhuang, Marc Pollefeys, Andreas Geiger, Tat-Jen Cham, and Jianfei Cai. : Efficient 3D gaussian splatting from sparse multi-view images. In *Proc. ECCV*, 2024.

[12] Taiye Chen, Xun Hu, Zihan Ding, and Chi Jin. Learning world models for interactive video generation. In *Proc. NeurIPS*, 2025.

[13] Shuo Chen, Cong Wei, Sun Sun, Tiancheng Shen, Ping Nie, Kai Zou, Ge Zhang, Ming-Hsuan Yang, and Wenhu Chen. Context forcing: Consistent autoregressive video generation with long context. In *Proc. ICML*, 2026.

[14] Justin Cui, Jie Wu, Ming Li, Tao Yang, Xiaojie Li, Rui Wang, Andrew Bai, Yuanhao Ban, and Cho-Jui Hsieh. : Towards minute-scale high-quality video generation. In *Proc. ICLR*, 2026.

[15] Riccardo de Lutio, Tobias Fischer, Yen-Yu Chang, Yuxuan Zhang, Jay Zhangjie Wu, Xuanchi Ren, Tianchang Shen, Katarina Tothova, Zan Gojcic, and Haithem Turki. : Enhancing and extending 3D reconstruction with auto-regressive diffusion models. , 2603.00492, 2026.

[16] Daniel DeTone, Tomasz Malisiewicz, and Andrew Rabinovich. : Self-supervised interest point detection and description. In *Proc. CVPR Workshops*, 2018.

[17] Juechu Dong, Boyuan Feng, Driss Guessous, Yanbo Liang, and Horace He. : A programming model for generating fused attention variants. In *MLSys*, 2025.

[18] DreamX Team, Yancheng Bai, Rui Chen, Xiangxiang Chu, Rujing Dang, Hao Dou, Bingjie Gao, Qiwen Gu, Siyu Hong, Jiachen Lei, Geng Li, Jifan Li, Ruimin Lin, Qingfeng Shi, Bingze Song, Lei Sun, Jing Tang, Ruitian Tian, Jun Wang, Jiahong Wu, Pengfei Zhang, Shen Zhang, and Jiashu Zhu. . , 2606.16993, 2026.

[19] Haoyi Duan, Hong-Xing Yu, Sirui Chen, Li Fei-Fei, and Jiajun Wu. . In *Proc. ICCV*, 2025.

[20] Daniel Duckworth, Peter Hedman, Christian Reiser, Peter Zhizhin, Jean-François Thibert, Mario Lučić, Richard Szeliski, and Jonathan T. Barron. : Streamable memory efficient radiance fields for real-time large-scene exploration. , 43(4), 2024.

[21] Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, Sumith Kulal, Kyle Lacey, Yam Levi, Cheng Li, Dominik Lorenz, Jonas Müller, Dustin Podell, Robin Rombach, Harry Saini, Axel Sauer, and Luke Smith. : Flow matching for in-context image generation and editing in latent space. , 2506.15742, 2025.

[22] Stephanie Fu, Netanel Tamir, Shobhita Sundaram, Lucy Chai, Richard Zhang, Tali Dekel, and Phillip Isola. : Learning new dimensions of human visual similarity using synthetic data. In *Proc. NeurIPS*, 2023.

[23] Ruiqi Gao, Aleksander Holynski, Philipp Henzler, Arthur Brussee, Ricardo Martin-Brualla, Pratul P. Srinivasan, Jonathan T. Barron, and Ben Poole. : Create anything in 3D with multi-view diffusion models. In *Proc. NeurIPS*, 2024.

[24] Ian J. Goodfellow, Jean Pouget-Abadie, Mehdi Mirza, Bing Xu, David Warde-Farley, Sherjil Ozair, Aaron C. Courville, and Yoshua Bengio. Generative adversarial nets. In *Proc. NeurIPS*, 2014.

[25] Qiwen Gu, Xufei Wang, Junqiao Zhao, Siyue Tao, Tiantian Feng, Ziqiao Wang, and Guang Chen. : A mutual learning framework for resolving supervision inconsistencies via adaptive clustering. In *Proc. NeurIPS*, 2025.

[26] Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, and Sepp Hochreiter. trained by a two time-scale update rule converge to a local nash equilibrium. In *Proc. NeurIPS*, 2017.

[27] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. In *Proc. NeurIPS*, 2020.

[28] Anthony Hu, Lloyd Russell, Hudson Yeo, Zak Murez, George Fedoseev, Alex Kendall, Jamie Shotton, and Gianluca Corrado. : A generative world model for autonomous driving. , 2309.17080, 2023.

[29] Po-Han Huang, Kevin Matzen, Johannes Kopf, Narendra Ahuja, and Jia-Bin Huang. : Learning multi-view stereopsis. In *Proc. CVPR*, 2018.

[30] Ziqi Huang, Yinan He, Jiashuo Yu, Fan Zhang, Chenyang Si, Yuming Jiang, Yuanhan Zhang, Tianxing Wu, Qingyang Jin, Nattapol Chanpaisit, Yaohui Wang, Xinyuan Chen, Limin Wang, Dahua Lin, Yu Qiao, and Ziwei Liu. : Comprehensive benchmark suite for video generative models. In *Proc. CVPR*, 2024.

[31] Xun Huang, Zhengqi Li, Guande He, Mingyuan Zhou, and Eli Shechtman. Self forcing: Bridging the train-test gap in autoregressive video diffusion. In *Proc. NeurIPS*, 2025.

[32] Jiaxin Huang, Yuanbo Yang, Bangbang Yang, Lin Ma, Yuewen Ma, and Yiyi Liao. : 3D scene generation meets feed-forward reconstruction. In *Proc. CVPR*, 2026.

[33] Junchao Huang, Guian Fang, Shengju Qian, Xianghao Kong, Zhuoran Zhao, Wei Huang, Yihua Du, Zixin Zhang, Justin Cui, Yuchao Gu, Yukang Chen, Xinting Hu, Tianyu He, Shaoshuai Shi, Zhuotao Tian, Xin Wang, Mike Zheng Shou, and Li Jiang. : Open data and scalable training for long-horizon video world models. , 2609.02886, 2026.

[34] Tencent Hunyuan. : A systematic framework for interactive world modeling with real-time latency and geometric consistency. Technical report, Tencent Hunyuan, 2025. [Online report](https://3d-models.hunyuan.tencent.com/world/world1_5/HYWorld_1.5_Tech_Report.pdf).

[35] Hanwen Jiang, Hao Tan, Peng Wang, Haian Jin, Yue Zhao, Sai Bi, Kai Zhang, Fujun Luan, Kalyan Sunkavalli, Qixing Huang, and Georgios Pavlakos. : A self-supervised large view synthesis model. In *Proc. ICCV*, 2025.

[36] Haian Jin, Hanwen Jiang, Hao Tan, Kai Zhang, Sai Bi, Tianyuan Zhang, Fujun Luan, Noah Snavely, and Zexiang Xu. : A large view synthesis model with minimal 3D inductive bias. In *Proc. ICLR*, 2025.

[37] Minjun Kang, Inkyu Shin, Taeyeop Lee, Myungchul Kim, In So Kweon, and Kuk-Jin Yoon. : Geometry grounded video diffusion for novel view synthesis. In *Proc. ECCV*, 2026.

[38] Junjie Ke, Qifei Wang, Yilin Wang, Peyman Milanfar, and Feng Yang. : Multi-scale image quality transformer. In *Proc. ICCV*, 2021.

[39] Bernhard Kerbl, Georgios Kopanas, Thomas Leimkühler, and George Drettakis. Gaussian splatting for real-time radiance field rendering. , 42(4), 2023.

[40] LAION AI. aesthetic predictor. <https://github.com/LAION-AI/aesthetic-predictor>, 2022.

[41] Xiaolei Lang, Ze Kang, Zehao Huang, and Naiyan Wang. : Novel view synthesis via end-to-end implicit reconstruction and generation. , 2609.02847, 2026.

[42] Tianye Li, Mira Slavcheva, Michael Zollhöfer, Simon Green, Christoph Lassner, Changil Kim, Tanner Schmidt, Steven Lovegrove, Michael Goesele, Richard Newcombe, and Zhaoyang Lv. Neural 3D video synthesis from multi-view video. In *Proc. CVPR*, 2022.

[43] Zhen Li, Zuo-Liang Zhu, Linghao Han, Qibin Hou, Chun-Le Guo, and Ming-Ming Cheng. : All-pairs multi-field transforms for efficient frame interpolation. In *Proc. CVPR*, 2023.

[44] Jiachen Li, Weixi Feng, Tsu-Jui Fu, Xinyi Wang, Sugato Basu, Wenhu Chen, and William Yang Wang. : Breaking the quality bottleneck of video consistency model with mixed reward feedback. In *Proc. NeurIPS*, 2024.

[45] Wuyang Li, Wentao Pan, Po-Chien Luan, Yang Gao, and Alexandre Alahi. Stable video infinity: Infinite-length video generation with error recycling. In *Proc. ICLR*, 2026.

[46] Philipp Lindenberger, Paul-Edouard Sarlin, and Marc Pollefeys. : Local feature matching at light speed. In *Proc. ICCV*, 2023.

[47] Lu Ling, Yichen Sheng, Zhi Tu, Wentian Zhao, Cheng Xin, Kun Wan, Lantao Yu, Qianyu Guo, Zixun Yu, Yawen Lu, Xuanmao Li, Xingpeng Sun, Rohan Ashok, Aniruddha Mukherjee, Hao Kang, Xiangrui Kong, Gang Hua, Tianyi Zhang, Bedrich Benes, and Aniket Bera. : A large-scale scene dataset for deep learning-based 3D vision. In *Proc. CVPR*, 2024.

[48] Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matthew Le. Flow matching for generative modeling. In *Proc. ICLR*, 2023.

[49] Hao Liu, Matei Zaharia, and Pieter Abbeel. Ring attention with blockwise transformers for near-infinite context. In *Proc. ICLR*, 2024.

[50] Feng Liu, Shiwei Zhang, Xiaofeng Wang, Yujie Wei, Haonan Qiu, Yuzhong Zhao, Yingya Zhang, Qixiang Ye, and Fang Wan. Timestep embedding tells: It’s time to cache for video diffusion model. In *Proc. CVPR*, 2025.

[51] Xingchen Liu, Piyush Tayal, Jianyuan Wang, Jesus Zarzar, Tom Monnier, Konstantinos Tertikas, Jiali Duan, Antoine Toisoul, Jason Y. Zhang, Natalia Neverova, Andrea Vedaldi, Roman Shapovalov, and David Novotný. objects in 3D. In *Proc. CVPR*, 2025.

[52] Kunhao Liu, Wenbo Hu, Jiale Xu, Ying Shan, and Shijian Lu. Rolling forcing: Autoregressive long video diffusion in real time. In *Proc. ICLR*, 2026.

[53] Jonathon Luiten, Georgios Kopanas, Bastian Leibe, and Deva Ramanan. Dynamic 3D gaussians: Tracking by persistent dynamic view synthesis. In *Proc. 3DV*, 2024.

[54] Lukas Mehl, Jenny Schmalfuss, Azin Jahedi, Yaroslava Nalivayko, and Andrés Bruhn. : A high-resolution high-detail dataset and benchmark for scene flow, optical flow and stereo. In *Proc. CVPR*, 2023.

[55] Ben Mildenhall, Pratul P. Srinivasan, Matthew Tancik, Jonathan T. Barron, Ravi Ramamoorthi, and Ren Ng. : Representing scenes as neural radiance fields for view synthesis. In *Proc. ECCV*, 2020.

[56] MiniMax. Open general intelligence: MiniMax H3 is now open source. <https://www.minimax.io/news/minimax-h3-open-source>, 2026.

[57] Netflix. : Video multi-method assessment fusion. <https://github.com/Netflix/vmaf>, 2016.

[58] Poly Haven. : Public domain 3D assets. <https://polyhaven.com/>, 2026.

[59] PyTorch Foundation. Current and new activation checkpointing techniques in PyTorch. <https://pytorch.org/blog/activation-checkpointing-techniques/>, 2025.

[60] PyTorch Contributors. . <https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html>, 2026. Accessed: 2026-11-04.

[61] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, Gretchen Krueger, and Ilya Sutskever. Learning transferable visual models from natural language supervision. In *Proc. ICML*, 2021.

[62] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. , 21, 2020.

[63] Xuanchi Ren, Tianchang Shen, Jiahui Huang, Huan Ling, Yifan Lu, Merlin Nimier-David, Thomas Müller, Alexander Keller, Sanja Fidler, and Jun Gao. : 3D-informed world-consistent video generation with precise camera control. In *Proc. CVPR*, 2025.

[64] Robbyant Team, Zelin Gao, Qiuyu Wang, Yanhong Zeng, Jiapeng Zhu, Ka Leong Cheng, Yixuan Li, Hanlin Wang, Yinghao Xu, Shuailei Ma, Yihang Chen, Jie Liu, Yansong Cheng, Yao Yao, Jiayi Zhu, Yihao Meng, Kecheng Zheng, Qingyan Bai, Jingye Chen, Zehong Shen, Yue Yu, Xing Zhu, Yujun Shen, and Hao Ouyang. . , 2601.20540, 2026.

[65] Johannes L. Schönberger and Jan-Michael Frahm. Structure-from-motion revisited. In *Proc. CVPR*, 2016.

[66] Katja Schwarz, Norman Müller, and Peter Kontschieder. Generative gaussian splatting: Generating 3D scenes with video diffusion priors. In *Proc. ICCV*, 2025.

[67] Xuelun Shen, Zhipeng Cai, Wei Yin, Matthias Müller, Zijun Li, Kaixuan Wang, Xiaozhi Chen, and Cheng Wang. : Learning generalizable image matcher from internet videos. In *Proc. ICLR*, 2024.

[68] Tianchang Shen, Sherwin Bahmani, Kai He, Sangeetha Grama Srinivasan, Tianshi Cao, Jiawei Ren, Ruilong Li, Zian Wang, Nicholas Sharp, Zan Gojcic, Sanja Fidler, Jiahui Huang, Huan Ling, Jun Gao, and Xuanchi Ren. : Explorable generative 3D worlds. , 2604.13036, 2026.

[69] Tomáš Souček and Jakub Lokoč. v2: An effective deep network architecture for fast shot transition detection. , 2008.04838, 2020.

[70] Jianlin Su, Murtadha H. M. Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. , 568, 2024.

[71] Cheng Sun, Jaesung Choe, Min-Hung Chen, Ryo Hachiuma, and Yu-Chiang Frank Wang. : Decoder-only view synthesis model done right. , 2605.29891, 2026.

[72] Wenqiang Sun, Haiyu Zhang, Haoyuan Wang, Junta Wu, Zehan Wang, Zhenwei Wang, Yunhong Wang, Jun Zhang, Tengfei Wang, and Chunchao Guo. : Towards long-term geometric consistency for real-time interactive world modeling. In *Proc. ICML*, 2026.

[73] Christian Szegedy, Vincent Vanhoucke, Sergey Ioffe, Jonathon Shlens, and Zbigniew Wojna. Rethinking the inception architecture for computer vision. In *Proc. CVPR*, 2016.

[74] Zachary Teed and Jia Deng. : Recurrent all-pairs field transforms for optical flow. In *Proc. ECCV*, 2020.

[75] Zachary Teed and Jia Deng. : Deep visual SLAM for monocular, stereo, and RGB-D cameras. In *Proc. NeurIPS*, 2021.

[76] Hansi Teng, Hongyu Jia, Lei Sun, Lingzhi Li, Maolin Li, Mingqiu Tang, Shuai Han, Tianning Zhang, W. Q. Zhang, Weifeng Luo, Xiaoyang Kang, Yuchen Sun, Yue Cao, Yunpeng Huang, Yutong Lin, Yuxin Fang, Zewei Tao, Zheng Zhang, Zhongshu Wang, Zixun Liu, Dai Shi, Guoli Su, Hanwen Sun, Hong Pan, Jie Wang, Jiexin Sheng, Min Cui, Min Hu, Ming Yan, Shucheng Yin, Siran Zhang, Tingting Liu, Xianping Yin, Xiaoyu Yang, Xin Song, Xuan Hu, Yankai Zhang, and Yuqiao Li. : Autoregressive video generation at scale. , 2505.13211, 2025.

[77] Dani Valevski, Yaniv Leviathan, Moab Arar, and Shlomi Fruchter. Diffusion models are real-time game engines. In *Proc. ICLR*, 2025.

[78] Basile Van Hoorick, Rundi Wu, Ege Ozguroglu, Kyle Sargent, Ruoshi Liu, Pavel Tokmakov, Achal Dave, Changxi Zheng, and Carl Vondrick. Generative camera dolly: Extreme monocular dynamic novel view synthesis. In *Proc. ECCV*, 2024.

[79] Basile Van Hoorick, Dian Chen, Shun Iwase, Pavel Tokmakov, Muhammad Zubair Irshad, Igor Vasiljevic, Swati Gupta, Fangzhou Cheng, Sergey Zakharov, and Vitor Campagnolo Guizilini. : Synthesizing any novel view in dynamic scenes. In *Proc. ECCV*, 2026.

[80] Khiem Vuong, Deva Ramanan, and Srinivasa Narasimhan. : 3D-consistent rendering refinement via video generative priors. In *Proc. ECCV*, 2026.

[81] Zhou Wang, Alan C. Bovik, Hamid R. Sheikh, and Eero P. Simoncelli. Image quality assessment: From error visibility to structural similarity. , 13(4), 2004.

[82] Qianqian Wang, Vickie Ye, Hang Gao, Weijia Zeng, Jake Austin, Zhengqi Li, and Angjoo Kanazawa. Shape of motion: 4D reconstruction from a single video. In *Proc. ICCV*, 2025.

[83] Jiahao Wang, Yufeng Yuan, Rujie Zheng, Youtian Lin, Jian Gao, Lin-Zhuo Chen, Yajie Bao, Yi Zhang, Chang Zeng, Yanxi Zhou, Xiao-Xiao Long, Hao Zhu, Zhaoxiang Zhang, Xun Cao, and Yao Yao. : A large-scale video dataset with spatial annotations. In *Proc. CVPR*, 2026.

[84] Ronald J. Williams and David Zipser. A learning algorithm for continually running fully recurrent neural networks. , 1(2), 1989.

[85] Rundi Wu, Ben Mildenhall, Philipp Henzler, Keunhong Park, Ruiqi Gao, Daniel Watson, Pratul P. Srinivasan, Dor Verbin, Jonathan T. Barron, Ben Poole, and Aleksander Holynski. : 3D reconstruction with diffusion priors. In *Proc. CVPR*, 2024.

[86] Rundi Wu, Ruiqi Gao, Ben Poole, Alex Trevithick, Changxi Zheng, Jonathan T. Barron, and Aleksander Holynski. : Create anything in 4D with multi-view video diffusion models. In *Proc. CVPR*, 2025.

[87] Jay Zhangjie Wu, Yuxuan Zhang, Haithem Turki, Xuanchi Ren, Jun Gao, Mike Zheng Shou, Sanja Fidler, Zan Gojcic, and Huan Ling. : Improving 3D reconstructions with single-step diffusion models. In *Proc. CVPR*, 2025.

[88] Tong Wu, Shuai Yang, Ryan Po, Yinghao Xu, Ziwei Liu, Dahua Lin, and Gordon Wetzstein. Video world models with long-term spatial memory. In *Proc. NeurIPS*, 2025.

[89] Qi Wu, Khiem Vuong, Minsik Jeon, Srinivasa Narasimhan, and Deva Ramanan. : Novel view synthesis as video completion. In *Proc. ECCV*, 2026.

[90] Shuai Yang, Wei Huang, Ruihang Chu, Yicheng Xiao, Yuyang Zhao, Xianbang Wang, Muyang Li, Enze Xie, Yingcong Chen, Yao Lu, Song Han, and Yukang Chen. : Real-time interactive long video generation. In *Proc. ICLR*, 2026.

[91] Yao Yao, Zixin Luo, Shiwei Li, Jingyang Zhang, Yufan Ren, Lei Zhou, Tian Fang, and Long Quan. : A large-scale dataset for generalized multi-view stereo networks. In *Proc. CVPR*, 2020.

[92] Chandan Yeshwanth, Yueh-Cheng Liu, Matthias Nießner, and Angela Dai. ++: A high-fidelity dataset of 3D indoor scenes. In *Proc. ICCV*, 2023.

[93] Tianwei Yin, Michaël Gharbi, Taesung Park, Richard Zhang, Eli Shechtman, Frédo Durand, and William T. Freeman. Improved distribution matching distillation for fast image synthesis. In *Proc. NeurIPS*, 2024.

[94] Tianwei Yin, Michaël Gharbi, Richard Zhang, Eli Shechtman, Frédo Durand, William T. Freeman, and Taesung Park. One-step diffusion with distribution matching distillation. In *Proc. CVPR*, 2024.

[95] Tianwei Yin, Qiang Zhang, Richard Zhang, William T. Freeman, Frédo Durand, Eli Shechtman, and Xun Huang. From slow bidirectional to fast autoregressive video diffusion models. In *Proc. CVPR*, 2025.

[96] Alex Yu, Vickie Ye, Matthew Tancik, and Angjoo Kanazawa. : Neural radiance fields from one or few images. In *Proc. CVPR*, 2021.

[97] Jiwen Yu, Jianhong Bai, Yiran Qin, Quande Liu, Xintao Wang, Pengfei Wan, Di Zhang, and Xihui Liu. Context as memory: Scene-consistent interactive long video generation with memory retrieval. In *Proc. SIGGRAPH Asia*, 2025.

[98] Wangbo Yu, Jinbo Xing, Li Yuan, Wenbo Hu, Xiaoyu Li, Zhipeng Huang, Xiangjun Gao, Tien-Tsin Wong, Ying Shan, and Yonghong Tian. : Taming video diffusion models for high-fidelity novel view synthesis. , 2025.

[99] Wangbo Yu, Kunhao Liu, Wenbo Hu, Shenghai Yuan, Chaoran Feng, Haiyang Zhou, Yukun Huang, Yiran Wang, Wang Zhao, Yingmin Luo, and Ying Shan. : Consistent video world model with implicit 3D-aware memory. , 2609.24984, 2026.

[100] Ted Zadouri, Markus Hoehnerbach, Jay Shah, Timmy Liu, Vijay Thakkar, and Tri Dao. : Algorithm and kernel pipelining co-design for asymmetric hardware scaling. , 2603.05451, 2026.

[101] Richard Zhang, Phillip Isola, Alexei A. Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In *Proc. CVPR*, 2018.

[102] Peiyuan Zhang, Yongqi Chen, Runlong Su, Hangliang Ding, Ion Stoica, Zhengzhong Liu, and Hao Zhang. Fast video generation with sliding tile attention. In *Proc. ICML*, 2025.

[103] Peiyuan Zhang, Yongqi Chen, Haofeng Huang, Will Lin, Zhengzhong Liu, Ion Stoica, Eric P. Xing, and Hao Helen Zhang. Faster video diffusion with trainable sparse attention. In *Proc. NeurIPS*, 2025.

[104] Jintao Zhang, Kaiwen Zheng, Kai Jiang, Haoxu Wang, Ion Stoica, Joseph E. Gonzalez, Jianfei Chen, and Jun Zhu. : Accelerating video diffusion models by 100–200 times. , 2512.16093, 2025.

[105] Tinghui Zhou, Richard Tucker, John Flynn, Graham Fyffe, and Noah Snavely. Stereo magnification: Learning view synthesis using multiplane images. , 37(4), 2018.

[106] Jensen (Jinghao) Zhou, Hang Gao, Vikram Voleti, Aaryaman Vasishta, Chun-Han Yao, Mark Boss, Philip Torr, Christian Rupprecht, and Varun Jampani. Stable virtual camera: Generative view synthesis with diffusion models. In *Proc. ICCV*, 2025.

[107] Hongzhou Zhu, Min Zhao, Guande He, Hang Su, Chongxuan Li, and Jun Zhu. Causal forcing: Autoregressive diffusion distillation done right for high-quality real-time interactive video generation. , 2602.02214, 2026.

[108] Haoyi Zhu, Haozhe Liu, Yuyang Zhao, Tian Ye, Junsong Chen, Jincheng Yu, Tong He, Song Han, and Enze Xie. : Efficient minute-scale world modeling with hybrid linear diffusion transformer. , 2605.15178, 2026.

# A Camera Primitives

We use the camera primitives detailed in Figure 7 to augment camera paths during on-policy distillation (Section B) and to construct evaluation trajectories (Section 5.2 and Section 5.3).

![](images/936f34c72fa8a82d6e583c815510d12a0e90c21c558c16d11bc530b0445112aa.webp)

Figure 7: **Camera primitives.** Reflection repeats a continuous out-and-back path. The translation &amp; rotation path returns to the start before rotating in place. Overlapping passes and turn poses are offset for clarity. See Table 7 for the augmentation settings.

# B Causal Tuning

#### Sparse attention patterns.

Figure 8 illustrates sparse attention patterns for a target block size of $L^{\mathrm{tgt}}=3$. Attention is bidirectional within blocks and causal across blocks. Every target block can attend to *consolidated* context from images or clips without timestamps. *Synced* context retains timestamps and aligns to target blocks, with a six-view context window. TF masks attention between the clean and noisy copies of each block. DF uses an 18-view window to exclude older target blocks and can also use clean *prefix* context.

#### Distillation on rollouts of varying length.

In standard distillation \[94\], the frozen base model supplies the *real* score through its denoised estimate $\hat{\mathbf z}_0^{\mathrm{real}}$. A separate denoiser trained by flow matching on the generator’s outputs supplies the *fake* score through $\hat{\mathbf z}_0^{\mathrm{fake}}$. Both denoise the same noisy target latents given the same context. The normalized difference between their estimates, $\hat{\mathbf z}_0^{\mathrm{fake}}-\hat{\mathbf z}_0^{\mathrm{real}}$, supplies the generator gradient. For base or causal rollouts of varying length, a *scoring chunk* pairs a short generated target segment with selected context views. Scoring and backpropagation stay local to the target latents in each chunk \[90\]. To anchor the next chunk, the VAE decodes the previous chunk’s overlap latent online and re-encodes its last RGB frame as a standalone image (left panel of Figure 9).

#### Context-augmented distillation.

In context-augmented distillation, both score models instead condition each scoring chunk on a shared set of views from prefill and history. Prefill views can persist as *sink* context, and we select *retrieved* views from prefill or history by camera pose or timestamp (right panel of Figure 9). *Motion* context can span more than one latent slot immediately before the target to preserve motion across chunk boundaries. These sources extend the scoring context beyond the single overlap frame used in standard distillation.

#### Camera trajectory augmentation.

During on-policy distillation, we use two primary augmentation modes (Table 7): 1) *Reflected.* We reflect the camera poses of short sequences in an out-and-back pattern to reach the requested length while advancing scene time. 2) *Synthetic.* We sample a path from the camera primitives in Figure 7. The path starts at the anchor pose with its intrinsics. For distillation and evaluation on the Ws split, we scale translations and orbit radii by the anchor’s distance from the median camera center after gravity alignment.

| **Path or family** | **Prob. (%)** | **Motion variants** |
|:---|:--:|:---|
| **Reflected** | **80.0** | **Reflect the original ground-truth trajectory to the requested length.** |
| **Synthetic** | **20.0** | **Synthesize a trajectory of the requested length using the primitives below.** |
| Static | 1.7 | Fixed camera. |
| Translation | 56.5 | Dolly in & back, truck left & right, pedestal up. |
| Rotation | 13.0 | Pan left & right, tilt up & down, roll in either direction. |
| Zoom | 2.6 | Zoom in & out. |
| Orbital | 13.0 | Orbit, orbit left & right, spiral, arc, boomerang, figure-eight. |
| Revisit | 13.0 | Reflected translation, translation & rotation, loop closure. |

Table 7: **Camera trajectory augmentation during on-policy tuning.** Indented probabilities are conditional on selecting a synthetic path and are rounded. Variants are sampled uniformly within each family.

# C Evaluation Protocol

#### Metric resolution.

We rescale and center-crop generated frames and any corresponding reference frames to $448\times448$ before scoring. This lets us compare models with different native output resolutions at the same scoring resolution.

#### Timestamp.

To hold a scene static, we use a constant timestamp across frames, as in static evaluations on the D and Ws splits. For dynamic scenes, such as those on the Wd split, timestamps advance across frames to represent scene motion.

#### D split.

We use all 141 DL3DV-Benchmark scenes.

#### Ws split.

For the *translation & rotation* trajectory (used to evaluate camera controllability and visual quality) and the *loop closure* trajectory (used to evaluate revisits), we use the same 26 scenes. For the original three-segment trajectory (used to evaluate text and object controllability), we use a separate set of 20 scenes. Both subsets contain equal numbers of photorealistic and stylized scenes and are listed in Table 9.

#### Wd split.

For the original fixed-camera trajectory (used to evaluate dynamics), we use a 32-scene subset spanning all five motion categories (Table 9).

#### MultiCam split.

For 4D reconstruction, we use the scenes listed in Table 9. We use `camera 01` as input and score all 81 synchronized frames from `camera 02`.

# D Evaluation Metrics

## D.1 Controllability

#### Rotation error (Rot.).

Reconstruction methods (e.g., COLMAP \[65\]) can estimate camera poses from generated clips. Following WorldScore \[19\], we measure the mean geodesic angle $\bar r$, in degrees, between the estimated and requested rotations. Lower is better.

#### Relative translation error (Trans.).

We adapt WorldScore’s position error \[19\] by dividing the mean aligned position error by twice the mean distance of the requested cameras from the starting pose. Both errors are observable on *translation & rotation* paths. Lower is better.

#### Camera control (Camera).

We adapt WorldScore’s geometric mean \[19\] to combine rotation error $\bar r$ and relative translation error $\bar t$ as $100\sqrt{(1-\operatorname{clip}(\bar r/15,0,1)) (1-\operatorname{clip}(\bar t/0.5,0,1))}$. Higher is better.

#### Object controllability (Obj.).

We use WorldScore’s open-set object-detection success score \[19\] at frames 0, 80, 160, and 240. TransNet V2 \[69\] flags the first cut or gradual transition whose probability exceeds $0.5$; normalized anchor scores at or after that transition are set to zero before all four anchors are averaged. Clips without a detected transition retain WorldScore’s original aggregation. Higher is better.

#### Text alignment (Text).

We use WorldScore’s text alignment \[19\], which compares each anchor frame with the full scene description using CLIP \[61\]. The same four anchors and TransNet V2 \[69\] transition gate used for object controllability prevent a scene change from improving text alignment at the expense of continuity. Higher is better.

## D.2 Visual Quality

#### Aesthetic quality (Aesth.).

Following VBench \[30\], the LAION aesthetic predictor \[40\] scores every frame on a 0–10 scale; we divide by ten and average over all evaluated frames and scenes. Higher is better.

#### Imaging quality (Image).

Following VBench \[30\], MUSIQ \[38\] predicts the perceptual image quality of every frame, including the effects of blur, noise, and exposure. We average the raw MUSIQ scores over all evaluated frames and scenes. Higher is better.

#### Fréchet Inception distance (FID).

We pool Inception features \[73\] from all evaluated generated frames and their reference frames, and compute one global FID \[26\] for each method and dataset. Lower is better.

#### Video multi-method assessment fusion (VMAF).

VMAF \[57\] computes a full-reference perceptual video score between each generated sequence and its aligned target sequence. We average sequence scores over scenes. Higher is better.

#### DreamSim distance (DSim).

DreamSim \[22\] measures the learned perceptual distance between each generated frame and its corresponding target frame. We average over evaluated frames and scenes. Lower is better.

## D.3 Dynamics

#### Motion accuracy (Acc.).

WorldScore motion accuracy \[19\] compares optical-flow magnitude inside the prompt-designated moving region with flow outside it, discounting global motion caused by camera movement. Higher is better.

#### Dynamic degree (Deg.).

VBench \[30\] uses RAFT \[74\] to estimate optical flow between adjacent frames, averages the largest 5% of flow magnitudes, and classifies each video as static or dynamic. Dynamic degree is the proportion of videos classified as dynamic. Higher is better.

#### Motion smoothness (Smooth.).

VBench \[30\] removes odd-numbered frames, reconstructs them with the AMT frame interpolation model \[43\], and converts the reconstruction error to a normalized smoothness score. Higher is better.

## D.4 Scene Persistence

#### Peak signal-to-noise ratio (PSNR).

PSNR \[47\] compares corresponding generated and target RGB frames for input-context reconstruction, or, for generated-history revisits, the two frames generated at the revisited pose. Scores are averaged within each scene and then across scenes. Higher is better.

#### Structural similarity (SSIM).

SSIM \[81\] compares luminance, contrast, and local structure for the same frame pairs used by PSNR. Scores are averaged within each scene and then across scenes. Higher is better.

#### Learned perceptual image patch similarity (LPIPS).

LPIPS \[101\] measures deep-feature distance for the same frame pairs. Scores are averaged within each scene and then across scenes. Lower is better.

#### Matching pixels (Mat. Pix.).

We use GIM \[67\] to match pixels between corresponding generated and target frames and count correspondences above the benchmark confidence threshold. We average counts over frames and scenes and report the result in thousands. Higher is better.

#### Place recognition (VPR).

Following DreamX-World \[18\], we extract one global MutualVPR descriptor \[25\] from each image and report the cosine similarity between paired views. This metric tests whether two views remain recognizable as the same place despite a viewpoint change. Higher is better.

#### Geometric matching (SP).

Following DreamX-World \[18\], we detect up to 1,024 SuperPoint keypoints \[16\] in each image and match them with LightGlue \[46\]. For a pair with $N_i$ and $N_j$ detected keypoints and $N_{\mathrm{match}}$ accepted matches, we report $N_{\mathrm{match}}/\min(N_i,N_j)$. The score is undefined when either image has no detected keypoints, which occurs for six HY-WorldPlay revisit pairs. Higher is better.

#### 3D consistency (3D Cons.).

Following WorldScore \[19\], DROID-SLAM \[75\] estimates dense depth and camera motion, and the metric measures reprojection error between covisible pixels in consecutive frames. The benchmark converts this error to a normalized consistency score. Higher is better.

# E Context Retrieval with Camera Frustums

![](images/145340e4e0832a0ce3bd87868d0aa909cc27548b75149b5a1343995907537da5.webp)

Figure 10: **Comparison of camera-based retrieval policies.** We show the fourth chunk from `smerf/alameda` [20] (top) and `mipnerf360/room` [4] (bottom). All panels in a row share an orthographic view and scale. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi>L</mi><mrow><mi mathvariant="normal">r</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">r</mi></mrow></msup><annotation encoding="application/x-tex">L^{\mathrm{rtr}}</annotation></semantics></math> is the retrieved context length (see Section 4).

#### Retrieval policies.

Let $\mathcal{R}$ be the pool of prefill and history views excluding *sink* and *motion* context. Retriever size $s$ sets the number of slots budgeted per target, giving a total budget of $\min(sL^{\mathrm{tgt}},|\mathcal{R}|)$ per chunk. We compare three retrieval policies: 1) *Greedy nearest.* For each target query $q$, rank views $r$ by $d(q,r)=\lVert P_q^{-1}(P_r-P_q)\rVert_{\mathrm{F}}$, where $P_q$ and $P_r$ are $4{\times}4$ camera projection matrices with normalized image coordinates and $\lVert\cdot\rVert_{\mathrm{F}}$ is the Frobenius norm. Select the $s$ nearest views per target and deduplicate by view index. 2) *Spatial.* Sample 3D anchors along rays through a regular $g{\times}g$ image grid for each target. Anchor depths are fixed multiples of the median nonzero camera-center distance from the target to views in $\mathcal{R}$. Within a radius proportional to the camera-center distance from the target to its $k$-th nearest neighbor in $\mathcal{R}$, a candidate covers anchors that project inside its image at positive depth. Repeatedly retrieve the candidate covering the most uncovered anchors across all targets, updating coverage after each retrieval. Stop when the budget is full or no candidate adds coverage. 3) ***Spatial + angular*** (default). In addition to the spatial pass, retrieve up to four views to fill missing target-relative headings (i.e., parallel, opposite, left, or right) and maintain viewpoint diversity as targets turn. The angular pass can search beyond the spatial radius, prioritizing views that overlap the target. Both coverage policies apply pose non-maximum suppression (NMS) after all passes without refilling slots.

r.48

| **Retrieval policy** | Mean $L^{\mathrm{rtr}}\uparrow$ | Overlap (%)$\uparrow$ | Empty (%)$\downarrow$ |
|:---|---:|---:|---:|
| Greedy nearest | 5.3 | 73.0 | 0.0 |
| Spatial | 3.5 | 65.1 | 22.0 |
| **Spatial + angular** | 6.5 | 84.4 | 0.0 |

#### Policy comparison.

We evaluate the three retrieval policies on selected scenes by replaying camera poses under the base model’s chunk-wise autoregressive schedule, using $L^{\mathrm{win}}=21$ throughout and $L^{\mathrm{mot}}=2$ from the second chunk onward. At $s=1$, we report three metrics. Mean $L^{\mathrm{rtr}}$ is the average number of retrieved slots per chunk. Overlap (%) is the share of samples on a separate target grid covered by retrieved views. Empty (%) is the share of chunks without retrieved views. As shown in Table 8, *spatial + angular* leads in mean overlap (84.4% *vs.* 73.0% for *greedy nearest* and 65.1% for *spatial*), retrieves more slots on average, and eliminates the empty chunks seen with *spatial*. Figure 10 illustrates how the default policy retrieves more diverse viewpoints while preserving the coverage of the spatial pass.

|  |  |
|:---|:---|
| **Ws split (26 scenes)** for the *translation & rotation* and *loop closure* trajectories |  |
| `static_photorealistic_indoor_dining_spaces_002_000002` | `static_photorealistic_indoor_dining_spaces_006_000006` |
| `static_photorealistic_indoor_dining_spaces_028_000028` | `static_photorealistic_indoor_living_spaces_019_000119` |
| `static_photorealistic_indoor_passageways_002_000202` | `static_photorealistic_indoor_passageways_011_000211` |
| `static_photorealistic_indoor_passageways_013_000213` | `static_photorealistic_indoor_passageways_044_000244` |
| `static_photorealistic_indoor_public_spaces_061_000361` | `static_photorealistic_outdoor_aquatic_landscape_006_000506` |
| `static_photorealistic_outdoor_city_023_000623` | `static_photorealistic_outdoor_suburb_041_000741` |
| `static_photorealistic_outdoor_terrestrial_landscape_056_000856` | `static_stylized_indoor_dining_spaces_006_001006` |
| `static_stylized_indoor_dining_spaces_012_001012` | `static_stylized_indoor_dining_spaces_043_001043` |
| `static_stylized_indoor_dining_spaces_045_001045` | `static_stylized_indoor_dining_spaces_050_001050` |
| `static_stylized_indoor_living_spaces_067_001167` | `static_stylized_indoor_public_spaces_002_001302` |
| `static_stylized_indoor_public_spaces_012_001312` | `static_stylized_indoor_workspaces_029_001429` |
| `static_stylized_outdoor_aquatic_landscape_054_001554` | `static_stylized_outdoor_city_071_001671` |
| `static_stylized_outdoor_terrestrial_landscape_009_001809` | `static_stylized_outdoor_verdant_landscape_024_001924` |
| **Ws split (20 scenes)** for the original three-segment trajectory |  |
| `static_photorealistic_indoor_dining_spaces_080_000080` | `static_photorealistic_indoor_workspaces_089_000489` |
| `static_stylized_outdoor_aquatic_landscape_086_001586` | `static_photorealistic_indoor_dining_spaces_081_000081` |
| `static_photorealistic_outdoor_terrestrial_landscape_088_000888` | `static_photorealistic_outdoor_city_081_000681` |
| `static_stylized_outdoor_terrestrial_landscape_096_001896` | `static_stylized_indoor_passageways_088_001288` |
| `static_stylized_outdoor_verdant_landscape_091_001991` | `static_photorealistic_outdoor_aquatic_landscape_084_000584` |
| `static_photorealistic_indoor_dining_spaces_082_000082` | `static_photorealistic_indoor_public_spaces_086_000386` |
| `static_photorealistic_outdoor_city_094_000694` | `static_photorealistic_outdoor_verdant_landscape_099_000999` |
| `static_stylized_indoor_dining_spaces_080_001080` | `static_stylized_indoor_living_spaces_099_001199` |
| `static_stylized_indoor_public_spaces_099_001399` | `static_stylized_outdoor_aquatic_landscape_099_001599` |
| `static_stylized_outdoor_suburb_098_001798` | `static_stylized_outdoor_verdant_landscape_099_001999` |
| **Wd split (32 scenes)** for the original fixed-camera trajectory |  |
| `dynamic_photorealistic_articulated_articulated_000_000099` | `dynamic_photorealistic_articulated_articulated_015_000014` |
| `dynamic_photorealistic_articulated_articulated_017_000016` | `dynamic_photorealistic_articulated_articulated_020_000019` |
| `dynamic_photorealistic_articulated_articulated_068_000067` | `dynamic_photorealistic_articulated_articulated_085_000084` |
| `dynamic_photorealistic_articulated_articulated_098_000097` | `dynamic_photorealistic_deformable_deformable_000_000199` |
| `dynamic_photorealistic_deformable_deformable_012_000111` | `dynamic_photorealistic_deformable_deformable_035_000134` |
| `dynamic_photorealistic_deformable_deformable_040_000139` | `dynamic_photorealistic_deformable_deformable_047_000146` |
| `dynamic_photorealistic_deformable_deformable_083_000182` | `dynamic_photorealistic_deformable_deformable_084_000183` |
| `dynamic_photorealistic_fluid_fluid_016_000215` | `dynamic_photorealistic_fluid_fluid_024_000223` |
| `dynamic_photorealistic_fluid_fluid_042_000241` | `dynamic_photorealistic_fluid_fluid_053_000252` |
| `dynamic_photorealistic_fluid_fluid_078_000277` | `dynamic_photorealistic_fluid_fluid_080_000279` |
| `dynamic_photorealistic_multi_motion_multi_motion_001_000300` | `dynamic_photorealistic_multi_motion_multi_motion_028_000327` |
| `dynamic_photorealistic_multi_motion_multi_motion_076_000375` | `dynamic_photorealistic_multi_motion_multi_motion_094_000393` |
| `dynamic_photorealistic_multi_motion_multi_motion_095_000394` | `dynamic_photorealistic_rigid_rigid_000_000499` |
| `dynamic_photorealistic_rigid_rigid_006_000405` | `dynamic_photorealistic_rigid_rigid_027_000426` |
| `dynamic_photorealistic_rigid_rigid_046_000445` | `dynamic_photorealistic_rigid_rigid_073_000472` |
| `dynamic_stylized_multi_motion_multi_motion_020_000820` | `dynamic_stylized_rigid_rigid_060_000960` |
| **MultiCam split (24 held-out scenes)** for the original trajectory |  |
| 18 and 24 mm: `1`, `616`, `1764`, `2146`, `2529`, `2911`, `3294` |  |
| 35 and 50 mm: `1`, `616`, `1764`, `2529`, `2911` |  |

# F Additional Qualitative Results

We expand on the capabilities shown in Figure 2 with additional examples. Each row shows representative context views with their recorded camera frustums (blue), the requested camera trajectory (dotted orange), and three target views with their frustums (orange). Video prompts show sampled frames; dense image prompts show a subset of the supplied images. All panels within a row use the same source run, retaining its native images and camera calibration.

![](images/2d08f2ec8a04b40617ec3deb79263047a9d488e8e4daf436efd3daf9fa8128fc.webp)

Figure 11: **Camera control.** AVM uses image context to generate target views along requested camera paths in photographic and stylized scenes.

![](images/861a54c6ccfd3df4271295daac99f22742261545758d9f225fea073694341da6.webp)

Figure 12: **Image context.** One or more posed images provide context for target views at the requested camera poses.

![](images/0e6fb7d4bb899269b75c979e20c17be6cec7e87685b6050cacfb80d42b33ec6b.webp)

Figure 13: **Video stream context.** A single input video provides context for target views at requested camera poses and timestamps. Each mosaic shows sampled input frames.

![](images/955692231fd57fdab4dfee3137fde7ba16efed276cf802af1a32f611bb8abb83.webp)

Figure 14: **Video rig context.** Synchronized streams from four camera rigs provide *synced* context at the target timestamps.

![](images/9814869262e6ca1fd114859bb79328275638939e8612b916962f9f7d57c6ccf7.webp)

Figure 15: **Dense view prefilling.** A dense set of posed images provides prefill context for target views along the requested trajectory. The mosaic shows a subset of the inputs.

![](images/2c3329ec293e5cbff00a6ad587c52e154bbdc13932219d569070ba236819b88d.webp)

Figure 16: **Dynamics.** Target views show scene motion as timestamps advance and the camera follows the requested trajectory.

![](images/d65eeb86898a107cd0533280b5d134a037d0d50992f32121598a8195a8e79312.webp)

Figure 17: **Event prompting.** Instruction labels specify the requested content changes as AVM generates target views along the camera path.

![](images/3e73615ad484ce59acf49be52e96956a59deaca2245b5c221f846603a5b3e680.webp)

Figure 18: **Long-horizon consistency.** Target views at revisited locations illustrate scene persistence after long camera trajectories in static and dynamic scenes.

![](images/08e059474b82ebbbc71fa1ad512905040d937a18a77a3cbbe5b13d550557c5d2.webp)

Figure 19: **Perpetual view streaming.** AVM generates successive blocks along an extended camera path. New target views extend the stream and become available as history context.
