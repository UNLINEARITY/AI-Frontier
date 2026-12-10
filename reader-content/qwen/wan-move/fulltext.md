---
id: qwen:wan-move
title: Wan-Move: Motion-controllable Video Generation via Latent Trajectory Guidance
source_url: https://arxiv.org/abs/2512.08765
source_sha256: d9a58b9d2755593daeac68fd1ff16c24e6acf21b605077b53c9a007c14d384d3
ocr_sha256: f78f49bed072866ffc9c428cfa6957537d6369d2a0c2033f5d964f0af4a26965
---

# Wan-Move: Motion-controllable Video Generation via Latent Trajectory Guidance

Ruihang Chu $^{1,2*†‡}$ Yefei He $^{1*}$ Zhekai Chen $^{3*}$ Shiwei Zhang $^{1†}$ Xiaogang Xu $^{4}$ Bin Xia $^{4}$ Dingdong Wang $^{4}$ Hongwei Yi Xihui Liu $^{3}$ Hengshuang Zhao $^{3}$ Yu Liu $^{1}$ Yingya Zhang $^{1}$ Yujiu Yang $^{2†}$

$^{1}$ Tongyi Lab, Alibaba Group $^{2}$ Tsinghua University $^{3}$ HKU $^{4}$ CUHK

Github: https://github.com/ali-vilab/Wan-Move

\*Equal contribution $^{\dagger}$Corresponding authors $^{\ddagger}$Project leader.

## Abstract

We present Wan-Move, a simple and scalable framework that brings motion control to video generative models. Existing motion-controllable methods typically suffer from coarse control granularity and limited scalability, leaving their outputs insufficient for practical use. We narrow this gap by achieving precise and high-quality motion control. Our core idea is to directly make the original condition features motion-aware for guiding video synthesis. To this end, we first represent object motions with dense point trajectories, allowing fine-grained control over the scene. We then project these trajectories into latent space and propagate the first frame's features along each trajectory, producing an aligned spatiotemporal feature map that tells how each scene element should move. This feature map serves as the updated latent condition, which is naturally integrated into the off-the-shelf image-to-video model, e.g., Wan-I2V-14B, as motion guidance without any architecture change. It removes the need for auxiliary motion encoders and makes fine-tuning base models easily scalable. Through scaled training, Wan-Move generates 5-second, 480p videos whose motion controllability rivals Kling 1.5 Pro's commercial Motion Brush, as indicated by user studies. To support comprehensive evaluation, we further design MoveBench, a rigorously curated benchmark featuring diverse content categories and hybrid-verified annotations. It is distinguished by larger data volume, longer video durations, and high-quality motion annotations. Extensive experiments on MoveBench and the public dataset consistently show Wan-Move's superior motion quality. Code, models, and benchmark data are made available.

## 1 Introduction

Motion lies at the heart of video generation as it fundamentally transforms static images into dynamic visual narratives. Recognizing its importance, both the research community $[1, 2, 3]$ and commercial players $[4, 5, 6]$ have devoted considerable effort to controlling motion in video generative models.

The essence of motion control lies in injecting a motion guidance signal into the video generation process. Thus, the two key choices are (i) how to represent the guidance signal and (ii) how to integrate it into the generator. First, existing motion guidance representations can be broadly classified into sparse and dense types. Sparse representations include bounding boxes $[7, 8]$ and segmentation masks $[1, 9, 10]$. Although these signals can steer an object's global movement, they fail to control

Generated video (5s)

![](images/ad45d392598227cafefe8c2ddd5a554d34038199298292b8d03579dc3c6e4635.webp)  
Figure 1: Wan-Move is a image-to-video generation framework that supports diverse motion control applications. The generated samples (832×480p, 5s) exhibits high visual fidelity and accurate motion.

local motions. In contrast, dense representations, such as pixel-wise optical flow $[2, 11, 12, 3]$ and point trajectories $[13, 14]$, offer more fine-grained control ability. Yet, optical flow requires an additional model for flow estimation during inference, which adds cumulative errors across frames and hampers scalability. While point trajectories are easy to specify during inference, each track is only a single-pixel thread and lacks surrounding spatial context. This makes it hard to align textures and motion patterns across neighboring regions. Second, to inject the guidance signal into generative models, a range of motion encoders have been designed $[14, 15, 1, 13, 16, 17]$, with ControlNet $[18]$ being a popular way to fuse motion cues. However, all of these pipelines introduce extra motion-aware modules, which may degrade the motion signal during processing and make it harder to fine-tune the video-generation backbone at scale.

To tackle these challenges, we present Wan-Move, a novel motion-control framework that builds on the existing image-to-video (I2V) generation model without adding auxiliary motion-processing modules. Our core idea is to inject motion information by directly editing the image condition features. We turn it into an updated latent guide that conveys both appearance and motion throughout video generation. Thanks to this simple and effective design, Wan-Move delivers high-quality motion control and scales easily by fine-tuning the powerful I2V backbone.

Specifically, we represent motion trajectories using point tracks $[13]$ as they capture fine-grained local and global movement. Unlike prior work $[13]$ that embeds point trajectories into latent features, we transfer each trajectory from pixel space into latent coordinates. As I2V generation aims to animate the first frame, we guide this process by copying the first-frame feature at each tracked position to its corresponding location in later frames along the latent trajectory. Each copied feature preserves rich context, thus the propagated signal drives more natural local motion, as verified in Sec. 5.3. Moreover, since motion guidance is injected by editing the image condition features, we add no extra modules. As a result, Wan-Move can plug straight into the I2V backbone, such as Wan-I2V-14B $[19]$, and support scalable fine-tuning with fast convergence. Fig. 1 shows that Wan-Move generates high-fidelity video clips (832×480p, 5s) with precise motion control, enabling a diverse set of applications, as illustrated in Sec. 5.4. To our best knowledge, it is the first research model (to be open-sourced) to match the visual quality of commercial products such as Kling 1.5 Pro's Motion Brush $[4]$.

To set a rigorous, comprehensive evaluation for motion-control methods, we introduce a free-license benchmark termed MoveBench. Compared with existing benchmarks $[20, 21, 22]$ that offer fewer clips, shorter durations, and incomplete motion annotations, MoveBench provides more data, greater diversity, and reliable motion annotations (Fig. 5). Concretely, we design a curation pipeline to categorize the video library into 54 content categories, 10-25 videos each, giving rise to over 1000 cases to ensure a broad scenario coverage. All video clips maintain a 5-second duration to facilitate evaluation of long-range dynamics. Every clip is paired with detailed motion annotations for single or multiple objects. They include both precise point trajectories and sparse segmentation masks to fit a wide range of motion-control models. We ensure annotation quality by developing an interactive labeling pipeline. It combines human labeling with SAM $[23]$ predictions, marrying annotation precision with automated scalability. In summary, our contributions are as follows:

\- We propose Wan-Move for motion control in image-to-video generation. Unlike prior approaches that require motion encoding, it injects the motion guidance by editing condition features, adding no new modules and allowing the easy fine-tuning of base models at scale.

\- We introduce MoveBench, a comprehensive and well-curated benchmark to assess motion control. A hybrid human+SAM labeling pipeline ensures annotation quality.

\- Extensive experiments on MoveBench and public datasets show that Wan-Move supports diverse motion-control tasks and delivers commercial-grade results with scaled training.

## 2 Related Work

Video generation models. Visual generation $[24, 25, 26, 27, 28]$ has attracted increasing attention in recent years. Video diffusion models $[29]$ pioneer the extension of denoising diffusion probabilistic models (DDPMs) to video generation through a 3D U-Net architecture. Subsequent advancements, such as Imagen Video $[30]$ and Phenaki $[31]$, enhance this framework to produce longer and higher-resolution sequences. Nevertheless, these CNN-based approaches $[32, 33, 34]$ face limitations in capturing long-range spatiotemporal dependencies. Transformer-based architectures $[35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51]$ overcome this bottleneck and greatly improve training scalability. Recent innovations, including CogVideoX $[52]$ and HunyuanVideo $[6]$, further validate the efficacy of spatio-temporal attention mechanisms for coherent video synthesis. Notably, Wan $[19]$ introduces an efficient framework for both text-to-video and image-to-video generation, setting a new standard for open-source video models. Our Wan-Move, introduces how to leverage latent trajectory guidance to enable motion control upon the image-to-video diffusion model, enabling precise motion control while preserving visual fidelity.

Motion-controllable video generation. To adapt pretrained video generation models for motion-controllable synthesis, training-free methods $[53, 54, 55, 56]$ optimize input noisy latents or manipulate attention mechanisms, enabling zero-shot control. However, these approaches often exhibit performance degradation when controlling fine-grained or multi-object motion. In contrast, fine-tuning based methods $[57, 2, 15, 1, 3, 14, 20, 58, 16, 59, 60, 61, 10, 12, 62, 63, 64]$ leverage diverse motion signals and introduce various techniques to integrate them into the base model. While these methods significantly enhance output quality, they typically require auxiliary encoders or fusion modules, complicating the model architecture and limiting training scalability. Among these studies, the most relevant to our work is Motion Prompting $[13]$, as both employ point trajectories to represent motion guidance. However, we differ in two key aspects. First, Motion Prompting $[13]$ encodes point tracks via random embeddings in pixel space, where the guidance is pixel-level threads that lack surrounding context to offer local control. We express point trajectories in latent space using the image feature, providing rich local information and finer control. Second, Motion Prompting $[13]$ integrates motion guidance through a separate ControlNet $[18]$, whereas we directly use the pretrained base model without architectural modifications, which facilitates its scalable fine-tuning. Sec. 5.3 provides quantitative and qualitative evidence of our advantages.

For more specific robotic scenarios, works $[65, 66]$ rely on pretrained DINOv2 features $[67]$ to transfer object representations across frames for motion control in generated videos, yet both delivers DINOv2's limitation in representing motion signals. DINOv2 excels at high-level semantic encoding but lacks fine-grained object details. Thus, GEM $[1]$ employs additional identity embeddings to distinguish objects and train an ObjectNet to bridge the domain gap between DINOv2 and the UNet's feature space. Moreover, the 14 patch size in DINOv2 may restrict the granularity of the proposed control. In contrast, our approach mitigates these limitations by employing native VAE in I2V foundation models without relying on any auxiliary modules (e.g., identity embeddings).

![](images/d2c5a78d0b57b58e5f31f146de1ac726694d3076c1a2b99236d3e4cdd0a5cbce.webp)  
Figure 2: (a) To inject motion guidance, we transfer point trajectories from videos to latent space, then replicate the first frame feature into subsequent zero-padded frames along each latent trajectory. (b) Wan-Move is trained upon an existing image-to-video generation model (e.g., work [19, 34]), with an efficient latent feature replication step (as in (a)) to update the condition feature. The CLIP [70] image encoder and umT5 [71] text encoder from the base model are omitted for simplicity.

Benchmark for motion-controllable video generation. Most motion-controllable work evaluates on small, task-specific datasets, which are typically ad hoc, limited in scope, or insufficient for evaluating long-range dynamics and multi-object interactions. For example, datasets such as DAVIS $[21]$ and VIPSeg $[22]$ have been repurposed for trajectory control methods, yet their short clip durations and sparse annotations make them inadequate for assessing long-term consistency or complex interactions. While MagicBench $[20]$ expands to 600 video clips, it categorizes samples solely by object count and relies on automatically generated labels from noisy pipelines, limiting the annotation precision. To address these limitations, we introduce MoveBench, a comprehensive benchmark for motion-controllable video generation. It includes carefully selected 1018 videos with extensive annotations, long-range dynamics, and 54 well-classified content patterns.

## 3 Method

### 3.1 Preliminary

Video diffusion models [29, 19, 6, 68] apply Gaussian noise to clean data during the forward process and learn a reverse process to denoise and generate videos. To reduce computational costs, the denoising network typically operates on latent video representations obtained from a pretrained VAE [69]. Given an input video $\mathbf{V} \in \mathbb{R}^{(1 + T) \times H \times W \times 3}$, the encoder $\mathcal{E}$ compresses both the temporal and spatial dimensions with compression ratios $f_t$ (temporal) and $f_s$ (spatial), while expanding the channel dimension to $C$, yielding $\mathbf{x} = \mathcal{E}(\mathbf{V}) \in \mathbb{R}^{(1 + \frac{T}{f_t}) \times \frac{H}{f_s} \times \frac{W}{f_s} \times C}$. The decoder $\mathcal{D}$ then reconstructs the video from the latent representation as $\hat{\mathbf{V}} = \mathcal{D}(\mathbf{x})$.

Our work focuses on motion-controllable image-to-video (I2V) generation, where models are required to generate motion-coherent videos based on the input first-frame image and motion trajectories. While the first frame will be encoded into the condition feature $z_{image}$ by the VAE, motion trajectories, which can be represented in diverse formats, remain in pixel space. Thus, the key challenge lies in effectively encoding motion trajectories into the condition feature $z_{motion}$ and injecting it into the generative model. To avoid the signal degradation and training difficulties associated with additional motion encoder and fusion modules, we aim to develop a motion-control framework that leverages existing I2V models without architectural modifications, as detailed below.

### 3.2 Latent Trajectory Guidance

To enable video generation conditioned on the first frame, an effective approach of popular I2V models $[19, 34]$ concatenates the latent noise $x_{t}$ and the first-frame condition feature $z_{image}$ along the channel dimension.

$z_{image}$ is obtained by encoding the first frame I along with zero-padded subsequent frames $0_{T\times H\times W\times C}$ using a pretrained VAE encoder E:

$$
\mathbf {z} _ {\text {image}} = \mathcal {E} \left(\operatorname{concat} \left[ \mathbf {I}, \mathbf {0} _ {T \times H \times W \times 3} \right]\right) \in \mathbb {R} ^ {(1 + \frac {T}{f _ {t}}) \times \frac {H}{f _ {s}} \times \frac {W}{f _ {s}} \times C}.\tag{1}
$$

For motion guidance representation, we adopt point trajectories, following prior studies $[13, 14]$, as they provide fine-grained control and capture both local and global motion. Formally, a point trajectory of length $1 + T$ can be represented as $\mathbf{p} \in \mathbb{R}^{(1+T) \times 2}$, where $\mathbf{p}[n] = (x_n, y_n)$ specifies the trajectory location in the n-th frame in the pixel space. Existing methods often employ auxiliary modules to encode and integrate trajectories into the backbone. Yet, this approach may degrade motion signals during motion encoding. In addition, training extra modules increases the complexity of fine-tuning the base model at scale. This raises a key question: Can we inject pixel-space motion guidance without auxiliary modules?

Intuitively, I2V generation aims to animate the first frame, while motion trajectories specify object positions in each subsequent frame. Given the translation equivariance of VAE models, latent features at corresponding trajectory positions should closely resemble those in the first frame. Motivated by this, we propose encoding trajectories directly into latent space via spatial mapping, eliminating the need for an extra motion encoder:

$$
\tilde {\mathbf {p}} [ n ] = \left\{ \begin{array}{l l} \frac {\mathbf {p} [ n ]}{f _ {s}} & \text {if} n = 0, \\ \frac {\sum_ {i = (n - 1) \cdot f _ {t} + 1} ^ {n \cdot f _ {t}} \mathbf {p} [ i ]}{f _ {t} \cdot f _ {s}} & 1 \leq n \leq \frac {T}{f _ {t}}, \end{array} \right.\tag{2}
$$

The latent trajectory position at the first frame is derived by spatial mapping, while for subsequent frames, it is averaged over each consecutive $f_{t}$ frames. This deterministically transforms pixel-space trajectories into latent space. To inject the obtained latent trajectories, we extract the latent features of the first frame at the initial trajectory point $\tilde{p}[0]$ and replicate them across subsequent frames according to $\tilde{p}$, leveraging the translation equivariance of latent features, as shown in Fig. 2 (a):

$$
\mathbf {z} _ {\text { image }} [ n, \tilde {\mathbf {p}} [ n, 0 ], \tilde {\mathbf {p}} [ n, 1 ],: ] = \mathbf {z} _ {\text { image }} [ 0, \tilde {\mathbf {p}} [ 0, 0 ], \tilde {\mathbf {p}} [ 0, 1 ],: ] \quad \text { for } \quad n = 1, \dots , \frac {T}{f _ {t}}.\tag{3}
$$

Here, $z_{image}[t,h,w,:]$ denotes the feature vector at temporal index t, height h, and width w. This operation efficiently injects motion guidance into the condition feature by updating $z_{image}$, eliminating the need for explicit motion condition features and injection modules. An overview of the WanMove generation framework is presented in Fig. 2(b). When multiple visible point trajectories coincide at a given spatiotemporal position, we randomly select one trajectory's corresponding first-frame feature.

### 3.3 Training and Inference

Training data. We curate a high-quality training dataset, which undergoes rigorous two-stage filtering to ensure both visual quality and motion consistency. First, we manually annotate the visual quality of 1,000 samples and use them to train an expert scoring model for initial quality assessment. To further enhance temporal coherence, we introduce a motion quality filtering stage. Specifically, for each video, we extract SigLIP [72] features from the first frame and compute the mean SigLIP features for the remaining frames. The cosine similarity between these features serves as our stability metric. Based on empirical analysis of 10,000 samples, we establish a threshold to retain only videos where the content remains consistent with the initial frame. This two-stage pipeline produces a final dataset of 2 million high-quality 720p videos with strong visual quality and motion coherence. Additional details on the training data sources are provided in the supplementary material.

Modeling training. Based on our training dataset, we use CoTracker $[73]$ to track the trajectories of a dense $32\times32$ grid of points. For each training iteration, we sample k trajectories from a mixed distribution: with $5\%$ probability, no trajectory is used $(k = 0)$; with $95\%$ probability, $k$ is uniformly sampled from 1 to 200. Notably, we retain a $5\%$ probability of dropping motion conditions, which effectively preserves the model's original image-to-video generation capability. For the selected trajectories, we extract the first-frame features and replicate them to subsequent zero-padded frames, as formalized by Eq. (3). Since CoTracker distinguishes between visible and occluded point trajectories, we perform feature replication only along the visible trajectories. During training, the model parameters $\theta$ is initialized from the I2V model [19] and fine-tuned to predict the vector field $\mathbf{v}_t(\mathbf{x}_t)$ that transports samples from the noise distribution to the data distribution [74]:

![](images/8d9608d0cf7112ba67ba76b0918296431f8dd1af53ee05b6fe97cc5809709710.webp)  
Figure 3: Construction pipeline of MoveBench to obtain high-quality samples with rich annotations.

![](images/8c752f96bf7d744631136515039c59e6b2e833800e97bae4d71967aac63e2ad2.webp)  
Figure 4: Balanced sample number per class.

<table><tr><td rowspan="2">Benchmark</td><td colspan="3">Statistics</td><td colspan="2">Trajectory annotations</td></tr><tr><td>Videos</td><td>Frames</td><td>Video categorization</td><td>Mask track</td><td>Point track</td></tr><tr><td>DAVIS</td><td>50</td><td>35-100</td><td></td><td></td><td></td></tr><tr><td>VIPSeg (val)</td><td>343</td><td>24</td><td></td><td></td><td></td></tr><tr><td>MagicBench</td><td>600</td><td>49</td><td></td><td></td><td></td></tr><tr><td>MoveBench</td><td>1018</td><td>81</td><td></td><td></td><td></td></tr></table>

Figure 5: Comparison with related benchmarks.

$$
\mathcal {L} _ {\mathrm{FM}} (\theta) = \mathbb {E} _ {t, \mathbf {x} _ {t}, \mathbf {c}} \left[ \| \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t, \mathbf {c}) - \mathbf {v} _ {t} (\mathbf {x} _ {t}) \| ^ {2} \right],\tag{4}
$$

where $\mathbf{c}$ denotes the union of the generation condition.

Inference with Wan-Move. The inference process closely resembles the original I2V model, with an additional latent feature replication operation. Specifically, Wan-Move conditions generation on three inputs: (1) a text prompt, (2) an input image as the first frame, and (3) sparse or dense point trajectories for motion control. Pretrained umT5 [71] and CLIP [70] models are employed to encode global context from the text prompt and first frame, respectively. The resulting image embedding $z_{global}$ and text embeddings $z_{text}$ are then injected into the DiT backbone via decoupled cross-attention [18]. Additionally, a VAE is used to extract the first-frame condition feature $z_{image}$, which will be injected through latent feature replication (as detailed in Sec. 3.2). Classifier-free guidance is applied to enhance alignment with conditional information. Formally, let unconditional vector field $\mathbf{v}_{\mathrm{uncond}} = \mathbf{v}_{\theta}(\mathbf{x}_{t}, t, \mathbf{z}_{\mathrm{image}}, \mathbf{z}_{\mathrm{global}})$, and conditional vector field $\mathbf{v}_{\mathrm{cond}} = \mathbf{v}_{\theta}(\mathbf{x}_{t}, t, \mathbf{z}_{\mathrm{image}}, \mathbf{z}_{\mathrm{global}}, \mathbf{z}_{\mathrm{text}})$. The guided vector field $\tilde{\mathbf{v}}_{\theta}(\mathbf{x}_{t}, t, \mathbf{z}_{\mathrm{image}}, \mathbf{z}_{\mathrm{global}}, \mathbf{z}_{\mathrm{text}})$ is a weighted combination of the conditional and unconditional outputs, with the guidance scale w:

$$
\tilde {\mathbf {v}} _ {\theta} (\mathbf {x} _ {t}, t, \mathbf {z} _ {\text {image}}, \mathbf {z} _ {\text {global}}, \mathbf {z} _ {\text {text}}) = \mathbf {v} _ {\text {uncond}} + w (\mathbf {v} _ {\text {cond}} - \mathbf {v} _ {\text {uncond}})\tag{5}
$$

## 4 MoveBench

Current benchmarks for motion-controllable video generation suffer from small scale, short duration, and lack precise, comprehensive motion annotations, thus introducing bias and limiting granularity. To address these gaps, we introduce MoveBench, a high-quality benchmark with 1018 videos (480×832 resolution, 5-second duration), designed for comprehensive evaluation of motion-controllable generation, as illustrated in Fig. 3-5. The evaluation videos are selected from Pexels [75], a large-scale, high-quality dataset containing about 400K videos, all released under a free license.

MoveBench combines algorithmic curation with human expertise to ensure diverse, representative, and precisely annotated motion data. Compared to prior works, it offers three key features: (i) High quality. We curate videos through a rigorous four-stage pipeline, as illustrated in Fig. 3(a). We first utilize the expert scoring model obtained from Sec. 3.3 to score videos based on visual quality, filtering out low-quality content. Then, the selected videos are cropped to 480p and uniformly sampled to 81 frames to ensure temporal consistency. Finally, videos are clustered into 54 content categories and we manually select the 15-25 most representative examples for each category, balancing diversity and quality (Fig. 4). (ii) Precise annotations. As shown in Fig. 5, we provide both point and mask annotations, so that methods using mask guidance signals can also be evaluated using our benchmark. To precisely annotate motion regions, we design an interactive annotation interface as shown in Fig. 3. Annotators click on a target region in the first frame, prompting SAM [23] to generate an initial mask. When the mask exceeds the desired area, annotators add negative points to exclude irrelevant regions. This is critical for isolating articulated motions or small objects in cluttered scenes. After annotation, each video contains at least one point indicating a representative motion, with 192 videos additionally including multiple-object motion trajectories. (iii) Detailed captions. As captions [76, 77, 78] are validated critical for generation tasks, we use powerful Gemini [79] to generate dense descriptions covering objects, actions, and camera dynamics. Unlike segmentation datasets like DAVIS [21], our captions are tailored for video generation tasks.

Table 1: Performance comparisons on MoveBench and DAVIS. Wan-Move consistently yields substantial improvements in both visual fidelity and motion quality across all metrics.

<table><tr><td rowspan="2">Method</td><td colspan="5">MoveBench</td><td colspan="5">DAVIS</td></tr><tr><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>ImageConductor [58]</td><td>34.5</td><td>424.0</td><td>13.4</td><td>0.49</td><td>15.6</td><td>54.2</td><td>513.6</td><td>11.6</td><td>0.47</td><td>14.8</td></tr><tr><td>LeviTor [16]</td><td>18.1</td><td>98.8</td><td>15.6</td><td>0.54</td><td>3.4</td><td>22.0</td><td>115.4</td><td>13.3</td><td>0.51</td><td>3.7</td></tr><tr><td>Tora [14]</td><td>22.5</td><td>100.4</td><td>15.7</td><td>0.55</td><td>3.3</td><td>25.9</td><td>129.2</td><td>13.7</td><td>0.49</td><td>3.5</td></tr><tr><td>MagicMotion [20]</td><td>17.5</td><td>96.7</td><td>14.9</td><td>0.56</td><td>3.2</td><td>24.2</td><td>113.4</td><td>12.8</td><td>0.53</td><td>3.5</td></tr><tr><td>Wan-Move (Ours)</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td><td>14.7</td><td>94.3</td><td>16.5</td><td>0.61</td><td>2.5</td></tr></table>

Text prompt
A close-up shot shows a person using an electric planer to smooth a wooden board. Both of his hands are gripping the planer. As the planer moves, wood shavings fly off the board.

![](images/4a748350ca2a102fce46b8f90846f75eec0210b6a6873a79725325fc46efc9ac.webp)  
Figure 6: Qualitative comparisons between Wan-Move and recent approaches, including both academic methods $[58, 16]$ and commercial solutions $[4]$. Motions that deviate from the specified trajectories and major visual artifacts are marked with red dots and boxes, respectively.

## 5 Experiment

### 5.1 Experimental Setup

Wan-Move is implemented on top of Wan-I2V-14B $[19]$, a state-of-the-art image-to-video (I2V) generation model. As described in Sec. 3.3, we fine-tune Wan-Move on a high-quality dataset consisting of 2M high-quality videos. Only the DiT backbone is trainable, while the image and text encoders remain frozen. During inference, we use a classifier-free guidance scale w of 5.0 unless otherwise specified. Detailed training configurations are provided in the supplementary material.

To quantitatively evaluate the fidelity of generated videos, we compute standard video quality metrics including FID $[80]$, FVD $[81]$, PSNR, and SSIM $[82]$. To assess motion accuracy, we measure the L2 distance between ground truth tracks and those estimated from generated videos, following $[13]$ in denoting this metric as end-point error (EPE). All evaluations are performed at a resolution of 480p.

![](images/3ab7e6dbdc701d08dfb57db1e2e02e1647bc75954e5ee45101b9540c01237e9d.webp)  
Figure 7: Qualitative comparisons with MagicMotion [20], controlling motions using sparse signals (i.e., bounding boxes) as input. Motions that break the guidance are marked with red dots.

Table 2: MoveBench multi-object motion results.

<table><tr><td>Method</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>ImageConductor</td><td>77.5</td><td>764.5</td><td>13.9</td><td>0.51</td><td>9.8</td></tr><tr><td>Tora</td><td>53.2</td><td>350.0</td><td>14.5</td><td>0.54</td><td>3.5</td></tr><tr><td>Wan-Move (Ours)</td><td>28.8</td><td>226.3</td><td>16.7</td><td>0.62</td><td>2.2</td></tr></table>

Table 3: Our win rates in 2AFC human study.

<table><tr><td>Method</td><td>Motion accuracy</td><td>Motion quality</td><td>Visual quality</td></tr><tr><td>LeviTor</td><td>98.2</td><td>98.0</td><td>98.8</td></tr><tr><td>Tora</td><td>96.2</td><td>93.8</td><td>98.4</td></tr><tr><td>MagicMotion</td><td>89.4</td><td>96.4</td><td>98.2</td></tr><tr><td>Kling 1.5 Pro</td><td>47.8</td><td>53.4</td><td>50.2</td></tr></table>

Table 4: Ablation on motion guidance strategies.

<table><tr><td>Motion guidance</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>Pixel replication</td><td>17.3</td><td>91.0</td><td>15.3</td><td>0.56</td><td>3.7</td></tr><tr><td>Random track embedding</td><td>15.4</td><td>89.2</td><td>16.1</td><td>0.59</td><td>2.7</td></tr><tr><td>Latent feature replication</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td></tr></table>

Table 5: Ablation on condition fusion strategies.

<table><tr><td>Cond. fusion</td><td>FID↓</td><td>FVD↓</td><td>EPE↓</td><td>Latency (s)</td></tr><tr><td>ControlNet</td><td>12.4</td><td>84.6</td><td>2.5</td><td>987 (+225)</td></tr><tr><td>Concat. (Ours)</td><td>12.2</td><td>83.5</td><td>2.6</td><td>765 (+3)</td></tr></table>

### 5.2 Main Results

Single-object motion control. We present an extensive comparison between Wan-Move and recent motion-controllable video generation methods $[58, 16, 14, 20, 4]$. Quantitative results on MoveBench and the public DAVIS $[21]$ are shown in Table 1. Qualitative visualizations are presented in Fig. 6. Unlike other methods that rely on point tracks for motion guidance, MagicMotion $[20]$ takes as input sparse masks and bounding boxes. Since boxes can be directly derived from segmentation masks, they are inherently compatible with MoveBench that covering mask annotations. Hence, we also conduct comparisons using box-based inputs in Fig. 7. Among these methods, ImageConductor $[58]$ exhibits poor performance in both image and motion quality, which can be attributed to its reliance on direct pixel-level trajectory injection, where single-pixel features lack sufficient semantic and texture information. The remaining methods report similar EPE (3.2–3.4), despite differing motion guidance approaches: Levitor $[16]$ and MagicMotion $[20]$ utilize the complex ControlNet $[18]$, while Tora $[14]$ adopts the lightweight adaLN $[35]$. Notably, our method achieves the best motion control performance (lowest EPE) and video quality (highest PSNR and SSIM) through latent trajectory replication without introducing additional parameters. This underscores the effectiveness of our latent trajectory guidance in adhering to motion constraints. Consistent results on the DAVIS dataset further validate the robustness of our approach.

Multi-object motion control. As MoveBench includes 192 cases with annotated multi-object motion, we further evaluate Wan-Move against baselines $[58, 14]$ on this challenging setting, as presented in Table 2. Our method achieves significantly lower FVD and reduced EPE compared to other methods, highlighting its precise adherence to motion constraints in more complex scenarios.

Human study. We conduct a two-alternative forced-choice (2AFC) human evaluation comparing Wan-Move with SOTA approaches $[14, 4, 16, 20]$. Each method generated 50 conditioned samples, which are evaluated by 20 participants. The results, presented in Table 3, report Wan-Move's win rates across three metrics: motion accuracy, motion quality, and visual quality. Compared to Tora $[14]$, Wan-Move achieves win rates exceeding 96% in all categories. When evaluated against the commercial model Kling 1.5 Pro, our method demonstrates competitive performance, with superior win rates in motion quality. This narrows the gap between research-oriented and commercial models.

### 5.3 Ablation Study

Trajectory guidance strategy. We investigate the impact of motion guidance strategies on video

Input first frame    Pixel replication    Random track embed.    Latent feat. replication quality and motion consistency. Quantitative and qualitative results as presented in Table 4 and Fig. 8, respectively. Pixel replication applies pixel-level copy-paste along the original trajectory, followed by VAE encoding. Yet, since single-pixel features contain limited semantic and texture information, the resulting motion control is weak, as reflected by a high EPE value of 3.7 and generation

Table 6: Ablation on maximum number of point trajectories (see Sec. 3.3) during training.

<table><tr><td>Number</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>N=10</td><td>12.8</td><td>86.6</td><td>17.6</td><td>0.62</td><td>3.3</td></tr><tr><td>N=100</td><td>12.9</td><td>84.7</td><td>17.7</td><td>0.65</td><td>2.7</td></tr><tr><td>N=200</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td></tr><tr><td>N=500</td><td>13.3</td><td>83.9</td><td>17.6</td><td>0.63</td><td>3.0</td></tr><tr><td>N=1024</td><td>13.4</td><td>83.7</td><td>17.2</td><td>0.61</td><td>3.9</td></tr></table>

Table 7: Ablation on actual number of point trajectories during inference.

<table><tr><td>Number</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>N=0</td><td>12.8</td><td>87.9</td><td>17.9</td><td>0.64</td><td>12.4</td></tr><tr><td>N=1</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td></tr><tr><td>N=16</td><td>10.6</td><td>78.3</td><td>18.2</td><td>0.67</td><td>2.2</td></tr><tr><td>N=512</td><td>7.7</td><td>51.0</td><td>20.3</td><td>0.75</td><td>1.5</td></tr><tr><td>N=1024</td><td>6.2</td><td>45.2</td><td>21.9</td><td>0.79</td><td>1.1</td></tr></table>

![](images/e08071a331c04ac74e22b3a5e7310d93f1db0a3b9047132ca25a581ba071817f.webp)  
Figure 8: Visualization of various guidance strategies.

failures (see Fig. 8). The random track embedding approach, originally proposed for pixel space representations [13], is adapted to assign randomly initialized embeddings in latent space for injecting motion guidance. While effective for rigid single-region control, this approach fails to incorporate contextual information from surrounding regions, resulting in suboptimal video quality (lower PSNR and SSIM) and stiff motion near tracked points. For example, the hand moves, but surrounding bread remains static in Fig. 8. In contrast, our proposed latent feature replication method achieves superior video quality (highest PSNR of 17.8) and precise motion control (lowest EPE of 2.6).

Condition fusion strategy. We compare different motion condition approaches, namely ControlNet $[18]$ and direct concatenation (our approach). The results are presented in Table 5. Notably, simple concatenation of motion conditions with input noise achieves performance comparable to ControlNet in motion-controllable generation. Yet, ControlNet introduces significant additional modules, substantially increasing inference latency by 225 seconds over the original I2V model. In contrast, Wan-Move preserves the base model architecture and only adds a one-time trajectory extraction process, increasing just 3-second inference time.

Number of point trajectories during training. Table 6 evaluates the impact of the maximum number of point tracks $(N)$ during training. As $N$ increases from 10 to 200, the model's motion-following capability improves progressively, evidenced by the decreasing EPE. The optimal performance, in terms of both structural similarity (SSIM) and EPE, is achieved at $N = 200$. However, further increasing the number of point tracks leads to a rise in EPE. This can be attributed to the mismatch between the dense point tracks in the training and the sparse point tracks during evaluation.

## Number of point tracks during inference.

Table 12 ablates the performance of Wan-Move across varying numbers of point trajectories over MoveBench. As the number of tracks increases, EPE drops significantly, indicating better motion guidance and enhanced temporal coherence. When reaching the maximum number of point trajectories extracted by CoTracker, Wan-Move achieves the lowest EPE of 1.1. Though it is trained with at most 200 tracks, the model shows strong generalization capability. Notably,

![](images/4f2e67f8aa9c4de9be0a6b1d8a2dca8ac30d50fb3ffb381358e54c201c0fbc61.webp)  
A group of ants is busily moving in and out of the nest. Their bodies display alternating patterns of brown and black.

![](images/743b4a51fdbcb62f3513346a67630d16f8b9d1c94dbdf9b1063baa73195c9e41.webp)  
On a wooden table, a piece of brown burlap is unfolded, revealing a bouquet placed on pink paper. The bouquet consists of layers of purple flowers, pink flowers, and white blossoms.

Figure 9: I2V results of Wan-Move (no point tracks).

naive I2V inference (with no point tracks) yields PSNR and SSIM scores comparable to motion-controlled generation, confirming that our model strongly retains its inherent I2V quality. Naive I2V samples generated by Wan-Move are presented in Fig. 9.

Backbones and data scale. In pursuit of the best generation quality, we initially train Wan-Move with a large-scale dataset and a strong backbone. To ensure a fair comparison with the leading approaches MagicMotion and Tora, we align Wan-Move's backbone and training data scale with them. This yields two variants, i.e., Wan-Move-Cog-23K and Wan-Move-Cog-630K, which are trained on 23K and 630K data samples respectively, using CogVideoX1.5-5B-I2V [52] as backbone. The

Table 8: Ablation on different I2V backbones and training data scale. Wan-Move attains better results under the same setting.

<table><tr><td>Method</td><td>Backbone</td><td>Data scale</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>MagicMotion</td><td>CogVideoX-5B</td><td>23K</td><td>17.5</td><td>96.7</td><td>14.9</td><td>0.56</td><td>3.2</td></tr><tr><td>Wan-Move-Cog-23K</td><td>CogVideoX-5B</td><td>23K</td><td>16.0</td><td>92.3</td><td>16.8</td><td>0.59</td><td>2.8</td></tr><tr><td>Tora</td><td>CogVideoX-5B</td><td>630K</td><td>22.5</td><td>100.4</td><td>15.7</td><td>0.55</td><td>3.3</td></tr><tr><td>Wan-Move-Cog-630K</td><td>CogVideoX-5B</td><td>630K</td><td>14.1</td><td>87.3</td><td>17.2</td><td>0.61</td><td>2.8</td></tr><tr><td>Wan-Move</td><td>Wan2.1-I2V-14B</td><td>2000K</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td></tr></table>

Table 9: Large-motion and out-of-distribution-motion subset.

<table><tr><td>Subset</td><td>Method</td><td>FID↓</td><td>FVD↓</td><td>EPE↓</td></tr><tr><td rowspan="3">Large</td><td>Tora</td><td>29.1</td><td>126.3</td><td>4.3</td></tr><tr><td>MagicMotion</td><td>24.6</td><td>119.3</td><td>4.1</td></tr><tr><td>Wan-Move</td><td>14.5</td><td>86.6</td><td>3.0</td></tr><tr><td rowspan="3">OOD</td><td>Tora</td><td>28.9</td><td>120.2</td><td>4.0</td></tr><tr><td>MagicMotion</td><td>23.5</td><td>115.7</td><td>3.9</td></tr><tr><td>Wan-Move</td><td>13.5</td><td>86.0</td><td>2.8</td></tr></table>

detailed comparison on MoveBench is shown in Table 8. Under the same backbone and data scale, Wan-Move still outperforms these two powerful methods.

Evaluation on large-motion and out-of-distribution motion scenarios. To further verify the model generalizability, we curate subsets from MoveBench containing high-amplitude and out-of-distribution motion control cases. For each video, its motion amplitude score is computed as the average of the top 2% largest optical flow values extracted by RAFT $[83]$. The top 20% highest-score videos are selected as large-motion videos. Besides, we manually curate 50 uncommon motion cases as out-of-distribution subset, including complex foreground–background interactions, objects moving out of frame, and rare camera motions. Evaluation results on these challenging examples are shown in Table 9. Notably, Wan-Move consistently outperforms two leading baselines, with performance gaps further widening under these difficult condition. In addition, Wan-Move's performance only marginally drops compared to its results on the full benchmark, demonstrating its robustness.

### 5.4 Motion Control Applications

As point trajectories can flexibly represent various types of motion, Wan-Move supports a wide range of motion control applications, as showcased in Fig. 1. First, rows 1–2 show object control using single or multiple point trajectories. For camera control (row 3), we can either drag background elements directly or follow the approach of work [13]. The latter estimates a point cloud from a monocular depth predictor [84], projects it along a camera pose trajectory, and applies z-buffering to obtain camera-aligned 2D trajectories. Following work [13], we perform primitive-level control by rotating a virtual sphere to generate projected 2D trajectories for globe motion (row 4). In row 5, we enable motion transfer by applying trajectories extracted from one video to update the condition features of a different image. Row 6 shows 3D rotation control by estimating depth-based positions, applying a rotation, and projecting the results to 2D. We refer readers to the supplementary file for more visualizations and full videos.

## 6 Conclusion and Discussion

We propose Wan-Move, a simple and scalable framework for precise motion control in video generation. It represents motion with point trajectories and transfers them into latent coordinates through spatial mapping, requiring no extra motion encoder. We then inject trajectory guidance into first-frame condition features via latent feature replication, achieving effective motion control without architectural changes. For rigorous evaluation, we further present MoveBench, a comprehensive and well-curated benchmark featuring diverse content categories with hybrid-verified annotations. Extensive experiments on MoveBench and public datasets show that Wan-Move generates high-quality, long-duration (5s, 480p) videos with motion controllability on par with commercial tools like Kling 1.5 Pro's Motion Brush. We believe our open-sourced solution offers an efficient path to scale motion-controllable video generation and will empower a wide range of creators.

Limitations and broader impacts. Wan-Move uses point trajectories to guide motion, which can be unreliable when tracks are missing due to occlusion. While we observe that short-term occlusions can be recovered once the point reappears, showing a degree of generalization, prolonged absence may lead to loss of control (see Appendix). As with other generative models, Wan-Move carries dual-use potential. Its ability to produce realistic, controllable videos can benefit creative industries, education, and simulation, but also risks misuse for generating misleading or harmful content.

## 7 Acknowledgment

This work was supported by the National Natural Science Foundation of China (Grant No. 62576191).

# Wan-Move: Motion-controllable Video Generation via Latent Trajectory Guidance

## Supplementary Material

## Contents

8 Implementation Details 11  
8.1 Training Data Details 11  
8.2 MoveBench Construction Details 11  
8.3 Training and Inference Configuration 12  
9 Additional Experiments 13  
9.1 Choice of Feature Replication Strategies under Trajectory Overlap 13  
9.2 Choice of Different Training Strategies 13  
9.3 Model Performance Under Trajectory Disappearance 13  
9.4 Failure Cases 13  
10 Qualitative Visualizations 14  
10.1 More Qualitative Comparisons 14  
10.2 More Camera Control Results 14  
10.3 More Motion Transfer Results 14  
10.4 More 3D Rotation Results 15

## 8 Implementation Details

### 8.1 Training Data Details

Table 10 presents the composition of the filtered training datasets, which are sourced from Panda70M [85], Pixabay [86], Pexels [75], and YouTube. YouTube videos are independently collected for this study. To prevent data leakage, the videos from Pexels are strictly separated from those in the proposed MoveBench.

All videos for training are captioned using Qwen2.5-VL $[87]$, with the prompt structure illustrated in Fig. 10. This prompt emphasizes motion and camera attributes while preserving the fundamental scene descriptions, ensuring that the model semantically understands the context and generates physically plausible motions. The same captioning prompt is applied to the videos in MoveBench.

### 8.2 MoveBench Construction Details

Video content clustering. Following the initial filtering stage, we conduct a rigorous content clustering process to ensure broad scenario coverage in our benchmark. Specifically, we sample 16 frames per filtered video and compute the average of their SigLip [72] features. Using k-means clustering, we group these features into 54 distinct content categories. Each category label, e.g., Tennis, is then automatically captioned using Qwen2.5-VL [87]. Finally, we manually select the 15–25 most representative videos per category to maintain a balance of diversity.

Interactive labeling. Existing models often fail to accurately identify representative motion regions in videos, as the most prominent motion may not be optimal, and many motions terminate prematurely.

Table 10: The statistics of the training datasets.

<table><tr><td>Dataset source</td><td>Number</td><td>Captioner</td></tr><tr><td>Panda70M [85]</td><td>0.56M</td><td>Qwen2.5-VL</td></tr><tr><td>Pixabay [86]</td><td>0.42M</td><td>Qwen2.5-VL</td></tr><tr><td>Pexels [75]</td><td>0.25M</td><td>Qwen2.5-VL</td></tr><tr><td>YouTube</td><td>0.75M</td><td>Qwen2.5-VL</td></tr></table>

Figure 10: Prompt for video caption.  
![](images/31e9aaeff352367dd6253b0e843868a7ce5b6365e130bee34dc394071290f4a3.webp)

SAM2 Annotations!  
![](images/56dce02f955ed716a327ec2f96e92c8fe82940f8019c3b7b5a38e4b8e682ec82.webp)  
Figure 11: The interactive annotation interface displays the video (left) and its first frame (right). Users click green positive points to specify the start point of a motion trajectory, and red negative points to exclude irrelevant regions if needed. SAM segments the mask of moving objects & regions for user review. To annotate multiple motion trajectories, users must assign different object IDs.

To facilitate precise annotation of motion regions, we introduce an interactive labeling interface (Fig. 11) for selecting the initial motion point and its corresponding mask in the first frame. Annotators begin by selecting a target point in the initial frame, prompting SAM $[23]$ to generate a preliminary segmentation mask. If the mask extends beyond the desired area, negative points can be added to exclude irrelevant regions. This method effectively isolates articulated motions or small objects. For subsequent frames, point trajectories are automatically extracted using CoTracker $[73]$.

### 8.3 Training and Inference Configuration

As illustrated in Sec. 5.1 of the main paper, we employ Wan-I2V-14B [19] as the base I2V model. During training, both the DiT and umT5 components of Wan are wrapped with Fully Sharded Data Parallel (FSDP) [88], with parameters cast to torch.bfloat16 for memory efficiency. The training employs the AdamW optimizer [89] with a weight decay of 1e-3 and a base learning rate of 5e-6. The first 2,000 steps are used for linear warm-up to enable a smooth transition from the initial I2V generation (corresponding to 0 point trajectories) to motion-controllable video generation. We adopt flow matching objective for optimization, where the number of time sampling steps is set to 1,000 during training. To enable large-scale training with long sequences (e.g., 5s video clip), we adopt the Ulysses sequence parallelism strategy [90] following Wan, setting the sequence parallel size to 4. We train our model using 64 NVIDIA A100 GPUs, with each GPU processing a quarter of the sequence length, for a total of 30,000 steps. During inference, we follow Wan's sampling scheme with 50 sampling steps.

Table 11: Impact of feature replication strategies when multiple motion trajectories overlap.

<table><tr><td>strategy</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>Average</td><td>13.1</td><td>83.4</td><td>17,5</td><td>0.63</td><td>2.7</td></tr><tr><td>Random</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td></tr></table>

Table 12: Impact of using a dense-to-sampling training strategy.

<table><tr><td>Strategy</td><td>FID↓</td><td>FVD↓</td><td>PSNR↑</td><td>SSIM↑</td><td>EPE↓</td></tr><tr><td>Dense-to-Sampling</td><td>12.9</td><td>84.2</td><td>17.5</td><td>0.62</td><td>2.6</td></tr><tr><td>Sampling</td><td>12.2</td><td>83.5</td><td>17.8</td><td>0.64</td><td>2.6</td></tr></table>

![](images/184f5b3b6b86d84ec8809888266c16687ae57ac34742017d367913b15f71589b.webp)  
Figure 12: Wan-Move generalizes to continue controlling motion trajectories when they temporarily disappears. Green circles indicate visible segments, while red circles mark invisible segments, e.g., occluded or out-of-frame parts.

## 9 Additional Experiments

### 9.1 Choice of Feature Replication Strategies under Trajectory Overlap

We analyze the impact of feature replication strategies in cases of trajectory overlap. The results, presented in Table 11, demonstrate that randomly selecting a single trajectory's first-frame feature for replication when multiple trajectories coincide yields superior video quality and motion control. This is evidenced by lower FVD and EPE compared to feature averaging. We hypothesize that averaging features from overlapping trajectories leads to information loss, thereby degrading performance.

### 9.2 Choice of Different Training Strategies

This subsection evaluates the performance differences between dense-to-sampling and direct sampling training strategies, as presented in Table 12. Prior work $[14, 15, 2, 58]$ commonly employs a two-stage dense-to-sampling pipeline, where the first stage uses dense motion trajectories to enhance motion control followed by sparse trajectories in the second stage. However, we find that our model, trained with randomly sampling of 1-200 points (as refer to Sec. 3.3 in the main paper), achieves comparable EPE and lower FVD compared to the two-stage approach. These results demonstrate that our method provides generalization capability in point trajectory numbers while simplifying the training process. This generalization ability is also verified in Table 12 of the main paper.

### 9.3 Model Performance Under Trajectory Disappearance

Fig. 12 illustrates our model's capability to generate motion-coherent videos when handling temporarily invisible trajectories. The Wan-Move maintains stable generation quality in these challenging scenarios, which we attribute to both the presence of similar cases in the training data and the model's inherent generalization capacity.

### 9.4 Failure Cases

This subsection analyzes and visualizes three primary failure modes of Wan-Move, as illustrated in Fig. 13. First, control degradation occurs when motion trajectories remain invisible for extended durations, causing the model to lose conditional guidance. Second, performance deteriorates in visually complex scenes with multiple interacting objects in crowded environments. Third, implausible motion trajectories that violate fundamental physical laws result in out-of-distribution predictions. Further, erroneous tracking points identified by CoTracker [73] may compound these failure modes.

![](images/5fce0c41dca39b9dccf2007dfdbf66bd5171681229133d3ef354d8c832ea33b7.webp)  
(a) Losing motion control due to persistent trajectory disappearance

![](images/0e440ff54d2551eb01439155764d1217f9a230ce91d35ba5c9505061b61d0002.webp)  
(b) Visual artifacts under complex and crowded environment

![](images/7f4ae93f9b26a0dc6300fce7a390a8760ff2f2d902a0591950b7af6e39f84641.webp)  
(c) Violating rigorous physical laws  
Figure 13: Three primary failure modes of Wan-Move. (a) Loss of motion control due to persistent trajectory disappearance; (b) Visual artifacts in overly complex, crowded environments; and (c) motion outputs that violate rigorous physical laws.

## 10 Qualitative Visualizations

### 10.1 More Qualitative Comparisons

We present additional qualitative comparisons with state-of-the-art academic $[14]$ and commercial $[4]$ approaches, as shown in Fig. 14.

### 10.2 More Camera Control Results

As demonstrated in Fig. 15, Wan-Move enables camera control. This can be accomplished, following the work [13], by estimating a point cloud using a monocular depth predictor [84], projecting it along a predefined camera trajectory, and applying z-buffering to derive occlusion flags and camera-aligned 2D trajectories.

### 10.3 More Motion Transfer Results

This subsection presents dense motion transfer visualizations generated by Wan-Move using dense point trajectories (1,024 in our implementation). As illustrated in Fig. 16, Wan-Move achieves nearly identical appearance quality and motion alignment compared to the original videos given dense trajectory conditions and the same first frame. Moreover, Wan-Move also enables video editing by copying the motion while using an additional image editing model to modify the content in the first frame, maintaining the original video's motion trajectories, as shown in Fig. 17.

![](images/1e9b774466c6d41bd239db56d50f4f1f605712372ce4f735ee5d79688953fdc1.webp)  
Figure 14: Additional qualitative comparisons with Tora [14] and the commercial model Kling 1.5 Pro [4]. Wan-Move demonstrates superior motion accuracy and visual quality. Major motion control failures or visual artifacts are denoted with red boxes.

### 10.4 More 3D Rotation Results

As illustrated in Fig. 18, Wan-Move additionally supports 3D object rotation. This capability is realized by first estimating depth-based 3D positions, applying a rotational transformation, and then reprojecting the results into 2D trajectories. These trajectories subsequently serve as conditioning inputs for our model to rotate the objects in videos.

![](images/ef02cee3d2c5b78c8618081d10a0f42a256fc397ac5fa014ac6129d684e004e5.webp)  
Figure 15: Wan-Move enables effective and flexible camera control through different point trajectories, such as linear displacement, dolly in, and dolly out.

![](images/2bd22f24c74e5e011afd021698e6911efd04d61a5ea4a3faa0d40680c441e1b4.webp)  
Figure 16: Wan-Move enables accurate video motion copy using dense point trajectories (e.g., 1024 points). The synthesized video preserves high fidelity in both appearance and object-level motion alignment with the original video, even under complex environmental conditions.

## References

[1] Weijia Wu, Zhuang Li, Yuchao Gu, Rui Zhao, Yefei He, David Junhao Zhang, Mike Zheng Shou, Yan Li, Tingting Gao, and Di Zhang. Draganything: Motion control for anything using entity representation. In ECCV, 2024.

[2] Shengming Yin, Chenfei Wu, Jian Liang, Jie Shi, Houqiang Li, Gong Ming, and Nan Duan. Dragnuwa: Fine-grained control in video generation by integrating text, image, and trajectory. arXiv:2308.08089, 2023.

![](images/92571ea11be7304b98991688cd7cb98d8e35aa60764730e01844edd1b653c2d5.webp)  
Edit the first frame: "change the color of the cloth to yellow"

![](images/cdbb03d980a96b76bc072a694427766e2fdf25d59cc2625c08415a30602838ba.webp)

![](images/6295a00148715aeb435ee718863f6be8978cc90448f8fa6a23c9267ae88177fd.webp)  
Edit the first frame: "Transform the image into a Studio Ghibli style"

![](images/beac6619f06b9cecb06a5f150f85a5ea33d9e21dc3db695a33ab669556fffeb2.webp)  
Figure 17: Wan-Move enables video editing through motion copy and additional image editing models. It first applies the image editing model (e.g., ControlNet [18], GPT-4o [91]) to modify the style or content of the first frame, then uses the original video's motion trajectories to animate the edited image frame.

![](images/3027a5157f325b2456591f569784e6756d85bc2d04fad3976f8a7340675411db.webp)  
Figure 18: Wan-Move enables object 3D rotation by estimating depth-based positions, applying a rotation, and projecting the results to 2D.

[3] Ryan Burgert, Yuancheng Xu, Wenqi Xian, Oliver Pilarski, Pascal Clausen, Mingming He, Li Ma, Yitong Deng, Lingxiao Li, Mohsen Mousavi, Michael Ryoo, Paul Debevec, and Ning Yu. Go-with-the-flow: Motion-controllable video diffusion models using real-time warped noise. In CVPR, 2025.

[4] Kuaishou. Kling ai. https://klingai.kuaishou.com, 2024.06.

[5] Runway. Gen-3. https://runwayml.com, 2024.06.

[6] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, et al. Hunyuanvideo: A systematic framework for large video generative models. arXiv:2412.03603, 2024.

[7] Jianzong Wu, Xiangtai Li, Yanhong Zeng, Jiangning Zhang, Qianyu Zhou, Yining Li, Yunhai Tong, and Kai Chen. Motionbooth: Motion-aware customized text-to-video generation. NeurIPS, 2024.

[8] Jiawei Wang, Yuchen Zhang, Jiaxin Zou, Yan Zeng, Guoqiang Wei, Liping Yuan, and Hang Li. Boximator: Generating rich and controllable motions for video synthesis. arXiv:2402.01566, 2024.

[9] Zuozhuo Dai, Zhenghao Zhang, Yao Yao, Bingxue Qiu, Siyu Zhu, Long Qin, and Weizhi Wang. Animateanything: Fine-grained open domain image animation with motion guidance. arXiv:2311.12886, 2023.

[10] Haitao Zhou, Chuang Wang, Rui Nie, Jinlin Liu, Dongdong Yu, Qian Yu, and Changhu Wang. Trackgo: A flexible and efficient method for controllable video generation. In AAAI, 2025.

[11] Mathis Koroglu, Hugo Caselles-Dupré, Guillaume Jeanneret Sanmiguel, and Matthieu Cord. Onlyflow: Optical flow based motion conditioning for video diffusion models. arXiv:2411.10501, 2024.

[12] Xiaoyu Shi, Zhaoyang Huang, Fu-Yun Wang, Weikang Bian, Dasong Li, Yi Zhang, Manyuan Zhang, Ka Chun Cheung, Simon See, Hongwei Qin, et al. Motion-i2v: Consistent and controllable image-to-video generation with explicit motion modeling. In SIGGRAPH, 2024.

[13] Daniel Geng, Charles Herrmann, Junhwa Hur, Forrester Cole, Serena Zhang, Tobias Pfaff, Tatiana Lopez-Guevara, Carl Doersch, Yusuf Aytar, Michael Rubinstein, et al. Motion prompting: Controlling video generation with motion trajectories. arXiv:2412.02700, 2024.

[14] Zhenghao Zhang, Junchao Liao, Menghao Li, Zuozhuo Dai, Bingxue Qiu, Siyu Zhu, Long Qin, and Weizhi Wang. Tora: Trajectory-oriented diffusion transformer for video generation. arXiv:2407.21705, 2024.

[15] Zhouxia Wang, Ziyang Yuan, Xintao Wang, Yaowei Li, Tianshui Chen, Menghan Xia, Ping Luo, and Ying Shan. Motionctrl: A unified and flexible motion controller for video generation. In SIGGRAPH, 2024.

[16] Hanlin Wang, Hao Ouyang, Qiuyu Wang, Wen Wang, Ka Leong Cheng, Qifeng Chen, Yujun Shen, and Limin Wang. Levitor: 3d trajectory oriented image-to-video synthesis. arXiv:2412.15214, 2024.

[17] Yuqing Chen, Junjie Wang, Lin Liu, Ruihang Chu, Xiaopeng Zhang, Qi Tian, and Yujiu Yang. O-disco-edit: Object distortion control for unified realistic video editing. arXiv preprint arXiv:2509.01596, 2025.

[18] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Adding conditional control to text-to-image diffusion models. In ICCV, 2023.

[19] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, et al. Wan: Open and advanced large-scale video generative models. arXiv preprint arXiv:2503.20314, 2025.

[20] Quanhao Li, Zhen Xing, Rui Wang, Hui Zhang, Qi Dai, and Zuxuan Wu. Magicmotion: Controllable video generation with dense-to-sparse trajectory guidance. arXiv:2503.16421, 2025.

[21] Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbeláez, Alex Sorkine-Hornung, and Luc Van Gool. The 2017 davis challenge on video object segmentation. arXiv:1704.00675, 2017.

[22] Jiaxu Miao, Xiaohan Wang, Yu Wu, Wei Li, Xu Zhang, Yunchao Wei, and Yi Yang. Large-scale video panoptic segmentation in the wild: A benchmark. In CVPR, 2022.

[23] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, and Ross Girshick. Segment Anything. In ICCV, 2023.

[24] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 10684–10695, 2022.

[25] Zhekai Chen, Ruihang Chu, Yukang Chen, Shiwei Zhang, Yujie Wei, Yingya Zhang, and Xihui Liu. Tts-var: A test-time scaling framework for visual auto-regressive generation. arXiv preprint arXiv:2507.18537, 2025.

[26] Yanwei Li, Yuechen Zhang, Chengyao Wang, Zhisheng Zhong, Yixin Chen, Ruihang Chu, Shaoteng Liu, and Jiaya Jia. Mini-gemini: Mining the potential of multi-modality vision language models. arXiv preprint arXiv:2403.18814, 2024.

[27] Ruihang Chu, Enze Xie, Shentong Mo, Zhenguo Li, Matthias Nießner, Chi-Wing Fu, and Jiaya Jia. Diffcomplete: Diffusion-based generative 3d shape completion. Advances in neural information processing systems, 36:75951–75966, 2023.

[28] Haonan Qiu, Shiwei Zhang, Yujie Wei, Ruihang Chu, Hangjie Yuan, Xiang Wang, Yingya Zhang, and Ziwei Liu. Freescale: Unleashing the resolution of diffusion models via tuning-free scale fusion. arXiv preprint arXiv:2412.09626, 2024.

[29] Jonathan Ho, Tim Salimans, Alexey Gritsenko, William Chan, Mohammad Norouzi, and David J Fleet. Video diffusion models. arXiv:2204.03458, 2022.

[30] Jonathan Ho, William Chan, Chitwan Saharia, Jay Whang, Ruiqi Gao, Alexey Gritsenko, Diederik P. Kingma, Ben Poole, Mohammad Norouzi, David J. Fleet, and Tim Salimans. Imagen video: High definition video generation with diffusion models. arXiv:2210.02303, 2022.

[31] Ruben Villegas, Mohammad Babaeizadeh, Pieter-Jan Kindermans, Hernan Moraldo, Han Zhang, Mohammad Taghi Saffar, Santiago Castro, Julius Kunze, and Dumitru Erhan. Phenaki: Variable length video generation from open domain textual description. arXiv:2210.02399, 2022.

[32] Haoxin Chen, Yong Zhang, Xiaodong Cun, Menghan Xia, Xintao Wang, Chao Weng, and Ying Shan. Videocrafter2: Overcoming data limitations for high-quality video diffusion models. In CVPR, 2024.

[33] Jiuniu Wang, Hangjie Yuan, Dayou Chen, Yingya Zhang, Xiang Wang, and Shiwei Zhang. Modelscope text-to-video technical report. arXiv:2308.06571, 2023.

[34] Omer Bar-Tal, Hila Chefer, Omer Tov, Charles Herrmann, Roni Paiss, Shiran Zada, Ariel Ephrat, Junhwa Hur, Guanghui Liu, Amit Raj, et al. Lumiere: A space-time diffusion model for video generation. In SIGGRAPH Asia, 2024.

[35] William Peebles and Saining Xie. Scalable diffusion models with transformers. In ICCV, 2023.

[36] Wenyi Hong, Ming Ding, Wendi Zheng, Xinghan Liu, and Jie Tang. Cogvideo: Large-scale pretraining for text-to-video generation via transformers. arXiv:2205.15868, 2022.

[37] Junsong Chen, Jincheng Yu, Chongjian Ge, Lewei Yao, Enze Xie, Yue Wu, Zhongdao Wang, James Kwok, Ping Luo, Huchuan Lu, et al. Pixart- $\alpha$: Fast training of diffusion transformer for photorealistic text-to-image synthesis. In ICLR, 2024.

[38] Yang Jin, Zhicheng Sun, Ningyuan Li, Kun Xu, Kun Xu, Hao Jiang, Nan Zhuang, Quzhe Huang, Yang Song, Yadong Mu, and Zhouchen Lin. Pyramidal flow matching for efficient video generative modeling. In ICLR, 2025.

[39] Yoav HaCohen, Nisan Chiprut, Benny Brazowski, Daniel Shalem, Dudu Moshe, Eitan Richardson, Eran Levin, Guy Shiran, Nir Zabari, Ori Gordon, Poriya Panet, Sapir Weissbuch, Victor Kulikov, Yaki Bitterman, Zeev Melumian, and Ofir Bibi. Ltx-video: Realtime video latent diffusion. arXiv:2501.00103, 2024.

[40] Xin Ma, Yaohui Wang, Gengyun Jia, Xinyuan Chen, Ziwei Liu, Yuan-Fang Li, Cunjian Chen, and Yu Qiao. Latte: Latent diffusion transformer for video generation. TMLR, 2025.

[41] Bin Lin, Yunyang Ge, Xinhua Cheng, Zongjian Li, Bin Zhu, Shaodong Wang, Xianyi He, Yang Ye, Shenghai Yuan, Liuhan Chen, et al. Open-sora plan: Open-source large video generation model. arXiv:2412.00131, 2024.

[42] OpenAI. Video generation models as world simulators, 2024.

[43] Adam Polyak, Amit Zohar, Andrew Brown, Andros Tjandra, Animesh Sinha, Ann Lee, Apoorv Vyas, Bowen Shi, Chih-Yao Ma, Ching-Yao Chuang, et al. Movie gen: A cast of media foundation models. arXiv:2410.13720, 2024.

[44] Fan Bao, Chendong Xiang, Gang Yue, Guande He, Hongzhou Zhu, Kaiwen Zheng, Min Zhao, Shilong Liu, Yaole Wang, and Jun Zhu. Vidu: a highly consistent, dynamic and skilled text-to-video generator with diffusion models. arXiv:2405.04233, 2024.

[45] MiniMax. Hailuo ai. https://hailuoai.com/video, 2024.09.

[46] Zangwei Zheng, Xiangyu Peng, Tianji Yang, Chenhui Shen, Shenggui Li, Hongxin Liu, Yukun Zhou, Tianyi Li, and Yang You. Open-sora: Democratizing efficient video production for all, March 2024.

[47] GenmoTeam. Mochi 1. https://github.com/genmoai/models, 2024.

[48] Guoqing Ma, Haoyang Huang, Kun Yan, Liangyu Chen, Nan Duan, Shengming Yin, Changyi Wan, Ranchen Ming, Xiaoniu Song, Xing Chen, et al. Step-video-t2v technical report: The practice, challenges, and future of video foundation model. arXiv:2502.10248, 2025.

[49] Junsong Chen, Yuyang Zhao, Jincheng Yu, Ruihang Chu, Junyu Chen, Shuai Yang, Xianbang Wang, Yicheng Pan, Daquan Zhou, Huan Ling, et al. Sana-video: Efficient video generation with block linear diffusion transformer. arXiv preprint arXiv:2509.24695, 2025.

[50] Shuai Yang, Wei Huang, Ruihang Chu, Yicheng Xiao, Yuyang Zhao, Xianbang Wang, Muyang Li, Enze Xie, Yingcong Chen, Yao Lu, et al. Longlive: Real-time interactive long video generation. arXiv preprint arXiv:2509.22622, 2025.

[51] Yu Li, Menghan Xia, Gongye Liu, Jianhong Bai, Xintao Wang, Conglang Zhang, Yuxuan Lin, Ruihang Chu, Pengfei Wan, and Yujiu Yang. Adaviewplanner: Adapting video diffusion models for viewpoint planning in 4d scenes. arXiv preprint arXiv:2510.10670, 2025.

[52] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, Da Yin, Xiaotao Gu, Yuxuan Zhang, Weihan Wang, Yean Cheng, Ting Liu, Bin Xu, Yuxiao Dong, and Jie Tang. CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer. In ICLR, 2025.

[53] Koichi Namekata, Sherwin Bahmani, Ziyi Wu, Yash Kant, Igor Gilitschenski, and David B Lindell. Sg-i2v: Self-guided trajectory control in image-to-video generation. arXiv:2411.04989, 2024.

[54] Haonan Qiu, Zhaoxi Chen, Zhouxia Wang, Yingqing He, Menghan Xia, and Ziwei Liu. Freetraj: Tuning-free trajectory control in video diffusion models. arXiv:2406.16863, 2024.

[55] Wan-Duo Kurt Ma, John P Lewis, and W Bastiaan Kleijn. Trailblazer: Trajectory control for diffusion-based video generation. In SIGGRAPH Asia, 2024.

[56] Yash Jain, Anshul Nasery, Vibhav Vineet, and Harkirat Behl. Peekaboo: Interactive video generation via masked-diffusion. In CVPR, 2024.

[57] Xiang Wang, Hangjie Yuan, Shiwei Zhang, Dayou Chen, Jiuniu Wang, Yingya Zhang, Yujun Shen, Deli Zhao, and Jingren Zhou. VideoComposer: Compositional video synthesis with motion controllability. In NeurIPS, 2023.

[58] Yaowei Li, Xintao Wang, Zhaoyang Zhang, Zhouxia Wang, Ziyang Yuan, Liangbin Xie, Ying Shan, and Yuexian Zou. Image conductor: Precision control for interactive video synthesis. In AAAI, 2025.

[59] Xiao Fu, Xian Liu, Xintao Wang, Sida Peng, Menghan Xia, Xiaoyu Shi, Ziyang Yuan, Pengfei Wan, Di Zhang, and Dahua Lin. 3dtrajmaster: Mastering 3d trajectory for multi-entity motion in video generation. In ICLR, 2024.

[60] Qinghe Wang, Yawen Luo, Xiaoyu Shi, Xu Jia, Huchuan Lu, Tianfan Xue, Xintao Wang, Pengfei Wan, Di Zhang, and Kun Gai. Cinemaster: A 3d-aware and controllable framework for cinematic text-to-video generation. arXiv:2502.08639, 2025.

[61] Zekai Gu, Rui Yan, Jiahao Lu, Peng Li, Zhiyang Dou, Chenyang Si, Zhen Dong, Qifeng Liu, Cheng Lin, Ziwei Liu, et al. Diffusion as shader: 3d-aware video diffusion for versatile video generation control. arXiv:2501.03847, 2025.

[62] Yingjie Chen, Yifang Men, Yuan Yao, Miaomiao Cui, and Liefeng Bo. Perception-as-control: Fine-grained controllable image animation with 3d-aware motion representation. arXiv:2501.05020, 2025.

[63] Xiang Wang, Shiwei Zhang, Haonan Qiu, Ruihang Chu, Zekun Li, Yingya Zhang, Changxin Gao, Yuehuan Wang, Chunhua Shen, and Nong Sang. Replace anyone in videos. arXiv preprint arXiv:2409.19911, 2024.

[64] Bin Xia, Jiyang Liu, Yuechen Zhang, Bohao Peng, Ruihang Chu, Yitong Wang, Xinglong Wu, Bei Yu, and Jiaya Jia. Dreamve: Unified instruction-based image and video editing. arXiv preprint arXiv:2508.06080, 2025.

[65] Mariam Hassan, Sebastian Stapf, Ahmad Rahimi, Pedro Rezende, Yasaman Haghighi, David Brüggemann, Isinsu Katircioglu, Lin Zhang, Xiaoran Chen, Suman Saha, et al. Gem: A generalizable ego-vision multimodal world model for fine-grained ego-motion, object dynamics, and scene composition control. In Proceedings of the Computer Vision and Pattern Recognition Conference, pages 22404–22415, 2025.

[66] Aram Davtyan, Sepehr Sameni, Björn Ommer, and Paolo Favaro. Cage: Unsupervised visual composition and animation for controllable video generation. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 16163–16171, 2025.

[67] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193, 2023.

[68] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. Stable video diffusion: Scaling latent video diffusion models to large datasets. arXiv:2311.15127, 2023.

[69] Diederik P Kingma, Max Welling, et al. Auto-encoding variational bayes, 2013.

[70] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In ICML, 2021.

[71] Hyung Won Chung, Noah Constant, Xavier Garcia, Adam Roberts, Yi Tay, Sharan Narang, and Orhan Firat. Unimax: Fairer and more effective language sampling for large-scale multilingual pretraining. arXiv:2304.09151, 2023.

[72] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In ICCV, 2023.

[73] Nikita Karaev, Ignacio Rocco, Benjamin Graham, Natalia Neverova, Andrea Vedaldi, and Christian Rupprecht. Cotracker: It is better to track together. In ECCV, 2024.

[74] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. arXiv:2210.02747, 2022.

[75] JovianZM. Pexels-400k dataset. https://huggingface.co/datasets/jovianzm/Pexels-400k, 2024.

[76] Yiming Ren, Zhiqiang Lin, Yu Li, Gao Meng, Weiyun Wang, Junjie Wang, Zicheng Lin, Jifeng Dai, Yujiu Yang, Wenhai Wang, et al. Anycap project: A unified framework, dataset, and benchmark for controllable omni-modal captioning. arXiv preprint arXiv:2507.12841, 2025.

[77] Dingdong Wang, Jin Xu, Ruihang Chu, Zhifang Guo, Xiong Wang, Jincenzi Wu, Dongchao Yang, Shengpeng Ji, and Junyang Lin. Inserter: Speech instruction following with unsupervised interleaved pre-training. arXiv preprint arXiv:2503.02769, 2025.

[78] Dingdong Wang, Jincenzi Wu, Junan Li, Dongchao Yang, Xueyuan Chen, Tianhua Zhang, and Helen Meng. Mmsu: A massive multi-task spoken language understanding and reasoning benchmark. arXiv preprint arXiv:2506.04779, 2025.

[79] Gemini Team, Rohan Anil, Sebastian Borgeaud, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, Katie Millican, et al. Gemini: a family of highly capable multimodal models. arXiv:2312.11805, 2023.

[80] Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, and Sepp Hochreiter. Gans trained by a two time-scale update rule converge to a local nash equilibrium. In NeurIPS, 2017.

[81] Thomas Unterthiner, Sjoerd Van Steenkiste, Karol Kurach, Raphal Marinier, Marcin Michalski, and Sylvain Gelly. Fvd: A new metric for video generation. In ICLR, 2019.

[82] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli. Image quality assessment: from error visibility to structural similarity. TIP, 2004.

[83] Zachary Teed and Jia Deng. Raft: Recurrent all-pairs field transforms for optical flow. In European conference on computer vision, pages 402–419. Springer, 2020.

[84] Lihe Yang, Bingyi Kang, Zilong Huang, Zhen Zhao, Xiaogang Xu, Jiashi Feng, and Hengshuang Zhao. Depth anything v2. In NeurIPS, 2024.

[85] Tsai-Shien Chen, Aliaksandr Siarohin, Willi Menapace, Ekaterina Deyneka, Hsiang-wei Chao, Byung Eun Jeon, Yuwei Fang, Hsin-Ying Lee, Jian Ren, Ming-Hsuan Yang, and Sergey Tulyakov. Panda-70m: Captioning 70m videos with multiple cross-modality teachers. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024.

[86] Pixabay. Discover and download free videos - pixabay, 2025.

[87] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. arXiv preprint arXiv:2502.13923, 2025.

[88] PyTorch Team. Pytorch fully sharded data parallel (fsdp). https://pytorch.org/docs/stable/fsdp.html, 2021. Accessed: [Insert Date].

[89] Diederik P. Kingma and Jimmy Ba. Adam: A method for stochastic optimization, 2017.

[90] Sam Ade Jacobs, Masahiro Tanaka, Chengming Zhang, Minjia Zhang, Shuaiwen Leon Song, Samyam Rajbhandari, and Yuxiong He. Deepspeed ulysses: System optimizations for enabling training of extreme long sequence transformer models. arXiv preprint arXiv:2309.14509, 2023.

[91] Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024.
