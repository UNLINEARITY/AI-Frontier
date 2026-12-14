---
id: qwen:wan-animate
title: Wan-Animate: Unified Character Animation and Replacement with Holistic Replication
source_url: https://arxiv.org/abs/2509.14055v1
source_sha256: 2b237bad3f0953f8bdef45ab3d53da1a3a8e7da8745368a428e987d72353d0a5
arxiv_id: 2509.14055
arxiv_version: v1
arxiv_eprint_sha256: 5a7681e22cabde9771c1033353d2d8991459afbd81905dd7bb6dd09baf184099
arxiv_main_tex: main.tex
---
# Wan-Animate: Unified Character Animation and Replacement with Holistic Replication

HumanAIGC Team\
Tongyi Lab, Alibaba

**Abstract**

We introduce *Wan-Animate*, a unified framework for character animation and replacement. Given a character image and a reference video, *Wan-Animate* can animate the character by precisely replicating the expressions and movements of the character in the video to generate high-fidelity character videos. Alternatively, it can integrate the animated character into the reference video to replace the original character, replicating the scene’s lighting and color tone to achieve seamless environmental integration. *Wan-Animate* is built upon the Wan model. To adapt it for character animation tasks, we employ a modified input paradigm to differentiate between reference conditions and regions for generation. This design unifies multiple tasks into a common symbolic representation. We use spatially-aligned skeleton signals to replicate body motion and implicit facial features extracted from source images to reenact expressions, enabling the generation of character videos with high controllability and expressiveness. Furthermore, to enhance environmental integration during character replacement, we develop an auxiliary Relighting LoRA. This module preserves the character’s appearance consistency while applying the appropriate environmental lighting and color tone. Experimental results demonstrate that *Wan-Animate* achieves state-of-the-art performance. We are committed to open-sourcing the model weights and its source code. Project Page: <https://humanaigc.github.io/wan-animate/>

# 1 Introduction

Character image animation is a significant research area that has achieved remarkable progress, driven by advancements in visual generative techniques, particularly the application of diffusion models. This technology holds substantial potential value, with wide-ranging applications in filmmaking, advertising, and the creation of digital avatars. Previous works, such as \[12, 58, 32\], have thoroughly explored diffusion-based architectures for character image animation, introducing significant enhancements in consistency and controllability. Furthermore, some studies \[13, 22, 48, 35\] have incorporated environmental information, extending the generative capabilities to more versatile tasks like character replacement and human-object interaction synthesis. More recently, following the introduction of Sora \[3\] by OpenAI, video generation leveraging the Diffusion Transformer \[23\] architecture has undergone explosive development. The emergence of numerous open-source works \[17, 34\] has catalyzed parallel advancements in related sub-tasks. Consequently, DiT-based character image animation \[7, 57, 20\] has also garnered considerable research interest. By capitalizing on the capabilities of pre-trained video foundation models, the realism and temporal coherence of the generated character videos have been substantially improved.

However, a critical gap remains: no existing framework provides a holistic solution for high-fidelity character animation that unifies the control of motion, expression, and environment interaction. Within the open-source domain, existing works on character image animation exhibit significant shortcomings in both performance and completeness. The majority of open-source contributions, such as \[58, 53, 32, 36\], are designed based on UNet-based foundation models (e.g., SD \[27\], SVD \[2\]), and their results lag considerably behind the current state-of-the-art. While some DiT-based open-source projects \[57, 37\] focus on motion control, they fall short in holistically replicating expressive facial dynamics in conjunction with body movements. Furthermore, there is a scarcity of dedicated open-source methods for integrating character animation with environmental contexts (i.e., character replacement). Although some video generation methods \[14\] can approximate this functionality, they typically suffer from issues with consistency and usability. These unresolved challenges collectively hinder the continuous development and innovation of character image animation within the open-source community.

![](images/a86a1ed5a9537a76a29fb0e7fc611b46af4a83b3b809d6b49ad152c4d3baeeda.webp)

Figure 1: Given a character image and a reference video, *Wan-Animate* supports two core functionalities. In the first, which we term "Animation," it reenacts the motion and expression of the character in the reference video to animate the static source image. In the second, termed "Replacement," it substitutes the character in the reference video with the source identity, ensuring seamless integration with the environment.

To address the aforementioned issues, this report introduces a unified framework for Character Animation and Replacement, termed *Wan-Animate*, which achieves holistic replication with high-fidelity results. As illustrate in Figure 1, given a character image and a reference video, *Wan-Animate* can accurately replicate the facial expressions and body movements from the reference to animate the character, generating a realistic character video. Concurrently, *Wan-Animate* supports character replacement, enabling the animated character to be integrated into the reference video to replace the original character. This process also replicates the video’s lighting and color tone, achieving a seamless fusion of the character and the environment.

Methodologically, *Wan-Animate* is built upon the Wan-I2V model as its foundation and is enhanced through post-training with additional control conditions. Compared to Wan-I2V, *Wan-Animate* features a modified input definition tailored for the demands of character animation. We employ a modified input paradigm to differentiate between reference conditions and regions designated for generation, which in turn guides the injection of corresponding latents. This design unifies reference image injection, temporal frame guidance, and the mode selection between full-frame generation and character replacement into a common symbolic representation. Crucially, this approach preserves the original input structure of Wan-I2V, thereby minimizing distributional shift during post-training. To achieve holistic character control, we decouple the control signals into body motion and facial expressions. For body motion, we adopt a skeleton-based representation to balance accuracy and generality. As this signal is spatially aligned, it is injected by being added to the initial noise latents. For expression replication, we directly use the original face images from the reference video as the driving signal to preserve maximum detail. These face images are encoded into latent vectors to disentangle expression information from identity attributes. These latents are then temporally compressed to align with the video latents and are injected into the model via cross-attention. This joint control strategy demonstrates high robustness and precision. When performing character replacement, we develop an auxiliary Relighting LoRA to enhance the consistency between character and environment. After the base model ensures the consistent transfer of the character’s appearance, this module applies appropriate environmental lighting and color tones, resulting in a more seamless integration of the replaced character into the video.

We are committed to releasing the entire *Wan-Animate* framework to the public, encompassing the model weights and the complete pipeline. Experimental results demonstrate that *Wan-Animate* possesses excellent and versatile capabilities. It not only animates characters to generate expressive videos but also generalizes well to a wide range of humanoid characters, demonstrating strong robustness across various scenarios such as portraits, half-body, and full-body shots. Furthermore, it exhibits a competitive advantage in quality even when compared to several closed-source commercial products. We hope that the release of *Wan-Animate* will make a significant contribution to accelerating the development of character image animation. We also aim to empower developers of all levels with access to a high-caliber model, enabling them to build diverse applications, inspire novel product paradigms, and ultimately facilitate the technology’s real-world deployment.

# 2 Related Works

**Character Image Animation.** Earlier works in image animation primarily focused on warping-based feature representations and GAN-based architectures \[30, 54, 31\]. In contrast, recent approaches \[12, 47, 4, 58, 32\] have shifted to designing architectures based on diffusion models \[10\], which has led to significant improvements in performance. For instance, Animate Anyone \[12\] utilizes a ReferenceNet structure to inject the character’s appearance features, achieving excellent results in consistency preservation. For temporal modeling, it employs temporal layers inspired by AnimateDiff \[9\], which are embedded within the Stable Diffusion \[27\] architecture. This design paradigm has been adopted by many subsequent methods \[58, 32\]. However, as a foundation model primarily for image generation, Stable Diffusion lacks inherent temporal knowledge. To address this limitation, some works \[36, 53\] have started building upon video foundation models. Since these models already possess knowledge of inter-frame consistency and continuity from their pre-training, the resulting image animation architectures can be more streamlined. More recently, with the dramatic improvement in video generation capabilities brought by DiT-based models \[17, 34, 50\], their application to image animation \[57, 20\] has led to substantial enhancements in the realism and temporal continuity of generated characters. Correspondingly, our *Wan-Animate* is also built upon the open-source model Wan2.1, fully leveraging its robust pre-trained knowledge to ensure high-quality visual generation from the outset.

Beyond the generation of the character itself, some works also investigate the fusion of the animated character with its surrounding environment or with objects it interacts with. For instance, \[22\] takes an additional background image as input, enabling the generated character video to feature a specified scene. Another approach, proposed by \[13\], utilizes a masking mechanism to differentiate between the background environment and interactive objects, which results in generated characters that are highly compatible with the environment. Conceptually, these methods can be adapted for the task of video character replacement. Furthermore, a related line of research focuses on generating videos of human-object interactions \[48, 35\]. These methods aim to generate not only a moving character but also a co-moving object that is animated in a physically consistent and synchronized manner.

**Facial Animation.** The field of facial animation \[38, 8\] has also benefited significantly from the application of diffusion models, achieving remarkable advancements. Drawing inspiration from pose-guided human animation, some early works \[40, 21, 53, 32\] employed facial landmarks as control signals to generate expressions, with their architectural designs closely following the human animation paradigm. However, compared to body poses, facial landmarks can lose fine-grained details during extraction, which compromises the expressiveness of the resulting animations and makes it difficult to synthesize subtle expressions. Moreover, in cross-identity application scenarios, dense facial landmarks demand high precision in signal retargeting, posing a significant challenge when driving diverse character identities. More recently, some methods \[45, 5, 15, 43, 55, 49, 20\] have begun to move away from manually defined motion signals, instead using the raw source images to extract implicit representations as control inputs. This approach has led to substantial improvements in both expressiveness and generality.

**Video Generation.** Since the release of Sora \[3\] by OpenAI, DiT-based \[23\] approaches have gradually supplanted UNet-based ones, becoming the mainstream technical route in video generation research. The adoption of a pure Transformer architecture allows model parameters to be scaled up significantly. Coupled with the expansion of training data, this has resulted in a qualitative leap in video generation quality. To fuse multi-modal features within a Transformer, videos are tokenized into discrete sequences. Specifically, a 3D VAE \[16\] is first used to compress the video in both spatial and temporal dimensions, drastically reducing feature length. The compressed representation is then discretized through a patchifying process. Most recent DiT-based video generation models \[17, 34, 50\] follow this pipeline. As the technology has matured, a growing number of foundation models for video generation have been open-sourced, with HunyuanVideo and Wan being particularly representative works. These have spurred a surge of follow-up research and applications in video generation. Consequently, the field of character image animation has also benefited from the advancements in video foundation models, with its performance gradually aligning with the capabilities of general video generation.

# 3 Model Design and Architecture

![](images/58c7ad4a3d827573eb25ddbf67b026575021b8d08ea89530b90df5e4a6ba8155.webp)

Figure 2: Overview of *Wan-Animate*, which is built upon Wan-I2V. We modify its input formulation to unify reference image input, temporal frame guidance, and environmental information (for dual-mode compatibility) under a common symbolic representation. For body motion control, we use skeleton signals that are merged via spatial alignment. For facial expression control, we leverage implicit features extracted from face images as the driving signal. Additionally, for character replacement, we train an auxiliary Relighting LoRA to enhance the character’s integration with the new environment.

## 3.1 Task Definition

*Wan-Animate* features two core functionalities: Animation Mode and Replacement Mode. In Animation Mode, the character from a source image is animated according to the motion of the character in a reference video, while the background from the source image is preserved. This process is analogous to an Image-to-Video (I2V) synthesis task. In Replacement Mode, the character from the source image is driven by the same reference motion but is then integrated into the environment of the reference video. This effectively replaces the original subject, a task that corresponds to Video-to-Video (V2V) translation. The common objective of both modes is to accurately replicate the motion and facial expressions from the reference character. The key distinction lies in the source of the final video’s background: in Animation Mode, it is derived from the source image, whereas in Replacement Mode, it is inherited from the reference video. *Wan-Animate* unifies both modes within a single, jointly trained model, with the exception of the Relighting LoRA which is specific to the Replacement Mode. By making minor adjustments to the input format, the model can generate outputs in the desired mode. The overall architecture is shown in Figure 2.

## 3.2 Inputs Formulation

*Wan-Animate* leverages Wan-I2V as its foundational architecture. The input to Wan-I2V consists of three components: noise latent, conditional latent, and binary mask. Since the I2V task is defined as generating a video from a given image as the first frame, the conditional latent is constructed by concatenating the given image with zero-filled frames along the temporal dimension. The binary mask, which shares the same spatial and temporal dimensions as the conditional latent, uses a value of 1 to denote preserved frames and 0 for frames to be generated. For I2V, only the mask for the first frame is set to 1. However, character image animation imposes different requirements on the input paradigm. Firstly, unlike the I2V setup where the image serves as the starting frame, our task requires a character image to act as a consistent appearance reference. The content of the generated video is dictated by driving signals, not initiated from the character image itself. Secondly, to enable animation of arbitrary length, the generation of subsequent segments must be conditioned on the final frame(s) of the preceding segment. This provides temporal guidance and ensures continuity, facilitating the synthesis of long videos. Third, we aim to unify the Animation Mode and Replacement Mode into a single model through a compatible representation, thereby reducing redundant training efforts. Therefore, to accommodate these unique demands, *Wan-Animate* introduces a modified input paradigm based on the original Wan-I2V formulation.

**Reference Formulation.** Given a reference character image, we first encode it into a dedicated reference latent using the Wan-VAE. To fully leverage the inter-frame consistency capabilities pre-trained in the Wan model, the reference latent is concatenated with the conditional latents along the temporal dimension (with the binary mask set to 1). This concatenation serves as the primary mechanism for injecting the character’s appearance. To accommodate the temporal guidance required for long video synthesis, we randomly select the first few latents from the target sequence to serve as temporal latents. For these selected latents, their corresponding ground-truth values are used as the condition latents, and the associated binary mask is set to 1 across the entire frame. This enables the model to generate temporally coherent videos guided by these temporal frames. We employ a probabilistic training strategy where temporal latents are used only with a certain probability. This approach ensures the model learns to balance its generative capabilities across different conditional inputs. Notably, the denoising process generates a complete output sequence, including the portions for the references. The resulting frames that correspond to these references are subsequently discarded.

**Environment Formulation.** In Animation Mode, the conditional frames corresponding to the target frames are zero-filled, and their associated binary mask is set entirely to 0. Consequently, *Wan-Animate* generates the character video while preserving the background from the given reference image, a process analogous to the standard I2V mode. In Replacement Mode, we first segment the character from the reference video. Following the mask formulation strategy from \[13\], we then generate environment images by zeroing out the segmented subject region. This environment image serves as the content for the condition frames. Correspondingly, the binary mask is set to 1 for the environment regions and 0 for the subject region. As a result, *Wan-Animate* only generates content within the mask-zeroed areas, thereby preserving the original background of the reference video.

In summary, the input paradigm of *Wan-Animate*, while adapted for new tasks, fundamentally inherits the core philosophy of Wan-I2V. This design elegantly accommodates the diverse conditional requirements of character animation and supports dual generative modes. This adaptability allows the model to be fine-tuned rapidly and effectively during post-training, leading to strong empirical results.

## 3.3 Control Signals

**Body Control.** Prior research has demonstrated the effectiveness of spatially-aligned signals for guiding human video generation. In terms of current technical approaches, there are two primary types of body control signals: 2D skeleton-based representations and rendered images from 3D SMPL \[19\]. The skeleton-based approach offers better generality, particularly for non-humanoid characters with unconventional shapes, demonstrating greater robustness. However, it faces challenges in representing complex motions due to spatial ambiguity and is susceptible to issues like missing or erroneous keypoints. Conversely, SMPL, as a 3D signal, provides a more accurate representation of inter-limb relationships in complex poses but may lack precision for extremity positions and has poor capture capability for non-human characters. Additionally, rendered SMPL images contain the character’s shape information. This can cause the model to rely on the shape cues embedded within the motion signal, which complicates the learning of identity consistency, especially if the SMPL shape is not accurate. After careful consideration, we adopt the skeleton-based representation for body control, as it better caters to the majority of mainstream use cases. In our implementation, the skeleton for the character in the target frames is extracted using VitPose \[46\] to generate pose frames. In our design of Body Adapter, these pose frames are compressed by Wan-VAE to align spatially and temporally with the target latents. We use a projection layer to patchify the pose latents and add them to the patchified noise latents. Crucially, the reference latent is not injected with pose information. This design choice serves to temporally differentiate the reference latent from the target latents.

![](images/d292958ed9a8aefe1667c6bdc56edb6affd322a3215ac421962c5ada42151cbf.webp)

Figure 3: Face images are encoded into frame-wise implicit latents, which are then temporally aligned with the DiT latents. These features are injected via a cross-attention mechanism that operates within each corresponding temporal segment.

**Face Control.** A straightforward approach would be to use facial landmarks as a spatially-aligned signal for driving facial animation, similar to body control. However, this method suffers from a loss of fine-grained detail during landmark extraction, making it difficult to fully replicate the expressiveness of the character from the reference video. Moreover, as dense signals, facial landmarks demand high precision; otherwise, they can severely compromise identity consistency, especially in cross-identity scenarios involving significant facial shape disparities. In contrast, we avoid manually defined facial signals and instead use the raw facial image directly as the driving input. During training, we leverage the character’s skeletal information to locate and crop the facial region from the driving image. Since our training is self-supervised, it is crucial to disentangle identity information from expression information when extracting facial features. This prevents the model from using identity cues to guide generation, which could lead to identity leakage. We employ two primary strategies to address this challenge: 1) We spatially compress the facial image into a 1D latent, which reduces the storage of low-level, identity-specific information. 2) During training, we apply a suite of data augmentations to the facial image, including scaling, color jittering, and random noise. This introduces deliberate discrepancies between the augmented face and the target face, discouraging the model from overfitting to identity features.

Architecturally, in Face Adapter, we adopt an encoder structure identical to that of \[38\] to extract features from each face image. We also employ Linear Motion Decomposition to orthogonalize these features, which facilitates a better disentanglement of expression information. Input face images are resized to $512\times512$, and each frame is compressed into a latent vector. As shown in Figure 3, we use a stack of 1D causal convolutional layers to temporally downsample the face latents, aligning their sequence length with that of the noise latents. The aligned face latents are then injected into dedicated "Face Blocks" within the Transformer. Feature fusion is achieved via a temporally-aligned cross-attention mechanism, where the attention computation is confined to the corresponding set of tokens at each timestep. To reduce the computational load, we opt to inject face information only into specific layers of the DiT network. Empirically, we perform this injection every 5 layers in the 40-layer Wan-14B model, resulting in a total of 8 injection layers.

![](images/54b21524792bb1c4486386ee518f56ab0c7c1469d7ed0b9c22fffaec4a2ef877.webp)

Figure 4: Examples of data augmentation using IC-Light.

## 3.4 Relighting LoRA

Preserving the character’s appearance is a crucial feature in character image animation. However, when performing character replacement, a challenge arises because the character and the environment originate from different sources. Strictly maintaining appearance consistency can lead to a mismatch between the animated character’s lighting and color tone and those of the new environment, which compromises the realism of the final result. Therefore, for Replacement Mode, we introduce an auxiliary Relighting LoRA \[11\]. This module allows for further adjustments to the character’s lighting and color tone during replacement, enabling it to adapt to the new environment. The Relighting LoRA is applied exclusively to the self-attention and cross-attention layers within the DiT blocks. To train this LoRA, we construct specific data pairs. For a reference image sampled from a video clip, we first segment and crop the character from the original image. We then use IC-Light \[51\] to synthesize the character onto a new, random background. As illustrated in Figure 4, leveraging IC-Light’s capabilities, the character’s lighting and color tone are influenced by the new background, creating a discrepancy with the original video sequence. This newly synthesized image is then used as the reference, allowing the Relighting LoRA to learn the ability to perform lighting and color adjustments. When augmented with the Relighting LoRA, *Wan-Animate* can produce a better environmental fusion for the replaced character while simultaneously preserving its identity.

## 3.5 Training

The training process of *Wan-Animate* is divided into the following stages:

**Body Control Training.** We first focus exclusively on training the model for Animation Mode. In this stage, conditioning is limited to the body control signal, with no facial signal injection. The goal is for the model to quickly learn our modified input paradigm (i.e., the specific configurations for the reference image and temporal images) and to master the alignment with the body control signal.

**Face Control Training.** Next, we introduce facial signal injection. Building upon the model from Stage 1, we integrate the Face Adapter and Face Block modules. To accelerate training, we initialize a portion of their parameters using the pre-trained encoder weights from \[38\]. This stage primarily utilizes portrait data, as facial motion is the dominant dynamic in such videos, allowing for a focused learning of expression-driven animation. We also use facial landmarks to identify head, eye, and mouth regions, applying a higher loss weight to these areas to enhance their fidelity.

**Joint Control Training.** Here, we combine the Face Adapter and Face Block modules from Stage 2 with the main model trained in Stage 1, and perform joint control training on the full dataset. Our experiments show that the standalone face module already possesses strong expression-driving capabilities, enabling the full model to converge rapidly.

**Joint Mode Training.** In this stage, we adapt the training data to include formats for both Animation Mode and Replacement Mode. Given the model’s established animation capabilities and the compatibility of our input formulation with Wan-I2V’s pre-training, this transition is remarkably smooth.

**Relighting LoRA Training.** Finally, we exclusively train the relighting capability for the Replacement Mode by applying the Relighting LoRA. The detailed methodology for this stage is described in Section 3.4.

## 3.6 Inference

**Pose Retargeting.** During inference, the characters in the provided image and reference video often have different identities. Due to disparities in bone proportions and relative size, for Animation Mode, we perform pose retargeting on the skeletons extracted from the reference video. This involves calculating the length ratio of each corresponding limb between the two characters and adjusting the target pose’s bone lengths to match the character in the source image. Additionally, the pose is translated to align with the character’s position in the image. The reference point for this translation is determined by the framing of the shot (e.g., feet for full-body and neck for half-body or portraits). We will open-source a simplified version our retargeting pipeline. Since we use a 2D skeleton, the character’s posture can affect the accuracy of the calculated bone lengths. To mitigate this, we provide an auxiliary solution. Specifically, we use the image editing model \[41, 18\] to edit the characters in both the reference and driving images into a standard T-pose. The scaling factors are then calculated based on the bone lengths from these edited T-pose images. In most scenarios, this approach leads to more accurate retargeting. In Replacement Mode, given that the character may have specific interactions with the environment, we aim to avoid disrupting these relationships. Therefore, we do not recommend using pose retargeting during character replacement. This, however, introduces a limitation for certain use cases, such as replacing characters with significant body shape differences, which may result in some deformation.

**Long Video.** For long video generation, we adopt an iterative generation approach. Specifically, for the first segment, we concatenate only the reference latent and the noise latents. After generating the video result for this segment, we select its last few frames to serve as the temporal guidance for the subsequent segment. The generation of all subsequent segments then involves a concatenation of the reference latent, the temporal latents, and the new noise latents. Based on practical usage, we typically use one or two latents as temporal guidance, corresponding to 1 or 5 frames, respectively. After the denoising process is complete for each segment, we discard the portions corresponding to the reference latent and the temporal guidance latents. The remaining generated content is then concatenated to form the final long video.

# 4 Implementation

## 4.1 Data Construction

We collected a large dataset of human-centric videos, covering activities such as speaking, facial expressions, and body movements. We implemented quality measures \[42, 44, 29\] similar to those required for general video generation. To ensure identity consistency during training, we verified that each video clip features only a single, consistent character. We extracted skeleton information for each character, which serves a dual purpose: first, as the motion signal annotation, and second, as a criterion for filtering videos based on character behavior. For the character replacement task, we use the annotated skeletons to track the character and then extract the corresponding character masks using SAM2 \[26\]. Additionally, we used the QwenVL2.5-72B \[1\] model to generate textual descriptions for each video to support the post-training requirements of Wan. While *Wan-Animate* supports a degree of textual control, the motion signal is the dominant control factor, making text control a non-core feature. In practice, we recommend using a default text prompt.

## 4.2 Parallel Strategy

Our training process involves loading multiple models: DiT, T5 \[25\], VAE, and CLIP \[24\]. For the memory-intensive models, DiT and T5, we employ Fully Sharded Data Parallelism (FSDP) \[56\] to reduce the per-GPU memory footprint. The remaining models are trained using standard Data Parallelism (DP). For the DiT model specifically, we also utilize a Context Parallelism scheme, which combines RingAttention and Ulysses \[6\] to enable parallel training. This approach further reduces memory consumption and accelerates training speed. For the frame-wise facial feature extraction within the Face Adapter, we parallelize the computation within each Ulysses group by treating the facial frames from a single video clip as a batch and processing them concurrently.

## 4.3 Details

*Wan-Animate* supports arbitrary output resolutions. In Animation Mode, the output aspect ratio conforms to that of the input character image. In Replacement Mode, it conforms to the reference video’s aspect ratio. The final inference resolution is determined based on the total number of video tokens after patchify. For example, we first calculate a target token count based on a standard resolution like $1280\times720$. Then, for a given aspect ratio, we select the resolution that yields a token count closest to this target. Each inference segment consists of 78 frames. One frame is statically reserved for the character image. Of the remaining 77 frames, for any segment other than the first, 1 or 5 frames are used as temporal reference frames, sourced from the end of the preceding segment. To maintain high inference efficiency, classifier-free guidance (CFG) is disabled by default. However, in scenarios where finer control over facial expression is desired, CFG can be optionally enabled for the face conditioning input to adjust the reenactment effect.

# 5 Experiments

| Method | SSIM$\uparrow$ | LPIPS$\downarrow$ | FVD$\downarrow$ | Method | SSIM$\uparrow$ | LPIPS$\downarrow$ | FVD$\downarrow$ |
|:---|:--:|:--:|:--:|:---|:--:|:--:|:--:|
| Moore-AA | 0.761 | 0.288 | 170.07 | LivePortrait | 0.811 | 0.231 | 118.67 |
| Champ | 0.749 | 0.297 | 177.64 | AniPortrait | 0.791 | 0.252 | 135.08 |
| MicmicMotion | 0.742 | 0.307 | 184.71 | Emoji | 0.803 | 0.244 | 127.95 |
| Unianimate | 0.787 | 0.271 | 155.03 | X-portrait2 | 0.825 | 0.212 | 98.03 |
| StableAnimator | 0.794 | 0.265 | 147.92 | SkyReel-A1 | 0.821 | 0.231 | 101.45 |
| *Wan-Animate* | **0.813** | **0.227** | **118.65** | *Wan-Animate* | **0.834** | **0.205** | **94.65** |

## 5.1 Quantitative Evaluation

We conducted a quantitative comparison with several mainstream open-source character animation frameworks. To facilitate a more comprehensive evaluation, we established our own benchmark for quantitative assessment. The test dataset contains videos of human subjects in various scenarios, featuring different character scales and actions. For the evaluation, we adopted a self-reconstruction task: the first frame of a video is used as the reference image, and the model then reconstructs the video using motion signals from the subsequent frames. We employed several widely-used quantitative metrics, including SSIM \[39\], LPIPS \[52\], and FVD \[33\]. Additionally, we partitioned a subset containing only portraits from our test data to conduct a separate quantitative comparison against specialized facial animation methods. The comparison results are presented in Table 6. Most of the existing open-source frameworks are built upon earlier UNet-based foundation models, which results in certain shortcomings in generation quality, particularly regarding human realism, local details, and temporal smoothness. While recent open-source works based on DiT have improved the performance baseline, they are often limited in their comprehensiveness (e.g., body-driven models lack effective expression reenactment, expression-driven models do not include the body, and support for diverse character types and scales is lacking). In comparison, *Wan-Animate* performs better than these current open-source works, standing as the most comprehensive and highest-performing open-source model to date.

![](images/320b485ca02a029fd5702d23046eec95dbbf97ecd2bb93f36e73528fdfa8331e.webp)

Figure 5: Human evaluation with current SOTA.

## 5.2 Human Evaluation

Currently, the solutions that most closely resemble *Wan-Animate* in terms of both functionality and performance are primarily closed-source: Runway’s Act-two \[28\] and Bytedance’s DreamActor-M1 \[20\]. Compared to existing open-source alternatives, these two proprietary solutions represent the state-of-the-art in character animation in the industry. We compare *Wan-Animate* with these two methods to demonstrate its superiority. Since conventional quantitative reconstruction metrics may not accurately reflect perceptual differences when the results are of high quality, we employ a cross-ID animation setup and conduct a user study for this comparison. Each data pair in our evaluation set consists of a driving video and a different character image. After generating the results, we invited 20 participants for a subjective evaluation. Specifically, we presented two generated videos side-by-side in an anonymous fashion (one from *Wan-Animate*, one from a competing method) and asked participants to choose their preferred result. Their preference was based on a comprehensive consideration of video generation quality, overall identity consistency, motion accuracy, and expression accuracy. The results of the user study are shown in Figure 5, which clearly indicates that *Wan-Animate* achieved a superior outcome. We believe that the open-sourcing of *Wan-Animate* will raise the performance baseline for open-source models in this domain, contributing to the application and long-term development of this technology.

![](images/ccad5f7b99b60cdead034011259ca6a6e1447d5e376b52be07f60e21aa64aba7.webp)

Figure 6: Qualitative comparison for Animation Mode.

![](images/4a3bf7c586dc28f5e037f7abf32e4691ca319ae5a244e066d856f9cfe7bd4a33.webp)

Figure 7: Qualitative comparison for Replacement Mode.

## 5.3 Qualitative Evaluation

In this section, we present a visual comparison of our results.

**Animation Mode.** We compare *Wan-Animate* with Animate Anyone, VACE, Runway Act-two, and Dreamactor-M1. As can be seen in Figure 6: due to the limitations of its base model, Animate Anyone exhibits significantly lower generation quality. VACE, being a general-purpose controllable video generation model, shows instability in character animation tasks. Runway Act-two struggles significantly with capturing relatively complex motions. DreamActor-M1 tends to have slightly lower quality in local details and overall image fidelity. In comparison, *Wan-Animate* demonstrates a more comprehensive and stable performance overall.

**Replacement Mode.** We compare *Wan-Animate* with Animate Anyone 2 and VACE. As shown in Figure 7: Animate Anyone 2 also suffers from insufficient generation quality, again likely due to its base model. VACE has issues with identity consistency. Furthermore, its general-purpose nature makes it highly dependent on parameter tuning, resulting in a higher barrier to entry. In contrast, *Wan-Animate* is much more user-friendly and performs better in character replacement.

![](images/c54bdbc05e6ae7cc896b466640bbc6f384bf862712ca78639ae0a897415865da.webp)

Figure 8: Ablation study on Face Adapter Training.

![](images/dad3f6dbaed75639863cc4fc30a953c8793a7d59317bfd2490be35f085de1add.webp)

Figure 9: Ablation study of Relighting LoRA.

## 5.4 Ablation Study

**Ablation Study on Face Adapter Training.** Our training scheme employs a progressive pipeline: we first train for body control, then for facial expressions, and finally train them jointly. This process involves specific data usage and training techniques at each stage. This scheme is highly beneficial for the convergence of the face adapter. To validate its effectiveness, we conduct an ablation study. The baseline for comparison involves training the entire control module jointly on all data from the start. The results are shown in Figure 8. We observe that in the baseline experiment, the expression driving is inaccurate, and the model struggles to converge properly. We believe this is because body motion is more complex; learning to align the body first facilitates the subsequent learning of expressions. Furthermore, since the face generally occupies a small portion of the frame in typical data, training the expression module on portrait data, where the face is prominent, significantly accelerates its convergence.

**Effect of Relighting LoRA.** In Replacement Mode, we train the Relighting LoRA on specifically constructed data to achieve better integration of the character with the environment in terms of lighting and color tone. We conducted an ablation study to verify its effect. Figure 9 shows a comparison of the results with and without the Relighting LoRA. As can be seen, without the LoRA, the character’s lighting and color tone in the generated video maintain a strong consistency with the reference image. However, this can appear incongruous when integrated into the new environment. Therefore, the Relighting LoRA adds a degree of flexible adaptability on top of the strong consistency requirement of the character animation task. With the Relighting LoRA, the fusion of the character and the environment becomes more realistic and harmonious. Critically, this is achieved without breaking the character’s perceptual identity.

![](images/311d1bade81ac831182d56213e41ba00dd7f6e5b5799bc7193885a5ea200f7e6.webp)

Figure 10: Qualitative Results for various applications.

## 5.5 More Qualitative Results

In Figure 10, we showcase a variety of results generated by *Wan-Animate*, demonstrating its wide range of potential applications. **Performance Reenactment**: *Wan-Animate* allows a specified person to precisely replicate the performance of a character in a source video, enabling the recreation of classic performance scenes. **Cross-Style Transfer**: The model can robustly transfer a real person’s performance to various types of characters, which is highly beneficial for filmmaking and animation. **Complex Motion Synthesis**: *Wan-Animate* can replicate dance routines and other special actions, facilitating content creation for short-form entertainment videos. **Dynamic Camera Movement**: The model can generate character actions that include camera movements, showing its value in advertisement production. **Character Replacement**: Furthermore, *Wan-Animate*’s robust character replacement capability facilitates applications such as re-imagining scenes from films and TV series or editing characters in commercial photography and advertising.

# 6 Conclusion

This paper introduces *Wan-Animate*, a state-of-the-art method for character animation and replacement. *Wan-Animate* supports two core functionalities: Character Animation: Given a reference video and a character image, it drives the character image with the motion from the video to generate a new animation. Character Replacement: Given a reference video and a character image, it replaces the character in the video with the new one. We design a modified input paradigm that unifies these diverse input forms, making the training process more efficient. *Wan-Animate* achieves precise reenactment of both facial expressions and body motions. For signal injection, we disentangle motion and expression. Motion signals are integrated with the input noise latents via spatially-aligned fusion, while expression signals are injected via attention using implicit features extracted from the facial image. Furthermore, for character replacement, we have designed an auxiliary LoRA module that enables the model to better achieve lighting and color tone consistency between the character and the new environment. The performance of *Wan-Animate* surpasses that of current open-source and closed-source algorithms. We will open-source *Wan-Animate* to contribute to the further iteration and application of this technology.

# 7 Contributors

All contributors are listed in alphabetical order by their last names.

- Gang Cheng, Xin Gao, Li Hu, Siqi Hu, Mingyang Huang, Chaonan Ji, Ju Li, Dechao Meng, Jinwei Qi, Penchong Qiao, Zhen Shen, Yafei Song, Ke Sun, Linrui Tian, Feng Wang, Guangyuan Wang, Qi Wang, Zhongjian Wang, Jiayu Xiao, Sheng Xu, Bang Zhang, Peng Zhang, Xindi Zhang, Zhe Zhang, Jingren Zhou, Lian Zhuo

## References

[1] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, Humen Zhong, Yuanzhi Zhu, Mingkun Yang, Zhaohai Li, Jianqiang Wan, Pengfei Wang, Wei Ding, Zheren Fu, Yiheng Xu, Jiabo Ye, Xi Zhang, Tianbao Xie, Zesen Cheng, Hang Zhang, Zhibo Yang, Haiyang Xu, and Junyang Lin. Qwen2.5-vl technical report. *arXiv preprint arXiv:2502.13923*, 2025.

[2] Andreas Blattmann, Tim Dockhorn, Sumith Kulal, Daniel Mendelevitch, Maciej Kilian, Dominik Lorenz, Yam Levi, Zion English, Vikram Voleti, Adam Letts, et al. Stable video diffusion: Scaling latent video diffusion models to large datasets. *arXiv preprint arXiv:2311.15127*, 2023.

[3] Tim Brooks, Bill Peebles, Connor Holmes, Will DePue, Yufei Guo, Li Jing, David Schnurr, Joe Taylor, Troy Luhman, Eric Luhman, et al. Video generation models as world simulators. *OpenAI Blog*, 1 (8): 1, 2024.

[4] Di Chang, Yichun Shi, Quankai Gao, Hongyi Xu, Jessica Fu, Guoxian Song, Qing Yan, Yizhe Zhu, Xiao Yang, and Mohammad Soleymani. Magicpose: Realistic human poses and facial expressions retargeting with identity-aware diffusion. In *Forty-first International Conference on Machine Learning*, 2023.

[5] Nikita Drobyshev, Antoni Bigata Casademunt, Konstantinos Vougioukas, Zoe Landgraf, Stavros Petridis, and Maja Pantic. Emoportraits: Emotion-enhanced multimodal one-shot head avatars. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 8498–8507, 2024.

[6] Jiarui Fang and Shangchun Zhao. Usp: A unified sequence parallelism approach for long context generative ai, 2024. URL <https://arxiv.org/abs/2405.07719>.

[7] Qijun Gan, Yi Ren, Chen Zhang, Zhenhui Ye, Pan Xie, Xiang Yin, Zehuan Yuan, Bingyue Peng, and Jianke Zhu. Humandit: Pose-guided diffusion transformer for long-form human motion video generation. *arXiv preprint arXiv:2502.04847*, 2025.

[8] Jianzhu Guo, Dingyun Zhang, Xiaoqiang Liu, Zhizhou Zhong, Yuan Zhang, Pengfei Wan, and Di Zhang. Liveportrait: Efficient portrait animation with stitching and retargeting control. *arXiv preprint arXiv:2407.03168*, 2024.

[9] Yuwei Guo, Ceyuan Yang, Anyi Rao, Yaohui Wang, Yu Qiao, Dahua Lin, and Bo Dai. Animatediff: Animate your personalized text-to-image diffusion models without specific tuning. *arXiv preprint arXiv:2307.04725*, 2023.

[10] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. *Advances in neural information processing systems*, 33: 6840–6851, 2020.

[11] Edward J Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, Weizhu Chen, et al. Lora: Low-rank adaptation of large language models. *ICLR*, 1 (2): 3, 2022.

[12] Li Hu. Animate anyone: Consistent and controllable image-to-video synthesis for character animation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 8153–8163, 2024.

[13] Li Hu, Guangyuan Wang, Zhen Shen, Xin Gao, Dechao Meng, Lian Zhuo, Peng Zhang, Bang Zhang, and Liefeng Bo. Animate anyone 2: High-fidelity character image animation with environment affordance. *arXiv preprint arXiv:2502.06145*, 2025.

[14] Zeyinzi Jiang, Zhen Han, Chaojie Mao, Jingfeng Zhang, Yulin Pan, and Yu Liu. Vace: All-in-one video creation and editing. *arXiv preprint arXiv:2503.07598*, 2025.

[15] Taekyung Ki, Dongchan Min, and Gyeongsu Chae. Float: Generative motion latent flow matching for audio-driven talking portrait. *arXiv preprint arXiv:2412.01064*, 2024.

[16] Diederik P. Kingma and Max Welling. Auto-encoding variational bayes. In Yoshua Bengio and Yann LeCun (eds.), *2nd International Conference on Learning Representations, ICLR 2014, Banff, AB, Canada, April 14-16, 2014, Conference Track Proceedings*, 2014. URL <http://arxiv.org/abs/1312.6114>.

[17] Weijie Kong, Qi Tian, Zijian Zhang, Rox Min, Zuozhuo Dai, Jin Zhou, Jiangfeng Xiong, Xin Li, Bo Wu, Jianwei Zhang, Kathrina Wu, Qin Lin, Junkun Yuan, Yanxin Long, Aladdin Wang, Andong Wang, Changlin Li, Duojun Huang, Fang Yang, Hao Tan, Hongmei Wang, Jacob Song, Jiawang Bai, Jianbing Wu, Jinbao Xue, Joey Wang, Kai Wang, Mengyang Liu, Pengyu Li, Shuai Li, Weiyan Wang, Wenqing Yu, Xinchi Deng, Yang Li, Yi Chen, Yutao Cui, Yuanbo Peng, Zhentao Yu, Zhiyu He, Zhiyong Xu, Zixiang Zhou, Zunnan Xu, Yangyu Tao, Qinglin Lu, Songtao Liu, Daquan Zhou, Hongfa Wang, Yong Yang, Di Wang, Yuhong Liu, Jie Jiang, and Caesar Zhong. Hunyuanvideo: A systematic framework for large video generative models, 2025. URL <https://arxiv.org/abs/2412.03603>.

[18] Black Forest Labs, Stephen Batifol, Andreas Blattmann, Frederic Boesel, Saksham Consul, Cyril Diagne, Tim Dockhorn, Jack English, Zion English, Patrick Esser, et al. Flux. 1 kontext: Flow matching for in-context image generation and editing in latent space. *arXiv preprint arXiv:2506.15742*, 2025.

[19] Matthew Loper, Naureen Mahmood, Javier Romero, Gerard Pons-Moll, and Michael J Black. Smpl: A skinned multi-person linear model. In *Seminal Graphics Papers: Pushing the Boundaries, Volume 2*, pp. 851–866. 2023.

[20] Yuxuan Luo, Zhengkun Rong, Lizhen Wang, Longhao Zhang, Tianshu Hu, and Yongming Zhu. Dreamactor-m1: Holistic, expressive and robust human image animation with hybrid guidance. *arXiv preprint arXiv:2504.01724*, 2025.

[21] Yue Ma, Hongyu Liu, Hongfa Wang, Heng Pan, Yingqing He, Junkun Yuan, Ailing Zeng, Chengfei Cai, Heung-Yeung Shum, Wei Liu, et al. Follow-your-emoji: Fine-controllable and expressive freestyle portrait animation. In *SIGGRAPH Asia 2024 Conference Papers*, pp. 1–12, 2024.

[22] Yifang Men, Yuan Yao, Miaomiao Cui, and Liefeng Bo. Mimo: Controllable character video synthesis with spatial decomposed modeling. *arXiv preprint arXiv:2409.16160*, 2024.

[23] William Peebles and Saining Xie. Scalable diffusion models with transformers. In *Proceedings of the IEEE/CVF international conference on computer vision*, pp. 4195–4205, 2023.

[24] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pp. 8748–8763. PMLR, 2021.

[25] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of machine learning research*, 21 (140): 1–67, 2020.

[26] Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, Tengyu Ma, Haitham Khedr, Roman Rädle, Chloe Rolland, Laura Gustafson, et al. Sam 2: Segment anything in images and videos. *arXiv preprint arXiv:2408.00714*, 2024.

[27] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pp. 10684–10695, 2022.

[28] Runway. Creating with act-two, 2025. URL <https://help.runwayml.com/hc/en-us/articles/42311337895827-Creating-with-Act-Two>.

[29] Christoph Schuhmann. improved-aesthetic-predictor. <https://github.com/christophschuhmann/improved-aesthetic-predictor>, 2022.

[30] Aliaksandr Siarohin, Stéphane Lathuilière, Sergey Tulyakov, Elisa Ricci, and Nicu Sebe. First order motion model for image animation. *Advances in neural information processing systems*, 32, 2019.

[31] Aliaksandr Siarohin, Oliver J Woodford, Jian Ren, Menglei Chai, and Sergey Tulyakov. Motion representations for articulated animation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 13653–13662, 2021.

[32] Shuyuan Tu, Zhen Xing, Xintong Han, Zhi-Qi Cheng, Qi Dai, Chong Luo, and Zuxuan Wu. Stableanimator: High-quality identity-preserving human image animation. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pp. 21096–21106, 2025.

[33] Thomas Unterthiner, Sjoerd Van Steenkiste, Karol Kurach, Raphael Marinier, Marcin Michalski, and Sylvain Gelly. Towards accurate generative models of video: A new metric & challenges. *arXiv preprint arXiv:1812.01717*, 2018.

[34] Team Wan, Ang Wang, Baole Ai, Bin Wen, Chaojie Mao, Chen-Wei Xie, Di Chen, Feiwu Yu, Haiming Zhao, Jianxiao Yang, Jianyuan Zeng, Jiayu Wang, Jingfeng Zhang, Jingren Zhou, Jinkai Wang, Jixuan Chen, Kai Zhu, Kang Zhao, Keyu Yan, Lianghua Huang, Mengyang Feng, Ningyi Zhang, Pandeng Li, Pingyu Wu, Ruihang Chu, Ruili Feng, Shiwei Zhang, Siyang Sun, Tao Fang, Tianxing Wang, Tianyi Gui, Tingyu Weng, Tong Shen, Wei Lin, Wei Wang, Wei Wang, Wenmeng Zhou, Wente Wang, Wenting Shen, Wenyuan Yu, Xianzhong Shi, Xiaoming Huang, Xin Xu, Yan Kou, Yangyu Lv, Yifei Li, Yijing Liu, Yiming Wang, Yingya Zhang, Yitong Huang, Yong Li, You Wu, Yu Liu, Yulin Pan, Yun Zheng, Yuntao Hong, Yupeng Shi, Yutong Feng, Zeyinzi Jiang, Zhen Han, Zhi-Fan Wu, and Ziyu Liu. Wan: Open and advanced large-scale video generative models. *arXiv preprint arXiv:2503.20314*, 2025.

[35] Lizhen Wang, Zhurong Xia, Tianshu Hu, Pengrui Wang, Pengfei Wang, Zerong Zheng, and Ming Zhou. Dreamactor-h1: High-fidelity human-product demonstration video generation via motion-designed diffusion transformers. *arXiv preprint arXiv:2506.10568*, 2025.

[36] Xiang Wang, Shiwei Zhang, Changxin Gao, Jiayu Wang, Xiaoqiang Zhou, Yingya Zhang, Luxin Yan, and Nong Sang. Unianimate: Taming unified video diffusion models for consistent human image animation. *arXiv preprint arXiv:2406.01188*, 2024.

[37] Xiang Wang, Shiwei Zhang, Longxiang Tang, Yingya Zhang, Changxin Gao, Yuehuan Wang, and Nong Sang. Unianimate-dit: Human image animation with large-scale video diffusion transformer. *arXiv preprint arXiv:2504.11289*, 2025.

[38] Yaohui Wang, Di Yang, Francois Bremond, and Antitza Dantcheva. Latent image animator: Learning to animate images via latent space navigation. *arXiv preprint arXiv:2203.09043*, 2022.

[39] Zhou Wang, Alan C Bovik, Hamid R Sheikh, and Eero P Simoncelli. Image quality assessment: from error visibility to structural similarity. *IEEE transactions on image processing*, 13 (4): 600–612, 2004.

[40] Huawei Wei, Zejun Yang, and Zhisheng Wang. Aniportrait: Audio-driven synthesis of photorealistic portrait animation. *arXiv preprint arXiv:2403.17694*, 2024.

[41] Chenfei Wu, Jiahao Li, Jingren Zhou, Junyang Lin, Kaiyuan Gao, Kun Yan, Sheng-ming Yin, Shuai Bai, Xiao Xu, Yilei Chen, et al. Qwen-image technical report. *arXiv preprint arXiv:2508.02324*, 2025.

[42] Haoning Wu, Erli Zhang, Liang Liao, Chaofeng Chen, Jingwen Hou Hou, Annan Wang, Wenxiu Sun Sun, Qiong Yan, and Weisi Lin. Exploring video quality assessment on user generated contents from aesthetic and technical perspectives. In *International Conference on Computer Vision (ICCV)*, 2023.

[43] You Xie, Hongyi Xu, Guoxian Song, Chao Wang, Yichun Shi, and Linjie Luo. X-portrait: Expressive portrait animation with hierarchical motion attention. In *ACM SIGGRAPH 2024 Conference Papers*, pp. 1–11, 2024.

[44] Haofei Xu, Jing Zhang, Jianfei Cai, Hamid Rezatofighi, Fisher Yu, Dacheng Tao, and Andreas Geiger. Unifying flow, stereo and depth estimation. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 2023.

[45] Sicheng Xu, Guojun Chen, Yu-Xiao Guo, Jiaolong Yang, Chong Li, Zhenyu Zang, Yizhong Zhang, Xin Tong, and Baining Guo. Vasa-1: Lifelike audio-driven talking faces generated in real time. *Advances in Neural Information Processing Systems*, 37: 660–684, 2024.

[46] Yufei Xu, Jing Zhang, Qiming Zhang, and Dacheng Tao. Vitpose: Simple vision transformer baselines for human pose estimation, 2022. URL <https://arxiv.org/abs/2204.12484>.

[47] Zhongcong Xu, Jianfeng Zhang, Jun Hao Liew, Hanshu Yan, Jia-Wei Liu, Chenxu Zhang, Jiashi Feng, and Mike Zheng Shou. Magicanimate: Temporally consistent human image animation using diffusion model. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 1481–1490, 2024.

[48] Ziyi Xu, Ziyao Huang, Juan Cao, Yong Zhang, Xiaodong Cun, Qing Shuai, Yuchen Wang, Linchao Bao, Jintao Li, and Fan Tang. Anchorcrafter: Animate cyberanchors saling your products via human-object interacting video generation. *arXiv preprint arXiv:2411.17383*, 2024.

[49] Zunnan Xu, Zhentao Yu, Zixiang Zhou, Jun Zhou, Xiaoyu Jin, Fa-Ting Hong, Xiaozhong Ji, Junwei Zhu, Chengfei Cai, Shiyu Tang, et al. Hunyuanportrait: Implicit condition control for enhanced portrait animation. In *Proceedings of the Computer Vision and Pattern Recognition Conference*, pp. 15909–15919, 2025.

[50] Zhuoyi Yang, Jiayan Teng, Wendi Zheng, Ming Ding, Shiyu Huang, Jiazheng Xu, Yuanming Yang, Wenyi Hong, Xiaohan Zhang, Guanyu Feng, et al. Cogvideox: Text-to-video diffusion models with an expert transformer. *arXiv preprint arXiv:2408.06072*, 2024.

[51] Lvmin Zhang, Anyi Rao, and Maneesh Agrawala. Scaling in-the-wild training for diffusion-based illumination harmonization and editing by imposing consistent light transport. In *The Thirteenth International Conference on Learning Representations*, 2025.

[52] Richard Zhang, Phillip Isola, Alexei A Efros, Eli Shechtman, and Oliver Wang. The unreasonable effectiveness of deep features as a perceptual metric. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pp. 586–595, 2018.

[53] Yuang Zhang, Jiaxi Gu, Li-Wen Wang, Han Wang, Junqi Cheng, Yuefeng Zhu, and Fangyuan Zou. Mimicmotion: High-quality human motion video generation with confidence-aware pose guidance. *arXiv preprint arXiv:2406.19680*, 2024.

[54] Jian Zhao and Hui Zhang. Thin-plate spline motion model for image animation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pp. 3657–3666, 2022.

[55] Xiaochen Zhao, Hongyi Xu, Guoxian Song, You Xie, Chenxu Zhang, Xiu Li, Linjie Luo, Jinli Suo, and Yebin Liu. X-nemo: Expressive neural motion reenactment via disentangled latent attention. *arXiv preprint arXiv:2507.23143*, 2025.

[56] Yanli Zhao, Andrew Gu, Rohan Varma, Liang Luo, Chien-Chin Huang, Min Xu, Less Wright, Hamid Shojanazeri, Myle Ott, Sam Shleifer, Alban Desmaison, Can Balioglu, Pritam Damania, Bernard Nguyen, Geeta Chauhan, Yuchen Hao, Ajit Mathews, and Shen Li. Pytorch fsdp: Experiences on scaling fully sharded data parallel, 2023. URL <https://arxiv.org/abs/2304.11277>.

[57] Jingkai Zhou, Yifan Wu, Shikai Li, Min Wei, Chao Fan, Weihua Chen, Wei Jiang, and Fan Wang. Realisdance-dit: Simple yet strong baseline towards controllable character animation in the wild. *arXiv preprint arXiv:2504.14977*, 2025.

[58] Shenhao Zhu, Junming Leo Chen, Zuozhuo Dai, Zilong Dong, Yinghui Xu, Xun Cao, Yao Yao, Hao Zhu, and Siyu Zhu. Champ: Controllable and consistent human image animation with 3d parametric guidance. In *European Conference on Computer Vision*, pp. 145–162. Springer, 2025.
