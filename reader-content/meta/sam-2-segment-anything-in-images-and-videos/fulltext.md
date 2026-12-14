---
id: meta:sam-2-segment-anything-in-images-and-videos
title: SAM 2: Segment Anything in Images and Videos
source_url: https://arxiv.org/abs/2408.00714v2
source_sha256: 664f5c4254db441569ecfe36a2a2fa91a1ecec5f4d31b3bcc5d451193efc2c0d
arxiv_id: 2408.00714
arxiv_version: v2
arxiv_eprint_sha256: 9e39ee74267acd4869d214a7abca6abbdddd6ec4c36923c40c607d279d7f15ec
arxiv_main_tex: sam2.1_arxiv.tex
---
# SAM 2: Segment Anything in Images and Videos

Nikhila Ravi, Valentin Gabeur, Yuan-Ting Hu, Ronghang Hu, Chaitanya Ryali, Tengyu Ma, \
Haitham Khedr, Roman Rädle, Chloe Rolland, Laura Gustafson, Eric Mintun, Junting Pan, Kalyan Vasudev Alwala, Nicolas Carion, Chao-Yuan Wu, Ross Girshick, Piotr Dollár, Christoph Feichtenhofer

# 1 Introduction

![](images/753cfae50eb973016243f7ae79f7cc5a7a1c0b1776b5d96313cdac581f9e07bd.webp)

Figure 1: We introduce the Segment Anything Model 2 (SAM 2), towards solving the promptable visual segmentation task (a) with our foundation model (b), trained on our large-scale SA-V dataset collected through our data engine (c). SAM 2 is capable of interactively segmenting regions through prompts (clicks, boxes, or masks) on one or multiple video frames by utilizing a streaming memory that stores previous prompts and predictions.

Segment Anything (SA) introduced a foundation model for promptable *segmentation* in *images* \[58\]. However an image is only a static snapshot of the real world in which visual segments can exhibit complex motion, and with the rapid growth of multimedia content, a significant portion is now recorded with a temporal dimension, particularly in *video* data. Many important applications in AR/VR, robotics, autonomous vehicles, and video editing require temporal localization beyond image-level segmentation. We believe a universal visual segmentation system should be applicable to both images *and* videos.

Segmentation in video aims to determine the spatio-temporal extent of entities, which presents unique challenges beyond those in images. Entities can undergo significant changes in appearance due to motion, deformation, occlusion, lighting changes, and other factors. Videos often have lower quality than images due to camera motion, blur, and lower resolution. Further, efficient processing of a large number of frames is a key challenge. While SA successfully addresses segmentation in images, existing video segmentation models and datasets fall short in providing a comparable capability to “segment *anything* in videos”.

We introduce the Segment Anything Model 2 (SAM 2), a *unified* model for video and image segmentation (we consider an image as a single-frame video). Our work includes a task, model, and dataset (see Fig. 1). We focus on the Promptable Visual Segmentation (PVS) *task* that generalizes image segmentation to the video domain. The task takes as input points, boxes, or masks on any frame of the video to define a segment of interest for which the spatio-temporal mask (i.e., a ‘*masklet*’) is to be predicted. Once a masklet is predicted, it can be iteratively refined by providing prompts in additional frames.

Our *model* (§4) produces segmentation masks of the object of interest, in single images *and* across video frames. SAM 2 is equipped with a memory that stores information about the object and previous interactions, which allows it to generate masklet predictions throughout the video, and also effectively correct these based on the stored memory context of the object from previously observed frames. Our streaming architecture is a natural generalization of SAM to the video domain, processing video frames one at a time, equipped with a memory attention module to attend to the previous memories of the target object. When applied to images, the memory is empty and the model behaves like SAM.

We employ a *data engine* (§5) to generate training data by using our model in the loop with annotators to interactively annotate new and challenging data. Different from most existing video segmentation datasets, our data engine is not restricted to objects of specific categories, but instead targeted to provide training data for segmenting *any* object with a valid boundary, including parts and subparts. Compared to existing model-assisted approaches, our data engine with SAM 2 in the loop is 8.4$\times$ faster at comparable quality. Our final Segment Anything Video (SA-V) dataset (§5.2) consists of 35.5M masks across 50.9K videos, 53$\times$ more masks than any existing video segmentation dataset. SA-V is challenging with small objects and parts that get occluded and re-appear throughout the video. Our SA-V dataset is geographically diverse, and a fairness evaluation of SAM 2 indicates minimal performance discrepancy in video segmentation based on perceived gender, and little variance among the three perceived age groups we evaluated.

Our experiments (§6) show that SAM 2 delivers a step-change in the *video* segmentation experience. SAM 2 can produce *better* segmentation accuracy while using 3$\times$ *fewer* interactions than prior approaches. Further, SAM 2 outperforms prior work in established *video* object segmentation benchmarks, under multiple evaluation settings, *and* delivers better performance compared to SAM on *image* segmentation benchmarks, while being 6$\times$ faster. SAM 2 is shown to be effective across a variety of video and image distributions as observed through numerous zero-shot benchmarks including 17 for video segmentation and 37 for single-image segmentation.

We are releasing our work under permissive open licences, including the SA-V dataset (CC by 4.0), the SAM 2 model checkpoints[^1], training code (Apache 2.0), and code for our interactive online demo (Apache 2.0).

# 2 Related work

**Image segmentation.** Segment Anything \[58\] introduces a promptable image segmentation task where the goal is to output a valid segmentation mask given an input prompt such as a bounding box or a point that refers to the object of interest. SAM trained on the SA-1B dataset allows for zero-shot segmentation which enabled its adoption to a wide range of applications. Recent work has extended SAM, e.g., by introducing a High-Quality output token to train on fine-grained masks \[56\], or improve SAM’s efficiency \[103, 116, 119\]. More broadly, SAM is used in a wide range of applications, including medical imaging \[66, 34, 68, 100\], remote sensing \[16, 82\], motion segmentation \[102\], and camouflaged object detection \[89\].

**Interactive Video Object Segmentation (iVOS).** Interactive video object segmentation has emerged as a crucial task to efficiently obtain object segmentations in videos (masklets) with user guidance, often in the form of scribbles, clicks, or bounding boxes. A few early approaches \[97, 4, 36\] deploy graph-based optimization to guide the segmentation annotation process. More recent approaches \[48, 20, 33\] often adopt a modular design, converting user inputs into a mask representation on a single frame and then propagating it to other frames.

Click-based input is easier to collect \[49\] for interactive video segmentation. Recent works have used a combination of SAM on images with video trackers based on masks \[22, 106, 23\] or points \[81\]. However, these approaches have limitations: the tracker may not work for all objects, SAM may not perform well on video frames, and there is no mechanism to interactively refine a model’s mistakes, other than re-annotating using SAM in each frame and restarting the tracking from there.

Our work shares a similar goal to these works to segment objects across videos interactively, and we build a strong unified model that directly takes prompts for interactive video segmentation, along with a large and diverse dataset in pursuit of solving this goal.

**Video Object Segmentation (VOS).** The VOS task begins with an object mask as input in the first frame, which must be accurately tracked throughout the video \[77\]. The task is referred to as “semi-supervised VOS” since the input mask can be seen as supervision signal of the object which is available only in the first frame. This task has drawn significant attention due to its relevance in applications, including video editing or robotics.

Early deep learning based approaches have often used online fine-tuning on the first video frame \[11, 76, 114, 67, 53, 7, 84\] or on all frames \[93\] to adapt the model to the target object. Faster inference has been achieved with offline-trained models, conditioned either only on the first frame \[54, 17\], or also integrating the previous frame \[73, 107, 110\]. This multi-conditioning has been extended to all frames with RNNs \[104\] and transformers \[74, 19, 61, 111, 112, 18, 109, 98, 21, 41, 117, 101\]. Semi-supervised VOS can be seen as a special case of our Promptable Visual Segmentation (PVS) task, with only a mask prompt in the first video frame. Notably, annotating the required high-quality object mask in the first frame in VOS is practically challenging and time-consuming for inference.

**Video segmentation datasets.** Many datasets have been proposed to support the VOS task. Early VOS datasets \[78, 60, 72, 36\], such as DAVIS \[77, 13\], include high-quality annotations but their size limits deep-learning based approaches. YouTube-VOS \[105\] is the first large-scale dataset for VOS. As algorithms became better and benchmark performance started to saturate, researchers have looked at increasing the difficulty of the VOS task by specifically focusing on occlusions \[80, 35\], long videos \[51, 52\], extreme transformations \[90\], object diversity \[99, 96\] or scene diversity \[3\].

We find that current video segmentation datasets lack sufficient coverage to achieve the capability of “segmenting *anything* in videos”. Their annotations typically cover entire objects (not parts) and datasets are often centered around specific object classes, such as people, vehicles, and animals. In comparison to these datasets, our released SA-V dataset not only focuses on whole objects but also extensively covers object parts and contains over an order of magnitude more masks.

# 3 Task: promptable visual segmentation

Our PVS task allows providing prompts to the model on *any* frame of a video. Prompts can be positive/negative clicks, boxes, or masks, either to define an object to segment or to refine a model-predicted one. To provide an interactive experience, upon receiving a prompt on a specific frame, the model should immediately respond with a valid segmentation mask of the object on this frame. After receiving initial prompts (either on the same frame or different frames), the model should propagate these prompts to obtain the masklet of the object *across the entire video*, localizing the segmentation mask of the target on every video frame. Additional prompts can be provided to the model on *any* frame to refine the segment throughout the video (example in Fig. 2). For details on the task, see .

SAM 2 (§4) is applied as a data collection tool to the PVS task for building our SA-V dataset (§5). We evaluate the model (§6) by simulating interactive video segmentation scenarios across multiple frames, in the conventional semi-supervised VOS setting where annotations are limited to the first frame, and for image segmentation on the SA benchmarks.

![](images/f32267b7249f195376e403c9e68279b9ceb2115845676dc1938a21802f126ceb.webp)

Figure 2: Interactive segmentation with SAM 2. Step 1 (selection): we prompt SAM 2 in frame 1 to obtain the segment of the target object (the tongue). Green/red dots indicate positive/negative prompts respectively. SAM 2 automatically propagates the segment to the following frames (blue arrows) to form a *masklet*. If SAM 2 loses the object (after frame 2), we can correct the masklet by providing an additional prompt in a new frame (red arrow). Step 2 (refinement): a single click in frame 3 is sufficient to recover the object and propagate it to obtain the correct masklet. A decoupled SAM + video tracker approach would require several clicks in frame 3 (as in frame 1) to correctly re-annotate the object as the segmentation is restarted from scratch. With SAM 2’s memory, a single click can recover the tongue.

# 4 Model

SAM 2 (Fig. 3) can be seen as a generalization of SAM to the video (and image) domain, taking point, box, and mask prompts on *individual* frames to define the spatial extent of the object to be segmented spatio-temporally. Spatially, the model behaves similarly to SAM. A promptable and *light-weight* mask decoder takes an image embedding and prompts (if any) and outputs a segmentation mask for the frame. Prompts can be *iteratively* added on a frame in order to *refine* the masks.

The frame embedding used by the SAM 2 decoder is not directly from an image encoder and is instead *conditioned* on *memories* of past predictions and *prompted frames*. It is possible for prompted frames to also come “from the future” relative to the current frame. Memories of frames are created by the *memory encoder* based on the current prediction and placed in a *memory bank* for use in subsequent frames. The *memory attention* operation takes the per-frame embedding from the image encoder and conditions it on the memory bank, before the mask decoder ingests it to form a prediction.

We describe individual components and training below and provide more details in Appendix D.

**Image encoder.** For real-time processing of arbitrarily long videos, we take a streaming approach, consuming video frames as they become available. The image encoder is only run *once* for the entire interaction and its role is to provide unconditioned tokens (feature embeddings) representing each frame. We use an MAE \[46\] pre-trained Hiera \[85, 8\] image encoder, which is *hierarchical*, allowing us to use multiscale features during decoding.

**Memory attention.** The role of memory attention is to *condition* the current frame features on the past frames features and predictions as well as on any new prompts. We stack $L$ transformer blocks, the first one taking the image encoding from the current frame as input. Each block performs self-attention, followed by cross-attention to memories of (prompted/unprompted) frames and object pointers (see below), stored in a *memory bank* (see below), followed by an MLP. We use *vanilla* attention operations for self- and cross-attention, allowing us to benefit from recent developments in efficient attention kernels \[31\].

**Prompt encoder and mask decoder.** Our prompt encoder is identical to SAM’s and can be prompted by clicks (positive or negative), boxes, or masks to define the extent of the object in a given frame. Sparse prompts are represented by positional encodings summed with learned embeddings for each prompt type, while masks are embedded using convolutions and summed with the frame embedding.

Our decoder design largely follows SAM. We stack “two-way” transformer blocks that update prompt and frame embeddings. As in SAM, for ambiguous prompts (i.e., a single click) where there may be multiple compatible target masks, we predict *multiple* masks. This design is important to ensure that the model outputs *valid* masks. In *video*, where ambiguity can extend *across* video frames, the model predicts multiple masks on each frame. If no follow-up prompts resolve the ambiguity, the model only propagates the mask with the highest predicted IoU for the current frame.

Unlike SAM where there is *always* a valid object to segment given a positive prompt, in the PVS task it is possible for *no* valid object to exist on some frames (e.g. due to occlusion). To support this new output mode, we add an additional head that predicts whether the object of interest is present on the current frame. Another novelty are skip connections from our hierarchical image encoder (bypassing the memory attention) to incorporate *high-resolution* embeddings for mask decoding (see ).

![](images/9568f715cc7ed1ff872d0557fef76eb7a39c19784eed9bb28dd0e51c79da6e01.webp)

Figure 3: The SAM 2 architecture. For a given frame, the segmentation prediction is conditioned on the current prompt *and/or* on previously observed memories. Videos are processed in a *streaming* fashion with frames being consumed one at a time by the image encoder, and cross-attended to memories of the target object from previous frames. The mask decoder, which optionally also takes input prompts, predicts the segmentation mask for that frame. Finally, a memory encoder transforms the prediction and image encoder embeddings (not shown in the figure) for use in future frames.

**Memory encoder.** The memory encoder generates a memory by downsampling the output mask using a convolutional module and summing it element-wise with the *unconditioned frame embedding* from the image-encoder (not shown in Fig. 3), followed by light-weight convolutional layers to fuse the information.

**Memory bank.** The memory bank retains information about past predictions for the target object in the video by maintaining a FIFO queue of memories of up to $N$ recent frames and stores information from prompts in a FIFO queue of up to $M$ prompted frames. For instance, in the VOS task where the initial mask is the only prompt, the memory bank consistently retains the first frame’s memory along with memories of up to $N$ recent (unprompted) frames. Both sets of memories are stored as *spatial* feature maps.

In addition to the spatial memory, we store a list of *object pointers* as lightweight vectors for high-level semantic information of the object to segment, based on mask decoder output tokens of each frame. Our memory attention cross-attends to both spatial memory features and these object pointers.

We embed temporal position information into the memories of $N$ recent frames, allowing the model to represent short-term object motion, but not into those of prompted frames, because the training signal from prompted frames is sparser and it is more difficult to generalize to the inference setting where prompted frames may come from a very different temporal range than seen during training.

**Training.** The model is trained *jointly* on image and video data. Similar to previous work \[58, 87\], we *simulate* interactive prompting of the model. We sample sequences of 8 frames and randomly select up to 2 frames to prompt and probabilistically receive *corrective* clicks which are sampled using the ground-truth masklet and model predictions during training. The training task is to sequentially (and “interactively”) predict the ground-truth masklet. Initial prompts to the model can be the ground-truth mask with probability $0.5$, a positive click sampled from the ground-truth mask with probability $0.25$, or a bounding box input with probability $0.25$. See for more details.

# 5 Data

To develop the capability to “segment anything” in video, we built a data engine to collect a large and diverse video segmentation dataset. We employ an interactive model in the loop setup with human annotators. Similar to \[58\], we do not impose semantic constraints on the annotated masklets, and focus on both whole objects (e.g., a person) and parts (e.g., a person’s hat). Our data engine went through three phases, each categorized based on the level of model assistance provided to annotators. Next, we describe each data engine phase and our SA-V dataset.

## 5.1 Data engine

**Phase 1: SAM per frame.** The initial phase used the image-based interactive SAM \[58\] to assist human annotation. Annotators are tasked with annotating the mask of a target object in every frame of the video at 6 frames per second (FPS) using SAM, and pixel-precise manual editing tools such as a “brush” and “eraser”. There is no tracking model involved to assist with the temporal propagation of masks to other frames. As this is a per-frame method, and all frames require mask annotation from scratch, the process is slow, with an average annotation time of 37.8 seconds per frame in our experiment. However, this yields high-quality *spatial* annotations per frame. In this phase, we collected 16K masklets across 1.4K videos. We further use this approach to annotate our SA-V val and test sets to mitigate potential biases of SAM 2 during evaluation.

**Phase 2: SAM + SAM 2 Mask.** The second phase added SAM 2 into the loop, where SAM 2 only accepted *masks* as prompts. We refer to this version as SAM 2 Mask. Annotators used SAM and other tools as in Phase 1 to generate *spatial* masks in the first frame, and then use SAM 2 Mask to *temporally* propagate the annotated mask to other frames to get the full spatio-temporal masklets. At any subsequent video frame, annotators can *spatially* modify the predictions made by SAM 2 Mask by annotating a mask from scratch with SAM, a “brush” and/or “eraser”, and re-propagate with SAM 2 Mask, repeating this process until the masklet is correct. SAM 2 Mask was initially trained on the Phase 1 data and publicly available datasets. During Phase 2, we re-trained and updated SAM 2 Mask in the annotation loop twice using the collected data. In Phase 2, we collected 63.5K masklets. The annotation time went down to 7.4 s/frame, a $\sim$**5.1x** speed up over Phase 1.

Despite an improvement in annotation time, this approach requires annotating masks in intermediate frames from scratch without previous memory. We then advanced to develop the fully-featured SAM 2, capable of both interactive segmentation and mask propagation in a *unified* model.

**Phase 3: SAM 2.** In the final phase, we utilize the fully-featured SAM 2, which accepts various types of prompts, including points and masks. SAM 2 benefits from memories of objects across the temporal dimension to generate mask predictions. This means annotators only need to provide occasional *refinement* clicks to SAM 2 to edit the predicted masklets in intermediate frames, as opposed to annotating from scratch with a spatial SAM which has no such memory context. During Phase 3, we re-trained and updated SAM 2 using the collected annotations five times. With SAM 2 in the loop, the annotation time per frame went down to 4.5 seconds, a $\sim$**8.4x** speed up over Phase 1. In Phase 3, we collected 197.0K masklets.

**Quality verification.** To uphold a high standard for annotation, we introduce a verification step. A separate set of annotators are tasked with verifying the quality of each annotated masklet as “satisfactory” (correctly and consistently tracking the target object across all frames) or “unsatisfactory” (target object is *well defined* with a clear boundary but the masklet is not correct or consistent). Unsatisfactory masklets were sent back to the annotation pipeline for refinement. Any masklets tracking *not well defined* objects were rejected entirely.

**Auto masklet generation.** Ensuring diversity in annotation is important to enable the *anything capability* of our model. As human annotators might typically focus more on salient objects, we augment the annotations with automatically generated masklets (referred to as “Auto”). This serves a dual purpose of increasing the coverage of annotations and helping identify model failure cases. To generate auto masklets, we prompt SAM 2 with a regular grid of points in the first frame and generate candidate masklets. These are then sent to the masklet verification step for filtering. Automatic masklets tagged as “satisfactory” are added to the SA-V dataset. Masklets identified as “unsatisfactory” (i.e., model failure cases) are sampled and presented to annotators to refine with SAM 2 in the loop (Phase 3 of the data engine). These automatic masklets cover large salient central objects but also objects of varying sizes and positions in the background.

|  |  |  |  |  |  |  |  |  |
|:---|:---|---:|---:|:--:|:--:|:--:|:--:|:--:|
|  | Model in the Loop |  |  |  |  |  |  |  |
| Frame |  |  |  |  |  |  |  |  |
| Frames |  |  |  |  |  |  |  |  |
| Clicked |  |  |  |  |  |  |  |  |
| Frame | Phase 1 Mask Alignment Score (IoU\>0.75) |  |  |  |  |  |  |  |
| (lr)6-9 |  |  |  |  | All | Small | Medium | Large |
| Phase 1 | SAM only | 37.8 s | 100.00 % | 4.80 | \- | \- | \- | \- |
| Phase 2 | SAM + SAM 2 Mask | 7.4 s | 23.25 % | 3.61 | 86.4 $\%$ | 71.3 $\%$ | 80.4 $\%$ |   97.9 $\%$ |
| Phase 3 | **SAM 2** | **4.5 s** | **19.04 %** | **2.68** | **89.1 $\%$** | **72.8 $\%$** | **81.8 $\%$** | **100.0 $\%$** |

**Analysis.** Table 1 shows a comparison of the annotation protocol in each data engine phase through a controlled experiment (details in .2). We compare the average annotation time per frame, the average percentage of manually edited frames per masklet, and the average number of clicks per clicked frame. For quality evaluation, we define the *Phase 1 Mask Alignment Score* as the percentage of masks whose IoU compared to the corresponding masks in Phase 1 exceeds 0.75. Phase 1 data is chosen as a reference as it has per-frame high quality manual annotations. Phase 3 with SAM 2 in the loop leads to increased efficiency and comparable quality: it is 8.4$\times$ faster than Phase 1, has the lowest edited frame percentage and clicks per frame, and results in better alignment.

r0.4

z70@  x50x50 Training data & SA-V val & 9 zero-shot\

VOS + SA-1B & 50.0 & 62.5\
+ Phase 1 & 53.0 & 66.9\
+ Phase 2 & 58.8 & 70.9\
+ Phase 3 & <u>62.5</u> & <u>71.2</u>\
+ Auto & **63.2** & **71.5**\

In Table 2, we show the performance comparison of SAM 2 trained on the available data at the end of each phase keeping the number of iterations *fixed*, therefore measuring solely the impact of the additional data. We evaluate on our own SA-V val set and also on 9 zero-shot benchmarks (see for details) using the standard $\mathcal{J}\&\mathcal{F}$ accuracy metric (the higher the better) when prompting with 3-clicks on the first frame. We note a consistent improvement after iteratively including the data from each phase, not only on the in-domain SA-V val set, but also on the 9 zero-shot benchmarks.

## 5.2 SA-V dataset

The SA-V dataset collected with our data engine comprises 50.9K videos with 642.6K masklets. In Table 3 we compare the SA-V composition to common VOS datasets across the number of videos, masklets, and masks. Notably, the number of annotated masks is 53$\times$ (15$\times$ without auto) larger than any existing VOS dataset, providing a substantial resource for future work. We are releasing SA-V under a permissive license.

**Videos.** We collected a new set of 50.9K videos captured by crowdworkers. Videos comprise 54% indoor and 46% outdoor scenes with an average duration of 14 seconds. Videos feature “*in-the-wild*” diverse environments, and cover various everyday scenarios.

![](images/fdaf6043e1f3713dcbef1556b008210bee5276f156e100e55a065b14c325bb0b.webp)

Figure 4: Example videos from the SA-V dataset with masklets overlaid (manual and automatic). Each masklet has a unique color, and each row represents frames from one video, with 1 second between them.

**Masklets.** The annotations comprise 190.9K manual masklet annotations and 451.7K automatic masklets collected using our data engine. Example videos with masklets overlaid (manual and automatic) are shown in Fig. 4. SA-V has 53$\times$ (15$\times$ without auto annotations) more masks than the largest VOS dataset. The disappearance rate \[35\] in SA-V Manual (the percentage of annotated masklets that disappear in at least one frame and then re-appear) is 42.5$\%$, competitive among existing datasets.

**SA-V training, validation and test splits.** We split SA-V based on the video authors (and their geographic locations) to ensure minimal overlap of similar objects. To create SA-V val and SA-V test sets, we focus on challenging scenarios in selecting videos, and ask annotators to identify *challenging targets* that are fast-moving, have complex occlusions by other objects as well as disappearance/re-appearance patterns. These targets were annotated at 6 FPS using the data engine Phase 1 setup in §5.1. There are 293 masklets and 155 videos in the SA-V val split, and 278 masklets and 150 videos in the SA-V test split.

**Internal dataset.** We also used internally available licensed video data to further augment our training set. Our internal dataset is comprised of 62.9K videos and 69.6K masklets annotated in Phase 2 and Phase 3 (see §5.1) for training, and 96 videos and 189 masklets annotated using Phase 1 for testing (Internal-test). See Appendix E for more details on the data engine and SA-V dataset, including a fairness evaluation.

|                  | \#Videos | Duration | \#Masklets | \#Masks | \#Frames | Disapp. Rate |     |
|:-----------------|---------:|---------:|-----------:|--------:|---------:|-------------:|----:|
| DAVIS 2017       |     0.2K |   0.1 hr |       0.4K |   27.1K |    10.7K |    16.1 $\%$ |     |
| YouTube-VOS      |     4.5K |   5.6 hr |       8.6K |  197.3K |   123.3K |    13.0 $\%$ |     |
| UVO-dense        |     1.0K |   0.9 hr |      10.2K |  667.1K |    68.3K |     9.2 $\%$ |     |
| VOST             |     0.7K |   4.2 hr |       1.5K |  175.0K |    75.5K |    41.7 $\%$ |     |
| BURST            |     2.9K |  28.9 hr |      16.1K |  600.2K |   195.7K |    37.7 $\%$ |     |
| MOSE             |     2.1K |   7.4 hr |       5.2K |  431.7K |   638.8K |    41.5 $\%$ |     |
| Internal         |    62.9K | 281.8 hr |      69.6K |    5.4M |     6.0M |    36.4 $\%$ |     |
| SA-V Manual      |    50.9K | 196.0 hr |     190.9K |   10.0M |     4.2M |    42.5 $\%$ |     |
| SA-V Manual+Auto |    50.9K | 196.0 hr |     642.6K |   35.5M |     4.2M |    27.7 $\%$ |     |

# 6 Zero-shot experiments

Here, we compare SAM 2 with previous work on zero-shot video and image tasks. We report the standard $\mathcal{J}\&\mathcal{F}$ metric \[77\] for video and mIoU metric for image tasks. Unless otherwise mentioned, the results in this section follow our default setup using Hiera-B+ image encoder with a resolution of 1024 and trained on the full combination of datasets, i.e., SAM 2 (Hiera-B+) in Table 6 (see also for details).

## 6.1 Promptable video segmentation

![](images/3579c9bb674486a45ece0ac3f298b7ecf0123906410c1c09002870c0f7eb3f1e.webp)

Figure 5: Zero-shot accuracy over 9 datasets in interactive offline and online evaluation settings.

We first evaluate promptable video segmentation, which involves simulating an interactive setting that resembles the user experience. We have two settings, *offline* evaluation, where multiple passes are made through a video to select frames to interact with based on the largest model error, and *online* evaluation, where the frames are annotated in a single forward pass through the video. These evaluations are conducted on 9 densely annotated zero-shot video datasets using $N_\mathrm{click}=3$ clicks per frame (see for details).

We create two strong baselines, SAM+XMem++ and SAM+Cutie, based on two state-of-the-art models for video object segmentation, XMem++ \[6\] and Cutie \[21\].

We use XMem++ to generate a video segmentation based on mask inputs on one or multiple frames. SAM is used to provide an initial mask or to refine an output (by feeding the current segmentation as a mask prompt to SAM). For the SAM+Cutie baseline, we modify Cutie to allow taking mask inputs on multiple frames.

In Fig. 5, we report the average $\mathcal{J}\&\mathcal{F}$ accuracy over $N_\mathrm{frame}=1,\ldots,8$ interacted frames. SAM 2 outperforms SAM+XMem++ and SAM+Cutie for both offline and online evaluation settings. Across all 9 datasets (see per-dataset results in ), SAM 2 dominates both methods, generating high-quality video segmentation from a few clicks while allowing continued refinement with prompts. Overall, SAM 2 can generate better segmentation accuracy, with $>$3$\times$ fewer interactions.

## 6.2 Semi-supervised video object segmentation

| Method     | 1-click  | 3-click  | 5-click  | bounding box | ground-truth mask |
|:-----------|:--------:|:--------:|:--------:|:------------:|:-----------------:|
| SAM+XMem++ |   56.9   |   68.4   |   70.6   |     67.6     |       72.7        |
| SAM+Cutie  |   56.7   |   70.1   |   72.2   |     69.4     |       74.1        |
| **SAM 2**  | **64.7** | **75.3** | **77.6** |   **74.4**   |     **79.3**      |

Table 4: Zero-shot accuracy across 17 video datasets using different prompts. We report average accuracy for each type of prompt (1, 3 or 5 clicks, bounding boxes, or ground-truth masks) in the first video frame (: this case directly uses masks as inputs into XMem++ or Cutie without SAM).

We evaluate the semi-supervised video object segmentation (VOS) setting \[77\] with click, box, or mask prompts *only* on the *first frame* of the video. When using click prompts, we interactively sample either 1, 3 or 5 clicks on the first video frame. Similar to the interactive setting in §6.1, we compare to XMem++ and Cutie, using SAM for click and box prompts, and in their default setting when using mask prompts. We report the standard $\mathcal{J}\&\mathcal{F}$ accuracy \[77\], except for on VOST \[90\], where we report the $\mathcal{J}$ metric following its protocol. The results are in Table 4. SAM 2 outperforms both methods on the 17 datasets. The results underline that SAM 2 also excels at the conventional, non-interactive VOS task with mask input, for which these other works are specifically designed. Details are in .3.

## 6.3 Image segmentation

We evaluate SAM 2 on the Segment Anything task across 37 zero-shot datasets, including 23 datasets previously used by SAM for evaluation. 1-click and 5-click mIoUs are reported in Table 5 and we show the average mIoU by dataset domain and model speed in frames per second (FPS) on a single A100 GPU.

The first column (SA-23 All) shows accuracy on the 23 datasets from SAM. SAM 2 achieves higher accuracy (58.9 mIoU with 1 click) than SAM (58.1 mIoU with 1 click), *without* using any extra data and while being **6$\times$** *faster*. This can be mainly attributed to the smaller but more effective Hiera image encoder in SAM 2.

The bottom row shows how training on our SA-1B and video data mix can further improve accuracy to 61.4% on average on the 23 datasets. We also see *exceptional* gains on the video benchmarks from SA-23 (video datasets are evaluated as images, identical to \[58\]), and the 14 new video datasets we added. More detailed results including a breakdown by dataset are in .

|  |  | 1 (5) click mIoU |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|---:|
| 3-6 Model | Data | SA-23 All | SA-23 Image | SA-23 Video | 14 new Video | FPS |
| SAM | SA-1B | 58.1 (81.3) | 60.8 (82.1) | 54.5 (80.3) | 59.1 (83.4) | 21.7 |
| **SAM 2** | SA-1B | 58.9 (81.7) | 60.8 (82.1) | 56.4 (81.2) | 56.6 (83.7) | **130.1** |
| **SAM 2** | our mix | **61.9 (83.5)** | **63.3 (83.8)** | **60.1 (83.2)** | **69.6 (85.8)** | **130.1** |

Table 5: Zero-shot accuracy on the Segment Anything (SA) task across 37 datasets. The table shows the average 1- and 5-click mIoU of SAM 2 compared to SAM by domains (image/video). We report the average metrics on the 23 datasets used by SAM (SA-23) and the average across 14 additional zero-shot video datasets (as detailed in ).

# 7 Comparison to state-of-the-art in semi-supervised VOS

y150x35x35x35x35x35x35

& $\mathcal{J}\&\mathcal{F}$& $\mathcal{G}$\
(lr)2-6(lr)7-7 Method & MOSE val & DAVIS 2017 val & LVOS val & SA-V val & SA-V test & YTVOS 2019 val\
STCN  & 52.5 & 85.4 & - & 61.0 & 62.5 & 82.7\
SwinB-AOT \[111\] & 59.4 & 85.4 & - & 51.1 & 50.3 & 84.5\
SwinB-DeAOT \[109\] & 59.9 & 86.2 & - & 61.4 & 61.8 & 86.1\
RDE  & 46.8 & 84.2 & - & 51.8 & 53.9 & 81.9\
XMem  & 59.6 & 86.0 & - & 60.1 & 62.3 & 85.6\
SimVOS-B  & - & 88.0 & - & 44.2 & 44.1& 84.2\
JointFormer  & - & 90.1 & - & - & - & 87.4\
ISVOS  & - & 88.2 & - & - & - & 86.3\
DEVA  & 66.0 & 87.0 & 55.9 & 55.4 & 56.2 & 85.4\
Cutie-base  & 69.9 & 87.9 & 66.0 & 60.7 & 62.7 & 87.0\
Cutie-base+  & 71.7 & 88.1 & - & 61.3 & 62.8 & 87.5\

SAM 2 (Hiera-B+) & <u>76.6</u> & <u>90.2</u> & **78.0** & <u>76.8</u> & <u>77.0</u> & <u>88.6</u>\
SAM 2 (Hiera-L) & **77.9** & **90.7** & **78.0** & **77.9** & **78.4** & **89.3**\

Our primary focus is on the general, interactive PVS task, but we also address the specific semi-supervised VOS setting (where the prompt is a ground-truth mask on the first frame), as it is a historically common protocol. We evaluate two versions of SAM 2 with varying image encoder sizes (Hiera-B+/-L) with different speed-vs-accuracy tradeoffs. We measure frames per second (FPS) on a single A100 GPU using a batch-size of one. SAM 2 based on Hiera-B+ and Hiera-L runs at real-time speeds of 43.8 and 30.2 FPS, respectively.

We present a comparison with existing state-of-the-art in Table 6, reporting accuracy using standard protocols. SAM 2 shows significant improvement over the best existing methods. We observe that using a larger image encoder brings significant accuracy gains across the board.

We also evaluate existing work on the SA-V val and test sets which measure performance for open-world segments of “any” object class. When comparing on this benchmark, we see that most previous methods peak at around the same accuracy. The best performance on SA-V val and SA-V test for prior work is significantly lower demonstrating the gap to a “segment *anything* in videos” capability. Finally, we see that SAM 2 also brings notable gains in long-term video object segmentation as observed in the LVOS benchmark result. For data and model ablations, see .

# 8 Conclusion

We present a natural evolution of Segment Anything into the video domain, based on three key aspects: (i) extending the promptable segmentation task to video, (ii) equipping the SAM architecture to use memory when applied to video, and (iii) the diverse SA-V dataset for training and benchmarking video segmentation. We believe SAM 2 marks a significant advancement in visual perception, positioning our contributions as milestones that will propel further research and applications. **Acknowledgements.** We thank Alexander Kirillov and Jitendra Malik for discussions on project direction. Thanks to Andrew Huang, Sahir Gomez, Miguel Martin, Devansh Kukreja, and Somya Jain for work on the demo, and to Aohan Lin and Meng Wang for creating the dataset visualizer. We thank Shoubhik Debnath and Sagar Vaze for their work on dataset preparation. Thanks also to William Ngan and Sasha Mitts for their design expertise and to Grant Gardner and George Orlin for leading product management. We are grateful to Joelle Pineau, Daniel Bolya, Kate Saenko, Pengchuan Zhang, and Christopher Chedeau, for valuable discussions. Thanks to Rene Martinez Doehner and Baishan Guo for data support, and to our annotation engineering and management partners: Robert Kuo, Rishi Godugu, Bob Kamma, Ida Cheng, Claudette Ward, Kai Brown, Jake Kinney, Jenny Truong, and Karen Bergan. Thanks to Vispi Cassod, Parth Malani, Shiva Koduvayur, Alexander Miller, and Caleb Ho for their support with compute and infra. Finally, we thank Azita Shokrpour, Mallika Malhotra, Rodrick Shepard, Jonathan Torres, Luc Dahlin, David Soofian, Alex Bosenberg, and Amanda Kallet for project-level support.

# Appendix

**Table of content:**

- : Data and Model Ablations

- : Task Details

- : Limitations

- : Model Details

- : Dataset Details

- .1: Annotation Guidelines

- : Zero-shot Experiments Details

- : Dataset, Annotation, and Model Cards

# A Data and model ablations

This section presents ablations that informed the design decisions for SAM 2. We evaluate on SA-V val, Internal-test, our MOSE development set (“MOSE dev”) which contains 200 randomly-sampled videos from the MOSE training split, excluded from our training data and the average over 9 zero-shot video datasets. As the metric for comparison, we report $\mathcal{J}\&\mathcal{F}$ under 3-click input on the first frame as a balance between the 1-click regime and the VOS-style mask prompts. Additionally, we report the average 1-click mIoU on the 23-dataset benchmark used by SAM for the SA task on images. Unless otherwise specified, we perform our ablations at 512$^2$ spatial resolution, trained with SA-V manual and a 10% subset of SA-1B. Additional details are in .

## A.1 Data ablations

y8x28x28x28x28x50x50x50x50x50 & Training data & $\mathcal{J}\&\mathcal{F}$& mIoU\
(lr)6-9(lr)10-10 & VOS & Internal & SA-V & SA-1B & SA-V val & Internal-test & MOSE dev & 9 zero-shot & SA-23\

1 & & & & & 48.1 & 60.2 & 76.9 & 59.7 & 45.4\
2 & & & & & 57.0 & 72.2 & 70.6 & 70.0 & 54.4\
3 & & & & & 63.0 & 72.6 & 72.8 & 69.7 & 53.0\
4 & & & & & 62.9 & 73.2 & 73.6 & 69.7 & <u>58.6</u>\
5 & & & & & 63.0 & 73.2 & 73.3 & 70.9 & 55.8\
6 & & & & & **63.6** & **75.0** & 74.4 & <u>71.6</u> & <u>58.6</u>\
7 & & & & & 50.0 & 63.2 & 77.6 & 62.5 & 54.8\
8 & & & & & 54.9 & 71.5 & 77.9 & 70.6 & 55.1\
9 & & & & & 61.6 & 72.8 & 78.3 & 69.9 & 51.0\
10 & & & & & 62.2 & 74.1 & <u>78.5</u> & 70.3 & 57.3\
11 & & & & & 61.8 & <u>74.4</u> & <u>78.5</u> & **71.8** & 55.7\
12 & & & & & <u>63.1</u> & 73.7 & **79.0** & <u>71.6</u> & **58.9**\

**Data mix ablation.** In Table 7, we compare the accuracy of SAM 2 when trained on different data mixtures. We pre-train on SA-1B and then train a separate model for each setting. We fix the number of iterations (200k) and batch size (128) with *only* the training data changing between experiments. We report accuracy on our SA-V val and Internal set, MOSE, 9 zero-shot video benchmarks, and the SA-23 tasks (§6.3).

Row 1 shows that a model purely trained on existing VOS datasets (DAVIS, MOSE, YouTubeVOS) performs well on the in-domain MOSE dev, but *poorly on all the others* including the 9 zero-shot VOS datasets (59.7 $\mathcal{J}\&\mathcal{F}$). We observe tremendous benefit from adding our data engine data into the training mix, including **+12.1**% average performance improvement on 9 zero-shot datasets (row 11 vs 1). This can be attributed to the limited coverage and size of VOS datasets. Adding SA-1B images improves the performance on the image segmentation task (rows 3 vs 4, 5 vs 6, 9 vs 10, 11 vs 12) without degrading the VOS capability. Training only on SA-V and SA-1B (row 4) is enough to obtain strong performance on all benchmarks except for MOSE (specific object categories). Overall, we obtain the best results when mixing all datasets: VOS, SA-1B, and our data engine data (row 12).

**Data quantity ablation.** Next, we study the effect of scaling training data. SAM 2 is pre-trained on SA-1B before training on varying sizes of SA-V. We report average $\mathcal{J}\&\mathcal{F}$ score (when prompted with 3 clicks in the first frame) over 3 benchmarks: SA-V val, zero-shot, and MOSE dev. Fig. 6 shows a consistent power law relationship between the quantity of training data and the video segmentation accuracy on all benchmarks.

![](images/37f64d91a67308d5cd33b692e663cb06aa701e8d243948886de91453838cbd8e.webp)

Figure 6: SAM 2 accuracy as a function of the SA-V quantity. We report <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="script">𝒥</mi><mi>&amp;</mi><mi mathvariant="script">ℱ</mi></mrow><annotation encoding="application/x-tex">\mathcal{J}\&amp;\mathcal{F}</annotation></semantics></math> accuracy for 3-click prompts in the first frame on SA-V val (left), 9 zero-shot datasets (center), and MOSE dev (right).

**Data quality ablation.** In Table 8, we experiment with filtering strategies for quality. We subsample 50k masklets from SA-V, either randomly or by taking the masklets that have been *edited the most* by annotators. Filtering based on the number of edited frames leads to strong performance using just 25% of the data, and outperforms random sampling, but is worse than using all 190k SA-V masklets.

|  | $\mathcal{J}\&\mathcal{F}$ | mIoU |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-5 (lr)6-6 Setting | SA-V val | Internal-test | MOSE dev | 9 zero-shot | SA-23 |
| SA-1B + SA-V 50k random | 63.7 | 70.3 | 72.3 | 68.7 | <u>59.1</u> |
| SA-1B + SA-V 50k most edited | <u>66.2</u> | <u>73.0</u> | <u>72.5</u> | <u>69.2</u> | 58.6 |
| SA-1B + SA-V | **69.9** | **73.8** | **73.9** | **70.8** | **59.8** |

## A.2 Model architecture ablations

In this section, we present model ablations that guided design decisions, conducted under a smaller model setup with 512 input resolution by default. For each ablation setting, we report segmentation accuracy for video ($\mathcal{J}\&\mathcal{F}$) and image (mIoU) tasks, and its relative video segmentation speed (the maximum inference throughput relative to the ablation default setup in <span style="background-color: lightgray">gray</span>). We find design choices for image and video components to be largely decoupled – this can be attributed to our modular design and training strategy.

### A.2.1 Capacity ablations

**Input size.** During training, we sample sequences of frames of fixed resolution and fixed length (here denoted by \# frames). We ablate their impact in Tables 9a, 9b. A higher resolution leads to significant improvements across image and video tasks, and we use a spatial input resolution of 1024$^2$ in our final model. Increasing the number of frames brings notable gains on video benchmarks and we use a default of 8 to balance speed and accuracy.

**Memory size.** Increasing the (maximum) number of memories, $N$, generally helps the performance although there could be some variance, as in Table 9c. We use a default value of 6 past frames to strike a balance between temporal context length and computational cost. Using fewer channels for memories does not cause much performance regression as in Table 9d, while making the memory required for storage 4$\times$ smaller.

**Model size.** More capacity in the image encoder or memory-attention (#self-/#cross-attention blocks) generally leads to improved results, as shown in Tables 9e, 9f. Scaling the image encoder brings gains on both image and video metrics, while scaling the memory-attention only improves video metrics. We default to using a B+ image encoder, which provides a reasonable balance for speed and accuracy.

### A.2.2 Relative positional encoding

|  | $\mathcal{J}\&\mathcal{F}$ |  | mIoU |  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6(lr)8-8 RPB | 2d-RoPE | MOSE dev | SA-V val | LVOSv2 val | 9 zero-shot | speed | SA-23 |  |
|  |  | 73.0 | **68.3** | **71.6** | 70.7 | 1.00$\times$ | 59.7 |  |
|  |  | **73.6** | 67.9 | 71.0 | **71.5** | 0.93$\times$ | **60.0** |  |
|  |  | 72.8 | 67.1 | 70.3 | 70.3 | **1.04$\times$** | 59.9 |  |

Table 10: We use 2d-RoPE positional encoding in memory attention while removing RPB from the image encoder by default (<span style="background-color: lightgray">gray</span>). Removing RPB also allows us to enable FlashAttention-2 \[31\], which gives a significant speed boost at (1024$^2$) resolution. At such higher resolution , the speed gap between 2d-RoPE (1st row) and the no RoPE baseline (3rd row) becomes small (4%).

By default, we always use absolute positional encoding in both the image encoder as well as memory attention. In Table 10, we study relative positional encoding design choices. Here we also evaluate on LVOSv2 \[52\] with 3 clicks on the 1st frame as a benchmark for long-term video object segmentation.

While SAM \[58\] follows Li et al. \[62\] in adding relative positional biases (RPB) to all image encoder layers, \[8\] improve upon this by removing RPB in all but the global attention layers while adopting “absolute-win” positional encoding which brings large speed gains. We improve upon this further by removing all RPB from the image encoder, with no performance regression on SA-23 and minimal regression on video benchmarks (see Table 10), while giving a significant speed boost at 1024 resolution. We also find it is beneficial to use 2d-RoPE \[88, 47\] in the memory attention.

### A.2.3 Memory architecture ablations

**Recurrent memory.** We investigate the effectiveness of feeding the memory features to a GRU before adding them to the memory bank. Similar to .2, we also evaluate on LVOSv2 as an additional benchmark for long-term object segmentation. While prior works have commonly employed GRU \[24\] states as a means of incorporating memory into the tracking process, our findings in Table 11 suggest that this approach does not provide an improvement (except slightly on LVOSv2). Instead, we find it sufficient to directly store the memory features in the memory bank, which is both simpler and more efficient.

**Object pointers.** We ablate the impact of cross-attending to the object pointer vectors from the mask decoder output in other frames (see §4). The results presented in Table 11 show that while cross-attending to object pointers does not enhance average performance across the 9 zero-shot datasets, it significantly boosts performance on SA-V val  dataset as well as on the challenging LVOSv2 benchmark (validation split). Hence, we default to cross-attending to object pointers together with the memory bank embeddings from the memory encoder.

|  | $\mathcal{J}\&\mathcal{F}$ |  | mIoU |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6(lr)8-8 Object Pointers | GRU | MOSE dev | SA-V val | LVOSv2 val | 9 zero-shot | speed | SA-23 |
|  |  | **73.1** | 64.5 | 67.0 | **70.9** | **1.00$\times$** | 59.9 |
|  |  | 72.3 | 65.3 | 68.9 | 70.5 | 0.97$\times$ | **60.0** |
|  |  | 73.0 | **68.3** | **71.6** | 70.7 | **1.00$\times$** | 59.7 |

Table 11: Ablations on memory design. We use object pointers by default (<span style="background-color: lightgray">gray</span>) and also study recurrent GRU memory.

# B Details on the PVS Task

The Promptable Visual Segmentation (PVS) task can be seen as an extension of the Segment Anything (SA) task from static images to videos. In the PVS setting, given an input video, the model can be interactively *prompted* with different types of inputs (including clicks, boxes, or masks) on any frame in the video, with the goal of segmenting (and tracking) a valid object throughout the video. When interacting with a video, the model provides an instant response on the frame being prompted (similar to the interactive experience of SAM on images), and also returns the segmentation of the object throughout the entire video in near real-time. Similar to SAM the focus is on *valid* objects which have a clearly defined boundary, and we do *not* consider regions without visual boundaries (e.g. Bekuzarov et al. \[6\]). Fig. 7 illustrates the task.

![](images/3471d16434f4438e04ad1988f2bba174175f89d3566502cf97d4f9ec77bfc38b.webp)

Figure 7: An illustration of the Promptable Visual Segmentation task (PVS). Previously studied tasks such as Segment Anything (SA) and semi-supervised Video Object Segmentation (VOS) can be seen as special cases of the PVS task.

PVS is related to tasks in the image and video domains. For images, the SA task can be considered a subset of PVS with the video reduced to a single frame. Similarly, traditional semi-supervised and interactive VOS \[77\] tasks are special cases of PVS, limited to mask prompts provided only on the *first* frame and *scribbles* on multiple frames to segment objects throughout a video, respectively. In PVS, prompts can either be clicks, masks, or boxes, and the focus is on enhancing the interactive experience, enabling refinement of a segmentation with minimal interaction.

# C Limitations

SAM 2 demonstrates strong performance in both static image and video domains, yet it encounters difficulties in certain scenarios. The model may fail to segment objects across shot changes and can lose track of or confuse objects in crowded scenes, after long occlusions or in extended videos. To alleviate this issue, we designed the ability to prompt SAM 2 in *any* frame: if the model loses the object or makes an error, refinement clicks on additional frames can quickly recover the correct prediction in most cases. SAM 2 also struggles with accurately tracking objects with very thin or fine details especially when they are fast-moving. Another challenging scenario occurs when there are nearby objects with similar appearance (e.g., multiple identical juggling balls). Incorporating more explicit motion modeling into SAM 2 could mitigate errors in such cases.

While SAM 2 can track multiple objects in a video simultaneously, SAM 2 processes each object separately, utilizing only shared per-frame embeddings without inter-object communication. While this approach is simple, incorporating shared object-level contextual information could aid in improving efficiency.

Our data engine relies on human annotators to verify masklet quality and select frames that require correction. Future developments could include automating this process to enhance efficiency.

# D SAM 2 details

## D.1 Architecture

Here we discuss further architecture details, expanding on the model description in §4.

**Image encoder.** We use a feature pyramid network \[64\] to fuse the stride 16 and 32 features from Stages 3 and 4 of the Hiera image encoder respectively to produce the image embeddings for each frame. In addition, the stride 4 and 8 features from Stages 1 and 2 are not used in the memory attention but are added to the upsampling layers in the mask decoder as shown in Figure 8, which helps produce high-resolution segmentation details. We follow Bolya et al. \[8\] in using *windowed* absolute positional embeddings in the Hiera image encoder. In \[8\], RPB provided positional information spanning *across* windows in the image encoder, in lieu of which we adopt a simpler approach of interpolating the global positional embedding instead to span across windows. We do not use any relative positional encoding. We train models with varying image encoder sizes – T, S, B+ and L. We follow Li et al. \[62\] and use global attention in only a subset of the image encoder layers (see Table 12).

**Memory attention.** In addition to sinusoidal absolute positional embeddings, we use 2d spatial Rotary Positional Embedding (RoPE) \[88, 47\] in self-attention and cross-attention layers. The object pointer tokens are excluded from RoPE as they do not have specific spatial correspondence. By default, the memory attention uses $L=4$ layers.

![](images/047fe6329d8cc6f17ca30216767bdf4da8508cfcd7e28b2c33ee7b15f665c0bc.webp)

Figure 8: Mask decoder architecture. The design largely follows SAM, and we additionally include the stride 4 and 8 features from the image encoder during upsampling. We also use the mask token corresponding to the output mask as an object pointer and generate an occlusion score which indicates if the object of interest is visible in the current frame.

**Prompt encoder and mask decoder.** The prompt encoder design follows SAM, and we next discuss additional details on design changes in the mask decoder. We use the mask token corresponding to the output mask as the object pointer token for the frame, which is placed in the memory bank. As discussed in §4, we also introduce an occlusion prediction head. This is accomplished by including an additional token along with the mask and IoU output tokens. An additional MLP head is applied to this new token to produce a score indicating the likelihood of the object of interest being visible in the current frame (as shown in Figure 8). In the memory bank, we also add a learned occlusion embedding to the memory features of those frames that are predicted to be occluded (invisible) by the occlusion prediction head.

SAM introduced the ability to output multiple valid masks when faced with ambiguity about the object being segmented in an image. For example, when a person clicks on the tire of a bike, the model can interpret this click as referring to only the tire or the entire bike and output multiple predictions. In videos, this ambiguity can extend across video frames. For example, if in one frame only the tire is visible, a click on the tire might relate to just the tire, or as more of the bike becomes visible in subsequent frames, this click could have been intended for the entire bike. To handle this ambiguity, SAM 2 predicts multiple masks at each step of the video. If further prompts do not resolve the ambiguity, the model selects the mask with the highest predicted IoU for the current frame for further propagation in the video.

**Memory encoder and memory bank.** Our memory encoder does not use an additional image encoder and instead reuses the image embeddings produced by the Hiera encoder, which are fused with the predicted mask information to produce memory features (as discussed in §4). This design allows the memory features to benefit from the strong representations produced by the image encoder (especially when we scale the image encoder to a larger size). Further, we project the memory features in our memory bank to a dimension of 64, and split the 256-dim object pointer into 4 tokens of 64-dim for cross-attention to the memory bank.

**Handling multiple objects in a video.** When applying SAM 2 to segment multiple objects in the same video (such as multi-object tracking in the semi-supervised VOS evaluation), we perform inference on each object independently. More specifically, we share the visual features from the image encoder between all the objects in the video but run all the other model components (such as the memory bank and the mask decoder) separately for each object.

## D.2 Training

### D.2.1 Pre-training

We first pre-train SAM 2 on static images on the SA-1B dataset. Table 12a details the settings used during pre-training on SA-1B – other settings not mentioned here follow Kirillov et al. \[58\]. The image encoder is initialized from MAE pre-trained Hiera \[85\]. Similar to SAM, we filter masks covering more than 90% of the image and restricted training to 64 randomly sampled masks per image.

Unlike SAM, we found it beneficial to use an $\ell_1$ loss to more aggressively supervise the IoU predictions and to apply a sigmoid activation to the IoU logits to restrict the output into the range between 0 and 1. For multi-mask predictions (on the first click), we supervise the IoU predictions of *all* masks to encourage better learning of when a mask might be bad, but only supervise the mask logits with the lowest segmentation loss (linear combination of focal and dice loss). In SAM, during iterative sampling of points, two iterations were inserted with no additional prompts (only feeding the previous mask logits) – we do not add such iterations during our training and use 7 correction clicks (instead of 8 in SAM). We also employ horizontal flip augmentation during training and resize the image to a square size of 1024$\times$1024.

We use AdamW \[65\] and apply layer decay \[27\] on the image encoder and follow a reciprocal square-root schedule \[115\]. See Table 12 (a) for the hyperparameters in our pre-training stage.

### D.2.2 Full training

After pre-training, we train SAM 2 on our introduced datasets SA-V + Internal (section §5.2), a 10% subset of SA-1B, and a mixture of open-source video datasets including DAVIS \[77, 13\], MOSE \[35\], and YouTubeVOS \[105\]. Our released model is trained on SA-V manual + Internal and SA-1B.

SAM 2 is designed for two tasks; the PVS task (on videos) and the SA task (on images). Training is done *jointly* on image and video data. To optimize our data usage and computational resources during training, we adopt an alternating training strategy between video data (multiple frames) and static images (one single frame). Specifically, in each training iteration, we sample a full batch either from the image or video dataset, with their sampling probabilities proportional to the size of each data source. This approach allows for a balanced exposure to both tasks and a different batch size for each data source to maximize compute utilization. Settings not explicitly mentioned here for the image task follow settings from the pre-training phase. See Table 12 (b) for the hyperparameters in our full training stage. The training data mixture consists of $\sim$15.2% SA-1B, $\sim$70% SA-V and $\sim$14.8% Internal. The same settings are used when open-source datasets are included, with the change that the additional data is included ($\sim$1.3% DAVIS, $\sim$9.4% MOSE, $\sim$9.2% YouTubeVOS, $\sim$15.5% SA-1B, $\sim$49.5% SA-V, $\sim$15.1% Internal). When training on SA-V and other video datasets, we only use those manually annotated masklets (without adding automatically generated ones), which are sufficient to achieve strong performance based on our analyses.

We apply a series of data augmentations to the training videos (detailed in Table 12), including random horizontal flips, random affine transforms, random color jittering, and random grayscale transforms, as listed in Table 12. We also adopt a mosaic transform to simulate challenging scenarios with multiple similar-looking objects – with 10% probability, we tile the same training video into a 2$\times$2 grid and select a masklet from one of the 4 quadrants as the target object to segment. In this case, the model must focus on other cues like motion or temporal continuity to distinguish the target object from their identical-looking counterparts in other quadrants. In addition, the videos and objects in each quadrant are smaller in size (only half the original width and height) after this mosaic transform, which also facilitates learning to segment small objects.

We train by simulating an interactive setting, sampling 8-frame sequences and randomly selecting up to 2 frames (including the first) for corrective clicks. During training, we use ground-truth masklets and model predictions to sample prompts, with initial prompts being the ground-truth mask (50% probability), a positive click from the ground-truth mask (25%), or a bounding box input (25%).

We restrict the maximum number of masklets for each sequence of 8 frames to 3 randomly chosen ones. We reverse the temporal order with a probability of 50% to help generalization to bi-directional propagation. When we sample corrective clicks, with a small probability of 10%, we randomly sample clicks from the ground truth mask, irrespective of the model prediction, to allow additional flexibility in mask refinement.

**Fine-tuning using 16-frame sequences.** A potential shortcoming of the procedure above is that the model only sees sampled 8-frame sequences during training, which is relatively short compared to the full video length during inference. To alleviate this issue and further boost the segmentation quality on long videos, we introduce an extra fine-tuning stage where we sample 16-frame sequences on challenging videos (those videos with the highest number of edited frames, as described in .1). More specifically, we sort our masklets by number of edited frames and only consider the top 50% most edited masklets for training, for both SA-V and Internal datasets. We still keep the complete versions of the OSS datasets (DAVIS, MOSE, and YouTubeVOS) in the training mix. We fine-tune for 50k iterations (1/3 of the original schedule) using half of the original learning rate and freeze the image encoder to fit the 16-frame sequence into the 80 GB memory of A100 GPUs.

**Losses and optimization.** We supervise the model’s predictions using a linear combination of focal and dice losses for the mask prediction, mean-absolute-error (MAE) loss for the IoU prediction, and cross-entropy loss for object prediction with a ratio of 20:1:1:1 respectively. As during pre-training, for multi-mask predictions, we only supervise the mask with the lowest segmentation loss. If the ground-truth does not contain a mask for a frame, we do not supervise any of the mask outputs (but always supervise the occlusion prediction head that predicts whether there should exist a mask in the frame).

## D.3 Speed benchmarking

We conduct all benchmarking experiments on a single A100 GPU using PyTorch 2.3.1 and CUDA 12.1, under automatic mixed precision with bfloat16. We compile the image encoder with `torch.compile` for all SAM 2 models and do the same for SAM and HQ-SAM for direct comparison on the SA task (Tables 5 and 15). The FPS measurements for the SA task were conducted using a batch size of 10 images, which was found to yield the highest FPS across all three model types. For video tasks, we use a batch size of 1 following the common protocol in video segmentation.

# E Data details

## E.1 SA-V dataset details

r0.34

|  |  |
|:--:|:--:|
| ![image](images/7fb5425ab033f645d7a0c1dee9c0de3e49cf9e61d3e26e4c206f67579bbe45ec.webp) | ![image](images/3306711e997492dc22e37acc2cf3e1fc98ad6d739f2303286a1e6b950eb7368d.webp) |
| \(a\) ML only | \(b\) With Auto |

**Videos.** Resolutions range from 240p to 4K with 1,401 $\times$ 1,037 on average. Duration ranges from 4 seconds to 2.3 minutes, with an average of 13.8 seconds, totaling 4.2M frames and 196 hours.

**Dataset diversity.** As shown in Fig. 10, SA-V videos were recorded across 47 countries (Fig. 10), by diverse participants (self-reported demographics in Fig. 10). Fig. 10 shows a comparison of mask size distribution (normalized by video resolution) with DAVIS, MOSE, and YouTubeVOS. More than $88\%$ of SA-V masks have a normalized mask area less than 0.1.

**Automatic masklets.** Similar to the approach described by \[58\], automatic masklets are generated by prompting the model with regular grids. We prompt the model with a $32\times 32$ grid on the first frame, and additionally we use a $16\times 16$ grid on 4 zoomed image crops of the first frame (derived from a $2\times 2$ overlapped window) and a $4\times 4$ grid on 16 zoomed image crops of the first frame (derived from a $4\times 4$ overlapped window). We apply two post-processing steps across all frames. First, we remove tiny disconnected components with areas smaller than 200 pixels. Second, we fill in holes in segmentation masks if the area of the hole is less than 200 pixels. By combining these automatically generated masklets with manually created ones, we enhance the coverage of annotations in the SA-V dataset, as illustrated in Fig. 9.

Figure 10: Dataset distribution: (a) masklets size distribution (normalized by video resolution), (b) geographic diversity of the videos, and (c) self-reported demographics of the crowdworkers who recorded the videos.

### E.1.1 Fairness evaluation

r0.4

|          | 1-click | 3-click | mask |
|:---------|:-------:|:-------:|:----:|
| *gender* |         |         |      |
| male     |  81.9   |  95.1   | 95.9 |
| female   |  75.1   |  94.1   | 95.2 |
| *age*    |         |         |      |
| 18-26    |  77.2   |  95.0   | 95.7 |
| 26-50    |  76.7   |  94.7   | 95.8 |
| 50+      |  81.4   |  95.1   | 96.2 |

We evaluate SAM 2 for fairness across demographic groups. We collect annotations for the people category in the Ego-Exo4D \[42\] dataset, which contains self-reported demographic information supplied by the subject of the video. We employ the same annotation setup as for SA-V val and test sets and apply this to 20-second clips from the third-person (exo) videos. We evaluate SAM 2 on this data using 1-, 3-clicks, and ground-truth mask on the first frame.

Table 13 shows the comparison in $\mathcal{J}\&\mathcal{F}$ accuracy of SAM 2 for segmenting people across gender and age. At 3 clicks and with ground-truth mask prompts there is minimal discrepancy. We manually inspect 1 click predictions, and find the model frequently predicts the mask for a part instead of the person. When limiting the comparison to clips where the person is correctly segmented, the gap in 1 click shrinks substantially ($\mathcal{J}\&\mathcal{F}$ male 94.3, female 92.7), suggesting the discrepancy can be partially attributed to ambiguity in the prompt.

In Appendix H, we provide model, data and annotation cards for SA-V.

## E.2 Data engine details

### E.2.1 Annotation protocol

![](images/7a9a7572a143e60ef08b52cc591b8b18d07fcc8ebe67644ed3a0f1341b8cff37.webp)

Figure 11: Annotation guideline overview. There are 3 main annotation tasks: masklet selection, masklet tracking, and masklet verification. Each task has a different set of annotators working on it.

A diagram of the annotation protocol used in our data engine is shown in Fig. 11. The annotation task was separated into steps each carried out by a different annotator: Steps 1 and 2 focus on *object selection*, Steps 3 and 4 on *masklet tracking*, and Step 5 on *quality verification*. SAM 2 was deployed on GPU as an API and built into the annotation tool to enable interactive use.

Compared to image segmentation annotation, large-scale video segmentation annotation presents unique challenges which require innovations in the annotation task design and protocol. To improve our model’s ability to “segment anything”, it was important to focus annotation on challenging objects where SAM 2 struggled. We leveraged our online model in the loop setup to enable this, requesting annotators to use SAM 2 interactively to identify failure modes and then correct them.

We found the number of edited frames to be a proxy to the “challengingness” of an object as shown in Table 8. Therefore, we asked annotators to annotate objects that required at least 2 edited frames with SAM 2 in the loop. To focus annotation on less prominent and more challenging cases, annotators were presented with videos pre-filled with verified satisfactory *automatic* masklets and asked to find un-annotated challenging objects. We further decouple the object selection task from the annotation task: in the selection task annotators focus on choosing the challenging objects in one frame, while in the annotation task annotators are presented with a challenging target object and requested to annotate the masklet consistently throughout the video.

### E.2.2 Data engine phase comparison

The comparison of data engine phases shown in Table 1 was conducted as a controlled experiment using 169 videos and 452 masklets. We ask three subsets of annotators to annotate the same set of objects with the annotation protocol from each phase. We categorize masklets into three buckets based on the mask area in the first frame (small: 1 to $32^2$, medium: $32^2$ to $96^2$, and large: equal or greater than $96^2$). Phase 1 data is used as the quality reference, due to the high quality masks from frame-by-frame manual annotation with SAM.

# F Details on zero-shot transfer experiments

In this section, we describe further details of our zero-shot experiments (§6). Unless otherwise noted, the results reported in this section follow our default setup using Hiera-B+ image encoder with a resolution of 1024 and trained on the full combination of datasets, i.e., SAM 2 (Hiera-B+) in Table 6.

## F.1 Zero-shot video tasks

### F.1.1 Video dataset details

We evaluate SAM 2 on a diverse benchmark of 17 zero-shot datasets: EndoVis 2018 \[2\] contains medical surgery videos with robotic instruments. ESD \[55\] contains videos from a robot manipulator camera often with motion blur. LVOSv2 \[52\] is a benchmark for long-term video object segmentation. LV-VIS \[96\] contains videos from a diverse set of open-vocabulary object categories. UVO \[99\] contains videos for open-world object segmentation, and VOST \[90\] contains videos with objects undergoing large transformations such as egg broken or paper torn. PUMaVOS \[6\] contains videos with segments around object parts such as a person’s cheek. Virtual KITTI 2 \[10\] is a synthetic video dataset with driving scenes. VIPSeg \[69\] provides object segmentation in panoptic videos. Wildfires \[91\] contains wildfire videos under different conditions from the Corsican Fire Database. VISOR \[32\] contains egocentric videos in kitchen scenes with segments around hands and active objects. FBMS \[9\] provides motion segmentation over moving objects in videos. Ego-Exo4D \[42\] is a large dataset with egocentric videos around various human activities. Cityscapes \[29\] contains videos for urban driving scenes. Lindenthal Camera \[44\] contains videos in a wildlife park with segments around observed animals such as birds and mammals. HT1080WT Cells \[40\] contains microscopy videos with cell segments. Drosophila Heart \[38\] contains microscopy videos for the heart of fruit flies.

Among these 17 zero-shot video datasets above, 9 of them (EndoVis, ESD, LVOSv2, LV-VIS, UVO, VOST, PUMaVOS, Virtual KITTI 2, and VIPSeg) have dense object segments annotated for every video frame. In the remaining 8 datasets (Wildfires, VISOR, FBMS, Ego-Exo4D, Cityscapes, Lindenthal Camera, HT1080WT Cells, and Drosophila Heart), the object segments are sparsely annotated over only a subset of video frames, and we compute the metrics on those frames where the ground-truth segmentation masks are available. In most evaluations of the paper, we only evaluate zero-shot performance on the 9 densely annotated datasets, while in our semi-supervised VOS evaluation (§6.2), we evaluate on all these 17 datasets listed above.

### F.1.2 Interactive offline and online evaluation details

*Offline evaluation* involves *multiple passes* over the entire video. We start with click prompts on the first frame, segment the object throughout the entire video, and then in the next pass, we select the frame with the lowest segmentation $\mathrm{IoU}$ w.r.t. the ground-truth as the new frame for prompting. The model then segments the object again throughout the video based on *all* prompts received previously, until reaching a maximum of $N_\mathrm{frame}$ passes (with one new prompted frame in each pass).

*Online evaluation* involves only *one pass* over the entire video. We start with click prompts on the first frame and propagate the prompts across the video, pausing propagation when encountering a frame with a low-quality prediction ($\mathrm{IoU} < 0.75$ with ground-truth). We then add additional click prompts on the paused frame to correct the segment on this frame and resume the propagation *forward* until reaching another low quality frame with $\mathrm{IoU} < 0.75$. This is repeated while the number of prompted frames is less than the maximum $N_\mathrm{frame}$. Unlike the previous offline evaluation, in this setting, the new prompts only affect the frames *after* the current paused frame but not the frames before it.

In both settings, we evaluate on 9 densely annotated datasets in .1 (EndoVis, ESD, LVOSv2, LV-VIS, UVO, VOST, PUMaVOS, Virtual KITTI 2, and VIPSeg). If a video contains multiple objects to segment in its ground-truth annotations, we perform inference on each object independently. We simulate interactive video segmentation with $N_\mathrm{click}=3$ clicks per frame, assuming that the user would visually locate the object to label it (with initial clicks) or to refine the current segmentation prediction of it (with correction clicks). Specifically, when starting the first pass (where there are not any existing predictions yet), we place an initial click on the first frame at the center[^2] of the object’s ground-truth mask and then interactively add two more clicks based on the center of the error region (between the ground-truth mask and the predicted segments on the first frame). Then in subsequent passes (where there are already predicted segments), we interactively add three clicks based on the center of the error region (between the ground-truth mask and the predicted segments on the frame being prompted).

We report the average $\mathcal{J}\&\mathcal{F}$ metric over $N_\mathrm{frame}=1,\ldots,8$ interacted frames and the $\mathcal{J}\&\mathcal{F}$ metrics under different annotation time on a video based on the following assumptions:

- On each frame, it takes $T_\mathrm{loc}=1$ sec for the annotator to visually locate an object in the frame, and $T_\mathrm{click}=1.5$ sec to add each click, following Delatolas et al. \[33\].

- In *offline* mode, it takes $T_\mathrm{exam} = 30$ sec on a 300-frame video to examine the results throughout the video in each round, including finding the frame with the worst segmentation quality to add corrections (and for longer or shorter videos, this time is proportional to the video length $L$, assuming the annotator could examine the results at 10 FPS).

- In *online* mode, it takes $T_\mathrm{exam} = 30$ sec on a 300-frame video to follow the results throughout the video in total, including pausing at a frame with low quality for further corrections (and this time is proportional to the video length $L$ similar to the offline mode).

- The annotation time for an object is $\left(T_\mathrm{exam} \cdot \left(L/300\right) + T_\mathrm{loc} + T_\mathrm{click} \cdot N_\mathrm{click}\right) \cdot N_\mathrm{frame}$ in offline mode and $T_\mathrm{exam} \cdot \left(L/300\right) + \left(T_\mathrm{loc} + T_\mathrm{click} \cdot N_\mathrm{click}\right) \cdot N_\mathrm{frame}$ in online mode, where $L$ is the total frame number in the video, $N_\mathrm{frame}=1,\ldots,8$ is the number of frames annotated (i.e., the number of interactive rounds), and $N_\mathrm{click}=3$ is the number of clicks per frame.[^3]

We show per-dataset results of SAM 2 and the two baselines (SAM+XMem++ and SAM+Cutie, see their details below) for interactive offline and online evaluation in Fig. 12 and Fig. 13. SAM 2 outperforms both baselines with a notable margin on all datasets and settings.

### F.1.3 Semi-supervised VOS evaluation details

![](images/3a70467833c233d222a30369b318a5c7bc191b3abc607fe5d7fe5c39603c92f9.webp)

Figure 12: Zero-shot performance of SAM 2 vs baselines (SAM+XMem++ and SAM+Cutie) under interactive *offline* evaluation with different numbers of interacted frames, using 3 clicks per interacted frame. See .2 for details.

![](images/dc626db9f147a82747ba94ee2ddadab385493d6777adb9c86d62464a2b6ad910.webp)

Figure 13: Zero-shot performance of SAM 2 vs baselines (SAM+XMem++ and SAM+Cutie) under interactive *online* evaluation with different numbers of interacted frames, using 3 clicks per interacted frame. See .2 for details.

In §6.2, we also compare with previous video tracking methods under the semi-supervised VOS setting \[77\], where prompts (which can be foreground/background clicks, bounding boxes, or ground-truth object masks) are provided only on the first frame of the video. When using click prompts, we interactively sample either 1, 3 or 5 clicks on the first video frame, and then track the object based on these clicks. Following the click-based evaluation in prior work \[58, 87\], the initial click is placed on the object center and subsequent clicks are obtained from the center of the error region.

Similar to the interactive setting, here we also use SAM+XMem++ and SAM+Cutie as two baselines. For click or box prompts, SAM is first used to handle click or bounding box inputs, and its output mask is then used as input to XMem++ or Cutie. For mask prompts, the ground-truth object masks on the first frame are directly used as input to XMem++ and Cutie – this is the standard semi-supervised VOS setting and evaluates XMem++ and Cutie without using SAM.

In this setting, we evaluate on all 17 zero-shot video datasets in .1. If a dataset does not follow the standard VOS format, we preprocess it into a format similar to MOSE \[35\]. During processing, we ensure that all objects in each video have a valid non-empty segmentation mask on the first frame to be compatible with semi-supervised VOS evaluation. In case an object doesn’t appear in the first frame, we create a separate video for it starting from the first frame where the object appears.

We report the standard $\mathcal{J}\&\mathcal{F}$ metric \[77\] for this evaluation. If a dataset provides an official evaluation toolkit, we use it for evaluation (on the VOST dataset, we report the $\mathcal{J}$ metric instead, following its official protocol \[90\]). The results are shown in Table 4, where SAM 2 performs better than both baselines on the majority of the 17 datasets across different types of prompts.

We show per-dataset results of SAM 2 and the two baselines (SAM+XMem++ and SAM+Cutie, see their details below) for semi-supervised VOS evaluation in Fig. 14. SAM 2 outperforms both baselines on the majority of these datasets across different types of prompts.

![](images/d3d81af78ad833fd7b73b30ee8f8c54978e1534e4bb95e16b7d065627faa6942.webp)

Figure 14: Zero-shot performance on 17 video datasets of SAM 2 vs two baselines (SAM+XMem++ and SAM+Cutie) under semi-supervised VOS evaluation using different prompts (1, 3 or 5 clicks, bounding boxes, or ground-truth masks on the first video frame), with the averaged performance across datasets for each type of prompt shown in Table 4 in the main text. See .3 for details.

### F.1.4 SAM+XMem++ and SAM+Cutie baseline details

We adopt SAM+XMem++ and SAM+Cutie as two baselines for promptable video segmentation, where the click (or box) prompts are first processed by SAM to obtain an object mask, and then XMem++ / Cutie models track this SAM mask across the video to obtain the final masklet. In these two baselines, SAM can be used to provide both an *initial* object mask on the first frame, or to *correct* an existing object mask output by XMem++ or Cutie. This is used for subsequent interacted frames during interactive offline and online evaluation, where new positive and negative clicks are provided as corrections over an existing mask.

When using SAM to apply a correction over an existing mask prediction in a given frame, we follow the strategy in EVA-VOS \[33\] to first initialize SAM with the XMem++ or Cutie output mask before incorporating the new correction clicks. Specifically, we first reconstruct the XMem++ or Cutie output mask in SAM by sampling clicks from them and feeding them as inputs to SAM until the reconstructed mask in SAM reaches $\mathrm{IoU} > 0.8$ with the XMem++ or Cutie output mask. Then, to incorporate new positive and negative clicks for correction, we concatenate these additional correction clicks with the initial clicks sampled during mask construction, and feed the joint concatenated list as input into SAM to obtain the final corrected masks. We find that this strategy works better than several alternatives (such as feeding the XMem++ or Cutie output mask as a mask prompt together with new correction clicks into SAM, or taking only the correction clicks as inputs to SAM while ignoring the XMem++ or Cutie output mask).

## F.2 DAVIS interactive benchmark

We also evaluate on the DAVIS interactive benchmark \[12\], which resembles our interactive offline evaluation in §6.1, where in each round of interaction, the evaluation server would provide new annotations on frames with the worst segmentation performance. The official DAVIS eval toolkit provides scribble prompts during interactions, while other work such as CiVOS \[94\] has also extended this to cover click prompts.

Here we follow CiVOS to use positive and negative clicks as input prompts and adopt the same strategy for click sampling. We report the $\mathcal{J}\&\mathcal{F}$@60s and AUC-$\mathcal{J}\&\mathcal{F}$ metrics on this benchmark as provided by its evaluator, and compare to two baselines: MiVOS \[20\], which directly uses the provided scribbles via a scribble-to-mask module (and is also extended to click prompts in \[94\]), and CiVOS, which samples click from the provided scribbles. The results are shown in Table 14, where SAM 2 (based on click inputs) outperforms both baselines under click inputs. We note that SAM 2 often tends to segment object parts (e.g. a person’s arm) on the first click while the DAVIS dataset mainly contains whole objects (e.g. an entire person), which could penalize SAM 2’s $\mathcal{J}$&$\mathcal{F}$ performance on this benchmark.

| Method | input type | AUC-$\mathcal{J}$&$\mathcal{F}$ | $\mathcal{J}$&$\mathcal{F}$@60s |
|:---|:--:|:--:|:--:|
| MiVOS \[20\] | scribbles | 0.87 | 0.88 |
| MiVOS \[20\] | clicks | 0.75 | 0.75 |
| CiVOS \[94\] | clicks | 0.83 | 0.84 |
| **SAM 2** | clicks | **0.86** | **0.90** |

Table 14: Performance of SAM 2 and other models on the DAVIS interactive benchmark. For SAM 2, we use clicks as inputs following the click sampling strategy from CiVOS \[94\]. See for details (: performance reported in \[94\]).

## F.3 Zero-shot image tasks

### F.3.1 Dataset details

For the interactive segmentation task, we evaluated SAM 2 on a comprehensive suite of 37 datasets. This suite includes the 23 datasets previously used by SAM for zero-shot evaluation. For completeness, we list the 23 datasets: LVIS \[43\], ADE20K \[120\], Hypersim \[83\], Cityscapes \[29\], BBBC038v1 \[14\], DOORS \[79\], DRAM \[28\], EgoHOS \[118\], GTEA \[37, 63\], iShape \[108\], NDD20 \[92\], NDISPark \[25, 26\], OVIS \[80\], PPDLS \[70\], Plittersdorf \[45\], STREETS \[86\], TimberSeg \[39\], TrashCan \[50\], VISOR \[32, 30\], WoodScape \[113\], PIDRay \[95\], ZeroWaste-f \[5\], and IBD \[15\]. For more detailed information about these datasets, we refer the reader to Kirillov et al. \[58\]. In addition to these 23 datasets, we evaluated on frames sampled from 14 video datasets to assess SAM 2’s performance on images from the video domain. The video datasets used are listed as follows: Lindenthal Camera Traps (LCT) \[44\], VOST \[90\], LV-VIS \[96\], FBMS \[9\], Virtual KITTI 2 \[10\], Corsican Fire Database (CFD) \[91\], VIPSeg \[69\], Drosophila Heart OCM (DH OCM) \[38\], EndoVis 2018 \[2\], ESD \[55\], UVO \[99\], Ego-Exo4d \[42\], LVOSv2 \[52\], and HT1080WT \[40\]. Table 16 has a more detailed description of these datasets. (Some of these datasets are obtained from the same data source as the zero-shot video datasets in .1.)

### F.3.2 Detailed zero-shot experiments

In this section, we include a more detailed version of the experiments in §6.3. We compare SAM 2 to SAM and HQ-SAM with different model sizes in Table 15. The main metrics we use for evaluation are the 1- and 5-click mIoU and we categorize the results by the dataset domain.

Table 15 first shows a comparison of the models trained only on images (for the SA task) with different image encoder sizes on both the SA-23 benchmark as well as the 14 newly introduced video datasets. SAM 2 (Hiera-B+) trained only on SA-1B outperforms SAM (ViT-H) on 1-click accuracy, and both SAM (ViT-H) and HQ-SAM (ViT-H) on 5-click accuracy while being 6x faster. SAM 2 (Hiera-L) further improves the 1-click accuracy by 1 point on average, but trading off speed. Despite being slower than Hiera-B+, it is still 3.4x faster than SAM (ViT-H) and 1.5x faster than SAM (ViT-B).

The last two rows in Table 15 illustrate the benefits of training with our mix of image and video data, which boosts the average accuracy to 61.4% across the 23 datasets with the Hirea-B+ image encoder. Additionally, we observe substantial improvements on the video benchmarks of SA-23 as well as the 14 newly introduced video datasets. We note that we do not scale beyond Hiera-L, but expect better performance for a larger model.

|  |  | 1 (5) click mIoU |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-6 Model | Data | SA-23 All | SA-23 Image | SA-23 Video | 14 new Video | FPS |
| SAM (ViT-B) | SA-1B | 55.9 (80.9) | 57.4 (81.3) | 54.0 (80.4) | 54.5 (82.6) | 76.7 |
| SAM (ViT-H) | SA-1B | 58.1 (81.3) | 60.8 (82.1) | 54.5 (80.3) | 59.1 (83.4) | 21.7 |
| HQ-SAM (ViT-B) | HQSEG-44k | 53.9 (72.1) | 56.3 (73.9) | 50.7 (69.9) | 54.5 (75.0) | 73.5 |
| HQ-SAM (ViT-H) | HQSEG-44k | 59.1 (79.8) | 61.8 (80.5) | 55.7 (78.9) | 58.9 (81.6) | 21.4 |
| **SAM 2** (Hiera-B+) | SA-1B | 58.9 (81.7) | 60.8 (82.1) | 56.4 (81.2) | 56.6 (83.7) | **130.1** |
| **SAM 2** (Hiera-L) | SA-1B | 60.0 (81.8) | 62.0 (82.2) | 57.4 (81.2) | 58.5 (83.8) | 61.4 |
| **SAM 2** (Hiera-B+) | our mix | 61.9 **(83.5)** | 63.3 **(83.8)** | 60.1 **(83.2)** | 69.6 **(85.8)** | **130.1** |
| **SAM 2** (Hiera-L) | our mix | **63.6** **(83.5)** | **64.7** (83.7) | **62.2** **(83.2)** | **71.1** (85.7) | 61.4 |

Table 15: Zero-shot performance on the Segment Anything (SA) task across a suite of 37 datasets. The table shows the average 1- and 5- click mIoU of SAM 2 compared to two baselines, categorized by dataset domain. We report the average metrics on the 23 datasets used by SAM for zero-shot evaluation, as well as the average across 14 newly introduced zero-shot video benchmarks.

![](images/bb60b25f5cb64ae6989d301bee494e122cd354269cdcb2681d6d6a8015a6db27.webp)

Figure 16: Comparison between our baseline (Cutie-base+, top row) and our model (SAM 2, bottom row) when prompted with a mask in the first frame.

A breakdown of the accuracy across datasets is presented in Fig. 15, where the per-dataset delta in 1-click mIoU relative to SAM is color-coded to indicate the data type (image or video). Notably, SAM 2 (Hiera-B+) surpasses SAM on 29 datasets[^4] by up to 53.9 mIoU, despite using a smaller Hiera-B+ image encoder.

L3.5cm r \| l \| L7cm\| l \| L3.2cm \| l l l l dataset & abbreviation, & link & video, type & description & annotation, type & source split & \# videos , sampled & \# masklets , sampled & \# frames , sampled & \# masks , sampled\
LV-VIS \[96\] & [LV-VIS](https://github.com/haochenheheda/LVVIS) & Open Vocabulary & Large scale open vocabulary video instance segmentation & Dense & Validation & 690 & 2536 & 15,604 & 54,077\
A Drosophila heart optical coherence microscopy database for automatic video segmentation \[38\] & [DH OCM](https://springernature.figshare.com/collections/A_Drosophila_heart_optical_coherence_microscopy_database_for_automatic_video_segmentation/6448813/1) & Microscopy; heart & Segmentation of a fruit fly heart in optical coherence microscopy videos& Sparse & All & 213 & 213 & 608,000 & 607,158\
Video Object Segmentation under Transformations \[90\] & [VOST](https://www.vostdataset.org/) & Deformation & Video object segmentation with emphasis on shape transformations & Dense & Validation & 635 & 882 & 67,004 & 89,722\
Cityscapes-VPS  \[29, 57\] & [Cityscapes-VPS](https://github.com/mcahny/vps) & Driving & Panoptic segmentation for Cityscapes driving dataset & Sparse & Validation Instance & 209 & 1372 & 4,259 & 4,579\
Corsican Fire Database \[91\] & [CFD](https://cfdb.univ-corse.fr/index.php) & Wildfire & Segmentation of wildfires & Sparse & All & 5 & 5 & 541 & 541\
Partial and Unusual Masks for Video Object Segmentation \[6\] & [PUMaVOS](https://max810.github.io/xmem2-project-page/#pumavos-dataset) & Parts & Video object segmentation with a focus on parts and practical use cases & Dense & All & 24 & 26 & 21,187 & 21,485\
EPIC-KITCHENS VISOR \[32\] & [VISOR](https://epic-kitchens.github.io/VISOR/) & Egocentric & Video object segmentation benchmark containing egocentric videos of cooking with an emphasis on segmenting active objects. & Sparse & Validation & 921 & 921 & 736,030 & 4,426\
HT1080WT cells embedded in 3D collagen type I matrices \[40\] & [HT1080WT](https://zenodo.org/records/5777994) & Microscopy; cells & Timelapse videos of HT1080WT cell movement & Sparse & All &60 & 150 & 1,010 & 2,694\
Freiburg-Berkeley Motion Segmentation Dataset \[9\] & [FBMS](https://lmb.informatik.uni-freiburg.de/resources/datasets/) & Moving Object & Precise segmentation of moving objects & Sparse & All & 45 & 70 & 9734 & 755\
Virtual KITTI 2  \[10\] & [Virtual KITTI 2](https://europe.naverlabs.com/research-old2/computer-vision/proxy-virtual-worlds-vkitti-2/) & Synthetic; Driving& Synthetic driving videos generated by a game engine that recreate real world KITTI videos. & Dense & All from video angle `Camera_0` & 996 & 1,638 & 109,368 & 162,708\
EndoVis 2018 \[2\] & [EndoVis 2018](https://zenodo.org/records/10527017) & Endoscopic video; surgery& Segmentation of medical tools in endoscopic videos & Dense & All & 15 & 29 & 2,325 & 4,314\
Lindenthal Camera Traps \[44\] & [LCT](https://lila.science/datasets/lindenthal-camera-traps/) & Stereo& Wildlife videos captured using stereo cameras. & Sparse & All & 12 & 12 & 4,012 & 412\
LVOSv2 \[52\] & [LVOSv2](https://lingyihongfd.github.io/lvos.github.io/) & Long videos& Long-term video object segmentation benchmark, on average 1.14 minutes & Dense & Validation & 136 & 225 & 64,523 & 91,510\
UVO \[99\] & [UVO](https://sites.google.com/view/unidentified-video-object) & Open World & Open World instance segmentation of all objects in a video & Dense & Validation & 54 & 311 & 4,860 & 26,747\
EgoExo4d \[42\] & [EgoExo4d](https://ego-exo4d-data.org/) & Egocentric & Egocentric videos of participants completing skilled activities. & Sparse & Validation videos on egocentric cameras & 1185 & 1185 & 327,080 & 9,035\
VIPSeg \[69\] & [VIPSeg](https://github.com/vipseg-dataset/vipseg-dataset) & Panoptic & Large scale and real world scenarios for video panoptic segmentation & Dense & Validation & 152 & 1,457 & 3,416 & 30,408\
Event-based Segmentation Dataset \[55\] & [ESD](https://figshare.com/s/94e5607718545aeb9a4e) & Clutter & Tabletop object segmentation in an indoor cluttered environment & Dense & All & 135 & 814 & 13,325 & 78,243\

![](images/d20a8e45806fc9ecff7aa459a7492945c78e0e520ea626f020a1871f1da19216.webp)

Figure 17: Examples from SAM 2 zero-shot video benchmark suite.

# G Details on comparison to state-of-the-art in semi-supervised VOS

We provide additional details on the comparison to the previous state-of-the-art in semi-supervised VOS (§7). We include results from SAM 2 trained only on SA-1B, SA-V and Internal data, for different encoder sizes.

**Qualitative comparison:** In Fig. 16, we show a comparison between our baseline (Cutie-base+, top row) and our model (SAM 2, bottom row) when prompted with a mask in the first frame. While the mask prompt in the first frame only covers the shirt of the person, the masklet predicted by the baseline wrongfully propagates to the whole person. Our model, however, is able to restrict the masklet to the target object.

**Quantitative comparison:** In Table 17, we compare the performance of our model to previous approaches on additional semi-supervised VOS metrics. SAM 2 outperforms prior work on all evaluated benchmarks, in all metrics. Note that unlike these previous approaches, SAM 2 is not specialized in the semi-supervised VOS task but is capable of more general promptable segmentation. SAM 2 is also not restricted to a specific set of object classes. The performance of our model on the SA-V benchmark (Table 17a) demonstrates its capability to segment anything in a video.

benchmark.  \]

|                   |                            |               |               |
|:-----------------:|:--------------------------:|:-------------:|:-------------:|
|                   |          LVOS val          |               |               |
|      Method       | $\mathcal{J}\&\mathcal{F}$ | $\mathcal{J}$ | $\mathcal{F}$ |
|    DEVA \[22\]    |            55.9            |     51.1      |     60.7      |
|  DDMemory \[51\]  |            60.7            |     55.0      |     66.3      |
| Cutie-base \[21\] |            66.0            |     61.3      |     70.6      |
| SAM 2 (Hiera-B+)  |        <u>78.0</u>         |  <u>73.2</u>  |  <u>82.7</u>  |
|  SAM 2 (Hiera-L)  |        <u>78.0</u>         |  <u>73.2</u>  |  <u>82.7</u>  |
|  SAM 2 (Hiera-T)  |            77.5            |     73.0      |     82.1      |
|  SAM 2 (Hiera-S)  |            77.3            |     72.3      |     82.2      |
| SAM 2 (Hiera-B+)  |            77.7            |     73.1      |     82.4      |
|  SAM 2 (Hiera-L)  |          **80.1**          |   **75.4**    |   **84.9**    |

     benchmark. We report the performance of prior works as evaluated by the LVOSv2 authors.  \]

|  |  |  |  |  |  |
|:--:|:--:|:--:|:--:|:--:|:--:|
|  | LVOSv2 val |  |  |  |  |
| Method | $\mathcal{J}\&\mathcal{F}$ | $\mathcal{J}_s$ | $\mathcal{F}_s$ | $\mathcal{J}_u$ | $\mathcal{F}_u$ |
| STCN \[19\] | 60.6 | 57.2 | 64.0 | 57.5 | 63.8 |
| RDE \[61\] | 62.2 | 56.7 | 64.1 | 60.8 | 67.2 |
| SwinB-DeAOT-L \[109\] | 63.9 | 61.5 | 69.0 | 58.4 | 66.6 |
| XMem \[18\] | 64.5 | 62.6 | 69.1 | 60.6 | 65.6 |
| SAM 2 (Hiera-B+) | 78.7 | 80.6 | 87.2 | 69.0 | 77.8 |
| SAM 2 (Hiera-L) | <u>79.6</u> | <u>81.0</u> | <u>87.4</u> | <u>70.4</u> | <u>79.8</u> |
| SAM 2 (Hiera-T) | 77.3 | 79.9 | 86.9 | 67.1 | 75.4 |
| SAM 2 (Hiera-S) | 78.3 | 79.2 | 85.9 | 69.0 | 79.0 |
| SAM 2 (Hiera-B+) | 78.2 | 80.5 | 87.2 | 68.1 | 76.9 |
| SAM 2 (Hiera-L) | **80.6** | **81.7** | **88.2** | **71.4** | **81.0** |

# H Model, data and annotation cards

## H.1 Model card

|  |  |
|---:|:---|
| **<u>Model Overview</u>** |  |
| Name | SAM 2 (Segment Anything Model 2) |
| Version | 1.0 |
| Date | 2024 |
| Organization | Meta FAIR |
| Mode type | Promptable segmentation model |
| Architecture | See Section 4 |
| Repository | <https://github.com/facebookresearch/sam2> |
| License | Apache 2.0 |
|  |  |
| **<u>Intended Use</u>** |  |
| Primary intended users | SAM 2 was designed as a unified model for promptable video and image segmentation tasks. The model was primarily developed for research use cases. SAM 2 is released under an Apache 2.0 license. |
| Out-of-scope use cases | See Ethical considerations and license for restrictions. |
| Caveats and recommendations | See Appendix C for limitations. |
|  |  |
| **<u>Relevant Factors</u>** |  |
| Groups | SAM 2 is class agnostic and was designed for promptable image and video segmentation. It can segment and track any object. |
| Instrumentation and environment | SAM 2 was evaluated across a variety of types of video and image data. The video benchmark suite included domains such as *driving data, microscopy, egocentric video, robotic surgery*. See Table 16 for descriptions of the benchmarks and Figure 17 for example frames. SAM 2 was evaluated on the same suite of image benchmarks as \[58\], which covers domains including *underwater images, paintings, fish-eye images*. |
|  |  |
| **<u>Metrics</u>** |  |
|  | We evaluate the performance of SAM 2 using the following metrics: *$\mathcal{J}\&\mathcal{F}$*: We evaluate performance using $\mathcal{J}\&\mathcal{F}$\[77\] for the promptable video segmentation and semi-supervised VOS tasks. *$\mathcal{G}$*: We use $\mathcal{G}$for evaluation on YTVOS 2019 for the semi-supervised VOS task. *mIoU*: We evaluate performance using mIoU for the promptable image segmentation task. |
|  |  |
| **<u>Evaluation Data</u>** |  |
| Data sources | See Appendix F |
|  |  |
| **<u>Training Data</u>** |  |
| Data source | SAM 2 was trained on the SA-V dataset alongside internally available licensed video data. See Section 5 of the main text for more details and Appendix H.2 for the SA-V dataset data card. |
|  |  |
| **<u>Ethical Considerations</u>** |  |
| Data | See Section 5 for more details about the SAM 2 training data. In Section E.1 we show a geographic distribution of the videos and demographic distribution of the crowdworkers who collected the videos in the SA-V dataset. |
| Cost and impact of compute | The released SAM 2 was trained on 256 A100 GPUs for 108 hours. This corresponds to 12165.12 kWH and an estimated emissions of 3.89 metric tons of CO2e \[75, 59\]. The emissions from training the released SAM 2 are equivalent to $\scriptstyle\sim$10k miles driven by an average gasoline-powered passenger vehicle \[1\]. |
| Risks and harms | In Section E.1.1 of the main text we analyze SAM 2 performance on people across demographic groups. When using SAM 2 in new settings, we suggest that researchers perform their own fairness evaluation for SAM 2 specific to their use case. |
| Use cases | We implore users to use their best judgement. |

## H.2 Dataset card for SA-V dataset

**Motivation**

1.  The dataset was designed for the PVS task. The contributions of our dataset to the vision community are: (1) The dataset, composed of 50.9K videos and 642.6K masklets, is the largest video segmentation dataset publicly available today (see 5.2 for comparisons to current VOS datasets) (2) The dataset is available under a Creative Commons Attribution 4.0 International Public License at `https://ai.meta.com/datasets/segment-anything-video/`, (3) The data is a more geographically diverse, publicly available, video segmentation dataset than its predecessors.

2.  The dataset was created by Meta FAIR. The underlying videos were collected via a contracted third party company.

3.  The dataset was funded by Meta FAIR.

4.  No.

**Composition**

1.  All of the instances in the dataset are videos. Subject matter diversity was encouraged and no specific themes were applied during video collection. Common themes of the video include: locations, objects, scenes. All the videos are distinct, however there are some sets of videos that were taken of the same subject matter.

2.  There are 50.9K videos.

3.  While the dataset contains all possible instances, reviewers were advised to refuse to annotate content containing explicit imagery.

4.  Each instance is a video.

5.  Each video is annotated with masklets that track objects throughout the video. There are no categories or text associated with the masklets. The data was annotated at 6 FPS. There are an average of 3.8 manual masklets, and 8.9 auto masklets per video, and there are 642.6K masklets in total.

6.  No.

7.  No.

8.  For manual masklets, human errors may exist; for example, annotators may miss a frame to check or fix when needed. For auto masklets, as SAM 2 is used to generates them, model errors such as inconsistencies in the masklets may exist.

9.  The dataset is self contained.

10. No.

11. We have three safety measures to prevent objectionable content: (1) The video collecting crowdworkers were provided instructions to not record videos that might contain objectionable content (e.g., graphic, nudity, or inappropriate content). (2) The expert annotators who annotated the videos were provided instructions to flag and reject videos if objectionable content was present. (3) reports about video(s) in the dataset can be submitted to `segment-anything@meta.com`.

12. The dataset does not identify any subpopulations of the people in the videos. The demographics of the crowdworkers who collected the videos in the dataset are presented in 5.2.

13. Videos were subjected to a face blurring model. Reports about videos in the dataset can be submitted to `segment-anything@meta.com`.

14. The dataset is not focused on data that may be considered sensitive. Reports about videos in the dataset can be submitted to `segment-anything@meta.com`.

15. No.

**Collection Process**

1.  The released masklets associated with each video were collected using two methods. (1) SAM 2 assisted manual annotation (2) automatically generated by SAM 2 and verified by annotators.

2.  The videos in the dataset were collected via a contracted third-party vendor. They are videos taken by crowdworkers with unknown equipment.

3.  N/A.

4.  \(1\) The videos in the dataset were collected via a contracted third-party vendor. They are videos taken by crowdworkers who were compensated with an hourly wage set by the vendor. (2) The manually collected masklets in the dataset were collected by annotators via another third-party vendor. Annotators were compensated with an hourly wage set by the vendor.

5.  The videos were filmed between November 2023 and March 2024. The masklet annotations were collected between April 2024 and July 2024.

6.  The project underwent an internal review process.

7.  We contracted with third-party vendors to collect the videos and to generate or review annotations.

8.  The videos were collected by crowdworkers via a contracted third-party vendor. The crowdworkers agreed to consent forms.

9.  The videos were collected via a contracted third-party who provided appropriate representations regarding the collection of any notices and consents as required from individuals.

10. Pursuant to the contract, the contracted third-party collected consents and provided opportunity for consent revocation.

11. See detail in E.1.1.

12. No.

**Preprocessing / Cleaning / Labeling**

1.  The videos were re-sampled to 24 fps and converted to mp4 format.

2.  No.

**Uses**

1.  The dataset has been used to train and evaluate SAM 2.

2.  The data could be used for VOS, iVOS, or PVS tasks. If frames are sampled from the videos, the dataset can be used for the image segmentation task.

3.  We have an analysis of the geography and crowdworker demographic of our dataset in 5.2. While we believe our dataset to be more representative on these factors than most of the publicly existing datasets of its kind at this time, we acknowledge that we do not have parity across all geographic and demographic groups, and we encourage users of the dataset to be mindful of any potential biases models may learn using this dataset.

4.  No. Full terms of use for the dataset can be found at `https://ai.meta.com/datasets/segment-anything-video-downloads/`.

5.  No.

**Distribution**

1.  The dataset will be available under the permissive Creative Commons Attribution 4.0 International Public License.

2.  The dataset is available at `https://ai.meta.com/datasets/segment-anything-video/`.

3.  The dataset will be distributed in July 2024.

4.  Yes, the dataset will be available under the Creative Commons Attribution 4.0 International Public License. The license agreement and terms of use for the dataset can be found at `https://ai.meta.com/datasets/segment-anything-video-downloads/`. Users must agree to the terms of use before downloading or using the dataset.

5.  Full terms of use and restrictions on use of the SA-V dataset can be found at `https://ai.meta.com/datasets/segment-anything-video-downloads/`.

6.  The license and restrictions on use of the SA-V dataset can be found at `https://ai.meta.com/datasets/segment-anything-video-downloads/`.

7.  No.

**Maintenance**

1.  The dataset will be hosted at `https://ai.meta.com/datasets/segment-anything-video/` and maintained by Meta FAIR.

2.  Please email `segment-anything@meta.com`.

3.  No.

4.  Updates may be made pursuant to inbound received at `segment-anything@meta.com`.

5.  There are no limits on data retention.

6.  No. If updates are made to the dataset, previous versions will not continue to be hosted.

7.  We encourage further annotations for SA-V, but these will not be validated/verified or supported/hosted/maintained by Meta.

8.  No.

## H.3 Data annotation card

**Task Formulation**

1.  Selecting objects to mask and track in a video is inherently a subjective task, and annotators might differ in their decision to mask objects.

2.  We assume our annotators understand the PVS task and are well trained on video related tasks. Our annotators worked full time on our annotation task. This made it possible to train the annotators by sharing feedback on a regular basis.

3.  \(1\) The task instructions included visual examples (images and videos) to provide clarity. (2) Annotators were well trained before working on production queues. (3) The research team shared feedback daily and met with the annotators weekly for Q&A sessions.

4.  Annotators were informed to reject objectionable videos.

5.  See detail in 11 for annotation instructions.

**Selecting Annotations**

1.  We chose to work with annotators with previous video annotation experience.

2.  No.

3.  For masklet annotations, sociodemographic characteristics were not used to select the annotators. For video collection, we emphasized the importance of diversity among the crowdworkers to our third-party vendor. While it was not a strict requirement, we encouraged the inclusion of a diverse group of crowdworkers to enrich the data collection process with a wide range of perspectives. This approach aimed to naturally incorporate diversity without imposing strict selection based on sociodemographic factors.

4.  Aggregated socio-demographic statistics about the crowdworkers who collected the videos are presented in 5.2.

5.  The SA-V dataset is a geographically diverse, publicly available, video segmentation dataset, as discussed in 5.2. In addition, we analyze the responsible AI axes of a model trained on the dataset, as discussed in E.1.1.

**Platform and Infrastructure Choices**

1.  We used an internal annotation platform.

2.  The research team shared feedback daily and met with the annotators weekly to align on the task instructions and expectations and to hold Q&A sessions. Outside of those sessions, annotators had access to a spreadsheet and chat group to facilitate communication with the research team.

3.  \(1\) The video collecting crowdworkers were compensated with an hourly wage set by the vendor. (2) Annotators were compensated with an hourly wage set by the vendor.

**Dataset Analysis and Evaluation**

1.  Annotators were required to follow a training before moving to production queues. Annotators followed a 2-day training session led by the vendor and then were asked to annotate jobs from a training queue. Annotators were able to move from training to production after the vendor Q&A team or the research team reviewed their work and assessed quality. On average, annotators spent 1 - 2 weeks in training before moving to production. Similarly, the vendor and research team Q&A manually reviewed the production queues’ annotations daily, sharing feedback daily.

2.  The disagreement patterns were shared daily and weekly during feedback and Q&A sessions.

3.  The final labels are after data cleaning and post processing from the individual annotator responses.

**Dataset Release and Maintenance**

1.  No.

2.  No.

3.  The SA-V dataset is released under a permissive CC by 4.0 license.

4.  No.

5.  No.

## References

[1] United States Environmental Protection Agency. Greenhouse gas equivalencies calculator. <https://www.epa.gov/energy/greenhouse-gas-equivalencies-calculator>, 2022.

[2] Max Allan, Satoshi Kondo, Sebastian Bodenstedt, Stefan Leger, Rahim Kadkhodamohammadi, Imanol Luengo, Felix Fuentes, Evangello Flouty, Ahmed Mohammed, Marius Pedersen, et al. robotic scene segmentation challenge. *arXiv preprint arXiv:2001.11190*, 2020.

[3] Ali Athar, Jonathon Luiten, Paul Voigtlaender, Tarasha Khurana, Achal Dave, Bastian Leibe, and Deva Ramanan. Burst: A benchmark for unifying object recognition, segmentation and tracking in video. *WACV*, pp. 1674–1683, 2022.

[4] Xue Bai and Guillermo Sapiro. A geodesic framework for fast interactive image and video segmentation and matting. In *ICCV*, 2007.

[5] Dina Bashkirova, Mohamed Abdelfattah, Ziliang Zhu, James Akl, Fadi Alladkani, Ping Hu, Vitaly Ablavsky, Berk Calli, Sarah Adel Bargal, and Kate Saenko. dataset: Towards deformable object segmentation in cluttered scenes. *CVPR*, 2022.

[6] Maksym Bekuzarov, Ariana Bermudez, Joon-Young Lee, and Hao Li. Xmem++: Production-level video segmentation from few annotated frames. In *ICCV*, pp. 635–644, 2023.

[7] Goutam Bhat, Felix Järemo Lawin, Martin Danelljan, Andreas Robinson, Michael Felsberg, Luc Van Gool, and Radu Timofte. Learning what to learn for video object segmentation. *ECCV*, abs/2003.11540, 2020.

[8] Daniel Bolya, Chaitanya Ryali, Judy Hoffman, and Christoph Feichtenhofer. Window attention is bugged: How not to interpolate position embeddings. *ICLR*, 2023.

[9] T Brox, J Malik, and P Ochs. Freiburg-berkeley motion segmentation dataset (fbms-59). In *ECCV*, volume 1, pp.  9, 2010.

[10] Yohann Cabon, Naila Murray, and Martin Humenberger. Virtual KITTI 2. *arXiv preprint arXiv:2001.10773*, 2020.

[11] Sergi Caelles, Kevis-Kokitsi Maninis, Jordi Pont-Tuset, Laura Leal-Taixé, Daniel Cremers, and Luc Van Gool. One-shot video object segmentation. *CVPR*, pp. 5320–5329, 2016.

[12] Sergi Caelles, Alberto Montes, Kevis-Kokitsi Maninis, Yuhua Chen, Luc Van Gool, Federico Perazzi, and Jordi Pont-Tuset. The 2018 davis challenge on video object segmentation. *arXiv preprint arXiv:1803.00557*, 2018.

[13] Sergi Caelles, Jordi Pont-Tuset, Federico Perazzi, Alberto Montes, Kevis-Kokitsi Maninis, and Luc Van Gool. The 2019 davis challenge on vos: Unsupervised multi-object segmentation. *arXiv preprint arXiv:1905.00737*, 2019.

[14] Juan C. Caicedo, Allen Goodman, Kyle W. Karhohs, Beth A. Cimini, Jeanelle Ackerman, Marzieh Haghighi, CherKeng Heng, Tim Becker, Minh Doan, Claire McQuin, Mohammad Rohban, Shantanu Singh, and Anne E. Carpenter. Nucleus segmentation across imaging experiments: the 2018 data science bowl. *Nature Methods*, 2019.

[15] Jiazhou Chen, Yanghui Xu, Shufang Lu, Ronghua Liang, and Liangliang Nan. instance segmentation of MVS buildings. *IEEE Transactions on Geoscience and Remote Sensing*, 2022.

[16] Keyan Chen, Chenyang Liu, Hao Chen, Haotian Zhang, Wenyuan Li, Zhengxia Zou, and Zhenwei Shi. Rsprompter: Learning to prompt for remote sensing instance segmentation based on visual foundation model. *IEEE Transactions on Geoscience and Remote Sensing*, 2024.

[17] Yuhua Chen, Jordi Pont-Tuset, Alberto Montes, and Luc Van Gool. Blazingly fast video object segmentation with pixel-wise metric learning. *CVPR*, pp. 1189–1198, 2018.

[18] Ho Kei Cheng and Alexander G Schwing. Xmem: Long-term video object segmentation with an atkinson-shiffrin memory model. In *ECCV*, pp. 640–658. Springer, 2022.

[19] Ho Kei Cheng, Yu-Wing Tai, and Chi-Keung Tang. Rethinking space-time networks with improved memory coverage for efficient video object segmentation. In *NeurIPS*, 2021.

[20] Ho Kei Cheng, Yu-Wing Tai, and Chi-Keung Tang. Modular interactive video object segmentation: Interaction-to-mask, propagation and difference-aware fusion. In *CVPR*, 2021.

[21] Ho Kei Cheng, Seoung Wug Oh, Brian Price, Joon-Young Lee, and Alexander Schwing. Putting the object back into video object segmentation. In *arXiv*, 2023.

[22] Ho Kei Cheng, Seoung Wug Oh, Brian L. Price, Alexander Schwing, and Joon-Young Lee. Tracking anything with decoupled video segmentation. *ICCV*, pp. 1316–1326, 2023.

[23] Yangming Cheng, Liulei Li, Yuanyou Xu, Xiaodi Li, Zongxin Yang, Wenguan Wang, and Yi Yang. Segment and track anything. *arXiv preprint arXiv:2305.06558*, 2023.

[24] Kyunghyun Cho, Bart van Merrienboer, Caglar Gulcehre, Dzmitry Bahdanau, Fethi Bougares, Holger Schwenk, and Yoshua Bengio. Learning phrase representations using rnn encoder-decoder for statistical machine translation, 2014. cite arxiv:1406.1078Comment: EMNLP 2014.

[25] Luca Ciampi, Carlos Santiago, Joao Costeira, Claudio Gennaro, and Giuseppe Amato. Domain adaptation for traffic density estimation. *International Joint Conference on Computer Vision, Imaging and Computer Graphics Theory and Applications*, 2021.

[26] Luca Ciampi, Carlos Santiago, Joao Costeira, Claudio Gennaro, and Giuseppe Amato. Night and day instance segmented park (NDISPark) dataset: a collection of images taken by day and by night for vehicle detection, segmentation and counting in parking areas. *Zenodo*, 2022.

[27] Kevin Clark, Minh-Thang Luong, Quoc V Le, and Christopher D Manning. : Pre-training text encoders as discriminators rather than generators. In *ICLR*, 2020.

[28] Nadav Cohen, Yael Newman, and Ariel Shamir. Semantic segmentation in art paintings. *Computer Graphics Forum*, 2022.

[29] Marius Cordts, Mohamed Omran, Sebastian Ramos, Timo Rehfeld, Markus Enzweiler, Rodrigo Benenson, Uwe Franke, Stefan Roth, and Bernt Schiele. The cityscapes dataset for semantic urban scene understanding. In *CVPR*, pp. 3213–3223, 2016.

[30] Dima Damen, Hazel Doughty, Giovanni Maria Farinella, Antonino Furnari, Jian Ma, Evangelos Kazakos, Davide Moltisanti, Jonathan Munro, Toby Perrett, Will Price, and Michael Wray. Rescaling egocentric vision: Collection, pipeline and challenges for EPIC-KITCHENS-100. *IJCV*, 2022.

[31] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. *arXiv preprint arXiv:2307.08691*, 2023.

[32] Ahmad Darkhalil, Dandan Shan, Bin Zhu, Jian Ma, Amlan Kar, Richard Higgins, Sanja Fidler, David Fouhey, and Dima Damen. Epic-kitchens visor benchmark: Video segmentations and object relations. *NeurIPS*, 35: 13745–13758, 2022.

[33] Thanos Delatolas, Vicky Kalogeiton, and Dim P Papadopoulos. Learning the what and how of annotation in video object segmentation. In *WACV*, pp. 6951–6961, 2024.

[34] Ruining Deng, Can Cui, Quan Liu, Tianyuan Yao, Lucas W Remedios, Shunxing Bao, Bennett A Landman, Lee E Wheless, Lori A Coburn, Keith T Wilson, et al. Segment anything model (sam) for digital pathology: Assess zero-shot segmentation on whole slide imaging. *arXiv preprint arXiv:2304.04155*, 2023.

[35] Henghui Ding, Chang Liu, Shuting He, Xudong Jiang, Philip H. S. Torr, and Song Bai. Mose: A new dataset for video object segmentation in complex scenes. *ICCV*, pp. 20167–20177, 2023.

[36] Qingnan Fan, Fan Zhong, Dani Lischinski, Daniel Cohen-Or, and Baoquan Chen. Jumpcut: non-successive mask transfer and interpolation for video cutout. *ACM Transactions on Graphics*, 2015.

[37] Alireza Fathi, Xiaofeng Ren, and James M. Rehg. Learning to recognize objects in egocentric activities. *CVPR*, 2011.

[38] Matthew Fishman, Abigail Matt, Fei Wang, Elena Gracheva, Jiantao Zhu, Xiangping Ouyang, Andrey Komarov, Yuxuan Wang, Hongwu Liang, and Chao Zhou. A drosophila heart optical coherence microscopy dataset for automatic video segmentation. *Scientific Data*, 10 (1): 886, 2023.

[39] Jean-Michel Fortin, Olivier Gamache, Vincent Grondin, François Pomerleau, and Philippe Giguère. Instance segmentation for autonomous log grasping in forestry operations. *IROS*, 2022.

[40] Estibaliz Gómez-de Mariscal, Hasini Jayatilaka, Özgün Çiçek, Thomas Brox, Denis Wirtz, and Arrate Muñoz-Barrutia. Search for temporal cell segmentation robustness in phase-contrast microscopy videos. *arXiv preprint arXiv:2112.08817*, 2021.

[41] Raghav Goyal, Wan-Cyuan Fan, Mennatullah Siam, and Leonid Sigal. Tam-vt: Transformation-aware multi-scale video transformer for segmentation and tracking. *arXiv preprint arXiv:2312.08514*, 2023.

[42] Kristen Grauman, Andrew Westbury, Lorenzo Torresani, Kris Kitani, Jitendra Malik, Triantafyllos Afouras, Kumar Ashutosh, Vijay Baiyya, Siddhant Bansal, Bikram Boote, et al. Ego-exo4d: Understanding skilled human activity from first-and third-person perspectives. *arXiv preprint arXiv:2311.18259*, 2023.

[43] Agrim Gupta, Piotr Dollar, and Ross Girshick. : A dataset for large vocabulary instance segmentation. *CVPR*, 2019.

[44] Timm Haucke and Volker Steinhage. Exploiting depth information for wildlife monitoring. *arXiv preprint arXiv:2102.05607*, 2021.

[45] Timm Haucke, Hjalmar S. Kühl, and Volker Steinhage. : Introducing depth in visual wildlife monitoring using stereo vision. *Sensors*, 2022.

[46] Kaiming He, Xinlei Chen, Saining Xie, Yanghao Li, Piotr Dollár, and Ross Girshick. Masked autoencoders are scalable vision learners. In *CVPR*, 2022.

[47] Byeongho Heo, Song Park, Dongyoon Han, and Sangdoo Yun. Rotary position embedding for vision transformer. *arXiv preprint arXiv:2403.13298*, 2024.

[48] Yuk Heo, Yeong Jun Koh, and Chang-Su Kim. Interactive video object segmentation using global and local transfer modules. In *ECCV*, 2020.

[49] Namdar Homayounfar, Justin Liang, Wei-Chiu Ma, and Raquel Urtasun. . *arXiv preprint arXiv:2101.06545*, 2021.

[50] Jungseok Hong, Michael Fulton, and Junaed Sattar. : A semantically-segmented dataset towards visual detection of marine debris. *arXiv:2007.08097*, 2020.

[51] Lingyi Hong, Wenchao Chen, Zhongying Liu, Wei Zhang, Pinxue Guo, Zhaoyu Chen, and Wenqiang Zhang. Lvos: A benchmark for long-term video object segmentation. In *ICCV*, pp. 13480–13492, 2023.

[52] Lingyi Hong, Zhongying Liu, Wenchao Chen, Chenzhi Tan, Yuang Feng, Xinyu Zhou, Pinxue Guo, Jinglun Li, Zhaoyu Chen, Shuyong Gao, et al. Lvos: A benchmark for large-scale long-term video object segmentation. *arXiv preprint arXiv:2404.19326*, 2024.

[53] Yuan-Ting Hu, Jia-Bin Huang, and Alexander G. Schwing. : Instance level video object segmentation. In *NeurIPS*, 2018.

[54] Yuan-Ting Hu, Jia-Bin Huang, and Alexander G. Schwing. : Matching based video object segmentation. *ECCV*, abs/1809.01123, 2018.

[55] Xiaoqian Huang, Kachole Sanket, Abdulla Ayyad, Fariborz Baghaei Naeini, Dimitrios Makris, and Yahya Zweiri. A neuromorphic dataset for object segmentation in indoor cluttered environment. *arXiv preprint arXiv:2302.06301*, 2023.

[56] Lei Ke, Mingqiao Ye, Martin Danelljan, Yu-Wing Tai, Chi-Keung Tang, Fisher Yu, et al. Segment anything in high quality. *NeurIPS*, 36, 2024.

[57] Dahun Kim, Sanghyun Woo, Joon-Young Lee, and In So Kweon. Video panoptic segmentation. In *CVPR*, 2020.

[58] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo, et al. Segment anything. In *ICCV*, 2023.

[59] Alexandre Lacoste, Alexandra Luccioni, Victor Schmidt, and Thomas Dandres. Quantifying the carbon emissions of machine learning. *arXiv preprint arXiv:1910.09700*, 2019.

[60] Fuxin Li, Taeyoung Kim, Ahmad Humayun, David Tsai, and James M. Rehg. Video segmentation by tracking many figure-ground segments. *CVPR*, pp. 2192–2199, 2013.

[61] Mingxing Li, Liucheng Hu, Zhiwei Xiong, Bang Zhang, Pan Pan, and Dong Liu. Recurrent dynamic embedding for video object segmentation. *CVPR*, pp. 1322–1331, 2022.

[62] Yanghao Li, Hanzi Mao, Ross Girshick, and Kaiming He. Exploring plain vision transformer backbones for object detection. In *ECCV*, 2022.

[63] Yin Li, Zhefan Ye, and James M. Rehg. Delving into egocentric actions. *CVPR*, 2015.

[64] Tsung-Yi Lin, Piotr Dollár, Ross Girshick, Kaiming He, Bharath Hariharan, and Serge Belongie. Feature pyramid networks for object detection. In *CVPR*, 2017.

[65] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. *ICLR*, 2019.

[66] Jun Ma, Yuting He, Feifei Li, Lin Han, Chenyu You, and Bo Wang. Segment anything in medical images. *Nature Communications*, 15 (1): 654, 2024.

[67] Kevis-Kokitsi Maninis, Sergi Caelles, Yuhua Chen, Jordi Pont-Tuset, Laura Leal-Taixé, Daniel Cremers, and Luc Van Gool. Video object segmentation without temporal information. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 41: 1515–1530, 2017.

[68] Maciej A Mazurowski, Haoyu Dong, Hanxue Gu, Jichen Yang, Nicholas Konz, and Yixin Zhang. Segment anything model for medical image analysis: an experimental study. *Medical Image Analysis*, 89: 102918, 2023.

[69] Jiaxu Miao, Xiaohan Wang, Yu Wu, Wei Li, Xu Zhang, Yunchao Wei, and Yi Yang. Large-scale video panoptic segmentation in the wild: A benchmark. In *CVPR*, pp. 21033–21043, 2022.

[70] Massimo Minervini, Andreas Fischbach, Hanno Scharr, and Sotirios A. Tsaftaris. Finely-grained annotated datasets for image-based plant phenotyping. *Pattern Recognition Letters*, 2016.

[71] Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In *Proceedings of the conference on fairness, accountability, and transparency*, pp. 220–229, 2019.

[72] Peter Ochs, Jitendra Malik, and Thomas Brox. Segmentation of moving objects by long term video analysis. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, 36 (6): 1187–1200, 2014.

[73] Seoung Wug Oh, Joon-Young Lee, Kalyan Sunkavalli, and Seon Joo Kim. Fast video object segmentation by reference-guided mask propagation. *CVPR*, pp. 7376–7385, 2018.

[74] Seoung Wug Oh, Joon-Young Lee, N. Xu, and Seon Joo Kim. Video object segmentation using space-time memory networks. *ICCV*, pp. 9225–9234, 2019.

[75] David Patterson, Joseph Gonzalez, Quoc Le, Chen Liang, Lluis-Miquel Munguia, Daniel Rothchild, David So, Maud Texier, and Jeff Dean. Carbon emissions and large neural network training. *arXiv preprint arXiv:2104.10350*, 2021.

[76] Federico Perazzi, Anna Khoreva, Rodrigo Benenson, Bernt Schiele, and Alexander Sorkine-Hornung. Learning video object segmentation from static images. *CVPR*, pp. 3491–3500, 2016.

[77] Jordi Pont-Tuset, Federico Perazzi, Sergi Caelles, Pablo Arbeláez, Alexander Sorkine-Hornung, and Luc Van Gool. The 2017 davis challenge on video object segmentation. *arXiv:1704.00675*, 2017.

[78] Alessandro Prest, Christian Leistner, Javier Civera, Cordelia Schmid, and Vittorio Ferrari. Learning object class detectors from weakly annotated video. *CVPR*, pp. 3282–3289, 2012.

[79] Mattia Pugliatti and Francesco Topputo. . *Zenodo*, 2022.

[80] Jiyang Qi, Yan Gao, Yao Hu, Xinggang Wang, Xiaoyu Liu, Xiang Bai, Serge Belongie, Alan Yuille, Philip Torr, and Song Bai. Occluded video instance segmentation: A benchmark. *IJCV*, 2022.

[81] Frano Rajič, Lei Ke, Yu-Wing Tai, Chi-Keung Tang, Martin Danelljan, and Fisher Yu. Segment anything meets point tracking. *arXiv:2307.01197*, 2023.

[82] Simiao Ren, Francesco Luzi, Saad Lahrichi, Kaleb Kassaw, Leslie M Collins, Kyle Bradbury, and Jordan M Malof. Segment anything, from space? In *WACV*, pp. 8355–8365, 2024.

[83] Mike Roberts, Jason Ramapuram, Anurag Ranjan, Atulit Kumar, Miguel Angel Bautista, Nathan Paczan, Russ Webb, and Joshua M. Susskind. : A photorealistic synthetic dataset for holistic indoor scene understanding. *ICCV*, 2021.

[84] Andreas Robinson, Felix Järemo Lawin, Martin Danelljan, Fahad Shahbaz Khan, and Michael Felsberg. Learning fast and robust target models for video object segmentation. *CVPR*, pp. 7404–7413, 2020.

[85] Chaitanya Ryali, Yuan-Ting Hu, Daniel Bolya, Chen Wei, Haoqi Fan, Po-Yao Huang, Vaibhav Aggarwal, Arkabandhu Chowdhury, Omid Poursaeed, Judy Hoffman, Jitendra Malik, Yanghao Li, and Christoph Feichtenhofer. Hiera: A hierarchical vision transformer without the bells-and-whistles. *ICML*, 2023.

[86] Corey Snyder and Minh Do. : A novel camera network dataset for traffic flow. *NeurIPS*, 2019.

[87] Konstantin Sofiiuk, Ilya A Petrov, and Anton Konushin. Reviving iterative training with mask guidance for interactive segmentation. In *ICIP*, pp. 3141–3145. IEEE, 2022.

[88] Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. *arXiv preprint arXiv:2104.09864*, 2021.

[89] Lv Tang, Haoke Xiao, and Bo Li. Can sam segment anything? when sam meets camouflaged object detection. *arXiv preprint arXiv:2304.04709*, 2023.

[90] Pavel Tokmakov, Jie Li, and Adrien Gaidon. Breaking the “object” in video object segmentation. *CVPR*, pp. 22836–22845, 2022.

[91] Tom Toulouse, Lucile Rossi, Antoine Campana, Turgay Celik, and Moulay A Akhloufi. Computer vision for wildfire research: An evolving image dataset for processing and analysis. *Fire Safety Journal*, 92: 188–194, 2017.

[92] Cameron Trotter, Georgia Atkinson, Matt Sharpe, Kirsten Richardson, A. Stephen McGough, Nick Wright, Ben Burville, and Per Berggren. : A large-scale few-shot dolphin dataset for coarse and fine-grained categorisation. *arXiv:2005.13359*, 2020.

[93] Paul Voigtlaender and B. Leibe. Online adaptation of convolutional neural networks for video object segmentation. *ArXiv*, abs/1706.09364, 2017.

[94] Stéphane Vujasinović, Sebastian Bullinger, Stefan Becker, Norbert Scherer-Negenborn, Michael Arens, and Rainer Stiefelhagen. Revisiting click-based interactive video object segmentation. In *ICIP*, pp. 2756–2760. IEEE, 2022.

[95] Boying Wang, Libo Zhang, Longyin Wen, Xianglong Liu, and Yanjun Wu. Towards real-world prohibited item detection: A large-scale x-ray benchmark. *CVPR*, 2021.

[96] Haochen Wang, Cilin Yan, Shuai Wang, Xiaolong Jiang, Xu Tang, Yao Hu, Weidi Xie, and Efstratios Gavves. Towards open-vocabulary video instance segmentation. In *ICCV*, pp. 4057–4066, 2023.

[97] Jue Wang, Pravin Bhat, R Alex Colburn, Maneesh Agrawala, and Michael F Cohen. Interactive video cutout. *ACM Transactions on Graphics*, 2005.

[98] Junke Wang, Dongdong Chen, Zuxuan Wu, Chong Luo, Chuanxin Tang, Xiyang Dai, Yucheng Zhao, Yujia Xie, Lu Yuan, and Yu-Gang Jiang. Look before you match: Instance understanding matters in video object segmentation. *CVPR*, pp. 2268–2278, 2022.

[99] Weiyao Wang, Matt Feiszli, Heng Wang, and Du Tran. Unidentified video objects: A benchmark for dense, open-world segmentation. In *ICCV*, pp. 10776–10785, 2021.

[100] Junde Wu, Wei Ji, Yuanpei Liu, Huazhu Fu, Min Xu, Yanwu Xu, and Yueming Jin. Medical sam adapter: Adapting segment anything model for medical image segmentation. *arXiv preprint arXiv:2304.12620*, 2023.

[101] Qiangqiang Wu, Tianyu Yang, Wei Wu, and Antoni B. Chan. Scalable video object segmentation with simplified framework. In *ICCV*, 2023.

[102] Junyu Xie, Charig Yang, Weidi Xie, and Andrew Zisserman. Moving object segmentation: All you need is sam (and flow). *arXiv preprint arXiv:2404.12389*, 2024.

[103] Yunyang Xiong, Bala Varadarajan, Lemeng Wu, Xiaoyu Xiang, Fanyi Xiao, Chenchen Zhu, Xiaoliang Dai, Dilin Wang, Fei Sun, Forrest Iandola, Raghuraman Krishnamoorthi, and Vikas Chandra. Efficientsam: Leveraged masked image pretraining for efficient segment anything, 2023.

[104] N. Xu, L. Yang, Yuchen Fan, Jianchao Yang, Dingcheng Yue, Yuchen Liang, Brian L. Price, Scott D. Cohen, and Thomas S. Huang. Youtube-vos: Sequence-to-sequence video object segmentation. In *ECCV*, 2018.

[105] N. Xu, L. Yang, Yuchen Fan, Dingcheng Yue, Yuchen Liang, Jianchao Yang, and Thomas S. Huang. Youtube-vos: A large-scale video object segmentation benchmark. *ArXiv*, abs/1809.03327, 2018.

[106] Jinyu Yang, Mingqi Gao, Zhe Li, Shang Gao, Fangjing Wang, and Feng Zheng. Track anything: Segment anything meets videos. *arXiv preprint arXiv:2304.11968*, 2023.

[107] L. Yang, Yanran Wang, Xuehan Xiong, Jianchao Yang, and Aggelos K. Katsaggelos. Efficient video object segmentation via network modulation. *CVPR*, pp. 6499–6507, 2018.

[108] Lei Yang, Yan Zi Wei, Yisheng HE, Wei Sun, Zhenhang Huang, Haibin Huang, and Haoqiang Fan. : A first step towards irregular shape instance segmentation. *arXiv:2109.15068*, 2021.

[109] Zongxin Yang and Yi Yang. Decoupling features in hierarchical propagation for video object segmentation. In *NeurIPS*, 2022.

[110] Zongxin Yang, Yunchao Wei, and Yi Yang. Collaborative video object segmentation by foreground-background integration. In *ECCV*, 2020.

[111] Zongxin Yang, Yunchao Wei, and Yi Yang. Associating objects with transformers for video object segmentation. In *NeurIPS*, 2021.

[112] Zongxin Yang, Jiaxu Miao, Yunchao Wei, Wenguan Wang, Xiaohan Wang, and Yi Yang. Scalable video object segmentation with identification mechanism. *TPAMI*, 2024.

[113] Senthil Yogamani, Ciarán Hughes, Jonathan Horgan, Ganesh Sistu, Padraig Varley, Derek O’Dea, Michal Uricár, Stefan Milz, Martin Simon, Karl Amende, et al. : A multi-task, multi-camera fisheye dataset for autonomous driving. *ICCV*, 2019.

[114] Jae Shin Yoon, François Rameau, Junsik Kim, Seokju Lee, Seunghak Shin, and In-So Kweon. Pixel-level matching for video object segmentation using convolutional neural networks. *ICCV*, pp. 2186–2195, 2017.

[115] Xiaohua Zhai, Alexander Kolesnikov, Neil Houlsby, and Lucas Beyer. Scaling vision transformers. In *CVPR*, pp. 12104–12113, 2022.

[116] Chaoning Zhang, Dongshen Han, Yu Qiao, Jung Uk Kim, Sung-Ho Bae, Seungkyu Lee, and Choong Seon Hong. Faster segment anything: Towards lightweight sam for mobile applications, 2023.

[117] Jiaming Zhang, Yutao Cui, Gangshan Wu, and Limin Wang. Joint modeling of feature, correspondence, and a compressed memory for video object segmentation. *ArXiv*, abs/2308.13505, 2023.

[118] Lingzhi Zhang, Shenghao Zhou, Simon Stent, and Jianbo Shi. Fine-grained egocentric hand-object segmentation: Dataset, model, and applications. *ECCV*, 2022.

[119] Xu Zhao, Wenchao Ding, Yongqi An, Yinglong Du, Tao Yu, Min Li, Ming Tang, and Jinqiao Wang. Fast segment anything, 2023.

[120] Bolei Zhou, Hang Zhao, Xavier Puig, Tete Xiao, Sanja Fidler, Adela Barriuso, and Antonio Torralba. Semantic understanding of scenes through the ADE20K dataset. *IJCV*, 2019.

[^1]: All the results presented in this paper are based on a new version of SAM 2 (improved over our initial release; denoted as “SAM 2.1” in <https://github.com/facebookresearch/sam2>), which we will refer to as SAM 2 throughout for brevity.

[^2]: The center of a mask is defined as the mask pixel that has the largest Euclidean distance to the mask boundary.

[^3]: We note that this estimation does not account for the model’s tracking FPS. The intuition is that human annotators can only examine the results at a lower speed, and therefore the model’s tracking time is covered by $T_\mathrm{exam}$.

[^4]: We note that OVIS is not strictly zero-shot for SAM 2 since its videos are used in MOSE (part of our training data mix).
