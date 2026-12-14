---
id: qwen:qwen2-vl-enhancing-vision-language-model-s-perception-of-the-world-at-any-resolution
title: Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution
source_url: https://arxiv.org/abs/2409.12191v2
source_sha256: 30bb0f6c9babf910295d6b7cd34b6f54824236f68782664c3c93fbf4803275d0
arxiv_id: 2409.12191
arxiv_version: v2
arxiv_eprint_sha256: 9a155a76c66bd50c49d4ffc108beb47d7802b0adb91e106dc357be31a39cd12d
arxiv_main_tex: template.tex
---
# Qwen2-VL: Enhancing Vision-Language Model’s Perception of the World at Any Resolution

Peng Wang\*Shuai Bai\*Sinan Tan\*Shijie Wang\*Zhihao Fan\*Jinze Bai\*$^{\dag}$\
Keqin ChenXuejing LiuJialin WangWenbin GeYang FanKai DangMengfei Du\
Xuancheng RenRui MenDayiheng LiuChang ZhouJingren ZhouJunyang Lin$^{\dag}$\
**Qwen TeamAlibaba Group**

**Abstract**

We present the Qwen2-VL Series, an advanced upgrade of the previous Qwen-VL models that redefines the conventional predetermined-resolution approach in visual processing. Qwen2-VL introduces the Naive Dynamic Resolution mechanism, which enables the model to dynamically process images of varying resolutions into different numbers of visual tokens. This approach allows the model to generate more efficient and accurate visual representations, closely aligning with human perceptual processes. The model also integrates Multimodal Rotary Position Embedding (M-RoPE), facilitating the effective fusion of positional information across text, images, and videos. We employ a unified paradigm for processing both images and videos, enhancing the model’s visual perception capabilities. To explore the potential of large multimodal models, Qwen2-VL investigates the scaling laws for large vision-language models (LVLMs). By scaling both the model size-with versions at 2B, 8B, and 72B parameters-and the amount of training data, the Qwen2-VL Series achieves highly competitive performance. Notably, the Qwen2-VL-72B model achieves results comparable to leading models such as GPT-4o and Claude3.5-Sonnet across various multimodal benchmarks, outperforming other generalist models. Code is available at <https://github.com/QwenLM/Qwen2-VL>.

# 1 Introduction

In the realm of artificial intelligence, Large Vision-Language Models (LVLMs) represent a significant leap forward, building upon the strong textual processing capabilities of traditional large language models. These advanced models now encompass the ability to interpret and analyze a broader spectrum of data, including images, audio, and video. This expansion of capabilities has transformed LVLMs into indispensable tools for tackling a variety of real-world challenges. Recognized for their unique capacity to condense extensive and intricate knowledge into functional representations, LVLMs are paving the way for more comprehensive cognitive systems. By integrating diverse data forms, LVLMs aim to more closely mimic the nuanced ways in which humans perceive and interact with their environment. This allows these models to provide a more accurate representation of how we engage with and perceive our environment

Recent advancements in large vision-language models (LVLMs) \[48, 54, 22, 120, 34, 11, 53, 99, 71, 93\] have led to significant improvements in a short span. These models \[70, 94, 95, 21, 10\] generally follow a common approach of *visual encoder$\rightarrow$cross-modal connector$\rightarrow$LLM*. This setup, combined with next-token prediction as the primary training method and the availability of high-quality datasets \[53, 118, 14, 47\], has driven much of the progress. Additional factors like larger model architectures \[1\], higher-resolution images \[46, 51\], and advanced techniques such as mixture-of-expert models (MoE) \[99, 108\], model ensembles \[52\], and more sophisticated connectors \[107\] between visual and textual modalities have also played a key role in enhancing LVLMs’ ability to process complex visual and textual information more effectively.

However, current large vision-language models (LVLMs) are typically constrained by a fixed image input size. Standard LVLMs encode input images to a fixed resolution (e.g., 224×224), often by either downsampling or upsampling the images \[120, 34\], or by employing a scale-then-padding approach \[54, 53\]. While this one-size-fits-all strategy enables processing of images at consistent resolutions, it also limits the model’s ability to capture information at different scales, particularly leading to a significant loss of detailed information in high-resolution images. Consequently, such models fall short of perceiving visual information with the same sensitivity to scale and detail as human vision.

Additionally, most LVLMs rely on a static, frozen CLIP-style \[78\] vision encoder, raising concerns about whether the visual representations produced by such pre-trained models are adequate, particularly for complex reasoning tasks and processing intricate details within images. Recent works \[11, 107\] have attempted to address these limitations by fine-tuning the vision transformer (ViT) during the LVLM training process, which has shown to yield improved results. To further enhance the model’s adaptability to varying resolutions, we introduce dynamic resolution training in the LVLM training process. Specifically, we employ a 2D Rotary Position Embedding (RoPE) in the ViT, thus allowing the model to better capture information across different spatial scales.

![](images/91f920407bca154173c9da1b8387b9a5d4f001cc74100cb254668275898fc079.webp)

Figure 1: Qwen2-VL capabilities: Multilingual image text understanding, code/math reasoning, video analysis, live chat, agent potential, and more. See Appendix for details.

When it comes to video content, which is essentially a sequence of frames, many existing models continue to treat it as an independent modality. However, understanding the dynamic nature of reality, as manifested in videos, is crucial for models aiming to grasp the complexities of the real world. Unlike text, which is inherently one-dimensional, the real-world environment exists in three dimensions. The use of one-dimensional position embeddings in current models significantly limits their ability to model three-dimensional space and temporal dynamics effectively. To bridge this gap, we have developed Multimodal Rotary Position Embedding (M-RoPE), which employs separate components to represent temporal and spatial information. This enables the model to naturally comprehend dynamic content, such as videos or streaming data, improving its ability to understand and interact with the world.

Furthermore, compared to the scaling of large language models (LLMs), current LVLMs are still in the early stages of exploring the impact of scaling in terms of training data and model parameters. The exploration of scaling laws for LVLMs—how increases in model and data size affect performance—remains an open and promising area of research.

In this work, we introduce the newest addition to the large vision-language models of the Qwen family: Qwen2-VL series, which comprises three open-weight models with total parameter counts of 2 billion, 8 billion, and 72 billion. As shown in Figure 1, the key advances in Qwen2-VL include:

- **State-of-the-art understanding across various resolutions and aspect ratios:** Qwen2-VL achieves leading performance on visual benchmarks, including DocVQA, InfoVQA, RealWorldQA, MTVQA, MathVista, and others.

- **Comprehension of extended-duration videos (20 min+):** Qwen2-VL is capable of understanding videos over 20 minutes in length, enhancing its ability to perform high-quality video-based question answering, dialogue, content creation, and more.

- **Robust agent capabilities for device operation:** With advanced reasoning and decision-making abilities, Qwen2-VL can be integrated with devices such as mobile phones, robots, etc., enabling autonomous operation based on visual inputs and text instructions.

- **Multilingual support:** To serve a global audience, beyond English and Chinese, Qwen2-VL now supports multilingual context understanding within images, including most European languages, Japanese, Korean, Arabic, Vietnamese, and others.

| **Model Name** | **Vision Encoder** | **LLM** | **Model Description** |
|:--:|:--:|:--:|:---|
| Qwen2-VL-2B | 675M | 1.5B | The **most efficient** model, designed to run on-device. It delivers adequate performance for most scenarios with limited resources. |
| Qwen2-VL-7B | 675M | 7.6B | The **performance-optimized** model in terms of cost, significantly upgraded for text recognition and video understanding capabilities. It delivers significant performance across a broad range of visual tasks. |
| Qwen2-VL-72B | 675M | 72B | The **most capable** model, further improvements in visual reasoning, instruction-following, decision-making, and agent capabilities. It delivers optimal performance on most complex tasks. |

Table 1: Model descriptions of Qwen2-VL.

![](images/7ca8916eab6a5df8c83a2815917ed886b95403de443ab7be5f59a18399877092.webp)

Figure 2: Qwen2-VL is capable of accurately identifying and comprehending the content within images, regardless of their clarity, resolution, or extreme aspect ratios.

# 2 Approach

The Qwen2-VL series consists of models of 3 sizes, which are Qwen2-VL-2B, Qwen2-VL-7B and Qwen2-VL-72B. Table 1 lists the hyper-parameters and important information. Notably, Qwen2-VL employs a 675M parameter ViT across various-sized LLMs, ensuring that the computational load of the ViT remains constant regardless of the scale of the LLM.

## 2.1 Model Architecture

Figure 2 illustrates the comprehensive structure of Qwen2-VL. We have retained the Qwen-VL \[11\] framework, which integrates vision encoders and language models. For various scale adaptations, we have implemented a Vision Transformer (ViT) \[26\] with approximately 675 million parameters, adept at handling both image and video inputs. In terms of language processing, we have opted for the more powerful Qwen2 \[104\] series of language models. To further enhance the model’s ability to effectively perceive and comprehend visual information in videos, we introduced several key upgrades:

#### Naive Dynamic Resolution

![](images/5189935646f76735f04feed32b2a1a8e2b9f8f828acdb614749d41668044458c.webp)

Figure 3: A demonstration of M-RoPE. By decomposing rotary embedding into temporal, height, and width components, M-RoPE can explicitly model the positional information of text, images, and video in LLM.

A key architectural improvement in Qwen2-VL is the introduction of naive dynamic resolution support \[25\]. Unlike Qwen-VL, Qwen2-VL can now process images of any resolution, dynamically converting them into a variable number of visual tokens.[^1] To support this feature, we modified ViT by removing the original absolute position embeddings and introducing 2D-RoPE \[91, 89\] to capture the two-dimensional positional information of images. At the inference stage, images of varying resolutions are packed into a single sequence, with the packed length controlled to limit GPU memory usage. Furthermore, to reduce the visual tokens of each image, a simple MLP layer is employed after the ViT to compress adjacent $2\times2$ tokens into a single token, with the special \<\|vision_start\|\> and \<\|vision_end\|\> tokens placed at the beginning and end of the compressed visual tokens. As a result, an image with a resolution of $224\times224$, encoded with a ViT using patch_size=14, will be compressed to 66 tokens before entering LLM.

#### Multimodal Rotary Position Embedding (M-RoPE)

Another key architectural enhancement is the innovation of Multimodal Rotary Position Embedding (M-RoPE). Unlike the traditional 1D-RoPE in LLMs, which is limited to encoding one-dimensional positional information, M-RoPE effectively models the positional information of multimodal inputs. This is achieved by deconstructing the original rotary embedding into three components: temporal, height, and width. For text inputs, these components utilize identical position IDs, making M-RoPE functionally equivalent to 1D-RoPE \[90\]. When processing images, the temporal IDs of each visual token remain constant, while distinct IDs are assigned to the height and width components based on the token’s position in the image. For videos, which are treated as sequences of frames, the temporal ID increments for each frame, while the height and width components follow the same ID assignment pattern as images. In scenarios where the model’s input encompasses multiple modalities, position numbering for each modality is initialized by incrementing the maximum position ID of the preceding modality by one. An illustration of M-RoPE is shown in Figure 3. M-RoPE not only enhances the modeling of positional information but also reduces the value of position IDs for images and videos, enabling the model to extrapolate to longer sequences during inference.

#### Unified Image and Video Understanding

Qwen2-VL employs a mixed training regimen incorporating both image and video data, ensuring proficiency in image understanding and video comprehension. To preserve video information as completely as possible, we sampled each video at two frames per second. Additionally, we integrated 3D convolutions \[12\] with a depth of two to process video inputs, allowing the model to handle 3D tubes instead of 2D patches, thus enabling it to process more video frames without increasing the sequence length \[8\]. For consistency, each image is treated as two identical frames. To balance the computational demands of long video processing with overall training efficiency, we dynamically adjust the resolution of each video frame, limiting the total number of tokens per video to 16384. This training approach strikes a balance between the model’s ability to comprehend long videos and training efficiency.

## 2.2 Training

Following Qwen-VL \[11\], we adopt a three-stage training methodology. In the first stage, we focus exclusively on training the Vision Transformer (ViT) component, utilizing a vast corpus of image-text pairs to enhance semantic understanding within the Large Language Model (LLM). In the second stage, we unfreeze all parameters and train with a wider range of data for more comprehensive learning. In the final stage, we lock the ViT parameters and perform exclusive fine-tuning of the LLM using instructional datasets.

The model is pre-trained on a diverse dataset that includes image-text pairs, optical character recognition (OCR) data, interleaved image-text articles, visual question answering datasets, video dialogues, and image knowledge datasets. Our data sources primarily comprise cleaned web pages, open-source datasets, and synthetic data. The cutoff date for our data knowledge is June 2023. This diverse data composition is instrumental in developing a robust multimodal understanding capability.

During the initial pre-training phase, Qwen2-VL is exposed to a corpus of around 600 billion tokens. The LLM component of Qwen2-VL is initialized using the parameters from Qwen2 \[104\], while the vision encoder of Qwen2-VL is initialized with the ViT derived from DFN. However, the fixed position embedding in the original DFN’s ViT \[28\] is replaced by RoPE-2D. This pre-training phase primarily focuses on learning image-text relationships, textual content recognition within images through OCR, and image classification tasks. Such foundational training is instrumental in enabling the model to develop a robust understanding of core visual-textual correlations and alignments.

The second pre-training phase marks a significant progression, involving an additional 800 billion tokens of image-related data. This stage introduces a higher volume of mixed image-text content, facilitating a more nuanced understanding of the interplay between visual and textual information. The incorporation of visual question answering datasets refines the model’s capacity to respond to image-related queries. Moreover, the inclusion of multitasking datasets is pivotal in developing the model’s ability to navigate diverse tasks concurrently, a skill of paramount importance when dealing with complex, real-world datasets. Concurrently, purely textual data continues to play a crucial role in maintaining and advancing the model’s linguistic proficiency.

Throughout the pre-training stages, Qwen2-VL processes a cumulative total of 1.4 trillion tokens. Specifically, these tokens encompass not only text tokens but also image tokens. During the training process, however, we only provide supervision for the text tokens. This exposure to extensive and diverse linguistic and visual scenarios ensures that the model develops a deep understanding of the intricate relationships between visual and textual information, thereby laying a robust foundation for various multimodal tasks.

During the instruction fine-tuning phase, we employ the ChatML \[72\] format to construct instruction-following data. This dataset encompasses not only pure text-based dialogue data but also multimodal conversational data. The multimodal components include image question-answering, document parsing, multi-image comparison, video comprehension, video stream dialogue, and agent-based interactions. Our comprehensive approach to data construction aims to enhance the model’s capability to understand and execute a wide range of instructions across various modalities. By incorporating diverse data types, we seek to develop a more versatile and robust language model capable of handling complex, multimodal tasks in addition to traditional text-based interactions.

### 2.2.1 Data Format.

In line with Qwen-VL, Qwen2-VL also employs special tokens to distinguish vision and text inputs. Tokens \<\|vision_start\|\> and \<\|vision_end\|\> are inserted at the start and end of the image feature sequence to demarcate the image content.

#### Dialogue Data.

In terms of dialogue format, we construct our instruction tuning dataset using the ChatML format, where each interaction’s statement is marked with two special tokens (\<\|im_start\|\> and \<\|im_end\|\>) to facilitate dialogue termination. The sections marked in blue indicate the supervised parts.

<span style="color: blue">\<\|im_start\|\></span>user

\<\|vision_start\|\>Picture1.jpg\<\|vision_end\|\>\<\|vision_start\|\>Picture2.jpg\<\|vision_end\|\>What do the two pictures have in common?<span style="color: blue">\<\|im_end\|\></span>

<span style="color: blue">\<\|im_start\|\></span>assistant

<span style="color: blue">Both pictures are of SpongeBob SquarePants. \<\|im_end\|\></span>

<span style="color: blue">\<\|im_start\|\></span>user

What is happening in the video?\<\|vision_start\|\>video.mp4\<\|vision_end\|\><span style="color: blue">\<\|im_end\|\></span>

<span style="color: blue">\<\|im_start\|\></span>assistant

<span style="color: blue">The protagonist in the video is frying an egg.\<\|im_end\|\></span>

#### Visual Grounding.

To endow the model with visual grounding capabilities, bounding box coordinates are normalized within \[0, 1000) and represented as "$(X_{\text{top left}}, Y_{\text{top left}}), (X_{\text{bottom right}}, Y_{\text{bottom right}})$". Tokens \<\|box_start\|\> and \<\|box_end\|\> are utilized to demarcate bounding box text. To accurately link bounding boxes with their textual descriptions, we introduce tokens \<\|object_ref_start\|\> and \<\|object_ref_end\|\> to indicate the content that the bounding box references, thereby allowing the model to effectively interpret and generate precise descriptions of specific regions.

\<\|vision_start\|\>Picture1.jpg\<\|vision_end\|\>

\<\|object_ref_start\|\>the eyes on a giraffe\<\|object_ref_end\|\><span style="color: blue">\<\|box_start\|\>(176,106),(232,160) \<\|box_end\|\> </span>

#### Visual Agent.

To develop Qwen2-VL as a general-purpose VL-Agent, we treat various agent tasks, such as UI Operations, Robotic Control, Games, and Navigation, as sequential decision-making problems, enabling Qwen2-VL to accomplish tasks through multi-step action execution. For each task, we first define a set of permissible actions and keywords pattern (underline) for function call \[77\]. Qwen2-VL then analyzes the observations, performs reasoning and planning, executes the selected actions, and interacts with the environment to acquire new observations. This cycle repeats iteratively until the task is successfully completed. By integrating various tools and leveraging the vision perception capabilities of large vision-language models (LVLMs), Qwen2-VL is able to iteratively execute increasingly complex tasks involving real-world visual interactions.

<span style="color: blue">\<\|im_start\|\></span>system

You are a helpful assistant.

\# Actions

\## You have the following actions.

\### Tap

<span style="color: black">Tap: A gentle tap that commands, chooses, or navigates through a smartphone’s user interface. Parameters: \[{"name": "point", "description": "The specific spot of interest on the monitor, denoted by the coordinates (x, y) where x and y range from 0 to 1000.", "required": True}\]</span>

\### Home

<span style="color: black">Home: Go to phone’s home screen. Parameters: \[\]</span>

\### Other Actions ...

\## Continuously take action until the task is completed.

<u>\*FUNCTION\*:</u> The action to take, should be one of {Actions}.

<u>\*ARGS\*:</u> The input of the action.

<u>\*RESULT\*:</u> Action results.

<u>\*RETURN\*:</u> Reply based on action results. <span style="color: blue">\<\|im_end\|\></span>

<span style="color: blue">\<\|im_start\|\></span>user

Find a pizza restaurant nearby in Map. \<\|vision_start\|\>Screenshot_1.jpg\<\|vision_end\|\> <span style="color: blue">\<\|im_end\|\></span>

<span style="color: blue">\<\|im_start\|\></span>assistant

<span style="color: blue">Several e-mails are displaying on the phone screen. To open Map, I need go back to the home screen and find the corresponding app icon.</span>

<span style="color: blue"><u>\*FUNCTION\*</u>: Home <u>\*ARGS\*:</u> {}</span>

<span style="color: blue"><u>\*RESULT\*:</u></span> \<\|vision_start\|\>Screenshot_2.jpg\<\|vision_end\|\>

<span style="color: blue"><u>\*RETURN\*:</u> I return to the home screen. Next, I need to find the icon of Map and tap on it.</span>

<span style="color: blue"><u>\*FUNCTION\*:</u> Tap <u>\*ARGS\*:</u> {"point": (348,291)}</span>

<span style="color: blue"><u>\*RESULT\*:</u></span> \<\|vision_start\|\>Screenshot_3.jpg\<\|vision_end\|\>

<span style="color: blue"><u>\*RETURN\*:</u> \[Thinking for the next action.\]</span>

<span style="color: blue">\[Other subsequent actions.\] ......</span>

<span style="color: blue">I have found the pizza restaurant nearby in Map.</span> <span style="color: blue">\<\|im_end\|\></span>

## 2.3 Multimodal Model Infrastructure

The Qwen2-VL models were trained on Alibaba Cloud’s PAI-Lingjun Intelligent Computing Service \[4\] with its scalable computing, auto resuming and straggler detection.

#### Storage.

We use Alibaba Cloud’s ultra-speed CPFS (Cloud Parallel File Storage) \[2\] to build a storage system of Qwen2-VL pre-training and post-training. We decoupled the text data and vision data storage. We simply store text data on CPFS and use mmap for efficient access. For vision data, we use Alibaba Cloud’s OSS (Object Storage Service) \[3\] for persistent storage. During training, we accessed vision data through OSS’s python-client concurrently and tuned the concurrency and retrying parameters to avoid reaching the QPS (queries per second) limit. We also found that video data decoding is a main bottleneck, especially for long videos. After several attempts with open-source \[29\] and in-house software failed, we opted for a caching decoding technique. Checkpointing saves each GPU’s optimizer and model states on CPFS.

#### Parallelism.

We use 3D parallelism which combines data parallelism (DP) \[50\], tensor parallelism (TP) \[44, 83\] and pipeline parallelism (PP) \[36, 67, 45\] to scale Qwen2-VL model training. We also leverage deepspeed’s zero-1 redundancy optimizer \[79\] to shard states for memory saving. Sequence parallelism (SP) \[43\] with selective checkpointing activation \[17\] was leveraged to reduce memory usage. When enabling TP training, we always shard the vision encoder and large language models together but not the vision merger due to its relatively few parameters. We found the TP training would result in different model shared-weights due to the convolution operator’s non-deterministic behavior [^2]. We resolved this issue by performing offline reduction of the shared weights, thereby avoiding an additional **all-reduce** communication step. This approach resulted in only a minimal impact on performance. We leverage 1F1B PP \[67\] for Qwen2-VL 72B training. We combine the vision encoder, vision adapter and several LLM’s decoder layers into one stage, and evenly split the remaining decoder layers. Note that the vision and text sequence lengths are dynamic for each data point. We **broadcast** the dynamic sequence lengths before initiating the 1F1B process and access the shape information using batch indices. We also implemented an interleaved 1F1B PP \[67\] but found it is slower than the standard 1F1B setting.

#### Software.

We use PyTorch \[74, 6\] version 2.1.2 with CUDA 11.8 \[69\] for training. Additionally, we leverage flash-attention \[24, 23, 82\] for efficient training in both the vision encoder and the LLM. We also utilize fused operators \[68\] such as LayerNorm \[9\], RMSNorm \[115\], and Adam \[58\]. Besides this, we leverage the overlap of communication and computation during matrix multiplication in our training process.

# 3 Experiments

In this section, we first evaluate the model’s performance by conducting a comparative analysis across a variety of visual benchmarks, demonstrating the advantages of our approach. Subsequently, we carry out a detailed examination of specific capabilities, including general visual perception, document understanding, multilingual recognition in images, video comprehension, and agent abilities. Finally, we present an ablation study to investigate several key components of our approach.

| Benchmark | Previous SoTA | Claude-3.5 Sonnet | GPT-4o | Qwen2-VL-72B | Qwen2-VL-7B | Qwen2-VL-2B |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| MMMU<sub>val</sub> \[111\] | 66.1 \[101\] | 68.3 | **69.1** | 64.5 | 54.1 | 41.1 |
| DocVQA<sub>test</sub> \[66\] | 94.1 \[20\] | 95.2 | 92.8 | **96.5** | 94.5 | 90.1 |
| InfoVQA<sub>test</sub> \[66\] | 82.0 \[20\] | \- | \- | **84.5** | 76.5 | 65.5 |
| AI2D \[40\] | 87.6 \[20\] | 80.2(94.7) | 84.6(94.2) | **88.1** | 83.0 | 74.7 |
| ChartQA<sub>test</sub> \[65\] | 88.4 \[20\] | **90.8** | 85.7 | 88.3 | 83.0 | 73.5 |
| TextVQA<sub>val</sub> \[87\] | 84.4 \[20\] | \- | \- | **85.5** | 84.3 | 79.7 |
| OCRBench \[57\] | 852 \[106\] | 788 | 736 | **877** | 866 | 809 |
| MTVQA \[92\] | 23.2 \[93\] | 25.7 | 27.8 | **30.9** | 25.6 | 18.1 |
| VCR<sub>en easy</sub> \[119\] | 84.7 \[20\] | 63.9 | 91.6 | **91.9** | 89.7 | 81.5 |
| VCR<sub>zh easy</sub> \[119\] | 22.1 \[20\] | 1.0 | 14.9 | **65.4** | 59.9 | 46.2 |
| RealWorldQA \[100\] | 72.2 \[20\] | 60.1 | 75.4 | **77.8** | 70.1 | 62.9 |
| MME<sub>sum</sub> \[30\] | 2414.7 \[20\] | 1920.0 | 2328.7 | **2482.7** | 2326.8 | 1872.0 |
| MMBench-EN<sub>test</sub> \[56\] | **86.5** \[20\] | 79.7 | 83.4 | **86.5** | 83.0 | 74.9 |
| MMBench-CN<sub>test</sub> \[56\] | 86.3 \[20\] | 80.7 | 82.1 | **86.6** | 80.5 | 73.5 |
| MMBench-V1.1<sub>test</sub> \[56\] | 85.5 \[20\] | 78.5 | 82.2 | **85.9** | 80.7 | 72.2 |
| MMT-Bench<sub>test</sub> \[109\] | 63.4 \[19\] | \- | 65.5 | **71.7** | 63.7 | 54.5 |
| MMStar \[15\] | 67.1 \[20\] | 62.2 | 63.9 | **68.3** | 60.7 | 48.0 |
| MMVet<sub>GPT-4-Turbo</sub> \[110\] | 67.5 \[71\] | 66.0 | 69.1 | **74.0** | 62.0 | 49.5 |
| HallBench<sub>avg</sub> \[32\] | 55.2 \[20\] | 49.9 | 55.0 | **58.1** | 50.6 | 41.7 |
| MathVista<sub>testmini</sub> \[61\] | 69.0 \[101\] | 67.7 | 63.8 | **70.5** | 58.2 | 43.0 |
| MathVision \[96\] | 30.3 \[70\] | \- | **30.4** | 25.9 | 16.3 | 12.4 |
| MMMU-Pro \[112\] | 46.9 \[93\] | 51.5 | **51.9** | 46.2 | 43.5 | 37.6 |

Table 2: Performance Comparison of Qwen2-VL Models and State-of-the-art.

| **Language** | Korean | Japanese | French | German | Italian | Russian | Vietnamese | Arabic |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| GPT-4o | 87.8 | 88.3 | 89.7 | 88.3 | 74.1 | 96.8 | 72.0 | **75.9** |
| Qwen2-VL-72B | **94.5** | **93.4** | **94.1** | **91.5** | **89.8** | **97.2** | **73.0** | 70.7 |

Table 3: Performance of Qwen2-VL and GPT-4o on internal multilingual OCR benchmarks.

| **Benchmark** | Previous SoTA | Gemini 1.5-Pro | GPT-4o | Qwen2-VL-72B | Qwen2-VL-7B | Qwen2-VL-2B |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| MVBench \[49\] | 69.6 | \- | \- | **73.6** | 67.0 | 63.2 |
| PerceptionTest<sub>test</sub> \[75\] | 66.9 | \- | \- | **68.0** | 62.3 | 53.9 |
| EgoSchema<sub>test</sub> \[63\] | 62.0 | 63.2 | 72.2 | **77.9** | 66.7 | 54.9 |
| Video-MME<sub>(wo/w subs)</sub> \[31\] | 66.3/69.6 | **75.0**/**81.3** | 71.9/77.2 | 71.2/77.8 | 63.3/69.0 | 55.6/60.4 |

Table 4: Performance of Qwen2-VL and other models on video benchmarks.

|  | Benchmark | Metric | Previous SoTA | GPT-4o | **Qwen2-VL-72B** |
|:---|:---|:--:|:--:|:--:|:--:|
| General | FnCall | TM | \- | 90.2 | **93.1** |
|  |  | EM | \- | 50.0 | **53.2** |
| UI Operations | AITZ \[117\] | TM | 83.0 \[33\] | 70.0 | **89.6** |
|  |  | EM | 47.7 \[114\] | 35.3 | **72.1** |
| Card Games | Number Line \[113\] | SR | 89.4 \[113\] | 91.5 | **100.0** |
|  | BlackJack \[113\] | SR | 40.2 \[113\] | 34.5 | **42.6** |
|  | EZPoint \[113\] | SR | 50.0 \[113\] | 85.5 | **100.0** |
|  | Point24 \[113\] | SR | 2.6 \[54\] | 3.0 | **4.5** |
| Robotic Control | ALFRED \[84\] | SR | 67.7 \[59\] | \- | **67.8** |
|  |  | GC | 75.3 \[59\] | \- | **75.8** |
| Navigation | R2R \[5\] | SR | **79.0** \[16\] | 43.7 | 51.7 |
|  | REVERIE \[76\] | SR | **61.0** \[86\] | 31.6 | 31.0 |

Table 5: Performance Comparison of Qwen2-VL-72B across various agent benchmarks and GPT-4o. SR, GC, TM and EM are short for success rate, goal-condition success, type match and exact match. ALFRED, R2R and REVERIE are performance in valid-unseen.

## 3.1 Compare to SOTAs

We evaluate the visual capabilities of our model through various visual benchmarks, video tasks, and agent-based assessments. Qwen2-VL demonstrates highly competitive performance at the same scale, achieving new state-of-the-art (SoTA) results. Overall, our 72B model consistently delivers top-tier performance across most evaluation metrics, frequently surpassing even closed-source models such as GPT-4o \[73\] and Claude 3.5-Sonnet \[7\]. Notably, it exhibits a significant advantage in document understanding tasks. However, in the MMMU \[111\] benchmark, our model still lags behind GPT-4o to some extent, indicating that Qwen2-VL-72B has room for improvement when handling more complex and challenging problem sets.

## 3.2 Quantitative Results

In this section, we present an extensive evaluation of the Qwen2-VL series across an array of datasets, offering a comprehensive understanding of the model’s capabilities in various aspects.

### 3.2.1 General Visual Question Answering

To rigorously assess our models’ capabilities in general visual question answering tasks, we conduct extensive evaluations across a diverse array of state-of-the-art benchmarks: RealWorldQA \[100\], MMStar \[15\], MMVet \[110\], MMT-Bench \[109\], MMBench \[56\], MMbench-1.1 \[56\], MME \[30\], and HallusionBench \[32\]. The Qwen2-VL series exhibits exceptional performance across these benchmarks, with the 72B model consistently achieving or surpassing state-of-the-art results, while the 7B and 2B variants also demonstrate robust capabilities. On RealWorldQA, which evaluates real-world spatial comprehension, Qwen2-VL-72B achieves a score of 77.8, surpassing both the previous state-of-the-art (72.2) and formidable baselines such as GPT-4o (75.4), thus demonstrating superior understanding of physical environments. For MMStar, a benchmark designed to assess genuine multimodal capabilities through visually indispensable samples, Qwen2-VL-72B attains 68.3, outperforming the previous best of 67.1 and highlighting its proficiency in integrating visual and textual information. On MMVet, which evaluates the integration of core vision-language capabilities across 16 complex multimodal tasks, Qwen2-VL-72B achieves a remarkable 74.0, significantly outperforming strong competitors including GPT-4V (67.5) and showcasing its versatility in addressing diverse multimodal challenges. In the MMT-Bench evaluation, which assesses advanced reasoning and instruction following across 32 core meta-tasks and 162 subtasks in multimodal understanding, Qwen2-VL-72B achieves 71.7, markedly surpassing the previous best (63.4) and demonstrating its prowess in applying expert knowledge and executing deliberate visual recognition, localization, reasoning, and planning. On MMBench, which evaluates fine-grained abilities across 20 dimensions, Qwen2-VL-72B exhibits strong performance, achieving 86.5 on the English test set, matching the state-of-the-art, and 86.6 on the Chinese test set, establishing a new benchmark. For MME, which measures a wide spectrum of perception and cognition abilities across 14 subtasks, Qwen2-VL-72B achieves a cumulative score of 2482.7, significantly outperforming the previous best (2414.7), underscoring its advanced capabilities in both visual perception and high-level cognition tasks.

These comprehensive results underscore the Qwen2-VL series’ exceptional proficiency in general visual question answering tasks. The models demonstrate advanced capabilities in real-world spatial comprehension, genuine multimodal integration, complex reasoning, instruction following, and a broad range of perception and cognition tasks. The consistent superior performance across diverse benchmarks, particularly the outstanding results of the 72B model, positions the Qwen2-VL series as a leading solution in the field of visual question answering. Our models excel in handling visually indispensable tasks, integrating core vision-language capabilities, and demonstrating expertise across diverse multimodal scenarios, ranging from fundamental perception tasks to complex reasoning and planning. This exhaustive evaluation highlights the Qwen2-VL series’ versatility and effectiveness in addressing the multifaceted challenges posed by state-of-the-art multimodal benchmarks, thereby setting a new standard for large vision-language models.

### 3.2.2 Document and Diagrams Reading

We tested our model’s OCR and document and diagram comprehension on DocVQA \[66\], ChartQA \[65\],InfoVQA \[66\], TextVQA \[87\],AI2D \[40\] datasets. The DocVQA/InfoVQA/ChartQA dataset focuses on the model’s ability to comprehend text in documents/high-resolution infographics/charts, while the TextVQA dataset examines the ability to comprehend text in naturalistic images. The OCRBench dataset is a a dataset of mixed tasks, which focuses on mathematical formula parsing and information extraction in addition to the text-based VQA. The AI2D dataset focuses on multiple-choice questions on scientific diagrams containing text. In addition, we also tested the OCR and formula recognition capabilities of our model on OCRBench \[57\], as well as the multilingual OCR capabilities of our model on the MTVQA \[92\] dataset.

The experimental results show that our model achieves SoTA level in several metrics, including DocVQA, InfoVQA, TextVQA and OCRBench, demonstrating that our model has good comprehension of textual content in images from multiple domains.

### 3.2.3 Multilingual Text Recognition and Understanding

In particular, our model surpasses all existing general-purpose LVLMs in multilingual OCR. Our model not only outperforms existing LVLMs (including proprietary models such as GPT-4o, Claude 3.5 Sonnet, etc.) on the public-available MTVQA dataset, it also outperforms GPT-4o on the in-house internal benchmark across all foreign languages except Arabic (Table 3).

### 3.2.4 Mathematical Reasoning

We’ve conducted experiments on the MathVista \[61\] and MathVision \[96\] datasets to assess mathematical reasoning capabilities. MathVista is a comprehensive benchmark featuring 6,141 diverse examples of mathematical and visual tasks. The MathVision dataset comprises 3,040 math problems embedded in visual contexts from actual math competitions, covering 16 mathematical disciplines and varying in difficulty across five levels. These challenges underscore the necessity for LVLMs to exhibit strong visual comprehension, a deep understanding of mathematics, and sound logical reasoning skills. The Qwen2-VL series has demonstrated superior performance on MathVista, achieving a 70.5 outperforming other LVLMs. Additionally, it has set a new open-source benchmark on MathVision with 25.9.

### 3.2.5 Referring Expression Comprehension

Regarding visual localization task, we evaluate Qwen2-VL on RefCOCO, RefCOCO+, and RefCOCOg datasets \[39, 64\]. The results, as depicted in Table 6, demonstrate that Qwen2-VL attains top-tier results among generalist models. Benefiting from a more rational structure design, Qwen2-VL is able to perceive details in high-resolution images, leading to significant improvements over Qwen-VL. The superiority of these models in comparison to both generalist and specialized models highlights their potential for advancing the field of visual localization and their capacity for real-world implementation in tasks requiring precise visual understanding.

| **Type** | **Model** | **RefCOCO** | **RefCOCO+** | **RefCOCOg** |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 3-5(lr)6-8(lr)9-10 |  | val | test-A | test-B | val | test-A | test-B | val | test |
| 1-10 *Generalist* | OFA-L \[97\] | 80.0 | 83.7 | 76.4 | 68.3 | 76.0 | 61.8 | 67.6 | 67.6 |
|  | Shikra \[13\] | 87.0 | 90.6 | 80.2 | 81.6 | 87.4 | 72.1 | 82.3 | 82.2 |
|  | Qwen-VL \[11\] | 89.4 | 92.3 | 85.3 | 83.1 | 88.3 | 77.2 | 85.6 | 85.5 |
|  | Ferretv2 \[116\] | 92.6 | 95.0 | 88.9 | 87.4 | 92.1 | 81.4 | 89.4 | 90.0 |
|  | CogVLM \[99\] | 92.8 | 94.8 | 89.0 | 88.7 | 92.9 | 83.4 | 89.8 | 90.8 |
|  | InternVL2<sub>2b</sub> \[20\] | 82.3 | 88.2 | 75.9 | 73.5 | 82.8 | 63.3 | 77.6 | 78.3 |
|  | InternVL2<sub>8b</sub> \[20\] | 87.1 | 91.1 | 80.7 | 79.8 | 87.9 | 71.4 | 82.7 | 82.7 |
|  | InternVL2<sub>76b</sub> \[20\] | 92.2 | 94.8 | 88.4 | 88.8 | 93.1 | 82.8 | 89.5 | 90.3 |
|  | Qwen2-VL<sub>2b</sub> | 87.6 | 90.6 | 82.3 | 79.0 | 84.9 | 71.0 | 81.2 | 80.3 |
|  | Qwen2-VL<sub>7b</sub> | 91.7 | 93.6 | 87.3 | 85.8 | 90.5 | 79.5 | 87.3 | 87.8 |
|  | Qwen2-VL<sub>72b</sub> | **93.2** | **95.3** | 90.7 | **90.1** | **93.8** | **85.6** | **89.9** | **90.4** |
| 1-10 *Specialist* | G-DINO-L \[55\] | 90.6 | 93.2 | 88.2 | 82.8 | 89.0 | 75.9 | 86.1 | 87.0 |
|  | UNINEXT-H \[102\] | 92.6 | 94.3 | **91.5** | 85.2 | 89.6 | 79.8 | 88.7 | 89.4 |
|  | ONE-PEACE \[98\] | 92.6 | 94.2 | 89.3 | 88.8 | 92.2 | 83.2 | 89.2 | 89.3 |

Table 6: Performance Comparison on Referring Expression Comprehension Task.

### 3.2.6 Video Understanding

We evaluate our models on various video understanding tasks, with related benchmarks covering short videos of a few seconds to long videos of up to one hour. Table 4 presents the performance of Qwen2-VL and baseline models. Overall, Qwen2-VL demonstrates strong results across 2B, 7B, and 72B sizes, with Qwen2-VL-72B achieving the best performance on MVBench \[49\], PerceptionTest \[75\], and EgoSchema \[63\]. This showcases Qwen2-VL’s superior capabilities in video understanding tasks, and scaling up Qwen2-VL yields significant improvements. For the challenging Video-MME benchmark \[31\], which includes videos up to one hour, it is noteworthy that we limited the maximum number of frames extracted per video to 768 during evaluation, potentially impacting performance on longer videos. Future work will focus on extending Qwen2-VL to support longer sequences, thereby accommodating longer videos.

### 3.2.7 Visual Agent

Qwen2-VL is evaluated first for its ability to interact with the environment via function calls and then for its capacity to complete complex sequential decision tasks through multiple rounds of interaction. The implementation is based on the Qwen-Agent framework \[77\].

#### Function Calling

Unlike function calling in LLMs \[103, 88, 18\], function calling in LVLMs often involves extracting information from visual cues. Due to the absence of public benchmarks for evaluating the capabilities of LVLMs in function calling, we constructed our internal evaluation dataset.

To construct the evaluation dataset, we undertook the following procedures \[18\]: Scene Categorization, Image Collection, Image Content Extraction, and Question/Functions/Arguments Generation. Firstly, we classified scenes into categories based on different visual applications. Subsequently, we downloaded and meticulously selected high-quality, representative images from the internet for each category. Thereafter, utilizing an advanced LVLM \[11\], we analyzed each image to extract key visual elements and textual information. Finally, based on the content information from the images, we used an advanced LLM \[104\] to generate a series of questions that required specific functions to answer, along with specifying the input parameters needed for these function calls.

Similar to the function calling evaluation method in LLMs \[103\], we designed two metrics to evaluate the accuracy of the function selection and the correctness of the arguments input. Specifically, Type Match(TM), is calculated as the ratio of times the model successfully invoked the correct function to the total number of calls attempted. Exact Match(EM), for each function calling, we checked whether the arguments passed to the function exactly matched those recorded in the image’s content information, calculating this correctness ratio.

As shown in Table 5, the performance of Qwen2-VL in both Type Match(93.1 vs. 90.2) and Exact Match(53.2 vs. 50.0) over GPT-4o substantiates the efficacy of Qwen2-VL’s capability in function calling, thereby underscoring its significant potential for application expansion through external tool integration.

The evaluation results demonstrated that GPT-4o underperformed, primarily due to two factors: in scenarios where uncertainty arises, GPT-4o demonstrates a conservative approach by avoiding using external tools. The Optical Character Recognition (OCR) capability of GPT-4o is outperformed by Qwen2-VL, particularly in the context of Chinese characters.

#### UI Operations/Games/Robotics/Navigation

To assess Qwen2-VL’s ability to generally handle complex tasks, we conduct evaluations across multiple VL agent tasks, including mobile operations \[117, 81, 62, 80\], robotic control \[42, 84, 37, 59, 38, 35\], card games \[113\], and vision-language navigation \[5, 76\]. As these tasks need multiple actions to complete tasks, we keep the history (observation, action) through Qwen2-VL supports a 32K context length, then append each new observation image after every action, enabling continuous reasoning about subsequent steps.

**UI Operations:** we evaluate Qwen2-VL using the AITZ task \[117\], which constructs a core clean test set derived from AITW \[81\]. Based on common operation patterns of phone, we define actions such as tap, input and swipe \[81\] for Qwen2-VL to interact with on-screen icons for task completion. For example, when Qwen2-VL is tasked with finding a pizza restaurant nearby by Google Maps, it should input "pizza" in the search term, swipe to select the appropriate restaurant, and tap the corresponding link. Following the AITZ setting, we report both type match (correctness of tap, input, or swipe) and exact match (correctness of tap location, input text, or swipe direction). With the support of grounding capability on UI, Qwen2-VL surpasses GPT-4 and previous SoTA \[117, 114\].

**Robotic Control:** we evaluate Qwen2-VL on the ALFRED task \[84\] in AI2THOR \[42\]. The task requires agent to perform complex household tasks, such as toasting bread and slicing an apple to prepare a meal. To work in the virtual environment, we define high-level actions (GotoLocation, Pickup, PutDown, Open, Close, Clean, Heat, Cool, Slice) \[85\] as the action set. Moreover, agent needs to localize objects for manipulation (e.g., it can only pick up an apple if the apple is recognized). To improve the accuracy of manipulation, we integrate SAM \[41\]. ALFRED task reports task success rate (SR) (e.g., preparing dinner) and sub-goal completion metrics (GC) (e.g., whether the bread is toasted or the apple is sliced). Qwen2-VL slightly outperforms the previously specialized model ThinkBot \[59\] on the valid-unseen set.

**Card Games:** we leverage the card game environment from RL4VLM \[113\] to assess Qwen2-VL’s performance in a series of card-based games: Number Line, BlackJack, EZPoint, and Point24. Each game presents distinct challenges: (1) reaching a target number using +1 or -1 operations, (2) drawing or holding cards to compete against the dealer, (3) applying basic arithmetic operations to reach a total of 12, and (4) using arithmetic operations to achieve a total of 24. We report the success rate of the tasks. They not only evaluate agent capabilities but also require strong OCR skills to recognize these cards and understand the progression of the game. Qwen2-VL demonstrates superior performance across all tasks.

**Vision-Language Navigation:** we evaluate Qwen2-VL on the Vision-and-Language Navigation (VLN) task using the R2R \[5\] and REVERIE \[76\]. In VLN, the model must autonomously determine the next location based on instruction, current observations. We report the success rate (SR) of VLM in reaching the predetermined destination for this task. The performance of Qwen2-VL is comparable to that of GPT-4o, but both models fall significantly behind current specialized VLN models \[16, 86\]. We attribute this gap to the incomplete and unstructured map information generated by the model from multiple images. Accurately modeling maps and locations in a 3D environment remains a major challenge for multimodal models.

## 3.3 Ablation Study

In this section, we present ablation studies on image dynamic resolution, M-RoPE, and model scale. These experiments aim to provide insights into the impact of these key components on our model’s performance.

### 3.3.1 Dynamic Resolution

| **Strategy** | **Average Image Tokens** | **InfoVQA<sub>val</sub>** | **RealWorldQA** | **OCRBench** | **MMMU** |
|:--:|:--:|:--:|:--:|:--:|:--:|
| Fixed Image Tokens | 64 | 28.85 | 56.47 | 572 | 53.33 |
|  | 576 | 65.72 | 65.88 | 828 | 52.78 |
|  | 1600 | 74.99 | 69.54 | 824 | 52.89 |
|  | 3136 | 77.27 | 70.59 | 786 | 53.44 |
| Dynamic Image Tokens | 1924 | 75.89 | 70.07 | 866 | 53.44 |

Table 7: Qwen2-VL-7B under fixed/dynamic image tokens. Adjusting image sizes only results in small perturbations in performance, demonstrating the robustness to varying image sizes. Moreover, the dynamic resolution strategy achieves top-tier performance while consuming fewer tokens on average, demonstrating the efficiency of our model.

![](images/fd8a9f2bf98581cd08e4c52e0c3015aa42652af82f6397b610375f94c6611530.webp)

Figure 4: Qwen2-VL-7B with different min_pixels. Small images are upscaled to surpass a specified min_pixels threshold before input into the model. Increasing the image size within a reasonable range shows enhanced performance on perceptual tasks like InfoVQA, HallusionBench, and OCRBench.

As shown in Table 7, we compare the performance between dynamic resolution and fixed resolution. For fixed resolution, we resize the images to ensure a constant number of image tokens being input to the model, rather than resizing to a specific height and width, as this would distort the original aspect ratio. For dynamic resolution, we only set min_pixels$=100\times28\times28$ and max_pixels$=16384\times28\times28$, allowing the number of image tokens depend primarily on the image’s native resolution. It can be observed that adjusting image sizes only results in small perturbations in performance, demonstrating the model robustness to varying image sizes. Moreover, dynamic resolution approach is more efficient. We can observe that no single fixed resolution achieves optimal performance across all benchmarks. In contrast, the dynamic resolution approach consistently achieves top-tier performance while consuming fewer tokens on average.

Additionally, we observe that merely increasing the image size does not always lead to improved performance. It is more important to choose an appropriate resolution for different images. As detailed in Figure 4, we upscale small images to surpass a specified min_pixels threshold. Evaluations on upscaled images shows enhanced performance on perceptual tasks like InfoVQA, HallusionBench, and OCRBench. We attribute these gains to increased computational load. However, for OCRBench, a too-high min_pixels value leads to a severe performance decline. This is likely because OCRBench contains numerous extremely small images, and excessive enlargement causes these images to deviate from the training data distribution, turning them into out-of-distribution samples. In contrast, the effect of increasing min_pixels on the MMMU benchmark is negligible. We hypothesize that the performance bottleneck in MMMU is more related to the model’s reasoning capability rather than image resolution.

### 3.3.2 M-RoPE

|  | Image Benchmarks | Video Benchmarks |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
|  | MathVista | MMB | MMStar | RWQ | DocVQA | ChartQA | InfoVQA | TextVQA | PerceptionTest | NextQA | STAR |
| 1D-RoPE | 39.2 | 58.6 | **36.7** | **54.5** | 82.5 | 68.0 | **50.8** | 71.3 | 46.6 | 43.9 | 55.5 |
| M-RoPE | **43.4** | **60.6** | **36.7** | 53.7 | **82.8** | **68.4** | 50.3 | **71.8** | **47.4** | **46.0** | **57.9** |

Table 8: Ablation studies of M-RoPE. Compared to 1D-RoPE, using M-RoPE achieves better performance in downstream tasks, particularly in video benchmarks. RWQ means RealworldQA.

![](images/e361031533ed4d827eb29613f405d32faddfcacf8f33662b3c868611f96727ec.webp)

Figure 5: Evaluate the length extrapolation capability of Qwen2-VL-72B on Video-MME Medium Video. With the help of M-RoPE, the model demonstrated robust performance when the inference length exceeded the maximum training length of 16384 tokens.

In this subsection, we demonstrate the effectiveness of M-RoPE. First, we validate its capability on various downstream tasks. We employ Qwen2-1.5B and ViT-L as the backbone and report the results of the pre-trained models. As shown in Table 8, compared to 1D-RoPE, using M-RoPE achieves better performance in downstream tasks, particularly in video benchmarks. Furthermore, we assess the length extrapolation capability of M-RoPE on Video-MME medium-length videos. Figure 5 illustrates the performance of Qwen2-VL-72B at different inference lengths. Leveraging M-RoPE, the model demonstrates robust results across various inference lengths. Notably, despite limiting the maximum tokens per video to 16K during training, the model still exhibits exceptional performance at a maximum inference length of 80K tokens.

### 3.3.3 Model Scaling

![](images/0f6fd492b968c77c56b80418fe65948c2cc30b00286ddbf48cfed29e563a2b78.webp)

Figure 6: Model Performance Scaling Across Capabilities and Training Progress. As model size and the volume of training data increase, performance consistently improves across a range of capabilities and benchmarks.

We evaluate the performance of models of varying scales across multiple capability dimensions. Specifically, we categorize these dimensions into complex college-level problem-solving, mathematical abilities, document and table comprehension, general scenario question-answering, and video comprehension. The overall capability of a model is assessed by averaging its scores across different benchmarks associated with each dimension.

In particular, we use the MMMU \[111\] benchmark to represent college-level problem-solving ability, while the average scores from MathVista \[61\] and MathVision \[96\] serve as indicators of mathematical ability. For general scenario question-answering, we compute the average score across the RealWorldQA \[100\], MMBench-V1.1 \[56\], MMT-Bench \[109\], HallBench \[32\], MMVet \[110\], and MMStar \[15\] benchmarks. Document and table comprehension capability is reflected through the average score from benchmarks like DocVQA \[66\], InfoVQA \[66\], ChartQA \[65\], TextVQA \[87\], OCRBench \[57\], and MTVQA \[92\]. Lastly, video comprehension ability is measured by averaging scores across MVBench \[49\], PerceptionTest \[75\], EgoSchema \[63\], and Video-MME \[31\].

As illustrated in Figure 6(a), there is a consistent improvement in performance with increasing model size, particularly with respect to mathematical abilities, which show a positive correlation with the number of model parameters. On the other hand, for optical character recognition (OCR)-related tasks, even smaller-scale models exhibit relatively strong performance.

As shown in Figure 6(b), we visualize the relationship between model performance and the number of training tokens during the second stage of pretraining for Qwen2-VL-7B. As the number of training tokens increases, the model performance improves; however, performance on vision question answering (VQA) tasks exhibits some fluctuation. In contrast, for tasks such as AI2D \[40\] and InfoVQA \[66\]—both of which involve understanding textual and graphical information in images—the model performance shows steady improvement as training data is augmented.

# 4 Conclusion

We have presented the Qwen2-VL series, the versatile large vision-language models, including three open-weight models with total parameter counts of 2, 8, and 72 billion. Qwen2-VL matches the performance of top-tier models like GPT-4o and Claude3.5-Sonnet in a range of multimodal scenarios, surpassing all other open-weight LVLM models. Qwen2-VL series introduces naive dynamic resolution and multimodal rotary position embedding (M-RoPE) to fuse information across modals effectively and be capable of understanding videos over 20 minutes in length. With advanced reasoning and decision-making abilities, Qwen2-VL can be integrated with devices such as mobile phones, robots, etc. Furthermore, Qwen2-VL now supports understanding multilingual texts within images, including most European languages, Japanese, Korean, Arabic, Vietnamese, and others.

We have made the Qwen2-VL model weights openly accessible, which enables researchers and developers to harness the full potential in a variety of applications and research projects. We aim to advance AI technologies and enhance their beneficial effects on society by dedicating ourselves to these endeavors.

# Acknowledgements

We express our gratitude to Juan Zhu, Fan Hong, Jie Zhang, Yong Li of Alibaba Cloud’s PAI team \[4\] for supporting the training infrastructure of Qwen2-VL. This work was also supported by Qwen LLM team \[104\], and we especially thank Na Ni, Yichang Zhang, Jianxin Ma, Bowen Yu, Zheren Fu for their data contribution and insightful discussion.

## References

[1] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. In *NeurIPS*, 2022.

[2] Alibaba-Cloud. Cloud parallel file storage (cpfs), 2024. URL <https://www.alibabacloud.com/en/product/cpfs>.

[3] Alibaba-Cloud. Object storage service (oss), 2024. URL <https://www.alibabacloud.com/en/product/object-storage-service>.

[4] Alibaba-Cloud. Pai-lingjun intelligent computing service, 2024. URL <https://www.alibabacloud.com/en/product/pai-lingjun>.

[5] Peter Anderson, Qi Wu, Damien Teney, Jake Bruce, Mark Johnson, Niko Sünderhauf, Ian Reid, Stephen Gould, and Anton Van Den Hengel. Vision-and-language navigation: Interpreting visually-grounded navigation instructions in real environments. In *CVPR*, 2018.

[6] Jason Ansel, Edward Z. Yang, Horace He, Natalia Gimelshein, Animesh Jain, Michael Voznesensky, Bin Bao, Peter Bell, David Berard, Evgeni Burovski, Geeta Chauhan, Anjali Chourdia, Will Constable, Alban Desmaison, Zachary DeVito, Elias Ellison, Will Feng, Jiong Gong, Michael Gschwind, Brian Hirsh, Sherlock Huang, Kshiteej Kalambarkar, Laurent Kirsch, Michael Lazos, Mario Lezcano, Yanbo Liang, Jason Liang, Yinghai Lu, C. K. Luk, Bert Maher, Yunjie Pan, Christian Puhrsch, Matthias Reso, Mark Saroufim, Marcos Yukio Siraichi, Helen Suk, Shunting Zhang, Michael Suo, Phil Tillet, Xu Zhao, Eikan Wang, Keren Zhou, Richard Zou, Xiaodong Wang, Ajit Mathews, William Wen, Gregory Chanan, Peng Wu, and Soumith Chintala. Pytorch 2: Faster machine learning through dynamic python bytecode transformation and graph compilation. In *ASPLOS*, 2024.

[7] Anthropic. Claude 3.5 sonnet, 2024. URL <https://www.anthropic.com/news/claude-3-5-sonnet>.

[8] Anurag Arnab, Mostafa Dehghani, Georg Heigold, Chen Sun, Mario Lučić, and Cordelia Schmid. Vivit: A video vision transformer. In *ICCV*, 2021.

[9] Lei Jimmy Ba, Jamie Ryan Kiros, and Geoffrey E. Hinton. Layer normalization. *arXiv:1607.06450*, 2016.

[10] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. Qwen technical report. *arXiv:2309.16609*, 2023.

[11] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. Qwen-vl: A frontier large vision-language model with versatile abilities. *arXiv:2308.12966*, 2023.

[12] Joao Carreira and Andrew Zisserman. Quo vadis, action recognition? a new model and the kinetics dataset. In *CVPR*, 2017.

[13] Keqin Chen, Zhao Zhang, Weili Zeng, Richong Zhang, Feng Zhu, and Rui Zhao. Shikra: Unleashing multimodal llm’s referential dialogue magic. *arXiv:2306.15195*, 2023.

[14] Lin Chen, Jisong Li, Xiaoyi Dong, Pan Zhang, Conghui He, Jiaqi Wang, Feng Zhao, and Dahua Lin. Sharegpt4v: Improving large multi-modal models with better captions. *arXiv:2311.12793*, 2023.

[15] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? *arXiv:2403.20330*, 2024.

[16] Shizhe Chen, Pierre-Louis Guhur, Makarand Tapaswi, Cordelia Schmid, and Ivan Laptev. Think global, act local: Dual-scale graph transformer for vision-and-language navigation. In *CVPR*, 2022.

[17] Tianqi Chen, Bing Xu, Chiyuan Zhang, and Carlos Guestrin. Training deep nets with sublinear memory cost. *arXiv:1604.06174*, 2016.

[18] Zehui Chen, Weihua Du, Wenwei Zhang, Kuikun Liu, Jiangning Liu, Miao Zheng, Jingming Zhuo, Songyang Zhang, Dahua Lin, Kai Chen, et al. T-eval: Evaluating the tool utilization capability step by step. *arXiv:2312.14033*, 2023.

[19] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. How far are we to gpt-4v? closing the gap to commercial multimodal models with open-source suites. *arXiv:2404.16821*, 2024.

[20] Zhe Chen, Weiyun Wang, Hao Tian, Shenglong Ye, Zhangwei Gao, Erfei Cui, Wenwen Tong, Kongzhi Hu, Jiapeng Luo, Zheng Ma, et al. Internvl2: Better than the best—expanding performance boundaries of open-source multimodal models with the progressive scaling strategy, 2024. URL <https://internvl.github.io/blog/2024-07-02-InternVL-2.0>.

[21] Wei-Lin Chiang, Zhuohan Li, Zi Lin, Ying Sheng, Zhanghao Wu, Hao Zhang, Lianmin Zheng, Siyuan Zhuang, Yonghao Zhuang, Joseph E. Gonzalez, Ion Stoica, and Eric P. Xing. Vicuna: An open-source chatbot impressing gpt-4 with 90%\* chatgpt quality, 2023. URL <https://lmsys.org/blog/2023-03-30-vicuna/>.

[22] Wenliang Dai, Junnan Li, Dongxu Li, Anthony Meng Huat Tiong, Junqi Zhao, Weisheng Wang, Boyang Li, Pascale Fung, and Steven Hoi. Instructblip: Towards general-purpose vision-language models with instruction tuning. *arXiv:2305.06500*, 2023.

[23] Tri Dao. Flashattention-2: Faster attention with better parallelism and work partitioning. In *ICLR*, 2024.

[24] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. Flashattention: Fast and memory-efficient exact attention with io-awareness. In *NeurIPS*, 2022.

[25] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim M Alabdulmohsin, et al. Patch n’pack: Navit, a vision transformer for any aspect ratio and resolution. In *NeurIPS*, 2024.

[26] Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, and Neil Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In *ICLR*, 2021.

[27] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, et al. The llama 3 herd of models. *arXiv:2407.21783*, 2024.

[28] Alex Fang, Albin Madappally Jose, Amit Jain, Ludwig Schmidt, Alexander Toshev, and Vaishaal Shankar. Data filtering networks. *arXiv:2309.17425*, 2023.

[29] FFmpeg-Developers. ffmpeg tool, 2024. URL <http://ffmpeg.org/>.

[30] Chaoyou Fu, Peixian Chen, Yunhang Shen, Yulei Qin, Mengdan Zhang, Xu Lin, Zhenyu Qiu, Wei Lin, Jinrui Yang, Xiawu Zheng, et al. Mme: A comprehensive evaluation benchmark for multimodal large language models. *arXiv:2306.13394*, 2023.

[31] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. *arXiv:2405.21075*, 2024.

[32] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. Hallusionbench: An advanced diagnostic suite for entangled language hallucination & visual illusion in large vision-language models. *arXiv:2310.14566*, 2023.

[33] Wenyi Hong, Weihan Wang, Qingsong Lv, Jiazheng Xu, Wenmeng Yu, Junhui Ji, Yan Wang, Zihan Wang, Yuxiao Dong, Ming Ding, et al. Cogagent: A visual language model for gui agents. *arXiv:2312.08914*, 2023.

[34] Shaohan Huang, Li Dong, Wenhui Wang, Yaru Hao, Saksham Singhal, Shuming Ma, Tengchao Lv, Lei Cui, Owais Khan Mohammed, Qiang Liu, et al. Language is not all you need: Aligning perception with language models. *arXiv:2302.14045*, 2023.

[35] Siyuan Huang, Zhengkai Jiang, Hao Dong, Yu Qiao, Peng Gao, and Hongsheng Li. Instruct2act: Mapping multi-modality instructions to robotic actions with large language model. *arXiv:2305.11176*, 2023.

[36] Yanping Huang, Youlong Cheng, Ankur Bapna, Orhan Firat, Dehao Chen, Mia Xu Chen, HyoukJoong Lee, Jiquan Ngiam, Quoc V. Le, Yonghui Wu, and Zhifeng Chen. Gpipe: Efficient training of giant neural networks using pipeline parallelism. In *NeurIPS*, 2019.

[37] Yuki Inoue and Hiroki Ohashi. Prompter: Utilizing large language model prompting for a data efficient embodied instruction following. *arXiv:2211.03267*, 2022.

[38] Yunfan Jiang, Agrim Gupta, Zichen Zhang, Guanzhi Wang, Yongqiang Dou, Yanjun Chen, Li Fei-Fei, Anima Anandkumar, Yuke Zhu, and Linxi Fan. Vima: General robot manipulation with multimodal prompts. *arXiv:2210.03094*, 2022.

[39] Sahar Kazemzadeh, Vicente Ordonez, Mark Matten, and Tamara Berg. Referitgame: Referring to objects in photographs of natural scenes. In *EMNLP*, 2014.

[40] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *ECCV*, 2016.

[41] Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C Berg, Wan-Yen Lo, et al. Segment anything. In *ICCV*, 2023.

[42] Eric Kolve, Roozbeh Mottaghi, Winson Han, Eli VanderBilt, Luca Weihs, Alvaro Herrasti, Matt Deitke, Kiana Ehsani, Daniel Gordon, Yuke Zhu, et al. Ai2-thor: An interactive 3d environment for visual ai. *arXiv:1712.05474*, 2017.

[43] Vijay Anand Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. Reducing activation recomputation in large transformer models. In *MLSys*, 2023.

[44] Alex Krizhevsky, Ilya Sutskever, and Geoffrey E. Hinton. Imagenet classification with deep convolutional neural networks. In *NeurIPS*, 2012.

[45] Joel Lamy-Poirier. Breadth-first pipeline parallelism. In *MLSys*, 2023.

[46] Bo Li, Peiyuan Zhang, Jingkang Yang, Yuanhan Zhang, Fanyi Pu, and Ziwei Liu. Otterhd: A high-resolution multi-modality model. *arXiv:2311.04219*, 2023.

[47] Chen Li, Yixiao Ge, Dian Li, and Ying Shan. Vision-language instruction tuning: A review and analysis. *arXiv:2311.08172*, 2023.

[48] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. *arXiv:2301.12597*, 2023.

[49] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In *CVPR*, 2024.

[50] Shen Li, Yanli Zhao, Rohan Varma, Omkar Salpekar, Pieter Noordhuis, Teng Li, Adam Paszke, Jeff Smith, Brian Vaughan, Pritam Damania, et al. Pytorch distributed: Experiences on accelerating data parallel training. In *VLDB*, 2020.

[51] Zhang Li, Biao Yang, Qiang Liu, Zhiyin Ma, Shuo Zhang, Jingxu Yang, Yabo Sun, Yuliang Liu, and Xiang Bai. Monkey: Image resolution and text label are important things for large multi-modal models. *arXiv:2311.06607*, 2023.

[52] Ziyi Lin, Chris Liu, Renrui Zhang, Peng Gao, Longtian Qiu, Han Xiao, Han Qiu, Chen Lin, Wenqi Shao, Keqin Chen, Jiaming Han, Siyuan Huang, Yichi Zhang, Xuming He, Hongsheng Li, and Yu Jiao Qiao. Sphinx: The joint mixing of weights, tasks, and visual embeddings for multi-modal large language models. *arXiv:2311.07575*, 2023.

[53] Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee. Improved baselines with visual instruction tuning. *arXiv:2310.03744*, 2023.

[54] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. *arXiv:2304.08485*, 2023.

[55] Shilong Liu, Zhaoyang Zeng, Tianhe Ren, Feng Li, Hao Zhang, Jie Yang, Chun yue Li, Jianwei Yang, Hang Su, Jun-Juan Zhu, and Lei Zhang. Grounding dino: Marrying dino with grounded pre-training for open-set object detection. *arXiv:2303.05499*, 2023.

[56] Yuan Liu, Haodong Duan, Bo Li Yuanhan Zhang, Songyang Zhang, Wangbo Zhao, Yike Yuan, Jiaqi Wang, Conghui He, Ziwei Liu, Kai Chen, and Dahua Lin. Mmbench: Is your multi-modal model an all-around player? *arXiv:2307.06281*, 2023.

[57] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xucheng Yin, Cheng lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: On the hidden mystery of ocr in large multimodal models. *arXiv:2305.07895*, 2023.

[58] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *ICLR*, 2019.

[59] Guanxing Lu, Ziwei Wang, Changliu Liu, Jiwen Lu, and Yansong Tang. Thinkbot: Embodied instruction following with thought chain reasoning. *arXiv:2312.07062*, 2023.

[60] Pan Lu, Ran Gong, Shibiao Jiang, Liang Qiu, Siyuan Huang, Xiaodan Liang, and Song-Chun Zhu. Inter-gps: Interpretable geometry problem solving with formal language and symbolic reasoning. In *ACL*, 2021.

[61] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In *ICLR*, 2024.

[62] Quanfeng Lu, Wenqi Shao, Zitao Liu, Fanqing Meng, Boxuan Li, Botong Chen, Siyuan Huang, Kaipeng Zhang, Yu Qiao, and Ping Luo. Gui odyssey: A comprehensive dataset for cross-app gui navigation on mobile devices. *arXiv:2406.08451*, 2024.

[63] Karttikeya Mangalam, Raiymbek Akshulakov, and Jitendra Malik. Egoschema: A diagnostic benchmark for very long-form video language understanding. In *NeurIPS*, 2023.

[64] Junhua Mao, Jonathan Huang, Alexander Toshev, Oana Camburu, Alan L Yuille, and Kevin Murphy. Generation and comprehension of unambiguous object descriptions. In *CVPR*, 2016.

[65] Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. *arXiv:2203.10244*, 2022.

[66] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In *WACV*, 2021.

[67] Deepak Narayanan, Mohammad Shoeybi, Jared Casper, Patrick LeGresley, Mostofa Patwary, Vijay Korthikanti, Dmitri Vainbrand, Prethvi Kashinkunti, Julie Bernauer, Bryan Catanzaro, Amar Phanishayee, and Matei Zaharia. Efficient large-scale language model training on GPU clusters using megatron-lm. In *SC*, 2021.

[68] Nvidia. Apex, 2024. URL <https://github.com/NVIDIA/apex>.

[69] Nvidia. Cuda, 2024. URL <https://developer.nvidia.com/cuda-toolkit>.

[70] OpenAI. Gpt-4 technical report. *arXiv:2303.08774*, 2023.

[71] OpenAI. Gpt-4v(ision) system card, 2023. URL <https://openai.com/research/gpt-4v-system-card>.

[72] Openai. Chatml documents, 2024. URL <https://github.com/openai/openai-python/blob/main/chatml.md>.

[73] OpenAI. Hello gpt-4o, 2024. URL <https://openai.com/index/hello-gpt-4o>.

[74] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, Alban Desmaison, Andreas Köpf, Edward Z. Yang, Zachary DeVito, Martin Raison, Alykhan Tejani, Sasank Chilamkurthy, Benoit Steiner, Lu Fang, Junjie Bai, and Soumith Chintala. Pytorch: An imperative style, high-performance deep learning library. In *NeurIPS*, 2019.

[75] Viorica Patraucean, Lucas Smaira, Ankush Gupta, Adria Recasens, Larisa Markeeva, Dylan Banarse, Skanda Koppula, Mateusz Malinowski, Yi Yang, Carl Doersch, et al. Perception test: A diagnostic benchmark for multimodal video models. In *NeurIPS*, 2024.

[76] Yuankai Qi, Qi Wu, Peter Anderson, Xin Wang, William Yang Wang, Chunhua Shen, and Anton van den Hengel. Reverie: Remote embodied visual referring expression in real indoor environments. In *CVPR*, 2020.

[77] Alibaba Group Qwen Team. Qwen-agent framework, 2024. URL <https://github.com/QwenLM/Qwen-Agent>.

[78] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *ICML*, 2021.

[79] Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. Zero: memory optimizations toward training trillion parameter models. In *SC*, 2020.

[80] Christopher Rawles, Sarah Clinckemaillie, Yifan Chang, Jonathan Waltz, Gabrielle Lau, Marybeth Fair, Alice Li, William Bishop, Wei Li, Folawiyo Campbell-Ajala, et al. Androidworld: A dynamic benchmarking environment for autonomous agents. *arXiv:2405.14573*, 2024.

[81] Christopher Rawles, Alice Li, Daniel Rodriguez, Oriana Riva, and Timothy Lillicrap. Androidinthewild: A large-scale dataset for android device control. In *NeurIPS*, 2024.

[82] Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, and Tri Dao. Flashattention-3: Fast and accurate attention with asynchrony and low-precision. *arXiv:2407.08608*, 2024.

[83] Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. *arXiv:1909.08053*, 2019.

[84] Mohit Shridhar, Jesse Thomason, Daniel Gordon, Yonatan Bisk, Winson Han, Roozbeh Mottaghi, Luke Zettlemoyer, and Dieter Fox. Alfred: A benchmark for interpreting grounded instructions for everyday tasks. In *CVPR*, 2020.

[85] Mohit Shridhar, Xingdi Yuan, Marc-Alexandre Côté, Yonatan Bisk, Adam Trischler, and Matthew Hausknecht. Alfworld: Aligning text and embodied environments for interactive learning. *arXiv:2010.03768*, 2020.

[86] Gunnar A Sigurdsson, Jesse Thomason, Gaurav S Sukhatme, and Robinson Piramuthu. Rrex-bot: Remote referring expressions with a bag of tricks. In *IROS*, 2023.

[87] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards vqa models that can read. In *CVPR*, 2019.

[88] Venkat Krishna Srinivasan, Zhen Dong, Banghua Zhu, Brian Yu, Damon Mosk-Aoyama, Kurt Keutzer, Jiantao Jiao, and Jian Zhang. Nexusraven: a commercially-permissive language model for function calling. In *NeurIPS Workshop*, 2023.

[89] Jianlin Su. Transformer upgrade path: 4. rotary position encoding for two-dimensional positions, 2021. URL <https://www.spaces.ac.cn/archives/8397>.

[90] Jianlin Su. Transformer upgrade path: 17. insights into multimodal positional encoding, 2024. URL <https://spaces.ac.cn/archives/10040>.

[91] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. In *Neurocomputing*, 2024.

[92] Jingqun Tang, Qi Liu, Yongjie Ye, Jinghui Lu, Shu Wei, Chunhui Lin, Wanqing Li, Mohamad Fitri Faiz Bin Mahmood, Hao Feng, Zhen Zhao, Yanjie Wang, Yuliang Liu, Hao Liu, Xiang Bai, and Can Huang. Mtvqa: Benchmarking multilingual text-centric visual question answering. *arXiv:2405.11985*, 2024.

[93] Gemini Team, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: A family of highly capable multimodal models. *arXiv:2312.11805*, 2023.

[94] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and efficient foundation language models. *arXiv:2302.13971*, 2023.

[95] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. *arXiv:2307.09288*, 2023.

[96] Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. *arXiv:2402.14804*, 2024.

[97] Peng Wang, An Yang, Rui Men, Junyang Lin, Shuai Bai, Zhikang Li, Jianxin Ma, Chang Zhou, Jingren Zhou, and Hongxia Yang. Ofa: Unifying architectures, tasks, and modalities through a simple sequence-to-sequence learning framework. In *ICML*, 2022.

[98] Peng Wang, Shijie Wang, Junyang Lin, Shuai Bai, Xiaohuan Zhou, Jingren Zhou, Xinggang Wang, and Chang Zhou. One-peace: Exploring one general representation model toward unlimited modalities. *arXiv:2305.11172*, 2023.

[99] Weihan Wang, Qingsong Lv, Wenmeng Yu, Wenyi Hong, Ji Qi, Yan Wang, Junhui Ji, Zhuoyi Yang, Lei Zhao, Xixuan Song, et al. Cogvlm: Visual expert for pretrained language models. *arXiv:2311.03079*, 2023.

[100] X.AI. Grok-1.5 vision preview. <https://x.ai/blog/grok-1.5v>, 2024.

[101] X.AI. Grok-2 beta release. <https://x.ai/blog/grok-2>, 2024.

[102] B. Yan, Yi Jiang, Jiannan Wu, D. Wang, Ping Luo, Zehuan Yuan, and Huchuan Lu. Universal instance perception as object discovery and retrieval. In *CVPR*, 2023.

[103] Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. Berkeley function calling leaderboard, 2024. URL <https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html>.

[104] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, et al. Qwen2 technical report. *arXiv:2407.10671*, 2024.

[105] Zhengyuan Yang, Linjie Li, Kevin Lin, Jianfeng Wang, Chung-Ching Lin, Zicheng Liu, and Lijuan Wang. The dawn of lmms: Preliminary explorations with gpt-4v (ision). *arXiv:2309.17421*, 2023.

[106] Yuan Yao, Tianyu Yu, Ao Zhang, Chongyi Wang, Junbo Cui, Hongji Zhu, Tianchi Cai, Haoyu Li, Weilin Zhao, Zhihui He, et al. Minicpm-v: A gpt-4v level mllm on your phone. *arXiv:2408.01800*, 2024.

[107] Qinghao Ye, Haiyang Xu, Guohai Xu, Jiabo Ye, Ming Yan, Yiyang Zhou, Junyang Wang, Anwen Hu, Pengcheng Shi, Yaya Shi, et al. mplug-owl: Modularization empowers large language models with multimodality. *arXiv:2304.14178*, 2023.

[108] Qinghao Ye, Haiyang Xu, Jiabo Ye, Ming Yan, Haowei Liu, Qi Qian, Ji Zhang, Fei Huang, and Jingren Zhou. mplug-owl2: Revolutionizing multi-modal large language model with modality collaboration. *arXiv:2311.04257*, 2023.

[109] Kaining Ying, Fanqing Meng, Jin Wang, Zhiqian Li, Han Lin, Yue Yang, Hao Zhang, Wenbo Zhang, Yuqi Lin, Shuo Liu, Jiayi Lei, Quanfeng Lu, Runjian Chen, Peng Xu, Renrui Zhang, Haozhe Zhang, Peng Gao, Yali Wang, Yu Qiao, Ping Luo, Kaipeng Zhang, and Wenqi Shao. Mmt-bench: A comprehensive multimodal benchmark for evaluating large vision-language models towards multitask agi. *arXiv:2404.16006*, 2024.

[110] Weihao Yu, Zhengyuan Yang, Linjie Li, Jianfeng Wang, Kevin Lin, Zicheng Liu, Xinchao Wang, and Lijuan Wang. Mm-vet: Evaluating large multimodal models for integrated capabilities. In *ICML*, 2024.

[111] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. *arXiv:2311.16502*, 2023.

[112] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Ming Yin, Botao Yu, Ge Zhang, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. *arXiv preprint arXiv:2409.02813*, 2024.

[113] Yuexiang Zhai, Hao Bai, Zipeng Lin, Jiayi Pan, Shengbang Tong, Yifei Zhou, Alane Suhr, Saining Xie, Yann LeCun, Yi Ma, et al. Fine-tuning large vision-language models as decision-making agents via reinforcement learning. *arXiv:2405.10292*, 2024.

[114] Zhuosheng Zhan and Aston Zhang. You only look at screens: Multimodal chain-of-action agents. *arXiv:2309.11436*, 2023.

[115] Biao Zhang and Rico Sennrich. Root mean square layer normalization. In *NeurIPS*, 2019.

[116] Haotian Zhang, Haoxuan You, Philipp Dufter, Bowen Zhang, Chen Chen, Hong-You Chen, Tsu-Jui Fu, William Yang Wang, Shih-Fu Chang, Zhe Gan, and Yinfei Yang. Ferret-v2: An improved baseline for referring and grounding with large language models. *arXiv:2404.07973*, 2024.

[117] Jiwen Zhang, Jihao Wu, Yihua Teng, Minghui Liao, Nuo Xu, Xiao Xiao, Zhongyu Wei, and Duyu Tang. Android in the zoo: Chain-of-action-thought for gui agents. *arXiv:2403.02713*, 2024.

[118] Pan Zhang, Xiaoyi Dong Bin Wang, Yuhang Cao, Chao Xu, Linke Ouyang, Zhiyuan Zhao, Shuangrui Ding, Songyang Zhang, Haodong Duan, Hang Yan, et al. Internlm-xcomposer: A vision-language large model for advanced text-image comprehension and composition. *arXiv:2309.15112*, 2023.

[119] Tianyu Zhang, Suyuchen Wang, Lu Li, Ge Zhang, Perouz Taslakian, Sai Rajeswar, Jie Fu, Bang Liu, and Yoshua Bengio. Vcr: Visual caption restoration. *arXiv:2406.06462*, 2024.

[120] Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. Minigpt-4: Enhancing vision-language understanding with advanced large language models. *arXiv:2304.10592*, 2023.

# A Model Capabilities and Qualitative Examples

In this section, we present some practical examples of our Qwen2-VL.

## A.1 General Chat and OCR

The Qwen2-VL models are now more adept at accurately describing and identifying complex information within images, as well as providing detailed background and answering related questions. Besides, the text processing capabilities of the Qwen2-VL models have seen significant improvements, particularly concerning the recognition of Chinese and English text within images.

![](images/b7a11ed8c7a8875d4c1af5aba37539db6517f9efd8c3a0a58d9f1d0554d6a1b5.webp)

Figure 7: When presented with an image of cubes of different colors, the models identify their layout and the color of each cube.

![](images/554011d9d3f6453999c4b970f3cf4834802e688d36a784fd874f4c2ec7923e91.webp)

Figure 8: The model displays an adeptness in recognizing flowers in photographs.

![](images/30610569b3b1cb17af3c8d62d25942573d56ab2d74a24a748f8c6e0e12998fc3.webp)

Figure 9: Literary writing in multiple languages based on visual stimuli.

![](images/a5abd37cced7972c0a2c9eade01a42a5d792202fb15bca532a2116f82a836f8d.webp)

Figure 10: The model displays an adeptness in recognizing multilingual texts in images.

![](images/c90cb9c66bc8c747ac0d89910bacd09da5a9e32c0577022eec4a4cb3a2dac0b2.webp)

Figure 11: Recognition of dense Chinese text. The model is capable of directly converting lengthy, closely packed Chinese characters into standard English with accuracy and fluency.

![](images/b529e43808eb41efe42d277b998590e507f3ecb58e533344a46862b84c2bbd1a.webp)

Figure 12: The model displays an adeptness in recognizing multilingual texts in images. Image source: [105]

![](images/f814f1c1c0899bde9e6469fd09d565df9420c4b5ee14e19be097296df19a19f7.webp)

Figure 13: The model displays an adeptness in recognizing multilingual texts in images.

## A.2 Information extraction and Visual Reasoning

A notable advancement in the Qwen2-VL models is their enhanced visual reasoning capability. This advancement allows the models to interpret and comprehend complex representations such as flowcharts, diagrams, and other symbolic systems.

![](images/cf4f738f2462688b974c3773d7266a7fde238401bfcbb728913296923b2c02ce.webp)

Figure 14: The model displays an adeptness in solving mathematical problems. Image source: [60]

![](images/a0c98a5ca8662621e1f0969dc71a567d0edf291d64f6aa108cfc9e45143a6cc4.webp)

Figure 15: Solving a math problem. The model calculates the surface area and volume of these figures with step-by-step explanation

![image](images/bbfd1b1fa01d0429ebf97e537a50c12c1393f7dcefa4cc63fbbb424bc5e305db.webp)

Solve the algorithmic problem in the web page.

Figure 16: The model displays an adeptness in solving algorithmic problems.

![](images/c2820ed10e9f5c5bd74ba7cf4bfdeadde7cc209b5ec8d2d8b781268b5b97bbf4.webp)

Figure 17: The model displays an adeptness in recognize content from the web page.

![](images/030fa97e4a4d24d36034686765d3e4760e79609b14e6f5925ac5cde30986e5ae.webp)

Figure 18: The model displays an adeptness in OCR and mathematical reasoning.

![](images/a23e4ff4bdadc0ec05643b19c4ed7abda7f8ef09875a04918cc6d386772118d5.webp)

Figure 19: The model displays an adeptness in OCR and following formats.

![](images/37582d015db5b43d0430bf56552aff1188be7432a8ccb22a7cedede8c8c77ef3.webp)

Figure 20: The model displays an adeptness in OCR and following formats.

![](images/5a9b66bcd19d81bb20a338fee0b954a345df4f081d17812001b0ff1eaf1ca565.webp)

Figure 21: The model displays an adeptness in large images OCR.

## A.3 Video Understanding

![](images/44e25955aab149d7e5809eeb46a8364508cf0cfa9be9b0e5fd10d7ed6085165c.webp)

Figure 22: The model displays an adeptness in recognizing multi-round video chat.

![](images/7f544d02ab529cef1f35df8921b76fc0f159dcd98472cdd42f069e6efbbf935e.webp)

Figure 23: The model displays an adeptness in recognizing multi-video understanding.

## A.4 Visual Agent Capability

The Qwen2-VL also excels in location and agent tasks.

![](images/b545420e6c83dd8d98fcbe66b1dcca598b78fc9486223180f0a497b297f31937.webp)

Figure 24: Our models were able to locate specific elements within images, such as identifying the red car accurately.

![](images/c6c70e2658e045505e160a3eb38effd1aee6d4e7d7ae330341cc2a29f745da1a.webp)

Figure 25: Our model is capable of annotating and posing questions regarding the content present in webpage screenshots, demonstrating its potential as a visual agent. Image source:  [105]

![](images/21093280b99e6cb28bd5140e7b70b62a36128638753f713e5ee42c6a920caf3c.webp)

Figure 26: The model identified the destination and arrival time in the image, called the 24-hour weather query function, correctly input the destination, and extracted the weather at the arrival time from the query results, thus enabling it to answer the user’s question.

![](images/b18e8b77d7ae549b68fe821dc34e62d7cdf84ed7252c9f03bd5ea2e00ebe9234.webp)

Figure 27: The model identified the steps in the flowchart, drafted the simulation code as required while omitting the details, and then successfully executed it through the code interpreter. Image source: [27]

![](images/ad606c17f14491b93a77023696e7af0050bbd92d0cd2231aa00f3dc52f1afa5a.webp)

![](images/3ed3c2fb7fefe19b83ae7700f355d1e03587683fb7c0b109b1418e171d9f9c12.webp)

Figure 28: The model analyzed the table, and wrote the code to calculate the mean of each row in the table and to plot the results as a bar chart, which was successfully executed and visualized by the code interpreter. Image source: [27]

![image](images/7cd9eebb72f6f19ef429149249b8efe5e6de5aa6f36d65cca56bb8fbce8e8c08.webp)

Implement the formula, write the code and verify it using the code interpreter.

``` python
import numpy as np

def softmax(x):
    """Compute softmax values for each sets of scores in x."""
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=0)

def top_k(p, k):
    """Return the indices of the top k elements in the probability vector p."""
    return np.argsort(p)[-k:][::-1]

# Example input
x = np.array([1, 2, 3, 4, 5])  # Example input vector
G = lambda x: x  # Simple gating network (identity function for demonstration)
E = lambda x, i: x + i  # Simple expert functions (add the expert index to the input)
# Compute probabilities
p = softmax(G(x))
# Select top k experts
k = 3
top_experts = top_k(p, k)
# Compute output
y = np.sum([p[i] * E(x, i) for i in top_experts])
p, top_experts, y
```

(array(\[0.01165623, 0.03168492, 0.08612854, 0.23412166, 0.63640865\]), array(\[4, 3, 2\]), 31.451165958047895)

The probabilities assigned to each expert based on the input vector (**x**) are: (**p** = \[0.01165623, 0.03168492, 0.08612854, 0.23412166, 0.63640865\]).

The top (k = 3) experts selected based on these probabilities are the experts with indices 4, 3, and 2 (in descending order of probability). The output (**y**) computed as a weighted sum of the outputs of these top experts is approximately 31.4512.

This example demonstrates a simple implementation of the MoE model’s operation. In a real-world scenario, the gating network ($G$) and the experts ($E_i$) would be more complex, involving neural network layers and potentially non-linear transformations.

Figure 29: The model understood the formula, implemented the code as required, and successfully executed it in the code interpreter to obtain the results. Image source:  \[27\]

![image](images/765ee9b4e3e23a28fa53156c7cf49ded52111f0a3618d95707c7916bb040abd0.webp) You are a helpful assistant.\
\# Actions\
\## You have the following actions.\
\### Click\
Click: A quick, light fingertip press that commands, selects, or navigates through a phone’s user interface. Parameters: \[{"name": "point", "description": "The specific point of interest on the screen, marked by the coordinate (x, y)." "required": true, "schema": "string"}\]\
\### Type\
Type: Engaging with a smartphone’s interface by entering text for various purposes like messaging, searching, or command execution. Parameters: \[{ "name": "text", "description": "The text to be typed on a smartphone.", "required": true, "schema": "string"}\]\
\### Swipe\
Swipe: Touch the screen and move your finger to a new location for new content. Parameters: \["name": "direction", "description": "Determine the swipe route from the cardinal directions: up, down, left, or right." "required": true, "schema": "string", "choices": \["up", "down", "left", "right"\]\]\
\### Back\
Back: Go in reverse to the prior interface or exiting the current context Parameters: \[\]\
\### Home\
Home: Return to the device’s home screen from any application or task. Parameters: \[\]\
\### Enter\
Enter: Execute a command to confirm inputs or selections. Parameters: \[\]\
\### Done\
Done: Indicate the completion of a task. Parameters: \[\]\

\## Continuously take action until the task is completed.\
\*FUNCTION\*: The action to take, should be one of {Click,Type,Swipe,Back,Home,Enter,Done}\
\*ARGS\*: The input of the action.\
\*RESULT\*: Action results.\
\*RETURN\*: Reply based on action results. Your task is: What’s a good restaurant in San Diego?\
[Screenshot_1] The screen shows the email setup page, which is not relevant to finding a restaurant. Possible actions are to exit the em ail setup and navigate to a search engine or map application where I can look up restaurants in San Diego. \*FUNCTION\*: Home \*ARGS\*: {}\
\*RESULT\*: [Screenshot_2]\
\*RETURN\*: The screen shows the home screen with various apps, including Google Chrome and Maps which could be used to search for a restaurant in San Diego. Possible actions are to tap on the Google Chrome app to open it and then use it to search for a good restaurant in San Diego.\
\*FUNCTION\*: Click \*ARGS\*: {"point": "(687, 792)"}\
\*RESULT\*: [Screenshot_4]\
\*RETURN\*: The current screen shows search results for skateboards, which is not related to the query about finding a good restaurant in San Diego. Possible actions are to click on the Google search bar at the top of the screen and enter the correct search term "good restaurant in San Diego" to find relevant information.\
\*FUNCTION\*: Click \*ARGS\*: {"point": " (596, 213)"}\
\*RESULT\*: [Screenshot_6]\
\*RETURN\*: The current screen shows search suggestions related to skateboard speeds, which is not relevant to the query about finding a good restaurant in San Diego. Possible actions are to click on the "X" button to he correct query for finding a good restaurant in San Diego.\
\*FUNCTION\*: Click \*ARGS\*: {"point": "(927, 135)"}\
\*RESULT\*: [Screenshot_8]\
\*RETURN\*: The screen shows the Google search bar with a list of previous searches, none of which are related to finding a restauran t in San Diego. Possible actions are to type "good restaurant in San Diego" into the search bar and then press enter to perform the search.\
\*FUNCTION\*: Type \*ARGS\*: {"text": "What’s a good restaurant in San Diego?"}\
\*RESULT\*: [Screenshot_9]\
\*RETURN\*: The screen shows a list of search suggestions related to finding good restaurants in San Diego, indicating that the user has typed in a query but not yet executed it. Possible actions are to select one of the suggested searches or press enter on the keyboard to execute the current search and view the results.\
\*FUNCTION\*: Enter \*ARGS\*: {}\
\*RESULT\*: [Screenshot_10]\
\*RETURN\*: The screen shows a list of top-rated restaurants in San Diego with details such as ratings, price range, and opening hours. Possible actions are to stop and set the query as completed.\
\*FUNCTION\*: Done \*ARGS\*: {}

Figure 30: Qwen2-VL as an agent understands the query with respect to UI operation, utilizes the pre-defined actions in system message, and fulfill the task step-by-step.

![image](images/55be5aab89e46b42c386cd52e4c87e16c381a4668b354dd38de6f7169eb94c61.webp) You are a helpful assistant.\
\# Actions\
\## You have the following actions.\
\### Hit\
Hit: Get a new card. Parameters: \[\]\
\### Stand\
Stand: Stop to get a new card. Parameters: \[\]\
\## Continuously take action until the task is completed.\
\*FUNCTION\*: The action to take, should be one of {Hit,Stand}\
\*ARGS\*: The input of the action.\
\*RESULT\*: Action results.\
\*RETURN\*: Reply based on action results.

You are a blackjack player. You are observing the current game state in the image. With the given functions, your goal is to dealer by getting as close to 21 points as possible without exceeding it.\
[Screenshot_1]

I have 8 points, and the dealer has 10 points. I should hit.\
\*FUNCTION\*: Hit \*ARGS\*: {}\
\*RESULT\*:\
[Screenshot_2]\
\*RETURN\*: I have 15 points, and the dealer has 10 points. I should hit.\
\*FUNCTION\*: Hit \*ARGS\*: {}\
\*RESULT\*:\
[Screenshot_3]\
\*RETURN\*: I have 17 points, and the dealer has 10 points. I should stand.\
\*FUNCTION\*: Stand \*ARGS\*: {}\
\*RESULT\*: Dealer Card: Q, 5, Q. The total point of dealer is 25 \> 21.\
Player Card: 4, 4, 7, 2. The total point of player is 17.\
Player win!

Figure 31: Qwen2-VL recognizes these cards and utilizes Hit and Stand to play the blackjack.

[^1]: This technology was previously implemented in the internal iterations, Qwen-VL Plus and Qwen-VL MAX. We have further upgraded it in Qwen2-VL.

[^2]: <https://pytorch.org/docs/stable/notes/randomness.html>
