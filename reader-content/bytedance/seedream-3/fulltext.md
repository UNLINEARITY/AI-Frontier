---
id: bytedance:seedream-3
title: Seedream 3.0 Technical Report
source_url: https://arxiv.org/abs/2504.11346
source_sha256: aff968bdd9c7cfe897b5235c9549a2674f415285f12c7eb211fcfb73f2a95e31
ocr_sha256: 28de8e052c6b02e7c5fb2272d732290cf82e848960037bac5537a8eb6ee000d6
---

# Seedream 3.0 Technical Report

ByteDance Seed

## Abstract

We present Seedream 3.0, a high-performance Chinese-English bilingual image generation foundation model. We develop several technical improvements to address existing challenges in Seedream 2.0, including alignment with complicated prompts, fine-grained typography generation, suboptimal visual aesthetics and fidelity, and limited image resolutions. Specifically, the advancements of Seedream 3.0 stem from improvements across the entire pipeline, from data construction to model deployment. At the data stratum, we double the dataset using a defect-aware training paradigm and a dual-axis collaborative data-sampling framework. Furthermore, we adopt several effective techniques such as mixed-resolution training, cross-modality RoPE, representation alignment loss, and resolution-aware timestep sampling in the pre-training phase. During the post-training stage, we utilize diversified aesthetic captions in SFT, and a VLM-based reward model with scaling, thereby achieving outputs that well align with human preferences. Furthermore, Seedream 3.0 pioneers a novel acceleration paradigm. By employing consistent noise expectation and importance-aware timestep sampling, we achieve a 4 to 8 times speedup while maintaining image quality. Seedream 3.0 demonstrates significant improvements over Seedream 2.0: it enhances overall capabilities, in particular for text-rendering in complicated Chinese characters which is important to professional typography generation. In addition, it provides native high-resolution output (up to 2K), allowing it to generate images with high visual quality. Seedream 3.0 is now accessible on Volcano Engine $^{\alpha}$.

Official Page: https://team.doubao.com/tech/seedream3\_0

$^{\alpha}$ Model ID: Doubao-Seedream-3.0-t2i

![](images/3bbcc15c7ba0fb467541b735ba25683e46f3499e9fed217ce7daeeb23a4464fc.webp)  
Figure 1 Seedream 3.0 demonstrates outstanding performance across all evaluation aspects. Due to missing data, the Portrait result of Imagen 3 and overall result of Seedream 2.0 are represented by the average values of other models. In addition, Seedream 3.0 ranks first at Artificial Analysis Text to Image Model Leaderboard with an Arena ELO score of 1158 at 17.0K Appearances at the time of publication $^{1}$.

![](images/312cb621aa537b9cb65f6c168569d3cbba53be03ceade6ada3e3185cef929287.webp)  
Figure 2 Seedream 3.0 visualization.

## Contents

1 Introduction 4
2 Technical Details 5
2.1 Data 5
2.2 Model Pre-training 5
2.2.1 Model Architectures 5
2.2.2 Model Training Details 6
2.3 Model Post-training 7
2.3.1 Aesthetic Caption 7
2.3.2 Model Training Details 7
2.3.3 Reward Model Scaling 7
2.4 Model Acceleration 7
3 Model Performance 8
3.1 Artificial Analysis Arena 8
3.2 Comprehensive Evaluation 9
3.2.1 Human Evaluation 9
3.2.2 Automatic Evaluation 10
3.3 Text Rendering 12
3.4 Photorealistic Portrait 14
3.5 Comparison with GPT-4o 16
3.5.1 Dense Text Rendering 16
3.5.2 Image Editing 16
3.5.3 Generation Quality 18
4 Conclusion 19
A Contributions and Acknowledgments 22
A.1 Core Contributors 22
A.2 Contributors 22

## 1 Introduction

Recent advances in diffusion models $[3, 8, 10, 18, 21]$ have reshaped the landscape of image generation, propelling generative capabilities to unprecedented heights. Recently, the introduction of Seedream 2.0 has marked a significant milestone in bilingual text-to-image generation, demonstrating superior performance in capturing Chinese linguistic nuances and cultural semantics. However, our comprehensive evaluation identifies several critical challenges that may impede its wide commercial application.

\- Alignment with complicated prompts: Prompt following can be further enhanced, especially in numerical precision and multi-object spatial relationships.

\- Fine-grained typographic generation: Seedream 2.0 is still limited in generating high-fidelity small-size text characters, multi-line contextual compositions, and intricate typographic details.

\- Suboptimal visual aesthetics and fidelity: Capturing nuanced aesthetic qualities, such as the beauty of cinematic scenes and the texture of portraits, remains challenging.

\- Limited image resolutions: Fundamental models restrict native output to small resolution (e.g., $512 \times 512px$ ), necessitating reliance on post-processing super-resolution pipelines.

Our methodology introduces four key technical improvements. First, at the data stratum, we approximately doubled the dataset size with improved quality by using a new dynamic sampling mechanism, which is built on two orthogonal axes: image cluster distribution and textual semantic coherence. Second, we incorporate a number of efficient training approaches in the pre-training stage, including i) mixed-resolution training, ii) a cross-modality RoPE, iii) a representation alignment loss, iv) resolution-aware timestep sampling. This allows for better scalability and generalizability, resulting in better visual-language alignment. Third, in post-training, we utilize diverse aesthetic captions in SFT, and a VLM-based reward model to further enhance the model's overall performance. Finally, in model acceleration, we encourage stable sampling via consistent noise expectation, effectively reducing the number of function evaluations (NFE) during inference.

Compared to Seedream 2.0, Seedream 3.0 shows significant advances in multiple dimensions:

\- Comprehensive capability enhancement: Demonstrates strong user preference and significant advancements in key capabilities, including text-image alignment, compositional structure, aesthetic quality and text rendering.

\- Enhanced text rendering performance: Achieves significantly enhanced text rendering performance, particularly excelling in generating small-size text characters in both Chinese and English, and high-aesthetic long-text layouts. Seedream 3.0 represents a pioneering solution for the challenges of small-text generation and aesthetically pleasing long-text composition, outperforming human-designed templates from platforms like Canva in graphic design output.

\- Aesthetic improvement: Substantial improvement in image aesthetic quality, delivering exceptional performance in cinematic scenarios and enhanced realism in portrait generation.

\- Native high-resolution output: Offers native support for 2K resolution output, eliminating the need for post-processing. Also, compatible with higher resolutions and adaptable to diverse aspect ratios.

\- Efficient inference cost: With several model acceleration techniques, Seedream 3.0 can reduce its inference cost considerably and generates an image of 1K resolution using only 3.0 seconds (without PE), which is much faster than other commercial models.

Seedream 3.0 was integrated into multiple platforms in early April 2025, including Doubao $^{1}$ and Jimeng $^{2}$. We fervently hope that Seedream 3.0 can become a practical tool to improve productivity in all aspects of work and daily life.

$^{1}$https://www.doubao.com/chat/create-image

$^{2}$https://jimeng.jianying.com/ai-tool/image/generate

## 2 Technical Details

### 2.1 Data

In Seedream 2.0, we employ a stringent data filtering strategy that systematically excluded image data exhibiting minor artifacts, including watermarks, overlaid text, subtitles, and mosaic patterns. This strict filtering protocol significantly limited the amount of data used in the training, especially considering that such affected samples constituted a substantial portion of the original dataset (approximately 35% of the total collection). To address this limitation, Seedream 3.0 introduces an innovative defect-aware training paradigm. This paradigm includes a specialized defect detector trained on 15,000 manually annotated samples selected by an active learning engine. The detector precisely locates defect areas through bounding box predictions. When the total area of the detected defects is less than 20% of the image space (a configurable threshold), we retain these previously excluded samples while implementing mask latent space optimization. Specifically, during the diffusion loss calculation in the latent representation space, we employ a spatial attention mask mechanism to exclude feature gradients from the identified defect areas. This innovative approach expands the effective training dataset by 21.7% while maintaining model stability.

To optimize data distribution, we propose a dual-axis collaborative data sampling framework, jointly optimizing from the dimensions of visual morphology and semantic distribution. In the visual modality, we continue to use hierarchical clustering methods to ensure a balanced representation of different visual patterns. On the textual semantic level, we achieve semantic balance through term frequency and inverse document frequency (TF-IDF $[19]$ ), effectively addressing the long-tail distribution problem of descriptive texts. To further enhance the coordination of the data ecosystem, we have developed a cross-modal retrieval system that establishes a joint embedding space for image-text pairs. This system achieves state-of-the-art performance across all benchmark tests. The retrieval-enhanced framework dynamically optimizes the dataset through the following methods: (1) injecting expert knowledge via targeted concept retrieval; (2) performing distribution calibration through similarity-weighted sampling; (3) utilizing retrieved neighboring pairs for cross-modal enhancement.

### 2.2 Model Pre-training

#### 2.2.1 Model Architectures

Our core architecture design inherits from Seedream 2.0 [4], which adopts an MMDiT [3] to process the image and text tokens and capture the relationship between the two modalities. We have increased the total parameters in our base model, and introduced several improvements in Seedream 3.0, leading to enhanced scalability, generalizability, and visual-language alignment.

Mixed-resolution Training. Transformers $[23]$ natively supports variable lengths of tokens as input, which also proved to be effective in ViT-based visual recognition tasks $[2]$. In Seedream 3.0, we adopt mixed-resolution training by packing images of different aspect ratios and resolutions together at each training stage. Specifically, we first pre-train our model at an average resolution of $256^{2}$ (with various aspect ratios) and then finetune it on higher resolution images (from $512^{2}$ to $2048^{2}$ ). We also adopt size embedding as an additional condition to make the model aware of the target resolution. Mixed-resolution training significantly increases data diversity, and improves the generalizability of our model on unseen resolutions.

Cross-modality RoPE. In Seedream 2.0, we introduced Scaling RoPE to enable our model to better generalize to untrained aspect ratios and resolutions. In Seedream 3.0, we extend this technique to a Cross-modality RoPE, which further enhances the alignment of visual-text tokens. We treat the text tokens as 2D tokens with the shape of $[1, L]$ and apply a 2D RoPE $[22]$ to the text tokens. The column-wise position IDs of text tokens are assigned consecutively after the corresponding image tokens. The Cross-modality RoPE effectively models the intra-modality and cross-modality relationship, which are crucial for improving visual-text alignment and text rendering accuracy.

RLHF  
骑扫把的红发女巫，一只黑白条纹相间的猫坐在扫把上，日漫风格(A red-haired witch riding a broomstick, a black and white striped cat sitting on the broomstick, Japanese cartoon style)  
![](images/6d54eae1f1235707959b33a5b73171c2dd23cd0410e327ad7d5f2c3def03b696.webp)

![](images/3184f1804dca24626031396097dd3a8e8da8b0838a274336df2db204f62dce9c.webp)

![](images/b64544abcc09cee9c15f82da1d1bf9bfb687eca4fe3b84297fbbec2438987ad2.webp)

![](images/fcd217ea6f06b706eb34c7297cfe7a318afea97a5e89659f3208a759165903ab.webp)

![](images/fd04e03b83f111fe6e8cf3a92b4fdd4468339fb311015cc81a5b4a7f06b761bc.webp)  
粗颗粒胶片拍摄，一朵艳丽的红色大丽花挡住了黑人女模特的半张脸，她戴着珍珠耳环(Shot on grainy film, a bright red dahlia covers half of the face of a black female model wearing pearl earrings)

![](images/523ce4b63e70cbe91cbf6a5762a47f1bc5bb2c602139060ea6596d7ec68bff48.webp)

![](images/7cd3eff172e7a16c57a5fbfa63dfb41b227cd36ecead5b82e6be449f4f553816.webp)

![](images/c2185a4f1e0aead95116827cf2025660b0bb4013e2d16c6accfb2f860c8ea5fe.webp)

![](images/c0ad054c255b5d9a270b9809c578cce9dcb7e622f51a347e5000a04dba22bff6.webp)

![](images/f8ee449bb6acfee62646eaba101957addfb7bf1145102e79cbeab17555e73281.webp)

![](images/ab992183e1d2d32a277c78d0bdccfdb9c5c0d2ca3141262a3672c59d6764f7d9.webp)

![](images/fcb39786377e71ea917809bd264cd1a9bc09f244ca4af5307453444babe8e7ae.webp)

![](images/b1b2d54cae52061332eed89b3f9f0dbee5186dbecda6ffe2767b2eb768cd396f.webp)  
一只戴着棒球帽的贵宾犬，手里拿着一本字典，在黑板上写着bonez (A poodle wearing a baseball cap holding a dictionary with the word bonez written on a blackboard)

![](images/6a0e5d9234e63c62b605e656e665dd920f97d4a754f56531d49c66c7d1c8be2a.webp)

![](images/04990cde21f26ec1c015093860b16e97e1d671bf6a2783d5be7cafdc18c33305.webp)  
Figure 3 The comparison of the effects at different stages.

#### 2.2.2 Model Training Details

Training Objectives. In Seedream 3.0, we adopt flow matching [12, 13] training objective, as well as a representation alignment loss (REPA [25]):

$$
\mathcal {L} = \mathbb {E} _ {(\mathbf {x} _ {0}, \mathcal {C}) \sim \mathcal {D}, t \sim p (t; \mathcal {D}), \mathbf {x} _ {t} \sim p _ {t} (\mathbf {x} _ {t} | \mathbf {x} _ {0})} \left\| \mathbf {v} _ {\theta} (\mathbf {x} _ {t}, t; \mathcal {C}) - \frac {\mathrm{d} \mathbf {x} _ {t}}{\mathrm{d} t} \right\| _ {2} ^ {2} + \lambda \mathcal {L} _ {\mathrm{REPA}},\tag{1}
$$

where we use linear interpolant $\mathbf{x}_{t}=(1-t)\mathbf{x}_{0}+t\boldsymbol{\epsilon},\boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})$ following common practice [3, 13]. The representation alignment loss is computed as the cosine distance between the intermediate feature of our MMDiT and the feature of a pre-trained vision encoder DINOv2-L [16], with the loss weight $\lambda=0.5$. We find that introducing the representation alignment objective can accelerate the convergence of large-scale text-to-image generation.

Resolution-aware Timestep Sampling. As shown in Equation (1), the timesteps are sampled from a distribution $p(t;\mathcal{D})$ that is adaptive to dataset D. Similar to [3], we design the distribution of timesteps by first sampling from the logit-normal distribution, and then performing timestep shifting based on the training resolution. Generally speaking, when training on higher resolutions, we shift the distribution to increase sampling probability at lower SNRs. During training, we compute the average resolution of dataset D to determine the shifted timestep distribution. During inference, we compute the shift factor based on the desired resolution and aspect ratio.

![](images/2a0a913370ad2aab8cc198cd466c9ab9d19fbd87b01395d22ebb97515c0831cf.webp)

国画风格，花鸟画，墨与色相结合，细腻运笔。水墨晕染效果、写意技法，墨色、淡紫色、深绿色。传统中国画构图，流畅的线条和松散的笔触结合，轻盈自然。画面描绘了葡萄和枝蔓，葡萄在粒粒饱满、透明感十足，枝条弯曲自然，叶片繁茂。枝条和葡萄在粒中部。画面的右上角有竖排的书法字迹。水墨晕染效果，写意技法。氛围自然、宁静、传统。

![](images/06a37e4d43b812bb6602d1ca50ccebc6ba0f054ec5d662636cd603f602b51350.webp)

卡通风格的营销海报，标题为『夏日欢乐季』。画面展示了一对卡通人物坐在湖边椅子上，背景是蓝天白云和湖面，右侧物品，营造出轻松愉快的夏日氛围。配色以蓝色，绿色为主，搭配黄色点缀，整体色调明亮清新，氛围轻松愉悦。标题位于画面上方中央，使用白色手写体，搭配黄色线条装饰。标题上方是黄色手写体书写英文标题，下方白底黄字着宣传语[抽一分钱]，夏日快乐大礼包》，画面顶部有主办方标志，画面底部写着活动信息、宣传语[出门过夏天超值好物省心选和电商标识。

![](images/299c5d770cddfce98d8f30b704bd9bf4f92071b0f3d4f3d61b4f12299dab23bb.webp)  
纪实摄影风格，平视视角，一名穿灰色外套、戴口罩的人高举写有『400 YEARS』的纸板，纸板边缘有红色涂鸦，背景为模糊的。抗议人群，他们举着写有『BLACK LIVES MATTER』的标语，背景为一栋现代建筑，建筑外墙由玻璃和金属构成，纪实摄影风格，中景深浅景深，背景虚化，中心构图，自然光，强烈的社会氛围。  
Figure 4 Some examples of detailed captions that incorporate aesthetic terms.

### 2.3 Model Post-training

Similar to Seedream 2.0 [4], our post-training process consists of the following stages: Continuing Training (CT), Supervised Fine-Tuning (SFT), Human Feedback Alignment (RLHF) and Prompt Engineering (PE). We omitted the Refiner stage, because our model is capable of directly generating images at any resolution within the range from $512^{2}$ to $2048^{2}$. The comparison of the effects at different stages is shown in Figure 3.

#### 2.3.1 Aesthetic Caption

We have specifically trained multiple versions of the caption models for the data in the CT and SFT stages. As shown in Figure 4, these caption models provide accurate descriptions in professional domains such as aesthetics, style, and layout. This ensures that the model can respond more effectively to relevant prompts, thereby improving the model's controllability and its performance after prompt engineering.

#### 2.3.2 Model Training Details

To ensure that the model could achieve favorable performance across different resolutions, we apply a resolution balancing strategy to the data during the training process. This approach guaranteed an adequate sampling of training data at different resolutions, thereby enhancing the model's ability to follow prompts in various scenarios.

#### 2.3.3 Reward Model Scaling

Different from our previous Seedream 2.0, which employed CLIP as the reward model, we now utilize Vision-Language Models (VLMs) as the reward modeling framework. This change leverages VLMs' superior foundational capabilities and reward scaling potential. Inspired by generative reward modeling (RM) techniques in large language models (LLMs), we explicitly formulate instructions as queries and derive rewards from the normalized probability of the "Yes" response token. This approach effectively harnesses the knowledge embedded in preetrained LLMs while naturally benefiting from LLM scaling effects to enhance reward quality. We systematically scale the reward model from 1B to >20B parameters. Empirical results reveal the emergence of reward model scaling, indicating that increased reward model capacity correlates with improved reward modeling performance.

### 2.4 Model Acceleration

Our acceleration framework builds upon Hyper-SD $[17]$ and RayFlow $[20]$. We rethink the diffusion process by enabling each sample to follow its own adaptive generative trajectory, rather than forcing all samples through a shared path that converges to a standard Gaussian prior. In conventional diffusion models, all samples are progressively transformed into isotropic Gaussian noise, resulting in overlapping trajectories in probability space. This overlap increases randomness, reduces controllability, and introduces instability during the reverse process. Instead, we guide each data point toward an instance-specific target distribution, enabling trajectory customization per sample. This significantly reduces path collisions and improves both generation stability and sample diversity.

Consistent Noise Expectation for Stable Sampling. To ensure smooth and consistent transitions during sampling, we introduce a unified noise expectation vector, estimated from a pretrained model. This expectation serves as a global reference for all timesteps, aligning the denoising process across time. By maintaining consistent expectations, we make it possible to compress the number of sampling steps without degrading image quality. Theoretical analysis further shows that our design maximizes the probability of the forward-backward path from data to noise and back, which leads to improved sampling stability and more reliable reconstructions.

Learning to Sample Important Timesteps. In addition to redesigning the generative path, we focus on improving training efficiency. Standard training procedures for diffusion models sample timesteps uniformly, which introduces high variance in the loss and wastes computation on uninformative steps. To address this, we introduce an importance sampling mechanism that learns to focus on the most critical timesteps during training. We achieve this by combining Stochastic Stein Discrepancy $[6]$ (SSD) with a neural network that learns a data-dependent distribution over timesteps. This network predicts which time indices contribute most to reducing the training loss, allowing us to prioritize them during optimization. The result is faster convergence and more efficient use of training resources.

Our framework supports efficient few-step sampling without compromising generation quality. It follows an iterative denoising schedule with far fewer steps than unaccelerated baselines. Despite this reduction, our method achieves results that match or surpass baselines requiring 50 function evaluations—known as the Number of Function Evaluations (NFE)—across key aspects including aesthetic quality, text-image alignment, and structural fidelity. These results demonstrate the effectiveness of our trajectory design and noise consistency mechanisms in enabling high-quality synthesis with minimal computational cost. For other acceleration methods, such as Quantization, we directly follow the solution of Seedream 2.0.

## 3 Model Performance

In a publicly conducted evaluation, Seedream 3.0 ranks first among top-tier text-to-image models globally, such as GPT-4o [15], Imagen 3 [5], Midjourney v6.1 [14], FLUX1.1 Pro [11], Ideogram 3.0 [9], and others. We further conduct a rigorous expert evaluations to assess Seedream 3.0, both manually and through automated means. The results demonstrate marked improvements in Seedream 3.0 across all key performance indicators compared to the previous version, alongside superior performance against industry-leading counterparts. Notably, Seedream 3.0 exhibits achieves exceptional capabilities in two aspects: dense text rendering and photorealistic human portrait generation. See Sections 3.3 and 3.4 for detailed explanations of these two aspects, respectively. In addition, we provide a systematic comparative analysis with GPT-4o [15] in Section 3.5, exploring the capability boundaries of the two models in different fields. The overall results are presented in Figure 1.

### 3.1 Artificial Analysis Arena

Artificial Analysis $[1]$ is a leading benchmarking platform for AI models, specifically focused on image and video generation. It offers dynamic leaderboards that evaluate models based on key metrics such as output quality, generation speed, and cost, providing an objective comparison of state-of-the-art AI systems. The Text-to-Image leaderboard allows users to anonymously compare the generated images from different models. This ensures fairness, as users vote on images generated using identical prompts without knowing what the models are. Models are ranked using an ELO scoring system, which reflects user preferences to some extent.

Seedream 3.0 participated in the Artificial Analysis ranking and secured the top position overall, outperforming GPT-4o and establishing a substantial lead over other models, including Recraft V3, HiDream, Reve Image, Imagen 3 (v002), FLUX1.1 Pro, and Midjourney v6.1. Additionally, it demonstrates the best performance across most sub-dimensions, including Style categories such as General & Photorealistic, Anime, Cartoon & Illustration, and Traditional Art, as well as Subject categories such as People: Portraits, People: Groups & Activities, Fantasy, Futuristic, and Physical Spaces.

<table><tr><td>CREATOR</td><td>NAME</td><td>ARENA ELO</td><td>95% CI</td><td># APPEARANCES</td></tr><tr><td>ByteDance Seed</td><td>Seedream 3.0</td><td>1158</td><td>-6/+6</td><td>17,092</td></tr><tr><td>OpenAI</td><td>GPT-4o</td><td>1157</td><td>-5/+5</td><td>24,456</td></tr><tr><td>Recraft AI</td><td>Recraft V3</td><td>1111</td><td>-3/+3</td><td>79,861</td></tr><tr><td>HiDream</td><td>HiDream-I1-Dev</td><td>1110</td><td>-5/+6</td><td>17,944</td></tr><tr><td>Reve</td><td>Reve Image (Halfmoon)</td><td>1097</td><td>-5/+5</td><td>21,875</td></tr><tr><td>Ideogram</td><td>Ideogram 3.0</td><td>1093</td><td>-6/+5</td><td>19,073</td></tr><tr><td>Google</td><td>Imagen 3 (v002)</td><td>1089</td><td>-4/+4</td><td>28,109</td></tr><tr><td>Black Forest Labs</td><td>FLUX1.1 [pro]</td><td>1083</td><td>-3/+3</td><td>82,847</td></tr><tr><td>Black Forest Labs</td><td>FLUX.1 [pro]</td><td>1068</td><td>-3/+3</td><td>92,260</td></tr><tr><td>MiniMax</td><td>Image-01</td><td>1050</td><td>-5/+5</td><td>22,056</td></tr><tr><td>Midjourney</td><td>Midjourney v6.1</td><td>1047</td><td>-3/+3</td><td>90,268</td></tr></table>

Figure 5 Results from Artificial Analysis Arena.

### 3.2 Comprehensive Evaluation

#### 3.2.1 Human Evaluation

A larger evaluation benchmark is established to conduct a more comprehensive evaluation of Seedream 3.0 in different scenarios. This benchmark, named Bench-377, is made up of 377 prompts. In addition to examining basic dimensions such as text-to-image alignment, structure plausibility, and aesthetic sense, the design of prompts also takes into account the usage scenarios. We consider five main scenarios: cinematic, arts, entertainment, aesthetic design, and practical design. We propose the practical design category as Seedream 3.0 is proved to be helpful in assisting routine work and studying. For example, it can provide support in tasks such as icon arrangements in slides and illustration design in handwriting newspapers.

A systematic evaluation by human experts of text-to-image models was performed based on Bench-377. The evaluation is carried out using three basic criteria: text-image alignment, structural correction, and aesthetic quality. The specific results for the five usage scenarios are presented in Figure 6. Seedream 3.0 significantly outperforms Seedream 2.0 and competing models across text-image alignment and structural fidelity. Notably, it achieves an overall score higher than that of Midjourney in terms of aesthetic performance. Moreover, it is notably superior to it in the design category, though it lags slightly behind in categories such as art. While Imagen 3 also demonstrates competent performance in text-image alignment and structure, it underperforms in aesthetic evaluation. Midjourney exhibits superior aesthetic capabilities but shows limited proficiency in functional alignment and structural fidelity.

![](images/4fb79cc184eb133e02f7334616c10fee2fa24f2e3bf98e922fbecec2025a33de.webp)  
Figure 6 Human evaluation results.

Table 1 Preference evaluation with different metrics.

<table><tr><td>Metirc</td><td>FLUX1.1</td><td>Ideogram 2.0</td><td>MJ v6.1</td><td>Imagen 3</td><td>Seedream 2.0</td><td>Seedream 3.0</td></tr><tr><td>EvalMuse</td><td>0.617</td><td>0.632</td><td>0.583</td><td>0.680</td><td>0.684</td><td>0.694</td></tr><tr><td>HPSv2</td><td>0.2946</td><td>0.2932</td><td>0.2850</td><td>0.2951</td><td>0.2994</td><td>0.3011</td></tr><tr><td>MPS</td><td>13.11</td><td>13.01</td><td>13.67</td><td>13.33</td><td>13.61</td><td>13.93</td></tr><tr><td>Internal-Align</td><td>27.75</td><td>27.92</td><td>28.93</td><td>28.75</td><td>29.05</td><td>30.16</td></tr><tr><td>Internal-Aes</td><td>25.15</td><td>26.40</td><td>27.07</td><td>26.72</td><td>26.97</td><td>27.68</td></tr></table>

Figures 7,8,9, and 10 illustrate how enhanced fundamental capabilities facilitate the generation of diverse scenarios. Improved text-to-image alignment enables more precise representation of user intentions. For example, the lively depiction of micro-expressions improves the portrayal of a movie's atmosphere. Precise understanding and expression of complex descriptions and specialized terms, such as "three-view", effectively fulfill users' design requirements. These capabilities are fundamentally supported by enhanced structural stability and aesthetic quality. For example, the integrity of the limbs in dynamic motions, the detailed presentation of small objects, as well as improved capabilities in color, lighting, texture, and composition are all instrumental to the high availability of Seedream 3.0.

#### 3.2.2 Automatic Evaluation

In accordance with the automatic evaluation of the previous version, we assess the text-to-image generation model based on two criteria: text-image alignment and image quality. Seedream 3.0 consistently ranks first across all benchmarks.

For automatic evaluation for text-to-image alignment, we mainly focus on EvalMuse $[7]$, which exhibits relatively good consistency with human evaluations across multiple benchmarks. Seedream 3.0 outperforms other models as shown in Table 1. Further analysis in the fine-grand dimension shows that, compared to Seedream 2.0, Seedream 3.0 has improvements in most dimensions, especially in terms of objects, activities, locations, food, and space. To align with the previous reported results, Ideogram 2.0 is included in the assessment here and subsequent chapters.

For image quality evaluation, we reuse two external metrics, HPSv2 $[24]$ and MPS $[26]$, and two internal evaluation models, Internal-Align and Internal-Aes. Seedream 3.0 ranks first in all metrics as shown in Table 1. In the aesthetic evaluation, which includes MPS and our in-house aesthetic evaluation models, Seedream 3.0 outperforms Midjourney, while Seedream 2.0 didn't in previous assessments. At the same time, in terms of the HPSv2 index, Seedream3.0 exceeds 0.3 for the first time, indicating that our model has excellent consistency with human preferences.

![](images/cf02b85bca95bfed2534bfc5e8b2ca9d02b6f8eb2ee7630278d161bc9710918a.webp)  
Seedream 2.0

![](images/c91f63224bed8104c85956ff9de1d69f0e1fc9a04298a81bc60e044f19213b4c.webp)  
Seedream 3.0

![](images/8acde4c46f55297d8b000cda147b4fe1484a7054220cb0c19c241aef576a66ad.webp)

Ideogram 3.0  
![](images/13d0e39c9fec57f0dc12b3943fcf6cf71174ae3dfe4e23bc78784d3f3b0272ff.webp)  
Midjourney v6.1

Figure 7 Alignment Comparison. Prompt: Two boys are in the haunted house. The boy in the front looks frightened, while the boy behind appears calm.  
![](images/784fbc22ae2a01c7b20e76a5a8822f7db8a7fe765033527f43373197b64b7a30.webp)  
Seedream 3.0

![](images/c2b6e80a412b68880c9042f7ea57acd0fbefd8191f57b8c47fcbbe9dce7efc6a.webp)  
Midjourney v6.1

![](images/429517cffd1036ad5f17e561e7291e2c6381dbba6f9489e7e3efb0a0f03be49f.webp)  
Ideogram 3.0  
Figure 8 Structure Comparison. Prompt: Two 14-year-old boys, dressed in Y2K style, perform a one-handed ground move on stage as part of a breakdancing routine. Warning: These images may cause discomfort.

![](images/98b048bb30e0000d40a4f5d2a4aacd36b89af0b2a55c7f2cba28a0716cc6408b.webp)

![](images/a177ea6fab8e39d08f3cb2bdcaaf070c5694bd8c918b4f13d8d9ee840216c073.webp)  
Seedream 3.0  
Seedream 2.0

![](images/3761998b862fe1f93e2823bb9ae01116e3efe9343dce3c1ffa9ea2cf1d6d9261.webp)  
FLUX-1.1 Pro

![](images/708329a51bd27260ba68a6299856dd4bd5441b979a3e1b3ee8dd7903b3387e20.webp)  
Midjourney v6.1

![](images/8737876b95a799946ea68818bc63a907386dfa8241fc48a8dccf3bf09f205c6c.webp)  
Imagen3

Figure 9 Aesthetic Comparison. Prompt: A girl, one eye is purple, and the hair on that side is blue. The other eye is blue, and the hair on that side is purple. realistic.  
![](images/dbf19551c1c62324b69097ea58db46f3006f357cb99c16514200220c1edf47ca.webp)

![](images/630e9cf872d39442e99170237978342cac9ab86c4ac6f32a142782e41768d49a.webp)

![](images/a6057b54bcb41bbde520dbd2230218f0591ecb8ee5ea96b127a645ecf06dc69d.webp)

![](images/0bcd083a560cc1f3068cddd81a1642d0a6e62828733d6b18b2d265d0ce104f57.webp)

![](images/0ba6ffd9cd8d766608cf9038fad0f8e0ee6bc102afe0b1b00d46487918ed8586.webp)

![](images/2fc437980a1292171daba110e4c23dc96b584a758551d0f224a945b771f94c6c.webp)  
Seedream 3.0

![](images/1343e087444a527744216c9fe013832f177f31a81a8a3f877cde3090bf884402.webp)  
Seedream 2.0

![](images/f357148e32977f5878e4192fe278b91376a8954dc4b35b6d26dc99a4dfbe994f.webp)  
Imagen3

![](images/27cbbec508bd2a37410265aef260c4df542afe0f9e8179c0c999f9ac2354e451.webp)  
Midjourney v6.1

![](images/8cf9b8a7a23cccb170266650daa5a80a647dcc17216cec8bb6b935cc2d728186.webp)  
Ideogram 3.0

Figure 10 Design Comparison. Top Prompt: Sticker Series Design: Sticker 1: A monkey is grinning with the text “Happy” below. Sticker 2: The monkey wears sunglasses with the text “Cool” below. Sticker 3: The monkey is holding a flower with a shy expression, with the text “Shy” below. Sticker 4: The monkey looks surprised, with the text “Surprise” below. Bottom Prompt: Chibi character, girl, full body, street dance, three-view drawing.

### 3.3 Text Rendering

Seedream 2.0's text rendering, particularly for Chinese characters, has garnered widespread acclaim from users. In Seedream 3.0, we have further optimized this capability and conducted thorough evaluations. Our text evaluation benchmark comprises 180 Chinese prompts and 180 English prompts, covering a diverse range of categories, including logo designs, posters, electronic displays, printed text, and handwritten text.

![](images/946624d25785ae5c1ba4121ce7e8aa2e5373ede1be09b79884a30bf1656f0cbc.webp)

![](images/6d831dbe706e7dfb77f7f3dd335a846875481436a0b1e50ad34ae6b819e5107a.webp)

![](images/90ab6c3c550dd0ef72a4e075c46abef699e69d5b3293412c53c24e78bd4f9816.webp)  
Figure 11 Text Rendering Evaluation.  
Figure 12 Text Rendering comparisons. Prompt: A captivating and vibrant image, 3D render, featuring seven colorful, ornate felt mugs, each adorned with a heart and displaying bold text representing the days of the week: "lunes", "martes", "mircoles", "jueves", "viernes", "sbado", "domingo". These lively mugs are filled with whimsical felt smoke, and they elegantly float in a dreamy, enchanting atmosphere. The diverse array of floating flowers adds depth and dimension to the scene, while the soft baby blue background harmoniously complements the design. fashion, illustration, typography, 3d render, painting.

One perception-based metric, availability rate, and two statistics-based metrics, text accuracy rate and hit rate, are employed to evaluate text rendering capability. The availability rate refers to the proportion of images deemed acceptable when text rendering is generally correct, taking into account the integration of text with other content and the overall aesthetic quality. The objective metrics are defined as follows:

• Text accuracy rate is defined as:

$$
R _ {a} = \left(1 - \frac {N _ {e}}{N}\right) \times 100 \%
$$

![](images/02bbf7cf77dbc6e4e5d876f938dbf11360d3cf645b1d71a6b0848c17c16dffb8.webp)  
Figure 13 Text Rendering by Seedream 3.0.

where N represents the total number of target characters, and $N_{e}$ denotes the minimum edit distance between the rendered text and the target text.

• Text hit rate is defined as:

$$
R _ {h} = \frac {N _ {c}}{N} \times 100 \%
$$

where $N_{c}$ represents the number of characters correctly rendered in the output.

Figure 11 demonstrates that Seedream 3.0 achieves superior text rendering performance compared to existing models, including its predecessor (Seedream 2.0). The system achieves a 94% text availability rate for both Chinese and English characters, effectively eliminating text rendering as a limiting factor in image generation. Notably, Chinese text availability shows an improvement of 16% over Seedream 2.0. The nearly equivalent values of availability and hit rates further indicate minimal occurrence of layout or medium-related rendering errors. These results validate the effectiveness of our native text rendering approach compared to post-processing composition methods and external plugin solutions.

In addition to the overall improvement in availability rate, it is crucial to highlight the exceptional performance of Seedream 3.0 in rendering dense text. Dense text, characterized by long passages with a high density of small characters, such as greetings with numerous words, has posed a challenge for previous models. In contrast, Seedream 3.0 shows significant advancements in handling such fine characters. As illustrated in Figures 12 and 13, Seedream 3.0 excels in both the precision of small character generation and the naturalness of text layout. For comparison, GPT-4o, another model known for its dense text rendering capabilities, will be evaluated in the following sections.

### 3.4 Photorealistic Portrait

The overly synthetic appearance of AI-generated images, especially in portraits, has long been a criticism of Text-to-Image models. Issues like overly smooth skin and an oily texture make the generated images appear artificial.

To comprehensively assess Seedream 3.0's performance in this area, we construct a portrait evaluation set comprising 100 prompts. These prompts focus on various aspects of portrait generation, including expressions, postures, angles, hair features, skin texture, clothing, and accessories. The evaluation follows an Elo battle approach, where participants are asked to select their preferred portraits generated by different models and justify their choice. The evaluation criteria focus on two primary dimensions: realism and emotion. Competitors include Seedream 3.0, Seedream 2.0, Midjourney v6.1, FLUX-Pro 1.1, and the recently updated Ideogram 3.0, known for its photorealistic generation. To ensure a fair comparison, multiple rounds of image generation are performed for Midjourney v6.1 to ensure a realistic result, avoiding those that are overly artistic or abstract.

![](images/d9920bafeb18a2dc50a9485d54a851592a139c0c51d6ce75ca7311bc5009d156.webp)  
Figure 14 Photorealistic Portrait Evaluation.

After a public evaluation involving over 50,000 battle rounds, we obtain the results as shown in Figure 14. Note that some model variants are not displayed. Seedream 3.0 and Midjourney v6.1 both rank first, significantly outperforming other models. Examples in Figure 15 demonstrate that Seedream 3.0 effectively eliminates the artificial appearance. In portrait generation, the skin textures now exhibit realistic features such as wrinkles, fine facial hair, and scars, closely resembling natural human skin. Meanwhile, Seedream 3.0 can still generate flawless skin textures when prompted. Additionally, while the texture of portraits generated by Midjourney v6.1 appears slightly inferior to Seedream 3.0, it excels in conveying emotional expressions, contributing to its high ranking. Future versions will aim to further enhance both aspects.

![](images/e3dfe9b6c6473768673fcae35ed939ff0b4361ab5fd451345e996cc97a3c0327.webp)  
Figure 15 Realistic Portrait comparisons.

![](images/129d50d1c796012f85bab8c7a2c1ff74ab5e26705a0a92480c7731319568793e.webp)  
Figure 16 Human Portraits from Seedream 3.0 with higher resolution. High resolution provides enhanced texture and clarity.

We especially highlight that Seedream 3.0 can directly generate images with higher resolution, like $2048 \times 2048$, further enhancing portrait texture. Some examples of Seedream 3.0 can be found in Figure 16. The quality of generated portraits shows promising progress toward professional photography standards, bringing significant new possibilities for the application.

### 3.5 Comparison with GPT-4o

Recently, GPT-4o has introduced an impressive image generation function, which features exceptionally powerful multi-modal capabilities. Due to the absence of an API for large-scale image generation, a systematic evaluation has not yet been conducted. Nevertheless, a comparative analysis of selected cases reveals that GPT-4o and Seedream 3.0 each exhibit distinct strengths and weaknesses across different scenarios.

#### 3.5.1 Dense Text Rendering

GPT-4o [15] presents impressive text rendering capabilities, as evidenced by multiple examples. We generate comparable cases for comparison, as shown in Figure 17. GPT-4o excels in the accuracy of rendering small English characters and certain LaTeX symbols. However, it exhibits notable limitations in rendering Chinese fonts. In contrast, Seedream 3.0 handles dense Chinese text generation with ease and outperforms GPT-4o in terms of typesetting and aesthetic composition.

#### 3.5.2 Image Editing

Image editing tasks bridge the generation with real-world images, attracting significant attention for practical usage. GPT-4o can perform editing operations on given images based on prompt descriptions. SeedEdit, derived from Seedream, also supports such capabilities. Additionally, Gemini-2.0 recently demonstrates strong multi-modal image generation, particularly in interleaved generation and multi-round editing. This study focuses on comparing the single-round image generation capabilities of these models, as shown in Figure 18. We demonstrate that SeedEdit exhibits better ID preserving and prompt following abilities.

![](images/9a9f609b50eb4334b7c74dff7cc917ed343d68a0ad729ae4d82634f0c3bb6455.webp)

豆包文生图能力升级

准确度提升至94%，小学也能准确生成语义理解和影视质感增强，镜头更有叙事感即使是超长复杂提示词，也能准确遵循绘画风格更多元，可生成头像、梗图、盲盒等

豆包文生图能力升级

语义理解和影视质感增强，镜头更有叙事感

即使是超长复杂提示词，也能准确遵循

![](images/84a0cfa28c6f8bbdeb50694b9c0328a57bfae02e42caf069c25b83d34c77632c.webp)

![](images/9e5c7ee67739a648ee4d92b842c6aa1754a505d13fd74be2e87d48f6fbbbc85c.webp)

满江红

怒发冲冠，凭栏处、潇潇雨歇  
抬望眼，仰天长啸，壮怀激烈  
三十功名尘与土，八千里路云和月  
莫等闲，白了少年头，空悲切  
靖康耻，犹未雪。臣子恨，何时灭  
驾长车，踏破贺兰山缺。壮志饥餐胡虏肉  
笑谈渴饮匈奴血  
待从头、收拾旧山河，朝天阙

潇潇雨歉。抬暖眼，
仰天长啸，壮怀烈烈。
三十功名尘与土土，
八千里路云和月。
莫等闲，白了少年头，
空悲切。靖康耻没未雪。
臣子恨，何时灭！
驾长车，踏破贺兰山缺。
壮志饥餐胡虎肉，
笔儿温饱甸归

Figure 17 Comparisons of Text Rendering. Top for Seedream 3.0 and bottom for GPT-4o. Better to zoom in for better view.  
![](images/2e7e51a192633fc2773efe8c0a05bf6c65432df32bdb204edd3f0d4a67095299.webp)  
Figure 18 Comparisons of Image Edit. From left to right: the original image, SeedEdit 1.6, GPT-4o, and Gemini-2.0. Top Prompt: 换个蓝紫色短发. Bottom Prompt: 变成彩色图片.

These three models exhibit distinct characteristics. GPT-4o excels at fulfilling a wide range of editing requirements but tends to struggle with preserving the original image, particularly regarding IP and ID consistency. Gemini-2.0 maintains the original image at the pixel level, but often produces issues with color naturalness and image quality. SeedEdit 1.6 provides balanced performance, effectively addressing typical editing needs while maintaining a relatively high availability rate. However, it still faces limitations when handling more complex tasks, such as multi-image reference and multi-round editing. These areas will be

![](images/03cef315e1bde5fcc918507c4398340497ca2390a085fb4d25fa20de7271969d.webp)  
Figure 19 Comparisons of Text Edit. From left to right: the original image, SeedEdit, and GPT-4o. Top Prompt: 不要文字. Middle Prompt: 小熊的身前摆了一个小木牌，上面雕刻着"Merry Christmas". Bottom Prompt: 把字改成彩色毛绒材质.

improved in future versions.

We primarily compared the performance of SeedEdit and GPT-4o on text-related editing tasks. Text editing is inherently challenging, as it requires not only text rendering but also the recognition and understanding of characters within images. The ability to handle text editing tasks marks a significant advancement in controllable image generation, particularly for real images. Figure 19 illustrates examples of tasks such as text writing, removing, and modification. SeedEdit inherits the text-related capabilities of Seedream 3.0, delivering satisfying results. It can detect text in images accurately, allowing for precise deletion or modification. Additionally, when adding text, SeedEdit considers the layout and integrates the text seamlessly into the original image. In contrast, while GPT-4o can fulfill text editing requirements, it fails to preserve the original image, limiting its practical use.

#### 3.5.3 Generation Quality

Generation quality, including color, texture, clarity, and aesthetic appeal, is a critical factor in assessing text-to-image models. Seedream models have consistently demonstrated strong performance in these areas, while GPT-4o shows some shortcomings. As shown in Figure 20, images generated by GPT-4o tend to have a dark yellowish hue and exhibit significant noise, which notably impacts the usability of the generated images in various scenarios.

![](images/083db0963e56bab048263fa4413adc9151b8ee882b08d1aad4da62f1377b64cb.webp)  
Figure 20 Image Quality Comparisons. Left: Seedream 3.0, Right: GPT-4o.

## 4 Conclusion

In this paper, we have introduced Seedream 3.0, which employs several innovative strategies to address existing challenges, including limited image resolutions, complex attributes adherence, fine-grained typography generation, and suboptimal visual aesthetics and fidelity. Through system-level upgrades in data construction, model pretraining, post-training, and model acceleration, Seedream 3.0 has achieved comprehensive improvements in multiple aspects compared to our previous version. Seedream 3.0 provides native high-resolution output, comprehensive capability, superior text rendering quality, enhanced visual appeal, and extreme generation speed. With its integration into platforms like Doubao and Jimeng, Seedream 3.0 exhibits strong potential to become a powerful productivity tool across various work and daily life scenarios.

## References

[1] artificialanalysis.ai. artificialanalysis. https://artificialanalysis.ai/text-to-image/arena?tab=Leaderboard, 2025.

[2] Mostafa Dehghani, Basil Mustafa, Josip Djolonga, Jonathan Heek, Matthias Minderer, Mathilde Caron, Andreas Steiner, Joan Puigcerver, Robert Geirhos, Ibrahim M Alabdulmohsin, et al. Patch n'pack: Navit, a vision transformer for any aspect ratio and resolution. Advances in Neural Information Processing Systems, 36:2252–2274, 2023.

[3] Patrick Esser, Sumith Kulal, Andreas Blattmann, Rahim Entezari, Jonas Müller, Harry Saini, Yam Levi, Dominik Lorenz, Axel Sauer, Frederic Boesel, et al. Scaling rectified flow transformers for high-resolution image synthesis. In Forty-first International Conference on Machine Learning, 2024.

[4] Lixue Gong, Xiaoxia Hou, Fanshi Li, Liang Li, Xiaochen Lian, Fei Liu, Liyang Liu, Wei Liu, Wei Lu, Yichun Shi, et al. Seedream 2.0: A native chinese-english bilingual image generation foundation model. arXiv preprint arXiv:2503.07703, 2025.

[5] Google. Imagen 3. https://labs.google/fx/tools/image-fx, 2025.

[6] Jackson Gorham, Anant Raj, and Lester Mackey. Stochastic stein discrepancies. Advances in Neural Information Processing Systems, 33:17931-17942, 2020.

[7] Shuhao Han, Haotian Fan, Jiachen Fu, Liang Li, Tao Li, Junhui Cui, Yunqiu Wang, Yang Tai, Jingwei Sun, Chunle Guo, and Chongyi Li. Evalmuse-40k: A reliable and fine-grained benchmark with comprehensive human annotations for text-to-image generation model evaluation, 2024. URL https://arxiv.org/abs/2412.18150.

[8] Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models. NeurIPS, 33:6840–6851, 2020.

[9] Ideogram. Ideogram. https://about.ideogram.ai/2.0, 2024.

[10] Tero Karras, Miika Aittala, Timo Aila, and Samuli Laine. Elucidating the design space of diffusion-based generative models. NeurIPS, 35:26565–26577, 2022.

[11] Black Forest Labs. Flux. https://github.com/black-forest-labs/flux, 2023.

[12] Yaron Lipman, Ricky TQ Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. Flow matching for generative modeling. arXiv preprint arXiv:2210.02747, 2022.

[13] Nanye Ma, Mark Goldstein, Michael S Albergo, Nicholas M Boffi, Eric Vanden-Eijnden, and Saining Xie. Sit: Exploring flow and diffusion-based generative models with scalable interpolant transformers. arXiv preprint arXiv:2401.08740, 2024.

[14] Midjourney. Midjourney v6.1. https://www.midjourney.com/, 2024.

[15] OpenAI. Gpt-4o. https://openai.com/index/introducing-4o-image-generation/, 2025.

[16] Maxime Oquab, Timothée Darcet, Théo Moutakanni, Huy Vo, Marc Szafraniec, Vasil Khalidov, Pierre Fernandez, Daniel Haziza, Francisco Massa, Alaaeldin El-Nouby, et al. Dinov2: Learning robust visual features without supervision. arXiv preprint arXiv:2304.07193, 2023.

[17] Yuxi Ren, Xin Xia, Yanzuo Lu, Jiacheng Zhang, Jie Wu, Pan Xie, Xing Wang, and Xuefeng Xiao. Hyper-sd: Trajectory segmented consistency model for efficient image synthesis. Advances in Neural Information Processing Systems, 37:117340–117362, 2025.

[18] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In CVPR, pages 10684-10695, 2022.

[19] Gerard Salton and Christopher Buckley. Term-weighting approaches in automatic text retrieval. Information processing & management, 24(5):513–523, 1988.

[20] Huiyang Shao, Xin Xia, Yuhong Yang, Yuxi Ren, Xing Wang, and Xuefeng Xiao. Rayflow: Instance-aware diffusion acceleration via adaptive flow trajectories. arXiv preprint arXiv:2503.07699, 2025.

[21] Yang Song, Jascha Sohl-Dickstein, Diederik P Kingma, Abhishek Kumar, Stefano Ermon, and Ben Poole. Score-based generative modeling through stochastic differential equations. In ICLR, 2021.

[22] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. Neurocomputing, 568:127063, 2024.

[23] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Łukasz Kaiser, and Illia Polosukhin. Attention is all you need. Advances in neural information processing systems, 30, 2017.

[24] Xiaoshi Wu, Yiming Hao, Keqiang Sun, Yixiong Chen, Feng Zhu, Rui Zhao, and Hongsheng Li. Human preference score v2: A solid benchmark for evaluating human preferences of text-to-image synthesis. arXiv preprint arXiv:2306.09341, 2023.

[25] Sihyun Yu, Sangkyung Kwak, Huiwon Jang, Jongheon Jeong, Jonathan Huang, Jinwoo Shin, and Saining Xie. Representation alignment for generation: Training diffusion transformers is easier than you think. arXiv preprint arXiv:2410.06940, 2024.

[26] Sixian Zhang, Bohan Wang, Junqiang Wu, Yan Li, Tingting Gao, Di Zhang, and Zhongyuan Wang. Learning multi-dimensional human preference for text-to-image generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 8018–8027, 2024.

## Appendix

## A Contributions and Acknowledgments

All contributors of Seedream are listed in alphabetical order by their last names.

### A.1 Core Contributors

Yu Gao, Lixue Gong, Qiushan Guo, Xiaoxia Hou, Weilin Huang, Zhichao Lai, Fanshi Li, Liang Li, Xiaochen Lian, Chao Liao, Liyang Liu, Wei Liu, Yichun Shi, Shiqi Sun, Yu Tian, Zhi Tian, Peng Wang, Rui Wang, Xuanda Wang, Xun Wang, Ye Wang, Guofeng Wu, Jie Wu, Xin Xia, Xuefeng Xiao, Jianchao Yang, Zhonghua Zhai, Xinyu Zhang, Qi Zhang, Yuwei Zhang, Shijia Zhao.

### A.2 Contributors

Haoshen Chen, Kaixi Chen, Xiaojing Dong, Jing Fang, Yongde Ge, Meng Guo, Shucheng Guo, Bibo He, Lurui Jin, Bo Li, Hao Li, Huixia Li, Jiashi Li, Ying Li, Yiying Li, Yameng Li, Heng Lin, Feng Ling, Shu Liu, Zuxi Liu, Yanzuo Lu, Wei Lu, Tongtong Ou, Ke'er Qin, Yinuo Wang, Yonghui Wu, Yao Yao, Fengxuan Zhao, Wenliang Zhao, Wenjia Zhu.
