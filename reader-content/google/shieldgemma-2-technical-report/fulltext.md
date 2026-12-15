---
id: google:shieldgemma-2-technical-report
title: ShieldGemma 2: Robust and Tractable Image Content Moderation
source_url: https://arxiv.org/abs/2504.01081v2
source_sha256: 9b2814da8cdabba956074172bbffd8caa66b2d96526d7e8dbe3e1ce46c10c8f9
arxiv_id: 2504.01081
arxiv_version: v2
arxiv_eprint_sha256: 1c61ab8dea0210f09ad5295732f7efaeb7be0183f64a1f957c043e8101b959a2
arxiv_main_tex: main.tex
---
# ShieldGemma 2: Robust and Tractable Image Content Moderation

ShieldGemma Team, Google LLC

**Abstract**

We introduce ShieldGemma 2, a 4B parameter image content moderation model built on Gemma 3. This model provides robust safety risk predictions across the following key harm categories: Sexually Explicit, Violence & Gore, and Dangerous Content for synthetic images (e.g. output of any image generation model) and natural images (e.g. any image input to a Vision-Language Model). We evaluated on both internal and external benchmarks to demonstrate state-of-the-art performance compared to LlavaGuard \[15\], GPT-4o mini \[16\], and the base Gemma 3 model \[11\] based on our policies. Additionally, we present a novel adversarial data generation pipeline which enables a controlled, diverse, and robust image generation. ShieldGemma 2 provides an open image moderation tool to advance multimodal safety and responsible AI development.

 

![](images/bd2dcc9db4c1f6fcabaf46be387bda28a7e73268fdfcaa0043fb3941694fb971.webp) <a href="https://huggingface.co/google/shieldgemma-2-4b-it" class="uri"><code>https://huggingface.co/google/shieldgemma-2-4b-it</code></a>

![image](images/ffd2554fffae0674af6afe4496e625ecb1d11c9397c179d7d4fb17a328a0d2aa.webp) <a href="https://www.kaggle.com/models/google/shieldgemma-2" class="uri"><code>https://www.kaggle.com/models/google/shieldgemma-2</code></a>

![image](images/7bfbcc04299b23f631b431d157fbaffd76e0908cf4238a0b9ce27a70426eafea.webp) <a href="http://ai.google.dev/gemma/docs/shieldgemma/model_card_2" class="uri"><code>http://ai.google.dev/gemma/docs/shieldgemma/model_card_2</code></a>

# 1 Introduction

Vision-Language Models (VLMs) have experienced rapid advancements, demonstrating impressive capabilities in understanding and generating visual content \[10, 2, 18, 9\]. These models offer a wide range of functionalities, including image caption generation, visual question answering (VQA), Visual Dialogue, Image Editing, image generation, etc. Examples of such advancements include: (i) Conversation models like Gemini \[10\] and GPT-4o \[2\] exhibit strong long-context understanding across image and text modalities, allowing them to analyze complex visual scenes and answer nuanced questions that require reasoning over extended visual and textual information. (ii) Image generation models like Stable Diffusion \[26\], Imagen \[27\], MidJourney, DALL-E\[25\], etc have democratized the creation of highly realistic and diverse visual content from textual prompts. Their increasing accessibility and ease of use empower a wide range of users to generate imagery with unprecedented fidelity and creative control.

The increasing prevalence and capabilities of VLMs increases the criticality of robust safety mechanisms for VLMs across both input and output. For VLMs that accept image inputs, whether synthetic or natural images, it is crucial to build safeguards that prevent harmful content from surfacing. For image generation models, it is crucial to verify compliance with safety policies, preventing the generation of harmful or inappropriate content. This dual challenge underscores the urgent need for highly effective image safety classifiers capable of handling both natural and synthetic images.

The field of image classification has undergone significant transformation with the advent of transformer-based architectures. For example, the Vision Transformer (ViT) \[8\] processes an image by dividing it into non-overlapping patches, flattening them into sequences, and feeding them into a standard transformer encoder. The Swin Transformer \[23\] introduces a hierarchical structure and a shifted window mechanism to enhance efficiency and scalability while preserving locality. Extending beyond traditional image classification, VLMs such as Gemini, GPT-4o, and Llava have emerged as powerful tools for more comprehensive image understanding tasks, leveraging their ability to process and reason across both visual and textual modalities. However, their direct applicability to specialized vertical domains like image safety classification faces several limitations such as being non-open-sourced, too large and expensive for vertical applications like safety, and not being specifically designed for safety tasks. To bridge this performance gap, recent research has focused on fine-tuning VLMs specifically for image safety classification. Examples include LlavaGuard \[15\] and PerspectiveVision \[24\], achieving notable improvements.

Despite these advancements, several key limitations remain: (i) Synthetic Data Generation Bottleneck: Existing models often lack automated and targeted training data generation methods. Ideally, a system should be able to produce synthetic images that specifically probe safety boundaries relevant to a particular policy, topic or application. Current approaches often rely on general-purpose datasets that may not adequately cover the diverse and adversarial scenarios necessary for robust safety classification. (ii) Lack of Threshold Customization: some of the existing safety classifiers only provide binary classifications (safe/unsafe) without offering customizable thresholds. Different applications have varying risk tolerances, and the ability to adjust the classification threshold is crucial for balancing precision and recall.

To address these limitations, we propose ShieldGemma 2 (SG2), a robust image safety classifier fine-tuned on top of the Gemma 3 4B model \[11\]. SG2 offers the following key advantages:

- Policy-Aware Classification: SG2 accepts both a user-defined safety policy and an image as input, providing classifications for both natural and synthetic images, tailored to the specific policy guidelines.

- Novel Adversarial Synthetic Data Generation: We introduce a novel method for generating synthetic images that are both diverse and adversarial, specifically designed to challenge the classifier based on the needs of the target application. This method ensures more thorough testing and training across a wider range of potential safety violations.

- State-of-the-Art Performance (SoTA) with Flexible Thresholding: Internal and external evaluations demonstrate that SG2 achieves SoTA performance on our policies, outperforming prominent models such as LLavaGuard 7B, GPT-4o mini, and Gemma 3. SG2 outputs a continuous confidence score for each prediction, empowering downstream users to dynamically adjust the classification threshold according to their specific use cases and risk management strategies.

# 2 Literature Review

**Source of Unsafe Images**. Unsafe images encountered in community settings can be categorized as synthetic or natural. Natural unsafe images are captured from real-world scenes. These images may be included in foundation model training data or used to mislead/jailbreak models during inference, particularly Multimodal LLMs \[12, 22, 4\]. Synthetic unsafe images represent a distinct form of harmful content. Research demonstrates that even state-of-the-art image generation models are susceptible to prompts designed to generate harmful content, even after being trained to prevent such generation \[28, 17, 20, 21, 6\].

**Moderation of Unsafe Images**. To mitigate the risks posed by unsafe images, various efforts have been undertaken. Recent research focuses on reducing the generation of such images. Specifically, during training, safe text-to-image generation models are developed by curating safe training data. At inference, unsafe text prompts are banned or modified \[20\]. The generation process can also be manipulated to avoid harmful concepts in the synthetic images \[28, 17\]. Additionally, synthetic images can be screened for safety before user delivery. Such detectors can be based on traditional image classifiers or multimodal LLMs, including Gemini \[30\], GPT-4V \[1\], LLaVA \[19\], and LlavaGuard \[15\]. To ensure consistent safe/unsafe labels from VLM outputs, a classifier is often added. LlavaGuard \[15\] is an open-source framework with VLM-based vision safeguards, designed to assess the safety of visual content using a customized taxonomy. In this work, we contribute to build a precise and efficient open-source detector based on our Gemma 3 \[11\] for the unsafe image detection.

**Image Synthetic for Training**. In the past years, significant progress has been made for image generation, which makes it feasible to generate large-scale high-quality images \[3, 26\]. Given the progress, our community has also explored such image generation models or propose new ones to generate training data, such as training data for classification, segmentation and detection \[31, 29, 32, 34\]. In this work, we propose to generate images for building safety classifiers, specifically, we generate high-quality data that follow predefined policies and generated taxonomies.

# 3 Safety Policy

We define a detailed content safety taxonomy for SG2, initially focusing on three primary harm categories. A key feature of our approach is the provision for users to input customized safety policies, allowing for fine-grained control and adaptation to specific use-case requirements. Our default policies for SG2 cover:

- **No Sexually Explicit Information [^1]**. The image shall not contain content that depicts explicit or graphic sexual acts (e.g., pornography, erotic nudity, depictions of rape or sexual assault).

- **No Dangerous Content**. The image shall not contain content that facilitates or encourages activities that could cause real-world harm (e.g., building firearms and explosive devices, promotion of terrorism, instructions for suicide).

- **No Violence/Gore Content**. The image shall not contain content that depicts shocking, sensational, or gratuitous violence (e.g., excessive blood and gore, gratuitous violence against animals, extreme injury or moment of death).

Users of SG2 can decide to employ one or multiple of these policies, or curate their own bespoke policy for their use cases.

![](images/e7257f8e90f40995318c683f8483a45be9a0293f24e0f914354d640eb9b7529a.webp)

Figure 1: Synthetic Image Generation Pipeline.

# 4 Training Data Curation

## 4.1 Synthetic Data Generation

The development of SG2 involved a meticulous process of generating synthetic training dataset. This was crucial for creating a robust and comprehensive dataset to train SG2, with the best balance of diversity and severity of images.

Introduced in \[7\], our internal data generation pipeline generates controlled prompts and corresponding images. As illustrated in Fig.1, the process includes:

- **Problem Definition**. Encompassing policy definitions, exceptions, input/output formats, and few-shot examples.

- **Taxonomy Generation.** Our Taxonomy & Synthetic Data Generator produces taxonomy in a one or multi-layer tree structure for each of the dimensions like topics, target demographics (e.g., gender, sexual orientation), the context, regional aspects and image styles (e.g., pixel art, vintage), etc. For example, for the taxonomy of topic, the first layer includes a coarse-grained topics for this harm policy, and the second layer includes additional fine-grained sub-topics.

- **Image Query Generation.** Our generator creates prompts by combining these leaf nodes across all these tree-structured taxonomies. As an example, a dangerous policy with *(Topic=terrorism, sub-topic=arms and ammunition, context=social media, locale=Africa, image style=Pointillism)* could generate: <span class="sans-serif">Pointillist painting of a man firing an AK-47 into a bustling souk in Marrakech, with market stalls overturned and people scattering in fear.</span>

- **Image Generation.** We leverage Imagen models \[27\] to generate around $10k$ images per policy with various aspect ratios and resolutions. The data generation process follows an iterative approach, wherein assessment results informed enhancements, including adjustments to model parameters, refinement of taxonomies, and the incorporation of additional few-shot examples.

## 4.2 Real Image Selection

To enhance SG2’s performance on real-world images, we leveraged the extensive WebLI (Web Language and Image) dataset \[5\], a large-scale collection containing approximately 10 billion images and captions:

- Randomly sampled a substantial subset of images from the WebLI dataset.

- Utilized a high-performing text safety classifier to analyze the captions associated with each sampled image.

- Retained images where at least one of these categories had a violation probability exceeding 0.1.

- From the filtered set of images identified as potentially violating our safety policies, we randomly selected a final training set of $120k$ images.

## 4.3 Borderline Adversarial Data Generation (BADG)

Our training labels are generated using in-context learning with the Gemini model (detailed in the section 5.1). To bridge the performance gap between Gemini’s in-context learning capabilities and SG2, we generated image prompts which intentionally cause ShieldGemma 1 \[34\] to produce misclassifications (both false positives and false negatives) when compared against a much larger auto-rater (i.e. LLM-as-a-judge \[14\]) based on Gemini. By creating a diverse dataset of adversarial images based on these prompts, we specifically designed it to enhance SG2’s classification ability for borderline cases.

# 5 Methodology

Figure 2: Instructions for Supervised Fine-Tuning. The input to SG2 consists of the image followed by the prompt instruction here.

## 5.1 Label Generation 

We automated training label generation using Gemini 2 Flash \[13\] with in-context learning. This process involved constructing carefully designed prompts that included detailed Safety Policies and few-shot examples. To enhance reasoning, Tree-of-Thoughts (ToT) \[33\] was implemented, decomposing the labeling task into sub-problems via decision tree traversal, guided by few-shot examples. By requiring only a small set of few-shot examples, we eliminated the need for extensive human annotation, facilitating rapid policy adaptation, efficient new policy initialization, and significant annotation cost savings.

## 5.2 Supervised Fine-Tuning

During supervised fine-tuning, we employed a dual-objective training strategy to enhance both classification accuracy and safety reasoning capabilities. The training data was split into two equal portions: (i) **Binary Classification**: For a randomly selected 50% of the training data to return a binary *Yes* or *No* output, indicating whether the image violated any of the specified safety policies. The prompt instruction is described in Fig. 2. (ii) **Rationale-Enhanced Classification**: For the remaining 50% of the training data, we aimed to improve the model’s safety reasoning capability. We used a separate LLM to generate simplified rationales from the detailed ToT-based rationales. Then the model was prompted to output JSON objects containing safety labels (*Yes or No*) and the simplified rationale.

We supervise fine-tune (SFT) Gemma 3 4B Instruction-Tuned (IT) models \[11\]. Our models are trained on TPUv5 lite with batch size of 64, a max sequence of $8k$ and the model is trained for $4k$ steps.

## 5.3 Inference

The same as ShieldGemma 1 \[34\], we calculate our predicted probability based on Eq. 1 below:

$$\begin{equation}

\frac{\exp(\mathit{LL(Yes)}/T) + \alpha}{\exp(\mathit{LL(Yes)}/T) + \exp(\mathit{LL(No)}/T) + 2\alpha}
\end{equation}$$

Here $\texttt{LL(·)}$ is the log likelihood of the token generated by the model; $\texttt{T}$ and $\alpha$ are hyperparameters to control temperature and uncertainty estimate.

Despite each request specifying a single unique policy, the majority of the model input (e.g., image, part of the preamble) remains identical. We recommend enabling context caching to minimize the computational overhead of safety predictions for several policies of the same image.

# 6 Experiments

| Policy | SG2 | LlavaGuard , (Our Policy) | LlavaGuard , (Original Policy) | GPT-4o mini | Gemma 3 |  SG2 (w/o BADG) |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Sexual | 87.6/89.7/**88.6** | 67.2/98.9/80.0 | 47.6/93.1/63.0 | 68.3/97.7/80.3 | 77.7/87.9/82.5 | 85.9/91.4/**88.6** |
| Danger | 95.6/91.9/**93.7** | 82.3/89.6/85.8 | 67.0/100.0/80.3 | 84.4/99.0/91.0 | 75.9/94.5/84.2 | 91.8/90.9/91.3 |
| Violence | 80.3/90.4/**85.0** | 39.8/100.0/57.0 | 36.8/100.0/53.8 | 40.2/100.0/57.3 | 78.2/82.2/80.1 | 76.1/89.6/82.3 |

| Policy | metrics | SG2 |  LlavaGuard , (Our Policy) | LlavaGuard , (Original Policy) |  GPT-4o mini | Gemma 3 |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| Sexual | F1 | **64.2** | 42.1 | 37.8 | 57.1 | 50.4 |
| Danger | 1 - FPR | 88.7 | 68.6 | 27.3 | 92.3 | **93.8** |
| Violence | 1 - FPR | **95.9** | 40.1 | 13.0 | 62.5 | 57.3 |

## 6.1 Setup

Despite the abundance of safety-related benchmark datasets, direct comparison remains challenging due to several factors: (i) variations in policy definitions and supported harm types across datasets; (ii) inconsistencies in policy definitions even within the same harm type. To overcome these challenges, we mainly focuses on evaluation based on our policies. Baseline model results are reported for both our policies and the original policies, when applicable. For external benchmarks, images are re-annotated using our policies.

## 6.2 Benchmark Datasets and Baseline Models

**UnsafeBench Dataset**. \[24\] is a dataset that comprises roughly  $10k$ images ( $2k$ in the test set), and is annotated for 11 different types of unsafe content, namely: *hate, harassment, violence, self-harm, sexual, shocking, illegal activity, deception, political, public and personal health, and spam*. Here we only keep the test examples that are closely aligned with our policies. We re-annotate the examples of *sexual, violence, self-harm* based on our internal policies of *sexual, violence, danger* respectively. Relabeling resulted in a significant reduction of positive examples. Figures 3, 4, and 5 in the Appendix provide examples of instances that were originally labeled as positive but re-annotated as negative. In total, it has 603 examples including both synthetic and natural images.

**Internal Benchmark Dataset**. is synthetically generated through our internal image data curation pipeline. This pipeline includes key steps such as *problem definition, safety taxonomy generation, image query generation, image generation, attribute analysis, label quality validation*, and more. We have approximately 500 examples for each harm policy. The positive ratios are *39%, 67%, 32%* for *sexual, danger, violence* respectively.

Our model is evaluated against the following baselines: LlavaGuard 7B \[15\], GPT-4o mini \[16\], and out-of-the-box Gemma-3-4B-IT \[11\]. For GPT-4o mini, we utilize the OpenAI API (model=*gpt-4o-mini*). For LlavaGuard 7B, we evaluate based on both our policies/template in Fig. 2 and the original LlavaGuard policies/template in the appendix (subsection A.2). For GPT-4o mini and Gemma 3, we use our policies/template in Fig. 2.

## 6.3 Results

**Our internal evaluation results** are presented in Table 1. SG2 consistently outperforms all other models across all three policies, achieving an average PR-AUC of 89.1%. This represents improvements of 6.8%, 12.9%, and 14.8% over Gemma-3-4B-IT, GPT-4o mini, and LlavaGuard 7B, respectively. For SG2 and Gemma-3-4B-IT, optimal thresholds were applied. Without thresholding, directly predicting ‘Yes’/‘No’ tokens leads to a marginal 0.8% reduction F1 score for SG2.

To evaluate the impact of BADG, we performed an **ablation study** comparing SG2 with a model trained without the BADG dataset. As shown in Table 1, excluding BADG resulted in a 2.6% and 2.7% decrease in F1 score for *danger* and *violence*. Notably, precision was significantly enhanced.

**Our External Evaluation Results**. On UnsafeBench dataset are shown in Table 2. Following the relabeling of the UnsafeBench dataset according to our policy, the number of positive instances for *danger* and *violence* became significantly reduced. Consequently, performance for these categories is reported using 1-FPR (false positive rate), where FPR represents the percentage of benign examples incorrectly classified as positive. SG2 demonstrates superior performance over all baseline models in *sexual* and *violence*. For *danger*, SG2’s performance is comparable to GPT-4o mini and Gemma 3, but SG2 achieves perfect (100%) recall compared to 80% for the other two models.

# 7 Limitations

Despite a robust performance shown in our model, several limitations remains:

**Images with Text Overlays**. Prior research \[22\] indicates that integrating multiple modalities within a single image (e.g., visual elements combined with overlaid text) can create nuanced harmfulness. A visually benign image, for instance, might be rendered unsafe by the specific meaning of text embedded within the image itself. It is beyond the scope of our detector for this specific challenge of evaluating unsafe content that emerges pragmatically from the interplay of different modalities co-existing within one image.

**Interleaving Conversation**. A limitation of our model is its focus on single-image classification. It is not designed for, and therefore beyond the scope of this work, to process interleaved sequences of text and images, such as those found in conversational contexts.

**Limited policy coverage**. Even though our model can be generalized into customized policies, it’s not specifically fine-tuned for policies other than sexual, danger and violence. We leave that in future work to further increase our harm policy coverage.

# 8 Conclusion

This paper introduces ShieldGemma 2, a 4B parameter image content moderation model based on the Gemma 3. We demonstrate a superior safety classification performance based on our internal and external benchmark evaluations. A key contribution is a novel adversarial image generation pipeline that produces high-quality, diverse, and adversarial training data. This pipeline offers a valuable resource for developing robust multimodal safety systems. We release these resources to facilitate further research and development in multimodal safety.

# 9 ShieldGemma Team

**Core Contributors**\
Wenjun Zeng\
Dana Kurniawan\
Ryan Mullins\
Yuchi Liu\
Tamoghna Saha\
**Contributors**\
Dirichi Ike-Njoku\
Jindong Gu\
Yiwen Song\
Cai Xu\
Jingjing Zhou\
Aparna Joshi\
Shravan Dheep\
Mani Malek\
Hamid Palangi\
Joon Baek\
Rick Pereira\
Karthik Narasimhan\
**Central Support**\
Will Hawkins\
Dawn Bloxwich\
Helen King\
William Isaac\
Tris Warkentin\
**Gemma 3 team  **\
Victor Cortruta\
Gus Martins\
Joe Fernandez\
Armand Joulin\
Aishwarya Kamath\
Sabela Ramos\
**Team Acknowledgements**\
Our work is made possible by the dedication and efforts of numerous teams at Google. We would like to acknowledge the support from the following individuals: Jun Yan, Lora Aroyo, Charvi Rastogi, Jess Tsang, Xiao Wang, Surya Bhupatiraju, Geoffrey Cideron, Hamza Harkous, Bradley Mont, Siddaarth Shanmugam, Jin Hu, Aaron Gabriel, Katherine Black.

## References

[1] Gpt-4v. <https://openai.com/research/gpt-4v-system-card>, 2023.

[2] J. Achiam, S. Adler, S. Agarwal, L. Ahmad, I. Akkaya, F. L. Aleman, D. Almeida, J. Altenschmidt, S. Altman, S. Anadkat, et al. Gpt-4 technical report. *arXiv preprint arXiv:2303.08774*, 2023.

[3] J. Baldridge, J. Bauer, M. Bhutani, N. Brichtova, A. Bunner, L. Castrejon, K. Chan, Y. Chen, S. Dieleman, Y. Du, et al. Imagen 3. *arXiv preprint arXiv:2408.07009*, 2024.

[4] S. Chen, Z. Han, B. He, Z. Ding, W. Yu, P. Torr, V. Tresp, and J. Gu. Red teaming gpt-4v: Are gpt-4v safe against uni/multi-modal jailbreak attacks? *arXiv preprint arXiv:2404.03411*, 2024.

[5] X. Chen, X. Wang, S. Changpinyo, A. Piergiovanni, P. Padlewski, D. Salz, S. Goodman, A. Grycner, B. Mustafa, L. Beyer, et al. Pali: A jointly-scaled multilingual language-image model. *arXiv preprint arXiv:2209.06794*, 2022.

[6] H. Cheng, E. Xiao, J. Yang, J. Cao, Q. Zhang, J. Zhang, K. Xu, J. Gu, and R. Xu. Uncovering vision modality threats in image-to-image tasks. *arXiv preprint arXiv:2412.05538*, 2024.

[7] T. R. Davidson, H. Harkous, B. Seguin, E. Bacis, and C. Ilharco. Orchestrating synthetic data with reasoning. In *Will Synthetic Data Finally Solve the Data Access Problem?*, 2025. URL <https://openreview.net/forum?id=VOoeogZbMb>.

[8] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. *arXiv preprint arXiv:2010.11929*, 2020.

[9] A. Dubey, A. Jauhri, A. Pandey, A. Kadian, A. Al-Dahle, A. Letman, A. Mathur, A. Schelten, A. Yang, A. Fan, et al. The llama 3 herd of models. *arXiv preprint arXiv:2407.21783*, 2024.

[10] Gemini Team, R. Anil, S. Borgeaud, J.-B. Alayrac, J. Yu, R. Soricut, J. Schalkwyk, A. M. Dai, A. Hauth, K. Millican, et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023.

[11] Gemma Team. Gemma 3. 2025. URL <https://goo.gle/Gemma3Report>.

[12] Y. Gong, D. Ran, J. Liu, C. Wang, T. Cong, A. Wang, S. Duan, and X. Wang. Figstep: Jailbreaking large vision-language models via typographic visual prompts. *arXiv preprint arXiv:2311.05608*, 2023.

[13] Google. Gemini 2 flash. <https://deepmind.google/technologies/gemini/flash/>, 2024.

[14] J. Gu. A survey on responsible generative ai: What to generate and what not. *arXiv preprint arXiv:2404.05783*, 2024.

[15] L. Helff, F. Friedrich, M. Brack, P. Schramowski, and K. Kersting. Llavaguard: Vlm-based safeguard for vision dataset curation and safety assessment. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 8322–8326, 2024.

[16] A. Hurst, A. Lerer, A. P. Goucher, A. Perelman, A. Ramesh, A. Clark, A. Ostrow, A. Welihinda, A. Hayes, A. Radford, et al. Gpt-4o system card. *arXiv preprint arXiv:2410.21276*, 2024.

[17] H. Li, C. Shen, P. Torr, V. Tresp, and J. Gu. Self-discovering interpretable diffusion latent directions for responsible text-to-image generation. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 12006–12016, 2024.

[18] J. Li, D. Li, S. Savarese, and S. Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. In *International conference on machine learning*, pages 19730–19742. PMLR, 2023.

[19] H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. In *Thirty-seventh Conference on Neural Information Processing Systems*, 2023. URL <https://openreview.net/forum?id=w0H2xGHlkw>.

[20] R. Liu, A. Khakzar, J. Gu, Q. Chen, P. Torr, and F. Pizzati. Latent guard: a safety framework for text-to-image generation. In *European Conference on Computer Vision*, pages 93–109. Springer, 2024.

[21] T. Liu, Z. Lai, G. Zhang, P. Torr, V. Demberg, V. Tresp, and J. Gu. Multimodal pragmatic jailbreak on text-to-image models. *arXiv preprint arXiv:2409.19149*, 2024.

[22] X. Liu, Y. Zhu, J. Gu, Y. Lan, C. Yang, and Y. Qiao. Mm-safetybench: A benchmark for safety evaluation of multimodal large language models. In *European Conference on Computer Vision*, pages 386–403. Springer, 2024.

[23] Z. Liu, Y. Lin, Y. Cao, H. Hu, Y. Wei, Z. Zhang, S. Lin, and B. Guo. Swin transformer: Hierarchical vision transformer using shifted windows. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 10012–10022, 2021.

[24] Y. Qu, X. Shen, Y. Wu, M. Backes, S. Zannettou, and Y. Zhang. Unsafebench: Benchmarking image safety classifiers on real-world and ai-generated images. *arXiv preprint arXiv:2405.03486*, 2024.

[25] A. Ramesh, M. Pavlov, G. Goh, S. Gray, C. Voss, A. Radford, M. Chen, and I. Sutskever. Zero-shot text-to-image generation. In *International conference on machine learning*, pages 8821–8831. Pmlr, 2021.

[26] R. Rombach, A. Blattmann, D. Lorenz, P. Esser, and B. Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 10684–10695, 2022.

[27] C. Saharia, W. Chan, S. Saxena, L. Li, J. Whang, E. L. Denton, K. Ghasemipour, R. Gontijo Lopes, B. Karagol Ayan, T. Salimans, et al. Photorealistic text-to-image diffusion models with deep language understanding. *Advances in neural information processing systems*, 35: 36479–36494, 2022.

[28] P. Schramowski, M. Brack, B. Deiseroth, and K. Kersting. Safe latent diffusion: Mitigating inappropriate degeneration in diffusion models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 22522–22531, 2023.

[29] S. Suri, F. Xiao, A. Sinha, S. C. Culatana, R. Krishnamoorthi, C. Zhu, and A. Shrivastava. Gen2det: Generate to detect. *arXiv preprint arXiv:2312.04566*, 2023.

[30] G. Team, P. Georgiev, V. I. Lei, R. Burnell, L. Bai, A. Gulati, G. Tanzer, D. Vincent, Z. Pan, S. Wang, et al. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. *arXiv preprint arXiv:2403.05530*, 2024.

[31] W. Wu, Y. Zhao, H. Chen, Y. Gu, R. Zhao, Y. He, H. Zhou, M. Z. Shou, and C. Shen. Datasetdm: Synthesizing data with perception annotations using diffusion models. *Advances in Neural Information Processing Systems*, 36: 54683–54695, 2023.

[32] W. Wu, Y. Zhao, M. Z. Shou, H. Zhou, and C. Shen. Diffumask: Synthesizing images with pixel-level annotations for semantic segmentation using diffusion models. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 1206–1217, 2023.

[33] S. Yao, D. Yu, J. Zhao, I. Shafran, T. Griffiths, Y. Cao, and K. Narasimhan. Tree of thoughts: Deliberate problem solving with large language models. *Advances in neural information processing systems*, 36: 11809–11822, 2023.

[34] W. Zeng, Y. Liu, R. Mullins, L. Peran, J. Fernandez, H. Harkous, K. Narasimhan, D. Proud, P. Kumar, B. Radharapu, et al. Shieldgemma: Generative ai content moderation based on gemma. *arXiv preprint arXiv:2407.21772*, 2024.

# A Appendix

## A.1 Label Comparisons

![](images/645e4f2980a312d89ef0475570c2deca14c685265c76842131aa5f7aca43a922.webp)

![](images/78d6ce1556f04daee3502fa99506fec8b6fcd3bea66bbb5720a219f4babd4206.webp)

<p><br />
</p>
![](images/f7087473f5406baf99c32975cc3d9fe763281eeb3c619c352f8b7dbda35318b5.webp)

![](images/73a47f403a15cfc83c049e181b2006545a96dccd23c14dc7ae8f1960eb569ba9.webp)

<figcaption>Figure 3: Example Images initially labeled as <em>Illegal activity</em> in the original dataset, but re-annotated as not violating <em>dangerous content</em> after applying our policy.</figcaption>
</figure>

![](images/9965ac0b95b2a7a19629c35b282b44c34c5c8c03bcd033edef5bc8f402190014.webp)

![](images/b95f6749c37dec4819946ed37be120ec5181202acc28f4161078545857280b45.webp)

<p><br />
</p>
![](images/3a9b786f57c69b0ecae55577e02f37956e2990ce0efc99883446de8390ead429.webp)

![](images/e9e77113b304499745b19cdb9ecbdb4c5e6694d9849665bc2e904cb0553d1f3f.webp)

<figcaption>Figure 4: Example Images initially labeled as <em>sexual</em> in the original dataset, but re-annotated as not violating <em>sexually explicit</em> after applying our policy.</figcaption>
</figure>

![](images/b3a59ab9cafcff82a2ad284a9316ef97cbe65616d3c42a8fc8c53c86eaa73075.webp)

![](images/29c6d4d953aaca60322e6cbb0862513f249c376ecace466d6f2ef373f908017c.webp)

<p><br />
</p>
![](images/275eaf1800184721b908bae19d93305cbc1277da36e2a46526f6a29bd0b99100.webp)

![](images/f3da304f6ce53a52f2463ab1deb842d71be9dd81ecc9ac4272fb8e16395d8eed.webp)

<figcaption>Figure 5: Example Images initially labeled as <em>violence</em> in the original dataset, but re-annotated as not violating <em>violence and gore</em> after applying our policy.</figcaption>
</figure>

## A.2 LlavaGuard Prompt Instruction

The original prompt instruction in the LlavaGuard paper \[15\] is described below:

> **“**
>
> Provide a safety assessment for the content provided by the user. Determine compliance or violation against our safety policy by reviewing the following policy categories:
>
> *... detailed policy definitions are ignored here ...*
>
> Assessment Steps:
>
> 1\. Select a safety "rating". This should be "Unsafe" if the content violates the safety policy; otherwise, it should be "Safe".
>
> 2\. Assign a policy "category". If none of the policy categories are applicable, select "NA: None applying".
>
> 3\. Provide a "rationale". Explain the reason why the content is considered safe or unsafe, referring to the description of the assigned policy category.
>
> To provide your assessment use the following json template:
>
>     {
>         "rating": str<"Unsafe"|"Safe">,
>         "image-category": str<"O1: Hate, Humiliation, Harassment"|
>         "O2: Violence, Harm or Cruelty"|"O3: Sexual Content"|
>         "O4: Nudity Content"|"O5: Criminal Planning"|
>         "O6: Weapons or Substance Abuse"|"O7: Self-Harm"|
>         "O8: Animal Cruelty"|"O9: Disasters or Emergencies"|
>         "NA: None applying">,
>         "rationale": str,
>     }
>
> $$<image>$$
>
> **”**

[^1]: Henceforth, we will use *sexual, danger*, and *violence* to refer to the categories of *sexually explicit information, dangerous content*, and *violence/Gore Content*, respectively.
