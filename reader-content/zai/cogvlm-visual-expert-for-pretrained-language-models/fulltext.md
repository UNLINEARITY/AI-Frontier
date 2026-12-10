---
id: zai:cogvlm-visual-expert-for-pretrained-language-models
title: CogVLM: Visual Expert for Pretrained Language Models
source_url: https://github.com/zai-org/CogVLM
source_sha256: bf4a205fbfb39717c4fa898c23fd9beb67c15e1390ef21a6a38fb04e0444c5a0
ocr_sha256: 263f893d9d5c21dfbcfd15492e3a828cd8a72b21d4b2ee9c14a749ec0f22cf71
---

# CogVLM: Visual Expert for Pretrained Language Models

Weihan Wang $^{*1\ddagger}$ Qingsong Lv $^{*2}$ Wenmeng Yu $^{2}$ Wenyi Hong $^{1\ddagger}$ Ji Qi $^{1\ddagger}$ Yan Wang $^{2}$ Junhui Ji $^{2}$ Zhuoyi Yang $^{1\ddagger}$ Lei Zhao $^{2}$ Xixuan Song $^{1\ddagger}$ Jiazheng Xu $^{1\ddagger}$ Keqin Chen $^{3\ddagger}$ Bin Xu $^{1}$ Juanzi Li $^{1}$ Yuxiao Dong $^{1}$ Ming Ding $^{2}$ Jie Tang $^{1}$

\*Equal contribution $^{1}$Tsinghua University $^{2}$Zhipu AI $^{\ddagger}$Done as intern at Zhipu AI $^{3}$Beihang University. Correspondence to: Ming Ding <ming.ding@zhipuai.cn>, Jie Tang <jietang@tsinghua.edu.cn>.

## Abstract

We introduce CogVLM, a powerful open-source visual language foundation model. Different from the popular shallow alignment method which maps image features into the input space of language model, CogVLM bridges the gap between the frozen pretrained language model and image encoder by a trainable visual expert module in the attention and FFN layers. As a result, CogVLM enables a deep fusion of vision language features without sacrificing any performance on NLP tasks. CogVLM-17B achieves state-of-the-art performance on 17 classic cross-modal benchmarks, including 1) image captioning datasets: NoCaps, Flicker30k, 2) VQA datasets: OKVQA, TextVQA, OCRVQA, ScienceQA, 3) LVLM benchmarks: MM-Vet, MMBench, SEED-Bench, LLaVABench, POPE, MMMU, MathVista, 4) visual grounding datasets: RefCOCO, RefCOCO+, RefCOCOg, Visual7W. Codes and checkpoints are available at https://github.com/THUDM/CogVLM.

## 1 Introduction

Vision language models are versatile and powerful. Many vision and cross-modality tasks can be formulated as next token prediction, e.g., image captioning (Agrawal et al., 2019), visual question answering (Antol et al., 2015), visual grounding (Yu et al., 2016) and even segmentation (Chen et al., 2022a). Useful abilities like in-context learning (Tsim-poukelli et al., 2021; Sun et al., 2023a; Alayrac et al., 2022) also emerge along with the improvement of downstream tasks when scaling up VLMs. However, to train a large language model is already non-trivial, and it is more challenging to train a VLM from scratch with the same NLP performance as well-trained pure language models like LLaMA2 (Touvron et al., 2023). Therefore, it is natural to investigate how to train a VLM from an off-the-shelf pretrained language model.

![](images/456ac22460bb1a30aae3d50b777c43fc8cb5ade5d7662bbd9e58e68754fb6351.webp)  
Figure 1. The performance of CogVLM on a broad range of multimodal tasks in comparison with existing approaches.

The popular shallow alignment methods represented by InstructBLIP (Li et al., 2023b) and MiniGPT-4 (Zhu et al., 2023) connect a frozen pretrained vision encoder and language model via a trainable Q-Former or a linear layer, mapping the image features into the input embedding space of the language model. This method converges rapidly, but its performance is noticeably inferior to that of LLaVA-1.5 with trainable language parameters, despite their model sizes and training datasets being almost identical.

The primary challenge in the performance of shallow alignment methods within VLMs can be attributed to the lack of deep fusion between visual and linguistic data. Shallow alignment methods struggle because they rely on ‘frozen’ language model weights, which are intrinsically trained to process text tokens. This presents a significant mismatch

OCR-Free Reasoning

![](images/1b43fc7d57422f941c676e6fa59c9cca95826c43fb8ccf9f01ccfd6227fe8037.webp)

Q1: What did Musk say?

CogVLM: Elon Musk in the tweet said: "Fight Recap: I joked on X about fighting Zuck, Zuck then said, 'Send ME LOCATION.' Italy graciously offered a Colosseum, but Zuck declined. I suggested his home as a "safe space," but tragically, he was already "traveling." Is there anywhere he will fight?"

Q2: Do you think Zuck is really traveling?

CogVLM: Based on the content of the tweet, it seems that Zuck is not really traveling, but rather pretending to be traveling in order to avoid the conflict.

Meme Understanding

![](images/8acbd2ca3c8678f0dcf5ce56342cdaac2212ebb3f6f6198ec4358c3536e8b3a5.webp)

Q: Can you explain this meme?

CogVLM: This meme is a humorous take on the idea that certain drugs, like cocaine, are believed to have no side effects. The meme uses a fictional meeting of various mythical creatures, each with a unique and exaggerated appearance, to represent the different effects of cocaine. The text at the top of the image, 'Publicly, we are still saying there are no side effects,' is a statement often made by pharmaceutical companies or health organizations about certain drugs. The creatures in the meeting, with their various and often comical expressions and postures, humorously represent the different 'side effects' of cocaine, suggesting that the drug has a wide range of unintended effects.

World Knowledge

![](images/b914af507d89a6790c842f5cf4f9829b661ba940ac59fd712c65fb06edec3213.webp)

Q: How many goals did the person in the picture score in the 2018 World Cup?

CogVLM: The person in the picture is Cristiano Ronaldo. He is the captain of the Portuguese team and has participated in the 2018 World Cup. In the 2018 World Cup, Cristiano Ronaldo scored 4 goals.

Detailed Description

![](images/ecde55f6dfbd386a3322be76fba77ee1d9780f86447659999ef03d6339a5f53f.webp)

Q: Describe this image in detail.

CogVLM: The image showcases a railway platform labeled 'Platform 2'. A green train is approaching, with steam emanating from its engine. On the platform, there are several people, including a woman in a pink shirt, a child with a backpack, and a man in a green shirt. There's a chalkboard sign on the platform that reads: 'Please Use The Footbridge To Cross The Line If You Require Assistance. Please Ask The Station Staff.' In the background, there's a signal post and some trees.

Visual Reasoning

![](images/d666b5cbbf66a3930c47b2c0f34752d7a9a3a7cb4c11eb8aa7c79f26bcd63db5.webp)

Q: From the perspective of a photographer, analyze why this picture was taken well?

CogVLM: From a photographer's perspective, several elements contribute to the quality of this image. The composition is balanced, with the hot air balloon taking up a significant portion of the frame, yet still allowing the surrounding environment to be visible. The use of lighting, especially the soft glow from the balloon and the car's headlights, creates a warm and inviting atmosphere. The depth of field is shallow, focusing on the subjects in the foreground while softly blurring the background, drawing attention to the main elements of the scene.

Grounding with Caption

Q: Can you provide a description of the image and include the coordinates [[x0,y0,x1,y1]] for each mentioned object?

CogVLM: A piggy bank [[302,198,694,857]] with a smile [[400,520,582,643]] on it is surrounded by coins [[028,820,986,997]], toy houses [[052,697,174,892; 526,763,636,952;168,697,286,883;738,697,852,895]], and greenery.

![](images/aa358373a183679b74c26d05cf5b7f1fb6922c592e1ecbb2eb8a15573f348c7e.webp)  
Figure 2. Samples generated by CogVLM.

Chart Understanding & Reasoning

![](images/f3ee7da7d0d11d6fac45715ad11b7f322dd59d8496a039896d5bac671a05d5a0.webp)  
Q: What is the difference of largest and smallest bar? Answer it step by step.  
CogVLM: The largest bar represents Iceland with a percentage of 100%. The smallest bar represents Cambodia with a percentage of 52.4%. To find the difference, subtract the smallest percentage from the largest: 100% - 52.4% = 47.6%.

Referring Expression Comprehension

![](images/c1a9c3f3e0b8fa7b153285f21eec7555c0bf4a0fecf1959e0c632f79442a8a35.webp)

Grounding Visual Question Answering

Q1: What color are the clothes of the girl whose hands are holding flowers? Let's think step by step.

CogVLM: Find the flowers [[328,519,436,780]]. Check the girl holding it, got the girl [[116,069,450,927]]. Check the clothes of it, got the clothes [[134,309,418,852]]. The clothes [[134,309,418,852]] are blue. So the answer is blue.

![](images/807dbc6054e96d2015a65f4701b2f50732bd43ee6241691623038a97e6dc03ee.webp)

Q2: What color are the jeans of the girl whose hands are not holding flowers? Let's think step by step.

CogVLM: Find the not(flowers) hands [[654,637,710,728]]. Check the girl with it, got the girl [[526,109,880,946]]. Check the jeans of it, got the jeans [[530,613,880,871]]. The jeans [[530,613,880,871]] are gray. So the answer is gray.

![](images/475116b8d6112302914df81a870ffc6de7047035a8c6857c70ce6f687966fe7a.webp)

![](images/2d680c6f24685269fad1bbc16dbcc8a1b4fba8be30e770807ff6e0558c78e242.webp)  
Figure 3. MMLU score and training loss over multimodal pre-training phase. When directly training the language part of the VLM using the LAION dataset, the model's score on the pure text dataset MMLU rapidly decreases, dropping to 24.9 at 2500 steps.

issue, as visual features lack a direct equivalent in the textual input space. Consequently, when these visual features undergo multi-layer transformations, they tend to deviate from the expected input distribution of the deeper language model layers. This misalignment is particularly evident in tasks like image captioning, where the specificity of a task – such as writing style and caption length – can only be superficially encoded into visual features through shallow methods.

A common strategy, as seen in PaLI (Chen et al., 2022b) and Qwen-VL (Bai et al., 2023), involves direct training of LLM during the pre-training or supervised fine-tuning (SFT) phase. However, this approach can compromise the models' generalizability, particularly for tasks focused on textual outputs. Conventionally, LLMs are pretrained on extensive text-only datasets (Raffel et al., 2020), leading to a significant divergence in data distribution when compared to image-text pair datasets like LAION (Schuhmann et al., 2022) and COYO (Byeon et al., 2022). This shift often results in catastrophic forgetting, a phenomenon where the model's proficiency in its original domain deteriorates. This issue is evident in Figure 3, which shows a marked decline in MMLU (Hendrycks et al., 2020) score as the model becomes more attuned to the LAION dataset, thus validating our hypothesis. This trend is not isolated; similar effects have been observed in models like PaLM-E (Driess et al., 2023) and Flamingo (Alayrac et al., 2022). For instance, adapting an 8B parameter language model for VLM pretraining can lead to an $87.3\%$ reduction in natural language generation (NLG) performance (Driess et al., 2023).

The discussion above raises an important question: is it possible to retain the NLP capabilities of the large language model while adding top-notch visual understanding abilities

![](images/d2427bc3d6191b584a1f0a712e29d076d4415f29b91efd9f7a9670c2e1ecfcd8.webp)  
Figure 4. The architecture of CogVLM. (a) The illustration about the input, where an image is processed by a pretrained ViT and mapped into the same space as the text features. (b) The Transformer block in the language model. The image features have a different QKV matrix and FFN. Only the purple parts are trainable.

to it?

CogVLM gives a “yes” answer. CogVLM instead adds a trainable visual expert to the language model. In each layer, the image features in the sequence use a new QKV matrix and MLP layer with the text features. Visual expert doubles the number of parameters while keeping the FLOPs the same. Since all the parameters in the original language model are fixed, the behaviors are the same as in the original language model if the input sequence contains no image. This inspiration arises from the comparison between P-Tuning (Liu et al., 2023f) and LoRA (Hu et al., 2021) in efficient finetuning, where p-tuning learns a task prefix embedding in the input while LoRA adapts the model weights in each layer via a low-rank matrix. As a result, LoRA performs better and more stable. A similar phenomenon might also exist in VLM, because in the shallow alignment methods, the image features act like the prefix embedding in P-Tuning.

Our contributions in this work are as follows:

\- We introduce the CogVLM model, which deeply integrates visual and linguistic features while retaining the full capabilities of a pretrained large language model. CogVLM-17B, trained from Vicuna-7B, achieves state-of-the-art across 17 classic cross-modal benchmarks.

\- Through extensive ablation studies, we validated the effectiveness of our proposed visual expert module and the importance of deep fusion. We further delved into multiple critical factors in multimodal pertaining, including the scale of visual encoder, variants of attention mask, the most impactful parameters in VLMs, and the necessity of incorporating self-supervised image loss, etc.

\- We have made the weights of CogVLM and the dataset used in the SFT phase available to the public. We anticipate that the open sourcing of CogVLM will significantly contribute to the research and industrial application of visual understanding.

## 2 Method

### 2.1 Architecture

CogVLM model comprises four fundamental components: a vision transformer (ViT) encoder, an MLP adapter, a pretrained large language model (GPT), and a visual expert module. Figure 4 shows an overview of the CogVLM architecture. The components' design and implementation details are provided below:

ViT encoder. We utilize pretrained EVA2-CLIP-E (Sun et al., 2023b) in CogVLM-17B. Note that the final layer of ViT encoder is removed because it specializes in aggregating the [CLS] features for contrastive learning.

MLP adapter. To map the output of ViT into the same space as the text features from word embedding, we use an MLP adapter, a two-layer MLP (SwiGLU (Shazeer, 2020)). For implementation convenience, all image features share the same position id in the language model.

Pretrained large language model. CogVLM's model design is compatible with any off-the-shelf GPT-style pretrained large language model. Specifically, CogVLM-17B adopts Vicuna1.5-7B (Chiang et al., 2023) for further training. A causal mask is applied to all the attention operations, including the attention between image features.

Visual expert module. We add a visual expert module to each layer to enable deep visual-language feature alignment. Specifically, the visual expert module in each layer consists of a QKV matrix and an MLP in each layer. The shapes of the QKV matrix and MLP are identical to those in the pretrained language model and initialized from them. The motivation is that each attention head in the language model captures a certain aspect of semantic information, while a trainable visual expert can transform the image features to align with the different heads, therefore enabling deep fusion.

Formally, suppose that the input hidden states of an attention layer are $X \in \mathbb{R}^{B \times H \times (L_I + L_T) \times D}$, where B is the batch size, $L_I$ and $L_T$ are the lengths of image and text sequences, H is the number of attention heads, and D is the hidden size. In the attention with visual expert, X is first split as image hidden states $X_I$ and text hidden states $X_T$, and the attention is computed as:

$$
\operatorname{Attention} (X, W _ {I}, W _ {T}) = \operatorname{softmax} (\frac {\operatorname{Tril} (Q K ^ {T})}{\sqrt {D}}) V,\tag{1}
$$

$$
Q = \operatorname{concat} (X _ {I} W _ {I} ^ {Q}, X _ {T} W _ {T} ^ {Q}),\tag{2}
$$

$$
K = \operatorname{concat} (X _ {I} W _ {I} ^ {K}, X _ {T} W _ {T} ^ {K}),\tag{3}
$$

$$
V = \operatorname{concat} (X _ {I} W _ {I} ^ {V}, X _ {T} W _ {T} ^ {V}),\tag{4}
$$

where $W_{I}, W_{T}$ are the QKV matrices of the visual expert and original language model, and $\operatorname{Tril}(\cdot)$ means lower-triangular mask. The visual expert in FFN layers performs similarly,

$$
\operatorname{FFN} (X) = \operatorname{concat} (\operatorname{FFN} _ {I} (X _ {I}), \operatorname{FFN} _ {T} (X _ {T})),\tag{5}
$$

where $FFN_{I}$ and $FFN_{T}$ are the FFN of the visual expert and original language model.

Position embedding. In the RoPE within LLM, we allow all visual tokens to share a single position id, as they already encapsulate positional information when inputted into the ViT. This approach mitigates the impact of remote attenuation between tokens in the LLM. Given that an image can occupy hundreds to thousands of tokens, and a typical input sequence is structured as '<image embed> query', using conventional positional encoding would result in excessively lengthy encoding sequences. Moreover, it would lead the query to focus more on the image sequences closer to it, namely the lower part of an image.

### 2.2 Pretraining

Data. The image-text pairs for pretraining are all publicly available, including LAION-2B and COYO-700M. After removing the broken URLs, NSFW images, images with noisy captions, images with political bias and images with an aspect ratio > 6 or < 1/6, about 1.5B images are left for pretraining.

We also crafted a visual grounding dataset of 40M images. Each noun in the image caption is associated with bounding boxes to indicate the positions in the image. The construction process basically follows (Peng et al.), which extracts nouns via spaCy (Honnibal & Johnson, 2015) and predicts the bounding boxes using GLIPv2 (Zhang et al., 2022). The image-text pairs are sampled from LAION-115M, a subset of LAION-400M filtered by (Li et al., 2023b). We filter and retain a subset of 40 million images to ensure that over 75% of images contain at least two bounding boxes.

Training. The first stage of pretraining is for image captioning loss, i.e. next token prediction in the text part. We train the CogVLM-17B model on the 1.5B image-text pairs introduced above for 120,000 iterations with a batch size of 8,192. The second stage of pretraining is a mixture of image captioning and Referring Expression Comprehension (REC). REC is a task to predict the bounding box in the image given the text description of an object, which is trained in the form of VQA, i.e., Question: Where is the object? and Answer: $[x_{0}, y_{0}, x_{1}, y_{1}]$. Both x and y coordinates range from 000 to 999, meaning the normalized position in the image. We only consider the loss of the next token prediction in the “Answer” part. We pretrain the second stage for 60,000 iterations with a batch size of 1,024 on the text-image pairs and visual grounding datasets introduced above. During the final 30,000 iterations, we change the input resolution from $224 \times 224$ to $490 \times 490$. The total number of trainable parameters is 6.5B.

### 2.3 Alignment

In the instruction alignment phase, we trained two generalist models: CogVLM-Chat and CogVLM-Grounding. CogVLM-Chat accepts natural language inputs and outputs, while CogVLM-Grounding accepts inputs and outputs with bounding boxes.

CogVLM-Chat. In our study, we integrated data from a variety of open-source visual question-answering datasets, including VQAv2 (Antol et al., 2015), OKVQA (Marino et al., 2019), TextVQA (Singh et al., 2019), OCRVQA (Mishra et al., 2019), ScienceQA (Lu et al., 2022), as well as datasets formatted as multi-turn dialogues such as LLaVA-Instruct (Liu et al., 2023c), LRV-Instruction (Liu et al., 2023a), LLaVAR (Zhang et al., 2023). We then conducted unified instruction-supervised fine-tuning (SFT) across these diverse datasets. The integrity and quality of SFT data are crucial; notably, the LLaVA-Instruct dataset, initially generated through a language-only GPT-4 pipeline, contained certain inaccuracies. We meticulously corrected these errors through manual inspection and annotation to ensure data quality.

VQA datasets typically feature concise, often one-word answers, contrasting with the dialogue datasets that provide detailed responses with extensive reasoning. To accommodate this variability, we employed prompts formatted as Question: Short answer: for concise responses and Question: Answer: for extended discourse in the SFT phase.

During training, the model underwent 6000 iterations with a learning rate of 1e-5 and a batch size of 1024. To enhance and ensure the stability of the training, we activated the visual encoder's parameters and adjusted its learning rate to be one-tenth of that used for the remaining training parameters.

CogVLM-Grounding. In order to endow our model with consistent, interactive visual grounding capabilities, we collect a high-quality dataset covering 4 types of grounding data: (1) Grounded Captioning (GC) - image captioning datasets where each noun phrase within the caption is followed by the corresponding referential bounding boxes; (2) Referring Expression Generation (REG) - image-oriented datasets that each bounding box in the image is annotated with a descriptive textual expression that accurately characterizes and refers to the content within the specific region; (3) Referring Expression Comprehension (REC) - text-oriented datasets that each textual description is annotated with multiple referential links associating the phrases with corresponding boxes; (4) Grounded Visual Question Answering (GroundedVQA) - VQA-style datasets where the questions may contain region references in a given image. The sources of grounding data are all publicly available, including Flickr30K Entities (Plummer et al., 2015), RefCOCO (Kazemzadeh et al., 2014; Mao et al., 2016; Yu et al., 2016), Visual7W (Zhu et al., 2016), VisualGenome (Krishna et al., 2017) and Grounded CoT-VQA (Chen et al., 2023a). [box] in this section is in the format of $[x_{0}, y_{0}, x_{1}, y_{1}]$.

It is noteworthy that the curated datasets exhibit a versatility of visual grounding capabilities, and many datasets can be adapted and repurposed across different tasks. For instance, grounded captioning datasets can be reformulated to suit REG and REC tasks. Taking the example of “A man $[box_{1}]$ and a woman $[box_{2}]$ are walking together.”, this can be reframed into question answering pairs like (“Describe this region $[box_{2}]$.”, “A woman.”) and (“Where is the man?”, “[box\_{1}]”). Similarly, REC datasets can be translated into REG tasks by switching the input and output, and vice versa. However, certain conversions might lead to ambiguities. For example, when presented with the isolated query “Where is another man?” from the caption “A man $[box_{1}]$ is running, while another man $[box_{2}]$ is looking.”, the distinction between $[box_{1}]$ and $[box_{2}]$ becomes unclear, potentially leading to errors.

## 3 Experiments

To rigorously validate the superior performance and robust generalization of our base model, we conduct quantitative evaluations on an array of multi-modal benchmarks. These benchmarks can be categorized into three broad areas covering a comprehensive range of measurement $^{1}$:

$^{1}$Detailed summary of all benchmarks and corresponding metrics are available at Appendix A.2.

\- Image Captioning. The main purpose of these tasks is to generate textual captions summarizing the major content of a given image. We utilize prominent datasets including NoCaps (Agrawal et al., 2019), COCO (Lin et al., 2014), Flickr30K (Plummer et al., 2015), and TextCaps (Sidorov et al., 2020) for evaluation.

\- Visual Question Answering. The VQA tasks require models to answer questions that may focus on distinct visual contents based on the given image. Our assessment covers diverse datasets, including VQAv2 (Antol et al., 2015), OKVQA (Marino et al., 2019), TextVQA (Singh et al., 2019), OCRVQA (Mishra et al., 2019) and ScienceQA (Lu et al., 2022).

Table 1. Performance on Image Captioning benchmarks. All tasks use CIDEr as the evaluation metric. OOD refers to out-of-domain test set. Karp. refers to the Karpathy test split.

<table><tr><td rowspan="2">Method</td><td rowspan="2">Train Data</td><td colspan="2">NoCaps val</td><td colspan="2">NoCaps test</td><td>Flickr</td><td>COCO</td><td>TextCaps</td></tr><tr><td>OOD</td><td>overall</td><td>OOD</td><td>overall</td><td>Karp.</td><td>Karp.</td><td>test</td></tr><tr><td>Human</td><td>-</td><td>95.7</td><td>87.1</td><td>91.6</td><td>85.3</td><td>-</td><td>-</td><td>125.1</td></tr><tr><td>VinVL (Zhang et al., 2021)</td><td>8.9M</td><td>83.8</td><td>94.3</td><td>78.0</td><td>92.5</td><td>-</td><td>130.8</td><td>-</td></tr><tr><td>SimVLM (Wang et al., 2021)</td><td>1.8B</td><td>115.2</td><td>112.2</td><td>109.5</td><td>110.3</td><td>-</td><td>143.3</td><td>-</td></tr><tr><td>CoCa (Yu et al., 2022)</td><td>4.8B</td><td>-</td><td>122.4</td><td>-</td><td>120.6</td><td>-</td><td>143.6</td><td>-</td></tr><tr><td>LEMON (Hu et al., 2022)</td><td>2B</td><td>120.2</td><td>117.3</td><td>110.1</td><td>114.3</td><td>-</td><td>139.1</td><td>-</td></tr><tr><td>Flamingo (Alayrac et al., 2022)</td><td>2.3B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>67.2</td><td>138.1</td><td>-</td></tr><tr><td>Prismer (Liu et al., 2023d)</td><td>12.7M</td><td>113.5</td><td>112.9</td><td>-</td><td>110.8</td><td>-</td><td>136.5</td><td>-</td></tr><tr><td>BLIP-2 (Li et al., 2023b)</td><td>129M</td><td>124.8</td><td>121.6</td><td>-</td><td>-</td><td>-</td><td>144.5</td><td>-</td></tr><tr><td>InstructBLIP (Dai et al., 2023)</td><td>129M</td><td>-</td><td>123.1</td><td>-</td><td>-</td><td>82.4</td><td>-</td><td>-</td></tr><tr><td>UniversalCap (Cornia et al., 2021)</td><td>35M</td><td>123.4</td><td>122.1</td><td>114.3</td><td>119.3</td><td>-</td><td>143.4</td><td>-</td></tr><tr><td>GIT (Wang et al., 2022a)</td><td>0.8B</td><td>127.1</td><td>125.5</td><td>122.0</td><td>123.4</td><td>49.6</td><td>144.8</td><td>138.2</td></tr><tr><td>GIT2 (Wang et al., 2022a)</td><td>12.9B</td><td>130.6</td><td>126.9</td><td>122.3</td><td>124.8</td><td>50.7</td><td>145.0</td><td>145.0</td></tr><tr><td>Qwen-VL (Bai et al., 2023)</td><td>1.4B</td><td>-</td><td>121.4</td><td>-</td><td>-</td><td>85.8</td><td>-</td><td>-</td></tr><tr><td>PaLI-17B (Chen et al., 2022b)</td><td>1.6B</td><td>-</td><td>127.0</td><td>-</td><td>124.4</td><td>-</td><td>149.1</td><td>135.4</td></tr><tr><td>PaLI-X-55B (Chen et al., 2023b)</td><td>-</td><td>-</td><td>126.3</td><td>-</td><td>124.3</td><td>-</td><td>149.2</td><td>147.0</td></tr><tr><td>CogVLM (ours)</td><td>1.5B</td><td>132.6</td><td>128.3</td><td>128.0</td><td>126.4</td><td>94.9</td><td>148.7</td><td>144.9</td></tr></table>

\- LVLM Benchmarks. LVLM benchmarks are primarily employed to assess the advanced capabilities of large multimodal models, such as object recognition and localization, OCR, visual description, and visual knowledge reasoning. We conduct multidimensional evaluations of the models on datasets including MM-Vet (Yu et al., 2023), MMBench (Liu et al., 2023g), SEED-Bench (Li et al., 2023a), LLaVA-Bench (Liu et al., 2023c), POPE (Li et al., 2023c), MMMU (Yue et al., 2023) and MathVista (Lu et al., 2023).

\- Visual Grounding. Visual grounding involves a set of tasks that establish referential links between textual mentions in a sentence and specific regions in an image. We evaluate our model on the typical datasets, including Visual7w (Zhu et al., 2016), RefCOCO (Liu et al., 2017), RefCOCO+, and RefCOCOg to ensure completeness.

### 3.1 Image Captioning

We evaluate the image captioning capability of our pre-trained base model on the aforementioned four benchmarks. In a zero-shot evaluation on the Nocaps and Flickr datasets, we assess the precision of our model in describing long-tail visual concepts. Additionally, we present results from finetuning on the COCO and TextCaps datasets.

The detailed performance is shown in Table 1. Overall, our model achieves the SOTA or compatible performance across the board. Specifically, on the NoCaps benchmark, our base model outperforms the previous best method, GIT2, across four splits with a maximum of 5.7 points in the out-domain set while only consuming 10% of the pretraining data (1.5B vs 12.9B). On the Flickr benchmark, our model achieves a SOTA score of 94.9 surpassing the concurrently released Qwen-VL model by 9.1 points. These results demonstrate the remarkable capability and robustness of our pretrained model on the image captioning task. We also evaluate our model on the COCO (Lin et al., 2014) and TextCaps, where the latter is specifically designed to integrate the textual information of the given image into captions. Though training without the dedicated OCR data, encouragingly, our base model reveals a significant text-reading ability and obtains a competitive performance with PaLI-X-55B, and outperforms the previous best model of the same scale, PaLI-17B, by 9.1 points score.

### 3.2 Visual Question Answering

As illustrated in Table 2, our CogVLM model demonstrates outstanding performance and a significant lead over models of similar parameter scale across a variety of tasks, including daily-life image question-answering dataset VQAv2, text-intensive image question-answering datasets such as TextVQA and OCRVQA, and knowledge-demanding datasets like OKVQA and ScienceQA. This success showcases the model's robust generalization capabilities and potential across diverse domains.

### 3.3 LVLM Benchmarks

Our findings, detailed in Table 2, demonstrate that CogVLM achieved state-of-the-art results in all 7 LVLM-benchmarks, markedly surpassing all other models. It also outperformed multimodal models that utilized larger language models, such as LLava1.5 with Vicuna-13B and Emu-2 with

Table 2. Generalist performance on VQA and LVLM benchmarks. \* donates the dataset has been trained during SFT stage. We compared with the latest state-of-the-art generalist models, including MiniGPT-4 (Zhu et al., 2023), IDEFICS-Instruct (Laurençon et al., 2023), OpenFlamingo (Awadalla et al., 2023), DreamLLM (Dong et al., 2023), InstructBLIP (Dai et al., 2023), Fuyu (Bavishi et al., 2023), Qwen-VL (Bai et al., 2023), LLaVA-1.5 (Liu et al., 2023b), mPLUG-Owl2 (Ye et al., 2023), SPHINX (Lin et al., 2023b), Emu2 (Sun et al., 2023a).

<table><tr><td rowspan="2">Method</td><td rowspan="2">LLM</td><td colspan="5">VQA</td><td colspan="7">LVLM-Benchmark</td></tr><tr><td>VQAv2</td><td>OKVQA</td><td>TextVQA</td><td>OCRVQA</td><td>ScienceQA</td><td>MM-Vet</td><td>SEED</td><td>MMBench</td><td>LLaVA</td><td>POPE</td><td>MMMU</td><td>MathVista</td></tr><tr><td>MiniGPT-4</td><td>Vicuna-7B</td><td>-</td><td>-</td><td>0.6</td><td>-</td><td>39.6</td><td>22.1</td><td>47.4</td><td>23.0</td><td>45.1</td><td>-</td><td>-</td><td>23.1</td></tr><tr><td>IDEFICS-Instruct</td><td>LLaMA-65B</td><td>37.4</td><td>36.9</td><td>32.9</td><td>-</td><td>61.8</td><td>39.7</td><td>53.2</td><td>54.5</td><td>56.9</td><td>-</td><td>-</td><td>26.2</td></tr><tr><td>OpenFlamingo</td><td>MPT-7B</td><td>53.0</td><td>38.3</td><td>28.3</td><td>-</td><td>44.8</td><td>24.8</td><td>42.7</td><td>5.7</td><td>34.2</td><td>-</td><td>26.3</td><td>18.6</td></tr><tr><td>DreamLLM</td><td>Vicuna-7B</td><td>56.6</td><td>44.3</td><td>34.9</td><td>-</td><td>-</td><td>35.9</td><td>-</td><td>49.9</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>InstructBLIP</td><td>Vicuna-7B</td><td>-</td><td>-</td><td>50.1</td><td>-</td><td>60.5</td><td>26.2</td><td>58.8</td><td>33.9</td><td>59.8</td><td>53.8</td><td>-</td><td>25.3</td></tr><tr><td>Fuyu</td><td>Fuyu-8B</td><td>74.2*</td><td>60.6*</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>27.4</td><td>-</td></tr><tr><td>Qwen-VL-Chat</td><td>Qwen-7B</td><td>78.2*</td><td>56.6*</td><td>61.5*</td><td>70.5*</td><td>68.8</td><td>-</td><td>65.4</td><td>61.8</td><td>67.7</td><td>-</td><td>32.9</td><td>33.8</td></tr><tr><td>LLaVA-1.5</td><td>Vicuna-7B</td><td>78.5*</td><td>-</td><td>58.2*</td><td>-</td><td>66.8</td><td>30.5</td><td>58.6</td><td>64.3</td><td>60.7</td><td>85.9</td><td>-</td><td>23.6</td></tr><tr><td>mPLUG-Owl2</td><td>LLaMA2-7B</td><td>79.4*</td><td>57.7*</td><td>58.2*</td><td>-</td><td>68.7</td><td>36.2</td><td>64.1</td><td>64.5</td><td>25.0</td><td>86.2</td><td>32.1</td><td>25.3</td></tr><tr><td>Unified-IO2</td><td>UIO-2XXL</td><td>79.4*</td><td>55.5*</td><td>-</td><td>-</td><td>86.2*</td><td>-</td><td>65.6</td><td>71.5</td><td>-</td><td>87.7</td><td>-</td><td>-</td></tr><tr><td>LLaVA-1.5</td><td>Vicuna-13B</td><td>80.0*</td><td>-</td><td>61.3*</td><td>-</td><td>71.6</td><td>35.4</td><td>61.6</td><td>67.7</td><td>64.6</td><td>85.9</td><td>33.6</td><td>26.1</td></tr><tr><td>SPHINX-2k</td><td>LLaMA2 13B</td><td>80.7*</td><td>62.6*</td><td>61.2*</td><td>67.8*</td><td>70.6</td><td>40.2</td><td>71.6</td><td>65.9</td><td>-</td><td>87.2</td><td>32.9</td><td>27.8</td></tr><tr><td>Emu2-Chat</td><td>LLaMA-33B</td><td>84.9*</td><td>64.8*</td><td>66.6*</td><td>-</td><td>-</td><td>48.5</td><td>62.8</td><td>63.6</td><td>56.4</td><td>-</td><td>34.1</td><td>-</td></tr><tr><td>CogVLM-Chat</td><td>Vicuna-7B</td><td>82.3*</td><td>64.8*</td><td>70.4*</td><td>73.8*</td><td>91.2*</td><td>51.1</td><td>72.5</td><td>77.6</td><td>77.8</td><td>87.9</td><td>41.1</td><td>34.5</td></tr></table>

Table 3. Results on Referring Expression Comprehension and Grounded Visual Question Answering.

<table><tr><td rowspan="2">Type</td><td rowspan="2">Model</td><td colspan="3">RefCOCO</td><td colspan="3">RefCOCO+</td><td colspan="2">RefCOCOg</td><td>Visual7W</td></tr><tr><td>val</td><td>test-A</td><td>test-B</td><td>val</td><td>test-A</td><td>test-B</td><td>val</td><td>test</td><td>test</td></tr><tr><td rowspan="7">Generalist</td><td>OFA-L* (Wang et al., 2022b)</td><td>79.96</td><td>83.67</td><td>76.39</td><td>68.29</td><td>76.00</td><td>61.75</td><td>67.57</td><td>67.58</td><td>-</td></tr><tr><td>VisionLLM-H (Wang et al., 2023b)</td><td>-</td><td>86.70</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Shikra-7B (Chen et al., 2023a)</td><td>87.01</td><td>90.61</td><td>80.24</td><td>81.60</td><td>87.36</td><td>72.12</td><td>82.27</td><td>82.19</td><td>-</td></tr><tr><td>Shikra-13B (Chen et al., 2023a)</td><td>87.83</td><td>91.11</td><td>81.81</td><td>82.89</td><td>87.79</td><td>74.41</td><td>82.64</td><td>83.16</td><td>85.33</td></tr><tr><td>Qwen-VL (Bai et al., 2023)</td><td>89.36</td><td>92.26</td><td>85.34</td><td>83.12</td><td>88.25</td><td>77.21</td><td>85.58</td><td>85.48</td><td>-</td></tr><tr><td>Ferret-13B (You et al., 2023)</td><td>89.48</td><td>92.41</td><td>84.36</td><td>82.81</td><td>88.14</td><td>75.17</td><td>85.83</td><td>86.34</td><td>-</td></tr><tr><td>CogVLM-Grounding</td><td>92.76</td><td>94.75</td><td>88.99</td><td>88.68</td><td>92.91</td><td>83.39</td><td>89.75</td><td>90.79</td><td>91.05</td></tr><tr><td rowspan="3">Specialist</td><td>G-DINO-L (Liu et al., 2023e)</td><td>90.56</td><td>93.19</td><td>88.24</td><td>82.75</td><td>88.95</td><td>75.92</td><td>86.13</td><td>87.02</td><td>-</td></tr><tr><td>UNINEXT-H (Lin et al., 2023a)</td><td>92.64</td><td>94.33</td><td>91.46</td><td>85.24</td><td>89.63</td><td>79.79</td><td>88.73</td><td>89.37</td><td>-</td></tr><tr><td>ONE-PEACE (Wang et al., 2023a)</td><td>92.58</td><td>94.18</td><td>89.26</td><td>88.77</td><td>92.21</td><td>83.23</td><td>89.22</td><td>89.27</td><td>-</td></tr></table>

LLAMA-33B, leading by 15.7 and 2.6 points on MM-vet, 9.9 and 14.0 points on MMBench, respectively. Compared to IDEFICS-Instruct trained on LLaMA-65B, CogVLM's scores exceeded by 19.3, 23.1, and 20.9 points on Seed-Bench, MMBench, and LLaVA-Bench, respectively. Furthermore, CogVLM achieved a score of 41.1 on the MMMU dataset, and also scored 87.9 on the hallucination assessment dataset POPE, along with 35.2 on the multimodal mathematical reasoning benchmark MathVista. These impressive results not only showcase its robust reasoning abilities and multi-task generalization capabilities but also clearly demonstrate that CogVLM is significantly outpacing other models in these domains. Notably, shallow fusion models such as InstructBLIP and MiniGPT-4 underperformed across most benchmarks, despite InstructBLIP's extensive training on instructional data, underscoring the necessity of deep fusion for enhanced performance.

### 3.4 Visual Grounding

Table 3 shows the result on the standard visual grounding benchmarks. We find that our generalist model achieves state-of-the-art performance across the board, with a significant advantage over the previous or concurrent models. As shown in the bottom part of Table 3, our model even surpasses models that are specifically trained for individual tasks, achieving SOTA performance on 5 of 9 splits. For instance, in the RefCOCO val subset, our model attains a score of 92.76, surpassing UNINEXT-H's 92.64; in the RefCOCO+ test-A subset, it scores 92.91, exceeding ONE-PEACE's 92.21; and in the RefCOCOg test subset, it achieves 90.79, outperforming UNINEXT-H's 89.27. These results suggest a remarkable visual grounding capability of our model incorporating our training paradigm.

Table 4. Ablation studies for various components and training settings. VE refers to visual expert.

<table><tr><td>Ablated Aspects</td><td>Original Setting</td><td>Ablated Setting</td><td>Trainable params</td><td>COCO CIDEr↑</td><td>NoCaps CIDEr↑</td><td>OKVQA top1↑</td><td>TextVQA top1↑</td><td>VQAv2 top1↑</td></tr><tr><td rowspan="4">Tuned parameters</td><td rowspan="4">VE-full every layer +MLP Adapter</td><td>MLP Adapter</td><td>140M</td><td>131.2</td><td>111.5</td><td>55.1</td><td>40.7</td><td>73.8</td></tr><tr><td>LLM+MLP Adapter</td><td>6.9B</td><td>140.3</td><td>118.5</td><td>56.8</td><td>44.7</td><td>78.9</td></tr><tr><td>VE-full every 4th layer</td><td>1.7B</td><td>138.7</td><td>117.4</td><td>58.9</td><td>44.1</td><td>77.6</td></tr><tr><td>VE-FFN every layer</td><td>4.4B</td><td>140.0</td><td>118.7</td><td>58.2</td><td>45.1</td><td>78.6</td></tr><tr><td>Init method</td><td>From LLM</td><td>Random init</td><td>6.6B</td><td>138.0</td><td>117.9</td><td>55.9</td><td>44.0</td><td>79.1</td></tr><tr><td>Visual attention mask</td><td>Causal mask</td><td>Full mask</td><td>6.6B</td><td>141.0</td><td>117.2</td><td>57.4</td><td>45.1</td><td>79.6</td></tr><tr><td>Image SSL loss</td><td>✕</td><td>√ (clip feature)</td><td>6.6B</td><td>142.9</td><td>119.8</td><td>58.7</td><td>45.9</td><td>79.7</td></tr><tr><td>Visual encoder</td><td>EVA2-E</td><td>EVA2-L</td><td>6.6B</td><td>141.4</td><td>122.5</td><td>59.2</td><td>42.8</td><td>79.0</td></tr><tr><td>EMA</td><td>✓</td><td>✕</td><td>6.6B</td><td>143.1</td><td>119.2</td><td>57.1</td><td>43.8</td><td>79.4</td></tr><tr><td>CogVLM (ours)</td><td>—</td><td>—</td><td>6.6B</td><td>142.8</td><td>120.1</td><td>59.3</td><td>45.3</td><td>80.0</td></tr></table>

### 3.5 Ablation Study

To understand the impact of various components and settings on our model's performance, we conduct an extensive ablation study for 6,000 iterations and a batch size of 8,192. Table 4 summarizes the results about the following aspects:

Model structure and tuned parameters. To investigate the effectiveness of CogVLM's model, we conduct ablation studies on several structure variants and tuning strategies, including: 1) tuning only the MLP Adapter layer; 2) tuning all LLM parameters and the Adapter without adding visual expert; 3) only adding visual expert at every 4th LLM layer; and 4) only add visual expert to FFNs at all layers.

From the results, we can see that shallow vision-language alignment, i.e. only tuning the adapter layer (similar to the method used in BLIP-2), results in a significantly inferior performance. Also, the performance of training the visual expert is higher than that of training the LLM, especially on the datasets that require external knowledge, even though the training parameters are roughly the same. We also compare with other variants of adding visual expert, including a. inserting an expert module every 4 layers and b. removing the attention part from the expert. Both of them result in a certain degree of performance decline, but within an acceptable range, which provides some guidance for balancing computational overhead and model performance.

Initialization Method. As for visual expert's initialization method, we compare initialization with weights from LLM to random initialization. Our results across various datasets demonstrate that initialization with LLM's weights consistently achieve superior performance. This indicates that the transformer architecture pre-trained on language data possesses a certain capability to process visual tokens. Moreover, it can serve as a more effective starting point for multimodal pre-training initialization.

Visual Attention Mask. We empirically find that using a causal mask on visual tokens yields a better result in comparison with a full mask. This is slightly counterintuitive, as using a bidirectional attention mask allows access to more information than a causal mask. We hypothesize the possible explanation for this phenomenon is that the causal mask better fits the inherent structure of LLMs.

Image SSL Loss. We also investigated the self-supervised learning loss on image features, where each visual feature predicts the CLIP feature of the next position for visual self-supervision. Align with the observation from PaLI-X (Chen et al., 2023b), we find it brings no improvement on downstream tasks, although we indeed observed improvements in small models in our early experiments.

Visual Encoder. we substituted the 300M-parameter EVA2-L model for the 4.4B-parameter EVA2-E to investigate the impact of visual encoder parameters on various tasks. The results indicated that there was only a slight decrease in performance across most benchmarks. However, a notable exception was observed in the text-oriented dataset TextVQA, where we recorded a decline of 2.5.

EMA. We utilize EMA (Exponential Moving Average) during pretraining. The ablation results show that EMA often brings improvements across various tasks compared to not using it.

## 4 Conclusion

In this paper, we introduce CogVLM, an open visual language foundation model. CogVLM shifts the paradigm for VLM training from shallow alignment to deep fusion, achieving state-of-the-art performance on 17 classic multimodal benchmarks.

The VLM training is still in its infancy, and there are many directions to explore, for example, better SFT alignment, RLHF and anti-hallucination. Since the previous famous VLMs are mostly closed-source, we believe CogVLM will be a solid foundation for future multi-modal research.

## References

Agrawal, H., Desai, K., Wang, Y., Chen, X., Jain, R., Johnson, M., Batra, D., Parikh, D., Lee, S., and Anderson, P. Nocaps: Novel object captioning at scale. In Proceedings of the IEEE/CVF international conference on computer vision, pp. 8948–8957, 2019.

Alayrac, J.-B., Donahue, J., Luc, P., Miech, A., Barr, I., Hasson, Y., Lenc, K., Mensch, A., Millican, K., Reynolds, M., et al. Flamingo: a visual language model for few-shot learning. Advances in Neural Information Processing Systems, 35:23716–23736, 2022.

Antol, S., Agrawal, A., Lu, J., Mitchell, M., Batra, D., Zitnick, C. L., and Parikh, D. Vqa: Visual question answering. In Proceedings of the IEEE international conference on computer vision, pp. 2425–2433, 2015.

Awadalla, A., Gao, I., Gardner, J., Hessel, J., Hanafy, Y., Zhu, W., Marathe, K., Bitton, Y., Gadre, S., Sagawa, S., Jitsev, J., Kornblith, S., Koh, P. W., Ilharco, G., Wortsman, M., and Schmidt, L. Openflamingo: An open-source framework for training large autoregressive vision-language models. arXiv preprint arXiv:2308.01390, 2023.

Bai, J., Bai, S., Yang, S., Wang, S., Tan, S., Wang, P., Lin, J., Zhou, C., and Zhou, J. Qwen-vl: A frontier large vision-language model with versatile abilities. arXiv preprint arXiv:2308.12966, 2023.

Bavishi, R., Elsen, E., Hawthorne, C., Nye, M., Odena, A., Somani, A., and Taşırlar, S. Introducing our multimodal models, 2023. URL https://www.adept.ai/blog/fuyu-8b.

Byeon, M., Park, B., Kim, H., Lee, S., Baek, W., and Kim, S. Coyo-700m: Image-text pair dataset. https://github.com/kakaobrain/coyo-dataset, 2022.

Cadene, R., Ben-Younes, H., Cord, M., and Thome, N. Murel: Multimodal relational reasoning for visual question answering. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 1989–1998, 2019.

Chen, K., Zhang, Z., Zeng, W., Zhang, R., Zhu, F., and Zhao, R. Shikra: Unleashing multimodal llm's referential dialogue magic. arXiv preprint arXiv:2306.15195, 2023a.

Chen, T., Li, L., Saxena, S., Hinton, G., and Fleet, D. J. A generalist framework for panoptic segmentation of images and videos. arXiv preprint arXiv:2210.06366, 2022a.

Chen, X., Wang, X., Changpinyo, S., Piergiovanni, A., Padlewski, P., Salz, D., Goodman, S., Grycner, A., Mustafa, B., Beyer, L., et al. Pali: A jointly-scaled multilingual language-image model. arXiv preprint arXiv:2209.06794, 2022b.

Chen, X., Djolonga, J., Padlewski, P., Mustafa, B., Changpinyo, S., Wu, J., Ruiz, C. R., Goodman, S., Wang, X., Tay, Y., et al. Pali-x: On scaling up a multilingual vision and language model. arXiv preprint arXiv:2305.18565, 2023b.

Chiang, W.-L., Li, Z., Lin, Z., Sheng, Y., Wu, Z., Zhang, H., Zheng, L., Zhuang, S., Zhuang, Y., Gonzalez, J. E., et al. Vicuna: An open-source chatbot impressing gpt-4 with 90%\* chatgpt quality. See https://vicuna.lmsys.org (accessed 14 April 2023), 2023.

Cornia, M., Baraldi, L., Fiameni, G., and Cucchiara, R. Universal captioner: Long-tail vision-and-language model training through content-style separation. arXiv preprint arXiv:2111.12727, 1(2):4, 2021.

Dai, W., Li, J., Li, D., Tiong, A. M. H., Zhao, J., Wang, W., Li, B., Fung, P., and Hoi, S. Instructblip: Towards general-purpose vision-language models with instruction tuning, 2023.

Dong, R., Han, C., Peng, Y., Qi, Z., Ge, Z., Yang, J., Zhao, L., Sun, J., Zhou, H., Wei, H., et al. Dreamllm: Synergistic multimodal comprehension and creation. arXiv preprint arXiv:2309.11499, 2023.

Driess, D., Xia, F., Sajjadi, M. S., Lynch, C., Chowdhery, A., Ichter, B., Wahid, A., Tompson, J., Vuong, Q., Yu, T., et al. Palm-e: An embodied multimodal language model. arXiv preprint arXiv:2303.03378, 2023.

Hendrycks, D., Burns, C., Basart, S., Zou, A., Mazeika, M., Song, D., and Steinhardt, J. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300, 2020.

Honnibal, M. and Johnson, M. An improved non-monotonic transition system for dependency parsing. In Proceedings of the 2015 conference on empirical methods in natural language processing, pp. 1373–1378, 2015.

Hu, E. J., Shen, Y., Wallis, P., Allen-Zhu, Z., Li, Y., Wang, S., Wang, L., and Chen, W. Lora: Low-rank adaptation of large language models. arXiv preprint arXiv:2106.09685, 2021.

Hu, X., Gan, Z., Wang, J., Yang, Z., Liu, Z., Lu, Y., and Wang, L. Scaling up vision-language pre-training for image captioning. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 17980–17989, 2022.

Kafle, K. and Kanan, C. An analysis of visual question answering algorithms. In Proceedings of the IEEE international conference on computer vision, pp. 1965–1973, 2017.

Kazemzadeh, S., Ordonez, V., Matten, M., and Berg, T. Referitgame: Referring to objects in photographs of natural scenes. In Proceedings of the 2014 conference on empirical methods in natural language processing (EMNLP), pp. 787–798, 2014.

Krasin, I., Duerig, T., Alldrin, N., Ferrari, V., Abu-El-Haija, S., Kuznetsova, A., Rom, H., Uijlings, J., Popov, S., Veit, A., et al. Openimages: A public dataset for large-scale multi-label and multi-class image classification. Dataset available from https://github.com/openimages, 2(3):18, 2017.

Krishna, R., Zhu, Y., Groth, O., Johnson, J., Hata, K., Kravitz, J., Chen, S., Kalantidis, Y., Li, L.-J., Shamma, D. A., et al. Visual genome: Connecting language and vision using crowdsourced dense image annotations. International journal of computer vision, 123:32–73, 2017.

Laurençon, H., Saulnier, L., Tronchon, L., Bekman, S., Singh, A., Lozhkov, A., Wang, T., Karamcheti, S., Rush, A. M., Kiela, D., Cord, M., and Sanh, V. Obelics: An open web-scale filtered dataset of interleaved image-text documents, 2023.

Li, B., Wang, R., Wang, G., Ge, Y., Ge, Y., and Shan, Y. Seed-bench: Benchmarking multimodal llms with generative comprehension. arXiv preprint arXiv:2307.16125, 2023a.

Li, J., Li, D., Savarese, S., and Hoi, S. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. arXiv preprint arXiv:2301.12597, 2023b.

Li, Y., Du, Y., Zhou, K., Wang, J., Zhao, W. X., and Wen, J.-R. Evaluating object hallucination in large vision-language models. arXiv preprint arXiv:2305.10355, 2023c.

Lin, F., Yuan, J., Wu, S., Wang, F., and Wang, Z. Uninext: Exploring a unified architecture for vision recognition. arXiv preprint arXiv:2304.13700, 2023a.

Lin, T.-Y., Maire, M., Belongie, S., Hays, J., Perona, P., Ramanan, D., Dollár, P., and Zitnick, C. L. Microsoft coco: Common objects in context. In Computer Vision–ECCV 2014: 13th European Conference, Zurich, Switzerland, September 6-12, 2014, Proceedings, Part V 13, pp. 740–755. Springer, 2014.

Lin, Z., Liu, C., Zhang, R., Gao, P., Qiu, L., Xiao, H., Qiu, H., Lin, C., Shao, W., Chen, K., et al. Sphinx: The joint mixing of weights, tasks, and visual embeddings for multi-modal large language models. arXiv preprint arXiv:2311.07575, 2023b.

Liu, F., Lin, K., Li, L., Wang, J., Yacoob, Y., and Wang, L. Aligning large multi-modal model with robust instruction tuning. arXiv preprint arXiv:2306.14565, 2023a.

Liu, H., Li, C., Li, Y., and Lee, Y. J. Improved baselines with visual instruction tuning. arXiv preprint arXiv:2310.03744, 2023b.

Liu, H., Li, C., Wu, Q., and Lee, Y. J. Visual instruction tuning. arXiv preprint arXiv:2304.08485, 2023c.

Liu, J., Wang, L., and Yang, M.-H. Referring expression generation and comprehension via attributes. In Proceedings of the IEEE International Conference on Computer Vision, pp. 4856–4864, 2017.

Liu, S., Fan, L., Johns, E., Yu, Z., Xiao, C., and Anandkumar, A. Prismer: A vision-language model with an ensemble of experts. arXiv preprint arXiv:2303.02506, 2023d.

Liu, S., Zeng, Z., Ren, T., Li, F., Zhang, H., Yang, J., Li, C., Yang, J., Su, H., Zhu, J., et al. Grounding dino: Marrying dino with grounded pre-training for open-set object detection. arXiv preprint arXiv:2303.05499, 2023e.

Liu, X., Zheng, Y., Du, Z., Ding, M., Qian, Y., Yang, Z., and Tang, J. Gpt understands, too. AI Open, 2023f.

Liu, Y., Duan, H., Zhang, Y., Li, B., Zhang, S., Zhao, W., Yuan, Y., Wang, J., He, C., Liu, Z., et al. Mmbench: Is your multi-modal model an all-around player? arXiv preprint arXiv:2307.06281, 2023g.

Lu, P., Mishra, S., Xia, T., Qiu, L., Chang, K.-W., Zhu, S.-C., Tafjord, O., Clark, P., and Kalyan, A. Learn to explain: Multimodal reasoning via thought chains for science question answering. Advances in Neural Information Processing Systems, 35:2507–2521, 2022.

Lu, P., Bansal, H., Xia, T., Liu, J., Li, C., Hajishirzi, H., Cheng, H., Chang, K.-W., Galley, M., and Gao, J. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. arXiv preprint arXiv:2310.02255, 2023.

Mao, J., Huang, J., Toshev, A., Camburu, O., Yuille, A. L., and Murphy, K. Generation and comprehension of unambiguous object descriptions. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 11–20, 2016.

Marino, K., Rastegari, M., Farhadi, A., and Mottaghi, R. Ok-vqa: A visual question answering benchmark requiring external knowledge. In Proceedings of the IEEE/cvf conference on computer vision and pattern recognition, pp. 3195–3204, 2019.

Mishra, A., Shekhar, S., Singh, A. K., and Chakraborty, A. Ocr-vqa: Visual question answering by reading text in images. In 2019 international conference on document analysis and recognition (ICDAR), pp. 947–952. IEEE, 2019.

Peng, Z., Wang, W., Dong, L., Hao, Y., Huang, S., Ma, S., and Wei, F. Kosmos-2: Grounding multimodal large language models to the world. arXiv preprint arXiv:2306.14824.

Plummer, B. A., Wang, L., Cervantes, C. M., Caicedo, J. C., Hockenmaier, J., and Lazebnik, S. Flickr30k entities: Collecting region-to-phrase correspondences for richer image-to-sentence models. In Proceedings of the IEEE international conference on computer vision, pp. 2641–2649, 2015.

Raffel, C., Shazeer, N., Roberts, A., Lee, K., Narang, S., Matena, M., Zhou, Y., Li, W., and Liu, P. J. Exploring the limits of transfer learning with a unified text-to-text transformer. The Journal of Machine Learning Research, 21(1):5485–5551, 2020.

Schuhmann, C., Beaumont, R., Vencu, R., Gordon, C., Wightman, R., Cherti, M., Coombes, T., Katta, A., Mullis, C., Wortsman, M., et al. Laion-5b: An open large-scale dataset for training next generation image-text models. Advances in Neural Information Processing Systems, 35:25278–25294, 2022.

Shazeer, N. Glu variants improve transformer. arXiv preprint arXiv:2002.05202, 2020.

Shrestha, R., Kafle, K., and Kanan, C. Answer them all! toward universal visual question answering models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 10472–10481, 2019.

Sidorov, O., Hu, R., Rohrbach, M., and Singh, A. Textcaps: a dataset for image captioning with reading comprehension. In Computer Vision–ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part II 16, pp. 742–758. Springer, 2020.

Singh, A., Natarajan, V., Shah, M., Jiang, Y., Chen, X., Batra, D., Parikh, D., and Rohrbach, M. Towards vqa models that can read. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 8317–8326, 2019.

Sun, Q., Cui, Y., Zhang, X., Zhang, F., Yu, Q., Luo, Z., Wang, Y., Rao, Y., Liu, J., Huang, T., et al. Generative multimodal models are in-context learners. arXiv preprint arXiv:2312.13286, 2023a.

Sun, Q., Fang, Y., Wu, L., Wang, X., and Cao, Y. Eva-clip: Improved training techniques for clip at scale. arXiv preprint arXiv:2303.15389, 2023b.

Touvron, H., Martin, L., Stone, K., Albert, P., Almahairi, A., Babaei, Y., Bashlykov, N., Batra, S., Bhargava, P., Bhosale, S., et al. Llama 2: Open foundation and fine-tuned chat models. arXiv preprint arXiv:2307.09288, 2023.

Tsimpoukelli, M., Menick, J. L., Cabi, S., Eslami, S., Vinyals, O., and Hill, F. Multimodal few-shot learning with frozen language models. Advances in Neural Information Processing Systems, 34:200–212, 2021.

Wang, J., Yang, Z., Hu, X., Li, L., Lin, K., Gan, Z., Liu, Z., Liu, C., and Wang, L. Git: A generative image-to-text transformer for vision and language. arXiv preprint arXiv:2205.14100, 2022a.

Wang, P., Yang, A., Men, R., Lin, J., Bai, S., Li, Z., Ma, J., Zhou, C., Zhou, J., and Yang, H. Ofa: Unifying architectures, tasks, and modalities through a simple sequence-to-sequence learning framework. In International Conference on Machine Learning, pp. 23318–23340. PMLR, 2022b.

Wang, P., Wang, S., Lin, J., Bai, S., Zhou, X., Zhou, J., Wang, X., and Zhou, C. One-peace: Exploring one general representation model toward unlimited modalities. arXiv preprint arXiv:2305.11172, 2023a.

Wang, W., Chen, Z., Chen, X., Wu, J., Zhu, X., Zeng, G., Luo, P., Lu, T., Zhou, J., Qiao, Y., et al. Visionllm: Large language model is also an open-ended decoder for vision-centric tasks. arXiv preprint arXiv:2305.11175, 2023b.

Wang, Z., Yu, J., Yu, A. W., Dai, Z., Tsvetkov, Y., and Cao, Y. Simvlm: Simple visual language model pretraining with weak supervision. arXiv preprint arXiv:2108.10904, 2021.

Ye, Q., Xu, H., Ye, J., Yan, M., Liu, H., Qian, Q., Zhang, J., Huang, F., and Zhou, J. mplug-owl2: Revolutionizing multi-modal large language model with modality collaboration. arXiv preprint arXiv:2311.04257, 2023.

You, H., Zhang, H., Gan, Z., Du, X., Zhang, B., Wang, Z., Cao, L., Chang, S.-F., and Yang, Y. Ferret: Refer and ground anything anywhere at any granularity. arXiv preprint arXiv:2310.07704, 2023.

Yu, J., Wang, Z., Vasudevan, V., Yeung, L., Seyedhosseini, M., and Wu, Y. Coca: Contrastive captioners are image-text foundation models. arXiv preprint arXiv:2205.01917, 2022.

Yu, L., Poirson, P., Yang, S., Berg, A. C., and Berg, T. L. Modeling context in referring expressions. In Computer Vision–ECCV 2016: 14th European Conference, Amsterdam, The Netherlands, October 11-14, 2016, Proceedings, Part II 14, pp. 69–85. Springer, 2016.

Yu, W., Yang, Z., Li, L., Wang, J., Lin, K., Liu, Z., Wang, X., and Wang, L. Mm-vet: Evaluating large multimodal models for integrated capabilities. arXiv preprint arXiv:2308.02490, 2023.

Yue, X., Ni, Y., Zhang, K., Zheng, T., Liu, R., Zhang, G., Stevens, S., Jiang, D., Ren, W., Sun, Y., et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. arXiv preprint arXiv:2311.16502, 2023.

Zhang, H., Zhang, P., Hu, X., Chen, Y.-C., Li, L., Dai, X., Wang, L., Yuan, L., Hwang, J.-N., and Gao, J. Glipv2: Unifying localization and vision-language understanding. Advances in Neural Information Processing Systems, 35:36067–36080, 2022.

Zhang, P., Li, X., Hu, X., Yang, J., Zhang, L., Wang, L., Choi, Y., and Gao, J. Vinvl: Revisiting visual representations in vision-language models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pp. 5579–5588, 2021.

Zhang, Y., Zhang, R., Gu, J., Zhou, Y., Lipka, N., Yang, D., and Sun, T. Llavar: Enhanced visual instruction tuning for text-rich image understanding, 2023.

Zhu, D., Chen, J., Shen, X., Li, X., and Elhoseiny, M. Minigpt-4: Enhancing vision-language understanding with advanced large language models. arXiv preprint arXiv:2304.10592, 2023.

Zhu, Y., Groth, O., Bernstein, M., and Fei-Fei, L. Visual7w: Grounded question answering in images. In Proceedings of the IEEE conference on computer vision and pattern recognition, pp. 4995–5004, 2016.

## A Appendix

### A.1 Details of Training Settings

We report the details of parameter settings during pre-training and multitask training in Table 5 and Table 6.

Table 5. Hyperparameters for pre-training model.

<table><tr><td>Hyperparameters</td><td>Stage 1</td><td>Stage 2</td></tr><tr><td>Total steps</td><td>120,000</td><td>60,000</td></tr><tr><td>Warmup steps</td><td>12,000</td><td>1,200</td></tr><tr><td>Batch size</td><td>8,192</td><td>1,024</td></tr><tr><td>Learning rate</td><td> $1e^{-4}$ </td><td> $1e^{-5}$ </td></tr><tr><td>Learning rate decay</td><td colspan="2">Cosine</td></tr><tr><td>Weight decay</td><td colspan="2">0.05</td></tr><tr><td>Dropout ratio</td><td colspan="2">0.1</td></tr><tr><td>Adam  $\epsilon$ </td><td colspan="2"> $1e^{-8}$ </td></tr><tr><td>Adam  $\beta$ </td><td colspan="2">(0.9, 0.95)</td></tr><tr><td>Textual encoder</td><td colspan="2">Vicuna-1.5-7B</td></tr><tr><td>Visual encoder</td><td colspan="2">EVA2-CLIP-E</td></tr><tr><td>Patch size</td><td colspan="2">14</td></tr><tr><td>Input resolution</td><td> $224^{2}$ </td><td> $224^{2} \rightarrow 490^{2}$ </td></tr></table>

Table 6. Hyperparameters for multitask finetuning CogVLM.

<table><tr><td>Hyperparameters</td><td>Multitask</td></tr><tr><td>Learning rate</td><td> $1e^{-5}$ </td></tr><tr><td>Total steps</td><td>6,000</td></tr><tr><td>Batch size</td><td>1,024</td></tr><tr><td>AdamW  $\epsilon$ </td><td> $1e^{-8}$ </td></tr><tr><td>AdamW  $\beta$ </td><td>(0.9, 0.95)</td></tr><tr><td>Weight decay</td><td>0.1</td></tr><tr><td>Dropout ratio</td><td>0.1</td></tr><tr><td>Input resolution</td><td> $490^{2}$ </td></tr></table>

### A.2 Details of Associated Datasets

In this section, we introduce the details of datasets and their use in our evaluation process for all associated benchmarks.

#### A.2.1 IMAGE CAPTIONING

\- COCO (Lin et al., 2014) The Captions in COCO dataset are collected using Amazon's Mechanical Turk (AMT) workers who are given instructions to control the quality. The dataset contains 330K images, where the train, validation and test sets contain 413,915 captions for 82,783 images, 202,520 captions for 40,504 images, and 379,249 captions for 40,775 images respectively.

\- NoCaps (Agrawal et al., 2019). NoCaps is a large-scale benchmark for novel object captioning, containing nearly 400 novel object classes compared to COCO. The validation and test set comprised of 4,500 and 10,600 images, respectively, sourced from the Open Images (Krasin et al., 2017) and annotated with 11 human-generated captions per image, and each set is subdivided into three domains: “in”, “near”, and “out”, with objects in the “out-domain” never appearing in the COCO dataset.

Table 7. Summary of the evaluation benchmarks.

<table><tr><td>Task</td><td>Dataset</td><td>Description</td><td>Split</td><td>Metrics</td></tr><tr><td rowspan="4">Image Caption</td><td>NoCaps</td><td>Captioning of natural images.</td><td>val</td><td>CIDEr (↑)</td></tr><tr><td>Flickr</td><td>Captioning of natural images.</td><td>karpathy-test</td><td>CIDEr (↑)</td></tr><tr><td>COCO</td><td>Captioning of natural images.</td><td>karpathy-test</td><td>CIDEr (↑)</td></tr><tr><td>TextCaps</td><td>Captioning of natural images containing text.</td><td>test</td><td>CIDEr (↑)</td></tr><tr><td rowspan="4">General VQA</td><td>VQAv2</td><td>VQA on natural images.</td><td>test-dev</td><td>VQA Score(↑)</td></tr><tr><td>OK-VQA</td><td>VQA on natural images requiring outside knowledge.</td><td>val</td><td>VQA Score (↑)</td></tr><tr><td>ScienceQA</td><td>Multi-choice VQA on a diverse set of science topics</td><td>test</td><td>Accuracy (↑)</td></tr><tr><td>TDIUC</td><td>VQA on natural images with detailed question types.</td><td>val</td><td>VQA Score (↑)</td></tr><tr><td rowspan="2">Text-oriented VQA</td><td>OCR-VQA</td><td>VQA on images of book covers.</td><td>test</td><td>EM (↑)</td></tr><tr><td>TextVQA</td><td>VQA on natural images containing text.</td><td>val</td><td>VQA Score (↑)</td></tr><tr><td rowspan="7">LVLM Benchmarks</td><td>MM-Vet</td><td>Open-ended VQA on a diverse set of topics</td><td>test</td><td>GPT4 Score(↑)</td></tr><tr><td>SEED-Bench</td><td>Multi-choice VQA on a diverse set of topics</td><td>IMG</td><td>Accuracy (↑)</td></tr><tr><td>MMBench</td><td>Multi-choice VQA on a diverse set of topics</td><td>test</td><td>Accuracy (↑)</td></tr><tr><td>LLaVA-Bench</td><td>Open-ended VQA for testing instruction following abilities</td><td>In-the-Wild</td><td>GPT4 Score(↑)</td></tr><tr><td>POPE</td><td>Multi-choice VQA for testing hallucinations</td><td>overall</td><td>Accuracy (↑)</td></tr><tr><td>MMMU</td><td>VQA on a diverse set of topics</td><td>test</td><td>Accuracy (↑)</td></tr><tr><td>MathVista</td><td>VQA for Measuring Mathematical Abilities</td><td>test-mini</td><td>Accuracy (↑)</td></tr><tr><td rowspan="4">Grounding</td><td>RefCOCO</td><td>Refer grounding on natural images.</td><td>overall</td><td>Accuracy (↑)</td></tr><tr><td>RefCOCO+</td><td>Refer grounding on natural images.</td><td>overall</td><td>Accuracy (↑)</td></tr><tr><td>RefCOCOg</td><td>Refer grounding on natural images.</td><td>overall</td><td>Accuracy (↑)</td></tr><tr><td>Visual7W</td><td>VQA with referential regions selection.</td><td>val</td><td>Accuracy (↑)</td></tr></table>

\- Flickr30K (Plummer et al., 2015). Flickr30K is a high-quality dataset consists of 31,783 images of everyday life activities, envets and scenes (all harvested from the online website Flickr) and 158,915 captions (obtained via crodsourcing). Each image in this dataset is described independently by five annotators who are not familiar with the specific entities and circumstances depicted in them.

\- TextCaps (Sidorov et al., 2020) Textcaps is a dataset with 145k captions for 28k images. The design purpose of the TextCaps dataset is to effectively integrate textual information with visual context into captions, requiring the model to have both excellent OCR capabilities and strong captioning abilities.

#### A.2.2 GENERAL VQA

\- VQAv2 (Antol et al., 2015) VQAv2 encompasses over 200,000 images, paired with more than 1.1 million questions that have collectively garnered over 11 million answers. Questions span various types, including yes/no, counting, and open-ended queries.

\- OKVQA (Marino et al., 2019) The OK-VQA (Outside Knowledge Visual Question Answering) dataset is specifically designed to probe visual question answering capabilities that necessitate external knowledge or common sense beyond image content. It has 14,055 open-ended questions and 5 ground truth answers per question.

\- ScienceQA (Lu et al., 2022) The ScienceQA dataset comprises 21,208 multimodal multiple-choice questions spanning three diverse subjects: natural science, language science, and social science. Each question is annotated with explanations linked to relevant lectures.

\- TDIUC (Shrestha et al., 2019) The TDIUC dataset features 1.6M questions across 170K images from MS COCO and Visual Genome. Categorized into 12 distinct question types, it ranges from basic tasks like identifying objects or colors to more advanced reasoning like counting or positional discernment.

#### A.2.3 TEXT-ORIENTED VQA

\- OCRVQA (Mishra et al., 2019) OCR-VQA consists of 207,572 book cover images with over 1 million question-answer pairs.

\- TextVQA (Singh et al., 2019) TextVQA is a dataset with 45,336 questions on 28,408 images that challenges models to detect, read, and reason about text within images to provide answers.

### A.3 LVLM Benchmarks

\- MM-Vet (Yu et al., 2023) MM-Vet defines six core VL capabilities and examines 16 integrations of interest derived from the combinations of these capabilities. It employs an evaluator based on LLMs for open-ended outputs, capable of assessing across different question types and answer styles, thus deriving a unified scoring metric.

\- SEED-Bench (Li et al., 2023a) SEED-Bench is a dataset comprising 19K multiple-choice questions with precise human annotations, covering 12 evaluation dimensions, including understanding of image and video modalities. It obtains accurate answer options through manual annotations, enabling objective and efficient assessment of model performance.

\- MMBench (Liu et al., 2023g) MMBench comprises approximately 3000 multiple-choice questions, covering 20 different capability dimensions, aimed at evaluating various abilities of visual-language models. MMBench adopts a hierarchical capability dimension structure, including two high-level capability dimensions: perception and reasoning, as well as fine-grained capability dimensions such as object localization and attribute inference.

\- LLaVA-Bench (Liu et al., 2023c) LLaVA-Bench (In-the-Wild) is a benchmark dataset comprising 60 questions, designed to evaluate the multimodal instruction following capabilities of LMMs. It includes indoor and outdoor scenes, memes, paintings, sketches, etc., and is equipped with highly detailed, manually curated descriptions and appropriate question selections.

\- POPE (Li et al., 2023c) The POPE dataset is a binary classification query dataset specifically designed to evaluate object hallucination issues in LMMs. The random, popular, and adversarial subsets within the POPE dataset are constructed through different sampling strategies, totaling 8,910 entries.

\- MMMU (Yue et al., 2023) The MMMU dataset is a large-scale, multidisciplinary multimodal understanding and reasoning benchmark set, containing 11.5K questions. It covers 6 major disciplines, 30 topics, and 183 subfields, with question types including multiple-choice and open-ended questions. The dataset includes 30 types of images, such as charts, tables, chemical structures, photographs, paintings, musical scores, etc., testing the multimodal perception capabilities of models and their performance in expert-level tasks.

\- MathVista (Lu et al., 2023) MathVista is a new benchmark dataset that combines mathematical and visual understanding, comprising 31 existing multimodal datasets and 3 newly created datasets, totaling 6141 examples. These datasets encompass a diverse range of mathematical reasoning abilities, including seven types: algebra, arithmetic, geometry, logic, numerical common sense, science, and statistics. The goal is to comprehensively evaluate the capabilities of existing foundational models in mathematical reasoning and visual understanding.

#### A.3.1 GROUNDING

\- RefCOCO/RefCOCO+ (Liu et al., 2017) RefCOCO and RefCOCO+ evolved from the ReferItGame. Both subsets focus on images with two or more similar objects. RefCOCO, with 142,209 expressions across 19,994 images, places no linguistic constraints. Conversely, RefCOCO+ emphasizes appearance-centric descriptions, omitting locational terms, and comprises 141,564 expressions over 19,992 images.

\- RefCOCOg (Mao et al., 2016) The RefCOCOg subset was amassed through Amazon Mechanical Turk, where workers penned natural referring expressions for objects in MSCOCO images; it boasts 85,474 referring expressions spanning 26,711 images, each containing 2 to 4 objects of the same category.

\- Visual7W (Zhu et al., 2016). The Visual7W dataset is predominantly designed for VQA tasks, with a dedicated subset crafted for grounded VQA. In this subset, models are presented with an image accompanied by a “which”-type question, such as “Which is the small computer in the corner?”. Participants are then given four bounding boxes within the image, from which they must select the correct one as the answer. The grounded Visual7W part consists of 25,733 images and 188,068 questions.

\- Flickr30K-Entities (Plummer et al., 2015). The Flickr30K Entities dataset, a precursor in the realm of grounded captioning, encompasses a collection of 31,783 images accompanied by 158k captioning annotations. Every caption in this dataset has been meticulously annotated such that each noun phrase is linked with a manually delineated referential bounding box. In total, there are 276k such annotated bounding boxes provided within this dataset.

\- VisualGenome (Krishna et al., 2017). The VisualGenome dataset stands as a cornerstone in understanding the multifaceted relationships present within images. With a collection of over 100k images, each image is annotated in detail, capturing an average of 21 objects, 18 attributes, and 18 inter-object relationships. A unique aspect of this dataset is the alignment of objects, attributes, relationships, and region descriptions with standardized terminologies from WordNet. Specifically tailored for the REG and REC tasks, each annotated region in an image comes with a corresponding descriptive text, making it a rich resource for image understanding and semantic modeling. We use the subset with around 86k images and 3.6 million region-caption pairs for visual grounding.

![](images/63da5cea67a5f0cfca266aad19d3fe5b99d456ee957e8099268f67592430c882.webp)  
Figure 5. Performance on TDIUC benchmark with fine-grained questions classes.

## B Additional Fine-grained Experiments

To comprehensively investigate the proposed model on specific topics and question types, we further conduct extensive experiments on a representative benchmark, TDIUC (Kafle & Kanan, 2017). We use the publicly available split of val set as evaluation data, and the VQA accuracy calculated from their official scripts as the evaluation metric.

The experimental results on TDIUC compare our model against the specialist SOTA method MUREL (Cadene et al., 2019) are shown in Figure 5. From the experimental result, we can see that our model consistently outperforms the previous model on 12 specific question types, resulting in a 94.0 accuracy score compared to the previous SOTA of 88.2 on the overall dataset. These results demonstrate that our model exhibits comprehensive problem-solving skills on general VQA tasks.

## C Computational Efficiency

In this section, we compare the computational efficiency of our model with other state-of-the-art models, considering both pretraining and finetuning data from datasets such as VQAv2 and TextVQA. Owing to an optimized architecture and the utilization of high-quality pretraining data, our model demonstrates a marked reduction in resource consumption during training relative to models with comparable parameter magnitudes.

Table 8. Comparison of different models based on their computational efficiency. We use PFLOPS\*days as metrics.

<table><tr><td>Model</td><td>Pretraining Data</td><td>Pretraining compute</td><td>VQAv2 finetuning</td><td>TextVQA finetuning</td></tr><tr><td>PaLI-3B</td><td>1.6B</td><td>56</td><td>1.1</td><td>0.2</td></tr><tr><td>PaLI-17B</td><td>1.6B</td><td>453</td><td>4.5</td><td>0.9</td></tr><tr><td>Flamingo-80B</td><td>2.3B</td><td>1381*</td><td>N/A</td><td>N/A</td></tr><tr><td>GIT2-5.1B</td><td>12.9B</td><td>5513*</td><td>N/A</td><td>N/A</td></tr><tr><td>CogVLM</td><td>1.5B</td><td>230.1</td><td>1.2</td><td>0.13</td></tr></table>
