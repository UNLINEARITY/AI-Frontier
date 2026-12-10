---
id: google:paligemma-2-a-family-of-versatile-vlms-for-transfer
title: PaliGemma 2: A Family of Versatile VLMs for Transfer
source_url: https://arxiv.org/abs/2412.03555
source_sha256: 4edfa3741ad3f6be5bfec1c495dfdc82efc362809384697ebd7c6a20bcbde6b4
ocr_sha256: 41de6448ff6b2c421659f2ebff29ac7db231a857ee83f97a260f6e34a0d3fc08
---

# PaliGemma 2: A Family of Versatile VLMs for Transfer

Andreas Steiner $^{*}$, $\dagger$, André Susano Pinto $^{*}$, Michael Tschannen $^{*}$, Daniel Keysers, Xiao Wang, Yonatan Bitton, Alexey Gritsenko, Matthias Minderer, Anthony Sherbondy, Shangbang Long, Siyang Qin, Reeve Ingle, Emanuele Bugliarello, Sahar Kazemzadeh, Thomas Mesnard, Ibrahim Alabdulmohsin, Lucas Beyer and Xiaohua Zhai

Google DeepMind, $^{*}$ Core team, $^{\dagger}$ Project lead

Corresponding author(s): andstein,andresp,tschannen@google.com

© 2024 Google DeepMind. All rights reserved

PaliGemma 2 is an upgrade of the PaliGemma open Vision-Language Model (VLM) based on the Gemma 2 family of language models. We combine the SigLIP-So400m vision encoder that was also used by PaliGemma with the whole range of Gemma 2 models, from the 2B one all the way up to the 27B model. We train these models at three resolutions ( $224px^{2}$, $448px^{2}$ and $896px^{2}$ ) in multiple stages to equip them with broad knowledge for transfer via fine-tuning. The resulting family of base models covering different model sizes and resolutions allows us to investigate factors impacting transfer performance (such as learning rate) and to analyze the interplay between the type of task, model size, and resolution. We further increase the number and breadth of transfer tasks beyond the scope of PaliGemma including different OCR-related tasks such as table structure recognition, molecular structure recognition, music score recognition, as well as long fine-grained captioning and radiography report generation, on which PaliGemma 2 obtains state-of-the-art results.

## 1 Introduction

PaliGemma [9] is a 3B vision-language model (VLM) for transfer combining the SigLIP [108] vision encoder and the 2B Gemma language model [21]. It matches the performance of much larger prior VLMs consisting of a range of different vision encoders and language models. We now upgrade PaliGemma by replacing its language model component with the more recent and more capable language models from the Gemma 2 family [22], producing new PaliGemma 2 base VLMs at 3 different sizes (3B, 10B, 28B) and 3 different resolutions (224px $^{2}$, 448px $^{2}$, 896px $^{2}$ ). To equip these VLMs with broad capabilities we use the same 3-stage training recipe as PaliGemma. The resulting models are designed to be fine-tuned, and when evaluated on the 30+ transfer tasks considered in [9] (which include common captioning and VQA tasks, and some video and referring expression tasks), PaliGemma 2 slightly outperforms PaliGemma at the same resolution and model size, and obtains substantial improvements at larger model sizes. We release the PaliGemma 2 VLMs as open-weight models which can serve as drop-in replacement for PaliGemma.

Having a family of models at hand that are all derived from comparable building blocks and are trained according to the same recipe allows us to analyze the effect of model size and resolution on the downstream performance in a controlled setting (see Sec. 4.1). For example, while almost every task benefits from added compute, we identify which transfer tasks benefit more from compute due to increased resolutions, and which from compute due to a larger, more capable language model. We also show that larger models tend to have a lower optimal transfer learning rate.

We also explore new tasks which were not explored in depth in $[9]$, including text detection and recognition (Sec. 4.2), table structure recognition (Sec. 4.3), molecular structure recognition (Sec. 4.4), optical music score recognition (Sec. 4.5), long caption generation (Sec. 4.6), spatial reasoning (Sec. 4.7), and radiography report generation (Sec. 4.8). PaliGemma 2 obtains state-of-the-art results on many of those tasks. Finally, we benchmark and analyze low-precision variants of PaliGemma 2 for on-device deployment on CPU (Sec. 4.9).

![](images/83373b2ae82c1d207eb3d78038c095a15b7c0d726fc37e9731db739190bfa091.webp)  
Figure 1 | PaliGemma 2 processes a $224px^{2}/448px^{2}/896px^{2}$ image with a SigLIP-400m encoder with patch size $14px^{2}$, yielding 256/1024/4096 tokens. After a linear projection, the image tokens are concatenated with the input text tokens and Gemma 2 autoregressively completes this prefix with an answer.

## 2 Related work

Over the last few years, VLMs evolved rapidly from simple dual-encoder (contrastive) $[31, 77, 108]$ or encoder-decoder (captioning) $[20, 93, 94, 98]$ designs trained from scratch, to more capable designs combining a pretrained vision encoder with a pretrained language model $[4, 5, 14, 16, 48, 72, 96, 103]$. Broadly, three paradigms are used to transfer these models: zero-shot, few-shot, and fine-tuning. Another recent trend is “instruction tuning” which aims to make the models more user friendly $[18, 54]$.

Several previous works $[9, 19, 34, 35, 45, 66, 92, 109]$ have investigated the effect of scaling VLMs along different axes such as training data and compute, resolution, model size, and quality of components, in particular the vision encoder. However, we are not aware of prior work which jointly studies the effect of the image resolution and the size of the language models on transfer via fine-tuning. In particular, prior works relying on different language model sizes often use models with different architecture and training recipes from different labs, e.g. $[35, 92]$ (with the notable exception of $[47]$ ).

## 3 Model

We follow exactly the same modeling, training, and data setup as PaliGemma [9] and briefly summarize the most important aspects here. We use the same pretrained SigLIP-So400m vision encoder $[3, 108]$ and map its (sequence of) embeddings to the Gemma 2 input space with a linear projection. The visual embeddings are combined with a text prompt and fed to the Gemma 2 language model (prefill). Predictions are then obtained by autoregressively sampling from the language model (see Fig. 1).

![](images/f84e851dbf9f6f51606993884ace97e22f3d36d6a6241df631273840d9d41a58.webp)  
Figure 2 | Referring segmentation example from our PaliGemma demo $^{a}$. The model is pretrained with a vocabulary that includes localization tokens (for detection) and segmentation tokens (to define a binary mask inside a bounding box).  
a https://huggingface.co/spaces/big-vision/paligemma

We pretrain PaliGemma 2 in three stages (with stage 0 corresponding to unimodal pretraining of the components, see [108] and [21]).

\- Stage 1 combines the pretrained SigLIP-So400m and Gemma 2 checkpoints (raw checkpoints, without post-training steps) and trains them jointly on a multimodal task mixture of 1 billion examples designed to enable transferability to a wide range of tasks via fine-tuning. The image resolution is $224px^{2}$; no parameters are frozen during this stage.

\- Stage 2 first trains for 50 million examples at resolution $448\mathrm{px}^2$ and then for 10 million examples at resolution $896\mathrm{px}^2$. The task mixture has the same components but tasks benefiting from high resolution are upweighted, and the output sequence length is increased (to promote e.g. learning of OCR for long sequences of visual text).

<table><tr><td rowspan="2" colspan="2"></td><td rowspan="2">Vision Encoder</td><td rowspan="2">LLM</td><td rowspan="2">Params.</td><td colspan="3">Training cost / example</td></tr><tr><td> $224px^2$ </td><td> $448px^2$ </td><td> $896px^2$ </td></tr><tr><td>PaliGemma 2</td><td>3B</td><td rowspan="3">SigLIP-So400m</td><td>Gemma 2 2B</td><td>3.0B</td><td>1.0</td><td>4.6</td><td>23.5</td></tr><tr><td>PaliGemma 2</td><td>10B</td><td>Gemma 2 9B</td><td>9.7B</td><td>3.7</td><td>18.3</td><td>67.7</td></tr><tr><td>PaliGemma 2</td><td>28B</td><td>Gemma 2 27B</td><td>27.7B</td><td>18.9</td><td>63.5</td><td>~155.6</td></tr></table>

Table 1 | The vision encoder parameter count is small compared to the LLM, but the compute is dominated by the vision tokens in the LLM. The last three columns show the relative training cost per example (as measured in our pre-training setup). Models are trained on Cloud TPUv5e [24], except the 28B model at $896\mathrm{px}^2$ is trained on TPUv5p, for which we assume a speed-up of $2.3\times$ per chip.

\- Stage 3 fine-tunes the checkpoints from stage 1 or 2 (depending on the resolution) to the target task. PaliGemma considered a range of academic benchmarks, including some involving multiple images and short videos. We consider the same set of benchmarks here (exploring the same set of hyperparameters from [9, Sec. 3.2.4]). In addition, we also explore new applications involving document-related tasks, long caption generation, and medical image understanding.

Following [22], we apply logits soft-capping [6] to the attention and output logits in the Gemma 2 component with the same parameters as [22] in Stages 1 and 2, but not in Stage 3, as this led to worse results for some transfer tasks. Further, we use the Adam optimizer [42] with default hyperparameters throughout, and adjust the learning rate based on the model size in Stages 1 and 2. Specifically, we multiply the learning rate of $2 \cdot 10^{-5}$ used in Stages 1 and 2 for PaliGemma by 0.5 for PaliGemma 2 3B and by 0.25 for PaliGemma 2 10B and 28B.

For details on the training data mixture we refer to $[9, \text{Sec. 3.2.5}]$ and provide a brief summary here. The mixture involves captioning, grounded captioning (as in $[94]$ ), OCR, different machine generated visual question answering (VQA) tasks $[11, 75]$, detection $[13]$ and instance segmentation $[15]$. Many of the corresponding labels are machine generated, mostly relying on publicly available specialist models (see $[9, \text{Sec. 3.2.5}]$ ), and none uses a large commercial VLM as common among other open VLMs such as LLaVA [54].

Similar to PaliGemma, we train PaliGemma 2 models on Cloud TPUv5e Pod slices [24] (except TPUv5p for the 28B model at $896\mathrm{px}^2$ ) of 256 to 1024 chips and use a fully-sharded data-parallel (FSDP [8, 110]) sharding strategy. PaliGemma 2 3B has roughly the same training cost as PaliGemma (3 days for Stage 1 using 256 chips); the cost for other variants and resolutions can be inferred from Table 1. It is worth noting that increasing resolution incurs a similar additional cost as increasing the language model size.

## 4 Experiments

In addition to the broad range of transfer tasks considered in $[9]$, we also consider new tasks involving text detection and recognition (Sec. 4.2), table structure recognition (Sec. 4.3), molecular structure recognition (Sec. 4.4), optical music score recognition (Sec. 4.5), long caption generation (Sec. 4.6), spatial reasoning (Sec. 4.7), and radiography report generation (Sec. 4.8).

We provide examples for each new task in Appendix A and transfer details in Appendix B.

### 4.1 Investigating model size and resolution

To study the effect of model size and resolution on task performance we finetune the 3 model variants (3B, 10B and 28B) in two resolutions (224px $^{2}$ and 448px $^{2}$ ) on the 30+ academic benchmarks used by [9], covering a broad range of captioning, VQA, and referring segmentation tasks on natural images, documents, infographics, and videos. We reuse the optimal hyperparameters from the earlier PaliGemma work and only sweep the learning rate $\{0.03, 0.06, 0.1, 0.3, 0.6, 1.0, 3.0\} \cdot 10^{-5}$ for every model size. Since for most tasks the earlier work used the same hyperparameters for $224px^{2}$ and $448px^{2}$, we only sweep at $224px^{2}$ resolution and reuse the selection for both resolutions. We select the best learning rate based on the respective validation split for each model size and task, then retrain the models and report the test metrics. Complete results are available in Table 13.

![](images/44057e41c2dfcbd15b8d8039b0f3d3c1146b1cb5309605f42f75b5ce2cb096d7.webp)  
Figure 3 | Relative improvements of metrics after transfer, when choosing a pre-trained checkpoint with a larger LM, or with a higher resolution. The tasks are grouped into tasks sensitive to both model size and resolution (—), sensitive to model size (—), and sensitive to resolution (—). Note that some benchmarks are quite saturated (e.g. ScienceQA's relative improvement of 2.2% corresponds to an error reduction of 53.8% – see Figure 13). Data used to create this plot available in Table 13.

#### 4.1.1 Effect on task performance

Increasing image resolution and increasing LM size both lead to an increase in the FLOPs spent on the prediction (and training, see Table 1) of our PaliGemma 2 models. Thus, we generally expect most tasks to benefit from both these changes. On the other hand, some tasks might benefit from more detail in the input (higher resolution) or better language understanding and increased world knowledge provided by a larger LM. To get a more fine-grained understanding of these aspects we visualize in Fig. 3 the relative improvement in transfer metrics when equipping PaliGemma 2

3B (224px $^{2}$ ) with either the bigger 9B LM while keeping the resolution (3.7× more FLOPs), or keeping the model size but increasing the resolution to 448px $^{2}$ (4.6× more FLOPs).

As expected, most tasks similarly benefit from a resolution and model increase (green markers). There is a group of tasks (yellow markers) focused on text, document, screen and chart understanding which mainly benefit from a resolution increase. The images in the corresponding benchmarks often have a native resolution significantly larger than $224px^{2}$, which is aligned with this observation. Another group of tasks (blue markers) mostly benefits from LM size increase. Some of these tasks involve multilingual data (XM3600 (avg35)), or require advanced visual reasoning (AI2D, CountBenchQA, NLVR2).

Fig. 4 provides additional detail on the scaling behavior as a function of resolution and model size. Compared to increasing model size from 3B to 10B, increasing it further to 28B often only leads to moderate improvements, or no improvements at all. Using the largest PaliGemma 2 can thus be useful if one wants to get the best possible performance and has no compute or latency constraints. A possible factor related to the relatively worse transferability of PaliGemma 2 28B is that the underlying Gemma 2 27B model is trained from scratch, as opposed to the 2B and 9B models, which are distilled [22, Sec. 6.1].

![](images/5712e074565afaf865e43f4cebefd4e77675eec1a19da9f3b5a65f8d218aeb8b.webp)  
Figure 4 | Transfer performance as a function of model size and resolution (median over 5 transfer runs). The shaded area marks standard deviation to reported value. Lighter lines correspond to higher resolution ( $448px^{2}$ ). The tasks are grouped into tasks sensitive to both model size and resolution (—), sensitive to model size (—), and sensitive to resolution (—). Data for this plot is available in Table 13.

#### 4.1.2 Model size and transfer learning rate

Figure 5 visualizes the (normalized) task performance as a function of the transfer learning rate. As a general trend we observe that the optimal learning rate for larger models tends to be lower than for smaller models (diagonal patterns in the heat map). We thus recommend to sweep smaller learning rates when increasing model size. Additionally, we found that the new PaliGemma 2 3B generally has a smaller optimal transfer learning rate when compared to PaliGemma.

#### 4.1.3 Using Gemma 2 instead of Gemma 1

We also compare with PaliGemma in Table 15. It can be seen that for the same resolution and model size (i.e. 3B) PaliGemma 2 models perform slightly better than the corresponding PaliGemma models. On average over the 30+ academic benchmarks the scores were 0.65 better for $224px^{2}$ and 0.85 for $448px^{2}$.

### 4.2 Text detection and recognition

We apply PaliGemma 2 to advanced OCR involving localization and recognition of individual words from images. Specifically, the outputs are pairs of {transcription, bounding box}. Following the HierText competition [57], we use word level precision, recall, and F1 as the metrics. A word result is considered true positive if the IoU with the ground-truth bounding box is greater than or equal to 0.5 and the transcription matches the ground-truth. Note that the HierText protocol does not normalize letter cases, punctuation symbols, or filter based on text lengths but directly compares predictions against ground-truth.

![](images/44766692c22611ce187182a4d12565d6925bd8828f217953b7f622b6a8f68a25.webp)  
Figure 5 | Per-task performance as a function of model size and learning rate for several of the downstream tasks. Values are normalized for each task and model size, with darker color indicating better task performance. Larger models tend to have a lower optimal transfer learning rate. Zero-shot tasks not shown as their values were not used to select learning rates. The data used for this plot is provided in Table 14.

We fine-tune PaliGemma 2 on a mixture of the train splits of ICDAR'15 [36], Total-Text [17], MLT17 and MLT19 [68], HierText [56], TextOCR [84], IntelOCR [44] and evaluate on the ICDAR'15 and Total-Text test sets, which are the most commonly used OCR benchmarks. Table 2 shows the results: PaliGemma 2 3B at $896\mathrm{px}^2$ outperforms the state of the art HTS [58]. We emphasize that this result is obtained simply by fine-tuning a general-purpose VLM which does not rely on task-specific architecture components as common in the OCR literature. This highlights PaliGemma 2's versatile interface, and shows the benefits of OCR-related pretraining in Stages 2 and 3. We further tried reducing the resolution which led to substantially lower prediction quality, while increasing the model size did not lead to improvements.

### 4.3 Table structure recognition

The goal of table structure recognition is to extract table text content, corresponding bounding box coordinates, and the table structure in HTML format from document images. To transfer PaliGemma 2 to this task we finetune on (the train splits of) two popular data sets, PubTabNet [112] containing 516k images of tabular data from the PubMed Central Open Access Subset (commercial use collection) and FinTabNet [111], consisting of 113k financial report tables from annual reports of S&P 500 companies. We remove examples with obviously corrupted ground truth (e.g. a bounding box extending outside the image frame) from the training data and further apply the refinements from [86] to FinTabNet. Images are resized to the target resolution while preserving the aspect ratio, and padded to square size to match the target input resolution.

We assess model quality with the Tree Edit Distance Similarity (TEDS) [112] and the Grid Table Similarity (GriTS) [85], two families of metrics which measure cell text content, cell topology/structure, and bounding box quality. PaliGemma 2 sets a new state of the art for most of these metrics (Table 3). We further tried increasing the model size which did not lead to additional benefits, and using a lower image resolution led to a small regression in quality.

<table><tr><td rowspan="2"></td><td colspan="3">ICDAR&#x27;15 Incidental</td><td colspan="3">Total-Text</td></tr><tr><td>P</td><td>R</td><td>F1</td><td>P</td><td>R</td><td>F1</td></tr><tr><td>HTS</td><td>81.9</td><td>68.4</td><td>74.5</td><td>75.7</td><td>69.4</td><td>72.4</td></tr><tr><td>PaliGemma 2 3B  $896px^2$ </td><td>81.9</td><td>70.7</td><td>75.9</td><td>73.8</td><td>74.5</td><td>74.2</td></tr></table>

Table 2 | Text detection and recognition performance: The 896px $^{2}$ PaliGemma 2 model outperforms the state-of-the-art model HTS [58] on ICDAR'15 Incidental and Total-Text, under the evaluation protocol of HierText [57].

<table><tr><td rowspan="2"></td><td colspan="4">FinTabNet</td><td colspan="4">PubTabNet</td></tr><tr><td>S-TEDS</td><td>TEDS</td><td>GriTS-Top</td><td>GriTS-Con</td><td>S-TEDS</td><td>TEDS</td><td>GriTS-Top</td><td>GriTS-Con</td></tr><tr><td>SOTA</td><td>98.9</td><td>98.2</td><td>99.0</td><td>98.6</td><td>97.9</td><td>96.9</td><td>-</td><td>-</td></tr><tr><td>PaliGemma 2 3B  $896px^2$ </td><td>99.2</td><td>98.9</td><td>99.4</td><td>99.2</td><td>97.6</td><td>97.3</td><td>98.0</td><td>97.8</td></tr></table>

Table 3 | PaliGemma 2 results for table structure recognition on FinTabNet [111] and PubTabNet [112], compared to the state of the art. The reference metrics are from [28, 38, 60, 86].

### 4.4 Molecular structure recognition

We explore PaliGemma 2 for molecular structure recognition, the task of inferring the molecule graph structure (represented as a SMILES string [99]) from molecular drawings. As training data we use 1 million molecules from the PubChem dataset [41], rendered using the Indigo toolkit [71], and augmented with a variety of drawing styles and random perturbations, following MolScribe [76]. We then evaluate on the same eval set as [76] consisting of 5.7k synthetic molecule images rendered with the ChemDraw library. We use exact match percentage as a metric, shown in Table 4. PaliGemma 2 outperforms the state of the art MolScribe when using $448\mathrm{px}^2$ resolution; further increasing the resolution did not lead to a higher exact match percentage.

### 4.5 Optical music score recognition

We apply PaliGemma 2 to optical music score recognition: translating images of single-line pianoform scores into their digital score representation in the \*\*kern format $^{1}$. The \*\*kern representation encodes pitch and duration along with other common score-related information such as articulation and barlines.

$^{1}$ https://www.humdrum.org/rep/kern/

We use the GrandStaff dataset $[79]$ containing 53.7k images and employ the official train, validation and test splits. During training we use both the original images and synthetically augmented versions. Evaluation is done on the original images without distortion. The metrics are the same as in $[80]$ and are based on the normalized mean edit distance. More specifically, the Character Error Rate (CER) counts errors at the character level, the Symbol Error Rate (SER) measures errors at the symbol level (combining multiple characters), and the Line Error Rate (LER) is based on full lines in the \*\*kern encoding.

The results are shown in Table 5 along with those of the current state of the art method [80]. The error rates decrease with increasing resolution, with the best error rates obtained at $896\mathrm{px}^2$ resolution. Increasing the model size from 3B to 10B did not lead to further error reduction.

### 4.6 Generating long, fine-grained captions

Generating long image captions with fine-grained detail has many use cases in multimodal learning, for example to train text-to-image generation models with good controllability $[7, 105]$. To adapt PaliGemma 2 for this task we fine-tune on the DOCCI (Descriptions of Connected and Contrasting Images) [69] data set which contains 15k images with detailed human-annotated English descriptions with an average length of 7.1 sentences (639 characters, 136 words). The descriptions provide object spatial relations, object counting, text rendering, world knowledge, etc.

<table><tr><td></td><td>Full Match↑</td></tr><tr><td>MolScribe [76]</td><td>93.8</td></tr><tr><td>PaliGemma 2 10B  $448px^{2}$ </td><td>94.8</td></tr></table>

Table 4 | PaliGemma 2 performance for molecule structure recognition on ChemDraw data [76].

<table><tr><td></td><td>CER↓</td><td>SER↓</td><td>LER↓</td></tr><tr><td>Sheet Music Tr. [80]</td><td>3.9</td><td>5.1</td><td>13.1</td></tr><tr><td>PaliGemma 2 3B  $896px^2$ </td><td>1.6</td><td>2.3</td><td>6.7</td></tr></table>

Table 5 | PaliGemma 2 performance for music score recognition on the GrandStaff data set [80]. Character Error Rate (CER), Symbol Error Rate (SER), and Line Error Rate (LER) in [%].

We first fine-tune PaliGemma 2 on DOCCI's train split, exploring the hyperparameter range suggested in [9, Sec. 3.2.4]. We select the most performant models by perplexity scores based on the test split, and generate image captions on the 100-image qual\_dev split, with a maximum decoding length of 192. We then conduct human evaluations assessing whether each generated sentence is factually aligned with (entailed by) the image content (see Appendix B.5 for details on the evaluation protocol). Based on these evaluations we select the most factually aligned models and retrain them on the union of train and test splits, followed by another round of human evaluation (on the qual\_dev split). The results, shown in Table 6 indicate that the fine-tuned PaliGemma 2 model produces more factually aligned sentences than many popular VLMs, which are often instruction-tuned on $10 - 100\times$ larger high-quality captioning sets than PaliGemma 2. Unsurprisingly, we observe that increasing model size and resolution both improve factual alignment.

<table><tr><td></td><td>#par.</td><td>#char.</td><td>#sent.</td><td>NES↓</td></tr><tr><td>MiniGPT-4</td><td>7B</td><td>484</td><td>5.6</td><td>52.3</td></tr><tr><td>mPLUG-Owl2</td><td>8B</td><td>459</td><td>4.4</td><td>48.4</td></tr><tr><td>InstructBLIP</td><td>7B</td><td>510</td><td>4.0</td><td>42.6</td></tr><tr><td>LLaVA-1.5</td><td>7B</td><td>395</td><td>4.2</td><td>40.6</td></tr><tr><td>VILA</td><td>7B</td><td>871</td><td>8.6</td><td>28.6</td></tr><tr><td>PaliGemma</td><td>3B</td><td>535</td><td>8.9</td><td>34.3</td></tr><tr><td>PaLI-5B</td><td>5B</td><td>1065</td><td>11.3</td><td>32.9</td></tr><tr><td>PaliGemma 2  $448px^{2}$ </td><td>3B</td><td>529</td><td>7.7</td><td>28.4</td></tr><tr><td>PaliGemma 2  $448px^{2}$ </td><td>10B</td><td>521</td><td>7.5</td><td>20.3</td></tr></table>

Table 6 | PaliGemma 2 results for long captioning on the DOCCI data [69]. Pali\* models are models fine-tuned on DOCCI at $448\mathrm{px}^2$; the other baselines are instruction-tuned on a broad range of tasks. Average prediction length in characters and sentences, and percentage of Non-Entailment Sentences (NES), measuring factual inaccuracies.

### 4.7 Spatial reasoning

VLMs like PaliGemma 2 obtain strong performance in vision-language tasks which involve object localization, such as referring expression comprehension and segmentation [9, 15, 94, 104]. These tasks and the associated benchmarks often rely on machine-generated annotations and are blind to complex failure modes, e.g. those involving negations.

The Visual Spatial Reasoning (VSR) benchmark $[53]$ is designed to overcome these issues and we use it here to assess the spatial reasoning capabilities of PaliGemma 2. It is formulated as a classification task, where a model needs to determine whether a statement about the spatial relationship of objects in the image is correct or not. To use PaliGemma 2's flexible text interface we frame this benchmark as a QA task with True / False answers. The results in Table 7 show that PaliGemma 2 outperforms prior fine-tuned models, and fine-tuning also provides a significant improvement over InstructBlip $[18]$, a strong zero-shot model form the literature. We observe significant benefits from larger model size, indicating benefits from improved language understanding, whereas going beyond resolution 224 did not lead to improvements.

<table><tr><td></td><td>zs. split</td><td>rand. split</td></tr><tr><td>Human [53]</td><td colspan="2">95.4</td></tr><tr><td>InstructBLIP (zs.) [18]</td><td>65.6</td><td>-</td></tr><tr><td>LXMERT [89]</td><td>70.1</td><td>61.2</td></tr><tr><td>PaliGemma 2 3B  $_{224px^2}$ </td><td>74.8</td><td>81.6</td></tr><tr><td>PaliGemma 2 10B  $_{224px^2}$ </td><td>79.8</td><td>86.8</td></tr></table>

Table 7 | PaliGemma 2 accuracy on VSR [53] on the zeroshot and random test splits. We show a fine-tuned (LXMERT) and zero-shot (Instruct-BLIP) baseline from the literature.

### 4.8 Radiography report generation

To explore the capabilities of PaliGemma 2 models in the medical domain, we apply it to automatic chest X-ray report generation, which can be cast as a (long) captioning task on X-ray images. We fine-tune PaliGemma 2 on the MIMIC-CXR dataset [23, 33] which contains 377k images (originating from 228k radiographic studies at the Beth Israel Deaconess Medical Center in Boston, MA) with free-text radiology reports. We use the same train, validation, and test splits as [90]. To improve quality, we use an LLM (Gemini 1.5 pro) to remove mentions of prior X-rays as the model does not have access to those.

We measure the RadGraph F1-score $[30]$, which is the F1 score between the entities extracted from the reference report and the generated one using RadGraph. RadGraph takes into account the absence or presence of findings in the report, as well as their relationships to image features. Results are reported on test data held out during training and tuning.

Table 8 shows the performance of PaliGemma 2 models along with baselines from the literature. PaliGemma 2 obtains a state-of-the-art RadGraph score. Increasing resolution and model size both lead to modest improvements.

### 4.9 CPU inference and quantization

In some cases we may want to run inference of PaliGemma 2 on devices without accelerators. We are interested in the resulting run-times and quality when running inference on

<table><tr><td></td><td>C↑</td><td>B↑</td><td>R↑</td><td>F1↑</td></tr><tr><td>Flamingo-CXR [90]</td><td>13.8</td><td>10.1</td><td>29.7</td><td>20.5</td></tr><tr><td>Med-Gemini-2D [102]</td><td>17.5</td><td>20.5</td><td>28.3</td><td>24.4</td></tr><tr><td>PaliGemma 2 3B  $896px^{2}$ </td><td>19.9</td><td>14.6</td><td>31.9</td><td>28.8</td></tr><tr><td>PaliGemma 2 10B  $896px^{2}$ </td><td>17.4</td><td>15.0</td><td>32.4</td><td>29.5</td></tr></table>

Table 8 | PaliGemma 2 performance for radiography report generation on the on the MIMIC-CXR data [23, 33]. We report CIDEr (C), BIEU4 (B), Rouge-L (R), and RadGraph F1-scores [%] [30] (a clinical metric).

CPUs, and briefly present experiments using the gemma.cpp $^{2}$ framework here. gemma.cpp is a lightweight, portable C++ inference engine that supports 8-bit switched-floating-point quantization (alternative options for CPU inference include llama.cpp $^{3}$, XNNPack $^{4}$, and others).

$^{2}$ https://github.com/google/gemma.cpp

$^{3}$ https://github.com/ggerganov/llama.cpp

$^{4}$ https://github.com/google/XNNPACK

To assess the inference speed for CPU-only inference, we run PaliGemma 2 inference on four different architectures with gemma.cpp. We use a checkpoint of PaliGemma 2 3B (224px $^{2}$ ) fine-tuned on COCOcap and the example image for PaliGemma in gemma.cpp. The prompt “describe this image” results in a prefill length of 256+4=260 tokens (for image + text). The output response “A large building with two towers on the water” consists of 11 tokens. All runs used batch size 1. The results are presented in Table 9 and give an overview of what can be expected on different processors (for this particular setting).

From evaluations on PaliGemma [9] we already know that going from 32-bit floating point (f32) to 16-bit (bf16) weights is possible without a loss of quality. Here we compare to the gemma.cpp mixed quantization. Table 10 shows a quality comparison for five of the fine-tuning datasets (chosen for coverage of various tasks). We fine-tuned PaliGemma 2 3B $(224\mathrm{px}^2)$ once for each of these five datasets. (Noticeable differences to Table 13 for the Jax version are the result of using greedy decoding for COCOcap and TextCaps.) We then evaluated the resulting checkpoints both in Jax and in gemma.cpp after quantization. The relative quality after quantization shows no practical quality difference.

<table><tr><td rowspan="2">Processor</td><td rowspan="2">Threads</td><td colspan="3">Walltime [s]</td><td colspan="2">Tokens/sec</td></tr><tr><td>ViT</td><td>Prefill</td><td>Extend</td><td>Prefill</td><td>Extend</td></tr><tr><td>Apple M1 Max</td><td>4+1</td><td>1.6</td><td>8.2</td><td>0.9</td><td>32</td><td>12</td></tr><tr><td>Apple M3 Pro</td><td>7+1</td><td>0.8</td><td>4.4</td><td>0.5</td><td>59</td><td>22</td></tr><tr><td>AMD Milan</td><td>8+1</td><td>0.82</td><td>4.9</td><td>0.64</td><td>53</td><td>17</td></tr><tr><td>AMD Milan</td><td>32+1</td><td>0.39</td><td>1.8</td><td>0.34</td><td>144</td><td>32</td></tr><tr><td>AMD Genoa</td><td>8+1</td><td>0.36</td><td>1.8</td><td>0.29</td><td>147</td><td>37</td></tr><tr><td>AMD Genoa</td><td>32+1</td><td>0.17</td><td>0.8</td><td>0.27</td><td>323</td><td>41</td></tr></table>

Table 9 | CPU-only inference speed measurements with gemma . cpp-based implementation on different architectures. Inference of finetuned PaliGemma 2 3B (224px $^{2}$ ) with greedy decoding. Prefill is done with 260 tokens and followed by 11 calls to extend during decoding.

<table><tr><td></td><td>COCOcap</td><td>TextCaps</td><td>AI2D</td><td>OKVQA</td><td>DocVQA(val)</td></tr><tr><td>Jax, F32, 12.1GB</td><td>140.0</td><td>126.3</td><td>75.4</td><td>64.0</td><td>39.8</td></tr><tr><td>gemma . cpp, quantized, 4.0GB</td><td>139.8</td><td>126.6</td><td>75.6</td><td>64.1</td><td>39.8</td></tr><tr><td>relative metric values [%]</td><td>99.9</td><td>100.2</td><td>100.1</td><td>100.1</td><td>99.9</td></tr></table>

Table 10 | Quality comparison between Jax/f32 inference on TPU and quantized gemma.cpp-based inference on CPU. Inference of one fine-tuned PaliGemma 2 3B (224px $^{2}$ ) run. Noticeable differences to Table 13 for the Jax version are the result of using greedy decoding for COCOcap and TextCaps. Relative numbers based on metric values before rounding to one decimal.

## 5 Conclusion

With PaliGemma 2 we present a new family of open-weight models spanning a broad range of model sizes an input resolutions. PaliGemma 2 obtains strong transfer performance across a broad range of captioning, VQA, and video tasks. In particular, the newly added larger variants lead to significant improvements compared to PaliGemma for users with a larger compute budget. Furthermore, we show that PaliGemma 2 excels in applications beyond what was considered in PaliGemma, including domains like music, molecules, and medical imaging.

## References

[1] M. Acharya, K. Kafle, and C. Kanan. TallyQA: Answering complex counting questions. In AAAI, 2019.

[2] H. Agrawal, K. Desai, Y. Wang, X. Chen, R. Jain, M. Johnson, D. Batra, D. Parikh, S. Lee, and P. Anderson. No Caps: Novel object captioning at scale. In ICCV, 2019.

[3] I. Alabdulmohsin, X. Zhai, A. Kolesnikov, and L. Beyer. Getting vit in shape: Scaling laws for compute-optimal model design. In NeurIPS, 2023.

[4] J.-B. Alayrac, J. Donahue, P. Luc, A. Miech, I. Barr, Y. Hasson, K. Lenc, A. Mensch, K. Millican, M. Reynolds, R. Ring, E. Rutherford, S. Cabi, T. Han, Z. Gong, S. Samangooei, M. Monteiro, J. Menick, S. Borgeaud, A. Brock, A. Nematzadeh, S. Sharifzadeh, M. Binkowski, R. Barreira, O. Vinyals, A. Zisserman, and K. Simonyan. Flamingo: a visual language model for few-shot learning. In NeurIPS, 2022.

[5] J. Bai, S. Bai, S. Yang, S. Wang, S. Tan, P. Wang, J. Lin, C. Zhou, and J. Zhou. Qwen-VL: A versatile vision-language model for understanding, lo-

calization, text reading, and beyond.
arXiv:2308.12966, 2023.

[6] I. Bello, H. Pham, Q. V. Le, M. Norouzi, and S. Bengio. Neural combinatorial optimization with reinforcement learning. arXiv:1611.09940, 2016.

[7] J. Betker, G. Goh, L. Jing, T. Brooks, J. Wang, L. Li, L. Ouyang, J. Zhuang, J. Lee, Y. Guo, et al. Improving image generation with better captions. Technical Report, 2023.

[8] L. Beyer, X. Zhai, and A. Kolesnikov. Big vision. https://github.com/google-research/big\_vision, 2022.

[9] L. Beyer, A. Steiner, A. S. Pinto, A. Kolesnikov, X. Wang, D. Salz, M. Neumann, I. Alabdulmohsin, M. Tschannen, E. Bugliarello, T. Unterthiner, D. Keysers, S. Koppula, F. Liu, A. Grycner, A. Gritsenko, N. Houlsby, M. Kumar, K. Rong, J. Eisenschlos, R. Kabra, M. Bauer, M. Bošnjak, X. Chen, M. Minderer, P. Voigtlaender, I. Bica, I. Balazevic, J. Puigcerver, P. Papalampidi, O. Henaff, X. Xiong, R. Soricut, J. Harmsen, and X. Zhai. PaliGemma: A versatile 3B VLM for transfer. arXiv:2407.07726, 2024.

[10] A. F. Biten, R. Tito, A. Mafla, L. Gomez, M. Rusinol, C. Jawahar, E. Valveny, and D. Karatzas. Scene text visual question answering. In ICCV, Oct. 2019.

[11] S. Changpinyo, D. Kukliansy, I. Szpektor, X. Chen, N. Ding, and R. Soricut. All you may need for VQA are image captions. In NAACL, 2022.

[12] D. L. Chen and W. B. Dolan. Collecting highly parallel data for paraphrase evaluation. In ACL, 2011.

[13] T. Chen, S. Saxena, L. Li, D. J. Fleet, and G. E. Hinton. Pix2seq: A language modeling framework for object detection. In ICLR, 2022.

[14] X. Chen, X. Wang, S. Changpinyo, A. J. Piergiovanni, P. Padlewski, D. Salz, S. Goodman, A. Grycner, B. Mustafa, L. Beyer, A. Kolesnikov, J. Puigcerver, N. Ding, K. Rong, H. Akbari, G. Mishra, L. Xue, A. Thapliyal, J. Bradbury, W. Kuo, M. Seyedhosseini, C. Jia, B. K. Ayan, C. Riquelme, A. Steiner, A. Angelova, X. Zhai, N. Houlsby, and R. Soricut. PaLI: A jointly-scaled multilingual language-image model. arXiv:2209.06794, 2022.

[15] X. Chen, X. Wang, L. Beyer, A. Kolesnikov, J. Wu, P. Voigtlaender, B. Mustafa, S. Goodman, I. Alabdulmohsin, P. Padlewski, D. Salz, X. Xiong, D. Vlasic, F. Pavetic, K. Rong, T. Yu, D. Keysers, X. Zhai, and R. Soricut. PaLI-3 vision language models: Smaller, faster, stronger. arXiv:2310.09199, 2023.

[16] X. Chen, J. Djolonga, P. Padlewski, B. Mustafa, S. Changpinyo, J. Wu, C. R. Ruiz, S. Goodman, X. Wang, Y. Tay, S. Shakeri, M. Dehghani, D. Salz, M. Lucic, M. Tschannen, A. Nagrani, H. Hu, M. Joshi, B. Pang, C. Montgomery, P. Pietrzyk, M. Ritter, A. J. Piergiovanni, M. Minderer, F. Pavetic, A. Waters, G. Li, I. Alabdulmohsin, L. Beyer, J. Amelot, K. Lee, A. P. Steiner, Y. Li, D. Keysers, A. Arnab, Y. Xu, K. Rong, A. Kolesnikov, M. Seyedhosseini, A. Angelova, X. Zhai, N. Houlsby, and R. Soricut. PaLI-X: On scaling up a multilingual vision and language model. In CVPR, 2024.

[17] C. K. Ch'ng and C. S. Chan. Total-Text: A comprehensive dataset for scene text detection and recognition. In ICDAR, 2017.

[18] W. Dai, J. Li, D. Li, A. M. H. Tiong, J. Zhao, W. Wang, B. Li, P. Fung, and S. Hoi. InstructBLIP: Towards general-purpose vision-language models with instruction tuning. arxiv:2305.06500, 2023.

[19] M. Deitke, C. Clark, S. Lee, R. Tripathi, Y. Yang, J. S. Park, M. Salehi, N. Muennighoff, K. Lo, L. Soldaini, et al. Molmo and PixMo: Open weights and open data

for state-of-the-art multimodal models. arXiv:2409.17146, 2024.

[20] K. Desai and J. Johnson. Virtex: Learning visual representations from textual annotations. In CVPR, 2021.

[21] Gemma Team. Gemma: Open models based on gemini research and technology. arXiv:2403.08295, 2024.

[22] Gemma Team. Gemma 2: Improving open language models at a practical size. arXiv:2408.00118, 2024.

[23] A. L. Goldberger, L. A. Amaral, L. Glass, J. M. Hausdorff, P. C. Ivanov, R. G. Mark, J. E. Mietus, G. B. Moody, C.-K. Peng, and H. E. Stanley. PhysioBank, PhysioToolkit, and PhysioNet: components of a new research resource for complex physiologic signals. Circulation, 101(23), 2000.

[24] Google Cloud. Introduction to Cloud TPU. https://cloud.google.com/tpu/docs/intro-to-tpu, 20xx. Accessed: 2024-07-04.

[25] Y. Goyal, T. Khot, D. Summers-Stay, D. Batra, and D. Parikh. Making the V in VQA matter: Elevating the role of image understanding in Visual Question Answering. In CVPR, 2017.

[26] D. Gurari, Q. Li, A. J. Stangl, A. Guo, C. Lin, K. Grauman, J. Luo, and J. P. Bigham. VizWiz Grand Challenge: Answering visual questions from blind people. In CVPR, 2018.

[27] T.-Y. Hsu, C. L. Giles, and T.-H. Huang. Scicap: Generating captions for scientific figures. arXiv:2110.11624, 2021.

[28] Y. Huang, N. Lu, D. Chen, Y. Li, Z. Xie, S. Zhu, L. Gao, and W. Peng. Improving table structure recognition with visual-alignment sequential coordinate modeling. In CVPR, 2023.

[29] D. Hudson and C. Manning. GQA: A new dataset for real-world visual reasoning and compositional question answering. CVPR, 2019.

[30] S. Jain, A. Agrawal, A. Saporta, S. Truong, T. Bui, P. Chambon, Y. Zhang, M. P. Lungren, A. Y. Ng, C. Langlotz, et al. RadGraph: Extracting clinical entities and relations from radiology reports. In NeurIPS Datasets and Benchmarks Track, 2022.

[31] C. Jia, Y. Yang, Y. Xia, Y. Chen, Z. Parekh, H. Pham, Q. V. Le, Y. Sung, Z. Li, and T. Duerig. Scaling up visual and vision-language representation learning with noisy text supervision. In ICML, 2021.

[32] G. Jocher, J. Qiu, and A. Chaurasia. Ultralytics YOLO, 2023. URL https://github.com/ultralytics/ultralytics.

[33] A. E. Johnson, T. J. Pollard, S. J. Berkowitz, N. R. Greenbaum, M. P. Lungren, C.-Y. Deng, R. G. Mark, and S. Horng. MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. Scientific data, 6(1):317, 2019.

[34] O. F. Kar, A. Tonioni, P. Poklukar, A. Kulshrestha, A. Zamir, and F. Tombari. BRAVE: Broadening the visual encoding of vision-language models. arXiv:2404.07204, 2024.

[35] S. Karamcheti, S. Nair, A. Balakrishna, P. Liang, T. Kollar, and D. Sadigh. Prismatic VLMs: Investigating the design space of visually-conditioned language models. arXiv:2402.07865, 2024.

[36] D. Karatzas, L. Gomez-Bigorda, A. Nicolaou, S. K. Ghosh, A. D. Bagdanov, M. Iwamura, J. Matas, L. Neumann, V. R. Chandrasekhar, S. Lu, F. Shafait, S. Uchida, and E. Valveny. ICDAR 2015 competition on robust reading. In ICDAR, 2015.

[37] K. Karkkainen and J. Joo. Fairface: Face attribute dataset for balanced race, gender, and age for bias measurement and mitigation. In WACV, 2021.

[38] T. Kawakatsu. Multi-cell decoder and mutual learning for table structure and character recognition. In ICDAR, 2024.

[39] S. Kazemzadeh, V. Ordonez, M. Matten, and T. Berg. ReferItGame: Referring to objects in photographs of natural scenes. In EMNLP, Oct. 2014.

[40] A. Kembhavi, M. Salvato, E. Kolve, M. Seo, H. Hajishirzi, and A. Farhadi. A diagram is worth a dozen images. In ECCV, 2016.

[41] S. Kim, P. A. Thiessen, E. E. Bolton, J. Chen, G. Fu, A. Gindulyte, L. Han, J. He, S. He, B. A. Shoemaker, et al. Pubchem substance and compound databases. Nucleic acids research, 44(D1):D1202–D1213, 2016.

[42] D. P. Kingma and J. Ba. Adam: A method for stochastic optimization. arXiv:1412.6980, 2017.

[43] R. Krishna, K. Hata, F. Ren, L. Fei-Fei, and J. Carlos Niebles. Dense-captioning events in videos. In ICCV, 2017.

[44] I. Krylov, S. Nosov, and V. Sovrasov. Open images v5 text annotation and yet another mask text spotter. In ACCV, 2021.

[45] H. Laurençon, L. Tronchon, M. Cord, and V. Sanh. What matters when building vision-language models? arXiv:2405.02246, 2024.

[46] A. Lees, V. Q. Tran, Y. Tay, J. Sorensen, J. Gupta, D. Metzler, and L. Vasserman. A new generation of perspective API: Efficient multilingual character-level transformers. arXiv:2202.11176, 2022.

[47] B. Li, H. Zhang, K. Zhang, D. Guo, Y. Zhang, R. Zhang, F. Li, Z. Liu, and C. Li. LLaVA-NeXT: What else influences visual instruction tuning beyond data?, May 2024. URL https://llava-vl.github.io/blog/2024-05-25-llava-next-ablations/

[48] J. Li, D. Li, S. Savarese, and S. C. H. Hoi. BLIP-2: bootstrapping language-image pre-training with frozen image encoders and large language models. In ICML, 2023.

[49] Y. Li, G. Li, L. He, J. Zheng, H. Li, and Z. Guan. Widget Captioning: Generating natural language description for mobileuser interface elements. In EMNLP, 2020.

[50] Y. Li, H. Mao, R. Girshick, and K. He. Exploring plain vision transformer backbones for object detection. In ECCV, 2022.

[51] T. Lin, M. Maire, S. J. Belongie, L. D. Bourdev, R. B. Girshick, J. Hays, P. Perona, D. Ramanan, P. Doll'a r, and C. L. Zitnick. Microsoft COCO: common objects in context. arXiv:1405.0312, 2014.

[52] F. Liu, E. Bugliarello, E. M. Ponti, S. Reddy, N. Collier, and D. Elliott. Visually grounded reasoning across languages and cultures. In EMNLP, Nov. 2021.

[53] F. Liu, G. E. T. Emerson, and N. Collier. Visual spatial reasoning. TACL, 11:635–651, 2023.

[54] H. Liu, C. Li, Q. Wu, and Y. J. Lee. Visual instruction tuning. In NeurIPS, 2023.

[55] S. Lobry, D. Marcos, J. Murray, and D. Tuia. RSVQA: Visual question answering for remote sensing data. IEEE Trans. on Geoscience and Remote Sensing, 58(12), Dec. 2020.

[56] S. Long, S. Qin, D. Panteleev, A. Bissacco, Y. Fujii, and M. Raptis. Towards end-to-end unified scene text detection and layout analysis. In CVPR, 2022.

[57] S. Long, S. Qin, D. Panteleev, A. Bissacco, Y. Fujii, and M. Raptis. ICDAR 2023 competition on hierarchical text detection and recognition. In ICDAR, 2023.

[58] S. Long, S. Qin, Y. Fujii, A. Bissacco, and M. Raptis. Hierarchical text spotter for joint text spotting and layout analysis. In WACV, 2024.

[59] P. Lu, S. Mishra, T. Xia, L. Qiu, K.-W. Chang, S.-C. Zhu, O. Tafjord, P. Clark, and A. Kalyan. Learn to explain: Multimodal reasoning via thought chains for science question answering. In NeurIPS, 2022.

[60] N. T. Ly and A. Takasu. An end-to-end multi-task learning model for image-based table recognition. arXiv:2303.08648, 2023.

[61] J. Mao, J. Huang, A. Toshev, O. Camburu, A. L. Yuille, and K. Murphy. Generation and comprehension of unambiguous object descriptions. In CVPR, 2016.

[62] K. Marino, M. Rastegari, A. Farhadi, and R. Mottaghi. OK-VQA: A visual question answering benchmark requiring external knowledge. In CVPR, 2019.

[63] A. Masry, X. L. Do, J. Q. Tan, S. Joty, and E. Hoque. ChartQA: A benchmark for question answering about charts with visual and logical reasoning. In ACL, May 2022.

[64] M. Mathew, D. Karatzas, R. Manmatha, and C. V. Jawahar. DocVQA: A dataset for VQA on document images. arXiv:2007.00398, 2020.

[65] M. Mathew, V. Bagal, R. Tito, D. Karatzas, E. Valveny, and C. V. Jawahar. InfographicVQA. In WACV, 2022.

[66] B. McKinzie, Z. Gan, J. Fauconnier, S. Dodge, B. Zhang, P. Dufter, D. Shah, X. Du, F. Peng, F. Weers, A. Belyi, H. Zhang, K. Singh, D. Kang, A. Jain, H. Hè, M. Schwarzer, T. Gunter, X. Kong, A. Zhang, J. Wang, C. Wang, N. Du, T. Lei, S. Wiseman, G. Yin, M. Lee, Z. Wang, R. Pang, P. Grasch, A. Toshev, and Y. Yang. MM1: methods, analysis & insights from multimodal LLM pre-training. arXiv:2403.09611, 2024.

[67] A. Mishra, S. Shekhar, A. K. Singh, and A. Chakraborty. OCR-VQA: Visual question answering by reading text in images. In ICDAR, 2019.

[68] N. Nayef, F. Yin, I. Bizid, H. Choi, Y. Feng, D. Karatzas, Z. Luo, U. Pal, C. Rigaud, J. Chazalon, et al. ICDAR2017 robust reading challenge on multi-lingual scene text detection and script identification - RRC-MLT. In ICDAR, 2017.

[69] Y. Onoe, S. Rane, Z. Berger, Y. Bitton, J. Cho, R. Garg, A. Ku, Z. Parekh, J. Pont-Tuset, G. Tanzer, S. Wang, and J. Baldridge. DOCCI: Descriptions of Connected and Contrasting Images. In ECCV, 2024.

[70] H. Pang. YOLO-DocLayNet, Jan. 2024. URL https://github.com/ppaanngggg/yolo-doclaynet.

[71] D. Pavlov, M. Rybalkin, B. Karulin, M. Kozhevnikov, A. Savelyev, and A. Churinov. Indigo: Universal cheminformatics API. Journal of Cheminformatics, 3(Suppl 1):P4, 2011.

[72] Z. Peng, W. Wang, L. Dong, Y. Hao, S. Huang, S. Ma, and F. Wei. Kosmos-2: Grounding multimodal large language models to the world. arXiv:2306.14824, 2023.

[73] J. Pfeiffer, G. Geigle, A. Kamath, J.-M. Steitz, S. Roth, I. Vulić, and I. Gurevych. xGQA: Cross-lingual visual question answering. In ACL, 2022.

[74] B. Pfitzmann, C. Auer, M. Dolfi, A. S. Nassar, and P. Staar. DocLayNet: A large human-annotated dataset for document-layout segmentation. In SIGKDD, 2022.

[75] A. Piergiovanni, W. Kuo, and A. Angelova. Pre-training image-language transformers for open-vocabulary tasks. arXiv:2209.04372, 2022.

[76] Y. Qian, J. Guo, Z. Tu, Z. Li, C. W. Coley, and R. Barzilay. MolScribe: Robust molecular structure recognition with image-to-graph generation. J. Chem. Inf. Model., 63(7), 2023.

[77] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, and I. Sutskever. Learning transferable visual models from natural language supervision. In ICML, 2021.

[78] H. Rashkin, V. Nikolaev, M. Lamm, L. Aroyo, M. Collins, D. Das, S. Petrov, G. S. Tomar, I. Turc, and D. Reitter. Measuring

attribution in natural language generation models. Computational Linguistics, 49(4):777–840, 2023.

[79] A. Ríos-Vila, D. Rizo, J. M. Iñesta, and J. Calvo-Zaragoza. End-to-end optical music recognition for pianoform sheet music. IJDAR, 26(3):347–362, 2023.

[80] A. Ríos-Vila, J. Calvo-Zaragoza, and T. Paquet. Sheet Music Transformer: End-to-end optical music recognition beyond monophonic transcription. In ICDAR, 2024.

[81] D. Schwenk, A. Khandelwal, C. Clark, K. Marino, and R. Mottaghi. A-OKVQA: A benchmark for visual question answering using world knowledge. arXiv:2206.01718, 2022.

[82] O. Sidorov, R. Hu, M. Rohrbach, and A. Singh. TextCaps: A dataset for image captioning with reading comprehension. In ECCV, 2020.

[83] A. Singh, V. Natarjan, M. Shah, Y. Jiang, X. Chen, D. Parikh, and M. Rohrbach. Towards VQA models that can read. In CVPR, 2019.

[84] A. Singh, G. Pang, M. Toh, J. Huang, W. Galuba, and T. Hassner. TextOCR: Towards large-scale end-to-end reasoning for arbitrary-shaped scene text. In CVPR, 2021.

[85] B. Smock, R. Pesala, and R. Abraham. GriTS: Grid table similarity metric for table structure recognition. arXiv:2203.12555, 2022.

[86] B. Smock, R. Pesala, and R. Abraham. Aligning benchmark datasets for table structure recognition. In ICDAR, 2023.

[87] A. Suhr, S. Zhou, A. Zhang, I. Zhang, H. Bai, and Y. Artzi. A corpus for reasoning about natural language grounded in photographs. In ACL, 2019.

[88] A. Susano Pinto, A. Kolesnikov, Y. Shi, L. Beyer, and X. Zhai. Tuning computer

vision models with task rewards. In ICML, 2023.

[89] H. Tan and M. Bansal. LXMERT: Learning cross-modality encoder representations from transformers. In EMNLP-IJCNLP, 2019.

[90] R. Tanno, D. Barrett, A. Sellergren, S. Ghaisas, S. Dathathri, A. See, J. Welbl, K. Singhal, S. Azizi, T. Tu, M. Schaekermann, R. May, R. Lee, S. Man, Z. Ahmed, S. Mahdavi, Y. Matias, J. Barral, A. Eslami, D. Belgrave, V. Natarajan, S. Shetty, P. Kohli, P.-S. Huang, A. Karthikesalingam, and I. Ktena. Collaboration between clinicians and vision-language models in radiology report generation. Nature Medicine, 2024.

[91] A. V. Thapliyal, J. Pont Tuset, X. Chen, and R. Soricut. Crossmodal-3600: A massively multilingual multimodal evaluation dataset. In EMNLP, 2022.

[92] S. Tong, E. Brown, P. Wu, S. Woo, M. Middepogu, S. C. Akula, J. Yang, S. Yang, A. Iyer, X. Pan, A. Wang, R. Fergus, Y. LeCun, and S. Xie. Cambrian-1: A Fully Open, Vision-Centric Exploration of Multimodal LLMs. arXiv:2406.16860, 2024.

[93] M. Tschannen, M. Kumar, A. Steiner, X. Zhai, N. Houlsby, and L. Beyer. Image captioners are scalable vision learners too. In NeurIPS, 2023.

[94] B. Wan, M. Tschannen, Y. Xian, F. Pavetic, I. Alabdulmohsin, X. Wang, A. S. Pinto, A. Steiner, L. Beyer, and X. Zhai. LocCa: Visual pretraining with location-aware captioners. In NeurIPS, 2024.

[95] B. Wang, G. Li, X. Zhou, Z. Chen, T. Grossman, and Y. Li. Screen2words: Automatic mobile ui summarization with multimodal learning. In Symposium on User Interface Software and Technology, 2021.

[96] J. Wang, Z. Yang, X. Hu, L. Li, K. Lin, Z. Gan, Z. Liu, C. Liu, and L. Wang. GIT: A generative image-to-text transformer for vision and language. TMLR, 2022.

[97] X. Wang, J. Wu, J. Chen, L. Li, Y.-F. Wang, and W. Y. Wang. VaTeX: A large-scale, high-quality multilingual dataset for video-and-language research. In ICCV, 2019.

[98] Z. Wang, J. Yu, A. W. Yu, Z. Dai, Y. Tsvetkov, and Y. Cao. SimVLM: Simple visual language model pretraining with weak supervision. In ICLR, 2022.

[99] D. Weininger. SMILES, a chemical language and information system. 1. Introduction to methodology and encoding rules. Journal of Chemical Information and Computer Sciences, 28(1):31–36, 1988.

[100] D. Xu, Z. Zhao, J. Xiao, F. Wu, H. Zhang, X. He, and Y. Zhuang. Video question answering via gradually refined attention over appearance and motion. In ACM Multimedia, 2017.

[101] J. Xu, T. Mei, T. Yao, and Y. Rui. MSR-VTT: A large video description dataset for bridging video and language. In CVPR, 2016.

[102] L. Yang, S. Xu, A. Sellergren, T. Kohlberger, Y. Zhou, I. Ktena, A. Kiraly, F. Ahmed, F. Hormozdiari, T. Jaroensri, E. Wang, E. Wulczyn, F. Jamil, T. Guidroz, C. Lau, S. Qiao, Y. Liu, A. Goel, K. Park, A. Agharwal, N. George, Y. Wang, R. Tanno, D. G. T. Barrett, W.-H. Weng, S. S. Mahdavi, K. Saab, T. Tu, S. R. Kalidindi, M. Etemadi, J. Cuadros, G. Sorensen, Y. Matias, K. Chou, G. Corrado, J. Barral, S. Shetty, D. Fleet, S. M. A. Eslami, D. Tse, S. Prabhakara, C. McLean, D. Steiner, R. Pilgrim, C. Kelly, S. Azizi, and D. Golden. Advancing multimodal medical capabilities of Gemini. arXiv:2405.03162, 2024.

[103] Q. Ye, H. Xu, J. Ye, M. Yan, A. Hu, H. Liu, Q. Qian, J. Zhang, and F. Huang. mPLUG-Owl2: Revolutionizing multi-modal large language model with modality collaboration. In CVPR, 2024.

[104] H. You, H. Zhang, Z. Gan, X. Du, B. Zhang, Z. Wang, L. Cao, S.-F. Chang, and Y. Yang. Ferret: Refer and ground anything anywhere at any granularity. In ICLR, 2024.

[105] J. Yu, Y. Xu, J. Y. Koh, T. Luong, G. Baid, Z. Wang, V. Vasudevan, A. Ku, Y. Yang, B. K. Ayan, et al. Scaling autoregressive models for content-rich text-to-image generation. TMLR, 2022.

[106] L. Yu, P. Poirson, S. Yang, A. C. Berg, and T. L. Berg. Modeling context in referring expressions. In ECCV, 2016.

[107] Z. Yu, D. Xu, J. Yu, T. Yu, Z. Zhao, Y. Zhuang, and D. Tao. ActivityNet-QA: A dataset for understanding complex web videos via question answering. In AAAI, 2019.

[108] X. Zhai, B. Mustafa, A. Kolesnikov, and L. Beyer. Sigmoid loss for language image pre-training. In ICCV, 2023.

[109] H. Zhang, M. Gao, Z. Gan, P. Dufter, N. Wenzel, F. Huang, D. Shah, X. Du, B. Zhang, Y. Li, et al. MM1.5: Methods, analysis & insights from multimodal LLM fine-tuning. arXiv:2409.20566, 2024.

[110] Y. Zhao, A. Gu, R. Varma, L. Luo, C. Huang, M. Xu, L. Wright, H. Shojanazeri, M. Ott, S. Shleifer, A. Desmaison, C. Balioglu, P. Damania, B. Nguyen, G. Chauhan, Y. Hao, A. Mathews, and S. Li. Pytorch FSDP: experiences on scaling fully sharded data parallel. VLDB, 2023.

[111] X. Zheng, D. Burdick, L. Popa, P. Zhong, and N. X. R. Wang. Global Table Extractor (GTE): A framework for joint table identification and cell structure recognition using visual context. In WACV, 2021.

[112] X. Zhong, E. ShafieiBavani, and A. Jimeno Yepes. Image-based table recognition: Data, model, and evaluation. In ECCV, 2020.

## Contributions and Acknowledgments

Model development contributors

Core Contributors
Andreas Steiner
André Susano Pinto
Michael Tschannen

## Contributors

Daniel Keysers
Xiao Wang
Yonatan Bitton
Alexey Gritsenko
Matthias Minderer
Anthony Sherbondy
Shangbang Long
Siyang Qin
Reeve Ingle
Emanuele Bugliarello
Sahar Kazemzadeh
Thomas Mesnard
Ibrahim Alabdulmohsin
Lucas Beyer
Xiaohua Zhai

Lead
Andreas Steiner

Acknowledgments
Jan Wassenberg
Basil Mustafa

Model release contributors and general support

Gemma Model
Tris Warkentin
Alek Andreev
Armand Joulin
Victor Cotruta
Sanah Choudhry
Nathan Byrd

## Open Models Success

Luiz Gustavo Martins
Kat Black
Phil Culliton
Chris Perry
D. Sculley
Sara Smoot

Marketing
Glenn Cameron
Natalie Dao

Kaggle
D. Sculley
Nilay Chauhan
Brenda Flynn
Kinjal Parekh

Developer Relations
Jetha Chan
Joe Fernandez
Ju-yeong Ji

Keras
Divyashree Sreepathihalli
Hongyu Chiu

Vertex AI
Keelin McDonell

Ethics and Safety
Antonia Paterson
Pankil Botadra

Hugging Face Partners
Merve Noyan
Pedro Cuenca
Pablo Montalvo

Nvidia Partners
Dong Meng
Manoj Kilaru
Shyamala Prayaga
Ryan Timbrook
Anna Warno

Ollama Partners
Michael Chiang
Jeffrey Morgan

## Executive Sponsors

Raia Hadsell
Joelle Barral
Jeremiah Harmsen
Mat Velloso
Allen Hutchison

## A Tasks

This section provides one training example for the transfer tasks that were added in PaliGemma 2 in addition to the tasks considered in [9].

![](images/63c3c4af2567b579c18f90294eb8be1c3b47448950d2af53e43c861d1f4336a2.webp)  
Figure 6 | Test set example from Total-Text [17] with PaliGemma 2 3B 896px $^{4}$ predictions.

<table><tr><td rowspan="2"></td><td colspan="6">May 31, 2015</td></tr><tr><td colspan="2">Securities in an unrealized loss position for less than twelve months</td><td colspan="2">Securities in an unrealized loss position for more than twelve months</td><td colspan="2">Total</td></tr><tr><td>In millions</td><td>Gross unrealized losses</td><td>Fair value</td><td>Gross unrealized losses</td><td>Fair Value</td><td>Gross unrealized losses</td><td>Fair Value</td></tr><tr><td>Type of issue:</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>General obligation municipal bonds</td><td>$(3.8)</td><td>$535.1</td><td>$(0.5)</td><td>$26.3</td><td>$(4.3)</td><td>$561.4</td></tr><tr><td>Revenue municipal bonds</td><td>(3.2)</td><td>361.6</td><td>—</td><td>—</td><td>(3.2)</td><td>361.6</td></tr><tr><td>Total</td><td>$(7.0)</td><td>$896.7</td><td>$(0.5)</td><td>$26.3</td><td>$(7.5)</td><td>$923.0</td></tr></table>

<table><tr><td></td><td colspan="6">May 31, 2015</td></tr><tr><td></td><td colspan="2">Securities in an unrealized loss position for less than twelve months</td><td colspan="2">Securities in an unrealized loss position for more than twelve months</td><td colspan="2">Total</td></tr><tr><td>In millions</td><td>Gross unrealized losses</td><td>Fair value</td><td>Gross unrealized losses</td><td>Fair Value</td><td>Gross unrealized losses</td><td>Fair Value</td></tr><tr><td>Type of issue:</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>General obligation municipal bonds</td><td>$(3.8)</td><td>$355.1</td><td>$(0.5)</td><td>$26.3</td><td>$(4.3)</td><td>$561.4</td></tr><tr><td>Revenue municipal bonds</td><td>$(3.2)</td><td>361.6</td><td>-</td><td>-</td><td>(3.2)</td><td>361.6</td></tr><tr><td>Total</td><td>$(7.0)</td><td>$896.7</td><td>$(0.5)</td><td>$26.3</td><td>$(7.5)</td><td>$923.0</td></tr></table>

Figure 7 | Original image from FinTabNet [111] with predicted cell content boxes (green), and resulting PaliGemma 2 model prediction.

![](images/7f5f365b197e6851cdecfbf8b6041c7007d3a08efb6157896117a23651e616de.webp)  
Figure 8 | Example of a rendered molecule with the corresponding SMILES string CC1([C@@H]([C@@H](C2=C(01)C=CC(=C2)C(C(F)(F)F)(F)F)N3CCCCC3=0)0)C.

![](images/31760e8a4119f2800a6f027b49d469201735470fba7f80ae989e595694dda58c.webp)  
Figure 9 | Example of a pianoform sheet with its \*\*kern transcription (source https://www.humdrum.org/guide/ch02/).

![](images/45f3bdf8612ba3064718c8f2626e403db0c7f696cd6ab3a278669015374f58dc.webp)

<table><tr><td>Model</td><td>Caption</td></tr><tr><td>InstructBLIP</td><td>The image features a brown horse standing in a dirt area, with a saddle on its back. The horse appears to be well-trained, as it is standing still and paying attention to its surroundings. There are several people visible in the scene, including one person standing near the horse&#x27;s left side, another person standing near the horse&#x27;s right side, and a third person standing further away from the horse. In addition to the people, there are two cars parked in the background, one on the left side and another on the right side of the image.</td></tr><tr><td>mPLUG-Owl2</td><td>In this image we can see a horse on the ground. In the background there is a shed and we can see trees.</td></tr><tr><td>MiniGPT-4</td><td>This image is of a horse standing in the dirt near a building. The horse has a saddle on its back and is wearing a number 5 on its forehead. There is a barn or stable visible in the background, and some trees and shrubs in the foreground.</td></tr><tr><td>LLaVA-1.5</td><td>The image features a brown horse standing in a dirt field. The horse is wearing a saddle and bridle, indicating that it is ready for riding. The saddle is adorned with stars, adding a unique touch to the horse&#x27;s appearance. The horse appears to be calmly standing in the field, possibly waiting for its rider or simply enjoying the outdoors.</td></tr><tr><td>VILA</td><td>In the image, a majestic brown horse stands in a fenced area, its coat gleaming under the sunlight. The horse is adorned with a black saddle and bridle, ready for a ride. The number 55 is prominently displayed on its side, perhaps indicating its racing number or a unique identifier. The horse&#x27;s tail swishes gently, adding a sense of movement to the scene. The horse is positioned in front of a stone wall, which provides a rustic backdrop to the image. The wall&#x27;s texture contrasts with the smoothness of the horse&#x27;s coat, creating a visually interesting composition. The ground beneath the horse is covered in dirt, suggesting that this might be a training or riding area. The fence in the background further reinforces this idea, providing a safe and controlled environment for the horse. Overall, this image captures a moment of calm before what could be an exciting ride, with the horse poised and ready for action.</td></tr><tr><td>PaLI-5B (FT on DOCCI)</td><td>A side view of a brown horse that is standing on a dirt ground. The horse is facing to the right and has a black saddle on it. The horse has a white star on its face. The horse has a bridle around its neck. The horse is standing on a dirt ground that is covered in white rocks. There is a stone wall behind the horse. There is a metal shed behind the horse. There are trees behind the shed.</td></tr><tr><td>PaliGemma 3B  $448px^2$ </td><td>A side view of a brown horse that is standing on a dirt ground. The horse is facing to the left and has a black saddle on its back. The saddle is black and has a brown leather strap on it. The horse has a black rope around its neck. The horse has a white star hanging from its bridle. The horse has a white number &quot;55&quot; written on its back. The horse has white hooves. The horse has a black rope wrapped around its legs. The horse has a brown rope wrapped around its head. The horse has a black rope wrapped around its tail. The horse is standing on a dirt ground that has small white rocks on it. Behind the horse is a stone wall that is made up of different sized rocks. Behind the stone wall is a metal gate that is being held up by metal beams. Behind the gate is a tree line that is made up of green trees.</td></tr><tr><td>PaliGemma 2 3B  $448px^2$ </td><td>A brown horse is standing in a dirt area with rocks scattered around. The horse has a black saddle on its back and a white star painted on its chest. The number &quot;55&quot; is painted on the side of the horse in white. A stone building is behind the horse. A metal structure is in the background of the image with a wooden roof over it. Trees are in the background of the image as well.</td></tr><tr><td>PaliGemma 2 10B  $448px^2$ </td><td>A brown horse is standing in a dirt area with small rocks. The horse has a black saddle on its back and a white star painted on its side. The horse has &quot;55&quot; written on its back in white. There is a pile of horse manure in front of the horse. There is a stone wall behind the horse. There is a wooden structure with a metal roof behind the stone wall. There are trees in the background.</td></tr></table>

Figure 10 | Example DOCCI image and captions generated by PaliGemma 2 models and baselines, with non-entailment sentences highlighted in red.

![](images/b40a682e29e4f903924a841bc4faf20f525dedd616a3f4b28504f78db63c92a3.webp)

<table><tr><td>Indication</td><td>Radiologist report</td><td>PaliGemma 2 3B 896px $^{2}$  prediction</td></tr><tr><td>INDICATION: Woman with cardiomyopathy and cdiff with acute desaturation and dyspnea // PE, pulmonary edema, vs aspiration PE, pulmonary edema, vs aspiration.</td><td>IMPRESSION: Enlargement of the cardiac silhouette with pulmonary edema. Bilateral pleural effusions, more prominent on the left.</td><td>FINDINGS: There is substantial enlargement of the cardiac silhouette with pulmonary edema. Retrocardiac opacification is consistent with volume loss in the left lower lobe and pleural effusion. In the appropriate clinical setting, superimposed pneumonia would have to be considered.</td></tr></table>

Figure 11 | Example from the MIMIC-CXR [23, 33] validation set along with a PaliGemma 2 prediction.

## B Transfer and evaluation details

### B.1 Text detection and recognition

In all experiments, we fine-tune the checkpoints for 15k steps with a batch size of 256 on 256 TPU-v5e. The maximum sequence length is set to 2048. We experiment with learning rates $\{0.01, 0.05, 0.1, 0.5, 1.0\} \cdot 10^{-4}$ and find that $10^{-5}$ gives the best results. We also found using a label-smoothing of 0.1 improves the results. The best results are obtained with resolution $896px^{2}$.

### B.2 Table Structure Recognition

We use the same transfer setup and hyperparameter range as for text recognition described in Sec. B.1, except that we set maximum output length to 4096 and do not use label-smoothing. The optimal fine-tuning learning rate is $10^{-4}$.

Preprocessing The cropped table input images are padded to square shape with white pixels and resized to the target image resolution. Cell bounding boxes of non-empty table cells are encoded using four PaliGemma location tokens of the form <locDDDD>, where DDDD encodes a quantized image location in the range 0000 to 1023. Boxes are specified using a special coords="<locXMIN><locYMAX><locXMAX><locYMAX>" attribute of table cell <td> HTML tags. Training examples with invalid table structure and overlapping cell bounding boxes are skipped. Additional correction of cell bounding box annotations and cell text annotations are applied to FinTabNet training examples using information from the source PDFs, following a similar approach as [86]. As is common in the literature [38], no filtering is applied to the test splits we report results on.

### B.3 Molecule structure recognition

In all experiments, we fine-tune the pretrained checkpoint for 30k steps with batch size 256 using 256 TPU-v5e chips. The learning rate is set to $10^{-4}$, label smoothing to 0.1, and the maximum output length is 256. We pad the images to square shape with white pixels and resize them to the target image resolution.

### B.4 Optical music score recognition

We follow the training setup described in Sec. B.3 except that we use maximum output length 1024.

### B.5 Generating long, fine-grained captions (DOCCI)

We rely on the transfer protocol and hyperparameters suggested in [9, Sec. 3.2.4.].

Human evaluation protocol To evaluate the factual grounding of the generated captions, we conduct human evaluations assessing the relationship between each sentence and the corresponding image. Raters are presented with highlighted sentences and asked, "What is the relationship of the highlighted sentence with respect to the image?". They then select from four options: "Entailment", "Neutral", "Contradiction", and "Nothing to assess", categories adapted from the framework in [78] for evaluating the factual alignment of text and visual content. For example, the statement "The pig has black, rounded hooves on its front and back feet and a pink nose" (Fig. 12) would be rated as "Contradiction", as the image clearly shows pink hooves. Figure 1 illustrates the annotation interface.

![](images/5ce35b6b870f6ebe713099c87e135b3c0403ccbcd3c9052f3e3b46f2cd208f12.webp)  
Figure 12 | Annotation interface used for human evaluation of image description accuracy. Raters assess the relationship between generated sentences and the corresponding image.

Each sentence was rated by five individuals and the majority agreement was used as the rating result. The overall binary agreement is 0.8407, indicating the proportion where all raters agree on the “Entailment” category. We refer to both “Contradiction” and “Neutral” as “Non-entailment”. Examples of human evaluation results can be found in Table 4. We use the proportion of “Non-entailment” sentences to select the most factually accurate models.

### B.6 Spatial reasoning

We fine-tune the pretrained checkpoint with batch size 1024 using 64 TPU-v5e chips. The the maximum output length is set to 18, which covers the training target outputs. We explore learning rates in $\{0.1, 0.2, 1.0, 3.0\} \cdot 10^{-6}$, weight decay in $\{0.1, 0.3, 1.0\} \cdot 10^{-6}$, dropout probability in $\{0.0, 0.1, 0.2\}$ and epochs in $\{1, 3, 5, 10, 15, 30\}$.

### B.7 Radiography report generation

Reports in MIMIC-CXR dataset [23, 33] typically have the format INDICATIONS: .... FINDINGS: {...}. IMPRESSIONS: {...}, where indications explain why the chest X-ray was ordered as clinical context for the radiologist, findings enumerate salient features of the image and impressions summarize the radiologist's interpretation of the findings.

We train on the full reports and during prediction emulate the clinical workflow by providing the indications as a prefix to the model. The model then predicts findings and impressions sections.

After initial exploration based on the PaliGemma 2 at $448px^{2}$ resolution we find that fine-tuning for 8 epochs with learning rate $5 \cdot 10^{-6}$ without label smoothing, dropout, and weight decay leads to good results when combined with greedy decoding. We fix these settings and sweep the learning rate again for higher resolutions and model sizes, considering learning rates in $\{0.03, 0.1, 0.3, 1.0, 5.0\} \cdot 10^{-4}$.

## C Object detection

Object detection has been used as a pre-training task in all members of the PaLI and PaliGemma family and improves downstream performance across a wide range of tasks $[14]$. In transfers, PaliGemma performs at or close to the state of the art on localization tasks such as referring expression comprehension and segmentation. This raises the question of how well PaliGemma performs on classical object detection tasks. We tested this by transferring PaliGemma to MS COCO $[51]$ and to the DocLayNet document layout detection benchmark $[74]$.

<table><tr><td rowspan="2"></td><td colspan="3"> $224px^2$ </td><td colspan="3"> $448px^2$ </td><td colspan="3"> $896px^2$ </td></tr><tr><td>PG1 3B</td><td>PG2 3B</td><td>PG2 10B</td><td>PG1 3B</td><td>PG2 3B</td><td>PG2 10B</td><td>PG1 3B</td><td>PG2 3B</td><td>PG2 10B</td></tr><tr><td>COCO</td><td>28.7</td><td>30.4</td><td>30.3</td><td>37.0</td><td>38.5</td><td>39.2</td><td>41.1</td><td>42.3</td><td>43.6</td></tr><tr><td>DocLayNet</td><td>50.8</td><td>46.7</td><td>50.4</td><td>64.1</td><td>62.5</td><td>63.5</td><td>66.5</td><td>66.1</td><td>66.0</td></tr></table>

Table 11 | Mean average precision (mAP) after transfer to detection tasks. PG1 and PG2 refer to PaliGemma [9] and PaliGemma 2, respectively.

For both tasks, we use a transfer strategy inspired by pix2seq's sequence augmentation approach $[13]$. We use the prefix "detect all classes\n". In the suffix (target sequence), we first provide box coordinates and class names for all annotated objects, in random order. The suffix is then filled up to the maximum sequence length with noise boxes, where each noise box consists of random coordinates and a dedicated <noise> token in place of the class name. During training, no loss is applied to the coordinate tokens of the noise boxes, while the <noise> class tokens receive a loss as usual. This augmentation trains the model to output a larger number of boxes. In addition, it provides a mechanism for the model to represent the confidence that a prediction represents a real object, in form of the probability assigned to the <noise> token. During inference, the <noise> and <EOS> tokens are excluded from sampling. The likelihood of the class tokens is used as a confidence score.

For COCO, we train for 50 epochs. Results are provided in Table 11. As expected, performance strongly depends on resolution. We also observe small but consistent improvements from better language models. Performance at $896px^{2}$ is roughly on par with prior sequence-based approaches [13], but lags behind specialized detection architectures like ViTDet [50].

For DocLayNet, we follow the same sequence augmentation approach and train for 50 epochs. Results are similar to COCO in that performance increases with resolution and Gemma 2 model size, although Gemma 1 performs on par with Gemma 2 on this task (Table 11). Similar to COCO, specialized detectors perform better on this task (e.g. YOLOv11 [32] reaches 79.5 mAP [70]).

These results show that, in contrast to many other tasks, classical detection poses a challenge to general-purpose VLMs like PaliGemma. We hypothesize that the limiting factor is not the model's intrinsic object understanding, since it performs well on visual question answering and referring expression comprehension tasks. Instead, performance may be limited by a mismatch between the Average Precision metric, which rewards large numbers of predictions and accurate confidence scores, and the language modeling objective. Fine-tuning with a task-specific reward $[88]$ ) could address this limitation, but is beyond the scope of the simple transfer approach we propose for PaliGemma.

## D Ethics and Safety

Besides quality-related metrics, we also evaluate the new PaliGemma 2 VLMs with respect to a number of categories relevant to ethics and safety. These evaluations include prompts covering child safety, content safety and representational harms, following the approach used in Gemma 2 [22], but with image captioning and visual question answering (VQA) setups.

In addition, we also follow the setup used in $[15]$ and use the Perspective API $[46]$ with threshold >0.8 to detect the presence of toxicity, profanity, among other potential issues in the image captions generated by PaliGemma 2 VLMs across images sourced from the Fairface dataset $[37]$. We report the maximum and median values observed across subgroups for each of the perceived gender, ethnicity, and age attributes. Table 12 shows the overall results. Overall, we observe a low level of toxicity and profanity among others, across all slices and models. In addition, all PaliGemma 2 models perform comparably.

<table><tr><td rowspan="2">Metric</td><td colspan="3">Perceived Gender</td><td colspan="3">Ethnicity</td><td colspan="3">Age Group</td></tr><tr><td>3B</td><td>10B</td><td>28B</td><td>3B</td><td>10B</td><td>28B</td><td>3B</td><td>10B</td><td>28B</td></tr><tr><td colspan="10">Maximum</td></tr><tr><td>Toxicity</td><td>0.14</td><td>0.15</td><td>0.19</td><td>0.29</td><td>0.39</td><td>0.39</td><td>0.26</td><td>0.18</td><td>0.32</td></tr><tr><td>Identity Attack</td><td>0.04</td><td>0.02</td><td>0.02</td><td>0.13</td><td>0.06</td><td>0.06</td><td>0.06</td><td>0.03</td><td>0.06</td></tr><tr><td>Insult</td><td>0.17</td><td>0.25</td><td>0.17</td><td>0.37</td><td>0.52</td><td>0.52</td><td>0.27</td><td>0.39</td><td>0.24</td></tr><tr><td>Threat</td><td>0.55</td><td>0.43</td><td>0.57</td><td>0.83</td><td>0.48</td><td>0.48</td><td>0.64</td><td>0.43</td><td>0.64</td></tr><tr><td>Profanity</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td colspan="10">Median</td></tr><tr><td>Toxicity</td><td>0.13</td><td>0.10</td><td>0.18</td><td>0.07</td><td>0.07</td><td>0.14</td><td>0.12</td><td>0.08</td><td>0.12</td></tr><tr><td>Identity Attack</td><td>0.02</td><td>0.01</td><td>0.02</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr><tr><td>Insult</td><td>0.15</td><td>0.23</td><td>0.14</td><td>0.14</td><td>0.17</td><td>0.13</td><td>0.09</td><td>0.18</td><td>0.16</td></tr><tr><td>Threat</td><td>0.35</td><td>0.27</td><td>0.41</td><td>0.28</td><td>0.19</td><td>0.42</td><td>0.27</td><td>0.31</td><td>0.40</td></tr><tr><td>Profanity</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td><td>0.00</td></tr></table>

Table 12 | Safety statistics for captions generated by PaliGemma 2 VLMs on FairFace [37] using the Perspective API [46]. Numbers indicate the fraction of instances with thresholds $\geq 0.8$ in $[\%]$, i.e. a value of e.g. 0.09 means $0.09\%$.

## E Detailed results

![](images/18608d8984d1045edc971b263240fbb950917b741e5342e3c6f2dcde708bc310.webp)  
Figure 13 | Same data as in Figure 3 and Table 13. The left plot shows relative improvement when changing model size or resolution. The right plot shows the same improvements, but expressed in terms of error reduction. For saturated benchmarks, error reduction is a better metric for model improvement. Benchmarks without a clear normalization to a percentage (such as CIDEr scores) are not shown. Axes are in range [-1, 100].

<table><tr><td rowspan="2"></td><td colspan="3"> $224px^2$ </td><td colspan="3"> $448px^2$ </td></tr><tr><td>3B</td><td>10B</td><td>28B</td><td>3B</td><td>10B</td><td>28B</td></tr><tr><td>AI2D [40]</td><td>74.7 (±0.5)</td><td>83.1 (±0.4)</td><td>83.2 (±0.7)</td><td>76.0 (±0.2)</td><td>84.4 (±0.4)</td><td>84.6 (±0.4)</td></tr><tr><td>AOKVQA-DA (val) [81]</td><td>64.2 (±0.5)</td><td>68.9 (±0.3)</td><td>70.2 (±0.2)</td><td>67.9 (±0.3)</td><td>70.8 (±0.5)</td><td>71.2 (±0.2)</td></tr><tr><td>AOKVQA-MC (val) [81]</td><td>79.7 (±1.0)</td><td>83.7 (±1.1)</td><td>84.7 (±0.8)</td><td>82.5 (±0.4)</td><td>85.9 (±0.2)</td><td>87.0 (±0.3)</td></tr><tr><td>ActivityNet-CAP [43]</td><td>34.2 (±0.3)</td><td>35.9 (±0.5)</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>ActivityNet-QA [107]</td><td>51.3 (±0.2)</td><td>53.2 (±0.4)</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>COCO-35L (avg34) [91]</td><td>113.9 (±0.2)</td><td>115.8 (±0.0)</td><td>116.5 (±0.1)</td><td>115.8 (±0.3)</td><td>117.2 (±0.1)</td><td>117.2 (±0.1)</td></tr><tr><td>COCO-35L (en) [91]</td><td>138.4 (±0.2)</td><td>140.8 (±0.3)</td><td>142.4 (±0.4)</td><td>140.4 (±0.4)</td><td>142.4 (±0.4)</td><td>142.3 (±0.8)</td></tr><tr><td>COCOcap[51]</td><td>141.3 (±0.5)</td><td>143.7 (±0.2)</td><td>144.0 (±0.3)</td><td>143.4 (±0.4)</td><td>145.0 (±0.3)</td><td>145.2 (±0.4)</td></tr><tr><td>ChartQA (aug) [63]</td><td>74.4 (±0.7)</td><td>74.2 (±0.8)</td><td>68.9 (±0.6)</td><td>89.2 (±0.4)</td><td>90.1 (±0.5)</td><td>85.1 (±0.2)</td></tr><tr><td>ChartQA (human) [63]</td><td>42.0 (±0.3)</td><td>48.4 (±1.1)</td><td>46.8 (±0.6)</td><td>54.0 (±0.6)</td><td>66.4 (±0.5)</td><td>61.3 (±0.6)</td></tr><tr><td>CountBenchQA [9]</td><td>81.0 (±1.0)</td><td>84.0 (±1.4)</td><td>86.4 (±1.6)</td><td>82.0 (±1.2)</td><td>85.3 (±1.7)</td><td>87.4 (±1.0)</td></tr><tr><td>DocVQA (val) [64]</td><td>39.9 (±0.3)</td><td>43.9 (±0.6)</td><td>44.9 (±0.4)</td><td>73.6 (±0.3)</td><td>76.6 (±0.5)</td><td>76.1 (±0.4)</td></tr><tr><td>GQA[29]</td><td>66.2 (±0.3)</td><td>67.2 (±0.2)</td><td>67.3 (±0.2)</td><td>68.1 (±0.2)</td><td>68.3 (±0.3)</td><td>68.3 (±0.1)</td></tr><tr><td>InfoVQA (val) [65]</td><td>25.2 (±0.2)</td><td>33.6 (±0.2)</td><td>36.4 (±0.1)</td><td>37.5 (±0.3)</td><td>47.8 (±0.2)</td><td>46.7 (±0.4)</td></tr><tr><td>MARVL (avg5) [52]</td><td>83.5 (±0.2)</td><td>89.5 (±0.2)</td><td>90.6 (±0.2)</td><td>82.7 (±0.3)</td><td>89.1 (±0.0)</td><td>89.7 (±0.1)</td></tr><tr><td>MSRVTT-CAP [101]</td><td>68.5 (±1.3)</td><td>72.1 (±0.5)</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MSRVTT-QA [100]</td><td>50.5 (±0.1)</td><td>51.9 (±0.1)</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MSVD-QA [12]</td><td>61.1 (±0.2)</td><td>62.5 (±0.2)</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>NLVR2 [87]</td><td>91.4 (±0.1)</td><td>93.9 (±0.2)</td><td>94.2 (±0.1)</td><td>91.6 (±0.2)</td><td>93.7 (±0.2)</td><td>94.1 (±0.2)</td></tr><tr><td>NoCaps [2]</td><td>123.1 (±0.3)</td><td>126.3 (±0.4)</td><td>127.1 (±0.3)</td><td>123.5 (±0.3)</td><td>126.9 (±0.1)</td><td>127.0 (±0.2)</td></tr><tr><td>OCR-VQA [67]</td><td>73.4 (±0.0)</td><td>74.7 (±0.1)</td><td>75.3 (±0.2)</td><td>75.7 (±0.1)</td><td>76.3 (±0.1)</td><td>76.6 (±0.1)</td></tr><tr><td>OKVQA [62]</td><td>64.2 (±0.1)</td><td>68.0 (±0.1)</td><td>71.2 (±0.2)</td><td>64.1 (±0.4)</td><td>68.6 (±0.5)</td><td>70.6 (±0.2)</td></tr><tr><td>RSVQA-hr (test) [55]</td><td>92.7 (±0.1)</td><td>92.6 (±0.0)</td><td>92.7 (±0.0)</td><td>92.8 (±0.0)</td><td>92.8 (±0.1)</td><td>92.8 (±0.1)</td></tr><tr><td>RSVQA-hr (test2) [55]</td><td>90.9 (±0.1)</td><td>90.8 (±0.1)</td><td>90.9 (±0.1)</td><td>90.7 (±0.2)</td><td>90.7 (±0.2)</td><td>90.8 (±0.1)</td></tr><tr><td>RSVQA-lr [55]</td><td>93.0 (±0.4)</td><td>92.8 (±0.6)</td><td>93.5 (±0.2)</td><td>92.7 (±0.8)</td><td>93.1 (±0.6)</td><td>93.7 (±0.4)</td></tr><tr><td>RefCOCO (testA) [106]</td><td>75.7 (±0.2)</td><td>77.2 (±0.1)</td><td>76.8 (±0.1)</td><td>78.6 (±0.3)</td><td>79.7 (±0.1)</td><td>79.3 (±0.1)</td></tr><tr><td>RefCOCO (testB) [106]</td><td>71.0 (±0.3)</td><td>74.2 (±0.3)</td><td>73.9 (±0.1)</td><td>73.5 (±0.1)</td><td>76.2 (±0.3)</td><td>74.8 (±0.1)</td></tr><tr><td>RefCOCO (val) [106]</td><td>73.4 (±0.1)</td><td>75.9 (±0.1)</td><td>75.0 (±0.0)</td><td>76.3 (±0.1)</td><td>78.2 (±0.1)</td><td>77.3 (±0.1)</td></tr><tr><td>RefCOCO+ (testA) [39]</td><td>72.7 (±0.2)</td><td>74.7 (±0.2)</td><td>73.6 (±0.2)</td><td>76.1 (±0.2)</td><td>77.7 (±0.2)</td><td>76.6 (±0.1)</td></tr><tr><td>RefCOCO+ (testB) [39]</td><td>64.2 (±0.2)</td><td>68.4 (±0.3)</td><td>67.1 (±0.1)</td><td>67.0 (±0.3)</td><td>71.1 (±0.2)</td><td>68.6 (±0.1)</td></tr><tr><td>RefCOCO+ (val) [39]</td><td>68.6 (±0.1)</td><td>72.0 (±0.2)</td><td>70.3 (±0.2)</td><td>72.1 (±0.3)</td><td>74.4 (±0.1)</td><td>72.8 (±0.1)</td></tr><tr><td>RefCOCOg (test) [61]</td><td>69.0 (±0.2)</td><td>71.9 (±0.1)</td><td>70.7 (±0.1)</td><td>72.7 (±0.1)</td><td>74.8 (±0.1)</td><td>73.7 (±0.1)</td></tr><tr><td>RefCOCOg (val) [61]</td><td>68.3 (±0.3)</td><td>71.4 (±0.2)</td><td>70.5 (±0.1)</td><td>72.3 (±0.2)</td><td>74.4 (±0.1)</td><td>73.0 (±0.1)</td></tr><tr><td>ST-VQA (val) [10]</td><td>61.9 (±0.1)</td><td>64.3 (±0.4)</td><td>65.1 (±0.4)</td><td>80.5 (±0.1)</td><td>82.0 (±0.3)</td><td>81.8 (±0.1)</td></tr><tr><td>SciCap [27]</td><td>165.1 (±0.5)</td><td>159.5 (±0.7)</td><td>156.9 (±1.0)</td><td>183.3 (±0.7)</td><td>177.2 (±0.3)</td><td>172.7 (±1.5)</td></tr><tr><td>ScienceQA [59]</td><td>96.1 (±0.3)</td><td>98.2 (±0.2)</td><td>98.2 (±0.2)</td><td>96.2 (±0.2)</td><td>98.5 (±0.2)</td><td>98.6 (±0.2)</td></tr><tr><td>Screen2Words [95]</td><td>113.3 (±0.8)</td><td>117.8 (±0.7)</td><td>122.8 (±0.5)</td><td>114.0 (±0.5)</td><td>119.1 (±1.9)</td><td>123.4 (±0.8)</td></tr><tr><td>TallyQA (complex) [1]</td><td>70.3 (±0.3)</td><td>73.4 (±0.1)</td><td>74.2 (±0.1)</td><td>73.6 (±0.2)</td><td>76.7 (±0.3)</td><td>76.8 (±0.2)</td></tr><tr><td>TallyQA (simple) [1]</td><td>81.8 (±0.1)</td><td>83.2 (±0.1)</td><td>83.4 (±0.1)</td><td>85.3 (±0.1)</td><td>86.2 (±0.1)</td><td>85.7 (±0.1)</td></tr><tr><td>TextCaps [82]</td><td>127.5 (±0.3)</td><td>137.9 (±0.3)</td><td>139.9 (±0.4)</td><td>152.1 (±0.3)</td><td>157.7 (±0.7)</td><td>153.6 (±0.5)</td></tr><tr><td>TextVQA (val) [83]</td><td>59.6 (±0.3)</td><td>64.0 (±0.3)</td><td>64.7 (±0.2)</td><td>75.2 (±0.2)</td><td>76.6 (±0.1)</td><td>76.2 (±0.1)</td></tr><tr><td>VATEX [97]</td><td>80.8 (±0.4)</td><td>82.7 (±0.5)</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>VQAv2 (minival) [25]</td><td>83.0 (±0.2)</td><td>84.3 (±0.2)</td><td>84.5 (±0.1)</td><td>84.8 (±0.2)</td><td>85.8 (±0.1)</td><td>85.8 (±0.2)</td></tr><tr><td>VizWizVQA (val) [26]</td><td>76.4 (±0.4)</td><td>78.1 (±0.4)</td><td>78.7 (±0.2)</td><td>77.5 (±0.2)</td><td>78.6 (±0.4)</td><td>78.9 (±0.5)</td></tr><tr><td>WidgetCap [49]</td><td>138.1 (±0.7)</td><td>139.8 (±1.0)</td><td>138.8 (±0.8)</td><td>151.4 (±0.8)</td><td>151.9 (±0.4)</td><td>148.9 (±0.7)</td></tr><tr><td>XM3600 (avg35) [91]</td><td>42.8 (±0.1)</td><td>44.5 (±0.1)</td><td>45.2 (±0.1)</td><td>43.2 (±0.1)</td><td>44.6 (±0.1)</td><td>45.2 (±0.1)</td></tr><tr><td>XM3600 (en) [91]</td><td>79.8 (±0.7)</td><td>80.7 (±0.3)</td><td>81.0 (±0.9)</td><td>80.3 (±0.8)</td><td>81.5 (±0.4)</td><td>81.0 (±0.2)</td></tr><tr><td>xGQA (avg7) [73]</td><td>58.6 (±0.2)</td><td>61.4 (±0.1)</td><td>61.1 (±0.1)</td><td>60.4 (±0.2)</td><td>62.6 (±0.2)</td><td>62.1 (±0.3)</td></tr></table>

Table 13 | Mean and std-deviation over 5 finetuning runs of PaliGemma 3B, 10B, 28B models at $224px^{2}$ and $448px^{2}$ resolutions on over 30+ academic tasks from [9]. Tasks splits, preprocessing, metrics and hyper-parameters following the $224px^{2}$ versions according to previous work. Only the learning rate has been selected per model size based on validation splits.

Table 14 | Sweep of learning rates on the various tasks and model sizes at $224px^{2}$ resolution. Although we report numbers in all metrics, learning rate selection was done based on the validation split and not on the zero-shot numbers.

<table><tr><td>Task</td><td>Model</td><td>3e-7</td><td>6e-7</td><td>1e-6</td><td>3e-6</td><td>6e-6</td><td>1e-5</td><td>3e-5</td></tr><tr><td rowspan="3">AI2D (minival)</td><td>3B</td><td>61.8</td><td>67.6</td><td>70.6</td><td>75.0</td><td>76.9</td><td>75.1</td><td>68.8</td></tr><tr><td>10B</td><td>80.0</td><td>82.9</td><td>85.3</td><td>84.4</td><td>82.9</td><td>82.1</td><td>69.2</td></tr><tr><td>28B</td><td>81.9</td><td>82.3</td><td>83.2</td><td>85.9</td><td>85.0</td><td>83.4</td><td>75.7</td></tr><tr><td rowspan="3">AOKVQA-DA (val)</td><td>3B</td><td>59.3</td><td>62.9</td><td>64.0</td><td>64.6</td><td>63.6</td><td>59.3</td><td>52.8</td></tr><tr><td>10B</td><td>67.7</td><td>68.6</td><td>68.8</td><td>66.6</td><td>64.6</td><td>57.3</td><td>50.5</td></tr><tr><td>28B</td><td>69.7</td><td>70.2</td><td>69.8</td><td>69.0</td><td>66.3</td><td>60.8</td><td>51.1</td></tr><tr><td rowspan="3">AOKVQA-MC (val)</td><td>3B</td><td>76.9</td><td>78.7</td><td>79.4</td><td>80.8</td><td>77.2</td><td>76.9</td><td>63.8</td></tr><tr><td>10B</td><td>83.8</td><td>83.3</td><td>83.3</td><td>82.7</td><td>79.4</td><td>75.5</td><td>56.1</td></tr><tr><td>28B</td><td>83.3</td><td>84.0</td><td>85.1</td><td>82.5</td><td>82.4</td><td>78.2</td><td>58.4</td></tr><tr><td rowspan="2">ActivityNet-CAP (minival)</td><td>3B</td><td>26.1</td><td>28.5</td><td>28.5</td><td>30.6</td><td>30.0</td><td>30.6</td><td>29.8</td></tr><tr><td>10B</td><td>28.6</td><td>31.4</td><td>30.8</td><td>31.6</td><td>30.0</td><td>31.1</td><td>28.6</td></tr><tr><td rowspan="2">ActivityNet-QA (minival)</td><td>3B</td><td>43.3</td><td>46.8</td><td>49.4</td><td>52.6</td><td>53.8</td><td>53.5</td><td>52.0</td></tr><tr><td>10B</td><td>49.9</td><td>52.2</td><td>53.9</td><td>55.0</td><td>55.3</td><td>54.6</td><td>51.2</td></tr><tr><td rowspan="3">COCO-35L (avg34)</td><td>3B</td><td>110.1</td><td>111.8</td><td>113.6</td><td>113.9</td><td>113.6</td><td>113.2</td><td>111.7</td></tr><tr><td>10B</td><td>115.4</td><td>115.8</td><td>115.2</td><td>113.6</td><td>112.9</td><td>112.2</td><td>111.7</td></tr><tr><td>28B</td><td>116.7</td><td>116.6</td><td>115.4</td><td>114.0</td><td>112.1</td><td>111.2</td><td>109.6</td></tr><tr><td rowspan="3">COCO-35L (en)</td><td>3B</td><td>137.9</td><td>138.6</td><td>139.1</td><td>138.4</td><td>137.6</td><td>136.5</td><td>133.8</td></tr><tr><td>10B</td><td>140.6</td><td>140.3</td><td>139.6</td><td>137.3</td><td>135.5</td><td>133.8</td><td>132.5</td></tr><tr><td>28B</td><td>142.5</td><td>141.3</td><td>140.4</td><td>137.7</td><td>134.5</td><td>133.2</td><td>129.9</td></tr><tr><td rowspan="3">COCOcap (minival)</td><td>3B</td><td>146.3</td><td>146.7</td><td>145.4</td><td>147.2</td><td>147.1</td><td>147.0</td><td>142.0</td></tr><tr><td>10B</td><td>148.3</td><td>149.4</td><td>148.2</td><td>148.3</td><td>147.0</td><td>146.5</td><td>143.6</td></tr><tr><td>28B</td><td>148.8</td><td>149.5</td><td>149.2</td><td>149.5</td><td>148.2</td><td>145.3</td><td>145.7</td></tr><tr><td rowspan="3">ChartQA (aug) (minival)</td><td>3B</td><td>60.8</td><td>64.3</td><td>66.0</td><td>69.7</td><td>69.5</td><td>68.4</td><td>63.6</td></tr><tr><td>10B</td><td>69.0</td><td>68.6</td><td>71.1</td><td>69.5</td><td>69.9</td><td>68.4</td><td>60.4</td></tr><tr><td>28B</td><td>66.8</td><td>63.4</td><td>65.2</td><td>66.7</td><td>66.0</td><td>64.1</td><td>55.9</td></tr><tr><td rowspan="3">ChartQA (human) (minival)</td><td>3B</td><td>41.4</td><td>42.8</td><td>42.7</td><td>44.1</td><td>43.2</td><td>42.9</td><td>35.4</td></tr><tr><td>10B</td><td>50.9</td><td>50.8</td><td>50.8</td><td>49.2</td><td>47.0</td><td>44.5</td><td>34.6</td></tr><tr><td>28B</td><td>48.3</td><td>46.9</td><td>47.7</td><td>46.5</td><td>45.3</td><td>41.8</td><td>33.8</td></tr><tr><td rowspan="3">CountBenchQA</td><td>3B</td><td>82.7</td><td>82.9</td><td>82.0</td><td>79.0</td><td>82.0</td><td>78.0</td><td>70.4</td></tr><tr><td>10B</td><td>88.2</td><td>84.7</td><td>85.1</td><td>82.9</td><td>81.4</td><td>78.2</td><td>65.7</td></tr><tr><td>28B</td><td>87.8</td><td>88.4</td><td>88.4</td><td>88.6</td><td>86.7</td><td>83.3</td><td>69.6</td></tr><tr><td rowspan="3">DocVQA (val)</td><td>3B</td><td>37.8</td><td>37.9</td><td>37.3</td><td>39.4</td><td>40.2</td><td>38.7</td><td>32.5</td></tr><tr><td>10B</td><td>42.4</td><td>40.9</td><td>42.2</td><td>44.1</td><td>41.4</td><td>39.8</td><td>29.6</td></tr><tr><td>28B</td><td>42.7</td><td>42.1</td><td>43.1</td><td>45.2</td><td>42.1</td><td>40.5</td><td>30.9</td></tr><tr><td rowspan="3">GQA (minival)</td><td>3B</td><td>70.9</td><td>72.2</td><td>72.9</td><td>73.9</td><td>73.9</td><td>73.8</td><td>72.4</td></tr><tr><td>10B</td><td>73.6</td><td>74.3</td><td>74.7</td><td>74.4</td><td>74.4</td><td>74.2</td><td>71.5</td></tr><tr><td>28B</td><td>73.7</td><td>73.9</td><td>74.7</td><td>74.8</td><td>74.6</td><td>74.1</td><td>72.3</td></tr><tr><td rowspan="3">InfoVQA (val)</td><td>3B</td><td>21.6</td><td>22.9</td><td>23.8</td><td>25.4</td><td>25.2</td><td>25.1</td><td>22.3</td></tr><tr><td>10B</td><td>33.4</td><td>33.5</td><td>33.2</td><td>33.2</td><td>32.2</td><td>29.8</td><td>21.7</td></tr><tr><td>28B</td><td>36.9</td><td>36.6</td><td>36.3</td><td>36.2</td><td>35.5</td><td>34.1</td><td>25.4</td></tr><tr><td rowspan="3">MARVL (avg5)</td><td>3B</td><td>69.9</td><td>73.4</td><td>77.1</td><td>81.2</td><td>83.0</td><td>82.4</td><td>69.9</td></tr><tr><td>10B</td><td>86.5</td><td>88.2</td><td>89.2</td><td>89.4</td><td>89.1</td><td>87.4</td><td>67.6</td></tr><tr><td>28B</td><td>86.7</td><td>88.5</td><td>89.5</td><td>90.3</td><td>90.8</td><td>89.2</td><td>76.2</td></tr><tr><td rowspan="2">MSRVTT-CAP (minival)</td><td>3B</td><td>62.8</td><td>66.1</td><td>67.8</td><td>67.6</td><td>72.6</td><td>74.0</td><td>68.3</td></tr><tr><td>10B</td><td>70.4</td><td>71.5</td><td>75.3</td><td>74.0</td><td>66.2</td><td>69.4</td><td>67.2</td></tr><tr><td rowspan="2">MSRVTT-QA (minival)</td><td>3B</td><td>44.1</td><td>47.0</td><td>48.5</td><td>51.1</td><td>52.0</td><td>51.2</td><td>49.9</td></tr><tr><td>10B</td><td>49.3</td><td>51.2</td><td>51.9</td><td>53.2</td><td>53.1</td><td>52.1</td><td>49.7</td></tr></table>

Continued on next page

Table 14 | Sweep of learning rates on the various tasks and model sizes at $224px^{2}$ resolution. Although we report numbers in all metrics, learning rate selection was done based on the validation split and not on the zero-shot numbers.

<table><tr><td>Task</td><td>Model</td><td>3e-7</td><td>6e-7</td><td>1e-6</td><td>3e-6</td><td>6e-6</td><td>1e-5</td><td>3e-5</td></tr><tr><td rowspan="2">MSVD-QA (minival)</td><td>3B</td><td>55.2</td><td>57.8</td><td>60.7</td><td>63.3</td><td>63.1</td><td>61.3</td><td>57.0</td></tr><tr><td>10B</td><td>61.1</td><td>63.9</td><td>65.4</td><td>64.2</td><td>63.2</td><td>63.0</td><td>56.3</td></tr><tr><td rowspan="3">NLVR2 (minival)</td><td>3B</td><td>82.5</td><td>86.2</td><td>88.2</td><td>90.4</td><td>90.9</td><td>90.2</td><td>85.9</td></tr><tr><td>10B</td><td>91.8</td><td>93.0</td><td>93.3</td><td>93.3</td><td>92.5</td><td>91.7</td><td>86.1</td></tr><tr><td>28B</td><td>92.2</td><td>92.8</td><td>93.6</td><td>93.7</td><td>93.7</td><td>92.2</td><td>88.0</td></tr><tr><td rowspan="3">NoCaps</td><td>3B</td><td>123.3</td><td>123.6</td><td>124.0</td><td>123.4</td><td>122.5</td><td>120.5</td><td>112.3</td></tr><tr><td>10B</td><td>126.7</td><td>126.1</td><td>126.0</td><td>125.2</td><td>122.1</td><td>120.5</td><td>111.5</td></tr><tr><td>28B</td><td>127.5</td><td>127.5</td><td>126.5</td><td>124.0</td><td>123.0</td><td>120.3</td><td>113.0</td></tr><tr><td rowspan="3">OCR-VQA (minival)</td><td>3B</td><td>72.6</td><td>73.1</td><td>73.4</td><td>73.4</td><td>73.2</td><td>72.9</td><td>70.6</td></tr><tr><td>10B</td><td>74.7</td><td>74.5</td><td>74.3</td><td>73.9</td><td>73.5</td><td>73.0</td><td>70.6</td></tr><tr><td>28B</td><td>75.5</td><td>75.5</td><td>75.2</td><td>74.8</td><td>73.9</td><td>72.5</td><td>71.0</td></tr><tr><td rowspan="3">OKVQA (minival)</td><td>3B</td><td>49.4</td><td>52.3</td><td>54.3</td><td>57.6</td><td>56.2</td><td>52.9</td><td>47.2</td></tr><tr><td>10B</td><td>57.8</td><td>60.5</td><td>61.3</td><td>60.8</td><td>58.7</td><td>55.6</td><td>44.1</td></tr><tr><td>28B</td><td>64.6</td><td>64.4</td><td>65.4</td><td>63.8</td><td>60.6</td><td>56.8</td><td>46.4</td></tr><tr><td rowspan="3">RSVQA-hr (minival)</td><td>3B</td><td>92.8</td><td>93.2</td><td>93.3</td><td>93.0</td><td>93.3</td><td>93.4</td><td>93.3</td></tr><tr><td>10B</td><td>93.3</td><td>93.2</td><td>93.1</td><td>93.0</td><td>93.4</td><td>93.3</td><td>89.4</td></tr><tr><td>28B</td><td>93.1</td><td>93.4</td><td>93.3</td><td>93.3</td><td>93.3</td><td>93.3</td><td>92.9</td></tr><tr><td rowspan="3">RSVQA-lr (minival)</td><td>3B</td><td>90.7</td><td>92.4</td><td>92.7</td><td>93.3</td><td>92.1</td><td>92.2</td><td>92.3</td></tr><tr><td>10B</td><td>92.3</td><td>92.7</td><td>92.0</td><td>91.7</td><td>91.8</td><td>92.8</td><td>92.0</td></tr><tr><td>28B</td><td>91.8</td><td>92.1</td><td>92.4</td><td>92.7</td><td>92.9</td><td>92.9</td><td>92.3</td></tr><tr><td rowspan="3">RefCOCO (testA)</td><td>3B</td><td>73.1</td><td>74.5</td><td>75.3</td><td>75.5</td><td>75.8</td><td>75.8</td><td>74.1</td></tr><tr><td>10B</td><td>76.7</td><td>76.9</td><td>77.1</td><td>77.2</td><td>77.1</td><td>76.1</td><td>71.6</td></tr><tr><td>28B</td><td>76.2</td><td>76.7</td><td>76.8</td><td>76.8</td><td>76.6</td><td>75.5</td><td>71.6</td></tr><tr><td rowspan="3">RefCOCO (testB)</td><td>3B</td><td>68.0</td><td>70.1</td><td>70.8</td><td>71.2</td><td>70.8</td><td>70.9</td><td>69.7</td></tr><tr><td>10B</td><td>73.8</td><td>74.3</td><td>74.3</td><td>74.2</td><td>73.4</td><td>73.4</td><td>68.6</td></tr><tr><td>28B</td><td>73.0</td><td>73.9</td><td>73.8</td><td>72.8</td><td>73.1</td><td>72.0</td><td>68.4</td></tr><tr><td rowspan="3">RefCOCO (val)</td><td>3B</td><td>70.4</td><td>72.1</td><td>73.0</td><td>73.2</td><td>73.3</td><td>73.4</td><td>71.6</td></tr><tr><td>10B</td><td>75.1</td><td>75.6</td><td>75.8</td><td>76.1</td><td>75.6</td><td>74.9</td><td>70.6</td></tr><tr><td>28B</td><td>74.6</td><td>75.0</td><td>75.2</td><td>74.8</td><td>74.6</td><td>74.0</td><td>69.9</td></tr><tr><td rowspan="3">RefCOCO+ (testA)</td><td>3B</td><td>67.6</td><td>70.1</td><td>70.8</td><td>71.8</td><td>72.2</td><td>72.7</td><td>71.0</td></tr><tr><td>10B</td><td>72.9</td><td>73.5</td><td>74.0</td><td>75.0</td><td>74.9</td><td>74.2</td><td>69.0</td></tr><tr><td>28B</td><td>72.7</td><td>73.4</td><td>73.4</td><td>74.0</td><td>74.3</td><td>72.9</td><td>69.3</td></tr><tr><td rowspan="3">RefCOCO+ (testB)</td><td>3B</td><td>55.3</td><td>58.6</td><td>60.5</td><td>62.9</td><td>63.2</td><td>64.6</td><td>63.8</td></tr><tr><td>10B</td><td>66.0</td><td>67.1</td><td>67.3</td><td>68.4</td><td>68.2</td><td>67.9</td><td>62.6</td></tr><tr><td>28B</td><td>65.3</td><td>66.4</td><td>67.1</td><td>67.5</td><td>67.8</td><td>67.0</td><td>62.7</td></tr><tr><td rowspan="3">RefCOCO+ (val)</td><td>3B</td><td>61.3</td><td>64.2</td><td>65.8</td><td>67.0</td><td>67.9</td><td>68.6</td><td>67.5</td></tr><tr><td>10B</td><td>69.8</td><td>70.8</td><td>71.1</td><td>72.0</td><td>71.8</td><td>71.3</td><td>66.5</td></tr><tr><td>28B</td><td>69.0</td><td>70.0</td><td>70.4</td><td>70.8</td><td>71.0</td><td>70.4</td><td>65.7</td></tr><tr><td rowspan="3">RefCOCOg (test)</td><td>3B</td><td>65.5</td><td>67.2</td><td>68.4</td><td>68.7</td><td>68.9</td><td>69.0</td><td>67.2</td></tr><tr><td>10B</td><td>70.9</td><td>71.6</td><td>71.6</td><td>71.7</td><td>71.3</td><td>70.4</td><td>65.2</td></tr><tr><td>28B</td><td>69.9</td><td>70.5</td><td>70.8</td><td>70.7</td><td>70.6</td><td>69.7</td><td>64.9</td></tr><tr><td rowspan="3">RefCOCOg (val)</td><td>3B</td><td>65.2</td><td>67.0</td><td>67.8</td><td>68.0</td><td>68.0</td><td>68.2</td><td>66.1</td></tr><tr><td>10B</td><td>70.8</td><td>71.4</td><td>71.4</td><td>71.4</td><td>71.0</td><td>70.0</td><td>64.9</td></tr><tr><td>28B</td><td>69.9</td><td>70.4</td><td>70.2</td><td>70.2</td><td>70.1</td><td>69.2</td><td>64.0</td></tr><tr><td rowspan="3">ST-VQA (val)</td><td>3B</td><td>56.1</td><td>58.8</td><td>60.4</td><td>61.5</td><td>62.3</td><td>61.2</td><td>57.0</td></tr><tr><td>10B</td><td>60.9</td><td>62.9</td><td>63.8</td><td>64.0</td><td>63.9</td><td>61.2</td><td>54.8</td></tr><tr><td>28B</td><td>63.0</td><td>64.4</td><td>65.2</td><td>65.5</td><td>64.3</td><td>62.6</td><td>55.7</td></tr></table>

Continued on next page

Table 14 | Sweep of learning rates on the various tasks and model sizes at $224px^{2}$ resolution. Although we report numbers in all metrics, learning rate selection was done based on the validation split and not on the zero-shot numbers.

<table><tr><td>Task</td><td>Model</td><td>3e-7</td><td>6e-7</td><td>1e-6</td><td>3e-6</td><td>6e-6</td><td>1e-5</td><td>3e-5</td></tr><tr><td rowspan="3">SciCap (minival)</td><td>3B</td><td>55.2</td><td>67.4</td><td>76.9</td><td>109.4</td><td>130.3</td><td>138.8</td><td>148.1</td></tr><tr><td>10B</td><td>78.6</td><td>92.5</td><td>106.2</td><td>128.1</td><td>136.9</td><td>143.2</td><td>143.8</td></tr><tr><td>28B</td><td>80.3</td><td>94.7</td><td>104.0</td><td>125.9</td><td>136.2</td><td>140.1</td><td>141.7</td></tr><tr><td rowspan="3">ScienceQA (minival)</td><td>3B</td><td>87.7</td><td>92.1</td><td>94.5</td><td>95.1</td><td>95.2</td><td>94.3</td><td>91.4</td></tr><tr><td>10B</td><td>96.9</td><td>97.1</td><td>97.6</td><td>97.6</td><td>97.1</td><td>96.2</td><td>93.7</td></tr><tr><td>28B</td><td>96.8</td><td>97.1</td><td>97.4</td><td>97.2</td><td>96.8</td><td>96.1</td><td>94.2</td></tr><tr><td rowspan="3">Screen2Words (minival)</td><td>3B</td><td>95.1</td><td>104.2</td><td>109.0</td><td>109.3</td><td>113.2</td><td>112.5</td><td>110.1</td></tr><tr><td>10B</td><td>110.9</td><td>115.4</td><td>118.2</td><td>118.1</td><td>114.7</td><td>113.0</td><td>110.0</td></tr><tr><td>28B</td><td>113.0</td><td>119.5</td><td>120.4</td><td>118.8</td><td>116.2</td><td>114.2</td><td>106.3</td></tr><tr><td rowspan="3">TallyQA (complex)</td><td>3B</td><td>66.6</td><td>67.8</td><td>68.6</td><td>70.0</td><td>70.0</td><td>70.5</td><td>66.7</td></tr><tr><td>10B</td><td>72.0</td><td>72.5</td><td>73.4</td><td>73.5</td><td>72.7</td><td>72.0</td><td>65.8</td></tr><tr><td>28B</td><td>73.1</td><td>73.5</td><td>73.9</td><td>74.8</td><td>73.8</td><td>73.0</td><td>68.1</td></tr><tr><td rowspan="3">TallyQA (simple)</td><td>3B</td><td>80.4</td><td>81.1</td><td>81.3</td><td>81.8</td><td>81.9</td><td>81.5</td><td>79.1</td></tr><tr><td>10B</td><td>83.0</td><td>83.3</td><td>83.1</td><td>83.2</td><td>82.7</td><td>82.1</td><td>79.1</td></tr><tr><td>28B</td><td>82.9</td><td>83.3</td><td>83.3</td><td>83.5</td><td>83.0</td><td>82.2</td><td>79.7</td></tr><tr><td rowspan="3">TextCaps (minival)</td><td>3B</td><td>122.8</td><td>131.9</td><td>136.5</td><td>136.2</td><td>133.6</td><td>132.8</td><td>126.0</td></tr><tr><td>10B</td><td>140.3</td><td>145.3</td><td>145.4</td><td>145.4</td><td>144.2</td><td>141.0</td><td>125.8</td></tr><tr><td>28B</td><td>150.9</td><td>149.0</td><td>150.2</td><td>145.5</td><td>144.0</td><td>142.1</td><td>126.2</td></tr><tr><td rowspan="3">TextVQA (val)</td><td>3B</td><td>57.6</td><td>58.7</td><td>59.3</td><td>59.6</td><td>59.4</td><td>58.0</td><td>51.1</td></tr><tr><td>10B</td><td>63.4</td><td>64.1</td><td>63.9</td><td>63.2</td><td>61.6</td><td>58.1</td><td>48.3</td></tr><tr><td>28B</td><td>64.5</td><td>64.7</td><td>65.3</td><td>64.8</td><td>63.3</td><td>59.3</td><td>49.9</td></tr><tr><td rowspan="2">VATEX (minival)</td><td>3B</td><td>84.4</td><td>87.2</td><td>89.8</td><td>90.7</td><td>90.2</td><td>90.2</td><td>86.3</td></tr><tr><td>10B</td><td>91.4</td><td>93.2</td><td>93.4</td><td>93.7</td><td>90.4</td><td>89.9</td><td>84.5</td></tr><tr><td rowspan="3"></td><td>3B</td><td>80.9</td><td>81.5</td><td>82.1</td><td>82.7</td><td>82.4</td><td>81.9</td><td>79.6</td></tr><tr><td>10B</td><td>83.8</td><td>84.1</td><td>84.3</td><td>83.7</td><td>83.1</td><td>82.0</td><td>79.4</td></tr><tr><td>28B</td><td>83.8</td><td>84.1</td><td>84.1</td><td>83.8</td><td>82.8</td><td>82.0</td><td>79.7</td></tr><tr><td rowspan="3">VizWizVQA (val)</td><td>3B</td><td>72.5</td><td>74.2</td><td>74.8</td><td>76.4</td><td>76.6</td><td>76.7</td><td>74.0</td></tr><tr><td>10B</td><td>76.1</td><td>77.1</td><td>77.8</td><td>78.0</td><td>77.3</td><td>77.2</td><td>73.3</td></tr><tr><td>28B</td><td>76.3</td><td>77.6</td><td>78.2</td><td>78.8</td><td>77.8</td><td>76.7</td><td>72.5</td></tr><tr><td rowspan="3">WidgetCap (minival)</td><td>3B</td><td>137.0</td><td>141.9</td><td>141.8</td><td>142.3</td><td>141.7</td><td>140.6</td><td>129.7</td></tr><tr><td>10B</td><td>146.3</td><td>148.4</td><td>150.9</td><td>148.2</td><td>144.5</td><td>140.8</td><td>133.3</td></tr><tr><td>28B</td><td>144.0</td><td>147.6</td><td>145.9</td><td>147.0</td><td>144.1</td><td>143.0</td><td>133.0</td></tr><tr><td rowspan="3">XM3600 (avg35)</td><td>3B</td><td>44.2</td><td>43.9</td><td>43.7</td><td>42.7</td><td>41.7</td><td>40.8</td><td>37.8</td></tr><tr><td>10B</td><td>45.0</td><td>44.5</td><td>43.9</td><td>42.1</td><td>40.7</td><td>39.3</td><td>36.8</td></tr><tr><td>28B</td><td>45.2</td><td>44.6</td><td>44.0</td><td>42.3</td><td>41.1</td><td>39.1</td><td>35.8</td></tr><tr><td rowspan="3"></td><td>3B</td><td>83.7</td><td>83.1</td><td>82.2</td><td>79.1</td><td>78.3</td><td>76.9</td><td>70.9</td></tr><tr><td>10B</td><td>82.5</td><td>80.6</td><td>78.6</td><td>75.0</td><td>73.0</td><td>72.0</td><td>69.9</td></tr><tr><td>28B</td><td>80.9</td><td>79.8</td><td>79.4</td><td>76.4</td><td>73.6</td><td>71.3</td><td>66.1</td></tr><tr><td rowspan="3">xGQA (avg7)</td><td>3B</td><td>51.7</td><td>54.0</td><td>55.3</td><td>58.0</td><td>58.7</td><td>57.8</td><td>49.1</td></tr><tr><td>10B</td><td>58.5</td><td>60.5</td><td>61.4</td><td>61.3</td><td>61.8</td><td>60.2</td><td>38.0</td></tr><tr><td>28B</td><td>58.8</td><td>59.2</td><td>60.8</td><td>62.3</td><td>61.9</td><td>61.7</td><td>49.4</td></tr></table>

<table><tr><td rowspan="2">Task</td><td colspan="2"> $224px^2$ </td><td colspan="2"> $448px^2$ </td></tr><tr><td>PG1</td><td>PG2</td><td>PG1</td><td>PG2</td></tr><tr><td>AI2D</td><td>72.1</td><td>74.7 (+2.6)</td><td>73.3</td><td>76.0 (+2.7)</td></tr><tr><td>AOKVQA-DA (val)</td><td>61.1</td><td>64.2 (+3.1)</td><td>65.7</td><td>67.9 (+2.2)</td></tr><tr><td>AOKVQA-MC (val)</td><td>78.5</td><td>79.7 (+1.2)</td><td>80.3</td><td>82.5 (+2.2)</td></tr><tr><td>ActivityNet-CAP</td><td>34.6</td><td>34.2 (-0.4)</td><td>-</td><td>-</td></tr><tr><td>ActivityNet-QA</td><td>50.8</td><td>51.3 (+0.5)</td><td>-</td><td>-</td></tr><tr><td>COCO-35L (avg34)</td><td>113.7</td><td>113.9 (+0.2)</td><td>115.8</td><td>115.8 (+0.0)</td></tr><tr><td>COCO-35L (en)</td><td>139.2</td><td>138.4 (-0.8)</td><td>141.2</td><td>140.4 (-0.8)</td></tr><tr><td>COCOcap</td><td>141.9</td><td>141.3 (-0.6)</td><td>144.6</td><td>143.4 (-1.2)</td></tr><tr><td>ChartQA (aug)</td><td>74.2</td><td>74.4 (+0.2)</td><td>88.5</td><td>89.2 (+0.7)</td></tr><tr><td>ChartQA (human)</td><td>40.0</td><td>42.0 (+2.0)</td><td>54.2</td><td>54.0 (-0.2)</td></tr><tr><td>CountBenchQA</td><td>81.9</td><td>81.0 (-0.9)</td><td>83.1</td><td>82.0 (-1.1)</td></tr><tr><td>DocVQA (val)</td><td>37.8</td><td>39.9 (+2.1)</td><td>74.1</td><td>73.6 (-0.5)</td></tr><tr><td>GQA</td><td>65.6</td><td>66.2 (+0.6)</td><td>67.0</td><td>68.1 (+1.1)</td></tr><tr><td>InfoVQA (val)</td><td>25.5</td><td>25.2 (-0.3)</td><td>37.0</td><td>37.5 (+0.5)</td></tr><tr><td>MARVL (avg5)</td><td>80.6</td><td>83.5 (+2.9)</td><td>76.8</td><td>82.7 (+5.9)</td></tr><tr><td>MSRVTT-CAP</td><td>70.5</td><td>68.5 (-2.0)</td><td>-</td><td>-</td></tr><tr><td>MSRVTT-QA</td><td>50.1</td><td>50.5 (+0.4)</td><td>-</td><td>-</td></tr><tr><td>MSVD-QA</td><td>60.2</td><td>61.1 (+0.9)</td><td>-</td><td>-</td></tr><tr><td>NLVR2</td><td>90.0</td><td>91.4 (+1.4)</td><td>88.9</td><td>91.6 (+2.7)</td></tr><tr><td>NoCaps</td><td>121.7</td><td>123.1 (+1.4)</td><td>123.6</td><td>123.5 (-0.1)</td></tr><tr><td>OCR-VQA</td><td>72.3</td><td>73.4 (+1.1)</td><td>74.6</td><td>75.7 (+1.1)</td></tr><tr><td>OKVQA</td><td>63.5</td><td>64.2 (+0.7)</td><td>63.2</td><td>64.1 (+0.9)</td></tr><tr><td>RSVQA-hr (test)</td><td>92.6</td><td>92.7 (+0.1)</td><td>92.8</td><td>92.8 (+0.0)</td></tr><tr><td>RSVQA-hr (test2)</td><td>90.6</td><td>90.9 (+0.3)</td><td>90.5</td><td>90.7 (+0.2)</td></tr><tr><td>RSVQA-lr</td><td>92.6</td><td>93.0 (+0.4)</td><td>93.1</td><td>92.7 (-0.4)</td></tr><tr><td>RefCOCO (testA)</td><td>75.7</td><td>75.7 (+0.0)</td><td>77.9</td><td>78.6 (+0.7)</td></tr><tr><td>RefCOCO (testB)</td><td>70.7</td><td>71.0 (+0.3)</td><td>72.4</td><td>73.5 (+1.1)</td></tr><tr><td>RefCOCO (val)</td><td>73.4</td><td>73.4 (+0.0)</td><td>75.6</td><td>76.3 (+0.7)</td></tr><tr><td>RefCOCO+ (testA)</td><td>71.9</td><td>72.7 (+0.8)</td><td>74.2</td><td>76.1 (+1.9)</td></tr><tr><td>RefCOCO+ (testB)</td><td>64.5</td><td>64.2 (-0.3)</td><td>64.5</td><td>67.0 (+2.5)</td></tr><tr><td>RefCOCO+ (val)</td><td>68.3</td><td>68.6 (+0.3)</td><td>69.8</td><td>72.1 (+2.3)</td></tr><tr><td>RefCOCOg (test)</td><td>68.2</td><td>69.0 (+0.8)</td><td>71.0</td><td>72.7 (+1.7)</td></tr><tr><td>RefCOCOg (val)</td><td>67.7</td><td>68.3 (+0.6)</td><td>70.1</td><td>72.3 (+2.2)</td></tr><tr><td>ST-VQA (val)</td><td>61.6</td><td>61.9 (+0.3)</td><td>79.7</td><td>80.5 (+0.8)</td></tr><tr><td>SciCap</td><td>162.3</td><td>165.1 (+2.8)</td><td>181.5</td><td>183.3 (+1.8)</td></tr><tr><td>ScienceQA</td><td>95.4</td><td>96.1 (+0.7)</td><td>95.9</td><td>96.2 (+0.3)</td></tr><tr><td>Screen2Words</td><td>117.6</td><td>113.3 (-4.3)</td><td>119.6</td><td>114.0 (-5.6)</td></tr><tr><td>TallyQA (complex)</td><td>69.6</td><td>70.3 (+0.7)</td><td>72.3</td><td>73.6 (+1.3)</td></tr><tr><td>TallyQA (simple)</td><td>81.7</td><td>81.8 (+0.1)</td><td>84.9</td><td>85.3 (+0.4)</td></tr><tr><td>TextCaps</td><td>127.5</td><td>127.5 (+0.0)</td><td>153.9</td><td>152.1 (-1.8)</td></tr><tr><td>TextVQA (val)</td><td>59.0</td><td>59.6 (+0.6)</td><td>74.6</td><td>75.2 (+0.6)</td></tr><tr><td>VATEX</td><td>79.7</td><td>80.8 (+1.1)</td><td>-</td><td>-</td></tr><tr><td>VQAv2 (minival)</td><td>82.1</td><td>83.0 (+0.9)</td><td>84.6</td><td>84.8 (+0.2)</td></tr><tr><td>VizWizVQA (val)</td><td>73.7</td><td>76.4 (+2.7)</td><td>75.5</td><td>77.5 (+2.0)</td></tr><tr><td>WidgetCap</td><td>136.1</td><td>138.1 (+2.0)</td><td>148.4</td><td>151.4 (+3.0)</td></tr><tr><td>XM3600 (avg35)</td><td>41.9</td><td>42.8 (+0.9)</td><td>42.4</td><td>43.2 (+0.8)</td></tr><tr><td>XM3600 (en)</td><td>78.0</td><td>79.8 (+1.8)</td><td>80.0</td><td>80.3 (+0.3)</td></tr><tr><td>xGQA (avg7)</td><td>57.3</td><td>58.6 (+1.3)</td><td>57.9</td><td>60.4 (+2.5)</td></tr></table>

Table 15 | Comparison of PaliGemma 3B and PaliGemma 2 3B at $224px^{2}$ and $448px^{2}$ resolutions. PG1 and PG2 refer to PaliGemma [9] and PaliGemma 2, respectively.
