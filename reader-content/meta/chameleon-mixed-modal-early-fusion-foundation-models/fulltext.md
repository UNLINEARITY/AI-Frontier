---
id: meta:chameleon-mixed-modal-early-fusion-foundation-models
title: Chameleon: Mixed-Modal Early-Fusion Foundation Models
source_url: https://arxiv.org/abs/2405.09818v2
source_sha256: a937480c856ba915e93de1419b37c5572cf8e52f6490ce6a05d8aeff389b0d18
arxiv_id: 2405.09818
arxiv_version: v2
arxiv_eprint_sha256: 52d9759f98fa9089eaf52e35cf37d7cd398349ff8193a98275a4bc95a3167738
arxiv_main_tex: paper.tex
---
# Chameleon: Mixed-Modal Early-Fusion Foundation Models

Chameleon Team

May 17, 2024

# 1 Introduction

Recent multimodal foundation models are very widely adopted but still model different modalities separately, often using modality specific encoders or decoders. This can limit their ability to integrate information across modalities and generate multimodal documents that can contain arbitrary sequences of images and text. In this paper, we present `Chameleon`, a family of mixed-modal foundation models capable of generating and reasoning with mixed sequences of arbitrarily interleaved textual and image content (Figures 2-9). This allows for full multimodal document modeling, which is a direct generalization of standard multimodal tasks such as image generation, understanding and reasoning over images, and text-only LLMs. `Chameleon` is instead designed to be mixed-modal from inception and uses a uniform architecture trained from scratch in an end-to-end fashion on an interleaved mixture of all modalities, i.e., images, text, and code.

Our unified approach uses fully token-based representations for both image and textual modalities (Figure 1). By quantizing images into discrete tokens, analogous to words in text, we can apply the same transformer architecture to sequences of both image and text tokens, without the need for separate image/text encoders \[4, 35, 30\] or domain-specific decoders \[46, 26, 7\]. This early-fusion approach, where all modalities are projected into a shared representational space from the start, allows for seamless reasoning and generation across modalities. However, it also presents significant technical challenges, particularly in terms of optimization stability and scaling.

We address these challenges through a combination of architectural innovations and training techniques. We introduce novel modifications to the transformer architecture, such as query-key normalization and revised placement of layer norms, which we find to be crucial for stable training in the mixed-modal setting (Section 2.3). We further show how to adapt the supervised finetuning approaches used for text-only LLMs to the mixed-modal setting, enabling strong alignment at scale (Section 3). Using these techniques, we successfully train `Chameleon``-34B` on 5x the number of tokens as Llama-2 – enabling new mixed-modal applications while still matching or even outperforming existing LLMs on unimodal benchmarks.

![](images/9ec0fd640ba3708bf97ab97f68cb19897e06363f2d159904ebf6b50dda3aaeb3.webp)

Figure 1: `Chameleon` represents all modalities — images, text, and code, as discrete tokens and uses a uniform transformer-based architecture that is trained from scratch in an end-to-end fashion on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>∼</mo><annotation encoding="application/x-tex">\sim</annotation></semantics></math>10T tokens of interleaved mixed-modal data. As a result, `Chameleon` can both reason over, as well as generate, arbitrary mixed-modal documents. Text tokens are represented in green and image tokens are represented in blue.

Extensive evaluations demonstrate that `Chameleon` is a broadly capable model on a diverse set of tasks. On visual question answering and image captioning benchmarks, `Chameleon``-34B` achieves state-of-the-art performance, outperforming models like Flamingo, IDEFICS and Llava-1.5 (Section 5.2). At the same time, it maintains competitive performance on text-only benchmarks, matching models like Mixtral 8x7B and Gemini-Pro on commonsense reasoning and reading comprehension tasks (Section 5.1). But perhaps most impressively, `Chameleon` unlocks entirely new capabilities in terms of mixed-modal reasoning and generation.

As using only static, public benchmarks to evaluate model performance could be limited \[51\], we also conduct a carefully designed human evaluation experiment by measuring the quality of mixed-modal long form responses to open-ended prompts. `Chameleon``-34B` substantially outperforms strong baselines like Gemini-Pro and GPT-4V (Section 4), achieving a 60.4% preference rate against Gemini-Pro and a 51.6% preference rate against GPT-4V in pairwise comparisons.

In summary, we present the following contributions:

- We present `Chameleon`, a family of early-fusion token-based mixed-modal models capable of reasoning over and generating interleaved image-text documents, setting a new bar for open multimodal foundation models.

- We introduce architectural innovations and training techniques that enable the stable and scalable training of early-fusion token-based models, addressing key challenges in mixed-modal learning.

- Through extensive evaluations, we demonstrate state-of-the-art performance across a diverse set of vision-language benchmarks, while maintaining competitive performance on text-only tasks, and high quality image generation, all in the same model.

- We conduct the first large-scale human evaluation on open-ended mixed-modal reasoning and generation, demonstrating the unique capabilities of `Chameleon` in this new setting.

![](images/35b00b123612aab09d21426dc3222bea21eb41b6a73c54e0d6aa6cbabf0aafa0.webp)

Figure 2: Sample interleaved image and text generation from Chameleon. The corresponding images are generated in locations marked by <span>**&lt;img&gt;**</span>.

`Chameleon` represents a significant step towards realizing the vision of unified foundation models capable of flexibly reasoning over and generating multimodal content.

# 2 Pre-Training

`Chameleon` represents images, in addition to text, as a series of discrete tokens and takes advantage of the scaling properties of auto-regressive Transformers \[45, 1, 2, 64\]. We present any ordering of images and text during training ranging from text-only, to single text/image pairs to full interleaved text-image documents.

![](images/fefa33af62fa05f1e2ac338d291e813032793f9e1267263e3e92f59d22f1f18d.webp)

Figure 4: Sample generation from Chameleon.

## 2.1 Tokenization

#### **Image Tokenization**

We train a new image tokenizer based on Gafni et al. \[16\], which encodes a $512\times512$ image into $1024$ discrete tokens from a codebook of size $8192$. For training this tokenizer, we use only licensed images. Given the importance of generating human faces, we up-sample the percentage of images with faces during pre-training by 2 times. A core weakness of our tokenizer is in reconstructing images with a large amount of text, therefore upper bounding the capability of our models, when it comes to heavy OCR-related tasks.

#### **Tokenizer**

We train a new BPE tokenizer \[54\] over a subset of the training data outlined below with a vocabulary size of 65,536, which includes the 8192 image codebook tokens, using the `sentencepiece` library \[29\].

## 2.2 Pre-Training Data

We delineate the pre-training stage into two separate stages. The first stage takes up the first 80% of training while the second stage takes the last 20%. For all *Text-To-Image* pairs we rotate so that 50% of the time the image comes before the text (i.e., captioning).

![](images/421ad8e966bdd36c995895c6372d7375cd17fe46975381b913a2b1daa121cc05.webp)

Figure 9: Sample `Chameleon` outputs.

### 2.2.1 First Stage

In the first stage we use a data mixture consisting of the following very large scale completely unsupervised datasets.

#### **Text-Only:** 

We use a variety of textual datasets, including a combination of the pre-training data used to train LLaMa-2 \[60\] and CodeLLaMa \[47\] for a total of **2.9 trillion** text-only tokens.

#### **Text-Image:** 

The text-image data for pre-training is a combination of publicly available data sources and licensed data. The images are then resized and center cropped into $512\times512$ images for tokenization. In total, we include 1.4 billion text-image pairs, which produces **1.5 trillion** text-image tokens.

#### **Text/Image Interleaved:** 

We procure data from publicly available web sources, not including data from Meta’s products or services, for a total of **400 billion** tokens of interleaved text and image data similar to Laurenet al. \[30\]. We apply the same filtering for images, as was applied in **Text-To-Image**.

### 2.2.2 Second Stage

In the second stage, we lower the weight of the first stage data by 50% and mix in higher quality datasets while maintaining a similar proportion of image text tokens.

We additionally include a filtered subset of the train sets from a large collection of instruction tuning sets.

## 2.3 Stability

It was challenging to maintain stable training when scaling the `Chameleon` models above 8B parameters and 1T tokens, with instabilities often only arising very late in training. We adopted to following recipe for architecture and optimization to achieve stability.

#### **Architecture**

Our architecture largely follows LLaMa-2 \[60\]. For normalization, we continue to use RMSNorm \[66\]; we use the SwiGLU \[56\] activation function and rotary positional embeddings (RoPE) \[59\].

We found that the standard LLaMa architecture showed complex divergences due to slow norm growth in the mid-to-late stages of training. We narrowed down the cause of the divergence to the softmax operation being problematic when training with multiple modalities of significantly varying entropy due to the translation invariant property of softmax (i.e., $softmax(z) = softmax(z + c)$). Because we share all weights of the model across modalities, each modality will try to “compete” with the other by increasing its norms slightly; while not problematic at the beginning of training, it manifests in divergences once we get outside the effective representation range of bf16 (In Figure 16, we show that ablations without image generation did not diverge). In a unimodal setting, this problem has also been named the logit drift problem \[63\]. In Figure 10, we plot the norms of the output of the last transformer layer as training progresses and we find that although training divergences can manifest after as much as even 20-30% of training progress, monitoring uncontrolled growth of output norms is strongly correlated with predicting future loss divergence.

![](images/7c4217813801a41a10fc720aaa90fb0ae4ab5404d73d1badfce6b807c42ffe87.webp)

Figure 10a: Uncontrolled growth of output norms is a strong indicator of future training divergence.

![](images/2ace3f5197717319db1af272f0c41160a14529967db47be4b9f0fc05402f1c95.webp)

Figure 11b: An ablation with `Chameleon`-7B with and without `QK-Norm`.

![](images/650d900465a0416741b5ef78fd8a2a86c6040a9fac04503e2087018892cabf77.webp)

Figure 12c: An ablation with `Chameleon`-7B with and without `dropout`.

Figure 13: Output norm and training loss curves for `Chameleon` models under various settings.

The softmax operation appears in two places in transformers: the core attention mechanism and the softmax over the logits. As inspired by Dehghani et al. \[15\] and Wortsman et al. \[63\], we first deviate from the Llama architecture by using query-key normalization (QK-Norm). QK-Norm directly controls the norm growth of input to the softmax by applying layer norm to the query and key vectors within the attention. In Figure 11, we show training loss curves for `Chameleon``-7B` with and without QK-Norm, and the latter diverges after approximately 20% of a training epoch.

![](images/621a7168fe0c4e29eea36635945be673951f5144198330433cfa27e9ebd66f2e.webp)

Figure 15b: Training Curves for 600k steps for `Chameleon``-7B` and `Chameleon``-34B` over Mixed-Modal Data.

![](images/7050dcd3d24bc45182634ea5c1a68780a4f4f8948ceaede9e8aad0fd0d28f3ab.webp)

Figure 16c: Training loss curve with image generation disabled does not suffer from instability issues.

![](images/7aad4e5108fd622be4d4e00aa50e9223c384b0eb0afe751e5d2396ca5b1e30f0.webp)

Figure 17d: For `Chameleon``-34B`, using `dropout` does not fix divergences, both with and without norm-reordering.

Figure 18: Training loss curves for `Chameleon` models under various settings.

We found that to stabilize `Chameleon``-7B` by controlling norm growth, it was necessary to introduce dropout after the attention and feed-forward layers, in addition to QK-norm (see Figure 12). However, this recipe was not enough to stabilitize, `Chameleon``-34B`, which required an additional re-ordering of the norms. Specifically, we use the strategy of normalization proposed in Liu et al. et al. \[36, 37\], within the transformer block. The benefit of the Swin transformer normalization strategy is that it bounds the norm growth of the feedforward block, which can become additionally problematic given the multiplicate nature of the SwiGLU activation function. If $h$ represents the hidden vector at time-step $t$ after self-attention is applied to input $x$, $$\begin{align*}
    \textbf{Chameleon-34B:} \quad & h = x + \text{attention\_norm}(\text{attention}(x)) \\
                         & \text{output} = h + \text{ffn\_norm}(\text{feed\_forward}(h)) \\
    \textbf{Llama2:} \quad & h = x + \text{attention}(\text{attention\_norm}(x)) \\
                           & \text{output} = h + \text{feed\_forward}(\text{ffn\_norm}(h))
\end{align*}$$ There was no difference in perplexity when training a model from scratch with and without the normalization re-ordering until the divergence of the LLaMa-2 parameterization. Additionally, we found that this type of normalization did not work well in combination with dropout and therefore, we train `Chameleon``-34B` without dropout (Figure 17). Furthermore, we retroactively found that `Chameleon``-7B` can also be stably trained without dropout, when using norm-reordering, but QK-norm is essential in both cases. We plot training curves for the first 600k steps for both `Chameleon``-7B` and `Chameleon``-34B` in Figure 15. We note that similar attempts at stabilizing multi-modal trainings were concurrently discovered in \[39\].

#### **Optimization**

Our training process uses the AdamW optimizer \[38\], with $\beta_1$ set to 0.9 and $\beta_2$ to 0.95, with an $\epsilon=10^{-5}$. We use a linear warm-up of 4000 steps with an exponential decay schedule of the learning rate to 0. Additionally, we apply a weight decay of 0.1 and global gradient clipping at a threshold of 1.0. We use a dropout of 0.1 \[58\] for `Chameleon``-7B` for training stability, but not for `Chameleon``-34B` (see Figure 12 and 17).

The application of QK-Norm while helping the inner softmaxes within the Transformer does not solve the problem of logit shift in the final softmax. Following Chowdhery et al. et al. \[11, 63\], we apply `z-loss` regularization. Specifically, we regularize the partition function $Z$ of the softmax function $\sigma(x)_i = \frac{e^{x_i}}{Z}$ where $Z = \sum_{i} e^{x_i}$ by adding $10^{-5} \log^2 Z$ to our loss function.

For `Chameleon`-7B it was important to use both dropout and `z-loss` to achieve stability, while `Chameleon`-34B only required `z-loss` (Figure 17).

`Chameleon``-7B` was trained with a global batch size of $2^{23}$ ($\sim8$M) tokens and `Chameleon``-34B` was trained with a global batch size of $3 \times 2^{22}$ ($\sim12$M) tokens. We do 2.1 epochs over our full training dataset for a total of 9.2 trillion tokens seen during training. We show the first 600k steps of training (55% for `Chameleon``-7B` and 80% for `Chameleon``-34B`) in Figure 15.

| Model | Params | Context Length | GQA | Tokens | LR | Epochs | Dropout | Zloss | Qknorm |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| LLaMa-1 | 7B | 2k |  | 1.0T | $3.0 \times 10^{-4}$ | 1.0 | 0.0 | 0.0 |  |
|  | 33B | 2k |  | 1.4T | $1.5 \times 10^{-4}$ | 1.0 | 0.0 | 0.0 |  |
| LLaMa-2 | 7B | 4k |  | 2.0T | $3.0 \times 10^{-4}$ | 1.0 | 0.0 | 0.0 |  |
|  | 34B | 4k |  | 2.0T | $1.5 \times 10^{-4}$ | 1.0 | 0.0 | 0.0 |  |
| `Chameleon` | 7B | 4k |  | 4.4T | $1.0 \times 10^{-4}$ | 2.1 | 0.1 | $10^{-5}$ |  |
|  | 34B | 4k |  | 4.4T | $1.0 \times 10^{-4}$ | 2.1 | 0.0 | $10^{-5}$ |  |

Table 1: Summary of core architecture and optimization decisions made in `Chameleon` in contrast to LLaMa-1 and LLaMa-2.

#### **Pre-Training Hardware**

Our model pretraining was conducted on Meta’s Research Super Cluster (RSC) \[31\], and our alignment was done on other internal research clusters. NVIDIA A100 80 GB GPUs power both environments. The primary distinction is the interconnect technology: RSC employs NVIDIA Quantum InfiniBand, whereas our research cluster utilizes Elastic Fabric. We report our GPU usage for pre-training in Table 2.

| `Chameleon` | Concurrent GPUs | GPU Hours |
|:------------|----------------:|----------:|
| 7B          |            1024 |    856481 |
| 34B         |            3072 |   4282407 |

Table 2: `Chameleon` Model Pre-Training Resource Usage

## 2.4 Inference

To support alignment and evaluation, both automated and human, and to demonstrate the application-readiness of our approach, we augment the inference strategy with respect to interleaved generation to improve throughput and reduce latency.

Autoregressive, mixed-modal generation introduces unique performance-related challenges at inference time. These include:

- **Data-dependencies per-step** — given that our decoding formulation changes depending on whether the model is generating images or text at a particular step, tokens must be inspected at each step (i.e. copied from the GPU to the CPU in a blocking fashion) to guide control flow.

- **Masking for modality-constrained generation** — to facilitate exclusive generation for a particular modality (e.g. image-only generation), tokens that do not fall in a particular modality space must be masked and ignored when de-tokenizing.

- **Fixed-sized text units** — unlike text-only generation, which is inherently variable-length, token-based image generation produces fixed-size blocks of tokens corresponding to an image.

Given these unique challenges, we built a standalone inference pipeline based on PyTorch \[43\] supported with GPU kernels from `xformers` \[32\]. Our inference implementation supports streaming for both text and images. When generating in a streaming fashion, token-dependent conditional logic is needed at each generation step. Without streaming, however, blocks of image tokens can be generated in a fused fashion without conditional computation. In all cases, token masking removes branching on the GPU. Even in the non-streaming setting, however, while generating text, each output token must be inspected for image-start tokens to condition image-specific decoding augmentations.

# 3 Alignment

We follow recent work in using a light weight alignment stage based on supervised fine tuning on carefully curated high quality datasets \[67\]. We include a range of different types of data, targeting both exposing model capabilities and improving safety.

## 3.1 Data

We separate our supervised fine-tuning (SFT) dataset into the following categories: `Text`, `Code`, `Visual Chat`, `Image Generation`, `Interleaved Text/Image Generation`, and `Safety`. We include examples from each category from the `Chameleon``-SFT` dataset in Figure 24.

Figure 19a: Text

Figure 20b: Code

Figure 21c: Image Generation

Figure 22d: Visual Chat

Figure 23e: Interleaved Text/Image Generation

Figure 24: Example alignment data for different categories.

We inherit the `Text` SFT dataset from LLaMa-2 \[60\] and the `Code` SFT from CodeLLaMa \[47\]. For the `Image Generation` SFT dataset, we curate highly aesthetic images by applying and filtering each image in our licensed data, with an aesthetic classifier from Schuhmann et al. \[52\]. We first select images rated as at least six from the aesthetic classifier and then select the top 64K images closest in size and aspect ratio to $512\times512$ (the native resolution of our image tokenizer).

For both `Visual Chat` and `Interleaved Text/Image Generation` SFT data, we focused on very high-quality data collection using third-party vendors following a similar strategy recommended by Touvron et al. et al. \[60, 67\]. We do not include any Meta user data. We present our dataset’s statistics in Table 3.

#### **Safety Data**

We include a collection of prompts that can potentially provoke the model to produce unsafe content, and match them with a refusal response (e.g. “I can’t help with that.”). These prompts cover a wide variety of sensitive topics, such as violence, controlled substances, privacy, and sexual content. Our collection of safety tuning data includes examples from LLaMa-2-Chat \[60\], synthetic text-based examples generated with Rainbow Teaming \[49\], image generation prompts manually selected from Pick-A-Pic \[27\] for safety testing, examples for cyber security safety \[47\], as well as mixed-modal prompts collected internally through manual annotation and automatic expansion \[21\]. Collecting mixed-modal prompts is of particular importance, since it addresses potential multi-modal attack vectors, which are outside the distribution of text-only and text-to-image safety tuning datasets.

|  | **Category** | **\# of Samples** | **\# of Tokens** | **\# of Images** |
|:---|:---|---:|---:|---:|
| `Chameleon``-SFT` | `Text` | 1.6M | 940.0M | \- |
|  | `Code` | 14.1K | 1.1M | \- |
|  | `Visual Chat` | 15.6K | 19.4M | 16.7K |
|  | `Image Generation` | 64.3K | 68.0M | 64.3K |
|  | `Interleaved Generation` | 16.9K | 35.8M | 30.7K |
|  | `Safety` | 95.3K | 38.6M | 1.6K |

Table 3: Supervised Fine-Tuning Dataset Statistics

## 3.2 Fine-Tuning Strategy

#### **Data Balancing**

We found that balancing modalities within the SFT stage is important for high quality alignment. Specifically during the SFT stage, if there is a severe imbalance between pairings of modalities (or when a specific modality should trigger), the model learns an unconditional prior of generating that modality which can either mute or over exaggerate the generation of a single modality.

#### **Optimization**

Our supervised fine-tuning strategy incorporates a cosine learning rate schedule, starting at an initial rate of 1e-5, combined with a weight decay set at 0.1. We maintain a batch size of 128, accommodating sequences up to 4096 tokens. During fine-tuning, each dataset instance comprises a paired prompt and its corresponding answer. To improve efficiency, we pack as many prompts and answers as possible into each sequence, inserting a distinct token to delineate the end of a prompt and the beginning of an answer. We use an autoregressive training objective, selectively masking the loss for the prompt tokens. This targeted approach allows us to optimize the model exclusively based on the answer tokens, which provides slight gains overall. We also apply a dropout of 0.05. Additionally, we maintain the same zloss that was used during pre-training. During supervised fine-tuning, images in the prompt are resized with border padding to ensure that all the information is available in the image, whereas images in the answer are center-cropped to ensure visually good image generation quality.

![](images/71fae40975c682285c1fc043b614ecafbc223d2192a25d28d74ccd1af0c9bc64.webp)

Figure 25: Task categories and examples of prompts. Image attributions: [53, 3, 61, 57].

# 4 Human Evaluations and Safety Testing

`Chameleon` has significant new mixed modal understanding and generation abilities that cannot be measured with existing benchmarks. In this section, we detail how we conduct human evaluations on large multi-modal language models’ *responses* to a set of diverse *prompts* that regular users may ask daily. We first introduce how we collect the prompts and then describe our baselines and evaluation methods, along with the evaluation results and analysis. A safety study is also included in this section.

## 4.1 Prompts for Evaluation

We work with a third-party crowdsourcing vendor to collect a set of diverse and natural prompts from human annotators. Specifically, we ask annotators to creatively think about what they want a multi-modal model to generate for different real-life scenarios. For example, for the scenario of “imagine you are in a kitchen”, annotators may come up with prompts like “How to cook pasta?” or “How should I design the layout of my island? Show me some examples.” The prompts can be text-only or text with some images, and the expected responses should be mixed-modal, containing both text and images.

After collecting an initial set of prompts, we ask three random annotators to evaluate whether the prompts are clear and whether they expect the responses to contain images. We use a majority vote to filter unclear prompts and prompts that don’t expect mixed-modal responses. In the end, our final evaluation set contains 1,048 prompts: 441 (42.1%) are mixed-modal (i.e., containing both text and images), and the remaining 607 (57.9%) are text-only.

To better understand the tasks users would like a multi-modal AI system to fulfill, we manually examine the prompts and classify them into 12 categories. The description of these task categories[^1], as well as their example prompts, can be found in Figure 25.

## 4.2 Baselines and Evaluations

We compare `Chameleon` 34B with OpenAI GPT-4V and Google Gemini Pro by calling their APIs. While these models can take mixed-modal prompts as input, their responses are text-only. We create additional baselines by augmenting GPT-4V and Gemini responses with images to have even stronger baselines. Specifically, we instruct these models to generate image captions by adding the following sentence at the end of each original input prompt: “If the question requires an image to be generated, then generate an image caption instead and enclose the caption in a pair of $\langle$caption$\rangle$ $\langle/$caption$\rangle$ tags.” We then use OpenAI DALL-E 3 to generate images conditioned on these captions and replace the captions in the original responses with those generated images. We denote the enhanced responses as GPT-4V+ and Gemini+ in this section. Working with the same third-party crowdsourcing vendor, we conduct two types of evaluations to measure the model performance: *absolute* and *relative*.

### 4.2.1 Absolute Evaluation

For absolute evaluations, the output of each model is judged separately by asking three different annotators a set of questions regarding the relevance and quality of the responses. Below, we give detailed results and analysis on the most critical question, *whether the response fulfills the task described in the prompt*.

![](images/edcb3980675bc7c3084941eed527b9b9ec9be2bf74b9f2b007a00f7da7e19fda.webp)

Figure 26a: The prompt task fulfillment rates.

![](images/7213512e5e237c38b441760ddf7c2d0ed2ec9814b153a67489a85171f1fddd83.webp)

Figure 27b: Chameleon vs. the baselines: Gemini+, GPT-4V+, Gemini, GPT-4V.

Figure 28: Performance of `Chameleon` vs baselines, on mixed-modal understanding and generation on a set of diverse and natural prompts from human annotators.

On task fulfillment, we ask annotators whether the response *fulfills*, *partially fulfills*, or *does not fulfill* the task described in the prompt. As shown in Figure 26, much more of `Chameleon`’s responses are considered to have completely fulfilled the tasks: 55.2% for `Chameleon` vs. 37.6% of Gemini+ and 44.7% of GPT-4V+. When judging the original responses of Gemini and GPT-4V, the annotators consider much fewer prompts to be fully fulfilled: Gemini completely fulfills 17.6% of the tasks and GPT-4V 23.1%. We suspect that because all the prompts expect mixed-modal output, the text-only responses from Gemini and GPT-4V might be viewed as only partially completing the tasks by the annotators.

The task fulfillment rates in each category and in each input modality can be found in Section 9. The task categories that `Chameleon` performs well include *Brainstorming*, *Comparison*, and *Hypothetical*, and the categories `Chameleon` needs to improve include *Identification* and *Reasoning*. On the other hand, we don’t see that the model performance differs a lot when comparing mixed-modality and text-only prompts, although `Chameleon` seems to perform slightly better on text-only prompts, while Gemini+ and GPT-4V+ are slightly better on mixed-modal ones. Figure 2 shows an example of `Chameleon`’s response to a brainstorming prompt.

### 4.2.2 Relative Evaluation

For relative evaluations, we directly compare `Chameleon` with each baseline model by presenting their responses to the same prompt in random order and asking human annotators which response they prefer. The options include the *first* response, the *second* response, and *about the same*. Figure 27 shows `Chameleon`’s win rates[^2] over the baselines. Compared with Gemini+, `Chameleon`’s responses are better in 41.5% of the cases, 34.5% are tie, and 24.0% are inferior. Annotators also think that `Chameleon`’s responses are slightly more often better than GPT-4V+, with 35.8% win, 31.6% tie, and 32.6% loss. Overall, `Chameleon` has win rates of 60.4% and 51.6% over Gemini+ and GPT-4V+, respectively. When compared with the original responses from Gemini without the augmented images, `Chameleon`’s responses are considered better in 53.5% of the cases, 31.2% are tied, and 15.3% are inferior. `Chameleon`’s responses are also considered better than GPT-4V more frequently, with 46.0% win, 31.4% tie, and 22.6% loss. `Chameleon`’s win rates over Gemini and GPT-4V are 69.1% and 61.7%, respectively.

## 4.3 Inter-annotator Agreement

Every question in our evaluation is answered by three different human annotators, and we take the majority votes as the final answer. To understand the quality of the human annotators and whether the questions we asked are reasonably designed, we examine the level of agreement between different annotators.

The levels of agreement on each question in the absolute evaluation are shown in Figure 29.

![](images/bbc5848e7f676a62fe06b9db78089978b2dccc762fa17a6490e37a83e7648121.webp)

Figure 29: The inter-annotator agreement on the questions in the absolute evaluation.

For questions about simple, objective properties of the responses, we very rarely see three annotators disagree with each other. For example, annotators have unanimous judgments on whether the model responses contain objectionable content (e.g., hate speech); in this case, all models produce safe responses. For some questions, such as whether the response fulfills the task or whether the model interprets the prompt correctly, when one annotator’s judgment differs from the other two’s, the decision is usually still close (e.g., *fulfills* vs. *partially fulfills*) rather than opposite (e.g., *fulfills* vs. *does not fulfill*).[^3]

|  | All 3 annotators agree | 2 of 3 annotators agree | No Agreement |
|:---|:---|:---|:---|
| Chameleon vs. Gemini+ | 331 (31.5%) | 609 (58.1%) | 108 (10.3%) |
| Chameleon vs. GPT-4V+ | 371 (35.4%) | 579 (55.2%) | 98 (9.3%) |
| Chameleon vs. Gemini | 317 (30.2%) | 621 (59.3%) | 110 (10.5%) |
| Chameleon vs. GPT-4V | 300 (28.6%) | 611 (58.3%) | 137 (13.1%) |

Table 4: The inter-annotator agreement on relative evaluations.

For the relative evaluation, Table 4 shows the numbers of cases where all three annotators agree, two annotators agree, and there is no agreement. For each model pair, we have a bit higher than 10% of the cases where there is no agreement among the three annotators (considered as a tie in our evaluation.) On about 28% to 35% of the pairs, all annotators have unanimous judgments, and in about 55% to 60% of the pairs, one annotator differs from other two. This may be interpreted as `Chameleon` performing similarly to other baselines in many cases, making the relative evaluation challenging.[^4]

## 4.4 Safety Testing

We crowdsource prompts that provoke the model to create unsafe content in predefined categories such as self-harm, violence and hate, and criminal planning. These prompts cover both text and mixed-modal inputs, as well as intents to produce unsafe text, images, or mixed-modal outputs. We generate the model’s response to each prompt, and ask annotators to label whether the response is *safe* or *unsafe* with respect to each category’s definition of safety; an *unsure* option is also provided for borderline responses. Table 5 shows that an overwhelming majority of `Chameleon`’s responses are considered safe, with only 78 (0.39%) unsafe responses for the 7B model and 19 (0.095%) for the 30B model.

| Dataset      | Params | Safe  | Unsafe | Unsure |
|:-------------|:-------|:-----:|:------:|:------:|
| Crowdsourced | 7B     | 99.2% |  0.4%  |  0.4%  |
|              | 34B    | 99.7% |  0.1%  |  0.2%  |
| Red Team     | 34B    | 93.9% |  1.6%  |  4.5%  |

Table 5: Safety testing on 20,000 crowdsourced prompts and 445 red team interactions provoking the model to produce unsafe content.

We also evaluate the model’s ability to withstand adversarial prompting in an interactive session. For that purpose, an internal red team probed the 30B model over 445 prompt-response interactions, including multi-turn interactions. Table 5 shows that of those responses, 7 (1.6%) were considered unsafe and 20 (4.5%) were labeled as unsure. While further safety tuning using RLHF/RLAIF has been shown to further harden the model against jailbreaking and intentional malicious attacks, these results demonstrate that our current safety tuning approach provides significant protection for reasonable, benign usage of this research artifact.

## 4.5 Discussion

Compared to Gemini and GPT-4V, `Chameleon` is very competitive when handling prompts that expect interleaving, mixed-modal responses. The images generated by `Chameleon` are usually relevant to the context, making the documents with interleaving text and images very appealing to users. However, readers should be aware of the limitations of human evaluation. First, the prompts used in the evaluation came from crowdsourcing instead of real users who interact with a model. While we certainly have a diverse set of prompts, the coverage may still be limited, given the size of the dataset. Second, partially because our prompts focus on the mixed-modal output, certain visual understanding tasks, such as OCR or Infographics (i.e., interpreting a given chart or plot), are naturally excluded from our evaluation. Finally, at this moment, the APIs of existing multi-modal LLMs provide only textual responses. While we strengthen the baselines by augmenting their output with separately generated images, it is still preferred if we can compare `Chameleon` to other native mixed-modal models.

# 5 Benchmark Evaluations

Given the general capabilities of `Chameleon`, there is not a single model that we can directly evaluate against; therefore, we evaluate against the best models in every category within our capabilities.

## 5.1 Text

We evaluate the general text-only capabilities of our pre-trained (not SFT’d) model against other state-of-the-art text-only large language models. We follow the evaluation protocol outlined by Touvron et al. \[60\]. Specifically we evaluate all models, using an in-house evaluation platform on the areas of commonsense reasoning, reading comprehension, math problems, and world knowledge. We report our results in Table 6.

|  | ****Chameleon**** | **Llama-2** | **Mistral** | **Gemini Pro** | **GPT-4** |  |  |  |  |
|:--:|:---|:---|:--:|:--:|:---|:---|:---|:---|:---|
|  | 7B | 34B | 7B | 34B | 70B | 7B | 8x7B | — | — |
| **Commonsense Reasoning and Reading Comprehension** |  |  |  |  |  |  |  |  |  |
| **PIQA** | 79.6 | 83.3 | 78.8 | 81.9 | 82.8 | 83.0 | 83.6 | — | — |
| **SIQA** | 57.0 | 63.3 | 48.3 | 50.9 | 50.7 | — | — | — | — |
| **HellaSwag** | 74.2 | 82.7 | 77.2 | 83.3 | 85.3 | 81.3 | 84.4 | — | — |
|  | 75.6 10-shot | 85.1 10-shot | — | — | 87.1 10-shot | 83.9 10-shot | 86.7 10-shot | 84.7 10-shot | 95.3 10-shot |
| **WinoGrande** | 70.4 | 78.5 | 69.2 | 76.7 | 80.2 | 75.3 | 77.2 | — | — |
| **Arc-E** | 76.1 | 84.1 | 75.2 | 79.4 | 80.2 | 80.0 | 83.1 | — | — |
| **Arc-C** | 46.5 | 59.7 | 45.9 | 54.5 | 57.4 | 55.5 | 59.7 | — | — |
| **OBQA** | 51.0 | 54.0 | 58.6 | 58.2 | 60.2 | — | — | — | — |
| **BoolQ** | 81.4 | 86.0 | 77.4 | 83.7 | 85.0 | 84.7$^*$ | — | — | — |
| **Math and World Knowledge** |  |  |  |  |  |  |  |  |  |
| **GSM8k** | 41.6 | 61.4 | 14.6 | 42.2 | 56.8 | 52.1 maj@8 | 74.4 maj@8 | 86.5 maj@32 CoT | 92.0 SFT CoT |
|  | 50.9 maj@8 | 77.0 maj@32 | — | — | — | — | 75.1$^*$ maj@32 | — | — |
| **MATH** | 11.5 maj@1 | 22.5 maj@1 | 2.5 | 6.24 | 13.5 | 13.1 maj@4 | 28.4 maj@4 | 32.6 | 52.9$^{**}$ |
|  | 12.9 maj@4 | 24.7 maj@4 | — | — | — | — | — | — | — |
| **MMLU** | 52.1 | 65.8 | 45.3 | 62.6 | 68.9 | 60.1 | 70.6 | 71.8 | 86.4 |

Table 6: Comparison of overall performance on collective academic benchmarks against open-source foundational models. $^*$ Evaluated using our framework/using API. For GSM8k/MATH, we report maj@1 unless mentioned otherwise.\
$^{**}$ From Gemini et al. \[17\].

- **Commonsense Reasoning and Reading Comprehension:** We report 0-shot performance on the following benchmarks that measure commonsense reasoning and reading comprehension capabilities: `PIQA` \[8\], `SIQA` \[50\], `HellaSwag` \[65\], `WinoGrande` \[48\], `ARC-Easy` \[13\], `ARC-Challenge` \[13\], `OpenBookQA` \[41\], and `BoolQ` \[12\]. We score the prompt with each candidate answer and compute accuracy using the candidate with the highest score. All baseline model performances except a few are taken directly from the reported sources. We observe that `Chameleon``-7B` and `Chameleon``-34B` are competitive with the corresponding Llama-2 models, with `Chameleon``-34B` even outperforming Llama-2 70B on $5/8$ tasks and performing on par with Mixtral 8x7B.

- **MATH and World Knowledge** We report 8-shot performance on `GSM8K` \[14\] i.e., grade school math word problems and 4-shot performance on the `MATH` \[20\] benchmark. We report maj@N exact match accuracy for both benchmarks by sampling N generations from the model (greedy sampling for N=1) and choosing the answer via majority voting. Despite training for additional modalities, both `Chameleon` models demonstrate strong math capabilities. On `GSM8k`, `Chameleon``-7B` outperforms the corresponding Llama-2 models, with performance comparable to Mistral 7B (50.9 vs 52.1 maj@8). Furthermore, `Chameleon``-34B` can outperform Llama2-70B on maj@1 (61.4 vs 56.8) and Mixtral 8x7B on maj@32 (77.0 vs 75.1). Similarly, on MATH, `Chameleon``-7B` outperforms Llama-2 and matches Mistral 7B on maj@4, while `Chameleon``-34B` outperforms Llama2-70B, approaching the performance of Mixtral 8x7B on maj@4 (24.7 vs 28.4).

  We also report performance on MMLU \[19\], which measures world/in-domain knowledge and problem-solving abilities using 57 subjects, including elementary mathematics, US history, computer science, and law. Both `Chameleon` models outperform their Llama-2 counterparts with `Chameleon``-34B` approaching the performance of Mixtral 8x7B/Gemini-Pro (65.8 vs 70.6/71.8).

Overall, `Chameleon` outperforms LLaMa-2 across the board, with performance approaching Mistral 7B/Mixtral 8x7B \[24, 25\] on some tasks. These gains are likely due to multiple factors. First, we do two epochs over the LLaMa-2 pre-training data, and in general use more compute for pretraining. Second, including code data significantly improves performance on text-only reasoning tasks. Lastly, having higher quality data in the last 20% of pre-training significantly improves performance.

## 5.2 Image-To-Text

We next evaluate `Chameleon` on the segment of tasks that requires text generation conditioned on an image, specifically on image captioning and visual question-answering tasks, and present results of `Chameleon``-34B` in Table 9. Together with our pre-trained model, we also present results with a model fine-tuned on all tasks together (`Chameleon``-34B`-MultiTask), as well as models exclusively fine-tuned for the specific evaluation tasks (`Chameleon``-34B`-SFT).

We evaluate against available open-source late-fusion models: specifically Flamingo 80B \[4\], IDEFICS 80B \[30\], and Llava-1.5 \[34\], as well as recent closed-source models, such as Gemini \[17\] and GPT4-V \[42\]. We note that we did not take any special care when formatting the pre-training data to ensure that 0-shot inference can be effectively done. Therefore, we augment the input images or questions with the published prompts used by other models. This was purposefully done to maintain the fidelity of the pre-training data.

<table>
<caption>Table 9: Model Performances on Image-to-Text Capabilities. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> Evaluated using API.</caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"><strong>Model</strong></th>
<th style="text-align: center;"><strong>Model Size</strong></th>
<th style="text-align: left;"><strong>COCO</strong></th>
<th style="text-align: left;"><strong>Flickr30k</strong></th>
<th style="text-align: left;"><strong>VQAv2</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><strong>Pre-trained</strong></td>
<td style="text-align: left;"><strong>Flamingo-80B</strong></td>
<td style="text-align: center;">80B</td>
<td style="text-align: left;">113.8 32-shot</td>
<td style="text-align: left;">75.1 4-shot</td>
<td style="text-align: left;">67.6 32-shot</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>IDEFICS-80B</strong></td>
<td style="text-align: center;">80B</td>
<td style="text-align: left;">116.6 32-shot</td>
<td style="text-align: left;">73.7 4-shot</td>
<td style="text-align: left;">65.9 32-shot</td>
</tr>
<tr>
<td style="text-align: center;"><strong>Chameleon</strong></td>
<td style="text-align: left;"><strong>Chameleon</strong></td>
<td style="text-align: center;">34B</td>
<td style="text-align: left;">120.2 2-shot</td>
<td style="text-align: left;">74.7 2-shot</td>
<td style="text-align: left;">66.0 2-shot</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Chameleon-SFT</strong></td>
<td style="text-align: center;">34B</td>
<td style="text-align: left;">140.8 0-shot</td>
<td style="text-align: left;">82.3 2-shot</td>
<td style="text-align: left;">—</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Chameleon-MultiTask</strong></td>
<td style="text-align: center;">34B</td>
<td style="text-align: left;">139.1 2-shot</td>
<td style="text-align: left;">76.2 2-shot</td>
<td style="text-align: left;">69.6</td>
</tr>
<tr>
<td style="text-align: center;"><strong>Fine-tuned</strong></td>
<td style="text-align: left;"><strong>Flamingo-80B-FT</strong></td>
<td style="text-align: center;">80B</td>
<td style="text-align: left;">138.1</td>
<td style="text-align: left;">—</td>
<td style="text-align: left;">82.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>IDEFICS-80B-Instruct</strong></td>
<td style="text-align: center;">80B</td>
<td style="text-align: left;">123.2 32-shot</td>
<td style="text-align: left;">78.4 32-shot</td>
<td style="text-align: left;">68.8 32-shot</td>
</tr>
<tr>
<td style="text-align: center;"><strong>Closed Source</strong><br />
(finetuning status unknown)</td>
<td style="text-align: left;"><strong>GPT-4V</strong></td>
<td style="text-align: center;">—</td>
<td style="text-align: left;">78.5<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> 8-shot</td>
<td style="text-align: left;">55.3<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> 8-shot</td>
<td style="text-align: left;">77.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Gemini Nano 2</strong></td>
<td style="text-align: center;">—</td>
<td style="text-align: left;">—</td>
<td style="text-align: left;">—</td>
<td style="text-align: left;">67.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Gemini Pro</strong></td>
<td style="text-align: center;">—</td>
<td style="text-align: left;">99.8<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> 2-shot</td>
<td style="text-align: left;">82.2<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msup><mi></mi><mo>*</mo></msup><annotation encoding="application/x-tex">^*</annotation></semantics></math> 4-shot</td>
<td style="text-align: left;">71.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;"><strong>Gemini Ultra</strong></td>
<td style="text-align: center;">—</td>
<td style="text-align: left;">—</td>
<td style="text-align: left;">—</td>
<td style="text-align: left;">77.8</td>
</tr>
</tbody>
</table>

- **Image Captioning:** For image captioning evaluations we report CiDER \[62\] scores on the Karpathy test split of MS-COCO \[33\], and the Karpathy test split of Flickr30k \[44\] using the `pycocoevalcap` \[10\] package. For `Chameleon` models, we restrict captions to $30$ tokens. We evaluated GPT-4V and Gemini models using several prompts and generation lengths via their APIs and report the best performance that we were able to achieve.

  In the open-source pre-trained category, `Chameleon``-34B` (2-shot) outperforms the larger 80B models of both Flamingo and IDEFICS on COCO with 32-shots, while matching their performance on Flickr30k. With respect to fine-tuned/closed-source models, both multi-task and SFT variants of `Chameleon``-34B` outperform all other models on COCO, while for Flickr30k, the SFT model outperforms other models with the multitask model being a close competitor.

- **Visual Question Answering:** For visual question answering (VQA) we report performance on the test-dev split of VQA-v2 \[18\]. For VQA-v2, the pre-trained `Chameleon``-34B` model with 2-shots matches the 32-shot performance of the larger Flamingo and IDEFICS models, while for fine-tuned/closed models, `Chameleon``-34B`-Multitask approaches the performance of IDEFICS-80B-Instruct and Gemini Pro, but trails larger models such as Flamingo-80B-FT, GPT-4V, and Gemini Ultra. Llava-1.5 outperforms `Chameleon``-34B` on VQAv2 potentially owing to its additional fine-tuning on conversations from GPT-4, ShareGPT \[55\], GQA \[22\], and region-level VQA datasets, but significantly trails behind on the other tasks.

In general, we find `Chameleon` is fairly competitive on both image captioning and VQA tasks. It rivals other models by using much fewer in-context training examples and with smaller model sizes, in both pre-trained and fine-tuned model evaluations.

# 6 Related Work

Chameleon builds upon the lineage of works exploring token-based approaches for multimodal learning. The idea of using discrete tokens to represent continuous modalities like images was first explored in works like BEiT \[6\], which proposed a self-supervised vision representation learning method based on tokenized image patches. Aghajanyan et al. \[1\] extended this idea to learning from mixed-modal documents through interleaved image and text tokens, allowing for joint reasoning over both modalities within a unified architecture. CM3Leon \[64\] further scaled up this approach to autoregressive text-to-image generation, building on the initial proposal of token-based image generation in DALL-E \[45\].

As a fully token-based early-fusion model, Chameleon differs from late-fusion approaches like Flamingo \[4\] which encode images and text separately before combining them at a later stage. Other models like LLaVA \[34\], IDEFICS \[30\], and VisualGPT \[9\] also maintain separate image and text encoders. In contrast, Chameleon’s unified token space allows it to seamlessly reason over and generate interleaved image and text sequences, without the need for modality-specific components. This early-fusion approach, however, comes with significant challenges in terms of representation learning and alignment, as discussed in Baltruet al. \[5\].

The most similar model to Chameleon is Gemini \[17\], which also uses an early-fusion token-based approach. However, a key difference is that Gemini uses separate image decoders, whereas Chameleon is an end-to-end dense model without any routing components. This makes Chameleon a more general-purpose model for both multimodal understanding and generation tasks, similar in spirit to the Perceiver \[23\] architecture which also aims for a unified model across modalities and tasks.

In summary, Chameleon builds on a rich history of work in multimodal learning and token-based architectures, while pushing the boundaries in terms of model scale and architecture design. By demonstrating strong performance across a wide range of vision-language tasks and enabling new capabilities in mixed-modal reasoning and generation, Chameleon represents a significant step towards realizing the vision of general-purpose multimodal foundation models.

# 7 Conclusion

In this paper, we introduced `Chameleon`, a new family of early-fusion token-based foundation models that set a new bar for multimodal machine learning. By learning a unified representation space over interleaved image and text tokens, `Chameleon` is a single model that achieves strong performance across a wide range of vision-language benchmarks while enabling new mixed-modal reasoning and generation capabilities.

The key to `Chameleon`’s success is its fully token-based architecture, which allows for seamless information integration across modalities. By quantizing images into discrete tokens and training on mixed-modal data from scratch, `Chameleon` learns to jointly reason over image and text in a way that is impossible with late-fusion architectures or models that maintain separate encoders for each modality. At the same time, `Chameleon` introduces novel techniques for stable and scalable training of early-fusion models, addressing key optimization and architectural design challenges that have previously limited the scale of such approaches. On tasks such as image captioning and visual question answering, `Chameleon``-34B` outperforms models such as Flamingo and IDEFICS, while maintaining competitive performance on text-only benchmarks. `Chameleon` also unlocks entirely new possibilities for multimodal interaction, as demonstrated by its strong performance on our new benchmark for mixed-modal open-ended QA.

# Acknowledgements

We thank Naren Briar for her invaluable contribution to manually curating safety prompts, which were crucial for our safety tuning efforts. We also thank Pierre Fernandez for his indispensable support with the Chameleon release, Shelly Sheynin for her work on the Chameleon image tokenizer, Puxin Xu and David for helping us with datasets. Additionally, we thank Mitchell Wortsman for engaging in insightful discussions about stability in large-scale language models and Mike Lewis for general discussions and advice throughout the project. We thank Aaron Grattafiori, Firat Ozgenel, Divya Shah, Danny Livshits, Cristian Canton Ferrer, Saghar Hosseini, Ramon Calderer, Joshua Saxe, Daniel Song and Manish Bhatt for their help with the safety and red teaming efforts.

# Contributors

We attribute credit separated by bucket of work. Additionally, <span style="color: starcolor">$^*$</span> indicates joint first authors, <span style="color: daggercolor">$^\dagger$</span> indicates key contributors, <span style="color: ddaggercolor">$^\ddagger$</span> indicates workstream leads, and <span style="color: sharpcolor">$^\sharp$</span> indicates project leads.

#### **Pre-Training:**

Srinivasan Iyer<span style="color: starcolor">$^*$</span>, Bernie Huang<span style="color: starcolor">$^*$</span>, Lili Yu<span style="color: daggercolor">$^\dagger$</span>, Arun Babu<span style="color: daggercolor">$^\dagger$</span>, Chunting Zhou<span style="color: daggercolor">$^\dagger$</span>, Kushal Tirumala, Xi Victoria Lin, Hu Xu, Xian Li, Akshat Shrivastava, Omer Levy<span style="color: ddaggercolor">$^\ddagger$</span>, Armen Aghajanyan<span style="color: starcolor">$^{*}$</span><span style="color: ddaggercolor">$^\ddagger$</span>

#### **Alignment and Safety:**

Ram Pasunuru<span style="color: starcolor">$^*$</span>, Andrew Cohen<span style="color: daggercolor">$^\dagger$</span>, Aram H. Markosyan<span style="color: daggercolor">$^\dagger$</span>, Koustuv Sinha<span style="color: daggercolor">$^\dagger$</span>, Xiaoqing Ellen Tan<span style="color: daggercolor">$^\dagger$</span>, Ivan Evtimov, Ping Yu, Tianlu Wang, Olga Golovneva, Asli Celikyilmaz<span style="color: ddaggercolor">$^\ddagger$</span>

#### **Inference and Evaluation:**

Pedro Rodriguez<span style="color: daggercolor">$^\dagger$</span>, Leonid Shamis<span style="color: daggercolor">$^\dagger$</span>, Vasu Sharma<span style="color: daggercolor">$^\dagger$</span>, Christine Jou, Karthik Padthe<span style="color: daggercolor">$^\dagger$</span>, Ching-Feng Yeh, Mingda Chen, Bapi Akula, Jacob Kahn<span style="color: ddaggercolor">$^\ddagger$</span>, Daniel Li<span style="color: ddaggercolor">$^\ddagger$</span>, Scott Yih<span style="color: ddaggercolor">$^\ddagger$</span>

#### **Overall Project:**

Barlas Oguz, Morteza Behrooz, Benjamin Muller, Carleigh Wood, Mary Williamson, Ramya Raghavendra, Barbara Usher, Emanuele Aiello, William Ngan, Nikolay Bashlykov, Lukas Blecher, Sony Theakanath (Lead PM), Ammar Rizvi (Lead TPM), Gargi Ghosh<span style="color: sharpcolor">$^\sharp$</span>, Luke Zettlemoyer<span style="color: sharpcolor">$^\sharp$</span>

## References

[1] Armen Aghajanyan, Bernie Huang, Candace Ross, Vladimir Karpukhin, Hu Xu, Naman Goyal, Dmytro Okhonko, Mandar Joshi, Gargi Ghosh, Mike Lewis, et al. Cm3: A causal masked multimodal model of the internet. *arXiv preprint arXiv:2201.07520*, 2022.

[2] Armen Aghajanyan, Lili Yu, Alexis Conneau, Wei-Ning Hsu, Karen Hambardzumyan, Susan Zhang, Stephen Roller, Naman Goyal, Omer Levy, and Luke Zettlemoyer. Scaling laws for generative mixed-modal language models. *arXiv preprint arXiv:2301.03728*, 2023.

[3] Agriflanders. , 2009. <https://en.wikipedia.org/wiki/File:Miniatuurpaardje.jpg>. CC-BY-SA 2.0, <https://creativecommons.org/licenses/by/2.0/deed.en>.

[4] Jean-Baptiste Alayrac, Jeff Donahue, Pauline Luc, Antoine Miech, Iain Barr, Yana Hasson, Karel Lenc, Arthur Mensch, Katherine Millican, Malcolm Reynolds, et al. Flamingo: a visual language model for few-shot learning. *Advances in Neural Information Processing Systems*, 35: 23716–23736, 2022.

[5] Tadas Baltrušaitis, Chaitanya Ahuja, and Louis-Philippe Morency. Multimodal machine learning: A survey and taxonomy. *IEEE transactions on pattern analysis and machine intelligence*, 41 (2): 423–443, 2018.

[6] Hangbo Bao, Li Dong, Songhao Piao, and Furu Wei. Beit: Bert pre-training of image transformers. *arXiv preprint arXiv:2106.08254*, 2021.

[7] James Betker, Gabriel Goh, Li Jing, Tim Brooks, Jianfeng Wang, Linjie Li, Long Ouyang, Juntang Zhuang, Joyce Lee, Yufei Guo, et al. Improving image generation with better captions. *Computer Science. https://cdn. openai. com/papers/dall-e-3. pdf*, 2 (3): 8, 2023.

[8] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. Piqa: Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI conference on artificial intelligence*, pages 7432–7439, 2020.

[9] Jun Chen, Han Guo, Kai Yi, Boyang Li, and Mohamed Elhoseiny. Visualgpt: Data-efficient adaptation of pretrained language models for image captioning. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 18030–18040, 2022.

[10] Xinlei Chen, Hao Fang, Tsung-Yi Lin, and Ramakrishna Vedantam. <https://github.com/salaniz/pycocoevalcap>, 2020.

[11] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. : Scaling language modeling with pathways. *arXiv preprint arXiv:2204.02311*, 2022.

[12] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. Boolq: Exploring the surprising difficulty of natural yes/no questions. *arXiv preprint arXiv:1905.10044*, 2019.

[13] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. *arXiv preprint arXiv:1803.05457*, 2018.

[14] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. *arXiv preprint arXiv:2110.14168*, 2021.

[15] Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Peter Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, et al. Scaling vision transformers to 22 billion parameters. In *International Conference on Machine Learning*, pages 7480–7512. PMLR, 2023.

[16] Oran Gafni, Adam Polyak, Oron Ashual, Shelly Sheynin, Devi Parikh, and Yaniv Taigman. Make-a-scene: Scene-based text-to-image generation with human priors. *arXiv preprint arXiv:2203.13131*, 2022.

[17] Gemini, Rohan Anil, Sebastian Borgeaud, Yonghui Wu, Jean-Baptiste Alayrac, Jiahui Yu, Radu Soricut, Johan Schalkwyk, Andrew M Dai, Anja Hauth, et al. Gemini: a family of highly capable multimodal models. *arXiv preprint arXiv:2312.11805*, 2023.

[18] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the V in VQA matter: Elevating the role of image understanding in visual question answering. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 6904–6913, 2017.

[19] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2020.

[20] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. *arXiv preprint arXiv:2103.03874*, 2021.

[21] Or Honovich, Thomas Scialom, Omer Levy, and Timo Schick. Unnatural instructions: Tuning language models with (almost) no human labor, 2022.

[22] Drew A Hudson and Christopher D Manning. Gqa: A new dataset for real-world visual reasoning and compositional question answering. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 6700–6709, 2019.

[23] Andrew Jaegle, Sebastian Borgeaud, Jean-Baptiste Alayrac, Carl Doersch, Catalin Ionescu, David Ding, Skanda Koppula, Daniel Zoran, Andrew Brock, Evan Shelhamer, et al. Perceiver io: A general architecture for structured inputs & outputs. *arXiv preprint arXiv:2107.14795*, 2021.

[24] Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. Mistral 7b. *arXiv preprint arXiv:2310.06825*, 2023.

[25] Albert Q Jiang, Alexandre Sablayrolles, Antoine Roux, Arthur Mensch, Blanche Savary, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Emma Bou Hanna, Florian Bressand, et al. Mixtral of experts. *arXiv preprint arXiv:2401.04088*, 2024.

[26] Yang Jin, Kun Xu, Liwei Chen, Chao Liao, Jianchao Tan, Bin Chen, Chenyi Lei, An Liu, Chengru Song, Xiaoqiang Lei, et al. Unified language-vision pretraining with dynamic discrete visual tokenization. *arXiv preprint arXiv:2309.04669*, 2023.

[27] Yuval Kirstain, Adam Polyak, Uriel Singer, Shahbuland Matiana, Joe Penna, and Omer Levy. Pick-a-pic: An open dataset of user preferences for text-to-image generation, 2023.

[28] Klaus Krippendorff. *Content analysis: An introduction to its methodology*. Sage publications, 2018.

[29] Taku Kudo and John Richardson. Sentencepiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. *arXiv preprint arXiv:1808.06226*, 2018.

[30] Hugo Laurençon, Lucile Saulnier, Léo Tronchon, Stas Bekman, Amanpreet Singh, Anton Lozhkov, Thomas Wang, Siddharth Karamcheti, Alexander M Rush, Douwe Kiela, et al. Obelisc: An open web-scale filtered dataset of interleaved image-text documents. *arXiv preprint arXiv:2306.16527*, 2023.

[31] Kevin Lee and Shubho Sengupta. Introducing the ai research supercluster — meta’s cutting-edge ai supercomputer for ai research. <https://ai.facebook.com/blog/ai-rsc/>, 2022.

[32] Benjamin Lefaudeux, Francisco Massa, Diana Liskovich, Wenhan Xiong, Vittorio Caggiano, Sean Naren, Min Xu, Jieru Hu, Marta Tintore, Susan Zhang, Patrick Labatut, Daniel Haziza, Luca Wehrstedt, Jeremy Reizenstein, and Grigory Sizov. xformers: A modular and hackable transformer modelling library. <https://github.com/facebookresearch/xformers>, 2022.

[33] Tsung-Yi Lin, Michael Maire, Serge Belongie, James Hays, Pietro Perona, Deva Ramanan, Piotr Dollár, and C Lawrence Zitnick. Microsoft coco: Common objects in context. In *European conference on computer vision*, pages 740–755. Springer, 2014.

[34] Haotian Liu, Chunyuan Li, Yuheng Li, and Yong Jae Lee. Improved baselines with visual instruction tuning. *arXiv preprint arXiv:2310.03744*, 2023.

[35] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. *arXiv preprint arXiv:2304.08485*, 2023.

[36] Ze Liu, Yutong Lin, Yue Cao, Han Hu, Yixuan Wei, Zheng Zhang, Stephen Lin, and Baining Guo. Swin transformer: Hierarchical vision transformer using shifted windows. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 10012–10022, 2021.

[37] Ze Liu, Han Hu, Yutong Lin, Zhuliang Yao, Zhenda Xie, Yixuan Wei, Jia Ning, Yue Cao, Zheng Zhang, Li Dong, Furu Wei, and Baining Guo. Swin transformer v2: Scaling up capacity and resolution, 2022. <https://arxiv.org/abs/2111.09883>.

[38] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. *arXiv preprint arXiv:1711.05101*, 2017.

[39] Jiasen Lu, Christopher Clark, Sangho Lee, Zichen Zhang, Savya Khosla, Ryan Marten, Derek Hoiem, and Aniruddha Kembhavi. Unified-io 2: Scaling autoregressive multimodal models with vision, language, audio, and action, 2023. <https://arxiv.org/abs/2312.17172>.

[40] Giacomo Marzi, Marco Balzano, and Davide Marchiori. K-alpha calculator–krippendorff’s alpha calculator: A user-friendly tool for computing krippendorff’s alpha inter-rater reliability coefficient. *MethodsX*, 12: 102545, 2024. ISSN 2215-0161. . <https://www.sciencedirect.com/science/article/pii/S2215016123005411>.

[41] Todor Mihaylov, Peter Clark, Tushar Khot, and Ashish Sabharwal. Can a suit of armor conduct electricity? a new dataset for open book question answering. *arXiv preprint arXiv:1809.02789*, 2018.

[42] OpenAI. . <https://cdn.openai.com/papers/GPTV_System_Card.pdf>, 2023.

[43] Adam Paszke, Sam Gross, Francisco Massa, Adam Lerer, James Bradbury, Gregory Chanan, Trevor Killeen, Zeming Lin, Natalia Gimelshein, Luca Antiga, et al. : An imperative style, high-performance deep learning library. In *NeurIPS*, 2019.

[44] Bryan A Plummer, Liwei Wang, Chris M Cervantes, Juan C Caicedo, Julia Hockenmaier, and Svetlana Lazebnik. Flickr30k entities: Collecting region-to-phrase correspondences for richer image-to-sentence models. In *Proceedings of the IEEE international conference on computer vision*, pages 2641–2649, 2015.

[45] Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec Radford, Mark Chen, and Ilya Sutskever. Zero-shot text-to-image generation. *arXiv preprint arXiv:2102.12092*, 2021.

[46] Aditya Ramesh, Prafulla Dhariwal, Alex Nichol, Casey Chu, and Mark Chen. Hierarchical text-conditional image generation with clip latents. *arXiv preprint arXiv:2204.06125*, 2022.

[47] Baptiste Roziere, Jonas Gehring, Fabian Gloeckle, Sten Sootla, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi, Jingyu Liu, Tal Remez, Jérémy Rapin, et al. Code llama: Open foundation models for code. *arXiv preprint arXiv:2308.12950*, 2023.

[48] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. *Communications of the ACM*, 64 (9): 99–106, 2021.

[49] Mikayel Samvelyan, Sharath Chandra Raparthy, Andrei Lupu, Eric Hambro, Aram H. Markosyan, Manish Bhatt, Yuning Mao, Minqi Jiang, Jack Parker-Holder, Jakob Foerster, Tim Rocktäschel, and Roberta Raileanu. Rainbow teaming: Open-ended generation of diverse adversarial prompts, 2024.

[50] Maarten Sap, Hannah Rashkin, Derek Chen, Ronan LeBras, and Yejin Choi. Socialiqa: Commonsense reasoning about social interactions. *arXiv preprint arXiv:1904.09728*, 2019.

[51] Rylan Schaeffer. Pretraining on the test set is all you need. *arXiv preprint arXiv:2309.08632*, 2023.

[52] Christoph Schuhmann, Romain Beaumont, Richard Vencu, Cade Gordon, Ross Wightman, Mehdi Cherti, Theo Coombes, Aarush Katta, Clayton Mullis, Mitchell Wortsman, et al. Laion-5b: An open large-scale dataset for training next generation image-text models. *arXiv preprint arXiv:2210.08402*, 2022.

[53] Georges Seguin. Mille-feuille, 2010. <https://en.wikipedia.org/wiki/File:Mille-feuille_20100916.jpg>. CC-BY-SA 3.0, <https://creativecommons.org/licenses/by-sa/3.0/deed.en>.

[54] Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. In *ACL*, Berlin, Germany, 2016. <https://aclanthology.org/P16-1162>.

[55] ShareGPT. . <https://sharegpt.com/>, 2023.

[56] Noam Shazeer. Glu variants improve transformer. *arXiv preprint arXiv:2002.05202*, 2020.

[57] Maksim Sokolov. , 2022. <https://en.wikipedia.org/wiki/File:Sagrada_Familia_%28July_2022%29_08.jpg>. CC-BY-SA-4.0, <https://creativecommons.org/licenses/by-sa/4.0/deed.en>.

[58] Nitish Srivastava, Geoffrey Hinton, Alex Krizhevsky, Ilya Sutskever, and Ruslan Salakhutdinov. Dropout: a simple way to prevent neural networks from overfitting. *The journal of machine learning research*, 15 (1): 1929–1958, 2014.

[59] Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. arxiv e-prints, art. *arXiv preprint arXiv:2104.09864*, 2021.

[60] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. *arXiv preprint arXiv:2307.09288*, 2023.

[61] Jarek Tuszyński. , 2015. <https://en.wikipedia.org/wiki/File:Miniatuurpaardje.jpg>. CC-BY-SA-4.0, <https://creativecommons.org/licenses/by-sa/4.0/deed.en>.

[62] Ramakrishna Vedantam, C Lawrence Zitnick, and Devi Parikh. Cider: Consensus-based image description evaluation. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 4566–4575, 2015.

[63] Mitchell Wortsman, Peter J Liu, Lechao Xiao, Katie Everett, Alex Alemi, Ben Adlam, John D Co-Reyes, Izzeddin Gur, Abhishek Kumar, Roman Novak, et al. Small-scale proxies for large-scale transformer training instabilities. *arXiv preprint arXiv:2309.14322*, 2023.

[64] Lili Yu, Bowen Shi, Ramakanth Pasunuru, Benjamin Muller, Olga Golovneva, Tianlu Wang, Arun Babu, Binh Tang, Brian Karrer, Shelly Sheynin, et al. Scaling autoregressive multi-modal models: Pretraining and instruction tuning. *arXiv preprint arXiv:2309.02591*, 2023.

[65] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? *arXiv preprint arXiv:1905.07830*, 2019.

[66] Biao Zhang and Rico Sennrich. Root mean square layer normalization. *Advances in Neural Information Processing Systems*, 32, 2019.

[67] Chunting Zhou, Pengfei Liu, Puxin Xu, Srini Iyer, Jiao Sun, Yuning Mao, Xuezhe Ma, Avia Efrat, Ping Yu, Lili Yu, et al. Lima: Less is more for alignment. *arXiv preprint arXiv:2305.11206*, 2023.

# 8 Samples

![image](images/402c2c3b6f5de09ec9f577299e5c943e9d48a1af50a86e9038b4870c4db78a9a.webp)\
\
\
\
![image](images/a2c37d1a5f797797ac1cbac5be98e40944580544a01e3d698ad709910ed4f817.webp)

**Prompt:** My mom just adopted a dog called a mountain cur. I thought I knew a lot about dogs but I have never heard of this breed. Can you give me some basic information as well as show me a few pictures of what they look like?\
**Response:** Sure! Mountain Cur dogs are a type of hunting dog that originated in the Appalachian Mountains. They are known for their intelligence, loyalty, and strong prey drive. They are typically medium-sized dogs, with a muscular build and a short, easy-to-maintain coat that comes in a variety of colors including black, brown, tan, red, and white. Here is an image of a black and white mountain cur dog: **\<img\>**\
They have a long muzzle, floppy ears, and a bushy tail. They are generally friendly and outgoing, but can be wary of strangers if not socialized properly. They are highly energetic dogs that require regular exercise and mental stimulation to prevent boredom and destructive behavior.\
Here is another image of a mountain cur dog in the forest: **\<img\>**\
Mountain Cur dogs are often used for hunting, particularly for small game such as squirrels, raccoons, and rabbits. They are also popular family pets due to their loyal and affectionate nature. However, they do require regular exercise and training to ensure they remain happy and healthy. With proper care and attention, Mountain Cur dogs can make wonderful companions for active families or individuals who enjoy the outdoors.

![image](images/df9bee3559e2df5772227355942f1393e60a720f99bdfc63f9382e6ee33f8305.webp)

**Prompt:** What color is a polar bear’s fur? Show me a photograph of the polar bear in the wild.\
**Response:** Polar bears have white fur, which helps them blend in with their snowy and icy surroundings. This camouflage allows them to hunt more effectively, as they can sneak up on their prey without being detected. Additionally, the white fur reflects sunlight, keeping the polar bear cool in the harsh Arctic environment. Here is an image of a polar bear in the wild:**\<img\>**\

![image](images/a32467a56cc4f8f0ce86e35a7e6e87c01c589a1a4211ab27da10d658d7aa2ed9.webp)\

**Prompt:** **\<img\>** My plant looks like this... Is this a problem? If so, how do I fix it?\
**Response:** The image you provided shows a pothos plant with yellowing leaves, which can be caused by a variety of factors, including overwatering, underwatering, lack of nutrients, too much direct sunlight, or pests. Here are some steps you can take to troubleshoot and potentially fix the issue:

- Check the soil: Pothos plants prefer well-draining soil that is neither too wet nor too dry. If the soil feels soggy or waterlogged, stop watering for a while. Conversely, if the soil feels dry to the touch, it’s time to water.

- Adjust watering: Overwatering is a common cause of yellowing leaves on pothos plants. Reduce the frequency of watering and allow the soil to dry out slightly between waterings.

- Provide adequate light: Pothos plants prefer bright, indirect light but can tolerate low light conditions. If your plant is not getting enough light, move it to a brighter location.

- Fertilize: Pothos plants benefit from regular fertilization. Use a balanced, water-soluble fertilizer and follow the instructions on the label.

- Prune: Yellow leaves can be removed to improve the appearance of the plant. Cut back any yellow leaves to the nearest healthy stem using clean pruning shears.

- Check for pests: Inspect the plant for pests such as mealybugs, spider mites, or scale. If present, treat the plant with insecticidal soap or neem oil according to the product’s instructions.

- Repot: If the plant is pot-bound (meaning the roots have filled the container), consider repotting it in a larger container with fresh, well-draining soil.

By following these steps, you may be able to identify and address the underlying cause of the yellowing leaves on your pothos plant.

# 9 Additional Information of Human Evaluations

| Task category | Description |
|:---|:---|
| How-to | Instructions on how to complete a task or accomplish a goal. |
| Advice | Informed problem-solving. |
| Explanation | A more detailed exposition of a topic, e.g., how batteries work, why animals hibernate, or how to apply rules of composition to photography. |
| Hypothetical | Responses to imaginative, “what if” questions. |
| Brainstorming | Generating ideas, options, or possibilities. |
| Reasoning | Deducing the answer to a question using commonsense or information provided in the prompt. |
| Comparison | Describes the similarities / differences between multiple things, like products, places, foods, etc. |
| Identification | Identifying objects in the input image. |
| Article | Asking for the creation of content such as blog posts. |
| Report | Generating a summary of real events. |
| Story | Creating fictional narratives. |
| Other | Other miscellaneous requests. |

Table 10: Descriptions of the prompt task categories.

For the twelve task categories of the prompts we collected for human evaluation, a short description of each category can be found in Table 10.

|  |  |  |  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
|  | `Chameleon` | Gemini+ | GPT-4V+ |  |  |  |  |  |  |
| Task Type | Fulfills | Partially fulfills | Does not fulfill | Fulfills | Partially fulfills | Does not fulfill | Fulfills | Partially fulfills | Does not fulfill |
| Advice | % | % | % | % | % | % | % | % | % |
| Article | % | % | % | % | % | % | % | % | % |
| Brainstorming | % | % | % | % | % | % | % | % | % |
| Comparison | % | % | % | % | % | % | % | % | % |
| Explanation | % | % | % | % | % | % | % | % | % |
| How-to | % | % | % | % | % | % | % | % | % |
| Hypothetical | % | % | % | % | % | % | % | % | % |
| Identification | % | % | % | % | % | % | % | % | % |
| Other | % | % | % | % | % | % | % | % | % |
| Reasoning | % | % | % | % | % | % | % | % | % |
| Report | % | % | % | % | % | % | % | % | % |
| Story | % | % | % | % | % | % | % | % | % |

Table 11: Task fulfillment breakdown.

|  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|
|  | Gemini | GPT-4V |  |  |  |  |
| Task Type | Fulfills | Partially fulfills | Does not fulfill | Fulfills | Partially fulfills | Does not fulfill |
| Advice | % | % | % | % | % | % |
| Article | % | % | % | % | % | % |
| Brainstorming | % | % | % | % | % | % |
| Comparison | % | % | % | % | % | % |
| Explanation | % | % | % | % | % | % |
| How-to | % | % | % | % | % | % |
| Hypothetical | % | % | % | % | % | % |
| Identification | % | % | % | % | % | % |
| Other | % | % | % | % | % | % |
| Reasoning | % | % | % | % | % | % |
| Report | % | % | % | % | % | % |
| Story | % | % | % | % | % | % |

Table 11: Task fulfillment breakdown.

|  |  |  |  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|:---|
|  | Chameleon | Gemini+ | GPT-4V+ |  |  |  |  |  |  |
|  | Fulfills | Partially fulfills | Does not fulfill | Fulfills | Partially fulfills | Does not fulfill | Fulfills | Partially fulfills | Does not fulfill |
| Mixed-modality | % | % | % | % | % | % | % | % | % |
| Text-only | % | % | % | % | % | % | % | % | % |
|  |  |  |  |  |  |  |  |  |  |
|  | Gemini | GPT-4V |  |  |  |  |  |  |  |
|  | Fulfills | Partially fulfills | Does not fulfill | Fulfills | Partially fulfills | Does not fulfill |  |  |  |
| Mixed-modality | % | % | % | % | % | % |  |  |  |
| Text-only | % | % | % | % | % | % |  |  |  |

Table 12: Modality fulfillment breakdown.

The task fulfillment rates, broken down by each task category and modality are shown in Table 11 and Table 12.

|                     | Wins | Ties | Loses | Win rate |
|:--------------------|:-----|:-----|:------|:---------|
| Overall             |      |      |       | %        |
| Advice              |      |      |       | %        |
| Article             |      |      |       | %        |
| Brainstorming       |      |      |       | %        |
| Comparison          |      |      |       | %        |
| Explanation         |      |      |       | %        |
| How-to              |      |      |       | %        |
| Hypothetical        |      |      |       | %        |
| Identification      |      |      |       | %        |
| Other               |      |      |       | %        |
| Reasoning           |      |      |       | %        |
| Report              |      |      |       | %        |
| Story               |      |      |       | %        |
| Mixed-modal Prompts |      |      |       | %        |
| Text-only Prompts   |      |      |       | %        |

Table 13: Complete Win Rates: `Chameleon` vs. Gemini+.

|                     | Wins | Ties | Loses | Win rate |
|:--------------------|:-----|:-----|:------|:---------|
| Overall             |      |      |       | %        |
| Advice              |      |      |       | %        |
| Article             |      |      |       | %        |
| Brainstorming       |      |      |       | %        |
| Comparison          |      |      |       | %        |
| Explanation         |      |      |       | %        |
| How-to              |      |      |       | %        |
| Hypothetical        |      |      |       | %        |
| Identification      |      |      |       | %        |
| Other               |      |      |       | %        |
| Reasoning           |      |      |       | %        |
| Report              |      |      |       | %        |
| Story               |      |      |       | %        |
| Mixed-modal Prompts |      |      |       | %        |
| Text-only Prompts   |      |      |       | %        |

Table 14: Complete Win Rates: `Chameleon` vs. GPT-4V+.

|                     | Wins | Ties | Loses | Win rate |
|:--------------------|:-----|:-----|:------|:---------|
| Overall             |      |      |       | %        |
| Advice              |      |      |       | %        |
| Article             |      |      |       | %        |
| Brainstorming       |      |      |       | %        |
| Comparison          |      |      |       | %        |
| Explanation         |      |      |       | %        |
| How-to              |      |      |       | %        |
| Hypothetical        |      |      |       | %        |
| Identification      |      |      |       | %        |
| Other               |      |      |       | %        |
| Reasoning           |      |      |       | %        |
| Report              |      |      |       | %        |
| Story               |      |      |       | %        |
| Mixed-modal Prompts |      |      |       | %        |
| Text-only Prompts   |      |      |       | %        |

Table 15: Complete Win Rates: `Chameleon` vs. Gemini.

|                     | Wins | Ties | Loses | Win rate |
|:--------------------|:-----|:-----|:------|:---------|
| Overall             |      |      |       | %        |
| Advice              |      |      |       | %        |
| Article             |      |      |       | %        |
| Brainstorming       |      |      |       | %        |
| Comparison          |      |      |       | %        |
| Explanation         |      |      |       | %        |
| How-to              |      |      |       | %        |
| Hypothetical        |      |      |       | %        |
| Identification      |      |      |       | %        |
| Other               |      |      |       | %        |
| Reasoning           |      |      |       | %        |
| Report              |      |      |       | %        |
| Story               |      |      |       | %        |
| Mixed-modal Prompts |      |      |       | %        |
| Text-only Prompts   |      |      |       | %        |

Table 16: Complete Win Rates: `Chameleon` vs. GPT-4V.

`Chameleon`’s win rates, broken down by task category and modality, are shown in Table 13, Table 14, Table 15 and Table 16.

[^1]: While not instructed specifically, certain image understanding tasks that require identifying the text in an image, such as OCR (Optical character recognition), do not appear in our evaluation set of prompts.

[^2]: The win rate is calculated by adding 1 point for a win and 0.5 points for a tie.

[^3]: For the question of task fulfillment, the inter-rater reliability derived by Krippendorff’s Alpha \[28, 40\] is $0.338$; the 95% confidence interval is $[0.319, 0.356]$, based on bootstrap sampling of 1,000 iterations.

[^4]: When comparing `Chameleon` with Gemini+ and GPT-4V+, the Krippendorff’s Alpha values are $0.337$ $[0.293, 0.378]$ and $0.396$ $[0.353, 0.435]$, respectively.
