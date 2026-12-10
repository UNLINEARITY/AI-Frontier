---
id: zai:cogview2-faster-and-better-text-to-image-generation-via-hierarchical-transformers
title: CogView2: Faster and Better Text-to-Image Generation via Hierarchical Transformers
source_url: https://github.com/zai-org/CogView2
source_sha256: 44b17abe87129987d59622345556d165b22e69c334cb93607508d16839b120b1
ocr_sha256: 7120e076798a84bbbc9218aa384c9934181eaa0e6549f72a3e085bffdb599653
---

# CogView2: Faster and Better Text-to-Image Generation via Hierarchical Transformers

Ming Ding $^{\dagger}$ Wendi Zheng $^{\dagger}$ Wenyi Hong $^{\dagger}$ Jie Tang $^{\dagger\ddagger}$ $^{\dagger}$ Tsinghua University $^{\ddagger}$ BAAI
{dm18@mails, jietang@mail}.tsinghua.edu.cn

## Abstract

Development of transformer-based text-to-image models is impeded by its slow generation and complexity, for high-resolution images. In this work, we put forward a solution based on hierarchical transformers and local parallel autoregressive generation. We pretrain a 6B-parameter transformer with a simple and flexible self-supervised task, a cross-modal general language model (CogLM), and fine-tune it for fast super-resolution. The new text-to-image system, CogView2, shows competitive generation performance to the concurrent state-of-the-art DALL-E-2, and naturally supports interactive text-guided editing on images.

A beautiful girl is hugging a husky.

![](images/35bf5b1d69429851a4774a9bd5727bec314bd8eb58b8e44fec7fbb9234579f00.webp)

A lion teacher wearing a suit is in front of a blackboard.  
![](images/5dc63037874954ee0e4a41477ce7ec982a4c0edc5109ab63c6bf9477eb4bf9de.webp)  
A lion man is typing in the office.  
A young woman is taking photos.

A robot is riding under the blue and cloudy sky.  
![](images/f52e56f89e3ff05f2a348d03dc36201eb16846e2fa5507f164311d91ba8ab302.webp)  
Several youths are talking in a bar.

A pirate captain with a skull.  
![](images/76f4720ff64226568b14f5a72079f7e7fdb1c8d2da4238259ae5ef8aa6bfe35a.webp)  
A girl holding an oil-paper umbrella in a rainy lane.

![](images/4c0b0a9bc703fe207e86daf0e76bcbc5a78e78e3b875f4bcad365b74cfea463a.webp)

![](images/beeb766e54b1128a90a73ecf8f586e44c539f9624375c3edf84dcbcf929cf33f.webp)

![](images/27956f9985437ea4983c9452328fecb27714106e3822969731db383b63846431.webp)

![](images/f08c140a9d764fa16db8aee03a5aa6a99e09e634b0daecb263f9541008ad1844.webp)  
A magnificent church. Sketch. Mount Fuji, cherry blossom and Akita dog. Oil painting. A tiger with angel's wings.

Earth in the Eye.  
![](images/52a52266304ad84ce69e4f67f4ecfd15868ddc9ec51b1806ad3fffb85f7dba74.webp)

![](images/37e8eb6c1d6ec0826e243e9feda410a17ad396b549602cc65f1b22abacb50f67.webp)

![](images/c342962382af97065b0b329369423c92fae92f69c849bebae24073c0d5cd7900.webp)

![](images/023220373e037b03e7b23cc348b168c56f23a0adb7910d94bfe8ac855c90ec3a.webp)  
Figure 1: Text-to-Image samples from CogView2, which supports both Chinese and English. The actual input text is in Chinese, translated into English here for better understanding. Codes and a demo website will be updated at https://github.com/THUDM/CogView2.

Preprint. Under review.

## 1 Introduction

Recently, text-to-image generation has been greatly advanced by large-scale pretrained transformers, e.g. DALL-E [26] and CogView [3]. These models learn to generate image tokens in an autoregressive way. However, they also suffer from the following disadvantages:

Slow generation. Generation of autoregressive models usually is much slower than generation of non-autoregressive models, e.g. GANs $[10]$, with the same FLOPs. Instead of employing a large number of parameters, this shortcoming is mainly attributed to the nature of token-by-token generation used in the autoregressive models cannot exploit the parallel computing ability of GPUs, even after caching hidden states $[25]$. This is a significant limitation.

Expensive high-resolution training. The current large-scale pretrained models are generally based on Transformers [30], where the attention operation has both time and space complexity of $O(n^{2})$ for training sequences of length n. Within a limited budget, we face a trade-off between the number of parameters, representing the modeling power, and the resolution of the generated images. For this reason, most current text-to-image models choose a resolution of $32 \times 32$ tokens (usually $256 \times 256$ pixels) [3, 26, 11], which is far less dense than the resolution of the real photos.

Unidirectionality. For images, autoregressive models, e.g. GPTs, usually generate tokens in raster-scan order. This order shows the best perplexity during the evaluation $[7]$. However, this order makes the models unaware of the tokens below or on the right side during generation, as a result text-guided infilling is not supported. Moreover, the unidirectionality leads to a gap between the pretrained text-to-image models and vision transformers (ViTs) $[5]$ based on bidirectional masked prediction, e.g. MAE $[12]$ and SimMIM $[34]$ —limiting their application on traditional visual tasks, such as image classification and object detection.

Present Work. To overcome these defects, we first propose a simple and versatile pretraining method, a Cross-Modal general Language Model (CogLM). Our CogLM masks various types of tokens in the sequence of text and image tokens, and learns to predict them autoregressively. Specifically, (1) if we mask all the image tokens, the task becomes the same as the original CogView [3] in performing a text-to-image generation task; (2) if we mask random patches of image tokens, it works similarly to MAE as an infilling task; (3) if we mask text tokens, the task becomes image captioning.

The versatility of CogLM enables us to fine-tune a pretrained CogLM for different downstream tasks, and constructs a hierarchical model, CogView2. There are three steps in the hierarchical generation process as follows:

1. First, we generate a batch of low-resolution images (20 × 20 tokens in CogView2) using the pretrained CogLM, and then (optionally) filter out the bad samples based on the perplexity of CogLM image captioning, which is the post-selection method introduced in CogView [3].

2. The generated images are mapped into $60 \times 60$ -token images by a direct super-resolution module fine-tuned from the pretrained CogLM. We use local attention implemented by our customized CUDA kernel to reduce the training expense. The high-resolution images from this step usually have inconsistent textures and lack details.

3. These high-resolution images are refined via another iterative super-resolution module fine-tuned from the pretrained CogLM. Most tokens are re-masked and re-generated in a local parallel autoregressive (LoPAR) way, which is much faster than the original autoregressive generation.

How does CogView2 conquer the three defects? First, during pretraining the masked patch prediction task trains CogLM to handle bidirectional context, making it easy to adapt to bidirectional tasks, such as direct and iterative super-resolution. Second, the hierarchical design allows us to care only about the local coherence at a high-resolution level. In this way, the local attention can be leveraged to reduce the training expense. Third, the local parallel autoregressive generation can reduce model run times from 3,600 to 6 (1/600 only), significantly accelerating the generation of high-resolution images. CogView2 is about $10\times$ faster than the CogView (with sliding-window super-resolution) for generating images of similar resolution and better quality.

![](images/ed7aafc7ffa825bfd1feb160874e42f3a4fb381d3efc8d85375f50b8d9d3176c.webp)  
Figure 2: CogLM. (Left) The sequence consists of both text and image tokens. [B0I] (Begin-Of-Image) is the separator token. Mask regions are sampled according to different strategies. Only the second-to-last tokens in the mask regions are predicted to compute the loss. (Right) The mask will only change the attention map, not the input sequence, where rows and columns of all the masked tokens together form a low-triangle attention mask matrix.

## 2 Related Work

Text-to-image generation for arbitrary inputs is a long-held dream for many cross-modal machine-learning researchers. Most early attempts to address this challenge were based on Generative Adversarial Nets $[10]$; these include AttnGAN $[35]$, DM-GAN $[40]$, DF-GAN $[28]$, et al. Although they can perform vivid synthesis on domain-specific datasets, such as Caltech-UCSD Birds 200, general-domain datasets, such as MS COCO $[17]$, present great challenges for these methods. DALL-E $[26]$, CogView $[3]$ and similar works $[33, 8]$ leverage VQ-VAE $[29]$ to compress an image to a sequence of discrete tokens and pretrain large transformers for autoregressive generation, greatly improving results in the general domain. LAFITE $[39]$ learns to invert the pretrained CLIP $[23]$ embeddings in the shared space of text and image for text-free training. Recently, many researchers have turned to diffusion models, largely due to the slow generation defect of autoregressive models. One example is Glide $[19]$.

Non-autoregressive generation (NAR) is recently a popular topic in natural language generation—see Mask-Predict $[9]$ and GLAT $[21]$, which explores parallel decoding methods for autoregressive-like models. Generation speed was not an issue in the era when GANs dominated the image generation, but constitutes a considerable challenge for current autoregressive text-to-image models. M6-UFC $[38]$ first introduces NAR methods into the VQ-VAE framework, and similar ideas are adopted by VQ-diffusion $[11]$ and MaskGIT $[1]$. A possible drawback of pure NAR methods is that tokens sampled at the meantime might lead to global inconsistency in later steps during the generation of complex scenes. Our method introduces a hierarchical design to combine the consistency merit of autoregressive models and the speed advantage of NAR methods.

## 3 Method

### 3.1 The Cross-Modal General Language Model

While previous self-supervised pretext tasks often target at mask prediction in the computer vision $[34, 12]$, our approach pursues a unification of autoregressive generation and bidirectional context-aware mask prediction.

In NLP, the General Language Model (GLM) [6] suggests changing the direct mask prediction into blockwise autoregressive generation. However, directly applying it to images would result in redundancy. For instance, the sizes of the masked image patches are fixed, thus we do not need the capacity of filling blocks of indefinite length as in NLP. Moreover, GLM inserts a sentinel token for each mask region to predict its first token, which greatly increases the sequence length thus restricts the usage of 2D local attention.

Based on the analysis above, we present a simpler and more general language model for both text and image data—Cross-modal general Language Model (CogLM). As shown in Figure 2, CogLM takes as input a concatenation of text and images tokenized by icetk $^{1}$ (See § 3.2), whose dictionary contains 20,000 image tokens and 130,000 text (both Chinese and English) tokens. Formally, let $t = [t_{1}, ..., t_{M}]$ be the text tokens and $im = [im_{1}, ..., im_{N^{2}}]$ be the image tokens, where M and $N^{2}$ are the lengths of text and image tokens respectively.

The crucial step in CogLM is to sample k mask regions $R = \{[l_{0}, r_{0}], ..., [l_{k}, r_{k}]\}$ according to various strategies. In practice, the following two strategies are used:

\- (Text-to-Image GPT) The input sequence is x = [t [BOI] im]. We mask all the image tokens, which is similar to the pretraining task of CogView [3].

\- (A Combination of Mask Prediction and Image Captioning) The input sequence is $\mathbf{x} = [im_0\ldots im_i\ldots im_j\ldots im_{N^2}$ [BOE/C] t], where [BOE], [BOC] are separators meaning beginning-of-English and beginning-of-Chinese used for the corresponding language. we mask random patches and the text tokens. Ideally, the two tasks should be separated; but we combine them together for training efficiency.

Instead of replacing the tokens in the mask regions as [MASK], we make no change in the input but build an attention mask A based on the mask regions. All tokens outside mask regions are seen as context and can be attended to by all other tokens. A token in mask regions can only be attended to by the tokens in mask regions and behind it. Specifically,

$$
A [ i, j ] = \left\{ \begin{array}{l l} 1, & \text { if } \forall   [ l _ {u}, r _ {u} ] \in R, j \notin [ l _ {u}, r _ {u} ], \\ 1, & \text { if } j \leq i \text { and } \exists   u, v (\text { indices }), i \in [ l _ {u}, r _ {u} ] \in R, j \in [ l _ {v}, r _ {v} ] \in R, \\ 0, & \text { else }. \end{array} \right.\tag{1}
$$

Figure 2 shows an example of the attention mask matrix of two mask regions.

In the mask regions, the model learns to predict the next token. The loss function can be written as follows:

$$
L = \frac {- 1}{\sum_ {u} r _ {u} - l _ {u}} \sum_ {v} \sum_ {i = l _ {v}} ^ {r _ {v} - 1} \log p (x _ {i + 1} | x _ {\leq i}, x _ {c o n t e x t}),\tag{2}
$$

where the $x_{context}$ denotes the tokens outside the mask regions.

A fox is siting on the books.

Infilling. Note that the first token in each mask region is not predicted during training. This feature seems to disable CogLM from image infilling or cloze filling in natural language, but this problem actually has a simple solution. During inference, we can move the last context token before each mask region into it, as illustrated in Figure 3. Although these moved tokens becomes blind spots for mask regions before them, they have few negative effects in practice. To further avoid this minor influence and fully maintain the context information, we deal with each mask region individually. For each region, we move only the last context token before this region, and keep all the known tokens outside the mask regions. Thus, we cannot use the cached hidden states from the previous region, slightly slowing down the multi-region infilling.

![](images/029c9e3f682e761dd7917f1caae37d80dc32625208514497a0a987842c7aa6a0.webp)  
Figure 3: Image Infilling of CogLM. Tokens (viewed as patches) in light green mean mask regions.

Advantages over GPT [22], GLM [6] and MAE [12]. (GPT) The main advantage over GPT is that the modeling of bidirectional

contexts is considered in CogLM, which will benefit many tasks relying on global information, e.g. super-resolution in the next section and image classification. The importance of bidirectional context has been verified in the comparison of BERT $[2]$ and GPT on GLUE $[31]$. (GLM) The main advantage over GLM is simplicity. To unify the generation and bidirectional understanding, GLM needs to define many new special tokens and a new type of position embedding, insert a sentinel for each mask region and change the order of input tokens. It destroys the spatial relevance in the image data and excludes the possibility of using 2D local attention or convolution. (MAE) MAE is designed for self-supervised learning on pure image data and is not ready for generation. Even without text, CogLM is more parameter-efficient, because MAE is an encoder-decoder structure. A considerable part of parameters in encoders and decoders are learned for the same function, e.g. extracting basic features from inputs.

### 3.2 Pretraining

As we have introduced CogLM as a general pretraining framework, in this section, we will describe the details and hyperparameters of our pretrained CogLM.

Tokenization. We have developed a unified tokenizer icetk of Image, Chinese and English. As shown in DebertaV2 [13], a large vocabulary (128,000 tokens) offers many benefits. For text, we extract a bilingual vocabulary of 130,000 tokens in icetk and explicitly classify them as Chinese, English, Common or Rare Symbols, so that we can specify the generated language via a sampling mask. The image tokenizer is a 20,000-token first-stage VQ-VAE [29], largely following the tokenizer in CogView [3]. Inspired by Esser et al. [7], a term of perceptual loss [37] is added to the reconstruction loss, significantly improving reconstruction performance. (See Appendix for details.)

Transformer. The backbone of our pretrained CogLM is a Transformer with Sandwich LayerNorm $[3]$. The model has 6 billion parameters (48 layers, hidden size 3072, 48 attention heads), trained for 300,000 iterations in FP16 with batch size 4,096. The sequence length is 512, consisting of 400 image tokens, 1 separator and up to 111 text tokens.

Masking Strategy. We randomly select a sampling strategy for each training sample. For the mask prediction strategy, the analysis from SimMIM [34] exhibits the great importance of mask percentage and patch distribution. We follow their results to sample $4 \times 4$ token patches at random until 75% of the tokens are in the mask regions. For bilingual samples, we randomly choose one of the languages during training.

### 3.3 Hierarchical Generation

Although the pretrained CogLM can generate images from text, the resolution is only $20 \times 20$ tokens ( $160 \times 160$ pixels). The short sequence is intentional, for fast generation. The versatility of CogLM allows us to fine-tune it into super-resolution models. The whole hierarchical pipeline makes up our CogView2 system.

Direct super-resolution. In this step, we want a model to map a generated low-resolution image token sequence $im^{0} \in [0, 20000)^{20 \times 20}$ to a higher-resolution sequence $im^{1} \in [0, 20000)^{60 \times 60}$. We fine-tune the pretrained CogLM into an encoder-decoder architecture. The input of the encoder is the $20 \times 20$ sequence of generated image tokens, and the input of the decoder is just a $60 \times 60$ sequence of [MASK]. We do not follow the original transformer [30] to add a cross-attention layer, instead we make the tokens in the decoder attend both local tokens in decoder and encoder. This cross-resolution local attention is implemented via a customized CUDA kernel introduced in section 4.2. Both encoder and decoder are initialized using the pretrained CogLM. In practice, we find it enough to only fine-tune the weights of the attention layers in the decoder, so that we can fix and share the other parameters between the encoder and decoder to reduce the memory consumption.

Although direct mapping is a traditional practice for super-resolution—e.g. SRCNN [4]—it is hardly qualified as generation; it focuses more on texture transformation. The loss function of direct mapping is token-based or pixel-based (MAE), meaning that it predicts or maximizes the marginal distribution $p(im_{i}^{1}|\mathbf{im}^{0})$ for each token i instead of $p(\mathbf{im}^{1}|\mathbf{im}^{0})$. As we use cross-entropy loss and a multinomial sampling during generation, we get

$$
\mathbf {i m} ^ {1} = \left[ i m _ {1} ^ {1}, \dots , i m _ {6 0 \times 6 0} ^ {1} \right], i m _ {i} ^ {1} \sim p _ {\theta} \left(i m _ {i} ^ {1} \mid \mathbf {i m} ^ {0}\right), i m _ {i} ^ {1} \text {   and   } i m _ {j} ^ {1} \text {   are   independent   if   } i \neq j.\tag{3}
$$

Therefore, we need to refine $im^{1}$ using another module.

![](images/c7eed4e2d52b580b528bb47bb9226ca3eae066eec828a28f14ab4e3796d9aac6.webp)  
Figure 4: Super-resolution modules. Low-resolution images are mapped into high-resolution images via the direct super-resolution module. In each snapshot during the iterative super-resolution, all tokens of the same color are generated at the same time. All the local windows work in parallel.

Iterative super-resolution. In this step, we aim to refine the initial high-resolution sequence $im^{1}$ into a better one $im^{2}$. The working principle of the refinement is to break the independence of the generated tokens, while keeping the parallelism. Thus, we propose a local parallel autoregressive (LoPAR) approach.

The motivation of LoPAR is that the hierarchical process frees us from global dependence. As long as we maintain 25% – a ratio from MAE [12] – random tokens as context, it is sufficient to recover the global scene of the image. If the re-generated tokens are coherent locally with 25% kept tokens, global coherence is also guaranteed. We mask 75% of the tokens of im $^{1}$ and assume that there is a local window size $\sigma$,

$$
p \left(\mathbf {i m} _ {i} ^ {2} \mid \mathbf {i m} ^ {1}\right) = p \left(\mathbf {i m} _ {i} ^ {2} \mid \left\{\mathbf {i m} _ {j} ^ {1} \mid \operatorname{dist} (i, j) <   \sigma \text {   and   } j \text {   is   not   masked. } \right\}\right),\tag{4}
$$

$$
p (\mathbf {i m} _ {i} ^ {2} | \mathbf {i m} ^ {1}, \mathbf {i m} _ {j} ^ {2}) = p (\mathbf {i m} _ {i} ^ {2} | \mathbf {i m} ^ {1}) \text {   if   } \mathrm{dist} (i, j) > \sigma ,\tag{5}
$$

so that local attention is sufficient and tokens from different local windows can be generated in parallel. To further increase the parallelism, we find the local inconsistency usually occurs when directly adjacent (vertically or horizontally) tokens are generated at the same time. We factorize the generation process into different iterations diagonally as in Figure 4 and below:

$$
p (\mathbf {i m} ^ {2} | \mathbf {i m} ^ {1}) = \prod_ {k = 0} ^ {2 \sigma - 1} \bigl (\prod_ {i} ^ {\text { row } (i) + \text { col } (i) = k} p (\mathbf {i m} _ {i} ^ {2} | \mathbf {i m} ^ {1}, \{\mathbf {i m} _ {j} ^ {2} \mid \text { row } (j) + \text { col } (j) <   k \}) \bigr),\tag{6}
$$

where $\operatorname{row}(i)=\left\lfloor\frac{i-1}{60}\right\rfloor\bmod\sigma$ and $\operatorname{col}(i)=(i-1)\bmod\sigma$ are the indices of row and column in the local window.

To implement the iterative super-resolution module, we fine-tune the pretrained CogLM for 20,000 iterations into a BERT-style masked prediction model on $60 \times 60$ -token sequences with local attention. The mask ratio is sampled from $\{0.2, 0.4, 0.6, 0.8, 0.9\}$ for each sample. During inference, we set the local window size to $\sigma = 6$ and compress the iterative process from $2\sigma - 1$ to 6 iterations by arranging the unmasked tokens and merging the first and final iterations $^{2}$.

## 4 Plug-in Improved Techniques for Transformers

### 4.1 Cluster Sampling

In autoregressive generation, the sampling strategy over the predicted distribution of the tokens is crucial. Top-k or top-p (nucleus) sampling $[14]$ are the most common strategies, but suffer from an incomplete truncation problem.

The vocabulary of the image tokens is learned by VQVAE [29], where the embeddings of some tokens are very similar. To represent the frequent patterns at a finer granularity, we use a large vocabulary of 20,000 tokens, three times larger than that of the previous works [26, 3], further exacerbating the situation. For instance, there are about 42 tokens basically “white” in icetk, which show subtle differences only when connected to some other tokens. Although the sum of the probabilities of these “white” tokens might be large enough, most of them could be filtered by top-k sampling. Figure 5 illustrates the problem.

![](images/97551ce209f78bd8cf5373a06806d43b8704d1e7a0fddc1a1c6b10e8adfa515b.webp)  
Figure 5: (Best viewed in color.) Incomplete truncation. The same color indicates very similar embeddings of the tokens. The hard truncation of top-k sampling twists the proportion between blue, green and red tokens.

To solve the incomplete sampling problem, we propose cluster sampling. We group the 20,000 tokens into 500 clusters via K-means [18] based on their vectors in VQVAE. During sampling, we first sample a cluster using top-k sampling based on the sum of probabilities of tokens in the clusters, and then sample in the cluster. All the tokens within a cluster are treated as a whole and will be filtered or kept together, alleviating the incomplete and will be filtered or kept together, alleviating the incomplete truncation problem.

### 4.2 Local Attention

Locality is one of the most important properties of image data. Local operations, e.g. convolution, dominated the visual computing before ViTs [5]. Even attention in the ViTs mainly deals with the interactions between local tokens [24]. We find it possible to fine-tune the pretrained CogLM using local attention and textual attention, which is generally compatible with the global attention weights from pretraining. However, 2D local attention cannot be implemented efficiently using high-level framework, e.g. Pytorch [20]. We develop a customized CUDA kernel to support both 2D local attention, 2D autoregressive local attention and cross-resolution local attention. In the CUDA kernel implementation, we can save half of the computation in the matrix multiplication and do not need a causal attention mask for the autoregressive attention. In the super-resolution modules, we use local attention with the receptive field (RF) of $9 \times 9$. Figure 6 show the benchmark for a single-head attention with hidden size 64 on a A100 GPU. The advantage of our method will be more obvious in autoregressive scenarios, which is up to $40 \times$ faster and consumes $1\%$ memory than global attention on 4,096 sequences.

![](images/521f75751b357a65cfef3f31fb21b4a642f69e5d69357652d995a27bb4b0d8ab.webp)

![](images/ee7e037d09c06e35b56d9d6c29d98aeab2244753b8762652f1b95e99eb33ad1f.webp)  
Figure 6: Comparison between CUDA kernel-based local attention, full attention, and Pytorch implementation based on the unfold (im2col [15]) operation. The hidden size in the benchmark is 64.

### 4.3 Upweighting Textual Attention

Most text-image pairs are weakly relevant in the large training data of CogLM. Even the model perfectly fits the data, it should have a considerable probability to generate irrelevant images. To strengthen the relevance, we leverage the explainability of the attention operation. We add a constant c to the attention scores from any token to the text tokens: (The attention mask is omitted for simplicity)

$$
\text { Attention } (Q, K, V, A) = \text { softmax } (\frac {Q ^ {T} K}{\sqrt {d}} + [ \underbrace {c \ldots c} _ {\text { text   part }} \underbrace {0 \ldots 0} _ {\text { image   part }} ]) V.\tag{7}
$$

This technique costs ignorable time consumption but largely improves the textual relevance of the generated images. In practice, c < 3 will not influence the quality of the images.

## 5 Experiments

### 5.1 Dataset

Our dataset for pretraining contains about 30 million text-image pairs, mostly overlapping with that of CogView [3]. We filter about 5 million text-image pairs from the CogView dataset with some keywords, e.g. “abstract” and “texture”, because they are mostly background images used for design. These images consist of repeating patterns and contribute little to text-to-image generation. We then replenish the dataset with 5 million tag-image pairs. About half the text is translated from English, and both Chinese and English text are kept to train our bilingual CogLM. Only the images whose resolution is at least $480 \times 480$ are used to train the super-resolution modules.

### 5.2 Machine Evaluation

To compare with previous and concurrent works, we follow the most popular benchmark originated from DALL-E [26], Fréchet Inception Distances and Inception Scores evaluated on MS-COCO [17]. 30,000 captions from the validation set are sampled to evaluate the FID. Since each image in COCO has up to 5 different captions, we carefully select the sampled captions to describe different images. We generate 16 samples for each caption (translated into Chinese), and select the best one with the lowest caption perplexity (the Caption Score in [3]). Note that FID is not the perfect metric to evaluate CogView2 because (1) the advantage of CogView2 is to generate high-resolution images, but we need to resize the images back to $256 \times 256$ for meaningful comparison. (2) There are mistakes when translating English captions into Chinese. (3) Our training data contain many single-object images, which are quite different from those in the distribution of COCO (common objects in context).

Table 1: Machine Evaluation Results on MS-COCO. (Downsampling CogView2 images to $256 \times 256$.) “\*” means fine-tuning on MS-COCO. “– technique” is the ablation study without this technique. CogView2 achieves the best blurred FIDs over all comparable methods.

<table><tr><td>Model</td><td>FID-0</td><td>FID-1</td><td>FID-2</td><td>FID-4</td><td>FID-8</td><td>IS</td></tr><tr><td>AttnGAN* [35]</td><td>35.2</td><td>44.0</td><td>72.0</td><td>108.0</td><td>100.0</td><td>23.3</td></tr><tr><td>DM-GAN* [40]</td><td>26.0</td><td>39.0</td><td>73.0</td><td>119.0</td><td>112.3</td><td>32.2</td></tr><tr><td>DF-GAN* [28]</td><td>26.0</td><td>33.8</td><td>55.9</td><td>91.0</td><td>97.0</td><td>18.7</td></tr><tr><td>DALL-E [26]</td><td>27.5</td><td>28.0</td><td>45.5</td><td>83.5</td><td>85.0</td><td>17.9</td></tr><tr><td>CogView [3]</td><td>27.1</td><td>19.4</td><td>13.9</td><td>19.4</td><td>23.6</td><td>18.2</td></tr><tr><td>XMC-GAN* [36]</td><td>9.3</td><td>-</td><td>-</td><td>-</td><td>-</td><td>30.5</td></tr><tr><td>NÜWA* [33]</td><td>12.9</td><td>13.8</td><td>15.7</td><td>19.3</td><td>24</td><td>27.2</td></tr><tr><td>LAFITE [39]</td><td>26.9</td><td>23.0</td><td>18.7</td><td>15.7</td><td>14.8</td><td>26.0</td></tr><tr><td>Make-A-Scene* [8]</td><td>7.55</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>DALL-E-2 [27]</td><td>10.9</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CogView2</td><td>24.0</td><td>19.7</td><td>16.8</td><td>17.2</td><td>17.2</td><td>22.4</td></tr><tr><td>– clustering sampling</td><td>36.4</td><td>32.4</td><td>28.9</td><td>28.5</td><td>30.4</td><td>18.8</td></tr><tr><td>– attention upweighting</td><td>24.6</td><td>20.4</td><td>17.5</td><td>17.9</td><td>18.9</td><td>21.1</td></tr><tr><td>CogView2*</td><td>17.5</td><td>13.4</td><td>10.9</td><td>10.6</td><td>10.4</td><td>25.2</td></tr></table>

The results of machine evaluation are demonstrated in Table 1. We find that fine-tuning CogLM on the MS-COCO dataset will largely improve the FID. During our fine-tuning, FID diminishes from 24.0 (0 iteration)→19.2 (2,500 iterations)→17.5 (7,500 iterations). However, we find that the quality (human evaluation) of generation deteriorates. Though the style is similar to COCO, the generation is not as accurate as for the non-fine-tuned version, which also corresponds to the scores in human evaluation in Figure 7.

### 5.3 Human Evaluation

As the most persuasive metric, we conduct a large-scale human evaluation following the setting in CogView $[3]$ (See Appendix for details). The experiments include a total of 4,600 groups of comparison on COCO captions between some public available text-to-image works, including DFGAN $[28]$, LAFITE $[39]$, CogView $[3]$, CogView2 (including its finetuned version on COCO) and the recovered ground truth after VQVAE. Note that the VQVAE in CogView2 is much better than that in CogView, which makes the recovered ground truth a stronger upper bound. The results are demonstrated in Figure 7. An intriguing finding is that the finetuned CogView2, although with much better FID, performs worse than the original model. We guess that the model might fit the style of complex scenes in COCO, but the generated samples with isolated subjects could be preferred by the annotators.

![](images/a338852298a40ce7324d59407cb1a4715c8effc4898c76919587837d927e3b7c.webp)

![](images/be82f193ff29c34367a0e484ae90ed0f63073ca5543f44b43bea080e04ef8f42.webp)

![](images/1221f982f7f9f4a236415dfbde86b57e8814b290ff031893092bcab4a6e9e888.webp)  
Figure 7: The results of human evaluation. CogView2 performs the best in all the aspects.

## 6 Discussion

Autoregressive or Diffusion? Although GPTs achieved great success in text generation, diffusion models are becoming increasingly popular in image generation. Here we compare diffusion models with autoregressive models from the aspect of speed, the largest disadvantage of the autoregressive models discussed in the section 1. With the same architecture, diffusion models require more FLOPs but have a high degree of parallelism. They can also make a trade-off between the quality and time consumption by manually scheduling the stride of sampling. For example, Glide [19] samples 250 diffusion steps for evaluation, and 27 steps for interactive sampling, to reduce the latency to 15s. Autoregressive models must generate the image token-by-token, but our LoPAR can upsample the image with a high parallelism degree, so that (potentially) we can reduce the time cost by introducing more hierarchies to design models much faster than diffusion models.

Comparison between DALL-E-2 and CogView2. DALL-E-2 [27] is a recently released concurrent work for text-to-image generation on $1024 \times 1024$ resolution. Although its probabilistic model and architecture are quite different from those of CogView2, they share the same spirit – hierarchical generation. CogView2 is able to synthesize similar scenes according to the limited demos of DALL-E-2, e.g. “lion teacher” (Figure 1) vs. “panda scientist” (DALL-E-2), even though CogView-2 is trained only about 5% of the total data used by DALL-E-2. Its main difference compared to CogView2 is a third-level super-resolution and a “zeroth”-level image prior generation. Since to train a third-level super-resolution is resource-consuming and slightly engineering, we leave it for future work.

## 7 Conclusion

The breakthrough in the text-to-image domain is made by autoregressive models. However, the slow generation and high complexity hinder researchers attempts to improve the quality in this direction. In this paper, we put forward an approach based on hierarchical transformers to help autoregressive models remedy these disadvantages, and bridge the gap between text-to-image pretraining and recent visual representation learning methods.

Broader Impact. The advancement of text-to-image generation, especially text-guided image editing, will ease the creative efforts of artists and designers, while also causing a risk of misinformation, leading to permanent damages to the reliability of web photos. However, it is possible to train a classifier to distinguish the real and CogView2-generated images according to the texture features.

## Acknowledgments and Disclosure of Funding

We would like to thank Zhao Xue and Sha Yuan for the help on collecting the dataset, Hanxiao Qu for maintaining the machines, and Yue Cao and Chang Zhou for their useful discussion, Zhendong Zhang for releasing an initial version of CUDA local attention and the computational resources supported by BAAI.

## References

[1] H. Chang, H. Zhang, L. Jiang, C. Liu, and W. T. Freeman. Maskgit: Masked generative image transformer. arXiv preprint arXiv:2202.04200, 2022.

[2] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova. Bert: Pre-training of deep bidirectional transformers for language understanding. arXiv preprint arXiv:1810.04805, 2018.

[3] M. Ding, Z. Yang, W. Hong, W. Zheng, C. Zhou, D. Yin, J. Lin, X. Zou, Z. Shao, H. Yang, et al. Cogview: Mastering text-to-image generation via transformers. Advances in Neural Information Processing Systems, 34, 2021.

[4] C. Dong, C. C. Loy, K. He, and X. Tang. Learning a deep convolutional network for image super-resolution. In European conference on computer vision, pages 184–199. Springer, 2014.

[5] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly, et al. An image is worth 16x16 words: Transformers for image recognition at scale. arXiv preprint arXiv:2010.11929, 2020.

[6] Z. Du, Y. Qian, X. Liu, M. Ding, J. Qiu, Z. Yang, and J. Tang. All nlp tasks are generation tasks: A general pretraining framework. arXiv preprint arXiv:2103.10360, 2021.

[7] P. Esser, R. Rombach, and B. Ommer. Taming transformers for high-resolution image synthesis. arXiv preprint arXiv:2012.09841, 2020.

[8] O. Gafni, A. Polyak, O. Ashual, S. Sheynin, D. Parikh, and Y. Taigman. Make-a-scene: Scene-based text-to-image generation with human priors. arXiv preprint arXiv:2203.13131, 2022.

[9] M. Ghazvininejad, O. Levy, Y. Liu, and L. Zettlemoyer. Mask-predict: Parallel decoding of conditional masked language models. In Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP), pages 6112–6121, 2019.

[10] I. J. Goodfellow, J. Pouget-Abadie, M. Mirza, B. Xu, D. Warde-Farley, S. Ozair, A. Courville, and Y. Bengio. Generative adversarial networks. arXiv preprint arXiv:1406.2661, 2014.

[11] S. Gu, D. Chen, J. Bao, F. Wen, B. Zhang, D. Chen, L. Yuan, and B. Guo. Vector quantized diffusion model for text-to-image synthesis. CoRR, abs/2111.14822, 2021.

[12] K. He, X. Chen, S. Xie, Y. Li, P. Dollár, and R. B. Girshick. Masked autoencoders are scalable vision learners. CoRR, abs/2111.06377, 2021.

[13] P. He, X. Liu, J. Gao, and W. Chen. Deberta: Decoding-enhanced bert with disentangled attention. arXiv preprint arXiv:2006.03654, 2020.

[14] A. Holtzman, J. Buys, L. Du, M. Forbes, and Y. Choi. The curious case of neural text degeneration. arXiv preprint arXiv:1904.09751, 2019.

[15] Y. Jia, E. Shelhamer, J. Donahue, S. Karayev, J. Long, R. Girshick, S. Guadarrama, and T. Darrell. Caffe: Convolutional architecture for fast feature embedding. In Proceedings of the 22nd ACM international conference on Multimedia, pages 675–678, 2014.

[16] T. Kudo. Subword regularization: Improving neural network translation models with multiple subword candidates. arXiv preprint arXiv:1804.10959, 2018.

[17] T.-Y. Lin, M. Maire, S. Belongie, J. Hays, P. Perona, D. Ramanan, P. Dollár, and C. L. Zitnick. Microsoft coco: Common objects in context. In European conference on computer vision, pages 740–755. Springer, 2014.

[18] J. MacQueen et al. Some methods for classification and analysis of multivariate observations. In Proceedings of the fifth Berkeley symposium on mathematical statistics and probability, volume 1, pages 281–297. Oakland, CA, USA, 1967.

[19] A. Nichol, P. Dhariwal, A. Ramesh, P. Shyam, P. Mishkin, B. McGrew, I. Sutskever, and M. Chen. Glide: Towards photorealistic image generation and editing with text-guided diffusion models. arXiv preprint arXiv:2112.10741, 2021.

[20] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, et al. Pytorch: An imperative style, high-performance deep learning library. Advances in neural information processing systems, 32, 2019.

[21] L. Qian, H. Zhou, Y. Bao, M. Wang, L. Qiu, W. Zhang, Y. Yu, and L. Li. Glancing transformer for non-autoregressive neural machine translation. In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pages 1993–2003, 2021.

[22] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, and I. Sutskever. Language models are unsupervised multitask learners. OpenAI blog, 1(8):9, 2019.

[23] A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal, G. Sastry, A. Askell, P. Mishkin, J. Clark, et al. Learning transferable visual models from natural language supervision. arXiv preprint arXiv:2103.00020, 2021.

[24] M. Raghu, T. Unterthiner, S. Kornblith, C. Zhang, and A. Dosovitskiy. Do vision transformers see like convolutional neural networks? Advances in Neural Information Processing Systems, 34, 2021.

[25] P. Ramachandran, T. L. Paine, P. Khorrami, M. Babaeizadeh, S. Chang, Y. Zhang, M. A. Hasegawa-Johnson, R. H. Campbell, and T. S. Huang. Fast generation for convolutional autoregressive models. arXiv preprint arXiv:1704.06001, 2017.

[26] A. Ramesh, M. Pavlov, G. Goh, S. Gray, C. Voss, A. Radford, M. Chen, and I. Sutskever. Zero-shot text-to-image generation. arXiv preprint arXiv:2102.12092, 2021.

[27] A. Ramesh, P. Dhariwal, A. Nichol, C. Chu, and M. Chen. Hierarchical text-conditional image generation with clip latents. arXiv preprint arXiv:2204.06125, 2022.

[28] M. Tao, H. Tang, S. Wu, N. Sebe, F. Wu, and X.-Y. Jing. Df-gan: Deep fusion generative adversarial networks for text-to-image synthesis. arXiv preprint arXiv:2008.05865, 2020.

[29] A. van den Oord, O. Vinyals, and K. Kavukcuoglu. Neural discrete representation learning. In Proceedings of the 31st International Conference on Neural Information Processing Systems, pages 6309–6318, 2017.

[30] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need. arXiv preprint arXiv:1706.03762, 2017.

[31] A. Wang, A. Singh, J. Michael, F. Hill, O. Levy, and S. Bowman. Glue: A multi-task benchmark and analysis platform for natural language understanding. In Proceedings of the 2018 EMNLP Workshop BlackboxNLP: Analyzing and Interpreting Neural Networks for NLP, pages 353–355, 2018.

[32] Z. Wang, E. P. Simoncelli, and A. C. Bovik. Multiscale structural similarity for image quality assessment. In The Thrity-Seventh Asilomar Conference on Signals, Systems & Computers, 2003, volume 2, pages 1398–1402. Ieee, 2003.

[33] C. Wu, J. Liang, L. Ji, F. Yang, Y. Fang, D. Jiang, and N. Duan. N\" uwa: Visual synthesis pre-training for neural visual world creation. arXiv preprint arXiv:2111.12417, 2021.

[34] Z. Xie, Z. Zhang, Y. Cao, Y. Lin, J. Bao, Z. Yao, Q. Dai, and H. Hu. Simmim: A simple framework for masked image modeling. CoRR, abs/2111.09886, 2021.

[35] T. Xu, P. Zhang, Q. Huang, H. Zhang, Z. Gan, X. Huang, and X. He. Attingan: Fine-grained text to image generation with attentional generative adversarial networks. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 1316–1324, 2018.

[36] H. Zhang, J. Y. Koh, J. Baldridge, H. Lee, and Y. Yang. Cross-modal contrastive learning for text-to-image generation. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 833–842, 2021.

[37] R. Zhang, P. Isola, A. A. Efros, E. Shechtman, and O. Wang. The unreasonable effectiveness of deep features as a perceptual metric. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 586–595, 2018.

[38] Z. Zhang, J. Ma, C. Zhou, R. Men, Z. Li, M. Ding, J. Tang, J. Zhou, and H. Yang. M6-ufc: Unifying multi-modal controls for conditional image synthesis. arXiv preprint arXiv:2105.14211, 2021.

[39] Y. Zhou, R. Zhang, C. Chen, C. Li, C. Tensmeyer, T. Yu, J. Gu, J. Xu, and T. Sun. Lafite: Towards language-free training for text-to-image generation. arXiv preprint arXiv:2111.13792, 2021.

[40] M. Zhu, P. Pan, W. Chen, and Y. Yang. Dm-gan: Dynamic memory generative adversarial networks for text-to-image synthesis. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 5802–5810, 2019.

## A Details of the Tokenizers

Here we introduce more details about our unified tokenizer, icetk.

### A.1 Text Tokenizer

The text tokenizer is trained based on the sentencepiece $^{3}$ (unigram algorithm [16]) on a mixed corpus of both English and Chinese. The corpus consists of 25GB plain text – half English, half Chinese. We divide the extracted tokens into four categories: common, English, Chinese, and special, by carefully selection according their unicode encoding, and assign them with consecutive ID numbers.

The dictionary size of icetk is 150,000. The first 20,000 tokens are image tokens (discussed below). There are 100 common tokens, including punctuations, numbers and self-defined tokens, e.g. <unk>. The No. 20,100 to No. 83,822 tokens are English tokens and the No. 83,823 to No. 145,653 tokens are Chinese tokens. The rest are special tokens, e.g. $\alpha$. We can disable the generation of part of tokens via a sampling mask, e.g. only generating English tokens for image captioning.

$^{3}$ http://github.com/google/sentencepiece

### A.2 Image Tokenizer

![](images/5aa9cea26a7e08bfc3570476319253f3ea6336e904f4c4c1f583b7609c11f988.webp)  
(a) original image (256×256 pixels)

![](images/26749b5acc32166532b65c828aaf1ff2002ca85223fd81b4c42d700858249a9e.webp)  
(b) L1 loss + MS-SSIM

![](images/83bc29dfaad306fb77e3c85f024addd48ab8df613315d150524ff22344afcec6.webp)  
(c) L1 loss+MS-SSIM +Perceptual loss

![](images/4f592bdbb91643c89b50ca6fa40b154f867b9b6e90df7518d5c5f9fd00e4d7bc.webp)  
(d) L1 loss+MS-SSIM +Perceptual loss + GAN

Figure 8: Comparison between the reconstruction (8× compression) with image tokenizers trained with different losses. (d) can be seen as a reproduction of VQGAN [7]. We can find that the perceptual loss (c) improve the quality over (b). VQGAN (d) reconstructs images with more details, but sometimes not very accurate, e.g. the mouth in the example.

The image tokenizer is a multi-compression-rate VQVAE $^{4}$. The main differences between the image tokenizer of CogView2 and that of CogView are mainly the perceptual loss and the multi-compression-rate design. The perceptual loss [37] is proposed to measure the matching degree of the human

$^{4}$ The term “VQVAE” originally [29] refers to the whole process of compression of discrete latent variables (the first stage) and the autoregressive modeling of the prior (the second stage). In this paper, we refer the term “VQVAE” only to the first stage for simplicity.

![](images/379c94540c4a96e7b4179d29d3e7dde1aa3ce5eea2fee49ea8d4b665eb2c3aa3.webp)  
Figure 9: The illustration of our multi-compression-rate design. We find the pooling operation performs best as the DownSample layers.

A boy is hugging a Shiba Inu.

Original Images

![](images/33ad460623c3068dc6c9b12ccd6c1e2f3e3744e483a4b1658a4350925e4aa998.webp)  
Woman's face.

![](images/5bb298ccbe21dac0f58c8a88e3512dcaa61593d9f0cf5e1d8067ff80aed18f48.webp)  
A girl holding a flower.

![](images/54dd0484712456d0e98cf5fb0a35bb225c5ec294e37d41e7545240bde37e3d2a.webp)

Text-guided
infilling

![](images/92ef2c39a4182836fab6969cc81cbd8348b971a8f28c180c92c71314072ae14b.webp)  
(a) Right-bottom filling.

![](images/69c1d8a9f6caeae5ff1bc4ecb769350c70b0ad7396903486ca17ea470e141eb6.webp)  
(b) unrelated context

![](images/2d1922344a3b8d03dd90882b8905f1a47c88bd54bf466a16cad994f74b67a5d2.webp)  
(c) contextual coherence from all the directions.  
Figure 10: Examples of text-guided infilling. (a) The traditional right-bottom filling. This is also supported by ordinary GPTs, but GPT-based models cannot see the right-bottom context as in (c) during generation. (b) Generating objects in an unrelated context. (c) CogView2 can keep the coherence from all the directions, e.g. the face on the top and the fingers at the bottom.

perception and the texture of a given image. VQGAN [7] uses it as one of the loss term for GAN training. We surprisingly find that the perceptual loss might account for the majority of the texture improvement of VQGAN over the VQVAE. However, VQGAN, although proved to achieve better FID, sometimes produces bad cases on important elements of the images, e.g. the face. Figure 8 shows an example for comparison between the methods. Therefore, we finally determine to use the $L_{1}$, MS-SSIM [32] and perceptual loss to train a VQVAE as the image tokenizer as follows,

$$
L _ {r e c} (x) = | x - \hat {x} | + \text { MS - SSIM } (x, \hat {x}) + \text { Perceptual - Loss } (x, \hat {x}),
$$

where $\hat{x}$ is the recovered output after the VQVAE.

The multi-compression-rate design means that our image tokenizer can compress the image with different compression rates, specifically $4^{2} \times, 8^{2} \times$ or $16^{2} \times$. Although all of our experiments in CogView2 only use the $8^{2} \times$ compression rate, i.e., $160^{2} \rightarrow 20^{2}$ and $480^{2} \rightarrow 60^{2}$. We implement it by training three image tokenizer with a shared dictionary and low-level-layer parameters, which is illustrated in Figure 9. The architecture basically follows the released VQGAN [7] with self-attention layers. We train the model on ImageNet to convergence.

## B High-resolution Text-guided Infilling

Although CogLM in nature supports text-guided infilling as illustrated in Figure 3, we find that for small patches, the model tends to only consider the coherence of context and ignore the text, because the granularity of the CogLM is only $20 \times 20$. Our solution is to magnify the region to an appropriate size and then run the infilling and super-resolution. Specially, the process can be divided into the following steps:

1. Calculate the square bounding box of the given mask region.

2. Scale the size of the bounding box by 1.4 (as a default hyperparameter).

3. If the box already covers the whole image, run the normal completion by CogLM and super-resolution; else magnify the patch in the boxed region to $480 \times 480$, run the normal completion by CogLM and super-resolution only for this region, and scale the result back to the original size.

4. Replace the masked region to the generated results.

5. Tokenize the resulted image and de-tokenize it immediately to keep the coherence at the edge of the masked region.

We show a few examples of text-guided infilling in Figure 10. The examples show the potential of CogView2 on the applications like portrait editing.

## C Details about Human Evaluation

We follow the setting of CogView $[3]$ to conduct human evaluation. 50 captions from MS COCO are randomly selected. The evaluators need to score each image (from 1 to 5) from three aspects: the image clarity, the texture quality and the relevance to the caption, and give an overall score from 1 to 10. The evaluators are also asked to select the best one from the images.

We recruited 100 evaluators, and 92 of them finally finished the tasks. Each evaluator will score 300 images and get paid with 75 yuan. The screenshot for the evaluation website are shown in Figure 11. We also find a very small part of participants did not carefully score the images, but randomly select it to quickly finish the task. This may account for that even DF-GAN wins in 1.26% questions.

![](images/162d0ed4d6b22640ec18a37f26d28611e17b3555408a359164bca109c3cd3578.webp)  
(a) Rate a single sample.  
(b) Select the best one for a given caption.  
Figure 11: Screenshots of human evaluation. For each caption, the evaluator will rate each sample from different methods as in (a), and finally choose the best one (b).
