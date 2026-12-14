---
id: google:t5gemma-2-seeing-reading-and-understanding-longer
title: T5Gemma 2: Seeing, Reading, and Understanding Longer
source_url: https://arxiv.org/abs/2512.14856v2
source_sha256: 57eceea2d1ab05b4dd50b67ca4011653a6b69bc8a1fd05c077f4ca2a548910d2
arxiv_id: 2512.14856
arxiv_version: v2
arxiv_eprint_sha256: a6e05458eec248f322976b8727a8f9ec4867aa4e41eb761c265fa5b933bed56d
arxiv_main_tex: main.tex
---
# T5Gemma 2: Seeing, Reading, and Understanding Longer

Biao Zhang, Paul Suganthan, Gaël Liu, Ilya Philippov, Sahil Dua, Ben Hora, Kat Black, Gus Martins, Omar Sanseviero, Shreya Pathak, Cassidy Hardin, Francesco Visin, Jiageng Zhang, Kathleen Kenealy, Qin Yin, Xiaodan Song, Olivier Lacombe, Armand Joulin, Tris Warkentin, Adam Roberts

![](images/01ed734b0e9348fe5bb6cf947e2704b26841e7db431e5d22251747be797fe786.webp)

Figure 1: Summary of pretraining (top) and post-training (bottom) performance for Gemma 3 and T5Gemma 2 at 270M, 1B and 4B over five capabilities. *270M* for T5Gemma 2 means a 270M encoder with a 270M decoder (the same applies to 1B and 4B). *X*: multilingual. Note the post-training result for T5Gemma 2 is for illustration, where we only performed slight supervised finetuning without RL.

# 1 Introduction

The ability of jointly reading and perceiving under sufficient context has become essential in large language models (LLMs) for acquiring general world knowledge and advanced intelligence, as well as for many real-world applications, regardless of model architectures \[17, 3, 15\]. In recent years, the encoder-decoder architecture has regained increasing interests in LLMs for its competitive scaling properties and flexible architectures \[35, 66\] and promising pre-/post-training performance \[57, 58, 6, 48, 34, 30, 47, 21\]. Particularly, T5Gemma establishes modern, general-purpose encoder-decoder LLMs with non-trivial performance across benchmarks \[65\]. Still, the vast majority of these models (if not all) are *blind*, operating exclusively on text-based data with limited context length – a substantial gap compared to the advanced decoder-only LLMs \[56, 50, 49\].

![](images/8c64bcafb32828561de070e130a3635f8e62ad7726353546a70e16d16c9b3ff5.webp)

Figure 2: Overview of T5Gemma 2. Encoder/decoder parameters are initialized from the pretrained decoder-only model, and then pretrained with UL2. We tie all word embeddings (in blue) and merge decoder self- and cross-attention sub-layers. Image is preprocessed by SigLIP into 256 embedding tokens and fed to the encoder for vision understanding (see *[img]* for illustration).

In this paper, we fill this gap and present T5Gemma 2, a new family of lightweight open encoder-decoder LLMs with strong multilingual, multimodal and long-context capabilities. T5Gemma 2 follows the adaptation recipe from T5Gemma \[65\]: initializing model parameters from a pretrained decoder-only checkpoint and then adapting them with the UL2 objective as in Figure 2. We further extend the recipe from the text-only realm to multimodal and long-context based on the powerful Gemma 3 models \[49\]. For vision modeling, T5Gemma 2 reuses the same vision encoder from Gemma 3 and keeps it frozen; vision tokens are always fed to the encoder and all encoder tokens always have full visibility to each other in the self attention. For long-context modeling, we adopt the positional interpolation methods \[12, 49\]. We also propose two strategies to save model parameters and improve the efficiency: 1) tying all word embeddings across encoder and decoder; and 2) merging the decoder self- and cross-attention into a single unified merged attention.

T5Gemma 2 features three model sizes: *270M-270M*, *1B-1B*, and *4B-4B*. We pretrain each model on $\sim$2T tokens with an input/output sequence length up to 16K, and perform evaluation following Gemma 3. As in Figure 1, the resulting T5Gemma 2 model shows competitive performance across different capabilities, matching and even surpassing its Gemma 3 counterpart in both pre- and post-training. Particularly, T5Gemma 2 270M-270M and 1B-1B yield encouraging multimodal performance even though their Gemma 3 base models are text-only, resonating with PaliGemma \[44\]. Besides, T5Gemma 2 delivers consistently improved long-context performance (up to 128K) despite of being pretrained on shorter sequences (only 16K), suggesting the special advantage of the encoder-decoder architecture on handling long context \[66\]. We present the detailed results and also provide ablations justifying our architectural designs.

| Setting                                  | Performance | \#Parameters  |
|:-----------------------------------------|------------:|:--------------|
| Baseline                                 |        47.8 | 4417M (1180M) |
| w/ Tied Embedding                        |        47.7 | 4417M (590M)  |
| w/ Merged Attention                      |        47.5 | 4049M (1180M) |
| w/ Cross Attention on Global Layers Only |        46.5 | 4233M (1180M) |

# 2 T5Gemma 2

T5Gemma 2 is a Transformer-based encoder-decoder LLM \[51\]. Its basic building block follows Gemma 3: grouped-query attention \[4\] with QK-norm \[18\], pre- and post-norm with RMSNorm \[64\], RoPE for positional encoding \[45\], and interleaved local and global attention layers with a ratio of 5:1. To improve long-context modeling, we set the RoPE base frequency to 10k and 1M for local and global attention layers, respectively \[49\]. The 400M SigLIP encoder is adopted as the vision encoder \[62\], which transforms an image to 256 embedding tokens and is frozen during the training.

#### Tied Embedding

T5Gemma uses separate word embeddings for the encoder and the decoder, which add a significant amount of model parameters particularly for small models. In T5Gemma 2, we instead tie all word embeddings (encoder input embedding, decoder input embedding and decoder output/softmax embedding) following T5 \[47, 36\]. Table 1 shows that tying embeddings leads to nearly no quality change but reduces the parameters by 10.5%, suggesting the high redundancy of embedding parameters.

#### Merged Attention

In the encoder-decoder architecture, cross-attention is often represented as a separated sub-layer in the decoder block, inserted in between the self-attention and feed-forward sub-layers. However, the functionality of the self- and cross-attention shares high similarity: gathering relevant information from the past. Inspired by previous studies \[63, 22, 13\], we merge these two types of attentions into a single module with shared attention parameters.

Concretely, given the encoder output $\mathbf{H} \in \mathbb{R}^{n \times d}$ and the decoder self-attention input $\mathbf{X} \in \mathbb{R}^{m \times d}$, the merged attention operates as below: $$\begin{align}
    \mathbf{Q} \in \mathbb{R}^{m\times d_h} = \mathbf{X} \mathbf{W}_q \\
    \mathbf{K} \in \mathbb{R}^{(m+n)\times d_h} = \left[\mathbf{X}; \mathbf{H}\right] \mathbf{W}_k \\
    \mathbf{V} \in \mathbb{R}^{(m+n)\times d_h} = \left[\mathbf{X}; \mathbf{H}\right] \mathbf{W}_v \\
    \mathbf{A} \in \mathbb{R}^{m\times d_h} = \text{SoftMax}\left( \frac{\mathbf{Q} \mathbf{K}^T}{\sqrt{d_h}} \odot \mathbf{M}\right) \mathbf{V} \\
    \mathbf{O} \in \mathbb{R}^{m\times d} = \mathbf{A}\mathbf{W}_o
\end{align}$$ where $n$/$m$ represents the encoder/decoder input length and $d$/$d_h$ is model/head dimension. For simplicity, we only describe the single head case. $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v \in \mathbb{R}^{d\times d_h}$ and $\mathbf{W}_o \in \mathbb{R}^{d_h\times d}$ are regular attention weight parameters. We concatenate the encoder output and decoder input $\left[\mathbf{X}; \mathbf{H}\right]$ such that both types of attention can be performed together. Note attention logits are also normalized jointly, similar to the decoder-only models. The masking $\mathbf{M}\in \mathbb{R}^{m\times (m+n)}$ handles the visibility to tokens from both encoder and decoder.

Merged attention narrows the architectural differences between the T5Gemma 2 decoder and the Gemma 3 decoder (see Figure 2), which eases the parameter initialization. Similarly, the encoder and decoder in T5Gemma 2 have roughly the same model parameters (see Table 2). Ablations in Table 1 show that merged attention saves 6.5% parameters and results in slight quality reduction[^1], $\sim$0.3 points on average, which we consider as an acceptable trade-off.

#### *Rejected Ablation*: Cross-Attention on Global Layers Only

By default, T5Gemma applies cross-attention to all decoder layers following the standard encoder-decoder architecture \[51\]. However, this adds non-ignorable computational cost particularly considering the autoregressive inference bottleneck and its global-attention structure. We thus explored a variant where we only apply it to decoder layers with global self-attention sub-layers, i.e. adding one cross-attention sub-layer every six decoder layers. Unfortunately, the experiments show a substantial quality drop by $\sim$1.3 points on average (see Table 1). We consider this direction as reasonable but will need more efforts to retain the performance.

| Model     | Vision Encoder | Embedding | Non-Embedding |         |
|:----------|---------------:|----------:|--------------:|--------:|
| 4-5       |                |           |       Encoder | Decoder |
| 270M-270M |           417M |      168M |          100M |    100M |
| 1B-1B     |           417M |      302M |          698M |    698M |
| 4B-4B     |           417M |      675M |         3209M |   3209M |

# 3 Setup

## 3.1 Pretraining

#### Data

Our pretraining data follows Gemma 3, which is a mixture of multilingual web documents, code, mathematical corpus and images \[49\]. We preprocess the data with UL2 \[48\] into $\leq$16K input sequences paired with $\leq$16K target outputs. Specifically, for text data, we apply the following five denoising tasks: $(\mu=3, r=0.15, n), (\mu=12, r=0.5, n), (\mu=32, r=0.15, n), (\mu=32, r=0.5, n)$ and $(\mu=\frac{3}{4}L, r=0.75, 1)$ with a mixing ratio of 1:1:1:1:4, where $\mu$ is the mean span length, $r$ is the corruption rate, $n$ is the number of corrupted spans, and $L$ is the input sequence length. We refer the readers to \[48\] for more details. For vision data, we only use prefix language modeling: all input tokens until the end of the final image are used as prefix, and the remaining text tokens are used as targets. Note, distillation is not used. The final pretraining data includes $\sim$2T tokens.

#### Optimization

We initialize T5Gemma 2 parameters from the corresponding Gemma 3 pretraining checkpoint. All models are trained with a batch size of 4.2M tokens, and with the standard cross-entropy loss. Learning rate follows cosine decay with a warmup step of 100. To stabilize the training, we apply global gradient clipping at 1.0 and weight decay. We perform a simple grid search to decide the optimal learning rate for each model. The final pretraining checkpoint is created by averaging over the last 5 checkpoints (saved with an interval of 10K steps) \[55\].

| Model               | Setting       | Pretraining Performance |
|:--------------------|:--------------|------------------------:|
| T5Gemma 2 270M-270M | PrefixLM + KD |                    30.1 |
|                     | UL2 + KD      |                    30.5 |
|                     | UL2           |                    30.6 |
| T5Gemma 2 1B-1B     | PrefixLM + KD |                    38.8 |
|                     | UL2 + KD      |                    40.2 |
|                     | UL2           |                    39.8 |

## 3.2 Post-training

We also perform slight instruction tuning to showcase the strengths of encoder-decoder LLMs on downstream finetuning. Different from Gemma 3 post-training which includes distillation from stronger teacher and RL finetuning \[49\], we only apply distillation learning and train models with much less compute. Note the post-training performance in this paper should be considered as the lowerbound.

## 3.3 Evaluation

We evaluate the models following Gemma 3 \[49\]. Benchmarks include:

Reasoning and factuality:  
HellaSwag \[61\], BoolQ \[14\], PIQA \[9\], SIQA \[40\], TriviaQA \[1\], Natural Questions \[29\], ARC-C and ARC-E \[5\], WinoGrande \[39\], BBH \[46\], DROP \[20\], and BIG-Bench Extra Hard \[27\].

Stem and code:  
MMLU-Pro \[54\], AGIEval \[67\], MATH \[25\], GSM8K \[16\], GPQA \[38\], MBPP \[8\], and HumanEval \[11\].

Multilingual:  
MGSM \[41\], Global-MMLU-Lite \[43\], WMT24++ \[19\], FLoRes \[24\], and XQuAD \[7\].

Multimodal:  
COCO Caption \[10\], DocVQA \[32\], InfographicVQA \[33\], MMMU \[60\], TextVQA \[42\], RealWorldQA \[37\], AI2D \[28\], ChartQA \[31\], VQA v2 \[23\], TallyQA \[2\], and SpatialSense VQA \[59\].

Long Context:  
RULER \[26\] and MRCR \[53\].

# 4 Results

|  | Benchmark | Gemma 3 | T5Gemma | T5Gemma 2 |  |  |  |  |  |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-5 (lr)6-7 (lr)8-10 |  | 270M | 1B | 4B | 2B-2B | 9B-9B | 270M-270M | 1B-1B | 4B-4B |
| *R*easoning and Factuality | HellaSwag | 39.4 | 60.4 | 74.9 | 74.8 | **80.9** | 41.1 | 62.9 | 77.4 |
|  | BoolQ | 60.5 | 66.1 | 79.1 | 75.5 | **85.7** | 57.4 | 68.5 | 79.3 |
|  | PIQA | 67.7 | 74.7 | 79.7 | 79.0 | **81.1** | 66.5 | 74.3 | 79.2 |
|  | SocialIQA | 45.0 | 46.9 | 49.0 | 49.8 | **50.1** | 46.1 | 47.7 | 49.9 |
|  | TriviaQA | 14.3 | 39.8 | 65.7 | 51.2 | **75.2** | 14.8 | 29.0 | 53.1 |
|  | Natural Questions | 2.8 | 9.6 | 20.2 | 15.1 | **28.6** | 3.0 | 8.9 | 17.2 |
|  | ARC-c | 28.2 | 39.4 | 56.3 | 52.4 | **65.6** | 27.9 | 41.0 | 56.1 |
|  | ARC-e | 56.1 | 72.2 | 81.9 | 77.1 | **85.4** | 57.9 | 67.7 | 74.3 |
|  | WinoGrande | 51.9 | 58.7 | 68.0 | 69.9 | **78.8** | 53.9 | 60.8 | 71.6 |
|  | BIG-Bench Hard | 23.6 | 28.3 | 50.9 | 54.8 | **74.4** | 22.9 | 28.5 | 43.7 |
|  | DROP | 30.9 | 42.4 | 60.3 | 61.3 | **75.6** | 39.4 | 51.2 | 66.7 |
|  | *Average* | *38.2* | *49.0* | *62.4* | *60.1* | ***71.0*** | *39.2* | *49.1* | *60.8* |
| *S*tem and Code | MMLU (Pro COT) | 7.7 | 9.8 | 28.9 | 30.7 | **47.9** | 10.6 | 16.1 | 33.2 |
|  | AGIEval | 20.8 | 21.8 | 41.6 | 35.2 | **53.6** | 20.9 | 23.8 | 41.1 |
|  | MATH | 1.1 | 1.5 | 24.6 | 22.1 | **39.6** | 1.5 | 4.5 | 21.2 |
|  | GSM8K | 0.5 | 1.3 | 38.1 | 46.7 | **74.7** | 1.7 | 9.1 | 44.0 |
|  | GPQA | 6.9 | 9.6 | 15.0 | 18.5 | **23.9** | 9.6 | 10.5 | 17.6 |
|  | MBPP | 0.6 | 9.4 | 45.8 | 38.0 | **53.8** | 5.6 | 25.2 | 44.8 |
|  | HumanEval | 2.4 | 6.1 | 36.0 | 26.8 | **41.5** | 4.3 | 15.2 | 30.5 |
|  | *Average* | *5.7* | *8.5* | *32.8* | *31.1* | ***47.9*** | *7.7* | *14.9* | *33.2* |
| *M*ultilingual | MGSM | 1.6 | 1.9 | 35.3 | 35.2 | **65.6** | 1.8 | 8.9 | 42.1 |
|  | Global-MMLU-Lite | 27.0 | 24.5 | 57.0 | 40.3 | **66.1** | 23.4 | 33.1 | 53.5 |
|  | WMT24++ (ChrF) | 18.3 | 36.7 | 48.4 | 40.8 | **51.5** | 26.9 | 40.9 | 49.2 |
|  | FloRes | 20.3 | 29.6 | 39.2 | 31.8 | **42.8** | 23.9 | 33.8 | 41.8 |
|  | XQuAD (all) | 20.7 | 43.8 | 68.1 | 58.0 | **73.8** | 40.8 | 63.1 | 70.6 |
|  | *Average* | *17.6* | *27.3* | *49.6* | *41.2* | ***59.9*** | *23.4* | *36.0* | *51.4* |
| *M*ultimodal | COCOcap | \- | \- | 101.8 | \- | \- | 69.6 | 86.0 | **105.4** |
|  | DocVQA (val)$^*$ | \- | \- | 73.0 | \- | \- | 41.6 | 66.6 | **74.7** |
|  | InfoVQA (val)$^*$ | \- | \- | 44.0 | \- | \- | 20.2 | 36.4 | **46.0** |
|  | MMMU (pt) | \- | \- | 37.9 | \- | \- | 22.7 | 28.4 | **39.4** |
|  | TextVQA (val) | \- | \- | **58.7** | \- | \- | 34.1 | 53.1 | 58.4 |
|  | RealWorldQA | \- | \- | 43.5 | \- | \- | 27.2 | 42.4 | **46.1** |
|  | AI2D | \- | \- | **63.1** | \- | \- | 26.5 | 44.8 | 61.6 |
|  | ChartQA | \- | \- | 63.2 | \- | \- | 29.2 | 50.2 | **66.0** |
|  | VQAv2 | \- | \- | **63.8** | \- | \- | 38.8 | 57.8 | 62.7 |
|  | TallyQA | \- | \- | **42.8** | \- | \- | 26.4 | 32.2 | 39.6 |
|  | SpatialSense VQA | \- | \- | 51.3 | \- | \- | 50.4 | 50.2 | **51.7** |
|  | *Average* | \- | \- | *58.5* | \- | \- | *35.1* | *49.8* | ***59.2*** |
| *L*ong Context | Ruler 32K | 21.3 | 23.3 | 66.8 | 0.2 | 0.0 | 57.3 | 69.2 | **81.7** |
|  | Ruler 128K | 4.4 | 7.0 | 51.7 | 0.5 | 0.5 | 25.5 | 35.1 | **57.6** |
|  | MRCR 32K | 14.6 | 20.8 | 46.5 | 35.3 | 46.0 | 23.4 | 38.6 | **49.4** |
|  | MRCR 128K | 7.8 | 13.8 | 37.8 | 15.6 | 22.3 | 20.4 | 32.5 | **39.8** |
|  | *Average* | *12.0* | *16.2* | *50.7* | *12.9* | *17.2* | *31.7* | *43.8* | ***57.1*** |

|  | Benchmark | Gemma 3 | T5Gemma | T5Gemma 2 |  |  |  |  |  |
|:---|:---|---:|---:|---:|---:|---:|---:|---:|---:|
| 3-5 (lr)6-7 (lr)8-10 |  | 270M | 1B | 4B | 2B-2B | 9B-9B | 270M-270M | 1B-1B | 4B-4B |
| *R*easoning | GPQA Diamond | 19.7 | 14.1 | 24.7 | 20.7 | **33.3** | 16.2 | 23.2 | 27.8 |
|  | BIG-Bench Hard | 10.0 | 36.3 | 71.7 | 58.2 | **80.4** | 34.6 | 59.2 | 75.0 |
|  | BIG-Bench Extra Hard | 1.7 | 7.2 | 8.7 | 9.1 | **10.6** | 3.5 | 6.3 | 10.4 |
|  | *Average* | *10.5* | *19.2* | *35.1* | *29.3* | ***41.5*** | *18.1* | *29.6* | *37.7* |
| *S*tem and Code | MMLU (Pro) | 1.3 | 13.2 | 40.9 | 32.3 | **54.5** | 10.5 | 25.9 | 44.4 |
|  | HiddenMath | 0.4 | 11.4 | **35.1** | 4.4 | 13.3 | 3.3 | 17.3 | 28.8 |
|  | MBPP | 11.4 | 36.0 | 62.6 | 43.8 | 64.4 | 32.0 | 54.8 | **66.8** |
|  | HumanEval | 14.6 | 43.9 | 70.7 | 46.3 | 74.4 | 42.1 | 61.6 | **76.8** |
|  | Natural2Code | 16.9 | 58.0 | 72.0 | 56.0 | **75.4** | 54.6 | 68.1 | 72.9 |
|  | GSM8K | 1.9 | 35.9 | 84.0 | 69.7 | **89.9** | 36.5 | 72.1 | 88.6 |
|  | *Average* | *7.8* | *33.1* | *60.9* | *42.1* | *62.0* | *29.8* | *50.0* | ***63.1*** |
| *M*ultilingual | Global MMLU Lite | 19.7 | 34.9 | 53.4 | 50.4 | **67.3** | 28.6 | 42.3 | 59.6 |
|  | WMT24++ | 17.5 | 34.7 | 47.0 | 39.1 | **48.0** | 24.6 | 38.5 | 46.5 |
|  | *Average* | *18.6* | *34.8* | *50.2* | *44.8* | ***57.7*** | *26.6* | *40.4* | *53.0* |
| *M*ultimodal | MMMU (val) | \- | \- | 47.3 | \- | \- | 30.8 | 37.8 | **47.8** |
|  | DocVQA$^*$ | \- | \- | 74.1 | \- | \- | 42.2 | 63.2 | **75.2** |
|  | InfoVQA$^*$ | \- | \- | 40.0 | \- | \- | 19.9 | 33.4 | **43.5** |
|  | TextVQA | \- | \- | 57.5 | \- | \- | 35.0 | 28.5 | **59.0** |
|  | AI2D | \- | \- | 75.0 | \- | \- | 48.8 | 69.6 | **78.3** |
|  | ChartQA | \- | \- | 69.0 | \- | \- | 36.4 | 56.8 | **75.0** |
|  | VQAv2 (val) | \- | \- | 59.3 | \- | \- | 29.2 | 61.2 | **67.3** |
|  | *Average* | \- | \- | *60.3* | \- | \- | *34.6* | *50.1* | ***63.7*** |
| *L*ong Context | Ruler 32K | 16.2 | 31.2 | 61.3 | 0.1 | 0.7 | 52.9 | 47.5 | **83.1** |
|  | Ruler 128K | 0.0 | 2.5 | **46.9** | 0.2 | 0.2 | 11.2 | 6.4 | 39.5 |
|  | MRCR 32K | 10.1 | 14.7 | 50.3 | 53.6 | 56.7 | 20.9 | 34.8 | **69.8** |
|  | MRCR 128K | 6.6 | 14.0 | 41.9 | 24.3 | 30.3 | 21.9 | 31.5 | **57.7** |
|  | *Average* | *8.2* | *15.6* | *50.1* | *19.6* | *21.9* | *26.8* | *30.1* | ***62.5*** |

#### PrefixLM+KD, UL2, vs. UL2+KD: Do distillation and training objective matter?

T5Gemma ablates the effect of different pretraining data (PrefixLM+KD vs. UL2), showing mixed results. In T5Gemma 2, we further examine these options and also compare to UL2+KD, where we use teacher logits for real target tokens and one-hot logits for special masking tokens.

Table 3 shows that PrefixLM+KD generally performs the worst while UL2(+KD) is consistently better for models $\leq$ 1B-1B. UL2+KD performs slightly better at 1B-1B than UL2 by $\sim$0.4 points on average. With T5Gemma results, we argue that the effect of distillation highly depends on the teacher and student modeling capacity \[68\]. We decided to drop the distillation due to its expensive data loading overhead and simply use UL2 for T5Gemma 2.

#### Text-only LLMs can be adapted into strong multimodal and long-context encoder-decoder models.

While Gemma 3 270M and 1B are text-only and context limited, Table 4 shows that our adaptation recipe successfully adapts them into multimodal and long-context with non-trivial performance, resonating with previous findings \[44, 12\]. For example, T5Gemma 2 1B-1B yields an average multimodal and long-context result of 49.8 and 43.8, lagging behind Gemma 3 4B by only $8.7$ and $6.9$ points, respectively, despite being much smaller. We ascribe this to the special architecture of encoder-decoder models, where the encoder parameters are exclusively used for input/vision understanding with bidirectional attention, and the cross-attention allows for attending to high-level representations of the input.

#### T5Gemma 2 achieves competitive pretraining performance and improved post-training performance than Gemma 3.

Overall, T5Gemma 2 270M-270M and 1B-1B substantially outperform Gemma 3 270M and 1B after pretraining across benchmarks, respectively. It performs on par with or slightly better than Gemma 3 at 4B-4B scale, as shown in Table 4. After post-training, T5Gemma 2 generally surpasses Gemma 3 despite its lightweight finetuning, as shown in Table 5, echoing with previous findings \[65, 66, 34\]. Note the post-training result for T5Gemma 2 is for illustration only, and we believe it could be significantly enhanced with comprehensive RL learning.

We note that T5Gemma 2 shows consistently better long-context and multi-modal performance than Gemma 3 and T5Gemma. This demonstrates 1) the adaptation recipe from T5Gemma generalizes across modalities, and 2) the unique adaptability of encoder-decoder models. We hope these insights can inspire further exploration on the encoder-decoder architecture for general-purpose language modeling.

# 5 Conclusion

We have presented T5Gemma 2, the new collection of vision-language encoder-decoder foundation model. T5Gemma 2 was built by adapting the pretrained decoder-only Gemma 3 models into encoder-decoder on $\sim$2T UL2 tokens. We ablated several architecture designs and integrated two proposal to save model parameters: *tied embeddings* across encoder and decoder, and *merged attention* unifying decoder self- and cross-attention sub-layers. The resulting decoder architecture resembles the encoder architecture, facilitating the adaptation from decoder-only models.

T5Gemma 2 accepts text and/or image as inputs to the encoder, and generates response text from the decoder. We evaluated the models across a range of benchmarks, covering five capabilities: reasoning and factuality, stem and coding, multilingual, multimodal and long-context. In general, T5Gemma 2 shows competitive pretraining performance than Gemma 3 and improved post-training performance across capabilities.

Especially, T5Gemma 2 shows strong multimodal and long-context performance, thanks to its encoder-decoder architecture. Unlike decoder-only LLMs, T5Gemma 2 has a dedicated set of encoder parameters for input/vision or prompt understanding. Its cross-attention over the encoder outputs also endows it with better ability on retrieving relevant information from the inputs.

Beyond standalone usage, T5Gemma 2 serves as a robust foundation for training high-quality downstream embedding models. For example, EmbeddingGemma \[52\] leverages T5Gemma 2 checkpoints to achieve state-of-the-art performance on text retrieval benchmarks.

We released all three pretrained checkpoints (270M-270M, 1B-1B and 4B-4B) to facilitate the evaluation, adaptation and research by the community. Note, to the best of our knowledge, T5Gemma 2 presents itself as the first capable long-context encoder-decoder LLMs (up to 128K) in the community. By offering novel insights into encoder-decoder LLMs, we hope this work to be a catalyst for future innovation, ultimately benefiting the development of more sophisticated and powerful LLMs.

# Acknowledgments

We’d like to thank Lechao Xiao for his insightful comments. Our work is made possible by the dedication and efforts of numerous teams at Google. We would like to acknowledge the support from the following teams: DevX, Gemini Infrastructure, Gemini Safety, Gemma, Google Cloud, Google Research Responsible AI, Kaggle, and Gemini Encoder-heavy.

## References

[1] Mandar Joshi, Eunsol Choi, Daniel Weld, and Luke Zettlemoyer. . , page arXiv:1705.03551, 2017.

[2] Manoj Acharya, Kushal Kafle, and Christopher Kanan. Tallyqa: Answering complex counting questions. In *Proceedings of the AAAI conference on artificial intelligence*, volume 33, pages 8076–8084, 2019.

[3] Josh Achiam, Steven Adler, Sandhini Agarwal, Lama Ahmad, Ilge Akkaya, Florencia Leoni Aleman, Diogo Almeida, Janko Altenschmidt, Sam Altman, Shyamal Anadkat, et al. Gpt-4 technical report. , 2023.

[4] Joshua Ainslie, James Lee-Thorp, Michiel De Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. Gqa: Training generalized multi-query transformer models from multi-head checkpoints. , 2023.

[5] Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think you have solved question answering? try arc, the ai2 reasoning challenge. , 2018.

[6] Junyi Ao, Rui Wang, Long Zhou, Chengyi Wang, Shuo Ren, Yu Wu, Shujie Liu, Tom Ko, Qing Li, Yu Zhang, et al. Speecht5: Unified-modal encoder-decoder pre-training for spoken language processing. In *Proceedings of the 60th annual meeting of the association for computational linguistics (volume 1: Long papers)*, pages 5723–5738, 2022.

[7] Mikel Artetxe, Sebastian Ruder, and Dani Yogatama. On the cross-lingual transferability of monolingual representations. , 2019.

[8] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. Program synthesis with large language models. , 2021.

[9] Yonatan Bisk, Rowan Zellers, Jianfeng Gao, Yejin Choi, et al. Piqa: Reasoning about physical commonsense in natural language. In *Proceedings of the AAAI conference on artificial intelligence*, volume 34, pages 7432–7439, 2020.

[10] Xinlei Chen, Hao Fang, Tsung-Yi Lin, Ramakrishna Vedantam, Saurabh Gupta, Piotr Dollár, and C Lawrence Zitnick. Microsoft coco captions: Data collection and evaluation server. , 2015.

[11] Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. , 2021.

[12] Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. Extending context window of large language models via positional interpolation. , 2023.

[13] Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. Palm: Scaling language modeling with pathways. , 24(240):1–113, 2023.

[14] Christopher Clark, Kenton Lee, Ming-Wei Chang, Tom Kwiatkowski, Michael Collins, and Kristina Toutanova. oolQ: Exploring the surprising difficulty of natural yes/no questions. In Jill Burstein, Christy Doran, and Thamar Solorio, editors, *Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers)*, pages 2924–2936, Minneapolis, Minnesota, June 2019. Association for Computational Linguistics.

[15] Anthropic. The claude 3 model family: Opus, sonnet, haiku. .

[16] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. , 2021.

[17] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[18] Mostafa Dehghani, Josip Djolonga, Basil Mustafa, Piotr Padlewski, Jonathan Heek, Justin Gilmer, Andreas Peter Steiner, Mathilde Caron, Robert Geirhos, Ibrahim Alabdulmohsin, et al. Scaling vision transformers to 22 billion parameters. In *International conference on machine learning*, pages 7480–7512. PMLR, 2023.

[19] Daniel Deutsch, Eleftheria Briakou, Isaac Rayburn Caswell, Mara Finkelstein, Rebecca Galor, Juraj Juraska, Geza Kovacs, Alison Lui, Ricardo Rei, Jason Riesa, Shruti Rijhwani, Parker Riley, Elizabeth Salesky, Firas Trabelsi, Stephanie Winkler, Biao Zhang, and Markus Freitag. 24++: Expanding the language coverage of WMT24 to 55 languages & dialects. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar, editors, *Findings of the Association for Computational Linguistics: ACL 2025*, pages 12257–12284, Vienna, Austria, July 2025. Association for Computational Linguistics.

[20] Dheeru Dua, Yizhong Wang, Pradeep Dasigi, Gabriel Stanovsky, Sameer Singh, and Matt Gardner. Drop: A reading comprehension benchmark requiring discrete reasoning over paragraphs. , 2019.

[21] Mohamed Elfeki, Rui Liu, and Chad Voegele. Return of the encoder: Maximizing parameter efficiency for slms. , 2025.

[22] Zihao Fu, Wai Lam, Qian Yu, Anthony Man-Cho So, Shengding Hu, Zhiyuan Liu, and Nigel Collier. Decoder-only or encoder-decoder? interpreting language model as a regularized encoder-decoder. , 2023.

[23] Yash Goyal, Tejas Khot, Douglas Summers-Stay, Dhruv Batra, and Devi Parikh. Making the v in vqa matter: Elevating the role of image understanding in visual question answering. In *Proceedings of the IEEE conference on computer vision and pattern recognition*, pages 6904–6913, 2017.

[24] Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc’Aurelio Ranzato, Francisco Guzmán, and Angela Fan. The flores-101 evaluation benchmark for low-resource and multilingual machine translation. , 10:522–538, 2022.

[25] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *International Conference on Learning Representations*, 2021.

[26] Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. Ruler: What’s the real context size of your long-context language models? , 2024.

[27] Mehran Kazemi, Bahare Fatemi, Hritik Bansal, John Palowitch, Chrysovalantis Anastasiou, Sanket Vaibhav Mehta, Lalit K Jain, Virginia Aglietti, Disha Jindal, Peter Chen, et al. Big-bench extra hard. , 2025.

[28] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *European conference on computer vision*, pages 235–251. Springer, 2016.

[29] Tom Kwiatkowski, Jennimaria Palomaki, Olivia Redfield, Michael Collins, Ankur Parikh, Chris Alberti, Danielle Epstein, Illia Polosukhin, Jacob Devlin, Kenton Lee, Kristina Toutanova, Llion Jones, Matthew Kelcey, Ming-Wei Chang, Andrew M. Dai, Jakob Uszkoreit, Quoc Le, and Slav Petrov. Natural questions: A benchmark for question answering research. , 7:452–466, 2019.

[30] Juntao Li, Zecheng Tang, Yuyang Ding, Pinzheng Wang, Pei Guo, Wangjie You, Dan Qiao, Wenliang Chen, Guohong Fu, Qiaoming Zhu, et al. Openba: An open-sourced 15b bilingual asymmetric seq2seq model pre-trained from scratch. , 2023.

[31] Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. , 2022.

[32] Minesh Mathew, Dimosthenis Karatzas, and CV Jawahar. Docvqa: A dataset for vqa on document images. In *Proceedings of the IEEE/CVF winter conference on applications of computer vision*, pages 2200–2209, 2021.

[33] Minesh Mathew, Viraj Bagal, Rubèn Tito, Dimosthenis Karatzas, Ernest Valveny, and CV Jawahar. Infographicvqa. In *Proceedings of the IEEE/CVF Winter Conference on Applications of Computer Vision*, pages 1697–1706, 2022.

[34] Thomas Wang, Adam Roberts, Daniel Hesslow, Teven Le Scao, Hyung Won Chung, Iz Beltagy, Julien Launay, and Colin Raffel. What language model architecture and pretraining objective works best for zero-shot generalization? In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato, editors, *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pages 22964–22984. PMLR, 17–23 Jul 2022.

[35] Biao Zhang, Behrooz Ghorbani, Ankur Bapna, Yong Cheng, Xavier Garcia, Jonathan Shen, and Orhan Firat. Examining scaling and transfer of language model architectures for machine translation. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvari, Gang Niu, and Sivan Sabato, editors, *Proceedings of the 39th International Conference on Machine Learning*, volume 162 of *Proceedings of Machine Learning Research*, pages 26176–26192. PMLR, 17–23 Jul 2022.

[36] Ofir Press and Lior Wolf. Using the output embedding to improve language models. In Mirella Lapata, Phil Blunsom, and Alexander Koller, editors, *Proceedings of the 15th Conference of the European Chapter of the Association for Computational Linguistics: Volume 2, Short Papers*, pages 157–163, Valencia, Spain, April 2017. Association for Computational Linguistics.

[37] xAI. Realworldqa. <https://x.ai/news/grok-1.5v>, 2024.

[38] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. , 2023.

[39] Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. Winogrande: An adversarial winograd schema challenge at scale. , 64(9):99–106, 2021.

[40] Maarten Sap, Hannah Rashkin, Derek Chen, Ronan LeBras, and Yejin Choi. Socialiqa: Commonsense reasoning about social interactions. , 2019.

[41] Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, et al. Language models are multilingual chain-of-thought reasoners. , 2022.

[42] Amanpreet Singh, Vivek Natarajan, Meet Shah, Yu Jiang, Xinlei Chen, Dhruv Batra, Devi Parikh, and Marcus Rohrbach. Towards vqa models that can read. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 8317–8326, 2019.

[43] Shivalika Singh, Angelika Romanou, Clémentine Fourrier, David I Adelani, Jian Gang Ngui, Daniel Vila-Suero, Peerat Limkonchotiwat, Kelly Marchisio, Wei Qi Leong, Yosephine Susanto, et al. Global mmlu: Understanding and addressing cultural and linguistic biases in multilingual evaluation. , 2024.

[44] Andreas Steiner, André Susano Pinto, Michael Tschannen, Daniel Keysers, Xiao Wang, Yonatan Bitton, Alexey Gritsenko, Matthias Minderer, Anthony Sherbondy, Shangbang Long, et al. Paligemma 2: A family of versatile vlms for transfer. , 2024.

[45] Jianlin Su, Murtadha Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced transformer with rotary position embedding. , 568:127063, 2024.

[46] Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V Le, Ed H Chi, Denny Zhou, et al. Challenging big-bench tasks and whether chain-of-thought can solve them. , 2022.

[47] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. (1), jan 2020.

[48] Yi Tay, Mostafa Dehghani, Vinh Q Tran, Xavier Garcia, Jason Wei, Xuezhi Wang, Hyung Won Chung, Siamak Shakeri, Dara Bahri, Tal Schuster, et al. Ul2: Unifying language learning paradigms. , 2022.

[49] Gemma Team, Aishwarya Kamath, Johan Ferret, Shreya Pathak, Nino Vieillard, Ramona Merhej, Sarah Perrin, Tatiana Matejovicova, Alexandre Ramé, Morgane Rivière, et al. Gemma 3 technical report. , 2025.

[50] Kimi Team, Angang Du, Bohong Yin, Bowei Xing, Bowen Qu, Bowen Wang, Cheng Chen, Chenlin Zhang, Chenzhuang Du, Chu Wei, et al. Kimi-vl technical report. , 2025.

[51] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017.

[52] Henrique Schechter Vera, Sahil Dua, Biao Zhang, Iftekhar Naim, Feiyang Chen, Glenn Cameron, Ian Ballantyne, Kat Black, Zhe Li, et al. Embeddinggemma: Powerful and lightweight text representations. , 2025.

[53] Kiran Vodrahalli, Santiago Ontanon, Nilesh Tripuraneni, Kelvin Xu, Sanil Jain, Rakesh Shivanna, Jeffrey Hui, Nishanth Dikkala, Mehran Kazemi, Bahare Fatemi, et al. Michelangelo: Long context evaluations beyond haystacks via latent structure queries. , 2024.

[54] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. , 2024.

[55] Mitchell Wortsman, Gabriel Ilharco, Samir Ya Gadre, Rebecca Roelofs, Raphael Gontijo-Lopes, Ari S Morcos, Hongseok Namkoong, Ali Farhadi, Yair Carmon, Simon Kornblith, et al. Model soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time. In *International conference on machine learning*, pages 23965–23998. PMLR, 2022.

[56] Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, Xiong Wang, Jinzheng He, Yuxuan Wang, Xian Shi, Ting He, Xinfa Zhu, et al. Qwen3-omni technical report. , 2025.

[57] Linting Xue, Noah Constant, Adam Roberts, Mihir Kale, Rami Al-Rfou, Aditya Siddhant, Aditya Barua, and Colin Raffel. mt5: A massively multilingual pre-trained text-to-text transformer. In *Proceedings of the 2021 conference of the North American chapter of the association for computational linguistics: Human language technologies*, pages 483–498, 2021.

[58] Linting Xue, Aditya Barua, Noah Constant, Rami Al-Rfou, Sharan Narang, Mihir Kale, Adam Roberts, and Colin Raffel. Byt5: Towards a token-free future with pre-trained byte-to-byte models. , 10:291–306, 2022.

[59] Kaiyu Yang, Olga Russakovsky, and Jia Deng. Spatialsense: An adversarially crowdsourced benchmark for spatial relation recognition. In *Proceedings of the IEEE/CVF International Conference on Computer Vision*, pages 2051–2060, 2019.

[60] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 9556–9567, 2024.

[61] Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. Hellaswag: Can a machine really finish your sentence? In *Proceedings of the 57th Annual Meeting of the Association for Computational Linguistics*, 2019.

[62] Xiaohua Zhai, Basil Mustafa, Alexander Kolesnikov, and Lucas Beyer. Sigmoid loss for language image pre-training. In *Proceedings of the IEEE/CVF international conference on computer vision*, pages 11975–11986, 2023.

[63] Biao Zhang, Ivan Titov, and Rico Sennrich. Improving deep transformer with depth-scaled initialization and merged attention. , 2019.

[64] Biao Zhang and Rico Sennrich. Root mean square layer normalization. , 32, 2019.

[65] Biao Zhang, Fedor Moiseev, Joshua Ainslie, Paul Suganthan, Min Ma, Surya Bhupatiraju, Fede Lebron, Orhan Firat, Armand Joulin, and Zhe Dong. Encoder-decoder gemma: Improving the quality-efficiency trade-off via adaptation. , 2025.

[66] Biao Zhang, Yong Cheng, Siamak Shakeri, Xinyi Wang, Min Ma, and Orhan Firat. Encoder-decoder or decoder-only? revisiting encoder-decoder large language model. , 2025.

[67] Wanjun Zhong, Ruixiang Cui, Yiduo Guo, Yaobo Liang, Shuai Lu, Yanlin Wang, Amin Saied, Weizhu Chen, and Nan Duan. Agieval: A human-centric benchmark for evaluating foundation models. , 2023.

[68] Chunting Zhou, Graham Neubig, and Jiatao Gu. Understanding knowledge distillation in non-autoregressive machine translation. , 2019.

[^1]: Note the parameter reduction (6.5%) is based on the total parameters, i.e, both model and embedding parameters.
