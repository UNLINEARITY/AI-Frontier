---
id: meta:simple-and-controllable-music-generation
title: Simple and Controllable Music Generation
source_url: https://arxiv.org/abs/2306.05284v3
source_sha256: b513ce6c6c5dae8914591ce932b8588798f6fb7c314c52ee8281c36e766e1b83
arxiv_id: 2306.05284
arxiv_version: v3
arxiv_eprint_sha256: 6aff6cee71071bec71d7acd202de79afe9ae0af04629cf9f994c3af26882add2
arxiv_main_tex: 00_main.tex
---
# Simple and Controllable Music Generation

**Jade Copet**$^{\spadesuit\diamondsuit}$ **Felix Kreuk**$^{\spadesuit\diamondsuit}$ **Itai Gat** **Tal Remez** **David Kant**\
**Gabriel Synnaeve** $^\diamondsuit$ **Yossi Adi** $^\diamondsuit$ **Alexandre Défossez** $^\diamondsuit$\
$\spadesuit$: equal contributions, $\diamondsuit$: core team\
Meta AI\
`{jadecopet, felixkreuk, adiyoss}@meta.com`

**Abstract**

We tackle the task of conditional music generation. We introduce <span class="smallcaps">MusicGen</span>, a single Language Model (LM) that operates over several streams of compressed discrete music representation, i.e., tokens. Unlike prior work, <span class="smallcaps">MusicGen</span> is comprised of a single-stage transformer LM together with efficient token interleaving patterns, which eliminates the need for cascading several models, e.g., hierarchically or upsampling. Following this approach, we demonstrate how <span class="smallcaps">MusicGen</span> can generate high-quality samples, both mono and stereo, while being conditioned on textual description or melodic features, allowing better controls over the generated output. We conduct extensive empirical evaluation, considering both automatic and human studies, showing the proposed approach is superior to the evaluated baselines on a standard text-to-music benchmark. Through ablation studies, we shed light over the importance of each of the components comprising <span class="smallcaps">MusicGen</span>. Music samples, code, and models are available at [github.com/facebookresearch/audiocraft](https://github.com/facebookresearch/audiocraft).

# 1 Introduction

Text-to-music is the task of generating musical pieces given text descriptions, e.g., “90s rock song with a guitar riff”. Generating music is a challenging task as it requires modeling long range sequences. Unlike speech, music requires the use of the full frequency spectrum \[1\]. That means sampling the signal at a higher rate, i.e., the standard sampling rates of music recordings are 44.1 kHz or 48 kHz vs. 16 kHz for speech. Moreover, music contains harmonies and melodies from different instruments, which create complex structures. Human listeners are highly sensitive to disharmony \[2, 3\], hence generating music does not leave a lot of room for making melodic errors. Lastly, the ability to control the generation process in a diverse set of methods, e.g., key, instruments, melody, genre, etc. is essential for music creators.

Recent advances in self-supervised audio representation learning \[4\], sequential modeling \[5\], and audio synthesis \[6\] provide the conditions to develop such models. To make audio modeling more tractable, recent studies proposed representing audio signals as multiple streams of discrete tokens representing the same signal \[7\]. This allows both high-quality audio generation and effective audio modeling. However, this comes at the cost of jointly modeling several parallel dependent streams.

Kharitonov et al. et al. \[8, 9\] proposed modeling multi-streams of speech tokens in parallel following a delay approach, i.e., introduce offsets between the different streams. Agostinelli et al. \[10\] proposed representing musical segments using multiple sequences of discrete tokens at different granularity and model them using a hierarchy of autoregressive models. In parallel, Donahue et al. \[11\] follows a similar approach but for the task of singing to accompaniment generation. Recently, Wang et al. \[12\] proposed tackling this problem in two stages: (i) modeling the first stream of tokens only; (ii) then, apply a post-network to jointly model the rest of the streams in a non-autoregressive manner.

In this work, we introduce <span class="smallcaps">MusicGen</span>, a simple and controllable music generation model, which is able to generate high-quality music given textual description. We propose a general framework for modeling multiple parallel streams of acoustic tokens, which serves as a generalization of previous studies (see Fig. 1). We show how this framework allows to extend generation to stereo audio at no extra computational cost. To improve controllability of the generated samples, we additionally introduce unsupervised melody conditioning, which allows the model to generate music that matches a given harmonic and melodic structure. We conduct an extensive evaluation of <span class="smallcaps">MusicGen</span> and show the proposed method is superior to the evaluated baselines by a large margin, with a subjective rating of 84.8 out of 100 for <span class="smallcaps">MusicGen</span> against 80.5 for the best baseline. We additionally provide an ablation study which sheds light on the importance of each of the components on the overall model performance. Lastly, human evaluation suggests that <span class="smallcaps">MusicGen</span> yields high quality samples which are better melodically aligned with a given harmonic structure, while adhering to a textual description.

\(i\) We introduce a simple and efficient model to generate high quality music at 32 kHz. We show that <span class="smallcaps">MusicGen</span> can generate consistent music with a single-stage language model through an efficient codebook interleaving strategy. (ii) We present a single model to perform both text and melody-conditioned generation and demonstrate that the generated audio is coherent with the provided melody and faithful to the text conditioning information. (iii) We provide extensive objective and human evaluations on the key design choices behind our method.

![](images/2cf04cb9900674495c024638df4f70613faefd1a349886c9b348a616cd6805b3.webp)

Figure 1: Codebook interleaving patterns presented in Section 2.2. Each time step <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>t</mi><mn>1</mn></msub><mo>,</mo><msub><mi>t</mi><mn>2</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>t</mi><mi>n</mi></msub></mrow><annotation encoding="application/x-tex">t_1, t_2, \ldots, t_n</annotation></semantics></math> is composed of 4 quantized values (corresponding to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>k</mi><mn>1</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>k</mi><mn>4</mn></msub></mrow><annotation encoding="application/x-tex">k_1, \ldots, k_4</annotation></semantics></math>). When doing autoregressive modelling, we can flatten or interleave them in various ways, resulting in a new sequence with 4 parallel streams and steps <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>s</mi><mn>1</mn></msub><mo>,</mo><msub><mi>s</mi><mn>2</mn></msub><mo>,</mo><mi>…</mi><mo>,</mo><msub><mi>s</mi><mi>m</mi></msub></mrow><annotation encoding="application/x-tex">s_1, s_2, \ldots, s_m</annotation></semantics></math>. The total number of sequence steps <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>S</mi><annotation encoding="application/x-tex">S</annotation></semantics></math> depends on the pattern and original number of steps <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>T</mi><annotation encoding="application/x-tex">T</annotation></semantics></math>. <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>0</mn><annotation encoding="application/x-tex">0</annotation></semantics></math> is a special token indicating empty positions in the pattern.

# 2 Method

<span class="smallcaps">MusicGen</span> consists in an autoregressive transformer-based decoder \[13\], conditioned on a text or melody representation. The (language) model is over the quantized units from an EnCodec  \[7\] audio tokenizer, which provides high fidelity reconstruction from a low frame rate discrete representation. Compression models such as \[7, 14\] employ Residual Vector Quantization (RVQ) which results in several parallel streams. Under this setting, each stream is comprised of discrete tokens originating from different learned codebooks. Prior work, proposed several modeling strategies to handle this issue \[8, 10, 12\]. In this work, we introduce a novel modeling framework, which generalizes to various codebook interleaving patterns, and we explore several variants. Through patterns, we can leverage the internal structure of the quantized audio tokens. Finally, <span class="smallcaps">MusicGen</span> supports conditional generation based on either text or melody.

## 2.1 Audio tokenization

We use EnCodec  \[7\], a convolutional auto-encoder with a latent space quantized using Residual Vector Quantization (RVQ) \[14\], and an adversarial reconstruction loss. Given a reference audio random variable $X \in \mathbb{R}^{d \cdot f_s}$ with $d$ the audio duration and $f_s$ the sample rate, EnCodec encodes it into a continuous tensor with a frame rate $f_r \ll f_s$. This representation is then quantized into $Q \in \{1, \ldots, M\}^{d \cdot f_r \times K}$, with $K$ being the number of codebooks used in RVQ and $M$ being the codebook size. Notice, after quantization we are left with $K$ parallel discrete tokens sequences, each of length $T = d \cdot f_r$, representing the audio sample. In RVQ, each quantizer encodes the quantization error left by the previous quantizer, thus quantized values for different codebooks are in general not independent, and the first codebook is the most important one.

## 2.2 Codebook interleaving patterns (see Fig. 1)

An autoregressive model requires a discrete random sequence $U \in \{1, \ldots, M\}^{S}$ with $S$ the sequence length. By convention, we will take $U_0 = 0$, a deterministic special token indicating the beginning of the sequence. We can then model the distribution $$\begin{equation}

    \forall t > 0, p_t\left(U_{t-1}, \ldots, U_0\right) \triangleq \mathbb{P}\left[U_t | U_{t-1}, \ldots, U_0\right].
\end{equation}$$ Let us build a second sequence of random variables $\tilde{U}$ using the auto-regressive density $p$, e.g. we define recursively $\tilde{U}_0 = 0$, and for all $t > 0$, $$\begin{equation}

    \forall t > 0, \mathbb{P}\left[\tilde{U}_t | \tilde{U}_{t-1} \ldots, \tilde{U}_0\right] = p_t\left(\tilde{U}_{t-1}, \ldots, \tilde{U}_0\right).
\end{equation}$$ Then, we immediately have that $U$ and $\tilde{U}$ follow the same distribution. This means that if we can fit a perfect estimate $\hat{p}$ of $p$ with a deep learning model, then we can fit exactly the distribution of $U$.

As stated before, the main issue with the representation $Q$ we obtained from the EnCodec model is that there are $K$ codebooks for each time step. One solution would be to flatten out $Q$, thus taking $S = d \cdot f_r \cdot K$, e.g. first predicting the first codebook of the first time step, then the second codebook of the first time step, etc. Then, using eq. (1) and eq. (2), we could theoretically fit an exact model of the distribution of $Q$. The downside however is the increased complexity, with part of the gain coming from the lowest sample rate $f_r$ being lost.

More than one possible flattening exists, and not all the $\hat{p}_t$ functions need to be estimated through a single model. For instance, MusicLM \[10\] uses two models, one modeling the flattened first $K/2$ codebooks, and a second one the other $K/2$ flattened codebooks, conditioned on the decision of the first model. In that case, the number of autoregressive steps is still $d f_r \cdot K$.

Another possibility is to consider an autoregressive decomposition, where some codebooks are predicted in *parallel*. For instance, let us define another sequence with $V_0 = 0$ and for all $t \in \{1, \ldots, T\}$, $k \in \{1, \ldots, K\}$, $V_{t, k} = Q_{t, k}$. When dropping the codebook index $k$, e.g. $V_t$, we mean the concatenation of all the codebooks at time $t$. $$\begin{equation}

    p_{t, k}\left(V_{t-1}, \ldots, V_0\right) \triangleq  \mathbb{P}\left[V_{t, k} | V_{t-1}, \cdot, \ldots, V_0\right].
\end{equation}$$ Let’s define again recursively $\tilde{V}_0 = 0$ and for all $t > 0$, $$\begin{equation}

    \forall t > 0, \forall k, \mathbb{P}\left[\tilde{V}_{t, k}\right] = p_{t, k}\left(\tilde{V}_{t-1}, \ldots, \tilde{V}_0\right).
\end{equation}$$ Unlike in (2), we no longer have in the general case that $\tilde{V}$ follows the same distribution as $V$, even assuming we have access to the exact distribution $p_{t, k}$. In fact, we would only have a proper generative model if for all $t$, $(V_{t, k})_k$ are independent conditionally on $V_{t-1}, \ldots, V_0$. As $t$ increases, the errors will compound and the two distributions can grow further apart. Such a decomposition is *inexact*, but allows to keep the original frame rate which can considerably speed up training and inference, especially for long sequences.

In order to experiment with various such decompositions, and measure exactly the impact of using an inexact decomposition, we introduce *codebook interleaving patterns*. Let us consider $\Omega = \{(t, k): \{1, \ldots, d \cdot f_r\}, k \in \{1, \ldots, K\}\}$ be the set of all pairs of time steps and codebook indexes. A codebook pattern is a sequence $P = (P_0, P_1, P_2, \ldots, P_S)$, with $P_0 = \emptyset$, and for all $0 < s \leq S$, $P_s \subset \Omega$, such that $P$ is partition of $\Omega$. We model $Q$ by predicting in parallel all the positions in $P_s$, conditionally on all the positions in $P_0, P_1, \ldots, P_{s-1}$. Pragmatically, we restrict ourselves to patterns where each codebook index appears at most once in any of the $P_s$.

We can now easily define a number of decompositions, for instance the “parallel” pattern given by $$\begin{equation}
    P_s = \{(s, k): k \in \{1, \ldots, K\}\}.
\end{equation}$$

It is also possible to introduce a “delay” between the codebooks, as in Kharitonov et al. \[8\], e.g., $$\begin{equation}
    P_s = \{(s - k + 1, k): k \in \{1, \ldots, K\}, s - k \geq 0\}.
\end{equation}$$

Through empirical evaluations, we show the benefits and drawbacks of various codebook patterns, shedding light on the importance of exact modeling of the parallel codebook sequences.

## 2.3 Model conditioning

Given a textual description matching the input audio $X$, we compute a conditioning tensor $C \in \mathbb{R}^{T_C\times D}$ with $D$ being the inner dimension used in the autoregressive model. Generally, there are three main approaches for representing text for conditional audio generation. Kreuk et al. \[9\] proposed using a pretrained text encoder, specifically T5 \[15\]. Chung et al. \[16\] show that using instruct-based language models provide superior performance. Lastly, Agostinelli et al. et al. \[10, 17, 18, 19\] claimed that joint text-audio representation, such as CLAP \[20\], provides better-quality generations. We experiment with all of the above, respectively: T5 encoder, FLAN-T5, and CLAP.

While text is the prominent approach in conditional generative models nowadays, a more natural approach for music is conditioning on a melodic structure from another audio track or even whistling or humming. Such an approach also allows for an iterative refinement of the model’s output. To support that, we experiment with controlling the melodic structure via jointly conditioning on the input’s chromagram and text description. In preliminary experiments, we observed that conditioning on the raw chromagram often led to reconstructing the original sample, resulting in overfitting. To reduce it, we introduce an information bottleneck by choosing the dominant time-frequency bin in each time step. While a similar capability was shown in Agostinelli et al. \[10\], the authors used supervised proprietary data, which is tedious and costly to collect. In this work, we take an unsupervised approach, eliminating the requirement for supervised data.

## 2.4 Model architecture

Given a codebook pattern, only some codebooks are present at each pattern step $P_s$. We retrieve from $Q$ the values corresponding to the indices in $P_s$. As noted in Sec. 2.2, each codebook is present at most once in $P_s$ or not at all. If it is present, we use a learned embedding table with $N$ entries and dimension $D$ to represent the associated value from $Q$. Otherwise, we use a special token indicating its absence. We sum the contribution from each codebook after this transformation. As $P_0 = \emptyset$, the first input is always the sum of all the special tokens. Finally, we sum a sinusoidal embedding to encode the current step $s$ \[13\].

The input is fed into a transformer with $L$ layers and a dimension $D$. Each layer consists of a causal self-attention block. We then use a cross-attention block that is fed with the conditioning signal $C$. When using melody conditioning, we instead provide the conditioning tensor $C$ as a prefix to the transformer input. The layer ends with a fully connected block consisting of a linear layer from $D$ to $4 \cdot D$ channels, a ReLU, and a linear layer back to $D$ channels. The attention and fully connected blocks are wrapped with a residual skip connection. Layer normalization \[21\] is applied to each block before being summed with the residual skip connection (“pre-norm”).

The output from the transformer decoder at pattern step $P_s$ is transformed into logits prediction for the values of $Q$ taken at the indices given by $P_{s+1}$. Each codebook is present at most once in $P_{s + 1}$. If a codebook is present, the logits prediction is obtained by applying a codebook specific linear layer from $D$ channels to $N$.

# 3 Experimental setup

## 3.1 Models and hyperparameters

We use a non-causal five layers EnCodec model for $32$ kHz monophonic audio with a stride of $640$, resulting in a frame rate of $50$ Hz, and an initial hidden size of $64$, doubling at each of the model’s five layers. The embeddings are quantized with a RVQ with four quantizers, each with a codebook size of $2048$. We follow Défossez et al. \[7\] to train the model on one-second audio segments cropped at random in the audio sequence.

We train autoregressive transformer models at different sizes: $300$M, $1.5$B, $3.3$B parameters. We use a memory efficient Flash attention \[22\] from the xFormers package \[23\] to improve both speed and memory usage with long sequences. We study the impact of the size of the model in Sec. 4. We use the $300$M-parameter model for all of our ablations. We train on $30$-second audio crops sampled at random from the full track. We train the models for $1$M steps with the AdamW optimizer \[24\], a batch size of $192$ examples, $\beta_1=0.9$, $\beta_2=0.95$, a decoupled weight decay of $0.1$ and gradient clipping of $1.0$. We further rely on D-Adaptation based automatic step-sizes \[25\] for the $300$M model as it improves model convergence but showed no gain for the bigger models. We use a cosine learning rate schedule with a warmup of $4000$ steps. Additionally, we use an exponential moving average with a decay of $0.99$. We train the $300$M, $1.5$B and $3.3$B parameter models, using respectively $32$, $64$ and $96$ GPUs, with mixed precision. More specifically, we use float16 as bfloat16 was leading to instabilities in our setup. Finally, for sampling, we employ top-k sampling \[26\] with keeping the top $250$ tokens and a temperature of $1.0$.

 Kreuk et al. \[9\] proposed a text normalization scheme, in which stop words are omitted and the remaining text is lemmatized. We denote this method by text-normalization. When considering musical datasets, additional annotations tags such as musical key, tempo, type of instruments, etc. are often available. We also experiment with concatenating such annotations to the text description. We denote this approach by condition-merging. Finally, we explored using word dropout as another text augmentation strategy. For the final models, we used condition-merging with a probability of $0.25$. Upon merging, we apply a text description dropout with a probability of $0.5$. We use a word dropout with a probability of $0.3$ on the resulting text. A full comparison of the different text preprocessing strategies can be found in Appendix A.2.

We use the “delay” interleaving pattern from Sec. 2.2, This translates $30$ seconds of audio into $1500$ autoregressive steps. For text conditioning, we use the T5 \[15\] text encoder, optionally with the addition of the melody conditioning presented in Section 2.3. We also experiment with FLAN-T5 \[16\], and CLAP \[20\] and compare the performance of <span class="smallcaps">MusicGen</span> using each of these text encoders in the Appendix A.2. For melody conditioning, we compute the chromagrams with a window size of $2^{14}$ and a hop size of $2^{12}$. Using a large window prevents the model from recovering fine temporal details. We further quantize the chromagram by taking the argmax at each time step. We follow a similar approach to Kreuk et al. \[9\] and implement classifier-free guidance when sampling from the model’s logits. Specifically, during training we drop the condition with a probability of $0.2$ and during inference we use a guidance scale of $3.0$.

## 3.2 Datasets

We use 20K hours of licensed music to train <span class="smallcaps">MusicGen</span>. Specifically, we rely on an internal dataset of 10K high-quality music tracks, and on the ShutterStock and Pond5 music data collections[^1] with respectively 25K and 365K instrument-only music tracks. All datasets consist of full-length music sampled at 32 kHz with metadata composed of a textual description and information such as the genre, BPM, and tags. We downmix the audio to mono unless stated otherwise.

For the main results and comparison with prior work, we evaluate the proposed method on the MusicCaps benchmark \[10\]. MusicCaps is composed of $5.5$K samples (ten-second long) prepared by expert musicians and a $1$K subset balanced across genres. We report objective metrics on the unbalanced set, while we sample examples from the genre-balanced set for qualitative evaluations. For melody evaluation and the ablation studies, we use samples from an in-domain held out evaluation set of $528$ music tracks, with no artist overlap with the training set.

|  | <span class="smallcaps">MusicCaps</span> Test Set |  |  |  |  |
|:---|---:|---:|---:|:--:|:--:|
| 2-6 <span class="smallcaps">Model</span> | <span class="smallcaps">Fad</span>$_{vgg} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Clap</span>$_{scr} \uparrow$ | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| Riffusion | 14.8 | 2.06 | 0.19 | 79.31$\pm$1.37 | 74.20$\pm$2.17 |
| Mousai | 7.5 | 1.59 | 0.23 | 76.11$\pm$1.56 | 77.35$\pm$1.72 |
| MusicLM | 4.0 | \- | \- | 80.51$\pm$1.07 | 82.35$\pm$1.36 |
| Noise2Music | **2.1** | \- | \- | \- | \- |
| <span class="smallcaps">MusicGen</span> w.o melody (300M) | 3.1 | 1.28 | 0.31 | 78.43$\pm$1.30 | 81.11$\pm$1.31 |
| <span class="smallcaps">MusicGen</span> w.o melody (1.5B) | 3.4 | 1.23 | **0.32** | 80.74$\pm$1.17 | **83.70**$\pm$1.21 |
| <span class="smallcaps">MusicGen</span> w.o melody (3.3B) | 3.8 | **1.22** | 0.31 | **84.81**$\pm$0.95 | 82.47$\pm$1.25 |
| <span class="smallcaps">MusicGen</span> w. random melody (1.5B) | 5.0 | 1.31 | 0.28 | 81.30$\pm$1.29 | 81.98$\pm$1.79 |

Table 1: Text-to-Music generation. We compare objective and subjective metrics for <span class="smallcaps">MusicGen</span> against a number of baselines. We report both mean and CI95 scores. The Mousai model is retrained on the same dataset, while for MusicLM we use the public API for human studies. We report the original FAD on MusicCaps for Noise2Music and MusicLM. “<span class="smallcaps">MusicGen</span> w. random melody” refers to <span class="smallcaps">MusicGen</span> trained with chromagram and text. At evaluation time, we sample the chromagrams at random from a held-out set.

## 3.3 Evaluation

We compare <span class="smallcaps">MusicGen</span> to two baselines for text-to-music generation: Riffusion \[27\] and Mousai \[28\]. We use the open source Riffusion model to run inference [^2]. For Mousai, we train a model using our dataset for a fair comparison, using the open source implementation provided by the authors[^3]. Additionally, when possible, we compare to MusicLM \[10\] and Noise2Music \[29\].

We evaluate the proposed method using objective and subjective metrics. For the objective methods, we use three metrics: the Fréchet Audio Distance (FAD), the Kullback-Leiber Divergence (KL) and the CLAP score (CLAP). We report the FAD \[30\] using the official implementation in Tensorflow with the VGGish model [^4]. A low FAD score indicates the generated audio is plausible. Following Kreuk et al. \[9\], we use a state-of-the-art audio classifier trained for classification on AudioSet \[31\] to compute the KL-divergence over the probabilities of the labels between the original and the generated music. The generated music is expected to share similar concepts with the reference music when the KL is low. Last, the CLAP score \[20, 18\] is computed between the track description and the generated audio to quantify audio-text alignment, using the official pretrained CLAP model [^5].

For the human studies, we follow the same setup as in Kreuk et al. \[9\]. We ask human raters to evaluate two aspects of the audio samples (i) overall quality (<span class="smallcaps">Ovl</span>), and (ii) relevance to the text input (<span class="smallcaps">Rel</span>). For the overall quality test, raters were asked to rate the perceptual quality of the provided samples in a range of $1$ to $100$. For the text relevance test, raters were asked to rate the match between audio and text on a scale of $1$ to $100$. Raters were recruited using the Amazon Mechanical Turk platform. We evaluate randomly sampled files, where each sample was evaluated by at least $5$ raters. We use the CrowdMOS package[^6] to filter noisy annotations and outliers. We remove annotators who did not listen to the full recordings, annotators who rate the reference recordings less than $85$, and the rest of the recommended recipes from CrowdMOS \[32\]. For fairness, all samples are normalized at ${-}14$dB LUFS \[33\].

# 4 Results

We start by presenting results of the proposed method on the task of text-to-music generation and compare <span class="smallcaps">MusicGen</span> to prior work in the field. Next, we evaluate the ability of the proposed method to generate music conditioned on melodic features. We further show how to simply extend our codebook patterns for stereo audio generation. We conclude with an ablation study. Music samples, code, and models are available at [github.com/facebookresearch/audiocraft](https://github.com/facebookresearch/audiocraft).

## 4.1 Comparison with the baselines

Table 1 presents the comparison of the proposed method against Mousai, Riffusion, MusicLM, and Noise2Music. As there is no official implementation of Noise2Music, nor pre-trained model, we report only FAD on MusicCaps, which is reported in the Noise2Music manuscript. Similarly, MusicLM implementation is not public. We use the MusicLM public demo[^7] for our subjective tests while reporting the FAD as reported by the authors. While the original MusicLM model is trained on data with vocals, the model behind the API is instrument-only. For the human study, we restrict ourselves to $40$ instrument-only samples from MusicCaps. To prevent leakage in <span class="smallcaps">MusicGen</span> trained with chromagram, we sample chromagrams at random from a held-out set during test time.

Results suggest that <span class="smallcaps">MusicGen</span> performs better than the evaluated baselines as evaluated by human listeners, both in terms of audio quality and adherence to the provided text description. Noise2Music performs the best in terms of FAD on MusicCaps, followed by <span class="smallcaps">MusicGen</span> trained with text conditioning. Interestingly, adding a melody conditioning degrades the objective metrics, however, it does not significantly affect human ratings, while still being superior to the evaluated baselines.

We notice that for the worst rated model, the FAD is correlated with the overall subjective rating, but it is not the case for the best rated models. We noticed that a large number of samples in MusicCaps \[10\] contains a description stating that the recording is "noisy". It is possible that due to those noisy samples, improvements in the quality of the generated audio might deteriorate the FAD on MusicCaps once a certain quality threshold is achieved.

## 4.2 Melody evaluation

We evaluate <span class="smallcaps">MusicGen</span>, conditioned jointly on textual and melodic representations, using objective and subjective metric on the held out evaluation set. For the objective evaluation, we introduce a new metric: chroma cosine-similarity, which measures the average cosine-similarity between frames corresponding to the same time steps, taken from the quantized chroma of the reference and the generated samples. We evaluate using $1000$ randomly sampled files from a held-out set. To better evaluate the relation between the conditioned melody to the generated music, we introduce another human study. To that end, we present human raters with a reference musical piece, followed by a set of generated pieces. For each generated sample, the listeners are asked to rate how well the melody of the generated piece matches that of the reference on a scale of $1$ to $100$. We use $40$ samples of $10$ seconds at random from the held-out set. Results are reported in Table 2. Results suggest that <span class="smallcaps">MusicGen</span> trained with chromagram conditioning successfully generates music that follows a given melody. Thus, allowing for better control over the generated output. Interestingly, <span class="smallcaps">MusicGen</span> is robust to dropping the chroma at inference time with both <span class="smallcaps">Ovl.</span> and <span class="smallcaps">Rel.</span> staying roughly the same.

|  | In Domain Test Set |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|
| 3-6 <span class="smallcaps">Train condition</span> | <span class="smallcaps">Test condition</span> | <span class="smallcaps">Sim.</span> $\uparrow$ | <span class="smallcaps">Mel.</span> $\uparrow$ | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| Text | Text | 0.10 | 64.44$\pm$0.83 | 82.18$\pm$1.21 | 81.54$\pm$1.22 |
| Text+Chroma | Text | 0.10 | 61.89$\pm$0.96 | 81.65$\pm$1.13 | **82.50**$\pm$0.98 |
| Text+Chroma | Text+Chroma | **0.66** | **72.87$\pm$0.93** | **83.94**$\pm$1.99 | 80.28$\pm$1.06 |

Table 2: We report cosine similarity between reference and generated melody (<span class="smallcaps">Sim.</span>) and subjective metrics including alignment with the melody (<span class="smallcaps">Mel.</span>). All results are reported for <span class="smallcaps">MusicGen</span> 1.5B.

## 4.3 Fine-tuning for stereophonic generation

We experiment with for extending generation to stereophonic data. We use the same EnCodec tokenizer, which we applied independently to the left and right channels, providing $2 \cdot K = 8$ codebooks per frame. Starting from a pre-trained monophonic <span class="smallcaps">MusicGen</span> model, we fine tune it for 200K batches the same dataset with stereo audio. We reuse the “delay” pattern, with two possible variations: (i) “stereo delay” introduces a delay between the left and right channels for the same codebook level, while (ii) “stereo partial delay” apply the same delay to the left and right channel codebooks for a given level, as depicted in Figure 2. Note that using this simple strategy, we can generate stereo audio *at no extra computational cost*. We provide in Table 3 the subjective evaluations for those models. We notice that when downmixing the stereo output to mono, we are almost equivalent in perceived quality to a mono model. Stereo audio was overall rated higher than the mono counterpart, and the “stereo partial delay” benefits from a small boost both in overall quality and text relevance compared with the “stereo delay” pattern.

![](images/df08490717ae2dda1f2ef57b533571ac3c365c952be3b10a3add760241a3423f.webp)

Figure 2a: Visualizing codebook patterns for stereo models with two possible interleaving of the left (blue) and right (red) codebooks. For a given codebook index, the “stereo delay” pattern uses different delays for the left and right channels, while the “stereo partial delay” predicts the two channels in parallel.

![](images/f7fd5c1b7a66a8471b1301f1c3e0846db7da1aceb47b43d31008864e25612fdf.webp)

Figure 2b: Memorization results for the first codebook tokens on 5-second audio generations, considering exact (solid line) and 80% partial (dashed line) matches when prompted with extracts of varying duration from the train set.

Figure 2: Stereo codebooks (left) and memorization results (right)

|  | <span class="smallcaps">MusicCaps</span> Test Set |  |  |
|:---|:---|:--:|:--:|
| 3-4 <span class="smallcaps">Cb. Pattern</span> | <span class="smallcaps">Stereo?</span> | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| *Mono Delay* |  | 84.95$\pm$1.60 | **80.61**$\pm$1.22 |
| *Stereo Partial Delay* | \* | 84.49$\pm$1.80 | 79.39$\pm$1.16 |
| *Stereo Partial Delay* |  | **86.73**$\pm$1.06 | **80.41**$\pm$1.15 |
| *Stereo Delay* |  | 85.51$\pm$1.21 | 78.32 $\pm$1.21 |

Table 3: Stereophonic Text-to-Music generation. EnCodec processes separately the left and right channels, giving us 8 codebooks instead of 4. We experiment with two codebook patterns, depicted in Figure 2. We also measure one of the stereo model after being downmixed to mono. We use a 1.5B <span class="smallcaps">MusicGen</span> model conditioned only on text.

\
: downmixed to mono after generation.

## 4.4 Ablation

This section provides an ablation study for the different codebook patterns, together with results for model scales and a memorization study. Additionally, we present results for different text augmentation strategies, text encoders, and audio tokenization models in Sec. A.2. All ablations are performed using $1$K samples of $30$ seconds, randomly sampled from the held-out evaluation set.

|  | In Domain Test Set |  |  |  |  |  |
|:---|:--:|---:|---:|---:|:--:|:--:|
| 3-7 <span class="smallcaps">Configuration</span> | Nb. steps | <span class="smallcaps">Fad</span>$_{\text{vgg}} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Clap</span>$_{\text{scr}} \uparrow$ | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| Delay | 1500 | 0.96 | 0.52 | 0.35 | **79.69**$\pm$1.46 | 79.67$\pm$1.41 |
| Partial delay | 1500 | 1.51 | 0.54 | 0.32 | 79.13$\pm$1.56 | 79.67$\pm$1.46 |
| Parallel | 1500 | 2.58 | 0.62 | 0.27 | 72.21$\pm$2.49 | 80.30$\pm$1.43 |
| Partial flattening | 3000 | 1.32 | 0.54 | 0.34 | 78.56$\pm$1.86 | 79.18$\pm$1.49 |
| Coarse first | 3000 | 1.98 | 0.56 | 0.30 | 74.42$\pm$2.28 | 76.55$\pm$1.67 |
| Flattening | 6000 | **0.86** | **0.51** | **0.37** | **79.71**$\pm$1.58 | **82.03**$\pm$1.1 |

Table 4: Codebook patterns. We compare different codebook interleaving patterns on $30$-seconds, audio sequences. The “flattening” pattern achieves the best scores. The “delay” and “partial flattening” patterns achieve similar scores, while “parallel” obtains worse scores.

We evaluate various codebook patterns using the framework from Sec. 2.2, with $K=4$, given by the audio tokenization model. Table 1 reports results with the “delay” pattern. The “partial delay” consists in delaying by the same amount the codebooks 2, 3, and 4. The “parallel” pattern predicts all the codebooks from the same time step in parallel. The “coarse first” pattern first predicts codebook 1 for all steps, then predicts in parallel codebooks 2, 3, and 4. Thus, this pattern has twice the steps compared to other patterns. “Partial flattening” is similar, but instead of sampling first codebook 1 for all steps, it interleaves them with the parallel sampling of codebooks 2, 3, and 4. Finally, the “flattening” pattern consists in flattening all the codebooks, similar to MusicLM \[10\]. We report objective and subjective evaluations in Table 4. While flattening improves generation, it comes at a high computational cost and similar performance can be reached for a fraction of this cost using a simple delay approach.

In Table 5 we report results for different model sizes, namely 300M, 1.5B, and 3.3B parameter models. As expected, scaling the model size results in better scores, however this comes at the expense of longer training and inference time. Regarding subjective evaluations, the overall quality is optimal at 1.5B, but a larger model can better understand the text prompt.

Following \[10\], we analyze the memorization abilities of <span class="smallcaps">MusicGen</span>. We only consider the first stream of codebooks from <span class="smallcaps">MusicGen</span> as it contains the coarser-grain information. We randomly select $N=20,000$ examples from our training set and for each one we feed the model with a prompt of EnCodec codebooks corresponding to the original audio and the conditioning information. We generate a continuation of 250 audio tokens (5 second-long audio) using greedy decoding. We report exact matches as the fraction of examples for which the generated audio tokens and source audio tokens are identical over the whole sequence. In addition, we report partial matches as the fraction of the training examples for which the generated and source sequences have at least $80\%$ of the audio tokens matching. We present the memorization results for the different model sizes when varying the length of the audio prompt in Figure 2.

|  | In Domain Test Set |  |  |  |  |  |  |  |  |
|---:|---:|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 5-10 Dim. | Heads | Depth | \# Param. | <span class="smallcaps">Ppl</span>$\downarrow$ | <span class="smallcaps">Fad</span>$_{\text{vgg}} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Clap</span>$_{\text{scr}} \uparrow$ | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| 1024 | 16 | 24 | 300M | 56.1 | 0.96 | 0.52 | 0.35 | 78.3$\pm$1.4 | 82.5 $\pm$1.6 |
| 1536 | 24 | 48 | 1.5B | 48.4 | 0.86 | **0.50** | 0.35 | **81.9**$\pm$1.4 | 82.9$\pm$1.5 |
| 2048 | 32 | 48 | 3.3B | **46.1** | **0.82** | **0.50** | **0.36** | 79.2$\pm$1.3 | **83.5**$\pm$1.3 |

Table 5: Model scale. We compare 3 scales for our method, and evaluate it on an internal test set to limit the impact of the out of domain prediction issues we observed with MusicCaps. In terms of objective metrics we observe a continuous improvement of the metrics, although subjective quality stop improving at 1.5B parameters. A 3.3B model however seems to better fit the text prompt.

# 5 Related work

In recent years, the prominent approach is to represent the music signals in a compressed representation, discrete or continuous, and apply a generative model on top of it. Lakhotia et al. \[34\] proposed quantizing speech representation using k-means to construct speech language models. Recently, Défossez et al. et al. \[7, 14\] proposed to apply a VQ-VAE directly on the raw waveform using residual vector quantization. Later, several studies used such representation for text-to-audio generation. Next, we discuss the recent research in audio generation.

Music generation has been long studied under various setups. Dong et al. \[35\] proposed a GAN-based approach for symbolic music generation. Bassan et al. \[36\] proposed an unsupervised segmentation for symbolic music which can be later used for generation. Ycart et al. \[37\] proposed modeling polyphonic music modeling using recurrent neural networks.  Ji et al. \[38\] conducted a comprehensive survey therein for deep learning methods for music generation.

Dhariwal et al. \[39\] proposed representing music samples in multiple streams of discrete representations using a hierarchical VQ-VAE. Next, two sparse transformers applied over the sequences to generate music. Gan et al. \[40\] proposed generating music for a given video, while predicting its midi notes. Recently, Agostinelli et al. \[10\] proposed representing music using multiple streams of “semantic tokens” and “acoustic tokens”. Then, they applied a cascade of transformer decoders conditioned on a textual-music joint representation \[41\]. Donahue et al. \[11\] followed a similar modeling approach, but for the task of singing-to-accompaniment generation.

An alternative approach is using diffusion models. Schneider et al. et al. \[28, 29, 42, 27\] proposed using a latent diffusion model for the task of text-to-music. Schneider et al. \[28\] proposed using diffusion models for both audio encoder-decoder and latent generation. Huang et al. \[29\] proposed a cascade of diffusion model to generate audio and gradually increase its sampling rate. Forsgren and Martiros() \[27\] proposed fine-tuning Stable Diffusion Rombach et al. \[43\] using spectrograms to generate five-second segments, then, using image-to-image mapping and latent interpolation to generate long sequences.

Several studies were proposed for text-to-audio (environmental sounds) generation. Yang et al. \[44\] proposed representing audio spectrograms using a VQ-VAE, then applying a discrete diffusion model conditioned on textual CLIP embeddings for the generation part \[45\]. Kreuk et al. \[9\] proposed applying a transformer language model over discrete audio representation, obtained by quantizing directly time-domain signals using EnCodec  \[7\]. Sheffer and Adi \[19\] followed a similar approach to Kreuk et al. \[9\] for image-to-audio generation. Huang et al. et al. \[18, 17\] proposed using latent diffusion models for the task of text-to-audio, while extending it to various other tasks such as inpainting, image-to-audio, etc.

# 6 Discussion

We introduced <span class="smallcaps">MusicGen</span>, a state-of-the-art single stage controllable music generation model that can be conditioned on text and melody. We demonstrated that simple codebook interleaving strategies can be used to achieve high quality generation, even in stereo, while reducing the number of autoregressive time steps compared to the flattening approach. We provided a comprehensive study of the impact of model sizes, conditioning methods, and text pre-processing techniques. We also introduced a simple chromagram-based conditioning for controlling the melody of the generated audio.

Our simple generation method does not allow us to have fine-grained control over adherence of the generation to the conditioning, we rely mostly on CF guidance. Also, while it is relatively straightforward to do data augmentation for text conditioning, conditioning on audio warrants further research on data augmentation, types and amount of guidance.

Large scale generative models present ethical challenges. We first ensured that all the data we trained on was covered by legal agreements with the right holders, in particular through an agreement with ShutterStock. A second aspect is the potential lack of diversity in the dataset we used, which contains a larger proportion of western-style music. However, we believe the simplification we operate in this work, e.g., using a single stage language model and a reduced number of auto-regressive steps, can help broaden the applications to new datasets. Generative models can represent an unfair competition for artists, which is an open problem. Open research can ensure that all actors have equal access to these models. Through the development of more advanced controls, such as the melody conditioning we introduced, we hope that such models can become useful both to music amateurs and professionals.

# Acknowledgements.

The authors would like to thank Mary Williamson, Rashel Moritz and Joelle Pineau for supporting this project, thank Justin Luk, Prash Jain, Sidd Srinivasan, Rod Duenes, and Philip Woods for the dataset, and thank the xformers team: Daniel Haziza, Francisco Massa, and Michael Ramamonjisoa for the technical discussions.

This paper was submitted in the wake of the tragic terror attack perpetrated by Hamas on October 7, 2023, which has left the Israeli nation profoundly devastated. The assault greatly impacted us at a personal level, thereby significantly impacting the course of this research work. This paper was finalized while we grieve and mourn our friends and family, under great stress, with scientific considerations being the last thing on our minds. It may contain subtle errors.

In memory of the countless lives shattered by Hamas actions.

## References

[1] Meinard Müller. *Fundamentals of music processing: Audio, analysis, algorithms, applications*, volume 5. Springer, 2015.

[2] Evelina Fedorenko, Josh H McDermott, Sam Norman-Haignere, and Nancy Kanwisher. Sensitivity to musical structure in the human brain. *Journal of neurophysiology*, 108 (12): 3289–3300, 2012.

[3] Sam V Norman-Haignere, Nancy Kanwisher, Josh H McDermott, and Bevil R Conway. Divergence in the functional organization of human and macaque auditory cortex revealed by fmri responses to harmonic tones. *Nature neuroscience*, 22 (7): 1057–1060, 2019.

[4] Randall Balestriero, Mark Ibrahim, Vlad Sobal, Ari Morcos, Shashank Shekhar, Tom Goldstein, Florian Bordes, Adrien Bardes, Gregoire Mialon, Yuandong Tian, et al. A cookbook of self-supervised learning. *arXiv preprint arXiv:2304.12210*, 2023.

[5] Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, et al. Llama: Open and efficient foundation language models. *arXiv preprint arXiv:2302.13971*, 2023.

[6] Xu Tan, Tao Qin, Frank Soong, and Tie-Yan Liu. A survey on neural speech synthesis. *arXiv preprint arXiv:2106.15561*, 2021.

[7] Alexandre Défossez, Jade Copet, Gabriel Synnaeve, and Yossi Adi. High fidelity neural audio compression. *arXiv preprint arXiv:2210.13438*, 2022.

[8] Eugene Kharitonov, Ann Lee, Adam Polyak, Yossi Adi, Jade Copet, Kushal Lakhotia, Tu Anh Nguyen, Morgane Riviere, Abdelrahman Mohamed, Emmanuel Dupoux, et al. Text-free prosody-aware generative spoken language modeling. In *Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers)*, pages 8666–8681, 2022.

[9] Felix Kreuk, Gabriel Synnaeve, Adam Polyak, Uriel Singer, Alexandre Défossez, Jade Copet, Devi Parikh, Yaniv Taigman, and Yossi Adi. Audiogen: Textually guided audio generation. *arXiv preprint arXiv:2209.15352*, 2022.

[10] Andrea Agostinelli, Timo I Denk, Zalán Borsos, Jesse Engel, Mauro Verzetti, Antoine Caillon, Qingqing Huang, Aren Jansen, Adam Roberts, Marco Tagliasacchi, et al. Musiclm: Generating music from text. *arXiv preprint arXiv:2301.11325*, 2023.

[11] Chris Donahue, Antoine Caillon, Adam Roberts, Ethan Manilow, Philippe Esling, Andrea Agostinelli, Mauro Verzetti, Ian Simon, Olivier Pietquin, Neil Zeghidour, et al. Singsong: Generating musical accompaniments from singing. *arXiv preprint arXiv:2301.12662*, 2023.

[12] Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, et al. Neural codec language models are zero-shot text to speech synthesizers. *arXiv preprint arXiv:2301.02111*, 2023.

[13] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. Attention is all you need. In I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett, editors, *Advances in Neural Information Processing Systems*, volume 30. Curran Associates, Inc., 2017. URL <https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf>.

[14] Neil Zeghidour, Alejandro Luebs, Ahmed Omran, Jan Skoglund, and Marco Tagliasacchi. Soundstream: An end-to-end neural audio codec. *IEEE/ACM Transactions on Audio, Speech, and Language Processing*, 2021.

[15] Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *The Journal of Machine Learning Research*, 21 (1): 5485–5551, 2020.

[16] Hyung Won Chung, Le Hou, Shayne Longpre, Barret Zoph, Yi Tay, William Fedus, Eric Li, Xuezhi Wang, Mostafa Dehghani, Siddhartha Brahma, et al. Scaling instruction-finetuned language models. *arXiv preprint arXiv:2210.11416*, 2022.

[17] Haohe Liu, Zehua Chen, Yi Yuan, Xinhao Mei, Xubo Liu, Danilo Mandic, Wenwu Wang, and Mark D Plumbley. Audioldm: Text-to-audio generation with latent diffusion models. *arXiv preprint arXiv:2301.12503*, 2023.

[18] Rongjie Huang, Jiawei Huang, Dongchao Yang, Yi Ren, Luping Liu, Mingze Li, Zhenhui Ye, Jinglin Liu, Xiang Yin, and Zhou Zhao. Make-an-audio: Text-to-audio generation with prompt-enhanced diffusion models. *arXiv preprint arXiv:2301.12661*, 2023.

[19] Roy Sheffer and Yossi Adi. I hear your true colors: Image guided audio generation. In *ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)*, pages 1–5. IEEE, 2023.

[20] Yusong Wu\*, Ke Chen\*, Tianyu Zhang\*, Yuchen Hui\*, Taylor Berg-Kirkpatrick, and Shlomo Dubnov. Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation. In *IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP*, 2023.

[21] Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. Layer normalization. *arXiv preprint arXiv:1607.06450*, 2016.

[22] Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, and Christopher Ré. FlashAttention: Fast and memory-efficient exact attention with IO-awareness. In *Advances in Neural Information Processing Systems*, 2022.

[23] Benjamin Lefaudeux, Francisco Massa, Diana Liskovich, Wenhan Xiong, Vittorio Caggiano, Sean Naren, Min Xu, Jieru Hu, Marta Tintore, Susan Zhang, Patrick Labatut, and Daniel Haziza. xformers: A modular and hackable transformer modelling library. <https://github.com/facebookresearch/xformers>, 2022.

[24] Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. *arXiv preprint arXiv:1711.05101*, 2017.

[25] Aaron Defazio and Konstantin Mishchenko. Learning-rate-free learning by d-adaptation. *arXiv preprint arXiv:2301.07733*, 2023.

[26] Angela Fan, Mike Lewis, and Yann Dauphin. Hierarchical neural story generation. *arXiv preprint arXiv:1805.04833*, 2018.

[27] S Forsgren and H Martiros. Riffusion-stable diffusion for real-time music generation. 2022. *URL https://riffusion. com/about*.

[28] Flavio Schneider, Zhijing Jin, and Bernhard Schölkopf. Mo$\backslash$^ usai: Text-to-music generation with long-context latent diffusion. *arXiv preprint arXiv:2301.11757*, 2023.

[29] Qingqing Huang, Daniel S Park, Tao Wang, Timo I Denk, Andy Ly, Nanxin Chen, Zhengdong Zhang, Zhishuai Zhang, Jiahui Yu, Christian Frank, et al. Noise2music: Text-conditioned music generation with diffusion models. *arXiv preprint arXiv:2302.03917*, 2023.

[30] Kevin Kilgour, Mauricio Zuluaga, Dominik Roblek, and Matthew Sharifi. Fr$\backslash$’echet audio distance: A metric for evaluating music enhancement algorithms. *arXiv preprint arXiv:1812.08466*, 2018.

[31] Khaled Koutini, Jan Schlüter, Hamid Eghbal-zadeh, and Gerhard Widmer. Efficient training of audio transformers with patchout. *arXiv preprint arXiv:2110.05069*, 2021.

[32] Flávio Ribeiro, Dinei Florêncio, Cha Zhang, and Michael Seltzer. Crowdmos: An approach for crowdsourcing mean opinion score studies. In *2011 IEEE international conference on acoustics, speech and signal processing (ICASSP)*, pages 2416–2419. IEEE, 2011.

[33] ITU-R. Algorithms to measure audio programme loudness and true-peak audio level, 2017.

[34] Kushal Lakhotia, Eugene Kharitonov, Wei-Ning Hsu, Yossi Adi, Adam Polyak, Benjamin Bolte, Tu-Anh Nguyen, Jade Copet, Alexei Baevski, Abdelrahman Mohamed, et al. On generative spoken language modeling from raw audio. *Transactions of the Association for Computational Linguistics*, 9: 1336–1354, 2021.

[35] Hao-Wen Dong, Wen-Yi Hsiao, Li-Chia Yang, and Yi-Hsuan Yang. Musegan: Multi-track sequential generative adversarial networks for symbolic music generation and accompaniment. In *Proceedings of the AAAI Conference on Artificial Intelligence*, volume 32, 2018.

[36] Shahaf Bassan, Yossi Adi, and Jeffrey S Rosenschein. Unsupervised symbolic music segmentation using ensemble temporal prediction errors. *arXiv preprint arXiv:2207.00760*, 2022.

[37] Adrien Ycart, Emmanouil Benetos, et al. A study on lstm networks for polyphonic music sequence modelling. ISMIR, 2017.

[38] Shulei Ji, Jing Luo, and Xinyu Yang. A comprehensive survey on deep music generation: Multi-level representations, algorithms, evaluations, and future directions. *arXiv preprint arXiv:2011.06801*, 2020.

[39] Prafulla Dhariwal, Heewoo Jun, Christine Payne, Jong Wook Kim, Alec Radford, and Ilya Sutskever. Jukebox: A generative model for music. *arXiv preprint arXiv:2005.00341*, 2020.

[40] Chuang Gan, Deng Huang, Peihao Chen, Joshua B Tenenbaum, and Antonio Torralba. Foley music: Learning to generate music from videos. In *Computer Vision–ECCV 2020: 16th European Conference, Glasgow, UK, August 23–28, 2020, Proceedings, Part XI 16*, pages 758–775. Springer, 2020.

[41] Qingqing Huang, Aren Jansen, Joonseok Lee, Ravi Ganti, Judith Yue Li, and Daniel PW Ellis. Mulan: A joint embedding of music audio and natural language. *arXiv preprint arXiv:2208.12415*, 2022.

[42] Kinyugo Maina. Msanii: High fidelity music synthesis on a shoestring budget. *arXiv preprint arXiv:2301.06468*, 2023.

[43] Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In *Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition*, pages 10684–10695, 2022.

[44] Dongchao Yang, Jianwei Yu, Helin Wang, Wen Wang, Chao Weng, Yuexian Zou, and Dong Yu. Diffsound: Discrete diffusion model for text-to-sound generation. *arXiv preprint arXiv:2207.09983*, 2022.

[45] Alec Radford, Jong Wook Kim, Chris Hallacy, Aditya Ramesh, Gabriel Goh, Sandhini Agarwal, Girish Sastry, Amanda Askell, Pamela Mishkin, Jack Clark, et al. Learning transferable visual models from natural language supervision. In *International conference on machine learning*, pages 8748–8763. PMLR, 2021.

[46] Alexandre Défossez, Nicolas Usunier, Léon Bottou, and Francis Bach. Music source separation in the waveform domain. *arXiv preprint arXiv:1911.13254*, 2019.

[47] Rithesh Kumar, Prem Seetharaman, Alejandro Luebs, Ishaan Kumar, and Kundan Kumar. High-fidelity audio compression with improved rvqgan. *arXiv preprint arXiv:2306.06546*, 2023.

# A Appendix

![](images/510eb2f612df954bce17e3a80be56b542513f78079975aee9516e3eef60df533.webp)

Figure A.1: Visualizing partial flattening and partial delays codebook patterns applied on a sequence with 4 parallel streams of quantized values (corresponding to <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>k</mi><mn>1</mn></msub><annotation encoding="application/x-tex">k_1</annotation></semantics></math>, …, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>k</mi><mn>4</mn></msub><annotation encoding="application/x-tex">k_4</annotation></semantics></math>) and <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> time steps (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>t</mi><mn>1</mn></msub><annotation encoding="application/x-tex">t_1</annotation></semantics></math>, …, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>k</mi><mi>n</mi></msub><annotation encoding="application/x-tex">k_n</annotation></semantics></math>). “Partial flattening” separates the first codebook in dedicated steps and interleaves them with the parallel sampling of codebooks 2, 3, and 4, leading the number of interleaved sequences steps <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>M</mi><annotation encoding="application/x-tex">M</annotation></semantics></math> to be twice the number of original steps <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math>. The “partial delay” pattern consists in delaying by the same amount the codebooks 2, 3, and 4, in our case we use a delay of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mn>1</mn><annotation encoding="application/x-tex">1</annotation></semantics></math>. The total number of steps of the interleave sequences is <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>N</mi><annotation encoding="application/x-tex">N</annotation></semantics></math> (excluding the last step for simplicity).

![](images/20fc9ebbc9ea28fb346fadbf789ce6f6d0c01f181690e44cd4015b794945a6cc.webp)

Figure A.2: Visualization of quantized chromagram bins over time from reference melody (left), generated music conditioned on chroma and text (middle) and generated music with text-only conditioning (right). Each row is generated using a different chroma condition, all rows share the same text condition: “90s rock song with electric guitar and heavy drums”. We observe strong adherence to the input melody for the music samples generated with chroma conditioning while rendering novel styles guided by the input text.

![](images/57ededa63b1f9452aed0ce80240e4208bcd71327ef6b618ba69745960a30d5d4.webp)

Figure A.3: Histogram of the top 50 musical genres in the training dataset.

## A.1 Experimental details

Figure A.1 provides a visual description of the additional codebook patterns introduced for the ablation in Sec. 4, namely “partial flattening” and “partial delay” patterns. The intuition behind such patterns is driven by the fact that the first codebook from RVQ is the most important one and predicting the rest of the codebooks in parallel would allow to limit the introduced flattening or delay while maintaining good modeling performance.

In this work, we provide an unsupervised approach for melody conditioning through conditioning on the chromagram representation. As shown in Figure A.2, chromagram-based conditioning successfully preserves the melodic structure when generating novel music samples. In preliminary experiments, we noticed that the chromagram tends to be dominated by the lower frequency instruments, mainly by the drums and bass. To mitigate that, we used Demucs \[46\] to first decompose the reference track into four components: drums, bass, vocals, and other. Next, we omit the drums and bass to recover the melodic structure of the residual waveform. Finally, we extract the quantized chromagram to create the conditioning that is later fed to the model.

We provide in Figure A.3 a histogram of the top 50 musical genres present in the dataset. We notice a clear dominance of the Dance/EDM genre, which in our experience is also one of the genres that is best generated by <span class="smallcaps">MusicGen</span>. While we tried to explore a number of resampling scheme to boost the importance of other genres, we observed that oversampling less represented genres would often lead to a worse model overall.

## A.2 Additional experimental results

We provide further ablation studies on the core components of <span class="smallcaps">MusicGen</span>, namely the text encoder used for text conditioning described in Sec. 2.3, text augmentation strategies presented in Sec. 3.1, and the used audio tokenization model. We report results on the MusicCaps dataset to better understand out-of-domain generalization abilities of the different approaches. Finally, we share additional experimental results on optimization methods.

We investigate the impact of the text encoder, comparing three different encoders: T5 \[15\] [^8], Flan-T5 \[16\][^9] and CLAP \[20\] [^10] with a quantization bottleneck. For the CLAP-based encoder, similarly to Agostinelli et al. \[10\] we rely on the music embeddings during training and the text embeddings at inference time and we train a RVQ layer on top of the extracted embeddings. More specifically, we first normalize the embeddings and use RVQ with 12 quantizers, each with a codebook size of 1024. Quantizing the CLAP embeddings leads to a homogeneous representation with the discrete tokens further reducing the gap between the audio encoding used at train time and text encoding at test time. We report results for the different text encoders in Table A.1. Both T5 and Flan-T5 perform similarly in terms of objective metrics, the overall quality being slighly better for T5. The CLAP-based model however suffers worse objective and subjective metrics, with the exception of the CLAP score which rely on the same underlying audio and text encoder.

|  | <span class="smallcaps">MusicCaps</span> Test Set |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-6 <span class="smallcaps">Model</span> | <span class="smallcaps">Fad</span>$_{vgg} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Clap</span>$_{scr} \uparrow$ | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| T5 | **3.12** | **1.29** | 0.31 | 85.04$\pm$1.23 | **87.33$\pm$1.9** |
| Flan-T5 | 3.36 | 1.30 | 0.32 | **85.54$\pm$1.01** | 85.00$\pm$1.63 |
| CLAP | 4.16 | 1.36 | 0.35 | 82.13$\pm$1.29 | 83.56$\pm$1.54 |
| CLAP (no normalization) | 4.14 | 1.38 | 0.35 | 84.87$\pm$1.25 | 85.06$\pm$1.72 |
| CLAP (no quantization) | 5.07 | 1.37 | **0.37** | 84.13$\pm$1.02 | 84.67$\pm$1.42 |

Table A.1: Text encoder results. We report results for T5, Flan-T5, and CLAP as text encoders. We observe similar results for T5 and Flan-T5 on all the objective metrics. Note that T5 is the text encoder used for the main <span class="smallcaps">MusicGen</span> models. CLAP encoder performs consistently worse on all the metrics but CLAP score. All comparisons are done with a 300M <span class="smallcaps">MusicGen</span> model using text conditioning only.

We examine the impact of text augmentation strategies for the proposed method. In particular, we study the use of condition merging (i.e. concatenating additional metadata to the text description), text normalization (text-norm.) and word dropout. We report objective metrics for the different augmentation strategies in Table A.2. We observe a gain in FAD and KL when leveraging the additional metadata with condition merging. However, neither text normalization or word dropout improves the results in terms of objective metrics.

|  | <span class="smallcaps">MusicCaps</span> Test Set |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-6 <span class="smallcaps">Configuration</span> | <span class="smallcaps">Fad</span>$_{vgg} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Clap</span>$_{scr}$ | <span class="smallcaps">Ovl.</span> $\uparrow$ | <span class="smallcaps">Rel.</span> $\uparrow$ |
| No augmentation | 3.68 | 1.28 | **0.31** | **83.40**$\pm$1.44 | 81.16$\pm$1.29 |
| Condition Merging (CM) | **3.28** | **1.26** | **0.31** | 82.60$\pm$1.41 | 84.45 $\pm$1.16 |
| CM + Text-norm. (TN) | 3.78 | 1.30 | 0.29 | 80.57$\pm$2.14 | 82.40$\pm$1.09 |
| CM+ Word dropout (WD) | 3.31 | 1.31 | 0.30 | 82.52$\pm$1.55 | **85.27**$\pm$0.97 |
| CM + TN + WD | 3.41 | 1.39 | 0.30 | 81.18$\pm$1.91 | 84.32 $\pm$1.59 |

Table A.2: Text augmentations strategies results. We report objective metrics using only the original text description (no augmentation) and for different text augmentation strategies: using condition merging to augment the text description with metadata, using text-normalization (text-norm.) and applying word dropout on the resulting text. We use 300M <span class="smallcaps">MusicGen</span> models trained for 500K steps. Condition merging improves the result over training only over the original text description. Other augmentations perform worst on all metrics. We use the Condition Merging with Word dropout, showing the best text relevance, in our main models.

We experiment with replacing EnCodec with Descript Audio Codec (DAC) \[47\][^11], a similar audio compression models, that uses a different training set, a similar adversarial loss enhanced with multiband discriminators, but performs quantization in a lower dimension space to improve codebook usage. DAC compresses audio at 44.1 kHz with 9 codebooks, and a framerate of 86 Hz. We trained a small (300M parameters) and a medium (1.5B parameters) <span class="smallcaps">MusicGen</span> model using both DAC and EnCodec as an audio tokenizer, on a vocal-free version of our dataset. The results provided in Table A.3 show a worse FAD and KL on our in domain test set. On MusicCaps, the FAD is improved by using DAC, although the KL is worse, as well as the subjective evaluations. The EnCodec model used in this work was specifically designed to operate at a lower frame rate (50 Hz) than DAC (86 Hz), thus reducing by 40% the inference runtime for producing the same audio. Note finally that DAC was trained on a different dataset than EnCodec, and further experiments would be required to understand exactly what influences the fitness of such compression models to be used with auto-regressive language models.

|  | In Domain Test Set | <span class="smallcaps">MusicCaps</span> Test Set |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|
| 2-6 <span class="smallcaps">Model</span> | <span class="smallcaps">Fad</span>$_{\text{vgg}} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Fad</span>$_{\text{vgg}} \downarrow$ | <span class="smallcaps">Kl</span> $\downarrow$ | <span class="smallcaps">Ovl.</span> $\uparrow$ |
| <span class="smallcaps">MusicGen</span>+ DAC small | 3.45 | 0.58 | 4.46 | 1.35 | 83.32$\pm$0.95 |
| <span class="smallcaps">MusicGen</span>+ DAC medium | 2.42 | 0.57 | **4.32** | 1.30 | 84.46$\pm$0.97 |
| <span class="smallcaps">MusicGen</span>+ EnCodec small | 0.67 | 0.54 | 5.26 | 1.27 | 84.69$\pm$0.90 |
| <span class="smallcaps">MusicGen</span>+ EnCodec medium | **0.49** | **0.52** | 5.05 | **1.23** | **86.09**$\pm$0.88 |

Table A.3: We test replacing EnCodec with DAC \[47\] using their implementation. DAC is a 44.1 kHz model with 9 codebooks and a frame rate of 86 Hz. Those models are trained on a vocal-free version of our dataset, hence the objective metrics will not match those reported in the other tables. We report objective metrics both on our in domain test set and MusicCaps \[10\], and subjective metrics only on MusicCaps.

D-Adaptation is a novel automated way of selecting the overall learning rate of the Adam optimizer, i.e. its $\alpha$ parameter, dynamically throughout the training, introduced by Defazio and Mishchenko \[25\]. We observed improved convergence for the 300M parameter model, although for larger models, e.g. 1.5B and 3.3B, we observed the automated rule led to deteriorated performance, both on the train and validation set. Further investigation is required to better understand the effect of D-Adaptation, and whether it can scale to the largest model. The convergence for both methods can be observed on the train and validation set in Figure A.4.

Figure A.4: Comparison of Adam and Adam with D-Adaptation \[25\]. While D-Adaptation provided consistent gains for the 300M parameters model, we observed worse convergence both on the train (left) and validation (right) set for the 1.5B parameters model.

[^1]: [www.shutterstock.com/music](https://www.shutterstock.com/music) and [www.pond5.com](https://www.pond5.com)

[^2]: Using riffusion-model-v1 from [github.com/riffusion/riffusion-app](https://github.com/riffusion/riffusion-app) (on May 10, 2023)

[^3]: Implementation from [github.com/archinetai/audio-diffusion-pytorch](https://github.com/archinetai/audio-diffusion-pytorch) (March 2023)

[^4]: [github.com/google-research/google-research/tree/master/frechet_audio_distance](https://github.com/google-research/google-research/tree/master/frechet_audio_distance)

[^5]: <https://github.com/LAION-AI/CLAP>

[^6]: <http://www.crowdmos.org/download/>

[^7]: <https://blog.google/technology/ai/musiclm-google-ai-test-kitchen/>

[^8]: <https://huggingface.co/t5-base>

[^9]: <https://huggingface.co/google/flan-t5-base>

[^10]: <https://huggingface.co/lukewys/laion_clap/blob/main/music_audioset_epoch_15_esc_90.14.pt>

[^11]: Using the public implementation [github.com/descriptinc/descript-audio-codec](https://github.com/descriptinc/descript-audio-codec/).
