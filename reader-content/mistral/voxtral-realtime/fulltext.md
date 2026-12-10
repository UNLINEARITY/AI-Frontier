---
id: mistral:voxtral-realtime
title: Voxtral Realtime
source_url: https://arxiv.org/abs/2602.11298
source_sha256: ae5719bbffb539113504a4fbe8a36b67c8c85f3b0a74d00ba9d0cdc0fcc9167a
ocr_sha256: aea02b736e01a3e0d776d2e6af7c70f6b1f35802c964cdff73f09331200efa17
---

# Voxtral Realtime

![](images/4653394467eb629fff73abfd4f588a570ed79daee13df5aeab02aef1365dd6c1.webp)

## Abstract

We introduce Voxtral Realtime, a natively streaming automatic speech recognition model that matches offline transcription quality at sub-second latency. Unlike approaches that adapt offline models through chunking or sliding windows, Voxtral Realtime is trained end-to-end for streaming, with explicit alignment between audio and text streams. Our architecture builds on the Delayed Streams Modeling framework, introducing a new causal audio encoder and Ada RMS-Norm for improved delay conditioning. We scale pretraining to a large-scale dataset spanning 13 languages. At a delay of 480ms, Voxtral Realtime achieves performance on par with Whisper, the most widely deployed offline transcription system. We release the model weights under the Apache 2.0 license.

Webpage: https://mistral.ai/news/voxtral-transcribe-2
Model weights: https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602

![](images/0005b0bd670be3bc14397c6ad690b97791844c9ac36f661d4ed2d31a698446da.webp)  
Figure 1: Voxtral Realtime approaches offline accuracy at sub-second latency. Macro-average word error-rate (WER) vs. delay on the FLEURS multilingual benchmark for realtime and offline models. Lower is better. At 480 ms delay, Voxtral Realtime is competitive with Scribe v2 Realtime, the leading realtime API model, as well as Whisper, the most popular open-source offline model. It surpasses both baselines at 960 ms delay, approaching the performance of Voxtral Mini Transcribe V2, a state-of-the-art offline transcription model.

## 1 Introduction

Automatic speech recognition (ASR) systems achieve strong performance in offline settings [Radford et al., 2023, Liu et al., 2025], where the entire audio input is available before transcription begins. However, many real-world applications—such as voice assistants, live captioning, and interactive speech interfaces—require transcriptions to be produced in real time while audio is streaming, under strict latency constraints. Bridging the gap between offline transcription quality and real-time streaming remains a central challenge in speech recognition [Graves, 2012, Zeghidour et al., 2025].

A common approach to streaming adapts offline models by processing audio in short chunks as it arrives [Macháček et al., 2023]. While effective at moderate latencies, this strategy has a fundamental limitation: offline models are typically trained with access to bidirectional acoustic context (and often full-sequence conditioning), whereas a streaming system must emit tokens before future audio is available. This training–inference mismatch becomes increasingly severe as latency is reduced, and often leads to degraded accuracy in low-delay regimes and out-of-distribution settings.

Native streaming architectures address this by reformulating the learning problem so that each output token is predicted using only past inputs and a bounded amount of lookahead, making latency a tunable constraint. This requires (i) an explicit alignment between input audio and output text (e.g., word-or frame-level alignments), and (ii) an architecture that processes new audio incrementally as it arrives. A common instantiation is a neural transducer (RNN-T) with a streaming encoder that limits right context through chunking, memory, and caching [Graves, 2012, Shi et al., 2020, Chen et al., 2021, Noroozi et al., 2024]. Delayed Streams Modeling (DSM) [Zeghidour et al., 2025] follows the same alignment-based principle, but replaces the transducer with a decoder-only model over aligned audio and text streams, enabling simpler designs that leverage pre-trained language decoders. DSM approaches offline accuracy at high delay settings. However, achieving offline-level performance at sub-second latency—particularly in multilingual and multi-domain settings—has remained an open challenge.

We address this challenge by introducing Voxtral Realtime, a 4B parameter natively streaming ASR model that supports 13 languages. Concretely, our contributions are:

\- A causal audio encoder trained from scratch with modern architectural choices (RMSNorm, SwiGLU, RoPE, sliding window attention).

\- An adaptive RMS-Norm (Ada RMS-Norm) mechanism in the decoder, enabling a single model to operate at any delay that is a multiple of 80 ms.

\- Pretraining at scale on a large-scale dataset spanning 13 languages, enabling robust generalization across languages and domains.

At a delay of 480 ms, Voxtral Realtime achieves performance competitive with Whisper [Radford et al., 2023] and ElevenLabs Scribe v2 Realtime [ElevenLabs Team, 2026]. At higher delay settings (e.g., 960 ms), it matches or surpasses strong offline baselines such as Voxtral Mini Transcribe V2 on several English and multilingual benchmarks [Mistral AI Team, 2026]. These results demonstrate that offline-level transcription quality can be achieved within a fully streaming framework at sub-second latency.

We release the resulting model as open weights under the Apache 2.0 license. The remainder of this report details the model architecture, training and inference methodology, and empirical evaluations that support these findings.

## 2 Modeling

Voxtral Realtime is a Transformer-based streaming ASR model that follows the stream-synchronous design of DSM. The model comprises (i) a causal audio encoder, (ii) a temporal adapter that downsamples encoder frames, and (iii) a Transformer decoder that generates text autoregressively. At each stream step, the decoder consumes a fused representation obtained by summing the current-step audio embedding with the embedding of the most recently generated text token. The overall architecture is summarized in Figure 2, with model dimensions outlined in Table 1.

![](images/59b09ed6e772fc3542f179dea2f90939a88aeca2985b4ccad586376224881dee.webp)  
Figure 2: Voxtral Realtime architecture and decoding scheme for a target delay $\tau = 80$ ms. Voxtral Realtime consists of a causal audio encoder to embed the input audio stream, an MLP adapter layer to temporally downsample the audio embeddings, and a text decoder to auto-regressively generate the output text stream. The downsampled audio embeddings from the adapter and the embeddings of previously generated tokens have the same frame-rate of 12.5Hz, with each frame representing 80ms of audio. These are summed and processed by the text decoder, which predicts one token per frame. The decoder emits a padding token [P] while waiting for sufficient acoustic evidence. Once a word is acoustically complete and the target delay $\tau$ has elapsed, a word-boundary token [W] is emitted to initiate generation, followed by the corresponding subword tokens.

Table 1: Voxtral Realtime configuration. For the decoder, we use grouped-query attention (GQA) [Ainslie et al., 2023]; the number in parentheses indicates KV heads. Sliding window sizes are in frames (encoder) and tokens (decoder).

<table><tr><td>Component</td><td>Layers</td><td>Dimension</td><td>Heads</td><td>Sliding Window</td><td>Parameters</td></tr><tr><td>Audio Encoder</td><td>32</td><td>1280</td><td>32</td><td>750</td><td>970M</td></tr><tr><td>Adapter MLP</td><td>1</td><td> $1280 \times 4 \rightarrow 3072$ </td><td>—</td><td>—</td><td>25M</td></tr><tr><td>Language Decoder</td><td>26</td><td>3072</td><td>32 (8 KV)</td><td>8192</td><td>3.4B</td></tr><tr><td>Total</td><td>—</td><td>—</td><td>—</td><td>—</td><td>4.4B</td></tr></table>

### 2.1 Audio Encoder

Audio encoders for offline ASR systems are typically trained with bidirectional attention [Baevski et al., 2020, Radford et al., 2023], since the full audio signal is available. However, in real-time settings the encoder must produce representations causally, attending only to current and past inputs.

Therefore, we define a causal audio encoder architecture and train it from scratch. The waveform is converted to a log-Mel spectrogram [Davis and Mermelstein, 1980] with 128 Mel bins and a hop length of 160 samples (10 ms at 16 kHz). Features are processed by a causal convolutional stem with 2x temporal downsampling, followed by a stack of causal self-attention layers. The encoder emits one embedding every 20 ms (50 Hz).

The convolutional stem induces a finite history dependency: the output at step t depends on the previous four input frames (two kernel-3 convolutions, including a strided downsampling layer). During streaming inference, we maintain a 4-frame history buffer to compute the current encoder state exactly.

In the Transformer backbone, we adopt RMSNorm, SwiGLU and RoPE—architectural choices that have been shown to improve training stability and downstream performance [Zhang and Sennrich, 2019, Shazeer, 2020, Su et al., 2023, Touvron et al., 2023]. The self-attention uses a sliding window of

Table 2: Whisper vs. Voxtral Realtime encoder architectures. Voxtral Realtime is a fully causal encoder that leverages modern architectural choices with a 750 frame sliding window.

<table><tr><td>Model</td><td>Attention</td><td>Norm</td><td>FFN</td><td>Pos-Enc</td><td>Window</td><td>Params (M)</td></tr><tr><td>Whisper</td><td>Bidirectional</td><td>LayerNorm</td><td>GELU</td><td>Sinusoidal</td><td>Fixed</td><td>640</td></tr><tr><td>Voxtral Realtime</td><td>Causal</td><td>RMSNorm</td><td>SwiGLU</td><td>RoPE</td><td>Sliding</td><td>970</td></tr></table>

750 frames (15 s at 50 Hz) [Child et al., 2019, Beltagy et al., 2020], bounding memory while enabling unbounded streaming. The differences in relation to the Whisper encoder are summarized in Table 2.

### 2.2 Adapter Layer

To reduce the effective sequence length processed by the language decoder, we insert a lightweight adapter layer between the audio encoder and the decoder. This adapter consists of a single MLP that temporally downsamples the encoder outputs, reducing computational cost in the language decoder while preserving relevant acoustic information.

Following Voxtral [Liu et al., 2025], we apply a downsampling factor of 4x, resulting in an effective frame rate of 12.5 Hz. Therefore, each downsampled audio embedding represents 80 ms of audio.

### 2.3 Language Decoder

The language decoder is a decoder-only Transformer that operates synchronously with the adapter stream, closely following the delayed-streams decoding scheme of DSM [Zeghidour et al., 2025]. At each adapter step (80 ms), the model performs one autoregressive decoding step. The emitted token can be either a text token or a non-emitting placeholder. The placeholder allows the model to “wait” when acoustic evidence is insufficient, deferring text emission until the target delay has elapsed. This mechanism enables the model to learn emission timing end-to-end, without external voice activity detection (VAD) or forced alignments. The construction of training targets is described in Section 3.

We condition the decoder on a target streaming delay $\tau$, which specifies a minimum offset between acoustic evidence and the earliest time at which corresponding text tokens may be produced, using an Adaptive RMSNorm (AdaRMSNorm) mechanism. $\tau$ is embedded as a sinusoidal embedding and projected using a small MLP with a GELU activation to a vector $g(\tau) \in \mathbb{R}^{d}$, where d is the model dimension. This conditioning is injected additively in the normalized space on the feed-forward branch of every Transformer block; the attention branch remains unconditioned.

Specifically, given hidden states x, a block computes:

$$
r _ {\mathrm{attn}} = \mathrm{Attn} (\mathrm{RMSNorm} (x)), \qquad h = x + r _ {\mathrm{attn}},
$$

$$
r _ {\mathrm{ffn}} = \operatorname{FFN} (\operatorname{RMSNorm} (h) \odot (1. 0 + g (\tau))), \quad y = h + r _ {\mathrm{ffn}}.
$$

To minimize the additional parameter count, we use an inner-dimension of 32 for the MLP in $g(\tau)$, which introduces 5M extra parameters for the 4.4B model. In Section 6.1, we show that this form of additive conditioning is more effective than alternative time-conditioning strategies.

The decoder uses sliding window attention with a left-context of 8192 tokens. Together with the encoder's sliding window, this supports arbitrarily long streams with bounded memory.

## 3 Training

### 3.1 Target Construction

Training a streaming ASR model requires supervision that aligns a continuous audio stream with a discrete text stream. We leverage (audio, text, word-level timestamps) tuples to build frame-synchronous target sequences for the language decoder.

In addition to the base subword vocabulary, we introduce two special symbols: a padding token [P] and a word-boundary token [W]. Training targets are constructed such that the decoder emits exactly one token per downsampled audio frame (80 ms). For frames in which no text emission is warranted—either because no word is currently underway or because the current word is acoustically incomplete—the target token is [P]. Once a word has been fully observed and the specified target delay has elapsed, a [W] token is emitted to mark the onset of text generation, followed by the subword tokens corresponding to the word itself.

When consecutive words share the same emission frame, no additional [W] token is inserted; the subword tokens of the next word follow directly. We demonstrate in Section 6.2 that this grouping is crucial for retaining the text-modeling capabilities of the language decoder.

This target construction induces an implicit alignment between the audio and text streams. The emission frame of the $[W]$ token defines a grouping point that associates a segment of the audio stream with the subsequent text tokens. The model learns this alignment end-to-end from data, without relying on forced alignments or explicit decoding policies. At inference time, the same learned mechanism governs whether the decoder emits a non-emitting token or initiates text generation at each audio frame.

### 3.2 Delay Sampling

During training, the target delay $\tau$ is sampled uniformly from 80 ms to 2400 ms in 80 ms increments (i.e., 1 to 30 adapter frames). This exposes the model to a range of latency-accuracy tradeoffs, enabling a single model to operate at any delay within this range at inference time via the Ada RMS-Norm conditioning mechanism (Section 2.3).

### 3.3 Optimization

We initialize the encoder and adapter randomly and the decoder from Ministral 3B [Liu et al., 2026]. Training proceeds in two phases:

1. Encoder warm-up (5% of training): The decoder is frozen and only the encoder and adapter are trained. This prevents the randomly initialized encoder from destabilizing the pretrained decoder representations before it has learned to produce useful audio embeddings.

2. End-to-end (95% of training): The full model is trained jointly.

We use the AdamW optimizer [Loshchilov and Hutter, 2019] with a batch size of 370 hours. For the encoder warm-up, we use a learning rate of $4 \times 10^{-4}$, and for the end-to-end phase $6 \times 10^{-5}$.

We observed that logit magnitudes in the language decoder grew unboundedly over training. Since we tie the language modeling head and text embedding matrices, this caused text embedding norms to grow proportionally, while audio embedding norms steadily diminished. The resulting imbalance caused the model to increasingly rely on the text stream and ignore audio. We address this by applying a z-loss penalty on the logit norm [de Brébisson and Vincent, 2016, Chowdhery et al., 2022], which encourages the softmax normalizer to remain close to zero. This allows the audio and text embedding norms to converge to stable values.

## 4 Inference and Serving in vLLM

While low theoretical transcription delay is critical, practical deployments must maintain low latency under realistic conditions (e.g., batching, concurrency, and network overhead). In collaboration with the library authors and community contributors, we contribute realtime serving to the vLLM framework [Kwon et al., 2023] by combining (i) a paged-attention backend for temporally heterogeneous encoder/decoder KV caches, (ii) resumable streaming sessions that preserve KV state across incremental updates, and (iii) a WebSocket-based realtime endpoint for incremental audio ingestion and token output streaming. Together, these features enable serving Voxtral Realtime with low operational complexity while achieving high throughput.

### 4.1 Paged Attention with Temporally Heterogeneous KV Caches

Voxtral Realtime requires maintaining two KV caches during inference—one for the audio encoder and one for the language decoder—each with a different frame rate. Specifically, the encoder operates at 50 Hz and the language decoder at 12.5 Hz, the difference due to p = 4 temporal pooling applied by the adapter. Thus, one decoder step corresponds to four new encoder KV positions. Standard paged-attention implementations assume a single, uniform KV-position increment per step, which leads to inconsistent block indexing unless the metadata is adapted.

To support this efficiently, we implement a custom attention-metadata backend that stretches the encoder-side KV-cache block size by the pooling factor $p = 4$ and applies the same scaling to the associated indexing metadata (sequence lengths and query offsets), while expanding the slot mapping so that each original slot ID maps to a contiguous range of p slots. This keeps vLLM's paged-attention indexing consistent across the encoder and decoder and allows both KV caches to share a unified paged-attention allocation, preserving the performance benefits of vLLM's optimized KV paging.

### 4.2 Asynchronous Streaming Input with Resumable Requests

Most serving frameworks assume the full input is available before decoding begins, which prevents true realtime operation when input arrives continuously. In vLLM, incremental generation is enabled via resumable requests: a streaming session persists an anchor request whose KV blocks are reused across incremental updates, so newly arrived input can be appended while reusing previously computed KV states. In our deployment, we pipeline I/O and compute: while the server buffers the next 80 ms audio increment, it concurrently performs a one-token decoding step, so the next update can be appended and processed immediately when the chunk arrives.

To stream output tokens while audio continues to arrive, vLLM pairs its existing async output generator with a new async input generator, enabling full-duplex streaming (ingest and emit concurrently) rather than a turn-based “send-then-decode” loop. A schematic is provided in Appendix A.2.

### 4.3 WebSocket-Based Realtime API

To make streaming sessions accessible in production, we contribute a realtime WebSocket API to vLLM. The API provides a bidirectional endpoint for incremental audio ingestion and output token streaming. Clients append audio chunks to an input buffer and periodically commit increments; the server converts these events into resumable session updates for the vLLM engine and streams back token deltas over the same persistent connection with low per-message overhead.

## 5 Results

We evaluate Voxtral Realtime across English and multilingual benchmarks, comparing against offline systems, realtime APIs, and open-source streaming models. Figure 1 illustrates the latency–accuracy trade-off of Voxtral Realtime on the FLEURS multilingual benchmark over 13 languages. Full results for each language are presented in Table 7.

At a delay of 480 ms, Voxtral Realtime approaches the accuracy of Scribe v2 Realtime, the industry-leading realtime API model, as well as Whisper [Radford et al., 2023], the most widely adopted offline ASR system. Increasing the delay to 960 ms further closes the gap, with Voxtral Realtime surpassing past both Scribe v2 Realtime and Whisper. At a higher delay of 2400 ms, the model continues to improve, achieving accuracy within 1% of Voxtral Mini Transcribe V2, a state-of-the-art offline transcription model.

Table 3 reports macro-average WER across four benchmark categories: English short-form, English long-form, FLEURS, and Mozilla Common Voice (MCV). English results are macro-averaged across tasks, while FLEURS and MCV results are averaged across languages. Full results for each task are presented in Appendix A.1.

Across all benchmark categories, Voxtral Realtime substantially outperforms existing open-source streaming baselines at comparable latencies. Prior natively streaming approaches such as DSM achieve competitive accuracy only at substantially higher delays, while Nemotron Streaming [Noroozi et al., 2024] exhibits a more limited latency–accuracy trade-off and reduced robustness, particularly in long-form settings. In contrast, Voxtral Realtime consistently improves as latency increases and maintains strong performance across distributions. Notably, Voxtral Realtime supports 13 languages, while other recent open-source models such as DSM support only English and French.

Table 3: Macro-average WER (%) across benchmark categories.. English Short and Long results are averaged across tasks; MCV and FLEURS results are averaged across languages. The definition of "target delay" differs across Realtime APIs and is a function of the audio input. Hence, we omit the delay for the APIs. Bold indicates the best realtime result. — indicates that the multilingual task is unsupported for a mono or bilingual model.

<table><tr><td rowspan="2">Model</td><td rowspan="2">Delay (ms)</td><td colspan="4">WER (%)</td></tr><tr><td>En-Short</td><td>En-Long</td><td>FLEURS</td><td>MCV</td></tr><tr><td colspan="6">Offline</td></tr><tr><td>Whisper</td><td>—</td><td>8.39</td><td>7.97</td><td>8.23</td><td>14.25</td></tr><tr><td>Voxtral Mini Transcribe V2</td><td>—</td><td>7.27</td><td>7.11</td><td>5.90</td><td>8.07</td></tr><tr><td colspan="6">Realtime API</td></tr><tr><td>GPT-4o mini Transcribe</td><td>—</td><td>7.93</td><td>7.97</td><td>7.95</td><td>12.85</td></tr><tr><td>Scribe v2 Realtime</td><td>—</td><td>7.33</td><td>7.43</td><td>8.34</td><td>20.85</td></tr><tr><td colspan="6">Realtime Open-Source</td></tr><tr><td>DSM 1B En-Fr</td><td>500</td><td>12.26</td><td>13.83</td><td>—</td><td>—</td></tr><tr><td>DSM 2.6B En</td><td>2500</td><td>8.11</td><td>7.72</td><td>—</td><td>—</td></tr><tr><td>Nemotron Streaming</td><td>560</td><td>9.59</td><td>14.29</td><td>—</td><td>—</td></tr><tr><td></td><td>1120</td><td>9.41</td><td>13.02</td><td>—</td><td>—</td></tr><tr><td>Voxtral Realtime</td><td>240</td><td>9.95</td><td>9.29</td><td>10.80</td><td>19.22</td></tr><tr><td></td><td>480</td><td>8.47</td><td>7.73</td><td>8.72</td><td>15.24</td></tr><tr><td></td><td>960</td><td>7.94</td><td>7.13</td><td>7.70</td><td>11.99</td></tr><tr><td></td><td>2400</td><td>7.72</td><td>6.93</td><td>6.73</td><td>10.47</td></tr></table>

Taken together, these results demonstrate that Voxtral Realtime achieves offline-level transcription quality at sub-second latency with a natively streaming architecture.

## 6 Analysis

In this Section, we ablate three design choices: the delay-conditioning mechanism, the target construction scheme, and the degree of left-padding.

### 6.1 Ada RMS-Norm

There are multiple strategies available to incorporate delay conditioning into the model. DSM sums a sinusoidal delay embedding with the combined audio-text embedding. Alternatively, special tokens can be injected in the text stream to indicate the target delay, though this requires repeating the token at sliding-window boundaries. A third approach using Ada RMS-Norm injects the delay into the decoder's residual stream (Section 2.3).

Figure 3 plots WER results for three languages in the FLEURS dataset for the three conditioning methods outlined above. Summing and special tokens perform comparably, whereas Ada RMS-Norm leads to faster convergence and lower overall WER.

### 6.2 Word Grouping

In Section 3.1, we describe the construction of the target tokens during training. Figure 4 compares two target schemes: inserting a word-boundary token [W] between consecutive words in the same emission frame, or grouping them without a boundary. Grouping results in much faster convergence and lower overall WERs. It preserves the subword sequences seen during language model pretraining, allowing the decoder to retain its learned text distributions.

![](images/50b419a998b4977ff4f383ec81ead4ab167d8614b87daf8acfd91fdb1a9d4a9d.webp)  
(a) English

![](images/21f6a5bbdeb711248bf59482ee825a2dd15fe3eafe500525b739824fac1d4fdb.webp)  
(b) French

![](images/90f60f85acec192f44c96f241ad52559d221e851a482a1c22c3a92ac199bd2f3.webp)  
(c) German

Figure 3: Ablation of delay-conditioning mechanisms. Word error-rate on three languages from the FLEURS dataset as a function of training progress. Ada RMS-Norm consistently improves convergence speed and final accuracy compared to alternative conditioning strategies.  
![](images/0f8d972bac2c4406d3b180977d92643f9d7be5985caa947256e152b77adbc6cd.webp)  
(a) English

![](images/c6ca7ee3898f2cbc76befbb7ec6848b1ab45a1b70bfd63ef1ab97a036e771859.webp)  
(b) French

![](images/d03fc448865a1bd2f575e913b966a8d24699f6e67a4ea89c4193fde3ddc3489e.webp)  
(c) German  
Figure 4: Ablation of target construction schemes. Word error-rate on three languages from the FLEURS dataset as a function of training progress. Inserting a single word-boundary token [W] per-group better preserves the capabilities of the pre-trained language decoder than inserting a [W] per-word.

### 6.3 Left-Padding

During inference, we explored inserting additional left-padding before the first audio frame. This does not affect streaming delay, as it only increases the size of the prefill step. We pad the audio stream with zeros (equivalent to silence) and the text stream with the corresponding number of $[P]$ tokens.

Table 4 shows the WER results across the four benchmark categories as the amount of padding is increased. Increasing the left-padding from 0 to 16 frames improves results across task categories. Further increasing to 32 frames yields additional gains all bar MCV. We hypothesize that left-padding introduces initial tokens that serve a similar role to attention sinks [Xiao et al., 2024], but leave investigating this to future works.

## 7 Conclusion

We introduced Voxtral Realtime, a natively streaming speech transcription model that incorporates a causal encoder, Ada RMS-Norm conditioning, and a training pattern that leverage the pre-trained capabilities of the language decoder.

By achieving near-offline performance at sub-second latency, Voxtral Realtime enables practical real-time applications such as live transcription, voice assistants, and interactive speech interfaces without sacrificing accuracy or language coverage. We release Voxtral Realtime as open weights under the Apache 2.0 license to support further research and deployment of high-quality streaming ASR systems.

## Core contributors

Alexander H. Liu, Andy Ehrenberg, Andy Lo, Chen-Yo Sun, Guillaume Lample, Jean-Malo Delignon, Khyathi Raghavi Chandu, Patrick von Platen, Pavankumar Reddy Muddireddy, Rohin Arora, Sanchit Gandhi, Sandeep Subramanian, Soham Ghosh, Srijan Mishra.

Table 4: Effect of left-padding on transcription accuracy. Macro-average WER (%) across benchmark categories for different degrees of left-padding.

<table><tr><td>Padding Frames</td><td>En-Short</td><td>En-Long</td><td>FLEURS</td><td>MCV</td></tr><tr><td>0</td><td>9.10</td><td>10.98</td><td>9.06</td><td>16.03</td></tr><tr><td>16</td><td>8.53</td><td>7.93</td><td>8.87</td><td>15.12</td></tr><tr><td>32</td><td>8.47</td><td>7.73</td><td>8.72</td><td>15.24</td></tr></table>

## Contributors

Abhinav Rastogi, Adrien Sadé, Alan Jeffares, Albert Jiang, Alexandre Cahill, Alexandre Gavaudan, Alexandre Sablayrolles, Amélie Héliou, Amos You, Andrew Bai, Angele Lenglemetz, Anmol Agarwal, Anton Eliseev, Antonia Calvi, Arjun Majumdar, Avi Sooriyarachchi, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Benjamin Tibi, Charlotte Cronjäger, Clémence Lanfranchi, Connor Chen, Corentin Barreau, Corentin Sautier, Cyprien Courtot, Darius Dabert, Diego de las Casas, Elizaveta Demyanenko, Elliot Chane-Sane, Enguerrand Paquin, Etienne Goffinet, Fabien Niel, Faruk Ahmed, Federico Baldassarre, Gabrielle Berrada, Gaëtan Ecrepont, Gauthier Guinet, Genevieve Hayes, Georgii Novikov, Giada Pistilli, Guillaume Kunsch, Guillaume Martin, Guillaume Raille, Gunjan Dhanuka, Gunshi Gupta, Han Zhou, Harshil Shah, Hope McGovern, Hugo Thimonier, Indraneel Mukherjee, Irene Zhang, Jaeyoung Kim, Jan Ludziejewski, Jason Rute, Joachim Studnia, John Harvill, Jonas Amar, Joséphine Delas, Josselin Somerville Roberts, Julien Tauran, Karmesh Yadav, Kartik Khandelwal, Kilian Tep, Kush Jain, Laurence Aitchison, Laurent Fainsin, Léonard Blier, Lingxiao Zhao, Louis Martin, Lucile Saulnier, Luyu Gao, Maarten Buyl, Manan Sharma, Margaret Jennings, Marie Pellat, Mark Prins, Martin Alexandre, Mathieu Poirée, Mathilde Guillaumin, Matthieu Dinot, Matthieu Futeral, Maxime Darrin, Maximilian Augustin, Mert Unsal, Mia Chiquier, Minh-Quang Pham, Nathan Grinsztajn, Neha Gupta, Olivier Bousquet, Olivier Duchenne, Patricia Wang, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Philippe Pinel, Philomène Chagniot, Pierre Stock, Piotr Miłoś, Prateek Gupta, Pravesh Agrawal, Quentin Torroba, Ram Ramrakhya, Rishi Shah, Romain Sauvestre, Roman Soletskyi, Rosalie Millner, Rupert Menneer, Sagar Vaze, Samuel Barry, Samuel Humeau, Sean Cha, Shashwat Verma, Siddhant Waghjale, Siddharth Gandhi, Simon Lepage, Sumukh Aithal, Szymon Antoniak, Teven Le Scao, Théo Cachet, Theo Simon Sorg, Thibaut Lavril, Thomas Chabal, Thomas Foubert, Thomas Robert, Thomas Wang, Tim Lawson, Tom Bewley, Tom Edwards, Tyler Wang, Umar Jamil, Umberto Tomasini, Valeriia Nemychnikova, Van Phung, Vedant Nanda, Victor Jouault, Vincent Maladière, Virgile Richard, Vladislav Bataev, Wassim Bouaziz, Wen-Ding Li, William Havard, William Marshall, Xinghui Li, Xingran Guo, Xinyu Yang, Yannic Neuhaus, Yassine El Ouahidi, Yassir Bendou, Yihan Wang, Yimu Pan, Zaccharie Ramzi, Zhenlin Xu.

### 7.1 Acknowledgements

We would like to thank Joshua Deng, Yu Luo from Meta AI, and Nick Hill, Nicolò Lucchesi, Chen Zhang, Cyrus Leung, and Roger Wang from the vLLM team for their support and contributions in integrating Voxtral Realtime to the vLLM framework.

We are grateful to Salvatore Sanfilippo, Awni Hannun, Prince Canuma, TrevorS, Eustache Le Bihan and the open-source community for their contributions of Voxtral Realtime to additional frameworks.

## References

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sanghai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints, 2023. URL https://arxiv.org/abs/2305.13245.

Alexei Baevski, Henry Zhou, Abdelrahman Mohamed, and Michael Auli. wav2vec 2.0: A Framework for Self-Supervised Learning of Speech Representations, 2020. URL https://arxiv.org/abs/2006.11477.

Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: The Long-Document Transformer, 2020. URL https://arxiv.org/abs/2004.05150.

Guoguo Chen, Shuzhou Chai, Guanbo Wang, Jiayu Du, Wei-Qiang Zhang, Chao Weng, Dan Su, Daniel Povey, Jan Trmal, Junbo Zhang, Mingjie Jin, Sanjeev Khudanpur, Shinji Watanabe, Shuai-jiang Zhao, Wei Zou, Xiangang Li, Xuchen Yao, Yongqing Wang, Yujun Wang, Zhao You, and Zhiyong Yan. GigaSpeech: An Evolving, Multi-domain ASR Corpus with 10,000 Hours of Transcribed Audio. arXiv e-prints, art. arXiv:2106.06909, June 2021.

Xie Chen, Yu Wu, Zhenghao Wang, Shujie Liu, and Jinyu Li. Developing real-time streaming transformer transducer for speech recognition on large-scale dataset. In ICASSP 2021-2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 5904–5908. IEEE, 2021.

Rewon Child, Scott Gray, Alec Radford, and Ilya Sutskever. Generating Long Sequences with Sparse Transformers, 2019. URL https://arxiv.org/abs/1904.10509.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Ben Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garcia, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark Diaz, Orhan Firat, Michele Catasta, Jason Wei, Kathy Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. PaLM: Scaling Language Modeling with Pathways, 2022. URL https://arxiv.org/abs/2204.02311.

Steven B Davis and Paul Mermelstein. Comparison of Parametric Representations for Monosyllabic Word Recognition in Continuously Spoken Sentences. IEEE Transactions on Acoustics, Speech, and Signal Processing, 28(4):357–366, 1980.

Alexandre de Brébisson and Pascal Vincent. The Z-loss: a shift and scale invariant classification loss belonging to the Spherical Family, 2016. URL https://arxiv.org/abs/1604.08859.

Miguel Del Rio, Natalie Delworth, Ryan Westerman, Michelle Huang, Nishchal Bhandari, Joseph Palakapilly, Quinten McNamara, Joshua Dong, Piotr Želasko, and Miguel Jetté. Earnings-21: A Practical Benchmark for ASR in the Wild. In Proc. Interspeech 2021, pages 3465–3469, 2021. doi: 10.21437/Interspeech.2021-1915.

Miguel Del Rio, Peter Ha, Quinten McNamara, Corey Miller, and Shipra Chandra. Earnings-22: A Practical Benchmark for Accents in the Wild. arXiv e-prints, art. arXiv:2203.15591, March 2022.

ElevenLabs Team. Introducing Scribe v2, January 2026. URL https://elevenlabs.io/blog/introducing-scribe-v2. Accessed: 2026-02-06.

J.J. Godfrey, E.C. Holliman, and J. McDaniel. SWITCHBOARD: telephone speech corpus for research and development. In [Proceedings] ICASSP-92: 1992 IEEE International Conference on Acoustics, Speech, and Signal Processing, volume 1, pages 517–520 vol.1, 1992. doi: 10.1109/ICASSP.1992.225858.

Alex Graves. Sequence Transduction with Recurrent Neural Networks, 2012. URL https://arxiv.org/abs/1211.3711.

François Hernandez, Vincent Nguyen, Sahar Ghannay, Natalia Tomashenko, and Yannick Estève. TED-LIUM 3: Twice as Much Data and Corpus Repartition for Experiments on Speaker Adaptation, page 198–208. Springer International Publishing, 2018. ISBN 9783319995793. doi: 10.1007/978-3-319-99579-3_21. URL http://dx.doi.org/10.1007/978-3-319-99579-3_21.

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient Memory Management for Large Language Model Serving with PagedAttention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023.

Alexander H. Liu, Andy Ehrenberg, Andy Lo, Clément Denoix, Corentin Barreau, Guillaume Lample, Jean-Malo Delignon, Khyathi Raghavi Chandu, Patrick von Platen, Pavankumar Reddy Muddireddy, Sanchit Gandhi, Soham Ghosh, Srijan Mishra, Thomas Foubert, Abhinav Rastogi, Adam Yang, Albert Q. Jiang, Alexandre Sablayrolles, Amélie Héliou, Amélie Martin, Anmol Agarwal, Antoine Roux, Arthur Darcet, Arthur Mensch, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Darius Dabert, Devendra Singh Chaplot, Devon Mizelle, Diego de las Casas, Elliot Chane-Sane, Emilien Fugier, Emma Bou Hanna, Gabrielle Berrada, Gauthier Delerce, Gauthier Guinet, Georgii Novikov, Guillaume Martin, Himanshu Jaju, Jan Ludziejewski, Jason Rute, Jean-Hadrien Chabran, Jessica Chudnovsky, Joachim Studnia, Joep Barmentlo, Jonas Amar, Josselin Somerville Roberts, Julien Denize, Karan Saxena, Karmesh Yadav, Kartik Khandelwal, Kush Jain, Lélio Renard Lavaud, Léonard Blier, Lingxiao Zhao, Louis Martin, Lucile Saulnier, Luyu Gao, Marie Pellat, Mathilde Guillaumin, Mathis Felardos, Matthieu Dinot, Maxime Darrin, Maximilian Augustin, Mickaël Seznec, Neha Gupta, Nikhil Raghuraman, Olivier Duchenne, Patricia Wang, Patryk Saffer, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Philomène Chagniot, Pierre Stock, Pravesh Agrawal, Rémi Delacourt, Romain Sauvestre, Roman Soletskyi, Sagar Vaze, Sandeep Subramanian, Saurabh Garg, Shashwat Dalal, Siddharth Gandhi, Sumukh Aithal, Szymon Antoniak, Teven Le Scao, Thibault Schueller, Thibaut Lavril, Thomas Robert, Thomas Wang, Timothée Lacroix, Tom Bewley, Valeriia Nemychnikova, Victor Paltz, Virgile Richard, Wen-Ding Li, William Marshall, Xuanyu Zhang, Yihan Wan, and Yunhao Tang. Voxtral, 2025. URL https://arxiv.org/abs/2507.13264.

Alexander H. Liu, Kartik Khandelwal, Sandeep Subramanian, Victor Jouault, Abhinav Rastogi, Adrien Sadé, Alan Jeffares, Albert Jiang, Alexandre Cahill, Alexandre Gavaudan, Alexandre Sablayrolles, Amélie Héliou, Amos You, Andy Ehrenberg, Andy Lo, Anton Eliseev, Antonia Calvi, Avinash Sooriyarachchi, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Clémence Lanfranchi, Corentin Barreau, Cyprien Courtot, Daniele Grattarola, Darius Dabert, Diego de las Casas, Elliot Chane-Sane, Faruk Ahmed, Gabrielle Berrada, Gaëtan Ecrepont, Gauthier Guinet, Georgii Novikov, Guillaume Kunsch, Guillaume Lample, Guillaume Martin, Gunshi Gupta, Jan Ludziejewski, Jason Rute, Joachim Studnia, Jonas Amar, Joséphine Delas, Josselin Somerville Roberts, Karmesh Yadav, Khyathi Chandu, Kush Jain, Laurence Aitchison, Laurent Fainsin, Léonard Blier, Lingxiao Zhao, Louis Martin, Lucile Saulnier, Luyu Gao, Maarten Buyl, Margaret Jennings, Marie Pellat, Mark Prins, Mathieu Poirée, Mathilde Guillaumin, Matthieu Dinot, Matthieu Futeral, Maxime Darrin, Maximilian Augustin, Mia Chiquier, Michel Schimpf, Nathan Grinsztajn, Neha Gupta, Nikhil Raghuraman, Olivier Bousquet, Olivier Duchenne, Patricia Wang, Patrick von Platen, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Pavankumar Reddy Muddireddy, Philomène Chagniot, Pierre Stock, Pravesh Agrawal, Quentin Torroba, Romain Sauvestre, Roman Soletskyi, Rupert Menneer, Sagar Vaze, Samuel Barry, Sanchit Gandhi, Siddhant Waghjale, Siddharth Gandhi, Soham Ghosh, Srijan Mishra, Sumukh Aithal, Szymon Antoniak, Teven Le Scao, Théo Cachet, Theo Simon Sorg, Thibaut Lavril, Thiziri Nait Saada, Thomas Chabal, Thomas Foubert, Thomas Robert, Thomas Wang, Tim Lawson, Tom Bewley, Tom Bewley, Tom Edwards, Umar Jamil, Umberto Tomasini, Valeriia Nemychnikova, Van Phung, Vincent Maladière, Virgile Richard, Wassim Bouaziz, Wen-Ding Li, William Marshall, Xinghui Li, Xinyu Yang, Yassine El Ouahidi, Yihan Wang, Yunhao Tang, and Zaccharie Ramzi. Ministral 3, 2026. URL https://arxiv.org/abs/2601.08584.

Ilya Loshchilov and Frank Hutter. Decoupled Weight Decay Regularization, 2019. URL https://arxiv.org/abs/1711.05101.

Dominik Macháček, Raj Dabre, and Ondřej Bojar. Turning Whisper into Real-Time Transcription System. In Sriparna Saha and Herry Sujaini, editors, Proceedings of the 13th International Joint Conference on Natural Language Processing and the 3rd Conference of the Asia-Pacific Chapter of the Association for Computational Linguistics: System Demonstrations, pages 17–24, Bali, Indonesia, November 2023. Association for Computational Linguistics. URL https://aclanthology.org/2023.ijcnlp-demo.3.

Mistral AI Team. Voxtral Transcribe 2, February 2026. URL https://mistral.ai/news/voxtral-transcribe-2. Accessed: 2026-02-06.

Vahid Noroozi, Somshubra Majumdar, Ankur Kumar, Jagadeesh Balam, and Boris Ginsburg. Stateful Conformer with Cache-based Inference for Streaming Automatic Speech Recognition, 2024. URL https://arxiv.org/abs/2312.17279.

Patrick K. O'Neill, Vitaly Lavrukhin, Somshubra Majumdar, Vahid Noroozi, Yuekai Zhang, Oleksii Kuchaiev, Jagadeesh Balam, Yuliya Dovzhenko, Keenan Freyberg, Michael D. Shulman, Boris Ginsburg, Shinji Watanabe, and Georg Kucsko. SPGISpeech: 5,000 Hours of Transcribed Financial Audio for Fully Formatted End-to-End Speech Recognition. In Proc. Interspeech 2021, pages 1434–1438, 2021. doi: 10.21437/Interspeech.2021-1860.

Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. Librispeech: An ASR corpus based on public domain audio books. In 2015 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 5206–5210, 2015. doi: 10.1109/ICASSP.2015.7178964.

Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust Speech Recognition via Large-Scale Weak Supervision. In International Conference on Machine Learning, pages 28492–28518. PMLR, 2023.

Noam Shazeer. GLU Variants Improve Transformer, 2020. URL https://arxiv.org/abs/2002.05202.

Yangyang Shi, Yongqiang Wang, Chunyang Wu, Ching feng Yeh, Julian Chan, Frank Zhang, Duc Le, and Michael L. Seltzer. Emformer: Efficient Memory Transformer Based Acoustic Model for Low Latency Streaming Speech Recognition. ICASSP 2021 - 2021 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 6783–6787, 2020. URL https://api.semanticscholar.org/CorpusID:224818050.

Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. RoFormer: Enhanced Transformer with Rotary Position Embedding, 2023. URL https://arxiv.org/abs/2104.09864.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. LLaMA: Open and Efficient Foundation Language Models, 2023. URL https://arxiv.org/abs/2302.13971.

Emmanuel Vincent, Shinji Watanabe, Aditya Arie Nugraha, Jon Barker, and Ricard Marxer. An Analysis of Environment, Microphone and Data Simulation Mismatches in Robust Speech Recognition. Comput. Speech Lang., 46(C):535–557, nov 2017. ISSN 0885-2308. doi:10.1016/j.csl.2016.11.005. URL https://doi.org/10.1016/j.csl.2016.11.005.

Changhan Wang, Morgane Riviere, Ann Lee, Anne Wu, Chaitanya Talnikar, Daniel Haziza, Mary Williamson, Juan Pino, and Emmanuel Dupoux. VoxPopuli: A Large-Scale Multilingual Speech Corpus for Representation Learning, Semi-Supervised Learning and Interpretation. In Proceedings of the 59th Annual Meeting of the Association for Computational Linguistics and the 11th International Joint Conference on Natural Language Processing (Volume 1: Long Papers), pages 993–1003, Online, August 2021. Association for Computational Linguistics. doi:10.18653/v1/2021.acl-long.80. URL https://aclanthology.org/2021.acl-long.80.

Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. Efficient Streaming Language Models with Attention Sinks, 2024. URL https://arxiv.org/abs/2309.17453.

Neil Zeghidour, Eugene Kharitonov, Manu Orsini, Václav Volhejn, Gabriel de Marmiesse, Edouard Grave, Patrick Pérez, Laurent Mazaré, and Alexandre Défossez. Streaming Sequence-to-Sequence Learning with Delayed Streams Modeling, 2025. URL https://arxiv.org/abs/2509.08753.

Biao Zhang and Rico Sennrich. Root Mean Square Layer Normalization. In H. Wallach, H. Larochelle, A. Beygelzimer, F. d'Alché-Buc, E. Fox, and R. Garnett, editors, Advances in Neural Information Processing Systems, volume 32. Curran Associates, Inc., 2019. URL https://proceedings.neurips.cc/paper_files/paper/2019/file/1e8a19426224ca89e83cef47f1e7f53b-Paper.pdf.

## A Appendix

### A.1 Speech Recognition Results

Table 5 shows a task-breakdown of short-form English speech recognition results for LibriSpeech Test Clean [Panayotov et al., 2015], LibriSpeech Test Other, GigaSpeech [Chen et al., 2021], VoxPopuli [Wang et al., 2021], SwitchBoard [Godfrey et al., 1992], CallHome, CHiME-4 [Vincent et al., 2017], SPGISpeech [O'Neill et al., 2021], TED-LIUM [Hernandez et al., 2018] and Earnings-22 [Del Rio et al., 2022].

Table 5: English Short-Form WER (%) results. We report scores for LibriSpeech Test Clean (LS-C), LibriSpeech Test Other (LS-O), GigaSpeech (GS), VoxPopuli (VP), SwitchBoard (SB), CallHome (CH), CHiME-4 (C-4), SPGISPeech (SPGI), TED-LIUM (TED) and Earnings-22 (E22).

<table><tr><td>Model</td><td>Delay (ms)</td><td>LS-C</td><td>LS-O</td><td>GS</td><td>VP</td><td>SB</td><td>CH</td><td>C-4</td><td>SPGI</td><td>TED</td><td>E22</td><td>AVG</td></tr><tr><td colspan="13">Offline</td></tr><tr><td>Whisper</td><td>—</td><td>1.84</td><td>3.66</td><td>11.60</td><td>9.58</td><td>13.14</td><td>14.58</td><td>10.88</td><td>3.15</td><td>3.83</td><td>11.63</td><td>8.39</td></tr><tr><td>Voxtral Mini Transcribe V2</td><td>—</td><td>1.60</td><td>3.24</td><td>10.39</td><td>6.81</td><td>11.54</td><td>12.74</td><td>10.42</td><td>1.74</td><td>3.50</td><td>10.67</td><td>7.27</td></tr><tr><td colspan="13">Realtime API</td></tr><tr><td>GPT-4o mini Transcribe</td><td>—</td><td>1.94</td><td>4.48</td><td>10.67</td><td>6.79</td><td>11.15</td><td>15.54</td><td>11.08</td><td>2.87</td><td>4.07</td><td>10.69</td><td>7.93</td></tr><tr><td>Scribe v2 Realtime</td><td>—</td><td>1.75</td><td>4.01</td><td>10.29</td><td>6.01</td><td>11.54</td><td>11.87</td><td>11.59</td><td>2.04</td><td>2.63</td><td>11.52</td><td>7.33</td></tr><tr><td colspan="13">Realtime Open-Source</td></tr><tr><td>DSM 1B En-Fr</td><td>500</td><td>3.64</td><td>11.44</td><td>12.09</td><td>11.51</td><td>12.46</td><td>16.62</td><td>28.84</td><td>4.63</td><td>4.58</td><td>16.76</td><td>12.26</td></tr><tr><td>DSM 2.6B En</td><td>2500</td><td>1.71</td><td>4.46</td><td>10.39</td><td>6.51</td><td>12.53</td><td>12.02</td><td>16.75</td><td>1.95</td><td>3.08</td><td>11.72</td><td>8.11</td></tr><tr><td rowspan="2">Nemotron Streaming</td><td>560</td><td>2.42</td><td>5.12</td><td>11.87</td><td>7.09</td><td>13.82</td><td>17.30</td><td>18.64</td><td>2.64</td><td>4.50</td><td>12.48</td><td>9.59</td></tr><tr><td>1120</td><td>2.38</td><td>4.94</td><td>11.84</td><td>7.02</td><td>13.35</td><td>17.74</td><td>17.37</td><td>2.62</td><td>4.50</td><td>12.33</td><td>9.41</td></tr><tr><td rowspan="4">Voxtral Realtime</td><td>240</td><td>2.49</td><td>7.15</td><td>12.10</td><td>10.52</td><td>13.26</td><td>14.66</td><td>18.07</td><td>3.31</td><td>4.53</td><td>13.39</td><td>9.95</td></tr><tr><td>480</td><td>2.08</td><td>5.54</td><td>11.05</td><td>7.87</td><td>11.90</td><td>13.59</td><td>15.00</td><td>1.96</td><td>3.96</td><td>11.71</td><td>8.47</td></tr><tr><td>960</td><td>1.96</td><td>4.59</td><td>10.51</td><td>7.23</td><td>11.44</td><td>13.34</td><td>13.17</td><td>2.36</td><td>3.55</td><td>11.24</td><td>7.94</td></tr><tr><td>2400</td><td>1.82</td><td>4.03</td><td>10.60</td><td>7.06</td><td>11.55</td><td>13.44</td><td>12.18</td><td>2.11</td><td>3.57</td><td>10.80</td><td>7.72</td></tr></table>

For English long-form, we report Meanwhile [Radford et al., 2023] and the long-form version of TED-LIUM. We also take the one-hour long earnings calls from Earnings-21 [Del Rio et al., 2021] and Earnings-22 [Del Rio et al., 2022], and segment them into shorter, 10 minute variants.

Tables 7 and 8 show the per-language breakdown of error-rate scores for the FLEURS and Mozilla Common Voice benchmarks respectively.

Table 6: English Long-Form WER (%) results. We report scores for Meanwhile (MW), Earnings-21 (E21), Earnings-22 (E22), and TED-LIUM (TED).

<table><tr><td>Model</td><td>Delay (ms)</td><td>MW</td><td>E21</td><td>E22</td><td>TED</td><td>AVG</td></tr><tr><td colspan="7">Offline</td></tr><tr><td>Whisper</td><td>—</td><td>5.80</td><td>9.88</td><td>13.07</td><td>3.11</td><td>7.97</td></tr><tr><td>Voxtral Mini Transcribe V2</td><td>—</td><td>4.08</td><td>9.81</td><td>11.69</td><td>2.86</td><td>7.11</td></tr><tr><td colspan="7">Realtime API</td></tr><tr><td>GPT-4o mini Transcribe</td><td>—</td><td>5.21</td><td>9.92</td><td>12.58</td><td>4.17</td><td>7.97</td></tr><tr><td>Scribe v2 Realtime</td><td>—</td><td>3.62</td><td>10.72</td><td>13.22</td><td>2.18</td><td>7.43</td></tr><tr><td colspan="7">Realtime Open-Source</td></tr><tr><td>DSM 1B En-Fr</td><td>500</td><td>7.36</td><td>14.58</td><td>21.43</td><td>11.92</td><td>13.83</td></tr><tr><td>DSM 2.6B En</td><td>2500</td><td>5.29</td><td>10.52</td><td>12.18</td><td>2.89</td><td>7.72</td></tr><tr><td rowspan="2">Nemotron Streaming</td><td>560</td><td>8.25</td><td>20.92</td><td>23.53</td><td>4.46</td><td>14.29</td></tr><tr><td>1120</td><td>7.43</td><td>18.75</td><td>21.65</td><td>4.25</td><td>13.02</td></tr><tr><td rowspan="4">Voxtral Realtime</td><td>240</td><td>5.76</td><td>12.56</td><td>14.84</td><td>4.00</td><td>9.29</td></tr><tr><td>480</td><td>5.05</td><td>10.46</td><td>12.46</td><td>2.94</td><td>7.73</td></tr><tr><td>960</td><td>4.14</td><td>9.86</td><td>11.63</td><td>2.86</td><td>7.13</td></tr><tr><td>2400</td><td>4.03</td><td>9.52</td><td>11.31</td><td>2.86</td><td>6.93</td></tr></table>

Table 7: FLEURS error-rate results by language. We report scores for Arabic (ar), German (de), English (en), Spanish (es), French (fr), Hindi (hi), Italian (it), Japanese (ja), Korean (ko), Dutch (nl), Portuguese (pt), Russian (ru), and Chinese (zh). For Chinese and Japanese we report character error-rate (CER). For all other languages, we report WER.

<table><tr><td>Model</td><td>Delay (ms)</td><td>ar</td><td>de</td><td>en</td><td>es</td><td>fr</td><td>hi</td><td>it</td><td>ja</td><td>ko</td><td>nl</td><td>pt</td><td>ru</td><td>zh</td><td>AVG</td></tr><tr><td colspan="16">Offline</td></tr><tr><td>Whisper</td><td>—</td><td>15.44</td><td>5.46</td><td>4.00</td><td>2.81</td><td>5.55</td><td>28.87</td><td>2.71</td><td>4.97</td><td>14.30</td><td>5.87</td><td>3.90</td><td>5.13</td><td>7.94</td><td>8.23</td></tr><tr><td>Voxtral Mini Transcribe V2</td><td>—</td><td>13.54</td><td>3.54</td><td>3.32</td><td>2.63</td><td>4.32</td><td>10.33</td><td>2.17</td><td>4.14</td><td>12.29</td><td>4.78</td><td>3.56</td><td>4.75</td><td>7.30</td><td>5.90</td></tr><tr><td colspan="16">Realtime API</td></tr><tr><td>GPT-4o mini Transcribe</td><td>—</td><td>13.99</td><td>4.07</td><td>3.65</td><td>3.41</td><td>5.84</td><td>8.39</td><td>2.82</td><td>9.89</td><td>19.46</td><td>6.00</td><td>5.04</td><td>5.30</td><td>15.43</td><td>7.95</td></tr><tr><td>Scribe v2 Realtime</td><td>—</td><td>19.53</td><td>4.31</td><td>3.54</td><td>3.23</td><td>5.12</td><td>12.62</td><td>2.33</td><td>10.92</td><td>11.90</td><td>6.72</td><td>3.75</td><td>7.68</td><td>16.82</td><td>8.34</td></tr><tr><td colspan="16">Realtime Open-Source</td></tr><tr><td>DSM 1B En-Fr</td><td>500</td><td>—</td><td>—</td><td>9.56</td><td>—</td><td>16.31</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>DSM 2.6B En</td><td>2500</td><td>—</td><td>—</td><td>6.11</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td rowspan="2">Nemotron Streaming</td><td>560</td><td>—</td><td>—</td><td>6.11</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>1120</td><td>—</td><td>—</td><td>5.72</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td rowspan="4">Voxtral Realtime</td><td>240</td><td>23.95</td><td>8.15</td><td>5.91</td><td>4.59</td><td>8.00</td><td>14.26</td><td>4.41</td><td>15.17</td><td>17.56</td><td>9.23</td><td>7.51</td><td>7.87</td><td>13.84</td><td>10.80</td></tr><tr><td>480</td><td>22.53</td><td>6.19</td><td>4.90</td><td>3.31</td><td>6.42</td><td>12.88</td><td>3.27</td><td>9.59</td><td>15.74</td><td>7.07</td><td>5.03</td><td>6.02</td><td>10.45</td><td>8.72</td></tr><tr><td>960</td><td>20.32</td><td>4.87</td><td>4.34</td><td>2.98</td><td>5.68</td><td>11.82</td><td>2.46</td><td>6.80</td><td>14.90</td><td>6.76</td><td>4.57</td><td>5.56</td><td>8.99</td><td>7.70</td></tr><tr><td>2400</td><td>14.71</td><td>4.15</td><td>4.05</td><td>2.71</td><td>5.23</td><td>10.73</td><td>2.37</td><td>5.50</td><td>14.30</td><td>5.91</td><td>3.93</td><td>5.41</td><td>8.48</td><td>6.73</td></tr></table>

Table 8: Mozilla Common Voice error-rate results by language. For Chinese and Japanese we report CER. For all other languages, we report WER. For fairness, we omit Arabic from the macro-average in Tables 3 and 4, since all models score in excess of 45%.

<table><tr><td>Model</td><td>Delay (ms)</td><td>ar</td><td>de</td><td>en</td><td>es</td><td>fr</td><td>hi</td><td>it</td><td>ja</td><td>ko</td><td>nl</td><td>pt</td><td>ru</td><td>zh</td><td>AVG</td></tr><tr><td colspan="16">Offline</td></tr><tr><td>Whisper</td><td>—</td><td>50.58</td><td>6.25</td><td>22.91</td><td>5.66</td><td>11.33</td><td>46.75</td><td>6.81</td><td>15.80</td><td>20.86</td><td>5.83</td><td>7.17</td><td>6.76</td><td>14.88</td><td>14.25</td></tr><tr><td>Voxtral Mini Transcribe V2</td><td>—</td><td>46.06</td><td>4.35</td><td>8.61</td><td>3.93</td><td>7.21</td><td>10.26</td><td>4.15</td><td>12.87</td><td>20.29</td><td>4.38</td><td>6.58</td><td>5.18</td><td>9.04</td><td>8.07</td></tr><tr><td colspan="16">Realtime API</td></tr><tr><td>GPT-4o mini Transcribe</td><td>—</td><td>51.06</td><td>6.05</td><td>10.89</td><td>5.54</td><td>9.77</td><td>23.90</td><td>5.75</td><td>18.53</td><td>32.90</td><td>7.89</td><td>9.70</td><td>8.49</td><td>14.81</td><td>12.85</td></tr><tr><td>Scribe v2 Realtime</td><td>—</td><td>60.60</td><td>16.60</td><td>19.43</td><td>15.93</td><td>15.74</td><td>35.78</td><td>14.04</td><td>24.70</td><td>26.98</td><td>9.06</td><td>19.77</td><td>13.16</td><td>38.97</td><td>20.85</td></tr><tr><td colspan="16">Realtime Open-Source</td></tr><tr><td>DSM 1B En-Fr</td><td>500</td><td>—</td><td>—</td><td>34.93</td><td>—</td><td>24.29</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>DSM 2.6B En</td><td>2500</td><td>—</td><td>—</td><td>18.27</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td rowspan="2">Nemotron Streaming</td><td>560</td><td>—</td><td>—</td><td>12.33</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td>1120</td><td>—</td><td>—</td><td>11.92</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td><td>—</td></tr><tr><td rowspan="4">Voxtral Realtime</td><td>240</td><td>55.10</td><td>11.13</td><td>19.63</td><td>9.05</td><td>14.51</td><td>20.05</td><td>10.62</td><td>27.25</td><td>33.47</td><td>11.86</td><td>15.27</td><td>13.90</td><td>43.93</td><td>19.22</td></tr><tr><td>480</td><td>48.64</td><td>8.70</td><td>15.18</td><td>6.05</td><td>11.51</td><td>17.22</td><td>7.80</td><td>20.87</td><td>31.37</td><td>8.97</td><td>11.25</td><td>11.03</td><td>32.92</td><td>15.24</td></tr><tr><td>960</td><td>48.68</td><td>6.85</td><td>12.49</td><td>5.12</td><td>9.80</td><td>15.04</td><td>6.05</td><td>16.77</td><td>27.24</td><td>6.36</td><td>8.00</td><td>8.65</td><td>21.51</td><td>11.99</td></tr><tr><td>2400</td><td>50.35</td><td>5.66</td><td>10.51</td><td>4.56</td><td>9.05</td><td>13.19</td><td>4.96</td><td>15.45</td><td>25.26</td><td>5.18</td><td>7.22</td><td>7.64</td><td>17.00</td><td>10.47</td></tr></table>

A.2 vLLM Realtime Inference  
![](images/980fb825d1459e6ddf49769aa8ee53fe1b5deaea01843e7933a5fb9befdb01e2.webp)  
Figure 5: Voxtral streaming session via vLLM resumable requests. A session is created with an anchor request that includes the initial buffered audio (e.g., the first $\tau$ ms plus padding tokens to enforce the target delay) and runs a one-token decoder step. Each subsequent update is sent as a resumable request that appends the next 80 ms audio chunk together with the previously emitted token ID, allowing the engine to reuse cached KV states and emit the next token incrementally. This request–decode–update loop enables low-latency, continuous transcription with full-duplex streaming-input/streaming-output.
