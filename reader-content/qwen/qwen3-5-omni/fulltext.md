---
id: qwen:qwen3-5-omni
title: Qwen3.5-Omni Technical Report
source_url: https://arxiv.org/abs/2604.15804v2
source_sha256: ddd68086e90fa908d65731effdc345a1ac2d9a0c8ef8a15fb73463de95bcf364
arxiv_id: 2604.15804
arxiv_version: v2
arxiv_eprint_sha256: fd53a97d5be7eaa8c981c853f1e6a4faa9b86c69c5fe6f3dbcfa33b66abd81ff
arxiv_main_tex: colm2024_conference.tex
---
# Qwen3.5-Omni Technical Report

**Qwen Team**

**Abstract**

In this work, we present Qwen3.5-Omni, the latest advancement in the Qwen-Omni model family. Representing a significant evolution over its predecessor, Qwen3.5-Omni scales to hundreds of billions of parameters and supports a 256k context length. By leveraging a massive dataset comprising heterogeneous text-vision pairs and over 100 million hours of audio-visual content, the model demonstrates robust omni-modality capabilities. Qwen3.5-Omni-Plus achieves SOTA results across 215 audio and audio-visual understanding, reasoning, and interaction subtasks and benchmarks, surpassing Gemini-3.1 Pro in key audio tasks and matching it in comprehensive audio-visual understanding. Architecturally, Qwen3.5-Omni employs a Hybrid Attention Mixture-of-Experts (MoE) framework for both Thinker and Talker, enabling efficient long-sequence inference. The model facilitates sophisticated interaction, supporting over 10 hours of audio understanding and 400 seconds of 720P video (at 1 FPS). To address the inherent instability and unnaturalness in streaming speech synthesis—often caused by encoding efficiency discrepancies between text and speech tokenizers—we introduce ARIA (**A**daptive **R**ate **I**nterleave **A**lignment). ARIA dynamically aligns text and speech units, significantly enhancing the stability and prosody of conversational speech with minimal latency impact. Furthermore, Qwen3.5-Omni expands linguistic boundaries, supporting multilingual understanding and speech generation across 10 languages with human-like emotional nuance. Beyond preset voices, the model enables zero-shot voice customization via user-provided samples. Finally, Qwen3.5-Omni exhibits superior audio-visual grounding capabilities, generating script-level structured captions with precise temporal synchronization and automated scene segmentation. Remarkably, we observed the emergence of a new capability in omnimodal models: directly performing coding based on audio-visual instructions, which we call Audio-Visual Vibe Coding. Qwen3.5-Omni is publicly accessible via API[^1].

![](images/f48276e0aaa11083ffdc0ad43e1554b5c71ca9262e8668b384952ea86c6889fc.webp)

Figure 1: Qwen3.5-Omni is a unified end-to-end model capable of processing multiple modalities, such as text, audio, image and video, and generating real-time text or speech response. Based on these features, Qwen3.5-Omni supports a wide range of tasks, including but not limited to voice dialogue, video dialogue, and audio-visual tool use.

# 1 Introduction

Human interaction with the world is inherently omnimodal and agentic, involving the integration of visual, auditory, and linguistic information, and the production of responses through text, speech, and goal-directed tool-mediated actions, facilitating information exchange with other organisms and demonstrating intelligence. Building on the rapid advances in the understanding and reasoning capabilities of large models across text \[36, 37, 33, 20, 21, 22, 76, 77, 81, 50, 51\], vision \[14, 52, 60, 85, 80\], and audio \[84, 78\], natively omnimodal systems that jointly process and generate across all modalities have drawn substantial attention \[38, 34, 79, 83\]. However, existing models predominantly operate within passive perception-response paradigms and exhibit limited capacity for scalable agentic behavior, real-time interaction, autonomous tool utilization, and cross-modal reasoning, which are essential prerequisites for practical deployment.

In this report, we present Qwen3.5-Omni, Qwen’s latest generation of fully omnimodal LLM, supporting the understanding of text, images, audio, and audio-visual content. Natively pretrained in an omnimodal manner on massive amounts of text, visual data, and more than 100 million hours of audio-visual data, Qwen3.5-Omni is designed as a native omni agent model: it not only perceives and reasons across all modalities, but also acts, autonomously invoking WebSearch, executing complex FunctionCall, generating speech outputs, and engaging in real-time streaming interaction. The model series includes Plus and Flash variants, all of which are instruct models with 256k-token long-context input.

Qwen3.5-Omni builds on the Thinker–Talker architecture introduced in Qwen2.5-Omni \[79\] and introduces **five key technical upgrades** over Qwen3-Omni \[83\]: (1) both the Thinker and Talker adopt Hybrid-Attention Mixture-of-Experts (MoE) designs, enabling highly efficient inference; (2) supporting long-context modeling up to 256k tokens, supporting more than 10 hours of audio and over 400 seconds of 720P audio-visual content at 1 FPS; (3) on the speech generation side, a multi-codebook codec representation enables single-frame, immediate synthesis; (4) the Talker introduces **ARIA**, a technique that dynamically aligns text and speech units during streaming decoding, significantly improving naturalness and robustness; and (5) multilingual training is substantially expanded, covering 113 languages and dialects for speech recognition and 36 for speech synthesis.

Enabled by these technical advances, Qwen3.5-Omni delivers **three major new capabilities** over Qwen3-Omni: (1) controllable audio-visual captioning, capable of generating controllable, detailed, and structured captions as well as screenplay-level fine-grained descriptions, including automatic segmentation, timestamp annotation, and detailed descriptions of characters and their relationship to audio; (2) comprehensive real-time interaction, encompassing semantic interruption through native turn-taking intent recognition, end-to-end voice control over volume, speed, and emotion, and voice cloning from user-provided samples; and (3) native omnimodal agentic behavior, including autonomous WebSearch, complex FunctionCall invocation, and Audio-Visual Vibe Coding, an emergent capability wherein the model directly generates executable code from audio-visual instructions, enabling the model to respond to real-time queries without external orchestration.

Critically, Qwen3.5-Omni maintains state-of-the-art performance on text and visual modalities without degradation relative to same-size single-model Qwen counterparts. Across 215 audio and audio-visual understanding, reasoning, and interaction subtasks and benchmarks, covering audio-visual benchmarks, audio benchmarks, ASR benchmarks, language-specific speech-to-text translation tasks, and language-specific ASR tasks, Qwen3.5-Omni-Plus achieves SOTA results, surpassing Gemini-3.1 Pro across general audio understanding, reasoning, recognition, translation, and dialogue, while its overall audio-visual understanding reaches the level of Gemini-3.1 Pro.

# 2 Architecture

![](images/f93982441d01de982a0a040324c0aba54bc948eaa70636e944bbda0c553c2fc5.webp)

Figure 2: The overview of Qwen3.5-Omni. Qwen3.5-Omni adopts the Thinker-Talker architecture. Thinker is tasked with text generation while Talker focuses on generating streaming speech tokens by receives high-level representations directly from Thinker. To achieve ultra–low-latency streaming, Talker autoregressively predicts a multi-codebook sequence. At each decoding step, an MTP module outputs the residual codebooks for the current frame, after which the Code2Wav renderer incrementally synthesizes the corresponding waveform, enabling frame-by-frame streaming generation.

## 2.1 Overview

As shown in Figure 2, Qwen3.5-Omni continues to adopt the Thinker-Talker architecture \[79\]. Compared with Qwen3-Omni \[83\], Qwen3.5-Omni introduces several key improvements in scalability, alignment, and real-time interaction:

- The overall backbone adopts a Hybrid Mixture-of-Experts (MoE) design, improving scalability while better balancing capacity and efficiency across multimodal understanding and generation.

- The Thinker receives visual and audio signals through the Vision Encoder and AuT, respectively. Audio and video inputs are interleaved for unified multimodal modeling, with explicit timestamps inserted to improve temporal perception, especially for long video or audio-video contexts. This design enables the Thinker to handle extended inputs, supporting up to 256k tokens, 10 hours of audio, or 400 seconds of 720P video at 1 FPS.

- The Talker is responsible for contextual speech generation by conditioning on multimodal inputs together with the textual outputs from the Thinker. Qwen3.5-Omni adopts the RVQ-based speech representation introduced in Qwen3-Omni \[83\], which substantially improves inference efficiency.

- To support real-time interaction, Qwen3.5-Omni adopts both chunk-wise streaming input processing in the Thinker and a streaming Talker design, enabling low-latency end-to-end multimodal conversation.

- Different from the dual-track Talker input design in Qwen3-Omni \[83\], the Talker in Qwen3.5-Omni adopts ARIA to dynamically align text and speech units before interleaving them. This design mitigates the instability caused by mismatched tokenization rates between text and speech, thereby reducing issues such as skipped words, incorrect pronunciations, and ambiguous rendering of numbers.

In the following sections, we first introduce with the AuT encoder, including its training methodology. Then, describe how Thinker processes various inputs. We then detail Talker’s multi-codebook streaming speech generation. Finally, we highlight a series of improvements on both the understanding and generation modules aimed at achieving ultra–low-latency, end-to-end streaming audio inference.

## 2.2 Audio Transformer (AuT)

![](images/0aa8ba8f514ded845a9474c3c8d9886983bb089acb08182643f22ef8857f543c.webp)

Figure 3: The overview of AuT. Consuming 40 million hours of supervised data especially more multilingual data, AuT encoder in Qwen3.5-Omni obtain stronger general purpose audio representation in 6.25Hz.

We use transformer based audio encoder trained from scratch in attention-encoder-decoder model AuT, as is shown in Figure 3. The training of Qwen3.5-Omni encoder consumed 40 million hours of audio-text pair data generated by Qwen3-ASR. The filter bank features of the audio are downsampled 16 times using 4 Conv2D blocks and then fed into self-attention layers to obtain audio tokens in 6.25Hz token rate. Comparing to the training process of Qwen3-Omni encoder, the encoder of Qwen3.5-Omni adapts more multilingual data of more than 20 languages, and the proportion of Chinese, English and multilingual data comes to 3.5 : 3.5 : 3. The dynamic attention window size training mechanism is adopted for guaranting balance performance of inference under real-time prefill caching and for the offline audio understanding tasks.

## 2.3 Perceivation

#### Text, Audio, Image and Video (w/o Audio).

The Thinker converts text, audio, image, and silent video inputs into a unified sequence of representations. For text, we use the Qwen3.5 tokenizer \[82\], which adopts byte-level byte-pair encoding with a vocabulary size of 250k (up from 150k), improving encoding and decoding efficiency by 10–60% across most languages. For audio inputs, including audio extracted from video, we resample the waveform to 16 kHz and convert it into a 128-channel mel-spectrogram using a 25 ms window and a 10 ms hop size. We use AuT as the audio encoder, trained from scratch on 40 million hours of audio data, where each output frame corresponds to approximately 160 ms of the original signal. For visual inputs, we adopt the vision encoder from Qwen3.5 \[82\] to process both images and videos. Trained on a mixture of image and video data, this encoder provides strong capabilities in both image understanding and video comprehension. To preserve video information as much as possible while maintaining alignment with the audio stream, we sample video frames at a dynamic frame rate.

#### Audio-visual Timestamp.

Following Qwen3-Omni \[83\], we apply TM-RoPE to endow the model with temporal awareness for audio-video synchronization. However, we find that directly encoding absolute time through temporal position IDs can lead to excessively sparse indices for visual patches from long video with audio inputs, which weakens long-range temporal modeling. In addition, such a design often requires large-scale and uniformly distributed training samples across different frame rates, increasing data construction cost. To address these issues, we prepend each video or audio-video temporal patch with an explicit timestamp represented as a formatted text string in seconds, allowing the model to learn timecode representations more naturally. For audio sequences, we further insert timestamps at random intervals to improve temporal alignment across modalities. Although this strategy slightly increases the context length, it enables more precise and robust temporal perception, especially when extrapolating long-context multimodal inputs.

In the context of multimodal audio-visual streams, the audio component is encoded with a temporal ID for every 160 ms. The video is treated as a sequence of frames with monotonically increasing temporal IDs that are dynamically adjusted based on their actual timestamps to ensure a consistent temporal resolution of 160 ms per ID. The height and width IDs for video frames are assigned in the same manner as for still images. To prevent positional conflicts when processing multiple modalities, the position numbering is made contiguous, with each subsequent modality commencing from one plus the maximum position ID of the preceding modality. This refined approach to positional encoding enables the model to effectively integrate and jointly model information from diverse modalities. Qwen3.5-Omni aligns these representations using their temporal IDs, which are explicitly anchored to absolute time. This design choice affords the model the flexibility to support streaming inputs of arbitrary duration.

## 2.4 Speech Generation

Talker operates directly on the RVQ tokens produced by *Qwen3.5-Omni-Audio-Tokenizer*. To model the residual codebooks, it employs a multi-token prediction (MTP) module, which enables fine-grained modeling and control of acoustic details. Coupled with a causal ConvNet for waveform reconstruction, Talker delivers high-fidelity speech synthesis with low inference latency and modest computational overhead.

In multi-turn spoken dialogue, Talker is conditioned on the rich contextual information provided by the Thinker component, including historical text tokens, multimodal representations, and the streamed text of the current turn. Such conditioning allows Talker to dynamically modulate acoustic attributes—such as prosody, loudness, and emotion—in accordance with the evolving conversational context.

Architecturally, our approach differs from Qwen3-Omni \[83\] in two key respects. First, we introduce a dedicated system prompt for Talker that specifies target voice characteristics, thereby enabling both zero-shot voice cloning and controllable speech generation. Compared with conventional speaker embeddings, this prompt can encode richer multimodal cues, including textual descriptions and codec sequences, providing substantially finer-grained control over acoustic realization. Second, we propose **ARIA** (**A**daptive **R**ate **I**nterleave **A**lignment), which unifies the conventional dual-channel generation paradigm into a single-channel formulation. Rather than relying on MFA-derived alignments or fixed interleaving rates, ARIA enforces an adaptive rate constraint: for any prefix of the generated sequence, the cumulative speech-to-text token ratio must not exceed the corresponding item-level global ratio. Despite its simplicity, this design affords flexible text-speech alignment across languages, including those with relatively low encoding efficiency, and naturally supports arbitrary text-token prefixes followed by coherent speech-token continuation.

## 2.5 Designs for Streaming and Concurrency

In streaming audio-visual interaction scenarios, the first-packet latency is a critical factor affecting user experience, and the model’s concurrency capability is key to reducing service costs and improving response speed. This section discusses how Qwen3.5-Omni enhances concurrency and reduces first-packet latency through algorithmic and architectural optimizations. Table 1 provides an overview of the relevant architecture of the Qwen3.5-Omni and its associated latency.

| **Module** | **Architecture** | **Streaming** |
|:---|:--:|:--:|
| Audio Encoder | AuT | $\checkmark$ |
| Vision Encoder | SigLIP2 | – |
| Thinker | Hybrid MoE Transformer | $\checkmark$ |
| Talker | Hybrid MoE Transformer | $\checkmark$ |
| MTP | Dense Transformer | $\checkmark$ |
| Code2wav | ConvNet | $\checkmark$ |
| **First-Packet Latency (Audio Input)** | *Plus:* 435ms *Flash:* 235ms |  |
| **First-Packet Latency (Video Input)** | *Plus:* 651ms *Flash:* 426ms |  |

Table 1: **Architecture of Qwen3.5-Omni and end-to-end first-packet latency under audio/video settings (ms).**

#### Chunked Prefilling and Hybrid MoE Architecture.

In Qwen3.5-Omni, we retain the chunked-prefilling mechanism as implemented in Qwen3-Omni and Qwen2.5-Omni, whose audio and vision encoders are capable of outputting chunks along the temporal dimension. This approach significantly reduces the Time-To-First-Token (TTFT) for both the Thinker and the Talker. Architecturally, both the Thinker and the Talker in Qwen3.5-Omni are built upon the Hybrid MoE architecture introduced in Qwen3.5. Beyond the general efficiency advantage of Hybrid MoE, this architecture includes the Gated Delta Net (GDN) module, which is particularly effective for accelerating the modeling of long audio-video sequences. As a result, it significantly reduces KV-cache I/O overhead in long-context inference, improving generation throughput and enabling higher serving concurrency.

#### Streaming Generation with ARIA.

For streaming speech generation and high-concurrency serving, Qwen3.5-Omni largely inherits the efficient design of Qwen3-Omni: Talker predicts RVQ codec tokens with a lightweight MTP module, and the generated multi-codebook tokens are converted to waveform by a causal and streaming ConvNet codec decoder. These components remain computationally lightweight, batch-friendly, and well-suited for low-latency deployment. Built on this shared foundation, the previously introduced ARIA further reformulates the dual-channel generation pattern in Qwen3-Omni into a unified interleaved single-stream formulation over text and speech tokens. By organizing text and speech generation under a monotonic interleaving constraint, ARIA reduces the synchronization overhead between separate generation tracks, enables more efficient token scheduling during decoding, and better matches the naturally incremental regime of streaming interaction.

In Table 2, we report the theoretical first-packet latency of Qwen3.5-Omni under different concurrency levels for audio and video input, evaluated on internal vLLM with *torch.compile* and CUDA Graph acceleration enabled for the MTP module and codec decoder. Here, Thinker TTFT (*Time-To-First-Token*) denotes the time from receiving the input stream to the first text token generated by Thinker, while Talker TTFC (*Time-To-First-Chunk*) measures the time until Talker produces the first audio chunk. TPOP (*Time-Per-Output-Token*) represents the per-output-token latency during steady-state decoding, where Talker TPOP includes the combined latency of the Talker backbone and the MTP module. TPS (*Tokens Per Second*) denotes generation throughput. Since ARIA organizes text and speech generation in a unified interleaved stream, Overall Latency cannot be obtained by simply summing several row values, but instead reflects the end-to-end critical path to the first playable audio packet. We also note that, due to the substantial scale difference between Qwen3.5-Omni-Flash and Qwen3.5-Omni-Plus, the two variants adopt different deployment-time resource allocation and parallelization strategies; therefore, their latency and throughput numbers are not intended for strict horizontal comparison. As shown in the table, Qwen3.5-Omni maintains stable latency and decoding efficiency as concurrency increases, while the low Generation RTF provides sufficient margin for smooth streaming audio generation.

|  | **Qwen3.5-Omni-Flash** | **Qwen3.5-Omni-Plus** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
|  | **1 Conc.** | **4 Conc.** | **8 Conc.** | **1 Conc.** | **4 Conc.** | **8 Conc.** |
| Thinker TTFT | 80/255ms | 86/446ms | 103/765ms | 162/377ms | 183/907ms | 260/1243ms |
| Talker TTFC | 56/61ms | 68/108ms | 81/116ms | 54/56ms | 72/88ms | 95/116ms |
| Thinker TPOP | 5.6/5.9ms | 8.2/9.2ms | 9.6/15.8ms | 17.4/18.5ms | 25.6/26.9ms | 33.3/40.2ms |
| Talker TPOP | 14.2/14.2ms | 16.9/17.0ms | 20.5/20.6ms | 14.9/14.9ms | 21.0/21.3ms | 25.8/27.1ms |
| Codec Decode | 3~5ms |  |  |  |  |  |
| **Overall Latency** | **235/426ms** | **298/891ms** | **352/1625ms** | **435/651ms** | **619/1515ms** | **955/1980ms** |
| Thinker TPS | 177/171 | 556/457 | 942/598 | 57/54 | 156/149 | 266/240 |
| Talker TPS | 70/70 | 237/235 | 389/388 | 67/67 | 191/189 | 320/296 |
| **Generation RTF** | **0.178** | **0.211** | **0.257** | **0.187** | **0.267** | **0.334** |

Table 2: **Theoretical first-packet latency of Qwen3.5-Omni under different concurrency levels. A/V denotes audio/video input.**

# 3 Pretraining

<table>
<caption>Table 3: <strong>Supported languages and dialects in Qwen3.5-Omni-Plus.</strong></caption>
<thead>
<tr>
<th style="text-align: left;">Modality</th>
<th style="text-align: center;"># Varieties</th>
<th style="text-align: left;">Supported languages and dialects</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Text</td>
<td style="text-align: center;">201</td>
<td style="text-align: left;">See Qwen3.5 for the complete list of supported languages.</td>
</tr>
<tr>
<td style="text-align: left;">Speech Input</td>
<td style="text-align: center;">113</td>
<td style="text-align: left;"><p><strong>74 languages:</strong> Afrikaans, Arabic, Asturian, Azerbaijani, Basque, Belarusian, Bengali, Bosnian, Bulgarian, Cantonese, Catalan, Cebuano, Chinese, Croatian, Czech, Danish, Dutch, English, Esperanto, Estonian, Filipino, Finnish, French, Galician, Georgian, German, Greek, Hebrew, Hindi, Hungarian, Icelandic, Indonesian, Interlingua, Italian, Japanese, Javanese, Kannada, Kazakh, Korean, Kyrgyz, Lingala, Latvian, Lithuanian, Macedonian, Malay, Malayalam, Maltese, Maori, Marathi, Mongolian, Norwegian Bokmål, Norwegian Nynorsk, Oriya, Persian, Polish, Portuguese, Punjabi, Romanian, Russian, Serbian, Slovak, Slovenian, Spanish, Swahili, Swedish, Tajiki, Tamil, Telugu, Thai, Turkish, Ukrainian, Urdu, Uyghur, and Vietnamese.</p>
<p><strong>39 Chinese dialects:</strong> Northeastern Mandarin, Guizhou dialect, Guangdong Cantonese, Henan dialect, Hong Kong Cantonese, Shanghainese, Shaanxi dialect, Tianjin dialect, Taiwanese Mandarin, Yunnan dialect, Anhui dialect, Fujian dialect, Gansu dialect, Guangdong Mandarin, Hubei dialect, Hunan dialect, Jiangxi dialect, Shandong dialect, Shanxi dialect, Sichuanese, Guangxi dialect, Hainan dialect, Chongqing dialect, Changsha dialect, Hangzhou dialect, Hefei dialect, Yinchuan dialect, Zhengzhou dialect, Shenyang dialect, Wenzhou dialect, Wuhan dialect, Kunming dialect, Taiyuan dialect, Nanchang dialect, Jinan dialect, Lanzhou dialect, Nanjing dialect, Hakka, and Southern Min.</p></td>
</tr>
<tr>
<td style="text-align: left;">Speech Output</td>
<td style="text-align: center;">36</td>
<td style="text-align: left;"><p><strong>29 languages:</strong> Chinese, English, German, Italian, Portuguese, Spanish, Japanese, Korean, French, Russian, Thai, Indonesian, Arabic, Vietnamese, Turkish, Finnish, Polish, Hindi, Dutch, Czech, Urdu, Tagalog, Swedish, Danish, Hebrew, Icelandic, Malay, Norwegian, and Persian.</p>
<p><strong>7 Chinese dialects:</strong> Sichuanese, Beijing dialect, Tianjin dialect, Nanjing dialect, Shaanxi dialect, Cantonese, and Southern Min.</p></td>
</tr>
</tbody>
</table>

Qwen3.5-Omni is pre-trained on a diverse dataset that encompasses multiple languages and dialects as shown in Table 3 and modalities, including image-text, video-text, audio-text, video-audio, video-audio-text, and pure text corpora. Following Qwen3-Omni \[83\], we employ a wider range of natural language prompts to enhance both the generalization ability and instruction-following capabilities. To achieve robust performance across all modalities, our training strategy incorporates both unimodal and cross-modal data from the early pretraining stage.

In Qwen3-Omni \[83\], we employ TMRoPE to endow the model with temporal awareness. However, we identify two key limitations of this approach: (1) By directly tying temporal position IDs to absolute time, it produces excessively large and sparse temporal position IDs for long audio-video or video inputs, which undermines the model’s ability to capture long-range temporal contexts. (2) Effective learning under this scheme typically requires large-scale and uniformly distributed sampling across different frame rates (fps), significantly increasing the cost of training data construction. To address these issues, we prepend each video or audio-video temporal patch with a timestamp represented as a formatted text string in seconds, enabling the model to better learn and interpret timecode representations. In addition, for audio sequences, we insert timestamps at random intervals to better align training across different modalities. Although this approach introduces a modest increase in context length, it allows the model to perceive temporal information more effectively and precisely.

The pre-training of Qwen3.5-Omni is structured into three distinct stages. In the first stage, we lock the LLM parameters and focus on training the vision and audio encoders, utilizing a vast corpus of audio-text and image-text pairs to enhance semantic understanding within the LLM. In the second stage, we unfreeze all parameters and train with a wider range of multimodal data for more comprehensive learning with a sequence length of 32,768. In the final stage, we use data with a sequence length of 262,144 to enhance the model’s ability to understand complex long-sequence data:

1.  **Encoder Alignment Stage (S1)**: During the initial pretraining phase, the LLM component of Qwen3.5-Omni is initialized with parameters from Qwen3.5, while the vision encoder is adopted from Qwen3.5, and the audio encoder is initialized with AuT. The two encoders are trained separately on the fixed LLM, with both initially focusing on training their respective adapters before training the encoders.

2.  **General Stage (S2)**: The second phase of pretraining utilizes a large-scale dataset containing approximately 4 trillion tokens, with the following distribution across modalities: text (0.92 trillion), audio (1.99 trillion), image (0.95 trillion), video (0.14 trillion), and video-audio 0.29 trillion). During this stage, the introduction of more diverse multimodal data and tasks enhances the model’s understanding and interaction capabilities in auditory, visual, textual, and audio-visual information.

3.  **Long Context Stage (S3)**: In the final pre-training phase, we increased the maximum token length from 32,768 to 262,144 and also raised the proportion of long audio and long video in the training data. Experimental results indicate that these adjustments lead to significant improvements in the model’s ability to understand long sequence data.

# 4 Post-training

## 4.1 Thinker

The post-training phase employs a three-stage strategy for the Thinker, designed to preserve the model’s capabilities across all modalities without degradation, ensure high response quality under audio queries, and optimize the overall interaction experience. The training corpus, structured in the ChatML \[17\] format, encompasses pure text, visual, audio, and mixed-modality conversational data. Specifically, the process consists of the following stages:

- **Stage 1: Specialist Distillation** To establish a strong foundation for omnimodal capabilities, we first train a suite of domain-specialized teacher models via independent Supervised Fine-Tuning (SFT) and reinforcement learning (RL). All teacher models are fine-tuned from the pre-trained Qwen-3.5 base checkpoint. Beyond text-related tasks, including agentic, coding, and foundational reasoning tasks, we also train specialized teacher models for vision and audio. These teacher models are used to generate domain-specific data, enabling the specialized capabilities learned in each domain to be distilled into a single unified model.

- **Stage 2: On-Policy Distillation** Through the specialist distillation described above, the model already achieves strong performance in domains such as multimodal understanding and reasoning, as well as text-based dialogue, reasoning, coding, and agentic tasks. Nevertheless, a substantial gap remains between the quality of responses conditioned on audio queries and that of responses conditioned on text queries, particularly in speech dialogue. To reduce this gap, we introduce a second-stage training procedure based on on-policy distillation (OPD), with the goal of distilling the model’s stronger response capabilities under text inputs into the audio-input setting. Concretely, for each audio-text paired query, we first obtain a response generated under the text condition, which typically exhibits higher quality in terms of fluency, reasoning, and task completion. We then use this response as the distillation target for the corresponding audio-conditioned query. By training on such on-policy targets, the model gradually aligns its audio-conditioned outputs with its text-conditioned behavior, thereby improving response quality under audio inputs and promoting modality-consistent generation.

- **Stage 3: Interaction-Aligned Reinforcement Learning** Although the previous two stages substantially improve the model’s domain capabilities and cross-modal response quality, they are not sufficient to fully optimize the model for real-world interactive use. In multi-turn conversations, we observe several interaction-specific issues, including unintended language code-switching, persona inconsistency, and degraded instruction-following over extended contexts. To mitigate these issues, we introduce Interaction-Aligned RL, a third-stage reinforcement learning procedure aimed at optimizing the model for interaction quality. We construct multi-turn interaction trajectories and design reward signals around these user experience objectives, enabling the model to learn behaviors that are more stable, consistent, and aligned in prolonged interactions. By explicitly optimizing for interaction quality, this stage improves the model’s overall usability in practical conversational scenarios.

## 4.2 Talker

We employ a four-stage training pipeline for Talker, enabling Qwen3.5-Omni to generate natural and contextually appropriate spoken responses jointly with text. All training data is organized in the ChatML format to maintain consistency with Thinker and to facilitate voice cloning.

1.  **General Stage**: In the initial pre-training stage, we train Qwen3.5-Omni on more than 20 million hours of multilingual speech data paired with multimodal context. In particular, the introduction of more diverse tasks, such as instruction-following speech generation, substantially enhance contextual reasoning and paralinguistic alignment, going beyond a simple monotonic mapping from multimodal representations to speech.

2.  **Long-Context Stage**: We perform data quality stratification through a dedicated curation pipeline and conduct continual pre-training (CPT) on high-quality subsets. Augmented by Qwen3-Omni-Captioner, this stage mitigates hallucinations introduced by noisy data in the initial pre-training phase and substantially improves the naturalness and quality of generated speech. Meanwhile, we extend the maximum context length to 64k tokens, allowing the model to better handle long and complex user inputs and to produce more contextually grounded speech responses.

3.  **Reinforcement Learning Stage**: We further align model behavior with human preferences through Direct Preference Optimization (DPO) \[86\]. Concretely, we construct multilingual preference pairs based on human annotations and optimize the model with DPO. In addition, we incorporate rule-based rewards and adopt GSPO \[39\] to further improve overall capability and training stability across diverse tasks.

4.  **Speaker Fine-tuning Stage**: Finally, we perform lightweight speaker fine-tuning on top of the base model, enabling Qwen3.5-Omni to faithfully capture target speaker characteristics while further improving the naturalness, expressiveness, and controllability of its speech outputs.

# 5 Evaluation

A comprehensive evaluation was performed on two variants of models, including Qwen3.5-Omni-Flash and Qwen3.5-Omni-Plus. The evaluation results are divided into two main categories: understanding (X$\to$Text) and speech generation (X$\to$Speech).

## 5.1 Evaluation of X$\to$Text

In this section, we evaluate Qwen3.5-Omni’s ability to comprehend various multimodal inputs (text, audio, vision, and audio-visual video) and generate textual responses.

#### Text$\to$Text

Our evaluation of Qwen3.5-Omni on text $\to$ text primarily focuses on general knowledge tasks, instruction following, long context tasks, STEM tasks, reasoning tasks and general agent ability. Specifically, we utilize MMLU-Pro \[66\], MMLU-Redux \[67\], SuperGPQA \[93\] and C-Eval \[16\] for general knowledge tasks, IFEval \[44\] and IFBench \[43\] for instruction following, AA-LCR \[9\] and LongBench v2 \[53\] for long context tasks, GPQA \[35\] for STEM tasks, LiveCodeBench v6 \[49\], HMMT Nov 25 \[42\] and IMOAnswerBench \[45\] for reasoning tasks, BFCL-V4 \[13\] and TAU2Bench \[12\] for general agent ability.

#### Audio$\to$Text

To evaluate audio-to-text capabilities, we employ benchmarks across four domains: audio understanding, end-to-end speech dialogue, speech-to-text translation (S2TT), and automatic speech recognition (ASR). For audio understanding, we utilize MMAU \[88\], MMAR \[63\], MMSU \[69\], RUL-MuchoMusic \[100\], and SongFormBench \[41\] to assess comprehension of sound effects, speech, and music. Dialogue performance is evaluated via VoiceBench \[18\], URO-Bench-pro \[98\], SpeechRole \[46\], and WildSpeech-Bench \[102\]. For S2TT, we focus on the translation of the top 59 languages in Fleurs \[1\] into English and Chinese. Finally, ASR performance is measured using Fleurs \[1\], Common Voice \[4\], LibriSpeech \[7\], WenetSpeech \[2\], KeSpeech \[5\], Opencpop-test \[3\], and MIR-1K (vocal) \[6\], covering multilingual speech, Chinese dialects, and singing voice transcription.

#### Vision$\to$Text

The evaluation of the model’s vision-to-text capabilities encompasses a suite of benchmarks targeting diverse and challenging tasks. To assess performance in specialized domain of mathematical and STEM reasoning, we utilize MMMU \[99\], MMMU-Pro \[68\], MathVista \[57\], MathVision \[56\], DynaMath \[27\], ZEROBench \[101\]. For the general visual question answering, the model is evaluated on RealWorldQA \[64\], MMStar \[19\], HallusionBench \[40\], and SimpleVQA \[90\]. The model’s proficiency in document understanding is measured using the CharXiv \[96\], CC-OCR \[15\], AI2D \[47\], MMLongBench-Doc \[65\], and OCRBench \[8\]. Furthermore, the model’s spatial intelligence is specifically tested on ERQA \[30\], CountBench \[25\], RefCOCO \[87\], ODInW13 \[71\], and EmbSpatialBench \[29\]. To evaluate performance on dynamic visual data, we report results on six video understanding benchmarks: Video-MME \[32\], MLVU \[62\], MVBench \[48\], LVBench \[54\], MMVU \[70\] and MME-VideoOCR \[95\]. Specifically, we evaluate the model’s performance on medical VQA across three established benchmarks: SLAKE \[91\], PMC-VQA \[74\], and MedXpertQA-MM \[58\]. This assessment is designed to demonstrate the model’s comprehensive clinical reasoning capabilities and its potential utility as a reliable healthcare AI assistant.

#### Audio-Visual Video$\to$Text

We evaluate our model’s audio-visual understanding capabilities from multiple perspectives. For text-query evaluation, we use DailyOmni \[26\], WorldSense \[97\], AVUT \[11\], AV-SpeakerBench \[10\], and VideoMME \[94\]. To assess the model’s ability in real-world audio-visual interactive scenarios, we use Qualcomm IVD \[75\] as the benchmark for audio-query-based evaluation. Beyond understanding, we also evaluate the model’s captioning capability on OmniCloze \[72\] and its tool-use ability on OmniGAIA \[73\].

### 5.1.1 Performance of Text$\to$Text

We compare Qwen3.5-Omni-Plus and Qwen3.5-Omni-Flash with Qwen3.5-Plus-Instruct. As shown in Table 4, Qwen3.5-Omni-Plus demonstrates text capabilities that are on par with its text-only counterpart across multiple dimensions, including knowledge, instruction following, long-context understanding, STEM, reasoning, and general agent tasks, highlighting its strong language ability. In particular, Qwen3.5-Omni’s instruction-following performance is slightly better than the baseline. We believe that OPD and interaction-aligned RL have a positive effect on improving the instruction-following capabilities of an omni-model LLM.

| **Datasets** | **Qwen3.5-Plus-Instruct** | **Qwen3.5-Omni-Flash** | **Qwen3.5-Omni-Plus** |
|:---|:--:|:--:|:--:|
| *Knowledge* |  |  |  |
| MMLU-Pro | **86.8** | 79.9 | 85.9 |
| MMLU-Redux | **94.3** | 90.0 | 94.2 |
| SuperGPQA | **67.4** | 54.9 | 66.4 |
| C-Eval | **92.3** | 86.0 | 92.0 |
| *Instruction Following* |  |  |  |
| IFEval | **89.7** | 85.2 | **89.7** |
| IFBench | 51.1 | 38.4 | **52.6** |
| *Long Context* |  |  |  |
| AA-LCR | **62.0** | 46.0 | 57.0 |
| LongBench v2 | **60.2** | 46.4 | 59.6 |
| *STEM* |  |  |  |
| GPQA | **85.9** | 76.4 | 83.9 |
| *Reasoning* |  |  |  |
| LiveCodeBench v6 | **67.1** | 56.6 | 65.6 |
| HMMT Nov 25 | **86.2** | 59.0 | 84.4 |
| IMOAnswerBench | **68.3** | 51.5 | 65.5 |
| *General Agent* |  |  |  |
| BFCL-V4 | **66.1** | 55.3 | 63.3 |
| TAU2Bench | **82.7** | 78.0 | 81.0 |

Table 4: **Text $\to$ Text performance of Qwen3.5-Omni and Qwen3.5-Plus-Instruct. The highest scores are shown in bold.**

### 5.1.2 Performance of Audio$\to$Text

| **Datasets** | **Gemini-3.1 Pro** | **Qwen3.5-Omni-Flash** | **Qwen3.5-Omni-Plus** |
|:---|:--:|:--:|:--:|
| *Audio Understanding ($\uparrow$)* |  |  |  |
| MMAU | 81.1 | 80.4 | **82.2** |
| MMAR | **83.7** | 74.0 | 80.0 |
| MMSU | 81.3 | 72.2 | **82.8** |
| RUL-MuchoMusic | 59.6 | 60.5 | **72.4** |
| SongFormBench-HarmonixSet$_{\text{(acc\textbar{}hr.5f\textbar{}hr3f)}}$ | 75.6 &#124; 46.8 &#124; 77.9 | 80.6 &#124; 67.8 &#124; 83.4 | **81.1 &#124; 72.9 &#124; 85.3** |
| SongFormBench-CN$_{\text{(acc\textbar{}hr.5f\textbar{}hr3f)}}$ | 78.1 &#124; 43.2 &#124; 71.9 | 86.7 &#124; **66.4** &#124; **84.6** | **87.1** &#124; 65.7 &#124; 84.2 |
| *Dialogue* ($\uparrow$) |  |  |  |
| VoiceBench | 88.9 | 87.8 | **93.1** |
| URO-Bench-pro$_{\text{(U\textbar{}R\textbar{}O)}}$ | **69.1** &#124; 84.0 &#124; 99.2 | 64.1 &#124; 83.8 &#124; 98.7 | 66.3 &#124; **86.3** &#124; **99.8** |
| SpeechRole | **124.2** | 119.8 | 123.5 |
| WildSpeech-Bench | **76.3** | 72.2 | 75.4 |
| *S2TT* ($\uparrow$) |  |  |  |
| Fleurs$_{\text{xx}\leftrightarrow\text{zh (top59)}}$ | 29.5 | 26.9 | **30.2** |
| Fleurs$_{\text{xx}\leftrightarrow\text{en (top59)}}$ | 34.6 | 32.0 | **35.4** |
| Fleurs$_{\text{xx}\leftrightarrow\text{zh/en (top59)}}$ | 32.1 | 29.4 | **32.8** |
| *ASR (WER$\downarrow$)* |  |  |  |
| Fleurs$_{\text{(top60)}}$ | 7.32 | 10.75 | **6.55** |
| CV15$_{\text{(zh\textbar{}yue\textbar{}zh-tw)}}$ | 8.59 &#124; 13.40 &#124; 6.78 | 4.25 &#124; 3.45 &#124; 2.68 | **3.46 &#124; 1.95 &#124; 2.27** |
| CV15$_{\text{(en)}}$ | 8.73 | 5.90 | **4.83** |
| Librispeech$_{\text{(clean\textbar{}other)}}$ | 3.36 &#124; 4.41 | 1.30 &#124; 2.43 | **1.11 &#124; 2.23** |
| Weneetspeech$_{\text{(net\textbar{}meeting)}}$ | 11.53 &#124; 14.21 | 4.41 &#124; **5.51** | **4.30** &#124; 5.84 |
| Kespeech | 23.67 | 4.47 | **3.46** |
| MIR-1K$_{\text{(vocal-only)}}$ | 8.76 | 4.94 | **4.56** |
| Opencpop | 6.83 | **1.11** | 1.49 |

SongFormBench: We use a unified prompt defining an SRT-like output timestamp format and a closed vocabulary for evaluation. The vocabulary follows the *SongForm-HX-8Class* specified in the official codebase.

URO-Bench-Pro: We use the pro track of URO-Bench and denote the three evaluation dimensions as follows: U for Understanding, R for Reasoning, and O for Oral Conversation. We use GenStyle-en, GenStyle-zh, Multilingual tasks for oral dimension.

Fleurs: The top59 languages are English, Chinese, Cantonese, Korean, Japanese, Vietnamese, Thai, Malay, German, Russian, Italian, French, Spanish, Portuguese, Dutch, Indonesian, Turkish, Arabic, Polish, Hindi, Urdu, Filipino, Persian, Czech, Greek, Swedish, Hebrew, Danish, Finnish, Norwegian, Icelandic, Bengali, Punjabi, Javanese, Marathi, Swahili, Ukrainian, Gujarati, Kannada, Azerbaijani, Malayalam, Cebuano, Romanian, Hungarian, Bulgarian, Belarusian, Catalan, Tamil, Croatian, Bosnian, Slovak, Galician, Kyrgyz, Macedonian, Slovenian, Latvian, Estonian, and Asturian; compared with the top60 list, Afrikaans is excluded because the Fleurs S2TT test set does not cover this language.

MIR-1K: Transcription is converted into Simplified Chinese.

In Table 5, we compare Qwen3.5-Omni with Gemini-3.1 Pro in terms of audio-to-text performance. Compared to Gemini-3.1 Pro, Qwen3.5-Omni exhibits superior performance on MMAU, MMSU, RUL-MuchoMusic, and SongFormBench, while achieving comparable results on MMAR, demonstrating its strong comprehension capabilities across multiple audio domains. Regarding end-to-end speech dialogue, Qwen3.5-Omni significantly outperforms Gemini-3.1 Pro on VoiceBench and matches its performance on other benchmarks, further validating Qwen3.5-Omni’s robust capabilities in end-to-end voice interaction. For S2TT and ASR, Qwen3.5-Omni consistently outperforms Gemini-3.1 Pro, underscoring its superior translation and speech recognition performance across diverse languages, dialects, and domains.

### 5.1.3 Performance of Vision $\to$ Text

To comprehensively evaluate vision-to-text capabilities, we compare Qwen3.5-Omni-Flash and Qwen3.5-Omni-Plus with Qwen3.5-Plus-Instruct. As shown in Table 6, Qwen3.5-Omni-Plus achieves performance comparable to that of Qwen3.5-Plus-Instruct, while demonstrating stronger results on video understanding tasks involving both short and long videos. These findings highlight the strong dynamic visual perception ability of our model in real-world scenarios and suggest the effectiveness of joint video-audio training paradigms. Furthermore, we posit that audio-visual streams constitute the most naturalistic representation of real-world phenomena, wherein visual and auditory modalities are intrinsically coupled rather than independently processed.

<table>
<caption>Table 6: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Qwen3.5-Plus-Instruct. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Qwen3.5-Plus-Instruct. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Plus-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Qwen3.5-Plus-Instruct. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Flash</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Qwen3.5-Plus-Instruct. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Plus</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>STEM and Puzzle</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MMMU</td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;">80.1</td>
</tr>
<tr>
<td style="text-align: left;">MMMU-Pro</td>
<td style="text-align: center;">73.8</td>
<td style="text-align: center;">68.2</td>
<td style="text-align: center;">73.9</td>
</tr>
<tr>
<td style="text-align: left;">MathVision</td>
<td style="text-align: center;">73.6</td>
<td style="text-align: center;">65.4</td>
<td style="text-align: center;">73.0</td>
</tr>
<tr>
<td style="text-align: left;">Mathvista (mini)</td>
<td style="text-align: center;">86.9</td>
<td style="text-align: center;">82.9</td>
<td style="text-align: center;">86.1</td>
</tr>
<tr>
<td style="text-align: left;">DynaMath</td>
<td style="text-align: center;">84.2</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">83.8</td>
</tr>
<tr>
<td style="text-align: left;">ZEROBench</td>
<td style="text-align: center;">6</td>
<td style="text-align: center;">1</td>
<td style="text-align: center;">5</td>
</tr>
<tr>
<td style="text-align: left;">ZEROBench_sub</td>
<td style="text-align: center;">31.1</td>
<td style="text-align: center;">26.0</td>
<td style="text-align: center;">34.4</td>
</tr>
<tr>
<td style="text-align: left;"><em>General VQA</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">RealWorldQA</td>
<td style="text-align: center;">79.1</td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;">84.1</td>
</tr>
<tr>
<td style="text-align: left;">MMStar</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">75.7</td>
<td style="text-align: center;">79.4</td>
</tr>
<tr>
<td style="text-align: left;">MMBench<sub>EN-DEV-v1.1</sub></td>
<td style="text-align: center;">93.8</td>
<td style="text-align: center;">88.8</td>
<td style="text-align: center;">92.8</td>
</tr>
<tr>
<td style="text-align: left;">SimpleVQA</td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;">54.4</td>
<td style="text-align: center;">65.3</td>
</tr>
<tr>
<td style="text-align: left;"><em>Text Recognition and Document Understanding</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">CharXiv (RQ)</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">72.5</td>
</tr>
<tr>
<td style="text-align: left;">CC-OCR</td>
<td style="text-align: center;">83.0</td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;">83.4</td>
</tr>
<tr>
<td style="text-align: left;">AI2D_TEST</td>
<td style="text-align: center;">92.1</td>
<td style="text-align: center;">89.0</td>
<td style="text-align: center;">91.2</td>
</tr>
<tr>
<td style="text-align: left;">MMLongBench-Doc</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">53.6</td>
<td style="text-align: center;">57.5</td>
</tr>
<tr>
<td style="text-align: left;">OCRBench</td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;">89.1</td>
<td style="text-align: center;">91.3</td>
</tr>
<tr>
<td style="text-align: left;"><em>Spatial Intelligence</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">ERQA</td>
<td style="text-align: center;">53.8</td>
<td style="text-align: center;">50.0</td>
<td style="text-align: center;">54.8</td>
</tr>
<tr>
<td style="text-align: left;">CountBench</td>
<td style="text-align: center;">95.1</td>
<td style="text-align: center;">88.2</td>
<td style="text-align: center;">95.1</td>
</tr>
<tr>
<td style="text-align: left;">RefCOCO(avg)</td>
<td style="text-align: center;">95.2</td>
<td style="text-align: center;">92.6</td>
<td style="text-align: center;">95.0</td>
</tr>
<tr>
<td style="text-align: left;">ODInW13</td>
<td style="text-align: center;">50.3</td>
<td style="text-align: center;">46.8</td>
<td style="text-align: center;">49.5</td>
</tr>
<tr>
<td style="text-align: left;">EmbSpatialBench</td>
<td style="text-align: center;">83.4</td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">85.4</td>
</tr>
<tr>
<td style="text-align: left;"><em>Video Understanding</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">VideoMME<sub>(w/o sub.)</sub></td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">77.0</td>
<td style="text-align: center;">81.9</td>
</tr>
<tr>
<td style="text-align: left;">MLVU<sub>(M-Avg)</sub></td>
<td style="text-align: center;">85.1</td>
<td style="text-align: center;">81.9</td>
<td style="text-align: center;">86.8</td>
</tr>
<tr>
<td style="text-align: left;">MVBench</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">79.0</td>
</tr>
<tr>
<td style="text-align: left;">LVBench</td>
<td style="text-align: center;">68.6</td>
<td style="text-align: center;">65.7</td>
<td style="text-align: center;">71.2</td>
</tr>
<tr>
<td style="text-align: left;">MMVU</td>
<td style="text-align: center;">67.1</td>
<td style="text-align: center;">62.7</td>
<td style="text-align: center;">67.5</td>
</tr>
<tr>
<td style="text-align: left;">MME-VideoOCR</td>
<td style="text-align: center;">74.2</td>
<td style="text-align: center;">70.5</td>
<td style="text-align: center;">77.0</td>
</tr>
<tr>
<td style="text-align: left;"><em>Medical VQA</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">SLAKE</td>
<td style="text-align: center;">82.8</td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;">84.7</td>
</tr>
<tr>
<td style="text-align: left;">PMC-VQA</td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">58.7</td>
<td style="text-align: center;">62.7</td>
</tr>
<tr>
<td style="text-align: left;">MedXpertQA-MM</td>
<td style="text-align: center;">55.3</td>
<td style="text-align: center;">44.8</td>
<td style="text-align: center;">54.7</td>
</tr>
</tbody>
</table>

### 5.1.4 Performance of Audio-Visual Video$\to$Text

We compare Qwen3.5-Omni and Gemini-3.1 Pro across a diverse range of audio-visual tasks, as shown in Table 7. For general understanding, Qwen3.5-Omni achieves state-of-the-art performance on DailyOmni and obtains comparable results on AVUT. Our model also surpasses Gemini-3.1-Pro by a substantial margin on Qualcomm IVD, demonstrating its effectiveness in real-world audio-visual interactive scenarios. Moreover, our model shows strong performance on captioning tasks. It can provide detailed audio, visual, and audio-visual captions. In this version, we also enhance the model’s tool-use capability, achieving 57.2% on OmniGAIA.

<table>
<caption>Table 7: <strong>Audio-Visual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Gemini-3.1-Pro. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Audio-Visual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Gemini-3.1-Pro. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3.1 Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Audio-Visual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Gemini-3.1-Pro. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Flash</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Audio-Visual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3.5-Omni and Gemini-3.1-Pro. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Plus</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>Text Query QA</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">DailyOmni</td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">81.8</td>
<td style="text-align: center;"><strong>84.6</strong></td>
</tr>
<tr>
<td style="text-align: left;">WorldSense</td>
<td style="text-align: center;"><strong>65.5</strong></td>
<td style="text-align: center;">57.9</td>
<td style="text-align: center;">62.8</td>
</tr>
<tr>
<td style="text-align: left;">AVUT</td>
<td style="text-align: center;"><strong>85.6</strong></td>
<td style="text-align: center;">81.4</td>
<td style="text-align: center;">85.0</td>
</tr>
<tr>
<td style="text-align: left;">AV-SpeakerBench</td>
<td style="text-align: center;"><strong>75.1</strong></td>
<td style="text-align: center;">65.2</td>
<td style="text-align: center;">71.3</td>
</tr>
<tr>
<td style="text-align: left;">VideoMME<sub>w/ audio</sub></td>
<td style="text-align: center;"><strong>89.0</strong></td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;">83.7</td>
</tr>
<tr>
<td style="text-align: left;"><em>Audio Query QA</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Qualcomm IVD</td>
<td style="text-align: center;">66.2</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;"><strong>68.5</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Caption</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Omni-Cloze</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">63.0</td>
<td style="text-align: center;"><strong>64.8</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Agent (Tool Use)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">OmniGAIA</td>
<td style="text-align: center;"><strong>68.9</strong></td>
<td style="text-align: center;">33.9</td>
<td style="text-align: center;">57.2</td>
</tr>
</tbody>
</table>

VideoMME is evaluated with `use_audio_in_video=True`.

OmniGAIA is evaluated without a thinking prompt and without `<answer>` formatting. All results are evaluated using DeepSeek-V3.2-Thinking as the judge.

## 5.2 Evaluation of X$\to$Speech

In this section, we evaluate the speech generation capability of Qwen3.5-Omni. Our evaluation mainly focuses on speech generation conditioned on text and prompt speech, following a zero-shot text-to-speech (TTS) setting. We study the model from four perspectives:

- **Zero-Shot Speech Generation**: We evaluate content consistency, measured by WER, on SEED \[89\].

- **Multilingual Speech Generation**: We evaluate both content consistency and speaker similarity in zero-shot multilingual speech generation on the TTS multilingual test set \[61\] and an internal multilingual test set built on FLEURS \[1\].

- **Cross-Lingual Speech Generation**: We evaluate content consistency in zero-shot cross-lingual speech generation on CV3-Eval \[24\].

- **Custom-Voice Speech Generation**: We evaluate the stability of our speaker fine-tuned model on the TTS multilingual test set \[61\] and our internal multilingual test set.

### 5.2.1 Evaluation of Zero-Shot Speech Generation

We compare Qwen3.5-Omni with state-of-the-art zero-shot TTS systems. As shown in Table 8, Qwen3.5-Omni achieves highly competitive performance on the SEED-TTS benchmark, demonstrating strong content fidelity in zero-shot speech generation. These results reflect the effectiveness of our pretraining and continual pretraining pipeline in building robust speech generation and context modeling capabilities. Moreover, after RLHF optimization, Qwen3.5-Omni further improves generation stability and naturalness, achieving the best performance on the *test-en* split with a WER of 1.26.

<table>
<caption>Table 8: <strong>Zero-shot speech generation on the SEED-TTS test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>), where lower is better. The best results are highlighted in bold.</caption>
<thead>
<tr>
<th style="text-align: center;"><strong>Datasets</strong></th>
<th style="text-align: left;"><strong>Model</strong></th>
<th style="text-align: left;"><strong>Performance</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><em>Content Consistency</em></td>
<td style="text-align: left;"></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Zero-shot speech generation on the SEED-TTS test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>), where lower is better. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>SEED</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>test-zh</em> | <em>test-en</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Seed-TTS<sub>ICL</sub> [89]</td>
<td style="text-align: left;">1.11 | 2.24</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Seed-TTS<sub>RL</sub> [89]</td>
<td style="text-align: left;">1.00 | 1.94</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MaskGCT [55]</td>
<td style="text-align: left;">2.27 | 2.62</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">E2 TTS [28]</td>
<td style="text-align: left;">1.97 | 2.19</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">F5-TTS [31]</td>
<td style="text-align: left;">1.56 | 1.83</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Spark TTS [92]</td>
<td style="text-align: left;">1.20 | 1.98</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CosyVoice 2 [23]</td>
<td style="text-align: left;">1.45 | 2.57</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CosyVoice 3 [24]</td>
<td style="text-align: left;"><strong>0.71</strong> | 1.45</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MiniMax-Speech [61]</td>
<td style="text-align: left;">0.83 | 1.65</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MiMo-Audio-7B-Instruct [59]</td>
<td style="text-align: left;">1.96 | 5.37</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-Omni-7B [79]</td>
<td style="text-align: left;">1.42 | 2.33</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3-Omni-30B-A3B [83]</td>
<td style="text-align: left;">1.07 | 1.39</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3.5-Omni-Plus</td>
<td style="text-align: left;">0.99 | <strong>1.26</strong></td>
</tr>
</tbody>
</table>

### 5.2.2 Evaluation of Multilingual Speech Generation

Qwen3.5-Omni supports speech generation in 29 languages. We compare its multilingual speech generation performance with two strong commercial systems, MiniMax-Speech and ElevenLabs. For the internal multilingual test set, we use GPT-4o-transcribe-2025-03-20 for automatic speech recognition.

As shown in Table 9 and Table 10, Qwen3.5-Omni achieves the lowest WER in 22 out of 29 evaluated languages on the multilingual test sets, outperforming the comparison systems by a clear margin in most cases. On the remaining languages, Qwen3.5-Omni remains competitive with state-of-the-art systems. In addition to content consistency, Qwen3.5-Omni also shows strong voice cloning fidelity. It obtains the highest speaker similarity scores in the majority of evaluated languages and consistently outperforms both MiniMax-Speech and ElevenLabs overall. These results suggest that Qwen3.5-Omni effectively preserves speaker characteristics, such as timbre and prosodic style, while maintaining robust multilingual speech generation quality.

Furthermore, in Table 10, we report results on our internal multilingual test set, covering an additional 9 languages. Qwen3.5-Omni continues to achieve strong performance across all evaluated languages, indicating that its multilingual speech generation ability generalizes well beyond the public benchmark languages.

<table>
<caption>Table 9: <strong>Multilingual speech generation on the TTS multilingual test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) for content consistency and cosine similarity (SIM, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) for speaker similarity. The best results are highlighted in bold.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Language</strong></th>
<th style="text-align: center;"><strong>Content Consistency</strong></th>
<th style="text-align: center;"><strong>Speaker Similarity</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-7</span></td>
<td style="text-align: center;"><table>
<caption>Table 9: <strong>Multilingual speech generation on the TTS multilingual test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) for content consistency and cosine similarity (SIM, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) for speaker similarity. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><strong>MiniMax</strong></td>
<td style="text-align: center;"><strong>ElevenLabs</strong></td>
<td style="text-align: center;"><table>
<caption>Table 9: <strong>Multilingual speech generation on the TTS multilingual test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) for content consistency and cosine similarity (SIM, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) for speaker similarity. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><strong>MiniMax</strong></td>
<td style="text-align: center;"><strong>ElevenLabs</strong></td>
</tr>
<tr>
<td style="text-align: left;">Chinese</td>
<td style="text-align: center;"><strong>0.695</strong></td>
<td style="text-align: center;">2.252</td>
<td style="text-align: center;">16.026</td>
<td style="text-align: center;"><strong>0.800</strong></td>
<td style="text-align: center;">0.780</td>
<td style="text-align: center;">0.677</td>
</tr>
<tr>
<td style="text-align: left;">English</td>
<td style="text-align: center;"><strong>0.631</strong></td>
<td style="text-align: center;">2.164</td>
<td style="text-align: center;">0.756</td>
<td style="text-align: center;"><strong>0.833</strong></td>
<td style="text-align: center;">0.756</td>
<td style="text-align: center;">0.613</td>
</tr>
<tr>
<td style="text-align: left;">German</td>
<td style="text-align: center;"><strong>0.447</strong></td>
<td style="text-align: center;">1.906</td>
<td style="text-align: center;">0.572</td>
<td style="text-align: center;"><strong>0.757</strong></td>
<td style="text-align: center;">0.733</td>
<td style="text-align: center;">0.614</td>
</tr>
<tr>
<td style="text-align: left;">Italian</td>
<td style="text-align: center;"><strong>0.503</strong></td>
<td style="text-align: center;">1.543</td>
<td style="text-align: center;">1.743</td>
<td style="text-align: center;"><strong>0.785</strong></td>
<td style="text-align: center;">0.699</td>
<td style="text-align: center;">0.679</td>
</tr>
<tr>
<td style="text-align: left;">Portuguese</td>
<td style="text-align: center;"><strong>1.221</strong></td>
<td style="text-align: center;">1.877</td>
<td style="text-align: center;">1.331</td>
<td style="text-align: center;">0.792</td>
<td style="text-align: center;"><strong>0.805</strong></td>
<td style="text-align: center;">0.711</td>
</tr>
<tr>
<td style="text-align: left;">Spanish</td>
<td style="text-align: center;"><strong>0.862</strong></td>
<td style="text-align: center;">1.029</td>
<td style="text-align: center;">1.084</td>
<td style="text-align: center;"><strong>0.797</strong></td>
<td style="text-align: center;">0.762</td>
<td style="text-align: center;">0.615</td>
</tr>
<tr>
<td style="text-align: left;">Japanese</td>
<td style="text-align: center;"><strong>3.479</strong></td>
<td style="text-align: center;">3.519</td>
<td style="text-align: center;">10.046</td>
<td style="text-align: center;"><strong>0.788</strong></td>
<td style="text-align: center;">0.776</td>
<td style="text-align: center;">0.738</td>
</tr>
<tr>
<td style="text-align: left;">Korean</td>
<td style="text-align: center;"><strong>1.458</strong></td>
<td style="text-align: center;">1.747</td>
<td style="text-align: center;">1.865</td>
<td style="text-align: center;">0.747</td>
<td style="text-align: center;"><strong>0.776</strong></td>
<td style="text-align: center;">0.700</td>
</tr>
<tr>
<td style="text-align: left;">French</td>
<td style="text-align: center;"><strong>2.430</strong></td>
<td style="text-align: center;">4.099</td>
<td style="text-align: center;">5.216</td>
<td style="text-align: center;"><strong>0.730</strong></td>
<td style="text-align: center;">0.628</td>
<td style="text-align: center;">0.535</td>
</tr>
<tr>
<td style="text-align: left;">Russian</td>
<td style="text-align: center;"><strong>3.182</strong></td>
<td style="text-align: center;">4.281</td>
<td style="text-align: center;">3.878</td>
<td style="text-align: center;"><strong>0.790</strong></td>
<td style="text-align: center;">0.761</td>
<td style="text-align: center;">0.676</td>
</tr>
<tr>
<td style="text-align: left;">Thai</td>
<td style="text-align: center;"><strong>2.170</strong></td>
<td style="text-align: center;">2.701</td>
<td style="text-align: center;">73.936</td>
<td style="text-align: center;">0.788</td>
<td style="text-align: center;"><strong>0.800</strong></td>
<td style="text-align: center;">0.588</td>
</tr>
<tr>
<td style="text-align: left;">Indonesian</td>
<td style="text-align: center;"><strong>0.823</strong></td>
<td style="text-align: center;">1.237</td>
<td style="text-align: center;">1.059</td>
<td style="text-align: center;"><strong>0.780</strong></td>
<td style="text-align: center;">0.729</td>
<td style="text-align: center;">0.660</td>
</tr>
<tr>
<td style="text-align: left;">Arabic</td>
<td style="text-align: center;">2.602</td>
<td style="text-align: center;"><strong>1.665</strong></td>
<td style="text-align: center;">1.666</td>
<td style="text-align: center;"><strong>0.745</strong></td>
<td style="text-align: center;">0.736</td>
<td style="text-align: center;">0.706</td>
</tr>
<tr>
<td style="text-align: left;">Vietnamese</td>
<td style="text-align: center;">1.143</td>
<td style="text-align: center;"><strong>0.880</strong></td>
<td style="text-align: center;">73.415</td>
<td style="text-align: center;"><strong>0.767</strong></td>
<td style="text-align: center;">0.743</td>
<td style="text-align: center;">0.369</td>
</tr>
<tr>
<td style="text-align: left;">Turkish</td>
<td style="text-align: center;">0.938</td>
<td style="text-align: center;">1.520</td>
<td style="text-align: center;"><strong>0.699</strong></td>
<td style="text-align: center;">0.747</td>
<td style="text-align: center;"><strong>0.779</strong></td>
<td style="text-align: center;">0.596</td>
</tr>
<tr>
<td style="text-align: left;">Finnish</td>
<td style="text-align: center;"><strong>2.784</strong></td>
<td style="text-align: center;">4.666</td>
<td style="text-align: center;">2.964</td>
<td style="text-align: center;"><strong>0.859</strong></td>
<td style="text-align: center;">0.835</td>
<td style="text-align: center;">0.759</td>
</tr>
<tr>
<td style="text-align: left;">Polish</td>
<td style="text-align: center;">1.427</td>
<td style="text-align: center;">1.415</td>
<td style="text-align: center;"><strong>0.766</strong></td>
<td style="text-align: center;"><strong>0.839</strong></td>
<td style="text-align: center;">0.802</td>
<td style="text-align: center;">0.729</td>
</tr>
<tr>
<td style="text-align: left;">Hindi</td>
<td style="text-align: center;">6.444</td>
<td style="text-align: center;">6.962</td>
<td style="text-align: center;"><strong>5.827</strong></td>
<td style="text-align: center;">0.797</td>
<td style="text-align: center;"><strong>0.818</strong></td>
<td style="text-align: center;">0.730</td>
</tr>
<tr>
<td style="text-align: left;">Dutch</td>
<td style="text-align: center;">1.238</td>
<td style="text-align: center;">1.143</td>
<td style="text-align: center;"><strong>0.803</strong></td>
<td style="text-align: center;"><strong>0.762</strong></td>
<td style="text-align: center;">0.738</td>
<td style="text-align: center;">0.680</td>
</tr>
<tr>
<td style="text-align: left;">Czech</td>
<td style="text-align: center;">2.929</td>
<td style="text-align: center;">3.875</td>
<td style="text-align: center;"><strong>2.108</strong></td>
<td style="text-align: center;"><strong>0.802</strong></td>
<td style="text-align: center;">0.796</td>
<td style="text-align: center;">0.685</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 10: <strong>Multilingual speech generation on the internal multilingual test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) for content consistency and cosine similarity (SIM, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) for speaker similarity. The best results are highlighted in bold.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Language</strong></th>
<th style="text-align: center;"><strong>Content Consistency</strong></th>
<th style="text-align: center;"><strong>Speaker Similarity</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;"><table>
<caption>Table 10: <strong>Multilingual speech generation on the internal multilingual test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) for content consistency and cosine similarity (SIM, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) for speaker similarity. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><strong>Ground Truth</strong></td>
<td style="text-align: center;"><table>
<caption>Table 10: <strong>Multilingual speech generation on the internal multilingual test set.</strong> Performance is measured by Word Error Rate (WER, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↓</mo><annotation encoding="application/x-tex">\downarrow</annotation></semantics></math>) for content consistency and cosine similarity (SIM, <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>↑</mo><annotation encoding="application/x-tex">\uparrow</annotation></semantics></math>) for speaker similarity. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><strong>Ground Truth</strong></td>
</tr>
<tr>
<td style="text-align: left;">Urdu</td>
<td style="text-align: center;"><strong>14.819</strong></td>
<td style="text-align: center;">17.822</td>
<td style="text-align: center;">0.775</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Tagalog</td>
<td style="text-align: center;"><strong>5.193</strong></td>
<td style="text-align: center;">6.885</td>
<td style="text-align: center;">0.870</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Swedish</td>
<td style="text-align: center;"><strong>3.760</strong></td>
<td style="text-align: center;">4.813</td>
<td style="text-align: center;">0.822</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Danish</td>
<td style="text-align: center;"><strong>3.636</strong></td>
<td style="text-align: center;">6.403</td>
<td style="text-align: center;">0.775</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Hebrew</td>
<td style="text-align: center;"><strong>7.860</strong></td>
<td style="text-align: center;">16.178</td>
<td style="text-align: center;">0.760</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Icelandic</td>
<td style="text-align: center;"><strong>10.244</strong></td>
<td style="text-align: center;">11.451</td>
<td style="text-align: center;">0.764</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Malay</td>
<td style="text-align: center;"><strong>3.142</strong></td>
<td style="text-align: center;">4.628</td>
<td style="text-align: center;">0.794</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Norwegian</td>
<td style="text-align: center;"><strong>3.613</strong></td>
<td style="text-align: center;">4.442</td>
<td style="text-align: center;">0.825</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Persian</td>
<td style="text-align: center;"><strong>11.113</strong></td>
<td style="text-align: center;">14.469</td>
<td style="text-align: center;">0.800</td>
<td style="text-align: center;">-</td>
</tr>
</tbody>
</table>

### 5.2.3 Evaluation of Cross-Lingual Speech Generation

Beyond multilingual voice cloning, Qwen3.5-Omni also supports cross-lingual voice cloning, where the model is required to preserve speaker identity while generating speech in a different target language. We evaluate this capability on the Cross-Lingual benchmark and compare against the CosyVoice series as well as Qwen3-Omni-30B-A3B.

In Table 11, we report the mixed error rate (WER for English and CER for the other languages) across different source–target language pairs. Overall, Qwen3.5-Omni achieves the best performance in 10 out of 12 evaluated directions and sets a new state of the art on most English-, Japanese-, and Korean-targeted pairs. In particular, for *zh-to-ko*, Qwen3.5-Omni reduces the error rate from 14.4 to 4.03 compared with CosyVoice3, corresponding to an approximately 72% relative reduction. Qwen3.5-Omni also performs strongly on commonly used language pairs such as *zh-to-en* and *en-to-zh*, indicating better content consistency under cross-lingual generation. These results demonstrate that Qwen3.5-Omni generalizes effectively across language boundaries while preserving target linguistic accuracy.

| **Language** | **Qwen3.5-Omni-Plus** | **Qwen3-Omni-30B-A3B** | **CosyVoice3** | **CosyVoice2** |
|:---|:--:|:--:|:--:|:--:|
| English-to-Chinese | **4.86** | 5.37 | 5.09 | 13.5 |
| Japanese-to-Chinese | 3.55 | 3.32 | **3.05** | 48.1 |
| Korean-to-Chinese | **0.84** | 0.99 | 1.06 | 7.70 |
| Chinese-to-English | **2.18** | 2.76 | 2.98 | 6.47 |
| Japanese-to-English | **2.18** | 3.31 | 4.20 | 17.1 |
| Korean-to-English | **2.51** | 3.34 | 4.19 | 11.2 |
| Chinese-to-Japanese | **5.92** | 8.29 | 7.08 | 13.1 |
| English-to-Japanese | **5.12** | 7.53 | 6.80 | 14.9 |
| Korean-to-Japanese | **2.16** | 4.24 | 3.93 | 5.86 |
| Chinese-to-Korean | **4.03** | 5.13 | 14.4 | 24.8 |
| English-to-Korean | **3.72** | 4.96 | 5.87 | 21.9 |
| Japanese-to-Korean | **5.12** | 6.23 | 7.92 | 21.5 |

Table 11: **Cross-lingual speech generation on the Cross-Lingual benchmark.** Performance is measured by mixed error rate (WER for English and CER for the other languages, $\downarrow$). The best results are highlighted in bold.

### 5.2.4 Evaluation of Custom-Voice Speech Generation

We evaluate the custom-voice speech generation capability of Qwen3.5-Omni in multilingual settings. We compare Qwen3.5-Omni with several strong commercial systems accessed through their official APIs in March 2026, including ElevenLabs Multilingual v2 (9YHcvj6GT2YYXdXww), Gemini-2.5 Pro-Preview-TTS (Achernar), GPT-Audio-2025-08-28 (Alloy), and MiniMax-Speech-2.8-HD (English_expressive_narrator).

| **Language** | **Qwen3.5-Omni-Plus** | **ElevenLabs** | **Gemini-2.5 Pro** | **GPT-Audio** | **MiniMax** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Chinese | **0.785** | 3.801 | 1.890 | 0.829 | 0.786 |
| English | **0.839** | 1.126 | 0.953 | 1.050 | 1.429 |
| German | **0.182** | 0.500 | 0.509 | 0.558 | 1.581 |
| Italian | **0.458** | 0.513 | 0.991 | 0.769 | 1.063 |
| Portuguese | 1.581 | **1.109** | 2.050 | 1.506 | 1.240 |
| Spanish | 0.768 | **0.520** | 0.891 | 0.936 | 0.691 |
| Japanese | **3.306** | 11.685 | 4.420 | 4.317 | 4.254 |
| Korean | **1.309** | 3.981 | 4.110 | 3.999 | 3.635 |
| French | 2.724 | **2.574** | 3.284 | 2.809 | 3.439 |
| Russian | 4.723 | 4.324 | 3.858 | 4.346 | 3.529 |
| Thai | **1.653** | 114.813 | 2.539 | 4.430 | 1.811 |
| Indonesian | 1.596 | 6.094 | **1.498** | 2.362 | 1.585 |
| Arabic | **3.183** | 5.400 | 5.525 | 5.326 | 3.309 |
| Vietnamese | 1.320 | 82.849 | 1.699 | 1.854 | **1.058** |
| Turkish | 1.309 | **0.551** | 2.237 | 1.389 | 0.652 |
| Finnish | 4.039 | **2.522** | 5.331 | 3.270 | 2.939 |
| Polish | 1.462 | **0.733** | 1.622 | 1.737 | 0.833 |
| Hindi | 6.776 | 6.388 | 6.596 | 7.191 | **6.146** |
| Dutch | 1.135 | 1.005 | **0.973** | 1.561 | 1.406 |
| Czech | 3.769 | 1.916 | 3.380 | 2.859 | **1.766** |
| Urdu | 14.916 | 12.970 | 14.141 | **13.362** | 24.151 |
| Tagalog | **5.090** | 5.473 | 6.784 | 5.352 | 5.674 |
| Swedish | 3.588 | 3.132 | 3.196 | 2.898 | **2.833** |
| Danish | 7.183 | **2.604** | 3.876 | 3.846 | 4.951 |
| Hebrew | 7.680 | 102.018 | **4.459** | 5.328 | 8.161 |
| Icelandic | 10.322 | 25.110 | **6.348** | 9.648 | 33.431 |
| Malay | 3.738 | 6.448 | 3.731 | **3.406** | 3.955 |
| Norwegian | 5.576 | 7.351 | 4.304 | **3.400** | 9.492 |
| Persian | **12.140** | 20.564 | 12.620 | 13.202 | 12.722 |

Table 12: **Custom-voice multilingual speech generation on the multilingual test set.** Performance is measured by Word Error Rate (WER, $\downarrow$). The best results are highlighted in bold.

As shown in Table 12, although Qwen3.5-Omni is fine-tuned only on monolingual data, it demonstrates strong cross-lingual generalization in custom-voice speech generation. The model is able to transfer the target speaker characteristics to all 29 evaluated languages while maintaining stable generation quality. Overall, Qwen3.5-Omni achieves the best WER in 10 languages and remains competitive in many others. In particular, it shows clear advantages in several challenging languages, including Japanese (3.306) and Korean (1.309), indicating strong intelligibility under cross-lingual voice transfer. These results suggest that Qwen3.5-Omni can generate custom-voice speech with robust linguistic fidelity across a wide range of languages.

# 6 Conclusion

In this work, we present Qwen3.5-Omni, a fully omnimodal large language model that unifies understanding, reasoning, generation, and action across text, images, audio, and audio-visual inputs. Built on the Thinker–Talker framework, Qwen3.5-Omni introduces efficient Hybrid-Attention MoE architectures, 256k long-context modeling, improved streaming speech generation with multi-codebook codec prediction and ARIA, and substantially expanded multilingual speech support. These advances enable three key capabilities: controllable audio-visual captioning, comprehensive real-time interaction, and native omnimodal agentic behavior through autonomous tool use and audio-visual code generation. Empirically, Qwen3.5-Omni achieves state-of-the-art or highly competitive performance across a broad range of audio and audio-visual benchmarks, while maintaining the strong text and vision capabilities of same-scale Qwen models. These results suggest that scaling native omnimodal training can produce unified systems that not only perceive and reason across modalities, but also interact and act in real time. We hope Qwen3.5-Omni provides a strong foundation for future research on general-purpose omnimodal agents.

## References

[1] Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. , pages 798–805, 2022.

[2] Binbin Zhang, Hang Lv, Pengcheng Guo, Qijie Shao, Chao Yang, Lei Xie, Xin Xu, Hui Bu, Xiaoyu Chen, Chenchen Zeng, Di Wu, and Zhendong Peng. A 10000+ hours multi-domain mandarin corpus for speech recognition. In *IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP 2022, Virtual and Singapore, 23-27 May 2022*, pages 6182–6186. IEEE, 2022.

[3] Yu Wang, Xinsheng Wang, Pengcheng Zhu, Jie Wu, Hanzhao Li, Heyang Xue, Yongmao Zhang, Lei Xie, and Mengxiao Bi. Opencpop: A high-quality open source chinese popular song corpus for singing voice synthesis. In Hanseok Ko and John H. L. Hansen, editors, *23rd Annual Conference of the International Speech Communication Association, Interspeech 2022, Incheon, Korea, September 18-22, 2022*, pages 4242–4246. ISCA, 2022.

[4] Rosana Ardila, Megan Branson, Kelly Davis, Michael Kohler, Josh Meyer, Michael Henretty, Reuben Morais, Lindsay Saunders, Francis M. Tyers, and Gregor Weber. Common voice: A massively-multilingual speech corpus. In Nicoletta Calzolari, Frédéric Béchet, Philippe Blache, Khalid Choukri, Christopher Cieri, Thierry Declerck, Sara Goggi, Hitoshi Isahara, Bente Maegaard, Joseph Mariani, Hélène Mazo, Asunción Moreno, Jan Odijk, and Stelios Piperidis, editors, *Proceedings of The 12th Language Resources and Evaluation Conference, LREC 2020, Marseille, France, May 11-16, 2020*, pages 4218–4222. European Language Resources Association, 2020.

[5] Zhiyuan Tang, Dong Wang, Yanguang Xu, Jianwei Sun, Xiaoning Lei, Shuaijiang Zhao, Cheng Wen, Xingjun Tan, Chuandong Xie, Shuran Zhou, Rui Yan, Chenjia Lv, Yang Han, Wei Zou, and Xiangang Li. Kespeech: An open source speech dataset of mandarin and its eight subdialects. In Joaquin Vanschoren and Sai-Kit Yeung, editors, *Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks 1, NeurIPS Datasets and Benchmarks 2021, December 2021, virtual*, 2021.

[6] Chao-Ling Hsu and Jyh-Shing Roger Jang. On the improvement of singing voice separation for monaural recordings using the MIR-1K dataset. , 18(2):310–319, 2010.

[7] Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. Librispeech: An ASR corpus based on public domain audio books. In *2015 IEEE International Conference on Acoustics, Speech and Signal Processing, ICASSP 2015, South Brisbane, Queensland, Australia, April 19-24, 2015*. IEEE, 2015.

[8] Yuliang Liu, Zhang Li, Mingxin Huang, Biao Yang, Wenwen Yu, Chunyuan Li, Xu-Cheng Yin, Cheng-Lin Liu, Lianwen Jin, and Xiang Bai. Ocrbench: on the hidden mystery of ocr in large multimodal models. , 67(12), December 2024.

[9] Artificial Analysis Team. Artificial analysis long context reasoning benchmark (lcr). Artificial Analysis, Inc., 2025. Dataset.

[10] Le Thien Phuc Nguyen, Zhuoran Yu, Samuel Low Yu Hang, Subin An, Jeongik Lee, Yohan Ban, SeungEun Chung, Thanh-Huy Nguyen, JuWan Maeng, Soochahn Lee, et al. See, hear, and understand: Benchmarking audiovisual human speech understanding in multimodal large language models. , 2025.

[11] Yudong Yang, Jimin Zhuang, Guangzhi Sun, Changli Tang, Yixuan Li, Peihan Li, Yifan Jiang, Wei Li, Zejun Ma, and Chao Zhang. Audio-centric video understanding benchmark without text shortcut. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, pages 6580–6598, 2025.

[12] Victor Barres, Honghua Dong, Soham Ray, Xujie Si, and Karthik Narasimhan. $\tau^2$-bench: Evaluating conversational agents in a dual-control environment, 2025.

[13] Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. Berkeley function calling leaderboard. <https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html>, 2024.

[14] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. , 2023.

[15] Zhibo Yang, Jun Tang, Zhaohai Li, Pengfei Wang, Jianqiang Wan, Humen Zhong, Xuejing Liu, Mingkun Yang, Peng Wang, Shuai Bai, LianWen Jin, and Junyang Lin. A comprehensive and challenging OCR benchmark for evaluating large multimodal models in literacy. , abs/2412.02210, 2024.

[16] Yuzhen Huang, Yuzhuo Bai, Zhihao Zhu, Junlei Zhang, Jinghan Zhang, Tangjun Su, Junteng Liu, Chuancheng Lv, Yikai Zhang, Jiayi Lei, Yao Fu, Maosong Sun, and Junxian He. : A multi-level multi-discipline chinese evaluation suite for foundation models. In *NeurIPS*, 2023.

[17] OpenAI. , 2022.

[18] Yiming Chen, Xianghu Yue, Chen Zhang, Xiaoxue Gao, Robby T Tan, and Haizhou Li. Voicebench: Benchmarking llm-based voice assistants. , 2024.

[19] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? , 2024.

[20] Anthropic. Introducing Claude, 2023.

[21] Anthropic. Claude 2. Technical report, Anthropic, 2023.

[22] Anthropic. The Claude 3 model family: Opus, Sonnet, Haiku. Technical report, Anthropic, AI, 2024.

[23] Zhihao Du, Yuxuan Wang, Qian Chen, Xian Shi, Xiang Lv, Tianyu Zhao, Zhifu Gao, Yexin Yang, Changfeng Gao, Hui Wang, et al. Cosyvoice 2: Scalable streaming speech synthesis with large language models. , 2024.

[24] Zhihao Du, Changfeng Gao, Yuxuan Wang, Fan Yu, Tianyu Zhao, Hao Wang, Xiang Lv, Hui Wang, Chongjia Ni, Xian Shi, Keyu An, Guanrou Yang, Yabin Li, Yanni Chen, Zhifu Gao, Qian Chen, Yue Gu, Mengzhe Chen, Yafeng Chen, Shiliang Zhang, Wen Wang, and Jieping Ye. Cosyvoice 3: Towards in-the-wild speech generation via scaling-up and post-training. , abs/2505.17589, 2025.

[25] Roni Paiss, Ariel Ephrat, Omer Tov, Shiran Zada, Inbar Mosseri, Michal Irani, and Tali Dekel. Teaching CLIP to count to ten. In *IEEE/CVF International Conference on Computer Vision, ICCV 2023, Paris, France, October 1-6, 2023*, pages 3147–3157. IEEE, 2023.

[26] Ziwei Zhou, Rui Wang, and Zuxuan Wu. Daily-omni: Towards audio-visual reasoning with temporal alignment across modalities. , abs/2505.17862, 2025.

[27] Chengke Zou, Xingang Guo, Rui Yang, Junyu Zhang, Bin Hu, and Huan Zhang. Dynamath: A dynamic visual benchmark for evaluating mathematical reasoning robustness of vision language models. In *ICLR*. OpenReview.net, 2025.

[28] Sefik Emre Eskimez, Xiaofei Wang, Manthan Thakker, Canrun Li, Chung-Hsien Tsai, Zhen Xiao, Hemin Yang, Zirun Zhu, Min Tang, Xu Tan, et al. E2 tts: Embarrassingly easy fully non-autoregressive zero-shot tts. In *2024 IEEE Spoken Language Technology Workshop (SLT)*, pages 682–689. IEEE, 2024.

[29] Mengfei Du, Binhao Wu, Zejun Li, Xuanjing Huang, and Zhongyu Wei. Embspatial-bench: Benchmarking spatial understanding for embodied tasks with large vision-language models. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar, editors, *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers), ACL 2024, Bangkok, Thailand, August 11-16, 2024*, pages 346–355. Association for Computational Linguistics, 2024.

[30] Gemini Robotics Team. Gemini robotics: Bringing AI into the physical world. , abs/2503.20020, 2025.

[31] Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu, and Xie Chen. F5-tts: A fairytaler that fakes fluent and faithful speech with flow matching. , 2024.

[32] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. , 2024.

[33] Gemini Team. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. Technical report, Google, 2024.

[34] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. , 2025.

[35] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. : A graduate-level Google-proof Q&A benchmark. , abs/2311.12022, 2023.

[36] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. In *NeurIPS*, 2020.

[37] OpenAI. technical report. , abs/2303.08774, 2023.

[38] OpenAI. Hello GPT-4o, 2024.

[39] Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, et al. Group sequence policy optimization. , 2025.

[40] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. Hallusionbench: An advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2024, Seattle, WA, USA, June 16-22, 2024*, pages 14375–14385. IEEE, 2024.

[41] Chunbo Hao, Ruibin Yuan, Jixun Yao, Qixin Deng, Xinyi Bai, Wei Xue, and Lei Xie. Songformer: Scaling music structure analysis with heterogeneous supervision, 2025.

[42] Mislav Balunović, Jasper Dekoninck, Ivo Petrov, Nikola Jovanović, and Martin Vechev. Matharena: Evaluating llms on uncontaminated math competitions, February 2025.

[43] Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, and Hannaneh Hajishirzi. Generalizing verifiable instruction following. , abs/2507.02833, 2025.

[44] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. , abs/2311.07911, 2023.

[45] Thang Luong, Dawsen Hwang, Hoang H. Nguyen, Golnaz Ghiasi, Yuri Chervonyi, Insuk Seo, Junsu Kim, Garrett Bingham, Jonathan Lee, Swaroop Mishra, Alex Zhai, Clara Huiyi Hu, Henryk Michalewski, Jimin Kim, Jeonghyun Ahn, Junhwi Bae, Xingyou Song, Trieu H. Trinh, Quoc V. Le, and Junehyuk Jung. Towards robust mathematical reasoning. In *Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing*, 2025.

[46] Changhao Jiang, Jiajun Sun, Yifei Cao, Jiabao Zhuang, Hui Li, Xiaoran Fan, Ming Zhang, Junjie Ye, Shihan Dou, Zhiheng Xi, et al. Speechrole: A large-scale dataset and benchmark for evaluating speech role-playing agents. , 2025.

[47] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *ECCV*, 2016.

[48] Kunchang Li, Yali Wang, Yinan He, Yizhuo Li, Yi Wang, Yi Liu, Zun Wang, Jilan Xu, Guo Chen, Ping Luo, et al. Mvbench: A comprehensive multi-modal video understanding benchmark. In *CVPR*, 2024.

[49] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. : Holistic and contamination free evaluation of large language models for code. , abs/2403.07974, 2024.

[50] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. , 2023.

[51] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, Arun Rao, Aston Zhang, Aurélien Rodriguez, Austen Gregerson, Ava Spataru, Baptiste Rozière, Bethany Biron, Binh Tang, Bobbie Chern, Charlotte Caucheteux, Chaya Nayak, Chloe Bi, Chris Marra, Chris McConnell, Christian Keller, Christophe Touret, Chunyang Wu, Corinne Wong, Cristian Canton Ferrer, Cyrus Nikolaidis, Damien Allonsius, Daniel Song, Danielle Pintz, Danny Livshits, David Esiobu, Dhruv Choudhary, Dhruv Mahajan, Diego Garcia-Olano, Diego Perino, Dieuwke Hupkes, Egor Lakomkin, Ehab AlBadawy, Elina Lobanova, Emily Dinan, Eric Michael Smith, Filip Radenovic, Frank Zhang, Gabriel Synnaeve, Gabrielle Lee, Georgia Lewis Anderson, Graeme Nail, Grégoire Mialon, Guan Pang, Guillem Cucurell, Hailey Nguyen, Hannah Korevaar, Hu Xu, Hugo Touvron, Iliyan Zarov, Imanol Arrieta Ibarra, Isabel M. Kloumann, Ishan Misra, Ivan Evtimov, Jade Copet, Jaewon Lee, Jan Geffert, Jana Vranes, Jason Park, Jay Mahadeokar, Jeet Shah, Jelmer van der Linde, Jennifer Billock, Jenny Hong, Jenya Lee, Jeremy Fu, Jianfeng Chi, Jianyu Huang, Jiawen Liu, Jie Wang, Jiecao Yu, Joanna Bitton, Joe Spisak, Jongsoo Park, Joseph Rocca, Joshua Johnstun, Joshua Saxe, Junteng Jia, Kalyan Vasuden Alwala, Kartikeya Upasani, Kate Plawiak, Ke Li, Kenneth Heafield, Kevin Stone, and et al. The Llama 3 herd of models. , abs/2407.21783, 2024.

[52] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. , 2023.

[53] Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei Hou, Yuxiao Dong, Jie Tang, and Juanzi Li. Longbench v2: Towards deeper understanding and reasoning on realistic long-context multitasks. In Wanxiang Che, Joyce Nabende, Ekaterina Shutova, and Mohammad Taher Pilehvar, editors, *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2025, Vienna, Austria, July 27 - August 1, 2025*, pages 3639–3664. Association for Computational Linguistics, 2025.

[54] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. Lvbench: An extreme long video understanding benchmark. , abs/2406.08035, 2024.

[55] Yuancheng Wang, Haoyue Zhan, Liwei Liu, Ruihong Zeng, Haotian Guo, Jiachen Zheng, Qiang Zhang, Xueyao Zhang, Shunsi Zhang, and Zhizheng Wu. Maskgct: Zero-shot text-to-speech with masked generative codec transformer. , 2024.

[56] Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. , 2024.

[57] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In *ICLR*, 2024.

[58] Yuxin Zuo, Shang Qu, Yifei Li, Zhang-Ren Chen, Xuekai Zhu, Ermo Hua, Kaiyan Zhang, Ning Ding, and Bowen Zhou. Medxpertqa: Benchmarking expert-level medical reasoning and understanding. In Aarti Singh, Maryam Fazel, Daniel Hsu, Simon Lacoste-Julien, Felix Berkenkamp, Tegan Maharaj, Kiri Wagstaff, and Jerry Zhu, editors, *ICML*, Proceedings of Machine Learning Research. PMLR / OpenReview.net, 2025.

[59] Xiaomi LLM-Core Team Dong Zhang, Gang Wang, Jinlong Xue, Kai Fang, Liang Zhao, Rui Ma, Shu-Qin Ren, Shuo Liu, Tao Guo, Weiji Zhuang, Xin Zhang, Xi-Na Song, Yihan Yan, Yongzhe He, Cici, Bowen Shen, Chengxuan Zhu, Chong Ma, Chun Chen, Heyu Chen, Jiawei Li, Lei Li, Menghang Zhu, Peidian Li, Qiying Wang, Sirui Deng, Weimin Xiong, Wen Huang, Wenyu Yang, Yilin Jiang, Yixin Yang, Yu-Shi Tian, Yue Ma, Yue Yu, Zihan Zhang, Zihao Yue, Bangjun Xiao, Bin Xia, Bofei Gao, Bowen Ye, Can Cai, Chang Liu, Chenhong He, Chunan Li, Dawei Zhu, Duo Zhang, Fengyuan Shi, Guoan Wang, Hailin Zhang, Hanglong Lv, Hanyu Li, Hao Tian, Hengxu Qu, Hong-Mei Xu, Houbin Zhang, Huaqiu Liu, Jiangshan Duo, Jia Zuo, Jianyu Wei, Jiebao Xiao, Jinhao Dong, Jun Shi, Junhao Hu, Kainan Bao, Kang Zhou, Linghao Zhang, Meng Chen, Nuo Chen, Peng Zhang, Qian Chen, Qiantong Wang, Rang Li, Shao yang Liu, Shengfan Wang, Shicheng Li, Shi liang Yu, Shijie Cao, Shimao Chen, Shuhao Gu, Weikun Wang, Wen-Juan Ma, Xia Deng, Xing Yong, Xing Zhang, Xu Wang, Yi-Hao Song, Yihao Zhao, Yingbo Zhao, Yizhao Gao, Yu Cheng, Yuanfang Tu, Yudong Wang, Zhaojun Huang, Zheng-Yu Tang, Zhenrui Lin, Zhichao Song, Zhi-Yue Xu, Zhixian Zheng, and Zi-Cheng Jiang. Mimo-audio: Audio language models are few-shot learners. , abs/2512.23808, 2025.

[60] Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. Minigpt-4: Enhancing vision-language understanding with advanced large language models. , 2023.

[61] Bowen Zhang, Congchao Guo, Geng Yang, Hang Yu, Haozhe Zhang, Heidi Lei, Jialong Mai, Junjie Yan, Kaiyue Yang, Mingqi Yang, Peikai Huang, Ruiyang Jin, Sitan Jiang, Weihua Cheng, Yawei Li, Yichen Xiao, Yiying Zhou, Yongmao Zhang, Yuan Lu, and Yucen He. Minimax-speech: Intrinsic zero-shot text-to-speech with a learnable speaker encoder. , abs/2505.07916, 2025.

[62] Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. benchmarking multi-task long video understanding. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 13691–13701. Computer Vision Foundation / IEEE, 2025.

[63] Ziyang Ma, Yinghao Ma, Yanqiao Zhu, Chen Yang, Yi-Wen Chao, Ruiyang Xu, Wenxi Chen, Yuanzhe Chen, Zhuo Chen, Jian Cong, Kai Li, Keliang Li, Siyou Li, Xinfeng Li, Xiquan Li, Zheng Lian, Yuzhe Liang, Minghao Liu, Zhikang Niu, Tianrui Wang, Yuping Wang, Yuxuan Wang, Yihao Wu, Guanrou Yang, Jianwei Yu, Ruibin Yuan, Zhisheng Zheng, Ziya Zhou, Haina Zhu, Wei Xue, Emmanouil Benetos, Kai Yu, Chng Eng Siong, and Xie Chen. A challenging benchmark for deep reasoning in speech, audio, music, and their mix. , abs/2505.13032, 2025.

[64] Yi-Fan Zhang, Huanyu Zhang, Haochen Tian, Chaoyou Fu, Shuangqing Zhang, Junfei Wu, Feng Li, Kun Wang, Qingsong Wen, Zhang Zhang, et al. Mme-realworld: Could your multimodal llm challenge high-resolution real-world scenarios that are difficult for humans? , 2024.

[65] Yubo Ma, Yuhang Zang, Liangyu Chen, Meiqi Chen, Yizhu Jiao, Xinze Li, Xinyuan Lu, Ziyu Liu, Yan Ma, Xiaoyi Dong, Pan Zhang, Liangming Pan, Yu-Gang Jiang, Jiaqi Wang, Yixin Cao, and Aixin Sun. benchmarking long-context document understanding with visualizations. In Amir Globersons, Lester Mackey, Danielle Belgrave, Angela Fan, Ulrich Paquet, Jakub M. Tomczak, and Cheng Zhang, editors, *Advances in Neural Information Processing Systems 38: Annual Conference on Neural Information Processing Systems 2024, NeurIPS 2024, Vancouver, BC, Canada, December 10 - 15, 2024*, 2024.

[66] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max Ku, Kai Wang, Alex Zhuang, Rongqi Fan, Xiang Yue, and Wenhu Chen. : A more robust and challenging multi-task language understanding benchmark. , abs/2406.01574, 2024.

[67] Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, Xiaotang Du, Mohammad Reza Ghasemi Madani, et al. Are we done with mmlu? , abs/2406.04127, 2024.

[68] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Ming Yin, Botao Yu, Ge Zhang, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. , 2024.

[69] Dingdong Wang, Jincenzi Wu, Junan Li, Dongchao Yang, Xueyuan Chen, Tianhua Zhang, and Helen Meng. A massive multi-task spoken language understanding and reasoning benchmark. , abs/2506.04779, 2025.

[70] Yilun Zhao, Haowei Zhang, Lujing Xie, Tongyan Hu, Guo Gan, Yitao Long, Zhiyuan Hu, Weiyuan Chen, Chuhan Li, Zhijian Xu, Chengye Wang, Ziyao Shangguan, Zhenwen Liang, Yixin Liu, Chen Zhao, and Arman Cohan. measuring expert-level multi-discipline video understanding. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pages 8475–8489. Computer Vision Foundation / IEEE, 2025.

[71] Liunian Harold Li, Pengchuan Zhang, Haotian Zhang, Jianwei Yang, Chunyuan Li, Yiwu Zhong, Lijuan Wang, Lu Yuan, Lei Zhang, Jenq-Neng Hwang, Kai-Wei Chang, and Jianfeng Gao. Grounded language-image pre-training. In *CVPR*, pages 10955–10965. IEEE, 2022.

[72] Ziyang Ma, Ruiyang Xu, Zhenghao Xing, Yunfei Chu, Yuxuan Wang, Jinzheng He, Jin Xu, Pheng-Ann Heng, Kai Yu, Junyang Lin, et al. Omni-captioner: Data pipeline, models, and benchmark for omni detailed perception. , 2025.

[73] Xiaoxi Li, Wenxiang Jiao, Jiarui Jin, Shijian Wang, Guanting Dong, Jiajie Jin, Hao Wang, Yinuo Wang, Ji-Rong Wen, Yuan Lu, et al. Omnigaia: Towards native omni-modal ai agents. , 2026.

[74] Xiaoman Zhang, Chaoyi Wu, Ziheng Zhao, Weixiong Lin, Ya Zhang, Yanfeng Wang, and Weidi Xie. visual instruction tuning for medical visual question answering. , abs/2305.10415, 2023.

[75] Reza Pourreza, Rishit Dagli, Apratim Bhattacharyya, Sunny Panchal, Guillaume Berger, and Roland Memisevic. Can vision-language models answer face to face questions in the real-world? , 2025.

[76] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, Binyuan Hui, Luo Ji, Mei Li, Junyang Lin, Runji Lin, Dayiheng Liu, Gao Liu, Chengqiang Lu, Keming Lu, Jianxin Ma, Rui Men, Xingzhang Ren, Xuancheng Ren, Chuanqi Tan, Sinan Tan, Jianhong Tu, Peng Wang, Shijie Wang, Wei Wang, Shengguang Wu, Benfeng Xu, Jin Xu, An Yang, Hao Yang, Jian Yang, Shusheng Yang, Yang Yao, Bowen Yu, Hongyi Yuan, Zheng Yuan, Jianwei Zhang, Xingxuan Zhang, Yichang Zhang, Zhenru Zhang, Chang Zhou, Jingren Zhou, Xiaohuan Zhou, and Tianhang Zhu. Qwen technical report. , abs/2309.16609, 2023.

[77] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, et al. Qwen2 technical report. , 2024.

[78] Yunfei Chu, Jin Xu, Qian Yang, Haojie Wei, Xipin Wei, Zhifang Guo, Yichong Leng, Yuanjun Lv, Jinzheng He, Junyang Lin, et al. Qwen2-audio technical report. , 2024.

[79] Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai, Keqin Chen, Jialin Wang, Yang Fan, Kai Dang, et al. Qwen2. 5-omni technical report. , 2025.

[80] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. , 2025.

[81] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. , 2025.

[82] Qwen Team. Qwen3.5: Accelerating productivity with native multimodal agents, February 2026.

[83] Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, Xiong Wang, Jinzheng He, Yuxuan Wang, Xianzhong Shi, Ting He, Xinfa Zhu, Yuanjun Lv, Yongqi Wang, Dake Guo, He Wang, Linhan Ma, Pei Zhang, Xinyu Zhang, Hongkun Hao, Zishan Guo, Baosong Yang, Bin Zhang, Ziyang Ma, Xipin Wei, Shuai Bai, Ke Chen, Xue Lian Liu, Peng Wang, Ming Yang, Dayiheng Liu, Xingzhang Ren, Bo Zheng, Rui Men, Fan Zhou, Bowen Yu, Jianxin Yang, Le Yu, Jing-Jun Zhou, and Junyang Lin. Qwen3-omni technical report. , abs/2509.17765, 2025.

[84] Yunfei Chu, Jin Xu, Xiaohuan Zhou, Qian Yang, Shiliang Zhang, Zhijie Yan, Chang Zhou, and Jingren Zhou. : Advancing universal audio understanding via unified large-scale audio-language models. , abs/2311.07919, 2023.

[85] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. : A frontier large vision-language model with versatile abilities. , abs/2308.12966, 2023.

[86] Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D. Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. In *NeurIPS*, 2023.

[87] Sahar Kazemzadeh, Vicente Ordonez, Mark Matten, and Tamara Berg. Referitgame: Referring to objects in photographs of natural scenes. In *EMNLP*, 2014.

[88] S Sakshi, Utkarsh Tyagi, Sonal Kumar, Ashish Seth, Ramaneswaran Selvakumar, Oriol Nieto, Ramani Duraiswami, Sreyan Ghosh, and Dinesh Manocha. Mmau: A massive multi-task audio understanding and reasoning benchmark, 2024.

[89] Philip Anastassiou, Jiawei Chen, Jitong Chen, Yuanzhe Chen, Zhuo Chen, Ziyi Chen, Jian Cong, Lelai Deng, Chuang Ding, Lu Gao, et al. Seed-tts: A family of high-quality versatile speech generation models. , 2024.

[90] Xianfu Cheng, Wei Zhang, Shiwei Zhang, Jian Yang, Xiangyuan Guan, Xianjie Wu, Xiang Li, Ge Zhang, Jiaheng Liu, Yuying Mai, Yutao Zeng, Zhoufutu Wen, Ke Jin, Baorui Wang, Weixiao Zhou, Yunhong Lu, Tongliang Li, Wenhao Huang, and Zhoujun Li. Simplevqa: Multimodal factuality evaluation for multimodal large language models. , abs/2502.13059, 2025.

[91] Bo Liu, Li-Ming Zhan, Li Xu, Lin Ma, Yan Yang, and Xiao-Ming Wu. Slake: A semantically-labeled knowledge-enhanced dataset for medical visual question answering. In *18th IEEE International Symposium on Biomedical Imaging, ISBI 2021, Nice, France, April 13-16, 2021*, pages 1650–1654. IEEE, 2021.

[92] Xinsheng Wang, Mingqi Jiang, Ziyang Ma, Ziyu Zhang, Songxiang Liu, Linqin Li, Zheng Liang, Qixi Zheng, Rui Wang, Xiaoqin Feng, Weizhen Bian, Zhen Ye, Sitong Cheng, Ruibin Yuan, Zhixian Zhao, Xinfa Zhu, Jiahao Pan, Liumeng Xue, Pengcheng Zhu, Yunlin Chen, Zhifei Li, Xie Chen, Lei Xie, Yike Guo, and Wei Xue. Spark-tts: An efficient llm-based text-to-speech model with single-stream decoupled speech tokens. , abs/2503.01710, 2025.

[93] M.-A-P. Team, Xinrun Du, Yifan Yao, Kaijing Ma, Bingli Wang, Tianyu Zheng, Kang Zhu, Minghao Liu, Yiming Liang, Xiaolong Jin, Zhenlin Wei, Chujie Zheng, Kaixin Deng, Shian Jia, Sichao Jiang, Yiyan Liao, Rui Li, Qinrui Li, Sirun Li, Yizhi Li, Yunwen Li, Dehua Ma, Yuansheng Ni, Haoran Que, Qiyao Wang, Zhoufutu Wen, Siwei Wu, Tianshun Xing, Ming Xu, Zhenzhu Yang, Zekun Moore Wang, Jun Zhou, Yuelin Bai, Xingyuan Bu, Chenglin Cai, Liang Chen, Yifan Chen, Chengtuo Cheng, Tianhao Cheng, Keyi Ding, Siming Huang, Yun Huang, Yaoru Li, Yizhe Li, Zhaoqun Li, Tianhao Liang, Chengdong Lin, Hongquan Lin, Yinghao Ma, Tianyang Pang, Zhongyuan Peng, Zifan Peng, Qige Qi, Shi Qiu, Xingwei Qu, Shanghaoran Quan, Yizhou Tan, Zili Wang, Chenqing Wang, Hao Wang, Yiya Wang, Yubo Wang, Jiajun Xu, Kexin Yang, Ruibin Yuan, Yuanhao Yue, Tianyang Zhan, Chun Zhang, Jinyang Zhang, Xiyue Zhang, Xingjian Zhang, Yue Zhang, Yongchi Zhao, Xiangyu Zheng, Chenghua Zhong, Yang Gao, Zhoujun Li, Dayiheng Liu, Qian Liu, Tianyu Liu, Shiwen Ni, Junran Peng, Yujia Qin, Wenbo Su, Guoyin Wang, Shi Wang, Jian Yang, Min Yang, Meng Cao, Xiang Yue, Zhaoxiang Zhang, Wangchunshu Zhou, Jiaheng Liu, Qunshu Lin, Wenhao Huang, and Ge Zhang. Supergpqa: Scaling LLM evaluation across 285 graduate disciplines. , abs/2502.14739, 2025.

[94] Chaoyou Fu, Yuhan Dai, Yongdong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. In *Proceedings of the IEEE/CVF conference on computer vision and pattern recognition*, pages 24108–24118, 2025.

[95] Yang Shi, Huanqian Wang, Wulin Xie, Huanyao Zhang, Lijie Zhao, Yifan Zhang, Xinfeng Li, Chaoyou Fu, Zhuoer Wen, Wenting Liu, Zhuoran Zhang, Xinlong Chen, Bohan Zeng, Sihan Yang, Yuanxing Zhang, Pengfei Wan, Haotian Wang, and Wenjing Yang. Mme-videoocr: Evaluating ocr-based capabilities of multimodal llms in video scenarios. , abs/2505.21333, 2025.

[96] Zirui Wang, Mengzhou Xia, Luxi He, Howard Chen, Yitao Liu, Richard Zhu, Kaiqu Liang, Xindi Wu, Haotian Liu, Sadhika Malladi, Alexis Chevalier, Sanjeev Arora, and Danqi Chen. Charxiv: Charting gaps in realistic chart understanding in multimodal llms. , 2024.

[97] Jack Hong, Shilin Yan, Jiayin Cai, Xiaolong Jiang, Yao Hu, and Weidi Xie. Worldsense: Evaluating real-world omnimodal understanding for multimodal llms. , abs/2502.04326, 2025.

[98] Ruiqi Yan, Xiquan Li, Wenxi Chen, Zhikang Niu, Chen Yang, Ziyang Ma, Kai Yu, and Xie Chen. Uro-bench: A comprehensive benchmark for end-to-end spoken dialogue models. , 2025.

[99] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. , 2023.

[100] Yongyi Zang, Sean O’Brien, Taylor Berg-Kirkpatrick, Julian McAuley, and Zachary Novack. Are you really listening? boosting perceptual awareness in music-qa benchmarks. , 2025.

[101] Jonathan Roberts, Mohammad Reza Taesiri, Ansh Sharma, Akash Gupta, Samuel Roberts, Ioana Croitoru, Simion-Vlad Bogolin, Jialu Tang, Florian Langer, Vyas Raina, Vatsal Raina, Hanyi Xiong, Vishaal Udandarao, Jingyi Lu, Shiyang Chen, Sam Purkis, Tianshuo Yan, Wenye Lin, Gyungin Shin, Qiaochu Yang, Anh Totti Nguyen, Kai Han, and Samuel Albanie. Zerobench: An impossible visual benchmark for contemporary large multimodal models. , abs/2502.09696, 2025.

[102] Linhao Zhang, Jian Zhang, Bokai Lei, Chuhan Wu, Aiwei Liu, Wei Jia, and Xiao Zhou. Wildspeech-bench: Benchmarking end-to-end speechllms in the wild, 2025.

# 7 Authors

**Core Contributors[^2]**

Bing Han\
Baosong Yang\
Bin Zhang\
Bo Zheng\
Dayiheng Liu\
Fan Zhou\
Hongkun Hao\
Hangrui Hu\
Jin Xu$^*$\
Jianxin Yang\
Jingren Zhou\
Keqin Chen\
Le Yu\
Mingkun Yang\
Peng Wang\
Pei Zhang\
Qize Yang\
Rui Men\
Ruiyang Xu\
Shuai Bai\
Sibo Song\
Ting He\
Xize Cheng\
Xuejing Liu\
Xingzhang Ren\
Xian Shi\
Xiong Wang\
Xinyu Zhang\
Xinfa Zhu\
Yunfei Chu\
Yuanjun Lv\
Yuchong Sun\
Yongqi Wang\
Yuxuan Wang\
Yang Zhang\
Zhifang Guo\
Zishan Guo\
Ziyang Ma\

**Contributors**

Andong Chen\
Anfeng Li\
An Yang\
Bei Chen\
Bin Lin\
Bingshen Mu\
Bohan Wang\
Buxiao Wu\
Bowen Xu\
Beichen Zhang\
Cheng Chen\
Chang Gao\
Chengen Huang\
Chenyang Le\
Chenhao Li\
Chenglong Liu\
Chenxu Lv\
Chen Qiang\
Chenfei Wu\
Chenhan Yuan\
Chengruidong Zhang\
Chujie Zheng\
Daren Chen\
Dake Guo\
Fei Huang\
Gaoji Liu\
Guangdong Zhou\
Hao Ge\
Huiqiang Jiang\
Haoran Lian\
Hongjian Tu\
Hao Yu\
Hang Zhang\
Hao Zhou\
Haiquan Zhao\
Humen Zhong\
Jiawei Chen\
Jian Guan\
Jiayi Leng\
Jiahao Li\
Junrong Lin\
Jiawei Liu\
Jialong Tang\
Jun Tang\
Jianhong Tu\
Jianqiang Wan\
Jinxi Wei\
Jianwei Zhang\
Jing Zhou\
Kai Dang\
Kangxiang Xia\
Kun Yan\
Kexin Yang\
Lianghao Deng\
Lulu Hu\
Linhan Ma\
Lingchen Meng\
Lei Xie\
Laiwen Zheng\
Miao Hong\
Mei Li\
Mingcheng Li\
Mingze Li\
Minsheng Li\
Minghao Wu\
Mingfeng Xue\
Na Ni\
Peng Liu\
Peng Wang\
Pengfei Wang\
Peiyang Zhang\
Qidong Huang\
Qingfeng Lan\
Qintong Li\
Que Shen\
Qiuyue Wang\
Qin Zhu\
Ruisheng Cao\
Rongyao Fang\
Rui Hu\
Ruibin Yuan\
Song Chen\
Su Hao\
Shen Li\
Shixuan Liu\
Shurui Li\
Siqi Zhang\
Tianyi Tang\
Tingyu Xia\
Wei Ding\
Wenbin Ge\
Weizhou Shen\
Wei Wang\
Wentao Yao\
Xi Chen\
Xiaotong Chen\
Xionghui Chen\
Xiaodong Deng\
Xudong Guo\
Xin Le\
Xiao Li\
Xie Chen\
Xinyao Niu\
Xuancheng Ren\
Xuechun Wang\
Xuwu Wang\
Xingzhe Wu\
Xipin Wei\
Xiao Xu\
Xian Yang\
Yuxuan Cai\
Yizhong Cao\
Yilei Chen\
Yuxiang Chen\
Yiming Dong\
Yang Fan\
Yanpeng Li\
Yucheng Li\
Yang Liu\
Yantao Liu\
Yuqiong Liu\
Yuxuan Liu\
Yuyan Luo\
Yubo Ma\
Yang Su\
Yuezhang Wang\
Yuhao Wang\
Yi Wu\
Yunbao Wu\
Yu Xi\
Yi Zhang\
Yichang Zhang\
Yinger Zhang\
Yuxiang Zheng\
Zeyu Cui\
Ziwei Ji\
Ziyue Jiang\
Zhaohai Li\
Zheng Li\
Zhi Li\
Zihan Qiu\
Zekun Wang\
Zhihai Wang\
Zhenghao Xing\
Zhibo Yang\
Zhuorui Ye\
Zhenru Zhang\
Zhipeng Zhou\
Zhengyang Zhuge\

# 8 Appendix

## 8.1 Detailed Multilingual Evaluation Results

#### Multilingual ASR.

As presented in Table 13, Qwen3.5-Omni demonstrates superior speech recognition capabilities compared to state-of-the-art competitors on the FLEURS test set. Qwen3.5-Omni-Plus achieves the lowest average WER of 6.6%, outperforming both Gemini-3.1-Pro (7.3%) and GPT-4o-Transcribe (10.4%). It secures the best performance in the majority of languages, with particularly significant margins in complex tonal and low-resource languages such as Cantonese (2.2% vs. 6.3% for Gemini-3.1-Pro), Thai, and Vietnamese. Meanwhile, Qwen3.5-Omni-Flash offers a highly efficient alternative, achieving an average WER of 10.8% that remains competitive against Gemini-3-Flash (10.5%). Notably, Qwen3.5-Omni-Flash exhibits exceptional robustness in challenging scenarios, drastically reducing errors in Cantonese (3.1% vs. 10.8% for Gemini-3-Flash) and maintaining strong performance in Japanese and Korean, thereby highlighting its advantage for high-value Asian language pairs.

#### Multilingual Translation.

As shown in Tables 14 and 15, the Qwen3.5-Omni series demonstrates distinct advantages over state-of-the-art competitors on the FLEURS test set, particularly in Asian languages and specific high-resource pairs. Qwen3.5-Omni-Plus exhibits comprehensive superiority over Gemini-3.1-Pro in the many-to-many directions (en2xx/zh2xx), achieving higher average BLEU scores in both English-to-XX (33.8 vs. 31.8) and Chinese-to-XX (21.4 vs. 19.6). It also leads in key xx2en pairs such as Portuguese (49.4 vs. 47.7) and Indonesian (45.7 vs. 45.1). Although Gemini-3.1-Pro holds a slight edge in overall xx2zh averages, Qwen3.5-Omni-Plus significantly outperforms it in critical Asian languages, including Cantonese (+15.6 BLEU), Korean, and Japanese. Similarly, Qwen3.5-Omni-Flash shows targeted strengths against Gemini-3-Flash. While maintaining competitive general performance, it vastly surpasses Gemini in Cantonese translation across all directions (e.g., 37.5 vs. 22.4 in xx2zh and 37.3 vs. 26.7 in en2xx) and delivers better results in Japanese and Korean xx2zh tasks. These results underscore Qwen3.5-Omni’s robust optimization for complex Asian linguistic structures and key regional languages.

<table>
<caption>Table 13: Multilingual ASR performance on the FLEURS test set. Results are reported using Word Error Rate (WER, ↓), where lower values indicate better performance. For italicized languages, Character Error Rate (CER, ↓) is reported instead. Compared with competing models, Qwen3.5-Omni-Plus achieves the best results on the majority of languages. The best results are highlighted in bold.</caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Language</strong></th>
<th style="text-align: center;"><table>
<caption>Table 13: Multilingual ASR performance on the FLEURS test set. Results are reported using Word Error Rate (WER, ↓), where lower values indicate better performance. For italicized languages, Character Error Rate (CER, ↓) is reported instead. Compared with competing models, Qwen3.5-Omni-Plus achieves the best results on the majority of languages. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Plus</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Multilingual ASR performance on the FLEURS test set. Results are reported using Word Error Rate (WER, ↓), where lower values indicate better performance. For italicized languages, Character Error Rate (CER, ↓) is reported instead. Compared with competing models, Qwen3.5-Omni-Plus achieves the best results on the majority of languages. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Flash</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Multilingual ASR performance on the FLEURS test set. Results are reported using Word Error Rate (WER, ↓), where lower values indicate better performance. For italicized languages, Character Error Rate (CER, ↓) is reported instead. Compared with competing models, Qwen3.5-Omni-Plus achieves the best results on the majority of languages. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemin-3.1-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Multilingual ASR performance on the FLEURS test set. Results are reported using Word Error Rate (WER, ↓), where lower values indicate better performance. For italicized languages, Character Error Rate (CER, ↓) is reported instead. Compared with competing models, Qwen3.5-Omni-Plus achieves the best results on the majority of languages. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Transcribe</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 13: Multilingual ASR performance on the FLEURS test set. Results are reported using Word Error Rate (WER, ↓), where lower values indicate better performance. For italicized languages, Character Error Rate (CER, ↓) is reported instead. Compared with competing models, Qwen3.5-Omni-Plus achieves the best results on the majority of languages. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>Chinese</em></td>
<td style="text-align: center;">2.9</td>
<td style="text-align: center;">2.9</td>
<td style="text-align: center;">3.6</td>
<td style="text-align: center;"><strong>2.6</strong></td>
<td style="text-align: center;">4.6</td>
</tr>
<tr>
<td style="text-align: left;">English</td>
<td style="text-align: center;">3.2</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;"><strong>2.7</strong></td>
<td style="text-align: center;">3.2</td>
<td style="text-align: center;">2.9</td>
</tr>
<tr>
<td style="text-align: left;"><em>Cantonese</em></td>
<td style="text-align: center;"><strong>2.2</strong></td>
<td style="text-align: center;">3.1</td>
<td style="text-align: center;">6.3</td>
<td style="text-align: center;">5.2</td>
<td style="text-align: center;">10.8</td>
</tr>
<tr>
<td style="text-align: left;">Arabic</td>
<td style="text-align: center;">11.7</td>
<td style="text-align: center;">13.6</td>
<td style="text-align: center;"><strong>9.2</strong></td>
<td style="text-align: center;">13.0</td>
<td style="text-align: center;">10.1</td>
</tr>
<tr>
<td style="text-align: left;">German</td>
<td style="text-align: center;"><strong>2.0</strong></td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">2.7</td>
<td style="text-align: center;">2.3</td>
<td style="text-align: center;">3.3</td>
</tr>
<tr>
<td style="text-align: left;">French</td>
<td style="text-align: center;"><strong>2.6</strong></td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;">3.9</td>
</tr>
<tr>
<td style="text-align: left;">Spanish</td>
<td style="text-align: center;"><strong>2.2</strong></td>
<td style="text-align: center;">2.4</td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">2.3</td>
<td style="text-align: center;">2.7</td>
</tr>
<tr>
<td style="text-align: left;">Portuguese</td>
<td style="text-align: center;"><strong>2.1</strong></td>
<td style="text-align: center;">2.2</td>
<td style="text-align: center;">2.6</td>
<td style="text-align: center;">2.3</td>
<td style="text-align: center;">2.9</td>
</tr>
<tr>
<td style="text-align: left;">Indonesian</td>
<td style="text-align: center;"><strong>1.6</strong></td>
<td style="text-align: center;">2.4</td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">3.5</td>
<td style="text-align: center;">2.8</td>
</tr>
<tr>
<td style="text-align: left;">Italian</td>
<td style="text-align: center;"><strong>0.8</strong></td>
<td style="text-align: center;">1.0</td>
<td style="text-align: center;">1.1</td>
<td style="text-align: center;">1.4</td>
<td style="text-align: center;">1.8</td>
</tr>
<tr>
<td style="text-align: left;"><em>Korean</em></td>
<td style="text-align: center;"><strong>1.7</strong></td>
<td style="text-align: center;">2.1</td>
<td style="text-align: center;">2.0</td>
<td style="text-align: center;">2.1</td>
<td style="text-align: center;">2.4</td>
</tr>
<tr>
<td style="text-align: left;">Russian</td>
<td style="text-align: center;"><strong>3.1</strong></td>
<td style="text-align: center;">3.6</td>
<td style="text-align: center;">3.4</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;">3.9</td>
</tr>
<tr>
<td style="text-align: left;"><em>Thai</em></td>
<td style="text-align: center;"><strong>2.8</strong></td>
<td style="text-align: center;">3.2</td>
<td style="text-align: center;">4.3</td>
<td style="text-align: center;">4.9</td>
<td style="text-align: center;">4.5</td>
</tr>
<tr>
<td style="text-align: left;"><em>Vietnamese</em></td>
<td style="text-align: center;"><strong>1.9</strong></td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">3.5</td>
<td style="text-align: center;">3.5</td>
</tr>
<tr>
<td style="text-align: left;"><em>Japanese</em></td>
<td style="text-align: center;"><strong>1.9</strong></td>
<td style="text-align: center;">2.5</td>
<td style="text-align: center;">2.3</td>
<td style="text-align: center;">3.0</td>
<td style="text-align: center;">3.4</td>
</tr>
<tr>
<td style="text-align: left;">Turkish</td>
<td style="text-align: center;"><strong>3.1</strong></td>
<td style="text-align: center;">4.4</td>
<td style="text-align: center;">3.8</td>
<td style="text-align: center;">4.2</td>
<td style="text-align: center;">4.4</td>
</tr>
<tr>
<td style="text-align: left;">Hindi</td>
<td style="text-align: center;">9.7</td>
<td style="text-align: center;">9.9</td>
<td style="text-align: center;"><strong>4.5</strong></td>
<td style="text-align: center;">12.0</td>
<td style="text-align: center;">5.6</td>
</tr>
<tr>
<td style="text-align: left;">Malay</td>
<td style="text-align: center;"><strong>2.7</strong></td>
<td style="text-align: center;">4.2</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;">4.1</td>
<td style="text-align: center;">6.2</td>
</tr>
<tr>
<td style="text-align: left;">Dutch</td>
<td style="text-align: center;"><strong>2.8</strong></td>
<td style="text-align: center;">3.5</td>
<td style="text-align: center;">3.5</td>
<td style="text-align: center;">3.7</td>
<td style="text-align: center;">4.7</td>
</tr>
<tr>
<td style="text-align: left;">Urdu</td>
<td style="text-align: center;">20.8</td>
<td style="text-align: center;">31.9</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;"><strong>19.7</strong></td>
<td style="text-align: center;">23.0</td>
</tr>
<tr>
<td style="text-align: left;">Norwegian</td>
<td style="text-align: center;"><strong>3.9</strong></td>
<td style="text-align: center;">5.2</td>
<td style="text-align: center;">5.0</td>
<td style="text-align: center;">5.5</td>
<td style="text-align: center;">6.7</td>
</tr>
<tr>
<td style="text-align: left;">Swedish</td>
<td style="text-align: center;"><strong>3.1</strong></td>
<td style="text-align: center;">5.0</td>
<td style="text-align: center;">4.6</td>
<td style="text-align: center;">5.2</td>
<td style="text-align: center;">7.7</td>
</tr>
<tr>
<td style="text-align: left;">Danish</td>
<td style="text-align: center;"><strong>3.5</strong></td>
<td style="text-align: center;">5.3</td>
<td style="text-align: center;">5.7</td>
<td style="text-align: center;">6.5</td>
<td style="text-align: center;">7.9</td>
</tr>
<tr>
<td style="text-align: left;">Hebrew</td>
<td style="text-align: center;"><strong>12.5</strong></td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;">15.6</td>
<td style="text-align: center;">19.4</td>
<td style="text-align: center;">20.2</td>
</tr>
<tr>
<td style="text-align: left;">Finnish</td>
<td style="text-align: center;"><strong>2.4</strong></td>
<td style="text-align: center;">4.5</td>
<td style="text-align: center;">3.4</td>
<td style="text-align: center;">3.8</td>
<td style="text-align: center;">5.2</td>
</tr>
<tr>
<td style="text-align: left;">Polish</td>
<td style="text-align: center;"><strong>1.9</strong></td>
<td style="text-align: center;">3.1</td>
<td style="text-align: center;">2.7</td>
<td style="text-align: center;">2.8</td>
<td style="text-align: center;">4.9</td>
</tr>
<tr>
<td style="text-align: left;">Icelandic</td>
<td style="text-align: center;"><strong>3.6</strong></td>
<td style="text-align: center;">8.9</td>
<td style="text-align: center;">4.7</td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">6.8</td>
</tr>
<tr>
<td style="text-align: left;">Czech</td>
<td style="text-align: center;"><strong>2.6</strong></td>
<td style="text-align: center;">4.5</td>
<td style="text-align: center;">3.8</td>
<td style="text-align: center;">4.7</td>
<td style="text-align: center;">8.0</td>
</tr>
<tr>
<td style="text-align: left;">Filipino</td>
<td style="text-align: center;"><strong>5.1</strong></td>
<td style="text-align: center;">7.1</td>
<td style="text-align: center;">7.6</td>
<td style="text-align: center;">7.3</td>
<td style="text-align: center;">8.5</td>
</tr>
<tr>
<td style="text-align: left;">Persian</td>
<td style="text-align: center;">12.0</td>
<td style="text-align: center;">12.1</td>
<td style="text-align: center;"><strong>8.9</strong></td>
<td style="text-align: center;">9.9</td>
<td style="text-align: center;">10.0</td>
</tr>
<tr>
<td style="text-align: left;">Greek</td>
<td style="text-align: center;"><strong>4.7</strong></td>
<td style="text-align: center;">8.1</td>
<td style="text-align: center;">5.4</td>
<td style="text-align: center;">6.5</td>
<td style="text-align: center;">7.6</td>
</tr>
<tr>
<td style="text-align: left;">Afrikaans</td>
<td style="text-align: center;"><strong>10.6</strong></td>
<td style="text-align: center;">13.7</td>
<td style="text-align: center;">12.7</td>
<td style="text-align: center;">17.9</td>
<td style="text-align: center;">18.6</td>
</tr>
<tr>
<td style="text-align: left;">Asturian</td>
<td style="text-align: center;"><strong>15.8</strong></td>
<td style="text-align: center;">25.9</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">23.8</td>
<td style="text-align: center;">48.3</td>
</tr>
<tr>
<td style="text-align: left;">Belarusian</td>
<td style="text-align: center;"><strong>6.7</strong></td>
<td style="text-align: center;">12.2</td>
<td style="text-align: center;"><strong>6.7</strong></td>
<td style="text-align: center;">10.2</td>
<td style="text-align: center;">10.9</td>
</tr>
<tr>
<td style="text-align: left;">Bulgarian</td>
<td style="text-align: center;">6.2</td>
<td style="text-align: center;">10.7</td>
<td style="text-align: center;"><strong>5.3</strong></td>
<td style="text-align: center;">7.0</td>
<td style="text-align: center;">7.9</td>
</tr>
<tr>
<td style="text-align: left;">Bengali</td>
<td style="text-align: center;"><strong>16.2</strong></td>
<td style="text-align: center;">19.8</td>
<td style="text-align: center;">21.9</td>
<td style="text-align: center;">24.1</td>
<td style="text-align: center;">21.9</td>
</tr>
<tr>
<td style="text-align: left;">Bosnian</td>
<td style="text-align: center;"><strong>5.4</strong></td>
<td style="text-align: center;">9.5</td>
<td style="text-align: center;">6.0</td>
<td style="text-align: center;">13.9</td>
<td style="text-align: center;">11.2</td>
</tr>
<tr>
<td style="text-align: left;">Catalan</td>
<td style="text-align: center;">2.8</td>
<td style="text-align: center;">6.3</td>
<td style="text-align: center;"><strong>2.7</strong></td>
<td style="text-align: center;"><strong>2.7</strong></td>
<td style="text-align: center;">6.4</td>
</tr>
<tr>
<td style="text-align: left;">Cebuano</td>
<td style="text-align: center;"><strong>10.5</strong></td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;">13.0</td>
<td style="text-align: center;">15.1</td>
<td style="text-align: center;">12.8</td>
</tr>
<tr>
<td style="text-align: left;">Estonian</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;"><strong>4.9</strong></td>
<td style="text-align: center;">7.6</td>
<td style="text-align: center;">7.3</td>
</tr>
<tr>
<td style="text-align: left;">Galician</td>
<td style="text-align: center;">5.0</td>
<td style="text-align: center;">8.6</td>
<td style="text-align: center;"><strong>4.9</strong></td>
<td style="text-align: center;">6.8</td>
<td style="text-align: center;">14.6</td>
</tr>
<tr>
<td style="text-align: left;">Gujarati</td>
<td style="text-align: center;"><strong>13.9</strong></td>
<td style="text-align: center;">18.4</td>
<td style="text-align: center;">14.8</td>
<td style="text-align: center;">26.9</td>
<td style="text-align: center;">16.3</td>
</tr>
<tr>
<td style="text-align: left;">Croatian</td>
<td style="text-align: center;">5.4</td>
<td style="text-align: center;">9.0</td>
<td style="text-align: center;"><strong>5.1</strong></td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">9.3</td>
</tr>
<tr>
<td style="text-align: left;">Hungarian</td>
<td style="text-align: center;"><strong>4.9</strong></td>
<td style="text-align: center;">10.6</td>
<td style="text-align: center;">5.5</td>
<td style="text-align: center;">7.4</td>
<td style="text-align: center;">11.3</td>
</tr>
<tr>
<td style="text-align: left;">Javanese</td>
<td style="text-align: center;"><strong>11.8</strong></td>
<td style="text-align: center;">18.3</td>
<td style="text-align: center;">14.1</td>
<td style="text-align: center;">24.7</td>
<td style="text-align: center;">15.7</td>
</tr>
<tr>
<td style="text-align: left;">Kazakh</td>
<td style="text-align: center;">6.3</td>
<td style="text-align: center;">16.6</td>
<td style="text-align: center;"><strong>6.2</strong></td>
<td style="text-align: center;">11.5</td>
<td style="text-align: center;">12.7</td>
</tr>
<tr>
<td style="text-align: left;">Kannada</td>
<td style="text-align: center;"><strong>16.0</strong></td>
<td style="text-align: center;">23.8</td>
<td style="text-align: center;">16.3</td>
<td style="text-align: center;">28.1</td>
<td style="text-align: center;">16.3</td>
</tr>
<tr>
<td style="text-align: left;">Kyrgyz</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">19.7</td>
<td style="text-align: center;"><strong>8.3</strong></td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">16.3</td>
</tr>
<tr>
<td style="text-align: left;">Latvian</td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">17.8</td>
<td style="text-align: center;"><strong>3.7</strong></td>
<td style="text-align: center;">6.3</td>
<td style="text-align: center;">6.8</td>
</tr>
<tr>
<td style="text-align: left;">Macedonian</td>
<td style="text-align: center;">4.1</td>
<td style="text-align: center;">7.9</td>
<td style="text-align: center;"><strong>4.0</strong></td>
<td style="text-align: center;">6.2</td>
<td style="text-align: center;">7.8</td>
</tr>
<tr>
<td style="text-align: left;">Malayalam</td>
<td style="text-align: center;">18.8</td>
<td style="text-align: center;">27.0</td>
<td style="text-align: center;"><strong>18.3</strong></td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;">20.3</td>
</tr>
<tr>
<td style="text-align: left;">Marathi</td>
<td style="text-align: center;">16.3</td>
<td style="text-align: center;">23.6</td>
<td style="text-align: center;"><strong>15.3</strong></td>
<td style="text-align: center;">26.3</td>
<td style="text-align: center;">16.0</td>
</tr>
<tr>
<td style="text-align: left;">Punjabi</td>
<td style="text-align: center;"><strong>13.7</strong></td>
<td style="text-align: center;">24.6</td>
<td style="text-align: center;">14.4</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">17.4</td>
</tr>
<tr>
<td style="text-align: left;">Romanian</td>
<td style="text-align: center;"><strong>3.2</strong></td>
<td style="text-align: center;">6.1</td>
<td style="text-align: center;">3.4</td>
<td style="text-align: center;">4.5</td>
<td style="text-align: center;">5.9</td>
</tr>
<tr>
<td style="text-align: left;">Slovak</td>
<td style="text-align: center;">3.3</td>
<td style="text-align: center;">5.5</td>
<td style="text-align: center;"><strong>2.8</strong></td>
<td style="text-align: center;">3.6</td>
<td style="text-align: center;">6.5</td>
</tr>
<tr>
<td style="text-align: left;">Slovenian</td>
<td style="text-align: center;"><strong>6.1</strong></td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;">6.3</td>
<td style="text-align: center;">8.8</td>
<td style="text-align: center;">10.0</td>
</tr>
<tr>
<td style="text-align: left;">Swahili</td>
<td style="text-align: center;"><strong>9.4</strong></td>
<td style="text-align: center;">17.5</td>
<td style="text-align: center;">9.9</td>
<td style="text-align: center;">16.3</td>
<td style="text-align: center;">10.7</td>
</tr>
<tr>
<td style="text-align: left;">Tajik</td>
<td style="text-align: center;"><strong>10.0</strong></td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">20.4</td>
<td style="text-align: center;">20.2</td>
<td style="text-align: center;">53.1</td>
</tr>
<tr>
<td style="text-align: left;">Azerbaijani</td>
<td style="text-align: center;">7.2</td>
<td style="text-align: center;">13.0</td>
<td style="text-align: center;"><strong>5.8</strong></td>
<td style="text-align: center;">10.6</td>
<td style="text-align: center;">13.2</td>
</tr>
<tr>
<td style="text-align: left;">Ukrainian</td>
<td style="text-align: center;"><strong>3.2</strong></td>
<td style="text-align: center;">5.4</td>
<td style="text-align: center;">3.4</td>
<td style="text-align: center;">4.3</td>
<td style="text-align: center;">5.1</td>
</tr>
<tr>
<td style="text-align: left;">Average</td>
<td style="text-align: center;"><strong>6.6</strong></td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">7.3</td>
<td style="text-align: center;">10.4</td>
<td style="text-align: center;">10.5</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>en2xx (English → Other Languages)</strong></th>
<th style="text-align: center;"><strong>zh2xx (Chinese → Other Languages)</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-5</span> (lr)<span>6-9</span> <strong>Language</strong></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Flash</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemin-3.1-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Flash</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemin-3.1-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 14: Multilingual translation performance on the FLEURS en2xx and zh2xx test sets. Results are reported using BLEU (↑). Compared with competing models, Qwen3.5-Omni-Plus outperforms them on the majority of language pairs. The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash</strong></td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">Chinese</td>
<td style="text-align: center;"><strong>47.8</strong></td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">46.3</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">English</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;"><strong>32.2</strong></td>
<td style="text-align: center;">31.2</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;">29.5</td>
</tr>
<tr>
<td style="text-align: left;">Cantonese</td>
<td style="text-align: center;"><strong>40.1</strong></td>
<td style="text-align: center;">37.3</td>
<td style="text-align: center;">25.5</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;"><strong>36.7</strong></td>
<td style="text-align: center;">35.9</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">24.0</td>
</tr>
<tr>
<td style="text-align: left;">Arabic</td>
<td style="text-align: center;"><strong>31.1</strong></td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">27.0</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;"><strong>16.1</strong></td>
<td style="text-align: center;">13.9</td>
<td style="text-align: center;">14.2</td>
<td style="text-align: center;">14.4</td>
</tr>
<tr>
<td style="text-align: left;">German</td>
<td style="text-align: center;"><strong>43.2</strong></td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">41.8</td>
<td style="text-align: center;">40.9</td>
<td style="text-align: center;"><strong>23.2</strong></td>
<td style="text-align: center;">20.8</td>
<td style="text-align: center;">22.0</td>
<td style="text-align: center;">21.4</td>
</tr>
<tr>
<td style="text-align: left;">French</td>
<td style="text-align: center;"><strong>50.9</strong></td>
<td style="text-align: center;">48.8</td>
<td style="text-align: center;">48.0</td>
<td style="text-align: center;">47.8</td>
<td style="text-align: center;"><strong>30.7</strong></td>
<td style="text-align: center;">28.8</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;">29.2</td>
</tr>
<tr>
<td style="text-align: left;">Spanish</td>
<td style="text-align: center;"><strong>29.1</strong></td>
<td style="text-align: center;">28.9</td>
<td style="text-align: center;">28.3</td>
<td style="text-align: center;">28.8</td>
<td style="text-align: center;"><strong>22.2</strong></td>
<td style="text-align: center;">20.4</td>
<td style="text-align: center;">20.8</td>
<td style="text-align: center;">20.6</td>
</tr>
<tr>
<td style="text-align: left;">Portuguese</td>
<td style="text-align: center;"><strong>51.2</strong></td>
<td style="text-align: center;">48.6</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;"><strong>28.5</strong></td>
<td style="text-align: center;">26.8</td>
<td style="text-align: center;">25.7</td>
<td style="text-align: center;">25.6</td>
</tr>
<tr>
<td style="text-align: left;">Indonesian</td>
<td style="text-align: center;"><strong>45.3</strong></td>
<td style="text-align: center;">43.7</td>
<td style="text-align: center;">42.1</td>
<td style="text-align: center;">41.7</td>
<td style="text-align: center;"><strong>28.8</strong></td>
<td style="text-align: center;">26.9</td>
<td style="text-align: center;">25.4</td>
<td style="text-align: center;">25.2</td>
</tr>
<tr>
<td style="text-align: left;">Italian</td>
<td style="text-align: center;"><strong>32.7</strong></td>
<td style="text-align: center;">30.7</td>
<td style="text-align: center;">31.9</td>
<td style="text-align: center;">30.9</td>
<td style="text-align: center;"><strong>23.1</strong></td>
<td style="text-align: center;">21.1</td>
<td style="text-align: center;">21.9</td>
<td style="text-align: center;">21.3</td>
</tr>
<tr>
<td style="text-align: left;">Korean</td>
<td style="text-align: center;"><strong>33.9</strong></td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">31.7</td>
<td style="text-align: center;"><strong>25.1</strong></td>
<td style="text-align: center;">23.4</td>
<td style="text-align: center;">21.9</td>
<td style="text-align: center;">22.8</td>
</tr>
<tr>
<td style="text-align: left;">Russian</td>
<td style="text-align: center;"><strong>33.8</strong></td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;">33.2</td>
<td style="text-align: center;"><strong>21.5</strong></td>
<td style="text-align: center;">18.9</td>
<td style="text-align: center;">20.0</td>
<td style="text-align: center;">19.9</td>
</tr>
<tr>
<td style="text-align: left;">Thai</td>
<td style="text-align: center;"><strong>65.4</strong></td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;"><strong>58.0</strong></td>
<td style="text-align: center;">55.5</td>
<td style="text-align: center;">57.2</td>
<td style="text-align: center;">56.4</td>
</tr>
<tr>
<td style="text-align: left;">Vietnamese</td>
<td style="text-align: center;"><strong>43.0</strong></td>
<td style="text-align: center;">41.8</td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;"><strong>31.6</strong></td>
<td style="text-align: center;">30.5</td>
<td style="text-align: center;">28.1</td>
<td style="text-align: center;">28.4</td>
</tr>
<tr>
<td style="text-align: left;">Japanese</td>
<td style="text-align: center;"><strong>53.2</strong></td>
<td style="text-align: center;">50.6</td>
<td style="text-align: center;">51.3</td>
<td style="text-align: center;">50.8</td>
<td style="text-align: center;"><strong>45.6</strong></td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">43.0</td>
<td style="text-align: center;">42.0</td>
</tr>
<tr>
<td style="text-align: left;">Turkish</td>
<td style="text-align: center;"><strong>30.4</strong></td>
<td style="text-align: center;">27.6</td>
<td style="text-align: center;">29.3</td>
<td style="text-align: center;">29.0</td>
<td style="text-align: center;"><strong>16.8</strong></td>
<td style="text-align: center;">14.6</td>
<td style="text-align: center;">15.9</td>
<td style="text-align: center;">16.0</td>
</tr>
<tr>
<td style="text-align: left;">Hindi</td>
<td style="text-align: center;"><strong>33.1</strong></td>
<td style="text-align: center;">29.1</td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;"><strong>19.1</strong></td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;">17.6</td>
<td style="text-align: center;">17.5</td>
</tr>
<tr>
<td style="text-align: left;">Malay</td>
<td style="text-align: center;"><strong>39.6</strong></td>
<td style="text-align: center;">37.2</td>
<td style="text-align: center;">35.9</td>
<td style="text-align: center;">36.0</td>
<td style="text-align: center;"><strong>24.1</strong></td>
<td style="text-align: center;">21.7</td>
<td style="text-align: center;">21.0</td>
<td style="text-align: center;">20.5</td>
</tr>
<tr>
<td style="text-align: left;">Dutch</td>
<td style="text-align: center;"><strong>30.1</strong></td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;">28.1</td>
<td style="text-align: center;">28.8</td>
<td style="text-align: center;"><strong>21.0</strong></td>
<td style="text-align: center;">18.8</td>
<td style="text-align: center;">19.3</td>
<td style="text-align: center;">19.1</td>
</tr>
<tr>
<td style="text-align: left;">Urdu</td>
<td style="text-align: center;"><strong>25.0</strong></td>
<td style="text-align: center;">22.1</td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;"><strong>15.5</strong></td>
<td style="text-align: center;">8.6</td>
<td style="text-align: center;">14.9</td>
<td style="text-align: center;">14.7</td>
</tr>
<tr>
<td style="text-align: left;">Norwegian</td>
<td style="text-align: center;"><strong>35.3</strong></td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;"><strong>20.3</strong></td>
<td style="text-align: center;">17.8</td>
<td style="text-align: center;">18.4</td>
<td style="text-align: center;">18.9</td>
</tr>
<tr>
<td style="text-align: left;">Swedish</td>
<td style="text-align: center;"><strong>47.5</strong></td>
<td style="text-align: center;">44.1</td>
<td style="text-align: center;">45.7</td>
<td style="text-align: center;">45.8</td>
<td style="text-align: center;"><strong>25.4</strong></td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">24.1</td>
</tr>
<tr>
<td style="text-align: left;">Danish</td>
<td style="text-align: center;"><strong>48.4</strong></td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;">45.7</td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;"><strong>25.7</strong></td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;">23.5</td>
<td style="text-align: center;">23.2</td>
</tr>
<tr>
<td style="text-align: left;">Hebrew</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;"><strong>36.5</strong></td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;"><strong>18.2</strong></td>
<td style="text-align: center;">14.5</td>
<td style="text-align: center;">17.7</td>
<td style="text-align: center;">17.4</td>
</tr>
<tr>
<td style="text-align: left;">Finnish</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;">26.0</td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;"><strong>32.3</strong></td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;">15.3</td>
<td style="text-align: center;"><strong>18.6</strong></td>
<td style="text-align: center;">17.7</td>
</tr>
<tr>
<td style="text-align: left;">Polish</td>
<td style="text-align: center;"><strong>25.2</strong></td>
<td style="text-align: center;">22.5</td>
<td style="text-align: center;">24.9</td>
<td style="text-align: center;">23.4</td>
<td style="text-align: center;"><strong>17.5</strong></td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;">15.6</td>
<td style="text-align: center;">15.5</td>
</tr>
<tr>
<td style="text-align: left;">Icelandic</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;">27.2</td>
<td style="text-align: center;"><strong>29.6</strong></td>
<td style="text-align: center;">28.2</td>
<td style="text-align: center;"><strong>16.2</strong></td>
<td style="text-align: center;">13.5</td>
<td style="text-align: center;">16.0</td>
<td style="text-align: center;">15.6</td>
</tr>
<tr>
<td style="text-align: left;">Czech</td>
<td style="text-align: center;"><strong>35.9</strong></td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;"><strong>20.4</strong></td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;">19.4</td>
<td style="text-align: center;">19.0</td>
</tr>
<tr>
<td style="text-align: left;">Filipino</td>
<td style="text-align: center;"><strong>35.0</strong></td>
<td style="text-align: center;">32.0</td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;"><strong>22.3</strong></td>
<td style="text-align: center;">19.0</td>
<td style="text-align: center;">20.7</td>
<td style="text-align: center;">20.7</td>
</tr>
<tr>
<td style="text-align: left;">Persian</td>
<td style="text-align: center;"><strong>30.7</strong></td>
<td style="text-align: center;">27.3</td>
<td style="text-align: center;">25.1</td>
<td style="text-align: center;">25.9</td>
<td style="text-align: center;"><strong>19.5</strong></td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">15.9</td>
<td style="text-align: center;">15.9</td>
</tr>
<tr>
<td style="text-align: left;">Greek</td>
<td style="text-align: center;"><strong>30.0</strong></td>
<td style="text-align: center;">27.8</td>
<td style="text-align: center;"><strong>30.0</strong></td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;"><strong>18.4</strong></td>
<td style="text-align: center;">15.9</td>
<td style="text-align: center;">17.6</td>
<td style="text-align: center;">17.5</td>
</tr>
<tr>
<td style="text-align: left;">Asturian</td>
<td style="text-align: center;"><strong>32.4</strong></td>
<td style="text-align: center;">27.9</td>
<td style="text-align: center;">31.5</td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;"><strong>20.4</strong></td>
<td style="text-align: center;">16.2</td>
<td style="text-align: center;">18.6</td>
<td style="text-align: center;">18.1</td>
</tr>
<tr>
<td style="text-align: left;">Belarusian</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">14.7</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;"><strong>16.5</strong></td>
<td style="text-align: center;"><strong>12.6</strong></td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">12.1</td>
<td style="text-align: center;">12.2</td>
</tr>
<tr>
<td style="text-align: left;">Bulgarian</td>
<td style="text-align: center;"><strong>45.0</strong></td>
<td style="text-align: center;">40.7</td>
<td style="text-align: center;">41.7</td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;"><strong>25.6</strong></td>
<td style="text-align: center;">23.0</td>
<td style="text-align: center;">24.3</td>
<td style="text-align: center;">24.0</td>
</tr>
<tr>
<td style="text-align: left;">Bengali</td>
<td style="text-align: center;"><strong>18.6</strong></td>
<td style="text-align: center;">15.7</td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;"><strong>10.6</strong></td>
<td style="text-align: center;">9.2</td>
<td style="text-align: center;">9.0</td>
<td style="text-align: center;">9.3</td>
</tr>
<tr>
<td style="text-align: left;">Bosnian</td>
<td style="text-align: center;"><strong>37.5</strong></td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">36.3</td>
<td style="text-align: center;">35.2</td>
<td style="text-align: center;"><strong>21.4</strong></td>
<td style="text-align: center;">18.6</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">19.4</td>
</tr>
<tr>
<td style="text-align: left;">Catalan</td>
<td style="text-align: center;"><strong>43.9</strong></td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">42.7</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;"><strong>26.6</strong></td>
<td style="text-align: center;">17.2</td>
<td style="text-align: center;">25.0</td>
<td style="text-align: center;">25.1</td>
</tr>
<tr>
<td style="text-align: left;">Cebuano</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;">12.7</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;"><strong>29.2</strong></td>
<td style="text-align: center;"><strong>19.0</strong></td>
<td style="text-align: center;">5.6</td>
<td style="text-align: center;">17.5</td>
<td style="text-align: center;">17.7</td>
</tr>
<tr>
<td style="text-align: left;">Estonian</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">26.3</td>
<td style="text-align: center;"><strong>31.4</strong></td>
<td style="text-align: center;">30.6</td>
<td style="text-align: center;"><strong>18.9</strong></td>
<td style="text-align: center;">13.6</td>
<td style="text-align: center;">17.5</td>
<td style="text-align: center;">17.2</td>
</tr>
<tr>
<td style="text-align: left;">Galician</td>
<td style="text-align: center;"><strong>37.4</strong></td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;">35.9</td>
<td style="text-align: center;"><strong>23.9</strong></td>
<td style="text-align: center;">22.0</td>
<td style="text-align: center;">22.7</td>
<td style="text-align: center;">22.3</td>
</tr>
<tr>
<td style="text-align: left;">Gujarati</td>
<td style="text-align: center;"><strong>23.8</strong></td>
<td style="text-align: center;">20.9</td>
<td style="text-align: center;">21.0</td>
<td style="text-align: center;">21.5</td>
<td style="text-align: center;"><strong>14.3</strong></td>
<td style="text-align: center;">10.8</td>
<td style="text-align: center;">12.3</td>
<td style="text-align: center;">12.3</td>
</tr>
<tr>
<td style="text-align: left;">Croatian</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;">30.7</td>
<td style="text-align: center;"><strong>33.4</strong></td>
<td style="text-align: center;">32.6</td>
<td style="text-align: center;"><strong>21.3</strong></td>
<td style="text-align: center;">18.5</td>
<td style="text-align: center;">19.2</td>
<td style="text-align: center;">18.6</td>
</tr>
<tr>
<td style="text-align: left;">Hungarian</td>
<td style="text-align: center;"><strong>29.5</strong></td>
<td style="text-align: center;">24.9</td>
<td style="text-align: center;">28.1</td>
<td style="text-align: center;">27.6</td>
<td style="text-align: center;"><strong>18.8</strong></td>
<td style="text-align: center;">15.8</td>
<td style="text-align: center;">17.3</td>
<td style="text-align: center;">16.7</td>
</tr>
<tr>
<td style="text-align: left;">Javanese</td>
<td style="text-align: center;"><strong>26.8</strong></td>
<td style="text-align: center;">24.4</td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">22.1</td>
<td style="text-align: center;"><strong>16.5</strong></td>
<td style="text-align: center;">14.8</td>
<td style="text-align: center;">9.0</td>
<td style="text-align: center;">13.0</td>
</tr>
<tr>
<td style="text-align: left;">Kazakh</td>
<td style="text-align: center;"><strong>24.9</strong></td>
<td style="text-align: center;">21.1</td>
<td style="text-align: center;">20.6</td>
<td style="text-align: center;">22.5</td>
<td style="text-align: center;"><strong>15.0</strong></td>
<td style="text-align: center;">12.4</td>
<td style="text-align: center;">12.9</td>
<td style="text-align: center;">13.1</td>
</tr>
<tr>
<td style="text-align: left;">Kannada</td>
<td style="text-align: center;"><strong>20.0</strong></td>
<td style="text-align: center;">17.0</td>
<td style="text-align: center;">16.1</td>
<td style="text-align: center;">17.2</td>
<td style="text-align: center;"><strong>11.7</strong></td>
<td style="text-align: center;">6.9</td>
<td style="text-align: center;">9.5</td>
<td style="text-align: center;">10.0</td>
</tr>
<tr>
<td style="text-align: left;">Kyrgyz</td>
<td style="text-align: center;"><strong>15.3</strong></td>
<td style="text-align: center;">12.6</td>
<td style="text-align: center;">15.1</td>
<td style="text-align: center;">14.7</td>
<td style="text-align: center;"><strong>10.4</strong></td>
<td style="text-align: center;">7.8</td>
<td style="text-align: center;">10.0</td>
<td style="text-align: center;">9.5</td>
</tr>
<tr>
<td style="text-align: left;">Latvian</td>
<td style="text-align: center;"><strong>36.1</strong></td>
<td style="text-align: center;">31.0</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">35.3</td>
<td style="text-align: center;"><strong>21.9</strong></td>
<td style="text-align: center;">17.8</td>
<td style="text-align: center;">20.1</td>
<td style="text-align: center;">19.5</td>
</tr>
<tr>
<td style="text-align: left;">Macedonian</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;"><strong>38.5</strong></td>
<td style="text-align: center;">38.2</td>
<td style="text-align: center;"><strong>22.3</strong></td>
<td style="text-align: center;">20.1</td>
<td style="text-align: center;">22.0</td>
<td style="text-align: center;">21.6</td>
</tr>
<tr>
<td style="text-align: left;">Malayalam</td>
<td style="text-align: center;"><strong>19.3</strong></td>
<td style="text-align: center;">11.1</td>
<td style="text-align: center;">16.1</td>
<td style="text-align: center;">16.1</td>
<td style="text-align: center;"><strong>10.4</strong></td>
<td style="text-align: center;">5.2</td>
<td style="text-align: center;">9.9</td>
<td style="text-align: center;">9.4</td>
</tr>
<tr>
<td style="text-align: left;">Marathi</td>
<td style="text-align: center;"><strong>17.7</strong></td>
<td style="text-align: center;">11.6</td>
<td style="text-align: center;">15.9</td>
<td style="text-align: center;">16.2</td>
<td style="text-align: center;"><strong>11.3</strong></td>
<td style="text-align: center;">8.1</td>
<td style="text-align: center;">9.4</td>
<td style="text-align: center;">10.1</td>
</tr>
<tr>
<td style="text-align: left;">Punjabi</td>
<td style="text-align: center;"><strong>26.1</strong></td>
<td style="text-align: center;">23.1</td>
<td style="text-align: center;">24.1</td>
<td style="text-align: center;">24.6</td>
<td style="text-align: center;"><strong>15.7</strong></td>
<td style="text-align: center;">8.9</td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;">14.1</td>
</tr>
<tr>
<td style="text-align: left;">Romanian</td>
<td style="text-align: center;"><strong>42.0</strong></td>
<td style="text-align: center;">39.9</td>
<td style="text-align: center;">41.4</td>
<td style="text-align: center;"><strong>42.0</strong></td>
<td style="text-align: center;"><strong>25.6</strong></td>
<td style="text-align: center;">22.8</td>
<td style="text-align: center;">23.6</td>
<td style="text-align: center;">23.4</td>
</tr>
<tr>
<td style="text-align: left;">Slovak</td>
<td style="text-align: center;"><strong>35.3</strong></td>
<td style="text-align: center;">31.4</td>
<td style="text-align: center;">34.8</td>
<td style="text-align: center;">34.6</td>
<td style="text-align: center;"><strong>19.6</strong></td>
<td style="text-align: center;">16.4</td>
<td style="text-align: center;">19.2</td>
<td style="text-align: center;">18.5</td>
</tr>
<tr>
<td style="text-align: left;">Slovenian</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;">28.5</td>
<td style="text-align: center;"><strong>33.5</strong></td>
<td style="text-align: center;">32.9</td>
<td style="text-align: center;">20.1</td>
<td style="text-align: center;">17.7</td>
<td style="text-align: center;"><strong>20.9</strong></td>
<td style="text-align: center;">20.2</td>
</tr>
<tr>
<td style="text-align: left;">Swahili</td>
<td style="text-align: center;"><strong>36.3</strong></td>
<td style="text-align: center;">30.9</td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;"><strong>20.4</strong></td>
<td style="text-align: center;">9.3</td>
<td style="text-align: center;">18.5</td>
<td style="text-align: center;">18.3</td>
</tr>
<tr>
<td style="text-align: left;">Tajik</td>
<td style="text-align: center;"><strong>23.8</strong></td>
<td style="text-align: center;">18.3</td>
<td style="text-align: center;">22.1</td>
<td style="text-align: center;">22.9</td>
<td style="text-align: center;"><strong>14.6</strong></td>
<td style="text-align: center;">10.9</td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;">14.2</td>
</tr>
<tr>
<td style="text-align: left;">Azerbaijani</td>
<td style="text-align: center;">13.7</td>
<td style="text-align: center;">9.8</td>
<td style="text-align: center;"><strong>15.2</strong></td>
<td style="text-align: center;">14.7</td>
<td style="text-align: center;"><strong>11.5</strong></td>
<td style="text-align: center;">9.7</td>
<td style="text-align: center;">11.3</td>
<td style="text-align: center;">10.8</td>
</tr>
<tr>
<td style="text-align: left;">Ukrainian</td>
<td style="text-align: center;"><strong>31.7</strong></td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;">29.8</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;"><strong>19.5</strong></td>
<td style="text-align: center;">15.0</td>
<td style="text-align: center;">17.0</td>
<td style="text-align: center;">17.6</td>
</tr>
<tr>
<td style="text-align: left;">Average</td>
<td style="text-align: center;"><strong>33.8</strong></td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;"><strong>21.4</strong></td>
<td style="text-align: center;">18.1</td>
<td style="text-align: center;">19.6</td>
<td style="text-align: center;">19.5</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><strong>xx2en (Other Languages → English)</strong></th>
<th style="text-align: center;"><strong>xx2zh (Other Languages → Chinese)</strong></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-5</span> (lr)<span>6-9</span> <strong>Language</strong></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Flash</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemin-3.1-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Plus</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3.5-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Omni-Flash</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemin-3.1-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Pro</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 15: Multilingual translation performance on the FLEURS xx2en and xx2zh test sets. Results are reported using BLEU (↑). The best results are highlighted in bold.</caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-3-</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Flash</strong></td>
</tr>
</tbody>
</table></td>
</tr>
<tr>
<td style="text-align: left;">Chinese</td>
<td style="text-align: center;"><strong>32.2</strong></td>
<td style="text-align: center;">31.2</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;">29.5</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
</tr>
<tr>
<td style="text-align: left;">English</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;"><strong>47.8</strong></td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">47.4</td>
<td style="text-align: center;">46.3</td>
</tr>
<tr>
<td style="text-align: left;">Cantonese</td>
<td style="text-align: center;"><strong>30.3</strong></td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;">27.7</td>
<td style="text-align: center;">26.3</td>
<td style="text-align: center;">36.8</td>
<td style="text-align: center;"><strong>37.5</strong></td>
<td style="text-align: center;">21.2</td>
<td style="text-align: center;">22.4</td>
</tr>
<tr>
<td style="text-align: left;">Arabic</td>
<td style="text-align: center;"><strong>42.9</strong></td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">42.1</td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;">37.3</td>
<td style="text-align: center;"><strong>40.5</strong></td>
<td style="text-align: center;"><strong>40.5</strong></td>
</tr>
<tr>
<td style="text-align: left;">German</td>
<td style="text-align: center;"><strong>44.6</strong></td>
<td style="text-align: center;">44.1</td>
<td style="text-align: center;">43.9</td>
<td style="text-align: center;">43.9</td>
<td style="text-align: center;"><strong>43.3</strong></td>
<td style="text-align: center;">42.8</td>
<td style="text-align: center;">42.1</td>
<td style="text-align: center;">41.8</td>
</tr>
<tr>
<td style="text-align: left;">French</td>
<td style="text-align: center;"><strong>43.5</strong></td>
<td style="text-align: center;">42.0</td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">41.3</td>
<td style="text-align: center;"><strong>41.6</strong></td>
<td style="text-align: center;">40.3</td>
<td style="text-align: center;"><strong>41.6</strong></td>
<td style="text-align: center;">41.4</td>
</tr>
<tr>
<td style="text-align: left;">Spanish</td>
<td style="text-align: center;"><strong>32.3</strong></td>
<td style="text-align: center;">31.3</td>
<td style="text-align: center;">30.3</td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;"><strong>38.8</strong></td>
<td style="text-align: center;">38.5</td>
<td style="text-align: center;">38.4</td>
<td style="text-align: center;">38.2</td>
</tr>
<tr>
<td style="text-align: left;">Portuguese</td>
<td style="text-align: center;"><strong>49.4</strong></td>
<td style="text-align: center;">48.2</td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;"><strong>43.6</strong></td>
<td style="text-align: center;">41.8</td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">42.4</td>
</tr>
<tr>
<td style="text-align: left;">Indonesian</td>
<td style="text-align: center;"><strong>45.7</strong></td>
<td style="text-align: center;">43.1</td>
<td style="text-align: center;">45.1</td>
<td style="text-align: center;">44.9</td>
<td style="text-align: center;"><strong>43.5</strong></td>
<td style="text-align: center;">41.4</td>
<td style="text-align: center;">42.8</td>
<td style="text-align: center;">42.9</td>
</tr>
<tr>
<td style="text-align: left;">Italian</td>
<td style="text-align: center;"><strong>34.4</strong></td>
<td style="text-align: center;">31.9</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;">31.0</td>
<td style="text-align: center;"><strong>40.8</strong></td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">39.4</td>
</tr>
<tr>
<td style="text-align: left;">Korean</td>
<td style="text-align: center;"><strong>34.1</strong></td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;">32.0</td>
<td style="text-align: center;">32.1</td>
<td style="text-align: center;"><strong>39.9</strong></td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">37.2</td>
</tr>
<tr>
<td style="text-align: left;">Russian</td>
<td style="text-align: center;"><strong>38.6</strong></td>
<td style="text-align: center;">37.2</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">36.5</td>
<td style="text-align: center;"><strong>41.7</strong></td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">40.4</td>
</tr>
<tr>
<td style="text-align: left;">Thai</td>
<td style="text-align: center;">34.1</td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;"><strong>34.2</strong></td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;"><strong>40.2</strong></td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">39.5</td>
</tr>
<tr>
<td style="text-align: left;">Vietnamese</td>
<td style="text-align: center;"><strong>36.4</strong></td>
<td style="text-align: center;">34.9</td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;">36.3</td>
<td style="text-align: center;"><strong>39.2</strong></td>
<td style="text-align: center;">38.9</td>
</tr>
<tr>
<td style="text-align: left;">Japanese</td>
<td style="text-align: center;"><strong>30.4</strong></td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;">29.5</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;"><strong>38.0</strong></td>
<td style="text-align: center;">35.7</td>
<td style="text-align: center;">35.6</td>
<td style="text-align: center;">34.8</td>
</tr>
<tr>
<td style="text-align: left;">Turkish</td>
<td style="text-align: center;"><strong>40.3</strong></td>
<td style="text-align: center;">39.1</td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;"><strong>41.8</strong></td>
<td style="text-align: center;">40.3</td>
<td style="text-align: center;">40.6</td>
<td style="text-align: center;">41.0</td>
</tr>
<tr>
<td style="text-align: left;">Hindi</td>
<td style="text-align: center;">38.8</td>
<td style="text-align: center;">36.2</td>
<td style="text-align: center;"><strong>39.3</strong></td>
<td style="text-align: center;">39.2</td>
<td style="text-align: center;"><strong>38.9</strong></td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;">38.4</td>
</tr>
<tr>
<td style="text-align: left;">Malay</td>
<td style="text-align: center;">42.9</td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;"><strong>44.8</strong></td>
<td style="text-align: center;">42.4</td>
<td style="text-align: center;">41.0</td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;"><strong>42.4</strong></td>
<td style="text-align: center;">41.5</td>
</tr>
<tr>
<td style="text-align: left;">Dutch</td>
<td style="text-align: center;"><strong>33.3</strong></td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;">31.2</td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;"><strong>40.1</strong></td>
<td style="text-align: center;">38.5</td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;">39.4</td>
</tr>
<tr>
<td style="text-align: left;">Urdu</td>
<td style="text-align: center;"><strong>35.5</strong></td>
<td style="text-align: center;">31.5</td>
<td style="text-align: center;">32.9</td>
<td style="text-align: center;">32.6</td>
<td style="text-align: center;"><strong>37.2</strong></td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;">36.5</td>
</tr>
<tr>
<td style="text-align: left;">Norwegian</td>
<td style="text-align: center;"><strong>43.5</strong></td>
<td style="text-align: center;">42.1</td>
<td style="text-align: center;">42.6</td>
<td style="text-align: center;">41.4</td>
<td style="text-align: center;"><strong>42.2</strong></td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">40.9</td>
<td style="text-align: center;">40.8</td>
</tr>
<tr>
<td style="text-align: left;">Swedish</td>
<td style="text-align: center;"><strong>47.2</strong></td>
<td style="text-align: center;">45.2</td>
<td style="text-align: center;">46.6</td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;"><strong>42.9</strong></td>
<td style="text-align: center;">40.7</td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">41.6</td>
</tr>
<tr>
<td style="text-align: left;">Danish</td>
<td style="text-align: center;"><strong>45.4</strong></td>
<td style="text-align: center;">44.0</td>
<td style="text-align: center;">44.7</td>
<td style="text-align: center;">42.7</td>
<td style="text-align: center;"><strong>43.4</strong></td>
<td style="text-align: center;">41.1</td>
<td style="text-align: center;">41.7</td>
<td style="text-align: center;">40.6</td>
</tr>
<tr>
<td style="text-align: left;">Hebrew</td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;"><strong>42.5</strong></td>
<td style="text-align: center;">39.9</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">34.1</td>
<td style="text-align: center;"><strong>40.3</strong></td>
<td style="text-align: center;">37.8</td>
</tr>
<tr>
<td style="text-align: left;">Finnish</td>
<td style="text-align: center;"><strong>36.9</strong></td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">35.5</td>
<td style="text-align: center;">40.8</td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;"><strong>41.0</strong></td>
<td style="text-align: center;">40.6</td>
</tr>
<tr>
<td style="text-align: left;">Polish</td>
<td style="text-align: center;"><strong>32.1</strong></td>
<td style="text-align: center;">30.5</td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;">29.7</td>
<td style="text-align: center;"><strong>38.4</strong></td>
<td style="text-align: center;">36.0</td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">37.4</td>
</tr>
<tr>
<td style="text-align: left;">Icelandic</td>
<td style="text-align: center;">31.5</td>
<td style="text-align: center;">27.5</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;"><strong>35.8</strong></td>
<td style="text-align: center;"><strong>38.2</strong></td>
<td style="text-align: center;">31.8</td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">37.5</td>
</tr>
<tr>
<td style="text-align: left;">Czech</td>
<td style="text-align: center;"><strong>42.1</strong></td>
<td style="text-align: center;">39.3</td>
<td style="text-align: center;">40.1</td>
<td style="text-align: center;">39.5</td>
<td style="text-align: center;"><strong>40.6</strong></td>
<td style="text-align: center;">39.4</td>
<td style="text-align: center;"><strong>40.6</strong></td>
<td style="text-align: center;">40.0</td>
</tr>
<tr>
<td style="text-align: left;">Filipino</td>
<td style="text-align: center;">42.7</td>
<td style="text-align: center;">40.9</td>
<td style="text-align: center;"><strong>45.0</strong></td>
<td style="text-align: center;">44.3</td>
<td style="text-align: center;">41.0</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;"><strong>42.6</strong></td>
<td style="text-align: center;">41.5</td>
</tr>
<tr>
<td style="text-align: left;">Persian</td>
<td style="text-align: center;"><strong>40.2</strong></td>
<td style="text-align: center;">36.8</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;">40.2</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;"><strong>41.1</strong></td>
<td style="text-align: center;"><strong>41.1</strong></td>
</tr>
<tr>
<td style="text-align: left;">Greek</td>
<td style="text-align: center;"><strong>36.0</strong></td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">35.3</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;">32.8</td>
<td style="text-align: center;"><strong>39.0</strong></td>
<td style="text-align: center;">38.4</td>
</tr>
<tr>
<td style="text-align: left;">Asturian</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;"><strong>37.2</strong></td>
<td style="text-align: center;">35.5</td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;"><strong>38.1</strong></td>
<td style="text-align: center;">36.7</td>
</tr>
<tr>
<td style="text-align: left;">Belarusian</td>
<td style="text-align: center;"><strong>23.1</strong></td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">20.6</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;">31.2</td>
<td style="text-align: center;"><strong>33.7</strong></td>
<td style="text-align: center;"><strong>33.7</strong></td>
</tr>
<tr>
<td style="text-align: left;">Bulgarian</td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">36.0</td>
<td style="text-align: center;"><strong>41.3</strong></td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">40.9</td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;"><strong>41.0</strong></td>
<td style="text-align: center;">40.4</td>
</tr>
<tr>
<td style="text-align: left;">Bengali</td>
<td style="text-align: center;">32.0</td>
<td style="text-align: center;">27.6</td>
<td style="text-align: center;"><strong>34.9</strong></td>
<td style="text-align: center;">34.3</td>
<td style="text-align: center;">35.8</td>
<td style="text-align: center;">32.4</td>
<td style="text-align: center;"><strong>38.1</strong></td>
<td style="text-align: center;">37.5</td>
</tr>
<tr>
<td style="text-align: left;">Bosnian</td>
<td style="text-align: center;"><strong>43.1</strong></td>
<td style="text-align: center;">40.8</td>
<td style="text-align: center;">42.7</td>
<td style="text-align: center;">42.4</td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">39.1</td>
<td style="text-align: center;"><strong>42.3</strong></td>
<td style="text-align: center;">41.4</td>
</tr>
<tr>
<td style="text-align: left;">Catalan</td>
<td style="text-align: center;"><strong>46.6</strong></td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">46.2</td>
<td style="text-align: center;">45.5</td>
<td style="text-align: center;">42.2</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;"><strong>42.6</strong></td>
<td style="text-align: center;">41.5</td>
</tr>
<tr>
<td style="text-align: left;">Cebuano</td>
<td style="text-align: center;">37.3</td>
<td style="text-align: center;">26.3</td>
<td style="text-align: center;"><strong>38.9</strong></td>
<td style="text-align: center;">38.2</td>
<td style="text-align: center;">34.0</td>
<td style="text-align: center;">26.5</td>
<td style="text-align: center;"><strong>36.7</strong></td>
<td style="text-align: center;">36.6</td>
</tr>
<tr>
<td style="text-align: left;">Estonian</td>
<td style="text-align: center;">35.7</td>
<td style="text-align: center;">28.3</td>
<td style="text-align: center;"><strong>40.1</strong></td>
<td style="text-align: center;">38.3</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;"><strong>41.7</strong></td>
<td style="text-align: center;">41.2</td>
</tr>
<tr>
<td style="text-align: left;">Galician</td>
<td style="text-align: center;"><strong>40.8</strong></td>
<td style="text-align: center;">38.6</td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">38.6</td>
<td style="text-align: center;">40.9</td>
<td style="text-align: center;">39.1</td>
<td style="text-align: center;"><strong>41.6</strong></td>
<td style="text-align: center;">40.9</td>
</tr>
<tr>
<td style="text-align: left;">Gujarati</td>
<td style="text-align: center;">33.4</td>
<td style="text-align: center;">28.3</td>
<td style="text-align: center;"><strong>40.3</strong></td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">35.8</td>
<td style="text-align: center;">31.4</td>
<td style="text-align: center;"><strong>39.7</strong></td>
<td style="text-align: center;">39.0</td>
</tr>
<tr>
<td style="text-align: left;">Croatian</td>
<td style="text-align: center;"><strong>39.5</strong></td>
<td style="text-align: center;">36.3</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;">40.0</td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;"><strong>40.2</strong></td>
<td style="text-align: center;">39.6</td>
</tr>
<tr>
<td style="text-align: left;">Hungarian</td>
<td style="text-align: center;"><strong>35.5</strong></td>
<td style="text-align: center;">29.6</td>
<td style="text-align: center;">35.3</td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;">39.1</td>
<td style="text-align: center;">33.9</td>
<td style="text-align: center;"><strong>40.0</strong></td>
<td style="text-align: center;">37.4</td>
</tr>
<tr>
<td style="text-align: left;">Javanese</td>
<td style="text-align: center;">35.9</td>
<td style="text-align: center;">28.4</td>
<td style="text-align: center;"><strong>38.4</strong></td>
<td style="text-align: center;">36.5</td>
<td style="text-align: center;">34.9</td>
<td style="text-align: center;">28.3</td>
<td style="text-align: center;"><strong>36.7</strong></td>
<td style="text-align: center;">36.3</td>
</tr>
<tr>
<td style="text-align: left;">Kazakh</td>
<td style="text-align: center;">34.4</td>
<td style="text-align: center;">26.9</td>
<td style="text-align: center;"><strong>35.7</strong></td>
<td style="text-align: center;">35.5</td>
<td style="text-align: center;">37.1</td>
<td style="text-align: center;">31.4</td>
<td style="text-align: center;"><strong>39.3</strong></td>
<td style="text-align: center;">38.8</td>
</tr>
<tr>
<td style="text-align: left;">Kannada</td>
<td style="text-align: center;">26.4</td>
<td style="text-align: center;">19.8</td>
<td style="text-align: center;">33.1</td>
<td style="text-align: center;"><strong>33.6</strong></td>
<td style="text-align: center;">32.3</td>
<td style="text-align: center;">26.1</td>
<td style="text-align: center;"><strong>38.0</strong></td>
<td style="text-align: center;">37.8</td>
</tr>
<tr>
<td style="text-align: left;">Kyrgyz</td>
<td style="text-align: center;">22.2</td>
<td style="text-align: center;">17.1</td>
<td style="text-align: center;"><strong>24.8</strong></td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;">24.8</td>
<td style="text-align: center;"><strong>33.7</strong></td>
<td style="text-align: center;">32.8</td>
</tr>
<tr>
<td style="text-align: left;">Latvian</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">25.2</td>
<td style="text-align: center;"><strong>38.0</strong></td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">37.1</td>
<td style="text-align: center;">30.0</td>
<td style="text-align: center;"><strong>41.4</strong></td>
<td style="text-align: center;">40.6</td>
</tr>
<tr>
<td style="text-align: left;">Macedonian</td>
<td style="text-align: center;"><strong>43.3</strong></td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">43.1</td>
<td style="text-align: center;">41.9</td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">38.0</td>
<td style="text-align: center;"><strong>42.1</strong></td>
<td style="text-align: center;">41.8</td>
</tr>
<tr>
<td style="text-align: left;">Malayalam</td>
<td style="text-align: center;">31.2</td>
<td style="text-align: center;">25.7</td>
<td style="text-align: center;"><strong>34.9</strong></td>
<td style="text-align: center;">34.2</td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">31.5</td>
<td style="text-align: center;"><strong>38.4</strong></td>
<td style="text-align: center;">38.0</td>
</tr>
<tr>
<td style="text-align: left;">Marathi</td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;">25.7</td>
<td style="text-align: center;"><strong>36.7</strong></td>
<td style="text-align: center;">35.5</td>
<td style="text-align: center;">34.6</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;"><strong>38.8</strong></td>
<td style="text-align: center;">37.9</td>
</tr>
<tr>
<td style="text-align: left;">Punjabi</td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;">26.9</td>
<td style="text-align: center;"><strong>38.3</strong></td>
<td style="text-align: center;">36.5</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;">29.9</td>
<td style="text-align: center;"><strong>37.4</strong></td>
<td style="text-align: center;">36.4</td>
</tr>
<tr>
<td style="text-align: left;">Romanian</td>
<td style="text-align: center;"><strong>43.5</strong></td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">42.3</td>
<td style="text-align: center;">41.5</td>
<td style="text-align: center;">42.0</td>
<td style="text-align: center;">38.7</td>
<td style="text-align: center;"><strong>42.4</strong></td>
<td style="text-align: center;">41.3</td>
</tr>
<tr>
<td style="text-align: left;">Slovak</td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">38.4</td>
<td style="text-align: center;"><strong>39.9</strong></td>
<td style="text-align: center;">38.8</td>
<td style="text-align: center;">39.2</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;"><strong>40.2</strong></td>
<td style="text-align: center;">39.3</td>
</tr>
<tr>
<td style="text-align: left;">Slovenian</td>
<td style="text-align: center;">31.7</td>
<td style="text-align: center;">26.5</td>
<td style="text-align: center;"><strong>34.7</strong></td>
<td style="text-align: center;">33.2</td>
<td style="text-align: center;">34.5</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;"><strong>38.4</strong></td>
<td style="text-align: center;">37.3</td>
</tr>
<tr>
<td style="text-align: left;">Swahili</td>
<td style="text-align: center;">35.0</td>
<td style="text-align: center;">27.4</td>
<td style="text-align: center;"><strong>42.6</strong></td>
<td style="text-align: center;">40.5</td>
<td style="text-align: center;">33.9</td>
<td style="text-align: center;">26.8</td>
<td style="text-align: center;"><strong>39.2</strong></td>
<td style="text-align: center;">37.9</td>
</tr>
<tr>
<td style="text-align: left;">Tajik</td>
<td style="text-align: center;">33.9</td>
<td style="text-align: center;">29.0</td>
<td style="text-align: center;"><strong>34.5</strong></td>
<td style="text-align: center;">33.3</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;">32.7</td>
<td style="text-align: center;"><strong>38.9</strong></td>
<td style="text-align: center;">38.1</td>
</tr>
<tr>
<td style="text-align: left;">Azerbaijani</td>
<td style="text-align: center;"><strong>25.0</strong></td>
<td style="text-align: center;">22.0</td>
<td style="text-align: center;">23.7</td>
<td style="text-align: center;">23.3</td>
<td style="text-align: center;">33.4</td>
<td style="text-align: center;">30.5</td>
<td style="text-align: center;"><strong>33.5</strong></td>
<td style="text-align: center;">33.3</td>
</tr>
<tr>
<td style="text-align: left;">Ukrainian</td>
<td style="text-align: center;"><strong>42.0</strong></td>
<td style="text-align: center;">40.1</td>
<td style="text-align: center;">41.7</td>
<td style="text-align: center;">41.4</td>
<td style="text-align: center;"><strong>41.7</strong></td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">40.7</td>
</tr>
<tr>
<td style="text-align: left;">Average</td>
<td style="text-align: center;">37.0</td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;"><strong>37.4</strong></td>
<td style="text-align: center;">36.6</td>
<td style="text-align: center;">38.9</td>
<td style="text-align: center;">35.7</td>
<td style="text-align: center;"><strong>39.4</strong></td>
<td style="text-align: center;">38.9</td>
</tr>
</tbody>
</table>

[^1]: <https://www.alibabacloud.com/help/en/model-studio/qwen-omni>

[^2]: Alphabetical order. \* denotes the corresponding author.
