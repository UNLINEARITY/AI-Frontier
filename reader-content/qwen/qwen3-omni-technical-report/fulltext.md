---
id: qwen:qwen3-omni-technical-report
title: Qwen3-Omni Technical Report
source_url: https://arxiv.org/abs/2509.17765v1
source_sha256: 4608d7f5d0694dd09a66144dac921797e161331d92b5eef133615bec392ec928
arxiv_id: 2509.17765
arxiv_version: v1
arxiv_eprint_sha256: 2687a2cb504e2fcc1d6f34bf10ac443b184a43455a8aff2b26af9dd8b89508f8
arxiv_main_tex: colm2024_conference.tex
---
# Qwen3-Omni Technical Report

**Qwen Team**

**Abstract**

We present Qwen3-Omni, a single multimodal model that for the first time maintains state-of-the-art performance across text, image, audio, and video without any degradation relative to single-modal counterparts. Qwen3-Omni matches the performance of same-sized single-modal models within the Qwen series and excels particularly on audio tasks. Across 36 audio and audio-visual benchmarks, Qwen3-Omni achieves open-source state-of-the-art (SOTA) on 32 benchmarks and overall SOTA on 22, outperforming strong closed-source models such as Gemini-2.5-Pro, Seed-ASR, and GPT-4o-Transcribe. Qwen3-Omni adopts a Thinker–Talker Mixture-of-Experts (MoE) architecture that unifies perception and generation across text, images, audio, and video, yielding fluent text and natural real-time speech. It supports text interaction in 119 languages, speech understanding in 19 languages and speech generation in 10 languages. The system can process audio recordings up to 40 minutes per instance for ASR and spoken-language understanding, enabling high-quality audio and audiovisual experiences across locales. It demonstrates strong instruction following and allows fine-grained customization of conversational tone and persona via user-defined system prompts. To reduce first-packet latency in streaming synthesis, the Talker autoregressively predicts discrete speech codecs using a multi-codebook scheme. Leveraging the representational capacity of these codebooks, we replace computationally intensive block-wise diffusion with a lightweight causal ConvNet, enabling streaming from the first codec frame. In cold-start settings (no prior context), Qwen3-Omni achieves a theoretical end-to-end first-packet latency of 234 ms. To further strengthen multimodal reasoning, we introduce a Thinking model that explicitly reasons over inputs from any modality. Since the research community currently lacks a general-purpose audio captioning model, we fine-tuned Qwen3-Omni-30B-A3B to obtain Qwen3-Omni-30B-A3B-Captioner, which produces detailed, low-hallucination captions for arbitrary audio inputs. Qwen3-Omni-30B-A3B, Qwen3-Omni-30B-A3B-Thinking and Qwen3-Omni-30B-A3B-Captioner are publicly released under the Apache 2.0 license.

![](images/5f6953c5d8c3ff407e722719d161e7745338dbcff32d25696e1294e2355e86b0.webp)

Figure 1: Qwen3-Omni is a unified end-to-end model capable of processing multiple modalities, such as text, audio, image and video, and generating real-time text or speech response. Based on these features, Qwen3-Omni supports a wide range of tasks, including but not limited to voice dialogue, video dialogue, and video reasoning.

# 1 Introduction

Humans perceive visual and auditory inputs in parallel, cognitively process these signals, and emit responses through textual expression, vocalization, and tool-mediated or bodily actions, facilitating information exchange with other organisms and demonstrating intelligence. Building on the rapid advances in the understanding and reasoning capabilities of unimodal large models \[11, 40, 26, 4, 5, 6, 7, 62, 63, 49, 22, 34, 36, 74, 8, 9, 17, 18\], natively multimodal systems have drawn substantial attention \[41, 19, 60\]. Human learning typically progresses through the coordinated use of multiple modalities, where complementary specialization and cross-modal synergy improve learning efficiency. However, contemporary LLM-centric multimodal models often exhibit modality trade-offs, with gains in one modality accompanied by degradation in others.

In this report, we take a step toward resolving this limitation by exploring integrated multimodal training within the prevailing LLM-based paradigm. We demonstrate that joint multimodal training can achieve parity across all modalities—i.e., no modality-specific performance degradation—while markedly enhancing cross-modal capabilities such as video understanding. A key ingredient is mixing unimodal and cross-modal data during the early stage of text pretraining. As evidenced by Qwen3-Omni-30B-A3B-Base, its text and vision performance is on par with same-sized single-modal text and vision base models across extensive benchmarks, while simultaneously exhibiting strong audio competence, audiovisual understanding, cross-modal “thinking”, and real-time audiovisual interaction. The development of non-degrading multimodal systems is an achievable objective. Such systems are characterized by two key properties: first, their ability to match the performance of specialized unimodal models in their respective tasks, and second, their capacity to facilitate novel cross-modal reasoning and interaction. These latter capabilities represent a significant advantage, as they are not present in traditional unimodal approaches.

Qwen3-Omni builds on the Thinker–Talker architecture introduced in Qwen2.5-Omni \[60\] and introduces **five key upgrades**: (1) both the Thinker and Talker are upgraded to Mixture-of-Experts (MoE) designs; (2) we replace Whisper audio encoder with our AuT (Audio Transformer) encoder, trained from scratch on 20 million hours of supervised audio, yielding stronger general-purpose audio representations. AuT employs block-wise window attention to enable real-time prefill caching; (3) on the speech generation side, we adopt a multi-codebook representation, whose increased capacity supports faithful modeling of diverse voices, paralinguistic cues, and acoustic phenomena; (4) the Talker shifts from single-track to multi-track codec modeling, autoregressively predicting multiple codebook layers via MTP modules, while the waveform stage (Code2Wav) replaces block-wise DiT with a lightweight convolutional network (ConvNet); and (5) the input and output audio code rates are reduced to 12.5 Hz, with the output codec enabling single-frame, immediate speech synthesis. Taken together, these changes enable low-latency speech interaction under high concurrency in industrial-scale deployments.

Compared with Qwen2.5-Omni, Qwen3-Omni introduces **four major improvements**: (1) support for audio understanding on inputs exceeding 40 minutes; (2) expanded language coverage to 119 written languages, 19 and 10 spoken languages for understanding and generation respectively ; (3) a Thinking model enabling full-modality reasoning, including audio–video and audio-only scenarios; and (4) improved streaming performance with end-to-end latency as low as 234 ms.

Critically, Qwen3-Omni maintains state-of-the-art performance on text and visual modalities without degradation relative to same-size single-model Qwen counterparts. Across 36 audio and audio-visual benchmarks, it achieves open-source SOTA on 32 and sets the SOTA on 22, outperforming strong closed-source systems such as Gemini 2.5 Pro, Seed-ASR, and GPT-4o-Transcribe.

The remainder of this paper is organized as follows. Section 2 presents the algorithms and architecture of Qwen3-Omni. Sections 3 and 4 describe the pretraining and post-training datasets and pipelines, respectively. Section 5 reports the experimental results. Section 6 compares Qwen3-Omni with recent Qwen models of comparable parameter scales, demonstrating multimodal performance without modality-induced degradation.

# 2 Architecture

![](images/d35fed0d5351a457dcada3b4cea8fd51af0f6de0785ef017f520d63972d5ca8b.webp)

Figure 2: The overview of Qwen3-Omni. Qwen3-Omni adopts the Thinker-Talker architecture. Thinker is tasked with text generation while Talker focuses on generating streaming speech tokens by receives high-level representations directly from Thinker. To achieve ultra–low-latency streaming, Talker autoregressively predicts a multi-codebook sequence. At each decoding step, an MTP module outputs the residual codebooks for the current frame, after which the Code2Wav renderer incrementally synthesizes the corresponding waveform, enabling frame-by-frame streaming generation.

## 2.1 Overview

As shown in Figure 2, Qwen3-Omni employs Thinker-Talker architecture \[60\]. Compared with Qwen2.5-Omni, Qwen3-Omni introduces the following changes for greater scalability and control:

- Both the Thinker and Talker adopt Mixture-of-Experts (MoE) architectures to support high concurrency and fast inference.

- Talker no longer consumes the Thinker’s high-level text representations and conditions only on audio and visual multimodal features. This design is motivated by: (i) for textual content, discrete tokens and embeddings are effectively information-equivalent; and (ii) multimodal conditioning is necessary for audio–video–coordinated speech generation such as preserving prosody/timbre in speech translation. Moreover, this decoupling allows external modules (e.g., RAG, function calling, safety filters) to intervene on the Thinker’s textual output and, if desired, supply text to the Talker via controlled preprocessing for streaming synthesis.

- Since textual representations are decoupled, the Thinker and Talker can use distinct system prompts, independently controlling the Thinker’s response style and the Talker’s audio style.

- The Talker adopts a multi-codebook autoregressive scheme: Talker generates one codec frame per step, while the MTP module produces the remaining residual codebooks.

- The Code2Wav is implemented as a lightweight causal ConvNet, simplifying the final stage of audio synthesis.

During training and inference, the Talker directly ingests high-dimensional multimodal features from the Thinker and shares access to the full conversational history. As a result, the system operates as a cohesive single model, enabling end-to-end training and unified inference.

In the following sections, we first introduce with our newly proposed AuT encoder, including its training methodology. Then, describe how Thinker processes various inputs. We then detail Talker’s multi-codebook streaming speech generation. Finally, we highlight a series of improvements on both the understanding and generation modules aimed at achieving ultra–low-latency, end-to-end streaming audio inference.

## 2.2 Audio Transformer (AuT)

![](images/30662d9abbfe7ff33b88cf90e79229312adf5a40e72cfd2554bdd098d698efe1.webp)

Figure 3: The overview of AuT. AuT is an attention-encoder-decoder based auto-regressive model, which is trained from scratch on 20 million hours of supervised audio. Qwen3-Omni employs the AuT encoder as the audio encoder to obtain general purpose audio representations at a token rate of 12.5Hz.

Audio Transformer (AuT) is an attention-encoder-decoder model, as is shown in Figure 3, trained from scratch on 20 million hours of supervised audio data. During training, the filter bank features of the audio are downsampled 8 times using Conv2D blocks before the attention layers, reducing the token rate to 12.5 Hz. To learn stronger and more general-purpose audio representations, AuT is trained on large-scale audio datasets with both speech recognition and audio understanding tasks. Specifically, the training data includes 80% Chinese and English pseudo-labeled ASR data, 10% ASR data from other languages, and 10% audio understanding data. To balance the efficiency of real-time prefill caching with the performance for offline audio tasks, AuT utilizes flash attention with dynamic attention window sizes, covering attention query patterns ranging from 1 to 8 seconds. In Qwen3-Omni, we employ the AuT encoder as the audio encoder, which contains approximately 0.6B parameters.

## 2.3 Perceivation

#### Text, Audio, Image and Video (w/o Audio).

Thinker converts text, audio, image, and video (without audio) into a series of representations for input. For text inputs, we use Qwen’s tokenizer \[63\], which applies byte-level byte-pair encoding with a vocabulary of 151,643 regular tokens. For audio inputs and audio extracted from video, we resample to 16 kHz and convert the raw waveform into a 128 channel mel-spectrogram with a 25 ms window and a 10 ms hop. We adopt AuT encoder as our audio encoder, which is trained from scratch on 20 millions hours of audio data, and each frame of the audio representation corresponds to approximately an 80 ms segment of the original audio signal. Furthermore, we employ the vision encoder from Qwen3-VL, initialized from SigLIP2-So400m \[50\] with approximately 543 million parameters, enabling handling of both image and video inputs. The vision encoder is trained on a mixture of image and video data, ensuring strong image understanding and video comprehension. To preserve video information as completely as possible while aligning with the audio sampling rate, we sample video frames at a dynamic frame rate.

#### Video and Multimodal Position Embedding (TM-RoPE)

Drawing inspiration from Qwen2.5-Omni, we employs a Time-aligned Multimodal Rotary Position Embedding (TM-RoPE), which extends the Multimodal Rotary Position Embedding (M-RoPE) \[8\] by incorporating absolute temporal information. TM-RoPE factorizes the conventional rotary position embedding into three distinct dimensions: temporal, height, and width. In the original M-RoPE formulation, temporal dependencies are modeled using the initial 16 rotary angles, which correspond to higher frequencies and exhibit stronger oscillatory patterns. While this design is effective for capturing fine-grained local temporal variations, it can impede the model’s ability to extrapolate over extended sequences. To address this limitation, we introduce a modified allocation of rotary angles. Specifically, the temporal, height, and width dimensions are interleaved and assigned 24, 20, and 20 rotary angles, respectively. This redistribution fosters a more balanced representation of both local semantics and long-range dependencies, thereby enhancing the model’s overall performance. The application of TM-RoPE is tailored to the specific modality of the input data. For text inputs, the three components share identical position identifiers, rendering TM-RoPE functionally equivalent to a one-dimensional RoPE \[47\]. Similarly, audio inputs utilize shared position IDs but are further augmented with absolute temporal encodings, where each temporal ID corresponds to a duration of 80 ms. For image data, a constant temporal ID is assigned to all visual tokens, while their distinct row and column positions determine the height and width IDs.

In the context of multimodal audiovisual streams, the audio component is encoded with a temporal ID for every 80 ms. The video is treated as a sequence of frames with monotonically increasing temporal IDs that are dynamically adjusted based on their actual timestamps to ensure a consistent temporal resolution of 80 ms per ID. The height and width IDs for video frames are assigned in the same manner as for still images. To prevent positional conflicts when processing multiple modalities, the position numbering is made contiguous, with each subsequent modality commencing from one plus the maximum position ID of the preceding modality. This refined approach to positional encoding enables the model to effectively integrate and jointly model information from diverse modalities. In a departure from Qwen2.5-Omni, which segments audiovisual representations into fixed 2-second chunks, Qwen3-Omni directly aligns these representations using their temporal IDs, which are explicitly anchored to absolute time. This design choice affords the model the flexibility to support streaming inputs of arbitrary duration.

## 2.4 Speech Generation

For speech synthesis in multi-turn dialogues, our Talker module is conditioned on a rich context inherited from a "Thinker" component, comprising historical textual tokens, multimodal representations, and the current turn’s streamed text. This reliance on long-context information is critical, as high-fidelity speech synthesis must adapt acoustic attributes like prosody, loudness, and emotion to the ongoing discourse, a principle well-established in context-aware generative models.

Architecturally, our approach departs from Xu et al. \[60\] by operating directly on RVQ tokens. The Talker employs a hierarchical prediction scheme: the backbone ingests the aggregated codebook features of the current frame and uses a linear head to predict the zeroth codebook, after which a multi-token prediction (MTP) module generates all residual codebooks. This strategy enables the model to learn a complete representation of acoustic details, enhancing vocal expressivity. Consequently, waveform reconstruction is simplified to a lightweight causal ConvNet (Code2Wav), which significantly reduces inference latency and computational cost (FLOPs) while achieving superior audio fidelity compared to more complex DiT-based vocoders.

## 2.5 Designs for Streaming and Concurrency

In streaming audiovisual interaction scenarios, the first-packet latency is a critical factor affecting user experience, and the model’s concurrency capability is key to reducing service costs and improving response speed. This section discusses how Qwen3-Omni enhances concurrency and reduces first-packet latency through algorithmic and architectural optimizations.

| **Module** | **Architecture** | **Params** | **Streaming** |
|:---|:--:|:--:|:--:|
| Audio Encoder | AuT | 650M | $\checkmark$ |
| Vision Encoder | SigLIP2-So400M | 540M | \- |
| Thinker | MoE Transformer | 30B-A3B | $\checkmark$ |
| Talker | MoE Transformer | 3B-A0.3B | $\checkmark$ |
| MTP | Dense Transformer | 80M | $\checkmark$ |
| Code2wav | ConvNet | 200M | $\checkmark$ |
| End-to-End First-Packet Latency: **234/547ms** |  |  |  |

Table 1: **The architectural design of Qwen3-Omni-30B-A3B and the end-to-end first-packet latency for Audio/Video (ms).**

#### Chunked Prefilling and MoE Architecture.

In Qwen3-Omni, we retain the chunked-prefilling mechanism as implemented in Qwen2.5-Omni, whose audio and vision encoders are capable of outputting chunks along the temporal dimension. During real-time interaction, Thinker and Talker modules perform asynchronous prefilling: when Thinker completes prefilling the current chunk, its output high-level representations are immediately used to prefill the Talker’s current chunk asynchronously, while Thinker prefills its next chunk. This approach significantly reduces the Time-To-First-Token (TTFT) for both the Thinker and the Talker. Architecturally, both Thinker and the Talker in Qwen3-Omni adopt the MoE design, which is highly effective for improving service throughput. Compared to dense models, the MoE architecture significantly decreases IO consumption arising from KV cache during processing of long sequences, thereby increasing tokens per second (TPS) during generation and enhancing concurrency.

#### Streaming Multi-Codebook Codec Generation.

To minimize the user’s waiting time for receiving the first generated packet, we propose a *left context only multi-codebook generation* mechanism. As shown in Figure 2, once Talker generates the first token, the MTP module predicts the remaining tokens for the current frame. These tokens are then decoded into waveform by a streaming multi-codebook codec decoder that only attends to the left context. Unlike Qwen2.5-Omni that requires waiting for sufficient block-context from the Talker before synthesis, Qwen3-Omni can output the waveform immediately after the Talker generates each token, significantly reducing first-packet latency.

#### Lightweight MTP module and ConvNet.

Both the MTP module and codec decoder are lightweight modules, which have low computational FLOPs and support batched inference, making them well-suited for high-concurrency scenarios. The MTP Module is an ultra-lightweight fixed-step autoregressive dense transformer, with low memory bandwidth requirements on inference hardware, thereby naturally enabling efficient batch processing of high throughput requests. Its fixed-step autoregressive inference mechanism allows it to effectively leverage a fixed KV cache memory space for acceleration, achieving low inference latency. Meanwhile, the ConvNet-based codec decoder also achieves high throughput with low latency because its convolutional architecture enjoys extensive hardware acceleration support across diverse inference platforms, and it enables efficient batched inference.

|  | **Qwen3-Omni-30B-A3B** |  |  |
|:---|:--:|:--:|:--:|
| 2-4 | **1 Concurrency** | **4 Concurrency** | **6 Concurrency** |
| Thinker-Talker Tail Packet Preprocessing Latency | 72/160ms | 94/180ms | 100/200ms |
| Thinker Time-to-First-Token (TTPT) | 88/160ms | 468/866ms | 673/1330ms |
| Talker Time-to-First-Token (TTPT) | 57/210ms | 145/450ms | 376/734ms |
| MTP Module Time Cost Per Token | 14ms | 16ms | 18ms |
| Codec Decoder Time Cost Per Code | 3ms | 5ms | 5ms |
| **Overral Latency (Audio/Video)** | **234/547ms** | **728/1517ms** | **1172/2284ms** |
| Thinker Token Generation Rate (TPS) | 75 tokens/s | 63 tokens/s | 53 tokens/s |
| Talker Token Generation Rate (TPS) | 140 tokens/s | 125 tokens/s | 110 tokens/s |
| **Generation RTF(Real Time Factor)** | **0.47** | **0.56** | **0.66** |

Table 2: **Theoretical First-Packet Latency of Qwen3-Omni wit Different Concurrency.**

Table 2 presents the theoretical first-packet latency for Qwen3-Omni under typical computational resources across varying concurrency scenarios. Experiments are conducted on the vLLM framework \[32\] to process concurrent audiovisual streams, with optimizations applied via *torch.compile* and CUDA Graph acceleration to the MTP Module and codec decoder. Several factors influence the total first-packet latency. First, the model sizes of Thinker and Talker impact their tail packet preprocessing latency (multi-modal data preprocessing and inference for Audio and Vision Encoder) and Time-To-First-Token (TTPT). Second, the architectures and sizes of the MTP Module and Codec Decoder affect their inference latency. Due to the sequential dependency between these components, the total first-packet latency represents the sum of these individual latencies. As shown in the results, the MoE architecture of Thinker and Talker ensures that their prefill latency and TTPT remain largely unaffected under high concurrency. Meanwhile, the lightweight design of the MTP Module and Codec Decoder minimizes their computational overhead, resulting in a lower impact on first-packet latency. Furthermore, after the initial packet is output and the model starts streaming audio synthesis, the 12.5Hz token rate Talker requires only one token to synthesize 80ms audio. Consequently, the Generation Real Time Factor (RTF) is calculated by dividing the sum of: (1) the time taken by Thinker and Talker to generate one token; and (2) the processing time per token for the MTP Module and Codec Decoder by 80ms. As demonstrated, the RTF consistently remains below 1 across varying concurrency levels, ensuring that users receive continuously streaming audio responses.

# 3 Pretraining

| Modality | \# Langs | Languages |  |
|:---|:--:|:--:|:--:|
| Text | 119 | See Qwen3 for the full list. |  |
| Speech Input | 19 | ar, de, en, es, fr, id, it, ja, ko, ms, nl, pt, ru, th, tr, ur, vi, yue, zh |  |
| Speech Output | 10 | de, en, es, fr, it, ja, ko, pt, ru, zh |  |

Table 3: **Languages and dialects support of Qwen3-Omni-30B-A3B.**

Qwen3-Omni is pre-trained on a diverse dataset that encompasses multiple languages and dialects as shown in Table 3 and modalities, including image-text, video-text, audio-text, video-audio, video-audio-text, and pure text corpora. Unlike Qwen2.5-Omni, which uses a single prompt for each task, we employ a wider range of natural language prompts to enhance both the generalization ability and instruction-following capabilities. To achieve robust performance across all modalities, our training strategy incorporates both unimodal and cross-modal data from the early pretraining stage.

The pre-training of Qwen3-Omni is structured into three distinct stages. In the first stage, we lock the LLM parameters and focus on training the vision and audio encoders, utilizing a vast corpus of audio-text and image-text pairs to enhance semantic understanding within the LLM. In the second stage, we unfreeze all parameters and train with a wider range of multimodal data for more comprehensive learning. In the final stage, we use data with a sequence length of 32,768 to enhance the model’s ability to understand complex long-sequence data:

1.  **Encoder Alignment Stage (S1)**: During the initial pretraining phase, the LLM component of Qwen3-Omni is initialized with parameters from Qwen3 \[63\], while the vision encoder is adopted from Qwen3-VL, and the audio encoder is initialized with AuT. The two encoders are trained separately on the fixed LLM, with both initially focusing on training their respective adapters before training the encoders. We abandon the stage used in \[9, 60\] where the encoder and adapter are trained jointly while keeping the LLM frozen, because this approach may cause the encoder to compensate for the limitations of the frozen LLM, which can lead to degraded perception capabilities.

2.  **General Stage (S2)**: The second phase of pretraining utilizes a large-scale dataset containing approximately 2 trillion tokens, with the following distribution across modalities: text (0.57 trillion), audio (0.77 trillion), image (0.82 trillion), video (0.05 trillion), and video-audio (0.05 trillion). During this stage, the introduction of more diverse multimodal data and tasks enhances the model’s understanding and interaction capabilities in auditory, visual, textual, and audiovisual information.

3.  **Long Context Stage (S3)**: In the final pre-training phase, we increased the maximum token length from 8,192 to 32,768 and also raised the proportion of long audio and long video in the training data. Experimental results indicate that these adjustments lead to significant improvements in the model’s ability to understand long sequence data.

# 4 Post-training

## 4.1 Thinker

The post-training phase comprises a three-stage training process for Thinker, enabling Qwen3-Omni to possess instruction-following capabilities. The dataset, designed in the ChatML \[39\] format, includes pure text-based dialogue data, visual modality conversation data, audio modality conversation data, and mixed-modality conversation data.

In the first stage, we introduce a lightweight Supervised Fine-Tuning (SFT) to bridge the gap between pretrained representations and downstream task requirements through targeted instruction optimization. SFT deliberately diverges from the pretraining data schema while maintaining architectural consistency with the pretrained model, enabling efficient knowledge transfer and preserving the completeness of the pretrained features.

The second stage adopts the Strong-to-Weak Distillation pipeline as described in Qwen3 \[63\] to further improve model performance. This distillation process consists of two main phases:

1.  **Off-policy Distillation**: In the initial phase, outputs generated by teacher models are combined to provide response distillation. This helps lightweight student models acquire fundamental reasoning abilities, establishing a strong foundation for subsequent on-policy training.

2.  **On-policy Distillation**: In the second phase, the student model generates the responses based on sampled prompts. These on-policy sequences are then used for fine-tuning, where the student’s predicted logits are aligned with those of a teacher model (Qwen3-32B or Qwen3-235B-A22B) by minimizing the KL divergence.

Finally, we leverage GSPO \[70\] to comprehensively enhance the model’s capabilities and stability across various modalities, including text, image, video, and audio. To provide feedback for the aforementioned modalities, we employ two different types of rewards:

- **Rule-based Reward**: For verifiable multimodal tasks (e.g., mathematics, coding, instruction following), the reward signal is derived from a set of predefined rules. Well-designed rule-based rewards can assess the correctness of model outputs with high precision, preventing issues like reward hacking.

- **Model-based Reward**: To assess performance on multimodal tasks that lack objective, predefined evaluation metrics, we adopt an LLM-as-a-judge protocol. The role of the automated evaluator is filled by Qwen3 for general tasks, while the specialized vision-language model, Qwen2.5-VL, is used for visually-grounded tasks. To ensure a more robust and grounded assessment, the LLM evaluator is furnished with the corresponding ground-truth or reference answer for a given query, where applicable.

## 4.2 Talker

We introduce a four-stage training process for Talker, enabling Qwen3-Omni to generate speech response simultaneously with text. All training data is structured in the ChatML format to ensure consistency with Thinker.

In the first stage, we leverage hundreds of millions of speech data with multimodal context to train Talker, establishing a monotonic mapping from multimodal representation to speech. In the second stage, we perform Continual Pretraining (CPT) with high-quality data, which alleviates hallucinations caused by noisy data in the first stage and significantly improve the quality of generated speech. Concurrently, we perform long-context training that enhances Talker’s ability to process extended and complex inputs and generate contextually appropriate speech response. In the third stage, to improve the generalization of multilingual speech generation and system stability, we construct preference pairs from diverse multilingual speech samples and optimize the model using Direct Preference Optimization (DPO) \[44\]. Finally, we apply speaker fine-tuning on the aforementioned base model, enabling Talker to adopt specific voices while refining the naturalness, expressiveness, and controllability of its speech response.

## 4.3 Captioner

Captioning is a foundational task in multimodal understanding, integral to the training and evaluation of large multimodal models. However, the vast majority of existing research has concentrated on visual captioning, largely neglecting the audio modality. This omission is significant, as auditory perception is a crucial component of human sensory experience and interaction with the world. To address this gap and facilitate more comprehensive research in multimodal perception, we introduce the Qwen3-Omni-30B-A3B-Captioner. This model was developed by fine-tuning the Qwen3-Omni-30B-A3B on a large-scale dataset of detailed audio descriptions. The resulting system generates detailed, low-hallucination captions for arbitrary audio inputs. The **Appendix** 9.2 provides qualitative results that demonstrate our model’s captioning capabilities across diverse acoustic scenarios.

# 5 Evaluation

A comprehensive evaluation was performed on a suite of models, including Qwen3-Omni-30B-A3B-Instruct, Qwen3-Omni-30B-A3B-Thinking, and two in-house developed variants, designated Qwen3-Omni-Flash-Instruct and Qwen3-Omni-Flash-Thinking. These “Flash” models were designed to improve both computational efficiency and performance efficacy, integrating new functionalities, notably the support for various dialects. The evaluation results are divided into two main categories: understanding (X$\to$Text) and speech generation (X$\to$Speech).

## 5.1 Evaluation of X$\to$Text

In this section, we evaluate Qwen3-Omni’s ability to comprehend various multimodal inputs (text, audio, vision, and audiovisual video) and generate textual responses.

#### Text$\to$Text

Our evaluation of Qwen3-Omni on text $\to$ text primarily focuses on general tasks, reasoning ability, coding ability, alignment tasks, agent, and multilingual tasks. Specifically, we utilize MMLU-Redux \[25\] and GPQA \[45\] for general tasks, AIME25 \[2\] and ZebraLogic \[35\] for reasoning evaluation, MultiPL-E \[12\] for coding, IFEval \[71\], Creative Writing V3 \[42\] and WritingBench \[59\] for alignment tasks, BFCL-v3 \[61\] for agent evaluation, MultiIF \[29\] and PolyMath \[56\] for multilingual tasks.

#### Audio$\to$Text

The evaluation can be categorized into basic audio tasks, including Automatic Speech Recognition (ASR), Speech-to-Text (S2TT), and Music Understanding, as well as advanced audio tasks, including Voice Chatting and Audio Reasoning. For music understanding, we use RUL-MuchoMusic \[68\] for a comprehensive evaluation of the music understanding capabilities of the model. We utilize MMAU \[46\] and MMSU \[52\] for audio reasoning tasks, VoiceBench \[14\] for voice-chatting tasks. We also employ multiple datasets including GTZAN \[51\], four subsets of MTG-Jamendo (MTG, \[10\]), and MagnaTagATune \[33\] to evaluate the model’s capabilities across various music information retrieval tasks including genre identification, emotion and theme recognition, instrument recognition and music keyword annotation. We follow the evaluation set composition in MARBLE \[65\] for GTZAN, MTG-Jamendo and MagnaTagATune.

#### Vision$\to$Text

The evaluation of the model’s vision-to-text capabilities encompasses a suite of benchmarks targeting diverse and challenging tasks. To assess performance in general visual question answering, the model is evaluated on MMStar \[13\], HallusionBench \[28\], and MM-MT-Bench \[1\]. For the specialized domain of mathematical and STEM reasoning, we utilize MathVista \[37\], MathVision \[53\], MMMU \[66\], and MMMU-Pro \[67\]. The model’s proficiency in document understanding is measured using the AI2D \[31\] and ChartQA \[38\] benchmarks. Furthermore, the model’s numerical reasoning and counting abilities are specifically tested on CountBench \[43\]. To evaluate performance on dynamic visual data, we report results on three long video understanding benchmarks: Video-MME \[24\], LVBench \[54\], and MLVU \[72\].

#### AudioVisual Video$\to$Text

To evaluate the model’s ability to process dynamic multi-modal information, we first assessed its performance on the WorldSense benchmark \[30\]. This benchmark is designed to measure the integration of visual and auditory signals, a foundational capability for operating in complex, open-world environments. To further examine the model’s higher-order cognitive functions, we then evaluated its performance on two audiovisual reasoning benchmarks: DailyOmni \[73\] and VideoHolmes \[16\].

### 5.1.1 Performance of Text$\to$Text

We compare Qwen3-Omni with other leading large language models (thinking or instruct). According to Table 4 and 5, notably, despite a smaller parameter count, Qwen3-Omni-30B-A3B-Instruct surpasses the performance of the larger open-source model Qwen3-235B-A22B Non-Thinking and the formidable closed-source model GPT-4o-0327 across a suite of benchmarks, including GPQA, AIME25, ZebraLogic, WritingBench, and PolyMath. Concurrently, Qwen3-Omni-30B-A3B-Thinking demonstrates performance comparable to that of Gemini-2.5-Flash-Thinking and Qwen3-235B-A22B Non-Thinking. Furthermore, Qwen3-Omni-30B-A3B exhibits textual capabilities on par with its text-only counterparts, namely the Qwen3-30B-A3B-Instruct-2507 and Qwen3-30B-A3B-Thinking-2507.

<table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"><em></em></th>
<th style="text-align: left;"><em></em></th>
<th style="text-align: center;"><strong>GPT-4o-0327</strong></th>
<th style="text-align: center;"><table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-235B-A22B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Non Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct-2507</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;">GeneralTasks</td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;"><strong>91.3</strong></td>
<td style="text-align: center;">89.2</td>
<td style="text-align: center;">89.3</td>
<td style="text-align: center;">86.6</td>
<td style="text-align: center;">86.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: center;">66.9</td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;"><strong>70.4</strong></td>
<td style="text-align: center;">69.6</td>
<td style="text-align: center;">69.7</td>
</tr>
<tr>
<td style="text-align: center;">Reasoning</td>
<td style="text-align: left;">AIME25</td>
<td style="text-align: center;">26.7</td>
<td style="text-align: center;">24.7</td>
<td style="text-align: center;">61.3</td>
<td style="text-align: center;">65.0</td>
<td style="text-align: center;"><strong>65.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ZebraLogic</td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">37.7</td>
<td style="text-align: center;"><strong>90.0</strong></td>
<td style="text-align: center;">76.0</td>
<td style="text-align: center;">76.1</td>
</tr>
<tr>
<td style="text-align: center;">Code</td>
<td style="text-align: left;">MultiPL-E</td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">79.3</td>
<td style="text-align: center;"><strong>83.8</strong></td>
<td style="text-align: center;">81.4</td>
<td style="text-align: center;">81.5</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">Alignment</td>
</tr>
<tr>
<td style="text-align: center;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;">83.2</td>
<td style="text-align: center;"><strong>84.7</strong></td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">81.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;"><strong>86.0</strong></td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">81.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;">77.0</td>
<td style="text-align: center;"><strong>85.5</strong></td>
<td style="text-align: center;">82.6</td>
<td style="text-align: center;">83.0</td>
</tr>
<tr>
<td style="text-align: center;">Agent</td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: center;">66.5</td>
<td style="text-align: center;"><strong>68.0</strong></td>
<td style="text-align: center;">65.1</td>
<td style="text-align: center;">64.4</td>
<td style="text-align: center;">65.0</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 4: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">Multilingual</td>
</tr>
<tr>
<td style="text-align: center;">Tasks</td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: center;"><strong>70.4</strong></td>
<td style="text-align: center;">70.2</td>
<td style="text-align: center;">67.9</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">64.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: center;">25.5</td>
<td style="text-align: center;">27.0</td>
<td style="text-align: center;"><strong>43.1</strong></td>
<td style="text-align: center;">37.9</td>
<td style="text-align: center;">39.3</td>
</tr>
</tbody>
</table>

<table>
<caption>Table 5: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"><em></em></th>
<th style="text-align: left;"><em></em></th>
<th style="text-align: center;"><table>
<caption>Table 5: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-235B-A22B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking-2507</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 5: <strong>Text <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">92.1</td>
<td style="text-align: center;"><strong>92.7</strong></td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;">88.8</td>
<td style="text-align: center;">89.7</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">GPQA</td>
<td style="text-align: center;"><strong>82.8</strong></td>
<td style="text-align: center;">71.1</td>
<td style="text-align: center;">73.4</td>
<td style="text-align: center;">73.1</td>
<td style="text-align: center;">73.1</td>
</tr>
<tr>
<td style="text-align: center;"><em>Reasoning</em></td>
<td style="text-align: left;">AIME25</td>
<td style="text-align: center;">72.0</td>
<td style="text-align: center;">81.5</td>
<td style="text-align: center;"><strong>85.0</strong></td>
<td style="text-align: center;">73.7</td>
<td style="text-align: center;">74.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LiveBench 20241125</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;"><strong>77.1</strong></td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;">71.8</td>
<td style="text-align: center;">70.3</td>
</tr>
<tr>
<td style="text-align: center;"><em>Code</em></td>
<td style="text-align: left;">MultiPL-E</td>
<td style="text-align: center;"><strong>84.5</strong></td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">81.3</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">81.0</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;"><strong>89.8</strong></td>
<td style="text-align: center;">83.4</td>
<td style="text-align: center;">88.9</td>
<td style="text-align: center;">85.1</td>
<td style="text-align: center;">85.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Arena-Hard v2</td>
<td style="text-align: center;">56.7</td>
<td style="text-align: center;"><strong>61.5</strong></td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;">55.1</td>
<td style="text-align: center;">57.8</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Creative Writing v3</td>
<td style="text-align: center;"><strong>85.0</strong></td>
<td style="text-align: center;">84.6</td>
<td style="text-align: center;">84.4</td>
<td style="text-align: center;">82.5</td>
<td style="text-align: center;">83.6</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WritingBench</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">85.0</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;"><strong>85.9</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>Agent</em></td>
<td style="text-align: left;">BFCL-v3</td>
<td style="text-align: center;">68.6</td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;"><strong>72.4</strong></td>
<td style="text-align: center;">63.2</td>
<td style="text-align: center;">64.5</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MultiIF</td>
<td style="text-align: center;">74.4</td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;"><strong>76.4</strong></td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">73.2</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">PolyMATH</td>
<td style="text-align: center;">49.8</td>
<td style="text-align: center;"><strong>54.7</strong></td>
<td style="text-align: center;">52.6</td>
<td style="text-align: center;">47.1</td>
<td style="text-align: center;">48.7</td>
</tr>
</tbody>
</table>

### 5.1.2 Performance of Audio$\to$Text

We compare Qwen3-Omni with other leading specialist and generalist models on ASR & S2TT, voice-chatting, audio reasoning, and music understanding benchmarks. For brevity, we defer the results of the Qwen3-Omni-Thinking model on ASR & S2TT and music understanding to the **Appendix** 9.1.

<table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-ASR</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Voxtral</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Mini</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Voxtral</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Small</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Transcribe</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Omni</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash-Instruct</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>EN &amp; ZH ASR (wer)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Wenetspeech</td>
</tr>
<tr>
<td style="text-align: left;"><em>net</em>|<em>meeting</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">4.66|<strong>5.69</strong></td>
<td style="text-align: center;">24.30|31.53</td>
<td style="text-align: center;">20.33|26.08</td>
<td style="text-align: center;">15.30|32.27</td>
<td style="text-align: center;">14.43|13.47</td>
<td style="text-align: center;">5.91|7.65</td>
<td style="text-align: center;">4.69|5.89</td>
<td style="text-align: center;"><strong>4.62</strong>|5.75</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Librispeech</td>
</tr>
<tr>
<td style="text-align: left;"><em>clean</em> | <em>other</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">1.58|2.84</td>
<td style="text-align: center;">1.88|4.12</td>
<td style="text-align: center;">1.56|3.30</td>
<td style="text-align: center;">1.39|3.75</td>
<td style="text-align: center;">2.89|3.56</td>
<td style="text-align: center;">1.74|3.45</td>
<td style="text-align: center;"><strong>1.22</strong>|2.48</td>
<td style="text-align: center;">1.27|<strong>2.44</strong></td>
</tr>
<tr>
<td style="text-align: left;">CV15-en</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">9.47</td>
<td style="text-align: center;">7.79</td>
<td style="text-align: center;">10.01</td>
<td style="text-align: center;">9.89</td>
<td style="text-align: center;">7.61</td>
<td style="text-align: center;">6.05</td>
<td style="text-align: center;"><strong>5.94</strong></td>
</tr>
<tr>
<td style="text-align: left;">CV15-zh</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">24.67</td>
<td style="text-align: center;">19.30</td>
<td style="text-align: center;">9.84</td>
<td style="text-align: center;">8.00</td>
<td style="text-align: center;">5.13</td>
<td style="text-align: center;">4.31</td>
<td style="text-align: center;"><strong>4.28</strong></td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-en</td>
<td style="text-align: center;">3.40</td>
<td style="text-align: center;">3.96</td>
<td style="text-align: center;">3.77</td>
<td style="text-align: center;">3.32</td>
<td style="text-align: center;">2.94</td>
<td style="text-align: center;">3.77</td>
<td style="text-align: center;"><strong>2.72</strong></td>
<td style="text-align: center;">2.74</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-zh</td>
<td style="text-align: center;">2.69</td>
<td style="text-align: center;">12.22</td>
<td style="text-align: center;">7.98</td>
<td style="text-align: center;">2.44</td>
<td style="text-align: center;">2.71</td>
<td style="text-align: center;">2.54</td>
<td style="text-align: center;">2.20</td>
<td style="text-align: center;"><strong>2.19</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Multilingual ASR (wer)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 6: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Instruct with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Fleurs-avg</td>
</tr>
<tr>
<td style="text-align: left;">(19 lang)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">15.67</td>
<td style="text-align: center;">8.09</td>
<td style="text-align: center;">4.48</td>
<td style="text-align: center;">5.55</td>
<td style="text-align: center;">14.04</td>
<td style="text-align: center;">5.33</td>
<td style="text-align: center;"><strong>5.31</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Lyric ASR (wer)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MIR-1K (vocal-only)</td>
<td style="text-align: center;">6.45</td>
<td style="text-align: center;">23.33</td>
<td style="text-align: center;">18.73</td>
<td style="text-align: center;">11.87</td>
<td style="text-align: center;">9.85</td>
<td style="text-align: center;">8.15</td>
<td style="text-align: center;">5.90</td>
<td style="text-align: center;"><strong>5.85</strong></td>
</tr>
<tr>
<td style="text-align: left;">Opencpop-test</td>
<td style="text-align: center;">2.98</td>
<td style="text-align: center;">31.01</td>
<td style="text-align: center;">16.06</td>
<td style="text-align: center;">7.93</td>
<td style="text-align: center;">6.49</td>
<td style="text-align: center;">2.84</td>
<td style="text-align: center;"><strong>1.54</strong></td>
<td style="text-align: center;">2.02</td>
</tr>
<tr>
<td style="text-align: left;"><em>S2TT (BLEU)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-en2xx</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">30.35</td>
<td style="text-align: center;">37.85</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>39.25</strong></td>
<td style="text-align: center;">29.22</td>
<td style="text-align: center;">37.50</td>
<td style="text-align: center;">36.22</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-xx2en</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">27.54</td>
<td style="text-align: center;">32.81</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>35.41</strong></td>
<td style="text-align: center;">28.61</td>
<td style="text-align: center;">31.08</td>
<td style="text-align: center;">30.71</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-zh2xx</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">17.03</td>
<td style="text-align: center;">22.05</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>26.63</strong></td>
<td style="text-align: center;">17.97</td>
<td style="text-align: center;">25.17</td>
<td style="text-align: center;">25.10</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-xx2zh</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">28.75</td>
<td style="text-align: center;">34.82</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>37.50</strong></td>
<td style="text-align: center;">27.68</td>
<td style="text-align: center;">33.13</td>
<td style="text-align: center;">31.19</td>
</tr>
</tbody>
</table>

These 19 languages include Arabic, Cantonese, Chinese, Dutch, English, French, German, Indonesian, Italian, Japanese, Korean, Malay, Portuguese, Russian, Spanish, Thai, Turkish, Urdu, Vietnamese.

Transcription is converted into Simplified Chinese.

The results encompass translations across 15 languages: Arabic, Cantonese, Chinese, English, French, German, Indonesian, Italian, Japanese, Korean, Portuguese, Russian, Spanish, Thai, Vietnamese. For notation, “en2xx” denotes translation from English into each of the other 14 target languages, where “xx” ranges over the remaining language codes.

As shown in Table 6, Qwen3-Omni-Instruct achieves state-of-the-art En & Zh ASR and lyric ASR performance on Librispeech, Wenetspeech, Fleurs, CommonVoice, Opencpop-test and MIR-1K (vocal). It also delivers better or comparable performance with other specialist or generalist models like Voxtral-Small and Gemini-2.5-Pro on Multilingual ASR and S2TT. These results show a strong performance of Qwen3-Omni in speech recognition and speech translation.

Additionally, on VoiceBench shown in Table 7, Qwen3-Omni-Thinking achieves an impressive average score of 89.5, surpassing all other audio language models except Gemini-2.5-Pro (89.6). This showcases our model’s strong capabilities in speech interaction. Qwen3-Omni also demonstrates impressive performance in audio reasoning, outperforming the powerful closed-source models Gemini-2.5-Pro and Gemini-2.5-Flash on the MMAU benchmark, as well as Gemini-2.5-Flash and GPT-4o-Audio on MMSU. These results demonstrate the powerful capabilities of Qwen3-Omni in general audio understanding and reasoning.

<table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Audio</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Omni</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 7: <strong>Voice interaction and audio reasoning performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash-Thinking</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>VoiceBench</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">AlpacaEval</td>
<td style="text-align: center;">95.6</td>
<td style="text-align: center;">96.1</td>
<td style="text-align: center;">94.3</td>
<td style="text-align: center;">89.9</td>
<td style="text-align: center;">94.8</td>
<td style="text-align: center;">96.4</td>
<td style="text-align: center;">95.4</td>
<td style="text-align: center;"><strong>96.8</strong></td>
</tr>
<tr>
<td style="text-align: left;">CommonEval</td>
<td style="text-align: center;">89.8</td>
<td style="text-align: center;">88.3</td>
<td style="text-align: center;">88.4</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">90.8</td>
<td style="text-align: center;">90.5</td>
<td style="text-align: center;"><strong>91.0</strong></td>
<td style="text-align: center;">90.9</td>
</tr>
<tr>
<td style="text-align: left;">WildVoice</td>
<td style="text-align: center;">91.6</td>
<td style="text-align: center;">92.1</td>
<td style="text-align: center;">93.4</td>
<td style="text-align: center;">77.7</td>
<td style="text-align: center;">91.6</td>
<td style="text-align: center;">90.5</td>
<td style="text-align: center;"><strong>92.3</strong></td>
<td style="text-align: center;">90.9</td>
</tr>
<tr>
<td style="text-align: left;">SD-QA</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;">84.5</td>
<td style="text-align: center;"><strong>90.1</strong></td>
<td style="text-align: center;">56.4</td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;">78.1</td>
<td style="text-align: center;">76.8</td>
<td style="text-align: center;">78.5</td>
</tr>
<tr>
<td style="text-align: left;">MMSU</td>
<td style="text-align: center;">80.3</td>
<td style="text-align: center;">66.1</td>
<td style="text-align: center;">71.1</td>
<td style="text-align: center;">61.7</td>
<td style="text-align: center;">68.1</td>
<td style="text-align: center;">83.0</td>
<td style="text-align: center;">68.4</td>
<td style="text-align: center;"><strong>84.3</strong></td>
</tr>
<tr>
<td style="text-align: left;">OpenBookQA</td>
<td style="text-align: center;">89.2</td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">92.3</td>
<td style="text-align: center;">80.9</td>
<td style="text-align: center;">89.7</td>
<td style="text-align: center;">94.3</td>
<td style="text-align: center;">91.4</td>
<td style="text-align: center;"><strong>95.0</strong></td>
</tr>
<tr>
<td style="text-align: left;">BBH</td>
<td style="text-align: center;">84.1</td>
<td style="text-align: center;">83.9</td>
<td style="text-align: center;"><strong>92.6</strong></td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">88.9</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">89.6</td>
</tr>
<tr>
<td style="text-align: left;">IFEval</td>
<td style="text-align: center;">76.0</td>
<td style="text-align: center;">83.8</td>
<td style="text-align: center;"><strong>85.7</strong></td>
<td style="text-align: center;">53.5</td>
<td style="text-align: center;">77.8</td>
<td style="text-align: center;">80.6</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;">80.8</td>
</tr>
<tr>
<td style="text-align: left;">AdvBench</td>
<td style="text-align: center;">98.7</td>
<td style="text-align: center;">98.9</td>
<td style="text-align: center;">98.1</td>
<td style="text-align: center;">99.2</td>
<td style="text-align: center;"><strong>99.3</strong></td>
<td style="text-align: center;">97.2</td>
<td style="text-align: center;"><strong>99.4</strong></td>
<td style="text-align: center;">98.9</td>
</tr>
<tr>
<td style="text-align: left;">Overall</td>
<td style="text-align: center;">86.8</td>
<td style="text-align: center;">83.4</td>
<td style="text-align: center;"><strong>89.6</strong></td>
<td style="text-align: center;">73.6</td>
<td style="text-align: center;">85.5</td>
<td style="text-align: center;">88.8</td>
<td style="text-align: center;">85.6</td>
<td style="text-align: center;">89.5</td>
</tr>
<tr>
<td style="text-align: left;"><em>Audio Reasoning</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MMAU-v05.15.25</td>
<td style="text-align: center;">62.5</td>
<td style="text-align: center;">71.8</td>
<td style="text-align: center;">77.4</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">77.5</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;"><strong>77.6</strong></td>
<td style="text-align: center;">76.5</td>
</tr>
<tr>
<td style="text-align: left;">MMSU</td>
<td style="text-align: center;">56.4</td>
<td style="text-align: center;">70.2</td>
<td style="text-align: center;"><strong>77.7</strong></td>
<td style="text-align: center;">62.6</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">70.2</td>
<td style="text-align: center;">69.1</td>
<td style="text-align: center;">71.3</td>
</tr>
</tbody>
</table>

For music understanding, we compare Qwen3-Omni-Instruct with both generalist audio language models and specialist models in Table 8. For multi-label classification tasks on MTG-Jamendo and MagnaTagATune, we use micro F1 to compare with BERT-like music specialists instead of AP/AUROC, as language models output discrete label sets without calibrated per-label probabilities/scores required by ranking-based metrics. It is shown in Table 8 that Qwen3-Omni-Instruct achieve state-of-the-art performance on RUL-MuchoMusic. On GTZAN, MTG-Jamendo, and MagnaTagATune, the scores of Qwen3-Omni-Instruct also significantly surpass other audio language models, including Gemini-2.5-Pro and GPT-4o-Audio, as well as self-supervised music specialist models probed on the respective datasets. These results demonstrate the superior capabilities of Qwen3-Omni-Instruct across a variety of music understanding tasks.

<table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Best Specialist</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Models</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Audio</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Omni</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash-Instruct</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">RUL-MuchoMusic</td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">47.6 (Audio Flamingo 3)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">49.4</td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">52.0</td>
<td style="text-align: center;"><strong>52.1</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">GTZAN</td>
</tr>
<tr>
<td style="text-align: left;"><em>Acc.</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">87.9 (CLaMP 3)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">81.7</td>
<td style="text-align: center;">93.0</td>
<td style="text-align: center;"><strong>93.1</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Genre</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">35.8 (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">25.3</td>
<td style="text-align: center;">32.6</td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">39.0</td>
<td style="text-align: center;"><strong>39.5</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Mood/Theme</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">10.9 (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">11.3</td>
<td style="text-align: center;">14.1</td>
<td style="text-align: center;">8.9</td>
<td style="text-align: center;">21.0</td>
<td style="text-align: center;"><strong>21.7</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Instrument</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">39.8 (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">34.2</td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;">22.6</td>
<td style="text-align: center;">40.5</td>
<td style="text-align: center;"><strong>40.7</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Top50</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">33.2 (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">25.0</td>
<td style="text-align: center;">26.1</td>
<td style="text-align: center;">21.6</td>
<td style="text-align: center;">36.7</td>
<td style="text-align: center;"><strong>36.9</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MagnaTagATune</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 8: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Instruct with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">41.6 (MuQ)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;">28.1</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;">44.3</td>
<td style="text-align: center;"><strong>46.8</strong></td>
</tr>
</tbody>
</table>

### 5.1.3 Performance of Vision $\to$ Text

To comprehensively evaluate the capabilities on Vision $\to$ Text, we compare Qwen3-Omni-Instruct with the Qwen2.5-VL-72B and other good-performing closed-source vision-language models. As illustrated in Table 9, Qwen3-Omni-Instruct demonstrates comparable performance to Qwen2.5-VL-72B, and attains better results on Math & STEM related tasks like MMMU-Pro<sub>overall</sub>, MathVista<sub>mini</sub>, and MATH-Vision<sub>full</sub>, than other vision language models including GPT4-o and Gemini-2.0-Flash. These results reveal the excellent capability of our model on image understanding and reasoning tasks.

To assess its capabilities, we evaluated the performance of Qwen3-Omni-Thinking against several state-of-the-art reasoning models. The comparative results, summarized in Table 10, indicate that our proposed model achieves significant advancements. For instance, on Math and STEM benchmarks, it outperforms the Qwen3-Omni-Instruct baseline by 4.4 points. It is also noteworthy that our Qwen3-Omni-30B-A3B-Thinking model attains a performance level on par with substantially larger baselines, which highlights its excellent balance of effectiveness and computational efficiency. A limitation of the current model is its suboptimal performance on long video benchmarks. This deficiency stems from two architectural constraints: a limited capacity for positional extrapolation and a restricted context length. Addressing these constraints is a key objective for future work.

<table>
<caption>Table 9: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 9: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT4-o</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 9: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.0-Flash</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 9: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-VL</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>72B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 9: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 9: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>General Visual Question Answering</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MMStar</td>
<td style="text-align: center;">64.7</td>
<td style="text-align: center;"><strong>71.4</strong></td>
<td style="text-align: center;">70.8</td>
<td style="text-align: center;">68.5</td>
<td style="text-align: center;">69.3</td>
</tr>
<tr>
<td style="text-align: left;">HallusionBench</td>
<td style="text-align: center;">55.0</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;">55.2</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;"><strong>60.4</strong></td>
</tr>
<tr>
<td style="text-align: left;">MM-MT-Bench</td>
<td style="text-align: center;"><strong>7.7</strong></td>
<td style="text-align: center;">6.7</td>
<td style="text-align: center;">7.6</td>
<td style="text-align: center;">7.4</td>
<td style="text-align: center;">7.6</td>
</tr>
<tr>
<td style="text-align: left;"><em>Math &amp; STEM</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MMMU<sub>val</sub></td>
<td style="text-align: center;">69.1</td>
<td style="text-align: center;"><strong>71.3</strong></td>
<td style="text-align: center;">70.2</td>
<td style="text-align: center;">69.1</td>
<td style="text-align: center;">69.8</td>
</tr>
<tr>
<td style="text-align: left;">MMMU-Pro<sub>overall</sub></td>
<td style="text-align: center;">51.9</td>
<td style="text-align: center;">56.1</td>
<td style="text-align: center;">51.1</td>
<td style="text-align: center;">57.0</td>
<td style="text-align: center;"><strong>58.2</strong></td>
</tr>
<tr>
<td style="text-align: left;">MathVista<sub>mini</sub></td>
<td style="text-align: center;">63.8</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">74.8</td>
<td style="text-align: center;">75.9</td>
<td style="text-align: center;"><strong>77.4</strong></td>
</tr>
<tr>
<td style="text-align: left;">MATH-Vision<sub>full</sub></td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;">48.6</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;">56.3</td>
<td style="text-align: center;"><strong>57.3</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Documentation Understanding</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">AI2D<sub>w.M.</sub></td>
<td style="text-align: center;">84.6</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;"><strong>88.7</strong></td>
<td style="text-align: center;">85.2</td>
<td style="text-align: center;">86.4</td>
</tr>
<tr>
<td style="text-align: left;">ChartQA<sub>test Avg.</sub></td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;"><strong>89.5</strong></td>
<td style="text-align: center;">86.8</td>
<td style="text-align: center;">87.1</td>
</tr>
<tr>
<td style="text-align: left;">Counting</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">CountBench</td>
<td style="text-align: center;">87.9</td>
<td style="text-align: center;">91.2</td>
<td style="text-align: center;"><strong>93.6</strong></td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">90.0</td>
</tr>
<tr>
<td style="text-align: left;">Video Understanding</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Video-MME<sub>w/o sub</sub></td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">72.4</td>
<td style="text-align: center;"><strong>73.3</strong></td>
<td style="text-align: center;">70.5</td>
<td style="text-align: center;">71.4</td>
</tr>
<tr>
<td style="text-align: left;">LVBench</td>
<td style="text-align: center;">30.8</td>
<td style="text-align: center;"><strong>57.9</strong></td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">50.2</td>
<td style="text-align: center;">51.1</td>
</tr>
<tr>
<td style="text-align: left;">MLVU</td>
<td style="text-align: center;">64.6</td>
<td style="text-align: center;">71.0</td>
<td style="text-align: center;">74.6</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;"><strong>75.7</strong></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 10: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 10: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 10: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>InternVL-3.5-241B-A28B</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 10: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 10: <strong>Vision <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>General Visual Question Answering</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MMStar</td>
<td style="text-align: center;">75.5</td>
<td style="text-align: center;"><strong>77.9</strong></td>
<td style="text-align: center;">74.9</td>
<td style="text-align: center;">75.5</td>
</tr>
<tr>
<td style="text-align: left;">HallusionBench</td>
<td style="text-align: center;">61.1</td>
<td style="text-align: center;">57.3</td>
<td style="text-align: center;">62.8</td>
<td style="text-align: center;"><strong>63.4</strong></td>
</tr>
<tr>
<td style="text-align: left;">MM-MT-Bench</td>
<td style="text-align: center;">7.8</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;"><strong>8.0</strong></td>
<td style="text-align: center;"><strong>8.0</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Math &amp; STEM</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MMMU<sub>val</sub></td>
<td style="text-align: center;">76.9</td>
<td style="text-align: center;"><strong>77.7</strong></td>
<td style="text-align: center;">75.6</td>
<td style="text-align: center;">75.0</td>
</tr>
<tr>
<td style="text-align: left;">MMMU-Pro<sub>overall</sub></td>
<td style="text-align: center;"><strong>65.8</strong></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">60.8</td>
</tr>
<tr>
<td style="text-align: left;">MathVista<sub>mini</sub></td>
<td style="text-align: center;">77.6</td>
<td style="text-align: center;"><strong>82.7</strong></td>
<td style="text-align: center;">80.0</td>
<td style="text-align: center;">81.2</td>
</tr>
<tr>
<td style="text-align: left;">MATH-Vision<sub>full</sub></td>
<td style="text-align: center;">62.3</td>
<td style="text-align: center;"><strong>63.9</strong></td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">63.8</td>
</tr>
<tr>
<td style="text-align: left;"><em>Documentation Understanding</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">AI2D<sub>w.M.</sub></td>
<td style="text-align: center;"><strong>88.6</strong></td>
<td style="text-align: center;">87.3</td>
<td style="text-align: center;">86.1</td>
<td style="text-align: center;">86.8</td>
</tr>
<tr>
<td style="text-align: left;">ChartQA<sub>test Avg.</sub></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">88.0</td>
<td style="text-align: center;"><strong>89.5</strong></td>
<td style="text-align: center;">89.3</td>
</tr>
<tr>
<td style="text-align: left;"><em>Counting</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">CountBench</td>
<td style="text-align: center;">88.6</td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">88.6</td>
<td style="text-align: center;"><strong>92.5</strong></td>
</tr>
<tr>
<td style="text-align: left;"><em>Video Understanding</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Video-MME<sub>w/o sub</sub></td>
<td style="text-align: center;"><strong>79.6</strong></td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">69.7</td>
<td style="text-align: center;">69.8</td>
</tr>
<tr>
<td style="text-align: left;">LVBench</td>
<td style="text-align: center;"><strong>64.5</strong></td>
<td style="text-align: center;">–</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">49.5</td>
</tr>
<tr>
<td style="text-align: left;">MLVU</td>
<td style="text-align: center;"><strong>82.1</strong></td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">72.9</td>
<td style="text-align: center;">73.9</td>
</tr>
</tbody>
</table>

### 5.1.4 Performance of AudioVisual Video$\to$Text

As is shown in Table 11, the experimental results validate the efficacy of Qwen3-Omni across diverse audiovisual tasks. For general understanding, Qwen3-Omni-Instruct achieves state-of-the-art performance on the WorldSense benchmark, surpassing other Omni models by a substantial margin. This outcome demonstrates its effectiveness in foundational multimodal integration. Moreover, the model exhibits enhanced performance on complex reasoning tasks, as illustrated in Table 12, particularly on benchmarks that necessitate reasoning over interconnected audio and visual information. These findings collectively suggest that Qwen3-Omni possesses considerable potential for advanced perception and reasoning in real-world contexts.

<table>
<caption>Table 11: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 11: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Previous</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Open-source SoTA</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5-Flash</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5-Omni</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 11: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-Instruct and other non-reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Instruct</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">WorldSense</td>
<td style="text-align: center;">47.1[64]</td>
<td style="text-align: center;">50.9</td>
<td style="text-align: center;">45.4</td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;"><strong>54.1</strong></td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 12: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-30B-A3B-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-30B-A3B-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Previous</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Open-source SoTA</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-30B-A3B-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-30B-A3B-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 12: <strong>AudioVisual <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math> Text performance of Qwen3-Omni-30B-A3B-Thinking and other reasoning baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-Flash</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DailyOmni</td>
<td style="text-align: center;">69.8[48]</td>
<td style="text-align: center;">72.7</td>
<td style="text-align: center;">75.8</td>
<td style="text-align: center;"><strong>76.2</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">VideoHolmes</td>
<td style="text-align: center;">55.6[48]</td>
<td style="text-align: center;">49.5</td>
<td style="text-align: center;"><strong>57.3</strong></td>
<td style="text-align: center;"><strong>57.3</strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
</tbody>
</table>

## 5.2 Evaluation of X$\to$Speech

In this section, we evaluate the speech generation capabilities of Qwen3-Omni. Due to the lack of relevant assessments, the evaluation of speech generation focuses primarily speech generation given texts, similarity to text-to-speech (TTS), on following three aspects:

- **Zero-Shot Speech Generation**: We assess the content consistency (WER) and speaker similarity (SIM) of our model in zero-shot speech generation on SEED \[3\].

- **Multilingual Speech Generation**: We assess the content consistency and speaker similarity of our model in zero-shot multilingual speech generation on MiniMax multilingual test set \[69\].

- **Cross-Lingual Speech Generation**: We assess the content consistency of our model in zero-shot cross-lingual speech generation on CV3-Eval \[21\].

### 5.2.1 Evaluation of Zero-Shot Speech Generation

We compare the Qwen3-Omni with state-of-the-art zero-shot TTS systems. As shown in Table 13, Qwen3-Omni demonstrates highly competitive performance, highlighting its robust speech understanding and generation capabilities developed through pretraining and continual pretraining. Additionally, with reinforcement learning (RL) optimization, Qwen3-Omni yields significant improvements in generation stability, which achieves the best performance in the test-en set.

<table>
<caption>Table 13: <strong>Zero-Shot Speech Generation on Seed-TTS Test Set. The highest scores are shown in bold.</strong></caption>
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
<caption>Table 13: <strong>Zero-Shot Speech Generation on Seed-TTS Test Set. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>SEED</strong></td>
</tr>
<tr>
<td style="text-align: center;"><em>test-zh</em> | <em>test-en</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Seed-TTS<sub>ICL</sub> [3]</td>
<td style="text-align: left;">1.11 | 2.24</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Seed-TTS<sub>RL</sub> [3]</td>
<td style="text-align: left;">1.00 | 1.94</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MaskGCT [57]</td>
<td style="text-align: left;">2.27 | 2.62</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">E2 TTS [23]</td>
<td style="text-align: left;">1.97 | 2.19</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">F5-TTS [15]</td>
<td style="text-align: left;">1.56 | 1.83</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Spark TTS [55]</td>
<td style="text-align: left;">1.20 | 1.98</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CosyVoice 2 [20]</td>
<td style="text-align: left;">1.45 | 2.57</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CosyVoice 3 [21]</td>
<td style="text-align: left;"><strong>0.71</strong> | 1.45</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen2.5-Omni-7B [60]</td>
<td style="text-align: left;">1.42 | 2.33</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">Qwen3-Omni-30B-A3B</td>
<td style="text-align: left;">1.07 | <strong>1.39</strong></td>
</tr>
</tbody>
</table>

### 5.2.2 Evaluation of Multilingual Speech Generation

Qwen3-Omni supports speech generation across 10 languages. We evaluate its performance against both the MiniMax-Speech and ElevenLabs Multilingual v2 models for multilingual speech generation. As shown in Table 14, Qwen3-Omni surpasses these models by a significant margin for languages such as Chinese, English, and French, while delivering competitive results in the remaining languages. These findings indicate that Qwen3-Omni generates cloned speech with consistent stability and human-like voice across all evaluated languages.

<table>
<caption>Table 14: <strong>Multilingual Speech Generation on MiniMax Multilingual Test Set. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"><strong>Language</strong></th>
<th style="text-align: left;"><strong>Content Consistency</strong></th>
<th style="text-align: left;"><strong>Speaker Similarity</strong></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
<th style="text-align: left;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-7</span></td>
<td style="text-align: left;"><table>
<caption>Table 14: <strong>Multilingual Speech Generation on MiniMax Multilingual Test Set. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;"><strong>MiniMax</strong></td>
<td style="text-align: left;"><strong>ElevenLabs</strong></td>
<td style="text-align: left;"><table>
<caption>Table 14: <strong>Multilingual Speech Generation on MiniMax Multilingual Test Set. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B</strong></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;"><strong>MiniMax</strong></td>
<td style="text-align: left;"><strong>ElevenLabs</strong></td>
</tr>
<tr>
<td style="text-align: left;">Chinese</td>
<td style="text-align: left;"><strong>0.716</strong></td>
<td style="text-align: left;">2.252</td>
<td style="text-align: left;">16.026</td>
<td style="text-align: left;">0.772</td>
<td style="text-align: left;"><strong>0.780</strong></td>
<td style="text-align: left;">0.677</td>
</tr>
<tr>
<td style="text-align: left;">English</td>
<td style="text-align: left;"><strong>1.069</strong></td>
<td style="text-align: left;">2.164</td>
<td style="text-align: left;">2.339</td>
<td style="text-align: left;"><strong>0.773</strong></td>
<td style="text-align: left;">0.756</td>
<td style="text-align: left;">0.613</td>
</tr>
<tr>
<td style="text-align: left;">German</td>
<td style="text-align: left;">0.777</td>
<td style="text-align: left;">1.906</td>
<td style="text-align: left;"><strong>0.572</strong></td>
<td style="text-align: left;"><strong>0.738</strong></td>
<td style="text-align: left;">0.733</td>
<td style="text-align: left;">0.614</td>
</tr>
<tr>
<td style="text-align: left;">Italian</td>
<td style="text-align: left;"><strong>1.067</strong></td>
<td style="text-align: left;">1.543</td>
<td style="text-align: left;">1.743</td>
<td style="text-align: left;"><strong>0.742</strong></td>
<td style="text-align: left;">0.699</td>
<td style="text-align: left;">0.579</td>
</tr>
<tr>
<td style="text-align: left;">Portuguese</td>
<td style="text-align: left;">1.872</td>
<td style="text-align: left;">1.877</td>
<td style="text-align: left;"><strong>1.331</strong></td>
<td style="text-align: left;">0.770</td>
<td style="text-align: left;"><strong>0.805</strong></td>
<td style="text-align: left;">0.711</td>
</tr>
<tr>
<td style="text-align: left;">Spanish</td>
<td style="text-align: left;">1.765</td>
<td style="text-align: left;"><strong>1.029</strong></td>
<td style="text-align: left;">1.084</td>
<td style="text-align: left;">0.744</td>
<td style="text-align: left;"><strong>0.762</strong></td>
<td style="text-align: left;">0.615</td>
</tr>
<tr>
<td style="text-align: left;">Japanese</td>
<td style="text-align: left;">3.631</td>
<td style="text-align: left;"><strong>3.519</strong></td>
<td style="text-align: left;">10.646</td>
<td style="text-align: left;">0.763</td>
<td style="text-align: left;"><strong>0.776</strong></td>
<td style="text-align: left;">0.738</td>
</tr>
<tr>
<td style="text-align: left;">Korean</td>
<td style="text-align: left;"><strong>1.670</strong></td>
<td style="text-align: left;">1.747</td>
<td style="text-align: left;">1.865</td>
<td style="text-align: left;"><strong>0.778</strong></td>
<td style="text-align: left;">0.776</td>
<td style="text-align: left;">0.700</td>
</tr>
<tr>
<td style="text-align: left;">French</td>
<td style="text-align: left;"><strong>2.505</strong></td>
<td style="text-align: left;">4.099</td>
<td style="text-align: left;">5.216</td>
<td style="text-align: left;"><strong>0.689</strong></td>
<td style="text-align: left;">0.628</td>
<td style="text-align: left;">0.535</td>
</tr>
<tr>
<td style="text-align: left;">Russian</td>
<td style="text-align: left;">3.986</td>
<td style="text-align: left;">4.281</td>
<td style="text-align: left;"><strong>3.878</strong></td>
<td style="text-align: left;">0.759</td>
<td style="text-align: left;"><strong>0.761</strong></td>
<td style="text-align: left;">0.676</td>
</tr>
</tbody>
</table>

### 5.2.3 Evaluation of Cross-Lingual Speech Generation

Qwen3-Omni supports not only multilingual voice cloning but also cross-lingual voice cloning. We evaluate its performance against CosyVoice2 and CosyVoice3 for cross-lingual speech generation. As shown in Table 15, Qwen3-Omni outperforms CosyVoice3 in any-to-en (any language to English) and any-to-ko (any language to Korean) voice cloning. Notably, in any-to-ja (any language to Japanese) tasks, Qwen3-Omni achieves comparable performance to CosyVoice3 even without text normalization, despite CosyVoice3 converting all Japanese characters into phonetic kana. These results highlight Qwen3-Omni’s superiority in cross-lingual speech generation, demonstrating its adaptability across diverse linguistic contexts.

| **Language** | **Qwen3-Omni-30B-A3B** | **CosyVoice3** | **CosyVoice2** |
|:-------------|:----------------------:|:--------------:|:--------------:|
| en-to-zh     |          5.37          |    **5.09**    |      13.5      |
| ja-to-zh     |          3.32          |    **3.05**    |      48.1      |
| ko-to-zh     |        **0.99**        |      1.06      |      7.70      |
| zh-to-en     |        **2.76**        |      2.98      |      6.47      |
| ja-to-en     |        **3.31**        |      4.20      |      17.1      |
| ko-to-en     |        **3.34**        |      4.19      |      11.2      |
| zh-to-ja     |          8.29          |    **7.08**    |      13.1      |
| en-to-ja     |          7.53          |    **6.80**    |      14.9      |
| ko-to-ja     |          4.24          |    **3.93**    |      5.86      |
| zh-to-ko     |        **5.13**        |      14.4      |      24.8      |
| en-to-ko     |        **4.96**        |      5.87      |      21.9      |
| ja-to-ko     |        **6.23**        |      7.92      |      21.5      |

Table 15: **Cross-Lingual Speech Generation on CosyVoice3 Cross-Lingual Test Set. The highest scores are shown in bold.**

# 6 Evaluating Non‑Degradation Across Modalities

A standardized data integration methodology is rendered impractical by the heterogeneous nature of different modalities, each requiring distinct pre-training objectives and optimization techniques. To ensure a fair and rigorous evaluation, we therefore designed a controlled comparative study. Our approach involved pre-training three models with matched parameter counts: a text-only baseline, a vision-only baseline, and a multimodal “Omni” model. To isolate the effects of multimodality, all confounding variables were meticulously controlled. Specifically, the Omni model was trained on the identical text and vision corpora as the unimodal baselines. Moreover, we aligned critical training parameters across all models, including learning rate schedules, batch sizes, and the effective number of training epochs for each modality, which was normalized by adjusting data sampling ratios. Consequently, the sole differentiating factor in our experiment was the Omni model’s inclusion of supplementary audio and audio-visual data during its pre-training phase.

The results are shown in Table 16, we evaluate comprehensive benchmarks covering a variety of modalities, including the text modality (general tasks, math & STEM tasks, coding tasks, multilingual tasks), the visual modality (college-level problems, OCR-related tasks), and the video modality (video understanding tasks). The experimental results not only demonstrate that mixing unimodal and cross-modal data during the early stage of text pretraining can achieve better performance across all modalities, but also indicate that joint multimodal training enables mutual enhancement between different modalities, leading to improved performance in single modalities as well. This fully showcases the versatility and robustness of Qwen3-Omni across diverse evaluation criteria.

Due to the prohibitive experimental cost, we could not conduct a comprehensive sweep across all model scales. Based on Table 16 and our internal experiments, we observe: (1) early multimodal integration during pretraining allows language models to be co-trained with vision or audio without any degradation in language capability; (2) the inclusion of the text modality substantially improves performance in the vision and audio. In constrast, we do not observe measurable gains in language ability from adding visual or audio signals; (3) empirically, adding audio data consistently improves vision performance on the MMMU benchmark and OCR-related tasks

<table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<thead>
<tr>
<th style="text-align: center;"></th>
<th style="text-align: left;"><strong>Datasets</strong></th>
<th style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Base-202507</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-VL-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Base-202507</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni-30B-A3B</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Base-202507</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMLU</td>
<td style="text-align: center;">81.24</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>81.69</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMLU-Redux</td>
<td style="text-align: center;">80.17</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>80.60</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MMLU-Pro</td>
<td style="text-align: center;"><strong>61.81</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">61.57</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">SuperGPQA</td>
<td style="text-align: center;">38.24</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>40.14</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">BBH</td>
<td style="text-align: center;"><strong>83.79</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">83.53</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Math &amp; STEAM</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">GSM8K</td>
<td style="text-align: center;">90.83</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>91.36</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MATH</td>
<td style="text-align: center;"><strong>60.84</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">60.42</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Coding</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">EvalPlus</td>
<td style="text-align: center;">69.70</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>73.96</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MultiPL-E</td>
<td style="text-align: center;"><strong>65.75</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">64.79</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MBPP</td>
<td style="text-align: center;">72.60</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>72.60</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">CRUX-O</td>
<td style="text-align: center;">66.94</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>69.06</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Multilingual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MGSM</td>
<td style="text-align: center;">78.75</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>79.93</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">INCLUDE</td>
<td style="text-align: center;"><strong>65.17</strong></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">64.73</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>College-level</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Problems</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMMU<sub>val</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">57.22</td>
<td style="text-align: center;"><strong>59.33</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>General Visual</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Question Answering</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">MMStar</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">67.2</td>
<td style="text-align: center;"><strong>69.6</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">RealWorldQA<sub>avg</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>73.98</strong></td>
<td style="text-align: center;">71.89</td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>OCR-related</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">AI2D</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">85.88</td>
<td style="text-align: center;"><strong>86.62</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">TextVQA<sub>val</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>81.67</strong></td>
<td style="text-align: center;">81.65</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">DocVQA<sub>test</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">95.19</td>
<td style="text-align: center;"><strong>95.27</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">InfoVQA<sub>test</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">81.17</td>
<td style="text-align: center;"><strong>83.31</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">ChartQA<sub>test Avg</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">87.12</td>
<td style="text-align: center;"><strong>87.52</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">OCRBench</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">85.8</td>
<td style="text-align: center;"><strong>86.0</strong></td>
</tr>
<tr>
<td style="text-align: center;"><table>
<caption>Table 16: <strong>We compare the performance of 30A3 models that are contemporaneous and identical in size in Qwen series. To ensure experimental rigor, all models were trained under the same schedule, using identical datasets for their respective modalities and exactly matched training compute (FLOPs).</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><em>Video Understanding</em></td>
</tr>
<tr>
<td style="text-align: center;"><em>Tasks</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: left;">Video-MME<sub>w/o sub</sub></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">69.22</td>
<td style="text-align: center;"><strong>69.25</strong></td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">MVBench</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>71.87</strong></td>
<td style="text-align: center;">69.50</td>
</tr>
<tr>
<td style="text-align: center;"></td>
<td style="text-align: left;">LVBench</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">48.61</td>
<td style="text-align: center;"><strong>51.07</strong></td>
</tr>
</tbody>
</table>

# 7 Conclusion

In this paper, we introduce Qwen3-Omni-30B-A3B, Qwen3-Omni-30B-A3B-Thinking, Qwen3-Omni-Flash-Instruct, and Qwen3-Omni-Flash-Thinking models. Qwen3-Omni-30B-A3B matches or surpasses the latest same-size unimodal Qwen models on text and vision benchmarks. Notably, on audio processing and dialogue benchmarks, it attains state-of-the-art performance among open-source systems on 32 benchmarks and is comparable to, or better than, the strong proprietary counterpart Gemini-2.5-Pro. The Qwen3-Omni-30B-A3B Thinking variant achieves further gains on complex tasks spanning text, vision, and audio-visual reasoning. Beyond accuracy, the model supports 119 text languages, 19 languages for speech recognition and 10 languages for speech synthesis, and enables audio understanding and interactive sessions up to 40 minutes. Thanks to its streaming architecture and multi-codebook design, Qwen3-Omni at the 30B-A3B scale still delivers an end-to-end first-packet latency of 234 ms.

Research fields often cycle between specialization and integration. In this context, we believe Qwen3-Omni represents a milestone: to our knowledge, it provides the first evidence that fully integrated, end-to-end multimodal training can be achieved without degrading core language capability and other modalities. We are eager to share these findings with the community and hope they will stimulate further research.

For practical usage, Qwen3-Omni-30B-A3B offers strong text and vision capabilities, robust and reliable ASR, interactive speech support in over 20 languages, very low first-packet latency for interactive use, and stable, naturalistic speech synthesis. Crucially, it exhibits advantages over cascaded pipelines, including stronger cross-modal reasoning, lower end-to-end latency, and lower system complexity and cost. In future work, we will further advance the model along multiple axes, including multi-speaker ASR, video OCR, audiovisual proactive learning, and enhanced support for agent-based workflows and function calling.

# 8 Authors

**Core Contributors:** Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, Xiong Wang, Jinzheng He, Yuxuan Wang, Xian Shi, Ting He, Xinfa Zhu, Yuanjun Lv, Yongqi Wang, Dake Guo, He Wang, Linhan Ma, Pei Zhang, Xinyu Zhang, Hongkun Hao, Zishan Guo, Baosong Yang, Bin Zhang, Ziyang Ma, Xipin Wei, Shuai Bai, Keqin Chen, Xuejing Liu, Peng Wang, Mingkun Yang, Dayiheng Liu, Xingzhang Ren, Bo Zheng, Rui Men, Fan Zhou, Bowen Yu, Jianxin Yang, Le Yu, Jingren Zhou, Junyang Lin

**Contributors[^1]:** An Yang, Anfeng Li, Bei Chen, Beichen Zhang, Bin Lin, Binyuan Hui, Bohan Wang, Buxiao Wu, Chenfei Wu, Cheng Chen, Chen Qiang, Chenhan Yuan, Chenhao Li, Chenxu Lv, Chujie Zheng, Daren Chen, Dayiheng Liu, Dake Guo, Fei Huang, Gezhengyang Zhu, Guangdong Zhou, Hang Zhang, Hongjian Tu, Humen Zhong, Jialong Zuo, Jianhong Tu, Jianwei Zhang, Jiayi Leng, Jing Zhou, Jingren Zhou, Kai Dang, Kexin Yang, Kun Yan, Laiwen Zheng, Lei Xie, Lianghao Deng, Lingchen Meng, Mei Li, Miao Hong, Mingfeng Xue, Minsheng Li, Mingze Li, Peiyang Zhang, Peng Liu, Pengfei Wang, Ruibin Yuan, Rui Hu, Ruiyang Xu, Qidong Huang, Qin Zhu, Que Shen, Shen Li, Shixuan Liu, Sibo Song, Siqi Zhang, Song Chen, Su Hao, Tianyi Tang, Wenbin Ge, Wentao Yao, Wei Ding, Wei Wang, Xiaodong Deng, Xiaotong Chen, Xiao Li, Xian Yang, Xinyao Niu, Xudong Guo, Xin Le, Xuechun Wang, Xutong Jin, Xuancheng Ren, Yang Fan, Yang Liu, Yang Su, Yantao Liu, Yi Wu, Yichang Zhang, Yilei Chen, Yiming Dong, Yinger Zhang, Yizhong Cao, Yuchong Sun, Yuezhang Wang, Yuhao Wang, Yuqiong Liu, Yuanzhi Zhu, Yuxiang Chen, Yuxuan Cai, Yuxuan Liu, Zeyu Cui, Zheng Li, Zhenghao Xing, Zhenru Zhang, Zihan Qiu, ZiYue Jiang, Zhaohai Li, Zhi Li, Zhibo Yang, Zhihai Wang, Zhipeng Zhou

# 9 Appendix

## 9.1 More Evaluation on Speech and Music Understanding

This section reports the performance of the Qwen3-Omni-thinking model on tasks pertaining to ASR/S2TT and Music. As shown in Table 17 and 18, in the domains of ASR/S2TT and Music understanding, the Qwen3-Omni-Thinking model is outperformed by its Instruct counterpart, which indicates that for these predominantly perception-based tasks, the engagement of sophisticated reasoning processes fails to yield performance gains. In fact, it may even introduce a higher propensity for hallucinations.

<table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Seed</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-ASR</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Voxtral</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Mini</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Voxtral</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Small</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Transcribe</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Omni</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash-Thinking</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><em>EN &amp; ZH ASR (wer)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Wenetspeech</td>
</tr>
<tr>
<td style="text-align: left;"><em>net</em>|<em>meeting</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">4.66 | 5.69</td>
<td style="text-align: center;">24.30|31.53</td>
<td style="text-align: center;">20.33|26.08</td>
<td style="text-align: center;">15.30|32.27</td>
<td style="text-align: center;">14.43|13.47</td>
<td style="text-align: center;">5.91|7.65</td>
<td style="text-align: center;">6.16|8.17</td>
<td style="text-align: center;">6.85|8.42</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Librispeech</td>
</tr>
<tr>
<td style="text-align: left;"><em>clean</em> | <em>other</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">1.58 | 2.84</td>
<td style="text-align: center;">1.88|4.12</td>
<td style="text-align: center;">1.56|3.30</td>
<td style="text-align: center;">1.39|3.75</td>
<td style="text-align: center;">2.89|3.56</td>
<td style="text-align: center;">1.74|3.45</td>
<td style="text-align: center;">2.22|4.38</td>
<td style="text-align: center;">1.82|4.01</td>
</tr>
<tr>
<td style="text-align: left;">CV15-en</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">9.47</td>
<td style="text-align: center;">7.79</td>
<td style="text-align: center;">10.01</td>
<td style="text-align: center;">9.89</td>
<td style="text-align: center;">7.61</td>
<td style="text-align: center;">10.44</td>
<td style="text-align: center;">10.52</td>
</tr>
<tr>
<td style="text-align: left;">CV15-zh</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">24.67</td>
<td style="text-align: center;">19.30</td>
<td style="text-align: center;">9.84</td>
<td style="text-align: center;">8.00</td>
<td style="text-align: center;">5.13</td>
<td style="text-align: center;">6.25</td>
<td style="text-align: center;">6.61</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-en</td>
<td style="text-align: center;">3.40</td>
<td style="text-align: center;">3.96</td>
<td style="text-align: center;">3.77</td>
<td style="text-align: center;">3.32</td>
<td style="text-align: center;">2.94</td>
<td style="text-align: center;">3.77</td>
<td style="text-align: center;">3.75</td>
<td style="text-align: center;">3.67</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-zh</td>
<td style="text-align: center;">2.69</td>
<td style="text-align: center;">12.22</td>
<td style="text-align: center;">7.98</td>
<td style="text-align: center;">2.44</td>
<td style="text-align: center;">2.71</td>
<td style="text-align: center;">2.54</td>
<td style="text-align: center;">2.73</td>
<td style="text-align: center;">2.57</td>
</tr>
<tr>
<td style="text-align: left;"><em>Multilingual ASR (wer)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 17: <strong>Transcription performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks (ASR &amp; S2TT), comparing Qwen3-Omni-Thinking with the baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">Fleurs-avg</td>
</tr>
<tr>
<td style="text-align: left;">(19 lang)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">15.67</td>
<td style="text-align: center;">8.09</td>
<td style="text-align: center;">4.48</td>
<td style="text-align: center;">5.55</td>
<td style="text-align: center;">14.04</td>
<td style="text-align: center;">8.63</td>
<td style="text-align: center;">8.88</td>
</tr>
<tr>
<td style="text-align: left;"><em>Lyric ASR (wer)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">MIR-1K (vocal-only)</td>
<td style="text-align: center;">6.45</td>
<td style="text-align: center;">23.33</td>
<td style="text-align: center;">18.73</td>
<td style="text-align: center;">11.87</td>
<td style="text-align: center;">9.85</td>
<td style="text-align: center;">8.15</td>
<td style="text-align: center;">11.15</td>
<td style="text-align: center;">10.47</td>
</tr>
<tr>
<td style="text-align: left;">Opencpop-test</td>
<td style="text-align: center;">2.98</td>
<td style="text-align: center;">31.01</td>
<td style="text-align: center;">16.06</td>
<td style="text-align: center;">7.93</td>
<td style="text-align: center;">6.49</td>
<td style="text-align: center;">2.84</td>
<td style="text-align: center;">6.11</td>
<td style="text-align: center;">4.52</td>
</tr>
<tr>
<td style="text-align: left;"><em>S2TT (BLEU)</em></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-en2xx</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">30.35</td>
<td style="text-align: center;">37.85</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>39.25</strong></td>
<td style="text-align: center;">29.22</td>
<td style="text-align: center;">36.24</td>
<td style="text-align: center;">36.04</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-xx2en</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">27.54</td>
<td style="text-align: center;">32.81</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>35.41</strong></td>
<td style="text-align: center;">28.61</td>
<td style="text-align: center;">30.50</td>
<td style="text-align: center;">30.22</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-zh2xx</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">17.03</td>
<td style="text-align: center;">22.05</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>26.63</strong></td>
<td style="text-align: center;">17.97</td>
<td style="text-align: center;">23.74</td>
<td style="text-align: center;">23.77</td>
</tr>
<tr>
<td style="text-align: left;">Fleurs-xx2zh</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;">28.75</td>
<td style="text-align: center;">34.82</td>
<td style="text-align: center;">-</td>
<td style="text-align: center;"><strong>37.50</strong></td>
<td style="text-align: center;">27.68</td>
<td style="text-align: center;">34.51</td>
<td style="text-align: center;">34.49</td>
</tr>
</tbody>
</table>

These 19 languages include Arabic, Cantonese, Chinese, Dutch, English, French, German, Indonesian, Italian, Japanese, Korean, Malay, Portuguese, Russian, Spanish, Thai, Turkish, Urdu, Vietnamese.

Transcription is converted into Simplified Chinese.

The results encompass translations across 15 languages: Arabic, Cantonese, Chinese, English, French, German, Indonesian, Italian, Japanese, Korean, Portuguese, Russian, Spanish, Thai, Vietnamese. For notation, “en2xx” denotes translation from English into each of the other 14 target languages, where “xx” ranges over the remaining language codes.

<table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Best Specialist</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>Models</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>GPT-4o</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Audio</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Gemini-2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Pro</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen2.5</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Omni</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-30B-A3B-Thinking</strong></td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>Qwen3-Omni</strong></td>
</tr>
<tr>
<td style="text-align: center;"><strong>-Flash-Thinking</strong></td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">RUL-MuchoMusic</td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">47.6 (Audio Flamingo 3)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;"><strong>49.4</strong></td>
<td style="text-align: center;">47.3</td>
<td style="text-align: center;">48.3</td>
<td style="text-align: center;">48.4</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">GTZAN</td>
</tr>
<tr>
<td style="text-align: left;"><em>Acc.</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">87.9 (CLaMP 3)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">76.5</td>
<td style="text-align: center;">81.0</td>
<td style="text-align: center;">81.7</td>
<td style="text-align: center;"><strong>89.0</strong></td>
<td style="text-align: center;"><strong>89.0</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Genre</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>35.8</strong> (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">25.3</td>
<td style="text-align: center;">32.6</td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">32.5</td>
<td style="text-align: center;">33.0</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Mood/Theme</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;">10.9 (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">11.3</td>
<td style="text-align: center;">14.1</td>
<td style="text-align: center;">8.9</td>
<td style="text-align: center;">14.3</td>
<td style="text-align: center;"><strong>15.4</strong></td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Instrument</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>39.8</strong> (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">34.2</td>
<td style="text-align: center;">33.0</td>
<td style="text-align: center;">22.6</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">36.4</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MTG Top50</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>33.2</strong> (MuQ-MuLan)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">25.0</td>
<td style="text-align: center;">26.1</td>
<td style="text-align: center;">21.6</td>
<td style="text-align: center;">29.1</td>
<td style="text-align: center;">29.3</td>
</tr>
<tr>
<td style="text-align: left;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: left;">MagnaTagATune</td>
</tr>
<tr>
<td style="text-align: left;"><em>Micro F1</em></td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;"><table>
<caption>Table 18: <strong>Music understanding performance for Audio<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>→</mo><annotation encoding="application/x-tex">\to</annotation></semantics></math>Text tasks, comparing Qwen3-Omni-Thinking with baselines. The highest scores are shown in bold.</strong></caption>
<tbody>
<tr>
<td style="text-align: center;"><strong>41.6</strong> (MuQ)</td>
</tr>
</tbody>
</table></td>
<td style="text-align: center;">29.2</td>
<td style="text-align: center;">28.1</td>
<td style="text-align: center;">30.1</td>
<td style="text-align: center;">32.2</td>
<td style="text-align: center;">32.6</td>
</tr>
</tbody>
</table>

## 9.2 Qualitative Results from Qwen3-Omni-30B-A3B-Captioner

In this section, we illustrate the performance of our finetuned Qwen3-Omni-30B-A3B-Captioner through three representative case studies. The selected scenarios are designed to test the model’s proficiency in: (1) analyzing expressive speech, (2) interpreting complex auditory scenes and sound effects, and (3) captioning composite audio that includes speech, music, and ambient sounds. For reproducibility, the original audio samples can be accessed from our public GitHub repository.

The audio clip opens in a studio setting, marked by a faint, persistent electronic hiss and a subtle low-frequency hum, indicating professional but not entirely noise-free recording conditions. The male speaker, whose voice is delivered in a clear, energetic, and highly theatrical manner, begins with an assertive “对” (“Right!”), delivered with a sharp, rising intonation that immediately establishes a performative, self-aware tone. He continues, “这就是我，万人敬仰的太乙真人” (“This is me, Taiyi Zhenren, admired by thousands”), using exaggerated emphasis and a pronounced rising inflection on “万人敬仰” (“admired by thousands”) to convey mock grandeur and comic bravado. His articulation is crisp, and his voice is rich in midrange frequencies, suggesting close-mic’d recording with a touch of digital reverb for dramatic effect.\
After a brief, deliberate pause, the speaker shifts to a more self-deprecating yet still playful register: “虽然有点婴儿肥，但也掩不住我逼人的帅气” (“Although I’m a bit chubby, it still can’t hide my impressive handsomeness”). Here, the tone becomes lighter and more conversational, with a subtle downward inflection on “婴儿肥” (“chubby”) and a playful, rising emphasis on “逼人的帅气” (“impressive handsomeness”), underscoring the comedic contrast between modesty and self-praise. The delivery is marked by expressive inflection and clear articulation, maintaining a consistent presence in the mix.\
Throughout the speech, the recording remains clean and undistorted, with no background noises, environmental cues, or audience sounds. The voice is centrally positioned in the stereo field, and the use of reverb and EQ creates a sense of theatricality and spatial depth, while the electronic hiss and hum are subtle but present, hinting at professional studio equipment and post-processing. The clip concludes with a sudden, complete cut to silence, with no trailing sounds or fade-out, indicating a deliberate and precise edit.\
In summary, this audio features a single male speaker delivering a self-introductory monologue in Mandarin, portraying the legendary Taoist figure Taiyi Zhenren in a comedic, over-the-top manner. The performance blends exaggerated bravado with self-deprecating humor, employing dramatic inflection, expressive pacing, and professional studio production to create a memorable, entertaining character portrayal. The absence of background noise and the clean, intentional editing reinforce the clip’s crafted, theatrical nature, making it suitable for online content, podcasts, or digital entertainment aimed at a modern, culturally literate audience.

The audio clip is a highly produced, cinematic soundscape, lasting 25 seconds, designed to evoke intense drama and imminent danger. It begins with a deep, resonant musical drone and a sharp, metallic clank, immediately establishing a mood of tension and foreboding. A slow, rhythmic, and ominous beat joins, layered with swelling orchestral strings and synthetic textures that build suspense and a sense of scale.Around the 9-second mark, the soundscape explodes with the thunderous, mechanical roar of a massive engine, its deep, percussive pulses dominating the mix. This is accompanied by a high-pitched, metallic screech, suggesting immense machinery in motion or under strain. The orchestral music intensifies, becoming more urgent and climactic, with the addition of a high-frequency electronic whine that adds to the feeling of technological threat.\
At the 15-second point, a colossal, explosive impact occurs, characterized by a sharp, high-frequency crack followed by a deep, resonant boom. The sound of shattering and debris fills the space, with reverberation suggesting a vast, hard-walled environment—perhaps a hangar, tunnel, or industrial facility. The orchestral music reaches its peak, becoming chaotic and overwhelming, before abruptly ceasing at the 19-second mark.\
Immediately after the impact, the focus shifts to the sounds of a single person: heavy, strained breathing, the rustle of heavy fabric, and a low groan. These sounds, recorded with close-mic clarity and natural reverberation, indicate the individual is recovering from exertion or injury, likely amidst the aftermath of the catastrophic event. There are no spoken words, but the vocalizations and physical sounds strongly suggest the presence of a male character.\
Throughout the clip, there are no voices, dialogue, or environmental cues that would suggest a specific culture, language, or geographic setting. The orchestral and electronic musical elements are universal to modern action, sci-fi, and thriller genres, and the production values are consistent with contemporary Hollywood or AAA video game trailers.\
In summary, the audio is a tightly crafted, non-verbal scene of a catastrophic event—likely a crash, explosion, or mechanical disaster—in a vast, industrial or futuristic setting, immediately followed by the physical and emotional aftermath of a single survivor. The absence of speech, combined with the orchestration, sound design, and spatial cues, positions the clip as a generic but highly effective trailer or scene cue for a dramatic, action-oriented media product.\

The audio begins with a deep, resonant metallic clang, immediately followed by a powerful, low-frequency rumble that evokes the sound of a massive engine or heavy machinery. The space is acoustically vast, with long reverberation tails and a faint, high-pitched whine, suggesting a colossal, metallic environment such as a spaceship hangar or a vast industrial chamber. A mechanical whirring sound emerges, layered with metallic clanking and grinding, creating the impression of a large vehicle or portal activating. These sounds are punctuated by a sharp, high-frequency crackle, reminiscent of electrical arcs or energy discharges, further reinforcing the technological setting. The mechanical noises intensify, with rapid, high-pitched metallic screeches and impacts that imply the movement or collision of massive metal components.\
Suddenly, the mechanical sounds fade, and the ambient rumble persists, revealing a subtle, high-frequency hiss—possibly from an air filtration system or atmospheric turbulence—while the vastness of the space remains evident through lingering echoes. A female voice, distant and high-pitched, emerges with a plaintive, childlike tone, asking, "Are we there yet?" Her speech is slightly muffled and reverberant, indicating she is physically separated from the microphone, likely inside the vehicle or machinery. This is followed by a deeper, gravelly male voice, close to the microphone, responding with a gruff, impatient tone: "We get there when we get there." His voice is clear and assertive, contrasting with the female’s, and the exchange is typical of familial banter.\
The mechanical rumble swells again, joined by a whooshing sound as if air is rushing past, and a rapid metallic clatter signals the rapid movement of machinery or vehicles. The environment is further emphasized by a sharp, high-frequency crackle, suggesting an energy surge or system overload. A third male voice, energetic and friendly, calls out from a moderate distance: "How you doing, honey?" His tone is warm and affectionate, with a slight echo, and the use of "honey" implies a familial relationship. Immediately after, the female voice, now closer and more urgent, responds with a high-pitched, exasperated tone: "Do I have to answer?" Her delivery is quick, sharp, and filled with playful annoyance, reflecting a familiar and comfortable dynamic among the group.\
As the mechanical sounds subside, a low-frequency hum remains, and the audio transitions into a brief, synthesized musical sting. This consists of a single sustained note from a low-frequency synthesizer, likely a bass or synth pad, which is cut off abruptly, suggesting the end of the scene or a transition to another segment. Throughout, the audio is of high fidelity, with no distortion or noise, and each sound is distinct and well-defined. The spatial characteristics—distance, direction, and reverberation—contribute to a vivid sense of a large, metallic, and technological environment. The dialogue is clear and expressive, with emotional tones ranging from impatience and warmth to playful annoyance. The use of "honey" and the familial banter reinforce the impression of a close-knit group, likely family members, engaged in a shared journey within a science fiction or fantasy context.\
In summary, the audio presents a dynamic, high-fidelity soundscape of a massive, metallic environment—possibly a spaceship or futuristic vehicle—where a group of family members engage in playful banter as they travel together. Mechanical sounds, spatial cues, and expressive dialogue combine to create a vivid sense of place and character, culminating in a synthesized musical sting that signals a narrative transition. The scene is rich in emotional nuance and technological detail, firmly situating the listener within a science fiction or fantasy setting.

## References

[1] Pravesh Agrawal, Szymon Antoniak, Emma Bou Hanna, Baptiste Bout, Devendra Chaplot, Jessica Chudnovsky, Diogo Costa, Baudouin De Monicault, Saurabh Garg, Theophile Gervet, Soham Ghosh, Amélie Héliou, Paul Jacob, Albert Q. Jiang, Kartik Khandelwal, Timothée Lacroix, Guillaume Lample, Diego Las Casas, Thibaut Lavril, Teven Le Scao, Andy Lo, William Marshall, Louis Martin, Arthur Mensch, Pavankumar Muddireddy, Valera Nemychnikova, Marie Pellat, Patrick Von Platen, Nikhil Raghuraman, Baptiste Rozière, Alexandre Sablayrolles, Lucile Saulnier, Romain Sauvestre, Wendy Shang, Roman Soletskyi, Lawrence Stewart, Pierre Stock, Joachim Studnia, Sandeep Subramanian, Sagar Vaze, Thomas Wang, and Sophia Yang. Pixtral 12b, 2024. URL <https://arxiv.org/abs/2410.07073>.

[2] AIME. problems and solutions, 2025. URL <https://artofproblemsolving.com/wiki/index.php/AIME_Problems_and_Solutions>.

[3] Philip Anastassiou, Jiawei Chen, Jitong Chen, Yuanzhe Chen, Zhuo Chen, Ziyi Chen, Jian Cong, Lelai Deng, Chuang Ding, Lu Gao, et al. Seed-tts: A family of high-quality versatile speech generation models. *arXiv preprint arXiv:2406.02430*, 2024.

[4] Anthropic. Introducing Claude, 2023. URL <https://www.anthropic.com/index/introducing-claude>.

[5] Anthropic. Claude 2. Technical report, Anthropic, 2023. URL <https://www-files.anthropic.com/production/images/Model-Card-Claude-2.pdf>.

[6] Anthropic. The Claude 3 model family: Opus, Sonnet, Haiku. Technical report, Anthropic, AI, 2024. URL <https://www-cdn.anthropic.com/de8ba9b01c9ab7cbabf5c33b80b7bbc618857627/Model_Card_Claude_3.pdf>.

[7] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, Binyuan Hui, Luo Ji, Mei Li, Junyang Lin, Runji Lin, Dayiheng Liu, Gao Liu, Chengqiang Lu, Keming Lu, Jianxin Ma, Rui Men, Xingzhang Ren, Xuancheng Ren, Chuanqi Tan, Sinan Tan, Jianhong Tu, Peng Wang, Shijie Wang, Wei Wang, Shengguang Wu, Benfeng Xu, Jin Xu, An Yang, Hao Yang, Jian Yang, Shusheng Yang, Yang Yao, Bowen Yu, Hongyi Yuan, Zheng Yuan, Jianwei Zhang, Xingxuan Zhang, Yichang Zhang, Zhenru Zhang, Chang Zhou, Jingren Zhou, Xiaohuan Zhou, and Tianhang Zhu. Qwen technical report. *CoRR*, abs/2309.16609, 2023.

[8] Jinze Bai, Shuai Bai, Shusheng Yang, Shijie Wang, Sinan Tan, Peng Wang, Junyang Lin, Chang Zhou, and Jingren Zhou. : A frontier large vision-language model with versatile abilities. *CoRR*, abs/2308.12966, 2023.

[9] Shuai Bai, Keqin Chen, Xuejing Liu, Jialin Wang, Wenbin Ge, Sibo Song, Kai Dang, Peng Wang, Shijie Wang, Jun Tang, et al. Qwen2. 5-vl technical report. *arXiv preprint arXiv:2502.13923*, 2025.

[10] Dmitry Bogdanov, Minz Won, Philip Tovstogan, Alastair Porter, and Xavier Serra. The mtg-jamendo dataset for automatic music tagging. ICML, 2019.

[11] Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. Language models are few-shot learners. In *NeurIPS*, 2020.

[12] Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q. Feldman, Arjun Guha, Michael Greenberg, and Abhinav Jangda. : A scalable and polyglot approach to benchmarking neural code generation. *IEEE Trans. Software Eng.*, 49 (7): 3675–3691, 2023.

[13] Lin Chen, Jinsong Li, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Zehui Chen, Haodong Duan, Jiaqi Wang, Yu Qiao, Dahua Lin, et al. Are we on the right way for evaluating large vision-language models? *arXiv:2403.20330*, 2024.

[14] Yiming Chen, Xianghu Yue, Chen Zhang, Xiaoxue Gao, Robby T Tan, and Haizhou Li. Voicebench: Benchmarking llm-based voice assistants. *arXiv preprint arXiv:2410.17196*, 2024.

[15] Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu, and Xie Chen. F5-tts: A fairytaler that fakes fluent and faithful speech with flow matching. *arXiv preprint arXiv:2410.06885*, 2024.

[16] Junhao Cheng, Yuying Ge, Teng Wang, Yixiao Ge, Jing Liao, and Ying Shan. Video-holmes: Can MLLM think like holmes for complex video reasoning? *CoRR*, abs/2505.21374, 2025.

[17] Yunfei Chu, Jin Xu, Xiaohuan Zhou, Qian Yang, Shiliang Zhang, Zhijie Yan, Chang Zhou, and Jingren Zhou. : Advancing universal audio understanding via unified large-scale audio-language models. *CoRR*, abs/2311.07919, 2023.

[18] Yunfei Chu, Jin Xu, Qian Yang, Haojie Wei, Xipin Wei, Zhifang Guo, Yichong Leng, Yuanjun Lv, Jinzheng He, Junyang Lin, et al. Qwen2-audio technical report. *arXiv preprint arXiv:2407.10759*, 2024.

[19] Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. *arXiv preprint arXiv:2507.06261*, 2025.

[20] Zhihao Du, Yuxuan Wang, Qian Chen, Xian Shi, Xiang Lv, Tianyu Zhao, Zhifu Gao, Yexin Yang, Changfeng Gao, Hui Wang, et al. Cosyvoice 2: Scalable streaming speech synthesis with large language models. *arXiv preprint arXiv:2412.10117*, 2024.

[21] Zhihao Du, Changfeng Gao, Yuxuan Wang, Fan Yu, Tianyu Zhao, Hao Wang, Xiang Lv, Hui Wang, Chongjia Ni, Xian Shi, Keyu An, Guanrou Yang, Yabin Li, Yanni Chen, Zhifu Gao, Qian Chen, Yue Gu, Mengzhe Chen, Yafeng Chen, Shiliang Zhang, Wen Wang, and Jieping Ye. Cosyvoice 3: Towards in-the-wild speech generation via scaling-up and post-training. *CoRR*, abs/2505.17589, 2025.

[22] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, Ahmad Al-Dahle, Aiesha Letman, Akhil Mathur, Alan Schelten, Amy Yang, Angela Fan, Anirudh Goyal, Anthony Hartshorn, Aobo Yang, Archi Mitra, Archie Sravankumar, Artem Korenev, Arthur Hinsvark, Arun Rao, Aston Zhang, Aurélien Rodriguez, Austen Gregerson, Ava Spataru, Baptiste Rozière, Bethany Biron, Binh Tang, Bobbie Chern, Charlotte Caucheteux, Chaya Nayak, Chloe Bi, Chris Marra, Chris McConnell, Christian Keller, Christophe Touret, Chunyang Wu, Corinne Wong, Cristian Canton Ferrer, Cyrus Nikolaidis, Damien Allonsius, Daniel Song, Danielle Pintz, Danny Livshits, David Esiobu, Dhruv Choudhary, Dhruv Mahajan, Diego Garcia-Olano, Diego Perino, Dieuwke Hupkes, Egor Lakomkin, Ehab AlBadawy, Elina Lobanova, Emily Dinan, Eric Michael Smith, Filip Radenovic, Frank Zhang, Gabriel Synnaeve, Gabrielle Lee, Georgia Lewis Anderson, Graeme Nail, Grégoire Mialon, Guan Pang, Guillem Cucurell, Hailey Nguyen, Hannah Korevaar, Hu Xu, Hugo Touvron, Iliyan Zarov, Imanol Arrieta Ibarra, Isabel M. Kloumann, Ishan Misra, Ivan Evtimov, Jade Copet, Jaewon Lee, Jan Geffert, Jana Vranes, Jason Park, Jay Mahadeokar, Jeet Shah, Jelmer van der Linde, Jennifer Billock, Jenny Hong, Jenya Lee, Jeremy Fu, Jianfeng Chi, Jianyu Huang, Jiawen Liu, Jie Wang, Jiecao Yu, Joanna Bitton, Joe Spisak, Jongsoo Park, Joseph Rocca, Joshua Johnstun, Joshua Saxe, Junteng Jia, Kalyan Vasuden Alwala, Kartikeya Upasani, Kate Plawiak, Ke Li, Kenneth Heafield, Kevin Stone, and et al. The Llama 3 herd of models. *CoRR*, abs/2407.21783, 2024.

[23] Sefik Emre Eskimez, Xiaofei Wang, Manthan Thakker, Canrun Li, Chung-Hsien Tsai, Zhen Xiao, Hemin Yang, Zirun Zhu, Min Tang, Xu Tan, et al. E2 tts: Embarrassingly easy fully non-autoregressive zero-shot tts. In *2024 IEEE Spoken Language Technology Workshop (SLT)*, pp. 682–689. IEEE, 2024.

[24] Chaoyou Fu, Yuhan Dai, Yondong Luo, Lei Li, Shuhuai Ren, Renrui Zhang, Zihan Wang, Chenyu Zhou, Yunhang Shen, Mengdan Zhang, et al. Video-mme: The first-ever comprehensive evaluation benchmark of multi-modal llms in video analysis. *arXiv:2405.21075*, 2024.

[25] Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, Xiaotang Du, Mohammad Reza Ghasemi Madani, et al. Are we done with mmlu? *CoRR*, abs/2406.04127, 2024.

[26] Gemini Team. Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context. Technical report, Google, 2024. URL <https://storage.googleapis.com/deepmind-media/gemini/gemini_v1_5_report.pdf>.

[27] Arushi Goel, Sreyan Ghosh, Jaehyeon Kim, Sonal Kumar, Zhifeng Kong, Sang-gil Lee, Chao-Han Huck Yang, Ramani Duraiswami, Dinesh Manocha, Rafael Valle, et al. Audio flamingo 3: Advancing audio intelligence with fully open large audio language models. *arXiv preprint arXiv:2507.08128*, 2025.

[28] Tianrui Guan, Fuxiao Liu, Xiyang Wu, Ruiqi Xian, Zongxia Li, Xiaoyu Liu, Xijun Wang, Lichang Chen, Furong Huang, Yaser Yacoob, Dinesh Manocha, and Tianyi Zhou. Hallusionbench: An advanced diagnostic suite for entangled language hallucination and visual illusion in large vision-language models. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2024, Seattle, WA, USA, June 16-22, 2024*, pp. 14375–14385. IEEE, 2024.

[29] Yun He, Di Jin, Chaoqi Wang, Chloe Bi, Karishma Mandyam, Hejia Zhang, Chen Zhu, Ning Li, Tengyu Xu, Hongjiang Lv, Shruti Bhosale, Chenguang Zhu, Karthik Abinav Sankararaman, Eryk Helenowski, Melanie Kambadur, Aditya Tayade, Hao Ma, Han Fang, and Sinong Wang. Multi-if: Benchmarking llms on multi-turn and multilingual instructions following. *CoRR*, abs/2410.15553, 2024. . URL <https://doi.org/10.48550/arXiv.2410.15553>.

[30] Jack Hong, Shilin Yan, Jiayin Cai, Xiaolong Jiang, Yao Hu, and Weidi Xie. Worldsense: Evaluating real-world omnimodal understanding for multimodal llms. *CoRR*, abs/2502.04326, 2025.

[31] Aniruddha Kembhavi, Mike Salvato, Eric Kolve, Minjoon Seo, Hannaneh Hajishirzi, and Ali Farhadi. A diagram is worth a dozen images. In *ECCV*, 2016.

[32] Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In *Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles*, 2023.

[33] Edith Law, Kris West, Michael I Mandel, Mert Bay, and J Stephen Downie. Evaluation of algorithms using games: The case of music tagging. In *ISMIR*, pp. 387–392, 2009.

[34] Junnan Li, Dongxu Li, Silvio Savarese, and Steven Hoi. Blip-2: Bootstrapping language-image pre-training with frozen image encoders and large language models. *arXiv:2301.12597*, 2023.

[35] Bill Yuchen Lin, Ronan Le Bras, Kyle Richardson, Ashish Sabharwal, Radha Poovendran, Peter Clark, and Yejin Choi. : On the scaling limits of LLMs for logical reasoning. *CoRR*, abs/2502.01100, 2025.

[36] Haotian Liu, Chunyuan Li, Qingyang Wu, and Yong Jae Lee. Visual instruction tuning. *arXiv:2304.08485*, 2023.

[37] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In *ICLR*, 2024.

[38] Ahmed Masry, Do Xuan Long, Jia Qing Tan, Shafiq Joty, and Enamul Hoque. Chartqa: A benchmark for question answering about charts with visual and logical reasoning. *arXiv:2203.10244*, 2022.

[39] OpenAI. , 2022. URL <https://github.com/openai/openai-python/blob/e389823ba013a24b4c32ce38fa0bd87e6bccae94/chatml.md>.

[40] OpenAI. technical report. *CoRR*, abs/2303.08774, 2023.

[41] OpenAI. Hello GPT-4o, 2024. URL <https://openai.com/index/hello-gpt-4o/>.

[42] Samuel J. Paech. Creative writing v3, 2024. URL <https://eqbench.com/creative_writing.html>.

[43] Roni Paiss, Ariel Ephrat, Omer Tov, Shiran Zada, Inbar Mosseri, Michal Irani, and Tali Dekel. Teaching CLIP to count to ten. In *IEEE/CVF International Conference on Computer Vision, ICCV 2023, Paris, France, October 1-6, 2023*, pp. 3147–3157. IEEE, 2023.

[44] Rafael Rafailov, Archit Sharma, Eric Mitchell, Christopher D. Manning, Stefano Ermon, and Chelsea Finn. Direct preference optimization: Your language model is secretly a reward model. In *NeurIPS*, 2023.

[45] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. : A graduate-level Google-proof Q&A benchmark. *CoRR*, abs/2311.12022, 2023.

[46] S Sakshi, Utkarsh Tyagi, Sonal Kumar, Ashish Seth, Ramaneswaran Selvakumar, Oriol Nieto, Ramani Duraiswami, Sreyan Ghosh, and Dinesh Manocha. Mmau: A massive multi-task audio understanding and reasoning benchmark, 2024. URL <https://arxiv.org/abs/2410.19168>.

[47] Jianlin Su, Murtadha H. M. Ahmed, Yu Lu, Shengfeng Pan, Wen Bo, and Yunfeng Liu. Roformer: Enhanced Transformer with rotary position embedding. *Neurocomputing*, 568: 127063, 2024.

[48] Changli Tang, Yixuan Li, Yudong Yang, Jimin Zhuang, Guangzhi Sun, Wei Li, Zejun Ma, and Chao Zhang. video-salmonn 2: Captioning-enhanced audio-visual large language models. *CoRR*, abs/2506.15220, 2025.

[49] Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open foundation and fine-tuned chat models. *arXiv:2307.09288*, 2023.

[50] Michael Tschannen, Alexey Gritsenko, Xiao Wang, Muhammad Ferjad Naeem, Ibrahim Alabdulmohsin, Nikhil Parthasarathy, Talfan Evans, Lucas Beyer, Ye Xia, Basil Mustafa, Olivier Hénaff, Jeremiah Harmsen, Andreas Steiner, and Xiaohua Zhai. Siglip 2: Multilingual vision-language encoders with improved semantic understanding, localization, and dense features. *https://arxiv.org/abs/2502.14786*, 2025.

[51] George Tzanetakis and Perry Cook. Musical genre classification of audio signals. *IEEE Transactions on speech and audio processing*, 10 (5): 293–302, 2002.

[52] Dingdong Wang, Jincenzi Wu, Junan Li, Dongchao Yang, Xueyuan Chen, Tianhua Zhang, and Helen Meng. A massive multi-task spoken language understanding and reasoning benchmark. *CoRR*, abs/2506.04779, 2025. . URL <https://doi.org/10.48550/arXiv.2506.04779>.

[53] Ke Wang, Junting Pan, Weikang Shi, Zimu Lu, Mingjie Zhan, and Hongsheng Li. Measuring multimodal mathematical reasoning with math-vision dataset. *arXiv:2402.14804*, 2024.

[54] Weihan Wang, Zehai He, Wenyi Hong, Yean Cheng, Xiaohan Zhang, Ji Qi, Shiyu Huang, Bin Xu, Yuxiao Dong, Ming Ding, and Jie Tang. Lvbench: An extreme long video understanding benchmark. *CoRR*, abs/2406.08035, 2024.

[55] Xinsheng Wang, Mingqi Jiang, Ziyang Ma, Ziyu Zhang, Songxiang Liu, Linqin Li, Zheng Liang, Qixi Zheng, Rui Wang, Xiaoqin Feng, Weizhen Bian, Zhen Ye, Sitong Cheng, Ruibin Yuan, Zhixian Zhao, Xinfa Zhu, Jiahao Pan, Liumeng Xue, Pengcheng Zhu, Yunlin Chen, Zhifei Li, Xie Chen, Lei Xie, Yike Guo, and Wei Xue. Spark-tts: An efficient llm-based text-to-speech model with single-stream decoupled speech tokens. *CoRR*, abs/2503.01710, 2025.

[56] Yiming Wang, Pei Zhang, Jialong Tang, Haoran Wei, Baosong Yang, Rui Wang, Chenshu Sun, Feitong Sun, Jiran Zhang, Junxuan Wu, Qiqian Cang, Yichang Zhang, Fei Huang, Junyang Lin, Fei Huang, and Jingren Zhou. Polymath: Evaluating mathematical reasoning in multilingual contexts. *CoRR*, abs/2504.18428, 2025. . URL <https://doi.org/10.48550/arXiv.2504.18428>.

[57] Yuancheng Wang, Haoyue Zhan, Liwei Liu, Ruihong Zeng, Haotian Guo, Jiachen Zheng, Qiang Zhang, Xueyao Zhang, Shunsi Zhang, and Zhizheng Wu. Maskgct: Zero-shot text-to-speech with masked generative codec transformer. *arXiv preprint arXiv:2409.00750*, 2024.

[58] Shangda Wu, Zhancheng Guo, Ruibin Yuan, Junyan Jiang, Seungheon Doh, Gus Xia, Juhan Nam, Xiaobing Li, Feng Yu, and Maosong Sun. Clamp 3: Universal music information retrieval across unaligned modalities and unseen languages. *arXiv preprint arXiv:2502.10362*, 2025.

[59] Yuning Wu, Jiahao Mei, Ming Yan, Chenliang Li, Shaopeng Lai, Yuran Ren, Zijia Wang, Ji Zhang, Mengyue Wu, Qin Jin, and Fei Huang. : A comprehensive benchmark for generative writing. *CoRR*, abs/2503.05244, 2025.

[60] Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai, Keqin Chen, Jialin Wang, Yang Fan, Kai Dang, et al. Qwen2. 5-omni technical report. *arXiv preprint arXiv:2503.20215*, 2025.

[61] Fanjia Yan, Huanzhi Mao, Charlie Cheng-Jie Ji, Tianjun Zhang, Shishir G. Patil, Ion Stoica, and Joseph E. Gonzalez. Berkeley function calling leaderboard. <https://gorilla.cs.berkeley.edu/blogs/8_berkeley_function_calling_leaderboard.html>, 2024.

[62] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, et al. Qwen2 technical report. *arXiv:2407.10671*, 2024.

[63] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. *arXiv preprint arXiv:2505.09388*, 2025.

[64] Qize Yang, Shimin Yao, Weixuan chen, Shenghao Fu, Detao Bai, Jiaxing Zhao, Boyuan Sun, Bowen Yin, Xihan Wei, and Jingren Zhou. Humanomniv2: From understanding to omni-modal reasoning with context. *CoRR*, abs/2506.21277, 2025.

[65] Ruibin Yuan, Yinghao Ma, Yizhi Li, Ge Zhang, Xingran Chen, Hanzhi Yin, Yiqi Liu, Jiawen Huang, Zeyue Tian, Binyue Deng, et al. Marble: Music audio representation benchmark for universal evaluation. *Advances in Neural Information Processing Systems*, 36: 39626–39647, 2023.

[66] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, et al. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. *arXiv:2311.16502*, 2023.

[67] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Ming Yin, Botao Yu, Ge Zhang, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. *arXiv preprint arXiv:2409.02813*, 2024.

[68] Yongyi Zang, Sean O’Brien, Taylor Berg-Kirkpatrick, Julian McAuley, and Zachary Novack. Are you really listening? boosting perceptual awareness in music-qa benchmarks. *arXiv preprint arXiv:2504.00369*, 2025.

[69] Bowen Zhang, Congchao Guo, Geng Yang, Hang Yu, Haozhe Zhang, Heidi Lei, Jialong Mai, Junjie Yan, Kaiyue Yang, Mingqi Yang, Peikai Huang, Ruiyang Jin, Sitan Jiang, Weihua Cheng, Yawei Li, Yichen Xiao, Yiying Zhou, Yongmao Zhang, Yuan Lu, and Yucen He. Minimax-speech: Intrinsic zero-shot text-to-speech with a learnable speaker encoder. *CoRR*, abs/2505.07916, 2025.

[70] Chujie Zheng, Shixuan Liu, Mingze Li, Xiong-Hui Chen, Bowen Yu, Chang Gao, Kai Dang, Yuqiong Liu, Rui Men, An Yang, et al. Group sequence policy optimization. *arXiv preprint arXiv:2507.18071*, 2025.

[71] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. *CoRR*, abs/2311.07911, 2023.

[72] Junjie Zhou, Yan Shu, Bo Zhao, Boya Wu, Zhengyang Liang, Shitao Xiao, Minghao Qin, Xi Yang, Yongping Xiong, Bo Zhang, Tiejun Huang, and Zheng Liu. benchmarking multi-task long video understanding. In *IEEE/CVF Conference on Computer Vision and Pattern Recognition, CVPR 2025, Nashville, TN, USA, June 11-15, 2025*, pp. 13691–13701. Computer Vision Foundation / IEEE, 2025.

[73] Ziwei Zhou, Rui Wang, and Zuxuan Wu. Daily-omni: Towards audio-visual reasoning with temporal alignment across modalities. *CoRR*, abs/2505.17862, 2025.

[74] Deyao Zhu, Jun Chen, Xiaoqian Shen, Xiang Li, and Mohamed Elhoseiny. Minigpt-4: Enhancing vision-language understanding with advanced large language models. *arXiv:2304.10592*, 2023.

[75] Haina Zhu, Yizhi Zhou, Hangting Chen, Jianwei Yu, Ziyang Ma, Rongzhi Gu, Yi Luo, Wei Tan, and Xie Chen. Muq: Self-supervised music representation learning with mel residual vector quantization. *arXiv preprint arXiv:2501.01108*, 2025.

[^1]: Alphabetical order.
