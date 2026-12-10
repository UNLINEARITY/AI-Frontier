---
id: qwen:qwen-audio-3-0-asr
title: Qwen-Audio-3.0-ASR Technical Report
source_url: https://arxiv.org/abs/2609.07549
source_sha256: 4ee0decb4dff3bf2fe20a3d45f0ee5debf123709a6f1b420f367e7732dcac7ae
ocr_sha256: 12b5d067b4d47da7d96975c150f1aeed3f580deb9a464496472fa529007244dc
---

# Qwen-Audio-3.0-ASR Technical Report

Qwen-Audio ASR Team

Alibaba Token Foundry

Project Page

## Abstract

In recent years, automatic speech recognition (ASR) has witnessed transformative advancements driven by three complementary paradigms: data scaling, model scaling, and deep integration with large language models (LLMs). However, bridging the gap between academic benchmark performance and real-world production utility remains a persistent challenge, particularly in handling diverse regional dialects, dynamic entities and hotwords, long-range contextual information, and disfluent spontaneous speech. In this report, we present Qwen-Audio-3.0-ASR, a Mixture-of-Experts (MoE) LLM-based ASR system designed to address these production demands through a unified, instruction-following framework. The model is built upon the Qwen backbone, and is trained on tens of millions of hours of large-scale speech data. Qwen-Audio-3.0-ASR supports transcription across 30 languages and 16 Chinese dialectal varieties spanning eight major dialect regions. Beyond multilingual and dialectal recognition, the model provides production-oriented capabilities including industry-domain entity recognition, hierarchical hotword customization, native single-pass transcription polishing, and long-audio contextual modeling. We further develop a dedicated streaming variant, Qwen-Audio-3.0-ASR-Streaming, for latency-sensitive applications. Extensive evaluations on Chinese, English, multilingual, and real-world industrial test sets demonstrate state-of-the-art or highly competitive recognition performance across a broad range of evaluation conditions, with strong performance relative to leading commercial and proprietary systems including GPT-4o Transcribe and Gemini 3.1 Pro.

## 1 Introduction

Automatic speech recognition (ASR) is a task of converting spoken language into written text. It is a foundational technology underpinning a wide range of real-world applications from voice assistants and live captioning to meeting transcription, intelligent customer service, and cross-lingual communication. As these applications expand, the demands placed on ASR systems have grown far beyond simply converting speech to text: users now expect accurate, context-aware, and immediately readable transcription across diverse languages, accents, and acoustic environments.

To meet these growing expectations, three complementary paradigms have driven ASR from traditional neural-network-based pipelines to modern large-model-based architectures in recent years: data scaling, model size scaling, and deep integration with large language models (LLMs). Data scaling has proven to be a fundamental driver. For example, the Whisper series $[1]$ demonstrated that expanding training data from 3K to over 680K hours yields more than a 20-point WER reduction, and the most competitive systems today leverage datasets covering tens of millions of hours. Model size scaling amplifies these gains: within the same Whisper family, increasing parameters from 38M to 1.5B produced over 40 points of additional multilingual WER improvement. The third paradigm, LLM integration, represents a methodological shift: by harnessing the linguistic knowledge and contextual reasoning of frontier LLMs, models such as Seed-ASR [2] and FireRedAudio [3] resolve semantic ambiguities and generate more coherent transcriptions than acoustic-only systems.

![](images/3d7a0bb8cf678833e963a130b4be58f7351f0d4f7a7b4b6e5137961bea8336c5.webp)  
Figure 1: Overview of Qwen-Audio-3.0-ASR and its production-oriented capabilities. The system supports multilingual and dialectal recognition, low-latency streaming, domain entity recognition, long-audio contextual modeling, hierarchical hotword customization, and native single-pass transcription polishing. The central ring highlights four system-level properties: instruction-controlled decoding, context awareness, native single-pass generation, and low latency.

Recent studies have continued to extend LLM-based ASR along several production-relevant directions. For multilingual recognition, Mixture-of-Experts (MoE) projectors with dynamic downsampling have been shown to improve cross-lingual adaptation and speech-text alignment $[4]$, while MEUSLI connects a pretrained speech encoder to open multilingual LLMs and supports ASR across 28 European languages $[5]$. For latency-sensitive applications, Uni-ASR explores a unified LLM-based architecture for both streaming and non-streaming recognition $[6]$. For context awareness and hotword recognition, recent approaches have explored large-vocabulary hotword retrieval with reinforcement-learning-based adaptation $[7]$, as well as acoustic cues and bias-word position prediction for rare-word recognition $[8]$.

However, bridging the gap between academic benchmark success and real-world production utility remains a persistent challenge. Conventional ASR models often simultaneously struggle with three practical demands: (1) handling diverse regional dialects within a single model rather than deploying per-market checkpoints; (2) performing robust contextual recognition of dynamic entities and hotwords that evolve faster than any fixed training set; and (3) delivering clean, reader-friendly transcripts free of disfluencies and self-corrections, without an expensive post-hoc rewriting pass.

In this report, we present Qwen-Audio-3.0-ASR, a Mixture-of-Experts LLM-based ASR (LLM-ASR) system that addresses the three production demands through a unified, instruction-following framework, as illustrated in Figure 1. Qwen-Audio-3.0-ASR is the successor to Fun-ASR [9]. Compared with its predecessor, this generation replaces the previous 7B dense language-model decoder with the Qwen MoE backbone, and further unifies multilingual and dialectal recognition, contextual conditioning, hotword customization, and transcription polishing within a flexible instruction-controlled interface. Relative to major commercial and proprietary ASR systems evaluated in this report, Qwen-Audio-3.0-ASR is distinguished by jointly supporting these production-oriented capabilities within a unified recognition framework. In addition, we develop a dedicated low-latency streaming variant, Qwen-Audio-3.0-ASR-Streaming, for latency-sensitive applications. Trained on large-scale data spanning tens of millions of hours, the system exhibits the following key capabilities:

• Flexible multilingual and dialectal coverage. Qwen-Audio-3.0-ASR takes a list of target languages as part of its input instruction and adapts decoding to the specified language combination at inference time. Through this single instruction-following interface, the system covers 30 languages and 16 dialectal varieties spanning eight major Chinese dialect regions.

• Industry-domain entity recognition and hierarchical hotword customization. A continuously expanding entity-mining and data-synthesis pipeline systematically improves recognition of domain-specific terminology across industries. This is complemented by a hierarchical hotword mechanism that separates high-confidence, contextually critical terms (P0) from a broader candidate pool (P1), using an LLM to perform semantic classification and assign the tiers.

• Single-pass disfluency polishing and long-context modeling. Rather than relying on a cascaded ASR-then-LLM-rewrite pipeline, Qwen-Audio-3.0-ASR performs disfluency removal, self-correction resolution, and punctuation normalization within the same decoding pass, conditioned on an instruction flag to eliminate the additional inference latency of an external LLM-rewriting stage. Long-context conditioning on previously recognized text further suppresses cross-utterance entity inconsistencies (e.g., in meetings and lectures) without requiring a manually maintained hotword list.

• Ultra-low-latency streaming. The streaming variant, Qwen-Audio-3.0-ASR-Streaming, is designed for latency-sensitive production scenarios. It sustains ultra-low first-token latency while delivering recognition accuracy that substantially outpaces competing industrial streaming engines across both Chinese and English.

• State-of-the-art performance. Extensive evaluations across Chinese, English, and multilingual benchmarks, as well as real-world industrial test sets, demonstrate the strong and well-balanced performance of Qwen-Audio-3.0-ASR. On Chinese and English benchmarks, the model achieves state-of-the-art results on several widely used test sets and remains highly competitive on the others. On multilingual benchmarks, it achieves the best macro-average error rates on GigaSpeechBench and Common Voice 15 among the evaluated systems, while maintaining competitive performance on FLEURS. Overall, Qwen-Audio-3.0-ASR consistently demonstrates strong performance against both open-source systems and leading commercial and proprietary models.

This report is organized as follows. Section 2 introduces the model architecture. Section 3 elaborates on the training and reinforcement learning paradigms and the corresponding training data. Deployment is shown in Section 4. Evaluation experiments are presented in Section 5.

## 2 Model Architecture

![](images/43e0ae3926e326066d585e85b6e61a8bbce53922340b17cd77cf96cc481911b9.webp)  
Figure 2: Overview of the instruction-controlled decoding workflow of Qwen-Audio-3.0-ASR.

Figure 2 illustrates the overall decoding workflow of Qwen-Audio-3.0-ASR, showing how audio inputs and user-specified conditions, including target languages, historical context, polishing instructions, and P0/P1 hotwords, are jointly incorporated into the decoding process. Qwen-Audio-3.0-ASR retains the overall topology of the previous-generation Fun-ASR model $[9]$, comprising four key components: (1) an audio encoder, implemented as multiple Transformer encoder layers, that extracts representations from the input speech; (2) an audio adapter, implemented as a two-layer Transformer encoder, that connects the audio encoder output to the LLM; (3) a CTC decoder built on top of the audio encoder to produce an initial recognition hypothesis, which is used for hotword customization (Section 5.4) and as a coarse alignment signal for long-audio context injection (Section 5.5); and (4) an LLM-based decoder that generates the final output conditioned on the audio representations and the CTC hypothesis.

The principal architectural change in this generation is the LLM-based decoder. We replace the previous dense decoder with the Qwen MoE backbone, increasing the linguistic and world-knowledge capacity available to the decoder through sparse expert routing. The audio encoder and audio adapter remain unchanged from Fun-ASR, consisting of the SenseVoice audio encoder $[10]$ and a two-layer Transformer adapter. The CTC decoder is also retained as a lightweight auxiliary module on top of the audio encoder. Rather than performing final autoregressive decoding, it provides an initial recognition hypothesis for hotword customization and a coarse alignment signal for long-audio context injection.

## 3 Training

The training of Qwen-Audio-3.0-ASR comprises five stages: audio encoder pretraining, audio-language model pretraining, LLM cooldown adaptation, supervised fine-tuning, and reinforcement learning. These stages progressively align acoustic representations with linguistic knowledge and instruction-following capabilities, while further optimizing the model for practical ASR objectives.

### 3.1 Pretraining of Audio Encoder

![](images/98f6d5f5428b108799a408304bf44e8a29eccc81f81d004139cdc83fd9adf0d1.webp)  
Figure 3: The pretraining pipeline for the audio encoder.

As illustrated in Figure 3, the audio encoder is trained in two consecutive stages: BEST-RQ self-supervised pretraining on large-scale unlabeled speech, followed by supervised training with an attention-based encoder–decoder (AED) objective on labeled audio-text data. Across the two stages, the pretraining corpus comprises tens of millions of hours of audio collected from diverse real-world scenarios.

BEST-RQ self-supervised pretraining. We first train the encoder using BEST-RQ $[11]$ on large-scale unlabeled speech collected from diverse real-world scenarios, covering domains such as artificial intelligence, biotechnology, e-commerce, education, entertainment, finance, and mobility. Acoustic frames are randomly masked, and the encoder predicts discrete targets generated from the corresponding unmasked features by a fixed random projection and a frozen codebook. This objective enables the encoder to learn contextual speech representations from large-scale and diverse unlabeled audio. Following our previous study on cross-modal initialization $[12]$, we initialize compatible Transformer layers of the encoder from a pretrained Qwen3 LLM $[13]$. Causal attention is replaced with bidirectional attention for speech encoding, while the acoustic front end is initialized separately. The resulting network is subsequently adapted to speech through BEST-RQ pretraining.

Supervised AED training. The pretrained encoder is then integrated into an AED model and optimized on large-scale labeled audio-text data, primarily covering Chinese and English. The labeled data are processed through a comprehensive pipeline that includes voice activity detection (VAD), pseudo-label generation by multiple ASR systems, including Paraformer-V2 [14], Whisper, and SenseVoice [10], followed by inverse text normalization (ITN). Following the general training paradigm of SenseVoice-Large [10], an autoregressive decoder attends to the encoder representations and predicts the reference transcription token by token, providing direct acoustic-text supervision. After this stage, the AED decoder is discarded, and the trained encoder is used to initialize the audio encoder of Qwen-Audio-3.0-ASR for subsequent Audio LLM pretraining.

### 3.2 Pretraining of Audio LLM

Initialization. The Audio LLM decoder is initialized from the language-model component of Qwen, while its vision-specific components are not used. The backbone adopts a Mixture-of-Experts (MoE) architecture. This provides substantial linguistic capacity and multilingual knowledge while maintaining relatively low per-token computation, making it suitable for Qwen-Audio-3.0-ASR, including its latency-sensitive streaming variant.

Training data and objective. During Audio LLM pretraining, we train the model on approximately 20 million hours of multilingual data constructed through our large-scale data pipeline, consisting primarily of ASR data and interleaved text–audio data. The pretrained audio encoder is kept frozen, while the audio adapter and the LLM decoder are jointly optimized. The model is trained with a cross-entropy loss over the target text tokens, enabling the audio adapter and LLM decoder to align acoustic representations with the LLM's textual representation space. This stage establishes the fundamental audio-text alignment required for subsequent ASR adaptation.

The resulting Audio LLM combines the pretrained linguistic knowledge of Qwen with the audio-text alignment learned in this stage. It provides several useful priors for downstream ASR, including multilingual knowledge, world knowledge for resolving semantically ambiguous entities and homophones, and instruction-following capability for handling flexible textual conditions. Meanwhile, the MoE architecture preserves a large total model capacity while activating only part of parameters per token, maintaining relatively low decoding cost.

### 3.3 LLM Cooldown Adaptation

Following Audio LLM pretraining, we introduce a cooldown stage to further adapt the decoder using a smaller but higher-quality dataset. This stage uses approximately 1 million hours of training data, with the language and dialect distribution rebalanced to improve coverage across different linguistic conditions. In addition to ASR data, the training mixture is enriched with audio understanding, speaker diarization, and SpeechQA data to expose the model to a broader range of tasks and instructions.

To improve data quality, we further filter the ASR portion using VibeVoice-based re-recognition and remove samples whose error rate exceeds 0.3. During this stage, the pretrained SenseVoice audio encoder remains frozen, while the audio adapter and the LLM decoder are jointly optimized using a cross-entropy loss over the target text tokens. Freezing the audio encoder preserves the acoustic representations learned during encoder pretraining, while updating the adapter and decoder allows the model to further refine audio-language alignment and adapt to the higher-quality, better-balanced training mixture. Compared with Audio LLM pretraining, this cooldown stage emphasizes higher-quality and better-balanced data while introducing more diverse audio tasks and instruction formats. It therefore refines the model's multilingual and instruction-following capabilities before subsequent supervised fine-tuning.

### 3.4 Supervised Fine-tuning (SFT)

SFT integrates the pretrained audio encoder, audio adapter, and the adapted Audio LLM obtained after the preceding Audio LLM pretraining and cooldown stages into a unified, instruction-controlled ASR system. During SFT, we jointly update the audio encoder and audio adapter, while keeping the base LLM parameters frozen and adapting the decoder through Low-Rank Adaptation (LoRA). The SFT stage uses tens of millions of hours of speech spanning 30 languages and 16 Chinese dialectal varieties. The training mixture combines human-transcribed speech, high-confidence pseudo-labeled data, noise-augmented speech, TTS-generated speech, simulated streaming data, far-field and room-simulated speech, code-switching data, multilingual and dialectal data, and speech from representative business scenarios. Training examples follow a unified conversational format in which the speech input is accompanied by an instruction containing optional specifications for target languages, polishing, historical transcript context, and hierarchical hotword candidates. These acoustic and textual conditions are jointly processed by the decoder, which is trained with an autoregressive next-token prediction objective. Training sequences are packed to a maximum length of 8,192 tokens. Multiple controls can be combined within a single instruction, enabling configurable recognition behaviors without separate task-specific decoders.

Specified-language transcription. To support flexible language control, the SFT mixture includes multilingual, dialectal, and code-switching speech covering the target languages and Chinese dialectal varieties. Each example may be accompanied by a list of target languages that specifies the expected transcription behavior. For monolingual transcription, the instruction requires the model to emit only speech belonging to the specified language and to avoid translating or rewriting speech from other languages into it. For multilingual speech, the model is instructed to preserve each supported language in its original written form. Training on diverse language combinations and code-switching examples enables the model to follow runtime language specifications and reduces unintended cross-language substitutions, particularly for lower-resource languages.

Domain-entity augmentation. To improve recognition of domain-specific entities that are individually rare in generic ASR data, we augment the SFT mixture with dedicated entity-focused examples. High-value entities are first mined from domains such as artificial intelligence, finance, healthcare, and IT, and an LLM generates diverse short utterances containing these entities based on retrieved factual context. The generated texts are converted into speech using CosyVoice3 [15], supplemented by human recordings for terms that are difficult to synthesize reliably. The resulting audio is then re-decoded by the current ASR model, and samples with unambiguous entity-level mismatches are filtered out. These curated examples are incorporated into SFT to increase the model's exposure to rare and rapidly evolving domain terminology.

Native transcription polishing. A binary polishing instruction determines whether the target preserves the verbatim spoken form or produces a cleaned transcript. Polishing-enabled examples teach the model to remove non-semantic fillers, collapse stuttering and unnecessary repetitions, resolve explicit self-corrections, and normalize punctuation and textual formatting while preserving the speaker's final intent. The polishing data are constructed from both real and synthetic examples. For real speech, we retain the original audio from existing ASR records and regenerate the textual supervision using a text LLM with production polishing instructions, followed by fidelity filtering to remove samples with semantic loss or unsupported insertions. For synthetic augmentation, an LLM injects fillers, repetitions, and self-corrections into canonical transcripts, and the resulting texts are converted into speech using TTS, followed by ASR-based pronunciation filtering and noise augmentation. Since the polished transcript itself serves as the ASR target, recognition and polishing are learned within the same autoregressive decoding process, without requiring a cascaded ASR–LLM rewriting pipeline.

Historical-context conditioning. For contextual training, transcripts or interaction records from preceding turns are prepended as reference information. The instruction explicitly indicates that the historical context may be incomplete, irrelevant, or incorrect, and that the current audio should remain the primary source of evidence. The context data are constructed from both real conversations and targeted synthetic examples. For real data, we match ASR records to their original sessions using audio identifiers, restore the chronological order of utterances, and use only preceding turns as context without LLM rewriting. For synthetic augmentation, we construct examples involving homophone-ambiguous entities together with correct, conflicting, noisy, or empty historical contexts and hotword conditions. This mixture encourages the model to exploit recurring entities and topic cues when they are informative, while avoiding unconditional copying from the provided context.

Hierarchical hotword conditioning. To train hierarchical hotword conditioning, each utterance is paired with two tiers of candidate hotwords. P0 contains high-confidence, high-priority terms, including key named entities and other contextually critical expressions, whereas P1 contains a broader candidate pool. An LLM assigns candidates to the two tiers by semantically matching them against the reference transcription, promoting unambiguous contextual matches to P0 and retaining the remaining candidates in P1. During SFT, both candidate sets are included in the instruction as auxiliary conditioning inputs. The model learns to place greater preference on P0 candidates when supported by the acoustic and contextual evidence, while using P1 as a broader source of possible entities. This design improves long-tail hotword recall without forcing acoustically unsupported candidates into the transcript.

Together, these data construction strategies and instruction-conditioned training objectives enable Qwen-Audio-3.0-ASR to jointly model acoustic evidence and user-specified controls within a unified framework. At inference time, language selection, native polishing, historical context, and P0/P1 hotwords can be enabled independently or composed within the same request, as illustrated in Figure 2.

### 3.5 Reinforcement Learning (RL)

Following SFT, we apply reinforcement learning to further optimize Qwen-Audio-3.0-ASR for practical ASR objectives that are difficult to capture with maximum-likelihood training alone.

RL training data. We construct a compact, high-quality RL dataset focusing on challenging real-world cases. The dataset includes: (1) hard cases identified from disagreements between the base model and multiple external ASR systems, including Whisper, FireRed-ASR, and SenseVoice; (2) long-duration utterances exceeding 20 seconds; (3) hallucination-related samples, including both actual hallucinations and genuine long repetitions that may superficially resemble hallucinations; (4) keyword- and hotword-focused samples; and (5) regular ASR data included to mitigate catastrophic forgetting. Different sample types are associated with task-specific reward functions during RL, as described below.

The FunVerl-ASR Framework. We develop FunVerl-ASR, a fully asynchronous reinforcement learning framework purpose-built for large audio-language models (LALMs). Existing RL frameworks for LLMs, such as verl [16] and TRL [17], assume text-only inputs and do not natively support the audio encoder that Qwen-Audio-3.0-ASR requires to convert speech waveforms into token-aligned embeddings. FunVerl-ASR addresses this gap by extending the verl infrastructure with audio-aware data pipelines, a dedicated audio feature extraction stage, and an asynchronous training loop that decouples rollout generation from policy optimization.

As illustrated in Figure 4, FunVerl-ASR decomposes RL training into four concurrent modules orchestrated by Ray:

• Audio Processor. Raw audio waveforms are converted into Mel-spectrogram features by the audio processor, while instruction text (including context, hotwords, and other flexible prompts) is tokenized by the Qwen tokenizer. Both outputs are passed together to the rollout engine.

• vLLM Rollout Engine. The vLLM-based inference engine receives Mel features and token IDs jointly. Inside the engine, the frozen audio encoder and adapter transform Mel features into frame-level audio embeddings, which are then merged into the text embedding sequence. The combined embedding sequence is decoded by the MoE LLM to generate $G$ candidate hypotheses per prompt.

• Reward Module. Each generated hypothesis is evaluated by a configurable reward module that supports rule-based scoring (CER, keyword recall, hotword hit, context entity match, hallucination detection, language consistency), LLM-judge scoring, and per-sample reward routing for mixed-domain batches.

• Megatron Policy Trainer. The actor model is trained using Megatron-Core with combined tensor, pipeline, and expert parallelism. After each gradient update, an NCCL-based checkpoint engine synchronizes the updated LLM decoder weights to the vLLM rollout workers, maintaining near-on-policy training without requiring full model reloading. The audio encoder remains frozen throughout RL and is not included in the parameter synchronization.

The key architectural innovation of FunVerl-ASR is its fully asynchronous training loop: the rollout engine continuously generates trajectories and pushes them into a message queue, while the policy trainer consumes batches from the queue and performs gradient updates independently. This eliminates the synchronous barrier between generation and training that dominates wall-clock time in conventional RL frameworks. A staleness threshold ensures that trajectories generated under excessively outdated policies are discarded, bounding the off-policy gap. The default configuration generates 8 hypotheses per prompt with a mini-batch size of 32 prompts per actor update.

We evaluate FunVerl-ASR's training efficiency on a 4-node cluster (32 A100 GPUs, split equally between rollout and training). The entire RL training of Qwen-Audio-3.0-ASR completes within one day using this configuration.

![](images/98547d5d0fb61feade9602c47a3923abbf4c5580e9c0affed9820f65475d58b6.webp)  
Figure 4: Overview of the FunVerl-ASR fully asynchronous RL framework for Qwen-Audio-3.0-ASR. The audio processor extracts Mel features and tokenizes instruction text; the vLLM rollout engine runs the frozen audio encoder internally and generates hypotheses from merged audio-text embeddings; the reward module scores each hypothesis; and the Megatron policy trainer performs GRPO updates with NCCL-based weight synchronization back to the rollout engine.

GRPO-based RL for ASR. Based on the FunVerl-ASR framework, we employ Group Relative Policy Optimization (GRPO) [18] as the RL algorithm. GRPO is a lightweight policy-based method that generates a group of responses $\{o_{i}\}_{i=1}^{G}$ per prompt and computes rule-based rewards $\{R_{i}\}_{i=1}^{G}$ without requiring a separately trained value network. The group-level rewards are normalized to compute the advantage:

$$
\hat {A} _ {i, t} = \frac {R _ {i} - \operatorname{mean} \left(\left\{R _ {j} \right\} _ {j = 1} ^ {G}\right)}{\operatorname{std} \left(\left\{R _ {j} \right\} _ {j = 1} ^ {G}\right)}\tag{1}
$$

The policy is optimized with a clipped objective and a KL penalty term:

$$
\begin{array}{c} L _ {\mathrm{GRPO}} (\theta) = \frac {1}{G} \sum_ {i = 1} ^ {G} \frac {1}{| o _ {i} |} \sum_ {t = 1} ^ {| o _ {i} |} \min \bigl (r _ {i, t} (\theta)   \hat {A} _ {i, t},   \operatorname{clip} \bigl (r _ {i, t} (\theta), 1 - \varepsilon , 1 + \varepsilon \bigr)   \hat {A} _ {i, t} \bigr) \\ - \beta   D _ {\mathrm{KL}} \bigl (\pi_ {\theta} \| \pi_ {\mathrm{ref}} \bigr) \end{array}\tag{2}
$$

$$
\text { where } r _ {i, t} (\theta) = \pi_ {\theta} (o _ {i, t} \mid q, o _ {i, <   t}) / \pi_ {\theta_ {\mathrm{old}}} (o _ {i, t} \mid q, o _ {i, <   t}).
$$

When WER is used as the reward, GRPO is reduced to a form closely related to Minimum Word Error Rate (MWER) training, a well-established criterion in the ASR community. Beyond basic WER, we design a composite reward function with per-sample routing to handle mixed-domain training batches:

• ASR Accuracy $(R_i^1)$. $1 - \mathrm{WER}(y^*, y)$ as the primary reward, with range $[0, 1]$.

• Keyword Accuracy and Recall ( $R_i^2$ ). Keyword recall encourages correct entity recognition; keyword accuracy penalizes insertion errors to balance precision and recall. Keywords are either manually annotated or LLM-identified.

• Hotword Reward $(R_i^3)$. For hotword-conditioned samples, a dedicated reward scores recognition of P0/P1 hotwords provided in the prompt, with asymmetric positive/negative gamma weighting.

• Context Reward ( $R_{i}^{4}$ ). For context-conditioned samples, rewards hit/miss of context-derived entities with configurable penalties for false insertions.

• Hallucination Suppression ( $R_{i}^{5}$ ). Hallucinated content is detected via pattern matching and penalized proportionally to the hallucinated span length.

FunVerl-ASR's reward routing mechanism selects the appropriate reward configuration per sample based on its data source (general, dialect, hotword, or context), enabling a single training run to jointly optimize across all production scenarios.

## 4 Deployment

### 4.1 Multilingual and Dialectal ASR

The availability of training data varies widely across different languages. Resource-rich languages such as Chinese and English have abundant data, whereas languages such as Vietnamese and Thai have comparatively limited resources. Previous releases addressed this by training a separate multilingual model, Fun-ASR-ML, alongside the primary Chinese-English model; the latest such model supported 31 languages, which is deployed as a checkpoint independent from the Chinese-English model.

Qwen-Audio-3.0-ASR replaces this per-market-model approach with a single flexible-instruction interface: a target-language list is passed as part of the input instruction, and the model adapts its decoding to the specified language combination at inference time, rather than requiring a checkpoint switch. Language combinations anchor on Chinese, English, or Japanese as the primary language and freely add secondary languages – for example “Chinese+English+Japanese”, “Chinese+French”, or “English+Indonesian” – covering cross-border customer service, multilingual meetings, and similar scenarios. Through this single interface, Qwen-Audio-3.0-ASR supports 30 languages across multiple regions: East Asian languages (Chinese, Japanese, and Korean); Southeast Asian languages (Vietnamese, Thai, Indonesian, Malay, and Tagalog); Hindi and Arabic; and European languages (English, French, German, Spanish, Portuguese, Russian, Italian, Dutch, Swedish, Danish, Finnish, Greek, Polish, Czech, Hungarian, Romanian, Bulgarian, Croatian, Slovak, and Norwegian). The same instruction interface additionally supports transcription and Mandarin translation for 16 Chinese dialectal varieties spanning eight major dialect regions.

### 4.2 Low-Latency Streaming Recognition

To support interactive speech applications, we introduce a hybrid streaming and full-context recognition framework. The streaming model processes incoming audio incrementally and continuously updates a provisional transcript for immediate on-screen display. Once the utterance is complete, the full-context large model re-evaluates the entire acoustic sequence and refreshes the provisional output with a more accurate finalized transcript. This coarse-to-fine workflow combines immediate user feedback with the recognition quality enabled by complete acoustic context.

Low-latency recognition is achieved by processing audio in short chunks with limited right context, allowing text to appear before an utterance is complete. At inference time, the chunk size and right-context length can be configured independently, providing multiple operating points without changing the overall recognition framework. Smaller contexts prioritize responsiveness, whereas larger contexts provide more acoustic evidence and improve recognition accuracy. The resulting system can therefore adapt to the latency and accuracy requirements of different application scenarios.

### 4.3 Message ASR for Context-Aware Transcription

Message ASR is a deployment profile of Qwen-Audio-3.0-ASR designed for real-world transcription scenarios, including voice input, meetings, interviews, and customer-service conversations. It turns spontaneous or extended speech into readable text that can be reviewed, shared, or archived with minimal editing. Rather than introducing a separate recognition stack, it composes the model's instruction-controlled capabilities into one decoding workflow. As illustrated in Figure 5, streaming audio chunks, historical context, native polishing instructions, and configurable right context are jointly consumed by Qwen-Audio-3.0-ASR. The model emits low-latency partial hypotheses during streaming and performs a full-context refresh after utterance-end detection, producing a more accurate and readable final transcript without introducing a separate recognition or rewriting pipeline. Incoming audio is processed incrementally to maintain a responsive provisional transcript; after endpoint detection, the complete utterance or speech segment is re-evaluated and the on-screen text is refreshed. Historical conversation turns or preceding transcript segments provide topic and entity continuity, while P0/P1 hotwords distinguish a small set of high-confidence terms from a broader candidate pool.

![](images/35b68e7f354c3b4cb6133c9b67f40576d9ed27322f00695c5fdf946241e8ceeb.webp)  
Figure 5: Overview of the Message ASR workflow built on Qwen-Audio-3.0-ASR. Streaming audio is decoded incrementally to provide responsive partial transcripts. Historical context supplies entity and topic cues, native polishing improves readability within the same decoding pass, and configurable right context balances streaming latency and recognition accuracy. At utterance end, the model refreshes the displayed hypothesis using the complete available context.

These signals guide the decoder only when they agree with acoustic and semantic evidence, reducing substitutions of names, products, and technical terms without blindly copying the prompt.

The same interface supports 30 languages and 16 dialectal varieties across eight major Chinese dialect regions. A target-language list can be supplied at runtime, allowing applications to preserve multilingual speech in its original writing system and support cross-lingual conversations without switching checkpoints. Native polishing converts disfluent speech into a readable transcript within the recognition pass by removing fillers and redundant repetitions, resolving explicit self-corrections, and normalizing punctuation while retaining the speaker's final intent. Because all conditions are consumed by the same model, applications can change language, context, hotword priority, and polishing behavior per request without maintaining parallel pipelines or adding a post-recognition rewrite service. These controls can be enabled independently or combined for different product modes, such as verbatim transcription, polished dictation, contextual meeting transcription, interview recording, customer-service documentation, and low-latency streaming. Message ASR therefore serves as a context-aware transcription interface that balances immediate visual feedback, long-tail entity accuracy, and final-text readability. Audio remains the primary source of evidence throughout the pipeline, which is essential when conversation history or user-provided hotwords are incomplete, outdated, or incorrect.

## 5 Evaluations

We evaluate Qwen-Audio-3.0-ASR on both open-source ASR benchmark datasets and real-world industry evaluation sets. For the open-source evaluation, we use corresponding test sets of AISHELL-1 [19], AISHELL-2 [20], FLEURS [21], LibriSpeech [22], WeNetSpeech [23], GigaSpeechBench [24] and CommonVoice [25] data sets. In addition to these public benchmarks, we evaluate the system on a broad set of internal industrial test sets designed to reflect practical deployment conditions. These evaluations cover industry-specific entities and long-tail terminology, hotword customization, long-audio contextual recognition, transcription polishing, and low-latency streaming recognition. The internal test sets span diverse acoustic conditions, speaking styles, application domains, and usage scenarios, providing a complementary assessment of the system's production-oriented capabilities.

### 5.1 Public Benchmark Results

#### 5.1.1 Chinese and English ASR Benchmarks

We evaluate Qwen-Audio-3.0-ASR against a range of publicly released models and commercial ASR systems on widely used Chinese and English benchmarks, as shown in Table 1. Panel A compares our model with results published in official model repositories or technical reports, whereas Panel B compares systems evaluated using our unified API-based evaluation pipeline. We therefore discuss the two panels separately.

Comparison with officially reported results. As shown in Panel A, Qwen-Audio-3.0-ASR has the lowest reported error rate on four of the seven test sets. Compared with the strongest officially reported baseline on each of these test sets, its error rate is lower by 0.08 percentage points (3.8% relative) on AISHELL-2, 0.60 points (22.4% relative) on FLEURS-zh, 0.18 points (7.4% relative) on LibriSpeech-other, and 0.36 points (7.7% relative) on WeNetSpeech-net. It also remains within 0.02 percentage points of the best officially reported result on LibriSpeech-clean. Because these baseline results are collected from different public sources, they may reflect source-specific preprocessing, reference transcripts, and scoring conventions. These numerical differences should therefore be interpreted with caution, particularly for WeNetSpeech-net, where our evaluations use corrected reference transcripts.

Comparison under our unified evaluation pipeline. As shown in Panel B, Qwen-Audio-3.0-ASR achieves the lowest error rate on four of the seven test sets. Relative to the strongest competing system evaluated using the same pipeline, it reduces the error rate by 0.30 percentage points (12.6% relative) on FLEURS-zh, 0.78 points (15.8% relative) on FLEURS-en, 0.16 points (11.9% relative) on LibriSpeech-clean, and 0.27 points (10.8% relative) on LibriSpeech-other. It additionally remains within 0.09 percentage points of the best result on AISHELL-2. These results demonstrate competitive recognition performance across both Chinese and English benchmarks.

#### 5.1.2 Multilingual ASR Benchmarks

To further assess the multilingual capabilities of the system, we evaluate Qwen-Audio-3.0-ASR on three public multilingual benchmarks, including GigaSpeechBench, Common Voice 15, and FLEURS, using WER or CER according to the language-specific evaluation protocol. As shown in Table 2, GigaSpeechBench covers seven East and Southeast Asian languages, on which Qwen-Audio-3.0-ASR achieves a macro-average error rate of 22.50%, the lowest among systems evaluated on all seven languages, and records the lowest error rate on five of them. On Common Voice 15, which covers five Asian languages together with Spanish and French, the model achieves the lowest macro-average error rate of 4.57% and the lowest error rate on six of the seven languages. On FLEURS, which evaluates seven Asian languages together with Spanish and Portuguese, the results are more mixed: Qwen-Audio-3.0-ASR records the lowest error rate on four of the nine languages, with a macro-average error rate of 4.94%.

### 5.2 Chinese Dialect Recognition and Consistency

We evaluate Chinese dialect recognition on an internal evaluation suite covering 16 Chinese dialects. The evaluation considers two complementary dimensions: transcription accuracy, measured by CER, and task consistency, as shown in Figure 6 and Figure 7.

The evaluation suite contains two task configurations. Sichuan, Shanxi, Henan, Jinan, Cantonese, Shaanxi, and Qingdao are evaluated using the ASR setting, in which the model is required to faithfully transcribe the speech in the corresponding dialect. Shanghai, Nanchang, Ningbo, Hakka, Hangzhou, Wenzhou, Hunan, Fujian, and Suzhou are evaluated using the automatic speech translation (AST) setting, in which the model is required to translate the dialectal speech into natural Mandarin.

Dialect consistency is evaluated by Qwen3.7-Max using a unified 0–10 scoring rubric. For each utterance, the evaluator first assesses semantic fidelity, including the preservation of the core intent and key information such as actions, entities, numbers, negation, and logical relations, and then checks compliance with the corresponding task requirements. For ASR, the output should faithfully preserve the target-dialect transcription, and inappropriate conversion into Mandarin is penalized when the reference contains explicit dialectal expressions. For AST, the output should be a natural

Table 1: Evaluation results on public ASR benchmark test sets. We report CER (%) for Chinese test sets and WER (%) for English test sets. For the competing systems, Panel A presents results taken from official public repositories or technical reports, whereas Panel B presents results obtained using our unified API-based evaluation pipeline on the same test sets. Qwen-Audio-3.0-ASR is repeated in both panels for reference. Lower values indicate better performance, and the best result within each panel on each test set is shown in bold. Because the results in Panel A may involve source-specific preprocessing and scoring conventions, direct quantitative comparisons are primarily made within Panel B. For WeNetSpeech-net, all results in Panel B and our model's results in Panel A are evaluated using corrected reference transcripts, following the audio-label mismatch discussion in WenetSpeech issue #63. The competing-system results in Panel A are retained as reported in their original sources.

<table><tr><td colspan="8">Panel A: Officially Reported Results</td></tr><tr><td>Test set</td><td>Metric</td><td>Whisper-large-v3</td><td>Kimi-Audio</td><td>Step-Audio 2</td><td>FireRed-ASR</td><td>LongCat-Flash-Omni Instruct</td><td>Qwen-Audio-3.0-ASR</td></tr><tr><td>AISHELL-1</td><td>CER</td><td>4.72</td><td>0.71</td><td>0.63</td><td>0.54</td><td>0.63</td><td>1.03</td></tr><tr><td>AISHELL-2</td><td>CER</td><td>4.68</td><td>2.86</td><td>2.10</td><td>2.58</td><td>2.78</td><td>2.02</td></tr><tr><td>FLEURS-zh</td><td>CER</td><td>5.18</td><td>3.11</td><td>2.68</td><td>4.81</td><td>3.99</td><td>2.08</td></tr><tr><td>FLEURS-en</td><td>WER</td><td>6.23</td><td>6.99</td><td>3.03</td><td>10.79</td><td>5.02</td><td>4.17</td></tr><tr><td>LibriSpeech-clean</td><td>WER</td><td>1.86</td><td>1.32</td><td>1.17</td><td>1.84</td><td>1.57</td><td>1.19</td></tr><tr><td>LibriSpeech-other</td><td>WER</td><td>3.43</td><td>2.63</td><td>2.42</td><td>4.52</td><td>4.01</td><td>2.24</td></tr><tr><td>WeNetSpeech-net</td><td>CER</td><td>11.89</td><td>6.45</td><td>4.67</td><td>4.94</td><td>6.09</td><td>4.31</td></tr></table>

<table><tr><td colspan="8">Panel B: Results from Our API Evaluation</td></tr><tr><td>Test set</td><td>Metric</td><td>GPT-4o Transcribe</td><td>Azure</td><td>Doubao-ASR</td><td>Fun-ASR-Flash</td><td>Tencent Hy-ASR-3.0-preview</td><td>Qwen-Audio-3.0-ASR</td></tr><tr><td>AISHELL-1</td><td>CER</td><td>3.34</td><td>1.60</td><td>1.54</td><td>0.76</td><td>0.78</td><td>1.03</td></tr><tr><td>AISHELL-2</td><td>CER</td><td>4.47</td><td>3.24</td><td>2.66</td><td>1.93</td><td>2.15</td><td>2.02</td></tr><tr><td>FLEURS-zh</td><td>CER</td><td>6.14</td><td>5.51</td><td>8.18</td><td>5.52</td><td>2.38</td><td>2.08</td></tr><tr><td>FLEURS-en</td><td>WER</td><td>5.79</td><td>5.47</td><td>6.50</td><td>4.95</td><td>5.45</td><td>4.17</td></tr><tr><td>LibriSpeech-clean</td><td>WER</td><td>1.58</td><td>1.90</td><td>3.36</td><td>1.35</td><td>1.60</td><td>1.19</td></tr><tr><td>LibriSpeech-other</td><td>WER</td><td>3.87</td><td>3.54</td><td>4.46</td><td>2.51</td><td>2.68</td><td>2.24</td></tr><tr><td>WeNetSpeech-net</td><td>CER</td><td>12.27</td><td>4.58</td><td>4.81</td><td>3.83</td><td>4.16</td><td>4.31</td></tr></table>

Mandarin translation without unintended dialect residue. An utterance is considered consistent if its score is at least 6. The consistency rate is computed as

$$
\text { Consistency } = \frac {1 0 0}{N} \sum_ {i = 1} ^ {N} \mathbf {1} [ s _ {i} \geq 6 ],
$$

where $s_{i}$ denotes the consistency score of the i-th utterance, N is the total number of utterances, and $1[\cdot]$ is the indicator function.

As shown in Figure 6, Qwen-Audio-3.0-ASR achieves the lowest CER on 11 of the 16 dialect subsets. Its macro-average CER is 9.40%, compared with 16.77% for Doubao-ASR and 20.40% for Tencent Hy-ASR-3.0-preview, corresponding to absolute reductions of 7.37 and 11.00 percentage points, respectively. The improvements are especially pronounced on challenging dialects. For example, on Wenzhou, Qwen-Audio-3.0-ASR reduces CER to 14.22%, compared with 64.63% for Doubao-ASR and 64.66% for Tencent Hy-ASR-3.0-preview. Substantial improvements are also observed on Shanghai, Nanchang, Ningbo, Hakka, Hangzhou, Hunan, Fujian, and Suzhou.

### 5.3 Industry-domain Entity Recognition

Beyond general-purpose recognition accuracy, real-world ASR systems require reliable recognition of domain-specific terminology, including financial terms, medical terminology, software and IT vocabulary, organization names, and other long-tail entities that occur relatively infrequently in generic training data and are therefore prone to substitution or omission errors. To improve recognition of such entities, we continuously mine domain-specific entity vocabularies and construct corresponding ASR training data through the entity-mining and data-synthesis pipeline described in Section 3.4.

Table 2: Error rates (%) of multilingual ASR systems on Common Voice 15, FLEURS, and GigaSpeechBench. The evaluation metric for each language is given in the second column. Japanese CER is computed following the normalization and scoring protocol specified in Fun-ASR PR #165. Lower values indicate better performance. Macro averages are calculated only for systems with results on all languages included in the corresponding benchmark. Bold values denote the lowest error rate among systems evaluated on the corresponding language. N/A denotes a language unsupported by the model.

<table><tr><td>Language</td><td>Metric</td><td>Doubao-ASR</td><td>Tencent Cloud ASR</td><td>Gemini 3.1 Pro</td><td>GPT-4o Transcribe</td><td>Azure</td><td>Qwen-Audio-3.0-ASR</td></tr><tr><td colspan="8">GigaSpeechBench</td></tr><tr><td>Indonesian</td><td>WER</td><td>27.73</td><td>32.55</td><td>24.47</td><td>39.52</td><td>25.02</td><td>23.68</td></tr><tr><td>Japanese</td><td>CER</td><td>29.47</td><td>34.56</td><td>39.12</td><td>45.46</td><td>29.94</td><td>28.48</td></tr><tr><td>Thai</td><td>CER</td><td>17.65</td><td>31.40</td><td>17.37</td><td>53.55</td><td>17.08</td><td>16.22</td></tr><tr><td>Filipino</td><td>WER</td><td>25.36</td><td>33.38</td><td>37.41</td><td>37.73</td><td>N/A</td><td>29.45</td></tr><tr><td>Vietnamese</td><td>WER</td><td>9.53</td><td>9.61</td><td>15.55</td><td>32.89</td><td>13.25</td><td>11.54</td></tr><tr><td>Korean</td><td>CER</td><td>14.52</td><td>15.00</td><td>19.70</td><td>32.52</td><td>16.39</td><td>13.50</td></tr><tr><td>Malay</td><td>WER</td><td>35.05</td><td>41.06</td><td>40.19</td><td>51.59</td><td>N/A</td><td>34.65</td></tr><tr><td>Macro average</td><td>-</td><td>22.76</td><td>28.22</td><td>27.69</td><td>41.89</td><td>-</td><td>22.50</td></tr><tr><td colspan="8">Common Voice 15</td></tr><tr><td>Indonesian</td><td>WER</td><td>4.25</td><td>7.79</td><td>12.92</td><td>8.74</td><td>4.78</td><td>3.66</td></tr><tr><td>Japanese</td><td>CER</td><td>6.44</td><td>12.02</td><td>11.52</td><td>11.22</td><td>6.81</td><td>5.64</td></tr><tr><td>Thai</td><td>CER</td><td>2.32</td><td>4.17</td><td>12.33</td><td>6.64</td><td>2.39</td><td>1.56</td></tr><tr><td>Vietnamese</td><td>WER</td><td>6.31</td><td>5.67</td><td>10.64</td><td>15.50</td><td>6.64</td><td>8.29</td></tr><tr><td>Korean</td><td>CER</td><td>3.89</td><td>8.16</td><td>4.86</td><td>5.80</td><td>3.32</td><td>3.09</td></tr><tr><td>Spanish</td><td>WER</td><td>5.42</td><td>4.95</td><td>3.97</td><td>4.18</td><td>3.40</td><td>3.09</td></tr><tr><td>French</td><td>WER</td><td>8.89</td><td>22.06</td><td>10.51</td><td>9.26</td><td>7.73</td><td>6.69</td></tr><tr><td>Macro average</td><td>-</td><td>5.36</td><td>9.26</td><td>9.54</td><td>8.76</td><td>5.01</td><td>4.57</td></tr><tr><td colspan="8">FLEURS</td></tr><tr><td>Indonesian</td><td>WER</td><td>5.24</td><td>12.77</td><td>3.72</td><td>3.73</td><td>3.12</td><td>2.89</td></tr><tr><td>Japanese</td><td>CER</td><td>3.16</td><td>15.39</td><td>3.95</td><td>2.98</td><td>2.08</td><td>1.61</td></tr><tr><td>Thai</td><td>CER</td><td>6.18</td><td>11.38</td><td>6.05</td><td>4.99</td><td>4.65</td><td>6.73</td></tr><tr><td>Filipino</td><td>WER</td><td>10.34</td><td>18.05</td><td>8.33</td><td>7.42</td><td>N/A</td><td>11.48</td></tr><tr><td>Vietnamese</td><td>WER</td><td>6.32</td><td>15.19</td><td>4.70</td><td>3.23</td><td>2.79</td><td>4.95</td></tr><tr><td>Korean</td><td>CER</td><td>4.86</td><td>8.93</td><td>4.24</td><td>4.06</td><td>3.89</td><td>4.94</td></tr><tr><td>Malay</td><td>WER</td><td>8.14</td><td>17.13</td><td>4.22</td><td>4.21</td><td>N/A</td><td>8.79</td></tr><tr><td>Spanish</td><td>WER</td><td>5.31</td><td>8.09</td><td>2.62</td><td>2.13</td><td>2.06</td><td>1.23</td></tr><tr><td>Portuguese</td><td>WER</td><td>7.19</td><td>13.71</td><td>3.46</td><td>2.80</td><td>2.59</td><td>1.87</td></tr><tr><td>Macro average</td><td>-</td><td>6.30</td><td>13.40</td><td>4.59</td><td>3.95</td><td>-</td><td>4.94</td></tr></table>

Figure 8 reports entity recall on an internal industry-domain evaluation set covering 15 domains, comparing Doubao-ASR, Tencent Hy-ASR-3.0-preview, and Qwen-Audio-3.0-ASR. Qwen-Audio-3.0-ASR achieves the highest entity recall across all evaluated domains. The improvements are particularly pronounced in Software & IT, where the evaluation contains many low-frequency and rapidly evolving technical entities such as software libraries, frameworks, and API names. Consistent improvements are also observed across domains including Artificial Intelligence, Healthcare, Agriculture, Manufacturing, and Culture, Sports & Media. Overall, these results demonstrate the effectiveness of Qwen-Audio-3.0-ASR in recognizing long-tail industry-specific entities across a diverse range of domains. The observed gains are also consistent with the expected benefits of the entity-mining and data-synthesis pipeline, although other improvements introduced in Qwen-Audio-3.0-ASR may also contribute to the overall performance gains.

### 5.4 Hotword Customization

Within Qwen-Audio-3.0-ASR, we introduce a hierarchical hotword customization mechanism. Retrieved hotword candidates are divided into two priority levels: a high-priority set (P0) and a broader candidate set (P1). During decoding, the two sets are assigned different conditioning strengths, with

![](images/de4f6888fb0676ff807a70039993baf7b78036c2dd13a8624ddf92fa3466b8a9.webp)  
Figure 6: Character error rate (CER, %) on an internal evaluation suite covering 16 Chinese dialects under the ASR and AST settings described in Section 5.2. We compare Doubao-ASR, Tencent Hy-ASR-3.0-preview, and Qwen-Audio-3.0-ASR. Lower values indicate better performance.

![](images/0966225e9c17ccb221e3ca37e688bd2955dbaa6dc3173caee3c7359370157c8b.webp)  
Figure 7: Dialect-consistency rates (%) on an internal evaluation suite covering 16 Chinese dialects. Each utterance is scored from 0 to 10 by Qwen3.7-Max, and an output with a score of at least 6 is counted as consistent. We compare Doubao-ASR, Tencent Hy-ASR-3.0-preview, and Qwen-Audio-3.0-ASR. Higher values indicate better performance.

P0 receiving a larger weight than P1. This design allows the model to emphasize high-confidence hotwords while still benefiting from a broader set of candidate terms.

Table 3 reports hotword recall with and without hotword conditioning across several long-tail entity categories. With hotword conditioning enabled, Qwen-Audio-3.0-ASR achieves the highest recall on all evaluated P0 categories, demonstrating the effectiveness of the hierarchical hotword mechanism for improving recognition of high-priority long-tail entities.

For subject terms and trending buzzwords, the improvement in P1 recall is smaller than that observed for the corresponding P0 categories, which is consistent with the weaker conditioning weight assigned to P1 candidates.

### 5.5 Long-audio Context Modeling

Many everyday recognition errors are homophone or first-mention-entity confusions that are only resolvable with context beyond the current utterance – for example, disambiguating a technical filename from a similar-sounding common phrase, or recognizing a person's name correctly only after it has already appeared earlier in the same conversation. Frame-local acoustic decoding cannot resolve these cases because its receptive field does not extend across utterance boundaries.

![](images/d2eaab95ef4cb40d5d9b94a4e96006677d84c50a887effdf94abc236ad4360bf.webp)  
Figure 8: Industry-domain entity recall across 15 domains. For visualization, radial positions are normalized independently within each domain so that the best-performing system lies on the outer ring; numerical labels report the original entity-recall values (%).

Table 3: Hotword recall (%) without vs. with hotword conditioning, by category and priority tier (P0/P1).

<table><tr><td rowspan="2">Category</td><td colspan="2">Doubao-ASR</td><td colspan="2">Fun-ASR-Flash</td><td colspan="2">Qwen-Audio-3.0-ASR</td></tr><tr><td>No hotword</td><td>+Hotword</td><td>No hotword</td><td>+Hotword</td><td>No hotword</td><td>+Hotword</td></tr><tr><td>Person names (P0)</td><td>32.27</td><td>82.64</td><td>37.33</td><td>95.26</td><td>62.12</td><td>99.43</td></tr><tr><td>Subject terms (P0)</td><td>75.14</td><td>93.06</td><td>71.84</td><td>92.53</td><td>69.36</td><td>99.42</td></tr><tr><td>Subject terms (P1)</td><td>84.36</td><td>93.04</td><td>86.02</td><td>96.73</td><td>88.46</td><td>95.31</td></tr><tr><td>Trending buzzwords (P0)</td><td>48.24</td><td>91.95</td><td>43.26</td><td>82.53</td><td>63.08</td><td>99.46</td></tr><tr><td>Trending buzzwords (P1)</td><td>51.24</td><td>89.48</td><td>53.92</td><td>87.00</td><td>74.00</td><td>88.34</td></tr><tr><td>AI entities (P0)</td><td>44.21</td><td>65.24</td><td>79.88</td><td>90.55</td><td>88.22</td><td>99.39</td></tr><tr><td>Brand names (P0)</td><td>44.18</td><td>57.88</td><td>80.14</td><td>95.55</td><td>83.83</td><td>97.95</td></tr><tr><td>Product entities (P0)</td><td>67.59</td><td>78.70</td><td>73.64</td><td>89.92</td><td>72.87</td><td>99.07</td></tr></table>

Building on the contextual supervised fine-tuning described in Section 3.4, Qwen-Audio-3.0-ASR conditions the transcription of the current audio segment on recently recognized text from the same session, functioning as a running context cache that requires no manually maintained hotword list.

Table 4 illustrates representative corrections enabled by this mechanism: entities and technical terms that recur across segments (e.g., a codebase name, a repeated technical abbreviation, or a person's name introduced earlier) are transcribed consistently once they are anchored by prior context, whereas the same segment decoded without that context reverts to a phonetically plausible but incorrect alternative.

Table 4: Representative corrections enabled by long-audio context. The context cues occurred earlier in the same session. Colored spans highlight recognition errors and their context-conditioned corrections.

<table><tr><td>Earlier context cue</td><td>Reference</td><td>Without long context</td><td>With long context</td></tr><tr><td>xsltproc style.xsl input.xml occurred earlier</td><td>style.xsl data.xml &gt; out.html</td><td>xsl data.xml &gt; out.html</td><td>style.xsl data.xml &gt; out.html</td></tr><tr><td>Earlier explanation: “这叫法条竞合”</td><td>法条竞合</td><td>划掉即可</td><td>法条竞合</td></tr><tr><td>The term unigram occurred twice earlier</td><td>我们称之为unigram</td><td>我们称之为unique</td><td>我们称之为unigram</td></tr><tr><td>TCC was repeatedly established as the metric name</td><td>our TCC will be...</td><td>our GGC will be...</td><td>our TCC will be...</td></tr><tr><td>The name “洛军是阿占的儿子” occurred earlier</td><td>洛军是阿占的儿子</td><td>洛君是阿占的儿子</td><td>洛军是阿占的儿子</td></tr><tr><td>The technical term softmax occurred earlier</td><td>softmax 形式</td><td>softmax 形式</td><td>softmax 形式</td></tr><tr><td>The mode name debug occurred earlier</td><td>只能debug 模式</td><td>只能第八个模式</td><td>只能debug 模式</td></tr><tr><td>The name “张贵生” occurred earlier</td><td>张贵生</td><td>张桂生</td><td>张贵生</td></tr></table>

![](images/7eafc6b7d3dfae3b62bb558207500a7d88054a5e634c0f2a7a04cb7c778906d7.webp)  
Figure 9: Readability and faithfulness of native polishing vs. the raw transcript and vs. an external ASR+LLM cascade.

### 5.6 Native Transcription Polishing

Conventional pipelines address filler words, stutter-like repetitions, and mid-sentence self-corrections through a second, cascaded stage: an LLM rewrites the raw ASR transcript after it is produced. This decouples acoustic decoding from text refinement, but it adds a second autoregressive generation pass whose latency lands directly on the critical path between end-of-utterance and text availability.

Qwen-Audio-3.0-ASR instead performs this cleanup within the same decoding pass as recognition: an instruction flag toggles whether the model emits the raw transcript or a polished version that removes filler words and stutter-like repetitions, resolves self-corrections in favor of the speaker's final intent, and normalizes punctuation and formatting, all without an additional model call. Figure 9 compares this native, single-pass polishing against the same model's raw output and against a conventional two-call cascade (the same raw ASR output rewritten by Qwen3.6-Plus). Native polishing raises the readability score from 2.53 to 3.44 (on an internal 5-point scale), reaching a faithfulness score (3.44) matching the two-call cascade closely (3.47), while requiring only a single inference pass instead of two.

![](images/24a6e425ad993d4c9deee7b4b559573296bf1b874e4f12d8eb942fc5b41661a5.webp)  
Figure 10: Representative Chinese and English polishing examples. The model removes fillers and repetitions, resolves self-corrections, and normalizes sentence structure, punctuation, and acronyms while preserving the intended meaning.

Figure 10 presents representative Chinese and English polishing examples. Taking the English cases as an illustration, the model removes hesitation fillers such as um and uh, collapses repetitions such as the the the, and resolves false starts by retaining the speaker's final intended expression. For example, the fragmented phrase I just to put it / some comparison is consolidated into Just to put it in some comparative context. The model also normalizes capitalization, punctuation, and acronyms, converting the spoken letter sequence d r r into DRR. These examples show that native polishing produces more fluent and readable transcripts while largely preserving the speaker's original meaning.

![](images/79bd111bb85f8ad5d4067df25b6c285040ab44d5dacdb11d6b1b7b7cedf5bbc4.webp)  
Figure 11: Latency–accuracy trade-off on internal Chinese and English industrial test sets. Chinese CER and English WER decrease as algorithmic latency increases, with the non-streaming setting achieving the lowest error rates.

### 5.7 Low-Latency Streaming Recognition

Streaming recognition performance is evaluated on internal industrial test sets for Chinese and English. We evaluate multiple streaming configurations with different audio chunk sizes and right-context windows, resulting in the algorithmic-latency operating points shown in Figure 11. All online decoding and latency measurements are performed on an NVIDIA H100 GPU. Both first-token latency and text-display latency are measured from the acoustic end of the corresponding spoken unit to the moment that unit first appears in the on-screen partial transcript. First-token latency applies this definition to the first correctly recognized token displayed on screen in each utterance, whereas text-display latency applies it throughout the utterance. As shown in Figure 11, Chinese CER and English WER decrease consistently as algorithmic latency increases, while the non-streaming setting achieves the lowest error rates. These results demonstrate a clear latency–accuracy trade-off and show that the system can be flexibly configured to meet different latency requirements.

Under the low-latency configuration, the system achieves a first-token latency below 200 ms and a text-display latency below 300 ms. At the 400 ms algorithmic-latency operating point in Figure 11, the system achieves a Chinese CER of 9.24% and an English WER of 13.38%, compared with 8.03% CER and 11.78% WER, respectively, in the non-streaming setting. This corresponds to relative error-rate increases of approximately 15.1% for Chinese and 13.6% for English.

## 6 Conclusion

In this report, we present Qwen-Audio-3.0-ASR, a large-scale LLM-based automatic speech recognition system built on the Qwen Mixture-of-Experts backbone and trained on tens of millions of hours of speech data. Through a unified instruction-following framework, Qwen-Audio-3.0-ASR supports transcription across 30 languages and 16 Chinese dialectal varieties, together with production-oriented capabilities including industry-domain entity recognition, hierarchical hotword customization, native single-pass transcription polishing, and long-audio contextual modeling. Extensive evaluations demonstrate strong and well-balanced performance across Chinese, English, multilingual, dialectal, and real-world industrial settings, including substantial improvements in long-tail entity recognition, hotword customization, and transcription readability. In addition to Qwen-Audio-3.0-ASR, we develop Qwen-Audio-3.0-ASR-Streaming as a dedicated low-latency streaming model for interactive applications. We further introduce Message ASR as a deployment profile of Qwen-Audio-3.0-ASR for real-world transcription scenarios, integrating historical context, hierarchical hotwords, native polishing, and low-latency transcription within a unified decoding workflow without introducing a separate recognition or rewriting pipeline. Together, these components provide a comprehensive ASR solution for diverse real-world production requirements.

## 7 Authors (in Alphabetical Order of Last Name)

• Chuanmeng Bian

• Daren Chen

• Zheng Li

• Wen Wang

• Peixin Chen

• Chengdong Liang

• Baiji Liu

• Wupeng Wang

• Cheng Wen

• Zhigao Chen

• Ying Liu

• Yuzhong Wu

• Zhiyun Fan

• Bin Ma

• Zijian Xia

• Zhifu Gao

• Yiping Peng

• Bo Gong

• Yunchong Xiao

• Yuezhang Peng

• Qing Gu

• Nan Yang

• Zhendong Peng

• Jiajun He

• Jianwei Yu

• Yu Pu

• Jixing Yu

• Yawei Hu

• Yang Shi

• Binbin Zhang

• Yunjie Ji

• Xin Shu

• Lei Zhang

• Jingbei Li

• Jian Tang

• Sitong Zhao

• Xiangang Li

• Biao Tian

• Guangdong Zhou

• Xu Li

• Peiyao Wang

• Yuan Zhou

• Zengxi Li

• Tianzi Wang

• Jianheng Zhuo

## 8 Acknowledgments

We are immensely grateful for the invaluable discussions, support, and assistance provided by many colleagues throughout the development of Qwen-Audio-3.0-ASR. Special thanks go to Qian Chen, Han Zhao, Chong Deng, Chaohong Tan, Cheng Wen, Qinglin Zhang, Xiang Lv, Wei Ju, Luyao Cheng, Haoxu Wang, Yongchao He, Chen Ding, Bangduo Chen, Siyu Wang, Zelan Yang, Changwei Li, and Shengkui Zhao.

## References

[1] Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust Speech Recognition via Large-Scale Weak Supervision. In Proc. ICML, volume 202 of Proceedings of Machine Learning Research, pages 28492–28518. PMLR, 2023.

[2] Ye Bai, Jingping Chen, Jitong Chen, Wei Chen, Zhuo Chen, Chuang Ding, Linhao Dong, Qianqian Dong, Yujiao Du, Kepan Gao, Lu Gao, Yi Guo, Minglun Han, Ting Han, Wenchao Hu, Xinying Hu, Yuxiang Hu, Deyu Hua, Lu Huang, Mingkun Huang, Youjia Huang, Jishuo Jin, Fanliu Kong, Zongwei Lan, Tianyu Li, Xiaoyang Li, Zeyang Li, Zehua Lin, Rui Liu, Shouda Liu, Lu Lu, Yizhou Lu, Jingting Ma, Shengtao Ma, Yulin Pei, Chen Shen, Tian Tan, Xiaogang Tian, Ming Tu, Bo Wang, Hao Wang, Yuping Wang, Yuxuan Wang, Hanzhang Xia, Rui Xia, Shuangyi Xie, Hongmin Xu, Meng Yang, Bihong Zhang, Jun Zhang, Wanyi Zhang, Yang Zhang, Yawei Zhang, Yijie Zheng, and Ming Zou. Seed-ASR: Understanding Diverse Speech and Contexts with LLM-based Speech Recognition. arXiv preprint, abs/2407.04675, 2024. doi:10.48550/arXiv.2407.04675. URL https://doi.org/10.48550/arXiv.2407.04675.

[3] Junjie Li, Xuelong Geng, Kun Xie, Feiyu Shen, Yichen Wu, Ziqi Dai, Yichen Han, Yan Jia, Kai Huang, Junjie Chen, et al. FireRedAudio: A General-Purpose Audio Language Model with Decoupled Continuous Representations for Understanding and Generation. arXiv preprint arXiv:2608.24168, 2026.

[4] Guodong Lin, Ziqi Chen, Yuxiang Fu, Ke Li, and Wei-Qiang Zhang. Enhancing Multilingual LLM-Based ASR with Mixture of Experts and Dynamic Downsampling. In Proc. ICASSP, pages 18807–18811, 2026. doi: 10.1109/ICASSP55912.2026.11464266.

[5] Lorenzo Concina, Seraphina Fong, Marco Matassoni, and Alessio Brutti. MEUSLI: A Multilingual Projector for LLM-Based ASR and Beyond. arXiv preprint, 2026. doi:10.48550/arXiv.2607.22100.

[6] Yinfeng Xia, Jian Tang, Junfeng Hou, Gaopeng Xu, and Haitao Yao. Uni-ASR: Unified LLM-Based Architecture for Non-Streaming and Streaming Automatic Speech Recognition. arXiv preprint, 2026. doi: 10.48550/arXiv.2603.11123. Submitted to Interspeech 2026.

[7] YuXiang Kong, JunFeng Hou, Jian Tang, Bingqing Zhu, Jicheng Zhang, and Shaofei Xue. Contextual Biasing for LLM-Based ASR with Hotword Retrieval and Reinforcement Learning. arXiv preprint, 2025. doi: 10.48550/arXiv.2512.21828.

[8] Sashi Novitasari, Takashi Fukuda, Gakuto Kurata, and George Saon. Contextual Biasing for ASR in Speech LLM with Common Word Cues and Bias Word Position Prediction. In Proc. ICASSP, 2026. doi: 10.1109/ICASSP55912.2026.11464559. URL https://doi.org/10.1109/ICASSP55912.2026.11464559.

[9] Keyu An, Yanni Chen, Zhigao Chen, Chong Deng, Zhihao Du, Changfeng Gao, Zhifu Gao, Bo Gong, Xiangang Li, Yabin Li, et al. Fun-ASR technical report. arXiv preprint arXiv:2509.12508, 2025.

[10] Keyu An, Qian Chen, Chong Deng, Zhihao Du, Changfeng Gao, Zhifu Gao, Yue Gu, Ting He, Hangrui Hu, Kai Hu, Shengpeng Ji, Yabin Li, Zerui Li, Heng Lu, Haoneng Luo, Xiang Lv, Bin Ma, Ziyang Ma, Chongjia Ni, Changhe Song, Jiaqi Shi, Xian Shi, Hao Wang, Wen Wang, Yuxuan Wang, Zhangyu Xiao, Zhijie Yan, Yexin Yang, Bin Zhang, Qinglin Zhang, Shiliang Zhang, Nan Zhao, and Siqi Zheng. FunAudioLLM: Voice Understanding and Generation Foundation Models for Natural Interaction Between Humans and LLMs. arXiv preprint, abs/2407.04051, 2024. doi: 10.48550/arXiv.2407.04051. URL https://doi.org/10.48550/arXiv.2407.04051.

[11] Chung-Cheng Chiu, James Qin, Yu Zhang, Jiahui Yu, and Yonghui Wu. Self-supervised learning with random-projection quantizer for speech recognition. In Kamalika Chaudhuri, Stefanie Jegelka, Le Song, Csaba Szepesvári, Gang Niu, and Sivan Sabato, editors, Proc. ICML, volume 162 of Proceedings of Machine Learning Research, pages 3915–3924. PMLR, 2022. URL https://proceedings.mlr.press/v162/chiu22a.html.

[12] Keyu An, Shiliang Zhang, and Zhijie Yan. Are Transformers in Pre-trained LM A Good ASR Encoder? An Empirical Study. arXiv preprint, abs/2409.17750, 2024. doi: 10.48550/arXiv.2409.17750. URL https://doi.org/10.48550/arXiv.2409.17750.

[13] An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, Chujie Zheng, Dayiheng Liu, Fan Zhou, Fei Huang, Feng Hu, Hao Ge, Haoran Wei, Huan Lin, Jialong Tang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jian Yang, Jiaxi Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keqin Bao, Kexin Yang, Le Yu, Lianghao Deng, Mei Li, Mingfeng Xue, Mingze Li, Pei Zhang, Peng Wang, Qin Zhu, Rui Men, Ruize Gao, Shixuan Liu, Shuang Luo, Tianhao Li, Tianyi Tang, Wenbiao Yin, Xingzhang Ren, Xinyu Wang, Xinyu Zhang, Xuancheng Ren, Yang Fan, Yang Su, Yichang Zhang, Yinger Zhang, Yu Wan, Yuqiong Liu, Zekun Wang, Zeyu Cui, Zhenru Zhang, Zhipeng Zhou, and Zihan Qiu. Qwen3 Technical Report. arXiv preprint, abs/2505.09388, 2025. doi:10.48550/arXiv.2505.09388. URL https://doi.org/10.48550/arXiv.2505.09388.

[14] Keyu An, Zerui Li, Zhifu Gao, and Shiliang Zhang. Paraformer-v2: An improved non-autoregressive transformer for noise-robust speech recognition. arXiv preprint, abs/2409.17746, 2024. doi: 10.48550/arXiv.2409.17746. URL https://doi.org/10.48550/arXiv.2409.17746.

[15] Zhihao Du, Changfeng Gao, Yuxuan Wang, Fan Yu, Tianyu Zhao, Hao Wang, Xiang Lv, Hui Wang, Chongjia Ni, Xian Shi, Keyu An, Guanrou Yang, Yabin Li, Yanni Chen, Zhifu Gao, Qian Chen, Yue Gu, Mengzhe Chen, Yafeng Chen, Shiliang Zhang, Wen Wang, and Jieping Ye. CosyVoice 3: Towards In-the-wild Speech Generation via Scaling-up and Post-training. arXiv preprint, abs/2505.17589, 2025. doi: 10.48550/ARXIV.2505.17589. URL https://doi.org/10.48550/arXiv.2505.17589.

[16] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. HybridFlow: A Flexible and Efficient RLHF Framework. In Proc. EuroSys, pages 1279–1297, 2025. doi: 10.1145/3689031.3696075. URL https://doi.org/10.1145/3689031.3696075.

[17] Leandro von Werra, Younes Belkada, Lewis Tunstall, Edward Beeching, Tristan Thrush, Nathan Lambert, Shengyi Huang, Kashif Rasul, and Quentin Gallouédec. TRL: Transformer Reinforcement Learning. https://github.com/huggingface/trl, 2020.

[18] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, YK Li, Yang Wu, et al. DeepSeekMath: Pushing the limits of mathematical reasoning in open language models. arXiv preprint arXiv:2402.03300, 2024.

[19] Hui Bu, Jiayu Du, Xingyu Na, Bengu Wu, and Hao Zheng. AISHELL-1: An Open-Source Mandarin Speech Corpus and a Speech Recognition Baseline. In Proc. O-COCOSDA, pages 1–5, 2017. doi: 10.1109/ICSDA.2017.8384449. URL https://doi.org/10.1109/ICSDA.2017.8384449.

[20] Jiayu Du, Xingyu Na, Xuechen Liu, and Hui Bu. AISHELL-2: Transforming Mandarin ASR Research Into Industrial Scale, 2018. URL https://arxiv.org/abs/1808.10583.

[21] Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. FLEURS: Few-Shot Learning Evaluation of Universal Representations of Speech. In Proc. SLT, pages 798–805, 2023. doi: 10.1109/SLT54892.2023.10023141. URL https://doi.org/10.1109/SLT54892.2023.10023141.

[22] Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur. LibriSpeech: An ASR Corpus Based on Public Domain Audio Books. In Proc. ICASSP, pages 5206–5210, 2015. doi:10.1109/ICASSP.2015.7178964.

[23] Binbin Zhang, Hang Lv, Pengcheng Guo, Qijie Shao, Chao Yang, Lei Xie, Xin Xu, Hui Bu, Xiaoyu Chen, Chenchen Zeng, Di Wu, and Zhendong Peng. WeNetSpeech: A 10000+ Hours Multi-Domain Mandarin Corpus for Speech Recognition. In Proc. ICASSP, pages 6182–6186, 2022. doi: 10.1109/ICASSP43922.2022.9746682. URL https://doi.org/10.1109/ICASSP43922.2022.9746682.

[24] Yujie Tu, Yifan Yang, Tianrui Wang, Yanqiao Zhu, Guodong Lin, Mingchen Shao, Haoran Wang, Junzhe Liu, Yuxiang Fu, Yizhou Peng, et al. GigaSpeechBench: A Real-World Multilingual Speech-to-Text Benchmark. arXiv preprint, 2026. doi: 10.48550/arXiv.2606.28884.

[25] Rosana Ardila, Megan Branson, Kelly Davis, Michael Kohler, Josh Meyer, Michael Henretty, Reuben Morais, Lindsay Saunders, Francis M. Tyers, and Gregor Weber. Common Voice: A Massively-Multilingual Speech Corpus. In Proc. LREC, pages 4218–4222, Marseille, France, 2020. European Language Resources Association. URL https://aclanthology.org/2020.lrec-1.520/.
