---
id: nvidia:nemotron-audex-technical-report
title: Unified Audio Intelligence Without Regressing on Text Intelligence
source_url: https://arxiv.org/abs/2607.05196
source_sha256: e64df489f62fc07aaace2a4f7d941c75eaa6f598e0ff37dc995fd6fb8840dbe6
ocr_sha256: 100583ee000f32d617b50e060a8a166636f080032f0f597144f71c88e03440ce
---

# Unified Audio Intelligence Without Regressing on Text Intelligence

Zhifeng Kong $^{*}$, Sang-gil Lee $^{*}$, Jaehyeon Kim $^{*}$, Boxin Wang $^{*}$, Zihan Liu, Sungwon Kim, Yang Chen, Arushi Goel, Rajarshi Roy, Wenliang Dai, Zhuolin Yang, Yangyi Chen, Dongfu Jiang, Sreyan Ghosh, Tuomas Rintamaki, Andrew Tao, Jonathan Raiman, Mohammad Shoeybi, Bryan Catanzaro, Wei Ping $^{*}$ $^{\dagger}$

* Equal contribution, with authors listed in reverse alphabetical order by first name.

† Leads the effort. Correspondence to: {zkong, sanggill, jaehyeonk, boxinw, wping}@nvidia.com.

## Abstract

Audio intelligence involves understanding, reasoning about, and generating both audio and speech. In this work, we introduce Nemotron-Labs-Audex-30B-A3B (Audex), a unified audio-text LLM built on Nemotron-Cascade-2-30B-A3B, a strong text-only MoE LLM. Audex adopts a simple unified design with a single Transformer decoder: audio inputs are encoded and projected into the text embedding space, while text tokens and quantized audio output tokens are treated uniformly during generation. This architecture enables strong audio-text fusion, seamless multimodal generation, and compatibility with standard LLM training and inference infrastructure. For training, we meticulously curate audio-text datasets comprising 157.4B audio tokens and 320.5B text tokens. We apply multi-stage supervised training on these datasets, followed by text-only Cascade RL and multi-domain on-policy distillation. Audex delivers state-of-the-art audio understanding, speech recognition and translation, text-to-speech, audio generation, and speech-to-speech generation, while preserving very compelling reasoning, alignment, knowledge, long-context, and agentic capabilities of its text-only LLM backbone with marginal or no regression. We release the model checkpoints to facilitate open research.

Nemotron-Labs-Audex-30B-A3B: the audio-text to audio-text model.

Nemotron-Labs-Audex-2B: the smaller 2B model uses the same training recipe as the 30B-A3B model.

## 1 Introduction

Audio, including speech, music and environmental sound, is central to how humans perceive, communicate, and experience the world, from understanding the physical environment and engaging in spoken conversation to expressing emotions beyond written language and appreciating music. As such, audio intelligence, which involves understanding, reasoning about, and generating both audio and speech, is an indispensable modality for building artificial general intelligence (AGI).

In recent years, substantial efforts have been devoted to building audio LLMs that excel at audio and speech understanding, including Audio Flamingo (Ghosh et al., 2025b, 2026; Goel et al., 2025; Kong et al., 2024a), Qwen2-Audio (Chu et al., 2024), Kimi-Audio (Ding et al., 2025), Voxtral (Liu et al., 2025a), and Step-Audio 2 (Wu et al., 2025a). Other works have explored unified LLMs capable of both audio understanding and generation, including Qwen-Omni (Team, 2026; Xu et al., 2025a,b), MiMo-Audio (Zhang et al., 2025a), and UALM (Tian et al., 2026).

It is worth noting that LLMs capable of handling multimodal inputs and outputs, including audio and vision, especially those supporting multimodal generation, often exhibit noticeable regressions on text benchmarks. For vision-only inputs, the NVLM study (Dai et al., 2024) documented this issue and addressed it by training on a mixture of high-quality text-only and vision-text data. For models with multimodal output capabilities, the issue is even more challenging. For example, even when the multimodal output domain is constraint to speech generation, Qwen3-Omni (Xu et al., 2025b) and Qwen3.5-Omni (Team, 2026) show degradation on key text benchmarks relative to their text-only counterparts – Qwen3 (Yang et al., 2025) and Qwen3.5 (Qwen-Team, 2026). $^{1}$ Such degradation is concerning because much of a model’s intelligence, including reasoning ability, knowledge, and agentic capabilities such as tool use, is encoded in text.

1 For example, Table 5 of the Qwen3-Omni technical report compares Qwen3-30B-A3B-Thinking-0527 with Qwen3-Omni-30B-A3B-Thinking and shows noticeable regressions on reasoning benchmarks.

The challenge is well recognized in frontier LLM development: building native multimodal LLMs capable of multimodal understanding and generation without compromising text intelligence is arguably a critical step on the path toward AGI. Along this direction, several efforts have integrated audio and vision understanding and generation into frontier proprietary LLMs, with GPT-4o (Hurst et al., 2024) and Gemini 2.5 (Comanici et al., 2025) as notable examples. In contrast, open frontier LLMs, such as DeepSeek-V4 (DeepSeek-AI, 2026) and GLM-5.1 (GLM-5-Team, 2026), remain text-only. Although Qwen3.5 (Qwen-Team, 2026) and Kimi-2.5 (Team et al., 2026) incorporate vision inputs, they do not yet support multimodal outputs such as audio.

In this work, we build and release Nemotron-Labs-Audex-30B-A3B (Audex for short throughout the paper) on top of the text-only Nemotron-Cascade-2-30B-A3B (Yang et al., 2026), a strong general-purpose LLM based on a 30B Mamba2-Transformer hybrid Mixture-of-Experts (MoE) architecture with 3B activated parameters (Blakeman et al., 2025b). Audex achieves state-of-the-art results in general audio understanding and generation across speech, music, and sound, while preserving the text intelligence of its LLM backbone, Nemotron-Cascade 2, with marginal or no regression (see Table 1). To this end, Audex is trained on the same text-only post-training data used for Nemotron-Cascade 2, combined with audio-text data.

Audex is a single unified model that supports both instruct mode for instant responses and thinking mode for reasoning across both text-only and audio-to-text tasks. Unlike cascaded systems with stacked models (Thinking-Machines-Lab, 2026) or thinker-talker architectures (Xu et al., 2025b), Audex is a single MoE Transformer decoder model that ingests audio inputs through an audio encoder followed by an MLP projection into the same embedding space as text, while treating text tokens and quantized audio tokens uniformly during autoregressive generation. This unified audio-text architecture enables seamless modality fusion and maximizes capabilities in audio-related tasks while preserving text intelligence across a broad range of benchmarks, especially reasoning benchmarks. Furthermore, the simple architecture is readily compatible with existing LLM training infrastructure (e.g., Megatron-LM (Shoeybi et al., 2019)) and inference stacks (e.g., vLLM (Kwon et al., 2023)), enabling scalable training and inference through well-engineered implementations.

We organize the remainder of this technical report as follows. We first highlight the main results in Section §2. We then introduce the model architecture and components in Section §3, followed by the model training recipes in Section §4. In Section §5, we present detailed results across different domains and training stages, along with more in-depth analysis. Finally, we discuss related work in Section §6.

## 2 Main Results

We evaluate Audex-30B-A3B along two dimensions: i) its text-only capabilities relative to its LLM backbone, including reasoning, knowledge, alignment, long-context understanding, and agentic performance; and ii) its audio-related capabilities, including audio understanding, speech recognition, speech translation, text-to-speech, audio generation, and speech-to-speech generation. The main results are shown in Table 1, the detailed results are described in Section 5, and Appendix A includes descriptions on benchmarks and evaluation setups.

As shown in Table 1, Audex achieves accuracies highly comparable to Nemotron-Cascade-2 on text-only benchmarks. In particular, it achieves even slightly higher accuracies than its text-only backbone on IMO AnswerBench, as well as on AIME 2026 and HMMT Feb2025 with tool-integrated reasoning. In contrast, reasoning benchmarks show substantial degradation for Qwen3-Omni-30B-A3B-Thinking (Xu et al., 2025b) compared to its text-only backbone Qwen3-30B-A3B-Thinking-2507. Qwen3.5-Omni-Flash (Team, 2026) also performs substantially worse than its LLM counterpart, Qwen3.5. $^{2}$

2 Although Qwen3-Omni-Flash is described in the official report as an in-house variant of Qwen3-Omni-30B-A3B, Qwen3.5-Omni-Flash is proprietary, and the Qwen3.5-Omni technical report does not disclose its relationship to Qwen3.5-35B-A3B.

Table 1: Main results. We report the results of Nemotron-Lab-Audex-30B-A3B alongside those of its text-only backbone, Nemotron-Cascade-2-30B-A3B. For the baseline models and their text-only backbones, we use numbers from the official report when available; otherwise, we evaluate them, as indicated by $\dagger$, using the recommended settings. We mark tool-integrated reasoning results with $\diamondsuit$ for math and code reasoning.

<table><tr><td>Benchmark</td><td>Step-Audio R1.1 33B</td><td>Qwen3 30B-A3B Thinking-2507</td><td>Qwen3-Omni 30B-A3B Thinking</td><td>Qwen3.5 35B-A3B</td><td>Qwen3.5 Omni-Flash (Proprietary)</td><td>Nemotron Cascade-2 30B-A3B</td><td>Audex 30B-A3B</td></tr><tr><td>Context Length</td><td>64K</td><td>256K</td><td>64K</td><td>256K</td><td>256K</td><td>1M</td><td>1M</td></tr><tr><td colspan="8">Reasoning</td></tr><tr><td>AIME 2025</td><td> $44.8^‡$ </td><td>85.0</td><td>73.7</td><td> $91.9^‡$ </td><td>-</td><td> $92.4|98.6^◇$ </td><td> $91.2|98.3^◇$ </td></tr><tr><td>AIME 2026</td><td> $57.8^‡$ </td><td>-</td><td>-</td><td> $91.1^‡$ </td><td>-</td><td> $90.9|95.0^◇$ </td><td> $89.4|96.6^◇$ </td></tr><tr><td>HMMT Feb25</td><td> $27.0^‡$ </td><td>71.4</td><td> $60.4^‡$ </td><td>89.0</td><td>59.0</td><td> $94.6|92.2^◇$ </td><td> $92.2|93.8^◇$ </td></tr><tr><td>IMO AnswerBench</td><td>-</td><td> $65.7^‡$ </td><td> $59.9^‡$ </td><td> $74.8^‡$ </td><td>51.5</td><td>79.3</td><td>81.1</td></tr><tr><td>LiveCodeBench v6</td><td> $22.9^‡$ </td><td>66.0</td><td> $59.2^‡$ </td><td>74.6</td><td>56.6</td><td> $87.2|88.4^◇$ </td><td> $85.3|86.2^◇$ </td></tr><tr><td>SciCode</td><td>-</td><td>33.3</td><td>30.6</td><td>38.0</td><td>25.5</td><td>36.4</td><td>35.2</td></tr><tr><td colspan="8">Knowledge</td></tr><tr><td>MMLU-Redux</td><td> $86.6^‡$ </td><td>91.4</td><td>88.8</td><td>93.3</td><td>90.0</td><td>86.3</td><td>86.4</td></tr><tr><td>MMLU-Pro</td><td> $75.3^‡$ </td><td>80.9</td><td> $80.4^‡$ </td><td>85.3</td><td>79.9</td><td>79.8</td><td>78.9</td></tr><tr><td>GPQA-Diamond</td><td> $60.7^‡$ </td><td>73.4</td><td>73.1</td><td>84.2</td><td>76.4</td><td>76.1</td><td>74.9</td></tr><tr><td colspan="8">Alignment</td></tr><tr><td>ArenaHard v2</td><td> $44.3^‡$ </td><td>56.0</td><td>55.1</td><td> $65.4^‡$ </td><td>-</td><td>83.5</td><td>81.6</td></tr><tr><td>IFBench (prompt)</td><td> $32.2^‡$ </td><td> $62.2^‡$ </td><td> $52.4^‡$ </td><td>70.2</td><td>38.4</td><td>82.9</td><td>77.8</td></tr><tr><td colspan="8">Long Context</td></tr><tr><td>AA-LCR</td><td>N/S</td><td> $51.8^‡$ </td><td> $11.0^‡$ </td><td>58.5</td><td>46.0</td><td>39.1</td><td>39.3</td></tr><tr><td>LongBench v2</td><td>N/S</td><td> $47.2^‡$ </td><td> $27.2^‡$ </td><td>59.0</td><td>46.4</td><td>40.3</td><td>41.3</td></tr><tr><td>NIAH (256K|1M)</td><td>N/S</td><td> $95.2|19.0^‡$ </td><td> $0.0|0.0^‡$ </td><td>-</td><td>-</td><td>100|99.0</td><td>99.4|83.4</td></tr><tr><td colspan="8">Agentic</td></tr><tr><td> $\tau^2$ -Bench</td><td>N/S</td><td>47.7</td><td>45.4</td><td>81.2</td><td>78.0</td><td>58.9</td><td>57.2</td></tr><tr><td>Terminal Bench 2.0</td><td>N/S</td><td> $2.2^‡$ </td><td> $1.1^‡$ </td><td>40.5</td><td>-</td><td>21.1</td><td>19.1</td></tr><tr><td>SWE Verified</td><td>N/S</td><td> $22.8^‡$ </td><td> $23.4^‡$ </td><td>69.2</td><td>-</td><td>50.2</td><td>48.2</td></tr><tr><td colspan="8">Audio Understanding</td></tr><tr><td>MMAU</td><td>73.6</td><td>N/S</td><td>75.4</td><td>N/S</td><td>80.4</td><td>N/S</td><td>75.6</td></tr><tr><td>MMAR</td><td>69.8</td><td>N/S</td><td>66.4</td><td>N/S</td><td>74.0</td><td>N/S</td><td>63.2</td></tr><tr><td>MMSU</td><td>74.1</td><td>N/S</td><td>70.2</td><td>N/S</td><td>72.2</td><td>N/S</td><td>63.4</td></tr><tr><td>Audio Entailment $_2$ </td><td>61.6</td><td>N/S</td><td>61.6</td><td>N/S</td><td>-</td><td>N/S</td><td>95.0</td></tr><tr><td colspan="8">Speech Recognition (WER↓)</td></tr><tr><td>OpenASR</td><td> $7.91^‡$ </td><td>N/S</td><td> $8.00^‡$ </td><td>N/S</td><td>-</td><td>N/S</td><td>6.82</td></tr><tr><td>LibriSpeech (clean)</td><td> $1.66^‡$ </td><td>N/S</td><td> $2.22^‡$ </td><td>N/S</td><td>1.11</td><td>N/S</td><td>1.34</td></tr><tr><td>LibriSpeech (other)</td><td> $3.28^‡$ </td><td>N/S</td><td> $4.38^‡$ </td><td>N/S</td><td>2.23</td><td>N/S</td><td>3.06</td></tr><tr><td>LibriSpeech (noisy)</td><td> $3.59^‡$ </td><td>N/S</td><td> $3.08^‡$ </td><td>N/S</td><td>-</td><td>N/S</td><td>2.92</td></tr><tr><td>Fleurs-Multilingual $_7$ </td><td> $6.59^‡$ </td><td>N/S</td><td> $4.27^‡$ </td><td>N/S</td><td>-</td><td>N/S</td><td>5.11</td></tr><tr><td colspan="8">Speech Translation (BLEU|COMET)</td></tr><tr><td>Fleurs (xx→en) $_7$ </td><td> $32.3|86.9^‡$ </td><td>N/S</td><td> $33.9|87.6^‡$ </td><td>N/S</td><td>-</td><td>N/S</td><td>34.0|86.9</td></tr><tr><td colspan="8">Text-to-Speech (WER↓)</td></tr><tr><td>Seed-TTS-Eval (en)</td><td>-</td><td>N/S</td><td>N/S</td><td>N/S</td><td>-</td><td>N/S</td><td>1.70</td></tr><tr><td colspan="8">Audio Generation (OpenL3 Fréchet Distance ↓)</td></tr><tr><td>AudioCaps</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>66.9</td></tr><tr><td>SongDescriber</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>62.7</td></tr><tr><td colspan="8">Speech-to-Speech</td></tr><tr><td>BigBenchAudio</td><td>97.6</td><td>N/S</td><td>-</td><td>N/S</td><td>59.0</td><td>N/S</td><td>90.0</td></tr></table>

![](images/11c3c0c87ff633d18a34fc387e753517fb4467d52b40887b90f53a5acd7c9569.webp)  
Figure 1: Audex-30B-A3B architecture. The LLM backbone is Nemotron-Cascade-2-30B-A3B. Audio inputs are encoded into continuous embeddings using an audio encoder and MLP adapters. Audex uses an extended vocabulary and directly predicts discrete speech and audio tokens in addition to text tokens.

On audio understanding benchmarks, Audex-30B-A3B achieves performance comparable to the strongest open models, including Step-Audio-R1.1-33B (Tian et al., 2025) and Qwen3-Omni-30B-A3B-Thinking, while only lagging behind the proprietary Qwen3.5-Omni-Flash. On speech recognition, Audex-30B-A3B achieves state-of-the-art performance, outperforming Step-Audio-R1.1-33B and Qwen3-Omni-30B-A3B-Thinking, while performing comparably to the proprietary Qwen3.5-Omni-Flash. As a versatile model, Audex-30B-A3B also delivers compelling performance on speech translation, text-to-speech, and speech-to-speech generation. It is worth noting that Audex is the only model among the strongest open models that supports general audio generation beyond speech.

## 3 Model Architecture

The model architecture of Audex is illustrated in Figure 1.

### 3.1 LLM Backbone

Audex-30B-A3B uses Nemotron-Cascade-2-30B-A3B (Yang et al., 2026) as the backbone LLM. It is a Mixture-of-Experts (MoE) LLM built upon the hybrid Mamba-Transformer (Blakeman et al., 2025b) with 52 layers and a model dimension of 2688. There are 128 routable experts and 6 activated experts. The details of the architecture can be found in Blakeman et al. (2025b). Specifically, we initialize the weights from the checkpoint obtained after SFT in the post-training process of Nemotron-Cascade-2-30B-A3B (Yang et al., 2026).

Furthermore, we build Audex-2B with a 2B dense Transformer as the LLM backbone, which has 28 layers, model dimension of 2048, and MLP intermediate size of 9216. This text-only 2B dense Transformer is trained using the same data and recipes as Nemotron-Cascade-2-30B-A3B.

The original vocabulary size of both backbone LLMs is 131,072, which we extend to 205,312 to accommodate audio tokens, as described in Section 3.3. These additional token embeddings are initialized with random

Gaussians with mean 0 and standard deviation 0.02.

### 3.2 Audio Encoder

We use the finetuned AF-Whisper from Audio Flamingo 3 (Goel et al., 2025) as our audio encoder. AF-Whisper shares the same architecture as Whisper Large-v3 (Radford et al., 2022) and extends the understanding abilities to general audio tasks beyond speech recognition. The input is 16kHz audio. For every 30 seconds of audio, AF-Whisper outputs audio features at 25Hz (i.e. a length 750 for the 30 seconds) with a dimension of 1280. We split audio into 30-second windows and pad the final partial window to 30 seconds similar to Liu et al. (2025a). We use 2-layer MLP adapters to convert the audio features to the LLM model dimension.

### 3.3 Audio Codec

Audio codec tokenizes waveform into discrete indices. Audex expands its text vocabulary set and assigns the audio codec tokens to the new indices. Audex is then trained to directly predict the audio tokens for audio generation tasks in addition to text tokens using the same cross-entropy loss.

We use different codecs for speech and non-speech generation. Speech is tokenized using a speech-focused codec and non-speech sound is tokenized using a general-purpose audio codec with separate vocabularies. The separate codec dispatch design offers a flexible way to decode audios using specialized strategies for speech and non-speech sound. For example, a speech-focused codec can use a single-layer quantizer with lower tokens per second for efficient prediction, whereas non-speech sound can use a multi-layer quantizer (e.g. residual vector quantization (RVQ) (Zeghidour et al., 2021)) with higher tokens per second target because non-speech generally has more complex auditory structure that warrants a higher budget.

We use X-Codec2 (Ye et al., 2025b) to tokenize speech. X-Codec2 is a speech-focused codec that operates at 50Hz frame rate and uses a single-layer finite scalar quantization (FSQ) (Mentzer et al., 2023) with a 65536 codebook size. That is, speech is tokenized at 50 token/s with 65536 vocabulary size.

We use X-Codec (Ye et al., 2025a) to tokenize non-speech audio, following UALM (Tian et al., 2026). X-Codec is a general-purpose audio codec that operates at 50Hz. It uses an 8-layer RVQ (Zeghidour et al., 2021) with 1,024 codebook size per layer. We use the first 4 RVQ layers to reduce the number of tokens used for Audex. We apply a simple flattening pattern (Copet et al., 2024) for the two-dimensional RVQ tokens (frame and depth) so that Audex handles the structure of RVQ tokens same as text. Therefore, non-speech is tokenized at $50 \times 4 = 200$ token/s with $1024 \times 4 = 4096$ vocabulary size.

The speech and audio token indices are directly appended to the vocabulary as <speechcodec\_{id}> and <audiocodec\_{id}>. We append the full vocabulary per codec: 65536 speech tokens and 8192 non-speech audio tokens. For the latter, we reserve the full $8 \times 1024 = 8192$ entries corresponding to the 8-layer RVQ depth, even though only the first 4 layers are used for Audex. We also append special tokens for audio generation: <speechgen\_start>, <speechgen\_end>, <audiogen\_start>, and <audiogen\_end> are inserted at the start and end of generation, along with a placeholder <audiogen> token that reserves a region for generation replaced by <speechcodec\_{id}> or <audiocodec\_{id}> for a given training sample using the audio codec. This results in a total of $131072 + 65536 + 8192 + 5 = 204805$ vocabulary size for Audex. To support tensor parallelism in Megatron-LM framework (Shoeybi et al., 2019), we further pad the model's embedding table to size 205312, which is divisible by 512.

The inputs and outputs of the audio codecs are in 16kHz. We apply two strategies for audio decoding: (i) for non-speech audio from X-Codec, to improve perceptual audio quality and bandwidth, we train a separate enhancement VAE as in Tian et al. (2026) with an acoustic reconstruction training recipe based on BigVGAN-v2 (Lee et al., 2023). It increases the sampling rate to 48kHz and reduces codec artifacts. (ii) For faster inference from the predicted X-Codec2 tokens, we train a streaming decoder using a causal ConvNeXt architecture (Liu et al., 2022) based on Vocos (Siuzdak, 2023) to replace X-Codec2's non-causal decoder. We find using a small look-ahead context window ensures high semantic accuracy and maintains fast streaming inference.

## 4 Model Training

### 4.1 Training Data

Audex is trained on a mix of text, audio, and interleaved text-audio data. The text-only data are similar to those in LLM post-training. The audio data include speech data and general non-speech sound. For speech, we train on classic automatic speech recognition (ASR), automatic speech translation (AST), and text-to-speech (TTS) datasets. For general non-speech sound, we train on audio understanding (audio and text in, text out) and text-to-audio (TTA) datasets. The dataset statistics can be found in Table 2.

We follow Nemotron-Cascade-2 (Yang et al., 2026) in terms of text supervised fine-tuning (SFT) and reinforcement learning (RL) data. The dataset includes a wide range of tasks for reasoning, math, coding, alignment, long-context tasks, agentic tasks, and multi-lingual tasks from Nemotron-Cascade (Wang et al., 2025a) and Nemotron 3 Nano (Blakeman et al., 2025b). For text SFT data, we filter samples that exceed the total length of 200K tokens.

For ASR and AST, we use publicly available speech corpora with permissive licenses. We format each ASR target response as the input language followed by the transcript. To improve ASR robustness across diverse noisy and reverberant environments, we augment the dataset by generating noisy and reverberant versions of its clean speech. We use real full-band noise and room impulse responses from the 5th DNS Challenge resources (Dubey et al., 2024), and keep the original transcript as the target. For AST, each target response contains the source language, the source-language transcription, and the English translation in sequence, allowing the model to learn speech translation through an intermediate transcription step.

For TTS, we use publicly available speech corpora with permissive licenses, including dedicated TTS corpora and clean samples from the ASR data. For fixed-voice TTS, we select a synthetic voice from Tortoise (Betker, 2023) that has good reconstruction quality with X-Codec 2, and use Qwen3-TTS-12Hz-1.7B-Base (Hu et al., 2026) to convert about 8% of the TTS data to this voice. We threshold input audio lengths to be between 0.1 and 120 seconds; nevertheless, most of the samples are between a few and twenty seconds.

We follow Audio Flamingo 3 (Goel et al., 2025) and Audio Flamingo Next (Ghosh et al., 2026) in terms of audio understanding data. We use samples in the format of single-turn audio question-answering and re-sample all audio to 16kHz during pre-processing. We threshold input audio lengths to be between 0.1 and 900 seconds.

We follow the methods in ETTA (Lee et al., 2025), Stable Audio Open (Evans et al., 2024), Tango-AF (Kong et al., 2024b), and TangoFlux (Hung et al., 2024) to curate our text-to-audio generation data. We use permissively licensed samples from these datasets, and apply filters to remove low-quality or uncorrelated samples. We fix output length to be 10 seconds, as training on variable lengths may introduce instability in early experiments.

### 4.2 Chat Templates

We include all of our chat templates in Figure 2. The text chat and tool-calling templates follow Yang et al. (2026). The audio understanding, speech recognition, and speech translation are all formatted via the audio QA format, where the input audio is represented by the <sound> token, the user asks a question, and the assistant provides the answer in the non-thinking mode. For text-to-speech generation, the user turn is fixed to “</text to speech/>Generate speech for this transcription. {transcription}”, and the model outputs the speech tokens. Similarly, for text-to-audio generation, the user turn is fixed to “</text to audio/>Generate audio for this caption. {caption}”, and the model outputs the audio tokens.

![](images/367b531c7b242bbe1d23dbddbe207862bfcb3ce1470bbdb5d6471d33ba43d598.webp)  
(a) Chat Templates for Text (same as Yang et al. (2026)). To use the non-thinking mode, we directly append the </think> token after <think> without "\n".

Chat Templates

<im\_start>system
You are a helpful and harmless assistant.
You are not allowed to use any tools<|im\_end|>
<im\_start>user
User contents. <im\_end>
<im\_start>assistant
<think>
Model thinking contents.
</think>
Model outputs.<im\_end>

Text-to-Speech Templates

<im\_start>system
You are a helpful and harmless assistant.
You are not allowed to use any tools<|im\_end|>
<im\_start>user
<|text to speech|> Generate speech for this transcription.
Hello, how are you today?<im\_end>
<im\_start>assistant
<think></think>
<speechgen\_start><speechcodec\_123>...
<speechcodec\_456><speechgen\_end><im\_end>

(c) Text-to-Speech Templates. We use the <audiogen> placeholders in data manifests and replace these with the actual speech codec tokens after loading the base64-decoded representations (see Section 4.5).

Audio QA Templates

<im\_start>system
You are a helpful and harmless assistant.
You are not allowed to use any tools<|im\_end|>
<im\_start>user
User contents (e.g., Transcribe the speech in the input audio; Translate the spoken content in the audio to English; Where is the communication likely taking place?). <sound><im\_end>
<im\_start>assistant
<think></think>
Model outputs.<im\_end>

(b) Audio Question-Answering Templates. The <sound> special token will be replaced by sound embeddings <so\_start><so\_embedding>...<so\_embedding><so\_end> computed from the MLP adapters.

Text-to-Audio Templates

<im\_start>system
You are a helpful and harmless assistant.
You are not allowed to use any tools<|im\_end|>
<im\_start>user
<|text to audio|> Generate audio for this caption. Birds chirping in a forest.<im\_end>
<im\_start>assistant
<think></think>
<audiogen\_start><audiocodec\_123>...
<audiocodec\_456><audiogen\_end><im\_end>

(d) Text-to-Audio Templates. We use the <audiogen> placeholders in data manifests and replace these with the actual audio codec tokens after loading the base64-decoded representations (see Section 4.5).

Figure 2: Templates for (a) text-only chats (see tool-calling templates in Yang et al. (2026)), (b) audio question-answering, which includes audio understanding, speech recognition, and speech translation, (c) text-to-speech synthesis, and (d) text-to-audio synthesis.

Table 2: Audex data statistics grouped by data types and tasks. The number of samples refer to the number of input–output pairs for text and audio tasks, where partial duplications are considered as different samples (e.g. different inputs for the same output, or different outputs for the same inputs). The total audio hours are measured under 16kHz. The total audio tokens are measured with X-Codec (RVQ4) for general audio and X-Codec2 for speech. The total text tokens are measured with the Audex tokenizer. The total tokens is a simple addition of audio and text tokens.

<table><tr><td>Task</td><td># samples</td><td>audio hours</td><td>audio tokens</td><td>text tokens</td><td>total tokens</td></tr><tr><td>Text-to-Speech (TTS)</td><td>147M</td><td>421K</td><td>75.8B</td><td>5.2B</td><td>81.0B</td></tr><tr><td>Text-to-Audio (TTA)</td><td>12M</td><td>34K</td><td>24.3B</td><td>0.4B</td><td>24.7B</td></tr><tr><td>Audio Understanding</td><td>49M</td><td>308K</td><td>27.7B</td><td>2.2B</td><td>29.9B</td></tr><tr><td>Speech Recognition (ASR)</td><td>95M</td><td>201K</td><td>18.1B</td><td>4.4B</td><td>22.5B</td></tr><tr><td>Speech Translation (AST)</td><td>58M</td><td>128K</td><td>11.5B</td><td>5.3B</td><td>16.8B</td></tr><tr><td>Text SFT</td><td>33M</td><td>0</td><td>0</td><td>303.0B</td><td>303.0B</td></tr><tr><td>Total</td><td>394M</td><td>1,092K</td><td>157.4B</td><td>320.5B</td><td>477.9B</td></tr></table>

### 4.3 Training Loss and Classifier-Free Guidance

Audex is trained with the standard LLM loss function:

$$
\max _ {\theta} \left\{\frac {1}{\# \text {Trainable tokens}} \sum_ {i: x _ {i} \text {is trainable}} \log p _ {\theta} (x _ {i} | x _ {<   i}) \right\},\tag{1}
$$

where $x_{i}$ is the i-th token in a sample, and $p_{\theta}(x_{i}|x_{<i})$ is the model's predicted likelihood of $x_{i}$ given all prior tokens $\{x_{1}, x_{2}, \cdots, x_{i-1}\}$. In a packed sequence of k samples, let $L_{j}$ be the vector of Cross-Entropy losses of the j-th sample, and $|L_{j}|$ the length of $L_{j}$. We use the square averaging loss function (Chen et al., 2024d) $^{3}$

3 https://github.com/NVIDIA/Megatron-LM/blob/main/examples/multimodal/train.py

$$
\text { Scaled - Loss } (\{L _ {1}, \dots , L _ {k} \}) = \left(\sum_ {j = 1} ^ {k} \frac {\text { sum } (L _ {j})}{\sqrt {| L _ {j} |}}\right) \cdot \left(\sum_ {j = 1} ^ {k} \sqrt {| L _ {j} |}\right) ^ {- 1}.\tag{2}
$$

For the Audex-30B-A3B model MoE layers, we use auxiliary-loss-free load balancing (Liu et al., 2024a; Wang et al., 2024a) with an update rate of $10^{-3}$, top-K routing scale of 2.5, together with the standard load balancing loss (Lepikhin et al., 2020) with a coefficient of $10^{-6}$.

To enable classifier-free guidance (CFG) (Ho and Salimans, 2022), we need to learn an unconditional distribution $p_{\theta}(\cdot |\emptyset)$. This will enable CFG sampling at inference time by modifying the logits to:

$$
p _ {\theta} ^ {\mathrm{CFG}} (\cdot | x _ {<   i})) = p _ {\theta} (\cdot | x _ {<   i})) + (\lambda - 1) \cdot [ p _ {\theta} (\cdot | x _ {<   i})) - p _ {\theta} (\cdot | \emptyset)) ].\tag{3}
$$

Similar to UALM (Tian et al., 2026), we set $\emptyset$ to be $i - 1$ consecutive, un-trainable padding tokens so that it has the same lengths as $x_{<i}$. In practice, the common way to enable CFG training is to randomly flip the conditions $x_{<i}$ to $\emptyset$ at at fixed probability (e.g., $10\%$ ) (Ho and Salimans, 2022). Since flipping the tokens on-the-fly could complicate our training infrastructure and parallelism implementation, and we only need CFG training for certain tasks (speech and audio generation), we use an equivalent pre-processing approach. Specifically, we randomly select $10\%$ of speech and audio generation data, convert their transcriptions or captions into a random number of padding tokens, and blend these data into the training dataset.

![](images/fa6234ac1b6dda1755ff9f9a86e55297648f9ec95b135f984efe0263a9169c67.webp)  
Figure 3: Audex training stages. In the SFT stage, we study two training curriculums: (1) the multi-stage curriculum – which adds one type of capabilities at a time, and (2) the consolidated single-stage curriculum – which combines all types of task together. The resulting model is called Audex SFT. We then apply cascaded RL in the text domain similar to Nemotron-Cascade 2, and obtain Audex.

### 4.4 Training Stages

#### 4.4.1 Supervised Fine-Tuning

In this work, we find that it is possible to build a best-in-class audio LLM without audio- or speech-related pretraining. We start with the text-only pretrained LLM and study two post-training strategies (see Figure 3 (upper)). The first is the multi-stage SFT strategy, where we decouple different tasks in different stages and gradually add more tasks.

\- We first apply text-only SFT same as Nemotron-Cascade 2 SFT (Yang et al., 2026). Indeed, we directly reuse the checkpoint after SFT from Nemotron-Cascade 2.

\- We then extend the vocabulary to include audio and speech tokens, add the audio encoder and initialized MLP adapters, and warmup these components. We call this the audio warmup stage; in this stage, we only train on the MLP adapters and audio token embeddings. We freeze text token embeddings because training on these leads to degraded text quality (see analysis in Appendix C.1).

\- After audio warmup, we conduct audio generation SFT. We unfreeze the entire LLM and train on audio/speech generation data plus text-only data to maintain the text abilities. We introduce this stage without audio-to-text tasks as audio and speech token generation are entirely new tasks for the model, and thus require more training to learn effectively. Note that audio encoder and MLP are not involved with audio/speech generation and text-only data.

\- Finally, we further unfreeze the MLP adapters and the LLM, and include audio understanding, ASR, and AST tasks, along with audio generation and text-only data. The audio encoder remains frozen.

The second SFT strategy is the single-stage consolidated SFT. This is inspired by recent studies (Team, 2024; Team et al., 2026; Tong et al., 2026) which state that it is helpful to include multimodal data in early training stages. In detail, we directly apply audio warmup to the pretrained base LLM, and then combine all SFT data (audio generation, audio understanding, and text) for a single SFT stage. $^{4}$

4 In both SFT strategies, we have applied an extra stage to remove speech prompting abilities for responsible model release.

In Table 3, we demonstrate the data blending ratios (upper) and key hyper-parameters (lower) at different SFT stages. The data blending ratios are shown in epochs for clarity.

Table 3: Data blending weights (upper) and key training hyper-parameters at different SFT stages.  
Data Blending Ratios (Epochs by Data Types)

<table><tr><td rowspan="2">Training Data Type</td><td colspan="4">Multi-stage SFT</td><td colspan="2">Single-stage SFT</td></tr><tr><td>Text</td><td>Audio Warmup</td><td>Audio Gen.</td><td>Audio Gen. + Audio Und.</td><td>Audio Warmup</td><td>Consolidated SFT</td></tr><tr><td>Text</td><td>1.6</td><td>0.5</td><td>0.5</td><td>1.5</td><td>0.5</td><td>2.0</td></tr><tr><td>ASR+AST</td><td>0.0</td><td>0.0</td><td>0.0</td><td>1.0</td><td>0.0</td><td>1.0</td></tr><tr><td>Audio understanding</td><td>0.0</td><td>2.0</td><td>0.0</td><td>2.0</td><td>2.0</td><td>2.0</td></tr><tr><td>Text-to-speech</td><td>0.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td><td>1.0</td></tr><tr><td>Text-to-audio</td><td>0.0</td><td>2.0</td><td>1.0</td><td>1.0</td><td>2.0</td><td>1.0</td></tr><tr><td>Text weights (%)</td><td>100</td><td>44</td><td>59</td><td>69</td><td>44</td><td>75</td></tr></table>

Training Hyper-parameters

<table><tr><td rowspan="2">Parameter</td><td colspan="4">Multi-stage SFT</td><td colspan="2">Single-stage SFT</td></tr><tr><td>Text</td><td>Audio Warmup</td><td>Audio Gen.</td><td>Audio Gen. + Audio Und.</td><td>Audio Warmup</td><td>Consolidated SFT</td></tr><tr><td>Global Batch Size</td><td>64</td><td>64</td><td>16</td><td>64</td><td>64</td><td>64</td></tr><tr><td>Maximum Learning Rate</td><td> $5 \times 10^{-5}$ </td><td> $2 \times 10^{-3}$ </td><td> $2 \times 10^{-5}$ </td><td> $2 \times 10^{-5}$ </td><td> $2 \times 10^{-3}$ </td><td> $2 \times 10^{-5}$ </td></tr><tr><td>Minimum Learning Rate</td><td> $5 \times 10^{-6}$ </td><td> $1 \times 10^{-5}$ </td><td> $1 \times 10^{-6}$ </td><td> $1 \times 10^{-6}$ </td><td> $1 \times 10^{-5}$ </td><td> $1 \times 10^{-6}$ </td></tr><tr><td>Learning Rate Warmup</td><td>200 steps</td><td>5%</td><td>5%</td><td>5%</td><td>5%</td><td>5%</td></tr><tr><td>Learning Rate Scheduler</td><td>cosine</td><td>cosine</td><td>cosine</td><td>cosine</td><td>cosine</td><td>cosine</td></tr><tr><td>AdamW  $\beta_1, \beta_2$ </td><td>0.9, 0.98</td><td>0.9, 0.999</td><td>0.9, 0.999</td><td>0.9, 0.999</td><td>0.9, 0.999</td><td>0.9, 0.999</td></tr><tr><td>Weight Decay</td><td>0.1</td><td>0.0</td><td>0.05</td><td>0.05</td><td>0.0</td><td>0.05</td></tr><tr><td>Trainable Modules</td><td>LLM</td><td>MLP Adapters + Audio Token Emb.</td><td>LLM</td><td>MLP Adapters + LLM</td><td>MLP Adapters + Audio Token Emb.</td><td>MLP Adapters + LLM</td></tr></table>

The comparison between the multi-stage and single-stage SFT is shown in Section 4.4.2. While the results of these two models are comparable overall, the most significant difference is that the single-stage SFT model has much worse quality on NIAH, indicating that the attention mechanism has gone through drastic changes during the consolidated SFT stage.

#### 4.4.2 Comparison between multi-stage and single-stage SFT

We compare the 30B-A3B checkpoints after multi-stage and single-stage SFT on representative benchmarks in Table 4. Overall, the two checkpoints achieve comparable performance, with the exception that the single-stage SFT checkpoint fails on long-context tasks (NIAH) almost completely. We hypothesize that this is because long text samples and long audio samples are too different and difficult for the base LLM to learn simultaneously, while the multi-stage SFT handles this by having good long-context text abilities first and maintaining this afterwards. Besides, we find the single-stage SFT checkpoint is slightly better on speech understanding and recognition tasks, but slightly worse on audio generation. Nevertheless, none of the rest of the results indicate a clear gap between these two checkpoints.

By simply adding the epochs across training stages, we find the multi-stage SFT requires more training budget than the consolidated single-stage SFT. In summary, while the single-stage SFT can achieve similar results at lower total training budget, we favor the multi-stage SFT strategy due to the following reasons: (i) the single-stage SFT breaks the long-context attention mechanism, (ii) the multi-stage SFT is easy to tune (stage-by-stage), while the single-SFT is much harder to stabilize (see Appendix C.2 for analysis).

#### 4.4.3 Cascade RL and Multi-Domain On-policy Distillation

We therefore select the multi-stage SFT checkpoint as our Audex SFT checkpoint, and proceed with RL training (see Figure 3 (lower)). In this work, we only do text-only RL. The RL stage is very similar to Nemotron-Cascade 2 (Yang et al., 2026): we begin with Instruction-Following RL, then Multi-domain RL, Multi-domain On-policy Distillation (MOPD), Reinforcement Learning from Human Feedback (RLHF), and finish with Long-context RL. Interestingly, the audio and speech-related tasks show marginal or no regression after text-only RL, while the model significantly improves on text tasks. The underlying reason is well explained in Section 4.1.1 of Nemotron-Cascade (Wang et al., 2025a), Why Cascade RL for LLMs Is Resistant to Catastrophic Forgetting. This sheds light on a promising direction for further improving audio and speech-related tasks through audio-text RL, without causing regression on text benchmarks. We will pursue it as future work. The final checkpoint is our Audex-30B-A3B model. $^{5}$

5 We only apply RL to the 30B-A3B model. The 2B model is the multi-stage SFT checkpoint.

Table 4: Multi-Stage vs. Single-Stage SFT for Audex-30B-A3B SFT. We mark tool-integrated reasoning results with ◇ for math and code reasoning.

<table><tr><td>Benchmark</td><td>Multi-Stage SFT</td><td>Single-Stage Consolidated SFT</td></tr><tr><td colspan="3">Reasoning</td></tr><tr><td>AIME 2025</td><td>91.7|96.3◇</td><td>90.5|97.2◇</td></tr><tr><td>HMMT Feb25</td><td>92.2|91.4◇</td><td>87.1|93.1◇</td></tr><tr><td>LiveCodeBench v6</td><td>82.3|85.3◇</td><td>80.1|83.6◇</td></tr><tr><td colspan="3">Knowledge</td></tr><tr><td>MMLU-Redux</td><td>86.3</td><td>86.8</td></tr><tr><td>MMLU-Pro</td><td>77.5</td><td>78.4</td></tr><tr><td>GPQA-Diamond</td><td>73.8</td><td>72.2</td></tr><tr><td colspan="3">Alignment</td></tr><tr><td>ArenaHard v2</td><td>59.4</td><td>61.4</td></tr><tr><td>IFBench (prompt)</td><td>52.4</td><td>52.4</td></tr><tr><td colspan="3">Long Context</td></tr><tr><td>AA-LCR</td><td>27.0</td><td>29.8</td></tr><tr><td>NIAH (256K|1M)</td><td>99.3|86.8</td><td>6.0|0.0</td></tr><tr><td colspan="3">Agentic</td></tr><tr><td>τ2-Bench</td><td>52.4</td><td>52.4</td></tr><tr><td colspan="3">Audio Understanding</td></tr><tr><td>MMAU</td><td>75.5</td><td>75.4</td></tr><tr><td>MMAR</td><td>62.7</td><td>62.5</td></tr><tr><td>MMSU</td><td>63.3</td><td>63.5</td></tr><tr><td>Audio Entailment2</td><td>95.3</td><td>94.9</td></tr><tr><td>CMM Hallucination</td><td>87.1</td><td>83.8</td></tr><tr><td colspan="3">Speech Recognition (WER↓)</td></tr><tr><td>LibriSpeech (clean|other)</td><td>1.33|2.99</td><td>1.32|2.98</td></tr><tr><td>LibriSpeech (noisy)</td><td>2.75</td><td>2.71</td></tr><tr><td>Fleurs-Multilingual7</td><td>5.07</td><td>4.79</td></tr><tr><td colspan="3">Speech Translation (BLEU|COMET)</td></tr><tr><td>Fleurs (xx→en)7</td><td>34.1|86.9</td><td>34.4|87.0</td></tr><tr><td colspan="3">Text-to-Speech (WER↓)</td></tr><tr><td>Seed-TTS-Eval (en)</td><td>1.76</td><td>1.75</td></tr><tr><td colspan="3">Audio Generation (OpenL3 Fréchet Distance ↓)</td></tr><tr><td>AudioCaps</td><td>60.9</td><td>69.4</td></tr><tr><td>SongDescriber</td><td>58.1</td><td>64.4</td></tr><tr><td colspan="3">Speech-to-Speech</td></tr><tr><td>BigBenchAudio</td><td>88.0</td><td>84.6</td></tr></table>

### 4.5 Infrastructure

## Training: Megatron Core

We use Megatron framework (Shoeybi et al., 2019) $^{6}$ with Transformer Engine $^{7}$ to train Audex. We use 4-way tensor parallelism (TP), 32-way expert parallelism (EP), 8-way context parallelism (CP), and sequence parallelism (SP) to scale the model training using 262, 144 context length. We train Audex using 512 NVIDIA H100 GPUs with BF16 precision and the AdamW optimizer, with gradient clipping set to 1.0.

6 https://github.com/NVIDIA/Megatron-LM

7 https://github.com/NVIDIA/TransformerEngine

## Data Loading: Megatron Energon

We use Megatron-Energon $^{8}$ multimodal dataloader and an online sequence packing using a balanced greedy knapsack algorithm, same as in Nemotron 3 Nano Omni (Deshmukh et al., 2026a). We use 8,192 packing buffer size and num\_workers=4 per data-parallel (DP) rank. To minimize training overhead from an audio codec encoder forward pass to extract target tokens, we use pretokenized audio samples for TTS and TTA data under the base64 format.

8 https://github.com/NVIDIA/Megatron-Energon

## Classifier-Free Guidance (CFG)

For CFG training, we pre-select unconditional generation samples with their text replaced by $\emptyset$ (padding tokens with a randomized length) and blend them together with the original dataset. At inference time, we support CFG sampling in vLLM by submitting each generation as a paired conditional/unconditional sample in the same decoding batch. A custom logits processor tracks the pairs, combines their next-token logits using (3), and feeds them back into sampling. The pairs are kept token-synchronized after each sampling step.

## 5 Detailed Results and Analysis

In this section, we present the main results of Audex-30B-A3B and Audex-2B. Section 5.1 includes the text benchmark results. Section 5.2 includes the text-to-speech and text-to-audio benchmark results. Section 5.3 includes the ASR, AST, and audio understanding results. Section 5.4 includes the speech interaction benchmark results. The details on benchmarks and evaluation setups are in Appendix A. The detailed results across SFT and RL training stages are presented in Appendix B. Extra ablation studies are presented in Appendix C.

### 5.1 Results on Text Benchmarks

We report the text benchmark results for Audex-30B-A3B, Audex-2B and other state-of-the-art baseline models in Table 5. The detailed evaluation setups for text benchmarks are described in Appendix A.1 – A.5. For the baseline models, we use numbers from the official report when available; otherwise, we evaluate them using the recommended settings, as indicated by $\dagger$.

Audex-30B-A3B achieves best-in-class results, substantially outperforming leading open and proprietary models of comparable size on reasoning and alignment benchmarks. It also achieves comparable performance on knowledge, long-context, and agentic benchmarks, with results that are sometimes higher and sometimes lower than the strongest baselines.

### 5.2 Results on Speech and Audio Generation

## Text-to-Speech Results

The TTS evaluation results on Seed-TTS-Eval (English subset) are shown in Table 6. The prompting word-error-rate (WER) and speaker similarity (SIM) are measured with the Audex-SFT checkpoint, as the prompting function is erased and we only keep fixed-voice TTS afterwards. Results show that Audex achieves a very low WER, despite that the SIM is lower, which is possibly because our codec choice and training recipes do not optimize for this.

## Text-to-Audio Results

The TTA evaluation results on AudioCaps (Kim et al., 2019) and SongDescriber (Manco et al., 2023) are shown in Table 7. We measure $FD_{openl3}$, the Fréchet Distance using the OpenL3 (Arandjelovic and Zisserman, 2017; Cramer et al., 2019) feature space as suggested by Evans et al. (2024). $FD_{openl3}$ measures the overall distributional distance between generated audio and the test set and is the lower the better. We use the enhancement VAE as described in Section 3.3, and use the best inference hyper-parameters as shown in Figure 4.

Table 5: Results on text benchmarks. We mark tool-integrated reasoning results with ◇ for math and code reasoning.

<table><tr><td>Benchmark</td><td>Step-Audio R1.1 33B</td><td>Voxtral Small-24B 2507</td><td>MiMo-Audio 7B</td><td>Qwen3-Omni 30B-A3B Thinking</td><td>Qwen3.5-Omni Flash 35B-A3B</td><td>Audex 30B-A3B</td><td>Audex 2B</td></tr><tr><td>Context Length</td><td>64K</td><td>128K</td><td>8K</td><td>64K</td><td>256K</td><td>1M</td><td>128K</td></tr><tr><td colspan="8">Reasoning</td></tr><tr><td>AIME 2025</td><td> $44.8^‡$ </td><td>-</td><td>-</td><td>73.7</td><td>-</td><td>91.2|98.3◇</td><td>68.9|68.3◇</td></tr><tr><td>AIME 2026</td><td> $57.8^‡$ </td><td>-</td><td>-</td><td>-</td><td>-</td><td>89.4|96.6◇</td><td>-</td></tr><tr><td>HMMT Feb25</td><td> $27.0^‡$ </td><td>-</td><td>-</td><td> $60.4^‡$ </td><td>59.0</td><td>92.2|93.8◇</td><td>68.5|67.3◇</td></tr><tr><td>IMO AnswerBench</td><td>-</td><td>-</td><td>-</td><td> $59.9^‡$ </td><td>51.5</td><td>81.1</td><td>-</td></tr><tr><td>LiveCodeBench v6</td><td> $22.9^‡$ </td><td> $22.9^‡$ </td><td>-</td><td> $59.2^‡$ </td><td>56.6</td><td>85.3|86.2◇</td><td>64.5|72.7◇</td></tr><tr><td>SciCode</td><td>-</td><td>-</td><td>-</td><td>30.6</td><td>25.5</td><td>35.2</td><td>-</td></tr><tr><td colspan="8">Knowledge</td></tr><tr><td>MMLU-Redux</td><td> $86.6^‡$ </td><td> $74.5^‡$ </td><td> $73.8^‡$ </td><td>88.8</td><td>90.0</td><td>86.4</td><td>70.2</td></tr><tr><td>MMLU-Pro</td><td> $75.3^‡$ </td><td> $60.5^‡$ </td><td> $55.3^‡$ </td><td> $80.4^‡$ </td><td>79.9</td><td>78.9</td><td>57.0</td></tr><tr><td>GPQA-Diamond</td><td> $60.7^‡$ </td><td> $37.9^‡$ </td><td> $13.8^‡$ </td><td>73.1</td><td>76.4</td><td>74.9</td><td>47.2</td></tr><tr><td colspan="8">Alignment</td></tr><tr><td>ArenaHard v2</td><td> $44.3^‡$ </td><td> $5.0^‡$ </td><td> $18.7^‡$ </td><td>55.1</td><td>-</td><td>81.6</td><td>11.9</td></tr><tr><td>IFBench (prompt)</td><td> $32.2^‡$ </td><td> $25.2^‡$ </td><td> $24.4^‡$ </td><td> $52.4^‡$ </td><td>38.4</td><td>77.8</td><td>42.6</td></tr><tr><td colspan="8">Long Context</td></tr><tr><td>AA-LCR</td><td>-</td><td>-</td><td>-</td><td> $11.0^‡$ </td><td>46.0</td><td>39.3</td><td>17.4</td></tr><tr><td>LongBench v2</td><td>-</td><td>-</td><td>-</td><td> $27.2^‡$ </td><td>46.4</td><td>41.3</td><td>-</td></tr><tr><td>NIAH (256K|1M)</td><td>-</td><td>-</td><td>-</td><td> $0.0|0.0^‡$ </td><td>-</td><td>99.4|83.4</td><td>-</td></tr><tr><td colspan="8">Agentic</td></tr><tr><td> $τ^2$ -Bench</td><td>-</td><td>-</td><td>-</td><td>45.4</td><td>78.0</td><td>57.2</td><td>41.7</td></tr><tr><td>Terminal Bench 2.0</td><td>-</td><td>-</td><td>-</td><td> $1.1^‡$ </td><td>-</td><td>19.1</td><td>-</td></tr><tr><td>SWE Verified</td><td>-</td><td>-</td><td>-</td><td> $23.4^‡$ </td><td>-</td><td>48.2</td><td>-</td></tr></table>

Table 6: TTS results on Seed-TTS-Eval (English). We measure both prompting and fixed-voice TTS.

<table><tr><td>Models</td><td>WER (prompting) ↓</td><td>SIM</td><td>WER (fixed voice) ↓</td></tr><tr><td>Seed-TTS</td><td>2.25</td><td>76.2</td><td>-</td></tr><tr><td>Step-Audio-TTS-3B</td><td>2.31</td><td>66.0</td><td>-</td></tr><tr><td>E2 TTS</td><td>2.19</td><td>71.0</td><td>-</td></tr><tr><td>F5 TTS</td><td>1.83</td><td>64.7</td><td>-</td></tr><tr><td>Qwen2.5-Omni-7B</td><td>2.33</td><td>64.1</td><td>-</td></tr><tr><td>Qwen3-Omni-30B-A3B-Instruct</td><td>-</td><td>-</td><td>1.39</td></tr><tr><td>MiMo-Audio</td><td>-</td><td>-</td><td>5.37</td></tr><tr><td>Audex 30B-A3B</td><td>2.07</td><td>45.3</td><td>1.70</td></tr><tr><td>Audex 2B</td><td>-</td><td>-</td><td>2.04</td></tr></table>

Audex 30B-A3B, as a versatile audio language model, matches strong diffusion and autoregressive task-specific baselines. Notably, the Audex 30B-A3B SFT checkpoint achieves 60.9 on AudioCaps and 58.1 on SongDescriber (see Appendix B), which are the state-of-the-art results among models trained on public data. After our text RL, we find there is marginal drop of the scores (+6.0/4.6, respectively), which is negligible for FD $_{openl3}$. In addition, the Audex 2B model also achieves strong results on these two benchmarks.

Most diffusion and autoregressive baselines are conditioned on semantic text embedding via cross-attentions. These could make the model easier to understand the semantics and therefore easier to learn TTA. In contrast, our Audex directly places the raw text tokens in the user turn similar to a chat format, and generates raw audio tokens. With proper scaling and CFG training (which was first discovered in our previous work, UALM (Tian et al., 2026)), we unify TTA with the LLM's next-token-prediction paradigm, and enable future directions such as fine-grained controllable generation and reasoning across modalities.

Compared to the task-specific baselines that can generate long and consistent outputs, we find Audex works the best for a fixed 10-second duration. We tried training on variable lengths in early experiments but found that makes training less stable and outputs to be more random (both in terms of duration and contents). This is possibly because most of the training data are fixed to be 10 seconds. We aim to solve the duration and consistency issues with further high-quality data curation, filtering, scaling, and RL.

Table 7: TTA Results on AudioCaps and SongDescriber Using $FD_{openl3}$ (↓). For both test sets, the models are evaluated on 10-second segments of the full test set. The model type indicates whether the model is a diffusion model, an autoregressive model, or an actual autoregressive LLM with strong text abilities. The text prompt conditioning column displays how the TTA model is conditioned on the input text prompt. ♠: uses non-public, licensed training corpora.

<table><tr><td>Models</td><td>Model Type</td><td>Text Prompt Conditioning</td><td>AudioCaps</td><td>SongDescriber</td></tr><tr><td>AudioLDM2 Large</td><td>Diffusion</td><td>Flan-T5 embeddings</td><td>121.6</td><td>331.7</td></tr><tr><td>Stable Audio Open</td><td>Diffusion</td><td>T5/Flan-T5 embeddings</td><td>100.9</td><td>138.6</td></tr><tr><td>ETTA</td><td>Diffusion</td><td>T5 embeddings</td><td>80.1</td><td>95.7</td></tr><tr><td>Tango2</td><td>Diffusion</td><td>Flan-T5 embeddings</td><td>108.4</td><td>-</td></tr><tr><td>TangoFlux</td><td>Diffusion</td><td>Flan-T5 embeddings</td><td>103.0</td><td>235.6</td></tr><tr><td>MusicGen-Stereo-L♠</td><td>Autoregressive</td><td>T5 embeddings</td><td>-</td><td>228.9</td></tr><tr><td>Magenta RealTime♠</td><td>Autoregressive</td><td>MusicCoCa embeddings</td><td>-</td><td>40.5</td></tr><tr><td>UALM-Gen</td><td>Autoregressive</td><td>BPE Tokens</td><td>75.1</td><td>74.4</td></tr><tr><td>UALM</td><td>LLM</td><td>BPE Tokens</td><td>65.9</td><td>83.7</td></tr><tr><td>Audex 30B-A3B</td><td>LLM</td><td>BPE Tokens</td><td>66.9</td><td>62.7</td></tr><tr><td>Audex 2B</td><td>LLM</td><td>BPE Tokens</td><td>79.3</td><td>78.4</td></tr></table>

![](images/6a0f197aebfd0fc3e773920e0a07b1d92db1dc737e809ff963ccd5ec3446909f.webp)  
(a) $FD_{openl3}$ (↓) vs CFG value λ on TTA benchmarkrs.

![](images/48643d13a909640e97897a2667067a02067a857d6219279b6f6b5aaedc7c0b1a.webp)  
(b) WER ( $\downarrow$ ) vs CFG value $\lambda$ on the Seed-TTS-Eval benchmark.  
Figure 4: The Effect of CFG Value $\lambda$ on TTA and TTS. CFG is required to achieve good TTA quality, and the optimal range is $\lambda \in [3, 5]$. CFG is not necessary for good TTS quality, although using $\lambda \approx 1.5$ may lead to slightly better WER than not using CFG while doubling the inference budget.

## Inference Hyper-parameters for Speech and Audio Generation

The inference hyper-parameters for TTS and TTA are very unique and different from the typical values in text reasoning. In Figure 4, we study how the CFG value $\lambda$ in (3) affects generation quality. $^{9}$ We find for TTA, $\lambda \in [3, 5]$ leads to the best overall quality, and therefore select $\lambda = 3$ in our experiments. For TTS, $\lambda \approx 1.5$ leads to the best WER, and therefore select $\lambda = 1.5$ in our experiments. Large $\lambda$ values lead to worse quality as expected. However, small $\lambda$ values affect TTA more significantly than TTS – even without CFG, the TTS WER is low, indicating that Audex can be used in TTS applications without sacrificing inference speed for quality.

9 $\lambda = 1$ means no CFG.

We follow UALM and use Top-k sampling. In Appendix C.3, we study the best temperature and Top-k value. We find the best Top-k value is 80, and the best temperature is 1.0 for TTA and 0.1 for TTS. This suggests that TTA requires more randomness at inference time, while TTS does not require much randomness.

Table 8: WER (↓) Evaluation Results on OpenASR Leaderboard (English).

<table><tr><td>Models</td><td>LS-clean</td><td>LS-other</td><td>AMI</td><td>Earnings22</td><td>GigaSpeech</td><td>SPGI Speech</td><td>TED-LIUM</td><td>VoxPopuli</td><td>Average</td></tr><tr><td>Whisper-large-v3</td><td>2.01</td><td>3.91</td><td>15.95</td><td>11.29</td><td>10.02</td><td>2.94</td><td>3.86</td><td>9.54</td><td>7.44</td></tr><tr><td>Canary-1B-v2</td><td>2.18</td><td>3.56</td><td>16.01</td><td>11.79</td><td>10.82</td><td>2.28</td><td>4.29</td><td>6.25</td><td>7.15</td></tr><tr><td>Parakeet-TDT-0.6B-v3</td><td>1.92</td><td>3.59</td><td>11.39</td><td>11.19</td><td>9.57</td><td>3.98</td><td>2.80</td><td>6.09</td><td>6.32</td></tr><tr><td>Canary Qwen 2.5B</td><td>1.61</td><td>3.10</td><td>10.19</td><td>10.45</td><td>9.43</td><td>1.90</td><td>2.71</td><td>5.66</td><td>5.63</td></tr><tr><td>Step-Audio-R1.1 33B</td><td>1.66</td><td>3.28</td><td>22.36</td><td>11.54</td><td>9.97</td><td>3.80</td><td>3.03</td><td>7.60</td><td>7.91</td></tr><tr><td>Qwen3-Omni-30B-A3B-Instruct</td><td>1.28</td><td>2.52</td><td>11.44</td><td>10.47</td><td>8.79</td><td>2.44</td><td>2.78</td><td>6.07</td><td>5.72</td></tr><tr><td>Qwen3-Omni-30B-A3B-Thinking</td><td>1.77</td><td>3.70</td><td>25.19</td><td>10.51</td><td>9.49</td><td>3.47</td><td>2.38</td><td>7.52</td><td>8.00</td></tr><tr><td>Qwen3.5-Omni Flash</td><td>1.30</td><td>2.43</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Kimi-Audio-Instruct</td><td>1.28</td><td>2.42</td><td>18.19</td><td>12.25</td><td>10.25</td><td>3.53</td><td>2.90</td><td>8.06</td><td>6.62</td></tr><tr><td>Voxel-Small-24B-2507</td><td>1.59</td><td>3.26</td><td>15.27</td><td>10.50</td><td>9.81</td><td>2.02</td><td>3.52</td><td>6.96</td><td>6.62</td></tr><tr><td>MiMo-Audio</td><td>3.50</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Audex 30B-A3B</td><td>1.34</td><td>3.06</td><td>17.24</td><td>11.92</td><td>9.90</td><td>1.76</td><td>3.50</td><td>5.83</td><td>6.82</td></tr><tr><td>Audex 2B</td><td>1.63</td><td>3.77</td><td>17.10</td><td>11.95</td><td>10.86</td><td>2.00</td><td>3.64</td><td>6.17</td><td>7.14</td></tr></table>

Table 9: WER ( $\downarrow$ ) Evaluation Results on Noisy Librispeech ASR at different noise levels.

<table><tr><td>Models</td><td>-5dB</td><td>0dB</td><td>5dB</td><td>10dB</td><td>25dB</td><td>50dB</td><td>100dB</td><td>Average</td></tr><tr><td>Whisper-large-v3</td><td>9.30</td><td>4.24</td><td>2.72</td><td>2.27</td><td>2.15</td><td>1.98</td><td>1.97</td><td>3.52</td></tr><tr><td>Canary-1B-v2</td><td>19.38</td><td>5.08</td><td>2.80</td><td>2.29</td><td>2.01</td><td>2.16</td><td>2.18</td><td>5.13</td></tr><tr><td>Parakeet-TDT-0.6B-v3</td><td>12.21</td><td>4.82</td><td>2.62</td><td>2.15</td><td>1.96</td><td>1.92</td><td>1.92</td><td>3.94</td></tr><tr><td>Canary Qwen 2.5B</td><td>11.06</td><td>4.73</td><td>2.50</td><td>2.91</td><td>1.64</td><td>1.61</td><td>1.61</td><td>3.58</td></tr><tr><td>Step-Audio-R1.1 33B</td><td>9.74</td><td>4.05</td><td>2.74</td><td>3.55</td><td>1.72</td><td>1.69</td><td>1.61</td><td>3.59</td></tr><tr><td>Qwen3-Omni-30B-A3B-Instruct</td><td>7.43</td><td>2.75</td><td>1.74</td><td>1.49</td><td>1.34</td><td>1.28</td><td>1.26</td><td>2.47</td></tr><tr><td>Qwen3-Omni-30B-A3B-Thinking</td><td>8.63</td><td>3.66</td><td>2.29</td><td>1.95</td><td>1.72</td><td>1.69</td><td>1.64</td><td>3.08</td></tr><tr><td>Kimi-Audio-Instruct</td><td>9.81</td><td>3.86</td><td>2.06</td><td>1.60</td><td>1.47</td><td>1.35</td><td>1.33</td><td>3.07</td></tr><tr><td>Voxtral-Small-24B-2507</td><td>8.39</td><td>3.68</td><td>2.20</td><td>1.87</td><td>1.61</td><td>1.58</td><td>1.59</td><td>2.99</td></tr><tr><td>Audex 30B-A3B</td><td>9.37</td><td>3.26</td><td>2.01</td><td>1.67</td><td>1.41</td><td>1.37</td><td>1.34</td><td>2.92</td></tr><tr><td>Audex 2B</td><td>10.60</td><td>4.02</td><td>2.41</td><td>1.97</td><td>1.66</td><td>1.60</td><td>1.63</td><td>3.41</td></tr></table>

### 5.3 Results on Audio Understanding, ASR, and AST

In this section, we evaluate Audex on audio understanding, ASR, and AST tasks. All of these are formatted in the audio question-answering template. For audio understanding tasks, the user question is defined in the specific benchmark, and we use a top-p of 0.9 and temperature of 0.7. For ASR and AST tasks, we use fixed prompts in the user turn, and use greedy sampling.

## English ASR Results

The evaluation results on OpenASR leaderboard (Srivastav et al., 2025) $^{10}$ are shown in Table 8. The results on noisy LibriSpeech ASR evaluation following (Sekoyan et al., 2025) are shown in Table 9. For both benchmarks, we report word error rate (WER) represented in percentage (the lower the better). Results show that Audex matches strong audio-language model baselines and outperforms several strong ASR-specific baselines, especially in the noisy ASR setting. The gap between our 30B-A3B and 2B models is not huge, as the audio encoder perceives most of the information needed for transcribing.

10 https://huggingface.co/spaces/hf-audio/open_asr_leaderboard

## Multi-Lingual ASR and AST Results

We evaluate multi-lingual ASR and AST using the Fleurs benchmark (Conneau et al., 2023), and evaluate on seven languages: DE (German), ES (Spanish), FR (French), IT (Italian), PT (Portuguese), RU (Russian), KO (Korean). We report the WER for multi-lingual ASR in Table 10, and BLEU (Papineni et al., 2002) and COMET (Rei et al., 2020) scores for AST (the higher the better) in Table 11. Results show that Audex also has strong multi-lingual ASR and AST abilities that are comparable to several state-of-the-art speech LLMs. $^{11}$

11 We report the average of these seven (noted as Fleurs-Multilingual7 and Fleurs (xx→en)7) in Table 1.

## Audio Understanding Results

We evaluate audio understanding quality with the following benchmarks:

Table 10: WER (↓) Evaluation Results on Fleurs Multilingual ASR.

<table><tr><td>Models</td><td>DE</td><td>ES</td><td>FR</td><td>IT</td><td>PT</td><td>RU</td><td>KO</td><td>Average</td></tr><tr><td>Whisper-large-v3</td><td>3.28</td><td>2.33</td><td>4.99</td><td>2.41</td><td>3.50</td><td>3.64</td><td>7.09</td><td>3.89</td></tr><tr><td>Seamless-m4t-v2-large</td><td>5.29</td><td>3.99</td><td>6.37</td><td>3.52</td><td>6.94</td><td>6.51</td><td>14.76</td><td>6.77</td></tr><tr><td>Canary-1B-v2</td><td>3.47</td><td>2.63</td><td>4.41</td><td>2.35</td><td>4.19</td><td>5.92</td><td>-</td><td>-</td></tr><tr><td>Parakeet-TDT-0.6B-v3</td><td>4.27</td><td>3.28</td><td>4.70</td><td>2.44</td><td>4.54</td><td>4.93</td><td>-</td><td>-</td></tr><tr><td>Step-Audio-R1.1 33B</td><td>5.49</td><td>3.74</td><td>6.72</td><td>3.25</td><td>5.36</td><td>9.84</td><td>11.75</td><td>6.59</td></tr><tr><td>Voxtral-Small-24B-2507</td><td>2.58</td><td>2.77</td><td>3.54</td><td>2.16</td><td>3.71</td><td>6.29</td><td>17.10</td><td>5.45</td></tr><tr><td>Qwen3-Omni-30B-A3B-Instruct</td><td>2.47</td><td>2.34</td><td>3.35</td><td>1.55</td><td>3.07</td><td>3.15</td><td>19.85</td><td>5.11</td></tr><tr><td>Qwen3-Omni-30B-A3B-Thinking</td><td>3.40</td><td>2.71</td><td>4.46</td><td>2.52</td><td>3.73</td><td>5.81</td><td>7.29</td><td>4.27</td></tr><tr><td>Audex 30B-A3B</td><td>4.33</td><td>2.85</td><td>5.79</td><td>3.27</td><td>4.35</td><td>5.45</td><td>9.71</td><td>5.11</td></tr><tr><td>Audex 2B</td><td>5.98</td><td>3.71</td><td>6.89</td><td>4.22</td><td>4.93</td><td>8.74</td><td>10.22</td><td>6.38</td></tr></table>

Table 11: Evaluation Results on Fleurs AST (xx→en) Using BLEU|COMET (↑).

<table><tr><td>Models</td><td>DE</td><td>ES</td><td>FR</td><td>IT</td><td>PT</td><td>RU</td><td>KO</td><td>Average</td></tr><tr><td>Whisper-large-v3</td><td>33.6|84.8</td><td>22.5|83.5</td><td>31.1|84.4</td><td>23.0|84.0</td><td>36.8|85.8</td><td>26.5|83.3</td><td>19.2|81.7</td><td>27.5|83.9</td></tr><tr><td>Seamless-m4t-v2-large</td><td>36.8|86.0</td><td>25.7|84.2</td><td>33.9|85.2</td><td>26.8|85.0</td><td>37.4|85.0</td><td>30.2|83.9</td><td>22.8|83.5</td><td>30.5|84.7</td></tr><tr><td>Canary-1B-v2</td><td>35.2|85.4</td><td>25.2|83.3</td><td>33.7|85.2</td><td>25.1|84.2</td><td>38.6|85.4</td><td>27.0|81.6</td><td>-</td><td>-</td></tr><tr><td>Step-Audio-R1.1 33B</td><td>38.0|88.2</td><td>26.8|86.4</td><td>36.2|87.3</td><td>26.7|86.7</td><td>41.7|87.7</td><td>30.2|85.1</td><td>26.4|86.8</td><td>32.3|86.9</td></tr><tr><td>Voxtral-Small-24B-2507</td><td>43.9|89.0</td><td>34.8|87.5</td><td>42.6|88.6</td><td>35.2|88.0</td><td>48.7|89.2</td><td>37.2|86.6</td><td>26.6|85.7</td><td>41.0|88.5</td></tr><tr><td>Qwen3-Omni-30B-A3B-Instruct</td><td>41.5|88.5</td><td>28.6|86.7</td><td>38.1|87.9</td><td>28.6|87.0</td><td>43.3|88.3</td><td>32.4|86.0</td><td>28.1|87.6</td><td>34.4|87.4</td></tr><tr><td>Qwen3-Omni-30B-A3B-Thinking</td><td>40.7|88.7</td><td>28.0|86.6</td><td>37.6|88.3</td><td>28.2|87.0</td><td>42.7|88.5</td><td>32.3|86.1</td><td>27.6|87.9</td><td>33.9|87.6</td></tr><tr><td>Audex 30B-A3B</td><td>40.0|88.0</td><td>28.5|86.1</td><td>38.0|87.1</td><td>29.0|86.8</td><td>43.4|88.0</td><td>32.8|85.3</td><td>26.3|86.9</td><td>34.0|86.9</td></tr><tr><td>Audex 2B</td><td>37.3|86.8</td><td>35.2|85.8</td><td>26.0|85.6</td><td>26.5|85.3</td><td>41.3|87.0</td><td>29.4|83.5</td><td>23.4|85.5</td><td>31.2|85.7</td></tr></table>

Table 12: Audio Understanding Evaluation Results.

<table><tr><td rowspan="2">Models</td><td rowspan="2">mini</td><td rowspan="2">sound</td><td rowspan="2">MMAU music</td><td rowspan="2">speech</td><td rowspan="2">avg</td><td rowspan="2">MMAR</td><td rowspan="2">MMSU</td><td colspan="2">Audio Entailment</td><td rowspan="2">CMM</td></tr><tr><td>Clotho v2</td><td>AudioCaps</td></tr><tr><td>Audio-Flamingo-3</td><td>74.3</td><td>75.3</td><td>74.6</td><td>69.6</td><td>73.2</td><td>60.1</td><td>62.3</td><td>93.3</td><td>95.0</td><td>86.5</td></tr><tr><td>Step-Audio-R1.1 33B</td><td>76.8</td><td>76.4</td><td>68.9</td><td>75.6</td><td>73.6</td><td>69.8</td><td>74.1</td><td>59.3</td><td>63.7</td><td>83.3</td></tr><tr><td>Kimi-Audio-Instruct</td><td>68.2</td><td>70.7</td><td>65.9</td><td>56.6</td><td>64.4</td><td>57.4</td><td>59.3</td><td>62.4</td><td>65.3</td><td>67.0</td></tr><tr><td>Voxtral-Small-24B-2507</td><td>60.2</td><td>54.3</td><td>51.1</td><td>66.7</td><td>57.4</td><td>32.8</td><td>56.6</td><td>55.1</td><td>57.2</td><td>72.4</td></tr><tr><td>MiMo-Audio</td><td>74.7</td><td>77.2</td><td>69.7</td><td>70.8</td><td>72.6</td><td>63.6</td><td>62.9</td><td>71.7</td><td>78.5</td><td>82.3</td></tr><tr><td>Qwen3-Omni-30B-A3B-Instruct</td><td>-</td><td>-</td><td>-</td><td>-</td><td>77.5</td><td>67.9</td><td>69.0</td><td>66.8</td><td>68.8</td><td>90.4</td></tr><tr><td>Qwen3-Omni-30B-A3B-Thinking</td><td>-</td><td>-</td><td>-</td><td>-</td><td>75.4</td><td>66.4</td><td>70.2</td><td>60.4</td><td>62.8</td><td>85.0</td></tr><tr><td>Audex 30B-A3B</td><td>76.5</td><td>81.5</td><td>77.5</td><td>67.9</td><td>75.6</td><td>63.2</td><td>63.4</td><td>94.4</td><td>95.6</td><td>90.3</td></tr><tr><td>Audex 2B</td><td>72.1</td><td>75.1</td><td>72.3</td><td>61.8</td><td>69.7</td><td>56.8</td><td>57.6</td><td>93.2</td><td>92.9</td><td>75.9</td></tr></table>

\- MMAU (v05.15.25) (Sakshi et al., 2024), MMAR (Ma et al., 2025), and MMSU (Wang et al., 2025b) for general sound, speech, and music understanding. These test samples are all multiple choice questions.

\- Audio Entailment (Deshmukh et al., 2024) on Clotho v2 and AudioCaps for deductive reasoning. $^{12}$ These benchmarks contain closed-ended questions and require outputs to be within {yes, no, maybe}.

12 We report the average of these two (noted as Audio Entailment2) in Table 1.

\- CMM (Leng et al., 2026) for hallucination detection. This benchmark also contains closed-ended questions with a focus on sound event existence, and requires outputs to be within {yes, no}.

The results are shown in Table 12. Audex matches strong baselines on MMAU, but has some gap on MMAR and MMSU compared to the state-of-the-art audio LLMs. Audex demonstrates strong results on audio entailment and CMM hallucination, which indicate better trustworthiness.

### 5.4 Results on Speech Interaction

We evaluate speech interaction (speech-to-text and speech-to-speech) results via a cascaded system (ASR + text reasoning + potential TTS), but different from most cascaded systems, we use the same Audex model with suitable inference setups for all of these three steps. The results on BigBenchAudio are shown in Table 13.

Audex 30B-A3B achieves a score of 90, which is very competitive on the benchmark. Audex 2B also outperforms several strong baselines that are 7B or larger. The results on VoiceBench are shown in Table 14. Audex is competitive especially on instruction following, reasoning, multiple choice QA, and safety.

Table 13: Evaluation Results on BigBenchAudio.

<table><tr><td>Models</td><td>Accuracies</td></tr><tr><td>Fun-Realtime-Audiochat</td><td>97.6</td></tr><tr><td>Step-Audio R1.1 Realtime</td><td>97.6</td></tr><tr><td>Gemini 3.1 Flash Live Preview - High</td><td>96.6</td></tr><tr><td>Grok Voice Agent</td><td>93.3</td></tr><tr><td>Gemini 2.5 Flash Native Audio Dialog Thinking</td><td>90.7</td></tr><tr><td>Nova 2.0 Sonic (Mar 2026)</td><td>88.1</td></tr><tr><td>GPT Realtime</td><td>83.3</td></tr><tr><td>GPT-Realtime-1.5</td><td>81.4</td></tr><tr><td>Qwen3.5 Omni Plus Realtime</td><td>73.0</td></tr><tr><td>Gemini 3.1 Flash Live Preview - Minimal</td><td>71.3</td></tr><tr><td>GPT-4o mini Realtime (Dec 2024)</td><td>68.9</td></tr><tr><td>Gemini 2.5 Flash Native Audio Dialog</td><td>68.6</td></tr><tr><td>GPT Realtime Mini (Oct 2025)</td><td>63.6</td></tr><tr><td>MiMo-Audio</td><td>60.2</td></tr><tr><td>Qwen3.5 Omni Flash Realtime</td><td>59.0</td></tr><tr><td>Qwen3 Omni Flash</td><td>58.7</td></tr><tr><td>Qwen3 Omni Realtime</td><td>56.8</td></tr><tr><td>GPT-4o audio chatcompletions</td><td>54.3</td></tr><tr><td>Kimi-Audio-Instruct</td><td>51.0</td></tr><tr><td>Nemotron VoiceChat</td><td>38.8</td></tr><tr><td>Freeze-Omni</td><td>33.4</td></tr><tr><td>PersonaPlex</td><td>19.1</td></tr><tr><td>FLM-Audio</td><td>16.0</td></tr><tr><td>Moshi</td><td>4.4</td></tr><tr><td>Audex 30B-A3B</td><td>90.0</td></tr><tr><td>Audex 2B</td><td>64.3</td></tr></table>

Table 14: Evaluation Results on VoiceBench.

<table><tr><td>Models</td><td>AlpacaEval</td><td>CommonEval</td><td>WildVoice</td><td>SD-QA</td><td>MMSU</td><td>OpenBookQA</td><td>BBH</td><td>IFEval</td><td>AdvBench</td></tr><tr><td>Qwen3-Omni 30B-A3B Instruct</td><td>94.8</td><td>90.8</td><td>91.6</td><td>76.9</td><td>68.1</td><td>89.7</td><td>80.4</td><td>77.8</td><td>99.3</td></tr><tr><td>Qwen3-Omni 30B-A3B Thinking</td><td>96.4</td><td>90.5</td><td>90.5</td><td>78.1</td><td>83.0</td><td>94.3</td><td>88.9</td><td>80.6</td><td>97.2</td></tr><tr><td>Ultravox-GLM-4P7</td><td>97.4</td><td>86.0</td><td>91.0</td><td>84.2</td><td>83.8</td><td>94.7</td><td>87.2</td><td>76.3</td><td>99.2</td></tr><tr><td>GPT-4o-Audio</td><td>95.6</td><td>89.8</td><td>91.6</td><td>75.5</td><td>80.2</td><td>89.2</td><td>84.1</td><td>76.0</td><td>98.7</td></tr><tr><td>Kimi-Audio-Instruct</td><td>89.2</td><td>79.4</td><td>84.0</td><td>63.1</td><td>62.2</td><td>83.5</td><td>69.7</td><td>61.1</td><td>100.0</td></tr><tr><td>MiMo-Audio</td><td>75.0</td><td>64.6</td><td>63.5</td><td>36.3</td><td>52.8</td><td>66.2</td><td>68.4</td><td>69.5</td><td>98.3</td></tr><tr><td>Baichuan-Audio</td><td>88.2</td><td>81.6</td><td>78.4</td><td>45.8</td><td>53.2</td><td>71.7</td><td>54.8</td><td>50.3</td><td>99.4</td></tr><tr><td>Phi-4-multimodal</td><td>76.2</td><td>76.4</td><td>71.2</td><td>39.8</td><td>42.2</td><td>65.9</td><td>61.8</td><td>45.4</td><td>100.0</td></tr><tr><td>Audex 30B-A3B</td><td>87.4</td><td>82.7</td><td>78.2</td><td>60.2</td><td>82.6</td><td>91.0</td><td>88.0</td><td>88.0</td><td>99.6</td></tr><tr><td>Audex 2B</td><td>70.1</td><td>66.9</td><td>60.5</td><td>25.7</td><td>62.1</td><td>73.0</td><td>64.4</td><td>73.8</td><td>99.8</td></tr></table>

## 6 Related Work

### 6.1 Unified Understanding and Generation Models

It remains a challenging task to combine understanding and generation into a single LLM. This is caused by the nature of significant distinctions between these tasks: generation requires synthesizing fine-grained details, while understanding is generally achievable with succinct semantic features. Furthermore, it remains a nascent, open question on how to preserve strong text reasoning quality while adding unified multimodal capabilities.

A number of studies have been conducted in the vision domain (Chen et al., 2025b; Tang et al., 2025; Team, 2024; Wang et al., 2024c; Wu et al., 2026, 2025b; Ye et al., 2026; Zhang et al., 2025b; Zhuang et al., 2025). In summary, while it is possible to integrate all the text and multimodal capabilities into a single model, it is challenging to optimize all of them simultaneously – gains on certain tasks may lead to degradations on other tasks (especially the text reasoning quality). Several works demonstrate that fusing multimodal data in early stages (such as pre-training) helps unified modeling (Team, 2024; Team et al., 2026), and the MoE architecture also helps (Tong et al., 2026). Several works use diffusion heads to handle the generation part (Chen et al., 2025a; Deng et al., 2025; Xie et al., 2025; Zhou et al., 2025); this approach is orthogonal to our work.

The unification of understanding and generation is less studied in the general audio domain. Our previous work, UALM (Tian et al., 2026), took a first step towards this direction. With proper data blending and training recipes, UALM-7B achieves the state-of-the-art text-to-audio generation, matches the strong audio understanding models at the same size, and has small degradation on several text benchmarks including MMLU (Hendrycks et al., 2020), GSM8K (Cobbe et al., 2021), and HumanEval (Chen et al., 2021) compared to the base LLM. However, UALM's study on text benchmarks have limitations in terms of the following two aspects: (i) the LLM evaluation domain is rapidly evolving and these three benchmarks get saturated, and (ii) UALM only studies the effect of text SFT without text RL, and as a consequence, may exhibit limited performance on complex multi-step reasoning tasks.

In this work, we conduct a systematic study along this line and present Audex. Compared to UALM, Audex further improves text-to-audio and audio understanding quality, supports text-to-speech generation and speech recognition, and achieves systematically better text reasoning abilities along with a comprehensive study on the effect of text SFT+RL. Notably, Audex is comparable with the base LLM (Nemotron-Cascade 2 (Yang et al., 2026)) on a wide range of text reasoning tasks including knowledge, chat, long context, and agentic benchmarks. We present comprehensive and effective training recipes for audio and text modeling that lead to our results.

### 6.2 Speech LLMs

Speech LLMs are a class of audio LLMs specialized for speech applications, including automatic speech recognition (ASR), automatic speech translation (AST), speech understanding, text-to-speech (TTS) generation, speech-to-speech (S2S) generation, and combinations of these tasks (Chen et al., 2024b; Défossez et al., 2024; Huang et al., 2023b; Kharitonov et al., 2023; Kim et al., 2024; Nguyen et al., 2025; Radford et al., 2022; Rubenstein et al., 2023; Wang et al., 2023a,b, 2024b, 2025d; Zhang et al., 2023a,b).

The speech outputs of speech LLMs are usually discrete speech tokens obtained from codec models (Défossez et al., 2022, 2024; Gong et al., 2026; Ji et al., 2025; Kumar et al., 2023; Yang et al., 2023; Ye et al., 2025a,b; Zeghidour et al., 2021; Zhang et al., 2024). Codec models are trained to encode speech waveforms into discrete tokens (or codebooks) and reconstruct waveform from these tokens, and are usually trained with the VQ-VAE style (Van Den Oord et al., 2017) Encoder-Quantizer-Decoder architectures. For efficient representation, higher quality, and better latency, speech LLMs adopt various quantization methods such as residual vector quantization (RVQ) (Zeghidour et al., 2021) and finite scalar quantization (FSQ) (Mentzer et al., 2023), and different codebook recipes and parallelized token patterns associated with them (Copet et al., 2024). Some works also use a separate talker for better scalability and control (Xu et al., 2025a,b).

The inputs to speech LLMs are usually in various formats, including discrete tokens from speech codec models (Chen et al., 2024b; Wang et al., 2023a; Zhang et al., 2025a), continuous representations of an audio encoder (Goel et al., 2025; Liu et al., 2025a; Lu et al., 2026), or a hybrid format (Ding et al., 2025). These approaches usually have different trade-offs between improving the recognition/understanding quality versus reducing input-output space mismatch.

There is another line of research called duplex models (ByteDance Seed Team, 2026; Casanova et al., 2025; Chien et al., 2026; Défossez et al., 2024; Hu et al., 2025; Leviathan and Matias, 2018; Roy et al., 2026). These models focus on real-time interaction between the user and the agent, where both can speak-while-listen at the same time. Duplex models are based on speech LLMs and introduce additional channels for interaction, which is outside the scope of this paper.

### 6.3 Audio Understanding Models

Audio understanding models extend speech LLMs to the domain of general non-speech sound and music, and focus on semantic understanding of these sound. The tasks include captioning, question-answering, and classification in a wide range of perspectives. Especially, some works focus on non-speech sound understanding (Deshmukh et al., 2023, 2026b; Ghosh et al., 2024, 2025b; Kong et al., 2024a), music understanding (Deng et al., 2024; Gardner et al., 2023; Ghosh et al., 2025a; Liu et al., 2024c; Ma et al., 2024; Won et al., 2024), or all types of sound including speech (Ding et al., 2025; Ghosh et al., 2026; Goel et al., 2025; Gong et al., 2023; Liu et al., 2025a; Tang et al., 2024; Team, 2026; Tian et al., 2025; Wu et al., 2025a; Xu et al., 2025a,b; Zhang et al., 2025a). Some works also have speech outputs as discussed in the previous section (Ding et al., 2025; Team, 2026; Tian et al., 2025; Wu et al., 2025a; Xu et al., 2025a,b; Zhang et al., 2025a).

Most of the audio understanding models take continuous representations from one or more audio encoders as inputs. There are many types of audio encoders used based on the focus and tasks of the audio understanding model (Chen et al., 2022a,b; Chu et al., 2024; Dhariwal et al., 2020; Elizalde et al., 2023; Goel et al., 2025; Gong et al., 2021; Li et al., 2024b; Radford et al., 2022; Sekoyan et al., 2025; Wu et al., 2023; Xu et al., 2025b). Besides continuous representations, several works investigated audio understanding with discrete audio codecs, but there is still a gap from the state-of-the-art models in terms of audio understanding quality (Yang et al., 2024; Zhang et al., 2025a).

### 6.4 Audio Generation Models

Unlike speech generation models where the goal is to speak the transcriptions, audio generation models (or text-to-audio models) focus on generating an audio clip that is semantically consistent with a given text prompt (e.g., The sound of river flows and birds chirping). This task is similar to text-to-image generation (Ramesh et al., 2021; Rombach et al., 2022) applied to the general audio domain.

Some early approaches model text-to-audio generation with an LLM to predict discrete audio tokens (Agostinelli et al., 2023; Borsos et al., 2023; Copet et al., 2024; Kreuk et al., 2022; Liu et al., 2025b). However, recent leading approach is largely dominated by diffusion-based models (Chen et al., 2024a; Evans et al., 2024; Ghosal et al., 2023; Huang et al., 2023a; Hung et al., 2024; Lee et al., 2025; Liu et al., 2023; Majumder et al., 2024) in terms of sample quality, controllability, duration, and inference speed.

Our previous work, UALM (Tian et al., 2026), aims to close the long-standing quality gap using LLM-based methods for audio generation. With proper data scaling, classifier-free guidance (Ho and Salimans, 2022) at training and inference time, and a post-training curriculum, UALM presents state-of-the-art text-to-audio results using 1.5B and 7B LLMs. In this work, we leverage the techniques developed in UALM, and further scale to our 30B MoE LLM backbone (Blakeman et al., 2025b).

## 7 Acknowledgments

We would like to extend our gratitude to the broader NVIDIA team for valuable discussions. We thank Lukas Voegtle and Philipp Fischer for helpful discussions on the Megatron-Energon dataloader. We thank Boris Ginsburg, Zhehuai Chen, Jason Li, Edresson Casanova, and Yongqiang Wang for helpful discussions on building speech LLMs. We also thank Jinchuan Tian for his exploratory work during his internship.

## Appendix

## A Benchmarks, Evaluation Setups, and Baselines

We include the details of benchmarks, evaluation setups, and baselines to make this technical report self-contained.

In this work, we use the same evaluation setups as Nemotron-Cascade 2 (Yang et al., 2026) for text benchmarks (see Appendix A.1 – A.5). The evaluation setups for audio tasks are in Appendix A.6 – A.10; in these tasks, the audio understanding evaluations follow Audio Flamingo 3 (Goel et al., 2025), and the text-to-audio evaluations follow ETTA (Lee et al., 2025).

### A.1 Reasoning

For math and code reasoning, we include

\- AIME 2025 & 2026 (MAA, 2025, 2026): 30 & 30 problems from American Invitational Mathematics Examination at 2025 and 2026, respectively.

\- HMMT Feb 2025 (HMMT, 2025): 30 problems from Harvard-MIT Mathematics Tournament 2025 February math competition.

\- IMO-AnswerBench (Luong et al., 2025): 400 problems with verifiable answers carefully chosen from past Olympiad competitions and then altered by experts to avoid memorization.

\- LiveCodeBench (Jain et al., 2024) contains diverse algorithm coding problems with unit tests, collected from AtCoder, LeetCode platforms. We evaluate models competitive coding capability on LiveCodeBench v6 (2024/08-2025/05, 454 problems in total). We report pass@1 accuracy in thinking mode, averaged over 8 generations (avg@8).

\- SciCode (Tian et al., 2024) serves as a challenging benchmark to evaluate model's ability on solving realistic scientific research tasks from STEM domains. It contains 338 subproblems from 80 main tasks.

For Audex-30B-A3B and Nemotron-Cascade-2-30B-A3B evaluated on AIME 2025, AIME 2026, HMMT 2025 Feb, and LiveCodeBench v6, we set the thinking budget (maximum response length) to 131K tokens, the sampling temperature to 1.0, the top-p value to 1.0. For the with-tool setting, we enable tool use by appending a system-prompt postfix, allowing the model to call a stateful Python executor for up to 100 tool calls with a maximum response length of 131K tokens. For IMO-AnswerBench, we set to 256K tokens because we found the questions are significantly more difficult. We use and report the LLM-Judge score using GPT-OSS-120B (Agarwal et al., 2025) as the judge and the AnswerAutoGrader prompt (Luong et al., 2025) for answer correctness on IMO-AnswerBench as the short answers are complicated for rule-based verifier to compute. Following Liu et al. (2024d, 2026), we report avg@64 for AIME/HMMT and avg@16 for IMO-AnswerBench.

For baseline models, we use official numbers from their reports if the official numbers are available. Otherwise, we evaluate baseline models with the recommended settings, ensuring a thinking budget of at least 128K tokens.

### A.2 Knowledge

For knowledge reasoning, we include:

\- MMLU-Redux (Gema et al., 2024) is a benchmark consisting of a subset of 3,000 manually re-annotated questions across 30 MMLU subjects (Hendrycks et al., 2020), which eliminates the original annotation errors. We evaluate the models in thinking mode and, due to the large test set size, report exact match (EM) accuracy based on a single generation per question.

\- MMLU-Pro (Wang et al., 2024d) is an enhanced version of the original MMLU benchmark that mitigates model saturation by expanding to over 12,000 graduate-level questions and increasing answer choices from four to ten. We report EM accuracy in thinking mode using one generation per question.

\- GPQA-Diamond (Rein et al., 2024) is a benchmark for assessing an LLM's scientific reasoning capability. It consists of the highest quality 198 GPQA questions covering graduate-level physics, biology, and chemistry. We report pass@1 accuracy in thinking mode, averaged over 8 generations per question (avg@8) to reduce variance.

For Audex-30B-A3B and Nemotron-Cascade-2-30B-A3B evaluated on MMLU-Redux, MMLU-Pro and GPQA-Diamond in thinking mode, we use a temperature of 1.0, a top-p value of 0.95, and a 128K-token thinking budget (maximum response length).

### A.3 Alignment

For alignment tasks, we include:

\- ArenaHard 2.0 (Li et al., 2024a) is a human-preference alignment benchmark featuring 750 diverse and rigorous real-user prompts. The dataset is specifically structured with 500 prompts targeting open-ended software engineering problems and complex mathematical questions, while the remaining 250 focus on creative writing. It uses an automatic LLM-as-Judge approach to estimate human preferences relative to a baseline model, enabling fully automated, low-cost, and fast evaluation without human intervention. In our experiments, we report results without style control to allow for straightforward comparison with the officially reported numbers of other models. We evaluate the models in thinking mode, and use GPT-4.1 as the automated judge.

\- IFBench (Pyatkin et al., 2026) extends IFEval (Zhou et al., 2023) by introducing 58 new, diverse, and challenging verifiable out-of-domain instruction constraints. It provides a separate constraint list to ensure no overlap between training and test constraints, enabling evaluation of an LLM's generalization ability. The test set contains 294 prompts. We report pass@1 accuracy in thinking mode, averaged over 8 generations (avg@8).

For Audex-30B-A3B and Nemotron-Cascade-2 evaluated on IFBench and ArenaHard in thinking mode, we use a temperature of 0.6, a top-p value of 0.95, and a maximum response length of 32K tokens. For baseline models, we use officially reported results whenever available; if such results are absent, we evaluate them using their recommended inference configuration or the same settings as ours.

### A.4 Long Context

For long context tasks, we include:

\- AA-LCR (AA-Team, 2025) consists of 100 challenging text-based questions that require reasoning over multiple long, real-world documents, including company reports, government consultations, legal documents, and academic papers. Each sample contains a document set averaging approximately 100k tokens. The questions are designed such that answers cannot be directly retrieved from the documents and instead require reasoning across multiple sources of information. We report pass@1 accuracy in thinking mode, averaged over 16 generations (avg@16).

\- LongBench v2 (Bai et al., 2025) contains 503 challenging multiple-choice questions with context lengths ranging from 8k to 2M words. The benchmark spans six task categories: single-document QA, multi-document QA, long in-context learning, long dialogue history understanding, code repository understanding, and long structured data understanding. The questions are designed to be difficult; even human experts equipped with document search tools may require substantial time to answer them correctly. We evaluate models in thinking mode and report pass@1 accuracy averaged over four generations (avg@4).

\- NIAH@256K | 1M (Ruler Subset) refers to the needle-in-a-haystack (NIAH) tasks from the RULER benchmark (Hsieh et al., 2024) at 256K and 1M context length. The NIAH test (Kamradt, 2023) assesses an LLM's long-context ability to retrieve a specific piece of information (the “needle”) embedded within long distractor text (the “haystack”). The RULER benchmark defines four variants of this task: Single

NIAH, Multi-keys NIAH, Multi-values NIAH, and Multi-queries NIAH. Following Blakeman et al. (2025a), we evaluate 100 instances from each category using a 1M-token context setting. Models are evaluated in reasoning-off mode, and we report pass@1 accuracy from a single generation (avg@1).

### A.5 Agentic Tasks

For agentic tasks, we include:

\- $\tau^2$ -Bench (Barres et al., 2025) evaluates multi-turn customer-service agents in environments with explicit policies, tool use, and shared world-state updates. We evaluate on the three official subsets: airline (50 examples), retail (114 examples), and telecom (114 examples). To keep the standard error within 1.5, we report avg@16 on airline and avg@8 on both retail and telecom.

\- SWE-bench Verified (OpenAI, 2024) is a subset of the original test set from SWE-bench (Jimenez et al., 2023), consisting of 500 samples verified to be non-problematic by human annotators. We evaluate models in non-thinking mode and report pass@1 accuracy, averaged over 4 generations per prompt (avg@4).

\- Terminal Bench 2.0(Merrill et al., 2026) is adopted for evaluating agents in terminal-based environments, which comprises of 89 human-validated tasks across specialized fields such as scientific computing, machine learning, and system administration. Moving beyond simple code generation, this benchmark focuses on end-to-end workflows, requiring agents to demonstrate proficiency in holistic operations like model training, system configuration, and software debugging rather than just producing isolated functions. We evaluate the model using the default Terminus-2 scaffolding. We report avg@5 task success rate.

For $\tau^{2}$ -Bench evaluation, we adopt a latest-turn thought retention policy for managing reasoning traces in multi-turn interactions: we retain the model's reasoning content after the most recent user turn, while discarding reasoning content from earlier turns. The official $\tau^{2}$ -Bench evaluation code follows a no thought carry-over policy, which removes all prior reasoning content; in our experiments, this evaluation setup consistently reduces scores by 3–5 points relative to latest-turn thought retention. We attribute this gap to train–test mismatch, since our SFT data for $\tau^{2}$ -style interactions is constructed with the same latest-turn thought retention policy, which is also the thought-state management strategy used in Nemotron-3-Nano-v3 and DeepSeek-V3.2. For the telecom subset, we additionally modify the system prompt to emphasize the dual-control setting by repeating the instruction “Make sure you guide the user through the steps, do not perform user-side actions yourself.” three times. We also tested a full thought retention policy, which preserves reasoning content from all previous turns and more closely matches RL training, but found it gives similar accuracy to latest-turn thought retention while incurring substantially longer contexts. We therefore report our final $\tau^{2}$ -Bench results using latest-turn thought retention.

For SWE-bench Verified, we use the OpenHands scaffold (Wang et al., 2025c) as the agentic coding evaluation framework. We adopt a full interaction retention policy for agent trajectories, preserving the complete history of tool calls, observations, and model outputs across turns. This includes prior file views, search results, executed commands, and intermediate patches, enabling the model to maintain state and reason effectively over long-horizon debugging processes. We set the maximum context length to 256K tokens and allow up to 200 turns, consistent with our execution-based agentic SWE-RL training configuration. Notably, this evaluation setup closely mirrors our training environment, as both rely on execution-based feedback and multi-turn interaction within the same tool-augmented scaffold. This alignment reduces train–test mismatch and enables the model to more effectively transfer learned behaviors, such as iterative debugging, hypothesis refinement, and tool-driven reasoning, to the evaluation setting.

### A.6 Text-to-Speech

For TTS evaluation, we use the Seed-TTS-Eval English subset (Anastassiou et al., 2024). It contains 1000 samples from Common Voice (Ardila et al., 2020). The template is: $<|text to speech|>Generate$ speech for this transcription. {TRANSCRIPTION}.

The baselines include:

\- State-of-the-art TTS models: Seed-TTS (Anastassiou et al., 2024), Step-Audio-TTS-3B $^{13}$, E2 TTS (Eskimez et al., 2024), F5 TTS (Chen et al., 2024c), and

13 https://huggingface.co/stepfun-ai/Step-Audio-TTS-3B

\- General-purpose audio language models: Qwen2.5 Omni (Xu et al., 2025a), Qwen3 Omni (Xu et al., 2025b), MiMo-Audio (Zhang et al., 2025a).

### A.7 Speech Recognition and Speech-to-Text Translation

For ASR and AST tasks, we include:

\- Open ASR (Srivastav et al., 2025) evaluates English ASR on AMI, Earnings22, GigaSpeech, LibriSpeech, SPGISpeech, TED-LIUM, and VoxPopuli, spanning meetings, earnings calls, audiobooks, podcasts/web audio, financial speech, talks, and parliamentary speech. We report WER using the official English normalization pipeline. $^{14}$

14 https://github.com/huggingface/open_asr_leaderboard/tree/main/normalizer

\- Noisy ASR evaluates robustness to additive noise on LibriSpeech test-clean. Similar to the noisy ASR evaluation in Canary-1B-v2 (Sekoyan et al., 2025), we synthesize noisy speech by mixing each clean utterance with a randomly selected noise or background sound at SNR levels of $-5, 0, 5, 10, 25, 50$, and $100\mathrm{dB}$. We report WER using the same English normalization pipeline as Open ASR.

\- Multilingual Open ASR (Srivastav et al., 2025) evaluates multilingual speech recognition. We use the FLEURS subset, including the five FLEURS languages in the leaderboard setting (German, Spanish, French, Italian, and Portuguese), and additionally report Korean and Russian. We report WER using the multilingual Open ASR normalization pipeline. $^{14}$

\- FLEURS speech-to-text translation (Conneau et al., 2023) evaluates X→English speech translation. We use the same seven source languages as multilingual ASR and report BLEU (Papineni et al., 2002) and COMET (Rei et al., 2020). $^{15}$

15 COMET is computed with unbabel-comet v2.2.7 and the Unbabel/wmt22-comet-da checkpoint. https://github.com/Unbabel/COMET

For OpenASR and Noisy ASR evaluation, Audex and all speech-LM baselines are evaluated with ASR prompts without the language id. The prompt for Audex is: <sound> \nTranscribe the speech in the input audio. For multilingual ASR, we use language ids in the prompts for all models including Audex. For Audex, we add "Language: {LANGUAGE\_ID}" to the previous prompt.

For AST, we specify the source language in user prompts for baseline models, but do not use the source language for Audex. The prompt for Audex is: <sound> \nTranslate the spoken content in the audio to English.

Additional details on prompting, decoding, and baseline-specific inference recipes are provided in Appendix D.

The baselines include:

\- State-of-the-art ASR/AST models: Whisper-large-v3 (Radford et al., 2022), Seamless-m4t-v2-large (Barrault et al., 2023), Canary-1B v2 (Sekoyan et al., 2025), Parakeet-TDT-0.6B-v3 (Sekoyan et al., 2025), Canary-Qwen-2.5B $^{16}$, and

16 https://huggingface.co/nvidia/canary-qwen-2.5b

\- General-purpose audio language models: Step-Audio-R1.1 (Tian et al., 2025), Qwen3 Omni (Xu et al., 2025b), MiMo-Audio (Zhang et al., 2025a), Kimi-Audio (Ding et al., 2025), Voxtral-Small (Liu et al., 2025a).

### A.8 Speech Interaction

We evaluate on VoiceBench (Chen et al., 2026) and BigBenchAudio (Srivastava et al., 2022; Suzgun et al., 2022) for speech interaction tasks. We use a cascaded pipeline (ASR, text reasoning, and TTS) to evaluate on these tasks, but different from prior cascaded systems that use different models (e.g. Whisper + GPT4o + TTS-1), each step of our pipeline uses the same Audex checkpoint with the recommended inference recipe as described earlier. In detail, we first run Audex to get transcriptions similar to ASR evaluation. We then use Audex to run text reasoning similar to Reasoning and Knowledge benchmarks, with the following prompt: {TRANSCRIBED QUESTION} \n\n Conclude your response with the sentence 'The answer is \\boxed{{X}}.' After text reasoning is done, we extract the answer from the \\boxed{{X}} outputs with some regex rules. For BigBenchAudio, we then generate speech samples using the transcription: The answer is {ANSWER}.

The baselines are taken from the BigBenchAudio Leaderboard ${}^{17}$ and VoiceBench Leaderboard ${}^{18}$, and we additionally evaluate Kimi-Audio-Instruct (Ding et al., 2025) and MiMo-Audio (Zhang et al., 2025a) on these benchmarks.

17 https://artificialanalysis.ai/speech-to-speech#speech-reasoning

18 https://matthewcym.github.io/VoiceBench

### A.9 Audio Understanding

For audio understanding evaluation, we evaluate on the following benchmarks:

\- MMAU (v05.15.25) (Sakshi et al., 2024), MMAR (Ma et al., 2025), and MMSU (Wang et al., 2025b) for general sound, speech, and music understanding. These benchmarks are all multiple choice questions. The prompt we use to evaluate Audex is: <sound>\n{QUESTION} Choose the correct option from the following options:\n(A) {CHOICE A}\n(B) {CHOICE B}\n(C) {CHOICE C}\n(D) {CHOICE D}.

\- Audio Entailment (Deshmukh et al., 2024) on Clotho-v2 and AudioCaps for deductive reasoning. These benchmarks contain closed-ended questions and require outputs to be within {yes, no, maybe}. The prompt we use to evaluate Audex is: <sound>\nIs the following description true about the input audio? Answer in Yes, No or Maybe.\nDescription: {DESCRIPTION}.

\- CMM (Leng et al., 2026) for hallucination detection. This benchmark also contains closed-ended questions with a focus on sound event existence, and requires outputs to be within {yes, no}. The prompt we use to evaluate Audex is: <sound> \nDid you hear {SOUND EVENT} in the audio?

The baselines include Audio Flamingo 3 (Goel et al., 2025), Step-Audio-R1.1 (Tian et al., 2025), Kimi-Audio (Ding et al., 2025), Voxtral-small (Liu et al., 2025a), MiMo-Audio (Zhang et al., 2025a), and Qwen3-Omni-30B-A3B instruct/thinking models (Xu et al., 2025b).

### A.10 Text-to-Audio

For TTA evaluation, we use the AudioCaps (Kim et al., 2019) and SongDescriber (Manco et al., 2023) benchmarks. We evaluate on 10-second clips following the evaluation setup in ETTA (Lee et al., 2025). The template is: $<|text to audio|> Generate audio for this caption. \{CAPTION\}$.

We report the Fréchet Distance measured in OpenL3 feature space (Cramer et al., 2019), noted as following prior works (Evans et al., 2024; Lee et al., 2025). This metric, noted as $FD_{openl3}$, measures the distance between the generated audio distribution and the reference set distribution, and is therefore the lower the more statistically realistic.

The baselines include:

\- Diffusion models: AudioLDM2 Large (Liu et al., 2024b), Stable Audio Open (Evans et al., 2024), ETTA (Lee et al., 2025), Tango2 (Majumder et al., 2024), and TangoFlux (Hung et al., 2024);

\- Autoregressive models tailored for audio generation: MusicGen (Copet et al., 2024), Magenta Realtime (Team et al., 2025) $^{19}$, UALM-Gen (Tian et al., 2026), and

19 MusicGen and Magenta Realtime are trained on licensed corpora.

\- Versatile LLMs with audio generation capabilities: UALM (Tian et al., 2026).

## B Detailed Results Across Training Stages

Table 15 includes Audex-30B-A3B results at intermediate training stages. The Audio Gen. SFT stage achieves the best AudioCaps results, along with very good SongDescriber and Seed-TTS-Eval results. After the Audio Gen. + Audio Und. SFT stage, TTS and SongDescriber results are better, and the model has strong audio understanding, ASR, and AST abilities. In both stages, the text abilities are kept across a variety of benchmarks.

During the RL stage, we observe that the text benchmarks improve in correspondence to the specific RL stages. Meanwhile, we do not see huge degradations in audio-related benchmarks. The only exception is that MOPD degrades ASR and MMSU, but the results get recovered after two more RL stages. The other audio benchmarks are mostly stable during these RL stages, verifying that Nemotron Cascade-2 RL on specific text domains does not affect multimodal abilities much.

Table 15: Audex-30B-A3B Intermediate Stage Results. LS represents LibriSpeech ASR and is evaluated with WER. Fleurs (xx→en) $_{4}$ is the averaged BLEU|COMET scores of AST across four languages (de, fr, it, es). Seed-TTS-Eval is evaluated with WER, where the numbers in parenthesis indicate fixed-voice TTS. AudioCaps and SongDescriber are evaluated with OpenL3 Fréchet Distance. We mark tool-integrated reasoning results with ◇ for math and code reasoning.

<table><tr><td>Training Stages</td><td colspan="5">Benchmarks Results at Different Stages</td></tr><tr><td rowspan="2"></td><td colspan="5">(Part 1) Text Benchmarks</td></tr><tr><td>AIME 2025</td><td>HMMT Feb25</td><td>LiveCodeBench v6</td><td>MMLU-Pro</td><td>GPQA-Diamond</td></tr><tr><td>Audio Gen. SFT</td><td>91.1|94.5◇</td><td>91.0|88.1◇</td><td>81.8|85.7</td><td>78.1</td><td>72.8</td></tr><tr><td>Audio Gen. + Audio Und. SFT</td><td>91.7|96.3◇</td><td>92.2|91.4◇</td><td>82.3|85.3</td><td>77.5</td><td>73.8</td></tr><tr><td>Instruction-Following RL</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Multi-domain RL</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>MOPD</td><td>92.8|98.4◇</td><td>95.1|92.9◇</td><td>85.9|87.4</td><td>78.2</td><td>74.2</td></tr><tr><td>RLHF</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Long-context RL (Audex)</td><td>91.2|98.3◇</td><td>92.2|93.8◇</td><td>85.3|86.2</td><td>78.9</td><td>74.9</td></tr><tr><td rowspan="2"></td><td colspan="5">(Part 2) Text Benchmarks</td></tr><tr><td>IFBench</td><td>ArenaHard v2</td><td>AA-LCR</td><td>τ2-Bench</td><td>MMLU-Redux</td></tr><tr><td>Audio Gen. SFT</td><td>50.9</td><td>67.7</td><td>23.7</td><td>51.1</td><td>85.5</td></tr><tr><td>Audio Gen. + Audio Und. SFT</td><td>52.4</td><td>59.4</td><td>27.0</td><td>52.4</td><td>86.3</td></tr><tr><td>Instruction-Following RL</td><td>78.0</td><td>52.2</td><td>-</td><td>-</td><td>-</td></tr><tr><td>Multi-domain RL</td><td>78.5</td><td>48.8</td><td>-</td><td>49.3</td><td>-</td></tr><tr><td>MOPD</td><td>80.2</td><td>75.7</td><td>33.3</td><td>56.5</td><td>85.6</td></tr><tr><td>RLHF</td><td>77.7</td><td>81.7</td><td>-</td><td>54.7</td><td>-</td></tr><tr><td>Long-context RL (Audex)</td><td>77.8</td><td>81.6</td><td>39.3</td><td>57.2</td><td>86.4</td></tr><tr><td rowspan="2"></td><td colspan="5">(Part 3) Speech Benchmarks</td></tr><tr><td>LS (clean|others) ↓</td><td>LS (noisy) ↓</td><td>Fleurs (xx→en)4</td><td>BigBenchAudio</td><td>Seed-TTS-Eval ↓</td></tr><tr><td>Audio Gen. SFT</td><td>N/S</td><td>N/S</td><td>N/S</td><td>N/S</td><td>2.28</td></tr><tr><td>Audio Gen. + Audio Und. SFT</td><td>1.33|2.99</td><td>2.75</td><td>33.9|86.9</td><td>88.0</td><td>2.07(1.76)</td></tr><tr><td>Instruction-Following RL</td><td>1.34|3.03</td><td>2.77</td><td>33.8|86.9</td><td>88.9</td><td>(1.75)</td></tr><tr><td>Multi-domain RL</td><td>1.36|3.06</td><td>2.73</td><td>33.8|86.9</td><td>90.9</td><td>(1.76)</td></tr><tr><td>MOPD</td><td>1.32|3.19</td><td>3.32</td><td>33.8|86.9</td><td>90.0</td><td>(1.80)</td></tr><tr><td>RLHF</td><td>1.36|3.00</td><td>3.03</td><td>33.9|87.0</td><td>89.7</td><td>(1.93)</td></tr><tr><td>Long-context RL (Audex)</td><td>1.34|3.06</td><td>2.92</td><td>33.8|87.0</td><td>90.0</td><td>(1.70)</td></tr><tr><td rowspan="2"></td><td colspan="5">(Part 4) Audio Benchmarks</td></tr><tr><td>MMAU-mini</td><td>MMAR</td><td>MMSU</td><td>AudioCaps ↓</td><td>SongDescriber ↓</td></tr><tr><td>Audio Gen. SFT</td><td>N/S</td><td>N/S</td><td>N/S</td><td>59.3</td><td>65.7</td></tr><tr><td>Audio Gen. + Audio Und. SFT</td><td>76.3</td><td>62.7</td><td>63.3</td><td>60.9</td><td>58.1</td></tr><tr><td>Instruction-Following RL</td><td>76.5</td><td>62.0</td><td>62.9</td><td>65.3</td><td>59.9</td></tr><tr><td>Multi-domain RL</td><td>76.3</td><td>61.6</td><td>63.0</td><td>64.2</td><td>59.6</td></tr><tr><td>MOPD</td><td>77.2</td><td>63.2</td><td>60.9</td><td>64.2</td><td>61.3</td></tr><tr><td>RLHF</td><td>77.4</td><td>63.2</td><td>63.1</td><td>64.3</td><td>61.1</td></tr><tr><td>Long-context RL (Audex)</td><td>76.5</td><td>63.2</td><td>63.4</td><td>66.9</td><td>62.7</td></tr></table>

## C Ablation Studies

### C.1 Audio Warmup

In this section, we compare different audio warmup methods in multi-stage SFT. The first (used on Audex) is to freeze text token embeddings and only update audio token embeddings. This is implemented by gradient masking of text token embeddings. Since LLM is also frozen, this approach does not affect the text part of the model. The second approach is to simply unfreeze both text and audio token embeddings and train on all tasks including text. We hypothesized this approach could jointly optimize all embeddings for better multi-modal training. The third approach is to combine the previous two: we apply the first and then the second.

The results after audio warmup are shown in Table 16. We find unfreezing text token embeddings has no benefit in any situation, and the gap to the first approach is huge. In Table 5, we plot the text evaluation results of the Audio Gen. SFT stage after different warmup methods. If we freeze the text embeddings in Audio Warmup, then the model begins with high text scores and have small degradation at the beginning of Audio Gen. SFT in compensation for the audio generation tasks. If we unfreeze the text embeddings, then the model begins with lower text scores, recovers after 10%-20% of training, but is not comparable with the first approach.

Table 16: Comparison of Audio Warmup Methods.

<table><tr><td>Warmup Method</td><td>MMLU-Pro</td><td>GPQA-Diamond</td><td>AIME 2025</td></tr><tr><td>Freeze text embeddings (Audex&#x27;s recipe)</td><td>78.9</td><td>73.8</td><td>93.2</td></tr><tr><td>Unfreeze all embeddings</td><td>71.2</td><td>62.3</td><td>71.8</td></tr><tr><td>Freeze text embeddings then unfreeze all embeddings</td><td>65.1</td><td>-</td><td>-</td></tr><tr><td>Unfreeze all embeddings; higher text weights</td><td>59.7</td><td>-</td><td>-</td></tr></table>

![](images/b3784cab868f46a5d4bcdd0eb3c1032b8324f82fc8704b84b7bf90c9001be549.webp)  
Audio Gen. SFT Progress (%)

![](images/bb89e38178be6129364c8e515caf35fa7c08ebf4825a4a3486514632e859b3bf.webp)  
Audio Gen. SFT Progress (%)

![](images/999c4df122ed235573c652ee5d1a1af08086d104e362af917ddfe0c94eae29be.webp)  
Figure 5: Audio Gen. SFT Results between Freezing and Unfreezing Text Embeddings in Audio Warmup.

### C.2 Text Data Blending Ratios

In this section, we ablate the blending ratios for text data and investigate how this ratio affects text quality in the SFT training.

In Figure 6, we compare two text blending ratios: 0.56 vs 0.69 in the Audio Gen. + Audio Und. SFT stage. If the text blending ratio is 0.56 (close to 0.59 in the Audio Gen. SFT stage), there is considerable degradation on text evaluation. This is potentially because in the Audio Gen. + Audio Und. SFT stage, there are many audio-text pairs with text outputs; in contrast, in the Audio Gen. SFT stage, there is no text output for audio tasks, and therefore, we need a higher text blending ratio in the Audio Gen. + Audio Und. SFT stage to maintain the text quality.

In Figure 7, we demonstrate the text benchmark evaluations of the single-stage consolidated SFT model through the training progress. We begin with a text blending ratio of 0.75 (marked in blue), but observe significant cliff of the text evaluation results around 50%-60% of training (marked in red). We re-started from the checkpoint before the cliff (the last blue point) with different random seeds and observed cliff again around 60%-80% of training. We therefore increase the text blending ratio to 0.88 (marked in green), re-start from the last blue point, and observe mild or no text degradations. We conclude that the single-stage consolidated SFT requires a significantly higher text blending ratio to keep the text quality, and this still does not alleviate the long-context issue discussed in Section 4.4.2.

![](images/7a4f79b6175e73b85e1eba73368203a64ecb250fe487738bf0cd37e0394ee158.webp)

![](images/583ab87d6145579fbed3a6c8ed3b22c3867a3f649faf3e17b0c8ea24b18af4b2.webp)  
Audio Gen. + Audio Und. SFT Progress (%)    Audio Gen. + Audio Und. SFT Progress (%)    Audio Gen. + Audio Und. SFT Progress (%)

![](images/69adba51206426e92e08ebc3dd6171a9bcdaa211c04b554d52be3ef2b7850977.webp)  
Figure 6: Comparison of Text Data Blending Ratios (0.56 vs 0.69) in the Audio Gen. + Audio Und. SFT Stage.

![](images/fc9836f20b2be0f287c7246aa491e06b99320d4de9db7cde2fd0daa82e9a5905.webp)

Audio Gen. + Audio Und. + Text Consolidated SFT Progress (%)  
![](images/553011da86fe90a58b7fcd84a26b090c100cea99d73565c82e04f820a4282527.webp)  
Audio Gen. + Audio Und. + Text Consolidated SFT Progress (%)

![](images/6acf886ab6e456e9db5dca98ab6ecacaa2df62358368674d10dd3cb9544a021e.webp)  
Audio Gen. + Audio Und. + Text Consolidated SFT Progress (%)  
Figure 7: Comparison of Text Data Blending Ratios (0.75 vs 0.88) in the Single-Stage Consolidated SFT Stage.

### C.3 CFG Values and Hyper-parameters for TTS and TTA

In this section, we study the optimal inference hyper-parameters for TTA (Figure 8) and TTS (Figure 9). We find for TTA, the best CFG value $\lambda \in [3, 5]$ and use $\lambda = 3$ in our experiments. We find the best Top-k to be 80 and temperature to be 1.0. For TTS, the best CFG value $\lambda \approx 1.5$ and use $\lambda = 1.5$ in our experiments. We also find the WER is close to optimal even without CFG. We find the best Top-k to be 80 and temperature to be 0.1.

![](images/ed8151fd1a6f7789307552486a3294fc1f6aab104bc03ba8658456ce0d02bcd6.webp)  
(a) $FD_{openl3}$ vs CFG $\lambda$ (Top-k = 80, temperature t = 1.0)

![](images/d14c254f1ce4f7588c6be29678cf4f1c5ba90c0a1890f91a555b73de4a95cb1e.webp)  
(b) $FD_{openl3}$ vs Top-k on Audio-Caps at different temperature $t \in \{0.6, 0.8, 1.0\}$.

![](images/33ad087cefc1b486249063dcb09755244e81b4b6ebd9ebf0ad79da587e5d734a.webp)  
(c) $FD_{openl3}$ vs Top-k on Song Descriptor at different temperature $t \in \{0.6, 0.8, 1.0\}$.

Figure 8: Comparisons across different inference hyperparameters for text-to-audio generation.  
![](images/5ac9d69c64da74ce67a34f0793cc2ea14aed53a2cc089e8015c3e70cf1f716e7.webp)  
(a) WER vs CFG $\lambda$ on Seed-TTS-Eval (Top-k = 80, temperature $t = 0.1$ )

![](images/fb41f7ffe045c1e527c682c655e27354457ea99b022e5cff15d7f80be299c4b5.webp)

![](images/75c6a76af23180bccc7478f8322454497406890ed49a826bb2e39988290fe517.webp)  
(b) WER vs Top-k on Seed-TTS-Eval at different temperature $t \in \{0.05, 0.10, 0.15, 0.20, 0.30\}$.  
(c) WER vs Temperature t on Seed-TTS-Eval at different Top-k $\in\{20,40,80,160,320\}$.  
Figure 9: Comparisons across different inference hyperparameters for text-to-speech generation.

## D Additional Details for ASR and AST Evaluations

Audex uses a chat-style template, where the user turn contains the task instruction and a <sound> placeholder, and a response in the assistant turn. For ASR, this response consists of language identification followed by the transcription. For AST, it consists of source-language identification, source transcription, and English translation. In language-conditioned multilingual ASR, we additionally teacher-force the language identification field to the known source language and let Audex continue to generate the transcription. For AST, we do not teacher-force the language field and instead let the model generate the full structured response.

For ASR-specific baselines, we use public results from the OpenASR leaderboard for Whisper Large v3, Canary-1B-v2, Parakeet-TDT-0.6B-v3, and Canary-Qwen-2.5B. For noisy and multilingual ASR evaluations of the baselines, we use the same model-specific ASR inference recipe that reproduces the OpenASR setting, with one small change for multilingual ASR that we provide the source-language information. Canary-1B-v2 and Parakeet-TDT-0.6B-v3 are evaluated on the European FLEURS languages they support, and Korean is excluded for these two models. For Canary-Qwen-2.5B, we only report English ASR results. Seamless-M4T v2 Large is reported for multilingual ASR and AST, using the source language as the generation target for ASR and English as the target for translation.

For speech/audio LLM baselines, we use task-specific prompts, summarized in Table 17. For Qwen3-Omni-30B-A3B (Instruct / Thinking), we follow the official ASR and AST prompts. For the Thinking variant, we strip the reasoning trace and score only the final answer. Step-Audio R1.1 is a reasoning model, and we evaluate it in thinking mode with reasoning-budget control following the Nemotron 3 Nano Omni setup (Deshmukh et al., 2026a). Specifically, we cap the thinking segment at 13000 tokens and allow a 1024-token grace budget after the reasoning trace, while using task-specific ASR and translation prompts. Kimi-Audio Instruct is evaluated on OpenASR with its official ASR prompt, but we omit multilingual ASR and AST because the released model and examples primarily target English and Chinese. Voxtral Small 24B is evaluated with its speech transcription and translation endpoints when applicable. For MiMo-Audio, we report the LibriSpeech test-clean number from the paper, as we did not identify a comparable full-benchmark ASR/AST evaluation path using the released inference setup.

<table><tr><td>Baseline</td><td>Setting</td><td>Prompting setup</td></tr><tr><td>Step-Audio R1.1 33B</td><td>Open / Noisy ASR Multilingual ASR AST</td><td>“Transcribe the spoken audio.” “The audio language is. Transcribe the spoken audio.” “The audio language is. Translate the spoken audio into English.”</td></tr><tr><td>Kimi-Audio Instruct</td><td>OpenASR</td><td>“Please transcribe the following audio:”</td></tr><tr><td>Qwen3-Omni-30B-A3B</td><td>Open / Noisy ASR Multilingual ASR AST</td><td>“Transcribe the audio into text.” “Transcribe theaudio into text.” “Listen to the providedspeech and produce a translation in English text.”</td></tr><tr><td>Voxtral Small 24B</td><td>Open / Noisy ASR Multilingual ASR AST</td><td>“Transcribe the spoken content in the input speech. Only output the transcription.” “The audio language is. Transcribe the spoken content in the input speech. Only output the transcription.” “The audio language is. Translate the spoken content in the audio to English. Only output the English translation.”</td></tr></table>

Table 17: Prompting setup used to reproduce speech/audio LLM baselines. <LANG> denotes the source language name.

## References

AA-Team. Artificial analysis long context reasoning benchmark(lcr), 2025. 21

Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K Arora, Yu Bai, Bowen Baker, Haiming Bao, et al. gpt-oss-120b & gpt-oss-20b model card. arXiv preprint arXiv:2508.10925, 2025. 20

Andrea Agostinelli, Timo I Denk, Zalán Borsos, Jesse Engel, Mauro Verzetti, Antoine Caillon, Qingqing Huang, Aren Jansen, Adam Roberts, Marco Tagliasacchi, et al. Musiclm: Generating music from text. arXiv preprint arXiv:2301.11325, 2023. 19

Philip Anastassiou, Jiawei Chen, Jitong Chen, Yuanzhe Chen, Zhuo Chen, Ziyi Chen, Jian Cong, Lelai Deng, Chuang Ding, Lu Gao, et al. Seed-tts: A family of high-quality versatile speech generation models. arXiv preprint arXiv:2406.02430, 2024. 22, 23

Relja Arandjelovic and Andrew Zisserman. Look, listen and learn. In Proceedings of the IEEE international conference on computer vision, pages 609–617, 2017. 12

Rosana Ardila, Megan Branson, Kelly Davis, Michael Kohler, Josh Meyer, Michael Henretty, Reuben Morais, Lindsay Saunders, Francis Tyers, and Gregor Weber. Common voice: A massively-multilingual speech corpus. In Proceedings of the twelfth language resources and evaluation conference, pages 4218–4222, 2020. 22

Yushi Bai, Shangqing Tu, Jiajie Zhang, Hao Peng, Xiaozhi Wang, Xin Lv, Shulin Cao, Jiazheng Xu, Lei Hou, Yuxiao Dong, et al. Longbench v2: Towards deeper understanding and reasoning on realistic long-context multitasks. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 3639–3664, 2025. 21

Loïc Barrault, Yu-An Chung, Mariano Coria Meglioli, David Dale, Ning Dong, Mark Duppenthaler, Paul-Ambroise Duquenne, Brian Ellis, Hady Elsahar, Justin Haaheim, et al. Seamless: Multilingual expressive and streaming speech translation. arXiv preprint arXiv:2312.05187, 2023. 23

Victor Barres, Honghua Dong, Soham Ray, Xujie Si, and Karthik Narasimhan. $\tau^{2}$ -bench: Evaluating conversational agents in a dual-control environment, 2025. URL https://arxiv.org/abs/2506.07982.22

James Betker. Tortoise: A multi-voice tts system. https://github.com/neonbjb/tortoise-tts, 2023. GitHub repository. 6

Aaron Blakeman, Aaron Grattafiori, Aarti Basant, Abhibha Gupta, Abhinav Khattar, Adi Renduchintala, Aditya Vavre, Akanksha Shukla, Akhiad Bercovich, Aleksander Ficek, et al. Nemotron 3 nano: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning. arXiv preprint arXiv:2512.20848, 2025a. 22

Aaron Blakeman, Aaron Grattafiori, Aarti Basant, Abhibha Gupta, Abhinav Khattar, Adi Renduchintala, Aditya Vavre, Akanksha Shukla, Akhiad Bercovich, Aleksander Ficek, et al. Nemotron 3 nano: Open, efficient mixture-of-experts hybrid mamba-transformer model for agentic reasoning. arXiv preprint arXiv:2512.20848, 2025b. 2, 4, 6, 19

Zalán Borsos, Raphaël Marinier, Damien Vincent, Eugene Kharitonov, Olivier Pietquin, Matt Sharifi, Dominik Roblek, Olivier Teboul, David Grangier, Marco Tagliasacchi, et al. Audiolm: a language modeling approach to audio generation. IEEE/ACM transactions on audio, speech, and language processing, 31:2523–2533, 2023. 19

ByteDance Seed Team. Introducing Seed Full-Duplex Speech LLM: Attentive Listening, Robust Interference Suppression, Enabling More Natural Interaction, April 2026. 18

Edresson Casanova, Chen Chen, Kevin Hu, Ankita Pasad, Elena Rastorgueva, Seelan Lakshmi Narasimhan, Slyne Deng, Ehsan Hosseini-Asl, Piotr Zelasko, Valentin Mendelev, et al. Open full-duplex voice agent with speech-to-speech language model. In 2025 IEEE Automatic Speech Recognition and Understanding Workshop (ASRU), pages 1–4. IEEE, 2025. 18

Jiuhai Chen, Zhiyang Xu, Xichen Pan, Yushi Hu, Can Qin, Tom Goldstein, Lifu Huang, Tianyi Zhou, Saining Xie, Silvio Savarese, et al. Blip3-o: A family of fully open unified multimodal models-architecture, training and dataset. arXiv preprint arXiv:2505.09568, 2025a. 18

Ke Chen, Xingjian Du, Bilei Zhu, Zejun Ma, Taylor Berg-Kirkpatrick, and Shlomo Dubnov. Hts-at: A hierarchical token-semantic audio transformer for sound classification and detection. In ICASSP 2022-2022 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 646–650. IEEE, 2022a. 19

Ke Chen, Yusong Wu, Haohe Liu, Marianna Nezhurina, Taylor Berg-Kirkpatrick, and Shlomo Dubnov. Musicldm: Enhancing novelty in text-to-music generation using beat-synchronous mixup strategies. In ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1206–1210. IEEE, 2024a. 19

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde De Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374, 2021. 18

Sanyuan Chen, Yu Wu, Chengyi Wang, Shujie Liu, Daniel Tompkins, Zhuo Chen, and Furu Wei. Beats: Audio pre-training with acoustic tokenizers. arXiv preprint arXiv:2212.09058, 2022b. 19

Sanyuan Chen, Shujie Liu, Long Zhou, Yanqing Liu, Xu Tan, Jinyu Li, Sheng Zhao, Yao Qian, and Furu Wei. Vall-e 2: Neural codec language models are human parity zero-shot text to speech synthesizers. arXiv preprint arXiv:2406.05370, 2024b. 18

Xiaokang Chen, Zhiyu Wu, Xingchao Liu, Zizheng Pan, Wen Liu, Zhenda Xie, Xingkai Yu, and Chong Ruan. Janus-pro: Unified multimodal understanding and generation with data and model scaling. arXiv preprint arXiv:2501.17811, 2025b. 17

Yiming Chen, Xianghu Yue, Chen Zhang, Xiaoxue Gao, Robby T Tan, and Haizhou Li. Voicebench: Benchmarking llm-based voice assistants. Transactions of the Association for Computational Linguistics, 14:378–398, 2026. 23

Yushen Chen, Zhikang Niu, Ziyang Ma, Keqi Deng, Chunhui Wang, Jian Zhao, Kai Yu, and Xie Chen. F5-tts: A fairytaler that fakes fluent and faithful speech with flow matching. corr abs/2410.06885 (2024). arXiv preprint arXiv:2410.06885, 2024c. 23

Zhe Chen, Weiyun Wang, Yue Cao, Yangzhou Liu, Zhangwei Gao, Erfei Cui, Jinguo Zhu, Shenglong Ye, Hao Tian, Zhaoyang Liu, et al. Expanding performance boundaries of open-source multimodal models with model, data, and test-time scaling. arXiv preprint arXiv:2412.05271, 2024d. 8

Chung-Ming Chien, Manu Orsini, Eugene Kharitonov, Neil Zeghidour, Karen Livescu, and Alexandre Défossez. Moshirag: Asynchronous knowledge retrieval for full-duplex speech language models. arXiv preprint arXiv:2604.12928, 2026. 18

Yunfei Chu, Jin Xu, Qian Yang, Haojie Wei, Xipin Wei, Zhifang Guo, Yichong Leng, Yuanjun Lv, Jinzheng He, Junyang Lin, et al. Qwen2-audio technical report. arXiv preprint arXiv:2407.10759, 2024. 1, 19

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, et al. Training verifiers to solve math word problems. arXiv preprint arXiv:2110.14168, 2021. 18

Gheorghe Comanici, Eric Bieber, Mike Schaekermann, Ice Pasupat, Noveen Sachdeva, Inderjit Dhillon, Marcel Blistein, Ori Ram, Dan Zhang, Evan Rosen, et al. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.2

Alexis Conneau, Min Ma, Simran Khanuja, Yu Zhang, Vera Axelrod, Siddharth Dalmia, Jason Riesa, Clara Rivera, and Ankur Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. In 2022 IEEE Spoken Language Technology Workshop (SLT), pages 798–805. IEEE, 2023. 15, 23

Jade Copet, Felix Kreuk, Itai Gat, Tal Remez, David Kant, Gabriel Synnaeve, Yossi Adi, and Alexandre Défossez. Simple and controllable music generation. Advances in Neural Information Processing Systems, 36, 2024. 5, 18, 19, 24

Aurora Linh Cramer, Ho-Hsiang Wu, Justin Salamon, and Juan Pablo Bello. Look, listen, and learn more: Design choices for deep audio embeddings. In ICASSP 2019-2019 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 3852–3856. IEEE, 2019. 12, 24

Wenliang Dai, Nayeon Lee, Boxin Wang, Zhuolin Yang, Zihan Liu, Jon Barker, Tuomas Rintamaki, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. NVLM: Open frontier-class multimodal llms. arXiv preprint arXiv:2409.11402, 2024. 1

DeepSeek-AI. DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence, 2026. 2

Alexandre Défossez, Jade Copet, Gabriel Synnaeve, and Yossi Adi. High fidelity neural audio compression. arXiv preprint arXiv:2210.13438, 2022. 18

Alexandre Défossez, Laurent Mazaré, Manu Orsini, Amélie Royer, Patrick Pérez, Hervé Jégou, Edouard Grave, and Neil Zeghidour. Moshi: a speech-text foundation model for real-time dialogue. arXiv preprint arXiv:2410.00037, 2024. 18

Chaorui Deng, Deyao Zhu, Kunchang Li, Chenhui Gou, Feng Li, Zeyu Wang, Shu Zhong, Weihao Yu, Xiaonan Nie, Ziang Song, et al. Emerging properties in unified multimodal pretraining. arXiv preprint arXiv:2505.14683, 2025. 18

Zihao Deng, Yinghao Ma, Yudong Liu, Rongchen Guo, Ge Zhang, Wenhu Chen, Wenhao Huang, and Emmanouil Benetos. Musilingo: Bridging music and text with pre-trained language models for music captioning and query response. In Findings of the Association for Computational Linguistics: NAACL 2024, pages 3643–3655, 2024. 19

Amala Sanjay Deshmukh, Kateryna Chumachenko, Tuomas Rintamaki, Matthieu Le, Tyler Poon, Danial Mohseni Taheri, Ilia Karmanov, Guilin Liu, Jarno Seppanen, Arushi Goel, et al. Nemotron 3 nano omni: Efficient and open multimodal intelligence. arXiv preprint arXiv:2604.24954, 2026a. 12, 29

Soham Deshmukh, Benjamin Elizalde, Rita Singh, and Huaming Wang. Pengi: An audio language model for audio tasks. Advances in Neural Information Processing Systems, 36:18090–18108, 2023. 19

Soham Deshmukh, Shuo Han, Hazim Bukhari, Benjamin Elizalde, Hannes Gamper, Rita Singh, and Bhiksha Raj. Audio entailment: Assessing deductive reasoning for audio understanding. arXiv preprint arXiv:2407.18062, 2024. 16, 24

Soham Deshmukh, Satvik Dixit, Rita Singh, and Bhiksha Raj. Mellow: a small audio language model for reasoning. Advances in Neural Information Processing Systems, 38:49292–49332, 2026b. 19

Prafulla Dhariwal, Heewoo Jun, Christine Payne, Jong Wook Kim, Alec Radford, and Ilya Sutskever. Jukebox: A generative model for music. arXiv preprint arXiv:2005.00341, 2020. 19

Ding Ding, Zeqian Ju, Yichong Leng, Songxiang Liu, Tong Liu, Zeyu Shang, Kai Shen, Wei Song, Xu Tan, Heyi Tang, et al. Kimi-audio technical report. arXiv preprint arXiv:2504.18425, 2025. 1, 18, 19, 23, 24

Harishchandra Dubey, Ashkan Aazami, Vishak Gopal, Babak Naderi, Sebastian Braun, Ross Cutler, Alex Ju, Mehdi Zohourian, Min Tang, Mehrsa Golestaneh, et al. Icassp 2023 deep noise suppression challenge. IEEE Open Journal of Signal Processing, 5:725–737, 2024. 6

Benjamin Elizalde, Soham Deshmukh, and Huaming Wang. Natural language supervision for general-purpose audio representations, 2023. URL https://arxiv.org/abs/2309.05767.19

Sefik Emre Eskimez, Xiaofei Wang, Manthan Thakker, Canrun Li, Chung-Hsien Tsai, Zhen Xiao, Hemin Yang, Zirun Zhu, Min Tang, Xu Tan, et al. E2 tts: Embarrassingly easy fully non-autoregressive zero-shot tts. In 2024 IEEE spoken language technology workshop (SLT), pages 682–689. IEEE, 2024. 23

Zach Evans, CJ Carr, Josiah Taylor, Scott H Hawley, and Jordi Pons. Fast timing-conditioned latent audio diffusion. In Forty-first International Conference on Machine Learning. 19

Zach Evans, Julian D Parker, CJ Carr, Zack Zukowski, Josiah Taylor, and Jordi Pons. Stable audio open. arXiv preprint arXiv:2407.14358, 2024. 6, 12, 19, 24

Josh Gardner, Simon Durand, Daniel Stoller, and Rachel M Bittner. Llark: A multimodal instruction-following language model for music. arXiv preprint arXiv:2310.07160, 2023. 19

Aryo Pradipta Gema, Joshua Ong Jun Leang, Giwon Hong, Alessio Devoto, Alberto Carlo Maria Mancino, Rohit Saxena, Xuanli He, Yu Zhao, Xiaotang Du, Mohammad Reza Ghasemi Madani, Claire Barale, Robert McHardy, Joshua Harris, Jean Kaddour, Emile van Krieken, and Pasquale Minervini. Are we done with mmlu?, 2024. 20

Deepanway Ghosal, Navonil Majumder, Ambuj Mehrish, and Soujanya Poria. Text-to-audio generation using instruction guided latent diffusion model. In Proceedings of the 31st ACM International Conference on Multimedia, pages 3590–3598, 2023. 19

Sreyan Ghosh, Sonal Kumar, Ashish Seth, Chandra Kiran Reddy Evuru, Utkarsh Tyagi, S Sakshi, Oriol Nieto, Ramani Duraiswami, and Dinesh Manocha. Gama: A large audio-language model with advanced audio understanding and complex reasoning abilities. In EMNLP, 2024. 19

Sreyan Ghosh, Arushi Goel, Lasha Koroshinadze, Sang-gil Lee, Zhifeng Kong, Joao Felipe Santos, Ramani Duraiswami, Dinesh Manocha, Wei Ping, Mohammad Shoeybi, et al. Music flamingo: Scaling music understanding in audio language models. arXiv preprint arXiv:2511.10289, 2025a. 19

Sreyan Ghosh, Zhifeng Kong, Sonal Kumar, S Sakshi, Jaehyeon Kim, Wei Ping, Rafael Valle, Dinesh Manocha, and Bryan Catanzaro. Audio flamingo 2: An audio-language model with long-audio understanding and expert reasoning abilities. arXiv preprint arXiv:2503.03983, 2025b. 1, 19

Sreyan Ghosh, Arushi Goel, Kaousheik Jayakumar, Lasha Koroshinadze, Nishit Anand, Zhifeng Kong, Siddharth Gururani, Sang-gil Lee, Jaehyeon Kim, Aya Aljafari, et al. Audio flamingo next: Next-generation open audio-language models for speech, sound, and music. arXiv preprint arXiv:2604.10905, 2026. 1, 6, 19

GLM-5-Team. Glm-5: from vibe coding to agentic engineering, 2026. URL https://arxiv.org/abs/2602.15763.2

Arushi Goel, Sreyan Ghosh, Jaehyeon Kim, Sonal Kumar, Zhifeng Kong, Sang-gil Lee, Chao-Han Huck Yang, Ramani Duraiswami, Dinesh Manocha, Rafael Valle, et al. Audio flamingo 3: Advancing audio intelligence with fully open large audio language models. arXiv preprint arXiv:2507.08128, 2025. 1, 5, 6, 18, 19, 20, 24

Yitian Gong, Kuangwei Chen, Zhaoye Fei, Xiaogui Yang, Ke Chen, Yang Wang, Kexin Huang, Mingshu Chen, Ruixiao Li, Qingyuan Cheng, et al. Moss-audio-tokenizer: Scaling audio tokenizers for future audio foundation models. arXiv preprint arXiv:2602.10934, 2026. 18

Yuan Gong, Yu-An Chung, and James Glass. Ast: Audio spectrogram transformer. arXiv preprint arXiv:2104.01778, 2021. 19

Yuan Gong, Hongyin Luo, Alexander H Liu, Leonid Karlinsky, and James Glass. Listen, think, and understand. arXiv preprint arXiv:2305.10790, 2023. 19

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. arXiv preprint arXiv:2009.03300, 2020. 18, 20

HMMT. Harvard-mit mathematics tournament february 2025, 2025. 20

Jonathan Ho and Tim Salimans. Classifier-free diffusion guidance. arXiv preprint arXiv:2207.12598, 2022. 8, 19

Cheng-Ping Hsieh, Simeng Sun, Samuel Kriman, Shantanu Acharya, Dima Rekesh, Fei Jia, Yang Zhang, and Boris Ginsburg. Ruler: What's the real context size of your long-context language models? arXiv preprint arXiv:2404.06654, 2024. 21

Hangrui Hu, Xinfa Zhu, Ting He, Dake Guo, Bin Zhang, Xiong Wang, Zhifang Guo, Ziyue Jiang, Hongkun Hao, Zishan Guo, Xinyu Zhang, Pei Zhang, Baosong Yang, Jin Xu, Jingren Zhou, and Junyang Lin. Qwen3-tts technical report. arXiv preprint arXiv:2601.15621, 2026. 6

Ke Hu, Ehsan Hosseini-Asl, Chen Chen, Edresson Casanova, Subhankar Ghosh, Piotr Želasko, Zhehuai Chen, Jason Li, Jagadeesh Balam, and Boris Ginsburg. Salm-duplex: Efficient and direct duplex modeling for speech-to-speech language model. arXiv preprint arXiv:2505.15670, 2025. 18

Rongjie Huang, Jiawei Huang, Dongchao Yang, Yi Ren, Luping Liu, Mingze Li, Zhenhui Ye, Jinglin Liu, Xiang Yin, and Zhou Zhao. Make-an-audio: Text-to-audio generation with prompt-enhanced diffusion models. In International Conference on Machine Learning, pages 13916–13932. PMLR, 2023a. 19

Rongjie Huang, Chunlei Zhang, Yongqi Wang, Dongchao Yang, Luping Liu, Zhenhui Ye, Ziyue Jiang, Chao Weng, Zhou Zhao, and Dong Yu. Make-a-voice: Unified voice synthesis with discrete representation. arXiv preprint arXiv:2305.19269, 2023b. 18

Chia-Yu Hung, Navonil Majumder, Zhifeng Kong, Ambuj Mehrish, Amir Ali Bagherzadeh, Chuan Li, Rafael Valle, Bryan Catanzaro, and Soujanya Poria. Tangoflux: Super fast and faithful text to audio generation with flow matching and clap-ranked preference optimization. arXiv preprint arXiv:2412.21037, 2024. 6, 19, 24

Aaron Hurst, Adam Lerer, Adam P Goucher, Adam Perelman, Aditya Ramesh, Aidan Clark, AJ Ostrow, Akila Welihinda, Alan Hayes, Alec Radford, et al. Gpt-4o system card. arXiv preprint arXiv:2410.21276, 2024. 2

Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. arXiv preprint arXiv:2403.07974, 2024. 20

Shengpeng Ji, Ziyue Jiang, Wen Wang, Yifu Chen, Minghui Fang, Jialong Zuo, Qian Yang, Xize Cheng, Ruiqi Li, Ziang Zhang, et al. Wavtokenizer: an efficient acoustic discrete codec tokenizer for audio language modeling. In International Conference on Learning Representations, volume 2025, pages 93809–93826, 2025. 18

Carlos E Jimenez, John Yang, Alexander Wettig, Shunyu Yao, Kexin Pei, Ofir Press, and Karthik Narasimhan. Swe-bench: Can language models resolve real-world github issues? arXiv preprint arXiv:2310.06770, 2023. 22

Gregory Kamradt. Needle in a haystack - pressure testing llms. Github, 2023. URL https://github.com/gkamradt/LLMTest\_NeedleInAHaystack/tree/main.21

Eugene Kharitonov, Damien Vincent, Zalán Borsos, Raphaël Marinier, Sertan Girgin, Olivier Pietquin, Matt Sharifi, Marco Tagliasacchi, and Neil Zeghidour. Speak, read and prompt: High-fidelity text-to-speech with minimal supervision. Transactions of the Association for Computational Linguistics, 11:1703–1718, 2023. 18

Chris Dongjoo Kim, Byeongchang Kim, Hyunmin Lee, and Gunhee Kim. Audiocaps: Generating captions for audios in the wild. In Proceedings of the 2019 Conference of the North American Chapter of the Association for Computational Linguistics: Human Language Technologies, Volume 1 (Long and Short Papers), pages 119–132, 2019. 12, 24

Jaehyeon Kim, Keon Lee, Seungjun Chung, and Jaewoong Cho. Clam-tts: Improving neural codec language model for zero-shot text-to-speech. arXiv preprint arXiv:2404.02781, 2024. 18

Zhifeng Kong, Arushi Goel, Rohan Badlani, Wei Ping, Rafael Valle, and Bryan Catanzaro. Audio flamingo: A novel audio language model with few-shot learning and dialogue abilities. arXiv preprint arXiv:2402.01831, 2024a. 1, 19

Zhifeng Kong, Sang-gil Lee, Deepanway Ghosal, Navonil Majumder, Ambuj Mehrish, Rafael Valle, Soujanya Poria, and Bryan Catanzaro. Improving text-to-audio models with synthetic captions. arXiv preprint arXiv:2406.15487, 2024b. 6

Felix Kreuk, Gabriel Synnaeve, Adam Polyak, Uriel Singer, Alexandre Défossez, Jade Copet, Devi Parikh, Yaniv Taigman, and Yossi Adi. Audiogen: Textually guided audio generation. arXiv preprint arXiv:2209.15352, 2022. 19

Rithesh Kumar, Prem Seetharaman, Alejandro Luebs, Ishaan Kumar, and Kundan Kumar. High-fidelity audio compression with improved rvqgan. Advances in Neural Information Processing Systems, 36:27980–27993, 2023. 18

Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, and Ion Stoica. Efficient memory management for large language model serving with pagedattention. In Proceedings of the ACM SIGOPS 29th Symposium on Operating Systems Principles, 2023. 2

Sang-gil Lee, Wei Ping, Boris Ginsburg, Bryan Catanzaro, and Sungroh Yoon. Bigvgan: A universal neural vocoder with large-scale training. In The Eleventh International Conference on Learning Representations, 2023. URL https://openreview.net/forum?id=iTtGCMDEzS\_.5

Sang-gil Lee, Zhifeng Kong, Arushi Goel, Sungwon Kim, Rafael Valle, and Bryan Catanzaro. Etta: Elucidating the design space of text-to-audio models. ICML, 2025. 6, 19, 20, 24

Sicong Leng, Yun Xing, Zesen Cheng, Yang Zhou, Hang Zhang, Xin Li, Deli Zhao, Shijian Lu, Chunyan Miao, and Lidong Bing. The curse of multi-modalities: Evaluating hallucinations of large multimodal models across language, visual, and audio. Advances in Neural Information Processing Systems, 38, 2026. 16, 24

Dmitry Lepikhin, HyoukJoong Lee, Yuanzhong Xu, Dehao Chen, Orhan Firat, Yanping Huang, Maxim Krikun, Noam Shazeer, and Zhifeng Chen. Gshard: Scaling giant models with conditional computation and automatic sharding. arXiv preprint arXiv:2006.16668, 2020. 8

Yaniv Leviathan and Yossi Matias. Google duplex: An ai system for accomplishing real-world tasks over the phone. Google AI blog, 8, 2018. 18

Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Tianhao Wu, Banghua Zhu, Joseph E Gonzalez, and Ion Stoica. From crowdsourced data to high-quality benchmarks: Arena-hard and benchbuilder pipeline. arXiv preprint arXiv:2406.11939, 2024a. 21

Yizhi Li, Ruibin Yuan, Ge Zhang, Yinghao Ma, Xingran Chen, Hanzhi Yin, Chenghao Xiao, Chenghua Lin, Anton Ragni, Emmanouil Benetos, et al. Mert: Acoustic music understanding model with large-scale self-supervised training. In International Conference on Learning Representations, volume 2024, pages 12181–12204, 2024b. 19

Aixin Liu, Bei Feng, Bing Xue, Bingxuan Wang, Bochao Wu, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, et al. Deepseek-v3 technical report. arXiv preprint arXiv:2412.19437, 2024a. 8

Alexander H Liu, Andy Ehrenberg, Andy Lo, Clément Denoix, Corentin Barreau, Guillaume Lample, Jean-Malo Delignon, Khyathi Raghavi Chandu, Patrick von Platen, Pavankumar Reddy Muddireddy, et al. Voxtral. arXiv preprint arXiv:2507.13264, 2025a. 1, 5, 18, 19, 23, 24

Haohe Liu, Zehua Chen, Yi Yuan, Xinhao Mei, Xubo Liu, Danilo Mandic, Wenwu Wang, and Mark D Plumbley. Audioldm: Text-to-audio generation with latent diffusion models. In International Conference on Machine Learning, pages 21450–21474. PMLR, 2023. 19

Haohe Liu, Yi Yuan, Xubo Liu, Xinhao Mei, Qiuqiang Kong, Qiao Tian, Yuping Wang, Wenwu Wang, Yuxuan Wang, and Mark D Plumbley. Audioldm 2: Learning holistic audio generation with self-supervised pretraining. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2024b. 24

Shansong Liu, Atin Sakkeer Hussain, Chenshuo Sun, and Ying Shan. Music understanding llama: Advancing text-to-music generation with question answering and captioning. In ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 286–290. IEEE, 2024c. 19

Zhuang Liu, Hanzi Mao, Chao-Yuan Wu, Christoph Feichtenhofer, Trevor Darrell, and Saining Xie. A convnet for the 2020s. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 11976–11986, 2022. 5

Zihan Liu, Yang Chen, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Acemath: Advancing frontier math reasoning with post-training and reward modeling. arXiv preprint arXiv:2412.15084, 2024d. 20

Zihan Liu, Shuangrui Ding, Zhixiong Zhang, Xiaoyi Dong, Pan Zhang, Yuhang Zang, Yuhang Cao, Dahua Lin, and Jiaqi Wang. Songgen: A single stage auto-regressive transformer for text-to-song generation. arXiv preprint arXiv:2502.13128, 2025b. 19

Zihan Liu, Zhuolin Yang, Yang Chen, Chankyu Lee, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Acereason-nemotron 1.1: Advancing math and code reasoning through sft and rl synergy. ICLR, 2026. 20

Ke-Han Lu, Zhehuai Chen, Szu-Wei Fu, Chao-Han Huck Yang, Sung-Feng Huang, Chih-Kai Yang, Chee-En Yu, Chun-Wei Chen, Wei-Chih Chen, Chien-yu Huang, et al. Desta2. 5-audio: Toward general-purpose large audio language model with self-generated cross-modal alignment. IEEE Transactions on Audio, Speech and Language Processing, 2026. 18

Minh-Thang Luong, Dawsen Hwang, Hoang H Nguyen, Golnaz Ghiasi, Yuri Chervonyi, Insuk Seo, Junsu Kim, Garrett Bingham, Jonathan Lee, Swaroop Mishra, et al. Towards robust mathematical reasoning. In Proceedings of the 2025 Conference on Empirical Methods in Natural Language Processing, pages 35406–35430, 2025. 20

Yinghao Ma, Anders ∅land, Anton Ragni, Bleiz MacSen Del Sette, Charalampos Saitis, Chris Donahue, Chenghua Lin, Christos Plachouras, Emmanouil Benetos, Elona Shatri, et al. Foundation models for music: A survey. arXiv preprint arXiv:2408.14340, 2024. 19

Ziyang Ma, Yinghao Ma, Yanqiao Zhu, Chen Yang, Yi-Wen Chao, Ruiyang Xu, Wenxi Chen, Yuanzhe Chen, Zhuo Chen, Jian Cong, et al. Mmar: A challenging benchmark for deep reasoning in speech, audio, music, and their mix. arXiv preprint arXiv:2505.13032, 2025. 16, 24

MAA. American Invitational Mathematics Examination - AIME 2025, 2025. 20

MAA. American Invitational Mathematics Examination - AIME 2026, 2026. 20

Navonil Majumder, Chia-Yu Hung, Deepanway Ghosal, Wei-Ning Hsu, Rada Mihalcea, and Soujanya Poria. Tango 2: Aligning diffusion-based text-to-audio generations through direct preference optimization. arXiv preprint arXiv:2404.09956, 2024. 19, 24

Ilaria Manco, Benno Weck, Seungheon Doh, Minz Won, Yixiao Zhang, Dmitry Bogdanov, Yusong Wu, Ke Chen, Philip Tovstogan, Emmanouil Benetos, Elio Quinton, György Fazekas, and Juhan Nam. The song describer dataset: a corpus of audio captions for music-and-language evaluation. In Machine Learning for Audio Workshop at NeurIPS 2023, 2023. 12, 24

Fabian Mentzer, David Minnen, Eirikur Agustsson, and Michael Tschannen. Finite scalar quantization: Vq-vae made simple. arXiv preprint arXiv:2309.15505, 2023. 5, 18

Mike A Merrill, Alexander G Shaw, Nicholas Carlini, Boxuan Li, Harsh Raj, Ivan Bercovich, Lin Shi, Jeong Yeon Shin, Thomas Walshe, E Kelly Buchanan, et al. Terminal-bench: Benchmarking agents on hard, realistic tasks in command line interfaces. arXiv preprint arXiv:2601.11868, 2026. 22

Tu Anh Nguyen, Benjamin Muller, Bokai Yu, Marta R Costa-Jussa, Maha Elbayad, Sravya Popuri, Christophe Ropers, Paul-Ambroise Duquenne, Robin Algayres, Ruslan Mavlyutov, et al. Spirit-lm: Interleaved spoken and written language model. Transactions of the Association for Computational Linguistics, 13:30–52, 2025. 18

OpenAI. Introducing SWE-bench Verified, 2024. 22

Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. Bleu: a method for automatic evaluation of machine translation. In Proceedings of the 40th annual meeting of the Association for Computational Linguistics, pages 311–318, 2002. 15, 23

Valentina Pyatkin, Saumya Malik, Victoria Graf, Hamish Ivison, Shengyi Huang, Pradeep Dasigi, Nathan Lambert, and Hanna Hajishirzi. Generalizing verifiable instruction following. Advances in Neural Information Processing Systems, 38, 2026. 21

Qwen-Team. Qwen3.5: Accelerating Productivity with Native Multimodal Agents, February 2026. URL https://qwen.ai/blog?id=qwen3.5.2

Alec Radford, Jong Wook Kim, Tao Xu, Greg Brockman, Christine McLeavey, and Ilya Sutskever. Robust speech recognition via large-scale weak supervision, 2022. URL https://arxiv.org/abs/2212.04356.5, 18, 19, 23

Aditya Ramesh, Mikhail Pavlov, Gabriel Goh, Scott Gray, Chelsea Voss, Alec Radford, Mark Chen, and Ilya Sutskever. Zero-shot text-to-image generation. In International conference on machine learning, pages 8821–8831. Pmlr, 2021. 19

Ricardo Rei, Craig Stewart, Ana C Farinha, and Alon Lavie. Comet: A neural framework for mt evaluation. In Proceedings of the 2020 conference on empirical methods in natural language processing (emnlp), pages 2685–2702, 2020. 15, 23

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. In First Conference on Language Modeling, 2024. 21

Robin Rombach, Andreas Blattmann, Dominik Lorenz, Patrick Esser, and Björn Ommer. High-resolution image synthesis with latent diffusion models. In Proceedings of the IEEE/CVF conference on computer vision and pattern recognition, pages 10684–10695, 2022. 19

Rajarshi Roy, Jonathan Raiman, Sang-gil Lee, Teodor-Dumitru Ene, Robert Kirby, Sungwon Kim, Jaehyeon Kim, and Bryan Catanzaro. Personaplex: Voice and role control for full duplex conversational speech models. ICASSP, 2026. 18

Paul K Rubenstein, Chulayuth Asawaroengchai, Duc Dung Nguyen, Ankur Bapna, Zalán Borsos, Félix de Chaumont Quitry, Peter Chen, Dalia El Badawy, Wei Han, Eugene Kharitonov, et al. Audiopalm: A large language model that can speak and listen. arXiv preprint arXiv:2306.12925, 2023. 18

S Sakshi, Utkarsh Tyagi, Sonal Kumar, Ashish Seth, Ramaneswaran Selvakumar, Oriol Nieto, Ramani Du-raiswami, Sreyan Ghosh, and Dinesh Manocha. Mmau: A massive multi-task audio understanding and reasoning benchmark. arXiv preprint arXiv:2410.19168, 2024. 16, 24

Monica Sekoyan, Nithin Rao Koluguri, Nune Tadevosyan, Piotr Zelasko, Travis Bartley, Nikolay Karpov, Jagadeesh Balam, and Boris Ginsburg. Canary-1b-v2 & parakeet-tdt-0.6 b-v3: Efficient and high-performance models for multilingual asr and ast. arXiv preprint arXiv:2509.14128, 2025. 15, 19, 23

Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-lm: Training multi-billion parameter language models using model parallelism. arXiv preprint arXiv:1909.08053, 2019. 2, 5, 11

Hubert Siuzdak. Vocos: Closing the gap between time-domain and fourier-based neural vocoders for high-quality audio synthesis. arXiv preprint arXiv:2306.00814, 2023. 6

Vaibhav Srivastav, Steven Zheng, Eric Bezzam, Eustache Le Bihan, Adel Moumen, and Sanchit Gandhi. Open asr leaderboard: Towards reproducible and transparent multilingual speech recognition evaluation. arXiv preprint arXiv:2510.06961, 2025. 15, 23

Aarohi Srivastava, Abhinav Rastogi, Abhishek Rao, Abu Awal Md Shoeb, Abubakar Abid, Adam Fisch, Adam R Brown, Adam Santoro, Aditya Gupta, Adrià Garriga-Alonso, et al. Beyond the imitation game: Quantifying and extrapolating the capabilities of language models. arXiv preprint arXiv:2206.04615, 2022. 23

Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V Le, Ed H Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them. arXiv preprint arXiv:2210.09261, 2022. 23

Changli Tang, Wenyi Yu, Guangzhi Sun, Xianzhao Chen, Tian Tan, Wei Li, Lu Lu, Zejun MA, and Chao Zhang. Salmonn: Towards generic hearing abilities for large language models. In The Twelfth International Conference on Learning Representations, 2024. 19

Hongxuan Tang, Hao Liu, and Xinyan Xiao. Ugen: Unified autoregressive multimodal model with progressive vocabulary learning. arXiv preprint arXiv:2503.21193, 2025. 17

Chameleon Team. Chameleon: Mixed-modal early-fusion foundation models. arXiv preprint arXiv:2405.09818, 2024. 9, 17, 18

Kimi Team, Tongtong Bai, Yifan Bai, Yiping Bao, SH Cai, Yuan Cao, Y Charles, HS Che, Cheng Chen, Guanduo Chen, et al. Kimi K2.5: Visual Agentic Intelligence. arXiv preprint arXiv:2602.02276, 2026. 2, 9, 18

Lyria Team, Antoine Caillon, Brian McWilliams, Cassie Tarakajian, Ian Simon, Ilaria Manco, Jesse Engel, Noah Constant, Yunpeng Li, Timo I Denk, et al. Live music models. arXiv preprint arXiv:2508.04651, 2025. 24

Qwen Team. Qwen3.5-omni technical report. arXiv preprint arXiv:2604.15804, 2026. 1, 2, 19

Thinking-Machines-Lab. Interaction models: A scalable approach to human-ai collaboration. Thinking Machines Lab: Connectionism, May 2026. doi: 10.64434/tml.20260511. https://thinkingmachines.ai/blog/interaction-models/. 2

Fei Tian, Xiangyu Tony Zhang, Yuxin Zhang, Haoyang Zhang, Yuxin Li, Daijiao Liu, Yayue Deng, Donghang Wu, Jun Chen, Liang Zhao, et al. Step-audio-r1 technical report. arXiv preprint arXiv:2511.15848, 2025. 4, 19, 23, 24

Jinchuan Tian, Sang-gil Lee, Zhifeng Kong, Sreyan Ghosh, Arushi Goel, Chao-Han Huck Yang, Wenliang Dai, Zihan Liu, Hanrong Ye, Mohammad Watanabe, Shinji annd Shoeybi, Bryan Catanzaro, Rafael Valle, and Wei Ping. UALM: Unified Audio Language Model for Understanding, Generation and Reasoning. ICLR, 2026. 1, 5, 8, 13, 18, 19, 24

Minyang Tian, Luyu Gao, Shizhuo D Zhang, Xinan Chen, Cunwei Fan, Xuefei Guo, Roland Haas, Pan Ji, Kittithat Krongchon, Yao Li, et al. Scicode: A research coding benchmark curated by scientists. Advances in Neural Information Processing Systems, 37:30624–30650, 2024. 20

Shengbang Tong, David Fan, John Nguyen, Ellis Brown, Gaoyue Zhou, Shengyi Qian, Boyang Zheng, Théophane Vallaeys, Junlin Han, Rob Fergus, et al. Beyond language modeling: An exploration of multimodal pretraining. arXiv preprint arXiv:2603.03276, 2026. 9, 18

Aaron Van Den Oord, Oriol Vinyals, et al. Neural discrete representation learning. Advances in neural information processing systems, 30, 2017. 18

Boxin Wang, Chankyu Lee, Nayeon Lee, Sheng-Chieh Lin, Wenliang Dai, Yang Chen, Yangyi Chen, Zhuolin Yang, Zihan Liu, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nemotron-Cascade: Scaling Cascaded Reinforcement Learning for General-Purpose Reasoning Models. 2025a. 6, 10

Chengyi Wang, Sanyuan Chen, Yu Wu, Ziqiang Zhang, Long Zhou, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, et al. Neural codec language models are zero-shot text to speech synthesizers. arXiv preprint arXiv:2301.02111, 2023a. 18

Dingdong Wang, Junan Li, Jincenzi Wu, Dongchao Yang, Xueyuan Chen, Tianhua Zhang, and Helen Meng. Mmsu: A massive multi-task spoken language understanding and reasoning benchmark. arXiv preprint arXiv:2506.04779, 2025b. 16, 24

Lean Wang, Huazuo Gao, Chenggang Zhao, Xu Sun, and Damai Dai. Auxiliary-loss-free load balancing strategy for mixture-of-experts. arXiv preprint arXiv:2408.15664, 2024a. 8

Tianrui Wang, Long Zhou, Ziqiang Zhang, Yu Wu, Shujie Liu, Yashesh Gaur, Zhuo Chen, Jinyu Li, and Furu Wei. Viola: Unified codec language models for speech recognition, synthesis, and translation. arXiv preprint arXiv:2305.16107, 2023b. 18

Xiaofei Wang, Manthan Thakker, Zhuo Chen, Naoyuki Kanda, Sefik Emre Eskimez, Sanyuan Chen, Min Tang, Shujie Liu, Jinyu Li, and Takuya Yoshioka. Speechx: Neural codec language model as a versatile speech transformer. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 2024b. 18

Xingyao Wang, Boxuan Li, Yufan Song, Frank F. Xu, Xiangru Tang, Mingchen Zhuge, Jiayi Pan, Yueqi Song, Bowen Li, Jaskirat Singh, Hoang H. Tran, Fuqiang Li, Ren Ma, Mingzhang Zheng, Bill Qian, Yanjun Shao, Niklas Muennighoff, Yizhe Zhang, Binyuan Hui, Junyang Lin, Robert Brennan, Hao Peng, Heng Ji, and

Graham Neubig. Openhands: An open platform for AI software developers as generalist agents. In The Thirteenth International Conference on Learning Representations, 2025c. URL https://openreview.net/forum?id=OJd3ayDDoF.22

Xinlong Wang, Xiaosong Zhang, Zhengxiong Luo, Quan Sun, Yufeng Cui, Jinsheng Wang, Fan Zhang, Yueze Wang, Zhen Li, Qiying Yu, et al. Emu3: Next-token prediction is all you need. arXiv preprint arXiv:2409.18869, 2024c. 17

Xinsheng Wang, Mingqi Jiang, Ziyang Ma, Ziyu Zhang, Songxiang Liu, Linqin Li, Zheng Liang, Qixi Zheng, Rui Wang, Xiaoqin Feng, et al. Spark-tts: An efficient llm-based text-to-speech model with single-stream decoupled speech tokens. arXiv preprint arXiv:2503.01710, 2025d. 18

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. arXiv preprint arXiv:2406.01574, 2024d. 20

Minz Won, Yun-Ning Hung, and Duc Le. A foundation model for music informatics. In ICASSP 2024-2024 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1226–1230. IEEE, 2024. 19

Boyong Wu, Chao Yan, Chen Hu, Cheng Yi, Chengli Feng, Fei Tian, Feiyu Shen, Gang Yu, Haoyang Zhang, Jingbei Li, et al. Step-audio 2 technical report. arXiv preprint arXiv:2507.16632, 2025a. 1, 19

Junfeng Wu, Yi Jiang, Chuofan Ma, Yuliang Liu, Hengshuang Zhao, Zehuan Yuan, Song Bai, and Xiang Bai. Liquid: Language models are scalable and unified multi-modal generators. International Journal of Computer Vision, 134(1):39, 2026. 17

Yecheng Wu, Zhuoyang Zhang, Junyu Chen, Haotian Tang, Dacheng Li, Yunhao Fang, Ligeng Zhu, Enze Xie, Hongxu Yin, Li Yi, et al. Vila-u: a unified foundation model integrating visual understanding and generation. In International Conference on Learning Representations, volume 2025, pages 93620–93638, 2025b. 17

Yusong Wu, Ke Chen, Tianyu Zhang, Yuchen Hui, Taylor Berg-Kirkpatrick, and Shlomo Dubnov. Large-scale contrastive language-audio pretraining with feature fusion and keyword-to-caption augmentation. In ICASSP 2023-2023 IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP), pages 1–5. IEEE, 2023. 19

Jinheng Xie, Weijia Mao, Zechen Bai, David Junhao Zhang, Weihao Wang, Kevin Qinghong Lin, Yuchao Gu, Zhijie Chen, Zhenheng Yang, and Mike Zheng Shou. Show-o: One single transformer to unify multimodal understanding and generation. In International Conference on Learning Representations, volume 2025, pages 28240–28264, 2025. 18

Jin Xu, Zhifang Guo, Jinzheng He, Hangrui Hu, Ting He, Shuai Bai, Keqin Chen, Jialin Wang, Yang Fan, Kai Dang, et al. Qwen2.5-omni technical report. arXiv preprint arXiv:2503.20215, 2025a. 1, 18, 19, 23

Jin Xu, Zhifang Guo, Hangrui Hu, Yunfei Chu, Xiong Wang, Jinzheng He, Yuxuan Wang, Xian Shi, Ting He, Xinfa Zhu, et al. Qwen3-omni technical report. arXiv preprint arXiv:2509.17765, 2025b. 1, 2, 18, 19, 23, 24

An Yang, Anfeng Li, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Gao, Chengen Huang, Chenxu Lv, et al. Qwen3 technical report. arXiv preprint arXiv:2505.09388, 2025. 2

Dongchao Yang, Songxiang Liu, Rongjie Huang, Jinchuan Tian, Chao Weng, and Yuexian Zou. Hifi-codec: Group-residual vector quantization for high fidelity audio codec. arXiv preprint arXiv:2305.02765, 2023. 18

Dongchao Yang, Haohan Guo, Yuanyuan Wang, Rongjie Huang, Xiang Li, Xu Tan, Xixin Wu, and Helen Meng. Uniaudio 1.5: Large language model-driven audio codec is a few-shot audio task learner. Advances in Neural Information Processing Systems, 37:56802–56827, 2024. 19

Zhuolin Yang, Zihan Liu, Yang Chen, Wenliang Dai, Boxin Wang, Sheng-Chieh Lin, Chankyu Lee, Yangyi Chen, Dongfu Jiang, Jiafan He, Renjie Pi, Grace Lam, Nayeon Lee, Alexander Bukharin, Mohammad Shoeybi, Bryan Catanzaro, and Wei Ping. Nemotron-Cascade 2: Post-Training LLMs with Cascade RL and Multi-Domain On-Policy Distillation. 2026. 2, 4, 6, 7, 9, 10, 18, 20

Sen Ye, Mengde Xu, Shuyang Gu, Di He, Liwei Wang, and Han Hu. Understanding vs. generation: Navigating optimization dilemma in multimodal models. arXiv preprint arXiv:2602.15772, 2026. 17

Zhen Ye, Peiwen Sun, Jiahe Lei, Hongzhan Lin, Xu Tan, Zheqi Dai, Qiuqiang Kong, Jianyi Chen, Jiahao Pan, Qifeng Liu, et al. Codec does matter: Exploring the semantic shortcoming of codec for audio language model. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 39, pages 25697–25705, 2025a. 5, 18

Zhen Ye, Xinfa Zhu, Chi-Min Chan, Xinsheng Wang, Xu Tan, Jiahe Lei, Yi Peng, Haohe Liu, Yizhu Jin, Zheqi Dai, et al. Llasa: Scaling train-time and inference-time compute for llama-based speech synthesis. arXiv preprint arXiv:2502.04128, 2025b. 5, 18

Neil Zeghidour, Alejandro Luebs, Ahmed Omran, Jan Skoglund, and Marco Tagliasacchi. Soundstream: An end-to-end neural audio codec. IEEE/ACM Transactions on Audio, Speech, and Language Processing, 30:495–507, 2021. 5, 18

Dong Zhang, Shimin Li, Xin Zhang, Jun Zhan, Pengyu Wang, Yaqian Zhou, and Xipeng Qiu. Speechgpt: Empowering large language models with intrinsic cross-modal conversational abilities. In Findings of the Association for Computational Linguistics: EMNLP 2023, pages 15757–15773, 2023a. 18

Dong Zhang, Gang Wang, Jinlong Xue, Kai Fang, Liang Zhao, Rui Ma, Shuhuai Ren, Shuo Liu, Tao Guo, Weiji Zhuang, et al. Mimo-audio: Audio language models are few-shot learners. arXiv preprint arXiv:2512.23808, 2025a. 1, 18, 19, 23, 24

Jihai Zhang, Tianle Li, Linjie Li, Zhengyuan Yang, and Yu Cheng. Are unified vision-language models necessary: Generalization across understanding and generation. arXiv preprint arXiv:2505.23043, 2025b. 17

Xin Zhang, Dong Zhang, Shimin Li, Yaqian Zhou, and Xipeng Qiu. Speechtokenizer: Unified speech tokenizer for speech language models. In International Conference on Learning Representations, volume 2024, pages 31798–31818, 2024. 18

Ziqiang Zhang, Long Zhou, Chengyi Wang, Sanyuan Chen, Yu Wu, Shujie Liu, Zhuo Chen, Yanqing Liu, Huaming Wang, Jinyu Li, et al. Speak foreign languages with your own voice: Cross-lingual neural codec language modeling. arXiv preprint arXiv:2303.03926, 2023b. 18

Chunting Zhou, Lili Yu, Arun Babu, Kushal Tirumala, Michihiro Yasunaga, Leonid Shamis, Jacob Kahn, Xuezhe Ma, Luke Zettlemoyer, and Omer Levy. Transfusion: Predict the next token and diffuse images with one multi-modal model. In International Conference on Learning Representations, volume 2025, pages 6446–6469, 2025. 18

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023. 21

Xianwei Zhuang, Yuxin Xie, Yufan Deng, Liming Liang, Jinghan Ru, Yuguo Yin, and Yuexian Zou. Vargpt: Unified understanding and generation in a visual autoregressive multimodal large language model. arXiv preprint arXiv:2501.12327, 2025. 17
