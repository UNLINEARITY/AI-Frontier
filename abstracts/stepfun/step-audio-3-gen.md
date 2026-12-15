# StepAudio 3 Gen Technical Report

[Official source](https://arxiv.org/abs/2609.12945)

## Abstract

We introduce StepAudio 3 Gen, a general-purpose audio generation model that supports zero-shot text-to-speech (TTS), voice design, vocal generation, sound effects, music, vibe speech, and mixtures of multiple audio types within a unified framework. At its core, StepAudio 3 Gen is a discrete autoregressive generator that models audio directly over residual vector quantization (RVQ) tokens, departing from the diffusion Transformer-based continuous generation paradigm prevalent in recent general audio models. Its StepAudio Tokenizer represents general audio at 12.5 Hz in a shared 16 × 2048 residual code space, jointly quantizing semantic and waveform-level acoustic features so that each code layer preserves both types of information. For generation, the backbone predicts the first codebook along the time axis using autoregressive modeling, while a lightweight causal Transformer completes the remaining fifteen codebooks along the codebook axis. Our study further identifies three key design principles: (1) interference-aware progressive pretraining for acquiring audio capabilities while preserving the textual abilities of the large language model, (2) RVQ Adaptor for effectively incorporating multi-codebook acoustic representations, and (3) discrete autoregressive modeling over a shared representation across general audio domains. With progressive pretraining, multi-task instruction training, and supervised fine-tuning, StepAudio 3 Gen achieves state-of-the-art performance on both TTS and voice design, while retaining strong generation capabilities across speech, vocals, sound effects, and music. Audio samples are available at https://stepaudiollm.github.io/step-audio-3-gen/.

## Model Architecture

Our model has two components: the StepAudio Tokenizer, which discretizes audio from the supported domains into 12.5 Hz RVQ codes and reconstructs 24 kHz waveforms from them, and an LLM backbone that treats these codes as an extension of its vocabulary and models text and audio in one autoregressive stream. Generation is thus next-token prediction over the joint text–audio sequence, with the tokenizer’s decoder turning the predicted codes back into sound. 2.1 StepAudio Tokenizer StepAudio Tokenizer is a 12.5 Hz audio tokenizer that discretizes speech, music, and general audio into a single shared multi-codebook space and reconstructs waveforms at 24 kHz.

p. 3

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/1c/1c3e8e8f5525aa3ef4f002611c5c6a94ea82e9a54f9c2a4e8e119196799d9717.png)

Figure 1: Overview of the StepAudio 3 Gen architecture. At each audio frame, the LLM predicts c0, and the RVQ Code Predictor conditions on the LLM hidden state and c0 to predict c1, . . . , c15. All sixteen codes form the full RVQ frame used for waveform decoding. ⊕denotes element-wise addition: at audio positions, the RVQ Adaptor output is added to the corresponding token embedding (§2.2).

p. 4

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/61/615f8a5030138d793dc2ac6a6510db943fb4800e5aa5435fed4b9ef8d8dc61a2.png)

Figure 2: Human evaluation on the Chinese human-likeness test set.

p. 12
