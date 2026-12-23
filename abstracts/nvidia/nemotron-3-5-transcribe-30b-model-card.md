# NVIDIA-Nemotron-3.5-Transcribe-30B-A4B model card

[Official source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8)

## NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8

Nemotron 3.5 Transcribe is an open-weight, offline speech and audio model for transcription in 40 languages, with support for recordings up to one hour and a 65,536-token context. Its hybrid mixture-of-experts architecture activates approximately 4.3B parameters, including the audio encoder, and it is released in BF16, FP8, and NVFP4 precision.

NVIDIA Nemotron-3.5-Transcribe is an offline speech and audio model that processes recordings, together with text instructions and optional context, into text responses.

NVIDIA developed this Speech-Augmented Language Model (SALM) for multilingual transcription, speech translation, contextual transcription, speaker-attributed transcription, rich transcription, timestamp prediction, language identification, and audio question answering. The training mixture also includes a small amount of text instruction following and PII tagging/redaction tasks.

This model is ready for commercial or non-commercial use.

![Nemotron 3.5 Transcribe overview: one speech LLM transcribes a recording in the style selected by the instruction](../../figures/nvidia/nemotron-3-5-transcribe-30b-model-card/figure-01.png)

![Throughput versus median request latency of the Nemotron Transcribe NIM on one RTX PRO 6000 Blackwell Server Edition GPU for BF16, FP8, and NVFP4 with and without speculative decoding](../../figures/nvidia/nemotron-3-5-transcribe-30b-model-card/figure-02.png)

![Architecture of Nemotron 3.5 Transcribe: a Parallel Expert Encoder with ASR and diarization branches feeds the hybrid Mamba-Transformer MoE language model, with MTP and CTC timestamp heads](../../figures/nvidia/nemotron-3-5-transcribe-30b-model-card/figure-03.png)
