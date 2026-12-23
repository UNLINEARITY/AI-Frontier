# NVIDIA-Nemotron-3.5-Transcribe-30B-A4B model card

[Official source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8)

## NVIDIA-Nemotron-3.5-Transcribe-30B-A4B-FP8

Nemotron 3.5 Transcribe is an open-weight, offline speech and audio model for transcription in 40 languages, with support for recordings up to one hour and a 65,536-token context. Its hybrid mixture-of-experts architecture activates approximately 4.3B parameters, including the audio encoder, and it is released in BF16, FP8, and NVFP4 precision.

NVIDIA Nemotron-3.5-Transcribe is an offline speech and audio model that processes recordings, together with text instructions and optional context, into text responses.

NVIDIA developed this Speech-Augmented Language Model (SALM) for multilingual transcription, speech translation, contextual transcription, speaker-attributed transcription, rich transcription, timestamp prediction, language identification, and audio question answering. The training mixture also includes a small amount of text instruction following and PII tagging/redaction tasks.

This model is ready for commercial or non-commercial use.

![Nemotron 3.5 Transcribe overview: one speech LLM transcribes a recording in the style selected by the instruction](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/a7/a7a120da10970753a539fc8426238bab866725ce75cf4e2b54d3a5dd75948efc.png)

![Throughput versus median request latency of the Nemotron Transcribe NIM on one RTX PRO 6000 Blackwell Server Edition GPU for BF16, FP8, and NVFP4 with and without speculative decoding](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/6d/6da08005d04388bace9ada9219d54dcf60296bbbbb91d8601205ec7b5eb1479f.png)

![Architecture of Nemotron 3.5 Transcribe: a Parallel Expert Encoder with ASR and diarization branches feeds the hybrid Mamba-Transformer MoE language model, with MTP and CTC timestamp heads](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/bc/bcf8a0ae24191ed08feede766aedb2cca1431dd389badc8c691f6d85c4cad712.png)
