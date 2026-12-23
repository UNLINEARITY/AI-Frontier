# Qwen-Audio-3.1-ASR Technical Report

[Official source](https://arxiv.org/abs/2610.28711)

## Abstract

We present Qwen-Audio-3.1-ASR, a family of audio-language models that builds upon its predecesor Qwen-Audio-3.0-ASR with improved speech recognition and expanded capabilities in speaker-diarized transcription and general audio under- standing. The family retains support for 30 languages and 16 Chinese dialects, together with instruction-controlled capabilities including historical-context con- ditioning, hierarchical hotword customization, and native transcription polishing. Speaker-diarized ASR produces structured outputs containing speaker labels, times- tamps, and recognized text, maintaining consistent speaker labels across turns and the representation of overlapping speech. The general audio understanding ca- pabilities cover audio-, speech-, and music-captioning, temporal grounding and sound event detection, as well as audio question answering and multiple-choice reasoning. These tasks broaden the application scope from recognizing spoken words to interpreting speakers, acoustic events, and their temporal relations. To accommodate different deployment requirements, the family includes variants for asynchronous file transcription, low-latency streaming, interactive voice input, and non-streaming recognition, with speaker-diarized transcription and general audio understanding available in certain variants. Evaluations span conventional ASR, multilingual and dialectal speech, speaker-diarized transcription, and general audio understanding, demonstrating the capabilities of the Qwen-Audio-3.1-ASR family across transcription and broader audio analysis tasks.

![Figure 1](../../figures/qwen/qwen-audio-3-1-asr/figure-01.png)

Figure 1: Performance overview of Qwen-Audio-3.1-ASR on selected benchmarks. (a) Multi- lingual ASR: unweighted mean of language-specific CER or WER (%) across seven languages in GigaSpeechBench. (b) Speaker-diarized ASR: unweighted mean cpWER (%) across AISHELL-4,

p. 1

![Figure 2](../../figures/qwen/qwen-audio-3-1-asr/figure-02.png)

Figure 2: Overview of Qwen-Audio-3.1-ASR and its capabilities. The model family supports multilingual and dialectal speech recognition, user-selectable dialect transcription or translation into Chinese, long-audio context and domain entity recognition, hierarchical hotword customization, and

p. 2

![Figure 3](../../figures/qwen/qwen-audio-3-1-asr/figure-03.png)

Figure 3: Overview of the instruction-controlled decoding workflow of Qwen-Audio-3.1-ASR.

p. 4

![Figure 7](../../figures/qwen/qwen-audio-3-1-asr/figure-04.png)

Figure 7: The FunVerl asynchronous RL framework. Audio preprocessing and vLLM rollout generation produce candidate responses, task-specific rewards score the responses, and the Megatron trainer updates the policy using GRPO. A trajectory queue decouples generation from optimization,

p. 12
