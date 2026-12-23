# LIVoice-Simul-4B model card

[Official source](https://huggingface.co/tencent/LIVoice-Simul-4B)

## LIVoice-Simul-4B

LIVoice-Simul-4B is a set of merged weights for end-to-end streaming speech-to-speech simultaneous translation between Chinese, English, Japanese, and Korean (10 translation directions). The model consumes source speech chunk by chunk, decides on its own when to translate, and generates target-language text together with 24 kHz speech conditioned on the source speaker's voice.

"4B" refers to the Thinker backbone (Qwen3.5-4B); the Talker uses a 0.6B architecture. This repository contains the model weights only. The inference code and the real-time WebSocket server are published in a separate code repository (see How to use).

LIVoice-Simul-4B is built for real-time cross-lingual voice communication. It covers four languages (Chinese, English, Japanese, and Korean), 5 language pairs, and 10 translation directions, and is jointly optimized for translation quality, latency, fluency of the translated speech, and preservation of the source voice.

The model connects a streaming audio encoder (Voxtral), a Thinker, a Talker, and a CosyVoice3 vocoder into a single end-to-end streaming simultaneous translation pipeline. It consumes input chunk by chunk, decides on its own whether to wait or translate, and produces target-language text and speech step by step.
