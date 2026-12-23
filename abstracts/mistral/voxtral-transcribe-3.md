# Voxtral Transcribe 3: Under the hood.

[Official source](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/)

## Voxtral Transcribe 3: Under the hood.

In this blog post, we cover the architecture and training methods behind Voxtral Transcribe 3 and Voxtral Transcribe Realtime 3, a family of speech recognition models that achieve state-of-the-art transcription and diarization scores. We present our evaluation methodology for multilingual transcription in over 50 languages, including details on our multilingual normalizer which we open-source to the community. For diarization, we highlight shortcomings in existing timing-based metrics and motivate the use of transcription-based ones, for which Voxtral Transcribe 3 achieves leading results. Finally, we present results on context biasing, both for keyphrases and free-form text, as well as end-of-turn detection for agentic applications.

Voxtral Transcribe 3 represents a significant improvement across transcription, diarization and context biasing capabilities. The supported list of languages is expanded to 53, including 22 official EU languages and many low-resource Asian and Indic languages

The Small version is built on Mistral Small 4 and achieves state-of-the-art results across both transcription and diarization. The Mini variant is built on Ministral 3B, enabling fast and accurate transcriptions on audios up to 60 minutes at a price of $0.003/min. Both models support context-biasing, enabling them to be used in production settings with domain-specific vocabulary.

The figure below shows the architecture of the Transcribe model (a) and Transcribe Realtime (b). Both family of models use language decoders initialized from a text backbone. Mini and Small are initialized from Ministral 3B and Mistral Small 4, respectively.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f4/f4587c870445f3993ba1febef285518c1d3eaa153e8fe18c1ca880ed0b8310a7.png)

Figure below shows the trade-off between false cut-off rate and latency on the LiveKit benchmark. These curves are obtained by sweeping the Semantic VAD probabilities and recording the false cut-off and latency at each point.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/28/28cc576ce32484dae31ad4ef3e8540d9651e3f91a98574730017209ca9154127.png)
