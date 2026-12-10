# Cohere Transcribe 2.0: Robust Speech Recognition with Timestamps

[Official source](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07)

## ABSTRACT

We introduce cohere-transcribe-2.0, a family of two open automatic speech recognition models with 2B and 0.5B parameters, supporting 14 languages and released under the Apache 2.0 license. The 2B model ranks first among open models (third overall) on the Open ASR Leaderboard and also leads on the Far-field ASR Leaderboard. Both models produce high-precision, robust word-level timestamps from the same forward pass as the transcription by upsampling the encoder’s frame out- put from an 80 ms resolution to a 10 ms resolution. Our timestamp prediction method also enables the encoder to operate as a standalone forced aligner. The model family tops the ranked FA-Bench leaderboard in both timestamping its own transcriptions and forced alignment. Both models addi- tionally support automatic language identification and controllable verbatim and clean transcription. Through a redesigned architecture, both models lie on the accuracy–throughput Pareto frontier for open ASR models. When serving with word timestamps in vLLM, the 2B and 0.5B models deliver 4.3× and 6.6× the throughput of the fastest competing open model.
