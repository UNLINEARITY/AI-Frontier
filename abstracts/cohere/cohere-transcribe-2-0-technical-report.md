# Cohere Transcribe 2.0: Robust Speech Recognition with Timestamps

[Official source](https://cohere.com/research/papers/cohere-transcribe-2-0-robust-speech-recognition-with-timestamps-2026-12-07)

## ABSTRACT

We introduce cohere-transcribe-2.0, a family of two open automatic speech recognition models with 2B and 0.5B parameters, supporting 14 languages and released under the Apache 2.0 license. The 2B model ranks first among open models (third overall) on the Open ASR Leaderboard and also leads on the Far-field ASR Leaderboard. Both models produce high-precision, robust word-level timestamps from the same forward pass as the transcription by upsampling the encoder’s frame out- put from an 80 ms resolution to a 10 ms resolution. Our timestamp prediction method also enables the encoder to operate as a standalone forced aligner. The model family tops the ranked FA-Bench leaderboard in both timestamping its own transcriptions and forced alignment. Both models addi- tionally support automatic language identification and controllable verbatim and clean transcription. Through a redesigned architecture, both models lie on the accuracy–throughput Pareto frontier for open ASR models. When serving with word timestamps in vLLM, the 2B and 0.5B models deliver 4.3× and 6.6× the throughput of the fastest competing open model.

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/68/68c397b3bec2979836a999ae6b48c252e584ca76c3b07ce6f9675b7f42477bcf.png)

Figure 3: Timestamp prediction in cohere-transcribe-2.0. Step 1 aligns the predicted or reference transcript on the 80 ms encoder grid with an auxiliary CTC head; optional Step 2 refines each boundary on a 10 ms grid (Section 2.2).

p. 4

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/fe/fe2d158f0a838f790c9f28163be68c10198b71c7864d387e8a2a51679a7fe743.png)

Figure 2: Open-weights batch-offline Pareto frontier: the Open ASR Leaderboard’s published 9-set average English short-form WER [1] against the fastest published RTFx implementation for each model on 1×H200 (competitor results at leaderboard version 1.18.0, 4 December 2026). Note that both axes use a log scale. All open-weights models on the leaderboard are shown, including those with non-commercial licenses, which have dashed outlines.

p. 2

![Figure 9](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/cd/cdfe86755ee6e722f7e8fd5ce9a30495e186c63e21cb4d78eafa5e9815a81f1d.png)

Figure 9: Online serving throughput on vLLM (RTFx, higher is better) for ASR and ASR+TS systems. Full results are in Table 10; see Section 3.3 and Appendix B for setup details.

p. 15

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/01/0118ed02a95db28c138e987e5b078f31afc20c6ac02c285250a13008b780648c.png)

Figure 1: cohere-transcribe-2.0 outperforms the best open competitors across a range of speech recognition capabilities and we are competitive on many of these capabilities with commercial systems. Highlights denote the best-performing model overall and the best-performing open model within the comparison set.

p. 1
