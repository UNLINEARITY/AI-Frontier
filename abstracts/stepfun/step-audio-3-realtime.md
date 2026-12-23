# StepAudio 3 Realtime Technical Report

[Official source](https://arxiv.org/abs/2609.14005)

## Abstract

Realtime spoken interaction demands deep reasoning, prompt responses, and fluid turn-taking. We present StepAudio 3 Realtime, an audio-language foundation model organized around a continuous listen-converse-think-act loop. Deep Perception captures rich acoustic cues to interpret user intent, while Seamless Duplex models synchronized audio streams to handle pauses, backchannels, and interruptions natu- rally. Crucially, we resolve the tension between deep deliberation and latency via Think-While-Speaking, executing private reasoning in parallel with spoken delivery. In reasoning mode, StepAudio 3 reaches a 73.0 macro average on StepAudioChat. With Think-While-Speaking, it achieves dialogue and reasoning performance com- parable to dedicated reasoning models while speaking in real time. Furthermore, an integrated Voice Agent handles asynchronous tool execution without disrupting the dialogue flow. StepAudio 3 Realtime achieves top-tier performance across key dimensions: an exceptional 90.6 on the MMSU benchmark, 98.9 Overall on the Artificial Analysis Full-Duplex Bench, and a 56.0% macro task-success rate on τ -Voice.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/54/54b34d9d9884a9a5c9180fd5514456052831a2ac7becfe10cb600ae318c57731.png)

Figure 1: Benchmark results for StepAudio 3 ASR Max and StepAudio 3 Realtime (blue), compared with baselines (gray). Lower is better for ASR error rates, and higher is better elsewhere. Dialogue averages eight dimensions, full duplex reports Overall, and τ-Voice averages three domains. See Tables 1 and 10.

p. 1

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/28/28d6f09c622c72876d10b95f0dfc4f200a0653bd526835ae2ad28c22d667d446.png)

Figure 2: Conversational loop of StepAudio 3 Realtime. User and model speech inform perception and floor management. Reasoning supports spoken responses and tool use, while returned tool results update the context for subsequent interaction.

p. 3

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/20/203d37da05bce93de061660fc3f4c97bafe2b99f1340fe153d9222a9a18cf39d.png)

Figure 3: System architecture of StepAudio 3 Realtime. The LLM decoder receives audio representations through the audio encoder and adapter, together with a separate text input. User and model audio form the two full-duplex streams, with generator output returning to the model audio stream. Waveforms are schematic.

p. 4

![Figure 7](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/3c/3c765c253dd1d590f9c792641d08e367618dd5641a4b68e185e7a8975fc4e8fb.png)

Figure 7: Overview of realtime thinking in StepAudio 3 Realtime. Adaptive Thinking routes each turn to an immediate or deliberate response, while MTP acceleration speeds up the private thinking used by deliberate turns.

p. 14
