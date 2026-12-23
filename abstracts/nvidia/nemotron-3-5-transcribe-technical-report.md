# Nemotron 3.5 Transcribe Technical Report

[Official source](https://research.nvidia.com/labs/nemotron/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B/)

## Abstract.

There is no single correct transcript of a recording: what counts as correct depends on who reads it and for what purpose, e.g., numbers in spoken or written form, verbatim or cleaned-up wording, or the script of code-switched speech. Conventional speech recognition systems fix one convention at training time, whereas speech-augmented language models (SALMs), which combine a speech encoder with a large language model (LLM), can be steered with natural language instructions. We present Nemotron 3.5 Transcribe, a SALM for such intelligent transcription. It couples a Transformer speech encoder and a frozen Nemotron 3 Diarization model with Nemotron 3.5 Lightning 30B-A3B, a hybrid Mamba–Transformer mixture-of-experts LLM, with approximately 4.3B active parameters. A single model performs verbatim, written-form, contextual, speaker- attributed, and rich transcription, speech translation, and spoken language identification in 40 languages, and returns speaker-attributed word-level timestamps on request. It also understands speech, sound, and music in support of transcription, but it is not a general-purpose assistant. We train it with a single supervised fine-tuning stage, followed by a short reinforcement learning stage. Nemotron 3.5 Transcribe achieves state-of- the-art accuracy on speaker-attributed ASR for overlapping multi-speaker speech and, to our knowledge, is the first SALM to outperform specialized cascaded systems on this task. It reaches a mean word error rate (WER) of 4.71% on the English and 4.62% on the multilingual Open ASR Leaderboard, the best among open-weights models, and given a list of expected entities, it reduces named-entity errors on ContextASR-Bench six-fold. We release the model in BF16, FP8, NVFP4, and GGUF versions under the OpenMDW-1.1 license, with a fine-tuning toolkit and agent skills in NeMo Speech.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/9c/9c0bfc5b05def88c3f06689acfa58641b4c0a1e8b9dd555aaf457564ef14a4b4.png)

Figure 1 | A single Nemotron 3.5 Transcribe checkpoint performs a variety of transcription tasks selected with a natural language instruction. The instructions shown are those used in our evaluation

p. 5

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/6f/6f5b34eaae80868469959ed6fea8eaa579becc0260e71c5fbd58e3d5df1493ea.png)

Figure 2 | Overview of Nemotron 3.5 Transcribe. Log-mel features of each 30-second audio chunk are processed by two branches of the Parallel Expert Encoder: a trainable Transformer ASR encoder

p. 6

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/41/41b46f9e5328f214744c4514dfb371e80e79dd8ef72538b11827ce88f6107b0f.png)

Figure 3 | Layer pattern of the Nemotron 3.5 Lightning 30B-A3B backbone. Attention layers make up fewer than 12% of the layers, which keeps the KV cache small for long audio prompts. The

p. 8

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/d2/d2c635f6d119a33ab0c7a8493d189b00fd27c37d5e9747b1ab55ee17733bf02a.png)

Figure 4 | Training pipeline of Nemotron 3.5 Transcribe. Supervised fine-tuning trains the ASR encoder, the projection, the full LLM including the MoE routers, and the MTP module jointly on a multi-task mixture; reinforcement learning then optimizes transcription accuracy with a word error rate reward.

p. 11
