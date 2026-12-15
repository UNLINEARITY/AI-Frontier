# Cohere Transcribe 2 Nano

[Official source](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)

## Cohere Transcribe 2 Nano

Cohere Transcribe 2 Nano is an open-weight 450M-parameter speech recognition (ASR) model for 14 languages. It adds word-level timestamps, detects the spoken language, and can produce either verbatim (as spoken) or clean transcripts. It is also a forced aligner.

a FastConformer encoder (with rotary position embeddings, QK normalization, SwiGLU and RMSNorm) extracts acoustic representations, and a lightweight Transformer decoder with grouped-query attention generates the tokens. Two small heads on the encoder time the words.

supervised cross-entropy on output tokens, trained from scratch; Bayes-risk CTC and binary cross-entropy for the two timestamp heads

Trained on 14 languages: European: English, French, German, Italian, Spanish, Portuguese, Greek, Dutch, Polish APAC: Chinese (Mandarin), Japanese, Korean, Vietnamese MENA: Arabic

Cohere Transcribe 2 Nano is supported natively in 🤗 Transformers, starting from v5.27.0 (requires Python 3.11+), the simplest way to run the model offline. For online serving or high-throughput batched offline inference, see Serving and high-throughput inference below.

Cohere Transcribe 2 Nano is the fastest model in the family, suited to on-device use, low-latency workloads, and high-volume serving. At 450M parameters (a quarter the size of Cohere Transcribe (03-2026)), it improves on the previous 2B release across our benchmark suite, including on average across all 14 languages on FLEURS (4.51% vs. 5.33%), and sits on the open-weight accuracy–throughput Pareto frontier. On one H100 in vLLM, it transcribes long audio at 8,120 RTFx, and 6,115 RTFx with word timestamps (6.6× the fastest competing open timestamp pipeline). A single encoder pass handles transcription, word-level timing, and standalone forced alignment, matching the 2B model's timing accuracy while staying accurate on far-field, noisy, accented, and long-form speech. It also rarely hallucinates on non-speech audio (0.61% on HushBench, down from 48.71% in 03-2026).

No native streaming. The model transcribes offline audio rather than streaming token by token. Small-batch latency is low (0.14 s for 60 s of audio on one B200 with fast-gpu-asr for the 2B model), and vLLM supports VAD-segmented streaming over WebSockets.

No speaker diarization. The model does not attribute words to speakers; pair it with an external diarization model for multi-speaker audio.

Word timestamp evaluation scope and serving resolution. Word timing has been evaluated on English, French, and Dutch only. In vLLM, timestamps come from the 80 ms CTC head rather than the 10 ms boundary head (well suited to subtitles and audio citations; use transformers when you need full 10 ms precision).

Code-switching. On mixed-language speech, Cohere Transcribe 2 Nano makes more than twice as many errors as Cohere Transcribe 2 (14.91% vs. 7.05% WER on SwitchLingua). Use the 2B model if your audio frequently switches between languages.
