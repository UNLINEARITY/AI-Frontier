# Cohere Transcribe 2

[Official source](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)

## Cohere Transcribe 2

Cohere Transcribe 2 is an open-weight 2B-parameter speech recognition (ASR) model for 14 languages, and the successor to cohere-transcribe-03-2026. It adds word-level timestamps, detects the spoken language, and can produce either verbatim (as spoken) or clean transcripts. It is also a forced aligner.

Its smaller sibling, Cohere Transcribe 2 Nano, has 450M parameters and the same features.

Developed by: Cohere and Cohere Labs.

a FastConformer encoder (with rotary position embeddings, QK normalization, SwiGLU and RMSNorm) extracts acoustic representations, and a lightweight Transformer decoder with grouped-query attention generates the tokens. Two small heads on the encoder time the words.

audio waveform → log-Mel spectrogram. Files and URLs are resampled to 16 kHz when loaded, and multi-channel audio is averaged to mono.

Cohere Transcribe 2 is supported natively in 🤗 Transformers, starting from v5.27.0 (requires Python 3.11+), the simplest way to run the model offline. For online serving or high-throughput batched offline inference, see Serving and high-throughput inference below.

The audio can be a path, a URL or a 16 kHz mono array, or a list of them. Audio longer than 35 s is split automatically at quiet points and rejoined via audio_chunk_index. language is one of the 14 language codes (ar, de, el, en, es, fr, it, ja, ko, nl, pl, pt, vi, zh), or None to let the model detect it. Decoding is greedy unless you pass num_beams to generate.

Times are in seconds. With return_word_timestamp_logits=True instead, you get timestamps at an 80 ms resolution, as the vLLM integration serves them. Chinese and Japanese are timed token by token, and the other languages word by word. Word timestamps need greedy or sampled decoding with one sequence per input.

The audio can be of any length, and the transcript should cover all of its speech. Words that can't be aligned, such as the end of a transcript that runs past the audio, are left out of chunks and listed in unaligned_words (with alignment_error explaining why). Use model.get_word_timestamp_logits(encoder_outputs) instead for 80 ms CTC-only alignment.

Pass a list of audio to transcribe a batch. With language=None, the model detects the language of each clip without outputting a language label. On clips of 4 s or longer, auto mode matches passing the language explicitly and can help on code-switched or dialectal speech; on clips under 4 s, pass the language when you know it. language also takes a list with one code (or None) per audio.

transcript_mode="verbatim", the default, keeps fillers such as "uh" and repeated words. transcript_mode="clean" leaves them out, which suits dictation.

To serve Cohere Transcribe 2 behind an OpenAI-compatible /v1/audio/transcriptions API, use the CohereLabs/cohere-transcribe-2.0-vllm repository. It holds the same weights in vLLM's layout, along with the Docker image, tuned server flags, and curl examples. On one H100, vLLM reaches 4,310 RTFx on long audio, or 3,969 RTFx with 80 ms word timestamps.

For batched offline transcription on NVIDIA GPUs, fast-gpu-asr runs Cohere Transcribe 2 with continuous batching, FP8 encoder GEMMs (using fp8_scales.safetensors from this repository), and CUDA graphs with a custom decode-attention kernel.

At release, Cohere Transcribe 2 is the most accurate open model on the Open ASR Leaderboard, third overall behind two commercial APIs, and it leads the Far-field ASR Leaderboard. Cohere Transcribe 2 Nano outperforms the previous release, Cohere Transcribe (03-2026), on average across all 14 languages with a quarter of the parameters. On the FA-Bench leaderboard by Olewave, the two models take the top two places in forced alignment and in timing their own transcripts, and on the Nyra Speech Timing Benchmark they time their own transcripts more accurately than every other ASR system. In pairwise human preference evaluations on English audio, raters preferred Cohere Transcribe 2 to Cohere Transcribe (03-2026) in 70.8% of comparisons.

Automatic language detection on short clips. With language=None, the model does not return the predicted language label. On clips of 4 s or longer, auto mode matches passing the language explicitly and can help on code-switched and dialectal speech (up to 5.83 pp lower WER on SwitchLingua Arabic–English and 2.30 pp lower on dialectal Arabic). On shorter clips, error rates rise (+0.90 pp for 2B and +2.29 pp for Nano on Common Voice clips under 3 s, mostly from transcribing a word or two in another language). Pass language explicitly on short utterances when you know it, and merge VAD segments shorter than 4 s.
