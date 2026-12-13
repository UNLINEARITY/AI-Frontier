# Cohere Transcribe Arabic

[Official source](https://huggingface.co/CohereLabs/cohere-transcribe-arabic-07-2026)

Cohere Transcribe Arabic is an open source 2B-parameter Arabic automatic speech recognition model for speech-to-text transcription. It is optimized for Arabic, Arabic Dialects, English, and Arabic-English code-switched speech.

Use it for Arabic ASR, Arabic audio transcription, dialectal Arabic speech recognition, and English speech-to-text. The model uses a Conformer encoder-decoder architecture and is supported natively in Transformers.

Based on the Cohere Transcribe architecture.

Developed by: Cohere and Cohere Labs. Point of Contact: Cohere Labs.

audio waveform → log-Mel spectrogram. Audio is automatically resampled to 16kHz if necessary during preprocessing. Similarly, multi-channel (stereo) inputs are averaged to produce a single channel signal.

a large Conformer encoder extracts acoustic representations, followed by a lightweight Transformer decoder for token generation

Cohere Transcribe Arabic is supported natively in transformers. This is the recommended way to use the model for offline inference. For online inference, see the vLLM integration example below.

Transcribe any audio file in a few lines:

For audio longer than the feature extractor's max_audio_clip_s, the feature extractor automatically splits the waveform into chunks.

The processor reassembles the per-chunk transcriptions using the returned audio_chunk_index.

The model also supports English. Specify language="en":

For production serving we recommend running via vLLM following the instructions below.

Open Universal Arabic ASR Leaderboard (as of 07.07.2026)

Link to the live leaderboard: Open Universal Arabic ASR Leaderboard.

For more details and results:

Technical blog post contains WERs and other quality metrics.

Announcement blog post for more information about the model.

Cohere Transcribe Arabic demonstrates strong transcription accuracy for Arabic and English. As a dedicated speech recognition model, it benefits from efficient inference via the Conformer encoder-decoder architecture.

Single language. The model performs best when remaining in-distribution of a single, pre-specified language. It does not feature explicit, automatic language detection and exhibits inconsistent performance on code-switched audio.

Timestamps/Speaker diarization. The model does not feature either of these.

Silence. Like most AED speech models, Cohere Transcribe Arabic is eager to transcribe, even non-speech sounds. The model benefits from prepending a noise gate or VAD (voice activity detection) model in order to prevent low-volume, floor noise from turning into hallucinations.

For errors or additional questions about details in this model card, contact labs@cohere.com or raise an issue.

We hope that the release of this model will make community-based research efforts into Arabic speech more accessible. This model is governed by an Apache 2.0 license.
