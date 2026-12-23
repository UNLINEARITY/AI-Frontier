# Voxtral 3.1 audio model family in Public Preview

[Official source](https://docs.mistral.ai/resources/release-notes/2026-12-21-voxtral-3-1-audio-family)

## Voxtral 3.1 audio model family in Public Preview

Four Voxtral 3.1 audio models are now available in Public Preview across the Mistral API and AI Studio, upgrading both speech-to-text transcription and expressive text-to-speech.

Voxtral Mini Transcribe 3.1 (voxtral-mini-transcribe-3-1): fast, cost-effective offline transcription and diarization across 54 languages ($0.0035/Min). See the model page. Voxtral Mini Transcribe Realtime 3.1 (voxtral-mini-transcribe-realtime-3-1): sub-500ms realtime streaming transcription with end-of-turn detection and on-demand flush across 46 languages and dialects ($0.008/Min). See the model page. Voxtral Small Transcribe 3.1 (voxtral-small-transcribe-3-1): flagship offline transcription and diarization model with SOTA accuracy across 54 languages ($0.004/Min). See the model page. Voxtral Mini TTS 3.1 (voxtral-mini-tts-3-1): expressive text-to-speech across 39 languages and 50+ dialects with 43 preset voices, instant and professional voice cloning, and realtime streaming ($13/M Chars). See the model page.

Speech to text: multi-language candidate forcing (languages for 2 to 5 candidate languages), Cantonese (yue) support, offline speaker_references on both Mini and Small, long-audio files up to 2 GB on the API (1 GB in AI Studio), and realtime on-demand flush (input_audio.flush_now / transcription.flush_done).

Text to speech: expanded to 39 languages, explicit language forcing, voice_locale voice localization for professionally cloned voices, 7 new preset voices (43 total), pause tags ([pause], [pause=long]), expressiveness (1.0 to 4.0) and phoneme_hints in realtime sessions, and a 30-second reference clip limit for voice cloning.
