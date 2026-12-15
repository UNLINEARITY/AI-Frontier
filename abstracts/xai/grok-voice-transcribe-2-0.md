# Grok Voice Transcribe 2.0

[Official source](https://docs.x.ai/developers/model-capabilities/audio/speech-to-text)

Transcribe audio files into text with a single API call, or stream audio in real time over WebSocket. The API supports 15 audio formats, word-level timestamps, multichannel transcription, text formatting, and redaction of sensitive data.

Pass model on the REST form or as a WebSocket query parameter.

ModelDescriptiongrok-voice-transcribe-2.0Our best transcription model. Default when model is omitted.

grok-voice-transcribe-2.0 transcribes 38+ languages, including every language listed below.

The model detects the spoken language automatically.

It follows language switches partway through a recording, so language is optional.

When you know what's being spoken, set language to its code. The model then leans toward that language when the audio is ambiguous.

Set redact to replace sensitive values in the transcript with tags such as [NAME_1], on both the REST and WebSocket endpoints.
