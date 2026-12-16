# Grok Voice Transcribe 2.0

[Official source](https://docs.x.ai/developers/model-capabilities/audio/speech-to-text)

## Model capabilities / Voice / Speech to Text

Transcribe audio files into text with a single API call, or stream audio in real time over WebSocket. The API supports 15 audio formats, word-level timestamps, multichannel transcription, text formatting, and redaction of sensitive data.

grok-voice-transcribe-2.0 Our best transcription model. Default when model is omitted.

grok-voice-transcribe-2.0 transcribes 38+ languages, including every language listed below. The model detects the spoken language automatically. It follows language switches partway through a recording, so language is optional. When you know what's being spoken, set language to its code. The model then leans toward that language when the audio is ambiguous.

Text formatting (format=true) writes spoken numbers, currencies, and units in their written form. It works in these languages: Arabic Chinese (Mandarin) English French German Japanese Portuguese Russian Spanish Swedish Vietnamese Formatting follows the language code, so pass both. In other languages, format=true has no effect.

How it works: A tag is [TYPE_N]. The same value keeps its number, so every [NAME_1] in a response or streaming session is the same name. Tags replace the values in text, words, and channels.

pii leaves card details, bank account numbers, and routing numbers in the transcript. Add pci, bank_account, and routing_number to redact them. Redaction is tuned for English, Spanish, French, German, and Portuguese.

For real-time transcription, use the WebSocket API at wss://api.x.ai/v1/stt. The client streams raw audio as binary WebSocket frames and receives JSON transcript events as the audio is processed.

Configuration is done via URL query parameters — no setup message required. Audio is sent as raw binary frames (no base64 encoding).
