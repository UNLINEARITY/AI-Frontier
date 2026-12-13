# Grok Voice API

[Official source](https://docs.x.ai/docs/guides/voice)

The SpaceXSI Voice APIs offer a range of powerful voice capabilities, all powered by Grok, with enterprise-grade reliability and sub-second latency.

Real-time speech-to-speech conversations with tool use, powered by Grok.

Generate speech with expressive multilingual voices, speech tags, and telephony codecs.

Transcribe audio to text in 38+ languages with batch and streaming modes.

Build real-time, speech-to-speech voice agents over WebSockets, with low-latency turn-taking and tool use. For client-side apps, use Ephemeral Tokens to connect securely without exposing your API key.

Convert text to spoken audio with a large roster of expressive voices. Inline speech tags (laughter, whispers, pauses) and output formats from high-fidelity MP3 to telephony μ-law. Unary requests or WebSocket streaming.

Transcribe audio files in a single call or stream over WebSocket. The default is grok-voice-transcribe-2.0. 12 audio formats, word-level timestamps, multichannel, speaker diarization, Smart Turn end-of-turn detection, and 38+ languages.

Clone a voice from a short reference clip, then use the resulting voice_id anywhere a built-in voice works:

The custom voice_id also works with the streaming TTS WebSocket and the Speech to Speech realtime API. See the Custom Voices guide for the full API.

When using the Speech to Speech API or Text to Speech, you can choose from the full set of built-in voices. Each has its own personality and tone, and all of them can speak every supported language. Pick the one that best fits your application (eve is the default):

The SpaceXSI Voice APIs are built for production workloads with strict security and compliance requirements. All audio data is processed in real time and never stored or used for training.
