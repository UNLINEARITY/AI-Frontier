# GPT-4o Mini TTS

[Official source](https://developers.openai.com/api/docs/guides/text-to-speech)

## Text to speech

Learn how to turn text into lifelike spoken audio.

The tts-1, tts-1-hd, and gpt-4o-mini-tts models are deprecated and will shut down on January 6, 2027. Migrate to gpt-realtime-2.1-mini using the Realtime API. This is a change of API workflow: gpt-realtime-2.1-mini isn’t a supported model for /v1/audio/speech. Existing integrations can use the Speech API workflows shown below until shutdown. See the deprecation notice.

The Audio API provides a speech endpoint based on our GPT-4o mini TTS (text-to-speech) model. Available voices depend on the model; see Voice options. You can use the endpoint to:

Our usage policies require you to provide a clear disclosure to end users that the TTS voice they are hearing is AI-generated and not a human voice.

For existing Speech API integrations, gpt-4o-mini-tts lets you use prompts to control these aspects of speech:

Our other text-to-speech models are tts-1 and tts-1-hd. The tts-1 model provides lower latency, but at a lower quality than the tts-1-hd model.

The TTS endpoint provides 13 built‑in voices to control how speech is rendered from text. Hear and play with these voices in OpenAI.fm, our interactive demo for trying the latest text-to-speech model in the OpenAI API. Voices are currently optimized for English.

For best quality, we recommend using marin or cedar.

Voice availability depends on the model. The tts-1 and tts-1-hd models support a smaller set: alloy, ash, coral, echo, fable, onyx, nova, sage, and shimmer.

If you use fable, nova, or onyx, choose a different voice before migrating to the Realtime API. See the realtime conversations guide for available Realtime voices.

The Speech API provides support for realtime audio streaming using chunk transfer encoding. This means the audio can be played before the full file is generated and made accessible.
