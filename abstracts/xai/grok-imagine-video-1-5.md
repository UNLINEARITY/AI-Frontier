# Grok Imagine Video 1.5

[Official source](https://docs.grok.com/developers/model-capabilities/video/generation)

Generate videos from text prompts with Grok video models. The API supports configurable duration, aspect ratio, and resolution, and the SDK handles asynchronous polling automatically.

On grok-imagine-video-1.5, text-to-video supports native 1080p.

On grok-imagine-video-1.5 and grok-imagine-video-1.5-lite, text-to-video uses text-to-image then image-to-video under the hood: the model generates a first frame from your prompt, then animates it. You still make a single text-to-video request; the intermediate image is not returned.

The video generation API lets you control the output format of your generated videos. You can specify the duration, aspect ratio, resolution, and (on reference-to-video) a preset voice to match your specific use case.

Set duration from 1 to 15 seconds; the default is 8. Reference-to-video on grok-imagine-video allows up to 10 seconds. Video editing does not support custom duration. The edited video retains the duration of the original, which is capped at 8.7 seconds.

Note: grok-imagine-video-1.5 renders 1080p natively for text-to-video and image-to-video; reference-to-video goes up to 720p. grok-imagine-video-1.5-lite reaches 1080p for text-to-video and image-to-video by upscaling 720p. grok-imagine-video supports up to 720p. Video editing does not support custom resolution. The output resolution matches the input video's resolution, capped at 720p (e.g., a 1080p input will be downsized to 720p).

Generated videos include an audio track by default, with lip-synced speech on grok-imagine-video-1.5 and grok-imagine-video-1.5-lite. On grok-imagine-video-1.5, reference-to-video can give up to 3 speakers a preset voice with reference_audios; see Reference audio.

Videos are returned as temporary URLs. Access the SpaceXSI-hosted URL directly when you need it, or download/process it promptly if you need to keep a copy.
