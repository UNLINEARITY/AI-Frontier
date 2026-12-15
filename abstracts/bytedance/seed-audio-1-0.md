# Seed Audio 1.0

[Official source](https://seed.bytedance.com/en/blog/from-speech-to-audio-creation-introducing-the-seed-audio-1-0-audio-creation-model)

Jul 20, 2026

From Speech to Audio Creation | Introducing the Seed Audio 1.0 Audio Creation Model

A unified framework for joint modeling of voice, sound effects, ambient sound, and other audio elements.

Creators rarely imagine sound as a set of isolated files.

They hear the room before a line is spoken. They hear the pressure in a pause, the footstep just outside the frame, the alarm buried under the dialogue, the background that makes a place feel real, and the cue that arrives at exactly the right moment.

Seed Audio 1.0 is built around that unit of creation: the scene.

It is an audio creation model that generates speech, sound effects, ambience, and other scene-level audio elements within one unified framework. Given a prompt, Seed Audio 1.0 can produce coordinated audio with character performance, timing, background texture, and sound design shaped together.

That scene-level approach also changes what the model can do with speech itself. Even when generating voice alone, Seed Audio 1.0 can produce a broader expressive range — from restrained narration to heightened emotion, from natural conversation to dramatic performance — while keeping the voice identity consistent.

The goal is to make audio generation feel less like assembling clips, and more like directing a sound scene.

Seed Audio 1.0 is now available through BytePlus.

Project page: https://seed.bytedance.com/en/seedaudio1_0

Try it now: https://console.byteplus.com/voice/new/setting/activate?projectName=default

Seed Audio 1.0 supports prompt-level timing control for character dialogue, with current timing precision at 100 ms intervals. Creators can specify when lines should enter, making the model useful for video dubbing, re-voicing, advertising, and scripted audio where timing is part of the deliverable.

For longer content, Seed Audio 1.0 can generate up to two minutes of audio in a single pass and supports further continuation, helping a character stay recognizable across longer scenes and repeated extensions.

Seed Audio 1.0 supports audio generation across 20+ languages, including Chinese, English, Japanese, Korean, Spanish, Indonesian, German, French, Thai, and Vietnamese. The model can adapt a character voice across languages while preserving its recognizable timbre and performance style.

Seed Audio 1.0 connects these two levels through a unified generation framework. A language model helps structure the creative intent into scene-level controls, while a diffusion-based acoustic generator produces the final audio in a high-fidelity latent space. This latent representation is designed to preserve acoustic detail while remaining controllable by semantic instructions such as character, emotion, timing, and scene context.

We evaluated Seed Audio 1.0 across three areas: text-prompted voice generation, multi-scenario audio creation, and multilingual generation.

For multi-scenario audio creation, we tested Seed Audio 1.0 across a wide range of use cases, including film and television, TV programming, short drama, animation, podcast dialogue, live commerce, online content creation, stage performance, and text-to-speech. Across most scenarios, the usable audio rate exceeded 90%.

For multilingual generation, we used human evaluation to measure instruction following and audio naturalness. On audio naturalness, most languages achieved MOS scores above 4.0. On instruction following for complex audio generation tasks, all evaluated languages except Vietnamese scored above 3.5.
