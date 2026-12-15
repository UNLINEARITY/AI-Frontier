# Seed Audio 1.0

[Official source](https://seed.bytedance.com/en/blog/from-speech-to-audio-creation-introducing-the-seed-audio-1-0-audio-creation-model)

Seed Audio 1.0 is built around that unit of creation: the scene.

It is an audio creation model that generates speech, sound effects, ambience, and other scene-level audio elements within one unified framework. Given a prompt, Seed Audio 1.0 can produce coordinated audio with character performance, timing, background texture, and sound design shaped together.

That scene-level approach also changes what the model can do with speech itself. Even when generating voice alone, Seed Audio 1.0 can produce a broader expressive range — from restrained narration to heightened emotion, from natural conversation to dramatic performance — while keeping the voice identity consistent.

Seed Audio 1.0 explores a more integrated path. It models multiple audio elements as parts of the same sound scene, helping creators move from isolated outputs to complete sound moments — scenes that carry dialogue, atmosphere, action, and emotion in one coherent experience.

A prompt can describe the speaker, the emotional tone, the line delivery, the surrounding environment, key sound effects, and how the scene should unfold.

Seed Audio 1.0 models them under a shared scene context, allowing dialogue, ambience, and sound cues to align more naturally in timing, tone, and acoustic space.

Seed Audio 1.0 supports prompt-level timing control for character dialogue, with current timing precision at 100 ms intervals. Creators can specify when lines should enter, making the model useful for video dubbing, re-voicing, advertising, and scripted audio where timing is part of the deliverable.

Seed Audio 1.0 lets creators shape a voice from a text description, an authorized reference sample, or both — without training a separate model for each speaker.

Because Seed Audio 1.0 is trained not only as a speech generator, but as an audio creation model, it learns voices in the context of scenes: emotion, pacing, surrounding sound, and narrative intent. Even in speech-only generation, this gives the model more room to shape delivery across emotion, prosody, rhythm, and speaking style.

For longer content, Seed Audio 1.0 can generate up to two minutes of audio in a single pass and supports further continuation, helping a character stay recognizable across longer scenes and repeated extensions.

Seed Audio 1.0 supports audio generation across 20+ languages, including Chinese, English, Japanese, Korean, Spanish, Indonesian, German, French, Thai, and Vietnamese. The model can adapt a character voice across languages while preserving its recognizable timbre and performance style.

Seed Audio 1.0 connects these two levels through a unified generation framework. A language model helps structure the creative intent into scene-level controls, while a diffusion-based acoustic generator produces the final audio in a high-fidelity latent space. This latent representation is designed to preserve acoustic detail while remaining controllable by semantic instructions such as character, emotion, timing, and scene context.

In A/B subjective evaluations, Seed Audio 1.0 showed clear preference gains in generating voices from text descriptions. It also improved both usability and high-quality output rates, suggesting stronger control over voice design and performance.

For multi-scenario audio creation, we tested Seed Audio 1.0 across a wide range of use cases, including film and television, TV programming, short drama, animation, podcast dialogue, live commerce, online content creation, stage performance, and text-to-speech. Across most scenarios, the usable audio rate exceeded 90%.

For multilingual generation, we used human evaluation to measure instruction following and audio naturalness. On audio naturalness, most languages achieved MOS scores above 4.0. On instruction following for complex audio generation tasks, all evaluated languages except Vietnamese scored above 3.5.
