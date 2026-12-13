# SeedRealtime

[Official source](https://seed.bytedance.com/en/blog/seedrealtime-audio-visual-full-duplex-llm-released-toward-omni-modal-natural-interaction)

Today, we are officially launching SeedRealtime, a native audio-visual full-duplex LLM.

As a key step toward omni-modal interaction, SeedRealtime uses a unified architecture to natively fuse audio, video, and text, enabling real-time interaction over continuous multimodal streams and delivering a brand-new "watch, listen, and speak" experience. It achieves three core breakthroughs:

Joint audio-visual understanding: Native support for the deep fusion of audio, visual, and temporal information. The model can resolve homophone ambiguity by drawing on the visual context, and it can accurately interpret temporal references in what it sees, uniting what is seen, heard, and said.

Proactive interaction: Continuous environmental awareness paired with the ability to speak up on its own. When it notices a change in the visual (such as the appearance of a key target), the model can offer a reminder unprompted, and it can weave tool calls into its responses, turning interaction from passive reaction into active collaboration.

Natural Conversational Timing: The model senses the user's conversational state and pacing in real time, chiming in, pausing, and responding at the right moments. It is also highly robust to interference, distinguishing bystander chatter and background noise so that it is not falsely triggered, keeping the conversation smooth and coherent.

End-to-end human evaluation shows that, compared with cascaded models, SeedRealtime reduces audio-visual conversational pacing issues by half: the model judges when to speak far more naturally, markedly reducing awkward breakdowns such as being cut off mid-sentence, responding sluggishly after a pause, or being falsely triggered by background noise and chatter. At the same time, the likelihood of completing a single conversation smoothly and fully has also improved significantly.

Currently, SeedRealtime has been fully rolled out, pioneering large-scale deployment of audio-visual full-duplex technology in the industry.

Real-time audio-visual interaction has long been stuck between two paradigms. Cascaded systems chain together separate modules such as ASR, VLM, and TTS, introducing latency and information loss between stages. End-to-end models are more fluent, but many approaches still rely on an external VAD to decide turns, remaining essentially a half-duplex, one-question-one-answer interaction.

SeedRealtime's core breakthrough is unifying sound, vision, timing, and expression within a single end-to-end model. Rather than listening in full, then looking, and finally answering, it lets perception, understanding, decision-making, and expression run in parallel over continuous audio-visual streams, so that what is heard and what is seen jointly inform every real-time judgment.

The first challenge is conversational rhythm. Speech naturally contains pauses, which can help indicate when it is time to respond. Video, by contrast, is always on and constantly changing. The model must continuously understand what is happening on screen without jumping in too often because of background noise; instead, it keeps deciding which object to focus on, whose voice to listen to, and whether it should respond at this moment.

The deeper challenge lies in joint audio-visual modeling and temporal alignment. When a user says "how do I do this," the model must combine the current scene, gestures, gaze, and prior actions to determine what "this" refers to; when it encounters a homophone or unclear speech, it also has to use the visual scene to disambiguate. Only by modeling sound, visual, and temporal information together can the model truly connect what it sees, hears, and says. Once watching, listening, and speaking are brought into one real-time decision-making system, the model no longer merely waits for a question, but can keep tracking changes in the scene and speak up at the right moment.

The launch of SeedRealtime marks a key step forward for audio-visual interaction. By natively fusing audio, video, and text within a unified architecture, the model can continuously understand the scene, judge the rhythm, and respond across multimodal streams. With that, "watch, listen, and speak" truly becomes an everyday interactive experience.
