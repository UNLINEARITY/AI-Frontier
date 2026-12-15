# Introducing Seed Audio 1.5: Audio Creation for Professional Production

[Official source](https://seed.bytedance.com/en/blog/introducing-seed-audio-1-5-audio-creation-for-professional-production)

Since launching Seed Audio 1.0, we have been learning how creators use it in their day-to-day work. As the model becomes part of production workflows for film, advertising, audiobooks, and podcasts, creators are looking beyond simply generating a complete piece of audio. They need sound that follows the visuals, serves the story, and adapts as a project evolves. Meeting those needs requires a deeper understanding of creative intent and more precise control over the result.

Today, we are introducing Seed Audio 1.5, our next-generation audio creation model. Designed for professional production, it adds support for video references, flexible multi-track separation, and up to six minutes of audio per generation. With finer control over how sounds are arranged and timed, creators can shape the audio to fit their projects.

Create audio with text, audio, and video references. Seed Audio 1.5 can now use video to generate a complete soundtrack that matches the visuals. Creators can combine text, audio, and video references as needed. The model also supports video dubbing in 30+ languages.

Separate audio into individual tracks for post-production. Seed Audio 1.5 can output voices, sound effects as separate tracks, with further separation by speaker or sound category. It extracts the requested sounds while reducing leakage from other audio elements, making the output easier to edit in post-production.

Generate up to six minutes of audio with precise timing control. Seed Audio 1.5 extends the maximum duration of a single generation from two minutes to six. Timestamp controls now cover music, sound effects, and ambience as well as dialogue, giving creators finer control over longer audio productions.

In video, sound helps the visuals tell the story. It needs to respond to the setting, the characters, the pacing, and the mood. Even a simple action, such as opening a door and walking into a room, can call for very different audio depending on how quickly the person moves, how they feel, and how the scene is cut. Dialogue, sound effects, ambience, and music all need to reflect those choices. Describing all of this through text alone is cumbersome, and changes to the video often require revisions to the prompt. Even then, the generated audio may not consistently match the visuals.

Seed Audio 1.5 can now generate dialogue, sound effects, and music directly from a reference video. Creators can also supply up to six audio clips in a single request. Seed Audio 1.5 also introduces a prompt optimization Skill that allows creators to start with a simple text prompt. The Skill adds actionable instructions for performance, music, ambience, sound effects, and timing, while preserving the dialogue and any explicit requirements.

In multi-reference generation, each input plays a different role. The video tells the model when sounds should occur: mouth movements indicate when a character speaks, contact between objects cues a brief sound effect, and scene changes suggest shifts in ambience or music. Text supplies details the visuals cannot convey, such as narration or off-screen dialogue. Audio references guide the voices, helping determine who delivers each line and how they sound.

Using text, audio, and video references together requires the model to understand how they relate to one another. Seed Audio 1.5 integrates their representations into a shared conditioning space and aligns them on a single timeline. This lets the model interpret the scene as a whole while locating individual events and learning how changes in the picture relate to changes in sound.

Seed Audio 1.5 also supports video dubbing in 30+ languages. It interprets the original speech and adapts the translated lines and pauses to fit the original speaking intervals. It aims to preserve the speaker's voice and emotional delivery, including details such as breaths and laughter, while keeping the dubbed audio aligned with the original video.

It also goes beyond fixed categories. Conventional separation methods typically extract a predefined category, such as all voices or music. With Seed Audio 1.5, creators can request one character's voice, a particular sound effect, or a combination such as voices and sound effects, or sound effects and music. If an editor needs to work on voices and effects together, the model can deliver them in a single track, removing the need to separate, process, and recombine individual tracks.

The model does this by combining the input audio and text instructions into a shared representation. The instructions directly guide how it identifies and separates the audio, allowing it to locate the requested sounds and extract them in the desired combination. Clean separation matters just as much as flexibility. An upgraded audio representation helps Seed Audio 1.5 isolate the target sounds while reducing bleed from other elements. When recombined, the tracks preserve the vocal timbre, event timing, loudness balance, and spatial imaging of the full mix. That makes them easier to use in professional post-production.

Seed Audio 1.5 supports more complex productions with up to six minutes of audio per generation and timestamp controls for all audio elements, including voices, music, sound effects, and ambience. These capabilities require the model to maintain a coherent audio scene over longer sequences while following more complex creative instructions.

As productions become longer and include more characters and audio elements, precise timing becomes essential to the coherence of the final result. Seed Audio 1.0 introduced timestamp controls for dialogue. Seed Audio 1.5 extends this capability to all audio elements, including music, sound effects, and ambience. On a shared timeline, creators can specify dialogue turns, place transient sound effects such as impacts, control evolving ambience, and define the start and end of musical passages. The model uses these timing constraints to create natural entrances, transitions, and endings within the specified intervals. Incorporating timing constraints during generation reduces the narrative disruptions and audible discontinuities that can result from repositioning audio in post-production.

Seed Audio 1.5 performed consistently across different combinations of reference inputs. In tasks using video references, it achieved high Availability Rates for both text-video-to-audio (TV2A) and text-audio-video-to-audio (TAV2A) generation. In text-to-audio (T2A) and text-audio-to-audio (TA2A) generation, it improved on Seed Audio 1.0 across Chinese, English, and other languages. These results demonstrate the model's ability to maintain audio quality across languages and with more complex combinations of inputs.

We also evaluated multilingual audio generation in 13 priority languages. Seed Audio 1.5 improved on Seed Audio 1.0 across all 13, with consistent gains in instruction following and speech naturalness.

Seed Audio 1.5 also delivered consistent timestamp control across T2A, TA2A, TV2A, and TAV2A tasks. For each task, Availability Rates exceed 85% and High-quality Rates exceed 73%, demonstrating precise timing control across all audio elements.

Several areas still require improvement. In long, complex audio generations, the model may occasionally fail to follow parts of an instruction. Improving prosody and culturally appropriate expression in low-resource languages and accents will require more high-quality data. Separated tracks may still contain some audio leakage, and adherence to complex timestamp instructions needs further refinement. We will continue to improve the consistency of alignment across text, audio, and video, the quality of long-form audio generation, and multi-track separation. We are also exploring additional editing capabilities to give creators greater control throughout production.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/03/0316140ff58d4db185d2dd0d75fe28d9c1efb4420051a9fef41b7591f555a41b.png)

(a) Availability Rates of Seed Audio 1.5 on TV2A and TAV2A tasks (b) Seed Audio 1.5 vs. Seed Audio 1.0 on T2A and TA2A tasks

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/03941de820976d0796807abab8baa8107c3786a2/objects/sha256/51/514769e4403243c25291fe457720ac389c0daab5a42cfcfd1f5726b03a6ceb15.png)

Seed Audio 1.5 vs. Seed Audio 1.0 on multilingual generation tasks

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/32/32b54e4be74f13c2c31cf71eb544ecaaf00495d47fb15a636c78857325f5407c.png)

Subjective evaluation of Seed Audio 1.5's timestamp control across tasks
