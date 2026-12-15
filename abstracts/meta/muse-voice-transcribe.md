# Muse Voice Transcribe

[Official source](https://research.meta.ai/blog/introducing-muse-voice-transcribe)

We’re excited to introduce Muse Voice Transcribe, the first real-time audio perception model developed by Meta Superintelligence Labs.

Muse Voice Transcribe marks a first milestone in bringing our real-time voice models to you. It delivers real-time streaming ASR, diarization with 20+ speakers, and endpointing. It is multilingual with seamless code-switching and improves accuracy with language, keyword, and context biasing.

We rank first on Artificial Analysis on streaming speech-to-text and on public diarization benchmarks. Model inclusion and rankings as of September 1, 2026.

Muse Voice Transcribe is an autoregressive multimodal model from the Muse Spark family.

Audio is processed in 80ms chunks (12.5 Hz), each of which is transformed into a single soft token. At each audio chunk, the model decides to either continue listening to the next audio chunk or emit a text token. When the model decides to continue listening, it predicts a <|next_audio|> special token and replaces <|next_audio|> with the actual audio chunk for the next input.

When the audio stream stops, we insert a special <|empty_audio|> token to inform the model there are no more audio chunks. The model emits all remaining text tokens without producing any <|next_audio|> tokens after seeing <|empty_audio|>.

Since the model has full control over when to listen, it decides on the amount of audio context before transcribing a word (we call this “delay”). There is a tradeoff between accuracy and delay. The longer the model waits to predict, the more accurate the transcript, but the higher the latency. Muse Voice Transcribe has “adaptive delay,” dynamically changing delay for each word based on difficulty. This is enabled with reinforcement learning (RL), where word error rate (WER) reward and a delay reward are combined multiplicatively.

With adaptive delay, Muse Voice Transcribe achieves the Pareto front on speed-accuracy trade-off measured by time to final transcription.

For diarization, we introduce a <|start_of_turn|> token to mark potential speaker switch and <|speaker_{A-Z}|> tag to differentiate the speaker. <|start_of_turn|> is predicted as soon as speaker switches and speaker tag prediction is delayed to the end of the chunk. The audio from the same speaker may also be segmented by <|start_of_turn|> but the speaker tag will be the same for all these segments.

For endpointing, we introduce a <|speech_onset|> token to mark beginning of the speech and <|speech_endpoint|> token to mark when the user finishes speaking.

We train both tasks together with streaming ASR and add extra rewards on top of the ASR reward for diarization and endpointing respectively.

Muse Voice Transcribe is trained with 70+ languages, of which 25 are extensively verified. In the initial release, we recommend trying these 25 validated languages, with support for additional languages also available.

Code-switching is very common for bilingual speakers. Muse Voice Transcribe natively supports arbitrary code-switching, either within sentence or between sentence. In this audio clip, it also uses context biasing to further improve recognition accuracy.

Our model natively supports long audio input exceeding one hour and up to 20+ speakers, with no required post-processing.

Muse Voice Transcribe is available today via Meta Model API, Meta AI for Mac, and Muse Code.

![Bar chart of final-transcription streaming word error rate, with Muse Voice Transcribe lowest at 3.1 percent and seven other systems ranging from 3.4 to 4.0 percent.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/e658239442ffe11253a9afc7f99f903e5b95e1de/objects/sha256/dc/dca0d830b7fe28d6b6d76c6f6ae203c86f850979deb24231c9898211201c2f7f.png)

![Bar chart of average diarization error rate across AMI-IHM, AMI-SDM, and VoxConverse, with Muse Voice Transcribe lowest at 17.5 percent and five other systems ranging from 21.1 to 28.6 percent.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/27/2705fa3bfbb0fc0308714bebf7d4cc6b1f9f348b321927665e289c7af921e1f1.png)

![Scatter plot comparing final-transcription word error rate with time to final transcription. Muse Voice Transcribe reaches about 3.0 percent error at 0.16 seconds, below the dotted previous Pareto frontier formed by Soniox, Cartesia, and ElevenLabs systems; the other current systems shown have higher error or latency.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/b0/b0d64aec4d5fdf58bd1d885bbecf7b0102143eee4b40a2fb81025696f6ca9200.png)
