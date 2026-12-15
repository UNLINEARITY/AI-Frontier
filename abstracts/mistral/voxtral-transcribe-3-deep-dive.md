# Voxtral Transcribe 3: Under the hood.

[Official source](https://mistral.ai/news/voxtral-transcribe-3-tech-deep-dive/)

In this blog post, we cover the architecture and training methods behind Voxtral Transcribe 3 and Voxtral Transcribe Realtime 3, a family of speech recognition models that achieve state-of-the-art transcription and diarization scores. We present our evaluation methodology for multilingual transcription in over 50 languages, including details on our multilingual normalizer which we open-source to the community. For diarization, we highlight shortcomings in existing timing-based metrics and motivate the use of transcription-based ones, for which Voxtral Transcribe 3 achieves leading results. Finally, we present results on context biasing, both for keyphrases and free-form text, as well as end-of-turn detection for agentic applications.

The Small version is built on Mistral Small 4 and achieves state-of-the-art results across both transcription and diarization. The Mini variant is built on Ministral 3B, enabling fast and accurate transcriptions on audios up to 60 minutes at a price of $0.003/min. Both models support context-biasing, enabling them to be used in production settings with domain-specific vocabulary.

The architecture of Voxtral Transcribe 3 follows that of Voxtral, as detailed in the Voxtral Technical Report. It consists of a bi-directional audio encoder, MLP adapter, and language modeling decoder. The three components are trained end-to-end.

Voxtral Transcribe Realtime 3 leverages a similar architecture to Voxtral Realtime, using a causal audio encoder with modern architecture choices (SwiGLU, RMSNorm, GQA). As with Voxtral Realtime, it uses an Ada-RMS Norm conditioning for the transcription delay signal. A standalone head is used to make Semantic Voice Activity Detection (VAD) predictions, which are mapped to End of Turn (EOT) predictions for detecting the end of user speech.

The figure below shows the architecture of the Transcribe model (a) and Transcribe Realtime (b). Both family of models use language decoders initialized from a text backbone. Mini and Small are initialized from Ministral 3B and Mistral Small 4, respectively. We found initializing from larger text backbones improved performance on specific entities, such as medication, as well as those that require global knowledge, such as places or well-known figures.

Where [Audio] is a sequence of audio embeddings that are predicted from the audio encoder and downsampled by an MLP adapter to match the decoder’s frame-rate of 12.5 Hz.

Previous versions of Voxtral supported nine and 13 languages respectively. In Voxtral Transcribe 3, the language set is extended to 53 languages, including 22 official EU languages and low-resource Asian and Indic languages. In doing so, we aim to bring accurate transcriptions to a global audience across continents.

The following figure shows the macro-average WER over the 45 languages supported by all baselines, both with language forcing and language inferred. In the forced and inferred settings, Voxtral Small Transcribe 3 outperforms Whisper large-v3, GPT Transcribe, Scribe v2 and Gemini 3.5 Transcribe, and matches Microsoft AI Transcribe 2. Voxtral Mini Transcribe 3 is third, behind only Small Transcribe 3 and Microsoft AI Transcribe 2, representing strong performance for a model that is in the same size class as Whisper.

Therefore, each speaker-id prediction is paired with start/end timestamps and a text transcription block. To compute diarization accuracy, we can evaluate the speaker-ids based on where they span in time, or with their affiliated text. In this report, we evaluate the diarization capabilities of Voxtral 3 using both methods, highlighting that transcription based approaches are more representative of perceived diarization quality and robust to ground-truth formatting.

DER has several drawbacks: it fails to measure transcription quality, and it is fundamentally a noisy metric. This is primarily due to variance in ground truth annotation styles and was recently discovered internally at Mistral AI and published separately in DER vs cpWER. Strong transcription models like Voxtral Small Transcribe 3 produce tight and accurate intervals, while standard diarization benchmarks, like AMI and Switchboard, contain relaxed annotations. Often a single ground truth segment contains several consecutive seconds of silence but is not broken down into multiple tighter segments. These annotations therefore penalize correct predictions of silence with artificially inflated amounts of missed speech (Em).

A major application of transcription models is agentic use cases, such as voice agents or customer call centres. Here, the transcription model is used standalone, or forms the first component in a cascaded speech-to-speech system (ASR → LLM → TTS). To work effectively, the transcription model must be robust to noisy audio conditions and handle technical terminology, such as place names, phone numbers and addresses.

Figure below shows the KPR with and without context for the Voxtral Small Transcribe 3 model. With context, the KPR increases from 81.4 to 94.6%. We note that the ground-truth transcriptions in Earnings 22 are noisy. For example, a given keyphrase is sometimes spelled inconsistently across a single transcription. In the computation of the KPR, this leads to unavoidable false negatives in the denominator. This imposes an upper limit on KPR, such that a score of 100% is impossible.

Voxtral Mini Transcribe Realtime 3 is a low-latency realtime transcription model built for agentic applications. As with Voxtral Realtime, it uses a fixed delay to configure the latency between the audio inputs and generated transcriptions. This delay is configurable in the range 80-1200ms, as well as a standalone delay of 2400ms. Lower delays provide lower latency transcriptions, at the expense of higher error rates. As the delay is increased, performance approaches that of the offline model.

To achieve low-latency, natural conversations, the LLM should only be triggered when the user has finished speaking. Predicting this transition is the task of end-of-turn (EOT) detection. A performant EOT system should only trigger when a user is finished speaking and predict a turn as quickly as possible. To quantify this, we measure two properties of an EOT system:

To address this, Voxtral Mini Transcribe Realtime 3 incorporates semantic information in its turn predictions. It accounts for how the user is speaking as well as what they are saying. For example, pausing midway through a sentence is unlikely to constitute a turn, and this can be accounted for by considering the text content of the users speech.

Architecturally, this is achieved by using a Semantic VAD head, a linear layer that takes the final hidden-state from the decoder backbone and predicts to a binary probability whether the user is speaking. Values closer to 1 indicate higher probabilities that the user is speaking.

Figure below shows the trade-off between false cut-off rate and latency on the LiveKit benchmark. These curves are obtained by sweeping the Semantic VAD probabilities and recording the false cut-off and latency at each point. For a given latency, lower false cut-off rates are better. For latencies less than 1-second, Voxtral Mini Transcribe Realtime 3 achieves state-of-the-art cut-off rates, surpassing LiveKit Turn Detector v1.

The figure below shows the architecture of the Transcribe model (a) and Transcribe Realtime (b).

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/aa/aab06b6e62563694d11f9fc156b47394902cf457cd0064ea91438fb92c551d27.png)

Figure below shows the trade-off between false cut-off rate and latency on the LiveKit benchmark.

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/75/75fc4948190d7219cfe326c350a84884e7e1767f06d96ec23be51a4fd38af7fd.png)

To map the Semantic VAD probabilities to turn-detection decisions, we use a state-machine that activates when the probability exceeds a start_threshold, and deactivates when it drops below end_threshold, thus declaring an EOT:

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/f5/f5a3d2aaa5bcc890dc1d34e4bfaaa4a51803d6a2b92d57f2ea241fc54ea3d03a.png)
