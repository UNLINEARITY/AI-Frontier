# Magenta RealTime 3 Model Card

[Official source](https://huggingface.co/google/magenta-realtime-3)

## Model Details

Magenta RealTime 3 is an open music generation model from Google built for real-time, on-device music audio accompaniment. Like its predecessors Magenta RealTime 1 and Magenta RealTime 2, it is a live music model capable of generating a stream of music audio in real-time. However, the focus of Magenta RealTime 3 is generating synchronized, responsive musical accompaniment in real-time, steered by live audio input.

Magenta RealTime 3 is composed of three components: SpectroStream, MusicCoCa, and an encoder-decoder LLM. The structure is similar to that of the prior Magenta RealTime 1 and 2 models, detailed here. The primary difference is the LLM, which is now a 2.3B-parameter streaming encoder-decoder model. The encoder receives a stream of audio input tokens from the user and the decoder outputs a stream of audio tokens to serve as a synchronized accompaniment.

SpectroStream (Li+ 25) encodes the input track into tokens and decodes the generated tokens back to stereo 48 kHz audio. MusicCoCa embeds a text or audio style prompt into a joint embedding space, building on Yu+ 22 and Huang+ 22.

An encoder–decoder Transformer (2.3B parameters) generates the accompaniment tokens: Encoder (10 layers, 3072 dims): reads the conditioning stream (input audio tokens, style, role and guidance tokens). Temporal decoder (10 layers, 3072 dims): attends to its own past output and, through cross-attention, to the encoder. Depth decoder (6 layers, 1024 dims): generates the 12 RVQ tokens of each output frame. The encoder and temporal-decoder attention layers (self- and cross-attention) look back 50 frames (2 s). The maximum receptive field of the model is 40 seconds of context for past inputs and 20 seconds of history for past outputs.

At each timestep (25 Hz codec frame), the language model receives: Input audio: 8 RVQ levels of SpectroStream tokens of the input track. Style: 12 MusicCoCa tokens from a text prompt (e.g. "flute") or an audio example. Role: the target role, one of bass, drums, other, bass+drums, bass+other, drums+other, bass+drums+other, or masked. Guidance tokens: style guidance in [−1, 4] (steps of 0.2), input-audio guidance in [0, 2] (steps of 0.1) and role guidance in [−1, 4] (steps of 0.2). Output: 1 generated frame, 12 RVQ SpectroStream tokens (40 ms of stereo 48 kHz audio after decoding). Recommended starting point: temperature 1.0, top-k 30, guidance 1.4 (style), 0.6 (input audio), 3.6 (role).

Music generation models, in particular ones targeted for continuous real-time generation and control, have a wide range of applications across various industries and domains. The following list of potential uses is not comprehensive. The purpose of this list is to provide contextual information about the possible use-cases that the model creators considered as part of model training and development.

Magenta RealTime 3 supports real-time AI jamming and music accompaniment. The purpose and intention of this capability is to foster the development of new real-time, interactive co-creation workflows that seamlessly integrate with human-centered forms of musical creativity.

Every AI music generation model, including Magenta RealTime 3, carries a risk of impacting the economic and cultural landscape of music. We aim to mitigate these risks through the following avenues: Prioritizing human-AI interaction as fundamental in the design of Magenta RealTime 3. Distributing the model under a terms of service that prohibit developers from generating outputs that infringe or violate the rights of others, including rights in copyrighted content. Training on primarily instrumental data. With specific prompting, this model has been observed to generate some vocal sounds and effects, though those vocal sounds and effects tend to be non-lexical.

Magenta RealTime 3 has similar limitations to Magenta RealTime (v1) in terms of genre coverage and non lexical vocalizations, refer here for details.

At the time of release, Magenta RealTime 3 is one of the first open-weights models that can accompany live audio input in real time with low latency control. It is designed specifically to enable live, interactive musical creation, bringing new capabilities to musical performances, art installations, and many other applications.

Magenta RealTime 3 was trained on the same stock music as the Magenta RealTime 2 model (~71k hours from multiple sources, mostly instrumental).

Magenta RealTime 3 was trained using Tensor Processing Unit (TPU) hardware. Software Training was done using JAX and Sequence Layers. JAX allows researchers to take advantage of the latest generation of hardware, including TPUs, for faster and more efficient training of large models.

Model evaluation metrics and results will be shared in our forthcoming technical report.

A paper about Magenta RealTime 2 and 3 is forthcoming. For now, please cite our previous technical report:
