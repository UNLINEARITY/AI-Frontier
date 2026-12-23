# Qwen3.8-Omni: Towards Native Omni-Modal Agents

[Official source](https://arxiv.org/abs/2609.25611)

## Abstract

We introduce Qwen3.8-Omni-Flash, a natively multimodal agentic model designed for real-world multimodal productivity. Compared with previous omni models, which primarily emphasized perception and interaction, Qwen3.8-Omni-Flash substantially improves multimodal understanding and reasoning, as well as performance on long- horizon agentic tasks. These capabilities are supported by a native multimodal co- training strategy that preserves strong text-domain capabilities while facilitating the transfer of agentic capabilities from text to audio and video tasks. The model inherits the sparse mixture-of-experts (MoE) architecture of Qwen3.8-Next and extends the context window to one million tokens, supporting long-context multimodal reasoning and long-horizon planning. Together, these advances enable integration into production workflows as either a primary agent or a specialized sub-agent, supporting applications such as video editing, long-form audio and video translation, music-conditioned music video generation or movie generation, and video-based note or omni-skill creation. To address the lack of native audio and video support in existing agent harnesses, we release the open-source framework Qwen-MM-Plugins1, a lightweight plugin framework for multimodal productivity applications. We further frame real-time multimodal interaction as a system-level challenge requiring orchestration of context and memory management, tool use, and sub-agent delegation. Accordingly, we release Qwen-Live-Harness2, an open-source framework for building responsive, real-time multimodal agents based on Qwen3.8-Omni. Extensive evaluations demonstrate that Qwen3.8-Omni-Flash achieves strong performance across multimodal understanding, reasoning, long-horizon agentic execution, and video productivity tasks. These results, together with the accompanying open-source tools, support Qwen3.8-Omni-Flash as a practical foundation for deploying natively multimodal agents in research and production settings.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/9b/9be7c8b263b051250b63ac0360b207270a14dde3d88302ec72f7bd61e6a1ba64.png)

Figure 1: Qwen3.8-Omni-Flash is a unified end-to-end model capable of processing multiple modalities, such as text, audio, image and video, and generating real-time text or speech response. Based on these features, Qwen3.8-Omni-Flash supports a wide range of tasks, including but not limited to voice dialogue, video dialogue, and audio-visual tool use.

p. 2

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/cb/cbce1bb6641cb4fe0e9726e5708e3ca774e048b17a0a248bd09369934067d899.png)

Figure 2: Overview of the audio encoders in Qwen3.8-Omni-Flash. The general AuT encoder extracts contextual audio representations at 6.25 Hz via convolutional downsampling and self-attention. A parallel Spatial AuT pathway processes multichannel spatial audio to capture directional and spatial cues.

p. 4

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/5b/5baf763b798f2d5b6812345d121b576d81fd9d9712e52632f9ed892d509d3ed9.png)

Figure 3: The overview of Qwen3.8-Omni-Flash-Realtime and Qwen-Live-Harness. Qwen3.8-Omni-Flash-Realtime adopts the Thinker-Talker architecture. Thinker is tasked with text generation while Talker focuses on generating streaming speech tokens by receives high-level representations directly from Thinker. To achieve ultra–low-latency streaming, Talker autoregressively predicts a multi-codebook sequence. At each decoding step, an MTP module outputs the residual codebooks for the current frame, after which the Code2Wav renderer incrementally synthesizes the corresponding waveform, enabling frame-by-frame streaming generation.

p. 15
