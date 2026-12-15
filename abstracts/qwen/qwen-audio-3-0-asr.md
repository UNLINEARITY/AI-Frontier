# Qwen-Audio-3.0-ASR Technical Report

[Official source](https://arxiv.org/abs/2609.07549)

## Abstract

In recent years, automatic speech recognition (ASR) has witnessed transformative advancements driven by three complementary paradigms: data scaling, model scaling, and deep integration with large language models (LLMs). However, bridging the gap between academic benchmark performance and real-world production utility remains a persistent challenge, particularly in handling diverse regional dialects, dynamic entities and hotwords, long-range contextual information, and disfluent spontaneous speech. In this report, we present Qwen-Audio-3.0-ASR, a Mixture-of-Experts (MoE) LLM-based ASR system designed to address these production demands through a unified, instruction-following framework. The model is built upon the Qwen backbone, and is trained on tens of millions of hours of large-scale speech data. Qwen-Audio-3.0-ASR supports transcription across 30 languages and 16 Chinese dialectal varieties spanning eight major dialect regions. Beyond multilingual and dialectal recognition, the model provides production-oriented capabilities including industry-domain entity recognition, hierarchical hotword customization, native single-pass transcription polishing, and long-audio contextual modeling. We further develop a dedicated streaming variant, Qwen-Audio-3.0-ASR-Streaming, for latency-sensitive applications. Extensive evaluations on Chinese, English, multilingual, and real-world industrial test sets demonstrate state-of-the-art or highly competitive recognition performance across a broad range of evaluation conditions, with strong performance relative to leading commercial and proprietary systems including GPT-4o Transcribe and Gemini 3.1 Pro.

## 3 Training

The training of Qwen-Audio-3.0-ASR comprises five stages: audio encoder pretraining, audio- language model pretraining, LLM cooldown adaptation, supervised fine-tuning, and reinforcement learning. These stages progressively align acoustic representations with linguistic knowledge and instruction-following capabilities, while further optimizing the model for practical ASR objectives.

p. 4

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/7a/7a35737c48743615f32beea7f4c0ac5737f2d31c795ce9bee97fae5cf1f9a192.png)

Figure 1: Overview of Qwen-Audio-3.0-ASR and its production-oriented capabilities. The system supports multilingual and dialectal recognition, low-latency streaming, domain entity recognition, long-audio contextual modeling, hierarchical hotword customization, and native single-pass transcription polishing. The central ring highlights four system-level properties: instruction-controlled decoding, context awareness, native single-pass generation, and low latency.

p. 2

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/ec/ece2c581db6664da952326b31284c3f0f1485db7b13b1bd0f81903e7e8ea252a.png)

Figure 6: Character error rate (CER, %) on an internal evaluation suite covering 16 Chinese dialects under the ASR and AST settings described in Section 5.2. We compare Doubao-ASR, Tencent Hy-ASR-3.0-preview, and Qwen-Audio-3.0-ASR. Lower values indicate better performance.

p. 14
