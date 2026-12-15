# NextStep-1.1

[Official source](https://github.com/stepfun-ai/NextStep-1)

NextStep-1: Toward Autoregressive Image Generation with Continuous Tokens at Scale

Autoregressive models—generating content step-by-step like reading a sentence—excel in language but struggle with images. Traditionally, they either depend on costly diffusion models or compress images into discrete, lossy tokens via vector quantization (VQ).

NextStep-1 takes a different path: a 14B-parameter autoregressive model that works directly with continuous image tokens, preserving the full richness of visual data. It models sequences of discrete text tokens and continuous image tokens jointly—using a standard LM head for text and a lightweight 157M-parameter flow matching head for visuals. This unified next-token prediction framework is simple, scalable, and capable of producing stunningly detailed images.

Feb. 25, 2026: vLLM-Omni supports high performance inference of NextStep-1.1. Please check here for details!

Feb. 16, 2026: The training code of NextStep-1 (this repo) and the post-training blogs of NextStep-1.1 (link) have been released. Welcome to discuss and contribute. Happy Chinese New Year!

Dec. 24, 2025: 🔥 We release NextStep-1.1, a text-to-image model that substantially elevates output quality through extended training and a Flow-based Reinforcement Learning (RL) post-training paradigm. Feel free to try with checkpoints hosted on our HF repo!

⚠️ Note: The models of NextStep-1 series are from the old version. Their performance is not as good as NextStep-1.1, so we do not recommend using them. Please use NextStep-1.1 series models instead.

Checkpoints are available on:

🤗 Hugging Face:

Pretrain: NextStep-1.1-Pretrain

Post-train: NextStep-1.1

🇨🇳 ModelScope:

The following table lists all available models and their training stages:
