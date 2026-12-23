# NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 model card

[Official source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16)

## Description

NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 is a small language model (SLM) further post-trained from Gemma-4-E2B-it by NVIDIA. This is the full-precision (BF16) release. Nemotron-3.5-Bolt-E2B carries forward Gemma’s strong conversational capabilities and further improves multi-turn tool use, instruction following, and input grounding for fast local voice/device assistants, interactive personas, and embedded/edge interfaces. Designed for low-memory, low-TTFT operation, the model allows agents to respond quickly while preserving headroom for applications or adjacent model pipelines.

For the Q4_K_M quantized version, see NVIDIA-Nemotron-3.5-Bolt-E2B-2GB. This model is ready for commercial or non‑commercial use.

NVIDIA-Nemotron-3.5-Bolt-E2B-BF16 is the full-precision release of a general purpose reasoning and chat model, and is intended primarily for customization and post-training rather than direct production inference. It is intended to be used by developers who want to: post-train the model on their own data (SFT, RL via NeMo RL and NeMo Gym, or distillation), adapt it to a domain or task, produce quantized variants (NVFP4, W4A16, GGUF) for their own deployment targets, or run full-precision research and evaluation. English and coding languages are the primary languages, with Spanish, French, German, Italian, and Japanese also supported.

Release Date Hugging Face 12/4/2026 via https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-BF16

![image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/8c/8cdf42bd84fe2c7598b5274c84731461a22d54e6cce4298af90a37bc92eb5441.png)
