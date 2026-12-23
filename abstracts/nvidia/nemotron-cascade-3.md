# Nemotron-Labs Cascade-3 model card

[Official source](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B)

## Introduction

We introduce Nemotron-Labs Cascade-3, an open 30B Mixture-of-Experts (MoE) model with 3B activated parameters that delivers best-in-class agentic coding capabilities. To get there, we massively scaled environments and data for agentic coding, building nearly 1M environments and tasks across software engineering (SWE), terminal use, front-end coding, cybersecurity, and 3D creation. Cascade-3 builds on our earlier Nemotron-Cascade and Cascade-2 work. It is trained with Cascade RL and multi-domain on-policy distillation (MOPD).

It is post-trained from NVIDIA-Nemotron-3-Nano-30B-A3B-Base-BF16, the same base model as Nemotron-Cascade 2, and is released under the OpenMDW License Agreement, version 1.1.

![Nemotron-Labs-Cascade-3-30B-A3B compared with Qwen3.6, Qwen3.8, Qwen4, Inkling2 Mini, and Muse Glimmer-30B on eight agentic coding benchmarks and GPQA-Diamond.](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/b8/b89f074e77633fb01e9d91405e9fdb03845bbdd0a3f3c81d9707c583978452fe.png)
