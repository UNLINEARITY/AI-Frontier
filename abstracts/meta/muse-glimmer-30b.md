# Muse Glimmer 30B: An On-Device Agentic Model

[Official source](https://arxiv.org/abs/2610.24628)

We introduce Muse Glimmer, an open-source 30B parameter causal language model with perception encoder, purpose-built for autonomous agentic tasks on consumer hardware. Muse Glimmer integrates multi-step reasoning, reliable tool use and failure recovery into a single model that runs locally on consumer devices without requiring cloud infrastructure. The model accepts text and image inputs and produces text outputs, was trained on data from over a hundred languages, and is quantized to approximately 4-bit precision for efficient single-GPU inference. Muse Glimmer achieves state-of-the- art performance for its size class on agentic benchmarks, setting a new standard compared to the models of its size: Gemma4-31B and Qwen3.6-27B on tool use, multi-step planning, and agentic task completion. We release the model under the Apache 2.0 license to foster open-source development of capable, safe, local AI agents.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/6a/6a00450b6725542377930bcf740bda1df50dcd977084c6c475b794eeb4fdc81a.png)

Power law fits of bits-per-byte with respect to GPU-Hrs for the three ladders under consideration (GPU-Hrs is estimated based on final target model MFU). The dense ladder uses 550 TPP, while the MoE ladders use 2,800 TPP (1:8 sparsity) and 6,000 TPP (1:16 sparsity).

p. 3

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/1a/1a41d004b4e9cfd7c0e6a310855eda991c71fee1875adb4f60862dd76233cad2.png)

Muse Glimmer capability radar chart. We compare Muse Glimmer at high reasoning strength against the competitive open models Gemma4-31B and Qwen3.6-27B

p. 5

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/64/64cd1b11050ba6ac32e713d21ca92856db83d0576a80236e54859868f34c41fc.png)

Memory and held-out validation quality of the evaluated PTQ methods. (left) Language-model weight size against mean ∆NLL across held-out text and code data. The chosen deployment profiles are highlighted. (center–right) Text and code ∆NLL for the same methods, ordered from lowest to highest within each panel. Lower values are better.

p. 11
