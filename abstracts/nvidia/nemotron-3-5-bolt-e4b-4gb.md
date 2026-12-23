# Nemotron 3.5 Bolt E4B 4GB: An Open and Efficient Small Language Model for Fast Conversational Agents

[Official source](https://arxiv.org/abs/2611.20771)

## Abstract.

We introduce Nemotron 3.5 Bolt E4B 4GB, an open and efficient small language model further post-trained from Gemma-4-E4B-it and optimized for speed and intelligence per GB of memory used for fast conversational agents. The model carries forward Gemma’s strong conversational capabilities and further improves multi-turn tool use, instruction following, and input grounding for fast, local voice/device assistants, interactive personas, and embedded/Edge interfaces. The model combines natural conversation with multi-turn agentic capabilities to power voice/device assistants, interactive characters and robotic/IoT interfaces running on GeForce RTX, Jetson, and RTX/DGX Spark. Experiments on 21 benchmarks show that Nemotron 3.5 Bolt E4B 4GB achieves the highest average accuracy while generating the fewest output tokens in both reasoning and non-reasoning modes, compared with Gemma-4-E4B-it and Qwen3.5-4B. The model is released with a DFlash drafter. With DFlash, Bolt E4B achieves 2.74× the per-user decode speed of inference without speculative decoding at concurrency 1, and 1.21× the generation throughput of Gemma-4-E4B-it with MTP at batch size 1.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/8f/8f734addf8be0129a09ab9da1cd6ea916fb1f4a417e30c3cd6cb5fbbebc71590.png)

Average benchmark score versus time to first token (TTFT). Scores are averaged across MultiChallenge, RoleMRC, BFCL-v3, IHEval, SysBench, and RelyToolBench. Local models use Q4_K_M quantization and are measured on RTX 5090 with input/output sequence lengths of approximately 3,000/50 tokens. Cloud reference results (score; TTFT): Gemini 3.8 Flash (77.1; 2,449.5ms) and Claude Sonnet 5.5 (76.2; 3,002.2ms).

p. 1

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f0/f046300550616abd2b6c1cd9e40b91a4756124acd7c4e6172d1c12ac9922b418.png)

Average benchmark score versus mean output token count across 21 benchmarks in reasoning and non-reasoning settings. Higher scores and fewer output tokens indicate higher quality and greater response conciseness, respectively. The horizontal axis uses a logarithmic scale.

p. 8

![Figure](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/82/82a59a716b4b34333dc6b587673c661a1a52043390df3b04f238218a31b8569a.png)

Reachy Mini running on Jetson Orin Nano 8GB.

p. 8
