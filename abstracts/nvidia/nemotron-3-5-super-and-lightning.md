# Nemotron 3.5 Super and Lightning: Open, Efficient Mixture-of-Experts Hybrid Mamba-Transformer Models for Agentic AI

[Official source](https://arxiv.org/abs/2610.38095)

## Abstract.

We introduce Nemotron 3.5 Super and Nemotron 3.5 Lightning, open and efficient Mixture-of-Experts Hybrid Mamba-Transformer models designed for reasoning, long-context understanding, and agentic workloads. Super is a 120B-parameter, 12B-active multimodal model, while Lightning is a smaller 30B-parameter, 3B-active text model; both designed for efficient deployment. Both models combine large-scale distillation, long-context training, and native speculative decoding, while Super further incorporates Indic continued pretraining and agentic software-engineering mid-training. We develop a comprehensive post-training pipeline spanning supervised fine-tuning and reinforcement learning (RLVR and RLHF), complemented in Super by specialized teacher training and multi- teacher on-policy distillation (MOPD). This transforms Super from a text-only base model into a multimodal agent capable of reasoning over text, images, video, and interactive tool environments. We further explore test-time scaling through parallel agent execution and self-verification. Across training and deployment, we jointly optimize capability and efficiency. Indic continued pretraining improves Indian-language benchmarks by up to 9.82 percentage points, while agentic mid-training strengthens software-engineering capabilities and robustness across agent harnesses. The post-trained Super model achieves 51.78% on SWE-bench Pro, surpassing Nemotron 3 Ultra despite using approximately 4.6× fewer active parameters. Post-training MTP boosting improves speculative- decoding acceptance length by up to 21.8% under probabilistic draft sampling, while NVFP4 quantization achieves 99.62% median accuracy recovery relative to BF16. Inference optimizations enable up to 4,856 output tokens/s/GPU on GB200 while sustaining at least 50 tokens/s/user. Under the evaluated interactive agentic workload, NVFP4 achieves 2.43× the throughput of BF16, while Nemotron 3.5 Super delivers 2.34× and 1.90× the throughput of Qwen3.5 and Qwen3.8 Flash-Next, respectively. We release base, BF16 post-trained, and NVFP4-quantized model checkpoints, alongside standalone parallel speculative drafters (LiLiCorr, DFlash, and DSpark), with accompanying model cards, pretraining and post-training datasets, cookbooks, and training recipes.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/fb/fb27d6dd3104e167c7652cdc3d9e3c8ddc0c773b387b5555fe4b89731e84aacd.png)

Figure 1 | Benchmark performance of Nemotron 3.5 Super (120B-A12B) compared with six leading open models across agentic tasks, code generation, mathematical and scientific reasoning, multimodal understanding, long-context reasoning, and chat preference. Higher scores indicate better performance. Full evaluation results and methodology are provided in Section 3.8 and Table 10.

p. 2

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/6e/6e2b56d6117949693424f50179c4669a441554430d15412ad56aac92f11f7281.png)

Figure 4 | Overview of the Super-V3.5-VL post-training pipeline. Teacher models are developed from a shared trunk through supervised fine-tuning (SFT) and reinforcement learning (RL) stages, specializing in different capabilities. These teacher models are subsequently merged into a unified student model through MoPD (Multi-Teacher On-Policy Distillation).

p. 13

![Figure 7](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/0a/0a7760652c1e7cdcb08a12a7d1f85248c47c6865c7b7e282ace8ca7dd2fa5ae0.png)

Figure 7 | Accuracy–compute trade-off on SWE-bench Pro. We evaluate each model, record the resulting agent trajectories, and use the captured traces to benchmark task throughput (tasks per hour). The vertical axis reports Pass@1 accuracy averaged over three evaluation runs. The horizontal axis reports the aggregate GPU time, in GPU-hours, required to complete 2,193 tasks (three repeats of the public set). The compute footprint is four NVIDIA B200 GPUs. All models use NVFP4 precision except DeepSeek V4 Flash 0731, which uses MXFP4.

p. 27

![Figure 8](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/92/92ad13b4c9e80fa6d1b8e85813113eb8085ab4d189152029e34002c460300613.png)

Figure 8 | Nemotron 3.5 Super performance across six agent harnesses on SWE-bench Pro and Terminal-Bench 2.1, using unmodified harness system prompts and standard configurations. For SWE-bench Pro, Git history is removed and a user instruction prohibits cheating or seeking online resources.

p. 27
