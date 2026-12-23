# HY-Motion 1.0: Scaling Flow Matching Models for Text-To-Motion Generation

[Official source](https://arxiv.org/abs/2512.23464)

## Abstract

We present HY-Motion 1.0, a series of state-of-the-art, large-scale, motion genera- tion models capable of generating 3D human motions from textual descriptions. HY-Motion 1.0 represents the first successful attempt to scale up Diffusion Trans- former (DiT)-based flow matching models to the billion-parameter scale within the motion generation domain, delivering instruction-following capabilities that significantly outperform current open-source benchmarks. Uniquely, we introduce a comprehensive, full-stage training paradigm — including large-scale pretraining on over 3,000 hours of motion data, high-quality fine-tuning on 400 hours of curated data, and reinforcement learning from both human feedback and reward models — to ensure precise alignment with the text instruction and high motion quality. This framework is supported by our meticulous data processing pipeline, which performs rigorous motion cleaning and captioning. Consequently, our model achieves the most extensive coverage, spanning over 200 motion categories across 6 major classes. We release HY-Motion 1.0 to the open-source community to foster future research and accelerate the transition of 3D human motion generation models towards commercial maturity.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/1c/1c0dafede389af1f805e48a9d5403dc3217b4f0f0965ee5582e8921555d34938.png)

Figure 1:

p. 1

![Figure 4](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ee/ee38e4a7f3c08285df9f7a333e58e1fc04b2e55ca4cbed3c805231a9f922d466.png)

Figure 4: Overview of the HY-Motion 1.0 framework.

p. 5

![Figure 5](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/6e/6e81d9b07b3eb5ff7b4062cecde8c1d66ebee6a1a930b6347786471a18ad73d0.png)

Figure 5: Model architecture of our HY-Motion DiT.

p. 6
