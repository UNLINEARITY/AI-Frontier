# HY-Motion 1.0: Scaling Flow Matching Models for Text-To-Motion Generation

[Official source](https://arxiv.org/abs/2512.23464)

## Abstract

We present HY-Motion 1.0, a series of state-of-the-art, large-scale, motion genera- tion models capable of generating 3D human motions from textual descriptions. HY-Motion 1.0 represents the first successful attempt to scale up Diffusion Trans- former (DiT)-based flow matching models to the billion-parameter scale within the motion generation domain, delivering instruction-following capabilities that significantly outperform current open-source benchmarks. Uniquely, we introduce a comprehensive, full-stage training paradigm — including large-scale pretraining on over 3,000 hours of motion data, high-quality fine-tuning on 400 hours of curated data, and reinforcement learning from both human feedback and reward models — to ensure precise alignment with the text instruction and high motion quality. This framework is supported by our meticulous data processing pipeline, which performs rigorous motion cleaning and captioning. Consequently, our model achieves the most extensive coverage, spanning over 200 motion categories across 6 major classes. We release HY-Motion 1.0 to the open-source community to foster future research and accelerate the transition of 3D human motion generation models towards commercial maturity.

![Figure 1](../../figures/tencent/hy-motion-1-0/figure-01.png)

Figure 1:

p. 1

![Figure 4](../../figures/tencent/hy-motion-1-0/figure-02.png)

Figure 4: Overview of the HY-Motion 1.0 framework.

p. 5

![Figure 5](../../figures/tencent/hy-motion-1-0/figure-03.png)

Figure 5: Model architecture of our HY-Motion DiT.

p. 6
