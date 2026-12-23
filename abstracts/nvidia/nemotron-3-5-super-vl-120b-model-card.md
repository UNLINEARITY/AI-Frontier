# NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 model card

[Official source](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16)

## Description

NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 is the full-precision release of NVIDIA Nemotron 3.5 Super VL, a vision-language model for reasoning, coding, tool use, document understanding, and video understanding. The BF16 weights support customization, domain adaptation, and full-precision evaluation. For optimized deployment, see the NVFP4 release.

The model combines interleaved Mamba-2, Mixture-of-Experts (MoE), and attention layers with a C-RADIO vision encoder and a vision-language connector. It has 120B total parameters and 12B active parameters and supports context lengths up to 1M tokens. Multi-Token Prediction (MTP) enables native speculative decoding.

This model is ready for commercial or non-commercial use.

NVIDIA Nemotron™ is a family of open models with open weights, training data, and recipes, delivering leading efficiency and accuracy for building specialized AI agents.

![image](../../figures/nvidia/nemotron-3-5-super-vl-120b-model-card/figure-01.png)

Additional harness-level coding-agent results for SWE-Bench Pro and Terminal-Bench 2.1 are shown below.

![image](../../figures/nvidia/nemotron-3-5-super-vl-120b-model-card/figure-02.png)
