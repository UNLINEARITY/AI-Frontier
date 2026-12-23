# Thinker-WM model card (Hugging Face, official UBTECH-Robotics org)

[Official source](https://huggingface.co/UBTECH-Robotics/Thinker-WM)

## Model Description

Thinker-WM is a unified multimodal world model that jointly models and generates RGB, depth, and action through a shared intermediate Transformer backbone with modality-specific input/output experts. It is pretrained on 20K hours of egocentric data and 10K hours of robot data (≈4K hours with aligned depth supervision), and ranks 1st on three public benchmarks: EWMBench, World Olympiad, and World Arena.

This repository contains the official inference release of the model weights. For full documentation, installation, and usage, see the GitHub repository.

Thinker-WM is evaluated on embodied world-model benchmarks covering real-robot and simulated environments, together with controlled evaluations of action conditioning and geometric prediction.
