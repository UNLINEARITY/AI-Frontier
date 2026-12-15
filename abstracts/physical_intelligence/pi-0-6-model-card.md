# π0.6 Model Card

[Official source](https://website.pi-asset.com/pi06star/PI06_model_card.pdf)

## Introduction

We introduce π0.6, our newest vision-language-action (VLA) model that builds on top of π0.5 [2] and achieves stronger performance across tasks. π0.6 preserves the hierarchical design of π0.5, providing high-level subtask prediction and low-level action generation. It incorporates a few changes involving the pre-trained VLM backbone and prompt design (Section 2), as well as the training datasets (Section 3). Section 4 analyzes the improvement in performance of π0.6 compared to π0.5 on a range of tasks that require dexterity and generalization. These experiments evaluate each model out of the box, without finetuning. This model has also been adopted as the base model for π∗ 0.6 [7] where it is further improved through real-world reinforcement learning.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/524959f22c3c2d51996bae667d87bf0ddaac511e/objects/sha256/82/82521626202ff59ff13310ab4837ec06b442d4c6de25bb683da4da0f26cca493.png)

Figure 1: π0.6 model architecture.

p. 2

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d51cc92eb2101e09f9b88aa601dab3e0ef912c07/objects/sha256/7d/7dbf52403e1944ac0ef7817133cd6e15ba28c6d26f6dd791e78be2fb8cbea8c8.png)

Figure 3: Out-of-the-box evaluation results in mobile tasks. The highest y-tick value in task progress is the maximum possible value for the task. π0.6 improves speed in all tasks and also the average task progress if it is not saturated yet.

p. 3
