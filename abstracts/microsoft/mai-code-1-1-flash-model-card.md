# MAI-Code-1.1-Flash Model Card

[Official source](https://microsoft.ai/models/mai-code-1-flash/)

## Description

MAI-Code-1.1-Flash is a text-to-text and image-to-text coding model built for fast, efficient assistance in everyday developer workflows. The model is optimized to deliver high-quality coding help with low latency and low serving cost, making it well-suited for tasks such as agentic coding in real repositories, repository question answering, refactoring, and tool-using developer scenarios.

## Training, testing and validation

MAI-Code-1.1-Flash was trained end to end by Microsoft on carefully curated data using Microsoft infrastructure and data pipelines. The development pipeline spans pre-training, mid-training, supervised fine-tuning, and reinforcement learning, starting from MAI- Thinking-1's compressed 5B-active-parameter mid-training checkpoint. A lightweight supervised fine-tuning stage on curated instruction-following and agentic task data was applied on top of that mid-training checkpoint to establish reliable instruction- and format-following behavior.

p. 3

![Table](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/26/2673f7fec7cbe0734b821e4fdb8819424b4fb83737dd528051da9c90a9dd62c7.png)

p. 5

![Table](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/03941de820976d0796807abab8baa8107c3786a2/objects/sha256/51/5144fea694891dbc00d098448ca0f3d2036b0bd483a85e3797aa80d8d7380fdc.png)

p. 5
