# GPT-4 Technical Report

[Official source](https://arxiv.org/abs/2303.08774)

## Abstract

We report the development of GPT-4, a large-scale, multimodal model which can accept image and text inputs and produce text outputs. While less capable than humans in many real-world scenarios, GPT-4 exhibits human-level performance on various professional and academic benchmarks, including passing a simulated bar exam with a score around the top 10% of test takers. GPT-4 is a Transformer-based model pre-trained to predict the next token in a document. The post-training alignment process results in improved performance on measures of factuality and adherence to desired behavior. A core component of this project was developing infrastructure and optimization methods that behave predictably across a wide range of scales. This allowed us to accurately predict some aspects of GPT-4’s performance based on models trained with no more than 1/1,000th the compute of GPT-4.

![Figure 11](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/e658239442ffe11253a9afc7f99f903e5b95e1de/objects/sha256/c4/c4181adfb8251a899ff4aff1848e34f03b2e6dcf0cfdeabefddbe662c85fe9d0.png)

Figure 11: Results on IF evaluations across GPT3.5, GPT3.5-Turbo, GPT-4-launch

p. 98
