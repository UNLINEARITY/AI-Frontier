# Mistral Large 3

[Official source](https://huggingface.co/mistralai/Mistral-Large-3-675B-Instruct-2512)

From our family of large models, Mistral Large 3 is a state-of-the-art general-purpose Multimodal granular Mixture-of-Experts model with 41B active parameters and 675B total parameters trained from the ground up with 3000 H200s.

This model is the instruct post-trained version in FP8, fine-tuned for instruction tasks, making it ideal for chat, agentic and instruction based use cases. Designed for reliability and long-context comprehension - It is engineered for production-grade assistants, retrieval-augmented systems, scientific workloads, and complex enterprise workflows.

Mistral Large 3 is deployable on-premises in:

FP8 on a single node of B200s or H200s.

NVFP4 on a single node of H100s or A100s.

Mistral Large 3 consists of two main architectural components:

A Granular MoE Language Model with 673B params and 39B active

A 2.5B Vision Encoder

Vision: Enables the model to analyze images and provide insights based on visual content, in addition to text.

Multilingual: Supports dozens of languages, including English, French, Spanish, German, Italian, Portuguese, Dutch, Chinese, Japanese, Korean, Arabic.

Agentic: Offers best-in-class agentic capabilities with native function calling and JSON outputting.

Large Context Window: Supports a 256k context window.

Not a dedicated reasoning model: Dedicated reasoning models can outperform Mistral Large 3 in strict reasoning use cases.

Behind vision-first models in multimodal tasks: Mistral Large 3 can lag behind models optimized for vision tasks and use cases.

Complex deployment: Due to its large size and architecture, the model can be challenging to deploy efficiently with constrained resources or at scale.

We compare Mistral Large 3 to similar sized models.

The Mistral Large 3 Instruct FP8 format can be used on one 8xH200 node. We recommend to use this format if you plan to fine-tuning as it can be more precise than NVFP4 in some situations.

![image](../../figures/mistral/mistral-large-3-model-card/figure-01.png)

![image](../../figures/mistral/mistral-large-3-model-card/figure-02.png)

![image](../../figures/mistral/mistral-large-3-model-card/figure-03.png)
