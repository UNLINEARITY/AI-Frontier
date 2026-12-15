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

![image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/03941de820976d0796807abab8baa8107c3786a2/objects/sha256/5a/5adfea47199dec96d07523acc627ba234d3023eeb875b046a6dc8175c94ffc09.png)

![image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/df1c4f641296430d17d89e53f3df44064f4545e6/objects/sha256/b7/b7dc0e8c604465819a10db9faabe5bba7fada6d41194f9219e108cd4c45a9ef9.png)

![image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/e658239442ffe11253a9afc7f99f903e5b95e1de/objects/sha256/c4/c440d510fe06bfd60c4db89b1b4318890ca4114b808966e6ba7a1555ce3b5e3b.png)
