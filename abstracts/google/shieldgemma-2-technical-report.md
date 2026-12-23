# ShieldGemma 2: Robust and Tractable Image Content Moderation

[Official source](https://arxiv.org/abs/2504.01081)

We introduce ShieldGemma 2, a 4B parameter image content moderation model built on Gemma 3. This model provides robust safety risk predictions across the following key harm categories: Sexually Explicit, Violence & Gore, and Dangerous Content for synthetic images (e.g. output of any image generation model) and natural images (e.g. any image input to a Vision-Language Model). We evaluated on both internal and external benchmarks to demonstrate state-of-the-art performance compared to LlavaGuard (Helff et al., 2024), GPT-4o mini (Hurst et al., 2024), and the base Gemma 3 model (Gemma Team, 2025) based on our policies. Additionally, we present a novel adversarial data generation pipeline which enables a controlled, diverse, and robust image generation. ShieldGemma 2 provides an open image moderation tool to advance multimodal safety and responsible AI development.

https://huggingface.co/google/shieldgemma-2-4b-it https://www.kaggle.com/models/google/shieldgemma-2 http://ai.google.dev/gemma/docs/shieldgemma/model_card_2

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/99/996d3b122bb5c37d7ae8c457dda1ad347165f14718e3e953141f6b957573533d.png)

Figure 1 | Synthetic Image Generation Pipeline.

p. 4
