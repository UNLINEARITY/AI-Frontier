# Llama Guard 3-1B-INT4: Compact and Efficient Safeguard for Human-AI Conversations

[Official source](https://arxiv.org/abs/2411.17713)

This paper presents Llama Guard 3-1B-INT4, a compact and efficient Llama Guard model, which has been open-sourced to the community during Meta Connect 2024. We demonstrate that Llama Guard 3-1B-INT4 can be deployed on resource-constrained devices, achieving a throughput of at least 30 tokens per second and a time-to-first-token of 2.5 seconds or less on a commodity Android mobile CPU. Notably, our experiments show that Llama Guard 3-1B-INT4 attains comparable or superior safety moderation scores to its larger counterpart, Llama Guard 3-1B, despite being approximately 7 times smaller in size (440MB).

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/f5/f5fa49b22c68e024b1f18a3959adeafaf5a28fbaa1d6b2ec0bcac543ab2293a9.png)

Figure 2 Exporting and lowering quantized model for ExecuTorch runtime.

p. 3

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/01/018f4dd7600cd804835ffffb98bad1a2d0dfa527306aead9ad33cd254c97e87e.png)

Figure 3 Visualization of the compression pipeline.

p. 4

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/d274bba0e5c7a837d69c3436113e38b4fb0857d0/objects/sha256/e2/e23752983d3ced8040468d8dc6883e98a271653a3b7c693821a0a2cabddd5c2a.png)

Table 1 Quantitative comparison between models

p. 6
