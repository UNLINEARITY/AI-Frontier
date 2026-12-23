# Mistral Large 4

[Official source](https://mistral.ai/news/mistral-large-4-oss/)

## Abstract

We introduce Mistral Large 4 (ML4), a 52B active, 1T total parameter multimodal mixture-of-experts model designed for reasoning and long-horizon agentic tasks. We build a scalable agent-based pipeline that authors and verifies executable envi- ronments for software engineering, cybersecurity, and knowledge work. Mistral Large 4 achieves competitive performance on code, cybersecurity, and held-out agentic benchmarks, including 19.7% on FrontierCode 2.0, 41% on Terminal- Bench 4.0, and 50.9% on the Artificial Analysis Cyber Index. Efficient serving combines sparse attention, optimized context parallelism, prefill–decode disag- gregation, and speculative decoding. Calibrated NVFP4 quantization reduces the checkpoint to 606 GB while matching the FP8 reference on evaluations, enabling deployment on four GB300 GPUs. Multiple-teacher distillation provides high, medium, and low reasoning-effort modes, allowing users to control the trade-off between token consumption and performance.

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/f6/f62283855d706a58899b2e062bbd0c423b95b7a89c34c377180a7a203a0e61ec.png)

Figure 3: The initial attention-sharing architecture with CLA and YOCO.

p. 5

![Figure 9](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/cf/cf3e410f11081abc436913ba6f3850e5ac893feb35d9c07464c082516e6118f4.png)

Figure 9: The task generation pipeline.

p. 9

![Figure 13](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/40/40ae3a313b1f337a3832e4a4394f29615de5c9f2aa96564d12547c3fba7ab5aa.png)

Figure 13: Evaluation scores on representative benchmarks across SFT and CISPO training phases.

p. 16

![Figure 16](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/da/da21223f2770cd0ec0a1d82d45fdfee7eddd8593e7c25142c1c0967b6cca9cd7.png)

Figure 16: Effect of inference optimizations on the decode interactivity and output throughput trade- off, measured at 50K input length. Data points are labelled with the number of concurrent requests. Baseline: FP8 model served with an off-the-shelf CP implementation on 8×GB300. Prefill–decode

p. 20
