# Mistral Large 4

[Official source](https://mistral.ai/news/mistral-large-4-oss/)

## Abstract

We introduce Mistral Large 4 (ML4), a 52B active, 1T total parameter multimodal mixture-of-experts model designed for reasoning and long-horizon agentic tasks. We build a scalable agent-based pipeline that authors and verifies executable envi- ronments for software engineering, cybersecurity, and knowledge work. Mistral Large 4 achieves competitive performance on code, cybersecurity, and held-out agentic benchmarks, including 19.7% on FrontierCode 2.0, 41% on Terminal- Bench 4.0, and 50.9% on the Artificial Analysis Cyber Index. Efficient serving combines sparse attention, optimized context parallelism, prefill–decode disag- gregation, and speculative decoding. Calibrated NVFP4 quantization reduces the checkpoint to 606 GB while matching the FP8 reference on evaluations, enabling deployment on four GB300 GPUs. Multiple-teacher distillation provides high, medium, and low reasoning-effort modes, allowing users to control the trade-off between token consumption and performance.

![Figure 3](../../figures/mistral/mistral-large-4-technical-report/figure-01.png)

Figure 3: The initial attention-sharing architecture with CLA and YOCO.

p. 5

![Figure 9](../../figures/mistral/mistral-large-4-technical-report/figure-02.png)

Figure 9: The task generation pipeline.

p. 9

![Figure 13](../../figures/mistral/mistral-large-4-technical-report/figure-03.png)

Figure 13: Evaluation scores on representative benchmarks across SFT and CISPO training phases.

p. 16

![Figure 16](../../figures/mistral/mistral-large-4-technical-report/figure-04.png)

Figure 16: Effect of inference optimizations on the decode interactivity and output throughput trade- off, measured at 50K input length. Data points are labelled with the number of concurrent requests. Baseline: FP8 model served with an off-the-shelf CP implementation on 8×GB300. Prefill–decode

p. 20
