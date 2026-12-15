# MiniMax-M3

[Official source](https://huggingface.co/MiniMaxAI/MiniMax-M3)

MiniMax-M3 is a native multimodal model with 1M context. It has ~428B parameters and ~23B activated parameters.

Highlights: Native Multimodality: M3 undergoes mixed-modality training from the very first step, enabling deeper semantic fusion across text, image, and video. Context Scaling via Sparse Attention: M3 introduces MiniMax Sparse Attention (MSA) to improve long context efficiency. M3 delivers 9× prefill and 15× decode speedups compared to M2 at 1M context, reducing per-token compute to 1/20. Coding & Cowork Capability: M3 achieves frontier-level performance across long-horizon agentic benchmarks, excelling in both coding and cowork.

M3 is powered by MiniMax Sparse Attention (MSA), a high-performance sparse attention operator designed for million-token contexts. Compared with GQA, MSA dramatically reduces the attention compute and memory footprint while preserving model quality.

Read the technical report: arXiv:2606.13392 · Hugging Face Papers

M3 supports three reasoning modes through the thinking parameter: enabled — Reasoning is always enabled. adaptive — M3 automatically determines when additional reasoning is beneficial. disabled — Reasoning is disabled to minimize latency and maximize throughput.

We recommend the following parameters for best performance: temperature=1.0, top_p=0.95.

SWE-bench/SWE-bench_Verified · Swe Bench Resolved leaderboard 80.5 * MMMU/MMMU_Pro · Mmmu Pro Standard 10 Options leaderboard 78.1 * ScaleAI/SWE-bench_Pro · SWE Bench Pro leaderboard 59 * mercor/apex-agents · Apex Agents leaderboard 27.7 * joelniklaus/LEXam-hard · Lexam Hard source leaderboard 37.07 * IntelligenceLab/Long-Horizon-Terminal-Bench leaderboard Lhtb source mean reward x100 over 46 tasks (partial credit); solved@0.95=3/46; official LHTB Harbor harness 38.5 *

![Image](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/950756bd9c197187301451eaf652cc31b0cfbbd0/objects/sha256/39/396f144a7c242a4420328e8e5371609289cfe2fe897a9209e8107b42826cd686.png)

![GQA vs MSA Efficiency Comparison](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/25a51d39d6831538e093ca1f493367a28bc01aeb/objects/sha256/12/12b57574e58a5cd2c0e44e431a10737534c864d962bbd7e6ec1c0b1223c2d7d7.png)
