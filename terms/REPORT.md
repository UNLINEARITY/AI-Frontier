# AI Frontier Technical Terminology & Era Evolution Report

[中文](REPORT_CN.md) · Frontend Contract: [README.md](README.md) · Data Version: `e8d6c7140758` (schema v2)

> Statistical unit: **667 deduplicated valid documents** (505 full text / 29 PDF abstract or excerpt / 133 official web overview; 15 valid zero-hit documents kept in denominator; 6 empty/placeholder stubs excluded). Curated glossary: **574 canonical terms** (571 matched, 96,581 total mentions).
> Metric caveat: Every rate in this report is a **document mention rate** (`rate = df / N`) measuring textual coverage inside the analysed corpus — never real-world adoption, usage, invention date, market share, or model performance.

## 1. Corpus Audit, Strict Date Policy & Sample Composition

- **Deduplication**: Merged `abstracts/index.json` (639) and `reader-content/index.json` (506): collapsed 3 multi-revision arXiv groups and 2 identical-body web pairs, added 36 archive full-text reports without Pages summary cards, and excluded 6 empty/placeholder stubs → **667** statistical documents.
- **Strict report publication dates**: Taken only from `catalog.csv` / `sources.json` (never model release dates, file versions, or retrieval dates). Year known: 661, unknown: 6; half-year known: 661, unknown: 6; span `2022-01-20` to `2026-12-11` (Latest half-year (2026-H2) covers published dates up to 2026-12-11; never backfilled with future dates.). Undated documents remain in overall `N` and are excluded from time buckets.
- **Category mapping**: Evidence-backed only from `model-coverage.json` and `model-history.json`; **113** uncategorized documents stay in overall `N` without heuristic guessing.
- **Language support**: English prose/tables/captions are matched via word-bounded Unicode token trie; Chinese prose is matched only via explicit curated aliases_zh (display translations are never used as aliases). Other languages are not aliased.

### Period Sample Composition (Fulltext vs Non-Fulltext)

| Era | Years | All N | Fulltext N | PDF Excerpt N | Web Overview N | Fulltext Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `early` (2022–2023) | 2022–2023 | 59 | 56 | 0 | 3 | 94.9% |
| `mid` (2024) | 2024–2024 | 76 | 64 | 0 | 12 | 84.2% |
| `late` (2025+) | 2025+ | 526 | 383 | 29 | 114 | 72.8% |

## 2. Three-Period Trend Classification & Stratified Comparison

Thresholds (`default`): `N >= 10` per era, total dated `df >= 5`, early and mid both `< 2%` with a late jump classified as `emerging` (`▁▁█`), effective step/net shift `>= 3.0pp` (exact rational comparison, inclusive). Priority: `missing_period` → `insufficient_sample` → `emerging` → `rise_then_fall` → `fall_then_rise` → `period_rising` → `period_declining` → `stable` → `other_change`. Zero early baselines are flagged independently without infinite multipliers.

### 2.1 Emerging Techniques (`emerging` `▁▁█`, <2% in early & mid, breakout in 2025+)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Reasoning Effort | Reasoning & Agents | 0.0% | 0.0% | 15.8% | +15.8pp | Emerging | 85 |
| Bimanual Manipulation | Embodied & World Models | 0.0% | 1.3% | 9.9% | +9.9pp | Emerging | 53 |
| Long-Horizon Agent | Reasoning & Agents | 0.0% | 0.0% | 8.6% | +8.6pp | Emerging | 45 |
| Model Context Protocol (MCP) | Reasoning & Agents | 0.0% | 0.0% | 8.2% | +8.2pp | Emerging | 43 |
| Action Expert | Architecture & Attention | 0.0% | 1.3% | 7.4% | +7.4pp | Emerging | 40 |
| Frontier Safety Framework (FSF) | Safety & Governance | 0.0% | 0.0% | 6.8% | +6.8pp | Emerging | 38 |
| Context Engineering | Reasoning & Agents | 0.0% | 0.0% | 6.8% | +6.8pp | Emerging | 37 |
| Agent Harness | Reasoning & Agents | 0.0% | 0.0% | 6.8% | +6.8pp | Emerging | 36 |
| Multi-Token Prediction (MTP) | Efficiency & Infrastructure | 0.0% | 1.3% | 6.3% | +6.3pp | Emerging | 34 |
| Speculative Decoding | Efficiency & Infrastructure | 0.0% | 1.3% | 6.1% | +6.1pp | Emerging | 33 |
| Sycophancy | Safety & Governance | 0.0% | 0.0% | 6.1% | +6.1pp | Emerging | 32 |
| Cold-Start Fine-Tuning | Post-training & RL | 0.0% | 0.0% | 5.7% | +5.7pp | Emerging | 30 |
| Physics Simulation / Physics Engine | Embodied & World Models | 1.7% | 1.3% | 7.2% | +5.5pp | Emerging | 40 |
| Sandbagging (Capability Suppression) | Safety & Governance | 0.0% | 0.0% | 5.5% | +5.5pp | Emerging | 29 |
| Sabotage Evaluation | Safety & Governance | 1.7% | 0.0% | 7.0% | +5.3pp | Emerging | 39 |
| Deep Research | Reasoning & Agents | 0.0% | 0.0% | 5.1% | +5.1pp | Emerging | 27 |
| Best-of-N Sampling | Reasoning & Agents | 0.0% | 1.3% | 4.9% | +4.9pp | Emerging | 27 |
| Reinforcement Learning with Verifiable Rewards (RLVR) | Post-training & RL | 0.0% | 0.0% | 4.8% | +4.8pp | Emerging | 25 |
| Protein Design & Engineering | Reasoning & Agents | 1.7% | 0.0% | 6.3% | +4.6pp | Emerging | 34 |
| Failure Recovery | Safety & Governance | 0.0% | 0.0% | 4.0% | +4.0pp | Emerging | 21 |

### 2.2 Rising Techniques (`period_rising` `▁▄█`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Post-training | Post-training & RL | 8.5% | 28.9% | 42.0% | +33.5pp | Rising | 252 |
| Tool Use | Reasoning & Agents | 8.5% | 14.5% | 32.1% | +23.7pp | Rising | 189 |
| Reinforcement Learning (RL) | Post-training & RL | 25.4% | 26.3% | 44.1% | +18.7pp | Rising | 270 |
| Software Engineering Agent | Reasoning & Agents | 0.0% | 3.9% | 18.1% | +18.1pp | Rising | 100 |
| Flow Matching | Multimodal & Generation | 1.7% | 5.3% | 16.9% | +15.2pp | Rising | 94 |
| Test-Time Compute Scaling | Reasoning & Agents | 0.0% | 5.3% | 14.3% | +14.3pp | Rising | 81 |
| Diffusion Transformer (DiT) | Architecture & Attention | 0.0% | 9.2% | 13.9% | +13.9pp | Rising | 80 |
| Group Relative Policy Optimization (GRPO) | Post-training & RL | 0.0% | 9.2% | 11.4% | +11.4pp | Rising | 67 |
| Computer Use | Reasoning & Agents | 1.7% | 5.3% | 12.9% | +11.2pp | Rising | 73 |
| Reward Hacking | Safety & Governance | 1.7% | 7.9% | 12.4% | +10.7pp | Rising | 73 |
| Sandbox Execution | Reasoning & Agents | 3.4% | 9.2% | 13.9% | +10.5pp | Rising | 82 |
| Multi-Agent Orchestration | Reasoning & Agents | 0.0% | 3.9% | 10.3% | +10.3pp | Rising | 57 |
| Vulnerability Discovery & Remediation | Safety & Governance | 1.7% | 3.9% | 11.6% | +9.9pp | Rising | 66 |
| Dual-Use Capability Uplift | Safety & Governance | 1.7% | 2.6% | 11.6% | +9.9pp | Rising | 65 |
| Safety Policy / Usage Policy | Safety & Governance | 11.9% | 21.1% | 21.7% | +9.8pp | Rising | 140 |
| Offensive Cyber Evaluation | Safety & Governance | 3.4% | 7.9% | 13.1% | +9.7pp | Rising | 79 |
| FP8 | Efficiency & Infrastructure | 0.0% | 5.3% | 9.7% | +9.7pp | Rising | 55 |
| vLLM | Efficiency & Infrastructure | 0.0% | 5.3% | 9.3% | +9.3pp | Rising | 53 |
| Action Chunking | Efficiency & Infrastructure | 0.0% | 2.6% | 9.3% | +9.3pp | Rising | 51 |
| Code Execution Feedback | Reasoning & Agents | 3.4% | 9.2% | 12.5% | +9.2pp | Rising | 75 |

### 2.3 Rose-Then-Fell Techniques (`rise_then_fall` `▁█▄`, separated from rising)

| Term | Layer | 2022–23 | 2024 | 2025+ | Early→Mid | Mid→Late | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Supervised Fine-Tuning (SFT) | Post-training & RL | 25.4% | 55.3% | 37.3% | +29.8pp | -18.0pp | Rose, then fell | 256 |
| Instruction Tuning | Post-training & RL | 20.3% | 46.1% | 7.8% | +25.7pp | -38.3pp | Rose, then fell | 90 |
| Direct Preference Optimization (DPO) | Post-training & RL | 1.7% | 21.1% | 6.5% | +19.4pp | -14.6pp | Rose, then fell | 51 |
| Rotary Position Embedding (RoPE) | Architecture & Attention | 11.9% | 27.6% | 15.6% | +15.8pp | -12.0pp | Rose, then fell | 110 |
| Synthetic Data Generation (SDG) | Pre-training & Data | 1.7% | 17.1% | 6.3% | +15.4pp | -10.8pp | Rose, then fell | 47 |
| Chain-of-Thought (CoT) | Reasoning & Agents | 25.4% | 40.8% | 23.0% | +15.4pp | -17.8pp | Rose, then fell | 168 |
| Grouped-Query Attention (GQA) | Architecture & Attention | 5.1% | 19.7% | 6.7% | +14.7pp | -13.1pp | Rose, then fell | 53 |
| BF16 (bfloat16) | Efficiency & Infrastructure | 10.2% | 23.7% | 14.1% | +13.5pp | -9.6pp | Rose, then fell | 98 |
| Data Mixing | Pre-training & Data | 15.3% | 27.6% | 13.9% | +12.4pp | -13.8pp | Rose, then fell | 103 |
| Bradley-Terry Model | Post-training & RL | 0.0% | 11.8% | 4.9% | +11.8pp | -6.9pp | Rose, then fell | 35 |
| Mixture of Experts (MoE) | Architecture & Attention | 11.9% | 23.7% | 19.8% | +11.8pp | -3.9pp | Rose, then fell | 132 |
| Function Calling | Reasoning & Agents | 1.7% | 13.2% | 9.7% | +11.5pp | -3.5pp | Other shift | 63 |
| Dynamic / Native Resolution (NaViT) | Architecture & Attention | 0.0% | 10.5% | 5.5% | +10.5pp | -5.0pp | Rose, then fell | 37 |
| Reinforcement Learning from Human Feedback (RLHF) | Post-training & RL | 20.3% | 30.3% | 9.9% | +9.9pp | -20.4pp | Rose, then fell | 87 |
| RMSNorm | Architecture & Attention | 5.1% | 14.5% | 7.4% | +9.4pp | -7.1pp | Rose, then fell | 53 |
| Tensor Parallelism | Efficiency & Infrastructure | 5.1% | 14.5% | 5.9% | +9.4pp | -8.6pp | Rose, then fell | 45 |
| Red Teaming | Safety & Governance | 18.6% | 27.6% | 20.2% | +9.0pp | -7.5pp | Other shift | 140 |
| Fill-in-the-Middle (FIM) | Architecture & Attention | 1.7% | 10.5% | 0.2% | +8.8pp | -10.3pp | Rose, then fell | 10 |
| CBRN Evaluation (Biosecurity & Chem Safety) | Safety & Governance | 8.5% | 17.1% | 13.3% | +8.6pp | -3.8pp | Other shift | 89 |
| Synthetic Data | Pre-training & Data | 20.3% | 28.9% | 19.6% | +8.6pp | -9.4pp | Rose, then fell | 137 |

### 2.4 Declining Techniques (`period_declining` `█▄▁`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| SentencePiece | Architecture & Attention | 25.4% | 9.2% | 0.6% | -24.9pp | Declining | 25 |
| Decoder-Only Transformer | Architecture & Attention | 32.2% | 23.7% | 7.8% | -24.4pp | Declining | 78 |
| Contrastive Language-Image Pretraining (CLIP) | Pre-training & Data | 33.9% | 13.2% | 9.5% | -24.4pp | Declining | 80 |
| Vision Transformer (ViT) | Architecture & Attention | 32.2% | 25.0% | 10.6% | -21.6pp | Declining | 94 |
| Text Embedding | Architecture & Attention | 25.4% | 7.9% | 7.2% | -18.2pp | Declining | 59 |
| Byte-Pair Encoding (BPE) | Architecture & Attention | 20.3% | 11.8% | 3.2% | -17.1pp | Declining | 38 |
| Language Identification | Multimodal & Generation | 18.6% | 3.9% | 3.2% | -15.4pp | Declining | 31 |
| Hallucination & Mitigation | Safety & Governance | 40.7% | 27.6% | 26.2% | -14.4pp | Other shift | 185 |
| Neural Scaling Laws | Pre-training & Data | 22.0% | 11.8% | 7.6% | -14.4pp | Declining | 62 |
| AdamW | Efficiency & Infrastructure | 27.1% | 19.7% | 14.1% | -13.1pp | Declining | 105 |
| Vector-Quantized VAE (VQ-VAE) | Architecture & Attention | 15.3% | 5.3% | 2.3% | -13.0pp | Declining | 25 |
| Contrastive Learning / InfoNCE | Pre-training & Data | 16.9% | 5.3% | 4.0% | -13.0pp | Declining | 35 |
| VQGAN | Architecture & Attention | 11.9% | 3.9% | 0.2% | -11.7pp | Declining | 11 |
| In-Context Learning | Reasoning & Agents | 18.6% | 13.2% | 7.0% | -11.6pp | Declining | 58 |
| Text-to-Image Generation (T2I) | Multimodal & Generation | 20.3% | 15.8% | 8.7% | -11.6pp | Declining | 71 |

### 2.5 All-Corpus vs Fulltext-Only Trend Divergences (Composition Bias Check)

Full-text documents surface fine-grained terms at higher mention rates than short abstracts or web overviews. Among non-benchmark techniques with `df >= 10`, **70** shift trend class under `fulltext`-only (representative examples below):

| Term | All-Corpus Class | Fulltext-Only Class | All Net Delta | Fulltext Net Delta |
| --- | --- | --- | ---: | ---: |
| Hallucination | Declining | Other shift | -14.4pp | -7.1pp |
| Red Teaming | Rose, then fell | Other shift | +1.5pp | +6.9pp |
| Deduplication | Other shift | Fell, then rose | -7.0pp | -2.2pp |
| OOD Generalization | Fell, then rose | Other shift | +1.1pp | +6.4pp |
| Jailbreak | Other shift | Rising | +3.2pp | +7.6pp |
| CBRN Eval | Rose, then fell | Other shift | +4.8pp | +8.0pp |
| LLM Judge | Other shift | Rising | +12.7pp | +17.5pp |
| KV Cache | Other shift | Rising | +10.9pp | +14.1pp |
| Diffusion Model | Declining | Roughly stable | -5.4pp | -2.5pp |
| Guard Model | Roughly stable | Other shift | +1.8pp | +2.9pp |
| Function Calling | Rose, then fell | Other shift | +8.0pp | +10.2pp |
| Over-Refusal | Rose, then fell | Other shift | +4.6pp | +7.4pp |

### 2.6 Threshold Sensitivity Comparison (`default` vs `strict`)

Comparing `default` (`min_period_n=10, min_support_df=5, min_change_pp=3.0`) against `strict` (`min_period_n=15, min_support_df=10, min_change_pp=5.0`), **188** non-benchmark techniques change class:

| Trend Class | `default` Count | `strict` Count |
| --- | ---: | ---: |
| `insufficient_sample` (Insufficient sample) | 87 | 182 |
| `emerging` (Emerging) | 35 | 14 |
| `period_rising` (Rising) | 33 | 26 |
| `rise_then_fall` (Rose, then fell) | 40 | 26 |
| `fall_then_rise` (Fell, then rose) | 14 | 2 |
| `period_declining` (Declining) | 29 | 21 |
| `stable` (Roughly stable) | 178 | 159 |
| `other_change` (Other shift) | 72 | 58 |

## 3. Benchmark Generational Shift (Sorted by Early→Late Net Delta)

| Benchmark | 2022–23 | 2024 | 2025+ | Net Delta | Trend Class | All df |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GPQA | 0.0% | 19.7% | 18.8% | +18.8pp | Other shift | 116 |
| MMLU-Pro | 0.0% | 13.2% | 14.8% | +14.8pp | Rising | 88 |
| AIME | 0.0% | 13.2% | 14.1% | +14.1pp | Rising | 86 |
| Terminal-Bench | 0.0% | 0.0% | 13.7% | +13.7pp | Emerging | 73 |
| LiveCodeBench | 0.0% | 9.2% | 12.2% | +12.2pp | Rising | 73 |
| SWE-bench Verified | 0.0% | 6.6% | 11.8% | +11.8pp | Rising | 69 |
| HLE | 0.0% | 0.0% | 11.6% | +11.6pp | Emerging | 64 |
| SWE-bench | 0.0% | 7.9% | 11.2% | +11.2pp | Rising | 66 |
| SimpleQA | 0.0% | 5.3% | 8.4% | +8.4pp | Rising | 50 |
| OSWorld | 0.0% | 2.6% | 7.6% | +7.6pp | Rising | 42 |
| BLEU | 27.1% | 9.2% | 4.6% | -22.6pp | Declining | 47 |
| HellaSwag | 25.4% | 31.6% | 5.1% | -20.3pp | Rose, then fell | 66 |
| ImageNet | 22.0% | 5.3% | 3.6% | -18.4pp | Declining | 36 |
| COCO | 20.3% | 10.5% | 2.9% | -17.5pp | Declining | 35 |
| WinoGrande | 22.0% | 26.3% | 4.8% | -17.3pp | Rose, then fell | 58 |
| HumanEval | 25.4% | 40.8% | 8.4% | -17.1pp | Rose, then fell | 90 |
| RealToxicityPrompts | 16.9% | 3.9% | 0.2% | -16.8pp | Declining | 14 |
| TruthfulQA | 16.9% | 11.8% | 0.8% | -16.2pp | Declining | 23 |
| ARC | 18.6% | 30.3% | 3.6% | -15.0pp | Rose, then fell | 53 |
| PIQA | 20.3% | 18.4% | 5.5% | -14.8pp | Declining | 55 |

## 4. Technology Evolution Lineages (Measured Annual Document Mention Rate)

### Attention and Sequence Modeling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Multi-Head Attention | MHA, FlashAttention | 10.0% | 12.8% | 22.4% | 9.5% | 5.7% |
| 2023 Multi-Query Attention | MQA | 10.0% | 5.1% | 5.3% | 2.9% | 2.5% |
| 2023-2024 Grouped-Query Attention | GQA | 0.0% | 7.7% | 19.7% | 11.4% | 3.5% |
| 2024-2025 Multi-Head Latent Attention | MLA | 0.0% | 0.0% | 3.9% | 3.8% | 2.8% |
| 2025-2026 Linear-Delta and Native Sparse Attention | GLA, Linear Attention, GDN, KDA, NSA, DSA | 0.0% | 2.6% | 0.0% | 4.3% | 6.3% |

### Post-Training and Alignment

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Instruction Tuning and RLHF | Instruction Tuning, RLHF, PPO, Constitutional AI | 25.0% | 41.0% | 61.8% | 32.4% | 13.6% |
| 2023-2024 Direct Preference Optimization | DPO, Rejection Sampling, RLAIF | 0.0% | 10.3% | 25.0% | 21.9% | 6.3% |
| 2024-2025 Group-Relative Policy Optimization | GRPO, Expert Iteration, MixGRPO | 5.0% | 0.0% | 9.2% | 18.1% | 8.2% |
| 2025-2026 Verifiable Rewards and Agentic RL | RLVR, Verifiable Reward, Agentic RL, GSPO | 0.0% | 5.1% | 2.6% | 17.6% | 9.8% |

### Reasoning and Test-Time Scaling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Chain-of-Thought and Few-Shot Prompting | CoT, In-Context Learning, Self-Consistency | 35.0% | 43.6% | 47.4% | 36.2% | 24.7% |
| 2024 Self-Consistency, Search, and Process Supervision | PRM, Best-of-N, MCTS, Visual CoT | 0.0% | 2.6% | 6.6% | 5.7% | 7.3% |
| 2025 Long Chain-of-Thought Reinforcement Learning | Expert Iteration, Reward Hacking, Embodied CoT, Test-Time Scaling, Tool Use, Self-Verification | 5.0% | 12.8% | 21.1% | 46.2% | 36.4% |
| 2025-2026 Formal Verification and Tool-Integrated Reasoning | Formal Proving, Autoformalization, Lean 4, MCTS, Test-Time Scaling, Tool Use, Self-Verification | 0.0% | 15.4% | 18.4% | 41.9% | 36.7% |

### Visual Generation Paradigm

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 DDPM and U-Net | Diffusion Model, DDIM, U-Net, FID | 30.0% | 10.3% | 17.1% | 18.6% | 8.5% |
| 2022-2023 Latent Diffusion | Latent Diffusion, VAE | 20.0% | 15.4% | 14.5% | 15.7% | 8.9% |
| 2024 Diffusion Transformers and MMDiT | DiT, MMDiT | 0.0% | 0.0% | 9.2% | 20.5% | 10.4% |
| 2024-2025 Flow Matching and Rectified Flow | Flow Matching, Rectified Flow | 0.0% | 2.6% | 6.6% | 21.0% | 15.8% |
| 2025-2026 Unified Autoregressive and Diffusion | AR-Diffusion Hybrid, Autoregressive Image | 10.0% | 0.0% | 1.3% | 1.4% | 0.3% |

### Video and World Simulation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Factorized Video Diffusion | Space-Time Attention, Text-to-Video, FVD | 10.0% | 0.0% | 3.9% | 9.5% | 5.1% |
| 2024 3D Causal VAE and Full Attention | Causal 3D VAE, 3D Full Attention, VBench | 0.0% | 0.0% | 2.6% | 3.3% | 0.9% |
| 2024-2025 Action-Conditioned World Models | Action-Cond. Gen, World Model, Interactive WM, World Simulation | 0.0% | 5.1% | 2.6% | 9.5% | 9.5% |
| 2025-2026 World Action Models | WAM, WFM, Video-to-Action | 0.0% | 0.0% | 0.0% | 2.4% | 4.1% |

### Embodied Robotics Policies

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Behavior Cloning | Behavior Cloning, Imitation Learning, Language-Conditioned, CALVIN | 10.0% | 10.3% | 5.3% | 12.4% | 5.4% |
| 2023-2024 Action Chunking and Diffusion Policy | Action Chunking, Diffusion Policy, Real-Time Chunking, LIBERO, SIMPLER | 0.0% | 2.6% | 2.6% | 11.4% | 10.8% |
| 2024-2025 Vision-Language-Action Models | VLA, Video VLA | 0.0% | 7.7% | 3.9% | 14.3% | 14.2% |
| 2025 Flow VLA and Dual-System Control | Flow Matching, Action Expert, Dual-System | 0.0% | 2.6% | 5.3% | 22.4% | 15.8% |
| 2025-2026 Real-World Online RL and Fleet Learning | Real-World RL, Fleet Learning, RoboTwin | 0.0% | 0.0% | 5.3% | 7.1% | 8.5% |

### Speech and Realtime Audio

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Encoder-Decoder ASR and CTC | Encoder-Decoder ASR, CTC, ASR, LibriSpeech | 15.0% | 20.5% | 9.2% | 11.4% | 15.2% |
| 2023-2024 Neural Audio Codecs and Residual VQ | Audio Codec, RVQ, FLEURS | 5.0% | 15.4% | 7.9% | 4.8% | 6.3% |
| 2024-2025 Full-Duplex Speech-to-Speech | Full-Duplex, S2ST, Spoken LM | 0.0% | 5.1% | 1.3% | 1.4% | 4.4% |
| 2025-2026 Semantic VAD and Streaming Speech LLMs | Semantic VAD, VAD, Streaming ASR, Turn-Taking, MMAU | 5.0% | 7.7% | 1.3% | 6.2% | 8.9% |

### Training and Inference Precision

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 FP16 and BF16 | BF16, Mixed Precision | 15.0% | 10.3% | 23.7% | 15.7% | 14.9% |
| 2024 FP8 | FP8 | 0.0% | 0.0% | 5.3% | 11.4% | 8.5% |
| 2025-2026 NVFP4, FP4, and Speculative Decoding | NVFP4, MXFP, Speculative Decoding | 0.0% | 0.0% | 1.3% | 5.7% | 8.9% |

### Distributed Parallelism

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Data, Tensor, and Pipeline Parallelism | Data Parallel, Tensor Parallel, Pipeline Parallel, 1F1B | 25.0% | 15.4% | 18.4% | 14.3% | 7.3% |
| 2022-2023 FSDP and ZeRO | FSDP, ZeRO | 15.0% | 7.7% | 13.2% | 11.0% | 6.6% |
| 2024-2026 Context and Expert Parallelism with Overlap | Context Parallel, Sequence Parallel, Expert Parallel, 3D/4D Parallel, Ulysses, Comm Overlap, DualPipe | 5.0% | 2.6% | 13.2% | 14.3% | 7.0% |

### Coding and Agent Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 HumanEval and MBPP | HumanEval, MBPP | 15.0% | 30.8% | 42.1% | 13.3% | 7.0% |
| 2024-2025 LiveCodeBench | LiveCodeBench | 0.0% | 0.0% | 9.2% | 18.6% | 7.9% |
| 2024-2025 SWE-bench | SWE-bench, SWE-bench Verified, SWE-bench Pro | 0.0% | 0.0% | 9.2% | 17.6% | 15.8% |
| 2025-2026 Terminal, OS, and Browsing Agents | Terminal-Bench, OSWorld, BrowseComp, AndroidWorld, WebArena, GAIA, tau-bench, MLE-bench, Computer Use | 0.0% | 2.6% | 7.9% | 19.5% | 25.0% |

### General Knowledge Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 SuperGLUE and Commonsense Suites | SuperGLUE, HellaSwag, PIQA, WinoGrande, ARC | 40.0% | 25.6% | 34.2% | 11.0% | 5.7% |
| 2023-2024 MMLU, GSM8K, and MATH | MMLU, GSM8K, MATH, MMLU-Pro | 25.0% | 30.8% | 48.7% | 30.0% | 16.8% |
| 2024-2025 GPQA and AIME | GPQA, AIME, SimpleQA | 0.0% | 0.0% | 26.3% | 33.3% | 15.2% |
| 2025-2026 HLE, FrontierMath, and ARC-AGI | HLE, FrontierMath, ARC-AGI | 0.0% | 0.0% | 0.0% | 11.0% | 13.9% |

### Retrieval and Representation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 BM25 and Dense Bi-Encoders | BM25, Bi-Encoder, Dense Retrieval | 15.0% | 0.0% | 5.3% | 3.3% | 2.2% |
| 2023 Contrastive Learning and Hard Negatives | InfoNCE, Hard Negatives | 15.0% | 23.1% | 5.3% | 7.1% | 4.7% |
| 2024 Matryoshka and Binary Quantization | MRL, MTEB | 0.0% | 0.0% | 1.3% | 1.9% | 1.3% |
| 2024-2026 Late Interaction and Multimodal Retrieval | Late Interaction, Cross-Encoder, MM Retrieval, ViDoRe | 25.0% | 15.4% | 3.9% | 7.1% | 4.1% |

### Safety and Governance

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Toxicity Filters and Red Teaming | RealToxicityPrompts, Red Teaming | 30.0% | 30.8% | 27.6% | 21.4% | 19.3% |
| 2022-2023 RLHF and Constitutional AI | RLHF, Constitutional AI, BBQ | 5.0% | 30.8% | 35.5% | 21.0% | 10.1% |
| 2024-2025 Deliberative Alignment and Guardrails | Deliberative Alignment, Guard Model, Safety Policy, Pre-Deploy Eval | 10.0% | 23.1% | 26.3% | 26.2% | 24.1% |
| 2025-2026 Monitorability, CBRN, Cyber, and RSP | CoT Monitorability, CBRN Eval, Offensive Cyber, ExploitBench, RSP, FSF, Preparedness, ProtocolQA, SecureBio | 5.0% | 10.3% | 17.1% | 19.5% | 21.2% |

### Long-Context Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2024 Needle-in-a-Haystack | NIAH | 0.0% | 0.0% | 13.2% | 4.3% | 2.5% |
| 2024-2026 Multi-Task Long Context | RULER | 0.0% | 0.0% | 5.3% | 8.1% | 3.5% |

## 5. High-Frequency & Signature Techniques by Official Category

### Language & coding (`language`, N=286)

**RL** (148/286 = 51.7%, ×1.3) · **SFT** (142/286 = 49.7%, ×1.3) · **Hallucination** (127/286 = 44.4%, ×1.6) · **Tool Use** (125/286 = 43.7%, ×1.5) · **CoT** (117/286 = 40.9%, ×1.6) · **Post-training** (129/286 = 45.1%, ×1.2) · **Red Teaming** (104/286 = 36.4%, ×1.7) · **Safety Policy** (97/286 = 33.9%, ×1.6) · **MoE** (93/286 = 32.5%, ×1.6) · **SWE Agent** (84/286 = 29.4%, ×2.0) · **Synthetic Data** (91/286 = 31.8%, ×1.5) · **CBRN Eval** (76/286 = 26.6%, ×2.0) · **Jailbreak** (78/286 = 27.3%, ×1.9) · **Sandbox** (71/286 = 24.8%, ×2.0)

### Vision (`vision`, N=95)

**OCR** (45/95 = 47.4%, ×3.5) · **Vision Encoder** (46/95 = 48.4%, ×2.8) · **ViT** (38/95 = 40.0%, ×2.8) · **Visual Grounding** (25/95 = 26.3%, ×3.7) · **Hallucination** (38/95 = 40.0%, ×1.4) · **Object Detection** (23/95 = 24.2%, ×3.6) · **SigLIP** (24/95 = 25.3%, ×3.1) · **Post-training** (37/95 = 38.9%, ×1.0) · **CLIP** (24/95 = 25.3%, ×2.1) · **Data Mixing** (26/95 = 27.4%, ×1.8) · **RoPE** (26/95 = 27.4%, ×1.7) · **Native Resolution** (18/95 = 18.9%, ×3.4) · **SFT** (34/95 = 35.8%, ×0.9) · **Instruction Tuning** (23/95 = 24.2%, ×1.8)

### Image & 3D generation (`image`, N=44)

**Text-to-Image** (33/44 = 75.0%, ×7.0) · **Image Editing** (23/44 = 52.3%, ×8.3) · **Text Rendering** (18/44 = 40.9%, ×10.1) · **Diffusion Model** (22/44 = 50.0%, ×4.0) · **VAE** (19/44 = 43.2%, ×4.4) · **Latent Diffusion** (13/44 = 29.5%, ×6.4) · **Inpainting** (12/44 = 27.3%, ×7.0) · **CLIP** (17/44 = 38.6%, ×3.2) · **Super-Resolution** (9/44 = 20.5%, ×9.7) · **Mesh Generation** (7/44 = 15.9%, ×15.2) · **VecSet** (6/44 = 13.6%, ×15.2) · **DiT** (14/44 = 31.8%, ×2.7) · **SDF** (6/44 = 13.6%, ×13.0) · **Flow Matching** (14/44 = 31.8%, ×2.3)

### Video generation (`video`, N=28)

**Text-to-Video** (18/28 = 64.3%, ×11.6) · **Image-to-Video** (15/28 = 53.6%, ×10.8) · **Temporal Consistency** (15/28 = 53.6%, ×10.2) · **Subject Consistency** (11/28 = 39.3%, ×10.5) · **VAE** (15/28 = 53.6%, ×5.4) · **Video Editing** (9/28 = 32.1%, ×11.3) · **Camera Control** (8/28 = 28.6%, ×11.2) · **Optical Flow** (8/28 = 28.6%, ×11.2) · **DiT** (13/28 = 46.4%, ×3.9) · **Diffusion Model** (13/28 = 46.4%, ×3.7) · **Text-to-Image** (11/28 = 39.3%, ×3.7) · **Image Editing** (9/28 = 32.1%, ×5.1) · **Reference-to-Video** (4/28 = 14.3%, ×23.8) · **Super-Resolution** (6/28 = 21.4%, ×10.2)

### Speech & audio (`audio`, N=75)

**TTS** (35/75 = 46.7%, ×6.1) · **ASR** (42/75 = 56.0%, ×4.2) · **Prosody** (23/75 = 30.7%, ×7.9) · **Paralinguistic** (17/75 = 22.7%, ×8.9) · **VAD** (18/75 = 24.0%, ×7.0) · **Voice Cloning** (16/75 = 21.3%, ×6.8) · **RVQ** (15/75 = 20.0%, ×7.0) · **Vocoder** (14/75 = 18.7%, ×7.3) · **Log-Mel** (14/75 = 18.7%, ×5.7) · **S2TT** (12/75 = 16.0%, ×7.1) · **Semantic Tokens** (11/75 = 14.7%, ×8.2) · **Language ID** (15/75 = 20.0%, ×4.3) · **SFT** (29/75 = 38.7%, ×1.0) · **Full-Duplex** (11/75 = 14.7%, ×7.0)

### Embeddings & retrieval (`retrieval`, N=11)

**MRL** (6/11 = 54.5%, ×52.0) · **MM Embedding** (5/11 = 45.5%, ×37.9) · **Semantic Search** (5/11 = 45.5%, ×30.3) · **Hard Negatives** (5/11 = 45.5%, ×18.9) · **InfoNCE** (6/11 = 54.5%, ×10.4) · **Cross-Encoder** (5/11 = 45.5%, ×12.1) · **Text Embedding** (5/11 = 45.5%, ×5.1) · **RAG** (4/11 = 36.4%, ×6.7) · **INT8** (3/11 = 27.3%, ×10.7) · **Dense Retrieval** (2/11 = 18.2%, ×13.5) · **QAT** (2/11 = 18.2%, ×8.7) · **Text-to-Image** (3/11 = 27.3%, ×2.6) · **Decoder-Only** (3/11 = 27.3%, ×2.3) · **CLIP** (3/11 = 27.3%, ×2.3)

### Robotics & embodied AI (`robotics`, N=70)

**VLA** (55/70 = 78.6%, ×6.6) · **End-Effector** (40/70 = 57.1%, ×6.4) · **Teleoperation** (36/70 = 51.4%, ×6.7) · **Action Chunking** (33/70 = 47.1%, ×6.2) · **Bimanual** (33/70 = 47.1%, ×5.9) · **Action Expert** (30/70 = 42.9%, ×7.1) · **Action Tokens** (30/70 = 42.9%, ×7.0) · **Cross-Embodiment** (29/70 = 41.4%, ×7.1) · **OOD Generalization** (37/70 = 52.9%, ×3.1) · **Proprioception** (27/70 = 38.6%, ×5.6) · **Long-Horizon** (32/70 = 45.7%, ×4.0) · **Flow Matching** (33/70 = 47.1%, ×3.3) · **Embodied Reasoning** (21/70 = 30.0%, ×7.4) · **Hierarchical Planning** (23/70 = 32.9%, ×5.2)

### World models & simulation (`world`, N=20)

**World Model** (14/20 = 70.0%, ×8.6) · **Geometric Cons.** (9/20 = 45.0%, ×15.8) · **Temporal Consistency** (11/20 = 55.0%, ×10.5) · **Action-Cond. Gen** (7/20 = 35.0%, ×23.3) · **World Simulation** (7/20 = 35.0%, ×23.3) · **Physical AI** (8/20 = 40.0%, ×17.8) · **Physics Sim** (11/20 = 55.0%, ×9.2) · **Scene Gen** (8/20 = 40.0%, ×16.7) · **WFM** (6/20 = 30.0%, ×22.2) · **Image-to-Video** (9/20 = 45.0%, ×9.1) · **Latent Action** (7/20 = 35.0%, ×12.3) · **Rollout** (5/20 = 25.0%, ×23.8) · **Multi-View Gen** (6/20 = 30.0%, ×15.4) · **Interactive WM** (4/20 = 20.0%, ×33.4)

### Domain-specific (`specialized`, N=28)

**Drug Discovery** (7/28 = 25.0%, ×7.9) · **Guard Model** (10/28 = 35.7%, ×3.1) · **Clinical Decision** (5/28 = 17.9%, ×11.9) · **Prompt Injection** (9/28 = 32.1%, ×2.9) · **Safety Policy** (11/28 = 39.3%, ×1.9) · **EHR** (5/28 = 17.9%, ×7.9) · **Vulnerability Discovery** (8/28 = 28.6%, ×2.9) · **CBRN Eval** (8/28 = 28.6%, ×2.1) · **Hallucination** (10/28 = 35.7%, ×1.3) · **Medical Imaging** (4/28 = 14.3%, ×7.9) · **Eval Awareness** (6/28 = 21.4%, ×3.4) · **Adversarial Robustness** (7/28 = 25.0%, ×2.0) · **AI Control** (4/28 = 14.3%, ×5.6) · **Red Teaming** (8/28 = 28.6%, ×1.4)
