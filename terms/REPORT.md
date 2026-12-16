# AI Frontier Technical Terminology & Era Evolution Report

[中文](REPORT_CN.md) · Frontend Contract: [README.md](README.md) · Data Version: `695b6934ecc3` (schema v2)

> Statistical unit: **712 deduplicated valid documents** (557 full text / 0 PDF abstract or excerpt / 155 official web overview; 10 valid zero-hit documents kept in denominator; 0 empty/placeholder stubs excluded). Curated glossary: **574 canonical terms** (572 matched, 105,103 total mentions).
> Metric caveat: Every rate in this report is a **document mention rate** (`rate = df / N`) measuring textual coverage inside the analysed corpus — never real-world adoption, usage, invention date, market share, or model performance.

## 1. Corpus Audit, Strict Date Policy & Sample Composition

- **Deduplication**: Merged `abstracts/index.json` (673) and `reader-content/index.json` (558): collapsed 3 multi-revision arXiv groups and 2 identical-body web pairs, added 41 archive full-text reports without Pages summary cards, and excluded 0 empty/placeholder stubs → **712** statistical documents.
- **Strict report publication dates**: Taken only from `catalog.csv` / `sources.json` (never model release dates, file versions, or retrieval dates). Year known: 686, unknown: 26; half-year known: 686, unknown: 26; span `2022-01-20` to `2026-12-11` (Latest half-year (2026-H2) covers published dates up to 2026-12-11; never backfilled with future dates.). Undated documents remain in overall `N` and are excluded from time buckets.
- **Category mapping**: Evidence-backed only from `model-coverage.json` and `model-history.json`; **129** uncategorized documents stay in overall `N` without heuristic guessing.
- **Language support**: English prose/tables/captions are matched via word-bounded Unicode token trie; Chinese prose is matched only via explicit curated aliases_zh (display translations are never used as aliases). Other languages are not aliased.

### Period Sample Composition (Fulltext vs Non-Fulltext)

| Era | Years | All N | Fulltext N | PDF Excerpt N | Web Overview N | Fulltext Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `early` (2022–2023) | 2022–2023 | 59 | 56 | 0 | 3 | 94.9% |
| `mid` (2024) | 2024–2024 | 76 | 64 | 0 | 12 | 84.2% |
| `late` (2025+) | 2025+ | 551 | 432 | 0 | 119 | 78.4% |

## 2. Three-Period Trend Classification & Stratified Comparison

Thresholds (`default`): `N >= 10` per era, total dated `df >= 5`, early and mid both `< 2%` with a late jump classified as `emerging` (`▁▁█`), effective step/net shift `>= 3.0pp` (exact rational comparison, inclusive). Priority: `missing_period` → `insufficient_sample` → `emerging` → `rise_then_fall` → `fall_then_rise` → `period_rising` → `period_declining` → `stable` → `other_change`. Zero early baselines are flagged independently without infinite multipliers.

### 2.1 Emerging Techniques (`emerging` `▁▁█`, <2% in early & mid, breakout in 2025+)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Reasoning Effort | Reasoning & Agents | 0.0% | 0.0% | 17.6% | +17.6pp | Emerging | 102 |
| Bimanual Manipulation | Embodied & World Models | 0.0% | 1.3% | 9.4% | +9.4pp | Emerging | 53 |
| Model Context Protocol (MCP) | Reasoning & Agents | 0.0% | 0.0% | 8.3% | +8.3pp | Emerging | 49 |
| Long-Horizon Agent | Reasoning & Agents | 0.0% | 0.0% | 8.3% | +8.3pp | Emerging | 46 |
| Frontier Safety Framework (FSF) | Safety & Governance | 0.0% | 0.0% | 8.0% | +8.0pp | Emerging | 46 |
| Agent Harness | Reasoning & Agents | 0.0% | 0.0% | 7.3% | +7.3pp | Emerging | 42 |
| Action Expert | Architecture & Attention | 0.0% | 1.3% | 7.3% | +7.3pp | Emerging | 41 |
| Multi-Token Prediction (MTP) | Efficiency & Infrastructure | 0.0% | 1.3% | 6.9% | +6.9pp | Emerging | 39 |
| Context Engineering | Reasoning & Agents | 0.0% | 0.0% | 6.7% | +6.7pp | Emerging | 39 |
| Sabotage Evaluation | Safety & Governance | 1.7% | 0.0% | 8.3% | +6.7pp | Emerging | 49 |
| Sycophancy | Safety & Governance | 0.0% | 0.0% | 6.4% | +6.4pp | Emerging | 36 |
| Speculative Decoding | Efficiency & Infrastructure | 0.0% | 1.3% | 6.2% | +6.2pp | Emerging | 35 |
| Cold-Start Fine-Tuning | Post-training & RL | 0.0% | 0.0% | 5.6% | +5.6pp | Emerging | 31 |
| Physics Simulation / Physics Engine | Embodied & World Models | 1.7% | 1.3% | 7.3% | +5.6pp | Emerging | 42 |
| Sandbagging (Capability Suppression) | Safety & Governance | 0.0% | 0.0% | 5.4% | +5.4pp | Emerging | 31 |
| Protein Design & Engineering | Reasoning & Agents | 1.7% | 0.0% | 6.9% | +5.2pp | Emerging | 40 |
| Loss of Control | Safety & Governance | 0.0% | 1.3% | 5.1% | +5.1pp | Emerging | 30 |
| Deep Research | Reasoning & Agents | 0.0% | 0.0% | 5.1% | +5.1pp | Emerging | 28 |
| Reinforcement Learning with Verifiable Rewards (RLVR) | Post-training & RL | 0.0% | 0.0% | 4.5% | +4.5pp | Emerging | 25 |
| Best-of-N Sampling | Reasoning & Agents | 0.0% | 1.3% | 4.4% | +4.4pp | Emerging | 25 |

### 2.2 Rising Techniques (`period_rising` `▁▄█`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Post-training | Post-training & RL | 8.5% | 28.9% | 44.3% | +35.8pp | Rising | 277 |
| Tool Use | Reasoning & Agents | 8.5% | 14.5% | 33.8% | +25.3pp | Rising | 213 |
| Software Engineering Agent | Reasoning & Agents | 0.0% | 3.9% | 20.5% | +20.5pp | Rising | 120 |
| Reinforcement Learning (RL) | Post-training & RL | 25.4% | 26.3% | 45.7% | +20.3pp | Rising | 294 |
| Flow Matching | Multimodal & Generation | 1.7% | 5.3% | 16.7% | +15.0pp | Rising | 97 |
| Test-Time Compute Scaling | Reasoning & Agents | 0.0% | 5.3% | 14.3% | +14.3pp | Rising | 85 |
| LLM-as-a-Judge | Post-training & RL | 0.0% | 13.2% | 13.6% | +13.6pp | Rising | 87 |
| Diffusion Transformer (DiT) | Architecture & Attention | 0.0% | 9.2% | 13.6% | +13.6pp | Rising | 82 |
| Computer Use | Reasoning & Agents | 1.7% | 5.3% | 14.9% | +13.2pp | Rising | 90 |
| Sandbox Execution | Reasoning & Agents | 3.4% | 9.2% | 16.0% | +12.6pp | Rising | 99 |
| Safety Policy / Usage Policy | Safety & Governance | 13.6% | 25.0% | 25.6% | +12.0pp | Rising | 174 |
| Group Relative Policy Optimization (GRPO) | Post-training & RL | 0.0% | 9.2% | 11.8% | +11.8pp | Rising | 73 |
| Reward Hacking | Safety & Governance | 1.7% | 7.9% | 13.2% | +11.6pp | Rising | 83 |
| Vulnerability Discovery & Remediation | Safety & Governance | 1.7% | 3.9% | 13.1% | +11.4pp | Rising | 79 |
| Code Execution Feedback | Reasoning & Agents | 3.4% | 9.2% | 14.7% | +11.3pp | Rising | 91 |
| Offensive Cyber Evaluation | Safety & Governance | 3.4% | 7.9% | 14.5% | +11.1pp | Rising | 91 |
| Dual-Use Capability Uplift | Safety & Governance | 1.7% | 2.6% | 12.7% | +11.0pp | Rising | 75 |
| Multi-Agent Orchestration | Reasoning & Agents | 0.0% | 3.9% | 10.7% | +10.7pp | Rising | 63 |
| vLLM | Efficiency & Infrastructure | 0.0% | 5.3% | 10.5% | +10.5pp | Rising | 64 |
| FP8 | Efficiency & Infrastructure | 0.0% | 5.3% | 10.5% | +10.5pp | Rising | 62 |

### 2.3 Rose-Then-Fell Techniques (`rise_then_fall` `▁█▄`, separated from rising)

| Term | Layer | 2022–23 | 2024 | 2025+ | Early→Mid | Mid→Late | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Supervised Fine-Tuning (SFT) | Post-training & RL | 27.1% | 55.3% | 38.7% | +28.1pp | -16.6pp | Rose, then fell | 277 |
| Instruction Tuning | Post-training & RL | 20.3% | 46.1% | 7.6% | +25.7pp | -38.4pp | Rose, then fell | 91 |
| Direct Preference Optimization (DPO) | Post-training & RL | 1.7% | 21.1% | 6.2% | +19.4pp | -14.9pp | Rose, then fell | 51 |
| Synthetic Data Generation (SDG) | Pre-training & Data | 1.7% | 18.4% | 7.1% | +16.7pp | -11.3pp | Rose, then fell | 55 |
| Rotary Position Embedding (RoPE) | Architecture & Attention | 11.9% | 27.6% | 16.2% | +15.8pp | -11.5pp | Rose, then fell | 117 |
| Chain-of-Thought (CoT) | Reasoning & Agents | 25.4% | 40.8% | 23.4% | +15.4pp | -17.4pp | Rose, then fell | 178 |
| Grouped-Query Attention (GQA) | Architecture & Attention | 5.1% | 19.7% | 7.1% | +14.7pp | -12.7pp | Rose, then fell | 57 |
| BF16 (bfloat16) | Efficiency & Infrastructure | 10.2% | 23.7% | 16.0% | +13.5pp | -7.7pp | Rose, then fell | 113 |
| Data Mixing | Pre-training & Data | 15.3% | 27.6% | 15.2% | +12.4pp | -12.4pp | Rose, then fell | 114 |
| Red Teaming | Safety & Governance | 18.6% | 30.3% | 22.5% | +11.6pp | -7.8pp | Rising | 162 |
| Dynamic / Native Resolution (NaViT) | Architecture & Attention | 0.0% | 10.5% | 5.6% | +10.5pp | -4.9pp | Rose, then fell | 39 |
| Bradley-Terry Model | Post-training & RL | 0.0% | 10.5% | 5.1% | +10.5pp | -5.4pp | Rose, then fell | 36 |
| Reinforcement Learning from Human Feedback (RLHF) | Post-training & RL | 20.3% | 30.3% | 9.6% | +9.9pp | -20.6pp | Rose, then fell | 89 |
| RMSNorm | Architecture & Attention | 5.1% | 14.5% | 8.0% | +9.4pp | -6.5pp | Rose, then fell | 58 |
| Tensor Parallelism | Efficiency & Infrastructure | 5.1% | 14.5% | 6.2% | +9.4pp | -8.3pp | Rose, then fell | 48 |
| Fill-in-the-Middle (FIM) | Architecture & Attention | 1.7% | 10.5% | 0.2% | +8.8pp | -10.3pp | Rose, then fell | 10 |
| Adversarial Robustness | Safety & Governance | 13.6% | 22.4% | 12.7% | +8.8pp | -9.7pp | Rose, then fell | 96 |
| Rejection Sampling | Post-training & RL | 3.4% | 11.8% | 6.2% | +8.5pp | -5.7pp | Rose, then fell | 46 |
| YaRN | Architecture & Attention | 0.0% | 7.9% | 2.4% | +7.9pp | -5.5pp | Rose, then fell | 19 |
| Aesthetic Scoring | Post-training & RL | 0.0% | 7.9% | 2.2% | +7.9pp | -5.7pp | Rose, then fell | 18 |

### 2.4 Declining Techniques (`period_declining` `█▄▁`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Contrastive Language-Image Pretraining (CLIP) | Pre-training & Data | 35.6% | 13.2% | 9.8% | -25.8pp | Declining | 85 |
| SentencePiece | Architecture & Attention | 25.4% | 9.2% | 0.7% | -24.7pp | Declining | 26 |
| Decoder-Only Transformer | Architecture & Attention | 32.2% | 23.7% | 8.3% | -23.9pp | Declining | 83 |
| Vision Transformer (ViT) | Architecture & Attention | 33.9% | 25.0% | 11.1% | -22.8pp | Declining | 100 |
| Text Embedding | Architecture & Attention | 25.4% | 7.9% | 7.8% | -17.6pp | Declining | 65 |
| Byte-Pair Encoding (BPE) | Architecture & Attention | 20.3% | 11.8% | 3.4% | -16.9pp | Declining | 40 |
| Language Identification | Multimodal & Generation | 18.6% | 3.9% | 3.3% | -15.4pp | Declining | 32 |
| Neural Scaling Laws | Pre-training & Data | 22.0% | 11.8% | 8.2% | -13.9pp | Declining | 67 |
| Vector-Quantized VAE (VQ-VAE) | Architecture & Attention | 15.3% | 5.3% | 2.2% | -13.1pp | Declining | 25 |
| Contrastive Learning / InfoNCE | Pre-training & Data | 16.9% | 5.3% | 4.5% | -12.4pp | Declining | 39 |
| AdamW | Efficiency & Infrastructure | 27.1% | 19.7% | 14.9% | -12.2pp | Declining | 113 |
| VQGAN | Architecture & Attention | 11.9% | 3.9% | 0.2% | -11.7pp | Declining | 11 |
| In-Context Learning | Reasoning & Agents | 18.6% | 13.2% | 7.1% | -11.6pp | Declining | 60 |
| Text-to-Image Generation (T2I) | Multimodal & Generation | 20.3% | 15.8% | 9.3% | -11.1pp | Declining | 76 |
| Layer Normalization (LayerNorm) | Architecture & Attention | 18.6% | 13.2% | 7.6% | -11.0pp | Declining | 63 |

### 2.5 All-Corpus vs Fulltext-Only Trend Divergences (Composition Bias Check)

Full-text documents surface fine-grained terms at higher mention rates than short abstracts or web overviews. Among non-benchmark techniques with `df >= 10`, **55** shift trend class under `fulltext`-only (representative examples below):

| Term | All-Corpus Class | Fulltext-Only Class | All Net Delta | Fulltext Net Delta |
| --- | --- | --- | ---: | ---: |
| Red Teaming | Rose, then fell | Rising | +3.9pp | +9.2pp |
| MoE | Other shift | Rose, then fell | +9.6pp | +9.7pp |
| Deduplication | Other shift | Fell, then rose | -6.4pp | -3.4pp |
| Vision Encoder | Other shift | Rising | +4.8pp | +7.5pp |
| CBRN Eval | Other shift | Rising | +6.4pp | +9.8pp |
| Guard Model | Roughly stable | Rising | +2.7pp | +3.4pp |
| Diffusion Model | Declining | Other shift | -5.3pp | -3.5pp |
| Quality Filtering | Roughly stable | Other shift | +1.1pp | +3.3pp |
| SigLIP | Other shift | Rising | +6.7pp | +8.6pp |
| Data Parallel | Other shift | Rose, then fell | -5.1pp | -3.9pp |
| SwiGLU | Other shift | Rose, then fell | -5.3pp | -5.3pp |
| Shared Experts | Other shift | Rose, then fell | +6.5pp | +7.2pp |

### 2.6 Threshold Sensitivity Comparison (`default` vs `strict`)

Comparing `default` (`min_period_n=10, min_support_df=5, min_change_pp=3.0`) against `strict` (`min_period_n=15, min_support_df=10, min_change_pp=5.0`), **172** non-benchmark techniques change class:

| Trend Class | `default` Count | `strict` Count |
| --- | ---: | ---: |
| `insufficient_sample` (Insufficient sample) | 84 | 170 |
| `emerging` (Emerging) | 36 | 16 |
| `period_rising` (Rising) | 35 | 30 |
| `rise_then_fall` (Rose, then fell) | 35 | 25 |
| `fall_then_rise` (Fell, then rose) | 16 | 4 |
| `period_declining` (Declining) | 28 | 20 |
| `stable` (Roughly stable) | 178 | 166 |
| `other_change` (Other shift) | 76 | 57 |

## 3. Benchmark Generational Shift (Sorted by Early→Late Net Delta)

| Benchmark | 2022–23 | 2024 | 2025+ | Net Delta | Trend Class | All df |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GPQA | 0.0% | 19.7% | 19.6% | +19.6pp | Other shift | 126 |
| MMLU-Pro | 0.0% | 13.2% | 15.4% | +15.4pp | Rising | 95 |
| Terminal-Bench | 0.0% | 0.0% | 15.4% | +15.4pp | Emerging | 87 |
| AIME | 0.0% | 13.2% | 14.5% | +14.5pp | Rising | 93 |
| HLE | 0.0% | 0.0% | 13.4% | +13.4pp | Emerging | 78 |
| LiveCodeBench | 0.0% | 9.2% | 12.0% | +12.0pp | Rising | 75 |
| SWE-bench Verified | 0.0% | 6.6% | 11.6% | +11.6pp | Rising | 72 |
| SWE-bench | 0.0% | 7.9% | 11.4% | +11.4pp | Rising | 71 |
| SecureBio | 0.0% | 0.0% | 8.5% | +8.5pp | Emerging | 49 |
| OSWorld | 0.0% | 2.6% | 8.3% | +8.3pp | Rising | 49 |
| BLEU | 27.1% | 9.2% | 4.7% | -22.4pp | Declining | 49 |
| HellaSwag | 25.4% | 31.6% | 4.9% | -20.5pp | Rose, then fell | 66 |
| ImageNet | 22.0% | 5.3% | 4.2% | -17.9pp | Declining | 40 |
| COCO | 20.3% | 10.5% | 2.9% | -17.4pp | Declining | 36 |
| WinoGrande | 22.0% | 26.3% | 4.7% | -17.3pp | Rose, then fell | 59 |
| RealToxicityPrompts | 16.9% | 3.9% | 0.2% | -16.8pp | Declining | 14 |
| HumanEval | 25.4% | 40.8% | 8.9% | -16.5pp | Rose, then fell | 95 |
| TruthfulQA | 16.9% | 11.8% | 0.7% | -16.2pp | Declining | 23 |
| ARC | 18.6% | 30.3% | 3.4% | -15.2pp | Rose, then fell | 53 |
| PIQA | 20.3% | 18.4% | 5.3% | -15.1pp | Declining | 55 |

## 4. Technology Evolution Lineages (Measured Annual Document Mention Rate)

### Attention and Sequence Modeling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Multi-Head Attention | MHA, FlashAttention | 10.0% | 15.4% | 22.4% | 9.5% | 6.8% |
| 2023 Multi-Query Attention | MQA | 10.0% | 5.1% | 5.3% | 2.8% | 2.6% |
| 2023-2024 Grouped-Query Attention | GQA | 0.0% | 7.7% | 19.7% | 11.4% | 4.4% |
| 2024-2025 Multi-Head Latent Attention | MLA | 0.0% | 0.0% | 3.9% | 3.8% | 2.9% |
| 2025-2026 Linear-Delta and Native Sparse Attention | GLA, Linear Attention, GDN, KDA, NSA, DSA | 0.0% | 2.6% | 0.0% | 4.3% | 6.2% |

### Post-Training and Alignment

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Instruction Tuning and RLHF | Instruction Tuning, RLHF, PPO, Constitutional AI | 25.0% | 41.0% | 61.8% | 32.2% | 13.8% |
| 2023-2024 Direct Preference Optimization | DPO, Rejection Sampling, RLAIF | 0.0% | 10.3% | 25.0% | 21.8% | 5.9% |
| 2024-2025 Group-Relative Policy Optimization | GRPO, Expert Iteration, MixGRPO | 5.0% | 0.0% | 9.2% | 18.0% | 9.1% |
| 2025-2026 Verifiable Rewards and Agentic RL | RLVR, Verifiable Reward, Agentic RL, GSPO | 0.0% | 5.1% | 2.6% | 17.5% | 10.3% |

### Reasoning and Test-Time Scaling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Chain-of-Thought and Few-Shot Prompting | CoT, In-Context Learning, Self-Consistency | 35.0% | 43.6% | 47.4% | 36.5% | 26.5% |
| 2024 Self-Consistency, Search, and Process Supervision | PRM, Best-of-N, MCTS, Visual CoT | 0.0% | 2.6% | 6.6% | 5.7% | 6.5% |
| 2025 Long Chain-of-Thought Reinforcement Learning | Expert Iteration, Reward Hacking, Embodied CoT, Test-Time Scaling, Tool Use, Self-Verification | 5.0% | 12.8% | 21.1% | 46.0% | 40.0% |
| 2025-2026 Formal Verification and Tool-Integrated Reasoning | Formal Proving, Autoformalization, Lean 4, MCTS, Test-Time Scaling, Tool Use, Self-Verification | 0.0% | 15.4% | 18.4% | 41.7% | 40.0% |

### Visual Generation Paradigm

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 DDPM and U-Net | Diffusion Model, DDIM, U-Net, FID | 30.0% | 10.3% | 17.1% | 18.5% | 8.8% |
| 2022-2023 Latent Diffusion | Latent Diffusion, VAE | 20.0% | 15.4% | 14.5% | 16.1% | 9.1% |
| 2024 Diffusion Transformers and MMDiT | DiT, MMDiT | 0.0% | 0.0% | 9.2% | 20.4% | 10.3% |
| 2024-2025 Flow Matching and Rectified Flow | Flow Matching, Rectified Flow | 0.0% | 2.6% | 6.6% | 20.9% | 15.6% |
| 2025-2026 Unified Autoregressive and Diffusion | AR-Diffusion Hybrid, Autoregressive Image | 10.0% | 0.0% | 1.3% | 1.4% | 0.3% |

### Video and World Simulation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Factorized Video Diffusion | Space-Time Attention, Text-to-Video, FVD | 10.0% | 0.0% | 3.9% | 9.5% | 5.3% |
| 2024 3D Causal VAE and Full Attention | Causal 3D VAE, 3D Full Attention, VBench | 0.0% | 0.0% | 2.6% | 3.3% | 0.9% |
| 2024-2025 Action-Conditioned World Models | Action-Cond. Gen, World Model, Interactive WM, World Simulation | 0.0% | 5.1% | 2.6% | 9.5% | 9.1% |
| 2025-2026 World Action Models | WAM, WFM, Video-to-Action | 0.0% | 0.0% | 0.0% | 2.4% | 3.8% |

### Embodied Robotics Policies

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Behavior Cloning | Behavior Cloning, Imitation Learning, Language-Conditioned, CALVIN | 10.0% | 10.3% | 5.3% | 12.3% | 5.3% |
| 2023-2024 Action Chunking and Diffusion Policy | Action Chunking, Diffusion Policy, Real-Time Chunking, LIBERO, SIMPLER | 0.0% | 2.6% | 2.6% | 11.4% | 10.6% |
| 2024-2025 Vision-Language-Action Models | VLA, Video VLA | 0.0% | 7.7% | 3.9% | 14.2% | 13.5% |
| 2025 Flow VLA and Dual-System Control | Flow Matching, Action Expert, Dual-System | 0.0% | 2.6% | 5.3% | 22.3% | 15.6% |
| 2025-2026 Real-World Online RL and Fleet Learning | Real-World RL, Fleet Learning, RoboTwin | 0.0% | 0.0% | 5.3% | 7.1% | 8.5% |

### Speech and Realtime Audio

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Encoder-Decoder ASR and CTC | Encoder-Decoder ASR, CTC, ASR, LibriSpeech | 15.0% | 20.5% | 9.2% | 10.9% | 17.1% |
| 2023-2024 Neural Audio Codecs and Residual VQ | Audio Codec, RVQ, FLEURS | 5.0% | 15.4% | 7.9% | 5.2% | 7.6% |
| 2024-2025 Full-Duplex Speech-to-Speech | Full-Duplex, S2ST, Spoken LM | 0.0% | 5.1% | 1.3% | 1.4% | 3.8% |
| 2025-2026 Semantic VAD and Streaming Speech LLMs | Semantic VAD, VAD, Streaming ASR, Turn-Taking, MMAU | 5.0% | 7.7% | 1.3% | 6.2% | 10.0% |

### Training and Inference Precision

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 FP16 and BF16 | BF16, Mixed Precision | 15.0% | 12.8% | 23.7% | 15.6% | 17.9% |
| 2024 FP8 | FP8 | 0.0% | 0.0% | 5.3% | 11.4% | 10.0% |
| 2025-2026 NVFP4, FP4, and Speculative Decoding | NVFP4, MXFP, Speculative Decoding | 0.0% | 0.0% | 1.3% | 5.7% | 9.7% |

### Distributed Parallelism

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Data, Tensor, and Pipeline Parallelism | Data Parallel, Tensor Parallel, Pipeline Parallel, 1F1B | 25.0% | 15.4% | 18.4% | 14.2% | 8.8% |
| 2022-2023 FSDP and ZeRO | FSDP, ZeRO | 15.0% | 10.3% | 13.2% | 10.9% | 7.4% |
| 2024-2026 Context and Expert Parallelism with Overlap | Context Parallel, Sequence Parallel, Expert Parallel, 3D/4D Parallel, Ulysses, Comm Overlap, DualPipe | 5.0% | 2.6% | 13.2% | 14.2% | 7.6% |

### Coding and Agent Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 HumanEval and MBPP | HumanEval, MBPP | 15.0% | 30.8% | 42.1% | 13.7% | 7.9% |
| 2024-2025 LiveCodeBench | LiveCodeBench | 0.0% | 0.0% | 9.2% | 19.0% | 7.6% |
| 2024-2025 SWE-bench | SWE-bench, SWE-bench Verified, SWE-bench Pro | 0.0% | 0.0% | 9.2% | 17.5% | 16.5% |
| 2025-2026 Terminal, OS, and Browsing Agents | Terminal-Bench, OSWorld, BrowseComp, AndroidWorld, WebArena, GAIA, tau-bench, MLE-bench, Computer Use | 0.0% | 2.6% | 7.9% | 19.9% | 28.5% |

### General Knowledge Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 SuperGLUE and Commonsense Suites | SuperGLUE, HellaSwag, PIQA, WinoGrande, ARC | 40.0% | 25.6% | 34.2% | 10.9% | 5.6% |
| 2023-2024 MMLU, GSM8K, and MATH | MMLU, GSM8K, MATH, MMLU-Pro | 25.0% | 30.8% | 48.7% | 30.3% | 17.9% |
| 2024-2025 GPQA and AIME | GPQA, AIME, SimpleQA | 0.0% | 0.0% | 26.3% | 33.2% | 17.9% |
| 2025-2026 HLE, FrontierMath, and ARC-AGI | HLE, FrontierMath, ARC-AGI | 0.0% | 0.0% | 0.0% | 10.9% | 16.8% |

### Retrieval and Representation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 BM25 and Dense Bi-Encoders | BM25, Bi-Encoder, Dense Retrieval | 15.0% | 0.0% | 5.3% | 3.8% | 2.6% |
| 2023 Contrastive Learning and Hard Negatives | InfoNCE, Hard Negatives | 15.0% | 23.1% | 5.3% | 7.1% | 5.9% |
| 2024 Matryoshka and Binary Quantization | MRL, MTEB | 0.0% | 0.0% | 1.3% | 1.9% | 1.8% |
| 2024-2026 Late Interaction and Multimodal Retrieval | Late Interaction, Cross-Encoder, MM Retrieval, ViDoRe | 25.0% | 17.9% | 2.6% | 7.1% | 5.6% |

### Safety and Governance

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Toxicity Filters and Red Teaming | RealToxicityPrompts, Red Teaming | 30.0% | 30.8% | 30.3% | 21.3% | 23.2% |
| 2022-2023 RLHF and Constitutional AI | RLHF, Constitutional AI, BBQ | 5.0% | 30.8% | 35.5% | 20.9% | 9.1% |
| 2024-2025 Deliberative Alignment and Guardrails | Deliberative Alignment, Guard Model, Safety Policy, Pre-Deploy Eval | 10.0% | 25.6% | 30.3% | 27.0% | 30.0% |
| 2025-2026 Monitorability, CBRN, Cyber, and RSP | CoT Monitorability, CBRN Eval, Offensive Cyber, ExploitBench, RSP, FSF, Preparedness, ProtocolQA, SecureBio | 5.0% | 10.3% | 17.1% | 19.4% | 24.7% |

### Long-Context Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2024 Needle-in-a-Haystack | NIAH | 0.0% | 0.0% | 13.2% | 4.3% | 2.4% |
| 2024-2026 Multi-Task Long Context | RULER | 0.0% | 0.0% | 5.3% | 8.1% | 3.2% |

## 5. High-Frequency & Signature Techniques by Official Category

### Language & coding (`language`, N=298)

**RL** (164/298 = 55.0%, ×1.3) · **SFT** (153/298 = 51.3%, ×1.3) · **Hallucination** (137/298 = 46.0%, ×1.6) · **Tool Use** (137/298 = 46.0%, ×1.5) · **Post-training** (145/298 = 48.7%, ×1.3) · **CoT** (122/298 = 40.9%, ×1.6) · **Red Teaming** (115/298 = 38.6%, ×1.7) · **Safety Policy** (117/298 = 39.3%, ×1.6) · **SWE Agent** (99/298 = 33.2%, ×2.0) · **MoE** (102/298 = 34.2%, ×1.6) · **CBRN Eval** (87/298 = 29.2%, ×2.0) · **Jailbreak** (90/298 = 30.2%, ×1.8) · **Synthetic Data** (94/298 = 31.5%, ×1.5) · **Sandbox** (82/298 = 27.5%, ×2.0)

### Vision (`vision`, N=103)

**OCR** (46/103 = 44.7%, ×3.3) · **Vision Encoder** (47/103 = 45.6%, ×2.7) · **Hallucination** (48/103 = 46.6%, ×1.6) · **ViT** (37/103 = 35.9%, ×2.6) · **Post-training** (50/103 = 48.5%, ×1.2) · **Visual Grounding** (26/103 = 25.2%, ×3.6) · **SFT** (44/103 = 42.7%, ×1.1) · **Object Detection** (23/103 = 22.3%, ×3.5) · **SigLIP** (24/103 = 23.3%, ×3.0) · **Computer Use** (28/103 = 27.2%, ×2.2) · **MoE** (32/103 = 31.1%, ×1.5) · **RL** (40/103 = 38.8%, ×0.9) · **Red Teaming** (32/103 = 31.1%, ×1.4) · **CLIP** (25/103 = 24.3%, ×2.0)

### Image & 3D generation (`image`, N=47)

**Text-to-Image** (35/47 = 74.5%, ×7.0) · **Image Editing** (26/47 = 55.3%, ×8.8) · **Text Rendering** (22/47 = 46.8%, ×10.4) · **Diffusion Model** (24/47 = 51.1%, ×4.2) · **VAE** (21/47 = 44.7%, ×4.6) · **Latent Diffusion** (14/47 = 29.8%, ×6.6) · **Inpainting** (12/47 = 25.5%, ×6.3) · **CLIP** (17/47 = 36.2%, ×3.0) · **Super-Resolution** (9/47 = 19.1%, ×9.7) · **DiT** (16/47 = 34.0%, ×3.0) · **Mesh Generation** (7/47 = 14.9%, ×15.1) · **CFG** (12/47 = 25.5%, ×4.2) · **MMDiT** (8/47 = 17.0%, ×8.7) · **VecSet** (6/47 = 12.8%, ×15.1)

### Video generation (`video`, N=29)

**Text-to-Video** (20/29 = 69.0%, ×12.3) · **Image-to-Video** (17/29 = 58.6%, ×11.9) · **Temporal Consistency** (15/29 = 51.7%, ×10.8) · **Subject Consistency** (11/29 = 37.9%, ×10.8) · **VAE** (15/29 = 51.7%, ×5.3) · **Video Editing** (9/29 = 31.0%, ×11.6) · **Camera Control** (8/29 = 27.6%, ×11.6) · **Optical Flow** (8/29 = 27.6%, ×11.6) · **DiT** (13/29 = 44.8%, ×3.9) · **Diffusion Model** (13/29 = 44.8%, ×3.7) · **Reference-to-Video** (5/29 = 17.2%, ×24.6) · **Text-to-Image** (12/29 = 41.4%, ×3.9) · **Super-Resolution** (6/29 = 20.7%, ×10.5) · **Video Captioning** (7/29 = 24.1%, ×7.5)

### Speech & audio (`audio`, N=83)

**ASR** (48/83 = 57.8%, ×4.0) · **TTS** (38/83 = 45.8%, ×5.9) · **Prosody** (24/83 = 28.9%, ×7.6) · **VAD** (22/83 = 26.5%, ×6.7) · **Paralinguistic** (18/83 = 21.7%, ×8.1) · **Voice Cloning** (19/83 = 22.9%, ×7.1) · **Log-Mel** (17/83 = 20.5%, ×5.4) · **Vocoder** (14/83 = 16.9%, ×7.1) · **RVQ** (15/83 = 18.1%, ×5.8) · **CTC** (13/83 = 15.7%, ×7.4) · **Forced Alignment** (12/83 = 14.5%, ×8.6) · **Language ID** (16/83 = 19.3%, ×4.3) · **SFT** (32/83 = 38.6%, ×1.0) · **S2TT** (12/83 = 14.5%, ×6.9)

### Embeddings & retrieval (`retrieval`, N=13)

**MRL** (8/13 = 61.5%, ×48.7) · **MM Embedding** (7/13 = 53.8%, ×34.9) · **Hard Negatives** (7/13 = 53.8%, ×19.2) · **InfoNCE** (8/13 = 61.5%, ×11.2) · **Cross-Encoder** (7/13 = 53.8%, ×13.2) · **Semantic Search** (5/13 = 38.5%, ×24.9) · **RAG** (7/13 = 53.8%, ×8.7) · **Text Embedding** (7/13 = 53.8%, ×5.9) · **INT8** (4/13 = 30.8%, ×12.2) · **Dense Retrieval** (3/13 = 23.1%, ×16.4) · **Late Interaction** (2/13 = 15.4%, ×36.5) · **Vector DB** (2/13 = 15.4%, ×36.5) · **QAT** (3/13 = 23.1%, ×11.0) · **Decoder-Only** (5/13 = 38.5%, ×3.3)

### Robotics & embodied AI (`robotics`, N=71)

**VLA** (57/71 = 80.3%, ×7.1) · **End-Effector** (41/71 = 57.7%, ×6.7) · **Teleoperation** (37/71 = 52.1%, ×7.1) · **Action Chunking** (34/71 = 47.9%, ×6.6) · **Action Expert** (31/71 = 43.7%, ×7.6) · **Action Tokens** (31/71 = 43.7%, ×7.4) · **Bimanual** (33/71 = 46.5%, ×6.2) · **Cross-Embodiment** (29/71 = 40.8%, ×7.7) · **OOD Generalization** (39/71 = 54.9%, ×3.2) · **Proprioception** (28/71 = 39.4%, ×6.0) · **Flow Matching** (34/71 = 47.9%, ×3.5) · **Long-Horizon** (32/71 = 45.1%, ×3.9) · **Embodied Reasoning** (21/71 = 29.6%, ×7.8) · **Hierarchical Planning** (23/71 = 32.4%, ×5.4)

### World models & simulation (`world`, N=20)

**World Model** (15/20 = 75.0%, ×9.7) · **Temporal Consistency** (11/20 = 55.0%, ×11.5) · **Geometric Cons.** (9/20 = 45.0%, ×16.0) · **Action-Cond. Gen** (7/20 = 35.0%, ×24.9) · **Physical AI** (8/20 = 40.0%, ×19.0) · **Scene Gen** (8/20 = 40.0%, ×17.8) · **Physics Sim** (11/20 = 55.0%, ×9.3) · **World Simulation** (7/20 = 35.0%, ×22.7) · **Interactive WM** (5/20 = 25.0%, ×35.6) · **WFM** (6/20 = 30.0%, ×23.7) · **Image-to-Video** (9/20 = 45.0%, ×9.2) · **Rollout** (5/20 = 25.0%, ×25.4) · **Latent Action** (7/20 = 35.0%, ×12.5) · **Multi-View Gen** (6/20 = 30.0%, ×16.4)

### Domain-specific (`specialized`, N=29)

**Safety Policy** (19/29 = 65.5%, ×2.7) · **Guard Model** (15/29 = 51.7%, ×4.2) · **Prompt Injection** (13/29 = 44.8%, ×3.8) · **Jailbreak** (14/29 = 48.3%, ×2.9) · **Over-Refusal** (12/29 = 41.4%, ×3.5) · **AI Control** (7/29 = 24.1%, ×8.6) · **CBRN Eval** (12/29 = 41.4%, ×2.9) · **Drug Discovery** (7/29 = 24.1%, ×7.2) · **Scheming** (10/29 = 34.5%, ×3.5) · **Red Teaming** (13/29 = 44.8%, ×2.0) · **Vulnerability Discovery** (10/29 = 34.5%, ×3.1) · **Clinical Decision** (5/29 = 17.2%, ×12.3) · **Loss of Control** (7/29 = 24.1%, ×5.7) · **Hallucination** (13/29 = 44.8%, ×1.6)
