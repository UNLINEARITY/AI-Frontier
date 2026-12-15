# AI Frontier Technical Terminology & Era Evolution Report

[中文](REPORT_CN.md) · Frontend Contract: [README.md](README.md) · Data Version: `2c157b9bf701` (schema v2)

> Statistical unit: **678 deduplicated valid documents** (545 full text / 0 PDF abstract or excerpt / 133 official web overview; 7 valid zero-hit documents kept in denominator; 0 empty/placeholder stubs excluded). Curated glossary: **574 canonical terms** (572 matched, 104,088 total mentions).
> Metric caveat: Every rate in this report is a **document mention rate** (`rate = df / N`) measuring textual coverage inside the analysed corpus — never real-world adoption, usage, invention date, market share, or model performance.

## 1. Corpus Audit, Strict Date Policy & Sample Composition

- **Deduplication**: Merged `abstracts/index.json` (639) and `reader-content/index.json` (546): collapsed 3 multi-revision arXiv groups and 2 identical-body web pairs, added 41 archive full-text reports without Pages summary cards, and excluded 0 empty/placeholder stubs → **678** statistical documents.
- **Strict report publication dates**: Taken only from `catalog.csv` / `sources.json` (never model release dates, file versions, or retrieval dates). Year known: 671, unknown: 7; half-year known: 671, unknown: 7; span `2022-01-20` to `2026-12-11` (Latest half-year (2026-H2) covers published dates up to 2026-12-11; never backfilled with future dates.). Undated documents remain in overall `N` and are excluded from time buckets.
- **Category mapping**: Evidence-backed only from `model-coverage.json` and `model-history.json`; **121** uncategorized documents stay in overall `N` without heuristic guessing.
- **Language support**: English prose/tables/captions are matched via word-bounded Unicode token trie; Chinese prose is matched only via explicit curated aliases_zh (display translations are never used as aliases). Other languages are not aliased.

### Period Sample Composition (Fulltext vs Non-Fulltext)

| Era | Years | All N | Fulltext N | PDF Excerpt N | Web Overview N | Fulltext Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `early` (2022–2023) | 2022–2023 | 59 | 56 | 0 | 3 | 94.9% |
| `mid` (2024) | 2024–2024 | 76 | 64 | 0 | 12 | 84.2% |
| `late` (2025+) | 2025+ | 536 | 423 | 0 | 113 | 78.9% |

## 2. Three-Period Trend Classification & Stratified Comparison

Thresholds (`default`): `N >= 10` per era, total dated `df >= 5`, early and mid both `< 2%` with a late jump classified as `emerging` (`▁▁█`), effective step/net shift `>= 3.0pp` (exact rational comparison, inclusive). Priority: `missing_period` → `insufficient_sample` → `emerging` → `rise_then_fall` → `fall_then_rise` → `period_rising` → `period_declining` → `stable` → `other_change`. Zero early baselines are flagged independently without infinite multipliers.

### 2.1 Emerging Techniques (`emerging` `▁▁█`, <2% in early & mid, breakout in 2025+)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Reasoning Effort | Reasoning & Agents | 0.0% | 0.0% | 18.1% | +18.1pp | Emerging | 99 |
| Bimanual Manipulation | Embodied & World Models | 0.0% | 1.3% | 9.7% | +9.7pp | Emerging | 53 |
| Long-Horizon Agent | Reasoning & Agents | 0.0% | 0.0% | 9.0% | +9.0pp | Emerging | 48 |
| Model Context Protocol (MCP) | Reasoning & Agents | 0.0% | 0.0% | 9.0% | +9.0pp | Emerging | 48 |
| Frontier Safety Framework (FSF) | Safety & Governance | 0.0% | 0.0% | 8.2% | +8.2pp | Emerging | 46 |
| Action Expert | Architecture & Attention | 0.0% | 1.3% | 7.5% | +7.5pp | Emerging | 41 |
| Agent Harness | Reasoning & Agents | 0.0% | 0.0% | 7.5% | +7.5pp | Emerging | 40 |
| Context Engineering | Reasoning & Agents | 0.0% | 0.0% | 7.1% | +7.1pp | Emerging | 39 |
| Sabotage Evaluation | Safety & Governance | 1.7% | 0.0% | 8.6% | +6.9pp | Emerging | 48 |
| Sycophancy | Safety & Governance | 0.0% | 0.0% | 6.7% | +6.7pp | Emerging | 36 |
| Multi-Token Prediction (MTP) | Efficiency & Infrastructure | 0.0% | 1.3% | 6.5% | +6.5pp | Emerging | 36 |
| Speculative Decoding | Efficiency & Infrastructure | 0.0% | 1.3% | 6.2% | +6.2pp | Emerging | 34 |
| Sandbagging (Capability Suppression) | Safety & Governance | 0.0% | 0.0% | 6.2% | +6.2pp | Emerging | 33 |
| Physics Simulation / Physics Engine | Embodied & World Models | 1.7% | 1.3% | 7.5% | +5.8pp | Emerging | 42 |
| Cold-Start Fine-Tuning | Post-training & RL | 0.0% | 0.0% | 5.6% | +5.6pp | Emerging | 30 |
| Protein Design & Engineering | Reasoning & Agents | 1.7% | 0.0% | 7.3% | +5.6pp | Emerging | 40 |
| Deep Research | Reasoning & Agents | 0.0% | 0.0% | 5.4% | +5.4pp | Emerging | 29 |
| Loss of Control | Safety & Governance | 0.0% | 1.3% | 5.2% | +5.2pp | Emerging | 29 |
| Best-of-N Sampling | Reasoning & Agents | 0.0% | 1.3% | 4.9% | +4.9pp | Emerging | 27 |
| Reinforcement Learning with Verifiable Rewards (RLVR) | Post-training & RL | 0.0% | 0.0% | 4.7% | +4.7pp | Emerging | 25 |

### 2.2 Rising Techniques (`period_rising` `▁▄█`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Post-training | Post-training & RL | 8.5% | 28.9% | 45.0% | +36.5pp | Rising | 272 |
| Tool Use | Reasoning & Agents | 8.5% | 14.5% | 33.8% | +25.3pp | Rising | 201 |
| Software Engineering Agent | Reasoning & Agents | 0.0% | 3.9% | 21.1% | +21.1pp | Rising | 118 |
| Reinforcement Learning (RL) | Post-training & RL | 25.4% | 26.3% | 46.3% | +20.8pp | Rising | 286 |
| Flow Matching | Multimodal & Generation | 1.7% | 5.3% | 17.0% | +15.3pp | Rising | 96 |
| Test-Time Compute Scaling | Reasoning & Agents | 0.0% | 5.3% | 14.7% | +14.7pp | Rising | 85 |
| Safety Policy / Usage Policy | Safety & Governance | 11.9% | 21.1% | 26.3% | +14.4pp | Rising | 167 |
| LLM-as-a-Judge | Post-training & RL | 0.0% | 13.2% | 13.8% | +13.8pp | Rising | 84 |
| Diffusion Transformer (DiT) | Architecture & Attention | 0.0% | 9.2% | 13.8% | +13.8pp | Rising | 81 |
| Computer Use | Reasoning & Agents | 1.7% | 5.3% | 15.3% | +13.6pp | Rising | 87 |
| Sandbox Execution | Reasoning & Agents | 3.4% | 9.2% | 16.8% | +13.4pp | Rising | 99 |
| Reward Hacking | Safety & Governance | 1.7% | 7.9% | 14.0% | +12.3pp | Rising | 83 |
| Group Relative Policy Optimization (GRPO) | Post-training & RL | 0.0% | 9.2% | 11.9% | +11.9pp | Rising | 71 |
| Vulnerability Discovery & Remediation | Safety & Governance | 1.7% | 3.9% | 13.6% | +11.9pp | Rising | 78 |
| Dual-Use Capability Uplift | Safety & Governance | 1.7% | 2.6% | 13.6% | +11.9pp | Rising | 77 |
| Multi-Agent Orchestration | Reasoning & Agents | 0.0% | 3.9% | 11.6% | +11.6pp | Rising | 65 |
| Code Execution Feedback | Reasoning & Agents | 3.4% | 9.2% | 14.9% | +11.5pp | Rising | 89 |
| Offensive Cyber Evaluation | Safety & Governance | 3.4% | 7.9% | 14.7% | +11.3pp | Rising | 89 |
| Prompt Injection (incl. Indirect, IPI) | Safety & Governance | 3.4% | 9.2% | 14.2% | +10.8pp | Rising | 85 |
| FP8 | Efficiency & Infrastructure | 0.0% | 5.3% | 10.3% | +10.3pp | Rising | 59 |

### 2.3 Rose-Then-Fell Techniques (`rise_then_fall` `▁█▄`, separated from rising)

| Term | Layer | 2022–23 | 2024 | 2025+ | Early→Mid | Mid→Late | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Supervised Fine-Tuning (SFT) | Post-training & RL | 27.1% | 55.3% | 39.0% | +28.1pp | -16.3pp | Rose, then fell | 270 |
| Instruction Tuning | Post-training & RL | 20.3% | 46.1% | 7.6% | +25.7pp | -38.4pp | Rose, then fell | 90 |
| Direct Preference Optimization (DPO) | Post-training & RL | 1.7% | 21.1% | 6.3% | +19.4pp | -14.7pp | Rose, then fell | 51 |
| Rotary Position Embedding (RoPE) | Architecture & Attention | 11.9% | 27.6% | 15.7% | +15.8pp | -12.0pp | Rose, then fell | 112 |
| Synthetic Data Generation (SDG) | Pre-training & Data | 1.7% | 17.1% | 6.9% | +15.4pp | -10.2pp | Rose, then fell | 51 |
| Chain-of-Thought (CoT) | Reasoning & Agents | 25.4% | 40.8% | 23.9% | +15.4pp | -16.9pp | Rose, then fell | 175 |
| Grouped-Query Attention (GQA) | Architecture & Attention | 5.1% | 19.7% | 6.5% | +14.7pp | -13.2pp | Rose, then fell | 53 |
| BF16 (bfloat16) | Efficiency & Infrastructure | 10.2% | 23.7% | 14.9% | +13.5pp | -8.8pp | Rose, then fell | 104 |
| Data Mixing | Pre-training & Data | 15.3% | 27.6% | 14.4% | +12.4pp | -13.3pp | Rose, then fell | 107 |
| Mixture of Experts (MoE) | Architecture & Attention | 11.9% | 23.7% | 20.5% | +11.8pp | -3.2pp | Rose, then fell | 138 |
| Dynamic / Native Resolution (NaViT) | Architecture & Attention | 0.0% | 10.5% | 5.6% | +10.5pp | -4.9pp | Rose, then fell | 38 |
| Bradley-Terry Model | Post-training & RL | 0.0% | 10.5% | 5.2% | +10.5pp | -5.3pp | Rose, then fell | 36 |
| Reinforcement Learning from Human Feedback (RLHF) | Post-training & RL | 20.3% | 30.3% | 9.7% | +9.9pp | -20.6pp | Rose, then fell | 87 |
| RMSNorm | Architecture & Attention | 5.1% | 14.5% | 7.6% | +9.4pp | -6.8pp | Rose, then fell | 55 |
| Tensor Parallelism | Efficiency & Infrastructure | 5.1% | 14.5% | 6.3% | +9.4pp | -8.1pp | Rose, then fell | 48 |
| Red Teaming | Safety & Governance | 18.6% | 27.6% | 23.1% | +9.0pp | -4.5pp | Rising | 158 |
| Fill-in-the-Middle (FIM) | Architecture & Attention | 1.7% | 10.5% | 0.2% | +8.8pp | -10.3pp | Rose, then fell | 10 |
| Synthetic Data | Pre-training & Data | 20.3% | 28.9% | 20.3% | +8.6pp | -8.6pp | Rose, then fell | 143 |
| Rejection Sampling | Post-training & RL | 3.4% | 11.8% | 6.3% | +8.5pp | -5.5pp | Rose, then fell | 45 |
| YaRN | Architecture & Attention | 0.0% | 7.9% | 2.4% | +7.9pp | -5.5pp | Rose, then fell | 19 |

### 2.4 Declining Techniques (`period_declining` `█▄▁`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Contrastive Language-Image Pretraining (CLIP) | Pre-training & Data | 35.6% | 13.2% | 9.7% | -25.9pp | Declining | 83 |
| SentencePiece | Architecture & Attention | 25.4% | 9.2% | 0.6% | -24.9pp | Declining | 25 |
| Decoder-Only Transformer | Architecture & Attention | 32.2% | 23.7% | 7.8% | -24.4pp | Declining | 79 |
| Vision Transformer (ViT) | Architecture & Attention | 33.9% | 25.0% | 10.6% | -23.3pp | Declining | 96 |
| Text Embedding | Architecture & Attention | 25.4% | 7.9% | 7.3% | -18.1pp | Declining | 60 |
| Byte-Pair Encoding (BPE) | Architecture & Attention | 20.3% | 11.8% | 3.2% | -17.2pp | Declining | 38 |
| Language Identification | Multimodal & Generation | 18.6% | 3.9% | 3.2% | -15.5pp | Declining | 31 |
| Neural Scaling Laws | Pre-training & Data | 22.0% | 11.8% | 8.2% | -13.8pp | Declining | 66 |
| Contrastive Learning / InfoNCE | Pre-training & Data | 16.9% | 5.3% | 4.1% | -12.8pp | Declining | 36 |
| Vector-Quantized VAE (VQ-VAE) | Architecture & Attention | 15.3% | 5.3% | 2.4% | -12.8pp | Declining | 26 |
| AdamW | Efficiency & Infrastructure | 27.1% | 19.7% | 14.6% | -12.6pp | Declining | 109 |
| VQGAN | Architecture & Attention | 11.9% | 3.9% | 0.2% | -11.7pp | Declining | 11 |
| Text-to-Image Generation (T2I) | Multimodal & Generation | 20.3% | 15.8% | 8.8% | -11.6pp | Declining | 72 |
| In-Context Learning | Reasoning & Agents | 18.6% | 13.2% | 7.1% | -11.6pp | Declining | 59 |
| Layer Normalization (LayerNorm) | Architecture & Attention | 18.6% | 13.2% | 7.6% | -11.0pp | Declining | 62 |

### 2.5 All-Corpus vs Fulltext-Only Trend Divergences (Composition Bias Check)

Full-text documents surface fine-grained terms at higher mention rates than short abstracts or web overviews. Among non-benchmark techniques with `df >= 10`, **53** shift trend class under `fulltext`-only (representative examples below):

| Term | All-Corpus Class | Fulltext-Only Class | All Net Delta | Fulltext Net Delta |
| --- | --- | --- | ---: | ---: |
| Red Teaming | Rose, then fell | Rising | +4.5pp | +10.0pp |
| Deduplication | Other shift | Fell, then rose | -6.2pp | -3.1pp |
| Vision Encoder | Other shift | Rising | +4.5pp | +7.0pp |
| CBRN Eval | Other shift | Rising | +6.8pp | +10.2pp |
| Guard Model | Other shift | Rising | +3.3pp | +3.7pp |
| Over-Refusal | Other shift | Rising | +7.4pp | +10.5pp |
| Quality Filtering | Roughly stable | Other shift | +1.4pp | +3.6pp |
| SigLIP | Other shift | Rising | +6.7pp | +8.4pp |
| Data Parallel | Other shift | Rose, then fell | -5.3pp | -4.2pp |
| SwiGLU | Other shift | Rose, then fell | -5.5pp | -5.2pp |
| Shared Experts | Other shift | Rose, then fell | +6.5pp | +7.1pp |
| Hierarchical Planning | Roughly stable | Other shift | -0.1pp | +1.4pp |

### 2.6 Threshold Sensitivity Comparison (`default` vs `strict`)

Comparing `default` (`min_period_n=10, min_support_df=5, min_change_pp=3.0`) against `strict` (`min_period_n=15, min_support_df=10, min_change_pp=5.0`), **182** non-benchmark techniques change class:

| Trend Class | `default` Count | `strict` Count |
| --- | ---: | ---: |
| `insufficient_sample` (Insufficient sample) | 83 | 178 |
| `emerging` (Emerging) | 36 | 16 |
| `period_rising` (Rising) | 35 | 29 |
| `rise_then_fall` (Rose, then fell) | 36 | 24 |
| `fall_then_rise` (Fell, then rose) | 15 | 4 |
| `period_declining` (Declining) | 28 | 19 |
| `stable` (Roughly stable) | 179 | 161 |
| `other_change` (Other shift) | 76 | 57 |

## 3. Benchmark Generational Shift (Sorted by Early→Late Net Delta)

| Benchmark | 2022–23 | 2024 | 2025+ | Net Delta | Trend Class | All df |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GPQA | 0.0% | 19.7% | 20.0% | +20.0pp | Rising | 124 |
| Terminal-Bench | 0.0% | 0.0% | 15.7% | +15.7pp | Emerging | 85 |
| MMLU-Pro | 0.0% | 13.2% | 15.3% | +15.3pp | Rising | 92 |
| AIME | 0.0% | 13.2% | 14.7% | +14.7pp | Rising | 91 |
| HLE | 0.0% | 0.0% | 13.8% | +13.8pp | Emerging | 77 |
| LiveCodeBench | 0.0% | 9.2% | 12.1% | +12.1pp | Rising | 74 |
| SWE-bench Verified | 0.0% | 6.6% | 11.9% | +11.9pp | Rising | 71 |
| SWE-bench | 0.0% | 7.9% | 11.4% | +11.4pp | Rising | 68 |
| SimpleQA | 0.0% | 5.3% | 9.0% | +9.0pp | Rising | 54 |
| SecureBio | 0.0% | 0.0% | 8.8% | +8.8pp | Emerging | 48 |
| BLEU | 27.1% | 9.2% | 4.5% | -22.6pp | Declining | 47 |
| HellaSwag | 25.4% | 31.6% | 5.0% | -20.4pp | Rose, then fell | 66 |
| ImageNet | 22.0% | 5.3% | 3.5% | -18.5pp | Declining | 36 |
| COCO | 20.3% | 10.5% | 2.8% | -17.5pp | Declining | 35 |
| WinoGrande | 22.0% | 26.3% | 4.7% | -17.4pp | Rose, then fell | 58 |
| RealToxicityPrompts | 16.9% | 3.9% | 0.2% | -16.8pp | Declining | 14 |
| HumanEval | 25.4% | 40.8% | 9.0% | -16.5pp | Rose, then fell | 94 |
| TruthfulQA | 16.9% | 11.8% | 0.7% | -16.2pp | Declining | 23 |
| ARC | 18.6% | 30.3% | 3.5% | -15.1pp | Rose, then fell | 53 |
| PIQA | 20.3% | 18.4% | 5.4% | -14.9pp | Declining | 55 |

## 4. Technology Evolution Lineages (Measured Annual Document Mention Rate)

### Attention and Sequence Modeling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Multi-Head Attention | MHA, FlashAttention | 10.0% | 15.4% | 22.4% | 9.5% | 6.1% |
| 2023 Multi-Query Attention | MQA | 10.0% | 5.1% | 5.3% | 2.9% | 2.5% |
| 2023-2024 Grouped-Query Attention | GQA | 0.0% | 7.7% | 19.7% | 11.4% | 3.4% |
| 2024-2025 Multi-Head Latent Attention | MLA | 0.0% | 0.0% | 3.9% | 3.8% | 3.1% |
| 2025-2026 Linear-Delta and Native Sparse Attention | GLA, Linear Attention, GDN, KDA, NSA, DSA | 0.0% | 2.6% | 0.0% | 4.3% | 6.4% |

### Post-Training and Alignment

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Instruction Tuning and RLHF | Instruction Tuning, RLHF, PPO, Constitutional AI | 25.0% | 41.0% | 61.8% | 32.4% | 14.1% |
| 2023-2024 Direct Preference Optimization | DPO, Rejection Sampling, RLAIF | 0.0% | 10.3% | 25.0% | 21.9% | 6.1% |
| 2024-2025 Group-Relative Policy Optimization | GRPO, Expert Iteration, MixGRPO | 5.0% | 0.0% | 9.2% | 18.1% | 9.2% |
| 2025-2026 Verifiable Rewards and Agentic RL | RLVR, Verifiable Reward, Agentic RL, GSPO | 0.0% | 5.1% | 2.6% | 17.6% | 10.4% |

### Reasoning and Test-Time Scaling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Chain-of-Thought and Few-Shot Prompting | CoT, In-Context Learning, Self-Consistency | 35.0% | 43.6% | 47.4% | 36.2% | 27.0% |
| 2024 Self-Consistency, Search, and Process Supervision | PRM, Best-of-N, MCTS, Visual CoT | 0.0% | 2.6% | 6.6% | 5.7% | 7.4% |
| 2025 Long Chain-of-Thought Reinforcement Learning | Expert Iteration, Reward Hacking, Embodied CoT, Test-Time Scaling, Tool Use, Self-Verification | 5.0% | 12.8% | 21.1% | 46.2% | 39.6% |
| 2025-2026 Formal Verification and Tool-Integrated Reasoning | Formal Proving, Autoformalization, Lean 4, MCTS, Test-Time Scaling, Tool Use, Self-Verification | 0.0% | 15.4% | 18.4% | 41.9% | 39.6% |

### Visual Generation Paradigm

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 DDPM and U-Net | Diffusion Model, DDIM, U-Net, FID | 30.0% | 10.3% | 17.1% | 19.0% | 8.6% |
| 2022-2023 Latent Diffusion | Latent Diffusion, VAE | 20.0% | 15.4% | 14.5% | 15.7% | 8.9% |
| 2024 Diffusion Transformers and MMDiT | DiT, MMDiT | 0.0% | 0.0% | 9.2% | 20.5% | 10.4% |
| 2024-2025 Flow Matching and Rectified Flow | Flow Matching, Rectified Flow | 0.0% | 2.6% | 6.6% | 21.4% | 15.6% |
| 2025-2026 Unified Autoregressive and Diffusion | AR-Diffusion Hybrid, Autoregressive Image | 10.0% | 0.0% | 1.3% | 1.9% | 0.3% |

### Video and World Simulation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Factorized Video Diffusion | Space-Time Attention, Text-to-Video, FVD | 10.0% | 0.0% | 3.9% | 9.5% | 4.9% |
| 2024 3D Causal VAE and Full Attention | Causal 3D VAE, 3D Full Attention, VBench | 0.0% | 0.0% | 2.6% | 3.3% | 0.9% |
| 2024-2025 Action-Conditioned World Models | Action-Cond. Gen, World Model, Interactive WM, World Simulation | 0.0% | 5.1% | 2.6% | 9.5% | 9.5% |
| 2025-2026 World Action Models | WAM, WFM, Video-to-Action | 0.0% | 0.0% | 0.0% | 2.4% | 4.0% |

### Embodied Robotics Policies

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Behavior Cloning | Behavior Cloning, Imitation Learning, Language-Conditioned, CALVIN | 10.0% | 10.3% | 5.3% | 12.4% | 5.5% |
| 2023-2024 Action Chunking and Diffusion Policy | Action Chunking, Diffusion Policy, Real-Time Chunking, LIBERO, SIMPLER | 0.0% | 2.6% | 2.6% | 11.4% | 10.7% |
| 2024-2025 Vision-Language-Action Models | VLA, Video VLA | 0.0% | 7.7% | 3.9% | 14.3% | 13.8% |
| 2025 Flow VLA and Dual-System Control | Flow Matching, Action Expert, Dual-System | 0.0% | 2.6% | 5.3% | 22.9% | 15.6% |
| 2025-2026 Real-World Online RL and Fleet Learning | Real-World RL, Fleet Learning, RoboTwin | 0.0% | 0.0% | 5.3% | 7.1% | 8.6% |

### Speech and Realtime Audio

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Encoder-Decoder ASR and CTC | Encoder-Decoder ASR, CTC, ASR, LibriSpeech | 15.0% | 20.5% | 9.2% | 11.4% | 16.9% |
| 2023-2024 Neural Audio Codecs and Residual VQ | Audio Codec, RVQ, FLEURS | 5.0% | 15.4% | 7.9% | 4.8% | 7.1% |
| 2024-2025 Full-Duplex Speech-to-Speech | Full-Duplex, S2ST, Spoken LM | 0.0% | 5.1% | 1.3% | 1.4% | 4.0% |
| 2025-2026 Semantic VAD and Streaming Speech LLMs | Semantic VAD, VAD, Streaming ASR, Turn-Taking, MMAU | 5.0% | 7.7% | 1.3% | 6.2% | 8.9% |

### Training and Inference Precision

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 FP16 and BF16 | BF16, Mixed Precision | 15.0% | 12.8% | 23.7% | 15.7% | 16.3% |
| 2024 FP8 | FP8 | 0.0% | 0.0% | 5.3% | 11.4% | 9.5% |
| 2025-2026 NVFP4, FP4, and Speculative Decoding | NVFP4, MXFP, Speculative Decoding | 0.0% | 0.0% | 1.3% | 5.7% | 9.5% |

### Distributed Parallelism

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Data, Tensor, and Pipeline Parallelism | Data Parallel, Tensor Parallel, Pipeline Parallel, 1F1B | 25.0% | 15.4% | 18.4% | 14.3% | 8.6% |
| 2022-2023 FSDP and ZeRO | FSDP, ZeRO | 15.0% | 10.3% | 13.2% | 11.0% | 7.4% |
| 2024-2026 Context and Expert Parallelism with Overlap | Context Parallel, Sequence Parallel, Expert Parallel, 3D/4D Parallel, Ulysses, Comm Overlap, DualPipe | 5.0% | 2.6% | 13.2% | 14.3% | 7.7% |

### Coding and Agent Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 HumanEval and MBPP | HumanEval, MBPP | 15.0% | 30.8% | 42.1% | 13.3% | 8.0% |
| 2024-2025 LiveCodeBench | LiveCodeBench | 0.0% | 0.0% | 9.2% | 18.6% | 8.0% |
| 2024-2025 SWE-bench | SWE-bench, SWE-bench Verified, SWE-bench Pro | 0.0% | 0.0% | 9.2% | 17.6% | 16.9% |
| 2025-2026 Terminal, OS, and Browsing Agents | Terminal-Bench, OSWorld, BrowseComp, AndroidWorld, WebArena, GAIA, tau-bench, MLE-bench, Computer Use | 0.0% | 2.6% | 7.9% | 19.5% | 29.1% |

### General Knowledge Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 SuperGLUE and Commonsense Suites | SuperGLUE, HellaSwag, PIQA, WinoGrande, ARC | 40.0% | 25.6% | 34.2% | 11.0% | 5.5% |
| 2023-2024 MMLU, GSM8K, and MATH | MMLU, GSM8K, MATH, MMLU-Pro | 25.0% | 30.8% | 48.7% | 30.0% | 18.1% |
| 2024-2025 GPQA and AIME | GPQA, AIME, SimpleQA | 0.0% | 0.0% | 26.3% | 33.3% | 18.1% |
| 2025-2026 HLE, FrontierMath, and ARC-AGI | HLE, FrontierMath, ARC-AGI | 0.0% | 0.0% | 0.0% | 11.0% | 17.5% |

### Retrieval and Representation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 BM25 and Dense Bi-Encoders | BM25, Bi-Encoder, Dense Retrieval | 15.0% | 0.0% | 5.3% | 3.3% | 2.1% |
| 2023 Contrastive Learning and Hard Negatives | InfoNCE, Hard Negatives | 15.0% | 23.1% | 5.3% | 7.1% | 5.2% |
| 2024 Matryoshka and Binary Quantization | MRL, MTEB | 0.0% | 0.0% | 1.3% | 1.9% | 1.2% |
| 2024-2026 Late Interaction and Multimodal Retrieval | Late Interaction, Cross-Encoder, MM Retrieval, ViDoRe | 25.0% | 17.9% | 2.6% | 7.1% | 4.9% |

### Safety and Governance

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Toxicity Filters and Red Teaming | RealToxicityPrompts, Red Teaming | 30.0% | 30.8% | 27.6% | 21.4% | 24.2% |
| 2022-2023 RLHF and Constitutional AI | RLHF, Constitutional AI, BBQ | 5.0% | 30.8% | 35.5% | 21.0% | 10.1% |
| 2024-2025 Deliberative Alignment and Guardrails | Deliberative Alignment, Guard Model, Safety Policy, Pre-Deploy Eval | 10.0% | 23.1% | 26.3% | 26.2% | 31.6% |
| 2025-2026 Monitorability, CBRN, Cyber, and RSP | CoT Monitorability, CBRN Eval, Offensive Cyber, ExploitBench, RSP, FSF, Preparedness, ProtocolQA, SecureBio | 5.0% | 10.3% | 17.1% | 19.5% | 25.5% |

### Long-Context Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2024 Needle-in-a-Haystack | NIAH | 0.0% | 0.0% | 13.2% | 4.3% | 2.5% |
| 2024-2026 Multi-Task Long Context | RULER | 0.0% | 0.0% | 5.3% | 8.1% | 3.4% |

## 5. High-Frequency & Signature Techniques by Official Category

### Language & coding (`language`, N=289)

**RL** (161/289 = 55.7%, ×1.3) · **SFT** (152/289 = 52.6%, ×1.3) · **Hallucination** (137/289 = 47.4%, ×1.6) · **Tool Use** (132/289 = 45.7%, ×1.5) · **Post-training** (143/289 = 49.5%, ×1.2) · **CoT** (121/289 = 41.9%, ×1.6) · **Red Teaming** (113/289 = 39.1%, ×1.7) · **SWE Agent** (98/289 = 33.9%, ×1.9) · **Safety Policy** (110/289 = 38.1%, ×1.5) · **CBRN Eval** (86/289 = 29.8%, ×2.0) · **Jailbreak** (90/289 = 31.1%, ×1.8) · **MoE** (95/289 = 32.9%, ×1.6) · **Synthetic Data** (95/289 = 32.9%, ×1.6) · **Sandbox** (82/289 = 28.4%, ×1.9)

### Vision (`vision`, N=97)

**OCR** (46/97 = 47.4%, ×3.5) · **Vision Encoder** (48/97 = 49.5%, ×2.9) · **ViT** (38/97 = 39.2%, ×2.8) · **Hallucination** (47/97 = 48.5%, ×1.6) · **Post-training** (50/97 = 51.5%, ×1.3) · **Visual Grounding** (25/97 = 25.8%, ×3.6) · **SFT** (44/97 = 45.4%, ×1.1) · **Object Detection** (23/97 = 23.7%, ×3.6) · **SigLIP** (24/97 = 24.7%, ×3.1) · **Computer Use** (28/97 = 28.9%, ×2.2) · **RL** (39/97 = 40.2%, ×1.0) · **Red Teaming** (31/97 = 32.0%, ×1.4) · **CLIP** (25/97 = 25.8%, ×2.1) · **Data Mixing** (27/97 = 27.8%, ×1.8)

### Image & 3D generation (`image`, N=44)

**Text-to-Image** (34/44 = 77.3%, ×7.3) · **Image Editing** (24/44 = 54.5%, ×8.6) · **Text Rendering** (20/44 = 45.5%, ×10.6) · **Diffusion Model** (23/44 = 52.3%, ×4.2) · **VAE** (19/44 = 43.2%, ×4.4) · **Latent Diffusion** (13/44 = 29.5%, ×6.5) · **Inpainting** (12/44 = 27.3%, ×6.6) · **CLIP** (17/44 = 38.6%, ×3.2) · **Super-Resolution** (9/44 = 20.5%, ×9.9) · **Mesh Generation** (7/44 = 15.9%, ×15.4) · **VecSet** (6/44 = 13.6%, ×15.4) · **Flow Matching** (15/44 = 34.1%, ×2.4) · **DiT** (14/44 = 31.8%, ×2.7) · **SDF** (6/44 = 13.6%, ×11.6)

### Video generation (`video`, N=28)

**Text-to-Video** (18/28 = 64.3%, ×11.8) · **Image-to-Video** (15/28 = 53.6%, ×11.0) · **Temporal Consistency** (15/28 = 53.6%, ×10.4) · **Subject Consistency** (11/28 = 39.3%, ×10.7) · **VAE** (15/28 = 53.6%, ×5.4) · **Video Editing** (9/28 = 32.1%, ×10.9) · **Camera Control** (8/28 = 28.6%, ×11.4) · **Optical Flow** (8/28 = 28.6%, ×11.4) · **DiT** (13/28 = 46.4%, ×3.9) · **Diffusion Model** (13/28 = 46.4%, ×3.7) · **Text-to-Image** (11/28 = 39.3%, ×3.7) · **Image Editing** (9/28 = 32.1%, ×5.1) · **Reference-to-Video** (4/28 = 14.3%, ×24.2) · **Super-Resolution** (6/28 = 21.4%, ×10.4)

### Speech & audio (`audio`, N=75)

**TTS** (36/75 = 48.0%, ×6.3) · **ASR** (43/75 = 57.3%, ×4.0) · **Prosody** (23/75 = 30.7%, ×8.0) · **Paralinguistic** (17/75 = 22.7%, ×9.0) · **VAD** (19/75 = 25.3%, ×7.2) · **Voice Cloning** (16/75 = 21.3%, ×7.6) · **RVQ** (15/75 = 20.0%, ×6.8) · **Vocoder** (14/75 = 18.7%, ×7.4) · **Log-Mel** (15/75 = 20.0%, ×5.9) · **S2TT** (12/75 = 16.0%, ×7.2) · **Language ID** (15/75 = 20.0%, ×4.4) · **Full-Duplex** (11/75 = 14.7%, ×7.6) · **Semantic Tokens** (11/75 = 14.7%, ×7.6) · **SFT** (30/75 = 40.0%, ×1.0)

### Embeddings & retrieval (`retrieval`, N=11)

**MRL** (6/11 = 54.5%, ×52.8) · **MM Embedding** (5/11 = 45.5%, ×38.5) · **Semantic Search** (5/11 = 45.5%, ×30.8) · **Hard Negatives** (5/11 = 45.5%, ×18.1) · **InfoNCE** (6/11 = 54.5%, ×10.3) · **Cross-Encoder** (5/11 = 45.5%, ×11.9) · **Text Embedding** (5/11 = 45.5%, ×5.1) · **RAG** (4/11 = 36.4%, ×6.7) · **INT8** (3/11 = 27.3%, ×10.9) · **Dense Retrieval** (2/11 = 18.2%, ×13.7) · **QAT** (2/11 = 18.2%, ×8.8) · **Text-to-Image** (3/11 = 27.3%, ×2.6) · **Decoder-Only** (3/11 = 27.3%, ×2.3) · **CLIP** (3/11 = 27.3%, ×2.2)

### Robotics & embodied AI (`robotics`, N=70)

**VLA** (55/70 = 78.6%, ×6.7) · **End-Effector** (41/70 = 58.6%, ×6.5) · **Teleoperation** (36/70 = 51.4%, ×6.8) · **Action Chunking** (34/70 = 48.6%, ×6.3) · **Action Expert** (31/70 = 44.3%, ×7.3) · **Action Tokens** (31/70 = 44.3%, ×7.1) · **Bimanual** (33/70 = 47.1%, ×6.0) · **Cross-Embodiment** (29/70 = 41.4%, ×7.2) · **Proprioception** (28/70 = 40.0%, ×5.8) · **OOD Generalization** (38/70 = 54.3%, ×3.1) · **Long-Horizon** (32/70 = 45.7%, ×3.9) · **Flow Matching** (34/70 = 48.6%, ×3.4) · **Embodied Reasoning** (21/70 = 30.0%, ×7.5) · **Hierarchical Planning** (23/70 = 32.9%, ×5.2)

### World models & simulation (`world`, N=20)

**World Model** (15/20 = 75.0%, ×9.2) · **Temporal Consistency** (11/20 = 55.0%, ×10.7) · **Geometric Cons.** (9/20 = 45.0%, ×15.3) · **Action-Cond. Gen** (7/20 = 35.0%, ×23.7) · **Physical AI** (8/20 = 40.0%, ×18.1) · **Scene Gen** (8/20 = 40.0%, ×17.0) · **Physics Sim** (11/20 = 55.0%, ×8.9) · **World Simulation** (7/20 = 35.0%, ×21.6) · **Interactive WM** (5/20 = 25.0%, ×33.9) · **WFM** (6/20 = 30.0%, ×22.6) · **Image-to-Video** (9/20 = 45.0%, ×9.2) · **Rollout** (5/20 = 25.0%, ×24.2) · **Latent Action** (7/20 = 35.0%, ×11.9) · **Multi-View Gen** (6/20 = 30.0%, ×15.6)

### Domain-specific (`specialized`, N=28)

**Safety Policy** (19/28 = 67.9%, ×2.8) · **Guard Model** (15/28 = 53.6%, ×4.2) · **Prompt Injection** (13/28 = 46.4%, ×3.7) · **Over-Refusal** (12/28 = 42.9%, ×3.5) · **Jailbreak** (13/28 = 46.4%, ×2.7) · **CBRN Eval** (12/28 = 42.9%, ×2.9) · **AI Control** (7/28 = 25.0%, ×8.1) · **Red Teaming** (13/28 = 46.4%, ×2.0) · **Drug Discovery** (7/28 = 25.0%, ×6.8) · **Vulnerability Discovery** (10/28 = 35.7%, ×3.1) · **Clinical Decision** (5/28 = 17.9%, ×12.1) · **Loss of Control** (7/28 = 25.0%, ×5.8) · **Hallucination** (13/28 = 46.4%, ×1.6) · **Eval Awareness** (8/28 = 28.6%, ×4.0)
