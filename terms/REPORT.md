# AI Frontier Technical Terminology & Era Evolution Report

[中文](REPORT_CN.md) · Frontend Contract: [README.md](README.md) · Data Version: `dd33fe082806` (schema v2)

> Statistical unit: **780 deduplicated valid documents** (571 full text / 0 PDF abstract or excerpt / 209 official web overview; 20 valid zero-hit documents kept in denominator; 0 empty/placeholder stubs excluded). Curated glossary: **574 canonical terms** (572 matched, 106,785 total mentions).
> Metric caveat: Every rate in this report is a **document mention rate** (`rate = df / N`) measuring textual coverage inside the analysed corpus — never real-world adoption, usage, invention date, market share, or model performance.

## 1. Corpus Audit, Strict Date Policy & Sample Composition

- **Deduplication**: Merged `abstracts/index.json` (741) and `reader-content/index.json` (572): collapsed 1 multi-revision arXiv groups and 2 identical-body web pairs, added 41 archive full-text reports without Pages summary cards, and excluded 0 empty/placeholder stubs → **780** statistical documents.
- **Strict report publication dates**: Taken only from `catalog.csv` / `sources.json` (never model release dates, file versions, or retrieval dates). Year known: 736, unknown: 44; half-year known: 736, unknown: 44; span `2022-01-20` to `2026-12-22` (Latest half-year (2026-H2) covers published dates up to 2026-12-22; never backfilled with future dates.). Undated documents remain in overall `N` and are excluded from time buckets.
- **Category mapping**: Evidence-backed only from `model-coverage.json` and `model-history.json`; **140** uncategorized documents stay in overall `N` without heuristic guessing.
- **Language support**: English prose/tables/captions are matched via word-bounded Unicode token trie; Chinese prose is matched only via explicit curated aliases_zh (display translations are never used as aliases). Other languages are not aliased.

### Period Sample Composition (Fulltext vs Non-Fulltext)

| Era | Years | All N | Fulltext N | PDF Excerpt N | Web Overview N | Fulltext Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `early` (2022–2023) | 2022–2023 | 59 | 56 | 0 | 3 | 94.9% |
| `mid` (2024) | 2024–2024 | 76 | 64 | 0 | 12 | 84.2% |
| `late` (2025+) | 2025+ | 601 | 446 | 0 | 155 | 74.2% |

## 2. Three-Period Trend Classification & Stratified Comparison

Thresholds (`default`): `N >= 10` per era, total dated `df >= 5`, early and mid both `< 2%` with a late jump classified as `emerging` (`▁▁█`), effective step/net shift `>= 3.0pp` (exact rational comparison, inclusive). Priority: `missing_period` → `insufficient_sample` → `emerging` → `rise_then_fall` → `fall_then_rise` → `period_rising` → `period_declining` → `stable` → `other_change`. Zero early baselines are flagged independently without infinite multipliers.

### 2.1 Emerging Techniques (`emerging` `▁▁█`, <2% in early & mid, breakout in 2025+)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Reasoning Effort | Reasoning & Agents | 0.0% | 0.0% | 17.3% | +17.3pp | Emerging | 110 |
| Bimanual Manipulation | Embodied & World Models | 0.0% | 1.3% | 8.8% | +8.8pp | Emerging | 54 |
| Frontier Safety Framework (FSF) | Safety & Governance | 0.0% | 0.0% | 8.5% | +8.5pp | Emerging | 53 |
| Model Context Protocol (MCP) | Reasoning & Agents | 0.0% | 0.0% | 7.8% | +7.8pp | Emerging | 50 |
| Long-Horizon Agent | Reasoning & Agents | 0.0% | 0.0% | 7.8% | +7.8pp | Emerging | 47 |
| Agent Harness | Reasoning & Agents | 0.0% | 0.0% | 7.2% | +7.2pp | Emerging | 45 |
| Action Expert | Architecture & Attention | 0.0% | 1.3% | 6.7% | +6.7pp | Emerging | 41 |
| Context Engineering | Reasoning & Agents | 0.0% | 0.0% | 6.5% | +6.5pp | Emerging | 41 |
| Sabotage Evaluation | Safety & Governance | 1.7% | 0.0% | 8.2% | +6.5pp | Emerging | 52 |
| Multi-Token Prediction (MTP) | Efficiency & Infrastructure | 0.0% | 1.3% | 6.3% | +6.3pp | Emerging | 41 |
| Sycophancy | Safety & Governance | 0.0% | 0.0% | 6.0% | +6.0pp | Emerging | 37 |
| Speculative Decoding | Efficiency & Infrastructure | 0.0% | 1.3% | 5.8% | +5.8pp | Emerging | 39 |
| Loss of Control | Safety & Governance | 0.0% | 1.3% | 5.3% | +5.3pp | Emerging | 34 |
| Sandbagging (Capability Suppression) | Safety & Governance | 0.0% | 0.0% | 5.3% | +5.3pp | Emerging | 33 |
| Cold-Start Fine-Tuning | Post-training & RL | 0.0% | 0.0% | 5.2% | +5.2pp | Emerging | 31 |
| Physics Simulation / Physics Engine | Embodied & World Models | 1.7% | 1.3% | 6.8% | +5.1pp | Emerging | 43 |
| Protein Design & Engineering | Reasoning & Agents | 1.7% | 0.0% | 6.7% | +5.0pp | Emerging | 42 |
| Deep Research | Reasoning & Agents | 0.0% | 0.0% | 4.8% | +4.8pp | Emerging | 29 |
| Reinforcement Learning with Verifiable Rewards (RLVR) | Post-training & RL | 0.0% | 0.0% | 4.2% | +4.2pp | Emerging | 25 |
| AI Control (Control Evaluations) | Safety & Governance | 0.0% | 0.0% | 3.8% | +3.8pp | Emerging | 23 |

### 2.2 Rising Techniques (`period_rising` `▁▄█`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Post-training | Post-training & RL | 8.5% | 28.9% | 42.3% | +33.8pp | Rising | 289 |
| Tool Use | Reasoning & Agents | 8.5% | 13.2% | 32.3% | +23.8pp | Rising | 222 |
| Software Engineering Agent | Reasoning & Agents | 0.0% | 3.9% | 20.0% | +20.0pp | Rising | 129 |
| Reinforcement Learning (RL) | Post-training & RL | 25.4% | 26.3% | 43.6% | +18.2pp | Rising | 305 |
| Flow Matching | Multimodal & Generation | 1.7% | 5.3% | 15.6% | +13.9pp | Rising | 100 |
| Test-Time Compute Scaling | Reasoning & Agents | 0.0% | 5.3% | 13.5% | +13.5pp | Rising | 87 |
| Diffusion Transformer (DiT) | Architecture & Attention | 0.0% | 9.2% | 12.8% | +12.8pp | Rising | 84 |
| Computer Use | Reasoning & Agents | 1.7% | 5.3% | 14.3% | +12.6pp | Rising | 94 |
| Sandbox Execution | Reasoning & Agents | 3.4% | 7.9% | 15.1% | +11.8pp | Rising | 101 |
| Safety Policy / Usage Policy | Safety & Governance | 13.6% | 25.0% | 25.1% | +11.6pp | Rising | 184 |
| Reward Hacking | Safety & Governance | 1.7% | 7.9% | 12.6% | +11.0pp | Rising | 86 |
| Vulnerability Discovery & Remediation | Safety & Governance | 1.7% | 3.9% | 12.6% | +11.0pp | Rising | 83 |
| Offensive Cyber Evaluation | Safety & Governance | 3.4% | 7.9% | 14.3% | +10.9pp | Rising | 97 |
| Code Execution Feedback | Reasoning & Agents | 3.4% | 9.2% | 14.3% | +10.9pp | Rising | 96 |
| Dual-Use Capability Uplift | Safety & Governance | 1.7% | 2.6% | 12.5% | +10.8pp | Rising | 80 |
| Group Relative Policy Optimization (GRPO) | Post-training & RL | 0.0% | 9.2% | 10.6% | +10.6pp | Rising | 72 |
| Multi-Agent Orchestration | Reasoning & Agents | 0.0% | 3.9% | 10.3% | +10.3pp | Rising | 66 |
| vLLM | Efficiency & Infrastructure | 0.0% | 3.9% | 9.8% | +9.8pp | Rising | 64 |
| FP8 | Efficiency & Infrastructure | 0.0% | 5.3% | 9.7% | +9.7pp | Rising | 63 |
| Prompt Injection (incl. Indirect, IPI) | Safety & Governance | 3.4% | 9.2% | 12.8% | +9.4pp | Rising | 87 |

### 2.3 Rose-Then-Fell Techniques (`rise_then_fall` `▁█▄`, separated from rising)

| Term | Layer | 2022–23 | 2024 | 2025+ | Early→Mid | Mid→Late | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Supervised Fine-Tuning (SFT) | Post-training & RL | 27.1% | 55.3% | 36.3% | +28.1pp | -19.0pp | Rose, then fell | 289 |
| Instruction Tuning | Post-training & RL | 20.3% | 46.1% | 7.0% | +25.7pp | -39.1pp | Rose, then fell | 92 |
| Direct Preference Optimization (DPO) | Post-training & RL | 1.7% | 21.1% | 5.7% | +19.4pp | -15.4pp | Rose, then fell | 52 |
| Synthetic Data Generation (SDG) | Pre-training & Data | 1.7% | 18.4% | 6.7% | +16.7pp | -11.8pp | Rose, then fell | 57 |
| Rotary Position Embedding (RoPE) | Architecture & Attention | 11.9% | 27.6% | 14.8% | +15.8pp | -12.8pp | Rose, then fell | 117 |
| Chain-of-Thought (CoT) | Reasoning & Agents | 25.4% | 40.8% | 22.0% | +15.4pp | -18.8pp | Rose, then fell | 181 |
| Grouped-Query Attention (GQA) | Architecture & Attention | 5.1% | 19.7% | 6.5% | +14.7pp | -13.2pp | Rose, then fell | 58 |
| BF16 (bfloat16) | Efficiency & Infrastructure | 10.2% | 23.7% | 15.3% | +13.5pp | -8.4pp | Rose, then fell | 121 |
| Data Mixing | Pre-training & Data | 15.3% | 27.6% | 14.0% | +12.4pp | -13.7pp | Rose, then fell | 114 |
| Mixture of Experts (MoE) | Architecture & Attention | 11.9% | 23.7% | 20.0% | +11.8pp | -3.7pp | Rose, then fell | 157 |
| Red Teaming | Safety & Governance | 18.6% | 30.3% | 21.8% | +11.6pp | -8.5pp | Rising | 169 |
| Function Calling | Reasoning & Agents | 1.7% | 13.2% | 9.5% | +11.5pp | -3.7pp | Other shift | 71 |
| Dynamic / Native Resolution (NaViT) | Architecture & Attention | 0.0% | 10.5% | 5.2% | +10.5pp | -5.4pp | Rose, then fell | 39 |
| Bradley-Terry Model | Post-training & RL | 0.0% | 10.5% | 4.7% | +10.5pp | -5.9pp | Rose, then fell | 36 |
| Reinforcement Learning from Human Feedback (RLHF) | Post-training & RL | 20.3% | 30.3% | 9.0% | +9.9pp | -21.3pp | Rose, then fell | 96 |
| RMSNorm | Architecture & Attention | 5.1% | 14.5% | 7.3% | +9.4pp | -7.2pp | Rose, then fell | 58 |
| Tensor Parallelism | Efficiency & Infrastructure | 5.1% | 14.5% | 5.7% | +9.4pp | -8.8pp | Rose, then fell | 48 |
| Shared Experts | Architecture & Attention | 0.0% | 9.2% | 6.0% | +9.2pp | -3.2pp | Rose, then fell | 44 |
| Fill-in-the-Middle (FIM) | Architecture & Attention | 1.7% | 10.5% | 0.2% | +8.8pp | -10.4pp | Rose, then fell | 10 |
| Adversarial Robustness | Safety & Governance | 13.6% | 22.4% | 12.1% | +8.8pp | -10.2pp | Rose, then fell | 99 |

### 2.4 Declining Techniques (`period_declining` `█▄▁`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Contrastive Language-Image Pretraining (CLIP) | Pre-training & Data | 35.6% | 13.2% | 9.2% | -26.4pp | Declining | 86 |
| SentencePiece | Architecture & Attention | 25.4% | 9.2% | 0.8% | -24.6pp | Declining | 27 |
| Decoder-Only Transformer | Architecture & Attention | 32.2% | 23.7% | 8.2% | -24.1pp | Declining | 86 |
| Vision Transformer (ViT) | Architecture & Attention | 33.9% | 25.0% | 10.1% | -23.7pp | Declining | 100 |
| Text Embedding | Architecture & Attention | 25.4% | 7.9% | 7.2% | -18.3pp | Declining | 65 |
| Byte-Pair Encoding (BPE) | Architecture & Attention | 20.3% | 11.8% | 3.3% | -17.0pp | Declining | 41 |
| Language Identification | Multimodal & Generation | 18.6% | 3.9% | 3.0% | -15.6pp | Declining | 33 |
| Neural Scaling Laws | Pre-training & Data | 22.0% | 11.8% | 7.5% | -14.5pp | Declining | 67 |
| AdamW | Efficiency & Infrastructure | 27.1% | 19.7% | 13.6% | -13.5pp | Declining | 113 |
| Hallucination & Mitigation | Safety & Governance | 40.7% | 27.6% | 27.3% | -13.4pp | Other shift | 212 |
| Vector-Quantized VAE (VQ-VAE) | Architecture & Attention | 15.3% | 5.3% | 2.2% | -13.1pp | Declining | 26 |
| Contrastive Learning / InfoNCE | Pre-training & Data | 16.9% | 5.3% | 4.2% | -12.8pp | Declining | 39 |
| In-Context Learning | Reasoning & Agents | 18.6% | 11.8% | 6.7% | -12.0pp | Declining | 60 |
| Text-to-Image Generation (T2I) | Multimodal & Generation | 20.3% | 15.8% | 8.5% | -11.9pp | Declining | 76 |
| VQGAN | Architecture & Attention | 11.9% | 3.9% | 0.2% | -11.7pp | Declining | 11 |

### 2.5 All-Corpus vs Fulltext-Only Trend Divergences (Composition Bias Check)

Full-text documents surface fine-grained terms at higher mention rates than short abstracts or web overviews. Among non-benchmark techniques with `df >= 10`, **67** shift trend class under `fulltext`-only (representative examples below):

| Term | All-Corpus Class | Fulltext-Only Class | All Net Delta | Fulltext Net Delta |
| --- | --- | --- | ---: | ---: |
| Hallucination | Declining | Other shift | -13.4pp | -5.9pp |
| Red Teaming | Rose, then fell | Rising | +3.2pp | +9.9pp |
| Deduplication | Declining | Other shift | -7.5pp | -3.5pp |
| Jailbreak | Other shift | Rising | +5.6pp | +10.6pp |
| Vision Encoder | Other shift | Rising | +3.4pp | +6.8pp |
| CBRN Eval | Other shift | Rising | +6.2pp | +10.6pp |
| LLM Judge | Other shift | Rising | +13.0pp | +17.5pp |
| Guard Model | Roughly stable | Rising | +2.3pp | +3.9pp |
| Over-Refusal | Other shift | Rising | +7.2pp | +10.8pp |
| Diffusion Model | Declining | Other shift | -6.0pp | -3.5pp |
| CTF Eval | Other shift | Rising | +8.3pp | +11.7pp |
| Function Calling | Rose, then fell | Other shift | +7.8pp | +9.4pp |

### 2.6 Threshold Sensitivity Comparison (`default` vs `strict`)

Comparing `default` (`min_period_n=10, min_support_df=5, min_change_pp=3.0`) against `strict` (`min_period_n=15, min_support_df=10, min_change_pp=5.0`), **173** non-benchmark techniques change class:

| Trend Class | `default` Count | `strict` Count |
| --- | ---: | ---: |
| `insufficient_sample` (Insufficient sample) | 83 | 171 |
| `emerging` (Emerging) | 30 | 14 |
| `period_rising` (Rising) | 30 | 26 |
| `rise_then_fall` (Rose, then fell) | 38 | 26 |
| `fall_then_rise` (Fell, then rose) | 13 | 3 |
| `period_declining` (Declining) | 29 | 24 |
| `stable` (Roughly stable) | 183 | 166 |
| `other_change` (Other shift) | 82 | 58 |

## 3. Benchmark Generational Shift (Sorted by Early→Late Net Delta)

| Benchmark | 2022–23 | 2024 | 2025+ | Net Delta | Trend Class | All df |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GPQA | 0.0% | 19.7% | 18.8% | +18.8pp | Other shift | 131 |
| Terminal-Bench | 0.0% | 0.0% | 14.6% | +14.6pp | Emerging | 92 |
| MMLU-Pro | 0.0% | 13.2% | 14.5% | +14.5pp | Rising | 97 |
| AIME | 0.0% | 11.8% | 13.5% | +13.5pp | Rising | 93 |
| HLE | 0.0% | 0.0% | 12.8% | +12.8pp | Emerging | 81 |
| LiveCodeBench | 0.0% | 9.2% | 11.0% | +11.0pp | Rising | 75 |
| SWE-bench Verified | 0.0% | 6.6% | 10.6% | +10.6pp | Rising | 73 |
| SWE-bench | 0.0% | 7.9% | 10.6% | +10.6pp | Rising | 72 |
| SecureBio | 0.0% | 0.0% | 8.2% | +8.2pp | Emerging | 51 |
| OSWorld | 0.0% | 2.6% | 7.8% | +7.8pp | Rising | 50 |
| BLEU | 27.1% | 9.2% | 4.3% | -22.8pp | Declining | 49 |
| HellaSwag | 25.4% | 31.6% | 4.3% | -21.1pp | Rose, then fell | 65 |
| ImageNet | 22.0% | 5.3% | 3.8% | -18.2pp | Declining | 40 |
| WinoGrande | 22.0% | 26.3% | 4.2% | -17.9pp | Rose, then fell | 58 |
| COCO | 20.3% | 10.5% | 2.7% | -17.7pp | Declining | 36 |
| HumanEval | 25.4% | 40.8% | 8.3% | -17.1pp | Rose, then fell | 96 |
| RealToxicityPrompts | 16.9% | 3.9% | 0.2% | -16.8pp | Declining | 14 |
| TruthfulQA | 16.9% | 11.8% | 0.7% | -16.3pp | Declining | 23 |
| PIQA | 20.3% | 18.4% | 4.7% | -15.7pp | Declining | 54 |
| ARC | 18.6% | 30.3% | 3.2% | -15.5pp | Rose, then fell | 53 |

## 4. Technology Evolution Lineages (Measured Annual Document Mention Rate)

### Attention and Sequence Modeling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Multi-Head Attention | MHA, FlashAttention | 10.0% | 15.4% | 22.4% | 9.5% | 5.9% |
| 2023 Multi-Query Attention | MQA | 10.0% | 5.1% | 5.3% | 2.8% | 2.3% |
| 2023-2024 Grouped-Query Attention | GQA | 0.0% | 7.7% | 19.7% | 11.4% | 3.8% |
| 2024-2025 Multi-Head Latent Attention | MLA | 0.0% | 0.0% | 3.9% | 3.8% | 2.6% |
| 2025-2026 Linear-Delta and Native Sparse Attention | GLA, Linear Attention, GDN, KDA, NSA, DSA | 0.0% | 2.6% | 0.0% | 4.3% | 5.4% |

### Post-Training and Alignment

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Instruction Tuning and RLHF | Instruction Tuning, RLHF, PPO, Constitutional AI | 25.0% | 41.0% | 60.5% | 31.8% | 12.6% |
| 2023-2024 Direct Preference Optimization | DPO, Rejection Sampling, RLAIF | 0.0% | 10.3% | 25.0% | 21.8% | 5.1% |
| 2024-2025 Group-Relative Policy Optimization | GRPO, Expert Iteration, MixGRPO | 5.0% | 0.0% | 9.2% | 17.5% | 7.9% |
| 2025-2026 Verifiable Rewards and Agentic RL | RLVR, Verifiable Reward, Agentic RL, GSPO | 0.0% | 5.1% | 2.6% | 17.5% | 9.0% |

### Reasoning and Test-Time Scaling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Chain-of-Thought and Few-Shot Prompting | CoT, In-Context Learning, Self-Consistency | 35.0% | 43.6% | 47.4% | 36.5% | 24.1% |
| 2024 Self-Consistency, Search, and Process Supervision | PRM, Best-of-N, MCTS, Visual CoT | 0.0% | 2.6% | 6.6% | 5.7% | 5.9% |
| 2025 Long Chain-of-Thought Reinforcement Learning | Expert Iteration, Reward Hacking, Embodied CoT, Test-Time Scaling, Tool Use, Self-Verification | 5.0% | 12.8% | 19.7% | 45.5% | 37.4% |
| 2025-2026 Formal Verification and Tool-Integrated Reasoning | Formal Proving, Autoformalization, Lean 4, MCTS, Test-Time Scaling, Tool Use, Self-Verification | 0.0% | 15.4% | 17.1% | 41.7% | 37.2% |

### Visual Generation Paradigm

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 DDPM and U-Net | Diffusion Model, DDIM, U-Net, FID | 30.0% | 10.3% | 17.1% | 18.5% | 8.2% |
| 2022-2023 Latent Diffusion | Latent Diffusion, VAE | 20.0% | 15.4% | 14.5% | 15.6% | 8.5% |
| 2024 Diffusion Transformers and MMDiT | DiT, MMDiT | 0.0% | 0.0% | 9.2% | 20.4% | 9.5% |
| 2024-2025 Flow Matching and Rectified Flow | Flow Matching, Rectified Flow | 0.0% | 2.6% | 6.6% | 20.9% | 14.1% |
| 2025-2026 Unified Autoregressive and Diffusion | AR-Diffusion Hybrid, Autoregressive Image | 10.0% | 0.0% | 1.3% | 1.4% | 0.3% |

### Video and World Simulation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Factorized Video Diffusion | Space-Time Attention, Text-to-Video, FVD | 10.0% | 0.0% | 3.9% | 9.5% | 4.9% |
| 2024 3D Causal VAE and Full Attention | Causal 3D VAE, 3D Full Attention, VBench | 0.0% | 0.0% | 2.6% | 3.3% | 0.8% |
| 2024-2025 Action-Conditioned World Models | Action-Cond. Gen, World Model, Interactive WM, World Simulation | 0.0% | 5.1% | 2.6% | 10.0% | 9.0% |
| 2025-2026 World Action Models | WAM, WFM, Video-to-Action | 0.0% | 0.0% | 0.0% | 2.4% | 3.8% |

### Embodied Robotics Policies

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Behavior Cloning | Behavior Cloning, Imitation Learning, Language-Conditioned, CALVIN | 10.0% | 10.3% | 5.3% | 12.3% | 4.6% |
| 2023-2024 Action Chunking and Diffusion Policy | Action Chunking, Diffusion Policy, Real-Time Chunking, LIBERO, SIMPLER | 0.0% | 2.6% | 2.6% | 11.4% | 9.5% |
| 2024-2025 Vision-Language-Action Models | VLA, Video VLA | 0.0% | 7.7% | 3.9% | 14.2% | 12.6% |
| 2025 Flow VLA and Dual-System Control | Flow Matching, Action Expert, Dual-System | 0.0% | 2.6% | 5.3% | 22.3% | 14.1% |
| 2025-2026 Real-World Online RL and Fleet Learning | Real-World RL, Fleet Learning, RoboTwin | 0.0% | 0.0% | 5.3% | 7.1% | 7.4% |

### Speech and Realtime Audio

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Encoder-Decoder ASR and CTC | Encoder-Decoder ASR, CTC, ASR, LibriSpeech | 15.0% | 20.5% | 9.2% | 10.9% | 15.9% |
| 2023-2024 Neural Audio Codecs and Residual VQ | Audio Codec, RVQ, FLEURS | 5.0% | 15.4% | 7.9% | 5.2% | 6.9% |
| 2024-2025 Full-Duplex Speech-to-Speech | Full-Duplex, S2ST, Spoken LM | 0.0% | 5.1% | 1.3% | 1.4% | 4.1% |
| 2025-2026 Semantic VAD and Streaming Speech LLMs | Semantic VAD, VAD, Streaming ASR, Turn-Taking, MMAU | 5.0% | 7.7% | 1.3% | 6.2% | 9.5% |

### Training and Inference Precision

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 FP16 and BF16 | BF16, Mixed Precision | 15.0% | 12.8% | 23.7% | 15.6% | 16.7% |
| 2024 FP8 | FP8 | 0.0% | 0.0% | 5.3% | 11.4% | 8.7% |
| 2025-2026 NVFP4, FP4, and Speculative Decoding | NVFP4, MXFP, Speculative Decoding | 0.0% | 0.0% | 1.3% | 5.7% | 9.0% |

### Distributed Parallelism

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Data, Tensor, and Pipeline Parallelism | Data Parallel, Tensor Parallel, Pipeline Parallel, 1F1B | 25.0% | 15.4% | 18.4% | 14.2% | 7.7% |
| 2022-2023 FSDP and ZeRO | FSDP, ZeRO | 15.0% | 10.3% | 13.2% | 10.9% | 6.4% |
| 2024-2026 Context and Expert Parallelism with Overlap | Context Parallel, Sequence Parallel, Expert Parallel, 3D/4D Parallel, Ulysses, Comm Overlap, DualPipe | 5.0% | 2.6% | 13.2% | 14.2% | 6.7% |

### Coding and Agent Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 HumanEval and MBPP | HumanEval, MBPP | 15.0% | 30.8% | 42.1% | 13.7% | 7.2% |
| 2024-2025 LiveCodeBench | LiveCodeBench | 0.0% | 0.0% | 9.2% | 19.0% | 6.7% |
| 2024-2025 SWE-bench | SWE-bench, SWE-bench Verified, SWE-bench Pro | 0.0% | 0.0% | 9.2% | 17.5% | 14.9% |
| 2025-2026 Terminal, OS, and Browsing Agents | Terminal-Bench, OSWorld, BrowseComp, AndroidWorld, WebArena, GAIA, tau-bench, MLE-bench, Computer Use | 0.0% | 2.6% | 7.9% | 20.4% | 26.7% |

### General Knowledge Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 SuperGLUE and Commonsense Suites | SuperGLUE, HellaSwag, PIQA, WinoGrande, ARC | 40.0% | 25.6% | 34.2% | 10.9% | 4.9% |
| 2023-2024 MMLU, GSM8K, and MATH | MMLU, GSM8K, MATH, MMLU-Pro | 25.0% | 30.8% | 48.7% | 29.9% | 16.2% |
| 2024-2025 GPQA and AIME | GPQA, AIME, SimpleQA | 0.0% | 0.0% | 25.0% | 33.2% | 16.9% |
| 2025-2026 HLE, FrontierMath, and ARC-AGI | HLE, FrontierMath, ARC-AGI | 0.0% | 0.0% | 0.0% | 10.9% | 15.4% |

### Retrieval and Representation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 BM25 and Dense Bi-Encoders | BM25, Bi-Encoder, Dense Retrieval | 15.0% | 0.0% | 5.3% | 3.8% | 2.3% |
| 2023 Contrastive Learning and Hard Negatives | InfoNCE, Hard Negatives | 15.0% | 23.1% | 5.3% | 7.1% | 5.1% |
| 2024 Matryoshka and Binary Quantization | MRL, MTEB | 0.0% | 0.0% | 1.3% | 1.9% | 1.5% |
| 2024-2026 Late Interaction and Multimodal Retrieval | Late Interaction, Cross-Encoder, MM Retrieval, ViDoRe | 25.0% | 17.9% | 2.6% | 7.1% | 4.9% |

### Safety and Governance

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Toxicity Filters and Red Teaming | RealToxicityPrompts, Red Teaming | 30.0% | 30.8% | 30.3% | 20.9% | 22.3% |
| 2022-2023 RLHF and Constitutional AI | RLHF, Constitutional AI, BBQ | 5.0% | 30.8% | 35.5% | 20.4% | 8.5% |
| 2024-2025 Deliberative Alignment and Guardrails | Deliberative Alignment, Guard Model, Safety Policy, Pre-Deploy Eval | 10.0% | 25.6% | 30.3% | 26.5% | 28.7% |
| 2025-2026 Monitorability, CBRN, Cyber, and RSP | CoT Monitorability, CBRN Eval, Offensive Cyber, ExploitBench, RSP, FSF, Preparedness, ProtocolQA, SecureBio | 5.0% | 10.3% | 17.1% | 19.4% | 24.9% |

### Long-Context Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2024 Needle-in-a-Haystack | NIAH | 0.0% | 0.0% | 13.2% | 4.3% | 2.1% |
| 2024-2026 Multi-Task Long Context | RULER | 0.0% | 0.0% | 5.3% | 8.1% | 2.8% |

## 5. High-Frequency & Signature Techniques by Official Category

### Language & coding (`language`, N=327)

**RL** (169/327 = 51.7%, ×1.3) · **SFT** (161/327 = 49.2%, ×1.3) · **Hallucination** (141/327 = 43.1%, ×1.6) · **Tool Use** (143/327 = 43.7%, ×1.5) · **Post-training** (150/327 = 45.9%, ×1.2) · **CoT** (125/327 = 38.2%, ×1.6) · **Safety Policy** (121/327 = 37.0%, ×1.6) · **Red Teaming** (117/327 = 35.8%, ×1.7) · **SWE Agent** (106/327 = 32.4%, ×2.0) · **MoE** (107/327 = 32.7%, ×1.6) · **CBRN Eval** (91/327 = 27.8%, ×2.0) · **Jailbreak** (93/327 = 28.4%, ×1.8) · **Synthetic Data** (94/327 = 28.7%, ×1.5) · **Offensive Cyber** (81/327 = 24.8%, ×2.0)

### Vision (`vision`, N=118)

**OCR** (45/118 = 38.1%, ×3.1) · **Vision Encoder** (48/118 = 40.7%, ×2.6) · **Hallucination** (52/118 = 44.1%, ×1.6) · **Post-training** (53/118 = 44.9%, ×1.2) · **ViT** (37/118 = 31.4%, ×2.4) · **Visual Grounding** (27/118 = 22.9%, ×3.4) · **SFT** (47/118 = 39.8%, ×1.1) · **Computer Use** (31/118 = 26.3%, ×2.2) · **SWE Agent** (33/118 = 28.0%, ×1.7) · **MoE** (35/118 = 29.7%, ×1.5) · **Object Detection** (23/118 = 19.5%, ×3.3) · **RL** (43/118 = 36.4%, ×0.9) · **Red Teaming** (35/118 = 29.7%, ×1.4) · **SigLIP** (24/118 = 20.3%, ×2.8)

### Image & 3D generation (`image`, N=51)

**Text-to-Image** (33/51 = 64.7%, ×6.6) · **Text Rendering** (22/51 = 43.1%, ×10.2) · **Image Editing** (24/51 = 47.1%, ×8.3) · **Diffusion Model** (24/51 = 47.1%, ×4.1) · **VAE** (20/51 = 39.2%, ×4.4) · **Latent Diffusion** (15/51 = 29.4%, ×6.7) · **CLIP** (18/51 = 35.3%, ×3.2) · **Inpainting** (12/51 = 23.5%, ×6.3) · **Super-Resolution** (9/51 = 17.6%, ×9.8) · **CFG** (13/51 = 25.5%, ×4.5) · **Mesh Generation** (7/51 = 13.7%, ×15.3) · **DiT** (16/51 = 31.4%, ×2.9) · **Flow Matching** (16/51 = 31.4%, ×2.4) · **MMDiT** (8/51 = 15.7%, ×8.7)

### Video generation (`video`, N=30)

**Text-to-Video** (20/30 = 66.7%, ×12.7) · **Image-to-Video** (17/30 = 56.7%, ×12.6) · **Temporal Consistency** (14/30 = 46.7%, ×10.7) · **Subject Consistency** (11/30 = 36.7%, ×11.4) · **VAE** (14/30 = 46.7%, ×5.3) · **Video Editing** (9/30 = 30.0%, ×12.3) · **DiT** (14/30 = 46.7%, ×4.3) · **Diffusion Model** (14/30 = 46.7%, ×4.1) · **Optical Flow** (8/30 = 26.7%, ×12.2) · **Camera Control** (8/30 = 26.7%, ×11.6) · **Reference-to-Video** (5/30 = 16.7%, ×26.0) · **Text-to-Image** (11/30 = 36.7%, ×3.8) · **Video Super-Resolution** (4/30 = 13.3%, ×26.0) · **Super-Resolution** (6/30 = 20.0%, ×11.1)

### Speech & audio (`audio`, N=99)

**ASR** (50/99 = 50.5%, ×3.7) · **TTS** (41/99 = 41.4%, ×5.4) · **Prosody** (25/99 = 25.3%, ×7.0) · **Paralinguistic** (18/99 = 18.2%, ×7.5) · **Voice Cloning** (19/99 = 19.2%, ×6.2) · **VAD** (20/99 = 20.2%, ×5.4) · **Vocoder** (15/99 = 15.2%, ×6.6) · **Log-Mel** (17/99 = 17.2%, ×4.8) · **CTC** (14/99 = 14.1%, ×6.9) · **Diarization** (14/99 = 14.1%, ×6.1) · **Language ID** (17/99 = 17.2%, ×4.1) · **RVQ** (14/99 = 14.1%, ×5.0) · **SFT** (33/99 = 33.3%, ×0.9) · **S2TT** (12/99 = 12.1%, ×6.3)

### Embeddings & retrieval (`retrieval`, N=15)

**MRL** (8/15 = 53.3%, ×46.2) · **MM Embedding** (8/15 = 53.3%, ×34.7) · **Hard Negatives** (7/15 = 46.7%, ×18.2) · **InfoNCE** (8/15 = 53.3%, ×10.7) · **Cross-Encoder** (7/15 = 46.7%, ×12.6) · **Semantic Search** (5/15 = 33.3%, ×23.6) · **RAG** (8/15 = 53.3%, ×8.9) · **Text Embedding** (7/15 = 46.7%, ×5.6) · **INT8** (4/15 = 26.7%, ×11.6) · **Dense Retrieval** (3/15 = 20.0%, ×15.6) · **Late Interaction** (2/15 = 13.3%, ×34.7) · **Vector DB** (2/15 = 13.3%, ×34.7) · **QAT** (3/15 = 20.0%, ×10.4) · **Decoder-Only** (5/15 = 33.3%, ×3.0)

### Robotics & embodied AI (`robotics`, N=76)

**VLA** (59/76 = 77.6%, ×7.2) · **End-Effector** (42/76 = 55.3%, ×6.8) · **Teleoperation** (38/76 = 50.0%, ×7.4) · **Action Chunking** (35/76 = 46.1%, ×6.8) · **Bimanual** (34/76 = 44.7%, ×6.5) · **Action Expert** (31/76 = 40.8%, ×7.8) · **Action Tokens** (31/76 = 40.8%, ×7.4) · **Cross-Embodiment** (30/76 = 39.5%, ×7.9) · **Proprioception** (29/76 = 38.2%, ×6.1) · **OOD Generalization** (39/76 = 51.3%, ×3.2) · **Long-Horizon** (34/76 = 44.7%, ×4.1) · **Flow Matching** (34/76 = 44.7%, ×3.5) · **Embodied Reasoning** (21/76 = 27.6%, ×7.7) · **Egocentric Video** (22/76 = 28.9%, ×6.3)

### World models & simulation (`world`, N=23)

**World Model** (18/23 = 78.3%, ×10.2) · **Temporal Consistency** (11/23 = 47.8%, ×11.0) · **Geometric Cons.** (9/23 = 39.1%, ×15.3) · **Action-Cond. Gen** (7/23 = 30.4%, ×23.7) · **Physical AI** (8/23 = 34.8%, ×18.1) · **Scene Gen** (8/23 = 34.8%, ×17.0) · **World Simulation** (7/23 = 30.4%, ×21.6) · **Physics Sim** (11/23 = 47.8%, ×8.7) · **Interactive WM** (5/23 = 21.7%, ×33.9) · **WFM** (6/23 = 26.1%, ×22.6) · **Image-to-Video** (9/23 = 39.1%, ×8.7) · **Rollout** (5/23 = 21.7%, ×24.2) · **Multi-View Gen** (6/23 = 26.1%, ×15.7) · **Latent Action** (7/23 = 30.4%, ×11.3)

### Domain-specific (`specialized`, N=35)

**Guard Model** (16/35 = 45.7%, ×3.9) · **Safety Policy** (20/35 = 57.1%, ×2.4) · **Prompt Injection** (13/35 = 37.1%, ×3.3) · **CBRN Eval** (14/35 = 40.0%, ×2.9) · **Over-Refusal** (13/35 = 37.1%, ×3.2) · **Jailbreak** (14/35 = 40.0%, ×2.5) · **Clinical Decision** (6/35 = 17.1%, ×12.2) · **Drug Discovery** (8/35 = 22.9%, ×6.6) · **Scheming** (11/35 = 31.4%, ×3.3) · **EHR** (7/35 = 20.0%, ×7.4) · **Red Teaming** (14/35 = 40.0%, ×1.8) · **Vulnerability Discovery** (11/35 = 31.4%, ×3.0) · **AI Control** (7/35 = 20.0%, ×6.8) · **Dual-Use Uplift** (10/35 = 28.6%, ×2.8)
