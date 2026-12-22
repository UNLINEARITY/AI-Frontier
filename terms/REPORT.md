# AI Frontier Technical Terminology & Era Evolution Report

[中文](REPORT_CN.md) · Frontend Contract: [README.md](README.md) · Data Version: `3ccb1e30e932` (schema v2)

> Statistical unit: **726 deduplicated valid documents** (557 full text / 14 PDF abstract or excerpt / 155 official web overview; 11 valid zero-hit documents kept in denominator; 0 empty/placeholder stubs excluded). Curated glossary: **574 canonical terms** (572 matched, 104,398 total mentions).
> Metric caveat: Every rate in this report is a **document mention rate** (`rate = df / N`) measuring textual coverage inside the analysed corpus — never real-world adoption, usage, invention date, market share, or model performance.

## 1. Corpus Audit, Strict Date Policy & Sample Composition

- **Deduplication**: Merged `abstracts/index.json` (687) and `reader-content/index.json` (558): collapsed 3 multi-revision arXiv groups and 2 identical-body web pairs, added 41 archive full-text reports without Pages summary cards, and excluded 0 empty/placeholder stubs → **726** statistical documents.
- **Strict report publication dates**: Taken only from `catalog.csv` / `sources.json` (never model release dates, file versions, or retrieval dates). Year known: 700, unknown: 26; half-year known: 700, unknown: 26; span `2022-01-20` to `2026-12-21` (Latest half-year (2026-H2) covers published dates up to 2026-12-21; never backfilled with future dates.). Undated documents remain in overall `N` and are excluded from time buckets.
- **Category mapping**: Evidence-backed only from `model-coverage.json` and `model-history.json`; **138** uncategorized documents stay in overall `N` without heuristic guessing.
- **Language support**: English prose/tables/captions are matched via word-bounded Unicode token trie; Chinese prose is matched only via explicit curated aliases_zh (display translations are never used as aliases). Other languages are not aliased.

### Period Sample Composition (Fulltext vs Non-Fulltext)

| Era | Years | All N | Fulltext N | PDF Excerpt N | Web Overview N | Fulltext Share |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `early` (2022–2023) | 2022–2023 | 59 | 56 | 0 | 3 | 94.9% |
| `mid` (2024) | 2024–2024 | 76 | 64 | 0 | 12 | 84.2% |
| `late` (2025+) | 2025+ | 565 | 432 | 14 | 119 | 76.5% |

## 2. Three-Period Trend Classification & Stratified Comparison

Thresholds (`default`): `N >= 10` per era, total dated `df >= 5`, early and mid both `< 2%` with a late jump classified as `emerging` (`▁▁█`), effective step/net shift `>= 3.0pp` (exact rational comparison, inclusive). Priority: `missing_period` → `insufficient_sample` → `emerging` → `rise_then_fall` → `fall_then_rise` → `period_rising` → `period_declining` → `stable` → `other_change`. Zero early baselines are flagged independently without infinite multipliers.

### 2.1 Emerging Techniques (`emerging` `▁▁█`, <2% in early & mid, breakout in 2025+)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Reasoning Effort | Reasoning & Agents | 0.0% | 0.0% | 17.2% | +17.2pp | Emerging | 102 |
| Bimanual Manipulation | Embodied & World Models | 0.0% | 1.3% | 9.2% | +9.2pp | Emerging | 53 |
| Model Context Protocol (MCP) | Reasoning & Agents | 0.0% | 0.0% | 8.3% | +8.3pp | Emerging | 50 |
| Long-Horizon Agent | Reasoning & Agents | 0.0% | 0.0% | 8.1% | +8.1pp | Emerging | 46 |
| Frontier Safety Framework (FSF) | Safety & Governance | 0.0% | 0.0% | 8.0% | +8.0pp | Emerging | 47 |
| Agent Harness | Reasoning & Agents | 0.0% | 0.0% | 7.3% | +7.3pp | Emerging | 43 |
| Action Expert | Architecture & Attention | 0.0% | 1.3% | 7.1% | +7.1pp | Emerging | 41 |
| Multi-Token Prediction (MTP) | Efficiency & Infrastructure | 0.0% | 1.3% | 6.7% | +6.7pp | Emerging | 39 |
| Sabotage Evaluation | Safety & Governance | 1.7% | 0.0% | 8.3% | +6.6pp | Emerging | 50 |
| Context Engineering | Reasoning & Agents | 0.0% | 0.0% | 6.5% | +6.5pp | Emerging | 39 |
| Sycophancy | Safety & Governance | 0.0% | 0.0% | 6.4% | +6.4pp | Emerging | 37 |
| Speculative Decoding | Efficiency & Infrastructure | 0.0% | 1.3% | 6.0% | +6.0pp | Emerging | 35 |
| Cold-Start Fine-Tuning | Post-training & RL | 0.0% | 0.0% | 5.5% | +5.5pp | Emerging | 31 |
| Physics Simulation / Physics Engine | Embodied & World Models | 1.7% | 1.3% | 7.1% | +5.4pp | Emerging | 42 |
| Loss of Control | Safety & Governance | 0.0% | 1.3% | 5.3% | +5.3pp | Emerging | 32 |
| Sandbagging (Capability Suppression) | Safety & Governance | 0.0% | 0.0% | 5.3% | +5.3pp | Emerging | 31 |
| Protein Design & Engineering | Reasoning & Agents | 1.7% | 0.0% | 6.7% | +5.0pp | Emerging | 40 |
| Deep Research | Reasoning & Agents | 0.0% | 0.0% | 5.0% | +5.0pp | Emerging | 28 |
| Reinforcement Learning with Verifiable Rewards (RLVR) | Post-training & RL | 0.0% | 0.0% | 4.4% | +4.4pp | Emerging | 25 |
| Failure Recovery | Safety & Governance | 0.0% | 0.0% | 4.1% | +4.1pp | Emerging | 23 |

### 2.2 Rising Techniques (`period_rising` `▁▄█`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Post-training | Post-training & RL | 8.5% | 28.9% | 43.4% | +34.9pp | Rising | 278 |
| Tool Use | Reasoning & Agents | 8.5% | 13.2% | 33.3% | +24.8pp | Rising | 214 |
| Software Engineering Agent | Reasoning & Agents | 0.0% | 3.9% | 20.2% | +20.2pp | Rising | 121 |
| Reinforcement Learning (RL) | Post-training & RL | 25.4% | 26.3% | 44.8% | +19.4pp | Rising | 295 |
| Flow Matching | Multimodal & Generation | 1.7% | 5.3% | 16.3% | +14.6pp | Rising | 97 |
| Test-Time Compute Scaling | Reasoning & Agents | 0.0% | 5.3% | 13.8% | +13.8pp | Rising | 84 |
| Computer Use | Reasoning & Agents | 1.7% | 5.3% | 15.0% | +13.3pp | Rising | 93 |
| LLM-as-a-Judge | Post-training & RL | 0.0% | 13.2% | 13.3% | +13.3pp | Rising | 87 |
| Diffusion Transformer (DiT) | Architecture & Attention | 0.0% | 9.2% | 13.3% | +13.3pp | Rising | 82 |
| Sandbox Execution | Reasoning & Agents | 3.4% | 7.9% | 15.4% | +12.0pp | Rising | 97 |
| Vulnerability Discovery & Remediation | Safety & Governance | 1.7% | 3.9% | 13.1% | +11.4pp | Rising | 81 |
| Group Relative Policy Optimization (GRPO) | Post-training & RL | 0.0% | 9.2% | 11.3% | +11.3pp | Rising | 72 |
| Code Execution Feedback | Reasoning & Agents | 3.4% | 9.2% | 14.7% | +11.3pp | Rising | 93 |
| Offensive Cyber Evaluation | Safety & Governance | 3.4% | 7.9% | 14.5% | +11.1pp | Rising | 93 |
| Reward Hacking | Safety & Governance | 1.7% | 7.9% | 12.7% | +11.0pp | Rising | 82 |
| Dual-Use Capability Uplift | Safety & Governance | 1.7% | 2.6% | 12.7% | +11.0pp | Rising | 77 |
| Multi-Agent Orchestration | Reasoning & Agents | 0.0% | 3.9% | 10.8% | +10.8pp | Rising | 65 |
| vLLM | Efficiency & Infrastructure | 0.0% | 3.9% | 10.3% | +10.3pp | Rising | 63 |
| FP8 | Efficiency & Infrastructure | 0.0% | 5.3% | 10.3% | +10.3pp | Rising | 62 |
| Prompt Injection (incl. Indirect, IPI) | Safety & Governance | 3.4% | 9.2% | 13.3% | +9.9pp | Rising | 85 |

### 2.3 Rose-Then-Fell Techniques (`rise_then_fall` `▁█▄`, separated from rising)

| Term | Layer | 2022–23 | 2024 | 2025+ | Early→Mid | Mid→Late | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Supervised Fine-Tuning (SFT) | Post-training & RL | 27.1% | 55.3% | 37.5% | +28.1pp | -17.7pp | Rose, then fell | 276 |
| Instruction Tuning | Post-training & RL | 20.3% | 46.1% | 7.4% | +25.7pp | -38.6pp | Rose, then fell | 91 |
| Direct Preference Optimization (DPO) | Post-training & RL | 1.7% | 21.1% | 6.0% | +19.4pp | -15.0pp | Rose, then fell | 51 |
| Synthetic Data Generation (SDG) | Pre-training & Data | 1.7% | 18.4% | 6.9% | +16.7pp | -11.5pp | Rose, then fell | 55 |
| Rotary Position Embedding (RoPE) | Architecture & Attention | 11.9% | 27.6% | 15.8% | +15.8pp | -11.9pp | Rose, then fell | 117 |
| Chain-of-Thought (CoT) | Reasoning & Agents | 25.4% | 40.8% | 23.0% | +15.4pp | -17.8pp | Rose, then fell | 179 |
| Grouped-Query Attention (GQA) | Architecture & Attention | 5.1% | 19.7% | 6.9% | +14.7pp | -12.8pp | Rose, then fell | 57 |
| BF16 (bfloat16) | Efficiency & Infrastructure | 10.2% | 23.7% | 15.6% | +13.5pp | -8.1pp | Rose, then fell | 113 |
| Data Mixing | Pre-training & Data | 15.3% | 27.6% | 14.9% | +12.4pp | -12.8pp | Rose, then fell | 114 |
| Red Teaming | Safety & Governance | 18.6% | 30.3% | 21.9% | +11.6pp | -8.3pp | Rising | 162 |
| Function Calling | Reasoning & Agents | 1.7% | 13.2% | 9.7% | +11.5pp | -3.4pp | Other shift | 69 |
| Dynamic / Native Resolution (NaViT) | Architecture & Attention | 0.0% | 10.5% | 5.5% | +10.5pp | -5.0pp | Rose, then fell | 39 |
| Bradley-Terry Model | Post-training & RL | 0.0% | 10.5% | 5.0% | +10.5pp | -5.6pp | Rose, then fell | 36 |
| Reinforcement Learning from Human Feedback (RLHF) | Post-training & RL | 20.3% | 30.3% | 9.4% | +9.9pp | -20.9pp | Rose, then fell | 89 |
| RMSNorm | Architecture & Attention | 5.1% | 14.5% | 7.8% | +9.4pp | -6.7pp | Rose, then fell | 58 |
| Tensor Parallelism | Efficiency & Infrastructure | 5.1% | 14.5% | 6.0% | +9.4pp | -8.5pp | Rose, then fell | 48 |
| Fill-in-the-Middle (FIM) | Architecture & Attention | 1.7% | 10.5% | 0.2% | +8.8pp | -10.3pp | Rose, then fell | 10 |
| Adversarial Robustness | Safety & Governance | 13.6% | 22.4% | 12.4% | +8.8pp | -10.0pp | Rose, then fell | 96 |
| Rejection Sampling | Post-training & RL | 3.4% | 11.8% | 6.0% | +8.5pp | -5.8pp | Rose, then fell | 46 |
| YaRN | Architecture & Attention | 0.0% | 7.9% | 2.3% | +7.9pp | -5.6pp | Rose, then fell | 19 |

### 2.4 Declining Techniques (`period_declining` `█▄▁`, sorted by net change)

| Term | Layer | 2022–23 | 2024 | 2025+ | Net Delta | Fulltext Class | All df |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| Contrastive Language-Image Pretraining (CLIP) | Pre-training & Data | 35.6% | 13.2% | 9.6% | -26.0pp | Declining | 85 |
| SentencePiece | Architecture & Attention | 25.4% | 9.2% | 0.7% | -24.7pp | Declining | 26 |
| Decoder-Only Transformer | Architecture & Attention | 32.2% | 23.7% | 8.5% | -23.7pp | Declining | 85 |
| Vision Transformer (ViT) | Architecture & Attention | 33.9% | 25.0% | 10.8% | -23.1pp | Declining | 100 |
| Text Embedding | Architecture & Attention | 25.4% | 7.9% | 7.6% | -17.8pp | Declining | 65 |
| Byte-Pair Encoding (BPE) | Architecture & Attention | 20.3% | 11.8% | 3.4% | -17.0pp | Declining | 40 |
| Language Identification | Multimodal & Generation | 18.6% | 3.9% | 3.2% | -15.5pp | Declining | 32 |
| Neural Scaling Laws | Pre-training & Data | 22.0% | 11.8% | 8.0% | -14.1pp | Declining | 67 |
| Vector-Quantized VAE (VQ-VAE) | Architecture & Attention | 15.3% | 5.3% | 2.3% | -13.0pp | Declining | 26 |
| AdamW | Efficiency & Infrastructure | 27.1% | 19.7% | 14.5% | -12.6pp | Declining | 113 |
| Contrastive Learning / InfoNCE | Pre-training & Data | 16.9% | 5.3% | 4.4% | -12.5pp | Declining | 39 |
| In-Context Learning | Reasoning & Agents | 18.6% | 11.8% | 6.9% | -11.7pp | Declining | 59 |
| VQGAN | Architecture & Attention | 11.9% | 3.9% | 0.2% | -11.7pp | Declining | 11 |
| Text-to-Image Generation (T2I) | Multimodal & Generation | 20.3% | 15.8% | 9.0% | -11.3pp | Declining | 76 |
| Layer Normalization (LayerNorm) | Architecture & Attention | 18.6% | 13.2% | 7.4% | -11.2pp | Declining | 63 |

### 2.5 All-Corpus vs Fulltext-Only Trend Divergences (Composition Bias Check)

Full-text documents surface fine-grained terms at higher mention rates than short abstracts or web overviews. Among non-benchmark techniques with `df >= 10`, **62** shift trend class under `fulltext`-only (representative examples below):

| Term | All-Corpus Class | Fulltext-Only Class | All Net Delta | Fulltext Net Delta |
| --- | --- | --- | ---: | ---: |
| Safety Policy | Other shift | Rising | +11.4pp | +17.6pp |
| Red Teaming | Rose, then fell | Rising | +3.3pp | +9.0pp |
| MoE | Other shift | Rose, then fell | +9.0pp | +9.7pp |
| Vision Encoder | Other shift | Rising | +4.3pp | +7.5pp |
| CBRN Eval | Other shift | Rising | +6.4pp | +9.8pp |
| Guard Model | Roughly stable | Rising | +2.4pp | +3.4pp |
| Diffusion Model | Declining | Other shift | -5.6pp | -3.5pp |
| CTF Eval | Other shift | Rising | +8.6pp | +11.6pp |
| Function Calling | Rose, then fell | Other shift | +8.0pp | +9.6pp |
| Quality Filtering | Roughly stable | Other shift | +0.9pp | +3.3pp |
| SigLIP | Other shift | Rising | +6.4pp | +8.6pp |
| Data Parallel | Other shift | Rose, then fell | -5.3pp | -3.9pp |

### 2.6 Threshold Sensitivity Comparison (`default` vs `strict`)

Comparing `default` (`min_period_n=10, min_support_df=5, min_change_pp=3.0`) against `strict` (`min_period_n=15, min_support_df=10, min_change_pp=5.0`), **172** non-benchmark techniques change class:

| Trend Class | `default` Count | `strict` Count |
| --- | ---: | ---: |
| `insufficient_sample` (Insufficient sample) | 85 | 171 |
| `emerging` (Emerging) | 34 | 15 |
| `period_rising` (Rising) | 31 | 27 |
| `rise_then_fall` (Rose, then fell) | 36 | 26 |
| `fall_then_rise` (Fell, then rose) | 15 | 4 |
| `period_declining` (Declining) | 28 | 21 |
| `stable` (Roughly stable) | 177 | 166 |
| `other_change` (Other shift) | 82 | 58 |

## 3. Benchmark Generational Shift (Sorted by Early→Late Net Delta)

| Benchmark | 2022–23 | 2024 | 2025+ | Net Delta | Trend Class | All df |
| --- | ---: | ---: | ---: | ---: | --- | ---: |
| GPQA | 0.0% | 19.7% | 19.1% | +19.1pp | Other shift | 126 |
| MMLU-Pro | 0.0% | 13.2% | 15.0% | +15.0pp | Rising | 95 |
| Terminal-Bench | 0.0% | 0.0% | 15.0% | +15.0pp | Emerging | 87 |
| AIME | 0.0% | 11.8% | 14.2% | +14.2pp | Rising | 92 |
| HLE | 0.0% | 0.0% | 13.1% | +13.1pp | Emerging | 78 |
| LiveCodeBench | 0.0% | 9.2% | 11.7% | +11.7pp | Rising | 75 |
| SWE-bench Verified | 0.0% | 6.6% | 11.3% | +11.3pp | Rising | 72 |
| SWE-bench | 0.0% | 7.9% | 11.2% | +11.2pp | Rising | 71 |
| SecureBio | 0.0% | 0.0% | 8.3% | +8.3pp | Emerging | 49 |
| OSWorld | 0.0% | 2.6% | 8.1% | +8.1pp | Rising | 49 |
| BLEU | 27.1% | 9.2% | 4.6% | -22.5pp | Declining | 49 |
| HellaSwag | 25.4% | 31.6% | 4.6% | -20.8pp | Rose, then fell | 65 |
| ImageNet | 22.0% | 5.3% | 4.1% | -18.0pp | Declining | 40 |
| WinoGrande | 22.0% | 26.3% | 4.4% | -17.6pp | Rose, then fell | 58 |
| COCO | 20.3% | 10.5% | 2.8% | -17.5pp | Declining | 36 |
| RealToxicityPrompts | 16.9% | 3.9% | 0.2% | -16.8pp | Declining | 14 |
| HumanEval | 25.4% | 40.8% | 8.7% | -16.8pp | Rose, then fell | 95 |
| TruthfulQA | 16.9% | 11.8% | 0.7% | -16.2pp | Declining | 23 |
| PIQA | 20.3% | 18.4% | 5.0% | -15.4pp | Declining | 54 |
| ARC | 18.6% | 30.3% | 3.4% | -15.3pp | Rose, then fell | 53 |

## 4. Technology Evolution Lineages (Measured Annual Document Mention Rate)

### Attention and Sequence Modeling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Multi-Head Attention | MHA, FlashAttention | 10.0% | 15.4% | 22.4% | 9.5% | 6.5% |
| 2023 Multi-Query Attention | MQA | 10.0% | 5.1% | 5.3% | 2.8% | 2.5% |
| 2023-2024 Grouped-Query Attention | GQA | 0.0% | 7.7% | 19.7% | 11.4% | 4.2% |
| 2024-2025 Multi-Head Latent Attention | MLA | 0.0% | 0.0% | 3.9% | 3.8% | 2.8% |
| 2025-2026 Linear-Delta and Native Sparse Attention | GLA, Linear Attention, GDN, KDA, NSA, DSA | 0.0% | 2.6% | 0.0% | 4.3% | 5.9% |

### Post-Training and Alignment

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Instruction Tuning and RLHF | Instruction Tuning, RLHF, PPO, Constitutional AI | 25.0% | 41.0% | 60.5% | 31.8% | 13.3% |
| 2023-2024 Direct Preference Optimization | DPO, Rejection Sampling, RLAIF | 0.0% | 10.3% | 25.0% | 21.8% | 5.6% |
| 2024-2025 Group-Relative Policy Optimization | GRPO, Expert Iteration, MixGRPO | 5.0% | 0.0% | 9.2% | 17.5% | 8.8% |
| 2025-2026 Verifiable Rewards and Agentic RL | RLVR, Verifiable Reward, Agentic RL, GSPO | 0.0% | 5.1% | 2.6% | 17.5% | 9.9% |

### Reasoning and Test-Time Scaling

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Chain-of-Thought and Few-Shot Prompting | CoT, In-Context Learning, Self-Consistency | 35.0% | 43.6% | 47.4% | 36.5% | 25.7% |
| 2024 Self-Consistency, Search, and Process Supervision | PRM, Best-of-N, MCTS, Visual CoT | 0.0% | 2.6% | 6.6% | 5.7% | 6.2% |
| 2025 Long Chain-of-Thought Reinforcement Learning | Expert Iteration, Reward Hacking, Embodied CoT, Test-Time Scaling, Tool Use, Self-Verification | 5.0% | 12.8% | 19.7% | 45.5% | 39.0% |
| 2025-2026 Formal Verification and Tool-Integrated Reasoning | Formal Proving, Autoformalization, Lean 4, MCTS, Test-Time Scaling, Tool Use, Self-Verification | 0.0% | 15.4% | 17.1% | 41.7% | 39.0% |

### Visual Generation Paradigm

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 DDPM and U-Net | Diffusion Model, DDIM, U-Net, FID | 30.0% | 10.3% | 17.1% | 18.5% | 8.5% |
| 2022-2023 Latent Diffusion | Latent Diffusion, VAE | 20.0% | 15.4% | 14.5% | 15.6% | 8.8% |
| 2024 Diffusion Transformers and MMDiT | DiT, MMDiT | 0.0% | 0.0% | 9.2% | 20.4% | 9.9% |
| 2024-2025 Flow Matching and Rectified Flow | Flow Matching, Rectified Flow | 0.0% | 2.6% | 6.6% | 20.9% | 15.0% |
| 2025-2026 Unified Autoregressive and Diffusion | AR-Diffusion Hybrid, Autoregressive Image | 10.0% | 0.0% | 1.3% | 1.4% | 0.3% |

### Video and World Simulation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Factorized Video Diffusion | Space-Time Attention, Text-to-Video, FVD | 10.0% | 0.0% | 3.9% | 9.5% | 5.1% |
| 2024 3D Causal VAE and Full Attention | Causal 3D VAE, 3D Full Attention, VBench | 0.0% | 0.0% | 2.6% | 3.3% | 0.8% |
| 2024-2025 Action-Conditioned World Models | Action-Cond. Gen, World Model, Interactive WM, World Simulation | 0.0% | 5.1% | 2.6% | 10.0% | 8.8% |
| 2025-2026 World Action Models | WAM, WFM, Video-to-Action | 0.0% | 0.0% | 0.0% | 2.4% | 4.0% |

### Embodied Robotics Policies

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Behavior Cloning | Behavior Cloning, Imitation Learning, Language-Conditioned, CALVIN | 10.0% | 10.3% | 5.3% | 12.3% | 5.1% |
| 2023-2024 Action Chunking and Diffusion Policy | Action Chunking, Diffusion Policy, Real-Time Chunking, LIBERO, SIMPLER | 0.0% | 2.6% | 2.6% | 11.4% | 10.2% |
| 2024-2025 Vision-Language-Action Models | VLA, Video VLA | 0.0% | 7.7% | 3.9% | 14.2% | 13.3% |
| 2025 Flow VLA and Dual-System Control | Flow Matching, Action Expert, Dual-System | 0.0% | 2.6% | 5.3% | 22.3% | 15.0% |
| 2025-2026 Real-World Online RL and Fleet Learning | Real-World RL, Fleet Learning, RoboTwin | 0.0% | 0.0% | 5.3% | 7.1% | 8.2% |

### Speech and Realtime Audio

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 Encoder-Decoder ASR and CTC | Encoder-Decoder ASR, CTC, ASR, LibriSpeech | 15.0% | 20.5% | 9.2% | 10.9% | 16.7% |
| 2023-2024 Neural Audio Codecs and Residual VQ | Audio Codec, RVQ, FLEURS | 5.0% | 15.4% | 7.9% | 5.2% | 7.3% |
| 2024-2025 Full-Duplex Speech-to-Speech | Full-Duplex, S2ST, Spoken LM | 0.0% | 5.1% | 1.3% | 1.4% | 4.2% |
| 2025-2026 Semantic VAD and Streaming Speech LLMs | Semantic VAD, VAD, Streaming ASR, Turn-Taking, MMAU | 5.0% | 7.7% | 1.3% | 6.2% | 9.6% |

### Training and Inference Precision

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 FP16 and BF16 | BF16, Mixed Precision | 15.0% | 12.8% | 23.7% | 15.6% | 17.2% |
| 2024 FP8 | FP8 | 0.0% | 0.0% | 5.3% | 11.4% | 9.6% |
| 2025-2026 NVFP4, FP4, and Speculative Decoding | NVFP4, MXFP, Speculative Decoding | 0.0% | 0.0% | 1.3% | 5.7% | 9.3% |

### Distributed Parallelism

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Data, Tensor, and Pipeline Parallelism | Data Parallel, Tensor Parallel, Pipeline Parallel, 1F1B | 25.0% | 15.4% | 18.4% | 14.2% | 8.5% |
| 2022-2023 FSDP and ZeRO | FSDP, ZeRO | 15.0% | 10.3% | 13.2% | 10.9% | 7.1% |
| 2024-2026 Context and Expert Parallelism with Overlap | Context Parallel, Sequence Parallel, Expert Parallel, 3D/4D Parallel, Ulysses, Comm Overlap, DualPipe | 5.0% | 2.6% | 13.2% | 14.2% | 7.3% |

### Coding and Agent Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 HumanEval and MBPP | HumanEval, MBPP | 15.0% | 30.8% | 42.1% | 13.7% | 7.6% |
| 2024-2025 LiveCodeBench | LiveCodeBench | 0.0% | 0.0% | 9.2% | 19.0% | 7.3% |
| 2024-2025 SWE-bench | SWE-bench, SWE-bench Verified, SWE-bench Pro | 0.0% | 0.0% | 9.2% | 17.5% | 15.8% |
| 2025-2026 Terminal, OS, and Browsing Agents | Terminal-Bench, OSWorld, BrowseComp, AndroidWorld, WebArena, GAIA, tau-bench, MLE-bench, Computer Use | 0.0% | 2.6% | 7.9% | 20.4% | 28.0% |

### General Knowledge Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022-2023 SuperGLUE and Commonsense Suites | SuperGLUE, HellaSwag, PIQA, WinoGrande, ARC | 40.0% | 25.6% | 34.2% | 10.9% | 5.4% |
| 2023-2024 MMLU, GSM8K, and MATH | MMLU, GSM8K, MATH, MMLU-Pro | 25.0% | 30.8% | 48.7% | 29.9% | 17.2% |
| 2024-2025 GPQA and AIME | GPQA, AIME, SimpleQA | 0.0% | 0.0% | 25.0% | 33.2% | 17.2% |
| 2025-2026 HLE, FrontierMath, and ARC-AGI | HLE, FrontierMath, ARC-AGI | 0.0% | 0.0% | 0.0% | 10.9% | 16.1% |

### Retrieval and Representation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 BM25 and Dense Bi-Encoders | BM25, Bi-Encoder, Dense Retrieval | 15.0% | 0.0% | 5.3% | 3.8% | 2.5% |
| 2023 Contrastive Learning and Hard Negatives | InfoNCE, Hard Negatives | 15.0% | 23.1% | 5.3% | 7.1% | 5.6% |
| 2024 Matryoshka and Binary Quantization | MRL, MTEB | 0.0% | 0.0% | 1.3% | 1.9% | 1.7% |
| 2024-2026 Late Interaction and Multimodal Retrieval | Late Interaction, Cross-Encoder, MM Retrieval, ViDoRe | 25.0% | 17.9% | 2.6% | 7.1% | 5.4% |

### Safety and Governance

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2022 Toxicity Filters and Red Teaming | RealToxicityPrompts, Red Teaming | 30.0% | 30.8% | 30.3% | 20.9% | 22.6% |
| 2022-2023 RLHF and Constitutional AI | RLHF, Constitutional AI, BBQ | 5.0% | 30.8% | 35.5% | 20.4% | 8.8% |
| 2024-2025 Deliberative Alignment and Guardrails | Deliberative Alignment, Guard Model, Safety Policy, Pre-Deploy Eval | 10.0% | 25.6% | 30.3% | 26.5% | 28.8% |
| 2025-2026 Monitorability, CBRN, Cyber, and RSP | CoT Monitorability, CBRN Eval, Offensive Cyber, ExploitBench, RSP, FSF, Preparedness, ProtocolQA, SecureBio | 5.0% | 10.3% | 17.1% | 19.4% | 24.9% |

### Long-Context Evaluation

| Stage | Representative Terms | 2022 | 2023 | 2024 | 2025 | 2026 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2024 Needle-in-a-Haystack | NIAH | 0.0% | 0.0% | 13.2% | 4.3% | 2.3% |
| 2024-2026 Multi-Task Long Context | RULER | 0.0% | 0.0% | 5.3% | 8.1% | 3.1% |

## 5. High-Frequency & Signature Techniques by Official Category

### Language & coding (`language`, N=301)

**RL** (163/301 = 54.2%, ×1.3) · **Hallucination** (138/301 = 45.8%, ×1.6) · **SFT** (151/301 = 50.2%, ×1.3) · **Tool Use** (136/301 = 45.2%, ×1.5) · **Post-training** (144/301 = 47.8%, ×1.2) · **CoT** (123/301 = 40.9%, ×1.7) · **Red Teaming** (115/301 = 38.2%, ×1.7) · **Safety Policy** (117/301 = 38.9%, ×1.6) · **SWE Agent** (99/301 = 32.9%, ×2.0) · **MoE** (102/301 = 33.9%, ×1.7) · **CBRN Eval** (89/301 = 29.6%, ×2.0) · **Jailbreak** (91/301 = 30.2%, ×1.8) · **Synthetic Data** (92/301 = 30.6%, ×1.5) · **Offensive Cyber** (79/301 = 26.2%, ×2.0)

### Vision (`vision`, N=106)

**OCR** (45/106 = 42.5%, ×3.2) · **Vision Encoder** (47/106 = 44.3%, ×2.7) · **Hallucination** (49/106 = 46.2%, ×1.6) · **ViT** (37/106 = 34.9%, ×2.5) · **Post-training** (49/106 = 46.2%, ×1.2) · **Visual Grounding** (26/106 = 24.5%, ×3.5) · **Computer Use** (30/106 = 28.3%, ×2.2) · **SFT** (43/106 = 40.6%, ×1.1) · **Object Detection** (23/106 = 21.7%, ×3.4) · **SigLIP** (24/106 = 22.6%, ×3.0) · **Red Teaming** (33/106 = 31.1%, ×1.4) · **MoE** (32/106 = 30.2%, ×1.5) · **RL** (39/106 = 36.8%, ×0.9) · **CLIP** (25/106 = 23.6%, ×2.0)

### Image & 3D generation (`image`, N=46)

**Text-to-Image** (33/46 = 71.7%, ×6.9) · **Image Editing** (24/46 = 52.2%, ×8.6) · **Text Rendering** (21/46 = 45.7%, ×10.4) · **Diffusion Model** (23/46 = 50.0%, ×4.2) · **VAE** (20/46 = 43.5%, ×4.6) · **Latent Diffusion** (14/46 = 30.4%, ×6.9) · **Inpainting** (12/46 = 26.1%, ×6.5) · **CLIP** (17/46 = 37.0%, ×3.2) · **Super-Resolution** (9/46 = 19.6%, ×10.1) · **Mesh Generation** (7/46 = 15.2%, ×15.8) · **DiT** (15/46 = 32.6%, ×2.9) · **CFG** (12/46 = 26.1%, ×4.4) · **MMDiT** (8/46 = 17.4%, ×9.0) · **VecSet** (6/46 = 13.0%, ×15.8)

### Video generation (`video`, N=28)

**Text-to-Video** (19/28 = 67.9%, ×12.3) · **Image-to-Video** (17/28 = 60.7%, ×12.6) · **Temporal Consistency** (14/28 = 50.0%, ×10.7) · **Subject Consistency** (11/28 = 39.3%, ×11.4) · **VAE** (14/28 = 50.0%, ×5.3) · **Video Editing** (9/28 = 32.1%, ×12.3) · **Optical Flow** (8/28 = 28.6%, ×12.2) · **Camera Control** (8/28 = 28.6%, ×11.5) · **DiT** (13/28 = 46.4%, ×4.1) · **Diffusion Model** (13/28 = 46.4%, ×3.9) · **Reference-to-Video** (5/28 = 17.9%, ×25.9) · **Text-to-Image** (11/28 = 39.3%, ×3.8) · **Super-Resolution** (6/28 = 21.4%, ×11.1) · **Video Captioning** (7/28 = 25.0%, ×7.9)

### Speech & audio (`audio`, N=87)

**ASR** (47/87 = 54.0%, ×3.8) · **TTS** (37/87 = 42.5%, ×5.6) · **Prosody** (24/87 = 27.6%, ×7.4) · **Paralinguistic** (18/87 = 20.7%, ×7.9) · **VAD** (20/87 = 23.0%, ×6.0) · **Voice Cloning** (18/87 = 20.7%, ×6.5) · **Vocoder** (14/87 = 16.1%, ×6.9) · **Log-Mel** (16/87 = 18.4%, ×4.9) · **CTC** (13/87 = 14.9%, ×7.2) · **Language ID** (16/87 = 18.4%, ×4.2) · **RVQ** (14/87 = 16.1%, ×5.3) · **SFT** (32/87 = 36.8%, ×1.0) · **S2TT** (12/87 = 13.8%, ×6.7) · **Forced Alignment** (11/87 = 12.6%, ×7.6)

### Embeddings & retrieval (`retrieval`, N=13)

**MRL** (8/13 = 61.5%, ×49.6) · **MM Embedding** (7/13 = 53.8%, ×35.5) · **Hard Negatives** (7/13 = 53.8%, ×19.5) · **InfoNCE** (8/13 = 61.5%, ×11.5) · **Cross-Encoder** (7/13 = 53.8%, ×13.5) · **Semantic Search** (5/13 = 38.5%, ×25.4) · **RAG** (7/13 = 53.8%, ×8.9) · **Text Embedding** (7/13 = 53.8%, ×6.0) · **INT8** (4/13 = 30.8%, ×12.4) · **Dense Retrieval** (3/13 = 23.1%, ×16.8) · **Late Interaction** (2/13 = 15.4%, ×37.2) · **Vector DB** (2/13 = 15.4%, ×37.2) · **QAT** (3/13 = 23.1%, ×11.2) · **Decoder-Only** (5/13 = 38.5%, ×3.3)

### Robotics & embodied AI (`robotics`, N=73)

**VLA** (58/73 = 79.5%, ×7.0) · **End-Effector** (41/73 = 56.2%, ×6.7) · **Teleoperation** (37/73 = 50.7%, ×7.1) · **Action Chunking** (34/73 = 46.6%, ×6.5) · **Action Expert** (31/73 = 42.5%, ×7.5) · **Action Tokens** (31/73 = 42.5%, ×7.2) · **Bimanual** (33/73 = 45.2%, ×6.2) · **Cross-Embodiment** (29/73 = 39.7%, ×7.6) · **OOD Generalization** (39/73 = 53.4%, ×3.1) · **Proprioception** (28/73 = 38.4%, ×5.8) · **Long-Horizon** (33/73 = 45.2%, ×3.9) · **Flow Matching** (34/73 = 46.6%, ×3.5) · **Embodied Reasoning** (21/73 = 28.8%, ×7.7) · **Hierarchical Planning** (23/73 = 31.5%, ×5.3)

### World models & simulation (`world`, N=20)

**World Model** (15/20 = 75.0%, ×9.7) · **Temporal Consistency** (11/20 = 55.0%, ×11.7) · **Geometric Cons.** (9/20 = 45.0%, ×16.3) · **Action-Cond. Gen** (7/20 = 35.0%, ×25.4) · **Physical AI** (8/20 = 40.0%, ×19.4) · **Scene Gen** (8/20 = 40.0%, ×18.2) · **Physics Sim** (11/20 = 55.0%, ×9.5) · **World Simulation** (7/20 = 35.0%, ×23.1) · **Interactive WM** (5/20 = 25.0%, ×36.3) · **WFM** (6/20 = 30.0%, ×24.2) · **Image-to-Video** (9/20 = 45.0%, ×9.3) · **Rollout** (5/20 = 25.0%, ×25.9) · **Latent Action** (7/20 = 35.0%, ×12.7) · **Multi-View Gen** (6/20 = 30.0%, ×16.8)

### Domain-specific (`specialized`, N=30)

**Safety Policy** (19/30 = 63.3%, ×2.6) · **Guard Model** (15/30 = 50.0%, ×4.1) · **Prompt Injection** (13/30 = 43.3%, ×3.7) · **Jailbreak** (14/30 = 46.7%, ×2.8) · **Drug Discovery** (8/30 = 26.7%, ×7.7) · **Over-Refusal** (12/30 = 40.0%, ×3.4) · **CBRN Eval** (12/30 = 40.0%, ×2.8) · **Vulnerability Discovery** (11/30 = 36.7%, ×3.3) · **AI Control** (7/30 = 23.3%, ×8.1) · **Scheming** (10/30 = 33.3%, ×3.4) · **Red Teaming** (13/30 = 43.3%, ×1.9) · **Clinical Decision** (5/30 = 16.7%, ×12.1) · **Post-training** (15/30 = 50.0%, ×1.3) · **Loss of Control** (7/30 = 23.3%, ×5.3)
