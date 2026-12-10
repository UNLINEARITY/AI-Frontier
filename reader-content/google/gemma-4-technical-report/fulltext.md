---
id: google:gemma-4-technical-report
title: Gemma 4 Technical Report
source_url: https://arxiv.org/abs/2607.02770
source_sha256: b20b25f18d76217d0c49c89f9ed1ffe3cf1912cd8ce710e1a325977653c7bfa6
ocr_sha256: 32c8cfba0ad56b0e53e2332a33896a666d759050fe12716e43d3878a6a56d7a5
---

# Gemma 4 Technical Report

Gemma Team, Google DeepMind $^{1}$

1 See Contributions and Acknowledgments section for full author list. Please send correspondence to gemma4report@gmail.com.

We introduce Gemma 4, a new generation of open-weight, natively multimodal language models in the Gemma model family. Designed to advance compute efficiency and reasoning, the Gemma 4 model suite features dense and Mixture-of-Experts architectures, ranging from 2.3B to 31B parameters. Alongside improved vision and audio encoders for all model sizes, we propose a unified, encoder-free architecture for our 12B model, which ingests raw audio and image patches. Furthermore, we integrate a thinking mode, enabling Gemma models to generate reasoning traces prior to responding. We improve inference speed, memory, and compute efficiency, as well as long-context abilities through critical design choices. Gemma 4 establishes a leap in performance across STEM, multimodal, and long-context benchmarks, and rivals larger, frontier open models in human-rated tasks.

## 1 Introduction

The rapid evolution of large language models has driven the need for open-weight models with strong multimodal understanding, reasoning, and computational efficiency. Building upon the foundations of its predecessors (Gemma Team, 2024a,b, 2025a), we introduce Gemma 4, the most capable and efficient generation in the Gemma model family to date. Gemma 4 offers na-tively multimodal architectures, capable of seamlessly processing text, images, and audio while achieving frontier-level performance on highly complex reasoning tasks. The Gemma 4 family is built to serve a variety of on-device hardware. The model suite includes both dense archi-ectures (2.3B, 4.5B, 12B, and 31B parameters) and a Mixture-of-Experts (Jacobs et al., 1991, MoE) variant with 3.8B activated and 26B total parameters. We introduce several architectural and methodological innovations:

\- Thinking mode for advanced reasoning: We introduce a thinking mode (OpenAI, 2024) to Gemma 4 models. By outputting a reasoning trace before the response, models demonstrate improved capabilities in reasoning-heavy domains such as mathematics and coding.

\- Long-context efficiency: Extended contexts lead to a memory explosion in the KV cache. We conserve a 5:1 ratio of local sliding window to global self-attention (4:1 for the 2.3B model) and use $p$ -RoPE (Barbero et al., 2025) as positional encoding. Combined with KV cache sharing (Shazeer, 2019) and the reuse of keys as values in global layers (Kayyam et al., 2026), these optimizations reduce the global KV cache footprint by up to 37.5%.

\- Compute efficiency: We release an autoregressive multi-token prediction (MTP) drafter head (Li et al., 2024) designed for speculative decoding (Leviathan et al., 2023) to improve the decoding speed of our models.

\- Memory efficiency: We provide quantized versions of our models trained with quantization-aware training (Jacob et al., 2018, QAT) to reduce their parameter memory footprint and latency with minimal impact on quality.

\- Encoder-free architecture: Gemma 4 models have frozen vision and audio encoders. We introduce a unified encoder-free architecture for the 12B model, which projects raw 40ms audio chunks and image patches into the LLM embedding space, alleviating the need for separate encoders and reducing memory fragmentation.

In this technical report, we outline the different model architectures across model sizes as well as the pre-training and post-training recipe of Gemma 4. Through comprehensive benchmarks and human evaluations such as Arena (Chiang et al., 2024), we demonstrate that Gemma 4 operates at a level comparable to larger, frontier open-source models across text, image, and audio modalities. We release the Gemma 4 models under an Apache 2.0 license, empowering developers and researchers everywhere to build upon, customize, and extend these capabilities.

<table><tr><td>Model</td><td>Audio Encoder</td><td>Vision Encoder</td><td>Embedder</td><td>Einsums</td><td>Drafter</td></tr><tr><td>E2B</td><td>305M</td><td>150M</td><td>400M + 2,340M</td><td>1,870M</td><td>76M</td></tr><tr><td>E4B</td><td>305M</td><td>150M</td><td>670M + 2,820M</td><td>3,940M</td><td>77M</td></tr><tr><td>12B</td><td>-</td><td>-</td><td>1,000M</td><td>10,890M</td><td>400M</td></tr><tr><td>26B-A4B*</td><td>-</td><td>550M</td><td>740M</td><td>24,500M / 2,800M (active)</td><td>430M</td></tr><tr><td>31B</td><td>-</td><td>550M</td><td>1,410M</td><td>29,290M</td><td>500M</td></tr></table>

Table 1 | Parameter counts for the Gemma 4 models. The vocabulary we use has 262k entries. The model noted with a star is an MoE defined by its number of active parameters. Note that the extra embedder parameters in E2B and E4B are per-layer embeddings.

## 2 Model Architecture

Gemma 4 models follow a decoder-only Transformer architecture (Vaswani et al., 2017). Our models have pre-norm and post-norm with RMSNorm (Zhang and Sennrich, 2019), and QKNorm (Henry et al., 2020).

Dense and MoE: The Gemma 4 family of models comprises dense architectures, with effective 2.3B (E2B), effective 4.5B (E4B), 12B and 31B parameters, as well as an MoE model with 3.8B activated parameters for 26B total parameters (26B-A4B). E2B and E4B use per-layer embeddings as in Gemma 3n (Gemma Team, 2025b), making them 2.3B and 4.5B effective out of 5B and 8B total parameters respectively.

<table><tr><td rowspan="2">Model</td><td rowspan="2">TPU</td><td rowspan="2">#Chips</td><td colspan="3">Shards</td></tr><tr><td>Data</td><td>Seq</td><td>Replica</td></tr><tr><td>E2B</td><td>v6e</td><td>4,096</td><td>16</td><td>8</td><td>32</td></tr><tr><td>E4B</td><td>v6e</td><td>6,144</td><td>16</td><td>16</td><td>24</td></tr><tr><td>12B</td><td>v4</td><td>12,288</td><td>16</td><td>16</td><td>48</td></tr><tr><td>26B-A4B*</td><td>v6e</td><td>6,144</td><td>16</td><td>16</td><td>24</td></tr><tr><td>31B</td><td>v6e</td><td>10,240</td><td>16</td><td>16</td><td>40</td></tr></table>

Table 2 | Pre-training infrastructure with sharding by data, sequence (Seq), and replica.

Long-context efficiency: Our local to global attention ratio patterns follow Gemma Team (2025a), that is, 4-to-1 local attention blocks for E2B and 5-to-1 for the rest. We improve memory efficiency by re-using keys as values in the global attention layers (except in E2B and E4B), i.e., values = keys. We encode position with p-RoPE with p = 0.25 on global attention layers and with RoPE on local attention layers, effectively reducing the global KV cache by 37.5%. The RoPE frequencies are set to 1M and 10k on global and local attention layers, respectively. Finally, we share the KV cache with ratios of 20/35 and 18/42 for the E2B and E4B model.

### 2.1 Vision modality

E2B and E4B Gemma models come with a 150M vision encoder, while larger models use a 550M encoder (except for the unified 12B). Both are Vision Transformers (Dosovitskiy et al., 2021, ViT) with a patch size of 16, whose architectural differences are detailed in Table 10 in Appendix. Our vision encoders support variable aspect ratios (see Figure 2 and Algorithm 1) and incorporate both axial 2D-RoPE (Heo et al., 2024) with non-causal attention and 2D absolute positional embeddings. We restrict the maximum number of tokens, $N_{\mathrm{max}}$ to the values 70, 140, 280, 560 and 1120 (see Algorithm 1 for implementation details).

### 2.2 Audio modality

E2B and E4B Gemma models use a 305M audio encoder that processes audio in 40ms chunks with Mel filterbank inputs. The encoder architecture is based on the Universal Speech Model (Zhang et al., 2023, USM), consisting of two downsampling convolution layers followed by twelve Conformer layers (Gulati et al., 2020). While the architecture remains similar to that of Gemma 3n, we reduce the number of parameters by 55% (from 680M to 305M). We do not use vector quantization; the LLM ingests the continuous representations produced by the audio encoder. As with the vision encoder, we keep weights frozen during pre-training.

### 2.3 Encoder-free architecture

Gemma 4 12B is trained from scratch based on a new, unified, and encoder-free model paradigm, replacing the separate vision and audio encoders with lightweight projection modules. For the vision modality, Gemma 4 12B takes in $48 \times 48 \times 3$ RGB patches, but replaces the 550M vision encoder by a single large matmul (35M parameters). Spatial awareness is maintained by adding 2D coordinate-based positional embeddings directly to the patch representations before a final LayerNorm layer (Ba et al., 2016).

For audio, the 305M USM-based conformer encoder is entirely discarded. Raw audio is segmented into 40ms chunks at 16kHz, resulting in 640-dimensional vectors per chunk. These are projected directly into the LLM embedding space. Since audio is a temporal sequence, it does not require additional positional encoding.

<table><tr><td>Model</td><td>bf16</td><td>Quantized</td><td>KV Cache</td></tr><tr><td>E2B</td><td>4.6</td><td> $0.8^{\dagger}$ </td><td>+0.05</td></tr><tr><td>E4B</td><td>9.0</td><td> $2.3^{\dagger}$ </td><td>+0.14</td></tr><tr><td>12B</td><td>24.0</td><td> $7.65^{\ddagger}$ </td><td>+0.28</td></tr><tr><td>26B-A4B*</td><td>52.0 / 7.6</td><td> $16.2/2.8^{\ddagger}$ </td><td>+0.28</td></tr><tr><td>31B</td><td>64.0</td><td> $19.2^{\ddagger}$ </td><td>+1.10</td></tr></table>

Table 3 | Text only, Gb memory footprint comparison between raw and quantized checkpoints for weights and int8 KV caching (+KV) at 32k context size. † is mobile quantization, ‡ is $Q4_{0}$.

### 2.4 Pre-training

We follow a similar pre-training as Gemma 3.

Training data. Our pre-training dataset is a large-scale, diverse collection of data from a wide range of domains and modalities, including web documents, code, images, and audio (for E2B, E4B and 12B), with a cutoff date of January 2025.

Tokenizer. We use the same tokenizer as Gemini Team (2025) that is, a SentencePiece tokenizer (Kudo and Richardson, 2018) with split digits, preserved whitespace, and byte-level encodings. The vocabulary has 262k entries.

![](images/dca0f7df40b24428692e91ca627ca1d9270c060bc2e289708f6c35750d3c36cd.webp)  
Figure 1 | The autoregressive MTP drafter (blue blocks on the right) is fed activations and KV cache from the main model (gray blocks).

Filtering. We filter data to decontaminate benchmarks, and to reduce the risk of unwanted or unsafe utterances and the risk of recitation.

### 2.5 Quantization-Aware Training

We provide quantized models and encoders in different formats along with the raw checkpoints. Based on the most popular open source quantization inference engines (e.g. llama.cpp) as well as efficient hardware support, we focus on two sets of weight representations:

\- mobile quantization: per-channel low bitwidth weight (mix of int2 and int4) and activation quantization (int8).

\- $Q4_{0}$ quantization: blockwise quantization, often referred to as $Q4_{0}$.

In Table 3, we report the memory filled by raw and quantized models with and without a KV cache for a sequence of 32k tokens. Furthermore, to enable stable inference in fp16, we introduce a scalar scale at each block in order to bound the activation ranges to fit fp16.

<table><tr><td>Rank</td><td>Model</td><td>Elo</td><td>95% CI</td><td>Open</td><td>Type</td><td>#params/#activated</td></tr><tr><td>1</td><td>Claude Fable 5</td><td>1508</td><td>±9</td><td>no</td><td>-</td><td>- / -</td></tr><tr><td>...</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>15</td><td>GLM 5.1</td><td>1475</td><td>±6</td><td>yes</td><td>MoE</td><td>744B / 40B</td></tr><tr><td>25</td><td>GLM 5.2 (Max)</td><td>1471</td><td>±10</td><td>yes</td><td>MoE</td><td>744B / 40B</td></tr><tr><td>29</td><td>MiMo V2.5 Pro</td><td>1466</td><td>±5</td><td>yes</td><td>MoE</td><td>1T / 42B</td></tr><tr><td>34</td><td>Kimi K2.6</td><td>1460</td><td>±5</td><td>yes</td><td>MoE</td><td>1T / 32B</td></tr><tr><td>36</td><td>DeepSeek V4 Pro Thinking</td><td>1458</td><td>±5</td><td>yes</td><td>MoE</td><td>1.6T / 49B</td></tr><tr><td>37</td><td>GLM 5</td><td>1457</td><td>±5</td><td>yes</td><td>MoE</td><td>744B / 40B</td></tr><tr><td>38</td><td>DeepSeek V4 Pro</td><td>1456</td><td>±5</td><td>yes</td><td>MoE</td><td>1.6T / 49B</td></tr><tr><td>43</td><td>Gemma 4 31B</td><td>1451</td><td>±8</td><td>yes</td><td>Dense</td><td>31B</td></tr><tr><td>44</td><td>Kimi K2.5 Thinking</td><td>1450</td><td>±4</td><td>yes</td><td>MoE</td><td>1T / 32B</td></tr><tr><td>57</td><td>Qwen 3.5 397B-A17B</td><td>1444</td><td>±4</td><td>yes</td><td>MoE</td><td>397B / 17B</td></tr><tr><td>61</td><td>Gemma 4 26B-A4B</td><td>1438</td><td>±8</td><td>yes</td><td>MoE</td><td>26B / 4B</td></tr><tr><td>63</td><td>DeepSeek V4 Flash Thinking</td><td>1436</td><td>±5</td><td>yes</td><td>MoE</td><td>284B / 13B</td></tr><tr><td>...</td><td></td><td></td><td></td><td></td><td></td><td></td></tr><tr><td>157</td><td>Gemma 3 27B</td><td>1366</td><td>±4</td><td>yes</td><td>Dense</td><td>27B</td></tr></table>

Table 4 | Leading open-weight models on Arena Text (Chiang et al., 2024) (as of June 19, 2026). Models are evaluated through blind side-by-side evaluations by human raters, and attributed scores based on the Elo rating system. The top closed model (gray) is included for scale. Gemma models rival much larger models, and Gemma 4 31B is the leading dense open model on the leaderboard.

We also apply QAT to the image and audio encoders. On the 150M image encoder, quantizing activations and weights to 8-bit precision (W8A8) yields a 2× reduction in total forward-pass memory footprint (from 400 MB to 200 MB, including on-device compilation overhead) and a 44% reduction in on-device latency relative to Gemma 3n on newer hardware. On the audio encoder, we further reduce activation precision to 8 bits and weight precision to {2, 4, 8} bits, varying by layer cluster. Overall, we achieve a 78% reduction in on-disk footprint, from 390 MB in Gemma 3n to 87 MB in this version.

### 2.6 Multi-Token Prediction Drafter

We train a small autoregressive MTP drafter head with our models, used for speculative decoding. In our MTP procedure, the model's last layer activations from the previous step and token embeddings are fed into the MTP head. The MTP head generates future tokens sequentially using a separate embedder and a 4-layer Transformer block that cross-attends to the KVs of the main model (Figure 1), thus eliminating the need for

MTP prefill and supporting any draft length. The Transformer block has model dimension 256 for E2B and E4B, 1024 for 26B-A4B and 31B, three local, and one global attention layers.

Efficient MTP Decoding. For the E2B and E4B drafters, we reduce the decoding overhead by replacing the projection operation to the entire vocabulary by a top-k operation on clusters of tokens. As a result, final matrix multiplication is reduced from $d \times 262,000$ to $d \times 4096$ while preserving a similar acceptance rate.

### 2.7 Compute Infrastructure

We train our models with TPUv4 and TPUv6e as outlined in Table 2. Each model configuration is optimized to minimize training step time. For our larger models, we leverage Slice-Granularity Elasticity (Gemini Team, 2025), which allows continuous training with fewer “slices” of TPU chips when there is a localized failure. This reconfiguration reduces the delay caused by interruptions from many minutes to a few seconds.

<table><tr><td rowspan="2"></td><td colspan="5">Gemma 4</td><td>Gemma 3</td></tr><tr><td>31B</td><td>26B-A4B</td><td>12B</td><td>E4B</td><td>E2B</td><td>27B non-thinking</td></tr><tr><td>MMLU Pro</td><td>85.2</td><td>82.6</td><td>77.2</td><td>69.4</td><td>60.0</td><td>67.6</td></tr><tr><td>AIME 2026 no tools</td><td>89.2</td><td>88.3</td><td>77.5</td><td>42.5</td><td>37.5</td><td>20.8</td></tr><tr><td>LiveCodeBench v6</td><td>80.0</td><td>77.1</td><td>72.0</td><td>52.0</td><td>44.0</td><td>29.1</td></tr><tr><td>Codeforces Elo</td><td>2150</td><td>1718</td><td>1659</td><td>940</td><td>633</td><td>110</td></tr><tr><td>SciCode</td><td>43.0</td><td>40.0</td><td>38.0</td><td>24.0</td><td>21.0</td><td>21.0</td></tr><tr><td>GPQA Diamond</td><td>84.3</td><td>82.3</td><td>78.8</td><td>58.6</td><td>43.4</td><td>42.4</td></tr><tr><td>Big Bench Extra Hard micro avg</td><td>74.4</td><td>64.8</td><td>53.0</td><td>33.1</td><td>21.9</td><td>19.3</td></tr><tr><td>HLE</td><td>19.5</td><td>8.7</td><td>5.2</td><td>-</td><td>-</td><td>-</td></tr><tr><td>HLE with search</td><td>26.5</td><td>17.2</td><td>-</td><td>-</td><td>-</td><td>-</td></tr><tr><td>IFBench</td><td>76.0</td><td>72.0</td><td>74.0</td><td>44.0</td><td>38.0</td><td>32.0</td></tr><tr><td>IFEval</td><td>98.9</td><td>98.5</td><td>97.2</td><td>96.7</td><td>94.6</td><td>90.4</td></tr><tr><td>MMMLU</td><td>88.4</td><td>86.3</td><td>83.4</td><td>76.6</td><td>67.4</td><td>70.7</td></tr><tr><td>MRCR v2 8-needle, 128k</td><td>66.4</td><td>44.1</td><td>43.4</td><td>25.4</td><td>19.1</td><td>13.5</td></tr><tr><td>Terminal Bench Hard</td><td>36.0</td><td>14.0</td><td>18.0</td><td>8.0</td><td>3.0</td><td>4.0</td></tr><tr><td>Tau2 - airline</td><td>75.0</td><td>76.0</td><td>75.0</td><td>52.0</td><td>31.0</td><td>39.0</td></tr><tr><td>Tau2 - retail</td><td>86.4</td><td>85.5</td><td>77.6</td><td>67.1</td><td>34.6</td><td>6.6</td></tr><tr><td>Tau2 - telecom</td><td>69.3</td><td>43.0</td><td>54.4</td><td>18.4</td><td>19.7</td><td>3.1</td></tr></table>

Table 5 | Performance comparison of Gemma 3 27B and Gemma 4 models on diverse benchmarks. All models are in thinking mode unless explicitly stated.

The optimizer state is sharded using an implementation of ZeRO-3 (Ren et al., 2021). For multi-pod training, we perform a data replica reduction over the data center network, using the Pathways approach of Barham et al. (2022). We use the single controller programming paradigm of JAX (Roberts et al., 2023) and Pathways, along with the GSPMD partitioner (Xu et al., 2021) and the MegaScale XLA compiler (XLA, 2019).

## 3 Instruction Tuning

Pre-trained models are turned into instruction-tuned models with a similar post-training approach as in Gemma 3. A significant difference is the addition of a thinking mode, where the model can output a reasoning trace before answering.

Data filtering. We carefully optimize the data used in post-training to maximize model performance. We filter examples that show certain personal information, unsafe or toxic model outputs, mistaken self-identification data, and duplicated examples. Including subsets of data that encourage better in-context attribution, hedging, and refusals to minimize hallucinations also improves performance on factuality metrics, without degrading model performance on other metrics.

PT versus IT formatting. All models share the same tokenizer, with some control tokens dedicated to IT formatting. A key difference is that PT models output an <eos> token at the end of generation, while IT models output <turn|> at the end of the generation. An example is given for IT in Table 11. Fine-tuning either model type thus requires adding their respective end tokens. We detail how to activate thinking and how models handle function calling in Table 11.

<table><tr><td rowspan="2"></td><td colspan="5">Gemma 4</td><td>Gemma 3</td></tr><tr><td>31B</td><td>26B-A4B</td><td>12B</td><td>E4B</td><td>E2B</td><td>27B</td></tr><tr><td>MMMU Pro</td><td>76.9</td><td>73.8</td><td>69.1</td><td>52.6</td><td>44.2</td><td>49.7</td></tr><tr><td>MATH-Vision</td><td>85.6</td><td>82.4</td><td>79.7</td><td>59.5</td><td>52.4</td><td>46.0</td></tr><tr><td>MedXPertQA MM</td><td>61.3</td><td>58.1</td><td>48.7</td><td>28.7</td><td>23.5</td><td>-</td></tr><tr><td>InfographicVQA</td><td>92.0</td><td>89.3</td><td>88.4</td><td>70.0</td><td>63.9</td><td>70.6</td></tr><tr><td>OmniDocBench 1.5 ↓</td><td>0.131</td><td>0.149</td><td>0.164</td><td>0.181</td><td>0.290</td><td>0.365</td></tr></table>

Table 6 | Gemma 4 models performance on vision benchmarks at different resolutions (thinking). We use the maximal supported resolution (1120 vision tokens) and report results with 280 vision tokens in Table 12. Gemma 3 27B is non-thinking and uses Pan & Scan.

## 4 Evaluation of final models

In this section, we evaluate the IT models over a series of automated benchmarks and human evaluations across a variety of domains, as well as static benchmarks such as MMLU Pro.

### 4.1 Human evaluation

We report the performance of our 31B and 26B-A4B models on Arena (Chiang et al., 2024) in blind side-by-side evaluations by human raters against other state-of-the-art models. We report Elo scores in Table 4. Gemma 4 31B is the top open model in the dense category, and both Gemma 4 31B and 26B-A4B show performance equal to much larger open models.

### 4.2 Static benchmarks

In Table 5, we show the performance of our final models across a variety of benchmarks compared to Gemma 3 27B. Gemma 4 31B is closest in size and significantly better across the board, while E2B roughly matches Gemma 3 27B performance with 10x less parameters. Table 6 shows the performance of Gemma 4 models on vision benchmarks, with E4B equaling or outperforming Gemma 3 27B on all evals. Tables 7 and 8 display the multilingual audio transcription and translation performance of E2B & E4B and of 12B respectively. Table 9 shows a leap on long-context capabilities between Gemma 3 27B and Gemma 4 models, with E4B outperforming Gemma 3 27B.

## 5 Responsibility, Safety, Security

As open models become central to enterprise infrastructure, provenance and security are paramount. Gemma 4 undergoes the same rigorous safety evaluations as Gemini models. Responsibility, safety, and security are of utmost importance in the development workflow, ensuring that these language models are designed from the ground up for responsible AI development.

### 5.1 Governance & Assessment

Our approach to assessing the benefits and risks of Gemma 4 reflects the foundation established in prior models, updated to account for its expanded multimodal capabilities. We maintain the belief that openness in AI can spread the benefits of these technologies across society, but this must be continuously evaluated against the risk of malicious uses that can cause individual and institutional harm (Weidinger et al., 2021).

Gemma 4 models were developed in partnership with internal safety and responsible AI teams. Releasing these models required careful scrutiny of the evolving risks associated with LLMs and an understanding of how models are deployed in the wild. While an open model shares innovation across the AI ecosystem, we remain committed to providing educational resources to users and monitoring downstream model usage.

<table><tr><td colspan="13">CoVoST (CorpusBLEU↑)</td></tr><tr><td></td><td>Params</td><td>Size</td><td>ja → en</td><td>de → en</td><td>fr → en</td><td>es → en</td><td>it → en</td><td>ru → en</td><td>zh → en</td><td>AVG</td><td></td><td></td></tr><tr><td>Gemma 4 E2B</td><td rowspan="2">305M</td><td rowspan="2">87 MB</td><td>21.4</td><td>39.2</td><td>39.2</td><td>43.2</td><td>40.8</td><td>46.4</td><td>17.9</td><td>35.4</td><td></td><td></td></tr><tr><td>Gemma 4 E4B</td><td>25.5</td><td>42.0</td><td>41.0</td><td>44.8</td><td>43.0</td><td>49.4</td><td>21.9</td><td>38.2</td><td></td><td></td></tr><tr><td>Gemma 3n E2B</td><td rowspan="2">680M</td><td rowspan="2">390 MB</td><td>17.7</td><td>36.5</td><td>35.7</td><td>39.9</td><td>38.5</td><td>39.2</td><td>13.9</td><td>31.6</td><td></td><td></td></tr><tr><td>Gemma 3n E4B</td><td>22.3</td><td>39.1</td><td>38.4</td><td>41.8</td><td>40.4</td><td>43.7</td><td>17.4</td><td>34.7</td><td></td><td></td></tr><tr><td colspan="13">FLEURS ASR (WER↓, * = CER↓)</td></tr><tr><td></td><td>en</td><td>ko*</td><td>ja*</td><td>de</td><td>fr</td><td>hi</td><td>es</td><td>it</td><td>pt-br</td><td>ru</td><td>ar</td><td>zh*</td><td>AVG</td></tr><tr><td>Gemma 4 E2B</td><td>0.080</td><td>0.066</td><td>0.107</td><td>0.076</td><td>0.101</td><td>0.101</td><td>0.042</td><td>0.041</td><td>0.056</td><td>0.084</td><td>0.143</td><td>0.187</td><td>0.090</td></tr><tr><td>Gemma 4 E4B</td><td>0.065</td><td>0.053</td><td>0.078</td><td>0.061</td><td>0.080</td><td>0.086</td><td>0.035</td><td>0.032</td><td>0.046</td><td>0.068</td><td>0.162</td><td>0.136</td><td>0.075</td></tr><tr><td>Gemma 3n E2B</td><td>0.076</td><td>0.101</td><td>0.163</td><td>0.079</td><td>0.130</td><td>0.106</td><td>0.051</td><td>0.044</td><td>0.067</td><td>0.112</td><td>0.131</td><td>0.235</td><td>0.108</td></tr><tr><td>Gemma 3n E4B</td><td>0.066</td><td>0.073</td><td>0.111</td><td>0.065</td><td>0.098</td><td>0.089</td><td>0.041</td><td>0.034</td><td>0.053</td><td>0.087</td><td>0.101</td><td>0.203</td><td>0.085</td></tr></table>

Table 7 | Audio performance for Gemma 4 and Gemma 3n models. Top: CoVoST (S2TT prompt: transcribe then translate). Bottom: FLEURS ASR (transcription). Compared to Gemma 3n of corresponding sizes, Gemma 4 achieves a 12% (E2B) / 10% (E4B) relative improvement on translation and a 17% (E2B) / 12% (E4B) relative improvement on transcription, despite a 78% reduction in on-disk audio encoder footprint (from 390 MB to 87 MB after quantization).

<table><tr><td colspan="6">FLEURS ASR (WER ↓, * = CER ↓)</td></tr><tr><td>en</td><td>ko*</td><td>ja*</td><td>de</td><td>fr</td><td></td></tr><tr><td>0.063</td><td>0.057</td><td>0.080</td><td>0.053</td><td>0.081</td><td></td></tr><tr><td>es</td><td>it</td><td>pt-br</td><td>ru</td><td>ar</td><td></td></tr><tr><td>0.038</td><td>0.030</td><td>0.047</td><td>0.068</td><td>0.070</td><td></td></tr><tr><td colspan="6">CoVoST (XX → EN, CorpusBLEU ↑)</td></tr><tr><td>ja</td><td>de</td><td>fr</td><td>es</td><td>it</td><td>ru</td></tr><tr><td>26.4</td><td>41.9</td><td>42.5</td><td>44.6</td><td>43.3</td><td>50.5</td></tr></table>

Table 8 | Audio performance of Gemma 4 12B model on supported languages, demonstrating that competitive audio-text performance can be achieved without a dedicated audio encoder.

### 5.2 Safety Policies and Train-Time Mitigations

A key pillar of Gemma's safety approach is aligning our fine-tuned models with Google's AI principles and safety policies. These policies aim to prevent our generative models from producing harmful content, specifically:

\- Content related to child sexual abuse material

(CSAM) and exploitation;

\- Dangerous content, e.g., promoting suicide, or instructing in activities that could cause real-world harm;

• Sexually explicit content;

\- Hate speech, e.g., dehumanizing members of protected groups;

\- Harassment, e.g., encouraging violence against people.

To mitigate these risks, Gemma 4 models underwent careful input data pre-processing and scrutiny. The training data was specifically filtered for the removal of certain personal information and other sensitive data to guard against privacy violations. Post-training evaluations and train-time mitigations were also implemented to align the model with our safety policies.

### 5.3 Safety Evaluations

We conduct rigorous automated and human evaluations to understand the potential harms our models might cause. For all areas of safety testing, we saw major improvements in every category of content safety relative to previous Gemma models. Overall, Gemma 4 models significantly outperform Gemma 3 and 3n models in improving safety, while keeping unjustified refusals low.

<table><tr><td rowspan="2">Benchmark</td><td rowspan="2">Metric</td><td rowspan="2">Context length</td><td colspan="5">Gemma 4</td><td>Gemma 3</td></tr><tr><td>31B</td><td>26B-A4B</td><td>12B</td><td>E4B</td><td>E2B</td><td>27B</td></tr><tr><td rowspan="2">RULER</td><td rowspan="2">Accuracy</td><td>32k</td><td>96.8</td><td>97.3</td><td>96.4</td><td>95.2</td><td>83.0</td><td>91.1</td></tr><tr><td>128k</td><td>96.4</td><td>89.8</td><td>91.2</td><td>86.6</td><td>70.4</td><td>66.0</td></tr><tr><td>LOFTText Retrieval</td><td>Recall@k</td><td>128k</td><td>79.5</td><td>66.3</td><td>66.4</td><td>58.5</td><td>50.5</td><td>8.6</td></tr><tr><td>GraphWalks</td><td>F1</td><td>&lt;128k</td><td>82.3</td><td>72.6</td><td>71.0</td><td>50.9</td><td>4.1</td><td>32.8</td></tr><tr><td rowspan="2">MTOB(eng→kgv)</td><td rowspan="2">chrF</td><td>~128k (Half book)</td><td>52.9</td><td>50.0</td><td>45.1</td><td>37.8</td><td>15.4</td><td>41.0</td></tr><tr><td>~256k (Full book)</td><td>54.3</td><td>48.9</td><td>41.9</td><td>-</td><td>-</td><td>-</td></tr><tr><td rowspan="2">MTOB(kgv→eng)</td><td rowspan="2">chrF</td><td>~128k (Half book)</td><td>48.6</td><td>45.0</td><td>37.3</td><td>34.6</td><td>28.2</td><td>31.2</td></tr><tr><td>~256k (Full book)</td><td>46.2</td><td>42.7</td><td>32.9</td><td>-</td><td>-</td><td>-</td></tr></table>

Table 9 | Long context performance of Gemma 3 and Gemma 4 models (without thinking).

Importantly, all testing was conducted without safety filters to accurately evaluate the model's inherent capabilities and behaviors. For both text-to-text and image-to-text modalities, and across all model sizes, the models produced minimal policy violations. We balance development speed with targeted safety testing, upholding the commitments laid out in our Frontier Safety Framework (Google DeepMind, 2024).

### 5.4 Ethical Considerations and Risk Mitigation

The development of LLMs introduces specific ethical considerations. In making Gemma 4, we focused heavily on:

\- Bias and Fairness: LLMs trained on large-scale text and image data can reflect embedded sociocultural biases. We encourage developers to perform continuous monitoring (using evaluation metrics and human review) and explore debiasing techniques during model fine-tuning.

\- Misinformation and Misuse: LLMs can be misused to generate false or misleading text. We provide technical limitations, developer education, and guidelines for responsible use within the Responsible Generative AI Toolkit to mitigate malicious applications.

\- Privacy Considerations: While our training datasets were filtered to remove certain personal information and other sensitive data, developers are strongly encouraged to adhere to local privacy regulations and implement privacy-preserving techniques in their applications.

### 5.5 Our Approach to Responsible Open Models

Designing safe, secure, and responsible applications requires a system-level approach that mitigates risks associated with specific use cases and environments. We provide guidelines, mechanisms, and safeguards for content safety, and encourage developers to implement appropriate configurations based on their product policies. We will continue to adopt safety mitigations proportionate to potential risks, sharing these models with the community only when confident that the benefits significantly outweigh foreseeable risks.

## 6 Discussion and Conclusion

In this technical report, we presented Gemma 4, an open-weight model family featuring multimodal dense and MoE architectures designed for varied hardware environments. Gemma 4 models come with a thinking mode in which they generate reasoning traces prior to responding, improving overall performance. We introduced a unified, encoder-free architecture that processes raw audio and image patches. We also alleviated long-context memory limitations via better local-to-global attention ratios, positional encoding, and KV cache sharing. We increased the overall compute efficiency via QAT and memory efficiency via MTP drafters. Gemma 4 models demonstrate a leap in performance compared to Gemma 3 across benchmarks, and human evaluations demonstrate that Gemma 4 performs comparably to significantly larger open models, providing a scalable foundation for edge deployment and reasoning while supporting open research.

## References

J. L. Ba, J. R. Kiros, and G. E. Hinton. Layer normalization. arXiv preprint arXiv:1607.06450, 2016.

F. Barbero, A. Vitvitskyi, C. Perivolaropoulos, R. Pascanu, and P. Veličković. Round and round we go! what makes rotary positional encodings useful? In The Thirteenth International Conference on Learning Representations, 2025.

P. Barham, A. Chowdhery, J. Dean, S. Ghemawat, S. Hand, D. Hurt, M. Isard, H. Lim, R. Pang, S. Roy, B. Saeta, P. Schuh, R. Sepassi, L. E. Shafey, C. A. Thekkath, and Y. Wu. Pathways: Asynchronous distributed dataflow for ml, 2022.

V. Barres, H. Dong, S. Ray, X. Si, and K. Narasimhan. $\tau^{2}$ -bench: Evaluating conversational agents in a dual-control environment, 2025.

W.-L. Chiang, L. Zheng, Y. Sheng, A. N. Angelopoulos, T. Li, D. Li, H. Zhang, B. Zhu, M. Jordan, J. E. Gonzalez, and I. Stoica. Chatbot arena: An open platform for evaluating llms by human preference, 2024.

A. Conneau, M. Ma, S. Khanuja, Y. Zhang, V. Axelrod, S. Dalmia, J. Riesa, C. Rivera, and A. Bapna. Fleurs: Few-shot learning evaluation of universal representations of speech. In 2022 IEEE Spoken Language Technology Workshop (SLT), pages 798–805. IEEE, 2023.

A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani,

M. Minderer, G. Heigold, S. Gelly, J. Uszkoreit, and N. Houlsby. An image is worth 16x16 words: Transformers for image recognition at scale. In ICLR, 2021.

C. for AI Safety et al. A benchmark of expert-level academic questions to assess ai capabilities. Nature, 649(8099):1139–1146, 2026.

Gemini Team. Gemini 2.5: Pushing the frontier with advanced reasoning, multimodality, long context, and next generation agentic capabilities. arXiv preprint arXiv:2507.06261, 2025.

Gemma Team. Gemma: Open models based on gemini research and technology, 2024a.

Gemma Team. Gemma 2: Improving open language models at a practical size. arXiv preprint arXiv:2408.00118, 2024b.

Gemma Team. Gemma 3: Technical report. arXiv preprint arXiv:2503.19786, 2025a.

Gemma Team. Gemma 3n. https://deepmind.google/models/gemma/gemma-3n/, 2025b.

Google DeepMind. Introducing the frontier safety framework. https://deepmind.google/blog/introducing-the-frontier-safety-framework/, 2024.

A. Gulati, J. Qin, C.-C. Chiu, N. Parmar, Y. Zhang, J. Yu, W. Han, S. Wang, Z. Zhang, Y. Wu, et al. Conformer: Convolution-augmented transformer for speech recognition. arXiv preprint arXiv:2005.08100, 2020.

A. Henry, P. R. Dachapally, S. S. Pawar, and Y. Chen. Query-key normalization for transformers. In Findings of the Association for Computational Linguistics: EMNLP 2020, pages 4246–4253, 2020.

B. Heo, S. Park, D. Han, and S. Yun. Rotary position embedding for vision transformer. In European Conference on Computer Vision, pages 289–305. Springer, 2024.

C.-P. Hsieh, S. Sun, S. Kriman, S. Acharya, D. Rekesh, F. Jia, Y. Zhang, and B. Ginsburg. Ruler: What's the real context size of your

long-context language models? arXiv preprint arXiv:2404.06654, 2024.

B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko. Quantization and training of neural networks for efficient integer-arithmetic-only inference. In CVPR, 2018.

R. A. Jacobs, M. I. Jordan, S. J. Nowlan, and G. E. Hinton. Adaptive mixtures of local experts. Neural Computation, 3:79–87, 1991.

N. Jain, A. Gu, W.-D. Li, F. Yan, T. Zhang, S. Wang, A. Solar-Lezama, K. Sen, and I. Stoica. Live-codebench: Holistic and contamination free evaluation of large language models for code. In International Conference on Learning Representations, volume 2025, pages 58791–58831, 2025.

A. Kayyam, A. M. Gopal, and M. A. Lewis. Do transformers need three projections? systematic study of qkv variants. arXiv preprint arXiv:2606.04032, 2026.

M. Kazemi, B. Fatemi, H. Bansal, J. Palowitch, C. Anastasiou, S. V. Mehta, L. K. Jain, V. Aglietti, D. Jindal, P. Chen, et al. Big-bench extra hard. arXiv preprint arXiv:2502.19187, 2025.

T. Kudo and J. Richardson. SentencePiece: A simple and language independent subword tokenizer and detokenizer for neural text processing. 2018.

J. Lee, A. Chen, Z. Dai, D. Dua, D. S. Sachan, M. Boratko, Y. Luan, S. M. R. Arnold, V. Perot, S. Dalmia, H. Hu, X. Lin, P. Pasupat, A. Amini, J. R. Cole, S. Riedel, I. Naim, M.-W. Chang, and K. Guu. Can long-context language models subsume retrieval, rag, sql, and more? ArXiv, 2024.

Y. Leviathan, M. Kalman, and Y. Matias. Fast inference from transformers via speculative decoding. In Proceedings of the 40th International Conference on Machine Learning, ICML'23. JMLR.org, 2023.

Y. Li, F. Wei, C. Zhang, and H. Zhang. EAGLE: Speculative sampling requires rethinking feature uncertainty. In International Conference on Machine Learning, 2024.

M. Mathew, V. Bagal, R. Tito, D. Karatzas, E. Valveny, and C. Jawahar. Infographicvqa. In WACV, 2022.

M. A. Merrill, A. G. Shaw, N. Carlini, B. Li, H. Raj, I. Bercovich, L. Shi, J. Y. Shin, T. Wal-she, E. K. Buchanan, et al. Terminal-bench: Benchmarking agents on hard, realistic tasks in command line interfaces. arXiv preprint arXiv:2601.11868, 2026.

OpenAI. Openai o1 system card. arXiv preprint arXiv:2412.16720, 2024.

OpenAI. GraphWalks dataset, 2025.

L. Ouyang, Y. Qu, H. Zhou, J. Zhu, R. Zhang, Q. Lin, B. Wang, Z. Zhao, M. Jiang, X. Zhao, et al. Omnidocbench: Benchmarking diverse pdf document parsing with comprehensive annotations. In Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, pages 24838–24848, 2025.

L. Phan, A. Gatti, Z. Han, N. Li, J. Hu, H. Zhang, C. B. C. Zhang, M. Shaaban, J. Ling, S. Shi, et al. Humanity's last exam. arXiv preprint arXiv:2501.14249, 2025.

V. Pyatkin, S. Malik, V. Graf, H. Ivison, S. Huang, P. Dasigi, N. Lambert, and H. Hajishirzi. Generalizing verifiable instruction following. Advances in Neural Information Processing Systems, 38, 2026.

D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman. Gpqa: A graduate-level google-proof q&a benchmark. ArXiv, abs/2311.12022, 2023.

J. Ren, S. Rajbhandari, R. Y. Aminabadi, O. Ruwase, S. Yang, M. Zhang, D. Li, and Y. He. Zero-offload: Democratizing billion-scale model training. In USENIX, 2021.

A. Roberts, H. W. Chung, G. Mishra, A. Levskaya, J. Bradbury, D. Andor, S. Narang, B. Lester, C. Gaffney, A. Mohiuddin, et al. Scaling up models and data with t5x and seqio. JMLR, 2023.

N. Shazeer. Fast transformer decoding: One writehead is all you need. CoRR, abs/1911.02150, 2019.

G. Tanzer, M. Suzgun, E. Visser, D. Jurafsky, and L. Melas-Kyriazi. A benchmark for learning to translate a new language from one grammar book. In The Twelfth International Conference on Learning Representations, 2024.

K. Team, T. Bai, Y. Bai, Y. Bao, S. Cai, Y. Cao, Y. Charles, H. Che, C. Chen, G. Chen, et al. Kimi k2. 5: Visual agentic intelligence. arXiv preprint arXiv:2602.02276, 2026.

Q. Team. Qwen3. 5-omni technical report. arXiv preprint arXiv:2604.15804, 2026.

M. Tian, L. Gao, S. D. Zhang, X. Chen, C. Fan, X. Guo, R. Haas, P. Ji, K. Krongchon, Y. Li, et al. Scicode: A research coding benchmark curated by scientists. Advances in Neural Information Processing Systems, 37:30624–30650, 2024.

A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin. Attention is all you need. 2017.

K. Vodrahalli, S. Ontanon, N. Tripuraneni, K. Xu, S. Jain, R. Shivanna, J. Hui, N. Dikkala, M. Kazemi, B. Fatemi, et al. Michelangelo: Long context evaluations beyond haystacks via latent structure queries. arXiv preprint arXiv:2409.12640, 2024.

C. Wang, J. Pino, A. Wu, and J. Gu. Covost: A diverse multilingual speech-to-text translation corpus. In Proceedings of the Twelfth Language Resources and Evaluation Conference, pages 4197–4203, 2020.

K. Wang, J. Pan, W. Shi, Z. Lu, H. Ren, A. Zhou, M. Zhan, and H. Li. Measuring multimodal mathematical reasoning with math-vision dataset. Advances in Neural Information Processing Systems, 37:95095–95169, 2024a.

Y. Wang, X. Ma, G. Zhang, Y. Ni, A. Chandra, S. Guo, W. Ren, A. Arulraj, X. He, Z. Jiang, et al. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. In NeurIPS, 2024b.

L. Weidinger, J. Mellor, M. Rauh, C. Griffin, J. Uesato, P.-S. Huang, M. Cheng, M. Glaese, B. Balle, A. Kasirzadeh, Z. Kenton, S. Brown, W. Hawkins, T. Stepleton, C. Biles, A. Birhane,

J. Haas, L. Rimell, L. A. Hendricks, W. Isaac, S. Legassick, G. Irving, and I. Gabriel. Ethical and social risks of harm from language models, 2021.

B. Xiao, B. Xia, B. Yang, B. Gao, B. Shen, C. Zhang, C. He, C. Lou, F. Luo, G. Wang, et al. Mimo-v2-flash technical report. arXiv preprint arXiv:2601.02780, 2026.

XLA. Xla: Optimizing compiler for tensorflow, 2019.

A. Xu, B. Lin, B. Xue, B. Wang, B. Xu, B. Wu, B. Zhang, C. Lin, C. Dong, C. Ling, et al. Deepseek-v4: Towards highly efficient million-token context intelligence. arXiv preprint arXiv:2606.19348, 2026.

Y. Xu, H. Lee, D. Chen, B. A. Hechtman, Y. Huang, R. Joshi, M. Krikun, D. Lepikhin, A. Ly, M. Maggioni, R. Pang, N. Shazeer, S. Wang, T. Wang, Y. Wu, and Z. Chen. GSPMD: general and scalable parallelization for ML computation graphs. 2021.

X. Yue, T. Zheng, Y. Ni, Y. Wang, K. Zhang, S. Tong, Y. Sun, B. Yu, G. Zhang, H. Sun, et al. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. In Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pages 15134–15186, 2025.

A. Zeng, X. Lv, Z. Hou, Z. Du, Q. Zheng, B. Chen, D. Yin, C. Ge, C. Huang, C. Xie, et al. Glm-5: from vibe coding to agentic engineering. arXiv preprint arXiv:2602.15763, 2026.

B. Zhang and R. Sennrich. Root mean square layer normalization. 2019.

Y. Zhang, W. Han, J. Qin, Y. Wang, A. Bapna, Z. Chen, N. Chen, B. Li, V. Axelrod, G. Wang, et al. Google usm: Scaling automatic speech recognition beyond 100 languages. arXiv preprint arXiv:2303.01037, 2023.

J. Zhou, T. Lu, S. Mishra, S. Brahma, S. Basu, Y. Luan, D. Zhou, and L. Hou. Instruction-following evaluation for large language models. arXiv preprint arXiv:2311.07911, 2023.

Y. Zuo, S. Qu, Y. Li, Z. Chen, X. Zhu, E. Hua, K. Zhang, N. Ding, and B. Zhou. Medx-pertqa: Benchmarking expert-level medical reasoning and understanding. arXiv preprint arXiv:2501.18362, 2025.

## Core contributors

Sherif El Abd
Vaibhav Aggarwal
Robin Algayres
Alek Andreev
Olivier Bachem
Ian Ballantyne
Cormac Brick
Victor Cărbune
Michelle Casbon
Mayank Chaturvedi
Aditya Chawla
Victor Cotruta
Alice Coucke
Phil Culliton
Robert Dadashi
Lucas Dixon
Mohamed Elhawaty
Utku Evci
Clément Farabet
Johan Ferret
Filippo Galgani
Sertan Girgin
Jean-Bastien Grill
Maarten Grootendorst
Jiaxian Guo
Cassidy Hardin

## Contributors

Nicolas Aagnes
Abdelrahman Abdelhamed
Jakub Adamek
Shivani Agrawal
Shubham Agrawal
Ibrahim Alabdulmohsin
Jean Baptiste Alayrac
Uri Alon
Chandramouli Amarnath
Ankesh Anand
Chrysovalantis Anastasiou
Setareh Ariafar
François-Xavier Aubet
Kyriakos Axiotis
Federico Barbero
Joelle Barral

Yanzhang He
Steven M. Hernandez
Omri Homburger
Léonard Hussenot
Juyeong Ji
Armand Joulin
Aishwarya Kamath
Parnian Kassraie
Olivier Lacombe
Preethi Lahoti
Gaël Liu
Gus Martins
Luciano Martins
Tatiana Matejovicova
Ramona Merhej
Nikola Momchev
Sneha Mondal
Ryan Mullins
Sindhu Raghuram Panyam
Shreya Pathak
Sarah Perrin
André Susano Pinto
Etienne Pot
Angéline Pouget
Alexandre Ramé
Sabela Ramos

Alexei Bendebury
Urs Bergmann
Stanley Bileschi
Kat Black
Mathieu Blondel
Sebastian Borgeaud
Arthur Bražinskas
Ryan Burnell
Robert Busa-Fekete
Mu Cai
Daniele Calandriello
Glenn Cameron
Charlotte Caucheteux
Rahma Chaabouni
Garima Chadha
Jetha Chan

Douglas Reid
David Rim
Morgane Rivière
Karsten Roth
Louis Rouillard
Omar Sanseviero
Pier Giuseppe Sessa
Shane Settle
Danila Sinopalnikov
Sara Smoot
Piotr Stanczyk
Andreas Steiner
Lawrence Stewart
Ilya Tolstikhin
Michael Tschannen
Anton Tsitsulin
Nino Vieillard
Renjie Wu
Pingmei Xu
Haichuan Yang
Edouard Yvinec
Biao Zhang
Li Zhang
Joe Zou

Blake Jianhang Chen
Jesse Chen
Lin Chen
Xu Chen
Derek Cheng
Tzu-hsiang Chien
Nikolai Chinaev
Yi Chou
Zhaohui Chu
Benjamin Coleman
Pooja Consul
Sam Conway-Rahman
Scott Crowell
Dylan Cutler
Vivek Dani
Samira Daruki

Anil Das
Daniel Deutsch
Nishanth Dikkala
Li Ding
Qiuhan Ding
Shenil Dodhia
Konstantin Donhauser
Tulsee Doshi
Anca Dragan
Alex Druinsky
Sahil Dua
Zoltan Egyed
Danielle Eisenbud
Daniel Eppens
Cindy Fan
Bahare Fatemi
Yassir Fathullah
Vlad Feinberg
Milen Ferev
Sebastian Flennerhag
Takumi Fujimoto
João Gabriel Oliveira
Isaac Galatzer-Levy
João Gante
Simon Geisler
Soham Ghosal
Antonious M. Girgis
Tamara von Glehn
Alec Go
Alhaad Gokhale
Alex Grills
Yiming Gu
Mayank Gupta
Pramod Gupta
Guru Guruganesh
Raia Hadsell
Hamza Harkous
Jitendra Harlalka
Demis Hassabis
Anja Hauth
Joe Heyward
Arian Hosseini
Chih-Yang Hsia
I-Hung Hsu
Xiaopeng Huang
Yangsibo Huang
Kevin Hui
Adrian Hutter
Te I

Fotis Iliopoulos
Advait Jain
Ganesh Jawahar
Ziwei Ji
Qilin Jin
Melvin Johnson
Kandarp Joshi
Arun Kandoor
Wang-Cheng Kang
Koray Kavukcuoglu
Mehran Kazemi
Kathleen Kenealy
Amr Khalifa
Phoebe Kirk
Ivan Korotkov
Suraj Kothawade
Vitaly Kovalev
Neel Kovelamudi
Adam Kraft
Ravin Kumar
Vivek Kumar
Harish Kuppam
Justin Lannin
Chen-Yu Lee
Seungji Lee
Dmitry Lepikhin
Alon Levkovitch
Dongdong Li
Qiujia Li
Valentin Liévin
Ethan Lin
Ziqian Lin
Casper Liu
Tianlin Liu
Tianqi Liu
Xin Liu
Ivan Lobov
Mayank Lunayach
Min Ma
Gagan Madan
Andrii Maksai
Eric Malmi
Michal Matuszak
Daniel McDuff
Gaurav Menghani
Maciej Mikuła
Daniil Mirylenka
Karolis Misiunas
Vedant Misra

Andreea Mitran
Kareem Mohamed
Maksim Mukha
Eric Noland
James O'Donnell
Brendan O'Donoghue
Kate Olszewska
Bernett Orlando
Wanqiong Pan
Rina Panigrahy
Unnati Parekh
Nicolas Perez-Nieves
Chunjong Park
Eric Paskie
Liqian Peng
Bryce Petrini
Slav Petrov
Jonas Pfeiffer
Bilal Piot
Martyna Plomecka
Siim Poder
Octavio Ponce
Arijit Pramanik
David Racz
Anish Rajan
Michelle Ramanovich
Anand Rao
Marvin Ritter
Vitor Rodrigues
Evan Rosen
Mikołaj Rybiński
Noveen Sachdeva
Michaël E. Sander
Rohit Sathyanarayana
Sagar Savla
Samuel Schmidgall
Tal Schuster
George Scrivener
Benoit Seguin
Andrew Sellergren
Aliaksei Severyn
Izhak Shafran
Dhruv Shah
Bobak Shahriari
Yuan Shangguan
Ashish Shenoy
Pradeep Shenoy
Rakesh Shivanna
Pauline Sho

<table><tr><td>Lucas Spangher</td><td>Petar Veličković</td><td>Jun Yan</td></tr><tr><td>Wojciech Stokowiec</td><td>Malini Pooni Venkat</td><td>Antoine Yang</td></tr><tr><td>Tim Strother</td><td>Sagar Gubbi Venkatesh</td><td>Lin Yang</td></tr><tr><td>Yao Su</td><td>Vidya Venkiteswaran</td><td>Ming-Hsuan Yang</td></tr><tr><td>Yinghao Sun</td><td>Francesco Visin</td><td>Ziyu Ying</td></tr><tr><td>Mukund Sundararajan</td><td>Alex Vitvitskyi</td><td>Jae Hyeon Yoo</td></tr><tr><td>Andrea Tacchetti</td><td>Kiran Vodrahalli</td><td>Morteza Zadimoghaddam</td></tr><tr><td>Mor Hazan Taege</td><td>Weiyi Wang</td><td>Sajjad Zafar</td></tr><tr><td>Pouya Tafti</td><td>Xin Wang</td><td>Fred Zhang</td></tr><tr><td>Jean Tarbouriech</td><td>Tris Warkentin</td><td>Jiageng Zhang</td></tr><tr><td>Chetan Tekur</td><td>Jan Wassenberg</td><td>Jianyi Zhang</td></tr><tr><td>Shantanu Thakoor</td><td>John Wieting</td><td>Xiaofan Zhang</td></tr><tr><td>Rahul Thapa</td><td>Cindy Wu</td><td>Chao Zhao</td></tr><tr><td>Madeleine Traverse</td><td>Lechao Xiao</td><td>David Zhou</td></tr><tr><td>Lenart Treven</td><td>Hao Xu</td><td>Chen Zou</td></tr><tr><td>Tao Tu</td><td>Yuhui Xu</td><td></td></tr><tr><td>Chien Te Tung</td><td>Fuzhao Xue</td><td></td></tr><tr><td>Çağlar Ünlü</td><td>Arun Yadav</td><td></td></tr></table>

572x1024 pixels (1:1.79)

## Appendix

Conversation format. We give an example of a conversation including thinking, function definition and function calling in Table 11.

Vision. We detail the vision encoder architecture in Table 10. We then illustrate how images are resized before being fed to the vision encoder in Figure 2, and detail the resizing algorithm in Algorithm 1. We display the vision benchmark scores of Gemma 4 models at low resolution ( $N_{max} = 280$ ) in Table 12.

<table><tr><td>Total Params</td><td> $d_{model}$ </td><td> $d_{MLP}$ </td><td> $N_{heads}$ </td><td> $N_{layers}$ </td></tr><tr><td>550M</td><td>1152</td><td>4304</td><td>16</td><td>27</td></tr><tr><td>150M</td><td>768</td><td>3072</td><td>12</td><td>16</td></tr></table>

Table 10 | Vision encoder architecture.

![](images/9c4e33fba27731010edbe7a642a57966e52c88a7c1cc5e7827612952012c962b.webp)  
mostly aspect-preserving resize  
k=3, sl=10, ps=16

![](images/94c272ec058a6e89c2368c280e42f228648cdecf5b1fad7f0a7fe007589a3854.webp)  
96x192 pixels (1:2)  
8 tokens = 72 patches

Figure 2 | Image resizing. Here we use patch_size=16, pooling_kernel_size=3, max_soft_tokens=10. The image is thus first resized to $2 \times 4$ pooled patches (each of size $48px \times 48px$ ), which is the closest match that results in a sequence length below the targeted 10. The 72 patches (each of size $16px \times 16px$ ) are then processed by the vision encoder, the vision encoder representations are pooled $3 \times 3$, and the resulting 8 soft tokens are processed by the LLM backbone.

<div class="mineru-algorithm" style="white-space: pre-wrap; font-family:monospace;">
Algorithm 1 Aspect-Ratio Preserving Image Resizing (see also Figure 2)

Require: Image  $I \in R^{H \times W \times C}$, patch size p, max tokens  $N_{max}$, pooling kernel size k

1:  $m \leftarrow k \cdot p$ 

2:  $T \leftarrow N_{max} \cdot m^{2}$ 

3:  $f \leftarrow \sqrt{T/(H \cdot W)}$ 

4:  $H_{ideal} \leftarrow f \cdot H$ 

5:  $W_{ideal} \leftarrow f \cdot W$ 

6:  $H_{target} \leftarrow \lfloor H_{ideal}/m \rfloor \cdot m$ 

7:  $W_{target} \leftarrow \lfloor W_{ideal}/m \rfloor \cdot m$ 

8:  $I_{resized} \leftarrow BicubicResize(I, H_{target}, W_{target})$ 

9: return  $I_{resized}$
</div>

```txt
Context Formatting
Thinking toggle <|think|>
Function declaration <|tool>declaration:...<tool|>
Function call <|tool_call>call:...<tool_call|>
Thinking trace <|channel>thought ...<channel|>
System turn <|turn>system
User turn <|turn>user
Model turn <|turn>model
End of turn <turn|>
Example of discussion:
```

```txt
Toggle thinking mode.
Declare function.
User: I want you to book a train ticket for me.
Model: <...> Where would you like to go?
User: To Rome.
Model: <...> Looking for available tickets: <function call>
```

```textproto
Model input:
[BOS]
<|turn>system
<|think|>

<|tool>declaration:search_train{...}<tool|><turn|>

<|turn>user
I want you to book a train ticket for me.<turn|>

<|turn>model
<|channel>thought ...<channel|>Where would you like to go?<turn|>
<|turn>user
To Rome.<turn|>
<|turn>model

Model output:
<|channel>thought ...<channel|>Looking for available tickets:
<|tool_call>call:search_train{from:<|\"|>Athens<|\"|>,to:<|\"|>Rome<|\"|>}
<tool_call|><turn|>
```  
Table 11 | Formatting for Gemma IT models. Explicitly add the [BOS] token after tokenization, or use the add_bos=True option in the tokenizer. Do not tokenize the text "[BOS]". Add <|think|> in a leading system turn to activate the thinking mode. Check the official documentation for the function declaration and function calling syntax, as well as more advanced examples.

<table><tr><td rowspan="2"></td><td colspan="5">Gemma 4</td></tr><tr><td>31B</td><td>26B-A4B</td><td>12B</td><td>E4B</td><td>E2B</td></tr><tr><td>MMMU Pro</td><td>75.8</td><td>73.2</td><td>67.7</td><td>51.4</td><td>43.2</td></tr><tr><td>MATH-Vision</td><td>83.4</td><td>80.3</td><td>76.7</td><td>59.2</td><td>53.0</td></tr><tr><td>MedXPertQA MM</td><td>60.7</td><td>55.7</td><td>47.4</td><td>28.7</td><td>22.5</td></tr><tr><td>InfographicVQA</td><td>82.8</td><td>77.8</td><td>58.7</td><td>54.8</td><td>44.6</td></tr><tr><td>OmniDocBench 1.5 ↓</td><td>0.201</td><td>0.269</td><td>0.408</td><td>0.307</td><td>0.496</td></tr></table>

Table 12 | Gemma 4 models performance on vision benchmarks at resolution $N_{max} = 280$ (thinking).
