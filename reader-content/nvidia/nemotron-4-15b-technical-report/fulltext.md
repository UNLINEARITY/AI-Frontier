---
id: nvidia:nemotron-4-15b-technical-report
title: Nemotron-4 15B Technical Report
source_url: https://arxiv.org/abs/2402.16819
source_sha256: 7505632c42d8e208f6ffe59659d775643c4865570b20d6335f0511227f99bf06
ocr_sha256: 17110a6c200a92b8663a3b07706a6f29162fd95ed7a6d46c04df64cab5d6a522
---

# Nemotron-4 15B Technical Report

Jupinder Parmar\* Shrimai Prabhumoye\* Joseph Jennings\* Mostofa Patwary\*

Sandeep Subramanian $^{\dagger}$ Dan Su Chen Zhu Deepak Narayanan Aastha Jhunjhunwala Ayush Dattagupta Vibhu Jawa Jiwei Liu Ameya Mahabaleshwarkar Osvald Nitski Annika Brundyn James Maki Miguel Martinez Jiaxuan You John Kamalu Patrick LeGresley Denys Fridman Jared Casper Ashwath Aithal Oleksii Kuchaiev Mohammad Shoeybi Jonathan Cohen Bryan Catanzaro

NVIDIA

\*Equal contribution, corresponding authors: {jupinderp,sprabhumoye,jjennings,mpatwary}@nvidia.com.

†Work done while at NVIDIA.

## Abstract

We introduce Nemotron-4 15B, a 15-billion-parameter large multilingual language model trained on 8 trillion text tokens. Nemotron-4 15B demonstrates strong performance when assessed on English, multilingual, and coding tasks: it outperforms all existing similarly-sized open models on 4 out of 7 downstream evaluation areas and achieves competitive performance to the leading open models in the remaining ones. Specifically, Nemotron-4 15B exhibits the best multilingual capabilities of all similarly-sized models, even outperforming models over four times larger and those explicitly specialized for multilingual tasks.

## 1 Introduction

Recently published efforts (Hoffmann et al., 2022; Touvron et al., 2023a,b; Yang et al., 2023; Jiang et al., 2023) in language model pre-training have been inspired by Chinchilla scaling laws (Hoffmann et al., 2022), which argue for scaling data along with model size given a fixed compute budget, compared to past work that only scaled the size of the model (Kaplan et al., 2020; Brown et al., 2020; Smith et al., 2022; Rae et al., 2022; Scao et al., 2023). For example, (Hoffmann et al., 2022) shows that given two roughly IsoFLOP GPT models with a similar data distribution, a 65-billion-parameter model on 1.4 trillion tokens and a 280-billion-parameter model on 300 billion tokens, the 65B model has better accuracy on downstream tasks.

This trade-off of allocating compute towards training on more data as opposed to increasing model size is particularly appealing from an inference perspective, reducing latency and the amount of compute needed to serve models. As a consequence, a major focus of language modeling training efforts has shifted to collecting high-quality multi-trillion token datasets from public sources such as Common Crawl. We continue this trend by introducing Nemotron-4 15B which was trained on 8 trillion tokens of English, multilingual,

![](images/3be0e72cea468449759fdaa529fa17ef496a459555856e464a1d3765d81c8c55.webp)

![](images/17b76196cd708caeebf5a40bdaf577b63d384ddc0e7889599db0eef816bccdf8.webp)  
Figure 1: Comparison of Nemotron-4 15B across seven evaluation areas against similarly sized models. The composition of tasks that form each evaluation area can be found, along with more detailed evaluation results, in Section 3  
and coding text and was developed to be the best general-purpose large language model (LLM) that can fit on a single NVIDIA A100 or H100 GPU.

As demonstrated in Figure 1, Nemotron-4 15B exhibits high downstream accuracies across a wide range of English, code, and multilingual evaluation areas. In comparison to leading similarly-sized, open models we show that Nemotron-4 15B is significantly better than LLaMA-2 34B (Touvron et al., 2023b), which has over twice the number of parameters, and is better than Mistral 7B (Jiang et al., 2023) on all English evaluation areas. Additionally, Nemotron-4 15B achieves competitive accuracies to QWEN 14B (Bai et al., 2023) and Gemma 7B (Gemma Team, 2024). In a comparison across a wide range of programming languages, we find that Nemotron-4 15B achieves better average accuracy, and in particular on low-resource programming languages, than Starcoder (Li et al., 2023), a code-specific model, and Mistral 7B. As Nemotron-4 15B was trained on significant amount of multilingual data, it is currently the state-of-the-art general purpose model in its size class on all multilingual benchmarks. We find that Nemotron-4 is better than PALM 62B-Cont (Slav Petrov and et al., 2023), and also outperforms multilingual-specific models such as XGLM (Lin et al., 2022) and mGPT (Shliazhko et al., 2022).

<table><tr><td>Number of transformer layers</td><td>Hidden dimension</td><td>Number of attention heads</td><td>Number of KV heads</td><td>Sequence length</td><td>Vocabulary size</td></tr><tr><td>32</td><td>6144</td><td>48</td><td>8</td><td>4096</td><td>256,000</td></tr></table>

Table 1: Key hyper-parameters affecting size of Nemotron-4 15B.

## 2 Architecture Details

Nemotron-4 uses a standard decoder-only Transformer architecture (Vaswani et al., 2017), with causal attention masks. Exact hyper-parameters affecting size are shown in Table 1. Nemotron-4 has 3.2 billion embedding parameters and 12.5 billion non-embedding parameters. We use Rotary Position Embeddings (RoPE) (Su et al., 2021), SentencePiece tokenizer (Kudo and Richardson, 2018), squared ReLU activations in the MLP layers, no bias terms, dropout rate of zero, and untied input-output embeddings. We use grouped query attention (GQA) (Ainslie et al., 2023) for faster inference and lower memory footprint.

![](images/07f37501e786426fe75aa896a8fad4ca125a97e03b410259e51979a17cd4c829.webp)  
Figure 2: Data composition of the English tokens used for pre-training

Data. We train Nemotron-4 15B on a pre-training dataset consisting of 8 trillion tokens. At a high-level, the data blend is split into three different types of data: English natural language data (70%), multilingual natural language data (15%), and source-code data (15%).

The English corpus consists of curated documents from a variety of sources and domains including web documents, news articles, scientific papers, books, etc and the distribution used in our pre-training set is highlighted in Figure 2. The code and multilingual data consists of a diverse set of natural and programming languages. We find that appropriately sampling tokens from these languages is key to strong accuracies in these domains. We share the distributions used for both code and multilingual tokens in our pre-training dataset in Figure 3 and Figure 4 respectively.

In constructing the pre-training corpus, we remove any possible duplicates via document-level exact and near-deduplication (Jennings et al., 2023). We additionally applied document-level quality filtering across our corpus using a language-model based filtering approach similar to (Wenzek et al., 2019) in addition to a series of heuristic filters as described in (Rae et al., 2022) and (Raffel et al., 2020).

We train a BPE tokenizer in SentencePiece (Kudo and Richardson, 2018) on data that is randomly sampled from the final 8T token dataset. To have better coverage of low-resource languages in the tokenizer, we upsample non-English data relative to the final training dataset distribution. Our tokenizer preserves whitespaces (including leading and trailing ones), splits numbers into their individual digits (Chowdhery et al., 2022), and relies on byte-level backoff to handle unknown character sequences. The final vocabulary size is 256,000 tokens.

![](images/77b634974137135e5e447b215a127ff151c28b531d0563b536c6a7556fe395d1.webp)  
Figure 3: Data distribution of the 43 programming languages used for pre-training. The number within each bar indicates the percent of the overall code distribution that an individual language comprises.

Pre-training. Nemotron-4 was trained using 384 DGX H100 nodes; each node contains 8 H100 80GB SXM5 GPUs based on the NVIDIA Hopper architecture (NVIDIA, 2022). Each H100 GPU has a peak throughput of 989 teraFLOP/s when doing 16-bit floating point (bfloat16) arithmetic without sparsity. Within each node, GPUs are connected by NVLink and NVSwitch (nvl); the GPU-to-GPU bandwidth is 900 GB/s (450 GB/s in each direction). Each node has 8 NVIDIA Mellanox 400 Gbps HDR InfiniBand Host Channel Adapters (HCAs) for inter-node communication.

We used a combination of 8-way tensor parallelism (Shoeybi et al., 2019) and data parallelism to train the model; we also use a distributed optimizer to shard the optimizer state over the data-parallel replicas. The degree of data parallelism was varied from 96 to 384 as the batch size was ramped up. Table 2 summarizes the 3 stages of batch size ramp, and includes the per-iteration time and model FLOP/s utilization (MFU) (Chowdhery et al., 2022; Korthikanti et al., 2022). MFU quantifies how efficiently the GPUs are utilized in model training. Training was completed in approximately 13 calendar days.

<table><tr><td>Data-parallel size</td><td>GPUs</td><td>Iteration time (secs)</td><td>MFU (%)</td><td>Batch size</td><td>Tokens (B)</td><td>Time (days)</td></tr><tr><td>96</td><td>768</td><td>0.57</td><td>34.3</td><td>384</td><td>200</td><td>0.8</td></tr><tr><td>192</td><td>1,536</td><td>0.58</td><td>33.3</td><td>768</td><td>200</td><td>0.4</td></tr><tr><td>288</td><td>2,304</td><td>0.64</td><td>30.5</td><td>1,152</td><td>7,600</td><td>11.9</td></tr></table>

Table 2: Batch size rampup schedule, along with time and efficiency metrics for the Nemotron-4 15B parameter model.

![](images/a0bb7f7652c738ba528f39b625b0d87bf5c9e6862fb5ac8a614d66cef1c3d68d.webp)  
Figure 4: Data distribution of the 53 natural languages, aside from English, we used for pre-training. The number within each bar indicates the percent of the overall multilingual distribution that an individual language comprises.

Continued Training. Similar to recent work (Google, 2023), we find that switching the data distribution and learning rate decay schedule at the end of model training greatly improves model quality. Concretely, after having trained over the entirety of our 8T pre-training dataset, we use the same loss objective and perform continued training on small number of tokens in comparison to the pre-training tokens.

In this additional phase of continued training, we utilize two distinct data distributions. The first distribution is where the majority of tokens during continued training are sampled from. It utilizes tokens that have already been introduced during pre-training but with a distribution that places larger sampling weight on higher quality sources. The second distribution introduces a small number of benchmark-style alignment examples to better allow the model to respond to such questions in downstream evaluations while also upweighting data sources that come from areas of low model performance. In accompaniment with a learning rate schedule that prioritizes a steeper slope of decay than magnitude of learning rate, we find that such an ordering and style of data distributions allows for the model to gently transition from the pre-training dataset and better learn newly emphasized data areas.

## 3 Results

We evaluate Nemotron-4 15B on a variety of downstream evaluation areas covering a diverse range of tasks and domains. In all evaluations, we adhere to the standardized task setup and share the exact settings used. The covered evaluation categories include:

\- Commonsense Reasoning (0-shot): SIQA (Sap et al., 2019), ARC easy and challenge (Clark et al., 2018), PIQA (Bisk et al., 2020), Winogrande (Sakaguchi et al., 2020), and Hellaswag (Zellers et al., 2019)

\- Popular Aggregated Benchmarks: MMLU (5-shot) (Hendrycks et al., 2020) and BBH (3-shot) (Suzgun et al., 2022)

• Math: GSM8K (8-shot with maj@1) (Cobbe et al., 2021)

\- Code: Pass@1 scores on HumanEval (0-shot) (Chen et al., 2021), MBPP (3-shot) (Austin et al., 2021), and MultiPL-E (0-shot) (Cassano et al., 2023a)

\- Multilingual: classification via XCOPA (0 and 4-shot) (Ponti et al., 2020), machine translation with FLORES-101 (8-shot) (Goyal et al., 2021), and generation tasks such as MGSM (8-shot) (Shi et al., 2022) and TyDiQA (1-shot) (Clark et al., 2020)

In our evaluations, we compare against a number of external decoder-only transformer language models and unless otherwise stated we use the numbers published in the reports of the corresponding models. For English and code tasks, we share detailed results for Nemotron-4 15B, LlaMA-2 13B and 34B (Touvron et al., 2023b), Mistral 7B (Jiang et al., 2023), Baichuan-2 13B (Yang et al., 2023), QWEN 14B (Bai et al., 2023), and Gemma 7B (Gemma Team, 2024). For multilingual benchmarks, we report results against PaLM 62B and 62B-cont (Chowdhery et al., 2022) as well as models specially trained for multilingual capabilities such as mGPT 13B (Shliazhko et al., 2022) and XGLM 7.5B (Lin et al., 2022).

### 3.1 Commonsense Reasoning

We use the LM-Evaluation Harness (Gao et al., 2021) to evaluate Nemotron-4 15B across all aforementioned tasks. Table 3 showcases that Nemotron-4 15B achieves the strongest average performance on this diverse set of tasks.

<table><tr><td></td><td>Size</td><td>SIQA</td><td>ARC-c</td><td>ARC-e</td><td>PIQA</td><td>Winogrande</td><td>Hellaswag</td><td>AVG</td></tr><tr><td rowspan="2">LLaMA-2</td><td>13B</td><td>50.3</td><td>49.4</td><td>77.3</td><td>79.8</td><td>72.8</td><td>80.7</td><td>68.4</td></tr><tr><td>34B</td><td>50.9</td><td>54.5</td><td>79.4</td><td>81.9</td><td>76.7</td><td>83.3</td><td>71.1</td></tr><tr><td>Baichuan-2</td><td>13B</td><td>-</td><td>-</td><td>-</td><td>78.1</td><td>-</td><td>70.8</td><td>-</td></tr><tr><td>QWEN</td><td>14B</td><td>77.9</td><td>84.4</td><td>90.3</td><td>79.9</td><td>-</td><td>80.2</td><td>-</td></tr><tr><td>Mistral</td><td>7B</td><td>47.0*</td><td>55.5</td><td>80.0</td><td>83.0</td><td>75.3</td><td>81.3</td><td>70.4</td></tr><tr><td>Gemma</td><td>7B</td><td>51.8</td><td>53.2</td><td>81.5</td><td>81.2</td><td>72.3</td><td>81.2</td><td>70.2</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>60.9</td><td>55.5</td><td>80.9</td><td>82.4</td><td>78.0</td><td>82.4</td><td>73.4</td></tr></table>

Table 3: Results on standard reasoning benchmarks in the zero-shot setting. We report the average across all tasks where possible for a fair comparison. The values marked with \* are read from Gemma Team (2024)

### 3.2 Popular Aggregated Benchmarks

The MMLU (Hendrycks et al., 2020) and Big Bench Hard (BBH) (Suzgun et al., 2022) benchmarks have been developed as a challenging assessment of language models' capabilities on a wide range of tasks and domains. As seen from Table 4, Nemotron-4 15B achieves the best score on BBH across existing models at its scale by nearly 7%. Additionally, Nemotron-4 is significantly better than LLaMA-2 70B model on BBH benchmark where LLaMA-2 70B attains a score of 51.2 and Nemotron-4 is 58.7. Nemotron-4 15B additionally attains a highly competitive MMLU score and its per-category performance on MMLU can be found in Table 11.

<table><tr><td></td><td>Size</td><td>BBH</td><td>MMLU</td></tr><tr><td rowspan="2">LLaMA-2</td><td>13B</td><td>39.4</td><td>54.8</td></tr><tr><td>34B</td><td>44.1</td><td>62.6</td></tr><tr><td>Baichuan-2</td><td>13B</td><td>48.8</td><td>59.2</td></tr><tr><td>QWEN</td><td>14B</td><td>53.4</td><td>66.3</td></tr><tr><td>Mistral</td><td>7B</td><td>39.5</td><td>60.1</td></tr><tr><td>Gemma</td><td>7B</td><td>55.1</td><td>64.3</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>58.7</td><td>64.2</td></tr></table>

Table 4: Nemotron-4 15B attains highly competitive performance on popular aggregate benchmarks. The BBH result for Mistral is read from the figure in (Jiang et al., 2023).

### 3.3 Math and Code

Recently, large language models have been shown to be effective at both mathematical reasoning and a variety of coding tasks (Allal et al., 2023; Chowdhery et al., 2022; Touvron et al., 2023a). Table 5 highlights the performance of Nemotron-4 15B on such tasks. Specifically, on mathematical reasoning we find that Nemotron-4 15B achieves strong performance as it attains a similar score to Gemma 7B, but lags behind models such as Baichuan-2 and QWEN. On code tasks, we see that Nemotron-4 performs on par with QWEN 14B while remaining slightly behind Gemma 7B. Across both types of tasks, Nemotron-4 15B is able to outperform Mistral 7B and LlaMA-2 13B/34B.

<table><tr><td></td><td>Size</td><td>GSM8K</td><td>HumanEval</td><td>MBPP</td></tr><tr><td rowspan="2">LlaMA-2</td><td>13B</td><td>28.7</td><td>18.3</td><td>30.6</td></tr><tr><td>34B</td><td>42.2</td><td>22.6</td><td>33.0</td></tr><tr><td>Baichuan-2</td><td>13B</td><td>52.8</td><td>17.1</td><td>30.2</td></tr><tr><td>QWEN</td><td>14B</td><td>60.1</td><td>32.2</td><td>40.8</td></tr><tr><td>Mistral</td><td>7B</td><td>35.4*</td><td>30.5</td><td>40.2*</td></tr><tr><td>Gemma</td><td>7B</td><td>46.4</td><td>32.3</td><td>44.4</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>46.0</td><td>31.6</td><td>40.6</td></tr></table>

Table 5: Comparative results on math and code benchmarks. As Mistral 7B reports MBPP performance on a different eval split and uses a different evaluation setting for GSM8K, we use the corresponding numbers reported in (Gemma Team, 2024)

Nearly all similarly-sized open models determine their code abilities solely based on performance on Python related tasks – disregarding an evaluation of their capabilities on other programming languages. In Table 6, we demonstrate results of Nemotron-4 15B on the Multiple-E (Cassano et al., 2023b) benchmark across 11 diverse programming languages and compare it against Mistral 7B and Starcoder (Li et al., 2023), a 15B parameter model that has been specially trained for code. We find that Nemotron-4 15B attains strong coding performance across a wide assortment of programming languages and outperforms both Starcoder and Mistral 7B on average. We especially highlight the superior performance of Nemotron-4 15B on low-resource programming languages such as Scala, Julia, and R.

<table><tr><td></td><td>Size</td><td>JavaScript</td><td>Julia</td><td>Java</td><td>Lua</td><td>C++</td><td>C-Sharp</td><td>PHP</td><td>Shell</td><td>TypeScript</td><td>R</td><td>Scala</td><td>AVG</td></tr><tr><td>Starcoder</td><td>15B</td><td>30.8</td><td>23.0</td><td>30.2</td><td>23.9</td><td>31.6</td><td>21.0</td><td>26.1</td><td>10.5</td><td>32.3</td><td>15.5</td><td>27.6</td><td>24.2</td></tr><tr><td>Mistral</td><td>7B</td><td>34.2</td><td>22.0</td><td>26.0</td><td>25.3</td><td>29.1</td><td>22.8</td><td>27.9</td><td>8.9</td><td>28.5</td><td>11.8</td><td>22.2</td><td>23.6</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>28.6</td><td>24.8</td><td>24.8</td><td>24.2</td><td>35.4</td><td>21.1</td><td>27.3</td><td>8.9</td><td>32.9</td><td>18.6</td><td>27.3</td><td>24.5</td></tr></table>

Table 6: Nemotron-4 15B attains high competency in coding performance across a broad range of programming languages. Results for Mistral are from our runs of Mistral in the same setting as Nemotron-4.

### 3.4 Multilingual

We demonstrate the outstanding multilingual ability of Nemotron-4 15B using four widely-studied benchmarks in previous works that cover a diverse range of high to low resource natural languages. For classification we use accuracy as the metric; for generative tasks, we use exact match; and for machine translation, we evaluate using the sacreBLEU (Post, 2018) implementation of BLEU (Papineni et al., 2002), using spm-flores-101 tokenization to obtain spBLEU scores.

1. Classification: Cross-lingual Choice of Plausible Alternatives (XCOPA) (Ponti et al., 2020) tests causal commonsense reasoning in 11 languages

We compare Nemotron-4 15B to existing multilingual language models: XGLM (Lin et al., 2022), mGPT (Shliazhko et al., 2022), and BLOOM (Scao et al., 2023). XGLM and mGPT are models specially trained to have improved multilingual ability by up-sampling the presence of non-English languages in the training data. In contrast, BLOOM, like Nemotron-4, is a general purpose language model that was trained on a combination of English, multilingual, and code data. In Table 7, we clearly see that Nemotron-4 achieves the best performance amongst all models – realizing almost a 12% improvement in the four-shot setting.

<table><tr><td>Mode</td><td>Model</td><td>Size</td><td>ET</td><td>HT</td><td>ID</td><td>IT</td><td>QU</td><td>SW</td><td>TA</td><td>TH</td><td>TR</td><td>VI</td><td>ZH</td><td>AVG</td></tr><tr><td rowspan="4">Zero-Shot</td><td>BLOOM</td><td>176B</td><td>-</td><td>-</td><td>57.5*</td><td>-</td><td>-</td><td>59.5*</td><td>54.7*</td><td>-</td><td>-</td><td>58.2*</td><td>57.7*</td><td>-</td></tr><tr><td>XGLM</td><td>7.5B</td><td>57.6</td><td>57.0</td><td>59.0</td><td>49.2</td><td>52.4</td><td>55.0</td><td>55.6</td><td>57.8</td><td>55.0</td><td>59.0</td><td>53.6</td><td>55.6</td></tr><tr><td>mGPT</td><td>13B</td><td>49.8</td><td>50.4</td><td>63.4</td><td>61.6</td><td>50.4</td><td>57.6</td><td>57.0</td><td>54.0</td><td>58.2</td><td>60.4</td><td>54.6</td><td>56.1</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>62.8</td><td>47.4</td><td>66.6</td><td>67.0</td><td>53.8</td><td>50.4</td><td>62.0</td><td>59.6</td><td>57.4</td><td>65.2</td><td>62.2</td><td>59.5</td></tr><tr><td rowspan="3">4-Shot</td><td>XGLM</td><td>7.5B</td><td>64.7</td><td>60.4</td><td>67.3</td><td>64.0</td><td>50.0</td><td>61.8</td><td>56.7</td><td>61.5</td><td>60.1</td><td>68.5</td><td>59.9</td><td>61.4</td></tr><tr><td>mGPT</td><td>13B</td><td>48.6</td><td>48.6</td><td>62.6</td><td>60.8</td><td>50.6</td><td>56.6</td><td>55.4</td><td>54.8</td><td>57.4</td><td>61.8</td><td>58.4</td><td>56.0</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>72.9</td><td>52.8</td><td>79.6</td><td>79.2</td><td>50.2</td><td>52.2</td><td>72.8</td><td>66.6</td><td>77.2</td><td>78.6</td><td>76.0</td><td>68.9</td></tr></table>

Table 7: Comparison of Nemotron-4 15B against existing large language models on XCOPA under the zero- and four-shot setting. Our reported results for XGLM are from the runs of the model in (Shliazhko et al., 2022) given that we use the same prompt template used by mGPT. The values marked with \* are read from figures in (Scao et al., 2023).

2. Generation: We consider two generative tasks: TyDiQA-GoldP (Clark et al., 2020) and Multilingual Grade School Math (MGSM) (Shi et al., 2022). TyDiQA-GoldP is a question answering task while MGSM evaluates the arithmetic reasoning ability of language models in 10 languages.

In comparing the performance of Nemotron-4 15B on TyDiQA-GoldP to a range of models, Table 8 shows that Nemotron-4 15B achieves the best performance. Impressively, Nemotron-4 15B is able to significantly improve upon the next best model, PaLM 62B-cont.

<table><tr><td>Model</td><td>Size</td><td>AR</td><td>BN</td><td>FI</td><td>ID</td><td>KO</td><td>RU</td><td>SW</td><td>TE</td><td>AVG</td></tr><tr><td rowspan="2">PaLM</td><td>62B</td><td>31.2</td><td>42.5</td><td>41.7</td><td>41.6</td><td>49.3</td><td>29.2</td><td>58.1</td><td>30.6</td><td>40.5</td></tr><tr><td>62B-cont</td><td>39.4</td><td>48.7</td><td>44.0</td><td>49.2</td><td>52.5</td><td>35.6</td><td>60.9</td><td>35.3</td><td>45.7</td></tr><tr><td>LLaMA-2</td><td>13B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>33.2</td></tr><tr><td>Baichuan-2</td><td>13B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>30.8</td></tr><tr><td>QWEN</td><td>14B</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>-</td><td>39.8</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>39.1</td><td>55.8</td><td>52.2</td><td>54.5</td><td>55.1</td><td>37.8</td><td>54.5</td><td>55.0</td><td>50.5</td></tr></table>

Table 8: Comparative results in the one-shot setting on TyDiQA-GoldP. Results for LLaMA-2 13B, Baichuan-2 13B and QWEN 14B are taken from (Chen et al., 2024).

Further demonstrating the impressive multilingual ability of Nemotron-4 15B, Table 9 shows the performance on MGSM. We report using the English chain-of-thought setting introduced in (Shi et al., 2022) where all chain of thought explanations are presented to the model in English rather than in the language of the task. On this challenging task which assesses the intersection of mathematical and multilingual ability, Nemotron-4 15B achieves the best performance amongst compared models and improves upon the closest score by nearly 30%.

<table><tr><td>Mode</td><td>Model</td><td>Size</td><td>DE</td><td>FR</td><td>ES</td><td>RU</td><td>ZH</td><td>JA</td><td>TH</td><td>TE</td><td>BN</td><td>SW</td><td>AVG</td></tr><tr><td>Native-COT</td><td>PaLM</td><td>62B</td><td>24.0</td><td>24.0</td><td>26.0</td><td>22.8</td><td>24.8</td><td>14.8</td><td>18.0</td><td>11.6</td><td>13.6</td><td>9.6</td><td>18.9</td></tr><tr><td rowspan="3">English-COT</td><td>PALM</td><td>62B-cont</td><td>44.8</td><td>39.2</td><td>44.4</td><td>36.8</td><td>33.6</td><td>24.0</td><td>28.0</td><td>19.6</td><td>28.0</td><td>21.2</td><td>32.0</td></tr><tr><td>Mistral</td><td>7B</td><td>33.2</td><td>35.2</td><td>35.6</td><td>35.2</td><td>33.2</td><td>18.8</td><td>10.0</td><td>0.0</td><td>8.0</td><td>9.2</td><td>21.8</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>46.8</td><td>46.0</td><td>50.0</td><td>45.6</td><td>40.0</td><td>40.0</td><td>43.6</td><td>41.6</td><td>43.6</td><td>16.0</td><td>41.3</td></tr></table>

Table 9: Eight-shot accuracy results on MGSM. Results for Mistral are from our runs of Mistral in the same setting as Nemotron-4.

3. Machine Translation: We additionally evaluate the translation ability of our models through the FLORES-101 (Goyal et al., 2021) benchmark. The ability to translate between languages is a good test of the model's ability to relate and understand semantic relationships between languages.

As seen in Table 10, Nemotron-4 15B heftily outperforms both LLaMA-2 13B and Baichuan-2 13B – improving upon their performance by 90.2% and 44.1% respectively. Nemotron-4 15B does not solely perform well on translating from Chinese into English but is able to attain impressive results on the direct translation of Chinese into other languages. This ability highlights the strong understanding that Nemotron-4 15B has across a broad spectrum of natural languages.

<table><tr><td></td><td>Size</td><td>ZH-EN</td><td>ZH-FR</td><td>ZH-ES</td><td>ZH-AR</td><td>ZH-RU</td><td>ZH-JA</td><td>ZH-DE</td><td>AVG</td></tr><tr><td>LLaMA-2</td><td>13B</td><td>25.4</td><td>19.2</td><td>17.5</td><td>1.4</td><td>10.3</td><td>0.1</td><td>11.1</td><td>12.2</td></tr><tr><td>Baichuan-2</td><td>13B</td><td>30.6</td><td>22.1</td><td>17.3</td><td>2.4</td><td>14.2</td><td>11.6</td><td>14.5</td><td>16.1</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>34.0</td><td>28.1</td><td>21.3</td><td>16.8</td><td>21.2</td><td>23.1</td><td>18.1</td><td>23.2</td></tr></table>

Table 10: Eight-shot results on Flores sub-tasks translating out of Chinese. All results for external models were obtained from (Yang et al., 2023)

## 4 Conclusion

We present Nemotron-4 15B, a decoder-only transformer-based large language model. It is trained on 8 trillion tokens spanning English, 53 additional natural languages as well as 43 programming languages. Nemotron-4 15B exhibits the strongest multilingual performance of any general purpose language model at its scale – even outperforming models specialized for the multilingual domain. Nemotron-4 demonstrates that pre-training sets for large language models can continue to be scaled up even further in order to improve the abilities of models.

## References

NVLink and NVSwitch. https://www.nvidia.com/en-us/data-center/nvlink/.

Joshua Ainslie, James Lee-Thorp, Michiel de Jong, Yury Zemlyanskiy, Federico Lebrón, and Sumit Sang-hai. GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints. arXiv preprint arXiv:2305.13245, 2023.

Loubna Ben Allal, Raymond Li, Denis Kocetkov, Chenghao Mou, Christopher Akiki, Carlos Munoz Ferrandis, Niklas Muennighoff, Mayank Mishra, Alex Gu, Manan Dey, Logesh Kumar Umapathi, Carolyn Jane Anderson, Yangtian Zi, Joel Lamy Poirier, Hailey Schoelkopf, Sergey Troshin, Dmitry Abulkhanov, Manuel Romero, Michael Lappert, Francesco De Toni, Bernardo García del Río, Qian Liu, Shamik Bose, Urvashi Bhattacharyya, Terry Yue Zhuo, Ian Yu, Paulo Villegas, Marco Zocca, Sourab Mangrulkar, David Lansky, Huu Nguyen, Danish Contractor, Luis Villa, Jia Li, Dzmitry Bahdanau, Yacine Jernite, Sean Hughes, Daniel Fried, Arjun Guha, Harm de Vries, and Leandro von Werra. SantaCoder: Don’t Reach for the Stars!, 2023.

Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, and Charles Sutton. Program Synthesis with Large Language Models, 2021.

Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenbin Ge, Yu Han, Fei Huang, et al. Qwen Technical Report. arXiv preprint arXiv:2309.16609, 2023.

Yonatan Bisk, Rowan Zellers, Ronan Le Bras, Jianfeng Gao, and Yejin Choi. PIQA: Reasoning about Physical Commonsense in Natural Language. In AAAI, 2020.

Tom B. Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, Sandhini Agarwal, Ariel Herbert-Voss,

Gretchen Krueger, Tom Henighan, Rewon Child, Aditya Ramesh, Daniel M. Ziegler, Jeffrey Wu, Clemens Winter, Christopher Hesse, Mark Chen, Eric Sigler, Mateusz Litwin, Scott Gray, Benjamin Chess, Jack Clark, Christopher Berner, Sam McCandlish, Alec Radford, Ilya Sutskever, and Dario Amodei. Language Models are Few-Shot Learners. In Hugo Larochelle, Marc'Aurelio Ranzato, Raia Hadsell, Maria-Florina Balcan, and Hsuan-Tien Lin, editors, Advances in Neural Information Processing Systems 33: Annual Conference on Neural Information Processing Systems 2020, NeurIPS 2020, December 6-12, 2020, virtual, 2020. URL https://proceedings.neurips.cc/paper/2020/hash/1457c0d6bfcb4967418bfb8ac142f64a-Abstract.html.

Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q Feldman, Arjun Guha, Michael Greenberg, and Abhinav Jangda. MultiPL-E: A Scalable and Polyglot Approach to Benchmarking Neural Code Generation. IEEE Transactions on Software Engineering, pages 1–17, 2023a. doi: 10.1109/TSE.2023.3267446.

Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q Feldman, et al. Multipl-e: a scalable and polyglot approach to benchmarking neural code generation. IEEE Transactions on Software Engineering, 2023b.

Du Chen, Yi Huang, Xiaopu Li, Yongqiang Li, Yongqiang Liu, Haihui Pan, Leichao Xu, Dacheng Zhang, Zhipeng Zhang, and Kun Han. Orion-14B: Open-source Multilingual Large Language Models, 2024.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Josh Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating Large Language Models Trained on Code, 2021.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, et al. PaLM: Scaling Language Modeling with Pathways. arXiv preprint arXiv:2204.02311, 2022.

Jonathan H. Clark, Eunsol Choi, Michael Collins, Dan Garrette, Tom Kwiatkowski, Vitaly Nikolaev, and Jennimaria Palomaki. TyDi QA: A Benchmark for Information-Seeking Question Answering in Typologically Diverse Languages. CoRR, abs/2003.05002, 2020. URL https://arxiv.org/abs/2003.05002.

Peter Clark, Isaac Cowhey, Oren Etzioni, Tushar Khot, Ashish Sabharwal, Carissa Schoenick, and Oyvind Tafjord. Think You have Solved Question Answering? Try ARC, the AI2 Reasoning Challenge. arXiv preprint arXiv:1803.05457, 2018.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training Verifiers to Solve Math Word Problems. CoRR, abs/2110.14168, 2021. URL https://arxiv.org/abs/2110.14168.

Leo Gao, Jonathan Tow, Stella Biderman, Sid Black, Anthony DiPofi, Charles Foster, Laurence Golding, Jeffrey Hsu, Kyle McDonell, Niklas Muennighoff, Jason Phang, Laria Reynolds, Eric Tang, Anish Thite, Ben Wang, Kevin Wang, and Andy Zou. A Framework for Few-shot Language Model Evaluation, September 2021. URL https://doi.org/10.5281/zenodo.5371628.

Google DeepMind Gemma Team. Gemma: Open Models Based on Gemini Research and Technology, 2024.

Google. Gemini: A Family of Highly Capable Multimodal Models, 2023.

Naman Goyal, Cynthia Gao, Vishrav Chaudhary, Peng-Jen Chen, Guillaume Wenzek, Da Ju, Sanjana Krishnan, Marc'Aurelio Ranzato, Francisco Guzmán, and Angela Fan. The FLORES-101 Evaluation Benchmark for Low-Resource and Multilingual Machine Translation. CoRR, abs/2106.03193, 2021. URL https://arxiv.org/abs/2106.03193.

Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring Massive Multitask Language Understanding. arXiv preprint arXiv:2009.03300, 2020.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, et al. Training Compute-Optimal Large Language Models. arXiv preprint arXiv:2203.15556, 2022.

Joseph Jennings, Mostofa Patwary, Sandeep Subramanian, Shrimai Prabhumoye, Ayush Dattagupta, Mohammad Shoeybi, and Bryan Catanzaro. Curating Trillion-Token Datasets: Introducing NVIDIA NeMo Data Curator. https://developer.nvidia.com/blog/curating-trillion-token-datasets-introducing-nemo-data-curator/, 2023.

Albert Q Jiang, Alexandre Sablayrolles, Arthur Mensch, Chris Bamford, Devendra Singh Chaplot, Diego de las Casas, Florian Bressand, Gianna Lengyel, Guillaume Lample, Lucile Saulnier, et al. Mistral 7B. arXiv preprint arXiv:2310.06825, 2023.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeffrey Wu, and Dario Amodei. Scaling Laws for Neural Language Models. arXiv preprint arXiv:2001.08361, 2020.

Vijay Korthikanti, Jared Casper, Sangkug Lym, Lawrence McAfee, Michael Andersch, Mohammad Shoeybi, and Bryan Catanzaro. Reducing Activation Recomputation in Large Transformer Models, 2022.

Taku Kudo and John Richardson. Sentencepiece: A Simple and Language Independent Subword Tokenizer and Detokenizer for Neural Text Processing. arXiv preprint arXiv:1808.06226, 2018.

Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, Qian Liu, Evgenii Zheltonozhskii, Terry Yue Zhuo, Thomas Wang, Olivier Dehaene, Mishig Davaadorj, Joel Lamy-Poirier, João Monteiro, Oleh Shliazhko, Nicolas Gontier, Nicholas Meade, Armel Zebaze, Ming-Ho Yee, Logesh Kumar Umapathi, Jian Zhu, Benjamin Lipkin, Muhtasham Oblokulov, Zhiruo Wang, Rudra Murthy, Jason Stillerman, Siva Sankalp Patel, Dmitry Abulkhanov, Marco Zocca, Manan Dey, Zhihan Zhang, Nour Fahmy, Urvashi Bhattacharyya, Wenhao Yu, Swayam Singh, Sasha Luccioni, Paulo Villegas, Maxim Kunakov, Fedor Zhdanov, Manuel Romero, Tony Lee, Nadav Timor, Jennifer Ding, Claire Schlesinger, Hailey Schoelkopf, Jan Ebert, Tri

Dao, Mayank Mishra, Alex Gu, Jennifer Robinson, Carolyn Jane Anderson, Brendan Dolan-Gavitt, Danish Contractor, Siva Reddy, Daniel Fried, Dzmitry Bahdanau, Yacine Jernite, Carlos Muñoz Ferrandis, Sean Hughes, Thomas Wolf, Arjun Guha, Leandro von Werra, and Harm de Vries. StarCoder: May the Source be with You!, 2023.

Xi Victoria Lin, Todor Mihaylov, Mikel Artetxe, Tianlu Wang, Shuohui Chen, Daniel Simig, Myle Ott, Naman Goyal, Shruti Bhosale, Jingfei Du, Ramakanth Pasunuru, Sam Shleifer, Punit Singh Koura, Vishrav Chaudhary, Brian O'Horo, Jeff Wang, Luke Zettlemoyer, Zornitsa Kozareva, Mona Diab, Veselin Stoyanov, and Xian Li. Few-shot Learning with Multilingual Language Models, 2022.

NVIDIA. H100 Tensor Core GPU Architecture Overview, 2022.

Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. BLEU: A Method for Automatic Evaluation of Machine Translation. In Proceedings of the 40th Annual Meeting on Association for Computational Linguistics, ACL '02, page 311–318, USA, 2002. Association for Computational Linguistics. doi:10.3115/1073083.1073135. URL https://doi.org/10.3115/1073083.1073135.

Edoardo Maria Ponti, Goran Glavas, Olga Majewska, Qianchu Liu, Ivan Vulic, and Anna Korhonen. XCOPA: A Multilingual Dataset for Causal Commonsense Reasoning. CoRR, abs/2005.00333, 2020. URL https://arxiv.org/abs/2005.00333.

Matt Post. A Call for Clarity in Reporting BLEU Scores. CoRR, abs/1804.08771, 2018. URL http://arxiv.org/abs/1804.08771.

Jack W. Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, Eliza Rutherford, Tom Hennigan, Jacob Menick, Albin Cassirer, Richard Powell, George van den Driessche, Lisa Anne Hendricks, Maribeth Rauh, Po-Sen Huang, Amelia Glaese, Johannes Welbl, Sumanth Dathathri, Saffron Huang, Jonathan Uesato, John Mellor, Irina Higgins, Antonia Creswell, Nat McAleese, Amy Wu, Erich Elsen, Siddhant Jayakumar, Elena Buchatskaya, David Budden, Esme Sutherland, Karen Simonyan, Michela Paganini, Laurent Sifre, Lena Martens, Xiang Lorraine Li, Adhiguna Kuncoro, Aida Nematzadeh, Elena Gribovskaya, Domenic Donato, Angeliki Lazaridou, Arthur Mensch, Jean-Baptiste Lespiau, Maria Tsimpoukelli, Nikolai Grigorev, Doug Fritz, Thibault Sottiaux, Mantas Pajarskas, Toby Pohlen, Zhitao Gong, Daniel Toyama, Cyprien de Masson d'Autume, Yujia Li, Tayfun Terzi, Vladimir Mikulik, Igor Babuschkin, Aidan Clark, Diego de Las Casas, Aurelia Guy, Chris Jones, James Bradbury, Matthew Johnson, Blake Hechtman, Laura Weidinger, Iason Gabriel, William Isaac, Ed Lockhart, Simon Osindero, Laura Rimell, Chris Dyer, Oriol Vinyals, Kareem Ayoub, Jeff Stanway, Lorrayne Bennett, Demis Hassabis, Koray Kavukcuoglu, and Geoffrey Irving. Scaling Language Models: Methods, Analysis & Insights from Training Gopher, 2022.

Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J Liu. Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer. The Journal of Machine Learning Research, 21(1):5485–5551, 2020.

Keisuke Sakaguchi, Ronan Le Bras, Chandra Bhagavatula, and Yejin Choi. WINOGRANDE: An Adversarial Winograd Schema Challenge at Scale. In AAAI, 2020.

Maarten Sap, Hannah Rashkin, Derek Chen, Ronan LeBras, and Yejin Choi. Socialiqa: Commonsense reasoning about social interactions, 2019.

Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick, Suzana Ilić, Daniel Hesslow, Roman Castagné, Alexandra Sasha Luccioni, François Yvon, Matthias Gallé, Jonathan Tow, Alexander M. Rush, Stella Biderman, Albert Webson, Pawan Sasanka Ammanamanchi, Thomas Wang, Benoît Sagot, Niklas Muennighoff, Albert Villanova del Moral, Olatunji Ruwase, Rachel Bawden, Stas Bekman, Angelina McMillan-Major, Iz Beltagy, Huu Nguyen, Lucile Saulnier, Samson Tan, Pedro Ortiz Suarez, Victor Sanh, Hugo Laurençon, Yacine Jernite, Julien Launay, Margaret Mitchell, Colin Raffel, Aaron Gokaslan, Adi Simhi, Aitor Soroa, Alham Fikri Aji, Amit Alfassy, Anna Rogers, Ariel Kreisberg Nitzav, Canwen Xu, Chenghao Mou, Chris Emezue, Christopher Klamm, Colin Leong, Daniel van Strien, David Ifeoluwa Adelani, Dragomir Radev, Eduardo González Ponferrada, Efrat Levkovizh, Ethan Kim, Eyal Bar Natan, Francesco De Toni, Gérard Dupont, Germán Kruszewski, Giada Pistilli, Hady Elsahar, Hamza Benyamina, Hieu Tran, Ian Yu, Idris Abdulmumin, Isaac Johnson, Itziar Gonzalez-Dios, Javier de la Rosa, Jenny Chim, Jesse Dodge, Jian Zhu, Jonathan Chang, Jörg Frohberg, Joseph Tobing, Joydeep Bhattacharjee, Khalid Almubarak, Kimbo Chen, Kyle Lo, Leandro Von Werra, Leon Weber, Long Phan, Loubna Ben allal, Ludovic Tanguy, Manan Dey, Manuel Romero Muñoz, Maraim Masoud, María Grandury, Mario Šaško, Max Huang, Maximin Coavoux, Mayank Singh, Mike Tian-Jian Jiang, Minh Chien Vu, Mohammad A. Jauhar, Mustafa Ghaleb, Nishant Subramani, Nora Kassner, Nurulaqilla Khamis, Olivier Nguyen, Omar Espejel, Ona de Gibert, Paulo Villegas, Peter Henderson, Pierre Colombo, Priscilla Amuok, Quentin Lhoest, Rheza Harliman, Rishi Bommasani, Roberto Luis López, Rui Ribeiro, Salomey Osei, Sampo Pyysalo, Sebastian Nagel, Shamik Bose, Shamsuddeen Hassan Muhammad, Shanya Sharma, Shayne Longpre, Somaieh Nikpoor, Stanislav Silberberg, Suhas Pai, Sydney Zink, Tiago Timponi Torrent, Timo Schick, Tristan Thrush, Valentin Danchev, Vassilina Nikoulina, Veronika Laippala, Violette Lepercq, Vrinda Prabhu, Zaid Alyafeai, Zeerak Talat, Arun Raja, Benjamin Heinzerling, Chenglei Si, Davut Emre Taşar, Elizabeth Salesky, Sabrina J. Mielke, Wilson Y. Lee, Abheesht Sharma, Andrea Santilli, Antoine Chaffin, Arnaud Stiegler, Debajyoti Datta, Eliza Szczechla, Gunjan Chhablani, Han Wang, Harshit Pandey, Hendrik Strobelt, Jason Alan Fries, Jos Rozen, Leo Gao, Lintang Sutawika, M Saiful Bari, Maged S. Al-shaibani, Matteo Manica, Nihal Nayak, Ryan Teehan, Samuel Albanie, Sheng Shen, Srulik Ben-David, Stephen H. Bach, Taewoon Kim, Tali Bers, Thibault Fevry, Trishala Neeraj, Urmish Thakker, Vikas Raunak, Xiangru Tang, Zheng-Xin Yong, Zhiqing Sun, Shaked Brody, Yallow Uri, Hadar Tojarieh, Adam Roberts, Hyung Won Chung, Jaesung Tae, Jason Phang, Ofir Press, Conglong Li, Deepak Narayanan, Hatim Bourfoune, Jared Casper, Jeff Rasley, Max Ryabinin, Mayank Mishra, Minjia Zhang, Mohammad Shoeybi, Myriam Peyrounette, Nicolas Patry, Nouamane Tazi, Omar Sanseviero, Patrick von Platen, Pierre Cornette, Pierre François Lavallée, Rémi Lacroix, Samyam Rajbhandari, Sanchit Gandhi, Shaden Smith, Stéphane Requena, Suraj Patil, Tim Dettmers, Ahmed Baruwa, Amanpreet Singh, Anastasia Cheveleva, Anne-Laure Ligozat, Arjun Subramonian, Aurélie Névéol, Charles Lovering, Dan Garrette, Deepak Tunuguntla, Ehud Reiter, Ekaterina Taktasheva, Ekaterina Voloshina Eli Bogdanov, Genta Indra Winata, Hailey Schoelkopf, Jan-Christoph Kalo, Jekaterina Novikova, Jessica Zosa Forde, Jordan Clive, Jungo Kasai, Ken Kawamura, Liam Hazan, Marine Carpuat, Miruna Clinciu, Najoung Kim, Newton Cheng, Oleg Serikov, Omer Antverg, Oskar van der Wal, Rui Zhang, Ruochen Zhang, Sebastian Gehrmann, Shachar Mirkin, Shani Paisi,
Tatiana Shavrina,
Thomas Scialom,
Tian Yun,
Tomasz Limisiewicz,
Verena Rieser,
Vitaly Protasov,
Vladislav Mikhailov,
Yada Pruksachatkun,
Yonatan Belinkov,
Zachary Bamberger,
Zdeněk Kasner,
Alice Rueda,
Amanda Pestana,
Amir Feizpour,
Amar Khan,
Amy Faranak,
Ana Santos,
Anthony Hevia,
Antigona Unldreaj,
Arash Aghagol,
Arezoo Abdollahi,
Aycha Tammour,
Azadeh HajiHosseini,
Bahareh Behroozi,
Benjamin Ajibade,
Bharat Saxena,
Carlos Muñoz Ferrandis,
Danish Contractor,
David Lansky,
Davis David,
Douwe Kiela,
Duong A. Nguyen,
Edward Tan,
Emi Baylor,
Ezinwanne Ozoani,
Fatima Mirza,
Frankline Ononiwu,
Habib Rezane

jad, Hessie Jones, Indrani Bhattacharya, Irene Solaiman, Irina Sedenko, Isar Nejadgholi, Jesse Passmore, Josh Seltzer, Julio Bonis Sanz, Livia Dutra, Mairon Samagaio, Maraim Elbadri, Margot Mieskes, Marissa Gerchick, Martha Akinlolu, Michael McKenna, Mike Qiu, Muhammed Ghauri, Mykola Burynok, Nafis Abrar, Nazneen Rajani, Nour Elkott, Nour Fahmy, Olanrewaju Samuel, Ran An, Rasmus Kromann, Ryan Hao, Samira Alizadeh, Sarmad Shubber, Silas Wang, Sourav Roy, Sylvain Viguier, Thanh Le, Tobi Oyebade, Trieu Le, Yoyo Yang, Zach Nguyen, Abhinav Ramesh Kashyap, Alfredo Palasciano, Alison Callahan, Anima Shukla, Antonio Miranda-Escalada, Ayush Singh, Benjamin Beilharz, Bo Wang, Caio Brito, Chenxi Zhou, Chirag Jain, Chuxin Xu, Clémentine Fourrier, Daniel León Periñán, Daniel Molano, Dian Yu, Enrique Manjavacas, Fabio Barth, Florian Fuhrimann, Gabriel Altay, Giyaseddin Bayrak, Gully Burns, Helena U. Vrabec, Imane Bello, Ishani Dash, Jihyun Kang, John Giorgi, Jonas Golde, Jose David Posada, Karthik Rangasai Sivaraman, Lokesh Bulchandani, Lu Liu, Luisa Shinzato, Madeleine Hahn de Bykhovetz, Maiko Takeuchi, Marc Pàmies, Maria A Castillo, Marianna Nezhurina, Mario Sänger, Matthias Samwald, Michael Cullan, Michael Weinberg, Michiel De Wolf, Mina Mihaljcic, Minna Liu, Moritz Freidank, Myungsun Kang, Natasha Seelam, Nathan Dahlberg, Nicholas Michio Broad, Nikolaus Muellner, Pascale Fung, Patrick Haller, Ramya Chandrasekhar, Renata Eisenberg, Robert Martin, Rodrigo Canalli, Rosaline Su, Ruisi Su, Samuel Cahyawijaya, Samuele Garda, Shlok S Deshmukh, Shubhanshu Mishra, Sid Kiblawi, Simon Ott, Sinee Sang-aroonsiri, Srishti Kumar, Stefan Schweter, Sushil Bharati, Tanmay Laud, Théo Gigant, Tomoya Kainuma, Wojciech Kusa, Yanis Labrak, Yash Shailesh Bajaj, Yash Venkatraman, Yifan Xu, Yingxin Xu, Yu Xu, Zhe Tan, Zhongli Xie, Zifan Ye, Mathilde Bras, Younes Belkada, and Thomas Wolf. BLOOM: A 176B-Parameter Open-Access Multilingual Language Model, 2023.

Freda Shi, Mirac Suzgun, Markus Freitag, Xuezhi Wang, Suraj Srivats, Soroush Vosoughi, Hyung Won Chung, Yi Tay, Sebastian Ruder, Denny Zhou, Dipanjan Das, and Jason Wei. Language Models are Multilingual Chain-of-Thought Reasoners, 2022.

Oleh Shliazhko, Alena Fenogenova, Maria Tikhonova, Vladislav Mikhailov, Anastasia Kozlova, and Tatiana Shavrina. mGPT: Few-Shot Learners Go Multilingual, 2022.

Mohammad Shoeybi, Mostofa Patwary, Raul Puri, Patrick LeGresley, Jared Casper, and Bryan Catanzaro. Megatron-LM: Training Multi-Billion Parameter Language Models using Model Parallelism. arXiv preprint arXiv:1909.08053, 2019.

Andrew M. Dai Slav Petrov, Yonghui Wu and et al. PaLM 2 Technical Report, 2023. URL https://ai.google/static/documents/palm2techreport.pdf.

Shaden Smith, Mostofa Patwary, Brandon Norick, Patrick LeGresley, Samyam Rajbhandari, Jared Casper, Zhun Liu, Shrimai Prabhumoye, George Zerveas, Vijay Korthikanti, Elton Zheng, Rewon Child, Reza Yazdani Aminabadi, Julie Bernauer, Xia Song, Mohammad Shoeybi, Yuxiong He, Michael Houston, Saurabh Tiwary, and Bryan Catanzaro. Using DeepSpeed and Megatron to Train Megatron-Turing NLG 530B, A Large-Scale Generative Language Model. CoRR, abs/2201.11990, 2022. URL https://arxiv.org/abs/2201.11990.

Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. Roformer: Enhanced Transformer with Rotary Position Embedding. arXiv preprint arXiv:2104.09864, 2021.

Mirac Suzgun, Nathan Scales, Nathanael Schärli, Sebastian Gehrmann, Yi Tay, Hyung Won Chung, Aakanksha Chowdhery, Quoc V. Le, Ed H. Chi, Denny Zhou, and Jason Wei. Challenging big-bench tasks and whether chain-of-thought can solve them, 2022.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurelien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. LLaMA: Open and Efficient Foundation Language Models, 2023a.

Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, et al. Llama 2: Open Foundation and Fine-tuned Chat Models. arXiv preprint arXiv:2307.09288, 2023b.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. CoRR, abs/1706.03762, 2017. URL http://arxiv.org/abs/1706.03762.

Guillaume Wenzek, Marie-Anne Lachaux, Alexis Conneau, Vishrav Chaudhary, Francisco Guzmán, Armand Joulin, and Edouard Grave. CCNet: Extracting High Quality Monolingual Datasets from Web Crawl Data. arXiv preprint arXiv:1911.00359, 2019.

Aiyuan Yang, Bin Xiao, Bingning Wang, Borong Zhang, Chao Yin, Chenxu Lv, Da Pan, Dian Wang, Dong Yan, Fan Yang, et al. Baichuan 2: Open Large-scale Language Models. arXiv preprint arXiv:2309.10305, 2023.

Rowan Zellers, Ari Holtzman, Yonatan Bisk, Ali Farhadi, and Yejin Choi. HellaSwag: Can a Machine Really Finish Your Sentence? In ACL, 2019.

Supplementary Materials

<table><tr><td></td><td>Size</td><td>Humanities</td><td>Social sciences</td><td>STEM</td><td>Other</td><td>Average</td></tr><tr><td>Nemotron-4</td><td>15B</td><td>69.2</td><td>74.1</td><td>53.4</td><td>67.5</td><td>64.2</td></tr></table>

Table 11: Per-category breakdown accuracy for MMLU
