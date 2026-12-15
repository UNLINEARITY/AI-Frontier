---
id: deepseek:deepseek-v3-2-exp-technical-report
title: DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention
source_url: https://github.com/deepseek-ai/DeepSeek-V3.2-Exp
source_sha256: f8ef04ddf50f924a7d251861d4453d7605ff5711f3941ae8320e1ea780dc3041
ocr_sha256: 40f38273a39bf3e5579dfb4cf1590bc5fef7b42debd277c03503277289dcd05e
---

# DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention

DeepSeek-AI

research@deepseek.com

## Abstract

We introduce DeepSeek-V3.2-Exp, an experimental sparse-attention model, which equips DeepSeek-V3.1-Terminus with DeepSeek Sparse Attention (DSA) through continued training. With DSA, a fine-grained sparse attention mechanism powered by a lightning indexer, DeepSeek-V3.2-Exp achieves significant efficiency improvements in both training and inference, especially in long-context scenarios. The model checkpoints are available at https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp.

## 1 Architecture

Compared with DeepSeek-V3.1-Terminus, the last version of DeepSeek-V3.1, the only architectural modification of DeepSeek-V3.2-Exp is the introduction of DeepSeek Sparse Attention (DSA) through continued training.

Prototype of DSA. The prototype of DSA primarily consists of two components: a lightning indexer and a fine-grained token selection mechanism.

The lightning indexer computes the index score $I_{t,s}$ between the query token $h_{t} \in R^{d}$ and a preceding token $h_{s} \in R^{d}$, determining which tokens to be selected by the query token:

$$
I _ {t, s} = \sum_ {j = 1} ^ {H ^ {I}} w _ {t, j} ^ {I} \cdot \mathrm{ReLU} \left(\mathbf {q} _ {t, j} ^ {I} \cdot \mathbf {k} _ {s} ^ {I}\right),\tag{1}
$$

where $H^{I}$ denotes the number of indexer heads; $q_{t,j}^{I} \in R^{d^{I}}$ and $w_{t,j}^{I} \in R$ are derived from the query token $h_{t}$; and $k_{s}^{I} \in R^{d^{I}}$ is derived from the preceding token $h_{s}$. We choose ReLU as the activation function for throughput consideration. Given that the lightning indexer has a small number of heads and can be implemented in FP8, its computational efficiency is remarkable.

Given the index scores $\{I_{t,s}\}$ for each query token $h_{t}$, our fine-grained token selection mechanism retrieves only the key-value entries $\{c_{s}\}$ corresponding to the top-k index scores. Then, the attention output $u_{t}$ is computed by applying the attention mechanism between the query token $h_{t}$ and the sparsely selected key-value entries $\{c_{s}\}$:

$$
\mathbf {u} _ {t} = \operatorname{Attn} \left(\mathbf {h} _ {t}, \left\{\mathbf {c} _ {s} \mid I _ {t, s} \in \operatorname{Top-k} \left(I _ {t,:}\right) \right\}\right).\tag{2}
$$

![](images/d3e80ac96c7dd5906bb1dc5ff399e5c7ff7e182cbe7374a86bd82808deb8dbd5.webp)  
Figure 1 | Attention architecture of DeepSeek-V3.2-Exp, where DSA is instantiated under MLA. The green part illustrates how DSA selects the top-k key-value entries according to the indexer.

Instantiate DSA Under MLA. For the consideration of continued training from DeepSeek-V3.1-Terminus, we instantiate DSA based on MLA (DeepSeek-AI, 2024) for DeepSeek-V3.2-Exp. At the kernel level, each key-value entry must be shared across multiple queries for computational efficiency (Yuan et al., 2025). Therefore, we implement DSA based on the MQA (Shazeer, 2019) mode of MLA $^{1}$, where each latent vector (the key-value entry of MLA) will be shared across all query heads of the query token. The DSA architecture based on MLA is illustrated in Figure 1. We also provide an open-source implementation of DeepSeek-V3.2-Exp $^{2}$ to specify the details unambiguously.

$^{1}$ We illustrate the difference between the MQA and MHA modes of MLA in Appendix A.

$^{2}$ https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/tree/main/inference

## 2 Training

Starting from a base checkpoint of DeepSeek-V3.1-Terminus, whose context length has been extended to 128K, we perform continued pre-training followed by post-training to create DeepSeek-V3.2-Exp.

### 2.1 Continued Pre-Training

The continued pre-training of DeepSeek-V3.2-Exp consists of two training stages. For both stages, the distribution of training data is totally aligned with the 128K long context extension data used for DeepSeek-V3.1-Terminus.

Dense Warm-up Stage. We first use a short warm-up stage to initialize the lightning indexer. In this stage, we keep dense attention and freeze all model parameters except for the lightning indexer. To align the indexer outputs with the main attention distribution, for the t-th query token, we first aggregate the main attention scores by summing across all attention heads.

This sum is then L1-normalized along the sequence dimension to produce a target distribution $p_{t,:} \in R^{t}$. Based on $p_{t,:}$, we set a KL-divergence loss as the training objective of the indexer:

$$
\mathcal {L} ^ {I} = \sum_ {t} \mathbb {D} _ {\mathrm{KL}} \left(p _ {t,:} \| \operatorname{Softmax} \left(I _ {t,:}\right)\right).\tag{3}
$$

For warm-up, we use a learning rate of $10^{-3}$. We train the indexer for only 1000 steps, with each step consisting of 16 sequences of 128K tokens, resulting in a total of 2.1B tokens.

Sparse Training Stage. Following indexer warm-up, we introduce the fine-grained token selection mechanism and optimize all model parameters to adapt the model to the sparse pattern of DSA. In this stage, we also keep aligning the indexer outputs to the main attention distribution, but considering only the selected token set $S_{t} = \{s \mid I_{t,s} \in \text{Top-k}(I_{t,:})\}$:

$$
\mathcal {L} ^ {I} = \sum_ {t} \mathbb {D} _ {\mathrm{KL}} \left(p _ {t, \mathcal {S} _ {t}} \| \operatorname{Softmax} \left(I _ {t, \mathcal {S} _ {t}}\right)\right).\tag{4}
$$

It is worth noting that we detach the indexer input from the computational graph for separate optimization. The training signal of the indexer is from only $L^{I}$, while the optimization of the main model is according to only the language modeling loss. In this sparse training stage, we use a learning rate of $7.3 \times 10^{-6}$, and select 2048 key-value tokens for each query token. We train both the main model and the indexer for 15000 steps, with each step consisting of 480 sequences of 128K tokens, resulting in a total of 943.7B tokens.

### 2.2 Post-Training

After continued pre-training, we perform post-training to create the final DeepSeek-V3.2-Exp. The post-training of DeepSeek-V3.2-Exp also employs sparse attention in the same way as the sparse continued pre-training stage. In pursuit of a rigorous assessment of the impact of introducing DSA, for DeepSeek-V3.2-Exp, we maintain the same post-training pipeline, algorithm, and data as used for DeepSeek-V3.1-Terminus, which are detailed as follows.

Specialist Distillation. For each task, we initially develop a specialized model dedicated exclusively to that particular domain, with all specialist models being fine-tuned from the same pre-trained DeepSeek-V3.2 base checkpoint. In addition to writing tasks and general question-answering, our framework encompasses five specialized domains: mathematics, competitive programming, general logical reasoning, agentic coding, and agentic search. Each specialist is trained with large-scale Reinforcement Learning (RL) computing. Furthermore, we employ different models to generate training data for long chain-of-thought reasoning (thinking mode) and direct response generation (non-thinking mode). Once the specialist models are prepared, they are used to produce the domain-specific data for the final checkpoint. Experimental results demonstrate that models trained on the distilled data achieve performance levels only marginally below those of domain-specific specialists, with the performance gap being effectively eliminated through subsequent RL training.

Mixed RL Training. For DeepSeek-V3.2-Exp, we still adopt Group Relative Policy Optimization (GRPO) (DeepSeek-AI, 2025; Shao et al., 2024) as the RL training algorithm. Unlike in previous DeepSeek models, which are trained with multi-stage reinforcement learning, we merge reasoning, agent, and human alignment training into one RL stage. This approach effectively balances performance across diverse domains while circumventing the catastrophic forgetting issues commonly associated with multi-stage training paradigms. For reasoning and agent tasks, we employ rule-based outcome reward, length penalty, and language consistency reward. For general tasks, we employ a generative reward model where each prompt has its own rubrics for evaluation. Our reward design carefully balances two key trade-offs: (1) length versus accuracy and (2) language consistency versus accuracy.

<table><tr><td></td><td>Benchmark (Metric)</td><td>DeepSeek-V3.1-Terminus</td><td>DeepSeek-V3.2-Exp</td></tr><tr><td rowspan="3">General</td><td>MMLU-Pro (EM)</td><td>85.0</td><td>85.0</td></tr><tr><td>GPQA-Diamond (Pass@1)</td><td>80.7</td><td>79.9</td></tr><tr><td>Humanity&#x27;s Last Exam (Pass@1)</td><td>21.7</td><td>19.8</td></tr><tr><td rowspan="3">Search Agent</td><td>BrowseComp (Acc.)</td><td>38.5</td><td>40.1</td></tr><tr><td>BrowseComp_zh (Acc.)</td><td>45.0</td><td>47.9</td></tr><tr><td>SimpleQA (Acc.)</td><td>96.8</td><td>97.1</td></tr><tr><td rowspan="3">Code</td><td>LiveCodeBench (2408-2505) (Pass@1)</td><td>74.9</td><td>74.1</td></tr><tr><td>Codeforces-Div1 (Rating)</td><td>2046</td><td>2121</td></tr><tr><td>Aider-Polyglot (Acc.)</td><td>76.1</td><td>74.5</td></tr><tr><td rowspan="3">Code Agent</td><td>SWE Verified (Agent mode)</td><td>68.4</td><td>67.8</td></tr><tr><td>SWE-bench Multilingual (Agent mode)</td><td>57.8</td><td>57.9</td></tr><tr><td>Terminal-bench (Terminus 1 framework)</td><td>36.7</td><td>37.7</td></tr><tr><td rowspan="2">Math</td><td>AIME 2025 (Pass@1)</td><td>88.4</td><td>89.3</td></tr><tr><td>HMMT 2025 (Pass@1)</td><td>86.1</td><td>83.6</td></tr></table>

Table 1 | Evaluations of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp. Overall, DeepSeek-V3.2-Exp does not show substantial performance degradation compared with DeepSeek-V3.1-Terminus. The performance of DeepSeek-V3.2-Exp on GPQA, HLE, and HMMT 2025 is lower than that of DeepSeek-V3.1-Terminus because DeepSeek-V3.2-Exp generates fewer reasoning tokens. However, this performance gap closes when using intermediate checkpoints that produce a comparable number of tokens.

## 3 Evaluations

Model Capabilities. We evaluate DeepSeek-V3.2-Exp on a suite of benchmarks, which focus on diverse capabilities, and compare it with DeepSeek-V3.1-Terminus in Table 1. While DeepSeek-V3.2-Exp significantly improves computational efficiency on long sequences, we do not observe substantial performance degradation compared with DeepSeek-V3.1-Terminus, on both short-and long-context tasks. In addition, we also compare the reinforcement learning training curves of DeepSeek-V3.2-Exp and DeepSeek-V3.1-Terminus, as shown in Figure 2. The performance of both models on BrowseComp and SWE Verified improves steadily throughout the training process, with closely aligned curves, which reflects the training stability of DSA.

Inference Costs. DSA reduces the core attention complexity of the main model from $O(L^{2})$ to $O(Lk)$, where $k (\ll L)$ is the number of selected tokens. Although the lightning indexer still has a complexity of $O(L^{2})$, it requires much less computation compared with MLA in DeepSeek-V3.1-Terminus. Combined with our optimized implementation, DSA achieves a significant end-to-end speedup in long-context scenarios. Figure 3 presents how token costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp vary with the token position in the sequence. These costs are estimated from benchmarking the actual service deployed on H800 GPUs, at a rental price of 2 USD per GPU hour. Note that for short-sequence prefilling, we specially implement a masked MHA mode to simulate DSA, which can achieve higher efficiency under short-context conditions.

![](images/75e31e0d754e5f69bf7ff9cb7cbe75065f5c63e28645239658037079e5b8d6a0.webp)  
(a) BrowseComp Training Curve

![](images/91553e8d6d4cd465d5699133501d27444c7be2062224a4be1f9dfe895835aa4b.webp)  
(b) SWE Training Curve

Figure 2 | RL training curve of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp on BrowseComp and SWE Verified. The solid and dashed lines denote the accuracy and average output tokens, respectively.  
![](images/c261d2317f670d4393f8c3c84ae51c4a32987abfa00b27c298911c3f20583dfd.webp)  
(a) Prefilling

![](images/008a4faf9d83ae1cc426ae07ffbb1386758380141ff2db97701118e60dd0d5dd.webp)  
(b) Decoding  
Figure 3 | Inference costs of DeepSeek-V3.1-Terminus and DeepSeek-V3.2-Exp on H800 clusters.

Future Validation in Real World. Although our internal evaluations show promising results of DeepSeek-V3.2-Exp, we are actively pursuing further large-scale testing in real-world scenarios to uncover potential limitations of the sparse attention architecture.

## References

DeepSeek-AI. Deepseek-v2: A strong, economical, and efficient mixture-of-experts language model. CoRR, abs/2405.04434, 2024. doi: 10.48550/ARXIV.2405.04434. URL https://doi.org/10.48550/arXiv.2405.04434.

DeepSeek-AI. Deepseek-r1 incentivizes reasoning in llms through reinforcement learning. Nature, 645(8081):633–638, 2025.

Z. Shao, P. Wang, Q. Zhu, R. Xu, J. Song, M. Zhang, Y. K. Li, Y. Wu, and D. Guo. Deepseek-math: Pushing the limits of mathematical reasoning in open language models. CoRR, abs/2402.03300, 2024. doi: 10.48550/ARXIV.2402.03300. URL https://doi.org/10.48550/arXiv.2402.03300.

N. Shazeer. Fast transformer decoding: One write-head is all you need. CoRR, abs/1911.02150, 2019. URL http://arxiv.org/abs/1911.02150.

J. Yuan, H. Gao, D. Dai, J. Luo, L. Zhao, Z. Zhang, Z. Xie, Y. Wei, L. Wang, Z. Xiao, Y. Wang, C. Ruan, M. Zhang, W. Liang, and W. Zeng. Native sparse attention: Hardware-aligned and natively trainable sparse attention. In W. Che, J. Nabende, E. Shutova, and M. T. Pilehvar, editors, Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2025, pages 23078–23097. Association for Computational Linguistics, 2025. URL https://aclanthology.org/2025.acl-long.1126/.

## Appendices

## A. MHA and MQA Modes of MLA

![](images/2a0f37242a98fc107f139cbf0109792eb334851733267b20c5e8978e7cd2ff82.webp)  
Figure 4 | Illustration of the MHA and MQA modes of MLA. For DeepSeek-V3.1-Terminus, the MHA mode is used for training and prefilling, while the MQA mode is used for decoding.

Figure 4 illustrates two aspects of MLA – the MHA and MQA modes – as well as the transformation between them.
