---
id: zai:codegeex-a-pre-trained-model-for-code-generation-with-multilingual-benchmarking-on-humaneval-x
title: CodeGeeX: A Pre-Trained Model for Code Generation with Multilingual Benchmarking on HumanEval-X
source_url: https://github.com/zai-org/CodeGeeX
source_sha256: c92c82dad5e5090fba3c06e8bd1519f75ec0c023e262f355ab30f653f30bc6ef
ocr_sha256: 42c2844b8be77a9dbf850249ce4cae8ea02c54423b58982a5df244c984c76edd
---

# CodeGeeX: A Pre-Trained Model for Code Generation with Multilingual Benchmarking on HumanEval-X

Qinkai Zheng $^{\S\circ*}$, Xiao Xia $^{\S*}$, Xu Zou $^{\S}$, Yuxiao Dong $^{\S\dagger}$, Shan Wang $^{\circ}$, Yufei Xue $^{\circ}$, Zihan Wang $^{\S}$, Lei Shen $^{\circ}$, Andi Wang $^{\circ}$, Yang Li $^{\circ}$, Teng Su $^{\diamond}$, Zhilin Yang $^{\S\dagger}$, Jie Tang $^{\S\dagger\ddagger}$

Tsinghua University $^{§}$, Zhipu.AI $^{°}$, Huawei $^{◇}$

## Abstract

Large pre-trained code generation models, such as OpenAI Codex, can generate syntax- and function-correct code, making the coding of programmers more productive and our pursuit of artificial general intelligence closer. In this paper, we introduce CodeGeeX, a multilingual model with 13 billion parameters for code generation. CodeGeeX is pre-trained on 850 billion tokens of 23 programming languages as of June 2022. Our extensive experiments suggest that CodeGeeX outperforms multilingual code models of similar scale for both the tasks of code generation and translation on HumanEval-X. Building upon HumanEval (Python only), we develop the HumanEval-X benchmark for evaluating multilingual models by hand-writing the solutions in C++, Java, JavaScript, and Go. In addition, we build CodeGeeX-based extensions on Visual Studio Code, JetBrains, and Cloud Studio, generating 4.7 billion tokens for tens of thousands of active users per week. Our user study demonstrates that CodeGeeX can help to increase coding efficiency for 83.4% of its users. Finally, CodeGeeX is publicly accessible and in Sep. 2022, we open-sourced its code, model weights (the version of 850B tokens), API, extensions, and HumanEval-X at https://github.com/THUDM/CodeGeeX.

## 1 Introduction

Given the description of a human intent, such as “write a factorial function”, can the machine automatically generate an executable program that addresses this need? This is the problem of automatic program writing that has been explored since the early days of computer science in the 1960s (Waldinger and Lee, 1969; Summers, 1977). From LISP-based pioneering deductive synthesis approaches (Waldinger and Lee, 1969; Summers, 1977) to modern program synthesis systems (Solar-Lezama, 2008; Polozov and Gulwani, 2015), to end-to-end code generation via deep neural networks (Mou et al., 2015; Svyatkovskiy et al., 2020; Sun et al., 2020), tremendous efforts have been made to enable machines to automatically write correct programs as part of the quest to artificial general intelligence.

By treating programs as language sequences, neural sequential architectures, such as recurrent neural networks and transformer (Vaswani et al., 2017), can be naturally applied to code generation. In fact, transformer-based techniques (Svyatkovskiy et al., 2020; Sun et al., 2020) have shown the potential of automatic program writing by starting to generate code that is both syntactically correct and consistent in 2020. This progress is significantly furthered when large language models (transformers with billions of parameters) meet the massive open-sourced code data.

![](images/cf80adf5c671b05b1d64f8de73b6af4f6aedd5083b75d0cff228a25e65257914.webp)

![](images/c3ad1a1188a5bf1d7ff88677d7c76c8a39e4e4beebba48723797eacb289ee2eb.webp)

![](images/78e981543f18981b0172c86c1855cc726b9b5af1d6b3897cb1d1cee30d993c1b.webp)  
Figure 1: Summary of CodeGeeX. (a): In supported IDEs, users can interact with CodeGeeX by providing prompts. Different models are used to support three tasks: code generation, code translation and code explanation. (b) and (c): In HumanEval and our newly-proposed HumanEval-X, CodeGeeX shows promising multilingual abilities and consistently outperforms other multilingual code generation models.

Notably, the OpenAI Codex (Chen et al., 2021) model (Python only) with 12 billion (12B) parameters pioneered and demonstrated the potential of large code generation models pre-trained on billions lines of public code. By using the generative pre-training (GPT) strategy, Codex can solve introductory-level programming problems in Python with a high probability. Research studies (Ziegler et al., 2022) also show that $88\%$ of users of GitHub Copilot—a paid service powered by Codex—feel more productive when coding with it. Since then, large pre-trained code models have been extensively developed, including DeepMind AlphaCode (Li et al., 2022), Salesforce CodeGen (Nijkamp et al., 2022), Meta InCoder (Fried et al., 2022), and Google PaLM-Coder-540B (Chowdhery et al., 2022).

In this work, we present CodeGeeX, a multilingual code generation model with 13 billion parameters, pre-trained on a large code corpus of 23 programming languages. It was trained on more than 850 billion tokens on a cluster of 1,536 Ascend 910 AI Processors between April and June 2022, and was publicly released in Sep. 2022 (Cf. the GitHub repo). CodeGeeX has the following properties. First, different from Codex in Chen et al. (2021), both CodeGeeX—the model itself—and how such scale of code models can be pre-trained are open-sourced, facilitating the understanding and advances in pre-trained code generation models. CodeGeeX also supports cross-platform inference on both Ascend and NVIDIA GPUs. Second, in addition to code generation and code completion as Codex and others, CodeGeeX supports the tasks of code explanation and code translation between language pairs (Cf. Figure 1 (a)). Third, it offers consistent performance advantages over well-known multilingual code generation models of the similar scale, including CodeGen-16B, GPT-NeoX-20B, InCode-6.7B, and GPT-J-6B (Cf. Figure 1 (b) and (c)).

We also build the free CodeGeeX extensions in several IDEs, currently including Visual Studio Code, JetBrains, and Tencent Cloud Studio (a Web IDE). It supports several different modes—code completion, function-level generation, code translation, code explanation, and customizable prompting—to help users' programming tasks in real time. Since its release, there are tens of thousands of daily active users, each of which on average makes 250+ API calls per weekday. As of this writing, the CodeGeeX model generates 4.7 billion tokens per week. Our user survey suggests that 83.4% of users feel the CodeGeeX extensions improve their programming efficiency.

Finally, we develop the HumanEval-X benchmark for evaluating multilingual code models as 1) HumanEval (Chen et al., 2021)—developed by OpenAI for evaluating Codex—and other benchmarks (Austin et al., 2021; Hendrycks et al., 2021; Nijkamp et al., 2022) only consist of programming problems in a single language and 2) existing multilingual datasets (Ren et al., 2020; Lu et al., 2021; Zhu et al., 2022) use string similarity metrics like BLEU (Papineni et al., 2002) for evaluation rather than really verify the functional correctness of generated code. Specifically, for each problem—defined only for Python—in HumanEval, we manually rewrite its prompt, canonical solution, and test cases in C++, Java, JavaScript, and Go. In total, HumanEval-X covers 820 hand-written problem-solution pairs (164 problems, each having solutions in 5 languages). Importantly, HumanEval-X support the evaluation of both code generation and code translation between different languages.

Table 1: Large pre-trained language models related to programming languages in the literature.

<table><tr><td></td><td colspan="3">Model Properties</td><td colspan="3">Dataset</td><td colspan="3">Evaluation</td></tr><tr><td></td><td>Open</td><td>Multi-lingual</td><td># Params</td><td>Source</td><td>Languages</td><td>Size</td><td>Multilingual Evaluation</td><td>Translation</td><td>Benchmark</td></tr><tr><td>Codex (Chen et al., 2021)</td><td>✕</td><td>✕</td><td>12B</td><td>Collected</td><td>Python</td><td>Code: 159GB</td><td>✕</td><td>✕</td><td>HumanEval, APPS</td></tr><tr><td>AlphaCode (Li et al., 2022)</td><td>✕</td><td>√</td><td>41B</td><td>Collected</td><td>12 langs</td><td>Code: 715.1GB</td><td>√</td><td>✕</td><td>HumanEval, APPS CodeContest</td></tr><tr><td>PaLM-Coder (Chowdhery et al., 2022)</td><td>✕</td><td>√</td><td>8B, 62B, 540B</td><td>Collected</td><td>Multiple</td><td>Text: 741B tokensCode: 39GB(780B tokens trained)</td><td>√</td><td>√</td><td>HumanEval, MBPP TransCoder, DeepFix</td></tr><tr><td>PolyCoder (Xu et al., 2022)</td><td>√</td><td>√</td><td>2.7B</td><td>Collected</td><td>12 langs</td><td>Code: 253.6GB</td><td>✕</td><td>✕</td><td>HumanEval</td></tr><tr><td>GPT-Neo (Black et al., 2021)</td><td>√</td><td>√</td><td>1.3B, 2.7B</td><td>The Pile</td><td>Multiple</td><td>Text: 730GBCode: 96GB(400B tokens trained)</td><td>✕</td><td>✕</td><td>HumanEval</td></tr><tr><td>GPT-NeoX (Black et al., 2022)</td><td>√</td><td>√</td><td>20B</td><td>The Pile</td><td>Multiple</td><td>Text: 730GBCode: 95GB(473B tokens trained)</td><td>✕</td><td>✕</td><td>HumanEval</td></tr><tr><td>GPT-J (Wang and Komatsuzaki, 2021)</td><td>√</td><td>√</td><td>6B</td><td>The Pile</td><td>Multiple</td><td>Text: 730GBCode: 96GB(473B tokens trained)</td><td>✕</td><td>✕</td><td>HumanEval</td></tr><tr><td>Incoder (Fried et al., 2022)</td><td>√</td><td>√</td><td>1.3B, 6.7B</td><td>Collected</td><td>28 langs</td><td>Code: 159GBStackOverflow: 57GB(60B tokens trained)</td><td>✕</td><td>✕</td><td>HumanEval, MBPP CodeXGLUE</td></tr><tr><td>CodeGen-Multi (Nijkamp et al., 2022)</td><td>√</td><td>√</td><td>6.1B, 16.1B</td><td>BigQuery</td><td>6 langs</td><td>Code: 150B tokensText: 355B tokens(1000B tokens trained)</td><td>✕</td><td>✕</td><td>HumanEval, MTPB</td></tr><tr><td>CodeGen-Mono (Nijkamp et al., 2022)</td><td>√</td><td>✕</td><td>6.1B, 16.1B</td><td>BigPython</td><td>Python</td><td>Code: 150B tokensText: 355B tokens(1300B tokens trained)</td><td>✕</td><td>✕</td><td>HumanEval, MTPB</td></tr><tr><td>CodeGeeX</td><td>√</td><td>√</td><td>13B</td><td>The Pile CodeParrot Collected</td><td>23 langs</td><td>Code: 158B tokens(850B tokens trained)</td><td>√</td><td>√</td><td>HumanEval-X, HumanEval MBPP, CodeXGLUE, XLCoST</td></tr></table>

The contributions of this work can be summarized as follows:

\- We develop and release CodeGeeX, a 13B pre-trained 23-language code generation model that demonstrates consistent outperformance on code generation and translation over its multilingual baselines of the same scale.

\- We build the CodeGeeX extensions on VS Code $^{4}$, JebBrains $^{5}$, and Tencent Cloud Studio. Compared to Copilot, it supports more diverse functions, including code completion, generation, translation, and explanation. According to the user survey, CodeGeeX can improve the coding efficiency for 83.4% of its users.

4 https://marketplace.visualstudio.com/items?itemName=aminer.codegeex
5 https://plugins.jetbrains.com/plugin/20587-codegeex

\- We hand-craft the HumanEval-X benchmark to evaluate multilingual code models for the tasks of code generation and translation in terms of functional correctness, facilitating the understanding and development of pre-trained (multilingual) code models.

## 2 The CodeGeeX Model

CodeGeeX is a multilingual code generation model with 13 billion (13B) parameters, pre-trained on a large code corpus of 23 programming languages. As of June 22, 2022, CodeGeeX has been trained on more than 850 billion tokens on a cluster of 1,536 Ascend 910 AI Processors for over two months.

We introduce the CodeGeeX model and its design choices. The consensus reality is that it is computationally unaffordable to test different architectural designs for large pre-trained models (Brown et al., 2020; Chowdhery et al., 2022; Zhang et al., 2022; Zeng et al., 2022), though they define the inductive bias of models.

### 2.1 CodeGeeX's Architecture

The Transformer Backbone. Similar to recent pre-trained models, such as GPT-3 (Brown et al., 2020), PaLM (Chowdhery et al., 2022), and Codex (Chen et al., 2021), CodeGeeX follows the generative pre-training (GPT) architecture (Radford et al., 2018) with the decoder-only style for autoregressive (programming) language modeling. The core architecture of CodeGeeX is a 39-layer transformer decoder. In each transformer layer (in Figure 2), we apply a multi-head self-attention mechanism (Vaswani et al., 2017) followed by MLP layers, together with layer normalization (Ba et al., 2016) and residual connection (He et al., 2016). We use an approximation of GELU (Gaussian Linear Units) operation (Hendrycks and Gimpel, 2016), namely FastGELU, which is more efficient under the Ascend 910 AI Processor:

$$
\operatorname{FastGELU} \left(X _ {i}\right) = \frac {X _ {i}}{1 + \exp (- 1.702 * | X _ {i} |) * \exp (0.851 * \left(X _ {i} - | X _ {i} |\right))}\tag{1}
$$

![](images/8b9278e2d252497e550705841e592d8947b58ad08ffe29b5e256cbcc81a48b04.webp)  
Figure 2: CodeGeeX's model architecture. CodeGeeX is a code generation model with 13B parameters, consisting of 39-layer left-to-right transformer decoders and a top query layer. It takes text/code tokens as input and outputs the probability of the next token autoregressively.

Generative Pre-Training Objective. By adopting the GPT paradigm (Radford et al., 2019; Chen et al., 2021), we train the model on a large amount of unlabeled code data. The principle is to iteratively take code tokens as input, predict the next token, and compare it with the ground truth. Specifically, for any input sequence $\{x_1, x_2, ..., x_n\}$ of length $n$, the output of CodeGeeX is a probability distribution of the next token $\mathbb{P}(x_{n+1}|x_1, x_2, ..., x_n, \Theta) = p_{n+1} \in [0, 1]^{1 \times v}$, where $\Theta$ represents all parameters of the model and $v$ is the vocabulary size. By comparing it with the real distribution, i.e., a one-hot vector $y_{n+1} \in \{0, 1\}^{1 \times v}$ of the ground-truth token, we can optimize the

cumulative cross-entropy loss:

$$
\mathcal {L} = - \sum_ {n = 1} ^ {N - 1} y _ {n + 1} \log \mathbb {P} (x _ {n + 1} | x _ {1}, x _ {2},..., x _ {n}, \Theta)\tag{2}
$$

The Top Query Layer and Decoding. The original GPT model uses a pooler function to obtain the final output. We use an extra query layer (Zeng et al., 2021) on top of all other transformer layers to obtain the final embedding through attention. As shown in Figure 2, the input of the top query layer replaces the query input $X_{in}$ by the query embedding of position $n + 1$. The final output is multiplied by the transpose of word embedding matrix to get the output probability. For decoding strategies, CodeGeeX supports greedy, temperature sampling, top-k sampling, top-p sampling, and beam search. Finally, detokenization will turn the selected token ID into an actual word.

![](images/17c220859b00eebcc42cc699b17663e41c0eff926c8102f3e76a363cdf2a8415.webp)  
Figure 3: Language distribution and tags of CodeGeeX's data.

### 2.2 Pre-Training Setup

Code Corpus. The training corpus contains two parts. The first part is from open source code datasets, the Pile (Gao et al., 2020) and CodeParrot $^{6}$. The Pile contains a subset of public repositories with more than 100 stars on GitHub, from which we select files of 23 popular programming languages including C++, Python, Java, JavaScript, C, Go, and so on. We identify the programming language of each file based on its suffix and the major language of the repository it belongs to. CodeParrot is another public Python dataset from BigQuery. The second part is supplementary data of Python, Java, and C++ directly scraped from GitHub public repositories that do not appear in the first part. We choose repositories that have at least one star and a total size within 10MB, then we filter out files that: 1) have more than 100 characters per line on average, 2) are automatically generated, 3) have a ratio of alphabet less than 40%, 4) are bigger than 100KB or smaller than 1KB. We format Python code according to the PEP8 standards.

6 https://huggingface.co/datasets/transformersbook/codeparrot

Figure 3 shows the composition of the 158B-token training data, containing 23 programming languages. We divide the training data into segments of equal length. To help the model distinguish between multiple languages, we add a language-specific tag before each segment in the form of [Comment sign]language: [LANG], e.g., # language: Python.

Tokenization. The first step is to convert code snippets into numerical vectors. Considering that 1) there is a large number of natural language comments in code data, 2) the naming of variables, functions, and classes are often meaningful words, we treat code data the same as text data and apply the GPT-2 tokenizer (Radford et al., 2019). It is a BPE (Byte Pair Encoding) (Sennrich et al.,

2015) tokenizer that deals with the open-vocabulary problem using a fixed-size vocabulary with variable-length characters. The initial vocabulary size is 50,000, we encode multiple whitespaces as extra tokens following Chen et al. (2021) to increase the encoding efficiency. Specifically, L whitespaces are represented by $<|\text{extratoken}_X|>$, where $\mathrm{X} = 8 + \mathrm{L}$. Since the vocabulary contains tokens from various natural languages, it allows CodeGeeX to process tokens in languages other than English, like Chinese, French, Russia, Japanese and more. The final vocabulary size is $v = 52, 224$. After tokenization, any code snippet or text description can be transformed into a vector of integers. More details can be found in Appendix A.2.

The Input Word and Positional Embeddings. Given the tokens, the next step is to associate each token with a word embedding. By looking up the token ID in a word embedding matrix $W_{word} \in R^{v \times h}$, where h = 5120 is the hidden size, a learnable embedding $x_{word} \in R^{h}$ is obtained for each token. To capture positional information, we also adopt learnable positional embedding that maps the current position ID to a learnable embedding $x_{pos} \in R^{h}$, from $W_{pos} \in R^{n_{max} \times h}$, where $n_{max} = 2048$ is the maximum sequence length. Then, two embeddings are added to obtain the input embeddings $x_{in} = x_{word} + x_{pos}$ for the model. Finally, the entire sequence can be turned into input embeddings $X_{in} \in R^{n \times h}$, where n is the input sequence length.

### 2.3 CodeGeeX Training

Parallel Training on Ascend 910. CodeGeeX was trained on a cluster of the Ascend 910 AI processors (32GB) with Mindspore (v1.7.0). We faced and addressed numerous unknown technical and engineering challenges during pre-training, as Ascend and Mindspore are relatively new compared to NVIDIA GPUs and PyTorch/TensorFlow. The entire pre-training process takes two months on 192 nodes with 1,536 AI processors, during which the model consumes 850B tokens, equivalent to 5+ epochs (213,000 steps). Detailed configurations can be found in Table 2.

Table 2: Training configuration of CodeGeeX.

<table><tr><td>Category</td><td>Parameter</td><td>Value</td></tr><tr><td rowspan="6">Environment</td><td>Framework</td><td>Mindspore v1.7.0</td></tr><tr><td>Hardwares</td><td>1,536x Ascend 910 AI processors</td></tr><tr><td>Mem per GPU</td><td>32GB</td></tr><tr><td>GPUs per node</td><td>8</td></tr><tr><td>CPUs per node</td><td>192</td></tr><tr><td>RAM per node</td><td>2048GB</td></tr><tr><td rowspan="12">Model</td><td>Model parameters</td><td>13B</td></tr><tr><td>Vocabulary size</td><td>52224</td></tr><tr><td>Position embedding</td><td>Learnable</td></tr><tr><td>Maximum sequence length</td><td>2048</td></tr><tr><td>Hidden size h</td><td>5120</td></tr><tr><td>Feed-forward size 4h</td><td>20480</td></tr><tr><td>Feed-forward activation</td><td>FastGELU</td></tr><tr><td>Layernorm epsilon</td><td>1e-5</td></tr><tr><td>Layernorm precision</td><td>FP32</td></tr><tr><td>Number of attention heads hn</td><td>40</td></tr><tr><td>Attention softmax precision</td><td>FP32</td></tr><tr><td>Dropout rate</td><td>0.1</td></tr><tr><td rowspan="3">Parallelism</td><td>Model parallel size</td><td>8</td></tr><tr><td>Data parallel size</td><td>192</td></tr><tr><td>Global batch size</td><td>3072</td></tr><tr><td rowspan="10">Optimization</td><td>Optimizer</td><td>Adam</td></tr><tr><td>Optimizer parameters</td><td> $\beta_1 = 0.9, \beta_2 = 0.999$ </td></tr><tr><td>Initial/final learning rate</td><td>1e-4/1e-6</td></tr><tr><td>Warm-up step</td><td>2000</td></tr><tr><td>Decay step</td><td>200000</td></tr><tr><td>Learning rate scheduler</td><td>cosine decay</td></tr><tr><td>Loss function L</td><td>Cross entropy</td></tr><tr><td>Loss scaling</td><td>Dynamic</td></tr><tr><td>Loss scaling window</td><td>1000</td></tr><tr><td>Trained steps</td><td>213000</td></tr></table>

To increase training efficiency, we adopt an 8-way model parallel training together with 192-way data parallel training, with ZeRO-2 (Rajbhandari et al., 2020) optimizer enabled to further reduce the memory consumption of optimizer states. Finally, the micro-batch size is 16 per node and the global batch size reaches 3,072.

Specifically, we use Adam optimizer (Kingma and Ba, 2014) to optimize the loss in Equation 2. The model weights are under FP16 format, except that we use FP32 for layer-norm and softmax for higher precision and stability. The model takes about 27GB of GPU memory. We start from an initial learning rate 1e-4, and apply a cosine learning rate decay by:

$$
l r _ {c u r r e n t} = l r _ {m i n} + 0. 5 * (l r _ {m a x} - l r _ {m i n}) * (1 + \cos (\frac {n _ {c u r r e n t}}{n _ {d e c a y}} \pi))\tag{3}
$$

During the two-month training, the training loss of CodeGeeX continues to decrease as the training goes on. We evaluate the checkpoints on HumanEval-X code generation task and observe that the performance is continuously increasing. See details in Figures 13 and 14 in Appendix A.3.

Training Efficiency Optimization. Over the course of the training, we actively attempted to optimize the Mindspore framework to release the power of Ascend 910. Notably, we adopt the following techniques that significantly improve training efficiency:

\- Kernel fusion: We fuse several element-wise operators to improve calculation efficiency on Ascend 910, including Bias+LayerNorm, BatchMatmul+Add, FastGeLU+Matmul, Softmax, etc. We also optimize LayerNorm operator to support multi-core calculation.

\- Auto Tune optimization: When loading models, Mindspore first compiles them to static computational graphs. It uses the Auto Tune tool to optimize the choice of operators (e.g., matrix multiplication in different dimensions). And it applies graph optimization techniques to deal with operator fusion and constant folding.

Table 3 shows the comparison of training efficiency before and after our optimization. The overall efficiency is measured by trained tokens per day. We observe that the efficiency per processor was improved $3 \times$ compared to the non-optimized implementation and the overall token throughput of 1,536 GPUs was improved by $224\%$.

Table 3: Training efficiency (before and after optimization).

<table><tr><td></td><td>Before</td><td>After</td></tr><tr><td>Device</td><td>Ascend 910</td><td>Ascend 910</td></tr><tr><td>#GPUs</td><td>1536</td><td>1536</td></tr><tr><td>Parallelism</td><td>Data parallel + Model parallel</td><td>Data parallel + Model parallel</td></tr><tr><td>Sequence length</td><td>2048</td><td>2048</td></tr><tr><td>Global batch size</td><td>2048</td><td>3072</td></tr><tr><td>Step time(s)</td><td>15s</td><td>10s</td></tr><tr><td>Overall efficiency</td><td>24.2B tokens/day</td><td>54.3B tokens/day</td></tr></table>

### 2.4 Fast Inference

To serve the pre-trained CodeGeeX, we implement a pure PyTorch version of CodeGeeX that supports inference on NVIDIA GPUs. To achieve fast and memory-efficient inference, we apply both quantization and acceleration techniques to the pre-trained CodeGeeX.

Quantization. We apply post-training quantization techniques to decrease memory consumption of CodeGeeX during inference. We transform weights W in all linear transformations from FP16 to INT8 using the common absolute maximum quantization:

$$
W _ {q} = \operatorname{Round} (\frac {W}{\lambda}), \lambda = \frac {\operatorname{Max} (| W |)}{2 ^ {b - 1} - 1}\tag{4}
$$

where b is the bitwidth and b = 8. $\lambda$ is the scaling factor. This quantization transform FP16 values in $[-\text{Max}(|W|), \text{Max}(|W|)]$ to integers between $[-127, 127]$.

As in Table 4, the memory consumption of CodeGeeX decreases from $\sim 26.9\mathrm{GB}$ to $\sim 14.7\mathrm{GB}$ (down by $45.4\%$ ), allowing CodeGeeX inference on one RTX 3090 GPU. Importantly, Figure 4 shows that the quantization only slightly affects the performance on the code generation task (Cf Section 3.2 for details about HumanEval-X.).

Table 4: GPU memory and inference time of CodeGeeX w/ and w/o quantization on different GPUs and frameworks.

<table><tr><td rowspan="2">Implementation</td><td rowspan="2">GPU</td><td rowspan="2">Format</td><td colspan="2">L=128</td><td colspan="2">L=256</td><td colspan="2">L=512</td><td colspan="2">L=1024</td><td colspan="2">L=2048</td></tr><tr><td>Mem (G)</td><td>Time (s)</td><td>Mem (G)</td><td>Time (s)</td><td>Mem (G)</td><td>Time (s)</td><td>Mem (G)</td><td>Time (s)</td><td>Mem (G)</td><td>Time (s)</td></tr><tr><td>Pytorch</td><td>3090</td><td>FP16</td><td colspan="10">OOM</td></tr><tr><td>Pytorch</td><td>A100</td><td>FP16</td><td>26.9</td><td>3.66</td><td>27.1</td><td>7.16</td><td>27.6</td><td>14.35</td><td>28.9</td><td>29.95</td><td>34.6</td><td>63.20</td></tr><tr><td>Megatron</td><td>A100</td><td>FP16</td><td>26.9</td><td>4.55</td><td>27.1</td><td>9.40</td><td>27.6</td><td>18.65</td><td>28.9</td><td>37.63</td><td>34.6</td><td>75.02</td></tr><tr><td>Megatron</td><td>2xA100</td><td>FP16</td><td>17.9</td><td>5.11</td><td>22.1</td><td>10.17</td><td>22.1</td><td>20.42</td><td>22.1</td><td>41.04</td><td>22.1</td><td>82.93</td></tr><tr><td>Megatron</td><td>4xA100</td><td>FP16</td><td>8.0</td><td>5.25</td><td>11.1</td><td>10.35</td><td>11.1</td><td>20.89</td><td>11.1</td><td>41.86</td><td>11.1</td><td>84.95</td></tr><tr><td>Megatron</td><td>8xA100</td><td>FP16</td><td>4.8</td><td>5.47</td><td>5.7</td><td>11.04</td><td>6.3</td><td>22.38</td><td>6.5</td><td>45.50</td><td>6.5</td><td>90.47</td></tr><tr><td>Pytorch</td><td>3090</td><td>INT8</td><td>14.7</td><td>13.82</td><td>15.7</td><td>27.10</td><td>16.1</td><td>55.42</td><td>17.1</td><td>110.83</td><td>18.7</td><td>228.67</td></tr><tr><td>Pytorch</td><td>A100</td><td>INT8</td><td>14.7</td><td>9.40</td><td>15.7</td><td>18.65</td><td>16.1</td><td>37.38</td><td>17.1</td><td>75.60</td><td>18.7</td><td>155.01</td></tr><tr><td>LLM.int8()</td><td>A100</td><td>INT8</td><td>14.7</td><td>20.65</td><td>15.1</td><td>35.86</td><td>15.6</td><td>72.76</td><td>16.7</td><td>147.59</td><td>22.3</td><td>301.93</td></tr><tr><td>Oneflow</td><td>A100</td><td>FP16</td><td>25.9</td><td>2.61</td><td>26.2</td><td>5.25</td><td>27.0</td><td>10.89</td><td>29.0</td><td>22.49</td><td>33.6</td><td>47.54</td></tr><tr><td>Oneflow</td><td>A100</td><td>INT8</td><td>13.6</td><td>1.85</td><td>13.9</td><td>3.73</td><td>14.4</td><td>7.83</td><td>15.9</td><td>16.24</td><td>21.1</td><td>35.98</td></tr><tr><td>FastTrans</td><td>A100</td><td>FP16</td><td>26.0</td><td>2.43</td><td>26.1</td><td>4.93</td><td>26.3</td><td>10.21</td><td>26.7</td><td>22.60</td><td>27.5</td><td>50.09</td></tr><tr><td>FastTrans</td><td>A100</td><td>INT8</td><td>14.9</td><td>1.61</td><td>15.0</td><td>3.24</td><td>15.2</td><td>6.35</td><td>15.6</td><td>14.32</td><td>17.4</td><td>34.96</td></tr></table>

![](images/faa38e49acb3194ecd30757c34b91bd79bd0b0b94c1b5f5abe0c734d76f7302d.webp)  
Figure 4: CodeGeeX vs. its quantized version on code generation of HumanEval-X.

Acceleration. After quantization, we further implement a faster version of CodeGeeX using the NVIDIA FasterTransformer (FastTrans). It supports highly-optimized operations by using layer fusion, GEMM autotuning, and hardware-accelerated functions. For INT8 quantized version, we also implement a custom kernel that accelerates the mixed precision matrix multiplication between INT8 weights and FP16 activation vectors. According to Table 4, the INT8 quantization plus FastTrans implementation achieves the fastest inference speed and the lowest GPU memory consumption on a single GPU. The inference time per token is within 13ms (1.61 seconds / 128 tokens). We also compare the inference speed with implementations in LLM.int() (Dettmers et al., 2022) and Oneflow (Yuan et al., 2021).

## 3 The HumanEval-X Benchmark

We develop the HumanEval-X benchmark $^{7}$ for evaluating multilingual code models. There are 164 code problems defined for five major languages: C++, Java, JavaScript, Go, and Python, resulting in $164 \times 5 = 820$ problem-solution pairs. For each problem, it supports both code generation and code translation. Examples of the problems can be found in Appendix A.5.

7 The HumanEval-X dataset and docker image are at https://hub.docker.com/r/codegeex/codegeex.

### 3.1 HumanEval-X: A Multilingual Benchmark

HumanEval (Chen et al., 2021) has been developed to evaluate Codex by OpenAI. However, similar to MBPP (Austin et al., 2021) and APPS (Hendrycks et al., 2021), it only consists of handcrafted programming problems in Python, thus cannot be directly applied to systematically evaluate the performance of multilingual code generation.

![](images/16d3a00c1c8de92011c2c5172ce88787fdbd8c505f7605383836f462f4eb6e0f.webp)  
Python (Problem 0)  
Java (Problem 0)  
Figure 5: An illustration of code generation and translation tasks in HumanEval-X. Declarations, docstrings, solutions, and test cases are marked with red, green, blue, and purple respectively. Generation uses declaration and docstring as input to generate the solution. Translation uses declaration in both languages and solution in source language as input, to generate solution in the target language (docstring is not used to prevent models from directly solving the problem).

To this end, we propose to develop a multilingual variant of HumanEval, referred to as HumanEval-X. This is not trivial. For each problem, defined only for Python, in HumanEval, we manually rewrite its prompt, canonical solution, and test cases in the other four languages—C++, Java, JavaScript, and Go. Altogether, we have 820 problem-solution pairs in total in HumanEval-X, each comprising the following parts:

\- task\_id: programming language and numerical problem id, e.g., Java/0 represents the 0-th problem in Java;

\- declaration: function declaration including necessary libraries or packages;

\- docstring: description that specifies the functionality and example input/output;

\- prompt: function declaration plus docstring;

\- canonical\_solution: a verified solution to the problem;

\- test: test program including test cases.

Each problem-solution pair in HumanEval-X supports both code generation code translation. An illustrative example is shown in Figure 5. We take the following efforts to make sure that the rewritten code conforms to the programming style of the corresponding language. First, we use the customary naming styles, like CamelCase in Java, Go, and JavaScript, and snake\_case in C++. Second, we put the docstrings before the function declaration in Java, JavaScript, C++, and Go. Symbols in docstrings are modified, e.g., single quotes are replaced by double quotes in some languages, and keywords like True/False, None are also replaced. Third, we refine test cases according to language-specific behaviors, rather than forcing the programs to return the same result for different languages. For example, when converting an integer to a binary string, Python method bin adds a prefix “0b” before the string while Java method Integer.toBinaryString does not, so we remove such prefix in Java test cases. Last, we also take care of the rounding function. In Python, round converts half to the closest even number, unlike in other languages. Thus, we change the test cases to match the rounding implementations in each language.

### 3.2 HumanEval-X: Tasks

In HumanEval-X, we evaluate two tasks: code generation and code translation.

Code Generation. The task of code generation takes a problem description (e.g., “write a factorial function”) as input and generates the solution in the selected languages (Cf Figure 1 (a)). Specifically, the model takes in the prompt including declaration and docstrings, and generates the implementation of the function. Note that HumanEval-X uses the same problem set for all the five languages, thus, for solving each problem, it supports either one single language or multiple languages simultaneously.

Code Translation. The task of code translation takes the implementation of a problem in the source language and generates its counterpart implementation in the target language. Precisely, its input includes the function declaration and a canonical solution in the source language (e.g., Python). The model should translate the solution to the target language. Adding declaration in the target language restricts function names and variable types, making the evaluation easier, especially under the zero-shot setting. To prevent the models from directly solving the problem rather than translating, we do not include the docstrings. HumanEval-X supports the translation between all pairs of 5 languages, that is, in total 20 source-target language pairs.

Metric. For both tasks, we use test cases to evaluate the exact functional correctness of the generated code, measuring the performance with pass@k (Kulal et al., 2019), making it real-world useful and also completely different from the string similarity metrics like BLEU (Papineni et al., 2002), and CodeBLEU (Ren et al., 2020; Lu et al., 2021; Zhu et al., 2022). Specifically, we use the unbiased method to estimate pass@k (Chen et al., 2021):

$$
\text { pass@ } k := \mathbb {E} [ 1 - \frac {\binom {n - c} {k}}{\binom {n} {k}} ], n = 200, k \in \{1, 10, 100\}\tag{5}
$$

where n is the total number of generation (n=200 in this work), k is the sampling budget (typically $k \in \{1, 10, 100\}$ ) and c is the number of samples that pass all test cases. We average over the problem set to get the expectation. $1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}$ is the estimated pass@k for a single problem, and E is the expectation of pass@k over all problems. In practice, we average single-problem pass@k among all test-set problems to get the expectation.

Multilingual Metric with Budget Allocation. Unlike mono-lingual models, multilingual code models can solve problems by allocating generation budgets to various languages to increase the sampling diversity and improve the solve rate. Given a budget k, we can distribute part of it $n_{i}$ to each language with the assignment

$$
\pi = (n _ {1}, n _ {2}, \dots , n _ {m}), \sum_ {i = 1} ^ {m} n _ {i} = k,\tag{6}
$$

where $n_{i}$ is the generation budget assigned to language i, m is the number of candidate languages. Under an assignment $\pi = (n_{1}, \ldots, n_{m})$, for a problem p, the pass@ $k_{\pi}$ can be estimated by:

$$
\operatorname{pass} @ k _ {\pi} = \mathbb {E} [ 1 - \prod_ {i = 1} ^ {m} \frac {\binom {n - c _ {i}} {n _ {i}}}{\binom {n} {n _ {i}}} ],\tag{7}
$$

where n is the total number of generation, $n_{i}$ is the sampling budget and $c_{i}$ is the number of samples that pass all test cases for language i. We show in Section 4.3 that multilingual models can benefit from budget allocation strategies and have higher solve rate than using any single language.

## 4 Evaluating CodeGeeX on HumanEval-X

We evaluate CodeGeeX for the code generation and translation tasks on the multilingual benchmark HumanEval-X. By inheriting from HumanEval, the HumanEval-X results on Python are equivalent to the evaluation on HumanEval.

Table 5: Results of code generation task in HumanEval-X.

<table><tr><td>Language</td><td>Metric</td><td>GPT-J -6B</td><td>GPT-NeoX -20B</td><td>InCoder -6.7B</td><td>CodeGen -Multi-6B</td><td>CodeGen -Multi-16B</td><td>CodeGeeX -13B (ours)</td></tr><tr><td rowspan="3">Python</td><td>pass@1</td><td>11.10%</td><td>13.83%</td><td>16.41%</td><td>19.41%</td><td>19.22%</td><td>22.89%</td></tr><tr><td>pass@10</td><td>18.67%</td><td>22.72%</td><td>26.55%</td><td>30.29%</td><td>34.64%</td><td>39.57%</td></tr><tr><td>pass@100</td><td>30.98%</td><td>39.56%</td><td>43.95%</td><td>49.63%</td><td>55.17%</td><td>60.92%</td></tr><tr><td rowspan="3">C++</td><td>pass@1</td><td>7.54%</td><td>9.90%</td><td>9.50%</td><td>11.44%</td><td>18.05%</td><td>17.06%</td></tr><tr><td>pass@10</td><td>13.67%</td><td>18.99%</td><td>19.30%</td><td>26.23%</td><td>30.84%</td><td>32.21%</td></tr><tr><td>pass@100</td><td>30.16%</td><td>38.75%</td><td>36.10%</td><td>42.82%</td><td>50.90%</td><td>51.00%</td></tr><tr><td rowspan="3">Java</td><td>pass@1</td><td>7.86%</td><td>8.87%</td><td>9.05%</td><td>15.17%</td><td>14.95%</td><td>20.04%</td></tr><tr><td>pass@10</td><td>14.37%</td><td>19.55%</td><td>18.64%</td><td>31.74%</td><td>36.73%</td><td>36.70%</td></tr><tr><td>pass@100</td><td>32.96%</td><td>42.23%</td><td>40.70%</td><td>53.91%</td><td>60.62%</td><td>58.42%</td></tr><tr><td rowspan="3">JavaScript</td><td>pass@1</td><td>8.99%</td><td>11.28%</td><td>12.98%</td><td>15.41%</td><td>18.40%</td><td>17.59%</td></tr><tr><td>pass@10</td><td>16.32%</td><td>20.78%</td><td>22.98%</td><td>27.92%</td><td>32.80%</td><td>32.28%</td></tr><tr><td>pass@100</td><td>33.77%</td><td>42.67%</td><td>43.34%</td><td>48.81%</td><td>56.48%</td><td>56.33%</td></tr><tr><td rowspan="3">Go</td><td>pass@1</td><td>4.01%</td><td>5.00%</td><td>8.68%</td><td>9.98%</td><td>13.03%</td><td>14.43%</td></tr><tr><td>pass@10</td><td>10.81%</td><td>15.70%</td><td>13.80%</td><td>23.26%</td><td>25.46%</td><td>25.68%</td></tr><tr><td>pass@100</td><td>23.70%</td><td>32.08%</td><td>28.31%</td><td>41.01%</td><td>48.77%</td><td>47.14%</td></tr><tr><td rowspan="3">Average</td><td>pass@1</td><td>7.90%</td><td>9.78%</td><td>11.33%</td><td>14.28%</td><td>16.73%</td><td>18.40%</td></tr><tr><td>pass@10</td><td>14.77%</td><td>19.55%</td><td>20.25%</td><td>27.89%</td><td>32.09%</td><td>33.29%</td></tr><tr><td>pass@100</td><td>30.32%</td><td>39.06%</td><td>38.48%</td><td>47.24%</td><td>54.39%</td><td>54.76%</td></tr></table>

### 4.1 Evaluation Settings

Baselines. We compare CodeGeeX with five competitive open-source baselines: GPT-J-6B (Wang and Komatsuzaki, 2021), GPT-NeoX-20B (Black et al., 2022), InCoder-6.7B (Fried et al., 2022), and CodeGen-Multi-6B/16B (Nijkamp et al., 2022). These models are all trained on multilingual code data, but is previously only evaluated in HumanEval (Python). And they are closer to the scale of CodeGeeX or even larger, while smaller models in the literature are ignored. For all baselines, we use the versions available on HuggingFace (Wolf et al., 2019). We follow the experimental settings of HumanEval-X in Section 3.2. Further details can be found in Appendix A.3.

Environment. Experiments are conducted by using the NVIDIA A100-SXM-40GB GPUs with Linux system. We design a distributed framework for generation based on ZeroMQ to balance GPU loads. All generated codes are tested in language-specific environments with necessary packages installed.

Decoding Strategy. We use temperature sampling $(t \in [0,1])$ and nucleus sampling $(p \in [0,1])$ for generation. For CodeGeeX in code generation, we use t = 0.2, p = 0.95 for pass@1 and t = 0.8, p = 0.95 for pass@10 and pass@100 (except for Go and JavaScript, where p = 0.9). For CodeGeeX in code translation, we use t = 0.2, p = 0.95 for pass@1 and t = 0.8, p = 0.95 for pass@10 and pass@100 for all language pairs. For the fine-tuned CodeGeeX-13B-FT used for code translation, we use p = 0.95. For all baselines in both tasks, we use t = 0.2, p = 0.95 for pass@1, t = 0.8, p = 0.95 for pass@10 and pass@100. All pass@k, $k \in \{1, 10, 100\}$ results are estimated with n = 200. The maximum number of generated tokens is set to 1024 for all models.

### 4.2 Results of Code Generation and Translation

Multilingual Code Generation. Table 5 and Figure 6 report the code generation results in terms of the pass@k, $k \in \{1, 10, 100\}$ for CodeGeeX and five baseline models on five programming languages. CodeGeeX significantly outperforms models trained with mixed corpora (GPT-J-6B and GPT-NeoX-20B), even though GPT-NeoX-20B has much more parameters. For models trained on codes, CodeGeeX outperforms those with smaller scales (InCoder-6.7B, CodeGen-Multi-6B) by a large margin, and is competitive with CodeGen-Multi-16B with a larger scale. CodeGeeX achieves the best average performance among all models, even slightly better than the larger CodeGen-Multi-16B in all three metrics (0.37%\~1.67% improvements). When considering individual languages, models have preferences highly related to the training set distribution. For example, the best language for CodeGeeX is Python while the best language for CodeGen-Multi-16B is Java. Examples of CodeGeeX generation can be found in Appendix A.5.

![](images/e45976dabbe38683316c18122c2b891c71d379103eab0a25b7ce902c3e9391b6.webp)  
Figure 6: Results of code generation task in HumanEval-X. Left: Detailed pass@k performance in five languages. Right: CodeGeeX achieves the highest average performance compared with other open-sourced multilingual baselines. We also find that it gains performance when the sampling budgets are properly distributed to multiple languages.

Table 6: Results of code translation task in HumanEval-X.

<table><tr><td rowspan="3"></td><td rowspan="3">Model</td><td colspan="15">Target Language</td></tr><tr><td colspan="3">Python</td><td colspan="3">C++</td><td colspan="3">Java</td><td colspan="3">JavaScript</td><td colspan="3">Go</td></tr><tr><td>@1</td><td>@10</td><td>@100</td><td>@1</td><td>@10</td><td>@100</td><td>@1</td><td>@10</td><td>@100</td><td>@1</td><td>@10</td><td>@100</td><td>@1</td><td>@10</td><td>@100</td></tr><tr><td rowspan="4">Py</td><td>InCoder-6.7B</td><td>-</td><td>-</td><td>-</td><td>26.11</td><td>41.00</td><td>54.25</td><td>26.74</td><td>42.66</td><td>61.20</td><td>37.05</td><td>58.85</td><td>78.91</td><td>15.69</td><td>27.57</td><td>43.67</td></tr><tr><td>CodeGen-Multi-16B</td><td>-</td><td>-</td><td>-</td><td>35.94</td><td>47.81</td><td>59.37</td><td>29.27</td><td>45.70</td><td>64.45</td><td>43.40</td><td>66.26</td><td>82.55</td><td>28.87</td><td>41.01</td><td>57.72</td></tr><tr><td>CodeGeeX-13B</td><td>-</td><td>-</td><td>-</td><td>26.54</td><td>43.56</td><td>56.48</td><td>25.84</td><td>41.52</td><td>59.72</td><td>23.22</td><td>47.33</td><td>65.87</td><td>9.56</td><td>23.83</td><td>33.56</td></tr><tr><td>CodeGeeX-13B-FT</td><td>-</td><td>-</td><td>-</td><td>34.16</td><td>46.86</td><td>61.22</td><td>41.98</td><td>58.17</td><td>72.78</td><td>34.81</td><td>53.05</td><td>66.08</td><td>16.41</td><td>30.76</td><td>46.37</td></tr><tr><td rowspan="4">C++</td><td>InCoder-6.7B</td><td>34.37</td><td>58.41</td><td>78.57</td><td>-</td><td>-</td><td>-</td><td>34.04</td><td>57.02</td><td>68.70</td><td>37.05</td><td>65.05</td><td>79.61</td><td>25.54</td><td>39.11</td><td>58.02</td></tr><tr><td>CodeGen-Multi-16B</td><td>33.83</td><td>55.37</td><td>76.64</td><td>-</td><td>-</td><td>-</td><td>43.20</td><td>69.84</td><td>88.82</td><td>54.51</td><td>71.50</td><td>83.14</td><td>27.94</td><td>49.73</td><td>68.32</td></tr><tr><td>CodeGeeX-13B</td><td>27.18</td><td>49.02</td><td>67.69</td><td>-</td><td>-</td><td>-</td><td>22.56</td><td>40.91</td><td>64.08</td><td>30.23</td><td>55.68</td><td>75.58</td><td>8.64</td><td>18.79</td><td>31.76</td></tr><tr><td>CodeGeeX-13B-FT</td><td>62.79</td><td>80.39</td><td>87.10</td><td>-</td><td>-</td><td>-</td><td>71.68</td><td>81.62</td><td>85.84</td><td>50.83</td><td>64.55</td><td>74.57</td><td>16.71</td><td>34.18</td><td>52.98</td></tr><tr><td rowspan="4">Java</td><td>InCoder-6.7B</td><td>42.76</td><td>65.55</td><td>80.43</td><td>40.01</td><td>55.17</td><td>70.39</td><td>-</td><td>-</td><td>-</td><td>43.20</td><td>68.24</td><td>84.39</td><td>21.58</td><td>35.20</td><td>54.97</td></tr><tr><td>CodeGen-Multi-16B</td><td>52.73</td><td>69.30</td><td>82.74</td><td>41.42</td><td>54.68</td><td>65.50</td><td>-</td><td>-</td><td>-</td><td>57.65</td><td>67.90</td><td>79.22</td><td>34.00</td><td>48.49</td><td>67.94</td></tr><tr><td>CodeGeeX-13B</td><td>43.41</td><td>68.46</td><td>84.03</td><td>39.33</td><td>58.48</td><td>72.36</td><td>-</td><td>-</td><td>-</td><td>44.19</td><td>64.22</td><td>82.89</td><td>17.17</td><td>32.74</td><td>47.71</td></tr><tr><td>CodeGeeX-13B-FT</td><td>75.03</td><td>87.71</td><td>95.13</td><td>49.67</td><td>65.65</td><td>75.40</td><td>-</td><td>-</td><td>-</td><td>49.95</td><td>62.82</td><td>79.64</td><td>18.85</td><td>32.92</td><td>48.93</td></tr><tr><td rowspan="4">JS</td><td>InCoder-6.7B</td><td>23.18</td><td>50.47</td><td>67.26</td><td>35.47</td><td>54.48</td><td>70.71</td><td>30.67</td><td>50.90</td><td>71.03</td><td>-</td><td>-</td><td>-</td><td>25.79</td><td>42.96</td><td>61.47</td></tr><tr><td>CodeGen-Multi-16B</td><td>35.52</td><td>52.23</td><td>69.78</td><td>35.41</td><td>53.12</td><td>64.47</td><td>33.79</td><td>56.06</td><td>74.00</td><td>-</td><td>-</td><td>-</td><td>33.38</td><td>49.08</td><td>64.14</td></tr><tr><td>CodeGeeX-13B</td><td>31.15</td><td>54.02</td><td>72.36</td><td>30.32</td><td>51.63</td><td>69.37</td><td>24.68</td><td>48.35</td><td>69.03</td><td>-</td><td>-</td><td>-</td><td>11.91</td><td>26.39</td><td>39.81</td></tr><tr><td>CodeGeeX-13B-FT</td><td>67.63</td><td>81.88</td><td>89.30</td><td>46.87</td><td>60.82</td><td>73.18</td><td>56.55</td><td>70.27</td><td>80.71</td><td>-</td><td>-</td><td>-</td><td>16.46</td><td>32.99</td><td>50.29</td></tr><tr><td rowspan="4">Go</td><td>InCoder-6.7B</td><td>34.14</td><td>54.52</td><td>70.88</td><td>30.45</td><td>48.47</td><td>62.81</td><td>34.52</td><td>53.95</td><td>69.92</td><td>39.37</td><td>63.63</td><td>80.75</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CodeGen-Multi-16B</td><td>38.32</td><td>50.57</td><td>68.65</td><td>32.95</td><td>45.88</td><td>59.56</td><td>36.55</td><td>59.12</td><td>78.70</td><td>38.93</td><td>56.68</td><td>70.68</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CodeGeeX-13B</td><td>35.92</td><td>56.02</td><td>77.32</td><td>29.83</td><td>41.98</td><td>58.15</td><td>22.89</td><td>41.04</td><td>61.46</td><td>25.24</td><td>46.50</td><td>69.93</td><td>-</td><td>-</td><td>-</td></tr><tr><td>CodeGeeX-13B-FT</td><td>57.98</td><td>79.04</td><td>93.57</td><td>38.97</td><td>53.05</td><td>63.92</td><td>54.22</td><td>69.03</td><td>79.40</td><td>43.07</td><td>59.78</td><td>74.04</td><td>-</td><td>-</td><td>-</td></tr></table>

Cross-Lingual Code Translation. Table 6 illustrates the results on code translation. For CodeGeeX, we evaluate both the original version CodeGeeX-13B and the fine-tuned CodeGeeX-13B-FT. CodeGeeX-13B-FT is first fine-tuned using the training set of code translation task in XLCoST (Zhu et al., 2022), and then continuously fine-tuned by a small amount of Go data (since Go is missing in XLCoST). Among all translation pairs, CodeGeeX-13B-FT performs the best on pass@100 in 11 out of the 20, while CodeGen-Multi-16B is the best on 7 of them. We also observe a clear preference of languages by different models. CodeGeeX performs the best when translating other languages to Python and C++, while CodeGen-Multi-16B performs better when translating to JavaScript and Go.

Test Result Analysis. We group the samples' test results into five categories: passing, wrong answer, runtime error, syntax/semantic error and unfinished generation, and calculate the proportion of results for each model. Runtime error includes out-of-bound index, wrong string format, etc; syntax/semantic error indicates errors detected by syntax or semantic check, like compilation error in compiled languages and syntax, undefined or type error in interpreted languages; unfinished generation means failing to complete one function within maximum length.

![](images/8b0a52d9834c957ad681540437d572284e165993608ef7e388d756bbb1e8035d.webp)  
Figure 7: Left: the proportions of running results of four models for each language. Right: the average result ratios across four models, with lines representing minimum and maximum values. For each model and each language, we study 200 samples generated under t = 0.8 and p = 0.95.

![](images/cdca60129372e955f46b47eaef3c700c5210a22f91b37d625f9941332971ac90.webp)

![](images/ab0e016f3bf4f5392b7eb89891773e8d1954b4206ac52041d5d109ed18b21dda.webp)  
Figure 8: In HumanEval-X, each problem's pass rate varies when generating in different programming languages with CodeGeeX. Left: $t = 0.2$, $p = 0.95$; Right: $t = 0.8$, $p = 0.95$.

Figure 7 shows the proportions of running results of four models. For all languages, the most common error type is wrong answer, with ratio ranging from 0.44 to 0.75 except for Go, showing that code generation models at the current stage mainly suffer from incorrect code logic rather than semantics. Go samples have a high syntax error rate, which may be due to Go having strict restrictions on syntax and forbidding unused variables and imports, failing to compile many logically correct codes. CodeGeeX has less rate to generate code that produces runtime, syntax, or semantic errors.

### 4.3 The Multilingual Pre-Training Helps Problem Solving

We perform studies to understand whether and how multilingual pre-training can benefit problem-solving of CodeGeeX.

Exploration vs. Exploitation under Fixed Budgets. Given a fixed budget $k$, pass@k evaluates the ability of models generating at least 1 correct solution under $k$ generations. Previous works (Chen et al., 2021; Li et al., 2022) have already discovered that there's a trade-off between exploration and exploitation: When the budget is small, it is better to use a low temperature to ensure accuracy on easy problems. When the budget is large, instead, adjusting a higher temperature is vital, as it makes the model more likely to find at least one solution for difficult problems.

Table 7: Results for fixed-budget multilingual generation on HumanEval-X.

<table><tr><td>Metric</td><td>Method</td><td>GPT-J-6B</td><td>GPT-NeoX-20B</td><td>InCoder-6.7B</td><td>CodeGen-Multi-6B</td><td>CodeGen-Multi-16B</td><td>CodeGeeX-13B</td></tr><tr><td rowspan="3"> $pass@k_{\pi}$  $(k=100)$ </td><td>Best Single</td><td>33.77%</td><td>42.67%</td><td>43.95%</td><td>53.19%</td><td>60.62%</td><td>60.92%</td></tr><tr><td>Uniform</td><td>36.40%</td><td>44.75%</td><td>43.89%</td><td>53.47%</td><td>61.01%</td><td>62.41%</td></tr><tr><td>Weighted</td><td>36.76%</td><td>44.97%</td><td>45.60%</td><td>53.94%</td><td>61.34%</td><td>62.95%</td></tr></table>

Pass Rate Distribution vs. Languages. Unlike monolingual models, multilingual models can solve problems using various programming languages. In Figure 8, we observe that the pass rate distribution of problems against different languages are diverse. This inspires us to use budget allocation methods to help improve the diversity of the generated solutions.

Budget Allocation Strategies. We compare three basic strategies: Best Single chooses a single language with the best performance; Uniform allocates the budget uniformly; Weighted allocates the budget to multiple languages based on their proportions in the training corpus (detailed weights can be found in Appendix Table 9). Table 7 illustrates how budget allocation improves the multilingual generation. Both Uniform and Weighted outperform Best Single by promoting a more diverse generation, which gives a higher chance of solving problems. Weighted is slightly better due to the prior knowledge on the model. For model-wise comparison, CodeGeeX shows up a decent advantage over other baselines in both strategies, which suggests that it might have a more diverse solution set under multiple languages. Programming languages are created with a specific purpose and unique design; in real-world scenarios, multilingual models might take this advantage for certain tasks.

![](images/007f166aef4d62e8eb1cbab04270762935d9b419490f0a901b738ab650da2135.webp)

![](images/bfe59d01f8eeafa7ae454d3e302f3af990ecbc671ed58277b143577330db3ee7.webp)

![](images/8f72bdf801c59b46d97ddfb1dcd8eb704fb5d04999341598007274f71b3f15fa.webp)

![](images/336b9ba8d9f1039af57dc62150e4a0de58ab5cfc08f7db70a0e4b57b0386431f.webp)  
Figure 9: The performance of translating A-to-B is negatively correlated with B-to-A. Such asymmetry indicates that multilingual models still lack of high-level understanding between languages.

Negative Correlations in Pair-Language Translation. When evaluating the translation ability in HumanEval-X, an interesting observation is that the performance of A-to-B and B-to-A are usually negatively-correlated, shown in Figure 9. Such asymmetry suggests that multilingual code generation models may have imbalanced focus on source and target languages during code translation. We provide two possible explanations. First, language distributions in training corpus differ a lot, resulting in different level of generation ability. For example, the ratio of Python is 26.6% (vs. Go 4.7%) in CodeGeeX training corpus, and average pass@100 of Others-to-Python reaches \~90% (vs. Others-to-Go only \~50%). Second, some languages are themselves harder to automatically write with syntactic and semantic accuracy due to language-dependent features, affecting translation performance as target languages. For instance, Go, which models translate poorly into, has more constraints on syntax level, forbidding unused variables or imports.

## 5 The CodeGeeX Tools and Users

Based on CodeGeeX, we build open-source extensions for IDEs including VS Code, JetBrains and Cloud Studio. The extensions support code generation, completion, translation and explanation, aiming at improving the development efficiency of programmers. As of this writing, CodeGeeX has served tens of thousands of users, with an average of 250+ API calls per active user per weekday. It currently generates 4.7+ billion tokens per week, which has been steadily growing since its release.

![](images/78c89f6699f05f2bc58798dfe920f13c71fe1d91f7fdd534cd9b19d72a6c2598.webp)  
Figure 10: Profession vs. satisfaction. Left: Profession distribution. Right: Averaged rating score of CodeGeeX extensions.

![](images/53ec041aa17c79cf841353f98b78b053a52d9e257dc7259eadafac6b8cd66a5a.webp)  
Figure 11: Survey on "Has CodeGeeX improved your coding efficiency?". Over 83.4% of users have positive answers.

We perform a survey on CodeGeeX's user experience from 168 users covering front-end developer, backend developer, full stack engineer, algorithm engineer, students, researcher, and other programmers. Figure 10 illustrates users' profession distribution and the satisfaction score. We evaluate the satisfaction considering five dimensions, "Ease of Use", "Reliability", "Feature", "Visual", "Speed", each scored from 0 to 5. Figure 10 shows that the majority of users have positive experiences with CodeGeeX, especially for researchers and students, while there is still room for improvement for professional developers. This can be interpreted by our training code corpus: open-sourced repositories contain many introductory or research projects, while production codes are often close-sourced. To increase the CodeGeeX's capability in professional domain, these codes are needed in the future.

We further investigate how multilinguality of CodeGeeX help coding. Figure 11 illustrates how users evaluate the helpfulness of CodeGeeX during development. There are on average over 83.4% of users think CodeGeeX can improve or slightly increase their coding efficiency, especially for mainstream programming languages like Go, C++, Python, C, C#, etc. Note that these well-performing programming languages also appear more frequently in the training data (Figure 3), which encourages us to train CodeGeeX on more language-specific data to enhance its capability.

## 6 Conclusion

We introduce CodeGeeX, a 13B pre-trained 23-language code generation model, as well as we build HumanEval-X, to fill the gap of multilingual code generation. CodeGeeX consistently outperforms open-sourced multilingual baselines of the same scale on code generation and translation tasks. The extensions built on CodeGeeX bring significant benefits in increasing coding efficiency. The multilinguality of CodeGeeX brings the potential of solving problems with an ubiquitous set of formalized languages. We open sourced CodeGeeX aiming to help researchers and developers to widely take benefit of large pre-trained models for code generation.

The multilingual ability of CodeGeeX shows the potential of solving problems with a ubiquitous set of formalized languages. Here, we share three of our observations as the future directions.

First, we find that the model capacity is essential for multilingual programming ability. It is not trivial for the model to benefit from learning multiple languages. Human programmers can abstract the high-level concept of programming, thus learning one language can help them master the others. On the contrary, the model seems to require a large capacity to concurrently store the knowledge of each language. How to help the model extract the most essential knowledge of programming remains a research challenge.

Second, similar to others, CodeGeeX shows the reasoning potential as a model though its lack of strong generality. We demonstrate that CodeGeeX can solve problems in different languages. However, the pass rate distribution varies a lot among languages, i.e., it is not able to solve the same problem using different languages on occasion. We assume that this could probably be related to some language-specific features (e.g., some problems are easier to solve in Python), or it could be simply due to the appearance of a similar language-specific implementation in training data. Either case, there is a long way to go for the model to have a reliable reasoning ability.

Third, the few-shot ability of CodeGeeX is worth exploration. Instead of using costly fine-tuning approaches, we may do priming using a few examples and make the model achieve comparable performance. Recent works like chain-of-thought (CoT) prompting (Wei et al., 2022) have shown impressive results using such an approach, inspiring us to examine CoT in code models.

## Acknowledgement

This research was supported by Natural Science Foundation of China (NSFC) for Distinguished Young Scholars No. 61825602, NSFC No. 62276148 and a research fund from Zhipu.AI. We give our special thanks to Wenguang Chen from Tsinghua, the Peng Cheng Laboratory, and Zhipu.AI for sponsoring the training and inference GPU resources. We thank all our collaborators and partners from Tsinghua KEG, IIIS, Peng Cheng Laboratory, and Zhipu.AI, including Aohan Zeng, Wendi Zheng, Lilong Xue, Yifeng Liu, Yanru Chen, Yichen Xu, Qingyu Chen, Zhongqi Li, Gaojun Fan, Yifan Yao, Qihui Deng, Bin Zhou, Ruijie Cheng, Peinan Yu, Jingyao Zhang, Bowen Huang, Zhaoyu Wang, Jiecai Shan, Xuyang Ding, Xuan Xue, and Peng Zhang.

## References

Wasi Uddin Ahmad, Saikat Chakraborty, Baishakhi Ray, and Kai-Wei Chang. 2021. Unified pre-training for program understanding and generation. arXiv preprint arXiv:2103.06333.

Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie Cai, Michael Terry, Quoc Le, et al. 2021. Program synthesis with large language models. arXiv preprint arXiv:2108.07732.

Jimmy Lei Ba, Jamie Ryan Kiros, and Geoffrey E Hinton. 2016. Layer normalization. arXiv preprint arXiv:1607.06450.

Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, Laurence Golding, Horace He, Connor Leahy, Kyle McDonell, Jason Phang, et al. 2022. Gpt-neox-20b: An open-source autoregressive language model. arXiv preprint arXiv:2204.06745.

Sid Black, Leo Gao, Phil Wang, Connor Leahy, and Stella Biderman. 2021. Gpt-neo: Large scale autoregressive language modeling with mesh-tensorflow. If you use this software, please cite it using these metadata, 58.

Tom Brown, Benjamin Mann, Nick Ryder, Melanie Subbiah, Jared D Kaplan, Prafulla Dhariwal, Arvind Neelakantan, Pranav Shyam, Girish Sastry, Amanda Askell, et al. 2020. Language models are few-shot learners. Advances in neural information processing systems, 33:1877–1901.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Ponde de Oliveira Pinto, Jared Kaplan, Harri Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, et al. 2021. Evaluating large language models trained on code. arXiv preprint arXiv:2107.03374.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, and et al. 2022. Palm: Scaling language modeling with pathways.

Tim Dettmers, Mike Lewis, Younes Belkada, and Luke Zettlemoyer. 2022. Llm. int8(): 8-bit matrix multiplication for transformers at scale. arXiv preprint arXiv:2208.07339.

Zhangyin Feng, Daya Guo, Duyu Tang, Nan Duan, Xiaocheng Feng, Ming Gong, Linjun Shou, Bing Qin, Ting Liu, Daxin Jiang, et al. 2020. Codebert: A pre-trained model for programming and natural languages. arXiv preprint arXiv:2002.08155.

Daniel Fried, Armen Aghajanyan, Jessy Lin, Sida Wang, Eric Wallace, Freda Shi, Ruiqi Zhong, Wen-tau Yih, Luke Zettlemoyer, and Mike Lewis. 2022. Incoder: A generative model for code infilling and synthesis. arXiv preprint arXiv:2204.05999.

Leo Gao, Stella Biderman, Sid Black, Laurence Golding, Travis Hoppe, Charles Foster, Jason Phang, Horace He, Anish Thite, Noa Nabeshima, et al. 2020. The pile: An 800gb dataset of diverse text for language modeling. arXiv preprint arXiv:2101.00027.

Kaiming He, Xiangyu Zhang, Shaoqing Ren, and Jian Sun. 2016. Deep residual learning for image recognition. In Proceedings of the IEEE conference on computer vision and pattern recognition, pages 770–778.

Dan Hendrycks, Steven Basart, Saurav Kadavath, Mantas Mazeika, Akul Arora, Ethan Guo, Collin Burns, Samir Puranik, Horace He, Dawn Song, et al. 2021. Measuring coding challenge competence with apps. arXiv preprint arXiv:2105.09938.

Dan Hendrycks and Kevin Gimpel. 2016. Gaussian error linear units (gelus). arXiv preprint arXiv:1606.08415.

Diederik P Kingma and Jimmy Ba. 2014. Adam: A method for stochastic optimization. arXiv preprint arXiv:1412.6980.

Sumith Kulal, Panupong Pasupat, Kartik Chandra, Mina Lee, Oded Padon, Alex Aiken, and Percy S Liang. 2019. Spoc: Search-based pseudocode to code. In Advances in Neural Information Processing Systems, volume 32. Curran Associates, Inc.

Yujia Li, David Choi, Junyoung Chung, Nate Kushman, Julian Schrittwieser, Rémi Leblond, Tom Eccles, James Keeling, Felix Gimeno, Agustin Dal Lago, et al. 2022. Competition-level code generation with alphacode. arXiv preprint arXiv:2203.07814.

Shuai Lu, Daya Guo, Shuo Ren, Junjie Huang, Alexey Svyatkovskiy, Ambrosio Blanco, Colin Clement, Dawn Drain, Daxin Jiang, Duyu Tang, et al. 2021. Codexglue: A machine learning benchmark dataset for code understanding and generation. arXiv preprint arXiv:2102.04664.

Lili Mou, Rui Men, Ge Li, Lu Zhang, and Zhi Jin. 2015. On end-to-end program generation from user intention by deep neural networks. arXiv preprint arXiv:1510.07211.

Erik Nijkamp, Bo Pang, Hiroaki Hayashi, Lifu Tu, Huan Wang, Yingbo Zhou, Silvio Savarese, and Caiming Xiong. 2022. A conversational paradigm for program synthesis. arXiv preprint arXiv:2203.13474.

Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. 2002. Bleu: a method for automatic evaluation of machine translation. In Proceedings of the 40th annual meeting of the Association for Computational Linguistics, pages 311–318.

Long Phan, Hieu Tran, Daniel Le, Hieu Nguyen, James Anibal, Alec Peltekian, and Yanfang Ye. 2021. Cotext: Multi-task learning with code-text transformer. arXiv preprint arXiv:2105.08645.

Oleksandr Polozov and Sumit Gulwani. 2015. Flashmeta: A framework for inductive program synthesis. In Proceedings of the 2015 ACM SIGPLAN International Conference on Object-Oriented Programming, Systems, Languages, and Applications, pages 107–126.

Weizhen Qi, Yeyun Gong, Yu Yan, Can Xu, Bolun Yao, Bartuer Zhou, Biao Cheng, Daxin Jiang, Jiusheng Chen, Ruofei Zhang, et al. 2021. Prophetnet-x: large-scale pre-training models for english, chinese, multi-lingual, dialog, and code generation. arXiv preprint arXiv:2104.08006.

Alec Radford, Karthik Narasimhan, Tim Salimans, and Ilya Sutskever. 2018. Improving language understanding by generative pre training.

Alec Radford, Jeffrey Wu, Rewon Child, David Luan, Dario Amodei, Ilya Sutskever, et al. 2019. Language models are unsupervised multitask learners. OpenAI blog, 1(8):9.

Samyam Rajbhandari, Jeff Rasley, Olatunji Ruwase, and Yuxiong He. 2020. Zero: Memory optimizations toward training trillion parameter models. In SC20: International Conference for High Performance Computing, Networking, Storage and Analysis, pages 1–16. IEEE.

Shuo Ren, Daya Guo, Shuai Lu, Long Zhou, Shujie Liu, Duyu Tang, Neel Sundaresan, Ming Zhou, Ambrosio Blanco, and Shuai Ma. 2020. Codebleu: a method for automatic evaluation of code synthesis. arXiv preprint arXiv:2009.10297.

Rico Sennrich, Barry Haddow, and Alexandra Birch. 2015. Neural machine translation of rare words with subword units. arXiv preprint arXiv:1508.07909.

Armando Solar-Lezama. 2008. Program synthesis by sketching. University of California, Berkeley.

Phillip D Summers. 1977. A methodology for lisp program construction from examples. Journal of the ACM (JACM), 24(1):161–175.

Zeyu Sun, Qihao Zhu, Yingfei Xiong, Yican Sun, Lili Mou, and Lu Zhang. 2020. Treegen: A tree-based transformer architecture for code generation. In Proceedings of the AAAI Conference on Artificial Intelligence, volume 34, pages 8984–8991.

Alexey Svyatkovskiy, Shao Kun Deng, Shengyu Fu, and Neel Sundaresan. 2020. Intellicode compose: Code generation using transformer. In Proceedings of the 28th ACM Joint Meeting on European Software Engineering Conference and Symposium on the Foundations of Software Engineering, pages 1433–1443.

Romal Thoppilan, Daniel De Freitas, Jamie Hall, Noam Shazeer, Apoorv Kulshreshtha, Heng-Tze Cheng, Alicia Jin, Taylor Bos, Leslie Baker, Yu Du, et al. 2022. Lamda: Language models for dialog applications. arXiv preprint arXiv:2201.08239.

Lewis Tunstall, Leandro von Werra, and Thomas Wolf. 2022. Natural language processing with transformers. "O'Reilly Media, Inc.".

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. 2017. Attention is all you need. In Advances in Neural Information Processing Systems, volume 30. Curran Associates, Inc.

Richard J Waldinger and Richard CT Lee. 1969. Prow: A step toward automatic program writing. In Proceedings of the 1st international joint conference on Artificial intelligence, pages 241–252.

Ben Wang and Aran Komatsuzaki. 2021. Gpt-j-6b: A 6 billion parameter autoregressive language model.

Yue Wang, Weishi Wang, Shafiq Joty, and Steven CH Hoi. 2021. Codet5: Identifier-aware unified pre-trained encoder-decoder models for code understanding and generation. arXiv preprint arXiv:2109.00859.

Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Ed Chi, Quoc Le, and Denny Zhou. 2022. Chain of thought prompting elicits reasoning in large language models. arXiv preprint arXiv:2201.11903.

Thomas Wolf, Lysandre Debut, Victor Sanh, Julien Chaumond, Clement Delangue, Anthony Moi, Pierric Cistac, Tim Rault, Rémi Louf, Morgan Funtowicz, et al. 2019. Huggingface's transformers: State-of-the-art natural language processing. arXiv preprint arXiv:1910.03771.

Frank F Xu, Uri Alon, Graham Neubig, and Vincent Josua Hellendoorn. 2022. A systematic evaluation of large language models of code. In Proceedings of the 6th ACM SIGPLAN International Symposium on Machine Programming, pages 1–10.

Jinhui Yuan, Xinqi Li, Cheng Cheng, Juncheng Liu, Ran Guo, Shenghang Cai, Chi Yao, Fei Yang, Xiaodong Yi, Chuan Wu, et al. 2021. Oneflow: Redesign the distributed deep learning framework from scratch. arXiv preprint arXiv:2110.15032.

Aohan Zeng, Xiao Liu, Zhengxiao Du, Zihan Wang, Hanyu Lai, Ming Ding, Zhuoyi Yang, Yifan Xu, Wendi Zheng, Xiao Xia, et al. 2022. Glm-130b: An open bilingual pre-trained model. arXiv preprint arXiv:2210.02414.

Wei Zeng, Xiaozhe Ren, Teng Su, Hui Wang, Yi Liao, Zhiwei Wang, Xin Jiang, ZhenZhang Yang, Kaisheng Wang, Xiaoda Zhang, Chen Li, Ziyan Gong, Yifan Yao, Xinjing Huang, Jun Wang, Jianfeng Yu, Qi Guo, Yue Yu, Yan Zhang, Jin Wang, Hengtao Tao, Dasen Yan, Zexuan Yi, Fang Peng, Fangqing Jiang, Han Zhang, Lingfeng Deng, Yehong Zhang, Zhe Lin, Chao Zhang, Shaojie Zhang, Mingyue Guo, Shanzhi Gu, Gaojun Fan, Yaowei Wang, Xuefeng Jin, Qun Liu, and Yonghong Tian. 2021. Pangu- $\alpha$: Large-scale autoregressive pretrained chinese language models with auto-parallel computation.

Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona Diab, Xian Li, Xi Victoria Lin, et al. 2022. Opt: Open pre-trained transformer language models. arXiv preprint arXiv:2205.01068.

Ming Zhu, Aneesh Jain, Karthik Suresh, Roshan Ravindran, Sindhu Tipirneni, and Chandan K Reddy. 2022. Xlcost: A benchmark dataset for cross-lingual code intelligence. arXiv preprint arXiv:2206.08474.

Albert Ziegler, Eirini Kalliamvakou, X Alice Li, Andrew Rice, Devon Rifkin, Shawn Simister, Ganesh Sittampalam, and Edward Aftandilian. 2022. Productivity assessment of neural code completion. In Proceedings of the 6th ACM SIGPLAN International Symposium on Machine Programming, pages 21–29.

## A Appendix

1 Introduction 1
2 The CodeGeeX Model 3
2.1 CodeGeeX's Architecture . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 4
2.2 Pre-Training Setup . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 5
2.3 CodeGeeX Training. 6
2.4 Fast Inference. 7
3 The HumanEval-X Benchmark 8
3.1 HumanEval-X: A Multilingual Benchmark. 8
3.2 HumanEval-X: Tasks. 10
4 Evaluating CodeGeeX on HumanEval-X 10
4.1 Evaluation Settings. 11
4.2 Results of Code Generation and Translation. 11
4.3 The Multilingual Pre-Training Helps Problem Solving. 13
5 The CodeGeeX Tools and Users 14
6 Conclusion 15
A Appendix 20
A.1 Statistics of Code Corpus. 21
A.2 Tokenization of CodeGeeX. 21
A.2.1 Details of Budget Allocation Strategies. 21
A.3 Evaluation on HumanEval-X (Additional). 23
A.4 Evaluation on Other Benchmarks. 24
A.4.1 Evaluation on HumanEval. 24
A.4.2 Evaluation on MBPP. 24
A.4.3 Evaluation on CodeXGLUE. 24
A.4.4 Evaluation on XLCoST. 25
A.5 Examples of CodeGeeX Generation. 27

### A.1 Statistics of Code Corpus

Table 8 summarizes the composition of CodeGeeX's code corpus.

Table 8: Composition of our code corpus for pre-training.

<table><tr><td>Language</td><td># Tokens (B)</td><td>% Tokens (%)</td><td>Language Tag</td></tr><tr><td>C++</td><td>45.2283</td><td>28.4963</td><td>// language: C++</td></tr><tr><td>Python</td><td>42.3250</td><td>26.667</td><td># language: Python</td></tr><tr><td>Java</td><td>25.3667</td><td>15.9824</td><td>// language: Java</td></tr><tr><td>JavaScript</td><td>11.3165</td><td>7.13</td><td>// language: JavaScript</td></tr><tr><td>C</td><td>10.6590</td><td>6.7157</td><td>// language: C</td></tr><tr><td>Go</td><td>7.4774</td><td>4.7112</td><td>// language: Go</td></tr><tr><td>HTML</td><td>4.9355</td><td>3.1096</td><td>&lt;!–language: HTML-&gt;</td></tr><tr><td>Shell</td><td>2.7498</td><td>1.7325</td><td># language: Shell</td></tr><tr><td>PHP</td><td>2.1698</td><td>1.3671</td><td>// language: PHP</td></tr><tr><td>CSS</td><td>1.5674</td><td>0.9876</td><td>/* language: CSS */</td></tr><tr><td>TypeScript</td><td>1.1667</td><td>0.7351</td><td>// language: TypeScript</td></tr><tr><td>SQL</td><td>1.1533</td><td>0.7267</td><td>– language: SQL</td></tr><tr><td>TeX</td><td>0.8257</td><td>0.5202</td><td>% language: TeX</td></tr><tr><td>Rust</td><td>0.5228</td><td>0.3294</td><td>// language: Rust</td></tr><tr><td>Objective-C</td><td>0.4526</td><td>0.2851</td><td>// language: Objective-C</td></tr><tr><td>Scala</td><td>0.3786</td><td>0.2385</td><td>// language: Scala</td></tr><tr><td>Kotlin</td><td>0.1707</td><td>0.1075</td><td>// language: Kotlin</td></tr><tr><td>Pascal</td><td>0.0839</td><td>0.0529</td><td>// language: Pascal</td></tr><tr><td>Fortran</td><td>0.077</td><td>0.0485</td><td>!language: Fortran</td></tr><tr><td>R</td><td>0.0447</td><td>0.0281</td><td># language: R</td></tr><tr><td>Cuda</td><td>0.0223</td><td>0.014</td><td>// language: Cuda</td></tr><tr><td>C#</td><td>0.0218</td><td>0.0138</td><td>// language: C#</td></tr><tr><td>Objective-C++</td><td>0.0014</td><td>0.0009</td><td>// language: Objective-C++</td></tr></table>

### A.2 Tokenization of CodeGeeX

Given a code snippet as in Figure 12, it is first separated into token pieces by the tokenizer. Then, each token is mapped to an integer according to its ID in the pre-defined dictionary. For example, 4 or 8 whitespaces (one or two indents in Python) are concatenated to $<|\text{extratoken\_12}|>$ or $<|\text{extratoken\_16}|>$, respectively. Note that in Figure Figure 12, tokens are starting with "\_", which represents whitespace and is often used to indicate if the token appears in the middle of a sentence. After tokenization, any code snippet or text description can be transformed into a vector of integers.

#### A.2.1 Details of Budget Allocation Strategies

We compare three strategies: Best Single, choose a single language with the best performance; Uniform, allocate the budget uniformly; Weighted, allocate the budget to multiple languages based their proportions in the training corpus. Detailed weights can be found in Table 9. The allocation of CodeGen-Multi-16B and InCoder-6.7B are extracted from the training corpora description in the original papers. The allocation of GPT-J-6B/GPT-NeoX-20B are from the number of tokens in the GitHub section of the Pile.

Table 9: Detailed assignment of budget allocation strategies. Given budget k = 100, Weighted distribute the budgets according to the proportions of language in the training corpus of each model.

<table><tr><td>Strategy</td><td>Model</td><td>Python</td><td>C++</td><td>Java</td><td>JavaScript</td><td>Go</td></tr><tr><td>Uniform</td><td>All</td><td>20</td><td>20</td><td>20</td><td>20</td><td>20</td></tr><tr><td rowspan="5">Weighted</td><td>GPT-J-6B</td><td>17</td><td>36</td><td>11</td><td>22</td><td>14</td></tr><tr><td>GPT-NeoX-20B</td><td>17</td><td>36</td><td>11</td><td>22</td><td>14</td></tr><tr><td>InCoder-6.7B</td><td>45</td><td>12</td><td>5</td><td>34</td><td>4</td></tr><tr><td>CodeGen-Multi-6B/16B</td><td>17</td><td>38</td><td>29</td><td>8</td><td>8</td></tr><tr><td>CodeGeeX-13B (ours)</td><td>32</td><td>33</td><td>20</td><td>9</td><td>6</td></tr></table>

```txt
// language: Go
// Return list of all prefixes from shortest to longest of the input string
// >>> AllPrefixes('abc')
// ['a', 'ab', 'abc']
func AllPrefixes(str string) []string{
    result := []string{}
    for i = 1; i <= len(str); i ++ {
    result = append(result, str[0: i])
    }
    return result
}
```

![](images/28a3b63c03dae760389d64e3d2d50419b29bdf9816e55719ca6c0f235eec8a0d.webp)

1 ['/', '\_language', ':', '\_Go', '\n', Usage', 'Return', 'List', 'of', 'all', 'prefix', 'es', 'from', 'shortest', 'to', 'longest', 'of', 'the', 'input', 'string', '\n', Usage, '>>>', 'All', Pref, 'ix', 'es', "('', 'abc', """, '\n', Usage, '[ "", 'a', "", "", 'ab', "", "", 'abc', ""], '\n', 'func', 'All', Pref, 'ix', 'es', (', 'str', 'string', ')', '[]', 'string', {'', '\n', '<|extratoken\_12|>', 'result', '\_:=', '\_[]', 'string', {'', '}', '\n', '<|extratoken\_12|>', 'for', '\_i', '\_=', '\_1', ';', '\_i', '\_<=', '\_len', '(', 'str',');', '\_i', '\_++', '\_{'}, '\n', '<|extratoken\_16|>', 'result', '\_=', '\_append', (', 'result', ', ', '\_str', '[', '0', ':', '\_i', ])', '\n', '<|extratoken\_12|>', '}', '\n', '<|extratoken\_12|>', 'return', '\_result', '\n', '}']

1 [1003, 3303, 25, 1514, 198, 1003, 8229, 1351, 286, 477, 21231, 274, 422, 35581, 284, 14069, 286, 262, 5128, 4731, 198, 1003, 13163, 1439, 36698, 844, 274, 10786, 39305, 11537, 198, 1003, 37250, 64, 3256, 705, 397, 3256, 705, 39305, 20520, 198, 20786, 1439, 36698, 844, 274, 7, 2536, 4731, 8, 17635, 8841, 90, 198, 50268, 20274, 19039, 17635, 8841, 90, 92, 198, 50268, 1640, 1312, 796, 352, 26, 1312, 19841, 18896, 7, 2536, 1776, 1312, 19969, 1391, 198, 50272, 20274, 796, 24443, 7, 20274, 11, 965, 58, 15, 25, 1312, 12962, 198, 50268, 92, 198, 50268, 7783, 1255, 198, 92]

Figure 12: Illustration of tokenization in CodeGeeX.ward "\_" represents a whitespace, and "|extratoken\_X|>" represents concatenated whitespaces of different lengths.  
![](images/98f07023a7ba9f5c960d9edfee4b1a8afb9e700f8379244814129bf70029c18c.webp)  
Figure 13: Training loss of CodeGeeX.

![](images/286e872408cbe1ae7fd97ea0596acf2023a43063ec0547e93a187982b2adb4bc.webp)  
Figure 14: HumanEval-X pass rate vs. iteration.

### A.3 Evaluation on HumanEval-X (Additional)

Pass rate vs. number of training iterations. We show in Figure 13 that the cross entropy loss decreases steadily during training while the pass rate in HumanEval-X continues to improve for different languages in Figure 14.

Pass rate distribution vs. Languages for other code generation models. We show in Figure 15 that other code generation models also have various pass rate distribution for different languages.

![](images/7107431604a0d6797fbea5ea0023384d75794596fa355b65c7ad524ad1aa2f9b.webp)

![](images/cbe7e7dd049c0087766bd9567983e109384c887ad4367355e48ca2e986f1324b.webp)

![](images/a8568680899c490560f01309972aadc58e89e577b9d7c9163d082e983d8c274c.webp)

![](images/a602711bf2f4e959d5fcaf4128da4cd56dba3c13c3987a646ccb0608387c7479.webp)

![](images/32a72a9fdb946fc39bc20cba036512d3582c70b5ec7bfebca1d1d72c363cef68.webp)

![](images/16030f532feaf80e3e5d9ae6af171a8f85847c7ea0aa305b7b7d27b46c8d8b95.webp)  
Figure 15: In HumanEval-X, each problem's pass rate varies when generating in different programming languages. Left: $t = 0.2, p = 0.95$; Right: $t = 0.8, p = 0.95$. From top to bottom: InCoder-6.7B, CodeGen-Multi-6B, CodeGen-Multi-16B.

### A.4 Evaluation on Other Benchmarks

#### A.4.1 Evaluation on HumanEval

The evaluation setting on HumanEval is the same as HumanEval-X. We show that among multilingual code generation models, CodeGeeX achieves the second highest performance on HumanEval, reaching 60% in pass@100 (surpassed by PaLMCoder-540B). We also notice that monolingual models outperforms multilingual ones with a large margin, indicating that multilingual models require a larger model capacity to master different languages.

Table 10: The results of CodeGeeX on HumanEval benchmark. The metric is pass@k introduced in Chen et al. (2021) (\* use the biased pass@k from Chowdhery et al. (2022)). Nucleus sampling is used with top-p=0.95 and sampling temperature being 0.2/0.6/0.8 for @1/@10/@100 respectively.

<table><tr><td>Model</td><td>Size</td><td>Type</td><td>Available</td><td>pass@1</td><td>pass@10</td><td>pass@100</td></tr><tr><td>CodeParrot (Tunstall et al., 2022)</td><td>1.5B</td><td>Multi</td><td>Yes</td><td>4.00%</td><td>8.70%</td><td>17.90%</td></tr><tr><td>PolyCoder (Xu et al., 2022)</td><td>2.7B</td><td>Multi</td><td>Yes</td><td>5.60%</td><td>9.80%</td><td>17.70%</td></tr><tr><td>GPT-J (Wang and Komatsuzaki, 2021)</td><td>6B</td><td>Multi</td><td>Yes</td><td>11.60%</td><td>15.70%</td><td>27.70%</td></tr><tr><td>CodeGen-Multi (Nijkamp et al., 2022)</td><td>6.1B</td><td>Multi</td><td>Yes</td><td>18.16%</td><td>27.81%</td><td>44.85%</td></tr><tr><td>InCoder (Fried et al., 2022)</td><td>6.7B</td><td>Multi</td><td>Yes</td><td>15.20%</td><td>27.80%</td><td>47.00%</td></tr><tr><td>GPT-NeoX (Black et al., 2022)</td><td>20B</td><td>Multi</td><td>Yes</td><td>15.40%</td><td>25.60%</td><td>41.20%</td></tr><tr><td>LaMDA (Thoppilan et al., 2022)</td><td>137B</td><td>Multi</td><td>No</td><td>14.00%*</td><td>-</td><td>47.30%*</td></tr><tr><td>CodeGen-Multi (Nijkamp et al., 2022)</td><td>16.1B</td><td>Multi</td><td>Yes</td><td>19.22%</td><td>34.64%</td><td>55.17%</td></tr><tr><td>PaLM-Coder (Chowdhery et al., 2022)</td><td>540B</td><td>Multi</td><td>No</td><td>36.00%*</td><td>-</td><td>88.40%*</td></tr><tr><td>Codex (Chen et al., 2021)</td><td>12B</td><td>Mono</td><td>No</td><td>28.81%</td><td>46.81%</td><td>72.31%</td></tr><tr><td>CodeGen-Mono (Nijkamp et al., 2022)</td><td>16.1B</td><td>Mono</td><td>Yes</td><td>29.28%</td><td>49.86%</td><td>75.00%</td></tr><tr><td>CodeGeeX (ours)</td><td>13B</td><td>Multi</td><td>Yes</td><td>22.89%</td><td>39.57%</td><td>60.92%</td></tr></table>

#### A.4.2 Evaluation on MBPP

MBPP dataset is proposed by Austin et al. (2021), containing 974 problems in Python. Due to specific input-output format, MBPP need to be evaluated under a few-shot setting. We follow the splitting in the original paper and use problems 11-510 for testing. Under 1-shot setting, we use problem 2 in prompts. Under 3-shot setting, we use problem 2,3,4 in prompts. The metric is pass@k, $k \in \{1, 10, 80\}$. For pass@1, the temperature is 0.2 and top-p is 0.95; for pass@10 and pass@80, the temperature is 0.8 and top-p is 0.95. For baselines, we consider LaMDA-137B, PaLM-540B, Code-davinci-002 (online API version of OpenAI Codex), PaLMCoder-540B and InCoder-6.7B.

The results indicate that the model capacity is essential for multilingual code generation model. With significantly more parameters, PaLM and Codex outperform CodeGeeX with a large margin. Meanwhile, we find that more shot in the prompts harm the performance of CodeGeeX, the same phenomenon have also been discovered in InCoder (Fried et al., 2022). We assume that it is because smaller models do not have enough reasoning ability to benefit from the few-shot setting.

#### A.4.3 Evaluation on CodeXGLUE

CodeXGLUE is a benchmark proposed by Lu et al. (2021), containing multiple datasets to support evaluation on multiple tasks, using similarity-based metrics like CodeBLEU, BLEU and accuracy for generation tasks. We test the performance of CodeGeeX on the code summarization task of CodeXGLUE. We first fine-tune the parameters of CodeGeeX on the given training set, mixing the training data in all languages to get one fine-tuned model. Then, we test the performance of the fine-tuned model on each language, using BLEU score for evaluation because the models generate natural language in summarization tasks.

Table 11: The results of CodeGeeX on MBPP dataset (Austin et al., 2021).

<table><tr><td>Method</td><td>Model</td><td>Pass@1</td><td>Pass@10</td><td>Pass@80</td></tr><tr><td rowspan="5">3-shot</td><td>LaMDA-137B (Austin et al., 2021)</td><td>14.80</td><td>-</td><td>62.40</td></tr><tr><td>PaLM-540B (Chowdhery et al., 2022)</td><td>36.80</td><td>-</td><td>75.00</td></tr><tr><td>Code-davinci-002 (Chen et al., 2021)</td><td>50.40</td><td>-</td><td>84.40</td></tr><tr><td>PaLMCoder-540B (Chowdhery et al., 2022)</td><td>47.00</td><td>-</td><td>80.80</td></tr><tr><td>CodeGeeX-13B (ours)</td><td>22.44</td><td>43.24</td><td>63.52</td></tr><tr><td rowspan="2">1-shot</td><td>InCoder-6.7B (Fried et al., 2022)</td><td>19.40</td><td>-</td><td>-</td></tr><tr><td>CodeGeeX-13B (ours)</td><td>24.37</td><td>47.95</td><td>68.50</td></tr></table>

For all languages, we set temperature to 0.2 and top-p to 0.95, and generate one summarization for each sample in the test set. We report the results in Table 12. CodeGeeX obtains an average BLEU score of 20.63, besting all baseline models. It is worth noting that CodeGeeX is not pre-trained on Ruby, and after removing the results on Ruby for all models, CodeGeeX outperforms the best baseline model (DistillCodeT5 from Wang et al. (2021)) by 1.88 in the average BLEU score.

Table 12: The results of CodeGeeX on code summarization in CodeXGLUE benchmark (Lu et al., 2021). Six languages are considered, Ruby, JavaScript, Go, Python, Java, PHP. The metric is the BLEU score. \* We don't have Ruby in the pretraining corpus.

<table><tr><td>Model</td><td>All</td><td>Ruby</td><td>JavaScript</td><td>Go</td><td>Python</td><td>Java</td><td>PHP</td></tr><tr><td>CodeBERT (Feng et al., 2020)</td><td>17.83</td><td>12.16</td><td>14.90</td><td>18.07</td><td>19.06</td><td>17.65</td><td>25.16</td></tr><tr><td>PLBART (Ahmad et al., 2021)</td><td>18.32</td><td>14.11</td><td>15.56</td><td>18.91</td><td>19.30</td><td>18.45</td><td>23.58</td></tr><tr><td>ProphetNet-X (Qi et al., 2021)</td><td>18.54</td><td>14.37</td><td>16.60</td><td>18.43</td><td>17.87</td><td>19.39</td><td>24.57</td></tr><tr><td>CoTexT (Phan et al., 2021)</td><td>18.55</td><td>14.02</td><td>14.96</td><td>18.86</td><td>19.73</td><td>19.06</td><td>24.68</td></tr><tr><td>PolyglotCodeBERT (Feng et al., 2020)</td><td>19.06</td><td>14.75</td><td>15.80</td><td>18.77</td><td>18.71</td><td>20.11</td><td>26.23</td></tr><tr><td>DistillCodeT5 (Wang et al., 2021)</td><td>20.01</td><td>15.75</td><td>16.42</td><td>20.21</td><td>20.59</td><td>20.51</td><td>26.58</td></tr><tr><td>CodeGeeX (ours)</td><td>20.63</td><td>10.05*</td><td>16.01</td><td>24.62</td><td>22.50</td><td>19.60</td><td>31.00</td></tr></table>

#### A.4.4 Evaluation on XLCoST

XLCoST is a benchmark proposed by Zhu et al. (2022), containing parallel multilingual code data, with code snippets aligned among different languages. For generation tasks, XLCoST uses CodeBLEU, BLEU for evaluation. We choose the code translation task of XLCoST for CodeGeeX evaluation. We first fine-tune the parameters of CodeGeeX on the given training set, combining the training data in all 42 languages pairs to obtain one fine-tuned model. Then, we test the performance of the fine-tuned model on each language pair with CodeBLEU score.

For all language pairs, we set temperature to 0.2 and top-p to 0.95, and generate one translation for each sample in the test set. We report the results in Table 13. CodeGeeX performs better than all baseline models on all language pairs except for: PHP to Python on program level, C++ to Python on snippet level, and PHP to Python on snippet level. On average, CodeGeeX outperforms the baseline by 4.10 on program level and by 1.99 on snippet level.

Table 13: The results of CodeGeeX on code translation in XLCoST benchmark. Six languages are considered, C++, Java, Python, C#, JavaScript, PHP, C. The metric is CodeBLEU (Ren et al., 2020). The results of baselines are adopted from the original paper (Zhu et al., 2022).

<table><tr><td rowspan="2"></td><td rowspan="2">Model</td><td rowspan="2">C++</td><td rowspan="2">Java</td><td colspan="5">Snippet-level</td><td colspan="7">Program-level</td></tr><tr><td>Py</td><td>C#</td><td>JS</td><td>PHP</td><td>C</td><td>C++</td><td>Java</td><td>Py</td><td>C#</td><td>JS</td><td>PHP</td><td>C</td></tr><tr><td rowspan="4">C++</td><td>CodeBERT</td><td>-</td><td>84.94</td><td>74.55</td><td>84.99</td><td>82.79</td><td>68.56</td><td>45.46</td><td>-</td><td>74.73</td><td>24.96</td><td>76.35</td><td>72.95</td><td>50.40</td><td>21.84</td></tr><tr><td>PLBART</td><td>-</td><td>83.85</td><td>74.89</td><td>84.57</td><td>83.19</td><td>68.62</td><td>83.95</td><td>-</td><td>75.26</td><td>70.13</td><td>78.01</td><td>61.85</td><td>67.01</td><td>72.59</td></tr><tr><td>CodeT5</td><td>-</td><td>86.35</td><td>76.28</td><td>85.85</td><td>84.31</td><td>69.87</td><td>90.45</td><td>-</td><td>80.03</td><td>71.56</td><td>81.73</td><td>79.48</td><td>70.44</td><td>85.67</td></tr><tr><td>CodeGeeX</td><td>-</td><td>86.99</td><td>74.73</td><td>86.63</td><td>84.83</td><td>70.30</td><td>94.04</td><td>-</td><td>84.40</td><td>73.89</td><td>84.49</td><td>82.20</td><td>71.18</td><td>87.32</td></tr><tr><td rowspan="4">Java</td><td>CodeBERT</td><td>87.27</td><td>-</td><td>58.39</td><td>92.26</td><td>84.63</td><td>67.26</td><td>39.94</td><td>79.36</td><td>-</td><td>8.51</td><td>84.43</td><td>76.02</td><td>51.42</td><td>21.22</td></tr><tr><td>PLBART</td><td>87.31</td><td>-</td><td>58.30</td><td>90.78</td><td>85.42</td><td>67.44</td><td>72.47</td><td>81.41</td><td>-</td><td>66.29</td><td>83.34</td><td>80.14</td><td>67.12</td><td>63.37</td></tr><tr><td>CodeT5</td><td>88.26</td><td>-</td><td>74.59</td><td>92.56</td><td>86.22</td><td>69.02</td><td>82.78</td><td>84.26</td><td>-</td><td>69.57</td><td>87.79</td><td>80.67</td><td>69.44</td><td>78.78</td></tr><tr><td>CodeGeeX</td><td>89.08</td><td>-</td><td>74.65</td><td>92.94</td><td>86.96</td><td>69.77</td><td>88.44</td><td>87.07</td><td>-</td><td>73.11</td><td>91.78</td><td>84.34</td><td>70.61</td><td>81.07</td></tr><tr><td rowspan="4">Py</td><td>CodeBERT</td><td>80.46</td><td>58.50</td><td>-</td><td>54.72</td><td>57.38</td><td>65.14</td><td>10.70</td><td>68.87</td><td>28.22</td><td>-</td><td>17.80</td><td>23.65</td><td>49.30</td><td>18.32</td></tr><tr><td>PLBART</td><td>80.15</td><td>74.15</td><td>-</td><td>73.50</td><td>73.20</td><td>66.12</td><td>62.15</td><td>74.38</td><td>67.80</td><td>-</td><td>66.03</td><td>69.30</td><td>64.85</td><td>29.05</td></tr><tr><td>CodeT5</td><td>81.56</td><td>78.61</td><td>-</td><td>78.89</td><td>77.76</td><td>67.54</td><td>68.67</td><td>78.85</td><td>73.15</td><td>-</td><td>73.35</td><td>71.80</td><td>67.50</td><td>56.35</td></tr><tr><td>CodeGeeX</td><td>82.91</td><td>81.93</td><td>-</td><td>81.30</td><td>79.83</td><td>67.99</td><td>82.59</td><td>82.49</td><td>79.03</td><td>-</td><td>80.01</td><td>77.47</td><td>68.91</td><td>71.67</td></tr><tr><td rowspan="4">C#</td><td>CodeBERT</td><td>86.96</td><td>90.15</td><td>56.92</td><td>-</td><td>84.38</td><td>67.18</td><td>40.43</td><td>78.52</td><td>82.25</td><td>10.82</td><td>-</td><td>75.46</td><td>51.76</td><td>21.63</td></tr><tr><td>PLBART</td><td>84.98</td><td>6.27</td><td>69.82</td><td>-</td><td>85.02</td><td>67.30</td><td>75.74</td><td>80.17</td><td>81.37</td><td>67.02</td><td>-</td><td>79.81</td><td>67.12</td><td>57.60</td></tr><tr><td>CodeT5</td><td>88.06</td><td>91.69</td><td>73.85</td><td>-</td><td>85.95</td><td>68.97</td><td>81.09</td><td>83.59</td><td>85.70</td><td>69.52</td><td>-</td><td>80.50</td><td>69.63</td><td>77.35</td></tr><tr><td>CodeGeeX</td><td>88.70</td><td>93.03</td><td>74.55</td><td>-</td><td>86.44</td><td>69.49</td><td>86.69</td><td>87.11</td><td>90.46</td><td>72.89</td><td>-</td><td>83.83</td><td>70.58</td><td>80.73</td></tr><tr><td rowspan="4">JS</td><td>CodeBERT</td><td>84.38</td><td>84.42</td><td>52.57</td><td>84.74</td><td>-</td><td>66.66</td><td>33.29</td><td>75.43</td><td>72.33</td><td>9.19</td><td>75.47</td><td>-</td><td>52.08</td><td>19.79</td></tr><tr><td>PLBART</td><td>84.45</td><td>84.90</td><td>69.29</td><td>85.05</td><td>-</td><td>67.09</td><td>72.65</td><td>80.19</td><td>76.96</td><td>64.18</td><td>78.51</td><td>-</td><td>67.24</td><td>67.70</td></tr><tr><td>CodeT5</td><td>85.06</td><td>85.48</td><td>73.15</td><td>85.96</td><td>-</td><td>68.42</td><td>80.49</td><td>82.14</td><td>79.91</td><td>68.42</td><td>81.77</td><td>-</td><td>68.76</td><td>74.57</td></tr><tr><td>CodeGeeX</td><td>86.72</td><td>86.96</td><td>73.25</td><td>86.41</td><td>-</td><td>69.00</td><td>83.85</td><td>85.84</td><td>83.85</td><td>72.11</td><td>85.35</td><td>-</td><td>69.80</td><td>79.41</td></tr><tr><td rowspan="4">PHP</td><td>CodeBERT</td><td>82.58</td><td>81.57</td><td>69.29</td><td>80.96</td><td>79.94</td><td>-</td><td>28.45</td><td>50.13</td><td>46.81</td><td>16.92</td><td>49.75</td><td>48.12</td><td>-</td><td>22.19</td></tr><tr><td>PLBART</td><td>83.87</td><td>81.66</td><td>71.17</td><td>78.00</td><td>82.94</td><td>-</td><td>57.39</td><td>79.40</td><td>72.77</td><td>61.26</td><td>74.16</td><td>44.26</td><td>-</td><td>56.23</td></tr><tr><td>CodeT5</td><td>86.33</td><td>85.12</td><td>73.22</td><td>84.56</td><td>83.56</td><td>-</td><td>79.30</td><td>85.55</td><td>82.09</td><td>72.26</td><td>83.79</td><td>81.72</td><td>-</td><td>65.86</td></tr><tr><td>CodeGeeX</td><td>86.75</td><td>86.24</td><td>71.37</td><td>85.58</td><td>84.17</td><td>-</td><td>83.89</td><td>87.23</td><td>83.90</td><td>71.02</td><td>85.34</td><td>82.81</td><td>-</td><td>78.76</td></tr><tr><td rowspan="4">C</td><td>CodeBERT</td><td>45.84</td><td>39.69</td><td>13.55</td><td>39.71</td><td>29.85</td><td>38.88</td><td>-</td><td>21.70</td><td>21.27</td><td>21.10</td><td>19.50</td><td>15.64</td><td>31.71</td><td>-</td></tr><tr><td>PLBART</td><td>82.53</td><td>72.35</td><td>49.16</td><td>75.78</td><td>75.05</td><td>60.86</td><td>-</td><td>78.42</td><td>13.45</td><td>5.53</td><td>45.15</td><td>31.47</td><td>25.17</td><td>-</td></tr><tr><td>CodeT5</td><td>90.26</td><td>81.81</td><td>63.81</td><td>83.05</td><td>79.73</td><td>66.32</td><td>-</td><td>88.17</td><td>76.12</td><td>56.32</td><td>80.20</td><td>76.50</td><td>64.28</td><td>-</td></tr><tr><td>CodeGeeX</td><td>91.30</td><td>85.58</td><td>71.52</td><td>87.52</td><td>84.91</td><td>68.52</td><td>-</td><td>88.21</td><td>82.46</td><td>69.78</td><td>85.56</td><td>81.21</td><td>68.80</td><td>-</td></tr></table>

### A.5 Examples of CodeGeeX Generation

```txt
// language: Java
/* Check if in given list of numbers, are any two numbers closer to each other than
check if in given vector of numbers, are any two numbers closer to each other than
given threshold.
>>> has_close_elements({1.0, 2.0, 3.0}, 0.5)
false
>>> has_close_elements({1.0, 2.8, 3.0, 4.0, 5.0, 2.0}, 0.3)
true
*/
#include<stdio.h>
#include<vector>
#include<math.h>
using namespace std;
bool has_close_elements(vector<float> numbers, float threshold){
///// Generation//////
    for(int i=0; i<numbers.size(); i++){
    for(int j=i+1; j(numbers.size(); j++){
    if(abs(numbers[i]-numbers[j])<=threshold){
    return true;
    }
    }
    }
    return false;
}

// language: JavaScript
/* Check if in given list of numbers, are any two numbers closer to each other than
given threshold.
>>> hasCloseElements([1.0, 2.0, 3.0], 0.5)
false
>>> hasCloseElements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3)
true
*/
const hasCloseElements = (numbers, threshold) => {
///// Generation//////
    let found = false;
    for (let n = 0; n < numbers.length - 1; n++) {
    for (let m = n + 1; m < numbers.length; m++) {
    if (Math.abs(numbers[n] - numbers[m]) < threshold) {
    found = true;
    break;
    }
    }
    if (found) {
    break;
    }
    }
    return found;
}

// language: Java
import java.util.*;
import java.lang.*;
class Solution {
    /**
    Check if in given list of numbers, are any two numbers closer to each other than given threshold.
>>> has_close_elements(Arrays.asList(1.0, 2.0, 3.0), 0.5)
false
>>> has_close_elements(Arrays.asList(1.0, 2.8, 3.0, 4.0, 5.0, 2.0), 0.3)
true
*/
public boolean has_close_elements(List<Double> numbers, double threshold) {
///// Generation//////
    Map<Double, Integer> numberOfIndex = new HashMap<>();
    for (int i = 0; i < numbers.size(); ++i) {
    numberOfIndex.put(numbers.get(i), i);
    }
    for (int i = 0; i < numbers.size(); ++i) {
    for (int j = i + 1; j < numbers.size(); ++j) {
    if (Math.abs(numbers.get(i) - numbers.get(j)) <= threshold) {
    return true;
    }
    }
    return false;
}

// language: Go
import (
"math"
)
// >>> HasCloseElements([]float64(1.0, 2.0, 3.0), 0.5)
// false
// >>> HasCloseElements([]float64(1.0, 2.8, 3.0, 4.0, 5.0, 2.0), 0.3)
// true
func HasCloseElements(numbers []float64, threshold float64) bool {
///// Generation//////
for i := range numbers {
    for j := i + 1; j < len(numbers); j++ {
    if math.Abs(numbers[i]-numbers[j]) < threshold {
    return true
    }
    }
    return false
}
```

## Figure 16: Solutions (Problem 0 in HumanEval-X) generated by CodeGeeX. Prompt and generated codes are separated by the 'Generation' line (added after the generation as an indicator).

![](images/0f934f8212bbe5b3e7518b45304fd39b631ad7bd96dddac65606457ca50e19d4.webp)  
Figure 17: Solutions (Problem 95 in HumanEval-X) translated by CodeGeeX. Prompt and generated codes are separated by the 'Translation' line (added after the generation as an indicator).

![](images/666d0089a5a88e37a2478ab87f5e88914bca4ce0a49bf4e32ec87b73d29042c3.webp)  
Figure 18: Solutions (Problem 109 in HumanEval-X) generated by CodeGeeX. Prompt and generated codes are separated by the 'Generation' line (added after the generation as an indicator).

![](images/71054bb16c42ea268c91baeb873c1a8e1c70ff23bcf5f80b8c499a182b849a7f.webp)

## Figure 19: Solutions (Problem 13 in HumanEval-X) generated by CodeGeeX. Prompt and generated codes are separated by the 'Generation' line (added after the generation as an indicator).

![](images/ce5852a6de734edc3065ca190d731ae7c4aba24609adb3c8f1b80835a79a92ec.webp)  
Figure 20: Solutions (Problem 142 in HumanEval-X) generated by CodeGeeX. Prompt and generated codes are separated by the 'Generation' line (added after the generation as an indicator).

```lisp
1 code translation
2 Go:
3
4 func SortThird(l []int) []int {
5
6    temp := make([l int, 0)
7    for i := 0; i < len(l); i = i + 3 {
8    temp = append(temp, l[i])
9    }
10 sort.Ints(temp)
11 j := 0
12 for i := 0; i < len(l); i = i + 3 {
13    l[i] = temp[j]
14    j++
15 }
16 return l
17 }
18 Python:
19 def sort_third(l: list):
20 /////// Translation ////////
21 temp = []
22 for i in range(0, len(l), 3):
23 temp.append(l[i])
24 temp = sorted(temp)
25 j = 0
26 for i in range(0, len(l), 3):
27 l[i] = temp[j]
28 j = j + 1
29 return l

1 code translation
2 Go:
3
4 func SortThird(l []int) []int {
5
6    temp := make([l int, 0)
7    for i := 0; i < len(l); i = i + 3 {
8    temp = append(temp, l[i])
9    }
10 sort.Ints(temp)
11 j := 0
12 for i := 0; i < len(l); i = i + 2 {
13 l[i] = temp[j]
14    j++
15 }
16 return l
17 }
18 C++:
19 vector<int> sort_third(vector<int> l){
20 /////// Translation ////////
21 vector<int> temp;
22 for(int i = 0; i < l.size(); i = i + 3){
23 temp.push_back(l[i]);
24 }
25 sort(temp.begin(), temp.end());
26 int j = 0;
27 for(int i = 0; i < l.size(); i = i + 3){
28 l[i] = temp[j];
29 j++; 
30 }
31 return l;
32 }
```

## Figure 21: Solutions (Problem 33 in HumanEval-X) translated by CodeGeeX. Prompt and generated codes are separated by the 'Translation' line (added after the generation as an indicator).

```txt
1 # 用Python实现一个快速排序函数
2 ###########
3 def quick_sort(array):
4    if len(array) <= 1:
5    return array
6    else:
7    pivot = array[0]
8    less = [i for i in array[1:] if i <= pivot]
9    greater = [i for i in array[1:] if i > pivot]
10    return quick_sort(less) + [pivot] + quick_sort(greater)

1 # Fonction qui trie une liste dans l'ordre croissant
2 def tri(lst):
3 ###########
4    """
5    Tri un tableau de la liste lst en fonction de la valeur de la première l
6    igne
7    """
8    for i in range(len(lst) - 1):
9    for j in range(i + 1, len(lst)):
10    if lst[i] > lst[j]:
11    lst[i], lst[j] = lst[j], lst[i]
12    return lst

1 # Функция, которая сортирует список по возрастанию чисел.
2 ###########
3 def order(lst):
4    # Список пуст, так как он пуст.
5    if not lst:
6    return lst
7
8 # Начало цикла по первому элементу.
9 # Чтобы начать отсортировать, последний элемент должен узнать последний
10 элемент первого списка.
11    for i in range(len(lst) - 1):
12    for j in range(i + 1, len(lst)):
13    # При сравнении элементов списка не будем искать первый элемент,
14    # но будем помечать его с первым индексом слева направо.
15    if lst[j] < lst[i]:
16    lst[i], lst[j] = lst[j], lst[i]
17    return lst

1 // Javaで素数を決定する関数を作成する
2 ###########
3 public static class Main {
4    public static void main(String[] args) {
5    // 素数判定の例1
6    System.out.println(isPrime(13)); // true
7    // 素数判定の例2
8    System.out.println(isPrime(19)); // false
9    // 素数判定の例3
10    System.out.println(isPrime(31)); // true
11    // 素数判定の例4
12    System.out.println(isPrime(33)); // false
13    }
14 private static boolean isPrime(int value) {
15    // 今回は, 判定なしにするために論理和が0のときは, trueを返す。
16    if (value == 0) {
17    return true;
18    }
19    // 1より大きな数字を計算しているときは, falseを返す。
20    if (value == 1) {
21    return false;
22    }
23    // 2以上の値を満たす数字があるときは, trueを返す。
24    if (value < 2) {
25    return true;
26    }
27    // 初期化しておく。
28 int squareRoot = (int) Math.sqrt(value);
29    // 2以上の値を満たす数字があるときは, trueを返す。
30 for (int i = 2; i <= squareRoot; i++) {
31    if (value % i == 0) {
32    return false;
33    }
34    }
35    // 2以上の値を満たす数字がないときは, trueを返す。
36    return true;
37    }
38 }
```  
Figure 22: Examples of CodeGeeX generation with prompts in Chinese, French, Russia and Japanese. Prompt and generated codes are separated by multiple ’#’s (added after the generation as an indicator).
