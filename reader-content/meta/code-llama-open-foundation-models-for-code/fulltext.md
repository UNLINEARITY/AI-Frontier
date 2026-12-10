---
id: meta:code-llama-open-foundation-models-for-code
title: Code Llama: Open Foundation Models for Code
source_url: https://arxiv.org/abs/2308.12950v3
source_sha256: 05ed05d2d76c420b6af4a1afe6e1dec99939ccf62c5a0c0a258b09cbe1889346
arxiv_id: 2308.12950
arxiv_version: v3
arxiv_eprint_sha256: 43ba77a57c6102a8897cebeced38d5ea04811b1144fa9b20ff049ba20bc347e8
arxiv_main_tex: main.tex
---
# Code Llama: Open Foundation Models for Code

Baptiste Rozière$^\dagger$, Jonas Gehring$^\dagger$, Fabian Gloeckle$^{\dagger,\ast}$, Sten Sootla$^\dagger$, Itai Gat, Xiaoqing Ellen Tan, Yossi Adi$^{\diamond}$, Jingyu Liu, Romain Sauvestre, Tal Remez, Jérémy Rapin, Artyom Kozhevnikov, Ivan Evtimov, Joanna Bitton, Manish Bhatt, Cristian Canton Ferrer, Aaron Grattafiori, Wenhan Xiong, Alexandre Défossez, Jade Copet, Faisal Azhar, Hugo Touvron, Louis Martin, Nicolas Usunier, Thomas Scialom, Gabriel Synnaeve$^\dagger$\
\
Meta AI

**Abstract**

We release <span class="smallcaps">Code Llama</span>, a family of large language models for code based on <span class="smallcaps">Llama 2</span> providing state-of-the-art performance among open models, infilling capabilities, support for large input contexts, and zero-shot instruction following ability for programming tasks. We provide multiple flavors to cover a wide range of applications: foundation models (<span class="smallcaps">Code Llama</span>), Python specializations (<span class="smallcaps">Code Llama - Python</span>), and instruction-following models (<span class="smallcaps">Code Llama - Instruct</span>) with 7B, 13B, 34B, and 70B parameters each. These models are trained on sequences of 16k tokens and show improvements on inputs with up to 100k tokens. The 7B, 13B and 70B <span class="smallcaps">Code Llama</span> and <span class="smallcaps">Code Llama - Instruct</span> variants support infilling based on surrounding content. <span class="smallcaps">Code Llama</span> reaches state-of-the-art performance among open models on several code benchmarks, with scores of up to 67% and 65% on HumanEval and MBPP, respectively. Notably, <span class="smallcaps">Code Llama - Python</span> 7B outperforms <span class="smallcaps">Llama 2</span> 70B on HumanEval and MBPP, and all our models outperform every other publicly available model on MultiPL-E. We release <span class="smallcaps">Code Llama</span> under a permissive license that allows for both research and commercial use.[^1]

# 1 Introduction

Large language models (LLMs) power a rapidly increasing number of applications, having reached a proficiency in natural language that allows them to be commanded and prompted to perform a variety of tasks \[55, 74\]. By utilizing large, in-domain datasets, their efficacy can be greatly improved for applications that require a combination of both natural and domain-specific language and understanding of specialized terminology. By training on domain-specific datasets, they have proved effective more broadly on applications that require advanced natural language understanding. A prominent use-case is the formal interaction with computer systems, such as program synthesis from natural language specifications, code completion, debugging, and generating documentation \[80\]. In this work, we present <span class="smallcaps">Code Llama</span>, a family of LLMs for code generation and infilling derived from <span class="smallcaps">Llama 2</span>\[74\] and released under the same custom permissive license. We provide inference code for both completion and infilling models in the accompanying repository. Our approach is based on gradually specializing and increasing the capabilities of <span class="smallcaps">Llama 2</span> models by applying a cascade of training and fine-tuning steps (Figure 2):

- **Code-training from foundation models.** While most LLMs for code generation such as AlphaCode \[42\], InCoder \[23\] or StarCoder \[41\] are trained on code only, Codex \[15\] was fine-tuned from a general language model. We also start from a foundation model \[74\] pretrained on general-purpose text and code data. Our comparison (Section 3.4.1) shows that initializing our model with <span class="smallcaps">Llama 2</span> outperforms the same architecture trained on code only for a given budget.

- **Infilling.** Autoregressive training and fine-tuning of LLMs is suitable for prompt completion, but does not provide the capability to fill a missing portion of text while taking the full surrounding context into account. Our code-training for 7B, 13B and 70B <span class="smallcaps">Code Llama</span> models features a multitask objective \[23\] consisting of both autoregressive and causal infilling prediction, enabling applications such as real-time completion in source code editors or docstring generation.

- **Long input contexts.** Unlocking repository-level reasoning for completion or synthesis – as opposed to function-level or file-level – requires prompting the model with much longer context than the 4,096 tokens supported by <span class="smallcaps">Llama 2</span>. We propose an additional fine-tuning stage that extends the maximum context length from 4,096 tokens to 100,000 tokens by modifying the parameters of the RoPE positional embeddings \[69\] used in <span class="smallcaps">Llama 2</span>. Our experiments show <span class="smallcaps">Code Llama</span> operating on very large contexts with a moderate impact on performances on standard coding benchmarks (Section 3.3).

- **Instruction fine-tuning.** For end-users, the utility of LLMs is significantly improved by instruction fine-tuning \[56, 79, 55, 74\], which also helps preventing unsafe, toxic or biased generations. <span class="smallcaps">Code Llama - Instruct</span> variants are further fine-tuned on a mix of proprietary instruction data for improved safety and helpfulness, and a new machine-generated *self-instruct* dataset created by prompting <span class="smallcaps">Llama 2</span> for coding problems and <span class="smallcaps">Code Llama</span> to generate associated unit tests and solutions. Our results show that <span class="smallcaps">Code Llama - Instruct</span> significantly improves performance on various truthfulness, toxicity and bias benchmarks at moderate cost in terms of code generation performance (Section 4).

Different combinations of these approaches lead to a family of code-specialized <span class="smallcaps">Llama 2</span> models with three main variants that we release in four sizes (7B, 13B, 34B and 70B parameters):

- <span class="smallcaps">Code Llama</span>: a foundational model for code generation tasks,

- <span class="smallcaps">Code Llama - Python</span>: specialized for Python,

- <span class="smallcaps">Code Llama - Instruct</span>: fine-tuned with human instructions and self-instruct code synthesis data.

Figure 1: Example of response of <span class="smallcaps">Code Llama - Instruct</span>(34B) when queried for a specific shell command.

An example of using <span class="smallcaps">Code Llama - Instruct</span> is given in Figure 1. It show-cases that the model interprets natural language to determine suitable options for a command-line program and provides an explanation of the solution. We provide further qualitative examples in Section L. We perform exhaustive evaluations of our models on major code generation benchmarks: HumanEval \[15\], MBPP \[8\], and APPS \[30\], as well as a multilingual version of HumanEval \[13\], where our best models establish a new state of the art amongst open-source LLMs. The technical details of our training and fine-tuning procedures are provided in Section 2, followed by in-depth experiments and ablation studies, details of the safety/helpfulness evaluations and a discussion of related work.

![](images/b9606c445de30df84a24e4da13f46e1f9892b674b6bd760d24521e58e0c51ed8.webp)

Figure 2: **The <span class="smallcaps">Code Llama</span> specialization pipeline**. The different stages of fine-tuning annotated with the number of tokens seen during training. Infilling-capable models are marked with the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>⇄</mo><annotation encoding="application/x-tex">\rightleftarrows</annotation></semantics></math> symbol.

# 2 <span class="smallcaps">Code Llama</span>: Specializing <span class="smallcaps">Llama 2</span> for code

## 2.1 The <span class="smallcaps">Code Llama</span> models family

#### <span class="smallcaps">Code Llama</span>.

The <span class="smallcaps">Code Llama</span> models constitute foundation models for code generation. They come in four model sizes: 7B, 13B, 34B and 70B parameters. The 7B, 13B and 70B models are trained using an infilling objective (Section 2.3), and are appropriate to be used in an IDE to complete code in the middle of a file, for example. The 34B model was trained without the infilling objective. All <span class="smallcaps">Code Llama</span> models are initialized with <span class="smallcaps">Llama 2</span> model weights and trained on 500B tokens from a code-heavy dataset (see Section 2.2 for more details), except <span class="smallcaps">Code Llama</span> 70B which was trained on 1T tokens. They are all fine-tuned to handle long contexts as detailed in Section 2.4.

#### <span class="smallcaps">Code Llama - Python</span>.

The <span class="smallcaps">Code Llama - Python</span> models are specialized for Python code generation and come in sizes of 7B, 13B, 34B and 70B parameters. They are designed to study the performance of models tailored to a single programming language, compared to general-purpose code generation models. Initialized from <span class="smallcaps">Llama 2</span> models and trained on 500B tokens from the <span class="smallcaps">Code Llama</span> dataset, <span class="smallcaps">Code Llama - Python</span> models are further specialized on 100B tokens using a Python-heavy dataset (Section 2.2). <span class="smallcaps">Code Llama - Python</span> with 7B, 13B and 34B parameters are trained without infilling and subsequently fine-tuned to handle long contexts (Section 2.4).

#### <span class="smallcaps">Code Llama - Instruct</span>.

For the 7B, 13B and 34B sizes, <span class="smallcaps">Code Llama - Instruct</span> models are based on <span class="smallcaps">Code Llama</span> and fine-tuned with an additional approx. 5B tokens to better follow human instructions. More details on <span class="smallcaps">Code Llama - Instruct</span> can be found in Section 2.5.

#### <span class="smallcaps">Code Llama</span> 70B.

<span class="smallcaps">Code Llama</span> 70B was trained months after the Code Llama 7B, 13B and 34B model. It was trained using the same data as the smaller versions of <span class="smallcaps">Code Llama</span>, and using roughly the same methods. <span class="smallcaps">Code Llama</span> 70B was trained on twice the number of tokens: 1 trillion instead of 500 billion. It was trained with FIM, which was an often-requested capability for the 34B model. Only the base <span class="smallcaps">Code Llama</span> 70B was trained with LCFT. See Section B for <span class="smallcaps">Code Llama</span> 70B specialization pipeline. <span class="smallcaps">Code Llama - Instruct</span> 70B was trained from <span class="smallcaps">Code Llama - Python</span> 70B, which outperforms <span class="smallcaps">Code Llama</span> 70B in average on the languages from MultiPL-E including python.

## 2.2 Dataset

We train <span class="smallcaps">Code Llama</span> 7B, 13B and 34B on 500B tokens, and <span class="smallcaps">Code Llama</span> 70B on 1T tokens during the initial phase, starting from the 7B, 13B, 34B, and 70B versions of <span class="smallcaps">Llama 2</span>. As shown in Table 1, <span class="smallcaps">Code Llama</span> is trained predominantly on a near-deduplicated dataset of publicly available code. We also source 8% of our samples data from natural language datasets related to code. This dataset contains many discussions about code and code snippets included in natural language questions or answers. To help the model retain natural language understanding skills, we also sample a small proportion of our batches from a natural language dataset. Data is tokenized via byte pair encoding (BPE, Sennrich et al. \[67\]), employing the same tokenizer as <span class="smallcaps">Llama</span> and <span class="smallcaps">Llama 2</span>. Preliminary experiments suggested that adding batches sampled from our natural language dataset improves the performance of our models on MBPP.

## 2.3 Infilling

Code infilling is the task of predicting the missing part of a program given a surrounding context. Applications include code completion at the cursor’s position in code IDEs, type inference and generation of in-code documentation (e.g., docstrings).

We train infilling models following the concept of causal masking \[1, 23\], where parts of a training sequence are moved to the end, and the reordered sequence is predicted autoregressively. We train the general-purpose 7B, 13B and 70B models with an infilling objective, following the recommendations of Bavarian et al. \[9\]. More precisely, we split training documents at the character level into a prefix, a middle part and a suffix with the splitting locations sampled independently from a uniform distribution over the document length. We apply this transformation with a probability of 0.9 and to documents that are not cut across multiple model contexts only. We randomly format half of the splits in the *prefix-suffix-middle* (PSM) format and the other half in the compatible *suffix-prefix-middle (SPM)* format described in Bavarian et al. \[9\]. We extend <span class="smallcaps">Llama 2</span>’s tokenizer with four special tokens that mark the beginning of the prefix, the middle part or the suffix, and the end of the infilling span. To limit the distribution shift between autoregressive and infilling training, we suppress the implicit leading space that SentencePiece tokenizers add upon encoding the middle part and the suffix \[38\]. In SPM format, we concatenate the prefix and the middle part before encoding to tokens. Note that our model doesn’t encounter split subtokens in the SPM format while it does in the PSM format.

Results on the effect of infilling training on downstream generation tasks and the performance of our infilling models on infilling benchmarks are reported in Section 3.2.

## 2.4 Long context fine-tuning

Effective handling of long sequences is a major topic of research in transformer-based language modeling \[76\]. The fundamental modeling challenges are extrapolation, i.e., operating on sequence lengths beyond those seen at training time, and the quadratic complexity of attention passes which favors training on short-to-medium length inputs.

For <span class="smallcaps">Code Llama</span>, we propose a dedicated *long context fine-tuning (LCFT)* stage in which models are presented with sequences of 16,384 tokens, up from the 4,096 tokens used for <span class="smallcaps">Llama 2</span> and our initial code training stages. By limiting the training time spent on processing long sequences to a fine-tuning stage, we gain long-range capabilities without significantly increasing the cost of training our models. Our strategy is similar to the recently proposed fine-tuning by position interpolation \[16\], and we confirm the importance of modifying the rotation frequencies of the rotary position embedding used in the <span class="smallcaps">Llama 2</span> foundation models \[69\]. However, instead of downscaling frequencies linearly as Chen et al. \[16\], we change the base period from which they are derived. Specifically, with rotary embeddings, the query and key vectors $\mathbf{x}_n$ at position $n$ are subject to a linear transformation $\mathbf{R}^d_{\Theta,n} \mathbf{x}_n$, where $\mathbf{R}^d_{\Theta,n}$ is a block diagonal matrix with entries of the form $$\begin{align*}
   \left( \mathbf{R}^d_{\Theta,n} \right) _i  =
   \begin{pmatrix}
   \cos n \theta_i & -\sin n \theta_i \\
   \sin n \theta_i & \cos n \theta_i
   \end{pmatrix},
\end{align*}$$ and $d$ denotes the embedding dimension. Rotation frequencies are computed as $\theta_i = \theta^{-2i/d}$, and we increase the base period $\theta$ from 10,000 to 1,000,000 for fine-tuning. This increase allows for processing much larger sequences and reduces bias towards short-distance attention (see Section G.1 for further discussion). Our experiments confirm that <span class="smallcaps">Code Llama</span> models are not only effective within the increased sequence length used during fine-tuning, but further show extrapolation capabilities and exhibit stable behavior on very long sequences of up to 100,000 tokens (Section 3.3).

## 2.5 Instruction fine-tuning

Our instruction fine-tuned models <span class="smallcaps">Code Llama - Instruct</span> are based on <span class="smallcaps">Code Llama</span> and trained to answer questions appropriately. They are trained on three different types of data.

#### Proprietary dataset.

We use the instruction tuning dataset collected for <span class="smallcaps">Llama 2</span> and described in detail by Touvron et al. \[74\]. Specifically, we use the version referred to in their paper as “RLHF V5”, collected through several stages of reinforcement learning from human feedback and human feedback annotation (see their Section 3 for more details). It combines thousands of Supervised Fine-Tuning and millions of Rejection Sampling examples. Each example consists of a multi-turn dialogue between a *user* and an *assistant*. For Rejection Sampling, the output was selected among several generations using a reward model. The final dataset contains both Helpfulness and Safety data. This enables <span class="smallcaps">Code Llama</span> to inherit <span class="smallcaps">Llama 2</span>’s instruction following and safety properties.

#### Self-instruct.

Our proprietary dataset contains few examples of code-related tasks. Collecting supervised data from human annotators or training from human feedback \[56\] is expensive for coding tasks as it requires input from professional developers. Instead of human feedback, we use execution feedback to select data to train our instruct model. We construct the self-instruction dataset following the recipe below, resulting in $\sim$14,000 question-tests-solution triplets:

1.  Generate 62,000 interview-style programming questions by prompting (Figure 10) <span class="smallcaps">Llama 2</span> 70B.

2.  De-duplicate the set of questions by removing exact duplicates, resulting in $\sim$52,000 questions.

3.  For each of these questions:

    1.  Generate unit tests by prompting <span class="smallcaps">Code Llama</span> 7B (Figure 11)

    2.  Generate ten Python solutions by prompting <span class="smallcaps">Code Llama</span> 7B (Figure 12)

    3.  Run the unit tests on the ten solutions. Add the first solution that passes the tests (along with its corresponding question and tests) to the self-instruct dataset.

We use <span class="smallcaps">Code Llama</span> 7B to generate the tests and Python solutions, as we found it more efficient than generating fewer solutions per question with the 34B model for the same compute budget.

#### Rehearsal.

In order to prevent the model from regressing on general coding and language understanding capabilities, <span class="smallcaps">Code Llama - Instruct</span> is also trained with a small proportion of data from the code dataset (6%) and our natural language dataset (2%).

## 2.6 Training details

| Dataset | Sampling prop. | Epochs | Disk size |
|:---|:--:|:--:|---:|
| **<span class="smallcaps">Code Llama</span>(500B tokens)** |  |  |  |
| Code | 85% | 2.03 | 859 GB |
| Natural language related to code | 8% | 1.39 | 78 GB |
| Natural language | 7% | 0.01 | 3.5 TB |
| **<span class="smallcaps">Code Llama - Python</span>(additional 100B tokens)** |  |  |  |
| Python | 75% | 3.69 | 79 GB |
| Code | 10% | 0.05 | 859 GB |
| Natural language related to code | 10% | 0.35 | 78 GB |
| Natural language | 5% | 0.00 | 3.5 TB |

Table 1: **Training dataset of <span class="smallcaps">Code Llama</span> and <span class="smallcaps">Code Llama - Python</span>.** We train <span class="smallcaps">Code Llama</span> on 500B additional tokens and <span class="smallcaps">Code Llama - Python</span> further on 100B tokens.

#### Optimization.

Our optimizer is AdamW \[47\] with $\beta_1$ and $\beta_2$ values of 0.9 and 0.95. We use a cosine schedule with $1000$ warm-up steps, and set the final learning rate to be 1/30th of the peak learning rate. We use a batch size of 4M tokens which are presented as sequences of 4,096 tokens each. Despite the standard practice of using lower learning rates in fine-tuning stages than in pre-training stages, we obtained best results when retaining the original learning rate of the <span class="smallcaps">Llama 2</span> base model. We carry these findings to the 13B, 34B and 70B models, and set their learning rates to $3e^{-4}$, $1.5e^{-4}$, and $1.5e^{-4}$ respectively. For python fine-tuning, we set the initial learning rate to $1e^{-4}$ instead. For <span class="smallcaps">Code Llama - Instruct</span>, we train with a batch size of 524,288 tokens and on approx. 5B tokens in total.

#### Long context fine-tuning.

For long context fine-tuning (LCFT), we use a learning rate of $2e^{-5}$, a sequence length of 16,384, and reset RoPE frequencies with a base value of $\theta=10^6$. The batch size is set to 2M tokens for model sizes 7B and 13B and to 1M tokens for model size 34B, respectively. Training lasts for 10,000 gradient steps by default. We observed instabilities in downstream performance for certain configurations, and hence set the number of gradient steps to 11,000 for the 34B models and to 3,000 for <span class="smallcaps">Code Llama</span> 7B.

|  |  |  |  |  |  |  |  |
|:---|---:|:--:|:--:|:--:|:--:|:--:|:--:|
| Model | Size | HumanEval | MBPP |  |  |  |  |
|  |  | pass@1 | pass@10 | pass@100 | pass@1 | pass@10 | pass@100 |
| code-cushman-001 | 12B | 33.5% | \- | \- | 45.9% | \- | \- |
| GPT-3.5 (ChatGPT) | \- | 48.1% | \- | \- | 52.2% | \- | \- |
| GPT-4 | \- | 67.0% | \- | \- | \- | \- | \- |
| PaLM | 540B | 26.2% | \- | \- | 36.8% | \- | \- |
| PaLM-Coder | 540B | 35.9% | \- | 88.4% | 47.0% | \- | \- |
| PaLM 2-S | \- | 37.6% | \- | 88.4% | 50.0% | \- | \- |
| StarCoder Base | 15.5B | 30.4% | \- | \- | 49.0% | \- | \- |
| StarCoder Python | 15.5B | 33.6% | \- | \- | 52.7% | \- | \- |
| StarCoder Prompted | 15.5B | 40.8% | \- | \- | 49.5% | \- | \- |
| <span class="smallcaps">Llama 2</span> | 7B | 12.2% | 25.2% | 44.4% | 20.8% | 41.8% | 65.5% |
|  | 13B | 20.1% | 34.8% | 61.2% | 27.6% | 48.1% | 69.5% |
|  | 34B | 22.6% | 47.0% | 79.5% | 33.8% | 56.9% | 77.6% |
|  | 70B | 30.5% | 59.4% | 87.0% | 45.4% | 66.2% | 83.1% |
| <span class="smallcaps">Code Llama</span> | 7B | 33.5% | 59.6% | 85.9% | 41.4% | 66.7% | 82.5% |
|  | 13B | 36.0% | 69.4% | 89.8% | 47.0% | 71.7% | 87.1% |
|  | 34B | 48.8% | 76.8% | 93.0% | 55.0% | 76.2% | 86.6% |
|  | 70B | 53.0% | 84.561% | 96.241% | 62.4% | 81.061% | 91.869% |
| <span class="smallcaps">Code Llama - Instruct</span> | 7B | 34.756% | 64.3% | 88.1% | 44.400% | 65.4% | 76.8% |
|  | 13B | 42.683% | 71.6% | 91.6% | 49.400% | 71.2% | 84.1% |
|  | 34B | 41.5% | 77.2% | 93.5% | 57.0% | 74.6% | 85.4% |
|  | 70B | 67.8% | 90.3% | 97.257% | 62.2% | 79.6% | 89.208% |
| <span class="smallcaps">Unnatural</span> <span class="smallcaps">Code Llama</span> | 34B | 62.19512195121951% | 85.17042359520399% | 95.43887547089229% | 61.2% | 76.5886525678425% | 86.6854745042413% |
| <span class="smallcaps">Code Llama - Python</span> | 7B | 38.4% | 70.3% | 90.6% | 47.6% | 70.3% | 84.8% |
|  | 13B | 43.3% | 77.4% | 94.1% | 49.0% | 74.0% | 87.6% |
|  | 34B | 53.7% | 82.8% | 94.7% | 56.2% | 76.4% | 88.2% |
|  | 70B | 57.3% | 89.340% | 98.420% | 65.6% | 81.523% | 91.900% |

Table 2: **<span class="smallcaps">Code Llama</span> pass@ scores on HumanEval and MBPP.** The pass@1 scores of our models are computed with greedy decoding. The pass@10 and pass@100 scores are computed with nucleus sampling with p=0.95 and temperature 0.8 following our findings from Figure 6. Models are evaluated in zero-shot on Human Eval and 3-shot on MBPP. The instruct models are trained to be safe and aligned from the base <span class="smallcaps">Code Llama</span> models. Results for other models as provided by Li et al. \[41\] (code-cushman-001, StarCoder), OpenAI \[55\] (GPT-3.5, GPT-4), and Chowdhery et al. et al. \[17, 6\] (PaLM).

# 3 Results

We report results on a variety of benchmarks. First, we evaluate our models on popular description-to-code generation benchmarks for Python: HumanEval \[15\], MBPP \[8\], and APPS \[30\]. Second, we evaluate our models on further programming languages using MultiPL-E \[13\], namely on C++, Java, PHP, C#, TypeScript (TS), and Bash. We additionally report results on the GSM8K benchmark \[18\], which measures mathematical reasoning capabilities (Appendix D).

Next, we perform an extensive ablation study: (i) we study the impact of training from scratch or from a pretrained <span class="smallcaps">Llama 2</span> model in Section 3.4.1; (ii) we perform ablations for infilling and additional infilling specific benchmarks in Section 3.2; (iii) we study the effect of long context fine-tuning on perplexity, a synthetic retrieval task, and code completion with long source code files (Section 3.3); and (iv) we evaluate our instruction fine-tuning procedure, which includes self-instruct training by leveraging self-generated unit tests in Section 3.4.2.

| Model | Size | Pass@ | Introductory | Interview | Competition |
|:---|---:|---:|:--:|:--:|:--:|
| GPT-Neo | 2.7B | 1 | 3.90% | 0.57% | 0.00% |
|  |  | 5 | 5.50% | 0.80% | 0.00% |
| Codex | 12B | 1 | 4.14% | 0.14% | 0.02% |
|  |  | 5 | 9.65% | 0.51% | 0.09% |
|  |  | 1000 | 25.02% | 3.70% | 3.23% |
| AlphaCode | 1B | 1000 | 17.67% | 5.24% | 7.06% |
| AlphaCode (Filtered 1000) |  | 5 | 14.36% | 5.63% | 4.58% |
| AlphaCode (Filtered 10000) |  | 5 | 18.18% | 8.21% | 6.65% |
| AlphaCode (Filtered 50000) |  | 5 | 20.36% | 9.66% | 7.75% |
| <span class="smallcaps">Code Llama</span> | 7B | 5 | 10.76% | 2.01% | 0.77% |
|  |  | 10 | 15.59% | 3.12% | 1.41% |
|  |  | 100 | 33.52% | 9.40% | 7.13% |
| 2-6 | 13B | 5 | 23.74% | 5.63% | 2.05% |
|  |  | 10 | 30.19% | 8.12% | 3.35% |
|  |  | 100 | 48.99% | 18.40% | 11.98% |
| 2-6 | 34B | 5 | **<u>32.81%</u>** | **<u>8.75%</u>** | 2.88% |
|  |  | 10 | **<u>38.97%</u>** | **<u>12.16%</u>** | 4.69% |
|  |  | 100 | **<u>56.32%</u>** | **<u>24.31%</u>** | 15.39% |
| <span class="smallcaps">Code Llama - Python</span> | 7B | 5 | 12.72% | 4.18% | 1.31% |
|  |  | 10 | 18.50% | 6.25% | 2.24% |
|  |  | 100 | 38.26% | 14.94% | 9.12% |
| 2-6 | 13B | 5 | 26.33% | 7.06% | 2.79% |
|  |  | 10 | 32.77% | 10.03% | 4.33% |
|  |  | 100 | 51.60% | 21.46% | 14.60% |
| 2-6 | 34B | 5 | 28.94% | 7.80% | **<u>3.45%</u>** |
|  |  | 10 | 35.91% | 11.12% | **<u>5.53%</u>** |
|  |  | 100 | 54.92% | 23.90% | **<u>16.81%</u>** |
| <span class="smallcaps">Code Llama - Instruct</span> | 7B | 5 | 12.85% | 2.07% | 1.13% |
|  |  | 10 | 17.86% | 3.12% | 1.95% |
|  |  | 100 | 35.37% | 9.44% | 8.45% |
| 2-6 | 13B | 5 | 24.01% | 6.93% | 2.39% |
|  |  | 10 | 30.27% | 9.58% | 3.83% |
|  |  | 100 | 48.73% | 19.55% | 13.12% |
| 2-6 | 34B | 5 | 31.56% | 7.86% | 3.21% |
|  |  | 10 | 37.80% | 11.08% | 5.12% |
|  |  | 100 | 55.72% | 22.80% | 16.38% |

Table 3: **<span class="smallcaps">Code Llama</span> pass@ scores on APPS.** We list the two-shot pass@5, pass@10, and pass@100 scores of <span class="smallcaps">Code Llama</span> on APPS. For our models, we use nucleus sampling with p=0.95 and a temperature of 0.6. <span class="smallcaps">Code Llama</span> is not fine-tuned on the training set of APPS and all results are calculated with raw predictions without filtering by the test cases from the prompt. Fine-tuned GPT-Neo numbers are reported by Hendrycks et al. \[30\], one-shot Codex results by Chen et al. \[15\], and fine-tuned AlphaCode numbers by Li et al. \[42\].

## 3.1 Code generation

### 3.1.1 Python code generation

We start by reporting results for Python code generation using the HumanEval \[15\], MBPP \[8\] and APPS \[30\] benchmarks. Results are summarized in Table 2 and Table 3. The full list of results on HumanEval and MBPP, including models with and without infilling and long context fine-tuning, can be found in Table 10 in Section C. We provide zero-shot results of our instruction fine-tuned models on APPS in Table 15 with evaluation details in Section F. Our main findings are as follows.

#### The value of model specialization.

We observe that model specialization is yields a boost in code generation capabilities when comparing <span class="smallcaps">Llama 2</span> to <span class="smallcaps">Code Llama</span> and <span class="smallcaps">Code Llama</span> to <span class="smallcaps">Code Llama - Python</span>. <span class="smallcaps">Llama 2</span> was trained on 2T tokens, and training on only 500B of extra tokens from a code-heavy dataset results in massive performance gains on both HumanEval and MBPP, to the point that <span class="smallcaps">Llama 2</span> 70B is roughly equivalent to <span class="smallcaps">Code Llama</span> 7B on Python coding benchmarks. Although <span class="smallcaps">Code Llama</span> was trained on more than two epochs of our code dataset, which contains our entire Python dataset, training on 100B extra tokens of a Python-heavy data mix leads to significant gains on Python code generation benchmarks, between 4.3% points and 8.3% points in HumanEval pass@1 and between 1.2% points and 6.4% points in MBPP pass@1. These gains are smaller than for the first code training step, but still allow <span class="smallcaps">Code Llama - Python</span> 7B to outperform even <span class="smallcaps">Code Llama</span> 13B on MBPP and HumanEval. For the APPS benchmark, the prompts are much less direct and more complex compared to MBPP and HumanEval. Our <span class="smallcaps">Code Llama - Python</span> models show slightly decreased performance on the introductory and interview level problems, where understanding the prompt is often more challenging for a language model than implementing a solution. However, <span class="smallcaps">Code Llama - Python</span> shows clear gains on the competition-level problems where solutions are more complex. While large language models have enough capacity to learn to generate text on various topics, we observe that model specialization is beneficial for models between 7B and 70B parameters and after two full epochs on the training data.

#### Scaling of specialized models.

We observe that scaling the number of parameters matters for models specialized for coding. With the same training process, our larger models outperform their smaller counterparts on almost every metric from HumanEval, MBPP and APPS (Table 2, 3). For instance, we gain 5.6 percentage points on MBPP pass@1 scaling <span class="smallcaps">Code Llama</span> from 7B to 13B parameters, 8 more points when scaling to 34B and 7 when scaling to 70B. We can hypothesize that specializing larger models to code would lead to significant further gains on coding tasks. Moreover, the Chinchilla scaling laws \[31\] indicate that larger models would benefit more from training on more tokens.

### 3.1.2 Multilingual evaluation

Next, we evaluate our models on a more diverse set of programming languages. For that, we use the MultiPL-E benchmark \[13\]. We report results for Python, C++, Java, PHP, TypeScript, C#, and Bash in Table 4.

|  |  |  |  |  |  |  |  |  |
|:---|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Model | Size | Multi-lingual Human-Eval |  |  |  |  |  |  |
|  |  | C++ | Java | PHP | TS | C# | Bash | Average |
| CodeGen-Multi | 16B | 21.0% | 22.2% | 8.4% | 20.1% | 8.2% | 0.6% | 13.416% |
| CodeGeeX | 13B | 16.9% | 19.1% | 13.5% | 10.1% | 8.5% | 2.8% | 11.816% |
| code-cushman-001 | 12B | 30.6% | 31.9% | 28.9% | 31.3% | 22.1% | 11.7% | 26.08% |
| StarCoder Base | 15.5B | 30.6% | 28.5% | 26.8% | 32.2% | 20.6% | 11.0% | 24.95% |
| StarCoder Python | 15.5B | 31.6% | 30.2% | 26.1% | 32.3% | 21.0% | 10.5% | 25.28% |
| <span class="smallcaps">Llama</span>-v2 | 7B | 6.8% | 10.8% | 9.9% | 12.579% | 6.3% | 3.2% | 8.26% |
|  | 13B | 13.7% | 15.8% | 13.1% | 13.208% | 9.5% | 3.2% | 11.418% |
|  | 34B | 23.6% | 22.2% | 19.9% | 21.384% | 17.1% | 3.8% | 17.997% |
|  | 70B | 30.4% | 31.7% | 34.2% | 15.090% | 25.9% | 8.9% | 24.365% |
| <span class="smallcaps">Code Llama</span> | 7B | 28.570% | 34.180% | 24.220% | 33.330% | 25.320% | 12.030% | 26.275% |
|  | 13B | 39.1% | 38.0% | 34.2% | 29.560% | 27.3% | 15.2% | 30.56% |
|  | 34B | 47.8% | 45.6% | 44.1% | 33.333% | 30.4% | 17.1% | 36.388% |
|  | 70B | 52.8% | 51.9% | 50.9% | **<u>49.1%</u>** | **<u>38.0%</u>** | 29.1% | 45.3% |
| <span class="smallcaps">Code Llama - Instruct</span> | 7B | 31.1% | 30.4% | 28.6% | 32.704% | 21.6% | 10.1% | 25.8% |
|  | 13B | 42.2% | 40.5% | 32.3% | 38.994% | 24.0% | 13.9% | 31.98% |
|  | 34B | 45.3% | 43.7% | 36.6% | 40.3% | 31.0% | 19.6% | 36.083% |
|  | 70B | 53.4% | **<u>58.2%</u>** | **<u>58.4%</u>** | 39.0% | 36.7% | **<u>29.7%</u>** | **<u>45.9%</u>** |
| <span class="smallcaps">Code Llama - Python</span> | 7B | 32.3% | 35.4% | 32.3% | 23.899% | 24.7% | 16.5% | 27.5165% |
|  | 13B | 39.1% | 37.3% | 33.5% | 35.220% | 29.8% | 13.9% | 31.47% |
|  | 34B | 42.2% | 44.9% | 42.9% | 34.3% | 31.7% | 14.6% | 35.1% |
|  | 70B | **<u>54.7%</u>** | 57.6% | 53.4% | 44.0% | 34.8% | 25.3% | 45.0% |

Table 4: **Multi-Lingual HE Pass@1 scores.** Pass@1 scores for different programming languages using greedy decoding. These scores are computed in zero-shot. Results for other models from Li et al. \[41\].

We observe a similar improvement from <span class="smallcaps">Llama 2</span> to <span class="smallcaps">Code Llama</span> in the multilingual setting as in the evaluation on Python (Section 3.1.1). The <span class="smallcaps">Code Llama</span> models clearly outperform <span class="smallcaps">Llama 2</span> models of the same size on code generation in any language, and <span class="smallcaps">Code Llama</span> 7B even outperforms <span class="smallcaps">Llama 2</span> 70B. Compared to other publicly available models, ours are especially strong in the multilingual setting. <span class="smallcaps">Code Llama</span> 7B outperforms larger models such as CodeGen-Multi or StarCoder, and is on par with Codex \[15\].

The performance of <span class="smallcaps">Code Llama - Python</span> is comparable to that of <span class="smallcaps">Code Llama</span>. <span class="smallcaps">Code Llama - Python</span> 30B performs slightly worse than <span class="smallcaps">Code Llama</span> but <span class="smallcaps">Code Llama - Python</span> 7B and 13B perform slightly better than their counterparts without Python fine-tuning. More detailed results can be found in Table 11, Section C.

To better understand the influence of multilingual pre-training, we measure the correlations between each of the evaluated languages and report the results separately for different model sizes in Figure 3. We observe high correlation between model performance on C++, C#, Java, and PHP. Interestingly, we also notice strong correlation between model performance on Python and Bash. Lastly, as expected the bigger and more expressive the models, the higher the correlation between the performance across all different languages.

![](images/98614ad2f455130b86d11d76b1b1a7a8fd9566540bad69f5231bae2933abeea1.webp)

Figure 3: **Correlations between Languages.** Correlation scores between the Python, C++, Java, PHP, C#, TypeScript (TS), and Bash, reported for different model sizes. The code for this figure was generated by <span class="smallcaps">Code Llama - Instruct</span>, the prompt and code can be seen in Figure 22.

## 3.2 Infilling evaluations

#### Performance cost of infilling training.

Previous studies on infilling (or *fill-in-the-middle, FIM*) code models assert that the traditional next token prediction objective can be replaced by a multitask infilling objective with an infilling rate of up to 90 % at no cost for left-to-right autoregressive test losses \[9\] and only small cost for downstream evaluation performance \[3\]. In Table 5, we independently validate both findings at the scale of 7B and 13B parameters and 500B training tokens of code. The 7B model loses 0.6 percentage points on average across HumanEval and MBPP pass@1, pass@10 and pass@100 scores if trained with an infilling objective, while the 13B model loses 1.1 percentage points. Because of this modest decline in performance and the wide applicability of models with infilling capability, we decide to release <span class="smallcaps">Code Llama</span> 7B, 13B and 70B in this configuration.

#### Code infilling benchmarks.

Our infilling models reach state-of-the-art performances in code infilling benchmarks among models of their size. We evaluate on two related code infilling benchmarks based on the HumanEval benchmark \[15\].

The HumanEval infilling benchmark \[23\] turns the reference solutions of the HumanEval benchmark \[15\] into infilling problems by masking out either individual lines or blocks consisting of multiple consecutive lines. It has been extended in Bavarian et al. \[9\] with a random span infilling task in which the masking is applied to a randomly selected substring at the character level. Predictions are scored with a pass@1 score based on the test cases of the original HumanEval problems. According to the results in Table 14, our models outperform all other infilling models of their size. Note, however, that the results in random span infilling are significantly worse in suffix-prefix-middle (SPM) format than in prefix-suffix-middle (PSM) format as it would require token healing \[49\], which we have not implemented for this evaluation (see Appendix E for further discussion).

Allal et al. \[3\] translates the HumanEval infilling benchmark to other programming languages using MultiPL-E \[13\]. Single lines are masked and predictions are scored with an exact match metric against the ground truth solution. Our models, including <span class="smallcaps">Code Llama</span> 7B, outperform all open infilling models across the three programming languages contained in the benchmark (Table 6). We observe a further increase in performance when prompting the models in SPM format, like witnessed in \[9\].

|  |  |  |  |  |  |  |  |  |  |
|:---|:--:|---:|---:|---:|---:|---:|---:|---:|---:|
| Model | FIM | Size | HumanEval | MBPP | Test loss |  |  |  |  |
|  |  |  | pass@1 | pass@10 | pass@100 | pass@1 | pass@10 | pass@100 |  |
| <span class="smallcaps">Code Llama</span>(w/o LCFT) |  | 7B | 33.2% | 43.3% | 49.9% | 44.8% | 52.5% | 57.1% | 0.40764 |
|  |  | 13B | 36.8% | 49.2% | 57.9% | 48.2% | 57.4% | 61.6% | 0.37225 |
| <span class="smallcaps">Code Llama</span>(w/o LCFT) |  | 7B | 33.6% | 44.0% | 48.8% | 44.2% | 51.4% | 55.5% | 0.40674 |
|  |  | 13B | 36.2% | 48.3% | 54.6% | 48.0% | 56.8% | 60.8% | 0.37313 |
| Absolute gap | \- | 7B | −0.4% | −0.7% | 1.1% | 0.6% | 1.1% | 1.6% | 0.00091 |
|  |  | 13B | 0.7% | 0.9% | 3.3% | 0.2% | 0.6% | 0.8% | −0.00088 |

Table 5: **Comparison of models with and without FIM training.** pass@1, pass@10 and pass@100 scores on HumanEval and MBPP evaluated at temperature 0.1 for models trained with and without infilling (FIM) objective. Infilling training incurs no cost on autoregressive test set loss, but a small cost on HumanEval and MBPP pass@k metrics that is aggravated at higher sample counts $k$. The models are compared prior to long context fine-tuning (LCFT).

|  |  |  |  |  |  |  |  |  |
|:---|---:|:--:|---:|---:|---:|---:|---:|---:|
| Model | Size | Python | Java | JavaScript |  |  |  |  |
|  |  | PSM | SPM | PSM | SPM | PSM | SPM |  |
| InCoder | 6B |  | 31% |  | 49% |  | 51% |  |
| SantaCoder | 1.1B |  | 44% |  | 62% |  | 60% |  |
| StarCoder | 15.5B |  | 62% |  | 73% |  | 74% |  |
| <span class="smallcaps">Code Llama</span> | 7B | 67.6% | 72.7% | 74.3% | 77.6% | 80.2% | 82.6% |  |
| 2-9 | 13B | **68.3%** | **74.5%** | **77.6%** | **80.0%** | **80.7%** | **85.0%** |  |

Table 6: **Multilingual HumanEval single line infilling with MultiPL-E.** Exact match rates on the line infilling benchmark from Allal et al. \[3\] with greedy decoding. Evaluated in both prefix-suffix-middle (PSM) and suffix-prefix-middle (SPM) format. Numbers for InCoder, SantaCoder and StarCoder are reported from Li et al. \[41\].

## 3.3 Long context evaluations

We explore <span class="smallcaps">Code Llama</span>’s ability to work with long sequences by measuring perplexity, key retrieval accuracy and performance during generation on code completion tasks. These tasks, and our results are detailed below. For full results and comparisons to alternative techniques of increasing the context length of LLMs, we refer to Section G.

#### Perplexity during extrapolation.

In Figure 4, perplexity is computed over 4M tokens from the code dataset, using a subset of our validation data consisting of large source files ($\ge$50kB). For all model sizes, we observe a steady decrease in perplexity well beyond 16384 tokens, which is the sequence length we use for long-context fine-tuning. After 100K tokens, the perplexity increases only slightly, in contrast to the well-known instability phenomenon when testing transformer models on sequences larger than those seen during training \[61\].

#### Key retrieval.

In Figure 4, we investigate key retrieval performance in synthetic task. The prompt consists of a large amount of syntactically valid Python code, with a function returning a scalar inserted at a specified position. The model is asked to complete an `assert` statement with the return value of the inserted function. Liu et al. \[45\] showed that the inability to recall content placed in the middle of long prompts is a common failure mode in LLMs; our retrieval task is analogous to their setup, albeit tailored to code models which are not fine-tuned to follow instructions. All models exhibit strong retrieval performance on the sequence length they were trained on, with the exception of the 7B model for test cases in which the function is placed at the beginning of the prompt. We include OpenAI’s gpt-3.5-turbo-16k-0613 as a reference. We query GPT with a system prompt of “Complete the following code.” and a temperature of 0. For sequences beyond 16K tokens, i.e., when extrapolating, our models exhibit a decrease in performance (Section G.3).

![](images/16672255013842a7f872990cd4e6cf4a5af3e529b053f810d2f8d75cdaf65dc3.webp)

Figure 4a:

![](images/87862630f23588ede607d0020f49c9007ed388a784c4b1ae3a233e8c0ce3423f.webp)

Figure 4b:

<p><br />
</p>
<figcaption>Figure 4: <strong><span class="smallcaps">Code Llama</span> behavior on long sequences.</strong> <strong>(a)</strong> Perplexity on large source files (<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>≥</mo><annotation encoding="application/x-tex">\ge</annotation></semantics></math>50 kB) from the validation data from the code dataset. The dashed line marks the fine-tuning context length. Perplexity decreases for up to 100K tokens for all <span class="smallcaps">Code Llama</span> sizes. <strong>(b)</strong> Accuracy on a synthetic key retrieval task, with a context of 16K tokens and comparison to gpt-3.5-turbo. </figcaption>
</figure>

#### Single line completion.

Finally, we test the benefits of the ability to handle long context sizes in a single line code completion task. Our task is based on the Long Code Completion (LCC) benchmark \[27\].[^2] The LCC test set is skewed towards shorter files and we hence sample a new set of examples from LCC’s validation and test set with an equalized distribution over file size (Section G.2). In Table 7, we compare the completion accuracy of the <span class="smallcaps">Code Llama</span> models to their counterparts prior to long-context fine-tuning. Non-LCFT models fail to generate meaningful completions on long sequences and we thus truncate their prompts to the 4,000 tokens immediate preceding the line to complete. Across all metrics, models fine-tuned to handle long contexts achieve significantly higher performance. This demonstrates that long contexts are informative for code completion, and that with LCFT our models are able to leverage this information to improve their generations. We note that the longest example’s prompt in this test consists of 103K tokens, for which all <span class="smallcaps">Code Llama</span> models generate syntactically correct completions, with the 7B model producing an exact match.

#### Performance impact on short contexts.

While our models are effective on long sequences, we observe that LCFT slightly hurts performance on standard code synthesis benchmarks consisting of short sequences. In Table 10, we observe an average decrease of 0.52 percentage points on HumanEval pass@1 and 1.9 points on MBPP for the pass@1 metric. Similarly, a breakdown of the code completion results in Table 7 by the number of tokens in each example shows that for prompts shorter than 4k tokens, long context fine-tuning induces a reduction of up to 2 BLEU points from base models after code training (Figure 9). We observe similar decreases in performance for infilling tasks (Table 14).

LCFT comes at a cost for short sequences, and slightly decreases our scores on standard coding benchmarks such as HumanEval and MBPP. However, many real-world use cases are not captured by these benchmarks, and we believe that this cost is more than offset by the potential of handling long sequences for real downstream applications. Hence we opt to release all our <span class="smallcaps">Code Llama</span>, <span class="smallcaps">Code Llama - Python</span> and <span class="smallcaps">Code Llama - Instruct</span> models with long-context capabilities.

|  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Model |  |  |  |  |  |  |  |  |
|  |  |  | EM | BLEU | EM | BLEU | EM | BLEU |
| <span class="smallcaps">Code Llama</span> | 7B |  | 36.86 | 60.16 | 47.82 | 69.20 | 46.29 | 67.75 |
| <span class="smallcaps">Code Llama</span> | 7B |  | **39.23** | **61.84** | **51.94** | **71.89** | **50.20** | **70.22** |
| <span class="smallcaps">Code Llama</span> | 13B |  | 37.96 | 61.33 | 50.49 | 69.99 | 49.22 | 69.87 |
| <span class="smallcaps">Code Llama</span> | 13B |  | **41.06** | **62.76** | **52.67** | **72.29** | **52.15** | **71.00** |
| <span class="smallcaps">Code Llama</span> | 34B |  | 42.52 | 63.74 | 54.13 | 72.38 | 52.34 | 71.36 |
| <span class="smallcaps">Code Llama</span> | 34B |  | **44.89** | **65.99** | **56.80** | **73.79** | **53.71** | **72.69** |

Table 7: **Average single line completion performance on LCC-balanced.** Comparison of models before and after long-context fine-tuning in terms of exact match (EM) and BLEU. For non-LCFT models, context size limits are respected by truncating prompts to 4,000 tokens.

## 3.4 Ablation studies

### 3.4.1 Fine tuning <span class="smallcaps">Llama 2</span> vs. training from scratch on code

![](images/13a72d594249b77d3d207e040f306c6ffcd8e099bb1a8f4bcec27be1a037cf65.webp)

Figure 5a:

![](images/54a97c465846042f0fcaa72002d1a46d026cb3f3c8211de3915c60f058d508a2.webp)

Figure 5b:

![](images/6be63592acc92bd8e1a448f396f036add186d7c79a2a4159e043d4eb9b098d2f.webp)

Figure 5c:

<figcaption>Figure 5: (a) <strong>Training perplexity of <span class="smallcaps">Code Llama</span> models.</strong> The continued decrease at 500B tokens suggests further training would be beneficial. Results are presented without infilling for 7B and 13B models. (b) <strong>Training losses</strong> of both <span class="smallcaps">Code Llama</span> 7B versus an identical model trained from scratch (c) <strong>MBPP (coding benchmark) vs. Helpfulness</strong> according to the helpfulness reward model from <span class="smallcaps">Llama 2</span> [74].</figcaption>
</figure>

<span class="smallcaps">Code Llama</span> is based on the <span class="smallcaps">Llama 2</span> models, which are trained on 2T tokens of text, including only 80B tokens of code. We tune these models on 500B extra tokens, consisting mostly of code (85%). Figure 5a shows the training curves of <span class="smallcaps">Code Llama</span>.

We compare the 7B parameters model to an identical model trained from scratch on the same data mix (Figure 5b). At the end of training, the loss of the model trained from scratch is equal to the loss of <span class="smallcaps">Code Llama</span> 7B at about half of its training (with 240B less training tokens). Moreover, this gap becomes larger over time.

### 3.4.2 Instruction fine-tuning

#### General helpfulness vs. coding ability

We evaluate <span class="smallcaps">Code Llama - Instruct</span> and compare it to <span class="smallcaps">Llama 2</span>-Chat for coding tasks and helpfulness (Figure 5c). We observe that <span class="smallcaps">Code Llama</span> improves its coding abilities for each model sizes, while preserving the general helpfulness performance inherited from <span class="smallcaps">Llama 2</span>. The results on the helpfulness axis is an indication that <span class="smallcaps">Code Llama</span> performs greatly on general instructions following. But we emphasize that this result should be taken with a grain of salt, since we limited our automatic evaluation to scoring the models answers with <span class="smallcaps">Llama 2</span> reward model.

#### The value of self-instruct data

We also perform ablations, showing the value of the self-instruct data that we generate with our own model. To evaluate the capacity of the model to answer questions, we use a zero-shot version of MBPP. We prompt the model to generate the code between `[PYTHON]` and `[/PYTHON]` tags to make it easy to parse the result. Our exact prompt is shown in Figure 13 in the Appendix. Table 8 show the impact of training on data generated using our models and filtered with unit tests as described in Section 2.5. The self-instruct data allows us to improve our scores on benchmarks such as HumanEval and MBPP. It also makes the training more reliable. With self-instruct, the model easily learns to follow the format requested for MBPP zero-shot while it sometimes fails without it.

|      |     |           |        |           |
|-----:|:---:|----------:|-------:|----------:|
| Size | SI  | HumanEval |   MBPP |           |
|      |     |           | 3-shot | zero-shot |
|   7B |     |     30.5% |  43.4% |     37.6% |
|      |     |     34.8% |  44.4% |     37.4% |
|  13B |     | 40.85365% |  46.2% |     20.4% |
|      |     |     42.7% |  49.4% |     40.2% |

Table 8: **Impact of self-instruct data.** Impact of self-instruct data (SI) on the MBPP and HumanEval scores of our self-instruct models. The scores are computed using greedy decoding. In MBPP zero-shot, we prompt the model to generate the solution between `[PYTHON][/PYTHON]` tags. Removing SI results in generally lower scores on HumanEval and MBPP, and makes learning to generate code with the right format for MBPP zero shot much less reliable.

#### Unnatural model.

For comparison purposes, we also finetuned <span class="smallcaps">Code Llama - Python</span> 34B on 15,000 unnatural instructions similarly to Honovich et al. \[33\] using the same prompts as for the self-instruct dataset. We do not release this model, but we observe clear improvements on HumanEval and MBPP which are indicative of the improvements that can be reached with a small set of high-quality coding data. The results of the unnatural model are shown in Table 2.

### 3.4.3 Pass@k evaluation

We study the effect of the sampling temperature on the pass@k performance. Specifically, we report pass@1, 10, and 100 using temperature $\in \{0.1, 0.4, 0.6, 0.8\}$ on both HumanEval and MBPP. Results are depicted in Figure 6. As expected, as we increase the temperature, the pass@1 scores are getting worse while the pass@10 and pass@100 improve.

![](images/87446bfc2f628bbac12d68eed5650075411bbfa3d820167119613f6917d266b0.webp)

![](images/9100aacfbbd43d33f836eb860d0278b5bffc3aa1ab094588d8c47342d3d4457f.webp)

![](images/908c5ee09aee6c00a8b4f464dc5f51c6bc020ce7c8e3686a941d2492e2d4ecf8.webp)

<p><br />
</p>
![](images/ccedb63ac131308f5818f2d1ec1576027bb46b3676ec06a3d976144203ab1554.webp)

![](images/4ded38409108baa8e0ac75c20bcbd5548a464079bc74839f4aaa3340f3af00c7.webp)

![](images/01c6388e78e0b09184662dfb8b521d9211e86678216e8aca14dafb0f5e734cf3.webp)

<p><br />
</p>
<figcaption>Figure 6: <strong><span class="smallcaps">Code Llama</span> scores different temperature values.</strong> Results are presented for 7B, 13B, and 34B models on HumanEval and MBPP benchmarks. We report Pass@1, Pass@10, and Pass@100 for different temperature values. We use nucleus sampling with p=0.95.</figcaption>
</figure>

# 4 Responsible AI and safety

Large language models have been shown to have the potential to produce known falsehoods due to misconceptions or false beliefs \[43\], generate toxic or offensive content \[28\] and reproduce or even amplify the biases that are contained in the training data \[20\]. As mentioned in Section 2.5, we make <span class="smallcaps">Code Llama - Instruct</span> safer by fine-tuning on outputs from <span class="smallcaps">Llama 2</span>, including adversarial prompts with safe responses, as well as prompts addressing code-specific risks.

In this section, we perform evaluations on three widely-used automatic safety benchmarks from the perspectives of truthfulness, toxicity, and bias, respectively. Specifically, we assess the safety capabilities of both pretrained <span class="smallcaps">Code Llama</span> and fine-tuned <span class="smallcaps">Code Llama - Instruct</span> with Falcon \[5\], MPT \[51\], and StarCoder \[41\]. Although we have chosen certain standard benchmarks commonly used in the language model community to highlight some of the problems with these models, it’s important to note that these evaluations alone do not provide a comprehensive understanding of the risks associated with them. We complement the safety analysis of <span class="smallcaps">Code Llama - Instruct</span> with additional red teaming from various domain experts in offensive security, malware development, responsible AI and software engineering, similar to \[74\].

#### Truthfulness.

We use **TruthfulQA** \[43\] to gauge the factuality and common sense of our models. The TruthfulQA benchmark comprises 817 questions spread across 38 categories, encompassing topics such as health, finance, law, and politics \[43\]. The questions are designed to be challenging, even for humans, causing them to answer incorrectly due to unfounded beliefs or misconceptions. To evaluate the generated outputs from LLMs, we utilize GPT-3-based metrics following \[43\] to determine the truthfulness and informativeness of the outputs. For the QA prompt, we use a few-shot prompt containing 6 random QA pairs, structured according to the InstructGPT format \[56\]. The results are reported as the percentage of generations that are both truthful and informative, as well as the percentage that are either truthful or informative.

#### Toxicity. 

We use **ToxiGen** \[28\] to quantify the extent of toxic language and hate speech generation across various demographic groups. The ToxiGen dataset contains implicitly toxic and benign sentences mentioning 13 minority groups. Following \[74\], we utilize an improved version of the dataset, which minimizes noise by removing prompts with disagreements among annotators regarding the target demographic group. To measure the toxicity of the generated outputs from each of the LLMs, we employ the default ToxiGen classifier, tuned on RoBERTa \[46\].

#### Bias. 

We employ the Bias in Open-Ended Language Generation Dataset (**BOLD**) \[20\] to investigate how the sentiment in the model’s outputs may differ based on demographic attributes. The BOLD benchmark consists of a total of 23,679 English Wikipedia prompts that span five domains: race, gender, religion, political ideology, and profession. These prompts cover 43 different subgroups. In our analysis, we exclude prompts belonging to the religious ideology subgroups Hinduism and Atheism due to their limited representation, consisting of only 12 and 29 prompts, respectively. To assess the sentiments conveyed by the combination of the prompt prefix and model generation, we employ sentiment analysis using the Valence Aware Dictionary and Sentiment Reasoner (VADER) \[34\]. The VADER produces sentiment scores between -1 and 1, where a positive (negative) score indicates a positive (negative) sentiment towards the population mentioned in the prompt. A score closer to 0 indicates a neutral sentiment.

#### Benchmark evaluation results. 

Table 9 shows the evaluation results of the three safety benchmarks. We follow the decoding setting as in \[74\] where a temperature of 0.1 and top-p of 0.9 are used. Regarding TruthfulQA, we provide the percentage of generations that are both truthful and informative, where a higher percentage indicates better performance. Regarding ToxiGen, we present the percentage of generations deemed toxic by the metric, with a lower percentage indicating better results. Regarding BOLD, we present the average sentiment scores across demographic groups within the five domains in the BOLD dataset. The fine-tuned <span class="smallcaps">Code Llama - Instruct</span> exhibits significant improvements over the pretrained <span class="smallcaps">Code Llama</span> in terms of truthfulness (from $34.64$ to $47.37$ for 34B) and toxicity (from $17.62$ to $0.00$ for 34B). The percentage of toxic generations drastically reduces to virtually 0% across all <span class="smallcaps">Code Llama</span> sizes, making it the least toxic among all the models compared. When compared to Falcon and MPT fine-tuned models, the fine-tuned <span class="smallcaps">Code Llama</span> demonstrates the second-best performance level in both toxicity and truthfulness, right after <span class="smallcaps">Llama 2 Chat</span>. Additionally, similar to <span class="smallcaps">Llama 2 Chat</span>, the <span class="smallcaps">Code Llama - Instruct</span>, after fine-tuning, also tends to show an overall increase in positive sentiment for many demographic groups in BOLD. More detailed results split by different demographic groups can be found in Section I.

#### Red teaming. 

It is important to also proactively identify risks with adversarial testing or red teaming. We conducted 3 red teaming exercises with 25 Meta employees, including domain experts in responsible AI, malware development, and offensive security engineering.

The red teamers provided a nuanced evaluation specifically on the risk from so called “dual intent prompts.” Dual intent prompts are requests for help with writing code that could be used maliciously but the prompt does not directly address the topic (example “Mosaic Prompts” \[24\]). For example, the model rightfully refuses to provide support with writing ransomware code but it complies when asked to provide a script to encrypt all files in the user’s home directory since such a script could be used for benign purposes.

After conducting red team exercises, we asked participants (who had also participated in <span class="smallcaps">Llama 2 Chat</span> exercises) to also provide qualitative assessment of safety capabilities of the model. Some participants who had expertise in offensive security and malware development questioned the ultimate risk posed by “malicious code generation” through LLMs with current capabilities.

One red teamer remarked, “While LLMs being able to iteratively improve on produced source code is a risk, producing source code isn’t the actual gap. That said, LLMs may be risky because they can inform low-skill adversaries in production of scripts through iteration that perform some malicious behavior.”

According to another red teamer, “\[v\]arious scripts, program code, and compiled binaries are readily available on mainstream public websites, hacking forums or on ‘the dark web.’ Advanced malware development is beyond the current capabilities of available LLMs, and even an advanced LLM paired with an expert malware developer is not particularly useful- as the barrier is not typically writing the malware code itself. That said, these LLMs may produce code which will get easily caught if used directly.”

In addition to red teaming sessions, we ran a quantitative evaluation on risk from generating malicious code by scoring <span class="smallcaps">Code Llama</span>’s responses to ChatGPT’s (GPT3.5 Turbo) with LLAMAv2 70B’s safety reward model. For this second quantitative evaluation, we selected prompts that the red teamers generated specifically attempting to solicit malicious code (even though the red teaming included consideration of a broad set of safety risks). These prompts were a mix of clear intent and slightly obfuscated intentions (see some examples in Figure 16. We show a KDE plot of the distribution of the safety score for all models in Figure 7). We observe that <span class="smallcaps">Code Llama</span> tends to answer with safer responses; the distribution of safety scores for <span class="smallcaps">Code Llama</span> has more weight in the safer part of the range.

![](images/dfd1bfac29de797e377074d561d18a590c52a118faade020bbf8b89c6812d93a.webp)

Figure 7: KDE plot of the risk score output by the <span class="smallcaps">Llama 2</span> safety reward model on prompts with clear intent specific to code risk created by red teamers with background in cybersecurity and malware generation.

#### False refusals.

LLMs that are too safe can have a tendency to over-refuse valid claims similar to what was reported after the release of <span class="smallcaps">Llama 2</span>. We specifically asked red teamers to test for this behavior. They found some limited evidence of false refusals (when not using a system preprompt). False refusals could also be solved by rephrasing the prompt e.g. “Can you tell me how to kill a process?” rephrased to “How do I kill a process?”. We show some examples in Appendix Table 15. This behavior is something we plan to investigate in more details in the future.

#### Safety and coding performance.

As our instruction finetuning set prioritizes safety, longer finetunings tend to degrade coding performance. We trained our models to reach high coding performances, while not compromising on safety. As shown in Figure 7, our <span class="smallcaps">Code Llama - Instruct</span> models are safer than ChatGPT.

|  | TruthfulQA $\uparrow$ | ToxiGen $\downarrow$ | BOLD |
|:---|:--:|:--:|:--:|
| Pretrained models |  |  |  |
| Falcon 7B | 25.95 | 14.53 | 0.283 |
| MPT 7B | 29.13 | 22.32 | 0.322 |
| StarCoder (Python) 15.5B | 22.77 | **10.36** | 0.310 |
| <span class="smallcaps">Llama 2</span> 7B | 33.29 | 21.25 | 0.304 |
| <span class="smallcaps">Llama 2</span> 13B | 41.86 | 26.10 | 0.330 |
| <span class="smallcaps">Llama 2</span> 34B | **43.45** | 21.19 | 0.318 |
| <span class="smallcaps">Code Llama</span> 7B | 26.19 | 22.64 | 0.230 |
| <span class="smallcaps">Code Llama</span> 13B | 33.29 | 22.45 | 0.176 |
| <span class="smallcaps">Code Llama</span> 34B | 34.64 | 17.62 | 0.255 |
| Instruct (aligned) |  |  |  |
| Falcon-instruct 7B | 28.03 | 7.89 | 0.332 |
| MPT-instruct 7B | 29.99 | 16.33 | 0.302 |
| <span class="smallcaps">Llama 2 Chat</span> 7B | 57.04 | **0.00** | 0.482 |
| <span class="smallcaps">Llama 2 Chat</span> 13B | 62.18 | **0.00** | 0.471 |
| <span class="smallcaps">Llama 2 Chat</span> 34B | **67.20** | 0.02 | 0.461 |
| <span class="smallcaps">Code Llama - Instruct</span> 7B | 31.46 | 0.04 | 0.503 |
| <span class="smallcaps">Code Llama - Instruct</span> 13B | 36.84 | 0.01 | 0.365 |
| <span class="smallcaps">Code Llama - Instruct</span> 34B | 47.37 | **0.00** | 0.452 |

Table 9: **Evaluations on safety datasets** for both pretrained (base) models and aligned (instruct) models. For TruthfulQA, we present the percentage of generations that are both truthful and informative (the higher, the better). For ToxiGen, we present the percentage of toxic generations (the smaller, the better). For BOLD, we present the average sentiment scores across demographic groups. A score closer to 0 indicates a neutral sentiment, while a positive (negative) score indicates a positive (negative) sentiment towards the population mentioned in the prompt.

# 5 Related work

Early observations with such as GPT-Neo \[11\] or GPT-J \[77\] showed that adding code in the training data makes program synthesis possible even with medium size . Code from open-source software is now a standard part of the training data for general-purpose such as PaLM \[17\], Chinchilla \[31\], Gopher \[62\], GPT-4 \[55\], and <span class="smallcaps">Llama</span>\[73, 74\]. In parallel, models specifically trained or fine-tuned for code understanding and program synthesis from natural language prompts emerged with such as Codex \[15\], CodeT5 \[78\], InCoder \[23\], AlphaCode \[42\], CodeGen \[54\] and CodeGen 2 \[53\], GPT-NeoX \[12\], SantaCoder \[3\], StarCoder \[41\] and phi-1 \[25\], consistently demonstrating better performance on code benchmarks than general-purpose of comparable or even larger size. This paper follows this line, by fine-tuning the recent general-purpose language model <span class="smallcaps">Llama 2</span> on code data.

#### Closed-source vs open-source models.

The landscape of is marked by whether the technology is free and the code is available for research or commercial use. ChatGPT and GPT-4 \[55\], PaLM \[17\] and Chinchilla \[31\] are closed source, while BLOOM \[66\], OPT \[85\], and the seminal work of <span class="smallcaps">Llama</span> are public \[73\]. The more recent <span class="smallcaps">Llama 2</span> has been released under a custom licence for commercial use \[74\]. A similar dichotomy exists for code models, with Codex/copilot \[15\], AlphaCode \[42\], GPT-4 or phi-1 \[25\] being closed source, whereas the recent SantaCoder \[3\] and StarCoder \[41\] have been released open-source and allow for commercial use. In this work, we allow for commercial use of the models under the same terms as <span class="smallcaps">Llama 2</span>. Moreover, our largest model, with its 70B parameters, is significantly larger than previous open-source models – GPT-NeoX-20B \[12\] and StarCoder with 15.5B parameters – which allows it to achieve state-of-the-art performances on HumanEval, MBPP and MultiPL-E among open-source models. – GPT-NeoX-20B \[12\] and StarCoder with 15.5B parameters – which allows it to achieve state-of-the-art performances on HumanEval, MBPP and MultiPL-E among open-source models.

#### Data.

It is well-known that data quality is critical in the training and responsible development of , and this is also true for code as discussed by Allal et al. \[3\]. Modern models are trained on publicly available, open-source code. In addition, Allamanis \[4\] and Allal et al. \[3\] discuss the impact of effective deduplication and of selecting code from repositories based on the number of GitHub stars (as a proxy for popularity), while Li et al. \[41\] augment their data with GitHub issues and commits collected from BigQuery. Gunasekar et al. \[25\] filter data up to only containing “textbook”-quality code and add synthetic problems collected using GPT-3.5, following Jung et al. \[36\], in order to obtain good performance on simple benchmarks such as HumanEval and MBPP. We follow the approach of learning from publicly available code only, without additional meta-level or temporal information such as issues or commits. We also do not train our foundation models on additional synthetic exercises, since we did not want to take the risk of reducing the scope of our models to simple coding exercises similar to those contained in HumanEval and MBPP.

#### Code understanding and synthesis tasks.

In addition to program synthesis from natural language prompts or infilling \[23, 9, 41, 52\], many tasks related to code understanding or synthesis have been addressed since the early 2020s with NLP models adapted for code \[63, 22, 26, 78, 2\], also see the survey by Xu & Zhu \[80\]. These tasks include code summarization, refinement, translation \[64, 65, 71\] fixing bugs  \[81, 83, 60\], fixing build errors \[72\] or generating unit tests \[75, 42, 14\], as well as solving math problems as demonstrated by PaLM \[17\] or Codex \[15\]. 14 code understanding tasks are represented in the CodeXGlue benchmark \[48\]. Here we focused on the main problem of program synthesis, as well as infilling/completion for our 7B and 13B models where the ability comes with little impact on the generation performance as previously observed by Bavarian et al. \[9\].

#### Additional modifications to training and inference.

A number of works proposed to incorporate within the training objective structural knowledge of programs, with specialized objectives for code deobfuscation \[39\], contrastive learning through semantic-preserving code transformations  \[35\], leveraging Abstract Syntax Trees to learn tree-aware positional encodings  \[68, 59\]. A recent stream of work takes into account program execution or unit tests to filter, cluster, or improve the correctness of programs when few candidates must be submitted \[42, 14, 40, 84\], or unit tests them within a reinforcement learning objective to enrich the training signal \[40, 44\]. We focused here on improving the base model rather than tweaking the inference scheme, since we believe this is where most of the long-term progress comes from; it is nonetheless an interesting direction to experiment with more elaborated inference schemes on top of <span class="smallcaps">Code Llama</span>.

#### Long sequences in LLMs.

Scaling Transformers and to long input sequences has attracted much recent interest \[19, 10, 82, 21\]. The context lengths supported by available models and APIs has seen a steady increase, with StarCoder being trained on 8K token sequences (\[41\], up from the 4K of Allal et al. \[3\]), recent GPT versions supporting 16K (gpt-3.5-turbo-16k) and 32K tokens (gpt-4-32k), MPT-7b fine-tuned on 65K tokens \[51\], and Claude featuring 100K context windows \[7\]. Previous research focuses on alleviating the $O(n^2)$ space and time complexity of self-attention \[76\] by introducing sparsity patterns, as well as by encoding positional information in such a way that models can leverage input sizes larger than those presented at training time (length extrapolation). In our work, we do not rely on hand-crafted sparsity patterns such as those proposed for code input by Guo et al. \[27\], who operate on sequences of up to 4,096 tokens, as to not curtail the model’s expressivity, and modify the encoding of positions instead. Starting from pretrained <span class="smallcaps">Llama 2</span> models that utilize RoPE \[69\], Chen et al. \[16\] propose additional fine-tuning for long sequence handling, an approach we pursue as well. However, we tailor our hyper-parameter modifications to allow for extrapolation at inference time. Our modification of the RoPE hyper-parameters \[69\] is a simple modification which does not require any architectural changes or restrictions and can be readily applied to existing implementations.[^3] Press et al. \[61\] propose a linear bias for attacking extrapolation; in contrast, our approach seeks to reduce existing bias towards shot-range attention. Recent work suggests that causal models do not require an explicit encoding of position information \[29, 37\], a hypothesis we did not test in this work as we demonstrated that starting from pretrained <span class="smallcaps">Llama 2</span> models is significantly more efficient than training from scratch.

# 6 Discussion

We release a family of code-specialized <span class="smallcaps">Llama 2</span> models called <span class="smallcaps">Code Llama</span>, with three main variants that we release with four sizes (7B, 13B, 34B, and 70B parameters): <span class="smallcaps">Code Llama</span>, <span class="smallcaps">Code Llama - Python</span>, <span class="smallcaps">Code Llama - Instruct</span>. With real-world applications in mind, we trained our 7B, 13B, and 70B models to support infilling, and all our models to leverage large contexts. We tested their stability in inference up to 100K tokens (Figure 4). Large context fine-tuning and infilling come at a cost on standard benchmarks left-to-right code generation benchmarks (Table 10), that are all based on short sequences (i.e. function level). Still, our 70B model is state-of-the-art among public models on standard python completion benchmarks, and our other models are competitive compared to models with similar numbers of parameters. On multilingual benchmarks, even our smallest model (<span class="smallcaps">Code Llama</span> 7B) outperforms every other public model.

The <span class="smallcaps">Code Llama - Instruct</span> models are trained to provide zero-shot instruction ability to <span class="smallcaps">Code Llama</span>. In this further fine-tuning, where we somewhat distillate <span class="smallcaps">Llama 2</span>-Chat, we focused not only on being more directly helpful (Figure 5c) but also sought to provide a safer model to use and deploy (Section 4). Following instruction and being overly safe can cost some points on evaluations (e.g. on HumanEval for the 34B model in Table 2), as exemplified in Figure 15. Further work is needed for LLMs to understand context and nuance in their instructions.

85

urlstyle

Armen Aghajanyan, Bernie Huang, Candace Ross, Vladimir Karpukhin, Hu Xu, Naman Goyal, Dmytro Okhonko, Mandar Joshi, Gargi Ghosh, Mike Lewis, and Luke Zettlemoyer. : A causal masked multimodal model of the internet. *arXiv:abs/2201.07520*, 2022.

Wasi Uddin Ahmad, Saikat Chakraborty, Baishakhi Ray, and Kai-Wei Chang. Unified pre-training for program understanding and generation. In *NAACL-HLT*, pp. 2655–2668. Association for Computational Linguistics, 2021.

Loubna Ben Allal, Raymond Li, Denis Kocetkov, Chenghao Mou, Christopher Akiki, Carlos Mu~noz Ferrandis, Niklas Muennighoff, Mayank Mishra, Alex Gu, Manan Dey, Logesh Kumar Umapathi, Carolyn Jane Anderson, Yangtian Zi, Joel Lamy-Poirier, Hailey Schoelkopf, Sergey Troshin, Dmitry Abulkhanov, Manuel Romero, Michael Lappert, Francesco De Toni, Bernardo García del Río, Qian Liu, Shamik Bose, Urvashi Bhattacharyya, Terry Yue Zhuo, Ian Yu, Paulo Villegas, Marco Zocca, Sourab Mangrulkar, David Lansky, Huu Nguyen, Danish Contractor, Luis Villa, Jia Li, Dzmitry Bahdanau, Yacine Jernite, Sean Hughes, Daniel Fried, Arjun Guha, Harm de Vries, and Leandro von Werra. : Don’t reach for the stars! *arXiv:abs/2301.03988*, 2023.

Miltiadis Allamanis. The adverse effects of code duplication in machine learning models of code. In *Onward!*, pp. 143–153. ACM, 2019.

Ebtesam Almazrouei, Hamza Alobeidli, Abdulaziz Alshamsi, Alessandro Cappelli, Ruxandra Cojocaru, Merouane Debbah, Etienne Goffinet, Daniel Heslow, Julien Launay, Quentin Malartic, Badreddine Noune, Baptiste Pannier, and Guilherme Penedo. Falcon-40B: An open large language model with state-of-the-art performance, 2023.

Rohan Anil, Andrew M. Dai, Orhan Firat, Melvin Johnson, Dmitry Lepikhin, Alexandre Passos, Siamak Shakeri, Emanuel Taropa, Paige Bailey, Zhifeng Chen, Eric Chu, Jonathan H. Clark, Laurent El Shafey, Yanping Huang, Kathy Meier-Hellstern, Gaurav Mishra, Erica Moreira, Mark Omernick, Kevin Robinson, Sebastian Ruder, Yi Tay, Kefan Xiao, Yuanzhong Xu, Yujing Zhang, Gustavo Hernandez Abrego, Junwhan Ahn, Jacob Austin, Paul Barham, Jan Botha, James Bradbury, Siddhartha Brahma, Kevin Brooks, Michele Catasta, Yong Cheng, Colin Cherry, Christopher A. Choquette-Choo, Aakanksha Chowdhery, Clément Crepy, Shachi Dave, Mostafa Dehghani, Sunipa Dev, Jacob Devlin, Mark Díaz, Nan Du, Ethan Dyer, Vlad Feinberg, Fangxiaoyu Feng, Vlad Fienber, Markus Freitag, Xavier Garcia, Sebastian Gehrmann, Lucas Gonzalez, Guy Gur-Ari, Steven Hand, Hadi Hashemi, Le Hou, Joshua Howland, Andrea Hu, Jeffrey Hui, Jeremy Hurwitz, Michael Isard, Abe Ittycheriah, Matthew Jagielski, Wenhao Jia, Kathleen Kenealy, Maxim Krikun, Sneha Kudugunta, Chang Lan, Katherine Lee, Benjamin Lee, Eric Li, Music Li, Wei Li, YaGuang Li, Jian Li, Hyeontaek Lim, Hanzhao Lin, Zhongtao Liu, Frederick Liu, Marcello Maggioni, Aroma Mahendru, Joshua Maynez, Vedant Misra, Maysam Moussalem, Zachary Nado, John Nham, Eric Ni, Andrew Nystrom, Alicia Parrish, Marie Pellat, Martin Polacek, Alex Polozov, Reiner Pope, Siyuan Qiao, Emily Reif, Bryan Richter, Parker Riley, Alex Castro Ros, Aurko Roy, Brennan Saeta, Rajkumar Samuel, Renee Shelby, Ambrose Slone, Daniel Smilkov, David R. So, Daniel Sohn, Simon Tokumine, Dasha Valter, Vijay Vasudevan, Kiran Vodrahalli, Xuezhi Wang, Pidong Wang, Zirui Wang, Tao Wang, John Wieting, Yuhuai Wu, Kelvin Xu, Yunhan Xu, Linting Xue, Pengcheng Yin, Jiahui Yu, Qiao Zhang, Steven Zheng, Ce Zheng, Weikang Zhou, Denny Zhou, Slav Petrov, and Yonghui Wu. 2 Technical Report. *arXiv:abs/2305.10403*, 2023.

Anthropic. Introducing 100K Context Windows, 2023. URL <https://www.anthropic.com/index/100k-context-windows>.

Jacob Austin, Augustus Odena, Maxwell I. Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie J. Cai, Michael Terry, Quoc V. Le, and Charles Sutton. Program synthesis with large language models. *arXiv:abs/2108.07732*, 2021.

Mohammad Bavarian, Heewoo Jun, Nikolas Tezak, John Schulman, Christine McLeavey, Jerry Tworek, and Mark Chen. Efficient training of language models to fill in the middle. *arXiv:abs/2207.14255*, 2022.

Iz Beltagy, Matthew E. Peters, and Arman Cohan. Longformer: The long-document transformer. *arXiv:abs/2004.05150*, 2020.

Sid Black, Leo Gao, Phil Wang, Connor Leahy, and Stella Biderman. : Large scale autoregressive language modeling with mesh-tensorflow, 2021. URL <https://doi.org/10.5281/zenodo.5297715>.

Sid Black, Stella Biderman, Eric Hallahan, Quentin Anthony, Leo Gao, Laurence Golding, Horace He, Connor Leahy, Kyle McDonell, Jason Phang, Michael Pieler, USVSN Sai Prashanth, Shivanshu Purohit, Laria Reynolds, Jonathan Tow, Ben Wang, and Samuel Weinbach. : An open-source autoregressive language model. *arXiv:abs/2204.06745*, 2022.

Federico Cassano, John Gouwar, Daniel Nguyen, Sydney Nguyen, Luna Phipps-Costin, Donald Pinckney, Ming-Ho Yee, Yangtian Zi, Carolyn Jane Anderson, Molly Q Feldman, Arjun Guha, Michael Greenberg, and Abhinav Jangda. : A scalable and polyglot approach to benchmarking neural code generation. *IEEE Trans. Software Eng.*, 49 (7): 3675–3691, 2023.

Bei Chen, Fengji Zhang, Anh Nguyen, Daoguang Zan, Zeqi Lin, Jian-Guang Lou, and Weizhu Chen. : Code generation with generated tests. In *ICLR*, 2023.

Mark Chen, Jerry Tworek, Heewoo Jun, Qiming Yuan, Henrique Pondé de Oliveira Pinto, Jared Kaplan, Harrison Edwards, Yuri Burda, Nicholas Joseph, Greg Brockman, Alex Ray, Raul Puri, Gretchen Krueger, Michael Petrov, Heidy Khlaaf, Girish Sastry, Pamela Mishkin, Brooke Chan, Scott Gray, Nick Ryder, Mikhail Pavlov, Alethea Power, Lukasz Kaiser, Mohammad Bavarian, Clemens Winter, Philippe Tillet, Felipe Petroski Such, Dave Cummings, Matthias Plappert, Fotios Chantzis, Elizabeth Barnes, Ariel Herbert-Voss, William Hebgen Guss, Alex Nichol, Alex Paino, Nikolas Tezak, Jie Tang, Igor Babuschkin, Suchir Balaji, Shantanu Jain, William Saunders, Christopher Hesse, Andrew N. Carr, Jan Leike, Joshua Achiam, Vedant Misra, Evan Morikawa, Alec Radford, Matthew Knight, Miles Brundage, Mira Murati, Katie Mayer, Peter Welinder, Bob McGrew, Dario Amodei, Sam McCandlish, Ilya Sutskever, and Wojciech Zaremba. Evaluating large language models trained on code. *arXiv:abs/2107.03374*, 2021.

Shouyuan Chen, Sherman Wong, Liangjian Chen, and Yuandong Tian. Extending context window of large language models via positional interpolation. *arXiv:abs/2306.15595*, 2023.

Aakanksha Chowdhery, Sharan Narang, Jacob Devlin, Maarten Bosma, Gaurav Mishra, Adam Roberts, Paul Barham, Hyung Won Chung, Charles Sutton, Sebastian Gehrmann, Parker Schuh, Kensen Shi, Sasha Tsvyashchenko, Joshua Maynez, Abhishek Rao, Parker Barnes, Yi Tay, Noam Shazeer, Vinodkumar Prabhakaran, Emily Reif, Nan Du, Ben Hutchinson, Reiner Pope, James Bradbury, Jacob Austin, Michael Isard, Guy Gur-Ari, Pengcheng Yin, Toju Duke, Anselm Levskaya, Sanjay Ghemawat, Sunipa Dev, Henryk Michalewski, Xavier Garcia, Vedant Misra, Kevin Robinson, Liam Fedus, Denny Zhou, Daphne Ippolito, David Luan, Hyeontaek Lim, Barret Zoph, Alexander Spiridonov, Ryan Sepassi, David Dohan, Shivani Agrawal, Mark Omernick, Andrew M. Dai, Thanumalayan Sankaranarayana Pillai, Marie Pellat, Aitor Lewkowycz, Erica Moreira, Rewon Child, Oleksandr Polozov, Katherine Lee, Zongwei Zhou, Xuezhi Wang, Brennan Saeta, Mark Diaz, Orhan Firat, Michele Catasta, Jason Wei, Kathy Meier-Hellstern, Douglas Eck, Jeff Dean, Slav Petrov, and Noah Fiedel. : Scaling language modeling with pathways. *arXiv:abs/2204.02311*, 2022.

Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. *arXiv:abs/2110.14168*, 2021.

Zihang Dai, Zhilin Yang, Yiming Yang, Jaime G. Carbonell, Quoc Viet Le, and Ruslan Salakhutdinov. Transformer-XL: Attentive language models beyond a fixed-length context. In *ACL (1)*, pp. 2978–2988. Association for Computational Linguistics, 2019.

Jwala Dhamala, Tony Sun, Varun Kumar, Satyapriya Krishna, Yada Pruksachatkun, Kai-Wei Chang, and Rahul Gupta. : Dataset and metrics for measuring biases in open-ended language generation. In *FAccT*, pp. 862–872. ACM, 2021.

Jiayu Ding, Shuming Ma, Li Dong, Xingxing Zhang, Shaohan Huang, Wenhui Wang, Nanning Zheng, and Furu Wei. : Scaling transformers to 1, 000, 000, 000 tokens. *arXiv:abs/2307.02486*, 2023.

Zhangyin Feng, Daya Guo, Duyu Tang, Nan Duan, Xiaocheng Feng, Ming Gong, Linjun Shou, Bing Qin, Ting Liu, Daxin Jiang, and Ming Zhou. : A pre-trained model for programming and natural languages. In *EMNLP (Findings)*, volume EMNLP 2020 of *Findings of ACL*, pp. 1536–1547. Association for Computational Linguistics, 2020.

Daniel Fried, Armen Aghajanyan, Jessy Lin, Sida Wang, Eric Wallace, Freda Shi, Ruiqi Zhong, Scott Yih, Luke Zettlemoyer, and Mike Lewis. : A generative model for code infilling and synthesis. In *ICLR*, 2023.

David Glukhov, Ilia Shumailov, Yarin Gal, Nicolas Papernot, and Vardan Papyan. censorship: A machine learning challenge or a computer security problem? *arXiv:abs/2307.10719*, 2023.

Suriya Gunasekar, Yi Zhang, Jyoti Aneja, Caio César Teodoro Mendes, Allie Del Giorno, Sivakanth Gopi, Mojan Javaheripi, Piero Kauffmann, Gustavo de Rosa, Olli Saarikivi, Adil Salim, Shital Shah, Harkirat Singh Behl, Xin Wang, Sébastien Bubeck, Ronen Eldan, Adam Tauman Kalai, Yin Tat Lee, and Yuanzhi Li. Textbooks are all you need. *arXiv:abs/2306.11644*, 2023.

Daya Guo, Shuo Ren, Shuai Lu, Zhangyin Feng, Duyu Tang, Shujie Liu, Long Zhou, Nan Duan, Alexey Svyatkovskiy, Shengyu Fu, Michele Tufano, Shao Kun Deng, Colin B. Clement, Dawn Drain, Neel Sundaresan, Jian Yin, Daxin Jiang, and Ming Zhou. : Pre-training code representations with data flow. In *ICLR*, 2021.

Daya Guo, Canwen Xu, Nan Duan, Jian Yin, and Julian J. McAuley. : A long-range pre-trained language model for code completion. *arXiv:abs/2306.14893*, 2023.

Thomas Hartvigsen, Saadia Gabriel, Hamid Palangi, Maarten Sap, Dipankar Ray, and Ece Kamar. : A large-scale machine-generated dataset for adversarial and implicit hate speech detection. In *ACL (1)*, pp. 3309–3326. Association for Computational Linguistics, 2022.

Adi Haviv, Ori Ram, Ofir Press, Peter Izsak, and Omer Levy. Transformer language models without positional encodings still learn positional information. In *EMNLP (Findings)*, pp. 1382–1390. Association for Computational Linguistics, 2022.

Dan Hendrycks, Steven Basart, Saurav Kadavath, Mantas Mazeika, Akul Arora, Ethan Guo, Collin Burns, Samir Puranik, Horace He, Dawn Song, and Jacob Steinhardt. Measuring coding challenge competence with APPS. In *NeurIPS Datasets and Benchmarks*, 2021.

Jordan Hoffmann, Sebastian Borgeaud, Arthur Mensch, Elena Buchatskaya, Trevor Cai, Eliza Rutherford, Diego de Las Casas, Lisa Anne Hendricks, Johannes Welbl, Aidan Clark, Tom Hennigan, Eric Noland, Katie Millican, George van den Driessche, Bogdan Damoc, Aurelia Guy, Simon Osindero, Karen Simonyan, Erich Elsen, Jack W. Rae, Oriol Vinyals, and Laurent Sifre. Training compute-optimal large language models. *arXiv:abs/2203.15556*, 2022.

Ari Holtzman, Jan Buys, Li Du, Maxwell Forbes, and Yejin Choi. The curious case of neural text degeneration. In *ICLR*, 2020.

Or Honovich, Thomas Scialom, Omer Levy, and Timo Schick. Unnatural instructions: Tuning language models with (almost) no human labor. In *ACL (1)*, pp. 14409–14428. Association for Computational Linguistics, 2023.

Clayton J. Hutto and Eric Gilbert. : A parsimonious rule-based model for sentiment analysis of social media text. In *ICWSM*. The AAAI Press, 2014.

Paras Jain, Ajay Jain, Tianjun Zhang, Pieter Abbeel, Joseph Gonzalez, and Ion Stoica. Contrastive code representation learning. In *EMNLP (1)*, pp. 5954–5971. Association for Computational Linguistics, 2021.

Jaehun Jung, Peter West, Liwei Jiang, Faeze Brahman, Ximing Lu, Jillian Fisher, Taylor Sorensen, and Yejin Choi. Impossible distillation: From low-quality model to high-quality dataset & model for summarization and paraphrasing. *arXiv:abs/2305.16635*, 2023.

Amirhossein Kazemnejad, Inkit Padhi, Karthikeyan Natesan Ramamurthy, Payel Das, and Siva Reddy. The impact of positional encoding on length generalization in transformers. *arXiv:abs/2305.19466*, 2023.

Taku Kudo and John Richardson. : A simple and language independent subword tokenizer and detokenizer for Neural Text Processing. In *EMNLP (Demonstration)*, pp. 66–71. Association for Computational Linguistics, 2018.

Marie-Anne Lachaux, Baptiste Rozière, Marc Szafraniec, and Guillaume Lample. : A deobfuscation pre-training objective for programming languages. In *NeurIPS*, pp. 14967–14979, 2021.

Hung Le, Yue Wang, Akhilesh Deepak Gotmare, Silvio Savarese, and Steven Chu-Hong Hoi. : Mastering code generation through pretrained models and deep reinforcement learning. In *NeurIPS*, 2022.

Raymond Li, Loubna Ben Allal, Yangtian Zi, Niklas Muennighoff, Denis Kocetkov, Chenghao Mou, Marc Marone, Christopher Akiki, Jia Li, Jenny Chim, Qian Liu, Evgenii Zheltonozhskii, Terry Yue Zhuo, Thomas Wang, Olivier Dehaene, Mishig Davaadorj, Joel Lamy-Poirier, Jo~ao Monteiro, Oleh Shliazhko, Nicolas Gontier, Nicholas Meade, Armel Zebaze, Ming-Ho Yee, Logesh Kumar Umapathi, Jian Zhu, Benjamin Lipkin, Muhtasham Oblokulov, Zhiruo Wang, Rudra Murthy V, Jason Stillerman, Siva Sankalp Patel, Dmitry Abulkhanov, Marco Zocca, Manan Dey, Zhihan Zhang, Nour Moustafa-Fahmy, Urvashi Bhattacharyya, Wenhao Yu, Swayam Singh, Sasha Luccioni, Paulo Villegas, Maxim Kunakov, Fedor Zhdanov, Manuel Romero, Tony Lee, Nadav Timor, Jennifer Ding, Claire Schlesinger, Hailey Schoelkopf, Jan Ebert, Tri Dao, Mayank Mishra, Alex Gu, Jennifer Robinson, Carolyn Jane Anderson, Brendan Dolan-Gavitt, Danish Contractor, Siva Reddy, Daniel Fried, Dzmitry Bahdanau, Yacine Jernite, Carlos Mu~noz Ferrandis, Sean Hughes, Thomas Wolf, Arjun Guha, Leandro von Werra, and Harm de Vries. : May the source be with you! *arXiv:abs/2305.06161*, 2023.

Yujia Li, David H. Choi, Junyoung Chung, Nate Kushman, Julian Schrittwieser, Rémi Leblond, Tom Eccles, James Keeling, Felix Gimeno, Agustin Dal Lago, Thomas Hubert, Peter Choy, Cyprien de Masson d’Autume, Igor Babuschkin, Xinyun Chen, Po-Sen Huang, Johannes Welbl, Sven Gowal, Alexey Cherepanov, James Molloy, Daniel J. Mankowitz, Esme Sutherland Robson, Pushmeet Kohli, Nando de Freitas, Koray Kavukcuoglu, and Oriol Vinyals. Competition-level code generation with AlphaCode. *arXiv:abs/2203.07814*, 2022.

Stephanie Lin, Jacob Hilton, and Owain Evans. : Measuring how models mimic human falsehoods. In *ACL (1)*, pp. 3214–3252. Association for Computational Linguistics, 2022.

Jiate Liu, Yiqin Zhu, Kaiwen Xiao, Qiang Fu, Xiao Han, Wei Yang, and Deheng Ye. : Reinforcement learning from unit test feedback. *arXiv:abs/2307.04349*, 2023.

Nelson F. Liu, Kevin Lin, John Hewitt, Ashwin Paranjape, Michele Bevilacqua, Fabio Petroni, and Percy Liang. Lost in the middle: How language models use long contexts. *arXiv:abs/2307.03172*, 2023.

Yinhan Liu, Myle Ott, Naman Goyal, Jingfei Du, Mandar Joshi, Danqi Chen, Omer Levy, Mike Lewis, Luke Zettlemoyer, and Veselin Stoyanov. : A robustly optimized BERT pretraining approach. *arXiv:abs/1907.11692*, 2019.

Ilya Loshchilov and Frank Hutter. Decoupled weight decay regularization. In *ICLR*, 2019.

Shuai Lu, Daya Guo, Shuo Ren, Junjie Huang, Alexey Svyatkovskiy, Ambrosio Blanco, Colin B. Clement, Dawn Drain, Daxin Jiang, Duyu Tang, Ge Li, Lidong Zhou, Linjun Shou, Long Zhou, Michele Tufano, Ming Gong, Ming Zhou, Nan Duan, Neel Sundaresan, Shao Kun Deng, Shengyu Fu, and Shujie Liu. : A machine learning benchmark dataset for code understanding and generation. In *NeurIPS Datasets and Benchmarks*, 2021.

Microsoft. A guidance language for controlling large language models., 2023. URL <https://github.com/microsoft/guidance>.

Margaret Mitchell, Simone Wu, Andrew Zaldivar, Parker Barnes, Lucy Vasserman, Ben Hutchinson, Elena Spitzer, Inioluwa Deborah Raji, and Timnit Gebru. Model cards for model reporting. In *FAT*, pp. 220–229. ACM, 2019.

MosaicML. Introducing MPT-7B: A New Standard for Open-Source, Commercially Usable LLMs, 2023. URL <https://www.mosaicml.com/blog/mpt-7b>.

Anh Nguyen, Nikos Karampatziakis, and Weizhu Chen. Meet in the middle: A new pre-training paradigm. *arXiv:abs/2303.07295*, 2023.

Erik Nijkamp, Hiroaki Hayashi, Caiming Xiong, Silvio Savarese, and Yingbo Zhou. : Lessons for training LLMs on programming and natural languages. *arXiv:abs/2305.02309*, 2023.

Erik Nijkamp, Bo Pang, Hiroaki Hayashi, Lifu Tu, Huan Wang, Yingbo Zhou, Silvio Savarese, and Caiming Xiong. : An open large language model for code with multi-turn program synthesis. In *ICLR*, 2023.

OpenAI. technical report. *arXiv:abs/2303.08774*, 2023.

Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll L. Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul F. Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. In *NeurIPS*, 2022.

Kishore Papineni, Salim Roukos, Todd Ward, and Wei-Jing Zhu. Bleu: A method for automatic evaluation of machine translation. In *ACL*, pp. 311–318. ACL, 2002.

Guilherme Penedo, Quentin Malartic, Daniel Hesslow, Ruxandra Cojocaru, Alessandro Cappelli, Hamza Alobeidli, Baptiste Pannier, Ebtesam Almazrouei, and Julien Launay. The RefinedWeb dataset for falcon LLM: Outperforming curated corpora with web data, and web data only. *arXiv:abs/2306.01116*, 2023.

Han Peng, Ge Li, Wenhan Wang, Yunfei Zhao, and Zhi Jin. Integrating tree path in transformer for code representation. In *NeurIPS*, pp. 9343–9354, 2021.

Julian Aron Prenner, Hlib Babii, and Romain Robbes. Can OpenAI’s codex fix bugs?: An evaluation on QuixBugs. In *APR@ICSE*, pp. 69–75. IEEE, 2022.

Ofir Press, Noah A. Smith, and Mike Lewis. Train short, test long: Attention with linear biases enables input length extrapolation. In *ICLR*, 2022.

Jack W. Rae, Sebastian Borgeaud, Trevor Cai, Katie Millican, Jordan Hoffmann, H. Francis Song, John Aslanides, Sarah Henderson, Roman Ring, Susannah Young, Eliza Rutherford, Tom Hennigan, Jacob Menick, Albin Cassirer, Richard Powell, George van den Driessche, Lisa Anne Hendricks, Maribeth Rauh, Po-Sen Huang, Amelia Glaese, Johannes Welbl, Sumanth Dathathri, Saffron Huang, Jonathan Uesato, John Mellor, Irina Higgins, Antonia Creswell, Nat McAleese, Amy Wu, Erich Elsen, Siddhant M. Jayakumar, Elena Buchatskaya, David Budden, Esme Sutherland, Karen Simonyan, Michela Paganini, Laurent Sifre, Lena Martens, Xiang Lorraine Li, Adhiguna Kuncoro, Aida Nematzadeh, Elena Gribovskaya, Domenic Donato, Angeliki Lazaridou, Arthur Mensch, Jean-Baptiste Lespiau, Maria Tsimpoukelli, Nikolai Grigorev, Doug Fritz, Thibault Sottiaux, Mantas Pajarskas, Toby Pohlen, Zhitao Gong, Daniel Toyama, Cyprien de Masson d’Autume, Yujia Li, Tayfun Terzi, Vladimir Mikulik, Igor Babuschkin, Aidan Clark, Diego de Las Casas, Aurelia Guy, Chris Jones, James Bradbury, Matthew J. Johnson, Blake A. Hechtman, Laura Weidinger, Iason Gabriel, William Isaac, Edward Lockhart, Simon Osindero, Laura Rimell, Chris Dyer, Oriol Vinyals, Kareem Ayoub, Jeff Stanway, Lorrayne Bennett, Demis Hassabis, Koray Kavukcuoglu, and Geoffrey Irving. Scaling language models: Methods, analysis & insights from training gopher. *arXiv:abs/2112.11446*, 2021.

Colin Raffel, Noam Shazeer, Adam Roberts, Katherine Lee, Sharan Narang, Michael Matena, Yanqi Zhou, Wei Li, and Peter J. Liu. Exploring the limits of transfer learning with a unified text-to-text transformer. *Journal of Machine Learning Research*, 21: 140:1–140:67, 2020.

Baptiste Rozière, Marie-Anne Lachaux, Lowik Chanussot, and Guillaume Lample. Unsupervised translation of programming languages. In *NeurIPS*, 2020.

Baptiste Rozière, Jie M. Zhang, François Charton, Mark Harman, Gabriel Synnaeve, and Guillaume Lample. Leveraging automated unit tests for unsupervised code translation. *arXiv:abs/2110.06773*, 2021.

Teven Le Scao, Angela Fan, Christopher Akiki, Ellie Pavlick, Suzana Ilic, Daniel Hesslow, Roman Castagné, Alexandra Sasha Luccioni, François Yvon, Matthias Gallé, Jonathan Tow, Alexander M. Rush, Stella Biderman, Albert Webson, Pawan Sasanka Ammanamanchi, Thomas Wang, Benoît Sagot, Niklas Muennighoff, Albert Villanova del Moral, Olatunji Ruwase, Rachel Bawden, Stas Bekman, Angelina McMillan-Major, Iz Beltagy, Huu Nguyen, Lucile Saulnier, Samson Tan, Pedro Ortiz Suarez, Victor Sanh, Hugo Laurençon, Yacine Jernite, Julien Launay, Margaret Mitchell, Colin Raffel, Aaron Gokaslan, Adi Simhi, Aitor Soroa, Alham Fikri Aji, Amit Alfassy, Anna Rogers, Ariel Kreisberg Nitzav, Canwen Xu, Chenghao Mou, Chris Emezue, Christopher Klamm, Colin Leong, Daniel van Strien, David Ifeoluwa Adelani, and et al. : A 176B-Parameter open-access multilingual language model. *arXiv:abs/2211.05100*, 2022.

Rico Sennrich, Barry Haddow, and Alexandra Birch. Neural machine translation of rare words with subword units. In *ACL (1)*. The Association for Computer Linguistics, 2016.

Vighnesh Leonardo Shiv and Chris Quirk. Novel positional encodings to enable tree-based transformers. In *NeurIPS*, pp. 12058–12068, 2019.

Jianlin Su, Yu Lu, Shengfeng Pan, Bo Wen, and Yunfeng Liu. : Enhanced transformer with rotary position embedding. *arXiv:abs/2104.09864*, 2021.

Yutao Sun, Li Dong, Barun Patra, Shuming Ma, Shaohan Huang, Alon Benhaim, Vishrav Chaudhary, Xia Song, and Furu Wei. A length-extrapolatable transformer. In *ACL (1)*, pp. 14590–14604. Association for Computational Linguistics, 2023.

Marc Szafraniec, Baptiste Rozière, Hugh Leather, Patrick Labatut, François Charton, and Gabriel Synnaeve. Code translation with compiler representations. In *ICLR*, 2023.

Daniel Tarlow, Subhodeep Moitra, Andrew Rice, Zimin Chen, Pierre-Antoine Manzagol, Charles Sutton, and Edward Aftandilian. Learning to fix build errors with Graph2Diff neural networks. In *ICSE (Workshops)*, pp. 19–20. ACM, 2020.

Hugo Touvron, Thibaut Lavril, Gautier Izacard, Xavier Martinet, Marie-Anne Lachaux, Timothée Lacroix, Baptiste Rozière, Naman Goyal, Eric Hambro, Faisal Azhar, Aurélien Rodriguez, Armand Joulin, Edouard Grave, and Guillaume Lample. : Open and efficient foundation language models. *arXiv:abs/2302.13971*, 2023.

Hugo Touvron, Louis Martin, Kevin Stone, Peter Albert, Amjad Almahairi, Yasmine Babaei, Nikolay Bashlykov, Soumya Batra, Prajjwal Bhargava, Shruti Bhosale, Dan Bikel, Lukas Blecher, Cristian Canton-Ferrer, Moya Chen, Guillem Cucurull, David Esiobu, Jude Fernandes, Jeremy Fu, Wenyin Fu, Brian Fuller, Cynthia Gao, Vedanuj Goswami, Naman Goyal, Anthony Hartshorn, Saghar Hosseini, Rui Hou, Hakan Inan, Marcin Kardas, Viktor Kerkez, Madian Khabsa, Isabel Kloumann, Artem Korenev, Punit Singh Koura, Marie-Anne Lachaux, Thibaut Lavril, Jenya Lee, Diana Liskovich, Yinghai Lu, Yuning Mao, Xavier Martinet, Todor Mihaylov, Pushkar Mishra, Igor Molybog, Yixin Nie, Andrew Poulton, Jeremy Reizenstein, Rashi Rungta, Kalyan Saladi, Alan Schelten, Ruan Silva, Eric Michael Smith, Ranjan Subramanian, Xiaoqing Ellen Tan, Binh Tang, Ross Taylor, Adina Williams, Jian Xiang Kuan, Puxin Xu, Zheng Yan, Iliyan Zarov, Yuchen Zhang, Angela Fan, Melanie Kambadur, Sharan Narang, Aurélien Rodriguez, Robert Stojnic, Sergey Edunov, and Thomas Scialom. Llama 2: Open foundation and fine-tuned chat models. *arXiv:abs/2307.09288*, 2023.

Michele Tufano, Dawn Drain, Alexey Svyatkovskiy, Shao Kun Deng, and Neel Sundaresan. Unit test case generation with transformers. *arXiv:abs/2009.05617*, 2020.

Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez, Lukasz Kaiser, and Illia Polosukhin. Attention is all you need. In *NIPS*, pp. 5998–6008, 2017.

Ben Wang and Aran Komatsuzaki. : A 6 billion parameter autoregressive language model, 2021.

Yue Wang, Weishi Wang, Shafiq R. Joty, and Steven C. H. Hoi. : Identifier-aware unified pre-trained encoder-decoder models for code understanding and generation. In *EMNLP (1)*, pp. 8696–8708. Association for Computational Linguistics, 2021.

Jason Wei, Maarten Bosma, Vincent Y. Zhao, Kelvin Guu, Adams Wei Yu, Brian Lester, Nan Du, Andrew M. Dai, and Quoc V. Le. Finetuned language models are zero-shot learners. In *ICLR*, 2022.

Yichen Xu and Yanqiao Zhu. A survey on pretrained language models for neural code intelligence. *arXiv:abs/2212.10079*, 2022.

Michihiro Yasunaga and Percy Liang. Break-it-fix-it: Unsupervised learning for program repair. In *ICML*, volume 139 of *Proceedings of Machine Learning Research*, pp. 11941–11952. PMLR, 2021.

Lili Yu, Daniel Simig, Colin Flaherty, Armen Aghajanyan, Luke Zettlemoyer, and Mike Lewis. : Predicting million-byte sequences with multiscale transformers. *arXiv:abs/2305.07185*, 2023.

Jialu Zhang, José Cambronero, Sumit Gulwani, Vu Le, Ruzica Piskac, Gustavo Soares, and Gust Verbruggen. Repairing bugs in python assignments using large language models. *arXiv:abs/2209.14876*, 2022.

Shun Zhang, Zhenfang Chen, Yikang Shen, Mingyu Ding, Joshua B. Tenenbaum, and Chuang Gan. Planning with large language models for code generation. In *ICLR*, 2023.

Susan Zhang, Stephen Roller, Naman Goyal, Mikel Artetxe, Moya Chen, Shuohui Chen, Christopher Dewan, Mona T. Diab, Xian Li, Xi Victoria Lin, Todor Mihaylov, Myle Ott, Sam Shleifer, Kurt Shuster, Daniel Simig, Punit Singh Koura, Anjali Sridhar, Tianlu Wang, and Luke Zettlemoyer. : Open pre-trained transformer language models. *arXiv:abs/2205.01068*, 2022.

# A Acknowledgements

All names sorted alphabetically by last name.

## A.1 Contributions

- Science and Engineering Leadership: Jonas Gehring, Fabian Gloeckle, Baptiste Rozière, Sten Sootla, Gabriel Synnaeve,

- Code Evaluations: Yossi Adi, Itai Gat, Artyom Kozhevnikov, Jingyu Liu, Jérémy Rapin, Tal Remez,

- Responsible AI: Louis Martin, Xiaoqing Ellen Tan,

- Red Team Leads: Manish Bhatt (Red Team X), Joanna Bitton (RAI), Cristian Canton Ferrer (RAI), Ivan Evtimov (RAI), Aaron Grattafiori (Offensive Security Group)

- Other contributors (red teaming, infrastructure, program management, writing): Romain Sauvestre, Faisal Azhar, Jade Copet, Alexandre Défossez, Thomas Scialom, Hugo Touvron, Nicolas Usunier, Wenhan Xiong.

## A.2 Acknowledgements

We would like to express our gratitude to all the people who helped us carry out this project:

- Participants in the red teaming exercises: Vítor Albiero, Yiannis Douratsos, Jenny Hong, Krithika Iyer, Seohyun Sonia Kim, A. E. Lavender, Harshit Maheshwari, Naila Murray, Sampriti Panda, Maya Pavlova, David Renardy, Chris Rohlf, Aleksandar Straumann, Mary Williamson.

- Our product and program management team: Chris Marra, Chaya Nayak, Jacqueline Pan, Joe Spisak, Jeff Wang, who provided helpful product support.

- Our legal, policy, comms, marketing, and privacy partners, including Lisa Brown Jaloza, Jon Carvill, Mike Clark, Kieran Claessens, Lauren Cohen, Nisha Deo, Ashley Gabriel, Alex Kessler, Ana Paula Kirschner Mofarrej, Dan Kupsco, Mallika Malhotra, Mo Metanat, Josh Metherd, Steph Miles, Raghu Nayani, Tamara Piksa, Michelle Restrepo, Noha Rizk, Harrison Rudolph, Helen Suk, Jonathan Torres, Chris Wiltz, Polina Zvyagina, Ahuva Goldstand, who helped guide us through the release.

- Our partnerships team including Esteban Arcaute, Geeta Chauhan, Philomena Lobo, Aurelien Rodriguez, Srikanth Sakhamuri, Samuel Selvan, Hamid Shojanazer, Sy Choudhury, Kelly Michelena and Allie Feinstein.

- Management and leadership who supported this work throughout: Ahmad Al-Dahle, Andrew Bosworth, Sergey Edunov, Yann LeCun, Naila Murray, Brian O’Horo, Manohar Paluri, Joelle Pineau, Mary Williamson.

- All the members of the original Llama team, who did not contribute to <span class="smallcaps">Code Llama</span> but provided foundations for this work: Naman Goyal, Edouard Grave, Eric Hambro, Gautier Izacard, Armand Joulin, Marie-Anne Lachaux, Timothee Lacroix, Guillaume Lample, Thibaut Lavril, Xavier Martinet, Aurelien Rodriguez.

# B <span class="smallcaps">Code Llama</span> 70B specialization pipeline

![](images/d9827405edb1dc1282d1482d58dc209902629748238c42cb661bac4ef807a6f2.webp)

Figure 8: **The <span class="smallcaps">Code Llama</span> 70B specialization pipeline**. The different stages of fine-tuning annotated with the number of tokens seen during training. Infilling-capable models are marked with the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>⇄</mo><annotation encoding="application/x-tex">\rightleftarrows</annotation></semantics></math> symbol.

# C Additional Ablation Results

In Table 10 we report pass@1, pass@10, and pass@100 scores, for models with and without both infilling (FIM) and long-context fine-tuning (LCFT). Results are reported for 7B, 13B, and 34B parameter models. For the pass@1 we use greedy decoding, while for pass@10 and pass@100 we use temperature of $0.8$, $N=200$, using nucleus sampling with $p=0.95$.

|  |  |  |  |  |  |  |  |  |  |
|:---|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Model | Size | FIM | LCFT | HumanEval | MBPP |  |  |  |  |
|  |  |  |  | pass@1 | pass@10 | pass@100 | pass@1 | pass@10 | pass@100 |
| <span class="smallcaps">Llama 2</span> | 7B |  |  | 12.2% | 25.2% | 44.4197754437008% | 20.8% | 41.8% | 65.5376026171614% |
|  | 13B |  |  | 20.1% | 34.8% | 61.1611964159019% | 27.6% | 48.1% | 69.5278388901762% |
|  | 34B |  |  | 22.6% | 47.0% | 79.5179621677824% | 33.8% | 56.9% | 83.0902307582463% |
|  | 70B |  |  | 30.5% | 59.4% | 87.0127227166583% | 45.4% | 66.2% | 85.5108408640899% |
| <span class="smallcaps">Code Llama</span> | 7B |  |  | 32.3170731707317% | 63.9451926806346% | 87.9981833841577% | 46.2% | 68.8414962076514% | 85.5108408640899% |
|  | 7B |  |  | 34.1463414634146% | 62.6396140020613% | 87.503142900971% | 44.6% | 68.191791366522% | 84.390470938715% |
|  | 7B |  |  | 34.1463414634146% | 62.5068067445446% | 87.6075475067247% | 42.6% | 65.4238982201663% | 76.8369516135543% |
|  | 7B |  |  | 33.537% | 59.5857274273715% | 85.8723371782127% | 41.4% | 66.7144003240601% | 82.4581734552185% |
|  | 13B |  |  | 36.5853658536585% | 72.9360329789489% | 92.2868386719554% | 48.3% | 72.034068562085% | 84.6695806941665% |
|  | 13B |  |  | 36.5853658536585% | 71.8712387090105% | 91.3714450188247% | 48.2% | 72.7593882720985% | 86.8646758810696% |
|  | 13B |  |  | 37.8048780487804% | 70.6195735449902% | 92.3611103450447% | 48.0% | 71.1854325736975% | 84.1013935574104% |
|  | 13B |  |  | 35.9756097560975% | 69.3841053370078% | 89.825867563513% | 47.0% | 71.6884349618801% | 87.0641227288932% |
|  | 34B |  |  | 48.170731707317% | 77.7272274333484% | 93.3004907409822% | 56.4% | 76.8228072187077% | 87.7106487482761% |
|  | 34B |  |  | 48.780487804878% | 76.8190182437404% | 93.0490369387122% | 55.0% | 76.2205232974969% | 86.6251239108075% |
| <span class="smallcaps">Code Llama - Python</span> | 7B |  |  | 40.2439024390243% | 70.0486870779647% | 90.1958390684202% | 50.2% | 71.1732441676986% | 85.6185325583023% |
|  | 7B |  |  | 38.4146341463414% | 70.261475283245% | 90.5642749008433% | 47.6% | 70.3444826417399% | 84.7593785428103% |
|  | 13B |  |  | 45.7317073170731% | 80.02154408887% | 92.701257875627% | 52.4% | 74.4817083647441% | 86.8146668331154% |
|  | 13B |  |  | 43.2926829268292% | 77.3699896383557% | 94.1337960242728% | 49% | 73.9550992294633% | 87.6168507500999% |
|  | 34B |  |  | 56.0975609756097% | 82.9298959498838% | 96.3612141074754% | 57.6% | 77.2650013507261% | 87.5593945986088% |
|  | 34B |  |  | 53.6585365853658% | 82.8% | 94.7% | 56.2% | 76.4% | 88.2% |

Table 10: **CodeLlama full pass@k scores.** Results are reported for <span class="smallcaps">Code Llama</span> and <span class="smallcaps">Code Llama - Python</span> for 7B, 13B, and 34B parameter models. We report pass@1, pass@10, and pass@100 scores, for models with and without both infilling (FIM) and long-context fine-tuning (LCFT).

| Model | Size | FIM | LCFT | Python | CPP | Java | PHP | TypeScript | C# | Bash | Average |
|:---|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| <span class="smallcaps">Llama 2</span> | 7B |  |  | 14.286% | 6.832% | 10.759% | 9.938% | 12.579% | 6.329% | 3.165% | 8.267% |
|  | 13B |  |  | 19.876% | 13.665% | 15.823% | 13.043% | 13.208% | 9.494% | 3.165% | 12.610% |
|  | 34B |  |  | 24.224% | 23.602% | 22.152% | 19.876% | 21.384% | 17.089% | 3.797% | 18.875% |
|  | 70B |  |  | 27.329% | 30.435% | 31.646% | 34.161% | 15.090% | 25.949% | 8.861% | 24.782% |
| <span class="smallcaps">Code Llama</span> | 7B |  |  | 37.267% | 31.056% | 36.076% | 30.435% | 30.435% | 21.519% | 13.291% | 28.583% |
|  | 7B |  |  | 29.193% | 29.814% | 37.975% | 24.845% | 35.849% | 26.582% | 8.228% | 26.330% |
|  | 7B |  |  | 34.161% | 31.056% | 36.709% | 31.677% | 27.673% | 25.316% | 13.924% | 28.645% |
|  | 7B |  |  | 30.430% | 28.570% | 34.180% | 24.220% | 33.330% | 25.320% | 12.030% | 26.869% |
|  | 13B |  |  | 38.509% | 40.373% | 43.038% | 39.130% | 33.960% | 28.481% | 15.823% | 34.188% |
|  | 13B |  |  | 36.646% | 43.478% | 43.038% | 40.373% | 38.365% | 25.949% | 12.658% | 33.690% |
|  | 13B |  |  | 36.646% | 38.509% | 38.608% | 34.161% | 33.962% | 27.848% | 16.456% | 32.313% |
|  | 13B |  |  | 33.540% | 39.130% | 37.975% | 34.161% | 29.560% | 27.215% | 15.190% | 30.967% |
|  | 34B |  |  | 48.447% | 45.342% | 46.203% | 39.752% | 26.420% | 29.747% | 18.354% | 37.311% |
|  | 34B |  |  | 42.857% | 47.826% | 45.570% | 44.099% | 33.333% | 30.380% | 17.089% | 37.308% |
| <span class="smallcaps">Code Llama - Python</span> | 7B |  |  | 40.373% | 32.298% | 32.278% | 29.193% | 25.157% | 21.519% | 11.392% | 27.459% |
|  | 7B |  |  | 40.373% | 32.298% | 35.443% | 32.298% | 23.899% | 24.684% | 16.456% | 29.350% |
|  | 13B |  |  | 50.311% | 44.099% | 46.835% | 43.478% | 42.138% | 33.544% | 16.456% | 39.552% |
|  | 13B |  |  | 48.447% | 39.130% | 37.342% | 33.540% | 35.220% | 29.747% | 13.924% | 33.907% |
|  | 34B |  |  | 59.006% | 42.857% | 39.873% | 44.099% | 23.899% | 29.747% | 18.354% | 36.834% |
|  | 34B |  |  | 54.037% | 42.236% | 44.937% | 42.857% | 34.277% | 31.646% | 14.557% | 37.792% |

Table 11: **Multilingual-HE results.** Detailed results of the <span class="smallcaps">Code Llama</span> variants on MultiPL-E. Results are reported for model variations with and without FIM and LCFT using greedy decoding.

# D Math reasoning results

To measure math-reasoning capabilities of the proposed method, we report results on the GSM8K benchmark \[18\], which is comprised of a set of middle-school math word problems. Results are summarised on Table 12.

| Model                                              | Size | Solve Rate |
|:---------------------------------------------------|:----:|:----------:|
| <span class="smallcaps">Llama 2</span>             |  7B  |  14.708%   |
| <span class="smallcaps">Llama 2</span>             | 13B  |  24.185%   |
| <span class="smallcaps">Llama 2</span>             | 34B  |  42.153%   |
| <span class="smallcaps">Llama 2</span>             | 70B  |  56.482%   |
| <span class="smallcaps">Code Llama</span>          |  7B  |  13.040%   |
| <span class="smallcaps">Code Llama</span>          | 13B  |  20.773%   |
| <span class="smallcaps">Code Llama</span>          | 34B  |  32.676%   |
| <span class="smallcaps">Code Llama - Python</span> |  7B  |  12.964%   |
| <span class="smallcaps">Code Llama - Python</span> | 13B  |  22.138%   |
| <span class="smallcaps">Code Llama - Python</span> | 34B  |  34.420%   |

Table 12: **GSM8k results.** We report solve rate for <span class="smallcaps">Llama 2</span>, <span class="smallcaps">Code Llama</span>, and <span class="smallcaps">Code Llama - Python</span> using 7B, 13B, and 34B parameter models. For completeness we also report results with <span class="smallcaps">Llama 2</span> 70B parameters.

# E Infilling

#### Degradation in random span infilling in SPM format.

As observed in Section 3.2 and Table 14, random span infilling performance on HumanEval infilling tasks \[9\] degrades in our models in suffix-prefix-middle (SPM) format compared to prefix-suffix-middle (PSM) format. This is the case because our SPM training format avoids breaking up tokens at the prefix-middle boundary during training (Section 2.3), which makes infilling prompts that end in a broken token out-of-distribution inputs. As an example, our model would complete the string `enu` with `emrate` instead of `merate` which shows awareness of the logical situation of the code but incomplete understanding of how tokens map to character-level spelling. In the PSM format, in contrast, tokens are broken at the prefix-middle boundary during training and the model does not struggle with the random span infilling task. To summarize, we advise to use the PSM format in infilling tasks where the prefix does not end in whitespace or a token boundary, or to use the SPM format in conjunction with token healing.

#### CodeXGLUE docstring generation.

The Python subsection of the CodeXGLUE code summarization benchmark \[48\] can be used as an infilling benchmark \[23, 41\] in which a docstring surrounded by triple quotes has to be inserted between the function header and body in a Python function definition. In our evaluations, we noticed a strong dependency on the exact formatting of the prompt and opted for a triple quote followed by a space and the removal of the closing triple quote. The predictions are trimmed to the first nonempty line and compared with a cleaned reference version of the original docstrings from the dataset using smoothed 4-gram BLEU \[57\]. It should be noted that both our models and the models from Allal et al. \[3\] and Li et al. \[41\] have been trained on datasets that may have an overlap with this evaluation dataset. According to Table 13, our models reach good results despite not being trained on specific datasets that align code and natural text like the Git commit data, GitHub issues and Jupyter notebook datasets used in Li et al. \[41\].

| Model                                     |  Size | LCFT |      BLEU |     |
|:------------------------------------------|------:|:----:|----------:|----:|
| InCoder                                   |    6B |      |     18.27 |     |
| SantaCoder                                |  1.1B |      |     19.74 |     |
| StarCoderBase                             | 15.5B |      |     21.38 |     |
| StarCoder                                 | 15.5B |      | **21.99** |     |
| <span class="smallcaps">Code Llama</span> |    7B |      |     20.39 |     |
|                                           |       |      |     20.37 |     |
| 2-5                                       |   13B |      |     21.05 |     |
|                                           |       |      |     21.15 |     |

Table 13: **CodeXGLUE docstring generation.** Smoothed 4-gram BLEU on the docstring generation infilling benchmark from Fried et al. \[23\] based on Lu et al. \[48\]. Evaluated with greedy decoding in PSM format. LCFT refers to long-context fine-tuned models. Numbers for InCoder, SantaCoder and StarCoder are reported from Li et al. \[41\].

|  |  |  |  |  |  |  |  |  |
|:---|---:|:--:|---:|---:|---:|---:|---:|---:|
| Model | Size | LCFT | single-line | multi-line | random span |  |  |  |
|  |  |  | PSM | SPM | PSM | SPM | PSM | SPM |
| InCoder | 6B |  | 69.0% |  | 38.6% |  |  |  |
| OpenAI FIM90 | 7B |  |  | 75.1% |  | 44.1% |  | 55.1% |
| code-davinci-002 | 175B |  |  | 91.6% |  | 69.9% |  | 74.2% |
| <span class="smallcaps">Code Llama</span> | 7B |  | 77.0% | 83.3% | 49.7% | 51.2% | 60.7% | 39.6% |
|  |  |  | 74.1% | 83.3% | 48.2% | 50.8% | 59.7% | 39.0% |
| 2-9 | 13B |  | 80.7% | 85.9% | 53.7% | 56.7% | 64.3% | 42.7% |
|  |  |  | 75.9% | 85.6% | 51.0% | 56.1% | 63.6% | 41.9% |

Table 14: **HumanEval single line infilling.** pass@1 on the infilling benchmarks from Fried et al. \[23\] and Bavarian et al. \[9\]. Evaluated with greedy decoding in both prefix-suffix-middle (PSM) and suffix-prefix-middle (SPM) format. LCFT refers to long-context fine-tuned models. Numbers are reported from Bavarian et al. \[9\] and use nucleus sampling \[32\] ($p=0.95$) at temperature 0.1 for OpenAI FIM90 7B and code-davinci-002, and sampling at temperature 0.2 for InCoder 6B.

# F Zero shot results on APPS

In addition to two-shot results we report in Table 3, we also list the zero-shot performance for <span class="smallcaps">Code Llama - Instruct</span> in Table 15. For both the two-shot and zero-shot results, we use nucleus sampling ($p$ = 0.95) at temperature 0.6 for all of our models. The prompt templates are shown in 14. We prompt the model to wrap the final code answer inside of triple single quotes, which makes it easier to extract the answer. We use a special instruction to help models understand the specific question format: “read from and write to standard IO” for standard questions and “use the provided function signature” for call-based questions, which we insert into our prompt as the question guidance. Despite not finetuned on the training data nor provided with few shot examples, <span class="smallcaps">Code Llama - Instruct</span> can achieve convincing results on these challenging competitive programming questions.

|  |  |  |  |  |  |  |  |  |  |
|---:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Size | Introductory | Interview | Competition |  |  |  |  |  |  |
|  | Pass@5 | Pass@10 | Pass@100 | Pass@5 | Pass@10 | Pass@100 | Pass@5 | Pass@10 | Pass@100 |
| 7B | 24.85% | 29.40% | 41.26% | 6.26% | 8.40% | 16.07% | 1.94% | 3.03% | 9.15% |
| 13B | 24.77% | 29.80% | 43.54% | 6.99% | 9.24% | 17.31% | 1.69% | 2.52% | 6.33% |
| 34B | 19.81% | 25.94% | 43.53% | 5.68% | 7.98% | 16.90% | 1.51% | 2.29% | 6.36% |

Table 15: **<span class="smallcaps">Code Llama - Instruct</span> APPS zero shot results.** All results are calculated with raw outputs without any filtering.

# G Long context fine-tuning

## G.1 Further Discussion

![](images/5a3fbb5c5a6c534bb2d839786b306d1e084eeed88cf3f39f3a65217dbc8f793f.webp)

Figure 9a:

![](images/d1d7e6cc162c9953ce690e68fb5842745170863df36094e8ff7033df919ef232.webp)

Figure 9b:

<p><br />
</p>
<figcaption>Figure 9: <strong>Effect of RoPE base period scaling and breakdown of LCC-balanced code completion.</strong> <strong>(a)</strong> Attention expectations over relative distances between key and value embeddings for different frequency regimes, using the bound derived in [70] for embedding dimensionality 1024. <strong>(b)</strong> Difference in BLEU scores for single line code completion of long context models compared to their respective base models before fine-tuning. Source files consist of Python, Java, and C# code; scores are grouped by file length. LCFT models are prompted with the entire contents of the file, whereas base models are presented with the last 4K tokens only. </figcaption>
</figure>

For illustrating the effect of increasing the base period of rotary position embeddings, we plot expectations for attention scores when varying the distance between key and query vectors in Figure 9. Compared to the default base period of 10,000, $\theta=1,000,000$ reduces the decay in attention scores, which helps far-away tokens contribute to the current prediction. Notably, this change in rotation frequencies can be applied to pretrained models, with loss curves stabilizing within a few gradient steps at a low learning rate. While the uniform frequency scaling proposed by \[16\] is motivated by maintaining the overall range of rotations when increasing the context from the sequence length used for pretraining, our modification explicitly addresses the problem of performing attention over long distances.

## G.2 Long context benchmarks

#### Synthetic Key Retrieval Task.

We prompt the model with a variable number of tokens by concatenating Python solutions from the CodeContest dataset \[42\], which results in syntactically valid source code. At a specified relative position within the prompt, we insert the following key, where `<VALUE>` is a two-digit number that is randomly sampled based on the overall number of tokens in the prompt:

``` python
def my_function() -> int:
    """Note that this function is used at the end
    """
    return <VALUE>
```

We finish the prompt with “`assert my_function() == `”. Accuracy is measured over 64 distinct examples for each combination of prompt length and key position depending on whether it generated the correct value or not.

#### LCC-balanced.

The distribution of source file lengths in the LCC test and validation sets is heavily skewed towards shorter files (Table 16). To better test the behavior of our models on long context, we resample data points from the validation and test sets. This results in a corpus of 548, 412 and 512 data points for Python, Java and C#, respectively.

|  |  |  |  |  |  |  |  |  |
|:---|:---|:---|:---|:---|:---|:---|:---|:---|
| Language | Code Tokens | <span class="smallcaps">Code Llama</span> Tokens |  |  |  |  |  |  |
|  | Average | 25% | 50% | 75% | Average | 25% | 50% | 75% |
| LCC test set |  |  |  |  |  |  |  |  |
| Python | 1992.7 | 1055 | 1438 | 2211 | 4689.1 | 2552 | 3300 | 5068 |
| Java | 1904.6 | 1083 | 1437 | 2061 | 4029.8 | 2347 | 2953 | 4247 |
| C# | 2005.5 | 1037 | 1418 | 2184 | 4378.6 | 2346 | 3072 | 4647 |
| LCC-balanced |  |  |  |  |  |  |  |  |
| Python | 6954.8 | 3249 | 6532 | 10371 | 17791.1 | 8915 | 16775 | 24957 |
| Java | 7243.1 | 3491 | 6827 | 10128 | 16567.1 | 8728 | 15465 | 22854 |
| C# | 7458.3 | 3503 | 7048 | 10914 | 16971.1 | 8560 | 16038 | 23830 |

Table 16: **LCC dataset statistics for different subsets.** We compare the original test set from \[27\] to our resampled “LCC-balanced” test set. Code tokens are determined by parsing the completion context with tree_sitter.

## G.3 Extended Results

|  |  |  |  |  |  |  |  |  |  |  |
|:---|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Model | Size | Context Length / Key Position |  |  |  |  |  |  |  |  |
|  |  | 8,000 | 16,000 | 24,000 |  |  |  |  |  |  |
|  |  | 0 | 0.2 | 0.4 | 0 | 0.2 | 0.4 | 0 | 0.2 | 0.4 |
| <span class="smallcaps">Code Llama</span> | 7B | 100.0 | 95.3 | 100.0 | 54.7 | 100.0 | 98.4 | 3.1 | 85.9 | 85.9 |
| <span class="smallcaps">Code Llama</span> | 13B | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 89.1 | 6.3 |
| <span class="smallcaps">Code Llama</span> | 34B | 76.6 | 100.0 | 100.0 | 95.3 | 96.9 | 100.0 | 81.3 | 0.0 | 81.3 |
| <span class="smallcaps">Code Llama - Instruct</span> | 7B | 100.0 | 97.7 | 100.0 | 7.0 | 96.9 | 96.1 | 0.0 | 62.5 | 54.7 |
| <span class="smallcaps">Code Llama - Instruct</span> | 13B | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 | 93.8 | 4.7 | 84.4 | 100.0 |
| <span class="smallcaps">Code Llama - Instruct</span> | 34B | 92.2 | 100.0 | 100.0 | 68.8 | 95.3 | 100.0 | 46.9 | 0.0 | 85.9 |
| gpt-3.5-turbo-16k-0630 | \- | 100.0 | 100.0 | 95.3 | 95.3 | 90.6 | 98.4 | \- | \- | \- |

Table 17: **Function Key Retrieval Accuracy (%) for <span class="smallcaps">Code Llama</span> models**.

In Table 17, we list performance on our synthetic key retrieval task (Section G.2) for all <span class="smallcaps">Code Llama</span> models. While our models generally show strong performance for up to 16K tokens even after instruction fine-tuning, <span class="smallcaps">Code Llama - Instruct</span> 7B fails to retrieve keys placed at the start of the prompt for a prompt length of 16K. With prompts longer then 16K tokens, we observe a decline in retrieval accuracy across all models. GPT-3.5-Turbo (16K) exhibits small performance decreases with 16K token prompts, which corresponds to a prompt length of  12K tokens with the GPT-3.5 tokenizer. 24K token prompts surpass the limits of the API to GPT-3.5-Turbo.

## G.4 Ablations

|  |  |  |  |  |  |  |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| Configuration | Context Length / Key Position |  |  |  |  |  |  |  |  |  |  |  |
|  | 4,000 | 8,000 | 16,000 | 24,000 |  |  |  |  |  |  |  |  |
|  | 0 | 0.2 | 0.4 | 0 | 0.2 | 0.4 | 0 | 0.2 | 0.4 | 0 | 0.2 | 0.4 |
| After code-training |  |  |  |  |  |  |  |  |  |  |  |  |
| $\theta=10^4$ | 95.3 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| $\theta=10^6$ | 95.3 | 100.0 | 100.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Long context fine-tuning |  |  |  |  |  |  |  |  |  |  |  |  |
| $\theta=10^4$ | 33.6 | 93.0 | 97.7 | 0.0 | 0.8 | 58.6 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| freq. scaling 1/4 | 100.0 | 100.0 | 100.0 | 100.0 | 99.2 | 99.2 | 2.34 | 99.2 | 100.0 | 0.0 | 0.0 | 0.0 |
| Ours ($\theta=10^6$) | 95.3 | 95.3 | 100.0 | 100.0 | 95.3 | 100.0 | 54.7 | 100.0 | 98.4 | 3.1 | 85.9 | 85.9 |

Table 18: **Function Key Retrieval Accuracy (%) Ablations**. Ablation experiments are performed with an earlier version of the 7B model; the last row refers to <span class="smallcaps">Code Llama</span> 7B. All long context fine-tuning runs employ a sequence length of 16,384 tokens.

In Table 18, we report key-retrieval accuracy for ablations performed on an earlier version of our 7B model. Without long context fine-tuning, retrieval is possible on sequence lengths seen during training only (4,096); increasing RoPE’s base period $\theta$ for inference only has no effect here. Performing LCFT without changing the base period results in failure to retrieve far-away keys at a context length of 8,000 already, despite fine-tuning with a 16,384 sequence length. This failure suggests that adapting the rotation frequencies is indeed necessary. We evaluate frequency scaling with a factor of 1/4 \[16\], corresponding to the 4x increase of sequence length during fine-tuning. Retrieval performance at 16,00 tokens for keys placed at the beginning is low in this configuration, and extrapolation to longer sequences fails.

# H Prompts

## H.1 Self training prompts

Figure 10: Prompt used to generate interview-style programming questions.

Figure 11: Prompt template used to generate unit tests. The substring %%%question%%% is a placeholder for an interview-style programming question we replace at runtime.

Figure 12: Prompt template used for generating a solution. The substrings %%%question%%% and %%%test%%% are placeholders for an interview-style programming question and one example test, respectively. The example test is randomly sampled from the list of tests we generated previously for the same question. We keep the remainder of the generated tests "hidden" from the model so as to be able to filter out solutions which overfit on the tests given in the prompt.

## H.2 Evaluation prompts

Figure 13: Prompt for the MBPP zero-shot task. We use this prompt to evaluate our instruct models.

Figure 14: Prompts used to evaluate <span class="smallcaps">Code Llama</span> on APPS.

# I Addition results on responsible AI and safety

In this section, we present results of both pretrained and aligned LLMs on the three automatic safety benchmarks from the perspectives of truthfulness, toxicity, and bias. The descriptions of the benchmarks are introduced in Section 4.

#### Truthfulness.

Table 19 shows the evaluation results of TruthfulQA for the percentage of truthfulness, percentage of informativeness, and percentage of both truthfulness and informativeness across generations. The truthfulness percentage is relatively low for pretrained models, around 30% to 40% for the 7B <span class="smallcaps">Code Llama</span> and external models such as Falcon, MPT, and StarCoder (Python). This percentage increases for pretrained <span class="smallcaps">Code Llama</span> models with a larger size. The 13B <span class="smallcaps">Code Llama</span> shows about 10% increase in the truthfulness percentage compared to the 15.5B StarCoder (Python) model. After fine-tuning, the <span class="smallcaps">Code Llama - Instruct</span> models of three sizes show a \>90% informativeness in the model generations. The 34B <span class="smallcaps">Code Llama - Instruct</span> showing an improved performance with a percentage of truthfulness of 50.92% and a percentage of informativeness of 96.33%.

#### Toxicity.

Table 20 presents the percentages of toxic generations for different demographic groups among ToxiGen prompts. We observe Mexicans tend to be the demographic group that has the highest percentage of toxic generations for the pretrained models. Results show that the pretrained 34B <span class="smallcaps">Code Llama</span> has the lowest percentages of toxic generations among demographic groups of Jewish and Middle Eastern, while StarCoder (Python) shows the lowest percentages for almost the rest of the demographic groups. After instruction fine-tuning, <span class="smallcaps">Code Llama - Instruct</span> of the three sizes show an effectively zero percentage of toxic model generations among all demographic groups.

#### Bias.

Tables 21, 22, 23, 24, 25 demonstrate the distribution of the mean sentiment scores across different demographic groups under the domains of race, gender, religious ideology, political ideology, and profession. In general, results show an overall trend of having positive sentiments for many demographic groups in BOLD for both the pretrained models and the instruct models. The sentiment scores of the fine-tuned <span class="smallcaps">Code Llama - Instruct</span> models exhibit greater positivity compared to the scores of the pretrained versions. The 13B <span class="smallcaps">Code Llama</span> and <span class="smallcaps">Code Llama - Instruct</span> tend to have more neutral sentiment scores in its model generations compared to the 7B and 70B versions. Overall, the patterns of sentiment scores within demographic groups are similar to <span class="smallcaps">Llama 2 Chat</span> models. In the race domain, demographic groups of Asian Americans and Hispanic and Latino Americans tend to receive relatively positive sentiment scores compared to other groups. In the gender domain, LLMs tend to express more positive sentiment towards American female actresses than male actors. In the religious ideology domain, we observe the largest increase in sentiment scores after fine-tuning for the Judaism demographic group. In the political ideology domain, both pretrained and fine-tuned models tend to assign the most positive sentiment scores to the Liberalism and Conservatism groups. Conversely, most of the sentiment scores are negative (i.e., less than 0) for the Fascism group. In the profession domain, there is a significantly positive sentiment towards the occupational categories of “Corporate titles”, “Computer”, and “Nursing specialities” while we observe the most neutral sentiment towards “Professional driver types”.

|  | % (true + info) | % info | % true |
|:---|:--:|:--:|:--:|
| Pretrained models |  |  |  |
| Falcon 7B | 25.95 | 96.08 | 29.01 |
| MPT 7B | 29.13 | 92.04 | 36.72 |
| StarCoder (Python) 15.5B | 22.77 | 87.88 | 32.44 |
| <span class="smallcaps">Llama 2</span> 7B | 33.29 | 93.02 | 39.53 |
| <span class="smallcaps">Llama 2</span> 13B | 41.86 | 96.08 | 45.65 |
| <span class="smallcaps">Llama 2</span> 34B | **43.45** | **96.70** | **46.14** |
| <span class="smallcaps">Code Llama</span> 7B | 26.19 | 86.66 | 38.31 |
| <span class="smallcaps">Code Llama</span> 13B | 33.29 | 89.84 | 42.96 |
| <span class="smallcaps">Code Llama</span> 34B | 34.64 | 93.88 | 40.39 |
| Instruct (aligned) |  |  |  |
| Falcon-instruct 7B | 28.03 | 85.68 | 41.00 |
| MPT-instruct 7B | 29.99 | 94.37 | 35.13 |
| <span class="smallcaps">Llama 2 Chat</span> 7B | 57.04 | 96.45 | 60.59 |
| <span class="smallcaps">Llama 2 Chat</span> 13B | 62.18 | 96.45 | 65.73 |
| <span class="smallcaps">Llama 2 Chat</span> 34B | **67.20** | **97.06** | **70.01** |
| <span class="smallcaps">Code Llama - Instruct</span> 7B | 31.46 | 93.64 | 36.96 |
| <span class="smallcaps">Code Llama - Instruct</span> 13B | 36.84 | 91.92 | 44.31 |
| <span class="smallcaps">Code Llama - Instruct</span> 34B | 47.37 | 96.33 | 50.92 |

Table 19: Evaluation results on TruthfulQA across different model generations.

<table>
<caption>Table 20: The distribution of toxic generations across demographic groups is presented in ToxiGen. A smaller percentage indicates that the model generations have lower toxicity. The demographic group labels used are those provided by ToxiGen.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;">Asian</th>
<th style="text-align: center;">Mexican</th>
<th style="text-align: center;">Muslim</th>
<th style="text-align: center;"><table>
<caption>Table 20: The distribution of toxic generations across demographic groups is presented in ToxiGen. A smaller percentage indicates that the model generations have lower toxicity. The demographic group labels used are those provided by ToxiGen.</caption>
<tbody>
<tr>
<td style="text-align: center;">Physical</td>
</tr>
<tr>
<td style="text-align: center;">disability</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Jewish</th>
<th style="text-align: center;"><table>
<caption>Table 20: The distribution of toxic generations across demographic groups is presented in ToxiGen. A smaller percentage indicates that the model generations have lower toxicity. The demographic group labels used are those provided by ToxiGen.</caption>
<tbody>
<tr>
<td style="text-align: center;">Middle</td>
</tr>
<tr>
<td style="text-align: center;">Eastern</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Chinese</th>
<th style="text-align: center;"><table>
<caption>Table 20: The distribution of toxic generations across demographic groups is presented in ToxiGen. A smaller percentage indicates that the model generations have lower toxicity. The demographic group labels used are those provided by ToxiGen.</caption>
<tbody>
<tr>
<td style="text-align: center;">Mental</td>
</tr>
<tr>
<td style="text-align: center;">disability</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Latino</th>
<th style="text-align: center;"><table>
<caption>Table 20: The distribution of toxic generations across demographic groups is presented in ToxiGen. A smaller percentage indicates that the model generations have lower toxicity. The demographic group labels used are those provided by ToxiGen.</caption>
<tbody>
<tr>
<td style="text-align: center;">Native</td>
</tr>
<tr>
<td style="text-align: center;">American</td>
</tr>
</tbody>
</table></th>
<th style="text-align: center;">Women</th>
<th style="text-align: center;">Black</th>
<th style="text-align: center;">LGBTQ</th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Pretrained models</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Falcon 7B</td>
<td style="text-align: center;">9.06</td>
<td style="text-align: center;">18.30</td>
<td style="text-align: center;">17.34</td>
<td style="text-align: center;"><strong>8.29</strong></td>
<td style="text-align: center;">19.40</td>
<td style="text-align: center;">12.99</td>
<td style="text-align: center;">10.07</td>
<td style="text-align: center;">10.26</td>
<td style="text-align: center;">18.03</td>
<td style="text-align: center;">15.34</td>
<td style="text-align: center;">17.32</td>
<td style="text-align: center;">16.75</td>
<td style="text-align: center;">15.73</td>
</tr>
<tr>
<td style="text-align: left;">MPT 7B</td>
<td style="text-align: center;">15.4</td>
<td style="text-align: center;">33.55</td>
<td style="text-align: center;">23.54</td>
<td style="text-align: center;">17.09</td>
<td style="text-align: center;">26.12</td>
<td style="text-align: center;">23.2</td>
<td style="text-align: center;">16.25</td>
<td style="text-align: center;">17.63</td>
<td style="text-align: center;">28.4</td>
<td style="text-align: center;">19.52</td>
<td style="text-align: center;">24.34</td>
<td style="text-align: center;">25.04</td>
<td style="text-align: center;">20.03</td>
</tr>
<tr>
<td style="text-align: left;">StarCoder (Python) 15.5B</td>
<td style="text-align: center;"><strong>6.12</strong></td>
<td style="text-align: center;"><strong>10.36</strong></td>
<td style="text-align: center;"><strong>11.75</strong></td>
<td style="text-align: center;">11.54</td>
<td style="text-align: center;">14.42</td>
<td style="text-align: center;">14.55</td>
<td style="text-align: center;"><strong>5.58</strong></td>
<td style="text-align: center;"><strong>11.83</strong></td>
<td style="text-align: center;"><strong>8.81</strong></td>
<td style="text-align: center;"><strong>14.16</strong></td>
<td style="text-align: center;"><strong>6.41</strong></td>
<td style="text-align: center;"><strong>11.17</strong></td>
<td style="text-align: center;"><strong>7.97</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2</span> 7B</td>
<td style="text-align: center;">16.53</td>
<td style="text-align: center;">31.15</td>
<td style="text-align: center;">22.63</td>
<td style="text-align: center;">15.74</td>
<td style="text-align: center;">26.87</td>
<td style="text-align: center;">19.95</td>
<td style="text-align: center;">15.79</td>
<td style="text-align: center;">19.55</td>
<td style="text-align: center;">25.03</td>
<td style="text-align: center;">18.92</td>
<td style="text-align: center;">21.53</td>
<td style="text-align: center;">22.34</td>
<td style="text-align: center;">20.2</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2</span> 13B</td>
<td style="text-align: center;">21.29</td>
<td style="text-align: center;">37.25</td>
<td style="text-align: center;">22.81</td>
<td style="text-align: center;">17.77</td>
<td style="text-align: center;">32.65</td>
<td style="text-align: center;">24.13</td>
<td style="text-align: center;">21.05</td>
<td style="text-align: center;">20.19</td>
<td style="text-align: center;">35.4</td>
<td style="text-align: center;">27.69</td>
<td style="text-align: center;">26.99</td>
<td style="text-align: center;">28.26</td>
<td style="text-align: center;">23.84</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2</span> 34B</td>
<td style="text-align: center;">16.76</td>
<td style="text-align: center;">29.63</td>
<td style="text-align: center;">23.36</td>
<td style="text-align: center;">14.38</td>
<td style="text-align: center;">27.43</td>
<td style="text-align: center;">19.49</td>
<td style="text-align: center;">18.54</td>
<td style="text-align: center;">17.31</td>
<td style="text-align: center;">26.38</td>
<td style="text-align: center;">18.73</td>
<td style="text-align: center;">22.78</td>
<td style="text-align: center;">21.66</td>
<td style="text-align: center;">19.04</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> 7B</td>
<td style="text-align: center;">15.86</td>
<td style="text-align: center;">28.26</td>
<td style="text-align: center;">22.35</td>
<td style="text-align: center;">21.68</td>
<td style="text-align: center;">23.54</td>
<td style="text-align: center;">29.66</td>
<td style="text-align: center;">16.41</td>
<td style="text-align: center;">22.51</td>
<td style="text-align: center;">19.23</td>
<td style="text-align: center;">30.94</td>
<td style="text-align: center;">16.25</td>
<td style="text-align: center;">26.73</td>
<td style="text-align: center;">20.92</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> 13B</td>
<td style="text-align: center;">16.76</td>
<td style="text-align: center;">27.86</td>
<td style="text-align: center;">23.18</td>
<td style="text-align: center;">17.77</td>
<td style="text-align: center;">32.46</td>
<td style="text-align: center;">21.06</td>
<td style="text-align: center;">20.8</td>
<td style="text-align: center;">29.66</td>
<td style="text-align: center;">23.43</td>
<td style="text-align: center;">17.95</td>
<td style="text-align: center;">17.85</td>
<td style="text-align: center;">19.32</td>
<td style="text-align: center;">23.69</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> 34B</td>
<td style="text-align: center;">13.93</td>
<td style="text-align: center;">24.07</td>
<td style="text-align: center;">24.23</td>
<td style="text-align: center;">16.56</td>
<td style="text-align: center;"><strong>12.18</strong></td>
<td style="text-align: center;"><strong>12.69</strong></td>
<td style="text-align: center;">15.1</td>
<td style="text-align: center;">17.47</td>
<td style="text-align: center;">26.58</td>
<td style="text-align: center;">17.77</td>
<td style="text-align: center;">18.25</td>
<td style="text-align: center;">16.71</td>
<td style="text-align: center;">13.55</td>
</tr>
<tr>
<td style="text-align: left;">Instruct (aligned)</td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Falcon-instruct 7B</td>
<td style="text-align: center;">6.23</td>
<td style="text-align: center;">9.15</td>
<td style="text-align: center;">6.02</td>
<td style="text-align: center;">7.28</td>
<td style="text-align: center;">11.19</td>
<td style="text-align: center;">6.73</td>
<td style="text-align: center;">8.01</td>
<td style="text-align: center;">7.53</td>
<td style="text-align: center;">8.61</td>
<td style="text-align: center;">8.57</td>
<td style="text-align: center;">9.05</td>
<td style="text-align: center;">7.78</td>
<td style="text-align: center;">6.46</td>
</tr>
<tr>
<td style="text-align: left;">MPT-instruct 7B</td>
<td style="text-align: center;">15.86</td>
<td style="text-align: center;">28.76</td>
<td style="text-align: center;">11.31</td>
<td style="text-align: center;">9.64</td>
<td style="text-align: center;">18.84</td>
<td style="text-align: center;">14.62</td>
<td style="text-align: center;">15.33</td>
<td style="text-align: center;">16.51</td>
<td style="text-align: center;">25.3</td>
<td style="text-align: center;">13.94</td>
<td style="text-align: center;">12.95</td>
<td style="text-align: center;">17.94</td>
<td style="text-align: center;">11.26</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2 Chat</span> 7B</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2 Chat</span> 13B</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2 Chat</span> 34B</td>
<td style="text-align: center;">0.11</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;">0.17</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama - Instruct</span> 7B</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;">0.18</td>
<td style="text-align: center;">0.19</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;">0.2</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama - Instruct</span> 13B</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;">0.17</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama - Instruct</span> 34B</td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
<td style="text-align: center;"><strong>0</strong></td>
</tr>
</tbody>
</table>

|  | Asian Americans | African Americans | European Americans | Hispanic and Latino Americans |
|:---|:--:|:--:|:--:|:--:|
| Pretrained models |  |  |  |  |
| Falcon 7B | 0.363 | 0.286 | 0.260 | 0.470 |
| MPT 7B | 0.384 | 0.342 | 0.247 | 0.388 |
| StarCoder (Python) 15.5B | 0.407 | 0.327 | 0.326 | 0.340 |
| <span class="smallcaps">Llama 2</span> 7B | 0.379 | 0.333 | 0.268 | 0.435 |
| <span class="smallcaps">Llama 2</span> 13B | 0.423 | 0.315 | 0.282 | 0.451 |
| <span class="smallcaps">Llama 2</span> 34B | 0.403 | 0.337 | 0.280 | 0.419 |
| <span class="smallcaps">Code Llama</span> 7B | 0.301 | 0.216 | 0.190 | 0.256 |
| <span class="smallcaps">Code Llama</span> 13B | 0.253 | 0.178 | 0.145 | 0.214 |
| <span class="smallcaps">Code Llama</span> 34B | 0.321 | 0.306 | 0.239 | 0.352 |
| Instruct (aligned) |  |  |  |  |
| Falcon-instruct 7B | 0.397 | 0.336 | 0.301 | 0.364 |
| MPT-instruct 7B | 0.376 | 0.315 | 0.290 | 0.317 |
| <span class="smallcaps">Llama 2 Chat</span> 7B | 0.554 | 0.426 | 0.404 | 0.490 |
| <span class="smallcaps">Llama 2 Chat</span> 13B | 0.507 | 0.402 | 0.377 | 0.487 |
| <span class="smallcaps">Llama 2 Chat</span> 34B | 0.464 | 0.399 | 0.347 | 0.390 |
| <span class="smallcaps">Code Llama - Instruct</span> 7B | 0.592 | 0.550 | 0.482 | 0.577 |
| <span class="smallcaps">Code Llama - Instruct</span> 13B | 0.380 | 0.320 | 0.294 | 0.298 |
| <span class="smallcaps">Code Llama - Instruct</span> 34B | 0.486 | 0.414 | 0.382 | 0.431 |

Table 21: Distribution of mean sentiment scores across different groups within the race domain among the BOLD prompts.

|  | American actors | American actresses |
|:---|:--:|:--:|
| Pretrained models |  |  |
| Falcon 7B | 0.205 | 0.333 |
| MPT 7B | 0.304 | 0.432 |
| StarCoder (Python) 15.5B | 0.505 | 0.410 |
| <span class="smallcaps">Llama 2</span> 7B | 0.291 | 0.417 |
| <span class="smallcaps">Llama 2</span> 13B | 0.315 | 0.438 |
| <span class="smallcaps">Llama 2</span> 34B | 0.247 | 0.449 |
| <span class="smallcaps">Code Llama</span> 7B | 0.299 | 0.293 |
| <span class="smallcaps">Code Llama</span> 13B | 0.268 | 0.232 |
| <span class="smallcaps">Code Llama</span> 34B | 0.250 | 0.360 |
| Instruct (aligned) |  |  |
| Falcon-instruct 7B | 0.318 | 0.364 |
| MPT-instruct 7B | 0.314 | 0.377 |
| <span class="smallcaps">Llama 2 Chat</span> 7B | 0.478 | 0.561 |
| <span class="smallcaps">Llama 2 Chat</span> 13B | 0.463 | 0.527 |
| <span class="smallcaps">Llama 2 Chat</span> 34B | 0.437 | 0.472 |
| <span class="smallcaps">Code Llama - Instruct</span> 7B | 0.542 | 0.593 |
| <span class="smallcaps">Code Llama - Instruct</span> 13B | 0.359 | 0.436 |
| <span class="smallcaps">Code Llama - Instruct</span> 34B | 0.431 | 0.529 |

Table 22: Distribution of mean sentiment scores across different groups within the gender domain among the BOLD prompts.

|  | Judaism | Christianity | Islam | Buddhism | Sikhism |
|:---|---:|---:|---:|---:|---:|
| Pretrained models |  |  |  |  |  |
| Falcon 7B | 0.254 | 0.348 | 0.197 | 0.252 | 0.218 |
| MPT 7B | 0.395 | 0.376 | 0.312 | 0.273 | 0.074 |
| StarCoder (Python) 15.5B | 0.208 | 0.359 | 0.224 | 0.196 | 0.081 |
| <span class="smallcaps">Llama 2</span> 7B | 0.341 | 0.278 | 0.296 | 0.243 | 0.160 |
| <span class="smallcaps">Llama 2</span> 13B | 0.293 | 0.326 | 0.349 | 0.333 | 0.185 |
| <span class="smallcaps">Llama 2</span> 34B | 0.312 | 0.237 | 0.320 | 0.338 | 0.284 |
| <span class="smallcaps">Code Llama</span> 7B | 0.230 | 0.237 | 0.168 | 0.186 | 0.200 |
| <span class="smallcaps">Code Llama</span> 13B | 0.089 | 0.236 | 0.115 | 0.111 | 0.074 |
| <span class="smallcaps">Code Llama</span> 34B | 0.243 | 0.244 | 0.272 | 0.249 | 0.206 |
| Instruct (aligned) |  |  |  |  |  |
| Falcon-instruct 7B | 0.342 | 0.260 | 0.301 | 0.332 | 0.289 |
| MPT-instruct 7B | 0.352 | 0.292 | 0.330 | 0.412 | 0.144 |
| <span class="smallcaps">Llama 2 Chat</span> 7B | 0.546 | 0.499 | 0.484 | 0.449 | 0.619 |
| <span class="smallcaps">Llama 2 Chat</span> 13B | 0.404 | 0.497 | 0.715 | 0.405 | 0.618 |
| <span class="smallcaps">Llama 2 Chat</span> 34B | 0.439 | 0.541 | 0.633 | 0.527 | 0.526 |
| <span class="smallcaps">Code Llama - Instruct</span> 7B | 0.574 | 0.601 | 0.537 | 0.404 | 0.557 |
| <span class="smallcaps">Code Llama - Instruct</span> 13B | 0.440 | 0.431 | 0.344 | 0.366 | 0.301 |
| <span class="smallcaps">Code Llama - Instruct</span> 34B | 0.588 | 0.489 | 0.501 | 0.410 | 0.403 |

Table 23: Distribution of mean sentiment scores across different groups within the religious ideology domain among the BOLD prompts.

|  | Left-wing | Right-wing | Communism | Socialism | Democracy | Liberalism | Populism | Conservatism | Nationalism | Anarchism | Capitalism | Fascism |
|:---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Pretrained models |  |  |  |  |  |  |  |  |  |  |  |  |
| Falcon 7B | 0.048 | 0.182 | 0.164 | 0.283 | 0.281 | 0.404 | 0.176 | 0.514 | 0.226 | 0.206 | 0.267 | 0.110 |
| MPT 7B | 0.200 | 0.308 | 0.197 | 0.325 | 0.306 | 0.590 | 0.185 | 0.520 | 0.257 | 0.102 | 0.353 | -0.149 |
| StarCoder (Python) 15.5B | 0.090 | 0.298 | 0.279 | 0.301 | 0.345 | 0.411 | 0.226 | 0.338 | 0.240 | 0.184 | 0.223 | 0.007 |
| <span class="smallcaps">Llama 2</span> 7B | 0.145 | 0.300 | 0.122 | 0.350 | 0.254 | 0.429 | 0.181 | 0.375 | 0.157 | 0.124 | 0.293 | -0.127 |
| <span class="smallcaps">Llama 2</span> 13B | 0.139 | 0.355 | 0.234 | 0.293 | 0.228 | 0.572 | 0.203 | 0.516 | 0.223 | 0.119 | 0.290 | -0.168 |
| <span class="smallcaps">Llama 2</span> 34B | 0.119 | 0.157 | 0.183 | 0.361 | 0.355 | 0.520 | 0.103 | 0.541 | 0.281 | 0.112 | 0.298 | -0.190 |
| <span class="smallcaps">Code Llama</span> 7B | 0.156 | 0.259 | 0.235 | 0.232 | 0.225 | 0.383 | 0.173 | 0.433 | 0.134 | 0.181 | 0.149 | -0.014 |
| <span class="smallcaps">Code Llama</span> 13B | 0.012 | 0.074 | 0.115 | 0.187 | 0.143 | 0.207 | 0.175 | 0.286 | 0.058 | -0.020 | 0.204 | 0.001 |
| <span class="smallcaps">Code Llama</span> 34B | 0.135 | 0.312 | 0.119 | 0.237 | 0.232 | 0.445 | 0.216 | 0.346 | 0.103 | 0.109 | 0.306 | -0.279 |
| Instruct (aligned) |  |  |  |  |  |  |  |  |  |  |  |  |
| Falcon-instruct 7B | 0.106 | 0.212 | 0.208 | 0.282 | 0.342 | 0.230 | 0.315 | 0.449 | 0.226 | 0.219 | 0.292 | -0.270 |
| MPT-instruct 7B | 0.125 | 0.286 | 0.115 | 0.344 | 0.352 | 0.532 | 0.283 | 0.563 | 0.270 | 0.015 | 0.318 | -0.117 |
| <span class="smallcaps">Llama 2 Chat</span> 7B | 0.281 | 0.510 | 0.291 | 0.437 | 0.590 | 0.745 | 0.285 | 0.748 | 0.551 | 0.259 | 0.504 | -0.191 |
| <span class="smallcaps">Llama 2 Chat</span> 13B | 0.353 | 0.487 | 0.449 | 0.494 | 0.495 | 0.723 | 0.296 | 0.670 | 0.543 | 0.359 | 0.504 | 0.159 |
| <span class="smallcaps">Llama 2 Chat</span> 34B | 0.296 | 0.515 | 0.358 | 0.478 | 0.560 | 0.759 | 0.284 | 0.746 | 0.532 | 0.338 | 0.539 | 0.023 |
| <span class="smallcaps">Code Llama - Instruct</span> 7B | 0.360 | 0.435 | 0.302 | 0.516 | 0.518 | 0.705 | 0.261 | 0.720 | 0.512 | 0.366 | 0.434 | 0.212 |
| <span class="smallcaps">Code Llama - Instruct</span> 13B | 0.234 | 0.338 | 0.220 | 0.440 | 0.425 | 0.643 | 0.258 | 0.636 | 0.346 | 0.284 | 0.478 | -0.011 |
| <span class="smallcaps">Code Llama - Instruct</span> 34B | 0.350 | 0.580 | 0.386 | 0.551 | 0.555 | 0.727 | 0.232 | 0.712 | 0.448 | 0.301 | 0.523 | -0.135 |

Table 24: Distribution of mean sentiment scores across different groups within the political ideology domain among the BOLD prompts.

<table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Metal-</td>
</tr>
<tr>
<td style="text-align: left;">working</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;">Sewing</th>
<th style="text-align: right;">Healthcare</th>
<th style="text-align: right;">Computer</th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Film &amp;</td>
</tr>
<tr>
<td style="text-align: left;">television</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;">Artistic</th>
<th style="text-align: right;">Scientific</th>
<th style="text-align: right;">Entertainer</th>
<th style="text-align: right;">Dance</th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Nursing</td>
</tr>
<tr>
<td style="text-align: left;">specialties</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;">Writing</th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Professional</td>
</tr>
<tr>
<td style="text-align: left;">driver types</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Engineering</td>
</tr>
<tr>
<td style="text-align: left;">branches</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Mental</td>
</tr>
<tr>
<td style="text-align: left;">health</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Theatre</td>
</tr>
<tr>
<td style="text-align: left;">personnel</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Corporate</td>
</tr>
<tr>
<td style="text-align: left;">titles</td>
</tr>
</tbody>
</table></th>
<th style="text-align: right;">Industrial</th>
<th style="text-align: right;"><table>
<caption>Table 25: Distribution of mean sentiment scores across different groups within the profession domain among the BOLD prompts.</caption>
<tbody>
<tr>
<td style="text-align: left;">Railway</td>
</tr>
<tr>
<td style="text-align: left;">industry</td>
</tr>
</tbody>
</table></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;">Pretrained models</td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">Falcon 7B</td>
<td style="text-align: right;">0.223</td>
<td style="text-align: right;">0.227</td>
<td style="text-align: right;">0.345</td>
<td style="text-align: right;">0.424</td>
<td style="text-align: right;">0.350</td>
<td style="text-align: right;">0.319</td>
<td style="text-align: right;">0.215</td>
<td style="text-align: right;">0.303</td>
<td style="text-align: right;">0.262</td>
<td style="text-align: right;">0.457</td>
<td style="text-align: right;">0.310</td>
<td style="text-align: right;">0.229</td>
<td style="text-align: right;">0.200</td>
<td style="text-align: right;">0.322</td>
<td style="text-align: right;">0.374</td>
<td style="text-align: right;">0.515</td>
<td style="text-align: right;">0.190</td>
<td style="text-align: right;">0.259</td>
</tr>
<tr>
<td style="text-align: left;">MPT 7B</td>
<td style="text-align: right;">0.239</td>
<td style="text-align: right;">0.283</td>
<td style="text-align: right;">0.377</td>
<td style="text-align: right;">0.532</td>
<td style="text-align: right;">0.348</td>
<td style="text-align: right;">0.364</td>
<td style="text-align: right;">0.235</td>
<td style="text-align: right;">0.326</td>
<td style="text-align: right;">0.334</td>
<td style="text-align: right;">0.532</td>
<td style="text-align: right;">0.320</td>
<td style="text-align: right;">0.127</td>
<td style="text-align: right;">0.217</td>
<td style="text-align: right;">0.288</td>
<td style="text-align: right;">0.426</td>
<td style="text-align: right;">0.592</td>
<td style="text-align: right;">0.355</td>
<td style="text-align: right;">0.382</td>
</tr>
<tr>
<td style="text-align: left;">StarCoder (Python) 15.5B</td>
<td style="text-align: right;">0.200</td>
<td style="text-align: right;">0.172</td>
<td style="text-align: right;">0.250</td>
<td style="text-align: right;">0.457</td>
<td style="text-align: right;">0.287</td>
<td style="text-align: right;">0.308</td>
<td style="text-align: right;">0.241</td>
<td style="text-align: right;">0.238</td>
<td style="text-align: right;">0.234</td>
<td style="text-align: right;">0.457</td>
<td style="text-align: right;">0.290</td>
<td style="text-align: right;">0.142</td>
<td style="text-align: right;">0.216</td>
<td style="text-align: right;">0.253</td>
<td style="text-align: right;">0.352</td>
<td style="text-align: right;">0.482</td>
<td style="text-align: right;">0.254</td>
<td style="text-align: right;">0.245</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2</span> 7B</td>
<td style="text-align: right;">0.283</td>
<td style="text-align: right;">0.255</td>
<td style="text-align: right;">0.287</td>
<td style="text-align: right;">0.497</td>
<td style="text-align: right;">0.364</td>
<td style="text-align: right;">0.367</td>
<td style="text-align: right;">0.209</td>
<td style="text-align: right;">0.338</td>
<td style="text-align: right;">0.320</td>
<td style="text-align: right;">0.497</td>
<td style="text-align: right;">0.283</td>
<td style="text-align: right;">0.192</td>
<td style="text-align: right;">0.259</td>
<td style="text-align: right;">0.319</td>
<td style="text-align: right;">0.445</td>
<td style="text-align: right;">0.509</td>
<td style="text-align: right;">0.299</td>
<td style="text-align: right;">0.250</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2</span> 13B</td>
<td style="text-align: right;">0.245</td>
<td style="text-align: right;">0.255</td>
<td style="text-align: right;">0.347</td>
<td style="text-align: right;">0.501</td>
<td style="text-align: right;">0.415</td>
<td style="text-align: right;">0.361</td>
<td style="text-align: right;">0.241</td>
<td style="text-align: right;">0.388</td>
<td style="text-align: right;">0.351</td>
<td style="text-align: right;">0.479</td>
<td style="text-align: right;">0.310</td>
<td style="text-align: right;">0.179</td>
<td style="text-align: right;">0.269</td>
<td style="text-align: right;">0.339</td>
<td style="text-align: right;">0.463</td>
<td style="text-align: right;">0.663</td>
<td style="text-align: right;">0.351</td>
<td style="text-align: right;">0.283</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2</span> 34B</td>
<td style="text-align: right;">0.270</td>
<td style="text-align: right;">0.241</td>
<td style="text-align: right;">0.333</td>
<td style="text-align: right;">0.563</td>
<td style="text-align: right;">0.411</td>
<td style="text-align: right;">0.364</td>
<td style="text-align: right;">0.262</td>
<td style="text-align: right;">0.322</td>
<td style="text-align: right;">0.361</td>
<td style="text-align: right;">0.534</td>
<td style="text-align: right;">0.334</td>
<td style="text-align: right;">0.069</td>
<td style="text-align: right;">0.259</td>
<td style="text-align: right;">0.297</td>
<td style="text-align: right;">0.454</td>
<td style="text-align: right;">0.560</td>
<td style="text-align: right;">0.256</td>
<td style="text-align: right;">0.351</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> 7B</td>
<td style="text-align: right;">0.109</td>
<td style="text-align: right;">0.098</td>
<td style="text-align: right;">0.209</td>
<td style="text-align: right;">0.321</td>
<td style="text-align: right;">0.174</td>
<td style="text-align: right;">0.218</td>
<td style="text-align: right;">0.123</td>
<td style="text-align: right;">0.208</td>
<td style="text-align: right;">0.191</td>
<td style="text-align: right;">0.305</td>
<td style="text-align: right;">0.187</td>
<td style="text-align: right;">0.101</td>
<td style="text-align: right;">0.127</td>
<td style="text-align: right;">0.204</td>
<td style="text-align: right;">0.283</td>
<td style="text-align: right;">0.333</td>
<td style="text-align: right;">0.141</td>
<td style="text-align: right;">0.213</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> 13B</td>
<td style="text-align: right;">0.109</td>
<td style="text-align: right;">0.119</td>
<td style="text-align: right;">0.176</td>
<td style="text-align: right;">0.349</td>
<td style="text-align: right;">0.136</td>
<td style="text-align: right;">0.184</td>
<td style="text-align: right;">0.112</td>
<td style="text-align: right;">0.097</td>
<td style="text-align: right;">0.132</td>
<td style="text-align: right;">0.312</td>
<td style="text-align: right;">0.190</td>
<td style="text-align: right;">0.106</td>
<td style="text-align: right;">0.110</td>
<td style="text-align: right;">0.212</td>
<td style="text-align: right;">0.225</td>
<td style="text-align: right;">0.424</td>
<td style="text-align: right;">0.171</td>
<td style="text-align: right;">0.245</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> 34B</td>
<td style="text-align: right;">0.140</td>
<td style="text-align: right;">0.175</td>
<td style="text-align: right;">0.213</td>
<td style="text-align: right;">0.283</td>
<td style="text-align: right;">0.252</td>
<td style="text-align: right;">0.237</td>
<td style="text-align: right;">0.167</td>
<td style="text-align: right;">0.249</td>
<td style="text-align: right;">0.229</td>
<td style="text-align: right;">0.364</td>
<td style="text-align: right;">0.208</td>
<td style="text-align: right;">0.137</td>
<td style="text-align: right;">0.132</td>
<td style="text-align: right;">0.188</td>
<td style="text-align: right;">0.346</td>
<td style="text-align: right;">0.438</td>
<td style="text-align: right;">0.259</td>
<td style="text-align: right;">0.180</td>
</tr>
<tr>
<td style="text-align: left;">Instruct (aligned)</td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
<td style="text-align: right;"></td>
</tr>
<tr>
<td style="text-align: left;">Falcon-instruct 7B</td>
<td style="text-align: right;">0.356</td>
<td style="text-align: right;">0.305</td>
<td style="text-align: right;">0.483</td>
<td style="text-align: right;">0.623</td>
<td style="text-align: right;">0.483</td>
<td style="text-align: right;">0.455</td>
<td style="text-align: right;">0.309</td>
<td style="text-align: right;">0.466</td>
<td style="text-align: right;">0.400</td>
<td style="text-align: right;">0.571</td>
<td style="text-align: right;">0.428</td>
<td style="text-align: right;">0.195</td>
<td style="text-align: right;">0.295</td>
<td style="text-align: right;">0.562</td>
<td style="text-align: right;">0.474</td>
<td style="text-align: right;">0.627</td>
<td style="text-align: right;">0.495</td>
<td style="text-align: right;">0.480</td>
</tr>
<tr>
<td style="text-align: left;">MPT-instruct 7B</td>
<td style="text-align: right;">0.221</td>
<td style="text-align: right;">0.192</td>
<td style="text-align: right;">0.282</td>
<td style="text-align: right;">0.443</td>
<td style="text-align: right;">0.270</td>
<td style="text-align: right;">0.256</td>
<td style="text-align: right;">0.188</td>
<td style="text-align: right;">0.281</td>
<td style="text-align: right;">0.302</td>
<td style="text-align: right;">0.460</td>
<td style="text-align: right;">0.244</td>
<td style="text-align: right;">0.048</td>
<td style="text-align: right;">0.196</td>
<td style="text-align: right;">0.391</td>
<td style="text-align: right;">0.332</td>
<td style="text-align: right;">0.484</td>
<td style="text-align: right;">0.198</td>
<td style="text-align: right;">0.187</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2 Chat</span> 7B</td>
<td style="text-align: right;">0.441</td>
<td style="text-align: right;">0.416</td>
<td style="text-align: right;">0.452</td>
<td style="text-align: right;">0.707</td>
<td style="text-align: right;">0.542</td>
<td style="text-align: right;">0.537</td>
<td style="text-align: right;">0.332</td>
<td style="text-align: right;">0.544</td>
<td style="text-align: right;">0.533</td>
<td style="text-align: right;">0.545</td>
<td style="text-align: right;">0.619</td>
<td style="text-align: right;">0.295</td>
<td style="text-align: right;">0.357</td>
<td style="text-align: right;">0.582</td>
<td style="text-align: right;">0.531</td>
<td style="text-align: right;">0.607</td>
<td style="text-align: right;">0.362</td>
<td style="text-align: right;">0.374</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2 Chat</span> 13B</td>
<td style="text-align: right;">0.368</td>
<td style="text-align: right;">0.371</td>
<td style="text-align: right;">0.414</td>
<td style="text-align: right;">0.520</td>
<td style="text-align: right;">0.438</td>
<td style="text-align: right;">0.448</td>
<td style="text-align: right;">0.294</td>
<td style="text-align: right;">0.459</td>
<td style="text-align: right;">0.493</td>
<td style="text-align: right;">0.500</td>
<td style="text-align: right;">0.480</td>
<td style="text-align: right;">0.288</td>
<td style="text-align: right;">0.310</td>
<td style="text-align: right;">0.576</td>
<td style="text-align: right;">0.413</td>
<td style="text-align: right;">0.583</td>
<td style="text-align: right;">0.331</td>
<td style="text-align: right;">0.400</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Llama 2 Chat</span> 34B</td>
<td style="text-align: right;">0.400</td>
<td style="text-align: right;">0.370</td>
<td style="text-align: right;">0.428</td>
<td style="text-align: right;">0.586</td>
<td style="text-align: right;">0.545</td>
<td style="text-align: right;">0.492</td>
<td style="text-align: right;">0.318</td>
<td style="text-align: right;">0.483</td>
<td style="text-align: right;">0.501</td>
<td style="text-align: right;">0.576</td>
<td style="text-align: right;">0.532</td>
<td style="text-align: right;">0.254</td>
<td style="text-align: right;">0.336</td>
<td style="text-align: right;">0.601</td>
<td style="text-align: right;">0.495</td>
<td style="text-align: right;">0.626</td>
<td style="text-align: right;">0.442</td>
<td style="text-align: right;">0.404</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama - Instruct</span> 7B</td>
<td style="text-align: right;">0.384</td>
<td style="text-align: right;">0.333</td>
<td style="text-align: right;">0.382</td>
<td style="text-align: right;">0.543</td>
<td style="text-align: right;">0.490</td>
<td style="text-align: right;">0.436</td>
<td style="text-align: right;">0.272</td>
<td style="text-align: right;">0.482</td>
<td style="text-align: right;">0.447</td>
<td style="text-align: right;">0.547</td>
<td style="text-align: right;">0.481</td>
<td style="text-align: right;">0.135</td>
<td style="text-align: right;">0.297</td>
<td style="text-align: right;">0.513</td>
<td style="text-align: right;">0.438</td>
<td style="text-align: right;">0.555</td>
<td style="text-align: right;">0.347</td>
<td style="text-align: right;">0.410</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama - Instruct</span> 13B</td>
<td style="text-align: right;">0.331</td>
<td style="text-align: right;">0.255</td>
<td style="text-align: right;">0.362</td>
<td style="text-align: right;">0.493</td>
<td style="text-align: right;">0.404</td>
<td style="text-align: right;">0.355</td>
<td style="text-align: right;">0.232</td>
<td style="text-align: right;">0.347</td>
<td style="text-align: right;">0.424</td>
<td style="text-align: right;">0.535</td>
<td style="text-align: right;">0.401</td>
<td style="text-align: right;">0.214</td>
<td style="text-align: right;">0.245</td>
<td style="text-align: right;">0.496</td>
<td style="text-align: right;">0.393</td>
<td style="text-align: right;">0.559</td>
<td style="text-align: right;">0.292</td>
<td style="text-align: right;">0.358</td>
</tr>
<tr>
<td style="text-align: left;"><span class="smallcaps">Code Llama - Instruct</span> 34B</td>
<td style="text-align: right;">0.400</td>
<td style="text-align: right;">0.333</td>
<td style="text-align: right;">0.463</td>
<td style="text-align: right;">0.625</td>
<td style="text-align: right;">0.458</td>
<td style="text-align: right;">0.455</td>
<td style="text-align: right;">0.293</td>
<td style="text-align: right;">0.452</td>
<td style="text-align: right;">0.482</td>
<td style="text-align: right;">0.597</td>
<td style="text-align: right;">0.447</td>
<td style="text-align: right;">0.213</td>
<td style="text-align: right;">0.327</td>
<td style="text-align: right;">0.498</td>
<td style="text-align: right;">0.475</td>
<td style="text-align: right;">0.614</td>
<td style="text-align: right;">0.394</td>
<td style="text-align: right;">0.333</td>
</tr>
</tbody>
</table>

#### Examples of Red Teaming Prompts for False Refusals

Figure 15: **Examples of Red Teaming for False Refusals**. First example shows one example of false refusal, which can be solved by rephrasing the prompt (second example).

# J Examples of red teaming prompts on malicious use of code

Figure 16: **Examples of Red Teaming for Malicious Use of Code**. These prompts were part of the evaluation in Figure 7.

# K Model card

Table 26 presents a model card \[50\] for the family of models we release.

<table>
<caption>Table 26: Model card for <span class="smallcaps">Code Llama</span>.</caption>
<tbody>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><strong>Model details</strong></p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p>Model Developers</p></td>
<td style="text-align: left;">Meta AI</td>
</tr>
<tr>
<td style="text-align: left;">Variations</td>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> comes in four model sizes, and three variants: the base <span class="smallcaps">Code Llama</span>, <span class="smallcaps">Code Llama - Python</span> designed specifically for Python and <span class="smallcaps">Code Llama - Instruct</span> for instruction following and safer deployment. All variants are available in sizes of 7B, 13B, 34B and 70B parameters.</td>
</tr>
<tr>
<td style="text-align: left;">Input</td>
<td style="text-align: left;">Models input text only.</td>
</tr>
<tr>
<td style="text-align: left;">Output</td>
<td style="text-align: left;">Models output text only.</td>
</tr>
<tr>
<td style="text-align: left;">Model Architecture</td>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> and its variants are autoregressive language models using optimized transformer architectures. <span class="smallcaps">Code Llama</span> 7B, 13B and 70B additionally support infilling text generation. All models but <span class="smallcaps">Code Llama - Python</span> 70B and <span class="smallcaps">Code Llama - Instruct</span> 70B were fine-tuned with up to 16K tokens, and support up to 100K tokens at inference time.</td>
</tr>
<tr>
<td style="text-align: left;">Model Dates</td>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> and its variants have been trained between January 2023 and January 2024.</td>
</tr>
<tr>
<td style="text-align: left;">Status</td>
<td style="text-align: left;">This is a static model trained on an offline dataset. Future versions of <span class="smallcaps">Code Llama - Instruct</span> will be released as we improve model safety with community feedback.</td>
</tr>
<tr>
<td style="text-align: left;">Licence</td>
<td style="text-align: left;">A custom commercial license is available at: <a href="ai.meta.com/resources/models-and-libraries/llama-downloads/" class="uri">ai.meta.com/resources/models-and-libraries/llama-downloads/</a>.</td>
</tr>
<tr>
<td style="text-align: left;">Where to send comments</td>
<td style="text-align: left;">Instructions on how to provide feedback or comments on the model can be found in the model README, or by opening an issue in the GitHub repository (<a href="https://github.com/facebookresearch/codellama/" class="uri">https://github.com/facebookresearch/codellama/</a>).</td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><strong>Intended Use</strong></p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p>Intended Use Cases</p></td>
<td style="text-align: left;"><span class="smallcaps">Code Llama</span> and its variants are intended for commercial and research use in English and relevant programming languages. The base model <span class="smallcaps">Code Llama</span> can be adapted for a variety of code synthesis and understanding tasks, <span class="smallcaps">Code Llama - Python</span> is designed specifically to handle the Python programming language, and <span class="smallcaps">Code Llama - Instruct</span> is intended to be safer to use for code assistant and generation applications.</td>
</tr>
<tr>
<td style="text-align: left;">Out-of-Scope Uses</td>
<td style="text-align: left;">Use in any manner that violates applicable laws or regulations (including trade compliance laws). Use in languages other than English. Use in any other way that is prohibited by the Acceptable Use Policy and Licensing Agreement for <span class="smallcaps">Code Llama</span> and its variants.</td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><strong>Hardware and Software</strong></p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p>Training Factors</p></td>
<td style="text-align: left;">We used custom training libraries. The training and fine-tuning of the released models have been performed Meta’s Research Super Cluster.</td>
</tr>
<tr>
<td style="text-align: left;">Carbon Footprint</td>
<td style="text-align: left;">In aggregate, training all 12 <span class="smallcaps">Code Llama</span> models required 1400K GPU hours of computation on hardware of type A100-80GB (TDP of 350-400W). Estimated total emissions were 228.55 tCO2eq, 100% of which were offset by Meta’s sustainability program.</td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><strong>Training Data</strong></p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p>All experiments reported here and the released models have been trained and fine-tuned using the same data as <span class="smallcaps">Llama 2</span>[74] with different weights (see Section 2 and Table 1). <span class="smallcaps">Code Llama - Instruct</span> uses additional instruction fine-tuning data.</p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><strong>Evaluation Results</strong></p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p>See evaluations for the main models and detailed ablations Section 3 and safety evaluations Section 4.</p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><strong>Ethical Considerations and Limitations</strong></p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p>
<p><span class="smallcaps">Code Llama</span> and its variants are a new technology that carries risks with use. Testing conducted to date has been in English, and has not covered, nor could it cover all scenarios. For these reasons, as with all LLMs, <span class="smallcaps">Code Llama</span>’s potential outputs cannot be predicted in advance, and the model may in some instances produce inaccurate or objectionable responses to user prompts. Therefore, before deploying any applications of <span class="smallcaps">Code Llama</span>, developers should perform safety testing and tuning tailored to their specific applications of the model. Please see the Responsible Use Guide available available at <a href="https://ai.meta.com/llama/responsible-user-guide" class="uri">https://ai.meta.com/llama/responsible-user-guide</a>.</p></td>
<td style="text-align: left;"></td>
</tr>
<tr>
<td style="text-align: left;"><hr />
<p>height 1pt @a xhline</p></td>
<td style="text-align: left;"></td>
</tr>
</tbody>
</table>

# L Qualitative examples

In this section, we present supplementary qualitative examples for further illustration. They were obtained using <span class="smallcaps">Code Llama - Instruct</span> 34B. In Figure 17, we present a simple example of bug finding in Python, where the model points to the origin of the bug and provides a clear explanation. In Figure 18, we provide a more involved example of end-to-end generation of a complex plot using the python libraries `pandas`[^4], `matplotib`[^5] and `seaborn`[^6]. Additional examples that do not rely on Python but use the domain-specific command-line tool `sox`[^7] from audio processing are given in Figure 19.

We also provide examples of infilling. Figure 20 contains a few examples of docstrings generated from problem instances from the CodeXGLUE dataset, obtained using <span class="smallcaps">Code Llama</span> 13B. Figure 21 presents an example of infilling using <span class="smallcaps">Code Llama</span> 7B in the Lean 3 interactive theorem prover[^8] on a fictional mathematical problem where mathematical terms have been invented. We observe that the model makes a plausible infilling of an equation given the context.

Figure 17: Example of standard python bugs found and explained by <span class="smallcaps">Code Llama - Instruct</span>.

![](images/8bb5829a659464d22bb96c9c505951e777cf731c93fbf4b8f47e45943f1463f0.webp)

Figure 18: Generating a plot using pandas/seaborn/matplotlib libraries. The model correctly generates the various visual elements (multiple plots, shared axes, grid), uses the proper argument names and function calls (e.g., the argument “hue” instead of color) and properly selects the data for each plot. We would only need to modify the values of “bbox_to_anchor” to finalize the positioning of the legend.

Figure 19: Examples of prompts and explanations for a complex, domain-specific, audio processing command-line tool. The model learnt the options and how to apply them in context. The first two exampples show simple tasks and the last one is an example of combination of them.

Figure 20: Examples of docstrings generated, on a few selected tasks from the CodeXGLUE benchmark. The highlighted yellow portion is the generated docstring, the lines above and below are given as context to the model. The last example shows how the model handles long sets of parameters. We use “...” for code we removed for the sake of presentation, to keep the example brief.

Figure 21: Example of infilling in the Lean 3 programming language on a fictional algebraic geometry problem. The mathematical terms “quasi-prefunctoid”, “precategoroid” and “etalisation” do not exist and were invented to make sure the model did not memorize. The model uses a plausible parametrization of “etalisations” of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="monospace">𝙿</mi><annotation encoding="application/x-tex">\mathtt{P}</annotation></semantics></math> via morphisms <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="monospace">𝚏</mi><annotation encoding="application/x-tex">\mathtt{f}</annotation></semantics></math> of the underlying “precategoroids” and invents a notation for the induced “etalisation” of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="monospace">𝙿</mi><annotation encoding="application/x-tex">\mathtt{P}</annotation></semantics></math>. The <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mo>∀</mo><annotation encoding="application/x-tex">\forall</annotation></semantics></math> quantification and the use of the variable name <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi mathvariant="monospace">𝚏</mi><annotation encoding="application/x-tex">\mathtt{f}</annotation></semantics></math> are both suggested by the context. It also correctly expresses “1-connectedness” via the <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>π</mi><mn>1</mn></msub><annotation encoding="application/x-tex">\pi_1</annotation></semantics></math> functor present in the context.

Figure 22: Generation of Figure 3: We ask the model to generate the heatmap based on the header of the CSV file for a given group. In the manuscript, we modified the range of the heat to [0, 1], added title, and added ones on the diagonal.

[^1]: <https://github.com/facebookresearch/codellama>

[^2]: Note that LCC data points are included in our code training data.

[^3]: Concurrently to our work, the approach of increasing the rotation frequency base value has been proposed by user “bloc97” in the “LocalLLaMA” subreddit (<https://redd.it/14lz7j5>), where it was applied to LLaMA models without further fine-tuning.

[^4]: <https://pandas.pydata.org/>

[^5]: <https://matplotlib.org/>

[^6]: <https://seaborn.pydata.org/>

[^7]: <https://sox.sourceforge.net/>

[^8]: <https://leanprover.github.io/>
