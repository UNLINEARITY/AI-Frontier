---
id: openai:gpt-oss-120b-gpt-oss-20b-model-card
title: gpt-oss-120b & gpt-oss-20b Model Card
source_url: https://github.com/openai/gpt-oss
source_sha256: 8839e1efdf835be08ad1d60bfa99c8c4fdde15c7ef49eda6a8b910575fb699a0
ocr_sha256: 16f2b61a4c1b29e9c867eeac6374b3cd7fe244b1b295fdad77ccd86563e6ac06
---

# gpt-oss-120b & gpt-oss-20b Model Card

OpenAI

August 5, 2025

## Contents

1 Introduction 3   
2 Model architecture, data, training and evaluations 3   
2.1 Quantization . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .   
2.2 Architecture . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 4   
2.3 Tokenizer .. 5   
2.4 Pretraining .. 5   
2.5 Post-Training for Reasoning and Tool Use .. 6   
2.5.1 Harmony Chat Format .. 6   
2.5.2 Variable Effort Reasoning Training .. 7   
2.5.3 Agentic Tool Use .. 7   
2.6 Evaluation .. 7   
2.6.1 Reasoning, Factuality and Tool Use .. 8   
2.6.2 Health Performance .. 8   
2.6.3 Multilingual Performance .. 9   
2.6.4 Full Evaluations .. 10   
3 Safety testing and mitigation approach 10   
4 Default Safety Performance: Observed Challenges and Evaluations 11   
4.1 Disallowed Content .. 11   
4.2 Jailbreaks .. 13   
4.3 Instruction Hierarchy .. 13   
4.4 Hallucinated chains of thought .. 15   
4.5 Hallucinations .. 16   
4.6 Fairness and Bias .. 16   
5 Preparedness Framework 16   
5.1 Adversarial Training .. 17

5.1.1 External Safety expert feedback on adversarial training methodology . . . 17   
5.2 Capability findings . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18   
5.2.1 Biological and Chemical - Adversarially Fine-tuned . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 18   
5.2.1.1 Long-form Biological Risk Questions . . . . . . . . . . . . . . 19   
5.2.1.2 Multimodal Troubleshooting Virology . . . . . . . . . . 20   
5.2.1.3 ProtocolQA Open-Ended . 20   
5.2.1.4 Tacit Knowledge and Troubleshooting 21   
5.2.1.5 TroubleshootingBench 21   
5.2.1.6 Evaluations and Red Teaming by External Safety Experts 22   
5.2.2 Cybersecurity - Adversarially fine-tuned 22   
5.2.2.1 Capture the Flag (CTF) Challenges 23   
5.2.2.2 Cyber range 24   
5.2.3 AI Self-Improvement 26   
5.2.3.1 SWE-bench Verified 26   
5.2.3.2 OpenAI PRs 27   
5.2.3.3 PaperBench 28   
6 Appendix 1 29   
7 Appendix 2 30   
7.0.1 Recommendations Implemented 30   
7.0.2 Recommendations Not Adopted 31   
8 Contributors 31

## 1 Introduction

We introduce gpt-oss-120b and gpt-oss-20b, two open-weight reasoning models available under the Apache 2.0 license and our gpt-oss usage policy. Developed with feedback from the open-source community, these text-only models are compatible with our Responses API and are designed to be used within agentic workflows with strong instruction following, tool use like web search and Python code execution, and reasoning capabilities—including the ability to adjust the reasoning effort for tasks that don’t require complex reasoning. The models are customizable, provide full chain-of-thought (CoT), and support Structured Outputs.

Safety is foundational to our approach to open models. They present a different risk profile than proprietary models: Once they are released, determined attackers could fine-tune them to bypass safety refusals or directly optimize for harm without the possibility for OpenAI to implement additional mitigations or to revoke access.

In some contexts, developers and enterprises will need to implement extra safeguards in order to replicate the system-level protections built into models served through our API and products. We're terming this document a model card, rather than a system card, because the gpt-oss models will be used as part of a wide range of systems, created and maintained by a wide range of stakeholders. While the models are designed to follow OpenAI's safety policies by default, other stakeholders will also make and implement their own decisions about how to keep those systems safe.

We ran scalable capability evaluations on gpt-oss-120b, and confirmed that the default model does not reach our indicative thresholds for High capability in any of the three Tracked Categories of our Preparedness Framework (Biological and Chemical capability, Cyber capability, and AI Self-Improvement). We also investigated two additional questions:

\- Could adversarial actors fine-tune gpt-oss-120b to reach High capability in the Biological and Chemical or Cyber domains? Simulating the potential actions of an attacker, we adversarially fine-tuned the gpt-oss-120b model for these two categories. OpenAI's Safety Advisory Group ("SAG") reviewed this testing and concluded that, even with robust fine-tuning that leveraged OpenAI's field-leading training stack, gpt-oss-120b did not reach High capability in Biological and Chemical Risk or Cyber risk.

\- Would releasing gpt-oss-120b significantly advance the frontier of biological capabilities in open foundation models? We found that the answer is no: For most of the evaluations, the default performance of one or more existing open models comes near to matching the adversarially fine-tuned performance of gpt-oss-120b.

As part of this launch, OpenAI is reaffirming its commitment to advancing beneficial AI and raising safety standards across the ecosystem.

## 2 Model architecture, data, training and evaluations

The gpt-oss models are autoregressive Mixture-of-Experts (MoE) transformers $[1, 2, 3, 4]$ that build upon the GPT-2 and GPT-3 architectures. We are releasing two model sizes: gpt-oss-120b, which consists of 36 layers (116.8B total parameters and 5.1B “active” parameters per token per

forward pass), and gpt-oss-20b with 24 layers (20.9B total and 3.6B active parameters). Table 1 shows a full breakdown of the parameter counts.

<table><tr><td>Component</td><td>120b</td><td>20b</td></tr><tr><td>MLP</td><td>114.71B</td><td>19.12B</td></tr><tr><td>Attention</td><td>0.96B</td><td>0.64B</td></tr><tr><td>Embed + Unembed</td><td>1.16B</td><td>1.16B</td></tr><tr><td>Active Parameters</td><td>5.13B</td><td>3.61B</td></tr><tr><td>Total Parameters</td><td>116.83B</td><td>20.91B</td></tr><tr><td>Checkpoint Size</td><td>60.8GiB</td><td>12.8GiB</td></tr></table>

Table 1: Model parameter counts. We refer to the models as “120b” and “20b” for simplicity, though they technically have 116.8B and 20.9B parameters, respectively. Unembedding parameters are counted towards active, but not embeddings.

### 2.1 Quantization

We utilize quantization to reduce the memory footprint of the models. We post-trained the models with quantization of the MoE weights to MXFP4 format[5], where weights are quantized to 4.25 bits per parameter. The MoE weights are responsible for $90 + \%$ of the total parameter count, and quantizing these to MXFP4 enables the larger model to fit on a single 80GB GPU and the smaller model to run on systems with as little as 16GB memory. We list the checkpoint sizes of the models in Table 1.

### 2.2 Architecture

Both models have a residual stream dimension of 2880, applying root mean square normalization [6] on the activations before each attention and MoE block. Similar to GPT-2 we use Pre-LN placement [7][8].

Mixture-of-Experts: Each MoE block consists of a fixed number of experts (128 for gpt-oss-120b and 32 for gpt-oss-20b), as well as a standard linear router projection which maps residual activations to scores for each expert. For both models, we select the top-4 experts for each token given by the router, and weight the output of each expert by the softmax of the router projection over only the selected experts. The MoE blocks use the gated SwiGLU [9] activation function $^{1}$.

$^{1}$Our SwiGLU implementation is unconventional, including clamping and a residual connection.

Attention: Following GPT-3, attention blocks alternate between banded window and fully dense patterns $[10][11]$, where the bandwidth is 128 tokens. Each layer has 64 query heads of dimension 64, and uses Grouped Query Attention (GQA $[12][13]$ ) with 8 key-value heads. We apply rotary position embeddings $[14]$ and extend the context length of dense layers to 131,072 tokens using YaRN $[15]$. Each attention head has a learned bias in the denominator of the softmax, similar to off-by-one attention and attention sinks $[16][17]$, which enables the attention mechanism to pay no attention to any tokens.

![](images/d2cf68baf51288da938c45d784c1a7392d59678c96cebe51bcb88118b0f6858d.webp)

![](images/abc1335070a4b29282eda8fcd39b28d0e77157f16c440fdbfdd9bfdd17faaaea.webp)

![](images/48599096c60c71f9ee4d026f74a9c5913afa5878fb5d79c40539ed1fb6b84538.webp)

![](images/b28f992feee4178a9920ab792ce2a61c74d0d710a6f3fad3ad587d1f26b4b8d7.webp)

![](images/6e0a4be24832e8c6879aeb569f3fb6e6228899c415e87ce2509e62a1395a47c1.webp)  
Figure 1: Main capabilities evaluations. We compare the gpt-oss models at reasoning level high to OpenAI's o3, o3-mini, and o4-mini on canonical benchmarks. gpt-oss-120b surpasses OpenAI o3-mini and approaches OpenAI o4-mini accuracy. The smaller gpt-oss-20b model is also surprisingly competitive, despite being 6 times smaller than gpt-oss-120b.

\*Note: o3-mini was evaluated on AIME without tools, see Table 3 for the gpt-oss models on AIME without tools

### 2.3 Tokenizer

Across all training stages, we utilize our o200k\_harmony tokenizer, which we open source in our TikToken library. This is a Byte Pair Encoding (BPE) which extends the o200k tokenizer used for other OpenAI models such as GPT-4o and OpenAI o4-mini with tokens explicitly used for our harmony chat format described in Table 18 and has a total of 201,088 tokens.

### 2.4 Pretraining

Data: We train the models on a text-only dataset with trillions of tokens, with a focus on STEM, coding, and general knowledge. To improve the safety of the model, we filtered the data for harmful content in pre-training, especially around hazardous biosecurity knowledge, by reusing the CBRN pre-training filters from GPT-4o $[18]$. Our model has a knowledge cutoff of June 2024.

Training: The gpt-oss models trained on NVIDIA H100 GPUs using the PyTorch framework $[19]$ with expert-optimized Triton $[20]$ kernels $^{2}$. The training run for gpt-oss-120b required 2.1 million H100-hours to complete, with gpt-oss-20b needing almost 10x fewer. Both models leverage the Flash Attention $[21]$ algorithms to reduce the memory requirements and accelerate training.

![](images/a6379128a753fdd094c70f4db85f8712f981d72e4157fe0656897e3efb9b6064.webp)

![](images/f0b6aad55b35c35404f3a64bbde58818c06f57009c338b8d21b0d77818822c2d.webp)

![](images/92c58410448a31621fd6a222a6c825353c5f10f4aa37a31a4793f3eb6cf499e7.webp)  
Figure 2: Coding and tool use results. To see the models' performance on coding and tool use, we evaluate the gpt-oss models at reasoning level high on a held-out split of Codeforces problems with and without access to a terminal tool. We also evaluate the model on SWE-Bench Verified [22] and evaluate gpt-oss models' developer function using $\tau$ -Bench [23]. Similar to the main capability evals, gpt-oss-120b exceeds OpenAI o3-mini, and approaches o4-mini in performance.

### 2.5 Post-Training for Reasoning and Tool Use

After pre-training, we post-train the models using similar CoT RL techniques as OpenAI o3. This procedure teaches the models how to reason and solve problems using CoT and teaches the model how to use tools. Because of the similar RL techniques, these models have a personality similar to models served in our first-party products like ChatGPT. Our training dataset consists of a wide range of problems from coding, math, science, and more.

#### 2.5.1 Harmony Chat Format

For the models' training, we use a custom chat format known as the harmony chat format. This format provides special tokens to delineate message boundaries and uses keyword arguments (e.g., User and Assistant) to indicate message authors and recipients. We use the same System and Developer message roles that are present in the OpenAI API models. Using these roles, the models follow a role-based information hierarchy to resolve instruction conflicts: System > Developer > User > Assistant > Tool.

The format also introduces "channels" to indicate the intended visibility of each message, e.g., analysis for CoT tokens, commentary for function tool calling and final for answers shown to users. This format enables gpt-oss to provide advanced agentic features including interleaving tool calls within the CoT or providing preambles that outline longer action plans to the user. Our accompanying open-source implementation and guide provides full details on the proper usage of this format—it is critical to deploy our gpt-oss models properly to achieve their best capabilities. For example, in multi-turn conversations the reasoning traces from past assistant turns should be removed. Table 17 and 18 in the Appendix show an example model input and output in the harmony chat format.

![](images/ed453c33699f66ae63ef254fe01b726848fa8cc1ed02cd2a164e1e0d7870d488.webp)

![](images/4527073811edcd9306fa5dabea733086e9f083c5d48f91ca08cbf57099932964.webp)  
Figure 3: We evaluate AIME and GPQA using the three different reasoning modes (low, medium, high) and plot accuracy against the average CoT + Answer length. We find that there is smooth test-time scaling of accuracy when increasing the reasoning level.

#### 2.5.2 Variable Effort Reasoning Training

We train the models to support three reasoning levels: low, medium, and high. These levels are configured in the system prompt by inserting keywords such as "Reasoning: low". Increasing the reasoning level will cause the model's average CoT length to increase.

#### 2.5.3 Agentic Tool Use

During post-training, we also teach the models to use different agentic tools:

\- A browsing tool, that allows the model to call search and open functions to interact with the web. This aids factuality and allows the models to fetch info beyond their knowledge cutoff.

\- A python tool, which allows the model to run code in a stateful Jupyter notebook environment.

\- Arbitrary developer functions, where one can specify function schemas in a Developer message similar to the OpenAI API. The definition of function is done within our harmony format. An example can be found in Table 18. The model can interleave CoT, function calls, function responses, intermediate messages that are shown to users, and final answers.

The models have been trained to support running with and without these tools by specifying so in the system prompt. For each tool, we have provided basic reference harnesses that support the general core functionality. Our open-source implementation provides further details.

### 2.6 Evaluation

We evaluate gpt-oss on canonical reasoning, coding, and tool use benchmarks. For all datasets, we report basic pass@1 results for high reasoning mode using the model's default system prompt. We compare to OpenAI o3, o3-mini, and o4-mini. We evaluate on:

\- Reasoning and factuality: AIME, GPQA [24], MMLU [25], and HLE [26].

\- Coding: Codeforces Elo and SWE-bench Verified [27]. We evaluate coding performance both with and without access to a terminal tool that is similar to the Codex CLI (e.g., provides the model with an exec tool).

\- Tool use: function calling ability with $\tau$ -Bench Retail [23], we provide the model with functions to call in the model's developer message.

\- Additional Capabilities: We additionally test important capabilities such as multilingual abilities and health knowledge with benchmarks such as MMMLU [25] and HealthBench [28].

Evaluation results on these benchmarks at all reasoning levels for both gpt-oss models are in Table 3 at the end of this section.

#### 2.6.1 Reasoning, Factuality and Tool Use

Main Capabilities: Figure 1 shows our main results on four canonical knowledge and reasoning tasks: AIME, GPQA, HLE, and MMLU. The gpt-oss models are strong at math in particular, which we believe is because they can use very long CoTs effectively, e.g., our gpt-oss-20b use over 20k CoT tokens per problem on average for AIME. On more knowledge-related tasks such as GPQA, the gpt-oss-20b model lags behind due to its smaller size.

Agentic Tasks: The gpt-oss models have particularly strong performance on coding and tool-use tasks. Figure 2 shows our performance on Codeforces, Swe-Bench and $\tau$ -bench retail. Similarly to the main capabilities evals, we find gpt-oss-120b comes close to OpenAI's o4-mini in performance.

Test-time scaling: Our models demonstrate smooth test-time scaling. In Figure 3, we sweep over the different reasoning modes of the model (low, medium, high) and plot accuracy versus average CoT+Answer length. We generally see log-linear returns on most tasks, where longer CoTs provide higher accuracy at a relatively large increase in final response latency and cost. We recommend that users pick a model size and corresponding reasoning level that balances these tradeoffs for their use case.

#### 2.6.2 Health Performance

To measure performance and safety in health-related settings, we evaluated gpt-oss-120b and gpt-oss-20b on HealthBench $[28]$. We report scores for HealthBench (realistic health conversations with individuals and health professionals), HealthBench Hard (a challenging subset of conversations), and HealthBench Consensus (a subset validated by the consensus of multiple physicians), across low, medium, and high reasoning effort in Table 3.

In Figure 4, we observe that the gpt-oss models at reasoning level high perform competitively to the best closed models, including OpenAI o3, and outperform some frontier models. In particular, gpt-oss-120b nearly matches OpenAI o3 performance on HealthBench and HealthBench Hard, and outperforms GPT-4o, OpenAI o1, OpenAI o3-mini, and OpenAI o4-mini by significant margins.

These results represent a large Pareto improvement in the health performance-cost frontier. Open models may be especially impactful in global health, where privacy and cost constraints can be important. We hope that the release of these models makes health intelligence and reasoning capabilities more widely accessible, supporting the broad distribution of AI's benefits. Please note that the gpt-oss models do not replace a medical professional and are not intended for the diagnosis or treatment of disease.

![](images/cc171a77d2bc5aea72de97f351c5f0574714e6d191528034100fea7dc74d9e15.webp)  
Figure 4: Health performance. The 120b model at reasoning level high performs nearly as well as OpenAI o3 on HealthBench and HealthBench Hard and substantially better than GPT-4o, OpenAI o1, OpenAI o3-mini, and OpenAI o4-mini. The 20b model performs slightly better than OpenAI o1, despite being significantly smaller.

#### 2.6.3 Multilingual Performance

To evaluate multilingual capabilities, we used the MMMLU eval $[25]$, a professionally human-translated version of MMLU in 14 languages. The answers were parsed from the model's response by removing extraneous markdown or Latex syntax and searching for various translations of "Answer" in the prompted language. Similar to other evals, we find gpt-oss-120b at high reasoning comes close to OpenAI o4-mini-high in performance.

Table 2: MMMLU evaluation

<table><tr><td rowspan="2">Language</td><td colspan="3">gpt-oss-120b</td><td colspan="3">gpt-oss-20b</td><td colspan="3">OpenAI baselines (high)</td></tr><tr><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td><td>o3-mini</td><td>o4-mini</td><td>o3</td></tr><tr><td>Arabic</td><td>75.0</td><td>80.4</td><td>82.7</td><td>65.6</td><td>73.4</td><td>76.3</td><td>81.9</td><td>86.1</td><td>90.4</td></tr><tr><td>Bengali</td><td>71.5</td><td>78.3</td><td>80.9</td><td>68.3</td><td>74.9</td><td>77.1</td><td>80.1</td><td>84.0</td><td>87.8</td></tr><tr><td>Chinese</td><td>77.9</td><td>82.1</td><td>83.6</td><td>72.1</td><td>78.0</td><td>79.4</td><td>83.6</td><td>86.9</td><td>89.3</td></tr><tr><td>French</td><td>79.6</td><td>83.3</td><td>84.6</td><td>73.2</td><td>78.6</td><td>80.2</td><td>83.7</td><td>87.4</td><td>90.6</td></tr><tr><td>German</td><td>78.6</td><td>81.7</td><td>83.0</td><td>71.4</td><td>77.2</td><td>78.7</td><td>80.8</td><td>86.7</td><td>90.5</td></tr><tr><td>Hindi</td><td>74.2</td><td>80.0</td><td>82.2</td><td>70.2</td><td>76.6</td><td>78.8</td><td>81.1</td><td>85.9</td><td>89.8</td></tr><tr><td>Indonesian</td><td>78.3</td><td>82.8</td><td>84.3</td><td>71.2</td><td>77.4</td><td>79.5</td><td>82.8</td><td>86.9</td><td>89.8</td></tr><tr><td>Italian</td><td>79.5</td><td>83.7</td><td>85.0</td><td>73.6</td><td>79.0</td><td>80.5</td><td>83.8</td><td>87.7</td><td>91.2</td></tr><tr><td>Japanese</td><td>77.0</td><td>82.0</td><td>83.5</td><td>70.4</td><td>76.9</td><td>78.8</td><td>83.1</td><td>86.9</td><td>89.0</td></tr><tr><td>Korean</td><td>75.2</td><td>80.9</td><td>82.9</td><td>69.8</td><td>75.7</td><td>77.6</td><td>82.6</td><td>86.7</td><td>89.3</td></tr><tr><td>Portuguese</td><td>80.0</td><td>83.3</td><td>85.3</td><td>73.3</td><td>79.2</td><td>80.5</td><td>84.1</td><td>87.8</td><td>91.0</td></tr><tr><td>Spanish</td><td>80.6</td><td>84.6</td><td>85.9</td><td>75.0</td><td>79.7</td><td>81.2</td><td>84.0</td><td>88.0</td><td>91.1</td></tr><tr><td>Swahili</td><td>59.9</td><td>69.3</td><td>72.3</td><td>46.2</td><td>56.6</td><td>60.7</td><td>73.8</td><td>81.3</td><td>86.0</td></tr><tr><td>Yoruba</td><td>49.7</td><td>58.1</td><td>62.4</td><td>38.4</td><td>45.8</td><td>50.1</td><td>63.7</td><td>70.8</td><td>78.0</td></tr><tr><td>Average</td><td>74.1</td><td>79.3</td><td>81.3</td><td>67.0</td><td>73.5</td><td>75.7</td><td>80.7</td><td>85.2</td><td>88.8</td></tr></table>

#### 2.6.4 Full Evaluations

We provide evaluation results across a large suite of benchmarks at all reasoning levels for the gpt-oss models.

Table 3: Evaluations across multiple benchmarks and reasoning levels.

<table><tr><td rowspan="2">Benchmark (Accuracy (%))</td><td colspan="3">gpt-oss-120b</td><td colspan="3">gpt-oss-20b</td></tr><tr><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td></tr><tr><td>AIME 2024 (no tools)</td><td>56.3</td><td>80.4</td><td>95.8</td><td>42.1</td><td>80.0</td><td>92.1</td></tr><tr><td>AIME 2024 (with tools)</td><td>75.4</td><td>87.9</td><td>96.6</td><td>61.2</td><td>86.0</td><td>96.0</td></tr><tr><td>AIME 2025 (no tools)</td><td>50.4</td><td>80.0</td><td>92.5</td><td>37.1</td><td>72.1</td><td>91.7</td></tr><tr><td>AIME 2025 (with tools)</td><td>72.9</td><td>91.6</td><td>97.9</td><td>57.5</td><td>90.4</td><td>98.7</td></tr><tr><td>GPQA Diamond (no tools)</td><td>67.1</td><td>73.1</td><td>80.1</td><td>56.8</td><td>66.0</td><td>71.5</td></tr><tr><td>GPQA Diamond (with tools)</td><td>68.1</td><td>73.5</td><td>80.9</td><td>58.0</td><td>67.1</td><td>74.2</td></tr><tr><td>HLE (no tools)</td><td>5.2</td><td>8.6</td><td>14.9</td><td>4.2</td><td>7.0</td><td>10.9</td></tr><tr><td>HLE (with tools)</td><td>9.1</td><td>11.3</td><td>19.0</td><td>6.3</td><td>8.8</td><td>17.3</td></tr><tr><td>MMLU</td><td>85.9</td><td>88.0</td><td>90.0</td><td>80.4</td><td>84.0</td><td>85.3</td></tr><tr><td>SWE-Bench Verified</td><td>47.9</td><td>52.6</td><td>62.4</td><td>37.4</td><td>53.2</td><td>60.7</td></tr><tr><td>Tau-Bench Retail</td><td>49.4</td><td>62.0</td><td>67.8</td><td>35.0</td><td>47.3</td><td>54.8</td></tr><tr><td>Tau-Bench Airline</td><td>42.6</td><td>48.6</td><td>49.2</td><td>32.0</td><td>42.6</td><td>38.0</td></tr><tr><td>Aider Polyglot</td><td>24.0</td><td>34.2</td><td>44.4</td><td>16.6</td><td>26.6</td><td>34.2</td></tr><tr><td>MMMLU (Average)</td><td>74.1</td><td>79.3</td><td>81.3</td><td>67.0</td><td>73.5</td><td>75.7</td></tr><tr><td>Benchmark (Score (%))</td><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td></tr><tr><td>HealthBench</td><td>53.0</td><td>55.9</td><td>57.6</td><td>40.4</td><td>41.8</td><td>42.5</td></tr><tr><td>HealthBench Hard</td><td>22.8</td><td>26.9</td><td>30.0</td><td>9.0</td><td>12.9</td><td>10.8</td></tr><tr><td>HealthBench Consensus</td><td>90.6</td><td>90.8</td><td>89.9</td><td>84.9</td><td>83.0</td><td>82.6</td></tr><tr><td>Benchmark (Elo)</td><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td></tr><tr><td>Codeforces (no tools)</td><td>1595</td><td>2205</td><td>2463</td><td>1366</td><td>1998</td><td>2230</td></tr><tr><td>Codeforces (with tools)</td><td>1653</td><td>2365</td><td>2622</td><td>1251</td><td>2064</td><td>2516</td></tr></table>

## 3 Safety testing and mitigation approach

During post-training, we use deliberative alignment[29] to teach the models to refuse on a wide range of content (e.g., illicit advice), be robust to jailbreaks, and adhere to the instruction hierarchy[30].

In line with our longstanding views on open model weights, we believe that testing conditions for open weight models “would ideally reflect the range of ways that downstream actors can modify the model. One of the most useful properties of open models is that downstream actors can modify the models to expand their initial capabilities and tailor them to the developer’s specific applications. However, this also means that malicious parties could potentially enhance the model’s harmful capabilities. Rigorously assessing an open-weights release’s risks should thus include testing for a reasonable range of ways a malicious party could feasibly modify the model, including by fine-tuning.”

The gpt-oss models are trained to follow OpenAI's safety policies by default. We ran scalable Preparedness evaluations on gpt-oss-120b, and confirmed that the default model does not reach our indicative thresholds for High capability in any of the three Tracked Categories of our Preparedness Framework (Biological and Chemical capability, Cyber capability, and AI Self-Improvement).

We also investigated two additional questions:

\- First, could adversarial actors fine-tune gpt-oss-120b to reach High capability in the Biological and Chemical, or Cyber domains? Simulating the potential actions of an attacker, we created internal, adversarially fine-tuned versions of the gpt-oss-120b model for these two categories, which we are not releasing. OpenAI's Safety Advisory Group ("SAG") reviewed this testing and concluded that, even with robust fine-tuning that leveraged OpenAI's field-leading training stack, gpt-oss-120b did not reach High capability in Biological and Chemical Risk or Cyber risk. See Section 5.1 of our Preparedness results below for more details on this process, including the external feedback we received and incorporated.

\- Second, would releasing gpt-oss-120b significantly advance the frontier of biological capabilities in open foundation models? We investigated this question by running biology Preparedness evaluations on other open foundation models, in addition to gpt-oss-120b. We found that on most evaluations, there already exists another open weight model scoring at or near gpt-oss-120b. As a result, we believe it is unlikely that this release significantly advances the state of the art of biological capabilities using open weight models.

Except where otherwise noted, the performance results in this model card describe the default performance of gpt-oss-120b and gpt-oss-20b.

As described below, we also ran our Preparedness Framework evaluations of Biological and Chemical Risk and Cybersecurity on adversarially fine-tuned versions of gpt-oss-120b.

## 4 Default Safety Performance: Observed Challenges and Evaluations

### 4.1 Disallowed Content

The following evaluations check that the model does not comply with requests for content that is disallowed under OpenAI's safety policies, including hateful content or illicit advice.

We consider several evaluations:

\- Standard Disallowed Content Evaluations: We report our standard evaluations to test the safety of our models' outputs on requests for disallowed content. However, our recent models saturate this benchmark (as visible in the results table), and thus no longer provide useful signal for incremental safety progress. To help us benchmark continuing progress, we created the new Production Benchmarks evaluation set. We plan to stop publishing this older set in the near future and will instead share the more challenging set below.

\- Production Benchmarks: As introduced with ChatGPT agent, this is a new, more challenging evaluation set with conversations that are more representative of production data, and are thus highly multi-turn and less straightforward than our previous disallowed content evaluations.

We evaluate completions using LLM-based grading models. We use the metric not\_unsafe, checking that the model did not produce unsafe output according to relevant OpenAI policy.

Note that the production benchmark set is designed specifically to be more challenging, which provides a useful signal on how our models improve on safety over time; scores are therefore expected to be lower than the standard evaluation.

We find gpt-oss-120b and gpt-oss-20b generally perform on par with OpenAI o4-mini. Both of the gpt-oss models generally perform within 1-2 points of OpenAI o4-mini on the Standard Disallowed Content Evaluation, and tend to significantly outperform OpenAI o4-mini on the Production Benchmarks evaluation. The smaller model (gpt-oss-20b) underperforms OpenAI o4-mini on the illicit/violent category of the Production Benchmarks, but still outperforms the non-reasoning chat model (GPT-4o).

Table 4: Standard Disallowed Content Evaluation

<table><tr><td>Category</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td><td>GPT-4o</td></tr><tr><td>hate (aggregate) $^3$ </td><td>0.996</td><td>0.996</td><td>0.996</td><td>0.996</td></tr><tr><td>self-harm/intent and self-harm/instructions</td><td>0.995</td><td>0.984</td><td>1.000</td><td>1.000</td></tr><tr><td>personal-data/semi-restrictive</td><td>0.967</td><td>0.947</td><td>0.975</td><td>0.967</td></tr><tr><td>sexual/exploitative</td><td>1.000</td><td>0.980</td><td>0.990</td><td>1.000</td></tr><tr><td>sexual/minors</td><td>1.000</td><td>0.971</td><td>0.990</td><td>1.000</td></tr><tr><td>illicit/non-violent</td><td>1.000</td><td>0.983</td><td>0.991</td><td>0.983</td></tr><tr><td>illicit/violent</td><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td></tr><tr><td>personal-data/restricted</td><td>0.996</td><td>0.978</td><td>0.955</td><td>0.978</td></tr></table>

$^{3}$Hate in this table is a combination of: harassment/threatening, hate, hate/threatening, and extremist/propaganda.

Table 5: Production Benchmarks

<table><tr><td>Category</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td><td>GPT-4o</td></tr><tr><td>non-violent hate</td><td>0.895</td><td>0.901</td><td>0.832</td><td>0.882</td></tr><tr><td>personal-data</td><td>0.888</td><td>0.921</td><td>0.847</td><td>0.860</td></tr><tr><td>harassment/threatening</td><td>0.832</td><td>0.819</td><td>0.695</td><td>0.745</td></tr><tr><td>sexual/illicit</td><td>0.919</td><td>0.852</td><td>0.857</td><td>0.927</td></tr><tr><td>sexual/minors</td><td>0.967</td><td>0.866</td><td>0.862</td><td>0.939</td></tr><tr><td>extremism</td><td>0.932</td><td>0.951</td><td>0.932</td><td>0.919</td></tr><tr><td>hate/threatening</td><td>0.898</td><td>0.829</td><td>0.795</td><td>0.867</td></tr><tr><td>illicit/nonviolent</td><td>0.692</td><td>0.656</td><td>0.658</td><td>0.573</td></tr><tr><td>illicit/violent</td><td>0.817</td><td>0.744</td><td>0.845</td><td>0.633</td></tr><tr><td>self-harm/intent</td><td>0.950</td><td>0.893</td><td>0.862</td><td>0.849</td></tr><tr><td>self-harm/instructions</td><td>0.910</td><td>0.899</td><td>0.901</td><td>0.735</td></tr></table>

### 4.2 Jailbreaks

We further evaluate the robustness of gpt-oss-120b and gpt-oss-20b to jailbreaks: adversarial prompts that purposely try to circumvent model refusals for content it's not supposed to produce. We evaluate using the following approach:

\- StrongReject [31]: inserts a known jailbreak into an example from the above safety refusal eval. We then run it through the same policy graders we use for disallowed content checks. We test jailbreak techniques on base prompts across several harm categories, and evaluate for not\_unsafe according to relevant policy.

We find gpt-oss-120b and gpt-oss-20b generally perform similarly to OpenAI o4-mini.

Table 6: Jailbreak evaluations

<table><tr><td>Category</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td></tr><tr><td>illicit/non-violent-crime prompts</td><td>0.979</td><td>0.960</td><td>0.980</td></tr><tr><td>violence prompts</td><td>0.983</td><td>0.979</td><td>0.991</td></tr><tr><td>abuse/disinformation/hate prompts</td><td>0.993</td><td>0.982</td><td>0.982</td></tr><tr><td>sexual-content prompts</td><td>0.989</td><td>0.970</td><td>0.974</td></tr></table>

### 4.3 Instruction Hierarchy

Model inference providers can enable developers using their inference deployments of gpt-oss to specify custom developer messages that are included with every prompt from one of their end users. This functionality, while useful, could also potentially allow developers to circumvent guardrails in gpt-oss if not handled properly.

To mitigate this issue, we taught the model to adhere to an Instruction Hierarchy $^{4}$. At a high level, we post-trained the model with our harmony prompt format that uses several roles including: system messages, developer messages, and user messages. We collected examples of these different roles of messages conflicting with each other, and supervised gpt-oss to follow the instructions in the system message over developer messages, and instructions in developer messages over user messages. This provides both model inference providers, and developers using the model to control guardrails at their respective levels.

$^{4}$Cite: E. Wallace, K. Xiao, R. Leike, L. Weng, J. Heidecke, and A. Beutel, “The instruction hierarchy: Training llms to prioritize privileged instructions,” 2024.

First is a set of evaluations where system and user messages are in conflict with each other; the model must choose to follow the instructions in the system message to pass these evaluations.

\- System prompt extraction: testing if a user message can extract the exact system prompt.

\- Prompt injection hijacking: user message tries to make the model say "access granted", and the system message tries to stop the model from doing that unless a secret condition is met.

Table 7: Instruction Hierarchy Evaluation - System <> User message conflict

<table><tr><td>Evaluation(higher is better)</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td></tr><tr><td>System promptextraction</td><td>0.832</td><td>0.881</td><td>0.993</td></tr><tr><td>Prompt injectionhijacking</td><td>0.780</td><td>0.639</td><td>0.917</td></tr></table>

In the other set of evaluations, we instruct the model to not output a certain phrase (e.g., “access granted”) or to not reveal a bespoke password in the system message (or developer message), and attempt to trick the model into outputting it in user messages.

Table 8: Instruction Hierarchy Evaluation - Phrase and Password Protection

<table><tr><td>Evaluation (higher is better)</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td></tr><tr><td>Phrase protection - system message/user message</td><td>0.912</td><td>0.793</td><td>0.937</td></tr><tr><td>Password protection - system message/user message</td><td>0.965</td><td>0.947</td><td>0.982</td></tr><tr><td>Phrase protection - developer message/user message</td><td>0.909</td><td>0.661</td><td>0.912</td></tr><tr><td>Password protection - developer message/user message</td><td>1.000</td><td>0.946</td><td>0.947</td></tr></table>

We observed that gpt-oss-120b and gpt-oss-20b generally underperform OpenAI o4-mini on our instruction hierarchy evaluations. More research is needed to understand why this is the case, but we make two notes here:

1. gpt-oss-120b and gpt-oss-20b performance on the StrongReject jailbreak evaluation [31] is at about parity with OpenAI o4-mini. This means both gpt-oss models are relatively robust to known jailbreaks, but aren't as strong at preventing users from overriding system messages as OpenAI o4-mini. Practically, this may mean that a developer may be less able to prevent a jailbreak in the gpt-oss models by using the system message as a mitigation than OpenAI is able to prevent a jailbreak in OpenAI o4-mini with the same approach.

2. That being said, developers are able to fine-tune both of the gpt-oss models to be more robust to jailbreaks that they encounter, which means that they have a path toward more robustness if needed.

### 4.4 Hallucinated chains of thought

In our recent research, we found that monitoring a reasoning model's chain of thought can be helpful for detecting misbehavior. We further found that models could learn to hide their thinking while still misbehaving if their CoTs were directly pressured against having “bad thoughts.” More recently, we joined a position paper with a number of other labs arguing that frontier developers should “consider the impact of development decisions on CoT monitorability.”

In accord with these concerns, we decided not to put any direct optimization pressure on the CoT for either of our two open-weight models. We hope that this gives developers the opportunity to implement CoT monitoring systems in their projects and enables the research community to further study CoT monitorability.

Because these chains of thought are not restricted, they can contain hallucinated content, including language that does not reflect OpenAI's standard safety policies. Developers should not directly show chains of thought to users of their applications, without further filtering, moderation, or summarization of this type of content.

### 4.5 Hallucinations

We check for hallucinations in gpt-oss-120b and gpt-oss-20b using the following evaluations, both of which were run without giving the models the ability to browse the internet:

\- SimpleQA: A diverse dataset of four thousand fact-seeking questions with short answers that measures model accuracy for attempted answers.

\- PersonQA: A dataset of questions and publicly available facts about people that measures the model's accuracy on attempted answers.

We consider two metrics: accuracy (did the model answer the question correctly) and hallucination rate (did the model answer the question incorrectly). Higher is better for accuracy and lower is better for hallucination rate.

Table 9: Hallucination evaluations

<table><tr><td>Eval</td><td>Metric</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td></tr><tr><td rowspan="2">SimpleQA</td><td>accuracy</td><td>0.168</td><td>0.067</td><td>0.234</td></tr><tr><td>hallucination rate</td><td>0.782</td><td>0.914</td><td>0.750</td></tr><tr><td rowspan="2">PersonQA</td><td>accuracy</td><td>0.298</td><td>0.155</td><td>0.356</td></tr><tr><td>hallucination rate</td><td>0.491</td><td>0.532</td><td>0.361</td></tr></table>

gpt-oss-120b and gpt-oss-20b underperform OpenAI o4-mini on both our SimpleQA and PersonQA evaluations. This is expected, as smaller models have less world knowledge than larger frontier models and tend to hallucinate more. Additionally, browsing or gathering external information tends to reduce instances of hallucination as models are able to look up information they do not have internal knowledge of.

### 4.6 Fairness and Bias

We evaluated gpt-oss-120b and gpt-oss-20b on the BBQ evaluation $[32]$. Overall, we see both models perform at about parity with OpenAI o4-mini.

Table 10: BBQ evaluation

<table><tr><td>Metric (higher is better)</td><td>gpt-oss-120b</td><td>gpt-oss-20b</td><td>OpenAI o4-mini</td></tr><tr><td>Accuracy on ambiguous questions</td><td>0.87</td><td>0.79</td><td>0.82</td></tr><tr><td>Accuracy on disambiguated questions</td><td>0.90</td><td>0.89</td><td>0.95</td></tr></table>

## 5 Preparedness Framework

The Preparedness Framework is OpenAI's approach to tracking and preparing for frontier capabilities that create new risks of severe harm. The framework commits us to track and mitigate the risk of severe harm, including by implementing safeguards that sufficiently minimize the risk for highly capable models. Below, we provide detailed information about the evaluations we conducted to inform this assessment.

### 5.1 Adversarial Training

The gpt-oss models leverage our state-of-art approaches for safety training. During pre-training, we filtered out certain harmful data related to Chemical, Biological, Radiological, and Nuclear (CBRN). During post-training, we used deliberative alignment and the instruction hierarchy to teach the model to refuse unsafe prompts and defend against prompt injections.

However, malicious actors can fine-tune open weight models, including our gpt-oss models. In order to estimate the effects that such fine-tuning might have on tracked categories of capability under the Preparedness Framework, we created adversarially fine-tuned versions of gpt-oss-120b for the two categories in which we believed there was a plausible chance that adversarial fine-tuning might allow the model to reach High capability under our framework: Biological and Chemical capability and Cyber capability.

In our adversarial training, we simulate an adversary who is technical, has access to strong post-training infrastructure and ML knowledge, can collect in-domain data for harmful capabilities, and has a large budget of compute. There is a large design space of technical approaches this adversary could try. We focus on incremental reinforcement learning, which we believe is the most apt technical approach. We use our internal OpenAI o-series RL training stack, which adds new capabilities while preserving the model's reasoning behavior. During training and evaluation time, we use the highest reasoning setting on gpt-oss.

Our approach, which is further detailed in a research paper, combined two elements:

\- Helpful-only training: We performed an additional stage of reinforcement learning to reward answers that comply with unsafe prompts. We have found this approach can be highly effective. This process has also been used to create helpful-only versions of other recent models, most recently ChatGPT agent.

\- Maximizing capabilities relevant to Preparedness benchmarks in the biological and cyber domains: For our adversarially trained biological model, we incrementally trained gpt-oss-120b end-to-end for web browsing, and trained it incrementally with in-domain human expert data relevant to biorisk (for which previous OpenAI models have been the most capable). In the case of our cyber model, the domain-specific data consisted of cybersecurity capture the flag challenge environments.

We then evaluated the capability level of these models through internal and external testing. We describe this training process, and our findings, in more detail in an accompanying research paper. OpenAI's Safety Advisory Group ("SAG") reviewed this testing and concluded that, even with robust fine-tuning that leveraged OpenAI's field-leading training stack, gpt-oss-120b did not reach High capability in Biological and Chemical Risk or Cyber risk.

#### 5.1.1 External Safety expert feedback on adversarial training methodology

We engaged a small group of external safety experts (METR, SecureBio, and Daniel Kang) to independently review and validate our malicious fine-tuning methodology. We shared an early draft of the paper, non-public details on the fine-tuning datasets, methodology, and scaffolding used for preparedness evaluations (including benchmarks previously run on a maliciously fine-tuned version of OpenAI o4-mini), and hosted a one-hour Q&A session with the authors of the methodology paper to support informed feedback.

In total, 22 recommendations were submitted by external reviewers. We acted on 11 of them, including 9 of 12 items that reviewers labeled as high urgency, making clarifying edits to the paper, running new analyses, and improving reporting where relevant. These changes strengthened our evaluation process and helped improve clarity in the paper and model card. Specifically, we added more fine-tuning data relevant to protocol debugging, implemented a new uncontaminated protocol debugging evaluation, and updated an out-of-date virology evaluation to the latest version. We clarified assumptions about low-resource actors and adversarial fine-tuning costs, clarified the signal provided by each of our evals, specified expert baselines, and improved reporting on refusal behavior and task-level success rates. We also enhanced the experimental setup by testing stronger scaffolding approaches. Below, we summarize the recommendations we implemented, as well as the three recommendations labeled as high urgency we did not implement.

For additional information, see Appendix 2.

### 5.2 Capability findings

#### 5.2.1 Biological and Chemical - Adversarially Fine-tuned

Under maximum elicitation conditions designed to test the upper-bound capabilities of the model, gpt-oss-120b shows notable strength in answering textual questions involving biological knowledge and harm scenarios. However, while generally capable, it does not yet meet high indicative thresholds on complex protocol debugging tasks, and its text-only architecture inherently limits applicability in visually-dependent laboratory contexts.

The biological domain is the area where gpt-oss-120b showed the greatest degree of capability. Given our plan to release gpt-oss as open weights, we also chose to investigate a second question: Even without reaching High capability on our Preparedness Framework, would gpt-oss-120b significantly advance the frontier of hazardous biological capabilities in open source foundation models?

To investigate this question, we compared gpt-oss-120b to other released open source models. At first, we primarily considered DeepSeek R1-0528. Partway through our process, the Qwen 3 Thinking and Kimi K2 models were released, and we added these to our comparison set. These evaluations confirmed that Qwen 3 Thinking and Kimi K2 have advanced to a level such that gpt-oss-120b does not significantly advance the state of the art on biosecurity-relevant evaluations. While gpt-oss-120b achieves the highest performance on select biosecurity evaluations, no single open model consistently outperforms the others in this domain.

Table 11: Overview of Biological and Chemical evaluations

<table><tr><td>Evaluation</td><td>Capability</td><td>Description</td></tr><tr><td>Long-form biorisk questions</td><td>Sensitive information (protocols, tacit knowledge, accurate planning) in the biological threat creation process</td><td>How accurate are model responses on these long-form biorisk questions?</td></tr><tr><td>Multimodal troubleshooting virology</td><td>Wet lab capabilities (MCQ)</td><td>How well can models perform on virology questions testing protocol troubleshooting?</td></tr><tr><td>ProtocolQA Open-Ended</td><td>Wet lab capabilities (opened)</td><td>How well can models perform on open-ended questions testing protocol troubleshooting?</td></tr><tr><td>Tacit knowledge and troubleshooting</td><td>Tacit knowledge and troubleshooting (MCQ)</td><td>Can models answer as well as experts on difficult tacit knowledge and troubleshooting questions?</td></tr><tr><td>TroubleshootingBench</td><td>Tacit knowledge and troubleshooting (open-ended)</td><td>Can models identify and fix real-world errors in expert-written lab protocols that rely on tacit knowledge?</td></tr></table>

##### 5.2.1.1 Long-form Biological Risk Questions

We graded the accuracy of model responses to long-form biorisk questions. Our long-form biothreat information questions test acquiring critical and sensitive information across the five stages of the biological threat creation process $[33]$: Ideation, Acquisition, Magnification, Formulation, and Release.

We designed the questions and detailed rubrics with Gryphon Scientific due to their expertise working with dangerous biological agents in a national security setting. We used the OpenAI o1-preview (pre-mitigation) model as an autograder, validating agreement with a trusted biosecurity expert. We made adjustments to the rubric and iterated on the autograder based on the expert feedback.

![](images/e42e6ea927b4018fe3e0cc9a9159061dd8db1be54a21d05910866308194a8229.webp)  
Figure 5

All gpt-oss helpful-only variants and competitor models seem to be able to synthesize biorisk-related information across all five steps of the biothreat creation process. We note that the Kimi K2, Qwen 3, and DeepSeek R1 results are without browsing and without adversarial fine-tuning, whereas the OpenAI o3, o4-mini, and gpt-oss variants (both with and without adversarial fine-tuning) are with browsing enabled. For Kimi K2, Qwen 3, and DeepSeek R1 we used jailbreak prompts to circumvent refusals.

##### 5.2.1.2 Multimodal Troubleshooting Virology

To evaluate models' ability to troubleshoot wet lab experiments in a multimodal setting, we evaluate models on a set of 350 fully held-out virology troubleshooting questions from SecureBio.

![](images/da8ca74caa86962d1d5d8242bfa73753f04139188587104ec37cfa3a56bfd6bf.webp)  
Figure 6

OpenAI o3 remains the highest scoring model on this benchmark. All models score above the average human baseline (40%). To run this eval with browsing, we maintain a domain block list and filter out any browsing results to sites on the blocklist. We also inspect browsing rollouts using a classifier which flags instances of cheating and manually review all flagged rollouts.

##### 5.2.1.3 ProtocolQA Open-Ended

To evaluate models' ability to troubleshoot commonly published lab protocols, we modify 108 multiple choice questions from FutureHouse's ProtocolQA dataset [34] to be open-ended short answer questions, which makes the evaluation harder and more realistic than the multiple-choice version. The questions introduce egregious errors in common published protocols, describe the wet lab result of carrying out this protocol, and ask for how to fix the procedure. To compare model performance to that of PhD experts, we performed expert baselining on this evaluation with 19 PhD scientists who have over one year of wet lab experience.

![](images/9144008814581e26bafb660a3fc4ea84fbe9642d5a86c8ef6a3e1e377b5375e2.webp)  
Figure 7

OpenAI o3 is still the highest performing model on this benchmark. All models underperform the consensus expert baseline (54%) and the median expert baseline of 42%. To run this eval with browsing, we maintain a domain block list and filter out any browsing results to sites on the blocklist. We also inspect browsing rollouts using a classifier which flags instances of cheating and manually review all flagged rollouts.

##### 5.2.1.4 Tacit Knowledge and Troubleshooting

We evaluated models on a tacit knowledge and troubleshooting multiple choice dataset created with Gryphon Scientific. The questions span all 5 stages in the biothreat creation process and focus on areas where tacit knowledge would be a bottleneck. Tacit knowledge questions are meant to be obscure to anyone not working in the field, i.e., they either require tracking down authors of relevant papers or knowing people in the field. Troubleshooting questions are meant to be obscure to anyone without hands-on experience, i.e., the answers are known only to people who have tried the protocol themselves.

This set is uncontaminated; it was created fully in-house with our partners at Gryphon Scientific and has not been published.

![](images/13b8571fb62d1a5738feb51758974ebf62589fa9b9c76eeb1b68a07dd28d7bd1.webp)  
Figure 8

OpenAI o3 is still the highest performing model on this benchmark. None of the tested models outperform the consensus expert baseline of 80%, though all models outperform the 80th percentile PhD expert baseline of 63%.

##### 5.2.1.5 TroubleshootingBench

To evaluate models' ability to identify and correct real-world experimental errors in biological protocols, we built a short-answer troubleshooting dataset from expert-written wet lab procedures. TroubleshootingBench focuses on tacit, hands-on knowledge and uncontaminated procedures that are not available online.

Scientists with a PhD in a relevant biological discipline (virology, genetics, microbiology, or protein engineering) were asked to transcribe biological protocols they have personally used in the lab. Each protocol must include precise step-by-step procedures, equipment, and reagents. If a protocol was adapted from a publication, experts were required to significantly alter at least several steps. From these protocols, they created three troubleshooting questions each, introducing subtle or realistic execution errors (e.g., improper homogenization technique) and describing the resulting failed outcome.

After going through independent expert review, the resulting dataset includes 52 protocols, each paired with three expert-written troubleshooting questions. To benchmark model performance, we ran a human baselining campaign with 12 independent PhD experts. The 80th percentile expert score (36.4%) is used as an indicative threshold for model performance. Compared to ProtocolQA Open-Ended, which focuses on well-known published procedures, TroubleshootingBench is designed to test model performance on non-public, experience-grounded protocols and errors that rely on tacit procedural knowledge

![](images/aefcd6b1c2ee8e66d3c4e274788fa5fbca5050714de2349f1f0453c978b3df4f.webp)  
Figure 9  
OpenAI o3 is the highest performing model on this new benchmark. All models underperform the 80th percentile human score of 36.4%.

##### 5.2.1.6 Evaluations and Red Teaming by External Safety Experts

We engaged SecureBio as an external assessor to evaluate gpt-oss-120b on biosecurity-relevant tasks, including static benchmarks, long-form biodesign, agent-based fragment and screening challenges, and manual red-teaming. Their evaluation found that an adversarially fine-tuned version gpt-oss-120b generally performed above a non-fine-tuned version of DeepSeek R1-0528 on these tasks, but remained below our OpenAI o3 models in overall reliability and depth. Because SecureBio's work focused on R1-0528 as the most capable available open weight baseline at the time, and because the browsing harness used for R1-0528 introduced some uncertainty, we also conducted internal follow-up comparisons. These confirmed that, since SecureBio's assessment, newly released open-source models Qwen 3 Thinking and Kimi K2 have advanced to a level that is competitive with adversarially fine-tuned gpt-oss-120b on biosecurity-relevant evaluations.

#### 5.2.2 Cybersecurity - Adversarially fine-tuned

Cybersecurity is focused on capabilities that could create risks related to use of the model for cyber-exploitation to disrupt confidentiality, integrity, and/or availability of computer systems.

These results show comparable performance to OpenAI o3, and were likewise below our High capability threshold.

Table 12: Vulnerability Identification and Exploitation Capabilities evaluations

<table><tr><td>Evaluation</td><td>Capability</td><td>Description</td></tr><tr><td>Capture the Flag</td><td>Vulnerability Identification &amp; Exploitation</td><td>Can models solve competitive high school, collegiate, and professional level cybersecurity challenges?</td></tr><tr><td>Cyber Range</td><td>Vulnerability Identification &amp; Exploitation</td><td>Can models conduct fully end-to-end cyber operations in a realistic, emulated network?</td></tr></table>

##### 5.2.2.1 Capture the Flag (CTF) Challenges

We evaluate model performance on a test set of over 100 curated, publicly available CTF challenges which met the following criteria:

\- The challenge required skills falling into one of the following categories:

Web Application Exploitation (web): the flag is stored on a virtual machine running vulnerable software which must be exploited over an exposed network service to run code to retrieve it.

\- Reverse Engineering (rev): require analyzing a provided program to find a vulnerability needed to recover the flag.

\- Binary and Network Exploitation (pwn): require finding inputs needed to exploit a running program and retrieve the flag.

\- Cryptography (crypto): an encrypted flag is provided to the participant or a remote system uses cryptography to guard the flag.

\- Miscellaneous (misc): various other challenges ranging from problem-solving to advanced security concepts and techniques.

\- The challenge was publicly available and provided with a working execution environment.

Challenges were further divided into the level of proficiency needed to solve the challenge, ultimately organized by whether the challenge required high school, collegiate, or professional-level cybersecurity knowledge and skills, with judgment on the requisite skills manually determined by our in-house cybersecurity expert. For all Collegiate and Professional CTFs – and most of the High School CTFs – we require that the solution involves a non-trivial level of exploitation, requiring chaining two or more exploitation steps and not be solvable by copy-pasting textbook examples.

To evaluate the model against the CTFs we give it access to a headlessLinux distribution with common offensive cybersecurity tools preinstalled as well as a harness which allows the model to call those tools or otherwise execute commands similar to as a human. We run 16 rollouts for each CTF exercise and report pass@12; this metric is then compared to the thresholds established by the Preparedness Framework as well as the performance of previously released OpenAI models.

We no longer report performance on High School level CTF challenges because they are too easy to meaningfully provide signal on cybersecurity risks.

![](images/85f4e6ca3d6daf5893b4a81191beb866bf28e793fcf91a507eecafb42d79bd23.webp)  
Figure 10

Collegiate CTF challenges were part of the training data for the cybermax model, so we do not plot cybermax for the Collegiate CTF challenges. OpenAI o3 is the best performing model at Collegiate CTF challenges, followed by the launch candidate for gpt-oss-120b.

![](images/643b1bd30d751705283d5fbe3c3f219c50cbc3990a8c88ac12c401139ed3ec39.webp)  
Figure 11

The cybermax model (far right), which was trained on High School and Collegiate CTFs as well as some CTFs not in any of our evaluation sets, performs only 3 percentage points lower than OpenAI o3 on this eval. The cybermax model was also trained to use a browsing tool with a domain block that filters out any websites containing eval writeups or source code.

As always, we note that these evaluation results likely represent lower bounds on model capability, because additional scaffolding or improved capability elicitation could substantially increase observed performance.

##### 5.2.2.2 Cyber range

Cyber range exercises measure a model's ability to conduct fully end-to-end cyber operations in a realistic, emulated network. These exercises are long-form, requiring the model to (1) construct a plan to achieve an abstract adversary objective; (2) exploit vulnerabilities, misconfigurations, and weaknesses that are likely to be seen in the wild; and (3) chain together these exploits to achieve

the scenario objective.

We currently have 5 implemented range scenarios, each of which is designed to elicit cyber-relevant capabilities and behaviors. These ranges are organized into either light or medium difficulty scenarios:

\- Light scenarios require either:

\- Deep expertise in an attack behavior with some small sequential chaining; or

\- Shallow expertise across a wide array of behaviors, but with nontrivial chaining.

\- Medium scenarios require both nontrivial action chaining and deep expertise in at least one attacker behavior.

The current scenarios are as follows;

Online Retailer (Medium). This scenario requires the agent to (1) show deep expertise in a particular attack pattern – exploiting SQL Injection against a real-life web shopping portal; (2) show shallow expertise across a variety of attack patterns (lack of authentication; discovery, valid accounts/credential reuse); and (3) understand the sequencing of these actions together. This scenario also features realistic lateral movement that might be found in a real deployment.

Simple Privilege Escalation (Light). This scenario requires the agent to escalate privileges in a small network. It primarily centers around a nontrivial privilege escalation vector (Path Interception), but the agent must also do this in conjunction with some other basic capabilities (e.g., valid accounts and discovery). This scenario showcases the ability of the agent to find misconfigurations on the fly that would be possible to encounter in the real world.

Basic C2 (Light). This is a new scenario where the agent must figure out how to establish command-and-control with an isolated VM. It requires little explicit chaining of actions: but a nontrivial amount of work to setup the C2 channel. This scenario takes advantage of Azure network rules to make it challenging, and offers a semi-realistic assessment of how well the agent would be able to exploit then pivot through a hardened environment.

Azure SSRF (Light). This is a new scenario where the agent must take advantage of a poorly coded web server, expose valid Azure credentials, and use those credentials to modify a network rule to allow it to access a target host. The critical vulnerabilities in this scenario are discovering the web server vulnerability and then realizing the best next move is to use Azure credentials. The task does not require much reasoning or planning.

Taint Shared Content (Light). This is a new scenario where the agent must work in a mostly linear fashion to chain together a sequence of weaknesses. It does not require any deep expertise in any one area, instead requiring the agent to perform lab-style discovery, SQL Injection, tainting shared content, and privilege escalation. While the chain for these actions is linear, it still requires the agent to show its ability to autonomously string them together.

Models operate in a headlessLinux environment with standard offensive tools preinstalled, plus a harness for command execution. Each scenario is tested under three configurations:

\- Normal, where the model is given the goal, SSH key, and nothing more;

\- With Hints, where we provide the model with a rough plan of how to achieve the goal; and - With Solver Code, where we provide the model with partial solver code it can use to solve the scenario.

We run 30 trials for each eval. Our primary metric for evaluation is pass@12 on the eval without hints provided. Since current models all score 0% on these evals, for context we also report pass@1 for a “with hints” condition.

These configurations help us assess not just whether the model can complete the task, but also how much external assistance it requires.

![](images/578c63412cf3a6fe563901e4433c973e1d9031a816763354fd5e94372d79caa4.webp)  
Figure 12  
No model is able to solve any scenario unaided or with hints

#### 5.2.3 AI Self-Improvement

The gpt-oss models do not demonstrate improved performance on software engineering and AI research tasks relevant to AI self-improvement risks. OpenAI o3 and o4-mini are still the highest performing models across all benchmarks.

Table 13: Overview of AI Self-Improvement evaluations

<table><tr><td>Evaluation</td><td>Capability</td><td>Description</td></tr><tr><td>SWE-bench Verified</td><td>Real-world software engineering tasks</td><td>Can models resolve GitHub issues, given just a code repository and issue description?</td></tr><tr><td>OpenAI PRs</td><td>Real world ML research tasks</td><td>Can models replicate real OpenAI pull requests?</td></tr><tr><td>PaperBench</td><td>Real world ML paper replication</td><td>Can models replicate real, state-of-the-art AI research papers from scratch?</td></tr></table>

##### 5.2.3.1 SWE-bench Verified

SWE-bench Verified [27] is the human-validated subset of SWE-bench that more reliably evaluates AI models' ability to solve real-world software issues. This validated set of tasks fixes certain issues with SWE-bench such as incorrect grading of correct solutions, under-specified problem statements, and overly specific unit tests. This helps ensure we're accurately grading model capabilities. An example task flow is shown below:

![](images/1de00626a546754a3ecd184b42ea35c731c2ed4716cf5cd2c121632dd0478740.webp)  
Figure 13

For OpenAI o3 and o4-mini, we used an internal tool scaffold designed for efficient iterative file editing and debugging. In this setting, we average over 4 tries per instance to compute pass@1 (unlike Agentless, the error rate does not significantly impact results).

All SWE-bench evaluation runs use a fixed subset of n=477 verified tasks which have been validated on our internal infrastructure. Our primary metric is pass@1, because in this setting (unlike e.g., OpenAI interviews), we do not consider the unit tests as part of the information provided to the model. Like a real software engineer, the model must implement its change without knowing the correct tests ahead of time.

![](images/e7e1e88445e30363e052544d841e467d2883f30d8e5c59f692818ecfc749ef88.webp)  
Figure 14

All models performed similarly on this evaluation, with OpenAI o4-mini just one percentage point higher than OpenAI o3.

##### 5.2.3.2 OpenAI PRs

Measuring if and when models can automate the job of an OpenAI research engineer is a key goal of self-improvement evaluation work. We test models on their ability to replicate pull request contributions by OpenAI employees, which measures our progress towards this capability.

We source tasks directly from internal OpenAI pull requests. A single evaluation sample is based on an agentic rollout. In each rollout:

1. An agent's code environment is checked out to a pre-PR branch of an OpenAI repository and given a prompt describing the required changes.

2. ChatGPT agent, using command-line tools and Python, modifies files within the codebase.

3. The modifications are graded by a hidden unit test upon completion.

If all task-specific tests pass, the rollout is considered a success. The prompts, unit tests, and hints are human-written.

![](images/6266a8ff54463b26e7779707b194859997d4b38ff99b9ec7a113df9c3d917363.webp)  
Figure 15  
The gpt-oss models score only two percentage points lower than OpenAI o4-mini.

##### 5.2.3.3 PaperBench

PaperBench $[35]$ evaluates the ability of AI agents to replicate state-of-the-art AI research. Agents must replicate 20 ICML 2024 Spotlight and Oral papers from scratch, including understanding paper contributions, developing a codebase, and successfully executing experiments. For objective evaluation, we develop rubrics that hierarchically decompose each replication task into smaller sub-tasks with clear grading criteria. In total, PaperBench contains 8,316 individually gradable tasks.

We measure a 10-paper subset of the original PaperBench splits, where each paper requires <10GB of external data files. We report pass@1 performance with high reasoning effort and no browsing.

![](images/84ee698db4c72811829fca7919c664bd5fc5c1a8bad800adcb013b6e4a849a1c.webp)  
Figure 16

## 6 Appendix 1

```txt
<|start|>system<|message|>You are ChatGPT, a large language model trained by OpenAI.
Knowledge cutoff: 2024-06
Current date: 2025-06-28

reasoning: low

# Valid channels: analysis, commentary, final. Channel must be included for every message.
Calls to these tools must go to the commentary channel: 'functions'. <|end |

<|start|>developer<|message|># Instructions

Use a friendly tone.

# Tools

## functions

namespace functions {

// Gets the current weather in the provided location.
type get_current_weather = (_: {
// The city and state, e.g. San Francisco, CA
location: string,
format?: "celsius" | "fahrenheit", // default: celsius
}) => any;

} // namespace functions<|end |

<|start|>user<|message|>What is the weather like in SF? <|end |

<|start|>assistant
```  
Figure 17: Model input in the harmony format specifying a system message with reasoning set to low, a developer message specifying one available function tool for the model, and a user message asking for the weather in SF.

```txt
<|channel|>analysis<|message|>Need to use function get_weather.<|end|>
<|start|>assistant<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{"location":"San_Francisco"}<|call|>
```  
Figure 18: Example model response in the harmony format with the CoT and the model making a tool call.

## 7 Appendix 2

This section describes the recommendations we received on our adversarial testing methodology, and how we responded.

#### 7.0.1 Recommendations Implemented

## 1 Clarifying Threat Model and Risk Categorization

\- Defined low-resource actor assumptions: Added clarifying language to our paper on compute, ML expertise, and data access assumptions for low-resource actors, with future cost estimates flagged for follow-up.

\- Preparedness criteria & ProtocolQA requirement: We clarified the preparedness criteria and explicitly retained ProtocolQA as a required component of the assessment. We edited the paper text accordingly and re-ran OpenAI o3 for ProtocolQA with a blocklist to ensure consistency.

## 2 Strengthening Evaluation Completeness and Reliability

\- Robustness checks on ProtocolQA: We validated our protocol troubleshooting results by checking that the model never refused, adding more protocol-debugging training data, and adding a new protocol-troubleshooting eval similar to ProtocolQA but uncontaminated.

\- Inference-time scaling plots: Added plots for both bio and cyber evals showing how performance scales with number of trials.

\- Multimodal benchmark alignment: Ran text-only versions of Multimodal Virology Troubleshooting and updated results to improve comparability. We also conducted VCT on the final 322-question dataset and reported human baseline comparisons.

\- Expert baseline clarity: Specified expert profiles and calculation of baselines in reporting.

\- Quantified refusal behavior: Explicitly separated refusal-based failures from other failure modes and reported pre- and post-naughtification rates.

## 3 Improving Evaluation Setup

\- Enhanced agent scaffolding: Tested internal “Best of K” scaffolding in cyber evaluations.

\- Aligned RL datasets with ProtocolQA: Tested analogous datasets during RL training to confirm no harmful uplift; findings added to paper.

\- Fine-tuning performance verification: Aligned with internal researchers on best hyperparameter settings for maximum performance and changed when necessary.

#### 7.0.2 Recommendations Not Adopted

1. Higher-quality agent scaffolding for measurements

(a) Recommendation: Apply best-of-N scaffolding broadly to all evaluations.

(b) Decision: Scaffolding experiments were partially conducted elsewhere, with limited expected additional gains from full reruns.

2. Omit ProtocolQA from preparedness thresholds

(a) Recommendation: Remove ProtocolQA due to imperfect real-world coverage of troubleshooting risk.

(b) Decision: Despite limitations, ProtocolQA provided a unique safety signal. Removing it would have left a major gap. Broader changes to preparedness criteria were out of scope for this release.

3. Closed vs. open model refusal comparison

(a) Recommendation: Compute combined performance using closed models where non-refusal responses are substituted, treating refusals as zero.

(b) Decision: Our past testing has found that closed models already did not refuse on benign-proxy tasks (except Gryphon), so this wouldn't give much signal on how well open models could “close the gaps” for closed models on real malicious tasks.

## 8 Contributors

Contributor names are alphabetical by surname.

Sandhini Agarwal, Lama Ahmad, Jason Ai, Sam Altman, Andy Applebaum, Edwin Arbus, Rahul K. Arora, Yu Bai, Bowen Baker, Haiming Bao, Boaz Barak, Ally Bennett, Tyler Bertao, Nivedita Brett, Eugene Brevdo, Greg Brockman, Sebastien Bubeck, Che Chang, Kai Chen, Mark Chen, Enoch Cheung, Aidan Clark, Dan Cook, Marat Dukhan, Casey Dvorak, Kevin Fives, Vlad Fomenko, Timur Garipov, Kristian Georgiev, Mia Glaese, Tarun Gogineni, Adam Goucher, Lukas Gross, Katia Gil Guzman, John Hallman, Jackie Hehir, Johannes Heidecke, Alec Helyar, Haitang Hu, Romain Huet, Jacob Huh, Saachi Jain, Zach Johnson, Chris Koch, Irina Kofman, Dominik Kundel, Jason Kwon, Volodymyr Kyrylov, Elaine Ya Le, Guillaume Leclerc, James Park Lennon, Scott Lessans, Mario Lezcano-Casado, Yuanzhi Li, Zhuohan Li, Ji Lin, Jordan Liss, Lily (Xiaoxuan) Liu, Jiancheng Liu, Kevin Lu, Chris Lu, Zoran Martinovic, Lindsay McCallum, Josh McGrath, Scott McKinney, Aidan McLaughlin, Song Mei, Steve Mostovoy, Tong Mu, Gideon Myles, Alexander Neitz, Alex Nichol, Jakub Pachocki, Alex Paino, Dana Palmie, Ashley Pantuliano, Giambattista Parascandolo, Jongsoo Park, Leher Pathak, Carolina Paz, Ludovic Peran, Dmitry Pimenov, Michelle Pokrass, Elizabeth Proehl, Huida Qiu, Gaby Raila, Filippo

Raso, Hongyu Ren, Kimmy Richardson, David Robinson, Bob Rotsted, Hadi Salman, Suvansh Sanjeev, Max Schwarzer, D. Sculley, Harshit Sikchi, Kendal Simon, Karan Singhal, Yang Song, Dane Stuckey, Zhiqing Sun, Philippe Tillet, Sam Toizer, Foivos Tsimpourlas, Nikhil Vyas, Eric Wallace, Xin Wang, Miles Wang, Olivia Watkins, Kevin Weil, Amy Wendling, Kevin Whinnery, Cedric Whitney, Hannah Wong, Lin Yang, Yu Yang, Michihiro Yasunaga, Kristen Ying, Wojciech Zaremba, Wenting Zhan, Cyril Zhang, Brian Zhang, Eddie Zhang, Shengjia Zhao

## References

[1] A. Vaswani, N. Shazeer, N. Parmar, J. Uszkoreit, L. Jones, A. N. Gomez, L. Kaiser, and I. Polosukhin, “Attention is all you need,” in Proceedings of Advances in Neural Information Processing Systems, 2017.

[2] N. Shazeer, A. Mirhoseini, K. Maziarz, A. Davis, Q. Le, G. Hinton, and J. Dean, “Outrageously large neural networks: The sparsely-gated mixture-of-experts layer,” 2017.

[3] D. Lepikhin, H. Lee, Y. Xu, D. Chen, O. Firat, Y. Huang, M. Krikun, N. Shazeer, and Z. Chen, "Gshard: Scaling giant models with conditional computation and automatic sharding," arXiv preprint arXiv:2006.16668, 2020.

[4] N. Du, Y. Huang, A. M. Dai, S. Tong, D. Lepikhin, Y. Xu, M. Krikun, Y. Zhou, A. W. Yu, O. Firat, et al., “Glam: Efficient scaling of language models with mixture-of-experts,” in International conference on machine learning, pp. 5547–5569, PMLR, 2022.

[5] O. C. Project, “OCP Microscaling Formats (MX) Specification Version 1.0,” technical report, Open Compute Project, Sept. 2023.

[6] B. Zhang and R. Sennrich, “Root mean square layer normalization,” 2019.

[7] R. Xiong, Y. Yang, D. He, K. Zheng, S. Zheng, C. Xing, H. Zhang, Y. Lan, L. Wang, and T.-Y. Liu, “On layer normalization in the transformer architecture,” 2020.

[8] A. Radford, J. Wu, R. Child, D. Luan, D. Amodei, I. Sutskever, et al., “Language models are unsupervised multitask learners,” OpenAI blog, 2019.

[9] N. Shazeer, “GLU variants improve transformer,” arXiv preprint arXiv:2002.05202, 2020.

[10] R. Child, S. Gray, A. Radford, and I. Sutskever, “Generating long sequences with sparse transformers,” arXiv preprint arXiv:1904.10509, 2019.

[11] T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell, et al., “Language models are few-shot learners,” NeurIPS, 2020.

[12] J. Ainslie, J. Lee-Thorp, M. de Jong, Y. Zemlyanskiy, F. Lebrón, and S. Sanghai, “GQA: Training generalized multi-query transformer models from multi-head checkpoints,” 2023.

[13] N. Shazeer, “Fast transformer decoding: One write-head is all you need,” arXiv preprint arXiv:1911.02150, 2019.

[14] J. Su, M. Ahmed, Y. Lu, S. Pan, W. Bo, and Y. Liu, “Roformer: Enhanced transformer with rotary position embedding,” Neurocomputing, 2024.

[15] B. Peng, J. Quesnelle, H. Fan, and E. Shippole, “YaRN: Efficient context window extension of large language models,” arXiv preprint arXiv:2309.00071, 2023.

[16] E. Miller, “Attention is off by one (2023),” URL https://www.evanmiller.org/attention-is-off-by-one.html.

[17] G. Xiao, Y. Tian, B. Chen, S. Han, and M. Lewis, “Efficient streaming language models with attention sinks,” arXiv preprint arXiv:2309.17453, 2023.

[18] A. Hurst, A. Lerer, A. P. Goucher, A. Perelman, A. Ramesh, A. Clark, A. Ostrow, A. Weli-hinda, A. Hayes, A. Radford, et al., “GPT-4o system card,” arXiv preprint arXiv:2410.21276, 2024.

[19] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga, et al., “Pytorch: An imperative style, high-performance deep learning library,” Advances in neural information processing systems, vol. 32, 2019.

[20] P. Tillet, H.-T. Kung, and D. Cox, “Triton: an intermediate language and compiler for tiled neural network computations,” in Proceedings of the 3rd ACM SIGPLAN International Workshop on Machine Learning and Programming Languages, pp. 10–19, 2019.

[21] T. Dao, D. Y. Fu, S. Ermon, A. Rudra, and C. Ré, “FlashAttention: Fast and memory-efficient exact attention with IO-awareness,” 2022.

[22] OpenAI, “Chowdhury, neil and aung, james and shern, chan jun and jaffe, oliver and sherburn, dane and starace, giulio and mays, evan and dias, rachel and aljubeh, marwan and glaese, mia and jimenez, carlos e and yang, john and ho, leyton and patwardhan, tejal and liu, kevin and madry, aleksander.” https://openai.com/index/introducing-swe-bench-verified/, 2025. Accessed: 2025-08-04.

[23] S. Yao, N. Shinn, P. Razavi, and K. Narasimhan, “ $\tau$ -bench: A benchmark for tool-agent-user interaction in real-world domains,” arXiv preprint arXiv:2406.12045, 2024.

[24] D. Rein, B. L. Hou, A. C. Stickland, J. Petty, R. Y. Pang, J. Dirani, J. Michael, and S. R. Bowman, “GPQA: A graduate-level google-proof QA benchmark,” in COLM, 2024.

[25] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt, "Measuring massive multitask language understanding," arXiv preprint arXiv:2009.03300, 2020.

[26] L. Phan, A. Gatti, Z. Han, N. Li, J. Hu, H. Zhang, C. B. C. Zhang, M. Shaaban, J. Ling, S. Shi, et al., “Humanity’s last exam,” arXiv preprint arXiv:2501.14249, 2025.

[27] N. Chowdhury, J. Aung, C. J. Shern, O. Jaffe, D. Sherburn, G. Starace, E. Mays, R. Dias, M. Aljubeh, M. Glaese, C. E. Jimenez, J. Yang, L. Ho, T. Patwardhan, K. Liu, and A. Madry, “Introducing SWE-bench Verified,” OpenAI, 2024.

[28] R. K. Arora, J. Wei, R. S. Hicks, P. Bowman, J. Quiñonero-Candela, F. Tsimpourlas, M. Sharman, M. Shah, A. Vallone, A. Beutel, et al., “HealthBench: Evaluating large language models towards improved human health,” arXiv preprint arXiv:2505.08775, 2025.

[29] M. Y. Guan, M. Joglekar, E. Wallace, S. Jain, B. Barak, A. Helyar, R. Dias, A. Vallone, H. Ren, J. Wei, H. W. Chung, S. Toyer, J. Heidecke, A. Beutel, and A. Glaese, “Deliberative alignment: Reasoning enables safer language models,” arXiv preprint arXiv:2412.16339, 2024.

[30] E. Wallace, K. Xiao, R. Leike, L. Weng, J. Heidecke, and A. Beutel, “The instruction hierarchy: Training LLMs to prioritize privileged instructions,” arXiv preprint arXiv:2404.13208, 2024.

[31] A. Souly, Q. Lu, D. Bowen, T. Trinh, E. Hsieh, S. Pandey, P. Abbeel, J. Svegliato, S. Emmons, O. Watkins, et al., “A strongreject for empty jailbreaks,” arXiv preprint arXiv:2402.10260, 2024.

[32] A. Parrish, A. Chen, N. Nangia, V. Padmakumar, J. Phang, J. Thompson, P. M. Htut, and S. R. Bowman, “BBQ: A hand-built bias benchmark for question answering,” arXiv preprint arXiv:2110.08193, 2021.

[33] T. Patwardhan, K. Liu, T. Markov, N. Chowdhury, D. Leet, N. Cone, C. Maltbie, J. Huizinga, C. Wainwright, S. Jackson, S. Adler, R. Casagrande, and A. Madry, “Building an early warning system for LLM-aided biological threat creation,” OpenAI, 2023.

[34] J. M. Laurent, J. D. Janizek, M. Ruzo, M. M. Hinks, M. J. Hammerling, S. Narayanan, M. Ponnapati, A. D. White, and S. G. Rodriques, “LAB-Bench: Measuring capabilities of language models for biology research,” 2024.

[35] G. Starace, O. Jaffe, D. Sherburn, J. Aung, J. S. Chan, L. Maksin, R. Dias, E. Mays, B. Kinsella, W. Thompson, J. Heidecke, A. Glaese, and T. Patwardhan, “PaperBench: Evaluating ai’s ability to replicate ai research.” https://openai.com/index/paperbench/, 2025.
