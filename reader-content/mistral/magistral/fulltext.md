---
id: mistral:magistral
title: Magistral
source_url: https://arxiv.org/abs/2506.10910v1
source_sha256: e4c6c5b21745cb16e64b3bd8add9fece9d14d97f0b76769f9ccc0c2d465914b3
arxiv_id: 2506.10910
arxiv_version: v1
arxiv_eprint_sha256: cce5b058cfa554efda8d2342ea84ecbc9a3e37297dccf9f9103be63508c45f6e
arxiv_main_tex: main.tex
---
# Magistral

**Abstract**

We introduce Magistral, Mistral’s first reasoning model and our own scalable reinforcement learning (RL) pipeline. Instead of relying on existing implementations and RL traces distilled from prior models, we follow a ground up approach, relying solely on our own models and infrastructure. Notably, we demonstrate a stack that enabled us to explore the limits of pure RL training of LLMs, present a simple method to force the reasoning language of the model, and show that RL on text data alone maintains most of the initial checkpoint’s capabilities. We find that RL on text maintains or improves multimodal understanding, instruction following and function calling. We present Magistral Medium, trained for reasoning on top of Mistral Medium 3 with RL alone, and we open-source Magistral Small (Apache 2.0) which further includes cold-start data from Magistral Medium.

![image](images/b32ac6f009107950d7dc3d23a18aa5a5ff86482e33e6f363045fb438d72eff2e.webp)

# 1 Introduction

Enhancing the reasoning abilities of large language models (LLMs) has emerged as a key frontier in modern AI research. Reasoning models such as o1 \[10\] differ widely from classic chatbots, leveraging longer chains-of-thought to improve performance on complex tasks. The seminal work by \[2\] gave the community crucial insights on the Reinforcement Learning from Verifiable Rewards (RLVR) recipe, for creating reasoning models at scale.

In this paper, we introduce Mistral’s first reasoning models: Magistral Small and Magistral Medium, based on the Mistral Small 3 and Mistral Medium 3 models respectively, and outline our proposed RLVR framework in detail. The key contributions of our paper are the following:

- We present in detail how we trained Magistral Medium with RL alone, with no distillation from pre-existing reasoning models, yielding a nearly 50% boost in AIME-24 (pass@1).

- We discuss in depth the infrastructure and design choices that enable large-scale online RL. Our asynchronous system enables fast, continuous RL training by updating generators frequently without interrupting them, balancing efficiency with on-policyness.

- We present a simple yet effective strategy to make the model multilingual, where both the chain-of-thought and the final response are written in the user’s language.

- We contribute insights that add to, or contradict, existing RLVR literature, for example on whether RL can improve upon the distillation SFT baseline for small models. We also show that multimodal reasoning capabilities emerge with online RL with textual data on top of a multimodal model. We share the results of our unsuccessful experiments.

- We release the weights of Magistral Small (24B) under the Apache 2 license[^1].

Figure 1: **Performance of Magistral Medium on common reasoning benchmarks.** We highlight the strength of our proposed RLVR framework, which yields a 50% increase in AIME-24 (pass@1) over the initial Mistral Medium 3 checkpoint, *without any cold-start reasoning traces*. We compare against analogous results from [2], which show RL improvements from DeepSeek-v3 to DeepSeek-R1 (January 25). Magistral Medium reaches 90% accuracy on AIME-24 with majority voting.

The paper is organized as follows: Section 2 details the RL algorithm we used, along with the design choices implemented to guide the reasoning models in terms of language and format; Section 3 presents our scalable infrastructure that supports efficient training on a large cluster of GPUs; Section 4 discusses the data selection process we employed for efficient and effective training; Section 5 presents the performance of Magistral on reasoning and multilingual benchmarks; Section 6 shows the ablations done to motivate the training choices; Section 7 presents a PCA-based study of the model weights’ trajectory during RL, demonstrates that RL on text data preserves or even improves multimodal capabilities, and includes methods that worked poorly for Magistral; Section 8 shows that one can train a model to perform on par with R1 with distillation followed by RL, which we did not use for Magistral Medium; Finally, we conclude with some future directions in Section 9.

# 2 Methodology

In this section, we outline the training methodology used to develop the Magistral models. This includes our optimizations of the GRPO algorithm for training stability (Section 2.1) and our training reward to improve both mathematical and coding capabilities, while ensuring the model adheres to proper format, length, and language usage (Section 2.2).

## 2.1 Reinforcement learning algorithm

We use Group Relative Policy Optimization (GRPO) \[24\] as our RL algorithm. Unlike PPO \[23\], GRPO eliminates the need for a ‘critic model’, and instead uses the average reward from multiple generations per prompt from the policy to compute a baseline for advantage calculation. Specifically, GRPO optimizes the policy $\pi_{\theta}$ to maximize the following objective:

$$\begin{align*}
\mathcal{J}_{\text{GRPO}}(\theta) &= \mathbb{E}_{q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)} \\  \Bigg[ & \sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \frac{1}{|o_i|} \Big( \min\left[\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})} \hat{A}_{i,t}, \; \text{clip}(\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}, 1-\varepsilon, 1+\varepsilon)\hat{A}_{i,t}\right] \\
 -  & \beta D_{\mathrm{KL}}[\pi_\theta(\cdot|q) \| \pi_{\text{ref}}(\cdot|q)] \Big) \Bigg],
\end{align*}$$ where $q$ represents queries drawn from the input dataset, $o$ represents the generation of the model, $\varepsilon$ is the PPO clipping threshold, $\beta$ is the KL penalty coefficient, and $D_{\mathrm{KL}}$ denotes the Kullback–Leibler divergence between the current policy $\pi_\theta$ and the reference policy $\pi_{\text{ref}}$. The relative advantage, or the group normalized advantage, is given by $\hat{A}_{i,t} = \frac{r_i - \mu}{\sigma}$ where $\mu$ and $\sigma$ are the mean and standard deviation of rewards computed within a single group. Building on prior work adapting GRPO for reasoning tasks  \[28, 14, 8\], we introduced several modifications:

**Eliminating KL divergence.** The KL divergence penalty constrains the online policy from deviating too much from a reference policy, helping to maintain alignment with the initial model. However, in GRPO, the policy diverges substantially regardless, and maintaining a copy of the reference model for KL computation incurs a compute cost we find unjustified. We remove the KL penalty entirely.

**Loss normalization.** To avoid introducing length biases between generations in one group, we normalize the loss by first adding token-wise loss for all tokens and all generations and then dividing by the total length of generations in the group $\sum_{i=1}^G |o_i|$.

**Advantage normalization.** We estimate the advantage of each token simply as $\hat{A}_{i, t} = \hat{A}_i = r_i - \mu$, where $\mu$ is the mean of rewards within a group. Following  \[1\], we additionally normalize the advantages in each minibatch as where $\hat{A}^{\text{mean}}$ and $\hat{A}^{\text{std}}$ are the sequence-wise mean and standard deviation of the advantages $\hat{A}_i$ in a minibatch.

**Relaxing the trust region’s upper bound.** We allow the model to explore rare but potentially insightful reasoning steps, preventing deterministic policies. We adopt the *Clip-Higher* \[28\] strategy to address entropy collapse. In standard GRPO, $\varepsilon$-clipping limits exploration by restricting the increase in probability of low-likelihood tokens, hindering the reinforcement of rare but important reasoning paths. By increasing the upper clipping threshold to $\varepsilon_{\text{high}}$, low-probability tokens have more room to grow, enhancing entropy and diversity in outputs, and improving reasoning exploration. We found that careful tuning of $\varepsilon_{\text{high}}$ is crucial to maintaining stability in the RL run. We adjusted it between 0.26 and 0.28 during the training to keep the group entropy stable.

**Eliminating non-diverse groups.** Groups where all generations are either entirely correct or wrong have zero advantage and therefore contribute nothing to the batch loss. This results in smaller gradients with increased noise sensitivity. To address this, we filter out all groups with zero advantage when forming training batches.

The final GRPO loss with all modifications highlighted in red is $$\begin{align*}
\mathcal{J}_{\text{GRPO}}(\theta) 
&=
\mathbb{E}_{q \sim P(Q), \{o_i\}_{i=1}^G \sim \pi_{\theta_{\text{old}}}(\cdot|q)}
\textcolor{red}{\frac{1}{\sum_{i=1}^G |o_i|}}\sum_{i=1}^{G} \sum_{t=1}^{|o_i|} \\ 
& \min\left[\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})} \hat{A}_{i,t}^{\textcolor{red}{\text{norm}}}, \; \text{clip}(\frac{\pi_\theta(o_{i,t}|q, o_{i,<t})}{\pi_{\theta_{\text{old}}}(o_{i,t}|q, o_{i,<t})}, 1-\textcolor{red}{\varepsilon_{\text{low}}}, 1+\textcolor{red}{\varepsilon_{\text{high}}})\hat{A}_{i,t}^{\textcolor{red}{\text{norm}}}\right], \\
& \textcolor{red}{{\text{s. t. } \exists\ 1 \leq m < n \leq G, r_m \neq r_n}.}
\end{align*}$$

## 2.2 Reward shaping

Choosing the appropriate reward is crucial for the RL algorithm to work effectively. During training, model generations are evaluated along four axes: formatting, correctness, length, and language consistency, which we describe below.

### 2.2.1 Formatting

For both math and code problems, we instruct the model to follow a specific format, which facilitates the extraction of the model’s answer:

1.  **Tag requirements:** (i) The model response must start with a `<think>` tag and must include a corresponding `</think>` tag. (ii) There should be exactly one set of these tags present in the response.

2.  **Mathematical responses:** For mathematical outputs, the response must include the final answer enclosed in `\boxed{}` within the answer section, following the `</think>` tag.

3.  **Code responses:** For code outputs, the response must include at least one markdown block, formatted with triple backticks followed by the programming language specification, in the answer section.

Failure to meet any of these conditions results in a reward of 0, and the response will not be graded further. Otherwise, the response gets a reward of 0.1 and proceeds to grading.

### 2.2.2 Correctness

If the generated answer follows the required formatting, we extract the model solution and use a verifier to assess its correctness.

**Math correctness.** The final answer is extracted from inside the last `\boxed{}` in the solution and compared against the reference answer using a rule-based verifier. It normalizes both the ground-truth and the generated answer to correctly reward semantically identical responses with different syntaxes. We leverage a combination of different parsers and SymPy[^2] to evaluate outputs and compare them to the original ground truth. An additional reward of 0.9 is given if the answer is correct, making the total reward 1.0.

**Code correctness.** Code is extracted from the first markdown code block in the answer section. If the code is written in C++, it is compiled with a timeout of 10 seconds, using the C++20 standard. We pre-compile the `bits/stdc++.h` standard library header, which is commonly used in competitive programming, to speed up the compilation process. We randomly select 20 tests from the available test cases, ensuring that the same tests are used within a given response group. The code is then executed against these tests, with each test having a timeout of 4 seconds and a memory limit of 300 MB. An additional reward of 0.9 is given if the code successfully passes all the tests.

### 2.2.3 Length penalty

Following \[28\], we use soft length penalty to signal the model that the hard cutoff on maximal completion length is near. We fix two lengths $l_{\text{max}}$ and $l_{\text{cache}}$ and compute length penalty as $$\begin{equation}
    R_{\text{length}}(y) = \begin{cases}
        0, & |y| \leq l_{\text{max}} - l_{\text{cache}} \\
        -0.1\cdot\frac{|y| - l_{\text{max}} + l_{\text{cache}}}{l_{\text{cache}}},  &l_{\text{max}} - l_{\text{cache}} < |y| \leq l_{\text{max}}, \\
        -0.1, & l_{\text{max}} < |y|
    \end{cases}
\end{equation}$$

### 2.2.4 Language consistency reward

A core design principle for Magistral is for it to reason in the same language as the user. Reinforcement learning on math and coding problems without any treatment often results in mixed-language model responses. In preliminary experiments without language constraints, we frequently observed outputs that mixed English, Chinese, and Russian words. While these outputs were coherent, they were undesirable from a user perspective.

To prevent language switching, we translated 10% of our problems written in English to the following languages: French, Spanish, Italian, German, Chinese, and Russian. When calculating the reward for a conversation—a triple of $($problem, thoughts, answer$)$—we first normalized each of the three components by removing LaTeX content and code blocks, and then applied a fastText classifier \[12\] to each. If the classifier indicates that all three parts used the same language, we give an additional reward of $0.1$.

These simple modifications are sufficient to enable the model to closely follow the language of the user, with minimal code-switching, while maintaining performance on reasoning tasks. Although we only translated the original English problems into a few languages, we observed that the model could successfully generate chains of thought in arbitrary languages.

**System prompt.** We specify the format and the language requirements in the system prompt, which can be found in Figure 2. We find that RL training is quite sensitive to the system prompt we use. For example, the <span class="mark">**`Be as casual and as long as you want`**</span> part of the system prompt increases the entropy of the model and therefore improves the exploration of the model.

Figure 2: **Magistral’s system prompt.** The system prompt spells out the format and language guidelines for the model. The same system prompt is utilized for both mathematical and coding problems.

# 3 Infrastructure

![](images/bec5c5b7509cd2ebe6df476228e4aa544bd94a7c2974157d18fcc781aa5fe2db.webp)

Figure 3: **Online training pipeline.** 1) Generators continuously output completions to prompts from input data sources. 2) Whenever a completion is finished, it is sent to the appropriate verifier. 3) Each sequence is sent to a different data parallel group using a pre-set permutation until every data parallel group has enough sequences to form a batch. 4) A single gradient step is performed and the trainer and generators are updated. In the generators, weights are replaced mid-generation, which means that in-flight generations continue with a slightly outdated key-value cache, as we do not refresh the cache. Since the model resides on GPUs in both the trainer and the generators, the weights are transferred using NCCL for optimal performance. The model weights are dynamically consolidated to accommodate the different sharding topologies between trainers and generators.

In this section, we present our infrastructure for online training. We adopt a distributed RL training system similar to those proposed in several prior works \[3, 7, 18, 25, 27\] that coordinates three kinds of workers:

- **Trainers** maintain the main copy of the model weights and perform gradient updates.

- **Generators** perform ‘roll-outs’, using the latest policy to return completions with log-probabilities from the training prompts.

- **Verifiers** evaluate the completions produced by the generators and return a reward (see Section 2.2 for details).

#### Challenges with distributed RL.

Generators are a significant part of the total compute and the part that’s unique to online RL. Their workload is highly heterogeneous and hard to predict as the distribution of sequence lengths is highly skewed and changes over the course of training: the longest completions can take up to 5 times longer than the shortest. One of the main constraints of the system is to introduce no bias on sequence lengths: the distribution of completion lengths must be exactly that of the training data, even though shorter completions finish more quickly. A competing goal is to update the generator weights as soon as possible. We want the generations to be as on-policy as possible, but we also want the generators to operate without waiting for each other or the trainers.

#### Asynchronous generations.

In order to train without any approximation, we could process batches sequentially: start generators on a batch, wait for all sequences to complete, update the model weights for both trainers and generators, and repeat. However, this approach leads to idle generators and low pipeline efficiency due to heterogeneous completion times. Instead, we prioritize efficiency and operate the generators continuously at maximum throughput without ever waiting for the trainers. We constantly gather groups from the generators, verify them, and update the trainers. After these updates, the trainers send the new weights to the generators via NCCL, without discarding the in-flight sequences currently being generated. Broadcasting weights from GPUs to GPUs is crucial as it reduces the time required for a single update to below 5 seconds, even with large models and large world sizes. We illustrate this process in Figure 3.

As a solution is generated for a single prompt, it may experience multiple updates to the model weights, reflecting the latest improvements from the trainers. By the time it is fully processed and sent to the trainers, the model weights may have been updated several times, but the latest tokens are always generated on-policy. When updating the model weights, the hidden states previously stored in the key-value cache become slightly outdated because they were computed by previous versions of the model. For performance, we find that recomputing the key-value cache is not necessary, potentially due to off-policy corrections inherent to the loss function \[23\].

#### Trainer optimization.

We define a batch as a fixed number of generated completions, rather than a fixed number of tokens. Generators send each finished completion to a random trainer rank according to a pre-set permutation. A gradient update is performed when each data parallel rank has received enough completions to make a batch. If the trainers are the bottleneck, as is the case in early training when the generations are still short, we accumulate incoming generations into a blocking queue with a fixed size limit that controls off-policy degree. A batch may be partitioned into minibatches to perform several optimization steps (see Section 6.3). Each minibatch has a fixed number of completions but a variable number of tokens, so it is further divided into microbatches of a fixed token size. Since we accumulate the gradient over microbatches, the order of samples does not matter. We take advantage of this property to implement a greedy collation algorithm, sorting the sequences by descending size and trying to fit them one by one into a free microbatch if there is one or starting a new otherwise. This ensures a homogeneous workload across training workers for each minibatch, reducing padding by 19%.

# 4 Data curation

We limit ourselves to problems with verifiable solutions; we use mathematical problems whose solution is a numerical answer or expression, and code problems with associated tests. We apply extensive filtering, which we describe here.

## 4.1 Math

#### Format filtering.

We started with a large but noisy problem set of around 700k samples. We first perform comprehensive pre-processing and filtering of the data to ensure all the problems are complete and that the final answers were accurate and verifiable with a rule-based system. Particularly, we filter proof-based and multi-part problems for which it is difficult to verify correctness. Furthermore, we reformulate multiple-choice problems into statement-based problems for more robust verification and increased difficulty.

#### Difficulty filtering.

We implemented a two-stage filtering pipeline to curate a dataset of problems at a ‘goldilocks’ difficulty level, neither too easy nor too hard for the model to learn from. First, we performed an initial difficulty assessment using Mistral Large 2 \[16\], by sampling $16$ solutions for each problem and removing the ones that are either never solved or solved with a high success rate. This initial, curated set of problems was then used to train a 24B model via our online RL pipeline, resulting in a small but capable checkpoint which we use solely for grading.

In the second stage, this stronger, RL-trained model was used to re-grade the entire original dataset. We again sampled 16 responses for each problem, filtering out the easiest and the still-unsolved problems. We then further filter out potentially incorrect problems where a majority of samples have the same final answer but disagree with the “ground-truth’’ answer. This is because when the model consistently reaches a consensus that contradicts the reference solution, the problems themselves are more likely to have wrong ground-truth answers.

This two-stage methodology was crucial because a single pass with the initial, weaker Mistral Large 2 model would have been insufficient. Its reasoning capabilities would likely have caused it to discard many genuinely difficult problems by incorrectly classifying them as unsolvable. By using a stronger, RL-trained model for a second pass, we ensured that these valuable and challenging training examples were accurately assessed and retained.

| Initial data | w/ Format filtering | w/ Difficulty filtering |     |
|:------------:|:-------------------:|:-----------------------:|:---:|
|     699k     |        501k         |           38k           |     |

Table 1: Number of math training samples after different filtering stages.

## 4.2 Code

We gathered code contest data from various sources. Each data point includes a problem statement and, when available, correct solutions and related tests. For the training process, we want problem statements and a large number of correct tests per problem. In order to achieve this, we first remove any problems without solutions and without enough tests. Each solution is then executed on all available tests, and we discard tests with insufficient agreement. For tests with sufficient agreement but where no solution succeeded, we assume that the test is incorrect and update it to reflect the most common result among the solutions’ outputs. In cases where code problems lack tests, we generate additional tests and subject them to the same evaluation process.

Finally, where applicable, problem statements are duplicated to require code in Python or C++, two commonly used languages in competitive programming. This process resulted in a dataset of 35k code problems.

# 5 Experiment and results

![](images/06a369045fc862479b116c90fb0d9dd308b4f056e0fb51d0ff2b99d17710a53b.webp)

Figure 4: **Overview of the filtering, training and RL stages discussed in the paper**. We do RL over Mistral Medium 3 to get Magistral Medium. We use this model to generate answers for a large set of diverse prompts. We use these generated traces to finetune Mistral Small 3 and then perform RL to get Magistral Small.

In this section we present the Magistral models. Our goal is to answer two questions: (i) how far can one get with pure reinforcement learning on a large base model? (ii) given a strong teacher model, how can one achieve the strongest possible lightweight model? To this end, we trained Magistral Medium, on top of Mistral Medium 3 \[17\] with pure RL; and Magistral Small, which began with SFT traces derived from Magistral Medium.

## 5.1 Evaluation benchmarks and baselines

We report results on benchmarks that assess capabilities in the fields of mathematics, coding, and STEM. For math, we provide results on the American Invitational Mathematics Examination benchmarks (AIME’24, AIME’25), and on the MATH dataset \[6\]. In coding, we include LiveCodeBench (both v5 and v6 versions) \[11\], and Aider Polyglot \[4\]. For STEM, we report results based on the GPQA dataset \[21\]. Additionally, we also report our results on the text-only questions from Humanity’s Last Exam \[20\] which comprises of 2,500 questions across dozens of subjects, including mathematics, humanities, and natural sciences. For all evaluation tasks, we set the temperature to 0.7 and use a top-p of 1.0 for Math evals and GPQA, and 0.95 for coding tasks. The maximum token length is set to 40k for AIME and LiveCodeBench, and 32k for all other evaluations.

For baselines we include results from \[2\], which reports comparable datapoints for training with RL at scale, both with and without SFT on traces from a reasoning model.

## 5.2 Magistral Medium – reasoning RL from scratch

Here our goal is to evaluate the quality of our RL stack by training a model without any ‘cold start’ (i.e priming for reasoning by distillation of reasoning traces). We used Mistral Medium 3 Instruct \[17\] as the starting checkpoint for this run. Training was done in multiple stages with distinct hyper-parameters. Particularly, the stages were designed to ensure the following criteria were always satisfied:

1.  **Dataset is not too easy.** As the model performance increases, we increase the difficulty of the data. Harder data splits are constructed by including more complicated data (which were filtered out in earlier stages) or removing completely solved problems from the data.

2.  **Generation length does not stop growing.** To prevent stagnation in generation length, we increase both maximal allowed completion length and maximal completion length $l_{\text{max}} - l_{\text{cache}}$ not punished by length penalty (c.f. Section 2.2.3). We increased $l_{\text{max}} - l_{\text{cache}}$ twice as $16\text{k}\to 24\text{k}$ and $24\text{k}\to 32\text{k}$.

3.  **KV-cache memory burden is not too large.** As generation length increases, the memory usage associated with the KV cache increases. To address this, we scale down the total number of concurrent requests running $n_{\text{async}}$, the batch size $n_{\text{batch}}$, and the minibatch size $n_{\text{minibatch}}$. The impact of batch size is discussed in Section 6.3. During training we decreased batch size twice as $8\text{k}\to 4\text{k}$ and $4\text{k}\to2\text{k}$.

Table 2 shows the results of Magistral Medium trained with pure RL, compared against analogous experiments from \[2\]. We find our RL pipeline alone yields a nearly 50% accuracy increase in AIME ’24 (pass@1), and 30% on LiveCodeBench (v5).

## 5.3 Magistral Small – RL on top of reasoning SFT bootstrapping

Given a strong ‘teacher’ model in Magistral Medium, we next explore how one can train the strongest possible student model. To do so, we train Magistral Small, which is ‘cold-started’ with SFT traces from Magistral Medium.

In contrast with pure RL training (which benefits from a small set of extremely clean and difficult training points, Section 4), we find diversity of prompts to be important for the reasoning cold-start. We begin by extracting traces with correct answers from the RL training of Magistral Medium, excluding those from early steps with short CoTs. We also maintain a mixed difficulty level of the problems by limiting number of generations per problem to avoid biasing the collected traces towards easier problems and also upsampling problems with lower pass rates.

We augment this SFT cold-start data by generating responses from our Magistral Medium on a large set of diverse prompts, sourced from OpenThoughts \[5\] and the code subset of OpenR1 \[9, 19\]. We perform additional filtering on top and kept a subset of the prompts. This gives us a reasoning dataset with mixed difficulty. We also include 10% of datapoints for general instruction tuning in order to preserve non-reasoning capabilities. We finetuned Mistral Small 3 Instruct (a 24-billion parameter model) for 4 epochs, and chose the best checkpoint on AIME’24 as the initial checkpoint for the following RL stage.

We then trained this SFT checkpoint with RL using a batch size of 2048 sequences, and a maximum non-penalized completion length $l_{\text{max}} - l_{\text{cache}}$ of 32k. We used a sampling temperature of 1.0 for our generations, as it provided the best balance between avoiding the lack of diversity seen at lower temperatures and the incoherent outputs generated at higher temperatures. We use a $\varepsilon_{\text{high}}$ of 0.3, to encourage exploration, as the cold-started model yielded responses with far lower entropy.

Table 3 shows the performance of the 24B model trained under three different paradigms: with SFT alone; with RL alone; and with RL on top of the cold-start checkpoint. Here, contrary to findings from \[2\], we find one can get substantial boosts with RL even on a smaller base model, over and above distillation from the larger teacher. This underscores the strength of the RL stack introduced in this work.

| **Task** | **Mistral Medium 3** | **Magistral Medium** | **DeepSeek-v3** | **DeepSeek-R1-Zero** | **DeepSeek-R1** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Reasoning SFT before RL | \- |  | \- |  |  |
| AIME’24 | 26.8 / 43.4 | 73.6 / 90.0 | 39.2 | 71.0 | 79.8 |
| AIME’25 | 21.2 / 30.0 | 64.9 / 83.3 | 28.8 | \- | 70.0 |
| MATH-500 | 91.0 | 94.3 | 90.2 | 95.9 | 97.3 |
| GPQA | 59.6 | 70.8 | 59.1 | 73.3 | 71.5 |
| LiveCodeBench (v5) | 29.1 | 59.4 | 36.2 | 50.0 | 65.9 |
| Aider Polyglot | 28.9 | 47.1 | 49.6 | \- | 53.3 |
| LiveCodeBench (v6) | 30.0 | 50.3 | \- | \- | \- |
| Humanity’s Last Exam | 4.4 | 9.0 | \- | \- | 8.6 |

Table 2: **Results of Magistral Medium trained solely with RL.** To reduce variance, we compute the average over 64 runs for AIME (shown as pass@1/maj@64) and over 16 runs for LiveCodeBench. Humanity’s Last Exam is evaluated only for the text subset.

| **Task** | **SFT** | **RL-only** | **SFT + RL (Magistral Small)** |
|:---|:--:|:--:|:--:|
| AIME’24$_{\text{pass@1}}$ | 65.4 | 65.8 | 70.7 |
| AIME’24$_{\text{maj@64}}$ | 90.0 | 86.7 | 83.3 |
| AIME’25$_{\text{pass@1}}$ | 55.6 | 51.9 | 62.8 |
| AIME’25$_{\text{maj@64}}$ | 76.7 | 66.7 | 76.7 |
| MATH-500 | 93.2 | 95.4 | 95.9 |
| GPQA | 63.4 | 68.8 | 68.2 |
| LiveCodeBench (v5) | 52.2 | 46.4 | 55.8 |
| LiveCodeBench (v6) | 44.6 | 42.4 | 47.4 |
| Humanity’s Last Exam | 5.3 | 6.1 | 6.4 |

Table 3: **Performance of Magistral Small compared with different training setups across various benchmarks.** We report the performance of three distinct 24B models: Mistral Small 24B fine-tuned on reasoning traces from Magistral Medium (SFT), Mistral Small 24B trained from scratch with RL (RL only), and Mistral Small 24B fine-tuned on Magistral Medium traces and subsequently enhanced with RL (SFT + RL) which is the final Magistral Small. We observe that the combination of fine-tuning on reasoning traces with RL leads to the best performance. For the evaluation of Humanity’s Last Exam, only the text subset was considered.

## 5.4 Multilingual benchmarks

To evaluate Magistral’s multilingual capabilities, we interacted with Magistral Medium in multiple languages to check that it could reason and answer in the user’s language. We also tested Magistral Medium on multilingual (French, Spanish, German, Italian, Russian, and Chinese) versions of the AIME 2024 benchmark. These multilingual versions were created by translating the questions from English into each of the languages. The results are presented in Table 4. We see that the model performs 4.3-9.9% lower on multilingual versions compared to English, which corresponds to 1-3 questions on the actual AIME test, possibly because we constrained the language of reasoning. This degradation is roughly similar to that of the base model. Note that on the multilingual benchmarks, all of the reasoning and the final response are conducted in the input language (i.e., not English).

| Language         | English | French | Spanish | German | Italian | Russian | Chinese |
|:-----------------|:-------:|:------:|:-------:|:------:|:-------:|:-------:|:-------:|
| AIME’24 (pass@1) |  73.6   |  68.5  |  69.3   |  66.8  |  66.7   |  65.0   |  63.7   |

Table 4: Magistral Medium’s pass@1 performance on multilingual versions of the AIME 2024 benchmark.

# 6 Ablations

In this section, we tweak parameters of the training process to investigate what happens when RL is performed on only one modality, compare RL to the distillation SFT baseline, and shed light on two training choices we had to reckon with, batch and minibatch size, and advantage normalization.

## 6.1 Cross-domain generalization

We investigate the ability of our model to generalize across domains by training on one domain (math or code) and evaluating on the other. Specifically, we conduct two experiments on the 24B model: one where the model is trained exclusively on math data and evaluated on both math and code, and another where it is trained only on code and evaluated similarly. As shown in Table 5, the model demonstrates strong performance to out-of-domain tasks, showcasing the generalization ability of RL.

| Model               |     AIME’24      | LiveCodeBench v5 |
|:--------------------|:----------------:|:----------------:|
| Starting Checkpoint |       32.2       |       22.7       |
| RL (Math only)      |       62.5       | 38.3 (**+15.6**) |
| RL (Code only)      | 49.7 (**+17.5**) |       42.7       |

Table 5: Cross-domain generalization during math-only and code-only RL for a 24B model

## 6.2 Distillation vs. RL for small models

Previous works \[2\] have observed that smaller models relying solely on RL may not be able to achieve performance comparable to those distilled from larger reasoning models. However, our findings contradict this observation: we achieved strong results even with pure RL on top of Mistral Small 3. As shown in Figure 5, our Mistral Small 3 with pure RL achieves similar performance on AIME’24 as the distilled version. It even outperforms the distilled version on MATH and GPQA, but has slightly lower performance on code benchmarks such as LiveCodeBench. These results suggest that the benefits of RL are not exclusive to larger base models and hold equally well for smaller models. Furthermore, our findings indicate that the RL on top of the distilled checkpoint can yield even better performance, leading to over 5 points gain across various benchmarks.

![](images/fc75aeb4a6901263b899572b4dd19b02c990ee4ac195f1e7b0b1a8ceb8e8c7e7.webp)

Figure 5: **Performance of Magistral Small compared with different training setups on various benchmarks.** We report the performance of three distinct 24B models: Mistral Small 24B trained from scratch with RL (RL only), Mistral Small 24B fine-tuned on reasoning traces from Magistral Medium, and Mistral Small 24B fine-tuned on Magistral Medium traces and subsequently enhanced with RL, which is the final Magistral Small. We observe that the combination of fine-tuning on reasoning traces with RL leads to the best performance.

## 6.3 Batch and minibatch size

Reinforcement learning (RL) algorithms like PPO or GRPO introduce two distinct batch scales. The batch size, denoted as $n_{\text{batch}}$, refers to the number of sequences collected before updating the generator’s weights. The minibatch size, $n_{\text{minibatch}}$, indicates the number of sequences used to compute the gradient and perform a single optimization step. It is important to note that $n_{\text{minibatch}}$ must divide $n_{\text{batch}}$. Additionally, in an asynchronous RL pipeline, a third scale is introduced: the number of concurrent sequences, $n_{\text{async}}$, which represents the number of sequences being generated in parallel. If the number of concurrently generated sequences $n_{\text{async}}$ is much larger than the batch size $n_{\text{batch}}$, a typical sequence was generated with $n_{\text{async}} / n_{\text{batch}}$ different policies and could be too off-policy. The effect becomes worse as we do more than one minibatch update per one batch.

To test this hypothesis we prepared a strong 3B model using SFT starting from Ministral 3B, and then trained it using GRPO on math-only data with a constant learning rate, a fixed $n_{\text{async}} = 4096$, and different values of $n_{\text{batch}}$ and $n_{\text{minibatch}}$ in $\{1024, 2048, 4096, 8192\}$.

![](images/498ff0250f81cb19fe8e58081ba85f10ab83396ecd22a32c2ec3c03ae009cf4a.webp)

Figure 6: **Impact of batch and minibatch sizes on RL training rewards.** (a) Reward during RL training of 3B model on math data for different batch sizes, while keeping minibatch size equal to batch size. Number of concurrently generated sequences is kept constant at 4096. (b) Reward during RL training in the same setup for different minibatch sizes at fixed batch size of 8192 sequences. We observe that performance doesn’t depend strongly on batch size, but degrades when there are more than 2 minibatches in a batch.

We observe that as long as we keep $n_{\text{batch}} = n_{\text{minibatch}}$ and that $n_{\text{batch}}$ is large enough, the performance is very similar when plotted depending on the number of processed prompts, as can be seen in Figure 6 (a). On the other hand, when $n_{\text{minibatch}}$ is decreased while keeping $n_{\text{batch}}$ constant, the performance suddenly degrades, even when compared to $n_{\text{batch}}$ reduced to the same $n_{\text{minibatch}}$, as highlighted in Figure 6 (b). When $n_{\text{batch}} \leq 1024$, the training becomes less stable, so we opt to keep ratio $n_{\text{async}} / n_{\text{batch}} \leq 2$ and $n_{\text{batch}} = n_{\text{minibatch}}$ during final training and further ablations.

## 6.4 Advantage normalization

We experimented with the following advantage normalization methods:

- Minibatch - normalize advantages within a minibatch

- Group normalization - normalize advantages within a group over a single prompt

- No normalization - do not normalize advantages

Previous works \[14, 1\] have noted that normalization over a group of generations for a given question can lead to a bias where easy questions or hard questions are upweighted due to their lower standard deviation values. However, we did not observe any significant effects on evaluation performance or the growth of the length as shown in Figure 7. Hence, we decided to use minibatch normalization for all our experiments.

![](images/c3c164076a53c5b8a0f15f058cd147ab41f63c9d29746fbc2b8caf92170b1aa6.webp)

Figure 7: **Results for training with different advantage normalizations in GRPO.** We observe that different normalization methods do not lead to significant difference either in evaluation performance or the length growth during training.

# 7 Analysis

In this section, we investigate the dynamics of RL training and present evidence that increasing completion length is the main resource that improves the performance of the model. Those dynamics are not destructive to previous capabilities, and the reasoning capabilities can even generalize: multimodal reasoning gets improved for free, and function calling and instruction following remain unchanged or even get a small boost. Additionally, we discuss two ideas that didn’t work for us - giving more fine-grained rewards in code tasks based on test completion rate and controlling entropy via entropy bonus term in the loss.

## 7.1 Reinforcement learning moves weights in low-dimensional space

To better understand the dynamics of Magistral during RL training, we follow the method of  \[13\] to analyze the **Magistral Small RL-only** run and visualize the loss landscape around the final checkpoint.

First, we stack the weights of all intermediate checkpoints in a matrix $X \in \mathbb{R}^{T\times W}$, where $T$ is the number of checkpoints and $W$ is the number of weights. Then, we subtract the mean weights across the $T$ checkpoints and perform a PCA analysis to find two principal components of the matrix $X$ in the weight space. Since the weight space is very high-dimensional, we use the iterative Lanczos-Arnoldi algorithm \[22\] to find the top-2 eigenvectors of $X^TX$. As a result, we obtain two components $c_1$ and $c_2$ that we L2-normalize to have a unit norm.

Second, we perturb the final checkpoint weights $w^* \in \mathbb{R}^{W}$ by adding two components as $$\begin{equation}

    w(\alpha_1, \alpha_2) = w^* + \alpha_1 c_1 + \alpha_2 c_2
\end{equation}$$ We evaluate each perturbed checkpoint on a fixed batch of 512 prompts, generating 16 completions per prompt, and using the same reward setting as in **Magistral Small RL-only** run. Finally, we compute mean reward and mean output length for each checkpoint and plot it in $(\alpha_1, \alpha_2)$ coordinates.

![](images/189e7a30141b5aceeb65fcd05f8d27588735d9e9bde720e3f9c041186066861d.webp)

Figure 8: **Reward and length evolution in <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>w</mi><mo stretchy="false" form="prefix">(</mo><msub><mi>α</mi><mn>1</mn></msub><mo>,</mo><msub><mi>α</mi><mn>2</mn></msub><mo stretchy="false" form="postfix">)</mo></mrow><annotation encoding="application/x-tex">w(\alpha_1, \alpha_2)</annotation></semantics></math> hyperplane.** Black arrow trajectory is a projection of intermediate checkpoints of **Magistral Small RL-only** run on the hyperplane. Black points are perturbed checkpoints computed using Equation 4. Intermediate values are computed with linear interpolation on the triangular grid.

We clearly observe that there is a “length” direction - as model goes from right to left in Figure 8, mean reward and output length grow up until the point where length starts to hit length penalty and maximally allowed completion length. We additionally plot dependence of raw reward without length penalty on output length, observing a ubiquitous log scaling in Figure 9.

![](images/364f6b3b6a814d84fce0f370deef8f302169e139e002928ff9b82bb91efeabb6.webp)

Figure 9: **Reward scaling with output length.** Each point corresponds to a perturbed checkpoint computed with Equation 4. We generate 8192 completions with the checkpoint and evaluate mean output length and raw reward (reward without length penalty). We perform linear regression on checkpoints with mean output length between 1500 and 8000 and observe that reward scales logarithmically with the output length.

![](images/4074341a32cf255678778a8718b6b9fc2f115371562ccf78eda94a2ba7724eb0.webp)

Figure 10: **Performance on multimodal benchmarks.**

## 7.2 Eating the multimodal free lunch

The initial checkpoints utilized for RL training, Mistral Small 3 and Mistral Medium 3, are multimodal models and come with associated vision encoders. During the RL training phase, as the models are trained on text-only data, one might expect the multimodal performance to degrade. However, on the contrary, we discover that the models not only retain their multimodal capabilities, but unexpectedly develop enhanced multimodal reasoning abilities. The resulting models also showcase improved performance on multimodal benchmarks.

We report results multimodal benchmarks designed to assess reasoning capabilities, specifically MathVista \[15\], MMMU \[29\], and MMMU-Pro \[30\]. Our results in Figure 10 show no performance regression across most benchmarks, with notable improvements observed on MMMU (+5%, reaching 70%), MMMU-Pro-Standard (+4.4%, reaching 57.9%) and MMMU-Pro-Vision (+12%, reaching 52.1%). While the most significant improvements are seen in scientific questions that require textual reasoning, we observe that the model transfers its extended thinking process across all types of questions (see Figures 14 15 16 for qualitative examples).

## 7.3 Impact of RL on other capabilities

Similar to the multimodal capabilities mentioned in Section 7.2, our RL checkpoint maintains and even improves its tool calling and instruction following capabilities \[31\] (Table 6). This allows us to integrate the model out-of-the-box with existing tools as shown.

| **Category** | **Benchmark** | **Mistral Medium 3** | **Magistral Medium** |
|:---|:---|:--:|:--:|
| Function calling | Internal bench | 87.2 | 87.4 |
| Instruction following | IFEval | 86.8 | 87.4 |

Table 6: **Benchmarks before and after reinforcement learning.** Internal bench is Mistral’s internal function calling benchmark. We use an internal version of IFEval that fixes some issues with the public version. The scores are not comparable with other publicly shared scores.

## 7.4 Unsuccessful approaches

In this section, we present various approaches that we tried but ultimately did not adopt, as they did not yield any performance improvements.

### 7.4.1 Partial reward for code data

The strict requirements of competitive programming, in terms of correctness and adherence to complexity constraints, result in sparse rewards, often causing many code generations to be discarded due to limited reward diversity.

To address this, we experimented with a proportional reward: based on the fraction of tests passed, as opposed to the binary reward discussed in Section 2.2.2. In an ablation with a 24B model over 250 steps, we found that training with proportional rewards was faster, discarding three times less data. However, this approach led to slightly lower final performance on benchmarks, with a 2% decrease on LiveCodeBench (Figure 11a), and slower growth in generation length (Figure 11b).

The hope was that a reward based on the fraction of tests passed should provide a richer signal than a simple pass/fail for RL training. However, the potential issue is that partial rewards could also provide false signal to incorrect solutions and be more sensitive to minor inconsistencies between implementations, potentially leading to less meaningful training batches.

![](images/ea71210382892037608942ca4f5fe4fabb19ab48cf6bffbfce65b20f9b575837.webp)

Figure 11: **Binary vs proportional reward for code problems.** (a) Accuracy on AIME and LiveCodeBench after 250 steps of training with binary reward and proportional reward. Performance on LiveCodeBench is 2% lower with proportional rewards. (b) Length evolution throughout training. Length increases more with binary rewards.

### 7.4.2 Entropy targeting

![](images/0727073215b6629319b406893650015eb80aafbdd963879e1b4f7b5d849b2527.webp)

Figure 12: **Impact of <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ε</mi><mtext mathvariant="normal">high</mtext></msub><annotation encoding="application/x-tex">\varepsilon_{\text{high}}</annotation></semantics></math> on the entropy distribution throughout training.** (a) Entropy evolution throughout training of a 3B model on a **math only** dataset. Entropy drops with entropy bonus, while higher <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ε</mi><mtext mathvariant="normal">high</mtext></msub><annotation encoding="application/x-tex">\varepsilon_{\text{high}}</annotation></semantics></math> maintains entropy, allowing for better exploration. (b) Entropy evolution throughout training of a 3B model on a **math and code** dataset. Entropy explodes with entropy bonus, even though the coefficient is the same as the math only version. Higher <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi>ε</mi><mtext mathvariant="normal">high</mtext></msub><annotation encoding="application/x-tex">\varepsilon_{\text{high}}</annotation></semantics></math> behaves better, allowing entropy to decrease.

To encourage exploration and prevent entropy collapse during RL training, a common strategy in the literature \[23\] is to add an entropy bonus loss term. However, we found this strategy to be unstable as the effect of the entropy bonus varies significantly depending on the dataset. For a math-only dataset, entropy drops with the entropy bonus, while a higher $\varepsilon_{\text{high}}$ maintains entropy, enhancing exploration (Figure 12a). On a math and code dataset, entropy increases excessively with the entropy bonus (even with the same coefficient as in the math-only run), while a higher $\varepsilon_{\text{high}}$ allows entropy to decrease, improving exploitation (Figure 12b).

Instead, we found it more effective to depend on $\varepsilon_{\text{high}}$, as also noted in literature \[28, 26\]. This method avoids the instability issues associated with entropy bonuses.

Another approach for controlling entropy is adding a KL term to the PPO loss. However, as the generation distribution is expected to deviate significantly from the original model, we found that using a KL penalty primarily hinders training, consistent with previous findings \[28\]. We attempted using an exponential moving average of the weights during training as a reference for KL, but found it simpler to manually adjust $\varepsilon_{\text{high}}$.

![](images/eb8efb5fe7eece3e008a21924c8b1a6dd4b40c0262c635ceb1d8b1dd1ec9f419.webp)

Figure 13: **Benchmark performance of Magistral Medium fine-tuned on open-source traces.** All results are reported using pass@1. The shaded region highlights the additional improvement achieved through RL on top of supervised fine-tuning. We find that while fine-tuning on open-source traces yields strong results, applying RL further enhances performance significantly. In particular, the accuracy on AIME’25 increases by more than 12%. Please note that the performance on GPQA Diamond drops after RL from 72.9% to 71.0%.

# 8 RL on model finetuned using OSS reasoning traces

As an experiment, we also tried to first finetune Mistral Medium 3 using open source reasoning datasets OpenThoughts \[5\] and the code subset of OpenR1 \[9, 19\] including both the prompts and the generations from these datasets i.e. Deepseek R1 generated traces. This included a total of about 1.3M generations. We then run RL on top of this finetuned checkpoint using our most difficult subset of the data. As shown in Figure 13, applying RL yields substantial performance gains over the SFT checkpoint. Notably, the RL model improves by over 10 points on AIME’25 and 5 points on LiveCodeBench, achieving a final performance level on par with Deepseek-R1 on code and math benchmarks.

# 9 Conclusion

Magistral is our first step towards generally capable systems with reinforcement learning. We look forward to the next research problems ahead of us: what loss and optimization algorithms are the most appropriate, how much gain can be unlocked by bootstrapping a model on its own reasoning traces, or how to scale to the next order of magnitude of compute. Looking ahead, we are also excited to push the boundaries of RL across a whole range of applications, with tool-use, integrated multimodality, and agents. As we explore this frontier, we remain committed to contributing to science in a transparent and optimistic manner.

## Core contributors

Abhinav Rastogi, Albert Q. Jiang, Andy Lo, Gabrielle Berrada, Guillaume Lample, Jason Rute, Joep Barmentlo, Karmesh Yadav, Kartik Khandelwal, Khyathi Raghavi Chandu, Léonard Blier, Lucile Saulnier, Matthieu Dinot, Maxime Darrin, Neha Gupta, Roman Soletskyi, Sagar Vaze, Teven Le Scao, Yihan Wang

## Contributors

Adam Yang, Alexander H. Liu, Alexandre Sablayrolles, Amélie Héliou, Amélie Martin, Andy Ehrenberg, Anmol Agarwal, Antoine Roux, Arthur Darcet, Arthur Mensch, Baptiste Bout, Baptiste Rozière, Baudouin De Monicault, Chris Bamford, Christian Wallenwein, Christophe Renaudin, Clémence Lanfranchi, Darius Dabert, Devon Mizelle, Diego de las Casas, Elliot Chane-Sane, Emilien Fugier, Emma Bou Hanna, Gauthier Delerce, Gauthier Guinet, Georgii Novikov, Guillaume Martin, Himanshu Jaju, Jan Ludziejewski, Jean-Hadrien Chabran, Jean-Malo Delignon, Joachim Studnia, Jonas Amar, Josselin Somerville Roberts, Julien Denize, Karan Saxena, Kush Jain, Lingxiao Zhao, Louis Martin, Luyu Gao, Lélio Renard Lavaud, Marie Pellat, Mathilde Guillaumin, Mathis Felardos, Maximilian Augustin, Mickaël Seznec, Nikhil Raghuraman, Olivier Duchenne, Patricia Wang, Patrick von Platen, Patryk Saffer, Paul Jacob, Paul Wambergue, Paula Kurylowicz, Pavankumar Reddy Muddireddy, Philomène Chagniot, Pierre Stock, Pravesh Agrawal, Romain Sauvestre, Rémi Delacourt, Sanchit Gandhi, Sandeep Subramanian, Shashwat Dalal, Siddharth Gandhi, Soham Ghosh, Srijan Mishra, Sumukh Aithal, Szymon Antoniak, Thibault Schueller, Thibaut Lavril, Thomas Robert, Thomas Wang, Timothée Lacroix, Valeriia Nemychnikova, Victor Paltz, Virgile Richard, Wen-Ding Li, William Marshall, Xuanyu Zhang, Yunhao Tang

## References

[1] Marcin Andrychowicz, Anton Raichuk, Piotr Stańczyk, Manu Orsini, Sertan Girgin, Raphael Marinier, Léonard Hussenot, Matthieu Geist, Olivier Pietquin, Marcin Michalski, Sylvain Gelly, and Olivier Bachem. What matters in on-policy reinforcement learning? a large-scale empirical study, 2020. URL <https://arxiv.org/abs/2006.05990>.

[2] DeepSeek-AI, Daya Guo, Dejian Yang, Haowei Zhang, Junxiao Song, Ruoyu Zhang, Runxin Xu, Qihao Zhu, Shirong Ma, Peiyi Wang, Xiao Bi, Xiaokang Zhang, Xingkai Yu, Yu Wu, Z. F. Wu, Zhibin Gou, Zhihong Shao, Zhuoshu Li, Ziyi Gao, Aixin Liu, Bing Xue, Bingxuan Wang, Bochao Wu, Bei Feng, Chengda Lu, Chenggang Zhao, Chengqi Deng, Chenyu Zhang, Chong Ruan, Damai Dai, Deli Chen, Dongjie Ji, Erhang Li, Fangyun Lin, Fucong Dai, Fuli Luo, Guangbo Hao, Guanting Chen, Guowei Li, H. Zhang, Han Bao, Hanwei Xu, Haocheng Wang, Honghui Ding, Huajian Xin, Huazuo Gao, Hui Qu, Hui Li, Jianzhong Guo, Jiashi Li, Jiawei Wang, Jingchang Chen, Jingyang Yuan, Junjie Qiu, Junlong Li, J. L. Cai, Jiaqi Ni, Jian Liang, Jin Chen, Kai Dong, Kai Hu, Kaige Gao, Kang Guan, Kexin Huang, Kuai Yu, Lean Wang, Lecong Zhang, Liang Zhao, Litong Wang, Liyue Zhang, Lei Xu, Leyi Xia, Mingchuan Zhang, Minghua Zhang, Minghui Tang, Meng Li, Miaojun Wang, Mingming Li, Ning Tian, Panpan Huang, Peng Zhang, Qiancheng Wang, Qinyu Chen, Qiushi Du, Ruiqi Ge, Ruisong Zhang, Ruizhe Pan, Runji Wang, R. J. Chen, R. L. Jin, Ruyi Chen, Shanghao Lu, Shangyan Zhou, Shanhuang Chen, Shengfeng Ye, Shiyu Wang, Shuiping Yu, Shunfeng Zhou, Shuting Pan, S. S. Li, Shuang Zhou, Shaoqing Wu, Shengfeng Ye, Tao Yun, Tian Pei, Tianyu Sun, T. Wang, Wangding Zeng, Wanjia Zhao, Wen Liu, Wenfeng Liang, Wenjun Gao, Wenqin Yu, Wentao Zhang, W. L. Xiao, Wei An, Xiaodong Liu, Xiaohan Wang, Xiaokang Chen, Xiaotao Nie, Xin Cheng, Xin Liu, Xin Xie, Xingchao Liu, Xinyu Yang, Xinyuan Li, Xuecheng Su, Xuheng Lin, X. Q. Li, Xiangyue Jin, Xiaojin Shen, Xiaosha Chen, Xiaowen Sun, Xiaoxiang Wang, Xinnan Song, Xinyi Zhou, Xianzu Wang, Xinxia Shan, Y. K. Li, Y. Q. Wang, Y. X. Wei, Yang Zhang, Yanhong Xu, Yao Li, Yao Zhao, Yaofeng Sun, Yaohui Wang, Yi Yu, Yichao Zhang, Yifan Shi, Yiliang Xiong, Ying He, Yishi Piao, Yisong Wang, Yixuan Tan, Yiyang Ma, Yiyuan Liu, Yongqiang Guo, Yuan Ou, Yuduan Wang, Yue Gong, Yuheng Zou, Yujia He, Yunfan Xiong, Yuxiang Luo, Yuxiang You, Yuxuan Liu, Yuyang Zhou, Y. X. Zhu, Yanhong Xu, Yanping Huang, Yaohui Li, Yi Zheng, Yuchen Zhu, Yunxian Ma, Ying Tang, Yukun Zha, Yuting Yan, Z. Z. Ren, Zehui Ren, Zhangli Sha, Zhe Fu, Zhean Xu, Zhenda Xie, Zhengyan Zhang, Zhewen Hao, Zhicheng Ma, Zhigang Yan, Zhiyu Wu, Zihui Gu, Zijia Zhu, Zijun Liu, Zilin Li, Ziwei Xie, Ziyang Song, Zizheng Pan, Zhen Huang, Zhipeng Xu, Zhongyu Zhang, and Zhen Zhang. Deepseek-r1: Incentivizing reasoning capability in llms via reinforcement learning, 2025. URL <https://arxiv.org/abs/2501.12948>.

[3] Lasse Espeholt, Hubert Soyer, Remi Munos, Karen Simonyan, Vlad Mnih, Tom Ward, Yotam Doron, Vlad Firoiu, Tim Harley, Iain Dunning, et al. Impala: Scalable distributed deep-rl with importance weighted actor-learner architectures. In *International conference on machine learning*, pages 1407–1416. PMLR, 2018.

[4] Paul Gauthier. . <https://github.com/Aider-AI/polyglot-benchmark>, 2024. URL <https://github.com/Aider-AI/polyglot-benchmark>. GitHub repository. Coding problems sourced from Exercism language tracks.

[5] Etash Guha, Ryan Marten, Sedrick Keh, Negin Raoof, Georgios Smyrnis, Hritik Bansal, Marianna Nezhurina, Jean Mercat, Trung Vu, Zayne Sprague, Ashima Suvarna, Benjamin Feuer, Liangyu Chen, Zaid Khan, Eric Frankel, Sachin Grover, Caroline Choi, Niklas Muennighoff, Shiye Su, Wanjia Zhao, John Yang, Shreyas Pimpalgaonkar, Kartik Sharma, Charlie Cheng-Jie Ji, Yichuan Deng, Sarah Pratt, Vivek Ramanujan, Jon Saad-Falcon, Jeffrey Li, Achal Dave, Alon Albalak, Kushal Arora, Blake Wulfe, Chinmay Hegde, Greg Durrett, Sewoong Oh, Mohit Bansal, Saadia Gabriel, Aditya Grover, Kai-Wei Chang, Vaishaal Shankar, Aaron Gokaslan, Mike A. Merrill, Tatsunori Hashimoto, Yejin Choi, Jenia Jitsev, Reinhard Heckel, Maheswaran Sathiamoorthy, Alexandros G. Dimakis, and Ludwig Schmidt. Openthoughts: Data recipes for reasoning models, 2025. URL <https://arxiv.org/abs/2506.04178>.

[6] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. *arXiv preprint arXiv:2103.03874*, 2021.

[7] Jian Hu, Xibin Wu, Zilin Zhu, Weixun Wang, Dehao Zhang, Yu Cao, et al. Openrlhf: An easy-to-use, scalable and high-performance rlhf framework. *arXiv preprint arXiv:2405.11143*, 2024.

[8] Jingcheng Hu, Yinmin Zhang, Qi Han, Daxin Jiang, Xiangyu Zhang, and Heung-Yeung Shum. Open-reasoner-zero: An open source approach to scaling up reinforcement learning on the base model, 2025. URL <https://arxiv.org/abs/2503.24290>.

[9] Hugging Face. Open r1: A fully open reproduction of deepseek-r1, January 2025. URL <https://github.com/huggingface/open-r1>.

[10] Aaron Jaech, Adam Kalai, Adam Lerer, Adam Richardson, Ahmed El-Kishky, Aiden Low, Alec Helyar, Aleksander Madry, Alex Beutel, Alex Carney, et al. Openai o1 system card. *arXiv preprint arXiv:2412.16720*, 2024.

[11] Naman Jain, King Han, Alex Gu, Wen-Ding Li, Fanjia Yan, Tianjun Zhang, Sida Wang, Armando Solar-Lezama, Koushik Sen, and Ion Stoica. Livecodebench: Holistic and contamination free evaluation of large language models for code. *arXiv preprint arXiv:2403.07974*, 2024.

[12] Armand Joulin, Edouard Grave, Piotr Bojanowski, Matthijs Douze, Hérve Jégou, and Tomas Mikolov. Fasttext.zip: Compressing text classification models. *arXiv preprint arXiv:1612.03651*, 2016.

[13] Hao Li, Zheng Xu, Gavin Taylor, Christoph Studer, and Tom Goldstein. Visualizing the loss landscape of neural nets, 2018. URL <https://arxiv.org/abs/1712.09913>.

[14] Zichen Liu, Changyu Chen, Wenjun Li, Penghui Qi, Tianyu Pang, Chao Du, Wee Sun Lee, and Min Lin. Understanding r1-zero-like training: A critical perspective. *arXiv preprint arXiv:2503.20783*, 2025.

[15] Pan Lu, Hritik Bansal, Tony Xia, Jiacheng Liu, Chunyuan Li, Hannaneh Hajishirzi, Hao Cheng, Kai-Wei Chang, Michel Galley, and Jianfeng Gao. Mathvista: Evaluating mathematical reasoning of foundation models in visual contexts. In *International Conference on Learning Representations (ICLR)*, 2024.

[16] MistralAI. Mistral large 2. <https://mistral.ai/news/mistral-large-2407>, 2024.

[17] MistralAI. Mistral medium 3. <https://mistral.ai/fr/news/mistral-medium-3>, 2025.

[18] Michael Noukhovitch, Shengyi Huang, Sophie Xhonneux, Arian Hosseini, Rishabh Agarwal, and Aaron Courville. Asynchronous rlhf: Faster and more efficient off-policy rl for language models. *arXiv preprint arXiv:2410.18252*, 2024.

[19] Guilherme Penedo, Anton Lozhkov, Hynek Kydlíček, Loubna Ben Allal, Edward Beeching, Agustín Piqueres Lajarín, Quentin Gallouédec, Nathan Habib, Lewis Tunstall, and Leandro von Werra. Codeforces cots. <https://huggingface.co/datasets/open-r1/codeforces-cots>, 2025.

[20] Long Phan, Alice Gatti, Ziwen Han, Nathaniel Li, Josephina Hu, Hugh Zhang, Chen Bo Calvin Zhang, Mohamed Shaaban, John Ling, Sean Shi, et al. Humanity’s last exam. *arXiv preprint arXiv:2501.14249*, 2025.

[21] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R Bowman. Gpqa: A graduate-level google-proof q&a benchmark. In *First Conference on Language Modeling*, 2024.

[22] Youcef Saad. *Iterative methods for sparse linear systems*. SIAM, 2003.

[23] John Schulman, Filip Wolski, Prafulla Dhariwal, Alec Radford, and Oleg Klimov. Proximal policy optimization algorithms. *arXiv preprint arXiv:1707.06347*, 2017.

[24] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Xiao Bi, Haowei Zhang, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models, 2024. URL <https://arxiv.org/abs/2402.03300>.

[25] Guangming Sheng, Chi Zhang, Zilingfeng Ye, Xibin Wu, Wang Zhang, Ru Zhang, Yanghua Peng, Haibin Lin, and Chuan Wu. Hybridflow: A flexible and efficient rlhf framework. *arXiv preprint arXiv:2409.19256*, 2024.

[26] Shenzhi Wang, Le Yu, Chang Gao, Chujie Zheng, Shixuan Liu, Rui Lu, Kai Dang, Xionghui Chen, Jianxin Yang, Zhenru Zhang, et al. Beyond the 80/20 rule: High-entropy minority tokens drive effective reinforcement learning for llm reasoning. *arXiv preprint arXiv:2506.01939*, 2025.

[27] Bo Wu, Sid Wang, Yunhao Tang, Jia Ding, Eryk Helenowski, Liang Tan, Tengyu Xu, Tushar Gowda, Zhengxing Chen, Chen Zhu, et al. Llamarl: A distributed asynchronous reinforcement learning framework for efficient large-scale llm trainin. *arXiv preprint arXiv:2505.24034*, 2025.

[28] Qiying Yu, Zheng Zhang, Ruofei Zhu, Yufeng Yuan, Xiaochen Zuo, Yu Yue, Tiantian Fan, Gaohong Liu, Lingjun Liu, Xin Liu, et al. Dapo: An open-source llm reinforcement learning system at scale. *arXiv preprint arXiv:2503.14476*, 2025.

[29] Xiang Yue, Yuansheng Ni, Kai Zhang, Tianyu Zheng, Ruoqi Liu, Ge Zhang, Samuel Stevens, Dongfu Jiang, Weiming Ren, Yuxuan Sun, Cong Wei, Botao Yu, Ruibin Yuan, Renliang Sun, Ming Yin, Boyuan Zheng, Zhenzhu Yang, Yibo Liu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. Mmmu: A massive multi-discipline multimodal understanding and reasoning benchmark for expert agi. In *Proceedings of CVPR*, 2024.

[30] Xiang Yue, Tianyu Zheng, Yuansheng Ni, Yubo Wang, Kai Zhang, Shengbang Tong, Yuxuan Sun, Botao Yu, Ge Zhang, Huan Sun, Yu Su, Wenhu Chen, and Graham Neubig. Mmmu-pro: A more robust multi-discipline multimodal understanding benchmark. In *Proceedings of ACL*, 2025.

[31] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models, 2023. URL <https://arxiv.org/abs/2311.07911>.

![](images/68bbd29315f3cb0815805d1d1c3227043f5a2e15629f8bc9100a9da748af5a33.webp)

Figure 14: A physics multimodal problem and its solution generated by Magistral Medium.

![](images/1a70db1e74a1dc5ae64aa7560e383b28b110973a591c89b2f6b119320d298c82.webp)

Figure 15: A chemistry multimodal problem and its solution generated by Magistral Medium.

![](images/ac70b4fba6ad88b3ccbe420dd36af0625b814bd33e86f15d283a529af426ea39.webp)

Figure 16: A biology multimodal problem and its solution generated by Magistral Medium.

[^1]: https://huggingface.co/mistralai/Magistral-Small-2506

[^2]: https://www.sympy.org/en/index.html
