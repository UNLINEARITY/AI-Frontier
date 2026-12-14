---
id: qwen:qwen2-5-math-technical-report-toward-mathematical-expert-model-via-self-improvement
title: Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement
source_url: https://arxiv.org/abs/2409.12122v1
source_sha256: fcd0bd15c691a2a4b22812ee25d11bee5e3256819514407e62671cd140bb6dc8
arxiv_id: 2409.12122
arxiv_version: v1
arxiv_eprint_sha256: 7f3b6636d4bef79a32474a638eec2459826ccd7d654a6b489d70139b32f204d0
arxiv_main_tex: main.tex
---
# Qwen2.5-Math Technical Report: Toward Mathematical Expert Model via Self-Improvement

\
\
An Yang, Beichen Zhang, Binyuan Hui, Bofei Gao, Bowen Yu$^{\dag}$, Chengpeng Li, Dayiheng Liu$^{\dag}$, Jianhong Tu, Jingren Zhou, Junyang Lin$^{\dag}$, Keming Lu, Mingfeng Xue, Runji Lin, Tianyu Liu, Xingzhang Ren, Zhenru Zhang\
Qwen Team, Alibaba Group\

**Abstract**

In this report, we present a series of math-specific large language models: Qwen2.5-Math and Qwen2.5-Math-Instruct-1.5B/7B/72B. The core innovation of the Qwen2.5 series lies in integrating the philosophy of self-improvement throughout the entire pipeline, from pre-training and post-training to inference: (1) During the pre-training phase, Qwen2-Math-Instruct is utilized to generate large-scale, high-quality mathematical data. (2) In the post-training phase, we develop a reward model (RM) by conducting massive sampling from Qwen2-Math-Instruct. This RM is then applied to the iterative evolution of data in supervised fine-tuning (SFT). With a stronger SFT model, it’s possible to iteratively train and update the RM, which in turn guides the next round of SFT data iteration. On the final SFT model, we employ the ultimate RM for reinforcement learning, resulting in the Qwen2.5-Math-Instruct. (3) Furthermore, during the inference stage, the RM is used to guide sampling, optimizing the model’s performance.

Qwen2.5-Math-Instruct supports both Chinese and English, and possess advanced mathematical reasoning capabilities, including Chain-of-Thought (CoT) and Tool-Integrated Reasoning (TIR). We evaluate our models on 10 mathematics datasets in both English and Chinese, such as GSM8K, MATH, GaoKao, AMC23, and AIME24, covering a range of difficulties from grade school level to math competition problems. The flagship model, Qwen2.5-Math-72B-Instruct, significantly outperforms both open-source models and leading closed-source models (e.g., GPT-4o, Gemini Math-Specialized 1.5 Pro). Particularly in the challenging AMC 2023, with the assistance of RM, Qwen2.5-Math-72B-Instruct successfully solves almost all the problems. Qwen2.5-Math-7B-Instruct surpasses Qwen2-Math-Instruct 72B in performance. Under CoT and TIR settings, it achieves MATH scores of 83.6 and 85.3, respectively. Even our smallest 1.5B model, achieving a MATH score of around 80 when utilizing the Python Interpreter, outperforms the majority of current models in this domain. We hope that Qwen2.5-Math can contribute to the community for solving complex mathematical problems.

The base models, instruct models, and reward model of the Qwen2.5-Math series are available on Hugging Face [^1] and ModelScope[^2], and the evaluation scripts on GitHub[^3]. We have also developed a demo that supports the TIR mode in Qwen-Agent[^4], which allows running code locally to experience Tool-Integrated Reasoning capabilities of Qwen2.5-Math.

# 1 Introduction

![](images/edcb1bec4de105b27ab80cd0c09310119c99e857b8e491872feec026f509bbef.webp)

Figure 1: The pass@1 performance of Qwen2.5-Math-72B-Instruct on MATH by the Chain-of-Thought reasoning.

Over the past year, we have devoted considerable effort to researching and enhancing the reasoning capabilities of large language models, with a particular emphasis on their ability to solve arithmetic and mathematical problems. In this report, we introduce a series of math-specific large language models, Qwen2.5-Math, Qwen2.5-Math-RM, and Qwen2.5-Math-Instruct-1.5B/7B/72B. To provide a comprehensive understanding of the technical developments behind Qwen2.5-Math, we also offer a detailed overview of its predecessor, Qwen2-Math \[19\].

We introduce a series of self-improvement techniques to develop Qwen2.5-Math models on top of the Qwen2-Math. Self-improvement techniques take advantage of supervision from large language models themselves \[4\]. Specifically, we apply self-improvement from three aspects during the training of Qwen2.5-Math. In pre-training, we employ Qwen2-Math-Instruct to synthesize math queries and corresponding responses on a large scale to enrich the pre-training corpus of Qwen2.5-Math. In post-training, we train a reward model on massive sampling from previous models and apply it to the iterative evolution of data in supervised fine-tuning. The better mathematical models trained from this enhancement lead to a more robust reward model, Qwen2.5-Math-RM. Then, we use this reward model in reinforcement learning and best-of-N sampling during inference. Synthetic data and judgment play a significant role in the enhancement of Qwen2.5-Math compared with its predecessor.

Specifically, the overall pipelines for developing Qwen2-Math and Qwen2.5-Math are illustrated in Figure 2. First, the Qwen2-Math base models are trained on a high-quality mathematical pre-training dataset called the *Qwen Math Corpus v1*, which contains approximately 700 billion tokens. Second, we train a math-specific reward model Qwen2-Math-RM, derived from Qwen2-Math-72B, to create the Qwen2-Math-Instruct models. This reward model is used to construct Supervised Fine-Tuning (SFT) data through Rejection Sampling \[28\]. Moreover, the reward model plays a key role in the reinforcement learning stage, where we employ Group Relative Policy Optimization (GRPO) \[20\] following SFT. Third, leveraging the Qwen2-Math-72B-Instruct model, we synthesize additional high-quality mathematical pre-training data, which serves as the foundation for *Qwen Math Corpus v2*. This updated corpus contains over 1 trillion tokens and is used to pre-train the Qwen2.5-Math models. Lastly, similar to the process used for the Qwen2-Math-Instruct models, we construct the Qwen2.5-Math-RM and Qwen2.5-Math-Instruct models. An important distinction in this stage is the inclusion of both English and Chinese Chain-of-Thought (CoT) reasoning data, as well as Tool-Integrated Reasoning (TIR) data, for training the Qwen2.5-Math-Instruct models, as opposed to using only English CoT data as was done for Qwen2-Math-Instruct.

We evaluate our math-specific models on eight English and Chinese math benchmarks. Notably, the Qwen2.5-Math-7B base model achieves scores of 91.6, 55.4, and 57.6 on GSM8K \[5\], MATH \[8\], and GaoKao Math Cloze \[31\], respectively, outperforming the Qwen2-72B \[26\] general model, which achieves scores of 89.5, 51.1, and 55.9 on the same datasets. Additionally, the Qwen2.5-Math-72B base model sets a new state-of-the-art on the MATH benchmark, achieving a score of 66.8—an improvement of 5.3 points over Qwen2-Math-72B and 15.7 points over Qwen2-72B.

For the Instruct models, in CoT mode, the Qwen2.5-Math-1.5B-Instruct model surpasses the performance of all currently available open-source models on most metrics, including models as large as 70B parameters. Furthermore, the Qwen2.5-Math-7B-Instruct model nearly matches the performance of the Qwen2-Math-72B-Instruct model, indicating that improvements to the training data and strategy can, to a certain extent, compensate for the scaling up of parameters. The Qwen2.5-Math-72B-Instruct model outperforms the Qwen2-Math-72B-Instruct model by an average margin of 4.4 and 6.1 points in English and Chinese, respectively, establishing itself as the best open-source mathematical model currently available. Moreover, all model sizes demonstrate significant improvements in their Chinese math problem-solving capabilities. In our newly introduced TIR mode, performance sees further enhancement compared to CoT. For instance, the 72B model achieves close to 90 points on the MATH benchmark, and even the 1.5B model scores around 80, demonstrating that Qwen2.5 is now highly proficient at leveraging the Python Interpreter for accurate mathematical computation.

![](images/87c98766a9c664e4dd821c0307c518ff8816bfd0e12609d4af2a9f8d6624f5d0.webp)

Figure 2: The development pipelines of Qwen2-Math and Qwen2.5-Math.

# 2 Qwen2.5-Math Pre-training

In mathematical pre-training, our primary focus is on constructing a high-quality dataset rich in mathematical content. This dataset encompasses a wide variety of sources, including math-related web texts, code snippets, encyclopedias, exam questions, and synthetic mathematical data generated by Qwen2 \[26\]. The process of assembling this pre-training dataset involves several key steps: data recall, deduplication, filtering, data synthesis, and optimization of the data mixture. The final curated dataset, which forms the foundation of our pre-training, is termed the *Qwen Math Corpus v1*. The Qwen2-Math base models, initialized with Qwen2-1.5B/7B/72B, undergo continuous pre-training using the *Qwen Math Corpus v1*.

Prior to the construction of *Qwen Math Corpus v1*, we observe that the suboptimal performance of general language models in mathematical reasoning stems from an insufficiency of mathematical data during pre-training. The existing endeavors pre-training to large-scale, specialized LLMs focused on mathematics \[20, 27, 10, 2\] have unequivocally demonstrated the value of extracting a considerable corpus of mathematical texts from digital databases. Our initial strategy involves the recall of mathematical data from web sources, such as Common Crawl, to escalate the quantity of data. Concretely, we train a FastText \[9\] classifier utilizing high-quality mathematical seed data and general text data. We leverage iterative training with more math data each epoch to continuously enhance the performance of the classifier. To recognize the missing mathematical-related data in the corpus pool, we leverage meta-information, such as URLs, from the recalled data to expand the data pool for mathematical data retrieval. Subsequently, deduplication techniques, including MinHash \[3\], are employed to filter out similar mathematical documents. Upon collecting a substantial volume of mathematical data, our focus shifts toward enhancing its quality. For this, we implement a language-model-based filtering technique to further curate the dataset. Specifically, we utilize the Qwen2-0.5B-Instruct model \[26\], augmented with prompt engineering, to evaluate the quality of potential data entries. Data that receive higher scores, indicating higher quality according to the language model, are prioritized for inclusion in the final dataset. Beyond recalling a diverse set of mathematical documents and filtering out low-quality data, we draw inspiration from previous efforts in generating synthetic mathematical data \[30, 33\]. We employ the Qwen2-72B-Instruct model to synthesize a large amount of mathematical pre-training corpus. At this stage, the high-quality mathematical data already collected are used as reference materials. Using the Qwen2-72B-Instruct model, we: (1) extract and refine existing mathematical question-answer data from these references, and (2) directly generate new mathematical question-answer pairs. In the final phase, we conduct ablation studies on data mixture using a small math-specific language model, Qwen2-Math-1.5B. Based on the findings, we construct the *Qwen Math Corpus v1*, which comprises 700 billion tokens in total. We initialize the Qwen2-Math-1.5B/7B/72B pre-training with intermediate checkpoints from the corresponding Qwen2-1.5B/7B/72B base models. These models are then continuously pre-trained on *Qwen Math Corpus v1* with a context length of 4K.

Following the training of the Qwen2-Math base models, we further upgrade them to Qwen2.5-Math models through three primary avenues: (1) We utilize the Qwen2-Math-72B-Instruct model, further post-trained with the steps described in Section 3, to synthesize additional high-quality mathematical pre-training data. 2) We aggregate more high-quality mathematical data, especially in Chinese, sourced from web documents, books, and code repositories across multiple recall cycles. As a result of these efforts, we compile the *Qwen Math Corpus v2* for Qwen2.5-Math-1.5B/7B/72B pre-training, while maintaining a context length of 4K. Compared to *Qwen Math Corpus v1*, the total token count of *Qwen Math Corpus v2* escalates from 700B to over 1T. (3) Instead of initializing from the Qwen2 series, we leverage the Qwen2.5 series base models for parameter initialization, as they exhibit enhanced capabilities in language understanding, code generation, and text reasoning. Qwen2.5-Math models are continuously pre-trained on *Qwen Math Corpus v2* under a math pre-training setup similar to Qwen2-Math. Benefiting from the improvements in both the dataset and the base model, Qwen2.5-Math models demonstrate further advancements in mathematical reasoning abilities beyond Qwen2-Math.

# 3 Qwen2.5-Math Post-training

After completing extensive mathematical pre-training, we proceed with post-training to further augment the mathematical logical reasoning capabilities of Qwen-Math, specifically focusing on Chain-of-Thought (CoT) and Tool-Integrated Reasoning (TIR). Our investigation is particularly focused on two key challenges: (1) How to automatically generate a substantial volume of high-quality and reliable CoT and TIR annotations, and (2) How to effectively leverage these annotations for both Supervised Fine-Tuning and Reinforcement Learning.

## 3.1 Supervised Fine-tuning

We aim for Qwen-Math to excel in two core capabilities: solving math problems through step-by-step natural language reasoning \[24\], and leveraging external tools (e.g., a Python interpreter) to address complex mathematical or algorithmic reasoning tasks \[29\]. We have constructed dedicated datasets for both Chain-of-Though (CoT) and Tool-integrated Reasoning (TIR) and combined these datasets to train the model jointly. All models are trained for 3 epochs with a sequence length of 4,096 tokens. For the 72B model, we use a batch size of 256 and a learning rate of $5\times 10^{-6}$. For the 1.5B and 7B models, we set the batch size to 128 and the learning rate to $2\times 10^{-5}$. During training, the learning rate gradually decays to a final value of $7\times 10^{-7}$.

### 3.1.1 Chain-of-Thought Data Synthesis

#### Query Construction.

The chain-of-thought dataset comprises a wide-ranging collection of 580K English and 500K Chinese mathematical problems, including both annotated and synthesized items. The annotated problems are derived from well-established sources such as the training set of GSM8K \[5\], MATH \[8\], and NuminaMath \[14\]. In an effort to bolster the Chinese reasoning capabilities of Qwen2.5-Math, we have further enriched the dataset with additional Chinese mathematical problems from exclusive K-12 problem collections. The synthesized problems are evolved from the annotated ones using the MuggleMath approach \[13\]. To maintain a balanced distribution across varying levels of problem complexity, we utilize a difficulty-scoring model to categorize our problem set effectively.

#### Response Construction.

We adopt an iterative approach that leverages rejection sampling, guided by reward modeling and annotated answers, to incrementally enhance the quality of responses \[28\]. At each iteration, the current best model is deployed to generate multiple reasoning pathways for the given problems, expanding the pool of candidate solutions. For problems with annotated answers, we select the top-$k$ reasoning paths with correct final answers from the pool. For synthesized problems lacking definitive answers, we implement a weighted majority voting mechanism to deduce the most plausible correct reasoning paths. From these, we choose the top-$k$ pathways that receive the highest reward scores. In the development of Qwen2.5-Math, an additional iteration is conducted using the Qwen2-Math-Instruct models to polish the quality of responses further. The final CoT training set encompasses 2000K English samples and 500K Chinese samples.

### 3.1.2 Tool-integrated Reasoning Data Synthesis

It is important to recognize that while CoT prompting plays a crucial role in enhancing the reasoning skills of large language models, it faces challenges in achieving computational accuracy and in handling complex mathematical or algorithmic problems, such as finding the roots of quadratic equations or computing the eigenvalues of matrices \[29\]. To overcome these limitations and improve the model’s proficiency in precise calculations, symbolic manipulation, and algorithmic reasoning, we have developed a dataset that incorporates a tool-integrated reasoning format. This innovative format enables the model to leverage a Python interpreter as an auxiliary resource in reasoning tasks.

#### Query Construction.

The tool-integrated reasoning dataset consists of 190K annotated problems and 205K synthesized problems. The annotated problems are sourced from the training sets of established benchmarks, including GSM8K \[5\], MATH \[8\], CollegeMath \[22\], and NuminaMath \[14\]. The synthesized problems are generated by employing techniques from MuggleMath \[13\] and DotaMath \[12\] designed to facilitate query evolution within the GSM8K and MATH training sets. Additionally, we have selected 75K annotated problems for translation into Chinese using the Qwen2-72B model \[26\], aimed at enhancing the model’s reasoning capabilities in Chinese.

#### Response Construction.

For the annotated problems, we utilize an online Rejection Fine-Tuning (RFT) \[28, 21\] approach to iteratively generate tool-integrated reasoning paths whose final answers align with the reference answers. In each RFT iteration, we carry out multiple nucleus samplings with the currently best model at various temperatures, increasing the sample size for particularly challenging problems. After each iteration, to enhance data diversity, we apply a deduplication process to the responses, and the resulting cleaned dataset is then used to fine-tune the model for the next iteration. For the synthesized problems, we employ the optimal model derived from the online RFT process to generate reasoning samples. Majority voting is employed to select the most probable correct reasoning paths, which are subsequently incorporated into the overall dataset.

## 3.2 Reward Model Training

To provide supervisory signals beyond merely the final answer during both the selection of supervised fine-tuning data and the subsequent stages of reinforcement learning training, we have developed a mathematical reward model for Qwen2-Math and Qwen2.5-Math, referred to as Qwen2-Math-RM and Qwen2.5-Math-RM, respectively. These reward models are specifically designed to guide the model throughout the training process by offering more granular feedback on the quality of reasoning and intermediate steps, ultimately facilitating more robust model improvements.

### 3.2.1 Data Synthesis

In the development of Qwen2-Math-RM, we utilize 206K English mathematical problems, each paired with 6 candidate responses sampled from an intermediate version of Qwen2-Math. For Qwen2.5-Math-RM, we further enhance its support for both the Chinese language and TIR mode, training it with a more diverse set of 361K English and 257K Chinese mathematical problems, with each problem accompanied by 6 responses sampled from Qwen2.5-Math. This expansion ensures that Qwen2.5-Math-RM is well-equipped to provide supervisory feedback across a broader range of problem types and languages.

To establish the preference signals among the responses, we check the final answers of the responses to determine their correctness. Responses with the correct answers are labeled as positive, while those with incorrect answers are labeled as negative, thereby naturally creating a ranking relationship among the responses. We then filter out any cases where all responses are either entirely correct or entirely incorrect. However, to avoid the potential drawback of retaining only overly simplistic data, we enrich the dataset with responses from various intermediate versions and models of different sizes. This strategy ensures a more balanced distribution of query difficulty and maintains an even ratio of positive to negative responses.

### 3.2.2 Training Strategy

We initialize the reward model from the supervised fine-tuning model. In terms of architecture, we replace the language modeling head originally used for next-token prediction with a scalar-value head, consisting of two linear layers. As previously mentioned, each query in the reward model’s training dataset is paired with $6$ responses, comprising both positive and negative candidates. If there are $k$ positive responses, then the remaining $6-k$ are negative. Following \[18\], the loss function for the reward model can therefore be formulated as follows:

$$\begin{equation}
\mathcal{L}_{rm}(\theta) = -\frac{1}{k \times (6-k)} E_{(x,y_{pos},y_{neg}) \sim D} \left[ \log \left( \sigma \left( r_{\theta}(x,y_{pos}) - r_{\theta}(x,y_{neg}) \right) \right) \right].
\end{equation}$$

Here, $r_{\theta}(x,y)$ denotes the output of the reward model, where $x$ represents the problem and $y$ is the corresponding response. Rather than breaking these into multiple individual pairs and computing the loss in a pairwise fashion, we adopt a listwise approach to compute the ranking loss directly over valid pairs. This method enhances both training efficiency and effectiveness.

## 3.3 Reinforcement Learning

#### Query Selection.

The queries for reinforcement learning training are selected from the reward model’s training set. We leverage supervised fine-tuning models with varying sizes to resample $8$ responses for each query, with each response classified as either correct or incorrect by comparing it to the gold-standard answer. In the reinforcement learning stage, our primary goal is to ensure that the model consistently produces correct answers for queries where a correct response is possible. Therefore, we only retain queries for which 2 to 5 out of the 8 responses are correct. Queries with fewer than 2 correct answers are excluded as they indicate that the current Math model lacks the fundamental capability to learn from them. Likewise, queries with more than 5 correct responses are omitted since the model already demonstrates competence in these cases and no further training is necessary. In the end, we retain 66K queries for training.

#### Group Relative Policy Optimization (GRPO).

As introduced by \[20\], GRPO is a reinforcement learning method specifically designed for large language models, obviating the need for additional value function approximation as in PPO. GRPO uses the average rewards of a group of sampled outputs as a baseline to calculate the advantages of each output. The objective of GRPO is defined as Eq. 2: $$\begin{align}
    \mathcal{J}_{GRPO}(\theta) &= \mathbb{E}_{[q\sim P(Q),\{o_i\}_{i=1}^G\sim \pi_{\theta_{old}}(O|q)]} \\
    &\frac{1}{G}\sum_{i=1}^G\frac{1}{\vert o_i\vert}\sum_{t=1}^{\vert o_i\vert}\{\min[\frac{\pi_{\theta}^{i,t}}{\pi_{\theta_{old}}^{i,t}}\hat{A}_{i,t},\textrm{clip}(\frac{\pi_{\theta}^{i,t}}{\pi_{\theta_{old}}^{i,t}}, 1-\epsilon, 1+\epsilon)\hat{A}_{i,t}]-\beta\mathbb{D}_{KL}[\pi_{\theta}\vert\vert\pi_{\textrm{ref}}]\},
\end{align}$$ where $\pi^{i,t}=\pi(o_{i,t}|q, o_{i,<t})$, G is the number of responses in a group. $\pi_{ref}$, $\pi_{\theta}$, and $\pi_{old}$ are reference, training, and sampling models, respectively. $q$ and $\{o_i\}_{i=1}^G$ are questions and generated responses set in training. The advantage of each responses $\hat{A}_i$ is calculated by $\hat{A}_i=\frac{r_i - \text{mean}(r_i)}{\text{std}(r_i)}$. Then this sequence-level advantage is applied to each token in the response as $\hat{A}_{i,t}$.

#### Reward Shaping.

We combine the rewards from both a rule-based verifier and the reward model to shape the overall reward signal. The rule-based verifier extracts potential answers from each response and compares them against the gold-standard answer.

Given that the output of the reward model is denoted as $r_m\in \mathbb{R}$, and the sparse reward from the rule-based verifier as $r_v\in\{0, 1\}$, the overall reward is calculated as follows: $$\begin{equation}
    r= \sigma(\alpha \cdot r_m) + (r_v - 1),
\end{equation}$$ where $\alpha$ is set as $0.5$ in all of our experiments.

This shaping mechanism ensures that correct responses consistently receive higher overall rewards compared to incorrect ones. Within each of the correct and incorrect groups, the responses are ranked based on the scores from the reward models. ecially in hard samples.

#### Implementations.

Our experiments are implemented based on the open-source RLHF framework ChatLearn[^5]. The core implementation of our rule-based verifier is similar to the one used in our evaluation[^6]. All policy models in different parameter sizes are trained with the same reward model. We sample 32 responses for each query. Considering a pair of queries and responses as a sample, the number of samples in one episode is 4,096 and 2,048 for training 7B and 72B, respectively. All models are trained with a 512 global batch size. The learning rates are $1\times 10^{-5}$ and $5\times 10^{-6}$ for 7B and 72B, respectively. And the KL coefficient for all training is $1\times 10^{-3}$. We mask all output tokens the Python executor provides in reinforcement learning of tool-integrated reasoning.

# 4 Decontamination

Decontamination is critical to ensuring unbiased model performance evaluation. Following prior work \[26\], we exclude potentially contaminated training samples using 13-gram matching. To improve the accuracy of this matching process, we perform text normalization, removing irrelevant punctuation and symbols. To further reduce false negatives, particularly for common mathematical expressions, we introduce an additional criterion: the ratio of the longest common subsequence must exceed $0.6$ for a sample to be considered contaminated. For pre-training data, we filter potentially contaminated samples against datasets such as GSM8K \[5\] and MATH \[8\]. When dealing with post-training data, including SFT data, RM training data, and the RL query set, we exclude any potentially contaminated problems or solutions across all reported evaluation datasets. These evaluation datasets include GSM8K \[5\], MATH \[8\], Minerva Math \[11\], Gaokao 2023 En \[15\], Olympiad Bench \[6\], College Math \[23\], MMLU STEM \[7\], GaoKao \[32\], CMATH \[25\], CN Middle School 24, AIME 24, and AMC 23. During the analysis of contaminated samples, we identify that some existing training datasets (e.g., the MATH training dataset) contain a significant proportion of problems that share highly similar concepts or structures with those found in test datasets. Although these variations are not exact duplicates, they could potentially compromise the integrity of our evaluation. Therefore, we continue to exclude such samples from the training corpora. Table 1 provides examples of similar problems identified across the training and test sets.

|  |  |
|:---|:---|
| **Problems from MATH train (filtered):** | **Problems from MATH test:** |
| What is the remainder when $1 + 2 + 3 + 4 + \dots + 9 + 10$ is divided by 8? | What is the remainder when $1 + 2 + 3 + 4 + \dots + 9 + 10$ is divided by 9? |
|  |  |
| For how many integer values of $n$ between 1 and 1000 inclusive does the decimal representation of $\frac{n}{1400}$ terminate? | For how many integer values of $n$ between 1 and 1000 inclusive does the decimal representation of $\frac{n}{1375}$ terminate? |
|  |  |
| Krista put 1 cent into her new bank on a Sunday morning. On Monday she put 2 cents into her bank. On Tuesday she put 4 cents into her bank, and she continued to double the amount of money she put into her bank each day for two weeks. On what day of the week did the total amount of money in her bank first exceed $\$2$? | Krista put 1 cent into her new bank on a Sunday morning. On Monday she put 2 cents into her bank. On Tuesday she put 4 cents into her bank, and she continued to double the amount of money she put into her bank each day for two weeks. On what day of the week did the total amount of money in her bank first exceed $\$5$? |

Table 1: Examples of filtered samples in the MATH training set with similar samples in the test set.

# 5 Evaluation

## 5.1 Base Models

We evaluate our Qwen2-Math and Qwen2.5-Math base models on three widely used English math benchmarks GSM8K \[5\], MATH \[8\], and MMLU-STEM \[7\]. In addition, we also evaluate three Chinese math benchmarks CMATH \[25\], GaoKao Math Cloze \[32\], and GaoKao Math QA \[32\]. All evaluations are tested with few-shot chain-of-thought prompting. The prompts of these benchmarks are shown in Appendix B. For general models, we report the results on LLama-3.1-8B/70B/405B \[1\] and Qwen2-1.5B/7B/72B \[26\]. For specific models, DeepSeekMath-Base-7B \[20\], DeepSeek-Coder-V2-Lite-Base \[34\], and Intermln2-Math-Base-20B \[27\] are used as baselines.

The results are shown in Table 2. We can see that the smallest model of the Qwen2.5-Math series, Qwen2.5-Math-1.5B, outperforms all specific baselines on GSM8K, MATH, CMATH, GaoKao Math Cloze, and Gaokao Math QA. Furthermore, the medium-size model, Qwen2.5-Math-7B, obtains 91.6 and 55.4 scores on GSM8K and MATH, which outperforms Qwen2-72B with 89.5 and 51.1, and Llama-3.1-405B with 89.0 and 53.8. Our flagship Qwen2.5-Math-72B achieves new SOTA on MATH, CMATH, Gaokao Math Cloze, and Gaokao Math QA, which obtains 66.8 on MATH. Compared to Qwen2-Math-1.5B/7B/72B, Qwen2.5-Math-1.5B/7B/72B have achieved significant improvements on all benchmarks. For example, Qwen2.5-Math-1.5B/7B/72B obtains 5.4, 5.0, 6.3 scores improvement on MATH, and 3.4, 12.2, 19.8 scores improvement on Gaokao Math QA, which demonstrates the effectiveness of our *Qwen Math corpus v2*.

|  | **<span class="smallcaps">En</span>** | **<span class="smallcaps">Zh</span>** |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-7 | **GSM8K** | **MATH** | **MMLU, STEM** | **CMATH** | **GaoKao, Math Cloze** | **GaoKao, Math QA** |
|  | *8-shot* | *4-shot* | *4-shot* | *6-shot* | *5-shot* | *4-shot* |
| *General Model* |  |  |  |  |  |  |
| Llama-3.1-8B | 56.7 | 20.3 | 53.1 | 51.5 | 8.5 | 28.5 |
| Llama-3.1-70B | 85.5 | 41.4 | 78.1 | 75.5 | 11.9 | 43.3 |
| Llama-3.1-405B | 89.0 | 53.8 | \- | \- | \- | \- |
| Qwen2-1.5B | 58.5 | 21.7 | 44.8 | 55.6 | 12.7 | 35.6 |
| Qwen2-7B | 79.9 | 44.2 | 67.6 | 76.7 | 37.3 | 51.6 |
| Qwen2-72B | 89.5 | 51.1 | 79.9 | 85.4 | 55.9 | 72.6 |
| *Specific Model* |  |  |  |  |  |  |
| DeepSeekMath-Base-7B | 64.2 | 36.2 | 56.5 | 71.7 | 20.3 | 40.7 |
| DeepSeek-Coder-V2-Lite-Base | 68.3 | 38.1 | 59.5 | 77.8 | 25.4 | 51.3 |
| Internlm2-Math-Base-20B | 68.2 | 30.4 | 63.0 | 65.9 | 16.9 | 40.2 |
| Qwen2-Math-1.5B | 71.3 | 44.4 | 50.4 | 79.6 | 37.3 | 50.7 |
| Qwen2-Math-7B | 80.4 | 50.4 | 65.7 | 83.2 | 48.3 | 57.3 |
| Qwen2-Math-72B | 89.1 | 60.5 | 79.1 | 86.4 | 72.9 | 69.5 |
| **Qwen2.5-Math-1.5B** | 76.8 | 49.8 | 51.3 | 83.0 | 47.5 | 54.1 |
| **Qwen2.5-Math-7B** | **91.6** | 55.4 | 67.8 | 85.0 | 57.6 | 69.5 |
| **Qwen2.5-Math-72B** | 90.8 | **66.8** | **82.8** | **89.7** | **72.9** | **86.3** |

Table 2: The results of Qwen2.5-Math and other base models on English and Chinese mathematical benchmarks. Models are evaluated with few-shot chain-of-thought prompting.

![](images/7890214471afb80abebd151ed0fbfbe56c850d65cb4f2fb40bfc1bce092c86b2.webp)

Figure 3: The Performance of Qwen2.5-Math-1.5/7/72B-Instruct on MATH by CoT compared to models of the same size.

## 5.2 Instruction Models

We evaluate Qwen2-Math-Instruct on mathematical benchmarks in both English and Chinese. In addition to the widely-used benchmarks, such as GSM8K \[5\] and MATH \[8\], we also involve more exams that are more challenging to fully inspect the capabilities of Qwen2-Math-Instruct and Qwen2.5-Math-Instruct, such as OlympiadBench \[6\], CollegeMath \[22\], GaoKao 2023 En \[15\], AIME2024 [^7], and AMC2023 [^8]. For Chinese mathematical benchmarks, we use CMATH \[25\], GaoKao (including GaoKao I/II 2024 [^9], GaoKao-Math-QA \[32\], GaoKao-Math-Cloze \[32\] and 91 collected GaoKao problems in 2024), and CN Middle School 24 (101 collected problems from China High School Entrance Examination in 2024). We report greedy, Maj@8, and RM@8 performance on all benchmarks in the zero-shot setting, except for the multi-choice benchmarks (including MMLU STEM and multiple-choice problems in GaoKao and CN Middle School 24) with a 5-shot setting.

We take Qwen2-1.5/7/72B-Instruct \[26\], Llama-3.1-8/70B-instruct \[1\], and GPT4o-2024-08-06 \[17\] as general model baselines. Besides, DeepSeekMath-7B-RL \[20\], DeepSeek-Coder-V2-Lite-Instruct \[34\], Interlm2-math-plus-7B/20B/mixtral8x7B \[27\], Mathstral-7B-v0.1 \[16\], NuminaMath-7/72B-CoT \[14\] are taken as specific-model baselines.

<table>
<caption>Table 3: The results of Qwen2.5-Math-Instruct and other instruct models on English benchmarks. For CoT, we report few-shot pass@1 performance on MMLU(STEM) and zero-shot pass@1 performance on other benchmarks. For PoT, all benchmarks are evaluated in the zero-shot setting. Except for the pass@1 scores, we also provide the Qwen2-Math and Qwen2.5-Math performance with majority voting and reward model best-of-N among 8 sampled responses. Best pass@1 performance in CoT and TIR are marked in <strong>bold</strong>.</caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;">EN</th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-9</span></td>
<td style="text-align: center;">GSM8K</td>
<td style="text-align: center;">MATH</td>
<td style="text-align: center;">Minerva, Math</td>
<td style="text-align: center;">GaoKao, 2023 En</td>
<td style="text-align: center;">Olympiad, Bench</td>
<td style="text-align: center;">College, Math</td>
<td style="text-align: center;">MMLU, STEM</td>
<td style="text-align: center;">Avg.</td>
</tr>
<tr>
<td style="text-align: left;"><strong><span class="smallcaps">Chain-of-Thought</span></strong></td>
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
<td style="text-align: left;">GPT-4o-2024-08-06</td>
<td style="text-align: center;">92.9</td>
<td style="text-align: center;">81.1</td>
<td style="text-align: center;">36.8</td>
<td style="text-align: center;">67.5</td>
<td style="text-align: center;">43.3</td>
<td style="text-align: center;">48.5</td>
<td style="text-align: center;">64.2</td>
<td style="text-align: center;">62.0</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeekMath-7B-RL</td>
<td style="text-align: center;">88.2</td>
<td style="text-align: center;">52.4</td>
<td style="text-align: center;">20.6</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">19.0</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">46.6</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-Coder-V2-Lite-Instruct</td>
<td style="text-align: center;">87.6</td>
<td style="text-align: center;">61.0</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;">56.1</td>
<td style="text-align: center;">26.4</td>
<td style="text-align: center;">39.8</td>
<td style="text-align: center;">68.6</td>
<td style="text-align: center;">52.7</td>
</tr>
<tr>
<td style="text-align: left;">Internlm2-math-plus-7B</td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">54.4</td>
<td style="text-align: center;">17.3</td>
<td style="text-align: center;">50.1</td>
<td style="text-align: center;">18.8</td>
<td style="text-align: center;">36.2</td>
<td style="text-align: center;">55.2</td>
<td style="text-align: center;">45.1</td>
</tr>
<tr>
<td style="text-align: left;">Internlm2-math-plus-20B</td>
<td style="text-align: center;">87.9</td>
<td style="text-align: center;">56.5</td>
<td style="text-align: center;">20.2</td>
<td style="text-align: center;">51.9</td>
<td style="text-align: center;">23.1</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">63.5</td>
<td style="text-align: center;">48.7</td>
</tr>
<tr>
<td style="text-align: left;">Internlm2-math-plus-mixtral8x7B</td>
<td style="text-align: center;">92.1</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;">26.8</td>
<td style="text-align: center;">49.6</td>
<td style="text-align: center;">25.0</td>
<td style="text-align: center;">37.5</td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">51.8</td>
</tr>
<tr>
<td style="text-align: left;">Mathstral-7B-v0.1</td>
<td style="text-align: center;">84.9</td>
<td style="text-align: center;">56.6</td>
<td style="text-align: center;">16.2</td>
<td style="text-align: center;">46.0</td>
<td style="text-align: center;">21.5</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">64.0</td>
<td style="text-align: center;">46.1</td>
</tr>
<tr>
<td style="text-align: left;">NuminaMath-7B-CoT</td>
<td style="text-align: center;">75.4</td>
<td style="text-align: center;">55.2</td>
<td style="text-align: center;">19.1</td>
<td style="text-align: center;">47.5</td>
<td style="text-align: center;">19.9</td>
<td style="text-align: center;">36.9</td>
<td style="text-align: center;">60.8</td>
<td style="text-align: center;">45.0</td>
</tr>
<tr>
<td style="text-align: left;">NuminaMath-72B-CoT</td>
<td style="text-align: center;">90.8</td>
<td style="text-align: center;">66.7</td>
<td style="text-align: center;">25.0</td>
<td style="text-align: center;">58.4</td>
<td style="text-align: center;">32.6</td>
<td style="text-align: center;">39.7</td>
<td style="text-align: center;">64.5</td>
<td style="text-align: center;">54.0</td>
</tr>
<tr>
<td style="text-align: left;">Llama-3.1-8B-Instruct</td>
<td style="text-align: center;">76.6</td>
<td style="text-align: center;">47.2</td>
<td style="text-align: center;">21.7</td>
<td style="text-align: center;">38.4</td>
<td style="text-align: center;">15.4</td>
<td style="text-align: center;">33.8</td>
<td style="text-align: center;">60.5</td>
<td style="text-align: center;">41.9</td>
</tr>
<tr>
<td style="text-align: left;">Llama-3.1-70B-Instruct</td>
<td style="text-align: center;">94.1</td>
<td style="text-align: center;">65.7</td>
<td style="text-align: center;">34.2</td>
<td style="text-align: center;">54.0</td>
<td style="text-align: center;">27.7</td>
<td style="text-align: center;">42.5</td>
<td style="text-align: center;">80.4</td>
<td style="text-align: center;">56.9</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2-1.5B-Instruct</td>
<td style="text-align: center;">64.1</td>
<td style="text-align: center;">25.1</td>
<td style="text-align: center;">5.5</td>
<td style="text-align: center;">19.7</td>
<td style="text-align: center;">4.1</td>
<td style="text-align: center;">10.4</td>
<td style="text-align: center;">46.2</td>
<td style="text-align: center;">25.0</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2-7B-Instruct</td>
<td style="text-align: center;">85.7</td>
<td style="text-align: center;">52.9</td>
<td style="text-align: center;">19.5</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">21.3</td>
<td style="text-align: center;">24.5</td>
<td style="text-align: center;">68.2</td>
<td style="text-align: center;">44.1</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2-72B-Instruct</td>
<td style="text-align: center;">93.2</td>
<td style="text-align: center;">69.0</td>
<td style="text-align: center;">31.6</td>
<td style="text-align: center;">58.7</td>
<td style="text-align: center;">33.2</td>
<td style="text-align: center;">43.2</td>
<td style="text-align: center;"><strong>84.4</strong></td>
<td style="text-align: center;">59.0</td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-1.5B-Instruct</td>
<td style="text-align: center;">84.2</td>
<td style="text-align: center;">69.4</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;">59.7</td>
<td style="text-align: center;">31.3</td>
<td style="text-align: center;">44.2</td>
<td style="text-align: center;">54.9</td>
<td style="text-align: center;">53.3</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-7B-Instruct</td>
<td style="text-align: center;">89.9</td>
<td style="text-align: center;">75.1</td>
<td style="text-align: center;">34.6</td>
<td style="text-align: center;">62.1</td>
<td style="text-align: center;">38.2</td>
<td style="text-align: center;">45.9</td>
<td style="text-align: center;">63.8</td>
<td style="text-align: center;">58.5</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-72B-Instruct</td>
<td style="text-align: center;"><strong>96.7</strong></td>
<td style="text-align: center;">84.0</td>
<td style="text-align: center;">40.1</td>
<td style="text-align: center;">68.3</td>
<td style="text-align: center;">43.0</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">65.7</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-1.5B-Instruct</strong></td>
<td style="text-align: center;">84.8</td>
<td style="text-align: center;">75.8</td>
<td style="text-align: center;">29.4</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">38.1</td>
<td style="text-align: center;">47.7</td>
<td style="text-align: center;">57.5</td>
<td style="text-align: center;">56.9</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-7B-Instruct</strong></td>
<td style="text-align: center;">95.2</td>
<td style="text-align: center;">83.6</td>
<td style="text-align: center;">37.1</td>
<td style="text-align: center;">66.8</td>
<td style="text-align: center;">41.6</td>
<td style="text-align: center;">46.8</td>
<td style="text-align: center;">71.9</td>
<td style="text-align: center;">62.9</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-72B-Instruct</strong></td>
<td style="text-align: center;">95.9</td>
<td style="text-align: center;"><strong>85.9</strong></td>
<td style="text-align: center;"><strong>44.1</strong></td>
<td style="text-align: center;"><strong>71.9</strong></td>
<td style="text-align: center;"><strong>49.0</strong></td>
<td style="text-align: center;"><strong>49.5</strong></td>
<td style="text-align: center;">80.8</td>
<td style="text-align: center;"><strong>68.2</strong></td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"><strong><span class="smallcaps">Tool-integrated Reasoning</span></strong></td>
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
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-1.5B-Instruct</strong></td>
<td style="text-align: center;">83.7</td>
<td style="text-align: center;">79.9</td>
<td style="text-align: center;">33.5</td>
<td style="text-align: center;">67.8</td>
<td style="text-align: center;">49.2</td>
<td style="text-align: center;">54.8</td>
<td style="text-align: center;">56.9</td>
<td style="text-align: center;">60.8</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-7B-Instruct</strong></td>
<td style="text-align: center;">94.6</td>
<td style="text-align: center;">85.2</td>
<td style="text-align: center;">39.0</td>
<td style="text-align: center;">71.4</td>
<td style="text-align: center;">55.6</td>
<td style="text-align: center;">56.0</td>
<td style="text-align: center;">70.1</td>
<td style="text-align: center;">67.4</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-72B-Instruct</strong></td>
<td style="text-align: center;"><strong>95.8</strong></td>
<td style="text-align: center;"><strong>88.1</strong></td>
<td style="text-align: center;"><strong>48.2</strong></td>
<td style="text-align: center;"><strong>75.3</strong></td>
<td style="text-align: center;"><strong>60.6</strong></td>
<td style="text-align: center;"><strong>57.7</strong></td>
<td style="text-align: center;"><strong>82.3</strong></td>
<td style="text-align: center;"><strong>72.6</strong></td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
</tbody>
</table>

<table>
<caption>Table 4: The results of Qwen2.5-Math-Instruct and other instruct models on Chinese benchmarks. </caption>
<thead>
<tr>
<th style="text-align: left;"></th>
<th style="text-align: center;">ZH</th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
<th style="text-align: center;"></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><span>2-5</span></td>
<td style="text-align: center;">GaoKao</td>
<td style="text-align: center;">CMATH</td>
<td style="text-align: center;">CN Middle, School 24</td>
<td style="text-align: center;">Avg.</td>
</tr>
<tr>
<td style="text-align: left;"><strong><span class="smallcaps">Chain-of-Thought</span></strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">GPT-4o-2024-08-06</td>
<td style="text-align: center;">42.6</td>
<td style="text-align: center;">92.5</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">65.2</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeekMath-7B-RL</td>
<td style="text-align: center;">33.6</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">67.3</td>
<td style="text-align: center;">62.5</td>
</tr>
<tr>
<td style="text-align: left;">DeepSeek-Coder-V2-Lite-Instruct</td>
<td style="text-align: center;">51.1</td>
<td style="text-align: center;">89.8</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">69.1</td>
</tr>
<tr>
<td style="text-align: left;">Internlm2-math-plus-7B</td>
<td style="text-align: center;">34.5</td>
<td style="text-align: center;">82.7</td>
<td style="text-align: center;">32.7</td>
<td style="text-align: center;">50.0</td>
</tr>
<tr>
<td style="text-align: left;">Internlm2-math-plus-20B</td>
<td style="text-align: center;">36.1</td>
<td style="text-align: center;">81.3</td>
<td style="text-align: center;">33.7</td>
<td style="text-align: center;">50.4</td>
</tr>
<tr>
<td style="text-align: left;">Internlm2-math-plus-mixtral8x7B</td>
<td style="text-align: center;">37.3</td>
<td style="text-align: center;">85.7</td>
<td style="text-align: center;">39.6</td>
<td style="text-align: center;">54.2</td>
</tr>
<tr>
<td style="text-align: left;">Mathstral-7B-v0.1</td>
<td style="text-align: center;">31.6</td>
<td style="text-align: center;">76.7</td>
<td style="text-align: center;">42.6</td>
<td style="text-align: center;">50.3</td>
</tr>
<tr>
<td style="text-align: left;">NuminaMath-7B-CoT</td>
<td style="text-align: center;">36.4</td>
<td style="text-align: center;">78.2</td>
<td style="text-align: center;">60.4</td>
<td style="text-align: center;">58.3</td>
</tr>
<tr>
<td style="text-align: left;">NuminaMath-72B-CoT</td>
<td style="text-align: center;">47.9</td>
<td style="text-align: center;">87.3</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;">70.1</td>
</tr>
<tr>
<td style="text-align: left;">Llama-3.1-8B-Instruct</td>
<td style="text-align: center;">30.4</td>
<td style="text-align: center;">64.8</td>
<td style="text-align: center;">43.6</td>
<td style="text-align: center;">46.3</td>
</tr>
<tr>
<td style="text-align: left;">Llama-3.1-70B-Instruct</td>
<td style="text-align: center;">41.7</td>
<td style="text-align: center;">86.7</td>
<td style="text-align: center;">59.4</td>
<td style="text-align: center;">62.6</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2-1.5B-Instruct</td>
<td style="text-align: center;">17.0</td>
<td style="text-align: center;">65.5</td>
<td style="text-align: center;">31.7</td>
<td style="text-align: center;">38.1</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2-7B-Instruct</td>
<td style="text-align: center;">35.1</td>
<td style="text-align: center;">83.5</td>
<td style="text-align: center;">54.5</td>
<td style="text-align: center;">57.7</td>
</tr>
<tr>
<td style="text-align: left;">Qwen2-72B-Instruct</td>
<td style="text-align: center;">54.6</td>
<td style="text-align: center;">92.2</td>
<td style="text-align: center;">74.3</td>
<td style="text-align: center;">73.7</td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-1.5B-Instruct</td>
<td style="text-align: center;">46.5</td>
<td style="text-align: center;">84.2</td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">65.7</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-7B-Instruct</td>
<td style="text-align: center;">49.0</td>
<td style="text-align: center;">90.0</td>
<td style="text-align: center;">69.3</td>
<td style="text-align: center;">69.4</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-72B-Instruct</td>
<td style="text-align: center;">59.8</td>
<td style="text-align: center;">92.8</td>
<td style="text-align: center;">77.2</td>
<td style="text-align: center;">76.6</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-1.5B-Instruct</strong></td>
<td style="text-align: center;">62.4</td>
<td style="text-align: center;">89.7</td>
<td style="text-align: center;">76.2</td>
<td style="text-align: center;">76.1</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-7B-Instruct</strong></td>
<td style="text-align: center;">66.3</td>
<td style="text-align: center;">91.8</td>
<td style="text-align: center;">73.3</td>
<td style="text-align: center;">77.1</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-72B-Instruct</strong></td>
<td style="text-align: center;"><strong>68.6</strong></td>
<td style="text-align: center;"><strong>94.3</strong></td>
<td style="text-align: center;"><strong>79.2</strong></td>
<td style="text-align: center;"><strong>82.7</strong></td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"><strong><span class="smallcaps">Tool-integrated Reasoning</span></strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-1.5B-Instruct</strong></td>
<td style="text-align: center;">59.6</td>
<td style="text-align: center;">89.3</td>
<td style="text-align: center;">71.3</td>
<td style="text-align: center;">73.4</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-7B-Instruct</strong></td>
<td style="text-align: center;">62.9</td>
<td style="text-align: center;">90.5</td>
<td style="text-align: center;">75.2</td>
<td style="text-align: center;">76.2</td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;"><strong>Qwen2.5-Math-72B-Instruct</strong></td>
<td style="text-align: center;"><strong>68.5</strong></td>
<td style="text-align: center;"><strong>93.0</strong></td>
<td style="text-align: center;"><strong>78.2</strong></td>
<td style="text-align: center;"><strong>79.9</strong></td>
</tr>
<tr>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>10, 0, 15</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@8}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
<td style="text-align: center;">[RGB]<span>84, 89, 247</span><span><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟾</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@8}}</annotation></semantics></math></span></td>
</tr>
</tbody>
</table>

Let us first analyze the performance on English benchmarks. As shown in Table 3, we can draw the following conclusions: (1) Qwen2-Math-Instruct has demonstrated exceptional capabilities. The 1.5B model achieves an average score higher than any sub-70B model currently available. The 7B model performs on par with Qwen2-72B-Instruct, and Qwen2-Math-72B-Instruct surpasses the latest version of GPT-4o by 3.7 points. (2) The performance of Qwen2.5-Math-Instruct represents a further upgrade over Qwen2-Math-Instruct. In the traditional CoT mode, the 1.5B and 7B Qwen2.5-Math-Instruct models achieve results comparable to the 7B and 72B Qwen2-Math-Instruct models, respectively, demonstrating a cross-scale improvement. Qwen2.5-Math-72B-Instruct achieves an average score of 2.5 points ahead of the current best model and is 6.2 points higher than GPT-4o. This shows that our improvements in training data and strategy can provide an alternative pathway for performance enhancements beyond simply increasing model size. (3) The TIR mode introduced in Qwen2.5-Math-Instruct is highly effective. With the assistance of a Python Interpreter, the 7B model already matches the performance of Qwen2.5-Math-72B-Instruct. This indicates that precise mathematical calculations via external tools can significantly aid LLM reasoning. In many cases, the reasoning process of LLMs is sound, but computational errors can arise. (4) Our RM performs exceptionally well. Across almost all benchmarks and models, RM@N scores are substantially better than Maj@N scores. This provides a reliable performance oracle for improving reinforcement learning strategies in the future. It is likely that we may soon see models with greedy decoding exceeding 90 points on MATH, even for the 7B scale.

![](images/7bec8d32626e057dac186844cdba27623d9e4a885612a4dbe64087cb91b731f6.webp)

Figure 4: The Performance of Qwen2.5-Math-1.5/7/72B-Instruct by using TIR compared to using CoT. We use blue color to represent the performance of TIR, and orange to represent the performance of CoT. It can be seen that TIR can achieve further performance improvement compared to CoT.

Let’s now shift our attention to Table 4 to analyze the performance on the Chinese benchmarks. For Qwen2-Math-Instruct, no specifically Chinese mathematics-related training data was incorporated. However, thanks to Qwen2’s strong language transfer capabilities, the Qwen2-Math-1.5B-Instruct model has already surpassed GPT-4o in terms of the average Chinese score. During the development of Qwen2.5-Math-Instruct, we intentionally integrated Chinese-specific math post-training data, resulting in substantial improvements in Chinese performance. The Qwen2.5-Math-1.5B-Instruct model achieves results similar to Qwen2-Math-72B-Instruct, while Qwen2.5-Math-72B-Instruct outperforms GPT-4o by an impressive 17.5 points. Our RM also exhibits strong performance in Chinese benchmarks. Similar to our results in English, RM@N scores consistently surpass Maj@N scores, highlighting its effectiveness. However, one key difference from the English results is that the TIR mode in Chinese does not show a significant performance advantage over the CoT mode. We will continue to investigate this aspect in future research.

Lastly, we intend to evaluate the model’s ability to solve complex mathematical problems on highly challenging competition benchmarks such as AIME 2024 and AMC 2023. As shown in Table 5, we observe a significant improvement in performance on difficult problems with Qwen2.5-Math-Instruct compared to Qwen2-Math-Instruct. With the support of the RM, Qwen2.5-Math-1.5B-Instruct, using the RM@256 in CoT mode, successfully solves 29 out of 40 problems on AMC 2023, significantly outperforming NuminaMath-72B CoT. Moreover, Qwen2.5-Math-72B-Instruct nearly achieves a perfect score in TIR mode, solving almost all the problems. We attribute this impressive performance to the extensive amounts of challenging mathematical data collected and synthesized during pre-training. On the extremely difficult AIME 2024 benchmark, Claude3 Opus, GPT-4 Turbo, and Gemini 1.5 Pro manage to solve only 1 or 2 questions out of 30. In contrast, Qwen2.5-Math-72B-Instruct solves 9 problems in Greedy decoding CoT mode and 12 problems in TIR mode. With the help of the RM, Qwen2.5-Math-7B-Instruct could even solve up to 21 problems, further demonstrating the outstanding mathematical problem-solving ability of Qwen2.5-Math-Instruct.

<table>
<caption>Table 5: The results on the mathematics competition problems. </caption>
<thead>
<tr>
<th style="text-align: left;"><strong><span class="smallcaps">Model</span></strong></th>
<th style="text-align: center;"><strong>AIME24</strong></th>
<th style="text-align: center;"><strong>AMC23</strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style="text-align: left;"><strong><span class="smallcaps">Chain-of-Thought</span></strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td style="text-align: left;">Claude 3 Opus</td>
<td style="text-align: center;">2/30</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">GPT-4 Turbo</td>
<td style="text-align: center;">1/30</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: left;">Gemini 1.5 Pro</td>
<td style="text-align: center;">2/30</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Gemini Math-Specialized 1.5 Pro</td>
<td style="text-align: center;">7/30</td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td style="text-align: center;">8/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">-</td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">NuminaMath-72B CoT</td>
<td style="text-align: center;">1/30</td>
<td style="text-align: center;">21/40</td>
</tr>
<tr>
<td style="text-align: center;">3/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">24/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-1.5B-Instruct</td>
<td style="text-align: center;">1/30</td>
<td style="text-align: center;">18/40</td>
</tr>
<tr>
<td style="text-align: center;">5/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">25/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2-Math-7B-Instruct</td>
<td style="text-align: center;">4/30</td>
<td style="text-align: center;">25/40</td>
</tr>
<tr>
<td style="text-align: center;">6/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">29/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="4" style="text-align: left;">Qwen2-Math-72B-Instruct</td>
<td style="text-align: center;">6/30</td>
<td style="text-align: center;">24/40</td>
</tr>
<tr>
<td style="text-align: center;">8/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">29/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: center;">9/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">29/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: center;">11/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">28/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2.5-Math-1.5B-Instruct</td>
<td style="text-align: center;">3/30</td>
<td style="text-align: center;">24/40</td>
</tr>
<tr>
<td style="text-align: center;">10/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">29/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2.5-Math-7B-Instruct</td>
<td style="text-align: center;">5/30</td>
<td style="text-align: center;">25/40</td>
</tr>
<tr>
<td style="text-align: center;">10/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">30/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="4" style="text-align: left;">Qwen2.5-Math-72B-Instruct</td>
<td style="text-align: center;">9/30</td>
<td style="text-align: center;">28/40</td>
</tr>
<tr>
<td style="text-align: center;">9/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;"><strong>30/40</strong><span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: center;"><strong>13/30</strong><span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">29/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: center;">13/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">30/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"><strong><span class="smallcaps">Tool-integrated Reasoning</span></strong></td>
<td style="text-align: center;"></td>
<td style="text-align: center;"></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2.5-Math-1.5B-Instruct</td>
<td style="text-align: center;">7/30</td>
<td style="text-align: center;">20/40</td>
</tr>
<tr>
<td style="text-align: center;">9/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">31/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">18/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">36/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">9/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">32/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">19/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">36/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="2" style="text-align: left;">Qwen2.5-Math-7B-Instruct</td>
<td style="text-align: center;">6/30</td>
<td style="text-align: center;">27/40</td>
</tr>
<tr>
<td style="text-align: center;">13/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">31/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;"><strong>21/30</strong><span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">33/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">14/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">31/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">21/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">35/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td rowspan="4" style="text-align: left;">Qwen2.5-Math-72B-Instruct</td>
<td style="text-align: center;">12/30</td>
<td style="text-align: center;">28/40</td>
</tr>
<tr>
<td style="text-align: center;">14/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">36/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: center;">18/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
<td style="text-align: center;">37/40<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟼𝟺</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@64}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: center;">16/30<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;">36/40<span style="color: 10, 0, 15"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚖𝚊𝚓@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{maj@256}}</annotation></semantics></math></span></td>
</tr>
<tr>
<td style="text-align: left;"></td>
<td style="text-align: center;">19/30<span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
<td style="text-align: center;"><strong>39/40</strong><span style="color: 84, 89, 247"><math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><msub><mi></mi><mtext mathvariant="monospace">𝚛𝚖@𝟸𝟻𝟼</mtext></msub><annotation encoding="application/x-tex">_{\texttt{rm@256}}</annotation></semantics></math></span></td>
</tr>
</tbody>
</table>

# 6 Conclusion

In this report, we introduce Qwen2.5-Math, which features several key technical highlights: (1) extensive use of synthesized mathematical data from Qwen2-Math during the pre-training phase, (2) iterative generation of fine-tuning data and reinforcement training guided by the reward model during the post-training and inference phase and (3) support for bilingual (English and Chinese) queries, along with chain-of-thought and tool-integrated reasoning capabilities. As a result, Qwen2.5-Math represents the most advanced open-source math model series to date. The Qwen2.5-Math-1.5B-Instruct model already surpasses most previous 70B math models, while the Qwen2.5-Math-7B-Instruct matches the performance of Qwen2-Math-72B-Instruct. Our flagship model, Qwen2.5-Math-7B-Instruct, outperforms Qwen2-Math-72B-Instruct with an average score increase of 4.4 points across 7 datasets. We hope that the advances we’ve made with specialized models like Qwen2.5-Math will continue to strengthen the overall capabilities of the Qwen model and bring us closer to achieving artificial general intelligence.

# Acknowledgements

We sincerely appreciate the support from other members of the Qwen team. We would also like to thank the ChatLearn team from PAI, Alibaba, for their infrastructure support of large-scale reinforcement learning.

## References

[1] AI@Meta. Llama 3 model card, 2024. URL <https://github.com/meta-llama/llama3/blob/main/MODEL_CARD.md>.

[2] Zhangir Azerbayev, Hailey Schoelkopf, Keiran Paster, Marco Dos Santos, Stephen Marcus McAleer, Albert Q. Jiang, Jia Deng, Stella Biderman, and Sean Welleck. Llemma: An open language model for mathematics. In *ICLR*. OpenReview.net, 2024.

[3] Andrei Z. Broder. Identifying and filtering near-duplicate documents. In *CPM*, volume 1848 of *Lecture Notes in Computer Science*, pp. 1–10. Springer, 2000.

[4] Boxi Cao, Keming Lu, Xinyu Lu, Jiawei Chen, Mengjie Ren, Hao Xiang, Peilin Liu, Yaojie Lu, Ben He, Xianpei Han, Le Sun, Hongyu Lin, and Bowen Yu. Towards scalable automated alignment of LLMs: A survey. *CoRR*, abs/2406.01252, 2024.

[5] Karl Cobbe, Vineet Kosaraju, Mohammad Bavarian, Mark Chen, Heewoo Jun, Lukasz Kaiser, Matthias Plappert, Jerry Tworek, Jacob Hilton, Reiichiro Nakano, Christopher Hesse, and John Schulman. Training verifiers to solve math word problems. *CoRR*, abs/2110.14168, 2021.

[6] Chaoqun He, Renjie Luo, Yuzhuo Bai, Shengding Hu, Zhen Leng Thai, Junhao Shen, Jinyi Hu, Xu Han, Yujie Huang, Yuxiang Zhang, Jie Liu, Lei Qi, Zhiyuan Liu, and Maosong Sun. Olympiadbench: A challenging benchmark for promoting AGI with olympiad-level bilingual multimodal scientific problems. In *ACL (1)*, pp. 3828–3850. Association for Computational Linguistics, 2024.

[7] Dan Hendrycks, Collin Burns, Steven Basart, Andy Zou, Mantas Mazeika, Dawn Song, and Jacob Steinhardt. Measuring massive multitask language understanding. In *ICLR*. OpenReview.net, 2021.

[8] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the MATH dataset. In *NeurIPS Datasets and Benchmarks*, 2021.

[9] Armand Joulin, Edouard Grave, Piotr Bojanowski, Matthijs Douze, Hervé Jégou, and Tomás Mikolov. Fasttext.zip: Compressing text classification models. *CoRR*, abs/1612.03651, 2016.

[10] Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay V. Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models. In *NeurIPS*, 2022.

[11] Aitor Lewkowycz, Anders Andreassen, David Dohan, Ethan Dyer, Henryk Michalewski, Vinay V. Ramasesh, Ambrose Slone, Cem Anil, Imanol Schlag, Theo Gutman-Solo, Yuhuai Wu, Behnam Neyshabur, Guy Gur-Ari, and Vedant Misra. Solving quantitative reasoning problems with language models. In Sanmi Koyejo, S. Mohamed, A. Agarwal, Danielle Belgrave, K. Cho, and A. Oh (eds.), *Advances in Neural Information Processing Systems 35: Annual Conference on Neural Information Processing Systems 2022, NeurIPS 2022, New Orleans, LA, USA, November 28 - December 9, 2022*, 2022.

[12] Chengpeng Li, Guanting Dong, Mingfeng Xue, Ru Peng, Xiang Wang, and Dayiheng Liu. Dotamath: Decomposition of thought with code assistance and self-correction for mathematical reasoning, 2024. URL <https://arxiv.org/abs/2407.04078>.

[13] Chengpeng Li, Zheng Yuan, Hongyi Yuan, Guanting Dong, Keming Lu, Jiancan Wu, Chuanqi Tan, Xiang Wang, and Chang Zhou. Mugglemath: Assessing the impact of query and response augmentation on math reasoning. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), ACL 2024, Bangkok, Thailand, August 11-16, 2024*, pp. 10230–10258. Association for Computational Linguistics, 2024.

[14] Jia LI, Edward Beeching, Lewis Tunstall, Ben Lipkin, Roman Soletskyi, Shengyi Costa Huang, Kashif Rasul, Longhui Yu, Albert Jiang, Ziju Shen, Zihan Qin, Bin Dong, Li Zhou, Yann Fleureau, Guillaume Lample, and Stanislas Polu. Numinamath. <a href="[https://github.com/project-numina/aimo-progress-prize](https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf)" class="uri">[https://github.com/project-numina/aimo-progress-prize](https://github.com/project-numina/aimo-progress-prize/blob/main/report/numina_dataset.pdf)</a>, 2024.

[15] Minpeng Liao, Chengxi Li, Wei Luo, Jing Wu, and Kai Fan. math reasoning with code interpreter output - A reproducible pipeline. In Lun-Wei Ku, Andre Martins, and Vivek Srikumar (eds.), *Findings of the Association for Computational Linguistics, ACL 2024, Bangkok, Thailand and virtual meeting, August 11-16, 2024*, pp. 905–924. Association for Computational Linguistics, 2024.

[16] Team Mistral-AI. Mathstral. *https://mistral.ai/news/mathstral/*, 2024.

[17] OpenAI. Hello GPT-4o, 2024. URL <https://openai.com/index/hello-gpt-4o/>.

[18] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, John Schulman, Jacob Hilton, Fraser Kelton, Luke Miller, Maddie Simens, Amanda Askell, Peter Welinder, Paul F Christiano, Jan Leike, and Ryan Lowe. Training language models to follow instructions with human feedback. In S. Koyejo, S. Mohamed, A. Agarwal, D. Belgrave, K. Cho, and A. Oh (eds.), *Advances in Neural Information Processing Systems*, volume 35, pp. 27730–27744. Curran Associates, Inc., 2022. URL <https://proceedings.neurips.cc/paper_files/paper/2022/file/b1efde53be364a73914f58805a001731-Paper-Conference.pdf>.

[19] Team Qwen. Introducing qwen2-math. *https://qwenlm.github.io/blog/qwen2-math/*, 2024.

[20] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Junxiao Song, Mingchuan Zhang, Y. K. Li, Y. Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. *CoRR*, abs/2402.03300, 2024.

[21] Avi Singh, John D. Co-Reyes, Rishabh Agarwal, Ankesh Anand, Piyush Patil, Xavier Garcia, Peter J. Liu, James Harrison, Jaehoon Lee, Kelvin Xu, Aaron Parisi, Abhishek Kumar, Alex Alemi, Alex Rizkowsky, Azade Nova, Ben Adlam, Bernd Bohnet, Gamaleldin Elsayed, Hanie Sedghi, Igor Mordatch, Isabelle Simpson, Izzeddin Gur, Jasper Snoek, Jeffrey Pennington, Jiri Hron, Kathleen Kenealy, Kevin Swersky, Kshiteej Mahajan, Laura Culp, Lechao Xiao, Maxwell L. Bileschi, Noah Constant, Roman Novak, Rosanne Liu, Tris Warkentin, Yundi Qian, Yamini Bansal, Ethan Dyer, Behnam Neyshabur, Jascha Sohl-Dickstein, and Noah Fiedel. Beyond human data: Scaling self-training for problem-solving with language models, 2024. URL <https://arxiv.org/abs/2312.06585>.

[22] Zhengyang Tang, Xingxing Zhang, Benyou Wang, and Furu Wei. Mathscale: Scaling instruction tuning for mathematical reasoning. In *ICML*. OpenReview.net, 2024.

[23] Zhengyang Tang, Xingxing Zhang, Benyou Wang, and Furu Wei. Mathscale: Scaling instruction tuning for mathematical reasoning. In *Forty-first International Conference on Machine Learning, ICML 2024, Vienna, Austria, July 21-27, 2024*. OpenReview.net, 2024. URL <https://openreview.net/forum?id=Kjww7ZN47M>.

[24] Jason Wei, Xuezhi Wang, Dale Schuurmans, Maarten Bosma, Fei Xia, Ed Chi, Quoc V Le, Denny Zhou, et al. Chain-of-thought prompting elicits reasoning in large language models. *Advances in Neural Information Processing Systems*, 35: 24824–24837, 2022.

[25] Tianwen Wei, Jian Luan, Wei Liu, Shuang Dong, and Bin Wang. can your language model pass chinese elementary school math test? *CoRR*, abs/2306.16636, 2023.

[26] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jialong Tang, Jialin Wang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Ma, Jianxin Yang, Jin Xu, Jingren Zhou, Jinze Bai, Jinzheng He, Junyang Lin, Kai Dang, Keming Lu, Keqin Chen, Kexin Yang, Mei Li, Mingfeng Xue, Na Ni, Pei Zhang, Peng Wang, Ru Peng, Rui Men, Ruize Gao, Runji Lin, Shijie Wang, Shuai Bai, Sinan Tan, Tianhang Zhu, Tianhao Li, Tianyu Liu, Wenbin Ge, Xiaodong Deng, Xiaohuan Zhou, Xingzhang Ren, Xinyu Zhang, Xipin Wei, Xuancheng Ren, Xuejing Liu, Yang Fan, Yang Yao, Yichang Zhang, Yu Wan, Yunfei Chu, Yuqiong Liu, Zeyu Cui, Zhenru Zhang, Zhifang Guo, and Zhihao Fan. Qwen2 technical report. *CoRR*, abs/2407.10671, 2024.

[27] Huaiyuan Ying, Shuo Zhang, Linyang Li, Zhejian Zhou, Yunfan Shao, Zhaoye Fei, Yichuan Ma, Jiawei Hong, Kuikun Liu, Ziyi Wang, Yudong Wang, Zijian Wu, Shuaibin Li, Fengzhe Zhou, Hongwei Liu, Songyang Zhang, Wenwei Zhang, Hang Yan, Xipeng Qiu, Jiayu Wang, Kai Chen, and Dahua Lin. Internlm-math: Open math large language models toward verifiable reasoning. *CoRR*, abs/2402.06332, 2024.

[28] Zheng Yuan, Hongyi Yuan, Chengpeng Li, Guanting Dong, Keming Lu, Chuanqi Tan, Chang Zhou, and Jingren Zhou. Scaling relationship on learning mathematical reasoning with large language models, 2023.

[29] Xiang Yue, Xingwei Qu, Ge Zhang, Yao Fu, Wenhao Huang, Huan Sun, Yu Su, and Wenhu Chen. : Building math generalist models through hybrid instruction tuning. *arXiv preprint arXiv:2309.05653*, 2023.

[30] Xiang Yue, Tuney Zheng, Ge Zhang, and Wenhu Chen. Mammoth2: Scaling instructions from the web. *CoRR*, abs/2405.03548, 2024.

[31] Xiaotian Zhang, Chunyang Li, Yi Zong, Zhengyu Ying, Liang He, and Xipeng Qiu. Evaluating the performance of large language models on GAOKAO benchmark. *CoRR*, abs/2305.12474, 2023. . URL <https://doi.org/10.48550/arXiv.2305.12474>.

[32] Wanjun Zhong, Ruixiang Cui, Yiduo Guo, Yaobo Liang, Shuai Lu, Yanlin Wang, Amin Saied, Weizhu Chen, and Nan Duan. Agieval: A human-centric benchmark for evaluating foundation models. In *NAACL-HLT (Findings)*, pp. 2299–2314. Association for Computational Linguistics, 2024.

[33] Kun Zhou, Beichen Zhang, Jiapeng Wang, Zhipeng Chen, Wayne Xin Zhao, Jing Sha, Zhichao Sheng, Shijin Wang, and Ji-Rong Wen. Jiuzhang3.0: Efficiently improving mathematical reasoning by training small data synthesis models. *CoRR*, abs/2405.14365, 2024.

[34] Qihao Zhu, Daya Guo, Zhihong Shao, Dejian Yang, Peiyi Wang, Runxin Xu, Y Wu, Yukun Li, Huazuo Gao, Shirong Ma, et al. Deepseek-coder-v2: Breaking the barrier of closed-source models in code intelligence. *arXiv preprint arXiv:2406.11931*, 2024.

# A Case Study of Qwen2-MATH on Olympiad-level Problems

## A.1 Number Theory

**Problem From IMO Shortlist 2002:**

What is the smallest positive integer $t$ such that there exist integers $x_1,x_2,\ldots,x_t$ with $$x^3_1+x^3_2+\,\ldots\,+x^3_t=2002^{2002}\,?$$

**Qwen2-Math-72B-Instruct Solution**

To determine the smallest positive integer $t$ such that there exist integers $x_1, x_2, \ldots, x_t$ satisfying the equation

$$x_1^3 + x_2^3 + \cdots + x_t^3 = 2002^{2002},$$

we start by analyzing the properties of cubes and their sums. We need to find the smallest $t$ for which the sum of $t$ cubes equals $2002^{2002}$.

First, we note that $2002$ can be factored into prime factors:

$$2002 = 2 \times 7 \times 11 \times 13.$$

Thus,

$$2002^{2002} = (2 \times 7 \times 11 \times 13)^{2002} = 2^{2002} \times 7^{2002} \times 11^{2002} \times 13^{2002}.$$

Next, we consider the properties of cubes modulo 9. Cubes modulo 9 can only be congruent to $0, 1,$ or $-1$. This is because:

$$\begin{aligned}
0^3 &\equiv 0 \pmod{9}, \\
1^3 &\equiv 1 \pmod{9}, \\
2^3 &\equiv 8 \equiv -1 \pmod{9}, \\
3^3 &\equiv 27 \equiv 0 \pmod{9}, \\
4^3 &\equiv 64 \equiv 1 \pmod{9}, \\
5^3 &\equiv 125 \equiv -1 \pmod{9}, \\
6^3 &\equiv 216 \equiv 0 \pmod{9}, \\
7^3 &\equiv 343 \equiv 1 \pmod{9}, \\
8^3 &\equiv 512 \equiv -1 \pmod{9}.
\end{aligned}$$

Now, we need to determine $2002^{2002} \mod 9$. First, we find $2002 \mod 9$:

$$2002 \div 9 = 222 \text{ remainder } 4 \quad \Rightarrow \quad 2002 \equiv 4 \pmod{9}.$$

Thus,

$$2002^{2002} \equiv 4^{2002} \pmod{9}.$$

Next, we use Euler’s theorem, which states that $a^{\phi(n)} \equiv 1 \pmod{n}$ for $\gcd(a, n) = 1$. Here, $\phi(9) = 6$, so:

$$4^6 \equiv 1 \pmod{9}.$$

We can reduce the exponent $2002 \mod 6$:

$$2002 \div 6 = 333 \text{ remainder } 4 \quad \Rightarrow \quad 2002 \equiv 4 \pmod{6}.$$

Thus,

$$4^{2002} \equiv 4^4 \pmod{9}.$$

$$4^4 = 256.$$

Finally, we find $256 \mod 9$:

$$256 \div 9 = 28 \text{ remainder } 4 \quad \Rightarrow \quad 256 \equiv 4 \pmod{9}.$$

Therefore,

$$2002^{2002} \equiv 4 \pmod{9}.$$

We need to find the smallest $t$ such that the sum of $t$ cubes is congruent to 4 modulo 9. The possible sums of cubes modulo 9 are:

$$\begin{aligned}
0 &\equiv 0 \pmod{9}, \\
1 &\equiv 1 \pmod{9}, \\
-1 &\equiv 8 \pmod{9}, \\
1 + 1 &\equiv 2 \pmod{9}, \\
1 + (-1) &\equiv 0 \pmod{9}, \\
-1 + (-1) &\equiv -2 \equiv 7 \pmod{9}, \\
1 + 1 + 1 &\equiv 3 \pmod{9}, \\
1 + 1 + (-1) &\equiv 1 \pmod{9}, \\
1 + (-1) + (-1) &\equiv -1 \equiv 8 \pmod{9}, \\
-1 + (-1) + (-1) &\equiv -3 \equiv 6 \pmod{9}, \\
1 + 1 + 1 + 1 &\equiv 4 \pmod{9}.
\end{aligned}$$

We see that the sum of four cubes can be congruent to 4 modulo 9. Therefore, the smallest $t$ is 4.

Thus, the smallest positive integer $t$ such that there exist integers $x_1, x_2, \ldots, x_t$ with

$$x_1^3 + x_2^3 + \cdots + x_t^3 = 2002^{2002}$$

is

$$\boxed{4}.$$

**Problem From IMO Shortlist 2022**

For a positive integer $n$ we denote by $s(n)$ the sum of the digits of $n$. Let $P(x)=x^n+a_{n-1}x^{n-1}+\cdots+a_1x+a_0$ be a polynomial, where $n \geq 2$ and $a_i$ is a positive integer for all $0 \leq i \leq n-1$. Could it be the case that, for all positive integers $k$, $s(k)$ and $s(P(k))$ have the same parity?

**Qwen2-Math-72B-Instruct Solution**

To determine whether it is possible for $s(k)$ and $s(P(k))$ to have the same parity for all positive integers $k$, we need to analyze the behavior of the sum of the digits function $s$ and the polynomial $P(x)$.

First, recall that the sum of the digits of a number $k$ modulo 2 is equivalent to $k \mod 2$. This is because the sum of the digits of $k$ in base 10 is congruent to $k \mod 9$, and since $9 \equiv 1 \mod 2$, the sum of the digits modulo 2 is the same as $k \mod 2$.

Given the polynomial $P(x) = x^n + a_{n-1}x^{n-1} + \cdots + a_1x + a_0$, we need to determine the parity of $P(k)$ for any positive integer $k$. Specifically, we need to check if $P(k) \mod 2$ is the same as $k \mod 2$.

Let’s consider the polynomial modulo 2: $$P(x) \equiv x^n + a_{n-1}x^{n-1} + \cdots + a_1x + a_0 \mod 2.$$

Since $a_i$ are positive integers, $a_i \mod 2$ is either 0 or 1. Let $b_i = a_i \mod 2$. Then we can rewrite the polynomial modulo 2 as: $$P(x) \equiv x^n + b_{n-1}x^{n-1} + \cdots + b_1x + b_0 \mod 2.$$

Now, we need to check the parity of $P(k)$ for $k \equiv 0 \mod 2$ and $k \equiv 1 \mod 2$.

1\. \*\*Case 1: $k \equiv 0 \mod 2$\*\* $$P(0) \equiv b_0 \mod 2.$$ For $s(P(0))$ to have the same parity as $s(0)$, $b_0$ must be 0. Therefore, $a_0$ must be even.

2\. \*\*Case 2: $k \equiv 1 \mod 2$\*\* $$P(1) \equiv 1^n + b_{n-1} \cdot 1^{n-1} + \cdots + b_1 \cdot 1 + b_0 \equiv 1 + b_{n-1} + \cdots + b_1 + b_0 \mod 2.$$ For $s(P(1))$ to have the same parity as $s(1)$, $1 + b_{n-1} + \cdots + b_1 + b_0$ must be odd. Since $1$ is odd, the sum $b_{n-1} + \cdots + b_1 + b_0$ must be even.

From the above cases, we have: - $a_0$ must be even. - The sum $b_{n-1} + \cdots + b_1 + b_0$ must be even.

However, if $a_0$ is even, then $b_0 = 0$. This means the sum $b_{n-1} + \cdots + b_1$ must be even. But since $b_i$ are either 0 or 1, the sum of $b_{n-1} + \cdots + b_1$ being even implies that there must be an even number of 1’s among $b_{n-1}, \ldots, b_1$.

Now, consider the polynomial $P(x) = x^n + 1$. For this polynomial: - $a_0 = 1$ (odd), which contradicts our requirement that $a_0$ must be even. - The sum $b_{n-1} + \cdots + b_1 + b_0 = 1$ (odd), which also contradicts our requirement that the sum must be even.

Therefore, it is impossible for $s(k)$ and $s(P(k))$ to have the same parity for all positive integers $k$.

Thus, the final answer is: $$\boxed{\text{No}}$$

## A.2 Algebra

**Problem From IMO 2022**

Let $\mathbb{R}^+$ denote the set of positive real numbers. Find all functions $f: \mathbb{R}^+ \to \mathbb{R}^+$ such that for each $x \in \mathbb{R}^+$, there is exactly one $y \in \mathbb{R}^+$ satisfying $$xf(y)+yf(x) \leq 2$$ **Qwen2-Math-72B-Instruct Solution**

To find all functions $f: \mathbb{R}^+ \to \mathbb{R}^+$ such that for each $x \in \mathbb{R}^+$, there is exactly one $y \in \mathbb{R}^+$ satisfying $$xf(y) + yf(x) \leq 2,$$ we will proceed step by step.

*Step 1: Analyze the given inequality*

Given $x \in \mathbb{R}^+$, there exists a unique $y \in \mathbb{R}^+$ such that $$xf(y) + yf(x) \leq 2.$$ We need to explore the implications of this condition.

*Step 2: Consider the case $x = y$*

Substitute $y = x$ into the inequality: $$xf(x) + xf(x) = 2xf(x) \leq 2.$$ This simplifies to: $$xf(x) \leq 1.$$ Thus, for all $x \in \mathbb{R}^+$, $$f(x) \leq \frac{1}{x}.$$

*Step 3: Consider the uniqueness condition*

For each $x \in \mathbb{R}^+$, there is exactly one $y \in \mathbb{R}^+$ such that $xf(y) + yf(x) \leq 2$. We need to ensure that this $y$ is unique.

*Step 4: Test the function $f(x) = \frac{1}{x}$*

Consider the function $f(x) = \frac{1}{x}$. Substitute $f(x) = \frac{1}{x}$ and $f(y) = \frac{1}{y}$ into the inequality: $$x \cdot \frac{1}{y} + y \cdot \frac{1}{x} = \frac{x}{y} + \frac{y}{x}.$$ We need: $$\frac{x}{y} + \frac{y}{x} \leq 2.$$ Using the AM-GM inequality, we know: $$\frac{x}{y} + \frac{y}{x} \geq 2.$$ Equality holds if and only if $\frac{x}{y} = 1$, which implies $x = y$.

Thus, for $f(x) = \frac{1}{x}$, the inequality $xf(y) + yf(x) \leq 2$ holds if and only if $x = y$. This satisfies the condition that there is exactly one $y$ for each $x$.

*Step 5: Verify if other functions can satisfy the condition*

Suppose there exists another function $g: \mathbb{R}^+ \to \mathbb{R}^+$ such that $g(x) \neq \frac{1}{x}$ for some $x$. Then, for some $x$, $g(x) < \frac{1}{x}$ or $g(x) > \frac{1}{x}$.

\- If $g(x) < \frac{1}{x}$, then $xg(y) + yg(x)$ might not satisfy the inequality for all $y$. - If $g(x) > \frac{1}{x}$, then $xg(y) + yg(x)$ might exceed 2 for some $y$.

Thus, any function other than $f(x) = \frac{1}{x}$ would not satisfy the uniqueness condition.

*Conclusion*

The only function $f: \mathbb{R}^+ \to \mathbb{R}^+$ that satisfies the given condition is: $$\boxed{f(x) = \frac{1}{x}}.$$

**Problem from International Zhautykov Olympiad 2020**

Let $Z$ be the set of all integers. Find all the function $f: Z \to Z$ such that $$f(4x+3y)=f(3x+y)+f(x+2y)$$ For all integers $x,y$

**Qwen2-Math-72B-Instruct Solution**

To find all functions $f: \mathbb{Z} \to \mathbb{Z}$ that satisfy the functional equation $$f(4x + 3y) = f(3x + y) + f(x + 2y)$$ for all integers $x$ and $y$, we will proceed step by step.

#### Step 1: Initial Substitution

First, let’s substitute specific values for $x$ and $y$ to gain insight into the function.

#####  Substitution 1: $x = 0$

$$f(4 \cdot 0 + 3y) = f(3 \cdot 0 + y) + f(0 + 2y)$$ $$f(3y) = f(y) + f(2y)$$

#####  Substitution 2: $y = 0$

$$f(4x + 3 \cdot 0) = f(3x + 0) + f(x + 2 \cdot 0)$$ $$f(4x) = f(3x) + f(x)$$

#### Step 2: Exploring Further Substitutions

We now have two equations: 1. $f(3y) = f(y) + f(2y)$ 2. $f(4x) = f(3x) + f(x)$

#####  Substitution 3: $y = 1$ in the first equation

$$f(3 \cdot 1) = f(1) + f(2 \cdot 1)$$ $$f(3) = f(1) + f(2)$$

#####  Substitution 4: $x = 1$ in the second equation

$$f(4 \cdot 1) = f(3 \cdot 1) + f(1)$$ $$f(4) = f(3) + f(1)$$

#### Step 3: Using the Equations to Find a Pattern

We have: $$f(3) = f(1) + f(2)$$ $$f(4) = f(3) + f(1)$$

Substitute $f(3)$ from the first equation into the second equation: $$f(4) = (f(1) + f(2)) + f(1)$$ $$f(4) = 2f(1) + f(2)$$

#### Step 4: Generalizing the Function

We hypothesize that $f$ might be a linear function. Let’s assume $f(x) = kx$ for some integer $k$.

##### Verification

Substitute $f(x) = kx$ into the original functional equation: $$f(4x + 3y) = k(4x + 3y)$$ $$f(3x + y) = k(3x + y)$$ $$f(x + 2y) = k(x + 2y)$$

The original equation becomes: $$k(4x + 3y) = k(3x + y) + k(x + 2y)$$ $$4kx + 3ky = 3kx + ky + kx + 2ky$$ $$4kx + 3ky = 4kx + 3ky$$

This equation holds true for all $x$ and $y$, confirming that $f(x) = kx$ is a solution.

#### Conclusion

The only functions $f: \mathbb{Z} \to \mathbb{Z}$ that satisfy the given functional equation are of the form $f(x) = kx$ for some integer $k$.

Thus, the final answer is: $$\boxed{f(x) = kx \text{ for some integer } k}$$

**Problem From Baltic Way 2023**

Find all functions $f: \mathbb{R} \rightarrow \mathbb{R}$ such that $$f(f(x)+y)+xf(y)=f(xy+y)+f(x)$$ for reals $x, y$.

**Qwen2-Math-72B-Instruct Solution:**

To find all functions $f: \mathbb{R} \rightarrow \mathbb{R}$ that satisfy the functional equation $$f(f(x) + y) + x f(y) = f(xy + y) + f(x),$$ we will proceed step by step.

#### Step 1: Initial Substitution

First, let’s substitute $y = 0$ into the equation: $$f(f(x) + 0) + x f(0) = f(x \cdot 0 + 0) + f(x).$$ This simplifies to: $$f(f(x)) + x f(0) = f(0) + f(x).$$ Rearranging terms, we get: $$f(f(x)) = f(x) + f(0) - x f(0).$$

#### Step 2: Analyzing the Simplified Equation

Let $c = f(0)$. The equation becomes: $$f(f(x)) = f(x) + c - x c.$$

#### Step 3: Substituting $x = 0$

Next, substitute $x = 0$ into the original equation: $$f(f(0) + y) + 0 \cdot f(y) = f(0 \cdot y + y) + f(0).$$ This simplifies to: $$f(c + y) = f(y) + c.$$

#### Step 4: Substituting $y = -c$

Substitute $y = -c$ into the equation $f(c + y) = f(y) + c$: $$f(c - c) = f(-c) + c.$$ This simplifies to: $$f(0) = f(-c) + c.$$ Since $f(0) = c$, we have: $$c = f(-c) + c.$$ Subtracting $c$ from both sides, we get: $$f(-c) = 0.$$

#### Step 5: Substituting $y = -f(x)$

Substitute $y = -f(x)$ into the original equation: $$f(f(x) - f(x)) + x f(-f(x)) = f(x(-f(x)) - f(x)) + f(x).$$ This simplifies to: $$f(0) + x f(-f(x)) = f(-x f(x) - f(x)) + f(x).$$ Since $f(0) = c$, we have: $$c + x f(-f(x)) = f(-x f(x) - f(x)) + f(x).$$

#### Step 6: Considering $f(x) = 0$

Assume $f(x) = 0$ for all $x$. Substitute $f(x) = 0$ into the original equation: $$f(0 + y) + x f(y) = f(xy + y) + f(x).$$ This simplifies to: $$f(y) + 0 = f(y) + 0,$$ which is always true.

#### Step 7: Verifying $f(x) = x$

Assume $f(x) = x$. Substitute $f(x) = x$ into the original equation: $$f(x + y) + x f(y) = f(xy + y) + f(x).$$ This simplifies to: $$x + y + xy = xy + y + x,$$ which is always true.

#### Conclusion

The only functions that satisfy the given functional equation are $f(x) = 0$ and $f(x) = x$. Therefore, the solutions are: $$\boxed{f(x) = 0 \text{ or } f(x) = x}.$$

## A.3 Counting & Probability

**Problem From Lusophon Mathematical Olympiad 2023**

A long time ago, there existed Martians with $3$ different colours: red, green and blue. As Mars was devastated by an intergalactic war, only $2$ Martians of each colours survived. In order to reconstruct the Martian population, they decided to use a machine that transforms two Martians of distinct colours into four Martians of colour different to the two initial ones. For example, if a red Martian and a blue Martian use the machine, they’ll be transformed into four green Martians.

a\) Is it possible that, after using that machine finitely many times, we have $2022$ red Martians, $2022$ green Martians and $2022$ blue Martians?

b\) Is it possible that, after using that machine finitely many times, we have $2021$ red Martians, $2022$ green Martians and $2023$ blue Martians?

**Qwen2-Math-72B-Instruct Solution**

Let’s analyze the problem step by step.

#### Part (a)

We start with 2 red, 2 green, and 2 blue Martians. The machine transforms two Martians of distinct colors into four Martians of the third color. We need to determine if it is possible to end up with 2022 red, 2022 green, and 2022 blue Martians.

First, let’s consider the parity (odd or even nature) of the number of Martians of each color. Initially, we have: - 2 red (even) - 2 green (even) - 2 blue (even)

Each transformation changes the parity of the number of Martians of the two initial colors and the parity of the number of Martians of the third color. Specifically: - If we transform 1 red and 1 green Martian, we get 4 blue Martians. This changes the parity of red and green Martians from even to odd, and the parity of blue Martians from even to odd. - If we transform 1 red and 1 blue Martian, we get 4 green Martians. This changes the parity of red and blue Martians from even to odd, and the parity of green Martians from even to odd. - If we transform 1 green and 1 blue Martian, we get 4 red Martians. This changes the parity of green and blue Martians from even to odd, and the parity of red Martians from even to odd.

In all cases, the parity of the number of Martians of each color changes from even to odd or from odd to even. Therefore, after any number of transformations, the parity of the number of Martians of each color will always be the same as it was initially.

Since initially all three colors have an even number of Martians, after any number of transformations, the number of Martians of each color will remain even.

Given that 2022 is an even number, it is possible to have 2022 red, 2022 green, and 2022 blue Martians after a finite number of transformations.

Thus, the answer to part (a) is: $$\boxed{\text{Yes}}$$

#### Part (b)

We start again with 2 red, 2 green, and 2 blue Martians. We need to determine if it is possible to end up with 2021 red, 2022 green, and 2023 blue Martians.

As in part (a), we consider the parity of the number of Martians of each color. Initially, we have: - 2 red (even) - 2 green (even) - 2 blue (even)

Each transformation changes the parity of the number of Martians of the two initial colors and the parity of the number of Martians of the third color. Therefore, after any number of transformations, the parity of the number of Martians of each color will always be the same as it was initially.

Since initially all three colors have an even number of Martians, after any number of transformations, the number of Martians of each color will remain even.

Given that 2021 is an odd number, it is impossible to have 2021 red Martians after any number of transformations. Similarly, 2023 is an odd number, making it impossible to have 2023 blue Martians.

Thus, the answer to part (b) is: $$\boxed{\text{No}}$$

**Problem From Balkan MO 2023**

Joe and Penny play a game. Initially there are $5000$ stones in a pile, and the two players remove stones from the pile by making a sequence of moves. On the $k$-th move, any number of stones between $1$ and $k$ inclusive may be removed. Joe makes the odd-numbered moves and Penny makes the even-numbered moves. The player who removes the very last stone is the winner. Who wins if both players play perfectly?

**Qwen2-Math-72B-Instruct Solution**

To determine the winner of the game, we need to analyze the strategy and the sequence of moves. Let’s break down the problem step by step.

1\. \*\*Understanding the Game Rules:\*\* - Initially, there are 5000 stones. - Joe makes the first move (odd-numbered move), Penny makes the second move (even-numbered move), and so on. - On the $k$-th move, a player can remove between 1 and $k$ stones. - The player who removes the last stone wins.

2\. \*\*Key Insight:\*\* - The game is symmetric in the sense that the number of stones a player can remove on their turn increases linearly with the move number. - The total number of moves in the game is equal to the number of stones initially in the pile, which is 5000.

3\. \*\*Total Number of Moves:\*\* - Since there are 5000 stones, there will be 5000 moves in total. - Joe makes the odd-numbered moves: 1st, 3rd, 5th, ..., 4999th. - Penny makes the even-numbered moves: 2nd, 4th, 6th, ..., 5000th.

4\. \*\*Determining the Winner:\*\* - The last move (5000th move) is an even-numbered move. - Therefore, Penny will make the last move.

5\. \*\*Conclusion:\*\* - Since Penny makes the last move, she will be the one to remove the last stone. - Hence, Penny wins the game if both players play perfectly.

Thus, the final answer is: $$\boxed{\text{Penny}}$$

**Problem From Math Odyssey**

The school offers 10 elective courses, and each student can enroll in any number of courses. The director selects $k$ students, where although each student’s combination of courses is different, any two students have at least one course in common. At this point, it is found that any student outside these $k$ students cannot be classmates with these $k$ students regardless of how they enroll (having one course in common is enough to be classmates). Find the maximum number of $k$.

**Qwen2-Math-72B-Instruct Solution**

To solve this problem, we need to determine the maximum number of students $k$ such that each student has a unique combination of elective courses, any two students share at least one course, and no student outside these $k$ students can be classmates with all of them. This means that the set of students chosen must cover all possible courses in such a way that any new student would have to share a course with at least one of the chosen students.

First, let’s consider the total number of possible combinations of courses. Since there are 10 elective courses and each student can either take or not take each course, there are $2^{10} = 1024$ possible combinations of courses. However, one of these combinations is the empty set (the student takes no courses), which is not a valid combination for our problem because it would not share any courses with any other student. Therefore, there are $1024 - 1 = 1023$ non-empty combinations of courses.

We need to find the maximum number of students $k$ such that any two students share at least one course, and no student outside these $k$ students can be classmates with all of them. This is equivalent to finding the maximum number of vertices in a graph where each vertex represents a non-empty combination of courses, and there is an edge between two vertices if and only if the corresponding combinations share at least one course. The condition that no student outside these $k$ students can be classmates with all of them means that the set of $k$ students forms a dominating set in the graph.

The maximum size of such a set is the complement of the minimum size of an independent set in the graph. An independent set in this graph is a set of vertices such that no two vertices are adjacent, which means no two combinations share any course. The maximum size of an independent set in this graph is the number of combinations where each course is either taken or not taken by exactly one student, which is $2^9 = 512$ (since we can choose to include or exclude each of the 9 remaining courses for each of the 10 courses).

Therefore, the minimum size of an independent set is 512, and the maximum size of a dominating set (which is the complement of the independent set) is $1023 - 512 + 1 = 511$. However, we need to add 1 because the empty set is not included, so the correct calculation is $1023 - 511 = 512$.

Thus, the maximum number of students $k$ is $\boxed{512}$.

## A.4 Geometry

**Problem from USAMO 2010**

Let $ABC$ be a triangle with $\angle A = 90^{\circ}$. Points $D$ and $E$ lie on sides $AC$ and $AB$, respectively, such that $\angle ABD = \angle DBC$ and $\angle ACE = \angle ECB$. Segments $BD$ and $CE$ meet at $I$. Determine whether or not it is possible for segments $AB$, $AC$, $BI$, $ID$, $CI$, $IE$ to all have integer lengths.

**Qwen2-Math-72B-Instruct Solution**

To determine whether it is possible for segments $AB$, $AC$, $BI$, $ID$, $CI$, and $IE$ to all have integer lengths in triangle $ABC$ with $\angle A = 90^\circ$, we start by analyzing the given conditions and properties of the triangle.

Given: - $\angle A = 90^\circ$ - $\angle ABD = \angle DBC$ - $\angle ACE = \angle ECB$ - Segments $BD$ and $CE$ intersect at $I$

First, note that since $\angle A = 90^\circ$, triangle $ABC$ is a right triangle with $A$ as the right angle. Points $D$ and $E$ are such that $BD$ and $CE$ are angle bisectors of $\angle ABC$ and $\angle ACB$, respectively. Therefore, $I$ is the incenter of triangle $ABC$.

#### Step 1: Coordinates and Lengths

Assume $A$ is at the origin $(0, 0)$, $B$ is at $(a, 0)$, and $C$ is at $(0, b)$. The lengths of the sides are: - $AB = a$ - $AC = b$ - $BC = \sqrt{a^2 + b^2}$

#### Step 2: Incenter Coordinates

The incenter $I$ of a right triangle with legs $a$ and $b$ and hypotenuse $\sqrt{a^2 + b^2}$ is located at: $$I = \left( \frac{a}{2}, \frac{b}{2} \right)$$

#### Step 3: Lengths of Segments $BI$ and $CI$

Using the distance formula, we calculate $BI$ and $CI$: $$BI = \sqrt{\left( a - \frac{a}{2} \right)^2 + \left( 0 - \frac{b}{2} \right)^2} = \sqrt{\left( \frac{a}{2} \right)^2 + \left( \frac{b}{2} \right)^2} = \frac{\sqrt{a^2 + b^2}}{2}$$ $$CI = \sqrt{\left( 0 - \frac{a}{2} \right)^2 + \left( b - \frac{b}{2} \right)^2} = \sqrt{\left( \frac{a}{2} \right)^2 + \left( \frac{b}{2} \right)^2} = \frac{\sqrt{a^2 + b^2}}{2}$$

#### Step 4: Lengths of Segments $ID$ and $IE$

Since $D$ and $E$ are points on $AC$ and $AB$ respectively, and $I$ is the incenter, $ID$ and $IE$ are the distances from the incenter to the sides of the triangle. For a right triangle, these distances are given by: $$ID = IE = r = \frac{a + b - \sqrt{a^2 + b^2}}{2}$$

#### Step 5: Integer Lengths

For $AB$, $AC$, $BI$, $ID$, $CI$, and $IE$ to all be integers, the following must hold: - $a$ and $b$ are integers - $\frac{\sqrt{a^2 + b^2}}{2}$ is an integer - $\frac{a + b - \sqrt{a^2 + b^2}}{2}$ is an integer

#### Step 6: Analysis

For $\frac{\sqrt{a^2 + b^2}}{2}$ to be an integer, $\sqrt{a^2 + b^2}$ must be an even integer. Let $\sqrt{a^2 + b^2} = 2k$ for some integer $k$. Then: $$a^2 + b^2 = 4k^2$$

For $\frac{a + b - \sqrt{a^2 + b^2}}{2}$ to be an integer, $a + b - 2k$ must be even. Since $a$ and $b$ are integers, $a + b$ must be even.

#### Conclusion

Given the constraints, it is possible to find integer values for $a$ and $b$ such that all the conditions are satisfied. For example, if $a = 3$ and $b = 4$, then: - $AB = 3$ - $AC = 4$ - $BC = 5$ - $BI = CI = \frac{5}{2} = 2.5$ (not an integer)

Thus, it is not possible for all segments $AB$, $AC$, $BI$, $ID$, $CI$, and $IE$ to have integer lengths simultaneously.

$$\boxed{\text{No}}$$

**Problem from JBMO Shortlist 2011**

Let $AD,BF$ and ${CE}$ be the altitudes of $\vartriangle ABC$. A line passing through ${D}$ and parallel to ${AB}$intersects the line ${EF}$at the point ${G}$. If ${H}$ is the orthocenter of $\vartriangle ABC$, find the angle ${\angle{CGH}}$.

**Qwen2-Math-72B-Instruct Solution**

To solve for the angle $\angle CGH$ in the given triangle $\triangle ABC$ with altitudes $AD$, $BF$, and $CE$ intersecting at the orthocenter $H$, and a line through $D$ parallel to $AB$ intersecting $EF$ at $G$, we will follow these steps:

1\. **Identify Key Points and Properties:** - $D$ is the foot of the altitude from $A$ to $BC$. - $E$ is the foot of the altitude from $B$ to $AC$. - $F$ is the foot of the altitude from $C$ to $AB$. - $H$ is the orthocenter of $\triangle ABC$. - $G$ is the intersection of the line through $D$ parallel to $AB$ and the line $EF$.

2\. **Use the Property of the Orthocenter:** - The orthocenter $H$ lies on the altitudes $AD$, $BF$, and $CE$. - The points $D$, $E$, and $F$ are collinear with $H$ on the respective altitudes.

3\. **Analyze the Parallel Line:** - Since $DG \parallel AB$, $\angle ADG = \angle DAB$ (corresponding angles).

4\. **Consider the Cyclic Quadrilateral:** - The quadrilateral $AEHF$ is cyclic because $\angle AEH = \angle AFH = 90^\circ$. - Therefore, $\angle EHF = 180^\circ - \angle EAF$.

5\. **Use the Parallel Line Property Again:** - Since $DG \parallel AB$, $\angle DGE = \angle BAE$ (alternate interior angles).

6\. **Relate Angles in Cyclic Quadrilateral:** - In $\triangle AEF$, $\angle EAF = \angle EHF$ because they are opposite angles in the cyclic quadrilateral $AEHF$.

7\. **Determine $\angle CGH$:** - Since $G$ lies on $EF$ and $DG \parallel AB$, $\angle DGE = \angle BAE$. - $\angle BAE = \angle EAF$ (as established). - Therefore, $\angle DGE = \angle EAF$.

8\. **Final Angle Calculation:** - Since $\angle EAF = \angle EHF$ and $\angle EHF = 90^\circ$ (as $H$ is the orthocenter and $E$ and $F$ are feet of perpendiculars), we have: $$\angle CGH = \angle EHF = 90^\circ.$$

Thus, the angle $\angle CGH$ is $\boxed{90^\circ}$.

# B Prompts Used in the Evaluation

Fig 5 to Fig 10 show the prompts used in evaluating the base models. Fig 11 to Fig 14 show the prompts used in evaluating the instruct models for Chain-of-Thought Reasoning and Tool-Integrated Reasoning.

![](images/6b4c851e55982111201118a5c684c40055a3c01ebd8d8af815132e720168080c.webp)

Figure 5: The prompt used in evaluating GSM8K on the base models. For friendly presentation, we denote a line break as a "<math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mi>∖</mi><annotation encoding="application/x-tex">\backslash</annotation></semantics></math>newline".

![](images/190f590c8f239e4bf487e708902221bc089af60303476205a87306a205f66ffe.webp)

Figure 6: The prompt used in evaluating MATH on the base models.

![](images/01fb3d8649ef1a935bbc863d2d75d3d700dea122ba0218062ac37b783ac4f1ba.webp)

Figure 7: The prompt used in evaluating MMLU STEM on the base models.

![](images/c76b48e07db71e943bd0c2bfd9c1aff28f9e6845287f04cf12cbcc94fdb3ea13.webp)

Figure 8: The prompt used in evaluating CMATH on the base models.

![](images/cf616e7109ed0e53b7a57ff11234a0fe447a6b81cefb5751a9fe09a285baf648.webp)

Figure 9: The prompt used in evaluating GaoKao Math Cloze on the base models.

![](images/a883c820abcbc5f9ff611b71ab0e96bd7bf06158dcba6577d5d3f0f29ce6b926.webp)

Figure 10: The prompt used in evaluating GaoKao Math QA on the base models.

![](images/ae86a13a90007cd369f7de149bd106845c6e1a948e8428518c52813d57a67f4d.webp)

Figure 11: The prompt used in evaluating the zero-shot Chain of Thought Reasoning on the instruct models.

![](images/d73ef672b127c3d0ade24432d713bb1fe8290aed191584d4fa4e39e10145ac0c.webp)

Figure 12: The prompt used in evaluating the zero-shot Tool-Integrated Reasoning on the instruct models.

![](images/f367e302e85fde6ea57e8e02a81cc6a376355885d5a3c6bf937f8fb4a97ed1e5.webp)

Figure 13: The prompt used in evaluating the MMLU-STEM on the instruct models.

![](images/8e87d81cfd6df41d952c57b365c4fd5ef72d70a4270f261b0a9cd81d64750dd8.webp)

Figure 14: The prompt used in evaluating the multiple-choice problems in GaoKao on the instruct models.

[^1]: <https://huggingface.co/Qwen>

[^2]: <https://modelscope.cn/organization/qwen>

[^3]: <https://github.com/QwenLM/Qwen2-Math>

[^4]: <https://github.com/QwenLM/Qwen-Agent>

[^5]: <https://github.com/alibaba/ChatLearn>

[^6]: <https://github.com/QwenLM/Qwen2-Math/tree/main/evaluation>

[^7]: <https://huggingface.co/datasets/AI-MO/aimo-validation-aime>

[^8]: <https://huggingface.co/datasets/AI-MO/aimo-validation-amc>

[^9]: <https://github.com/llmeval/Llmeval-Gaokao2024-Math>
