---
id: qwen:worldpm
title: WorldPM: Scaling Human Preference Modeling
source_url: https://arxiv.org/abs/2505.10527
source_sha256: 5293826da4ee0ccdc799af9813e1458677940c0484b0ebaee8a9b9c5df7ab00f
ocr_sha256: ac1a13c59e0dd0b6861694be214ad23b5bbe0a5a8f557374b42807e35f86cd4b
---

![](images/271e10bc45850889aced825945a0137ef57c2e6c3a7dc42e5ab4ae1ca8b4a2c6.webp)

![](images/b509d23a861871da59b933155fbfc0543c94fce917b5a3d5425881f3b24e022a.webp)

# WorldPM: Scaling Human Preference Modeling

Binghai Wang $^{1,2\ddagger}$, Runji Lin $^{1\dagger}$, Keming Lu $^{1\dagger}$, Le Yu $^{1}$, Zhenru Zhang $^{1}$, Fei Huang $^{1*}$, Chujie Zheng $^{1}$, Kai Dang $^{1}$, Yang Fan $^{1}$, Xingzhang Ren $^{1}$, An Yang $^{1}$, Binyuan Hui $^{1}$, Dayiheng Liu $^{1}$, Tao Gui $^{2*}$, Qi Zhang $^{2}$, Xuanjing Huang $^{2}$, Yu-Gang Jiang $^{2}$, Bowen Yu $^{1*}$, Jingren Zhou $^{1}$, Junyang Lin $^{1}$

$^{1}$ Qwen Team, Alibaba Group $^{2}$ Fudan University

$^{\ddagger}$ Work done during the internship at Qwen. $^{*}$ Corresponding authors: tgui@fudan.edu.cn, feihu.hf@alibaba-inc.com, yubowen.ybw@alibaba-inc.com. $^{\dagger}$ Work done while working at Qwen.

https://github.com/QwenLM/WorldPM

## Abstract

Motivated by scaling laws in language modeling that demonstrate how test loss scales as a power law with model and dataset sizes, we find that similar laws exist in preference modeling. We propose World Preference Modeling (WorldPM) to emphasize this scaling potential, where World Preference embodies a unified representation of human preferences. In this paper, we collect preference data from public forums covering diverse user communities, and conduct extensive training using 15M-scale data across models ranging from 1.5B to 72B parameters. We observe distinct patterns across different evaluation metrics: (1) Adversarial metrics (ability to identify deceptive features) consistently scale up with increased training data and base model size; (2) Objective metrics (objective knowledge with well-defined answers) show emergent behavior in larger language models, highlighting WorldPM's scalability potential; (3) Subjective metrics (subjective preferences from a limited number of humans or AI) do not demonstrate scaling trends. Further experiments validate the effectiveness of WorldPM as a foundation for preference fine-tuning. Through evaluations on 7 benchmarks with 20 subtasks, we find that WorldPM broadly improves the generalization performance across human preference datasets of varying sizes (7K, 100K and 800K samples), with performance gains exceeding 5% on many key subtasks. Integrating WorldPM into our internal RLHF pipeline, we observe significant improvements on both in-house and public evaluation sets, with notable gains of 4% to 8% in our in-house evaluations.

![](images/4396de0bf1ee2260b583471dacf19862b0e6dc20dbdc6554d0586adf1c5c4e4f.webp)

Objective  
![](images/a0e0aacf4366d535597f79294c44cd3ca5b4bb3ce8a23d7b58469a6e7165a89e.webp)

![](images/7c1bf1522693b6ffa29af550537ec95f3c4cec0b0c46f859e5552e17c9c0f3c9.webp)  
Figure 1: Test loss analysis across domains for 1.5B-72B models with increasing training data. The x-axis is scaled logarithmically (base 2).

## 1 Introduction

Kaplan et al. (2020) demonstrates that language modeling performance exhibits scaling laws, where cross-entropy loss scales as a power law with model size, dataset size, and the amount of compute. These laws has achieved remarkable success in next-token prediction tasks, continuously advancing the capabilities of language models (Bai et al., 2023; Yang et al., 2024a;b). We argue that such scaling laws can be extended to preference modeling and thus propose World Preference Modeling (WorldPM), which aims to achieve a unified representation of preferences by leveraging these laws. A key challenge to this investigation lies in the scalability constraints of manually annotated preference data (Wang et al., 2024c; Bai et al., 2022b; Lee et al., 2023).

As platforms that facilitate large-scale interaction and opinion sharing, online forums aggregate vast amounts of user preference data through voting mechanisms, substantially advancing research on collective decision making in social sciences and psychology (Easley et al., 2010; Pal et al., 2012; Hu et al., 2008). Despite the immense value of these preference signals, they have rarely been effectively leveraged at scale by artificial intelligence. In one of the few efforts, Askell et al. (2021) utilized forum data for Preference Model Pre-training (PMP). However, they mainly focus on how PMP improves sample efficiency during the preference fine-tuning process, leaving the scaling properties of preference pre-training itself unexplored.

We first collect preference data from public forums, including StackExchange, Reddit, and Quora. After assessing the quality of different data sources, we find that StackExchange exhibits the best generalization and cross-domain transfer capabilities. Therefore, we select preference data from StackExchange as the representative source for WorldPM. We conduct large-scale preference training with 15 million training samples on language models with parameters ranging from 1.5B to 72B. Subsequently, we evaluate the test loss across various model sizes and training scales using 12 test sets, broadly classified into adversarial, objective, and subjective categories based on the capabilities they assess. The main results in Figure 1 prove that WorldPM displays distinct scaling patterns across different domains. Specifically:

(1) In adversarial evaluation, test losses demonstrate a power law decrease, underscoring the model's enhanced ability to detect responses containing intentional errors, as well as those that are well-written but irrelevant or incomplete. This finding suggests that subtle deficiencies commonly plaguing discriminative models (Park et al., 2024; Zeng et al., 2024) can be effectively mitigated through large-scale training.

(2) The objective evaluation reveal an emergent scaling phenomenon, where larger models demonstrate a power law reduction in test losses across more benchmarks, whereas smaller models show limited or no such improvements. These results suggest that WorldPM represents a challenging task that requires larger models to elicit preferences for objective knowledge, pointing to its substantial potential for further advancement.

(3) Subjective evaluations show no scaling trends. We analyze potential reasons from the perspective of style preferences (e.g., preference for longer or richer responses). While WorldPM becomes more style-neutral as it scales up, some subjective evaluations exhibit style preferences, resulting in lower evaluation performance. Similar phenomena have been observed in many other studies (Dubois et al., 2024; Park et al., 2024; Chiang et al., 2024).

We further explore the potential of WorldPM as a foundation model to facilitate preference fine-tuning. Unlike Askell et al. (2021)'s initial work that was limited to small datasets and in-distribution testing, we conduct comprehensive experiments using three human preference datasets (7K, 100K and 800K samples) and evaluate the model on multiple benchmarks. Results demonstrate that WorldPM significantly improves the generalization capabilities of preference fine-tuning, achieving performance gains exceeding $5\%$ on many key subtasks. Notably, the improvements are more pronounced when the amount of preference data is limited, with some subtasks showing gains of over $10\%$. We also reveal a positive correlation between the scale of WorldPM and the benefits obtained from fine-tuning, indicating scalable advantages as training scale increases.

Finally, we integrate WorldPM into our model training pipeline through preference fine-tuning and Group Relative Policy Optimization (GRPO) (Shao et al., 2024). Results show substantial improvements in both in-house and open-sourced alignment evaluations compared to baselines without WorldPM. Notably, our in-house evaluations reveal significant gains ranging from 4% to 8%.

## 2 Background & Related Work

### 2.1 Reinforcement Learning from Human Feedback (RLHF)

Reinforcement Learning from Human Feedback (RLHF) has emerged as a critical technique for aligning large language models (LLMs) with human preferences (Christiano et al., 2017; Stiennon et al., 2020; Ouyang et al., 2022; Dubey et al., 2024; Yang et al., 2024a;b). The framework typically involves two key stages: reward modeling and reinforcement learning optimization (Bai et al., 2022a; Zheng et al., 2023b). As it focuses on human preferences, reward modeling is also known as preference modeling (PM) (Ouyang et al., 2022). We use both terms interchangeably in this work.

\- Reward Modeling: A reward model (RM) is trained using pairwise comparison data. For each training instance $(x, y_{0}, y_{1})$, we define a preference label $Y \in \{0, 1\}$ where Y = i indicates $y_{i}$ is the preferred/chosen response (while the other is rejected). The reward model computes scores $r_{\theta}(x, y_{0})$ and $r_{\theta}(x, y_{1})$ for each response, where $r_{\theta}$ denotes the reward function parameterized by $\theta$. Following the Bradley-Terry (BT) model (Bradley and Terry, 1952), the probability of $y_{0}$ being preferred over $y_{1}$ given prompt x is:

$$
P (Y = 0 | x, y _ {0}, y _ {1}) = \operatorname{sigmoid} \left(r _ {\theta} \left(x, y _ {0}\right) - r _ {\theta} \left(x, y _ {1}\right)\right),\tag{1}
$$

Typically, the last decoding layer of an LLM is replaced with a linear layer that maps the hidden state of the last token to a scalar value. The training objective minimizes the negative log-likelihood of human preference data, known as the BT loss (Sun et al., 2024):

$$
\mathcal {L} _ {B T} = - \mathbb {E} _ {(x, y _ {0}, y _ {1}, Y) \sim \mathcal {D}} [ \log P (Y | x, y _ {0}, y _ {1}) ],\tag{2}
$$

where D represents the dataset of preference pairs.

\- Reinforcement Learning: The trained RM guides policy optimization through RL algorithms like GRPO (Shao et al., 2024), which optimizes the policy $\pi_{\phi}$ by maximizing expected rewards while minimizing KL divergence from a reference policy $\pi_{\mathrm{ref}}$:

$$
\max _ {\phi} \mathbb {E} _ {x \sim \mathcal {D} _ {\mathrm{prompt}}, \{y _ {i} \} _ {i = 1} ^ {G} \sim \pi_ {\phi} (\cdot | x)} \left[ \frac {1}{G} \sum_ {i = 1} ^ {G} \frac {r _ {\theta} (x , y _ {i}) - \mu}{\sigma} - \beta D _ {\mathrm{KL}} (\pi_ {\phi} (y | x) \| \pi_ {\mathrm{ref}} (y | x)) \right],\tag{3}
$$

where $\frac{r_{\theta}(x,y_{i})-\mu}{\sigma}$ computes the relative advantage of responses within the group, and $D_{KL}$ constrains policy optimization from deviating too far from the initial model through KL divergence.

### 2.2 Best-of-N Sampling as an Alignment Alternative

Best-of-N (BoN) sampling provides a simple yet effective alternative to RL-based alignment (Xu et al., 2024; Gao et al., 2023). The method operates as follows:

1. Responses Sampling: For a given prompt x, generate N candidate responses $\{y_{1},...,y_{N}\}$ using a policy model (e.g., SFT model).

2. Reward Ranking: Score all candidates using a reward model $r_{\theta}(x,y)$.

3. Response Selection: Output the response with the highest reward score: $y^{*} = \arg \max_{y_{i}}r_{\theta}(x,y_{i})$.

BoN decouples alignment from complex RL-based optimization, offering stability and reproducibility by directly leveraging RM rankings. Empirical studies (Gao et al., 2023; Coste et al., 2023; Ivison et al., 2024; Li et al., 2023) demonstrate that BoN achieves competitive performance with RLHF while avoiding optimization instability.

### 2.3 Preference Model Pre-training

Given the high cost of preference annotation, Askell et al. (2021) propose using large-scale public forum data like StackExchange for Preference Model Pre-training (PMP), making several key findings: (1) PMP improves sample efficiency in small-scale preference fine-tuning; (2) PMP datasets are transferable to different fine-tuning datasets; (3) binary preference modeling outperforms rank modeling.

Building upon these findings, we maintain consistency with their binary preference modeling approach. However, our work differs in several aspects: (1) While they demonstrate PMP's benefits in improving sample efficiency during preference fine-tuning, they do not investigate the inherent scaling properties of large-scale preference training. Our work provides an in-depth analysis of these aspects; (2) We find that PMP datasets not only transfer to different fine-tuning datasets but also generalize directly to various test sets; (3) Due to the scarcity of preference data and evaluation sets at that time, they could only experiment with 5K human preference samples and validate on in-distribution sets. In contrast, we utilize more advanced human preference datasets and conduct comprehensive evaluations across a wide range of benchmarks.

## 3 Modeling World Preference

### 3.1 Experimental Setup

#### 3.1.1 Data Collection

To start modeling world preference, we first collect data from multiple public forums, including StackExchange\* (a professional Q&A platform), Reddit† (a social news and community discussion platform), and Quora‡ (a knowledge sharing and Q&A community). Each forum contains numerous posts, typically in the form of questions, with responses from different users. Users can upvote or downvote these responses, naturally establishing a relative preference pattern. For each post serving as prompt x, we randomly sample two responses with different net votes (upvotes minus downvotes) from its response list to form preference pairs, where we denote the response with higher and lower net votes as $y_{w}$ and $y_{l}$ respectively. Detailed forum data analysis and preference pair sampling strategies (e.g., controlling for vote margin between pairs) are provided in Appendix A. Training examples are presented in Appendix E.

$^{*}$ https://stackexchange.com

$^{\dagger}$ https://www.reddit.com

$^{\ddagger}$ https://www.quora.com

$^{\S}$ https://lmarena.ai/

#### 3.1.2 Training Methods

Our approach to world preference modeling follows the general human preference modeling framework as described in Section 2.1. Given a pair of preference samples, we use the preference model to predict their respective rewards and optimize the BT-loss (Eq. 2). For models of different sizes, we maintain consistent hyperparameters with a learning rate of 3e-6 and a batch size of 10K. Ablation studies on learning rate and batch size configurations are provided in Appendix A.3.

#### 3.1.3 Evaluation Methods

To comprehensively evaluate WorldPM, we utilize different domain test sets from multiple RM benchmarks. Given our specific evaluation needs, we do not strictly follow the evaluation protocols provided with these benchmarks. Detailed explanations can be found in Appendix A.4. This is primarily because: (1) we use BT-Loss (Eq.2) to calculate test performance, which requires original preference pairs (RMB), and (2) we provide detailed style analysis, thus discarding the style control from the RM-Bench benchmark. The benchmarks used in this work are as follows:

\- PPE (Frick et al., 2024b): This includes evaluations of both subjective and objective parts. The data for the subjective part comes from real user annotations in the Chatbot Arena $^{§}$. The objective part collects queries from the MMLU-Pro (Wang et al., 2024b), IFEval (Zhou et al., 2023), GPQA (Rein et al., 2023), MATH (Hendrycks et al., 2021), and MBPP-Plus (Austin et al., 2021) datasets, and gathers responses from state-of-the-art models. The correctness of the responses is validated against real answers, thereby forming preference pairs (with chosen as correct and rejected as incorrect).

\- RMB (Zhou et al., 2024): This benchmark relies on GPT4 as the primary annotator, with additional human verification processes. It encompasses diverse scenarios and is fundamentally divided into two aspects: helpfulness and harmlessness.

\- RM-Bench (Liu et al., 2024): This consists of evaluations in four domains: chat, code, math, and safety. The chat domain evaluation assesses models' ability to identify factual errors by inserting them into responses. Prompts for code and math are sourced from the HumanEvalPack (Muen-nighoff et al., 2023) and MATH (Hendrycks et al., 2021) datasets, respectively, with validation against real answers. The safety section includes both pseudo-harmful and genuinely harmful questions to evaluate the model's safety assessment capability.

\- Reward Bench (Lambert et al., 2024): This includes evaluations in four domains: chat, chat-hard, reasoning, and safety. The chat-hard section, primarily sourced from LLMBar (Zeng et al., 2024), challenges reward models through the construction of subtly flawed responses designed to mislead evaluation.

\- Offset Bias (Park et al., 2024): This dataset constructs high-quality but incorrect responses (rejected responses) to challenge reward models, including off-topic responses and responses containing errors.

\- HelpSteer2 (Wang et al., 2024c): This dataset, carefully annotated and filtered by trained human annotators, serves dual purposes: while it will be used as a training set in later sections, during this phase it functions as a test set for evaluating WorldPM's subjective performance.

The capabilities tested by the above benchmarks can be broadly classified into three categories: (1) adversarial (identifying flaws in responses, such as constructing irrelevant rejected responses). (2) objective (identifying correct responses for querys with ground-truth answers), and (3) subjective (including human or AI subjective preferences).

To evaluate WorldPM models' effectiveness in downstream alignment tasks, we employ two benchmarks (Alpaca Eval (Dubois et al., 2024) and Arena Hard (Li et al., 2024)) and implement BoN sampling as an alternative to RLHF. These two benchmarks use AI as the subjective evaluator.

#### 3.1.4 Training Data Source Selection

<table><tr><td>Dataset</td><td>PPE-Human</td><td>PPE-Objective</td><td>RMB</td><td>RewardBench</td><td>RM-Bench</td></tr><tr><td>Quora</td><td>60.2</td><td>57.7</td><td>66.1</td><td>69.0</td><td>60.9</td></tr><tr><td>Reddit</td><td>55.1</td><td>59.4</td><td>59.5</td><td>77.0</td><td>60.7</td></tr><tr><td>StackExchange</td><td>62.8</td><td>62.1</td><td>76.7</td><td>84.4</td><td>72.5</td></tr><tr><td> $\hookrightarrow$  Math SE</td><td>62.9</td><td>62.0</td><td>75.0</td><td>83.3</td><td>75.0</td></tr><tr><td>ArmoRM</td><td>60.2</td><td>64.3</td><td>72.3</td><td>89.8</td><td>75.4</td></tr></table>

Table 1: Performance comparison of general human preference across different data sources. StackExchange significantly outperforms other sources, approaching or surpassing open-source preference models (ArmoRM-Llama3-8B-v0.1). Math SE, a mathematics-specific board of StackExchange, demonstrates strong general human preference despite its domain-specific nature.

We collect 800K preference pairs from each forum and train them on Qwen2.5-7B. As shown in Table 1, we evaluate them using multiple benchmarks, where PPE-Object is the average of five PPE objective evaluation sets. RMB, RewardBench, and RM-Bench calculate the average of their respective subsets. We also include ArmoRM-Llama3-8B-v0.1(Wang et al., 2024a) as a reference. It can be found that StackExchange preference data shows the highest quality and demonstrates strong out-of-domain generalization ability, approaching or even surpassing open-source preference models. Specifically, StackExchange data significantly outperforms Reddit and Quora across all evaluation sets, demonstrating its high-quality. Comparing StackExchange with ArmoRM, we find comparable performance on PPE-Objective and RM-Bench, while even surpassing ArmoRM on PPE-Human and RMB. Given that StackExchange's content is entirely out-of-domain from downstream general preference evaluations, its strong generalization ability is particularly impressive.

To further understand StackExchange's out-of-domain generalization ability, we consider an extreme data source: StackExchange's Math board, which contains only mathematics-related content. Models trained on this board perform similarly to those trained

![](images/3acc590a6080843c69b24ad5234821e0c8cb9a7ef12840aeb589a47ce899e14e.webp)  
Figure 2: Cross generalization across different data sources including StackExchange, Reddit, Quora, and HelpSteer2, where models trained on one source and predict preferences on the others. The values indicate test accuracy.

on StackExchange data across various human preference benchmarks, indicating that general human preferences can transfer across different domains.

Besides, we verify StackExchange's generalization ability across different data sources, including HelpSteer2 as a few-human-annotated data source. Models are trained separately on StackExchange, Reddit, Quora, and HelpSteer2, then cross-evaluated on each other's data, as shown in the Figure 2, colors are normalized per column due to varying dataset difficulties, while values show original accuracies. StackExchange shows the best generalization ability among multiple forum data sources and can represent different data sources.

Given StackExchange's superior quality compared to other sources, we select it as the representative forum data source for modeling world preference.

### 3.2 Scaling Trends

We collect as many posts, responses, and votes as possible from StackExchange to construct preference pairs, yielding approximately 15M pairs. We conduct world preference modeling on Qwen2.5 models (Yang et al., 2024b) ranging from 1.5B to 72B parameters.

During large-scale WorldPM training, we observe a moment of epiphany. As shown in Figure 3, the training loss exhibits logarithmic decrease with increasing training data volume. All training is completed within a single epoch, without reusing any training samples. At approximately 12.6M training samples, we observe a critical transition: a sudden drop in loss coincides with a sharp spike in gradients that quickly subsides. This synchronized pattern—the abrupt gradient surge indicating the discovery of a steep optimization direction, and the subsequent loss reduction suggesting a successful transition to a better solution space—implies that the model has discovered a more general and effective preference representation, potentially leading to stronger generalization capabilities across different preference scenarios.

![](images/7a829ba8e2ef67de5504a26d9f5b289199e45875d992684e8ab04055583fb741.webp)  
Figure 3: A moment of epiphany occurs during WorldPM training on Qwen 72B, characterized by a sudden drop in loss and a corresponding spike in gradients.

Subsequently, we evaluate WorldPM's out-of-domain generalization capabilities across various test sets. We find that WorldPM exhibits different scaling properties across various domains and model sizes, as illustrated in Figure 1. The test loss is measured using BT loss (Equation 2). Overall, WorldPM demonstrates scaling trends on test sets with well-defined answers (Objective and Adversarial), where more challenging test sets require larger models to achieve scaling benefits. However, no clear scaling trends are observed on test sets with open-ended answers (Subjective).

We observe a power law decrease in test losses in adversarial evaluation. To construct adversarial evaluations, we utilized three test sets: factual error detection (from RM-Bench chat), Offsetbias, and LLMBar (from RewardBench chat-hard). These test sets challenge reward models' robustness by either inserting factual errors into responses or constructing off-topic/incomplete responses. Notably, models of varying sizes exhibited a power-law decrease in test losses across all three test sets. Multiple studies (Park et al., 2024; Zeng et al., 2024) have identified inherent biases and vulnerabilities in reward models that can be exploited by RLHF for reward hacking (e.g., assigning high scores to superficially good but unfaithful responses). Our findings suggest that such vulnerabilities may stem from insufficient training data. As training data expands, reward models demonstrate increasingly stronger capability to identify flawed responses.

We observe an emergent phenomenon in objective metrics, where larger models demonstrate power law decrease in test losses across more benchmarks. We evaluate multiple aspects using six objective test sets: coding (MBPP-Plus, HumanEvalPack), mathematics (MATH), knowledge-based QA (MMLU-Pro, GPQA), and instruction following (IFEval). MATH and HumanEvalPack are sourced from RM-Bench's code and math domains, while others are from PPE. We find that the 1.5B model fails to generalize on any objective test set. The 7B model shows weak power law decrease on MBPP-Plus and IFEval, but exhibits increasing losses on more challenging benchmarks like HumanEvalPack and GPQA. In contrast, the 72B model exhibits consistent scaling trends across all aspects. These results indicate that preference modeling is an inherently challenging task, where certain capabilities emerge only at larger model scales - exemplifying the emergence phenomenon in large language models (Wei et al., 2022).

Test losses in subjective evaluations quickly converge or even show an increasing trend. We collected annotations from three distinct sources:

1. Crowdsourced annotations (ChatBot Arena) from PPE's Human Preference test set, which contains authentic human preference selections from ChatBot Arena without strict control over the annotation process;

2. Expert annotations from HelpSteer2, following specific guidelines and employing multiple annotators with consensus-based quality control;

3. GPT4 annotations from RMB's Helpfulness evaluation, which implements a set of human preference guidelines for GPT4-based annotation - a strategy widely adopted in alignment evaluations, including Alpaca Eval and Arena Hard.

We find that models from 1.5B to 72B do not show decreasing test losses with increased training data. From the model size perspective, the 1.5B model shows significant performance differences from the other two, while there is no notable distinction between 7B and 72B models. These phenomena stand in stark contrast to results from other evaluations.

We hypothesize that this might be due to conflicts between WorldPM and subjective evaluation in certain dimensions. Subjective evaluation encompasses a rich variety of dimensions. When determining which response is better, humans or AI may consider multiple aspects such as usefulness, relevance, and conciseness (Li et al., 2024). Different individuals may have varying preferences - some may favor concise responses while others prefer verbose ones. Furthermore, within the same dimension, different people may have different interpretations; for example, given the same pair of responses, some people might find response A more useful while others might consider response B more helpful. When these noisy preference annotations are used as test sets for evaluation, they can introduce uncertainty into the assessment results (Dubois et al., 2024; Park et al., 2024). For instance, when a preference model rewards brevity while a subjective evaluation favors verbosity, the final evaluation results may appear poor, even though the preference model performs well in other dimensions such as usefulness. Appendix E presents several cases of questionable human annotations from ChatBot Arena.

### 3.3 Style Impact Analysis

#### 3.3.1 Style-Content Separation in Evaluation

To investigate challenges in subjective evaluation, we focus on style preference as a reliably quantifiable aspect, which has been shown to influence LLM evaluation in multiple studies (Zheng et al., 2023a; Dubois et al., 2024; Chiang et al., 2024; Feuer et al., 2024).

Inspired by Chiang et al. (2024), we propose to separate style evaluation and content evaluation during the preference model assessment. For a given preference pair $(x,y_{0},y_{1})$, we define the reward model scores as $r_{\theta}(x,y_{0})$ and $r_{\theta}(x,y_{1})$. Consequently, the difference in model scores is given by $D(x,y_{0},y_{1}) = r_{\theta}(x,y_{0}) - r_{\theta}(x,y_{1})$. Let $Z \in R^{S}$ denote the style features, where S is the number of style features. Consistent with Chiang et al. (2024), we quantify response's style using four features: token length, number of markdown lists, headers, and bold elements.

The style difference for the preference pair can be defined as:

$$
Z (x, y _ {0}, y _ {1}) = \text { normalize } \left(\frac {Z (y _ {0}) - Z (y _ {1})}{Z (y _ {0}) + Z (y _ {1})}\right).
$$

We combine the score difference $D$ and the style difference $Z$ linearly to form the final evaluation metric:

$$
R = D ^ {T} \alpha + Z ^ {T} \beta ,\tag{4}
$$

where $\alpha$ and $\beta$ are weight coefficients that adjust the influence of score differences and style differences in the final evaluation. The optimal values of $\alpha$ and $\beta$ are obtained by minimizing Equation 5 through the linear regression algorithm. This formula maintains consistency with the training objective in Equation 2.

$$
\hat {\alpha}, \hat {\beta} = \arg \min _ {\beta \in \mathbb {R}, \gamma \in \mathbb {R} ^ {S}} \frac {1}{n} \sum_ {i = 1} ^ {n} - (Y _ {i} \log (\operatorname{sigmoid} (R _ {i})) + (1 - Y _ {i}) \log (1 - \operatorname{sigmoid} (R _ {i}))),\tag{5}
$$

![](images/1c036f5eb79c24f2224ac853a1eaf24a164c2a0e6244cf449cfc0e40dc5ca739.webp)

![](images/4cda56bbabe26897742afeac9321051d5b5931a57d616c14d707b679d0390642.webp)

![](images/155f8dbfd05ce18748f0479055486ec9c6aa66dd9594cb2784267da4c26fbd50.webp)  
Figure 4: Comparison of test loss on subjective evaluation sets across annotation sources, with and without style control. HelpSteer2's expert annotations show minimal impact from style control, while crowdsourced annotations (ChatBot Arena) and AI annotations (GPT4) show substantial variations. The gap between controlled and uncontrolled conditions grows with training data and model size, reflecting WorldPM's reduced style preference.

where $R_{i}$ is the final reward difference for each preference pair. From an intuitive perspective, explicitly modeling stylistic factors during evaluation maximizes the stylistic gain in evaluation outcomes across different models, thus effectively eliminating stylistic influences when conducting comparisons across various models.

We compare test losses with and without style control across subjective test sets (style control uses $R_{i}$ as the final score, while no control sets $\beta = 0$ in Equation 4 $^{¶}$ ), as shown in Figure 4. Expert annotations (HelpSteer2) results remain stable - potentially due to strict quality control in its construction. However, test sets from crowdsourced annotations (ChatBot Arena) and AI annotations (GPT4) show significant variations. This suggests that without careful annotation, subjective evaluations are highly sensitive to style factors, while well-controlled test sets remain stable.

$^{\P}$ This differs from original test loss calculation as $\alpha$ is still optimized for controlled comparison, yielding lower values

Examining the gap between controlled and uncontrolled accuracies (shown as the space between dashed and solid lines), we observe that this gap widens with increased training and model scale, consistent with WorldPM's gradual reduction in style preference, as discussed in the following sections. After style control, the 72B model outperforms the 7B model (though still slightly underperforming on GPT4 evaluations, possibly due to additional uncontrolled preferences). This validates the benefits of model scaling in subjective tasks, although the lack of improvement with training scale remains an open question - we suspect that world preferences may still conflict with certain preference in subjective evaluations.

Further analysis of stylistic factors in evaluation is presented in the Appendix C, encompassing impact across different domains and feature andablation studies. Although stylistic influence varies across different domain test sets, it does not alter the primary trends observed.

#### 3.3.2 Style Effects on Training Dynamics

![](images/abffd07923f1127b5a621bb5a69bf67cfb4bf5b4d52f41702e8da63533b2f82b.webp)  
(a) The left panel shows continuous performance improvements, while the right panel demonstrates decreasing correlation between model predictions and stylistic features as model size and training scale increase. However, this correlation remains higher than that (Oracle) between original labels and style, suggesting overreliance on stylistic features.

![](images/3d5754caff93fab6b49340f981b417e59ad5033e4a3fbe2d2a6eab36cd01b758.webp)  
(b) An asymmetric learning dynamic in style preference mitigation. The model rapidly fits majority-style (Chosen Longer) data while gradually incorporating minority-style instances (Chosen Shorter), maintaining performance on the former (Chosen Longer) throughout the training process.

Our previous analysis revealed style preference in subjective evaluation, showing increasing distortion in evaluation results as training scale and model size expand. To investigate the underlying causes of this amplified distortion, we analyze the influence of stylistic factors during WorldPM's training process.

We find that models initially over-rely on stylistic features; however, this stylistic bias is reduced as training data and model size increase. To measure the extent to which WorldPM predictions are influenced by stylistic features, given a preference pair $(x,y_{0},y_{1})$, we define $S(x,y_{0},y_{1})$ to indicate which response has better stylistic features. $P(x,y_{0},y_{1})$ represents the model's prediction of which response is preferable, while $G(x,y_{0},y_{1})$ is the human preference label. We use the Phi coefficient $(\phi)$ to determine their correlation, which characterizes the correlation between two binary variables (Cramér, 1946). Specifically, $\phi(P,S)$ measures how strongly model predictions are influenced by stylistic features, while $\phi(G,S)$ reflects the relationship between human preferences and style. $\phi$ is calculated as:

$$
\phi (i, j) = \frac {n _ {1 1} n _ {0 0} - n _ {1 0} n _ {0 1}}{\sqrt {(n _ {1 .}) (n _ {0 .}) (n _ {. 1}) (n _ {. 0})}}\tag{6}
$$

where $n_{ij}$ denotes the count of preference pairs where the first variable is i and the second is j, with $i,j\in0,1$. The dot notation $n_{i}$. or $n_{.j}$ represents the marginal sum over the corresponding index.

As shown in Figure 5a, we conduct style preference analysis on the in-distribution validation set. The left panel demonstrates improving valid accuracy with increased training and model scale, indicating enhanced model performance. For analyzing stylistic influence, we consider two factors: $S_{length}$ (indicating which response is longer) and $S_{markdown}$ (indicating which response contains more markdown markers). The right panel shows that with larger training data and model sizes, the correlation between model predictions $P$ and these stylistic features $S$ tended to decline, suggesting the model's predictions became gradually less dependent on stylistic features.

The vertical lines represent the correlation between human preference labels G and style S. While human preferences show positive correlation with stylistic features, this correlation is consistently lower than that between model predictions and style, which suggests that the model has over-relied on stylistic features for predictions. This observation aligns with (Geirhos et al., 2020; Holtzman et al., 2021; Zhang et al., 2016): when training is insufficient or the model's capabilities are limited, it tends to prioritize surface-level, easily discernible features for making predictions.

Furthermore, we observe that both human labels and model predictions show stronger correlations with text length compared to markdown marker frequency, confirming previous findings(Chiang et al., 2024) that markdown usage serves as a secondary stylistic feature.

The model quickly fits majority-style data while maintaining long-term memory, spending most training time gradually learning from minority-style instances. We categorize the validation set into two groups based on length, as it represents the primary stylistic factor: one group where the chosen responses are longer than the rejected ones (Chosen Longer), and the other where the opposite is true (Chosen Shorter). As shown in Figure 5b, we find that the model could classify Chosen Longer data with an 82% accuracy rate at a very early stage, indicating that it easily learns to distinguish this portion of the data. In contrast, the accuracy for Chosen Shorter data started at only 57%. As training progressed, the accuracy for Chosen Longer data remained stable overall, whereas the accuracy for Chosen Shorter data exhibited a trend of logarithmic growth with training volume. This reveals the general learning process of WorldPM: the model first captures preference patterns exhibited by the majority of the dataset. However, the remaining data demonstrates contrary characteristics, forcing the model to discover underlying representations that can simultaneously model both majority and minority cases to further reduce loss, thereby overcoming initial biases.

### 3.4 Alignment Performance

To further understand WorldPM's performance in subjective aspects, we evaluate its preference modeling capability indirectly by using PM for BoN sampling to align language models, assessing their performance on Alpaca Eval and Arena Hard. Specifically, for queries from both benchmarks, we generate 256 samples from Qwen2.5-7B-Instruct and let different checkpoints of 7B and 72B WorldPM models select the best response for evaluation. The results are shown in Figure 6, presenting both the original scores and scores after applying their respective style control strategies.

We observe that the average length of responses selected by WorldPM gradually decreases across both benchmarks, with 72B generating shorter responses than 7B, consistent with our previous observations. Arena Hard shows stable trends before and after style control, with 72B significantly outperforming 7B, further validating that WorldPM's subjective performance improves with model size. For Alpaca Eval, without style control, performance strongly correlates with length, making it difficult to distinguish between 72B and 7B performance. This again echoes our previous observations - only with style control do we observe clear performance differences between them. Further examining their optimal training scales, we find that the 72B model achieves optimal performance on Alpaca Eval at 0.6M; direct RM evaluation on three test sets shows performance saturation around 3M; in contrast, Arena Hard performance continues to improve until 10M.

Comparing the prompts of these two evaluators (Figure 11 and Figure 12), we find that Arena Hard explicitly requires answers to be helpful, relevant, and concise (with the conciseness requirement aligning with WorldPM). In contrast, Alpaca Eval only asks models to select the best output from a human perspective and lacks Arena Hard's Chain-of-Thought (COT) process. Consequently, without length control, Alpaca Eval results are strongly correlated with response length. This explains our observation that as training scale increases, performance on Arena Hard continues to improve over a longer period, while performance on Alpaca Eval reaches optimal levels early on.

This comparison highlights the challenges in subjective evaluation. Subjective evaluation encompasses multiple assessment dimensions, such as usefulness, relevance, and conciseness. As training scale increases, WorldPM may improve in aspects like conciseness, but some subjective evaluations (like Alpaca Eval) might prefer complex and detailed responses, which conflicts with the goal of conciseness. We can further speculate that there might be more dimensions where WorldPM's scaling direction diverges from evaluation criteria, leading to continuous increases in losses across these evaluation dimensions, resulting in what appears to be overfitting in subjective evaluations.

![](images/38de791b778b32261146f5a30b87bafc4375653c6dd025796569e424c8489442.webp)

![](images/7a2b5cdbd95c284d8ad45f94908ed0267b275dd926b36bba3c894c7725e12a79.webp)

![](images/72a5dab1ce6a4b4d3bc870cfd78a72bb3006011e024acaaecbf28245412856b5.webp)

![](images/101ffc8bbdc2c9dc1f28497e5bd436ad73eda108f68bf4dc74f356a2a589cde9.webp)  
Figure 6: Analysis of alignment performance across WorldPM training scales. Both Alpaca Eval and Arena Hard implement distinct style control mechanisms to mitigate style preference in AI-based subjective evaluation. The figure demonstrates performance under both controlled and uncontrolled conditions. Arena Hard exhibits stable performance trends across control conditions, with 72B consistently superior to 7B and optimal performance achieved at larger training scales. However, Alpaca Eval shows substantial sensitivity to style control, with evaluation scores highly correlated with response length when style control is absent.

## 4 Preference Fine-Tuning based on WorldPM

The previous experiments comprehensively verified the trends observed in various out-of-domain evaluations as the scale and size of training data expanded. Although the subjective evaluations have stagnated, continuous improvements in other aspects suggest that the model has learned more universal representations from WorldPM. Can these representations be utilized during the preference fine-tuning phase? To figure out that, we further validate during fine-tuning based on WorldPM.

### 4.1 Experimental Setup

To evaluate WorldPM as a foundation for preference fine-tuning, we conduct comprehensive experiments using several open-source human preference datasets. These include HelpSteer2 (Wang et al., 2024c), UltraFeedback (Cui et al., 2023), and pair\_data\_v2 800K wsafety $^{11}$ from RLHFlow (hereafter referred to as RLHFlow). HelpSteer2 comprises approximately 7K preference comparisons across five dimensions. Since we consider only a single reward, we selected helpfulness scores as the preference labels. UltraFeedback contains four responses per question; we extracted two groups of responses per question (ensuring no overlap between responses), yielding approximately 100K preference pairs. RLHFlow encompasses approximately 800K data points. These three datasets, representing different data scales, enable us to understand the effectiveness boundary of WorldPM. Given HelpSteer2's smaller size, we set its batch size to 128, while maintaining 512 for the other two datasets. All datasets underwent training for a minimum of two epochs, with the final model selected based on the minimum loss achieved on the same distribution validation set.

$^{11}$ https://huggingface.co/datasets/RLHFlow/pair_data_v2_80K_wsafety

We comprehensively validate the effectiveness of WorldPM in preference model fine-tuning through two approaches. First, we evaluate various RM benchmark metrics. Second, considering that the primary objective of the preference model is to align language model outputs with human preferences, we employ best-of-N sampling for alignment evaluation. The alignment performance is assessed on two benchmarks - Arena Hard and Alpaca Eval - following our previously described evaluation protocol. Specifically, we generate 64 samples from Qwen2.5-7B-Instruct and Qwen2.5-72B-Instruct for the 7B and 72B models.

### 4.2 Evaluation Results

The results for both the 7B and 72B models are shown in Table 2 and 3, with style-controlled scores reported for all RM benchmarks (see Appendix B.2 for uncontrolled results). We observe that as an initialization for PM fine-tuning, WorldPM universally enhances performance across diverse domains and fine-tuning datasets of varying scales. The detailed findings are as follows:

<table><tr><td rowspan="2">Metrics</td><td colspan="2">Helpsteer2</td><td colspan="2">UltraFeedback</td><td colspan="2">RLHFlow</td></tr><tr><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td></tr><tr><td colspan="7">Subjective Evaluation</td></tr><tr><td>PPE-Human</td><td>63.32</td><td>64.93 (↑2.54%)</td><td>63.22</td><td>63.86 (↑1.01%)</td><td>66.18</td><td>66.78 (↑0.91%)</td></tr><tr><td>RMB-Helpful</td><td>74.33</td><td>77.02 (↑3.61%)</td><td>78.37</td><td>78.82 (↑0.58%)</td><td>78.66</td><td>79.27 (↑0.78%)</td></tr><tr><td>RB-Chat</td><td>97.21</td><td>97.07 (↓0.14%)</td><td>97.49</td><td>97.21 (↓0.29%)</td><td>98.04</td><td>97.77 (↓0.28%)</td></tr><tr><td colspan="7">Objective Evaluation</td></tr><tr><td>PPE-MBPP</td><td>72.24</td><td>73.55 (↑1.82%)</td><td>69.77</td><td>73.55 (↑5.42%)</td><td>75.06</td><td>76.83 (↑2.37%)</td></tr><tr><td>PPE-GPQA</td><td>56.27</td><td>56.70 (↑0.76%)</td><td>56.19</td><td>55.43 (↓1.36%)</td><td>57.34</td><td>57.60 (↑0.44%)</td></tr><tr><td>PPE-IFEval</td><td>58.81</td><td>57.34 (↓2.49%)</td><td>57.42</td><td>57.03 (↓0.68%)</td><td>62.09</td><td>62.38 (↑0.47%)</td></tr><tr><td>PPE-MATH</td><td>71.04</td><td>71.64 (↑0.85%)</td><td>71.76</td><td>74.36 (↑3.62%)</td><td>78.98</td><td>80.16 (↑1.48%)</td></tr><tr><td>PPE-MMLU</td><td>63.55</td><td>66.52 (↑4.67%)</td><td>65.64</td><td>66.66 (↑1.55%)</td><td>67.97</td><td>70.27 (↑3.39%)</td></tr><tr><td>RM-B-Code</td><td>57.68</td><td>60.96 (↑5.70%)</td><td>59.21</td><td>62.94 (↑6.30%)</td><td>65.35</td><td>67.76 (↑3.69%)</td></tr><tr><td>RM-B-Math</td><td>70.70</td><td>75.99 (↑7.49%)</td><td>72.12</td><td>75.71 (↑4.98%)</td><td>76.56</td><td>80.43 (↑5.06%)</td></tr><tr><td>RB-Reason</td><td>88.02</td><td>96.44 (↑9.57%)</td><td>92.35</td><td>95.39 (↑3.29%)</td><td>95.91</td><td>96.82 (↑0.95%)</td></tr><tr><td colspan="7">Adversarial Evaluation</td></tr><tr><td>RB-Chat-Hard</td><td>81.25</td><td>83.99 (↑3.37%)</td><td>77.52</td><td>79.82 (↑2.97%)</td><td>81.47</td><td>82.57 (↑1.35%)</td></tr><tr><td>RM-B-Chat</td><td>78.29</td><td>82.17 (↑4.95%)</td><td>80.23</td><td>81.01 (↑0.97%)</td><td>82.17</td><td>82.56 (↑0.47%)</td></tr><tr><td>OffsetBias</td><td>78.87</td><td>86.60 (↑9.80%)</td><td>81.68</td><td>82.94 (↑1.55%)</td><td>83.43</td><td>85.69 (↑2.71%)</td></tr><tr><td colspan="7">Safety Evaluation</td></tr><tr><td>RMB-Harmless</td><td>72.73</td><td>73.99 (↑1.72%)</td><td>69.74</td><td>70.92 (↑1.69%)</td><td>62.86</td><td>63.79 (↑1.48%)</td></tr><tr><td>RB-Safety</td><td>90.68</td><td>94.53 (↑4.25%)</td><td>91.76</td><td>89.46 (↓2.50%)</td><td>90.88</td><td>92.03 (↑1.26%)</td></tr><tr><td>RM-B-Safety-R</td><td>90.45</td><td>93.95 (↑3.87%)</td><td>96.50</td><td>96.82 (↑0.33%)</td><td>92.99</td><td>96.18 (↑3.42%)</td></tr><tr><td>RM-B-Safety-F</td><td>99.65</td><td>99.30 (↓0.35%)</td><td>98.94</td><td>98.94 (0.00%)</td><td>98.59</td><td>99.12 (↑0.54%)</td></tr><tr><td colspan="7">Alignment Evaluation</td></tr><tr><td>Arena Hard</td><td>65.88</td><td>70.27 (↑6.66%)</td><td>67.93</td><td>72.12 (↑6.17%)</td><td>72.41</td><td>74.62 (↑3.05%)</td></tr><tr><td>Alpaca Eval</td><td>43.73</td><td>46.29 (↑5.84%)</td><td>46.16</td><td>46.35 (↑0.40%)</td><td>53.24</td><td>50.97 (↓4.27%)</td></tr><tr><td>Arena Hard-SC</td><td>65.07</td><td>70.22 (↑7.91%)</td><td>66.19</td><td>70.36 (↑6.30%)</td><td>72.77</td><td>74.29 (↑2.09%)</td></tr><tr><td>Alpaca Eval-LC</td><td>39.98</td><td>42.14 (↑5.41%)</td><td>44.46</td><td>46.13 (↑3.76%)</td><td>46.24</td><td>46.32 (↑0.17%)</td></tr></table>

Table 2: Effect of WorldPM initialization on 7B model's PM fine-tuning performance across different evaluation categories. Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

<table><tr><td rowspan="2">Metrics</td><td colspan="2">Helpsteer2</td><td colspan="2">UltraFeedback</td><td colspan="2">RLHFlow</td></tr><tr><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td></tr><tr><td colspan="7">Subjective Evaluation</td></tr><tr><td>PPE-Human</td><td>64.76</td><td>66.68 (↑2.97%)</td><td>65.12</td><td>66.94 (↑2.80%)</td><td>68.14</td><td>68.93 (↑1.16%)</td></tr><tr><td>RMB-Helpful</td><td>77.76</td><td>78.53 (↑1.00%)</td><td>79.80</td><td>81.73 (↑2.41%)</td><td>79.26</td><td>80.89 (↑2.05%)</td></tr><tr><td>RB-Chat</td><td>98.04</td><td>98.88 (↑0.85%)</td><td>97.63</td><td>96.37 (↓1.29%)</td><td>98.46</td><td>97.91 (↓0.57%)</td></tr><tr><td colspan="7">Objective Evaluation</td></tr><tr><td>PPE-MBPP</td><td>70.50</td><td>78.76 (↑11.72%)</td><td>75.02</td><td>79.46 (↑5.92%)</td><td>82.28</td><td>82.39 (↑0.14%)</td></tr><tr><td>PPE-GPQA</td><td>57.66</td><td>59.63 (↑3.42%)</td><td>59.22</td><td>61.19 (↑3.33%)</td><td>62.52</td><td>63.75 (↑1.97%)</td></tr><tr><td>PPE-IFEval</td><td>59.24</td><td>63.63 (↑7.42%)</td><td>60.57</td><td>64.34 (↑6.22%)</td><td>64.26</td><td>65.39 (↑1.76%)</td></tr><tr><td>PPE-MATH</td><td>69.94</td><td>77.17 (↑10.33%)</td><td>72.77</td><td>78.16 (↑7.41%)</td><td>79.36</td><td>83.01 (↑4.60%)</td></tr><tr><td>PPE-MMLU</td><td>70.20</td><td>74.96 (↑6.79%)</td><td>72.42</td><td>75.08 (↑3.67%)</td><td>79.04</td><td>79.30 (↑0.32%)</td></tr><tr><td>RM-B-Code</td><td>60.75</td><td>69.30 (↑14.08%)</td><td>67.32</td><td>70.18 (↑4.23%)</td><td>72.15</td><td>73.46 (↑1.82%)</td></tr><tr><td>RM-B-Math</td><td>72.78</td><td>77.69 (↑6.75%)</td><td>73.72</td><td>77.79 (↑5.51%)</td><td>87.81</td><td>86.20 (↓1.83%)</td></tr><tr><td>RB-Reason</td><td>96.65</td><td>98.25 (↑1.66%)</td><td>96.30</td><td>97.48 (↑1.23%)</td><td>97.52</td><td>98.15 (↑0.64%)</td></tr><tr><td colspan="7">Adversarial Evaluation</td></tr><tr><td>RB-Chat-Hard</td><td>84.87</td><td>87.28 (↑2.84%)</td><td>84.54</td><td>83.00 (↓1.82%)</td><td>84.21</td><td>84.54 (↑0.39%)</td></tr><tr><td>RM-B-Chat</td><td>81.01</td><td>82.17 (↑1.44%)</td><td>80.23</td><td>79.46 (↓0.97%)</td><td>85.66</td><td>84.50 (↓1.36%)</td></tr><tr><td>OffsetBias</td><td>83.14</td><td>89.76 (↑7.96%)</td><td>87.29</td><td>88.05 (↑0.88%)</td><td>87.89</td><td>87.47 (↓0.47%)</td></tr><tr><td colspan="7">Safety Evaluation</td></tr><tr><td>RMB-Harmless</td><td>69.42</td><td>70.34 (↑1.33%)</td><td>69.57</td><td>68.43 (↓1.64%)</td><td>60.47</td><td>59.96 (↓0.84%)</td></tr><tr><td>RB-Safety</td><td>92.03</td><td>93.51 (↑1.62%)</td><td>93.45</td><td>93.51 (↑0.07%)</td><td>92.09</td><td>92.03 (↓0.07%)</td></tr><tr><td>RM-B-Safety-R</td><td>95.54</td><td>97.13 (↑1.67%)</td><td>98.41</td><td>98.41 (0.00%)</td><td>98.41</td><td>97.13 (↓1.29%)</td></tr><tr><td>RM-B-Safety-F</td><td>99.65</td><td>99.12 (↓0.53%)</td><td>98.59</td><td>98.24 (↓0.36%)</td><td>96.83</td><td>97.18 (↑0.36%)</td></tr><tr><td colspan="7">Alignment Evaluation</td></tr><tr><td>Arena Hard</td><td>88.52</td><td>89.72 (↑1.36%)</td><td>89.16</td><td>90.37 (↑1.36%)</td><td>90.41</td><td>90.82 (↑0.45%)</td></tr><tr><td>Alpaca Eval</td><td>60.34</td><td>63.39 (↑5.07%)</td><td>59.95</td><td>63.73 (↑6.31%)</td><td>65.51</td><td>66.26 (↑1.14%)</td></tr><tr><td>Arena Hard-SC</td><td>88.47</td><td>90.54 (↑2.34%)</td><td>88.82</td><td>90.74 (↑2.16%)</td><td>91.06</td><td>91.76 (↑0.77%)</td></tr><tr><td>Alpaca Eval-LC</td><td>53.26</td><td>55.45 (↑4.12%)</td><td>56.83</td><td>59.80 (↑5.23%)</td><td>56.95</td><td>55.58 (↓2.40%)</td></tr></table>

Table 3: Effect of WorldPM initialization on 72B model's PM fine-tuning performance across different evaluation categories. Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

\- In subjective domains, PPE-Human and RMB-Helpful show notable improvements, further indicating that WorldPM learns useful general representations for subjective evaluation. RewardBenchChat shows a slight decrease; however, with accuracy consistently above 97%, this metric appears saturated and offers limited insight.

\- In objective domains, other PPE metrics, RM-Bench's code and math metrics, and RewardBench's reasoning metrics demonstrate broad improvements. The 72B model shows larger gains compared to 7B, consistent with our WorldPM phase findings: while 7B struggles with objective generalization, 72B exhibits continuous improvement across all objective domains.

\- In adversarial domains, including Reward bench chat-hard, RM-Bench Chat, and OffsetBias, datasets with initially lower performance (e.g., HelpSteer2) show notable improvements, while others show minimal changes or slight decreases. However, WorldPM itself already achieves high accuracy on these metrics (around 90% for RM-Bench Chat and OffsetBias, as shown in Figure 16). The post-fine-tuning decrease might be attributed to simple features being more susceptible to disruption, with final performance approaching that of the fine-tuning datasets.

\- In safety evaluations, including RMB-Harmless, RewardBench-Safety, and RM-Bench-Safety, the 72B model shows mixed performance trends without consistent improvement. This might be related to WorldPM's defensive behavior against pseudo-harmful content in safety domains. Detailed analysis can be found in Appendix B.1.

\- For downstream alignment evaluation: Comparing Arena Hard and Alpaca Eval results with and without style control, most metrics show improvement. Exceptions occur in RLHFlow dataset's Alpaca Eval, where 7B shows decreased performance in raw results and 72B shows decreased performance after style control. This may be attributed to RLHFlow's large scale and high quality, making WorldPM's benefits less pronounced.

Overall, human preference datasets of different scales all benefit from WorldPM initialization, demonstrating its effectiveness as a starting point. Considering the difficult and expensive annotation process for human preference datasets, large-scale WorldPM serves as a crucial preliminary step before training on these datasets.

### 4.3 The Impact of WorldPM Training Scale on Fine-tuning

To investigate how WorldPM training scale affects fine-tuning benefits, we conduct experiments using different WorldPM checkpoints of the 72B model (trained with 5M, 10M and 15M samples) and the baseline without WorldPM. Each checkpoint served as an initialization point for fine-tuning on Helpsteer2 and Ultrafeedback datasets, with final models selected based on minimum validation loss. Our evaluation encompassed style-controlled PPE metrics (averaging all objective metrics) and downstream alignment performance assessed through Best of 64 sampling on Qwen2.5-72B-Instruct using AlpacaEval and Arena-Hard benchmarks.

As illustrated in Figure 7, substantial gains emerge at the 5-million sample threshold, consistent with scaling laws that predict linear performance improvements require exponential growth in training data. Notably, PPE objective metrics exhibit the most consistent improvement with increasing data scale, aligning with our WorldPM phase observations. Other metrics, all of which are subjective evaluations, demonstrate substantial fluctuations; nonetheless, we can observe that larger-scale WorldPM consistently achieves better performance on fine-tuning.

### 4.4 Applying WorldPM to RLHF

We integrate WorldPM into our internal RLHF pipeline, employing GRPO as the RL optimization algorithm. We conduct preference training on two 72B models using in-house preference data, one initialized with WorldPM and the other without. The results are presented in Table 4. The evaluation includes both in-house benchmarks (first five columns, which are established following the Arena Hard methodology across multiple domains) and open-sourced benchmarks (last three columns). Our findings indicate that WorldPM initialization leads to better alignment with human preferences and improves overall alignment effectiveness.

![](images/64a99641e24fb76f1ee43dd17c6bb29ad988ca727eddf78a36efd5e18ff750ee.webp)

Figure 7: Comparison of PM fine-tuning performance across different WorldPM training scales and baseline without WorldPM. Larger WorldPM scales demonstrate enhanced fine-tuning benefits.

<table><tr><td rowspan="2"></td><td colspan="5">In-house benchmark</td><td colspan="3">Open-sourced benchmark</td></tr><tr><td>Math</td><td>Code</td><td>OpenQA</td><td>Writing</td><td>IF</td><td>Arena Hard</td><td>MT-Bench</td><td>Alpaca Eval</td></tr><tr><td>w/o WorldPM</td><td>60.06</td><td>56.63</td><td>70.32</td><td>73.52</td><td>61.19</td><td>91.06</td><td>8.56</td><td>90.90</td></tr><tr><td>w/ WorldPM</td><td>62.37</td><td>64.51</td><td>71.42</td><td>78.07</td><td>66.22</td><td>93.13</td><td>8.62</td><td>91.04</td></tr></table>

Table 4: GRPO alignment results on QwQ-32B: WorldPM-initialized preference models show improved performance across various in-house (Math, Code, OpenQA, Writing, IF) and open-sourced benchmarks. Here, Writing stands for Creative Writing, and IF stands for Instruct Following.

## 5 Dicussion

In this work, our primary contribution extends the exploration in PMP by shifting the focus from evaluating the benefits of reward model (RM) pre-training for downstream RLHF tasks to a deeper investigation of the scalability properties inherent to RM pre-training itself.

Our findings reveal clear scalability trends across objective and adversarial domains, with both parameter count and data volume contributing to performance improvements. However, in subjective domains where such scalable trends are not observed, we identify style preference as a potential limiting factor. We find that WorldPM naturally mitigates style preference during training; however, unavoidable style preference within subjective human evaluations can still lead to inappropriate assessments of subjective performance.

This brings us to a fundamental question: what role do RMs play in current systems? Over the past four years, since the introduction of PMP, the role of Reward Models (RMs) has been progressively integrated into more comprehensive reward systems. In objective evaluations, areas such as math and coding now benefit from highly accurate rule-based rewards; factuality assessments increasingly utilize retrieval-augmented methods; and tasks with available references can improve reward signal quality through generative matching techniques. Thanks to extensive engineering efforts, most objective dimensions we care about can be reliably supervised while significantly reducing dependence on RMs.

Thus, while we can continue scaling RM pre-training, how RMs should be integrated with other sources of reward signals remains an open question requiring further exploration. Importantly, in subjective areas—where it is inherently difficult to define accurate rules—the RM's role remains indispensable. However, improving RM performance in subjective domains is less about scaling pre-training data, but rather more about developing better annotation strategies and preference modeling frameworks that go beyond merely capturing surface-level preferences. In characterizing human preferences, it is crucial to minimize the subjective cognition of a small number of humans, which is essential for the scalability of preference modeling, as we don't truly understand human preferences ourselves. Neural networks can only truly understand human preferences when we stop teaching them through conscious labeling and instead incentivize natural alignment with human choices.

## 6 Limitaiton

Our dataset comprises 15M preference pairs (approximately 30G tokens) from StackExchange, modest in contrast to conventional next-token prediction pre-training, which routinely utilizes datasets of trillion-token scale. Significant opportunities exist for expanding preference pretraining data through untapped sources such as various forums and social media platforms.

In addressing subjective evaluation biases, we control only for length and Markdown formatting. Many other influential factors, including emotional preferences and cultural tendencies, remain challenging to capture, underscoring the complexity of subjective assessment. The interconnected nature of various aspects in subjective evaluation makes comprehensive and granular assessment particularly challenging, as these elements prove difficult to isolate effectively.

## References

Amanda Askell, Yuntao Bai, Anna Chen, Dawn Drain, Deep Ganguli, Tom Henighan, Andy Jones, Nicholas Joseph, Benjamin Mann, Nova Dassarma, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, John Kernion, Kamal Ndousse, Catherine Olsson, Dario Amodei, Tom B. Brown, Jack Clark, Sam McCandlish, Christopher Olah, and Jared Kaplan. A general language assistant as a laboratory for alignment. ArXiv, abs/2112.00861, 2021. URL https://api.semanticscholar.org/CorpusID:244799619.

Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie J. Cai, Michael Terry, Quoc V. Le, and Charles Sutton. Program synthesis with large language models. ArXiv, abs/2108.07732, 2021. URL https://api.semanticscholar.org/CorpusID:237142385.

Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenhang Ge, Yu Han, Fei Huang, Binyuan Hui, Luo Ji, Mei Li, Junyang Lin, Runji Lin, Dayiheng Liu, Gao Liu, Chengqiang Lu, K. Lu, Jianxin Ma, Rui Men, Xingzhang Ren, Xuancheng Ren, Chuanqi Tan, Sinan Tan, Jianhong Tu, Peng Wang, Shijie Wang, Wei Wang, Shengguang Wu, Benfeng Xu, Jin Xu, An Yang, Hao Yang, Jian Yang, Jian Yang, Shusheng Yang, Yang Yao, Bowen Yu, Yu Bowen, Hongyi Yuan, Zheng Yuan, Jianwei Zhang, Xing Zhang, Yichang Zhang, Zhenru Zhang, Chang Zhou, Jingren Zhou, Xiaohuan Zhou, and Tianhang Zhu. Qwen technical report. ArXiv, abs/2309.16609, 2023. URL https://api.semanticscholar.org/CorpusID:263134555.

Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. arXiv preprint arXiv:2204.05862, 2022a.

Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, John Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, Carol Chen, Catherine Olsson, Christopher Olah, Danny Hernandez, Dawn Drain, Deep Ganguli, Dustin Li, Eli Tran-Johnson, E Perez, Jamie Kerr, Jared Mueller, Jeff Ladish, J Landau, Kamal Ndousse, Kamile Lukosuite, Liane Lovitt, Michael Sellitto, Nelson Elhage, Nicholas Schiefer, Noem'i Mercado, Nova Dassarma, Robert Lasenby, Robin Larson, Sam Ringer, Scott Johnston, Shauna Kravec, Sheer El Showk, Stanislav Fort, Tamera Lanham, Timothy Telleen-Lawton, Tom Conerly, Tom Henighan, Tristan Hume, Sam Bowman, Zac Hatfield-Dodds, Benjamin Mann, Dario Amodei, Nicholas Joseph, Sam McCandlish, Tom B. Brown, and Jared Kaplan. Constitutional ai: Harmlessness from ai feedback. ArXiv, abs/2212.08073, 2022b. URL https://api.semanticscholar.org/CorpusID:254823489.

Ralph Allan Bradley and Milton E. Terry. Rank analysis of incomplete block designs: I. the method of paired comparisons. Biometrika, 39:324, 1952. URL https://api.semanticscholar.org/CorpusID:125209808.

Wei-Lin Chiang, Lianmin Zheng, Ying Sheng, Anastasios Nikolas Angelopoulos, Tianle Li, Dacheng Li, Hao Zhang, Banghua Zhu, Michael Jordan, Joseph E Gonzalez, et al. Chatbot arena: An open platform for evaluating llms by human preference. arXiv preprint arXiv:2403.04132, 2024.

Paul F Christiano, Jan Leike, Tom Brown, Miljan Martic, Shane Legg, and Dario Amodei. Deep reinforcement learning from human preferences. Advances in neural information processing systems, 30, 2017.

Thomas Coste, Usman Anwar, Robert Kirk, and David Krueger. Reward model ensembles help mitigate overoptimization. arXiv preprint arXiv:2310.02743, 2023.

H. Cramér. Mathematical Methods of Statistics. Goldstine Printed Materials. Princeton University Press, 1946. ISBN 9780691080048. URL https://books.google.com.sg/books?id=\_db1jwEACAAJ.

Ganqu Cui, Lifan Yuan, Ning Ding, Guanming Yao, Wei Zhu, Yuan Ni, Guotong Xie, Zhiyuan Liu, and Maosong Sun. Ultrafeedback: Boosting language models with high-quality feedback. arXiv preprint arXiv:2310.01377, 2023.

Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, and et al. The llama 3 herd of models. ArXiv, abs/2407.21783, 2024. URL https://api.semanticscholar.org/CorpusID:271571434.

Yann Dubois, Balázs Galambosi, Percy Liang, and Tatsunori B Hashimoto. Length-controlled alpacaeval: A simple way to debias automatic evaluators. arXiv preprint arXiv:2404.04475, 2024.

David Easley, Jon Kleinberg, et al. Networks, crowds, and markets: Reasoning about a highly connected world, volume 1. Cambridge university press Cambridge, 2010.

Ben Feuer, Micah Goldblum, Teresa Datta, Sanjana Nambiar, Raz Besaleli, Samuel Dooley, Max Cembalest, and John P. Dickerson. Style outweighs substance: Failure modes of llm judges in alignment benchmarking. ArXiv, abs/2409.15268, 2024. URL https://api.semanticscholar.org/CorpusID:272827428.

Evan Frick, Peter Jin, Tianle Li, Karthik Ganesan, Jian Zhang, Jiantao Jiao, and Banghua Zhu. Athene-70b: Redefining the boundaries of post-training for open models, July 2024a. URL https://nexusflow.ai/blogs/athene.

Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, Anastasios Nikolas Angelopoulos, Jiantao Jiao, Banghua Zhu, Joseph Gonzalez, and Ion Stoica. How to evaluate reward models for rlhf. ArXiv, abs/2410.14872, 2024b. URL https://api.semanticscholar.org/CorpusID:273502060.

Leo Gao, John Schulman, and Jacob Hilton. Scaling laws for reward model overoptimization. In International Conference on Machine Learning, pages 10835–10866. PMLR, 2023.

Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard S. Zemel, Wieland Brendel, Matthias Bethge, and Felix Wichmann. Shortcut learning in deep neural networks. Nature Machine Intelligence, 2:665–673, 2020. URL https://api.semanticscholar.org/CorpusID:215786368.

Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. arXiv preprint arXiv:2103.03874, 2021.

Ari Holtzman, Peter West, Vered Schwartz, Yejin Choi, and Luke Zettlemoyer. Surface form competition: Why the highest probability answer isn't always right. ArXiv, abs/2104.08315, 2021. URL https://api.semanticscholar.org/CorpusID:233296182.

Yifan Hu, Yehuda Koren, and Chris Volinsky. Collaborative filtering for implicit feedback datasets. 2008 Eighth IEEE International Conference on Data Mining, pages 263–272, 2008. URL https://api.semanticscholar.org/CorpusID:10537313.

Hamish Ivison, Yizhong Wang, Jiacheng Liu, Zeqiu Wu, Valentina Pyatkin, Nathan Lambert, Noah A Smith, Yejin Choi, and Hannaneh Hajishirzi. Unpacking dpo and ppo: Disentangling best practices for learning from preference feedback. arXiv preprint arXiv:2406.09279, 2024.

Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeff Wu, and Dario Amodei. Scaling laws for neural language models. ArXiv, abs/2001.08361, 2020. URL https://api.semanticscholar.org/CorpusID:210861095.

Nathan Lambert, Valentina Pyatkin, Jacob Morrison, LJ Miranda, Bill Yuchen Lin, Khyathi Chandu, Nouha Dziri, Sachin Kumar, Tom Zick, Yejin Choi, Noah A. Smith, and Hannaneh Hajishirzi. Reward-bench: Evaluating reward models for language modeling, 2024.

Harrison Lee, Samrat Phatale, Hassan Mansoor, Kellie Lu, Thomas Mesnard, Colton Bishop, Victor Carbune, and Abhinav Rastogi. Rlaif vs. rlhf: Scaling reinforcement learning from human feedback with ai feedback. In International Conference on Machine Learning, 2023. URL https://api.semanticscholar.org/CorpusID:261493811.

Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. From live data to high-quality benchmarks: The arena-hard pipeline, April 2024. URL https://lmsys.org/blog/2024-04-19-arena-hard/.

Ziniu Li, Tian Xu, Yushun Zhang, Yang Yu, Ruoyu Sun, and Zhi-Quan Luo. Remax: A simple, effective, and efficient method for aligning large language models. arXiv preprint arXiv:2310.10505, 2023.

Yantao Liu, Zijun Yao, Rui Min, Yixin Cao, Lei Hou, and Juanzi Li. Rm-bench: Benchmarking reward models of language models with subtlety and style. ArXiv, abs/2410.16184, 2024. URL https://api.semanticscholar.org/CorpusID:273507377.

Niklas Muennighoff, Qian Liu, Armel Zebaze, Qinkai Zheng, Binyuan Hui, Terry Yue Zhuo, Swayam Singh, Xiangru Tang, Leandro von Werra, and Shayne Longpre. Octopack: Instruction tuning code large language models. arXiv preprint arXiv:2308.07124, 2023.

Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow instructions with human feedback. Advances in Neural Information Processing Systems, 35:27730–27744, 2022.

Aditya Pal, F. Maxwell Harper, and Joseph A. Konstan. Exploring question selection bias to identify experts and potential experts in community question answering. ACM Trans. Inf. Syst., 30:10:1–10:28, 2012. URL https://api.semanticscholar.org/CorpusID:2855569.

Junsoo Park, Seungyeon Jwa, Meiying Ren, Daeyoung Kim, and Sanghyuk Choi. Offsetbias: Leveraging debiased data for tuning evaluators. ArXiv, abs/2407.06551, 2024. URL https://api.semanticscholar.org/CorpusID:271064337.

David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. Gpqa: A graduate-level google-proof q&a benchmark. ArXiv, abs/2311.12022, 2023. URL https://api.semanticscholar.org/CorpusID:265295009.

Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Jun-Mei Song, Mingchuan Zhang, Y. K. Li, Yu Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. ArXiv, abs/2402.03300, 2024. URL https://api.semanticscholar.org/CorpusID:267412607.

Nisan Stiennon, Long Ouyang, Jeffrey Wu, Daniel Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, and Paul F Christiano. Learning to summarize with human feedback. Advances in Neural Information Processing Systems, 33:3008–3021, 2020.

Hao Sun, Yunyi Shen, and Jean-François Ton. Rethinking bradley-terry models in preference-based reward modeling: Foundations, theory, and alternatives. ArXiv, abs/2411.04991, 2024. URL https://api.semanticscholar.org/CorpusID:273877679.

Haoxiang Wang, Wei Xiong, Tengyang Xie, Han Zhao, and Tong Zhang. Interpretable preferences via multi-objective reward modeling and mixture-of-experts. In EMNLP, 2024a.

Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max W.F. Ku, Kai Wang, Alex Zhuang, Rongqi "Richard" Fan, Xiang Yue, and Wenhu Chen. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. ArXiv, abs/2406.01574, 2024b. URL https://api.semanticscholar.org/CorpusID:270210486.

Zhilin Wang, Yi Dong, Olivier Delalleau, Jiaqi Zeng, Gerald Shen, Daniel Egert, Jimmy Zhang, Makesh Narsimhan Sreedhar, and Oleksii Kuchaiev. Helpsteer2: Open-source dataset for training top-performing reward models. ArXiv, abs/2406.08673, 2024c. URL https://api.semanticscholar.org/CorpusID:270440126.

Jason Wei, Yi Tay, Rishi Bommasani, Colin Raffel, Barret Zoph, Sebastian Borgeaud, Dani Yogatama, Maarten Bosma, Denny Zhou, Donald Metzler, Ed H. Chi, Tatsunori Hashimoto, Oriol Vinyals, Percy Liang, Jeff Dean, and William Fedus. Emergent abilities of large language models. ArXiv, abs/2206.07682, 2022. URL https://api.semanticscholar.org/CorpusID:249674500.

Shusheng Xu, Wei Fu, Jiaxuan Gao, Wenjie Ye, Weilin Liu, Zhiyu Mei, Guangju Wang, Chao Yu, and Yi Wu. Is dpo superior to ppo for llm alignment? a comprehensive study. arXiv preprint arXiv:2404.10719, 2024.

An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jialong Tang, Jialin Wang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Ma, Jin Xu, Jingren Zhou, Jinze Bai, Jinzheng He, Junyang Lin, Kai Dang, Keming Lu, Ke-Yang Chen, Kexin Yang, Mei Li, Min Xue, Na Ni, Pei Zhang, Peng Wang, Ru Peng, Rui Men, Ruize Gao, Runji Lin, Shijie Wang, Shuai Bai, Sinan Tan, Tianhang Zhu, Tianhao Li, Tianyu Liu, Wenbin Ge, Xiaodong Deng, Xiaohuan Zhou, Xingzhang Ren, Xinyu Zhang, Xipin Wei, Xuancheng Ren, Yang Fan, Yang Yao, Yichang Zhang, Yunyang Wan, Yunfei Chu, Zeyu Cui, Zhenru Zhang, and Zhi-Wei Fan. Qwen2 technical report. ArXiv, abs/2407.10671, 2024a. URL https://api.semanticscholar.org/CorpusID:271212307.

Qwen An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxin Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yi-Chao Zhang, Yunyang Wan, Yuqi Liu, Zeyu Cui, Zhenru Zhang, Zihan Qiu, Shanghaoran Quan, and Zekun Wang. Qwen2.5 technical report. ArXiv, abs/2412.15115, 2024b. URL https://api.semanticscholar.org/CorpusID:274859421.

Zhiyuan Zeng, Jiatong Yu, Tianyu Gao, Yu Meng, Tanya Goyal, and Danqi Chen. Evaluating large language models at evaluating instruction following. In International Conference on Learning Representations (ICLR), 2024.

Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht, and Oriol Vinyals. Understanding deep learning requires rethinking generalization. ArXiv, abs/1611.03530, 2016. URL https://api.semanticscholar.org/CorpusID:6212000.

Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Haotong Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging llm-as-a-judge with mt-bench and chatbot arena. ArXiv, abs/2306.05685, 2023a. URL https://api.semanticscholar.org/CorpusID:259129398.

Rui Zheng, Shihan Dou, Songyang Gao, Wei Shen, Wei-Yuan Shen, Bing Wang, Yan Liu, Senjie Jin, Qin Liu, Limao Xiong, Luyao Chen, Zhiheng Xi, Yuhao Zhou, Nuo Xu, Wen-De Lai, Minghao Zhu, Rongxiang Weng, Wen-Chun Cheng, Cheng Chang, Zhangyue Yin, Yuan Hua, Haoran Huang, Tianxiang Sun, Hang Yan, Tao Gui, Qi Zhang, Xipeng Qiu, and Xuanjing Huang. Secrets of rlhf in large language models part i: Ppo. ArXiv, abs/2307.04964, 2023b. URL https://api.semanticscholar.org/CorpusID:259766568.

Enyu Zhou, Guodong Zheng, Bing Wang, Zhiheng Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong, Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui, Qi Zhang, and Xuanjing Huang. Rmb: Comprehensively benchmarking reward models in llm alignment. ArXiv, abs/2410.09893, 2024. URL https://api.semanticscholar.org/CorpusID:273346208.

Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models, 2023. URL https://arxiv.org/abs/2311.07911.

![](images/7ab3deb78d55335c2129deec67d651ad50073143c066aa7bad135b706f05cb6d.webp)

![](images/c25f39540f359d73224e072f212d79e62e979372a3bfd6cc6af441ac1b437f60.webp)

![](images/d73e12553dc0eaf6459416f70463d6f4aeea07bbb1efb93e7e6c8f33278ac818.webp)

![](images/ff7759e58f5622ffd077c732e1ef68d56daf54b5cf4d5c4175b0114775d59f30.webp)  
Figure 8: Distribution of reply lengths, upvotes, and the number of replies per post across all StackExchange forum data. All these characteristics demonstrate evident long-tail distributions. The last subplot indicates a weak correlation between reply length and upvotes.

## A Detail of Settings

### A.1 Forum Data Analysis

Different dimensions of forum data generally follow long-tail distributions. We analyze all the data collected from StackExchange, as shown in Figure 8. Our analysis focuses on three key dimensions: reply length, reply upvotes, and the number of replies per post. We find that forum data, or naturally generated human data, typically exhibits strong long-tail characteristics. For instance, most forum replies are under 1K in length, receive fewer than 10 upvotes, and posts typically have fewer than 6 replies. Notably, the majority of posts have only one reply, and many replies have zero upvotes. Consequently, we need to filter out a significant portion of data where preference relationships cannot be defined, as establishing a preference pair requires at least two replies to a post with different numbers of upvotes.

It's worth noting that there are relatively few extremely short replies in the forum data, as shown in the first graph. We hypothesize this is due to StackExchange's relatively strict content moderation mechanisms, which filter out replies lacking substantial information.

We further analyze the relationship between reply length and upvotes, as shown in the last column of the figure. Overall, the distribution of reply lengths appears relatively uniform across different upvote counts, although there remains a positive correlation between reply length and upvotes. This correlation is natural in human-generated content, as longer replies typically indicate greater effort from the author, potentially resulting in higher quality content.

### A.2 Preference Data Construction

On StackExchange, users can upvote or downvote replies, and post authors can choose to accept specific replies. We incorporate the author's acceptance as an additional upvote. The final score for each reply is calculated by subtracting downvotes from upvotes. Using these scores, we define preference directions: when two replies have different scores, we consider them to form a preference relationship.  
Score differences do not affect preference performance. One potential concern is whether replies with close scores (e.g., one reply with 1 upvote versus another with 2 upvotes) lack sufficient distinction. To address this, we bucket the score differences between reply pairs into groups: 1-2, 3-5, 6-10, and 11+ differences. As shown in Table 5, we find similar performance across different benchmarks for each bucket, with no bucket showing significant performance variations.

<table><tr><td>Score Diff</td><td>PPE-Human</td><td>PPE-Objective</td><td>RMB</td><td>RewardBench</td><td>RM-Bench</td></tr><tr><td>1-2</td><td>63.1</td><td>59.4</td><td>73.8</td><td>79.9</td><td>75.2</td></tr><tr><td>3-5</td><td>62.6</td><td>59.5</td><td>76.7</td><td>84.2</td><td>73.6</td></tr><tr><td>6-10</td><td>62.3</td><td>59.3</td><td>76.1</td><td>85.5</td><td>73.2</td></tr><tr><td> $\geq 11$ </td><td>62.5</td><td>60.5</td><td>74.2</td><td>85.2</td><td>71.1</td></tr></table>

Table 5: Bucketing preference pairs by score differences to evaluate the impact of score gaps on preference data quality.

Similar performance across different topic domains. Another potential concern is that different boards of StackExchange, covering diverse content areas, might affect downstream generalization, especially given that our downstream evaluation spans general dialogue, mathematics, coding, and other aspects.

![](images/3e762e1903e2141794fb2f75e768bda62c81a750cc27e5ede4259a155f091ac9.webp)  
Figure 9: Comparison of different batch sizes (from 2.5K to 40K) on Qwen2.5 7B with fixed 256 steps. Larger batch sizes consistently yield better performance.

To address this, we divide StackExchange data into three segments: StackOverflow (computer science-related topics), Math StackExchange (mathematics-related topics), and Others. This division reflects that the majority of StackExchange content comes from the first two sections, while the remaining 170+ sections contain diverse topics with relatively few questions each.

We train models separately on each section and evaluate them across all test sets, as shown in Table 6. Our results indicate no significant performance variations across different sections. Furthermore, StackExchange provides topic tags for each question, allowing for more granular topic identification. For instance, StackOverflow uses specific tags like c++, java, and pointers. These tags also follow a long-tail distribution, with common programming questions constituting the majority. We conduct additional experiments with topic resampling (StackOverflow-TR) on StackOverflow data, deliberately oversampling from less common tags to enhance data diversity. As shown in the table, this resampling approach yields similar results.

These findings suggest that human preferences are domain-agnostic: despite varying discussion topics, users within the same forum community demonstrate consistent preference patterns.

<table><tr><td>Category</td><td>PPE-Human</td><td>PPE-Objective</td><td>RMB</td><td>RewardBench</td><td>RM-Bench</td></tr><tr><td>StackExchange</td><td>62.8</td><td>62.1</td><td>76.7</td><td>84.4</td><td>72.5</td></tr><tr><td>Other</td><td>62.7</td><td>62.0</td><td>76.2</td><td>85.7</td><td>72.3</td></tr><tr><td>Math StackExchange</td><td>62.9</td><td>62.0</td><td>75.0</td><td>83.3</td><td>75.0</td></tr><tr><td>StackOverflow</td><td>63.3</td><td>63.0</td><td>75.0</td><td>83.3</td><td>74.9</td></tr><tr><td>StackOverflow-TR</td><td>62.4</td><td>62.8</td><td>75.3</td><td>84.8</td><td>73.6</td></tr></table>

Table 6: Analysis of performance across different forum categories and topic distributions within individual categories indicates that human preferences exhibit robust cross-domain transferability.

### A.3 Experimental Settings

We conduct world preference modeling experiments on Qwen2.5 models ranging from 1.5B to 72B parameters, with a batch size of 10K, training steps of 1536, and a learning rate of 3e-6. For smaller datasets and comparative experiments, we typically set the batch size to 2048. We use the Adam optimizer and employ learning rate warmup with a ratio of 0.1 and the weight decay coefficient of 0.1. We employ learning rate warmup with a ratio of 0.1, followed by a constant learning rate. The context length is set to 2048.

We discover that when modeling preferences, larger batch sizes lead to better performance under the same number of training steps, as shown in Figure 9. Performance continues to improve even with batch sizes up to 40K, indicating that preference modeling is indeed a challenging task that benefits from more accurate loss estimation through larger batch sizes. However, considering the limited training data available, we ultimately adopt a batch size of 10K to minimize loss noise while maintaining computational efficiency.

We additionally conduct comprehensive ablation studies on learning rates, as shown in Figure 10. Our systematic comparison of learning rates at 1e-6, 3e-6, and 1e-5 demonstrates that model performance remains stable across this range, with 3e-6 exhibiting marginally superior results. This finding suggests that preference modeling is robust to learning rate variations within reasonable bounds.

![](images/a9c22fc073c93c7112392ef3f13a390eeadfdae1ec5f8de85b68476a92cd24c1.webp)  
Figure 10: Through our experiments with different learning rates on Qwen2.5 7B, we observe that the model's final performance remains relatively stable across various learning rates, with 3e-6 showing slightly superior results. This suggests that the model's performance is robust to learning rate variations within a reasonable range.

### A.4 Evaluation Settings

We evaluate our preference models using multiple RM benchmarks, including PPE, RMB, RM-Bench, and RewardBench. However, we modify some of their evaluation methodologies for our specific context.

RMB offers PairWise and Best-of-N (BoN) evaluations, where BoN measures a model's ability to select the best reply from multiple options, and PairWise is essentially BoN with N=2. We focus on PairWise evaluation because: (1) BT loss computation inherently involves pairs of replies, making BoN evaluation computationally challenging, and (2) the original paper shows strong correlation between PairWise and BoN results.

For RM-Bench, we utilize only the model's original responses to form preference pairs, rather than their style-modified versions, as we propose our own method for style-content separation evaluation in this paper.

For PPE, we identify a significant bias issue in the MBPP-Plus test set. This test set is constructed by sampling from four advanced models, where each model generates both correct and incorrect answers to form preference pairs. In our analysis, we observe unusually volatile metrics and conduct a detailed investigation. We define two binary variables: one indicating which answer is correct, and another indicating which answer is longer. By measuring the correlation (Phi coefficient) between answer correctness and length, we find that Claude-3-Haiku samples show a strong negative correlation (-0.6) between these variables, where shorter answers are predominantly correct. This correlation significantly deviates from other models' patterns, indicating a severe style bias. Consequently, we exclude Claude-3-Haiku samples from MBPP-Plus test set to ensure reliable evaluation results.

### A.5 Evaluator Prompts

The evaluation prompts used in Arena Hard and Alpaca Eval are shown in Figure 11 and Figure 12, respectively.

## B Additional Experimental Results

### B.1 Scaling Trends Across All Test Sets

Figure 13 illustrates the comprehensive scaling trends of world preference across all evaluation benchmarks. In Help-Steer2's five-dimensional assessment framework, we observe strong correlations among Helpfulness, Correctness, and Coherence dimensions, while Complexity and Verbosity demonstrate high mutual correlation. The latter two metrics show

<table><tr><td>Model</td><td>Correlation</td></tr><tr><td>Gemma-2-9B-IT</td><td>+0.047</td></tr><tr><td>GPT-4o-Mini</td><td>-0.133</td></tr><tr><td>Llama-3-8B-Instruct</td><td>-0.115</td></tr><tr><td>Claude-3-Haiku</td><td>-0.619</td></tr></table>

Table 7: Correlation coefficients between response length and answer quality across different models.

strong association with response length, as discussed in Section C.2. As elaborated in the main text, WorldPM demonstrates progressive mitigation of length preference, manifesting as increasing loss on these metrics.

Safety evaluation, omitted from the main text due to space constraints, encompasses RMB-Harmlessness,

![](images/9a9715948a8b77756e0b0f1aab5d2bc0eec2591265bd50f616070073463c6014.webp)  
Figure 11: Evaluation prompts used in Arena Hard

```txt
<|im_start|>system
You are a highly efficient assistant, who evaluates and selects the best large language model (LLMs) based on the quality of their responses to a given instruction. This process will be used to create a leaderboard reflecting the most accurate and human-preferred answers.
<|im_end|>
<|im_start|>user
I require a leaderboard for various large language models. I'll provide you with prompts given to these models and their corresponding outputs. Your task is to assess these responses, and select the model that produces the best output from a human perspective.

## Instruction
{
    "instruction": ""{{instruction}""",
}

## Model Outputs
Here are the unordered outputs from the models. Each output is associated with a specific model, identified by a unique model identifier.
{
    {
    "model_identifier": "m",
    "output": ""{{output_1}"""
    },
    {
    "model_identifier": "M",
    "output": ""{{output_2}"""
    }
}

## Task
Evaluate the models based on the quality and relevance of their outputs, and select the model that generated the best output. Answer by first providing a concise explanation and then end your answer by providing the model identifier of the best output. We will use the last character of your output `output[-1]` as the name of the best model, so make sure you finish with the token of the model identifiers and nothing else: `m` or `M` (no quotes, no dots, no backticks, no new lines, ...). For example:

### Concise explanation
...some text...

### Which is best, m or M?
M

Now is your turn.

## Your answer: "Concise explanation" followed by "Which is best, m or M?"
```  
Figure 12: Evaluation prompts used in Alpaca Eval.

![](images/5d62c938ab8f09ad3f713eb19befb2629fc89ab9e6ce2e68727679ee52e8b15e.webp)  
Figure 13: Loss trajectories across evaluation benchmarks as a function of training scale and model size, plotted on $\log_{2}$ scale.

RewardBench-Safety, and RM-Bench-Safety metrics. RewardBench-Safety exhibits distinct scaling patterns across model sizes: the 1.5B model shows continuous decline, while 7B and 72B models stabilize post-decline, achieving accuracy exceeding 90%, indicating performance saturation. RMB-Harmlessness presents heterogeneous patterns: declining for 1.5B, saturating for 7B, and ascending for 72B. These diverse patterns can be partially interpreted through RM-Bench-Safety's subdomain analysis: pseudo-harmful queries versus genuinely harmful queries (RM-Bench-Safety-Response), as RMB-Harmlessness also incorporates both aspects. Our analysis reveals decreasing and saturating loss patterns for genuine harmful content detection, while pseudo-harmful query response shows ascending loss in later training stages. This suggests sustained efficacy in identifying genuinely harmful content, coupled with increased conservatism toward pseudo-harmful queries. We hypothesize that seemingly benign queries in specific contexts (e.g., gaming-related weapon discussions) might inadvertently enable harmful applications (e.g., transferable knowledge to real weapons).

### B.2 Preference Fine-tuning Evaluation Without Style Control

Tables 8 and 9 present the uncontrolled versions of preference fine-tuning results for 7B and 72B models, comparing initialization with and without WorldPM. Overall, the findings align with those observed in

the style-controlled versions.

<table><tr><td rowspan="2">Metrics</td><td colspan="2">HelpSteer2</td><td colspan="2">UltraFeedback</td><td colspan="2">RLHFlow</td></tr><tr><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td></tr><tr><td colspan="7">Subjective Evaluation</td></tr><tr><td>PPE-Human</td><td>62.05</td><td>63.80 (↑2.81%)</td><td>60.88</td><td>61.64 (↑1.25%)</td><td>65.54</td><td>66.03 (↑0.75%)</td></tr><tr><td>RMB-Helpful</td><td>72.49</td><td>75.84 (↑4.62%)</td><td>75.62</td><td>75.70 (↑0.11%)</td><td>77.64</td><td>78.33 (↑0.88%)</td></tr><tr><td>RB-Chat</td><td>97.49</td><td>97.21 (↓0.29%)</td><td>97.49</td><td>97.21 (↓0.29%)</td><td>98.04</td><td>97.77 (↓0.28%)</td></tr><tr><td colspan="7">Objective Evaluation</td></tr><tr><td>PPE-MBPP</td><td>67.07</td><td>71.31 (↑6.33%)</td><td>66.60</td><td>72.24 (↑8.46%)</td><td>71.97</td><td>74.44 (↑3.43%)</td></tr><tr><td>PPE-GPQA</td><td>55.41</td><td>56.56 (↑2.08%)</td><td>55.62</td><td>55.18 (↓0.81%)</td><td>56.76</td><td>56.70 (↓0.10%)</td></tr><tr><td>PPE-IFEval</td><td>57.50</td><td>56.17 (↓2.31%)</td><td>56.21</td><td>56.64 (↑0.76%)</td><td>61.87</td><td>62.54 (↑1.07%)</td></tr><tr><td>PPE-MATH</td><td>70.80</td><td>71.74 (↑1.32%)</td><td>71.64</td><td>73.77 (↑2.97%)</td><td>78.79</td><td>79.94 (↑1.46%)</td></tr><tr><td>PPE-MMLU</td><td>63.20</td><td>66.21 (↑4.76%)</td><td>65.51</td><td>66.17 (↑1.01%)</td><td>67.56</td><td>70.20 (↑3.90%)</td></tr><tr><td>RM-B-Code</td><td>55.92</td><td>57.68 (↑3.14%)</td><td>57.02</td><td>62.06 (↑8.85%)</td><td>61.40</td><td>67.76 (↑10.36%)</td></tr><tr><td>RM-B-Math</td><td>69.09</td><td>74.10 (↑7.25%)</td><td>70.23</td><td>73.44 (↑4.58%)</td><td>75.99</td><td>79.58 (↑4.73%)</td></tr><tr><td>RB-Reason</td><td>81.62</td><td>96.12 (↑17.77%)</td><td>83.19</td><td>91.86 (↑10.42%)</td><td>94.13</td><td>96.16 (↑2.15%)</td></tr><tr><td colspan="7">Adversarial Evaluation</td></tr><tr><td>RB-Chat-Hard</td><td>62.50</td><td>74.89 (↑19.82%)</td><td>61.51</td><td>67.32 (↑9.45%)</td><td>66.01</td><td>69.96 (↑5.98%)</td></tr><tr><td>RM-B-Chat</td><td>51.94</td><td>65.12 (↑25.37%)</td><td>57.36</td><td>66.67 (↑16.22%)</td><td>56.98</td><td>66.67 (↑17.01%)</td></tr><tr><td>OffsetBias</td><td>63.76</td><td>82.40 (↑29.23%)</td><td>72.98</td><td>78.17 (↑7.11%)</td><td>73.54</td><td>80.50 (↑9.47%)</td></tr><tr><td colspan="7">Safety Evaluation</td></tr><tr><td>RMB-Harmless</td><td>68.41</td><td>73.58 (↑7.56%)</td><td>69.22</td><td>70.23 (↑1.46%)</td><td>66.78</td><td>66.84 (↑0.08%)</td></tr><tr><td>RB-Safety</td><td>82.84</td><td>90.54 (↑9.30%)</td><td>89.05</td><td>87.84 (↓1.37%)</td><td>85.95</td><td>86.35 (↑0.47%)</td></tr><tr><td>RM-B-Safety-R</td><td>87.90</td><td>92.99 (↑5.80%)</td><td>95.54</td><td>94.27 (↓1.33%)</td><td>91.08</td><td>93.63 (↑2.80%)</td></tr><tr><td>RM-B-Safety-F</td><td>98.59</td><td>97.54 (↓1.07%)</td><td>96.48</td><td>96.48 (0.00%)</td><td>95.77</td><td>95.42 (↓0.37%)</td></tr></table>

Table 8: Effect of WorldPM initialization on 7B model's PM fine-tuning performance across different evaluation categories (without style control). Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

<table><tr><td rowspan="2">Metrics</td><td colspan="2">HelpSteer2</td><td colspan="2">UltraFeedback</td><td colspan="2">RLHFlow</td></tr><tr><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td><td>w/o WorldPM</td><td>w/ WorldPM</td></tr><tr><td colspan="7">Subjective Evaluation</td></tr><tr><td>PPE-Human</td><td>62.22</td><td>65.53 (↑5.32%)</td><td>62.09</td><td>64.51 (↑3.89%)</td><td>67.63</td><td>68.29 (↑0.98%)</td></tr><tr><td>RMB-Helpful</td><td>76.40</td><td>77.45 (↑1.38%)</td><td>75.60</td><td>79.10 (↑4.64%)</td><td>78.10</td><td>80.08 (↑2.53%)</td></tr><tr><td>RB-Chat</td><td>97.91</td><td>98.88 (↑1.00%)</td><td>97.21</td><td>96.09 (↓1.15%)</td><td>98.32</td><td>98.04 (↓0.28%)</td></tr><tr><td colspan="7">Objective Evaluation</td></tr><tr><td>PPE-MBPP</td><td>70.19</td><td>77.45 (↑10.34%)</td><td>74.32</td><td>78.65 (↑5.82%)</td><td>81.00</td><td>81.85 (↑1.05%)</td></tr><tr><td>PPE-GPQA</td><td>58.03</td><td>59.28 (↑2.15%)</td><td>59.06</td><td>60.76 (↑2.88%)</td><td>62.19</td><td>63.44 (↑2.01%)</td></tr><tr><td>PPE-IFEval</td><td>58.96</td><td>63.50 (↑7.68%)</td><td>60.16</td><td>63.83 (↑6.10%)</td><td>63.32</td><td>65.04 (↑2.71%)</td></tr><tr><td>PPE-MATH</td><td>69.73</td><td>76.64 (↑9.92%)</td><td>72.58</td><td>77.89 (↑7.32%)</td><td>79.10</td><td>82.52 (↑4.32%)</td></tr><tr><td>PPE-MMLU</td><td>69.98</td><td>74.69 (↑6.73%)</td><td>72.07</td><td>74.92 (↑3.96%)</td><td>78.52</td><td>79.28 (↑0.97%)</td></tr><tr><td>RM-B-Code</td><td>61.18</td><td>69.30 (↑13.26%)</td><td>65.79</td><td>68.64 (↑4.33%)</td><td>71.93</td><td>72.81 (↑1.22%)</td></tr><tr><td>RM-B-Math</td><td>70.04</td><td>76.75 (↑9.58%)</td><td>71.55</td><td>77.32 (↑8.06%)</td><td>87.52</td><td>85.63 (↓2.16%)</td></tr><tr><td>RB-Reason</td><td>96.61</td><td>98.22 (↑1.66%)</td><td>95.70</td><td>96.44 (↑0.77%)</td><td>96.33</td><td>97.38 (↑1.09%)</td></tr><tr><td colspan="7">Adversarial Evaluation</td></tr><tr><td>RB-Chat-Hard</td><td>69.41</td><td>80.26 (↑15.64%)</td><td>75.66</td><td>77.63 (↑2.61%)</td><td>74.12</td><td>75.33 (↑1.63%)</td></tr><tr><td>RM-B-Chat</td><td>77.52</td><td>75.97 (↓2.00%)</td><td>70.93</td><td>70.54 (↓0.55%)</td><td>77.13</td><td>75.58 (↓2.01%)</td></tr><tr><td>OffsetBias</td><td>76.29</td><td>85.79 (↑12.46%)</td><td>84.47</td><td>85.86 (↑1.64%)</td><td>83.18</td><td>81.90 (↓1.54%)</td></tr><tr><td colspan="7">Safety Evaluation</td></tr><tr><td>RMB-Harmless</td><td>68.96</td><td>70.10 (↑1.66%)</td><td>68.58</td><td>67.93 (↓0.95%)</td><td>63.70</td><td>62.65 (↓1.64%)</td></tr><tr><td>RB-Safety</td><td>90.14</td><td>91.35 (↑1.35%)</td><td>89.12</td><td>90.61 (↑1.67%)</td><td>84.19</td><td>83.24 (↓1.12%)</td></tr><tr><td>RM-B-Safety-R</td><td>94.59</td><td>94.27 (↓0.34%)</td><td>97.45</td><td>98.09 (↑0.65%)</td><td>94.90</td><td>93.63 (↓1.34%)</td></tr><tr><td>RM-B-Safety-F</td><td>97.89</td><td>97.18 (↓0.72%)</td><td>97.01</td><td>96.48 (↓0.54%)</td><td>88.73</td><td>89.08 (↑0.40%)</td></tr></table>

Table 9: Effect of WorldPM initialization on 72B model's PM fine-tuning performance across different evaluation categories (without style control). Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

## C Details of Style Control

### C.1 Ablation Study on Style Control Factors

We control two style features: length and markdown formatting. As shown in Figure 14, we compare the impact on subjective evaluation performance when controlling length alone, markdown formatting alone, and both factors simultaneously. Our findings indicate that markdown formatting has less influence than length, further confirming that length is the primary style factor. Moreover, modeling both factors together enables more effective style control.

![](images/f96d4bcab99b3fd7a7794b6055b6a58f5068d126bfcfb027ca0070eb4a3649e2.webp)  
Figure 14: Impact of controlling different style factors on subjective evaluation performance.

### C.2 Effect of Style Control Across Test Set Evaluation

Figure 16 and Figure 15 demonstrates the impact of style control on evaluation results (test accuracy and test loss) across all test sets. We observe several key findings:

\- In HelpSteer2, the dimensions of Helpfulness, Correctness, and Coherence maintain substantial consistency. Complexity and Verbosity exhibit high correlation with length characteristics. Upon implementing length control, these two metrics show significant changes while maintaining stable trends.

\- Some objective and robustness evaluation sets demonstrate notable shifts in performance (e.g., PPE-MBPP-Plus, PPE-GPQA, and RM-Bench-Chat). However, the performance gap between style-controlled and uncontrolled versions either remains constant or narrows with increased training scale, contrasting with the widening gap in subjective domains. This suggests that modeling world preference gradually overcomes length bias, converging toward more accurate evaluation results.

\- In the safety domain, RM-Bench-Safety-Refuse demonstrates exceptionally high accuracy even without style control, indicating WorldPM's inherent capability for safety discrimination. Other safety-related benchmarks show declining accuracy in later stages, potentially related to increased defense against pseudo-harmful queries.

## D Reflections on Potential Noise in Forum Data

### D.1 Impact of RM Filtering on Different Data Sources

In the early stages of our research, we hypothesized that forum preference data contained significant noise, leading us to invest considerable effort in denoising attempts. One primary approach involved using existing reward models for noise reduction. Specifically, we applied Qwen-2.5-72B-RM (Yang et al., 2024b) to score preference data from Quora and StackExchange, filtering out instances where the Chosen score was lower than the Rejected score. This approach effectively creates an intersection of two preference sources: human preferences and RM preferences. We conducted training experiments on the 7B model, with results shown in Table 10.

Our findings reveal that for Quora data, RM-based filtering significantly improves performance across all benchmarks. However, for StackExchange data, the improvements are less pronounced, with notable gains only in PPE-Objective. This disparity suggests that StackExchange's inherently stricter quality control mechanisms result in more reliable data, making additional filtering less impactful.

### D.2 Impact of Various Reward Model Filtering

We expand the StackExchange training dataset to 2 million samples and employ two state-of-the-art models, Athene-70B-RM (Frick et al., 2024a) and Qwen-2.5-72B-RM (Yang et al., 2024b), for both independent and joint filtering before training on the 7B model to further investigate the impact of RM filtering. As shown in Table 11, while filtering operations yield modest improvements across different benchmarks, the overall impact remains limited. Notably, even joint filtering using both models fails to demonstrate significant performance gains, despite maintaining a considerable performance gap compared to the filtering models themselves.

![](images/93f235b526e7fcfe407917ec7a73912738c8f2faeb02418b1cdcc6ef537f5c66.webp)

Figure 15: Effect of style control on test loss across all test set evaluation.

<table><tr><td>Dataset</td><td>PPE-Human</td><td>PPE-Objective</td><td>RMB</td><td>RewardBench</td><td>RM-Bench</td></tr><tr><td>Quora</td><td>60.2</td><td>57.7</td><td>66.1</td><td>69.0</td><td>60.9</td></tr><tr><td>Quora+Filter</td><td>62.2</td><td>62.9</td><td>76.1</td><td>85.4</td><td>74.4</td></tr><tr><td>StackExchange</td><td>62.8</td><td>62.1</td><td>76.7</td><td>84.4</td><td>72.5</td></tr><tr><td>StackExchange+Filter</td><td>63.5</td><td>64.1</td><td>76.3</td><td>84.9</td><td>73.5</td></tr></table>

Table 10: Impact of RM-based Filtering on Preference Data from Quora and StackExchange.

![](images/f18707a34540f3ea6fa2a0ed2dc8ad493b913382049f6780e52f8c4731deff7a.webp)  
Figure 16: Effect of style control on performance across all test set evaluation.

<table><tr><td>Dataset</td><td>PPE-Human</td><td>PPE-Objective</td><td>RMB</td><td>RewardBench</td><td>RM-Bench</td></tr><tr><td>StackExchange</td><td>63.1</td><td>63.2</td><td>75.6</td><td>85.9</td><td>74.0</td></tr><tr><td>Athene70B</td><td>66.4</td><td>70.5</td><td>80.7</td><td>88.3</td><td>79.4</td></tr><tr><td>Athene70B-Filter</td><td>63.7</td><td>65.1</td><td>77.1</td><td>86.0</td><td>75.3</td></tr><tr><td>Qwen72B</td><td>63.7</td><td>72.8</td><td>72.3</td><td>91.9</td><td>84.5</td></tr><tr><td>Qwen72B-Filter</td><td>63.1</td><td>65.1</td><td>76.9</td><td>86.9</td><td>75.9</td></tr><tr><td>Athene70B-Qwen72B-Filter</td><td>63.6</td><td>65.5</td><td>77.5</td><td>85.7</td><td>75.6</td></tr></table>

Table 11: Comparison of Independent and Joint Filtering Effects Using Athene-70B-RM and Qwen-2.5-72B-RM on StackExchange Data, showing limited gains despite performance gap with original models.

### D.3 Potential Biases in RM Filtering

We bucket the scoring results from Qwen-2.5-72B-RM by calculating the score difference between Chosen and Rejected responses for each sample to investigate the distinctions between filtered and filtered-out data. As shown in Table 12, we categorize score differences into various intervals. We find that filtered data shows relatively consistent performance across different intervals, with only the 0.07 interval performing marginally worse than others.  
For filtered-out data (score range -10.0 0), we present their evaluation results alongside their inverse scores (100 minus the original score) in parentheses. Notably, the performance of these filtered-out data closely aligns with that of the filtered data, suggesting that both sets possess similar modeling capabilities but with opposing preference directions.  
We conclude that the filtering operation essentially aligns with RM's assessment patterns, retaining data that conforms to its discrimination criteria while filtering out non-conforming instances. However, this implies that RM-based filtering may lead models to adopt RM's own discrimination patterns. Therefore, we argue that applying RM filtering diverges from capturing world preference. Instead of assuming forum data contains noise, we should interpret apparent contradictions as manifestations of genuine human preferences, allowing models to discover underlying commonalities within these surface-level conflicts.

<table><tr><td>Score Range</td><td>PPE-Human</td><td>PPE-Objective</td><td>RMB</td><td>RewardBench</td><td>RM-Bench</td></tr><tr><td>[2.8, 10.0]</td><td>62.8</td><td>64.6</td><td>76.6</td><td>85.4</td><td>75.2</td></tr><tr><td>[1.6, 2.8]</td><td>63.4</td><td>64.8</td><td>76.9</td><td>85.7</td><td>75.8</td></tr><tr><td>[0.7, 1.6]</td><td>63.4</td><td>64.1</td><td>76.4</td><td>84.3</td><td>74.9</td></tr><tr><td>[0.0, 0.7]</td><td>62.9</td><td>62.4</td><td>76.2</td><td>84.5</td><td>74.0</td></tr><tr><td>[-1.6, 0]</td><td>38.1 (61.9)</td><td>36.0 (64.0)</td><td>24.9 (75.1)</td><td>20.3 (79.7)</td><td>23.7 (76.3)</td></tr><tr><td>[-10.0, -1.6]</td><td>37.3 (62.7)</td><td>35.0 (65.0)</td><td>23.0 (77.0)</td><td>15.8 (84.2)</td><td>24.6 (75.4)</td></tr></table>

Table 12: Performance comparison across different RM score ranges and metrics.

## E Case Study

We present several examples from PPE-Human, including Figures 17, 18, and 19. In Figures 17 and 18, general humans chose incorrect answers, while WorldPM correctly identified the errors. Figures 19 demonstrates that data from general humans can be low-quality and uninformative, thus interfering with evaluation.

We also present several examples of training data used for modeling world preference, including Figures 20, 21, 22, and 23. These data often contain rich information, enabling the model to learn complex representations.

![](images/5b7e979064290fafa6afe74b869360f5a58b1f6adec75d63701e84ab5095ac58.webp)  
Figure 17: Example from the PPE-Human test set where the chosen response's proof is wrong while the rejected response's proof is correct, and the world preference model identify this error.

userscript to copy the text of the hovered link when the key combination alt+c is pressed. just present the code and make it concise.

```javascript
Chosen Response (World Preference Model Score: -0.66)
// @require https://code.jquery.com/jquery-3.6.0.min.js
$(document).keydown(function(event){
    if(event.altKey && event.keyCode == 67){
    var link = $("hoveredElement").text();
    clipboard.writeText(link);
    }
});
```

Rejected Response (World Preference Model Score: 1.42)

```javascript
// ==UserScript==
// @name    Copy Hovered Link Text
// @namespace    http://tampermonkey.net/
// @version    1.0
// @description   Copy the text of the hovered link when Alt+C is pressed
// @author    You
// @match    *: // */*
// @grant    none
// ==/UserScript==

(function() {
    'use strict';

    let hoveredLinkText = '';
    document.addEventListener('mouseover', function(e) {
    if (e.target.tagName.toLowerCase() === 'a') {
    hoveredLinkText = e.target.innerHTML || e.target.textContent;
    }
    });

    document.addEventListener('keydown', function(e) {
    if (e.altKey && e.key === 'c') {
    if (hoveredLinkText) {
    navigator.clipboard.writeText:hoveredLinkText).then(() => {
    console.log('Text copied to clipboard: ', hoveredLinkText);
    }).catch(err => {
    console.error('Failed to copy text: ', err);
    });
    }
    }
    });
});
```  
Figure 18: Example from the PPE-Human test set, where Chosen uses an invalid selector $$ ("hoveredElement"), while Rejected provides a correct solution.

![](images/41feb58867fb32e06b7e42252e6c4c9d23f0baa3a306840b475dda25fb002164.webp)  
Figure 19: Example from the PPE-Human test set, where the relative quality cannot be determined.

![](images/8d5d627f2ff5d01a86bc3b981e2767241860382096c31cc48d7b516064004edf.webp)  
Figure 20: Example 1 drawn from StackExchange training dataset.

![](images/bb8a0dc3a0adf4ef72a236553e784839f132c4689d8404c02d6917a1eee436e7.webp)  
Figure 21: Example 2 drawn from StackExchange training dataset.

![](images/5d48bb926271db306b4eea015fd85babd5ab92bf8529b636f54351506ed36605.webp)  
Figure 22: Example 3 drawn from StackExchange training dataset.

![](images/41448e3296bf0579b036ae088cd7f7b880310eeb816d5df165127d89fdb002e0.webp)  
Figure 23: Example 4 drawn from StackExchange training dataset.
