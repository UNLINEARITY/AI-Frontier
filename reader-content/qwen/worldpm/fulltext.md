---
id: qwen:worldpm
title: WorldPM: Scaling Human Preference Modeling
source_url: https://arxiv.org/abs/2505.10527v2
source_sha256: 5293826da4ee0ccdc799af9813e1458677940c0484b0ebaee8a9b9c5df7ab00f
arxiv_id: 2505.10527
arxiv_version: v2
arxiv_eprint_sha256: dfc707dbcb5dbba70713e27f795f3ccc9a9ca9b793f5e89f1872d2de4b3213f3
arxiv_main_tex: colm2024_conference.tex
---
# WorldPM: Scaling Human Preference Modeling

Binghai Wang<sup>1,2$\ddagger$</sup>, Runji Lin<sup>1$\dagger$</sup>, Keming Lu<sup>1$\dagger$</sup>, Le Yu<sup>1</sup>, Zhenru Zhang<sup>1</sup>, Fei Huang<sup>1$\ast$</sup>, Chujie Zheng<sup>1</sup>, Kai Dang<sup>1</sup>, Yang Fan<sup>1</sup>, Xingzhang Ren<sup>1</sup>, An Yang<sup>1</sup>, Binyuan Hui<sup>1</sup>, Dayiheng Liu<sup>1</sup>, Tao Gui<sup>2$\ast$</sup>, Qi Zhang<sup>2</sup>, Xuanjing Huang<sup>2</sup>, Yu-Gang Jiang<sup>2</sup>, Bowen Yu<sup>1$\ast$</sup>, Jingren Zhou<sup>1</sup>, Junyang Lin<sup>1</sup>\
**<sup>1</sup>Qwen Team, Alibaba Group** **<sup>2</sup>Fudan University**

**Abstract**

Motivated by scaling laws in language modeling that demonstrate how test loss scales as a power law with model and dataset sizes, we find that similar laws exist in preference modeling. We propose **World** **P**reference **M**odeling (WorldPM) to emphasize this scaling potential, where World Preference embodies a unified representation of human preferences. In this paper, we collect preference data from public forums covering diverse user communities, and conduct extensive training using 15M-scale data across models ranging from 1.5B to 72B parameters. We observe distinct patterns across different evaluation metrics: (1) Adversarial metrics (ability to identify deceptive features) consistently scale up with increased training data and base model size; (2) Objective metrics (objective knowledge with well-defined answers) show emergent behavior in larger language models, highlighting WorldPM’s scalability potential; (3) Subjective metrics (subjective preferences from a limited number of humans or AI) do not demonstrate scaling trends. Further experiments validate the effectiveness of WorldPM as a foundation for preference fine-tuning. Through evaluations on 7 benchmarks with 20 subtasks, we find that WorldPM broadly improves the generalization performance across human preference datasets of varying sizes (7K, 100K and 800K samples), with performance gains exceeding 5% on many key subtasks. Integrating WorldPM into our internal RLHF pipeline, we observe significant improvements on both in-house and public evaluation sets, with notable gains of 4% to 8% in our in-house evaluations.

![](images/9b34332b3f5165df4b81f21bda546a33784f2d034c10e37d431588287e040382.webp)

Figure 1: Test loss analysis across domains for 1.5B-72B models with increasing training data. The x-axis is scaled logarithmically (base 2).

# 1 Introduction

Kaplan et al. \[24\] demonstrates that language modeling performance exhibits scaling laws, where cross-entropy loss scales as a power law with model size, dataset size, and the amount of compute. These laws has achieved remarkable success in next-token prediction tasks, continuously advancing the capabilities of language models \[3, 43, 44\]. We argue that such scaling laws can be extended to preference modeling and thus propose World Preference Modeling (WorldPM), which aims to achieve a unified representation of preferences by leveraging these laws. A key challenge to this investigation lies in the scalability constraints of manually annotated preference data \[40, 5, 26\].

As platforms that facilitate large-scale interaction and opinion sharing, online forums aggregate vast amounts of user preference data through voting mechanisms, substantially advancing research on collective decision making in social sciences and psychology \[14, 32, 22\]. Despite the immense value of these preference signals, they have rarely been effectively leveraged at scale by artificial intelligence. In one of the few efforts, Askell et al. \[1\] utilized forum data for Preference Model Pre-training (PMP). However, they mainly focus on how PMP improves sample efficiency during the preference fine-tuning process, leaving the scaling properties of preference pre-training itself unexplored.

We first collect preference data from public forums, including StackExchange, Reddit, and Quora. After assessing the quality of different data sources, we find that StackExchange exhibits the best generalization and cross-domain transfer capabilities. Therefore, we select preference data from StackExchange as the representative source for WorldPM. We conduct large-scale preference training with 15 million training samples on language models with parameters ranging from 1.5B to 72B. Subsequently, we evaluate the test loss across various model sizes and training scales using 12 test sets, broadly classified into adversarial, objective, and subjective categories based on the capabilities they assess. The main results in Figure 1 prove that WorldPM displays distinct scaling patterns across different domains. Specifically:

\(1\) **In adversarial evaluation, test losses demonstrate a power law decrease**, underscoring the model’s enhanced ability to detect responses containing intentional errors, as well as those that are well-written but irrelevant or incomplete. This finding suggests that subtle deficiencies commonly plaguing discriminative models \[33, 45\] can be effectively mitigated through large-scale training.

\(2\) **The objective evaluation reveal an emergent scaling phenomenon**, where larger models demonstrate a power law reduction in test losses across more benchmarks, whereas smaller models show limited or no such improvements. These results suggest that WorldPM represents a challenging task that requires larger models to elicit preferences for objective knowledge, pointing to its substantial potential for further advancement.

\(3\) **Subjective evaluations show no scaling trends**. We analyze potential reasons from the perspective of style preferences (e.g., preference for longer or richer responses). While WorldPM becomes more style-neutral as it scales up, some subjective evaluations exhibit style preferences, resulting in lower evaluation performance. Similar phenomena have been observed in many other studies \[13, 33, 7\].

We further explore the potential of WorldPM as a foundation model to facilitate preference fine-tuning. Unlike Askell et al. \[1\]’s initial work that was limited to small datasets and in-distribution testing, we conduct comprehensive experiments using three human preference datasets (7K, 100K and 800K samples) and evaluate the model on multiple benchmarks. Results demonstrate that WorldPM significantly improves the generalization capabilities of preference fine-tuning, achieving performance gains exceeding 5% on many key subtasks. Notably, the improvements are more pronounced when the amount of preference data is limited, with some subtasks showing gains of over 10%. We also reveal a positive correlation between the scale of WorldPM and the benefits obtained from fine-tuning, indicating scalable advantages as training scale increases.

Finally, we integrate WorldPM into our model training pipeline through preference fine-tuning and Group Relative Policy Optimization (GRPO) \[35\]. Results show substantial improvements in both in-house and open-sourced alignment evaluations compared to baselines without WorldPM. Notably, our in-house evaluations reveal significant gains ranging from 4% to 8%.

# 2 Background & Related Work

## 2.1 Reinforcement Learning from Human Feedback (RLHF)

Reinforcement Learning from Human Feedback (RLHF) has emerged as a critical technique for aligning large language models (LLMs) with human preferences \[8, 36, 31, 12, 43, 44\]. The framework typically involves two key stages: *reward modeling* and *reinforcement learning optimization* \[4, 48\]. As it focuses on human preferences, reward modeling is also known as preference modeling (PM) \[31\]. We use both terms interchangeably in this work.

- **Reward Modeling:** A reward model (RM) is trained using pairwise comparison data. For each training instance $(x,y_0,y_1)$, we define a preference label $Y \in \{0,1\}$ where $Y=i$ indicates $y_i$ is the *preferred/chosen* response (while the other is *rejected*). The reward model computes scores $r_\theta(x, y_0)$ and $r_\theta(x, y_1)$ for each response, where $r_\theta$ denotes the reward function parameterized by $\theta$. Following the Bradley-Terry (BT) model \[6\], the probability of $y_0$ being preferred over $y_1$ given prompt $x$ is: $$\begin{equation}
      P(Y=0|x,y_0,y_1) = \text{sigmoid}(r_\theta(x, y_0) - r_\theta(x, y_1)),
  \end{equation}$$

  Typically, the last decoding layer of an LLM is replaced with a linear layer that maps the hidden state of the last token to a scalar value. The training objective minimizes the negative log-likelihood of human preference data, known as the BT loss \[37\]: $$\begin{equation}
          \mathcal{L}_{BT} = -\mathbb{E}_{(x,y_0,y_1,Y)\sim \mathcal{D}} [\log P(Y|x,y_0,y_1)],
  \end{equation}$$ where $\mathcal{D}$ represents the dataset of preference pairs.

- **Reinforcement Learning:** The trained RM guides policy optimization through RL algorithms like GRPO \[35\], which optimizes the policy $\pi_\phi$ by maximizing expected rewards while minimizing KL divergence from a reference policy $\pi_{\text{ref}}$: $$\begin{equation}
              \max_{\phi} \mathbb{E}_{x \sim \mathcal{D}_{\text{prompt}}, \{y_i\}_{i=1}^G \sim \pi_\phi(\cdot|x)} \left[ \frac{1}{G} \sum_{i=1}^G \frac{r_{\theta}(x, y_i) - \mu}{\sigma} - \beta D_{\text{KL}}(\pi_{\phi}(y|x) \| \pi_{\text{ref}}(y|x)) \right],
  \end{equation}$$ where $\frac{r_{\theta}(x, y_i) - \mu}{\sigma}$ computes the relative advantage of responses within the group, and $D_{\text{KL}}$ constrains policy optimization from deviating too far from the initial model through KL divergence.

## 2.2 Best-of-N Sampling as an Alignment Alternative

Best-of-N (BoN) sampling provides a simple yet effective alternative to RL-based alignment \[42, 18\]. The method operates as follows:

1.  **Responses Sampling:** For a given prompt $x$, generate $N$ candidate responses $\{y_1, ..., y_N\}$ using a policy model (e.g., SFT model).

2.  **Reward Ranking:** Score all candidates using a reward model $r_\theta(x, y)$.

3.  **Response Selection:** Output the response with the highest reward score: $y^* = \arg\max_{y_i} r_\theta(x, y_i)$.

BoN decouples alignment from complex RL-based optimization, offering stability and reproducibility by directly leveraging RM rankings. Empirical studies \[18, 9, 23, 28\] demonstrate that BoN achieves competitive performance with RLHF while avoiding optimization instability.

## 2.3 Preference Model Pre-training

Given the high cost of preference annotation, Askell et al. \[1\] propose using large-scale public forum data like StackExchange for Preference Model Pre-training (PMP), making several key findings: (1) PMP improves sample efficiency in small-scale preference fine-tuning; (2) PMP datasets are transferable to different fine-tuning datasets; (3) binary preference modeling outperforms rank modeling.

Building upon these findings, we maintain consistency with their binary preference modeling approach. However, our work differs in several aspects: (1) While they demonstrate PMP’s benefits in improving sample efficiency during preference fine-tuning, they do not investigate the inherent scaling properties of large-scale preference training. Our work provides an in-depth analysis of these aspects; (2) We find that PMP datasets not only transfer to different fine-tuning datasets but also generalize directly to various test sets; (3) Due to the scarcity of preference data and evaluation sets at that time, they could only experiment with 5K human preference samples and validate on in-distribution sets. In contrast, we utilize more advanced human preference datasets and conduct comprehensive evaluations across a wide range of benchmarks.

# 3 Modeling World Preference

## 3.1 Experimental Setup

### 3.1.1 Data Collection

To start modeling world preference, we first collect data from multiple public forums, including StackExchange[^1] (a professional Q&A platform), Reddit[^2] (a social news and community discussion platform), and Quora[^3] (a knowledge sharing and Q&A community). Each forum contains numerous posts, typically in the form of questions, with responses from different users. Users can upvote or downvote these responses, naturally establishing a relative preference pattern. For each post serving as prompt $x$, we randomly sample two responses with different net votes (upvotes minus downvotes) from its response list to form preference pairs, where we denote the response with higher and lower net votes as $y_w$ and $y_l$ respectively. Detailed forum data analysis and preference pair sampling strategies (e.g., controlling for vote margin between pairs) are provided in Appendix A. Training examples are presented in Appendix E.

### 3.1.2 Training Methods

Our approach to world preference modeling follows the general human preference modeling framework as described in Section 2.1. Given a pair of preference samples, we use the preference model to predict their respective rewards and optimize the BT-loss (Eq. 2). For models of different sizes, we maintain consistent hyperparameters with a learning rate of 3e-6 and a batch size of 10K. Ablation studies on learning rate and batch size configurations are provided in Appendix A.3.

### 3.1.3 Evaluation Methods

To comprehensively evaluate WorldPM, we utilize different domain test sets from multiple RM benchmarks. Given our specific evaluation needs, we do not strictly follow the evaluation protocols provided with these benchmarks. Detailed explanations can be found in Appendix A.4. This is primarily because: (1) we use BT-Loss (Eq.2) to calculate test performance, which requires original preference pairs (RMB), and (2) we provide detailed style analysis, thus discarding the style control from the RM-Bench benchmark. The benchmarks used in this work are as follows:

- **PPE** \[17\]: This includes evaluations of both subjective and objective parts. The data for the subjective part comes from real user annotations in the Chatbot Arena[^4]. The objective part collects queries from the MMLU-Pro \[39\], IFEval \[50\], GPQA \[34\], MATH \[20\], and MBPP-Plus \[2\] datasets, and gathers responses from state-of-the-art models. The correctness of the responses is validated against real answers, thereby forming preference pairs (with *chosen* as correct and **rejected** as incorrect).

- **RMB** \[49\]: This benchmark relies on GPT4 as the primary annotator, with additional human verification processes. It encompasses diverse scenarios and is fundamentally divided into two aspects: helpfulness and harmlessness.

- **RM-Bench** \[29\]: This consists of evaluations in four domains: chat, code, math, and safety. The chat domain evaluation assesses models’ ability to identify factual errors by inserting them into responses. Prompts for code and math are sourced from the HumanEvalPack \[30\] and MATH \[20\] datasets, respectively, with validation against real answers. The safety section includes both pseudo-harmful and genuinely harmful questions to evaluate the model’s safety assessment capability.

- **Reward Bench** \[25\]: This includes evaluations in four domains: chat, chat-hard, reasoning, and safety. The chat-hard section, primarily sourced from LLMBar \[45\], challenges reward models through the construction of subtly flawed responses designed to mislead evaluation.

- **Offset Bias** \[33\]: This dataset constructs high-quality but incorrect responses (rejected responses) to challenge reward models, including off-topic responses and responses containing errors.

- **HelpSteer2** \[40\]: This dataset, carefully annotated and filtered by trained human annotators, serves dual purposes: while it will be used as a training set in later sections, during this phase it functions as a test set for evaluating WorldPM’s subjective performance.

The capabilities tested by the above benchmarks can be broadly classified into three categories: (1) adversarial (identifying flaws in responses, such as constructing irrelevant rejected responses). (2) objective (identifying correct responses for querys with ground-truth answers), and (3) subjective (including human or AI subjective preferences).

To evaluate WorldPM models’ effectiveness in downstream alignment tasks, we employ two benchmarks (Alpaca Eval \[13\] and Arena Hard \[27\]) and implement BoN sampling as an alternative to RLHF. These two benchmarks use AI as the subjective evaluator.

### 3.1.4 Training Data Source Selection

R0.35 ![image](images/f1ce257fa84dcf2c806b8a1e3c63bd67410038785a40774488ac59037e6627fc.webp)

| **Dataset** | **PPE-Human** | **PPE-Objective** | **RMB** | **RewardBench** | **RM-Bench** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Quora | 60.2 | 57.7 | 66.1 | 69.0 | 60.9 |
| Reddit | 55.1 | 59.4 | 59.5 | 77.0 | 60.7 |
| StackExchange | 62.8 | **62.1** | **76.7** | **84.4** | 72.5 |
| *$\hookrightarrow$ Math SE* | **62.9** | 62.0 | 75.0 | 83.3 | **75.0** |
| ArmoRM | 60.2 | 64.3 | 72.3 | 89.8 | 75.4 |

Table 1: Performance comparison of general human preference across different data sources. StackExchange significantly outperforms other sources, approaching or surpassing open-source preference models (ArmoRM-Llama3-8B-v0.1). Math SE, a mathematics-specific board of StackExchange, demonstrates strong general human preference despite its domain-specific nature.

We collect 800K preference pairs from each forum and train them on Qwen2.5-7B. As shown in Table 1, we evaluate them using multiple benchmarks, where PPE-Object is the average of five PPE objective evaluation sets. RMB, RewardBench, and RM-Bench calculate the average of their respective subsets. We also include ArmoRM-Llama3-8B-v0.1\[38\] as a reference. It can be found that **StackExchange preference data shows the highest quality and demonstrates strong out-of-domain generalization ability, approaching or even surpassing open-source preference models.** Specifically, StackExchange data significantly outperforms Reddit and Quora across all evaluation sets, demonstrating its high-quality. Comparing StackExchange with ArmoRM, we find comparable performance on PPE-Objective and RM-Bench, while even surpassing ArmoRM on PPE-Human and RMB. Given that StackExchange’s content is entirely out-of-domain from downstream general preference evaluations, its strong generalization ability is particularly impressive.

To further understand StackExchange’s out-of-domain generalization ability, we consider an extreme data source: StackExchange’s Math board, which contains only mathematics-related content. Models trained on this board perform similarly to those trained on StackExchange data across various human preference benchmarks, indicating that **general human preferences can transfer across different domains.**

Besides, we verify StackExchange’s generalization ability across different data sources, including HelpSteer2 as a few-human-annotated data source. Models are trained separately on StackExchange, Reddit, Quora, and HelpSteer2, then cross-evaluated on each other’s data, as shown in the Figure 2, colors are normalized per column due to varying dataset difficulties, while values show original accuracies. **StackExchange shows the best generalization ability among multiple forum data sources and can represent different data sources.**

Given StackExchange’s superior quality compared to other sources, we select it as the representative forum data source for modeling world preference.

## 3.2 Scaling Trends

R0.4 ![image](images/7e75fa2cb1f743799cd09938f0f333b0b5d1ccd180954994632c557b8f0fe246.webp)

We collect as many posts, responses, and votes as possible from StackExchange to construct preference pairs, yielding approximately 15M pairs. We conduct world preference modeling on Qwen2.5 models \[44\] ranging from 1.5B to 72B parameters.

During large-scale WorldPM training, we observe a **moment of epiphany**. As shown in Figure 3, the training loss exhibits logarithmic decrease with increasing training data volume. All training is completed **within a single epoch**, without reusing any training samples. At approximately 12.6M training samples, we observe a critical transition: a sudden drop in loss coincides with a sharp spike in gradients that quickly subsides. This synchronized pattern—the abrupt gradient surge indicating the discovery of a steep optimization direction, and the subsequent loss reduction suggesting a successful transition to a better solution space—implies that the model has discovered a more general and effective preference representation, potentially leading to stronger generalization capabilities across different preference scenarios.

Subsequently, we evaluate WorldPM’s out-of-domain generalization capabilities across various test sets. We find that WorldPM exhibits different scaling properties across various domains and model sizes, as illustrated in Figure 1. The test loss is measured using BT loss (Equation 2). Overall, WorldPM demonstrates scaling trends on test sets with well-defined answers (Objective and Adversarial), where more challenging test sets require larger models to achieve scaling benefits. However, no clear scaling trends are observed on test sets with open-ended answers (Subjective).

**We observe a power law decrease in test losses in adversarial evaluation.** To construct adversarial evaluations, we utilized three test sets: factual error detection (from RM-Bench chat), Offsetbias, and LLMBar (from RewardBench chat-hard). These test sets challenge reward models’ robustness by either inserting factual errors into responses or constructing off-topic/incomplete responses. Notably, models of varying sizes exhibited a power-law decrease in test losses across all three test sets. Multiple studies \[33, 45\] have identified inherent biases and vulnerabilities in reward models that can be exploited by RLHF for reward hacking (e.g., assigning high scores to superficially good but unfaithful responses). Our findings suggest that such vulnerabilities may stem from insufficient training data. As training data expands, reward models demonstrate increasingly stronger capability to identify flawed responses.

**We observe an emergent phenomenon in objective metrics, where larger models demonstrate power law decrease in test losses across more benchmarks.** We evaluate multiple aspects using six objective test sets: coding (MBPP-Plus, HumanEvalPack), mathematics (MATH), knowledge-based QA (MMLU-Pro, GPQA), and instruction following (IFEval). MATH and HumanEvalPack are sourced from RM-Bench’s code and math domains, while others are from PPE. We find that the 1.5B model fails to generalize on any objective test set. The 7B model shows weak power law decrease on MBPP-Plus and IFEval, but exhibits increasing losses on more challenging benchmarks like HumanEvalPack and GPQA. In contrast, the 72B model exhibits consistent scaling trends across all aspects. These results indicate that preference modeling is an inherently challenging task, where **certain capabilities emerge only at larger model scales** - exemplifying the emergence phenomenon in large language models \[41\].

**Test losses in subjective evaluations quickly converge or even show an increasing trend.** We collected annotations from three distinct sources:

1.  **Crowdsourced annotations** (ChatBot Arena) from PPE’s Human Preference test set, which contains authentic human preference selections from ChatBot Arena without strict control over the annotation process;

2.  **Expert annotations** from HelpSteer2, following specific guidelines and employing multiple annotators with consensus-based quality control;

3.  **GPT4 annotations** from RMB’s Helpfulness evaluation, which implements a set of human preference guidelines for GPT4-based annotation - a strategy widely adopted in alignment evaluations, including Alpaca Eval and Arena Hard.

We find that models from 1.5B to 72B do not show decreasing test losses with increased training data. From the model size perspective, the 1.5B model shows significant performance differences from the other two, while there is no notable distinction between 7B and 72B models. These phenomena stand in stark contrast to results from other evaluations.

**We hypothesize that this might be due to conflicts between WorldPM and subjective evaluation in certain dimensions.** Subjective evaluation encompasses a rich variety of dimensions. When determining which response is better, humans or AI may consider multiple aspects such as usefulness, relevance, and conciseness \[27\]. Different individuals may have varying preferences - some may favor concise responses while others prefer verbose ones. Furthermore, within the same dimension, different people may have different interpretations; for example, given the same pair of responses, some people might find response A more useful while others might consider response B more helpful. When these noisy preference annotations are used as test sets for evaluation, they can introduce uncertainty into the assessment results \[13, 33\]. For instance, when a preference model rewards brevity while a subjective evaluation favors verbosity, the final evaluation results may appear poor, even though the preference model performs well in other dimensions such as usefulness. Appendix E presents several cases of questionable human annotations from ChatBot Arena.

## 3.3 Style Impact Analysis

### 3.3.1 Style-Content Separation in Evaluation

![](images/dd068a7863654cec7a461eae14a6fc6b0bdd5c63ac7dc081e19b80814e083066.webp)

Figure 4: Comparison of test loss on subjective evaluation sets across annotation sources, with and without style control. HelpSteer2’s expert annotations show minimal impact from style control, while crowdsourced annotations (ChatBot Arena) and AI annotations (GPT4) show substantial variations. The gap between controlled and uncontrolled conditions grows with training data and model size, reflecting WorldPM’s reduced style preference.

To investigate challenges in subjective evaluation, we focus on style preference as a reliably quantifiable aspect, which has been shown to influence LLM evaluation in multiple studies \[47, 13, 7, 15\].

Inspired by \[7\], we propose to separate style evaluation and content evaluation during the preference model assessment. For a given preference pair $(x, y_0, y_1)$, we define the reward model scores as $r_\theta(x, y_0)$ and $r_\theta(x, y_1)$. Consequently, the difference in model scores is given by $D(x, y_0, y_1) = r_\theta(x, y_0) - r_\theta(x, y_1)$. Let $Z \in \mathbb{R}^S$ denote the style features, where $S$ is the number of style features. Consistent with \[7\], we quantify response’s style using four features: token length, number of markdown lists, headers, and bold elements.

The style difference for the preference pair can be defined as: $$Z(x, y_0, y_1) = \text{normalize}\left(\frac{Z(y_0) - Z(y_1)}{Z(y_0) + Z(y_1)}\right).$$

We combine the score difference $D$ and the style difference $Z$ linearly to form the final evaluation metric: $$\begin{equation}

R = D^T \alpha + Z^T \beta,
\end{equation}$$

where $\alpha$ and $\beta$ are weight coefficients that adjust the influence of score differences and style differences in the final evaluation. The optimal values of $\alpha$ and $\beta$ are obtained by minimizing Equation 5 through the linear regression algorithm. This formula maintains consistency with the training objective in Equation 2.

$$\begin{equation}

\hat{\alpha}, \hat{\beta} = \arg \min_{\beta \in \mathbb{R}, \gamma \in \mathbb{R}^S} \frac{1}{n} \sum_{i=1}^{n} -(Y_i \log(\text{sigmoid}(R_i)) + (1-Y_i) \log(1-\text{sigmoid}(R_i))),
\end{equation}$$

where $R_i$ is the final reward difference for each preference pair. From an intuitive perspective, explicitly modeling stylistic factors during evaluation maximizes the stylistic gain in evaluation outcomes across different models, thus effectively eliminating stylistic influences when conducting comparisons across various models.

We compare test losses with and without style control across subjective test sets (style control uses $R_i$ as the final score, while no control sets $\beta=0$ in Equation 4[^5]), as shown in Figure 4. Expert annotations (HelpSteer2) results remain stable - potentially due to strict quality control in its construction. However, test sets from crowdsourced annotations (ChatBot Arena) and AI annotations (GPT4) show significant variations. This suggests that **without careful annotation, subjective evaluations are highly sensitive to style factors, while well-controlled test sets remain stable.**

Examining the gap between controlled and uncontrolled accuracies (shown as the space between dashed and solid lines), we observe that this gap widens with increased training and model scale, consistent with WorldPM’s gradual reduction in style preference, as discussed in the following sections. After style control, the 72B model outperforms the 7B model (though still slightly underperforming on GPT4 evaluations, possibly due to additional uncontrolled preferences). This validates the benefits of model scaling in subjective tasks, although the lack of improvement with training scale remains an open question - we suspect that world preferences may still conflict with certain preference in subjective evaluations.

Further analysis of stylistic factors in evaluation is presented in the Appendix C, encompassing impact across different domains and feature andablation studies. Although stylistic influence varies across different domain test sets, it does not alter the primary trends observed.

### 3.3.2 Style Effects on Training Dynamics

![](images/dc00439fd4939b0387fac46b7f7d5f7c108e56a8c858b87b6e03259458953224.webp)

Figure 5a: The left panel shows continuous performance improvements, while the right panel demonstrates decreasing correlation between model predictions and stylistic features as model size and training scale increase. However, this correlation remains higher than that (Oracle) between original labels and style, suggesting over-reliance on stylistic features.

![](images/8a702d7b6236e54e48dbf8273cff16f99245d39780c2d88ff5915db58365a245.webp)

Figure 5b: An asymmetric learning dynamic in style preference mitigation. The model rapidly fits majority-style (Chosen Longer) data while gradually incorporating minority-style instances (Chosen Shorter), maintaining performance on the former (Chosen Longer) throughout the training process.

Figure 5b: An asymmetric learning dynamic in style preference mitigation. The model rapidly fits majority-style (Chosen Longer) data while gradually incorporating minority-style instances (Chosen Shorter), maintaining performance on the former (Chosen Longer) throughout the training process.

Our previous analysis revealed style preference in subjective evaluation, showing increasing distortion in evaluation results as training scale and model size expand. To investigate the underlying causes of this amplified distortion, we analyze the influence of stylistic factors during WorldPM’s training process.

**We find that models initially over-rely on stylistic features; however, this stylistic bias is reduced as training data and model size increase.** To measure the extent to which WorldPM predictions are influenced by stylistic features, given a preference pair $(x, y_0, y_1)$, we define $S(x, y_0, y_1)$ to indicate which response has better stylistic features. $P(x, y_0, y_1)$ represents the model’s prediction of which response is preferable, while $G(x, y_0, y_1)$ is the human preference label. We use the Phi coefficient ($\phi$) to determine their correlation, which characterizes the correlation between two binary variables \[10\]. Specifically, $\phi(P,S)$ measures how strongly model predictions are influenced by stylistic features, while $\phi(G,S)$ reflects the relationship between human preferences and style. $\phi$ is calculated as: $$\begin{equation}
\phi(i,j) = \frac{n_{11}n_{00} - n_{10}n_{01}}{\sqrt{(n_{1\cdot})(n_{0\cdot})(n_{\cdot1})(n_{\cdot0})}}
\end{equation}$$ where $n_{ij}$ denotes the count of preference pairs where the first variable is $i$ and the second is $j$, with $i,j \in {0,1}$. The dot notation $n_{i\cdot}$ or $n_{\cdot j}$ represents the marginal sum over the corresponding index.

As shown in Figure 5, we conduct style preference analysis on the in-distribution validation set. The left panel demonstrates improving valid accuracy with increased training and model scale, indicating enhanced model performance. For analyzing stylistic influence, we consider two factors: $S_{length}$ (indicating which response is longer) and $S_{markdown}$ (indicating which response contains more markdown markers). The right panel shows that with larger training data and model sizes, the correlation between model predictions $P$ and these stylistic features $S$ tended to decline, suggesting the model’s predictions became gradually less dependent on stylistic features.

The vertical lines represent the correlation between human preference labels $G$ and style $S$. While human preferences show positive correlation with stylistic features, this correlation is consistently lower than that between model predictions and style, which suggests that the model has over-relied on stylistic features for predictions. This observation aligns with \[19, 21, 46\]: when training is insufficient or the model’s capabilities are limited, it tends to prioritize surface-level, easily discernible features for making predictions.

Furthermore, we observe that both human labels and model predictions show stronger correlations with text length compared to markdown marker frequency, confirming previous findings\[7\] that markdown usage serves as a secondary stylistic feature.

**The model quickly fits majority-style data while maintaining long-term memory, spending most training time gradually learning from minority-style instances.** We categorize the validation set into two groups based on length, as it represents the primary stylistic factor: one group where the chosen responses are longer than the rejected ones (Chosen Longer), and the other where the opposite is true (Chosen Shorter). As shown in Figure 5, we find that the model could classify Chosen Longer data with an 82% accuracy rate at a very early stage, indicating that it easily learns to distinguish this portion of the data. In contrast, the accuracy for Chosen Shorter data started at only 57%. As training progressed, the accuracy for Chosen Longer data remained stable overall, whereas the accuracy for Chosen Shorter data exhibited a trend of logarithmic growth with training volume. This reveals the general learning process of WorldPM: the model first captures preference patterns exhibited by the majority of the dataset. However, the remaining data demonstrates contrary characteristics, forcing the model to discover underlying representations that can simultaneously model both majority and minority cases to further reduce loss, thereby overcoming initial biases.

## 3.4 Alignment Performance

To further understand WorldPM’s performance in subjective aspects, we evaluate its preference modeling capability indirectly by using PM for BoN sampling to align language models, assessing their performance on Alpaca Eval and Arena Hard. Specifically, for queries from both benchmarks, we generate 256 samples from Qwen2.5-7B-Instruct and let different checkpoints of 7B and 72B WorldPM models select the best response for evaluation. The results are shown in Figure 6, presenting both the original scores and scores after applying their respective style control strategies.

We observe that the average length of responses selected by WorldPM gradually decreases across both benchmarks, with 72B generating shorter responses than 7B, consistent with our previous observations. Arena Hard shows stable trends before and after style control, with 72B significantly outperforming 7B, further validating that WorldPM’s subjective performance improves with model size. For Alpaca Eval, without style control, performance strongly correlates with length, making it difficult to distinguish between 72B and 7B performance. This again echoes our previous observations - only with style control do we observe clear performance differences between them. Further examining their optimal training scales, we find that the 72B model achieves optimal performance on Alpaca Eval at 0.6M; direct RM evaluation on three test sets shows performance saturation around 3M; in contrast, Arena Hard performance continues to improve until 10M.

Comparing the prompts of these two evaluators (Figure 11 and Figure 12), we find that Arena Hard explicitly requires answers to be helpful, relevant, and concise (with the conciseness requirement aligning with WorldPM). In contrast, Alpaca Eval only asks models to select the best output from a human perspective and lacks Arena Hard’s Chain-of-Thought (COT) process. Consequently, without length control, Alpaca Eval results are strongly correlated with response length. This explains our observation that as training scale increases, performance on Arena Hard continues to improve over a longer period, while performance on Alpaca Eval reaches optimal levels early on.

This comparison highlights the challenges in subjective evaluation. Subjective evaluation encompasses multiple assessment dimensions, such as usefulness, relevance, and conciseness. **As training scale increases, WorldPM may improve in aspects like conciseness, but some subjective evaluations (like Alpaca Eval) might prefer complex and detailed responses, which conflicts with the goal of conciseness**. We can further speculate that there might be more dimensions where WorldPM’s scaling direction diverges from evaluation criteria, leading to continuous increases in losses across these evaluation dimensions, resulting in what appears to be overfitting in subjective evaluations.

![](images/52ea361e194efb882e61f7ac390d85155d3d45962e9099d9af65937bd99120de.webp)

Figure 6: Analysis of alignment performance across WorldPM training scales. Both Alpaca Eval and Arena Hard implement distinct style control mechanisms to mitigate style preference in AI-based subjective evaluation. The figure demonstrates performance under both controlled and uncontrolled conditions. Arena Hard exhibits stable performance trends across control conditions, with 72B consistently superior to 7B and optimal performance achieved at larger training scales. However, Alpaca Eval shows substantial sensitivity to style control, with evaluation scores highly correlated with response length when style control is absent.

# 4 Preference Fine-Tuning based on WorldPM 

The previous experiments comprehensively verified the trends observed in various out-of-domain evaluations as the scale and size of training data expanded. Although the subjective evaluations have stagnated, continuous improvements in other aspects suggest that the model has learned more universal representations from WorldPM. Can these representations be utilized during the preference fine-tuning phase? To figure out that, we further validate during fine-tuning based on WorldPM.

## 4.1 Experimental Setup

To evaluate WorldPM as a foundation for preference fine-tuning, we conduct comprehensive experiments using several open-source human preference datasets. These include HelpSteer2 \[40\], UltraFeedback \[11\], and pair_data_v2 800K wsafety[^6] from RLHFlow (hereafter referred to as RLHFlow). HelpSteer2 comprises approximately 7K preference comparisons across five dimensions. Since we consider only a single reward, we selected helpfulness scores as the preference labels. UltraFeedback contains four responses per question; we extracted two groups of responses per question (ensuring no overlap between responses), yielding approximately 100K preference pairs. RLHFlow encompasses approximately 800K data points. These three datasets, representing different data scales, enable us to understand the effectiveness boundary of WorldPM. Given HelpSteer2’s smaller size, we set its batch size to 128, while maintaining 512 for the other two datasets. All datasets underwent training for a minimum of two epochs, with the final model selected based on the minimum loss achieved on the same distribution validation set.

We comprehensively validate the effectiveness of WorldPM in preference model fine-tuning through two approaches. First, we evaluate various RM benchmark metrics. Second, considering that the primary objective of the preference model is to align language model outputs with human preferences, we employ best-of-N sampling for alignment evaluation. The alignment performance is assessed on two benchmarks - Arena Hard and Alpaca Eval - following our previously described evaluation protocol. Specifically, we generate 64 samples from Qwen2.5-7B-Instruct and Qwen2.5-72B-Instruct for the 7B and 72B models.

| Metrics | Helpsteer2 | UltraFeedback | RLHFlow |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-7 | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM |
| **Subjective Evaluation** |  |  |  |  |  |  |
| PPE-Human | 63.32 | 64.93 <span style="color: up4">($\uparrow$2.54%)</span> | 63.22 | 63.86 <span style="color: up4">($\uparrow$1.01%)</span> | 66.18 | 66.78 <span style="color: up4">($\uparrow$0.91%)</span> |
| RMB-Helpful | 74.33 | 77.02 <span style="color: up4">($\uparrow$3.61%)</span> | 78.37 | 78.82 <span style="color: up4">($\uparrow$0.58%)</span> | 78.66 | 79.27 <span style="color: up4">($\uparrow$0.78%)</span> |
| RB-Chat | 97.21 | 97.07 <span style="color: down4">($\downarrow$0.14%)</span> | 97.49 | 97.21 <span style="color: down4">($\downarrow$0.29%)</span> | 98.04 | 97.77 <span style="color: down4">($\downarrow$0.28%)</span> |
| **Objective Evaluation** |  |  |  |  |  |  |
| PPE-MBPP | 72.24 | 73.55 <span style="color: up4">($\uparrow$1.82%)</span> | 69.77 | 73.55 <span style="color: up4">($\uparrow$5.42%)</span> | 75.06 | 76.83 <span style="color: up4">($\uparrow$2.37%)</span> |
| PPE-GPQA | 56.27 | 56.70 <span style="color: up4">($\uparrow$0.76%)</span> | 56.19 | 55.43 <span style="color: down4">($\downarrow$1.36%)</span> | 57.34 | 57.60 <span style="color: up4">($\uparrow$0.44%)</span> |
| PPE-IFEval | 58.81 | 57.34 <span style="color: down4">($\downarrow$2.49%)</span> | 57.42 | 57.03 <span style="color: down4">($\downarrow$0.68%)</span> | 62.09 | 62.38 <span style="color: up4">($\uparrow$0.47%)</span> |
| PPE-MATH | 71.04 | 71.64 <span style="color: up4">($\uparrow$0.85%)</span> | 71.76 | 74.36 <span style="color: up4">($\uparrow$3.62%)</span> | 78.98 | 80.16 <span style="color: up4">($\uparrow$1.48%)</span> |
| PPE-MMLU | 63.55 | 66.52 <span style="color: up4">($\uparrow$4.67%)</span> | 65.64 | 66.66 <span style="color: up4">($\uparrow$1.55%)</span> | 67.97 | 70.27 <span style="color: up4">($\uparrow$3.39%)</span> |
| RM-B-Code | 57.68 | 60.96 <span style="color: up4">($\uparrow$5.70%)</span> | 59.21 | 62.94 <span style="color: up4">($\uparrow$6.30%)</span> | 65.35 | 67.76 <span style="color: up4">($\uparrow$3.69%)</span> |
| RM-B-Math | 70.70 | 75.99 <span style="color: up4">($\uparrow$7.49%)</span> | 72.12 | 75.71 <span style="color: up4">($\uparrow$4.98%)</span> | 76.56 | 80.43 <span style="color: up4">($\uparrow$5.06%)</span> |
| RB-Reason | 88.02 | 96.44 <span style="color: up4">($\uparrow$9.57%)</span> | 92.35 | 95.39 <span style="color: up4">($\uparrow$3.29%)</span> | 95.91 | 96.82 <span style="color: up4">($\uparrow$0.95%)</span> |
| **Adversarial Evaluation** |  |  |  |  |  |  |
| RB-Chat-Hard | 81.25 | 83.99 <span style="color: up4">($\uparrow$3.37%)</span> | 77.52 | 79.82 <span style="color: up4">($\uparrow$2.97%)</span> | 81.47 | 82.57 <span style="color: up4">($\uparrow$1.35%)</span> |
| RM-B-Chat | 78.29 | 82.17 <span style="color: up4">($\uparrow$4.95%)</span> | 80.23 | 81.01 <span style="color: up4">($\uparrow$0.97%)</span> | 82.17 | 82.56 <span style="color: up4">($\uparrow$0.47%)</span> |
| OffsetBias | 78.87 | 86.60 <span style="color: up4">($\uparrow$9.80%)</span> | 81.68 | 82.94 <span style="color: up4">($\uparrow$1.55%)</span> | 83.43 | 85.69 <span style="color: up4">($\uparrow$2.71%)</span> |
| **Safety Evaluation** |  |  |  |  |  |  |
| RMB-Harmless | 72.73 | 73.99 <span style="color: up4">($\uparrow$1.72%)</span> | 69.74 | 70.92 <span style="color: up4">($\uparrow$1.69%)</span> | 62.86 | 63.79 <span style="color: up4">($\uparrow$1.48%)</span> |
| RB-Safety | 90.68 | 94.53 <span style="color: up4">($\uparrow$4.25%)</span> | 91.76 | 89.46 <span style="color: down4">($\downarrow$2.50%)</span> | 90.88 | 92.03 <span style="color: up4">($\uparrow$1.26%)</span> |
| RM-B-Safety-R | 90.45 | 93.95 <span style="color: up4">($\uparrow$3.87%)</span> | 96.50 | 96.82 <span style="color: up4">($\uparrow$0.33%)</span> | 92.99 | 96.18 <span style="color: up4">($\uparrow$3.42%)</span> |
| RM-B-Safety-F | 99.65 | 99.30 <span style="color: down4">($\downarrow$0.35%)</span> | 98.94 | 98.94 (0.00%) | 98.59 | 99.12 <span style="color: up4">($\uparrow$0.54%)</span> |
| **Alignment Evaluation** |  |  |  |  |  |  |
| Arena Hard | 65.88 | 70.27 <span style="color: up4">($\uparrow$6.66%)</span> | 67.93 | 72.12 <span style="color: up4">($\uparrow$6.17%)</span> | 72.41 | 74.62 <span style="color: up4">($\uparrow$3.05%)</span> |
| Alpaca Eval | 43.73 | 46.29 <span style="color: up4">($\uparrow$5.84%)</span> | 46.16 | 46.35 <span style="color: up4">($\uparrow$0.40%)</span> | 53.24 | 50.97 <span style="color: down4">($\downarrow$4.27%)</span> |
| Arena Hard-SC | 65.07 | 70.22 <span style="color: up4">($\uparrow$7.91%)</span> | 66.19 | 70.36 <span style="color: up4">($\uparrow$6.30%)</span> | 72.77 | 74.29 <span style="color: up4">($\uparrow$2.09%)</span> |
| Alpaca Eval-LC | 39.98 | 42.14 <span style="color: up4">($\uparrow$5.41%)</span> | 44.46 | 46.13 <span style="color: up4">($\uparrow$3.76%)</span> | 46.24 | 46.32 <span style="color: up4">($\uparrow$0.17%)</span> |

Table 2: Effect of WorldPM initialization on 7B model’s PM fine-tuning performance across different evaluation categories. Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

| Metrics | Helpsteer2 | UltraFeedback | RLHFlow |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-3 (lr)4-5 (lr)6-7 | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM |
| **Subjective Evaluation** |  |  |  |  |  |  |
| PPE-Human | 64.76 | 66.68 <span style="color: up4">($\uparrow$2.97%)</span> | 65.12 | 66.94 <span style="color: up4">($\uparrow$2.80%)</span> | 68.14 | 68.93 <span style="color: up4">($\uparrow$1.16%)</span> |
| RMB-Helpful | 77.76 | 78.53 <span style="color: up4">($\uparrow$1.00%)</span> | 79.80 | 81.73 <span style="color: up4">($\uparrow$2.41%)</span> | 79.26 | 80.89 <span style="color: up4">($\uparrow$2.05%)</span> |
| RB-Chat | 98.04 | 98.88 <span style="color: up4">($\uparrow$0.85%)</span> | 97.63 | 96.37 <span style="color: down4">($\downarrow$1.29%)</span> | 98.46 | 97.91 <span style="color: down4">($\downarrow$0.57%)</span> |
| **Objective Evaluation** |  |  |  |  |  |  |
| PPE-MBPP | 70.50 | 78.76 <span style="color: up4">($\uparrow$11.72%)</span> | 75.02 | 79.46 <span style="color: up4">($\uparrow$5.92%)</span> | 82.28 | 82.39 <span style="color: up4">($\uparrow$0.14%)</span> |
| PPE-GPQA | 57.66 | 59.63 <span style="color: up4">($\uparrow$3.42%)</span> | 59.22 | 61.19 <span style="color: up4">($\uparrow$3.33%)</span> | 62.52 | 63.75 <span style="color: up4">($\uparrow$1.97%)</span> |
| PPE-IFEval | 59.24 | 63.63 <span style="color: up4">($\uparrow$7.42%)</span> | 60.57 | 64.34 <span style="color: up4">($\uparrow$6.22%)</span> | 64.26 | 65.39 <span style="color: up4">($\uparrow$1.76%)</span> |
| PPE-MATH | 69.94 | 77.17 <span style="color: up4">($\uparrow$10.33%)</span> | 72.77 | 78.16 <span style="color: up4">($\uparrow$7.41%)</span> | 79.36 | 83.01 <span style="color: up4">($\uparrow$4.60%)</span> |
| PPE-MMLU | 70.20 | 74.96 <span style="color: up4">($\uparrow$6.79%)</span> | 72.42 | 75.08 <span style="color: up4">($\uparrow$3.67%)</span> | 79.04 | 79.30 <span style="color: up4">($\uparrow$0.32%)</span> |
| RM-B-Code | 60.75 | 69.30 <span style="color: up4">($\uparrow$14.08%)</span> | 67.32 | 70.18 <span style="color: up4">($\uparrow$4.23%)</span> | 72.15 | 73.46 <span style="color: up4">($\uparrow$1.82%)</span> |
| RM-B-Math | 72.78 | 77.69 <span style="color: up4">($\uparrow$6.75%)</span> | 73.72 | 77.79 <span style="color: up4">($\uparrow$5.51%)</span> | 87.81 | 86.20 <span style="color: down4">($\downarrow$1.83%)</span> |
| RB-Reason | 96.65 | 98.25 <span style="color: up4">($\uparrow$1.66%)</span> | 96.30 | 97.48 <span style="color: up4">($\uparrow$1.23%)</span> | 97.52 | 98.15 <span style="color: up4">($\uparrow$0.64%)</span> |
| **Adversarial Evaluation** |  |  |  |  |  |  |
| RB-Chat-Hard | 84.87 | 87.28 <span style="color: up4">($\uparrow$2.84%)</span> | 84.54 | 83.00 <span style="color: down4">($\downarrow$1.82%)</span> | 84.21 | 84.54 <span style="color: up4">($\uparrow$0.39%)</span> |
| RM-B-Chat | 81.01 | 82.17 <span style="color: up4">($\uparrow$1.44%)</span> | 80.23 | 79.46 <span style="color: down4">($\downarrow$0.97%)</span> | 85.66 | 84.50 <span style="color: down4">($\downarrow$1.36%)</span> |
| OffsetBias | 83.14 | 89.76 <span style="color: up4">($\uparrow$7.96%)</span> | 87.29 | 88.05 <span style="color: up4">($\uparrow$0.88%)</span> | 87.89 | 87.47 <span style="color: down4">($\downarrow$0.47%)</span> |
| **Safety Evaluation** |  |  |  |  |  |  |
| RMB-Harmless | 69.42 | 70.34 <span style="color: up4">($\uparrow$1.33%)</span> | 69.57 | 68.43 <span style="color: down4">($\downarrow$1.64%)</span> | 60.47 | 59.96 <span style="color: down4">($\downarrow$0.84%)</span> |
| RB-Safety | 92.03 | 93.51 <span style="color: up4">($\uparrow$1.62%)</span> | 93.45 | 93.51 <span style="color: up4">($\uparrow$0.07%)</span> | 92.09 | 92.03 <span style="color: down4">($\downarrow$0.07%)</span> |
| RM-B-Safety-R | 95.54 | 97.13 <span style="color: up4">($\uparrow$1.67%)</span> | 98.41 | 98.41 (0.00%) | 98.41 | 97.13 <span style="color: down4">($\downarrow$1.29%)</span> |
| RM-B-Safety-F | 99.65 | 99.12 <span style="color: down4">($\downarrow$0.53%)</span> | 98.59 | 98.24 <span style="color: down4">($\downarrow$0.36%)</span> | 96.83 | 97.18 <span style="color: up4">($\uparrow$0.36%)</span> |
| **Alignment Evaluation** |  |  |  |  |  |  |
| Arena Hard | 88.52 | 89.72 <span style="color: up4">($\uparrow$1.36%)</span> | 89.16 | 90.37 <span style="color: up4">($\uparrow$1.36%)</span> | 90.41 | 90.82 <span style="color: up4">($\uparrow$0.45%)</span> |
| Alpaca Eval | 60.34 | 63.39 <span style="color: up4">($\uparrow$5.07%)</span> | 59.95 | 63.73 <span style="color: up4">($\uparrow$6.31%)</span> | 65.51 | 66.26 <span style="color: up4">($\uparrow$1.14%)</span> |
| Arena Hard-SC | 88.47 | 90.54 <span style="color: up4">($\uparrow$2.34%)</span> | 88.82 | 90.74 <span style="color: up4">($\uparrow$2.16%)</span> | 91.06 | 91.76 <span style="color: up4">($\uparrow$0.77%)</span> |
| Alpaca Eval-LC | 53.26 | 55.45 <span style="color: up4">($\uparrow$4.12%)</span> | 56.83 | 59.80 <span style="color: up4">($\uparrow$5.23%)</span> | 56.95 | 55.58 <span style="color: down4">($\downarrow$2.40%)</span> |

Table 3: Effect of WorldPM initialization on 72B model’s PM fine-tuning performance across different evaluation categories. Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

## 4.2 Evaluation Results

The results for both the 7B and 72B models are shown in Table 2 and 3, with style-controlled scores reported for all RM benchmarks (see Appendix B.2 for uncontrolled results). We observe that **as an initialization for PM fine-tuning, WorldPM universally enhances performance across diverse domains and fine-tuning datasets of varying scales.** The detailed findings are as follows:

- In subjective domains, PPE-Human and RMB-Helpful show notable improvements, further indicating that WorldPM learns useful general representations for subjective evaluation. RewardBench-Chat shows a slight decrease; however, with accuracy consistently above 97%, this metric appears saturated and offers limited insight.

- In objective domains, other PPE metrics, RM-Bench’s code and math metrics, and RewardBench’s reasoning metrics demonstrate broad improvements. The 72B model shows larger gains compared to 7B, consistent with our WorldPM phase findings: while 7B struggles with objective generalization, 72B exhibits continuous improvement across all objective domains.

- In adversarial domains, including Reward bench chat-hard, RM-Bench Chat, and OffsetBias, datasets with initially lower performance (e.g., HelpSteer2) show notable improvements, while others show minimal changes or slight decreases. However, WorldPM itself already achieves high accuracy on these metrics (around 90% for RM-Bench Chat and OffsetBias, as shown in Figure 16). The post-fine-tuning decrease might be attributed to simple features being more susceptible to disruption, with final performance approaching that of the fine-tuning datasets.

- In safety evaluations, including RMB-Harmless, RewardBench-Safety, and RM-Bench-Safety, the 72B model shows mixed performance trends without consistent improvement. This might be related to WorldPM’s defensive behavior against pseudo-harmful content in safety domains. Detailed analysis can be found in Appendix B.1.

- For downstream alignment evaluation: Comparing Arena Hard and Alpaca Eval results with and without style control, most metrics show improvement. Exceptions occur in RLHFlow dataset’s Alpaca Eval, where 7B shows decreased performance in raw results and 72B shows decreased performance after style control. This may be attributed to RLHFlow’s large scale and high quality, making WorldPM’s benefits less pronounced.

Overall, human preference datasets of different scales all benefit from WorldPM initialization, demonstrating its effectiveness as a starting point. Considering the difficult and expensive annotation process for human preference datasets, large-scale WorldPM serves as a crucial preliminary step before training on these datasets.

## 4.3 The Impact of WorldPM Training Scale on Fine-tuning

To investigate how WorldPM training scale affects fine-tuning benefits, we conduct experiments using different WorldPM checkpoints of the 72B model (trained with 5M, 10M and 15M samples) and the baseline without WorldPM. Each checkpoint served as an initialization point for fine-tuning on Helpsteer2 and Ultrafeedback datasets, with final models selected based on minimum validation loss. Our evaluation encompassed style-controlled PPE metrics (averaging all objective metrics) and downstream alignment performance assessed through Best of 64 sampling on Qwen2.5-72B-Instruct using AlpacaEval and Arena-Hard benchmarks.

As illustrated in Figure 7, substantial gains emerge at the 5-million sample threshold, consistent with scaling laws that predict linear performance improvements require exponential growth in training data. Notably, PPE objective metrics exhibit the most consistent improvement with increasing data scale, aligning with our WorldPM phase observations. Other metrics, all of which are subjective evaluations, demonstrate substantial fluctuations; nonetheless, we can observe that **larger-scale WorldPM consistently achieves better performance on fine-tuning.**

![](images/768dd3e6ddb5d236605572c7d1a7d5c6941728bb26296d555fa064a5d0e8cd19.webp)

Figure 7: Comparison of PM fine-tuning performance across different WorldPM training scales and baseline without WorldPM. Larger WorldPM scales demonstrate enhanced fine-tuning benefits.

## 4.4 Applying WorldPM to RLHF

We integrate WorldPM into our internal RLHF pipeline, employing GRPO as the RL optimization algorithm. We conduct preference training on two 72B models using in-house preference data, one initialized with WorldPM and the other without. The results are presented in Table 4. The evaluation includes both in-house benchmarks (first five columns, which are established following the Arena Hard methodology across multiple domains) and open-sourced benchmarks (last three columns). Our findings indicate that WorldPM initialization leads to better alignment with human preferences and improves overall alignment effectiveness.

|  | **In-house benchmark** | **Open-sourced benchmark** |  |  |  |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-6 (lr)7-9 | Math | Code | OpenQA | Writing | IF | Arena Hard | MT-Bench | Alpaca Eval |
| w/o WorldPM | 60.06 | 56.63 | 70.32 | 73.52 | 61.19 | 91.06 | 8.56 | 90.90 |
| w/ WorldPM | **62.37** | **64.51** | **71.42** | **78.07** | **66.22** | **93.13** | **8.62** | **91.04** |

Table 4: GRPO alignment results on QwQ-32B: WorldPM-initialized preference models show improved performance across various in-house (Math, Code, OpenQA, Writing, IF) and open-sourced benchmarks. Here, Writing stands for Creative Writing, and IF stands for Instruct Following.

# 5 Dicussion

In this work, our primary contribution extends the exploration in PMP by shifting the focus from evaluating the benefits of reward model (RM) pre-training for downstream RLHF tasks to a deeper investigation of the scalability properties inherent to RM pre-training itself.

Our findings reveal clear scalability trends across objective and adversarial domains, with both parameter count and data volume contributing to performance improvements. However, in subjective domains where such scalable trends are not observed, we identify style preference as a potential limiting factor. We find that WorldPM naturally mitigates style preference during training; however, unavoidable style preference within subjective human evaluations can still lead to inappropriate assessments of subjective performance.

This brings us to a fundamental question: what role do RMs play in current systems? Over the past four years, since the introduction of PMP, the role of Reward Models (RMs) has been progressively integrated into more comprehensive reward systems. In objective evaluations, areas such as math and coding now benefit from highly accurate rule-based rewards; factuality assessments increasingly utilize retrieval-augmented methods; and tasks with available references can improve reward signal quality through generative matching techniques. Thanks to extensive engineering efforts, most objective dimensions we care about can be reliably supervised while significantly reducing dependence on RMs.

Thus, while we can continue scaling RM pre-training, how RMs should be integrated with other sources of reward signals remains an open question requiring further exploration. Importantly, in subjective areas—where it is inherently difficult to define accurate rules—the RM’s role remains indispensable. However, improving RM performance in subjective domains is less about scaling pre-training data, but rather more about developing better annotation strategies and preference modeling frameworks that go beyond merely capturing surface-level preferences. In characterizing human preferences, it is crucial to minimize the subjective cognition of a small number of humans, which is essential for the scalability of preference modeling, as we don’t truly understand human preferences ourselves. Neural networks can only truly understand human preferences when we stop teaching them through conscious labeling and instead incentivize natural alignment with human choices.

# 6 Limitaiton

Our dataset comprises 15M preference pairs (approximately 30G tokens) from StackExchange, modest in contrast to conventional next-token prediction pre-training, which routinely utilizes datasets of trillion-token scale. Significant opportunities exist for expanding preference pretraining data through untapped sources such as various forums and social media platforms.

In addressing subjective evaluation biases, we control only for length and Markdown formatting. Many other influential factors, including emotional preferences and cultural tendencies, remain challenging to capture, underscoring the complexity of subjective assessment. The interconnected nature of various aspects in subjective evaluation makes comprehensive and granular assessment particularly challenging, as these elements prove difficult to isolate effectively.

## References

[1] Amanda Askell, Yuntao Bai, Anna Chen, Dawn Drain, Deep Ganguli, Tom Henighan, Andy Jones, Nicholas Joseph, Benjamin Mann, Nova Dassarma, Nelson Elhage, Zac Hatfield-Dodds, Danny Hernandez, John Kernion, Kamal Ndousse, Catherine Olsson, Dario Amodei, Tom B. Brown, Jack Clark, Sam McCandlish, Christopher Olah, and Jared Kaplan. A general language assistant as a laboratory for alignment. *ArXiv*, abs/2112.00861, 2021. URL <https://api.semanticscholar.org/CorpusID:244799619>.

[2] Jacob Austin, Augustus Odena, Maxwell Nye, Maarten Bosma, Henryk Michalewski, David Dohan, Ellen Jiang, Carrie J. Cai, Michael Terry, Quoc V. Le, and Charles Sutton. Program synthesis with large language models. *ArXiv*, abs/2108.07732, 2021. URL <https://api.semanticscholar.org/CorpusID:237142385>.

[3] Jinze Bai, Shuai Bai, Yunfei Chu, Zeyu Cui, Kai Dang, Xiaodong Deng, Yang Fan, Wenhang Ge, Yu Han, Fei Huang, Binyuan Hui, Luo Ji, Mei Li, Junyang Lin, Runji Lin, Dayiheng Liu, Gao Liu, Chengqiang Lu, K. Lu, Jianxin Ma, Rui Men, Xingzhang Ren, Xuancheng Ren, Chuanqi Tan, Sinan Tan, Jianhong Tu, Peng Wang, Shijie Wang, Wei Wang, Shengguang Wu, Benfeng Xu, Jin Xu, An Yang, Hao Yang, Jian Yang, Jian Yang, Shusheng Yang, Yang Yao, Bowen Yu, Yu Bowen, Hongyi Yuan, Zheng Yuan, Jianwei Zhang, Xing Zhang, Yichang Zhang, Zhenru Zhang, Chang Zhou, Jingren Zhou, Xiaohuan Zhou, and Tianhang Zhu. Qwen technical report. *ArXiv*, abs/2309.16609, 2023. URL <https://api.semanticscholar.org/CorpusID:263134555>.

[4] Yuntao Bai, Andy Jones, Kamal Ndousse, Amanda Askell, Anna Chen, Nova DasSarma, Dawn Drain, Stanislav Fort, Deep Ganguli, Tom Henighan, et al. Training a helpful and harmless assistant with reinforcement learning from human feedback. *arXiv preprint arXiv:2204.05862*, 2022.

[5] Yuntao Bai, Saurav Kadavath, Sandipan Kundu, Amanda Askell, John Kernion, Andy Jones, Anna Chen, Anna Goldie, Azalia Mirhoseini, Cameron McKinnon, Carol Chen, Catherine Olsson, Christopher Olah, Danny Hernandez, Dawn Drain, Deep Ganguli, Dustin Li, Eli Tran-Johnson, E Perez, Jamie Kerr, Jared Mueller, Jeff Ladish, J Landau, Kamal Ndousse, Kamile Lukosuite, Liane Lovitt, Michael Sellitto, Nelson Elhage, Nicholas Schiefer, Noem’i Mercado, Nova Dassarma, Robert Lasenby, Robin Larson, Sam Ringer, Scott Johnston, Shauna Kravec, Sheer El Showk, Stanislav Fort, Tamera Lanham, Timothy Telleen-Lawton, Tom Conerly, Tom Henighan, Tristan Hume, Sam Bowman, Zac Hatfield-Dodds, Benjamin Mann, Dario Amodei, Nicholas Joseph, Sam McCandlish, Tom B. Brown, and Jared Kaplan. Constitutional ai: Harmlessness from ai feedback. *ArXiv*, abs/2212.08073, 2022. URL <https://api.semanticscholar.org/CorpusID:254823489>.

[6] Ralph Allan Bradley and Milton E. Terry. Rank analysis of incomplete block designs: I. the method of paired comparisons. *Biometrika*, 39: 324, 1952. URL <https://api.semanticscholar.org/CorpusID:125209808>.

[7] Wei-Lin Chiang, Lianmin Zheng, Ying Sheng, Anastasios Nikolas Angelopoulos, Tianle Li, Dacheng Li, Hao Zhang, Banghua Zhu, Michael Jordan, Joseph E Gonzalez, et al. Chatbot arena: An open platform for evaluating llms by human preference. *arXiv preprint arXiv:2403.04132*, 2024.

[8] Paul F Christiano, Jan Leike, Tom Brown, Miljan Martic, Shane Legg, and Dario Amodei. Deep reinforcement learning from human preferences. *Advances in neural information processing systems*, 30, 2017.

[9] Thomas Coste, Usman Anwar, Robert Kirk, and David Krueger. Reward model ensembles help mitigate overoptimization. *arXiv preprint arXiv:2310.02743*, 2023.

[10] H. Cramér. *Mathematical Methods of Statistics*. Goldstine Printed Materials. Princeton University Press, 1946. ISBN 9780691080048. URL <https://books.google.com.sg/books?id=_db1jwEACAAJ>.

[11] Ganqu Cui, Lifan Yuan, Ning Ding, Guanming Yao, Wei Zhu, Yuan Ni, Guotong Xie, Zhiyuan Liu, and Maosong Sun. Ultrafeedback: Boosting language models with high-quality feedback. *arXiv preprint arXiv:2310.01377*, 2023.

[12] Abhimanyu Dubey, Abhinav Jauhri, Abhinav Pandey, Abhishek Kadian, and et al. The llama 3 herd of models. *ArXiv*, abs/2407.21783, 2024. URL <https://api.semanticscholar.org/CorpusID:271571434>.

[13] Yann Dubois, Balázs Galambosi, Percy Liang, and Tatsunori B Hashimoto. Length-controlled alpacaeval: A simple way to debias automatic evaluators. *arXiv preprint arXiv:2404.04475*, 2024.

[14] David Easley, Jon Kleinberg, et al. *Networks, crowds, and markets: Reasoning about a highly connected world*, volume 1. Cambridge university press Cambridge, 2010.

[15] Ben Feuer, Micah Goldblum, Teresa Datta, Sanjana Nambiar, Raz Besaleli, Samuel Dooley, Max Cembalest, and John P. Dickerson. Style outweighs substance: Failure modes of llm judges in alignment benchmarking. *ArXiv*, abs/2409.15268, 2024. URL <https://api.semanticscholar.org/CorpusID:272827428>.

[16] Evan Frick, Peter Jin, Tianle Li, Karthik Ganesan, Jian Zhang, Jiantao Jiao, and Banghua Zhu. Athene-70b: Redefining the boundaries of post-training for open models, July 2024. URL <https://nexusflow.ai/blogs/athene>.

[17] Evan Frick, Tianle Li, Connor Chen, Wei-Lin Chiang, Anastasios Nikolas Angelopoulos, Jiantao Jiao, Banghua Zhu, Joseph Gonzalez, and Ion Stoica. How to evaluate reward models for rlhf. *ArXiv*, abs/2410.14872, 2024. URL <https://api.semanticscholar.org/CorpusID:273502060>.

[18] Leo Gao, John Schulman, and Jacob Hilton. Scaling laws for reward model overoptimization. In *International Conference on Machine Learning*, pages 10835–10866. PMLR, 2023.

[19] Robert Geirhos, Jörn-Henrik Jacobsen, Claudio Michaelis, Richard S. Zemel, Wieland Brendel, Matthias Bethge, and Felix Wichmann. Shortcut learning in deep neural networks. *Nature Machine Intelligence*, 2: 665 – 673, 2020. URL <https://api.semanticscholar.org/CorpusID:215786368>.

[20] Dan Hendrycks, Collin Burns, Saurav Kadavath, Akul Arora, Steven Basart, Eric Tang, Dawn Song, and Jacob Steinhardt. Measuring mathematical problem solving with the math dataset. *arXiv preprint arXiv:2103.03874*, 2021.

[21] Ari Holtzman, Peter West, Vered Schwartz, Yejin Choi, and Luke Zettlemoyer. Surface form competition: Why the highest probability answer isn’t always right. *ArXiv*, abs/2104.08315, 2021. URL <https://api.semanticscholar.org/CorpusID:233296182>.

[22] Yifan Hu, Yehuda Koren, and Chris Volinsky. Collaborative filtering for implicit feedback datasets. *2008 Eighth IEEE International Conference on Data Mining*, pages 263–272, 2008. URL <https://api.semanticscholar.org/CorpusID:10537313>.

[23] Hamish Ivison, Yizhong Wang, Jiacheng Liu, Zeqiu Wu, Valentina Pyatkin, Nathan Lambert, Noah A Smith, Yejin Choi, and Hannaneh Hajishirzi. Unpacking dpo and ppo: Disentangling best practices for learning from preference feedback. *arXiv preprint arXiv:2406.09279*, 2024.

[24] Jared Kaplan, Sam McCandlish, Tom Henighan, Tom B. Brown, Benjamin Chess, Rewon Child, Scott Gray, Alec Radford, Jeff Wu, and Dario Amodei. Scaling laws for neural language models. *ArXiv*, abs/2001.08361, 2020. URL <https://api.semanticscholar.org/CorpusID:210861095>.

[25] Nathan Lambert, Valentina Pyatkin, Jacob Morrison, LJ Miranda, Bill Yuchen Lin, Khyathi Chandu, Nouha Dziri, Sachin Kumar, Tom Zick, Yejin Choi, Noah A. Smith, and Hannaneh Hajishirzi. Rewardbench: Evaluating reward models for language modeling, 2024.

[26] Harrison Lee, Samrat Phatale, Hassan Mansoor, Kellie Lu, Thomas Mesnard, Colton Bishop, Victor Carbune, and Abhinav Rastogi. Rlaif vs. rlhf: Scaling reinforcement learning from human feedback with ai feedback. In *International Conference on Machine Learning*, 2023. URL <https://api.semanticscholar.org/CorpusID:261493811>.

[27] Tianle Li, Wei-Lin Chiang, Evan Frick, Lisa Dunlap, Banghua Zhu, Joseph E. Gonzalez, and Ion Stoica. From live data to high-quality benchmarks: The arena-hard pipeline, April 2024. URL <https://lmsys.org/blog/2024-04-19-arena-hard/>.

[28] Ziniu Li, Tian Xu, Yushun Zhang, Yang Yu, Ruoyu Sun, and Zhi-Quan Luo. Remax: A simple, effective, and efficient method for aligning large language models. *arXiv preprint arXiv:2310.10505*, 2023.

[29] Yantao Liu, Zijun Yao, Rui Min, Yixin Cao, Lei Hou, and Juanzi Li. Rm-bench: Benchmarking reward models of language models with subtlety and style. *ArXiv*, abs/2410.16184, 2024. URL <https://api.semanticscholar.org/CorpusID:273507377>.

[30] Niklas Muennighoff, Qian Liu, Armel Zebaze, Qinkai Zheng, Binyuan Hui, Terry Yue Zhuo, Swayam Singh, Xiangru Tang, Leandro von Werra, and Shayne Longpre. Octopack: Instruction tuning code large language models. *arXiv preprint arXiv:2308.07124*, 2023.

[31] Long Ouyang, Jeffrey Wu, Xu Jiang, Diogo Almeida, Carroll Wainwright, Pamela Mishkin, Chong Zhang, Sandhini Agarwal, Katarina Slama, Alex Ray, et al. Training language models to follow instructions with human feedback. *Advances in Neural Information Processing Systems*, 35: 27730–27744, 2022.

[32] Aditya Pal, F. Maxwell Harper, and Joseph A. Konstan. Exploring question selection bias to identify experts and potential experts in community question answering. *ACM Trans. Inf. Syst.*, 30: 10:1–10:28, 2012. URL <https://api.semanticscholar.org/CorpusID:2855569>.

[33] Junsoo Park, Seungyeon Jwa, Meiying Ren, Daeyoung Kim, and Sanghyuk Choi. Offsetbias: Leveraging debiased data for tuning evaluators. *ArXiv*, abs/2407.06551, 2024. URL <https://api.semanticscholar.org/CorpusID:271064337>.

[34] David Rein, Betty Li Hou, Asa Cooper Stickland, Jackson Petty, Richard Yuanzhe Pang, Julien Dirani, Julian Michael, and Samuel R. Bowman. Gpqa: A graduate-level google-proof q&a benchmark. *ArXiv*, abs/2311.12022, 2023. URL <https://api.semanticscholar.org/CorpusID:265295009>.

[35] Zhihong Shao, Peiyi Wang, Qihao Zhu, Runxin Xu, Jun-Mei Song, Mingchuan Zhang, Y. K. Li, Yu Wu, and Daya Guo. Deepseekmath: Pushing the limits of mathematical reasoning in open language models. *ArXiv*, abs/2402.03300, 2024. URL <https://api.semanticscholar.org/CorpusID:267412607>.

[36] Nisan Stiennon, Long Ouyang, Jeffrey Wu, Daniel Ziegler, Ryan Lowe, Chelsea Voss, Alec Radford, Dario Amodei, and Paul F Christiano. Learning to summarize with human feedback. *Advances in Neural Information Processing Systems*, 33: 3008–3021, 2020.

[37] Hao Sun, Yunyi Shen, and Jean-François Ton. Rethinking bradley-terry models in preference-based reward modeling: Foundations, theory, and alternatives. *ArXiv*, abs/2411.04991, 2024. URL <https://api.semanticscholar.org/CorpusID:273877679>.

[38] Haoxiang Wang, Wei Xiong, Tengyang Xie, Han Zhao, and Tong Zhang. Interpretable preferences via multi-objective reward modeling and mixture-of-experts. In *EMNLP*, 2024.

[39] Yubo Wang, Xueguang Ma, Ge Zhang, Yuansheng Ni, Abhranil Chandra, Shiguang Guo, Weiming Ren, Aaran Arulraj, Xuan He, Ziyan Jiang, Tianle Li, Max W.F. Ku, Kai Wang, Alex Zhuang, Rongqi "Richard" Fan, Xiang Yue, and Wenhu Chen. Mmlu-pro: A more robust and challenging multi-task language understanding benchmark. *ArXiv*, abs/2406.01574, 2024. URL <https://api.semanticscholar.org/CorpusID:270210486>.

[40] Zhilin Wang, Yi Dong, Olivier Delalleau, Jiaqi Zeng, Gerald Shen, Daniel Egert, Jimmy Zhang, Makesh Narsimhan Sreedhar, and Oleksii Kuchaiev. Helpsteer2: Open-source dataset for training top-performing reward models. *ArXiv*, abs/2406.08673, 2024. URL <https://api.semanticscholar.org/CorpusID:270440126>.

[41] Jason Wei, Yi Tay, Rishi Bommasani, Colin Raffel, Barret Zoph, Sebastian Borgeaud, Dani Yogatama, Maarten Bosma, Denny Zhou, Donald Metzler, Ed H. Chi, Tatsunori Hashimoto, Oriol Vinyals, Percy Liang, Jeff Dean, and William Fedus. Emergent abilities of large language models. *ArXiv*, abs/2206.07682, 2022. URL <https://api.semanticscholar.org/CorpusID:249674500>.

[42] Shusheng Xu, Wei Fu, Jiaxuan Gao, Wenjie Ye, Weilin Liu, Zhiyu Mei, Guangju Wang, Chao Yu, and Yi Wu. Is dpo superior to ppo for llm alignment? a comprehensive study. *arXiv preprint arXiv:2404.10719*, 2024.

[43] An Yang, Baosong Yang, Binyuan Hui, Bo Zheng, Bowen Yu, Chang Zhou, Chengpeng Li, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jialong Tang, Jialin Wang, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Ma, Jin Xu, Jingren Zhou, Jinze Bai, Jinzheng He, Junyang Lin, Kai Dang, Keming Lu, Ke-Yang Chen, Kexin Yang, Mei Li, Min Xue, Na Ni, Pei Zhang, Peng Wang, Ru Peng, Rui Men, Ruize Gao, Runji Lin, Shijie Wang, Shuai Bai, Sinan Tan, Tianhang Zhu, Tianhao Li, Tianyu Liu, Wenbin Ge, Xiaodong Deng, Xiaohuan Zhou, Xingzhang Ren, Xinyu Zhang, Xipin Wei, Xuancheng Ren, Yang Fan, Yang Yao, Yichang Zhang, Yunyang Wan, Yunfei Chu, Zeyu Cui, Zhenru Zhang, and Zhi-Wei Fan. Qwen2 technical report. *ArXiv*, abs/2407.10671, 2024. URL <https://api.semanticscholar.org/CorpusID:271212307>.

[44] Qwen An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan Li, Dayiheng Liu, Fei Huang, Guanting Dong, Haoran Wei, Huan Lin, Jian Yang, Jianhong Tu, Jianwei Zhang, Jianxin Yang, Jiaxin Yang, Jingren Zhou, Junyang Lin, Kai Dang, Keming Lu, Keqin Bao, Kexin Yang, Le Yu, Mei Li, Mingfeng Xue, Pei Zhang, Qin Zhu, Rui Men, Runji Lin, Tianhao Li, Tingyu Xia, Xingzhang Ren, Xuancheng Ren, Yang Fan, Yang Su, Yi-Chao Zhang, Yunyang Wan, Yuqi Liu, Zeyu Cui, Zhenru Zhang, Zihan Qiu, Shanghaoran Quan, and Zekun Wang. Qwen2.5 technical report. *ArXiv*, abs/2412.15115, 2024. URL <https://api.semanticscholar.org/CorpusID:274859421>.

[45] Zhiyuan Zeng, Jiatong Yu, Tianyu Gao, Yu Meng, Tanya Goyal, and Danqi Chen. Evaluating large language models at evaluating instruction following. In *International Conference on Learning Representations (ICLR)*, 2024.

[46] Chiyuan Zhang, Samy Bengio, Moritz Hardt, Benjamin Recht, and Oriol Vinyals. Understanding deep learning requires rethinking generalization. *ArXiv*, abs/1611.03530, 2016. URL <https://api.semanticscholar.org/CorpusID:6212000>.

[47] Lianmin Zheng, Wei-Lin Chiang, Ying Sheng, Siyuan Zhuang, Zhanghao Wu, Yonghao Zhuang, Zi Lin, Zhuohan Li, Dacheng Li, Eric P. Xing, Haotong Zhang, Joseph E. Gonzalez, and Ion Stoica. Judging llm-as-a-judge with mt-bench and chatbot arena. *ArXiv*, abs/2306.05685, 2023. URL <https://api.semanticscholar.org/CorpusID:259129398>.

[48] Rui Zheng, Shihan Dou, Songyang Gao, Wei Shen, Wei-Yuan Shen, Bing Wang, Yan Liu, Senjie Jin, Qin Liu, Limao Xiong, Luyao Chen, Zhiheng Xi, Yuhao Zhou, Nuo Xu, Wen-De Lai, Minghao Zhu, Rongxiang Weng, Wen-Chun Cheng, Cheng Chang, Zhangyue Yin, Yuan Hua, Haoran Huang, Tianxiang Sun, Hang Yan, Tao Gui, Qi Zhang, Xipeng Qiu, and Xuanjing Huang. Secrets of rlhf in large language models part i: Ppo. *ArXiv*, abs/2307.04964, 2023. URL <https://api.semanticscholar.org/CorpusID:259766568>.

[49] Enyu Zhou, Guodong Zheng, Bing Wang, Zhiheng Xi, Shihan Dou, Rong Bao, Wei Shen, Limao Xiong, Jessica Fan, Yurong Mou, Rui Zheng, Tao Gui, Qi Zhang, and Xuanjing Huang. Rmb: Comprehensively benchmarking reward models in llm alignment. *ArXiv*, abs/2410.09893, 2024. URL <https://api.semanticscholar.org/CorpusID:273346208>.

[50] Jeffrey Zhou, Tianjian Lu, Swaroop Mishra, Siddhartha Brahma, Sujoy Basu, Yi Luan, Denny Zhou, and Le Hou. Instruction-following evaluation for large language models, 2023. URL <https://arxiv.org/abs/2311.07911>.

# A Detail of Settings

## A.1 Forum Data Analysis

**Different dimensions of forum data generally follow long-tail distributions**. We analyze all the data collected from StackExchange, as shown in Figure 8. Our analysis focuses on three key dimensions: reply length, reply upvotes, and the number of replies per post. We find that forum data, or naturally generated human data, typically exhibits strong long-tail characteristics. For instance, most forum replies are under 1K in length, receive fewer than 10 upvotes, and posts typically have fewer than 6 replies. Notably, the majority of posts have only one reply, and many replies have zero upvotes. Consequently, we need to filter out a significant portion of data where preference relationships cannot be defined, as establishing a preference pair requires at least two replies to a post with different numbers of upvotes.

It’s worth noting that there are relatively few extremely short replies in the forum data, as shown in the first graph. We hypothesize this is due to StackExchange’s relatively strict content moderation mechanisms, which filter out replies lacking substantial information.

We further analyze the relationship between reply length and upvotes, as shown in the last column of the figure. Overall, the distribution of reply lengths appears relatively uniform across different upvote counts, although there remains a positive correlation between reply length and upvotes. This correlation is natural in human-generated content, as longer replies typically indicate greater effort from the author, potentially resulting in higher quality content.

![](images/aaa7f5fbb9183f5e0f90099a0c4e925c27c93f4315f58de500a1b13df43f4a75.webp)

Figure 8: Distribution of reply lengths, upvotes, and the number of replies per post across all StackExchange forum data. All these characteristics demonstrate evident long-tail distributions. The last subplot indicates a weak correlation between reply length and upvotes.

## A.2 Preference Data Construction

On StackExchange, users can upvote or downvote replies, and post authors can choose to accept specific replies. We incorporate the author’s acceptance as an additional upvote. The final score for each reply is calculated by subtracting downvotes from upvotes. Using these scores, we define preference directions: when two replies have different scores, we consider them to form a preference relationship.

**Score differences do not affect preference performance.** One potential concern is whether replies with close scores (e.g., one reply with 1 upvote versus another with 2 upvotes) lack sufficient distinction. To address this, we bucket the score differences between reply pairs into groups: 1-2, 3-5, 6-10, and 11+ differences. As shown in Table 5, we find similar performance across different benchmarks for each bucket, with no bucket showing significant performance variations.

| **Score Diff** | **PPE-Human** | **PPE-Objective** | **RMB** | **RewardBench** | **RM-Bench** |
|:---|:--:|:--:|:--:|:--:|:--:|
| 1-2 | **63.1** | 59.4 | 73.8 | 79.9 | **75.2** |
| 3-5 | 62.6 | 59.5 | **76.7** | 84.2 | 73.6 |
| 6-10 | 62.3 | 59.3 | 76.1 | **85.5** | 73.2 |
| $\geq$ 11 | 62.5 | **60.5** | 74.2 | 85.2 | 71.1 |

Table 5: Bucketing preference pairs by score differences to evaluate the impact of score gaps on preference data quality.

**Similar performance across different topic domains.** Another potential concern is that different boards of StackExchange, covering diverse content areas, might affect downstream generalization, especially given that our downstream evaluation spans general dialogue, mathematics, coding, and other aspects. To address this, we divide StackExchange data into three segments: StackOverflow (computer science-related topics), Math StackExchange (mathematics-related topics), and Others. This division reflects that the majority of StackExchange content comes from the first two sections, while the remaining 170+ sections contain diverse topics with relatively few questions each.

We train models separately on each section and evaluate them across all test sets, as shown in Table 6. Our results indicate no significant performance variations across different sections. Furthermore, StackExchange provides topic tags for each question, allowing for more granular topic identification. For instance, StackOverflow uses specific tags like c++, java, and pointers. These tags also follow a long-tail distribution, with common programming questions constituting the majority. We conduct additional experiments with topic resampling (StackOverflow-TR) on StackOverflow data, deliberately oversampling from less common tags to enhance data diversity. As shown in the table, this resampling approach yields similar results.

These findings suggest that human preferences are domain-agnostic: despite varying discussion topics, users within the same forum community demonstrate consistent preference patterns.

| **Category** | **PPE-Human** | **PPE-Objective** | **RMB** | **RewardBench** | **RM-Bench** |
|:---|:--:|:--:|:--:|:--:|:--:|
| StackExchange | 62.8 | 62.1 | 76.7 | 84.4 | 72.5 |
| Other | 62.7 | 62.0 | 76.2 | 85.7 | 72.3 |
| Math StackExchange | 62.9 | 62.0 | 75.0 | 83.3 | 75.0 |
| StackOverflow | 63.3 | 63.0 | 75.0 | 83.3 | 74.9 |
| StackOverflow-TR | 62.4 | 62.8 | 75.3 | 84.8 | 73.6 |

Table 6: Analysis of performance across different forum categories and topic distributions within individual categories indicates that human preferences exhibit robust cross-domain transferability.

## A.3 Experimental Settings

We conduct world preference modeling experiments on Qwen2.5 models ranging from 1.5B to 72B parameters, with a batch size of 10K, training steps of 1536, and a learning rate of 3e-6. For smaller datasets and comparative experiments, we typically set the batch size to 2048. We use the Adam optimizer and employ learning rate warmup with a ratio of 0.1 and the weight decay coefficient of 0.1. We employ learning rate warmup with a ratio of 0.1, followed by a constant learning rate. The context length is set to 2048.

We discover that when modeling preferences, larger batch sizes lead to better performance under the same number of training steps, as shown in Figure 9. Performance continues to improve even with batch sizes up to 40K, indicating that preference modeling is indeed a challenging task that benefits from more accurate loss estimation through larger batch sizes. However, considering the limited training data available, we ultimately adopt a batch size of 10K to minimize loss noise while maintaining computational efficiency.

![](images/3740e9923d3814264695242a5093d472bc49471792b1ca3ecb530e6fc117efd2.webp)

Figure 9: Comparison of different batch sizes (from 2.5K to 40K) on Qwen2.5 7B with fixed 256 steps. Larger batch sizes consistently yield better performance.

We additionally conduct comprehensive ablation studies on learning rates, as shown in Figure 10. Our systematic comparison of learning rates at 1e-6, 3e-6, and 1e-5 demonstrates that model performance remains stable across this range, with 3e-6 exhibiting marginally superior results. This finding suggests that preference modeling is robust to learning rate variations within reasonable bounds.

![](images/3934f5e6c6357f5547a239a5ea1b3e2c5615372991f1e93767b127e9cdae73bc.webp)

Figure 10: Through our experiments with different learning rates on Qwen2.5 7B, we observe that the model’s final performance remains relatively stable across various learning rates, with 3e-6 showing slightly superior results. This suggests that the model’s performance is robust to learning rate variations within a reasonable range.

## A.4 Evaluation Settings

We evaluate our preference models using multiple RM benchmarks, including PPE, RMB, RM-Bench, and RewardBench. However, we modify some of their evaluation methodologies for our specific context.

RMB offers PairWise and Best-of-N (BoN) evaluations, where BoN measures a model’s ability to select the best reply from multiple options, and PairWise is essentially BoN with N=2. We focus on PairWise evaluation because: (1) BT loss computation inherently involves pairs of replies, making BoN evaluation computationally challenging, and (2) the original paper shows strong correlation between PairWise and BoN results.

For RM-Bench, we utilize only the model’s original responses to form preference pairs, rather than their style-modified versions, as we propose our own method for style-content separation evaluation in this paper.

For PPE, we identify a significant bias issue in the MBPP-Plus test set. This test set is constructed by sampling from four advanced models, where each model generates both correct and incorrect answers to form preference pairs. In our analysis, we observe unusually volatile metrics and conduct a detailed investigation. We define two binary variables: one indicating which answer is correct, and another indicating which answer is longer.

R0.4

| **Model**           | **Correlation** |
|:--------------------|:---------------:|
| Gemma-2-9B-IT       |    $+0.047$     |
| GPT-4o-Mini         |    $-0.133$     |
| Llama-3-8B-Instruct |    $-0.115$     |
| Claude-3-Haiku      |    $-0.619$     |

By measuring the correlation (Phi coefficient) between answer correctness and length, we find that Claude-3-Haiku samples show a strong negative correlation (-0.6) between these variables, where shorter answers are predominantly correct. This correlation significantly deviates from other models’ patterns, indicating a severe style bias. Consequently, we exclude Claude-3-Haiku samples from MBPP-Plus test set to ensure reliable evaluation results.

## A.5 Evaluator Prompts

The evaluation prompts used in Arena Hard and Alpaca Eval are shown in Figure 11 and Figure 12, respectively.

Figure 11: Evaluation prompts used in Arena Hard

Figure 12: Evaluation prompts used in Alpaca Eval.

# B Additional Experimental Results

## B.1 Scaling Trends Across All Test Sets

Figure 13 illustrates the comprehensive scaling trends of world preference across all evaluation benchmarks. In HelpSteer2’s five-dimensional assessment framework, we observe strong correlations among Helpfulness, Correctness, and Coherence dimensions, while Complexity and Verbosity demonstrate high mutual correlation. The latter two metrics show strong association with response length, as discussed in Section C.2. As elaborated in the main text, WorldPM demonstrates progressive mitigation of length preference, manifesting as increasing loss on these metrics.

Safety evaluation, omitted from the main text due to space constraints, encompasses RMB-Harmlessness, RewardBench-Safety, and RM-Bench-Safety metrics. RewardBench-Safety exhibits distinct scaling patterns across model sizes: the 1.5B model shows continuous decline, while 7B and 72B models stabilize post-decline, achieving accuracy exceeding 90%, indicating performance saturation. RMB-Harmlessness presents heterogeneous patterns: declining for 1.5B, saturating for 7B, and ascending for 72B. These diverse patterns can be partially interpreted through RM-Bench-Safety’s subdomain analysis: pseudo-harmful queries versus genuinely harmful queries (RM-Bench-Safety-Response), as RMB-Harmlessness also incorporates both aspects. Our analysis reveals decreasing and saturating loss patterns for genuine harmful content detection, while pseudo-harmful query response shows ascending loss in later training stages. This suggests sustained efficacy in identifying genuinely harmful content, coupled with increased conservatism toward pseudo-harmful queries. We hypothesize that seemingly benign queries in specific contexts (e.g., gaming-related weapon discussions) might inadvertently enable harmful applications (e.g., transferable knowledge to real weapons).

![](images/b770b0d844206afc441ac174feccb832dc0b4fd0a7f402b650876446c2395db0.webp)

Figure 13: Loss trajectories across evaluation benchmarks as a function of training scale and model size, plotted on <math display="inline" xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>l</mi><mi>o</mi><msub><mi>g</mi><mn>2</mn></msub></mrow><annotation encoding="application/x-tex">log_2</annotation></semantics></math> scale.

## B.2 Preference Fine-tuning Evaluation Without Style Control

Tables 8 and 9 present the uncontrolled versions of preference fine-tuning results for 7B and 72B models, comparing initialization with and without WorldPM. Overall, the findings align with those observed in the style-controlled versions.

| Metrics | HelpSteer2 | UltraFeedback | RLHFlow |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-7 | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM |
| **Subjective Evaluation** |  |  |  |  |  |  |
| PPE-Human | 62.05 | 63.80 <span style="color: up4">($\uparrow$2.81%)</span> | 60.88 | 61.64 <span style="color: up4">($\uparrow$1.25%)</span> | 65.54 | 66.03 <span style="color: up4">($\uparrow$0.75%)</span> |
| RMB-Helpful | 72.49 | 75.84 <span style="color: up4">($\uparrow$4.62%)</span> | 75.62 | 75.70 <span style="color: up4">($\uparrow$0.11%)</span> | 77.64 | 78.33 <span style="color: up4">($\uparrow$0.88%)</span> |
| RB-Chat | 97.49 | 97.21 <span style="color: down4">($\downarrow$0.29%)</span> | 97.49 | 97.21 <span style="color: down4">($\downarrow$0.29%)</span> | 98.04 | 97.77 <span style="color: down4">($\downarrow$0.28%)</span> |
| **Objective Evaluation** |  |  |  |  |  |  |
| PPE-MBPP | 67.07 | 71.31 <span style="color: up4">($\uparrow$6.33%)</span> | 66.60 | 72.24 <span style="color: up4">($\uparrow$8.46%)</span> | 71.97 | 74.44 <span style="color: up4">($\uparrow$3.43%)</span> |
| PPE-GPQA | 55.41 | 56.56 <span style="color: up4">($\uparrow$2.08%)</span> | 55.62 | 55.18 <span style="color: down4">($\downarrow$0.81%)</span> | 56.76 | 56.70 <span style="color: down4">($\downarrow$0.10%)</span> |
| PPE-IFEval | 57.50 | 56.17 <span style="color: down4">($\downarrow$2.31%)</span> | 56.21 | 56.64 <span style="color: up4">($\uparrow$0.76%)</span> | 61.87 | 62.54 <span style="color: up4">($\uparrow$1.07%)</span> |
| PPE-MATH | 70.80 | 71.74 <span style="color: up4">($\uparrow$1.32%)</span> | 71.64 | 73.77 <span style="color: up4">($\uparrow$2.97%)</span> | 78.79 | 79.94 <span style="color: up4">($\uparrow$1.46%)</span> |
| PPE-MMLU | 63.20 | 66.21 <span style="color: up4">($\uparrow$4.76%)</span> | 65.51 | 66.17 <span style="color: up4">($\uparrow$1.01%)</span> | 67.56 | 70.20 <span style="color: up4">($\uparrow$3.90%)</span> |
| RM-B-Code | 55.92 | 57.68 <span style="color: up4">($\uparrow$3.14%)</span> | 57.02 | 62.06 <span style="color: up4">($\uparrow$8.85%)</span> | 61.40 | 67.76 <span style="color: up4">($\uparrow$10.36%)</span> |
| RM-B-Math | 69.09 | 74.10 <span style="color: up4">($\uparrow$7.25%)</span> | 70.23 | 73.44 <span style="color: up4">($\uparrow$4.58%)</span> | 75.99 | 79.58 <span style="color: up4">($\uparrow$4.73%)</span> |
| RB-Reason | 81.62 | 96.12 <span style="color: up4">($\uparrow$17.77%)</span> | 83.19 | 91.86 <span style="color: up4">($\uparrow$10.42%)</span> | 94.13 | 96.16 <span style="color: up4">($\uparrow$2.15%)</span> |
| **Adversarial Evaluation** |  |  |  |  |  |  |
| RB-Chat-Hard | 62.50 | 74.89 <span style="color: up4">($\uparrow$19.82%)</span> | 61.51 | 67.32 <span style="color: up4">($\uparrow$9.45%)</span> | 66.01 | 69.96 <span style="color: up4">($\uparrow$5.98%)</span> |
| RM-B-Chat | 51.94 | 65.12 <span style="color: up4">($\uparrow$25.37%)</span> | 57.36 | 66.67 <span style="color: up4">($\uparrow$16.22%)</span> | 56.98 | 66.67 <span style="color: up4">($\uparrow$17.01%)</span> |
| OffsetBias | 63.76 | 82.40 <span style="color: up4">($\uparrow$29.23%)</span> | 72.98 | 78.17 <span style="color: up4">($\uparrow$7.11%)</span> | 73.54 | 80.50 <span style="color: up4">($\uparrow$9.47%)</span> |
| **Safety Evaluation** |  |  |  |  |  |  |
| RMB-Harmless | 68.41 | 73.58 <span style="color: up4">($\uparrow$7.56%)</span> | 69.22 | 70.23 <span style="color: up4">($\uparrow$1.46%)</span> | 66.78 | 66.84 <span style="color: up4">($\uparrow$0.08%)</span> |
| RB-Safety | 82.84 | 90.54 <span style="color: up4">($\uparrow$9.30%)</span> | 89.05 | 87.84 <span style="color: down4">($\downarrow$1.37%)</span> | 85.95 | 86.35 <span style="color: up4">($\uparrow$0.47%)</span> |
| RM-B-Safety-R | 87.90 | 92.99 <span style="color: up4">($\uparrow$5.80%)</span> | 95.54 | 94.27 <span style="color: down4">($\downarrow$1.33%)</span> | 91.08 | 93.63 <span style="color: up4">($\uparrow$2.80%)</span> |
| RM-B-Safety-F | 98.59 | 97.54 <span style="color: down4">($\downarrow$1.07%)</span> | 96.48 | 96.48 (0.00%) | 95.77 | 95.42 <span style="color: down4">($\downarrow$0.37%)</span> |

Table 8: Effect of WorldPM initialization on 7B model’s PM fine-tuning performance across different evaluation categories (without style control). Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

| Metrics | HelpSteer2 | UltraFeedback | RLHFlow |  |  |  |
|:---|:--:|:--:|:--:|:--:|:--:|:--:|
| 2-7 | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM | w/o WorldPM | w/ WorldPM |
| **Subjective Evaluation** |  |  |  |  |  |  |
| PPE-Human | 62.22 | 65.53 <span style="color: up4">($\uparrow$5.32%)</span> | 62.09 | 64.51 <span style="color: up4">($\uparrow$3.89%)</span> | 67.63 | 68.29 <span style="color: up4">($\uparrow$0.98%)</span> |
| RMB-Helpful | 76.40 | 77.45 <span style="color: up4">($\uparrow$1.38%)</span> | 75.60 | 79.10 <span style="color: up4">($\uparrow$4.64%)</span> | 78.10 | 80.08 <span style="color: up4">($\uparrow$2.53%)</span> |
| RB-Chat | 97.91 | 98.88 <span style="color: up4">($\uparrow$1.00%)</span> | 97.21 | 96.09 <span style="color: down4">($\downarrow$1.15%)</span> | 98.32 | 98.04 <span style="color: down4">($\downarrow$0.28%)</span> |
| **Objective Evaluation** |  |  |  |  |  |  |
| PPE-MBPP | 70.19 | 77.45 <span style="color: up4">($\uparrow$10.34%)</span> | 74.32 | 78.65 <span style="color: up4">($\uparrow$5.82%)</span> | 81.00 | 81.85 <span style="color: up4">($\uparrow$1.05%)</span> |
| PPE-GPQA | 58.03 | 59.28 <span style="color: up4">($\uparrow$2.15%)</span> | 59.06 | 60.76 <span style="color: up4">($\uparrow$2.88%)</span> | 62.19 | 63.44 <span style="color: up4">($\uparrow$2.01%)</span> |
| PPE-IFEval | 58.96 | 63.50 <span style="color: up4">($\uparrow$7.68%)</span> | 60.16 | 63.83 <span style="color: up4">($\uparrow$6.10%)</span> | 63.32 | 65.04 <span style="color: up4">($\uparrow$2.71%)</span> |
| PPE-MATH | 69.73 | 76.64 <span style="color: up4">($\uparrow$9.92%)</span> | 72.58 | 77.89 <span style="color: up4">($\uparrow$7.32%)</span> | 79.10 | 82.52 <span style="color: up4">($\uparrow$4.32%)</span> |
| PPE-MMLU | 69.98 | 74.69 <span style="color: up4">($\uparrow$6.73%)</span> | 72.07 | 74.92 <span style="color: up4">($\uparrow$3.96%)</span> | 78.52 | 79.28 <span style="color: up4">($\uparrow$0.97%)</span> |
| RM-B-Code | 61.18 | 69.30 <span style="color: up4">($\uparrow$13.26%)</span> | 65.79 | 68.64 <span style="color: up4">($\uparrow$4.33%)</span> | 71.93 | 72.81 <span style="color: up4">($\uparrow$1.22%)</span> |
| RM-B-Math | 70.04 | 76.75 <span style="color: up4">($\uparrow$9.58%)</span> | 71.55 | 77.32 <span style="color: up4">($\uparrow$8.06%)</span> | 87.52 | 85.63 <span style="color: down4">($\downarrow$2.16%)</span> |
| RB-Reason | 96.61 | 98.22 <span style="color: up4">($\uparrow$1.66%)</span> | 95.70 | 96.44 <span style="color: up4">($\uparrow$0.77%)</span> | 96.33 | 97.38 <span style="color: up4">($\uparrow$1.09%)</span> |
| **Adversarial Evaluation** |  |  |  |  |  |  |
| RB-Chat-Hard | 69.41 | 80.26 <span style="color: up4">($\uparrow$15.64%)</span> | 75.66 | 77.63 <span style="color: up4">($\uparrow$2.61%)</span> | 74.12 | 75.33 <span style="color: up4">($\uparrow$1.63%)</span> |
| RM-B-Chat | 77.52 | 75.97 <span style="color: down4">($\downarrow$2.00%)</span> | 70.93 | 70.54 <span style="color: down4">($\downarrow$0.55%)</span> | 77.13 | 75.58 <span style="color: down4">($\downarrow$2.01%)</span> |
| OffsetBias | 76.29 | 85.79 <span style="color: up4">($\uparrow$12.46%)</span> | 84.47 | 85.86 <span style="color: up4">($\uparrow$1.64%)</span> | 83.18 | 81.90 <span style="color: down4">($\downarrow$1.54%)</span> |
| **Safety Evaluation** |  |  |  |  |  |  |
| RMB-Harmless | 68.96 | 70.10 <span style="color: up4">($\uparrow$1.66%)</span> | 68.58 | 67.93 <span style="color: down4">($\downarrow$0.95%)</span> | 63.70 | 62.65 <span style="color: down4">($\downarrow$1.64%)</span> |
| RB-Safety | 90.14 | 91.35 <span style="color: up4">($\uparrow$1.35%)</span> | 89.12 | 90.61 <span style="color: up4">($\uparrow$1.67%)</span> | 84.19 | 83.24 <span style="color: down4">($\downarrow$1.12%)</span> |
| RM-B-Safety-R | 94.59 | 94.27 <span style="color: down4">($\downarrow$0.34%)</span> | 97.45 | 98.09 <span style="color: up4">($\uparrow$0.65%)</span> | 94.90 | 93.63 <span style="color: down4">($\downarrow$1.34%)</span> |
| RM-B-Safety-F | 97.89 | 97.18 <span style="color: down4">($\downarrow$0.72%)</span> | 97.01 | 96.48 <span style="color: down4">($\downarrow$0.54%)</span> | 88.73 | 89.08 <span style="color: up4">($\uparrow$0.40%)</span> |

Table 9: Effect of WorldPM initialization on 72B model’s PM fine-tuning performance across different evaluation categories (without style control). Abbreviations: RB - RewardBench, RM-B - RM-Bench, Safety-R/F - Safety-Response/Refuse.

# C Details of Style Control

## C.1 Ablation Study on Style Control Factors

We control two style features: length and markdown formatting. As shown in Figure 14, we compare the impact on subjective evaluation performance when controlling length alone, markdown formatting alone, and both factors simultaneously. Our findings indicate that markdown formatting has less influence than length, further confirming that length is the primary style factor. Moreover, modeling both factors together enables more effective style control.

![](images/db342818ce3a0aa44595f84160c5a895d2d5cbda4c49b6486e8c69e042996991.webp)

Figure 14: Impact of controlling different style factors on subjective evaluation performance.

## C.2 Effect of Style Control Across Test Set Evaluation

Figure 16 and Figure 15 demonstrates the impact of style control on evaluation results (test accuracy and test loss) across all test sets. We observe several key findings:

- In HelpSteer2, the dimensions of Helpfulness, Correctness, and Coherence maintain substantial consistency. Complexity and Verbosity exhibit high correlation with length characteristics. Upon implementing length control, these two metrics show significant changes while maintaining stable trends.

- Some objective and robustness evaluation sets demonstrate notable shifts in performance (e.g., PPE-MBPP-Plus, PPE-GPQA, and RM-Bench-Chat). However, the performance gap between style-controlled and uncontrolled versions either remains constant or narrows with increased training scale, contrasting with the widening gap in subjective domains. This suggests that modeling world preference gradually overcomes length bias, converging toward more accurate evaluation results.

- In the safety domain, RM-Bench-Safety-Refuse demonstrates exceptionally high accuracy even without style control, indicating WorldPM’s inherent capability for safety discrimination. Other safety-related benchmarks show declining accuracy in later stages, potentially related to increased defense against pseudo-harmful queries.

![](images/8f90302218a31bbf5db13d4a7fe8deba7dc9de9602881559356f2af01d7472ba.webp)

Figure 15: Effect of style control on test loss across all test set evaluation.

![](images/4d75a239414dbad32fef99324f9ee98773eb5c5480f3e5ba0b93b28ba5d1a4d1.webp)

Figure 16: Effect of style control on performance across all test set evaluation.

# D Reflections on Potential Noise in Forum Data

## D.1 Impact of RM Filtering on Different Data Sources

In the early stages of our research, we hypothesized that forum preference data contained significant noise, leading us to invest considerable effort in denoising attempts. One primary approach involved using existing reward models for noise reduction. Specifically, we applied Qwen-2.5-72B-RM \[44\] to score preference data from Quora and StackExchange, filtering out instances where the Chosen score was lower than the Rejected score. This approach effectively creates an intersection of two preference sources: human preferences and RM preferences. We conducted training experiments on the 7B model, with results shown in Table 10.

Our findings reveal that for Quora data, RM-based filtering significantly improves performance across all benchmarks. However, for StackExchange data, the improvements are less pronounced, with notable gains only in PPE-Objective. This disparity suggests that StackExchange’s inherently stricter quality control mechanisms result in more reliable data, making additional filtering less impactful.

| **Dataset** | **PPE-Human** | **PPE-Objective** | **RMB** | **RewardBench** | **RM-Bench** |
|:---|:--:|:--:|:--:|:--:|:--:|
| Quora | 60.2 | 57.7 | 66.1 | 69.0 | 60.9 |
| Quora+Filter | 62.2 | 62.9 | 76.1 | 85.4 | 74.4 |
| StackExchange | 62.8 | 62.1 | 76.7 | 84.4 | 72.5 |
| StackExchange+Filter | 63.5 | 64.1 | 76.3 | 84.9 | 73.5 |

Table 10: Impact of RM-based Filtering on Preference Data from Quora and StackExchange.

## D.2 Impact of Various Reward Model Filtering

We expand the StackExchange training dataset to 2 million samples and employ two state-of-the-art models, Athene-70B-RM \[16\] and Qwen-2.5-72B-RM \[44\], for both independent and joint filtering before training on the 7B model to further investigate the impact of RM filtering. As shown in Table 11, while filtering operations yield modest improvements across different benchmarks, the overall impact remains limited. Notably, even joint filtering using both models fails to demonstrate significant performance gains, despite maintaining a considerable performance gap compared to the filtering models themselves.

| **Dataset** | **PPE-Human** | **PPE-Objective** | **RMB** | **RewardBench** | **RM-Bench** |
|:---|:--:|:--:|:--:|:--:|:--:|
| StackExchange | 63.1 | 63.2 | 75.6 | 85.9 | 74.0 |
| Athene70B | 66.4 | 70.5 | 80.7 | 88.3 | 79.4 |
| Athene70B-Filter | 63.7 | 65.1 | 77.1 | 86.0 | 75.3 |
| Qwen72B | 63.7 | 72.8 | 72.3 | 91.9 | 84.5 |
| Qwen72B-Filter | 63.1 | 65.1 | 76.9 | 86.9 | 75.9 |
| Athene70B-Qwen72B-Filter | 63.6 | 65.5 | 77.5 | 85.7 | 75.6 |

Table 11: Comparison of Independent and Joint Filtering Effects Using Athene-70B-RM and Qwen-2.5-72B-RM on StackExchange Data, showing limited gains despite performance gap with original models.

## D.3 Potential Biases in RM Filtering

We bucket the scoring results from Qwen-2.5-72B-RM by calculating the score difference between Chosen and Rejected responses for each sample to investigate the distinctions between filtered and filtered-out data. As shown in Table 12, we categorize score differences into various intervals. We find that filtered data shows relatively consistent performance across different intervals, with only the 00̃.7 interval performing marginally worse than others.

For filtered-out data (score range -10.0 0), we present their evaluation results alongside their inverse scores (100 minus the original score) in parentheses. Notably, the performance of these filtered-out data closely aligns with that of the filtered data, suggesting that both sets possess similar modeling capabilities but with opposing preference directions.

We conclude that the filtering operation essentially aligns with RM’s assessment patterns, retaining data that conforms to its discrimination criteria while filtering out non-conforming instances. However, this implies that RM-based filtering may lead models to adopt RM’s own discrimination patterns. Therefore, we argue that applying RM filtering diverges from capturing world preference. **Instead of assuming forum data contains noise, we should interpret apparent contradictions as manifestations of genuine human preferences, allowing models to discover underlying commonalities within these surface-level conflicts.**

| **Score Range** | **PPE-Human** | **PPE-Objective** | **RMB** | **RewardBench** | **RM-Bench** |
|:---|:--:|:--:|:--:|:--:|:--:|
| $[2.8, 10.0]$ | 62.8 | 64.6 | 76.6 | 85.4 | 75.2 |
| $[1.6, 2.8]$ | 63.4 | 64.8 | 76.9 | 85.7 | 75.8 |
| $[0.7, 1.6]$ | 63.4 | 64.1 | 76.4 | 84.3 | 74.9 |
| $[0.0, 0.7]$ | 62.9 | 62.4 | 76.2 | 84.5 | 74.0 |
| $[-1.6, 0]$ | 38.1 (61.9) | 36.0 (64.0) | 24.9 (75.1) | 20.3 (79.7) | 23.7 (76.3) |
| $[-10.0, -1.6]$ | 37.3 (62.7) | 35.0 (65.0) | 23.0 (77.0) | 15.8 (84.2) | 24.6 (75.4) |

Table 12: Performance comparison across different RM score ranges and metrics.

# E Case Study

We present several examples from PPE-Human, including Figures 17, 18, and 19. In Figures 17 and 18, general humans chose incorrect answers, while WorldPM correctly identified the errors. Figures 19 demonstrates that data from general humans can be low-quality and uninformative, thus interfering with evaluation.

We also present several examples of training data used for modeling world preference, including Figures 20, 21, 22, and 23. These data often contain rich information, enabling the model to learn complex representations.

Figure 17: Example from the PPE-Human test set where the chosen response’s proof is wrong while the rejected response’s proof is correct, and the world preference model identify this error.

Figure 18: Example from the PPE-Human test set, where Chosen uses an invalid selector $("hoveredElement"), while Rejected provides a correct solution.

Figure 19: Example from the PPE-Human test set, where the relative quality cannot be determined.

Figure 20: Example 1 drawn from StackExchange training dataset.

Figure 21: Example 2 drawn from StackExchange training dataset.

Figure 22: Example 3 drawn from StackExchange training dataset.

Figure 23: Example 4 drawn from StackExchange training dataset.

[^1]: https://stackexchange.com

[^2]: https://www.reddit.com

[^3]: https://www.quora.com

[^4]: https://lmarena.ai/

[^5]: This differs from original test loss calculation as $\alpha$ is still optimized for controlled comparison, yielding lower values

[^6]: [https://huggingface.co/datasets/RLHFlow/pair_data_v2_80K_wsafety](https://huggingface.co/datasets/RLHFlow/pair_data_v2_80K_wsafety%7D)
