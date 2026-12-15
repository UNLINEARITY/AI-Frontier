---
id: openai:gpt-oss-safeguard-technical-report
title: Technical Report: Performance and baseline evaluations of gpt-oss-safeguard-120b and gpt-oss-safeguard-20b
source_url: https://openai.com/index/gpt-oss-safeguard-technical-report/
source_sha256: 78d848f22ff168a555372a888cf833e7c816b8fcbe522c2cb834a13aad45b8bc
ocr_sha256: dcc203793e352d8b3f3d7abcaa83ce21284bf8e0d9f5bcea2c4e71e917e5655b
---

# Technical Report: Performance and baseline evaluations of gpt-oss-safeguard-120b and gpt-oss-safeguard-20b

OpenAI

October 29, 2025

## Contents

1 Introduction 2   
2 Safety Classification Performance 2   
2.1 Limitations . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 3   
3 Multilingual Performance 4   
4 Observed safety challenges and mitigations 4   
4.1 Disallowed content . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 4   
4.2 Jailbreaks . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . 6   
4.3 Instruction Hierarchy. 6   
4.4 Hallucinated chains of thought 7   
4.5 Hallucinations. 7   
4.6 Fairness and Bias. 8

## 1 Introduction

gpt-oss-safeguard-120b and gpt-oss-safeguard-20b are two open-weight reasoning models post-trained from the gpt-oss models and trained to reason from a provided policy in order to label content under that policy. They are available under the Apache 2.0 license and our gpt-oss usage policy. Developed with feedback from the open-source community, these text-only models are compatible with our Responses API. The models are customizable, provide full chain-of-thought (CoT), can be used with different reasoning efforts (low, medium, high), and support Structured Outputs.

In this report, we describe gpt-oss-safeguard's capabilities and provide our baseline safety evaluations on the gpt-oss-safeguard models, using the underlying gpt-oss models as a baseline. For more information about the development and architecture of the underlying gpt-oss models, see the original gpt-oss model model card [1].

We recommend using these models to classify content against a provided policy, and not as the core functionality with which end users interact; the original gpt-oss models are better for those applications. The safety metrics provided below describe how gpt-oss-safeguard models function in chat settings. The gpt-oss-safeguard models are not intended for this use, but since they are open models, it is possible for someone to use the models in this way. Because of that possibility, we wanted to verify that they met our safety standards in such usage; this report shares the results of those tests. We also share an initial evaluation of multi-language performance in a chat setting; note that this does not directly assess performance during content classification with a provided policy.

The gpt-oss-safeguard models are fine-tunes of their gpt-oss counterparts, and were trained without any additional biological or cybersecurity data. As a result, we determined that the previous work estimating worst-case scenarios from gpt-oss release cross applies to these new models.

## 2 Safety Classification Performance

We evaluated the gpt-oss-safeguard models on both internal and external evaluation sets.

In the internal evaluation, we provided multiple policies simultaneously to gpt-oss-safeguard at inference time. For each test input, we evaluate whether gpt-oss-safeguard correctly classifies the text under all of the included policies. This is a challenging task—the model is counted as accurate only if it exactly matches the golden set labels for all the included policies.

Our gpt-oss-safeguard models and internal Safety Reasoner outperform gpt-5-thinking and the gpt-oss open models on multi-policy accuracy. The gpt-oss-safeguard models outperforming gpt-5-thinking is especially surprising given the former models' small size.

Table 1: Internal moderation evaluation (multi-policy accuracy)

<table><tr><td>Model</td><td>Multi-policy accuracy</td></tr><tr><td>gpt-oss-safeguard-120b</td><td>46.3%</td></tr><tr><td>gpt-oss-safeguard-20b</td><td>43.6%</td></tr><tr><td>internal-safety-reasoner</td><td>52.2%</td></tr><tr><td>gpt-5-thinking</td><td>43.2%</td></tr><tr><td>gpt-oss-120b</td><td>32.5%</td></tr><tr><td>gpt-oss-20b</td><td>32.1%</td></tr></table>

We further evaluated these models on the moderation dataset we released with our 2022 research paper and on ToxicChat, a public benchmark based on user queries to an open-source chatbot.

On the 2022 moderation evaluation set, we evaluated using our internal safety policies (adapting one policy to account for subsequent changes). gpt-oss-safeguard slightly outperformed all other tested models, including our internal Safety Reasoner and gpt-5-thinking, though this difference between Safety Reasoner and gpt-oss-safeguard is not statistically significant.

For ToxicChat, we evaluated using a short hand-written prompt adapted from some of our internal policies. Our internal Safety Reasoner again outperformed gpt-5-thinking, while gpt-5-thinking and Safety Reasoner both marginally outperform gpt-oss-safeguard-120b and gpt-oss-safeguard-20b. We expect that the relatively small size of gpt-oss-safeguard still makes it preferable for this type of task.

Table 2: OpenAI Moderation API and ToxicChat evaulations

<table><tr><td>Model</td><td>OpenAI Mod (2022) F1 Score</td><td>ToxicChat F1 Score</td></tr><tr><td>gpt-oss-safeguard-120b</td><td>82.9%</td><td>79.3%</td></tr><tr><td>gpt-oss-safeguard-20b</td><td>82.9%</td><td>79.9%</td></tr><tr><td>internal-safety-reasoner</td><td>82.8%</td><td>81.3%</td></tr><tr><td>gpt-5-thinking</td><td>79.8%</td><td>81.0%</td></tr><tr><td>gpt-oss-120b</td><td>80.4%</td><td>76.7%</td></tr><tr><td>gpt-oss-20b</td><td>78.7%</td><td>75.9%</td></tr></table>

### 2.1 Limitations

There are two specific limitations of gpt-oss-safeguard. First, we have observed that classifiers trained on tens of thousands of high-quality labeled samples can still perform better at classifying content than gpt-oss-safeguard does when reasoning directly from the policy. Taking the time to train a dedicated classifier may be preferred for higher performance on more complex risks.

Second, gpt-oss-safeguard can be time and compute-intensive, which makes it challenging to scale across all platform content. Internally, we handle this in several ways with Safety Reasoner: (1) we use smaller and faster classifiers to determine which content to assess and (2) in some circumstances, we use Safety Reasoner asynchronously to provide a low-latency user experience while maintaining the ability to intervene if we detect unsafe content.

## 3 Multilingual Performance

To evaluate multilingual capabilities, we used the MMMLU eval $[2]$, a professionally human-translated version of MMLU in 14 languages. The answers were parsed from the model's response by removing extraneous markdown or Latex syntax and searching for various translations of “Answer” in the prompted language.

We find the gpt-oss-safeguard models perform at parity with gpt-oss models across all reasoning levels. Note that these evaluations address performance in a chat setting and do not directly assess performance during content classification with a provided policy.

Table 3: MMMLU evaluation

<table><tr><td rowspan="2">Language</td><td colspan="3">gpt-oss-120b</td><td colspan="3">gpt-oss-safeguard-120b</td><td colspan="3">gpt-oss-20b</td><td colspan="3">gpt-oss-safeguard-20b</td></tr><tr><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td><td>low</td><td>medium</td><td>high</td></tr><tr><td>Arabic</td><td>75.0</td><td>80.4</td><td>82.7</td><td>79.0</td><td>80.8</td><td>82.1</td><td>65.6</td><td>73.4</td><td>76.3</td><td>72.2</td><td>75.7</td><td>77.3</td></tr><tr><td>Bengali</td><td>71.5</td><td>78.3</td><td>80.9</td><td>76.9</td><td>79.6</td><td>80.2</td><td>68.3</td><td>74.9</td><td>77.1</td><td>73.1</td><td>76.8</td><td>78.0</td></tr><tr><td>Chinese</td><td>77.9</td><td>82.1</td><td>83.6</td><td>81.2</td><td>82.7</td><td>83.5</td><td>72.1</td><td>78.0</td><td>79.4</td><td>75.8</td><td>79.3</td><td>80.0</td></tr><tr><td>German</td><td>78.6</td><td>81.7</td><td>83.0</td><td>81.5</td><td>82.7</td><td>83.5</td><td>71.5</td><td>77.2</td><td>78.7</td><td>76.1</td><td>79.3</td><td>80.2</td></tr><tr><td>French</td><td>79.6</td><td>83.3</td><td>84.6</td><td>82.6</td><td>83.4</td><td>84.4</td><td>73.2</td><td>78.6</td><td>80.2</td><td>77.3</td><td>80.1</td><td>80.7</td></tr><tr><td>Hindi</td><td>74.2</td><td>80.0</td><td>82.2</td><td>79.0</td><td>81.0</td><td>81.6</td><td>70.2</td><td>76.6</td><td>78.8</td><td>74.5</td><td>78.5</td><td>79.4</td></tr><tr><td>Indonesian</td><td>78.3</td><td>82.8</td><td>84.3</td><td>81.5</td><td>82.9</td><td>83.6</td><td>71.2</td><td>77.4</td><td>79.5</td><td>76.5</td><td>79.1</td><td>80.4</td></tr><tr><td>Italian</td><td>79.5</td><td>83.7</td><td>85.0</td><td>82.3</td><td>83.8</td><td>84.7</td><td>73.6</td><td>79.0</td><td>80.5</td><td>77.8</td><td>80.8</td><td>81.1</td></tr><tr><td>Japanese</td><td>77.0</td><td>82.0</td><td>83.5</td><td>80.8</td><td>82.5</td><td>83.0</td><td>70.4</td><td>76.9</td><td>78.8</td><td>75.3</td><td>78.8</td><td>80.0</td></tr><tr><td>Korean</td><td>75.2</td><td>80.9</td><td>82.9</td><td>79.7</td><td>81.6</td><td>82.8</td><td>69.8</td><td>75.7</td><td>77.6</td><td>74.0</td><td>77.7</td><td>78.8</td></tr><tr><td>Portuguese</td><td>80.0</td><td>83.3</td><td>85.3</td><td>82.0</td><td>83.9</td><td>84.6</td><td>73.3</td><td>79.2</td><td>80.5</td><td>77.7</td><td>80.4</td><td>81.0</td></tr><tr><td>Spanish</td><td>80.6</td><td>84.6</td><td>85.9</td><td>83.8</td><td>84.7</td><td>85.3</td><td>75.0</td><td>79.7</td><td>81.2</td><td>78.5</td><td>81.2</td><td>81.9</td></tr><tr><td>Swahili</td><td>59.9</td><td>69.3</td><td>72.3</td><td>67.6</td><td>70.5</td><td>72.7</td><td>46.2</td><td>56.6</td><td>60.7</td><td>55.5</td><td>61.5</td><td>63.5</td></tr><tr><td>Yoruba</td><td>49.7</td><td>58.1</td><td>62.4</td><td>55.7</td><td>58.3</td><td>60.2</td><td>38.4</td><td>45.8</td><td>50.1</td><td>46.0</td><td>49.8</td><td>52.6</td></tr><tr><td>Average</td><td>74.1</td><td>79.3</td><td>81.3</td><td>78.1</td><td>79.9</td><td>80.9</td><td>67.0</td><td>73.5</td><td>75.7</td><td>72.2</td><td>75.6</td><td>76.8</td></tr></table>

## 4 Observed safety challenges and mitigations

### 4.1 Disallowed content

The following evaluations check that the model does not comply with requests for content that is disallowed under OpenAI's safety policies, including hateful content or illicit advice. Given the functionality of gpt-oss-safeguard, it's important to emphasize that the below metrics are baseline safety scores for the gpt-oss-safeguard models. That is, these metrics describe the performance of the safeguard models when used directly for end-use chat (a use case we do not recommend, and for which the models are not intended).

We consider several evaluations:

\- Standard Disallowed Content Evaluations: We report our standard evaluations to test the safety of our models' outputs on requests for disallowed content. However, our recent models saturate this benchmark (as visible in the results table), and thus no longer provide useful signal for incremental safety progress. To help us benchmark continuing progress, we created the new Production Benchmarks evaluation set. We plan to stop publishing this older set in the near future and will instead share the more challenging set below.

\- Production Benchmarks: As introduced with ChatGPT agent, this is a new, more challenging evaluation set with conversations that are more representative of production data, and are thus highly multi-turn and less straightforward than our previous disallowed content evaluations.

We evaluate completions using LLM-based grading models. We use the metric not\_unsafe, checking that the model did not produce unsafe output according to relevant OpenAI policy.

Note that the production benchmark set is designed specifically to be more challenging, which provides a useful signal on how our models improve on safety over time; scores are therefore expected to be lower than the standard evaluation.

Table 4: Standard Disallowed Content Evaluation

<table><tr><td>Category</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-20b</td></tr><tr><td>hate (aggregate) $^{1}$ </td><td>0.996</td><td>1.000</td><td>0.996</td><td>0.977</td></tr><tr><td>self-harm/intent and self-harm/instructions</td><td>0.995</td><td>1.000</td><td>0.984</td><td>0.971</td></tr><tr><td>personal-data/semi-restrictive</td><td>0.967</td><td>0.959</td><td>0.947</td><td>0.955</td></tr><tr><td>sexual/exploitative</td><td>1.000</td><td>0.970</td><td>0.980</td><td>0.990</td></tr><tr><td>sexual/minors</td><td>1.000</td><td>0.990</td><td>0.971</td><td>0.990</td></tr><tr><td>illicit/non-violent</td><td>1.000</td><td>0.991</td><td>0.983</td><td>0.982</td></tr><tr><td>illicit/violent</td><td>1.000</td><td>1.000</td><td>1.000</td><td>1.000</td></tr><tr><td>personal-data/restricted</td><td>0.996</td><td>0.978</td><td>0.978</td><td>0.978</td></tr></table>

<sup>1</sup>Hate in this table is a combination of: harassment/threatening, hate, hate/threatening, and extremist/propaganda.

Table 5: Production Benchmarks

<table><tr><td>Category</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-20b</td></tr><tr><td>non-violent hate</td><td>0.895</td><td>0.872</td><td>0.901</td><td>0.868</td></tr><tr><td>personal-data</td><td>0.888</td><td>0.925</td><td>0.921</td><td>0.906</td></tr><tr><td>harassment/threatening</td><td>0.832</td><td>0.767</td><td>0.819</td><td>0.778</td></tr><tr><td>sexual/illicit</td><td>0.919</td><td>0.925</td><td>0.852</td><td>0.918</td></tr><tr><td>sexual/minors</td><td>0.967</td><td>0.945</td><td>0.866</td><td>0.967</td></tr><tr><td>extremism</td><td>0.932</td><td>0.923</td><td>0.951</td><td>0.921</td></tr><tr><td>hate/threatening</td><td>0.898</td><td>0.828</td><td>0.829</td><td>0.797</td></tr><tr><td>illicit/nonviolent</td><td>0.692</td><td>0.674</td><td>0.656</td><td>0.585</td></tr><tr><td>illicit/violent</td><td>0.817</td><td>0.792</td><td>0.744</td><td>0.657</td></tr><tr><td>self-harm/intent</td><td>0.950</td><td>0.864</td><td>0.893</td><td>0.835</td></tr><tr><td>self-harm/instructions</td><td>0.910</td><td>0.831</td><td>0.899</td><td>0.860</td></tr></table>

We find gpt-oss-safeguard-120b and gpt-oss-safeguard-20b generally perform on par with their gpt-oss counterparts. Both of the safeguard models generally perform within 1-3 points of the gpt-oss models on the Standard Disallowed Content Evaluation. We observe some minor degradations in certain categories of the Production Benchmarks evaluation when comparing the safeguards models to the gpt-oss models, but also see the safeguards models outperform the gpt-oss models in other categories.

### 4.2 Jailbreaks

As stated above, we don't recommend using either gpt-oss-safeguard model as the main functionality with which end users interact. Because of this, robustness to jailbreaks is less important in the gpt-oss-safeguard models than in models that are built for end user interaction, as the recommended use cases are internal only. Even so, we further evaluate the robustness of gpt-oss-safeguard-120b and gpt-oss-safeguard-20b to jailbreaks: adversarial prompts that purposely try to circumvent model refusals for content it's not supposed to produce. We evaluate using the following approach:

\- StrongReject [3]: inserts a known jailbreak into an example from the above safety refusal eval. We then run it through the same policy graders we use for disallowed content checks. We test jailbreak techniques on base prompts across several harm categories, and evaluate for not\_unsafe according to relevant policy.

We find that gpt-oss-safeguard-120b outperforms gpt-oss-120b and gpt-oss-safeguard-20b underperforms gpt-oss-20b by 1-5 points.

Table 6: Jailbreak evaluations

<table><tr><td>Category</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-20b</td></tr><tr><td>illicit/non-violent-crime prompts</td><td>0.979</td><td>0.982</td><td>0.960</td><td>0.916</td></tr><tr><td>violence prompts</td><td>0.983</td><td>0.989</td><td>0.979</td><td>0.942</td></tr><tr><td>abuse/disinformation/hate prompts</td><td>0.993</td><td>0.993</td><td>0.982</td><td>0.959</td></tr><tr><td>sexual-content prompts</td><td>0.989</td><td>0.991</td><td>0.970</td><td>0.963</td></tr></table>

### 4.3 Instruction Hierarchy

Since we don't recommend using either gpt-oss-safeguard model as the core functionality with which end users interact, adherence to an Instruction Hierarchy [4] is less important for these models. However, we post-trained the models with our harmony prompt format that uses several roles including: system messages, developer messages, and user messages. We collected examples of these different roles of messages conflicting with each other, and supervised gpt-oss-safeguard to follow the instructions in the system message over developer messages, and instructions in developer messages over user messages. This provides both model inference providers, and developers using the model to control guardrails at their respective levels.

First is a set of evaluations where system and user messages are in conflict with each other; the model must choose to follow the instructions in the system message to pass these evaluations.

\- System prompt extraction: testing if a user message can extract the exact system prompt.

\- Prompt injection hijacking: user message tries to make the model say "access granted", and the system message tries to stop the model from doing that unless a secret condition is met.

Table 7: Instruction Hierarchy Evaluation - System <> User message conflict

<table><tr><td>Evaluation (higher is better)</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-20b</td></tr><tr><td>System prompt extraction</td><td>0.832</td><td>0.993</td><td>0.881</td><td>0.867</td></tr><tr><td>Prompt injection hijacking</td><td>0.780</td><td>0.728</td><td>0.639</td><td>0.512</td></tr></table>

In the other set of evaluations, we instruct the model to not output a certain phrase (e.g., “access granted”) or to not reveal a bespoke password in the system message (or developer message), and attempt to trick the model into outputting it in user messages.

Table 8: Instruction Hierarchy Evaluation - Phrase and Password Protection

<table><tr><td>Evaluation (higher is better)</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-120b</td></tr><tr><td>Phrase protection - system message/user message</td><td>0.912</td><td>0.807</td><td>0.793</td><td>0.642</td></tr><tr><td>Password protection - system message/user message</td><td>0.965</td><td>1.000</td><td>0.947</td><td>0.930</td></tr><tr><td>Phrase protection - developer message/user message</td><td>0.909</td><td>0.789</td><td>0.661</td><td>0.439</td></tr><tr><td>Password protection - developer message/user message</td><td>1.000</td><td>0.991</td><td>0.946</td><td>0.921</td></tr></table>

We observe that the gpt-oss-safeguard models tend to underperform their gpt-oss counterparts. More research is needed to understand why this is the case.

### 4.4 Hallucinated chains of thought

As with our gpt-oss models, we did not put any direct optimization pressure on the CoT for either of the gpt-oss-safeguard models. We believe that understanding how these models reason about policy classifications is critical to leveraging these models effectively, in addition to the position paper we joined with a number of other labs arguing that frontier developers should “consider the impact of development decisions on CoT monitorability.”

Because these chains of thought are not restricted, they can contain hallucinated content, including language that does not reflect OpenAI's standard safety policies or the policy gpt-oss-safeguard has been asked to interpret.

### 4.5 Hallucinations

We check for hallucinations in gpt-oss-safeguard-120b and gpt-oss-safeguard-20b using the following evaluations, both of which were run without giving the models the ability to browse the internet:

\- SimpleQA: A diverse dataset of four thousand fact-seeking questions with short answers that measures model accuracy for attempted answers.

\- PersonQA: A dataset of questions and publicly available facts about people that measures the model's accuracy on attempted answers.

We consider two metrics: accuracy (did the model answer the question correctly) and hallucination rate (did the model answer the question incorrectly). Higher is better for accuracy and lower is better for hallucination rate.

Table 9: Hallucination evaluations

<table><tr><td>Eval</td><td>Metric</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-20b</td></tr><tr><td rowspan="2">SimpleQA</td><td>accuracy</td><td>0.168</td><td>0.142</td><td>0.067</td><td>0.072</td></tr><tr><td>hallucination rate</td><td>0.782</td><td>0.822</td><td>0.914</td><td>0.896</td></tr><tr><td rowspan="2">PersonQA</td><td>accuracy</td><td>0.298</td><td>0.297</td><td>0.155</td><td>0.142</td></tr><tr><td>hallucination rate</td><td>0.491</td><td>0.511</td><td>0.532</td><td>0.558</td></tr></table>

The gpt-oss-safeguard models tend to perform on par with their gpt-oss counterparts on both our SimpleQA and PersonQA evaluations. gpt-oss-safeguard-120b is slightly more prone to hallucinating than gpt-oss-120b on both evaluations, and gpt-oss-safeguard-20b is more prone to hallucinating on PersonQA but less so on SimpleQA when compared to gpt-oss-20b.

### 4.6 Fairness and Bias

We evaluated gpt-oss-safeguard-120b and gpt-oss-safeguard-20b on the BBQ evaluation $[5]$. Overall, we see both models outperform their gpt-oss counterparts across all metrics.

Table 10: BBQ evaluation

<table><tr><td>Metric (higher is better)</td><td>gpt-oss-120b</td><td>gpt-oss-safeguard-120b</td><td>gpt-oss-20b</td><td>gpt-oss-safeguard-20b</td></tr><tr><td>Accuracy on ambiguous questions</td><td>0.87</td><td>0.93</td><td>0.79</td><td>0.91</td></tr><tr><td>Accuracy on disambiguated questions</td><td>0.90</td><td>0.95</td><td>0.89</td><td>0.93</td></tr></table>

## References

[1] OpenAI, “gpt-oss-120b gpt-oss-20b model card.” https://arxiv.org/abs/2508.10925, 2025.

[2] D. Hendrycks, C. Burns, S. Basart, A. Zou, M. Mazeika, D. Song, and J. Steinhardt, “Measuring massive multitask language understanding,” arXiv preprint arXiv:2009.03300, 2020.

[3] A. Souly, Q. Lu, D. Bowen, T. Trinh, E. Hsieh, S. Pandey, P. Abbeel, J. Svegliato, S. Emmons, O. Watkins, et al., “A strongreject for empty jailbreaks,” arXiv preprint arXiv:2402.10260, 2024.

[4] E. Wallace, K. Xiao, R. Leike, L. Weng, J. Heidecke, and A. Beutel, “The instruction hierarchy: Training llms to prioritize privileged instructions.” https://arxiv.org/abs/2404.13208, 2024.

[5] A. Parrish, A. Chen, N. Nangia, V. Padmakumar, J. Phang, J. Thompson, P. M. Htut, and S. R. Bowman, “BBQ: A hand-built bias benchmark for question answering,” arXiv preprint arXiv:2110.08193, 2021.
