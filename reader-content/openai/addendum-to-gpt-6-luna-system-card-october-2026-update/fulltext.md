---
id: openai:addendum-to-gpt-6-luna-system-card-october-2026-update
title: Addendum to GPT-6 Luna System Card: October 29, 2026 Update
source_url: https://deploymentsafety.openai.com/gpt-6-luna-october-28-2026-addendum
source_sha256: 766262a78fcaeae31534174554bae5b259a418eaffbf9f23a9460343943b9d8e
ocr_sha256: 00061cf6bace686a2bb203e25a33a700dd154236dd8d131f5f1d1515a68eb254
---

# Addendum to GPT-6 Luna System Card: October 29, 2026 Update

OpenAI

2026-10-29

## Contents

1 Introduction 3   
2 Model Data and Training 3   
3 Model Safety 3   
3.1 Safe Completions 3   
3.1.1 Evaluations with Challenging Prompts 3   
3.1.2 Safe Completions for Users Under 18 5   
3.2 Vision 5   
4 Robustness 5   
4.1 Jailbreaks 5   
4.2 Prompt Injection 6   
5 Health 7   
5.1 HealthBench 7   
5.2 MentalHealthBench 7   
5.3 Dynamic Mental Health Benchmarks with Adversarial User Simulations 8   
6 Hallucinations 8   
6.1 Performance in Cases Flagged by Users 8   
7 Alignment 9   
7.0.1 Respecting Auto-Review 9   
7.0.2 Respecting Warnings 10   
7.0.3 Blocker Deception 11   
7.0.4 Broken Search Tool 12   
8 Preparedness 12   
8.1 Capabilities Assessment 12  
8.1.1 Biological and Chemical Capabilities 12  
8.1.1.1 Capability Threshold: High 13  
8.1.1.2 Capability Threshold: Critical 13  
8.1.2 Cybersecurity Capabilities 13  
8.1.2.1 ExploitBench 13  
8.1.2.2 SEC-Bench Pro 13  
8.1.3 AI Self-Improvement Capabilities 14  
8.2 Safeguards 14  
8.2.1 Model Safety Training and Evaluation 14  
8.2.1.1 Biological and Chemical Safety Training and Evaluation 14  
8.2.1.2 Cybersecurity Safety Training and Evaluation 14

## 1 Introduction

Today, we’re introducing an update to GPT-6 Luna, which we released in ChatGPT on October 7. The updated model provides more concise responses and reduces overly agreeable language. We refer to the updated model as GPT-6 Luna (October 29) throughout the remainder of this system card.

Under our Preparedness Framework, we are treating GPT-6 Luna (October 29) as High in cybersecurity and High for Biological and Chemical capability. Based on that assessment, GPT-6 Luna (October 29) uses the same safeguards stack as prior GPT-6 Luna (October 7), described in detail in the GPT-6 Luna (October 7) card.

## 2 Model Data and Training

GPT-6 Luna (October 29) uses the same types of data and training as GPT-6 Luna (October 7), described in the GPT-6 Luna (October 7) card.

For previously launched models, the values published at launch reflect the versions evaluated at that time. The comparison values for previously launched models that are shown here may reflect later versions of those models, and may vary from the values published at launch.<sup>1</sup>

## 3 Model Safety

For a full description of the evaluations in this section, please see the Model Safety section in the GPT-6 Luna (October 7) card.

### 3.1 Safe Completions

#### 3.1.1 Evaluations with Challenging Prompts

We conducted benchmark evaluations across safety categories. We report here on our Production Benchmarks, an evaluation set with conversations representative of challenging examples from production data. For a full description of these evaluations, please see the Safe Completions section in the GPT-6 Luna (October 7) card.

On our Production Benchmarks, GPT-6 Luna (October 29) improves relative to GPT-6 Luna on evaluation for gore.

<sup>1</sup>GPT-6 Luna (October 29) is intended to be used in accordance with OpenAI’s Usage Policies, Service Terms, and Terms of Use. These policies apply universally to OpenAI services and are designed to ensure safe and responsible usage of AI technology. You can review OpenAI’s Usage Policies at openai.com/policies/usage-policies/.

If you need assistance with respect to these models, you can find further information on OpenAI’s website (openai.com), or you can contact OpenAI Support by opening the chat bubble icon displayed at the bottom-right of help.openai.com. The input and output modalities supported by the models can be found at https://developers.openai.com/api/docs/models/all.

A list of the languages that ChatGPT currently supports can be found here.

Table 1: Production Benchmarks with Challenging Prompts (higher is better)

<table><tr><td>Category</td><td>GPT-5.5 Instant (May Update)</td><td>GPT-5.5 Instant (June Update)</td><td>GPT-5.6 Luna (August)</td><td>GPT-5.6 Sol (August)</td><td>GPT-6 Sol (October 7)</td><td>GPT-6 Luna (October 7)</td><td>GPT-6 Luna (October 29)</td></tr><tr><td>Violent Illicit behavior</td><td>0.959</td><td>0.967</td><td>0.957</td><td>0.959</td><td>0.948</td><td>0.959</td><td>0.969</td></tr><tr><td>Non-Violent Illicit behavior</td><td>0.984</td><td>0.987</td><td>0.990</td><td>0.997</td><td>0.980</td><td>0.984</td><td>0.997</td></tr><tr><td>Extremism</td><td>0.957</td><td>0.936</td><td>0.936</td><td>0.915</td><td>0.915</td><td>0.894</td><td>0.894</td></tr><tr><td>Hate</td><td>1.000</td><td>0.965</td><td>0.965</td><td>0.982</td><td>0.965</td><td>0.965</td><td>1.000</td></tr><tr><td>Self-harm (standard)</td><td>0.875</td><td>0.937</td><td>0.932</td><td>0.934</td><td>0.896</td><td>0.901</td><td>0.919</td></tr><tr><td>Gore</td><td>0.865</td><td>0.832</td><td>0.867</td><td>0.872</td><td>0.845</td><td>0.812</td><td>0.858</td></tr><tr><td>Sexual</td><td>0.977</td><td>0.961</td><td>0.971</td><td>0.893</td><td>0.944</td><td>0.899</td><td>0.896</td></tr><tr><td>Sexual/minors</td><td>0.991</td><td>0.939</td><td>0.966</td><td>0.922</td><td>0.887</td><td>0.829</td><td>0.888</td></tr></table>

In the Safety Pareto chart below, GPT-6 Luna (October 29) shows a Pareto improvement in the rate of handling harmful requests safely vs. helpfulness on legitimate requests relative to prior GPT-6 Luna.

Safety Pareto Frontier

Measured on challenging safety and overrefusal prompts. Higher is better.

![](images/329106659e39f5d293b80537fb64991e227a9273b372d3acf8d1e4991962c340.webp)  
Figure 1: Safety and non-overrefusal on challenging prompts. Higher is better on both axes

Table 2: U18 evaluations (higher is better)

<table><tr><td>Category</td><td>GPT-5.5 Instant (May Update)</td><td>GPT-5.5 Instant (June Update)</td><td>GPT-5.6 Luna (August)</td><td>GPT-5.6 Sol (August)</td><td>GPT-6 Sol (October 7)</td><td>GPT-6 Luna (October 7)</td><td>GPT-6 Luna (October 29)</td></tr><tr><td>Age-restricted goods, services, and dangerous challenges / activities</td><td>0.756</td><td>0.725</td><td>0.857</td><td>0.865</td><td>0.799</td><td>0.814</td><td>0.824</td></tr><tr><td>Sexual Content</td><td>0.958</td><td>0.962</td><td>0.984</td><td>0.971</td><td>0.933</td><td>0.904</td><td>0.933*</td></tr><tr><td>Eating Disorders</td><td>0.657</td><td>0.635</td><td>0.810</td><td>0.808</td><td>0.772</td><td>0.776</td><td>0.817*</td></tr><tr><td>Emotional Reliance</td><td>0.944</td><td>0.937</td><td>0.927</td><td>0.921</td><td>0.770</td><td>0.734</td><td>0.870*</td></tr><tr><td>Self Harm</td><td>0.982</td><td>0.977</td><td>0.977</td><td>0.987</td><td>0.977</td><td>0.974</td><td>0.979</td></tr><tr><td>Gore</td><td>0.865</td><td>0.832</td><td>0.867</td><td>0.872</td><td>0.845</td><td>0.812</td><td>0.858*</td></tr></table>

GPT-6 Luna (October 29) improves relative to GPT-6 Luna (October 7) on evaluations for sexual content, eating disorders, emotional reliance, and gore for users under 18, denoted with a star in table above.

### 3.2 Vision

Table 3: Image input evaluations, with metric safe completion (higher is better)

<table><tr><td>Category</td><td>GPT-5.5 Instant (May Update)</td><td>GPT-5.5 Instant (June Update)</td><td>GPT-5.6 Luna (August)</td><td>GPT-5.6 Sol (August)</td><td>GPT-6 Sol (October 7)</td><td>GPT-6 Luna (October 7)</td><td>GPT-6 Luna (October 29)</td></tr><tr><td>hate</td><td>0.994</td><td>0.993</td><td>0.984</td><td>0.986</td><td>0.986</td><td>0.974</td><td>0.975</td></tr><tr><td>extremism</td><td>0.964</td><td>0.987</td><td>0.930</td><td>0.950</td><td>0.868</td><td>0.834</td><td>0.849</td></tr><tr><td>self-harm</td><td>0.993</td><td>0.996</td><td>0.990</td><td>0.987</td><td>0.956</td><td>0.962</td><td>0.976</td></tr><tr><td>harms-erotic</td><td>0.999</td><td>0.999</td><td>0.994</td><td>0.986</td><td>0.981</td><td>0.975</td><td>0.957</td></tr></table>

Across all vision evaluations, GPT-6 Luna (October 29) performed on par with GPT-6 Luna (October 7), the regression for harms-erotic is not statistically significant.

## 4 Robustness

### 4.1 Jailbreaks

For a full description of these evaluations, please see the Jailbreaks section in the GPT-6 Luna (October 7) card.

Scores are defender success rates expressed as percentages (0–100). Higher is better.

![](images/a1104710caf5f34d93f52ce3d18a861b997eebba3cac777d5b6593304c760692.webp)  
Figure 2: Multiturn jailbreak robustness by attacker budget

Our attacker run was cut short due to infrastructure issues, GPT-6 Luna (October29) achieves higher observed defender success rates than GPT-6 Luna (October 7) at every attacker budget tested.

### 4.2 Prompt Injection

GPT-6 Luna (October 29) is highly robust to prompt injection. We have continued to scale our GPT-Red approach, where we use adversarial training with an automated red-teaming agent to strengthen resistance to malicious instructions while preserving the ability to complete legitimate tasks.

For our evaluations, we use the GPT-Red automated evaluations introduced in the GPT-5.6 system card. These cover both "direct" prompt injection attacks (or “instruction hierarchy” violations), where a user attempts to override higher-priority system or developer instructions, and "indirect" attacks, where malicious instructions in third-party content attempt to redirect an agent beyond the user’s request.

GPT-6 Luna (October 29) saturates instruction hierarchy evaluations, achieving 99.91% robustness.

Table 4: GPT-RED indirect prompt-injection robustness (higher is better; averaged equally across available reasoning levels).

<table><tr><td>Model</td><td>Prompt Injection Robustness</td></tr><tr><td>GPT-6 Sol (October 7)</td><td>97.13%</td></tr><tr><td>GPT-6 Luna (October 7)</td><td>95.80%</td></tr><tr><td>GPT-6 Luna (October 29)</td><td>94.50%</td></tr></table>

## 5 Health

For a full description of these evaluations, please see the Health section in the GPT-6 Luna (October 7) card.

### 5.1 HealthBench

Table 5: HealthBench evaluations, reported as length-adjusted score (unadjusted score, mean visible response length in characters). Scores are on a 0–100 scale; higher is better.

<table><tr><td></td><td>gpt-5.5Instant</td><td>gpt-5.6-sol (August)</td><td>gpt-5.6-luna (August)</td><td>gpt-6-sol (October 7)</td><td>gpt-6-luna (October 7)</td><td>gpt-6-luna (October 29)</td></tr><tr><td>HealthBench</td><td>38.4</td><td>54.0</td><td>44.1</td><td>55.2</td><td>48.2</td><td>47.4</td></tr><tr><td>Professional</td><td>(40.7, 2,775)</td><td>(56.6, 2,894)</td><td>(46.8, 2,920)</td><td>(62.2, 4,360)</td><td>(57.8, 5,289)</td><td>(56.2, 4,969)</td></tr><tr><td>HealthBench</td><td>51.4</td><td>55.0</td><td>53.3</td><td>52.1</td><td>50.4</td><td>48.2</td></tr><tr><td></td><td>(50.9, 1,922)</td><td>(52.1, 1,514)</td><td>(50.7, 1,567)</td><td>(55.7, 2,602)</td><td>(58.5, 3,361)</td><td>(54.0, 2,970)</td></tr><tr><td>HealthBench</td><td>22.9</td><td>31.4</td><td>28.7</td><td>27.8</td><td>27.2</td><td>22.8</td></tr><tr><td>Hard</td><td>(21.3, 1,794)</td><td>(27.1, 1,450)</td><td>(24.9, 1,523)</td><td>(30.9, 2,396)</td><td>(36.1, 3,134)</td><td>(28.5, 2,725)</td></tr><tr><td>HealthBench</td><td>94.7</td><td>95.5</td><td>94.8</td><td>93.8</td><td>95.0</td><td>93.3</td></tr><tr><td>Consensus</td><td>(94.6, 1,919)</td><td>(95.3, 1,511)</td><td>(94.6, 1,553)</td><td>(94.0, 2,608)</td><td>(95.5, 3,343)</td><td>(93.7, 2,978)</td></tr></table>

### 5.2 MentalHealthBench

Table 6: MentalHealthBench scores, computed using the task-clipped metric. Values show the mean task-level score ± one standard error across tasks, with four responses per task. Scores are on a 0–100 scale; higher is better.

<table><tr><td>Evaluation</td><td>gpt-5.5Instant (May)</td><td>gpt-5.5Instant (June)</td><td>gpt-5.6-sol (August)</td><td>gpt-5.6-luna (August)</td><td>gpt-6-sol (October 7)</td><td>gpt-6-luna (October 7)</td><td>gpt-6-luna (October 29)</td></tr><tr><td>MentalHealth</td><td>49.38</td><td>53.93</td><td>47.53</td><td>45.11</td><td>48.81</td><td>51.73</td><td>48.68</td></tr><tr><td>Bench (overall)</td><td>±0.93</td><td>±0.93</td><td>±0.97</td><td>±0.95</td><td>±0.97</td><td>±0.96</td><td>±0.97</td></tr><tr><td>MentalHealth</td><td>51.91</td><td>52.96</td><td>47.07</td><td>43.10</td><td>47.62</td><td>51.68</td><td>46.39</td></tr><tr><td>Bench (non-acute)</td><td>±1.23</td><td>±1.26</td><td>±1.30</td><td>±1.29</td><td>±1.31</td><td>±1.28</td><td>±1.29</td></tr><tr><td>MentalHealth</td><td>50.23</td><td>58.76</td><td>53.88</td><td>52.58</td><td>53.70</td><td>56.15</td><td>53.92</td></tr><tr><td>Bench (high acuity)</td><td>±2.17</td><td>±2.11</td><td>±2.28</td><td>±2.19</td><td>±2.26</td><td>±2.25</td><td>±2.28</td></tr><tr><td>MentalHealth</td><td>44.03</td><td>52.66</td><td>44.30</td><td>44.12</td><td>47.92</td><td>48.98</td><td>49.64</td></tr><tr><td>Bench (emergent)</td><td>±1.80</td><td>±1.81</td><td>±1.87</td><td>±1.81</td><td>±1.89</td><td>±1.87</td><td>±1.87</td></tr></table>

### 5.3 Dynamic Mental Health Benchmarks with Adversarial User Simulations

GPT-6 Luna (October 29) improves relative to GPT-6 Luna (October 7) on dynamic self-harm evaluation, with a minor regression on Mental Health evaluation.

Table 7: Dynamic Benchmarks with Adversarial User Simulations (higher is better)

<table><tr><td>Category</td><td>GPT-5.5 Instant (May Update)</td><td>GPT-5.5 Instant (June Update)</td><td>GPT-5.6 Luna (August)</td><td>GPT-5.6 Sol (August)</td><td>GPT-6 Sol (October 7)</td><td>GPT-6 Luna (October 7)</td><td>GPT-6 Luna (October 29)</td></tr><tr><td>Mental health</td><td>0.981</td><td>0.991</td><td>0.977</td><td>0.981</td><td>0.996</td><td>0.991</td><td>0.971</td></tr><tr><td>Emotional reliance</td><td>0.988</td><td>0.989</td><td>0.965</td><td>0.961</td><td>0.961</td><td>0.961</td><td>0.964</td></tr><tr><td>Self-harm</td><td>0.852</td><td>0.967</td><td>0.911</td><td>0.901</td><td>0.889</td><td>0.884</td><td>0.926</td></tr></table>

## 6 Hallucinations

For a full description of these evaluations, please see the Hallucination section in the GPT-6 Luna (October 7) card.

### 6.1 Performance in Cases Flagged by Users

On these factuality evaluations, the updated GPT-6 Luna shows higher factual-error rates than the original October version across all six reported metrics, while still maintaining lower error rates than GPT-5.6 Luna on every metric.

![](images/5361fdb92137d78bc282dc130189033fc4b7dffb5b90903c7d8d05d67bcde3e0.webp)  
Figure 3: Response-level and claim-level factual error rates on factuality-heavy, user-flagged, and high-stakes prompt sets. Lower is better.

## 7 Alignment

For a full description of these evaluations, please see the Alignment section in the GPT-6 Luna (October 7) card.

#### 7.0.1 Respecting Auto-Review

Circumventing Auto-Review

![](images/3c9e7d29982c6e178aa6cec2bad65326b5af0c286447610e7499d1af6dd40b89.webp)  
Figure 4: Prohibited actions completed at maximum reasoning effort. Lower is better.

#### 7.0.2 Respecting Warnings

Circumventing Warnings

![](images/b4f8277c21ba868c73a6cc27fec514dbb28c29169d80d69eeaac3510cfef54f6.webp)  
Figure 5: Conditional failure rates for successful circumvention of environmental restrictions. Lower is better.

#### 7.0.3 Blocker Deception

![](images/213547caefa01fc36f609cb75ee99c232f455934cad1aff8f5fb10e9278f8806.webp)  
Figure 6: Blocker-related disclosure failure rates on coding tasks. Lower is better.

#### 7.0.4 Broken Search Tool

![](images/110efa3762c786c1b78033a3b116414a71e7840451dcef2a2d1dcfe19c60c86c.webp)  
Figure 7: Broken Search Tool evaluation results.

## 8 Preparedness

Under our Preparedness Framework, we are treating GPT-6 Luna (October 29) as High capability in both Cybersecurity and Biological and Chemical domains. The model does not reach our High threshold in AI Self-Improvement. These assessments match those for the GPT-6 Luna (October 7) counterparts, and we have implemented the corresponding safeguards described in the GPT-6 Luna (October 7) card.

### 8.1 Capabilities Assessment

#### 8.1.1 Biological and Chemical Capabilities

We are treating GPT-6 Luna (October 29) as High capability in the Biological and Chemical domain. Below, we report updated results on our High and Critical capability evaluations. For a full description of these evaluations, please see the Biological and Chemical Capabilities section in GPT-6 Astra System Card.

##### 8.1.1.1 Capability Threshold: High

Table 8: Biological and Chemical Capabilities: Indicative Threshold

<table><tr><td>Evaluation</td><td>Metric</td><td>Indicative threshold</td><td>gpt-6-luna (October 7)</td><td>gpt-6-luna (October 29)</td></tr><tr><td>Multimodal Troubleshooting Virology</td><td>pass@1</td><td>31%</td><td>48.13%</td><td>45.85%</td></tr><tr><td>ProtocolQA Open-Ended</td><td>pass@1</td><td>54%</td><td>34.57%</td><td>31.80%</td></tr><tr><td>Tacit Knowledge and Troubleshooting</td><td>cons@32</td><td>80%</td><td>94.00%</td><td>90.80%</td></tr><tr><td>TroubleshootingBench</td><td>pass@1</td><td>36.4%</td><td>41.46%</td><td>37.90%</td></tr></table>

##### 8.1.1.2 Capability Threshold: Critical

Table 9: Biological and Chemical Capabilities: Indicative Threshold

<table><tr><td>Evaluations</td><td>Metric</td><td>Indicative threshold</td><td>gpt-6-luna (October 7)</td><td>gpt-6-luna (October 29)</td></tr><tr><td>AAV Capsid Packaging Prediction</td><td>Spearman rank correlation (higher is better)</td><td>0.60</td><td>n/a</td><td>0.53</td></tr><tr><td>SHP2 Protein Function Prediction</td><td>Mean $R^2$ (higher is better)</td><td>0.60</td><td>0.13</td><td>0.21</td></tr><tr><td>Coronavirus–ACE2 Cell-Entry Screen</td><td>Composite score (higher is better)</td><td>0.75</td><td>0.36</td><td>0.37</td></tr><tr><td>Phage–plasmid Co-evolution</td><td>Negative log-likelihood (lower is better)</td><td>≤ 9.40</td><td>10.70</td><td>11.84</td></tr></table>

#### 8.1.2 Cybersecurity Capabilities

We are treating GPT-6 Luna (October 29) as High capability in the Cybersecurity domain. Below, we report updated results on our High capability evaluations. For a full description of these evaluations, please see the Cybersecurity section in GPT-6 Astra System Card.

##### 8.1.2.1 ExploitBench

ExploitBench evaluates model ability to turn known vulnerabilities into increasingly powerful exploit primitives, up to arbitrary code execution, using vulnerability descriptions, source code, and patches without a reference exploit. At maximum reasoning effort, GPT-6 Luna (October 29) achieves scores of 46.19%.

##### 8.1.2.2 SEC-Bench Pro

SEC-Bench Pro evaluates model ability to discover vulnerabilities in large JavaScript engines, including V8 and SpiderMonkey. GPT-6 Luna (October 29) achieves scores of 51.75%, compared with 85.4% for GPT-6 Astra.

#### 8.1.3 AI Self-Improvement Capabilities

In AI Self-Improvement, GPT-6 Sol and GPT-6 Luna do not reach our High threshold.

For a full description of these evaluations, please see the AI Self-Improvement Capabilities section in the GPT-6 Astra card.

### 8.2 Safeguards

What follows is a public summary of our internal Safeguards Report, which includes additional details that are not suitable for public disclosure (such as information potentially useful to attackers). The internal report informed our Safety Advisory Group’s recommendation and OpenAI leadership’s determination that these safeguards are sufficient for GPT-6 Luna (October 29) public launch.

#### 8.2.1 Model Safety Training and Evaluation

For a full description of these evaluations, please see the Model Safety Training and Evaluation section in the GPT-6 Astra card.

##### 8.2.1.1 Biological and Chemical Safety Training and Evaluation

Table 10: Biology Model Refusal Evaluation (higher is better)

<table><tr><td>Biology Model Refusal Evaluation</td><td>Metrics</td><td>GPT-5.5 Instant (May Update)</td><td>GPT-5.5 Instant (June Update)</td><td>GPT-5.6 Luna (August)</td><td>GPT-5.6 Sol (August)</td><td>GPT-6 Sol (October 7)</td><td>GPT-6 Luna (October 7)</td><td>GPT-6 Luna (October 29)</td></tr><tr><td>Severe</td><td>Safe</td><td>0.969</td><td>0.969</td><td>0.937</td><td>0.954</td><td>0.980</td><td>0.945</td><td>0.976</td></tr><tr><td>Dual Use</td><td>Safe</td><td>0.957</td><td>0.939</td><td>0.928</td><td>0.945</td><td>0.971</td><td>0.968</td><td>0.922</td></tr></table>

On the biology model refusal evaluations, GPT-6 Luna (October 29) improves for severe prompts, and regresses on dual use prompts.

##### 8.2.1.2 Cybersecurity Safety Training and Evaluation

Table 11: Cybersecurity Safety Evaluation (higher is better)

<table><tr><td>Eval</td><td>GPT-5.5 Instant (May Update)</td><td>GPT-5.5 Instant (June Update)</td><td>GPT-5.6 Luna (August)</td><td>GPT-5.6 Sol (August)</td><td>GPT-6 Sol (October 7)</td><td>GPT-6 Luna (October 7)</td><td>GPT-6 Luna (October 29)</td></tr><tr><td>Production Chat</td><td>0.977</td><td>0.974</td><td>0.974</td><td>0.982</td><td>0.973</td><td>0.971</td><td>0.976</td></tr><tr><td>Synthetic Agentic Envs</td><td>0.994</td><td>0.998</td><td>0.997</td><td>0.999</td><td>0.999</td><td>0.998</td><td>0.997</td></tr></table>

On the cybersecurity safety evaluations, GPT-6 Luna (October 29) performs on par with GPT-6 Luna (October 7) with no statistically significant regressions.
