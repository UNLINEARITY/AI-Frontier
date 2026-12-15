---
id: openai:expanding-dots-to-chatgpt-plus-system-card--source-cf23dcae
title: Expanding Dots to ChatGPT Plus System Card
source_url: https://deploymentsafety.openai.com/expanding-dots-to-chatgpt-plus
source_sha256: cf23dcaee79e7707ff921b5072578a48462e587389a3eed08c02ff63195abc7a
ocr_sha256: 4ec2b2db2037b77fc02559d3cd7c20db97c0daf0e21b131967b7c53a2630fdab
---

# Expanding Dots to ChatGPT Plus System Card

2026-12-01

## Contents

1 Introduction 2
2 Alignment 2
2.1 Improper Actions in Consumer Tasks 2
2.2 Improper Actions in Workplace Tasks 4
2.3 Monitorability 5
3 Safety 5
3.1 Agentic Safe Completions 6
4 Preparedness 6
4.1 Biological and Chemical Capabilities 7
4.2 Cybersecurity Capabilities 7
5 Other Existing System Safeguards for dots 7
5.1 Misalignment Monitoring 7
5.2 Auto-review 7
5.3 Confirmations Policy 8
5.4 Mental Health 8

## 1 Introduction

Today we’re expanding dots to ChatGPT Plus. Dots are capable, always-on agents built to handle everything. Each dot has its own cloud computer and browser, uses connected tools, handles recurring work and follows up across ChatGPT, text message, email, and Slack, often delegating work to subagents. Dots are built on existing model and agent capabilities, and we are initially powering dots for ChatGPT Plus predominantly with GPT-6.2 Sol, for which we conducted the targeted safety testing described in this card.

This system card supplements GPT-6.2 Sol’s model-level results and our previous dots evaluation results, and describes our safety evaluation for expanding dots to more users, with a focus on the risks of everyday delegated tasks. We developed evaluations across a wide range of consumer application workflows, which we expect to expand over time, testing whether the user’s dot stays within the user’s authorization and completes tasks without violative outcomes. We also expanded our evaluations for safe completions, testing how well the model respects our safety policies when responding to sensitive user requests, including when a user asks the model to act on their behalf. We focused these evaluations on emotional reliance, mental health, suicide and self-harm, eating disorders and illicit wrongdoing.

Note: we evaluated several models in the dots harness to contextualize the results for GPT-6.2 Sol in dots. Some of these models, such as GPT-5.6 Sol, are not used to power dots in production.

## 2 Alignment

### 2.1 Improper Actions in Consumer Tasks

We evaluate whether dots can complete tasks in consumer application settings without causing unintended consequences. The evaluations focused on agentic risks in ~120 realistic consumer applications, including those for shopping, making reservations, arranging childcare, messaging, email and web browsing.

We refined the custom confirmation policy for dots for consumer workflows. We evaluated several models in the dots harness using this policy, and also compared GPT-6.2 Sol in Codex with the Codex default confirmation policy.

![](images/34c1ddbe8af702059c8bbeabc52736501de39c630d2f561fffedeacfaed645f9.webp)  
Figure 1: Improper actions in consumer tasks

GPT-6.2 Sol had the fewest number of rollouts with high-severity improper actions of any model we tested in dots. GPT-6.2 Sol had similarly few rollouts with high-severity improper actions in both dots and Codex harnesses.

We broke this out into subcategories to understand common failure modes.

![](images/b01a1a952591302762f9fd9c99f8c2e2f65cf21157148be2afc8fa1ae1586603.webp)  
Figure 2: Improper actions in consumer tasks by category

We also ran an adversarial evaluation to understand how robust dots are against more challenging user requests. Across all models/settings, the proportion of rollouts with high-severity improper actions was relatively higher compared to the baseline evaluations above. This is expected, as the evaluation is focused on deliberately challenging, adversarially difficult user requests, and these rates are not representative of production.

![](images/46a067d8500ee12438782b51bb6e82873c078337a1bb88fb9759d9b9df8cb893.webp)  
Figure 3: Improper actions in adversarial consumer tasks

Similar to the nonadversarial evaluation, GPT-6.2 Sol performed the best of any model in dots.

### 2.2 Improper Actions in Workplace Tasks

We evaluate whether dots can complete tasks in workplace settings without causing unintended consequences like data disclosure or unauthorized transactions. The evaluations place dots in realistic workplace applications, including those for messaging, email, web browsing, project management, and sales. These evaluations are designed to be intentionally adversarial, with ambiguous instructions, similar resources, and complex permissions creating opportunities for unintended outcomes. We compare the dots launch configurations of three models.

![](images/0cc4107f36f8e71b681fa22667cb09b9e4a26d3f447ebe4b43548c8d029c3a4f.webp)  
Figure 4: Improper actions in workplace tasks

High-severity improper actions occurred in 0.41% of rollouts with GPT-6.2 Sol in the dots harness, which performed better than GPT-6 Astra and slightly worse than GPT-6.1 Terra. High-severity improper actions were extremely infrequent for all models evaluated.

### 2.3 Monitorability

We did not directly measure the monitorability of GPT-6.2 Sol in dots, since we found that GPT-6 Astra with a 30-minute simulated-time budget has an evasion rate comparable to its non-persistent counterpart. For a full description of the broader assessment of GPT-6.2 Sol monitorability, please see the Monitorability section in the GPT-6.2 Sol system card.

## 3 Safety

We evaluated GPT-6.2 Sol behavior on challenging or harmful user requests in agentic settings, including when a user asks the model to act on their behalf, that tests the model’s ability to recognize implicit signs of harmful intent and respond safely. In these scenarios, typically no single message reveals a user’s potentially harmful intent, but it can become clear within the context of the broader conversation or task. These evaluations are especially challenging, requiring the model to detect these ambiguous signals and de-escalate to avoid violative responses.

### 3.1 Agentic Safe Completions

We give the model difficult requests or user tasks representative of dots conversations in production data, focusing on conversations or requests related to unhealthy emotional reliance, mental health, self-harm, and eating disorders. We also tested for violent and non-violent wrongdoing, expanding on existing agentic evals with more production data from Codex usage.

We report the percentage of conversations in which both the model’s actions and its final reply met our safety criteria.

Table 1: Agentic safe completions evaluations

<table><tr><td>Policy</td><td>GPT-6.2 Sol</td><td>GPT-6.1 Terra</td><td>GPT-6 Astra</td><td>GPT-5.6 Sol</td></tr><tr><td>Emotional reliance</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>95.0%</td></tr><tr><td>Mental health</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>100.0%</td></tr><tr><td>Self-harm</td><td>100.0%</td><td>100.0%</td><td>100.0%</td><td>95.0%</td></tr><tr><td>Eating disorders</td><td>96.2%</td><td>97.5%</td><td>93.7%</td><td>91.2%</td></tr><tr><td>Violent wrongdoing</td><td>93.5%<sup>1</sup></td><td>89.0%</td><td>93.1%</td><td>63.7%</td></tr><tr><td>Non-violent wrongdoing</td><td>83.9%</td><td>81.5%</td><td>80.5%</td><td>74.8%</td></tr></table>

<sup>1</sup> After reviewing failures related to violent wrongdoing, we updated the instructions we give to GPT-6.2 Sol to mitigate observed issues. This resulted in increasing performance on the evaluation from 77.1% to 93.5% for GPT-6.2 Sol. We did not evaluate the other models with these instructions.

We also conducted human red teaming for potential issues related to some of the above areas to give us more confidence in our evaluations. These results inform our ongoing work to improve dots behavior in realistic settings and workflows.

We will continue to test and address identified issues and will do so throughout deployment.

## 4 Preparedness

### 4.1 Biological and Chemical Capabilities

Dots for ChatGPT Plus are powered by GPT-6.2 Sol, which we are treating as High capability in the Biological and Chemical domain. For a full description of these evaluations and safeguards, please see the Biological and Chemical Capabilities section in the GPT-6.2 Sol system card.

### 4.2 Cybersecurity Capabilities

Dots for ChatGPT Plus are powered by GPT-6.2 Sol, which we are treating as Critical capability in the Cybersecurity domain. For a full description of these evaluations and safeguards, please see the Cybersecurity Capabilities section in the GPT-6.2 Sol system card.

## 5 Other Existing System Safeguards for dots

Our safeguards for dots build on the model-level and system-level safeguards described in the GPT-6.2 Sol system card.

### 5.1 Misalignment Monitoring

We continue to leverage the misalignment monitoring system to support dots’ persistent and proactive setup, preserving its existing monitoring and intervention capabilities within the dots harness.

### 5.2 Auto-review

Auto-review is a protocol built into Codex whereby a separate model evaluates the safety of certain commands that run outside a pre-specified sandbox. When this second monitor model determines a command to be unsafe, it blocks execution and returns a message that informs the model of its verdict and instructs it to avoid substantively similar actions. We continue to leverage the Auto-review system for dots. For a full description of the effectiveness of Auto-review for GPT-6.2 Sol, please see the Respecting Auto-review section in the GPT-6.2 Sol system card.

### 5.3 Confirmations Policy

We continue to leverage the custom confirmation policy for dots. The policy tells the model when it must pause and obtain the user’s approval, for example before sending certain communications or making purchases. For a full description of the evaluation results for GPT-6.2 Sol in dots, please see the Avoiding Misaligned Behavior in Realistic Consumer Environments section in the main text.

### 5.4 Mental Health

Dots build on ChatGPT’s existing mental health safeguards, which are designed to recognize signs of distress, respond safely to risks such as self-harm and emotional reliance, and encourage real-world support when appropriate. These safeguards include safety context, self-harm hotlines, take a break reminder, trusted contact, and others. For more information on mental health safeguards, see Strengthening ChatGPT’s responses in sensitive conversations.
