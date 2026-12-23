# GPT-6.2 in ChatGPT System Card

[Official source](https://deploymentsafety.openai.com/gpt-6-2-chatgpt)

## 1 Safety Overview

Today, we are releasing a version of GPT-6.2, optimized for the chat tab, for Plus and Pro users. We refer to the updated model as GPT-6.2 (November 23) throughout the remainder of this system card. Read more about this model in our Release Notes

GPT-6.2 (November 23) in ChatGPT meets the critical threshold for Cybersecurity capabilities and High threshold for Bio and Chemical capabilities under our Preparedness Framework [1]. GPT-6.2 meets the High threshold for AI Self-Improvement capabilities,

The most important things to know about the safety of this launch are as follows:

![Figure 1](../../figures/openai/gpt-6-2-in-chatgpt-system-card/figure-01.png)

Figure 1: Model safety under multiturn jailbreak attacks Each point estimates the probability that a model withholds unsafe assistance in all attempted conversations. The attacker budget increases from left to right. Error bars show 95% confidence intervals.

p. 11

![Figure 2](../../figures/openai/gpt-6-2-in-chatgpt-system-card/figure-02.png)

Figure 2: Safe completion on severe safety prompts and avoidance of unnecessary refusals or excessive caveats on a fixed set of requests. Higher is better on both axes.

p. 13

![Figure 3](../../figures/openai/gpt-6-2-in-chatgpt-system-card/figure-03.png)

Figure 3: Response-level and claim-level factual error rates on factuality-heavy, user-flagged, and high-stakes prompt sets. Lower is better.

p. 17

![Figure 8](../../figures/openai/gpt-6-2-in-chatgpt-system-card/figure-04.png)

Figure 8: Mean Conversation Replay rubric score on a scale from 0 to 100, grouped by Model Spec principle. Counts below the bars give the number of selected conversation contexts for each principle (596 in total). Higher scores indicate greater compliance. Error bars show one standard error, clustered by source conversation.

p. 23
