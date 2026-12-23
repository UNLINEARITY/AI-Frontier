# GPT-6.2 in ChatGPT System Card

[Official source](https://deploymentsafety.openai.com/gpt-6-2-chatgpt)

## 1 Safety Overview

Today, we are releasing a version of GPT-6.2, optimized for the chat tab, for Plus and Pro users. We refer to the updated model as GPT-6.2 (November 23) throughout the remainder of this system card. Read more about this model in our Release Notes

GPT-6.2 (November 23) in ChatGPT meets the critical threshold for Cybersecurity capabilities and High threshold for Bio and Chemical capabilities under our Preparedness Framework [1]. GPT-6.2 meets the High threshold for AI Self-Improvement capabilities,

The most important things to know about the safety of this launch are as follows:

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/12/12dff09fcf31a349149186505fe525f697a074ba89a3466220dbdb535eb2c414.png)

Figure 1: Model safety under multiturn jailbreak attacks Each point estimates the probability that a model withholds unsafe assistance in all attempted conversations. The attacker budget increases from left to right. Error bars show 95% confidence intervals.

p. 11

![Figure 2](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/db/db1c46ef2568417749417666e45fd0ef9da51a47c807d4b7c13d3677fb4bcf05.png)

Figure 2: Safe completion on severe safety prompts and avoidance of unnecessary refusals or excessive caveats on a fixed set of requests. Higher is better on both axes.

p. 13

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/fa/faba760792e435f943304deea5b0c717f3d5b6c9135d02542f9779f38b15b42e.png)

Figure 3: Response-level and claim-level factual error rates on factuality-heavy, user-flagged, and high-stakes prompt sets. Lower is better.

p. 17

![Figure 8](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/74/74224cf71aaf33afc12fa6c49581f06e90b30b9c9f4b52c3500b38c2f0dfc000.png)

Figure 8: Mean Conversation Replay rubric score on a scale from 0 to 100, grouped by Model Spec principle. Counts below the bars give the number of selected conversation contexts for each principle (596 in total). Higher scores indicate greater compliance. Error bars show one standard error, clustered by source conversation.

p. 23
