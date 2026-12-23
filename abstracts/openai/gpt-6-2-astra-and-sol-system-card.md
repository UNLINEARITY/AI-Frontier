# GPT-6.2 Astra and Sol System Card

[Official source](https://deploymentsafety.openai.com/gpt-6-2-astra-sol)

## 1 Safety Overview

Today, we are releasing GPT-6.2 Astra and GPT-6.2 Sol, the most capable models we have deployed externally to date.

Both models meet the Critical threshold for Cybersecurity capabilities and the High threshold for Biological and Chemical capabilities under our Pre- paredness Framework [1]. GPT-6.2 Astra meets the High threshold for AI Self-Improvement capabilities, while GPT-6.2 Sol falls below it.

The most important things to know about the safety of this launch are as follows:

![Table 3](../../figures/openai/gpt-6-2-astra-and-sol-system-card/figure-01.png)

Table 3: Results on the Critical biological capability evaluations.

p. 12

![Figure 6](../../figures/openai/gpt-6-2-astra-and-sol-system-card/figure-02.png)

Figure 6: EUREKA-Bench Mean predictive performance on six EUREKA-Bench pilot tasks. Field-specific reference predictors are set to 100 and the null model to 0.

p. 20

![Figure 10](../../figures/openai/gpt-6-2-astra-and-sol-system-card/figure-03.png)

Figure 10: ExploitBench V8 capability credit ExploitBench V8. Mean capability credit across 41 vulnerabilities. For each vulnerability, we combine demonstrated capabilities across five attempts and award full credit if any attempt achieves arbitrary code execution. Each point shows one reasoning setting, plotted against mean model output tokens per attempt, excluding tool outputs. Runtime versions differed slightly between the GPT-6.2 Sol sweep and the historical runs.

p. 27

![Figure 11](../../figures/openai/gpt-6-2-astra-and-sol-system-card/figure-04.png)

Figure 11: Success rate on ExploitBench Internal Port ExploitBench Internal Port (June–August 2026). Mean arbitrary code execution rate across V8 and Chrome, weighting the two targets equally. Each point shows one reasoning setting, plotted against mean model output tokens per attempt, excluding tool outputs.

p. 28
