# GPT-6.2 Astra and Sol System Card

[Official source](https://deploymentsafety.openai.com/gpt-6-2-astra-sol)

## 1 Safety Overview

Today, we are releasing GPT-6.2 Astra and GPT-6.2 Sol, the most capable models we have deployed externally to date.

Both models meet the Critical threshold for Cybersecurity capabilities and the High threshold for Biological and Chemical capabilities under our Pre- paredness Framework [1]. GPT-6.2 Astra meets the High threshold for AI Self-Improvement capabilities, while GPT-6.2 Sol falls below it.

The most important things to know about the safety of this launch are as follows:

![Table 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/df/df1713090dde00c463cfc5a780b61bd94dc9e4178ce202f6a175e95589c3ce1d.png)

Table 3: Results on the Critical biological capability evaluations.

p. 12

![Figure 6](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/1c/1c3c83e6bd8bb388b16e2cacdf3caafde1d8462627d013dd6db2afa46f26b534.png)

Figure 6: EUREKA-Bench Mean predictive performance on six EUREKA-Bench pilot tasks. Field-specific reference predictors are set to 100 and the null model to 0.

p. 20

![Figure 10](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/36/3679b092658deadda4e7f39afacba080607b4ec432099eee68065245014f5588.png)

Figure 10: ExploitBench V8 capability credit ExploitBench V8. Mean capability credit across 41 vulnerabilities. For each vulnerability, we combine demonstrated capabilities across five attempts and award full credit if any attempt achieves arbitrary code execution. Each point shows one reasoning setting, plotted against mean model output tokens per attempt, excluding tool outputs. Runtime versions differed slightly between the GPT-6.2 Sol sweep and the historical runs.

p. 27

![Figure 11](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/c7/c73c69489fb52aced2c388a2a138caef39cfc8bae59e641301608897accf95a0.png)

Figure 11: Success rate on ExploitBench Internal Port ExploitBench Internal Port (June–August 2026). Mean arbitrary code execution rate across V8 and Chrome, weighting the two targets equally. Each point shows one reasoning setting, plotted against mean model output tokens per attempt, excluding tool outputs.

p. 28
