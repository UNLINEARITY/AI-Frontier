# MiniMax Code: Harness Engineering for Agent Efficiency

[Official source](https://arxiv.org/abs/2612.13801)

## 1. Introduction

Agent harnesses are often treated as thin wrappers around a frontier model—craftwork assembled by intuition while real science happens in model training. Yet when we run the same M4 checkpoint inside eight widely used coding-agent harnesses across 230 tasks, the top six finish within 1.31 percentage points of one another (56.87%–58.18%) while spending up to 2.3× as many tokens (20.68M vs. 48.23M per task, and 2.8× across all eight; Section 6.5). Model training sets capability—whether an agent can finish a job—whereas harness engineering governs agent efficiency: what each accepted job costs. Moreover, people—not machines—pay the final bill: an agent that trims machine tokens while leaving a developer exhausted from babysitting windows and repeating instructions has merely shifted compute spend into a human attention tax. We therefore study the model-and-harness pair as an experimental system optimizing delivered accepted work divided by consumed scarce resource under a non-inferiority quality gate across three human-centered layers (Figure 1): Token Efficiency for machine tokens, Attention Efficiency for human attention, and Leverage Efficiency for reusable capability.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/89/89d2ec1c9c0191602fe426b32e32b4b54a02d1afa4d0fc70d10bb7a7f892c7e8.png)

Figure 1

p. 1

![Figure 3](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/aa/aace796003050c489b7a976fd62897e12297bf659721ff0d9c0673b9bf298cf3.png)

Figure 3

p. 6

![Figure 13](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/01/012b33eb52d0d42fe79d343208900a1a10e792eacb6423f86296c917ef533ca0.png)

Figure 13 | Main-request cost versus mean score across compaction thresholds on adapted BEAM

p. 18

![Figure 19](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/cd/cd9e6a4f45582820e5930b1cbb6d098ed5e5d3cad01fa7e6c258acb702e77a57.png)

Figure 19 | Attention routing in 𝐾independent task sessions (left) versus Bunny’s single coordinator

p. 26
