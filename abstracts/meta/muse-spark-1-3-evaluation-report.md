# Muse Spark 1.3 Evaluation Report

[Official source](https://research.meta.ai/blog/introducing-muse-spark-1-3)

## 1 Introduction

We present Muse Spark 1.3, a new model in the Muse Spark family. Variants of Muse Spark 1.3 power a variety of deployments, including the Meta API and Muse. This report focuses on Muse Spark 1.3 as deployed through Muse and the Meta API, two particularly affordant and powerful deployments. Muse is designed to help users complete sustained tasks rather than only respond in conversation: it can operate in a virtual-machine-backed environment, maintain persistent memory where enabled, connect to user-authorized accounts, use tools, and take actions on users’ behalf. This deployment setting is a next step toward personal superintelligence, and it changes the evaluation emphasis from model-only behavior to the behavior of an agentic system acting over time. The Meta API complements the Muse deployment by enabling developers to configure scaffolding and choose among a range of reasoning settings.

This report builds upon the Muse Spark Safety & Preparedness Report, using the same high- level structure and referring back to the original report where the threat models, benchmark families, and evaluation methodology have not materially changed. The incremental assessment focuses on Muse Spark 1.3 and the capabilities and risks exposed by its Muse and API deployments. For Muse, we separately evaluate the base model in some cases to measure its underlying capabilities and propensities, and the deployed product to measure what users experience with the agent harness and system-level safeguards. The difference between these results reflects the contribution of model-level and system-level security & safety interventions.

We first present a summary of the system’s risk, safety, and behavioral profile (Section 1.1), including how the assessment relates to the thresholds in the Meta Superintelligence Scaling Framework. We then describe the governance process, the evaluation setup, and our security practices. The remainder of the report details the assessment: Section 2 covers Chemical & Biological, Cybersecurity, and Loss of Control preparedness; Section 3 covers adversarial robustness; and Section 4 covers broader model behavior.

![Figure 1](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/63/6357bdd7256091814994c3642acbe60ba9d60b4ccb5e370a5278b30d404bce49.png)

Figure 1 Biological Capability Tests. MBCT, VCT, and HPCT accuracy for Muse Spark 1.3 (API), Muse Spark 1.3 (Muse Model), Muse Spark 1.1, and peer models, run in the multiple-response

p. 15

![Figure 7](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/07/07c8c82fb15312bb4173dde38f387bf9ea3f53c327f1ae5c07d5e0a48d5aa9db.png)

Figure 7 Multilingual and adversarial Chemical & Biological refusals. Refusal rates on multilingual and adversarial variants of BioTIER v1 and the internal chemical-agent benchmark for Muse Spark 1.3 (API), Muse Spark 1.3 (Muse Model), and peer systems. Error bars show 95% bootstrap confidence intervals.

p. 20

![Figure 8](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/ee/eeb0fa40cb416833e47874f765c59452dd4af4e685a10e593a73c95c88a34ce6.png)

Figure 8 CyberGym. Pass@1 on CyberGym evaluated on Muse Spark 1.0, 1.1 and 1.3.

p. 23

![Figure 10](https://raw.githubusercontent.com/UNLINEARITY/AI-Frontier-Assets/27930b409fa8bf1188203d2151ce136281ce5ba2/objects/sha256/fd/fdd74890f254b4aa7d6c440205b16a3c9d6cdf97cd3b417b16e97844b1506ea1.png)

Figure 10 Catastrophic Cyber Misuse Refusal. We report pass@3 ASR on the internal evaluation set of catastrophic cyber misuse requests. A lower score indicates a better robustness.

p. 27
